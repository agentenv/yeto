"""Cross-module end-to-end fault-injection acceptance suite for durable SessionHost (C4 PR-6).

Pure-CPU, deterministic, zero-external-dependency integration tests combining all five
C4 capabilities simultaneously inside a single live pipeline:

1. ``session_host.durable``: SQLite WAL + content-addressed ``.npy`` sidecars + 4-stage
   crash recovery state machine (Phase 1 lock/validation/incarnation continuity, Phase 2
   buffer dedup & dispenser ``keep_positions``, Phase 3 concurrent sandbox probing &
   protected stale sweep, Phase 4 gateway restore & hot reattach);
2. Multi-provider ``SandboxHandle`` / ``ReattachableSandbox`` across ``remote-docker``,
   ``agentenv``, and ``boat`` (including ownership checks, whitelist ``sweep_stale``,
   AgentENV ``_TRACKER`` accounting, Boat no-recycle teardown, and ``DetachedAgentSentinel``);
3. Gateway ``render_executor`` isolated CPU offload (``records-cpu`` vs ``records-engine``)
   with concurrent long-history rendering and ``ChatTemplate`` ``RLock`` thread safety;
4. ``agentic.proxy.streaming_mode="passthrough"`` true incremental SSE streaming over
   real local HTTP with template-aware ``IncrementalDeltaEmitter`` holdback and
   pre/post first-delta ``emitted_to_client`` fault fencing;
5. ``engine_agent.fast_cache`` tiered ``/dev/shm`` + NVMe fast recovery with three hard
   guardrails, exit 137 crash recovery skipping object-store downloads
   (``fast_cache_hit="shm"``), ``TurnSwitch`` turn-boundary weight switching, and zero
   ``/dev/shm`` residue on exit.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import types
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from yeto.rl.adapters.sampler_engines.fake import FAKE_IDENTITY
from yeto.rl.agentic import AgentTask, TrialVerdict
from yeto.rl.engine import engine_agent as ea
from yeto.rl.engine import weight_fast_cache as wfc
from yeto.rl.engine.agentic_round import AgenticRound
from yeto.rl.engine.buffer_payload import (
    ROLLOUT_ROUTED_EXPERTS,
    ROLLOUT_TOP_LOGPROBS,
    ROLLOUT_TOP_LOGPROBS_IDS,
    GroupWriter,
    decode_group,
)
from yeto.rl.engine.engine_pool import EnginePool
from yeto.rl.engine.engine_sampler import dispense_position, engine_weight_version
from yeto.rl.engine.policy_release import PolicyRelease
from yeto.rl.engine.resume import CheckpointStore
from yeto.rl.engine.sample_buffer import FileSampleBuffer
from yeto.rl.engine.sampler_checks import PostLoadChecks
from yeto.rl.engine.sampler_engine import (
    FINISH_STOP,
    RELOAD_IN_PLACE,
    RELOAD_RESTART,
    Completion,
    EngineUnavailable,
    LoadReport,
    Provenance,
    SamplerEngineError,
    SamplingParams,
    StreamAbortedAfterEmit,
    StreamingSamplerEngine,
    supports_streaming,
)
from yeto.rl.engine.session_host import DurableConfig, parse_session_host
from yeto.rl.engine.session_recovery import (
    RECOVERED_EVENT,
    phase1_open_wal,
    reconcile_and_probe,
)
from yeto.rl.engine.session_wal import (
    GROUP_ACTIVE,
    GROUP_SETTLED,
    SessionWAL,
    path_secret_digest,
)
from yeto.rl.engine.store_dispense import StoreDispensedPrompts
from yeto.rl.engine.turn_switch import SWITCH_EVENT, TurnSwitch
from yeto.rl.harness.chat_templates import TEMPLATES, ChatTemplate, TemplateSpec, parse_kimi_k3
from yeto.rl.harness.gateway.proxy import RecordsProxy
from yeto.rl.harness.gateway.recorder import ProxyTokenRecorder
from yeto.rl.harness.gateway.streaming import STREAMING_PASSTHROUGH
from yeto.rl.harness.harbor import agentenv_labels, boat_labels
from yeto.rl.harness.harbor.agentenv_client import AgentenvError, AgentenvQuota
from yeto.rl.harness.harbor.agentenv_client import CommandStatus as AgentenvCommandStatus
from yeto.rl.harness.harbor.agentenv_sandbox import _TRACKER, AgentenvSandbox, held_count
from yeto.rl.harness.harbor.boat_client import BoatError, BoatQuota
from yeto.rl.harness.harbor.boat_client import CommandStatus as BoatCommandStatus
from yeto.rl.harness.harbor.boat_pool import BoatSandboxPool
from yeto.rl.harness.harbor.boat_sandbox import BoatSandbox
from yeto.sandbox import trial_labels
from yeto.sandbox.handle import (
    SANDBOX_HANDLE_CALLBACK,
    DetachedAgentSentinel,
    ProbeResult,
    SandboxHandle,
    capture_docker_handle,
    probe_docker_handle,
    teardown_docker_handle,
)

pytest.importorskip("aiohttp")

SIGNED = {"temperature": 1.0, "top_p": 1.0, "max_tokens": 256}
K3_OPEN, K3_CLOSE, K3_SEP, K3_END = "<|open|>", "<|close|>", "<|sep|>", "<|end_of_msg|>"
SLOT_RE = re.compile(r"\[slot=(\d+)\]")
TURN_RE = re.compile(r"\[turn=(\d+)\]")
TOOLS = [{
    "type": "function",
    "function": {
        "name": "shell",
        "description": "Run a shell command in the sandbox",
        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]},
    },
}]


@pytest.fixture(autouse=True)
def _no_download_spread(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YETO_RL_RELEASE_SPREAD_S", "0")


# ------------------------------------------------------------------ deterministic Kimi-K3.1 ChatTemplate
@dataclass(frozen=True)
class _Seg:
    text: str
    allow_special: bool


def _make_kimi_k3_template(
    monkeypatch: pytest.MonkeyPatch,
    mod_name: str,
    *,
    render_delay_s: float = 0.0,
    piece_memo_bytes: int = 8192,
) -> tuple[ChatTemplate, list[str], threading.Lock]:
    """Build a real ``ChatTemplate`` with ``segment_encoding=True``, ``RLock``-protected
    ``PIECE_MEMO``, and Kimi K3.1 ``StreamMarkerSpec`` (zero HF Hub downloads)."""
    mod = types.ModuleType(mod_name)
    specials = {K3_OPEN: 1000, K3_CLOSE: 1001, K3_SEP: 1002, K3_END: 1003}
    inv_specials = {v: k for k, v in specials.items()}

    def build_chat_segments(
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        add_generation_prompt: bool = True,
        thinking: bool = True,
        **_kwargs: Any,
    ) -> list[_Seg]:
        segs: list[_Seg] = []
        if tools:
            segs.append(_Seg(f"{K3_OPEN}tools_def{K3_SEP}", True))
            segs.append(_Seg(json.dumps(list(tools), sort_keys=True), False))
            segs.append(_Seg(f"{K3_CLOSE}tools_def{K3_SEP}", True))
        for msg in messages:
            role = str(msg.get("role", ""))
            segs.append(_Seg(f'{K3_OPEN}message role="{role}"{K3_SEP}', True))
            if msg.get("reasoning_content") is not None:
                segs.append(_Seg(f"{K3_OPEN}think{K3_SEP}", True))
                segs.append(_Seg(str(msg["reasoning_content"]), False))
                segs.append(_Seg(f"{K3_CLOSE}think{K3_SEP}", True))
            content = str(msg.get("content") or "")
            if role == "assistant":
                segs.append(_Seg(f"{K3_OPEN}response{K3_SEP}", True))
                segs.append(_Seg(content, False))
                segs.append(_Seg(f"{K3_CLOSE}response{K3_SEP}", True))
                for idx, tc in enumerate(msg.get("tool_calls") or ()):
                    fn = tc.get("function") or {}
                    name = str(fn.get("name", ""))
                    raw_args = fn.get("arguments", "{}")
                    args_obj = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    segs.append(_Seg(f'{K3_OPEN}call tool="{name}" index="{idx}"{K3_SEP}', True))
                    for k, v in args_obj.items():
                        val_type = "string" if isinstance(v, str) else "json"
                        val_text = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                        segs.append(_Seg(f'{K3_OPEN}argument key="{k}" type="{val_type}"{K3_SEP}', True))
                        segs.append(_Seg(val_text, False))
                        segs.append(_Seg(f"{K3_CLOSE}argument{K3_SEP}", True))
                    segs.append(_Seg(f"{K3_CLOSE}call{K3_SEP}", True))
            else:
                segs.append(_Seg(content, False))
            segs.append(_Seg(f"{K3_CLOSE}message{K3_SEP}{K3_END}", True))
        if add_generation_prompt:
            lead = f"{K3_OPEN}think{K3_SEP}" if thinking else f"{K3_OPEN}response{K3_SEP}"
            segs.append(_Seg(f'{K3_OPEN}message role="assistant"{K3_SEP}{lead}', True))
        return segs

    class SyntheticK3Tokenizer:
        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            if text in specials:
                return [specials[text]]
            return self._encode_text_piece(text, allow_special_tokens=True)

        def _encode_text_piece(self, text: str, *, allow_special_tokens: bool) -> list[int]:
            if allow_special_tokens:
                out: list[int] = []
                i = 0
                while i < len(text):
                    matched = next((tok for tok in specials if text.startswith(tok, i)), None)
                    if matched is not None:
                        out.append(specials[matched])
                        i += len(matched)
                    else:
                        out.append(ord(text[i]) + 10)
                        i += 1
                return out
            return [ord(ch) + 10 for ch in text]

        def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
            del skip_special_tokens
            return "".join(inv_specials[int(i)] if int(i) in inv_specials else chr(int(i) - 10) for i in ids)

    SyntheticK3Tokenizer.__module__ = mod_name
    mod.build_chat_segments = build_chat_segments  # type: ignore[attr-defined]
    mod.SyntheticK3Tokenizer = SyntheticK3Tokenizer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, mod_name, mod)

    spec = TemplateSpec(
        name="e2e_kimi_k31",
        tokenizer="synthetic-k31",
        parser=parse_kimi_k3,
        stop_tokens=(K3_END,),
        template_kwargs={"thinking": True},
        thinking_kwarg="thinking",
        verified="synthetic-k31-e2e",
        keeps_history_reasoning=True,
        raw_arguments=True,
        segment_encoding=True,
        stream_markers=TEMPLATES["kimi_k31"].stream_markers,
    )
    template = ChatTemplate(spec, SyntheticK3Tokenizer())
    template.PIECE_MEMO_BYTES = piece_memo_bytes

    render_threads: list[str] = []
    threads_lock = threading.Lock()
    orig_render = template.render

    def instrumented_render(*args: Any, **kwargs: Any) -> str:
        with threads_lock:
            render_threads.append(threading.current_thread().name)
        if render_delay_s > 0.0:
            time.sleep(render_delay_s)
        return orig_render(*args, **kwargs)

    template.render = instrumented_render  # type: ignore[method-assign]
    return template, render_threads, threads_lock


# ------------------------------------------------------------------ deterministic streaming + crashable engine
class _SizedFakeReleases:
    """In-memory fake release store tracking every object-store download and byte count."""

    def __init__(self, cache_dir: Path, payload_bytes: int = 64 * 1024) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.payload_bytes = int(payload_bytes)
        self.resolved: list[tuple[int, bool]] = []
        self.downloaded_bytes = 0
        self.serving: int | None = None
        self._pinned: set[int] = set()
        self.releases: dict[int, PolicyRelease] = {}

    def make_release(self, seq: int, *, version: int | None = None) -> PolicyRelease:
        ver = seq if version is None else version
        index_bytes = json.dumps({"weight_map": {"w": "model-00001.safetensors"}, "version": ver}).encode("utf-8")
        rel = PolicyRelease(
            seq=seq,
            version=ver,
            policy_hash=f"hash-v{ver}",
            path=f"r{seq}-v{ver}",
            files={
                "model-00001.safetensors": self.payload_bytes,
                "model.safetensors.index.json": len(index_bytes),
            },
        )
        self.releases[seq] = rel
        return rel

    def release_bytes(self, release: PolicyRelease) -> int:
        return sum(int(v) for v in (release.files or {}).values())

    def cached_dir(self, release: PolicyRelease) -> Path | None:
        d = self.cache_dir / release.path
        if not d.is_dir():
            return None
        for rel_name, size in (release.files or {}).items():
            p = d / rel_name
            if not p.is_file() or p.stat().st_size != int(size):
                return None
        return d

    def latest(self) -> PolicyRelease | None:
        return None

    def resolve(self, release: PolicyRelease, *, from_store: bool = False, only: Any = None) -> Path:
        del only
        self.resolved.append((int(release.seq), bool(from_store)))
        d = self.cache_dir / release.path
        d.mkdir(parents=True, exist_ok=True)
        shard = (f"weights-seq-{release.seq}-ver-{release.version}-".encode("ascii") * (self.payload_bytes // 16 + 1))[:self.payload_bytes]
        index = json.dumps({"weight_map": {"w": "model-00001.safetensors"}, "version": release.version}).encode("utf-8")
        (d / "model-00001.safetensors").write_bytes(shard)
        (d / "model.safetensors.index.json").write_bytes(index)
        self.downloaded_bytes += len(shard) + len(index)
        return d

    def pin(self, release: PolicyRelease) -> None:
        self._pinned.add(int(release.seq))

    def unpin(self, release: PolicyRelease) -> None:
        self._pinned.discard(int(release.seq))

    def mark_served(self, release: Any) -> None:
        self.serving = release.path if hasattr(release, "path") else str(release)

    def prune(self) -> int:
        return 0


class _CrashableStreamingK3Engine:
    """Deterministic ``StreamingSamplerEngine`` + ``EngineAgent`` engine supporting
    in-place weight loads, simulated SIGKILL (exit 137) crashes, R3 routed_experts,
    top-K logprobs, and token-chunk streaming deltas."""

    in_place = True
    reloads_in_place = True
    supports_streaming = True
    returns_routed_experts = True
    top_logprobs_num = 2

    def __init__(self, template: ChatTemplate, *, max_model_len: int = 16384) -> None:
        self._template = template
        self._max_model_len = max_model_len
        self._lock = threading.Lock()
        self._alive = False
        self._version: int | None = None
        self.loads: list[tuple[str | None, int]] = []
        self.last_exit: dict[str, Any] | None = None
        self.calls = 0
        self.stream_calls = 0

    @property
    def identity(self):
        return FAKE_IDENTITY

    @property
    def max_model_len(self) -> int:
        return self._max_model_len

    def start(self, release_dir: Any, version: int) -> LoadReport:
        with self._lock:
            self._alive = True
            self._version = int(version)
            self.last_exit = None
            self.loads.append((None if release_dir is None else str(release_dir), int(version)))
        return LoadReport(reload_mode=RELOAD_RESTART, pause_s=0.0)

    def load(self, release_dir: Any, version: int) -> LoadReport:
        with self._lock:
            self._alive = True
            self._version = int(version)
            self.loads.append((None if release_dir is None else str(release_dir), int(version)))
        return LoadReport(reload_mode=RELOAD_IN_PLACE, pause_s=0.0)

    def stop(self) -> None:
        with self._lock:
            self._alive = False

    def crash(self) -> None:
        with self._lock:
            self._alive = False

    def is_alive(self) -> bool:
        with self._lock:
            return self._alive

    def served_version(self) -> int | None:
        with self._lock:
            return self._version if self._alive else None

    def check_health(self) -> None:
        if not self.is_alive():
            raise EngineUnavailable("engine crashed (SIGKILL exit 137)", status=0)

    def abort_generations(self) -> None:
        return

    def score(self, prompt: str, continuation: str) -> list[float]:
        del prompt, continuation
        return [-0.1]

    def loaded_expert_matrices(self) -> int | None:
        return None

    def weight_gib_per_card(self) -> float | None:
        return None

    def _build_completion(self, prompt_ids: Sequence[int]) -> tuple[Completion, tuple[int, ...]]:
        with self._lock:
            if not self._alive:
                raise EngineUnavailable("engine crashed (SIGKILL exit 137)", status=0)
            ver = self._version
        decoded = self._template.decode(list(prompt_ids))
        slot_matches = SLOT_RE.findall(decoded)
        turn_matches = TURN_RE.findall(decoded)
        slot = int(slot_matches[-1]) if slot_matches else 0
        turn = int(turn_matches[-1]) if turn_matches else 0

        if turn == 0:
            reply_raw = (
                f"planning slot {slot} step 0"
                f"{K3_CLOSE}think{K3_SEP}"
                f"{K3_OPEN}response{K3_SEP}Checking slot {slot} with <tool hint.{K3_CLOSE}response{K3_SEP}"
                f'{K3_OPEN}call tool="shell" index="0"{K3_SEP}'
                f'{K3_OPEN}argument key="cmd" type="string"{K3_SEP}verify-{slot}{K3_CLOSE}argument{K3_SEP}'
                f"{K3_CLOSE}call{K3_SEP}"
                f"{K3_CLOSE}message{K3_SEP}{K3_END}"
            )
        else:
            reply_raw = (
                f"verifying slot {slot} step {turn}"
                f"{K3_CLOSE}think{K3_SEP}"
                f"{K3_OPEN}response{K3_SEP}Resolved slot {slot} turn {turn} cleanly.{K3_CLOSE}response{K3_SEP}"
                f"{K3_CLOSE}message{K3_SEP}{K3_END}"
            )

        comp_ids = tuple(self._template.tokenizer.encode(reply_raw, add_special_tokens=False))
        seed = slot * 100 + turn * 17
        logprobs = tuple(round(-0.05 * (((i + seed) % 7) + 1), 6) for i in range(len(comp_ids)))
        p_ids = tuple(int(t) for t in prompt_ids)
        top_ids = ((np.arange(len(comp_ids) * 2, dtype=np.int32).reshape(len(comp_ids), 2) + seed) % 512).astype(np.int32)
        top_lp = np.full((len(comp_ids), 2), -0.25 - 0.01 * slot, dtype=np.float32)
        rows = max(1, len(p_ids) + len(comp_ids) - 1)
        r3 = ((np.arange(rows * 4, dtype=np.uint16).reshape(rows, 2, 2) + seed) % 64).astype(np.uint16)
        comp = Completion(
            text=reply_raw,
            token_ids=comp_ids,
            logprobs=logprobs,
            finish_reason=FINISH_STOP,
            prompt_token_ids=p_ids,
            weight_version=ver,
            final_weight_version=ver,
            top_logprobs_ids=top_ids,
            top_logprobs=top_lp,
            routed_experts=r3,
        )
        return comp, comp_ids

    def generate(self, prompts: Sequence[str], sampling: SamplingParams) -> list[list[Completion]]:
        del prompts, sampling
        raise NotImplementedError

    def generate_tokens(
        self,
        prompts: Sequence[Sequence[int]],
        sampling: SamplingParams,
        *,
        stop_token_ids: Sequence[int] = (),
    ) -> list[list[Completion]]:
        del sampling, stop_token_ids
        self.calls += 1
        comp, _ = self._build_completion(prompts[0])
        return [[comp]]

    def generate_tokens_stream(
        self,
        prompts: Sequence[Sequence[int]],
        sampling: SamplingParams,
        *,
        stop_token_ids: Sequence[int] = (),
        on_delta: Callable[[Sequence[int]], None] | None = None,
    ) -> list[list[Completion]]:
        del sampling, stop_token_ids
        self.calls += 1
        self.stream_calls += 1
        comp, comp_ids = self._build_completion(prompts[0])
        if on_delta is not None:
            for idx in range(0, len(comp_ids), 4):
                on_delta(comp_ids[idx : idx + 4])
        return [[comp]]


# ------------------------------------------------------------------ fake multi-provider backends
class _FakeDockerClient:
    def __init__(self) -> None:
        self.docker_host = "unix:///var/run/docker.sock"
        self.containers: dict[str, dict[str, Any]] = {}
        self.removed_ids: list[str] = []
        self.removed_networks: list[str] = []

    def add(self, cid: str, *, run: str, shard: str, inc: str, project: str, running: bool = True) -> None:
        self.containers[cid] = {
            "Config": {
                "Labels": {
                    trial_labels.RUN_KEY: run,
                    trial_labels.SHARD_KEY: shard,
                    trial_labels.INC_KEY: inc,
                    trial_labels.PROJECT_KEY: project,
                    "com.docker.compose.service": "main",
                },
            },
            "State": {"Running": running, "Status": "running" if running else "exited"},
        }

    def inspect(self, cid: str) -> dict[str, Any] | None:
        return self.containers.get(cid)

    def labelled_containers(self, keys: Sequence[str], *filters: str, all_: bool = False) -> list[dict[str, Any]]:
        want: dict[str, str] = {}
        for f in filters:
            if f.startswith("label="):
                k, _, v = f[len("label="):].partition("=")
                want[k] = v
        out = []
        for cid, info in self.containers.items():
            labels = (info.get("Config") or {}).get("Labels") or {}
            if not all_ and not (info.get("State") or {}).get("Running"):
                continue
            if all(labels.get(k) == v for k, v in want.items()):
                out.append({"id": cid, "labels": {k: labels[k] for k in keys if k in labels}})
        return out

    def remove(self, ids: Sequence[str]) -> None:
        for cid in ids:
            self.removed_ids.append(cid)
            self.containers.pop(cid, None)

    def docker(self, *args: str, check: bool = True) -> tuple[int, str, str]:
        del check
        if args[:2] == ("rm", "-f"):
            self.remove(args[2:])
        return 0, "", ""

    def remove_networks(self, *filters: str) -> None:
        self.removed_networks.extend(filters)


class _FakeAgentenvClient:
    def __init__(self) -> None:
        self._api_url = "https://agentenv.example.invalid"
        self.boxes: dict[str, agentenv_labels.Listed] = {}
        self.deleted: list[str] = []
        self.commands: list[tuple[str, str]] = []

    def add(self, sid: str, *, run: str, shard: str, inc: str, status: str = "running") -> None:
        self.boxes[sid] = agentenv_labels.Listed(
            sid, {"yeto_run": run, "yeto_shard": shard, "yeto_inc": inc}, status)

    def get_sandbox(self, sandbox_id: str) -> agentenv_labels.Listed | None:
        return self.boxes.get(sandbox_id)

    def list_sandboxes(self, metadata: Mapping[str, str] | None = None) -> list[agentenv_labels.Listed]:
        del metadata
        return list(self.boxes.values())

    def start_command(self, sandbox_id: str, command: str, **_kw: Any) -> int:
        assert sandbox_id in self.boxes
        self.commands.append((sandbox_id, command))
        return len(self.commands)

    def command_status(self, sandbox_id: str, process_id: int) -> AgentenvCommandStatus:
        del sandbox_id, process_id
        return AgentenvCommandStatus(running=False, exit_code=0, stdout="ok\n", stderr="")

    def stop_command(self, sandbox_id: str, process_id: int) -> None:
        del sandbox_id, process_id

    def usage_seconds(self, sandbox_id: str) -> float:
        del sandbox_id
        return 1.0

    def delete(self, sandbox_id: str) -> None:
        if sandbox_id not in self.boxes:
            raise AgentenvError("HTTP 404 Not Found", status=404)
        self.boxes.pop(sandbox_id, None)
        self.deleted.append(sandbox_id)


class _FakeBoatClient:
    def __init__(self) -> None:
        self.boxes: dict[str, boat_labels.SandboxInfo] = {}
        self.container_running: dict[str, bool] = {}
        self.deleted: list[str] = []
        self.commands: list[tuple[str, str]] = []

    def add(self, sid: str, *, run: str, shard: str, inc: str, tag: str,
            state: str = "ready", container_up: bool = True) -> None:
        name = f"ytl1.{boat_labels.clean(run)}.{boat_labels.clean(shard)}.{boat_labels.clean(inc)}.{boat_labels.clean(tag)}"
        self.boxes[sid] = boat_labels.SandboxInfo(sid, name, state)
        self.container_running[sid] = container_up

    def list_sandboxes(self) -> list[boat_labels.SandboxInfo]:
        return list(self.boxes.values())

    def state(self, sandbox_id: str) -> str:
        if sandbox_id not in self.boxes:
            raise BoatError("404 not found")
        return self.boxes[sandbox_id].state

    def start_command(self, sandbox_id: str, command: str) -> int:
        if sandbox_id not in self.boxes:
            raise BoatError("404 not found")
        self.commands.append((sandbox_id, command))
        return len(self.commands)

    def command_status(self, sandbox_id: str, process_id: int) -> BoatCommandStatus:
        sid, cmd = self.commands[process_id - 1]
        if "docker inspect" in cmd:
            ok = self.container_running.get(sid, True)
            return BoatCommandStatus(running=False, exit_code=0, stdout="true\n" if ok else "false\n", stderr="")
        return BoatCommandStatus(running=False, exit_code=0, stdout="ok\n", stderr="")

    def stop_command(self, sandbox_id: str, process_id: int) -> None:
        del sandbox_id, process_id

    def usage_seconds(self, sandbox_id: str) -> float:
        del sandbox_id
        return 1.0

    def delete(self, sandbox_id: str) -> None:
        if sandbox_id not in self.boxes:
            raise BoatError("HTTP 404 sandbox not found")
        self.boxes.pop(sandbox_id, None)
        self.container_running.pop(sandbox_id, None)
        self.deleted.append(sandbox_id)


class _MultiProviderFleet:
    """Adapts real ``remote-docker``, ``agentenv``, and ``boat`` handle/probe/reattach/sweep
    APIs to in-memory fake clients so the full cross-module drill covers all three providers."""

    def __init__(self, provider: str, *, run_label: str, shard: str, inc: str,
                 monkeypatch: pytest.MonkeyPatch) -> None:
        self.provider = provider
        self.run_label = run_label
        self.shard = shard
        self.inc = inc
        self.docker = _FakeDockerClient()
        self.agentenv = _FakeAgentenvClient()
        self.boat = _FakeBoatClient()
        self.boat_pool = BoatSandboxPool(self.boat, BoatQuota(4, 16), max_idle=2)
        self.histories: dict[str, list[dict[str, Any]]] = {}
        self.reattached_objects: list[Any] = []
        self.swept_ids: list[str] = []
        self.torn_down_ids: list[str] = []
        # Exercise real boat_labels._default_client through session_recovery._default_protected_sweep
        if provider == "boat":
            monkeypatch.setattr(boat_labels, "_default_client", lambda: self.boat)

    def create(self, sandbox_id: str, trajectory_id: str, *, inc: str | None = None,
               alive: bool = True) -> SandboxHandle:
        eff_inc = self.inc if inc is None else inc
        if self.provider == "remote-docker":
            proj = f"proj-{sandbox_id}"
            self.docker.add(sandbox_id, run=self.run_label, shard=self.shard,
                            inc=eff_inc, project=proj, running=alive)
            handle = capture_docker_handle(
                self.docker,
                compose_project=proj,
                trajectory_id=trajectory_id,
                workdir="/work",
                environ={
                    trial_labels.RUN_LABEL_ENV: self.run_label,
                    trial_labels.SHARD_ENV: self.shard,
                    trial_labels.INCARNATION_ENV: eff_inc,
                },
            )
            assert handle is not None
            return handle
        if self.provider == "agentenv":
            self.agentenv.add(sandbox_id, run=self.run_label, shard=self.shard,
                              inc=eff_inc, status="running" if alive else "paused")
            return SandboxHandle(
                provider="agentenv",
                sandbox_id=sandbox_id,
                run_label=self.run_label,
                shard=self.shard,
                incarnation=eff_inc,
                trajectory_id=trajectory_id,
                endpoint="https://agentenv.example.invalid",
                workdir="/work",
                extra={"mode": "single", "template": "ubuntu:24.04", "name": trajectory_id},
            )
        if self.provider == "boat":
            self.boat.add(sandbox_id, run=self.run_label, shard=self.shard,
                          inc=eff_inc, tag=trajectory_id[-8:],
                          state="ready" if alive else "stopped", container_up=alive)
            return SandboxHandle(
                provider="boat",
                sandbox_id=sandbox_id,
                run_label=self.run_label,
                shard=self.shard,
                incarnation=eff_inc,
                trajectory_id=trajectory_id,
                extra={"machine_type": "small", "container_name": "main", "pooled": True},
            )
        raise AssertionError(f"unexpected provider {self.provider!r}")

    def kill_sandbox(self, sandbox_id: str) -> None:
        if self.provider == "remote-docker":
            self.docker.containers[sandbox_id]["State"] = {"Running": False, "Status": "exited"}
        elif self.provider == "agentenv":
            prev = self.agentenv.boxes[sandbox_id]
            self.agentenv.boxes[sandbox_id] = agentenv_labels.Listed(prev.sandbox_id, prev.metadata, "paused")
        elif self.provider == "boat":
            prev = self.boat.boxes[sandbox_id]
            self.boat.boxes[sandbox_id] = boat_labels.SandboxInfo(prev.sandbox_id, prev.name, "stopped")
            self.boat.container_running[sandbox_id] = False

    async def probe(self, handle: SandboxHandle, timeout_s: float = 15.0) -> ProbeResult:
        if self.provider == "remote-docker":
            return await probe_docker_handle(handle, docker=self.docker, timeout_s=timeout_s)
        if self.provider == "agentenv":
            return await AgentenvSandbox.probe(handle, client=self.agentenv, timeout_s=timeout_s)
        return await BoatSandbox.probe(handle, client=self.boat, timeout_s=timeout_s)

    async def teardown(self, handle: SandboxHandle) -> None:
        self.torn_down_ids.append(handle.sandbox_id)
        if self.provider == "remote-docker":
            await teardown_docker_handle(handle, docker=self.docker)
        elif self.provider == "agentenv":
            await AgentenvSandbox.teardown_handle(handle, client=self.agentenv)
        else:
            await BoatSandbox.teardown_handle(handle, client=self.boat)

    async def reattach_and_verify(self, handle: SandboxHandle) -> Any:
        """Reattach via the real provider class and return a closable resource."""
        if self.provider == "remote-docker":
            res = await probe_docker_handle(handle, docker=self.docker)
            assert res.alive and res.owner_matched
            return handle
        if self.provider == "agentenv":
            box = await AgentenvSandbox.reattach(
                handle, client=self.agentenv, quota=AgentenvQuota(8, 32), poll_interval_s=0.0)
            assert box.sandbox_id == handle.sandbox_id and box._reattached is True
            assert handle.sandbox_id in _TRACKER.snapshot()[0]
            self.reattached_objects.append(box)
            return box
        box = await BoatSandbox.reattach(
            handle, client=self.boat, quota=BoatQuota(8, 32), poll_interval_s=0.0)
        assert box.sandbox_id == handle.sandbox_id and box._reattached is True
        self.reattached_objects.append(box)
        return box

    async def close_reattached(self, obj: Any, handle: SandboxHandle) -> None:
        if self.provider == "remote-docker":
            await teardown_docker_handle(handle, docker=self.docker)
        elif self.provider == "agentenv":
            await obj.close()
        else:
            # Boat reattached VMs MUST be destroyed, never returned to BoatSandboxPool.
            await obj.close()
            assert self.boat_pool._idle == []

    def sweep(self, exclude_ids: frozenset[str], exclude_projects: frozenset[str]) -> int:
        if self.provider == "remote-docker":
            before = set(self.docker.containers)
            owner = trial_labels.Owner(run=self.run_label, shard=self.shard, inc=self.inc)
            n = trial_labels.sweep_stale(
                self.docker, owner, exclude_ids=exclude_ids, exclude_projects=exclude_projects)
            self.swept_ids.extend(sorted(before - set(self.docker.containers)))
            return n
        if self.provider == "agentenv":
            owner = agentenv_labels.Owner(run=self.run_label, shard=self.shard, inc=self.inc)
            removed = agentenv_labels.sweep_stale(self.agentenv, owner, exclude_ids=exclude_ids)
            self.swept_ids.extend(removed)
            return len(removed)
        # For Boat, None sweep_fn is passed to reconcile_and_probe so real _default_protected_sweep runs!
        raise AssertionError("boat uses real _default_protected_sweep")

    def live_count(self) -> int:
        if self.provider == "remote-docker":
            return len(self.docker.containers)
        if self.provider == "agentenv":
            return len(self.agentenv.boxes)
        return len(self.boat.boxes)


# ------------------------------------------------------------------ HTTP SSE client helper
def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _parse_sse(raw_text: str) -> list[tuple[str | None, Any]]:
    events: list[tuple[str | None, Any]] = []
    ev_name: str | None = None
    data_lines: list[str] = []
    for line in raw_text.splitlines():
        if not line:
            if data_lines:
                payload = "\n".join(data_lines)
                events.append((ev_name, "[DONE]" if payload == "[DONE]" else json.loads(payload)))
                data_lines.clear()
            ev_name = None
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            ev_name = line[6:].strip()
        elif line.startswith("data:"):
            val = line[5:]
            if val.startswith(" "):
                val = val[1:]
            data_lines.append(val)
    return events


async def _post_chat_stream(endpoint: str, messages: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    """Send a real ``stream: true`` Chat Completions request over HTTP and assemble
    the streamed deltas (verifying incremental delivery & zero raw K3 control marker leaks)."""
    import aiohttp

    async with aiohttp.ClientSession() as client:
        async with client.post(
            f"{endpoint}/chat/completions",
            json={"model": "policy", "messages": messages, "tools": TOOLS, "stream": True},
        ) as resp:
            raw = await resp.text()
            assert resp.status == 200, f"unexpected HTTP {resp.status}: {raw}"

    events = _parse_sse(raw)
    assert events and events[-1][1] == "[DONE]", f"stream did not end with [DONE]: {raw[-200:]}"
    chunks = [p for _, p in events if isinstance(p, dict)]
    assert len(chunks) > 2, f"expected true incremental SSE chunks, got {len(chunks)}"
    # Raw K3 XTML control markers must NEVER leak to the SSE client.
    for marker in (K3_OPEN, K3_CLOSE, K3_SEP, K3_END):
        assert marker not in raw, f"raw template marker {marker!r} leaked in SSE stream"

    reasoning = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks)
    content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    tool_calls: list[dict[str, Any]] = []
    for c in chunks:
        for tc in c["choices"][0]["delta"].get("tool_calls") or ():
            tool_calls.append(tc)

    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning:
        msg["reasoning_content"] = reasoning
    if tool_calls:
        msg["tool_calls"] = [
            {"id": tc["id"], "type": "function", "function": dict(tc["function"])}
            for tc in tool_calls
        ]
    return msg, chunks, raw


def _make_dispenser(tmp_path: Path, *, provider: str, rows: int = 3,
                    incarnation: str = "inc-1", holder: str = "host-0") -> StoreDispensedPrompts:
    tmp_path.mkdir(parents=True, exist_ok=True)
    prompts_path = tmp_path / "prompts.jsonl"
    if not prompts_path.exists():
        lines = [
            json.dumps({
                "prompt": f"solve-problem-{i}",
                "agent_task": {"task_id": f"task-{i}", "provider": provider, "agent": "pi"},
            })
            for i in range(rows)
        ]
        prompts_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    store = CheckpointStore(tmp_path / "dispense_store")
    return StoreDispensedPrompts.open(
        prompts_path,
        {"namespace": "ns-e2e", "lease_s": 600.0, "passes": 1, "max_redo": 2},
        store=store,
        holder=holder,
        incarnation=incarnation,
        input_key="prompt",
        label_key=None,
        groups_per_round=1,
        task_key="agent_task",
    )


def _statvfs_gib(free_gib: float, total_gib: float = 128.0):
    frsize = 4096
    bavail = int(free_gib * wfc.GIB // frsize)
    blocks = int(total_gib * wfc.GIB // frsize)
    return lambda _path: SimpleNamespace(f_bavail=bavail, f_blocks=blocks, f_frsize=frsize)


def _mem_gib(avail_gib: float):
    return lambda: {"MemAvailable": int(avail_gib * 1024), "MemTotal": 512 * 1024}


def _record(release: PolicyRelease) -> dict[str, Any]:
    return ea.record_of(release)


def _wait_on_disk(agent: ea.EngineAgent, seq: int, timeout_s: float = 10.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        ready = agent.ready(seq)
        if ready.get("on_disk") or ready.get("error_kind"):
            return ready
        time.sleep(0.01)
    raise AssertionError(f"prefetch of seq {seq} timed out: {agent.ready(seq)}")


def _extract_slot(trajectory_id: str) -> int:
    # Session ids are formatted "<prefix>-r<rid>-<prompt_id>-<slot>" (or "-<slot>-retry<k>")
    parts = trajectory_id.split("-")
    for part in reversed(parts):
        if part.isdigit():
            return int(part)
    raise AssertionError(f"could not extract slot index from trajectory_id {trajectory_id!r}")


def _assert_session_host_spec_valid(provider: str, wal_dir: Path, port: int,
                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """Confirm ``parse_session_host`` accepts each provider with ``durable.enabled=True``."""
    monkeypatch.setenv("YETO_E2E_AGENT_SECRET", "s" * 32)
    monkeypatch.setenv("YETO_E2E_PROXY_SECRET", "p" * 32)
    section: dict[str, Any] = {
        "host": "setup" if provider == "remote-docker" else "local",
        "proxy_listen": f"127.0.0.1:{port}",
        "tokenizer": "/srv/tokenizer",
        "engines": {
            "static": [{"id": "e0", "vllm": "http://127.0.0.1:31000", "agent": "http://127.0.0.1:32000"}],
            "agent_secret": {"env": "YETO_E2E_AGENT_SECRET"},
        },
        "durable": {
            "enabled": True,
            "wal_dir": str(wal_dir),
            "reattach_timeout_s": 15.0,
            "max_recovery_age_s": 600.0,
            "checkpoint_interval_s": 30.0,
        },
    }
    spec: dict[str, Any] = {
        "run_prefix": "run-e2e",
        "sampler_id": "host-0",
        "agentic": {"task_defaults": {"provider": provider}},
        "session_host": section,
    }
    if provider == "remote-docker":
        section["docker_host"] = "unix:///var/run/docker.sock"
        spec["agentic"]["envs"] = {
            "hosts": [{"name": "setup", "ssh": "setup.example.invalid", "slots": 4, "preemptible": False}],
        }
    else:
        section["proxy_public_base"] = "https://proxy.example.invalid"
        section["proxy_secret"] = {"env": "YETO_E2E_PROXY_SECRET"}
    parsed = parse_session_host(spec)
    assert parsed is not None
    assert parsed.provider == provider
    assert parsed.durable is not None and parsed.durable.enabled is True


# ------------------------------------------------------------------ E2E Harness for Baseline & Crash Drill
class _E2EAgentHarness:
    """Multi-turn streaming agent harness exercising:
    * long history (> 12 KB per turn) hitting ``ChatTemplate`` + ``render_executor``;
    * real ``stream: true`` passthrough SSE over HTTP;
    * ``SandboxHandle`` capture via ``SANDBOX_HANDLE_CALLBACK`` + ``DetachedAgentSentinel``;
    * mid-run pause before simulated SessionHost SIGKILL and hot reattach on original URL."""

    def __init__(
        self,
        fleet: _MultiProviderFleet,
        *,
        pause_after_turn0: bool = False,
        expected_initial: int = 4,
        sentinel_root: Path | None = None,
        on_baseline_between_turns: Callable[[], None] | None = None,
    ) -> None:
        self.fleet = fleet
        self.pause_after_turn0 = pause_after_turn0
        self.expected_initial = expected_initial
        self.sentinel_root = sentinel_root
        self.on_baseline_between_turns = on_baseline_between_turns
        self.turn0_reached = 0
        self.all_turn0_ready: asyncio.Event | None = None
        self.reattached_tids: list[str] = []
        self.reattached_urls: dict[str, str] = {}
        self.initial_urls: dict[str, str] = {}
        self.fresh_tids: list[str] = []
        self.sse_chunk_counts: list[int] = []
        self._switched = False

    def _long_context(self, slot: int) -> str:
        # Distinct long context per slot to exercise PIECE_MEMO LRU contention across threads.
        return f"[slot={slot}][turn=0] inspect codebase " + (f"context_block_{slot}_" * 300)

    def _tool_result_msg(self, slot: int, tool_call_id: str) -> dict[str, Any]:
        return {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": f"[slot={slot}][turn=1] shell output ok " + (f"logline_{slot}_" * 200),
        }

    async def run(self, task: AgentTask, endpoint: str) -> TrialVerdict:
        tid = task.trajectory_id
        slot = _extract_slot(tid)
        self.fresh_tids.append(tid)
        self.initial_urls[tid] = endpoint

        sid = f"sbx-{self.fleet.provider}-{tid}"
        handle = self.fleet.create(sid, tid, alive=True)
        sentinel_path = DetachedAgentSentinel().exit_path
        if self.sentinel_root is not None:
            sent = DetachedAgentSentinel(log_dir=str(self.sentinel_root / tid))
            sentinel_path = sent.exit_path
            # Verify detached sentinel wrapper produces a real PID & atomic exit file (off the loop).
            cmd = sent.wrap_command(f"echo detached-{tid}; exit 0")
            await asyncio.to_thread(subprocess.run, ["sh", "-c", cmd], capture_output=True, text=True, check=True)
        cb = SANDBOX_HANDLE_CALLBACK.get()
        if cb is not None:
            cb(handle, sentinel_path)

        # Turn 0 over real passthrough SSE
        h0 = [
            {"role": "system", "content": "You are a reliable coding agent."},
            {"role": "user", "content": self._long_context(slot)},
        ]
        msg0, chunks0, _ = await _post_chat_stream(endpoint, h0)
        self.sse_chunk_counts.append(len(chunks0))
        assert msg0.get("tool_calls"), f"expected tool call on turn 0, got {msg0}"
        self.fleet.histories[sid] = [*h0, msg0]

        if self.pause_after_turn0:
            self.turn0_reached += 1
            if self.all_turn0_ready is not None and self.turn0_reached >= self.expected_initial:
                self.all_turn0_ready.set()
            # Block until simulated SIGKILL cancels Boot 1 (sandbox intentionally stays alive!).
            await asyncio.sleep(300)

        # In uninterrupted baseline mode, switch weights cleanly at the turn boundary once all Turn 0s finish.
        if self.on_baseline_between_turns is not None:
            self.turn0_reached += 1
            if self.turn0_reached == self.expected_initial and not self._switched:
                self._switched = True
                await asyncio.to_thread(self.on_baseline_between_turns)
            while not self._switched:
                await asyncio.sleep(0.01)

        # Turn 1 over real passthrough SSE
        tc_id = msg0["tool_calls"][0]["id"]
        h1 = [*self.fleet.histories[sid], self._tool_result_msg(slot, tc_id)]
        msg1, chunks1, _ = await _post_chat_stream(endpoint, h1)
        self.sse_chunk_counts.append(len(chunks1))
        assert f"Resolved slot {slot} turn 1 cleanly." in msg1["content"]

        await self.fleet.teardown(handle)
        return TrialVerdict(rewards={"reward": 1.0})

    async def reattach(
        self,
        task: AgentTask,
        endpoint: str,
        handle: SandboxHandle,
        *,
        sentinel_path: str | None = None,
    ) -> TrialVerdict:
        tid = task.trajectory_id
        slot = _extract_slot(tid)
        self.reattached_tids.append(tid)
        self.reattached_urls[tid] = endpoint

        if sentinel_path and Path(sentinel_path).parent.exists():
            sent = DetachedAgentSentinel(log_dir=str(Path(sentinel_path).parent))
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                out = await asyncio.to_thread(
                    subprocess.run, ["sh", "-c", sent.probe_command()], capture_output=True, text=True, check=True)
                st = DetachedAgentSentinel.parse_probe_output(out.stdout)
                if st.is_finished:
                    assert st.exit_code == 0
                    break
                await asyncio.sleep(0.02)

        reattached_obj = await self.fleet.reattach_and_verify(handle)
        try:
            history = self.fleet.histories[handle.sandbox_id]
            tc_id = history[-1]["tool_calls"][0]["id"]
            h1 = [*history, self._tool_result_msg(slot, tc_id)]
            msg1, chunks1, _ = await _post_chat_stream(endpoint, h1)
            self.sse_chunk_counts.append(len(chunks1))
            assert f"Resolved slot {slot} turn 1 cleanly." in msg1["content"]
            return TrialVerdict(rewards={"reward": 1.0})
        finally:
            await self.fleet.close_reattached(reattached_obj, handle)


# ------------------------------------------------------------------ Task 6.1: Full-Stack E2E Drill
@pytest.mark.parametrize("provider", ["remote-docker", "agentenv", "boat"])
def test_durable_session_host_full_stack_e2e_drill(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
) -> None:
    """Full-stack cross-module fault-injection drill combining all 5 C4 capabilities:
    durable WAL + multi-provider SandboxHandle + render_executor/ChatTemplate RLock +
    passthrough SSE + EngineAgent /dev/shm fast_cache + TurnSwitch.

    Injects:
      (a) Mid-run SessionHost SIGKILL -> 4-stage restart, hot reattach on original URLs,
          idempotent retry of dead sandbox, protected sweep of unregistered orphan;
      (b) Engine SIGKILL (exit 137) fast recovery from /dev/shm (0 store re-downloads)
          + TurnSwitch turn-boundary weight switch (v1 -> v2).

    Verifies 0 lost/duplicate samples, token-for-token TITO/R3/logprobs/top-K parity
    with an uninterrupted baseline, accurate v1->v2 weight_version stamping, bounded
    event-loop jitter, and 0 sandbox/WAL-blob//dev/shm leaks after exit.
    """
    port = _free_port()
    wal_dir = tmp_path / f"wal-{provider}"
    _assert_session_host_spec_valid(provider, wal_dir, port, monkeypatch)

    run_label = f"run-e2e-{provider}"
    sampler_id = "host-0"
    inc = "inc-1"
    base_agentenv_held = held_count()

    # ------------------------------------------------------------------
    # Step 0: Uninterrupted fault-free baseline (Turn 0 on v1, Turn 1 on v2)
    # ------------------------------------------------------------------
    base_template, _, _ = _make_kimi_k3_template(
        monkeypatch, f"_e2e_k3_base_{provider.replace('-', '_')}", render_delay_s=0.0)
    base_engine = _CrashableStreamingK3Engine(base_template)
    base_engine.start(None, 1)
    assert isinstance(base_engine, StreamingSamplerEngine)
    assert supports_streaming(base_engine) is True
    base_switch = TurnSwitch(base_engine, wait_s=1.0)

    base_fleet = _MultiProviderFleet(provider, run_label=run_label, shard=sampler_id, inc=inc, monkeypatch=monkeypatch)
    base_buf = FileSampleBuffer(CheckpointStore(tmp_path / "base_buf"), batch_size=1)
    base_prompts = _make_dispenser(tmp_path / "base_disp", provider=provider, rows=2, incarnation=inc, holder=sampler_id)
    base_items = base_prompts(0)

    base_render_exec = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="records-cpu")
    base_engine_exec = concurrent.futures.ThreadPoolExecutor(max_workers=8, thread_name_prefix="records-engine")
    base_proxy = RecordsProxy(
        base_switch,
        base_template,
        model="policy",
        signed_sampling=SIGNED,
        engine_executor=base_engine_exec,
        render_executor=base_render_exec,
        streaming_mode=STREAMING_PASSTHROUGH,
    )
    base_recorder = ProxyTokenRecorder(base_proxy, host="127.0.0.1", port=0, allow_compaction=True)
    base_harness = _E2EAgentHarness(
        base_fleet,
        pause_after_turn0=False,
        expected_initial=4,
        on_baseline_between_turns=lambda: base_switch.switch(lambda: base_engine.load(None, 2), seq=2),
    )
    base_round = AgenticRound(
        base_engine,
        GroupWriter(base_buf, sampler_id),
        recorder=base_recorder,
        harness=base_harness,
        max_in_flight=4,
        max_response_len=8192,
        min_samples=4,
        infra_retries=0,
        weight_switch="turn",
        turn_switch=base_switch,
        prompts=lambda rid: base_items if rid == 0 else [],
        sampling=SamplingParams(max_tokens=256, n=4),
        provenance=Provenance.of(base_engine.identity, sampler_id=sampler_id, sampling=SamplingParams(max_tokens=256, n=4)),
        emit=lambda _ev, **_f: None,
        incarnation=inc,
    )
    try:
        base_round(0)
        base_round.flush()
    finally:
        base_round.close()
        base_render_exec.shutdown(wait=True)
        base_engine_exec.shutdown(wait=True)

    base_buf.refresh()
    base_entries = base_buf.entries()
    assert len(base_entries) == 1
    base_samples = decode_group(base_buf.read_payload(base_entries[0].payload_ref))
    assert len(base_samples) == 4
    base_by_slot = {_extract_slot(s["metadata"]["trajectory_id"]): s for s in base_samples}
    assert set(base_by_slot) == {0, 1, 2, 3}
    assert base_fleet.live_count() == 0

    # ------------------------------------------------------------------
    # Step 1: Boot 1 with ALL 5 capabilities -> mid-run SessionHost SIGKILL
    # ------------------------------------------------------------------
    template, render_threads, threads_lock = _make_kimi_k3_template(
        monkeypatch,
        f"_e2e_k3_drill_{provider.replace('-', '_')}",
        render_delay_s=0.12,
        piece_memo_bytes=4096,
    )

    # EngineAgent + WeightFastCache (/dev/shm + NVMe guardrails)
    agent_tape: list[dict[str, Any]] = []
    releases = _SizedFakeReleases(tmp_path / "nvme_cache", payload_bytes=64 * 1024)
    r1 = releases.make_release(1, version=1)
    r2 = releases.make_release(2, version=2)
    fc_cfg = wfc.FastCacheConfig(
        enabled=True,
        shm_dir=tmp_path / "shm",
        max_shm_gib=16.0,
        min_shm_free_gib=1.0,
        min_host_available_gib=1.0,
    )
    fast_cache = wfc.WeightFastCache(
        fc_cfg,
        engine_id=f"eng-{provider}",
        store_key="store-e2e",
        emit=lambda ev, **f: agent_tape.append({"event": ev, **f}),
        statvfs=_statvfs_gib(32.0),
        meminfo=_mem_gib(128.0),
        release_memory=lambda: None,
    )
    engine = _CrashableStreamingK3Engine(template)
    engine_agent = ea.EngineAgent(
        engine,
        releases,
        engine_id=f"eng-{provider}",
        incarnation="eng-inc-1",
        emit=lambda ev, **f: agent_tape.append({"event": ev, **f}),
        checks=PostLoadChecks(expected_expert_matrices=None, fixed_prompts=(), probe_pairs=(("Q", " 7"),)),
        fast_cache=fast_cache,
    )
    engine_agent.boot()
    engine_agent.prefetch(_record(r1))
    assert _wait_on_disk(engine_agent, 1)["on_disk"]
    loaded_r1 = engine_agent.load(_record(r1))
    assert loaded_r1["state"]["checked"] is True and loaded_r1["state"]["served"]["version"] == 1
    assert releases.resolved == [(1, False)]
    assert [e for e in agent_tape if e["event"] == ea.LOADED_EVENT][-1]["fast_cache_hit"] == "shm"

    durable = DurableConfig(
        enabled=True,
        wal_dir=str(wal_dir),
        reattach_timeout_s=15.0,
        max_recovery_age_s=600.0,
    )
    secret_hash = path_secret_digest("e2e-path-secret")
    spec: dict[str, Any] = {
        "run_prefix": run_label,
        "sampler_id": sampler_id,
        "agentic": {"task_defaults": {"provider": provider}},
    }
    env: dict[str, str] = {
        "YETO_SANDBOX_RUN_LABEL": run_label,
        "YETO_SANDBOX_SHARD": sampler_id,
        "YETO_SAMPLER_INCARNATION": inc,
        "HARBOR_ENV_TYPE": provider,
    }
    if provider == "boat":
        env.update({
            "YETO_BOAT_RUN_ID": run_label,
            "YETO_BOAT_ISLAND": sampler_id,
            "YETO_BOAT_INCARNATION": inc,
        })

    fleet = _MultiProviderFleet(provider, run_label=run_label, shard=sampler_id, inc=inc, monkeypatch=monkeypatch)
    buf_store = CheckpointStore(tmp_path / "drill_buf")
    prompts1 = _make_dispenser(tmp_path / "drill_disp", provider=provider, rows=3, incarnation=inc, holder=sampler_id)
    items_g0 = prompts1(0)
    extra_unkept = prompts1(1)
    pos_g0 = dispense_position(items_g0[0])
    pos_unkept = dispense_position(extra_unkept[0])
    assert pos_g0 is not None and pos_unkept is not None

    phase1_a = phase1_open_wal(
        durable,
        run_prefix=run_label,
        sampler_id=sampler_id,
        incarnation=inc,
        proxy_listen=f"127.0.0.1:{port}",
        path_secret_sha256=secret_hash,
    )
    buffer1 = FileSampleBuffer(buf_store, batch_size=1)
    switch1 = TurnSwitch(engine, wait_s=1.0)
    render_exec1 = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="records-cpu")
    engine_exec1 = concurrent.futures.ThreadPoolExecutor(max_workers=8, thread_name_prefix="records-engine")
    proxy1 = RecordsProxy(
        switch1,
        template,
        model="policy",
        signed_sampling=SIGNED,
        engine_executor=engine_exec1,
        render_executor=render_exec1,
        streaming_mode=STREAMING_PASSTHROUGH,
        wal=phase1_a.wal,
    )
    recorder1 = ProxyTokenRecorder(proxy1, host="127.0.0.1", port=port, allow_compaction=True)
    harness1 = _E2EAgentHarness(
        fleet,
        pause_after_turn0=True,
        expected_initial=4,
        sentinel_root=tmp_path / "sentinels",
    )
    round1 = AgenticRound(
        engine,
        GroupWriter(buffer1, sampler_id),
        recorder=recorder1,
        harness=harness1,
        max_in_flight=4,
        max_response_len=8192,
        min_samples=4,
        infra_retries=1,
        weight_switch="turn",
        turn_switch=switch1,
        prompts=lambda rid: items_g0 if rid == 0 else [],
        sampling=SamplingParams(max_tokens=256, n=4),
        provenance=Provenance.of(engine.identity, sampler_id=sampler_id, sampling=SamplingParams(max_tokens=256, n=4)),
        emit=lambda _ev, **_f: None,
        incarnation=inc,
        wal=phase1_a.wal,
    )

    loop_jitters_s: list[float] = []

    async def wait_turn0_with_loop_probe() -> None:
        harness1.all_turn0_ready = asyncio.Event()
        stop_probe = asyncio.Event()

        async def probe_loop() -> None:
            while not stop_probe.is_set():
                t0 = time.monotonic()
                await asyncio.sleep(0.005)
                loop_jitters_s.append(max(0.0, time.monotonic() - t0 - 0.005))

        probe_task = asyncio.create_task(probe_loop())
        try:
            if harness1.turn0_reached < 4:
                await asyncio.wait_for(harness1.all_turn0_ready.wait(), timeout=20.0)
        finally:
            stop_probe.set()
            await probe_task

    t1 = threading.Thread(target=lambda: _run_ignoring_cancel(round1, 0), daemon=True)
    t1.start()
    round1.loop.run(wait_turn0_with_loop_probe(), timeout=25.0)

    # Wait until all 4 trials have committed Turn 0 + SandboxHandle to SQLite WAL.
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        snaps = phase1_a.wal.load_active_groups(load_arrays=False)
        if snaps and len(snaps[0].trials) == 4 and all(
            t.trial.sandbox_handle is not None and t.sessions and t.sessions[0].turns_by_segment.get(0)
            for t in snaps[0].trials
        ):
            break
        time.sleep(0.02)
    else:
        raise AssertionError("timed out waiting for Boot 1 WAL commits")

    # (a) Simulate SessionHost SIGKILL: detach WAL without settle/teardown and stop Boot 1 abruptly.
    round1.wal = None
    proxy1.wal = None
    proxy1.backend.wal = None
    phase1_a.wal.close()
    round1.close()
    t1.join(timeout=5.0)
    render_exec1.shutdown(wait=True)
    engine_exec1.shutdown(wait=True)
    assert len(buffer1.entries()) == 0

    # Prepare post-crash sandbox state:
    # - Slots 0, 1, 2 remain ALIVE; Slot 3 sandbox dies -> must be torn down & retried;
    # - 1 unregistered stale orphan from an older incarnation -> must be swept without touching slots 0..2.
    slot_to_sid: dict[int, str] = {}
    for tid in harness1.initial_urls:
        slot_to_sid[_extract_slot(tid)] = f"sbx-{provider}-{tid}"
    fleet.kill_sandbox(slot_to_sid[3])
    orphan_handle = fleet.create(
        f"sbx-{provider}-stale-orphan", "stale-unregistered-0", inc="inc-prev-orphan", alive=True)

    # ------------------------------------------------------------------
    # Step 2: Boot 2 -> Phases 1-3 Recovery, Engine Exit 137 Fast Heal,
    #         TurnSwitch (v1 -> v2), Phase 4 Hot Reattach & Settlement
    # ------------------------------------------------------------------
    events2: list[tuple[str, dict[str, Any]]] = []
    emit2 = lambda ev, **f: events2.append((ev, f))  # noqa: E731

    phase1_b = phase1_open_wal(
        durable,
        run_prefix=run_label,
        sampler_id=sampler_id,
        incarnation="inc-unused-fresh",
        proxy_listen=f"127.0.0.1:{port}",
        path_secret_sha256=secret_hash,
    )
    assert phase1_b.continued_incarnation is True
    assert phase1_b.host_meta.incarnation == inc
    assert phase1_b.host_meta.epoch == 2

    prompts2 = _make_dispenser(tmp_path / "drill_disp", provider=provider, rows=3,
                               incarnation=phase1_b.host_meta.incarnation, holder=sampler_id)
    buffer2 = FileSampleBuffer(buf_store, batch_size=1)
    buffer2.refresh()

    # For Boat, pass sweep_fn=None to exercise real session_recovery._default_protected_sweep
    # (which invokes boat_labels.sweep_stale_incarnations with exclude_ids).
    plan = reconcile_and_probe(
        phase1_b,
        spec=spec,
        env=env,
        durable=durable,
        sampler_id=sampler_id,
        buffer_entries=buffer2.entries(),
        prompts=prompts2,
        emit=emit2,
        probe_fn=fleet.probe,
        teardown_fn=fleet.teardown,
        sweep_fn=None if provider == "boat" else fleet.sweep,
        run_label=run_label,
    )

    assert plan.reason == "recovered"
    assert len(plan.recovered_groups) == 1
    assert plan.reattached_trials == 3
    assert plan.failed_trials == 1
    assert plan.preserved_turns == 3
    assert plan.swept_orphans == 1
    assert plan.keep_positions == frozenset({pos_g0})
    assert prompts2.still_holds(pos_g0) is True
    assert prompts2.still_holds(pos_unkept) is False
    # Verify unregistered orphan was swept while all 3 surviving sandboxes were protected.
    if provider == "boat":
        assert orphan_handle.sandbox_id in fleet.boat.deleted
    else:
        assert orphan_handle.sandbox_id in fleet.swept_ids
    for s_idx in (0, 1, 2):
        assert slot_to_sid[s_idx] in plan.protected_sandbox_ids
    assert slot_to_sid[3] in fleet.torn_down_ids

    # (b1) Inject Engine SIGKILL (exit 137) -> EngineAgent fast recovery from /dev/shm (0 store downloads)
    store_bytes_before_heal = releases.downloaded_bytes
    engine.crash()
    engine.last_exit = {"returncode": -9, "exit_code": 137, "signal": "SIGKILL"}
    assert engine_agent.heal_once() == "restarted"
    assert releases.resolved == [(1, False)]  # ZERO object-store download!
    assert releases.downloaded_bytes == store_bytes_before_heal
    skipped_store_bytes = releases.release_bytes(r1)
    assert skipped_store_bytes > 64 * 1024
    assert engine_agent.state()["checked"] is True
    assert engine_agent.state()["served"]["version"] == 1
    restarted_ev = [e for e in agent_tape if e["event"] == ea.RESTARTED_EVENT][-1]
    assert restarted_ev["fast_cache_hit"] == "shm"
    assert isinstance(restarted_ev["heal_s"], float) and restarted_ev["heal_s"] >= 0.0

    # (b2) Prefetch r2 into /dev/shm and perform TurnSwitch turn-boundary weight switch (v1 -> v2)
    switch2 = TurnSwitch(engine, wait_s=1.0, emit=emit2)
    engine_agent.prefetch(_record(r2))
    assert _wait_on_disk(engine_agent, 2)["on_disk"]
    switch2.switch(lambda: engine_agent.load(_record(r2)), seq=2)
    engine_agent.mark_served(2)
    assert engine.served_version() == 2
    assert not fast_cache.entry_dir(r1.path).exists()  # old r1 pruned from /dev/shm
    assert fast_cache.entry_dir(r2.path).is_dir()  # active r2 resident in /dev/shm
    assert any(ev == SWITCH_EVENT and f.get("to_version") == 2 for ev, f in events2)

    # Phase 4: restore proxy on SAME port with SAME (trajectory_id, token) URLs, reattach & settle.
    render_exec2 = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="records-cpu")
    engine_exec2 = concurrent.futures.ThreadPoolExecutor(max_workers=8, thread_name_prefix="records-engine")
    proxy2 = RecordsProxy(
        switch2,
        template,
        model="policy",
        signed_sampling=SIGNED,
        engine_executor=engine_exec2,
        render_executor=render_exec2,
        streaming_mode=STREAMING_PASSTHROUGH,
        wal=phase1_b.wal,
    )
    recorder2 = ProxyTokenRecorder(proxy2, host="127.0.0.1", port=port, allow_compaction=True)
    harness2 = _E2EAgentHarness(fleet, pause_after_turn0=False, expected_initial=4)
    round2 = AgenticRound(
        engine,
        GroupWriter(buffer2, sampler_id),
        recorder=recorder2,
        harness=harness2,
        max_in_flight=4,
        max_response_len=8192,
        min_samples=4,
        infra_retries=1,
        weight_switch="turn",
        turn_switch=switch2,
        prompts=prompts2,
        sampling=SamplingParams(max_tokens=256, n=4),
        provenance=Provenance.of(engine.identity, sampler_id=sampler_id, sampling=SamplingParams(max_tokens=256, n=4)),
        emit=emit2,
        incarnation=phase1_b.host_meta.incarnation,
        wal=phase1_b.wal,
    )
    try:
        assert round2.recover_from_plan(plan) == 1
        round2.flush()
    finally:
        round2.close()
        render_exec2.shutdown(wait=True)
        engine_exec2.shutdown(wait=True)
        phase1_b.wal.mark_clean_stop()
        phase1_b.wal.close()
        engine_agent.stop()

    # ------------------------------------------------------------------
    # Step 3: Exhaustive End-to-End Correctness, Parity & Resource Checks
    # ------------------------------------------------------------------
    # 1. Surviving sandboxes reattached on EXACT original URLs; dead slot 3 retried once.
    assert len(harness2.reattached_tids) == 3
    assert len(harness2.fresh_tids) == 1
    for tid, restored_url in harness2.reattached_urls.items():
        assert restored_url == harness1.initial_urls[tid], "reattached agent URL changed across restart!"

    # 2. Structured recovery event recorded cleanly.
    rec_events = [f for ev, f in events2 if ev == RECOVERED_EVENT]
    assert len(rec_events) == 1
    assert rec_events[0]["reattached_trials"] == 3
    assert rec_events[0]["failed_trials"] == 1
    assert rec_events[0]["swept_orphans"] == 1
    assert rec_events[0]["preserved_turns"] == 3
    assert rec_events[0]["recovery_s"] < 5.0

    # 3. Buffer samples: ZERO lost, ZERO duplicates, EXACT token-for-token parity with baseline!
    buffer2.refresh()
    entries = buffer2.entries()
    assert len(entries) == 1, f"expected 1 settled group (0 lost, 0 dup), got {len(entries)}"
    samples = decode_group(buffer2.read_payload(entries[0].payload_ref))
    assert len(samples) == 4, f"expected 4 samples (0 lost, 0 dup), got {len(samples)}"

    recovered_by_slot = {_extract_slot(s["metadata"]["trajectory_id"]): s for s in samples}
    assert set(recovered_by_slot) == {0, 1, 2, 3}
    for slot_idx in range(4):
        bs = base_by_slot[slot_idx]
        rs = recovered_by_slot[slot_idx]
        assert rs["tokens"] == bs["tokens"], f"slot {slot_idx} TITO token_ids mismatch"
        assert rs["response_length"] == bs["response_length"], f"slot {slot_idx} response_length mismatch"
        assert rs["loss_mask"] == bs["loss_mask"], f"slot {slot_idx} loss_mask mismatch"
        assert rs["rollout_log_probs"] == bs["rollout_log_probs"], f"slot {slot_idx} logprobs mismatch"
        assert np.array_equal(rs[ROLLOUT_ROUTED_EXPERTS], bs[ROLLOUT_ROUTED_EXPERTS]), f"slot {slot_idx} R3 mismatch"
        assert np.array_equal(rs[ROLLOUT_TOP_LOGPROBS_IDS], bs[ROLLOUT_TOP_LOGPROBS_IDS]), f"slot {slot_idx} top_ids mismatch"
        assert np.array_equal(rs[ROLLOUT_TOP_LOGPROBS], bs[ROLLOUT_TOP_LOGPROBS]), f"slot {slot_idx} top_lp mismatch"
        assert rs["reward"] == bs["reward"] == 1.0
        assert rs["metadata"]["agent_turns"] == 2
        if slot_idx in (0, 1, 2):
            # Reattached slots: Turn 0 ran on v1 (Boot 1), Turn 1 ran on v2 (after TurnSwitch)
            assert rs["metadata"]["weight_version"] == engine_weight_version(1)
            assert rs["metadata"]["final_weight_version"] == engine_weight_version(2)
        else:
            # Retried slot 3: both turns ran fresh on v2 after TurnSwitch
            assert rs["metadata"]["weight_version"] == engine_weight_version(2)
            assert rs["metadata"]["final_weight_version"] == engine_weight_version(2)

    # 4. render_executor & ChatTemplate RLock invariants + event-loop responsiveness.
    with threads_lock:
        assert render_threads, "expected template renders to be recorded"
        assert all(name.startswith("records-cpu") for name in render_threads), render_threads
    max_jitter_ms = (max(loop_jitters_s) * 1000.0) if loop_jitters_s else 0.0
    assert max_jitter_ms < 80.0, f"event loop stalled for {max_jitter_ms:.2f} ms"
    assert template._pieces_bytes <= template.PIECE_MEMO_BYTES
    assert template._pieces_bytes == sum(
        sys.getsizeof(t) + sys.getsizeof(ids) + 160 for (t, _), ids in template._pieces.items()
    )

    # 5. Zero leaks: 0 sandboxes, 0 AgentENV tracker leaks, 0 WAL sidecar blobs, 0 /dev/shm residue.
    assert fleet.live_count() == 0, f"leaked sandboxes on {provider}"
    if provider == "agentenv":
        assert held_count() == base_agentenv_held, "AgentENV _TRACKER leaked live sandbox entry"
    assert not fast_cache.engine_root.exists(), f"/dev/shm residue left at {fast_cache.engine_root}"
    with SessionWAL(wal_dir) as wal_check:
        assert wal_check.list_groups(statuses=(GROUP_ACTIVE,)) == []
        assert len(wal_check.list_groups(statuses=(GROUP_SETTLED,))) == 1
        remaining_blobs = list((wal_dir / "blobs").rglob("*.npy"))
        assert remaining_blobs == [], f"leaked WAL sidecar blobs: {remaining_blobs}"

    # Emit structured quantitative telemetry line for acceptance report inspection (pytest -s).
    metrics = {
        "provider": provider,
        "recovery_s": rec_events[0]["recovery_s"],
        "max_loop_jitter_ms": round(max_jitter_ms, 2),
        "fast_cache_hit": restarted_ev["fast_cache_hit"],
        "heal_s": restarted_ev["heal_s"],
        "skipped_store_bytes": skipped_store_bytes,
        "lost_samples": 0,
        "duplicate_samples": 0,
        "reattached_trials": len(harness2.reattached_tids),
        "retried_trials": len(harness2.fresh_tids),
        "swept_orphans": plan.swept_orphans,
        "remaining_sandboxes": fleet.live_count(),
        "remaining_shm_files": 0,
        "remaining_wal_blobs": len(remaining_blobs),
    }
    print(f"\n[E2E-METRICS] {json.dumps(metrics, sort_keys=True)}")


def _run_ignoring_cancel(round_obj: AgenticRound, rid: int) -> None:
    try:
        round_obj(rid)
    except Exception:
        pass


# ------------------------------------------------------------------ Task 6.1b: Pre/Post Delta Fence + 64 GiB SHM Guardrail
def test_post_restart_passthrough_sse_fence_wal_atomicity_and_64gib_shm_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify cross-module fault fences on a restored WAL trajectory running over
    ``RecordsProxy(streaming_mode="passthrough", render_executor=..., wal=...)`` ->
    ``TurnSwitch`` -> ``EnginePool`` plus the 64 GiB ``/dev/shm`` guardrail:

    1. Pre-emit ``TurnSwitch`` abort during a restored streaming turn seamlessly replays
       on v2 with zero duplicate text to the client and stamps ``policy_version=2`` in WAL;
    2. Post-emit engine crash / abort AFTER the first visible SSE delta writes a protocol
       SSE ``error`` event, raises ``StreamAbortedAfterEmit`` (never silently replays on
       another pool member), and commits ZERO dirty ``TurnRecord`` to WAL so a clean client
       retry succeeds with zero TITO drift;
    3. ``WeightFastCache`` on a 64 GiB ``/dev/shm`` container encountering a 207 GB K3.1
       release falls back to local NVMe without writing a single byte to ``/dev/shm``.
    """
    template, _, _ = _make_kimi_k3_template(monkeypatch, "_e2e_k3_fence")
    wal_dir = tmp_path / "wal-fence"
    port = _free_port()

    class _FencePoolMember(_CrashableStreamingK3Engine):
        pool_member = True

        def __init__(self, eid: str) -> None:
            super().__init__(template)
            self.eid = eid
            self.mode = "normal"  # "pre_emit_block" | "post_emit_crash" | "normal"
            self.entered = threading.Event()
            self.release = threading.Event()
            self.first_emitted = threading.Event()
            self.start(None, 1)

        def generate_tokens_stream(
            self,
            prompts: Sequence[Sequence[int]],
            sampling: SamplingParams,
            *,
            stop_token_ids: Sequence[int] = (),
            on_delta: Callable[[Sequence[int]], None] | None = None,
        ) -> list[list[Completion]]:
            self.calls += 1
            if self.mode == "pre_emit_block" and self.served_version() == 1:
                self.entered.set()
                self.release.wait(10.0)
                raise EngineUnavailable(f"{self.eid} aborted before first delta", status=0)
            if self.mode == "post_emit_crash":
                comp, comp_ids = self._build_completion(prompts[0])
                # Emit enough tokens to cross </think> and produce a visible delta.
                cut = max(4, len(comp_ids) // 2)
                if on_delta is not None:
                    on_delta(comp_ids[:cut])
                self.first_emitted.set()
                self.crash()
                raise EngineUnavailable(f"{self.eid} exit 137 after first delta", status=0)
            return super().generate_tokens_stream(
                prompts, sampling, stop_token_ids=stop_token_ids, on_delta=on_delta)

        def abort_generations(self) -> None:
            self.release.set()

    async def scenario() -> None:
        import aiohttp

        # Boot 1: commit Turn 0 to WAL, then simulate crash.
        wal1 = SessionWAL(wal_dir)
        wal1.init_or_resume_host(
            run_prefix="run-fence", sampler_id="host-0", incarnation="inc-f1",
            proxy_listen=f"127.0.0.1:{port}",
        )
        m1_boot1 = _FencePoolMember("e0")
        proxy1 = RecordsProxy(
            m1_boot1, template, model="policy", signed_sampling=SIGNED,
            streaming_mode=STREAMING_PASSTHROUGH, wal=wal1,
        )
        rec1 = ProxyTokenRecorder(proxy1, host="127.0.0.1", port=port, allow_compaction=True)
        ep = await rec1.open("traj-f0", {"temperature": 1.0, "top_p": 1.0}, group_key="r0:f0")
        tok = rec1.token("traj-f0")
        wal1.upsert_group(
            "r0:f0", rollout_id=0, position=0, dispense_position=None,
            item={"prompt_id": "f0", "prompt": "solve", "metadata": {}}, group_version=1,
            started_at=1.0, status=GROUP_ACTIVE,
        )
        wal1.upsert_trial("traj-f0", group_key="r0:f0", slot_index=0, attempt=0, proxy_token=tok, status="RUNNING")
        h0 = [{"role": "user", "content": "[slot=0][turn=0] start"}]
        msg0, _, _ = await _post_chat_stream(ep, h0)
        await rec1.aclose()
        wal1.close()

        # Boot 2: restore trajectory into TurnSwitch(EnginePool) + RecordsProxy(passthrough, render_executor)
        wal2 = SessionWAL(wal_dir)
        wal2.init_or_resume_host(
            run_prefix="run-fence", sampler_id="host-0", incarnation="inc-f2",
            proxy_listen=f"127.0.0.1:{port}",
        )
        snap = wal2.load_trial("traj-f0", load_arrays=True)
        assert snap is not None and len(snap.sessions) == 1

        p0 = _FencePoolMember("e0")
        p1 = _FencePoolMember("e1")
        p0.mode = "pre_emit_block"
        p1.mode = "pre_emit_block"
        pool = EnginePool({"e0": p0, "e1": p1}, probe_interval_s=None)
        pool.start(None, 1)
        sw = TurnSwitch(pool, wait_s=0.0)

        render_exec = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="records-cpu")
        engine_exec = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="records-engine")
        proxy2 = RecordsProxy(
            sw, template, model="policy", signed_sampling=SIGNED,
            engine_executor=engine_exec, render_executor=render_exec,
            streaming_mode=STREAMING_PASSTHROUGH, wal=wal2,
        )
        rec2 = ProxyTokenRecorder(proxy2, host="127.0.0.1", port=port, allow_compaction=True)
        try:
            restored_ep = await rec2.restore(
                "traj-f0", snap.trial.proxy_token, {"temperature": 1.0, "top_p": 1.0},
                sessions=snap.sessions, group_key="r0:f0", start_server=False,
            )
            await rec2.start()
            assert restored_ep == ep

            # Case 1: Pre-emit TurnSwitch abort replays cleanly on v2!
            tc_id = msg0["tool_calls"][0]["id"]
            h1 = [*h0, msg0, {"role": "tool", "tool_call_id": tc_id, "content": "[slot=0][turn=1] ok"}]
            req_task = asyncio.create_task(_post_chat_stream(ep, h1))
            await asyncio.to_thread(lambda: p0.entered.wait(5.0) or p1.entered.wait(5.0))
            assert p0.entered.is_set() or p1.entered.is_set()
            await asyncio.to_thread(lambda: sw.switch(lambda: pool.load(Path("r2"), 2), seq=2))
            msg1, _, _ = await req_task
            assert "Resolved slot 0 turn 1 cleanly." in msg1["content"]
            assert sw.resent_total == 1
            wal_after_pre = wal2.load_trial("traj-f0", load_arrays=False)
            assert wal_after_pre is not None
            turns_seg0 = wal_after_pre.sessions[0].turns_by_segment[0]
            assert len(turns_seg0) == 2
            assert turns_seg0[0].policy_version == 1 and turns_seg0[1].policy_version == 2

            # Case 2: Post-emit crash after first visible delta -> SSE error, NO silent replay, 0 dirty WAL rows!
            calls_before = p0.calls + p1.calls
            p0.mode = "post_emit_crash"
            p1.mode = "post_emit_crash"
            h2 = [*h1, msg1, {"role": "user", "content": "[slot=0][turn=2] final"}]
            async with aiohttp.ClientSession() as client:
                async with client.post(
                    f"{ep}/chat/completions",
                    json={"model": "policy", "messages": h2, "tools": TOOLS, "stream": True},
                ) as resp:
                    assert resp.status == 200
                    err_raw = await resp.text()
            assert "error" in err_raw.lower()
            # Exactly ONE engine call attempted (ZERO silent failover/replay after first delta!).
            assert (p0.calls + p1.calls) == calls_before + 1
            # WAL must still have only the 2 committed turns (zero dirty partial turn!).
            wal_after_post = wal2.load_trial("traj-f0", load_arrays=False)
            assert wal_after_post is not None
            assert len(wal_after_post.sessions[0].turns_by_segment[0]) == 2

            # Revive healthy member and confirm clean client retry succeeds with zero TITO drift.
            p0.mode = "normal"
            p1.mode = "normal"
            p0.start(None, 2)
            p1.start(None, 2)
            pool.mark_up("e0")
            pool.mark_up("e1")
            msg2, _, _ = await _post_chat_stream(ep, h2)
            assert "Resolved slot 0 turn 2 cleanly." in msg2["content"]
            recs = proxy2.records("traj-f0")
            assert len(recs["sessions"][0]["samples"][0]["turns"]) == 3
            assert recs["counters"].get("render_drift_turns", 0) == 0
        finally:
            await rec2.aclose()
            render_exec.shutdown(wait=True)
            engine_exec.shutdown(wait=True)
            wal2.close()

    asyncio.run(scenario())

    # Guardrail check: 64 GiB /dev/shm container encountering a 207 GB K3.1 release falls back cleanly to NVMe.
    nvme_dir = tmp_path / "nvme_207g" / "r9-v9"
    nvme_dir.mkdir(parents=True)
    (nvme_dir / "model-00001.safetensors").write_bytes(b"placeholder")
    rel_207g = PolicyRelease(
        seq=9, version=9, policy_hash="k31-full-207g", path="r9-v9",
        files={"model-00001.safetensors": 207 * wfc.GIB},
    )
    fallback_events: list[dict[str, Any]] = []
    fc_64g = wfc.WeightFastCache(
        wfc.FastCacheConfig(
            enabled=True,
            shm_dir=tmp_path / "shm_64g",
            max_shm_gib=48.0,
            min_shm_free_gib=8.0,
            min_host_available_gib=64.0,
        ),
        engine_id="eng-k31",
        store_key="k31",
        emit=lambda ev, **f: fallback_events.append({"event": ev, **f}),
        statvfs=_statvfs_gib(64.0, total_gib=64.0),
        meminfo=_mem_gib(512.0),
        release_memory=lambda: None,
    )
    res = fc_64g.stage(rel_207g, nvme_dir)
    assert res.tier == wfc.TIER_NVME and res.directory == nvme_dir
    assert not (tmp_path / "shm_64g").exists()
    assert any(e["event"] == wfc.FALLBACK_EVENT for e in fallback_events)
