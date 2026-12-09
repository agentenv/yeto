"""End-to-end crash-recovery and fault-injection tests for durable SessionHost (C4 PR-4b).

Pure-CPU, deterministic tests (no HF Hub downloads or external containers) covering:
* Gateway WAL persistence hooks and ``restore_trajectory`` across multi-turn TITO
  streams with R3 ``routed_experts``, ``top_logprobs``, and CompactionRL segments;
* ``replay_retries`` across crash/restart without duplicate engine calls or forks;
* Aborted / mid-flight engine failures never leaving dirty ``TurnRecord`` rows;
* Full 4-stage crash recovery state machine (Phase 1 WAL lock/validation/incarnation
  continuity, Phase 2 buffer deduplication & dispenser ``keep_positions``, Phase 3
  concurrent sandbox probing & protected stale sweep, Phase 4 gateway restoration &
  hot reattach with ``DetachedAgentSentinel`` + ``infra_retries``);
* Crash after ``FileSampleBuffer`` write before WAL settle (idempotent dedup);
* Crash after dispenser lease takeover by another island (safe abandon + cleanup);
* Crash exceeding ``max_recovery_age_s`` (refuse recovery, abandon stale groups);
* Corrupted SQLite WAL quarantine & single-trial sidecar corruption isolation;
* WAL metadata mismatch refusal & fenced shard lease refusal;
* Default non-durable mode (``durable`` unset or ``enabled: false``): zero WAL files.
"""

from __future__ import annotations

import asyncio
import json
import socket
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from yeto.rl.adapters.sampler_engines.fake import FakeEngine
from yeto.rl.agentic import AgentTask, Outcome, TrialVerdict
from yeto.rl.compaction import CompactionConfig
from yeto.rl.engine.agentic_round import AgenticRound
from yeto.rl.engine.buffer_payload import GroupWriter, decode_group
from yeto.rl.engine.engine_sampler import PromptItem, dispense_position, engine_weight_version
from yeto.rl.engine.incarnation_lease import IncarnationLease
from yeto.rl.engine.resume import CheckpointStore
from yeto.rl.engine.sample_buffer import FileSampleBuffer
from yeto.rl.engine.sampler_engine import Completion, Provenance, SamplerEngineError, SamplingParams
from yeto.rl.engine.session_host import DurableConfig, parse_session_host
from yeto.rl.engine.session_recovery import (
    LOST_WAL_CORRUPTED,
    RECOVERED_EVENT,
    WAL_QUARANTINED_EVENT,
    check_lease_continuity,
    phase1_open_wal,
    reconcile_and_probe,
)
from yeto.rl.engine.session_wal import (
    GROUP_ABANDONED,
    GROUP_ACTIVE,
    GROUP_SETTLED,
    TRIAL_COMPLETED,
    TRIAL_RUNNING,
    SessionWAL,
    SessionWALMismatchError,
    path_secret_digest,
)
from yeto.rl.engine.store_dispense import StoreDispensedPrompts
from yeto.rl.harness.chat_templates import TemplateSpec
from yeto.rl.harness.gateway.proxy import RecordsProxy
from yeto.rl.harness.gateway.recorder import ProxyTokenRecorder
from yeto.rl.harness.harbor.capacity import SandboxLimits
from yeto.rl.harness.harbor.trial import HarborHarness
from yeto.sandbox.handle import (
    SANDBOX_HANDLE_CALLBACK,
    DetachedAgentSentinel,
    ProbeResult,
    SandboxHandle,
    poll_detached_agent,
)

pytest.importorskip("aiohttp")

SIGNED = {"temperature": 1.0, "top_p": 1.0, "max_tokens": 128}
STOP_TOKEN = "<|end|>"
STOP_ID = 256


# -- lightweight deterministic ChatTemplate & FakeEngine helpers --------------


class _ByteChatTemplate:
    """Zero-dependency byte-level ChatTemplate for deterministic CPU TITO tests."""

    def __init__(self) -> None:
        self.spec = TemplateSpec(
            name="fake-byte-chat",
            tokenizer="fake",
            stop_tokens=(STOP_TOKEN,),
            parser=self.parse,
            verified="fake-byte-chat",
            keeps_history_reasoning=True,
        )
        self.stop_token_ids = (STOP_ID,)

    def render(self, messages: list[dict[str, Any]], *, tools: Any = None, add_generation_prompt: bool = False) -> str:
        parts: list[str] = []
        if tools:
            parts.append(f"<tools>{json.dumps(tools, sort_keys=True)}</tools>\n")
        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content") or ""
            parts.append(f"<{role}>{content}{STOP_TOKEN}\n")
        if add_generation_prompt:
            parts.append("<assistant>")
        return "".join(parts)

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        chunks = text.split(STOP_TOKEN)
        for idx, chunk in enumerate(chunks):
            out.extend(chunk.encode("utf-8"))
            if idx + 1 < len(chunks):
                out.append(STOP_ID)
        return out

    def text_ids(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        buf = bytearray()
        parts: list[str] = []
        for tid in ids:
            if int(tid) == STOP_ID:
                if buf:
                    parts.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                parts.append(STOP_TOKEN)
            else:
                buf.append(int(tid) & 0xFF)
        if buf:
            parts.append(buf.decode("utf-8", errors="replace"))
        return "".join(parts)

    def stop_text(self, token_id: int) -> str | None:
        return STOP_TOKEN if int(token_id) == STOP_ID else None

    def parse(self, text: str) -> dict[str, Any]:
        return {"role": "assistant", "content": text}


class _R3TopKScriptedEngine(FakeEngine):
    """FakeEngine that produces deterministic scripted replies with R3 + top-K arrays."""

    def __init__(self, template: _ByteChatTemplate, replies: list[str], *,
                 fail_on_call: set[int] | None = None, with_r3: bool = True,
                 max_model_len: int = 4096) -> None:
        self._template = template
        self._replies = list(replies)
        self._fail_on_call = set(fail_on_call or ())
        self._with_r3 = with_r3
        self.calls = 0
        super().__init__(max_model_len=max_model_len)
        self.start(None, 3)

    def generate_tokens(self, prompt_ids: list[list[int]], sampling: SamplingParams, *,
                        stop_token_ids: tuple[int, ...] = ()) -> list[list[Completion]]:
        del sampling, stop_token_ids
        self.calls += 1
        if self.calls in self._fail_on_call:
            raise SamplerEngineError(f"injected engine failure on call {self.calls}")
        text = self._replies.pop(0) if self._replies else f"reply-{self.calls}"
        comp_ids = tuple(self._template.encode(text + STOP_TOKEN))
        logprobs = tuple(-0.1 * ((i % 5) + 1) for i in range(len(comp_ids)))
        p_ids = tuple(prompt_ids[0])
        top_ids = np.arange(len(comp_ids) * 2, dtype=np.int32).reshape(len(comp_ids), 2)
        top_lp = np.full((len(comp_ids), 2), -0.25, dtype=np.float32)
        r3 = None
        if self._with_r3:
            rows = max(1, len(p_ids) + len(comp_ids) - 1)
            r3 = (np.arange(rows * 4, dtype=np.uint16).reshape(rows, 2, 2) + self.calls).astype(np.uint16)
        return [[Completion(
            text=text,
            token_ids=comp_ids,
            logprobs=logprobs,
            finish_reason="stop",
            prompt_token_ids=p_ids,
            weight_version=self.served_version(),
            top_logprobs_ids=top_ids,
            top_logprobs=top_lp,
            routed_experts=r3,
        )]]


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _seed_wal_group_and_trial(wal: SessionWAL, *, group_key: str = "r0:p0", trajectory_id: str = "t0",
                              proxy_token: str = "tok-0", slot_index: int = 0) -> None:
    wal.upsert_group(
        group_key,
        rollout_id=0,
        position=0,
        dispense_position=None,
        item={"prompt_id": "p0", "prompt": "solve", "metadata": {}},
        group_version=3,
        started_at=100.0,
        status=GROUP_ACTIVE,
    )
    wal.upsert_trial(
        trajectory_id,
        group_key=group_key,
        slot_index=slot_index,
        attempt=0,
        proxy_token=proxy_token,
        status=TRIAL_RUNNING,
    )


async def _post_chat(endpoint: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
    import aiohttp

    async with aiohttp.ClientSession() as client:
        async with client.post(
            f"{endpoint}/chat/completions",
            json={"model": "policy", "messages": messages, "stream": False},
        ) as resp:
            body = await resp.json()
            assert resp.status == 200, f"unexpected HTTP {resp.status}: {body}"
            return body


# -- Task 4.3: Gateway WAL hooks & restore_trajectory -------------------------


def test_gateway_wal_restore_multiturn_tito_r3_and_top_logprobs_parity(tmp_path):
    """Restoring a multi-turn trajectory from WAL and sending turn k+1 to the EXACT
    original URL yields zero drift and token-for-token identical records/R3/top-K
    compared to an uninterrupted baseline."""
    template = _ByteChatTemplate()
    replies = ["step one output", "step two output", "final step three output"]
    user_turns = [
        [{"role": "user", "content": "solve the bug"}],
        [{"role": "user", "content": "tool result 1"}],
        [{"role": "user", "content": "tool result 2"}],
    ]

    # 1. Uninterrupted baseline (3 turns in one live proxy).
    async def run_baseline() -> dict[str, Any]:
        engine = _R3TopKScriptedEngine(template, list(replies))
        proxy = RecordsProxy(engine, template, model="policy", signed_sampling=SIGNED)
        recorder = ProxyTokenRecorder(proxy, host="127.0.0.1", port=0, allow_compaction=True)
        try:
            endpoint = await recorder.open("traj-base", {"temperature": 1.0, "top_p": 1.0}, group_key="r0:p0")
            history: list[dict[str, Any]] = []
            for turn_msgs in user_turns:
                history = [*history, *turn_msgs]
                resp = await _post_chat(endpoint, history)
                history = [*history, resp["choices"][0]["message"]]
            return proxy.records("traj-base")
        finally:
            await recorder.aclose()

    baseline = asyncio.run(run_baseline())

    # 2. Crash after turn 2, restore from WAL into a brand-new proxy on the SAME port, send turn 3.
    port = _free_port()
    wal_dir = tmp_path / "wal"

    async def run_crash_and_restore() -> tuple[dict[str, Any], int]:
        # Boot 1: turns 0 and 1 committed to WAL, then crash (close without settle/forget).
        wal1 = SessionWAL(wal_dir)
        wal1.init_or_resume_host(
            run_prefix="run-tito", sampler_id="host-0", incarnation="inc-1",
            proxy_listen=f"127.0.0.1:{port}",
        )
        engine1 = _R3TopKScriptedEngine(template, list(replies[:2]))
        proxy1 = RecordsProxy(engine1, template, model="policy", signed_sampling=SIGNED, wal=wal1)
        recorder1 = ProxyTokenRecorder(proxy1, host="127.0.0.1", port=port, allow_compaction=True)
        endpoint = await recorder1.open("traj-crash", {"temperature": 1.0, "top_p": 1.0}, group_key="r0:p0")
        orig_token = recorder1.token("traj-crash")
        _seed_wal_group_and_trial(wal1, group_key="r0:p0", trajectory_id="traj-crash", proxy_token=orig_token)

        history: list[dict[str, Any]] = []
        for turn_msgs in user_turns[:2]:
            history = [*history, *turn_msgs]
            resp = await _post_chat(endpoint, history)
            history = [*history, resp["choices"][0]["message"]]

        # Simulate SIGKILL: drop HTTP server and WAL connection without settling or forgetting.
        await recorder1.aclose()
        wal1.close()

        # Boot 2: brand-new WAL handle + brand-new RecordsProxy on the exact same port.
        wal2 = SessionWAL(wal_dir)
        meta2, continued = wal2.init_or_resume_host(
            run_prefix="run-tito", sampler_id="host-0", incarnation="inc-2",
            proxy_listen=f"127.0.0.1:{port}",
        )
        assert continued is True and meta2.incarnation == "inc-1" and meta2.epoch == 2
        snap = wal2.load_trial("traj-crash", load_arrays=True)
        assert snap is not None and len(snap.sessions) == 1
        # Verify earlier turn's R3 was evicted when turn 1 committed.
        seg0_turns = snap.sessions[0].turns_by_segment[0]
        assert len(seg0_turns) == 2
        assert seg0_turns[0].routed_experts is None
        assert seg0_turns[1].routed_experts is not None

        engine2 = _R3TopKScriptedEngine(template, list(replies[2:]))
        engine2.calls = 2  # keep deterministic R3 offset identical to baseline turn 3
        proxy2 = RecordsProxy(engine2, template, model="policy", signed_sampling=SIGNED, wal=wal2)
        recorder2 = ProxyTokenRecorder(proxy2, host="127.0.0.1", port=port, allow_compaction=True)
        try:
            restored_ep = await recorder2.restore(
                "traj-crash",
                snap.trial.proxy_token,
                {"temperature": 1.0, "top_p": 1.0},
                sessions=snap.sessions,
                group_key="r0:p0",
                start_server=False,
            )
            await recorder2.start()
            assert restored_ep == endpoint  # exact same /t/{tid}/{token}/v1 URL!

            # Agent sends turn 3 to the EXACT original URL.
            history = [*history, *user_turns[2]]
            resp3 = await _post_chat(endpoint, history)
            assert resp3["choices"][0]["message"]["content"] == replies[2]

            recs = proxy2.records("traj-crash")
            blobs_after_settle = wal2.settle_group("r0:p0", status=GROUP_SETTLED, purge_blobs=True)
            assert blobs_after_settle > 0
            remaining_blobs = list((wal_dir / "blobs").rglob("*.npy"))
            return recs, len(remaining_blobs)
        finally:
            await recorder2.aclose()
            wal2.close()

    recovered, remaining_blobs = asyncio.run(run_crash_and_restore())
    assert remaining_blobs == 0

    b_seg = baseline["sessions"][0]["samples"][0]
    r_seg = recovered["sessions"][0]["samples"][0]
    assert r_seg["token_ids"] == b_seg["token_ids"]
    assert r_seg["loss_mask"] == b_seg["loss_mask"]
    assert r_seg["logprobs"] == b_seg["logprobs"]
    assert recovered["counters"].get("render_drift_turns", 0) == 0
    assert len(r_seg["turns"]) == len(b_seg["turns"]) == 3
    for bt, rt in zip(b_seg["turns"], r_seg["turns"]):
        assert rt["prompt_added"] == bt["prompt_added"]
        assert rt["completion"] == bt["completion"]
        assert rt["logprobs"] == bt["logprobs"]
        assert np.array_equal(rt["top_ids"], bt["top_ids"])
        assert np.array_equal(rt["top_logprobs"], bt["top_logprobs"])
        if bt["routed_experts"] is None:
            assert rt["routed_experts"] is None
        else:
            assert np.array_equal(rt["routed_experts"], bt["routed_experts"])


def test_gateway_wal_restore_compaction_segments_and_replay_retries(tmp_path):
    """CompactionRL segment switch + ``replay_retries`` survive a crash: resending the
    last request replays the cached reply without invoking the engine or forking the
    compacted chain, and turn k+1 continues seamlessly on Segment 1."""
    template = _ByteChatTemplate()
    compaction = CompactionConfig(
        context_budget=360,
        t_comp=160,
        max_compactions=2,
        keep_recent_steps=1,
        summary_max_tokens=64,
        summary_prompt="Summarize briefly.",
        resume_template="Resume: {summary}",
        keep_task_message=False,
    )
    replies = [
        "initial analysis of the repo " + ("a" * 60),
        "<summary>checked repo and found root cause</summary>",
        "post compaction action reply",
        "post restart final action reply",
    ]
    wal_dir = tmp_path / "wal-compact"
    port = _free_port()

    async def run() -> None:
        wal1 = SessionWAL(wal_dir)
        wal1.init_or_resume_host(
            run_prefix="run-cmp", sampler_id="host-0", incarnation="inc-c",
            proxy_listen=f"127.0.0.1:{port}",
        )
        engine1 = _R3TopKScriptedEngine(template, list(replies[:3]), with_r3=True, max_model_len=512)
        proxy1 = RecordsProxy(
            engine1, template, model="policy", signed_sampling=SIGNED,
            compaction=compaction, wal=wal1,
        )
        recorder1 = ProxyTokenRecorder(proxy1, host="127.0.0.1", port=port, allow_compaction=True)
        endpoint = await recorder1.open("traj-cmp", {"temperature": 1.0, "top_p": 1.0}, group_key="r0:cmp")
        _seed_wal_group_and_trial(wal1, group_key="r0:cmp", trajectory_id="traj-cmp",
                                  proxy_token=recorder1.token("traj-cmp"))

        # Turn 0 (Segment 0)
        h0 = [{"role": "system", "content": "sys"}, {"role": "user", "content": "solve task " + ("u" * 35)}]
        r0 = await _post_chat(endpoint, h0)
        # Turn 1 triggers compaction (KIND_SUMMARY in Seg 0 -> opens Seg 1 -> KIND_ACTION in Seg 1)
        h1 = [*h0, r0["choices"][0]["message"], {"role": "user", "content": "large tool output " + ("t" * 90)}]
        r1 = await _post_chat(endpoint, h1)
        assert r1["choices"][0]["message"]["content"] == replies[2]
        assert len(proxy1.records("traj-cmp")["sessions"][0]["samples"]) == 2
        await recorder1.aclose()
        wal1.close()

        # Crash before client received r1 -> restart and client resends h1!
        wal2 = SessionWAL(wal_dir)
        wal2.init_or_resume_host(
            run_prefix="run-cmp", sampler_id="host-0", incarnation="inc-new",
            proxy_listen=f"127.0.0.1:{port}",
        )
        snap = wal2.load_trial("traj-cmp", load_arrays=True)
        assert snap is not None and len(snap.sessions[0].segments) == 2

        engine2 = _R3TopKScriptedEngine(template, list(replies[3:]), with_r3=True, max_model_len=512)
        proxy2 = RecordsProxy(
            engine2, template, model="policy", signed_sampling=SIGNED,
            compaction=compaction, wal=wal2,
        )
        recorder2 = ProxyTokenRecorder(proxy2, host="127.0.0.1", port=port, allow_compaction=True)
        try:
            await recorder2.restore(
                "traj-cmp", snap.trial.proxy_token, {"temperature": 1.0, "top_p": 1.0},
                sessions=snap.sessions, group_key="r0:cmp",
            )
            # Client resends h1 -> served from restored replay_retries cache (0 engine calls!)
            replayed = await _post_chat(endpoint, h1)
            assert replayed["choices"][0]["message"]["content"] == replies[2]
            assert engine2.calls == 0

            # Client sends next turn h2 -> continues cleanly on Segment 1
            h2 = [*h1, replayed["choices"][0]["message"], {"role": "user", "content": "next ok"}]
            r2 = await _post_chat(endpoint, h2)
            assert r2["choices"][0]["message"]["content"] == replies[3]
            assert engine2.calls == 1

            recs = proxy2.records("traj-cmp")
            assert recs["gateway"]["retry_replays"] == 1
            assert recs["gateway"]["invalidated"] is None
            assert len(recs["sessions"][0]["samples"]) == 2
            assert recs["sessions"][0]["samples"][0]["summary_ok"] is True
            assert len(recs["sessions"][0]["samples"][1]["turns"]) == 2
            assert recs["counters"].get("render_drift_turns", 0) == 0
        finally:
            await recorder2.aclose()
            wal2.close()

    asyncio.run(run())


def test_gateway_wal_aborted_turn_produces_no_dirty_record(tmp_path):
    """A mid-flight engine error before commit leaves zero dirty TurnRecord in WAL."""
    template = _ByteChatTemplate()
    wal_dir = tmp_path / "wal-abort"

    async def run() -> None:
        wal1 = SessionWAL(wal_dir)
        wal1.init_or_resume_host(
            run_prefix="run-ab", sampler_id="host-0", incarnation="inc-a",
            proxy_listen="127.0.0.1:18080",
        )
        engine1 = _R3TopKScriptedEngine(template, ["turn 0 ok", "turn 1 never"], fail_on_call={2})
        proxy1 = RecordsProxy(engine1, template, model="policy", signed_sampling=SIGNED, wal=wal1)
        proxy1.open("traj-ab", group_key="r0:ab")
        tok = proxy1.token("traj-ab")
        _seed_wal_group_and_trial(wal1, group_key="r0:ab", trajectory_id="traj-ab", proxy_token=tok)

        h0 = [{"role": "user", "content": "hello"}]
        r0 = await proxy1.handle("chat", {"model": "policy", "messages": h0}, trajectory_id="traj-ab")
        h1 = [*h0, r0["choices"][0]["message"], {"role": "user", "content": "next"}]
        with pytest.raises(SamplerEngineError):
            await proxy1.handle("chat", {"model": "policy", "messages": h1}, trajectory_id="traj-ab")
        wal1.close()

        wal2 = SessionWAL(wal_dir)
        wal2.init_or_resume_host(
            run_prefix="run-ab", sampler_id="host-0", incarnation="inc-new",
            proxy_listen="127.0.0.1:18080",
        )
        snap = wal2.load_trial("traj-ab", load_arrays=True)
        assert snap is not None
        assert len(snap.sessions[0].turns_by_segment[0]) == 1  # only turn 0 committed!

        engine2 = _R3TopKScriptedEngine(template, ["turn 1 recovered"])
        proxy2 = RecordsProxy(engine2, template, model="policy", signed_sampling=SIGNED, wal=wal2)
        proxy2.restore_from_trial_snapshot(snap)
        r1 = await proxy2.handle("chat", {"model": "policy", "messages": h1}, trajectory_id="traj-ab")
        assert r1["choices"][0]["message"]["content"] == "turn 1 recovered"
        recs = proxy2.records("traj-ab")
        assert len(recs["sessions"][0]["samples"][0]["turns"]) == 2
        assert recs["counters"].get("render_drift_turns", 0) == 0
        wal2.close()

    asyncio.run(run())


# -- Task 4.4: 4-Stage Crash Recovery State Machine ---------------------------


@dataclass
class _FakeSandbox:
    handle: SandboxHandle
    alive: bool = True
    sentinel_state: str = "running"  # "running" | "exited" | "lost"
    exit_code: int = 0
    destroyed: bool = False
    history: list[dict[str, Any]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.history is None:
            self.history = []


class _FakeSandboxCluster:
    """In-memory sandbox fleet simulating live containers, dead containers, and stale orphans."""

    def __init__(self, *, run_label: str = "run-rec", shard: str = "host-0", inc: str = "inc-1") -> None:
        self.run_label = run_label
        self.shard = shard
        self.inc = inc
        self.boxes: dict[str, _FakeSandbox] = {}
        self.swept_ids: list[str] = []
        self.torn_down_ids: list[str] = []

    def create(self, sandbox_id: str, trajectory_id: str, *, compose_project: str | None = None,
               alive: bool = True, sentinel_state: str = "running") -> _FakeSandbox:
        handle = SandboxHandle(
            provider="remote-docker",
            sandbox_id=sandbox_id,
            run_label=self.run_label,
            shard=self.shard,
            incarnation=self.inc,
            trajectory_id=trajectory_id,
            endpoint="unix:///var/run/docker.sock",
            compose_project=compose_project or f"proj-{sandbox_id}",
        )
        box = _FakeSandbox(handle=handle, alive=alive, sentinel_state=sentinel_state)
        self.boxes[sandbox_id] = box
        return box

    async def probe(self, handle: SandboxHandle, timeout_s: float = 15.0) -> ProbeResult:
        del timeout_s
        box = self.boxes.get(handle.sandbox_id)
        if box is None or box.destroyed:
            return ProbeResult(alive=False, reason="not_found", state="missing", owner_matched=True)
        if not box.alive:
            return ProbeResult(alive=False, reason="stopped", state="exited", owner_matched=True)
        return ProbeResult(alive=True, reason="running", state="running", owner_matched=True)

    async def teardown(self, handle: SandboxHandle) -> None:
        box = self.boxes.get(handle.sandbox_id)
        self.torn_down_ids.append(handle.sandbox_id)
        if box is not None:
            box.alive = False
            box.destroyed = True

    def sweep(self, exclude_ids: frozenset[str], exclude_projects: frozenset[str]) -> int:
        removed = 0
        for sid, box in list(self.boxes.items()):
            if box.destroyed:
                continue
            if sid in exclude_ids or (box.handle.compose_project and box.handle.compose_project in exclude_projects):
                continue
            box.alive = False
            box.destroyed = True
            self.swept_ids.append(sid)
            removed += 1
        return removed


class _CrashInjectableHarness:
    """AgentHarness supporting durable handle capture, simulated crash pause, and hot reattach."""

    def __init__(self, cluster: _FakeSandboxCluster, *, pause_after_turn0: bool = False) -> None:
        self.cluster = cluster
        self.pause_after_turn0 = pause_after_turn0
        self.turn0_done: dict[str, asyncio.Event] = {}
        self.turn0_reached = 0
        self.all_turn0_ready: asyncio.Event | None = None
        self.expected_initial = 0
        self.reattached_tids: list[str] = []
        self.fresh_tids: list[str] = []

    async def run(self, task: AgentTask, endpoint: str) -> TrialVerdict:
        tid = task.trajectory_id
        self.fresh_tids.append(tid)
        box = self.cluster.create(f"sbx-{tid}", tid)
        cb = SANDBOX_HANDLE_CALLBACK.get()
        if cb is not None:
            cb(box.handle, DetachedAgentSentinel().exit_path)
        # Turn 0
        h0 = [{"role": "user", "content": f"task {task.task_id} for {tid}"}]
        r0 = await _post_chat(endpoint, h0)
        box.history = [*h0, r0["choices"][0]["message"]]
        if self.pause_after_turn0:
            self.turn0_reached += 1
            if self.all_turn0_ready is not None and self.turn0_reached >= self.expected_initial:
                self.all_turn0_ready.set()
            # Block until simulated SIGKILL / cancel (leaving sandbox alive!).
            await asyncio.sleep(300)
        # Turn 1 (normal completion for retried/fresh trials)
        h1 = [*box.history, {"role": "user", "content": "follow-up"}]
        await _post_chat(endpoint, h1)
        box.alive = False
        box.destroyed = True
        return TrialVerdict(rewards={"reward": 1.0})

    async def reattach(self, task: AgentTask, endpoint: str, handle: SandboxHandle, *,
                       sentinel_path: str | None = None) -> TrialVerdict:
        del sentinel_path
        tid = task.trajectory_id
        self.reattached_tids.append(tid)
        box = self.cluster.boxes[handle.sandbox_id]
        assert box.alive and not box.destroyed
        if box.sentinel_state != "exited":
            # Detached agent continues and sends Turn 1 to its exact original URL!
            h1 = [*box.history, {"role": "user", "content": "follow-up after restart"}]
            await _post_chat(endpoint, h1)
            box.sentinel_state = "exited"
            box.exit_code = 0
        box.alive = False
        box.destroyed = True
        return TrialVerdict(rewards={"reward": 1.0})


def _make_dispenser(tmp_path: Path, *, rows: int = 4, incarnation: str = "inc-1",
                    holder: str = "host-0") -> StoreDispensedPrompts:
    prompts_path = tmp_path / "prompts.jsonl"
    if not prompts_path.exists():
        lines = [
            json.dumps({
                "prompt": f"solve-{i}",
                "agent_task": {"task_id": f"task-{i}", "provider": "remote-docker", "agent": "pi"},
            })
            for i in range(rows)
        ]
        prompts_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    store = CheckpointStore(tmp_path / "store")
    return StoreDispensedPrompts.open(
        prompts_path,
        {"namespace": "ns-rec", "lease_s": 600.0, "passes": 1, "max_redo": 2},
        store=store,
        holder=holder,
        incarnation=incarnation,
        input_key="prompt",
        label_key=None,
        groups_per_round=1,
        task_key="agent_task",
    )


def test_four_stage_crash_recovery_reattach_retry_and_protected_sweep(tmp_path):
    """Full 4-stage crash recovery: 3 alive sandboxes protected & reattached (1 already
    EXITED while host was down, 2 continue Turn 1 on original URLs), 1 dead sandbox
    retried via infra_retries, 1 unregistered orphan swept, dispenser keep_positions
    preserved while unkept legacy claim released, final buffer matches clean group,
    sidecar blobs GC'd, and rl_session_host_recovered reports exact telemetry."""
    template = _ByteChatTemplate()
    wal_dir = tmp_path / "wal-4stage"
    buf_store = CheckpointStore(tmp_path / "buf")
    port = _free_port()
    durable = DurableConfig(enabled=True, wal_dir=str(wal_dir), reattach_timeout_s=10.0, max_recovery_age_s=600.0)
    cluster = _FakeSandboxCluster(run_label="run-4s", shard="host-0", inc="inc-1")
    spec = {"run_prefix": "run-4s", "sampler_id": "host-0", "agentic": {"task_defaults": {"provider": "remote-docker"}}}
    env = {"YETO_SANDBOX_RUN_LABEL": "run-4s", "YETO_SANDBOX_SHARD": "host-0"}

    # --- Boot 1: start round 0 (1 group of 4 trials), let all 4 finish Turn 0, then simulate SIGKILL.
    prompts1 = _make_dispenser(tmp_path, rows=4, incarnation="inc-1", holder="host-0")
    # Claim an extra slot (slot 1) that is NOT in WAL to verify Phase 2 releases unkept claims.
    items_g0 = prompts1(0)
    extra_unkept = prompts1(1)
    assert len(items_g0) == 1 and len(extra_unkept) == 1
    pos_g0 = dispense_position(items_g0[0])
    pos_unkept = dispense_position(extra_unkept[0])
    assert pos_g0 is not None and pos_unkept is not None

    phase1_a = phase1_open_wal(
        durable, run_prefix="run-4s", sampler_id="host-0", incarnation="inc-1",
        proxy_listen=f"127.0.0.1:{port}",
    )
    buffer1 = FileSampleBuffer(buf_store, batch_size=1)
    engine1 = _R3TopKScriptedEngine(template, [f"t0-reply-{k}" for k in range(16)])
    proxy1 = RecordsProxy(engine1, template, model="policy", signed_sampling=SIGNED, wal=phase1_a.wal)
    recorder1 = ProxyTokenRecorder(proxy1, host="127.0.0.1", port=port, allow_compaction=True)
    harness1 = _CrashInjectableHarness(cluster, pause_after_turn0=True)
    harness1.expected_initial = 4

    events1: list[tuple[str, dict[str, Any]]] = []
    round1 = AgenticRound(
        engine1,
        GroupWriter(buffer1, "host-0"),
        recorder=recorder1,
        harness=harness1,
        max_in_flight=4,
        max_response_len=1024,
        min_samples=4,
        infra_retries=1,
        prompts=lambda rid: items_g0 if rid == 0 else [],
        sampling=SamplingParams(max_tokens=128, n=4),
        provenance=Provenance.of(engine1.identity, sampler_id="host-0", sampling=SamplingParams(max_tokens=128, n=4)),
        emit=lambda ev, **f: events1.append((ev, f)),
        incarnation="inc-1",
        wal=phase1_a.wal,
    )

    async def wait_all_turn0() -> None:
        harness1.all_turn0_ready = asyncio.Event()
        if harness1.turn0_reached < 4:
            await asyncio.wait_for(harness1.all_turn0_ready.wait(), timeout=15.0)

    # Start round 0 in a worker thread, wait until all 4 trials persisted Turn 0 to WAL, then simulate crash.
    import threading

    def _run_boot1() -> None:
        try:
            round1(0)
        except Exception:
            pass

    t1 = threading.Thread(target=_run_boot1, daemon=True)
    t1.start()
    round1.loop.run(wait_all_turn0(), timeout=20.0)
    # Wait briefly for WAL turn commits to settle on all 4 trials before simulated crash.
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        snaps = phase1_a.wal.load_active_groups(load_arrays=False)
        if snaps and len(snaps[0].trials) == 4 and all(
            t.trial.sandbox_handle is not None and t.sessions and t.sessions[0].turns_by_segment.get(0)
            for t in snaps[0].trials
        ):
            break
        time.sleep(0.05)

    # Simulate SIGKILL: freeze WAL state immediately (no post-crash settle/cleanup touches WAL).
    round1.wal = None
    proxy1.wal = None
    proxy1.backend.wal = None
    phase1_a.wal.close()
    round1.close()
    t1.join(timeout=5.0)
    assert len(buffer1.entries()) == 0  # nothing written to buffer yet

    # Prepare post-crash cluster state:
    # - 3 surviving sandboxes (slot 0 already EXITED while host was down; slots 1 & 2 still RUNNING)
    # - 1 dead sandbox (slot 3 stopped)
    # - 1 unregistered stale orphan container from the old incarnation
    box_list = list(cluster.boxes.values())
    assert len(box_list) == 4
    box_list[0].sentinel_state = "exited"
    box_list[0].exit_code = 0
    box_list[3].alive = False
    orphan = cluster.create("sbx-orphan-unregistered", "old-unregistered", compose_project="proj-orphan", alive=True)

    # --- Boot 2: execute Phases 1-4 recovery and flush to settlement.
    events2: list[tuple[str, dict[str, Any]]] = []
    emit2 = lambda ev, **f: events2.append((ev, f))  # noqa: E731
    phase1_b = phase1_open_wal(
        durable, run_prefix="run-4s", sampler_id="host-0", incarnation="inc-fresh-unused",
        proxy_listen=f"127.0.0.1:{port}",
    )
    assert phase1_b.continued_incarnation is True
    assert phase1_b.host_meta.incarnation == "inc-1"
    assert phase1_b.host_meta.epoch == 2

    prompts2 = _make_dispenser(tmp_path, rows=4, incarnation=phase1_b.host_meta.incarnation, holder="host-0")
    buffer2 = FileSampleBuffer(buf_store, batch_size=1)
    buffer2.refresh()

    plan = reconcile_and_probe(
        phase1_b,
        spec=spec,
        env=env,
        durable=durable,
        sampler_id="host-0",
        buffer_entries=buffer2.entries(),
        prompts=prompts2,
        emit=emit2,
        probe_fn=cluster.probe,
        teardown_fn=cluster.teardown,
        sweep_fn=cluster.sweep,
        run_label="run-4s",
    )

    # Verify Phases 2 & 3 invariants before Phase 4 runs:
    assert plan.reason == "recovered"
    assert len(plan.recovered_groups) == 1
    assert plan.reattached_trials == 3
    assert plan.failed_trials == 1
    assert plan.preserved_turns == 3
    assert plan.keep_positions == frozenset({pos_g0})
    assert prompts2.still_holds(pos_g0) is True
    assert prompts2.still_holds(pos_unkept) is False  # unkept legacy claim released!
    # Unregistered orphan swept; 3 surviving sandboxes protected!
    assert orphan.handle.sandbox_id in cluster.swept_ids
    assert orphan.destroyed is True
    for alive_box in box_list[:3]:
        assert alive_box.handle.sandbox_id in plan.protected_sandbox_ids
        assert alive_box.handle.sandbox_id not in cluster.swept_ids
        assert alive_box.alive is True
    # Dead sandbox torn down idempotently.
    assert box_list[3].handle.sandbox_id in cluster.torn_down_ids

    # Phase 4: restore gateway, reattach 3 live trials, retry dead slot 3, settle group!
    engine2 = _R3TopKScriptedEngine(template, [f"post-restart-{k}" for k in range(16)])
    proxy2 = RecordsProxy(engine2, template, model="policy", signed_sampling=SIGNED, wal=phase1_b.wal)
    recorder2 = ProxyTokenRecorder(proxy2, host="127.0.0.1", port=port, allow_compaction=True)
    harness2 = _CrashInjectableHarness(cluster, pause_after_turn0=False)

    round2 = AgenticRound(
        engine2,
        GroupWriter(buffer2, "host-0"),
        recorder=recorder2,
        harness=harness2,
        max_in_flight=4,
        max_response_len=1024,
        min_samples=4,
        infra_retries=1,
        prompts=prompts2,
        sampling=SamplingParams(max_tokens=128, n=4),
        provenance=Provenance.of(engine2.identity, sampler_id="host-0", sampling=SamplingParams(max_tokens=128, n=4)),
        emit=emit2,
        incarnation=phase1_b.host_meta.incarnation,
        wal=phase1_b.wal,
    )
    try:
        recovered_count = round2.recover_from_plan(plan)
        assert recovered_count == 1
        round2.flush()
    finally:
        round2.close()
        phase1_b.wal.mark_clean_stop()
        phase1_b.wal.close()

    # Verify structured recovery event:
    rec_events = [f for ev, f in events2 if ev == RECOVERED_EVENT]
    assert len(rec_events) == 1
    assert rec_events[0]["recovered_groups"] == 1
    assert rec_events[0]["reattached_trials"] == 3
    assert rec_events[0]["failed_trials"] == 1
    assert rec_events[0]["preserved_turns"] == 3
    assert rec_events[0]["protected_sandboxes"] == 3
    assert rec_events[0]["kept_positions"] == 1
    assert rec_events[0]["swept_orphans"] == 1

    # Verify all 3 reattached + 1 retried trial completed and wrote 1 whole group of 4 samples:
    assert len(harness2.reattached_tids) == 3
    assert len(harness2.fresh_tids) == 1  # dead slot 3 retried cleanly!
    buffer2.refresh()
    entries = buffer2.entries()
    assert len(entries) == 1
    samples = decode_group(buffer2.read_payload(entries[0].payload_ref))
    assert len(samples) == 4
    assert all(s["reward"] == 1.0 for s in samples)

    # Verify WAL group settled and all sidecar blobs GC'd:
    with SessionWAL(wal_dir) as wal_check:
        assert wal_check.list_groups(statuses=(GROUP_ACTIVE,)) == []
        settled = wal_check.list_groups(statuses=(GROUP_SETTLED,))
        assert len(settled) == 1
        assert list((wal_dir / "blobs").rglob("*.npy")) == []


def test_crash_after_buffer_write_before_wal_settle_dedups_without_duplicate_sample(tmp_path):
    """If the host crashes after writing a group to FileSampleBuffer but before committing
    wal.settle_group, restart deduplicates against buffer.entries(), settles WAL & dispenser,
    cleans up sandboxes/blobs, and writes ZERO duplicate samples."""
    wal_dir = tmp_path / "wal-dedup"
    buf_store = CheckpointStore(tmp_path / "buf-dedup")
    durable = DurableConfig(enabled=True, wal_dir=str(wal_dir))
    cluster = _FakeSandboxCluster(run_label="run-dd", shard="host-0", inc="inc-1")
    prompts1 = _make_dispenser(tmp_path, rows=2, incarnation="inc-1", holder="host-0")
    items = prompts1(0)
    pos = dispense_position(items[0])
    assert pos is not None

    # Seed active WAL group + trial with R3 blob + live sandbox.
    phase1_a = phase1_open_wal(
        durable, run_prefix="run-dd", sampler_id="host-0", incarnation="inc-1",
        proxy_listen="127.0.0.1:18081",
    )
    box = cluster.create("sbx-dd-0", "inc-1-r0-row0-0")
    phase1_a.wal.upsert_group(
        f"r0:{items[0].prompt_id}",
        rollout_id=0,
        position=0,
        dispense_position=pos,
        item={"prompt_id": items[0].prompt_id, "prompt": items[0].prompt, "metadata": dict(items[0].metadata)},
        group_version=1,
        started_at=10.0,
        status=GROUP_ACTIVE,
    )
    phase1_a.wal.upsert_trial(
        "inc-1-r0-row0-0",
        group_key=f"r0:{items[0].prompt_id}",
        slot_index=0,
        attempt=0,
        proxy_token="tok-dd",
        sandbox_handle=box.handle.to_dict(),
        status=TRIAL_RUNNING,
    )
    phase1_a.wal.upsert_session("rec0", trajectory_id="inc-1-r0-row0-0", chain_id=0)
    phase1_a.wal.upsert_segment("rec0", 0)
    phase1_a.wal.record_turn(
        "rec0", 0, 0, kind="action", prompt_added=(1, 2), completion=(3, 4),
        logprobs=(-0.1, -0.2), finish_reason="stop", provenance={"sampler_id": "host-0"},
        routed_experts=np.ones((3, 2, 2), dtype=np.uint16),
    )

    # Write the group to FileSampleBuffer BEFORE crash (without calling wal.settle_group!).
    buffer = FileSampleBuffer(buf_store, batch_size=1)
    writer = GroupWriter(buffer, "host-0")
    writer.write(
        [{"tokens": [1, 2, 3, 4], "loss_mask": [0, 0, 1, 1], "rollout_log_probs": [-0.1, -0.2],
          "response_length": 2, "reward": 1.0, "status": "completed",
          "metadata": {"weight_version": engine_weight_version(1)}}],
        group_key=f"inc-1-r0-{items[0].prompt_id}",
        sampler_round={"sampler": "host-0", "incarnation": "inc-1", "rollout_id": 0,
                       "dispense_position": pos, "last": True},
    )
    phase1_a.wal.close()
    assert len(buffer.entries()) == 1

    # Restart and run Phases 1-3.
    events: list[tuple[str, dict[str, Any]]] = []
    phase1_b = phase1_open_wal(
        durable, run_prefix="run-dd", sampler_id="host-0", incarnation="inc-2",
        proxy_listen="127.0.0.1:18081",
    )
    prompts2 = _make_dispenser(tmp_path, rows=2, incarnation=phase1_b.host_meta.incarnation, holder="host-0")
    buffer.refresh()
    plan = reconcile_and_probe(
        phase1_b,
        spec={"run_prefix": "run-dd", "sampler_id": "host-0"},
        env={},
        durable=durable,
        sampler_id="host-0",
        buffer_entries=buffer.entries(),
        prompts=prompts2,
        emit=lambda ev, **f: events.append((ev, f)),
        probe_fn=cluster.probe,
        teardown_fn=cluster.teardown,
        sweep_fn=cluster.sweep,
        run_label="run-dd",
    )
    assert plan.deduped_groups == 1
    assert plan.recovered_groups == []
    assert plan.keep_positions == frozenset()
    assert box.destroyed is True
    assert list((wal_dir / "blobs").rglob("*.npy")) == []
    assert len(phase1_b.wal.list_groups(statuses=(GROUP_SETTLED,))) == 1
    assert len(buffer.entries()) == 1  # zero duplicates!
    phase1_b.wal.close()


def test_crash_after_dispenser_lease_lost_abandons_group_and_cleans_sandboxes(tmp_path):
    """When a crashed host's dispenser position was reassigned to another island, recovery
    marks the WAL group ABANDONED, cleans up its sandboxes and blobs, and writes nothing."""
    wal_dir = tmp_path / "wal-lease-lost"
    durable = DurableConfig(enabled=True, wal_dir=str(wal_dir))
    cluster = _FakeSandboxCluster(run_label="run-ll", shard="host-0", inc="inc-1")

    prompts1 = _make_dispenser(tmp_path, rows=2, incarnation="inc-1", holder="host-0")
    items = prompts1(0)
    pos = dispense_position(items[0])
    assert pos is not None
    # Simulate lease expiry & takeover by another sampler island "host-other":
    prompts1.ledger.fail(pos, 0, "expired", reason="test_expired")
    prompts_other = _make_dispenser(tmp_path, rows=2, incarnation="inc-other", holder="host-other")
    taken_other = prompts_other(0)
    assert any(dispense_position(it) == pos for it in taken_other)

    phase1_a = phase1_open_wal(
        durable, run_prefix="run-ll", sampler_id="host-0", incarnation="inc-1",
        proxy_listen="127.0.0.1:18082",
    )
    box = cluster.create("sbx-ll-0", "inc-1-r0-row0-0")
    phase1_a.wal.upsert_group(
        f"r0:{items[0].prompt_id}",
        rollout_id=0,
        position=0,
        dispense_position=pos,
        item={"prompt_id": items[0].prompt_id, "prompt": items[0].prompt, "metadata": dict(items[0].metadata)},
        status=GROUP_ACTIVE,
    )
    phase1_a.wal.upsert_trial(
        "inc-1-r0-row0-0",
        group_key=f"r0:{items[0].prompt_id}",
        slot_index=0,
        attempt=0,
        proxy_token="tok-ll",
        sandbox_handle=box.handle.to_dict(),
        status=TRIAL_RUNNING,
    )
    phase1_a.wal.close()

    phase1_b = phase1_open_wal(
        durable, run_prefix="run-ll", sampler_id="host-0", incarnation="inc-2",
        proxy_listen="127.0.0.1:18082",
    )
    prompts2 = _make_dispenser(tmp_path, rows=2, incarnation=phase1_b.host_meta.incarnation, holder="host-0")
    plan = reconcile_and_probe(
        phase1_b,
        spec={"run_prefix": "run-ll", "sampler_id": "host-0"},
        env={},
        durable=durable,
        sampler_id="host-0",
        buffer_entries=[],
        prompts=prompts2,
        emit=lambda ev, **f: None,
        probe_fn=cluster.probe,
        teardown_fn=cluster.teardown,
        sweep_fn=cluster.sweep,
        run_label="run-ll",
    )
    assert plan.abandoned_groups == 1
    assert plan.recovered_groups == []
    assert plan.keep_positions == frozenset()
    assert box.destroyed is True
    assert len(phase1_b.wal.list_groups(statuses=(GROUP_ABANDONED,))) == 1
    phase1_b.wal.close()


def test_crash_past_max_recovery_age_refuses_recovery_and_abandons_stale_groups(tmp_path):
    """When elapsed downtime exceeds ``max_recovery_age_s``, Phase 1 refuses incarnation
    continuity, marks expired WAL groups ABANDONED, tears down their sandboxes, and emits
    ``reason='max_recovery_age_exceeded'``."""
    wal_dir = tmp_path / "wal-age"
    durable = DurableConfig(enabled=True, wal_dir=str(wal_dir), max_recovery_age_s=300.0)
    cluster = _FakeSandboxCluster(run_label="run-age", shard="host-0", inc="inc-old")
    box = cluster.create("sbx-age-0", "traj-age-0")

    now = [1000.0]
    phase1_a = phase1_open_wal(
        durable, run_prefix="run-age", sampler_id="host-0", incarnation="inc-old",
        proxy_listen="127.0.0.1:18083", clock=lambda: now[0],
    )
    phase1_a.wal.upsert_group(
        "r0:p0", rollout_id=0, position=0, item={"prompt_id": "p0", "prompt": "hi", "metadata": {}},
        status=GROUP_ACTIVE,
    )
    phase1_a.wal.upsert_trial(
        "traj-age-0", group_key="r0:p0", slot_index=0, attempt=0, proxy_token="tok-age",
        sandbox_handle=box.handle.to_dict(), status=TRIAL_RUNNING,
    )
    phase1_a.wal.close()

    # Advance clock past max_recovery_age_s (300s).
    now[0] = 1500.0
    phase1_b = phase1_open_wal(
        durable, run_prefix="run-age", sampler_id="host-0", incarnation="inc-fresh",
        proxy_listen="127.0.0.1:18083", clock=lambda: now[0],
    )
    assert phase1_b.continued_incarnation is False
    assert phase1_b.host_meta.incarnation == "inc-fresh"

    plan = reconcile_and_probe(
        phase1_b,
        spec={"run_prefix": "run-age", "sampler_id": "host-0"},
        env={},
        durable=durable,
        sampler_id="host-0",
        buffer_entries=[],
        prompts=None,
        emit=lambda ev, **f: None,
        probe_fn=cluster.probe,
        teardown_fn=cluster.teardown,
        sweep_fn=cluster.sweep,
        run_label="run-age",
    )
    assert plan.reason == "max_recovery_age_exceeded"
    assert plan.expired_groups == 1
    assert plan.recovered_groups == []
    assert box.destroyed is True
    assert len(phase1_b.wal.list_groups(statuses=(GROUP_ABANDONED,))) == 1
    phase1_b.wal.close()


def test_corrupted_wal_db_quarantined_and_corrupted_sidecar_isolated(tmp_path):
    """Part A: structurally corrupted SQLite DB is quarantined into ``quarantine-*`` and
    replaced cleanly. Part B: a corrupted R3 sidecar isolates only that trial while healthy
    sibling trials still recover."""
    # Part A: corrupted SQLite DB quarantine
    wal_dir_a = tmp_path / "wal-corrupt-db"
    wal_dir_a.mkdir(parents=True)
    (wal_dir_a / "session_host.db").write_bytes(b"NOT A VALID SQLITE DATABASE" * 100)
    durable_a = DurableConfig(enabled=True, wal_dir=str(wal_dir_a))

    phase1_a = phase1_open_wal(
        durable_a, run_prefix="run-cor", sampler_id="host-0", incarnation="inc-clean",
        proxy_listen="127.0.0.1:18084",
    )
    assert phase1_a.wal_quarantined is True
    assert phase1_a.quarantine_path is not None
    assert (Path(phase1_a.quarantine_path) / "session_host.db").is_file()
    events_a: list[tuple[str, dict[str, Any]]] = []
    plan_a = reconcile_and_probe(
        phase1_a, spec={"run_prefix": "run-cor"}, env={}, durable=durable_a, sampler_id="host-0",
        buffer_entries=[], prompts=None, emit=lambda ev, **f: events_a.append((ev, f)),
        sweep_fn=lambda *_: 0,
    )
    assert plan_a.wal_quarantined is True
    assert plan_a.reason == "wal_quarantined"
    assert any(ev == WAL_QUARANTINED_EVENT for ev, _ in events_a)
    phase1_a.wal.close()

    # Part B: corrupted single-trial sidecar isolated from healthy sibling
    wal_dir_b = tmp_path / "wal-corrupt-sidecar"
    durable_b = DurableConfig(enabled=True, wal_dir=str(wal_dir_b))
    cluster = _FakeSandboxCluster(run_label="run-sc", shard="host-0", inc="inc-1")
    box_ok = cluster.create("sbx-ok", "traj-ok")
    box_bad = cluster.create("sbx-bad", "traj-bad")

    p1 = phase1_open_wal(
        durable_b, run_prefix="run-sc", sampler_id="host-0", incarnation="inc-1",
        proxy_listen="127.0.0.1:18085",
    )
    p1.wal.upsert_group(
        "r0:p0", rollout_id=0, position=0, item={"prompt_id": "p0", "prompt": "hi", "metadata": {}},
        status=GROUP_ACTIVE,
    )
    for slot_idx, (tid, box, arr_val) in enumerate((("traj-ok", box_ok, 1), ("traj-bad", box_bad, 2))):
        p1.wal.upsert_trial(
            tid, group_key="r0:p0", slot_index=slot_idx, attempt=0, proxy_token=f"tok-{slot_idx}",
            sandbox_handle=box.handle.to_dict(), status=TRIAL_RUNNING,
        )
        p1.wal.upsert_session(f"rec{slot_idx}", trajectory_id=tid, chain_id=0)
        p1.wal.upsert_segment(f"rec{slot_idx}", 0)
        res = p1.wal.record_turn(
            f"rec{slot_idx}", 0, 0, kind="action", prompt_added=(1, 2), completion=(3, 4),
            logprobs=(-0.1, -0.2), finish_reason="stop", provenance={"sampler_id": "host-0"},
            routed_experts=np.full((3, 2, 2), arr_val, dtype=np.uint16),
        )
        if tid == "traj-bad":
            assert res.r3_ref is not None
            bad_blob = wal_dir_b / res.r3_ref.path
    p1.wal.close()

    # Flip bytes in traj-bad's R3 sidecar blob!
    bad_blob.write_bytes(b"\x00\x01corrupted-npy-payload")

    p2 = phase1_open_wal(
        durable_b, run_prefix="run-sc", sampler_id="host-0", incarnation="inc-2",
        proxy_listen="127.0.0.1:18085",
    )
    plan_b = reconcile_and_probe(
        p2, spec={"run_prefix": "run-sc"}, env={}, durable=durable_b, sampler_id="host-0",
        buffer_entries=[], prompts=None, emit=lambda ev, **f: None,
        probe_fn=cluster.probe, teardown_fn=cluster.teardown, sweep_fn=cluster.sweep,
        run_label="run-sc",
    )
    assert plan_b.corrupted_trials == 1
    assert plan_b.reattached_trials == 1
    assert plan_b.recovered_groups[0].trials_by_slot[0].state == "reattach"
    assert plan_b.recovered_groups[0].trials_by_slot[1].state == "failed"
    assert plan_b.recovered_groups[0].trials_by_slot[1].failure_reason == LOST_WAL_CORRUPTED
    assert box_ok.alive is True and box_bad.destroyed is True
    p2.wal.close()


def test_wal_identity_mismatch_and_lease_fenced_refuse_recovery(tmp_path):
    """Part A: metadata mismatch fails closed with SessionWALMismatchError (never
    quarantined). Part B: a shard lease already held by another incarnation triggers
    fenced abandonment without overwriting the other owner's lease."""
    wal_dir = tmp_path / "wal-mismatch"
    durable = DurableConfig(enabled=True, wal_dir=str(wal_dir))
    p1 = phase1_open_wal(
        durable, run_prefix="run-A", sampler_id="host-0", incarnation="inc-1",
        proxy_listen="127.0.0.1:18086", path_secret_sha256=path_secret_digest("secret-A" * 4),
    )
    p1.wal.upsert_group(
        "r0:p0", rollout_id=0, position=0, item={"prompt_id": "p0", "prompt": "hi", "metadata": {}},
        status=GROUP_ACTIVE,
    )
    p1.wal.close()

    with pytest.raises(SessionWALMismatchError, match="run_prefix"):
        phase1_open_wal(
            durable, run_prefix="run-B", sampler_id="host-0", incarnation="inc-2",
            proxy_listen="127.0.0.1:18086", path_secret_sha256=path_secret_digest("secret-A" * 4),
        )
    with pytest.raises(SessionWALMismatchError, match="path_secret_sha256"):
        phase1_open_wal(
            durable, run_prefix="run-A", sampler_id="host-0", incarnation="inc-2",
            proxy_listen="127.0.0.1:18086", path_secret_sha256=path_secret_digest("secret-B" * 4),
        )

    # Part B: shard lease already taken over by another incarnation -> fenced!
    member_store = CheckpointStore(tmp_path / "members")
    other_lease = IncarnationLease(member_store, "host-0", "inc-hijacker")
    other_lease.claim()

    p2 = phase1_open_wal(
        durable, run_prefix="run-A", sampler_id="host-0", incarnation="inc-2",
        proxy_listen="127.0.0.1:18086", path_secret_sha256=path_secret_digest("secret-A" * 4),
    )
    fenced_by = check_lease_continuity(member_store, "host-0", p2.host_meta.incarnation)
    assert fenced_by == "inc-hijacker"
    plan = reconcile_and_probe(
        p2, spec={"run_prefix": "run-A"}, env={}, durable=durable, sampler_id="host-0",
        buffer_entries=[], prompts=None, emit=lambda ev, **f: None,
        fenced_by=fenced_by, sweep_fn=lambda *_: 0,
    )
    assert plan.reason == "fenced"
    assert plan.fenced_by == "inc-hijacker"
    assert plan.abandoned_groups == 1
    assert plan.recovered_groups == []
    p2.wal.close()


def test_durable_disabled_default_creates_zero_wal_files_and_unchanged_behavior(tmp_path):
    """When ``session_host.durable`` is omitted or ``enabled: false``, zero SQLite files
    are created and ``AgenticRound`` runs purely in memory."""
    wal_dir = tmp_path / "should-not-exist"
    spec_off = {
        "agentic": {"task_defaults": {"provider": "remote-docker"}},
        "session_host": {
            "host": "setup",
            "proxy_listen": "127.0.0.1:18087",
            "tokenizer": "/srv/tok",
            "durable": {"enabled": False, "wal_dir": str(wal_dir)},
            "engines": {
                "static": [{"id": "e0", "vllm": "http://127.0.0.1:31000", "agent": "http://127.0.0.1:32000"}],
                "agent_secret": {"env": "YETO_SECRET"},
            },
        },
    }
    parsed = parse_session_host(spec_off)
    assert parsed is not None and parsed.durable is None
    assert not wal_dir.exists()

    # Run a normal AgenticRound with wal=None and verify zero WAL artifacts.
    template = _ByteChatTemplate()
    engine = _R3TopKScriptedEngine(template, ["ok-0", "ok-1"])
    proxy = RecordsProxy(engine, template, model="policy", signed_sampling=SIGNED)
    assert proxy.wal is None and proxy.backend.wal is None
    recorder = ProxyTokenRecorder(proxy, host="127.0.0.1", port=0, allow_compaction=True)
    buffer = FileSampleBuffer(CheckpointStore(tmp_path / "buf-mem"), batch_size=1)
    cluster = _FakeSandboxCluster()
    harness = _CrashInjectableHarness(cluster, pause_after_turn0=False)

    item = PromptItem(
        prompt_id="p0", prompt="hi",
        metadata={"agent_task": {"task_id": "t0", "provider": "remote-docker", "agent": "pi"}},
    )
    rnd = AgenticRound(
        engine, GroupWriter(buffer, "host-0"), recorder=recorder, harness=harness,
        max_in_flight=2, max_response_len=512, min_samples=1,
        prompts=lambda rid: [item] if rid == 0 else [],
        sampling=SamplingParams(max_tokens=64, n=1),
        provenance=Provenance.of(engine.identity, sampler_id="host-0", sampling=SamplingParams(max_tokens=64, n=1)),
        emit=lambda ev, **f: None, incarnation="inc-mem",
    )
    try:
        rnd(0)
        rnd.flush()
    finally:
        rnd.close()
    assert not wal_dir.exists()
    assert len(buffer.entries()) == 1


def test_detached_agent_sentinel_polling_and_harbor_reattach(monkeypatch):
    """``poll_detached_agent`` tracks RUNNING -> EXITED / LOST transitions and
    ``HarborHarness.reattach`` polls the sentinel, runs verifier, and tears down."""
    sentinel = DetachedAgentSentinel("/logs/agent")
    outputs = iter(["RUNNING 42\n", "RUNNING 42\n", "EXITED 0 42\n"])

    async def fake_exec(cmd: str) -> str:
        assert ".yeto_agent.exit" in cmd
        return next(outputs)

    status = asyncio.run(poll_detached_agent(fake_exec, sentinel, poll_s=0.001, timeout_s=5.0))
    assert status.state == "exited" and status.exit_code == 0 and status.pid == 42

    # Test HarborHarness.reattach end-to-end with a fake reattached environment.
    stopped: list[bool] = []

    class _FakeReattachedEnv:
        def __init__(self) -> None:
            self._probes = iter(["RUNNING 99\n", "EXITED 0 99\n"])

        async def exec(self, *, command: str) -> Any:
            return type("Res", (), {"stdout": next(self._probes), "stderr": "", "return_code": 0})()

        async def stop(self, *, delete: bool = True) -> None:
            stopped.append(delete)

    async def fake_reattach_env(*args: Any, **kwargs: Any) -> _FakeReattachedEnv:
        del args, kwargs
        return _FakeReattachedEnv()

    import yeto.rl.harness.harbor.trial as harbor_trial

    monkeypatch.setattr(harbor_trial, "_reattach_environment", fake_reattach_env)
    harness = HarborHarness(lambda task, ep: {}, limits=SandboxLimits({"remote-docker": 8}))
    task = AgentTask(task_id="t-reattach", provider="remote-docker", agent="pi", trajectory_id="traj-r1")
    handle = SandboxHandle(
        provider="remote-docker", sandbox_id="cid-99", run_label="run-r", shard="host-0",
        incarnation="inc-1", trajectory_id="traj-r1",
    )

    async def fake_verifier(env: Any, t: AgentTask) -> dict[str, float]:
        del env
        assert t.task_id == "t-reattach"
        return {"reward": 1.0}

    verdict = asyncio.run(
        harness.reattach(task, "http://127.0.0.1:18080/t/traj-r1/tok/v1", handle,
                         sentinel_path=sentinel.exit_path, poll_s=0.001, verifier_fn=fake_verifier)
    )
    assert verdict.rewards == {"reward": 1.0}
    assert stopped == [True]


def test_completed_trial_verdict_in_wal_settles_without_rerun(tmp_path):
    """If one trial of a group already completed (TRIAL_COMPLETED + verdict saved in WAL)
    and another slot was still running when the host crashed, Phase 4 replays the saved
    verdict via finish_sample without re-running the completed trial and settles the whole
    group once the reattached sibling finishes."""
    template = _ByteChatTemplate()
    wal_dir = tmp_path / "wal-completed"
    buf_store = CheckpointStore(tmp_path / "buf-completed")
    port = _free_port()
    durable = DurableConfig(enabled=True, wal_dir=str(wal_dir))
    cluster = _FakeSandboxCluster(run_label="run-comp", shard="host-0", inc="inc-1")

    # Seed group with 2 slots: slot 0 already COMPLETED with Turn 0 + verdict in WAL;
    # slot 1 still RUNNING with a live sandbox and Turn 0 in WAL.
    p1 = phase1_open_wal(
        durable, run_prefix="run-comp", sampler_id="host-0", incarnation="inc-1",
        proxy_listen=f"127.0.0.1:{port}",
    )
    item_doc = {
        "prompt_id": "p-comp",
        "prompt": "solve",
        "metadata": {"agent_task": {"task_id": "task-comp", "provider": "remote-docker", "agent": "pi"}},
    }
    p1.wal.upsert_group("r0:p-comp", rollout_id=0, position=0, item=item_doc, group_version=3, status=GROUP_ACTIVE)

    # Seed turns via a real RecordsProxy so token streams & chain messages are exact.
    engine1 = _R3TopKScriptedEngine(template, ["slot0-done", "slot1-turn0"])
    proxy1 = RecordsProxy(engine1, template, model="policy", signed_sampling=SIGNED, wal=p1.wal)

    async def seed_turns() -> None:
        # Slot 0: completed before crash
        proxy1.open("inc-1-r0-p-comp-0", group_key="r0:p-comp")
        tok0 = proxy1.token("inc-1-r0-p-comp-0")
        p1.wal.upsert_trial(
            "inc-1-r0-p-comp-0", group_key="r0:p-comp", slot_index=0, attempt=0,
            proxy_token=tok0, status=TRIAL_RUNNING,
        )
        await proxy1.handle(
            "chat", {"model": "policy", "messages": [{"role": "user", "content": "slot0"}]},
            trajectory_id="inc-1-r0-p-comp-0",
        )
        p1.wal.update_trial(
            "inc-1-r0-p-comp-0",
            status=TRIAL_COMPLETED,
            verdict={
                "outcome": Outcome.OK.value,
                "reward": 1.0,
                "reason": "ok",
                "policy_version": 3,
                "extra_metrics": {},
                "verdict": {"rewards": {"reward": 1.0}, "exception_type": None, "exception_message": "",
                            "timings_s": {}, "agent_metrics": {}, "trial_dir": None},
            },
        )
        # Slot 1: still running with a live sandbox
        box1 = cluster.create("sbx-comp-1", "inc-1-r0-p-comp-1")
        proxy1.open("inc-1-r0-p-comp-1", group_key="r0:p-comp")
        tok1 = proxy1.token("inc-1-r0-p-comp-1")
        p1.wal.upsert_trial(
            "inc-1-r0-p-comp-1", group_key="r0:p-comp", slot_index=1, attempt=0,
            proxy_token=tok1, sandbox_handle=box1.handle.to_dict(), status=TRIAL_RUNNING,
        )
        r1_0 = await proxy1.handle(
            "chat", {"model": "policy", "messages": [{"role": "user", "content": "slot1"}]},
            trajectory_id="inc-1-r0-p-comp-1",
        )
        box1.history = [{"role": "user", "content": "slot1"}, r1_0["choices"][0]["message"]]

    asyncio.run(seed_turns())
    p1.wal.close()

    # Restart and recover.
    events: list[tuple[str, dict[str, Any]]] = []
    emit = lambda ev, **f: events.append((ev, f))  # noqa: E731
    p2 = phase1_open_wal(
        durable, run_prefix="run-comp", sampler_id="host-0", incarnation="inc-2",
        proxy_listen=f"127.0.0.1:{port}",
    )
    buffer = FileSampleBuffer(buf_store, batch_size=1)
    plan = reconcile_and_probe(
        p2, spec={"run_prefix": "run-comp"}, env={}, durable=durable, sampler_id="host-0",
        buffer_entries=[], prompts=None, emit=emit,
        probe_fn=cluster.probe, teardown_fn=cluster.teardown, sweep_fn=cluster.sweep,
        run_label="run-comp",
    )
    assert plan.completed_trials == 1 and plan.reattached_trials == 1

    engine2 = _R3TopKScriptedEngine(template, ["slot1-turn1"])
    proxy2 = RecordsProxy(engine2, template, model="policy", signed_sampling=SIGNED, wal=p2.wal)
    recorder2 = ProxyTokenRecorder(proxy2, host="127.0.0.1", port=port, allow_compaction=True)
    harness2 = _CrashInjectableHarness(cluster, pause_after_turn0=False)
    round2 = AgenticRound(
        engine2, GroupWriter(buffer, "host-0"), recorder=recorder2, harness=harness2,
        max_in_flight=2, max_response_len=1024, min_samples=2,
        prompts=lambda rid: [],
        sampling=SamplingParams(max_tokens=128, n=2),
        provenance=Provenance.of(engine2.identity, sampler_id="host-0", sampling=SamplingParams(max_tokens=128, n=2)),
        emit=emit, incarnation=p2.host_meta.incarnation, wal=p2.wal,
    )
    try:
        assert round2.recover_from_plan(plan) == 1
        round2.flush()
    finally:
        round2.close()
        p2.wal.mark_clean_stop()
        p2.wal.close()

    # Completed slot 0 was NEVER re-run; only slot 1 reattached!
    assert harness2.fresh_tids == []
    assert harness2.reattached_tids == ["inc-1-r0-p-comp-1"]
    buffer.refresh()
    entries = buffer.entries()
    assert len(entries) == 1
    samples = decode_group(buffer.read_payload(entries[0].payload_ref))
    assert len(samples) == 2
    assert all(s["reward"] == 1.0 for s in samples)
    assert list((wal_dir / "blobs").rglob("*.npy")) == []

