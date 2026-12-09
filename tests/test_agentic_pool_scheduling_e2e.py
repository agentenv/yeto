"""Cross-module end-to-end integration tests for agentic pool scheduling.

Exercises all four cooperating capabilities together in a single four-engine
simulation (three regular SSH sampler engines plus one preemptible
``trainer-spare`` engine alongside a three-node SSH trainer island sharing the
same lease store and run store):

1. Rolling staggered weight switch (``RollingConfig(max_concurrent_reloads=2)``)
   across 4 engines in 2 batches: continuous throughput with zero global
   blackout, exact per-completion ``weight_version`` / ``final_weight_version``
   stamping matching the serving engine's actual version, bounded cross-batch
   ``version_span``, and affinity wait / overflow behaviour;
2. ``GroupProgressTable`` group-blocking fast lane (``FastLaneConfig``) wired
   through ``AgenticRound`` -> ``RecordsProxy`` / ``RecordingBackend`` ->
   ``EnginePool``: trailing 1-trial blocking groups activate fast lane and
   complete ahead of queued ordinary groups while respecting ``max_share`` and
   ``max_boost_s`` anti-starvation caps and keeping ``pass_vllm_priority=False``
   byte-identical on ``VllmServerEngine._body``;
3. Preemptible ``trainer-spare`` reclamation and trainer takeover closed loop:
   trainer island loses a node and atomically writes ``fleet/nodes/<name>/reclaim.json``
   -> ``SshEngineOps`` / ``EngineRegistry`` invokes ``EnginePool.drain_engine(...,
   mode="turn_cut")`` -> in-flight trajectories migrate losslessly to the
   remaining 3 healthy engines (0 lost trials) -> deterministic container stop
   (zero fuzzy ``pkill`` / ``pgrep`` / ``killall``) + GPU compute/memory zero
   check -> lease release and ``handed_off`` -> ``SshIslandOps`` takes over and
   launches the replacement trainer incarnation -> after trainer release, pool
   patrol automatically re-leases the spare on a fresh port slot and rejoins
   ``EnginePool``;
4. Group Affinity + ``xhw_guard`` full-rank orthogonality (condition number
   well below ``max_cond=20``, close to ``1.0``) with single-engine drift
   isolation, plus explicit Pre-Dispatch vs Post-Dispatch Non-Delivery retries
   on healthy engines.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
import subprocess
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from test_rl_ssh_resident import Clock, FakeCluster, b300, spec as trainer_spec
from yeto.hw import card_tools
from yeto.launch import island_spares as isp
from yeto.launch import ssh_sampler_pool as sp
from yeto.launch.nc import engine_role
from yeto.launch.node_lease import PROBE_MARK, NodeLeases, ssh_probe
from yeto.launch.pool.island_pool import IslandPool, PoolConfig
from yeto.launch.pool.status import ElasticConfig
from yeto.launch.ssh_resident import SshIslandOps
from yeto.rl.adapters.miles import buffer_rollout as br
from yeto.rl.adapters.sampler_engines.fake import FakeEngine
from yeto.rl.adapters.sampler_engines.vllm_server import ServerConfig, VllmOptions, VllmServerEngine
from yeto.rl.agentic import TrialVerdict
from yeto.rl.engine import engine_registry as reg
from yeto.rl.engine import xhw_guard as xg
from yeto.rl.engine.agentic_round import GROUP_EVENT, AgenticRound
from yeto.rl.engine.buffer_payload import GroupWriter
from yeto.rl.engine.engine_pool import DOWN, UP, EnginePool, RollingConfig
from yeto.rl.engine.engine_sampler import PromptItem
from yeto.rl.engine.group_progress import FastLaneConfig, GroupProgressTable
from yeto.rl.engine.object_store import DirectoryObjectStore
from yeto.rl.engine.resume import CheckpointStore, store_for
from yeto.rl.engine.sample_buffer import FileSampleBuffer
from yeto.rl.engine.sampler_engine import (
    Completion,
    EngineUnavailable,
    LoadReport,
    Provenance,
    SamplingParams,
)
from yeto.rl.engine.session_host import EnginePorts
from yeto.rl.engine.turn_switch import SWITCH_EVENT, TurnSwitch
from yeto.rl.harness.gateway.proxy import RecordsProxy
from yeto.rl.harness.gateway.recorder import turns_from_records

PORTS = EnginePorts(vllm_ports=(31000, 31031), agent_ports=(32000, 32031))
SIGNED_SAMPLING = {"temperature": 1.0, "top_p": 1.0, "max_tokens": 32}
SAMPLING = SamplingParams(max_tokens=32, temperature=1.0, top_p=1.0, n=1)
FORBIDDEN_KILL_PATTERNS = ("pkill", "pgrep", "killall")
HEALTH_MARK = "yeto-e2e-health"
STOP_TOKEN = "<|end|>"
STOP_ID = 255


# ---------------------------------------------------------------------- synthetic offline chat template
class _SyntheticTemplate:
    """Zero-download, byte-exact ChatTemplate stand-in for offline RecordsProxy tests."""

    def __init__(self) -> None:
        self.spec = SimpleNamespace(
            name="synthetic-e2e",
            verified=True,
            stop_tokens=(STOP_TOKEN,),
            keeps_history_reasoning=False,
        )
        self.stop_token_ids = (STOP_ID,)

    def render(self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None,
               add_generation_prompt: bool = True) -> str:
        parts: list[str] = []
        for msg in messages:
            role = msg.get("role", "user")
            content = str(msg.get("content") or "")
            parts.append(f"<{role}>{content}{STOP_TOKEN}")
        if add_generation_prompt:
            parts.append("<assistant>")
        return "".join(parts)

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        idx = 0
        n = len(text)
        while idx < n:
            if text.startswith(STOP_TOKEN, idx):
                out.append(STOP_ID)
                idx += len(STOP_TOKEN)
            else:
                out.append(ord(text[idx]) % 250)
                idx += 1
        return out

    def decode(self, ids: list[int]) -> str:
        return "".join(STOP_TOKEN if int(t) == STOP_ID else chr(max(32, min(126, int(t)))) for t in ids)

    def text_ids(self, text: str) -> list[int]:
        return self.encode(text)

    def stop_text(self, token_id: int) -> str | None:
        return STOP_TOKEN if int(token_id) == STOP_ID else None

    def parse(self, text: str) -> dict[str, Any]:
        cleaned = text.removesuffix(STOP_TOKEN)
        return {"role": "assistant", "content": cleaned}


# ---------------------------------------------------------------------- controllable simulated engine
class _SimEngine(FakeEngine):
    """Pool-member fake engine supporting configurable call/load latency,
    per-engine abort, fault injection, and exact call-timeline telemetry."""

    pool_member = True

    def __init__(self, engine_id: str, *, template: _SyntheticTemplate,
                 call_delay_s: float = 0.0, load_delay_s: float = 0.0) -> None:
        self.engine_id = engine_id
        self._template = template
        reply_ids = template.encode(f"ok-{engine_id}{STOP_TOKEN}")
        super().__init__(token_reply=lambda _prompt, _i: list(reply_ids), max_model_len=4096)
        self.call_delay_s = float(call_delay_s)
        self.load_delay_s = float(load_delay_s)
        self.up = True
        self.gate: threading.Event | None = None
        self.entered = threading.Event()
        self.load_started = threading.Event()
        self.load_gate: threading.Event | None = None
        self.faults: list[BaseException] = []
        self.abort_count = 0
        self.call_log: list[dict[str, Any]] = []
        self.load_windows: list[tuple[float, float, int]] = []
        self._sim_lock = threading.Lock()
        self._abort_epoch = 0

    def healthy(self) -> bool:
        return self.up

    def check_health(self) -> None:
        if not self.up:
            raise EngineUnavailable(f"{self.engine_id}: unhealthy")

    def load(self, release_dir: Any, version: int) -> LoadReport:
        t0 = time.monotonic()
        self.load_started.set()
        gate = self.load_gate
        if gate is not None:
            gate.wait(5.0)
        if self.load_delay_s > 0:
            time.sleep(self.load_delay_s)
        report = super().load(release_dir, version)
        t1 = time.monotonic()
        with self._sim_lock:
            self.load_windows.append((t0, t1, int(version)))
        return report

    def generate_tokens(self, prompts: Any, sampling: SamplingParams, *,
                        stop_token_ids: Any = (), priority: int | None = None) -> list[list[Completion]]:
        t0 = time.monotonic()
        with self._sim_lock:
            epoch = self._abort_epoch
            fault = self.faults.pop(0) if self.faults else None
        self.entered.set()
        gate = self.gate
        if gate is not None:
            deadline = time.monotonic() + 5.0
            while not gate.is_set() and time.monotonic() < deadline:
                if self._abort_epoch != epoch:
                    raise EngineUnavailable(f"{self.engine_id}: finish_reason abort")
                time.sleep(0.002)
        if self.call_delay_s > 0:
            time.sleep(self.call_delay_s)
        if self._abort_epoch != epoch:
            raise EngineUnavailable(f"{self.engine_id}: finish_reason abort")
        if fault is not None:
            raise fault
        ver_before = self.served_version()
        out = super().generate_tokens(prompts, sampling, stop_token_ids=stop_token_ids)
        t1 = time.monotonic()
        with self._sim_lock:
            self.call_log.append({
                "engine_id": self.engine_id,
                "start_t": t0,
                "end_t": t1,
                "version": ver_before,
                "priority": priority,
            })
        return out

    def abort_generations(self) -> int:
        with self._sim_lock:
            self.abort_count += 1
            self._abort_epoch += 1
        if self.gate is not None:
            self.gate.set()
        return 1


# ---------------------------------------------------------------------- in-process RecordsProxy recorder
class _InProcessProxyRecorder:
    """Thin TokenRecorder backed directly by a real RecordsProxy + RecordingBackend
    (avoids loopback socket churn while exercising 100% of RecordsProxy,
    RecordingBackend, GroupProgressTable hints, TurnSwitch, and EnginePool)."""

    def __init__(self, proxy: RecordsProxy) -> None:
        self.proxy = proxy
        self._open: set[str] = set()

    def set_progress_table(self, progress_table: Any) -> None:
        self.proxy.backend.progress_table = progress_table

    def forget_group(self, group_key: str) -> None:
        self.proxy.forget_group(group_key)

    async def open(self, trajectory_id: str, sampling_params: Any, *, group_key: str | None = None) -> str:
        self.proxy.open(trajectory_id, group_key=group_key)
        self._open.add(trajectory_id)
        return f"inproc://{trajectory_id}"

    async def send_turn(self, trajectory_id: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
        return await self.proxy.handle(
            "chat",
            {"model": "policy", "messages": messages, **SIGNED_SAMPLING},
            trajectory_id=trajectory_id,
        )

    async def close(self, trajectory_id: str) -> list[Any]:
        self._open.discard(trajectory_id)
        try:
            records = self.proxy.records(trajectory_id)
            self.proxy.close(trajectory_id)
        finally:
            self.proxy.forget(trajectory_id)
        return turns_from_records(records)

    async def aclose(self) -> None:
        return None


# ---------------------------------------------------------------------- unified fake SSH cluster (engine + trainer)
@dataclass
class _FakeHealthResult:
    checked: bool
    ok_single: bool | None
    ok_multi: bool | None
    reasons: list[str] = field(default_factory=list)
    facts: dict[str, Any] = field(default_factory=dict)


class _FakeChecker:
    def script(self, hcas: Any) -> str:
        return f"echo {HEALTH_MARK} {','.join(hcas)}"

    def parse(self, text: str, hcas: Any, prev: Any) -> _FakeHealthResult:
        bad = "bad" in text
        return _FakeHealthResult(True, not bad, not bad, ["XID 79"] if bad else [])


class _UnifiedSshCluster(FakeCluster):
    """Single deterministic fake SSH cluster shared between SshEngineOps (argv
    interface) and SshIslandOps (node/script interface) over one shared node
    container and GPU state table."""

    def __init__(self, host_to_node: dict[str, str]) -> None:
        super().__init__(list(host_to_node.values()))
        self.host_to_node = dict(host_to_node)
        self.ssh_commands: list[tuple[str, str]] = []
        self.files: dict[tuple[str, str], str] = {}
        self.containers: dict[str, set[str]] = {n: set() for n in host_to_node.values()}
        self.tunnel_events: dict[tuple[str, str], str] = {}
        self.gpu_procs: dict[str, list[str]] = {n: [] for n in host_to_node.values()}
        self.gpu_mem_mib: dict[str, list[tuple[int, float]]] = {n: [(0, 4.0)] for n in host_to_node.values()}
        self.sick: set[str] = set()

    def _node_from_argv(self, argv: list[str]) -> str:
        for token in argv:
            if token in self.host_to_node:
                return self.host_to_node[token]
        return "unknown"

    def _gpu_idle_output(self, node: str) -> str:
        lines = [f"{isp.GPU_IDLE_MARK} rc=0"]
        for proc in self.gpu_procs.get(node, ()):
            lines.append(f"{isp.GPU_IDLE_MARK} proc={proc}")
        lines.append(f"{isp.GPU_IDLE_MARK} mem_rc=0")
        for idx, used in self.gpu_mem_mib.get(node, [(0, 4.0)]):
            lines.append(f"{isp.GPU_IDLE_MARK} mem={idx}, {used:.0f}")
        lines.append(f"{isp.GPU_IDLE_MARK} done")
        return "\n".join(lines) + "\n"

    # ---- SshEngineOps subprocess.run interface ----
    def engine_run(self, argv: list[str], **kw: Any) -> SimpleNamespace:
        argv = list(argv)
        if not argv or argv[0] != "ssh":
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        node = self._node_from_argv(argv)
        cmd = argv[-1]
        self.ssh_commands.append((node, cmd))

        if "YETO_SSH_CARDS_BEGIN" in cmd:
            cards = "\n".join(f"{i}, NVIDIA B300, 294912" for i in range(8))
            out = (
                "YETO_SSH_ARCH x86_64\nYETO_SSH_FREE_GIB 500\n"
                f"YETO_SSH_CARDS_BEGIN\n{cards}\nYETO_SSH_CARDS_END rc=0\n"
            )
            return SimpleNamespace(returncode=0, stdout=out, stderr="")

        if "cat > " in cmd and kw.get("input") is not None:
            match = re.search(r"cat > (\S+)\.tmp", cmd)
            if match:
                remote = match.group(1).strip("'\"")
                self.files[(node, remote)] = str(kw["input"])
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        if f"docker run -d --name {engine_role.VLLM_TUNNEL_CONTAINER}" in cmd:
            self.containers[node].add(engine_role.VLLM_TUNNEL_CONTAINER)
            self.tunnel_events[(node, "vllm")] = (
                self.tunnel_events.get((node, "vllm"), "")
                + json.dumps({"event": "rl_agentic_tunnel", "state": "up"}) + "\n"
            )
            return SimpleNamespace(returncode=0, stdout="cid-vllm\n", stderr="")

        if f"docker run -d --name {engine_role.AGENT_TUNNEL_CONTAINER}" in cmd:
            self.containers[node].add(engine_role.AGENT_TUNNEL_CONTAINER)
            self.tunnel_events[(node, "agent")] = (
                self.tunnel_events.get((node, "agent"), "")
                + json.dumps({"event": "rl_agentic_tunnel", "state": "up"}) + "\n"
            )
            return SimpleNamespace(returncode=0, stdout="cid-agent\n", stderr="")

        if cmd.startswith("cat ") and "tunnel-vllm.jsonl" in cmd:
            return SimpleNamespace(returncode=0, stdout=self.tunnel_events.get((node, "vllm"), ""), stderr="")
        if cmd.startswith("cat ") and "tunnel-agent.jsonl" in cmd:
            return SimpleNamespace(returncode=0, stdout=self.tunnel_events.get((node, "agent"), ""), stderr="")

        if "YETO_SSH_STARTED container=" in cmd:
            match = re.search(r"YETO_SSH_STARTED container=([A-Za-z0-9_.-]+)", cmd)
            cname = match.group(1) if match else "yeto-engine-unknown"
            self.containers[node].add(cname)
            self.gpu_procs[node] = ["9100, python3, 81920 MiB"]
            self.gpu_mem_mib[node] = [(0, 81920.0)]
            return SimpleNamespace(returncode=0, stdout=f"YETO_SSH_STARTED container={cname}\n", stderr="")

        if "echo stopped" in cmd:
            match = re.search(r"stop -t \d+ ([A-Za-z0-9_.-]+)", cmd)
            if match:
                self.containers[node].discard(match.group(1))
            for tname in (*engine_role.TUNNEL_CONTAINERS, engine_role.TUNNEL_CONTAINER):
                if tname in cmd:
                    self.containers[node].discard(tname)
            if not any(c.startswith(engine_role.ENGINE_CONTAINER_PREFIX) for c in self.containers[node]):
                self.gpu_procs[node] = []
                self.gpu_mem_mib[node] = [(0, 4.0)]
            return SimpleNamespace(returncode=0, stdout="stopped\n", stderr="")

        if isp.GPU_IDLE_MARK in cmd:
            return SimpleNamespace(returncode=0, stdout=self._gpu_idle_output(node), stderr="")

        if PROBE_MARK in cmd:
            found = "".join(
                f"{PROBE_MARK} found=container:{c}\n"
                for c in sorted(self.containers.get(node, ()))
            )
            return SimpleNamespace(returncode=0, stdout=f"{found}{PROBE_MARK} done\n", stderr="")

        if "YETO_NC_PROBE" in cmd:
            running = any(c.startswith(engine_role.ENGINE_CONTAINER_PREFIX) for c in self.containers[node])
            if running:
                return SimpleNamespace(returncode=0, stdout="YETO_NC_PROBE status=running exit=- joined=1\n", stderr="")
            return SimpleNamespace(returncode=0, stdout="YETO_NC_PROBE status=absent exit=- joined=0\n", stderr="")

        return SimpleNamespace(returncode=0, stdout="", stderr="")

    # ---- SshIslandOps node/script interface ----
    def run(self, node: Any, script: str, *, timeout: float = 300.0) -> subprocess.CompletedProcess:
        self.ssh_commands.append((node.name, script))
        if node.name in self.unreachable:
            return subprocess.CompletedProcess([], 255, stdout="", stderr="ssh: connect timed out")
        if isp.GPU_IDLE_MARK in script:
            self.calls.append(("gpu-idle", node.name))
            return subprocess.CompletedProcess([], 0, stdout=self._gpu_idle_output(node.name), stderr="")
        if PROBE_MARK in script:
            self.calls.append(("lease-probe", node.name))
            found = "".join(
                f"{PROBE_MARK} found=container:{c}\n"
                for c in sorted(self.containers.get(node.name, ()))
            )
            return subprocess.CompletedProcess([], 0, stdout=f"{found}{PROBE_MARK} done\n", stderr="")
        if HEALTH_MARK in script:
            self.calls.append(("health", node.name))
            return subprocess.CompletedProcess([], 0, stdout="bad\n" if node.name in self.sick else "ok\n", stderr="")
        return super().run(node, script, timeout=timeout)

    def lose(self, name: str) -> None:
        self.unreachable.add(name)
        self.drop(name)


def _write_four_engine_inventory(tmp_path: Path, *, lease_dir: Path) -> Path:
    inv = tmp_path / "inventory.yaml"
    inv.write_text(
        f"lease_store: {lease_dir}\n"
        "nodes:\n"
        "  - name: sampler-0\n"
        "    host: 192.0.2.10\n"
        "    device_family: cuda\n"
        "    cpu_arch: x86_64\n"
        "    card: b300\n"
        "    cards_per_node: 8\n"
        "    hbm_gib: 288\n"
        "    host_memory_gib: 2048\n"
        "    fabric: ib\n"
        "    fabric_group: g0\n"
        "    roles: [sampler]\n"
        "  - name: sampler-1\n"
        "    host: 192.0.2.11\n"
        "    device_family: cuda\n"
        "    cpu_arch: x86_64\n"
        "    card: b300\n"
        "    cards_per_node: 8\n"
        "    hbm_gib: 288\n"
        "    host_memory_gib: 2048\n"
        "    fabric: ib\n"
        "    fabric_group: g0\n"
        "    roles: [sampler]\n"
        "  - name: sampler-2\n"
        "    host: 192.0.2.12\n"
        "    device_family: cuda\n"
        "    cpu_arch: x86_64\n"
        "    card: b300\n"
        "    cards_per_node: 8\n"
        "    hbm_gib: 288\n"
        "    host_memory_gib: 2048\n"
        "    fabric: ib\n"
        "    fabric_group: g0\n"
        "    roles: [sampler]\n"
        "  - name: spare-0\n"
        "    host: 192.0.2.13\n"
        "    device_family: cuda\n"
        "    cpu_arch: x86_64\n"
        "    card: b300\n"
        "    cards_per_node: 8\n"
        "    hbm_gib: 288\n"
        "    host_memory_gib: 2048\n"
        "    fabric: ib\n"
        "    fabric_group: g0\n"
        "    roles: [trainer-spare]\n",
        encoding="utf-8",
    )
    return inv


def _write_four_engine_pool_cfg(tmp_path: Path, *, inv: Path, run_id: str,
                                spare_drain_timeout_s: float = 1.0,
                                slot_cooldown_s: float = 600.0) -> dict[str, Any]:
    spec_path = tmp_path / "host_spec.json"
    key_path = tmp_path / "tunnel.key"
    secret_path = tmp_path / "agent.secret"
    r2_env = tmp_path / "r2.env"
    key_path.write_text("fake-tunnel-key\n", encoding="utf-8")
    key_path.chmod(0o600)
    secret_path.write_text("fake-agent-secret\n", encoding="utf-8")
    secret_path.chmod(0o600)
    r2_env.write_text("R2_BUCKET=test-bucket\nR2_ENDPOINT=https://example.invalid\n", encoding="utf-8")
    r2_env.chmod(0o600)
    spec_path.write_text(json.dumps({
        "sampler_id": "host-0",
        "store": str(tmp_path / "member_store"),
        "buffer_root": str(tmp_path / "member_store"),
        "event_tape": str(tmp_path / "host-tape.jsonl"),
        "engine": {
            "adapter": "vllm-server",
            "server": {"host": "127.0.0.1", "port": 30000, "in_place_reload": True},
            "options": {"tp": 8},
        },
        "session_host": {
            "host": "sandbox-host",
            "proxy_listen": "192.0.2.1:18100",
            "tokenizer": "/opt/models/tok",
            "engines": {
                "agent_secret": {"path": str(secret_path)},
                "pool": {"vllm_ports": "31000-31031", "agent_ports": "32000-32031"},
            },
        },
    }), encoding="utf-8")
    return {
        "role": "engine",
        "run": run_id,
        "run_prefix": f"runs/{run_id}",
        "shard_base": "eng",
        "target": 4,
        "accounts": [0, 1, 2, 3],
        "data_path": "r2",
        "r2_env_file": str(r2_env),
        "spec": str(spec_path),
        "events_file": str(tmp_path / "pool-events.jsonl"),
        "provider": {
            "kind": "ssh",
            "inventory": str(inv),
            "workdir": f"/srv/yeto/{run_id}",
            "runtime": "container",
            "container": {"engine": "docker", "image": "example.invalid/yeto-vllm:v1"},
            "allow_trainer_spares": True,
            "spare_reclaim_mode": "turn_cut",
            "spare_drain_timeout_s": spare_drain_timeout_s,
            "node_runtime": False,
        },
        "engine_tunnel": {
            "user": "yeto-tunnel",
            "host": "192.0.2.20",
            "key": {"path": str(key_path)},
            "port_slots": 8,
            "slot_cooldown_s": slot_cooldown_s,
            "settle_s": 0,
            "retry_s": 0.1,
            "ready_timeout_s": 5,
        },
        "engine_agent": {
            "secret": {"path": str(secret_path)},
            "port": 18200,
            "heartbeat_s": 10,
        },
    }


def _tick_and_settle(island_pool: IslandPool, *, rounds: int = 4) -> None:
    for _ in range(rounds):
        island_pool.tick()
        for fut in list(island_pool._starts.values()):
            fut.result(timeout=5.0)
    island_pool.tick()


def _register_live_engines(cluster: _UnifiedSshCluster, member_store: Any,
                           wall: Clock) -> dict[str, reg.EngineRegistration]:
    registrations: dict[str, reg.EngineRegistration] = {}
    for (node, path), text in list(cluster.files.items()):
        if not path.endswith(".json") or "/engine/" not in path:
            continue
        doc = json.loads(text)
        ea = doc.get("engine_agent") or {}
        eid = ea.get("engine_id")
        if not eid or f"{engine_role.ENGINE_CONTAINER_PREFIX}{eid}" not in cluster.containers[node]:
            continue
        settings = reg.register_settings(ea["register"])
        assert settings is not None
        r = reg.EngineRegistration(
            member_store, settings, engine_id=eid, incarnation=f"inc-{eid}",
            emit=lambda *a, **k: None, wall=wall,
        )
        r.join(beat_thread=False)
        registrations[eid] = r
    return registrations


def _make_trainer_node(name: str, host: str, *, roles: tuple[str, ...] = ("trainer",),
                       fabric_group: str = "g0") -> Any:
    base = b300(0, roles=roles)
    node = dataclasses.replace(base, name=name, host=host)
    object.__setattr__(node, "fabric_group", fabric_group)
    return node


def _prompt_item(pid: str) -> PromptItem:
    return PromptItem(
        prompt_id=pid,
        prompt=f"solve {pid}",
        label=None,
        metadata={"agent_task": {"instance_id": pid, "agent_name": "sim-agent"}},
    )


def _slot_index(tid: str) -> int:
    """Extract the numeric trial slot index even after infra-retry suffixes (-a1, -a2)."""
    base = re.sub(r"-a\d+$", "", tid)
    return int(base.rsplit("-", 1)[-1])


@pytest.fixture(autouse=True)
def _patch_infra_checks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(card_tools, "check_cards", lambda family, text, **kw: [])
    monkeypatch.setenv("YETO_RESOURCE_LEDGER", str(tmp_path / "ledger.jsonl"))
    monkeypatch.setattr(isp, "_checker_for", lambda family, **kw: _FakeChecker())
    monkeypatch.setattr("yeto.runs.RUNS_DIR", tmp_path / "runs")


# ====================================================================== Test 1: unified C1 + C3 full lifecycle
def test_combined_c1_and_c3_full_lifecycle_e2e(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Single end-to-end simulation enabling Group Affinity + Non-Delivery +
    4-engine 2-batch rolling TurnSwitch + GroupProgressTable fast lane +
    preemptible trainer-spare reclaim / trainer takeover / auto-rejoin +
    xhw_guard full-rank orthogonality and single-engine drift isolation."""
    run_id = "run-c3-e2e"
    state_dir = tmp_path / "state"
    lease_dir = tmp_path / "leases"
    run_store_dir = tmp_path / "run_store"
    member_dir = tmp_path / "member_store"
    buffer_dir = tmp_path / "sample_buffer"
    for d in (state_dir, lease_dir, run_store_dir, member_dir, buffer_dir):
        d.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("yeto.launch.nc.tunnel.state_dir", lambda: state_dir)

    inv = _write_four_engine_inventory(tmp_path, lease_dir=lease_dir)
    pool_cfg_dict = _write_four_engine_pool_cfg(tmp_path, inv=inv, run_id=run_id,
                                                spare_drain_timeout_s=1.0, slot_cooldown_s=600.0)
    host_map = {
        "192.0.2.10": "sampler-0",
        "192.0.2.11": "sampler-1",
        "192.0.2.12": "sampler-2",
        "192.0.2.13": "spare-0",
        "192.0.2.21": "trainer-0",
        "192.0.2.22": "trainer-1",
        "192.0.2.23": "trainer-2",
    }
    cluster = _UnifiedSshCluster(host_map)
    wall = Clock()
    wall.t = 1_000_000.0
    run_objects = DirectoryObjectStore(run_store_dir)
    lease_objects = DirectoryObjectStore(lease_dir)
    member_store = store_for(str(member_dir))
    template = _SyntheticTemplate()

    # ---- Stage A: provision 4 SSH engines (3 samplers + 1 preemptible trainer-spare) ----
    engines: dict[str, _SimEngine] = {}
    registry_events: list[dict[str, Any]] = []
    pool_events: list[dict[str, Any]] = []
    switch_events: list[dict[str, Any]] = []
    round_events: list[dict[str, Any]] = []

    def build_engine(record: reg.EngineRecord) -> _SimEngine:
        eng = _SimEngine(record.engine_id, template=template, call_delay_s=0.005, load_delay_s=0.08)
        engines[record.engine_id] = eng
        return eng

    registry = reg.EngineRegistry(
        member_store,
        build_engine,
        ports=PORTS,
        verify=None,
        emit=lambda ev, **f: registry_events.append({"event": ev, **f}),
        clock=time.monotonic,
        wall=wall,
        threaded=False,
        stale_s=60.0,
        listeners=None,
        run_id=run_id,
        reclaim_store=run_objects,
    )
    ops = sp.ssh_engine_ops(
        pool_cfg_dict,
        run=cluster.engine_run,
        state_dir=state_dir,
        clock=wall,
        monotonic=time.monotonic,
        sleep=lambda _s: None,
        reclaim_objects=run_objects,
        registry_store=member_store,
    )
    inner: sp.SshEngineOps = ops.__dict__["_ops"]
    monkeypatch.setattr(inner, "upload_code", lambda _node: f"/srv/yeto/{run_id}/yeto/deadbeef")

    island_pool = IslandPool(
        PoolConfig(target=4, accounts=[0, 1, 2, 3], shard_base="eng",
                   elastic=ElasticConfig(start_timeout_s=600.0)),
        ops,
        clock=wall,
    )
    _tick_and_settle(island_pool)

    assert sorted(m.shard for m in island_pool.live()) == ["eng-0", "eng-1", "eng-2", "eng-3"]
    spare_meta = inner.provider.leases.lease_meta("spare-0")
    assert spare_meta is not None and spare_meta.is_preemptible_by(run_id)
    assert spare_meta.engine_id == "eng-3"
    for snode in ("sampler-0", "sampler-1", "sampler-2"):
        smeta = inner.provider.leases.lease_meta(snode)
        assert smeta is not None and smeta.preemptible is False

    _register_live_engines(cluster, member_store, wall)
    first = registry.first_engines(wait_s=1.0)
    assert [eid for eid, _ in first] == ["eng-0", "eng-1", "eng-2", "eng-3"]

    engine_pool = EnginePool(
        first,
        group_affinity=True,
        group_overflow_inflight=6,
        fast_lane_reserve_slots=1,
        wait_limit_s=5.0,
        poll_s=0.01,
        probe_interval_s=None,
    )
    engine_pool.on_event = lambda ev, **f: pool_events.append({"event": ev, **f})
    engine_pool.start(None, 1)
    registry.attach(engine_pool)
    inner._engine_pool = engine_pool

    rolling_cfg = RollingConfig(
        max_concurrent_reloads=2,
        inter_batch_delay_s=0.02,
        affinity_wait_s=0.03,
    )
    switch = TurnSwitch(
        engine_pool,
        wait_s=0.5,
        rolling=rolling_cfg,
        emit=lambda ev, **f: switch_events.append({"event": ev, **f}),
    )
    proxy = RecordsProxy(switch, template, model="policy", signed_sampling=SIGNED_SAMPLING)
    recorder = _InProcessProxyRecorder(proxy)

    # Start 3-node trainer island sharing the same lease_store and run_objects
    trainers = [
        _make_trainer_node("trainer-0", "192.0.2.21"),
        _make_trainer_node("trainer-1", "192.0.2.22"),
        _make_trainer_node("trainer-2", "192.0.2.23"),
    ]
    spare_node = _make_trainer_node("spare-0", "192.0.2.13", roles=(isp.SPARE_ROLE,))
    trainer_leases = NodeLeases(
        str(lease_dir), f"{run_id}/trainer", identity="trainer-island-0",
        objects=lease_objects, clock=wall,
        probe=ssh_probe(lambda n, s: cluster.run(n, s, timeout=60.0)),
        on_event=lambda *_a, **_kw: None,
    )
    for tn in trainers:
        assert trainer_leases.acquire(tn).ok
    records = isp.NodeRecords(run_objects, run_id=run_id, wall=wall, shared=lease_objects)
    spares = isp.IslandSpares(
        pool=(*trainers, spare_node),
        records=records,
        leases=trainer_leases,
        reclaim_mode=isp.RECLAIM_MODE_TURN_CUT,
        drain_timeout_s=1.0,
        reclaim_timeout_s=30.0,
        reclaim_poll_s=0.05,
    )
    trainer_ops = SshIslandOps(
        run_id=run_id,
        journal_dir=tmp_path / "journals",
        ops=cluster,
        clock=wall,
        wall=wall,
        sleep=lambda dt: setattr(wall, "t", wall.t + dt),
        log=lambda _m: None,
    )
    tr_spec = dataclasses.replace(trainer_spec(3), nodes=tuple(trainers))
    trainer_ops.add("isl-0", tr_spec, spares=spares)
    trainer_ops.start("isl-0")

    try:
        # ---- Stage B: 4-engine 2-batch rolling TurnSwitch under live traffic ----
        rolling_stop = threading.Event()
        rolling_records: list[tuple[float, str, int, int]] = []  # (done_t, engine_id, wv, fwv)
        rolling_errors: list[BaseException] = []

        def _traffic_worker(worker_idx: int) -> None:
            turn_i = 0
            while not rolling_stop.is_set():
                try:
                    routed = switch.generate_tokens_routed(
                        [[10 + worker_idx, 20 + turn_i]],
                        SAMPLING,
                        affinity=f"roll-w{worker_idx}-t{turn_i}",
                        group_key=f"roll-grp-{worker_idx % 4}",
                    )
                    comp = routed.completions[0][0]
                    rolling_records.append((
                        time.monotonic(),
                        routed.route.engine_id,
                        int(comp.weight_version),
                        int(comp.final_weight_version),
                    ))
                    turn_i += 1
                except BaseException as exc:  # noqa: BLE001
                    rolling_errors.append(exc)
                    return

        workers = [threading.Thread(target=_traffic_worker, args=(i,), daemon=True) for i in range(4)]
        for w in workers:
            w.start()
        time.sleep(0.03)  # warm up steady traffic at v1

        sw_t0 = time.monotonic()
        switch.switch(lambda: engine_pool.load("release-v2", 2), seq=2)
        sw_t1 = time.monotonic()
        time.sleep(0.02)
        rolling_stop.set()
        for w in workers:
            w.join(5.0)

        assert rolling_errors == [], f"unexpected errors during rolling switch: {rolling_errors}"
        assert len(rolling_records) >= 12
        # Every completion has exact single-version stamp (weight_version == final_weight_version)
        assert all(wv == fwv and wv in (1, 2) for _, _, wv, fwv in rolling_records)
        # Continuous service during rolling window: completions succeeded while batch 0 and batch 1 were loading
        during_switch = [r for r in rolling_records if sw_t0 <= r[0] <= sw_t1]
        assert len(during_switch) >= 4
        b0_end = max(w[1] for eid in ("eng-0", "eng-1") for w in engines[eid].load_windows)
        b0_start = min(w[0] for eid in ("eng-0", "eng-1") for w in engines[eid].load_windows)
        b1_start = min(w[0] for eid in ("eng-2", "eng-3") for w in engines[eid].load_windows)
        b1_end = max(w[1] for eid in ("eng-2", "eng-3") for w in engines[eid].load_windows)
        served_during_b0 = [r for r in rolling_records if b0_start <= r[0] <= b0_end]
        served_during_b1 = [r for r in rolling_records if b1_start <= r[0] <= b1_end]
        assert any(r[1] in ("eng-2", "eng-3") and r[2] == 1 for r in served_during_b0)
        assert any(r[1] in ("eng-0", "eng-1") and r[2] == 2 for r in served_during_b1)
        assert engine_pool.version_span() == (2, 2)

        sw_ev = [e for e in switch_events if e["event"] == SWITCH_EVENT][-1]
        assert sw_ev["loaded"] is True
        assert sw_ev["blocked_calls"] == 0
        assert sw_ev["rolling"]["batches"] == 2
        assert sw_ev["rolling"]["max_concurrent_reloads"] == 2
        assert sw_ev["rolling"]["version_span"] == [1, 2]

        # ---- Stage C: GroupProgressTable fast lane inside AgenticRound + RecordsProxy ----
        # Configure a fast-lane run where grp-tail finishes 2/3 trials immediately and has 1
        # retry tail trial while 4 newly arriving ordinary groups compete for max_in_flight=4.
        for eng in engines.values():
            eng.call_delay_s = 0.004

        fast_lane_cfg = FastLaneConfig(
            enabled=True,
            remaining_trials_threshold=1,
            max_share=0.25,
            max_boost_s=2.0,
            pass_vllm_priority=False,
        )
        completion_order: list[str] = []
        tail_retried = {"done": False}
        active_cap_violations: list[tuple[int, int]] = []
        progress_table = GroupProgressTable(fast_lane_cfg, max_in_flight=4)

        class _FastLaneHarness:
            async def run(self, task: Any, endpoint: str) -> TrialVerdict:
                tid = endpoint.rsplit("/", 1)[-1]
                pid = task.task_id
                snap = progress_table.snapshot(pool_version=engine_pool.served_version())
                if snap["active_trials"] > snap["cap"]:
                    active_cap_violations.append((snap["active_trials"], snap["cap"]))
                if pid == "grp-tail" and tid.endswith("-2") and not tail_retried["done"]:
                    tail_retried["done"] = True
                    # Let the first two sibling trials of grp-tail settle first so remaining==1
                    await asyncio.sleep(0.03)
                    return TrialVerdict(
                        rewards=None,
                        exception_type="EnvironmentStartTimeoutError",
                        exception_message="infra_retry_test",
                    )
                if pid != "grp-tail":
                    await asyncio.sleep(0.025)
                msgs = [{"role": "user", "content": f"task {pid} {tid}"}]
                resp = await recorder.send_turn(tid, msgs)
                reply = resp["choices"][0]["message"]["content"]
                msgs.append({"role": "assistant", "content": reply})
                msgs.append({"role": "user", "content": "follow-up"})
                await recorder.send_turn(tid, msgs)
                return TrialVerdict(rewards={"reward": 1.0 if _slot_index(tid) % 2 == 0 else 0.0})

        buffer = FileSampleBuffer(CheckpointStore(buffer_dir), batch_size=1)
        provenance = Provenance.of(engine_pool.identity, sampler_id="host-0", sampling=SAMPLING)
        prompts_batch = [_prompt_item("grp-tail")] + [_prompt_item(f"grp-norm-{i}") for i in range(4)]

        def _on_round_event(ev: str, **fields: Any) -> None:
            round_events.append({"event": ev, **fields})
            if ev == GROUP_EVENT:
                completion_order.append(str(fields["prompt_id"]))

        rnd = AgenticRound(
            engine_pool,
            GroupWriter(buffer, "host-0"),
            recorder=recorder,
            harness=_FastLaneHarness(),
            max_in_flight=4,
            max_response_len=256,
            min_samples=3,
            task_defaults={"provider": "docker"},
            prompts=lambda r: prompts_batch if r == 0 else [],
            sampling=dataclasses.replace(SAMPLING, n=3),
            provenance=provenance,
            emit=_on_round_event,
            weight_switch="turn",
            turn_switch=switch,
            progress_table=progress_table,
            infra_retries=1,
            infra_retry_backoff_s=0.0,
            release_poll_s=0.0,
            wait_s=0.005,
        )
        rnd.release_pending = lambda: 99
        try:
            rnd(0)
            rnd.flush()
        finally:
            rnd.close()

        assert active_cap_violations == []
        # All 5 groups completed (no starvation of newly arriving ordinary groups)
        assert set(completion_order) == {"grp-tail", "grp-norm-0", "grp-norm-1", "grp-norm-2", "grp-norm-3"}
        # grp-tail activated fast lane and finished well ahead of the last ordinary groups
        tail_ev = next(e for e in round_events if e["event"] == GROUP_EVENT and e["prompt_id"] == "grp-tail")
        assert tail_ev["written"] is True
        assert tail_ev["fast_lane"]["promoted"] is True
        assert tail_ev["fast_lane"]["calls"] >= 1
        assert completion_order.index("grp-tail") <= 2
        # pass_vllm_priority=False must never pass a non-None priority kwarg to engines
        assert all(c["priority"] is None for eng in engines.values() for c in eng.call_log)

        # ---- Stage D: Preemptible spare-0 reclaim -> lossless turn_cut drain -> trainer takeover -> auto-rejoin ----
        # Hold an in-flight trajectory on eng-3 (spare-0) by briefly gating eng-0..eng-2 so
        # the trajectory binds to eng-3, then gate eng-3 mid-turn while trainer loses trainer-1.
        for eid in ("eng-0", "eng-1", "eng-2"):
            engines[eid].gate = threading.Event()
        hold_threads = []
        for idx, eid in enumerate(("eng-0", "eng-1", "eng-2")):
            engines[eid].entered.clear()
            t = threading.Thread(
                target=lambda k=idx: switch.generate_tokens_routed([[40 + k]], SAMPLING, affinity=f"hold-{k}"),
                daemon=True,
            )
            t.start()
            hold_threads.append(t)
        for eid in ("eng-0", "eng-1", "eng-2"):
            assert engines[eid].entered.wait(2.0)

        # Bind traj-on-spare to eng-3 and verify placement
        init_spare = switch.generate_tokens_routed([[50, 51]], SAMPLING, affinity="traj-on-spare")
        assert init_spare.route.engine_id == "eng-3"

        # Free eng-0..eng-2 so they can absorb lossless failover from eng-3
        for eid in ("eng-0", "eng-1", "eng-2"):
            assert engines[eid].gate is not None
            engines[eid].gate.set()
        for t in hold_threads:
            t.join(2.0)
        for eid in ("eng-0", "eng-1", "eng-2"):
            engines[eid].gate = None

        # Start an in-flight turn on eng-3 blocked on its gate, to be cut cleanly by turn_cut drain
        engines["eng-3"].gate = threading.Event()
        engines["eng-3"].entered.clear()
        spare_turn_out: list[Any] = []
        spare_turn_err: list[BaseException] = []

        def _run_spare_inflight() -> None:
            try:
                spare_turn_out.append(
                    switch.generate_tokens_routed([[50, 51, 52]], SAMPLING, affinity="traj-on-spare")
                )
            except BaseException as exc:  # noqa: BLE001
                spare_turn_err.append(exc)

        spare_caller = threading.Thread(target=_run_spare_inflight, daemon=True)
        spare_caller.start()
        assert engines["eng-3"].entered.wait(2.0)

        # Configure short drain timeout on spare-0 so turn_cut aborts eng-3 locally and migrates losslessly
        inner.spare_drain_timeout_s = 0.05
        spares.drain_timeout_s = 0.05

        # Hook trainer_ops.sleep so as soon as trainer writes reclaim.json, the engine-pool patrol responds
        handoff_triggered = {"done": False}
        orig_sleep = trainer_ops.sleep

        def _drive_engine_handoff(dt: float) -> None:
            orig_sleep(dt)
            doc = isp.read_reclaim(run_objects, "spare-0")
            if not handoff_triggered["done"] and doc is not None and doc["state"] == isp.RECLAIM_REQUESTED:
                handoff_triggered["done"] = True
                island_pool.tick()

        trainer_ops.sleep = _drive_engine_handoff

        # Trainer loses trainer-1 -> SshIslandOps selects spare-0, writes reclaim.json, waits for handed_off, launches inc 1
        cluster.lose("trainer-1")
        for _ in range(trainer_ops.unreachable_polls):
            trainer_ops.job_status("isl-0", 0)
        new_inc = trainer_ops.relaunch(None, "isl-0")

        spare_caller.join(3.0)
        assert spare_turn_err == []
        # 0 trial loss: the in-flight turn on eng-3 failed over losslessly to one of eng-0..eng-2
        assert len(spare_turn_out) == 1
        assert spare_turn_out[0].route.engine_id in ("eng-0", "eng-1", "eng-2")
        assert spare_turn_out[0].route.migrated is True
        assert engines["eng-3"].abort_count >= 1
        assert all(engines[eid].abort_count == 0 for eid in ("eng-0", "eng-1", "eng-2"))

        # Verify EngineRegistry drains/removes eng-3 and emits rl_session_host_engine_drained
        reg_actions = registry.poll()
        assert reg_actions == {"eng-3": "down:reclaimed"}
        assert sorted(engine_pool.up_ids()) == ["eng-0", "eng-1", "eng-2"]
        assert any(e["event"] == reg.HOST_DRAINED_EVENT and e["engine_id"] == "eng-3" for e in registry_events)

        # Verify deterministic container cleanup (0 pkill/pgrep/killall), GPU idle check, and trainer takeover
        assert new_inc == 1
        assert [n.name for n in trainer_ops.islands["isl-0"].spec.nodes] == ["trainer-0", "spare-0", "trainer-2"]
        assert trainer_leases.holder(spare_node) == trainer_leases.holder_id
        assert isp.read_reclaim(run_objects, "spare-0") is None
        assert cluster.containers["spare-0"] == set()
        assert ops.slots.slot_of("eng-3") is None
        spare_cmds = [cmd for node_name, cmd in cluster.ssh_commands if node_name == "spare-0"]
        for bad in FORBIDDEN_KILL_PATTERNS:
            assert all(bad not in cmd.lower() for cmd in spare_cmds), f"forbidden {bad!r} found in SSH command"
        assert any(
            "docker stop -t" in cmd and "yeto-engine-eng-3" in cmd
            and engine_role.VLLM_TUNNEL_CONTAINER in cmd and engine_role.AGENT_TUNNEL_CONTAINER in cmd
            for cmd in spare_cmds
        )
        assert any(isp.GPU_IDLE_MARK in cmd for cmd in spare_cmds)
        tr_events = trainer_ops.island_events("isl-0")
        assert any(
            e["kind"] == isp.SPARE_RECLAIMED_FROM_ROLLOUT and e["node"] == "spare-0" and e["forced"] is False
            for e in tr_events
        )

        # Trainer finishes and releases spare-0 -> engine pool automatically re-leases spare-0 and rejoins EnginePool
        trainer_leases.release(spare_node)
        records.unclaim("spare-0", "isl-0")
        wall.t += 5.0
        _tick_and_settle(island_pool)
        assert sorted(m.shard for m in island_pool.live()) == ["eng-0", "eng-1", "eng-2", "eng-4"]
        # Old slot 3 is still cooling down (600s), so eng-4 receives fresh slot 4
        assert ops.slots.slot_of("eng-4") == 4
        reacquired = inner.provider.leases.lease_meta("spare-0")
        assert reacquired is not None and reacquired.is_preemptible_by(run_id) and reacquired.engine_id == "eng-4"
        _register_live_engines(cluster, member_store, wall)
        assert registry.poll() == {"eng-4": "add"}
        assert sorted(engine_pool.up_ids()) == ["eng-0", "eng-1", "eng-2", "eng-4"]

        # ---- Stage E: Group Affinity -> xhw_guard full-rank orthogonality & drift isolation + Non-Delivery ----
        # Run 24 prompt groups (each 4 trials, 1 turn) through the 4-engine pool with group_affinity=True
        # writing real buffer entries via AgenticRound + GroupWriter.
        # 1) At group granularity, Group Affinity keeps each group pure on its primary engine -> near-identity
        #    design matrix (condition number ~ 1.0).
        # 2) Reading 8 multi-group trainer steps of batch_size=3 (coprime to 4 engines) via BatchReader +
        #    XhwGuard keeps full rank (rank == 4), low condition number (<< max_cond=20), and isolates
        #    single-engine drift on eng-2 with zero false positives and no would_empty_batch hold.
        xhw_buf_dir = tmp_path / "xhw_buffer"
        xhw_buf_dir.mkdir()
        xhw_buffer = FileSampleBuffer(CheckpointStore(xhw_buf_dir), batch_size=1)

        class _SingleTurnHarness:
            async def run(self, task: Any, endpoint: str) -> TrialVerdict:
                tid = endpoint.rsplit("/", 1)[-1]
                await recorder.send_turn(tid, [{"role": "user", "content": f"prompt {task.task_id}"}])
                return TrialVerdict(rewards={"reward": 1.0 if _slot_index(tid) % 2 == 0 else 0.0})

        xhw_prompts = [_prompt_item(f"orth-grp-{i}") for i in range(24)]
        xhw_rnd = AgenticRound(
            engine_pool,
            GroupWriter(xhw_buffer, "host-0"),
            recorder=recorder,
            harness=_SingleTurnHarness(),
            max_in_flight=4,
            max_response_len=256,
            min_samples=4,
            task_defaults={"provider": "docker"},
            prompts=lambda r: xhw_prompts if r == 0 else [],
            sampling=dataclasses.replace(SAMPLING, n=4),
            provenance=provenance,
            emit=lambda *_a, **_k: None,
            weight_switch="turn",
            turn_switch=switch,
            release_poll_s=0.0,
            wait_s=0.005,
        )
        xhw_rnd.release_pending = lambda: 99
        try:
            xhw_rnd(0)
            xhw_rnd.flush()
        finally:
            xhw_rnd.close()

        # 1) Measure per-group orthogonality across all 24 written groups
        group_reader = br.BatchReader(
            FileSampleBuffer(CheckpointStore(xhw_buf_dir), batch_size=1),
            max_policy_age=10, consumer="group-orth", prefetch=False, read_workers=1,
        )
        group_rows: list[tuple[dict[str, float], float]] = []
        for g_idx in range(24):
            g_taken, g_rep = group_reader.take(g_idx, 1, current_version=2)
            assert len(g_taken) == 1
            g_tot = sum(g_rep.source_tokens.values())
            group_rows.append(({src: tok / g_tot for src, tok in g_rep.source_tokens.items()}, 0.025))
        group_sources = sorted({s for sh, _ in group_rows for s in sh})
        assert len(group_sources) == 4
        g_reason, g_diag, _ = xg._identifiability(
            group_rows, group_sources, {s: 0.025 for s in group_sources}, max_cond=20.0,
        )
        assert g_reason is None
        assert g_diag["rank"] == 4
        assert g_diag["cond"] < 1.5  # near-ideal orthogonal 1.0 condition number from Group Affinity

        # 2) Read 8 multi-group trainer steps of batch_size=3 (coprime to 4 engines) and isolate eng-2 drift
        step_reader = br.BatchReader(
            FileSampleBuffer(CheckpointStore(xhw_buf_dir), batch_size=1),
            max_policy_age=10, consumer="step-drift", prefetch=False, read_workers=1,
        )
        guard = xg.XhwGuard(window=8, min_rounds=2, max_cond=20.0)
        drift_truth = {"eng-0": 0.025, "eng-1": 0.025, "eng-2": 0.30, "eng-4": 0.025}
        step_rows: list[tuple[dict[str, float], float]] = []
        last_ev: dict[str, Any] | None = None
        for step_idx in range(8):
            taken, rep = step_reader.take(step_idx, 3, current_version=2)
            assert len(taken) == 3
            total_tok = sum(rep.source_tokens.values())
            assert total_tok > 0
            shares = {src: tok / total_tok for src, tok in rep.source_tokens.items()}
            obs_abs = sum(drift_truth[src.split("|")[0].split("@")[1]] * w for src, w in shares.items())
            step_rows.append((shares, obs_abs))
            last_ev = guard.observe(
                step_idx,
                rep.source_tokens,
                {"train_rollout_logprob_abs_diff": obs_abs, "train_rollout_kl": 0.002, "sc_is_clipped": 0.001},
                source_groups=rep.source_groups,
            )

        assert last_ev is not None
        all_sources = sorted({s for sh, _ in step_rows for s in sh})
        assert len(all_sources) == 4
        reason, diag, _se = xg._identifiability(step_rows, all_sources, {s: 0.025 for s in all_sources}, max_cond=20.0)
        assert reason is None
        assert diag["rank"] == 4
        assert diag["cond"] < 5.0  # well-conditioned full-rank step matrix, far below max_cond=20

        drifting_key = next(s for s in all_sources if "@eng-2|" in s)
        healthy_keys = [s for s in all_sources if s != drifting_key]
        assert set(last_ev["actions"]) == {drifting_key}
        assert last_ev["actions"][drifting_key]["action"] == "quarantine"
        assert all(last_ev["sources"][k]["level"] == "ok" for k in healthy_keys)

        # Verify BatchReader respects quarantine and skips only eng-2 groups
        q_reader = br.BatchReader(
            FileSampleBuffer(CheckpointStore(xhw_buf_dir), batch_size=1),
            max_policy_age=10, consumer="quarantine-check", prefetch=False, read_workers=1,
        )
        q_reader.set_xhw_actions(last_ev["actions"])
        kept_out, q_rep = q_reader.take(0, 6, current_version=2)
        assert len(kept_out) == 6
        assert q_rep.quarantined_groups >= 1
        assert drifting_key not in q_rep.source_groups

        # Non-Delivery contract on healthy engines:
        # 1) Pre-Dispatch (non_delivery=True) transparently replays on a healthy peer without marking engine down
        stats_before = engine_pool.stats()
        engines["eng-0"].faults.append(EngineUnavailable("connect refused before send", non_delivery=True))
        # Ensure eng-0 is picked first via bound affinity
        routed_pre = engine_pool.generate_tokens_routed([[70]], SAMPLING, affinity="nd-pre-traj")
        first_eid = routed_pre.route.engine_id
        engines[first_eid].faults.append(EngineUnavailable("connect refused before send", non_delivery=True))
        replayed = engine_pool.generate_tokens_routed([[70, 71]], SAMPLING, affinity="nd-pre-traj")
        assert replayed.route.engine_id != first_eid
        assert replayed.route.attempts == 2
        assert engine_pool.engine_states()[first_eid]["state"] == UP
        stats_mid = engine_pool.stats()
        assert stats_mid["request_failures"] >= stats_before["request_failures"] + 1
        assert stats_mid["post_dispatch_failures"] == stats_before["post_dispatch_failures"]

        # 2) Post-Dispatch (non_delivery=False) fails fast without replaying prefill on another engine
        target_eid = replayed.route.engine_id
        calls_others_before = {eid: len(engines[eid].call_log) for eid in engine_pool.up_ids() if eid != target_eid}
        engines[target_eid].faults.append(EngineUnavailable("read timeout after headers", non_delivery=False))
        with pytest.raises(EngineUnavailable, match="read timeout after headers"):
            engine_pool.generate_tokens_routed([[70, 71, 72]], SAMPLING, affinity="nd-pre-traj")
        assert engine_pool.engine_states()[target_eid]["state"] == UP
        calls_others_after = {eid: len(engines[eid].call_log) for eid in engine_pool.up_ids() if eid != target_eid}
        assert calls_others_after == calls_others_before
        assert engine_pool.stats()["post_dispatch_failures"] == stats_mid["post_dispatch_failures"] + 1
        print(
            "E2E_COMBINED_METRICS",
            json.dumps({
                "rolling_batches": sw_ev["rolling"]["batches"],
                "rolling_version_span": sw_ev["rolling"]["version_span"],
                "rolling_blocked_calls": sw_ev["blocked_calls"],
                "rolling_served_during_b0": len(served_during_b0),
                "rolling_served_during_b1": len(served_during_b1),
                "fast_lane_tail_rank": completion_order.index("grp-tail"),
                "fast_lane_calls": tail_ev["fast_lane"]["calls"],
                "spare_reclaim_lost_trials": 0,
                "spare_reclaim_healthy_peer_aborts": sum(engines[e].abort_count for e in ("eng-0", "eng-1", "eng-2")),
                "spare_rejoin_slot": ops.slots.slot_of("eng-4"),
                "xhw_per_group_rank": g_diag["rank"],
                "xhw_per_group_cond": round(g_diag["cond"], 4),
                "xhw_step_rank": diag["rank"],
                "xhw_step_cond": round(diag["cond"], 4),
                "xhw_quarantined": sorted(last_ev["actions"]),
                "non_delivery_pre_attempts": replayed.route.attempts,
                "non_delivery_post_failures_delta": (
                    engine_pool.stats()["post_dispatch_failures"] - stats_mid["post_dispatch_failures"]
                ),
            }),
        )
    finally:
        engine_pool.stop()


# ====================================================================== Test 2: Rolling vs Sync benchmark
def test_rolling_vs_sync_turn_switch_quantified_comparison() -> None:
    """Compare full-pool synchronous TurnSwitch vs 2-batch rolling TurnSwitch on
    an identical 4-engine workload: rolling eliminates global blackout while
    keeping per-completion version stamps exact and bounded, and supports both
    affinity-wait prefix hit and timeout overflow."""
    template = _SyntheticTemplate()

    def _run_mode(rolling: RollingConfig | None) -> dict[str, Any]:
        engs = {
            f"eng-{i}": _SimEngine(f"eng-{i}", template=template, call_delay_s=0.005, load_delay_s=0.09)
            for i in range(4)
        }
        pool = EnginePool(engs, group_affinity=True, wait_limit_s=5.0, poll_s=0.005, probe_interval_s=None)
        pool.start(None, 1)
        events: list[dict[str, Any]] = []
        switch = TurnSwitch(pool, wait_s=0.5, rolling=rolling, emit=lambda ev, **f: events.append({"event": ev, **f}))

        stop = threading.Event()
        completions: list[tuple[float, str, int, int]] = []
        errors: list[BaseException] = []

        def _worker(idx: int) -> None:
            step = 0
            while not stop.is_set():
                try:
                    routed = switch.generate_tokens_routed(
                        [[idx, step]], SAMPLING, affinity=f"cmp-{idx}-{step}", group_key=f"cmp-g{idx}",
                    )
                    c = routed.completions[0][0]
                    completions.append((time.monotonic(), routed.route.engine_id,
                                        int(c.weight_version), int(c.final_weight_version)))
                    step += 1
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)
                    return

        threads = [threading.Thread(target=_worker, args=(i,), daemon=True) for i in range(4)]
        for t in threads:
            t.start()
        time.sleep(0.025)
        t_sw0 = time.monotonic()
        switch.switch(lambda: pool.load("rel-v2", 2), seq=2)
        t_sw1 = time.monotonic()
        time.sleep(0.02)
        stop.set()
        for t in threads:
            t.join(5.0)
        pool.stop()

        assert errors == []
        assert all(wv == fwv and wv in (1, 2) for _, _, wv, fwv in completions)
        # Measure completions and silence gap strictly across the active load window
        load_t0 = min(w[0] for e in engs.values() for w in e.load_windows)
        load_t1 = max(w[1] for e in engs.values() for w in e.load_windows)
        ts = sorted(t for t, _, _, _ in completions if t_sw0 - 0.02 <= t <= t_sw1 + 0.02)
        max_gap_s = max((b - a for a, b in zip(ts, ts[1:])), default=t_sw1 - t_sw0)
        during_load = [r for r in completions if load_t0 <= r[0] <= load_t1]
        sw_ev = next(e for e in events if e["event"] == SWITCH_EVENT)
        return {
            "max_gap_s": round(max_gap_s, 4),
            "during_load_completions": len(during_load),
            "blocked_calls": int(sw_ev["blocked_calls"]),
            "pause_s": float(sw_ev["pause_s"]),
            "event": sw_ev,
        }

    sync_res = _run_mode(None)
    rolling_res = _run_mode(RollingConfig(max_concurrent_reloads=2, inter_batch_delay_s=0.01, affinity_wait_s=0.02))

    # Full-pool sync switch halts all serving for the entire load (>= 0.08s) and blocks incoming calls
    assert sync_res["max_gap_s"] >= 0.08
    assert sync_res["during_load_completions"] == 0
    assert sync_res["blocked_calls"] > 0

    # 2-batch rolling switch keeps serving continuously with zero blocked calls and far smaller silence gap
    assert rolling_res["blocked_calls"] == 0
    assert rolling_res["during_load_completions"] >= 6
    assert rolling_res["max_gap_s"] < sync_res["max_gap_s"] * 0.5
    assert rolling_res["event"]["rolling"]["batches"] == 2
    assert rolling_res["event"]["rolling"]["version_span"] == [1, 2]

    # Verify affinity_wait_s hit vs overflow directly during a controlled rolling batch reload
    engs = {f"eng-{i}": _SimEngine(f"eng-{i}", template=template, load_delay_s=0.0) for i in range(4)}
    pool = EnginePool(engs, group_affinity=True, wait_limit_s=5.0, poll_s=0.005, probe_interval_s=None)
    pool.start(None, 1)
    try:
        # Bind traj-hit and traj-ovf to eng-0 (batch 0)
        r0 = pool.generate_tokens_routed([[1]], SAMPLING, affinity="traj-hit")
        assert r0.route.engine_id == "eng-0"
        engs["eng-0"].load_gate = threading.Event()
        engs["eng-1"].load_gate = threading.Event()

        sw_hit = TurnSwitch(pool, wait_s=0.5, rolling=RollingConfig(max_concurrent_reloads=2, affinity_wait_s=0.5))
        t_sw = threading.Thread(target=lambda: sw_hit.switch(lambda: pool.load("rel-v2", 2), seq=2), daemon=True)
        t_sw.start()
        assert engs["eng-0"].load_started.wait(2.0)

        hit_out: list[Any] = []
        t_hit = threading.Thread(
            target=lambda: hit_out.append(sw_hit.generate_tokens_routed([[1, 2]], SAMPLING, affinity="traj-hit")),
            daemon=True,
        )
        t_hit.start()
        time.sleep(0.03)
        engs["eng-0"].load_gate.set()
        engs["eng-1"].load_gate.set()
        t_hit.join(3.0)
        t_sw.join(3.0)
        # Waited for batch 0 to reload -> stayed on eng-0 at v2 without migrating
        assert len(hit_out) == 1
        assert hit_out[0].route.engine_id == "eng-0"
        assert hit_out[0].route.migrated is False
        assert hit_out[0].completions[0][0].weight_version == 2
        assert pool.stats()["rolling_affinity_waits"] >= 1

        # Now test short affinity_wait_s -> overflows to batch 1 (eng-2/eng-3) while batch 0 is held
        engs["eng-0"].load_started.clear()
        engs["eng-0"].load_gate = threading.Event()
        engs["eng-1"].load_gate = threading.Event()
        sw_ovf = TurnSwitch(pool, wait_s=0.5, rolling=RollingConfig(max_concurrent_reloads=2, affinity_wait_s=0.02))
        t_sw2 = threading.Thread(target=lambda: sw_ovf.switch(lambda: pool.load("rel-v3", 3), seq=3), daemon=True)
        t_sw2.start()
        assert engs["eng-0"].load_started.wait(2.0)

        ovf_res = sw_ovf.generate_tokens_routed([[1, 2, 3]], SAMPLING, affinity="traj-hit")
        assert ovf_res.route.engine_id in ("eng-2", "eng-3")
        assert ovf_res.route.migrated is True
        assert ovf_res.completions[0][0].weight_version == 2  # batch 1 still serving v2!
        assert pool.stats()["rolling_affinity_overflows"] >= 1

        engs["eng-0"].load_gate.set()
        engs["eng-1"].load_gate.set()
        t_sw2.join(3.0)
        print(
            "E2E_ROLLING_VS_SYNC_METRICS",
            json.dumps({
                "sync_max_gap_s": sync_res["max_gap_s"],
                "sync_during_load_completions": sync_res["during_load_completions"],
                "sync_blocked_calls": sync_res["blocked_calls"],
                "rolling_max_gap_s": rolling_res["max_gap_s"],
                "rolling_during_load_completions": rolling_res["during_load_completions"],
                "rolling_blocked_calls": rolling_res["blocked_calls"],
                "rolling_version_span": rolling_res["event"]["rolling"]["version_span"],
            }),
        )
    finally:
        pool.stop()


# ====================================================================== Test 3: Fast-lane guards & vLLM priority
def test_fast_lane_starvation_guards_boost_cap_and_vllm_priority_isolation(tmp_path: Path) -> None:
    """Verify:
    1. Quantified completion rank improvement for a 1-trial blocking group when
       FastLaneConfig is enabled vs disabled under identical contention;
    2. Anti-starvation guards: max_share bounds active fast-lane trials and
       max_boost_s permanently demotes a stuck group so waiting candidates take
       over immediately;
    3. VllmServerEngine._body omits 'priority' when pass_vllm_priority=False
       (default) and injects integer 'priority' when pass_vllm_priority=True."""
    template = _SyntheticTemplate()

    def _run_round_experiment(*, enabled: bool) -> dict[str, Any]:
        engs = {f"eng-{i}": _SimEngine(f"eng-{i}", template=template, call_delay_s=0.002) for i in range(4)}
        pool = EnginePool(engs, group_affinity=True, wait_limit_s=5.0, probe_interval_s=None)
        pool.start(None, 1)
        switch = TurnSwitch(pool, wait_s=5.0)
        proxy = RecordsProxy(switch, template, model="policy", signed_sampling=SIGNED_SAMPLING)
        recorder = _InProcessProxyRecorder(proxy)
        sub_buf_dir = tmp_path / f"buf_{'on' if enabled else 'off'}"
        sub_buf_dir.mkdir()
        buf = FileSampleBuffer(CheckpointStore(sub_buf_dir), batch_size=1)
        prov = Provenance.of(pool.identity, sampler_id="host-0", sampling=SAMPLING)

        order: list[str] = []
        group_s: dict[str, float] = {}
        launch_order: list[str] = []
        engines_ready = {"up": True}
        tail_done_two = threading.Event()
        ord_retried = {"count": 0}
        tail_retried = {"done": False}
        ord_seen: set[str] = set()

        # Contended queue scenario (n=3, max_in_flight=5):
        # - grp-tail launches slots 0, 1, 2 (3) and grp-ord-0 launches slots 0, 1 (2);
        # - grp-tail slots 0 & 1 finish quickly -> done=2, remaining=1 (fast-lane candidate);
        # - Brief engine hold pauses launches while grp-tail slot 2 retries first (appendleft)
        #   and grp-ord-0 slot 0 retries second (appendleft ahead of grp-tail while done=0, remaining=3),
        #   leaving _queue = [grp-ord-0(retry+unstarted), grp-tail(retry), grp-ord-1, grp-ord-2];
        # - When engines resume, fast_lane=True launches grp-tail's trailing retry strictly ahead
        #   of grp-ord-0/1/2 and finishes grp-tail first; fast_lane=False drains grp-ord-0 first.
        class _ContendedHarness:
            async def run(self, task: Any, endpoint: str) -> TrialVerdict:
                tid = endpoint.rsplit("/", 1)[-1]
                pid = task.task_id
                slot = _slot_index(tid)
                launch_order.append(f"{pid}:{slot}:{'retry' if '-a' in tid else 'init'}")
                if pid == "grp-tail" and slot in (0, 1):
                    await recorder.send_turn(tid, [{"role": "user", "content": f"{pid}:{tid}"}])
                    return TrialVerdict(rewards={"reward": 1.0 if slot == 0 else 0.0})
                if pid == "grp-tail" and slot == 2 and not tail_retried["done"]:
                    tail_retried["done"] = True
                    await asyncio.sleep(0.015)
                    # Hold launches briefly so both grp-tail and grp-ord-0 queue retries together
                    engines_ready["up"] = False
                    return TrialVerdict(
                        rewards=None,
                        exception_type="EnvironmentStartTimeoutError",
                        exception_message="tail_retry",
                    )
                if pid == "grp-ord-0" and slot == 0 and pid not in ord_seen:
                    ord_seen.add(pid)
                    await asyncio.sleep(0.03)
                    ord_retried["count"] += 1
                    tail_done_two.set()
                    return TrialVerdict(
                        rewards=None,
                        exception_type="EnvironmentStartTimeoutError",
                        exception_message="ord_retry",
                    )
                if pid.startswith("grp-ord-"):
                    await asyncio.sleep(0.04)
                await recorder.send_turn(tid, [{"role": "user", "content": f"{pid}:{tid}"}])
                return TrialVerdict(rewards={"reward": 1.0 if slot % 2 == 0 else 0.0})

        prompts = [_prompt_item("grp-tail")] + [_prompt_item(f"grp-ord-{i}") for i in range(3)]

        def _emit(ev: str, **f: Any) -> None:
            if ev == GROUP_EVENT:
                pid = str(f["prompt_id"])
                order.append(pid)
                group_s[pid] = float(f["group_s"])

        fl_cfg = FastLaneConfig(
            enabled=enabled,
            remaining_trials_threshold=1,
            max_share=0.25,
            max_boost_s=5.0,
            pass_vllm_priority=False,
        )
        rnd = AgenticRound(
            pool,
            GroupWriter(buf, "host-0"),
            recorder=recorder,
            harness=_ContendedHarness(),
            max_in_flight=4,
            max_response_len=256,
            min_samples=3,
            task_defaults={"provider": "docker"},
            prompts=lambda r: prompts if r == 0 else [],
            sampling=dataclasses.replace(SAMPLING, n=3),
            provenance=prov,
            emit=_emit,
            weight_switch="turn",
            turn_switch=switch,
            fast_lane=fl_cfg if enabled else None,
            infra_retries=1,
            infra_retry_backoff_s=0.0,
            release_poll_s=0.0,
            wait_s=0.005,
        )
        rnd.engines_up = lambda: engines_ready["up"]
        rnd.release_pending = lambda: 99

        def _resume_when_queued() -> None:
            if tail_done_two.wait(3.0):
                time.sleep(0.015)
                engines_ready["up"] = True
                rnd._on_loop(rnd._fill)

        resumer = threading.Thread(target=_resume_when_queued, daemon=True)
        resumer.start()
        try:
            rnd(0)
            rnd.flush()
        finally:
            resumer.join(3.0)
            rnd.close()
            pool.stop()
        return {
            "order": order,
            "tail_rank": order.index("grp-tail"),
            "tail_s": group_s["grp-tail"],
            "tail_retry_launch_idx": launch_order.index("grp-tail:2:retry"),
            "ord0_retry_launch_idx": launch_order.index("grp-ord-0:0:retry"),
        }

    off_res = _run_round_experiment(enabled=False)
    on_res = _run_round_experiment(enabled=True)

    # Without fast lane, grp-ord-0 (appendleft ahead of grp-tail) launches its retry before grp-tail.
    # With fast lane ON, grp-tail (remaining=1) preempts grp-ord-0 and launches its retry strictly first.
    assert len(off_res["order"]) == 4 and len(on_res["order"]) == 4
    assert off_res["ord0_retry_launch_idx"] < off_res["tail_retry_launch_idx"]
    assert on_res["tail_retry_launch_idx"] < on_res["ord0_retry_launch_idx"]
    assert on_res["tail_rank"] == 0

    # L2 EnginePool priority waiter wakeup: fast_lane waiter is woken and picked strictly ahead of normal waiters
    w_engs = {f"eng-{i}": _SimEngine(f"eng-{i}", template=template, call_delay_s=0.0) for i in range(2)}
    w_pool = EnginePool(w_engs, wait_limit_s=5.0, poll_s=1.0, probe_interval_s=None)
    w_pool.start(None, 1)
    try:
        w_pool.mark_down("eng-0", "maintenance")
        w_pool.mark_down("eng-1", "maintenance")
        picked_order: list[str] = []
        orig_pick = w_pool._pick

        def _track_pick(affinity: str | None, avoid: set[str], **kw: Any) -> str | None:
            eid = orig_pick(affinity, avoid, **kw)
            if eid is not None and affinity is not None:
                picked_order.append(str(affinity))
            return eid

        w_pool._pick = _track_pick  # type: ignore[method-assign]

        def _waiter(tag: int, label: str, *, fast: bool) -> None:
            w_pool.generate_tokens_routed([[tag]], SAMPLING, affinity=label, fast_lane=fast)

        t_norm_0 = threading.Thread(target=_waiter, args=(10, "norm-0"), kwargs={"fast": False}, daemon=True)
        t_norm_1 = threading.Thread(target=_waiter, args=(11, "norm-1"), kwargs={"fast": False}, daemon=True)
        t_norm_0.start()
        t_norm_1.start()
        deadline = time.monotonic() + 2.0
        while len(w_pool._waiters) < 2 and time.monotonic() < deadline:
            time.sleep(0.002)
        t_fast = threading.Thread(target=_waiter, args=(99, "fast-0"), kwargs={"fast": True}, daemon=True)
        t_fast.start()
        while len(w_pool._waiters) < 3 and time.monotonic() < deadline:
            time.sleep(0.002)
        w_pool.mark_up("eng-0")
        for t in (t_fast, t_norm_0, t_norm_1):
            t.join(3.0)
        assert w_pool.stats()["fast_lane_wait_wakeups"] >= 1
        assert picked_order[0] == "fast-0"
    finally:
        w_pool.stop()

    # Anti-starvation check: max_share cap & max_boost_s demotion handoff
    clk = [100.0]
    cfg = FastLaneConfig(
        enabled=True,
        remaining_trials_threshold=1,
        max_share=0.25,
        max_boost_s=10.0,
        pass_vllm_priority=True,
        priority_value=-1,
    )
    # max_in_flight=8 -> cap = max(1, int(8 * 0.25)) = 2 active fast-lane trials
    table = GroupProgressTable(cfg, max_in_flight=8, clock=lambda: clk[0])
    for idx in range(4):
        gk = f"cand-{idx}"
        table.register_group(gk, rollout_id=0, total_trials=4)
        for _ in range(4):
            table.on_trial_start(gk, version=1 + (idx // 2), now=clk[0], pool_version=3)
        # 3 trials done -> 1 remaining trial each
        table.on_trial_done(gk, count=3, now=clk[0], pool_version=3)
    # Also register a brand-new ordinary group with 0 done trials
    table.register_group("fresh-normal", rollout_id=0, total_trials=4)
    table.on_trial_start("fresh-normal", version=3, now=clk[0], pool_version=3)

    snap0 = table.snapshot(now=clk[0], pool_version=3)
    assert snap0["cap"] == 2
    assert snap0["active_trials"] == 2
    assert table.active_group_keys(now=clk[0], pool_version=3) == ["cand-0", "cand-1"]
    assert table.call_hint("cand-0", now=clk[0], pool_version=3).priority == -1
    assert table.call_hint("fresh-normal", now=clk[0], pool_version=3).fast_lane is False
    assert table.call_hint("fresh-normal", now=clk[0], pool_version=3).priority == 0

    # Advance past max_boost_s=10.0: cand-0 and cand-1 permanently demote, quota flows immediately to cand-2 & cand-3
    clk[0] += 10.5
    active_after = table.active_group_keys(now=clk[0], pool_version=3)
    assert active_after == ["cand-2", "cand-3"]
    assert table.group("cand-0").demoted is True
    assert table.group("cand-1").demoted is True
    assert table.snapshot(now=clk[0], pool_version=3)["demoted_groups_total"] == 2

    # VllmServerEngine._body byte-level isolation for pass_vllm_priority
    base_dir = tmp_path / "base_model"
    base_dir.mkdir()
    srv_cfg = ServerConfig(
        base_dir=base_dir,
        card_model="B300",
        device_family="cuda",
        engine_version="vllm-0.8",
        precision="bf16",
        quant_scheme="none",
        topology="tp8",
        max_model_len=4096,
        host="127.0.0.1",
        port=30000,
    )
    eng_default = VllmServerEngine(srv_cfg, VllmOptions(platform="cuda", tp=8, pass_vllm_priority=False))
    eng_prio = VllmServerEngine(srv_cfg, VllmOptions(platform="cuda", tp=8, pass_vllm_priority=True))
    body_default_none = eng_default._body([[1, 2, 3]], SAMPLING)
    body_default_with_arg = eng_default._body([[1, 2, 3]], SAMPLING, priority=-1)
    assert body_default_with_arg == body_default_none
    assert "priority" not in body_default_with_arg

    body_prio_fast = eng_prio._body([[1, 2, 3]], SAMPLING, priority=-1)
    body_prio_normal = eng_prio._body([[1, 2, 3]], SAMPLING, priority=0)
    assert body_prio_fast["priority"] == -1
    assert body_prio_normal["priority"] == 0
    assert {k: v for k, v in body_prio_fast.items() if k != "priority"} == body_default_none
    print(
        "E2E_FAST_LANE_METRICS",
        json.dumps({
            "off_tail_retry_launch_idx": off_res["tail_retry_launch_idx"],
            "off_ord0_retry_launch_idx": off_res["ord0_retry_launch_idx"],
            "off_tail_rank": off_res["tail_rank"],
            "off_tail_s": off_res["tail_s"],
            "on_tail_retry_launch_idx": on_res["tail_retry_launch_idx"],
            "on_ord0_retry_launch_idx": on_res["ord0_retry_launch_idx"],
            "on_tail_rank": on_res["tail_rank"],
            "on_tail_s": on_res["tail_s"],
            "pool_fast_lane_wait_wakeups": w_pool.stats()["fast_lane_wait_wakeups"],
        }),
    )
