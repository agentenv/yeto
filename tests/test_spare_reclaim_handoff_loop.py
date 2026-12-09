"""End-to-end state-machine tests for the preemptible trainer-spare reclaim loop:

* SSH engine pool borrows a ``trainer-spare`` node with preemptible lease metadata
  and attaches it to ``EnginePool`` via ``EngineRegistration`` + ``EngineRegistry``;
* Trainer island writes atomic same-run ``fleet/nodes/<name>/reclaim.json``;
* ``EnginePool.drain_engine`` drains in-flight calls and migrates traffic losslessly
  (including ``turn_cut`` local abort failover without disturbing healthy peers);
* ``EngineRegistration`` transitions to ``draining`` / ``left("reclaimed_for_trainer")``
  and ``EngineRegistry`` emits ``rl_session_host_engine_drained`` + removes the engine;
* ``SshEngineOps`` stops only deterministic container names (``yeto-engine-<shard>``,
  ``yeto-engine-tunnel-vllm``, ``yeto-engine-tunnel-agent``; zero fuzzy ``pkill``),
  releases ``EngineSlots``, verifies GPU compute processes and memory are zero,
  releases the node lease, and advances ``reclaim.json`` to ``handed_off``;
* Residual GPU compute processes or memory block ``handed_off`` and emit an alert
  without releasing the lease;
* Cross-run ``reclaim.json`` is strictly ignored across ``SshEngineOps``,
  ``EngineRegistry``, and ``engine_agent_entry``;
* After the trainer finishes and releases the node (no lease, no claim, no active
  reclaim, not quarantined), subsequent pool patrols automatically re-lease the node,
  allocate a new ``EngineSlots`` port slot, start deterministic containers, and rejoin
  ``EnginePool``.
"""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from tests.test_engine_agent import _spec as _agent_spec
from tests.test_rl_engine_pool import _Clock, _Engine
from yeto.launch import island_spares as isp
from yeto.launch import ssh_sampler_pool as sp
from yeto.launch.nc import engine_role
from yeto.launch.node_lease import PROBE_MARK, NodeLeased, NodeLeases
from yeto.launch.pool.island_pool import IslandPool, PoolConfig
from yeto.launch.pool.status import ElasticConfig
from yeto.rl.engine import engine_agent_entry as agent_entry
from yeto.rl.engine import engine_registry as reg
from yeto.rl.engine.engine_agent import SECRET_HEADER
from yeto.rl.engine.engine_pool import DOWN, UP, EnginePool
from yeto.rl.engine.object_store import DirectoryObjectStore
from yeto.rl.engine.resume import store_for
from yeto.rl.engine.sampler_engine import Completion, SamplingParams
from yeto.rl.engine.session_host import EnginePorts

PORTS = EnginePorts(vllm_ports=(31000, 31015), agent_ports=(32000, 32015))
FORBIDDEN_KILL_PATTERNS = ("pkill", "pgrep", "killall")


class _Wall:
    def __init__(self, now: float = 1_000_000.0) -> None:
        self.t = float(now)

    def __call__(self) -> float:
        return self.t


class _ControllableEngine(_Engine):
    """Test engine whose generation call can pause behind an external gate until
    released or locally aborted by ``EnginePool.drain_engine``."""

    def __init__(self, ident: int) -> None:
        super().__init__(ident)
        self.gate: threading.Event | None = None
        self.entered = threading.Event()
        self.abort_count = 0

    def generate_tokens(self, prompt_ids: list[list[int]], params: SamplingParams, **kw: Any) -> list[Completion]:
        self.entered.set()
        gate = self.gate
        if gate is not None:
            gate.wait(5.0)
        return super().generate_tokens(prompt_ids, params, **kw)

    def abort_generations(self) -> int:
        self.abort_count += 1
        if self.gate is not None:
            self.gate.set()
        return 1


def _write_inventory(tmp_path: Path, *, lease_dir: Path, run_id: str) -> Path:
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
        "  - name: spare-0\n"
        "    host: 192.0.2.11\n"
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


def _write_pool_cfg(tmp_path: Path, *, inv: Path, run_id: str,
                    allow_trainer_spares: bool = True,
                    spare_reclaim_mode: str = "turn_cut",
                    spare_drain_timeout_s: float = 30.0,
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
                "pool": {"vllm_ports": "31000-31015", "agent_ports": "32000-32015"},
            },
        },
    }), encoding="utf-8")
    return {
        "role": "engine",
        "run": run_id,
        "run_prefix": f"runs/{run_id}",
        "shard_base": "eng",
        "target": 2,
        "accounts": [0, 1],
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
            "allow_trainer_spares": allow_trainer_spares,
            "spare_reclaim_mode": spare_reclaim_mode,
            "spare_drain_timeout_s": spare_drain_timeout_s,
            "node_runtime": False,
        },
        "engine_tunnel": {
            "user": "yeto-tunnel",
            "host": "192.0.2.20",
            "key": {"path": str(key_path)},
            "port_slots": 4,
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


class FakeSshFleet:
    """Deterministic fake SSH cluster modelling engine containers, dual reverse tunnels,
    uploaded specs, and GPU compute processes / VRAM per node."""

    def __init__(self, host_to_node: dict[str, str]) -> None:
        self.host_to_node = dict(host_to_node)
        self.calls: list[tuple[str, str]] = []  # (node_name, ssh_cmd)
        self.files: dict[tuple[str, str], str] = {}
        self.containers: dict[str, set[str]] = {n: set() for n in host_to_node.values()}
        self.tunnel_events: dict[tuple[str, str], str] = {}
        self.gpu_procs: dict[str, list[str]] = {n: [] for n in host_to_node.values()}
        self.gpu_mem_mib: dict[str, list[tuple[int, float]]] = {n: [(0, 4.0)] for n in host_to_node.values()}
        self.sticky_gpu_procs: dict[str, list[str]] = {}  # survive container stop until cleared by test
        self.sticky_gpu_mem_mib: dict[str, list[tuple[int, float]]] = {}

    def _node_from_argv(self, argv: list[str]) -> str:
        for token in argv:
            if token in self.host_to_node:
                return self.host_to_node[token]
        return "unknown"

    def __call__(self, argv: list[str], **kw: Any) -> SimpleNamespace:
        argv = list(argv)
        if not argv or argv[0] != "ssh":
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        node = self._node_from_argv(argv)
        cmd = argv[-1]
        self.calls.append((node, cmd))

        # Preflight card check
        if "YETO_SSH_CARDS_BEGIN" in cmd:
            cards = "\n".join(f"{i}, NVIDIA B300, 294912" for i in range(8))
            out = (f"YETO_SSH_ARCH x86_64\nYETO_SSH_FREE_GIB 500\n"
                   f"YETO_SSH_CARDS_BEGIN\n{cards}\nYETO_SSH_CARDS_END rc=0\n")
            return SimpleNamespace(returncode=0, stdout=out, stderr="")

        # File upload via stdin
        if "cat > " in cmd and kw.get("input") is not None:
            match = re.search(r"cat > (\S+)\.tmp", cmd)
            if match:
                remote = match.group(1).strip("'\"")
                self.files[(node, remote)] = str(kw["input"])
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        # Tunnel container start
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

        # Engine container start
        if "YETO_SSH_STARTED container=" in cmd:
            m = re.search(r"YETO_SSH_STARTED container=([A-Za-z0-9_.-]+)", cmd)
            cname = m.group(1) if m else "yeto-engine-unknown"
            self.containers[node].add(cname)
            self.gpu_procs[node] = [f"9001, python3, 81920 MiB"]
            self.gpu_mem_mib[node] = [(0, 81920.0)]
            return SimpleNamespace(returncode=0, stdout=f"YETO_SSH_STARTED container={cname}\n", stderr="")

        # Deterministic container stop (stop_engine_command)
        if "echo stopped" in cmd:
            m = re.search(r"stop -t \d+ ([A-Za-z0-9_.-]+)", cmd)
            if m:
                self.containers[node].discard(m.group(1))
            for tname in (*engine_role.TUNNEL_CONTAINERS, engine_role.TUNNEL_CONTAINER):
                if tname in cmd:
                    self.containers[node].discard(tname)
            if not any(c.startswith(engine_role.ENGINE_CONTAINER_PREFIX) for c in self.containers[node]):
                self.gpu_procs[node] = list(self.sticky_gpu_procs.get(node, ()))
                self.gpu_mem_mib[node] = list(self.sticky_gpu_mem_mib.get(node, [(0, 4.0)]))
            return SimpleNamespace(returncode=0, stdout="stopped\n", stderr="")

        # GPU idle verification script (island_spares.gpu_idle_check_script)
        if isp.GPU_IDLE_MARK in cmd:
            procs = self.sticky_gpu_procs.get(node, self.gpu_procs.get(node, []))
            mem = self.sticky_gpu_mem_mib.get(node, self.gpu_mem_mib.get(node, [(0, 4.0)]))
            lines = [f"{isp.GPU_IDLE_MARK} rc=0"]
            for proc in procs:
                lines.append(f"{isp.GPU_IDLE_MARK} proc={proc}")
            lines.append(f"{isp.GPU_IDLE_MARK} mem_rc=0")
            for idx, used in mem:
                lines.append(f"{isp.GPU_IDLE_MARK} mem={idx}, {used:.0f}")
            lines.append(f"{isp.GPU_IDLE_MARK} done")
            return SimpleNamespace(returncode=0, stdout="\n".join(lines) + "\n", stderr="")

        # Lease takeover probe (node_lease.still_runs_script)
        if PROBE_MARK in cmd:
            found = "".join(
                f"{PROBE_MARK} found=container:{c}\n"
                for c in sorted(self.containers.get(node, ()))
            )
            return SimpleNamespace(returncode=0, stdout=f"{found}{PROBE_MARK} done\n", stderr="")

        # Probe
        if "YETO_NC_PROBE" in cmd:
            running = any(c.startswith(engine_role.ENGINE_CONTAINER_PREFIX) for c in self.containers[node])
            if running:
                return SimpleNamespace(returncode=0, stdout="YETO_NC_PROBE status=running exit=- joined=1\n", stderr="")
            return SimpleNamespace(returncode=0, stdout="YETO_NC_PROBE status=absent exit=- joined=0\n", stderr="")

        return SimpleNamespace(returncode=0, stdout="", stderr="")


def _build_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *,
               run_id: str = "run-c3", slot_cooldown_s: float = 600.0,
               spare_drain_timeout_s: float = 1.0):
    state_dir = tmp_path / "state"
    lease_dir = tmp_path / "leases"
    run_store_dir = tmp_path / "run_store"
    member_dir = tmp_path / "member_store"
    for d in (state_dir, lease_dir, run_store_dir, member_dir):
        d.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("yeto.launch.nc.tunnel.state_dir", lambda: state_dir)
    inv = _write_inventory(tmp_path, lease_dir=lease_dir, run_id=run_id)
    cfg = _write_pool_cfg(tmp_path, inv=inv, run_id=run_id, allow_trainer_spares=True,
                          spare_drain_timeout_s=spare_drain_timeout_s, slot_cooldown_s=slot_cooldown_s)
    fleet = FakeSshFleet({"192.0.2.10": "sampler-0", "192.0.2.11": "spare-0"})
    wall = _Wall(1_000_000.0)
    mono = _Clock()
    mono.now = 1000.0
    run_objects = DirectoryObjectStore(run_store_dir)
    member_store = store_for(str(member_dir))

    engines: dict[str, _ControllableEngine] = {}
    pool_events: list[dict[str, Any]] = []
    registry_events: list[dict[str, Any]] = []
    reclaim_callbacks: list[tuple[str, dict[str, Any]]] = []

    def build_engine(record: reg.EngineRecord) -> _ControllableEngine:
        idx = int(record.engine_id.rsplit("-", 1)[1])
        eng = _ControllableEngine(idx)
        engines[record.engine_id] = eng
        return eng

    registry = reg.EngineRegistry(
        member_store,
        build_engine,
        ports=PORTS,
        verify=None,
        emit=lambda ev, **f: registry_events.append({"event": ev, **f}),
        clock=mono,
        wall=wall,
        threaded=False,
        stale_s=60.0,
        listeners=None,
        run_id=run_id,
        reclaim_store=run_objects,
        on_reclaim=lambda eid, info: reclaim_callbacks.append((eid, dict(info))),
    )

    ops = sp.ssh_engine_ops(
        cfg,
        run=fleet,
        state_dir=tmp_path / "state",
        clock=wall,
        monotonic=mono,
        sleep=lambda s: None,
        reclaim_objects=run_objects,
        registry_store=member_store,
    )
    inner: sp.SshEngineOps = ops.__dict__["_ops"]
    monkeypatch.setattr(inner, "upload_code", lambda node: f"/srv/yeto/{run_id}/yeto/deadbeef")

    pool_cfg = PoolConfig(
        target=2,
        accounts=[0, 1],
        shard_base="eng",
        elastic=ElasticConfig(start_timeout_s=600.0),
    )
    island_pool = IslandPool(pool_cfg, ops, clock=wall)
    records = isp.NodeRecords(run_objects, run_id=run_id, wall=wall)
    trainer_leases = NodeLeases(str(lease_dir), f"{run_id}/trainer", identity="trainer-id", clock=wall)

    return SimpleNamespace(
        run_id=run_id,
        cfg=cfg,
        fleet=fleet,
        wall=wall,
        mono=mono,
        run_objects=run_objects,
        member_store=member_store,
        engines=engines,
        pool_events=pool_events,
        registry_events=registry_events,
        reclaim_callbacks=reclaim_callbacks,
        registry=registry,
        ops=ops,
        inner=inner,
        island_pool=island_pool,
        records=records,
        trainer_leases=trainer_leases,
        lease_dir=lease_dir,
        events_path=state_dir / f"events-{run_id}.jsonl",
    )


def _tick_and_settle_starts(env: Any, *, rounds: int = 3) -> None:
    """Drive IslandPool ticks and wait for any background starts launched by SshEngineOps."""
    for _ in range(rounds):
        env.island_pool.tick()
        for fut in list(env.island_pool._starts.values()):
            fut.result(timeout=5.0)
    env.island_pool.tick()


def _register_started_engines(env: Any) -> dict[str, reg.EngineRegistration]:
    """Simulate the started engine agents writing their EngineRegistration records."""
    regs: dict[str, reg.EngineRegistration] = {}
    for (node, path), text in list(env.fleet.files.items()):
        if not path.endswith(".json") or "/engine/" not in path:
            continue
        doc = json.loads(text)
        ea = doc.get("engine_agent") or {}
        eid = ea.get("engine_id")
        if not eid or f"{engine_role.ENGINE_CONTAINER_PREFIX}{eid}" not in env.fleet.containers[node]:
            continue
        settings = reg.register_settings(ea["register"])
        assert settings is not None
        r = reg.EngineRegistration(
            env.member_store, settings, engine_id=eid, incarnation=f"inc-{eid}",
            emit=lambda *a, **k: None, wall=env.wall,
        )
        r.join(beat_thread=False)
        regs[eid] = r
    return regs


def test_full_preemptible_spare_reclaim_handoff_and_rejoin_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Full end-to-end closed loop:
    borrow trainer-spare -> serve traffic -> trainer writes reclaim.json -> EnginePool.drain_engine
    losslessly migrates traffic -> leave('reclaimed_for_trainer') -> deterministic container stop
    & EngineSlots release -> GPU zero check -> lease release & handed_off -> trainer finishes ->
    subsequent pool patrol automatically re-leases spare, starts containers, and rejoins EnginePool."""
    env = _build_env(tmp_path, monkeypatch, run_id="run-loop", slot_cooldown_s=600.0)

    # Phase 1: IslandPool orders both sampler-0 (slot 0) and trainer-spare spare-0 (slot 1)
    _tick_and_settle_starts(env)

    live = {m.shard: m for m in env.island_pool.live()}
    assert set(live) == {"eng-0", "eng-1"}
    assert env.ops.slots.held() == {"eng-0": 0, "eng-1": 1}

    # Verify spare-0 carries preemptible lease metadata and opt-in reclaim spec, while sampler-0 does not
    spare_meta = env.inner.provider.leases.lease_meta("spare-0")
    assert spare_meta is not None and spare_meta.is_preemptible_by("run-loop")
    assert spare_meta.engine_id == "eng-1"
    sampler_meta = env.inner.provider.leases.lease_meta("sampler-0")
    assert sampler_meta is not None and sampler_meta.preemptible is False

    spare_spec = json.loads(env.fleet.files[("spare-0", "/srv/yeto/run-loop/engine/eng-1.json")])
    assert spare_spec["engine_agent"]["register"]["node"] == "spare-0"
    assert spare_spec["engine_agent"]["reclaim"]["run_id"] == "run-loop"
    assert spare_spec["engine_agent"]["reclaim"]["node"] == "spare-0"
    sampler_spec = json.loads(env.fleet.files[("sampler-0", "/srv/yeto/run-loop/engine/eng-0.json")])
    assert "reclaim" not in sampler_spec["engine_agent"]
    assert "node" not in sampler_spec["engine_agent"]["register"]

    # Register both engines and build real EnginePool
    _register_started_engines(env)
    first = env.registry.first_engines(wait_s=1.0)
    assert sorted(eid for eid, _ in first) == ["eng-0", "eng-1"]
    engine_pool = EnginePool(first, clock=time.monotonic, wait_limit_s=5.0, probe_interval_s=None)
    engine_pool.on_event = lambda ev, **f: env.pool_events.append({"event": ev, **f})
    engine_pool.start(None, 3)
    env.registry.attach(engine_pool)
    env.inner._engine_pool = engine_pool

    # Bind trajectory "traj-1" to eng-1, then hold an in-flight call on eng-1 while reclaim begins
    env.engines["eng-0"].gate = None
    # Serve initial turn on eng-1 by temporarily pausing or placing load on eng-0
    first_routed = engine_pool.generate_tokens_routed([[1, 2]], SamplingParams(max_tokens=16), affinity="traj-1")
    if first_routed.route.engine_id == "eng-0":
        # Issue another trajectory that lands on eng-1 (least loaded while eng-0 has a call in flight)
        hold_e0 = threading.Event()
        env.engines["eng-0"].gate = hold_e0
        t_e0 = threading.Thread(
            target=lambda: engine_pool.generate_tokens_routed([[1]], SamplingParams(max_tokens=16), affinity="traj-0"),
            daemon=True,
        )
        t_e0.start()
        assert env.engines["eng-0"].entered.wait(2.0)
        routed_spare = engine_pool.generate_tokens_routed([[3, 4]], SamplingParams(max_tokens=16), affinity="traj-spare")
        assert routed_spare.route.engine_id == "eng-1"
        hold_e0.set()
        t_e0.join(2.0)
        env.engines["eng-0"].gate = None
        bound_traj = "traj-spare"
    else:
        bound_traj = "traj-1"

    # Start an in-flight turn on eng-1 and release it while drain_engine waits
    inflight_gate = threading.Event()
    env.engines["eng-1"].gate = inflight_gate
    env.engines["eng-1"].entered.clear()
    inflight_out: list[Any] = []
    inflight_thread = threading.Thread(
        target=lambda: inflight_out.append(
            engine_pool.generate_tokens_routed([[5, 6]], SamplingParams(max_tokens=16), affinity=bound_traj)
        ),
        daemon=True,
    )
    inflight_thread.start()
    assert env.engines["eng-1"].entered.wait(2.0)

    # Phase 2: Trainer island claims spare-0 and atomically writes reclaim.json
    assert env.records.claim("spare-0", "island-0") is None
    won, reclaim_doc = env.records.request_reclaim(
        "spare-0", island="island-0", engine_id="eng-1",
        lease_holder=spare_meta.holder, mode="turn_cut", drain_timeout_s=5.0,
    )
    assert won is True and reclaim_doc is not None

    # Release the in-flight call slightly after drain_engine starts so it drains cleanly
    def _release_soon() -> None:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if engine_pool.engine_states().get("eng-1", {}).get("state") == "draining":
                break
            time.sleep(0.01)
        inflight_gate.set()

    releaser = threading.Thread(target=_release_soon, daemon=True)
    releaser.start()

    # Patrol tick detects reclaim.json -> drain_engine -> leave -> deterministic stop -> GPU idle -> lease release -> handed_off
    env.island_pool.tick()
    releaser.join(3.0)
    inflight_thread.join(3.0)
    assert len(inflight_out) == 1 and inflight_out[0].route.engine_id == "eng-1"

    # Follow-up turn of bound_traj migrates losslessly to eng-0 with zero trial loss
    next_turn = engine_pool.generate_tokens_routed([[5, 6, 7]], SamplingParams(max_tokens=16), affinity=bound_traj)
    assert next_turn.route.engine_id == "eng-0"

    # Verify EngineRegistration was marked left("reclaimed_for_trainer") and EngineRegistry removes eng-1
    rec_docs = dict(reg.read_records(env.member_store))
    eng1_doc = rec_docs[reg.record_key("eng-1", "inc-eng-1")]
    assert eng1_doc["state"] == reg.LEFT and eng1_doc["leave_reason"] == reg.RECLAIM_LEAVE_REASON

    reg_actions = env.registry.poll()
    assert reg_actions == {"eng-1": "down:reclaimed"}
    assert "eng-1" not in engine_pool.engine_states()
    assert engine_pool.up_ids() == ["eng-0"]
    assert any(e["event"] == reg.HOST_DRAINED_EVENT and e["engine_id"] == "eng-1" for e in env.registry_events)
    assert len(env.reclaim_callbacks) == 1 and env.reclaim_callbacks[0][0] == "eng-1"

    # Verify deterministic stop (no pkill), EngineSlots freed, GPU verified idle, lease released, handed_off
    assert env.fleet.containers["spare-0"] == set()
    assert env.ops.slots.slot_of("eng-1") is None
    assert env.inner.provider.leases.holder("spare-0") is None
    final_reclaim = env.records.reclaim_record("spare-0")
    assert final_reclaim is not None and final_reclaim["state"] == isp.RECLAIM_HANDED_OFF

    # Audit every SSH command sent to spare-0: deterministic names only, zero fuzzy pkill/pgrep/killall
    spare_cmds = [cmd for n, cmd in env.fleet.calls if n == "spare-0"]
    for bad in FORBIDDEN_KILL_PATTERNS:
        assert all(bad not in cmd for cmd in spare_cmds), f"forbidden {bad!r} found in SSH command"
    assert any(
        "docker stop -t" in cmd and "yeto-engine-eng-1" in cmd
        and engine_role.VLLM_TUNNEL_CONTAINER in cmd and engine_role.AGENT_TUNNEL_CONTAINER in cmd
        for cmd in spare_cmds
    )
    assert any(isp.GPU_IDLE_MARK in cmd for cmd in spare_cmds)

    # Verify IslandPool retired eng-1 cleanly and did NOT re-SSH into spare-0 during drain
    ssh_count_after_handoff = len([c for c in env.fleet.calls if c[0] == "spare-0"])
    assert [m.shard for m in env.island_pool.live()] == ["eng-0"]

    # Phase 3: Trainer takes over spare-0 (acquires trainer lease, clears reclaim.json, keeps claim.json)
    assert env.trainer_leases.acquire("spare-0").ok is True
    assert env.records.clear_reclaim("spare-0", island="island-0") is True
    env.island_pool.tick()
    assert [m.shard for m in env.island_pool.live()] == ["eng-0"]
    assert len([c for c in env.fleet.calls if c[0] == "spare-0"]) == ssh_count_after_handoff

    # Phase 4: Trainer finishes and releases spare-0 -> engine pool automatically re-leases and rejoins EnginePool
    env.trainer_leases.release("spare-0")
    env.records.unclaim("spare-0", "island-0")
    env.wall.t += 5.0  # well below slot_cooldown_s=600s and LEASE_READ_CACHE_S=15s

    _tick_and_settle_starts(env)

    live_after = {m.shard: m for m in env.island_pool.live()}
    assert set(live_after) == {"eng-0", "eng-2"}
    # Slot 1 is still cooling down (600s), so EngineSlots assigns a fresh port slot (slot 2) without conflict
    assert env.ops.slots.slot_of("eng-2") == 2
    reacquired_meta = env.inner.provider.leases.lease_meta("spare-0")
    assert reacquired_meta is not None and reacquired_meta.is_preemptible_by("run-loop")
    assert reacquired_meta.engine_id == "eng-2"
    assert {"yeto-engine-eng-2", engine_role.VLLM_TUNNEL_CONTAINER, engine_role.AGENT_TUNNEL_CONTAINER} \
        <= env.fleet.containers["spare-0"]

    # New agent registers eng-2 and EngineRegistry admits it back into EnginePool
    _register_started_engines(env)
    assert env.registry.poll() == {"eng-2": "add"}
    assert sorted(engine_pool.up_ids()) == ["eng-0", "eng-2"]
    engine_pool.stop()


def test_turn_cut_timeout_local_abort_fails_over_losslessly_without_disturbing_peer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When an in-flight turn on the reclaimed spare hangs past drain_timeout_s,
    EnginePool.drain_engine locally aborts only the reclaimed engine and retries the
    call losslessly on the healthy peer before containers stop."""
    env = _build_env(tmp_path, monkeypatch, run_id="run-cut", spare_drain_timeout_s=0.05)

    _tick_and_settle_starts(env)
    _register_started_engines(env)
    first = env.registry.first_engines(wait_s=1.0)
    assert sorted(eid for eid, _ in first) == ["eng-0", "eng-1"]
    engine_pool = EnginePool(first, clock=time.monotonic, wait_limit_s=5.0, probe_interval_s=None)
    engine_pool.start(None, 1)
    env.registry.attach(engine_pool)
    env.inner._engine_pool = engine_pool

    # Hold eng-0 busy so a new trajectory lands on eng-1, then block eng-1 indefinitely
    gate_e0 = threading.Event()
    env.engines["eng-0"].gate = gate_e0
    t_e0 = threading.Thread(
        target=lambda: engine_pool.generate_tokens_routed([[1]], SamplingParams(max_tokens=16), affinity="peer-traj"),
        daemon=True,
    )
    t_e0.start()
    assert env.engines["eng-0"].entered.wait(2.0)

    gate_e1 = threading.Event()
    env.engines["eng-1"].gate = gate_e1
    call_result: list[Any] = []
    t_e1 = threading.Thread(
        target=lambda: call_result.append(
            engine_pool.generate_tokens_routed([[9, 10]], SamplingParams(max_tokens=16), affinity="victim-traj")
        ),
        daemon=True,
    )
    t_e1.start()
    assert env.engines["eng-1"].entered.wait(2.0)
    # Free eng-0 so it can absorb the lossless failover of victim-traj
    gate_e0.set()
    t_e0.join(2.0)
    env.engines["eng-0"].gate = None

    # Trainer requests reclaim with short drain_timeout_s (0.05s)
    env.records.request_reclaim("spare-0", island="island-0", engine_id="eng-1",
                                mode="turn_cut", drain_timeout_s=0.05)
    results = env.ops.poll_reclaims()
    assert len(results) == 1
    res = results[0]
    assert res.ok is True and res.handed_off is True
    assert res.drain_report is not None and res.drain_report.aborted_calls == 1
    assert env.engines["eng-1"].abort_count >= 1
    assert env.engines["eng-0"].abort_count == 0  # healthy peer untouched

    # The interrupted call transparently failed over to eng-0 and returned a valid completion
    t_e1.join(3.0)
    assert len(call_result) == 1 and call_result[0].route.engine_id == "eng-0"
    assert env.records.reclaim_record("spare-0")["state"] == isp.RECLAIM_HANDED_OFF
    engine_pool.stop()


def test_residual_gpu_process_and_memory_block_handed_off_and_emit_alert(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Residual GPU compute processes or residual GPU memory > threshold must block
    lease release and handed_off, emit an alert event, and succeed once cleared."""
    env = _build_env(tmp_path, monkeypatch, run_id="run-gpu")
    _tick_and_settle_starts(env)

    # Case 1: lingering compute process survives container stop
    env.fleet.sticky_gpu_procs["spare-0"] = ["44210, python3, 4096 MiB"]
    env.records.request_reclaim("spare-0", island="island-0", engine_id="eng-1")

    res = env.ops.poll_reclaims()
    assert len(res) == 1 and res[0].ok is False and res[0].handed_off is False
    assert res[0].stage == "gpu_idle_check" and "residual GPU compute process" in res[0].detail
    assert env.records.reclaim_record("spare-0")["state"] == isp.RECLAIM_REQUESTED
    assert env.inner.provider.leases.holder("spare-0") is not None

    events = [json.loads(line) for line in env.events_path.read_text().splitlines() if line.strip()]
    assert any(
        e["event"].endswith("ssh_spare_reclaim_gpu_not_idle") and e.get("level") == "alert"
        for e in events
    )

    # Case 2: compute processes clear, but GPU memory remains > 512 MiB
    env.fleet.sticky_gpu_procs["spare-0"] = []
    env.fleet.sticky_gpu_mem_mib["spare-0"] = [(0, 4096.0)]
    res2 = env.ops.poll_reclaims()
    assert len(res2) == 1 and res2[0].ok is False and res2[0].handed_off is False
    assert "residual GPU memory" in res2[0].detail
    assert env.records.reclaim_record("spare-0")["state"] == isp.RECLAIM_REQUESTED
    assert env.inner.provider.leases.holder("spare-0") is not None

    # Case 3: GPU memory returns to idle -> next patrol releases lease and advances to handed_off
    env.fleet.sticky_gpu_procs.pop("spare-0", None)
    env.fleet.sticky_gpu_mem_mib.pop("spare-0", None)
    res3 = env.ops.poll_reclaims()
    assert len(res3) == 1 and res3[0].ok is True and res3[0].handed_off is True
    assert env.records.reclaim_record("spare-0")["state"] == isp.RECLAIM_HANDED_OFF
    assert env.inner.provider.leases.holder("spare-0") is None


def test_cross_run_reclaim_strictly_ignored_across_ops_registry_and_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reclaim.json belonging to another run must never affect SshEngineOps,
    EngineRegistry, or engine_agent_entry."""
    env = _build_env(tmp_path, monkeypatch, run_id="run-alpha")
    _tick_and_settle_starts(env)

    _register_started_engines(env)
    first = env.registry.first_engines(wait_s=1.0)
    assert sorted(eid for eid, _ in first) == ["eng-0", "eng-1"]
    engine_pool = EnginePool(first, clock=env.mono, sleep=env.mono.sleep, wait_limit_s=5.0, probe_interval_s=None)
    engine_pool.start(None, 1)
    env.registry.attach(engine_pool)
    env.inner._engine_pool = engine_pool

    # Write a reclaim.json for a DIFFERENT run targeting the same node and engine_id
    foreign_records = isp.NodeRecords(env.run_objects, run_id="run-beta", wall=env.wall)
    won, _ = foreign_records.request_reclaim("spare-0", island="island-0", engine_id="eng-1")
    assert won is True

    # SshEngineOps ignores foreign reclaim completely
    assert env.ops.poll_reclaims() == []
    env.island_pool.tick()
    assert sorted(m.shard for m in env.island_pool.live()) == ["eng-0", "eng-1"]
    assert "yeto-engine-eng-1" in env.fleet.containers["spare-0"]
    assert env.inner.provider.leases.holder("spare-0") is not None
    assert foreign_records.reclaim_record("spare-0")["state"] == isp.RECLAIM_REQUESTED

    # EngineRegistry ignores foreign reclaim completely
    assert env.registry.poll() == {}
    assert sorted(engine_pool.up_ids()) == ["eng-0", "eng-1"]
    assert env.reclaim_callbacks == []
    engine_pool.stop()


def test_quarantined_and_claimed_spares_are_never_released_back_to_engine_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Engine pool must not re-lease a trainer-spare while it is claimed, under active
    reclaim, or quarantined in either run store or shared lease_store."""
    env = _build_env(tmp_path, monkeypatch, run_id="run-guard")

    # Claim blocks account_free and order
    assert env.records.claim("spare-0", "island-0") is None
    assert env.ops.account_free(1) is False
    with pytest.raises(NodeLeased, match="claimed by trainer island"):
        env.ops.order(1)
    env.records.unclaim("spare-0", "island-0")
    assert env.ops.account_free(1) is True

    # Run-store quarantine blocks account_free and order
    env.run_objects.write(f"{isp.NODES_DIR}/spare-0/{isp.QUARANTINE_NAME}", b'{"reason":"xid79"}')
    assert env.ops.account_free(1) is False
    with pytest.raises(NodeLeased, match="quarantined"):
        env.ops.order(1)
    env.run_objects.delete(f"{isp.NODES_DIR}/spare-0/{isp.QUARANTINE_NAME}")
    assert env.ops.account_free(1) is True

    # Shared lease_store quarantine blocks account_free and order
    shared_objects = DirectoryObjectStore(env.lease_dir)
    shared_objects.write(f"{isp.SHARED_NODES_DIR}/spare-0/{isp.QUARANTINE_NAME}", b'{"reason":"xid79"}')
    assert env.ops.account_free(1) is False
    with pytest.raises(NodeLeased, match="quarantined"):
        env.ops.order(1)


def _http_json(url: str, *, secret: str, method: str = "GET", body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {SECRET_HEADER: secret}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read())
    except HTTPError as err:
        return err.code, json.loads(err.read())


def test_engine_agent_entry_opt_in_reclaim_hook_and_default_zero_change(tmp_path: Path) -> None:
    """Verify engine_agent_entry has zero behavior change when reclaim is unconfigured,
    and supports authenticated /agent/reclaim, /agent/state pass-through, cross-run rejection,
    and same-run store reclaim watching when enabled."""
    # 1. Default mode: reclaim disabled -> /agent/state has no 'reclaim', /agent/reclaim is 404
    default_dir = tmp_path / "default"
    default_dir.mkdir()
    spec_default = _agent_spec(default_dir)
    spec_default["engine_agent"]["register"] = {
        "vllm": "http://127.0.0.1:31000", "agent": "http://127.0.0.1:32000", "heartbeat_s": 0.05,
    }
    secret_default = Path(spec_default["engine_agent"]["secret"]["path"]).read_text().strip()
    stop_d, bound_d, codes_d = threading.Event(), {}, []
    ready_d = threading.Event()

    def _on_srv_d(server, agent):
        bound_d["port"] = server.server_address[1]
        ready_d.set()

    td = threading.Thread(
        target=lambda: codes_d.append(agent_entry.run(
            spec_default, environ={}, incarnation="inc-def", stop=stop_d,
            resource_sampler=lambda emit: None, on_server=_on_srv_d,
        )),
        daemon=True,
    )
    td.start()
    assert ready_d.wait(5.0)
    base_d = f"http://127.0.0.1:{bound_d['port']}"
    status_s, state_s = _http_json(f"{base_d}/agent/state", secret=secret_default)
    assert status_s == 200 and "reclaim" not in state_s
    status_r, _ = _http_json(f"{base_d}/agent/reclaim", secret=secret_default, method="POST", body={})
    assert status_r == 404
    stop_d.set()
    td.join(10.0)
    assert codes_d == [0]

    # 2. Preemptible spare mode enabled: watches same-run reclaim.json and rejects cross-run /agent/reclaim
    preempt_dir = tmp_path / "preempt"
    preempt_dir.mkdir()
    spec_preempt = _agent_spec(preempt_dir)
    spec_preempt["engine_agent"]["register"] = {
        "vllm": "http://127.0.0.1:31001", "agent": "http://127.0.0.1:32001",
        "heartbeat_s": 0.05, "node": "spare-0",
    }
    spec_preempt["engine_agent"]["reclaim"] = {
        "run_id": "run-p", "node": "spare-0", "poll_s": 0.05, "mode": "turn_cut", "drain_timeout_s": 12.0,
    }
    secret_p = Path(spec_preempt["engine_agent"]["secret"]["path"]).read_text().strip()
    store_p = store_for(spec_preempt["store"])
    objects_p = DirectoryObjectStore(Path(spec_preempt["store"]))
    stop_p, bound_p, codes_p, hooked = threading.Event(), {}, [], []
    ready_p = threading.Event()

    def _on_srv_p(server, agent):
        bound_p["port"] = server.server_address[1]
        ready_p.set()

    tp = threading.Thread(
        target=lambda: codes_p.append(agent_entry.run(
            spec_preempt, environ={}, incarnation="inc-pre", stop=stop_p,
            resource_sampler=lambda emit: None, on_server=_on_srv_p,
            on_reclaim=lambda snap: hooked.append(dict(snap)),
        )),
        daemon=True,
    )
    tp.start()
    assert ready_p.wait(5.0)
    base_p = f"http://127.0.0.1:{bound_p['port']}"

    # Wait until registration is written UP
    reg_path = Path(spec_preempt["store"]) / reg.record_key("e0", "inc-pre")
    deadline = time.monotonic() + 10.0
    while not reg_path.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert json.loads(reg_path.read_text())["state"] == reg.UP
    assert json.loads(reg_path.read_text())["node"] == "spare-0"

    # /agent/state exposes reclaim status
    st_code, st_doc = _http_json(f"{base_p}/agent/state", secret=secret_p)
    assert st_code == 200 and st_doc["reclaim"]["enabled"] is True and st_doc["reclaim"]["reclaimed"] is False

    # Cross-run HTTP /agent/reclaim is refused with 409 wrong_run
    bad_code, bad_doc = _http_json(
        f"{base_p}/agent/reclaim", secret=secret_p, method="POST", body={"run_id": "other-run"},
    )
    assert bad_code == 409 and bad_doc["error_kind"] == "wrong_run"

    # Cross-run reclaim.json in store is ignored
    isp.request_reclaim(objects_p, "spare-0", run_id="other-run", requested_by="island-9", engine_id="e0")
    time.sleep(0.15)
    assert hooked == [] and json.loads(reg_path.read_text())["state"] == reg.UP
    isp.clear_reclaim(objects_p, "spare-0")

    # Same-run reclaim.json triggers watcher -> registration transitions to DRAINING
    isp.request_reclaim(objects_p, "spare-0", run_id="run-p", requested_by="island-0",
                        engine_id="e0", mode="graceful_drain", drain_timeout_s=15.0)
    deadline = time.monotonic() + 5.0
    while (not hooked or json.loads(reg_path.read_text())["state"] != reg.DRAINING) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert len(hooked) == 1 and hooked[0]["reclaimed"] is True
    draining_doc = json.loads(reg_path.read_text())
    assert draining_doc["state"] == reg.DRAINING
    assert draining_doc["leave_reason"] == reg.RECLAIM_LEAVE_REASON
    assert draining_doc["drain_mode"] == "graceful_drain"

    # Stopping the agent after reclaim writes LEFT with leave_reason="reclaimed_for_trainer"
    stop_p.set()
    tp.join(10.0)
    assert codes_p == [0]
    (_k, left_doc), = reg.read_records(store_p)
    assert left_doc["state"] == reg.LEFT and left_doc["leave_reason"] == reg.RECLAIM_LEAVE_REASON
