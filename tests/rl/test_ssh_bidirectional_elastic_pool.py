"""Comprehensive unit & integration tests for the SSH bidirectional elastic pool
(Tasks 2.1, 2.2, 2.3):

1. ConvertibleBackend protocol refactor keeping ModalConvertibleBackend unchanged
   and lifting Modal-only restriction for SSH inventories with shared lease_store
   (fail-closed when lease_store, fabric_group, hardware, or min_rollout_nodes fail);
2. SshConvertibleBackend lossless bidirectional 1T4R -> 2T3R -> 1T4R transitions
   composing NodeLeases, EnginePool.drain_engine (turn_cut & graceful_drain),
   deterministic container stop/start (SshEngineOps / engine_role, zero pkill),
   GPU VRAM zeroing verification, published policy checksum validation, and
   fault quarantine without lease leaks or collateral damage;
3. ConversionScheduler hysteresis watermarks, min_dwell_s anti-oscillation cooldown,
   and unconditional rollout_capable_nodes >= 1 last-rollout-node refusal;
4. Fleet config, preflight (shape-free + SSH elastic), and budget accounting with
   byte-for-byte zero diff when optional fields are omitted.
"""

from __future__ import annotations

import json
import subprocess
import threading
import types
from pathlib import Path
from typing import Any

import pytest

from yeto.launch import convertible_pool
from yeto.launch.convertible_pool import ConvertibleBackend, ModalConvertibleBackend
from yeto.launch.island_spares import GPU_IDLE_MARK, NodeRecords
from yeto.launch.node_inventory import Node, NodeList, lease_store_of
from yeto.launch.node_lease import NodeLeases
from yeto.launch.ssh_convertible_pool import (
    DIRECTION_ROLLOUT_TO_TRAINER,
    DIRECTION_TRAINER_TO_ROLLOUT,
    DRAIN_MODE_GRACEFUL,
    DRAIN_MODE_TURN_CUT,
    LEASE_ROLE_ENGINE,
    LEASE_ROLE_TRAINER,
    SSH_ELASTIC_QUARANTINED_EVENT,
    SSH_ELASTIC_REFUSED_EVENT,
    SSH_ELASTIC_TRANSITION_EVENT,
    DefaultSshEngineControl,
    SshConvertibleBackend,
    SshElasticConfig,
    SshElasticError,
    validate_ssh_elastic_nodes,
)
from yeto.rl import fleet, up, up_fleet
from yeto.rl.engine.convertible import (
    CONVERSION_DECISION_KIND,
    ConversionError,
    ConversionScheduler,
    ConvertibleNode,
    HysteresisConfig,
    LastRolloutNodeError,
    NodeClass,
    NodePool,
    NodeSpec,
    Role,
)
from yeto.rl.engine.engine_pool import DOWN, UP, EnginePool
from yeto.rl.engine.object_store import DirectoryObjectStore
from yeto.rl.engine.sampler_engine import Completion, EngineIdentity, EngineUnavailable, SamplingParams
from yeto.rl.engine.trainer_lifecycle import BacklogStats
from yeto.rl.engine.trainer_scheduler import S1Config, S1Scheduler


# ---------------------------------------------------------------------------
# Helpers & deterministic fakes
# ---------------------------------------------------------------------------
class ManualClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.t = float(start)

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> float:
        self.t += float(seconds)
        return self.t


def _b200_node(
    name: str,
    *,
    fabric_group: str | None = "fg-b200-ib0",
    card: str = "B200",
    cards_per_node: int = 8,
    hbm_gib: float = 180.0,
    price_per_card_hour: float | None = 0.0,
) -> Node:
    return Node(
        name=name,
        host=f"ops@{name}.internal",
        device_family="cuda",
        cpu_arch="x86_64",
        card=card,
        cards_per_node=cards_per_node,
        hbm_gib=hbm_gib,
        host_memory_gib=2048.0,
        fabric="ib",
        interface="bond0",
        address=f"198.51.100.{10 + int(name.split('-')[-1])}",
        runtime="docker",
        docker_args=("--gpus", "all", "--device", "/dev/infiniband"),
        fabric_group=fabric_group,
        price_per_card_hour=price_per_card_hour,
    )


def _b200_inventory(
    count: int = 5,
    *,
    lease_store: str | None = "file:///tmp/yeto-leases",
    fabric_group: str | None = "fg-b200-ib0",
    price_per_card_hour: float | None = 0.0,
) -> NodeList:
    nodes = [
        _b200_node(f"b200-{i}", fabric_group=fabric_group, price_per_card_hour=price_per_card_hour)
        for i in range(count)
    ]
    return NodeList(nodes, lease_store=lease_store)


class FakeEngineMember:
    """Fake inference engine inside EnginePool supporting in-flight calls and lossless failover."""

    pool_member = True
    max_model_len = 8192

    def __init__(self, engine_id: str, *, card: str = "B200", engine_name: str = "sglang") -> None:
        self.engine_id = engine_id
        self.identity = EngineIdentity(
            engine=engine_name,
            engine_version="0.5.0",
            card_model=card,
            device_family="nvidia",
            precision="bf16",
            quant_scheme="none",
            topology="tp8",
        )
        self.aborted = 0
        self.calls = 0
        self.hold_gate = threading.Event()
        self.hold_gate.set()
        self.in_call = threading.Event()
        self._aborted_inflight = False
        self.version = 0

    def generate_tokens(self, prompts: Any, sampling: SamplingParams, *, stop_token_ids: Any = ()) -> list[list[Completion]]:
        self.calls += 1
        self._aborted_inflight = False
        self.in_call.set()
        self.hold_gate.wait(timeout=5.0)
        if self._aborted_inflight:
            raise EngineUnavailable(f"{self.engine_id}: aborted during turn_cut drain")
        return [[Completion(
            text=f"ok-from-{self.engine_id}",
            token_ids=(1, 2, 3),
            logprobs=(-0.1, -0.1, -0.1),
            finish_reason="stop",
        )] for _ in prompts]

    def abort_generations(self) -> None:
        self.aborted += 1
        self._aborted_inflight = True
        self.hold_gate.set()


class FakeSshEngineControl:
    """Deterministic SSH engine control fake recording every command & fault."""

    def __init__(self, engine_pool: EnginePool, clock: ManualClock) -> None:
        self.engine_pool = engine_pool
        self.clock = clock
        self.actions: list[tuple[str, str, Any]] = []
        self.unrelated_pids_alive = {99901, 99902}
        self.fail_stop: set[str] = set()
        self.dirty_gpu: dict[str, str] = {}
        self.fail_start: set[str] = set()
        self.stale_checksum: dict[str, str] = {}
        self.checksums: dict[int, str] = {0: "sha-v0", 1: "sha-v1", 2: "sha-v2", 3: "sha-v3"}
        self.running_containers: dict[str, set[str]] = {}

    def mark_initial_running(self, node_name: str, engine_id: str) -> None:
        self.running_containers[node_name] = {
            f"yeto-engine-{engine_id}",
            f"yeto-engine-tunnel-vllm-{engine_id}",
            f"yeto-engine-tunnel-agent-{engine_id}",
        }

    def stop_engine_containers(self, node: Node, engine_id: str, *, timeout_s: float) -> tuple[bool, str]:
        self.clock.advance(1.5)
        self.actions.append(("stop_engine_containers", node.name, f"yeto-engine-{engine_id}"))
        if node.name in self.fail_stop:
            return False, f"deterministic stop of yeto-engine-{engine_id} timed out after {timeout_s}s"
        self.running_containers.pop(node.name, None)
        return True, "stopped"

    def verify_gpu_idle(self, node: Node, *, timeout_s: float, max_mib: float) -> tuple[bool, str]:
        self.clock.advance(0.5)
        self.actions.append(("verify_gpu_idle", node.name, max_mib))
        if node.name in self.dirty_gpu:
            return False, self.dirty_gpu[node.name]
        return True, "GPU idle (0 compute processes)"

    def start_engine_containers(self, node: Node, engine_id: str, *, timeout_s: float) -> tuple[bool, str]:
        self.clock.advance(2.0)
        self.actions.append(("start_engine_containers", node.name, f"yeto-engine-{engine_id}"))
        if node.name in self.fail_start:
            return False, f"container yeto-engine-{engine_id} failed to start"
        self.mark_initial_running(node.name, engine_id)
        return True, f"started yeto-engine-{engine_id}"

    def load_published_policy(
        self,
        node: Node,
        engine_id: str,
        version: int,
        *,
        manifest: dict[str, Any] | None = None,
        timeout_s: float,
    ) -> str | None:
        self.clock.advance(1.0)
        self.actions.append(("load_published_policy", node.name, version))
        if node.name in self.stale_checksum:
            return self.stale_checksum[node.name]
        if manifest and (manifest.get("engine_checksum") or manifest.get("sha256")):
            return str(manifest.get("engine_checksum") or manifest.get("sha256"))
        return self.checksums.get(version, f"sha-v{version}")

    def register_engine_up(
        self,
        node: Node,
        engine_id: str,
        *,
        version: int,
        checksum: str | None = None,
    ) -> None:
        self.clock.advance(0.2)
        self.actions.append(("register_engine_up", node.name, (engine_id, version, checksum)))
        self.engine_pool.mark_up(engine_id)


class FakeSshTrainerControl:
    """Deterministic SSH trainer control fake."""

    def __init__(self, run_id: str, island: str, clock: ManualClock) -> None:
        self.run_id = run_id
        self.island = island
        self.clock = clock
        self.actions: list[tuple[str, str, Any]] = []
        self.fail_start: set[str] = set()
        self.fail_stop: set[str] = set()
        self.running_containers: dict[str, str] = {}
        self.current_step = 10

    def start_trainer_member(
        self,
        node: Node,
        *,
        incarnation: int,
        rank: int,
        resume_checkpoint: str | None = None,
        timeout_s: float = 300.0,
    ) -> str:
        self.clock.advance(3.0)
        cname = f"yeto-{self.run_id}-{self.island}-inc{incarnation}-r{rank}"
        self.actions.append(("start_trainer_member", node.name, (cname, resume_checkpoint)))
        if node.name in self.fail_start:
            self.running_containers[node.name] = cname
            raise RuntimeError(f"trainer container {cname} failed health probe")
        self.running_containers[node.name] = cname
        return cname

    def wait_safe_cut_point(self, node: Node, *, timeout_s: float = 300.0) -> dict[str, Any]:
        self.clock.advance(1.0)
        self.current_step += 1
        ckpt = f"ckpt-step-{self.current_step}"
        self.actions.append(("wait_safe_cut_point", node.name, ckpt))
        return {"step": self.current_step, "checkpoint": ckpt}

    def stop_trainer_member(
        self,
        node: Node,
        *,
        container: str,
        timeout_s: float = 60.0,
    ) -> tuple[bool, str]:
        self.clock.advance(1.0)
        self.actions.append(("stop_trainer_member", node.name, container))
        if node.name in self.fail_stop:
            return False, f"trainer container {container} stop timed out"
        self.running_containers.pop(node.name, None)
        return True, "stopped"


def _make_5node_elastic_cluster(
    tmp_path: Path,
    *,
    drain_mode: str = DRAIN_MODE_TURN_CUT,
    min_dwell_s: float = 30.0,
    scale_up_backlog: int = 4,
    scale_down_backlog: int = 1,
    min_rollout_nodes: int = 1,
    clock: ManualClock | None = None,
) -> tuple[SshConvertibleBackend, EnginePool, dict[str, FakeEngineMember], FakeSshEngineControl, FakeSshTrainerControl, NodeLeases, NodeRecords, DirectoryObjectStore]:
    clock = clock or ManualClock(1000.0)
    lease_dir = tmp_path / "lease-store"
    run_dir = tmp_path / "run-store"
    lease_obj = DirectoryObjectStore(lease_dir)
    run_obj = DirectoryObjectStore(run_dir)
    inv = _b200_inventory(5, lease_store=f"file://{lease_dir}")

    leases = NodeLeases(
        f"file://{lease_dir}",
        run_id="run-b200/elastic",
        identity="id01",
        objects=lease_obj,
        clock=clock,
        monotonic=clock,
    )
    records = NodeRecords(run_obj, run_id="run-b200", shared=lease_obj, wall=clock)

    # 1T4R initial topology: b200-0 is fixed TRAINER, b200-1..4 are CONVERTIBLE starting in ROLLOUT
    specs = [
        NodeSpec("b200-0", NodeClass.TRAINER),
        *(NodeSpec(f"b200-{i}", NodeClass.CONVERTIBLE, capacity=1.0) for i in range(1, 5)),
    ]
    engines: dict[str, FakeEngineMember] = {}
    pool_members = []
    for i in range(1, 5):
        eid = f"eng-b200-{i}"
        eng = FakeEngineMember(eid)
        engines[eid] = eng
        pool_members.append((eid, eng))

    engine_pool = EnginePool(pool_members, clock=clock, sleep=lambda _s: None)
    engine_ctrl = FakeSshEngineControl(engine_pool, clock)
    for i in range(1, 5):
        node = inv[i]
        eid = f"eng-{node.name}"
        assert leases.acquire(
            node, metadata={"purpose": LEASE_ROLE_ENGINE, "preemptible": True, "engine_id": eid, "run_id": "run-b200"}
        ).ok
        engine_ctrl.mark_initial_running(node.name, eid)
    assert leases.acquire(
        inv[0], metadata={"purpose": LEASE_ROLE_TRAINER, "preemptible": False, "run_id": "run-b200"}
    ).ok

    trainer_ctrl = FakeSshTrainerControl("run-b200", "island0", clock)
    # Seed LATEST.json manifest in run store for checksum verification.
    run_obj.write(
        "policy-releases/LATEST.json",
        json.dumps({"version": 1, "engine_checksum": "sha-v1", "sha256": "sha-v1"}).encode(),
    )

    cfg = SshElasticConfig(
        min_trainers=1,
        max_trainers=2,
        min_rollout_nodes=min_rollout_nodes,
        drain_mode=drain_mode,
        drain_timeout_s=5.0,
        scale_up_backlog=scale_up_backlog,
        scale_down_backlog=scale_down_backlog,
        min_dwell_s=min_dwell_s,
    )
    backend = SshConvertibleBackend(
        run_id="run-b200",
        island="island0",
        nodes=inv,
        node_specs=specs,
        leases=leases,
        engine_pool=engine_pool,
        engine_control=engine_ctrl,
        trainer_control=trainer_ctrl,
        records=records,
        registry_store=run_obj,
        release_store=run_obj,
        config=cfg,
        clock=clock,
        wall=clock,
    )
    return backend, engine_pool, engines, engine_ctrl, trainer_ctrl, leases, records, run_obj


# ---------------------------------------------------------------------------
# Task 2.1: ConvertibleBackend protocol & admission checks
# ---------------------------------------------------------------------------
def test_convertible_backend_protocol_preserves_modal_and_accepts_ssh_with_lease_store(tmp_path):
    modal = ModalConvertibleBackend()
    ssh = SshConvertibleBackend()
    assert isinstance(modal, ConvertibleBackend)
    assert isinstance(ssh, ConvertibleBackend)
    assert modal.cloud == "modal" and ssh.cloud == "ssh"

    # Modal check still works unchanged and rejects non-modal/non-ssh clouds.
    bad_cloud_args = types.SimpleNamespace(
        gpu="aws:1xh100,aws:1xh100",
        rl_node_class=["island0=convertible", "island1=convertible"],
        rl_trainer_island=None,
        rl_checkpoint_store="s3://b/run",
        spot=False,
    )
    with pytest.raises(SystemExit, match="Modal or SSH bare-metal islands"):
        convertible_pool.check(bad_cloud_args)

    # SSH inventory WITH shared lease_store passes check and produces SSH profiles/needs.
    inv = _b200_inventory(3, lease_store=f"file://{tmp_path / 'leases'}")
    ssh_args = types.SimpleNamespace(
        gpu="ssh:1x8xb200,ssh:1x8xb200,ssh:1x8xb200",
        rl_node_class=["island0=convertible", "island1=convertible", "island2=convertible"],
        rl_trainer_island=None,
        rl_checkpoint_store="s3://bucket/runs/ssh-elastic",
        rl_node_inventory_nodes=inv,
        spot=False,
        actor_num_gpus_per_node=8,
    )
    convertible_pool.check(ssh_args)
    assert isinstance(convertible_pool.backend_for(ssh_args), SshConvertibleBackend)
    specs = [NodeSpec(f"island{i}", NodeClass.CONVERTIBLE) for i in range(3)]
    profiles = convertible_pool.node_profiles(ssh_args, specs)
    assert len(profiles) == 3
    assert all(p.gpu == "B200" and p.gpus == 8 and p.domain == "ssh/fg-b200-ib0" for p in profiles)
    needs = convertible_pool.trainer_needs(ssh_args, "bf16")
    assert needs.gpus == 8 and "ssh/fg-b200-ib0" in needs.domains


def test_ssh_convertible_pool_without_lease_store_fails_closed():
    inv_no_lease = _b200_inventory(3, lease_store=None)
    assert lease_store_of(inv_no_lease) is None

    args = types.SimpleNamespace(
        gpu="ssh:1x8xb200,ssh:1x8xb200,ssh:1x8xb200",
        rl_node_class=["island0=convertible", "island1=convertible", "island2=convertible"],
        rl_trainer_island=None,
        rl_checkpoint_store="s3://bucket/runs/ssh-elastic",
        rl_node_inventory_nodes=inv_no_lease,
        spot=False,
    )
    with pytest.raises(SystemExit, match="shared lease_store"):
        convertible_pool.check(args)

    problems = validate_ssh_elastic_nodes(inv_no_lease, min_trainers=1, max_trainers=2, min_rollout_nodes=1)
    assert any("lease_store" in p for p in problems)


def test_ssh_elastic_admission_rejects_bad_fabric_group_hardware_and_rollout_floor(tmp_path):
    store = f"file://{tmp_path / 'leases'}"

    # Split fabric groups cannot satisfy max_trainers=2 in a single RDMA clique.
    split_nodes = NodeList(
        [
            _b200_node("b200-0", fabric_group="fg-a"),
            _b200_node("b200-1", fabric_group="fg-b"),
            _b200_node("b200-2", fabric_group="unavailable"),
        ],
        lease_store=store,
    )
    probs = validate_ssh_elastic_nodes(split_nodes, min_trainers=1, max_trainers=2, min_rollout_nodes=1)
    assert any("fabric_group" in p for p in probs)

    # Hardware mismatch among convertible nodes fails closed.
    hetero_nodes = NodeList(
        [_b200_node("b200-0", card="B200"), _b200_node("b200-1", card="H100"), _b200_node("b200-2", card="B200")],
        lease_store=store,
    )
    probs_hw = validate_ssh_elastic_nodes(hetero_nodes, min_trainers=1, max_trainers=2, min_rollout_nodes=1)
    assert any("hardware-incompatible" in p for p in probs_hw)

    # min_rollout_nodes=0 and max_trainers leaving 0 rollout nodes both fail closed.
    ok_nodes = _b200_inventory(2, lease_store=store)
    assert any("min_rollout_nodes" in p for p in validate_ssh_elastic_nodes(ok_nodes, min_rollout_nodes=0))
    assert any("leaves 0 rollout node" in p for p in validate_ssh_elastic_nodes(ok_nodes, max_trainers=2, min_rollout_nodes=1))


# ---------------------------------------------------------------------------
# Task 2.2: Lossless bidirectional 1T4R -> 2T3R -> 1T4R & fault quarantine
# ---------------------------------------------------------------------------
def test_ssh_b200_1t4r_to_2t3r_and_back_to_1t4r_lossless(tmp_path):
    clock = ManualClock(2000.0)
    backend, engine_pool, engines, engine_ctrl, trainer_ctrl, leases, _records, run_obj = _make_5node_elastic_cluster(
        tmp_path, drain_mode=DRAIN_MODE_TURN_CUT, min_dwell_s=30.0, scale_up_backlog=4, scale_down_backlog=1, clock=clock
    )
    assert backend.topology_summary()["ratio"] == "1T4R"

    # Launch an in-flight call bound to eng-b200-1 while scaling up 1T4R -> 2T3R:
    # turn_cut drains eng-b200-1 and fails the interrupted call over to a healthy UP peer (0 lost trials).
    engines["eng-b200-1"].hold_gate.clear()
    call_result: dict[str, Any] = {}

    def _run_inflight() -> None:
        routed = engine_pool.generate_tokens_routed(
            [[10, 20, 30]], SamplingParams(n=1, max_tokens=16), affinity="traj-42"
        )
        call_result["routed"] = routed

    # Trigger scale-up directly via hysteresis step on high backlog (batches=6 >= 4).
    t = threading.Thread(target=_run_inflight, daemon=True)
    t.start()
    assert engines["eng-b200-1"].in_call.wait(timeout=2.0)

    def _tick_clock_during_drain():
        for _ in range(40):
            if not t.is_alive():
                break
            clock.advance(1.0)
            threading.Event().wait(0.01)

    ticker = threading.Thread(target=_tick_clock_during_drain, daemon=True)
    ticker.start()

    results_up = backend.step(BacklogStats(batches=6, samples=48))
    t.join(timeout=5.0)
    ticker.join(timeout=2.0)

    assert len(results_up) == 1
    r_up = results_up[0]
    assert r_up.ok and r_up.direction == DIRECTION_ROLLOUT_TO_TRAINER
    assert r_up.node == "b200-1"
    assert r_up.lease_role_before == LEASE_ROLE_ENGINE and r_up.lease_role_after == LEASE_ROLE_TRAINER
    assert r_up.idle_window_s > 0.0 and r_up.seconds > 0.0
    assert r_up.drain_report is not None and r_up.drain_report.mode == DRAIN_MODE_TURN_CUT
    assert "GPU idle" in r_up.gpu_idle_detail
    # Zero dropped trials: in-flight call failed over cleanly to one of the 3 remaining healthy UP peers!
    assert "routed" in call_result
    routed = call_result["routed"]
    assert routed.route.engine_id in {"eng-b200-2", "eng-b200-3", "eng-b200-4"}
    assert routed.completions[0][0].text.startswith("ok-from-eng-b200-")

    # Lease atomically transitioned to trainer (non-preemptible); topology is now 2T3R.
    meta_trainer = leases.lease_meta("b200-1")
    assert meta_trainer is not None and meta_trainer.purpose == LEASE_ROLE_TRAINER and meta_trainer.preemptible is False
    assert backend.topology_summary()["ratio"] == "2T3R"
    assert engine_pool.engine_states()["eng-b200-1"]["state"] == DOWN
    assert len(engine_pool.up_ids()) == 3
    # Unrelated host PIDs untouched; deterministic container names only.
    assert engine_ctrl.unrelated_pids_alive == {99901, 99902}
    assert all("pkill" not in str(a) for a in engine_ctrl.actions + trainer_ctrl.actions)

    # Immediately dropping backlog before min_dwell_s=30s holds (anti-oscillation).
    assert backend.step(BacklogStats(batches=0, samples=0), published_version=1) == []
    assert backend.topology_summary()["ratio"] == "2T3R"
    assert any(
        e.get("event") == CONVERSION_DECISION_KIND and e.get("decision", {}).get("note") == "hold:min_dwell_s"
        for e in backend.events
    )

    # Advance past min_dwell_s and publish v1 manifest -> 2T3R -> 1T4R with checksum validation.
    clock.advance(35.0)
    results_down = backend.step(BacklogStats(batches=1, samples=8), published_version=1)
    assert len(results_down) == 1
    r_down = results_down[0]
    assert r_down.ok and r_down.direction == DIRECTION_TRAINER_TO_ROLLOUT
    assert r_down.node == "b200-1"
    assert r_down.policy_version == 1 and r_down.policy_checksum == "sha-v1" and r_down.expected_checksum == "sha-v1"
    assert r_down.lease_role_before == LEASE_ROLE_TRAINER and r_down.lease_role_after == LEASE_ROLE_ENGINE
    assert backend.topology_summary()["ratio"] == "1T4R"

    # Engine is back UP in EnginePool and lease metadata returned to preemptible engine.
    assert engine_pool.engine_states()["eng-b200-1"]["state"] == UP
    assert len(engine_pool.up_ids()) == 4
    meta_engine = leases.lease_meta("b200-1")
    assert meta_engine is not None and meta_engine.purpose == LEASE_ROLE_ENGINE and meta_engine.preemptible is True

    # Structured transition events recorded for both directions with timing, reason, idle_window_s.
    trans_events = [e for e in backend.events if e.get("event") == SSH_ELASTIC_TRANSITION_EVENT]
    assert [e["direction"] for e in trans_events] == [DIRECTION_ROLLOUT_TO_TRAINER, DIRECTION_TRAINER_TO_ROLLOUT]
    assert all(e["ok"] and e["idle_window_s"] > 0 and e["phases"] for e in trans_events)


def test_ssh_graceful_drain_mode_drains_cleanly(tmp_path):
    clock = ManualClock(3000.0)
    backend, engine_pool, _engines, _engine_ctrl, _trainer_ctrl, _leases, _records, _run_obj = (
        _make_5node_elastic_cluster(tmp_path, drain_mode=DRAIN_MODE_GRACEFUL, clock=clock)
    )
    res = backend.convert_rollout_to_trainer("b200-2", reason="throughput_rebalance")
    assert res.ok
    assert res.drain_report is not None
    assert res.drain_report.mode == DRAIN_MODE_GRACEFUL and res.drain_report.drained_clean is True
    assert backend.topology_summary()["ratio"] == "2T3R"


def test_gpu_not_idle_blocks_handoff_quarantines_node_and_releases_lease(tmp_path):
    clock = ManualClock(4000.0)
    backend, engine_pool, _engines, engine_ctrl, trainer_ctrl, leases, records, _run_obj = (
        _make_5node_elastic_cluster(tmp_path, clock=clock)
    )
    engine_ctrl.dirty_gpu["b200-1"] = "residual GPU memory in use (>512 MiB): gpu0=24576MiB"

    res = backend.convert_rollout_to_trainer("b200-1", reason="backlog_scale_up")
    assert not res.ok
    assert res.failed_stage == "verify_gpu_idle"
    assert res.quarantined is True
    assert "24576MiB" in (res.error or "")
    # Trainer was NEVER started on the dirty GPU.
    assert trainer_ctrl.actions == []
    # Node is quarantined in BOTH run store and shared lease_store, and lease is released (zero leak).
    assert records.quarantined("b200-1") is not None
    assert records.shared_quarantined("b200-1") is not None
    assert "b200-1" not in leases.held()
    assert leases.holder("b200-1") is None
    # Healthy peers remain UP and unaffected (1T3R).
    assert backend.topology_summary()["ratio"] == "1T3R"
    assert backend.topology_summary()["quarantined_nodes"] == ["b200-1"]
    assert any(e.get("event") == SSH_ELASTIC_QUARANTINED_EVENT and e["node"] == "b200-1" for e in backend.events)


def test_policy_checksum_mismatch_on_return_refuses_admission_and_quarantines(tmp_path):
    clock = ManualClock(5000.0)
    backend, engine_pool, _engines, engine_ctrl, _trainer_ctrl, leases, records, _run_obj = (
        _make_5node_elastic_cluster(tmp_path, min_dwell_s=0.0, clock=clock)
    )
    up_res = backend.convert_rollout_to_trainer("b200-1")
    assert up_res.ok and backend.topology_summary()["ratio"] == "2T3R"

    # Simulate stale weights loaded on return to rollout.
    engine_ctrl.stale_checksum["b200-1"] = "sha-stale-v0"
    down_res = backend.convert_trainer_to_rollout("b200-1", published_version=1, expected_checksum="sha-v1")
    assert not down_res.ok
    assert down_res.failed_stage == "verify_policy_checksum"
    assert down_res.quarantined is True
    assert "sha-stale-v0" in (down_res.error or "")
    # Engine NEVER admitted UP in EnginePool; deterministic engine cleanup ran; lease released.
    assert engine_pool.engine_states()["eng-b200-1"]["state"] == DOWN
    assert "b200-1" not in engine_ctrl.running_containers
    assert "b200-1" not in leases.held()
    assert records.quarantined("b200-1") is not None
    # Remaining 3 healthy rollout nodes + 1 fixed trainer stay healthy.
    assert backend.topology_summary()["ratio"] == "1T3R"


def test_stop_container_timeout_quarantines_with_owed_stop_without_leaking_lease(tmp_path):
    clock = ManualClock(6000.0)
    backend, _engine_pool, _engines, engine_ctrl, _trainer_ctrl, leases, records, _run_obj = (
        _make_5node_elastic_cluster(tmp_path, clock=clock)
    )
    engine_ctrl.fail_stop.add("b200-3")

    res = backend.convert_rollout_to_trainer("b200-3")
    assert not res.ok and res.failed_stage == "stop_engine_containers" and res.quarantined is True
    qdoc = records.quarantined("b200-3")
    assert qdoc is not None and len(qdoc.get("owed") or ()) >= 1
    assert "b200-3" not in leases.held()
    assert backend.topology_summary()["ratio"] == "1T3R"


def test_default_ssh_engine_control_uses_deterministic_stop_and_gpu_idle_parser():
    commands: list[str] = []

    class StubOps:
        def _stop_result(self, node: Node, shard: str, grace_s: int = 30) -> Any:
            from yeto.launch.nc import engine_role

            cmd = engine_role.stop_engine_command(shard, container_cmd="docker", logs_dir="/work/logs", grace_s=grace_s)
            commands.append(cmd)
            return subprocess.CompletedProcess(args=["ssh"], returncode=0, stdout="stopped\n", stderr="")

        def ssh(self, node: Node, script: str, timeout: float = 60.0) -> Any:
            commands.append(script)
            stdout = f"{GPU_IDLE_MARK} rc=0\n{GPU_IDLE_MARK} mem_rc=0\n{GPU_IDLE_MARK} mem=0, 12\n{GPU_IDLE_MARK} done\n"
            return subprocess.CompletedProcess(args=["ssh"], returncode=0, stdout=stdout, stderr="")

    node = _b200_node("b200-1")
    ctrl = DefaultSshEngineControl(StubOps())
    ok, detail = ctrl.stop_engine_containers(node, "eng-b200-1", timeout_s=30.0)
    assert ok and detail == "stopped"
    assert "yeto-engine-eng-b200-1" in commands[0]
    assert "pkill" not in commands[0]

    gpu_ok, gpu_detail = ctrl.verify_gpu_idle(node, timeout_s=30.0, max_mib=512.0)
    assert gpu_ok and "GPU idle" in gpu_detail


# ---------------------------------------------------------------------------
# Task 2.3: Hysteresis watermarks, min_dwell_s cooldown & last-rollout-node refusal
# ---------------------------------------------------------------------------
class _StubPort:
    def stop_requests(self):
        return []

    def release_rollout(self):
        pass

    def onload_trainer(self):
        pass

    def offload_trainer(self):
        pass

    def resume_rollout(self, version: int) -> str:
        return f"sha-{version}"

    def accept_requests(self):
        pass


def test_hysteresis_deadband_min_dwell_cooldown_and_last_rollout_node_refusal():
    clock = ManualClock(100.0)
    records: list[dict[str, Any]] = []
    specs = [
        NodeSpec("t0", NodeClass.TRAINER),
        NodeSpec("c0", NodeClass.CONVERTIBLE, capacity=1.0),
        NodeSpec("c1", NodeClass.CONVERTIBLE, capacity=1.0),
    ]
    convs = [ConvertibleNode(s, _StubPort(), clock=clock) for s in specs if s.node_class is NodeClass.CONVERTIBLE]
    pool = NodePool(specs, convs)

    # Validation checks: invalid watermarks & rollout floor < 1 rejected.
    with pytest.raises(ValueError, match="strictly less than"):
        HysteresisConfig(scale_up_backlog=3, scale_down_backlog=3)
    with pytest.raises(ValueError, match="min_rollout_nodes"):
        HysteresisConfig(scale_up_backlog=4, scale_down_backlog=1, min_rollout_nodes=0)

    hyst = HysteresisConfig(
        scale_up_backlog=6,
        scale_down_backlog=2,
        min_dwell_s=45.0,
        min_rollout_nodes=1,
        min_trainers=1,
        max_trainers=3,
    )
    sched = ConversionScheduler(
        inner=S1Scheduler(S1Config(a_hard=1, start_seconds=10.0), clock=clock),
        pool=pool,
        record=lambda kind, tx_id=None, **f: records.append({"kind": kind, **f}),
        hysteresis=hyst,
        clock=clock,
    )

    class _Buf:
        def append(self, _e):
            pass

    # Deadband (3, 4, 5): no oscillation.
    for b in (3, 4, 5, 4, 3):
        dec = sched.decide(BacklogStats(batches=b, samples=b * 4))
        assert dec.to_trainer == () and dec.to_rollout == ()

    # Spike to 6 -> converts c0 (1T2R -> 2T1R).
    dec = sched.decide(BacklogStats(batches=6, samples=24))
    assert dec.to_trainer == ("c0",)
    sched.apply(dec, _Buf())
    assert pool.doing_rollout() == ["c1"]

    # Attempting to convert the LAST remaining rollout node (c1) is unconditionally refused
    # even when backlog is huge and cooldown elapsed!
    clock.advance(60.0)
    refused = sched.decide(BacklogStats(batches=50, samples=200))
    assert refused.to_trainer == () and refused.note == "hold:last_rollout_node"
    assert records[-1]["decision"]["note"] == "hold:last_rollout_node"
    assert records[-1]["inputs"]["rollout_nodes"] == 1

    # Drop to 1 -> converts c0 back (2T1R -> 1T2R).
    back = sched.decide(BacklogStats(batches=1, samples=4))
    assert back.to_rollout == ("c0",)
    sched.apply(back, _Buf(), version=2, expected_checksum="sha-2")

    # Immediately spike back to 10 within min_dwell_s=45s -> damped!
    clock.advance(10.0)
    held = sched.decide(BacklogStats(batches=10, samples=40))
    assert held.to_trainer == () and held.note == "hold:min_dwell_s"
    assert sched.dwell_remaining_s() == pytest.approx(35.0)

    # Metrics report conversion count and idle seconds.
    m = sched.metrics()
    assert m["conversion_count"] == 2 and m["rollout_nodes"] == 2 and m["trainer_nodes"] == 1


def test_backend_last_rollout_node_refusal_records_event_and_leaves_node_untouched(tmp_path):
    clock = ManualClock(7000.0)
    # 2-node cluster (1 fixed trainer + 1 convertible rollout node): converting the last rollout node MUST fail.
    lease_dir = tmp_path / "lease-store"
    lease_obj = DirectoryObjectStore(lease_dir)
    inv = _b200_inventory(2, lease_store=f"file://{lease_dir}")
    leases = NodeLeases(f"file://{lease_dir}", run_id="r/e", identity="id1", objects=lease_obj, clock=clock, monotonic=clock)
    specs = [NodeSpec("b200-0", NodeClass.TRAINER), NodeSpec("b200-1", NodeClass.CONVERTIBLE)]
    pool = EnginePool([("eng-b200-1", FakeEngineMember("eng-b200-1"))], clock=clock, sleep=lambda _s: None)
    engine_ctrl = FakeSshEngineControl(pool, clock)
    backend = SshConvertibleBackend(
        run_id="r",
        nodes=inv,
        node_specs=specs,
        leases=leases,
        engine_pool=pool,
        engine_control=engine_ctrl,
        config=SshElasticConfig(min_trainers=1, max_trainers=1, min_rollout_nodes=1),
        clock=clock,
        wall=clock,
    )
    with pytest.raises(LastRolloutNodeError, match="no node doing rollout"):
        backend.convert_rollout_to_trainer("b200-1")
    assert engine_ctrl.actions == []
    assert any(e.get("event") == SSH_ELASTIC_REFUSED_EVENT and e["reason"] == "last_rollout_node" for e in backend.events)


# ---------------------------------------------------------------------------
# Fleet config, preflight & budget (shape-free + SSH elastic + zero diff)
# ---------------------------------------------------------------------------
def _make_fleet_fixture(tmp_path: Path, *, with_lease_store: bool = True) -> tuple[dict[str, Any], Path]:
    spec = {
        "sampler_id": "x",
        "store": "/work/stage/b/runs/__RUN_PREFIX__",
        "engine": {"adapter": "sglang-server", "server": {"in_place_reload": True}},
        "event_tape": "/work/sampler/events-__RUN_PREFIX__.jsonl",
        "sampling": {"n": 8},
        "prompts": {"path": "p.jsonl", "input_key": "q", "groups_per_round": 1,
                    "dispense": {"backend": "store", "namespace": "task-dispense"}},
    }
    (tmp_path / "sglang.json").write_text(json.dumps(spec))
    (tmp_path / "store.env").write_text("R2_BUCKET=b\n")
    (tmp_path / "store.env").chmod(0o600)

    inv_path = tmp_path / "inventory.yaml"
    lease_line = f"lease_store: file://{tmp_path / 'leases'}\n" if with_lease_store else ""
    nodes_yaml = []
    for i in range(5):
        nodes_yaml.append(
            f"  - name: b200-{i}\n"
            f"    host: ops@198.51.100.{20 + i}\n"
            f"    address: 198.51.100.{20 + i}\n"
            f"    device_family: cuda\n"
            f"    cpu_arch: x86_64\n"
            f"    card: B200\n"
            f"    cards_per_node: 8\n"
            f"    hbm_gib: 180\n"
            f"    host_memory_gib: 2048\n"
            f"    fabric: ib\n"
            f"    fabric_group: fg-b200-ib0\n"
            f"    runtime: docker\n"
            f"    docker_args: [--gpus, all]\n"
            f"    price_per_card_hour: 1.0\n"
        )
    inv_path.write_text(lease_line + "nodes:\n" + "".join(nodes_yaml))

    store = "s3://b/runs/r"
    algo_spec = Path(__file__).resolve().parents[2] / "examples" / "k31" / "algorithm-spec.async-age12-tis.json"
    trainer_argv = [
        "--training-mode", "rl", "--model", "Qwen/Qwen3-4B", "--data", "openai/gsm8k",
        "--tuning", "full", "--rl-sync-preset", "decoupled", "--local-rl-rounds-per-sync", "4",
        "--fragments", "4", "--n-samples-per-prompt", "8",
        "--rl-algorithm-spec", str(algo_spec), "--rl-checkpoint-store", store,
    ]
    pool_entry = {
        "name": "sglang",
        "provider": {"kind": "modal", "image": "i", "secret": "s", "bucket": "b", "gpu": "L40S"},
        "spec": str(tmp_path / "sglang.json"),
        "run_prefix": "r",
        "r2_env_file": str(tmp_path / "store.env"),
        "shard_base": "sg",
        "shard_limit": 2,
        "target": 1,
        "slots": [1, 2],
        "run": "r",
        "usd_per_h": 2.0,
    }
    cfg = {
        "run": "r",
        "store": store,
        "budget": {"usd": 500, "wall_h": 4, "nc_usd_per_h": 0},
        "fleet": {"trainer_argv": trainer_argv},
        "islands": [
            {"name": "own", "trainer": {"gpu": "ssh:1x8xb200", "usd_per_h": 0.0}, "samplers": [dict(pool_entry)]},
            {"name": "cloud", "trainer": {"gpu": "modal:1x8xh200", "usd_per_h": 32.0}, "samplers": [dict(pool_entry)]},
        ],
    }
    return cfg, inv_path


def test_fleet_preflight_shape_free_and_ssh_elastic_pass_and_zero_diff_when_omitted(tmp_path, monkeypatch):
    monkeypatch.setattr(up, "STATE_ROOT", tmp_path / "rl-up")
    base_cfg, inv_path = _make_fleet_fixture(tmp_path, with_lease_store=True)

    # 1. Default omitted: zero shape-free or ssh_elastic keys in plan JSON / lines / budget.
    base_path = tmp_path / "base.json"
    base_path.write_text(json.dumps(base_cfg))
    compiled_base = up.load_config(str(base_path))
    plan_base = fleet.plan_of(compiled_base)
    assert plan_base is not None
    assert "layout_mode" not in plan_base.to_json()
    assert "ssh_elastic" not in plan_base.to_json()
    assert not any("shape-free" in line or "ssh_elastic" in line for line in plan_base.lines())
    assert "--rl-sync-layout" not in compiled_base["trainer"]["argv"]
    assert "--rl-ssh-elastic-config" not in compiled_base["trainer"]["argv"]
    run_base = up.Run(compiled_base)
    assert run_base.fleet_preflight() is None
    assert not any("ssh_elastic" in line for line in run_base.fleet_budget_lines())

    # 2. Valid shape-free heterogeneous islands + SSH elastic pool with lease_store.
    cfg = json.loads(json.dumps(base_cfg))
    cfg["fleet"]["layout_mode"] = "shape-free"
    cfg["fleet"]["shape_free_granularity"] = {
        "tp_units": 4,
        "expert_classes": 8,
        "dense_groups": 4,
        "split_layers": True,
    }
    cfg["fleet"]["num_experts"] = 16
    cfg["islands"][0]["trainer"]["parallel"] = {"tp": 2, "pp": 2, "ep": 4, "world_size": 32}
    cfg["islands"][1]["trainer"]["parallel"] = {"tp": 4, "pp": 1, "ep": 2, "world_size": 32}
    cfg["islands"][0]["ssh_elastic"] = {
        "inventory": str(inv_path),
        "min_trainers": 1,
        "max_trainers": 2,
        "min_rollout_nodes": 1,
        "scale_up_backlog": 4,
        "scale_down_backlog": 1,
        "min_dwell_s": 60.0,
        "drain_mode": "turn_cut",
    }
    sf_path = tmp_path / "sf_elastic.json"
    sf_path.write_text(json.dumps(cfg))
    compiled = up.load_config(str(sf_path))
    plan = fleet.plan_of(compiled)
    assert plan is not None and plan.layout_mode == "shape-free"
    argv = compiled["trainer"]["argv"]
    assert "--rl-sync-layout" in argv and argv[argv.index("--rl-sync-layout") + 1] == "shape-free"
    assert "--rl-sync-shape-free-tp-units" in argv and argv[argv.index("--rl-sync-shape-free-tp-units") + 1] == "4"
    assert "--rl-sync-shape-free-expert-classes" in argv and argv[argv.index("--rl-sync-shape-free-expert-classes") + 1] == "8"
    assert "--rl-sync-shape-free-dense-groups" in argv and argv[argv.index("--rl-sync-shape-free-dense-groups") + 1] == "4"
    assert "--rl-sync-shape-free-split-layers" in argv
    assert "--rl-ssh-elastic-config" in argv
    forwarded_elastic = json.loads(argv[argv.index("--rl-ssh-elastic-config") + 1])
    assert forwarded_elastic["scale_up_backlog"] == 4 and forwarded_elastic["scale_down_backlog"] == 1
    lines = plan.lines()
    assert any("layout_mode=shape-free" in ln and "tp_units=4" in ln for ln in lines)
    assert any("island 0 (own) shape:" in ln for ln in lines)
    assert any("island 0 (own) ssh_elastic:" in ln for ln in lines)
    # Round-trip plan JSON preserves shape-free & ssh_elastic cleanly.
    rt = fleet.FleetPlan.from_json(plan.to_json())
    assert rt.layout_mode == "shape-free" and rt.islands[0].ssh_elastic is not None

    run = up.Run(compiled)
    assert run.fleet_preflight() is None
    budget_out = run.fleet_budget_lines()
    # 5 nodes x 8 cards x $1/card-hr = $40.00/h ssh_elastic included in fleet budget!
    assert any("ssh_elastic $40.00/h" in ln for ln in budget_out)


def test_fleet_preflight_rejects_incompatible_shape_free_and_missing_lease_store(tmp_path, monkeypatch):
    monkeypatch.setattr(up, "STATE_ROOT", tmp_path / "rl-up")
    base_cfg, inv_no_lease = _make_fleet_fixture(tmp_path, with_lease_store=False)

    # PP=2 with split_layers=false -> fail closed naming island 1 (cloud)
    bad_sf = json.loads(json.dumps(base_cfg))
    bad_sf["fleet"]["layout_mode"] = "shape-free"
    bad_sf["fleet"]["shape_free_granularity"] = {
        "tp_units": 4,
        "expert_classes": 8,
        "dense_groups": 4,
        "split_layers": False,
    }
    bad_sf["islands"][0]["trainer"]["parallel"] = {"tp": 2, "pp": 1, "ep": 2}
    bad_sf["islands"][1]["trainer"]["parallel"] = {"tp": 4, "pp": 2, "ep": 2}
    bad_sf_path = tmp_path / "bad_sf.json"
    bad_sf_path.write_text(json.dumps(bad_sf))
    prob_sf = up.Run(up.load_config(str(bad_sf_path))).fleet_preflight()
    assert prob_sf is not None and "cloud" in prob_sf and "split_layers" in prob_sf

    # SSH elastic pool without lease_store -> fail closed naming lease_store
    bad_el = json.loads(json.dumps(base_cfg))
    bad_el["islands"][0]["ssh_elastic"] = {
        "inventory": str(inv_no_lease),
        "min_trainers": 1,
        "max_trainers": 2,
        "min_rollout_nodes": 1,
    }
    bad_el_path = tmp_path / "bad_el.json"
    bad_el_path.write_text(json.dumps(bad_el))
    prob_el = up.Run(up.load_config(str(bad_el_path))).fleet_preflight()
    assert prob_el is not None and "lease_store" in prob_el

    # Unknown typo key in ssh_elastic fails closed rather than silently ignored.
    bad_typo = json.loads(json.dumps(base_cfg))
    bad_typo["islands"][0]["ssh_elastic"] = {
        "inventory": str(inv_no_lease),
        "min_rollout_node": 2,
    }
    bad_typo_path = tmp_path / "bad_typo.json"
    bad_typo_path.write_text(json.dumps(bad_typo))
    prob_typo = up.Run(up.load_config(str(bad_typo_path))).fleet_preflight()
    assert prob_typo is not None and "unknown ssh_elastic key" in prob_typo

    # Explicit min_rollout_nodes=0 via --rl-ssh-elastic-config fails closed (never coerced to 1).
    inv_ok = _b200_inventory(3, lease_store=f"file://{tmp_path / 'leases-ok'}")
    bad_floor_args = types.SimpleNamespace(
        gpu="ssh:1x8xb200,ssh:1x8xb200,ssh:1x8xb200",
        rl_node_class=["island0=convertible", "island1=convertible", "island2=convertible"],
        rl_trainer_island=None,
        rl_checkpoint_store="s3://bucket/runs/ssh-elastic",
        rl_node_inventory_nodes=inv_ok,
        rl_ssh_elastic_config=json.dumps({"min_rollout_nodes": 0}),
        spot=False,
    )
    with pytest.raises(SystemExit, match="min_rollout_nodes"):
        convertible_pool.check(bad_floor_args)

    # Non-object-store checkpoint stores (file:// and local /path) fail closed in SshConvertibleBackend.check.
    for bad_store in (f"file://{tmp_path / 'ckpt'}", str(tmp_path / "ckpt")):
        bad_store_args = types.SimpleNamespace(
            gpu="ssh:1x8xb200,ssh:1x8xb200,ssh:1x8xb200",
            rl_node_class=["island0=convertible", "island1=convertible", "island2=convertible"],
            rl_trainer_island=None,
            rl_checkpoint_store=bad_store,
            rl_node_inventory_nodes=inv_ok,
            spot=False,
        )
        with pytest.raises(SystemExit, match="s3:// or oss://"):
            convertible_pool.check(bad_store_args)


def test_compile_fleet_fails_loudly_on_shape_free_and_ssh_elastic_argv_conflicts(tmp_path):
    base_cfg, inv_path = _make_fleet_fixture(tmp_path, with_lease_store=True)

    # 1. fleet.layout_mode="shape-bound" vs --rl-sync-layout shape-free in trainer_argv
    c1 = json.loads(json.dumps(base_cfg))
    c1["fleet"]["layout_mode"] = "shape-bound"
    c1["fleet"]["trainer_argv"] = [*c1["fleet"]["trainer_argv"], "--rl-sync-layout", "shape-free"]
    with pytest.raises(ValueError, match="conflicts with.*--rl-sync-layout"):
        fleet.compile_fleet(c1)

    # 2. fleet.shape_free_granularity.tp_units=4 vs --rl-sync-shape-free-tp-units 8
    c2 = json.loads(json.dumps(base_cfg))
    c2["fleet"]["layout_mode"] = "shape-free"
    c2["fleet"]["shape_free_granularity"] = {"tp_units": 4, "expert_classes": 8, "dense_groups": 4, "split_layers": True}
    c2["fleet"]["trainer_argv"] = [*c2["fleet"]["trainer_argv"], "--rl-sync-shape-free-tp-units", "8"]
    with pytest.raises(ValueError, match="conflicts with.*--rl-sync-shape-free-tp-units"):
        fleet.compile_fleet(c2)

    # 3. fleet.shape_free_granularity.split_layers=False vs --rl-sync-shape-free-split-layers
    c3 = json.loads(json.dumps(base_cfg))
    c3["fleet"]["layout_mode"] = "shape-free"
    c3["fleet"]["shape_free_granularity"] = {"tp_units": 4, "expert_classes": 8, "dense_groups": 4, "split_layers": False}
    c3["fleet"]["trainer_argv"] = [*c3["fleet"]["trainer_argv"], "--rl-sync-shape-free-split-layers"]
    with pytest.raises(ValueError, match="split_layers=false conflicts with.*--rl-sync-shape-free-split-layers"):
        fleet.compile_fleet(c3)

    # 4. Matching explicit values in trainer_argv succeed without duplicating flags.
    c4 = json.loads(json.dumps(base_cfg))
    c4["fleet"]["layout_mode"] = "shape-free"
    c4["fleet"]["shape_free_granularity"] = {"tp_units": 4, "expert_classes": 8, "dense_groups": 4, "split_layers": True}
    c4["fleet"]["trainer_argv"] = [
        *c4["fleet"]["trainer_argv"],
        "--rl-sync-layout", "shape-free",
        "--rl-sync-shape-free-tp-units", "4",
        "--rl-sync-shape-free-split-layers",
    ]
    compiled4, _plan4 = fleet.compile_fleet(c4)
    assert compiled4["trainer"]["argv"].count("--rl-sync-layout") == 1
    assert compiled4["trainer"]["argv"].count("--rl-sync-shape-free-tp-units") == 1
    assert compiled4["trainer"]["argv"].count("--rl-sync-shape-free-split-layers") == 1

    # 5. Conflicting --rl-ssh-elastic-config in trainer_argv fails loudly.
    c5 = json.loads(json.dumps(base_cfg))
    c5["islands"][0]["ssh_elastic"] = {
        "inventory": str(inv_path),
        "scale_up_backlog": 4,
        "scale_down_backlog": 1,
    }
    c5["fleet"]["trainer_argv"] = [
        *c5["fleet"]["trainer_argv"],
        "--rl-ssh-elastic-config", json.dumps({"scale_up_backlog": 9, "scale_down_backlog": 1}),
    ]
    with pytest.raises(ValueError, match="conflicts with.*--rl-ssh-elastic-config"):
        fleet.compile_fleet(c5)

    # 6. Multiple islands declaring differing ssh_elastic fail loudly instead of silently dropping;
    #    multiple islands with identical ssh_elastic payloads forward cleanly.
    c6_diff = json.loads(json.dumps(base_cfg))
    c6_diff["islands"][0]["ssh_elastic"] = {"inventory": str(inv_path), "scale_up_backlog": 4, "scale_down_backlog": 1}
    c6_diff["islands"][1]["ssh_elastic"] = {"inventory": str(inv_path), "scale_up_backlog": 6, "scale_down_backlog": 2}
    with pytest.raises(ValueError, match="differing ssh_elastic"):
        fleet.compile_fleet(c6_diff)

    c6_same = json.loads(json.dumps(base_cfg))
    c6_same["islands"][0]["ssh_elastic"] = {"inventory": str(inv_path), "scale_up_backlog": 4, "scale_down_backlog": 1}
    c6_same["islands"][1]["ssh_elastic"] = {"inventory": str(inv_path), "scale_up_backlog": 4, "scale_down_backlog": 1}
    compiled6, _plan6 = fleet.compile_fleet(c6_same)
    assert "--rl-ssh-elastic-config" in compiled6["trainer"]["argv"]
    assert json.loads(compiled6["trainer"]["argv"][compiled6["trainer"]["argv"].index("--rl-ssh-elastic-config") + 1]) == {
        "scale_down_backlog": 1,
        "scale_up_backlog": 4,
    }


def test_default_ssh_controls_fail_closed_and_min_trainers_default_consistent(tmp_path):
    """Audit guarantees:
    1. Unconfigured DefaultSshEngineControl.start_engine_containers returns (False, ...) (no silent no-op);
    2. Unconfigured DefaultSshEngineControl.load_published_policy returns None (never echoes manifest);
    3. Unconfigured DefaultSshTrainerControl.start_trainer_member raises SshElasticError;
    4. SshElasticConfig.from_mapping (up_fleet preflight) == ssh_elastic_config_from_args (runtime)
       when min_trainers is omitted.
    """
    from yeto.launch.ssh_convertible_pool import (
        DefaultSshTrainerControl,
        ssh_elastic_config_from_args,
    )

    node = _b200_node("b200-0")
    eng = DefaultSshEngineControl()
    ok, detail = eng.start_engine_containers(node, "eng-b200-0", timeout_s=30.0)
    assert ok is False and "no start_member hook" in detail
    assert eng.load_published_policy(
        node, "eng-b200-0", 1, manifest={"version": 1, "engine_checksum": "sha-v1", "sha256": "sha-v1"}, timeout_s=30.0
    ) is None

    trn = DefaultSshTrainerControl(run_id="r", island="convertible")
    with pytest.raises(SshElasticError, match="no start_hook configured"):
        trn.start_trainer_member(node, incarnation=1, rank=0)

    # Consistent omitted min_trainers default between up_fleet preflight and runtime args parsing.
    raw_cfg = {"scale_up_backlog": 4, "scale_down_backlog": 1, "min_rollout_nodes": 1}
    preflight_cfg = SshElasticConfig.from_mapping(raw_cfg)
    runtime_cfg = ssh_elastic_config_from_args(
        types.SimpleNamespace(rl_ssh_elastic_config=json.dumps(raw_cfg)),
        num_nodes=5,
    )
    assert preflight_cfg == runtime_cfg
    assert preflight_cfg.min_trainers == 0


def test_ssh_convertible_islands_exception_wrapping_and_channel_driven_checksum_fail_closed(tmp_path):
    """Verify:
    1. SshConvertibleIslands.launch wraps LastRolloutNodeError / SshElasticError into RemoteTrainerError;
    2. SshConvertibleIslands.release catches SshElasticError/ConversionError cleanly and returns False;
    3. Channel-driven mode (default binding without direct engine/trainer hooks) delivers TO_TRAINER
       via NodeCommandWriter, hands off leases atomically, and validates the node's actually reported
       checksum on return (quarantining and returning False when missing or mismatched — never echoing).
    """
    from yeto.launch.ssh_convertible_pool import SshConvertibleIslands
    from yeto.rl.engine.convertible import NodeProfile, TrainerNeeds
    from yeto.rl.engine.convertible_remote import ConvertibleIslands, node_path
    from yeto.rl.engine.trainer_remote import RemoteTrainerError

    clock = ManualClock(12000.0)
    run_store = DirectoryObjectStore(tmp_path / "run")
    lease_store = DirectoryObjectStore(tmp_path / "leases")
    run_store.write(
        "policy-releases/LATEST.json",
        json.dumps({"version": 1, "engine_checksum": "sha-expected-v1"}).encode(),
    )

    # 1. Direct-control mode: LastRolloutNodeError in launch wraps to RemoteTrainerError;
    #    ConversionError in release returns False cleanly without crashing TrainerLoop.
    inv_2 = _b200_inventory(2, lease_store=f"file://{tmp_path / 'leases'}")
    leases_2 = NodeLeases(f"file://{tmp_path / 'leases'}", run_id="r/trainer", identity="id1", objects=lease_store, clock=clock, monotonic=clock)
    specs_2 = [NodeSpec("b200-0", NodeClass.TRAINER), NodeSpec("b200-1", NodeClass.CONVERTIBLE)]
    pool_2 = EnginePool([("eng-b200-1", FakeEngineMember("eng-b200-1"))], clock=clock, sleep=lambda _s: None)
    eng_ctrl_2 = FakeSshEngineControl(pool_2, clock)
    backend_2 = SshConvertibleBackend(
        run_id="r",
        nodes=inv_2,
        node_specs=specs_2,
        leases=leases_2,
        engine_pool=pool_2,
        engine_control=eng_ctrl_2,
        config=SshElasticConfig(min_trainers=1, max_trainers=1, min_rollout_nodes=1),
        clock=clock,
        wall=clock,
    )
    run_store.write(
        node_path("island1", "status.json"),
        json.dumps({"node": "island1", "role": "rollout", "at": 9e18, "inflight": 0, "capacity": 1.0}).encode(),
    )
    # Give inner ConvertibleIslands 2 profiles so its own plan() selects island1 while backend_2
    # enforces the real last-rollout-node refusal (LastRolloutNodeError).
    run_store.write(
        node_path("island0", "status.json"),
        json.dumps({"node": "island0", "role": "rollout", "at": 9e18, "inflight": 5, "capacity": 1.0}).encode(),
    )
    inner_2 = ConvertibleIslands(
        run_store,
        [
            NodeProfile("island0", spot=False, precision="bf16", gpu="B200", gpus=8, gpu_memory_gb=180.0, domain="ssh/fg-b200-ib0"),
            NodeProfile("island1", spot=False, precision="bf16", gpu="B200", gpus=8, gpu_memory_gb=180.0, domain="ssh/fg-b200-ib0"),
        ],
        TrainerNeeds(precision="bf16", gpus=8, domains=("ssh/fg-b200-ib0",)),
        poll_s=0.0,
        sleep=lambda _s: None,
    )
    wrapped_2 = SshConvertibleIslands(
        inner_2,
        backend_2,
        island_to_node={"island0": "b200-0", "island1": "b200-1"},
        node_to_island={"b200-0": "island0", "b200-1": "island1"},
        direct_control=True,
    )
    with pytest.raises(RemoteTrainerError, match="no node doing rollout"):
        wrapped_2.launch(1, None)

    # Calling release() on a node not currently in Role.TRAINER catches ConversionError -> returns False.
    assert wrapped_2.release(types.SimpleNamespace(node="island1", incarnation=1)) is False

    # 2. Channel-driven mode (direct_control=False): launch hands off lease + writes TO_TRAINER;
    #    release fails closed when node reports NO checksum (never echoes manifest!).
    inv_3 = _b200_inventory(3, lease_store=f"file://{tmp_path / 'leases-ch'}")
    lease_ch_obj = DirectoryObjectStore(tmp_path / "leases-ch")
    run_ch_obj = DirectoryObjectStore(tmp_path / "run-ch")
    run_ch_obj.write(
        "policy-releases/LATEST.json",
        json.dumps({"version": 1, "engine_checksum": "sha-expected-v1"}).encode(),
    )
    for i in range(3):
        run_ch_obj.write(
            node_path(f"island{i}", "status.json"),
            json.dumps({"node": f"island{i}", "role": "rollout", "at": 9e18, "inflight": i, "capacity": 1.0}).encode(),
        )
    leases_ch = NodeLeases(f"file://{tmp_path / 'leases-ch'}", run_id="r/trainer", identity="id2", objects=lease_ch_obj, clock=clock, monotonic=clock)
    records_ch = NodeRecords(run_ch_obj, run_id="r", shared=lease_ch_obj, wall=clock)
    backend_ch = SshConvertibleBackend(
        run_id="r",
        nodes=inv_3,
        node_specs=[NodeSpec(f"b200-{i}", NodeClass.CONVERTIBLE) for i in range(3)],
        leases=leases_ch,
        records=records_ch,
        release_store=run_ch_obj,
        config=SshElasticConfig(min_trainers=0, max_trainers=2, min_rollout_nodes=1),
        clock=clock,
        wall=clock,
    )
    inner_ch = ConvertibleIslands(
        run_ch_obj,
        [
            NodeProfile(f"island{i}", spot=False, precision="bf16", gpu="B200", gpus=8, gpu_memory_gb=180.0, domain="ssh/fg-b200-ib0")
            for i in range(3)
        ],
        TrainerNeeds(precision="bf16", gpus=8, domains=("ssh/fg-b200-ib0",)),
        poll_s=0.0,
        sleep=lambda _s: None,
    )
    wrapped_ch = SshConvertibleIslands(
        inner_ch,
        backend_ch,
        island_to_node={f"island{i}": f"b200-{i}" for i in range(3)},
        node_to_island={f"b200-{i}": f"island{i}" for i in range(3)},
        direct_control=False,
    )
    job_ch = wrapped_ch.launch(1, None)
    assert job_ch.node == "island0"
    assert leases_ch.lease_meta("b200-0").purpose == LEASE_ROLE_TRAINER
    # Node reports to_rollout WITHOUT a policy_checksum -> MUST FAIL CLOSED (quarantine + False)!
    run_ch_obj.write(
        node_path("island0", "events.jsonl"),
        (json.dumps({"event": "node_conversion", "direction": "to_rollout", "incarnation": 1}) + "\n").encode(),
    )
    assert wrapped_ch.release(job_ch) is False
    assert records_ch.quarantined("b200-0") is not None
    assert "b200-0" not in leases_ch.held()

    # Now launch island1 and have it report the matching checksum -> succeeds cleanly!
    job_ch2 = wrapped_ch.launch(2, None)
    assert job_ch2.node == "island1"
    run_ch_obj.write(
        node_path("island1", "events.jsonl"),
        (json.dumps({
            "event": "node_conversion",
            "direction": "to_rollout",
            "incarnation": 2,
            "policy_checksum": "sha-expected-v1",
        }) + "\n").encode(),
    )
    assert wrapped_ch.release(job_ch2) is True
    assert leases_ch.lease_meta("b200-1").purpose == LEASE_ROLE_ENGINE
    wrapped_ch.finish()
    assert leases_ch.held() == []


def test_ssh_convertible_pool_dry_run_plan_and_live_trainer_loop_binding(tmp_path, monkeypatch):
    """End-to-end production wiring check:
    1. ``launcher.dry_run_plan`` on 5x``ssh:1x8xb200`` all-convertible pool succeeds immediately
       without spinning on resident SSH leases;
    2. ``convertible_pool.binding`` + ``trainer_loop.build`` wires real ``NodeLeases``,
       ``NodeRecords``, ``DefaultSshEngineControl``, ``DefaultSshTrainerControl``,
       ``SshConvertibleIslands``, and ``SshConvertibleGate`` (hysteresis);
    3. Driving ``SshConvertibleGate`` + ``SshConvertibleIslands`` executes lossless
       ``rollout -> trainer -> rollout`` with deadband, cooldown, lease handoffs, GPU VRAM
       zeroing, policy checksum verification, and clean lease release on finish.
    """
    from yeto import launcher
    from yeto.cli import parse_args
    from yeto.launch import ssh_resident, trainer_loop
    from yeto.launch.ssh_convertible_pool import (
        DefaultSshTrainerControl,
        SshConvertibleGate,
        SshConvertibleIslands,
    )
    from yeto.rl.engine.convertible_remote import node_path
    from yeto.rl.engine.trainer_lifecycle import Hold, LifecycleState, Start, Stop

    monkeypatch.setenv("YETO_RL_STORE_S3_ACCESS_KEY_ID", "test-ak")
    monkeypatch.setenv("YETO_RL_STORE_S3_SECRET_ACCESS_KEY", "test-sk")

    lease_dir = tmp_path / "leases"
    lease_dir.mkdir()
    inv_path = tmp_path / "inventory.yaml"
    nodes_yaml = [f"lease_store: file://{lease_dir}\nnodes:\n"]
    for i in range(5):
        nodes_yaml.append(
            f"  - name: b200-{i}\n"
            f"    host: ops@198.51.100.{20 + i}\n"
            f"    address: 198.51.100.{20 + i}\n"
            f"    device_family: cuda\n"
            f"    cpu_arch: x86_64\n"
            f"    card: B200\n"
            f"    cards_per_node: 8\n"
            f"    hbm_gib: 180\n"
            f"    host_memory_gib: 2048\n"
            f"    fabric: ib\n"
            f"    fabric_group: fg-b200-ib0\n"
            f"    runtime: docker\n"
            f"    docker_args: [--gpus, all]\n"
        )
    inv_path.write_text("".join(nodes_yaml))

    algo_spec = Path(__file__).resolve().parents[2] / "examples" / "rl_algorithms" / "decoupled-ppo-c2.json"
    elastic_json = json.dumps({
        "scale_up_backlog": 3,
        "scale_down_backlog": 1,
        "min_dwell_s": 60.0,
        "min_rollout_nodes": 1,
        "drain_mode": "turn_cut",
    })
    argv = [
        "--training-mode", "rl",
        "--model", "org/model",
        "--data", "org/data",
        "--total-steps", "3",
        "--rollout-batch-size", "4",
        "--n-samples-per-prompt", "2",
        "--rollout-max-response-len", "128",
        "--local-rl-rounds-per-sync", "1",
        "--reward-function", "pkg.reward:score",
        "--trust-remote-code",
        "--rl-engine", "ports",
        "--gpu", ",".join(["ssh:1x8xb200"] * 5),
        "--controller", "local",
        "--preflight-model", "off",
        "--rl-single-island-no-sync",
        "--tuning", "full",
        "--inner-lr", "1e-6",
        "--on-demand",
        "--rl-node-inventory", str(inv_path),
        "--rl-node-class", "island0=convertible",
        "--rl-node-class", "island1=convertible",
        "--rl-node-class", "island2=convertible",
        "--rl-node-class", "island3=convertible",
        "--rl-node-class", "island4=convertible",
        "--rl-max-policy-age", "2",
        "--rl-algorithm-spec", str(algo_spec),
        "--rl-checkpoint-store", "s3://bucket/runs/ssh-elastic",
        "--rl-cut-every", "1",
        "--rl-sample-wait-s", "300",
        "--rl-ssh-elastic-config", elastic_json,
        "--cluster-prefix", "ssh-conv-pool",
    ]
    args = parse_args(argv)
    args.model_revision = "a" * 40
    args.data_revision = "b" * 40
    args.source_sha256 = "c" * 64
    args.reward_sha256 = "d" * 64
    launcher._prepare_rl_args(args)

    # 1. Non-blocking dry_run_plan: convertible SSH islands are NOT resident trainers.
    assert [ssh_resident.is_resident(args, None, m, 5) for m in range(5)] == [False] * 5
    plan = launcher.dry_run_plan(args)
    assert plan["trainer_scheduler"]["convertible_pool"] is True
    assert [r["sample_role"] for r in plan["island_requests"]] == ["convertible"] * 5

    # 2. Default production binding() wires live handles into trainer_loop.build().
    run_store = DirectoryObjectStore(tmp_path / "run-store")
    nodes = trainer_loop.node_specs(args)
    journal_path = tmp_path / "journal-default"
    binding_default = convertible_pool.binding(
        args,
        journal_dir=journal_path,
        nodes=nodes,
        precision=trainer_loop.TRAINER_PRECISION,
        files=run_store,
    )
    assert binding_default.spec["backend"] == "ssh_convertible"
    assert json.loads(json.dumps(binding_default.spec))["elastic_config"]["scale_up_backlog"] == 3
    with trainer_loop.Journal(journal_path) as journal:
        loop_default = trainer_loop.build(args, binding_default, journal)
    assert isinstance(loop_default.scheduler, SshConvertibleGate)
    assert isinstance(loop_default.scheduler.islands, SshConvertibleIslands)
    live_backend = loop_default.scheduler.backend
    assert isinstance(live_backend, SshConvertibleBackend)
    assert isinstance(live_backend.leases, NodeLeases)
    assert isinstance(live_backend.records, NodeRecords)
    assert isinstance(live_backend.engine_control, DefaultSshEngineControl)
    assert isinstance(live_backend.trainer_control, DefaultSshTrainerControl)
    assert live_backend.scheduler is not None
    assert live_backend.scheduler.hysteresis.scale_up_backlog == 3
    assert live_backend.scheduler.hysteresis.scale_down_backlog == 1
    assert live_backend.scheduler.hysteresis.min_dwell_s == 60.0
    binding_default.on_finished()

    # 3. Live transition execution through SshConvertibleGate + SshConvertibleIslands.
    clock = ManualClock(9000.0)
    run_store2 = DirectoryObjectStore(tmp_path / "run-store-2")
    run_store2.write(
        "policy-releases/LATEST.json",
        json.dumps({"version": 1, "engine_checksum": "sha-v1", "sha256": "sha-v1"}).encode(),
    )
    for i in range(5):
        run_store2.write(
            node_path(f"island{i}", "status.json"),
            json.dumps({"node": f"island{i}", "role": "rollout", "at": 9e18, "inflight": 0, "capacity": 1.0}).encode(),
        )
    lease_obj2 = DirectoryObjectStore(tmp_path / "leases-2")
    inv_nodes = args.rl_node_inventory_nodes
    leases2 = NodeLeases(
        f"file://{tmp_path / 'leases-2'}",
        run_id="ssh-conv-pool/trainer",
        identity="id99",
        objects=lease_obj2,
        clock=clock,
        monotonic=clock,
    )
    pool_members = [(f"eng-b200-{i}", FakeEngineMember(f"eng-b200-{i}")) for i in range(5)]
    eng_pool = EnginePool(pool_members, clock=clock, sleep=lambda _s: None)
    eng_ctrl = FakeSshEngineControl(eng_pool, clock)
    trn_ctrl = FakeSshTrainerControl("ssh-conv-pool", "convertible", clock)
    for i in range(5):
        node = inv_nodes[i]
        eid = f"eng-{node.name}"
        assert leases2.acquire(
            node, metadata={"purpose": LEASE_ROLE_ENGINE, "preemptible": True, "engine_id": eid, "run_id": "ssh-conv-pool"}
        ).ok
        eng_ctrl.mark_initial_running(node.name, eid)

    backend_proto = SshConvertibleBackend()
    binding_live = backend_proto.binding(
        args,
        journal_dir=tmp_path / "journal-live",
        nodes=nodes,
        precision=trainer_loop.TRAINER_PRECISION,
        files=run_store2,
        engine_pool=eng_pool,
        engine_control=eng_ctrl,
        trainer_control=trn_ctrl,
        leases=leases2,
        records=NodeRecords(run_store2, run_id="ssh-conv-pool", shared=lease_obj2, wall=clock),
    )
    # Attach our ManualClock to the bound runtime backend & scheduler so dwell is deterministic.
    records_out: list[dict[str, Any]] = []
    gate = binding_live.wrap_scheduler(
        S1Scheduler(S1Config(a_hard=1, start_seconds=60.0), clock=clock),
        lambda kind, tx_id=None, **f: records_out.append({"kind": kind, **f}),
    )
    gate.backend.clock = clock
    gate.backend.wall = clock
    gate.backend.scheduler.clock = clock

    # Deadband (batches=2 between scale_down=1 and scale_up=3) -> Hold (does NOT fall through to S1!)
    assert isinstance(gate.decide(BacklogStats(batches=2, samples=16), LifecycleState.COLD), Hold)

    # Spike to batches=4 >= 3 -> Start -> launch runs convert_rollout_to_trainer
    assert isinstance(gate.decide(BacklogStats(batches=4, samples=32), LifecycleState.COLD), Start)
    job = gate.islands.launch(1, None)
    assert job.node == "island0"
    assert leases2.lease_meta("b200-0").purpose == LEASE_ROLE_TRAINER
    assert eng_pool.engine_states()["eng-b200-0"]["state"] == DOWN
    assert gate.backend.topology_summary()["ratio"] == "1T4R"

    # Immediately dropping backlog within min_dwell_s=60s -> Hold (anti-oscillation)
    assert isinstance(gate.decide(BacklogStats(batches=0, samples=0), LifecycleState.TRAINING), Hold)

    # After min_dwell_s=60s -> Stop -> release runs convert_trainer_to_rollout with checksum check
    clock.advance(65.0)
    dec_stop = gate.decide(BacklogStats(batches=1, samples=8), LifecycleState.TRAINING)
    assert isinstance(dec_stop, Stop)
    assert gate.islands.release(job) is True
    assert leases2.lease_meta("b200-0").purpose == LEASE_ROLE_ENGINE
    assert eng_pool.engine_states()["eng-b200-0"]["state"] == UP
    assert gate.backend.topology_summary()["ratio"] == "0T5R"

    # on_finished cleans up all leases (zero leak)
    binding_live.on_finished()
    assert leases2.held() == []


def test_run_up_dry_run_end_to_end_shape_free_and_ssh_elastic(tmp_path, monkeypatch, capsys):
    """Exercise full ``yeto run up --dry-run`` entrypoint (``up.main``) for both valid
    shape-free + SSH elastic configs and fail-closed rejection before any subprocess dry-run."""
    from yeto import launch_preflight

    monkeypatch.setattr(up, "STATE_ROOT", tmp_path / "rl-up")
    calls: list[list[str]] = []
    monkeypatch.setattr(up.Run, "_cmd", lambda self, argv, **kw: calls.append(list(argv)) or 0)
    monkeypatch.setattr(launch_preflight, "modal_sdk_problem", lambda env: None)

    base_cfg, inv_path = _make_fleet_fixture(tmp_path, with_lease_store=True)
    cfg = json.loads(json.dumps(base_cfg))
    cfg["fleet"]["layout_mode"] = "shape-free"
    cfg["fleet"]["shape_free_granularity"] = {
        "tp_units": 4,
        "expert_classes": 8,
        "dense_groups": 4,
        "split_layers": True,
    }
    cfg["fleet"]["num_experts"] = 16
    cfg["islands"][0]["trainer"]["parallel"] = {"tp": 2, "pp": 2, "ep": 4, "world_size": 32}
    cfg["islands"][1]["trainer"]["parallel"] = {"tp": 4, "pp": 1, "ep": 2, "world_size": 32}
    cfg["islands"][0]["ssh_elastic"] = {
        "inventory": str(inv_path),
        "min_trainers": 1,
        "max_trainers": 2,
        "min_rollout_nodes": 1,
    }
    ok_path = tmp_path / "run_ok.json"
    ok_path.write_text(json.dumps(cfg))
    rc = up.main(types.SimpleNamespace(
        config=str(ok_path), rl_command="up", skip_preflight=False, dry_run=True,
        no_monitor=True, trainer_now=True, allow_after_forced_stop=False,
    ))
    out = capsys.readouterr().out
    assert rc == 0
    assert "layout_mode=shape-free" in out and "ssh_elastic" in out and "ssh_elastic $40.00/h" in out
    launches = [a for a in calls if "launch" in a]
    assert launches and all("--rl-sync-layout" in a and "shape-free" in a for a in launches)
    assert all("--rl-ssh-elastic-config" in a for a in launches)

    # Failing preflight rejects BEFORE invoking any pool or trainer subprocess dry-run.
    calls.clear()
    cfg["islands"][0]["ssh_elastic"]["min_rollout_nodes"] = 0
    bad_path = tmp_path / "run_bad.json"
    bad_path.write_text(json.dumps(cfg))
    rc_bad = up.main(types.SimpleNamespace(
        config=str(bad_path), rl_command="up", skip_preflight=False, dry_run=True,
        no_monitor=True, trainer_now=True, allow_after_forced_stop=False,
    ))
    assert rc_bad != 0
    assert calls == []
