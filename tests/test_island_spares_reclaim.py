"""Unit and end-to-end mock tests for preemptible trainer-spare reclaim protocol
(yeto.launch.island_spares) and four-step trainer takeover (yeto.launch.ssh_resident):

* atomic reclaim object protocol (``fleet/nodes/<name>/reclaim.json``) with If-None-Match /
  exclusive store create mutual exclusion across concurrent islands;
* two-tier spare selection priority (same fabric_group idle ``trainer-spare`` strictly
  preferred over same-run ``preemptible_spare``; cross-run and non-preemptible leases never
  selected);
* deterministic timeout cleanup script audit (no fuzzy ``pkill`` / ``pgrep`` / ``killall``);
* mandatory GPU compute-process and memory idle verification blocking dirty takeovers;
* end-to-end ``SshIslandOps._relaunch_with_spares`` four-step handoff (graceful
  ``handed_off``, engine-unresponsive timeout fallback, residual GPU process refusal,
  foreign-lease race refusal, and zero regression with idle spares).
"""

from __future__ import annotations

import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from test_rl_ssh_resident import (
    Clock,
    FakeCluster,
    _cards,  # noqa: F401 - autouse: card checks and the run's resource ledger
    b300,
    spec,
)
from yeto.launch import island_spares as isp
from yeto.launch.island_spares import IslandSpares, NodeRecords, SpareError
from yeto.launch.node_lease import PROBE_MARK, NodeLeases, ssh_probe
from yeto.launch.ssh_resident import SshIslandOps
from yeto.rl.engine.object_store import DirectoryObjectStore

HEALTH_MARK = "yeto-fake-health"


def _grouped(node: Any, group: str) -> Any:
    object.__setattr__(node, "fabric_group", group)
    return node


def _spare(index: int, group: str | None = "g0") -> Any:
    node = b300(index, roles=(isp.SPARE_ROLE,))
    return _grouped(node, group) if group is not None else node


def _trainer(index: int, group: str | None = "g0") -> Any:
    node = b300(index)
    return _grouped(node, group) if group is not None else node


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
        return _FakeHealthResult(True, not bad, not bad, ["XID 79 on GPU 0"] if bad else [])


class ReclaimCluster(FakeCluster):
    """Fake SSH cluster supporting node health, lease probes, deterministic engine
    cleanup, and GPU idle checks while recording every shell script sent over SSH."""

    def __init__(self, names: list[str], **kw: Any) -> None:
        super().__init__(names, **kw)
        self.sick: set[str] = set()
        self.engine_containers: dict[str, list[str]] = {}  # node -> active engine/tunnel containers
        self.gpu_procs: dict[str, list[str]] = {}  # node -> nvidia-smi compute app lines
        self.gpu_mem_mib: dict[str, list[tuple[int, float]]] = {}  # node -> [(gpu_idx, used_mib)]
        self.gpu_check_rc: dict[str, int] = {}
        self.cleanup_rc: dict[str, int] = {}
        self.cleanup_clears_gpu: bool = True
        self.scripts: list[tuple[str, str]] = []  # (node_name, full_script)

    def run(self, node: Any, script: str, *, timeout: float = 300.0) -> subprocess.CompletedProcess:
        self.scripts.append((node.name, script))
        if node.name in self.unreachable:
            return subprocess.CompletedProcess([], 255, stdout="", stderr="ssh: connect timed out")
        if isp.RECLAIM_CLEANUP_MARK in script:
            self.calls.append(("reclaim-cleanup", node.name))
            rc = self.cleanup_rc.get(node.name, 0)
            if rc != 0:
                return subprocess.CompletedProcess([], rc, stdout="", stderr="docker error")
            stopped = list(self.engine_containers.get(node.name, ()))
            self.engine_containers[node.name] = []
            if self.cleanup_clears_gpu:
                self.gpu_procs.pop(node.name, None)
                self.gpu_mem_mib.pop(node.name, None)
            lines = [f"{isp.RECLAIM_CLEANUP_MARK} stopped={c}" for c in stopped]
            lines.append(f"{isp.RECLAIM_CLEANUP_MARK} done")
            return subprocess.CompletedProcess([], 0, stdout="\n".join(lines) + "\n", stderr="")
        if isp.GPU_IDLE_MARK in script:
            self.calls.append(("gpu-idle", node.name))
            rc = self.gpu_check_rc.get(node.name, 0)
            lines = [f"{isp.GPU_IDLE_MARK} rc={rc}"]
            if rc == 0:
                for p in self.gpu_procs.get(node.name, ()):
                    lines.append(f"{isp.GPU_IDLE_MARK} proc={p}")
                lines.append(f"{isp.GPU_IDLE_MARK} mem_rc=0")
                for idx, used in self.gpu_mem_mib.get(node.name, [(0, 4.0)]):
                    lines.append(f"{isp.GPU_IDLE_MARK} mem={idx}, {used:.0f}")
            else:
                lines.append(f"{isp.GPU_IDLE_MARK} err=NVIDIA-SMI has failed")
            lines.append(f"{isp.GPU_IDLE_MARK} done")
            return subprocess.CompletedProcess([], 0, stdout="\n".join(lines) + "\n", stderr="")
        if PROBE_MARK in script:
            self.calls.append(("lease-probe", node.name))
            found = "".join(
                f"{PROBE_MARK} found=container:{c}\n"
                for c in self.engine_containers.get(node.name, ())
            )
            return subprocess.CompletedProcess([], 0, stdout=f"{found}{PROBE_MARK} done\n", stderr="")
        if HEALTH_MARK in script:
            self.calls.append(("health", node.name))
            return subprocess.CompletedProcess([], 0, stdout="bad\n" if node.name in self.sick else "ok\n", stderr="")
        return super().run(node, script, timeout=timeout)

    def lose(self, name: str) -> None:
        self.unreachable.add(name)
        self.drop(name)


@pytest.fixture(autouse=True)
def _patch_health_and_runs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(isp, "_checker_for", lambda family, **kw: _FakeChecker())
    monkeypatch.setattr("yeto.runs.RUNS_DIR", tmp_path / "runs")


def _preemptible_meta(run_id: str, engine_id: str = "eng-0") -> dict[str, Any]:
    return {"preemptible": True, "purpose": "spare-engine", "engine_id": engine_id, "run_id": run_id}


def _make_leases(lease_store: DirectoryObjectStore, run_part: str, identity: str,
                 *, cluster: ReclaimCluster | None = None, clock: Clock | None = None) -> NodeLeases:
    probe = None if cluster is None else ssh_probe(lambda n, s: cluster.run(n, s, timeout=60.0))
    return NodeLeases(
        str(lease_store.root), run_part, identity=identity, objects=lease_store,
        clock=(clock or Clock()).__call__, probe=probe, on_event=lambda *_a, **_kw: None,
    )


# ------------------------------------------------------------------ Task 4.2: atomic reclaim protocol


def test_reclaim_protocol_state_machine_and_helpers(tmp_path: Path) -> None:
    store = DirectoryObjectStore(tmp_path / "run-store")
    t = [1000.0]

    won, doc = isp.request_reclaim(
        store, "b300-3", run_id="run1", requested_by="isl-a",
        engine_id="eng-3", lease_holder="run1/pool@p1",
        mode=isp.RECLAIM_MODE_TURN_CUT, drain_timeout_s=30.0, reclaim_timeout_s=120.0,
        wall=lambda: t[0],
    )
    assert won is True
    assert doc is not None
    assert doc["schema"] == isp.RECLAIM_SCHEMA
    assert doc["node"] == "b300-3"
    assert doc["run_id"] == "run1"
    assert doc["requested_by"] == "isl-a"
    assert doc["engine_id"] == "eng-3"
    assert doc["lease_holder"] == "run1/pool@p1"
    assert doc["mode"] == "turn_cut"
    assert doc["state"] == isp.RECLAIM_REQUESTED
    assert isp.read_reclaim(store, "b300-3") == doc
    assert [r["node"] for r in isp.list_reclaims(store, run_id="run1", state=isp.RECLAIM_REQUESTED)] == ["b300-3"]
    assert isp.list_reclaims(store, run_id="other-run") == []

    # Second island loses the atomic If-None-Match / exclusive create race
    won_b, existing = isp.request_reclaim(
        store, "b300-3", run_id="run1", requested_by="isl-b", engine_id="eng-3", wall=lambda: t[0],
    )
    assert won_b is False
    assert existing is not None and existing["requested_by"] == "isl-a"

    # Losing island cannot clear winner's reclaim record
    assert isp.clear_reclaim(store, "b300-3", requested_by="isl-b", run_id="run1") is False
    assert isp.read_reclaim(store, "b300-3") is not None

    # Valid transition: requested -> handed_off
    t[0] = 1005.0
    handed = isp.advance_reclaim(store, "b300-3", isp.RECLAIM_HANDED_OFF, run_id="run1", by="eng-3", wall=lambda: t[0])
    assert handed is not None
    assert handed["state"] == isp.RECLAIM_HANDED_OFF
    assert handed["handed_off_at"] == 1005.0
    assert handed["updated_by"] == "eng-3"

    # Invalid transition from terminal state is refused
    with pytest.raises(SpareError, match="invalid reclaim state transition"):
        isp.advance_reclaim(store, "b300-3", isp.RECLAIM_REQUESTED,
                            expected_states=(isp.RECLAIM_HANDED_OFF,), run_id="run1")

    # Winner clears reclaim record cleanly
    assert isp.clear_reclaim(store, "b300-3", requested_by="isl-a", run_id="run1") is True
    assert isp.read_reclaim(store, "b300-3") is None

    # timed_out -> cancelled transition works
    won2, _ = isp.request_reclaim(store, "b300-4", run_id="run1", requested_by="isl-a", wall=lambda: 2000.0)
    assert won2 is True
    timed = isp.advance_reclaim(store, "b300-4", isp.RECLAIM_TIMED_OUT, run_id="run1",
                                requested_by="isl-a", reason="engine silent", wall=lambda: 2120.0)
    assert timed is not None and timed["state"] == isp.RECLAIM_TIMED_OUT
    cancelled = isp.advance_reclaim(store, "b300-4", isp.RECLAIM_CANCELLED,
                                    expected_states=(isp.RECLAIM_REQUESTED, isp.RECLAIM_TIMED_OUT),
                                    run_id="run1", requested_by="isl-a", reason="gpu busy", wall=lambda: 2125.0)
    assert cancelled is not None and cancelled["state"] == isp.RECLAIM_CANCELLED


def test_reclaim_rejects_non_atomic_store_and_bad_args() -> None:
    class _NonAtomicStore:
        atomic_create = False

        def read(self, _key: str) -> bytes | None:
            return None

        def create(self, _key: str, _data: bytes) -> bool:
            return True

        def delete(self, _key: str) -> None:
            pass

    with pytest.raises(SpareError, match="no atomic exclusive create"):
        isp.request_reclaim(_NonAtomicStore(), "b300-3", run_id="run1", requested_by="isl-a")

    with pytest.raises(SpareError, match="reclaim mode"):
        isp.request_reclaim(_NonAtomicStore(), "b300-3", run_id="run1", requested_by="isl-a", mode="invalid")

    with pytest.raises(SpareError, match="reclaim_timeout_s"):
        isp.request_reclaim(_NonAtomicStore(), "b300-3", run_id="run1", requested_by="isl-a", reclaim_timeout_s=0)


def test_concurrent_two_islands_reclaim_mutual_exclusion(tmp_path: Path) -> None:
    """Two trainer islands racing simultaneously via barrier for the same Tier-2
    preemptible spare must produce exactly one winner via exclusive store create."""
    run_store = DirectoryObjectStore(tmp_path / "run-store")
    lease_store = DirectoryObjectStore(tmp_path / "lease-store")

    t0, t1 = _trainer(0), _trainer(1)
    s3 = _spare(3)
    pool_leases = _make_leases(lease_store, "run1/pool", "pool-id")
    assert pool_leases.acquire(s3, metadata=_preemptible_meta("run1", "eng-3")).ok

    trainer_leases_a = _make_leases(lease_store, "run1/trainer", "tr-id")
    trainer_leases_b = _make_leases(lease_store, "run1/trainer", "tr-id")
    records_a = NodeRecords(run_store, run_id="run1")
    records_a.quarantine("b300-1", island="isl-a", reason="node lost")
    spares_a = IslandSpares(pool=(t0, t1, s3), records=records_a, leases=trainer_leases_a)
    spares_b = IslandSpares(pool=(t0, t1, s3), records=NodeRecords(run_store, run_id="run1"), leases=trainer_leases_b)

    barrier = threading.Barrier(2)
    results: dict[str, isp.Pick] = {}

    def race(island: str, sp: IslandSpares) -> None:
        barrier.wait()
        results[island] = isp.pick_spare(sp, island, [t0, t1], [1], health={})

    th_a = threading.Thread(target=race, args=("isl-a", spares_a))
    th_b = threading.Thread(target=race, args=("isl-b", spares_b))
    th_a.start()
    th_b.start()
    th_a.join(timeout=10.0)
    th_b.join(timeout=10.0)

    winners = [name for name, pick in results.items() if pick.node is not None]
    losers = [name for name, pick in results.items() if pick.node is None]
    assert len(winners) == 1
    assert len(losers) == 1
    winner = winners[0]
    assert results[winner].preemptible is True
    assert results[winner].node.name == "b300-3"
    assert results[winner].reclaim is not None
    assert results[winner].reclaim["requested_by"] == winner
    rec_doc = isp.read_reclaim(run_store, "b300-3")
    assert rec_doc is not None and rec_doc["requested_by"] == winner
    assert spares_a.records.holder("b300-3") == winner


# ------------------------------------------------------------------ Task 4.2: two-tier selection & isolation


def test_two_tier_selection_strictly_prefers_idle_over_preemptible_and_protects_cross_run(tmp_path: Path) -> None:
    run_store = DirectoryObjectStore(tmp_path / "run-store")
    lease_store = DirectoryObjectStore(tmp_path / "lease-store")

    t0, t1 = _trainer(0, "g0"), _trainer(1, "g0")
    s3_preempt = _spare(3, "g0")  # lexicographically earlier than s4_idle!
    s4_idle = _spare(4, "g0")
    s5_foreign = _spare(5, "g0")
    s6_non_preempt = _spare(6, "g0")
    s7_other_group = _spare(7, "g1")

    pool_same = _make_leases(lease_store, "run1/pool", "p1")
    pool_other = _make_leases(lease_store, "run2/pool", "p2")
    assert pool_same.acquire(s3_preempt, metadata=_preemptible_meta("run1", "eng-3")).ok
    assert pool_other.acquire(s5_foreign, metadata=_preemptible_meta("run2", "eng-5")).ok
    assert pool_same.acquire(s6_non_preempt, metadata={"preemptible": False, "purpose": "sampler"}).ok
    assert pool_same.acquire(s7_other_group, metadata=_preemptible_meta("run1", "eng-7")).ok

    tr_leases = _make_leases(lease_store, "run1/trainer", "tr1")
    pool = (t0, t1, s3_preempt, s4_idle, s5_foreign, s6_non_preempt, s7_other_group)
    records = NodeRecords(run_store, run_id="run1")
    records.quarantine("b300-1", island="isl-0", reason="node lost")
    spares = IslandSpares(pool=pool, records=records, leases=tr_leases)

    tiered = isp.tiered_spare_candidates(spares, "isl-0", [t0, t1], [1])
    assert [n.name for n in tiered.idle] == ["b300-4"]
    assert list(tiered.preemptible) == ["b300-3"]
    assert "b300-5" in tiered.skipped  # foreign run even though preemptible=True
    assert "b300-6" in tiered.skipped  # same run but preemptible=False
    assert "b300-7" in tiered.skipped  # different fabric_group

    # Must not preempt Tier 2 while Tier 1 is merely unchecked
    unchecked_pick = isp.pick_spare(spares, "isl-0", [t0, t1], [1], health={})
    assert unchecked_pick.node is None
    assert unchecked_pick.unchecked == ("b300-4",)
    assert isp.read_reclaim(run_store, "b300-3") is None

    # When Tier-1 s4_idle is healthy, it wins strictly over earlier-named Tier-2 s3_preempt
    idle_pick = isp.pick_spare(spares, "isl-0", [t0, t1], [1], health={"b300-4": (True, "healthy")})
    assert idle_pick.node is not None and idle_pick.node.name == "b300-4"
    assert idle_pick.preemptible is False
    assert isp.read_reclaim(run_store, "b300-3") is None
    isp.unpick(spares, "isl-0", idle_pick.node)

    # When Tier-1 s4_idle is unhealthy, fall back to Tier-2 same-run preemptible s3_preempt
    t2_pick = isp.pick_spare(spares, "isl-0", [t0, t1], [1], health={"b300-4": (False, "unhealthy: XID 79")})
    assert t2_pick.node is not None and t2_pick.node.name == "b300-3"
    assert t2_pick.preemptible is True
    assert t2_pick.lease_info.engine_id == "eng-3"
    assert isp.read_reclaim(run_store, "b300-3")["requested_by"] == "isl-0"

    # Once s3_preempt is also excluded, foreign (s5), non-preemptible (s6), and other-group (s7) are NEVER picked
    isp.unpick(spares, "isl-0", t2_pick.node)
    assert isp.read_reclaim(run_store, "b300-3") is None
    none_pick = isp.pick_spare(
        spares, "isl-0", [t0, t1], [1],
        health={"b300-4": (False, "unhealthy")},
        exclude={"b300-3": "reclaim failed"},
    )
    assert none_pick.node is None
    for forbidden in ("b300-5", "b300-6", "b300-7"):
        assert isp.read_reclaim(run_store, forbidden) is None


# ------------------------------------------------------------------ deterministic cleanup & GPU idle audit


def test_reclaim_cleanup_script_is_deterministic_and_forbids_fuzzy_pkill() -> None:
    script = isp.reclaim_cleanup_script("run1", engine_id="eng-3", grace_s=15)
    lower = script.lower()
    for forbidden in ("pkill", "pgrep", "killall"):
        assert forbidden not in lower
    assert "yeto-engine-eng-3" in script
    assert "yeto-engine-tunnel-vllm" in script
    assert "yeto-engine-tunnel-agent" in script
    assert "label=yeto.run=run1" in script
    assert f"{isp.RECLAIM_CLEANUP_MARK} done" in script

    # Rejects unsafe run_id or engine_id
    with pytest.raises(SpareError):
        isp.reclaim_cleanup_script("bad;run", engine_id="eng-1")
    with pytest.raises(SpareError):
        isp.reclaim_cleanup_script("run1", engine_id="eng-1;rm -rf /")

    ok, stopped, _ = isp.parse_reclaim_cleanup(
        f"{isp.RECLAIM_CLEANUP_MARK} stopped=yeto-engine-eng-3\n"
        f"{isp.RECLAIM_CLEANUP_MARK} stopped=yeto-engine-tunnel-vllm\n"
        f"{isp.RECLAIM_CLEANUP_MARK} done\n",
        0,
    )
    assert ok is True
    assert stopped == ["yeto-engine-eng-3", "yeto-engine-tunnel-vllm"]
    ok_missing, _, _ = isp.parse_reclaim_cleanup("stopped\n", 0)
    assert ok_missing is False


def test_gpu_idle_parser_detects_residual_processes_memory_and_errors() -> None:
    ok, _ = isp.parse_gpu_idle_check(
        f"{isp.GPU_IDLE_MARK} rc=0\n{isp.GPU_IDLE_MARK} mem_rc=0\n"
        f"{isp.GPU_IDLE_MARK} mem=0, 4\n{isp.GPU_IDLE_MARK} done\n",
        0,
    )
    assert ok is True

    ok_none, _ = isp.parse_gpu_idle_check(
        f"{isp.GPU_IDLE_MARK} rc=0\n{isp.GPU_IDLE_MARK} proc=No running processes found\n"
        f"{isp.GPU_IDLE_MARK} done\n",
        0,
    )
    assert ok_none is True

    bad_proc, why_proc = isp.parse_gpu_idle_check(
        f"{isp.GPU_IDLE_MARK} rc=0\n{isp.GPU_IDLE_MARK} proc=12345, python, 42000 MiB\n"
        f"{isp.GPU_IDLE_MARK} done\n",
        0,
    )
    assert bad_proc is False and "residual GPU compute process" in why_proc

    bad_mem, why_mem = isp.parse_gpu_idle_check(
        f"{isp.GPU_IDLE_MARK} rc=0\n{isp.GPU_IDLE_MARK} mem_rc=0\n"
        f"{isp.GPU_IDLE_MARK} mem=0, 24576\n{isp.GPU_IDLE_MARK} done\n",
        0,
    )
    assert bad_mem is False and "residual GPU memory" in why_mem

    bad_rc, why_rc = isp.parse_gpu_idle_check(
        f"{isp.GPU_IDLE_MARK} rc=9\n{isp.GPU_IDLE_MARK} err=driver error\n{isp.GPU_IDLE_MARK} done\n",
        0,
    )
    assert bad_rc is False and "driver error" in why_rc


# ------------------------------------------------------------------ Task 4.4: end-to-end SshIslandOps four-step flow


def _setup_resident(tmp_path: Path, *, spare_nodes_list: list[Any],
                    reclaim_timeout_s: float = 20.0, reclaim_poll_s: float = 5.0):
    run_store = DirectoryObjectStore(tmp_path / "run-store")
    lease_store = DirectoryObjectStore(tmp_path / "lease-store")
    trainers = [_trainer(i, "g0") for i in range(3)]
    all_nodes = [*trainers, *spare_nodes_list]
    cluster = ReclaimCluster([n.name for n in all_nodes])
    clk = Clock()

    trainer_leases = _make_leases(lease_store, "run1/trainer", "tr-id", cluster=cluster, clock=clk)
    pool_leases = _make_leases(lease_store, "run1/pool", "pool-id", cluster=cluster, clock=clk)
    for n in trainers:
        assert trainer_leases.acquire(n).ok

    records = NodeRecords(run_store, run_id="run1", wall=clk, shared=lease_store)
    spares = IslandSpares(
        pool=tuple(all_nodes), records=records, leases=trainer_leases,
        reclaim_mode=isp.RECLAIM_MODE_TURN_CUT, drain_timeout_s=10.0,
        reclaim_timeout_s=reclaim_timeout_s, reclaim_poll_s=reclaim_poll_s,
    )
    def _sleep(dt: float) -> None:
        clk.t += dt

    ops = SshIslandOps(
        run_id="run1", journal_dir=tmp_path / "journals", ops=cluster,
        clock=clk, wall=clk, sleep=_sleep, log=lambda _m: None,
    )
    tr_spec = spec(3)
    import dataclasses
    tr_spec = dataclasses.replace(tr_spec, nodes=tuple(trainers))
    ops.add("isl", tr_spec, spares=spares)
    ops.start("isl")
    return ops, cluster, clk, run_store, lease_store, trainer_leases, pool_leases, spares


def test_e2e_graceful_reclaim_handed_off_takeover(tmp_path: Path) -> None:
    """Graceful 4-step handoff: trainer writes reclaim.json -> engine yields (stops
    containers, releases lease, writes handed_off) -> trainer verifies GPU idle, takes
    trainer lease, runs node_check, launches new incarnation, clears reclaim.json and emits
    island_spare_reclaimed_from_rollout (forced=False)."""
    s3 = _spare(3, "g0")
    ops, cluster, clk, run_store, _ls, tr_leases, pool_leases, spares = _setup_resident(
        tmp_path, spare_nodes_list=[s3], reclaim_timeout_s=30.0, reclaim_poll_s=5.0,
    )
    assert pool_leases.acquire(s3, metadata=_preemptible_meta("run1", "eng-3")).ok
    cluster.engine_containers["b300-3"] = ["yeto-engine-eng-3", "yeto-engine-tunnel-vllm", "yeto-engine-tunnel-agent"]
    cluster.gpu_procs["b300-3"] = ["999, python, 64000 MiB"]

    # Simulate engine side reacting on the second poll (first sleep triggers engine handoff)
    real_sleep = ops.sleep
    handoff_done = [False]

    def sleep_and_handoff(dt: float) -> None:
        real_sleep(dt)
        doc = isp.read_reclaim(run_store, "b300-3")
        if not handoff_done[0] and doc is not None and doc["state"] == isp.RECLAIM_REQUESTED:
            handoff_done[0] = True
            cluster.engine_containers["b300-3"] = []
            cluster.gpu_procs.pop("b300-3", None)
            pool_leases.release(s3)
            isp.advance_reclaim(run_store, "b300-3", isp.RECLAIM_HANDED_OFF, run_id="run1", by="eng-3", wall=clk)

    ops.sleep = sleep_and_handoff

    # Lose rank 1 (b300-1) and trigger relaunch
    cluster.lose("b300-1")
    for _ in range(ops.unreachable_polls):
        ops.job_status("isl", 0)
    new_inc = ops.relaunch(None, "isl")

    assert new_inc == 1
    assert [n.name for n in ops.islands["isl"].spec.nodes] == ["b300-0", "b300-3", "b300-2"]
    assert tr_leases.holder(s3) == tr_leases.holder_id
    assert isp.read_reclaim(run_store, "b300-3") is None
    # Graceful handoff must NOT have invoked timeout cleanup, MUST have verified GPU idle
    assert ("reclaim-cleanup", "b300-3") not in cluster.calls
    assert ("gpu-idle", "b300-3") in cluster.calls

    events = ops.island_events("isl")
    reclaim_ev = [e for e in events if e["kind"] == isp.SPARE_RECLAIMED_FROM_ROLLOUT]
    assert len(reclaim_ev) == 1
    assert reclaim_ev[0]["node"] == "b300-3"
    assert reclaim_ev[0]["engine_id"] == "eng-3"
    assert reclaim_ev[0]["forced"] is False
    assert reclaim_ev[0]["incarnation"] == 1
    assert any(e["kind"] == isp.NODE_REPLACED and e["spare"] == "b300-3" for e in events)


def test_e2e_timeout_deterministic_cleanup_without_fuzzy_pkill(tmp_path: Path) -> None:
    """When the engine controller is unresponsive past reclaim_timeout_s, ssh_resident
    transitions reclaim.json to timed_out, runs deterministic container cleanup over SSH
    (zero pkill/pgrep), verifies GPU idle, force-releases the same-run preemptible lease,
    takes trainer lease, runs node_check, launches, and emits forced=True."""
    s3 = _spare(3, "g0")
    ops, cluster, _clk, run_store, _ls, tr_leases, pool_leases, _spares = _setup_resident(
        tmp_path, spare_nodes_list=[s3], reclaim_timeout_s=10.0, reclaim_poll_s=5.0,
    )
    assert pool_leases.acquire(s3, metadata=_preemptible_meta("run1", "eng-3")).ok
    cluster.engine_containers["b300-3"] = ["yeto-engine-eng-3", "yeto-engine-tunnel-vllm", "yeto-engine-tunnel-agent"]
    cluster.gpu_procs["b300-3"] = ["888, vllm, 72000 MiB"]

    # Track observed reclaim states during advance_reclaim
    seen_states: list[str] = []
    orig_advance = ops.islands["isl"].spares.records.advance_reclaim

    def spy_advance(*a: Any, **kw: Any) -> Any:
        out = orig_advance(*a, **kw)
        if out is not None:
            seen_states.append(out["state"])
        return out

    ops.islands["isl"].spares.records.advance_reclaim = spy_advance

    cluster.lose("b300-1")
    for _ in range(ops.unreachable_polls):
        ops.job_status("isl", 0)
    new_inc = ops.relaunch(None, "isl")

    assert new_inc == 1
    assert [n.name for n in ops.islands["isl"].spec.nodes] == ["b300-0", "b300-3", "b300-2"]
    assert isp.RECLAIM_TIMED_OUT in seen_states
    assert ("reclaim-cleanup", "b300-3") in cluster.calls
    assert ("gpu-idle", "b300-3") in cluster.calls
    assert cluster.calls.index(("reclaim-cleanup", "b300-3")) < cluster.calls.index(("gpu-idle", "b300-3"))
    assert tr_leases.holder(s3) == tr_leases.holder_id
    assert isp.read_reclaim(run_store, "b300-3") is None

    # Audit every SSH script ever sent during timeout cleanup: strictly no fuzzy pkill/pgrep
    cleanup_scripts = [sc for n, sc in cluster.scripts if n == "b300-3" and isp.RECLAIM_CLEANUP_MARK in sc]
    assert len(cleanup_scripts) == 1
    for forbidden in ("pkill", "pgrep", "killall"):
        assert forbidden not in cleanup_scripts[0].lower()
    assert "yeto-engine-eng-3" in cleanup_scripts[0]

    events = ops.island_events("isl")
    reclaim_ev = [e for e in events if e["kind"] == isp.SPARE_RECLAIMED_FROM_ROLLOUT]
    assert len(reclaim_ev) == 1
    assert reclaim_ev[0]["forced"] is True
    assert reclaim_ev[0]["node"] == "b300-3"


def test_e2e_residual_gpu_process_blocks_takeover(tmp_path: Path) -> None:
    """If GPU compute processes remain after timeout cleanup, takeover MUST be blocked:
    no lease takeover, no launch on the dirty node, reclaim/claim cleaned up, island enters
    waiting_spare with a clear reason."""
    s3 = _spare(3, "g0")
    ops, cluster, _clk, run_store, _ls, tr_leases, pool_leases, spares = _setup_resident(
        tmp_path, spare_nodes_list=[s3], reclaim_timeout_s=10.0, reclaim_poll_s=5.0,
    )
    assert pool_leases.acquire(s3, metadata=_preemptible_meta("run1", "eng-3")).ok
    cluster.engine_containers["b300-3"] = ["yeto-engine-eng-3"]
    cluster.gpu_procs["b300-3"] = ["777, orphan-cuda, 58000 MiB"]
    cluster.cleanup_clears_gpu = False  # residual GPU process survives container stop!

    cluster.lose("b300-1")
    for _ in range(ops.unreachable_polls):
        ops.job_status("isl", 0)
    new_inc = ops.relaunch(None, "isl")

    assert new_inc is None
    assert spares.waiting is True
    assert "GPU not idle before takeover" in (spares.wait_reason or "")
    assert "residual GPU compute process" in (spares.wait_reason or "")
    # Engine lease was NOT stolen and trainer never launched on b300-3
    assert tr_leases.holder(s3) == pool_leases.holder_id
    assert spares.records.holder("b300-3") is None
    assert isp.read_reclaim(run_store, "b300-3") is None
    assert not any(c == ("start", "b300-3", 1) for c in cluster.calls)
    events = ops.island_events("isl")
    assert not any(e["kind"] == isp.SPARE_RECLAIMED_FROM_ROLLOUT for e in events)
    assert any(e["kind"] == isp.WAITING_SPARE for e in events)


def test_e2e_idle_spare_zero_regression_does_not_touch_preemptible_engine(tmp_path: Path) -> None:
    """When an idle same-fabric-group spare exists alongside a preemptible engine spare,
    the trainer takes the idle spare with zero reclaim traffic and zero disruption."""
    s3_preempt = _spare(3, "g0")
    s4_idle = _spare(4, "g0")
    ops, cluster, _clk, run_store, _ls, tr_leases, pool_leases, _spares = _setup_resident(
        tmp_path, spare_nodes_list=[s3_preempt, s4_idle], reclaim_timeout_s=10.0, reclaim_poll_s=5.0,
    )
    assert pool_leases.acquire(s3_preempt, metadata=_preemptible_meta("run1", "eng-3")).ok
    cluster.engine_containers["b300-3"] = ["yeto-engine-eng-3"]
    cluster.gpu_procs["b300-3"] = ["555, vllm, 70000 MiB"]

    cluster.lose("b300-1")
    for _ in range(ops.unreachable_polls):
        ops.job_status("isl", 0)
    new_inc = ops.relaunch(None, "isl")

    assert new_inc == 1
    assert [n.name for n in ops.islands["isl"].spec.nodes] == ["b300-0", "b300-4", "b300-2"]
    assert tr_leases.holder(s4_idle) == tr_leases.holder_id
    # Preemptible rollout engine on b300-3 completely untouched
    assert tr_leases.holder(s3_preempt) == pool_leases.holder_id
    assert isp.read_reclaim(run_store, "b300-3") is None
    assert ("reclaim-cleanup", "b300-3") not in cluster.calls
    assert ("gpu-idle", "b300-3") not in cluster.calls
    events = ops.island_events("isl")
    assert not any(e["kind"] == isp.SPARE_RECLAIMED_FROM_ROLLOUT for e in events)
    assert any(e["kind"] == isp.NODE_REPLACED and e["spare"] == "b300-4" for e in events)


def test_e2e_foreign_lease_taken_mid_reclaim_blocks_force_release(tmp_path: Path) -> None:
    """If a spare's lease changes to another run before force_release, takeover MUST abort
    without force-releasing the foreign run's lease."""
    s3 = _spare(3, "g0")
    ops, cluster, clk, run_store, lease_store, tr_leases, pool_leases, spares = _setup_resident(
        tmp_path, spare_nodes_list=[s3], reclaim_timeout_s=10.0, reclaim_poll_s=5.0,
    )
    assert pool_leases.acquire(s3, metadata=_preemptible_meta("run1", "eng-3")).ok
    other_run_leases = _make_leases(lease_store, "other-run/trainer", "other-id", clock=clk)

    # During wait, pool releases and another run takes the lease before trainer acquires
    real_sleep = ops.sleep
    swapped = [False]

    def sleep_and_swap(dt: float) -> None:
        real_sleep(dt)
        if not swapped[0]:
            swapped[0] = True
            pool_leases.release(s3)
            assert other_run_leases.acquire(s3).ok

    ops.sleep = sleep_and_swap

    cluster.lose("b300-1")
    for _ in range(ops.unreachable_polls):
        ops.job_status("isl", 0)
    new_inc = ops.relaunch(None, "isl")

    assert new_inc is None
    assert spares.waiting is True
    assert tr_leases.holder(s3) == other_run_leases.holder_id
    assert isp.read_reclaim(run_store, "b300-3") is None
    assert spares.records.holder("b300-3") is None
