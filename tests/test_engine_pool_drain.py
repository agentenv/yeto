"""EnginePool DRAINING state and graceful drain_engine reclamation (CPU).

Covers:
* parameter validation and idempotent handling of unknown / already-DOWN engines
  (including upgrading auto-readmittable DOWN engines to BY_EXTERNAL);
* DRAINING routing exclusion: new trajectories, bound trajectory follow-up turns,
  prompt-group primary auto-transfer to a healthy UP peer, and exclusion from
  health probes and rolling/full load target sets;
* multi-engine ``turn_cut`` clean drain with zero trial loss across concurrent
  trajectories;
* ``turn_cut`` timeout local ``abort_generations`` + local ``switch_epoch`` abort
  without disturbing healthy UP peers, triggering lossless failover (including
  engines without ``abort_generations`` and calls routed via ``TurnSwitch``);
* ``graceful_drain`` clean drain to zero and smooth degradation to ``turn_cut``
  local abort on timeout;
* sole/last healthy engine reclamation (``last_engine_reclaimed=True`` in both
  ``DrainReport`` and ``rl_engine_pool_drain`` / ``rl_engine_pool_down`` events)
  with ``wait_limit_s`` waiting, fast-lane priority wakeup on recovery, and
  ``NoHealthyEngine`` on wait timeout;
* interoperability with rolling staggered switches, fast-lane scheduling,
  prompt-group affinity, and concurrent drain callers.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import pytest

from yeto.rl.adapters.sampler_engines.fake import FakeEngine
from yeto.rl.engine.engine_pool import (
    BY_EXTERNAL,
    BY_LOAD,
    DOWN,
    DOWN_EVENT,
    DRAIN_EVENT,
    DRAIN_MODE_GRACEFUL,
    DRAIN_MODE_TURN_CUT,
    DRAINING,
    SWITCHING,
    UP,
    DrainReport,
    EnginePool,
    NoHealthyEngine,
    RollingConfig,
)
from yeto.rl.engine.sampler_engine import EngineUnavailable, SamplerEngineError, SamplingParams
from yeto.rl.engine.turn_switch import TurnSwitch

SAMPLING = SamplingParams(max_tokens=4)
PROMPT = [[1, 2, 3]]


def _wait(predicate, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out waiting for condition"
        time.sleep(0.002)


class _Clock:
    """Deterministic injected clock + sleep for timer tests."""

    def __init__(self, on_sleep=None) -> None:
        self.now = 0.0
        self.on_sleep = on_sleep
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds
        if self.on_sleep is not None:
            self.on_sleep(self.now)


class _DrainEngine(FakeEngine):
    """Pool member with controllable per-prompt call blocks, load gates, and abort tracking."""

    pool_member = True
    reloads_in_place = True

    def __init__(self, name: str, *, can_abort: bool = True) -> None:
        super().__init__(token_reply=lambda prompt, i: [int(prompt[0]), 7], in_place=True)
        self.name = name
        self._lock = threading.Lock()
        self.call_blocks: dict[int, threading.Event] = {}
        self.call_entered: list[int] = []
        self.load_started = threading.Event()
        self.load_gate: threading.Event | None = None
        self.recorded_loads: list[int] = []
        self.aborts = 0
        self._abort_epoch = 0
        self.up = True
        if not can_abort:
            self.abort_generations = None  # type: ignore[assignment]

    def _alive(self) -> None:
        if not self.up:
            raise EngineUnavailable(f"{self.name}: down", status=0)

    def served_version(self) -> int | None:
        return super().served_version() if self.up else None

    def check_health(self) -> None:
        self._alive()

    def start(self, release: Any, version: int):
        self._alive()
        return super().start(None, version)

    def load(self, release: Any, version: int):
        self._alive()
        self.load_started.set()
        gate = self.load_gate
        if gate is not None:
            gate.wait(15.0)
        self.recorded_loads.append(int(version))
        return super().load(None, version)

    def generate_tokens(self, prompts, sampling, *, stop_token_ids=(), priority: int | None = None):
        self._alive()
        key = int(prompts[0][0])
        with self._lock:
            self.call_entered.append(key)
            epoch = self._abort_epoch
        gate = self.call_blocks.get(key)
        while gate is not None and not gate.is_set():
            if self._abort_epoch != epoch:
                raise SamplerEngineError("vllm finish_reason 'abort'")
            time.sleep(0.002)
        return super().generate_tokens(prompts, sampling, stop_token_ids=stop_token_ids)

    def abort_generations(self) -> None:
        with self._lock:
            self.aborts += 1
            self._abort_epoch += 1
            self.call_blocks.clear()


def _in_thread(fn):
    out: dict[str, Any] = {}

    def run() -> None:
        try:
            out["value"] = fn()
        except BaseException as error:  # noqa: BLE001
            out["error"] = error

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, out


# ------------------------------------------------------------------ validation & idempotency
def test_drain_validation_and_idempotency():
    engines = {"e0": _DrainEngine("e0"), "s1": _DrainEngine("s1")}
    pool = EnginePool(engines, probe_interval_s=None, health_failures=1)
    events: list[tuple[str, dict[str, Any]]] = []
    pool.on_event = lambda ev, **f: events.append((ev, f))
    pool.start(None, 0)

    with pytest.raises(ValueError, match="drain mode"):
        pool.drain_engine("s1", mode="invalid_mode")
    for bad_timeout in (-1.0, float("inf"), float("nan"), True):
        with pytest.raises(ValueError, match="timeout_s"):
            pool.drain_engine("s1", timeout_s=bad_timeout)  # type: ignore[arg-type]

    # Unknown engine is handled idempotently with no drain/down events.
    unknown = pool.drain_engine("missing", mode=DRAIN_MODE_TURN_CUT, timeout_s=5.0, reason="reclaim")
    assert unknown == DrainReport(
        engine_id="missing", mode=DRAIN_MODE_TURN_CUT, drained_clean=True, aborted_calls=0,
        waited_s=0.0, last_engine_reclaimed=False, already_down=True, reason="reclaim",
    )
    assert not [e for e, _ in events if e in (DRAIN_EVENT, DOWN_EVENT)]

    # Already DOWN via BY_EXTERNAL is idempotent with no duplicate events.
    pool.mark_down("s1", "already_reclaimed")
    marked_before = pool.stats()["marked_down"]
    down_count_before = sum(1 for e, _ in events if e == DOWN_EVENT)
    rep = pool.drain_engine("s1", reason="reclaimed_for_trainer")
    assert rep.already_down is True and rep.drained_clean is True and rep.aborted_calls == 0
    assert rep.last_engine_reclaimed is False
    assert pool.stats()["marked_down"] == marked_before
    assert sum(1 for e, _ in events if e == DOWN_EVENT) == down_count_before
    assert not [e for e, _ in events if e == DRAIN_EVENT]

    # Already DOWN via auto-readmittable BY_LOAD is upgraded to BY_EXTERNAL so probe will not readmit it.
    pool.mark_up("s1")
    pool.take_out("s1", "load_failed")
    assert pool.engine_states()["s1"]["down_by"] == BY_LOAD
    rep_upgrade = pool.drain_engine("s1", reason="reclaimed_for_trainer")
    assert rep_upgrade.already_down is True and rep_upgrade.drained_clean is True
    assert pool.engine_states()["s1"]["state"] == DOWN
    assert pool.engine_states()["s1"]["down_by"] == BY_EXTERNAL
    pool.probe()
    assert pool.engine_states()["s1"]["state"] == DOWN  # probes do not readmit BY_EXTERNAL


# ------------------------------------------------------------------ DRAINING routing & group primary transfer
def test_draining_stops_all_new_routing_and_transfers_group_primary():
    engines = {"e0": _DrainEngine("e0"), "s1": _DrainEngine("s1")}
    pool = EnginePool(engines, probe_interval_s=None, health_failures=1, group_affinity=True)
    pool.start(None, 3)

    # Bind group g1 and trajectories t0, t_bound to s1 while e0 is temporarily busy.
    e0_hold = threading.Event()
    engines["e0"].call_blocks[10] = e0_hold
    busy_t, busy_out = _in_thread(lambda: pool.generate_tokens_routed([[10, 1]], SAMPLING, affinity="busy"))
    _wait(lambda: 10 in engines["e0"].call_entered)

    r_t0 = pool.generate_tokens_routed([[11, 1]], SAMPLING, affinity="t0", group_key="g1")
    r_tb = pool.generate_tokens_routed([[12, 1]], SAMPLING, affinity="t_bound", group_key="g1")
    assert r_t0.route.engine_id == "s1" and r_tb.route.engine_id == "s1"
    e0_hold.set()
    busy_t.join(10.0)
    assert "error" not in busy_out

    # Put an in-flight turn of t0 on s1 and start draining s1.
    s1_hold = threading.Event()
    engines["s1"].call_blocks[13] = s1_hold
    t0_turn2, t0_out = _in_thread(lambda: pool.generate_tokens_routed([[13, 1]], SAMPLING, affinity="t0",
                                                                      group_key="g1"))
    _wait(lambda: 13 in engines["s1"].call_entered)

    drain_t, drain_out = _in_thread(lambda: pool.drain_engine("s1", mode=DRAIN_MODE_TURN_CUT, timeout_s=5.0))
    _wait(lambda: pool.engine_states()["s1"]["state"] == DRAINING)
    assert pool.stats()["engines_draining"] == 1
    assert pool.up_ids() == ["e0"]

    # 1. Health probe leaves DRAINING engine alone.
    probe_states = pool.probe()
    assert probe_states["s1"] == DRAINING

    # 2. Brand new trajectory skips DRAINING engine and routes immediately to e0.
    r_new = pool.generate_tokens_routed([[14, 1]], SAMPLING, affinity="new_traj")
    assert r_new.route.engine_id == "e0" and r_new.route.waited_s == 0.0

    # 3. Follow-up turn of trajectory bound to s1 immediately migrates to e0 (no wait).
    r_tb2 = pool.generate_tokens_routed([[15, 1]], SAMPLING, affinity="t_bound", group_key="g1")
    assert r_tb2.route.engine_id == "e0" and r_tb2.route.migrated is True and r_tb2.route.waited_s == 0.0

    # 4. Group g1 primary automatically transferred from DRAINING s1 to healthy peer e0.
    hits_before = pool.stats()["group_affinity_hits"]
    r_sib = pool.generate_tokens_routed([[16, 1]], SAMPLING, affinity="t_sibling", group_key="g1")
    assert r_sib.route.engine_id == "e0" and r_sib.route.migrated is False
    assert pool.stats()["group_affinity_hits"] == hits_before + 1

    # Finish in-flight turn on s1 -> clean drain completes with zero aborts.
    s1_hold.set()
    t0_turn2.join(10.0)
    drain_t.join(10.0)
    assert "error" not in t0_out and "error" not in drain_out
    assert t0_out["value"].route.engine_id == "s1" and t0_out["value"].route.migrated is False

    report: DrainReport = drain_out["value"]
    assert report.drained_clean is True and report.aborted_calls == 0
    assert report.last_engine_reclaimed is False and report.already_down is False
    assert engines["s1"].aborts == 0
    assert pool.engine_states()["s1"]["state"] == DOWN and pool.engine_states()["s1"]["down_by"] == BY_EXTERNAL
    assert pool.stats()["engines_draining"] == 0 and pool.stats()["drained"] == 1

    # t0's subsequent turn seamlessly migrates to e0.
    r_t0_next = pool.generate_tokens_routed([[17, 1]], SAMPLING, affinity="t0", group_key="g1")
    assert r_t0_next.route.engine_id == "e0" and r_t0_next.route.migrated is True


# ------------------------------------------------------------------ multi-trajectory clean turn_cut
def test_turn_cut_clean_drain_multi_trajectory_zero_loss():
    engines = {"e0": _DrainEngine("e0"), "s1": _DrainEngine("s1")}
    pool = EnginePool(engines, probe_interval_s=None, health_failures=1)
    events: list[tuple[str, dict[str, Any]]] = []
    pool.on_event = lambda ev, **f: events.append((ev, f))
    pool.start(None, 2)

    # Pin 4 active trajectories to s1 and start their current turn concurrently.
    gates = {}
    threads = []
    for i in range(4):
        key = f"traj-{i}"
        pool._affinity[key] = "s1"
        prompt_id = 100 + i
        gates[prompt_id] = threading.Event()
        engines["s1"].call_blocks[prompt_id] = gates[prompt_id]
        threads.append((key, _in_thread(lambda pid=prompt_id, k=key: pool.generate_tokens_routed(
            [[pid, 1]], SAMPLING, affinity=k))))
    _wait(lambda: len(engines["s1"].call_entered) == 4)

    drain_t, drain_out = _in_thread(lambda: pool.drain_engine(
        "s1", mode=DRAIN_MODE_TURN_CUT, timeout_s=5.0, reason="reclaimed_for_trainer"))
    _wait(lambda: pool.engine_states()["s1"]["state"] == DRAINING)

    # Release all 4 current turns -> they finish cleanly on s1, then drain finishes.
    for g in gates.values():
        g.set()
    for _, (th, out) in threads:
        th.join(10.0)
        assert "error" not in out
        assert out["value"].route.engine_id == "s1"
    drain_t.join(10.0)
    assert "error" not in drain_out
    report: DrainReport = drain_out["value"]
    assert report.drained_clean is True and report.aborted_calls == 0
    assert report.last_engine_reclaimed is False and report.already_down is False
    assert engines["s1"].aborts == 0

    # All 4 trajectories seamlessly run their next turn on e0 with 0 trial loss.
    for i in range(4):
        res = pool.generate_tokens_routed([[200 + i, 1]], SAMPLING, affinity=f"traj-{i}")
        assert res.route.engine_id == "e0" and res.route.migrated is True and res.route.version == 2

    (drain_ev,) = [f for e, f in events if e == DRAIN_EVENT]
    assert drain_ev["engine_id"] == "s1" and drain_ev["mode"] == DRAIN_MODE_TURN_CUT
    assert drain_ev["drained_clean"] is True and drain_ev["aborted_calls"] == 0
    assert drain_ev["last_engine_reclaimed"] is False and drain_ev["reason"] == "reclaimed_for_trainer"
    (down_ev,) = [f for e, f in events if e == DOWN_EVENT]
    assert down_ev["engine_id"] == "s1" and down_ev["by"] == BY_EXTERNAL
    assert "last_engine_reclaimed" not in down_ev


# ------------------------------------------------------------------ turn_cut timeout & local abort isolation
def test_turn_cut_timeout_local_abort_does_not_disturb_peer_and_fails_over_losslessly():
    engines = {"e0": _DrainEngine("e0"), "s1": _DrainEngine("s1")}
    pool = EnginePool(engines, probe_interval_s=None, health_failures=1)
    events: list[tuple[str, dict[str, Any]]] = []
    pool.on_event = lambda ev, **f: events.append((ev, f))
    pool.start(None, 4)

    pool._affinity["t_e0"] = "e0"
    pool._affinity["t_s1"] = "s1"
    e0_gate = threading.Event()
    engines["e0"].call_blocks[301] = e0_gate
    engines["s1"].call_blocks[302] = threading.Event()  # stays blocked until aborted

    t_e0, out_e0 = _in_thread(lambda: pool.generate_tokens_routed([[301, 2]], SAMPLING, affinity="t_e0"))
    t_s1, out_s1 = _in_thread(lambda: pool.generate_tokens_routed([[302, 2]], SAMPLING, affinity="t_s1"))
    _wait(lambda: 301 in engines["e0"].call_entered and 302 in engines["s1"].call_entered)

    e0_sw_before = pool._entries["e0"].switch_epoch
    s1_sw_before = pool._entries["s1"].switch_epoch

    report = pool.drain_engine("s1", mode=DRAIN_MODE_TURN_CUT, timeout_s=0.06, reason="reclaimed_for_trainer")
    assert report.engine_id == "s1" and report.mode == DRAIN_MODE_TURN_CUT
    assert report.drained_clean is False and report.aborted_calls == 1
    assert report.waited_s >= 0.04 and report.last_engine_reclaimed is False and report.already_down is False

    # Only s1 was locally aborted; e0 was completely untouched.
    assert engines["s1"].aborts >= 1
    assert engines["e0"].aborts == 0
    assert pool._entries["s1"].switch_epoch == s1_sw_before + 1
    assert pool._entries["e0"].switch_epoch == e0_sw_before
    assert pool.engine_states()["s1"]["state"] == DOWN and pool.engine_states()["s1"]["down_by"] == BY_EXTERNAL
    assert pool.engine_states()["e0"]["state"] == UP

    # Release e0's call: both calls complete cleanly on e0 (t_e0 undisturbed, t_s1 failed over losslessly).
    e0_gate.set()
    t_e0.join(10.0)
    t_s1.join(10.0)
    assert "error" not in out_e0 and "error" not in out_s1
    r_e0 = out_e0["value"]
    r_s1 = out_s1["value"]
    assert r_e0.route.engine_id == "e0" and r_e0.route.attempts == 1
    assert r_s1.route.engine_id == "e0" and r_s1.route.attempts == 2 and r_s1.route.version == 4
    assert list(r_s1.completions[0][0].token_ids) == [302, 7]

    (drain_ev,) = [f for e, f in events if e == DRAIN_EVENT]
    assert drain_ev["aborted_calls"] == 1 and drain_ev["drained_clean"] is False
    (down_ev,) = [f for e, f in events if e == DOWN_EVENT]
    assert down_ev["by"] == BY_EXTERNAL and down_ev["voided_calls"] == 1


def test_turn_cut_timeout_without_abort_generations_still_fails_over():
    engines = {"e0": _DrainEngine("e0"), "s1": _DrainEngine("s1", can_abort=False)}
    pool = EnginePool(engines, probe_interval_s=None, health_failures=1)
    pool.start(None, 1)

    pool._affinity["t_s1"] = "s1"
    blocker = threading.Event()
    engines["s1"].call_blocks[401] = blocker
    call_t, call_out = _in_thread(lambda: pool.generate_tokens_routed([[401, 2]], SAMPLING, affinity="t_s1"))
    _wait(lambda: 401 in engines["s1"].call_entered)

    report = pool.drain_engine("s1", mode=DRAIN_MODE_TURN_CUT, timeout_s=0.05)
    assert report.drained_clean is False and report.aborted_calls == 1
    assert pool.engine_states()["s1"]["state"] == DOWN and pool.engine_states()["s1"]["down_by"] == BY_EXTERNAL

    call_t.join(10.0)
    blocker.set()
    assert "error" not in call_out
    assert call_out["value"].route.engine_id == "e0" and call_out["value"].route.attempts == 2


# ------------------------------------------------------------------ graceful_drain clean & timeout degradation
def test_graceful_drain_clean_and_timeout_degradation():
    engines = {"e0": _DrainEngine("e0"), "s1": _DrainEngine("s1")}
    pool = EnginePool(engines, probe_interval_s=None, health_failures=1)
    events: list[tuple[str, dict[str, Any]]] = []
    pool.on_event = lambda ev, **f: events.append((ev, f))
    pool.start(None, 5)

    # Part A: graceful_drain waits for in-flight calls to hit zero cleanly.
    pool._affinity["g_a"] = "s1"
    pool._affinity["g_b"] = "s1"
    g_a, g_b = threading.Event(), threading.Event()
    engines["s1"].call_blocks[501] = g_a
    engines["s1"].call_blocks[502] = g_b
    ta, out_a = _in_thread(lambda: pool.generate_tokens_routed([[501, 1]], SAMPLING, affinity="g_a"))
    tb, out_b = _in_thread(lambda: pool.generate_tokens_routed([[502, 1]], SAMPLING, affinity="g_b"))
    _wait(lambda: 501 in engines["s1"].call_entered and 502 in engines["s1"].call_entered)

    drain_t, drain_out = _in_thread(lambda: pool.drain_engine(
        "s1", mode=DRAIN_MODE_GRACEFUL, timeout_s=5.0, reason="planned_reclaim"))
    _wait(lambda: pool.engine_states()["s1"]["state"] == DRAINING)
    g_a.set()
    ta.join(10.0)
    assert pool.engine_states()["s1"]["state"] == DRAINING  # still waiting for g_b
    g_b.set()
    tb.join(10.0)
    drain_t.join(10.0)

    assert "error" not in out_a and "error" not in out_b and "error" not in drain_out
    rep_clean: DrainReport = drain_out["value"]
    assert rep_clean.mode == DRAIN_MODE_GRACEFUL and rep_clean.drained_clean is True
    assert rep_clean.aborted_calls == 0 and engines["s1"].aborts == 0
    assert events[-1][0] == DRAIN_EVENT and events[-1][1]["degraded_to_turn_cut"] is False

    # Part B: graceful_drain timeout degrades smoothly to turn_cut local abort + failover.
    pool.mark_up("s1")
    pool._affinity["g_slow"] = "s1"
    pool._affinity["g_peer"] = "e0"
    peer_gate = threading.Event()
    engines["e0"].call_blocks[503] = peer_gate
    engines["s1"].call_blocks[504] = threading.Event()
    t_peer, out_peer = _in_thread(lambda: pool.generate_tokens_routed([[503, 1]], SAMPLING, affinity="g_peer"))
    t_slow, out_slow = _in_thread(lambda: pool.generate_tokens_routed([[504, 1]], SAMPLING, affinity="g_slow"))
    _wait(lambda: 503 in engines["e0"].call_entered and 504 in engines["s1"].call_entered)

    rep_deg = pool.drain_engine("s1", mode=DRAIN_MODE_GRACEFUL, timeout_s=0.06, reason="reclaimed_for_trainer")
    assert rep_deg.mode == DRAIN_MODE_GRACEFUL and rep_deg.drained_clean is False
    assert rep_deg.aborted_calls == 1 and rep_deg.last_engine_reclaimed is False
    assert engines["s1"].aborts >= 1 and engines["e0"].aborts == 0
    assert pool.engine_states()["s1"]["state"] == DOWN and pool.engine_states()["s1"]["down_by"] == BY_EXTERNAL

    peer_gate.set()
    t_peer.join(10.0)
    t_slow.join(10.0)
    assert "error" not in out_peer and "error" not in out_slow
    assert out_peer["value"].route.engine_id == "e0" and out_peer["value"].route.attempts == 1
    assert out_slow["value"].route.engine_id == "e0" and out_slow["value"].route.attempts == 2
    drain_evs = [f for e, f in events if e == DRAIN_EVENT]
    assert drain_evs[-1]["mode"] == DRAIN_MODE_GRACEFUL and drain_evs[-1]["degraded_to_turn_cut"] is True


# ------------------------------------------------------------------ last engine reclaimed + wait_limit_s
def test_last_engine_reclaimed_waits_and_recovers_with_fast_lane_priority():
    engines = {"s1": _DrainEngine("s1")}
    pool = EnginePool(engines, probe_interval_s=None, health_failures=1, wait_limit_s=5.0, poll_s=0.05)
    events: list[tuple[str, dict[str, Any]]] = []
    pool.on_event = lambda ev, **f: events.append((ev, f))
    pool.start(None, 7)

    # Block an in-flight call on the sole engine, then reclaim it on timeout.
    engines["s1"].call_blocks[601] = threading.Event()
    t_inflight, out_inflight = _in_thread(lambda: pool.generate_tokens_routed([[601, 1]], SAMPLING, affinity="t_in"))
    _wait(lambda: 601 in engines["s1"].call_entered)

    report = pool.drain_engine("s1", mode=DRAIN_MODE_TURN_CUT, timeout_s=0.05, reason="reclaimed_for_trainer")
    assert report.last_engine_reclaimed is True and report.drained_clean is False
    assert report.aborted_calls == 1 and report.already_down is False
    assert pool.up_ids() == []

    # Both rl_engine_pool_drain and rl_engine_pool_down carry last_engine_reclaimed=True.
    (drain_ev,) = [f for e, f in events if e == DRAIN_EVENT]
    assert drain_ev["last_engine_reclaimed"] is True and drain_ev["aborted_calls"] == 1
    (down_ev,) = [f for e, f in events if e == DOWN_EVENT]
    assert down_ev["last_engine_reclaimed"] is True and down_ev["by"] == BY_EXTERNAL

    # Interrupted call plus new normal and fast-lane calls wait cleanly under wait_limit_s.
    _wait(lambda: pool.stats()["held_calls"] == 1)
    t_norm, out_norm = _in_thread(lambda: pool.generate_tokens_routed([[602, 1]], SAMPLING, affinity="t_norm"))
    _wait(lambda: pool.stats()["held_calls"] == 2)
    t_fast, out_fast = _in_thread(lambda: pool.generate_tokens_routed(
        [[603, 1]], SAMPLING, affinity="t_fast", fast_lane=True))
    _wait(lambda: pool.stats()["held_calls"] == 3)

    # Add a replacement engine: all waiting calls recover without loss, with fast-lane woken first.
    e_new = _DrainEngine("e_new")
    pool.add("e_new", e_new)
    for th in (t_inflight, t_norm, t_fast):
        th.join(10.0)
    for out in (out_inflight, out_norm, out_fast):
        assert "error" not in out
        assert out["value"].route.engine_id == "e_new" and out["value"].route.version == 7
    assert pool.stats()["fast_lane_wait_wakeups"] >= 1


def test_last_engine_reclaimed_raises_no_healthy_engine_after_wait_limit():
    clock = _Clock()
    engines = {"e0": _DrainEngine("e0"), "s1": _DrainEngine("s1")}
    pool = EnginePool(engines, probe_interval_s=None, health_failures=1,
                      wait_limit_s=2.0, poll_s=0.5, clock=clock, sleep=clock.sleep, threaded=False)
    pool.start(None, 0)
    pool.mark_down("e0", "already_gone")

    # s1 is now the last UP engine in the pool.
    report = pool.drain_engine("s1", mode=DRAIN_MODE_TURN_CUT, timeout_s=1.0)
    assert report.last_engine_reclaimed is True and report.drained_clean is True and report.aborted_calls == 0

    with pytest.raises(NoHealthyEngine, match="wait_limit_s 2"):
        pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="after_reclaim")
    assert clock.now == pytest.approx(2.0)


# ------------------------------------------------------------------ rolling switch, TurnSwitch & concurrency
def test_draining_engine_excluded_from_rolling_load_targets():
    engines = {f"e{i}": _DrainEngine(f"e{i}") for i in range(4)}
    pool = EnginePool(engines, probe_interval_s=None, health_failures=1)
    pool.start(None, 0)

    # Hold e3 in DRAINING before a rolling load starts.
    pool._affinity["hold_e3"] = "e3"
    e3_gate = threading.Event()
    engines["e3"].call_blocks[701] = e3_gate
    call_t, call_out = _in_thread(lambda: pool.generate_tokens_routed([[701, 1]], SAMPLING, affinity="hold_e3"))
    _wait(lambda: 701 in engines["e3"].call_entered)
    drain_t, drain_out = _in_thread(lambda: pool.drain_engine("e3", mode=DRAIN_MODE_TURN_CUT, timeout_s=5.0))
    _wait(lambda: pool.engine_states()["e3"]["state"] == DRAINING)

    report = pool.load(Path("r1"), 1, rolling=RollingConfig(max_concurrent_reloads=2))
    assert "e3" not in report.detail["targets"]
    assert all("e3" not in b["engines"] for b in report.detail["rolling"]["batch_details"])
    assert engines["e3"].recorded_loads == []
    assert [pool.engine_versions()[f"e{i}"] for i in range(3)] == [1, 1, 1]

    e3_gate.set()
    call_t.join(10.0)
    drain_t.join(10.0)
    assert "error" not in call_out and "error" not in drain_out
    assert call_out["value"].route.engine_id == "e3" and call_out["value"].route.version == 0
    assert drain_out["value"].drained_clean is True


def test_drain_during_active_rolling_switch_skips_drained_and_never_restores_switching_engine():
    engines = {f"e{i}": _DrainEngine(f"e{i}") for i in range(4)}
    pool = EnginePool(engines, probe_interval_s=None, health_failures=1)
    pool.start(None, 0)

    # Pause batch 1 (e0, e1) inside load.
    engines["e0"].load_gate = threading.Event()
    engines["e1"].load_gate = threading.Event()
    load_t, load_out = _in_thread(lambda: pool.load(
        Path("r1"), 1, rolling=RollingConfig(max_concurrent_reloads=2)))
    assert engines["e0"].load_started.wait(10.0) and engines["e1"].load_started.wait(10.0)
    assert pool.engine_states()["e0"]["state"] == SWITCHING

    # 1. Drain e2 (scheduled for batch 2) while batch 1 is switching -> skipped by batch 2.
    rep_e2 = pool.drain_engine("e2", mode=DRAIN_MODE_TURN_CUT, timeout_s=5.0)
    assert rep_e2.drained_clean is True and rep_e2.last_engine_reclaimed is False

    # 2. Drain e0 while e0 is mid-SWITCHING load -> when load finishes, e0 MUST stay DOWN (BY_EXTERNAL).
    rep_e0 = pool.drain_engine("e0", mode=DRAIN_MODE_TURN_CUT, timeout_s=5.0)
    assert rep_e0.drained_clean is True and rep_e0.already_down is False

    engines["e0"].load_gate.set()
    engines["e1"].load_gate.set()
    load_t.join(10.0)
    assert "error" not in load_out

    states = pool.engine_states()
    assert states["e0"]["state"] == DOWN and states["e0"]["down_by"] == BY_EXTERNAL
    assert states["e2"]["state"] == DOWN and states["e2"]["down_by"] == BY_EXTERNAL
    assert states["e1"]["state"] == UP and states["e3"]["state"] == UP
    assert engines["e2"].recorded_loads == []
    assert pool.engine_versions()["e1"] == 1 and pool.engine_versions()["e3"] == 1


def test_turn_switch_with_drain_timeout_and_fast_lane_zero_loss():
    engines = {"e0": _DrainEngine("e0"), "e1": _DrainEngine("e1"), "s2": _DrainEngine("s2")}
    pool = EnginePool(engines, probe_interval_s=None, health_failures=1, group_affinity=True)
    pool.start(None, 3)
    switch = TurnSwitch(pool, wait_s=5.0, rolling=RollingConfig(max_concurrent_reloads=1, affinity_wait_s=0.0))

    pool._affinity["t_fast"] = "s2"
    pool._affinity["t_norm"] = "s2"
    engines["s2"].call_blocks[801] = threading.Event()
    engines["s2"].call_blocks[802] = threading.Event()

    t_fast, out_fast = _in_thread(lambda: switch.generate_tokens_routed(
        [[801, 2]], SAMPLING, affinity="t_fast", group_key="g_hot", fast_lane=True))
    t_norm, out_norm = _in_thread(lambda: switch.generate_tokens_routed(
        [[802, 2]], SAMPLING, affinity="t_norm", group_key="g_hot"))
    _wait(lambda: 801 in engines["s2"].call_entered and 802 in engines["s2"].call_entered)

    # Reclaim s2 via turn_cut timeout: both calls fail over transparently inside EnginePool
    # without surfacing CallAborted to TurnSwitch, and healthy peers e0/e1 are untouched.
    report = pool.drain_engine("s2", mode=DRAIN_MODE_TURN_CUT, timeout_s=0.06)
    assert report.drained_clean is False and report.aborted_calls == 2
    assert engines["s2"].aborts >= 1 and engines["e0"].aborts == 0 and engines["e1"].aborts == 0

    t_fast.join(10.0)
    t_norm.join(10.0)
    assert "error" not in out_fast and "error" not in out_norm
    for out in (out_fast, out_norm):
        routed = out["value"]
        assert routed.route.engine_id in ("e0", "e1") and routed.route.attempts == 2
        comp = routed.completions[0][0]
        assert comp.weight_version == comp.final_weight_version == routed.route.version == 3
    assert switch.aborted_total == 0  # handled as EnginePool failover, not a TurnSwitch abort


def test_concurrent_drain_calls_on_same_engine_emit_once():
    engines = {"e0": _DrainEngine("e0"), "s1": _DrainEngine("s1")}
    pool = EnginePool(engines, probe_interval_s=None, health_failures=1)
    events: list[tuple[str, dict[str, Any]]] = []
    pool.on_event = lambda ev, **f: events.append((ev, f))
    pool.start(None, 0)

    pool._affinity["t0"] = "s1"
    gate = threading.Event()
    engines["s1"].call_blocks[901] = gate
    call_t, call_out = _in_thread(lambda: pool.generate_tokens_routed([[901, 1]], SAMPLING, affinity="t0"))
    _wait(lambda: 901 in engines["s1"].call_entered)

    d1_t, d1_out = _in_thread(lambda: pool.drain_engine("s1", mode=DRAIN_MODE_TURN_CUT, timeout_s=5.0))
    _wait(lambda: pool.engine_states()["s1"]["state"] == DRAINING)
    d2_t, d2_out = _in_thread(lambda: pool.drain_engine("s1", mode=DRAIN_MODE_TURN_CUT, timeout_s=5.0))
    time.sleep(0.03)
    gate.set()

    call_t.join(10.0)
    d1_t.join(10.0)
    d2_t.join(10.0)
    assert "error" not in call_out and "error" not in d1_out and "error" not in d2_out
    reports = [d1_out["value"], d2_out["value"]]
    assert sorted(r.already_down for r in reports) == [False, True]
    assert sum(1 for e, _ in events if e == DRAIN_EVENT) == 1
    assert pool.stats()["drained"] == 1
