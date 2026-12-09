"""Rolling staggered turn-boundary weight switches (C3 PR-1, CPU).

Covers:
* per-engine ``served_version``, ``SWITCHING`` state, ``version_span()``, and
  per-engine ``Route.version`` stamping without per-call engine RPCs;
* multi-batch rolling reload (4 engines in 2 batches of 2) with continuous
  service, local batch-only ``abort_generations``, trajectory affinity wait
  (prefix-cache hit), timeout/failure overflow, zero-wait new trajectories, and
  interruptible ``inter_batch_delay_s``;
* ``TurnSwitch`` delegation, ``routed.route.version`` completion stamping,
  ``rl_agentic_turn_switch`` rolling event details, ``PoolReleaseLoader``
  condemnation / fallback / early-stop invariants, and single-engine / default
  fallback to the synchronous gate;
* ``agentic.turn_rolling`` static parsing, validation, and rejection across
  ``agentic_round``, ``session_host``, and ``engine_sampler_entry``.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import pytest

from yeto.rl.adapters.sampler_engines.fake import FakeEngine
from yeto.rl.adapters.sampler_engines.vllm_agent import release_error
from yeto.rl.agentic import HarnessConfigError
from yeto.rl.engine import agentic_round as ar
from yeto.rl.engine import engine_sampler_entry as entry
from yeto.rl.engine import session_host as sh
from yeto.rl.engine.engine_pool import (
    DOWN,
    SWITCHING,
    UP,
    EnginePool,
    NoEngineToLoad,
    RollingConfig,
)
from yeto.rl.engine.host_loader import (
    ENGINES_FAILED,
    NO_ENGINE,
    REFUSED_BY_EVERY_ENGINE,
    HostEnginePool,
    PoolReleaseLoader,
    release_key,
)
from yeto.rl.engine.policy_release import PolicyRelease, ReleaseNotLoaded
from yeto.rl.engine.sampler_engine import EngineUnavailable, SamplerEngineError, SamplingParams
from yeto.rl.engine.turn_switch import SWITCH_EVENT, TurnSwitch

SAMPLING = SamplingParams(max_tokens=4)
PROMPT = [[1, 2, 3]]


def _wait(predicate, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out waiting for condition"
        time.sleep(0.002)


class _Clock:
    """Deterministic injected clock + sleep for non-threaded / timer tests."""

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


class _RollingEngine(FakeEngine):
    """Pool member with controllable call gates, load gates, abort tracking, and
    RPC-counting ``served_version()``."""

    pool_member = True
    reloads_in_place = True

    def __init__(self, name: str, *, can_abort: bool = True) -> None:
        super().__init__(token_reply=lambda prompt, i: [int(prompt[0]), 9], in_place=True)
        self.name = name
        self._lock = threading.Lock()
        self.call_blocks: dict[int, threading.Event] = {}
        self.call_entered: list[int] = []
        self.load_started = threading.Event()
        self.load_gate: threading.Event | None = None
        self.load_error: Exception | None = None
        self.load_errors_by_seq: dict[int, Exception] = {}
        self.recorded_loads: list[int] = []
        self.aborts = 0
        self._abort_epoch = 0
        self.version_reads = 0
        self.up = True
        if not can_abort:
            self.abort_generations = None  # type: ignore[assignment]

    def _alive(self) -> None:
        if not self.up:
            raise EngineUnavailable(f"{self.name}: down", status=0)

    def served_version(self) -> int | None:
        self.version_reads += 1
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
        seq = getattr(release, "seq", None)
        err = self.load_errors_by_seq.get(int(seq)) if seq is not None else None
        if err is None:
            err = self.load_error
        if err is not None:
            self._version = None
            raise err
        self.recorded_loads.append(int(version))
        return super().load(None, version)

    def generate_tokens(self, prompts, sampling, *, stop_token_ids=()):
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


def _release(seq: int, version: int | None = None) -> PolicyRelease:
    ver = seq if version is None else version
    return PolicyRelease(seq=seq, version=ver, policy_hash=f"h{seq}", path=f"r{seq}-v{ver}")


def _agent_422(reason: str, *, release_error_: bool) -> Exception:
    return release_error(
        {"error_kind": "not_loaded", "message": f"load: {reason}", "reason": reason,
         "fields": {}, "engine_touched": True, "release_error": release_error_,
         "engine_error": not release_error_},
        status=422,
        what="engine agent",
    )


def _in_thread(fn):
    out: dict[str, Any] = {}

    def run():
        try:
            out["value"] = fn()
        except BaseException as error:  # noqa: BLE001
            out["error"] = error

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, out


# ------------------------------------------------------------------ Task 1.1
def test_per_engine_version_ledger_and_version_span():
    engines = {f"e{i}": _RollingEngine(f"e{i}") for i in range(2)}
    pool = EnginePool(engines, probe_interval_s=None, health_failures=1)
    assert pool.version_span() == (None, None)
    assert pool.engine_versions() == {"e0": None, "e1": None}

    pool.start(None, 0)
    assert pool.version_span() == (0, 0)
    assert pool.engine_versions() == {"e0": 0, "e1": 0}
    for e in engines.values():
        e.version_reads = 0

    # Zero per-call served_version RPCs on member engines.
    r0 = pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="t0")
    assert r0.route.version == 0
    assert sum(e.version_reads for e in engines.values()) == 0

    # Add a third engine: starts at current version 0 and records served_version=0.
    e2 = _RollingEngine("e2")
    pool.add("e2", e2)
    assert pool.engine_versions()["e2"] == 0 and pool.version_span() == (0, 0)

    # Simulate mixed versions during a rolling window (e0 at v1, e1/e2 at v0) via on_batch pause.
    batch1_done = threading.Event()
    proceed_batch2 = threading.Event()

    def on_batch(info):
        if info["batch"] == 0:
            batch1_done.set()
            proceed_batch2.wait(15.0)

    loader_thread, load_out = _in_thread(
        lambda: pool.load(Path("r1"), 1, rolling=RollingConfig(max_concurrent_reloads=1), on_batch=on_batch))
    assert batch1_done.wait(10.0)
    assert pool.engine_versions() == {"e0": 1, "e1": 0, "e2": 0}
    assert pool.version_span() == (0, 1)
    assert pool.served_version() == 1

    # Route calls specifically to e0 (v1) and e1 (v0) via affinity.
    pool._affinity["on_e0"] = "e0"
    pool._affinity["on_e1"] = "e1"
    for e in engines.values():
        e.version_reads = 0
    res_new = pool.generate_tokens_routed([[10, 2]], SAMPLING, affinity="on_e0")
    res_old = pool.generate_tokens_routed([[11, 2]], SAMPLING, affinity="on_e1")
    assert res_new.route.engine_id == "e0" and res_new.route.version == 1
    assert res_old.route.engine_id == "e1" and res_old.route.version == 0
    assert sum(e.version_reads for e in engines.values()) == 0

    proceed_batch2.set()
    loader_thread.join(10.0)
    assert "error" not in load_out
    assert pool.version_span() == (1, 1)
    assert pool.engine_versions() == {"e0": 1, "e1": 1, "e2": 1}

    # Readmission updates served_version to pool's current target.
    pool.take_out("e1", "simulated failure")
    assert pool.engine_states()["e1"]["state"] == DOWN
    pool.load(Path("r2"), 2)
    assert pool.version_span() == (2, 2)
    pool.probe()
    assert pool.engine_states()["e1"]["state"] == UP
    assert pool.engine_versions()["e1"] == 2
    assert pool.version_span() == (2, 2)


# ------------------------------------------------------------------ Task 1.2 & 1.3
def test_four_engines_two_batches_rolling_zero_downtime_and_accurate_stamps():
    engines = {f"e{i}": _RollingEngine(f"e{i}") for i in range(4)}
    pool = EnginePool(engines, probe_interval_s=None, health_failures=1)
    pool.start(None, 0)
    events: list[tuple[str, dict[str, Any]]] = []
    rolling = RollingConfig(max_concurrent_reloads=2, inter_batch_delay_s=0.0, affinity_wait_s=5.0)
    switch = TurnSwitch(pool, wait_s=5.0, emit=lambda n, **f: events.append((n, f)), rolling=rolling)

    # Hold batch 1 (e0, e1) and batch 2 (e2, e3) inside load to inspect live routing.
    for i in range(4):
        engines[f"e{i}"].load_gate = threading.Event()

    sw_thread, sw_out = _in_thread(lambda: switch.switch(lambda: pool.load(Path("r1"), 1), seq=1))

    # Wait until batch 1 enters load while batch 2 stays UP.
    assert engines["e0"].load_started.wait(10.0) and engines["e1"].load_started.wait(10.0)
    assert not engines["e2"].load_started.is_set() and not engines["e3"].load_started.is_set()
    states = pool.engine_states()
    assert states["e0"]["state"] == SWITCHING and states["e1"]["state"] == SWITCHING
    assert states["e2"]["state"] == UP and states["e3"]["state"] == UP
    assert not switch.closed  # pool-wide gate is never closed during rolling switch
    assert pool.served_version() == 0  # no UP engine serves v1 yet

    # New trajectory calls during batch 1 switching skip SWITCHING engines with zero wait.
    routed_b1 = switch.generate_tokens_routed([[21, 2]], SAMPLING, affinity="new-during-b1")
    assert routed_b1.route.engine_id in ("e2", "e3")
    assert routed_b1.route.version == 0 and routed_b1.route.waited_s == 0.0
    comp_b1 = routed_b1.completions[0][0]
    assert comp_b1.weight_version == 0 and comp_b1.final_weight_version == 0

    # Release batch 1 -> e0, e1 come UP at v1, batch 2 (e2, e3) enters SWITCHING.
    engines["e0"].load_gate.set()
    engines["e1"].load_gate.set()
    assert engines["e2"].load_started.wait(10.0) and engines["e3"].load_started.wait(10.0)
    _wait(lambda: pool.engine_states()["e0"]["state"] == UP and pool.engine_states()["e1"]["state"] == UP)
    assert pool.engine_states()["e2"]["state"] == SWITCHING and pool.engine_states()["e3"]["state"] == SWITCHING
    assert pool.served_version() == 1

    # New trajectory during batch 2 switching routes immediately to e0/e1 at v1.
    routed_b2 = switch.generate_tokens_routed([[22, 2]], SAMPLING, affinity="new-during-b2")
    assert routed_b2.route.engine_id in ("e0", "e1")
    assert routed_b2.route.version == 1 and routed_b2.route.waited_s == 0.0
    comp_b2 = routed_b2.completions[0][0]
    assert comp_b2.weight_version == 1 and comp_b2.final_weight_version == 1

    # Release batch 2 -> switch finishes.
    engines["e2"].load_gate.set()
    engines["e3"].load_gate.set()
    sw_thread.join(10.0)
    assert "error" not in sw_out
    assert pool.version_span() == (1, 1)

    (ev,) = [f for n, f in events if n == SWITCH_EVENT]
    assert ev["loaded"] is True and ev["from_version"] == 0 and ev["to_version"] == 1
    assert ev["blocked_calls"] == 0
    r = ev["rolling"]
    assert r["batches"] == 2 and r["planned_batches"] == 2 and r["max_concurrent_reloads"] == 2
    assert len(r["per_batch_s"]) == 2
    assert [b["engines"] for b in r["batch_details"]] == [["e0", "e1"], ["e2", "e3"]]
    assert r["version_span"] == [0, 1]
    assert r["stopped_early"] is False


def test_local_batch_abort_does_not_interrupt_other_batches():
    engines = {f"e{i}": _RollingEngine(f"e{i}") for i in range(4)}
    pool = EnginePool(engines, probe_interval_s=None, health_failures=1)
    pool.start(None, 0)
    events: list[tuple[str, dict[str, Any]]] = []
    rolling = RollingConfig(max_concurrent_reloads=2, inter_batch_delay_s=0.0, affinity_wait_s=0.0)
    switch = TurnSwitch(pool, wait_s=0.05, emit=lambda n, **f: events.append((n, f)), rolling=rolling)

    # Pre-bind t_b1 to e0 (batch 1) and t_b2 to e2 (batch 2).
    pool._affinity["t_b1"] = "e0"
    pool._affinity["t_b2"] = "e2"

    # Block both calls inside their respective engines.
    engines["e0"].call_blocks[31] = threading.Event()  # never set: must be aborted by batch 1
    b2_release = threading.Event()
    engines["e2"].call_blocks[32] = b2_release

    c1_thread, c1_out = _in_thread(lambda: switch.generate_tokens_routed([[31, 2]], SAMPLING, affinity="t_b1"))
    c2_thread, c2_out = _in_thread(lambda: switch.generate_tokens_routed([[32, 2]], SAMPLING, affinity="t_b2"))
    _wait(lambda: 31 in engines["e0"].call_entered and 32 in engines["e2"].call_entered)

    # Hold batch 1's load briefly so we can verify e2 was NOT aborted while e0 WAS aborted.
    engines["e0"].load_gate = threading.Event()
    engines["e1"].load_gate = threading.Event()
    sw_thread, sw_out = _in_thread(lambda: switch.switch(lambda: pool.load(Path("r1"), 1), seq=1))

    assert engines["e0"].load_started.wait(10.0)
    assert engines["e0"].aborts >= 1
    assert engines["e2"].aborts == 0  # batch 2 was NOT touched by batch 1's local abort!
    assert pool.engine_states()["e2"]["state"] == UP

    # Let c2 finish cleanly on e2 at v0 BEFORE batch 2 starts switching!
    b2_release.set()
    c2_thread.join(10.0)
    assert "error" not in c2_out
    r2 = c2_out["value"]
    assert r2.route.engine_id == "e2" and r2.route.version == 0
    assert r2.completions[0][0].weight_version == 0 and r2.completions[0][0].final_weight_version == 0

    # Release batch 1 load -> switch completes and c1 (resent) finishes from a single clean version.
    engines["e0"].load_gate.set()
    engines["e1"].load_gate.set()
    sw_thread.join(10.0)
    c1_thread.join(10.0)
    assert "error" not in sw_out and "error" not in c1_out
    r1 = c1_out["value"]
    c1_comp = r1.completions[0][0]
    assert c1_comp.weight_version == c1_comp.final_weight_version == r1.route.version
    assert switch.aborted_total == 1 and switch.resent_total >= 1
    (ev,) = [f for n, f in events if n == SWITCH_EVENT]
    assert ev["aborted_calls"] == 1 and ev["resent_prompt_tokens"] == 2


def test_affinity_wait_hits_original_engine_without_migration():
    engines = {"e0": _RollingEngine("e0"), "e1": _RollingEngine("e1")}
    pool = EnginePool(engines, probe_interval_s=None, health_failures=1)
    pool.start(None, 0)
    events: list[tuple[str, dict[str, Any]]] = []
    rolling = RollingConfig(max_concurrent_reloads=1, affinity_wait_s=5.0)
    switch = TurnSwitch(pool, wait_s=5.0, emit=lambda n, **f: events.append((n, f)), rolling=rolling)

    # First turn binds t0 to e0.
    first = switch.generate_tokens_routed([[41, 2]], SAMPLING, affinity="t0")
    assert first.route.engine_id == "e0" and first.route.version == 0

    engines["e0"].load_gate = threading.Event()
    sw_thread, sw_out = _in_thread(lambda: switch.switch(lambda: pool.load(Path("r1"), 1), seq=1))
    assert engines["e0"].load_started.wait(10.0)
    assert pool.engine_states()["e0"]["state"] == SWITCHING

    # Second turn of t0 arrives while e0 is SWITCHING; it should wait for e0.
    turn2_thread, turn2_out = _in_thread(lambda: switch.generate_tokens_routed([[42, 2]], SAMPLING, affinity="t0"))
    _wait(lambda: pool.stats()["rolling_affinity_waits"] == 1)
    time.sleep(0.03)
    assert turn2_thread.is_alive()  # waiting on e0, not spilled to e1
    assert engines["e1"].call_entered == []

    # Release e0 -> t0 hits e0 on v1 with migrated=False (prefix cache preserved!).
    engines["e0"].load_gate.set()
    turn2_thread.join(10.0)
    sw_thread.join(10.0)
    assert "error" not in sw_out and "error" not in turn2_out
    res = turn2_out["value"]
    assert res.route.engine_id == "e0" and res.route.migrated is False and res.route.version == 1
    assert res.route.waited_s > 0.0
    assert res.completions[0][0].weight_version == 1 and res.completions[0][0].final_weight_version == 1
    (ev,) = [f for n, f in events if n == SWITCH_EVENT]
    assert ev["rolling"]["affinity_waits"] == 1 and ev["rolling"]["affinity_overflows"] == 0


def test_affinity_wait_timeout_overflows_to_healthy_peer():
    engines = {"e0": _RollingEngine("e0"), "e1": _RollingEngine("e1")}
    pool = EnginePool(engines, probe_interval_s=None, health_failures=1)
    pool.start(None, 0)
    events: list[tuple[str, dict[str, Any]]] = []
    rolling = RollingConfig(max_concurrent_reloads=1, affinity_wait_s=0.06)
    switch = TurnSwitch(pool, wait_s=5.0, emit=lambda n, **f: events.append((n, f)), rolling=rolling)

    first = switch.generate_tokens_routed([[51, 2]], SAMPLING, affinity="t0")
    assert first.route.engine_id == "e0"

    engines["e0"].load_gate = threading.Event()
    sw_thread, sw_out = _in_thread(lambda: switch.switch(lambda: pool.load(Path("r1"), 1), seq=1))
    assert engines["e0"].load_started.wait(10.0)

    # e0 stays SWITCHING longer than affinity_wait_s -> t0 overflows to e1 (still on v0).
    turn2 = switch.generate_tokens_routed([[52, 2]], SAMPLING, affinity="t0")
    assert turn2.route.engine_id == "e1" and turn2.route.migrated is True and turn2.route.version == 0
    assert turn2.route.waited_s >= 0.05
    assert turn2.completions[0][0].weight_version == 0 and turn2.completions[0][0].final_weight_version == 0

    engines["e0"].load_gate.set()
    sw_thread.join(10.0)
    assert "error" not in sw_out
    (ev,) = [f for n, f in events if n == SWITCH_EVENT]
    assert ev["rolling"]["affinity_waits"] == 1 and ev["rolling"]["affinity_overflows"] == 1


def test_affinity_wait_overflows_immediately_when_switching_engine_fails():
    engines = {"e0": _RollingEngine("e0"), "e1": _RollingEngine("e1")}
    pool = EnginePool(engines, probe_interval_s=None, health_failures=1)
    pool.start(None, 0)
    rolling = RollingConfig(max_concurrent_reloads=1, affinity_wait_s=10.0)
    switch = TurnSwitch(pool, wait_s=5.0, rolling=rolling)

    assert switch.generate_tokens_routed([[61, 2]], SAMPLING, affinity="t0").route.engine_id == "e0"

    engines["e0"].load_gate = threading.Event()
    engines["e0"].load_error = EngineUnavailable("e0 crashed during load", status=0)
    sw_thread, sw_out = _in_thread(lambda: switch.switch(lambda: pool.load(Path("r1"), 1), seq=1))
    assert engines["e0"].load_started.wait(10.0)

    turn2_thread, turn2_out = _in_thread(lambda: switch.generate_tokens_routed([[62, 2]], SAMPLING, affinity="t0"))
    _wait(lambda: pool.stats()["rolling_affinity_waits"] == 1)

    t0 = time.monotonic()
    engines["e0"].load_gate.set()  # e0 immediately fails and goes DOWN
    turn2_thread.join(10.0)
    sw_thread.join(10.0)
    assert time.monotonic() - t0 < 2.0  # did NOT wait 10 s
    assert "error" not in sw_out and "error" not in turn2_out
    res = turn2_out["value"]
    assert res.route.engine_id == "e1" and res.route.migrated is True
    assert pool.stats()["rolling_affinity_overflows"] == 1


def test_affinity_wait_zero_overflows_without_waiting():
    engines = {"e0": _RollingEngine("e0"), "e1": _RollingEngine("e1")}
    pool = EnginePool(engines, probe_interval_s=None, health_failures=1)
    pool.start(None, 0)
    rolling = RollingConfig(max_concurrent_reloads=1, affinity_wait_s=0.0)
    switch = TurnSwitch(pool, wait_s=5.0, rolling=rolling)

    assert switch.generate_tokens_routed([[71, 2]], SAMPLING, affinity="t0").route.engine_id == "e0"

    engines["e0"].load_gate = threading.Event()
    sw_thread, sw_out = _in_thread(lambda: switch.switch(lambda: pool.load(Path("r1"), 1), seq=1))
    assert engines["e0"].load_started.wait(10.0)

    turn2 = switch.generate_tokens_routed([[72, 2]], SAMPLING, affinity="t0")
    assert turn2.route.engine_id == "e1" and turn2.route.migrated is True and turn2.route.waited_s == 0.0
    assert pool.stats()["rolling_affinity_waits"] == 0 and pool.stats()["rolling_affinity_overflows"] == 1

    engines["e0"].load_gate.set()
    sw_thread.join(10.0)
    assert "error" not in sw_out


def test_inter_batch_delay_staggers_batches_and_is_interruptible():
    clock = _Clock()
    engines = {f"e{i}": _RollingEngine(f"e{i}") for i in range(4)}
    pool = EnginePool(engines, probe_interval_s=None, health_failures=1, clock=clock, sleep=clock.sleep,
                      threaded=False)
    pool.start(None, 0)
    batch_times: list[float] = []

    report = pool.load(
        Path("r1"),
        1,
        rolling=RollingConfig(max_concurrent_reloads=2, inter_batch_delay_s=5.0),
        on_batch=lambda _info: batch_times.append(clock()),
    )
    assert len(batch_times) == 2 and batch_times[1] - batch_times[0] == pytest.approx(5.0)
    assert report.detail["rolling"]["inter_batch_delay_s"] == 5.0
    assert report.detail["rolling"]["batches"] == 2 and report.detail["rolling"]["stopped_early"] is False

    # Interrupt during inter_batch_delay_s: batch 1 keeps v2, batch 2 stays on v1.
    stop_flag = [False]
    clock2 = _Clock(on_sleep=lambda now: stop_flag.__setitem__(0, now >= 1.0))
    pool._clock = clock2
    pool._sleep = clock2.sleep
    report2 = pool.load(
        Path("r2"),
        2,
        rolling=RollingConfig(max_concurrent_reloads=2, inter_batch_delay_s=5.0),
        should_stop=lambda: stop_flag[0],
    )
    assert report2.detail["rolling"]["stopped_early"] is True
    assert report2.detail["rolling"]["batches"] == 1 and report2.detail["rolling"]["planned_batches"] == 2
    assert pool.engine_versions() == {"e0": 2, "e1": 2, "e2": 1, "e3": 1}
    assert pool.version_span() == (1, 2)


# ------------------------------------------------------------------ Task 1.3: TurnSwitch + PoolReleaseLoader
def test_disabled_rolling_and_single_engine_fallback_preserve_sync_behavior():
    # 1. rolling=None on 4 engines -> standard sync gate, no "rolling" field in event.
    engines = {f"e{i}": _RollingEngine(f"e{i}") for i in range(4)}
    pool = EnginePool(engines, probe_interval_s=None, health_failures=1)
    pool.start(None, 0)
    events: list[tuple[str, dict[str, Any]]] = []
    switch = TurnSwitch(pool, wait_s=5.0, emit=lambda n, **f: events.append((n, f)))
    saw_closed = []

    def load_sync():
        saw_closed.append(switch.closed)
        return pool.load(Path("r1"), 1)

    switch.switch(load_sync, seq=1)
    assert saw_closed == [True]
    (ev,) = [f for n, f in events if n == SWITCH_EVENT]
    assert "rolling" not in ev and ev["to_version"] == 1

    # 2. rolling enabled with max_concurrent_reloads=2, but only 1 healthy engine -> sync fallback.
    single = EnginePool({"e0": _RollingEngine("e0")}, probe_interval_s=None, health_failures=1)
    single.start(None, 0)
    events2: list[tuple[str, dict[str, Any]]] = []
    switch2 = TurnSwitch(single, wait_s=5.0, emit=lambda n, **f: events2.append((n, f)),
                         rolling=RollingConfig(max_concurrent_reloads=2))
    saw_closed2 = []

    def load_single():
        saw_closed2.append(switch2.closed)
        return single.load(Path("r1"), 1)

    switch2.switch(load_single, seq=1)
    assert saw_closed2 == [True]
    (ev2,) = [f for n, f in events2 if n == SWITCH_EVENT]
    assert "rolling" not in ev2 and ev2["to_version"] == 1


def test_pool_release_loader_partial_batch_failure_continues_and_does_not_condemn():
    clock = _Clock()
    engines = {f"e{i}": _RollingEngine(f"e{i}") for i in range(4)}
    pool = HostEnginePool(engines, probe_interval_s=None, health_failures=1,
                          clock=clock, sleep=clock.sleep, threaded=False)
    pool.start(None, 0)
    rolling = RollingConfig(max_concurrent_reloads=2)
    events: list[tuple[str, dict[str, Any]]] = []
    emit = lambda n, **f: events.append((n, f))  # noqa: E731
    loader = PoolReleaseLoader(pool, emit, rolling=rolling)
    loader.started = True
    switch = TurnSwitch(pool, wait_s=5.0, emit=emit, rolling=rolling)

    # e0 fails with release_error=True in batch 1; e1, e2, e3 succeed.
    rel1 = _release(1, 1)
    engines["e0"].load_errors_by_seq[1] = _agent_422("check_failed:fixed_prompt", release_error_=True)
    switch.switch(lambda: loader(rel1), seq=1)

    assert pool.engine_states()["e0"]["state"] == DOWN
    assert [pool.engine_states()[f"e{i}"]["state"] for i in (1, 2, 3)] == [UP, UP, UP]
    assert pool.engine_versions()["e1"] == 1 and pool.engine_versions()["e2"] == 1 and pool.engine_versions()["e3"] == 1
    assert loader.failures == 0 and not pool.hold.is_condemned(release_key(rel1))
    assert loader.loaded_fields()["engines_loaded"] == ["e1", "e2", "e3"]
    assert "e0" in loader.loaded_fields()["engines_failed"]
    (sw_ev,) = [f for n, f in events if n == SWITCH_EVENT]
    assert sw_ev["loaded"] is True and sw_ev["rolling"]["batches"] == 2
    assert sw_ev["rolling"]["batch_details"][0]["failed"] == ["e0"]
    assert sw_ev["rolling"]["batch_details"][1]["loaded"] == ["e2", "e3"]

    # e0 recovers on probe and attaches to v1.
    engines["e0"].load_errors_by_seq.clear()
    pool.probe()
    assert pool.engine_states()["e0"]["state"] == UP and pool.engine_versions()["e0"] == 1


def test_pool_release_loader_all_batches_refuse_condemns_and_preserves_old_version():
    clock = _Clock()
    engines = {"e0": _RollingEngine("e0"), "e1": _RollingEngine("e1")}
    pool = HostEnginePool(engines, probe_interval_s=None, health_failures=1,
                          clock=clock, sleep=clock.sleep, threaded=False)
    pool.start(None, 0)
    rolling = RollingConfig(max_concurrent_reloads=1)
    events: list[tuple[str, dict[str, Any]]] = []
    emit = lambda n, **f: events.append((n, f))  # noqa: E731
    loader = PoolReleaseLoader(pool, emit, rolling=rolling)
    loader.started = True
    switch = TurnSwitch(pool, wait_s=5.0, emit=emit, rolling=rolling)

    rel1 = _release(1, 1)
    for eng in engines.values():
        eng.load_errors_by_seq[1] = _agent_422("check_failed:bad_weights", release_error_=True)

    with pytest.raises(ReleaseNotLoaded) as exc:
        switch.switch(lambda: loader(rel1), seq=1)
    assert exc.value.reason == REFUSED_BY_EVERY_ENGINE
    assert pool.hold.is_condemned(release_key(rel1))
    assert loader.failures == 1
    assert pool.target() == (None, 0) and pool.served_version() == 0
    (sw_ev,) = [f for n, f in events if n == SWITCH_EVENT]
    assert sw_ev["loaded"] is False and sw_ev["to_version"] == 0 and sw_ev["rolling"]["batches"] == 2

    # Readmission brings both engines back on fallback v0, not condemned v1.
    for eng in engines.values():
        eng.load_errors_by_seq.clear()
        eng.recorded_loads.clear()
    pool.probe()
    assert pool.engine_versions() == {"e0": 0, "e1": 0}
    assert all(1 not in e.recorded_loads for e in engines.values())
    # Subsequent attempt on the condemned release is rejected without dispatching.
    for eng in engines.values():
        eng.recorded_loads.clear()
    with pytest.raises(ReleaseNotLoaded) as exc2:
        loader(rel1)
    assert exc2.value.reason == REFUSED_BY_EVERY_ENGINE
    assert exc2.value.fields["dispatched"] is False
    assert all(e.recorded_loads == [] for e in engines.values())


def test_pool_release_loader_mixed_batch_failure_does_not_condemn():
    clock = _Clock()
    engines = {"e0": _RollingEngine("e0"), "e1": _RollingEngine("e1")}
    pool = HostEnginePool(engines, probe_interval_s=None, health_failures=1,
                          clock=clock, sleep=clock.sleep, threaded=False)
    pool.start(None, 0)
    rolling = RollingConfig(max_concurrent_reloads=1)
    events: list[tuple[str, dict[str, Any]]] = []
    loader = PoolReleaseLoader(pool, lambda n, **f: events.append((n, f)), rolling=rolling)
    loader.started = True

    rel1 = _release(1, 1)
    engines["e0"].load_errors_by_seq[1] = _agent_422("check_failed:bad_weights", release_error_=True)
    engines["e1"].load_errors_by_seq[1] = _agent_422("check_failed:server_gone", release_error_=False)

    with pytest.raises(ReleaseNotLoaded) as exc:
        loader(rel1)
    assert exc.value.reason == ENGINES_FAILED
    assert not pool.hold.is_condemned(release_key(rel1))
    assert loader.failures == 0
    assert pool.target() == (None, 0) and pool.served_version() == 0


def test_pool_release_loader_early_stop_after_batch1_failure_preserves_batch2_old_version():
    clock = _Clock()
    engines = {"e0": _RollingEngine("e0"), "e1": _RollingEngine("e1")}
    pool = HostEnginePool(engines, probe_interval_s=None, health_failures=1,
                          clock=clock, sleep=clock.sleep, threaded=False)
    pool.start(None, 0)
    stop_flag = [False]
    rolling = RollingConfig(max_concurrent_reloads=1)
    events: list[tuple[str, dict[str, Any]]] = []
    emit = lambda n, **f: events.append((n, f))  # noqa: E731
    loader = PoolReleaseLoader(pool, emit, rolling=rolling, should_stop=lambda: stop_flag[0])
    loader.started = True

    def failing_e0_load(release, version):
        stop_flag[0] = True  # stop arrives before batch 2 starts
        raise EngineUnavailable("e0 network drop", status=0)

    engines["e0"].load = failing_e0_load  # type: ignore[method-assign]
    rel1 = _release(1, 1)

    with pytest.raises(ReleaseNotLoaded) as exc:
        loader(rel1)
    assert exc.value.reason == NO_ENGINE
    assert not pool.hold.is_condemned(release_key(rel1))
    # e1 was never touched and retains its true old version v0; pool target rolled back to v0.
    assert pool.engine_states()["e1"]["state"] == UP
    assert pool.engine_versions()["e1"] == 0
    assert pool.target() == (None, 0) and pool.served_version() == 0
    assert pool.version_span() == (0, 0)


def test_cross_version_trajectory_preserves_min_and_max_versions():
    engines = {"e0": _RollingEngine("e0"), "e1": _RollingEngine("e1")}
    pool = EnginePool(engines, probe_interval_s=None, health_failures=1)
    pool.start(None, 0)
    rolling = RollingConfig(max_concurrent_reloads=1, affinity_wait_s=0.0)
    switch = TurnSwitch(pool, wait_s=5.0, rolling=rolling)

    # Turn 1 runs on e0 at v0.
    t1 = switch.generate_tokens_routed([[81, 2]], SAMPLING, affinity="traj-x")
    assert t1.route.engine_id == "e0" and t1.completions[0][0].weight_version == 0

    # Batch 1 switches e0 to v1; pause batch 2 (e1 stays at v0).
    engines["e1"].load_gate = threading.Event()
    sw_thread, sw_out = _in_thread(lambda: switch.switch(lambda: pool.load(Path("r1"), 1), seq=1))
    assert engines["e1"].load_started.wait(10.0)
    _wait(lambda: pool.engine_states()["e0"]["state"] == UP)

    # Turn 2 of traj-x runs on e0 at v1.
    t2 = switch.generate_tokens_routed([[82, 2]], SAMPLING, affinity="traj-x")
    assert t2.route.engine_id == "e0" and t2.route.version == 1
    assert t2.completions[0][0].weight_version == 1 and t2.completions[0][0].final_weight_version == 1

    seen_versions = [t1.completions[0][0].weight_version, t2.completions[0][0].weight_version]
    assert min(seen_versions) == 0 and max(seen_versions) == 1

    engines["e1"].load_gate.set()
    sw_thread.join(10.0)
    assert "error" not in sw_out


def test_direct_load_all_batches_failed_raises_no_engine_to_load_with_fallback():
    clock = _Clock()
    engines = {"e0": _RollingEngine("e0"), "e1": _RollingEngine("e1")}
    pool = EnginePool(engines, probe_interval_s=None, health_failures=1,
                      clock=clock, sleep=clock.sleep, threaded=False)
    pool.start(None, 0)
    for eng in engines.values():
        eng.load_error = SamplerEngineError("load boom")
    with pytest.raises(NoEngineToLoad) as exc:
        pool.load(Path("r1"), 1, fallback=(None, 0), rolling=RollingConfig(max_concurrent_reloads=1))
    assert exc.value.targets == ("e0", "e1")
    assert pool.target() == (None, 0) and pool.served_version() == 0


# ------------------------------------------------------------------ Task 1.4: Config parsing & static checks
def _base_turn_spec(**agentic_extra: Any) -> dict[str, Any]:
    return {
        "sampler_id": "s0",
        "num_rollouts": 1,
        "max_backlog_groups": 2,
        "max_prompt_tokens": 1024,
        "event_tape": "/tmp/events.jsonl",
        "store": "/tmp/store",
        "sampling": {"max_tokens": 16, "n": 2},
        "prompts": {"path": "/tmp/prompts.jsonl", "input_key": "prompt", "groups_per_round": 1,
                    "format": "agentic"},
        "engine": {"adapter": "vllm-server", "server": {"in_place_reload": True}},
        "agentic": {
            "weight_switch": "turn",
            "turn_max_tokens": 128,
            "max_in_flight": 4,
            "max_response_len": 256,
            "template": "kimi-k31",
            "task_defaults": {"provider": "remote-docker"},
            **agentic_extra,
        },
    }


def test_turn_rolling_settings_defaults_and_valid_configs():
    assert ar.turn_rolling_settings(_base_turn_spec()) is None
    assert ar.turn_rolling_settings(_base_turn_spec(turn_rolling=None)) is None
    assert ar.turn_rolling_settings(_base_turn_spec(turn_rolling=False)) is None

    cfg = ar.turn_rolling_settings(_base_turn_spec(turn_rolling={"max_concurrent_reloads": 2}))
    assert cfg == RollingConfig(max_concurrent_reloads=2, inter_batch_delay_s=0.0, affinity_wait_s=15.0)

    cfg2 = ar.turn_rolling_settings(_base_turn_spec(
        turn_rolling={"max_concurrent_reloads": 3, "inter_batch_delay_s": 2.5, "affinity_wait_s": 0}))
    assert cfg2 == RollingConfig(max_concurrent_reloads=3, inter_batch_delay_s=2.5, affinity_wait_s=0.0)


@pytest.mark.parametrize("weight_switch", ["auto", "drain", "live"])
def test_turn_rolling_rejected_when_weight_switch_not_turn(weight_switch):
    spec = _base_turn_spec(weight_switch=weight_switch, turn_rolling={"max_concurrent_reloads": 2})
    with pytest.raises(HarnessConfigError, match="requires agentic.weight_switch 'turn'"):
        ar.turn_rolling_settings(spec)
    with pytest.raises(HarnessConfigError, match="requires agentic.weight_switch 'turn'"):
        ar.turn_settings(spec)
    # Disabled (null/false) is still accepted on non-turn specs.
    assert ar.turn_rolling_settings(_base_turn_spec(weight_switch=weight_switch, turn_rolling=False)) is None
    assert ar.turn_rolling_settings(_base_turn_spec(weight_switch=weight_switch, turn_rolling=None)) is None


@pytest.mark.parametrize("bad_rolling,match", [
    (True, "must be an object, false, or null"),
    ("yes", "must be an object, false, or null"),
    (2, "must be an object, false, or null"),
    ({"max_concurrent_reloads": 2, "extra": 1}, "unknown keys"),
    ({}, "max_concurrent_reloads must be an integer >= 1"),
    ({"max_concurrent_reloads": 0}, "max_concurrent_reloads must be an integer >= 1"),
    ({"max_concurrent_reloads": -2}, "max_concurrent_reloads must be an integer >= 1"),
    ({"max_concurrent_reloads": True}, "max_concurrent_reloads must be an integer >= 1"),
    ({"max_concurrent_reloads": 1.5}, "max_concurrent_reloads must be an integer >= 1"),
    ({"max_concurrent_reloads": 2, "inter_batch_delay_s": -0.5}, "inter_batch_delay_s"),
    ({"max_concurrent_reloads": 2, "inter_batch_delay_s": True}, "inter_batch_delay_s"),
    ({"max_concurrent_reloads": 2, "inter_batch_delay_s": float("inf")}, "inter_batch_delay_s"),
    ({"max_concurrent_reloads": 2, "inter_batch_delay_s": float("nan")}, "inter_batch_delay_s"),
    ({"max_concurrent_reloads": 2, "affinity_wait_s": -1}, "affinity_wait_s"),
    ({"max_concurrent_reloads": 2, "affinity_wait_s": False}, "affinity_wait_s"),
    ({"max_concurrent_reloads": 2, "affinity_wait_s": float("inf")}, "affinity_wait_s"),
])
def test_turn_rolling_settings_rejects_bad_values(bad_rolling, match):
    spec = _base_turn_spec(turn_rolling=bad_rolling)
    with pytest.raises(HarnessConfigError, match=match):
        ar.turn_rolling_settings(spec)
    with pytest.raises(HarnessConfigError, match=match):
        ar.turn_settings(spec)


def test_static_checks_reject_bad_turn_rolling_in_entry_and_session_host():
    # engine_sampler_entry.check_spec_static rejects non-turn or malformed turn_rolling
    bad_entry = _base_turn_spec(weight_switch="drain", turn_rolling={"max_concurrent_reloads": 2})
    with pytest.raises(entry.SamplerSpecError, match="turn_rolling"):
        entry.check_spec_static(bad_entry)

    valid_entry = _base_turn_spec(turn_rolling={"max_concurrent_reloads": 2, "inter_batch_delay_s": 1.0})
    entry.check_spec_static(valid_entry)

    # session_host.check_session_host_static rejects bad turn_rolling
    sh_spec = _base_turn_spec(weight_switch="drain", turn_rolling={"max_concurrent_reloads": 2})
    sh_spec["agentic"]["envs"] = {"hosts": [{"name": "h0", "docker_host": "ssh://h0"}]}
    sh_spec["session_host"] = {
        "host": "h0",
        "proxy_listen": "127.0.0.1:18080",
        "tokenizer": "/srv/tok",
        "engines": {
            "static": [{"id": "e0", "vllm": "http://127.0.0.1:31000", "agent": "http://127.0.0.1:32000"}],
            "agent_secret": {"env": "YETO_TEST_SECRET"},
        },
    }
    with pytest.raises(sh.SessionHostError, match="turn_rolling"):
        sh.check_session_host_static(sh_spec)

    sh_spec["agentic"]["weight_switch"] = "turn"
    assert sh.check_session_host_static(sh_spec) is not None


def test_round_factory_wires_turn_rolling_into_turn_switch(tmp_path, monkeypatch):
    from yeto.rl.harness import chat_templates, harbor
    from yeto.rl.harness.gateway import proxy as proxy_mod
    from yeto.rl.harness.gateway import recorder as recorder_mod

    seen: dict[str, Any] = {}

    class _Proxy:
        def __init__(self, engine, *a, **kw):
            seen["engine"] = engine

    monkeypatch.setattr(proxy_mod, "RecordsProxy", _Proxy)
    monkeypatch.setattr(recorder_mod, "ProxyTokenRecorder", lambda *a, **k: object())
    monkeypatch.setattr(chat_templates.ChatTemplate, "load", classmethod(lambda cls, *a, **k: object()))
    monkeypatch.setattr(harbor, "HarborHarness", lambda *a, **k: object())
    monkeypatch.setattr(harbor.HarborSettings, "from_env",
                        classmethod(lambda cls: harbor.HarborSettings(tasks_dir=Path("tasks"))))

    engine = _RollingEngine("e0")
    engine.start(None, 0)
    spec = {
        "sampling": {"n": 2},
        "base_dir": str(tmp_path),
        "engine": {"adapter": "fake", "kwargs": {}},
        "agentic": {
            "template": "chatml",
            "turn_max_tokens": 64,
            "max_in_flight": 2,
            "max_response_len": 128,
            "weight_switch": "turn",
            "turn_wait_s": 9,
            "turn_rolling": {"max_concurrent_reloads": 2, "inter_batch_delay_s": 1.5, "affinity_wait_s": 12.0},
        },
    }
    ar.round_factory(spec, engine, {})
    assert isinstance(seen["engine"], TurnSwitch)
    assert seen["engine"].wait_s == 9.0
    assert seen["engine"].rolling == RollingConfig(
        max_concurrent_reloads=2, inter_batch_delay_s=1.5, affinity_wait_s=12.0)

    # Without turn_rolling: rolling is None (default off).
    spec["agentic"].pop("turn_rolling")
    ar.round_factory(spec, engine, {})
    assert isinstance(seen["engine"], TurnSwitch)
    assert seen["engine"].rolling is None

