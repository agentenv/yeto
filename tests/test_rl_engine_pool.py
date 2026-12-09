"""The engine pool: trajectory affinity, taking engines out, resending a call in
flight as a whole on another engine, telling a failing request from a failing
engine, health probes and readmission on the current release, waiting for an
engine and the wait limit, and the turn switch's abort. Fake engines; the waits
run on an injected clock / sleep (no real sleep)."""
from __future__ import annotations

import threading
import time

import pytest

from yeto.rl.adapters.sampler_engines.fake import FakeEngine, fake_identity
from yeto.rl.engine.engine_pool import (
    CallAborted,
    CallForgotten,
    EnginePool,
    NoEngineToLoad,
    NoHealthyEngine,
    PoolStopped,
    Route,
)
from yeto.rl.engine.sampler_engine import EngineUnavailable, SamplerEngineError, SamplingParams

SAMPLING = SamplingParams(max_tokens=4)
PROMPT = [[1, 2, 3]]


class _Engine(FakeEngine):
    """A fake pool member that answers with its own token (``mark``), fails on
    demand (``faults``: exceptions raised by the next calls), blocks on ``gate``, has
    a health switch (``up``) and an ``on_start`` hook."""

    pool_member = True

    def __init__(self, mark, **kw):
        super().__init__(token_reply=lambda prompt, i: [mark, mark], **kw)
        self.mark, self.faults, self.up = mark, [], True
        self.gate: threading.Event | None = None
        self.entered = threading.Event()
        self.calls = 0
        self.starts: list[tuple] = []
        self.on_start = None
        self._lock = threading.Lock()

    def start(self, release_dir, version):
        self.starts.append((release_dir, version))
        if self.on_start is not None:
            self.on_start(release_dir, version)
        return super().start(release_dir, version)

    def generate_tokens(self, prompts, sampling, *, stop_token_ids=()):
        with self._lock:
            self.calls += 1
        self.entered.set()
        if self.gate is not None:
            assert self.gate.wait(10)
        with self._lock:
            fault = self.faults.pop(0) if self.faults else None
        if fault is not None:
            raise fault
        return super().generate_tokens(prompts, sampling, stop_token_ids=stop_token_ids)

    def healthy(self):
        return self.up

    def check_health(self):
        if not self.up:
            raise EngineUnavailable("health: no answer")


class _Clock:
    def __init__(self, on_sleep=None):
        self.now, self.on_sleep, self.slept = 0.0, on_sleep, []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        assert seconds > 0
        self.slept.append(seconds)
        self.now += seconds
        if self.on_sleep:
            self.on_sleep(self.now)


def _pool(*marks, clock=None, start=True, engine_cls=None, **kw):
    engines = {f"e{m}": (engine_cls or _Engine)(m) for m in marks}
    clock = clock or _Clock()
    kw.setdefault("probe_interval_s", None)
    pool = EnginePool(engines, clock=clock, sleep=clock.sleep, **kw)
    if start:
        pool.start(None, 5)
    return pool, engines


def _tokens(result):
    return result.completions[0][0].token_ids


def _in_thread(fn):
    out = {}

    def run():
        try:
            out["value"] = fn()
        except BaseException as error:  # noqa: BLE001 - handed to the test
            out["error"] = error

    thread = threading.Thread(target=run)
    thread.start()
    return thread, out


# ------------------------------------------------------------------ affinity
def test_a_trajectory_stays_on_its_engine_even_when_another_is_less_busy():
    pool, engines = _pool(1, 2)
    first = pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="t1")
    assert first.route.engine_id == "e1" and _tokens(first) == (1, 1)
    # a call of another trajectory in flight on e1 sends t2 to the idle e2
    engines["e1"].gate = threading.Event()
    busy, _ = _in_thread(lambda: pool.generate_tokens(PROMPT, SAMPLING, affinity="t1"))
    assert engines["e1"].entered.wait(10)
    assert pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="t2").route.engine_id == "e2"
    engines["e1"].gate.set()
    busy.join(10)
    # both idle again: t2 keeps e2 (its prefix cache) though e1 comes first in the order
    again = pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="t2")
    assert again.route == Route(engine_id="e2", identity=engines["e2"].identity, version=5)
    stats = pool.stats()
    assert stats["affinity_hits"] == 2 and stats["migrations"] == 0 and stats["calls"] == 4
    assert pool.last_route("t2").engine_id == "e2" and pool.last_route("t9") is None
    # without an affinity: the least busy engine, nothing remembered
    assert pool.generate_tokens(PROMPT, SAMPLING) == [list(engines["e1"].generate_tokens(PROMPT, SAMPLING)[0])]


# ------------------------------------------------------------------ membership
def test_only_declared_pool_members_are_taken():
    with pytest.raises(SamplerEngineError, match="does not declare pool_member"):
        EnginePool({"a": FakeEngine()})
    with pytest.raises(SamplerEngineError, match="does not declare pool_member"):
        EnginePool({"a": _Engine(1)}).add("b", FakeEngine())


def test_engines_of_one_pool_must_be_one_source():
    with pytest.raises(SamplerEngineError, match="identity"):
        EnginePool({"a": _Engine(1), "b": _Engine(2, identity=fake_identity("amd"))})
    with pytest.raises(SamplerEngineError, match="max_model_len"):
        EnginePool({"a": _Engine(1), "b": _Engine(2, max_model_len=8192)})
    with pytest.raises(SamplerEngineError, match="top_logprobs_num"):
        EnginePool({"a": _Engine(1)}).add("b", _Engine(2, top_logprobs_num=4))
    pool = EnginePool({"a": _Engine(1, max_model_len=8192)})
    assert pool.max_model_len == 8192 and pool.identity == FakeEngine().identity


class _Release:
    """A release object (e.g. a PolicyRelease) the engines take as is."""

    def __fspath__(self):
        return "/remote/releases/v3"


def test_the_release_is_handed_to_the_engines_as_given():
    release = _Release()
    pool, engines = _pool(1, 2, start=False)
    seen = []
    engines["e1"].load = lambda r, v: seen.append(r) or FakeEngine.load(engines["e1"], r, v)
    pool.start(release, 3)
    pool.load(release, 4)
    assert engines["e1"].starts == [(release, 3)] and seen == [release]
    assert pool._current == (release, 4)


# ------------------------------------------------------------------ taking engines out
def test_an_engine_marked_down_moves_its_trajectories_and_stays_out_until_marked_up():
    pool, engines = _pool(1, 2)
    assert pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="t1").route.engine_id == "e1"
    pool.mark_down("e1", "node reclaimed")
    moved = pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="t1")
    assert moved.route.engine_id == "e2" and moved.route.migrated and _tokens(moved) == (2, 2)
    assert pool.migrations == 1 and pool.stats()["marked_down"] == 1
    assert pool.probe() == {"e1": "down", "e2": "up"}  # healthy again, but the lifecycle manager took it out
    pool.mark_up("e1")
    assert pool.engine_states()["e1"]["state"] == "up"
    with pytest.raises(SamplerEngineError, match="no engine 'e9'"):
        pool.mark_up("e9")


def test_failed_health_checks_in_a_row_take_an_engine_out_and_it_comes_back_on_the_release():
    pool, engines = _pool(1, 2, health_failures=3)
    pool.load("/remote/releases/v6", 6)
    engines["e1"].up = False
    assert pool.probe()["e1"] == "up" and pool.probe()["e1"] == "up"
    assert pool.probe()["e1"] == "down"
    assert pool.engine_states()["e1"]["down_by"] == "health"
    engines["e1"].up = True
    assert pool.probe()["e1"] == "up"
    assert engines["e1"].starts[-1] == ("/remote/releases/v6", 6) and engines["e1"].served_version() == 6
    assert pool.stats()["readmitted"] == 1


def test_an_engine_that_stops_serving_goes_down_at_the_next_probe():
    pool, engines = _pool(1, 2, health_failures=3)
    engines["e1"]._version = None  # an attached adapter that saw its server restart detaches
    assert pool.probe()["e1"] == "down" and pool.engine_states()["e1"]["down_by"] == "health"
    assert pool.probe()["e1"] == "up" and engines["e1"].starts[-1] == (None, 5)


def test_a_failed_load_takes_the_engine_out_and_the_others_serve_the_release():
    pool, engines = _pool(1, 2)
    engines["e1"].fail_load = "disk full"
    report = pool.load("/remote/releases/v6", 6)
    assert "error" in report.detail["engines"]["e1"] and pool.engine_states()["e1"]["down_by"] == "load"
    assert pool.served_version() == 6
    route = pool.generate_tokens_routed(PROMPT, SAMPLING).route
    assert route.engine_id == "e2" and route.version == 6
    engines["e2"].fail_load = "disk full"
    with pytest.raises(SamplerEngineError, match="no engine served the load of v7"):
        pool.load("/remote/releases/v7", 7)


# ------------------------------------------------------------------ readmission vs a load (review item 1)
def test_a_load_while_an_engine_is_brought_back_is_applied_before_it_serves():
    pool, engines = _pool(1, 2)
    pool.mark_down("e2", "x")
    pool._entries["e2"].down_by = "health"  # down on its own: the probes bring it back
    calls = []

    def load_meanwhile(release, version):
        if not calls:
            calls.append(version)
            pool.load("/remote/releases/v6", 6)  # comes while e2 attaches on v5: only e1 is up

    engines["e2"].on_start = load_meanwhile
    assert pool.probe()["e2"] == "up"
    assert engines["e2"].starts == [(None, 5), (None, 5), ("/remote/releases/v6", 6)]
    assert engines["e2"].served_version() == 6 and pool.served_version() == 6


def test_an_engine_added_while_a_load_runs_attaches_on_the_new_release():
    pool, engines = _pool(1)
    new = _Engine(9)
    new.on_start = lambda release, version: version == 5 and pool.load("/remote/releases/v6", 6)
    pool.add("e9", new)
    assert new.starts == [(None, 5), ("/remote/releases/v6", 6)] and new.served_version() == 6
    assert pool.served_version() == 6


def test_a_load_with_no_engine_up_does_not_wait_and_the_engine_coming_back_attaches_to_it():
    """No engine up: the load raises NoEngineToLoad at once (it never waits for the
    readmission, so a turn switch's gate opens again), the release stays the target,
    the readmission in flight attaches to it before the engine is put back, and its
    first answer is at the new version."""
    pool, engines = _pool(1, start=False, wait_limit_s=60.0, poll_s=0.01)
    pool._sleep = None  # wait on the pool's condition (the readmission runs on a thread)
    pool.start(None, 5)
    pool.mark_down("e1", "x")
    pool._entries["e1"].down_by = "health"
    gate, attaching = threading.Event(), threading.Event()

    def slow(release, version):
        attaching.set()
        assert gate.wait(10)

    engines["e1"].on_start = slow
    prober, _ = _in_thread(pool.probe)
    assert attaching.wait(10)
    began = time.monotonic()
    with pytest.raises(NoEngineToLoad, match="no engine up for the load of v6"):
        pool.load("/remote/releases/v6", 6)
    assert time.monotonic() - began < 1.0 and pool.served_version() == 6
    assert pool.target() == ("/remote/releases/v6", 6)
    engines["e1"].on_start = None
    gate.set()
    prober.join(10)
    assert engines["e1"].starts[-1] == ("/remote/releases/v6", 6) and pool.up_ids() == ["e1"]
    assert pool.generate_tokens_routed(PROMPT, SAMPLING).route.version == 6


def test_a_load_every_engine_up_fails_raises_no_engine_to_load_at_once():
    pool, engines = _pool(1, 2, wait_limit_s=900.0)
    for engine in engines.values():
        engine.on_start = None
    calls = []
    for name, engine in engines.items():
        def fail(release, version, name=name):
            calls.append(name)
            raise EngineUnavailable(f"{name}: no answer", status=0)
        engine.load = fail
    with pytest.raises(NoEngineToLoad, match="no engine served the load of v6"):
        pool.load("/remote/releases/v6", 6)
    assert sorted(calls) == ["e1", "e2"] and pool.up_ids() == [] and pool.target()[1] == 6
    assert {s["down_by"] for s in pool.engine_states().values()} == {"load"}


def test_the_public_membership_and_target_interface():
    pool, engines = _pool(1, 2)
    assert pool.up_ids() == ["e1", "e2"] and pool.member("e2") is engines["e2"] and pool.member("x") is None
    assert pool.members() == {"e1": engines["e1"], "e2": engines["e2"]}
    assert pool.target() == (None, 5)
    pool.take_out("e1", "its files are not on the node's disk")
    assert pool.up_ids() == ["e2"] and pool.engine_states()["e1"]["down_by"] == "load"
    pool.probe()  # a take-out comes back through the probes, unlike mark_down
    assert pool.up_ids() == ["e1", "e2"] and engines["e1"].starts[-1] == (None, 5)
    pool.retarget(("/remote/releases/v4", 4))
    assert pool.served_version() == 4 and pool.target() == ("/remote/releases/v4", 4)


def test_a_load_with_a_fallback_that_no_engine_serves_leaves_the_pool_on_the_fallback():
    pool, engines = _pool(1, 2, wait_limit_s=900.0)
    for name, engine in engines.items():
        def fail(release, version, name=name):
            raise EngineUnavailable(f"{name}: no answer", status=0)
        engine.load = fail
    with pytest.raises(NoEngineToLoad):
        pool.load("/remote/releases/v6", 6, fallback=(None, 5))
    assert pool.target() == (None, 5) and pool.served_version() == 5 and pool.up_ids() == []
    pool.probe()  # the engines come back on the fallback, never on v6
    assert pool.up_ids() == ["e1", "e2"] and {e.starts[-1] for e in engines.values()} == {(None, 5)}
    pool.mark_down("e1", "x")
    pool.mark_down("e2", "x")
    with pytest.raises(NoEngineToLoad, match="attach to the fallback"):
        pool.load("/remote/releases/v7", 7, fallback=(None, 5))
    assert pool.target() == (None, 5)


def test_a_load_with_a_fallback_stands_when_an_engine_attached_it_meanwhile():
    """Every engine up failed the load, but one brought back during it attached the
    release: the load stands and the fallback is not used."""
    pool, engines = _pool(1, 2, wait_limit_s=900.0)
    pool.mark_down("e2", "x")
    pool._entries["e2"].down_by = "health"

    def fail(release, version):
        pool.probe()  # e2 is readmitted while e1's load runs: it attaches the load's release
        raise EngineUnavailable("e1: no answer", status=0)

    engines["e1"].load = fail
    report = pool.load("/remote/releases/v6", 6, fallback=(None, 5))
    assert report.detail["engines"] == {"e2": {"attached_on_return": True}}
    assert pool.target() == ("/remote/releases/v6", 6) and engines["e2"].starts[-1] == ("/remote/releases/v6", 6)


def test_a_call_whose_affinity_was_forgotten_before_it_was_sent_gives_up_at_once_with_no_engine_up():
    clock = _Clock()
    pool, engines = _pool(1, clock=clock, wait_limit_s=900.0, poll_s=1.0)
    pool.mark_down("e1", "replaced")
    pool.forget("traj-a/rec0")
    with pytest.raises(CallForgotten):
        pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="traj-a/rec0")
    assert clock.now == 0.0
    # a sidecar call (no affinity) still waits for an engine as before
    with pytest.raises(NoHealthyEngine):
        pool.generate_tokens_routed(PROMPT, SAMPLING)
    assert clock.now >= 900.0


def test_a_fallback_load_with_no_engine_up_does_not_move_the_generation():
    pool, engines = _pool(1, wait_limit_s=900.0)
    pool.mark_down("e1", "x")
    before = pool._generation
    with pytest.raises(NoEngineToLoad) as error:
        pool.load("/remote/releases/v6", 6, fallback=(None, 5))
    assert pool._generation == before and pool.target() == (None, 5) and error.value.targets == ()


def test_a_call_waiting_for_an_engine_gives_up_when_its_affinity_is_forgotten():
    clock = _Clock()
    pool, engines = _pool(1, clock=clock, wait_limit_s=900.0, poll_s=1.0)
    pool.mark_down("e1", "replaced")
    clock.on_sleep = lambda now: pool.forget("traj-a/rec0") if now >= 3.0 else None
    with pytest.raises(CallForgotten, match="traj-a/rec0"):
        pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="traj-a/rec0")
    assert clock.now < 10.0 and engines["e1"].calls == 0


# ------------------------------------------------------------------ failed calls
def test_a_call_whose_engine_lost_its_connection_is_sent_again_elsewhere_as_a_whole():
    pool, engines = _pool(1, 2)
    engines["e1"].faults = [EngineUnavailable("connection reset", status=0)]
    engines["e1"].up = False
    result = pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="t1")
    assert _tokens(result) == (2, 2) and result.route.engine_id == "e2" and result.route.attempts == 2
    assert pool.resends == 1 and pool.engine_states()["e1"]["down_by"] == "call"
    # t1 was never served before: the failed attempt on e1 served nothing, no migration
    assert not result.route.migrated and pool.migrations == 0


def test_5xx_on_an_unhealthy_engine_counts_towards_taking_it_out():
    pool, engines = _pool(1, 2, health_failures=2)
    engines["e1"].up = False
    engines["e1"].faults = [EngineUnavailable("HTTP 503", status=503)]
    assert _tokens(pool.generate_tokens_routed(PROMPT, SAMPLING)) == (2, 2)
    assert pool.engine_states()["e1"] == {"state": "up", "down_by": None, "down_reason": None,
                                          "inflight": 0, "failures": 1}
    engines["e1"].faults = [EngineUnavailable("HTTP 500", status=500)]
    pool.generate_tokens_routed(PROMPT, SAMPLING)
    assert pool.engine_states()["e1"]["state"] == "down" and pool.resends == 2


def test_a_request_every_engine_fails_with_5xx_takes_no_engine_down():
    """Post-Dispatch HTTP 500 on a healthy engine is raised immediately without
    replaying onto other healthy engines or taking any engine down."""
    pool, engines = _pool(1, 2, health_failures=1, request_retries=2)
    for engine in engines.values():
        engine.faults = [EngineUnavailable("HTTP 500: poison", status=500)] * 5
    with pytest.raises(EngineUnavailable, match="poison"):
        pool.generate_tokens(PROMPT, SAMPLING)
    assert engines["e1"].calls == 1 and engines["e2"].calls == 0  # Post-Dispatch: no cross-engine replay
    stats = pool.stats()
    assert (stats["request_failures"], stats["post_dispatch_failures"], stats["resends"],
            stats["marked_down"]) == (1, 1, 0, 0)
    assert all(s["state"] == "up" and s["failures"] == 0 for s in pool.engine_states().values())
    for engine in engines.values():
        engine.faults = []
    assert _tokens(pool.generate_tokens_routed(PROMPT, SAMPLING)) in ((1, 1), (2, 2))


def test_a_timeout_on_a_healthy_engine_is_the_requests_failure():
    """Post-Dispatch ReadTimeout on a healthy engine is not replayed across engines;
    Pre-Dispatch ConnectTimeout (non_delivery=True) still retries on another healthy engine."""
    pool, engines = _pool(1, 2, request_retries=1)
    engines["e1"].faults = [EngineUnavailable("ReadTimeout after request_timeout_s", status=0, non_delivery=False)]
    with pytest.raises(EngineUnavailable, match="ReadTimeout"):
        pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="t1")
    assert engines["e1"].calls == 1 and engines["e2"].calls == 0
    assert pool.engine_states()["e1"]["state"] == "up"
    stats = pool.stats()
    assert stats["request_failures"] == 1 and stats["post_dispatch_failures"] == 1 and pool.resends == 0

    # Pre-Dispatch ConnectTimeout on healthy e1 replays onto e2
    engines["e1"].faults = [EngineUnavailable("ConnectTimeout", status=0, non_delivery=True)]
    result = pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="t2")
    assert result.route.engine_id == "e2" and pool.engine_states()["e1"]["state"] == "up"
    stats = pool.stats()
    assert stats["request_failures"] == 2 and stats["post_dispatch_failures"] == 1 and pool.resends == 0


# ------------------------------------------------------------------ 4-quadrant non-delivery matrix (PR-3)
def test_non_delivery_quadrant1_healthy_pre_dispatch_replays_up_to_request_retries():
    # Single transient Pre-Dispatch failure on healthy e1 replays onto e2 without marking e1 down
    for err in (
        EngineUnavailable("ConnectError: tunnel blip", status=0, non_delivery=True),
        EngineUnavailable("HTTP 503: pre-dispatch proxy rejection", status=503, non_delivery=True),
    ):
        pool, engines = _pool(1, 2, health_failures=1, request_retries=2)
        engines["e1"].faults = [err]
        result = pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="t1")
        assert result.route.engine_id == "e2" and result.route.attempts == 2
        assert engines["e1"].calls == 1 and engines["e2"].calls == 1
        assert all(s["state"] == "up" and s["failures"] == 0 for s in pool.engine_states().values())
        stats = pool.stats()
        assert (stats["request_failures"], stats["post_dispatch_failures"], stats["resends"],
                stats["marked_down"]) == (1, 0, 0, 0)

    # Exhausting request_retries on repeated Pre-Dispatch failures raises after 1 + request_retries tries
    pool, engines = _pool(1, 2, health_failures=1, request_retries=2)
    for engine in engines.values():
        engine.faults = [EngineUnavailable("ConnectError: refused", status=0, non_delivery=True)] * 5
    with pytest.raises(EngineUnavailable, match="refused"):
        pool.generate_tokens(PROMPT, SAMPLING)
    assert engines["e1"].calls + engines["e2"].calls == 3
    stats = pool.stats()
    assert (stats["request_failures"], stats["post_dispatch_failures"], stats["resends"],
            stats["marked_down"]) == (3, 0, 0, 0)
    assert all(s["state"] == "up" and s["failures"] == 0 for s in pool.engine_states().values())


@pytest.mark.parametrize("error", [
    EngineUnavailable("HTTP 500: oom", status=500, non_delivery=False),
    EngineUnavailable("HTTP 502: bad gateway", status=502),
    EngineUnavailable("HTTP 503: engine overloaded", status=503),
    EngineUnavailable("ReadTimeout", status=0, non_delivery=False),
    EngineUnavailable("RemoteProtocolError", status=0),
])
def test_non_delivery_quadrant2_healthy_post_dispatch_raises_at_once_without_replay(error):
    pool, engines = _pool(1, 2, 3, health_failures=1, request_retries=2)
    events: list[tuple[str, dict]] = []
    pool.on_event = lambda event, **f: events.append((event, f))
    engines["e1"].faults = [error]
    with pytest.raises(EngineUnavailable) as caught:
        pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="long-262k")
    assert caught.value is error
    assert engines["e1"].calls == 1 and engines["e2"].calls == 0 and engines["e3"].calls == 0
    assert all(s["state"] == "up" and s["failures"] == 0 for s in pool.engine_states().values())
    stats = pool.stats()
    assert (stats["request_failures"], stats["post_dispatch_failures"], stats["resends"],
            stats["marked_down"]) == (1, 1, 0, 0)
    pool.emit_stats()
    (stats_event,) = [f for e, f in events if e == "rl_engine_pool_stats"]
    assert stats_event["post_dispatch_failures"] == 1 and stats_event["request_failures"] == 1
    for key in ("calls", "affinity_hits", "migrations", "resends", "request_failures",
                "post_dispatch_failures", "aborted", "waits", "wait_s", "wait_max_s",
                "held_calls", "held_max_s", "marked_down", "readmitted", "engines_up", "engines"):
        assert key in stats_event


def test_non_delivery_quadrant3_crashed_engine_post_dispatch_triggers_failover_migration():
    """Engine exits mid-generation (exit 137 -> connection reset, non_delivery=False)
    and fails health check: marked DOWN, emits rl_engine_pool_down, and migrates via max_resends."""
    pool, engines = _pool(1, 2, health_failures=1, request_retries=0, max_resends=4)
    events: list[tuple[str, dict]] = []
    pool.on_event = lambda event, **f: events.append((event, f))
    # First turn establishes affinity on e1
    first = pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="traj-crash")
    assert first.route.engine_id == "e1" and not first.route.migrated
    # Second turn: e1 crashes mid-request (Post-Dispatch connection reset + health fails)
    engines["e1"].faults = [EngineUnavailable("RemoteProtocolError: peer died (exit 137)", status=0, non_delivery=False)]
    engines["e1"].up = False
    second = pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="traj-crash")
    assert second.route.engine_id == "e2" and second.route.migrated and second.route.attempts == 2
    assert _tokens(second) == (2, 2)
    assert pool.engine_states()["e1"]["state"] == "down" and pool.engine_states()["e1"]["down_by"] == "call"
    (down,) = [f for e, f in events if e == "rl_engine_pool_down"]
    assert down["engine_id"] == "e1" and down["by"] == "call" and down["call_affinity"] == "traj-crash"
    stats = pool.stats()
    assert (stats["resends"], stats["migrations"], stats["request_failures"],
            stats["post_dispatch_failures"], stats["marked_down"]) == (1, 1, 0, 0, 1)


def test_non_delivery_quadrant4_mid_call_mark_down_and_epoch_change_migrate():
    # (a) mark_down while call is in flight voids the attempt and migrates onto e2
    pool, engines = _pool(1, 2, request_retries=0)
    assert pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="traj-md").route.engine_id == "e1"
    engines["e1"].gate = threading.Event()
    engines["e1"].entered.clear()
    caller, out = _in_thread(lambda: pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="traj-md"))
    assert engines["e1"].entered.wait(10)
    pool.mark_down("e1", "operator drained node")
    caller.join(10)
    engines["e1"].gate.set()
    assert out["value"].route.engine_id == "e2" and out["value"].route.migrated
    assert pool.stats()["resends"] == 1 and pool.stats()["post_dispatch_failures"] == 0

    # (b) mark_down happened just as the call returned a Post-Dispatch 500 (epoch changed -> _engine_at_fault True)
    pool2, engines2 = _pool(1, 2, request_retries=0, threaded=False)
    assert pool2.generate_tokens_routed(PROMPT, SAMPLING, affinity="traj-epoch").route.engine_id == "e1"
    orig_gen = engines2["e1"].generate_tokens

    def fail_after_mark_down(prompts, sampling, *, stop_token_ids=()):
        pool2.mark_down("e1", "reclaimed mid-call")
        raise EngineUnavailable("HTTP 500: server shutting down", status=500, non_delivery=False)

    engines2["e1"].generate_tokens = fail_after_mark_down
    res = pool2.generate_tokens_routed(PROMPT, SAMPLING, affinity="traj-epoch")
    engines2["e1"].generate_tokens = orig_gen
    assert res.route.engine_id == "e2" and res.route.migrated and res.route.attempts == 2
    stats2 = pool2.stats()
    assert stats2["resends"] == 1 and stats2["migrations"] == 1 and stats2["post_dispatch_failures"] == 0


def test_a_call_in_flight_on_an_engine_taken_out_returns_the_other_engines_answer_only():
    pool, engines = _pool(1, 2)
    engines["e1"].gate = threading.Event()
    caller, out = _in_thread(lambda: pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="t1"))
    assert engines["e1"].entered.wait(10)
    pool.mark_down("e1", "node replaced")
    caller.join(10)
    assert not caller.is_alive()
    assert _tokens(out["value"]) == (2, 2) and out["value"].route.engine_id == "e2"
    assert out["value"].route.attempts == 2
    engines["e1"].gate.set()  # its late answer is dropped
    assert pool.resends == 1 and pool.engine_states()["e1"]["inflight"] == 0


def test_a_request_the_engine_refuses_is_raised_without_a_resend():
    pool, engines = _pool(1, 2)
    engines["e1"].faults = [SamplerEngineError("HTTP 400: prompt longer than max_model_len")]
    with pytest.raises(SamplerEngineError, match="HTTP 400"):
        pool.generate_tokens(PROMPT, SAMPLING)
    assert pool.resends == 0 and engines["e2"].calls == 0 and pool.engine_states()["e1"]["state"] == "up"


def test_resends_are_bounded():
    pool, engines = _pool(1, 2, max_resends=3, health_failures=100)
    for engine in engines.values():
        engine.up = False
        engine.faults = [EngineUnavailable("HTTP 502", status=502)] * 10
    with pytest.raises(EngineUnavailable, match="failed on 4 attempts"):
        pool.generate_tokens(PROMPT, SAMPLING)
    assert engines["e1"].calls + engines["e2"].calls == 4 and pool.resends == 3


# ------------------------------------------------------------------ background probes (review item 3)
def test_the_background_probe_brings_an_engine_back_while_another_serves_and_stops_on_stop():
    engines = {"e1": _Engine(1), "e2": _Engine(2)}
    pool = EnginePool(engines, probe_interval_s=0.001, health_failures=2)
    back = threading.Event()
    pool.start(None, 5)
    engines["e2"].up = False
    pool.mark_down("e2", "x")
    pool._entries["e2"].down_by = "call"
    engines["e2"].on_start = lambda release, version: back.set()
    engines["e2"].up = True
    assert back.wait(10)
    # an engine up that keeps failing its health check goes down without any call
    engines["e1"].up = False
    for _ in range(1000):
        if pool.engine_states()["e1"]["state"] == "down" and pool.engine_states()["e2"]["state"] == "up":
            break
        threading.Event().wait(0.005)
    states = pool.engine_states()
    assert states["e1"]["down_by"] == "health" and states["e2"]["state"] == "up"
    prober = pool._prober
    pool.stop()
    assert pool._prober is None and not prober.is_alive()


# ------------------------------------------------------------------ no engine up
def test_without_an_engine_the_call_waits_and_continues_once_one_answers_again():
    clock = _Clock()
    pool, engines = _pool(1, clock=clock, poll_s=5.0)

    def tick(now):  # what the background probe thread does, on the test's clock
        engines["e1"].up = now >= 30
        pool.probe()

    clock.on_sleep = tick
    pool.load("/remote/releases/v6", 6)
    engines["e1"].up = False
    engines["e1"].faults = [EngineUnavailable("connection refused", status=0)]
    result = pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="t1")
    assert _tokens(result) == (1, 1) and result.route.waited_s == 30.0 and result.route.version == 6
    assert engines["e1"].starts[-1][1] == 6  # attached again on the current release before it serves
    stats = pool.stats()
    assert stats["waits"] == 1 and stats["wait_s"] == 30.0 and stats["resends"] == 1
    assert clock.slept == [5.0] * 6


def test_a_replacement_engine_added_while_calls_wait_serves_them():
    holder = {}
    clock = _Clock(on_sleep=lambda now: now >= 600 and "e9" not in pool.engine_states()
                   and pool.add("e9", holder["new"]))
    pool, engines = _pool(1, clock=clock)
    holder["new"] = _Engine(9)
    pool.mark_down("e1", "node reclaimed")
    result = pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="t1")
    assert result.route.engine_id == "e9" and result.route.waited_s == 600.0
    assert holder["new"].starts == [(None, 5)]


def test_past_the_wait_limit_the_call_ends_as_an_infra_failure():
    clock = _Clock()
    pool, engines = _pool(1, clock=clock, wait_limit_s=900.0, poll_s=60.0)
    pool.mark_down("e1", "node reclaimed")
    with pytest.raises(NoHealthyEngine, match="no engine up after waiting 900 s") as caught:
        pool.generate_tokens(PROMPT, SAMPLING, affinity="t1")
    assert isinstance(caught.value, SamplerEngineError) and clock.now == 900.0
    stats = pool.stats()
    assert stats["waits"] == 1 and stats["wait_s"] == 900.0 and engines["e1"].calls == 0


def test_the_up_that_ends_an_outage_says_how_long_it_held_the_calls():
    """The engine that comes back writes, in its ``rl_engine_pool_up``, the calls it
    released and the oldest one's wait (the outage, as the calls saw it); the stats
    keep the longest wait of one call and the calls held now."""
    clock = _Clock()
    pool, engines = _pool(1, clock=clock, poll_s=5.0, health_failures=1)
    events: list[tuple[str, dict]] = []
    pool.on_event = lambda event, **f: events.append((event, f))
    seen: list[dict] = []

    def tick(now):  # the background probe, on the test's clock
        seen.append(pool.stats())
        engines["e1"].up = now >= 30
        pool.probe()

    clock.on_sleep = tick
    engines["e1"].up = False
    pool.probe()  # e1 down (health)
    assert pool.stats()["held_calls"] == 0
    result = pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="t1")
    assert result.route.waited_s == 30.0
    (up,) = [f for e, f in events if e == "rl_engine_pool_up"]
    assert (up["engine_id"], up["how"], up["held_calls"], up["held_max_s"]) == ("e1", "readmitted", 1, 30.0)
    assert (seen[0]["held_calls"], seen[0]["held_max_s"]) == (1, 5.0)  # the outage, live in the stats
    stats = pool.stats()
    assert (stats["waits"], stats["wait_s"], stats["wait_max_s"]) == (1, 30.0, 30.0)
    assert (stats["held_calls"], stats["held_max_s"]) == (0, 0.0)
    pool.emit_stats()
    assert events[-1][0] == "rl_engine_pool_stats" and events[-1][1]["wait_max_s"] == 30.0
    assert events[-1][1]["held_calls"] == 0


def test_an_engine_added_or_marked_up_names_the_calls_it_released_and_an_up_with_none_says_zero():
    holder = {}
    clock = _Clock(on_sleep=lambda now: now >= 600 and "e9" not in pool.engine_states()
                   and pool.add("e9", holder["new"]))
    pool, engines = _pool(1, clock=clock)
    events: list[tuple[str, dict]] = []
    pool.on_event = lambda event, **f: events.append((event, f))
    holder["new"] = _Engine(9)
    pool.mark_down("e1", "node reclaimed")
    assert pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="t1").route.waited_s == 600.0
    (up,) = [f for e, f in events if e == "rl_engine_pool_up"]
    assert (up["engine_id"], up["how"], up["held_calls"], up["held_max_s"]) == ("e9", "start", 1, 600.0)
    pool.mark_up("e1")  # no call waits now
    assert (events[-1][1]["how"], events[-1][1]["held_calls"], events[-1][1]["held_max_s"]) == ("marked_up", 0, 0.0)


def test_a_call_that_stops_waiting_without_an_engine_is_no_longer_held():
    clock = _Clock()
    pool, _engines = _pool(1, clock=clock, wait_limit_s=900.0, poll_s=60.0)
    pool.mark_down("e1", "node reclaimed")
    with pytest.raises(NoHealthyEngine):
        pool.generate_tokens(PROMPT, SAMPLING, affinity="t1")
    stats = pool.stats()
    assert (stats["wait_max_s"], stats["held_calls"]) == (900.0, 0)
    clock.on_sleep = lambda now: pool.forget("t2") if now >= 1000.0 else None
    with pytest.raises(CallForgotten):
        pool.generate_tokens(PROMPT, SAMPLING, affinity="t2")
    assert pool.stats()["held_calls"] == 0 and pool._held == {}


def test_a_call_with_no_engine_ends_at_once_when_the_owner_stops_and_a_served_call_is_untouched():
    """``stop_waiting`` (a session host stopped by a signal): a call that finds no
    engine up ends as at the wait limit, within one poll, instead of waiting it out."""
    clock = _Clock()
    pool, engines = _pool(1, 2, clock=clock, wait_limit_s=900.0, poll_s=5.0)
    stopping = [False]
    pool.stop_waiting = lambda: stopping[0]
    assert pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="t0").route.engine_id == "e1"
    stopping[0] = True
    assert _tokens(pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="t1")) in ((1, 1), (2, 2))
    pool.mark_down("e1", "reclaimed")
    pool.mark_down("e2", "reclaimed")
    stopping[0] = False
    clock.on_sleep = lambda now: stopping.__setitem__(0, now >= 10.0)
    with pytest.raises(NoHealthyEngine, match="the pool's owner stops"):
        pool.generate_tokens(PROMPT, SAMPLING, affinity="t2")
    assert clock.now == 10.0
    stats = pool.stats()
    assert (stats["wait_max_s"], stats["held_calls"]) == (10.0, 0)
    with pytest.raises(NoHealthyEngine, match="the pool's owner stops"):  # stopped: no wait at all
        pool.generate_tokens(PROMPT, SAMPLING, affinity="t3")
    assert clock.now == 10.0


def test_a_waiting_call_does_not_attach_engines_itself():
    clock = _Clock()
    pool, engines = _pool(1, clock=clock, wait_limit_s=30.0, poll_s=10.0)
    pool.mark_down("e1", "x")
    pool._entries["e1"].down_by = "health"
    with pytest.raises(NoHealthyEngine):
        pool.generate_tokens(PROMPT, SAMPLING)
    assert engines["e1"].starts == [(None, 5)] and clock.now == 30.0  # on time; no start in the caller


# ------------------------------------------------------------------ concurrency
def test_counters_under_concurrent_calls():
    pool, engines = _pool(1, 2, health_failures=10_000)
    engines["e1"].up = False  # every failure on e1 is the engine's: resent to e2
    engines["e1"].faults = [EngineUnavailable("HTTP 503", status=503)] * 1000
    barrier = threading.Barrier(40)
    routes, errors = [], []

    def worker(i):
        barrier.wait(10)
        try:
            routes.append(pool.generate_tokens_routed(PROMPT, SAMPLING, affinity=f"t{i}").route)
        except Exception as error:  # noqa: BLE001
            errors.append(error)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(40)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert not errors and len(routes) == 40 and all(r.engine_id == "e2" for r in routes)
    stats = pool.stats()
    assert stats["calls"] == 40 and engines["e2"].calls == 40
    assert stats["resends"] == engines["e1"].calls == sum(r.attempts - 1 for r in routes)
    assert stats["migrations"] == 0  # first calls of their trajectories: nothing served them before
    assert stats["affinity_hits"] == 0 and stats["request_failures"] == 0
    assert all(s["inflight"] == 0 for s in pool.engine_states().values())


# ------------------------------------------------------------------ the port
def test_served_version_is_the_pools_release_also_while_every_engine_is_out():
    pool, engines = _pool(1, 2, start=False)
    assert pool.served_version() is None  # never started
    pool.start(None, 5)
    assert pool.served_version() == 5
    pool.load("/remote/releases/v6", 6)
    assert pool.served_version() == 6
    pool.mark_down("e1", "reclaimed")
    pool.mark_down("e2", "reclaimed")
    assert pool.served_version() == 6  # what a waiting call will be answered at


def test_a_call_that_waits_through_a_readmission_is_answered_at_the_served_version():
    clock = _Clock()
    pool, engines = _pool(1, clock=clock, poll_s=5.0)
    pool.load("/remote/releases/v3", 3)
    pool.mark_down("e1", "x")
    pool._entries["e1"].down_by = "health"
    versions = []

    def tick(now):
        versions.append(pool.served_version())
        pool.probe()

    clock.on_sleep = tick
    before = pool.served_version()
    result = pool.generate_tokens_routed(PROMPT, SAMPLING)
    assert before == 3 and versions == [3] and result.route.version == 3 == pool.served_version()


# ------------------------------------------------------------------ one operation per engine (review item 2)
def test_a_load_on_an_engine_that_reattaches_is_not_taken_out_by_the_probe_and_ends_up():
    pool, engines = _pool(1, health_failures=1)
    seen = {}

    def reattaching_load(release, version):  # AttachedServer.load of a detached adapter: start, no version meanwhile
        engines["e1"]._version = None
        seen["probe"] = pool.probe()  # the probe thread runs meanwhile
        seen["starts"] = len(engines["e1"].starts)
        return FakeEngine.load(engines["e1"], release, version)

    engines["e1"].load = reattaching_load
    pool.load("/remote/releases/v6", 6)
    assert seen["probe"] == {"e1": "up"} and seen["starts"] == 1  # skipped: busy, no readmission started
    assert pool.engine_states()["e1"]["state"] == "up" and engines["e1"].served_version() == 6


def test_a_successful_load_puts_an_engine_back_up():
    pool, engines = _pool(1, 2)

    def taken_out_meanwhile(release, version):
        pool._down("e1", "health", "a probe from before the busy check")
        return FakeEngine.load(engines["e1"], release, version)

    engines["e1"].load = taken_out_meanwhile
    pool.load("/remote/releases/v6", 6)
    assert pool.engine_states()["e1"]["state"] == "up"


def test_a_readmission_skips_an_engine_a_load_holds():
    pool, engines = _pool(1, 2)
    pool.mark_down("e2", "x")
    pool._entries["e2"].down_by = "health"
    with pool._entries["e2"].op_lock:
        assert pool.probe()["e2"] == "down"
    assert engines["e2"].starts == [(None, 5)]
    assert pool.probe()["e2"] == "up"


# ------------------------------------------------------------------ stop (review items 3 and 5)
def test_stop_waits_for_a_readmission_and_leaves_the_engine_detached():
    engines = {"e1": _Engine(1), "e2": _Engine(2)}
    pool = EnginePool(engines, probe_interval_s=None)
    pool.start(None, 5)
    pool.mark_down("e2", "x")
    pool._entries["e2"].down_by = "health"
    gate, attaching = threading.Event(), threading.Event()

    def slow(release, version):
        attaching.set()
        assert gate.wait(10)

    engines["e2"].on_start = slow
    pool.probe(background=True)
    assert attaching.wait(10)
    stopper, _ = _in_thread(pool.stop)
    stopper.join(0.05)
    assert stopper.is_alive()  # stop waits for the readmission
    gate.set()
    stopper.join(10)
    assert not stopper.is_alive()
    assert engines["e2"].stopped and engines["e1"].stopped
    assert all(s["state"] == "down" and s["down_by"] == "stopped" for s in pool.engine_states().values())
    assert pool.stats()["readmitted"] == 0


def test_stop_ends_calls_in_flight_and_waiting_at_once():
    pool, engines = _pool(1, 2, wait_limit_s=900.0, poll_s=0.01)
    pool._sleep = None
    engines["e1"].gate = threading.Event()
    running, running_out = _in_thread(lambda: pool.generate_tokens(PROMPT, SAMPLING, affinity="t1"))
    assert engines["e1"].entered.wait(10)
    pool.mark_down("e2", "x")
    pool2, _ = _pool(3, wait_limit_s=900.0, poll_s=0.01)
    pool2._sleep = None
    pool2.mark_down("e3", "x")
    waiting, waiting_out = _in_thread(lambda: pool2.generate_tokens(PROMPT, SAMPLING))
    waiting.join(0.05)
    assert waiting.is_alive()
    pool.stop()
    pool2.stop()
    running.join(10)
    waiting.join(10)
    engines["e1"].gate.set()
    assert isinstance(running_out["error"], PoolStopped) and isinstance(waiting_out["error"], PoolStopped)


def test_a_stopped_pool_starts_again():
    pool, engines = _pool(1, 2)
    pool.stop()
    assert {s["state"] for s in pool.engine_states().values()} == {"down"}
    pool.start(None, 6)
    assert {s["state"] for s in pool.engine_states().values()} == {"up"}
    assert pool.generate_tokens_routed(PROMPT, SAMPLING).route.version == 6


# ------------------------------------------------------------------ turn weight switch
class _Abortable(_Engine):
    """An engine whose ``abort_generations`` ends the call in flight the way vLLM's
    ``/pause?mode=abort`` does (the call fails with a plain SamplerEngineError), or
    fails (``abort_error``)."""

    def __init__(self, mark, abort_error=None, **kw):
        super().__init__(mark, **kw)
        self.aborts, self.abort_error = 0, abort_error

    def abort_generations(self):
        self.aborts += 1
        if self.abort_error is not None:
            raise self.abort_error
        self.faults.insert(0, SamplerEngineError("vllm finish_reason 'abort'"))
        if self.gate is not None:
            self.gate.set()


def test_the_pool_reloads_in_place_only_when_every_engine_does():
    pool, _ = _pool(1, 2)
    assert pool.reloads_in_place is True
    pool.add("e3", _Engine(3, in_place=False), start=False)
    assert pool.reloads_in_place is False
    declared = _Engine(4, in_place=False)
    declared.reloads_in_place = True  # the attribute wins over in_place
    assert EnginePool({"a": declared}).reloads_in_place is True


def test_without_an_engine_that_aborts_the_pool_has_no_abort():
    pool, _ = _pool(1, 2)
    assert pool.abort_generations is None and not callable(getattr(pool, "abort_generations", None))


def test_abort_fans_out_and_a_failing_engine_is_only_logged():
    engines = {"a": _Abortable(1), "b": _Abortable(2, abort_error=SamplerEngineError("HTTP 404")),
               "c": _Abortable(3, abort_error=EngineUnavailable("no answer", status=0)), "d": _Engine(4),
               "e": _Abortable(5)}
    pool = EnginePool(engines, probe_interval_s=None)
    pool.start(None, 5)
    pool.mark_down("e", "reclaimed")
    assert callable(pool.abort_generations)
    result = pool.abort_generations()
    assert result["a"] == "aborted" and result["d"] == "skipped" and "e" not in result
    assert result["b"].startswith("failed: SamplerEngineError") and result["c"].startswith("failed: EngineUnavailable")
    states = pool.engine_states()
    assert all(states[k]["state"] == "up" and states[k]["failures"] == 0 for k in "abcd")
    assert pool.stats()["marked_down"] == 1 and engines["e"].aborts == 0


def test_an_aborted_call_ends_with_call_aborted_and_is_not_resent():
    pool, engines = _pool(1, 2, engine_cls=_Abortable)
    engines["e1"].gate = threading.Event()
    caller, out = _in_thread(lambda: pool.generate_tokens(PROMPT, SAMPLING, affinity="t1"))
    assert engines["e1"].entered.wait(10)
    pool.abort_generations()
    caller.join(10)
    assert isinstance(out["error"], CallAborted) and isinstance(out["error"], SamplerEngineError)
    assert "abort" in str(out["error"])
    assert pool.resends == 0 and engines["e2"].calls == 0 and pool.stats()["aborted"] == 1
    assert pool.engine_states()["e1"] == {"state": "up", "down_by": None, "down_reason": None,
                                          "inflight": 0, "failures": 0}


def test_an_abort_that_fails_on_the_engine_still_ends_the_call_and_takes_nothing_out():
    engines = {"e1": _Abortable(1, abort_error=EngineUnavailable("no answer", status=0)), "e2": _Abortable(2)}
    pool = EnginePool(engines, probe_interval_s=None)
    pool.start(None, 5)
    engines["e1"].gate = threading.Event()  # the engine never ends the call itself
    caller, out = _in_thread(lambda: pool.generate_tokens(PROMPT, SAMPLING, affinity="t1"))
    assert engines["e1"].entered.wait(10)
    assert pool.abort_generations()["e1"].startswith("failed")
    caller.join(10)
    assert isinstance(out["error"], CallAborted) and engines["e2"].calls == 0
    engines["e1"].gate.set()
    assert pool.engine_states()["e1"]["state"] == "up" and pool.resends == 0


def test_a_call_waiting_for_an_engine_is_aborted_too():
    pool, engines = _pool(1, 2, engine_cls=_Abortable, wait_limit_s=60.0, poll_s=0.01)
    pool._sleep = None  # wait on the pool's condition: the abort wakes it
    pool.mark_down("e1", "x")
    engines["e2"].gate = threading.Event()
    busy, busy_out = _in_thread(lambda: pool.generate_tokens(PROMPT, SAMPLING))
    assert engines["e2"].entered.wait(10)
    pool.mark_down("e2", "y")  # the busy call is resent: nothing is up, it waits
    busy.join(0.05)
    assert busy.is_alive()
    pool.abort_generations()
    busy.join(10)
    engines["e2"].gate.set()
    assert isinstance(busy_out["error"], CallAborted)


# ------------------------------------------------------------------ abort deadline (review item 4)
class _HungAbort(_Abortable):
    def __init__(self, mark, **kw):
        super().__init__(mark, **kw)
        self.release = threading.Event()

    def abort_generations(self):
        self.aborts += 1
        assert self.release.wait(10)  # a server that does not answer /pause?mode=abort


def test_an_engine_that_hangs_in_its_abort_is_given_up_on_and_taken_out():
    engines = {"e1": _HungAbort(1), "e2": _Abortable(2)}
    pool = EnginePool(engines, probe_interval_s=None, abort_timeout_s=0.05)
    pool.start(None, 5)
    result = pool.abort_generations()
    engines["e1"].release.set()
    assert result == {"e1": "timed out", "e2": "aborted"}
    states = pool.engine_states()
    assert states["e1"]["down_by"] == "call" and "did not finish" in states["e1"]["down_reason"]
    assert states["e2"]["state"] == "up"


# ------------------------------------------------------------------ abort during the health check (review item 7)
def test_an_abort_during_the_last_retrys_health_check_ends_the_call_as_aborted():
    pool, engines = _pool(1, engine_cls=_Abortable, request_retries=0)
    engines["e1"].faults = [EngineUnavailable("HTTP 500", status=500)]
    real_check = engines["e1"].check_health

    def abort_meanwhile():
        pool._abort_generations()
        return real_check()

    engines["e1"].check_health = abort_meanwhile
    with pytest.raises(CallAborted):
        pool.generate_tokens(PROMPT, SAMPLING)


# ------------------------------------------------------------------ requests arriving after the abort (review item 8)
def test_an_engine_with_attempts_still_running_after_its_abort_is_aborted_again():
    engines = {"e1": _Abortable(1), "e2": _Abortable(2)}
    pool = EnginePool(engines, probe_interval_s=None)
    pool.start(None, 5)
    late = threading.Event()
    engines["e1"].gate = late  # a request still on its way: the first abort does not end it
    engines["e1"].abort_generations = lambda: setattr(engines["e1"], "aborts", engines["e1"].aborts + 1)
    caller, out = _in_thread(lambda: pool.generate_tokens(PROMPT, SAMPLING, affinity="t1"))
    assert engines["e1"].entered.wait(10)
    pool.abort_generations()
    caller.join(10)
    late.set()
    assert isinstance(out["error"], CallAborted)
    assert engines["e1"].aborts == 2 and engines["e2"].aborts == 1


def test_a_second_abort_that_fails_or_hangs_is_reported_and_takes_the_engine_out():
    for second, expect in ((SamplerEngineError("HTTP 500"), "aborted; second abort failed"),
                           ("hang", "aborted; second abort timed out")):
        engines = {"e1": _Abortable(1), "e2": _Abortable(2)}
        pool = EnginePool(engines, probe_interval_s=None, abort_timeout_s=0.2)
        pool.start(None, 5)
        late, hung = threading.Event(), threading.Event()
        engines["e1"].gate = late  # the first abort does not end the attempt in flight

        def abort(engine=engines["e1"], second=second, hung=hung):
            engine.aborts += 1
            if engine.aborts == 2:
                if second == "hang":
                    hung.wait(10)
                else:
                    raise second

        engines["e1"].abort_generations = abort
        caller, out = _in_thread(lambda pool=pool: pool.generate_tokens(PROMPT, SAMPLING, affinity="t1"))
        assert engines["e1"].entered.wait(10)
        result = pool.abort_generations()
        caller.join(10)
        late.set()
        hung.set()
        assert result["e1"].startswith(expect) and result["e2"] == "aborted"
        states = pool.engine_states()
        assert states["e1"]["state"] == "down" and states["e1"]["down_by"] == "call"
        assert states["e2"]["state"] == "up" and isinstance(out["error"], CallAborted)


# ------------------------------------------------------------------ stop and start again (review round 5)
def test_an_engine_that_fails_its_start_after_a_stop_comes_back_through_the_probes():
    pool, engines = _pool(1, 2)
    pool.stop()

    def refuse(release, version):
        raise SamplerEngineError("not ready yet")

    engines["e2"].on_start = refuse
    pool.start(None, 6)
    states = pool.engine_states()
    assert states["e1"]["state"] == "up"
    assert states["e2"]["state"] == "down" and states["e2"]["down_by"] == "load"
    engines["e2"].on_start = None
    assert pool.probe()["e2"] == "up" and engines["e2"].served_version() == 6


def test_a_pool_whose_every_start_after_a_stop_fails_recovers():
    pool, engines = _pool(1)
    pool.stop()
    engines["e1"].on_start = lambda release, version: (_ for _ in ()).throw(SamplerEngineError("not ready"))
    with pytest.raises(SamplerEngineError):
        pool.start(None, 6)
    engines["e1"].on_start = None
    assert pool.probe()["e1"] == "up"


def test_stop_keeps_an_engine_the_lifecycle_manager_took_out_out():
    pool, engines = _pool(1, 2)
    pool.mark_down("e2", "node reclaimed")
    pool.stop()
    assert pool.engine_states()["e2"]["down_by"] == "external"
    pool.start(None, 6)
    states = pool.engine_states()
    assert states["e2"]["state"] == "down" and states["e2"]["down_by"] == "external"
    pool.mark_up("e2")
    assert pool.engine_states()["e2"]["state"] == "up"


class _SlowLoad(_Engine):
    """A load that blocks on ``load_gate`` and records the order of load and stop."""

    def __init__(self, mark, **kw):
        super().__init__(mark, **kw)
        self.load_gate, self.loading, self.events = threading.Event(), threading.Event(), []

    def load(self, release_dir, version):
        self.loading.set()
        assert self.load_gate.wait(10)
        self.events.append("load done")
        return super().load(release_dir, version)

    def stop(self):
        self.events.append("stop")
        return super().stop()


def test_stop_waits_for_a_load_in_flight_before_it_detaches_the_engine():
    pool, engines = _pool(1, engine_cls=_SlowLoad)
    loader, _ = _in_thread(lambda: pool.load(_Release(), 7))
    assert engines["e1"].loading.wait(10)
    stopper, _ = _in_thread(pool.stop)
    stopper.join(0.2)
    assert stopper.is_alive() and engines["e1"].events == []  # not detached in the middle of the reload
    engines["e1"].load_gate.set()
    stopper.join(10)
    loader.join(10)
    assert engines["e1"].events == ["load done", "stop"]


def test_stop_gives_up_on_a_load_that_does_not_end_and_says_so(capsys):
    pool, engines = _pool(1, engine_cls=_SlowLoad, stop_wait_s=0.1)
    loader, _ = _in_thread(lambda: pool.load(_Release(), 7))
    assert engines["e1"].loading.wait(10)
    pool.stop()
    assert engines["e1"].events == ["stop"]
    assert "may be left paused" in capsys.readouterr().out
    engines["e1"].load_gate.set()
    loader.join(10)


# ------------------------------------------------------------------ interface
class _CountingVersion(_Engine):
    """``served_version()`` is one request for some adapters (an agent RPC): counted."""

    def __init__(self, mark, **kw):
        super().__init__(mark, **kw)
        self.version_reads = 0

    def served_version(self):
        self.version_reads += 1
        return super().served_version()


def test_a_call_does_not_ask_the_engine_for_its_version():
    pool, engines = _pool(1, 2, engine_cls=_CountingVersion)
    for engine in engines.values():
        engine.version_reads = 0
    routed = pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="t1")
    pool.generate_tokens(PROMPT, SAMPLING)
    assert routed.route.version == 5 and pool.served_version() == 5
    assert sum(engine.version_reads for engine in engines.values()) == 0


def test_the_pool_is_a_token_sampler_engine_by_its_own_attributes():
    """Python 3.12's runtime-checkable isinstance looks members up with
    inspect.getattr_static (no __getattr__ delegation): every protocol member must be
    found that way, so the pool passes a 3.12 RecordingBackend check too."""
    import inspect  # noqa: PLC0415
    import typing  # noqa: PLC0415

    from yeto.rl.engine.sampler_engine import SamplerEngine, TokenSamplerEngine  # noqa: PLC0415

    pool, _ = _pool(1)
    for protocol in (SamplerEngine, TokenSamplerEngine):
        missing = [name for name in sorted(typing._get_protocol_attrs(protocol))
                   if inspect.getattr_static(pool, name, None) is None]
        assert missing == [] and isinstance(pool, protocol)


# ------------------------------------------------------------------ membership events and stats
def test_membership_events_name_the_voided_calls_and_what_a_returning_engine_serves():
    pool, engines = _pool(1, 2)
    events: list[tuple[str, dict]] = []
    pool.on_event = lambda event, **f: events.append((event, f))
    engines["e1"].gate = threading.Event()
    calls = [_in_thread(lambda k=k: pool.generate_tokens(PROMPT, SAMPLING, affinity=k)) for k in ("t1", "t2")]
    assert engines["e1"].entered.wait(10)
    deadline = time.monotonic() + 10
    while pool.engine_states()["e1"]["inflight"] < 1 and time.monotonic() < deadline:
        time.sleep(0.005)
    pool.take_out("e1", "the node restarts its server")
    for thread, _ in calls:
        thread.join(10)
    engines["e1"].gate.set()
    (down,) = [f for e, f in events if e == "rl_engine_pool_down"]
    assert down["engine_id"] == "e1" and down["by"] == "load" and down["reason"] == "the node restarts its server"
    assert down["voided_calls"] >= 1 and down["voided_affinity_total"] == len(down["voided_affinity"]) >= 1
    assert set(down["voided_affinity"]) <= {"t1", "t2"} and down["time_unix"] > 1e9
    release = _Release()
    release.seq = 7
    pool.load(release, 7)
    pool.probe()  # e1 comes back attached to r7
    (up,) = [f for e, f in events if e == "rl_engine_pool_up"]
    assert (up["engine_id"], up["how"], up["version"], up["seq"]) == ("e1", "readmitted", 7, 7)
    pool.mark_down("e2", "reclaimed")
    pool.mark_up("e2")
    assert [(e, f["engine_id"], f.get("how", f.get("by"))) for e, f in events[-2:]] == [
        ("rl_engine_pool_down", "e2", "external"), ("rl_engine_pool_up", "e2", "marked_up")]


def test_the_probe_loop_writes_the_pool_stats_and_stop_a_last_one():
    engines = {"e1": _Engine(1)}
    pool = EnginePool(engines, probe_interval_s=0.01)
    events: list[tuple[str, dict]] = []
    pool.on_event = lambda event, **f: events.append((event, f))
    pool.stats_interval_s = 0.02
    pool.start(None, 5)
    pool.generate_tokens(PROMPT, SAMPLING, affinity="t1")
    deadline = time.monotonic() + 10
    while not [e for e, _ in events if e == "rl_engine_pool_stats"] and time.monotonic() < deadline:
        time.sleep(0.01)
    pool.stop()
    stats = [f for e, f in events if e == "rl_engine_pool_stats"]
    assert len(stats) >= 2 and stats[-1].get("final") is True
    for key in ("migrations", "resends", "marked_down", "readmitted", "waits", "wait_s", "engines_up", "calls"):
        assert key in stats[0]
    assert stats[0]["engine_states"] == {"e1": "up"} and stats[0]["calls"] == 1


def test_without_on_event_the_pool_writes_nothing():
    pool, engines = _pool(1, 2)
    assert pool.on_event is None
    pool.take_out("e1", "x")
    pool.probe()
    pool.stop()  # nothing to write to, nothing raised


class _FailsOnBadPrompt(_Engine):
    """A member whose server (engine ``e1`` only) dies on the prompt ``BAD`` (no
    answer, then a failed health check); any other prompt runs as usual (``gate``
    included)."""

    def generate_tokens(self, prompts, sampling, *, stop_token_ids=()):
        if self.mark == 1 and list(prompts[0]) == BAD[0]:
            self.up = False
            raise EngineUnavailable("no answer")
        return super().generate_tokens(prompts, sampling, stop_token_ids=stop_token_ids)


BAD = [[9, 9, 9]]


def test_a_down_found_by_a_call_voids_that_call_and_names_its_affinity_once():
    pool, engines = _pool(1, 2, engine_cls=_FailsOnBadPrompt)
    events: list[tuple[str, dict]] = []
    pool.on_event = lambda event, **f: events.append((event, f))
    for key in ("t1", "t2"):  # both trajectories on e1 (idle engines: e1 first)
        assert pool.generate_tokens_routed(PROMPT, SAMPLING, affinity=key).route.engine_id == "e1"
    engines["e1"].gate = threading.Event()
    # in flight on e1: another call of t1 and one of t2
    calls = [_in_thread(lambda k=k: pool.generate_tokens(PROMPT, SAMPLING, affinity=k)) for k in ("t1", "t2")]
    deadline = time.monotonic() + 10
    while pool.engine_states()["e1"]["inflight"] < 2 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert pool.engine_states()["e1"]["inflight"] == 2
    # a call of t1 finds e1 dead: e1 goes down by that call, which is sent again to e2
    found = pool.generate_tokens_routed(BAD, SAMPLING, affinity="t1")
    assert found.route.engine_id == "e2" and found.route.attempts == 2
    engines["e1"].gate.set()
    for thread, out in calls:
        thread.join(10)
        assert "error" not in out
    (down,) = [f for e, f in events if e == "rl_engine_pool_down"]
    assert down["engine_id"] == "e1" and down["by"] == "call"
    # the two calls in flight and the one that found it; t1 listed once
    assert down["voided_calls"] == 3
    assert down["voided_affinity"] == ["t1", "t2"] and down["voided_affinity_total"] == 2
    assert down["call_affinity"] == "t1"  # the call the pool sends again elsewhere


def test_a_down_found_by_a_call_without_affinity_still_counts_that_call():
    pool, _ = _pool(1, 2, engine_cls=_FailsOnBadPrompt)
    events: list[tuple[str, dict]] = []
    pool.on_event = lambda event, **f: events.append((event, f))
    assert pool.generate_tokens_routed(BAD, SAMPLING).route.engine_id == "e2"
    (down,) = [f for e, f in events if e == "rl_engine_pool_down"]
    assert (down["by"], down["voided_calls"], down["voided_affinity"], down["voided_affinity_total"]) == (
        "call", 1, [], 0)
    assert down["call_affinity"] is None


def test_a_down_after_failed_health_checks_on_a_call_counts_that_call():
    pool, engines = _pool(1, 2, health_failures=1)
    events: list[tuple[str, dict]] = []
    pool.on_event = lambda event, **f: events.append((event, f))
    engines["e1"].faults = [EngineUnavailable("HTTP 503", status=503)]
    engines["e1"].up = False
    assert pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="t7").route.engine_id == "e2"
    (down,) = [f for e, f in events if e == "rl_engine_pool_down"]
    assert (down["by"], down["voided_calls"], down["voided_affinity"], down["call_affinity"]) == (
        "call", 1, ["t7"], "t7")


def test_a_down_not_found_by_a_call_has_no_call_affinity():
    pool, _ = _pool(1, 2)
    events: list[tuple[str, dict]] = []
    pool.on_event = lambda event, **f: events.append((event, f))
    pool.take_out("e1", "x")
    pool.mark_down("e2", "reclaimed")
    downs = [f for e, f in events if e == "rl_engine_pool_down"]
    assert [d["by"] for d in downs] == ["load", "external"]
    assert all("call_affinity" not in d and d["voided_calls"] == 0 for d in downs)


def test_the_start_writes_one_up_event_per_engine_it_started():
    pool, engines = _pool(1, 2, 3, start=False)
    events: list[tuple[str, dict]] = []
    pool.on_event = lambda event, **f: events.append((event, f))
    engines["e3"].on_start = lambda *a: (_ for _ in ()).throw(SamplerEngineError("no weights"))
    release = _Release()
    release.seq = 4
    pool.start(release, 4)
    ups = [f for e, f in events if e == "rl_engine_pool_up"]
    assert [(u["engine_id"], u["how"], u["version"], u["seq"]) for u in ups] == [
        ("e1", "start", 4, 4), ("e2", "start", 4, 4)]
    assert set(ups[0]) == {"engine_id", "how", "version", "seq", "held_calls", "held_max_s", "time_unix"}
    (down,) = [f for e, f in events if e == "rl_engine_pool_down"]
    assert (down["engine_id"], down["by"]) == ("e3", "load")
    # a stopped pool that starts again: one up per engine again (not two)
    pool.stop()
    events.clear()
    engines["e3"].on_start = None
    pool.start(release, 4)
    assert sorted((f["engine_id"], f["how"]) for e, f in events if e == "rl_engine_pool_up") == [
        ("e1", "start"), ("e2", "start"), ("e3", "start")]


def test_an_engine_added_to_a_started_pool_writes_its_start():
    pool, _ = _pool(1)
    events: list[tuple[str, dict]] = []
    pool.on_event = lambda event, **f: events.append((event, f))
    pool.add("e9", _Engine(9))
    assert [(e, f["engine_id"], f["how"], f["version"]) for e, f in events] == [
        ("rl_engine_pool_up", "e9", "start", 5)]
    events.clear()
    pool.add("e8", _Engine(8), start=False)  # not attached by the pool: nothing to write
    assert events == []
