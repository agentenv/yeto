"""The engine pool: trajectory affinity, taking engines out, resending a call in
flight as a whole on another engine, telling a failing request from a failing
engine, health probes and readmission on the current release, waiting for an
engine and the wait limit, and the turn switch's abort. Fake engines; the waits
run on an injected clock / sleep (no real sleep)."""
from __future__ import annotations

import threading

import pytest

from yeto.rl.adapters.sampler_engines.fake import FakeEngine, fake_identity
from yeto.rl.engine.engine_pool import CallAborted, EnginePool, NoHealthyEngine, Route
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


def test_a_load_with_no_engine_up_waits_for_the_one_coming_back():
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
    loader, out = _in_thread(lambda: pool.load("/remote/releases/v6", 6))
    engines["e1"].on_start = None
    gate.set()
    loader.join(10)
    prober.join(10)
    assert "error" not in out, out
    assert engines["e1"].starts[-1] == ("/remote/releases/v6", 6) and pool.served_version() == 6


# ------------------------------------------------------------------ failed calls
def test_a_call_whose_engine_lost_its_connection_is_sent_again_elsewhere_as_a_whole():
    pool, engines = _pool(1, 2)
    engines["e1"].faults = [EngineUnavailable("connection reset", status=0)]
    engines["e1"].up = False
    result = pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="t1")
    assert _tokens(result) == (2, 2) and result.route.engine_id == "e2" and result.route.attempts == 2
    assert pool.resends == 1 and pool.engine_states()["e1"]["down_by"] == "call"
    assert result.route.migrated and pool.migrations == 1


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
    pool, engines = _pool(1, 2, health_failures=1, request_retries=2)
    for engine in engines.values():
        engine.faults = [EngineUnavailable("HTTP 500: poison", status=500)] * 5
    with pytest.raises(EngineUnavailable, match="poison"):
        pool.generate_tokens(PROMPT, SAMPLING)
    assert engines["e1"].calls + engines["e2"].calls == 3  # the first try and request_retries more
    stats = pool.stats()
    assert stats["request_failures"] == 3 and stats["resends"] == 0 and stats["marked_down"] == 0
    assert all(s["state"] == "up" and s["failures"] == 0 for s in pool.engine_states().values())
    for engine in engines.values():
        engine.faults = []
    assert _tokens(pool.generate_tokens_routed(PROMPT, SAMPLING)) in ((1, 1), (2, 2))


def test_a_timeout_on_a_healthy_engine_is_the_requests_failure():
    pool, engines = _pool(1, 2, request_retries=1)
    engines["e1"].faults = [EngineUnavailable("ReadTimeout after request_timeout_s", status=0)]
    result = pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="t1")
    assert result.route.engine_id == "e2" and pool.engine_states()["e1"]["state"] == "up"
    assert pool.stats()["request_failures"] == 1 and pool.resends == 0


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
    assert stats["resends"] == engines["e1"].calls == stats["migrations"] == sum(r.attempts - 1 for r in routes)
    assert stats["affinity_hits"] == 0 and stats["request_failures"] == 0
    assert all(s["inflight"] == 0 for s in pool.engine_states().values())


# ------------------------------------------------------------------ the port
def test_served_version_is_the_lowest_of_the_engines_up():
    pool, engines = _pool(1, 2)
    engines["e2"].load("/remote/releases/v6", 6)
    assert pool.served_version() == 5
    pool.mark_down("e1", "reclaimed")
    assert pool.served_version() == 6
    pool.mark_down("e2", "reclaimed")
    assert pool.served_version() is None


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
