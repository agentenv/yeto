"""The engine pool: trajectory affinity, taking engines out, resending a call in
flight as a whole on another engine, waiting for an engine and the wait limit.
Fake engines, an injected clock / sleep (no real sleep)."""
from __future__ import annotations

import threading

import pytest

from yeto.rl.adapters.sampler_engines.fake import FakeEngine, fake_identity
from yeto.rl.engine.engine_pool import EnginePool, NoHealthyEngine, Route
from yeto.rl.engine.sampler_engine import EngineUnavailable, SamplerEngineError, SamplingParams

SAMPLING = SamplingParams(max_tokens=4)
PROMPT = [[1, 2, 3]]


class _Engine(FakeEngine):
    """A fake engine that answers with its own token (``mark``), fails on demand
    (``faults``: exceptions raised by the next calls), blocks on ``gate`` and has a
    health switch (``up``)."""

    def __init__(self, mark, **kw):
        super().__init__(token_reply=lambda prompt, i: [mark, mark], **kw)
        self.mark, self.faults, self.up = mark, [], True
        self.gate: threading.Event | None = None
        self.entered = threading.Event()
        self.calls = 0
        self.starts: list[tuple] = []
        self._lock = threading.Lock()

    def start(self, release_dir, version):
        self.starts.append((release_dir, version))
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


def _pool(*marks, clock=None, start=True, **kw):
    engines = {f"e{m}": _Engine(m) for m in marks}
    clock = clock or _Clock()
    pool = EnginePool(engines, clock=clock, sleep=clock.sleep, **kw)
    if start:
        pool.start(None, 5)
    return pool, engines


def _tokens(result):
    return result.completions[0][0].token_ids


# ------------------------------------------------------------------ affinity
def test_a_trajectory_stays_on_its_engine_even_when_another_is_less_busy():
    pool, engines = _pool(1, 2)
    first = pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="t1")
    assert first.route.engine_id == "e1" and _tokens(first) == (1, 1)
    # a call of another trajectory in flight on e1 sends t2 to the idle e2
    engines["e1"].gate = threading.Event()
    busy = threading.Thread(target=pool.generate_tokens, args=(PROMPT, SAMPLING), kwargs={"affinity": "t1"})
    busy.start()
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


# ------------------------------------------------------------------ taking engines out
def test_an_engine_marked_down_moves_its_trajectories_and_stays_out_until_marked_up():
    pool, engines = _pool(1, 2)
    assert pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="t1").route.engine_id == "e1"
    pool.mark_down("e1", "node reclaimed")
    moved = pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="t1")
    assert moved.route.engine_id == "e2" and moved.route.migrated and _tokens(moved) == (2, 2)
    assert pool.migrations == 1 and pool.stats()["marked_down"] == 1
    assert pool.probe() == {"e1": "down", "e2": "up"}  # healthy again, but the lifecycle manager took it out
    assert pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="t1").route.engine_id == "e2"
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
    assert engines["e1"].starts[-1] == (pool._current[0], 6) and engines["e1"].served_version() == 6
    assert pool.stats()["readmitted"] == 1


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


# ------------------------------------------------------------------ resend
def test_a_call_that_loses_its_connection_is_sent_again_elsewhere_as_a_whole():
    pool, engines = _pool(1, 2)
    engines["e1"].faults = [EngineUnavailable("connection reset", status=0)]
    result = pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="t1")
    assert _tokens(result) == (2, 2) and result.route.engine_id == "e2" and result.route.attempts == 2
    assert pool.resends == 1 and pool.engine_states()["e1"]["down_by"] == "call"
    assert result.route.migrated and pool.migrations == 1


def test_5xx_answers_resend_and_take_the_engine_out_after_n_in_a_row():
    pool, engines = _pool(1, 2, health_failures=2)
    engines["e1"].faults = [EngineUnavailable("HTTP 503", status=503)]
    assert _tokens(pool.generate_tokens_routed(PROMPT, SAMPLING)) == (2, 2)
    assert pool.engine_states()["e1"] == {"state": "up", "down_by": None, "down_reason": None,
                                          "inflight": 0, "failures": 1}
    engines["e1"].faults = [EngineUnavailable("HTTP 500", status=500)]
    pool.generate_tokens_routed(PROMPT, SAMPLING)
    assert pool.engine_states()["e1"]["state"] == "down" and pool.resends == 2


def test_a_call_in_flight_on_an_engine_taken_out_returns_the_other_engines_answer_only():
    pool, engines = _pool(1, 2)
    engines["e1"].gate = threading.Event()
    out = {}
    caller = threading.Thread(target=lambda: out.update(r=pool.generate_tokens_routed(PROMPT, SAMPLING,
                                                                                        affinity="t1")))
    caller.start()
    assert engines["e1"].entered.wait(10)
    pool.mark_down("e1", "node replaced")
    caller.join(10)
    assert not caller.is_alive()
    assert _tokens(out["r"]) == (2, 2) and out["r"].route.engine_id == "e2" and out["r"].route.attempts == 2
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
        engine.faults = [EngineUnavailable("HTTP 502", status=502)] * 10
    with pytest.raises(EngineUnavailable, match="failed on 4 attempts"):
        pool.generate_tokens(PROMPT, SAMPLING)
    assert engines["e1"].calls + engines["e2"].calls == 4 and pool.resends == 3


# ------------------------------------------------------------------ no engine up
def test_without_an_engine_the_call_waits_and_continues_once_one_answers_again():
    pool, engines = _pool(1, clock=_Clock(), poll_s=5.0)
    clock = pool._clock
    clock.on_sleep = lambda now: setattr(engines["e1"], "up", now >= 30)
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


# ------------------------------------------------------------------ concurrency
def test_counters_under_concurrent_calls():
    pool, engines = _pool(1, 2, health_failures=10_000)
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
    assert stats["affinity_hits"] == 0
    assert all(s["inflight"] == 0 for s in pool.engine_states().values())


# ------------------------------------------------------------------ the port
def test_engines_of_one_pool_must_be_one_source():
    with pytest.raises(SamplerEngineError, match="identity"):
        EnginePool({"a": FakeEngine(), "b": FakeEngine(identity=fake_identity("amd"))})
    with pytest.raises(SamplerEngineError, match="max_model_len"):
        EnginePool({"a": FakeEngine(), "b": FakeEngine(max_model_len=8192)})
    with pytest.raises(SamplerEngineError, match="top_logprobs_num"):
        EnginePool({"a": FakeEngine()}).add("b", FakeEngine(top_logprobs_num=4))
    pool = EnginePool({"a": FakeEngine(max_model_len=8192)})
    assert pool.max_model_len == 8192 and pool.identity == FakeEngine().identity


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
    ``/pause?mode=abort`` does: the call fails with a plain SamplerEngineError."""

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


def test_abort_fans_out_to_the_engines_up_and_one_failure_does_not_fail_it():
    engines = {"a": _Abortable(1), "b": _Abortable(2, abort_error=SamplerEngineError("HTTP 404")),
               "c": _Abortable(3, abort_error=EngineUnavailable("no answer", status=0)), "d": _Engine(4),
               "e": _Abortable(5)}
    clock = _Clock()
    pool = EnginePool(engines, clock=clock, sleep=clock.sleep)
    pool.start(None, 5)
    pool.mark_down("e", "reclaimed")
    assert callable(pool.abort_generations)
    result = pool.abort_generations()
    assert result["a"] == "aborted" and result["d"] == "skipped" and "e" not in result
    assert result["b"].startswith("failed: SamplerEngineError") and result["c"].startswith("failed: EngineUnavailable")
    states = pool.engine_states()
    assert states["b"]["state"] == "up" and states["c"]["down_by"] == "call" and engines["e"].aborts == 0


def test_an_aborted_call_is_raised_as_is_not_resent_on_another_engine():
    engines = {"e1": _Abortable(1), "e2": _Abortable(2)}
    clock = _Clock()
    pool = EnginePool(engines, clock=clock, sleep=clock.sleep)
    pool.start(None, 5)
    engines["e1"].gate = threading.Event()
    out = {}

    def caller():
        try:
            pool.generate_tokens(PROMPT, SAMPLING, affinity="t1")
        except SamplerEngineError as error:
            out["error"] = error

    thread = threading.Thread(target=caller)
    thread.start()
    assert engines["e1"].entered.wait(10)
    pool.abort_generations()
    thread.join(10)
    assert type(out["error"]) is SamplerEngineError and "abort" in str(out["error"])
    assert pool.resends == 0 and engines["e2"].calls == 0
    assert pool.engine_states()["e1"]["state"] == "up" and pool.engine_states()["e1"]["failures"] == 0
