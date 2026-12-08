"""The release half of a session host (yeto.rl.engine.host_loader): the follower's
loader over an engine pool and its release store over the engines' agents.

A load with no engine up is not counted; one engine that fails its checks is only
taken out (the load stands on the others, ``ready`` stays true, nothing counts as
unchecked); a release every engine it was sent to judged bad (the agents' structured
``release_error``) is condemned, counted once, never sent to an engine again, and
the limit of condemned releases in a row stops the island; a release only some
engines judged is not counted and is judged again once another engine is up; a load
no engine served leaves the pool on the release it served. ``resolve`` fans the fetch
out to the agents, never takes an engine out and never reads this host's disk. Fake
engines with a scripted agent; injected clocks, no real sleep."""
from __future__ import annotations

import pytest

from yeto.rl.adapters.sampler_engines.fake import FakeEngine
from yeto.rl.adapters.sampler_engines.vllm_agent import release_error
from yeto.rl.engine.engine_pool import DOWN, UP
from yeto.rl.engine.host_loader import (
    ENGINES_FAILED,
    NO_ENGINE,
    REFUSED_BY_EVERY_ENGINE,
    AgentResolvingReleases,
    HostEnginePool,
    PoolReleaseLoader,
)
from yeto.rl.engine.policy_release import (
    PolicyFollower,
    PolicyRelease,
    PolicyReleaseError,
    PolicyReleaseStore,
    ReleaseDigestMismatch,
    ReleaseIncomplete,
    ReleaseNotLoaded,
)
from yeto.rl.engine.release_delta import ReleaseDeltaError
from yeto.rl.engine.resume import CheckpointStore
from yeto.rl.engine.sampler_checks import LOAD_CHECK_FAILED_EVENT, SamplerLoadFatal
from yeto.rl.engine.sampler_engine import EngineUnavailable, SamplerEngineError, SamplingParams


class _Clock:
    def __init__(self, on_sleep=None):
        self.now, self.on_sleep, self.slept = 0.0, on_sleep, 0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept += 1
        self.now += seconds
        if self.on_sleep is not None:
            self.on_sleep(self.slept)


class _AgentEngine(FakeEngine):
    """A pool member with a scripted engine agent: ``up`` (answers at all),
    ``load_errors`` (seq -> the error its load raises), ``fetch_polls`` (seq -> ready
    polls before the files are on its disk), ``fetch_errors`` (seq -> (error_kind, text))."""

    pool_member = True
    reloads_in_place = True

    def __init__(self, name):
        super().__init__(token_reply=lambda prompt, i: [7, 7], in_place=True)
        self.name, self.up = name, True
        self.load_errors: dict[int, Exception] = {}
        self.fetch_polls: dict[int, int] = {}
        self.fetch_errors: dict[int, tuple[str, str]] = {}
        self.agent_loads: list[int] = []
        self.attaches: list[int | None] = []
        self.prefetched: list[tuple[int, bool]] = []
        self.marked: list[int] = []

    def _alive(self):
        if not self.up:
            raise EngineUnavailable(f"{self.name}: no answer", status=0)

    def start(self, release, version):
        self._alive()
        self.attaches.append(None if release is None else int(release.seq))
        return super().start(None, version)

    def load(self, release, version):
        self._alive()
        self.agent_loads.append(int(release.seq))
        error = self.load_errors.get(int(release.seq))
        if error is not None:
            self._version = None  # a failed check leaves the agent unchecked: it serves nothing
            raise error
        return super().load(None, version)

    def served_version(self):
        return super().served_version() if self.up else None

    def check_health(self):
        self._alive()

    def agent_state(self, fresh=False):
        self._alive()
        return {"base_fingerprint": "base-fp", "checked": self._version is not None}

    def agent_call(self, method, path, body=None):
        self._alive()
        if path == "/agent/prefetch":
            seq = int(body["record"]["seq"])
            self.prefetched.append((seq, bool(body.get("from_store"))))
            return 202, self._ready(seq)  # as the agent answers (engine_agent_entry.route)
        if path.startswith("/agent/ready"):
            return 200, self._ready(int(path.rsplit("=", 1)[1]))
        if path == "/agent/mark_served":
            self.marked.append(int(body["seq"]))
            return 200, {"marked": body["seq"]}
        return 404, {"error_kind": "error", "message": path}

    def _ready(self, seq):
        if seq in self.fetch_errors:
            kind, text = self.fetch_errors[seq]
            return {"seq": seq, "on_disk": False, "downloading": False, "error_kind": kind, "error": text}
        left = self.fetch_polls.get(seq, 0)
        if left > 0:
            self.fetch_polls[seq] = left - 1
            return {"seq": seq, "on_disk": False, "downloading": True, "error_kind": None, "error": None}
        return {"seq": seq, "on_disk": True, "downloading": False, "error_kind": None, "error": None}


def _release(seq, version=None):
    version = seq if version is None else version
    return PolicyRelease(seq=seq, version=version, policy_hash=f"h{seq}", path=f"r{seq}-v{version}")


def _pool(*names, start=True, clock=None, **kw):
    engines = {n: _AgentEngine(n) for n in names}
    clock = clock or _Clock()
    kw.setdefault("probe_interval_s", None)
    kw.setdefault("health_failures", 1)
    pool = HostEnginePool(engines, clock=clock, sleep=clock.sleep, threaded=False, **kw)
    if start:
        pool.start(None, 0)
    return pool, engines


def _loader(pool, **kw):
    events = []
    loader = PoolReleaseLoader(pool, lambda event, **f: events.append((event, f)), **kw)
    loader.started = True
    return loader, events


def _agent_422(reason, *, release_error_, engine_error=False, **extra):
    """The error the vllm-agent adapter raises for the agent's 422 ``not_loaded`` answer."""
    return release_error({"error_kind": "not_loaded", "message": f"load: {reason}", "reason": reason,
                          "fields": {}, "engine_touched": True, "release_error": release_error_,
                          "engine_error": engine_error, **extra}, status=422, what="engine agent")


def _check_failed():
    """The agent judged the release bad: a post-load check failed on a healthy engine."""
    return _agent_422("check_failed:fixed_prompt_answers", release_error_=True)


def _engine_check_failed():
    """The agent's check failed because the server went away: the engine's error, not the
    release's (the agent answers release_error false)."""
    return _agent_422("check_failed:checks", release_error_=False)


# ------------------------------------------------------------------ the loader's counting rules
def test_a_load_with_no_engine_up_is_not_counted_and_reaches_no_engine():
    pool, engines = _pool("e0", "e1")
    loader, events = _loader(pool)
    for engine in engines.values():
        engine.up = False
    pool.probe()
    assert pool.up_ids() == [] and not loader.ready
    for _ in range(5):
        with pytest.raises(ReleaseNotLoaded) as error:
            loader(_release(1))
        assert error.value.reason == NO_ENGINE
    assert loader.failures == 0 and not any(n == LOAD_CHECK_FAILED_EVENT for n, _ in events)
    assert all(e.agent_loads == [] for e in engines.values())
    assert pool.served_version() == 0


def test_one_engine_failing_its_checks_is_taken_out_and_the_load_stands():
    pool, engines = _pool("e0", "e1")
    loader, events = _loader(pool)
    engines["e1"].load_errors[1] = _check_failed()
    loader(_release(1))
    assert pool.engine_states()["e1"]["state"] == DOWN and pool.engine_states()["e0"]["state"] == UP
    assert loader.ready and loader.failures == 0 and loader.unchecked_loads == 0
    assert loader.weights_state() == (True, 0)
    assert pool.served_version() == 1
    fields = loader.loaded_fields()
    assert fields["engines_loaded"] == ["e0"] and fields["engines_failed"]["e1"]["reason"].startswith("check_failed")
    assert not any(n == LOAD_CHECK_FAILED_EVENT for n, _ in events)
    # the failed engine comes back on the pool's release (it is not the condemned one)
    engines["e1"].load_errors.clear()
    pool.probe()
    assert pool.engine_states()["e1"]["state"] == UP and engines["e1"].attaches[-1] == 1


def test_a_release_every_engine_refuses_is_condemned_counted_once_and_never_sent_again():
    pool, engines = _pool("e0", "e1")
    loader, events = _loader(pool, max_consecutive_failures=3)
    bad = _release(1)
    for engine in engines.values():
        engine.load_errors[1] = _check_failed()
    with pytest.raises(ReleaseNotLoaded) as first:
        loader(bad)
    assert first.value.reason == REFUSED_BY_EVERY_ENGINE and first.value.fields["dispatched"] is True
    assert loader.failures == 1 and pool.served_version() == 0  # back on the served release
    # the engines the load took out come back on the release the pool served, never on the bad one
    pool.probe()
    assert pool.up_ids() == ["e0", "e1"] and [e.attaches[-1] for e in engines.values()] == [None, None]
    assert loader.ready
    for _ in range(5):  # the follower tries it again at every refresh: not sent, not counted again
        with pytest.raises(ReleaseNotLoaded) as again:
            loader(bad)
        assert again.value.reason == REFUSED_BY_EVERY_ENGINE and again.value.fields["dispatched"] is False
    assert loader.failures == 1 and [e.agent_loads for e in engines.values()] == [[1], [1]]
    failed = [f for n, f in events if n == LOAD_CHECK_FAILED_EVENT]
    assert [f["failures"] for f in failed] == [1]
    # nothing attaches an engine to it either: a readmission is refused before any agent call
    with pytest.raises(Exception, match="every engine refused this release"):
        pool.member("e0").start(bad, 1)
    assert engines["e0"].prefetched == []


def test_the_limit_of_condemned_releases_in_a_row_is_fatal():
    pool, engines = _pool("e0", "e1")
    loader, events = _loader(pool, max_consecutive_failures=3)
    for seq in (1, 2, 3):
        for engine in engines.values():
            engine.load_errors[seq] = _check_failed()
    for seq in (1, 2):
        with pytest.raises(ReleaseNotLoaded):
            loader(_release(seq))
        pool.probe()
    assert loader.failures == 2
    with pytest.raises(SamplerLoadFatal, match="3 releases in a row condemned"):
        loader(_release(3))
    assert [f["failures"] for f in (f for n, f in events if n == LOAD_CHECK_FAILED_EVENT)] == [1, 2, 3]
    assert any(n == "rl_breaker" and f.get("name") == "sampler.load_failures" for n, f in events)


def test_a_good_release_after_a_refused_one_resets_the_count():
    pool, engines = _pool("e0", "e1")
    loader, _ = _loader(pool, max_consecutive_failures=3)
    for seq in (1, 2):
        for engine in engines.values():
            engine.load_errors[seq] = _check_failed()
        with pytest.raises(ReleaseNotLoaded):
            loader(_release(seq))
        pool.probe()
    loader(_release(3))
    assert loader.failures == 0 and pool.served_version() == 3
    assert pool.hold.is_condemned(_release_key(1)) and not pool.hold.is_condemned(_release_key(3))


def _release_key(seq):
    from yeto.rl.engine.host_loader import release_key

    return release_key(_release(seq))


def test_one_engine_judging_the_release_and_one_not_answering_is_not_counted():
    """e0 judges the release bad, e1 does not answer: not condemned, not counted, and
    sent again once e1 is back (while only e0 is up it is not sent: e0 already refused
    it). However often the follower tries, nothing goes fatal; e1 then loads it."""
    pool, engines = _pool("e0", "e1")
    loader, events = _loader(pool, max_consecutive_failures=3)
    engines["e0"].load_errors[1] = _check_failed()
    engines["e1"].load_errors[1] = EngineUnavailable("e1: connection refused", status=0)
    with pytest.raises(ReleaseNotLoaded) as first:
        loader(_release(1))
    assert first.value.reason == ENGINES_FAILED and loader.failures == 0
    assert not pool.hold.is_condemned(_release_key(1))
    engines["e1"].up = False
    pool.probe()  # e0 comes back on the served release; e1 is still away
    assert pool.up_ids() == ["e0"]
    for _ in range(5):
        with pytest.raises(ReleaseNotLoaded) as waiting:
            loader(_release(1))
        assert waiting.value.reason == ENGINES_FAILED and waiting.value.fields["dispatched"] is False
    assert loader.failures == 0 and engines["e0"].agent_loads == [1]
    assert not any(n == LOAD_CHECK_FAILED_EVENT for n, _ in events)
    engines["e1"].up = True
    engines["e1"].load_errors.clear()
    pool.probe()
    assert pool.up_ids() == ["e0", "e1"]
    loader(_release(1))  # judged again with e1: e1 loads it, e0 (which refused it) is taken out
    assert pool.served_version() == 1 and loader.failures == 0 and pool.up_ids() == ["e1"]


def test_an_engine_side_failure_is_no_verdict_whatever_the_reason_says():
    """Both agents answer check_failed with release_error false (their servers went away
    during the checks): the engines' error, so the release is neither condemned nor
    counted and is sent again."""
    pool, engines = _pool("e0", "e1")
    loader, _ = _loader(pool, max_consecutive_failures=3)
    for engine in engines.values():
        engine.load_errors[1] = _engine_check_failed()
    with pytest.raises(ReleaseNotLoaded) as error:
        loader(_release(1))
    assert error.value.reason == ENGINES_FAILED and loader.failures == 0
    assert not pool.hold.is_condemned(_release_key(1))
    for engine in engines.values():
        engine.load_errors.clear()
    pool.probe()
    loader(_release(1))
    assert pool.served_version() == 1


@pytest.mark.parametrize("answer", ["check_failed", "engine_error"])
def test_a_release_the_engines_fail_on_every_time_is_condemned_after_the_limit(answer):
    """Every load of r1 fails on the engines' side (the agent puts it on its engine:
    release_error false, or engine_error mapped to EngineUnavailable 503) and none loads
    it: after max_consecutive_failures loads in a row it is condemned and counted, and
    not sent again."""
    pool, engines = _pool("e0", "e1")
    loader, events = _loader(pool, max_consecutive_failures=3)
    error = _engine_check_failed() if answer == "check_failed" else _agent_422(
        "check_failed:checks", release_error_=False, engine_error=True)
    if answer == "engine_error":
        assert isinstance(error, EngineUnavailable) and error.status == 503
    for engine in engines.values():
        engine.load_errors[1] = error
    reasons = []
    for _ in range(6):
        with pytest.raises(ReleaseNotLoaded) as raised:
            loader(_release(1))
        reasons.append(raised.value.reason)
        pool.probe()
    assert reasons == [ENGINES_FAILED, ENGINES_FAILED, REFUSED_BY_EVERY_ENGINE] + [REFUSED_BY_EVERY_ENGINE] * 3
    assert loader.failures == 1 and pool.hold.is_condemned(_release_key(1))
    assert [e.agent_loads for e in engines.values()] == [[1, 1, 1], [1, 1, 1]]
    (failed,) = [f for n, f in events if n == LOAD_CHECK_FAILED_EVENT]
    assert failed["why"] == "engines failed on this release 3 times in a row and none loaded it"


def test_a_start_release_with_no_newer_one_within_the_wait_is_fatal():
    """The start release is condemned and the trainer publishes nothing newer (one
    island: no group, no release): fatal after release_wait_s, not an endless wait."""
    pool, engines = _pool("e0", start=False, wait_limit_s=900.0)

    def start(release, version):
        raise _check_failed()

    engines["e0"].start = start
    clock = _Clock()
    events = []
    loader = PoolReleaseLoader(pool, lambda event, **f: events.append((event, f)), clock=clock, sleep=clock.sleep,
                               poll_s=5.0, should_stop=lambda: clock.slept > 10_000)
    assert loader.release_wait_s == 900.0  # the pool's wait limit by default
    with pytest.raises(SamplerLoadFatal, match="no newer release came"):
        loader.start(None, 4, release=_release(4), latest=lambda: _release(4))
    assert 900.0 <= clock.now < 1000.0 and loader.failures == 1
    assert any(n == "rl_breaker" and f.get("name") == "sampler.load_failures" for n, f in events)


def test_the_judgment_reads_the_engines_the_pool_sent_the_load_to():
    """e1 goes between the loader's look at the engines up and the pool's load: the load
    is sent to e0 only, e0 judges it bad, so every engine it was sent to refused it."""
    pool, engines = _pool("e0", "e1")
    loader, _ = _loader(pool)
    engines["e0"].load_errors[1] = _check_failed()
    load = pool.load

    def e1_goes_first(*args, **kwargs):
        pool.mark_down("e1", "reclaimed")
        return load(*args, **kwargs)

    pool.load = e1_goes_first
    with pytest.raises(ReleaseNotLoaded) as error:
        loader(_release(1))
    assert error.value.reason == REFUSED_BY_EVERY_ENGINE and engines["e1"].agent_loads == []


def test_a_known_bad_answer_is_a_verdict():
    """An agent that judged the release before answers known_bad (release_error true,
    engine untouched): with every engine answering so, the release is condemned."""
    pool, engines = _pool("e0")
    loader, _ = _loader(pool)
    engines["e0"].load_errors[1] = release_error(
        {"error_kind": "not_loaded", "message": "refused before", "reason": "check_failed:fixed_prompt_answers",
         "fields": {"known_bad": True}, "engine_touched": False, "release_error": True}, status=422)
    with pytest.raises(ReleaseNotLoaded) as error:
        loader(_release(1))
    assert error.value.reason == REFUSED_BY_EVERY_ENGINE and loader.failures == 1


def test_an_engine_brought_back_right_after_a_failed_load_attaches_the_release_the_pool_stamps():
    """No engine took the load; an engine is readmitted at once after the pool's load
    raised and before the loader goes on. It must serve the version the pool stamps:
    the pool is back on the served release before the load raises."""
    pool, engines = _pool("e0", "e1")
    loader, _ = _loader(pool)
    loader(_release(1))
    for engine in engines.values():
        engine.load_errors[2] = EngineUnavailable("connection reset", status=0)
    load = pool.load

    def load_then_readmit(*args, **kwargs):
        try:
            return load(*args, **kwargs)
        except SamplerEngineError:
            engines["e1"].load_errors.clear()
            pool._readmit("e1", pool._entries["e1"])  # the probe thread, between the raise and the loader
            raise

    pool.load = load_then_readmit
    with pytest.raises(ReleaseNotLoaded):
        loader(_release(2))
    assert pool.up_ids() == ["e1"]
    assert pool.served_version() == engines["e1"].served_version() == 1


def test_failures_that_are_not_about_the_release_are_not_counted():
    pool, engines = _pool("e0", "e1")
    loader, _ = _loader(pool)
    engines["e0"].load_errors[1] = ReleaseIncomplete("r1 is not on this node's disk")
    engines["e1"].load_errors[1] = EngineUnavailable("e1: no answer", status=0)
    with pytest.raises(ReleaseNotLoaded) as error:
        loader(_release(1))
    assert error.value.reason == ENGINES_FAILED and loader.failures == 0
    assert pool.served_version() == 0 and not pool.hold.is_condemned(_release_key(1))
    # the next try sends it again (nothing judged the release)
    for engine in engines.values():
        engine.load_errors.clear()
    pool.probe()
    loader(_release(1))
    assert pool.served_version() == 1 and [e.agent_loads for e in engines.values()] == [[1, 1], [1, 1]]


def test_engines_that_all_go_during_a_load_reach_no_engine_at_once_and_keep_the_served_release():
    """The pool no longer waits for an engine coming back: every engine up dropping
    the load (no answer) is no_engine, not counted, and the pool is back on the
    release it served, so the engines brought back attach to that one."""
    pool, engines = _pool("e0", "e1")
    loader, _ = _loader(pool)
    for engine in engines.values():
        engine.load_errors[1] = EngineUnavailable("connection reset", status=0)
    with pytest.raises(ReleaseNotLoaded) as error:
        loader(_release(1))
    assert error.value.reason == NO_ENGINE and loader.failures == 0 and not pool.hold.condemned
    assert pool.served_version() == 0 and pool.target() == (None, 0) and pool.up_ids() == []
    for engine in engines.values():
        engine.load_errors.clear()
    pool.probe()
    assert pool.up_ids() == ["e0", "e1"] and {e.attaches[-1] for e in engines.values()} == {None}


# ------------------------------------------------------------------ start: the host before its engines
def test_the_start_waits_for_the_first_engine_with_a_heartbeat_and_no_limit():
    engines_up = {"after": 30}
    pool, engines = _pool("e0", "e1", start=False)
    for engine in engines.values():
        engine.up = False

    def on_sleep(n):
        if n == engines_up["after"]:
            engines["e1"].up = True

    clock = _Clock(on_sleep)
    events = []
    loader = PoolReleaseLoader(pool, lambda event, **f: events.append((event, f)), clock=clock, sleep=clock.sleep,
                               poll_s=5.0, heartbeat_s=60.0)
    loader.start(None, 0)
    waits = [f for n, f in events if n == "rl_sampler_waiting"]
    assert waits and all(f["reason"] == "engines" for f in waits)
    assert len(waits) == 3  # 150 s of waiting: one record at once, then one per 60 s
    assert loader.started and loader.ready and pool.up_ids() == ["e1"]
    assert loader.waited_s == 150.0 and loader.base_fingerprint == "base-fp"


def test_the_start_wait_ends_on_a_stop_without_starting():
    pool, engines = _pool("e0", start=False)
    engines["e0"].up = False
    clock = _Clock()
    loader = PoolReleaseLoader(pool, lambda *a, **k: None, clock=clock, sleep=clock.sleep,
                               should_stop=lambda: clock.slept >= 4)
    loader.start(None, 0)
    assert not loader.started and not loader.ready


def test_a_start_release_every_engine_refuses_is_condemned_and_the_start_waits_for_a_newer_one():
    """start_on_latest on a release every engine judges bad: condemned and counted,
    the wait says release_refused, every try reads the newest release, and the start
    goes on the newer one the trainer publishes (never on the base)."""
    pool, engines = _pool("e0", "e1", start=False)
    for engine in engines.values():
        engine.load_errors[4] = _check_failed()
    newest = {"release": _release(4)}

    def on_sleep(n):
        if n == 3:
            newest["release"] = _release(5)

    clock = _Clock(on_sleep)
    events = []
    loader = PoolReleaseLoader(pool, lambda event, **f: events.append((event, f)), clock=clock, sleep=clock.sleep,
                               poll_s=5.0, heartbeat_s=60.0, should_stop=lambda: clock.slept > 20)

    def start(self, release, version):  # the agent's attach: the refused release fails its checks
        error = self.load_errors.get(int(release.seq)) if release is not None else None
        if error is not None:
            raise error
        return _AgentEngine.start(self, release, version)

    for engine in engines.values():
        engine.start = start.__get__(engine)
    loader.start(None, 4, release=_release(4), latest=lambda: newest["release"])
    assert loader.started and loader.started_on == (_release(5), 5) and pool.served_version() == 5
    assert loader.failures == 0 and pool.hold.is_condemned(_release_key(4))  # the start cleared the count
    waits = [f for n, f in events if n == "rl_sampler_waiting"]
    assert [f["reason"] for f in waits] == ["release_refused"] and waits[0]["seq"] == 4
    assert [f["failures"] for n, f in events if n == LOAD_CHECK_FAILED_EVENT] == [1]


def test_start_releases_refused_in_a_row_reach_the_limit():
    pool, engines = _pool("e0", start=False)
    seqs = iter([1, 1, 2, 2, 3, 3, 4])

    def start(release, version):
        raise _check_failed()

    engines["e0"].start = start
    clock = _Clock()
    loader = PoolReleaseLoader(pool, lambda *a, **k: None, clock=clock, sleep=clock.sleep,
                               max_consecutive_failures=3, should_stop=lambda: clock.slept > 50)
    with pytest.raises(SamplerLoadFatal):
        loader.start(None, 1, release=_release(1), latest=lambda: _release(next(seqs)))
    assert loader.failures == 3 and not loader.started


def test_a_start_with_engines_that_do_not_answer_waits_for_engines_and_counts_nothing():
    pool, engines = _pool("e0", start=False)
    engines["e0"].up = False
    clock = _Clock()
    events = []
    loader = PoolReleaseLoader(pool, lambda event, **f: events.append((event, f)), clock=clock, sleep=clock.sleep,
                               should_stop=lambda: clock.slept >= 3)
    loader.start(None, 4, release=_release(4), latest=lambda: _release(4))
    assert not loader.started and loader.failures == 0 and not pool.hold.condemned
    assert {f["reason"] for n, f in events if n == "rl_sampler_waiting"} == {"engines"}


# ------------------------------------------------------------------ resolve on the agents
class _Store:
    """The real store's reads; ``resolve`` must never run on a session host."""

    def __init__(self, releases):
        self.releases = list(releases)
        self.resolved = []

    def latest(self):
        return self.releases[-1] if self.releases else None

    def records(self):
        return list(self.releases)

    def resolve(self, release, **kw):
        self.resolved.append(release)
        raise AssertionError("a session host never resolves a release on its own disk")


def test_resolve_fans_the_fetch_out_and_only_records_an_engine_past_the_quorum():
    pool, engines = _pool("e0", "e1")
    engines["e1"].fetch_polls[3] = 10**6  # never on its disk
    engines["e0"].fetch_polls[3] = 2
    store = _Store([_release(3)])
    clock = _Clock()
    events = []
    releases = AgentResolvingReleases(store, pool, quorum_s=30.0, poll_s=5.0, clock=clock, sleep=clock.sleep,
                                      emit=lambda event, **f: events.append((event, f)))
    fetched = releases.resolve(_release(3), from_store=True)
    assert fetched.engines == ("e0",) and fetched.release == _release(3) and fetched.directory is None
    assert pool.up_ids() == ["e0", "e1"]  # not taken out: its calls in flight go on, the load decides
    assert (3, True) in engines["e0"].prefetched and (3, True) in engines["e1"].prefetched
    assert clock.now == 30.0 and store.resolved == []
    (prefetch,) = [f for n, f in events if n == "rl_session_host_prefetch"]
    assert prefetch["on_disk"] == ["e0"] and prefetch["late"] == ["e1"]
    assert releases.latest() == _release(3) and releases.records() == [_release(3)]
    releases.mark_served(_release(3))
    assert engines["e0"].marked == [3]


@pytest.mark.parametrize("kind, error", [("incomplete", ReleaseIncomplete), ("digest", ReleaseDigestMismatch),
                                         ("delta", ReleaseDeltaError), ("download", PolicyReleaseError)])
def test_the_agents_fetch_errors_come_back_as_the_followers(kind, error):
    pool, engines = _pool("e0", "e1")
    for engine in engines.values():
        engine.fetch_errors[4] = (kind, f"{kind} of r4")
    releases = AgentResolvingReleases(_Store([_release(4)]), pool, quorum_s=30.0, clock=_Clock(),
                                      sleep=lambda s: None)
    with pytest.raises(error) as raised:
        releases.resolve(_release(4))
    if kind == "download":
        assert not isinstance(raised.value, (ReleaseIncomplete, ReleaseDeltaError))
    assert pool.up_ids() == ["e0", "e1"]  # no engine is taken out when none got the files


def test_agents_that_do_not_answer_the_fetch_are_incomplete_not_a_failed_download():
    pool, engines = _pool("e0", "e1")

    def unreachable(*args, **kwargs):
        raise EngineUnavailable("connection refused", status=0)

    engines["e0"].agent_call = unreachable
    engines["e1"].agent_call = lambda *a, **k: (503, {"error_kind": "fatal", "message": "agent went fatal"})
    releases = AgentResolvingReleases(_Store([_release(4)]), pool, quorum_s=30.0, clock=_Clock(),
                                      sleep=lambda s: None)
    with pytest.raises(ReleaseIncomplete):
        releases.resolve(_release(4))


def test_resolve_with_no_engine_up_is_incomplete():
    pool, engines = _pool("e0")
    engines["e0"].up = False
    pool.probe()
    with pytest.raises(ReleaseIncomplete, match="no engine is up"):
        AgentResolvingReleases(_Store([]), pool, quorum_s=1.0).resolve(_release(1))


# ------------------------------------------------------------------ attach without blocking on a download
def test_a_readmission_never_waits_for_a_download():
    pool, engines = _pool("e0", "e1")
    loader, _ = _loader(pool)
    loader(_release(1))
    engines["e1"].up = False
    pool.probe()
    engines["e1"].up = True
    engines["e1"].fetch_polls[1] = 2  # the node lost its cache: the files come back after two looks
    pool.probe()
    assert pool.engine_states()["e1"]["state"] == DOWN  # asked to fetch, not attached, the probe moved on
    assert engines["e1"].prefetched == [(1, False)] and engines["e1"].attaches[-1] is None
    pool.probe()
    assert pool.engine_states()["e1"]["state"] == DOWN
    pool.probe()
    assert pool.engine_states()["e1"]["state"] == UP and engines["e1"].attaches[-1] == 1


def test_a_readmission_uses_the_adapters_bounded_rejoin_after_the_hosts_checks():
    pool, engines = _pool("e0", "e1")
    loader, _ = _loader(pool)
    rejoined: list[int] = []

    def rejoin(release, version):  # the vllm-agent adapter's rejoin: one bounded attach
        rejoined.append(int(release.seq))
        return _AgentEngine.start(engines["e1"], release, version)

    engines["e1"].rejoin = rejoin
    loader(_release(1))
    engines["e1"].up = False
    pool.probe()
    engines["e1"].up = True
    engines["e1"].fetch_polls[1] = 1
    pool.probe()  # not on the node's disk: the host's check fails it before the adapter is asked
    assert rejoined == [] and pool.engine_states()["e1"]["state"] == DOWN
    pool.probe()
    assert rejoined == [1] and pool.engine_states()["e1"]["state"] == UP
    engines["e0"].load_errors[2] = SamplerLoadFatal("probe answer wrong")
    engines["e1"].load_errors[2] = SamplerLoadFatal("probe answer wrong")
    with pytest.raises(ReleaseNotLoaded):
        loader(_release(2))
    engines["e1"].up = False
    pool.probe()
    engines["e1"].up = True
    pool.probe()  # back on the served release r1, never on the refused r2
    assert rejoined == [1, 1]


# ------------------------------------------------------------------ the follower over both
def test_the_follower_loads_through_the_agents_and_never_resolves_on_the_host(tmp_path, monkeypatch):
    store = PolicyReleaseStore(CheckpointStore(tmp_path))

    def write(directory):
        (directory / "model.safetensors").write_bytes(b"weights")
        (directory / "config.json").write_text("{}")

    store.release(1, "hash-1", write)
    resolved = []
    monkeypatch.setattr(store, "resolve", lambda *a, **k: resolved.append(a) or (_ for _ in ()).throw(
        AssertionError("resolve on the host")))
    pool, engines = _pool("e0", "e1")
    loader, _ = _loader(pool)
    releases = AgentResolvingReleases(store, pool, quorum_s=30.0, clock=_Clock(), sleep=lambda s: None)
    follower = PolicyFollower(releases, loader, version=0)
    loaded = follower.refresh()
    assert loaded is not None and loaded.version == 1 and follower.version == 1
    assert pool.served_version() == 1 and [e.agent_loads for e in engines.values()] == [[1], [1]]
    assert resolved == [] and [e.marked for e in engines.values()] == [[1], [1]]
    (group,) = pool.generate_tokens([[1, 2]], SamplingParams(max_tokens=2), affinity="t")
    assert group[0].token_ids == (7, 7)
