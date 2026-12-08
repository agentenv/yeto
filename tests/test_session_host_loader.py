"""The release half of a session host (yeto.rl.engine.host_loader): the follower's
loader over an engine pool and its release store over the engines' agents.

A load with no engine up is not counted; one engine that fails its checks is only
taken out (the load stands on the others, ``ready`` stays true, nothing counts as
unchecked); a release every engine refuses is counted, never sent to an engine again,
and stops the island at the limit; a load no engine served leaves the pool on the
release it served. ``resolve`` fans the fetch out to the agents and never reads this
host's disk. Fake engines with a scripted agent; injected clocks, no real sleep."""
from __future__ import annotations

import pytest

from yeto.rl.adapters.sampler_engines.fake import FakeEngine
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
from yeto.rl.engine.sampler_engine import EngineUnavailable, SamplingParams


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
        self.resumes = 0
        self.resume_error: Exception | None = None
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

    def call(self, method, path, body=None):  # the vLLM server (data plane)
        assert (method, path) == ("POST", "/resume"), (method, path)
        self._alive()
        if self.resume_error is not None:
            raise self.resume_error
        self.resumes += 1
        return {}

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


def _check_failed():
    return ReleaseNotLoaded("v1: fixed_prompt_answers failed", reason="check_failed:fixed_prompt_answers")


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


def test_a_release_every_engine_refuses_is_counted_never_sent_again_and_fatal_at_the_limit():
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
    with pytest.raises(ReleaseNotLoaded) as second:
        loader(bad)
    assert second.value.reason == REFUSED_BY_EVERY_ENGINE and second.value.fields["dispatched"] is False
    with pytest.raises(SamplerLoadFatal, match="every engine refused a release 3 times in a row"):
        loader(bad)
    assert [e.agent_loads for e in engines.values()] == [[1], [1]]  # judged once, never sent again
    failed = [f for n, f in events if n == LOAD_CHECK_FAILED_EVENT]
    assert [f["failures"] for f in failed] == [1, 2, 3] and [f["dispatched"] for f in failed] == [True, False, False]
    assert any(n == "rl_breaker" and f.get("name") == "sampler.load_failures" for n, f in events)
    # nothing attaches an engine to it either: a readmission is refused before any agent call
    with pytest.raises(Exception, match="every engine refused this release"):
        pool.member("e0").start(bad, 1)
    assert engines["e0"].prefetched == []


def test_a_good_release_after_a_refused_one_resets_the_count():
    pool, engines = _pool("e0", "e1")
    loader, _ = _loader(pool, max_consecutive_failures=3)
    for engine in engines.values():
        engine.load_errors[1] = _check_failed()
    for _ in range(2):
        with pytest.raises(ReleaseNotLoaded):
            loader(_release(1))
    pool.probe()
    loader(_release(2))
    assert loader.failures == 0 and pool.served_version() == 2 and pool.hold.condemned is None


def test_failures_that_are_not_about_the_release_are_not_counted():
    pool, engines = _pool("e0", "e1")
    loader, _ = _loader(pool)
    engines["e0"].load_errors[1] = ReleaseIncomplete("r1 is not on this node's disk")
    engines["e1"].load_errors[1] = EngineUnavailable("e1: no answer", status=0)
    with pytest.raises(ReleaseNotLoaded) as error:
        loader(_release(1))
    assert error.value.reason == ENGINES_FAILED and loader.failures == 0
    assert pool.served_version() == 0 and pool.hold.condemned is None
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
    assert error.value.reason == NO_ENGINE and loader.failures == 0 and pool.hold.condemned is None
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


def test_resolve_fans_the_fetch_out_and_takes_out_an_engine_past_the_quorum():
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
    assert pool.engine_states()["e1"]["state"] == DOWN and pool.engine_states()["e0"]["state"] == UP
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


def test_every_attach_resumes_the_server_and_one_that_stays_paused_stays_out():
    """A server left paused (an abort whose /resume failed only detached the adapter)
    answers /health and its agent reports checked: the attach resumes it, and an
    engine whose resume fails is not readmitted."""
    pool, engines = _pool("e0", "e1")
    assert [engines[e].resumes for e in ("e0", "e1")] == [1, 1]  # the pool's start
    engines["e1"].up = False
    pool.probe()
    engines["e1"].up = True
    engines["e1"].resume_error = EngineUnavailable("POST /resume: HTTP 0: connection reset", status=0)
    pool.probe()
    assert pool.engine_states()["e1"]["state"] == DOWN and engines["e1"].resumes == 1
    engines["e1"].resume_error = None
    pool.probe()
    assert pool.engine_states()["e1"]["state"] == UP and engines["e1"].resumes == 2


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
