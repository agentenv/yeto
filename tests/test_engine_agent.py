"""The engine agent of a session host's engine node: it fetches a release into the
node's cache, loads and checks it on the node's engine, restarts the engine on the
last ordered release when it exits, goes fatal after repeated failures, and serves
all of it over a loopback HTTP surface guarded by a shared secret."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import httpx
import pytest

from yeto.rl.adapters.sampler_engines.fake import FakeEngine
from yeto.rl.adapters.sampler_engines.from_spec import FACTORY
from yeto.rl.engine import engine_agent as ea
from yeto.rl.engine import engine_agent_entry as entry
from yeto.rl.engine.policy_release import (
    PolicyRelease,
    PolicyReleaseStore,
    ReleaseDigestMismatch,
    ReleaseIncomplete,
)
from yeto.rl.engine.release_delta import ReleaseDeltaError
from yeto.rl.engine.resume import CheckpointStore
from yeto.rl.engine.sampler_checks import PostLoadChecks
from yeto.rl.engine.sampler_engine import EngineUnavailable, SamplerEngineError

SECRET = "s3cret-agent"


@pytest.fixture(autouse=True)
def _no_download_spread(monkeypatch):
    monkeypatch.setenv("YETO_RL_RELEASE_SPREAD_S", "0")


class CrashableEngine(FakeEngine):
    """A fake engine whose process can die (``crash``) and whose starts / loads can fail."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.fail_always: str | None = None
        self.bad_names: set[str] = set()  # release directories whose weights answer far off (a bad release)
        self.fail_names: set[str] = set()  # release directories the engine fails to load

    def crash(self):
        self._version = None

    def _serve(self, release_dir, version, mode, *, detail=None):
        if self.fail_always is not None:
            raise SamplerEngineError(self.fail_always)
        if release_dir is not None and Path(release_dir).name in self.fail_names:
            self._version = None
            raise SamplerEngineError(f"{release_dir}: vllm exited with code 1 during start")
        report = super()._serve(release_dir, version, mode, detail=detail)
        self.probe_shift = 5.0 if release_dir is not None and Path(release_dir).name in self.bad_names else 0.0
        return report


def _checks(**kw):
    kw.setdefault("expected_expert_matrices", None)
    kw.setdefault("fixed_prompts", ())
    kw.setdefault("probe_pairs", (("Q", " 7"),))
    return PostLoadChecks(**kw)


class _Tape(list):
    def __call__(self, event, **fields):
        self.append({"event": event, **fields})

    def events(self, name=None):
        return [r for r in self if name is None or r["event"] == name]


def _write(directory: Path) -> None:
    (directory / "model.safetensors").write_text("weights")


def _store(tmp_path, versions=(1,)):
    releases = PolicyReleaseStore(CheckpointStore(tmp_path / "store"), keep=8, clock=lambda: 1.0)
    out = [releases.release(v, f"h{v}", _write) for v in versions]
    return releases, out


def _agent(releases, *, engine=None, tape=None, **kw):
    engine = engine or CrashableEngine()
    kw.setdefault("checks", _checks())
    agent = ea.EngineAgent(engine, releases, engine_id="e0", incarnation="inc1", emit=_Tape() if tape is None else tape, **kw)
    return agent, engine


def _record(release: PolicyRelease) -> dict:
    return ea.record_of(release)


def _wait_on_disk(agent, seq, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        ready = agent.ready(seq)
        if ready["on_disk"] or ready["error_kind"]:
            return ready
        time.sleep(0.01)
    raise AssertionError(f"seq {seq} never finished: {agent.ready(seq)}")


class FakeReleases:
    """The release store surface the agent uses, with scripted resolve errors."""

    def __init__(self, root: Path, latest: PolicyRelease | None = None, errors=None):
        self.root, self._latest, self.errors = root, latest, dict(errors or {})
        self.resolved: list[tuple[int, bool]] = []
        self.marked: list[int] = []
        self.serving = None

    def latest(self):
        return self._latest

    def resolve(self, release, *, from_store=False, only=None):
        self.resolved.append((release.seq, from_store))
        error = self.errors.get(release.seq)
        if error is not None:
            raise error
        directory = self.root / release.path
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "model.safetensors").write_text("w")
        return directory

    def mark_served(self, release):
        self.marked.append(release.seq)
        self.serving = release.path


def _release(seq, version=None):
    return PolicyRelease(seq=seq, version=seq if version is None else version, policy_hash=f"h{seq}",
                         path=f"r{seq}-v{seq if version is None else version}")


# ------------------------------------------------------------------ prefetch -> ready -> load
def test_prefetch_ready_load_serves_the_release_checked(tmp_path):
    releases, (r1,) = _store(tmp_path)
    tape = _Tape()
    agent, engine = _agent(releases, tape=tape)
    agent.boot()
    state = agent.state()
    assert state["served"] == {"seq": None, "version": 0, "policy_hash": None} and state["checked"]
    assert state["engine_id"] == "e0" and state["incarnation"] == "inc1"
    first = agent.prefetch(_record(r1))
    assert first["seq"] == 1 and first["known"]
    ready = _wait_on_disk(agent, 1)
    assert ready["on_disk"] and ready["error_kind"] is None and agent.state()["on_disk"] == [1]
    answer = agent.load(_record(r1))
    assert answer["state"]["served"] == {"seq": 1, "version": 1, "policy_hash": "h1"}
    assert answer["state"]["checked"] and answer["report"]["reload_mode"] == "in_place"
    assert engine.loads[-1] == (str(releases.root / r1.path), 1)
    assert releases.serving == r1.path  # a later download never prunes what the engine serves
    assert [r["event"] for r in tape.events("rl_engine_agent_loaded")] == ["rl_engine_agent_loaded"] * 2
    assert tape.events("rl_sampler_load_checked")  # the sampler's own load check record
    assert agent.mark_served(1)["marked"] == 1


def test_a_load_of_a_release_not_on_disk_is_refused_with_409(tmp_path):
    releases, (r1,) = _store(tmp_path)
    agent, engine = _agent(releases)
    agent.boot()
    with pytest.raises(ea.AgentError) as refused:
        agent.load(_record(r1))
    assert refused.value.status == 409 and refused.value.body["error_kind"] == ea.NOT_ON_DISK
    assert engine.loads == [(None, 0)] and agent.state()["checked"]


def test_a_release_refused_before_the_engine_is_touched_keeps_the_served_weights(tmp_path):
    releases = PolicyReleaseStore(CheckpointStore(tmp_path / "store"), keep=8, clock=lambda: 1.0)
    r1 = releases.release(1, "h1", _write, manifest={"expert_selection_sha256": "other"})
    agent, engine = _agent(releases, expected_selection_sha256="mine")
    agent.boot()
    agent.prefetch(_record(r1))
    _wait_on_disk(agent, 1)
    with pytest.raises(ea.AgentError) as refused:
        agent.load(_record(r1))
    assert refused.value.body["reason"] == "release_refused:expert_selection"
    assert refused.value.body["engine_touched"] is False
    state = agent.state()
    assert state["checked"] and state["served"]["version"] == 0 and state["ordered"]["version"] == 0


@pytest.mark.parametrize("error, kind, attach_status", [
    (ReleaseIncomplete("not all files yet"), ea.INCOMPLETE, 202),
    (ReleaseDigestMismatch("bytes differ", file="model-1.safetensors"), ea.DIGEST, 422),
    (ReleaseDeltaError("rebuild differs", file="model-2.safetensors"), ea.DELTA, 422),
    (OSError("connection reset"), ea.DOWNLOAD, 202),
])
def test_a_failed_fetch_says_why_in_ready(tmp_path, error, kind, attach_status):
    releases = FakeReleases(tmp_path / "cache", errors={1: error})
    agent, _ = _agent(releases)
    agent.boot()
    agent.prefetch(_record(_release(1)))
    ready = _wait_on_disk(agent, 1)
    assert ready["on_disk"] is False and ready["error_kind"] == kind
    if getattr(error, "file", None):
        assert ready["file"] == error.file
    status_or_error = None
    try:
        status_or_error, _ = agent.attach(_record(_release(1)), 1)
    except ea.AgentError as refused:
        status_or_error = refused.status
        assert refused.body["error_kind"] == kind
    assert status_or_error == attach_status


def test_a_digest_check_failure_on_disk_is_reported_and_not_loadable(tmp_path):
    releases = PolicyReleaseStore(CheckpointStore(tmp_path / "store"), keep=8, clock=lambda: 1.0)
    r1 = releases.release(1, "h1", _write)
    bad = PolicyRelease(**{**ea.record_of(r1), "file_sha256": {"model.safetensors": "0" * 64}})
    agent, _ = _agent(releases)
    agent.boot()
    agent.prefetch(ea.record_of(bad))
    ready = _wait_on_disk(agent, 1)
    assert ready["error_kind"] == ea.DIGEST and ready["file"] == "model.safetensors"
    with pytest.raises(ea.AgentError) as refused:
        agent.load(ea.record_of(bad))
    assert refused.value.status == 409


def test_one_download_at_a_time_and_the_newest_queued_follows(tmp_path):
    gate = threading.Event()

    class Slow(FakeReleases):
        def resolve(self, release, *, from_store=False, only=None):
            if release.seq == 1:
                gate.wait(5)
            return super().resolve(release, from_store=from_store)

    releases = Slow(tmp_path / "cache")
    agent, _ = _agent(releases)
    agent.boot()
    agent.prefetch(_record(_release(1)))
    queued = agent.prefetch(_record(_release(2)))
    assert queued["queued"] and not queued["on_disk"] and agent.state()["downloading"] == 1
    gate.set()
    assert _wait_on_disk(agent, 1)["on_disk"]
    assert _wait_on_disk(agent, 2)["on_disk"]
    assert [seq for seq, _ in releases.resolved] == [1, 2]


# ------------------------------------------------------------------ self-healing
def test_an_engine_that_exits_is_restarted_on_the_last_ordered_release(tmp_path):
    releases, (r1,) = _store(tmp_path)
    tape = _Tape()
    agent, engine = _agent(releases, tape=tape)
    agent.boot()
    agent.prefetch(_record(r1))
    _wait_on_disk(agent, 1)
    agent.load(_record(r1))
    assert agent.heal_once() is None  # serving: nothing to do
    engine.crash()
    assert agent.heal_once() == "restarted"
    state = agent.state()
    assert state["checked"] and state["served"]["seq"] == 1 and state["restarts"] == 1
    assert engine.loads[-1] == (str(releases.root / r1.path), 1)
    assert [r["event"] for r in tape if r["event"].startswith("rl_engine_agent_engine")] == [
        "rl_engine_agent_engine_exited", "rl_engine_agent_engine_restarted"]


def test_checked_stays_false_until_a_restart_passes_its_checks(tmp_path):
    releases, _ = _store(tmp_path)
    clock = _Clock()
    agent, engine = _agent(releases, max_consecutive_load_failures=5, clock=clock)
    agent.boot()
    engine.crash()
    engine.fail_always = "vllm exited with code 137 during start"
    assert agent.heal_once() == "failed"
    state = agent.state()
    assert state["checked"] is False and state["engine_exited"] and state["served"] is None
    engine.fail_always = None
    clock.now += ea.DEFAULT_HEAL_BACKOFF_S
    assert agent.heal_once() == "restarted"
    assert agent.state()["checked"] and agent.state()["served"]["version"] == 0


def test_consecutive_failures_make_the_agent_fatal(tmp_path):
    releases, _ = _store(tmp_path)
    fatal = []
    tape = _Tape()
    clock = _Clock()
    agent, engine = _agent(releases, tape=tape, max_consecutive_load_failures=3, on_fatal=fatal.append, clock=clock)
    agent.boot()
    engine.crash()
    engine.fail_always = "out of memory"
    outcomes = []
    for _ in range(3):
        outcomes.append(agent.heal_once())
        clock.now += ea.DEFAULT_HEAL_BACKOFF_MAX_S
    assert outcomes == ["failed", "failed", "failed"]
    assert fatal and "3 times in a row" in fatal[0]
    assert agent.fatal_event.is_set() and agent.state()["fatal"] and not agent.state()["checked"]
    assert tape.events("rl_engine_agent_fatal") and tape.events("rl_breaker")
    assert agent.heal_once() is None
    with pytest.raises(ea.AgentError) as down:
        agent.attach(None, 0)
    assert down.value.status == 503 and down.value.body["error_kind"] == ea.FATAL


def test_the_monitor_heals_on_its_own(tmp_path):
    releases, _ = _store(tmp_path)
    agent, engine = _agent(releases, poll_s=0.02)
    agent.boot()
    agent.start_monitor()
    try:
        engine.crash()
        deadline = time.monotonic() + 5
        while agent.state()["restarts"] == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert agent.state()["restarts"] == 1 and agent.state()["checked"]
    finally:
        agent.stop()
    assert engine.stopped


# ------------------------------------------------------------------ start_on_latest
def test_start_on_latest_resolves_the_newest_release_on_the_node(tmp_path):
    releases = FakeReleases(tmp_path / "cache", latest=_release(3))
    tape = _Tape()
    agent, engine = _agent(releases, tape=tape, start_on_latest=True)
    agent.boot()
    assert releases.resolved == [(3, False)]
    assert engine.loads == [(str(tmp_path / "cache" / "r3-v3"), 3)]
    state = agent.state()
    assert state["served"] == {"seq": 3, "version": 3, "policy_hash": "h3"} and state["checked"]
    assert tape.events("rl_engine_agent_start_on_latest")[0]["base_version"] == 3
    status, _ = agent.attach(None, 3)  # the host starts the pool on the version it read
    assert status == 200 and len(engine.loads) == 1
    with pytest.raises(ea.AgentError) as mismatch:
        agent.attach(None, 0)
    assert mismatch.value.status == 409 and mismatch.value.body["error_kind"] == ea.VERSION_MISMATCH


def test_start_on_latest_without_a_release_starts_on_the_base(tmp_path):
    releases = FakeReleases(tmp_path / "cache")
    agent, engine = _agent(releases, start_on_latest=True, base_version=0)
    agent.boot()
    assert releases.resolved == [] and engine.loads == [(None, 0)]


def test_a_start_that_fails_its_checks_is_an_agent_start_error(tmp_path):
    releases, _ = _store(tmp_path)
    engine = CrashableEngine()
    engine.fail_always = "no cards"
    agent, _ = _agent(releases, engine=engine)
    with pytest.raises(ea.AgentStartError, match="start checks"):
        agent.boot()


# ------------------------------------------------------------------ http surface
def _serve(agent, *, debug=False):
    server = entry.make_server(agent, port=0, secret=SECRET, debug=debug)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def _call(url, method, path, body=None, secret=SECRET):
    headers = {} if secret is None else {ea.SECRET_HEADER: secret}
    response = httpx.request(method, url + path, json=body, headers=headers, timeout=10, trust_env=False)
    return response.status_code, response.json()


def test_http_routes_need_the_secret(tmp_path):
    releases, (r1,) = _store(tmp_path)
    agent, _ = _agent(releases)
    agent.boot()
    server, url = _serve(agent)
    try:
        assert _call(url, "GET", "/agent/state", secret=None)[0] == 401
        assert _call(url, "GET", "/agent/state", secret="wrong")[0] == 403
        assert _call(url, "POST", "/agent/load", {"record": _record(r1)}, secret="wrong")[0] == 403
        status, state = _call(url, "GET", "/agent/state")
        assert status == 200 and state["checked"] and state["engine_id"] == "e0"
        assert _call(url, "POST", "/agent/load", {"record": _record(r1)}) [0] == 409
        status, ready = _call(url, "POST", "/agent/prefetch", {"record": _record(r1)})
        assert status == 202 and ready["seq"] == 1
        _wait_on_disk(agent, 1)
        status, ready = _call(url, "GET", "/agent/ready?seq=1")
        assert status == 200 and ready["on_disk"]
        status, loaded = _call(url, "POST", "/agent/load", {"record": _record(r1)})
        assert status == 200 and loaded["state"]["served"]["seq"] == 1
        assert _call(url, "POST", "/agent/mark_served", {"seq": 1})[0] == 200
        assert _call(url, "POST", "/agent/mark_served", {"seq": 7})[0] == 409
        assert _call(url, "POST", "/agent/load", {"record": "nope"})[0] == 400
        assert _call(url, "GET", "/agent/ready?seq=x")[0] == 400
        assert _call(url, "GET", "/nothing")[0] == 404
    finally:
        server.shutdown()
        server.server_close()


def test_the_debug_kill_endpoint_is_off_by_default(tmp_path):
    releases, _ = _store(tmp_path)
    agent, engine = _agent(releases)
    agent.boot()
    server, url = _serve(agent)
    try:
        assert _call(url, "POST", "/agent/debug/kill-engine")[0] == 404
        assert engine.served_version() == 0
    finally:
        server.shutdown()
        server.server_close()
    server, url = _serve(agent, debug=True)
    try:
        status, answer = _call(url, "POST", "/agent/debug/kill-engine")
        assert status == 200 and answer["killed"] == "crash()" and engine.served_version() is None
        assert agent.heal_once() == "restarted"
    finally:
        server.shutdown()
        server.server_close()
    assert entry.debug_enabled({"YETO_ENGINE_AGENT_DEBUG": "1"}) and not entry.debug_enabled({})


def test_the_server_binds_loopback_only(tmp_path):
    releases, _ = _store(tmp_path)
    agent, _ = _agent(releases)
    with pytest.raises(entry.AgentSpecError, match="127.0.0.1"):
        entry.make_server(agent, port=0, secret=SECRET, host="0.0.0.0")
    with pytest.raises(entry.AgentSpecError, match="binds 127.0.0.1 only"):
        entry.agent_settings({"engine_agent": {"engine_id": "e0", "port": 1, "secret": {"path": "x"},
                                               "host": "0.0.0.0"}})


# ------------------------------------------------------------------ the process entry
def _spec(tmp_path, **extra):
    secret = tmp_path / "agent.secret"
    secret.write_text(SECRET + "\n")
    store = tmp_path / "store"
    store.mkdir(exist_ok=True)
    spec = {"engine": {"factory": FACTORY, "adapter": "fake", "kwargs": {"expert_matrices": None}},
            "store": str(store), "event_tape": str(tmp_path / "tapes" / "agent.jsonl"),
            "checks": {"expected_expert_matrices": None, "fixed_prompts": [], "probe_pairs": [["Q", " 7"]]},
            "engine_agent": {"engine_id": "e0", "port": 0, "secret": {"path": str(secret)}, "poll_s": 0.05}}
    spec.update(extra)
    return spec


def test_run_serves_until_stopped_and_writes_its_tape(tmp_path):
    spec = _spec(tmp_path)
    stop = threading.Event()
    bound = {}
    codes = []
    thread = threading.Thread(target=lambda: codes.append(entry.run(
        spec, environ={}, incarnation="inc9", stop=stop, resource_sampler=lambda emit: None,
        on_server=lambda server, agent: bound.update(url=f"http://127.0.0.1:{server.server_address[1]}",
                                                     agent=agent))), daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while (not bound or not bound["agent"].state()["checked"]) and time.monotonic() < deadline:
        time.sleep(0.01)
    status, state = _call(bound["url"], "GET", "/agent/state")
    assert status == 200 and state["checked"] and state["incarnation"] == "inc9"
    stop.set()
    thread.join(10)
    assert codes == [0]
    tape = tmp_path / "tapes" / "agent.inc9.jsonl"
    events = [json.loads(line)["event"] for line in tape.read_text().splitlines()]
    assert "rl_engine_agent_start" in events and "rl_sampler_load_checked" in events


def test_run_exits_one_when_the_engine_does_not_start_checked(tmp_path):
    spec = _spec(tmp_path)
    engine = CrashableEngine(expert_matrices=None)
    engine.fail_always = "no cards"
    code = entry.run(spec, environ={}, incarnation="inc2", engine=engine, resource_sampler=lambda emit: None)
    assert code == entry.FATAL_EXIT_CODE


def test_run_refuses_a_spec_without_the_agent_section_or_secret(tmp_path):
    spec = _spec(tmp_path)
    del spec["engine_agent"]
    with pytest.raises(entry.AgentSpecError, match="engine_agent"):
        entry.run(spec, environ={})
    spec = _spec(tmp_path)
    Path(spec["engine_agent"]["secret"]["path"]).write_text("  \n")
    with pytest.raises(entry.AgentSpecError, match="empty"):
        entry.run(spec, environ={})


def test_the_score_centering_environment_check_runs_on_the_node(tmp_path):
    spec = _spec(tmp_path, rollout_fields={"top_logprobs_num": 4},
                 sampling={"max_tokens": 8, "temperature": 0.7})
    spec["engine"]["kwargs"]["top_logprobs_num"] = 4
    with pytest.raises(entry.AgentSpecError, match="score_centering"):
        entry.run(spec, environ={}, resource_sampler=lambda emit: None)


# ------------------------------------------------------------------ review fixes
class _Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def _loaded(agent, release):
    agent.prefetch(_record(release))
    _wait_on_disk(agent, int(release.seq))


def test_a_release_that_fails_its_checks_is_rolled_back_and_never_makes_the_agent_fatal(tmp_path):
    releases, rs = _store(tmp_path, versions=(1, 2, 3, 4))
    tape = _Tape()
    agent, engine = _agent(releases, tape=tape, checks=_checks(max_probe_jump=0.01), max_consecutive_load_failures=3)
    agent.boot()
    engine.bad_names = {r.path for r in rs}  # every release answers far off: the releases are bad, not the engine
    for release in rs:
        _loaded(agent, release)
        with pytest.raises(ea.AgentError) as failed:
            agent.load(_record(release))
        body = failed.value.body
        assert failed.value.status == 422 and body["reason"] == "check_failed:logprob_probe"
        assert body["engine_touched"] is True and body["release_error"] is True
        assert body["rolled_back"] == {"seq": None, "version": 0, "policy_hash": None}
        state = agent.state()
        assert state["checked"] and state["served"]["version"] == 0 and state["ordered"]["version"] == 0
    assert agent.fatal is None and not tape.events("rl_breaker")  # 4 bad releases > the 3 failures limit
    assert engine.loads[-1] == (None, 0)  # restarted on the start weights after the last one


def test_a_known_bad_release_is_refused_without_running_the_loader(tmp_path):
    releases = PolicyReleaseStore(CheckpointStore(tmp_path / "store"), keep=8, clock=lambda: 1.0)
    r1 = releases.release(1, "h1", _write, manifest={"expert_selection_sha256": "other"})
    tape = _Tape()
    agent, engine = _agent(releases, tape=tape, expected_selection_sha256="mine")
    agent.boot()
    _loaded(agent, r1)
    with pytest.raises(ea.AgentError):
        agent.load(_record(r1))
    failed_checks = len(tape.events("sampler_load_check_failed"))
    for call in (lambda: agent.load(_record(r1)), lambda: agent.attach(_record(r1), 1)):
        with pytest.raises(ea.AgentError) as again:
            call()
        assert again.value.status == 422 and again.value.body["reason"] == "release_refused:expert_selection"
        assert again.value.body["fields"]["known_bad"] is True and again.value.body["engine_touched"] is False
    assert len(tape.events("sampler_load_check_failed")) == failed_checks  # the loader did not run again
    assert agent.state()["bad_releases"] == [{"seq": 1, "path": r1.path, "policy_hash": "h1",
                                             "reason": "release_refused:expert_selection"}]


@pytest.mark.parametrize("how", ["refused_by_checks", "fetch_failed"])
def test_start_on_latest_falls_back_to_the_base_when_the_newest_release_is_bad(tmp_path, how):
    errors = {3: ReleaseDigestMismatch("bytes differ", file="m.safetensors")} if how == "fetch_failed" else {}
    releases = FakeReleases(tmp_path / "cache", latest=_release(3), errors=errors)
    tape = _Tape()
    agent, engine = _agent(releases, tape=tape, start_on_latest=True)
    engine.fail_names = {"r3-v3"}
    agent.boot()  # no AgentStartError: the node serves its base and says why
    state = agent.state()
    assert state["checked"] and state["served"] == {"seq": None, "version": 0, "policy_hash": None}
    fallback = tape.events("rl_engine_agent_start_fallback")
    assert fallback and fallback[0]["seq"] == 3 and fallback[0]["reason"]
    assert agent.attach(None, 0)[0] == 200


def test_an_unexpected_error_before_the_engine_is_touched_keeps_the_served_release(tmp_path):
    releases, (r1,) = _store(tmp_path)
    agent, engine = _agent(releases)
    agent.boot()
    _loaded(agent, r1)
    real = agent.loader.__class__.__call__

    def no_space(self, release, directory):
        raise OSError(28, "No space left on device")  # e.g. the overlay of a partial release

    agent.loader.__class__.__call__ = no_space
    try:
        with pytest.raises(ea.AgentError) as failed:
            agent.load(_record(r1))
    finally:
        agent.loader.__class__.__call__ = real
    assert failed.value.status == 500 and failed.value.body["engine_touched"] is False
    state = agent.state()
    assert state["checked"] and state["served"]["version"] == 0 and state["ordered"]["version"] == 0
    assert state["heal_failures"] == 1  # a node-side failure: counted


def test_an_unexpected_error_after_the_engine_is_touched_restarts_the_served_release(tmp_path):
    releases, (r1,) = _store(tmp_path)
    agent, engine = _agent(releases)
    agent.boot()
    _loaded(agent, r1)
    real_load = engine.load

    def broken(release_dir, version):
        engine._version = None
        raise RuntimeError("worker died mid-reload")

    engine.load = broken
    with pytest.raises(ea.AgentError):
        agent.load(_record(r1))
    engine.load = real_load
    state = agent.state()
    assert state["checked"] is False and state["ordered"]["version"] == 0  # not the release that broke it
    assert agent.heal_once() == "restarted"
    assert agent.state()["checked"] and agent.state()["served"]["version"] == 0


def test_repeated_node_side_errors_make_the_agent_fatal(tmp_path):
    releases, rs = _store(tmp_path, versions=(1, 2, 3))
    fatal = []
    agent, _ = _agent(releases, max_consecutive_load_failures=3, on_fatal=fatal.append)
    agent.boot()
    for release in rs:
        _loaded(agent, release)
    real = agent.loader.__class__.__call__
    agent.loader.__class__.__call__ = lambda self, release, directory: (_ for _ in ()).throw(OSError(28, "full"))
    try:
        for release in rs:
            with pytest.raises(ea.AgentError):
                agent.load(_record(release))
    finally:
        agent.loader.__class__.__call__ = real
    assert fatal and agent.fatal is not None


def test_a_download_never_prunes_the_release_being_loaded_nor_mark_served_during_a_load(tmp_path):
    from yeto.rl.engine.object_store import DirectoryObjectStore

    root = tmp_path / "bucket"
    store = CheckpointStore(root)
    store.objects = DirectoryObjectStore(root)
    releases = PolicyReleaseStore(store, keep=8, clock=lambda: 1.0, cache_dir=tmp_path / "cache")
    r1, r2, r3 = (releases.release(v, f"h{v}", _write) for v in (1, 2, 3))
    agent, engine = _agent(releases)
    agent.boot()
    _loaded(agent, r1)
    agent.load(_record(r1))
    _loaded(agent, r2)
    entered, gate = threading.Event(), threading.Event()
    real_load = engine.load

    def slow_load(release_dir, version):
        entered.set()
        gate.wait(10)
        assert Path(release_dir).is_dir(), "the release being loaded was pruned"
        return real_load(release_dir, version)

    engine.load = slow_load
    done = []
    loading = threading.Thread(target=lambda: done.append(agent.load(_record(r2))), daemon=True)
    loading.start()
    assert entered.wait(10)
    agent.prefetch(_record(r3))
    _wait_on_disk(agent, 3)  # this download prunes the cache
    assert (tmp_path / "cache" / r2.path).is_dir()
    marked = []
    marking = threading.Thread(target=lambda: marked.append(_try(agent.mark_served, 1)), daemon=True)
    marking.start()
    marking.join(0.3)
    assert not marked  # waits for the load
    gate.set()
    loading.join(10)
    marking.join(10)
    assert done and done[0]["state"]["served"]["seq"] == 2
    assert marked == [409]  # the engine serves r2 now


def _try(call, *args):
    try:
        call(*args)
        return 200
    except ea.AgentError as error:
        return error.status


def test_attach_during_the_boot_answers_202_without_waiting(tmp_path):
    releases, (r1,) = _store(tmp_path)
    gate = threading.Event()

    class SlowStart(CrashableEngine):
        def start(self, release_dir, version):
            gate.wait(10)
            return super().start(release_dir, version)

    agent, engine = _agent(releases, engine=SlowStart())
    status, answer = agent.attach(None, 0)
    assert status == 202 and answer["ready"]["booting"] is True
    booting = threading.Thread(target=agent.boot, daemon=True)
    booting.start()
    began = time.monotonic()
    assert agent.attach(_record(r1), 1)[0] == 202 and time.monotonic() - began < 2
    gate.set()
    booting.join(10)
    assert agent.attach(None, 0)[0] == 200


def test_heal_backs_off_and_counts_its_own_failures(tmp_path):
    releases, _ = _store(tmp_path)
    clock = _Clock()
    fatal = []
    agent, engine = _agent(releases, clock=clock, max_heal_failures=4, heal_backoff_s=5.0, heal_backoff_max_s=20.0,
                           on_fatal=fatal.append)
    agent.boot()
    engine.crash()
    engine.fail_always = "vllm exited with code 137 during start"
    assert agent.heal_once() == "failed"
    assert agent.heal_once() is None  # backing off
    clock.now += 5.0
    assert agent.heal_once() == "failed"
    clock.now += 14.0
    assert agent.heal_once() is None
    clock.now += 1.0
    assert agent.heal_once() == "failed"
    clock.now += 19.0
    assert agent.heal_once() is None  # capped at 20 s
    clock.now += 1.0
    assert agent.heal_once() == "failed" and fatal and agent.state()["heal_failures"] == 4


def test_a_successful_heal_resets_the_backoff(tmp_path):
    releases, _ = _store(tmp_path)
    clock = _Clock()
    agent, engine = _agent(releases, clock=clock, max_heal_failures=3, heal_backoff_s=5.0)
    agent.boot()
    engine.crash()
    engine.fail_always = "out of memory"
    assert agent.heal_once() == "failed"
    engine.fail_always = None
    clock.now += 5.0
    assert agent.heal_once() == "restarted" and agent.state()["heal_failures"] == 0
    engine.crash()
    assert agent.heal_once() == "restarted"  # no backoff left


def test_the_default_liveness_probe_passes_on_a_serving_engine(tmp_path):
    engine = CrashableEngine()
    engine.start(None, 0)
    ea.engine_liveness(engine, 5.0)
    engine.crash()
    with pytest.raises(SamplerEngineError):
        ea.engine_liveness(engine, 5.0)


def test_load_answers_the_state_taken_under_the_op_lock(tmp_path):
    releases, (r1,) = _store(tmp_path)
    agent, engine = _agent(releases)
    agent.boot()
    _loaded(agent, r1)
    lock = agent._op

    class Racy:
        """The op lock; right after a release another operation changes the state."""

        def __enter__(self):
            lock.acquire()

        def __exit__(self, *exc):
            lock.release()
            with agent._lock:
                agent.served = None

        def acquire(self, *a, **kw):
            return lock.acquire(*a, **kw)

        def release(self):
            lock.release()

        def locked(self):
            return lock.locked()

    agent._op = Racy()
    answer = agent.load(_record(r1))
    assert answer["state"]["served"]["seq"] == 1


def test_boot_waits_for_a_download_already_running(tmp_path):
    gate = threading.Event()

    class Slow(FakeReleases):
        def resolve(self, release, *, from_store=False, only=None):
            if release.seq == 9:
                gate.wait(10)
            return super().resolve(release, from_store=from_store)

    releases = Slow(tmp_path / "cache", latest=_release(3))
    agent, engine = _agent(releases, start_on_latest=True)
    agent.prefetch(_record(_release(9)))  # the host's prefetch arrived before the boot
    threading.Timer(0.2, gate.set).start()
    agent.boot()
    assert agent.state()["served"]["seq"] == 3 and engine.loads == [(str(tmp_path / "cache" / "r3-v3"), 3)]


class _Spawning(CrashableEngine):
    """An engine whose start blocks until ``proceed`` and whose stop really stops it
    (a server process that exists until stopped)."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.entered = threading.Event()
        self.proceed = threading.Event()
        self.block = False

    def start(self, release_dir, version):
        if self.block:
            self.entered.set()
            if not self.proceed.wait(10):
                raise SamplerEngineError("start timed out")
        return super().start(release_dir, version)

    def stop(self):
        super().stop()
        self._version = None
        self.proceed.set()


def test_stop_during_a_heal_leaves_no_engine_running(tmp_path):
    releases, _ = _store(tmp_path)
    engine = _Spawning()
    agent, _ = _agent(releases, engine=engine, stop_wait_s=5.0)
    agent.boot()
    engine.crash()
    engine.block = True
    healing = threading.Thread(target=agent.heal_once, daemon=True)
    healing.start()
    assert engine.entered.wait(10)
    agent.stop()
    healing.join(10)
    assert engine.served_version() is None  # the start that raced the stop was stopped too


def test_a_stop_signal_during_the_boot_ends_the_process(tmp_path):
    spec = _spec(tmp_path)
    engine = _Spawning(expert_matrices=None)
    engine.block = True
    stop = threading.Event()
    codes = []
    thread = threading.Thread(target=lambda: codes.append(entry.run(
        spec, environ={}, incarnation="inc3", engine=engine, stop=stop, resource_sampler=lambda emit: None)),
        daemon=True)
    thread.start()
    assert engine.entered.wait(10)
    stop.set()
    thread.join(5)
    assert codes == [0] and engine.served_version() is None


def _raw(url, request: bytes, timeout=3.0):
    import socket

    host, port = url.removeprefix("http://").split(":")
    sock = socket.create_connection((host, int(port)), timeout=timeout)
    try:
        sock.sendall(request)
        data = b""
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                return data, True
            data += chunk
            if b"\r\n\r\n" in data:
                head, _, body = data.partition(b"\r\n\r\n")
                length = int(next((line.split(b":")[1] for line in head.split(b"\r\n")
                                   if line.lower().startswith(b"content-length")), b"0"))
                if len(body) >= length:
                    try:
                        closed = sock.recv(1) == b""
                    except TimeoutError:
                        closed = False
                    return data, closed
    finally:
        sock.close()


@pytest.mark.parametrize("length, status", [(b"-1", b"400"), (b"abc", b"400"), (b"99999999999", b"413")])
def test_a_bad_content_length_is_refused_and_the_connection_closed(tmp_path, length, status):
    releases, _ = _store(tmp_path)
    agent, _ = _agent(releases)
    agent.boot()
    server, url = _serve(agent)
    try:
        request = (b"POST /agent/load HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                   + f"{ea.SECRET_HEADER}: {SECRET}\r\n".encode() + b"Content-Length: " + length + b"\r\n\r\n")
        data, closed = _raw(url, request)
        assert data.split(b" ")[1] == status and closed
    finally:
        server.shutdown()
        server.server_close()


def test_extra_arguments_exit_with_the_usage_code_not_the_spec_code(tmp_path):
    spec = tmp_path / "spec.json"
    spec.write_text("{}")
    assert entry.main(["--spec", str(spec), "--bogus"]) == entry.USAGE_EXIT_CODE != entry.SPEC_EXIT_CODE


def test_the_store_credentials_are_kept_from_the_engine_server(tmp_path):
    from types import SimpleNamespace

    spec = _spec(tmp_path)
    engine = CrashableEngine(expert_matrices=None)
    engine.config = SimpleNamespace(extra_env={"VLLM_LOGGING_LEVEL": "INFO"}, base_dir=None)
    environ = {"AWS_ACCESS_KEY_ID": "id", "AWS_SECRET_ACCESS_KEY": "secret", "HOME": "/root",
               "YETO_RL_STORE_S3_SECRET_ACCESS_KEY": "s2"}
    entry.build_agent(spec, environ=environ, incarnation="i", emit=_Tape(), engine=engine,
                      releases=FakeReleases(tmp_path / "cache"))
    assert engine.config.extra_env == {"VLLM_LOGGING_LEVEL": "INFO", "AWS_ACCESS_KEY_ID": "",
                                       "AWS_SECRET_ACCESS_KEY": "", "YETO_RL_STORE_S3_SECRET_ACCESS_KEY": ""}


@pytest.mark.parametrize("where", ["environ", "extra_args", "extra_env"])
def test_the_score_centering_check_reads_the_engine_environment_and_args(tmp_path, where):
    spec = _spec(tmp_path, rollout_fields={"top_logprobs_num": 4},
                 sampling={"max_tokens": 8, "temperature": 1.0})
    spec["engine"]["kwargs"]["top_logprobs_num"] = 4
    environ = {}
    if where == "environ":
        environ = {"SGLANG_RETURN_ORIGINAL_LOGPROB": "1"}
    elif where == "extra_args":
        spec["engine"]["server"] = {"extra_args": ["--logprobs-mode=processed_logprobs"]}
    else:
        spec["engine"]["server"] = {"extra_env": {"SGLANG_RETURN_ORIGINAL_LOGPROB": "true"}}
    engine = CrashableEngine(expert_matrices=None, top_logprobs_num=4)
    with pytest.raises(entry.AgentSpecError, match="score_centering"):
        entry.build_agent(spec, environ=environ, incarnation="i", emit=_Tape(), engine=engine,
                          releases=FakeReleases(tmp_path / "cache"))
    entry.build_agent(_spec(tmp_path, rollout_fields={"top_logprobs_num": 4},
                            sampling={"max_tokens": 8, "temperature": 1.0}),
                      environ={}, incarnation="i", emit=_Tape(), engine=engine,
                      releases=FakeReleases(tmp_path / "cache"))  # neutral: accepted


def test_the_resource_sampler_carries_the_vram_watch_of_the_breakers(tmp_path, monkeypatch):
    from yeto.rl.engine import telemetry
    from yeto.rl.engine.vram_guard import VramWatch

    seen = {}

    class Sampler:
        def __init__(self, emit, *, vram_watch=None, **kw):
            seen.update(vram_watch=vram_watch, kw=kw, emit=emit)

        def start(self):
            return self

    monkeypatch.setattr(telemetry, "ResourceSampler", Sampler)
    spec = _spec(tmp_path, breakers={"sampler": {"vram_guard": {"high_frac_ratio": 0.9, "interval_s": 7}}})
    tape = _Tape()
    started = entry.default_resource_sampler(spec)(tape)
    assert isinstance(started, Sampler) and isinstance(seen["vram_watch"], VramWatch)
    assert seen["vram_watch"].high_frac == 0.9 and seen["kw"] == {"interval_s": 7}
    seen["emit"]("rl_resource_sample", cards=[])
    assert tape.events("rl_resource_sample")


def test_heal_restarts_a_real_server_engine_that_exited(tmp_path):
    from yeto.rl.adapters.sampler_engines.server import ServerConfig, ServerEngine

    class Proc:
        pid = -1

        def __init__(self):
            self.code = None

        def poll(self):
            return self.code

        def send_signal(self, sig):
            self.code = -15

        def wait(self, timeout=None):
            return self.code

        def kill(self):
            self.code = -9

    procs = []

    class Server(ServerEngine):
        ENGINE = "srv"

        def argv(self, model_dir):
            return ["serve", str(model_dir)]

        def preflight(self, model_dir):
            return None

    def spawn(argv, env):
        procs.append((Proc(), argv))
        return procs[-1][0]

    class NoChecks:
        def run(self, engine, *, expected_experts):
            return []

        def accept(self):
            return None

    config = ServerConfig(base_dir=tmp_path / "base", card_model="cpu", device_family="cpu", engine_version="0",
                          precision="bf16", quant_scheme="bf16", topology="tp1", max_model_len=16)
    engine = Server(config, spawn=spawn, http=lambda *a: (200, {}), sleep=lambda s: None)
    releases, (r1,) = _store(tmp_path)
    agent, _ = _agent(releases, engine=engine, checks=NoChecks())
    agent.boot()
    _loaded(agent, r1)
    agent.load(_record(r1))  # not in place: a restart on the release
    assert len(procs) == 2 and engine.served_version() == 1
    procs[-1][0].code = 137  # the server exits on its own
    assert agent.heal_once() == "restarted"
    assert engine.last_exit["code"] == 137 and len(procs) == 3 and procs[-1][1][-1].endswith(r1.path)
    assert agent.state()["checked"] and engine.served_version() == 1


def test_the_launcher_reports_an_agent_that_dies_at_start(tmp_path):
    import importlib.util
    import os
    import subprocess
    import sys

    if any(importlib.util.find_spec(m) is None for m in ("safetensors", "boto3", "httpx")):
        pytest.skip("the launcher's module check needs safetensors, boto3 and httpx")
    script = Path(__file__).resolve().parents[1] / "scripts" / "sampler_node" / "run_engine_agent.sh"
    secret = tmp_path / "agent.secret"
    secret.write_text("x")
    secret.chmod(0o600)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"engine_agent": {"secret": {"path": str(secret)}}}))
    python = tmp_path / "python"
    python.write_text(f'#!/usr/bin/env bash\nif [ "$1" = "-m" ]; then echo "boom at start" >&2; exit 3; fi\n'
                      f'exec "{sys.executable}" "$@"\n')
    python.chmod(0o755)
    log = tmp_path / "agent.log"
    out = subprocess.run(["bash", str(script), "--spec", str(spec), "--python", str(python), "--log", str(log)],
                         capture_output=True, text=True, timeout=60,
                         env={**os.environ, "YETO_ENGINE_AGENT_START_CHECK_S": "1"})
    assert out.returncode == 3, out
    assert "started engine agent" not in out.stdout and "boom at start" in out.stdout + out.stderr


# ------------------------------------------------------------------ second review round
def test_a_crash_and_a_failed_restart_never_blacklist_the_served_release(tmp_path):
    releases, (r1,) = _store(tmp_path)
    clock = _Clock()
    agent, engine = _agent(releases, clock=clock, max_heal_failures=9)
    agent.boot()
    _loaded(agent, r1)
    agent.load(_record(r1))
    engine.crash()
    engine.fail_always = "vllm exited with code 137 during start"
    assert agent.heal_once() == "failed"
    status, answer = agent.attach(_record(r1), 1)  # the host's rejoin during the backoff
    assert status == 202 and answer["ready"]["engine_exited"]
    engine.fail_always = None
    clock.now += 60.0
    assert agent.heal_once() == "restarted"
    assert agent.attach(_record(r1), 1)[0] == 200 and agent.state()["bad_releases"] == []


def test_an_engine_crash_while_loading_a_release_does_not_blacklist_it(tmp_path):
    releases, (r1, r2) = _store(tmp_path, versions=(1, 2))
    agent, engine = _agent(releases, max_heal_failures=9)
    agent.boot()
    _loaded(agent, r1)
    agent.load(_record(r1))
    _loaded(agent, r2)
    engine.fail_names = {r2.path}  # exit 137 while loading r2: the engine's error, not r2's
    with pytest.raises(ea.AgentError) as failed:
        agent.load(_record(r2))
    assert failed.value.body["reason"] == "check_failed:load" and failed.value.body["release_error"] is False
    assert agent.state()["bad_releases"] == [] and agent.state()["ordered"]["seq"] == 1
    engine.fail_names = set()
    assert agent.heal_once() == "restarted" and agent.state()["served"]["seq"] == 1
    assert agent.load(_record(r2))["state"]["served"]["seq"] == 2


def test_a_check_that_fails_because_the_engine_went_away_is_the_engines_error(tmp_path):
    releases, (r1,) = _store(tmp_path)
    agent, engine = _agent(releases, max_heal_failures=9)
    agent.boot()
    _loaded(agent, r1)
    real_score = engine.score

    def gone(*a, **kw):
        engine._version = None
        raise EngineUnavailable("vllm at http://127.0.0.1:8000: no answer", status=0)

    engine.score = gone
    with pytest.raises(ea.AgentError) as failed:
        agent.load(_record(r1))
    engine.score = real_score
    assert failed.value.body["reason"] == "check_failed:checks" and failed.value.body["release_error"] is False
    assert agent.state()["bad_releases"] == []


def test_attach_to_an_engine_that_died_unnoticed_answers_202(tmp_path):
    releases, (r1,) = _store(tmp_path)
    agent, engine = _agent(releases)
    agent.boot()
    _loaded(agent, r1)
    agent.load(_record(r1))
    engine.crash()  # the monitor has not looked yet
    status, answer = agent.attach(_record(r1), 1)
    assert status == 202 and answer["ready"]["engine_exited"] and not agent.state()["checked"]
    with pytest.raises(ea.AgentError) as down:
        agent.load(_record(r1))
    assert down.value.status == 503


def test_boot_falls_back_to_the_base_on_any_error_of_the_newest_release(tmp_path):
    releases = FakeReleases(tmp_path / "cache", latest=_release(3))
    tape = _Tape()
    agent, engine = _agent(releases, tape=tape, start_on_latest=True)
    real = agent.loader.__class__.__call__

    def broken_index(self, release, directory):
        raise KeyError("weight_map")  # an index the overlay cannot read

    agent.loader.__class__.__call__ = broken_index
    try:
        agent.boot()
    finally:
        agent.loader.__class__.__call__ = real
    assert agent.state()["served"] == {"seq": None, "version": 0, "policy_hash": None} and agent.state()["checked"]
    assert "KeyError" in tape.events("rl_engine_agent_start_fallback")[0]["reason"]
    assert agent.state()["heal_failures"] == 0


def test_the_same_untouched_error_of_one_release_counts_once_then_makes_it_bad(tmp_path):
    releases, (r1,) = _store(tmp_path)
    fatal = []
    agent, _ = _agent(releases, max_consecutive_load_failures=3, on_fatal=fatal.append)
    agent.boot()
    _loaded(agent, r1)
    real = agent.loader.__class__.__call__
    agent.loader.__class__.__call__ = lambda self, release, directory: (_ for _ in ()).throw(ValueError("bad index"))
    try:
        statuses = []
        for _ in range(5):  # the host's rejoin asks again and again
            try:
                agent.attach(_record(r1), 1)
            except ea.AgentError as error:
                statuses.append(error.status)
    finally:
        agent.loader.__class__.__call__ = real
    assert statuses == [500, 500, 422, 422, 422] and not fatal
    assert agent.state()["heal_failures"] == 1 and agent.state()["bad_releases"][0]["seq"] == 1


def test_a_heal_that_fails_before_touching_the_engine_backs_off_too(tmp_path):
    releases, _ = _store(tmp_path)
    clock = _Clock()
    agent, engine = _agent(releases, clock=clock, max_heal_failures=9)
    agent.boot()
    engine.crash()
    real_start = agent.loader.start
    agent.loader.start = lambda directory, version, release=None: (_ for _ in ()).throw(OSError(28, "full"))
    assert agent.heal_once() == "failed"
    assert agent.heal_once() is None  # backing off, not again at the next look
    assert agent.attach(None, 0)[0] == 202
    agent.loader.start = real_start
    clock.now += 60.0
    assert agent.heal_once() == "restarted"


def test_the_agent_refuses_an_engine_that_cannot_reload_in_place(tmp_path):
    spec = _spec(tmp_path)
    with pytest.raises(entry.AgentSpecError, match="in_place_reload"):
        entry.build_agent(spec, environ={}, incarnation="i", emit=_Tape(),
                          engine=CrashableEngine(expert_matrices=None, in_place=False),
                          releases=FakeReleases(tmp_path / "cache"))


def test_a_broken_reload_restarts_the_previous_release_instead_of_reloading_in_place(tmp_path):
    releases, (r1, r2) = _store(tmp_path, versions=(1, 2))
    agent, engine = _agent(releases, max_heal_failures=9)
    agent.boot()
    for release in (r1, r2):
        _loaded(agent, release)
    agent.load(_record(r1))
    real_load = engine.load

    def broken(release_dir, version):
        engine._version = None
        raise RuntimeError("worker died mid-reload")

    engine.load = broken
    with pytest.raises(ea.AgentError):
        agent.load(_record(r2))
    engine.load = real_load
    assert agent.heal_once() == "restarted"
    assert agent.loader.last_load["reload_mode"] == "restart" and agent.state()["served"]["seq"] == 1


def test_a_release_pruned_before_its_pin_is_fetched_again(tmp_path):
    class Pruning(FakeReleases):
        def pinned(self, release):
            import contextlib
            import shutil

            shutil.rmtree(self.root / release.path, ignore_errors=True)  # a prune just before the pin
            return contextlib.nullcontext()

    releases = Pruning(tmp_path / "cache")
    agent, engine = _agent(releases)
    agent.boot()
    _loaded(agent, _release(1))
    with pytest.raises(ea.AgentError) as gone:
        agent.load(_record(_release(1)))
    assert gone.value.status == 409 and gone.value.body["error_kind"] == ea.NOT_ON_DISK
    assert agent.state()["served"]["version"] == 0 and agent.state()["checked"]
    _wait_on_disk(agent, 1)
    assert [seq for seq, _ in releases.resolved] == [1, 1]  # fetched again


def test_the_cache_prune_keeps_the_merged_lora_of_a_pinned_or_served_release(tmp_path):
    from yeto.rl.engine.object_store import DirectoryObjectStore

    root = tmp_path / "bucket"
    store = CheckpointStore(root)
    store.objects = DirectoryObjectStore(root)
    releases = PolicyReleaseStore(store, keep=8, clock=lambda: 1.0, cache_dir=tmp_path / "cache")
    for name in ("r1-v1", "r1-v1.merged", "r2-v2", "r2-v2.merged", "r3-v3.merged"):
        (tmp_path / "cache" / name).mkdir(parents=True)
    releases.serving = "r1-v1"
    with releases.pinned(_release(2)):
        releases._prune_cache(keep=())
    assert sorted(p.name for p in (tmp_path / "cache").iterdir()) == ["r1-v1", "r1-v1.merged", "r2-v2", "r2-v2.merged"]


def test_the_kill_of_a_stalled_engine_is_dropped_when_an_operation_ran_meanwhile(tmp_path):
    releases, _ = _store(tmp_path)
    agent, engine = _agent(releases)
    agent.boot()
    with agent._lock:
        ops = agent._ops
        agent._ops += 1  # a load ran between the probe and the kill
    assert agent._kill_stalled("stalled", ops=ops) is False and engine.served_version() == 0


class _Hung:
    """A one-token probe that waits in the queue until released."""

    def __init__(self):
        self.release = threading.Event()
        self.started = 0

    def __call__(self, engine, timeout_s):
        self.started += 1
        self.release.wait(30)


def _watch(tmp_path, *, progress, health=None, **kw):
    releases, _ = _store(tmp_path)
    clock = _Clock()
    hung = _Hung()
    calls = []
    agent, engine = _agent(releases, clock=clock, liveness=hung, progress=progress,
                           health=health or (lambda e, t: None), unpause=lambda e, t: calls.append("resume"),
                           watchdog_timeout_s=120.0, watchdog_stall_window_s=900.0, watchdog_health_failures=3, **kw)
    agent.boot()
    return agent, engine, clock, hung, calls


def test_the_watchdog_never_kills_an_engine_that_makes_progress_behind_a_long_queue(tmp_path):
    tokens = iter(range(0, 10**9, 1000))
    agent, engine, clock, hung, calls = _watch(tmp_path, progress=lambda e, t: float(next(tokens)))
    try:
        outcomes = []
        for _ in range(60):  # 60 minutes of a one-token probe that never returns
            outcomes.append(agent.watchdog_once())
            clock.now += 60.0
        assert set(outcomes) == {None} and calls == [] and engine.served_version() == 0
        assert hung.started == 1  # one probe, never piled up
    finally:
        hung.release.set()


def test_the_watchdog_resumes_then_kills_when_nothing_moves_for_the_window(tmp_path):
    agent, engine, clock, hung, calls = _watch(tmp_path, progress=lambda e, t: 500.0)
    try:
        outcomes = []
        for _ in range(20):
            outcomes.append(agent.watchdog_once())
            clock.now += 60.0
            if outcomes[-1] == "killed":
                break
        assert outcomes.count("resumed") == 1 and outcomes[-1] == "killed"
        assert outcomes.index("resumed") >= 15  # not before the 900 s window
        assert calls == ["resume"] and engine.served_version() is None
        assert agent.heal_once() == "restarted"
    finally:
        hung.release.set()


def test_the_watchdog_acts_on_health_failures_in_a_row(tmp_path):
    health = []

    def failing(engine, timeout_s):
        if health.pop(0):
            raise SamplerEngineError("/health: no answer")

    agent, engine, clock, hung, calls = _watch(tmp_path, progress=lambda e, t: None, health=failing)
    hung.release.set()
    health.extend([True, True, False, True, True, True, True])
    outcomes = [agent.watchdog_once() for _ in range(7)]
    assert outcomes == ["unhealthy", "unhealthy", None, "unhealthy", "unhealthy", "resumed", "killed"]
    assert calls == ["resume"]


def test_the_progress_counter_is_read_from_vllm_metrics():
    text = ("# TYPE vllm:generation_tokens_total counter\n"
            'vllm:generation_tokens_total{engine="0",model_name="m"} 1200.0\n'
            'vllm:generation_tokens_total{engine="1",model_name="m"} 34.0\n'
            'vllm:prompt_tokens_total{model_name="m"} 9.0\n')
    assert ea.metrics_generation_tokens(text) == 1234.0
    assert ea.metrics_generation_tokens("# nothing\n") is None


def test_the_default_progress_reads_the_servers_metrics_endpoint():
    import http.server
    from types import SimpleNamespace

    class Metrics(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = b'vllm:generation_tokens_total{engine="0"} 42.0\n'
            self.send_response(200 if self.path == "/metrics" else 404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Metrics)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        engine = SimpleNamespace(config=SimpleNamespace(url=f"http://127.0.0.1:{server.server_address[1]}"))
        assert ea.engine_progress(engine, 5.0) == 42.0
    finally:
        server.shutdown()
    assert ea.engine_progress(SimpleNamespace(config=SimpleNamespace(url="http://127.0.0.1:9")), 1.0) is None
    assert ea.engine_progress(CrashableEngine(), 1.0) is None
