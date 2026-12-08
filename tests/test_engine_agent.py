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
from yeto.rl.engine.sampler_engine import SamplerEngineError

SECRET = "s3cret-agent"


@pytest.fixture(autouse=True)
def _no_download_spread(monkeypatch):
    monkeypatch.setenv("YETO_RL_RELEASE_SPREAD_S", "0")


class CrashableEngine(FakeEngine):
    """A fake engine whose process can die (``crash``) and whose starts / loads can fail."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.fail_always: str | None = None

    def crash(self):
        self._version = None

    def _serve(self, release_dir, version, mode, *, detail=None):
        if self.fail_always is not None:
            raise SamplerEngineError(self.fail_always)
        return super()._serve(release_dir, version, mode, detail=detail)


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


def test_a_failed_check_leaves_the_engine_unchecked_and_an_attach_restarts_it(tmp_path):
    releases, (r1,) = _store(tmp_path)
    agent, engine = _agent(releases, checks=_checks(max_probe_jump=0.01))
    agent.boot()
    agent.prefetch(_record(r1))
    _wait_on_disk(agent, 1)
    engine.probe_shift = 5.0  # the release answers far off: the log-prob probe fails
    with pytest.raises(ea.AgentError) as failed:
        agent.load(_record(r1))
    assert failed.value.status == 422 and failed.value.body["reason"] == "check_failed:logprob_probe"
    assert failed.value.body["engine_touched"] is True
    state = agent.state()
    assert state["checked"] is False and state["served"] is None
    assert state["last_error"]["reason"] == "check_failed:logprob_probe"
    engine.probe_shift = 0.0
    status, answer = agent.attach(_record(r1), 1)
    assert status == 200 and answer["state"]["checked"] and answer["state"]["served"]["seq"] == 1
    assert engine.loads[-1][1] == 1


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
    agent, engine = _agent(releases, max_consecutive_load_failures=5)
    agent.boot()
    engine.crash()
    engine.fail_always = "vllm exited with code 137 during start"
    assert agent.heal_once() == "failed"
    state = agent.state()
    assert state["checked"] is False and state["engine_exited"] and state["served"] is None
    engine.fail_always = None
    assert agent.heal_once() == "restarted"
    assert agent.state()["checked"] and agent.state()["served"]["version"] == 0


def test_consecutive_failures_make_the_agent_fatal(tmp_path):
    releases, _ = _store(tmp_path)
    fatal = []
    tape = _Tape()
    agent, engine = _agent(releases, tape=tape, max_consecutive_load_failures=3, on_fatal=fatal.append)
    agent.boot()
    engine.crash()
    engine.fail_always = "out of memory"
    assert [agent.heal_once() for _ in range(3)] == ["failed", "failed", "failed"]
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
