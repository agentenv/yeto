"""``vllm-agent``: the session host's adapter of an engine node. Generations, scores
and aborts go straight to the node's vLLM server; start, load, the served version and
health go to the node's engine agent. An unchecked agent is not healthy, its release
errors come back as the follower's errors, and inside an ``EnginePool`` an agent
failure takes the engine out instead of failing the process."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from yeto.rl.adapters.sampler_engines import ENGINE_ADAPTERS, engine_class, from_spec
from yeto.rl.adapters.sampler_engines.fake import FakeEngine
from yeto.rl.adapters.sampler_engines.server import ServerConfig, httpx_call
from yeto.rl.adapters.sampler_engines.vllm_agent import (
    AgentEngine,
    VllmAgentOptions,
    release_error,
    release_record,
)
from yeto.rl.engine import engine_agent as ea
from yeto.rl.engine import engine_agent_entry as entry
from yeto.rl.engine.engine_pool import EnginePool
from yeto.rl.engine.policy_release import (
    PolicyRelease,
    PolicyReleaseStore,
    ReleaseDigestMismatch,
    ReleaseIncomplete,
    ReleaseNotLoaded,
)
from yeto.rl.engine.release_delta import ReleaseDeltaError
from yeto.rl.engine.resume import CheckpointStore
from yeto.rl.engine.sampler_checks import PostLoadChecks
from yeto.rl.engine.sampler_engine import EngineUnavailable, SamplerEngineError, SamplingParams

VLLM = "http://127.0.0.1:31000"
AGENT = "http://127.0.0.1:32000"
SECRET = "pool-secret"
REMOTE_BASE = "/remote/models/base"


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def _completions(body):
    return {"choices": [{"index": i, "text": "ok", "finish_reason": "stop",
                         "logprobs": {"tokens": ["token_id:7", "token_id:8"], "token_logprobs": [-0.5, -0.25]}}
                        for i in range(len(body["prompt"]) * body["n"])]}


class _Vllm:
    """The data plane: routes ``(method, path)`` of the vLLM server."""

    def __init__(self, url=VLLM, **extra):
        self.url, self.calls, self.down, self.timeouts = url, [], False, []
        self.routes = {("GET", "/health"): {}, ("GET", "/version"): {"version": "0.33.0"},
                       ("GET", "/v1/models"): {"data": [{"id": "yeto-policy", "max_model_len": 32768}]},
                       ("POST", "/v1/completions"): _completions, ("POST", "/pause?mode=abort"): {},
                       ("POST", "/resume"): {}, **extra}

    def __call__(self, method, url, body, timeout):
        assert url.startswith(self.url), url
        path = url[len(self.url):]
        self.calls.append((method, path, body))
        self.timeouts.append((path, timeout))
        if self.down:
            return 0, {"error": "connection refused"}
        handler = self.routes.get((method, path))
        if handler is None:
            return 404, {}
        return 200, handler(body) if callable(handler) else handler

    def paths(self):
        return [p for _, p, _ in self.calls]


class _Agent:
    """The control plane: a scripted engine agent that checks the secret header."""

    def __init__(self, url=AGENT):
        self.url, self.calls, self.down = url, [], False
        self.timeouts: list[tuple[str, float]] = []
        self.state = {"engine_id": "e0", "incarnation": "i1",
                      "served": {"seq": None, "version": 0, "policy_hash": None},
                      "checked": True, "fatal": None, "busy": None}
        self.attach_answers: list[tuple[int, dict]] = []
        self.load_answer: tuple[int, dict] | None = None

    def __call__(self, method, url, body, timeout, headers):
        assert url.startswith(self.url), url
        assert headers.get(ea.SECRET_HEADER) == SECRET
        path = url[len(self.url):]
        self.calls.append((method, path, body))
        self.timeouts.append((path, timeout))
        if self.down:
            return 0, {"error": "connection refused"}
        if path == "/agent/state":
            return 200, dict(self.state)
        if path == "/agent/attach":
            if self.attach_answers:
                status, answer = self.attach_answers.pop(0)
                if status != 200:
                    return status, answer
            record = body["record"]
            served = ({"seq": None, "version": body["version"], "policy_hash": None} if record is None
                      else {"seq": record["seq"], "version": record["version"], "policy_hash": record["policy_hash"]})
            if self.state.get("checked") and self.state.get("served") == served:  # the agent serves it already
                return 200, {"attached": True, "report": None, "state": dict(self.state)}
            self.state = {**self.state, "served": served, "checked": True}
            return 200, {"attached": True, "report": {"reload_mode": "restart"}, "state": dict(self.state)}
        if path == "/agent/load":
            if self.load_answer is not None:
                return self.load_answer
            record = body["record"]
            self.state = {**self.state, "served": {"seq": record["seq"], "version": record["version"],
                                                   "policy_hash": record["policy_hash"]}, "checked": True}
            return 200, {"report": {"reload_mode": "in_place", "pause_s": 1.5}, "state": dict(self.state)}
        return 404, {"error_kind": "not_found", "message": path}

    def paths(self, method=None):
        return [p for m, p, _ in self.calls if method is None or m == method]


class _Wire:
    """One transport for the adapter: agent URLs go to the scripted agent, the rest to
    vLLM, which must never see the agent secret."""

    def __init__(self, vllm, agent):
        self.vllm, self.agent = vllm, agent

    def __call__(self, method, url, body, timeout, headers=None):
        if url.startswith(self.agent.url):
            return self.agent(method, url, body, timeout, headers or {})
        assert not headers, headers
        return self.vllm(method, url, body, timeout)


class _RealAgent:
    """The agent over real HTTP (the adapter's default transport)."""

    def __init__(self, url):
        self.url = url

    def __call__(self, method, url, body, timeout, headers):
        assert headers.get(ea.SECRET_HEADER) == SECRET
        return httpx_call(method, url, body, timeout, headers=headers)


def _server(**kw):
    values = dict(base_dir=REMOTE_BASE, card_model="MI355X", device_family="rocm", engine_version="k31-test",
                  precision="bf16", quant_scheme="bf16", topology="tp8", max_model_len=32768,
                  host="127.0.0.1", port=31000, in_place_reload=True, start_timeout_s=60.0)
    values.update(kw)
    return values


def _engine(*, vllm=None, agent=None, clock=None, port=31000, agent_url=AGENT, **options):
    vllm = vllm or _Vllm(url=f"http://127.0.0.1:{port}")
    agent = agent or _Agent(url=agent_url)
    clock = clock or _Clock()
    options.setdefault("platform", "rocm")
    options.setdefault("tp", 8)
    options.setdefault("agent_state_ttl_s", 0.0)
    engine = AgentEngine(ServerConfig(**_server(port=port)), VllmAgentOptions(agent_url=agent_url, **options),
                         http=_Wire(vllm, agent), secret=SECRET, clock=clock, sleep=clock.sleep)
    return engine, vllm, agent


def _release(seq=1, version=None):
    version = seq if version is None else version
    return PolicyRelease(seq=seq, version=version, policy_hash=f"h{seq}", path=f"r{seq}-v{version}")


# ------------------------------------------------------------------ control plane vs data plane
def test_start_attaches_through_the_agent_then_to_vllm():
    engine, vllm, agent = _engine()
    report = engine.start(None, 0)
    assert agent.calls[0] == ("POST", "/agent/attach", {"record": None, "version": 0})
    assert vllm.paths() == ["/health", "/version", "/v1/models", "/resume"]  # resumed once attached
    assert report.detail["resumed_after_attach"] is True
    assert report.detail["agent"] == AGENT and report.detail["agent_report"] == {}  # it served v0 already
    assert report.reload_mode == "restart"  # nothing reloaded: what the server started on
    assert engine.served_version() == 0 and engine.healthy()


def test_generations_scores_and_aborts_go_to_vllm_not_to_the_agent():
    engine, vllm, agent = _engine()
    engine.start(None, 0)
    before = list(agent.calls)
    (group,) = engine.generate_tokens([[1, 2, 3]], SamplingParams(max_tokens=2), stop_token_ids=[9])
    assert group[0].token_ids == (7, 8)
    engine.abort_generations()
    assert vllm.paths()[-3:] == ["/v1/completions", "/pause?mode=abort", "/resume"]
    assert agent.calls == before  # no agent call on the data plane (and no secret to vLLM: _Wire)
    control = dict(vllm.timeouts[-2:])
    assert max(control.values()) <= AgentEngine.CONTROL_TIMEOUT_S  # abort is a bounded control request


def test_load_goes_to_the_agent_with_the_release_record():
    engine, vllm, agent = _engine()
    engine.start(None, 0)
    vllm_before = len(vllm.calls)
    report = engine.load(_release(1), 1)
    method, path, body = agent.calls[-1]
    assert (method, path) == ("POST", "/agent/load") and body["record"]["seq"] == 1
    assert body["record"]["schema"] == "yeto.rl.policy-release/v1"
    assert report.reload_mode == "in_place" and report.detail["pause_s"] == 1.5
    assert engine.served_version() == 1
    assert len(vllm.calls) == vllm_before  # the host never reloads the server itself


def test_targets_are_releases_not_directories():
    assert release_record(None) is None
    assert release_record(_release(2))["seq"] == 2

    class Handle:
        release = _release(3)

    assert release_record(Handle())["seq"] == 3
    with pytest.raises(SamplerEngineError, match="needs its record"):
        release_record(Path("/remote/releases/r1-v1"))
    engine, _, _ = _engine()
    engine.start(None, 0)
    with pytest.raises(SamplerEngineError, match="needs its record"):
        engine.load(Path("/remote/releases/r1-v1"), 1)


def test_start_attaches_again_while_the_release_downloads():
    clock = _Clock()
    agent = _Agent()
    agent.attach_answers = [(202, {"attached": False, "ready": {"downloading": True}})] * 2
    engine, _, _ = _engine(agent=agent, clock=clock, agent_poll_s=5.0)
    engine.start(_release(4), 4)
    assert agent.paths("POST") == ["/agent/attach"] * 3 and clock.now >= 10.0
    assert engine.served_version() == 4


def test_a_download_longer_than_the_start_timeout_fails_the_start():
    agent = _Agent()
    agent.attach_answers = [(202, {"attached": False, "ready": {"downloading": True}})] * 100
    engine, _, _ = _engine(agent=agent, agent_poll_s=10.0)
    with pytest.raises(EngineUnavailable, match="still downloads"):
        engine.start(_release(4), 4)
    assert engine.served_version() is None


# ------------------------------------------------------------------ health
def test_an_unchecked_agent_is_not_healthy_but_answers_the_probe():
    engine, _, agent = _engine()
    engine.start(None, 0)
    agent.state = {**agent.state, "checked": False, "served": None}
    assert engine.healthy() is False and engine.served_version() is None
    engine.check_health()  # answers: the pool may attach it again
    agent.state = {**agent.state, "fatal": "post-load checks failed 3 times in a row"}
    with pytest.raises(EngineUnavailable, match="going down"):
        engine.check_health()


def test_an_agent_that_does_not_answer_is_not_healthy():
    engine, _, agent = _engine()
    engine.start(None, 0)
    agent.down = True
    assert engine.healthy() is False and engine.served_version() is None
    with pytest.raises(EngineUnavailable):
        engine.check_health()


def test_the_agent_state_is_cached_for_the_ttl():
    clock = _Clock()
    engine, _, agent = _engine(clock=clock, agent_state_ttl_s=1.0)
    engine.start(None, 0)
    for _ in range(5):
        engine.served_version()
    assert agent.paths("GET").count("/agent/state") == 1
    clock.now += 1.5
    engine.served_version()
    assert agent.paths("GET").count("/agent/state") == 2


# ------------------------------------------------------------------ error mapping
@pytest.mark.parametrize("status, answer, error, check", [
    (409, {"error_kind": "not_on_disk", "message": "prefetch it"}, ReleaseIncomplete, None),
    (422, {"error_kind": "incomplete", "message": "not yet"}, ReleaseIncomplete, None),
    (422, {"error_kind": "digest", "message": "differs", "file": "a.safetensors"}, ReleaseDigestMismatch,
     lambda e: e.file == "a.safetensors"),
    (422, {"error_kind": "delta", "message": "rebuild", "file": "b.safetensors"}, ReleaseDeltaError,
     lambda e: e.file == "b.safetensors" and not isinstance(e, ReleaseDigestMismatch)),
    (422, {"error_kind": "download", "message": "reset"}, ReleaseNotLoaded,
     lambda e: e.reason == "download_failed"),
    (422, {"error_kind": "not_loaded", "message": "probe", "reason": "check_failed:logprob_probe",
           "engine_touched": True}, ReleaseNotLoaded,
     lambda e: e.reason == "check_failed:logprob_probe" and e.fields["engine_touched"] is True),
    (503, {"error_kind": "fatal", "message": "going down"}, EngineUnavailable, lambda e: e.status == 503),
    (500, {"error_kind": "error", "message": "boom"}, EngineUnavailable, None),
    (400, {"error_kind": "error", "message": "bad"}, SamplerEngineError,
     lambda e: not isinstance(e, EngineUnavailable)),
])
def test_agent_load_errors_map_to_the_followers_errors(status, answer, error, check):
    engine, _, agent = _engine()
    engine.start(None, 0)
    agent.load_answer = (status, answer)
    with pytest.raises(error) as raised:
        engine.load(_release(1), 1)
    if check is not None:
        assert check(raised.value)
    assert engine.served_version() == 0  # the agent still reports v0


def test_a_refused_secret_and_no_answer_are_reported():
    engine, _, agent = _engine()
    def refuse(method, url, body, timeout, headers):
        return 403, {"error_kind": "forbidden"}

    refuse.url = AGENT

    engine._http.agent = refuse
    with pytest.raises(SamplerEngineError, match="refused the secret"):
        engine.start(None, 0)
    engine._http.agent = agent
    agent.down = True
    with pytest.raises(EngineUnavailable, match="no answer"):
        engine.start(None, 0)
    assert isinstance(release_error({"error_kind": "fatal"}, status=503), EngineUnavailable)


# ------------------------------------------------------------------ what was ordered (review fixes)
def test_an_agent_that_serves_another_version_than_ordered_is_not_serving():
    engine, _, agent = _engine()
    engine.start(None, 0)
    engine.load(_release(1), 1)
    assert engine.served_version() == 1
    agent.state = {**agent.state, "served": {"seq": None, "version": 0, "policy_hash": None}, "checked": True}
    assert engine.served_version() is None and not engine.healthy()


@pytest.mark.parametrize("change", [{"served": {"seq": 1, "version": 1, "policy_hash": "other"}},
                                    {"served": {"seq": 2, "version": 1, "policy_hash": "h1"}},
                                    {"incarnation": "i2"}])
def test_another_release_at_the_same_version_or_a_restarted_agent_is_not_serving(change):
    engine, _, agent = _engine()
    engine.start(_release(1), 1)
    assert engine.served_version() == 1
    agent.state = {**agent.state, **change}
    assert engine.served_version() is None


def test_a_load_answer_for_another_release_is_refused():
    engine, _, agent = _engine()
    engine.start(None, 0)
    agent.load_answer = (200, {"report": {}, "state": {**agent.state, "checked": True,
                                                       "served": {"seq": 7, "version": 1, "policy_hash": "h7"}}})
    with pytest.raises(SamplerEngineError, match="serves"):
        engine.load(_release(1), 1)


def test_the_pool_takes_out_an_engine_whose_agent_serves_another_version():
    pool, (a0, v0, g0), (_, v1, _) = _pool_of_two()
    pool.start(None, 0)
    pool.load(_release(1), 1)
    g0.state = {**g0.state, "served": {"seq": None, "version": 0, "policy_hash": None}, "checked": True}
    assert pool.probe()["e0"] == "down"
    v0.calls.clear()
    route = pool.generate_tokens([[1, 2]], SamplingParams(max_tokens=2))
    assert "/v1/completions" not in v0.paths() and route is not None
    assert pool.probe()["e0"] == "up" and a0.served_version() == 1  # rejoined: the agent loads r1 again


def test_a_start_that_fails_its_vllm_checks_leaves_the_adapter_detached():
    engine, vllm, agent = _engine()
    vllm.routes[("GET", "/v1/models")] = {"data": [{"id": "another-model", "max_model_len": 32768}]}
    with pytest.raises(SamplerEngineError, match="serves"):
        engine.start(None, 0)
    assert engine._process is None and engine.served_version() is None
    with pytest.raises(SamplerEngineError, match="serves"):
        engine.rejoin(None, 0)  # checked again, never skipped
    vllm.routes[("GET", "/v1/models")] = {"data": [{"id": "yeto-policy", "max_model_len": 32768}]}
    engine.rejoin(None, 0)
    assert engine.served_version() == 0


def test_the_state_reads_of_the_probe_have_a_short_timeout():
    engine, _, agent = _engine(agent_timeout_s=30.0)
    engine.start(None, 0)
    engine.served_version()
    engine.check_health()
    assert {t for p, t in agent.timeouts if p == "/agent/state"} == {5.0}


def test_a_rolled_back_or_known_bad_release_keeps_the_agents_fields():
    error = release_error({"error_kind": "not_loaded", "reason": "check_failed:logprob_probe", "message": "bad",
                           "engine_touched": True, "release_error": True,
                           "rolled_back": {"seq": None, "version": 0, "policy_hash": None},
                           "fields": {"known_bad": True}}, status=422)
    assert isinstance(error, ReleaseNotLoaded) and error.reason == "check_failed:logprob_probe"
    assert error.fields["rolled_back"] == {"seq": None, "version": 0, "policy_hash": None}
    assert error.fields["known_bad"] is True and error.fields["release_error"] is True


def test_a_resume_that_fails_after_the_attach_fails_the_attach():
    class Busy(_Vllm):
        busy = True

        def __call__(self, method, url, body, timeout):
            if self.busy and url.endswith("/resume"):
                return 503, {"error": "engine core busy"}
            return super().__call__(method, url, body, timeout)

    vllm = Busy()
    engine, vllm, agent = _engine(vllm=vllm)
    with pytest.raises(EngineUnavailable, match="/resume after the attach failed"):
        engine.start(None, 0)
    vllm.busy = False
    assert engine._process is None and engine.served_version() is None
    vllm.routes[("POST", "/resume")] = {}
    engine.start(None, 0)
    vllm.down = True  # the server stops answering: the rejoin's resume fails too
    with pytest.raises(SamplerEngineError):
        engine.rejoin(None, 0)
    assert engine._process is None
    timeouts = [t for p, t in vllm.timeouts if p == "/resume"]
    assert timeouts and max(timeouts) <= AgentEngine.CONTROL_TIMEOUT_S


def test_the_secret_comes_from_a_file_or_an_environment_variable(tmp_path, monkeypatch):
    secret_file = tmp_path / "agent.secret"
    secret_file.write_text(SECRET + "\n")
    config = ServerConfig(**_server())
    options = dict(platform="rocm", tp=8, agent_url=AGENT)
    assert AgentEngine(config, VllmAgentOptions(agent_secret_file=str(secret_file), **options))._secret == SECRET
    monkeypatch.setenv("YETO_TEST_AGENT_SECRET", " env-secret ")
    assert AgentEngine(config, VllmAgentOptions(agent_secret_env="YETO_TEST_AGENT_SECRET", **options))._secret \
        == "env-secret"
    with pytest.raises(SamplerEngineError, match="not both"):
        AgentEngine(config, VllmAgentOptions(agent_secret_file=str(secret_file),
                                             agent_secret_env="YETO_TEST_AGENT_SECRET", **options))
    with pytest.raises(SamplerEngineError, match="YETO_TEST_AGENT_UNSET .*not set or empty"):
        AgentEngine(config, VllmAgentOptions(agent_secret_env="YETO_TEST_AGENT_UNSET", **options))
    with pytest.raises(SamplerEngineError, match="agent_secret_file .*or options.agent_secret_env"):
        AgentEngine(config, VllmAgentOptions(**options))


# ------------------------------------------------------------------ rejoin (the pool's readmission)
def test_rejoin_asks_the_agent_and_does_not_attach_vllm_again():
    engine, vllm, agent = _engine()
    engine.start(_release(1), 1)
    vllm_before = list(vllm.calls)
    report = engine.rejoin(_release(1), 1)
    assert report.detail["rejoined"] == "serves it already" and engine.served_version() == 1
    assert [c for c in agent.calls if c[0] == "POST"][-1] == \
        ("POST", "/agent/attach", {"record": ea.record_of(_release(1)), "version": 1})
    assert vllm.paths()[len(vllm_before):] == ["/resume"]  # still attached: no new /health, /version, /v1/models
    assert engine.currently_serves() is None  # the host never knows the node's directory


def test_rejoin_of_a_detached_adapter_attaches_vllm_after_the_agent():
    engine, vllm, agent = _engine()
    engine.start(None, 0)
    engine.stop()
    assert engine.served_version() is None
    report = engine.rejoin(_release(2), 2)
    assert engine.served_version() == 2 and report.detail["attached"] == VLLM
    assert vllm.paths()[-4:] == ["/health", "/version", "/v1/models", "/resume"]


def test_rejoin_fails_fast_while_the_release_downloads_or_the_agent_is_busy():
    clock = _Clock()
    engine, _, agent = _engine(clock=clock, agent_timeout_s=7.0)
    engine.start(None, 0)
    agent.attach_answers = [(202, {"attached": False, "ready": {"seq": 3, "downloading": True}})]
    with pytest.raises(EngineUnavailable, match="still downloads on the node"):
        engine.rejoin(_release(3), 3)
    assert clock.now == 0.0 and agent.paths("POST").count("/agent/attach") == 2  # one try, no polling
    assert agent.timeouts[-1] == ("/agent/attach", 7.0)  # agent_timeout_s, not start_timeout_s
    attaches = agent.paths("POST").count("/agent/attach")
    agent.state = {**agent.state, "busy": "heal"}  # the agent restarts vLLM itself
    with pytest.raises(EngineUnavailable, match=r"busy \(heal\)"):
        engine.rejoin(_release(3), 3)
    assert agent.paths("POST").count("/agent/attach") == attaches  # not sent: it would wait on the agent
    agent.state = {**agent.state, "busy": None}
    agent.attach_answers = [(0, {"error": "timed out"})]  # a load longer than agent_timeout_s
    with pytest.raises(EngineUnavailable, match="goes on on the node"):
        engine.rejoin(_release(3), 3)
    assert engine.served_version() == 0  # still what the agent reports
    engine.rejoin(_release(3), 3)
    assert engine.served_version() == 3


def test_rejoin_raises_the_agents_release_errors():
    engine, _, agent = _engine()
    engine.start(None, 0)
    agent.attach_answers = [(422, {"error_kind": "digest", "message": "sha mismatch", "file": "a.safetensors"})]
    with pytest.raises(ReleaseDigestMismatch):
        engine.rejoin(_release(4), 4)
    agent.state = {**agent.state, "fatal": "load failures"}
    with pytest.raises(EngineUnavailable, match="going down"):
        engine.rejoin(_release(4), 4)


def test_abort_is_vllms_shared_implementation():
    from yeto.rl.adapters.sampler_engines.vllm_server import VllmServerEngine

    assert AgentEngine.abort_generations is VllmServerEngine.abort_generations


# ------------------------------------------------------------------ inside an EnginePool
def _pool_of_two():
    a0, v0, g0 = _engine(port=31000, agent_url="http://127.0.0.1:32000")
    a1, v1, g1 = _engine(port=31001, agent_url="http://127.0.0.1:32001")
    pool = EnginePool({"e0": a0, "e1": a1}, threaded=False, health_failures=1, wait_limit_s=0.0,
                      probe_interval_s=None, stop_wait_s=0.5)
    return pool, (a0, v0, g0), (a1, v1, g1)


def test_an_unchecked_agent_takes_its_engine_out_of_the_pool_and_comes_back():
    pool, (_, v0, g0), (_, v1, _) = _pool_of_two()
    pool.start(None, 0)
    assert pool.served_version() == 0
    g0.state = {**g0.state, "checked": False, "served": None}
    assert pool.probe() == {"e0": "down", "e1": "up"}
    pool.generate_tokens([[1, 2]], SamplingParams(max_tokens=2))
    assert "/v1/completions" in v1.paths() and "/v1/completions" not in v0.paths()
    g0.state = {**g0.state, "checked": True}
    assert pool.probe() == {"e0": "up", "e1": "up"}  # answers again: attached again (agent restarts it)
    assert g0.paths("POST").count("/agent/attach") == 2


def test_a_failed_agent_start_or_load_marks_the_engine_down_without_raising():
    pool, (a0, _, g0), (_, _, g1) = _pool_of_two()
    g0.attach_answers = [(503, {"error_kind": "fatal", "message": "the agent is going down"})]
    report = pool.start(None, 0)
    assert pool.engine_states()["e0"]["state"] == "down" and "e1" in report.detail["engines"]
    assert a0.served_version() is None
    g1.down = True  # the other agent stops answering: a probe takes it out too, and
    # brings e0 back (its agent answers again and attaches)
    assert pool.probe() == {"e0": "up", "e1": "down"}
    assert a0.served_version() == 0


def test_the_pool_hands_the_release_to_the_agents_and_a_failed_load_only_takes_one_out():
    pool, (a0, _, g0), (a1, _, g1) = _pool_of_two()
    pool.start(None, 0)
    g1.load_answer = (422, {"error_kind": "not_loaded", "message": "probe", "reason": "check_failed:logprob_probe"})
    report = pool.load(_release(2), 2)
    assert g0.calls[-1][2]["record"]["seq"] == 2 and "e0" in report.detail["engines"]
    assert pool.engine_states()["e1"]["state"] == "down" and pool.served_version() == 2


def test_a_readmission_while_the_release_downloads_does_not_hold_the_engine():
    pool, (a0, _, g0), _ = _pool_of_two()
    pool.start(None, 0)
    g0.down = True
    assert pool.probe()["e0"] == "down"
    pool.load(_release(1), 1)  # e1 only
    g0.down = False
    g0.attach_answers = [(202, {"attached": False, "ready": {"seq": 1, "downloading": True}})]
    assert pool.probe()["e0"] == "down"  # failed fast: stays down, the next probe tries again
    entry = pool._entries["e0"]
    assert not entry.op_lock.locked() and not entry.readmitting
    assert pool.probe()["e0"] == "up" and a0.served_version() == 1
    assert g0.paths("POST").count("/agent/attach") == 3  # start, the downloading try, the rejoin


def test_a_stopped_pool_of_agents_starts_again():
    pool, (a0, v0, g0), (a1, _, _) = _pool_of_two()
    pool.start(None, 0)
    pool.load(_release(1), 1)
    pool.stop()
    assert a0.served_version() is None and a1.served_version() is None  # detached; the agents keep serving
    pool.start(_release(1), 1)
    assert pool.engine_states()["e0"]["state"] == "up" and pool.served_version() == 1
    assert g0.paths("POST").count("/agent/load") == 1  # the agent served v1 already: attached, not reloaded


# ------------------------------------------------------------------ the spec
def test_from_spec_builds_the_agent_adapter(tmp_path):
    secret = tmp_path / "secret"
    secret.write_text(SECRET + "\n")
    engine = from_spec.build({"adapter": "vllm-agent", "platform": "rocm", "server": _server(),
                              "options": {"tp": 8, "agent_url": AGENT, "agent_secret_file": str(secret)}})
    assert isinstance(engine, AgentEngine) and engine.agent_url == AGENT and engine._secret == SECRET
    assert ENGINE_ADAPTERS["vllm-agent"].endswith("vllm_agent:AgentEngine")
    assert engine_class("vllm-agent") is AgentEngine
    with pytest.raises(SamplerEngineError, match="agent_url"):
        from_spec.build({"adapter": "vllm-agent", "platform": "rocm", "server": _server(), "options": {"tp": 8}})
    with pytest.raises(SamplerEngineError, match="agent_secret_file"):
        from_spec.build({"adapter": "vllm-agent", "platform": "rocm", "server": _server(),
                         "options": {"tp": 8, "agent_url": AGENT}})
    with pytest.raises(ValueError, match="vllm-agent returns routed experts"):
        from_spec.build({"adapter": "vllm-agent", "platform": "npu", "server": _server(),
                         "rollout_fields": {"routed_experts": True}, "options": {"agent_url": AGENT}})


# ------------------------------------------------------------------ against a real agent
def test_the_adapter_drives_a_real_agent_over_http(tmp_path, monkeypatch):
    monkeypatch.setenv("YETO_RL_RELEASE_SPREAD_S", "0")
    releases = PolicyReleaseStore(CheckpointStore(tmp_path / "store"), keep=8, clock=lambda: 1.0)
    r1 = releases.release(1, "h1", lambda d: (d / "model.safetensors").write_text("w"))
    node_engine = FakeEngine(expert_matrices=None)
    agent = ea.EngineAgent(node_engine, releases, engine_id="e0", incarnation="i1", emit=lambda e, **f: None,
                           checks=PostLoadChecks(expected_expert_matrices=None, fixed_prompts=(),
                                                 probe_pairs=(("Q", " 7"),)))
    server = entry.make_server(agent, port=0, secret=SECRET)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        threading.Thread(target=agent.boot, daemon=True).start()
        host, vllm, _ = _engine(agent_url=url)
        host._http = _Wire(vllm, _RealAgent(url))
        deadline = time.monotonic() + 10
        while not agent.checked and time.monotonic() < deadline:
            time.sleep(0.01)
        host.start(None, 0)
        assert host.served_version() == 0 and host.healthy()
        status, ready = host.agent_call("POST", "/agent/prefetch", {"record": ea.record_of(r1)})
        assert status == 202
        while not agent.ready(1)["on_disk"] and time.monotonic() < deadline:
            time.sleep(0.01)
        host.load(r1, 1)
        assert host.served_version() == 1 and node_engine.served_version() == 1
        assert "/v1/completions" not in vllm.paths()
    finally:
        server.shutdown()
        server.server_close()


# ------------------------------------------------------------------ second review round
def test_a_resume_404_says_the_nodes_vllm_has_no_dev_routes():
    engine, vllm, agent = _engine()
    vllm.routes.pop(("POST", "/resume"))  # 404: the node's vLLM runs without in_place_reload
    with pytest.raises(SamplerEngineError, match="no dev-mode routes") as failed:
        engine.start(None, 0)
    assert not isinstance(failed.value, EngineUnavailable) and engine._process is None


def test_rejoin_fails_fast_while_the_agents_engine_is_down():
    engine, vllm, agent = _engine()
    engine.start(None, 0)
    agent.state = {**agent.state, "checked": False, "served": None,
                   "engine_exited": "vllm exited with code 137", "heal_retry_in_s": 15.0}
    before = len(agent.paths("POST"))
    with pytest.raises(EngineUnavailable, match="engine is down"):
        engine.rejoin(None, 0)
    assert len(agent.paths("POST")) == before  # no attach sent


def test_a_load_the_engine_failed_is_the_engines_error_not_the_releases():
    error = release_error({"error_kind": "not_loaded", "reason": "check_failed:load", "message": "exit 137",
                           "engine_touched": True, "release_error": False, "engine_error": True}, status=422)
    assert isinstance(error, EngineUnavailable)


def test_a_state_answer_older_than_a_load_is_not_cached():
    engine, vllm, agent = _engine(agent_state_ttl_s=60.0)
    engine.start(None, 0)
    old = dict(agent.state)
    real = agent.__call__

    def slow_state(method, url, body, timeout, headers):
        if url.endswith("/agent/state"):
            answer = (200, dict(old))
            engine._forget_state()  # a load answered while this state request was in flight
            return answer
        return real(method, url, body, timeout, headers)

    engine._http = _Wire(vllm, slow_state)
    slow_state.url = agent.url
    engine.agent_state(fresh=True)
    assert engine._state is None  # the stale answer was not cached


# ------------------------------------------------------------------ R3 layer counts from the agent
K31_LAYERS = {"moe_layers": 92, "dense_layers": 1}


def test_r3_layer_counts_come_from_the_agent_when_the_host_has_no_config():
    """The session host holds no weights: base_dir/config.json is not readable here and
    options.moe_layers is unset; the agent's state gives the counts its engine started with."""
    engine, vllm, agent = _engine(return_routed_experts=True)
    agent.state["r3_layers"] = dict(K31_LAYERS)
    report = engine.start(None, 0)
    assert (engine._moe_layers, engine._dense_layers) == (92, 1)
    assert report.detail["r3_layers"] == {**K31_LAYERS, "from_agent": ["dense_layers", "moe_layers"]}
    assert engine.served_version() == 0 and engine.healthy()


def test_this_hosts_r3_counts_come_first_and_the_agent_fills_the_rest(tmp_path):
    engine, _, agent = _engine(return_routed_experts=True, moe_layers=92)
    agent.state["r3_layers"] = dict(K31_LAYERS)
    report = engine.start(None, 0)
    assert report.detail["r3_layers"] == {**K31_LAYERS, "from_agent": ["dense_layers"]}
    engine, _, agent = _engine(return_routed_experts=True, moe_layers=92, dense_layers=1)
    agent.state.pop("r3_layers", None)  # an agent that reports none: the host's own are enough
    assert engine.start(None, 0).detail["r3_layers"] == {**K31_LAYERS, "from_agent": []}


@pytest.mark.parametrize("options, reported", [
    ({"moe_layers": 60}, K31_LAYERS),
    ({"moe_layers": 92, "dense_layers": 0}, K31_LAYERS),
])
def test_r3_counts_that_differ_between_the_host_and_the_agent_refuse_the_attach(options, reported):
    engine, vllm, agent = _engine(return_routed_experts=True, **options)
    agent.state["r3_layers"] = dict(reported)
    with pytest.raises(SamplerEngineError, match="differ"):
        engine.start(None, 0)
    assert engine._process is None and engine.served_version() is None
    assert vllm.paths() == []  # refused before the vLLM attach


def test_r3_without_a_layer_count_anywhere_refuses_the_attach_with_the_fix():
    engine, vllm, agent = _engine(return_routed_experts=True)  # an agent whose state has no r3_layers
    with pytest.raises(SamplerEngineError, match="neither this host nor the engine agent") as refused:
        engine.start(None, 0)
    message = str(refused.value)
    assert "Mount the model's config.json on this host" in message and "engine.options.moe_layers" in message
    assert engine._process is None and vllm.paths() == []
    engine.check_this_host()  # the sampler's start check leaves the counts to the agent
    agent.state["r3_layers"] = {"moe_layers": True, "dense_layers": 1}
    with pytest.raises(SamplerEngineError, match="r3_layers.moe_layers"):
        engine.start(None, 0)


def test_a_rejoin_whose_agent_reports_other_r3_counts_is_refused():
    engine, vllm, agent = _engine(return_routed_experts=True)
    agent.state["r3_layers"] = dict(K31_LAYERS)
    engine.start(None, 0)
    agent.state = {**agent.state, "incarnation": "i2", "r3_layers": {"moe_layers": 60, "dense_layers": 1}}
    with pytest.raises(SamplerEngineError, match="now gives the R3 layer counts"):
        engine.rejoin(None, 0)
    assert engine._process is None
    agent.state["r3_layers"] = dict(K31_LAYERS)
    engine.rejoin(None, 0)
    assert engine.served_version() == 0 and (engine._moe_layers, engine._dense_layers) == (92, 1)


class _R3NodeEngine(FakeEngine):
    """A node engine started with R3: its start checks read the counts from the node's checkpoint."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.counted = False

    def start(self, release_dir, version):
        report = super().start(release_dir, version)
        self.counted = True
        return report

    def r3_layers(self):
        return dict(K31_LAYERS) if self.counted else None


def test_a_real_agent_reports_the_r3_counts_its_engine_started_with(tmp_path, monkeypatch):
    monkeypatch.setenv("YETO_RL_RELEASE_SPREAD_S", "0")
    releases = PolicyReleaseStore(CheckpointStore(tmp_path / "store"), keep=8, clock=lambda: 1.0)
    node_engine = _R3NodeEngine(expert_matrices=None)
    agent = ea.EngineAgent(node_engine, releases, engine_id="e0", incarnation="i1", emit=lambda e, **f: None,
                           checks=PostLoadChecks(expected_expert_matrices=None, fixed_prompts=(),
                                                 probe_pairs=(("Q", " 7"),)))
    assert agent.state()["r3_layers"] is None  # booting: the engine has not started
    assert ea.EngineAgent(FakeEngine(), releases, engine_id="e1", incarnation="i1",
                          emit=lambda e, **f: None).state()["r3_layers"] is None  # an engine without R3
    server = entry.make_server(agent, port=0, secret=SECRET)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        threading.Thread(target=agent.boot, daemon=True).start()
        host, vllm, _ = _engine(agent_url=url, return_routed_experts=True)
        host._http = _Wire(vllm, _RealAgent(url))
        deadline = time.monotonic() + 10
        while not agent.checked and time.monotonic() < deadline:
            time.sleep(0.01)
        assert agent.state()["r3_layers"] == K31_LAYERS
        report = host.start(None, 0)
        assert report.detail["r3_layers"]["from_agent"] == ["dense_layers", "moe_layers"]
        assert (host._moe_layers, host._dense_layers) == (92, 1) and host.healthy()
    finally:
        server.shutdown()
        server.server_close()


# ------------------------------------------------------------------ non-delivery propagation (PR-3)
def test_agent_call_and_release_error_propagate_non_delivery():
    engine, vllm, agent = _engine()
    engine.start(None, 0)

    def reply(answer):
        def stub(method, url, body, timeout, headers):
            return answer

        stub.url = AGENT
        engine._http.agent = stub

    reply((0, {"error": "ConnectError: refused", "non_delivery": True}))
    with pytest.raises(EngineUnavailable) as caught:
        engine.agent_call("GET", "/agent/state")
    assert caught.value.status == 0 and caught.value.non_delivery is True

    reply((0, {"error": "ReadTimeout: timed out", "non_delivery": False}))
    with pytest.raises(EngineUnavailable) as caught:
        engine.agent_call("GET", "/agent/state")
    assert caught.value.status == 0 and caught.value.non_delivery is False

    # Legacy fake http stub without non_delivery key -> conservative False
    reply((0, {"error": "down"}))
    with pytest.raises(EngineUnavailable) as caught:
        engine.agent_call("GET", "/agent/state")
    assert caught.value.status == 0 and caught.value.non_delivery is False

    # release_error preserves Pre-Dispatch on 502/503 but never on fatal or 500
    nd_503 = release_error({"error": "proxy rejected", "non_delivery": True}, status=503)
    assert isinstance(nd_503, EngineUnavailable) and nd_503.status == 503 and nd_503.non_delivery is True
    fatal_nd = release_error({"error_kind": "fatal", "non_delivery": True}, status=503)
    assert isinstance(fatal_nd, EngineUnavailable) and fatal_nd.status == 503 and fatal_nd.non_delivery is False
    plain_500 = release_error({"error": "boom"}, status=500)
    assert isinstance(plain_500, EngineUnavailable) and plain_500.status == 500 and plain_500.non_delivery is False

    # Data-plane detached check on AgentEngine is Pre-Dispatch
    engine.stop()
    with pytest.raises(EngineUnavailable, match="not attached") as caught:
        engine.generate_tokens([[1]], SamplingParams(max_tokens=2))
    assert caught.value.non_delivery is True

