"""``vllm-remote``: a vLLM server that runs elsewhere, attached by URL. The adapter
generates, checks health and reloads in place over HTTP, never spawns, signals or
kills a process, and leaves ``vllm-server`` (spec parsing and behaviour) as it was."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from yeto.rl.adapters.sampler_engines import ENGINE_ADAPTERS, engine_class, from_spec
from yeto.rl.adapters.sampler_engines.server import AttachedServer, ServerConfig
from yeto.rl.adapters.sampler_engines.vllm_remote import VllmRemoteEngine, VllmRemoteOptions, metrics_identity
from yeto.rl.adapters.sampler_engines.vllm_server import VllmOptions, VllmServerEngine
from yeto.rl.engine.engine_pool import EnginePool
from yeto.rl.engine.sampler_engine import EngineUnavailable, SamplerEngineError, SamplingParams

URL = "http://192.0.2.7:8000"
REMOTE_BASE = "/remote/models/base"  # paths on the engine's node: not on this host
REMOTE_RELEASE = "/remote/releases/v1"
REMOTE_RELEASE_2 = "/remote/releases/v2"


class _Http:
    """Routes ``(method, path) -> body | (status, body) | callable(body)``; unknown -> 404."""

    def __init__(self, routes, url=URL):
        self.routes, self.calls, self.url, self.timeouts, self.headers = dict(routes), [], url, {}, {}

    def __call__(self, method, url, body, timeout, **kw):
        assert url.startswith(self.url), url
        path = url[len(self.url):]
        self.calls.append((method, path, body))
        self.timeouts[path] = timeout
        self.headers[path] = kw.get("headers")
        handler = self.routes.get((method, path))
        if handler is None:
            return 404, {"error": "not found"}
        if callable(handler):
            handler = handler(body)
        if isinstance(handler, tuple):
            return handler
        return 200, handler

    def paths(self, method=None):
        return [p for m, p, _ in self.calls if method is None or m == method]


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def _completions(body):
    choices = []
    for i in range(len(body["prompt"]) * body["n"]):
        choices.append({"index": i, "text": "ok", "finish_reason": "stop",
                        "logprobs": {"tokens": ["token_id:7", "token_id:8"], "token_logprobs": [-0.5, -0.25]}})
    return {"choices": choices}


MODELS = {"data": [{"id": "yeto-policy", "root": REMOTE_BASE, "max_model_len": 32768}]}


def _routes(extra):
    return {("GET", "/health"): {}, ("GET", "/version"): {"version": "0.33.0"}, ("GET", "/v1/models"): MODELS,
            ("POST", "/v1/completions"): _completions, ("POST", "/pause?mode=wait"): {"status": "paused"},
            ("POST", "/collective_rpc"): {"results": [None] * 8}, ("POST", "/resume"): {"status": "resumed"},
            **extra}


def _server(**kw):
    values = dict(base_dir=REMOTE_BASE, card_model="MI355X", device_family="rocm", engine_version="k31-test",
                  precision="bf16", quant_scheme="bf16", topology="tp8", max_model_len=32768,
                  host="192.0.2.7", port=8000, in_place_reload=True, start_timeout_s=60.0)
    values.update(kw)
    return values


class _Metrics:
    """``GET /metrics`` as text: ``text`` (None: 404)."""

    def __init__(self, text=None):
        self.text, self.calls = text, 0

    def __call__(self, url, timeout, **kw):
        assert url.endswith("/metrics"), url
        self.calls += 1
        self.headers = kw.get("headers")
        return (404, "not found") if self.text is None else (200, self.text)


def _metrics(start=None, prompt_tokens=None):
    lines = ["# HELP process_start_time_seconds Start time of the process since unix epoch in seconds."]
    if start is not None:
        lines.append(f"process_start_time_seconds {start}")
    if prompt_tokens is not None:
        lines += ["# TYPE vllm:prompt_tokens_total counter",
                  f'vllm:prompt_tokens_total{{engine="0",model_name="yeto-policy"}} {prompt_tokens}',
                  'vllm:prompt_tokens_total{engine="1",model_name="yeto-policy"} 0.0']
    return "\n".join(lines) + "\n"


def _engine(routes=None, *, clock=None, config=None, metrics=None, **options):
    config = config or {}
    http = _Http(_routes(routes or {}), url=f"http://{config.get('host', '192.0.2.7')}:{config.get('port', 8000)}")
    clock = clock or _Clock()
    options.setdefault("platform", "rocm")
    options.setdefault("tp", 8)
    # the operator's word that the server was started fresh on base_dir (most tests); the
    # default (unknown at the first attach: a full reload) has its own tests below
    options.setdefault("first_attach_serves_base", True)
    engine = VllmRemoteEngine(ServerConfig(**_server(**config)), VllmRemoteOptions(**options),
                              http=http, http_text=metrics or _Metrics(), clock=clock, sleep=clock.sleep)
    return engine, http


# ------------------------------------------------------------------ attach + generate
def test_start_attaches_without_spawning_and_generate_tokens_goes_over_http():
    engine, http = _engine(pin_version="0.33.0")
    report = engine.start(None, 3)
    assert http.paths() == ["/health", "/version", "/v1/models"]
    assert report.detail["attached"] == URL and report.detail["server_info"]["vllm_pin_match"] is True
    assert report.detail["attached_model"] == {"url": URL, "model": "yeto-policy", "root": REMOTE_BASE,
                                               "max_model_len": 32768}
    assert engine.served_version() == 3 and engine.healthy()
    (group,) = engine.generate_tokens([[1, 2, 3]], SamplingParams(max_tokens=2), stop_token_ids=[9])
    assert group[0].token_ids == (7, 8) and group[0].logprobs == (-0.5, -0.25)
    assert group[0].prompt_token_ids == (1, 2, 3)
    body = [b for m, p, b in http.calls if p == "/v1/completions"][-1]
    assert body["prompt"] == [[1, 2, 3]] and body["stop_token_ids"] == [9] and body["model"] == "yeto-policy"


def test_the_adapter_takes_no_spawn_and_needs_in_place_reload():
    with pytest.raises(SamplerEngineError, match="takes no spawn"):
        VllmRemoteEngine(ServerConfig(**_server()), VllmRemoteOptions(platform="rocm"), spawn=lambda a, e: None)
    with pytest.raises(SamplerEngineError, match="in_place_reload"):
        VllmRemoteEngine(ServerConfig(**_server(in_place_reload=False)), VllmRemoteOptions(platform="rocm"))


def test_start_refuses_a_server_that_serves_another_model_or_a_shorter_context():
    engine, _ = _engine({("GET", "/v1/models"): {"data": [{"id": "other"}]}})
    with pytest.raises(SamplerEngineError, match="not 'yeto-policy'"):
        engine.start(None, 0)
    assert engine.served_version() is None
    short, _ = _engine({("GET", "/v1/models"): {"data": [{"id": "yeto-policy", "max_model_len": 4096}]}})
    with pytest.raises(SamplerEngineError, match="below server.max_model_len"):
        short.start(None, 0)


def test_start_on_a_release_reloads_it_in_place_on_the_remote_path():
    engine, http = _engine()
    report = engine.start(REMOTE_RELEASE, 4)
    assert report.reload_mode == "in_place" and engine.served_version() == 4
    rpc = [b for m, p, b in http.calls if p == "/collective_rpc"]
    assert rpc == [{"method": "reload_weights", "kwargs": {"weights_path": REMOTE_RELEASE}}]


# ------------------------------------------------------------------ health
def test_a_server_that_never_gets_healthy_is_reported_not_killed():
    clock = _Clock()
    engine, http = _engine({("GET", "/health"): (0, {"error": "ConnectError"})}, clock=clock)
    with pytest.raises(EngineUnavailable, match="not ready after 60 s") as caught:
        engine.start(None, 0)
    assert caught.value.status == 0 and clock.now >= 60.0
    assert set(http.paths()) == {"/health"} and engine.served_version() is None and not engine.healthy()


def test_health_checks_and_engine_failures_are_engine_unavailable():
    state = {"health": (200, {}), "completions": None}
    engine, _ = _engine({("GET", "/health"): lambda b: state["health"],
                         ("POST", "/v1/completions"): lambda b: state["completions"] or _completions(b)})
    engine.start(None, 0)
    assert engine.healthy()
    state["health"] = (503, {"error": "paused"})
    assert not engine.healthy()
    with pytest.raises(EngineUnavailable) as caught:
        engine.check_health()
    assert caught.value.status == 503
    for status, kind in ((0, EngineUnavailable), (502, EngineUnavailable), (400, SamplerEngineError)):
        state["completions"] = (status, {"error": "x"})
        with pytest.raises(SamplerEngineError) as caught:
            engine.generate_tokens([[1]], SamplingParams(max_tokens=2))
        assert type(caught.value) is kind
        if kind is EngineUnavailable:
            assert caught.value.status == status


# ------------------------------------------------------------------ reload
def test_load_reloads_in_place_and_the_release_path_is_the_remote_one():
    engine, http = _engine()
    engine.start(None, 0)
    http.calls.clear()
    report = engine.load(REMOTE_RELEASE, 1)
    assert report.reload_mode == "in_place" and engine.served_version() == 1
    assert http.paths("POST") == ["/pause?mode=wait", "/collective_rpc", "/resume"]
    assert http.calls[1][2]["kwargs"] == {"weights_path": REMOTE_RELEASE}


def test_a_failed_reload_resumes_and_keeps_the_served_version():
    engine, http = _engine({("POST", "/collective_rpc"): (500, {"error": "boom"})})
    engine.start(None, 0)
    with pytest.raises(EngineUnavailable, match="collective_rpc"):
        engine.load(REMOTE_RELEASE, 1)
    assert http.paths("POST")[-1] == "/resume" and engine.served_version() == 0


def test_a_server_that_cannot_resume_is_detached_not_killed_and_attaches_again():
    state = {"resume": (500, {"error": "stuck"})}
    engine, http = _engine({("POST", "/resume"): lambda b: state["resume"]})
    engine.start(None, 0)
    with pytest.raises(SamplerEngineError, match="/resume failed 3 times"):
        engine.load(REMOTE_RELEASE, 1)
    assert engine.served_version() is None and engine.detached and not engine.healthy()
    with pytest.raises(EngineUnavailable, match="not attached"):
        engine.generate_tokens([[1]], SamplingParams(max_tokens=2))
    state["resume"] = (200, {})
    engine.start(REMOTE_RELEASE, 1)  # the lifecycle manager restarted it: attach and reload again
    assert engine.served_version() == 1 and engine.detached is None


def test_a_reload_that_needs_a_restart_fails_instead(tmp_path):
    release = tmp_path / "r1"  # readable here, but not an overlay: the expert reload would restart
    release.mkdir()
    (release / "config.json").write_text(json.dumps({"architectures": ["X"]}))
    engine, _ = _engine(expert_reload=True)
    engine.start(None, 0)
    with pytest.raises(SamplerEngineError, match="lifecycle manager"):
        engine.load(release, 1)
    assert engine.served_version() == 0 and engine._served_dir is not None


def test_reload_variants_that_read_the_release_here_refuse_a_remote_only_path():
    engine, http = _engine(expert_reload=True)
    engine.start(None, 0)
    with pytest.raises(SamplerEngineError, match="not readable on this host"):
        engine.load(REMOTE_RELEASE, 1)
    assert "/pause?mode=wait" not in http.paths()


def test_r3_layer_counts_come_from_the_options_when_the_config_is_remote():
    with pytest.raises(SamplerEngineError, match="moe_layers"):
        _engine(return_routed_experts=True)[0].start(None, 0)
    engine, _ = _engine(return_routed_experts=True, moe_layers=60, dense_layers=1)
    engine.start(None, 0)
    assert (engine._moe_layers, engine._dense_layers) == (60, 1)
    assert engine.r3_layers() == {"moe_layers": 60, "dense_layers": 1}  # what an engine agent reports


def test_the_start_check_refuses_r3_without_a_layer_count_on_this_host(tmp_path):
    """Refused at the sampler's start (before any attach), with the fix in the message."""
    from yeto.rl.engine.engine_sampler_entry import SamplerSpecError, check_engine_host  # noqa: PLC0415

    engine, http = _engine(return_routed_experts=True)
    with pytest.raises(SamplerEngineError, match="config.json is not readable on this host") as refused:
        engine.check_this_host()
    assert "Mount the model's config.json on this host" in str(refused.value)
    assert "engine.options.moe_layers" in str(refused.value)
    with pytest.raises(SamplerSpecError, match="options.moe_layers is not set"):
        check_engine_host(engine)
    assert http.paths() == []  # nothing was asked of the server
    _engine(return_routed_experts=True, moe_layers=60)[0].check_this_host()  # the options give it
    _engine()[0].check_this_host()  # no R3: nothing to count
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text(json.dumps({"num_hidden_layers": 4, "first_k_dense_replace": 1,
                                                  "n_routed_experts": 8}))
    engine, _ = _engine(return_routed_experts=True, config={"base_dir": str(base)})
    engine.check_this_host()  # readable here
    assert engine.r3_layers_here(base) == (3, 1)
    check_engine_host(object())  # an adapter without the hook


# ------------------------------------------------------------------ stop
def test_stop_detaches_without_any_signal_or_request():
    engine, http = _engine()
    engine.start(None, 0)
    sent = len(http.calls)
    engine.stop()
    assert len(http.calls) == sent and engine.served_version() is None
    assert engine.last_exit["normal"] is True and "left running" in engine.last_exit["note"]
    with pytest.raises(EngineUnavailable, match="not attached"):
        engine.generate_tokens([[1]], SamplingParams(max_tokens=2))
    engine.stop()  # idempotent


# ------------------------------------------------------------------ behind the pool
def test_two_attached_engines_behind_the_pool_resend_a_call_whose_engine_went_away():
    state = {"a": None, "health": (200, {})}
    a, http_a = _engine({("POST", "/v1/completions"): lambda b: state["a"] or _completions(b),
                         ("GET", "/health"): lambda b: state["health"]})
    b, http_b = _engine(config={"host": "192.0.2.8"})
    pool = EnginePool({"a": a, "b": b}, clock=_Clock(), sleep=_Clock().sleep, probe_interval_s=None)
    pool.start(None, 2)
    assert pool.generate_tokens_routed([[1, 2]], SamplingParams(max_tokens=2), affinity="t1").route.engine_id == "a"
    state["a"] = state["health"] = (0, {"error": "ConnectError: connection refused"})
    routed = pool.generate_tokens_routed([[1, 2]], SamplingParams(max_tokens=2), affinity="t1")
    assert routed.route.engine_id == "b" and routed.route.migrated and routed.completions[0][0].token_ids == (7, 8)
    assert routed.route.identity.card_model == "MI355X" and routed.route.version == 2
    assert pool.engine_states()["a"]["down_by"] == "call" and http_b.paths("POST") == ["/v1/completions"]
    pool.stop()
    assert a.served_version() is None and b.served_version() is None


def test_a_spawning_adapter_is_not_a_pool_member(tmp_path):
    spawning = from_spec.build({"adapter": "vllm-server", "platform": "cuda",
                                "server": _server(base_dir=str(tmp_path), in_place_reload=False)})
    with pytest.raises(SamplerEngineError, match="does not declare pool_member"):
        EnginePool({"a": spawning})
    assert VllmRemoteEngine.pool_member is True and getattr(VllmServerEngine, "pool_member", False) is False


# ------------------------------------------------------------------ restart behind the adapter's back
def test_metrics_identity_reads_the_start_time_and_sums_the_counter():
    assert metrics_identity(_metrics(start=1700000000.5, prompt_tokens=1234.0)) == {
        "start_time": 1700000000.5, "counter": 1234.0}
    assert metrics_identity(_metrics(prompt_tokens=9.0)) == {"start_time": None, "counter": 9.0}
    assert metrics_identity("# nothing here\nother_metric 1\n") is None


@pytest.mark.parametrize("before,after", [
    (_metrics(start=100.0, prompt_tokens=5000.0), _metrics(start=200.0, prompt_tokens=0.0)),
    (_metrics(prompt_tokens=5000.0), _metrics(prompt_tokens=12.0)),  # multiprocess metrics: no start time
])
def test_a_server_restarted_behind_the_adapter_is_caught_by_the_health_check(before, after):
    metrics = _Metrics(before)
    engine, _ = _engine(metrics=metrics)
    report = engine.start(REMOTE_RELEASE, 4)
    assert report.detail["restart_detection"] == ("process_start_time" if "process_start" in before.split("\n", 1)[1]
                                                  else "counter-weak")
    assert engine.healthy() and engine.served_version() == 4
    metrics.text = after  # the lifecycle manager (or an OOM restart) brought up a fresh server on its base
    assert not engine.healthy()
    assert engine.served_version() is None and "restarted" in engine.detached["reason"]
    with pytest.raises(EngineUnavailable, match="not attached"):
        engine.generate_tokens([[1]], SamplingParams(max_tokens=2))
    engine.check_health()  # detached: /health alone, so the pool can attach it again
    engine.start(REMOTE_RELEASE, 4)
    assert engine.served_version() == 4 and engine.healthy()


def test_without_metrics_restart_detection_is_reported_unavailable():
    engine, _ = _engine()
    assert engine.start(None, 0).detail["restart_detection"] == "unavailable"
    assert engine.healthy()


def test_metrics_unreadable_at_attach_are_read_again_and_then_catch_a_restart():
    metrics = _Metrics(None)  # /metrics failed while attaching
    engine, _ = _engine(metrics=metrics)
    assert engine.start(REMOTE_RELEASE, 4).detail["restart_detection"] == "unavailable"
    metrics.text = _metrics(start=100.0, prompt_tokens=50.0)
    assert engine.healthy() and engine.served_version() == 4  # the first reading becomes the baseline
    metrics.text = _metrics(start=200.0, prompt_tokens=0.0)
    assert not engine.healthy() and "restarted" in engine.detached["reason"]


def test_the_abort_and_resume_control_calls_time_out_quickly():
    engine, http = _engine({("POST", "/pause?mode=abort"): {"status": "paused"}}, control_timeout_s=5.0)
    engine.start(None, 0)
    engine.load(REMOTE_RELEASE, 1)
    engine.call("POST", "/pause?mode=abort")
    assert http.timeouts["/resume"] == 5.0 and http.timeouts["/pause?mode=abort"] == 5.0
    assert http.timeouts["/collective_rpc"] == 3600.0  # a reload may take long
    with pytest.raises(SamplerEngineError, match="control_timeout_s"):
        _engine(control_timeout_s=0)


# ------------------------------------------------------------------ attaching again: what the server serves
def _detach(engine):
    engine._kill()  # what a transient failure does (e.g. a /resume that kept failing)
    assert engine.served_version() is None


def test_attaching_again_to_the_same_process_plans_from_the_release_it_serves(tmp_path):
    metrics = _Metrics(_metrics(start=100.0, prompt_tokens=10.0))
    engine, http = _engine(metrics=metrics)
    engine.start(None, 0)
    engine.load(REMOTE_RELEASE, 1)
    _detach(engine)
    metrics.text = _metrics(start=100.0, prompt_tokens=90.0)  # same process, still serving the release
    http.calls.clear()
    report = engine.start(REMOTE_RELEASE, 1)
    assert "/collective_rpc" not in http.paths() and engine.served_version() == 1
    assert report.detail["attached_serves"] == f"same process: still serves {REMOTE_RELEASE}"
    assert engine._served_dir == Path(REMOTE_RELEASE)  # the next overlay plans from it, not from base_dir


def test_attaching_again_to_a_restarted_server_plans_from_base_dir():
    metrics = _Metrics(_metrics(start=100.0, prompt_tokens=10.0))
    engine, http = _engine(metrics=metrics)
    engine.start(REMOTE_RELEASE, 1)
    _detach(engine)
    metrics.text = _metrics(start=300.0, prompt_tokens=0.0)
    http.calls.clear()
    report = engine.start(REMOTE_RELEASE, 1)
    assert report.detail["attached_serves"] == "restarted: base_dir"
    assert [b for m, p, b in http.calls if p == "/collective_rpc"] == [
        {"method": "reload_weights", "kwargs": {"weights_path": REMOTE_RELEASE}}]


@pytest.mark.parametrize("metrics_text", [None, _metrics(prompt_tokens=10.0)])
def test_attaching_again_when_it_cannot_tell_does_a_full_reload_or_refuses_a_partial_one(metrics_text):
    engine, http = _engine(metrics=_Metrics(metrics_text))
    engine.start(REMOTE_RELEASE, 1)
    _detach(engine)
    http.calls.clear()
    report = engine.start(REMOTE_RELEASE, 1)  # same release: reloaded in full anyway
    assert report.detail["attached_serves"].startswith("cannot tell")
    assert [b["method"] for m, p, b in http.calls if p == "/collective_rpc"] == ["reload_weights"]

    overlay, _ = _engine(metrics=_Metrics(metrics_text), expert_reload=True)
    overlay.start(None, 0)
    overlay._serving = Path(REMOTE_RELEASE)  # it had served a release before the detach
    _detach(overlay)
    with pytest.raises(SamplerEngineError, match="the weights the server serves are unknown"):
        overlay.start(REMOTE_RELEASE, 1)


def test_a_reload_that_failed_part_way_makes_the_next_one_full():
    state = {"rpc": (500, {"error": "boom"})}
    engine, http = _engine({("POST", "/collective_rpc"): lambda b: state["rpc"]},
                           metrics=_Metrics(_metrics(start=100.0)), expert_reload=True)
    engine.start(None, 0)
    engine._served_dir = Path(REMOTE_BASE)
    engine.options.expert_reload = False  # a plain reload fails after it was sent
    with pytest.raises(EngineUnavailable):
        engine.load(REMOTE_RELEASE, 1)
    assert engine._serving == "unknown" and engine.attached_serves() is None
    engine.options.expert_reload = True
    with pytest.raises(SamplerEngineError, match="the weights the server serves are unknown"):
        engine.load(REMOTE_RELEASE, 1)
    engine.options.expert_reload = False
    state["rpc"] = {"results": [None]}
    engine.load(REMOTE_RELEASE, 1)  # a full reload settles it
    assert engine._serving == Path(REMOTE_RELEASE) and engine.attached_serves() == Path(REMOTE_RELEASE)


def test_the_pool_takes_a_restarted_server_down_and_attaches_it_again_on_the_release():
    metrics = _Metrics(_metrics(prompt_tokens=100.0))
    a, http_a = _engine(metrics=metrics)
    b, _ = _engine(config={"host": "192.0.2.8"})
    pool = EnginePool({"a": a, "b": b}, probe_interval_s=None)
    pool.start(None, 0)
    pool.load(REMOTE_RELEASE, 1)
    metrics.text = _metrics(prompt_tokens=3.0)
    assert pool.probe()["a"] == "down" and pool.engine_states()["a"]["down_by"] == "health"
    http_a.calls.clear()
    assert pool.probe()["a"] == "up" and a.served_version() == 1
    assert [b for m, p, b in http_a.calls if p == "/collective_rpc"] == [
        {"method": "reload_weights", "kwargs": {"weights_path": REMOTE_RELEASE}}]


# ------------------------------------------------------------------ tied word embeddings
def test_a_tied_model_starts_on_a_release_with_the_tied_reload(tmp_path):
    from test_rl_vllm_tied_reload import _Server, _weights, _write  # noqa: PLC0415 - needs torch

    import torch  # noqa: PLC0415

    cold = _write(tmp_path / "cold", head="equal", seed=0)  # a Qwen3-style tied checkpoint
    release = _write(tmp_path / "r1", head="absent", seed=1)
    server = _Server(cold, shared=True)
    engine, http = _engine({("POST", "/collective_rpc"): lambda body: server.rpc(body, Path)},
                           config={"base_dir": str(cold), "precision": "bf16"}, tp=1)
    report = engine.start(release, 1)
    assert report.reload_mode == "in_place" and engine.served_version() == 1
    assert report.detail["tied_layout"] == "shared" and report.detail["tied_check"]["lm_head_rows_equal_release"]
    assert torch.equal(server.head, _weights(1)) and engine._served_dir == release
    rpc = [b["method"] for m, p, b in http.calls if p == "/collective_rpc"]
    assert rpc[0] == "yeto_tied_state" and "reload_weights" in rpc


def test_a_tied_release_with_the_base_config_unreadable_here_says_so(tmp_path):
    from test_rl_vllm_tied_reload import _write  # noqa: PLC0415 - needs torch

    release = _write(tmp_path / "r1", head="absent", seed=1)  # readable here; base_dir is remote only
    engine, http = _engine(tp=1)
    engine.start(None, 0)
    with pytest.raises(SamplerEngineError, match="config.json is not readable on this host"):
        engine.load(release, 1)
    assert "/pause?mode=wait" not in http.paths()


# ------------------------------------------------------------------ review round 5
def _rpc_methods(http):
    return [b["method"] for m, p, b in http.calls if p == "/collective_rpc"]


def test_a_reload_that_fails_after_a_restart_stays_unknown_at_the_next_attach():
    metrics = _Metrics(_metrics(start=100.0, prompt_tokens=10.0))
    state = {"rpc": {"results": [None]}}
    engine, http = _engine({("POST", "/collective_rpc"): lambda b: state["rpc"]}, metrics=metrics)
    engine.start(REMOTE_RELEASE, 1)
    _detach(engine)
    metrics.text = _metrics(start=200.0, prompt_tokens=0.0)  # restarted on base_dir
    state["rpc"] = (500, {"error": "died part way"})
    with pytest.raises(SamplerEngineError):
        engine.start(REMOTE_RELEASE, 1)  # restarted: base_dir, then the reload fails after its write
    _detach(engine)
    state["rpc"] = {"results": [None]}
    report = engine.start(REMOTE_RELEASE, 1)  # the same (new) process: its weights are unknown
    assert not report.detail["attached_serves"].startswith("restarted")
    assert "unknown" in report.detail["attached_serves"] and engine._serving == Path(REMOTE_RELEASE)


def test_a_detach_during_a_reload_still_resumes_the_server():
    engine, http = None, None

    def rpc(body):
        engine.stop()  # e.g. the pool stopping while the reload runs
        return {"results": [None]}

    engine, http = _engine({("POST", "/collective_rpc"): rpc})
    engine.start(None, 0)
    engine.load(REMOTE_RELEASE, 1)
    assert http.paths("POST")[-3:] == ["/pause?mode=wait", "/collective_rpc", "/resume"]
    assert http.paths("POST").count("/resume") == 1
    assert engine.served_version() is None and engine._serving == Path(REMOTE_RELEASE)  # detached, weights known


def test_an_engine_the_pool_took_out_without_a_detach_rejoins_without_attaching_again():
    metrics = _Metrics(_metrics(prompt_tokens=10.0))  # counter only: a re-attach could not tell
    a, http_a = _engine(metrics=metrics)
    b, _ = _engine(config={"host": "192.0.2.8"})
    pool = EnginePool({"a": a, "b": b}, probe_interval_s=None)
    pool.start(None, 0)
    pool.load(REMOTE_RELEASE, 1)
    pool._down("a", "call", "a call found it unhealthy")
    metrics.text = _metrics(prompt_tokens=40.0)  # the same process kept serving
    http_a.calls.clear()
    assert pool.probe()["a"] == "up" and a.served_version() == 1
    assert "/v1/models" not in http_a.paths() and "/collective_rpc" not in http_a.paths()
    pool.load(REMOTE_RELEASE_2, 2)  # and it catches up from what it serves
    assert a.served_version() == 2 and a._serving == Path(REMOTE_RELEASE_2)


def test_a_rejoin_after_a_restart_attaches_again():
    metrics = _Metrics(_metrics(start=100.0))
    engine, http = _engine(metrics=metrics)
    engine.start(REMOTE_RELEASE, 1)
    metrics.text = _metrics(start=200.0)
    http.calls.clear()
    report = engine.rejoin(REMOTE_RELEASE, 1)
    assert report.detail["attached_serves"] == "restarted: base_dir" and "/v1/models" in http.paths()
    assert _rpc_methods(http) == ["reload_weights"] and engine.served_version() == 1


def test_a_fresh_adapter_does_not_take_the_server_to_serve_base_dir():
    engine, http = _engine(first_attach_serves_base=False)
    report = engine.start(None, 0)  # the server may still serve a release of an earlier run
    assert "unknown" in report.detail["attached_serves"]
    assert [b for m, p, b in http.calls if p == "/collective_rpc"] == [
        {"method": "reload_weights", "kwargs": {"weights_path": REMOTE_BASE}}]
    overlay, overlay_http = _engine(first_attach_serves_base=False, expert_reload=True)
    with pytest.raises(SamplerEngineError, match="vllm-agent"):
        overlay.start(None, 0)
    assert "/pause?mode=wait" not in overlay_http.paths()
    trusted, trusted_http = _engine(first_attach_serves_base=True, expert_reload=True)
    trusted.start(None, 0)
    assert "/collective_rpc" not in trusted_http.paths()


def test_only_a_weight_writing_rpc_makes_a_failed_reload_unknown():
    from yeto.rl.adapters.sampler_engines import vllm_expert_reload  # noqa: PLC0415

    engine, http = _engine()
    engine.start(REMOTE_RELEASE, 1)

    def cache_then_fail(model_dir, version):
        engine.call("POST", "/collective_rpc", {"method": vllm_expert_reload.RELEASE_CACHE_METHOD, "kwargs": {}})
        raise SamplerEngineError("the memory guard refused")

    engine.reload_in_place = cache_then_fail
    with pytest.raises(SamplerEngineError, match="memory guard"):
        engine.load(REMOTE_RELEASE_2, 2)
    assert engine._serving == Path(REMOTE_RELEASE) and engine.attached_serves() == Path(REMOTE_RELEASE)


# ------------------------------------------------------------------ interface for adapters built on it
def test_request_headers_go_with_every_request_and_httpx_call_sends_them(monkeypatch):
    class _Keyed(VllmRemoteEngine):
        def request_headers(self):
            return {"Authorization": "Bearer test-key"}

    http, metrics = _Http(_routes({})), _Metrics(_metrics(start=1.0))
    engine = _Keyed(ServerConfig(**_server()), VllmRemoteOptions(platform="rocm", tp=8), http=http,
                    http_text=metrics)
    engine.start(REMOTE_RELEASE, 1)
    engine.generate_tokens([[1]], SamplingParams(max_tokens=2))
    assert set(http.headers) >= {"/health", "/v1/models", "/collective_rpc", "/v1/completions"}
    assert all(h == {"Authorization": "Bearer test-key"} for h in http.headers.values())
    assert metrics.headers == {"Authorization": "Bearer test-key"}
    plain, plain_http = _engine()
    plain.start(None, 0)
    assert set(plain_http.headers.values()) == {None}  # no headers: the 4-argument http as before

    httpx = pytest.importorskip("httpx")
    from yeto.rl.adapters.sampler_engines import server  # noqa: PLC0415

    sent = {}

    class _Response:
        status_code, content = 200, b"{}"

        def json(self):
            return {}

    monkeypatch.setattr(httpx, "request", lambda method, url, **kw: sent.update(kw) or _Response())
    assert server.httpx_call("GET", f"{URL}/health", None, 1.0, headers={"X-Key": "test"}) == (200, {})
    assert sent["headers"] == {"X-Key": "test"} and sent["trust_env"] is False
    server.httpx_call("GET", f"{URL}/health", None, 1.0)
    assert sent["headers"] is None


def test_attach_checked_attaches_and_checks_without_reloading_for_an_adapter_with_its_own_start():
    class _OwnStart(VllmRemoteEngine):
        def start(self, release_dir, version):
            self.own_side = "up"  # e.g. an agent brought up first
            detail = self.attach_checked()
            self._version = int(version)
            return detail

    http = _Http(_routes({}))
    engine = _OwnStart(ServerConfig(**_server()), VllmRemoteOptions(platform="rocm", tp=8), http=http,
                       http_text=_Metrics(_metrics(start=1.0)))
    detail = engine.start(REMOTE_RELEASE, 2)
    assert detail["attached"] == URL and detail["attached_model"]["model"] == "yeto-policy"
    assert detail["restart_detection"] == "process_start_time" and "/collective_rpc" not in http.paths()
    assert engine.served_version() == 2 and engine.healthy()


def test_the_remote_adapter_is_a_token_sampler_engine_by_its_own_attributes():
    """Python 3.12's runtime-checkable isinstance uses inspect.getattr_static."""
    import inspect  # noqa: PLC0415
    import typing  # noqa: PLC0415

    from yeto.rl.engine.sampler_engine import SamplerEngine, TokenSamplerEngine  # noqa: PLC0415

    engine, _ = _engine()
    for protocol in (SamplerEngine, TokenSamplerEngine):
        missing = [name for name in sorted(typing._get_protocol_attrs(protocol))
                   if inspect.getattr_static(engine, name, None) is None]
        assert missing == [] and isinstance(engine, protocol)


# ------------------------------------------------------------------ spec + the old adapter
def test_spec_builds_the_remote_adapter_with_the_vllm_rollout_fields():
    engine = from_spec.build({"adapter": "vllm-remote", "platform": "rocm", "server": _server(),
                              "options": {"tp": 8, "moe_layers": 60, "dense_layers": 1},
                              "rollout_fields": {"routed_experts": True, "top_logprobs_num": 4}})
    assert type(engine) is VllmRemoteEngine and isinstance(engine, AttachedServer)
    assert isinstance(engine.options, VllmRemoteOptions)
    assert engine.returns_routed_experts and engine.top_logprobs_num == 4 and engine.config.url == URL
    with pytest.raises(ValueError, match="vllm-remote returns routed experts"):
        from_spec.build({"adapter": "vllm-remote", "platform": "npu", "server": _server(),
                         "rollout_fields": {"routed_experts": True}})


def test_vllm_server_spec_parsing_and_lifecycle_are_unchanged(tmp_path):
    assert ENGINE_ADAPTERS["vllm-server"] == "yeto.rl.adapters.sampler_engines.vllm_server:VllmServerEngine"
    assert engine_class("vllm-server") is VllmServerEngine
    assert not issubclass(VllmServerEngine, AttachedServer)
    assert from_spec.options_type(VllmServerEngine) is VllmOptions
    with pytest.raises(ValueError, match="vllm-server returns routed experts"):
        from_spec.build({"adapter": "vllm-server", "platform": "npu", "server": _server(base_dir=str(tmp_path)),
                         "rollout_fields": {"routed_experts": True}})
    with pytest.raises(ValueError, match="platform = 'ppu': vllm-server runs on cuda / rocm / npu only"):
        from_spec.build({"adapter": "vllm-server", "platform": "ppu", "server": _server(base_dir=str(tmp_path))})
    engine = from_spec.build({"adapter": "vllm-server", "platform": "cuda",
                              "server": _server(base_dir=str(tmp_path), in_place_reload=False)})
    assert type(engine.options) is VllmOptions and engine.served_version() is None
    with pytest.raises(SamplerEngineError, match="is not running"):  # the spawning adapter's own rule
        engine.generate_tokens([[1]], SamplingParams(max_tokens=2))


# ------------------------------------------------------------------ explicit non-delivery classification (PR-3)
def test_engine_unavailable_non_delivery_defaults_conservative():
    assert EngineUnavailable("msg").non_delivery is False
    assert EngineUnavailable("msg", status=503).non_delivery is False
    assert EngineUnavailable("msg", status=0, non_delivery=True).non_delivery is True
    assert EngineUnavailable("msg", status=503, non_delivery=True).non_delivery is True


def test_httpx_call_classifies_pre_and_post_dispatch_errors(monkeypatch):
    httpx = pytest.importorskip("httpx")
    from yeto.rl.adapters.sampler_engines import server  # noqa: PLC0415

    cases = [
        (httpx.ConnectError("refused"), True),
        (httpx.ConnectTimeout("connect timed out"), True),
        (httpx.PoolTimeout("pool full"), True),
        (httpx.ProxyError("proxy refused"), True),
        (httpx.ReadTimeout("read timed out"), False),
        (httpx.WriteTimeout("write timed out"), False),
        (httpx.RemoteProtocolError("peer closed"), False),
        (httpx.HTTPError("generic"), False),
    ]
    for exc, want_nd in cases:
        def raise_exc(method, url, exc=exc, **kw):
            raise exc

        monkeypatch.setattr(httpx, "request", raise_exc)
        status, data = server.httpx_call("POST", f"{URL}/v1/completions", {"prompt": [[1]]}, 5.0)
        assert status == 0 and isinstance(data, dict)
        assert data["non_delivery"] is want_nd, f"{type(exc).__name__} expected non_delivery={want_nd}"
        assert type(exc).__name__ in data["error"]


@pytest.mark.parametrize("status_code, headers, content, want_nd", [
    (502, {"x-yeto-non-delivery": "1"}, b'{"error":"bad gateway"}', True),
    (503, {"X-Yeto-Non-Delivery": "1"}, b"", True),
    (503, {"x-yeto-non-delivery": "1"}, b"proxy rejected", True),
    (502, {}, b'{"error":"bad gateway"}', False),
    (503, {"x-yeto-non-delivery": "0"}, b'{"error":"overloaded"}', False),
    (500, {"x-yeto-non-delivery": "1"}, b'{"error":"oom"}', False),
    (500, {}, b'{"error":"oom","non_delivery":true}', False),
    (504, {"x-yeto-non-delivery": "1"}, b'{"error":"timeout"}', False),
])
def test_httpx_call_classifies_http_5xx_headers_and_preserves_tuple(monkeypatch, status_code, headers,
                                                                   content, want_nd):
    httpx = pytest.importorskip("httpx")
    from yeto.rl.adapters.sampler_engines import server  # noqa: PLC0415

    class _Resp:
        def __init__(self):
            self.status_code = status_code
            self.headers = headers
            self.content = content
            self.text = content.decode("utf-8", errors="replace")

        def json(self):
            return json.loads(self.text)

    monkeypatch.setattr(httpx, "request", lambda method, url, **kw: _Resp())
    got_status, data = server.httpx_call("POST", f"{URL}/v1/completions", {"prompt": [[1]]}, 5.0)
    assert got_status == status_code
    assert server.is_non_delivery_data(data) is want_nd


def test_attached_server_maps_pre_and_post_dispatch_and_detached_and_legacy_stubs(monkeypatch):
    httpx = pytest.importorskip("httpx")
    from yeto.rl.adapters.sampler_engines import server  # noqa: PLC0415

    # Detached adapter (_check_alive): request was never sent -> non_delivery=True
    unattached, _ = _engine()
    with pytest.raises(EngineUnavailable, match="not attached") as caught:
        unattached.generate_tokens([[1]], SamplingParams(max_tokens=2))
    assert caught.value.status == 0 and caught.value.non_delivery is True

    # Legacy fake http stub returning (status, dict) without non_delivery -> conservative False
    state = {"answer": (0, {"error": "legacy no answer"})}
    legacy, _ = _engine({("POST", "/v1/completions"): lambda b: state["answer"]})
    legacy.start(None, 0)
    for ans in ((0, {"error": "legacy"}), (500, {"error": "oom"}), (503, {"error": "busy"}), (0, None)):
        state["answer"] = ans
        with pytest.raises(EngineUnavailable) as caught:
            legacy.generate_tokens([[1]], SamplingParams(max_tokens=2))
        assert caught.value.status == ans[0] and caught.value.non_delivery is False

    # End-to-end via httpx_call on AttachedServer.call
    outcome: dict[str, object] = {}

    base_routes = _routes({})

    def fake_request(method, url, **kw):
        path = url[len(URL):]
        if path == "/v1/completions":
            action = outcome["next"]
            if isinstance(action, Exception):
                raise action
            return action
        return httpx.Response(200, json=base_routes[(method, path)])

    monkeypatch.setattr(httpx, "request", fake_request)
    engine = VllmRemoteEngine(ServerConfig(**_server()), VllmRemoteOptions(platform="rocm", tp=8),
                              http=server.httpx_call, http_text=_Metrics(_metrics(start=1.0)))
    engine.start(None, 0)

    for action, want_status, want_nd in [
        (httpx.ConnectError("refused"), 0, True),
        (httpx.ConnectTimeout("connect timeout"), 0, True),
        (httpx.PoolTimeout("pool timeout"), 0, True),
        (httpx.ProxyError("proxy error"), 0, True),
        (httpx.Response(503, headers={"x-yeto-non-delivery": "1"}, json={"error": "not forwarded"}), 503, True),
        (httpx.Response(502, headers={"x-yeto-non-delivery": "1"}, text="tunnel down"), 502, True),
        (httpx.ReadTimeout("read timeout"), 0, False),
        (httpx.WriteTimeout("write timeout"), 0, False),
        (httpx.RemoteProtocolError("reset"), 0, False),
        (httpx.Response(500, json={"error": "cuda oom"}), 500, False),
        (httpx.Response(503, json={"error": "engine overloaded"}), 503, False),
    ]:
        outcome["next"] = action
        with pytest.raises(EngineUnavailable) as caught:
            engine.generate_tokens([[1]], SamplingParams(max_tokens=2))
        assert caught.value.status == want_status and caught.value.non_delivery is want_nd



def test_the_remote_adapter_reloads_in_place_for_the_turn_switch():
    a, _ = _engine()
    b, _ = _engine(config={"host": "192.0.2.8"})
    assert EnginePool({"a": a, "b": b}).reloads_in_place is True
