"""Exercise the native LoRA release path through a simulated SGLang HTTP server."""

from __future__ import annotations

import base64
import json
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import numpy as np
import pytest

from test_stage1_gaps import _sampler_spec
from test_ssh_sampler_pool import conf
from yeto.launch.ssh_sampler_pool import spec_node_problems
from yeto.rl.adapters.sampler_engines import from_spec
from yeto.rl.adapters.sampler_engines.sglang_server import decode_routed_experts, summarize_server_info
from yeto.rl.engine import engine_sampler_entry as entry
from yeto.rl.engine import lora_release_merge
from yeto.rl.engine.engine_sampler import build_engine_sampler
from yeto.rl.engine.policy_release import LORA, PolicyRelease, ReleaseNotLoaded
from yeto.rl.engine.role_switch import sampler_spec_on_release
from yeto.rl.engine.sampler_checks import PortReleaseLoader, PostLoadChecks
from yeto.rl.engine.sampler_engine import SamplerEngineError, SamplingParams


def _value(argv, flag):
    assert argv.count(flag) == 1
    return argv[argv.index(flag) + 1]


def _release(version):
    return PolicyRelease(version + 1, version, f"policy-{version}", f"v{version}", weights=LORA,
                         manifest={"lora": {"routed_experts": True, "experts_shared_outer": True, "rank": 32}})


class Server:
    def __init__(self, tmp_path):
        self.section = from_spec.deepseek_v41_b200(tmp_path)
        self.calls = []
        self.failure = None
        self.process = Mock()
        self.process.poll.return_value = None
        self.spawn = Mock(return_value=self.process)
        self.engine = from_spec.build(self.section)
        self.engine._metrics_probe = lambda argv: False
        self.engine._spawn = self.spawn
        self.engine._http = self.http

    def http(self, method, url, body, timeout):
        path = url.removeprefix(self.engine.config.url)
        self.calls.append((method, path, body))
        if path == self.failure:
            return 200, {"success": False, "message": "server refused"}
        if path == "/generate":
            if body["sampling_params"]["max_new_tokens"] == 0:
                ids = body.get("input_ids") or list(range(len(body["text"])))
                return 200, {"meta_info": {"input_token_logprobs": [[-0.5, x] for x in ids]}}
            return 200, {"text": "done", "meta_info": {"finish_reason": {"type": "stop"},
                                                       "output_token_logprobs": [[-0.3, 5]]}}
        return 200, {"success": True}


def test_b200_preset_json_roundtrip_and_optional_flags(tmp_path):
    section = json.loads(json.dumps(from_spec.deepseek_v41_b200(tmp_path, max_lora_rank=32)))
    assert section["server"]["precision"] == section["server"]["quant_scheme"] == "bf16"
    assert section["options"]["dtype"] == "bfloat16"
    assert section["options"]["max_running_requests"] == 256
    assert section["options"]["chunked_prefill_size"] == 32768
    assert section["options"]["cuda_graph_max_bs_decode"] == 128
    assert section["options"]["routed_experts_encoding"] == "zstd"
    section["options"].update(max_running_requests=48, chunked_prefill_size=4096, cuda_graph_max_bs_decode=48)
    engine = from_spec.build(section)
    engine._metrics_probe = lambda argv: False
    argv = engine.argv(tmp_path)
    assert engine.supports_lora_hotload and engine.identity.topology == "tp8"
    assert engine.options.nnodes == 1 and engine.options.node_rank == 0
    assert _value(argv, "--routed-experts-encoding") == "zstd"
    assert argv.count("--enable-return-routed-experts") == 1
    assert argv.count("--no-enable-decoder-swa-bounded-replay") == 1
    assert {"--enable-lora", "--experts-shared-outer-loras", "--lora-use-virtual-experts"} <= set(argv)
    for flag, value in {
        "tp": 8, "ep-size": 8, "attn-dp-size": 1, "max-lora-rank": 32, "max-device-loras": 3,
        "lora-backend": "triton", "attention-backend": "dsv4", "reasoning-parser": "deepseek-v41",
        "tool-call-parser": "deepseekv41", "dtype": "bfloat16", "context-length": 262144,
        "kv-cache-dtype": "fp8_e4m3", "mem-fraction-static": 0.85, "max-running-requests": 48,
        "chunked-prefill-size": 4096, "cuda-graph-max-bs-decode": 48,
    }.items():
        assert _value(argv, "--" + flag) == str(value)
    assert json.loads(_value(argv, "--engram-config")) == {"placement": "cpu", "replication": "per_node"}
    start = argv.index("--lora-target-modules") + 1
    assert set(argv[start:start + 9]) == {"wq_a", "wq_b", "wkv", "wo_a", "wo_b", "gate_up_proj",
                                         "down_proj", "gate_up_proj_moe", "down_proj_moe"}


def test_native_switch_and_rollback(tmp_path, monkeypatch):
    api = Server(tmp_path)
    merge = Mock(side_effect=AssertionError("must not merge a stacked adapter"))
    monkeypatch.setattr(lora_release_merge, "merge_lora_release", merge)
    loader = PortReleaseLoader(api.engine, PostLoadChecks(fixed_prompts=[]), Mock())
    loader.start(None, 0)
    loader(_release(1), tmp_path / "a")
    api.calls.clear()
    loader(_release(2), tmp_path / "b")
    assert api.calls == [
        ("POST", "/load_lora_adapter", {"lora_name": "yeto_v2", "lora_path": str(tmp_path / "b")}),
        ("POST", "/flush_cache", {}),
        ("POST", "/unload_lora_adapter", {"lora_name": "yeto_v1"}),
    ]
    for failure in ("/load_lora_adapter", "/flush_cache"):
        api.failure = failure
        with pytest.raises(ReleaseNotLoaded, match="server refused"):
            loader(_release(3), tmp_path / "c")
        assert loader.ready and api.engine.served_version() == 2
        assert ("POST", "/unload_lora_adapter", {"lora_name": "yeto_v2"}) not in api.calls
    assert api.calls[-1] == ("POST", "/unload_lora_adapter", {"lora_name": "yeto_v3"})
    api.engine.generate(["prompt"], SamplingParams(max_tokens=1))
    api.engine.generate_tokens([[1, 2]], SamplingParams(max_tokens=1))
    assert api.engine.score("a", "b") == [-0.5]
    assert api.engine.score_tokens("a", [5]) == [-0.5]
    assert [body["lora_path"] for _, path, body in api.calls if path == "/generate"] == ["yeto_v2"] * 6
    merge.assert_not_called()
    api.spawn.assert_called_once()


def test_adapter_switch_drains_an_in_flight_request_before_flushing(tmp_path):
    api = Server(tmp_path)
    engine = api.engine
    engine.start(None, 0)
    engine.load_lora_adapter(tmp_path, 1)
    entered, staged, finish = threading.Event(), threading.Event(), threading.Event()

    def http(method, url, body, timeout):
        if url.endswith("/generate"):
            entered.set()
            assert finish.wait(5)
        if url.endswith("/load_lora_adapter"):
            staged.set()
        return api.http(method, url, body, timeout)

    api.calls.clear()
    engine._http = http
    with ThreadPoolExecutor(2) as executor:
        generation = executor.submit(engine.generate, ["q"], SamplingParams(max_tokens=1))
        assert entered.wait(5)
        switch = executor.submit(engine.load_lora_adapter, tmp_path / "b", 2)
        assert staged.wait(5)
        finish.set()
        generation.result()
        switch.result()
    paths = [path for _, path, _ in api.calls]
    assert paths.index("/generate") < paths.index("/flush_cache") < paths.index("/unload_lora_adapter")
    assert api.calls[paths.index("/generate")][2]["lora_path"] == "yeto_v1"


@pytest.mark.parametrize("version", [0, 5])
def test_latest_lora_starts_on_immutable_base_and_binds_exact_release(tmp_path, version):
    api = Server(tmp_path)
    releases = Mock()
    release = _release(version)
    releases.latest.return_value = release
    releases.resolve.return_value = tmp_path / "adapter"
    spec = _sampler_spec(tmp_path, engine=api.section, start_on_latest=True, base_dir=str(tmp_path))
    spec["engine"]["options"]["enable_lora"] = False
    resolved = sampler_spec_on_release(spec, releases)
    assert resolved["base_dir"] == resolved["engine"]["server"]["base_dir"] == str(tmp_path)
    assert resolved["engine"]["options"]["enable_lora"]
    assert not spec["engine"]["options"]["enable_lora"]
    if version == 0:
        del resolved["initial_lora_dir"]
    releases.latest.return_value = _release(version + 1)
    island = build_engine_sampler(entry.island_config(resolved), engine=api.engine, releases=releases,
                                  buffer=Mock(), prompts=Mock(), reward=Mock(), emit=Mock(),
                                  checks=PostLoadChecks(fixed_prompts=[]))
    assert island.loop.require_release and island.follower.release == release
    assert releases.resolve.call_count == (2 if version == 0 else 1)
    releases.resolve.assert_called_with(release)
    assert api.engine.served_version() == version
    assert _value(api.spawn.call_args.args[0], "--model-path") == str(tmp_path)
    assert api.calls[-2][2]["lora_path"] == str(tmp_path / "adapter")
    assert api.calls[-1][1] == "/flush_cache"


@pytest.mark.parametrize("prefix", ["SKYPILOT_", "YETO_MEMBER_"])
@pytest.mark.parametrize("rank", [0, 1])
def test_distributed_entry(tmp_path, monkeypatch, prefix, rank):
    section = from_spec.deepseek_v41_b200(tmp_path, nnodes=2)
    section["options"]["nccl_port"] = 30666
    spec = _sampler_spec(tmp_path, engine=section, dist_port=31000)
    env = {prefix + "NODE_IPS": "192.0.2.1\n192.0.2.2", prefix + "NUM_NODES": "2", prefix + "NODE_RANK": str(rank)}
    process = Mock()
    process.poll.return_value = process.wait.return_value = 0
    spawn = Mock(return_value=process)

    def build(spec):
        engine = from_spec.build(spec["engine"])
        engine._spawn, engine._metrics_probe = spawn, lambda argv: False
        engine._http = Mock(side_effect=AssertionError("worker must not poll HTTP"))
        return engine

    monkeypatch.setattr(entry, "build_engine", build)
    main = Mock(return_value=3)
    monkeypatch.setattr(entry, "_run", main)
    lease = Mock(side_effect=AssertionError("worker attempted to claim lease"))
    monkeypatch.setattr(entry, "incarnation_lease", lease)
    if rank:
        assert entry.run(spec, environ=env) == 0
        main.assert_not_called()
        lease.assert_not_called()
        process.wait.assert_called_once()
        argv = spawn.call_args.args[0]
    else:
        assert entry.run(spec, environ=env) == 3
        main.assert_called_once()
        assert main.call_args.args[2].require_release
        argv = build(main.call_args.args[0]).argv(tmp_path)
    for flag, value in (("nnodes", 2), ("node-rank", rank), ("tp", 16), ("ep-size", 16),
                        ("dist-init-addr", "192.0.2.1:31000"), ("nccl-port", 30666)):
        assert _value(argv, "--" + flag) == str(value)
    assert _value(argv, "--attn-dp-size") == "16"
    assert json.loads(_value(argv, "--engram-config")) == {"placement": "cpu", "replication": "none"}
    assert not section["options"].get("dist_init_addr")


def test_worker_exit_and_distributed_capacity(tmp_path):
    with pytest.raises(entry.SamplerSpecError, match="head node"):
        entry.member_spec({"engine": from_spec.deepseek_v41_b200(tmp_path, nnodes=2)}, {})
    api = Server(tmp_path)
    api.process.wait.return_value = api.process.poll.return_value = 7
    with pytest.raises(SamplerEngineError, match="code 7"):
        api.engine.run_worker()
    assert not api.calls
    ssh = conf(devices=list(range(8)))
    spec = {"nodes_per_member": 2, "engine": {"options": {"tp": 16}}}
    assert not spec_node_problems(ssh, spec)
    assert spec_node_problems(ssh, {**spec, "nodes_per_member": 1})
    spec["engine"]["options"]["tp"] = 17
    assert spec_node_problems(ssh, spec)


def test_cold_lora_sampler_waits_for_release(tmp_path):
    api = Server(tmp_path)
    spec = _sampler_spec(tmp_path, engine=api.section)
    releases = Mock(spec=["latest"])
    releases.latest.return_value = None
    events = Mock()
    island = build_engine_sampler(entry.island_config(spec), engine=api.engine, releases=releases,
                                  buffer=Mock(), prompts=Mock(), reward=Mock(), emit=events,
                                  should_stop=lambda: True, checks=PostLoadChecks(fixed_prompts=[]))
    assert island.loop.require_release and not island.loop._admit(0)
    events.assert_any_call("rl_sampler_waiting_policy", rollout_id=0)
    assert not any(path == "/generate" for _, path, _ in api.calls)


def test_minimal_lora_options_and_manifest_inference(tmp_path):
    section = from_spec.deepseek_v41_b200(tmp_path)
    section["options"] = {"tp": 8, "enable_lora": True}
    engine = from_spec.build(section)
    engine._metrics_probe = lambda argv: False
    argv = engine.argv(tmp_path)
    assert _value(argv, "--max-lora-rank") == "64" and _value(argv, "--lora-target-modules") == "all"
    releases = Mock()
    releases.latest.return_value = _release(2)
    releases.resolve.return_value = tmp_path / "adapter"
    opts = sampler_spec_on_release({"engine": section}, releases)["engine"]["options"]
    assert opts["max_lora_rank"] == 32 and opts["lora_backend"] == "triton"
    assert opts["experts_shared_outer_loras"] and opts["lora_use_virtual_experts"]
    distributed = from_spec.build(from_spec.deepseek_v41_b200(tmp_path, nnodes=2))
    with pytest.raises(SamplerEngineError, match="dist_init_addr"):
        distributed.argv(tmp_path)


def test_restart_clears_previous_adapter(tmp_path):
    api = Server(tmp_path)
    api.engine.start(None, 0)
    api.engine.load_lora_adapter(tmp_path / "a", 1)
    api.process.poll.return_value = 0
    api.spawn.return_value = Mock()
    api.spawn.return_value.poll.return_value = None
    api.engine.start(None, 0)
    api.engine.generate(["q"], SamplingParams(max_tokens=1))
    assert "lora_path" not in api.calls[-1][2]


@pytest.mark.usefixtures("ports_v1_pin")
@pytest.mark.parametrize("nnodes", [1, 2])
def test_rank_zero_runs_one_round_on_the_latest_adapter(tmp_path, monkeypatch, nnodes):
    from yeto.rl.engine import role_switch

    base = tmp_path / "base"
    base.mkdir()
    api = Server(base)
    api.process.wait.return_value = 0
    section = from_spec.deepseek_v41_b200(base, nnodes=nnodes)
    if nnodes > 1:
        section["options"]["dist_init_addr"] = "192.0.2.1:29500"
    spec = _sampler_spec(tmp_path, engine=section, num_rollouts=1, start_on_latest=True,
                         checks={"fixed_prompts": []})
    releases, _ = entry.build_stores(spec)
    releases.release(7, "h7", lambda path: (path / "adapter_model.safetensors").write_bytes(b"adapter"),
                     weights=LORA, manifest=_release(7).manifest)

    def build(resolved):
        engine = from_spec.build(resolved["engine"])
        engine._spawn, engine._metrics_probe = api.spawn, lambda argv: False

        def http(method, url, body, timeout):
            status, result = api.http(method, url, body, timeout)
            if url.endswith("/generate"):
                return status, [result] * len(body["text"])
            return status, result

        engine._http = http
        return engine

    monkeypatch.setattr(entry, "build_engine", build)
    resolve = Mock(wraps=sampler_spec_on_release)
    monkeypatch.setattr(role_switch, "sampler_spec_on_release", resolve)
    assert entry.run(spec, resource_sampler=lambda emit: None) == 1
    resolve.assert_called_once()
    assert _value(api.spawn.call_args.args[0], "--model-path") == str(base)
    calls = [(path, body) for _, path, body in api.calls if path in
             {"/load_lora_adapter", "/flush_cache", "/generate"}]
    assert [path for path, _ in calls[:2]] == ["/load_lora_adapter", "/flush_cache"]
    assert calls[2:] and all(body["lora_path"] == "yeto_v7" for _, body in calls[2:])
    (tape,) = (tmp_path / "tape").glob("events.*.jsonl")
    events = [json.loads(line) for line in tape.read_text().splitlines()]
    assert [event["policy_version"] for event in events if event["event"] == "rl_sampler_round"] == [7]


def test_b200_environment_defaults_and_overrides(tmp_path):
    expected = {
        "SGLANG_OPT_FUSE_WQA_WKV": "0", "SGLANG_DSV4_FP4_EXPERTS": "0",
        "SGLANG_OPT_FP8_WO_A_GEMM": "0", "SGLANG_OPT_DEEPGEMM_HC_PRENORM": "0",
        "SGLANG_SKIP_CHECKPOINT_LOAD_CHECK": "1", "SGLANG_DISABLE_MULTIMEM_AG": "1",
    }
    section = from_spec.deepseek_v41_b200(tmp_path)
    key = "SGLANG_OPT_DEEPGEMM_HC_PRENORM"
    assert from_spec.build(section).env() == {**expected, key: "1"}
    section["server"]["in_place_reload"] = True
    assert from_spec.build(section).env() == expected
    section["server"]["in_place_reload"] = False
    section["server"]["extra_env"][key] = "0"
    assert from_spec.build(section).env() == expected
    section["server"].pop("extra_env")
    for options in ({"attention_backend": "dsv4"}, {"enable_lora": True, "lora_target_modules": ["wq_a"]}):
        section["options"] = options
        assert from_spec.build(section).env() == {**expected, key: "1" if options.get("enable_lora") else "0"}
    section["server"]["extra_env"] = {"SGLANG_DISABLE_MULTIMEM_AG": "0"}
    assert from_spec.build(section).env() == {**expected, key: "1", "SGLANG_DISABLE_MULTIMEM_AG": "0"}
    section["options"] = {"enable_lora": True}
    engine = from_spec.build(section)
    assert engine.options.max_device_loras == 3
    assert not engine.options.enable_return_routed_experts and not engine.options.disable_decoder_swa_bounded_replay
    assert "SGLANG_OPT_FUSE_WQA_WKV" not in engine.env()
    section["options"]["max_device_loras"] = 2
    with pytest.raises(SamplerEngineError, match="3 device slots"):
        from_spec.build(section)


def test_attention_dp_lora_pins_adapter_and_requires_four_slots(tmp_path):
    two_node = from_spec.deepseek_v41_b200(tmp_path, nnodes=2)
    assert two_node["options"]["max_device_loras"] == 4
    two_node["options"]["max_device_loras"] = 3
    with pytest.raises(SamplerEngineError, match="4 device slots"):
        from_spec.build(two_node)
    two_node["options"]["max_device_loras"] = 4
    engine = from_spec.build(two_node)
    calls = []
    engine.call = lambda method, path, payload, timeout_s=None: (calls.append((path, dict(payload))), {"success": True})[1]
    engine.load_lora_adapter(tmp_path / "lora_v3", 3)
    assert calls[0] == ("/load_lora_adapter", {"lora_name": "yeto_v3", "lora_path": str(tmp_path / "lora_v3"), "pinned": True})
    assert calls[1][0] == "/flush_cache"

    one_node = from_spec.deepseek_v41_b200(tmp_path, nnodes=1)
    assert one_node["options"]["max_device_loras"] == 3
    engine1 = from_spec.build(one_node)
    calls1 = []
    engine1.call = lambda method, path, payload, timeout_s=None: (calls1.append((path, dict(payload))), {"success": True})[1]
    engine1.load_lora_adapter(tmp_path / "lora_v4", 4)
    assert calls1[0] == ("/load_lora_adapter", {"lora_name": "yeto_v4", "lora_path": str(tmp_path / "lora_v4")})


@pytest.mark.parametrize("failure", [None, 400, 503, 500])
def test_adapter_flush_backoff_and_bounded_rollback(tmp_path, failure):
    api = Server(tmp_path)
    engine = api.engine
    engine.start(None, 0)
    engine.load_lora_adapter(tmp_path, 1)
    now, timeouts = [0.0], []

    def http(method, url, body, timeout):
        if url.endswith("/flush_cache"):
            timeouts.append(timeout)
            if failure or len(timeouts) <= 2:
                return failure or (400 if len(timeouts) == 1 else 503), {"message": "busy"}
        return api.http(method, url, body, timeout)

    engine._sleep = lambda delay: now.append(now[-1] + delay)
    engine._clock = lambda: now[-1]
    engine._http = http
    if failure:
        with pytest.raises(SamplerEngineError, match=f"HTTP {failure}"):
            engine.load_lora_adapter(tmp_path, 2)
        assert engine.served_version() == 1
        assert api.calls[-1] == ("POST", "/unload_lora_adapter", {"lora_name": "yeto_v2"})
        assert (len(timeouts) == 1) == (failure == 500)
    else:
        engine.load_lora_adapter(tmp_path, 2)
        assert engine.served_version() == 2 and now == pytest.approx([0, 0.1, 0.3])
    assert now[-1] <= 30 and all(0 < t <= 30 - start for t, start in zip(timeouts, now, strict=True))


@pytest.mark.parametrize("stop", ["_kill", "stop"])
def test_pending_unloads_retried_before_staging_and_reset_at_shutdown(tmp_path, stop):
    api = Server(tmp_path)
    engine = api.engine
    engine.start(None, 0)
    engine.load_lora_adapter(tmp_path, 1)
    api.failure = "/unload_lora_adapter"
    engine.load_lora_adapter(tmp_path, 2)
    assert engine.served_version() == 2 and engine._pending_unloads == {"yeto_v1"}
    api.calls.clear()
    api.failure = None
    engine.load_lora_adapter(tmp_path, 3)
    assert api.calls[0] == ("POST", "/unload_lora_adapter", {"lora_name": "yeto_v1"})
    assert api.calls[1][1] == "/load_lora_adapter" and not engine._pending_unloads
    api.failure = "/unload_lora_adapter"
    engine.load_lora_adapter(tmp_path, 4)
    getattr(engine, stop)()
    assert not engine._pending_unloads and engine._active_lora is None and engine.served_version() is None


def test_concurrent_adapter_writers_commit_in_order(tmp_path):
    api = Server(tmp_path)
    engine = api.engine
    engine.start(None, 0)
    staging, second, release = threading.Event(), threading.Event(), threading.Event()

    def http(method, url, body, timeout):
        if url.endswith("/load_lora_adapter") and body["lora_name"] == "yeto_v1":
            staging.set()
            assert release.wait(5)
        return api.http(method, url, body, timeout)

    def replace():
        second.set()
        engine.load_lora_adapter(tmp_path, 2)

    engine._http = http
    with ThreadPoolExecutor(2) as pool:
        one = pool.submit(engine.load_lora_adapter, tmp_path, 1)
        assert staging.wait(5)
        two = pool.submit(replace)
        assert second.wait(5)
        release.set()
        one.result()
        two.result()
    assert engine.served_version() == 2
    assert [body["lora_name"] for _, _, body in api.calls if body and "lora_name" in body] == [
        "yeto_v1", "yeto_v2", "yeto_v1"]


def test_distributed_latest_release_mutates_both_ranks_before_start(tmp_path, monkeypatch):
    section = from_spec.deepseek_v41_b200(tmp_path, nnodes=2)
    section["options"] = {"nnodes": 2, "tp": 16}
    spec = _sampler_spec(tmp_path, engine=section, start_on_latest=True)
    releases, _ = entry.build_stores(spec)
    releases.release(7, "h7", lambda path: (path / "adapter_model.safetensors").write_bytes(b"adapter"),
                     weights=LORA, manifest=_release(7).manifest)
    captured = []
    monkeypatch.setattr(entry, "_run", lambda resolved, *a, **kw: captured.append(resolved))
    monkeypatch.setattr(entry, "build_engine", lambda resolved: captured.append(resolved) or Mock())
    for rank in range(2):
        entry.run(spec, environ={"YETO_MEMBER_NODE_RANK": str(rank), "YETO_MEMBER_NODE_IPS": "192.0.2.1 192.0.2.2"})
    head, worker = captured
    assert head["initial_lora_release"] == worker["initial_lora_release"]
    assert head["engine"]["options"] == dict(worker["engine"]["options"], node_rank=0)
    opts = worker["engine"]["options"]
    assert opts["enable_lora"] and opts["max_lora_rank"] == 32 and opts["experts_shared_outer_loras"]
    assert opts["lora_backend"] == "triton" and opts["lora_use_virtual_experts"]


@pytest.mark.parametrize(("member", "nnodes", "valid"), [
    (None, 2, True), (None, None, True), (2, None, True), (0, 2, False), (None, -1, False), (None, "bad", False)])
def test_spec_node_count_fallback_and_validation(member, nnodes, valid):
    ssh = conf(devices=list(range(8)))
    options = {"tp": 8 if nnodes is None else 16, "nnodes": nnodes}
    problems = spec_node_problems(ssh, {"nodes_per_member": member, "engine": {"options": options}})
    if valid:
        assert not problems
    else:
        assert any(">= 1" in error for error in problems)


def test_routed_encoding_is_optional_and_validated(tmp_path):
    section = from_spec.deepseek_v41_b200(tmp_path, nnodes=2)
    assert "routed_experts_encoding" not in section["options"]
    assert "max_running_requests" not in section["options"]
    section["options"].update(dist_init_addr="localhost:23000")
    engine = from_spec.build(section)
    assert "--routed-experts-encoding" not in engine.argv(tmp_path)
    section["options"]["routed_experts_encoding"] = "base64_int32"
    engine = from_spec.build(section)
    assert _value(engine.argv(tmp_path), "--routed-experts-encoding") == "base64_int32"
    info = {"routed_experts_encoding": "zstd"}
    assert summarize_server_info({"server_args": info}) == info
    section["options"]["routed_experts_encoding"] = "unknown"
    with pytest.raises(SamplerEngineError, match="routed_experts_encoding"):
        from_spec.build(section)


def _routed_wire(ids, dtype, *, version=1, extra=b""):
    from yeto.rl.engine.release_delta import _zstd

    if dtype is None:
        raw = ids.astype("<i4").tobytes()
    else:
        header = struct.pack("<4sB3sIHH", b"SGRE", version, dtype, *ids.shape)
        values = ids.transpose(1, 0, 2).astype(dtype).tobytes()
        raw = header + _zstd()[0](values + extra, 1)
    return {"routed_experts": base64.b64encode(raw).decode()}


@pytest.mark.parametrize("dtype", [None, b"|u1", b"<i2", b"<i4"])
@pytest.mark.parametrize("dense", [False, True])
def test_routed_experts_wire_parity(dtype, dense):
    ids = np.arange(1, 25, dtype=np.int32).reshape(4, 3, 2)
    if dtype != b"|u1":
        ids[1, 1, 1] = -1
    wire = np.pad(ids, ((0, 0), (1, 0), (0, 0))) if dense else ids
    for k in (2, None):
        decoded = decode_routed_experts(_routed_wire(wire, dtype), prompt_tokens=3, completion_tokens=2,
                                         moe_layers=3, dense_layers=1, top_k=k)
        assert decoded.dtype == np.uint16 and decoded.flags.c_contiguous
        np.testing.assert_array_equal(decoded, ids.astype(np.uint16))


@pytest.mark.parametrize("dtype", [None, b"<i4"])
def test_routed_experts_rejects_invalid_layout_and_ids(dtype):
    kw = dict(prompt_tokens=3, completion_tokens=2, moe_layers=3, dense_layers=1, top_k=2)
    ids = np.ones((4, 3, 2), dtype=np.int32)
    for bad, match in [(ids[:3], "positions"), (ids[:, :2], "layers"), (ids * 0, "all 0"),
                       (ids * -2, "outside uint16"), (ids * 65535, "outside uint16"),
                       (np.ones((4, 4, 2)), "dense layer")]:
        with pytest.raises(SamplerEngineError, match=match):
            decode_routed_experts(_routed_wire(bad, dtype), **kw)


def test_sgre_rejects_invalid_header_frame_and_byte_count():
    ids = np.ones((4, 3, 2))
    for meta in [_routed_wire(ids, b"<i2", version=2), _routed_wire(ids, b"<f4"),
                 _routed_wire(ids, b"<i4", extra=b"x"), _routed_wire(ids.reshape(4, 2, 3), b"<i4"),
                 {"routed_experts": base64.b64encode(b"SGRE")},
                 {"routed_experts": base64.b64encode(struct.pack("<4sB3sIHH", b"SGRE", 1, b"|u1", 4, 3, 2))}]:
        with pytest.raises(SamplerEngineError, match="SGRE"):
            decode_routed_experts(meta, prompt_tokens=3, completion_tokens=2, moe_layers=3, top_k=2)
