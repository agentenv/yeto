"""Direct weight streaming opt-in CLI/spec validation, island forwarding, K3.1 one-hop
release lag estimation, and K3.1 host/scratch preflight budgets (PR5: Tasks 5.1 & 5.2).

Default-off guarantee: when ``--rl-release-direct-stream`` is False (default), zero new
flags are forwarded to islands, ``k31_release_lag`` and ``k31_checks`` produce outputs
identical to the baseline, and omitted ``direct_stream`` spec sections stay None.
"""

from __future__ import annotations

import copy
import json
import re
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest

from yeto import cli
from yeto.launch import k31_checks
from yeto.launch_preflight import PreflightError
from yeto.rl.adapters.miles import island_entry
from yeto.rl.engine import engine_agent_entry as agent_entry
from yeto.rl.engine import run_flags
from yeto.rl.engine import sample_roles as sr
from yeto.rl.engine import session_host as sh

ROOT = Path(__file__).resolve().parents[1]
K31_AGENTIC = json.loads((ROOT / "examples/k31/sampler-spec.nc-mi355x-vllm-agentic-262k.json").read_text())

STREAM_SHARED_FLAGS = (
    "--rl-release-direct-stream",
    "--rl-release-store-archive",
    "--rl-release-archive-max-pending",
    "--rl-release-stream-chunk-mib",
    "--rl-release-stream-hash",
    "--rl-release-stream-fanout",
)
STREAM_CLI_ONLY_FLAGS = (
    "--rl-release-stream-wan-mbps",
    "--rl-release-stream-lan-mbps",
)


def _trainer_args(**overrides):
    base = dict(
        rl_model_recipe="kimi_k31",
        tuning="full",
        rl_sample_role="trainer",
        rl_single_island_no_sync=True,
        rl_checkpoint_store="s3://bucket/runs/r1",
        rl_max_policy_age=12,
        rl_release_every=6,
        rl_release_delta_full_every=0,
        rl_release_inline=False,
        rl_release_skip_busy=False,
        rl_release_no_flip_baseline=False,
        rl_release_no_node_delta=False,
        rl_release_direct_stream=False,
        rl_release_store_archive="async",
        rl_release_archive_max_pending=2,
        rl_release_stream_chunk_mib=8,
        rl_release_stream_hash="sha256",
        rl_release_stream_fanout=2,
        rl_release_stream_wan_mbps=None,
        rl_release_stream_lan_mbps=None,
        rl_release_upload_mbps=None,
        rl_release_download_mbps=None,
        rl_release_delta_ratio=None,
        rl_release_encode_mbps=None,
        rl_expected_step_s=None,
        rl_placement="colocated",
        preflight_memory=None,
        preflight_memory_margin=None,
        island_env=[],
        modal_env=[],
        rl_buffer_shards=[f"r1-{i}" for i in range(16)],
        tensor_parallel=8,
        pipeline_parallel=4,
        context_parallel=4,
        expert_parallel=32,
        rl_optimizer_offload_fraction=1.0,
        rl_precision_aware_optimizer=False,
        rl_sync_preset="strict-avg",
    )
    return SimpleNamespace(**{**base, **overrides})


def _full_summary(trainable: int, layers: int = 92) -> dict:
    return {"expert_selection": {"num_trainable": trainable, "moe_layers": layers}}


def _spec(nodes: int, gpus_per_node: int = 8) -> list:
    return [SimpleNamespace(num_nodes=nodes, gpus_per_node=gpus_per_node, total_gpus=nodes * gpus_per_node)]


# ------------------------------------------------------------------ 5.1 CLI / island flag schema


def test_direct_stream_flags_registered_with_expected_defaults_and_ascii_help():
    cli_flags = {f.option: f for f in run_flags.flags_for(run_flags.CLI)}
    island_flags = {f.option: f for f in run_flags.flags_for(run_flags.ISLAND)}

    for opt in (*STREAM_SHARED_FLAGS, *STREAM_CLI_ONLY_FLAGS):
        assert opt in cli_flags
        assert cli_flags[opt].kwargs["help"].isascii()

    for opt in STREAM_SHARED_FLAGS:
        assert opt in island_flags

    for opt in STREAM_CLI_ONLY_FLAGS:
        assert opt not in island_flags

    launch_parser = cli.build_parser()._subparsers._group_actions[0].choices["launch"]
    parsed = launch_parser.parse_args(["--model", "m", "--data", "d"])
    assert parsed.rl_release_direct_stream is False
    assert parsed.rl_release_store_archive == "async"
    assert parsed.rl_release_archive_max_pending == 2
    assert parsed.rl_release_stream_chunk_mib == 8
    assert parsed.rl_release_stream_hash == "sha256"
    assert parsed.rl_release_stream_fanout == 2
    assert parsed.rl_release_stream_wan_mbps is None
    assert parsed.rl_release_stream_lan_mbps is None

    with pytest.raises(SystemExit):
        launch_parser.parse_args(["--model", "m", "--data", "d", "--rl-release-store-archive", "invalid"])
    with pytest.raises(SystemExit):
        launch_parser.parse_args(["--model", "m", "--data", "d", "--rl-release-stream-hash", "md5"])


# ------------------------------------------------------------------ 5.1 check_launch & forwarding


def test_default_off_emits_zero_direct_stream_flags_and_no_warning(capsys):
    args = _trainer_args()
    sr.check_launch(args)
    assert capsys.readouterr().err == ""
    forwarded = sr.island_flags(args)
    for opt in (*STREAM_SHARED_FLAGS, *STREAM_CLI_ONLY_FLAGS):
        assert opt not in forwarded
    # Exact baseline island_flags string (only role, release-every, buffer-shards)
    assert forwarded == (
        " --rl-sample-role trainer --rl-release-every 6"
        " --rl-buffer-shards " + ",".join(f"r1-{i}" for i in range(16))
    )
    cfg = sr.resolve(_trainer_args(rl_resume_store="s3://bucket/runs/r1"), groups_per_round=8)
    assert cfg is not None and cfg.release_direct_stream is False
    assert cfg.release_store_archive == "async" and cfg.release_archive_max_pending == 2
    assert cfg.release_stream_chunk_mib == 8 and cfg.release_stream_hash == "sha256"
    assert cfg.release_stream_fanout == 2


@pytest.mark.parametrize("overrides, match", [
    ({"rl_sample_role": "both", "rl_release_direct_stream": True}, "--rl-sample-role trainer"),
    ({"rl_sample_role": "both", "rl_release_store_archive": "off"}, "--rl-sample-role trainer"),
    ({"rl_sample_role": "sampler", "rl_release_direct_stream": True}, "--rl-sample-role trainer"),
    ({"rl_release_store_archive": "sync"}, "require --rl-release-direct-stream"),
    ({"rl_release_store_archive": "off"}, "require --rl-release-direct-stream"),
    ({"rl_release_archive_max_pending": 4}, "require --rl-release-direct-stream"),
    ({"rl_release_stream_chunk_mib": 16}, "require --rl-release-direct-stream"),
    ({"rl_release_stream_hash": "blake3"}, "require --rl-release-direct-stream"),
    ({"rl_release_stream_fanout": 4}, "require --rl-release-direct-stream"),
    ({"rl_release_stream_wan_mbps": 1500.0}, "require --rl-release-direct-stream"),
    ({"rl_release_stream_lan_mbps": 5000.0}, "require --rl-release-direct-stream"),
    ({"rl_release_direct_stream": True, "rl_release_inline": True}, "no --rl-release-inline"),
    ({"rl_release_direct_stream": True, "tuning": "lora"}, "full-weight releases"),
    ({"rl_release_direct_stream": True, "rl_release_store_archive": "bad"}, "--rl-release-store-archive"),
    ({"rl_release_direct_stream": True, "rl_release_archive_max_pending": 0}, "--rl-release-archive-max-pending"),
    ({"rl_release_direct_stream": True, "rl_release_archive_max_pending": -2}, "--rl-release-archive-max-pending"),
    ({"rl_release_direct_stream": True, "rl_release_archive_max_pending": True}, "--rl-release-archive-max-pending"),
    ({"rl_release_direct_stream": True, "rl_release_stream_chunk_mib": 0}, "--rl-release-stream-chunk-mib"),
    ({"rl_release_direct_stream": True, "rl_release_stream_chunk_mib": 65}, "--rl-release-stream-chunk-mib"),
    ({"rl_release_direct_stream": True, "rl_release_stream_chunk_mib": False}, "--rl-release-stream-chunk-mib"),
    ({"rl_release_direct_stream": True, "rl_release_stream_hash": "md5"}, "--rl-release-stream-hash"),
    ({"rl_release_direct_stream": True, "rl_release_stream_fanout": 0}, "--rl-release-stream-fanout"),
    ({"rl_release_direct_stream": True, "rl_release_stream_fanout": 9}, "--rl-release-stream-fanout"),
    ({"rl_release_direct_stream": True, "rl_release_stream_fanout": True}, "--rl-release-stream-fanout"),
    ({"rl_release_direct_stream": True, "rl_release_stream_wan_mbps": 0.0}, "--rl-release-stream-wan-mbps"),
    ({"rl_release_direct_stream": True, "rl_release_stream_wan_mbps": float("nan")}, "--rl-release-stream-wan-mbps"),
    ({"rl_release_direct_stream": True, "rl_release_stream_lan_mbps": -1.0}, "--rl-release-stream-lan-mbps"),
    ({"rl_release_direct_stream": True, "rl_release_stream_lan_mbps": float("inf")}, "--rl-release-stream-lan-mbps"),
])
def test_invalid_direct_stream_flag_combinations_are_refused(overrides, match):
    with pytest.raises(ValueError, match=match):
        sr.check_launch(_trainer_args(**overrides))


def test_archive_off_prints_startup_risk_warning_without_blocking(capsys):
    args = _trainer_args(rl_release_direct_stream=True, rl_release_store_archive="off")
    sr.check_launch(args)
    err = capsys.readouterr().err
    assert "[launcher] warning:" in err
    assert "--rl-release-store-archive off" in err
    assert "late-joining" in err and "object store" in err

    # async and sync emit no warning
    for mode in ("async", "sync"):
        sr.check_launch(_trainer_args(rl_release_direct_stream=True, rl_release_store_archive=mode))
        assert capsys.readouterr().err == ""


def test_valid_direct_stream_flags_forward_to_island_and_parse_cleanly():
    # Defaults: only --rl-release-direct-stream is emitted
    minimal = sr.island_flags(_trainer_args(rl_release_direct_stream=True))
    assert "--rl-release-direct-stream" in minimal
    for opt in ("--rl-release-store-archive", "--rl-release-archive-max-pending",
                "--rl-release-stream-chunk-mib", "--rl-release-stream-hash",
                "--rl-release-stream-fanout", *STREAM_CLI_ONLY_FLAGS):
        assert opt not in minimal

    # Non-defaults: all 6 shared flags forwarded; CLI-only wan/lan mbps never forwarded
    custom = _trainer_args(
        rl_release_direct_stream=True,
        rl_release_store_archive="sync",
        rl_release_archive_max_pending=4,
        rl_release_stream_chunk_mib=16,
        rl_release_stream_hash="blake3",
        rl_release_stream_fanout=4,
        rl_release_stream_wan_mbps=3200.0,
        rl_release_stream_lan_mbps=5000.0,
    )
    forwarded = sr.island_flags(custom)
    assert "--rl-release-direct-stream" in forwarded
    assert "--rl-release-store-archive sync" in forwarded
    assert "--rl-release-archive-max-pending 4" in forwarded
    assert "--rl-release-stream-chunk-mib 16" in forwarded
    assert "--rl-release-stream-hash blake3" in forwarded
    assert "--rl-release-stream-fanout 4" in forwarded
    assert "--rl-release-stream-wan-mbps" not in forwarded
    assert "--rl-release-stream-lan-mbps" not in forwarded

    # Verify the Miles island parser accepts every forwarded flag strictly (parse_args)
    island_parser = island_entry.build_parser()
    required_island_argv = [
        "--reward-function", "yeto.rl.numeric_answer_reward:score",
        "--over-sampling-batch-size", "8",
        "--rollout-max-response-len", "1024",
        "--model", "m", "--model-revision", "a" * 40, "--data", "d",
        "--learner-id", "0", "--reward-sha256", "b" * 64, "--source-sha256", "c" * 64,
        "--global-rounds", "1", "--groups-per-round", "8", "--samples-per-group", "8",
        "--optimizer-steps", "1", "--completed-groups-path", "/tmp/cg.pt",
        "--event-tape", "/tmp/tape.jsonl", "--actor-num-nodes", "1",
        "--actor-num-gpus-per-node", "8", "--inner-lr", "1e-6", "--seq-len", "4096",
        "--seed", "42", "--miles-root", "/opt/miles",
    ]
    parsed = island_parser.parse_args([*required_island_argv, *shlex.split(forwarded)])
    assert parsed.rl_release_direct_stream is True
    assert parsed.rl_release_store_archive == "sync"
    assert parsed.rl_release_archive_max_pending == 4
    assert parsed.rl_release_stream_chunk_mib == 16
    assert parsed.rl_release_stream_hash == "blake3"
    assert parsed.rl_release_stream_fanout == 4

    # Verify SampleBufferConfig resolution on island side
    parsed.rl_resume_store = "s3://bucket/runs/r1"
    cfg = sr.resolve(parsed, groups_per_round=8)
    assert cfg is not None
    assert cfg.release_direct_stream is True
    assert cfg.release_store_archive == "sync"
    assert cfg.release_archive_max_pending == 4
    assert cfg.release_stream_chunk_mib == 16
    assert cfg.release_stream_hash == "blake3"
    assert cfg.release_stream_fanout == 4


def test_island_args_strips_direct_stream_flags_from_sampler_islands():
    pair_args = _trainer_args(
        rl_sample_role="both",
        rl_island_sample_role=["0:sampler", "1:trainer"],
        total_steps=10,
        rl_release_direct_stream=True,
        rl_release_store_archive="sync",
        rl_release_archive_max_pending=3,
        rl_release_stream_chunk_mib=16,
        rl_release_stream_hash="blake3",
        rl_release_stream_fanout=4,
    )
    sampler = sr.island_args(pair_args, 0, 2)
    trainer = sr.island_args(pair_args, 1, 2)
    assert sampler.rl_release_direct_stream is False
    assert sampler.rl_release_store_archive == "async"
    assert "--rl-release-direct-stream" not in sr.island_flags(sampler)
    assert trainer.rl_release_direct_stream is True
    assert "--rl-release-direct-stream" in sr.island_flags(trainer)


# ------------------------------------------------------------------ 5.1 engine_agent / session_host specs


def _base_agent_spec(**extra):
    section = {
        "engine_id": "e0",
        "port": 18200,
        "secret": {"path": "/etc/yeto/agent.secret"},
        **extra,
    }
    return {"engine_agent": section}


def test_engine_agent_direct_stream_spec_defaults_and_valid_config():
    # Omitted: default None
    settings_off = agent_entry.agent_settings(_base_agent_spec())
    assert settings_off.direct_stream is None

    # Minimal empty dict: enabled defaults to False, tuning gets safe defaults
    settings_default = agent_entry.agent_settings(_base_agent_spec(direct_stream={}))
    ds_default = settings_default.direct_stream
    assert ds_default == agent_entry.DirectStreamSettings(
        enabled=False,
        pool_zone=None,
        fanout_endpoint=None,
        chunk_timeout_s=30.0,
        max_seed_reelections=2,
        max_buffer_mib=256,
    )

    # Full valid config
    settings_on = agent_entry.agent_settings(_base_agent_spec(direct_stream={
        "enabled": True,
        "pool_zone": "us-east-mi355x-a",
        "fanout_endpoint": "mtls://192.0.2.10:9443",
        "chunk_timeout_s": 45.0,
        "max_seed_reelections": 3,
        "max_buffer_mib": 384,
    }))
    assert settings_on.direct_stream == agent_entry.DirectStreamSettings(
        enabled=True,
        pool_zone="us-east-mi355x-a",
        fanout_endpoint="mtls://192.0.2.10:9443",
        chunk_timeout_s=45.0,
        max_seed_reelections=3,
        max_buffer_mib=384,
    )


@pytest.mark.parametrize("bad_ds, match", [
    ("yes", "must be an object"),
    ({"unknown_key": 1}, "unknown keys"),
    ({"enabled": "true"}, "enabled must be a boolean"),
    ({"enabled": 1}, "enabled must be a boolean"),
    ({"pool_zone": ""}, "pool_zone must be a zone label"),
    ({"pool_zone": "../escape"}, "pool_zone must be a zone label"),
    ({"pool_zone": "zone with space"}, "pool_zone must be a zone label"),
    ({"fanout_endpoint": "http://192.0.2.10:8431"}, "mtls://"),
    ({"fanout_endpoint": "https://192.0.2.10:9443"}, "mtls://"),
    ({"fanout_endpoint": "0.0.0.0:8431"}, "mtls://"),
    ({"fanout_endpoint": "mtls://192.0.2.10"}, "mtls://"),
    ({"fanout_endpoint": "mtls://user@192.0.2.10:9443"}, "mtls://"),
    ({"fanout_endpoint": "mtls://192.0.2.10:9443/path"}, "mtls://"),
    ({"chunk_timeout_s": 0}, "chunk_timeout_s"),
    ({"chunk_timeout_s": -5.0}, "chunk_timeout_s"),
    ({"chunk_timeout_s": True}, "chunk_timeout_s"),
    ({"chunk_timeout_s": float("nan")}, "chunk_timeout_s"),
    ({"max_seed_reelections": -1}, "max_seed_reelections"),
    ({"max_seed_reelections": True}, "max_seed_reelections"),
    ({"max_buffer_mib": 0}, "max_buffer_mib"),
    ({"max_buffer_mib": 2048}, "max_buffer_mib"),
    ({"max_buffer_mib": False}, "max_buffer_mib"),
])
def test_engine_agent_direct_stream_spec_rejects_malformed_values(bad_ds, match):
    with pytest.raises(agent_entry.AgentSpecError, match=match):
        agent_entry.agent_settings(_base_agent_spec(direct_stream=bad_ds))


def _session_host_spec(**engines_extra):
    spec = copy.deepcopy(K31_AGENTIC)
    spec["agentic"]["setup"].pop("tunnel")
    engines = {
        "static": [
            {"id": "e0", "vllm": "http://127.0.0.1:31000", "agent": "http://127.0.0.1:32000"},
            {"id": "e1", "vllm": "http://127.0.0.1:31001", "agent": "http://127.0.0.1:32001"},
        ],
        "agent_secret": {"path": "/etc/yeto/agent.secret"},
        **engines_extra,
    }
    spec["session_host"] = {
        "host": "setup",
        "docker_host": "unix:///var/run/docker.sock",
        "proxy_listen": "192.0.2.1:18080",
        "tokenizer": "/srv/tokenizers/kimi-k3.1-pro",
        "engines": engines,
    }
    return spec


def test_session_host_validates_direct_stream_and_static_fanout_fields():
    # Default off: direct_stream is None, static entries have pool_zone/fanout_endpoint None
    parsed_off = sh.check_session_host_static(_session_host_spec())
    assert parsed_off is not None and parsed_off.direct_stream is None
    assert all(e.pool_zone is None and e.fanout_endpoint is None for e in parsed_off.static)

    # Valid direct_stream + per-engine zone/fanout_endpoint
    spec = _session_host_spec(
        direct_stream={
            "enabled": True,
            "pool_zone": "zone-a",
            "chunk_timeout_s": 20.0,
            "max_seed_reelections": 2,
            "max_buffer_mib": 256,
        },
        static=[
            {"id": "e0", "vllm": "http://127.0.0.1:31000", "agent": "http://127.0.0.1:32000",
             "pool_zone": "zone-a", "fanout_endpoint": "mtls://192.0.2.20:9443"},
            {"id": "e1", "vllm": "http://127.0.0.1:31001", "agent": "http://127.0.0.1:32001",
             "pool_zone": "zone-a", "fanout_endpoint": "mtls://192.0.2.21:9443"},
        ],
    )
    parsed = sh.check_session_host_static(spec)
    assert parsed is not None and parsed.direct_stream.enabled is True
    assert parsed.static[0].pool_zone == "zone-a"
    assert parsed.static[0].fanout_endpoint == "mtls://192.0.2.20:9443"

    # Plaintext static fanout_endpoint refused
    bad_static = _session_host_spec(static=[
        {"id": "e0", "vllm": "http://127.0.0.1:31000", "agent": "http://127.0.0.1:32000",
         "fanout_endpoint": "http://192.0.2.20:8431"},
    ])
    with pytest.raises(sh.SessionHostError, match="mtls://"):
        sh.parse_session_host(bad_static)

    # Duplicate static fanout_endpoint refused
    dup_static = _session_host_spec(static=[
        {"id": "e0", "vllm": "http://127.0.0.1:31000", "agent": "http://127.0.0.1:32000",
         "fanout_endpoint": "mtls://192.0.2.20:9443"},
        {"id": "e1", "vllm": "http://127.0.0.1:31001", "agent": "http://127.0.0.1:32001",
         "fanout_endpoint": "mtls://192.0.2.20:9443"},
    ])
    with pytest.raises(sh.SessionHostError, match="share a fanout_endpoint"):
        sh.parse_session_host(dup_static)

    # Invalid session_host.engines.direct_stream refused
    with pytest.raises(sh.SessionHostError, match="max_buffer_mib"):
        sh.parse_session_host(_session_host_spec(direct_stream={"enabled": True, "max_buffer_mib": 4096}))

    # Invalid engine_agent.direct_stream on a combined spec refused by check_session_host_static
    combined = _session_host_spec()
    combined["engine_agent"] = {"direct_stream": {"fanout_endpoint": "http://192.0.2.20:8431"}}
    with pytest.raises(sh.SessionHostError, match="engine_agent.direct_stream.fanout_endpoint"):
        sh.check_session_host_static(combined)


# ------------------------------------------------------------------ 5.2 K3.1 release lag & scratch/host


def test_fanout_tree_depth_matches_balanced_tree_and_chain():
    assert sr.fanout_tree_depth(1, 2) == 0
    assert sr.fanout_tree_depth(2, 2) == 1
    assert sr.fanout_tree_depth(3, 2) == 1
    assert sr.fanout_tree_depth(7, 2) == 2
    assert sr.fanout_tree_depth(8, 2) == 3
    assert sr.fanout_tree_depth(15, 2) == 3
    assert sr.fanout_tree_depth(16, 2) == 4
    assert sr.fanout_tree_depth(8, 1) == 7  # chain


def test_16x8_b300_256e_direct_stream_lag_drops_significantly_vs_two_hop_baseline():
    # Two-hop baseline (direct stream off) on 16x8 B300 256e (examples/own-cluster shape)
    base_e6 = sr.k31_release_lag(_trainer_args(rl_release_every=6), _full_summary(256), _spec(16))
    stream_e6 = sr.k31_release_lag(
        _trainer_args(rl_release_every=6, rl_release_direct_stream=True),
        _full_summary(256),
        _spec(16),
    )
    assert "direct_stream" not in base_e6
    assert base_e6["upload_s"] == pytest.approx(95.7, abs=0.2)
    assert base_e6["download_s"] == pytest.approx(289.0, abs=0.2)
    assert base_e6["lag_versions"] == 1 + 2 + 5  # 8 versions

    assert stream_e6["direct_stream"] is True
    assert stream_e6["fanout_depth"] == 4  # 16 sampler shards, fanout=2
    assert stream_e6["pool_nodes"] == 16
    assert stream_e6["stream_s"] == pytest.approx(95.7, abs=0.2)  # eliminates 289 s download hop
    assert stream_e6["lag_versions"] == 1 + 5  # 6 versions (down from 8)
    assert stream_e6["lag_versions"] < base_e6["lag_versions"]

    # Every-step release cadence highlights the full 2-hop -> 1-hop reduction (3 -> 1 versions)
    base_e1 = sr.k31_release_lag(_trainer_args(rl_release_every=1), _full_summary(256), _spec(16))
    stream_e1 = sr.k31_release_lag(
        _trainer_args(rl_release_every=1, rl_release_direct_stream=True),
        _full_summary(256),
        _spec(16),
    )
    assert base_e1["lag_versions"] == 3
    assert stream_e1["lag_versions"] == 1


def test_direct_stream_lag_respects_explicit_wan_lan_flags_delta_overlap_and_preflight_modes(capsys):
    # Explicit WAN / LAN overrides recorded as launch flag
    custom = sr.k31_release_lag(
        _trainer_args(
            rl_release_every=1,
            rl_release_direct_stream=True,
            rl_release_stream_wan_mbps=2000.0,
            rl_release_stream_lan_mbps=5000.0,
            rl_release_stream_chunk_mib=16,
            rl_release_stream_fanout=4,
        ),
        _full_summary(256),
        _spec(16),
    )
    assert custom["assumptions"]["wan_mbps"] == {"value": 2000.0, "source": "launch flag"}
    assert custom["assumptions"]["lan_mbps"] == {"value": 5000.0, "source": "launch flag"}
    assert custom["fanout_depth"] == 2  # 1 + 4 + 16 >= 16
    expected_wan_s = sr.release_bytes(256, 92, 33_030_144) / 2000e6
    expected_fanout_s = 2 * (16 * (1 << 20) / 5000e6)
    assert custom["stream_s"] == pytest.approx(expected_wan_s + expected_fanout_s, abs=0.1)
    assert custom["lag_versions"] == 2  # ceil(206.6 / 200) = 2

    # Delta + direct stream overlaps encode_s with wan_s via max(encode_s, wan_s)
    delta_rec = sr.k31_release_lag(
        _trainer_args(
            rl_release_every=1,
            rl_release_direct_stream=True,
            rl_release_delta_full_every=4,
            rl_release_stream_wan_mbps=2000.0,
            rl_expected_step_s=100.0,
        ),
        _full_summary(256),
        _spec(16),
    )
    dr = delta_rec["delta_release"]
    assert dr["direct_stream"] is True
    assert dr["stream_s"] == pytest.approx(max(dr["encode_s"], dr["wan_s"]) + dr["fanout_s"], abs=0.15)
    assert dr["stream_s"] < dr["encode_s"] + dr["wan_s"]

    # Over-limit lag raises PreflightError under error mode, warns under warn, silent under off
    slow = _trainer_args(
        rl_release_every=1,
        rl_max_policy_age=2,
        rl_release_direct_stream=True,
        rl_release_stream_wan_mbps=200.0,
        rl_expected_step_s=100.0,
    )
    with pytest.raises(PreflightError, match="direct-stream release lag"):
        sr.k31_release_lag(slow, _full_summary(256), _spec(16))

    warned = sr.k31_release_lag(
        _trainer_args(
            rl_release_every=1,
            rl_max_policy_age=2,
            rl_release_direct_stream=True,
            rl_release_stream_wan_mbps=200.0,
            rl_expected_step_s=100.0,
            preflight_memory="warn",
        ),
        _full_summary(256),
        _spec(16),
    )
    assert warned["over"] is True
    assert "[launcher] warning: Kimi-K3.1 direct-stream release lag" in capsys.readouterr().err

    off = sr.k31_release_lag(
        _trainer_args(
            rl_release_every=1,
            rl_max_policy_age=2,
            rl_release_direct_stream=True,
            rl_release_stream_wan_mbps=200.0,
            rl_expected_step_s=100.0,
            preflight_memory="off",
        ),
        _full_summary(256),
        _spec(16),
    )
    assert off["over"] is True and capsys.readouterr().err == ""


def test_k31_checks_host_and_scratch_zero_diff_when_off_and_budgeted_when_on():
    args_off = _trainer_args(rl_release_direct_stream=False)
    args_missing_attrs = SimpleNamespace(
        rl_model_recipe="kimi_k31",
        tuning="full",
        rl_checkpoint_store="s3://bucket/runs/r1",
        tensor_parallel=8,
        pipeline_parallel=4,
        context_parallel=4,
        expert_parallel=32,
        rl_optimizer_offload_fraction=1.0,
        rl_precision_aware_optimizer=False,
        rl_sync_preset="strict-avg",
        rl_single_island_no_sync=True,
        rl_sample_role="trainer",
        island_env=[],
        modal_env=[],
    )
    host_off = k31_checks.host_estimate(args_off, num_trainable=256, moe_layers=92, num_nodes=16, cards_per_node=8)
    host_legacy = k31_checks.host_estimate(
        args_missing_attrs, num_trainable=256, moe_layers=92, num_nodes=16, cards_per_node=8
    )
    assert host_off == host_legacy
    assert "direct_stream_buffer_gib" not in host_off

    scratch_off = k31_checks.scratch_need(
        host_off, num_trainable=256, moe_layers=92,
        baseline=k31_checks.node_baseline(args_off, 16),
        archive_pending_copies=k31_checks.archive_pending_copies(args_off),
    )
    scratch_legacy = k31_checks.scratch_need(
        host_legacy, num_trainable=256, moe_layers=92,
        baseline=k31_checks.node_baseline(args_missing_attrs, 16),
    )
    assert scratch_off == scratch_legacy
    assert "archive_queue_gib" not in scratch_off

    # Direct stream ON + archive=async: bounded send buffer (0.25 GiB) + async archive scratch budget
    args_on = _trainer_args(
        rl_release_direct_stream=True,
        rl_release_store_archive="async",
        rl_release_archive_max_pending=2,
    )
    host_on = k31_checks.host_estimate(args_on, num_trainable=256, moe_layers=92, num_nodes=16, cards_per_node=8)
    assert host_on["direct_stream_buffer_gib"] == 0.25
    assert host_on["need_gib_per_node"] == pytest.approx(host_off["need_gib_per_node"] + 0.25, abs=0.15)
    assert "direct-stream send buffer" in host_on["basis"]

    # Large chunk_mib still respects 1 GiB cap
    args_big_chunk = _trainer_args(rl_release_direct_stream=True, rl_release_stream_chunk_mib=64)
    assert k31_checks.direct_stream_trainer_buffer_mib(args_big_chunk) == 1024

    # Scratch budget for 16x8 B300 256e reflects 2 pending node shares (~48.1 GiB * 1.1)
    scratch_on = k31_checks.scratch_need(
        host_on, num_trainable=256, moe_layers=92,
        baseline=k31_checks.node_baseline(args_on, 16),
        archive_pending_copies=k31_checks.archive_pending_copies(args_on),
    )
    share_gib = scratch_on["release_gib"] / 16
    assert scratch_on["archive_max_pending"] == 2
    assert scratch_on["archive_queue_gib"] == pytest.approx(2 * share_gib, abs=0.2)
    derived_off = float(re.search(r"= (\d+)\) GiB", scratch_off["basis"]).group(1))
    derived_on = float(re.search(r"= (\d+)\) GiB", scratch_on["basis"]).group(1))
    assert derived_on - derived_off == pytest.approx(2 * share_gib * k31_checks.SCRATCH_SLACK, abs=1.5)

    # Above the 2000 GiB floor (e.g. 512e on 16 nodes), scratch_need_gib itself increases directly
    host_512 = k31_checks.host_estimate(args_on, num_trainable=512, moe_layers=92, num_nodes=16, cards_per_node=8)
    scratch_512_off = k31_checks.scratch_need(host_512, num_trainable=512, moe_layers=92, archive_pending_copies=0)
    scratch_512_on = k31_checks.scratch_need(host_512, num_trainable=512, moe_layers=92, archive_pending_copies=2)
    assert scratch_512_off["need_gib"] > k31_checks.SCRATCH_FLOOR_GIB
    expected_delta = 2 * (scratch_512_off["release_gib"] / 16) * k31_checks.SCRATCH_SLACK
    assert scratch_512_on["need_gib"] - scratch_512_off["need_gib"] == pytest.approx(expected_delta, abs=0.2)

    # archive=sync and archive=off add zero async archive pending copies
    for mode in ("sync", "off"):
        assert k31_checks.archive_pending_copies(
            _trainer_args(rl_release_direct_stream=True, rl_release_store_archive=mode)
        ) == 0


def test_own_cluster_16x8_b300_dry_run_with_direct_stream_on_vs_off(tmp_path, monkeypatch, capsys):
    """End-to-end launcher dry-run on examples/own-cluster/run.own-b300-16x8-k31-262k.json:
    enabling --rl-release-direct-stream drops lag_versions, budgets host send buffer and
    async archive scratch queue, and forwards --rl-release-direct-stream to the trainer."""
    from test_k31_own_cluster_16node_dry_run import _own_fill
    from test_k31_baremetal_run_up_dry_run import _run_up

    def _run_with_extra(subdir: str, extra_argv: list[str]) -> dict:
        work = tmp_path / subdir
        work.mkdir(parents=True, exist_ok=True)
        base_fill = _own_fill(256)

        def fill(tmp: Path) -> Path:
            run_path = base_fill(tmp)
            if extra_argv:
                doc = json.loads(run_path.read_text())
                doc["trainer"]["argv"].extend(extra_argv)
                run_path.write_text(json.dumps(doc))
            return run_path

        _run_up(work, monkeypatch, capsys, rc_expected=0, fill=fill)
        plans = list((work / "rl-up").rglob("trainer-plan.json"))
        assert plans, f"no trainer-plan.json written for {subdir}"
        return json.loads(plans[0].read_text())

    plan_off = _run_with_extra("off", [])
    plan_on = _run_with_extra("on", ["--rl-release-direct-stream", "--rl-release-archive-max-pending", "3"])

    lag_off = plan_off["k31_release_lag"]
    lag_on = plan_on["k31_release_lag"]
    assert "direct_stream" not in lag_off
    assert lag_on["direct_stream"] is True
    assert lag_on["fanout_depth"] == 4
    assert lag_on["lag_versions"] < lag_off["lag_versions"]

    mem_off = plan_off["kimi_k31_full"]["memory"]
    mem_on = plan_on["kimi_k31_full"]["memory"]
    assert "direct_stream_buffer_gib" not in mem_off["host"]
    assert "archive_queue_gib" not in mem_off["scratch"]
    assert mem_on["host"]["direct_stream_buffer_gib"] == 0.25
    assert mem_on["scratch"]["archive_max_pending"] == 3
    assert mem_on["scratch"]["archive_queue_gib"] > 0

    cmd_off = plan_off["island_requests"][0]["learner_command"]
    cmd_on = plan_on["island_requests"][0]["learner_command"]
    assert "--rl-release-direct-stream" not in cmd_off
    assert "--rl-release-direct-stream" in cmd_on
    assert "--rl-release-archive-max-pending 3" in cmd_on

