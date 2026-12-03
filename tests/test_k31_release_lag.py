"""The launch's release lag estimate of a Kimi-K3.1 full-parameter trainer
(``sample_roles.k31_release_lag``, dry-run plan ``k31_release_lag``).

Release size = trained experts x MoE layers x expert parameters x 4.25 bits (MXFP4);
lag = ceil(upload / step) + ceil(download / step) + (release_every - 1), the upload
spread over every trainer node when releases go out by node, else node 0 alone. A lag
above --rl-max-policy-age (or the buffer trainer's 16) follows --preflight-memory."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from yeto.launch_preflight import PreflightError
from yeto.rl.engine import sample_roles as sr


def _args(**fields):
    base = dict(rl_model_recipe="kimi_k31", tuning="full", rl_sample_role="trainer", rl_single_island_no_sync=True,
                rl_max_policy_age=12,
                rl_release_every=6, rl_release_delta_full_every=0, rl_checkpoint_store="s3://bucket/runs/r",
                rl_placement="colocated", preflight_memory=None, preflight_memory_margin=None,
                island_env=[], modal_env=[], rl_release_upload_mbps=None, rl_release_download_mbps=None,
                rl_expected_step_s=None)
    return SimpleNamespace(**{**base, **fields})


def _full(trainable, layers=92):
    return {"expert_selection": {"num_trainable": trainable, "moe_layers": layers}}


def _spec(nodes):
    return [SimpleNamespace(num_nodes=nodes, gpus_per_node=8, total_gpus=nodes * 8)]


def test_the_estimated_size_matches_the_measured_128_expert_release():
    record = sr.k31_release_lag(_args(), _full(128), _spec(6))
    assert abs(record["release_gb"] - 207) / 207 <= 0.05
    assert record["upload_nodes"] == 6 and record["by_node"] and record["delta"] is False
    assert record["lag_versions"] == 1 + 1 + 5 and not record["over"]
    assert sr.k31_release_lag(_args(), _full(256), _spec(16))["release_gb"] == pytest.approx(414, rel=0.01)


def test_512_experts_from_one_uploader_over_age_12_is_refused_with_the_assumptions(capsys):
    args = _args(rl_release_delta_full_every=2)  # delta releases: node 0 writes and uploads
    with pytest.raises(PreflightError) as refused:
        sr.k31_release_lag(args, _full(512), _spec(6))
    message = str(refused.value)
    for part in ("826.5 GB", "from 1 node(s) at 270 MB/s", "1430 MB/s", "200 s steps", "--rl-max-policy-age 12",
                 "--rl-release-every", "--rl-release-upload-mbps", "--preflight-memory warn", "delta releases"):
        assert part in message, part
    warned = sr.k31_release_lag(_args(rl_release_delta_full_every=2, preflight_memory="warn"), _full(512), _spec(6))
    assert warned["over"] and warned["lag_versions"] == 16 + 3 + 5 and warned["upload_nodes"] == 1
    assert "[launcher] warning: Kimi-K3.1 release lag" in capsys.readouterr().err
    off = sr.k31_release_lag(_args(rl_release_delta_full_every=2, preflight_memory="off"), _full(512), _spec(6))
    assert off["over"] and capsys.readouterr().err == ""
    with pytest.raises(PreflightError):  # one node is one uploader too
        sr.k31_release_lag(_args(), _full(512), _spec(1))


def test_512_experts_uploaded_by_16_nodes_pass_and_name_the_uploaders():
    record = sr.k31_release_lag(_args(), _full(512), _spec(16))
    assert record["upload_nodes"] == 16 and record["by_node"] and not record["over"]
    assert record["lag_versions"] == 1 + 3 + 5


def test_the_fallback_switch_and_a_store_without_objects_upload_from_node_0():
    miles = sr.k31_release_lag(_args(island_env=["YETO_RL_RELEASE_EXPORT=miles"], preflight_memory="off"),
                               _full(128), _spec(6))
    assert miles["upload_nodes"] == 1 and miles["by_node_reason"] == "YETO_RL_RELEASE_EXPORT=miles"
    volume = sr.k31_release_lag(_args(rl_checkpoint_store="modal-volume://v/r"), _full(128), _spec(6))
    assert volume["upload_nodes"] == 1 and "object API" in volume["by_node_reason"]


def test_the_flags_override_the_measured_defaults_and_the_buffer_limit_caps_the_age():
    record = sr.k31_release_lag(_args(rl_release_upload_mbps=100.0, rl_release_download_mbps=500.0,
                                      rl_expected_step_s=60.0, rl_release_every=1, rl_max_policy_age=40,
                                      preflight_memory="warn"), _full(128), _spec(6))
    assert record["assumptions"]["upload_mbps"] == {"value": 100.0, "source": "launch flag"}
    assert record["assumptions"]["step_s"]["value"] == 60.0
    assert record["age_limit"] == 16  # the buffer trainer's limit, below --rl-max-policy-age 40
    assert record["lag_versions"] == 6 + 7 + 0
    with pytest.raises(ValueError, match="must be > 0"):
        sr.k31_release_lag(_args(rl_expected_step_s=-1.0), _full(128), _spec(6))


def test_other_launches_carry_no_estimate():
    assert sr.k31_release_lag(_args(tuning="lora"), _full(128), _spec(6)) is None
    assert sr.k31_release_lag(_args(rl_model_recipe="generic"), _full(128), _spec(6)) is None
    assert sr.k31_release_lag(_args(rl_sample_role="sampler"), _full(128), _spec(6)) is None
    assert sr.k31_release_lag(_args(), None, _spec(6)) is None
    assert sr.k31_release_lag(_args(rl_single_island_no_sync=False), _full(512), _spec(1)) is None  # synced


def test_the_flags_are_launch_flags_with_help():
    from yeto.rl.engine.run_flags import CLI, flags_for

    flags = {flag.option: flag for flag in flags_for(CLI)}
    for option in ("--rl-release-upload-mbps", "--rl-release-download-mbps", "--rl-expected-step-s"):
        assert option in flags and "release lag" in flags[option].kwargs["help"]


@pytest.mark.parametrize("trainable", [64, 128, 256, 512])
def test_one_release_size_formula_for_the_lag_and_the_scratch_floor(trainable):
    """The launch's scratch floor (k31_checks.release_bytes) and the lag estimate use the one
    formula in sample_roles; the values are the ones before they were merged."""
    from yeto.launch import k31_checks

    expected = trainable * 92 * 33_030_144 * 4.25 / 8
    assert sr.release_bytes(trainable, 92, 33_030_144) == pytest.approx(expected, rel=1e-12)
    assert k31_checks.release_bytes(trainable, 92) == pytest.approx(expected, rel=1e-12)
    record = sr.release_lag(num_trainable=trainable, moe_layers=92, expert_params=33_030_144, upload_nodes=1,
                            upload_mbps=270.0, download_mbps=1430.0, step_s=200.0, release_every=1)
    assert record["release_gb"] == round(expected / 1e9, 1)
