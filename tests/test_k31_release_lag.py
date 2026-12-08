"""The launch's release lag estimate of a Kimi-K3.1 full-parameter trainer
(``sample_roles.k31_release_lag``, dry-run plan ``k31_release_lag``).

Release size = trained experts x MoE layers x expert parameters x 4.25 bits (MXFP4);
lag = ceil(upload / step) + ceil(download / step) + (release_every - 1), the upload
spread over every trainer node when releases go out by node (with a delta chain too:
each node encodes its own files), else node 0 alone. With a delta chain the plan also
estimates a delta release at --rl-release-delta-ratio of the full size (default 0.15
for delta format v1, 0.05 for v2, measured), each uploading node first encoding its
whole share at --rl-release-encode-mbps (default 1770 MB/s for v1, 520 for v2, measured
on CPU). A lag above --rl-max-policy-age (or the buffer trainer's 16), of a full release
or of a delta release, follows --preflight-memory."""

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
                rl_expected_step_s=None, rl_release_no_node_delta=False, rl_release_delta_ratio=None,
                rl_release_encode_mbps=None)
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
    one = {"rl_release_delta_full_every": 2, "rl_release_no_node_delta": True}  # node 0 writes and uploads
    with pytest.raises(PreflightError) as refused:
        sr.k31_release_lag(_args(**one), _full(512), _spec(6))
    message = str(refused.value)
    for part in ("826.5 GB per full release", "from 1 node(s) at 270 MB/s", "1430 MB/s", "200 s steps",
                 "--rl-max-policy-age 12", "--rl-release-every", "--rl-release-upload-mbps",
                 "--preflight-memory warn", "--rl-release-no-node-delta", "a delta release (0.15 of it)",
                 "467 s to encode and 459 s up", "24 versions is above the limit 12", "--rl-release-encode-mbps"):
        assert part in message, part
    warned = sr.k31_release_lag(_args(**one, preflight_memory="warn"), _full(512), _spec(6))
    assert warned["over"] and warned["lag_versions"] == 16 + 3 + 5 and warned["upload_nodes"] == 1
    # one writer: node 0 encodes the whole delta release before it uploads it
    assert warned["delta_release"]["encode_s"] == pytest.approx(826.5e9 / 1770e6, abs=0.2)
    assert warned["delta_release"]["lag_versions"] == 5 + 1 + 5
    assert warned["by_node_reason"] == sr.NO_NODE_DELTA_REASON
    assert "[launcher] warning: Kimi-K3.1 release lag" in capsys.readouterr().err
    off = sr.k31_release_lag(_args(**one, preflight_memory="off"), _full(512), _spec(6))
    assert off["over"] and capsys.readouterr().err == ""
    with pytest.raises(PreflightError) as plain:  # one node is one uploader too
        sr.k31_release_lag(_args(), _full(512), _spec(1))
    assert "826.5 GB per release" in str(plain.value) and "delta" not in str(plain.value)


def test_a_6_node_128_expert_delta_trainer_lists_full_and_delta_releases_from_6_uploaders():
    record = sr.k31_release_lag(_args(rl_release_delta_full_every=2), _full(128), _spec(6))
    assert record["delta"] and record["by_node"] and record["by_node_reason"] is None
    assert record["upload_nodes"] == 6 and record["trainer_nodes"] == 6
    # the full release (every 2nd): 206.6 GB from 6 nodes at 270 MB/s each
    assert record["release_gb"] == 206.6 and record["upload_s"] == pytest.approx(206.6e9 / (6 * 270e6), abs=0.1)
    assert record["lag_versions"] == 1 + 1 + 5 and not record["over"]
    assert "encode_s" not in record and "encode_upload_s" not in record  # a full release is not encoded
    delta = record["delta_release"]
    assert delta["ratio"] == 0.15 and delta["format"] == "v1" and delta["full_every"] == 2
    assert delta["release_gb"] == pytest.approx(206.6 * 0.15, abs=0.1)
    assert delta["upload_s"] == pytest.approx(record["upload_s"] * 0.15, abs=0.2)
    assert delta["download_s"] == pytest.approx(record["download_s"] * 0.15, abs=0.2)
    # each node reads and encodes its whole share (206.6 / 6 GB) at 1770 MB/s before it uploads the delta
    assert delta["encode_s"] == pytest.approx(206.6e9 / (6 * 1770e6), abs=0.1)
    assert delta["encode_upload_s"] == pytest.approx(delta["encode_s"] + delta["upload_s"], abs=0.1)
    assert delta["encode_upload_s"] > 1.5 * delta["upload_s"]
    assert delta["lag_versions"] == 1 + 1 + 5
    assert record["assumptions"]["delta_ratio"] == {
        "value": 0.15, "source": "delta format v1: measured 2026-12 on K3.1 releases, 1-2 steps apart"}
    assert record["assumptions"]["encode_mbps"] == {
        "value": 1770.0, "source": "delta format v1: 2026-12-08 CPU measurement on a K3.1 release's 34.7 GB "
                                   "node share, 8 threads, lr 3e-4"}


def test_the_delta_ratio_follows_the_format_and_the_flag():
    v2 = sr.k31_release_lag(_args(rl_release_delta_full_every=2, island_env=["YETO_RL_DELTA_FORMAT=v2"]),
                            _full(128), _spec(6))
    assert v2["delta_release"]["ratio"] == 0.05 and v2["delta_release"]["format"] == "v2"
    assert v2["assumptions"]["delta_ratio"]["source"].startswith("delta format v2: measured 2026-12")
    assert v2["assumptions"]["encode_mbps"]["value"] == 520.0  # v2 encodes slower (GIL-bound)
    assert v2["assumptions"]["encode_mbps"]["source"].startswith("delta format v2: 2026-12-08 CPU measurement")
    assert v2["delta_release"]["encode_s"] == pytest.approx(206.6e9 / (6 * 520e6), abs=0.1)
    flag = sr.k31_release_lag(_args(rl_release_delta_full_every=2, rl_release_delta_ratio=0.3), _full(128), _spec(6))
    assert flag["delta_release"]["ratio"] == 0.3
    assert flag["assumptions"]["delta_ratio"] == {"value": 0.3, "source": "launch flag"}
    for bad in (0.0, 1.5):
        with pytest.raises(ValueError, match="--rl-release-delta-ratio"):
            sr.k31_release_lag(_args(rl_release_delta_full_every=2, rl_release_delta_ratio=bad), _full(128), _spec(6))
    fast = sr.k31_release_lag(_args(rl_release_delta_full_every=2, rl_release_encode_mbps=6000.0), _full(128),
                              _spec(6))
    assert fast["assumptions"]["encode_mbps"] == {"value": 6000.0, "source": "launch flag"}
    assert fast["delta_release"]["encode_s"] == pytest.approx(206.6e9 / (6 * 6000e6), abs=0.1)
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError, match="--rl-release-encode-mbps"):
            sr.k31_release_lag(_args(rl_release_delta_full_every=2, rl_release_encode_mbps=bad), _full(128), _spec(6))
    plain = sr.k31_release_lag(_args(), _full(128), _spec(6))  # no delta chain: no delta estimate
    assert "delta_release" not in plain and "delta_ratio" not in plain["assumptions"]
    assert "encode_mbps" not in plain["assumptions"]


def test_a_delta_release_slower_than_the_full_one_decides_over():
    """Fast uploads and downloads: encoding the whole share makes a v2 delta release trail
    longer than a full release, and that longer lag is the one judged."""
    fast = dict(rl_release_delta_full_every=2, island_env=["YETO_RL_DELTA_FORMAT=v2"], rl_release_every=1,
                rl_release_upload_mbps=2000.0, rl_release_download_mbps=10000.0, rl_expected_step_s=60.0)
    record = sr.k31_release_lag(_args(**fast, rl_max_policy_age=3), _full(128), _spec(6))
    assert record["lag_versions"] == 1 + 1 and record["delta_release"]["lag_versions"] == 2 + 1
    assert not record["over"]
    with pytest.raises(PreflightError) as refused:
        sr.k31_release_lag(_args(**fast, rl_max_policy_age=2), _full(128), _spec(6))
    message = str(refused.value)
    assert "about 2 versions after a full release" in message and "66 s to encode" in message
    assert "3 versions is above the limit 2" in message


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
    for option in ("--rl-release-upload-mbps", "--rl-release-download-mbps", "--rl-expected-step-s",
                   "--rl-release-delta-ratio", "--rl-release-encode-mbps"):
        assert option in flags and "release lag" in flags[option].kwargs["help"]
        assert flags[option].kwargs["help"].isascii()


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
    assert record["release_gb"] == round(expected / 1e9, 1) and "encode_s" not in record
    delta = sr.release_lag(num_trainable=trainable, moe_layers=92, expert_params=33_030_144, upload_nodes=4,
                           upload_mbps=270.0, download_mbps=1430.0, step_s=200.0, release_every=1,
                           ratio=0.1, encode_mbps=1000.0)
    assert delta["release_gb"] == round(expected * 0.1 / 1e9, 1)
    assert delta["encode_s"] == round(expected / (4 * 1000e6), 1)  # the whole share is read, not the delta
    assert delta["upload_s"] == round(expected * 0.1 / (4 * 270e6), 1)
    assert delta["encode_upload_s"] == pytest.approx(delta["encode_s"] + delta["upload_s"], abs=0.1)
