"""``yeto breaker``: health breakers over event tapes, with log-prob mismatch limits per
sampler hardware (yeto.rl.breaker). CPU only, over synthetic tapes."""
from __future__ import annotations

import json

import pytest

from yeto import cli
from yeto.rl import breaker
from yeto.rl.engine.xhw_guard import XhwGuard

AMD_SOURCE = "rocm/MI355X/vllm@0.11/mxfp4/tp8"
NV_SOURCE = "cuda/B300/sglang@0.5/bf16/tp8"


def _trained(rid, abs_diff, **metrics):
    return {"event": "rl_round_trained", "rollout_id": rid, "trained_groups": 32,
            "train_metrics": {"train/train_rollout_logprob_abs_diff": abs_diff, "sc_is_clipped": 0.001,
                              "sc_importance_weight": 1.0, **metrics}}


def _round(source, **extra):
    return {"event": "rl_sampler_engine_round", "rollout_id": 1, "groups": 4, "source": source, **extra}


def _write(path, records, prefix=""):
    path.write_text("".join(f"{prefix}{json.dumps(r)}\n" for r in records))
    return path


def _checks(out):
    return {c["name"]: c for c in out["checks"]}


def test_amd_defaults_are_the_in_run_guards_and_the_measured_mi355x_band_does_not_trip():
    guard = XhwGuard()
    assert breaker.LOGPROB_LIMITS["amd"] == (guard.warn.abs_diff, guard.act.abs_diff) == (0.10, 0.15)
    # MI355X vLLM -> B300 Megatron measured 0.076-0.099: the old fixed 0.052 tripped here
    out = breaker.evaluate([_trained(i, 0.09) for i in range(3)], [_round(AMD_SOURCE)])
    c = _checks(out)["logprob_diff"]
    assert out["hardware"] == "amd" and c["limit"] == 0.15 and c["warn"] == 0.10
    assert c["level"] == "ok" and not out["tripped"]


def test_amd_warns_above_010_and_trips_above_015():
    sampler = [_round(AMD_SOURCE)]
    assert _checks(breaker.evaluate([_trained(i, 0.12) for i in range(3)], sampler))["logprob_diff"]["level"] == "warn"
    out = breaker.evaluate([_trained(i, 0.16) for i in range(3)], sampler)
    assert out["tripped"] == ["logprob_diff"]


def test_nvidia_samplers_keep_the_b300_baseline():
    sampler = [_round(NV_SOURCE)]
    out = breaker.evaluate([_trained(i, 0.06) for i in range(3)], sampler)
    assert out["hardware"] == "nvidia" and out["tripped"] == ["logprob_diff"]
    assert _checks(breaker.evaluate([_trained(i, 0.03) for i in range(3)], sampler))["logprob_diff"]["level"] == "ok"


def test_a_mixed_fleet_is_judged_by_the_amd_limits():
    out = breaker.evaluate([_trained(i, 0.09) for i in range(3)], [_round(NV_SOURCE), _round(AMD_SOURCE)])
    assert out["hardware"] == "amd" and out["hardware_seen"] == ["amd", "nvidia"] and not out["tripped"]


def test_unknown_hardware_fails_closed_to_the_strictest_limits_and_says_so():
    # no tape names the sampler hardware: a 0.09 mismatch is 3x the B300 baseline and
    # must not pass silently under the looser amd limits
    for sampler in ([], [_round("unknown/unknown/x@1/bf16/tp8")], [_round("npu/910B/vllm@0.9/bf16/tp8")]):
        out = breaker.evaluate([_trained(i, 0.09) for i in range(3)], sampler)
        c = _checks(out)["logprob_diff"]
        assert out["hardware"] == "nvidia" and out["hardware_seen"] == []
        assert "unknown" in c["note"] and "--sampler-hardware" in c["note"] and "act 0.052" in c["note"]
        assert c["level"] == "trip" and out["tripped"] == ["logprob_diff"]
    assert _checks(breaker.evaluate([_trained(i, 0.03) for i in range(3)], []))["logprob_diff"]["level"] == "ok"
    # the operator's explicit class still decides
    assert not breaker.evaluate([_trained(i, 0.09) for i in range(3)], [], hardware="amd")["tripped"]


def test_unknown_hardware_cli_exits_1_with_the_note(tmp_path, capsys):
    log = _write(tmp_path / "launcher.log", [_trained(i, 0.09) for i in range(3)], prefix="YETO_RL_EVENT ")
    assert cli.main(["breaker", "--trainer-log", str(log)]) == 1
    assert "sampler hardware unknown" in capsys.readouterr().out
    assert cli.main(["breaker", "--trainer-log", str(log), "--sampler-hardware", "amd"]) == 0


def test_mi355x_with_b300_samplers_keeps_the_amd_limits():
    out = breaker.evaluate([_trained(i, 0.09) for i in range(3)],
                           [_round(NV_SOURCE), _round(AMD_SOURCE), _round("unknown/unknown/x@1/bf16/tp8")])
    c = _checks(out)["logprob_diff"]
    assert out["hardware"] == "amd" and c["limit"] == 0.15 and c["note"] == "amd sampler limits"
    assert not out["tripped"]


def test_hardware_from_the_xhw_rows_when_no_sampler_tape():
    xhw = {"event": "rl_xhw_mismatch", "rollout_id": 2,
           "sources": {"s0|sglang|0.5|B300": {"sampler_id": "s0", "card_model": "B300", "level": "ok"}}}
    out = breaker.evaluate([*[_trained(i, 0.06) for i in range(3)], xhw], [])
    assert out["hardware"] == "nvidia" and "logprob_diff" in out["tripped"]


def test_explicit_hardware_noise_floor_and_overrides():
    trained = [_trained(i, 0.06) for i in range(3)]
    assert not breaker.evaluate(trained, [_round(NV_SOURCE)], hardware="amd")["tripped"]
    out = breaker.evaluate(trained, [_round(NV_SOURCE)], noise_floor=0.05)  # act max(0.052, 0.075)
    assert _checks(out)["logprob_diff"]["limit"] == pytest.approx(0.075) and not out["tripped"]
    out = breaker.evaluate(trained, [_round(AMD_SOURCE)], logprob_warn=0.02, logprob_act=0.05)
    assert out["tripped"] == ["logprob_diff"]
    with pytest.raises(ValueError, match="warn"):
        breaker.evaluate(trained, [], logprob_warn=0.2, logprob_act=0.1)
    with pytest.raises(ValueError, match="hardware"):
        breaker.evaluate(trained, [], hardware="tpu")


def test_the_window_is_the_trailing_steps():
    trained = [_trained(0, 0.5), *[_trained(i, 0.05) for i in range(1, 4)]]
    assert not breaker.evaluate(trained, [_round(AMD_SOURCE)], window=3)["tripped"]
    assert breaker.evaluate(trained, [_round(AMD_SOURCE)], window=4)["tripped"] == ["logprob_diff"]


def test_other_breakers():
    trained = [_trained(i, 0.01, sc_is_clipped=0.2, sc_importance_weight=0.5) for i in range(3)]
    stale = [{"event": "rl_buffer_stale_skipped", "stale_groups": 64}]
    sampler = [_round(AMD_SOURCE, agentic={"trials": 10, "lost": {"timeout": 3}, "infra_retries": {"x": 1}}),
               {"event": "rl_sampler_error", "error": "routed_experts has 3 rows"}]
    out = breaker.evaluate([*trained, *stale], sampler, flips={"r1": {"changed": 5, "total": 100}})
    assert set(out["tripped"]) == {"is_clipped", "is_weight", "stale", "aborted", "zero_call", "flips", "r3_rows"}


def test_nan_skips_trip_by_streak_and_clear_after_a_trained_round():
    skips = [{"event": "rl_nan_skip", "rollout_id": 5, "nan_consecutive": 3}]
    assert "nan_skip_consecutive" in breaker.evaluate([_trained(4, 0.01), *skips], [])["tripped"]
    assert not breaker.evaluate([*skips, _trained(6, 0.01)], [])["tripped"]


def test_xhw_rows_of_the_in_run_guard_are_reported_and_act_trips():
    xhw = {"event": "rl_xhw_mismatch", "rollout_id": 2, "sources": {
        "a|vllm|0.11|MI355X": {"sampler_id": "a", "card_model": "MI355X", "abs_diff": 0.2, "level": "act",
                               "action": "quarantine"},
        "b|vllm|0.11|MI355X": {"sampler_id": "b", "card_model": "MI355X", "abs_diff": 0.08, "level": "ok"}}}
    out = breaker.evaluate([_trained(1, 0.09), xhw], [])
    assert out["tripped"] == ["xhw:a"] and [r["trip"] for r in out["xhw"]] == [True, False]


def test_hardware_class():
    assert breaker.source_hardware(AMD_SOURCE) == "amd"
    assert breaker.source_hardware(NV_SOURCE) == "nvidia"
    assert breaker.hardware_class(None, "MI300X") == "amd"
    assert breaker.hardware_class(None, "H100") == "nvidia"
    assert breaker.hardware_class("none", "none") is None


def test_cli_reads_launcher_logs_and_tape_dirs_and_exits_by_trip(tmp_path, capsys):
    log = _write(tmp_path / "launcher.log", [_trained(i, 0.09) for i in range(3)],
                 prefix="[island] YETO_RL_EVENT ")
    tapes = tmp_path / "tapes" / "node1"
    tapes.mkdir(parents=True)
    _write(tapes / "events.0.jsonl", [_round(AMD_SOURCE)])
    assert cli.main(["breaker", "--trainer-log", str(log), "--sampler-tapes", str(tmp_path / "tapes")]) == 0
    text = capsys.readouterr().out
    assert "ok   logprob_diff" in text and "amd sampler limits" in text
    assert cli.main(["breaker", "--trainer-log", str(log), "--sampler-tapes", str(tmp_path / "tapes"),
                     "--sampler-hardware", "nvidia", "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["tripped"] == ["logprob_diff"] and out["logprob_limits"] == {"warn": 0.04, "act": 0.052}


def test_cli_missing_file_is_a_usage_error(tmp_path, capsys):
    assert cli.main(["breaker", "--trainer-log", str(tmp_path / "nope.log")]) == 2
    assert "[breaker]" in capsys.readouterr().err


ASCEND_SOURCE = "npu/910B4/vllm-ascend@0.10.2rc1/bf16/tp1"


def test_ascend_class_is_added_without_moving_amd_nvidia_or_the_fail_closed_class():
    assert breaker.LOGPROB_LIMITS["amd"] == (0.10, 0.15)
    assert breaker.LOGPROB_LIMITS["nvidia"] == (0.04, 0.052)
    assert breaker.LOGPROB_LIMITS["ascend"] == (0.05, 0.075)
    assert breaker.UNKNOWN_HARDWARE == "nvidia"
    assert "ascend" in breaker.HARDWARE
    for fam, card in (("npu", None), ("ascend", None), ("NPU", "910B4"), (None, "910B4-1"),
                      (None, "Ascend910B"), (None, "910C")):
        assert breaker.hardware_class(fam, card) == "ascend"
    assert breaker.source_hardware(ASCEND_SOURCE) == "ascend"
    assert breaker.hardware_class(None, "MI355X") == "amd" and breaker.hardware_class("cuda", "B300") == "nvidia"


def test_ascend_auto_is_off_by_default_and_the_run_stays_fail_closed(monkeypatch):
    monkeypatch.delenv(breaker.ASCEND_AUTO_ENV, raising=False)
    out = breaker.evaluate([_trained(i, 0.06) for i in range(3)], [_round(ASCEND_SOURCE)])
    assert out["hardware"] == "nvidia" and out["hardware_seen"] == [] and out["tripped"] == ["logprob_diff"]
    # explicit class applies the ascend limits
    out = breaker.evaluate([_trained(i, 0.06) for i in range(3)], [_round(ASCEND_SOURCE)], hardware="ascend")
    c = _checks(out)["logprob_diff"]
    assert (c["warn"], c["limit"], c["level"]) == (0.05, 0.075, "warn") and not out["tripped"]


def test_ascend_auto_opt_in_reads_the_tapes_and_amd_still_wins_a_mixed_fleet(monkeypatch):
    monkeypatch.setenv(breaker.ASCEND_AUTO_ENV, "1")
    out = breaker.evaluate([_trained(i, 0.02) for i in range(3)], [_round(ASCEND_SOURCE)])
    assert out["hardware"] == "ascend" and _checks(out)["logprob_diff"]["level"] == "ok"
    assert breaker.evaluate([_trained(i, 0.08) for i in range(3)], [_round(ASCEND_SOURCE)])["tripped"] == ["logprob_diff"]
    assert breaker.evaluate([_trained(i, 0.02) for i in range(3)],
                            [_round(ASCEND_SOURCE), _round(NV_SOURCE)])["hardware"] == "ascend"
    out = breaker.evaluate([_trained(i, 0.09) for i in range(3)], [_round(ASCEND_SOURCE), _round(AMD_SOURCE)])
    assert out["hardware"] == "amd" and not out["tripped"]
    # nvidia-only and amd-only fleets are judged exactly as without the switch
    assert breaker.evaluate([_trained(i, 0.06) for i in range(3)], [_round(NV_SOURCE)])["hardware"] == "nvidia"


# --- MXFP4 flips of the releases: rl_policy_released fp4_value_changed_frac, the warn-only floor ----------
def _released(seq, value, **extra):
    """An rl_policy_released record of the K3.1 trainer (only the flip fields matter here)."""
    return {"event": "rl_policy_released", "seq": seq, "policy_hash": f"h{seq}",
            "fp4_value_changed_frac": value, "fp4_code_changed_frac": None if value is None else 10 * value,
            **extra}


def _lr_round(rid, lr):
    return {"event": "rl_round_trained", "rollout_id": rid, "trained_groups": 8, "applied_lrs": [lr],
            "train_metrics": {}}


def test_check_warns_in_its_own_direction_and_a_warn_only_check_never_trips():
    assert breaker.Check("x", 0.5, None, "min", 1e-5).level == "ok"
    assert breaker.Check("x", 0.0, None, "min", 1e-5).level == "warn"
    assert breaker.Check("x", None, None, "min", 1e-5).level == "ok"
    assert breaker.Check("x", 0.95, 0.9, "min", 1.0).level == "warn"
    assert breaker.Check("x", 0.8, 0.9, "min", 1.0).level == "trip"
    # max direction as before: trip above the limit, warn above warn
    assert [breaker.Check("x", v, 0.15, "max", 0.10).level for v in (0.05, 0.12, 0.2)] == ["ok", "warn", "trip"]
    assert breaker.Check("x", 0.12, 0.15, "max", 0.10).line().endswith("(> 0.15, warn > 0.1)")
    line = breaker.Check("flips_floor", 4e-6, None, "min", 1e-5).line()
    assert line.startswith("WARN flips_floor") and "4e-06" in line and line.endswith("(warn < 1e-05)")


def test_flips_reads_the_value_fraction_of_the_release_events():
    # the code fraction (10x here) is not the measure: only fp4_value_changed_frac is judged
    trainer = [_released(1, None), _released(2, 0.004), _released(3, 0.006)]
    c = _checks(breaker.evaluate(trainer, []))
    assert c["flips"]["value"] == 0.006 and c["flips"]["level"] == "ok" and c["flips"]["note"] == (
        "v3 fp4_value_changed_frac")
    out = breaker.evaluate([*trainer, _released(4, 0.02)], [])
    assert out["tripped"] == ["flips"] and _checks(out)["flips"]["value"] == 0.02
    # the release fields come from yeto.rl.engine.release_flips under this name
    from yeto.rl.engine import release_flips

    assert breaker.FLIPS_FIELD == release_flips.FP4_VALUE_FRAC
    # a run without MXFP4 releases (no field) is not judged
    plain = [{"event": "rl_policy_released", "seq": s} for s in (1, 2, 3)]
    c = _checks(breaker.evaluate(plain, []))
    assert c["flips"]["value"] is None and c["flips_floor"]["value"] is None and "note" not in c["flips_floor"]


def test_flips_floor_warns_after_three_low_releases_in_a_row_and_the_run_goes_on(tmp_path, capsys):
    trainer = [_lr_round(0, 1e-6), _released(1, None), _released(2, 0.0), _lr_round(6, 1e-6), _released(3, 0.0),
               _released(4, 0.0)]
    out = breaker.evaluate(trainer, [])
    c = _checks(out)["flips_floor"]
    assert c["level"] == "warn" and c["value"] == 0.0 and c["limit"] is None and c["direction"] == "min"
    assert c["warn"] == breaker.FLIPS_FLOOR[0] == 1e-5 and breaker.FLIPS_FLOOR[1] == 3
    assert c["note"] == ("MXFP4 grid holds the released experts: fp32 master updates have not crossed a rounding "
                         "boundary (lr=1e-06); v2-v4: 3 releases in a row below 1e-05, the last 0, 0, 0")
    assert not out["tripped"]  # a warning: nothing stops
    log = _write(tmp_path / "launcher.log", trainer, prefix="YETO_RL_EVENT ")
    assert cli.main(["breaker", "check", "--trainer-log", str(log), "--sampler-hardware", "amd"]) == 0
    text = capsys.readouterr().out
    assert "WARN flips_floor" in text and "(lr=1e-06)" in text and "v2-v4" in text
    # two low releases are not yet a run of three
    c = _checks(breaker.evaluate(trainer[:-1], []))["flips_floor"]
    assert c["level"] == "ok" and c["value"] is None and c["note"] == "2 of 3 judged releases"


def test_a_release_above_the_floor_resets_the_count():
    values = [0.0, 0.0, 9.4e-4, 0.0, 0.0]
    trainer = [_released(i + 1, v) for i, v in enumerate(values)]
    c = _checks(breaker.evaluate(trainer, []))["flips_floor"]
    assert c["level"] == "ok" and c["value"] == 9.4e-4
    c = _checks(breaker.evaluate([*trainer, _released(6, 2e-6)], []))["flips_floor"]
    assert c["level"] == "warn" and c["value"] == 2e-6 and "v4-v6: 3 releases in a row" in c["note"]
    assert "(lr=unknown)" in c["note"]  # no trained round on the tapes
    # a longer run reports its whole length; the value is the largest of the last three
    c = _checks(breaker.evaluate([_released(i, 0.0) for i in range(1, 6)], []))["flips_floor"]
    assert "v1-v5: 5 releases in a row" in c["note"] and c["value"] == 0.0


def test_unmeasured_releases_neither_count_nor_break_the_run():
    # v1 (first release) and v3 (a lost baseline) compared nothing: skipped, the run is v2, v4, v5
    trainer = [_released(1, None), _released(2, 0.0), _released(3, None), _released(4, 0.0), _released(5, 0.0)]
    c = _checks(breaker.evaluate(trainer, []))["flips_floor"]
    assert c["level"] == "warn" and "v2-v5: 3 releases in a row" in c["note"]
    assert _checks(breaker.evaluate(trainer, []))["flips"]["note"] == "v5 fp4_value_changed_frac"
    # a None last release: flips judges the last measured one
    c = _checks(breaker.evaluate([*trainer, _released(6, None)], []))
    assert c["flips"]["value"] == 0.0 and c["flips"]["note"] == "v5 fp4_value_changed_frac"
    assert c["flips_floor"]["level"] == "warn"
    # a release written twice (a restarted upload) counts once, by seq
    c = _checks(breaker.evaluate([_released(2, 0.0), _released(2, 0.0), _released(3, 0.0)], []))["flips_floor"]
    assert c["value"] is None and c["note"] == "2 of 3 judged releases"


def _followed(seq, value, status="measured"):
    """The rl_policy_flips record of a release whose measurement was still running when it went out."""
    return {"event": "rl_policy_flips", "seq": seq, "path": f"r{seq}-v{seq}", "fp4_measure": status,
            "fp4_value_changed_frac": value, "fp4_code_changed_frac": None if value is None else 10 * value}


def test_a_pending_release_is_judged_by_its_follow_up():
    from yeto.rl.engine import release_flips

    assert (breaker.FLIPS_EVENT, breaker.RELEASE_EVENT) == (release_flips.FLIPS_EVENT, "rl_policy_released")
    pending = lambda seq: _released(seq, None, fp4_measure="pending")  # noqa: E731
    # the full release v1 measured with its upload, the deltas v2-v4 after it: three in a row at 0
    trainer = [_lr_round(0, 1e-6), _released(1, 0.004), pending(2), _followed(2, 0.0), pending(3), _followed(3, 0.0),
               pending(4), _followed(4, 0.0)]
    c = _checks(breaker.evaluate(trainer, []))
    assert c["flips_floor"]["level"] == "warn" and "v2-v4: 3 releases in a row" in c["flips_floor"]["note"]
    assert c["flips"]["value"] == 0.0 and c["flips"]["note"] == "v4 fp4_value_changed_frac"
    # without the follow-ups only v1 is judged: pending is missing
    alone = [d for d in trainer if d["event"] != "rl_policy_flips"]
    c = _checks(breaker.evaluate(alone, []))
    assert c["flips"]["value"] == 0.004 and c["flips"]["note"] == "v1 fp4_value_changed_frac"
    assert c["flips_floor"]["level"] == "ok" and c["flips_floor"]["note"] == "1 of 3 judged releases"
    # a pending release whose follow-up has not come yet neither counts nor breaks the run
    c = _checks(breaker.evaluate([*trainer, pending(5)], []))
    assert c["flips_floor"]["level"] == "warn" and c["flips"]["note"] == "v4 fp4_value_changed_frac"
    # the follow-up wins whatever the order, and its value trips the upper limit as any other
    out = breaker.evaluate([_followed(6, 0.02), *trainer, pending(6)], [])
    assert out["tripped"] == ["flips"] and _checks(out)["flips"]["note"] == "v6 fp4_value_changed_frac"
    # a follow-up that came late (past the settlement's wait) is missing too, and breaks nothing
    c = _checks(breaker.evaluate([*trainer, pending(5), _followed(5, None, "late"), pending(6),
                                  _followed(6, 0.0)], []))
    assert c["flips_floor"]["level"] == "warn" and "v2-v6: 4 releases in a row" in c["flips_floor"]["note"]
    # a follow-up's value above the floor resets the count
    c = _checks(breaker.evaluate([*trainer, pending(5), _followed(5, 9.4e-4)], []))["flips_floor"]
    assert c["level"] == "ok" and c["value"] == 9.4e-4


def test_the_lr_comes_from_the_last_trained_round():
    assert breaker.trained_lr([_lr_round(0, 3e-4), _lr_round(1, 1e-6)]) == 1e-6
    logged = {"event": "rl_round_trained", "rollout_id": 2, "train_metrics": {"train/lr-pg_0": 2.5e-5}}
    assert breaker.trained_lr([_lr_round(0, 1e-6), logged]) == 2.5e-5
    assert breaker.trained_lr([_released(1, 0.0)]) is None


def test_flips_json_keeps_its_path_and_replaces_the_events():
    flips = {"r1": {"changed": 5, "total": 100}}
    out = breaker.evaluate([], [], flips=flips)
    c = _checks(out)["flips"]
    assert (c["value"], c["limit"], c["level"], "note" in c) == (0.05, 0.01, "trip", False)
    assert out["tripped"] == ["flips"]
    # given, the JSON is the source: the release events are not read
    events = [_released(i, 0.0) for i in range(1, 5)]
    c = _checks(breaker.evaluate(events, [], flips=flips))
    assert c["flips"]["value"] == 0.05 and c["flips_floor"]["level"] == "ok"
    low = {f"r{i}": {"changed": 0, "total": 100} for i in range(1, 4)}
    c = _checks(breaker.evaluate([], [], flips=low))["flips_floor"]
    assert c["level"] == "warn" and "r1-r3: 3 releases in a row" in c["note"]
