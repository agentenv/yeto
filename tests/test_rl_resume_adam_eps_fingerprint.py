"""The run fingerprint records the AdamW eps: a resume under another eps is refused, naming both values."""

from types import SimpleNamespace

import pytest

from yeto.rl.engine.resume import ResumeRefused, check_fingerprint


def _fingerprint(adam_eps=1e-08):
    from yeto.rl.adapters.miles.entry import run_fingerprint_of

    return run_fingerprint_of(SimpleNamespace(adam_eps=adam_eps), SimpleNamespace(sha256=lambda: "s"))


def test_the_fingerprint_carries_the_adam_eps():
    assert _fingerprint()["adam_eps"] == 1e-08
    assert _fingerprint(1e-06)["adam_eps"] == 1e-06


def test_the_same_eps_resumes():
    assert check_fingerprint(_fingerprint(), _fingerprint(), allow_change=False) == {}


def test_another_eps_is_refused_with_both_values():
    with pytest.raises(ResumeRefused, match="adam_eps") as refused:
        check_fingerprint(_fingerprint(1e-08), _fingerprint(1e-06), allow_change=False)
    message = str(refused.value)
    assert '"cut": 1e-08' in message and '"now": 1e-06' in message
    # --rl-resume-allow-config-change waives it like every other optimizer setting
    assert check_fingerprint(_fingerprint(1e-08), _fingerprint(1e-06), allow_change=True) == {
        "adam_eps": {"cut": 1e-08, "now": 1e-06}}


def test_a_cut_from_before_the_eps_was_recorded_compares_as_the_inherited_default():
    saved = _fingerprint()
    del saved["adam_eps"]
    assert check_fingerprint(saved, _fingerprint(1e-08), allow_change=False) == {}
    with pytest.raises(ResumeRefused, match="adam_eps") as refused:
        check_fingerprint(saved, _fingerprint(1e-06), allow_change=False)
    assert '"cut": 1e-08' in str(refused.value) and '"now": 1e-06' in str(refused.value)


def test_a_fingerprint_without_the_key_on_both_sides_is_unchanged():
    # the verl adapter's fingerprint has no adam_eps: nothing is filled in for it
    saved, now = {"parameter_mode": "full"}, {"parameter_mode": "full"}
    assert check_fingerprint(saved, now, allow_change=False) == {}


def test_trained_with_1e7_then_resumed_with_1e8_is_refused_naming_both_values():
    with pytest.raises(ResumeRefused, match="adam_eps") as refused:
        check_fingerprint(_fingerprint(1e-07), _fingerprint(1e-08), allow_change=False)
    message = str(refused.value)
    assert '"cut": 1e-07' in message and '"now": 1e-08' in message
    # String representation from argv / JSON normalizes to the same float
    assert _fingerprint("1e-7")["adam_eps"] == 1e-07
    assert check_fingerprint(_fingerprint("1e-7"), _fingerprint(1e-07), allow_change=False) == {}


def test_fingerprint_extracts_same_adam_eps_from_rl_flag_and_extra_argv():
    import argparse
    import dataclasses

    from test_rl_miles_adapter_config import make_config
    from yeto.rl.adapters.miles import config as mc
    from yeto.rl.engine.algorithm import AlgorithmSpec

    def parse_eps(argv):
        parser = argparse.ArgumentParser()
        parser.add_argument("--adam-eps", type=float, default=1e-08)
        ns, _ = parser.parse_known_args(list(argv[1:]))
        return ns

    cfg_default = make_config()
    cfg_flag = dataclasses.replace(
        cfg_default,
        algorithm=dataclasses.replace(cfg_default.algorithm, adam_eps=1e-7),
    )
    via_flag = parse_eps(mc.translate_run_config(cfg_flag, AlgorithmSpec()).argv)
    via_extra = parse_eps(
        mc.translate_run_config(cfg_default, AlgorithmSpec(), extra_argv=("--adam-eps", "1e-7")).argv
    )
    via_default = parse_eps(mc.translate_run_config(cfg_default, AlgorithmSpec()).argv)

    fp_flag = _fingerprint(via_flag.adam_eps)
    fp_extra = _fingerprint(via_extra.adam_eps)
    fp_default = _fingerprint(via_default.adam_eps)

    assert fp_flag["adam_eps"] == 1e-07
    assert check_fingerprint(fp_flag, fp_extra, allow_change=False) == {}
    with pytest.raises(ResumeRefused, match="adam_eps") as refused:
        check_fingerprint(fp_flag, fp_default, allow_change=False)
    assert '"cut": 1e-07' in str(refused.value) and '"now": 1e-08' in str(refused.value)
