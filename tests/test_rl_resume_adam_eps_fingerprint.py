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
