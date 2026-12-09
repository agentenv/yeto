"""The customer K3.1 path's mechanisms on the k31 lineage (capability evidence).

``examples/k31/run.*.json`` pass ``--rl-allow-unverified-mechanism`` for four
mechanisms. The flags stay (the customer plan golden is byte for byte), and an
allowance for a mechanism the pin declares is a no-op: it widens nothing and marks no
artifact as unverified.

* ``losses:score_centering``: declared from FULL_D on (k31 GPU evidence);
* ``features:no_grpo_std_normalization``: declared on every pin (its evidence is not
  pin-bound);
* ``features:rollout_logprobs_as_old`` and ``loss_aggregations:token``: undeclared on
  k31 (K31_REVERIFY: no k31 GPU run shows the CP split of the rollout log-probs, nor a
  paired per-token grad_norm), so their allowance still applies.
"""

from __future__ import annotations

import json

import pytest
from pathlib import Path
from types import SimpleNamespace

from yeto.rl.adapters.miles import entry, pins

ROOT = Path(__file__).resolve().parents[1]
CUSTOMER = ("losses:score_centering", "features:rollout_logprobs_as_old",
            "features:no_grpo_std_normalization", "loss_aggregations:token")
STILL_UNVERIFIED = ("features:rollout_logprobs_as_old", "loss_aggregations:token")


def _allowances(path: Path) -> list[str]:
    argv = json.loads(path.read_text())["trainer"]["argv"]
    return [argv[i + 1] for i, token in enumerate(argv) if token == "--rl-allow-unverified-mechanism"]


def test_the_customer_run_files_keep_their_four_allowances():
    for name in ("run.agentic-262k.json", "run.baremetal-b300-262k.json"):
        assert sorted(_allowances(ROOT / "examples" / "k31" / name)) == sorted(CUSTOMER), name


def test_score_centering_is_declared_on_the_customer_pin_with_k31_evidence():
    head = pins.MILES_K31_NEXT9_COMMIT
    assert "score_centering" in entry.declared_by_dimension(head)["losses"]
    assert "score_centering" in entry.declared_by_dimension(pins.MILES_K31_FULL_D_COMMIT)["losses"]
    assert "score_centering" not in entry.declared_by_dimension(pins.MILES_K31_FULL_C_COMMIT).get("losses", set())
    for ref in entry.MILES_DECLARED_EVIDENCE["losses:score_centering"]:
        assert ref.lineage == "k31" and entry.evidence_covers(ref, head)
        assert "2026-11-" in ref.run_id and "outside the repo" in ref.judgment_path


def test_a_declared_mechanism_s_allowance_is_a_no_op_on_the_customer_pin():
    head = pins.MILES_K31_NEXT9_COMMIT
    assert entry.undeclared_allowance(CUSTOMER, head) == STILL_UNVERIFIED
    assert set(entry.needs_k31_reverification(head)) >= set(STILL_UNVERIFIED)
    # the run's selection record lists only the allowances still undeclared on its pin
    launch = SimpleNamespace(placement=SimpleNamespace(kind="colocated"), absorbed_flags=None)
    from yeto.rl.engine.algorithm import AlgorithmSpec

    event = entry.selection_event(launch=launch, algorithm=AlgorithmSpec(), miles_commit=head,
                                  unverified_mechanisms=CUSTOMER, outer_sync=False)
    assert tuple(event["rl/unverified_mechanisms"]) == STILL_UNVERIFIED


def test_the_capabilities_widen_only_by_the_undeclared_allowances(monkeypatch):
    monkeypatch.setattr(pins, "MILES_NEXT_COMMIT", pins.MILES_K31_NEXT9_COMMIT)
    caps = entry.miles_capabilities("sha256:" + "0" * 64, unverified_mechanisms=CUSTOMER)
    assert caps.unverified_mechanisms == frozenset(STILL_UNVERIFIED)
    assert "score_centering" in caps.losses


def test_a_misspelled_allowance_is_still_refused(monkeypatch):
    from yeto.rl.engine.capabilities import CapabilityMismatch

    monkeypatch.setattr(pins, "MILES_NEXT_COMMIT", pins.MILES_K31_NEXT9_COMMIT)
    with pytest.raises((CapabilityMismatch, ValueError)):
        entry.miles_capabilities("sha256:" + "0" * 64, unverified_mechanisms=("losses:score_centring",))
    with pytest.raises((CapabilityMismatch, ValueError)):
        entry.miles_capabilities("sha256:" + "0" * 64,
                                 unverified_mechanisms=(*CUSTOMER, "losses:score_centring"))


def test_cispo_is_declared_on_k31_full_d_and_customer_pin_but_not_earlier_pins(monkeypatch):
    from yeto.rl.engine import algorithm as alg
    from yeto.rl.engine.algorithm import AlgorithmSpec, load_extensions
    from yeto.rl.engine.capabilities import CapabilityMismatch

    load_extensions()
    # EvidenceRef covers k31 FULL_D, FULL_E, NEXT9, and leaves earlier k31 pins (B8, FULL_C) protected
    refs = entry.MILES_DECLARED_EVIDENCE["losses:cispo"]
    k31_refs = [ref for ref in refs if ref.lineage == "k31"]
    assert len(k31_refs) == 1
    k31_ref = k31_refs[0]
    assert k31_ref.from_commit == pins.MILES_K31_FULL_D_COMMIT
    assert "outside the repo" in k31_ref.judgment_path

    for covered in (pins.MILES_K31_FULL_D_COMMIT, pins.MILES_K31_FULL_E_COMMIT, pins.MILES_K31_NEXT9_COMMIT):
        assert entry.evidence_covers(k31_ref, covered), covered
        assert "cispo" in entry.declared_by_dimension(covered)["losses"], covered
        assert "losses:cispo" not in entry.needs_k31_reverification(covered), covered
        assert entry.undeclared_allowance(["losses:cispo"], covered) == (), covered
        # sapo / gmpo stay in K31_REVERIFY until separately GPU-verified on k31
        assert {"losses:sapo", "losses:gmpo"} <= set(entry.needs_k31_reverification(covered))

    for uncovered in (pins.MILES_K31_B8_COMMIT, pins.MILES_K31_FULL_C_COMMIT):
        assert not entry.evidence_covers(k31_ref, uncovered), uncovered
        assert "cispo" not in entry.declared_by_dimension(uncovered).get("losses", set()), uncovered
        assert "losses:cispo" in entry.needs_k31_reverification(uncovered), uncovered
        assert entry.undeclared_allowance(["losses:cispo"], uncovered) == ("losses:cispo",), uncovered

    cispo_spec = AlgorithmSpec.from_dict({
        "schema": alg.ALGORITHM_SPEC_SCHEMA_V2,
        "loss": {
            "policy_loss_variant": "cispo",
            "eps_clip": 0.2,
            "eps_clip_high": 0.28,
            "aggregation": "token",
        },
    })
    assert cispo_spec.rejections() == []

    # On FULL_D / NEXT9, CISPO passes without --rl-allow-unverified-mechanism losses:cispo
    # (only the still-unverified companions loss_aggregations:token and features:clip_higher need allowance)
    companions = ("loss_aggregations:token", "features:clip_higher")
    for covered in (pins.MILES_K31_FULL_D_COMMIT, pins.MILES_K31_NEXT9_COMMIT):
        monkeypatch.setattr(pins, "MILES_NEXT_COMMIT", covered)
        caps = entry.miles_capabilities("sha256:" + "0" * 64, unverified_mechanisms=companions)
        assert "cispo" in caps.losses
        assert "losses:cispo" not in caps.unverified_mechanisms
        caps.check(layout="lora", placement="colocated", execution_mode="colocated-serial",
                   algorithm=cispo_spec)

    # On an uncovered older k31 pin (FULL_C), CISPO is refused without losses:cispo allowance
    monkeypatch.setattr(pins, "MILES_NEXT_COMMIT", pins.MILES_K31_FULL_C_COMMIT)
    old_caps = entry.miles_capabilities("sha256:" + "0" * 64, unverified_mechanisms=companions)
    with pytest.raises(CapabilityMismatch, match="cispo"):
        old_caps.check(layout="lora", placement="colocated", execution_mode="colocated-serial",
                       algorithm=cispo_spec)

