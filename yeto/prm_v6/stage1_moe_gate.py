"""Stage 1 MoE + Thinking + KL Divergence Selection Gate.

Evaluates PRM-V6 vs Dense baseline across candidate KL modes (reverse_kl,
forward_kl, jsd) on a single 8xB200 node using Qwen3-30B-A3B.
Enforces:
1. <think> mean length drift within +/- 5% (abs(len_student - len_teacher) / len_teacher <= 0.05).
2. General reasoning non-inferiority against baseline.
3. Target-domain uplift over baseline.
Signs and writes stage1_attestation.json on PASS; triggers StageGateError on FAIL.
The candidates' metrics come only from a real evaluation output (CLI ``--metrics-json``,
whose path + SHA-256 are signed into the attestation); nothing is signed without one.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import hmac
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class StageGateError(Exception):
    """Raised when preflight or calibration stage gate invariant checks fail."""


@dataclasses.dataclass(frozen=True)
class Stage1Candidate:
    """Evaluation metrics for a candidate KL mode configuration."""

    candidate_id: str
    kl_mode: str
    student_think_len: float
    teacher_think_len: float
    general_reasoning_score: float
    baseline_general_score: float
    target_domain_score: float
    baseline_target_score: float
    metadata: Dict[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def think_length_drift(self) -> float:
        """Relative drift in mean think length compared to teacher."""
        if self.teacher_think_len <= 0.0:
            raise ValueError(f"Teacher think length must be positive, got {self.teacher_think_len}")
        return abs(self.student_think_len - self.teacher_think_len) / self.teacher_think_len


@dataclasses.dataclass(frozen=True)
class Stage1GateConfig:
    """Threshold configuration for Stage 1 MoE gate."""

    max_think_drift_ratio: float = 0.05
    ni_margin: float = 0.0
    min_target_uplift: float = 0.001
    preferred_kl_mode: str = "reverse_kl"
    target_hardware: str = "8xB200"
    target_model: str = "Qwen3-30B-A3B"


ATTESTATION_HMAC_KEY_ENV = "YETO_PRM_ATTESTATION_HMAC_KEY"
# "1"/"true"/"yes"/"on": every verification without an explicit ``require_hmac_key`` requires the HMAC key.
ATTESTATION_REQUIRE_HMAC_ENV = "YETO_PRM_ATTESTATION_REQUIRE_HMAC"
_TRUTHY = ("1", "true", "yes", "on")


def hmac_key_required(require_hmac_key: Optional[bool] = None, allow_unsigned_sha256_for_test: bool = False) -> bool:
    """Whether a verification must use the HMAC key (never the unkeyed SHA-256 fallback).

    ``allow_unsigned_sha256_for_test=True`` (offline unit tests only) always wins. Otherwise an explicit
    ``require_hmac_key`` decides, and ``None`` follows ``$YETO_PRM_ATTESTATION_REQUIRE_HMAC``. The wave
    orchestrator (the production path) passes ``True`` unless its plan opts out explicitly.
    """
    if allow_unsigned_sha256_for_test:
        return False
    if require_hmac_key is not None:
        return bool(require_hmac_key)
    return os.environ.get(ATTESTATION_REQUIRE_HMAC_ENV, "").strip().lower() in _TRUTHY


def require_attestation_hmac_key(secret_key: Optional[str] = None, what: str = "Attestation") -> str:
    """The HMAC key (explicit, else ``$YETO_PRM_ATTESTATION_HMAC_KEY``); a missing key is a gate error.

    Production verification calls this instead of letting the signature silently fall back to an unkeyed
    SHA-256, which anyone who can edit the attestation can recompute.
    """
    key = resolve_attestation_secret(secret_key)
    if not key:
        raise StageGateError(
            f"{what} verification requires the HMAC key: ${ATTESTATION_HMAC_KEY_ENV} is not set. Refusing to "
            "fall back to an unkeyed SHA-256 signature (export the key the attestation was signed with; "
            "allow_unsigned_sha256_for_test is for offline unit tests only)."
        )
    return key


def resolve_attestation_secret(secret_key: Optional[str] = None) -> Optional[str]:
    """The explicit HMAC key, else ``$YETO_PRM_ATTESTATION_HMAC_KEY`` (unset/empty: plain SHA-256)."""
    if secret_key is not None:
        return secret_key
    return os.environ.get(ATTESTATION_HMAC_KEY_ENV) or None


def compute_attestation_signature(payload: Dict[str, Any], secret_key: Optional[str] = None) -> str:
    """Compute deterministic cryptographic signature for attestation payload.

    Without an explicit ``secret_key`` the key comes from ``$YETO_PRM_ATTESTATION_HMAC_KEY``,
    so signing and verification on the same deployment agree without passing it around.
    """
    canonical_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    secret_key = resolve_attestation_secret(secret_key)
    if secret_key:
        return hmac.new(secret_key.encode("utf-8"), canonical_bytes, hashlib.sha256).hexdigest()
    return hashlib.sha256(canonical_bytes).hexdigest()


class Stage1MoEGate:
    """Evaluates candidate distillation modes and generates Stage 1 attestation."""

    def __init__(self, config: Optional[Stage1GateConfig] = None) -> None:
        self.config = config or Stage1GateConfig()

    def evaluate_candidate(self, candidate: Stage1Candidate) -> Tuple[bool, List[str]]:
        """Evaluate a single candidate against all gate criteria."""
        failures: List[str] = []

        # 1. <think> length drift <= 5%
        drift = candidate.think_length_drift
        if drift > self.config.max_think_drift_ratio:
            failures.append(
                f"Thinking length drift {drift:.4%} exceeds limit +/-{self.config.max_think_drift_ratio:.1%} "
                f"(student={candidate.student_think_len:.2f}, teacher={candidate.teacher_think_len:.2f})"
            )

        # 2. General reasoning non-inferiority
        min_allowed_general = candidate.baseline_general_score - self.config.ni_margin
        if candidate.general_reasoning_score < min_allowed_general:
            failures.append(
                f"General reasoning score {candidate.general_reasoning_score:.4f} is inferior to baseline "
                f"{candidate.baseline_general_score:.4f} (margin={self.config.ni_margin:.4f})"
            )

        # 3. Target-domain uplift over baseline
        min_allowed_target = candidate.baseline_target_score + self.config.min_target_uplift
        if candidate.target_domain_score < min_allowed_target:
            failures.append(
                f"Target domain score {candidate.target_domain_score:.4f} lacks required uplift over baseline "
                f"{candidate.baseline_target_score:.4f} (min uplift={self.config.min_target_uplift:.4f})"
            )

        passed = len(failures) == 0
        return passed, failures

    def select_and_attest(
        self,
        candidates: List[Stage1Candidate],
        output_path: Optional[str | Path] = None,
        secret_key: Optional[str] = None,
        metrics_provenance: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Evaluate all candidates, select the best passing configuration, and write attestation.

        ``metrics_provenance`` (the measured metrics file's path and SHA-256) is signed
        into the attestation when given; the CLI always gives it.
        """
        if not candidates:
            raise StageGateError("Stage 1 MoE gate failed: candidate list is empty.")

        passed_candidates: List[Tuple[Stage1Candidate, float]] = []
        failed_records: List[Dict[str, Any]] = []

        for cand in candidates:
            passed, failure_reasons = self.evaluate_candidate(cand)
            if passed:
                target_uplift = cand.target_domain_score - cand.baseline_target_score
                passed_candidates.append((cand, target_uplift))
            else:
                failed_records.append(
                    {
                        "candidate_id": cand.candidate_id,
                        "kl_mode": cand.kl_mode,
                        "failure_reasons": failure_reasons,
                        "metrics": {
                            "think_drift": cand.think_length_drift,
                            "general_score": cand.general_reasoning_score,
                            "baseline_general_score": cand.baseline_general_score,
                            "target_score": cand.target_domain_score,
                            "baseline_target_score": cand.baseline_target_score,
                        },
                    }
                )

        if not passed_candidates:
            details = "\n".join(
                f"- {rec['candidate_id']} ({rec['kl_mode']}): {'; '.join(rec['failure_reasons'])}"
                for rec in failed_records
            )
            raise StageGateError(
                f"Stage 1 MoE gate failed: none of the {len(candidates)} candidates passed all criteria:\n{details}"
            )

        # Selection preference: first check if preferred_kl_mode passed; if so pick highest uplift among them
        preferred_passes = [
            (c, uplift) for c, uplift in passed_candidates if c.kl_mode == self.config.preferred_kl_mode
        ]
        if preferred_passes:
            selected_cand, selected_uplift = max(preferred_passes, key=lambda item: item[1])
        else:
            selected_cand, selected_uplift = max(passed_candidates, key=lambda item: item[1])

        payload: Dict[str, Any] = {
            "stage": "stage1_moe_gate",
            "status": "PASS",
            "model": self.config.target_model,
            "hardware": self.config.target_hardware,
            "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            # The KL mode the OPD trainers of every wave must run with (--opd-kl-mode).
            "selected_kl_mode": selected_cand.kl_mode,
            "selected_candidate": {
                "candidate_id": selected_cand.candidate_id,
                "kl_mode": selected_cand.kl_mode,
                "student_think_len": selected_cand.student_think_len,
                "teacher_think_len": selected_cand.teacher_think_len,
                "think_length_drift": selected_cand.think_length_drift,
                "general_reasoning_score": selected_cand.general_reasoning_score,
                "baseline_general_score": selected_cand.baseline_general_score,
                "target_domain_score": selected_cand.target_domain_score,
                "baseline_target_score": selected_cand.baseline_target_score,
                "target_uplift": selected_uplift,
                "metadata": selected_cand.metadata,
            },
            "gate_thresholds": {
                "max_think_drift_ratio": self.config.max_think_drift_ratio,
                "ni_margin": self.config.ni_margin,
                "min_target_uplift": self.config.min_target_uplift,
                "preferred_kl_mode": self.config.preferred_kl_mode,
            },
            "evaluation_summary": {
                "total_evaluated": len(candidates),
                "passed_count": len(passed_candidates),
                "failed_count": len(failed_records),
                "failed_records": failed_records,
            },
        }
        if metrics_provenance is not None:
            payload["metrics_provenance"] = dict(metrics_provenance)

        if not resolve_attestation_secret(secret_key):
            logger.warning(
                "Stage 1 attestation is signed with an unkeyed SHA-256 ($%s is not set): the production "
                "wave orchestrator will refuse it.", ATTESTATION_HMAC_KEY_ENV,
            )
        signature = compute_attestation_signature(payload, secret_key=secret_key)
        attestation = {**payload, "attestation_sha256": signature}

        if output_path is not None:
            out_file = Path(output_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            temp_file = out_file.with_suffix(".tmp")
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(attestation, f, indent=2, sort_keys=True)
                f.write("\n")
            os.replace(temp_file, out_file)
            logger.info("Stage 1 attestation written to %s", out_file)

        return attestation


def verify_stage1_attestation(
    attestation: Dict[str, Any] | str | Path,
    secret_key: Optional[str] = None,
    require_metrics_provenance: bool = False,
    *,
    expected_model: Optional[str] = None,
    expected_hardware: Optional[str] = None,
    require_hmac_key: Optional[bool] = None,
    allow_unsigned_sha256_for_test: bool = False,
) -> bool:
    """Verify cryptographic integrity and invariant requirements of a Stage 1 attestation.

    ``require_metrics_provenance`` also requires the signed path + SHA-256 of the
    measured metrics file (an attestation the CLI issued from ``--metrics-json``).

    ``model`` and ``hardware`` must be non-empty; ``expected_model`` / ``expected_hardware`` (when given)
    must equal them. With ``require_hmac_key`` (see :func:`hmac_key_required`) a missing HMAC key is a
    gate error instead of a silent fallback to an unkeyed SHA-256; ``allow_unsigned_sha256_for_test=True``
    keeps that fallback for offline unit tests.
    """
    if hmac_key_required(require_hmac_key, allow_unsigned_sha256_for_test):
        secret_key = require_attestation_hmac_key(secret_key, "Stage 1 attestation")
    if isinstance(attestation, (str, Path)):
        att_path = Path(attestation)
        if not att_path.exists():
            raise StageGateError(f"Stage 1 attestation file not found: {att_path}")
        with open(att_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = dict(attestation)

    if data.get("status") != "PASS" or data.get("stage") != "stage1_moe_gate":
        raise StageGateError(f"Stage 1 attestation does not have status PASS: {data.get('status')}")

    stored_sig = data.get("attestation_sha256")
    if not stored_sig:
        raise StageGateError("Stage 1 attestation missing required signature.")

    payload = {k: v for k, v in data.items() if k != "attestation_sha256"}
    expected_sig = compute_attestation_signature(payload, secret_key=secret_key)
    if not hmac.compare_digest(stored_sig, expected_sig):
        raise StageGateError("Stage 1 attestation signature mismatch: content has been altered.")

    _recheck_stage1_invariants(data, expected_model=expected_model, expected_hardware=expected_hardware)

    if require_metrics_provenance:
        prov = data.get("metrics_provenance") or {}
        if not prov.get("sha256") or not prov.get("path"):
            raise StageGateError(
                "Stage 1 attestation carries no measured-metrics provenance (not issued from --metrics-json)."
            )
        verify_metrics_provenance_file(prov, "Stage 1")

    return True


def finite_float(value: Any, what: str) -> float:
    """``float(value)`` when it is a finite number (or numeric string); else :class:`StageGateError`.

    Refuses booleans, ``NaN`` and ``+/-Infinity`` (which JSON/YAML parsers accept), and turns a
    non-numeric value's ``ValueError``/``TypeError`` into a gate error.
    """
    if isinstance(value, bool):
        raise StageGateError(f"{what} must be a finite number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as err:
        raise StageGateError(f"{what} must be a finite number, got {value!r}") from err
    if not math.isfinite(number):
        raise StageGateError(f"{what} must be a finite number, got {value!r}")
    return number


def _att_number(record: Dict[str, Any], key: str, where: str) -> float:
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise StageGateError(f"{where}: attestation field '{key}' is missing or not a finite number ({value!r})")
    return float(value)


def _check_identity_field(data: Dict[str, Any], key: str, expected: Optional[str]) -> None:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise StageGateError(f"Stage 1 attestation has no '{key}' (got {value!r}): it cannot be tied to an evaluation")
    if expected is not None and value.strip() != str(expected).strip():
        raise StageGateError(f"Stage 1 attestation is for {key} {value!r}, expected {expected!r}")


def stage1_selected_kl_mode(data: Dict[str, Any]) -> str:
    """The KL mode a Stage 1 attestation selected (``selected_candidate.kl_mode``), validated.

    A top-level ``selected_kl_mode`` (written by this gate) must agree with the selected candidate.
    """
    sel = data.get("selected_candidate")
    mode = sel.get("kl_mode") if isinstance(sel, dict) else None
    if mode not in KNOWN_KL_MODES:
        raise StageGateError(f"Stage 1 attestation selected kl_mode {mode!r}, not one of {list(KNOWN_KL_MODES)}")
    top = data.get("selected_kl_mode")
    if top is not None and top != mode:
        raise StageGateError(
            f"Stage 1 attestation selected_kl_mode {top!r} disagrees with selected_candidate.kl_mode {mode!r}"
        )
    return str(mode)


def load_stage1_selected_kl_mode(
    attestation: Dict[str, Any] | str | Path,
    secret_key: Optional[str] = None,
    **verify_kwargs: Any,
) -> str:
    """Verify a Stage 1 attestation (:func:`verify_stage1_attestation`) and return its selected KL mode."""
    verify_stage1_attestation(attestation, secret_key=secret_key, **verify_kwargs)
    if isinstance(attestation, (str, Path)):
        data = json.loads(Path(attestation).read_text(encoding="utf-8"))
    else:
        data = dict(attestation)
    return stage1_selected_kl_mode(data)


def _recheck_stage1_invariants(
    data: Dict[str, Any],
    expected_model: Optional[str] = None,
    expected_hardware: Optional[str] = None,
) -> None:
    """Re-derive every Stage 1 criterion from the signed numbers (a re-signed edit cannot pass).

    The effective thresholds are the gate defaults, made only stricter by the recorded ones.
    ``model`` and ``hardware`` must be non-empty strings and equal the expected ones when given;
    the selected ``kl_mode`` must be a known mode.
    """
    _check_identity_field(data, "model", expected_model)
    _check_identity_field(data, "hardware", expected_hardware)
    sel = data.get("selected_candidate")
    if not isinstance(sel, dict):
        raise StageGateError("Stage 1 attestation has no selected_candidate record")
    stage1_selected_kl_mode(data)
    where = "Stage 1 attestation selected_candidate"
    defaults = Stage1GateConfig()
    recorded = data.get("gate_thresholds") or {}
    if not isinstance(recorded, dict):
        raise StageGateError(f"Stage 1 attestation gate_thresholds must be an object, got {type(recorded).__name__}")

    def threshold(key: str, default: float) -> float:
        # A NaN would make every comparison False (min/max keep it), i.e. pass any number.
        return finite_float(recorded.get(key, default), f"Stage 1 attestation gate_thresholds.{key}")

    max_drift = min(threshold("max_think_drift_ratio", defaults.max_think_drift_ratio), defaults.max_think_drift_ratio)
    ni_margin = min(threshold("ni_margin", defaults.ni_margin), defaults.ni_margin)
    min_uplift = max(threshold("min_target_uplift", defaults.min_target_uplift), defaults.min_target_uplift)

    student = _att_number(sel, "student_think_len", where)
    teacher = _att_number(sel, "teacher_think_len", where)
    if teacher <= 0.0:
        raise StageGateError(f"{where}: teacher_think_len must be positive, got {teacher}")
    drift = abs(student - teacher) / teacher
    stored_drift = _att_number(sel, "think_length_drift", where)
    if abs(stored_drift - drift) > 1e-9:
        raise StageGateError(
            f"{where}: recorded think_length_drift {stored_drift!r} disagrees with the recorded lengths ({drift!r})"
        )
    if drift > max_drift:
        raise StageGateError(f"Stage 1 attestation records think drift {drift:.4%} exceeding threshold {max_drift:.4%}")
    general = _att_number(sel, "general_reasoning_score", where)
    base_general = _att_number(sel, "baseline_general_score", where)
    if general < base_general - ni_margin:
        raise StageGateError(
            f"Stage 1 attestation general reasoning {general:.4f} is inferior to baseline {base_general:.4f}"
        )
    target = _att_number(sel, "target_domain_score", where)
    base_target = _att_number(sel, "baseline_target_score", where)
    if target < base_target + min_uplift:
        raise StageGateError(
            f"Stage 1 attestation target score {target:.4f} lacks the {min_uplift} uplift over {base_target:.4f}"
        )


def verify_metrics_provenance_file(prov: Dict[str, Any], stage: str) -> None:
    """When the signed metrics file is still on disk its SHA-256 must match the signed one."""
    path = Path(str(prov.get("path", "")))
    if not path.is_file():
        logger.warning("%s metrics file %s is not on this host; only the signed SHA-256 is checked.", stage, path)
        return
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if not hmac.compare_digest(actual, str(prov.get("sha256", ""))):
        raise StageGateError(
            f"{stage} measured metrics file {path} changed after signing: SHA-256 {actual} != signed {prov['sha256']}"
        )


DEFAULT_MODEL = "Qwen3-30B-A3B"
DEFAULT_HARDWARE = "8xB200"
KNOWN_KL_MODES = ("reverse_kl", "forward_kl", "jsd")
STAGE1_NUMERIC_FIELDS = (
    "student_think_len",
    "teacher_think_len",
    "general_reasoning_score",
    "baseline_general_score",
    "target_domain_score",
    "baseline_target_score",
)


def require_number(record: Dict[str, Any], key: str, where: str) -> float:
    """A finite number field of a measured-metrics record (a bool or a string is refused)."""
    if key not in record:
        raise StageGateError(f"{where}: missing required measured field '{key}'")
    value = record[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise StageGateError(f"{where}: field '{key}' must be a number, got {value!r}")
    if not math.isfinite(value):
        raise StageGateError(f"{where}: field '{key}' must be finite, got {value!r}")
    return float(value)


def require_bool(record: Dict[str, Any], key: str, where: str) -> bool:
    """A JSON boolean field of a measured-metrics record."""
    if key not in record:
        raise StageGateError(f"{where}: missing required measured field '{key}'")
    value = record[key]
    if not isinstance(value, bool):
        raise StageGateError(f"{where}: field '{key}' must be a JSON boolean, got {value!r}")
    return value


def read_metrics_json(path: str | Path) -> Tuple[Any, Dict[str, Any]]:
    """``(document, provenance)`` of a measured-metrics JSON file; refuses a missing or bad file."""
    p = Path(path)
    if not p.is_file():
        raise StageGateError(f"measured metrics file not found: {p}")
    raw = p.read_bytes()
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as err:
        raise StageGateError(f"measured metrics file {p} is not valid JSON: {err}") from err
    provenance = {"path": str(p.resolve()), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    return doc, provenance


def load_stage1_metrics(path: str | Path) -> Tuple[List[Stage1Candidate], Dict[str, Any], Dict[str, Any]]:
    """``(candidates, header, provenance)`` of a Stage 1 evaluation output JSON.

    Schema: ``{"model": str?, "hardware": str?, "candidates": [{candidate_id, kl_mode,
    student_think_len, teacher_think_len, general_reasoning_score, baseline_general_score,
    target_domain_score, baseline_target_score, metadata?}, ...]}`` (a bare list of
    candidates is accepted too). Every candidate field is required.
    """
    doc, provenance = read_metrics_json(path)
    header: Dict[str, Any] = {}
    if isinstance(doc, list):
        records = doc
    elif isinstance(doc, dict):
        records = doc.get("candidates")
        header = {k: doc[k] for k in ("model", "hardware") if doc.get(k) is not None}
    else:
        records = None
    if not isinstance(records, list) or not records:
        raise StageGateError(f"Stage 1 metrics {path}: no 'candidates' list of measured evaluations")

    candidates: List[Stage1Candidate] = []
    seen: set = set()
    for i, rec in enumerate(records):
        where = f"Stage 1 metrics {path} candidates[{i}]"
        if not isinstance(rec, dict):
            raise StageGateError(f"{where}: must be an object, got {type(rec).__name__}")
        cid, mode = rec.get("candidate_id"), rec.get("kl_mode")
        if not isinstance(cid, str) or not cid:
            raise StageGateError(f"{where}: missing required measured field 'candidate_id'")
        if cid in seen:
            raise StageGateError(f"{where}: duplicate candidate_id '{cid}'")
        seen.add(cid)
        if mode not in KNOWN_KL_MODES:
            raise StageGateError(f"{where}: kl_mode {mode!r} not one of {list(KNOWN_KL_MODES)}")
        nums = {k: require_number(rec, k, where) for k in STAGE1_NUMERIC_FIELDS}
        if nums["teacher_think_len"] <= 0.0:
            raise StageGateError(f"{where}: teacher_think_len must be positive, got {nums['teacher_think_len']}")
        meta = rec.get("metadata", {})
        candidates.append(
            Stage1Candidate(candidate_id=cid, kl_mode=mode, metadata=dict(meta) if isinstance(meta, dict) else {},
                            **nums)
        )
    return candidates, header, provenance


def run_stage1_gate(
    model: str = DEFAULT_MODEL,
    hardware: str = DEFAULT_HARDWARE,
    output_path: Optional[str | Path] = None,
    candidates: Optional[List[Stage1Candidate]] = None,
    secret_key: Optional[str] = None,
    metrics_provenance: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute Stage 1 MoE Gate evaluation over measured candidates and write attestation.

    There is no built-in candidate set: the candidates come from a real evaluation.
    """
    if not candidates:
        raise StageGateError(
            "Stage 1 MoE gate refuses to sign: no measured candidates (pass the evaluation output JSON)."
        )
    cfg = Stage1GateConfig(target_model=model, target_hardware=hardware)
    gate = Stage1MoEGate(config=cfg)
    return gate.select_and_attest(
        candidates, output_path=output_path, secret_key=secret_key, metrics_provenance=metrics_provenance
    )


def _resolve(cli: Optional[str], measured: Optional[str], default: str, what: str) -> str:
    if cli and measured and cli != measured:
        raise StageGateError(f"--{what} {cli!r} disagrees with the metrics file's {what} {measured!r}")
    return cli or measured or default


def build_cli_parser() -> argparse.ArgumentParser:
    """Build command-line parser for Stage 1 MoE Gate."""
    from yeto.exact_argparse import ExactArgumentParser

    parser = ExactArgumentParser(
        description=(
            "Stage 1 MoE Gate: select the KL mode from a real Qwen3-30B-A3B evaluation "
            "(--metrics-json) and sign the attestation; refuses without measured metrics."
        )
    )
    parser.add_argument(
        "--metrics-json",
        type=str,
        default=None,
        metavar="PATH",
        help="Measured evaluation output JSON (required to sign): {'candidates': [...]}.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"Evaluated model (default: the metrics file's, else {DEFAULT_MODEL}); must match the file.",
    )
    parser.add_argument(
        "--hardware",
        type=str,
        default=None,
        help=f"Hardware topology (default: the metrics file's, else {DEFAULT_HARDWARE}); must match the file.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to write the cryptographic attestation JSON file.",
    )
    parser.add_argument(
        "--verify-only",
        type=str,
        default=None,
        metavar="PATH",
        help="Verify signature, invariants and metrics provenance of an existing attestation JSON and exit.",
    )
    parser.add_argument(
        "--require-hmac-key",
        action="store_true",
        help=f"With --verify-only: fail when ${ATTESTATION_HMAC_KEY_ENV} is not set instead of checking an "
        f"unkeyed SHA-256 (also on with ${ATTESTATION_REQUIRE_HMAC_ENV}=1; the wave orchestrator always does).",
    )
    parser.add_argument(
        "--expected-model", type=str, default=None, help="With --verify-only: the model the attestation must name."
    )
    parser.add_argument(
        "--expected-hardware",
        type=str,
        default=None,
        help="With --verify-only: the hardware the attestation must name.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Stage 1 MoE Gate."""
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if args.verify_only:
        try:
            mode = load_stage1_selected_kl_mode(
                args.verify_only,
                require_metrics_provenance=True,
                expected_model=args.expected_model,
                expected_hardware=args.expected_hardware,
                require_hmac_key=True if args.require_hmac_key else None,
            )
            print(f"Stage 1 attestation verified: {args.verify_only} (selected_kl_mode={mode})")
            return 0
        except StageGateError as err:
            print(f"Error: {err}", file=sys.stderr)
            return 1

    if not args.metrics_json:
        print(
            "Error: Stage 1 gate refuses to sign without measured metrics: pass --metrics-json <evaluation output>.",
            file=sys.stderr,
        )
        return 2

    try:
        candidates, header, provenance = load_stage1_metrics(args.metrics_json)
        att = run_stage1_gate(
            model=_resolve(args.model, header.get("model"), DEFAULT_MODEL, "model"),
            hardware=_resolve(args.hardware, header.get("hardware"), DEFAULT_HARDWARE, "hardware"),
            output_path=args.output,
            candidates=candidates,
            metrics_provenance=provenance,
        )
        print(f"Stage 1 Gate PASSED: selected candidate '{att['selected_candidate']['candidate_id']}' "
              f"(selected_kl_mode={att['selected_kl_mode']})")
        if args.output:
            print(f"Attestation written to: {args.output}")
        return 0
    except StageGateError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
