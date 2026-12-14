"""Stage 2 K3.1 500-Step Production-Path Calibration Gate.

Verifies all 4 invariants across the configured N x 8 B200 cluster (production
24 x 8 = 192 GPUs) before Wave 1 can unlock:
0. Native Blackwell acceleration really ran: W4A8 forward (``w4a8_fwd_active``) and
   FP8/MXFP8 backward dX (``mxfp8_dx_active``; a BF16 dX needs the operator override).
1. Frozen backbone mixed-precision L27 dX cosine similarity >= 0.999
   (unless explicit operator override allow_bf16_dx_fallback=True is enabled).
2. Hyb1+3 M=256 router fit producing active_banks >= 64, load max/mean <= 2.5,
   and a deterministic 4x64 semantic wave partition table (wave_1..4 disjoint
   64-bank lists covering 0..255).
3. 7.43 GB pointer-swap zero-copy Teacher max |Delta_logit| == 0.0.
4. 500-step sustained run with zero OOM, recording measured tokens_per_sec,
   peak HBM GiB (<= 175 GiB), peak host cgroup RAM GiB (< 2.40 TiB),
   /tmp/data watermark, and projected 20-23 day schedule for 400B CPT + 4B OPD.

Generates and cryptographically signs stage2_attestation.json. The CLI reads every
measured value from the 500-step run's metrics JSON (``--metrics-json``; its path and
SHA-256 are signed in) and names the cluster from the real configuration
(e.g. ``24x8_B200_192GPU``); without that file nothing is signed.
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
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml

from yeto.prm_v6.cluster_preflight import DEFAULT_GPU_MODEL, EXPECTED_GPUS_PER_NODE, cluster_label
from yeto.prm_v6.stage1_moe_gate import (
    StageGateError,
    compute_attestation_signature,
    finite_float,
    read_metrics_json,
    require_bool,
    require_number,
    verify_metrics_provenance_file,
)

logger = logging.getLogger(__name__)

_GPU_MODEL_RE = re.compile(r"\b(GB\d{3}|[BHA]\d{3}|MI\d{3}[A-Z]?|L40S?|L4)\b", re.IGNORECASE)


def _normalize_gpu_type(raw: Any) -> str:
    """Canonical GPU model of a free-form name: ``"NVIDIA B200"`` / ``" b200 "`` -> ``"B200"``.

    Known model tokens (B200, B300, H100, H200, GB200, MI355X, ...) are extracted; anything
    else drops a leading vendor word and its spaces so it stays usable in a cluster label.
    """
    text = " ".join(str(raw or "").split())
    if not text:
        return ""
    m = _GPU_MODEL_RE.search(text)
    if m:
        return m.group(1).upper()
    for vendor in ("NVIDIA", "AMD"):
        if text.upper().startswith(vendor + " "):
            text = text[len(vendor) + 1:]
            break
    return text.replace(" ", "")


def generate_hyb13_wave_partition_table(
    bank_load_scores: Optional[Dict[int, float]] = None,
) -> Dict[str, List[int]]:
    """Generate a deterministic 4x64 wave partition table covering banks 0..255.

    If bank_load_scores are provided, assigns banks to waves in sorted load order
    or semantic clusters, ensuring each wave has exactly 64 unique banks.
    Default produces contiguous blocks: [0..63], [64..127], [128..191], [192..255].
    """
    if bank_load_scores is None:
        return {
            "wave_1": list(range(0, 64)),
            "wave_2": list(range(64, 128)),
            "wave_3": list(range(128, 192)),
            "wave_4": list(range(192, 256)),
        }

    # If scores are provided, sort banks by load and distribute deterministically
    sorted_banks = sorted(range(256), key=lambda b: bank_load_scores.get(b, 0.0), reverse=True)
    return {
        "wave_1": sorted(sorted_banks[0:64]),
        "wave_2": sorted(sorted_banks[64:128]),
        "wave_3": sorted(sorted_banks[128:192]),
        "wave_4": sorted(sorted_banks[192:256]),
    }


def validate_partition_table(partition_table: Dict[str, List[int]]) -> None:
    """Validate that the partition table forms a disjoint 4x64 partition of 0..255."""
    expected_waves = {"wave_1", "wave_2", "wave_3", "wave_4"}
    if set(partition_table.keys()) != expected_waves:
        raise StageGateError(
            f"Partition table keys must be {expected_waves}, got {set(partition_table.keys())}"
        )

    all_banks: List[int] = []
    seen: Set[int] = set()

    for wave_name in ["wave_1", "wave_2", "wave_3", "wave_4"]:
        banks = partition_table[wave_name]
        if len(banks) != 64:
            raise StageGateError(
                f"Partition {wave_name} must contain exactly 64 banks, got {len(banks)}"
            )
        for b in banks:
            if not (0 <= b < 256):
                raise StageGateError(f"Bank ID {b} in {wave_name} is out of bounds [0, 255]")
            if b in seen:
                raise StageGateError(f"Duplicate bank ID {b} detected in partition table")
            seen.add(b)
            all_banks.append(b)

    if seen != set(range(256)):
        missing = set(range(256)) - seen
        raise StageGateError(f"Partition table does not cover all 256 banks. Missing {len(missing)} banks.")


@dataclasses.dataclass(frozen=True)
class Stage2CalibrationInput:
    """Inputs and measured metrics from the Stage 2 calibration run.

    The field defaults serve in-process unit tests only: the CLI fills every measured
    field from the run's metrics JSON (:func:`load_stage2_metrics`) and never falls
    back to them.
    """

    # Invariant 1: Frozen backbone L27 dX cosine similarity
    l27_dx_cosine_sim: float
    allow_bf16_dx_fallback: bool = False
    used_bf16_dx_fallback: bool = False

    # Invariant 0: native Blackwell acceleration (None: not measured, in-process only)
    w4a8_fwd_active: Optional[bool] = None
    mxfp8_dx_active: Optional[bool] = None

    # Invariant 2: Hyb1+3 M=256 router fit
    active_banks: int = 256
    router_active_banks: Optional[int] = None
    router_load_max_mean_ratio: float = 1.80
    partition_table: Optional[Dict[str, List[int]]] = None

    # Invariant 3: Teacher pointer swap zero-copy logit consistency
    teacher_pointer_swap_max_delta_logit: float = 0.0

    # Invariant 4: 500-step sustained run and watermarks
    sustained_steps: int = 500
    oom_detected: bool = False
    measured_tokens_per_sec: float = 215_000.0
    peak_hbm_gib: float = 168.5
    peak_cgroup_ram_tib: float = 2.15
    tmp_data_watermark_gib: float = 1650.0

    # Projected corpus budgets
    cpt_tokens_total: float = 400e9
    opd_tokens_total: float = 4e9

    # Provenance fingerprints
    config_fingerprint: str = ""
    code_fingerprint: str = ""

    # Real cluster topology the run used (None: unspecified, in-process only)
    num_nodes: Optional[int] = None
    gpus_per_node: int = EXPECTED_GPUS_PER_NODE
    gpu_type: str = DEFAULT_GPU_MODEL

    @property
    def cluster_id(self) -> str:
        if self.num_nodes is None:
            return "unspecified"
        gpu_model = _normalize_gpu_type(self.gpu_type) or DEFAULT_GPU_MODEL
        return cluster_label(self.num_nodes, self.gpus_per_node, gpu_model)


class Stage2K31CalibrationGate:
    """Evaluates the 4 Stage 2 calibration invariants and signs stage2_attestation.json."""

    def __init__(
        self,
        min_l27_cosine_sim: float = 0.999,
        min_active_banks: int = 64,
        max_router_load_skew: float = 2.5,
        max_hbm_gib: float = 175.0,
        max_cgroup_ram_tib: float = 2.40,
        min_steps: int = 500,
    ) -> None:
        self.min_l27_cosine_sim = min_l27_cosine_sim
        self.min_active_banks = min_active_banks
        self.max_router_load_skew = max_router_load_skew
        self.max_hbm_gib = max_hbm_gib
        self.max_cgroup_ram_tib = max_cgroup_ram_tib
        self.min_steps = min_steps

    def verify_invariants(self, cal: Stage2CalibrationInput) -> Dict[str, Any]:
        """Verify all 4 invariants and calculate schedule projection."""
        invariant_reports: Dict[str, Any] = {}

        # 0. Native Blackwell acceleration: W4A8 forward always; MXFP8 dX unless overridden
        if cal.w4a8_fwd_active is False:
            raise StageGateError(
                "Stage 2 Invariant 0 failed: w4a8_fwd_active=False (the frozen MoE forward did not run "
                "the native W4A8 kernel)."
            )
        bf16_dx_by_kernel = cal.mxfp8_dx_active is False
        if bf16_dx_by_kernel and not cal.allow_bf16_dx_fallback:
            raise StageGateError(
                "Stage 2 Invariant 0 failed: mxfp8_dx_active=False (backward dX did not run FP8/MXFP8) "
                "and allow_bf16_dx_fallback=False."
            )
        invariant_reports["invariant_0_hardware_accel"] = {
            "passed": True,
            "w4a8_fwd_active": cal.w4a8_fwd_active,
            "mxfp8_dx_active": cal.mxfp8_dx_active,
            "measured": cal.w4a8_fwd_active is not None and cal.mxfp8_dx_active is not None,
        }

        # 1. Invariant 1: L27 dX cosine similarity >= 0.999
        inv1_passed = True
        inv1_note = "Cosine similarity meets threshold >= 0.999"
        if cal.l27_dx_cosine_sim < self.min_l27_cosine_sim:
            if cal.allow_bf16_dx_fallback:
                inv1_passed = True
                inv1_note = (
                    f"Cosine similarity {cal.l27_dx_cosine_sim:.5f} < {self.min_l27_cosine_sim:.5f}, "
                    f"but operator override allow_bf16_dx_fallback=True is active."
                )
            else:
                raise StageGateError(
                    f"Stage 2 Invariant 1 failed: Frozen backbone L27 dX cosine similarity "
                    f"{cal.l27_dx_cosine_sim:.5f} is below required {self.min_l27_cosine_sim:.5f} "
                    f"and allow_bf16_dx_fallback=False."
                )

        invariant_reports["invariant_1_l27_dx"] = {
            "passed": inv1_passed,
            "measured_cosine_sim": cal.l27_dx_cosine_sim,
            "threshold": self.min_l27_cosine_sim,
            "allow_bf16_dx_fallback": cal.allow_bf16_dx_fallback,
            "used_bf16_dx_fallback": cal.used_bf16_dx_fallback
            or bf16_dx_by_kernel
            or (cal.allow_bf16_dx_fallback and cal.l27_dx_cosine_sim < self.min_l27_cosine_sim),
            "note": inv1_note,
        }

        # 2. Invariant 2: Hyb1+3 M=256 router fit
        effective_active_banks = (
            cal.router_active_banks if cal.router_active_banks is not None else cal.active_banks
        )
        if effective_active_banks < self.min_active_banks:
            raise StageGateError(
                f"Stage 2 Invariant 2 failed: active banks {effective_active_banks} < {self.min_active_banks}"
            )
        if cal.router_load_max_mean_ratio > self.max_router_load_skew:
            raise StageGateError(
                f"Stage 2 Invariant 2 failed: router load max/mean {cal.router_load_max_mean_ratio:.3f} "
                f"> {self.max_router_load_skew:.1f}"
            )

        partition_table = cal.partition_table or generate_hyb13_wave_partition_table()
        validate_partition_table(partition_table)

        invariant_reports["invariant_2_router_fit"] = {
            "passed": True,
            "active_banks": effective_active_banks,
            "router_load_max_mean_ratio": cal.router_load_max_mean_ratio,
            "partition_table_valid": True,
            "waves_defined": list(partition_table.keys()),
        }

        # 3. Invariant 3: Zero-copy teacher max |Delta_logit| == 0.0
        if cal.teacher_pointer_swap_max_delta_logit != 0.0:
            raise StageGateError(
                f"Stage 2 Invariant 3 failed: 7.43 GB pointer-swap zero-copy Teacher max |Delta_logit| "
                f"{cal.teacher_pointer_swap_max_delta_logit} != 0.0"
            )

        invariant_reports["invariant_3_teacher_pointer_swap"] = {
            "passed": True,
            "max_delta_logit": cal.teacher_pointer_swap_max_delta_logit,
            "pointer_swap_size_gb": 7.43,
        }

        # 4. Invariant 4: 500-step sustained run, OOM, memory watermarks, and schedule
        if cal.sustained_steps < self.min_steps:
            raise StageGateError(
                f"Stage 2 Invariant 4 failed: sustained steps {cal.sustained_steps} < {self.min_steps}"
            )
        if cal.oom_detected:
            raise StageGateError("Stage 2 Invariant 4 failed: OOM detected during calibration run.")
        if cal.peak_hbm_gib > self.max_hbm_gib:
            raise StageGateError(
                f"Stage 2 Invariant 4 failed: peak HBM {cal.peak_hbm_gib:.2f} GiB > limit {self.max_hbm_gib:.1f} GiB"
            )
        if cal.peak_cgroup_ram_tib >= self.max_cgroup_ram_tib:
            raise StageGateError(
                f"Stage 2 Invariant 4 failed: peak cgroup RAM {cal.peak_cgroup_ram_tib:.2f} TiB "
                f">= limit {self.max_cgroup_ram_tib:.2f} TiB"
            )
        if cal.measured_tokens_per_sec <= 0.0:
            raise StageGateError("Stage 2 Invariant 4 failed: measured tokens_per_sec must be positive.")

        total_tokens = cal.cpt_tokens_total + cal.opd_tokens_total
        projected_total_seconds = total_tokens / cal.measured_tokens_per_sec
        projected_days = projected_total_seconds / 86400.0

        invariant_reports["invariant_4_sustained_benchmark"] = {
            "passed": True,
            "sustained_steps": cal.sustained_steps,
            "oom_detected": False,
            "measured_tokens_per_sec": cal.measured_tokens_per_sec,
            "peak_hbm_gib": cal.peak_hbm_gib,
            "peak_cgroup_ram_tib": cal.peak_cgroup_ram_tib,
            "tmp_data_watermark_gib": cal.tmp_data_watermark_gib,
            "total_tokens_budget": total_tokens,
            "projected_schedule_days": round(projected_days, 2),
            "projected_schedule_hours": round(projected_total_seconds / 3600.0, 2),
        }

        return {
            "invariants": invariant_reports,
            "partition_table": partition_table,
            "projected_days": projected_days,
        }

    def calibrate_and_attest(
        self,
        cal: Stage2CalibrationInput,
        output_path: Optional[str | Path] = None,
        secret_key: Optional[str] = None,
        metrics_provenance: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Verify calibration invariants and produce signed stage2_attestation.json."""
        verification = self.verify_invariants(cal)

        payload: Dict[str, Any] = {
            "stage": "stage2_k31_calibration",
            "status": "PASS",
            "cluster": cal.cluster_id,
            "cluster_topology": {
                "num_nodes": cal.num_nodes,
                "gpus_per_node": cal.gpus_per_node,
                "gpu_type": _normalize_gpu_type(cal.gpu_type) or DEFAULT_GPU_MODEL,
                "world_size": cal.num_nodes * cal.gpus_per_node if cal.num_nodes else None,
            },
            "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "config_fingerprint": cal.config_fingerprint,
            "code_fingerprint": cal.code_fingerprint,
            "invariants": verification["invariants"],
            "partition_table": verification["partition_table"],
            "schedule_projection": {
                "cpt_tokens_total": cal.cpt_tokens_total,
                "opd_tokens_total": cal.opd_tokens_total,
                "projected_days": round(verification["projected_days"], 2),
                "measured_tokens_per_sec": cal.measured_tokens_per_sec,
            },
        }
        if metrics_provenance is not None:
            payload["metrics_provenance"] = dict(metrics_provenance)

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
            logger.info("Stage 2 attestation written to %s", out_file)

        return attestation


def verify_stage2_attestation(
    attestation: Dict[str, Any] | str | Path,
    expected_config_fingerprint: Optional[str] = None,
    expected_code_fingerprint: Optional[str] = None,
    secret_key: Optional[str] = None,
    require_metrics_provenance: bool = False,
) -> bool:
    """Verify cryptographic integrity and all invariant checks in Stage 2 attestation.

    ``require_metrics_provenance`` also requires the signed metrics-file provenance,
    measured hardware-acceleration flags and a named cluster (a CLI-issued attestation).
    """
    if isinstance(attestation, (str, Path)):
        att_path = Path(attestation)
        if not att_path.exists():
            raise StageGateError(f"Stage 2 attestation file not found: {att_path}")
        with open(att_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = dict(attestation)

    if data.get("status") != "PASS" or data.get("stage") != "stage2_k31_calibration":
        raise StageGateError(f"Stage 2 attestation does not have status PASS: {data.get('status')}")

    stored_sig = data.get("attestation_sha256")
    if not stored_sig:
        raise StageGateError("Stage 2 attestation missing required signature.")

    payload = {k: v for k, v in data.items() if k != "attestation_sha256"}
    expected_sig = compute_attestation_signature(payload, secret_key=secret_key)
    if not hmac.compare_digest(stored_sig, expected_sig):
        raise StageGateError("Stage 2 attestation signature mismatch: content has been altered.")

    if expected_config_fingerprint is not None:
        actual_cfg = data.get("config_fingerprint", "")
        if actual_cfg != expected_config_fingerprint:
            raise StageGateError(
                f"Stage 2 attestation config fingerprint mismatch: expected {expected_config_fingerprint}, got {actual_cfg}"
            )

    if expected_code_fingerprint is not None:
        actual_code = data.get("code_fingerprint", "")
        if actual_code != expected_code_fingerprint:
            raise StageGateError(
                f"Stage 2 attestation code fingerprint mismatch: expected {expected_code_fingerprint}, got {actual_code}"
            )

    # Validate that partition table is present and valid
    partition_table = data.get("partition_table", {})
    validate_partition_table(partition_table)

    if require_metrics_provenance:
        prov = data.get("metrics_provenance") or {}
        if not prov.get("sha256") or not prov.get("path"):
            raise StageGateError(
                "Stage 2 attestation carries no measured-metrics provenance (not issued from --metrics-json)."
            )
        hw = data.get("invariants", {}).get("invariant_0_hardware_accel", {})
        if hw.get("w4a8_fwd_active") is not True or hw.get("mxfp8_dx_active") is None:
            raise StageGateError("Stage 2 attestation lacks measured w4a8_fwd_active / mxfp8_dx_active flags.")
        if data.get("cluster") in (None, "", "unspecified"):
            raise StageGateError("Stage 2 attestation names no cluster topology.")

    _recheck_stage2_invariants(data, require_measured_accel=require_metrics_provenance)
    if require_metrics_provenance:
        verify_metrics_provenance_file(data["metrics_provenance"], "Stage 2")

    return True


def _att_value(section: Dict[str, Any], key: str, where: str) -> float:
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise StageGateError(f"Stage 2 attestation {where}.{key} is missing or not a finite number ({value!r})")
    return float(value)


def _recheck_stage2_invariants(data: Dict[str, Any], *, require_measured_accel: bool) -> None:
    """Re-check every signed Stage 2 measurement against the gate's fixed limits.

    A hand-edited and re-signed attestation (plain SHA-256 needs no key) cannot carry a
    failing number past the gate: the limits are :class:`Stage2K31CalibrationGate`'s.
    """
    gate = Stage2K31CalibrationGate()
    inv = data.get("invariants")
    if not isinstance(inv, dict):
        raise StageGateError("Stage 2 attestation has no invariants record")

    def section(name: str) -> Dict[str, Any]:
        sec = inv.get(name)
        if not isinstance(sec, dict) or sec.get("passed") is not True:
            raise StageGateError(f"Stage 2 attestation invariant {name} is missing or not passed")
        return sec

    hw = section("invariant_0_hardware_accel")
    inv1 = section("invariant_1_l27_dx")
    allow_bf16 = inv1.get("allow_bf16_dx_fallback") is True
    if hw.get("w4a8_fwd_active") is False or (require_measured_accel and hw.get("w4a8_fwd_active") is not True):
        raise StageGateError("Stage 2 attestation: w4a8_fwd_active is not True (native W4A8 forward not proven)")
    if hw.get("mxfp8_dx_active") is False and not allow_bf16:
        raise StageGateError("Stage 2 attestation: mxfp8_dx_active=False without the BF16 dX operator override")
    cosine = _att_value(inv1, "measured_cosine_sim", "invariant_1_l27_dx")
    if cosine < gate.min_l27_cosine_sim and not allow_bf16:
        raise StageGateError(
            f"Stage 2 attestation: L27 dX cosine {cosine:.5f} < {gate.min_l27_cosine_sim} without the BF16 override"
        )

    inv2 = section("invariant_2_router_fit")
    banks = _att_value(inv2, "active_banks", "invariant_2_router_fit")
    if banks < gate.min_active_banks:
        raise StageGateError(f"Stage 2 attestation: router active banks {banks:.0f} < {gate.min_active_banks}")
    skew = _att_value(inv2, "router_load_max_mean_ratio", "invariant_2_router_fit")
    if skew > gate.max_router_load_skew:
        raise StageGateError(f"Stage 2 attestation: router load max/mean {skew:.3f} > {gate.max_router_load_skew}")

    inv3 = section("invariant_3_teacher_pointer_swap")
    delta = _att_value(inv3, "max_delta_logit", "invariant_3_teacher_pointer_swap")
    if delta != 0.0:
        raise StageGateError(f"Stage 2 attestation: teacher pointer-swap max |Delta_logit| {delta} != 0.0")

    inv4 = section("invariant_4_sustained_benchmark")
    where4 = "invariant_4_sustained_benchmark"
    if inv4.get("oom_detected") is not False:
        raise StageGateError("Stage 2 attestation: oom_detected is not False")
    steps = _att_value(inv4, "sustained_steps", where4)
    if steps < gate.min_steps:
        raise StageGateError(f"Stage 2 attestation: sustained steps {steps:.0f} < {gate.min_steps}")
    hbm = _att_value(inv4, "peak_hbm_gib", where4)
    if hbm > gate.max_hbm_gib:
        raise StageGateError(f"Stage 2 attestation: peak HBM {hbm:.2f} GiB > {gate.max_hbm_gib} GiB")
    ram = _att_value(inv4, "peak_cgroup_ram_tib", where4)
    if ram >= gate.max_cgroup_ram_tib:
        raise StageGateError(f"Stage 2 attestation: peak cgroup RAM {ram:.2f} TiB >= {gate.max_cgroup_ram_tib} TiB")
    if _att_value(inv4, "measured_tokens_per_sec", where4) <= 0.0:
        raise StageGateError("Stage 2 attestation: measured tokens_per_sec must be positive")


STAGE2_FLOAT_FIELDS = (
    "l27_dx_cosine_sim",
    "router_load_max_mean_ratio",
    "teacher_pointer_swap_max_delta_logit",
    "measured_tokens_per_sec",
    "peak_hbm_gib",
    "peak_cgroup_ram_tib",
    "tmp_data_watermark_gib",
)
STAGE2_INT_FIELDS = ("sustained_steps",)
STAGE2_BOOL_FIELDS = ("oom_detected", "w4a8_fwd_active", "mxfp8_dx_active")
DEFAULT_CPT_TOKENS = 400e9
DEFAULT_OPD_TOKENS = 4e9


def _require_int(rec: Dict[str, Any], key: str, where: str) -> int:
    value = require_number(rec, key, where)
    if not float(value).is_integer():
        raise StageGateError(f"{where}: field '{key}' must be an integer, got {value!r}")
    return int(value)


def _partition_of(rec: Dict[str, Any], where: str) -> Optional[Dict[str, List[int]]]:
    """The measured router fit's partition table, or one from its per-bank load scores."""
    table = rec.get("partition_table")
    if table is not None:
        if not isinstance(table, dict):
            raise StageGateError(f"{where}: 'partition_table' must be an object")
        try:
            return {str(k): [int(b) for b in v] for k, v in table.items()}
        except (TypeError, ValueError) as err:
            raise StageGateError(f"{where}: 'partition_table' has a non-integer bank id: {err}") from err
    scores = rec.get("bank_load_scores")
    if scores is not None:
        if not isinstance(scores, dict) or not scores:
            raise StageGateError(f"{where}: 'bank_load_scores' must be a non-empty object")
        try:
            loads = {int(k): finite_float(v, f"{where}: bank_load_scores[{k!r}]") for k, v in scores.items()}
        except (TypeError, ValueError) as err:
            raise StageGateError(f"{where}: 'bank_load_scores' is not {{bank_id: load}}: {err}") from err
        try:
            return generate_hyb13_wave_partition_table(loads)
        except (TypeError, ValueError) as err:
            raise StageGateError(f"{where}: 'bank_load_scores' is not {{bank_id: load}}: {err}") from err
    return None


def resolve_cluster_topology(
    *,
    cli: Dict[str, Any],
    config_cluster: Dict[str, Any],
    measured_cluster: Dict[str, Any],
) -> Dict[str, Any]:
    """``{num_nodes, gpus_per_node, gpu_type}``: CLI > plan config > metrics file.

    The metrics file's own cluster (where the 500-step run really ran) must agree with
    the resolved one; ``num_nodes`` must come from somewhere (never guessed).
    """
    keys = {"num_nodes": ("num_nodes",), "gpus_per_node": ("gpus_per_node",), "gpu_type": ("gpu_type", "gpu_model")}

    def pick(src: Dict[str, Any], names: Tuple[str, ...]) -> Any:
        for n in names:
            if src.get(n) is not None:
                return src[n]
        return None

    out: Dict[str, Any] = {}
    for key, names in keys.items():
        value = pick(cli, names)
        if value is None:
            value = pick(config_cluster, names)
        measured = pick(measured_cluster, names)
        if key == "gpu_type":
            value = _normalize_gpu_type(value) or None
            measured = _normalize_gpu_type(measured) or None
        if value is None:
            value = measured
        elif measured is not None and str(measured) != str(value):
            raise StageGateError(
                f"Stage 2 metrics were measured on {key}={measured!r} but the configured cluster has "
                f"{key}={value!r}: calibrate on the cluster the waves will run on."
            )
        out[key] = value
    if out["num_nodes"] is None:
        raise StageGateError(
            "Stage 2 cannot name the cluster: give --num-nodes, a --config with cluster.num_nodes, "
            "or cluster.num_nodes in the metrics JSON."
        )
    try:
        out["num_nodes"] = int(out["num_nodes"])
        out["gpus_per_node"] = int(out["gpus_per_node"] or EXPECTED_GPUS_PER_NODE)
    except (TypeError, ValueError) as err:
        raise StageGateError(f"Stage 2 cluster topology is not numeric: {err}") from err
    out["gpu_type"] = _normalize_gpu_type(out["gpu_type"]) or DEFAULT_GPU_MODEL
    if out["num_nodes"] < 1 or out["gpus_per_node"] < 1:
        raise StageGateError(f"Stage 2 cluster topology must be positive: {out}")
    return out


def load_stage2_metrics(
    path: str | Path,
    *,
    allow_bf16_dx_fallback: bool = False,
    cli_cluster: Optional[Dict[str, Any]] = None,
    config_cluster: Optional[Dict[str, Any]] = None,
    cpt_tokens_total: float = DEFAULT_CPT_TOKENS,
    opd_tokens_total: float = DEFAULT_OPD_TOKENS,
    config_fingerprint: str = "",
) -> Tuple[Stage2CalibrationInput, Dict[str, Any]]:
    """``(calibration input, provenance)`` of the 500-step run's measured metrics JSON.

    Every invariant's measured field is required (no default fills a gap):
    ``l27_dx_cosine_sim``, ``router_active_banks`` (or ``active_banks``),
    ``router_load_max_mean_ratio``, ``teacher_pointer_swap_max_delta_logit``,
    ``sustained_steps``, ``oom_detected``, ``measured_tokens_per_sec``, ``peak_hbm_gib``,
    ``peak_cgroup_ram_tib``, ``tmp_data_watermark_gib``, ``w4a8_fwd_active``,
    ``mxfp8_dx_active``. Optional: ``used_bf16_dx_fallback``, ``partition_table`` or
    ``bank_load_scores``, ``cluster`` {num_nodes, gpus_per_node, gpu_type},
    ``code_fingerprint``. The fields may sit at the top level or under ``metrics``.
    """
    doc, provenance = read_metrics_json(path)
    if not isinstance(doc, dict):
        raise StageGateError(f"Stage 2 metrics {path}: must be a JSON object")
    rec = doc.get("metrics") if isinstance(doc.get("metrics"), dict) else doc
    where = f"Stage 2 metrics {path}"

    floats = {k: require_number(rec, k, where) for k in STAGE2_FLOAT_FIELDS}
    ints = {k: _require_int(rec, k, where) for k in STAGE2_INT_FIELDS}
    bools = {k: require_bool(rec, k, where) for k in STAGE2_BOOL_FIELDS}
    bank_key = "router_active_banks" if "router_active_banks" in rec else "active_banks"
    active_banks = _require_int(rec, bank_key, where)
    used_fallback = require_bool(rec, "used_bf16_dx_fallback", where) if "used_bf16_dx_fallback" in rec else False

    measured_cluster = doc.get("cluster") if isinstance(doc.get("cluster"), dict) else {}
    if not measured_cluster and isinstance(rec.get("cluster"), dict):
        measured_cluster = rec["cluster"]
    topo = resolve_cluster_topology(
        cli=cli_cluster or {}, config_cluster=config_cluster or {}, measured_cluster=measured_cluster
    )
    code_fp = doc.get("code_fingerprint", rec.get("code_fingerprint", ""))

    cal = Stage2CalibrationInput(
        allow_bf16_dx_fallback=allow_bf16_dx_fallback,
        used_bf16_dx_fallback=used_fallback,
        active_banks=active_banks,
        router_active_banks=active_banks,
        partition_table=_partition_of(rec, where),
        cpt_tokens_total=cpt_tokens_total,
        opd_tokens_total=opd_tokens_total,
        config_fingerprint=config_fingerprint,
        code_fingerprint=str(code_fp or ""),
        **floats,
        **ints,
        **bools,
        **topo,
    )
    return cal, provenance


def build_cli_parser() -> argparse.ArgumentParser:
    """Build command-line parser for Stage 2 Calibration Gate."""
    from yeto.exact_argparse import ExactArgumentParser

    parser = ExactArgumentParser(
        description=(
            "Stage 2 K3.1 500-step calibration gate: verify the run's measured metrics "
            "(--metrics-json) on the configured N x 8 B200 cluster and sign the attestation."
        )
    )
    parser.add_argument(
        "--metrics-json",
        type=str,
        default=None,
        metavar="PATH",
        help="Measured 500-step calibration output JSON (required to sign).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Wave plan YAML (cluster.num_nodes / gpus_per_node / gpu_type, schedule token budgets).",
    )
    parser.add_argument("--num-nodes", type=int, default=None, help="Cluster nodes (overrides --config).")
    parser.add_argument("--gpus-per-node", type=int, default=None, help="GPUs per node (overrides --config).")
    parser.add_argument("--gpu-type", type=str, default=None, help="GPU model, e.g. B200 (overrides --config).")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to write the cryptographic attestation JSON file.",
    )
    parser.add_argument(
        "--allow-bf16-dx-fallback",
        action="store_true",
        help="Operator override: accept a BF16 backward dX (mxfp8_dx_active=False or cosine < 0.999).",
    )
    parser.add_argument(
        "--verify-only",
        type=str,
        default=None,
        metavar="PATH",
        help="Verify signature, invariants and metrics provenance of an existing attestation JSON and exit.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Stage 2 Calibration Gate."""
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if args.verify_only:
        try:
            verify_stage2_attestation(args.verify_only, require_metrics_provenance=True)
            print(f"Stage 2 attestation verified: {args.verify_only}")
            return 0
        except StageGateError as err:
            print(f"Error: {err}", file=sys.stderr)
            return 1

    if not args.metrics_json:
        print(
            "Error: Stage 2 gate refuses to sign without the real 500-step calibration metrics: "
            "pass --metrics-json <calibration output>.",
            file=sys.stderr,
        )
        return 2

    cpt_tokens, opd_tokens = DEFAULT_CPT_TOKENS, DEFAULT_OPD_TOKENS
    config_fingerprint = ""
    config_cluster: Dict[str, Any] = {}
    if args.config:
        cfg_path = Path(args.config)
        if not cfg_path.is_file():
            print(f"Error: wave plan config not found: {cfg_path}", file=sys.stderr)
            return 1
        cfg_data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        sched = cfg_data.get("schedule", {}) or {}
        try:
            cpt_tokens = finite_float(sched.get("total_reserved_cpt_tokens", DEFAULT_CPT_TOKENS),
                                      f"{cfg_path} schedule.total_reserved_cpt_tokens")
            opd_tokens = finite_float(sched.get("total_reserved_opd_tokens", DEFAULT_OPD_TOKENS),
                                      f"{cfg_path} schedule.total_reserved_opd_tokens")
        except StageGateError as err:
            print(f"Error: {err}", file=sys.stderr)
            return 1
        config_cluster = cfg_data.get("cluster", {}) or {}
        config_fingerprint = hashlib.sha256(cfg_path.read_bytes()).hexdigest()

    try:
        cal_input, provenance = load_stage2_metrics(
            args.metrics_json,
            allow_bf16_dx_fallback=args.allow_bf16_dx_fallback,
            cli_cluster={"num_nodes": args.num_nodes, "gpus_per_node": args.gpus_per_node,
                         "gpu_type": args.gpu_type},
            config_cluster=config_cluster,
            cpt_tokens_total=cpt_tokens,
            opd_tokens_total=opd_tokens,
            config_fingerprint=config_fingerprint,
        )
        gate = Stage2K31CalibrationGate()
        att = gate.calibrate_and_attest(cal_input, output_path=args.output, metrics_provenance=provenance)
        proj_days = att["schedule_projection"]["projected_days"]
        print(
            f"Stage 2 Calibration PASSED on {att['cluster']}: invariants verified, "
            f"projected schedule: {proj_days:.1f} days"
        )
        if args.output:
            print(f"Attestation written to: {args.output}")
        return 0
    except StageGateError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
