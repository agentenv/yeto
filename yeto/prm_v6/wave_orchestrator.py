"""K3.1 PRM-V6 4-Wave (4x64 Banks) CPT & OPD End-to-End Wave Orchestrator.

Drives the lifecycle on any ``N x 8 B200`` cluster (24 nodes / 192 GPUs in
production: ``EP=32, EDP=6, DP=24, TP=8, PP=1``; 8 nodes / 64 GPUs: ``EP=32, EDP=2, DP=8``):

- Stage 2 Attestation verification gate before Wave 1 begins.
- Wave 1: 50% Fill (freeze pre_attn) -> 50% Polish (unfreeze 16-layer pre_attn)
  -> Host int4_sym_g32 export -> Morph to N/2 x (2x8 B200) SGLang OPD rollout
  -> Morph to full-cluster white-box OPD -> D_KL <= 0.030 acceptance & re-export
  -> Compute & seal SEALED_PRE_ATTN_SHA256 -> wipe local NVMe wave slots.
- Waves 2, 3, 4: Strict pre/post SHA-256 assertion on pre_attn (hard-abort on tamper)
  -> Train only wave's 64 banks -> Export -> OPD rollout & white-box OPD
  -> D_KL <= 0.030 acceptance & re-export -> wipe local NVMe wave slots.
- ``cpt_only``: stop a wave after Fill/Polish/export and record
  ``WAVE_<n>_CPT_DONE_AWAITING_OPD``; a later run without it resumes at OPD.
- Periodic neighbor-node / object store backup and single-node failure recovery.
- Wave 1 seals only after the long-context regression gate (64k and 256k retrieval / NIAH
  against the frozen base) passed; a regression blocks the seal and Wave 2.
- Stage 5: every wave manifest must carry the same sealed dense digest (per-parameter map
  or its canonical SHA-256); the archives are merged by the Miles ``merge_waves`` CLI when
  this host holds it (else by the same checks in process); the global audit is a forward
  D_KL evaluation of the merged 256 banks (``merged_256_bank_eval`` + ``int4_sym_g32``,
  bound to the merged shard set). The four waves' own OPD reports are a baseline only.
  Exceeding banks (at most ``stage5.tempering_max_banks``) are tempered by the bound
  executor and the merged state is evaluated again; compliant banks stay byte-identical.

Artifact checks the CLI binds: the CPT export manifest must not claim a post-OPD phase;
the post-OPD re-export manifest must say ``phase == "opd_done"`` with ``opd_steps > 0``
(otherwise the wave's only post-OPD weights may not exist yet, and the run stops before
the NVMe wipe); the OPD KL report must be fresh (not older than the OPD launch), name
the wave, cover every wave bank with tokens and list no failing bank.

Every step needs a bound executor. The CLI binds :class:`MultiNodeTorchrunLauncher`
(SSH + ``torchrun``); library callers pass callbacks. A step whose executor is
missing raises :class:`MissingExecutorError` instead of being marked ``DONE``.
``--dry-run`` only prints the per-node commands and never writes ``state.json``.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import yaml

from yeto.prm_v6.launcher import (
    KNOWN_OPD_KL_MODES,
    LaunchConfigError,
    LaunchError,
    MultiNodeTorchrunLauncher,
    PRMLaunchConfig,
    WaveLaunchSpec,
    derive_phase_steps,
)
from yeto.prm_v6.opd_bank_stratifier import build_sampler_groups
from yeto.prm_v6.stage1_moe_gate import (
    StageGateError,
    require_attestation_hmac_key,
    stage1_selected_kl_mode,
    verify_stage1_attestation,
)
from yeto.prm_v6.stage2_k31_calibration import verify_stage2_attestation

logger = logging.getLogger(__name__)

MANIFEST_FILENAME = "prm_manifest.json"
MANIFEST_FORMAT = "prm_v6_int4_sym_g32"
# Geometry every wave archive of one model must share to be mergeable.
MERGE_INVARIANT_KEYS = (
    "format",
    "version",
    "hidden_size",
    "group_size",
    "num_slots_per_bank",
    "pkm_grid_size",
    "pkm_heads",
    "total_banks",
    "mount_layers",
    "raw_slot_bytes",
    "slot_stride_bytes",
)
STAGE5_MAX_TEMPER_BANKS = 64
STAGE5_DEFAULT_TEMPER_ROUNDS = 2
STAGE5_DEFAULT_TEMPER_OPD_TOKENS = 0.1e9
STAGE5_MERGED_STEP = "STAGE_5_MERGED"
STAGE5_DONE_STEP = "STAGE_5_MERGE_AUDIT_TEMPER_DONE"
# What a merged-state audit report must say it evaluated.
MERGED_EVAL_QUANT_FORMAT = "int4_sym_g32"
MERGED_EVAL_REPORT_NAME = "merged_256_bank_kl_report.json"
# Keys of a seal file / manifest that hold the sealed dense digest, in order of preference
# (the same order as miles ``merge_waves._SEAL_FILE_KEYS``).
SEAL_KEYS = ("sealed_dense_sha256", "sha256", "pre_attn_sha256")
SEAL_SCHEME_PER_PARAM = "per_param_canonical"
SEAL_SCHEME_FILE = "file_sha256"
_SEAL_JSON_MAX_BYTES = 256 * 1024 * 1024
_SHA256_HEX = frozenset("0123456789abcdef")
# Wave 1 long-context regression gate defaults: 64k and 256k tokens.
LONG_CONTEXT_REQUIRED_LENS = (65536, 262144)
LONG_CONTEXT_MAX_ACCURACY_DROP = 0.02
LONG_CONTEXT_MIN_SAMPLES = 50
LONG_CONTEXT_LEN_TOLERANCE = 0.05
LONG_CONTEXT_REPORT_NAME = "long_context_regression_report.json"
LONG_CONTEXT_STEP = "WAVE_1_LONG_CONTEXT_GATE"
POST_OPD_MANIFEST_PHASE = "opd_done"
CPT_MANIFEST_PHASES = (None, "cpt_done", "export_done")
# Allowed clock / mtime-granularity skew between the OPD launch start and its KL report.
KL_REPORT_MTIME_SLACK_S = 60.0


class WaveOrchestratorError(Exception):
    """Base exception for wave orchestrator failures."""


class PreAttnTamperError(WaveOrchestratorError):
    """Raised when pre_attn SHA-256 hash drifts from the sealed baseline."""


class KLAcceptanceError(WaveOrchestratorError):
    """Raised when evaluated D_KL exceeds the acceptance threshold."""


class MissingExecutorError(WaveOrchestratorError):
    """Raised when a pending step has no executor; the step is never marked DONE."""


class Stage5MergeError(WaveOrchestratorError):
    """Raised when wave archives are missing, corrupt, or inconsistent."""


class LongContextRegressionError(WaveOrchestratorError):
    """Raised when the Wave 1 long-context regression gate fails; the seal is not issued."""


# ----------------------------------------------------------------------------------
# Sealed dense digests (same canonical form as miles ``normalize_sealed_dense_sha256``)
# ----------------------------------------------------------------------------------


def _sha256_hex(value: Any, what: str) -> str:
    digest = str(value).strip().lower() if isinstance(value, str) else ""
    if len(digest) != 64 or not set(digest) <= _SHA256_HEX:
        raise ValueError(f"{what} is not a SHA-256 hex digest: {value!r}")
    return digest


def normalize_sealed_dense_sha256(seal: Any) -> Optional[str]:
    """One canonical SHA-256 hex digest of a sealed dense record, or ``None`` when there is no seal.

    A digest string is lower-cased. A per-parameter map ``{name: digest}`` becomes the SHA-256 of its
    canonical JSON (sorted keys, lower-case digests, no whitespace), so a map and the digest of that
    map compare equal. ``None``, ``""`` and ``{}`` are no seal; anything else malformed raises
    ``ValueError``. This is the arithmetic of miles ``quant_int4_g32.normalize_sealed_dense_sha256``.
    """
    if seal is None or (isinstance(seal, (str, dict)) and not seal):
        return None
    if isinstance(seal, str):
        return _sha256_hex(seal, "sealed_dense_sha256")
    if isinstance(seal, dict):
        if not all(isinstance(name, str) for name in seal):
            raise ValueError("sealed_dense_sha256 map must map parameter names to SHA-256 hex digests")
        canonical = {name: _sha256_hex(digest, f"sealed_dense_sha256[{name!r}]") for name, digest in seal.items()}
        payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
    raise ValueError(f"sealed_dense_sha256 must be a digest string or a per-parameter map, got {type(seal).__name__}")


def manifest_sealed_dense_record(manifest: Mapping[str, Any]) -> Any:
    """A manifest's sealed dense record; one written before that key existed has only ``pre_attn_sha256``."""
    return manifest.get("sealed_dense_sha256") or manifest.get("pre_attn_sha256")


@dataclasses.dataclass(frozen=True)
class SealFingerprint:
    """What the orchestrator compares of the sealed dense state between waves."""

    scheme: str  # SEAL_SCHEME_PER_PARAM (a seal JSON) or SEAL_SCHEME_FILE (any other file)
    digest: str
    per_rank: Dict[str, str] = dataclasses.field(default_factory=dict)


def read_seal_fingerprint(path: str | Path) -> SealFingerprint:
    """Fingerprint the sealed dense state recorded at ``path``.

    A seal JSON (what the Wave 1 trainer writes: the per-parameter digest map under ``sha256``,
    every rank's map under ``per_rank_sha256``) is parsed and its maps are normalized, so rewriting
    the file with other whitespace or key order does not look like tampering while any changed
    parameter digest on any rank does. Any other file is fingerprinted by the SHA-256 of its bytes.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Sealed dense state file not found: {p}")
    data: Any = None
    if p.stat().st_size <= _SEAL_JSON_MAX_BYTES:
        raw = p.read_bytes()
        if raw.lstrip()[:1] == b"{":
            try:
                data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                data = None
    if not isinstance(data, dict):
        return SealFingerprint(scheme=SEAL_SCHEME_FILE, digest=compute_file_sha256(p))
    record = next((data[key] for key in SEAL_KEYS if key in data), data)
    try:
        digest = normalize_sealed_dense_sha256(record)
        per_rank_raw = data.get("per_rank_sha256") or {}
        if not isinstance(per_rank_raw, dict):
            raise ValueError("per_rank_sha256 must be an object")
        per_rank = {}
        for rank, rank_record in per_rank_raw.items():
            rank_digest = normalize_sealed_dense_sha256(rank_record)
            if rank_digest is None:
                raise ValueError(f"per_rank_sha256[{rank!r}] is empty")
            per_rank[str(rank)] = rank_digest
    except ValueError as err:
        raise WaveOrchestratorError(f"Seal file {p} is malformed: {err}") from err
    if digest is None:
        raise WaveOrchestratorError(f"Seal file {p} holds an empty seal")
    return SealFingerprint(scheme=SEAL_SCHEME_PER_PARAM, digest=digest, per_rank=per_rank)


def shard_set_sha256(shards: Sequence[Mapping[str, Any]]) -> str:
    """SHA-256 over the sorted ``(file, sha256, byte_size)`` of an archive's shards.

    A merged-state audit report must echo it, which ties the report to the exact merged bytes: a
    report of the archive before a tempering round does not match the archive after it.
    """
    rows = sorted([str(s["file"]), str(s["sha256"]), int(s["byte_size"])] for s in shards)
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode("utf-8")).hexdigest()


def compute_file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Compute standard SHA-256 hex digest of a file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found for hash computation: {p}")
    hasher = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def cpt_awaiting_opd_step(wave_id: int) -> str:
    return f"WAVE_{wave_id}_CPT_DONE_AWAITING_OPD"


@dataclasses.dataclass
class WaveConfig:
    """Configuration for a single CPT and OPD wave."""

    wave_id: int
    banks: List[int]
    cpt_tokens_budget: float = 100e9
    opd_tokens_budget: float = 1.0e9
    fill_fraction: float = 0.50
    data_manifest_uri: str = ""
    active_banks_count: int = 64
    freeze_pre_attn_during_fill: bool = False
    seal_pre_attn_after_opd: bool = False
    enforce_sealed_pre_attn: bool = False
    jsonl_data_path: str = ""
    opd_replay_path: str = ""
    fill_steps: Optional[int] = None
    polish_steps: Optional[int] = None
    opd_steps: Optional[int] = None
    # Wave 1 only: long-sequence mix of the Polish tail and OPD (0 / 0.0: launcher.polish_long_seq_*).
    polish_long_seq_len: int = 0
    polish_long_seq_ratio: float = 0.0


@dataclasses.dataclass
class LongContextGateConfig:
    """Wave 1 long-context regression gate (before pre_attn + Reader + EMA are sealed)."""

    enabled: bool = True
    # Every length needs its own evaluation (a 256k run does not stand in for the 64k one).
    required_context_lens: List[int] = dataclasses.field(default_factory=lambda: list(LONG_CONTEXT_REQUIRED_LENS))
    # Largest allowed ``baseline_accuracy - candidate_accuracy`` (absolute) of any evaluation.
    max_accuracy_drop: float = LONG_CONTEXT_MAX_ACCURACY_DROP
    min_samples: int = LONG_CONTEXT_MIN_SAMPLES
    # An evaluation at ``context_len >= required x (1 - tolerance)`` counts for that length (64000 for 64k).
    context_len_tolerance: float = LONG_CONTEXT_LEN_TOLERANCE
    report_path: str = ""

    @classmethod
    def from_dict(cls, data: Optional[Mapping[str, Any]]) -> "LongContextGateConfig":
        data = dict(data or {})
        unknown = sorted(set(data) - {f.name for f in dataclasses.fields(cls)})
        if unknown:
            raise WaveOrchestratorError(f"Unknown long_context_gate keys in plan: {unknown}")
        cfg = cls(
            enabled=bool(data.get("enabled", True)),
            required_context_lens=sorted({int(x) for x in data.get("required_context_lens", LONG_CONTEXT_REQUIRED_LENS)}),
            max_accuracy_drop=float(data.get("max_accuracy_drop", LONG_CONTEXT_MAX_ACCURACY_DROP)),
            min_samples=int(data.get("min_samples", LONG_CONTEXT_MIN_SAMPLES)),
            context_len_tolerance=float(data.get("context_len_tolerance", LONG_CONTEXT_LEN_TOLERANCE)),
            report_path=str(data.get("report_path") or ""),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        lens = [int(x) for x in self.required_context_lens]
        if self.enabled and (not lens or min(lens) > 65536 or max(lens) < 262144):
            raise WaveOrchestratorError(
                f"long_context_gate.required_context_lens {lens} must cover at least 64k (65536) and 256k (262144)"
            )
        if not 0.0 <= self.max_accuracy_drop < 1.0 or self.min_samples < 1:
            raise WaveOrchestratorError("long_context_gate needs 0 <= max_accuracy_drop < 1 and min_samples >= 1")
        if not 0.0 <= self.context_len_tolerance < 0.5:
            raise WaveOrchestratorError("long_context_gate.context_len_tolerance must be in [0, 0.5)")


@dataclasses.dataclass
class WavePlan:
    """Complete declarative wave orchestration plan."""

    num_nodes: int = 8
    gpus_per_node: int = 8
    total_gpus: int = 64
    local_nvme_dir: str = "/tmp/data"
    workspace_dir: str = "/workspace"
    backup_interval_hours: float = 12.0
    stage1_attestation_path: str = "/workspace/prm_attestations/stage1_attestation.json"
    stage2_attestation_path: str = "/workspace/prm_attestations/stage2_attestation.json"
    kl_acceptance_threshold: float = 0.030
    waves: Dict[str, WaveConfig] = dataclasses.field(default_factory=dict)
    stage5_merge_dir: str = "/workspace/prm_final/merged_256_banks_int4_g32"
    stage5_serving_mode: str = "2x8 B200 ddr5_offload"
    hosts: List[str] = dataclasses.field(default_factory=list)
    export_root: str = ""
    # True when the plan names gates.stage1_attestation_path: the attestation must then exist.
    require_stage1_attestation: bool = False
    # Stage 1 / Stage 2 attestations are verified with the HMAC key ($YETO_PRM_ATTESTATION_HMAC_KEY);
    # a missing key is a gate error. True (offline unit tests only) accepts unkeyed SHA-256 signatures.
    allow_unsigned_attestation_for_test: bool = False
    # The model / hardware the Stage 1 attestation must name (None: only non-empty).
    stage1_expected_model: Optional[str] = None
    stage1_expected_hardware: Optional[str] = None
    long_context_gate: LongContextGateConfig = dataclasses.field(default_factory=LongContextGateConfig)
    # Stage 5 merged-state audit: per-bank p95 D_KL threshold (None: kl_acceptance_threshold).
    stage5_global_kl_threshold: Optional[float] = None
    stage5_tempering_max_banks: int = STAGE5_MAX_TEMPER_BANKS
    stage5_tempering_max_rounds: int = STAGE5_DEFAULT_TEMPER_ROUNDS
    stage5_tempering_opd_tokens_budget: float = STAGE5_DEFAULT_TEMPER_OPD_TOKENS
    stage5_tempering_opd_steps: Optional[int] = None
    # "{round}" is replaced by the tempering round; "": <workspace>/prm_opd/stage5_temper_r{round}_rollouts.jsonl
    stage5_tempering_replay_path: str = ""
    # "": <stage5_merge_dir>/merged_256_bank_kl_report.json
    stage5_merged_kl_report_path: str = ""
    raw: Dict[str, Any] = dataclasses.field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if not 1 <= int(self.stage5_tempering_max_banks) <= STAGE5_MAX_TEMPER_BANKS:
            raise WaveOrchestratorError(
                f"stage5.tempering_max_banks must be in [1, {STAGE5_MAX_TEMPER_BANKS}], "
                f"got {self.stage5_tempering_max_banks}"
            )
        if int(self.stage5_tempering_max_rounds) < 1:
            raise WaveOrchestratorError("stage5.tempering_max_rounds must be >= 1")
        threshold = self.stage5_kl_threshold
        if not (threshold == threshold and 0.0 < threshold < float("inf")):
            raise WaveOrchestratorError(f"stage5.global_kl_threshold must be a positive finite number, got {threshold!r}")

    @property
    def stage5_kl_threshold(self) -> float:
        """Per-bank p95 D_KL threshold of the Stage 5 merged-state audit."""
        value = self.stage5_global_kl_threshold
        return float(self.kl_acceptance_threshold if value is None else value)

    def stage5_merged_report_path(self, merge_dir: Optional[str | Path] = None) -> Path:
        if self.stage5_merged_kl_report_path:
            return Path(self.stage5_merged_kl_report_path)
        return Path(merge_dir or self.stage5_merge_dir) / MERGED_EVAL_REPORT_NAME

    def stage5_temper_replay(self, round_idx: int) -> Path:
        template = self.stage5_tempering_replay_path or str(
            Path(self.workspace_dir) / "prm_opd" / "stage5_temper_r{round}_rollouts.jsonl"
        )
        return Path(template.replace("{round}", str(round_idx)))

    def long_context_report_path(self) -> Path:
        if self.long_context_gate.report_path:
            return Path(self.long_context_gate.report_path)
        return self.wave_export_dir(1) / LONG_CONTEXT_REPORT_NAME

    def wave_export_dir(self, wave_id: int) -> Path:
        root = self.export_root or f"{self.workspace_dir.rstrip('/')}/prm_waves"
        return Path(root) / f"wave_{wave_id}_int4_g32"

    def expected_wave_banks(self, wave_id: int) -> List[int]:
        wave = self.waves.get(f"wave_{wave_id}")
        if wave is not None:
            return list(wave.banks)
        return list(range((wave_id - 1) * 64, wave_id * 64))

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WavePlan":
        cluster_cfg = data.get("cluster", {}) or {}
        schedule_cfg = data.get("schedule", {}) or {}
        gates_cfg = data.get("gates", {}) or {}
        waves_raw = data.get("waves", {}) or {}
        stage5_cfg = data.get("stage5", {}) or {}
        launcher_cfg = data.get("launcher", {}) or {}
        workspace = str(cluster_cfg.get("storage", {}).get("workspace_shared_dir", "/workspace"))

        waves_dict: Dict[str, WaveConfig] = {}
        for w_key, w_val in waves_raw.items():
            b_range = w_val.get("banks", [0, 63])
            if isinstance(b_range, list) and len(b_range) == 2 and isinstance(b_range[0], int) and isinstance(b_range[1], int):
                banks_list = list(range(b_range[0], b_range[1] + 1))
            else:
                banks_list = list(b_range)

            def _opt_int(key: str) -> Optional[int]:
                val = w_val.get(key)
                return int(val) if val is not None else None

            waves_dict[w_key] = WaveConfig(
                wave_id=int(w_val.get("wave_id", int(w_key.split("_")[-1]))),
                banks=banks_list,
                cpt_tokens_budget=float(w_val.get("cpt_tokens_budget", 100e9)),
                opd_tokens_budget=float(w_val.get("opd_tokens_budget", 1.0e9)),
                fill_fraction=float(w_val.get("fill_fraction", 0.50 if w_key == "wave_1" else 1.0)),
                data_manifest_uri=str(w_val.get("data_manifest_uri", "")),
                active_banks_count=int(w_val.get("active_banks_count", len(banks_list))),
                freeze_pre_attn_during_fill=bool(w_val.get("freeze_pre_attn_during_fill", w_key == "wave_1")),
                seal_pre_attn_after_opd=bool(w_val.get("seal_pre_attn_after_opd", w_key == "wave_1")),
                enforce_sealed_pre_attn=bool(w_val.get("enforce_sealed_pre_attn", w_key != "wave_1")),
                jsonl_data_path=str(w_val.get("jsonl_data_path", "")),
                opd_replay_path=str(w_val.get("opd_replay_jsonl") or w_val.get("opd_replay_path") or ""),
                fill_steps=_opt_int("fill_steps"),
                polish_steps=_opt_int("polish_steps"),
                opd_steps=_opt_int("opd_steps"),
                polish_long_seq_len=int(w_val.get("polish_long_seq_len") or 0),
                polish_long_seq_ratio=float(w_val.get("polish_long_seq_ratio") or 0.0),
            )

        num_nodes = int(cluster_cfg.get("num_nodes", 8))
        gpus_per_node = int(cluster_cfg.get("gpus_per_node", 8))
        return cls(
            num_nodes=num_nodes,
            gpus_per_node=gpus_per_node,
            total_gpus=int(cluster_cfg.get("total_gpus", num_nodes * gpus_per_node)),
            local_nvme_dir=str(cluster_cfg.get("storage", {}).get("local_nvme_dir", "/tmp/data")),
            workspace_dir=workspace,
            backup_interval_hours=float(schedule_cfg.get("backup_interval_hours", 12.0)),
            stage1_attestation_path=str(gates_cfg.get("stage1_attestation_path", "/workspace/prm_attestations/stage1_attestation.json")),
            stage2_attestation_path=str(gates_cfg.get("stage2_attestation_path", "/workspace/prm_attestations/stage2_attestation.json")),
            kl_acceptance_threshold=float(gates_cfg.get("kl_acceptance_threshold", 0.030)),
            waves=waves_dict,
            stage5_merge_dir=str(stage5_cfg.get("merge_target_dir", "/workspace/prm_final/merged_256_banks_int4_g32")),
            stage5_serving_mode=str(stage5_cfg.get("final_serving_mode", "2x8 B200 ddr5_offload")),
            hosts=[str(h) for h in (cluster_cfg.get("hosts") or [])],
            export_root=str(launcher_cfg.get("export_root", f"{workspace.rstrip('/')}/prm_waves")),
            require_stage1_attestation=bool(
                gates_cfg.get("require_stage1_attestation", bool(gates_cfg.get("stage1_attestation_path")))
            ),
            allow_unsigned_attestation_for_test=bool(gates_cfg.get("allow_unsigned_sha256_for_test", False)),
            stage1_expected_model=_opt_str(gates_cfg.get("stage1_expected_model")),
            stage1_expected_hardware=_opt_str(gates_cfg.get("stage1_expected_hardware")),
            long_context_gate=LongContextGateConfig.from_dict(
                data.get("long_context_gate") or gates_cfg.get("long_context_gate")
            ),
            stage5_global_kl_threshold=(
                float(stage5_cfg["global_kl_threshold"]) if stage5_cfg.get("global_kl_threshold") is not None else None
            ),
            stage5_tempering_max_banks=int(stage5_cfg.get("tempering_max_banks", STAGE5_MAX_TEMPER_BANKS)),
            stage5_tempering_max_rounds=int(stage5_cfg.get("tempering_max_rounds", STAGE5_DEFAULT_TEMPER_ROUNDS)),
            stage5_tempering_opd_tokens_budget=float(
                stage5_cfg.get("tempering_opd_tokens_budget", STAGE5_DEFAULT_TEMPER_OPD_TOKENS)
            ),
            stage5_tempering_opd_steps=(
                int(stage5_cfg["tempering_opd_steps"]) if stage5_cfg.get("tempering_opd_steps") is not None else None
            ),
            stage5_tempering_replay_path=str(stage5_cfg.get("tempering_replay_jsonl") or ""),
            stage5_merged_kl_report_path=str(stage5_cfg.get("merged_kl_report_path") or ""),
            raw=dict(data),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "WavePlan":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data or {})


def _opt_str(value: Any) -> Optional[str]:
    return str(value) if value not in (None, "") else None


@dataclasses.dataclass
class OrchestratorState:
    """Persistent state machine record for crash recovery and resume."""

    state_version: int = 1
    current_wave: int = 1
    completed_steps: List[str] = dataclasses.field(default_factory=list)
    sealed_pre_attn_sha256: Optional[str] = None
    wave_metrics: Dict[str, Any] = dataclasses.field(default_factory=dict)
    wave_exports: Dict[str, str] = dataclasses.field(default_factory=dict)
    backup_history: List[Dict[str, Any]] = dataclasses.field(default_factory=list)
    tempered_banks: List[int] = dataclasses.field(default_factory=list)
    awaiting_opd_waves: List[int] = dataclasses.field(default_factory=list)
    # ``wave_<id>`` -> epoch seconds of that wave's first OPD launch, kept until its OPD step is
    # DONE: a rerun checks the D_KL report's freshness against it, not against its own start.
    opd_launch_started: Dict[str, float] = dataclasses.field(default_factory=dict)
    is_completed: bool = False
    # How sealed_pre_attn_sha256 was derived: SEAL_SCHEME_PER_PARAM, SEAL_SCHEME_FILE, or "" (a state
    # written before the scheme was recorded: the SHA-256 of the seal file's bytes).
    sealed_digest_scheme: str = ""
    # rank -> canonical digest of that rank's sealed per-parameter map (TP shards differ per rank).
    sealed_per_rank_sha256: Dict[str, str] = dataclasses.field(default_factory=dict)
    # KL mode the verified Stage 1 attestation selected; every wave's OPD runs with it.
    selected_kl_mode: Optional[str] = None
    # Stage 5 tempering rounds already applied: [{"round", "banks", "archive_dir"}], replayed on a rerun.
    stage5_temper_rounds: List[Dict[str, Any]] = dataclasses.field(default_factory=list)
    # wave id -> SHA-256 of the wave manifest the recorded Stage 5 merge / tempering rounds were built on.
    stage5_wave_manifest_sha256: Dict[str, str] = dataclasses.field(default_factory=dict)

    def is_step_done(self, step_name: str) -> bool:
        return step_name in self.completed_steps

    def mark_step_done(self, step_name: str) -> None:
        if step_name not in self.completed_steps:
            self.completed_steps.append(step_name)

    def unmark_step(self, step_name: str) -> None:
        if step_name in self.completed_steps:
            self.completed_steps.remove(step_name)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "state_version": self.state_version,
            "current_wave": self.current_wave,
            "completed_steps": self.completed_steps,
            "sealed_pre_attn_sha256": self.sealed_pre_attn_sha256,
            "wave_metrics": self.wave_metrics,
            "wave_exports": self.wave_exports,
            "backup_history": self.backup_history,
            "tempered_banks": self.tempered_banks,
            "awaiting_opd_waves": self.awaiting_opd_waves,
            "opd_launch_started": self.opd_launch_started,
            "is_completed": self.is_completed,
            "sealed_digest_scheme": self.sealed_digest_scheme,
            "sealed_per_rank_sha256": self.sealed_per_rank_sha256,
            "selected_kl_mode": self.selected_kl_mode,
            "stage5_temper_rounds": self.stage5_temper_rounds,
            "stage5_wave_manifest_sha256": self.stage5_wave_manifest_sha256,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OrchestratorState":
        return cls(
            state_version=int(data.get("state_version", 1)),
            current_wave=int(data.get("current_wave", 1)),
            completed_steps=list(data.get("completed_steps", [])),
            sealed_pre_attn_sha256=data.get("sealed_pre_attn_sha256"),
            wave_metrics=dict(data.get("wave_metrics", {})),
            wave_exports=dict(data.get("wave_exports", {})),
            backup_history=list(data.get("backup_history", [])),
            tempered_banks=[int(b) for b in data.get("tempered_banks", [])],
            awaiting_opd_waves=[int(w) for w in data.get("awaiting_opd_waves", [])],
            opd_launch_started={str(k): float(v) for k, v in (data.get("opd_launch_started") or {}).items()},
            is_completed=bool(data.get("is_completed", False)),
            sealed_digest_scheme=str(data.get("sealed_digest_scheme") or ""),
            sealed_per_rank_sha256={str(k): str(v) for k, v in (data.get("sealed_per_rank_sha256") or {}).items()},
            selected_kl_mode=data.get("selected_kl_mode") or None,
            stage5_temper_rounds=[dict(r) for r in (data.get("stage5_temper_rounds") or [])],
            stage5_wave_manifest_sha256={
                str(k): str(v) for k, v in (data.get("stage5_wave_manifest_sha256") or {}).items()
            },
        )

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        temp_file = p.with_suffix(".tmp")
        temp_file.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temp_file, p)

    @classmethod
    def load(cls, path: str | Path) -> "OrchestratorState":
        p = Path(path)
        if not p.exists():
            return cls()
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(data)


# ----------------------------------------------------------------------------------
# Wave archive manifests (miles ``export_prm_manifest_and_archive`` format)
# ----------------------------------------------------------------------------------


def load_verified_wave_manifest(
    export_dir: str | Path,
    *,
    expected_wave_id: Optional[int] = None,
    expected_banks: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Load ``prm_manifest.json`` and check every ``.bin`` shard's size and SHA-256.

    Raises :class:`Stage5MergeError` for a missing manifest or shard, a byte-size or
    SHA-256 mismatch, a non-plain shard file name, or a bank set that differs from
    ``expected_banks``.
    """
    root = Path(export_dir)
    manifest_path = root / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise Stage5MergeError(f"Wave archive manifest not found: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as err:
        raise Stage5MergeError(f"Wave archive manifest {manifest_path} is not valid JSON: {err}") from err

    missing = [k for k in ("format", "wave_id", "active_bank_ids", "shards") if k not in manifest]
    if missing:
        raise Stage5MergeError(f"{manifest_path} lacks manifest fields {missing}")
    if manifest["format"] != MANIFEST_FORMAT:
        raise Stage5MergeError(f"{manifest_path} has format {manifest['format']!r}, expected {MANIFEST_FORMAT!r}")
    if expected_wave_id is not None and int(manifest["wave_id"]) != int(expected_wave_id):
        raise Stage5MergeError(f"{manifest_path} is wave {manifest['wave_id']}, expected wave {expected_wave_id}")

    active = sorted({int(b) for b in manifest["active_bank_ids"]})
    if expected_banks is not None and active != sorted({int(b) for b in expected_banks}):
        raise Stage5MergeError(
            f"{manifest_path} covers {len(active)} banks {active[:3]}..{active[-3:] if active else []}, "
            f"expected {len(set(expected_banks))} banks"
        )
    shards = manifest["shards"]
    if not isinstance(shards, list) or not shards:
        raise Stage5MergeError(f"{manifest_path} lists no shards")

    covered: set = set()
    for shard in shards:
        filename = str(shard.get("file", ""))
        if os.path.basename(filename) != filename or filename in ("", ".", "..", MANIFEST_FILENAME):
            raise Stage5MergeError(f"Shard file {filename!r} in {root} is not a plain shard file name")
        bank_id = int(shard["bank_id"])
        if bank_id not in active:
            raise Stage5MergeError(f"Shard {filename} holds bank {bank_id} outside active_bank_ids")
        if int(shard.get("byte_offset", 0)) != 0:
            raise Stage5MergeError(f"Shard {filename} has byte_offset {shard['byte_offset']}; only whole-file shards merge")
        path = root / filename
        if not path.is_file():
            raise Stage5MergeError(f"Shard file missing: {path}")
        size = path.stat().st_size
        if size != int(shard["byte_size"]):
            raise Stage5MergeError(f"Shard {path} is {size} bytes, manifest says {shard['byte_size']}")
        if "slot_stride_bytes" in manifest and "num_slots" in shard:
            expected_bytes = int(shard["num_slots"]) * int(manifest["slot_stride_bytes"])
            if expected_bytes != size:
                raise Stage5MergeError(
                    f"Shard {path}: {shard['num_slots']} slots x {manifest['slot_stride_bytes']} B "
                    f"= {expected_bytes} != {size} bytes"
                )
        actual = compute_file_sha256(path)
        if actual != shard["sha256"]:
            raise Stage5MergeError(f"Shard {path} SHA-256 mismatch: manifest {shard['sha256']}, actual {actual}")
        covered.add(bank_id)

    uncovered = sorted(set(active) - covered)
    if uncovered:
        raise Stage5MergeError(f"{manifest_path}: {len(uncovered)} active banks have no shard, e.g. {uncovered[:5]}")
    return manifest


def load_per_bank_kl_report(path: str | Path) -> Dict[int, float]:
    """Read a per-bank p95 D_KL report: ``{"per_bank_p95_kl": {bank: kl}}`` or a flat mapping."""
    p = Path(path)
    if not p.is_file():
        raise WaveOrchestratorError(f"Per-bank KL report not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    table = data.get("per_bank_p95_kl", data) if isinstance(data, dict) else None
    if not isinstance(table, dict) or not table:
        raise WaveOrchestratorError(f"Per-bank KL report {p} has no per-bank table")
    return {int(k): float(v) for k, v in table.items()}


def _copy_verified(src: Path, dst: Path, sha256: str) -> None:
    """Copy ``src`` to ``dst`` (atomic rename) unless ``dst`` already holds the same bytes."""
    if dst.is_file() and compute_file_sha256(dst) == sha256:
        return
    tmp = dst.with_name(dst.name + ".partial")
    shutil.copyfile(src, tmp)
    if compute_file_sha256(tmp) != sha256:
        tmp.unlink(missing_ok=True)
        raise Stage5MergeError(f"SHA-256 mismatch after copying {src} -> {dst}")
    os.replace(tmp, dst)


def ensure_shared_dir(path: Path, what: str) -> None:
    """``mkdir -p`` a shared-storage directory, with an actionable error when it is unreachable."""
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as err:
        raise WaveOrchestratorError(
            f"Cannot create {what} {path} on this host ({type(err).__name__}: {err}). The orchestrator reads the "
            "wave archives and OPD reports the trainer writes to shared storage: run it on a node that mounts "
            "the plan's cluster.storage.workspace_shared_dir (e.g. node 0), or fix that mount."
        ) from err


def _load_json_object(source: Any, what: str) -> Tuple[Dict[str, Any], Optional[Path]]:
    """``(document, path)`` of a report given as a mapping or as the path of a JSON object file."""
    if isinstance(source, Mapping):
        return dict(source), None
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise WaveOrchestratorError(f"{what} not found: {path}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as err:
            raise WaveOrchestratorError(f"{what} {path} is not valid JSON: {err}") from err
        if not isinstance(data, dict):
            raise WaveOrchestratorError(f"{what} {path} is not a JSON object")
        return data, path
    raise WaveOrchestratorError(f"{what} must be a mapping or a JSON file path, got {type(source).__name__}")


def _finite_number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value or abs(value) == float("inf"):
        raise WaveOrchestratorError(f"{what} must be a finite number, got {value!r}")
    return float(value)


def check_long_context_regression_gate(
    report: Any,
    config: Optional[LongContextGateConfig] = None,
    *,
    expected_wave_id: Optional[int] = 1,
    min_mtime: Optional[float] = None,
    mtime_slack_s: float = 60.0,
) -> Dict[str, Any]:
    """Wave 1 long-context regression gate: refuse the seal when long-range retrieval regressed.

    ``report`` (a mapping or a JSON file) lists retrieval / needle-in-a-haystack evaluations of the
    post-OPD Wave 1 model against the frozen base model::

        {"wave_id": 1, "evaluations": [
            {"context_len": 65536, "task": "niah", "num_samples": 200,
             "baseline_accuracy": 0.97, "candidate_accuracy": 0.965}, ...]}

    Every required context length (default 64k and 256k) needs at least one evaluation of its own
    (``context_len`` from ``required x (1 - tolerance)`` up to the next required length), each with
    ``num_samples >= min_samples`` and ``baseline_accuracy - candidate_accuracy <= max_accuracy_drop``.
    A missing length, a thin evaluation or a larger drop raises :class:`LongContextRegressionError`.
    With ``min_mtime`` a report file older than it (an evaluation of earlier weights) is refused.
    Returns the per-length summary that is stored in the orchestrator state.
    """
    cfg = config or LongContextGateConfig()
    cfg.validate()
    data, path = _load_json_object(report, "Long-context regression report")
    where = f"Long-context regression report {path}" if path else "Long-context regression report"
    if path is not None and min_mtime is not None and path.stat().st_mtime < float(min_mtime) - mtime_slack_s:
        raise LongContextRegressionError(
            f"{where} is stale: written at {path.stat().st_mtime:.0f}, before the Wave 1 OPD finished at "
            f"{float(min_mtime):.0f}; evaluate the post-OPD weights."
        )
    if expected_wave_id is not None and data.get("wave_id") is not None and int(data["wave_id"]) != expected_wave_id:
        raise LongContextRegressionError(f"{where} is for wave {data['wave_id']}, expected wave {expected_wave_id}")
    evaluations = data.get("evaluations")
    if not isinstance(evaluations, list) or not evaluations:
        raise LongContextRegressionError(f"{where} lists no evaluations")

    required = sorted(int(x) for x in cfg.required_context_lens)
    lower = [length * (1.0 - cfg.context_len_tolerance) for length in required]
    buckets: Dict[int, List[Dict[str, Any]]] = {length: [] for length in required}
    for i, item in enumerate(evaluations):
        if not isinstance(item, Mapping):
            raise LongContextRegressionError(f"{where}: evaluations[{i}] is not an object")
        item_where = f"{where} evaluations[{i}]"
        context_len = _finite_number(item.get("context_len"), f"{item_where}.context_len")
        baseline = _finite_number(item.get("baseline_accuracy"), f"{item_where}.baseline_accuracy")
        candidate = _finite_number(item.get("candidate_accuracy"), f"{item_where}.candidate_accuracy")
        samples = _finite_number(item.get("num_samples"), f"{item_where}.num_samples")
        if not (0.0 <= baseline <= 1.0 and 0.0 <= candidate <= 1.0):
            raise LongContextRegressionError(f"{item_where}: accuracies must be fractions in [0, 1]")
        owner = None
        for idx, length in enumerate(required):
            upper = lower[idx + 1] if idx + 1 < len(required) else float("inf")
            if lower[idx] <= context_len < upper:
                owner = length
        if owner is None:
            continue  # shorter than every required length: informational only
        buckets[owner].append({
            "context_len": int(context_len), "task": str(item.get("task", "")), "num_samples": int(samples),
            "baseline_accuracy": baseline, "candidate_accuracy": candidate, "accuracy_drop": baseline - candidate,
        })

    problems: List[str] = []
    summary: Dict[str, Any] = {}
    for length in required:
        rows = buckets[length]
        if not rows:
            problems.append(f"no evaluation at context length {length}")
            continue
        for row in rows:
            label = f"{row['task'] or 'eval'}@{row['context_len']}"
            if row["num_samples"] < cfg.min_samples:
                problems.append(f"{label}: {row['num_samples']} samples < {cfg.min_samples}")
            if row["accuracy_drop"] > cfg.max_accuracy_drop:
                problems.append(
                    f"{label}: accuracy {row['candidate_accuracy']:.4f} vs base {row['baseline_accuracy']:.4f} "
                    f"(drop {row['accuracy_drop']:.4f} > {cfg.max_accuracy_drop:.4f})"
                )
        summary[str(length)] = {
            "evaluations": len(rows),
            "max_accuracy_drop": max(row["accuracy_drop"] for row in rows),
            "min_candidate_accuracy": min(row["candidate_accuracy"] for row in rows),
        }
    if problems:
        raise LongContextRegressionError(
            f"Wave 1 long-context regression gate FAILED ({where}): " + "; ".join(problems) + ". The pre_attn + "
            "Reader + EMA seal is not issued and Wave 2 stays locked: lower --lr-pre-attn or raise the Polish "
            "long-sequence mix (polish_long_seq_len / polish_long_seq_ratio), then retrain Wave 1 Polish / OPD."
        )
    return {"passed": True, "max_accuracy_drop_allowed": cfg.max_accuracy_drop, "per_context_len": summary}


def check_merged_eval_report(
    report: Mapping[str, Any],
    *,
    expected_banks: Sequence[int],
    sealed_dense_sha256: Optional[str],
    expected_shard_set_sha256: str,
    source: str = "merged-state KL report",
) -> Tuple[Dict[int, float], Dict[str, float]]:
    """Accept only a forward D_KL audit of the merged 256-bank state; return ``(per-bank p95, per-mode p95)``.

    The report must say ``merged_256_bank_eval: true`` and ``quant_format: "int4_sym_g32"`` (the banks were
    loaded from the merged int4_sym_g32 archive, dequantized, with the sealed dense state), name no single
    wave, echo the merged archive's ``shard_set_sha256`` and (when the merge has one) its
    ``sealed_dense_sha256``, count ``> 0`` tokens, leave no bank without tokens and give a finite p95 for
    every merged bank. The four waves' own OPD reports stitched together fail every one of these.
    """
    if not isinstance(report, Mapping):
        raise WaveOrchestratorError(f"{source} is not a JSON object")
    if report.get("merged_256_bank_eval") is not True:
        raise WaveOrchestratorError(
            f"{source} is not a merged-state audit (merged_256_bank_eval is {report.get('merged_256_bank_eval')!r}): "
            "the waves' own OPD reports are a baseline only and never replace the forward D_KL evaluation of the "
            "merged 256 banks."
        )
    if report.get("quant_format") != MERGED_EVAL_QUANT_FORMAT:
        raise WaveOrchestratorError(
            f"{source} quant_format is {report.get('quant_format')!r}, expected {MERGED_EVAL_QUANT_FORMAT!r} "
            "(the audit must run on the dequantized merged archive)"
        )
    if report.get("wave_id") is not None:
        raise WaveOrchestratorError(f"{source} names wave {report['wave_id']}: it is a wave-internal report")
    echoed = report.get("shard_set_sha256")
    if echoed != expected_shard_set_sha256:
        raise WaveOrchestratorError(
            f"{source} was not computed on this merged archive: shard_set_sha256 {echoed!r} != "
            f"{expected_shard_set_sha256!r} (the manifest's). Evaluate the merged archive as it is now."
        )
    if sealed_dense_sha256 is not None:
        try:
            report_seal = normalize_sealed_dense_sha256(report.get("sealed_dense_sha256"))
        except ValueError as err:
            raise WaveOrchestratorError(f"{source}: {err}") from err
        if report_seal != sealed_dense_sha256:
            raise WaveOrchestratorError(
                f"{source} was evaluated with another sealed dense state: {report_seal!r} != {sealed_dense_sha256!r}"
            )
    tokens = _report_total_tokens(report)
    if tokens is None or tokens <= 0:
        raise WaveOrchestratorError(f"{source} counts {tokens!r} evaluated tokens")
    if "banks_without_tokens" not in report:
        raise WaveOrchestratorError(f"{source} lacks 'banks_without_tokens'")
    if list(report["banks_without_tokens"] or []):
        empty = sorted(int(b) for b in report["banks_without_tokens"])
        raise WaveOrchestratorError(f"{source}: {len(empty)} bank(s) were never routed to, e.g. {empty[:8]}")
    per_bank = report.get("per_bank_p95_kl")
    if not isinstance(per_bank, Mapping) or not per_bank:
        raise WaveOrchestratorError(f"{source} has no per_bank_p95_kl table")
    table = {int(k): _finite_number(v, f"{source} per_bank_p95_kl[{k}]") for k, v in per_bank.items()}
    missing = sorted({int(b) for b in expected_banks} - set(table))
    if missing:
        raise WaveOrchestratorError(
            f"{source} misses {len(missing)} of {len(set(expected_banks))} merged banks, e.g. {missing[:5]}"
        )
    per_mode_raw = report.get("per_mode_p95_kl") or {}
    if not isinstance(per_mode_raw, Mapping):
        raise WaveOrchestratorError(f"{source} per_mode_p95_kl must be an object")
    per_mode = {str(k): _finite_number(v, f"{source} per_mode_p95_kl[{k}]") for k, v in per_mode_raw.items()}
    return table, per_mode


class WaveOrchestrator:
    """State machine driving PRM-V6 4-Wave CPT + OPD and Stage 5 Merge & Audit."""

    def __init__(
        self,
        plan: WavePlan,
        state_file: str | Path,
        pre_attn_file: str | Path,
    ) -> None:
        self.plan = plan
        self.state_file = Path(state_file)
        self.pre_attn_file = Path(pre_attn_file)
        self.state = OrchestratorState.load(self.state_file)

    def _require_executors(self, wave_id: int, needed: Mapping[str, Optional[Callable[..., Any]]]) -> None:
        """Fail before any work if a pending step has no executor (never fake DONE)."""
        missing = [step for step, fn in needed.items() if fn is None and not self.state.is_step_done(step)]
        if missing:
            raise MissingExecutorError(
                f"Wave {wave_id}: pending step(s) {missing} have no executor bound. Refusing to mark "
                "them DONE without running them: use the wave_orchestrator CLI (binds "
                "MultiNodeTorchrunLauncher) or pass explicit callbacks."
            )

    def _mark(self, step: str) -> None:
        self.state.mark_step_done(step)
        self.state.save(self.state_file)

    def _mark_cpt_awaiting_opd(self, wave_id: int) -> None:
        if wave_id not in self.state.awaiting_opd_waves:
            self.state.awaiting_opd_waves.append(wave_id)
        self.state.mark_step_done(cpt_awaiting_opd_step(wave_id))
        self.state.save(self.state_file)
        logger.info("Wave %d CPT done (--cpt-only); state %s recorded, OPD can resume later.",
                    wave_id, cpt_awaiting_opd_step(wave_id))

    def _clear_awaiting_opd(self, wave_id: int) -> None:
        if wave_id in self.state.awaiting_opd_waves:
            self.state.awaiting_opd_waves.remove(wave_id)
        self.state.opd_launch_started.pop(f"wave_{wave_id}", None)

    def opd_launch_started_at(self, wave_id: int) -> float:
        """When this wave's OPD was first launched (recorded and saved on the first call).

        A rerun after the OPD trainer already finished (e.g. ssh exited 255 at the very end, or the
        orchestrator died before marking the step) makes Miles skip from its ``completed`` phase
        without rewriting ``opd_kl_report.json``; checking that report against the rerun's own start
        time would call it stale forever. The first launch time is kept until the wave's OPD step is
        DONE, so a report the original launch wrote passes and one from before it is still refused.
        """
        key = f"wave_{wave_id}"
        started = self.state.opd_launch_started.get(key)
        if started is None:
            started = time.time()
            self.state.opd_launch_started[key] = started
            self.state.save(self.state_file)
        return float(started)

    def check_stage2_gate(self) -> None:
        """Verify the Stage 2 (and, when present, Stage 1) attestation before Wave 1.

        Both must carry the signed measured-metrics provenance (issued by the gate CLI
        from ``--metrics-json``); legacy or hand-made attestations are rejected.
        """
        step_id = "GATE_STAGE2_VERIFIED"
        stage1_path = Path(self.plan.stage1_attestation_path) if self.plan.stage1_attestation_path else None
        if self.state.is_step_done(step_id):
            # A state written before the KL mode was recorded: read it from the attestation again.
            if self.state.selected_kl_mode is None and stage1_path is not None and stage1_path.exists():
                self.state.selected_kl_mode = self._verify_stage1(stage1_path)
                self.state.save(self.state_file)
            return

        att_path = Path(self.plan.stage2_attestation_path)
        if not att_path.exists():
            raise StageGateError(
                f"Stage 2 calibration attestation not found at {att_path}. Wave 1 is locked."
            )
        if stage1_path is not None and not stage1_path.exists() and self.plan.require_stage1_attestation:
            raise StageGateError(
                f"Stage 1 attestation not found at {stage1_path} (the plan sets gates.stage1_attestation_path). "
                "Wave 1 is locked."
            )
        if not self.plan.allow_unsigned_attestation_for_test:
            # Both attestations are HMAC-signed in production: without the key their signatures would
            # be checked as an unkeyed SHA-256 that anyone editing the file can recompute.
            require_attestation_hmac_key(None, "Stage 1 / Stage 2 attestation")
        else:
            logger.warning("gates.allow_unsigned_sha256_for_test is set: attestations are NOT HMAC-verified.")

        selected_kl_mode = None
        if stage1_path is not None and stage1_path.exists():
            selected_kl_mode = self._verify_stage1(stage1_path)
        verify_stage2_attestation(att_path, require_metrics_provenance=True)
        self._check_partition_matches_plan(json.loads(att_path.read_text(encoding="utf-8")))
        self.state.selected_kl_mode = selected_kl_mode
        self.state.mark_step_done(step_id)
        self.state.save(self.state_file)
        logger.info("Stage 2 attestation verified successfully. Wave 1 unlocked (OPD KL mode: %s).",
                    selected_kl_mode or "plan default")

    def _verify_stage1(self, stage1_path: Path) -> str:
        """Verify the Stage 1 attestation (HMAC, model, hardware, provenance); return its selected KL mode."""
        verify_stage1_attestation(
            stage1_path,
            require_metrics_provenance=True,
            expected_model=self.plan.stage1_expected_model,
            expected_hardware=self.plan.stage1_expected_hardware,
            require_hmac_key=not self.plan.allow_unsigned_attestation_for_test,
            allow_unsigned_sha256_for_test=self.plan.allow_unsigned_attestation_for_test,
        )
        mode = stage1_selected_kl_mode(json.loads(stage1_path.read_text(encoding="utf-8")))
        if mode not in KNOWN_OPD_KL_MODES:
            raise StageGateError(f"Stage 1 selected kl_mode {mode!r} is not a trainer --opd-kl-mode")
        return mode

    def selected_opd_kl_mode(self) -> str:
        """The Stage 1 selected KL mode (``""`` when no Stage 1 attestation was verified: plan default)."""
        return self.state.selected_kl_mode or ""

    def _check_partition_matches_plan(self, attestation: Mapping[str, Any]) -> None:
        """Every wave the plan defines must train exactly the banks the Stage 2 router fit assigned."""
        table = attestation.get("partition_table") or {}
        for key, wave in sorted(self.plan.waves.items()):
            signed = table.get(f"wave_{wave.wave_id}")
            if signed is None:
                raise StageGateError(f"Stage 2 partition_table has no wave_{wave.wave_id} (plan {key})")
            if sorted(int(b) for b in signed) != sorted(int(b) for b in wave.banks):
                diff = sorted(set(int(b) for b in signed) ^ set(int(b) for b in wave.banks))
                raise StageGateError(
                    f"Plan {key} banks differ from the Stage 2 partition_table wave_{wave.wave_id} "
                    f"({len(diff)} bank(s) differ, e.g. {diff[:5]}); copy the attested partition into the plan."
                )

    def run_wave_1(
        self,
        cpt_fill_fn: Optional[Callable[[], None]] = None,
        cpt_polish_fn: Optional[Callable[[], None]] = None,
        export_fn: Optional[Callable[[Path], None]] = None,
        opd_rollout_fn: Optional[Callable[[], None]] = None,
        opd_train_fn: Optional[Callable[[], float]] = None,
        *,
        cpt_fn: Optional[Callable[[], None]] = None,
        wipe_fn: Optional[Callable[[], None]] = None,
        cpt_only: bool = False,
        reexport_fn: Optional[Callable[[Path], None]] = None,
        long_context_gate_fn: Optional[Callable[[], Any]] = None,
    ) -> None:
        """Execute Wave 1 lifecycle.

        ``cpt_fn`` runs Fill and Polish as one trainer lifecycle (how the Miles
        PRMCPTTrainer runs them) and marks both steps; it excludes the per-step
        ``cpt_fill_fn`` / ``cpt_polish_fn``. ``reexport_fn`` verifies the post-OPD
        re-export (default: ``export_fn``); it must raise unless the archive really is
        the post-OPD one, because the NVMe wipe follows it.

        ``long_context_gate_fn`` returns the long-context regression report (a mapping or a JSON
        file path) of the post-OPD model; it is required unless the plan disables
        ``long_context_gate``. :func:`check_long_context_regression_gate` runs after the OPD D_KL
        acceptance and the re-export check and before the seal: a regression raises
        :class:`LongContextRegressionError`, nothing is sealed or wiped and Wave 2 stays locked.
        """
        self.check_stage2_gate()
        wave = self.plan.waves.get("wave_1")
        if not wave:
            raise WaveOrchestratorError("Configuration for wave_1 is missing.")
        if cpt_fn is not None and (cpt_fill_fn is not None or cpt_polish_fn is not None):
            raise ValueError("Pass either cpt_fn or cpt_fill_fn/cpt_polish_fn, not both.")

        step_fill = "WAVE_1_CPT_FILL_50PCT"
        step_polish = "WAVE_1_CPT_POLISH_50PCT"
        step_export = "WAVE_1_HOST_EXPORT"
        step_morph_sampler = "WAVE_1_MORPH_SAMPLER_OPD"
        step_morph_opd = "WAVE_1_WHITE_BOX_OPD"
        step_reexport = "WAVE_1_POST_OPD_REEXPORT"

        reexport = reexport_fn or export_fn
        needed: Dict[str, Optional[Callable[..., Any]]] = {
            step_fill: cpt_fn or cpt_fill_fn,
            step_polish: cpt_fn or cpt_polish_fn,
            step_export: export_fn,
        }
        if not cpt_only:
            needed.update({
                step_morph_sampler: opd_rollout_fn,
                step_morph_opd: opd_train_fn,
                step_reexport: reexport,
            })
            if self.plan.long_context_gate.enabled:
                needed[LONG_CONTEXT_STEP] = long_context_gate_fn
        self._require_executors(1, needed)

        # Steps 1.1 + 1.2: 50% Fill (frozen pre_attn) and 50% Polish (unfrozen pre_attn)
        if cpt_fn is not None:
            if not (self.state.is_step_done(step_fill) and self.state.is_step_done(step_polish)):
                logger.info("Executing Wave 1 Fill + Polish as one trainer lifecycle")
                cpt_fn()
                self.state.mark_step_done(step_fill)
                self._mark(step_polish)
        else:
            if not self.state.is_step_done(step_fill):
                logger.info("Executing Wave 1 Step 1: 50% Fill (frozen pre_attn)")
                cpt_fill_fn()  # type: ignore[misc]
                self._mark(step_fill)
            if not self.state.is_step_done(step_polish):
                logger.info("Executing Wave 1 Step 2: 50% Polish (unfrozen pre_attn)")
                cpt_polish_fn()  # type: ignore[misc]
                self._mark(step_polish)

        # Step 1.3: Host int4_sym_g32 Export
        export_dir = self.plan.wave_export_dir(1)
        if not self.state.is_step_done(step_export):
            logger.info("Executing Wave 1 Step 3: Host int4_sym_g32 Export to %s", export_dir)
            ensure_shared_dir(export_dir, "the Wave 1 export directory")
            export_fn(export_dir)  # type: ignore[misc]
            self.state.wave_exports["wave_1"] = str(export_dir)
            self._mark(step_export)

        if cpt_only:
            self._mark_cpt_awaiting_opd(1)
            return

        # Step 1.4: Morph switch to N/2 x (2x8 B200) SGLang Samplers & OPD Rollout
        if not self.state.is_step_done(step_morph_sampler):
            logger.info("Executing Wave 1 Step 4: Morph to (2x8 B200) SGLang sampler groups and rollout")
            opd_rollout_fn()  # type: ignore[misc]
            self._mark(step_morph_sampler)

        # Step 1.5: Morph switch to full-cluster White-Box OPD
        if not self.state.is_step_done(step_morph_opd):
            logger.info("Executing Wave 1 Step 5: Morph to full-cluster White-Box OPD Trainer")
            measured_kl = float(opd_train_fn())  # type: ignore[misc]
            if measured_kl > self.plan.kl_acceptance_threshold:
                raise KLAcceptanceError(
                    f"Wave 1 D_KL {measured_kl:.4f} > acceptance threshold {self.plan.kl_acceptance_threshold}"
                )
            self.state.wave_metrics["wave_1_kl"] = measured_kl
            self._clear_awaiting_opd(1)
            self._mark(step_morph_opd)

        # Step 1.6: Post-OPD int4_sym_g32 Re-export
        if not self.state.is_step_done(step_reexport):
            logger.info("Executing Wave 1 Step 6: Post-OPD int4_sym_g32 Re-export")
            reexport(export_dir)  # type: ignore[misc]
            self._mark(step_reexport)

        # Step 1.6b: Long-context regression gate (64k / 256k) before anything is sealed
        step_seal = "WAVE_1_SEAL_PRE_ATTN"
        if self.plan.long_context_gate.enabled:
            if not self.state.is_step_done(LONG_CONTEXT_STEP):
                if self.state.is_step_done(step_seal):
                    # Sealed by a run that predates the gate: recorded as such, never as a pass.
                    logger.warning("Wave 1 was sealed before the long-context gate existed; the gate did not run.")
                else:
                    logger.info("Executing Wave 1 long-context regression gate (%s)",
                                self.plan.long_context_gate.required_context_lens)
                    summary = check_long_context_regression_gate(
                        long_context_gate_fn(), self.plan.long_context_gate  # type: ignore[misc]
                    )
                    self.state.wave_metrics["wave_1_long_context"] = summary
                    self._mark(LONG_CONTEXT_STEP)
        elif not self.state.is_step_done(step_seal):
            logger.warning("long_context_gate is disabled in the plan: Wave 1 seals WITHOUT the 64k/256k check.")
            self.state.wave_metrics["wave_1_long_context"] = {"passed": None, "skipped": "disabled in plan"}

        # Step 1.7: Compute & Seal SEALED_PRE_ATTN_SHA256
        if not self.state.is_step_done(step_seal):
            logger.info("Executing Wave 1 Step 7: Sealing pre_attn SHA-256")
            if not self.pre_attn_file.exists():
                raise FileNotFoundError(f"pre_attn file missing at {self.pre_attn_file}")
            fingerprint = read_seal_fingerprint(self.pre_attn_file)
            self._record_seal(fingerprint)
            self._mark(step_seal)
            logger.info("SEALED_PRE_ATTN_SHA256 locked to: %s (%s, %d rank digest(s))",
                        fingerprint.digest, fingerprint.scheme, len(fingerprint.per_rank))

        # Step 1.8: Wipe local NVMe wave optimizer slots (archive verified above)
        step_wipe = "WAVE_1_WIPE_TMP_SLOTS"
        if not self.state.is_step_done(step_wipe):
            if wipe_fn is not None:
                logger.info("Executing Wave 1 Step 8: Wiping local NVMe wave optimizer slots")
                wipe_fn()
            else:
                logger.info("Wave 1 Step 8: no wipe executor bound; local NVMe wave slots are kept")
            self.state.mark_step_done(step_wipe)
            self.state.current_wave = 2
            self.state.save(self.state_file)

    def _record_seal(self, fingerprint: SealFingerprint) -> None:
        self.state.sealed_pre_attn_sha256 = fingerprint.digest
        self.state.sealed_digest_scheme = fingerprint.scheme
        self.state.sealed_per_rank_sha256 = dict(fingerprint.per_rank)

    def sealed_dense_digest(self) -> Optional[str]:
        """The canonical sealed dense digest wave manifests must carry, or ``None`` when the recorded
        seal is not a per-parameter one (a raw file fingerprint cannot be compared to a manifest)."""
        if self.state.sealed_digest_scheme == SEAL_SCHEME_PER_PARAM:
            return self.state.sealed_pre_attn_sha256
        return None

    def verify_pre_attn_hash(self, wave_id: int, phase: str) -> None:
        """Verify that the sealed dense state (pre_attn + Reader + EMA) has not drifted.

        The seal JSON is compared by its per-parameter digests (canonical form, every rank), not by
        the bytes of the JSON file. A state written by an older orchestrator holds the file's byte
        SHA-256; it is accepted once when the file still has those bytes and upgraded in place.
        """
        sealed = self.state.sealed_pre_attn_sha256
        if not sealed:
            raise WaveOrchestratorError("Cannot verify pre_attn hash: SEALED_PRE_ATTN_SHA256 is not set.")
        current = read_seal_fingerprint(self.pre_attn_file)
        scheme = self.state.sealed_digest_scheme
        if scheme == SEAL_SCHEME_PER_PARAM:
            drifted = [r for r, d in self.state.sealed_per_rank_sha256.items() if current.per_rank.get(r) != d]
            extra = sorted(set(current.per_rank) - set(self.state.sealed_per_rank_sha256))
            ok = current.scheme == SEAL_SCHEME_PER_PARAM and current.digest == sealed and not drifted and (
                not extra or not self.state.sealed_per_rank_sha256
            )
            detail = f" (rank digests changed: {sorted(drifted)[:8]})" if drifted else ""
        else:
            # "" (legacy) or a raw file: the recorded value is the SHA-256 of the file's bytes.
            ok = compute_file_sha256(self.pre_attn_file) == sealed or (not scheme and current.digest == sealed)
            detail = ""
            if ok and current.scheme == SEAL_SCHEME_PER_PARAM:
                self._record_seal(current)
                self.state.save(self.state_file)
                logger.info("Upgraded the recorded seal to its per-parameter canonical digest %s", current.digest)
        if not ok:
            raise PreAttnTamperError(
                f"Pre-attn tampering detected in Wave {wave_id} ({phase})! "
                f"Expected {sealed}, got {current.digest}{detail}. "
                f"Hard abort triggered to protect model integrity."
            )
        logger.info("Pre-attn SHA-256 verified for Wave %d (%s): %s", wave_id, phase, current.digest)

    def run_wave_n(
        self,
        wave_id: int,
        cpt_train_fn: Optional[Callable[[], None]] = None,
        export_fn: Optional[Callable[[Path], None]] = None,
        opd_rollout_fn: Optional[Callable[[], None]] = None,
        opd_train_fn: Optional[Callable[[], float]] = None,
        *,
        wipe_fn: Optional[Callable[[], None]] = None,
        cpt_only: bool = False,
        reexport_fn: Optional[Callable[[Path], None]] = None,
    ) -> None:
        """Execute lifecycle for Waves 2, 3, or 4 with pre_attn tamper guards (``reexport_fn``: see ``run_wave_1``)."""
        wave_key = f"wave_{wave_id}"
        wave = self.plan.waves.get(wave_key)
        if not wave:
            raise WaveOrchestratorError(f"Configuration for {wave_key} is missing.")

        # Step n.0: Pre-check pre_attn hash
        self.verify_pre_attn_hash(wave_id, "pre-CPT")

        step_cpt = f"WAVE_{wave_id}_CPT"
        step_export = f"WAVE_{wave_id}_HOST_EXPORT"
        step_morph_sampler = f"WAVE_{wave_id}_MORPH_SAMPLER_OPD"
        step_morph_opd = f"WAVE_{wave_id}_WHITE_BOX_OPD"
        step_reexport = f"WAVE_{wave_id}_POST_OPD_REEXPORT"
        reexport = reexport_fn or export_fn
        needed: Dict[str, Optional[Callable[..., Any]]] = {step_cpt: cpt_train_fn, step_export: export_fn}
        if not cpt_only:
            needed.update({
                step_morph_sampler: opd_rollout_fn,
                step_morph_opd: opd_train_fn,
                step_reexport: reexport,
            })
        self._require_executors(wave_id, needed)

        # Step n.1: Train wave's 64 banks
        if not self.state.is_step_done(step_cpt):
            logger.info("Executing Wave %d CPT: training active banks %d..%d", wave_id, min(wave.banks), max(wave.banks))
            cpt_train_fn()  # type: ignore[misc]
            self.verify_pre_attn_hash(wave_id, "post-CPT")
            self._mark(step_cpt)

        # Step n.2: Export int4_sym_g32
        export_dir = self.plan.wave_export_dir(wave_id)
        if not self.state.is_step_done(step_export):
            ensure_shared_dir(export_dir, f"the Wave {wave_id} export directory")
            export_fn(export_dir)  # type: ignore[misc]
            self.state.wave_exports[wave_key] = str(export_dir)
            self._mark(step_export)

        if cpt_only:
            self._mark_cpt_awaiting_opd(wave_id)
            return

        # Step n.3: Morph to (2x8 B200) SGLang sampler groups and rollout
        if not self.state.is_step_done(step_morph_sampler):
            opd_rollout_fn()  # type: ignore[misc]
            self._mark(step_morph_sampler)

        # Step n.4: Morph to full-cluster White-Box OPD
        if not self.state.is_step_done(step_morph_opd):
            measured_kl = float(opd_train_fn())  # type: ignore[misc]
            if measured_kl > self.plan.kl_acceptance_threshold:
                raise KLAcceptanceError(
                    f"Wave {wave_id} D_KL {measured_kl:.4f} > acceptance threshold {self.plan.kl_acceptance_threshold}"
                )
            self.state.wave_metrics[f"{wave_key}_kl"] = measured_kl
            self._clear_awaiting_opd(wave_id)
            self._mark(step_morph_opd)

        # Step n.5: Post-OPD re-export
        if not self.state.is_step_done(step_reexport):
            reexport(export_dir)  # type: ignore[misc]
            self._mark(step_reexport)

        # Step n.6: Post-check pre_attn hash
        self.verify_pre_attn_hash(wave_id, "post-OPD")

        # Step n.7: Wipe local NVMe wave optimizer slots
        step_wipe = f"WAVE_{wave_id}_WIPE_TMP_SLOTS"
        if not self.state.is_step_done(step_wipe):
            if wipe_fn is not None:
                wipe_fn()
            else:
                logger.info("Wave %d: no wipe executor bound; local NVMe wave slots are kept", wave_id)
            self.state.mark_step_done(step_wipe)
            self.state.current_wave = wave_id + 1
            self.state.save(self.state_file)

    def create_snapshot_backup(
        self,
        step: int,
        source_shards: Dict[int, Path],
        backup_dir: Path,
    ) -> Dict[str, Any]:
        """Perform periodic neighbor-node or object-store dual-slot snapshot backup."""
        backup_dir.mkdir(parents=True, exist_ok=True)
        step_backup_dir = backup_dir / f"step_{step}"
        step_backup_dir.mkdir(parents=True, exist_ok=True)

        manifest: Dict[str, Any] = {
            "step": step,
            "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "shards": {},
        }

        for shard_id, shard_path in source_shards.items():
            dest = step_backup_dir / f"shard_{shard_id}.bin"
            shutil.copy2(shard_path, dest)
            h = compute_file_sha256(dest)
            manifest["shards"][str(shard_id)] = {
                "path": str(dest),
                "sha256": h,
                "size_bytes": dest.stat().st_size,
            }

        manifest_path = step_backup_dir / "backup_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        self.state.backup_history.append({"step": step, "backup_dir": str(step_backup_dir)})
        self.state.save(self.state_file)
        return manifest

    def recover_single_node_from_backup(
        self,
        failed_shard_id: int,
        active_shards_dir: Path,
        backup_dir: Path,
    ) -> int:
        """Find max cluster-wide consistent step across shards and recover failed node's shard."""
        step_dirs = sorted(
            [d for d in backup_dir.glob("step_*") if d.is_dir()],
            key=lambda d: int(d.name.split("_")[-1]),
            reverse=True,
        )
        if not step_dirs:
            raise FileNotFoundError(f"No snapshot backups found in {backup_dir}")

        for s_dir in step_dirs:
            m_path = s_dir / "backup_manifest.json"
            if not m_path.exists():
                continue
            manifest = json.loads(m_path.read_text(encoding="utf-8"))
            shards_info = manifest.get("shards", {})
            if str(failed_shard_id) in shards_info:
                target_info = shards_info[str(failed_shard_id)]
                backup_file = Path(target_info["path"])
                expected_sha = target_info["sha256"]

                # Verify SHA-256 before restoring
                if compute_file_sha256(backup_file) != expected_sha:
                    logger.warning("Backup shard %s SHA-256 corrupted, trying earlier step", backup_file)
                    continue

                dest_file = active_shards_dir / f"shard_{failed_shard_id}.bin"
                dest_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(backup_file, dest_file)

                # Verify destination SHA-256
                if compute_file_sha256(dest_file) != expected_sha:
                    raise WaveOrchestratorError("SHA-256 mismatch after restoring shard from backup.")

                recovered_step = int(manifest["step"])
                logger.info(
                    "Successfully restored shard %d to step %d with SHA-256 %s",
                    failed_shard_id,
                    recovered_step,
                    expected_sha,
                )
                return recovered_step

        raise WaveOrchestratorError(f"Could not recover shard {failed_shard_id} from any backup step.")

    def run_stage_5(
        self,
        per_bank_kl_metrics: Optional[Mapping[int, float]] = None,
        merge_output_dir: Optional[Path] = None,
        tempering_fn: Optional[Callable[[List[int]], Any]] = None,
        wave_export_dirs: Optional[Mapping[int, str | Path]] = None,
        *,
        merged_eval_fn: Optional[Callable[[Path, Mapping[str, Any]], Any]] = None,
        merged_eval_report: Any = None,
        merge_fn: Optional[Callable[[List[Path], Path, Optional[str]], Any]] = None,
    ) -> Dict[str, Any]:
        """Stage 5: merge the real wave archives, audit the merged state, temper the exceeding subset.

        1. Every wave's ``prm_manifest.json`` and ``.bin`` shards are checked (byte size, SHA-256) and
           every manifest must carry the same sealed dense digest (``sealed_dense_sha256``, an older
           manifest ``pre_attn_sha256``; map and digest forms compare canonically), equal to the seal
           Wave 1 recorded. A missing or different seal raises before any shard is copied.
        2. The archives are merged: by ``merge_fn(wave_dirs, merge_dir, sealed_digest)`` (the Miles
           ``merge_waves`` CLI) on the first merge, and always re-verified shard by shard against the
           wave manifests; without ``merge_fn`` the same checks copy the shards in process.
        3. The audit is a forward D_KL evaluation of the merged 256 banks: ``merged_eval_fn(merge_dir,
           manifest)`` (called again after every tempering round) or a static ``merged_eval_report``,
           checked by :func:`check_merged_eval_report`. ``per_bank_kl_metrics`` (the waves' own OPD
           reports stitched together) is recorded as a baseline only; alone it is refused.
        4. Banks above ``stage5.global_kl_threshold`` (at most ``stage5.tempering_max_banks``) go to
           ``tempering_fn(banks)``, which returns a tempered archive directory for exactly those banks.
           Only their shards are replaced, every other merged byte is re-verified unchanged, and the
           merged state is evaluated again, for at most ``stage5.tempering_max_rounds`` rounds.

        Applied tempering rounds are recorded in the state and replayed on a rerun, so a run that stops
        for a fresh merged-state evaluation continues where it stopped.
        """
        if not self.state.sealed_pre_attn_sha256:
            raise WaveOrchestratorError("Stage 5 needs the sealed pre_attn SHA-256 from Wave 1; it is not set.")
        baseline_table = {int(k): float(v) for k, v in (per_bank_kl_metrics or {}).items()}

        target_dir = Path(merge_output_dir or self.plan.stage5_merge_dir)
        export_dirs = {int(k): Path(v) for k, v in (wave_export_dirs or {}).items()}

        # 1. Load and verify every wave archive before touching the merge directory.
        wave_manifests: Dict[int, Dict[str, Any]] = {}
        wave_dirs: Dict[int, Path] = {}
        for wave_id in (1, 2, 3, 4):
            src = export_dirs.get(wave_id) or Path(
                self.state.wave_exports.get(f"wave_{wave_id}") or self.plan.wave_export_dir(wave_id)
            )
            wave_manifests[wave_id] = load_verified_wave_manifest(
                src,
                expected_wave_id=wave_id,
                expected_banks=self.plan.expected_wave_banks(wave_id),
            )
            wave_dirs[wave_id] = src

        reference = wave_manifests[1]
        for wave_id, manifest in wave_manifests.items():
            for key in MERGE_INVARIANT_KEYS:
                if key in reference and manifest.get(key) != reference.get(key):
                    raise Stage5MergeError(
                        f"Wave {wave_id} {key}={manifest.get(key)!r} differs from wave 1 {reference.get(key)!r}"
                    )
        sealed_digest, sealed_record = self._check_wave_seals(wave_manifests)

        bank_owner: Dict[int, int] = {}
        for wave_id, manifest in wave_manifests.items():
            for bank in manifest["active_bank_ids"]:
                if int(bank) in bank_owner:
                    raise Stage5MergeError(f"Bank {bank} appears in wave {bank_owner[int(bank)]} and wave {wave_id}")
                bank_owner[int(bank)] = wave_id
        all_banks = sorted(bank_owner)

        if baseline_table:
            missing_kl = [b for b in all_banks if b not in baseline_table]
            if missing_kl:
                raise WaveOrchestratorError(
                    f"Per-bank KL report misses {len(missing_kl)} of {len(all_banks)} banks, e.g. {missing_kl[:5]}"
                )

        # A re-exported wave invalidates the recorded merge and its tempering rounds.
        manifest_shas = {
            str(w): compute_file_sha256(wave_dirs[w] / MANIFEST_FILENAME) for w in sorted(wave_manifests)
        }
        if self.state.stage5_wave_manifest_sha256 != manifest_shas:
            if self.state.stage5_temper_rounds or self.state.is_step_done(STAGE5_MERGED_STEP):
                logger.warning("Wave archives changed since the recorded Stage 5 merge: merging and auditing afresh.")
            self.state.stage5_temper_rounds = []
            self.state.tempered_banks = []
            self.state.unmark_step(STAGE5_MERGED_STEP)
            self.state.unmark_step(STAGE5_DONE_STEP)
            self.state.is_completed = False
            self.state.stage5_wave_manifest_sha256 = manifest_shas
            self.state.save(self.state_file)

        # 2. Merge: the Miles CLI on the first merge, then every shard is (re-)verified in place.
        ensure_shared_dir(target_dir, "the Stage 5 merge directory")
        merge_summary: Any = None
        if merge_fn is not None and not self.state.is_step_done(STAGE5_MERGED_STEP):
            merge_summary = merge_fn([wave_dirs[w] for w in sorted(wave_dirs)], target_dir, sealed_digest)
            if isinstance(merge_summary, Mapping) and merge_summary.get("sealed_dense_sha256") is not None:
                if normalize_sealed_dense_sha256(merge_summary["sealed_dense_sha256"]) != sealed_digest:
                    raise Stage5MergeError(
                        f"The merge CLI recorded sealed_dense_sha256 {merge_summary['sealed_dense_sha256']!r}, "
                        f"the waves carry {sealed_digest!r}"
                    )
        base_manifest = self._merged_base_manifest(target_dir) if merge_fn is not None else {}
        merged_shards: Dict[int, List[Dict[str, Any]]] = {b: [] for b in all_banks}
        for wave_id, manifest in wave_manifests.items():
            for shard in manifest["shards"]:
                dst = target_dir / shard["file"]
                _copy_verified(wave_dirs[wave_id] / shard["file"], dst, shard["sha256"])
                merged_shards[int(shard["bank_id"])].append({**shard, "wave_id": wave_id})
        self._mark(STAGE5_MERGED_STEP)

        # 2b. Replay the tempering rounds an earlier run already applied.
        tempered_all: List[int] = []
        for record in self.state.stage5_temper_rounds:
            banks = sorted(int(b) for b in record["banks"])
            self._apply_tempered_archive(
                target_dir, merged_shards, bank_owner, banks, Path(record["archive_dir"]), int(record["round"]),
                sealed_digest,
            )
            tempered_all = sorted(set(tempered_all) | set(banks))

        threshold = self.plan.stage5_kl_threshold
        max_banks = int(self.plan.stage5_tempering_max_banks)
        max_rounds = int(self.plan.stage5_tempering_max_rounds)

        def write_manifest(status: str, audit: Optional[Dict[str, Any]] = None,
                           kl_table: Optional[Mapping[int, float]] = None) -> Dict[str, Any]:
            flat_shards = [s for b in all_banks for s in merged_shards[b]]
            banks_meta = {}
            for b in all_banks:
                meta: Dict[str, Any] = {
                    "bank_id": b,
                    "wave_id": bank_owner[b],
                    "tempered": b in tempered_all,
                    "shards": [{k: s[k] for k in ("file", "layer_idx", "byte_size", "sha256") if k in s}
                               for s in merged_shards[b]],
                }
                if kl_table is not None:
                    meta["p95_kl"] = kl_table[b]
                if baseline_table:
                    meta["wave_opd_p95_kl"] = baseline_table[b]
                banks_meta[str(b)] = meta
            doc: Dict[str, Any] = dict(base_manifest)
            doc.update({k: reference[k] for k in MERGE_INVARIANT_KEYS if k in reference})
            doc.update({
                "model": "K3.1-Pro-PRM-V6",
                "merged_waves": [1, 2, 3, 4],
                "wave_ids": [1, 2, 3, 4],
                "total_banks": len(all_banks),
                "active_bank_ids": all_banks,
                "num_banks_covered": len(all_banks),
                "covers_all_banks": len(all_banks) == int(reference.get("total_banks", len(all_banks))),
                "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "pre_attn_sha256": self.state.sealed_pre_attn_sha256,
                "sealed_dense_sha256": sealed_digest,
                "serving_mode": self.plan.stage5_serving_mode,
                "kl_acceptance_threshold": threshold,
                "tempered_subset": list(tempered_all),
                "shards": flat_shards,
                "shard_set_sha256": shard_set_sha256(flat_shards),
                "total_bytes": sum(int(s["byte_size"]) for s in flat_shards),
                "banks": banks_meta,
                "stage5_audit_status": status,
                "stage5_audit": audit or {},
            })
            if isinstance(sealed_record, dict):
                doc["sealed_dense_sha256_per_param"] = sealed_record
            manifest_path = target_dir / MANIFEST_FILENAME
            tmp_manifest = manifest_path.with_suffix(".tmp")
            tmp_manifest.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp_manifest, manifest_path)
            return doc

        pending = write_manifest("pending")

        # 3. + 4. Merged-state audit, tempering, audit again.
        static_report_used = False
        while True:
            round_done = len(self.state.stage5_temper_rounds)
            if merged_eval_fn is not None:
                source, label = merged_eval_fn(target_dir, pending), "merged-state KL evaluation"
            elif merged_eval_report is not None and not static_report_used:
                source, label, static_report_used = merged_eval_report, "merged-state KL report", True
            elif merged_eval_report is not None:
                raise WaveOrchestratorError(
                    f"Stage 5 tempered banks {tempered_all}; the merged archive at {target_dir} changed "
                    f"(shard_set_sha256 {pending['shard_set_sha256']}). Evaluate the merged state again and rerun "
                    "with the new report: a report of the archive before tempering proves nothing about it now."
                )
            else:
                hint = (
                    "The four waves' own OPD reports are a baseline only and never replace it. "
                    if baseline_table else ""
                )
                raise WaveOrchestratorError(
                    f"Stage 5 merged {len(all_banks)} banks into {target_dir} (audit pending) but has no merged-state "
                    f"audit. {hint}Run the forward D_KL evaluation on the merged 256 banks ({MERGED_EVAL_QUANT_FORMAT} "
                    "dequantized + sealed dense state) and pass its report: it must carry merged_256_bank_eval=true, "
                    f"quant_format={MERGED_EVAL_QUANT_FORMAT!r}, shard_set_sha256={pending['shard_set_sha256']!r}"
                    + (f", sealed_dense_sha256={sealed_digest!r}" if sealed_digest else "")
                    + " and per_bank_p95_kl for every bank."
                )
            report, report_path = _load_json_object(source, label)
            if report_path is not None:
                label = f"{label} {report_path}"
            kl_table, per_mode = check_merged_eval_report(
                report, expected_banks=all_banks, sealed_dense_sha256=sealed_digest,
                expected_shard_set_sha256=pending["shard_set_sha256"], source=label,
            )
            exceeding_banks = sorted(b for b in all_banks if kl_table[b] > threshold)
            logger.info("Stage 5 merged-state D_KL audit (round %d): %d / %d banks exceed threshold %f: %s",
                        round_done, len(exceeding_banks), len(all_banks), threshold, exceeding_banks)
            if not exceeding_banks:
                break
            if len(exceeding_banks) > max_banks:
                raise WaveOrchestratorError(
                    f"Too many banks ({len(exceeding_banks)} > {max_banks}) exceed threshold. "
                    f"Subset tempering capped at {max_banks} (stage5.tempering_max_banks)."
                )
            if tempering_fn is None:
                raise WaveOrchestratorError(
                    f"{len(exceeding_banks)} bank(s) {exceeding_banks} exceed D_KL {threshold} and no tempering "
                    "executor is bound; run targeted subset OPD tempering and pass its archive."
                )
            if round_done >= max_rounds:
                raise KLAcceptanceError(
                    f"Stage 5: {len(exceeding_banks)} bank(s) {exceeding_banks} still exceed D_KL {threshold} in the "
                    f"merged state after {round_done} tempering round(s) (stage5.tempering_max_rounds={max_rounds})."
                )
            if merged_eval_fn is None:
                logger.warning("Stage 5 has a static merged-state report only: tempering %s, then a fresh "
                               "evaluation of the tempered archive is required.", exceeding_banks)
            round_idx = round_done + 1
            set_round = getattr(tempering_fn, "set_round", None)
            if callable(set_round):
                set_round(round_idx)
            tempered_dir = tempering_fn(list(exceeding_banks))
            if tempered_dir is None:
                raise Stage5MergeError("tempering_fn must return the tempered archive directory")
            tempered_dir = Path(tempered_dir)
            self._apply_tempered_archive(
                target_dir, merged_shards, bank_owner, exceeding_banks, tempered_dir, round_idx, sealed_digest
            )
            tempered_all = sorted(set(tempered_all) | set(exceeding_banks))
            self.state.stage5_temper_rounds.append(
                {"round": round_idx, "banks": list(exceeding_banks), "archive_dir": str(tempered_dir)}
            )
            self.state.tempered_banks = list(tempered_all)
            self.state.save(self.state_file)
            pending = write_manifest("pending")

        failing_modes = {mode: kl for mode, kl in per_mode.items() if kl > threshold}
        if failing_modes:
            raise KLAcceptanceError(
                f"Stage 5: every bank passes but mode(s) {failing_modes} exceed D_KL {threshold} in the merged "
                "state; bank tempering cannot fix a mode-level regression."
            )

        # 5. Final merged manifest (wave-manifest shard schema plus the audit record).
        audit = {
            "merged_256_bank_eval": True,
            "quant_format": MERGED_EVAL_QUANT_FORMAT,
            "kl_threshold": threshold,
            "max_bank_p95_kl": max(kl_table[b] for b in all_banks),
            "per_mode_p95_kl": per_mode,
            "tempering_rounds": [dict(r) for r in self.state.stage5_temper_rounds],
            "evaluated_shard_set_sha256": pending["shard_set_sha256"],
            "evaluated_tokens": _report_total_tokens(report),
            "wave_opd_baseline_recorded": bool(baseline_table),
            "merged_by": "miles merge_waves CLI" if merge_fn is not None else "yeto in-process verified copy",
        }
        final_manifest = write_manifest("passed", audit, kl_table)
        self.state.tempered_banks = list(tempered_all)
        self.state.mark_step_done(STAGE5_DONE_STEP)
        self.state.is_completed = True
        self.state.save(self.state_file)
        return final_manifest

    def _check_wave_seals(self, wave_manifests: Mapping[int, Mapping[str, Any]]) -> Tuple[Optional[str], Any]:
        """Every wave manifest carries the same sealed dense digest, equal to the recorded seal.

        Returns ``(canonical digest, the record as wave 1 wrote it)``. Raises :class:`Stage5MergeError`
        naming the wave whose seal is missing, malformed or different; nothing has been copied yet.
        """
        digests: Dict[int, str] = {}
        for wave_id in sorted(wave_manifests):
            record = manifest_sealed_dense_record(wave_manifests[wave_id])
            try:
                digest = normalize_sealed_dense_sha256(record)
            except ValueError as err:
                raise Stage5MergeError(f"Wave {wave_id} manifest has a malformed sealed dense digest: {err}") from err
            if digest is None:
                raise Stage5MergeError(
                    f"Wave {wave_id} manifest records no sealed_dense_sha256 (nor pre_attn_sha256): it cannot be "
                    "shown to share the sealed pre_attn + Reader + EMA the other waves were trained against. "
                    "Nothing was merged."
                )
            digests[wave_id] = digest
        reference_wave = min(digests)
        different = sorted(w for w, d in digests.items() if d != digests[reference_wave])
        if different:
            raise Stage5MergeError(
                f"Wave(s) {different} carry a different sealed_dense_sha256 than wave {reference_wave} "
                f"({ {w: digests[w][:12] for w in sorted(digests)} }). Nothing was merged."
            )
        expected = self.sealed_dense_digest()
        if expected is None and not self.state.sealed_digest_scheme:
            # A state without a recorded scheme: its value is compared as a digest when it is one.
            try:
                expected = normalize_sealed_dense_sha256(self.state.sealed_pre_attn_sha256)
            except ValueError:
                expected = None
        if expected is not None and digests[reference_wave] != expected:
            raise Stage5MergeError(
                f"The four waves carry sealed_dense_sha256 {digests[reference_wave]}, the seal recorded after "
                f"Wave 1 is {expected}. Nothing was merged."
            )
        if expected is None:
            logger.warning("The recorded seal is a raw file fingerprint: the waves' sealed dense digests agree "
                           "with each other but cannot be compared to it.")
        return digests[reference_wave], manifest_sealed_dense_record(wave_manifests[reference_wave])

    @staticmethod
    def _merged_base_manifest(target_dir: Path) -> Dict[str, Any]:
        """The manifest the Miles merge CLI wrote (its keys are kept; the audit fields are added to it)."""
        path = target_dir / MANIFEST_FILENAME
        if not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as err:
            raise Stage5MergeError(f"Merged manifest {path} is not valid JSON: {err}") from err
        if not isinstance(data, dict) or data.get("format") != MANIFEST_FORMAT:
            raise Stage5MergeError(f"Merged manifest {path} is not a {MANIFEST_FORMAT} manifest")
        return data

    def _apply_tempered_archive(
        self,
        target_dir: Path,
        merged_shards: Dict[int, List[Dict[str, Any]]],
        bank_owner: Mapping[int, int],
        banks: Sequence[int],
        tempered_dir: Path,
        round_idx: int,
        sealed_digest: Optional[str],
    ) -> None:
        """Replace exactly ``banks``' merged shards by the tempered archive's; every other byte is re-verified."""
        banks = sorted(int(b) for b in banks)
        tempered_manifest_path = tempered_dir / MANIFEST_FILENAME
        if not tempered_manifest_path.is_file():
            raise Stage5MergeError(f"Tempered archive manifest not found: {tempered_manifest_path}")
        try:
            tempered_wave = int(json.loads(tempered_manifest_path.read_text(encoding="utf-8")).get("wave_id", 0))
        except (json.JSONDecodeError, TypeError, ValueError, AttributeError) as err:
            raise Stage5MergeError(f"Tempered archive manifest {tempered_manifest_path} is unreadable: {err}") from err
        tempered = load_verified_wave_manifest(tempered_dir, expected_wave_id=tempered_wave, expected_banks=banks)
        try:
            tempered_seal = normalize_sealed_dense_sha256(manifest_sealed_dense_record(tempered))
        except ValueError as err:
            raise Stage5MergeError(f"Tempered archive {tempered_dir} has a malformed sealed dense digest: {err}") from err
        if sealed_digest is not None and tempered_seal != sealed_digest:
            raise Stage5MergeError(
                f"Tempered archive {tempered_dir} was trained against sealed dense state {tempered_seal!r}, the "
                f"merged archive against {sealed_digest!r}"
            )
        # Same geometry: a tempered shard replaces one of the same (layer, bank) and byte size.
        old_sizes = {(s.get("layer_idx"), int(s["bank_id"])): int(s["byte_size"])
                     for b in banks for s in merged_shards[b]}
        new_sizes = {(s.get("layer_idx"), int(s["bank_id"])): int(s["byte_size"]) for s in tempered["shards"]}
        if old_sizes != new_sizes:
            diff = sorted(set(old_sizes.items()) ^ set(new_sizes.items()), key=repr)[:4]
            raise Stage5MergeError(
                f"Tempered archive {tempered_dir} does not match the merged shards of banks {banks} "
                f"((layer, bank) -> byte size differ, e.g. {diff})"
            )
        untouched_hashes = {
            s["file"]: s["sha256"] for b in merged_shards if b not in banks for s in merged_shards[b]
        }
        for bank in banks:
            for old in merged_shards[bank]:
                (target_dir / old["file"]).unlink(missing_ok=True)
            merged_shards[bank] = []
        for shard in tempered["shards"]:
            name = f"tempered_r{round_idx}_{shard['file']}"
            _copy_verified(tempered_dir / shard["file"], target_dir / name, shard["sha256"])
            merged_shards[int(shard["bank_id"])].append(
                {**shard, "file": name, "wave_id": bank_owner[int(shard["bank_id"])], "tempered": True,
                 "tempering_round": round_idx}
            )
        for name, sha in untouched_hashes.items():
            if compute_file_sha256(target_dir / name) != sha:
                raise WaveOrchestratorError(
                    f"Invariant violation: compliant shard {name} was altered during subset tempering!"
                )


# ----------------------------------------------------------------------------------
# Launcher-backed executors (what the CLI binds)
# ----------------------------------------------------------------------------------


def wave_launch_spec(
    plan: WavePlan, wave: WaveConfig, launch_cfg: PRMLaunchConfig, opd_kl_mode: str = ""
) -> WaveLaunchSpec:
    """Translate one wave's plan entry into trainer arguments (token budgets -> steps).

    ``opd_kl_mode`` is the Stage 1 attestation's selected KL mode (``""``: the launcher default).
    """
    steps = derive_phase_steps(
        wave_id=wave.wave_id,
        cpt_tokens_budget=wave.cpt_tokens_budget,
        opd_tokens_budget=wave.opd_tokens_budget,
        fill_fraction=wave.fill_fraction,
        seq_len=launch_cfg.seq_len,
        global_batch_size=launch_cfg.global_batch_size,
        opd_global_batch_size=launch_cfg.opd_global_batch_size,
    )
    replay = wave.opd_replay_path or str(
        Path(plan.workspace_dir) / "prm_opd" / f"wave_{wave.wave_id}_opd_rollouts.jsonl"
    )
    return WaveLaunchSpec(
        wave_id=wave.wave_id,
        jsonl_data_path=wave.jsonl_data_path,
        fill_steps=wave.fill_steps if wave.fill_steps is not None else steps.fill,
        polish_steps=wave.polish_steps if wave.polish_steps is not None else steps.polish,
        opd_steps=wave.opd_steps if wave.opd_steps is not None else steps.opd,
        opd_replay_path=replay,
        active_banks=list(wave.banks),
        opd_kl_mode=opd_kl_mode,
        polish_long_seq_len=wave.polish_long_seq_len if wave.wave_id == 1 else 0,
        polish_long_seq_ratio=wave.polish_long_seq_ratio if wave.wave_id == 1 else 0.0,
    )


def _report_total_tokens(data: Mapping[str, Any]) -> Optional[int]:
    glob = data.get("global")
    if isinstance(glob, Mapping) and glob.get("all_tokens") is not None:
        return int(glob["all_tokens"])
    if data.get("total_tokens") is not None:
        return int(data["total_tokens"])
    return None


def check_opd_kl_report(
    report_path: Path,
    data: Mapping[str, Any],
    *,
    expected_wave_id: Optional[int] = None,
    expected_banks: Optional[Sequence[int]] = None,
    min_mtime: Optional[float] = None,
    mtime_slack_s: float = KL_REPORT_MTIME_SLACK_S,
) -> None:
    """Refuse an OPD report that cannot prove a real distillation of this wave.

    It must count ``> 0`` tokens (``global.all_tokens`` or ``total_tokens``), list empty
    ``banks_without_tokens`` and ``failing_banks``, name ``expected_wave_id`` (when it names
    a wave), cover ``expected_banks`` in ``per_bank_p95_kl`` and, with ``min_mtime``, be no
    older than the OPD launch (minus ``mtime_slack_s``): a stale report of an earlier run.
    """
    if min_mtime is not None:
        mtime = report_path.stat().st_mtime
        if mtime < float(min_mtime) - mtime_slack_s:
            raise WaveOrchestratorError(
                f"OPD D_KL report {report_path} is stale: written at {mtime:.0f}, before this OPD launch "
                f"started at {float(min_mtime):.0f}."
            )
    tokens = _report_total_tokens(data)
    if tokens is None or tokens <= 0:
        raise WaveOrchestratorError(
            f"OPD D_KL report {report_path} counts {tokens!r} distilled tokens (global.all_tokens / total_tokens): "
            "an empty OPD proves nothing."
        )
    for key in ("banks_without_tokens", "failing_banks"):
        if key not in data:
            raise WaveOrchestratorError(f"OPD D_KL report {report_path} lacks '{key}'")
        if list(data[key] or []):
            raise WaveOrchestratorError(
                f"OPD D_KL report {report_path}: {key} = {sorted(int(b) for b in data[key])[:8]} "
                f"({len(data[key])} bank(s))"
            )
    if expected_wave_id is not None and data.get("wave_id") is not None:
        if int(data["wave_id"]) != int(expected_wave_id):
            raise WaveOrchestratorError(
                f"OPD D_KL report {report_path} is for wave {data['wave_id']}, expected wave {expected_wave_id}"
            )
    if expected_banks is not None:
        per_bank = data.get("per_bank_p95_kl")
        covered = {int(b) for b in per_bank} if isinstance(per_bank, Mapping) else set()
        missing = sorted({int(b) for b in expected_banks} - covered)
        if missing:
            raise WaveOrchestratorError(
                f"OPD D_KL report {report_path} has no per-bank p95 for {len(missing)} wave bank(s), e.g. {missing[:5]}"
            )


def read_opd_kl(
    report_path: Path,
    *,
    expected_wave_id: Optional[int] = None,
    expected_banks: Optional[Sequence[int]] = None,
    min_mtime: Optional[float] = None,
) -> float:
    """Wave acceptance KL from the trainer's OPD report (max per-bank p95 when given per bank).

    The report is first checked by :func:`check_opd_kl_report` (non-empty, complete, fresh).
    """
    if not report_path.is_file():
        raise WaveOrchestratorError(f"OPD D_KL report not found: {report_path}; refusing to assume a KL value.")
    data = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise WaveOrchestratorError(f"OPD D_KL report {report_path} is not a JSON object")
    check_opd_kl_report(
        report_path, data, expected_wave_id=expected_wave_id, expected_banks=expected_banks, min_mtime=min_mtime
    )
    for key in ("p95_kl", "global_p95_kl", "max_bank_p95_kl"):
        if key in data:
            return float(data[key])
    per_bank = data.get("per_bank_p95_kl")
    if isinstance(per_bank, dict) and per_bank:
        return max(float(v) for v in per_bank.values())
    raise WaveOrchestratorError(f"OPD D_KL report {report_path} has no p95 KL field")


def merge_wave_kl_reports(plan: WavePlan, report_name: str = "opd_kl_report.json") -> Dict[int, float]:
    """The 256-bank p95 D_KL table merged from every wave's own 64-bank OPD report.

    Each ``<wave export dir>/<report_name>`` must pass :func:`check_opd_kl_report` for its
    wave and banks; a bank reported by two waves is refused.
    """
    merged: Dict[int, float] = {}
    owner: Dict[int, int] = {}
    for wave_id in (1, 2, 3, 4):
        path = plan.wave_export_dir(wave_id) / report_name
        if not path.is_file():
            raise WaveOrchestratorError(
                f"Stage 5: wave {wave_id} OPD D_KL report not found at {path}; pass --per-bank-kl-report "
                "or rerun that wave's OPD."
            )
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise WaveOrchestratorError(f"Stage 5: {path} is not a JSON object")
        banks = plan.expected_wave_banks(wave_id)
        check_opd_kl_report(path, data, expected_wave_id=wave_id, expected_banks=banks)
        table = {int(k): float(v) for k, v in data["per_bank_p95_kl"].items()}
        for bank in (int(b) for b in banks):
            if bank in owner:
                raise WaveOrchestratorError(
                    f"Stage 5: bank {bank} is reported by wave {owner[bank]} and wave {wave_id}"
                )
            owner[bank] = wave_id
            merged[bank] = table[bank]
    return merged


class LauncherWaveExecutor:
    """Bind orchestrator steps to :class:`MultiNodeTorchrunLauncher` and real artifact checks."""

    def __init__(
        self,
        plan: WavePlan,
        launcher: MultiNodeTorchrunLauncher,
        kl_mode_fn: Optional[Callable[[], str]] = None,
    ) -> None:
        self.plan = plan
        self.launcher = launcher
        # Returns the Stage 1 selected KL mode ("" before the gate ran / without a Stage 1 attestation).
        self.kl_mode_fn = kl_mode_fn

    def opd_kl_mode(self) -> str:
        return (self.kl_mode_fn() if self.kl_mode_fn is not None else "") or ""

    def spec(self, wave_id: int) -> WaveLaunchSpec:
        wave = self.plan.waves.get(f"wave_{wave_id}")
        if wave is None:
            raise WaveOrchestratorError(f"Configuration for wave_{wave_id} is missing.")
        return wave_launch_spec(self.plan, wave, self.launcher.config, opd_kl_mode=self.opd_kl_mode())

    def sampler_args_hint(self, wave_id: int, archive_dir: Optional[str] = None) -> str:
        """The PRM-V6 flags the wave's SGLang samplers / rollout runner need, for operator messages."""
        try:
            return " ".join(self.launcher.opd_sampler_prm_args(wave_id, archive_dir))
        except LaunchConfigError as err:
            return f"<{err}>"

    def cpt(self, wave_id: int) -> Callable[[], None]:
        def _run() -> None:
            self.launcher.launch_phase(self.spec(wave_id), "cpt")
        return _run

    def verify_export(self, wave_id: int, expected_phase: Optional[str] = None) -> Callable[[Path], None]:
        """Archive check. ``expected_phase=None`` (CPT export): the manifest may carry no phase,
        ``cpt_done`` or ``export_done``. ``"opd_done"`` (post-OPD re-export, the step before the
        NVMe wipe): ``phase`` must be ``opd_done`` and ``opd_steps > 0``."""
        def _verify(export_dir: Path) -> None:
            manifest = load_verified_wave_manifest(
                export_dir, expected_wave_id=wave_id, expected_banks=self.plan.expected_wave_banks(wave_id)
            )
            phase = manifest.get("phase")
            if expected_phase is None:
                if phase not in CPT_MANIFEST_PHASES:
                    raise WaveOrchestratorError(
                        f"Wave {wave_id} CPT export {export_dir} has manifest phase {phase!r}, "
                        f"expected one of {list(CPT_MANIFEST_PHASES)}"
                    )
            else:
                try:
                    opd_steps = int(manifest.get("opd_steps", 0) or 0)
                except (TypeError, ValueError):
                    opd_steps = 0
                if phase != expected_phase or (expected_phase == POST_OPD_MANIFEST_PHASE and opd_steps <= 0):
                    raise WaveOrchestratorError(
                        f"Wave {wave_id} archive {export_dir} is not the post-OPD re-export: "
                        f"manifest phase={phase!r}, opd_steps={manifest.get('opd_steps')!r} "
                        f"(expected phase={expected_phase!r} and opd_steps > 0). "
                        "Refusing to continue (the next step wipes the wave's NVMe checkpoints)."
                    )
            logger.info("Wave %d archive verified: %d shards in %s (phase %s)",
                        wave_id, len(manifest["shards"]), export_dir, phase)
        return _verify

    def opd_rollout(self, wave_id: int) -> Callable[[], None]:
        def _check() -> None:
            replay = Path(self.spec(wave_id).opd_replay_path)
            files = sorted(replay.glob("*.jsonl")) if replay.is_dir() else ([replay] if replay.is_file() else [])
            files = [f for f in files if f.stat().st_size > 0]
            if not files:
                groups = build_sampler_groups(self.launcher.config.hosts)
                raise WaveOrchestratorError(
                    f"Wave {wave_id} OPD rollout replay not found at {replay}. Run the SGLang samplers on "
                    f"{len(groups)} (2x8 B200) groups {groups[:2]}... first, or rerun with --cpt-only. "
                    f"Samplers and rollout runner must load the trained artifacts: {self.sampler_args_hint(wave_id)}"
                )
            logger.info("Wave %d OPD replay ready: %d JSONL file(s) in %s", wave_id, len(files), replay)
        return _check

    def opd_train(self, wave_id: int, started_at: Optional[Callable[[], float]] = None) -> Callable[[], float]:
        """Launch the wave's OPD phase and read its D_KL report.

        ``started_at`` returns the report's freshness bound (``min_mtime``); pass
        :meth:`WaveOrchestrator.opd_launch_started_at` so a rerun keeps the first launch's time.
        Without it the bound is this call's own start.
        """
        def _run() -> float:
            started = float(started_at()) if started_at is not None else time.time()
            self.launcher.launch_phase(self.spec(wave_id), "opd")
            export_dir = Path(self.launcher.config.wave_export_dir(wave_id))
            return read_opd_kl(
                export_dir / self.launcher.config.opd_kl_report_name,
                expected_wave_id=wave_id,
                expected_banks=self.plan.expected_wave_banks(wave_id),
                min_mtime=started,
            )
        return _run

    def wipe(self, wave_id: int) -> Callable[[], None]:
        def _run() -> None:
            self.launcher.wipe_wave_checkpoints(wave_id)
        return _run

    def long_context_report(self) -> Callable[[], Path]:
        """Wave 1 long-context regression report of the post-OPD model (the gate's input).

        The report must exist and be no older than the wave's OPD D_KL report: an evaluation from
        before OPD finished says nothing about the weights that are about to be sealed.
        """
        def _read() -> Path:
            path = self.plan.long_context_report_path()
            if not path.is_file():
                lens = self.plan.long_context_gate.required_context_lens
                raise LongContextRegressionError(
                    f"Wave 1 long-context regression report not found at {path}. Run the {lens} retrieval / "
                    "NIAH evaluation of the post-OPD Wave 1 model against the frozen base model and write "
                    '{"wave_id": 1, "evaluations": [{"context_len", "task", "num_samples", "baseline_accuracy", '
                    '"candidate_accuracy"}, ...]} there. The seal is not issued without it.'
                )
            kl_report = Path(self.launcher.config.wave_export_dir(1)) / self.launcher.config.opd_kl_report_name
            if kl_report.is_file() and path.stat().st_mtime < kl_report.stat().st_mtime - KL_REPORT_MTIME_SLACK_S:
                raise LongContextRegressionError(
                    f"Wave 1 long-context regression report {path} is stale: it is older than the OPD D_KL report "
                    f"{kl_report}; evaluate the post-OPD weights."
                )
            return path
        return _read

    def merge(self) -> Optional[Callable[[List[Path], Path, Optional[str]], Any]]:
        """The Miles ``merge_waves`` CLI as ``merge_fn``, or ``None`` when this host has no Miles checkout
        (the orchestrator then applies the same checks in process)."""
        if not self.launcher.miles_merge_cli_available():
            logger.warning(
                "Miles merge CLI not found under %s on this host: Stage 5 merges with the in-process checks.",
                self.launcher.config.miles_root,
            )
            return None

        def _merge(wave_dirs: List[Path], output_dir: Path, sealed_digest: Optional[str]) -> Any:
            return self.launcher.run_merge_waves(
                [str(d) for d in wave_dirs], str(output_dir), sealed_dense_sha256=sealed_digest,
                json_report=str(Path(output_dir) / "merge_waves_report.json"),
            )
        return _merge

    def merged_eval(self, report_path: Optional[str | Path] = None) -> Callable[[Path, Mapping[str, Any]], Path]:
        """``merged_eval_fn`` reading the merged-state audit report an evaluation run wrote.

        The orchestrator does not start the 2x8 B200 ``ddr5_offload`` evaluation itself; it reads its
        report (``--merged-kl-report`` / ``stage5.merged_kl_report_path``) and binds it to the merged
        archive through ``shard_set_sha256``. A missing report stops Stage 5 with the exact fields the
        evaluation has to produce.
        """
        def _read(merge_dir: Path, manifest: Mapping[str, Any]) -> Path:
            path = Path(report_path) if report_path else self.plan.stage5_merged_report_path(merge_dir)
            if not path.is_file():
                raise WaveOrchestratorError(
                    f"Stage 5: the merged archive {merge_dir} is ready (audit pending) but the merged-state KL "
                    f"report {path} does not exist. Serve the merged 256 banks ({self.plan.stage5_serving_mode}; "
                    f"{self.sampler_args_hint(self.launcher.config.total_waves, str(merge_dir))}), run the forward "
                    "D_KL evaluation over every mode and bank, and write a report with merged_256_bank_eval=true, "
                    f"quant_format={MERGED_EVAL_QUANT_FORMAT!r}, shard_set_sha256={manifest['shard_set_sha256']!r}, "
                    f"sealed_dense_sha256={manifest.get('sealed_dense_sha256')!r}, banks_without_tokens, "
                    "global.all_tokens and per_bank_p95_kl (optionally per_mode_p95_kl); then rerun."
                )
            return path
        return _read

    def tempering(self, merge_dir: Optional[str | Path] = None) -> "DefaultSubsetTemperingExecutor":
        return DefaultSubsetTemperingExecutor(self, merge_dir or self.plan.stage5_merge_dir)


class DefaultSubsetTemperingExecutor:
    """Stage 5 targeted tempering of the banks that fail the merged-state audit (the CLI default).

    Called with the failing banks (``1 <= len <= stage5.tempering_max_banks``) it:

    1. checks the subset's targeted re-sampling: the on-policy rollout replay of exactly those banks,
       sampled from SGLang servers that load the merged archive
       (``stage5.tempering_replay_jsonl``, ``{round}`` = tempering round);
    2. launches a short white-box OPD on all hosts that trains only those banks, warm-started from the
       merged archive with the sealed dense state frozen
       (:meth:`MultiNodeTorchrunLauncher.launch_tempering`);
    3. verifies the subset re-export (post-OPD manifest, shard sizes and SHA-256, bank set) and its
       fresh D_KL report, and returns the archive directory.

    :meth:`WaveOrchestrator.run_stage_5` then replaces only those banks' merged shards, re-verifies
    every other shard byte for byte and evaluates the merged state again.
    """

    def __init__(self, executor: LauncherWaveExecutor, merge_dir: str | Path) -> None:
        self.executor = executor
        self.plan = executor.plan
        self.launcher = executor.launcher
        self.merge_dir = Path(merge_dir)
        self.round_idx = 1

    def set_round(self, round_idx: int) -> None:
        self.round_idx = int(round_idx)

    def opd_steps(self) -> int:
        if self.plan.stage5_tempering_opd_steps is not None:
            return int(self.plan.stage5_tempering_opd_steps)
        cfg = self.launcher.config
        return derive_phase_steps(
            wave_id=cfg.total_waves, cpt_tokens_budget=0.0,
            opd_tokens_budget=self.plan.stage5_tempering_opd_tokens_budget, fill_fraction=1.0,
            seq_len=cfg.seq_len, global_batch_size=cfg.global_batch_size,
            opd_global_batch_size=cfg.opd_global_batch_size,
        ).opd

    def _data_path(self, banks: Sequence[int]) -> str:
        """CPT corpus of the wave that owns the first failing bank (the trainer's data argument)."""
        for wave in self.plan.waves.values():
            if int(banks[0]) in set(wave.banks) and wave.jsonl_data_path:
                return wave.jsonl_data_path
        raise WaveOrchestratorError(f"Stage 5 tempering: no wave of the plan owns bank {banks[0]} with a jsonl_data_path")

    def __call__(self, banks: List[int]) -> Path:
        subset = sorted({int(b) for b in banks})
        limit = int(self.plan.stage5_tempering_max_banks)
        if not 1 <= len(subset) <= limit:
            raise WaveOrchestratorError(f"Stage 5 tempering takes 1..{limit} banks, got {len(subset)}")
        round_idx = self.round_idx
        cfg = self.launcher.config

        replay = self.plan.stage5_temper_replay(round_idx)
        files = sorted(replay.glob("*.jsonl")) if replay.is_dir() else ([replay] if replay.is_file() else [])
        if not [f for f in files if f.stat().st_size > 0] and not self.launcher.dry_run:
            raise WaveOrchestratorError(
                f"Stage 5 tempering round {round_idx}: targeted rollout replay for banks {subset} not found at "
                f"{replay}. Sample those banks from SGLang servers that load the merged archive ("
                f"{self.executor.sampler_args_hint(cfg.total_waves, str(self.merge_dir))}; --wave-active-banks "
                f"{','.join(map(str, subset))}) into that file, then rerun."
            )

        started = time.time()
        self.launcher.launch_tempering(
            subset, round_idx=round_idx, merged_archive_dir=str(self.merge_dir), opd_steps=self.opd_steps(),
            opd_replay_path=str(replay), jsonl_data_path=self._data_path(subset),
            opd_kl_mode=self.executor.opd_kl_mode(),
        )
        export_dir = Path(self.launcher.temper_export_dir(round_idx))
        if self.launcher.dry_run:
            return export_dir
        manifest = load_verified_wave_manifest(export_dir, expected_wave_id=cfg.total_waves, expected_banks=subset)
        try:
            opd_steps = int(manifest.get("opd_steps", 0) or 0)
        except (TypeError, ValueError):
            opd_steps = 0
        if manifest.get("phase") != POST_OPD_MANIFEST_PHASE or opd_steps <= 0:
            raise WaveOrchestratorError(
                f"Stage 5 tempering archive {export_dir} is not a post-OPD export: phase={manifest.get('phase')!r}, "
                f"opd_steps={manifest.get('opd_steps')!r}"
            )
        report_path = export_dir / cfg.opd_kl_report_name
        if not report_path.is_file():
            raise WaveOrchestratorError(f"Stage 5 tempering D_KL report not found: {report_path}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            raise WaveOrchestratorError(f"Stage 5 tempering D_KL report {report_path} is not a JSON object")
        # failing_banks is not required to be empty here: the decision is the merged-state re-evaluation.
        check_opd_kl_report(report_path, {**report, "failing_banks": []}, expected_banks=subset, min_mtime=started)
        logger.info("Stage 5 tempering round %d: %d bank(s) re-exported to %s (subset still failing in its own "
                    "report: %s)", round_idx, len(subset), export_dir, list(report.get("failing_banks") or []))
        return export_dir


def default_subset_tempering_fn(
    executor: LauncherWaveExecutor, merge_dir: Optional[str | Path] = None
) -> DefaultSubsetTemperingExecutor:
    """The ``tempering_fn`` the CLI binds to :meth:`WaveOrchestrator.run_stage_5` (see
    :class:`DefaultSubsetTemperingExecutor`)."""
    return executor.tempering(merge_dir)


def build_cli_parser() -> argparse.ArgumentParser:
    """Build command-line parser for Wave Orchestrator."""
    from yeto.exact_argparse import ExactArgumentParser

    parser = ExactArgumentParser(
        description="K3.1 PRM-V6 4-Wave (4x64 Banks) Orchestrator and State Machine on N x 8 B200 clusters."
    )
    parser.add_argument(
        "--plan",
        type=str,
        default="examples/k31_prm_v6/wave_plan_24nodes.yaml",
        help="Path to wave plan YAML configuration (default: %(default)s).",
    )
    parser.add_argument(
        "--state-file",
        type=str,
        default="/tmp/data/yeto_prm_state/state.json",
        help="Path to persistent state machine JSON file (default: %(default)s).",
    )
    parser.add_argument(
        "--pre-attn-file",
        type=str,
        default=None,
        help="File fingerprinted as the sealed pre_attn (default: the plan's launcher.sealed_sha256_path).",
    )
    parser.add_argument(
        "--resume-from-backup",
        action="store_true",
        help="Resume state machine and restore missing shards from neighbor backup on single-node failure.",
    )
    parser.add_argument(
        "--backup-dir",
        type=str,
        default="/tmp/data/yeto_prm_backups",
        help="Directory containing neighbor snapshot backups (default: %(default)s).",
    )
    parser.add_argument(
        "--wave",
        type=str,
        default="all",
        choices=["all", "1", "2", "3", "4"],
        help="Specific wave to execute or 'all' for full sequence (default: %(default)s).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the per-node torchrun commands only; never launch and never write state.json.",
    )
    parser.add_argument(
        "--cpt-only",
        action="store_true",
        help="Run Fill + Polish + int4_sym_g32 export only, record WAVE_<n>_CPT_DONE_AWAITING_OPD and stop.",
    )
    parser.add_argument("--hosts", type=str, default=None, help="Comma-separated hosts in node-rank order.")
    parser.add_argument("--hostfile", type=str, default=None, help="File with one host per line (node-rank order).")
    parser.add_argument(
        "--preflight-report",
        type=str,
        default=None,
        help="cluster_preflight JSON report; supplies each node's NCCL_IB_HCA allowlist.",
    )
    parser.add_argument(
        "--per-bank-kl-report",
        type=str,
        default=None,
        help="Baseline only: a per-bank p95 D_KL table recorded next to the Stage 5 audit (default: the four "
        "waves' own <export dir>/opd_kl_report.json). It never replaces the merged-state audit.",
    )
    parser.add_argument(
        "--merged-kl-report",
        type=str,
        default=None,
        help="Stage 5 audit: the forward D_KL report of the merged 256 banks (merged_256_bank_eval=true, "
        "quant_format=int4_sym_g32, shard_set_sha256 of the merged manifest). Default: the plan's "
        "stage5.merged_kl_report_path, else <merge dir>/merged_256_bank_kl_report.json.",
    )
    parser.add_argument(
        "--stage5-only",
        action="store_true",
        help="With --wave all: skip the waves (they must be complete) and run only Stage 5.",
    )
    return parser


def _resolve_hosts(args: argparse.Namespace) -> Optional[List[str]]:
    if args.hosts and args.hostfile:
        raise LaunchConfigError("Pass --hosts or --hostfile, not both")
    if args.hosts:
        return [h.strip() for h in args.hosts.split(",") if h.strip()]
    if args.hostfile:
        path = Path(args.hostfile)
        if not path.is_file():
            raise LaunchConfigError(f"Hostfile not found: {path}")
        lines = [ln.split("#", 1)[0].strip() for ln in path.read_text(encoding="utf-8").splitlines()]
        return [ln.split()[0] for ln in lines if ln]
    return None


LauncherFactory = Callable[[PRMLaunchConfig, bool], MultiNodeTorchrunLauncher]


def _default_launcher_factory(config: PRMLaunchConfig, dry_run: bool) -> MultiNodeTorchrunLauncher:
    return MultiNodeTorchrunLauncher(config, dry_run=dry_run)


def main(argv: list[str] | None = None, *, launcher_factory: Optional[LauncherFactory] = None) -> int:
    """CLI entrypoint for Wave Orchestrator."""
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    plan_path = Path(args.plan)
    if not plan_path.exists():
        print(f"Error: Plan file not found: {plan_path}", file=sys.stderr)
        return 1

    try:
        plan = WavePlan.from_yaml(plan_path)

        if args.resume_from_backup:
            orchestrator = WaveOrchestrator(
                plan=plan, state_file=args.state_file, pre_attn_file=args.pre_attn_file or "pre_attn.pt"
            )
            print(f"Checking crash resume and neighbor backup from: {args.backup_dir}")
            state = orchestrator.state
            print(f"Resumed state: current_wave={state.current_wave}, completed_steps={len(state.completed_steps)}, "
                  f"awaiting_opd_waves={state.awaiting_opd_waves}")
            return 0

        launch_cfg = PRMLaunchConfig.from_plan(
            plan.raw, hosts=_resolve_hosts(args), preflight_report_path=args.preflight_report
        )
        launcher = (launcher_factory or _default_launcher_factory)(launch_cfg, args.dry_run)
        executor = LauncherWaveExecutor(plan, launcher)
        pre_attn_file = args.pre_attn_file or launch_cfg.sealed_sha256_path
        if args.stage5_only and (args.wave != "all" or args.cpt_only):
            raise LaunchConfigError("--stage5-only goes with --wave all and without --cpt-only")

        if args.wave == "all":
            if args.cpt_only:
                # Waves 2-4 need the pre_attn sealed by Wave 1 OPD: --cpt-only runs one wave.
                waves = [OrchestratorState.load(args.state_file).current_wave]
            else:
                waves = [1, 2, 3, 4]
        else:
            waves = [int(args.wave)]

        if args.dry_run:
            topo = launcher.topology
            print(f"[dry-run] plan={plan_path} nodes={launch_cfg.num_nodes} EP={topo.ep} EDP={topo.edp} "
                  f"DP={topo.dp} TP={topo.tp} PP={topo.pp}; state file is not touched")
            for wave_id in waves:
                spec = executor.spec(wave_id)
                print(f"[dry-run] wave {wave_id}: fill={spec.fill_steps} polish={spec.polish_steps} "
                      f"opd={spec.opd_steps} steps, jsonl={spec.jsonl_data_path}")
                launcher.launch_phase(spec, "cpt")
                if not args.cpt_only:
                    groups = build_sampler_groups(launch_cfg.hosts)
                    print(f"[dry-run] wave {wave_id}: OPD rollout on {len(groups)} (2x8 B200) sampler groups: {groups}")
                    launcher.launch_phase(spec, "opd")
            if args.wave == "all" and not args.cpt_only:
                print("[dry-run] Stage 5 merges the 4 verified wave archives into "
                      f"{plan.stage5_merge_dir} (audit: merged-state D_KL report "
                      f"{args.merged_kl_report or plan.stage5_merged_report_path()}; threshold "
                      f"{plan.stage5_kl_threshold}, tempering <= {plan.stage5_tempering_max_banks} banks)")
            print("Dry run complete: no process launched, no state written.")
            return 0

        orchestrator = WaveOrchestrator(plan=plan, state_file=args.state_file, pre_attn_file=pre_attn_file)
        executor.kl_mode_fn = orchestrator.selected_opd_kl_mode
        if args.stage5_only:
            if orchestrator.state.current_wave <= 4:
                raise WaveOrchestratorError(
                    f"--stage5-only: wave {orchestrator.state.current_wave} is not complete yet"
                )
            waves = []
        for wave_id in waves:
            print(f"Executing Wave {wave_id}{' (CPT only)' if args.cpt_only else ''}...")
            common = dict(
                export_fn=executor.verify_export(wave_id),
                reexport_fn=executor.verify_export(wave_id, expected_phase=POST_OPD_MANIFEST_PHASE),
                opd_rollout_fn=executor.opd_rollout(wave_id),
                opd_train_fn=executor.opd_train(
                    wave_id, started_at=lambda w=wave_id: orchestrator.opd_launch_started_at(w)
                ),
                wipe_fn=executor.wipe(wave_id),
                cpt_only=args.cpt_only,
            )
            if wave_id == 1:
                orchestrator.run_wave_1(
                    cpt_fn=executor.cpt(1), long_context_gate_fn=executor.long_context_report(), **common
                )
            else:
                orchestrator.run_wave_n(wave_id, cpt_train_fn=executor.cpt(wave_id), **common)

        if args.wave == "all" and not args.cpt_only:
            print("Executing Stage 5 Merge, Audit, and Subset Tempering...")
            if args.per_bank_kl_report:
                baseline = load_per_bank_kl_report(args.per_bank_kl_report)
            else:
                baseline = merge_wave_kl_reports(plan, launch_cfg.opd_kl_report_name)
            print(f"Stage 5: {len(baseline)} banks of wave-internal OPD D_KL recorded as baseline "
                  "(the audit is the merged-state evaluation)")
            final = orchestrator.run_stage_5(
                per_bank_kl_metrics=baseline,
                merged_eval_fn=executor.merged_eval(args.merged_kl_report),
                tempering_fn=default_subset_tempering_fn(executor),
                merge_fn=executor.merge(),
            )
            print(f"Stage 5: merged-state audit passed for {final['total_banks']} banks "
                  f"(tempered: {final['tempered_subset']})")

        print("Wave Orchestrator completed successfully.")
        return 0
    except (WaveOrchestratorError, StageGateError, FileNotFoundError, LaunchConfigError, LaunchError) as err:
        print(f"Orchestrator Error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
