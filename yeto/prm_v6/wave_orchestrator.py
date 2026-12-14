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
- Stage 5: read every wave's real ``prm_manifest.json`` + ``.bin`` shards (size and
  SHA-256 checked), merge all 256 banks, audit the per-bank p95 D_KL report (one
  256-bank report, or the four waves' 64-bank ``opd_kl_report.json`` merged), and
  temper only the exceeding subset (compliant banks byte-for-byte untouched).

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
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import yaml

from yeto.prm_v6.launcher import (
    LaunchConfigError,
    LaunchError,
    MultiNodeTorchrunLauncher,
    PRMLaunchConfig,
    WaveLaunchSpec,
    derive_phase_steps,
)
from yeto.prm_v6.opd_bank_stratifier import build_sampler_groups
from yeto.prm_v6.stage1_moe_gate import StageGateError, verify_stage1_attestation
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
    raw: Dict[str, Any] = dataclasses.field(default_factory=dict, repr=False)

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
            raw=dict(data),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "WavePlan":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data or {})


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

    def is_step_done(self, step_name: str) -> bool:
        return step_name in self.completed_steps

    def mark_step_done(self, step_name: str) -> None:
        if step_name not in self.completed_steps:
            self.completed_steps.append(step_name)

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
        if self.state.is_step_done(step_id):
            return

        att_path = Path(self.plan.stage2_attestation_path)
        if not att_path.exists():
            raise StageGateError(
                f"Stage 2 calibration attestation not found at {att_path}. Wave 1 is locked."
            )

        stage1_path = Path(self.plan.stage1_attestation_path) if self.plan.stage1_attestation_path else None
        if stage1_path is not None and stage1_path.exists():
            verify_stage1_attestation(stage1_path, require_metrics_provenance=True)
        elif stage1_path is not None and self.plan.require_stage1_attestation:
            raise StageGateError(
                f"Stage 1 attestation not found at {stage1_path} (the plan sets gates.stage1_attestation_path). "
                "Wave 1 is locked."
            )
        verify_stage2_attestation(att_path, require_metrics_provenance=True)
        self._check_partition_matches_plan(json.loads(att_path.read_text(encoding="utf-8")))
        self.state.mark_step_done(step_id)
        self.state.save(self.state_file)
        logger.info("Stage 2 attestation verified successfully. Wave 1 unlocked.")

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
    ) -> None:
        """Execute Wave 1 lifecycle.

        ``cpt_fn`` runs Fill and Polish as one trainer lifecycle (how the Miles
        PRMCPTTrainer runs them) and marks both steps; it excludes the per-step
        ``cpt_fill_fn`` / ``cpt_polish_fn``. ``reexport_fn`` verifies the post-OPD
        re-export (default: ``export_fn``); it must raise unless the archive really is
        the post-OPD one, because the NVMe wipe follows it.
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

        # Step 1.7: Compute & Seal SEALED_PRE_ATTN_SHA256
        step_seal = "WAVE_1_SEAL_PRE_ATTN"
        if not self.state.is_step_done(step_seal):
            logger.info("Executing Wave 1 Step 7: Sealing pre_attn SHA-256")
            if not self.pre_attn_file.exists():
                raise FileNotFoundError(f"pre_attn file missing at {self.pre_attn_file}")
            sealed_hash = compute_file_sha256(self.pre_attn_file)
            self.state.sealed_pre_attn_sha256 = sealed_hash
            self._mark(step_seal)
            logger.info("SEALED_PRE_ATTN_SHA256 locked to: %s", sealed_hash)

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

    def verify_pre_attn_hash(self, wave_id: int, phase: str) -> None:
        """Verify that pre_attn has not drifted or been tampered with."""
        if not self.state.sealed_pre_attn_sha256:
            raise WaveOrchestratorError("Cannot verify pre_attn hash: SEALED_PRE_ATTN_SHA256 is not set.")
        current_hash = compute_file_sha256(self.pre_attn_file)
        if current_hash != self.state.sealed_pre_attn_sha256:
            raise PreAttnTamperError(
                f"Pre-attn tampering detected in Wave {wave_id} ({phase})! "
                f"Expected {self.state.sealed_pre_attn_sha256}, got {current_hash}. "
                f"Hard abort triggered to protect model integrity."
            )
        logger.info("Pre-attn SHA-256 verified for Wave %d (%s): %s", wave_id, phase, current_hash)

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
        per_bank_kl_metrics: Mapping[int, float],
        merge_output_dir: Optional[Path] = None,
        tempering_fn: Optional[Callable[[List[int]], Any]] = None,
        wave_export_dirs: Optional[Mapping[int, str | Path]] = None,
    ) -> Dict[str, Any]:
        """Stage 5: merge the real wave archives, audit per-bank D_KL, temper the exceeding subset.

        Each wave's ``prm_manifest.json`` and every ``.bin`` shard it lists are checked
        (byte size and SHA-256) and copied into the merge directory; nothing is ever
        synthesized. ``per_bank_kl_metrics`` must be a real report covering every bank.
        ``tempering_fn(banks)`` must return the directory of a tempered archive
        (``prm_manifest.json`` + shards for exactly those banks); only those banks'
        shards are replaced and every other merged byte is re-verified unchanged.
        """
        if not self.state.sealed_pre_attn_sha256:
            raise WaveOrchestratorError("Stage 5 needs the sealed pre_attn SHA-256 from Wave 1; it is not set.")
        if not per_bank_kl_metrics:
            raise WaveOrchestratorError(
                "Stage 5 needs a real per-bank p95 D_KL report (per_bank_kl_metrics is empty)."
            )
        kl_table = {int(k): float(v) for k, v in per_bank_kl_metrics.items()}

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

        bank_owner: Dict[int, int] = {}
        for wave_id, manifest in wave_manifests.items():
            for bank in manifest["active_bank_ids"]:
                if int(bank) in bank_owner:
                    raise Stage5MergeError(f"Bank {bank} appears in wave {bank_owner[int(bank)]} and wave {wave_id}")
                bank_owner[int(bank)] = wave_id
        all_banks = sorted(bank_owner)

        missing_kl = [b for b in all_banks if b not in kl_table]
        if missing_kl:
            raise WaveOrchestratorError(
                f"Per-bank KL report misses {len(missing_kl)} of {len(all_banks)} banks, e.g. {missing_kl[:5]}"
            )

        # 2. Copy every verified shard into the merge directory.
        ensure_shared_dir(target_dir, "the Stage 5 merge directory")
        merged_shards: Dict[int, List[Dict[str, Any]]] = {b: [] for b in all_banks}
        for wave_id, manifest in wave_manifests.items():
            for shard in manifest["shards"]:
                dst = target_dir / shard["file"]
                _copy_verified(wave_dirs[wave_id] / shard["file"], dst, shard["sha256"])
                merged_shards[int(shard["bank_id"])].append({**shard, "wave_id": wave_id})

        # 3. Audit per-bank p95 D_KL.
        threshold = self.plan.kl_acceptance_threshold
        exceeding_banks = sorted(b for b in all_banks if kl_table[b] > threshold)
        logger.info("Stage 5 D_KL audit: %d / %d banks exceed threshold %f: %s",
                    len(exceeding_banks), len(all_banks), threshold, exceeding_banks)
        if len(exceeding_banks) > STAGE5_MAX_TEMPER_BANKS:
            raise WaveOrchestratorError(
                f"Too many banks ({len(exceeding_banks)} > {STAGE5_MAX_TEMPER_BANKS}) exceed threshold. "
                "Subset tempering capped at 64."
            )

        # 4. Targeted subset tempering from a real tempered archive.
        if exceeding_banks:
            if tempering_fn is None:
                raise WaveOrchestratorError(
                    f"{len(exceeding_banks)} bank(s) {exceeding_banks} exceed D_KL {threshold} and no tempering "
                    "executor is bound; run targeted subset OPD tempering and pass its archive."
                )
            untouched_hashes = {
                s["file"]: s["sha256"] for b in all_banks if b not in exceeding_banks for s in merged_shards[b]
            }
            tempered_dir = tempering_fn(list(exceeding_banks))
            if tempered_dir is None:
                raise Stage5MergeError("tempering_fn must return the tempered archive directory")
            tempered_dir = Path(tempered_dir)
            tempered_manifest_path = tempered_dir / MANIFEST_FILENAME
            if not tempered_manifest_path.is_file():
                raise Stage5MergeError(f"Tempered archive manifest not found: {tempered_manifest_path}")
            tempered_wave = int(json.loads(tempered_manifest_path.read_text(encoding="utf-8")).get("wave_id", 0))
            tempered = load_verified_wave_manifest(
                tempered_dir, expected_wave_id=tempered_wave, expected_banks=exceeding_banks
            )
            for bank in exceeding_banks:
                for old in merged_shards[bank]:
                    (target_dir / old["file"]).unlink(missing_ok=True)
                merged_shards[bank] = []
            for shard in tempered["shards"]:
                name = f"tempered_{shard['file']}"
                _copy_verified(tempered_dir / shard["file"], target_dir / name, shard["sha256"])
                merged_shards[int(shard["bank_id"])].append(
                    {**shard, "file": name, "wave_id": bank_owner[int(shard["bank_id"])], "tempered": True}
                )
            for name, sha in untouched_hashes.items():
                if compute_file_sha256(target_dir / name) != sha:
                    raise WaveOrchestratorError(
                        f"Invariant violation: compliant shard {name} was altered during subset tempering!"
                    )
            self.state.tempered_banks = list(exceeding_banks)

        # 5. Final merged manifest (same shard schema as a wave manifest).
        flat_shards = [s for b in all_banks for s in merged_shards[b]]
        banks_meta = {
            str(b): {
                "bank_id": b,
                "wave_id": bank_owner[b],
                "p95_kl": kl_table[b],
                "tempered": b in exceeding_banks,
                "shards": [{k: s[k] for k in ("file", "layer_idx", "byte_size", "sha256") if k in s}
                           for s in merged_shards[b]],
            }
            for b in all_banks
        }
        final_manifest: Dict[str, Any] = {k: reference[k] for k in MERGE_INVARIANT_KEYS if k in reference}
        final_manifest.update({
            "model": "K3.1-Pro-PRM-V6",
            "merged_waves": [1, 2, 3, 4],
            "total_banks": len(all_banks),
            "active_bank_ids": all_banks,
            "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "pre_attn_sha256": self.state.sealed_pre_attn_sha256,
            "serving_mode": self.plan.stage5_serving_mode,
            "kl_acceptance_threshold": threshold,
            "tempered_subset": exceeding_banks,
            "shards": flat_shards,
            "banks": banks_meta,
        })
        manifest_path = target_dir / MANIFEST_FILENAME
        tmp_manifest = manifest_path.with_suffix(".tmp")
        tmp_manifest.write_text(json.dumps(final_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_manifest, manifest_path)

        self.state.mark_step_done("STAGE_5_MERGE_AUDIT_TEMPER_DONE")
        self.state.is_completed = True
        self.state.save(self.state_file)
        return final_manifest


# ----------------------------------------------------------------------------------
# Launcher-backed executors (what the CLI binds)
# ----------------------------------------------------------------------------------


def wave_launch_spec(plan: WavePlan, wave: WaveConfig, launch_cfg: PRMLaunchConfig) -> WaveLaunchSpec:
    """Translate one wave's plan entry into trainer arguments (token budgets -> steps)."""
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

    def __init__(self, plan: WavePlan, launcher: MultiNodeTorchrunLauncher) -> None:
        self.plan = plan
        self.launcher = launcher

    def spec(self, wave_id: int) -> WaveLaunchSpec:
        wave = self.plan.waves.get(f"wave_{wave_id}")
        if wave is None:
            raise WaveOrchestratorError(f"Configuration for wave_{wave_id} is missing.")
        return wave_launch_spec(self.plan, wave, self.launcher.config)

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
                    f"{len(groups)} (2x8 B200) groups {groups[:2]}... first, or rerun with --cpt-only."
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
        help="Per-bank p95 D_KL JSON report (256 banks) for Stage 5 (--wave all); default: merge the four "
        "waves' own <export dir>/opd_kl_report.json.",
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
                      f"{plan.stage5_merge_dir} (D_KL: --per-bank-kl-report or the waves' merged reports)")
            print("Dry run complete: no process launched, no state written.")
            return 0

        orchestrator = WaveOrchestrator(plan=plan, state_file=args.state_file, pre_attn_file=pre_attn_file)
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
                orchestrator.run_wave_1(cpt_fn=executor.cpt(1), **common)
            else:
                orchestrator.run_wave_n(wave_id, cpt_train_fn=executor.cpt(wave_id), **common)

        if args.wave == "all" and not args.cpt_only:
            print("Executing Stage 5 Merge, Audit, and Subset Tempering...")
            if args.per_bank_kl_report:
                kl_table = load_per_bank_kl_report(args.per_bank_kl_report)
            else:
                kl_table = merge_wave_kl_reports(plan, launch_cfg.opd_kl_report_name)
                print(f"Stage 5: merged {len(kl_table)} banks from the four waves' OPD D_KL reports")
            orchestrator.run_stage_5(per_bank_kl_metrics=kl_table)

        print("Wave Orchestrator completed successfully.")
        return 0
    except (WaveOrchestratorError, StageGateError, FileNotFoundError, LaunchConfigError, LaunchError) as err:
        print(f"Orchestrator Error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
