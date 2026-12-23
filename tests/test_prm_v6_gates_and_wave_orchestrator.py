"""Tests for PRM-V6 Stage Gates, PID Session Manager, and Wave Orchestrator.

Covers:
1. Static AST / source scan asserting zero forbidden fuzzy kill commands.
2. Stage 1 MoE gate evaluation, <think> drift enforcement, and attestation.
3. Stage 2 K3.1 500-step calibration gate (all 4 invariants).
4. OPD bank stratifier with 40/30/20/10 ratio, deficit boosting, and balanced dispatch.
5. Exact-PID session manager lifecycle, boot_id & cmdline validation, GPU idle polling.
6. Wave orchestrator:
   - Stage 2 attestation gate locking Wave 1.
   - Wave 1 Fill -> Polish -> Export -> Rollout -> OPD -> Seal pre_attn -> Wipe slots.
   - Wave 2 pre_attn tamper detection and immediate hard abort.
   - State machine crash-resume idempotency.
   - Dual-slot snapshot backup and single-node loss recovery.
   - Stage 5 256-bank merge (one sealed dense digest over the four waves), merged-state
     D_KL audit, and 3-bank subset tempering leaving the other 253 banks with identical
     SHA-256 hashes.
   - Wave 1 long-context (64k / 256k) regression gate before the seal.
"""

from __future__ import annotations

import glob
import json
import os
import signal
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple
from unittest.mock import MagicMock

import pytest

from yeto.prm_v6.opd_bank_stratifier import (
    OPDBankStratifier,
    PromptCandidate,
    SAMPLER_CLI_ARGS,
)
from yeto.prm_v6.pid_session_manager import (
    ActiveSessionRecord,
    GPUCleanTimeoutError,
    PIDSessionManager,
    PIDVerificationError,
)
from yeto.prm_v6.stage1_moe_gate import (
    Stage1Candidate,
    Stage1GateConfig,
    Stage1MoEGate,
    StageGateError,
    verify_stage1_attestation,
)
from yeto.prm_v6.stage2_k31_calibration import (
    Stage2CalibrationInput,
    Stage2K31CalibrationGate,
    generate_hyb13_wave_partition_table,
    validate_partition_table,
    verify_stage2_attestation,
)
from yeto.prm_v6.wave_orchestrator import (
    KLAcceptanceError,
    LongContextRegressionError,
    OrchestratorState,
    PreAttnTamperError,
    Stage5MergeError,
    WaveConfig,
    WaveOrchestrator,
    WaveOrchestratorError,
    WavePlan,
    compute_file_sha256,
    normalize_sealed_dense_sha256,
)


# ==============================================================================
# 1. Static Source Code Scan for Forbidden Process Kill Commands
# ==============================================================================

def test_static_source_scan_zero_fuzzy_kill_commands() -> None:
    """Assert zero occurrences of forbidden fuzzy process kill commands in PRM-V6 code."""
    # Construct forbidden tokens dynamically so this test source code doesn't self-match
    forbidden_terms = ["pk" + "ill", "pg" + "rep", "kill" + "all"]

    repo_root = Path(__file__).parent.parent
    prm_dir = repo_root / "yeto" / "prm_v6"
    assert prm_dir.is_dir(), f"PRM directory not found: {prm_dir}"

    py_files = list(prm_dir.glob("*.py"))
    assert len(py_files) >= 5, f"Expected at least 5 Python files in {prm_dir}, found {len(py_files)}"

    violations = []
    for fpath in py_files:
        content = fpath.read_text(encoding="utf-8")
        for term in forbidden_terms:
            if term in content:
                violations.append((fpath.name, term))

    assert not violations, f"Forbidden fuzzy kill command terms found in repository code: {violations}"


# ==============================================================================
# 2. Stage 1 MoE Gate Tests
# ==============================================================================

def test_stage1_moe_gate_pass_and_attestation(tmp_path: Path) -> None:
    """Stage 1 gate should select passing candidate and write signed attestation."""
    gate = Stage1MoEGate()

    candidates = [
        Stage1Candidate(
            candidate_id="cand_forward_kl",
            kl_mode="forward_kl",
            student_think_len=1020.0,
            teacher_think_len=1000.0,  # 2.0% drift <= 5%
            general_reasoning_score=0.74,
            baseline_general_score=0.73,
            target_domain_score=0.68,
            baseline_target_score=0.62,
        ),
        Stage1Candidate(
            candidate_id="cand_reverse_kl",
            kl_mode="reverse_kl",
            student_think_len=1010.0,
            teacher_think_len=1000.0,  # 1.0% drift <= 5%
            general_reasoning_score=0.75,
            baseline_general_score=0.73,
            target_domain_score=0.71,
            baseline_target_score=0.62,
        ),
    ]

    att_file = tmp_path / "stage1_attestation.json"
    attestation = gate.select_and_attest(candidates, output_path=att_file)

    assert attestation["status"] == "PASS"
    assert attestation["selected_candidate"]["kl_mode"] == "reverse_kl"
    # The winning KL mode is signed at the top level: the OPD trainers run with it.
    assert attestation["selected_kl_mode"] == "reverse_kl"
    assert (attestation["model"], attestation["hardware"]) == ("Qwen3-30B-A3B", "8xB200")
    assert att_file.exists()

    # Verification passes
    assert verify_stage1_attestation(att_file) is True
    assert verify_stage1_attestation(att_file, expected_model="Qwen3-30B-A3B", expected_hardware="8xB200") is True
    with pytest.raises(StageGateError, match="expected 'Kimi-K3.1'"):
        verify_stage1_attestation(att_file, expected_model="Kimi-K3.1")

    # Tampering with attestation triggers error
    raw_data = json.loads(att_file.read_text(encoding="utf-8"))
    raw_data["selected_candidate"]["target_domain_score"] = 0.99
    tampered_file = tmp_path / "tampered_stage1.json"
    tampered_file.write_text(json.dumps(raw_data), encoding="utf-8")

    with pytest.raises(StageGateError, match="signature mismatch"):
        verify_stage1_attestation(tampered_file)


def test_stage1_moe_gate_fails_on_think_drift_exceeding_five_percent() -> None:
    """Stage 1 gate must fail if <think> length drifts beyond +/- 5%."""
    gate = Stage1MoEGate()

    # Student think length 1060 vs Teacher 1000 = +6.0% drift > 5%
    candidates = [
        Stage1Candidate(
            candidate_id="cand_drift_fail",
            kl_mode="reverse_kl",
            student_think_len=1060.0,
            teacher_think_len=1000.0,
            general_reasoning_score=0.75,
            baseline_general_score=0.73,
            target_domain_score=0.70,
            baseline_target_score=0.62,
        )
    ]

    with pytest.raises(StageGateError, match="Thinking length drift 6.0000% exceeds limit"):
        gate.select_and_attest(candidates)


def test_stage1_moe_gate_fails_on_general_reasoning_degradation() -> None:
    """Stage 1 gate must fail if general reasoning score degrades below baseline."""
    gate = Stage1MoEGate()

    candidates = [
        Stage1Candidate(
            candidate_id="cand_reasoning_fail",
            kl_mode="reverse_kl",
            student_think_len=1005.0,
            teacher_think_len=1000.0,
            general_reasoning_score=0.70,  # Below baseline 0.73
            baseline_general_score=0.73,
            target_domain_score=0.75,
            baseline_target_score=0.62,
        )
    ]

    with pytest.raises(StageGateError, match="inferior to baseline"):
        gate.select_and_attest(candidates)


# ==============================================================================
# 3. Stage 2 K3.1 500-Step Calibration Gate Tests
# ==============================================================================

def test_stage2_calibration_all_invariants_pass(tmp_path: Path) -> None:
    """Stage 2 gate should verify all 4 invariants and sign stage2_attestation.json."""
    gate = Stage2K31CalibrationGate()

    cal_input = Stage2CalibrationInput(
        l27_dx_cosine_sim=0.9994,
        router_active_banks=256,
        router_load_max_mean_ratio=1.75,
        teacher_pointer_swap_max_delta_logit=0.0,
        sustained_steps=500,
        oom_detected=False,
        measured_tokens_per_sec=215_000.0,
        peak_hbm_gib=168.0,
        peak_cgroup_ram_tib=2.10,
        tmp_data_watermark_gib=1650.0,
        cpt_tokens_total=400e9,
        opd_tokens_total=4e9,
        config_fingerprint="cfg_hash_test_123",
        code_fingerprint="code_hash_test_456",
    )

    att_path = tmp_path / "stage2_attestation.json"
    attestation = gate.calibrate_and_attest(cal_input, output_path=att_path)

    assert attestation["status"] == "PASS"
    assert att_path.exists()
    assert attestation["invariants"]["invariant_1_l27_dx"]["passed"] is True
    assert attestation["invariants"]["invariant_2_router_fit"]["passed"] is True
    assert attestation["invariants"]["invariant_3_teacher_pointer_swap"]["passed"] is True
    assert attestation["invariants"]["invariant_4_sustained_benchmark"]["passed"] is True

    # 404B / 215k tok/s ~= 1,879,069 s ~= 21.75 days (within 20-23 day window)
    projected_days = attestation["schedule_projection"]["projected_days"]
    assert 20.0 <= projected_days <= 23.0

    # Verification passes
    assert verify_stage2_attestation(
        att_path,
        expected_config_fingerprint="cfg_hash_test_123",
        expected_code_fingerprint="code_hash_test_456",
    ) is True


def test_stage2_invariant_1_dx_cosine_fallback_behavior() -> None:
    """Invariant 1: cosine < 0.999 fails without override, passes with allow_bf16_dx_fallback."""
    gate = Stage2K31CalibrationGate()

    # Below 0.999 without override fails
    bad_input = Stage2CalibrationInput(
        l27_dx_cosine_sim=0.9982,
        allow_bf16_dx_fallback=False,
    )
    with pytest.raises(StageGateError, match="Stage 2 Invariant 1 failed"):
        gate.calibrate_and_attest(bad_input)

    # Below 0.999 with allow_bf16_dx_fallback=True succeeds
    fallback_input = Stage2CalibrationInput(
        l27_dx_cosine_sim=0.9982,
        allow_bf16_dx_fallback=True,
    )
    att = gate.calibrate_and_attest(fallback_input)
    assert att["invariants"]["invariant_1_l27_dx"]["passed"] is True
    assert att["invariants"]["invariant_1_l27_dx"]["used_bf16_dx_fallback"] is True


def test_stage2_invariant_2_router_partition_table_validation() -> None:
    """Invariant 2: router fit generates valid 4x64 disjoint partition covering 0..255."""
    table = generate_hyb13_wave_partition_table()
    validate_partition_table(table)
    assert len(table["wave_1"]) == 64
    assert len(table["wave_2"]) == 64
    assert len(table["wave_3"]) == 64
    assert len(table["wave_4"]) == 64

    # Invalid partition missing banks fails
    bad_table = {"wave_1": list(range(64)), "wave_2": list(range(64, 128))}
    with pytest.raises(StageGateError, match="Partition table keys must be"):
        validate_partition_table(bad_table)


def test_stage2_invariant_3_teacher_pointer_swap_failure() -> None:
    """Invariant 3: teacher pointer swap non-zero delta logit must fail."""
    gate = Stage2K31CalibrationGate()
    bad_input = Stage2CalibrationInput(
        l27_dx_cosine_sim=0.9995,
        teacher_pointer_swap_max_delta_logit=0.002,  # Must be strictly 0.0
    )
    with pytest.raises(StageGateError, match="Stage 2 Invariant 3 failed"):
        gate.calibrate_and_attest(bad_input)


def test_stage2_invariant_4_oom_and_memory_limits() -> None:
    """Invariant 4: OOM or memory limit breaches must trigger StageGateError."""
    gate = Stage2K31CalibrationGate()

    # OOM failure
    oom_input = Stage2CalibrationInput(
        l27_dx_cosine_sim=0.9995,
        oom_detected=True,
    )
    with pytest.raises(StageGateError, match="OOM detected"):
        gate.calibrate_and_attest(oom_input)

    # HBM limit > 175 GiB failure
    hbm_input = Stage2CalibrationInput(
        l27_dx_cosine_sim=0.9995,
        peak_hbm_gib=178.5,
    )
    with pytest.raises(StageGateError, match="peak HBM 178.50 GiB > limit 175.0 GiB"):
        gate.calibrate_and_attest(hbm_input)

    # cgroup RAM >= 2.40 TiB failure
    ram_input = Stage2CalibrationInput(
        l27_dx_cosine_sim=0.9995,
        peak_cgroup_ram_tib=2.45,
    )
    with pytest.raises(StageGateError, match="peak cgroup RAM 2.45 TiB >= limit 2.40 TiB"):
        gate.calibrate_and_attest(ram_input)


# ==============================================================================
# 4. OPD Bank Stratifier Tests
# ==============================================================================

def test_opd_bank_stratifier_ratios_and_deficit_boosting() -> None:
    """OPD stratifier must partition across 40/30/20/10 ratio and boost cold banks."""
    stratifier = OPDBankStratifier(min_tokens_per_bank=50_000, num_sampler_groups=4)

    # 64 active banks: bank 0 to 63
    active_banks = list(range(64))

    # Create candidate pool where bank 63 is completely cold (no initial candidates)
    candidates: List[PromptCandidate] = []
    for i in range(100):
        mode = "thinking" if i < 40 else ("non_thinking" if i < 70 else ("code_math" if i < 90 else "agent_tool"))
        bank_id = i % 63  # Note: bank 63 has 0 candidates initially
        candidates.append(
            PromptCandidate(
                prompt_id=f"p_{i}",
                mode=mode,
                token_count=1000,
                primary_bank=bank_id,
            )
        )

    target_tokens = 5_000_000
    plan = stratifier.stratify(
        candidate_pool=candidates,
        wave_id=1,
        active_banks=active_banks,
        target_total_tokens=target_tokens,
        min_tokens_per_bank=50_000,
    )

    # Verify cold bank 63 was boosted to satisfy min_tokens_per_bank
    assert 63 in plan.deficit_boosted_banks
    assert plan.bank_token_counts[63] >= 50_000

    # Verify all 64 active banks satisfy min_tokens_per_bank
    for b in active_banks:
        assert plan.bank_token_counts[b] >= 50_000, f"Bank {b} failed token quota"

    # Verify 4 sampler shards were generated and balanced
    assert len(plan.shards) == 4
    for shard in plan.shards:
        assert shard.total_tokens > 0
        assert shard.injected_flags["return_routed_experts"] is True
        assert shard.injected_flags["return_prm_routing"] is True
        assert shard.injected_flags["prm_cache_mode"] == "salt"
        assert "--enable-return-routed-experts" in shard.cli_args
        assert "--disable-cuda-graph" in shard.cli_args  # PRM hooks do not run in a replayed CUDA graph
        assert "--return-prm-routing" not in shard.cli_args
        assert "--prm-cache-mode" in shard.cli_args


# ==============================================================================
# 5. PID Session Manager Tests
# ==============================================================================

def test_pid_session_manager_atomic_save_and_verify(tmp_path: Path) -> None:
    """PID manager should atomically save record and verify boot_id and cmdline."""
    mgr = PIDSessionManager(state_dir=tmp_path)

    rec = ActiveSessionRecord(
        node_id="b200-1",
        role="torchrun_trainer",
        boot_id="test_boot_id_1001",
        pid=os.getpid(),
        child_pids=[],
        expected_argv0_substr="python",
        started_at_utc="2026-12-10T12:00:00Z",
    )
    mgr.save_active_session(rec)

    loaded = mgr.load_active_session()
    assert loaded is not None
    assert loaded.pid == os.getpid()
    assert loaded.role == "torchrun_trainer"

    # Test boot_id mismatch rejection
    os.environ["YETO_OVERRIDE_BOOT_ID"] = "different_rebooted_boot_id"
    valid, reason = mgr.verify_session_process(loaded)
    assert valid is False
    assert "Boot ID mismatch" in reason

    with pytest.raises(PIDVerificationError, match="Boot ID mismatch"):
        mgr.terminate_session(loaded)

    # Test cmdline mismatch rejection
    os.environ["YETO_OVERRIDE_BOOT_ID"] = "test_boot_id_1001"
    mismatched_cmd_rec = ActiveSessionRecord(
        node_id="b200-1",
        role="torchrun_trainer",
        boot_id="test_boot_id_1001",
        pid=os.getpid(),
        child_pids=[],
        expected_argv0_substr="non_existent_unrelated_cmd",
        started_at_utc="2026-12-10T12:00:00Z",
    )
    valid_cmd, reason_cmd = mgr.verify_session_process(mismatched_cmd_rec)
    assert valid_cmd is False
    assert "Command verification mismatch" in reason_cmd

    # Clean up env
    os.environ.pop("YETO_OVERRIDE_BOOT_ID", None)


def test_pid_session_manager_clean_morph_switch(tmp_path: Path) -> None:
    """PID manager should gracefully morph from trainer to sampler role."""
    mgr = PIDSessionManager(state_dir=tmp_path)

    fake_pids_sent_signals: List[Tuple[int, int]] = []

    def mock_kill(pid: int, sig: int) -> None:
        fake_pids_sent_signals.append((pid, sig))

    # Initial active trainer
    initial_rec = ActiveSessionRecord(
        node_id="b200-1",
        role="trainer",
        boot_id=os.environ.get("YETO_OVERRIDE_BOOT_ID", "test_boot_id_morph"),
        pid=99999,
        child_pids=[],
        expected_argv0_substr="",
        started_at_utc="2026-12-10T12:00:00Z",
    )
    os.environ["YETO_OVERRIDE_BOOT_ID"] = "test_boot_id_morph"
    mgr.save_active_session(initial_rec)

    # Mock GPU querier returning clean GPUs (0 VRAM, 0 compute PIDs)
    mock_gpu_query = lambda: [(10.0, 0)] * 8

    def launch_sampler() -> ActiveSessionRecord:
        return ActiveSessionRecord(
            node_id="b200-1",
            role="sglang_sampler",
            boot_id="test_boot_id_morph",
            pid=os.getpid(),
            child_pids=[],
            expected_argv0_substr="python",
            started_at_utc="2026-12-10T12:05:00Z",
        )

    new_session = mgr.morph_switch(
        from_role="trainer",
        to_role="sglang_sampler",
        launch_fn=launch_sampler,
        gpu_query_fn=mock_gpu_query,
    )

    assert new_session.role == "sglang_sampler"
    assert mgr.load_active_session().role == "sglang_sampler"
    os.environ.pop("YETO_OVERRIDE_BOOT_ID", None)


# ==============================================================================
# 6. Wave Orchestrator Tests
# ==============================================================================

def test_wave_orchestrator_stage2_gate_blocks_wave1_if_attestation_missing(tmp_path: Path) -> None:
    """Wave orchestrator must raise StageGateError if Stage 2 attestation is missing."""
    plan = WavePlan(
        stage2_attestation_path=str(tmp_path / "missing_stage2_attestation.json"),
    )
    orch = WaveOrchestrator(
        plan=plan,
        state_file=tmp_path / "state.json",
        pre_attn_file=tmp_path / "pre_attn.pt",
    )

    with pytest.raises(StageGateError, match="Stage 2 calibration attestation not found"):
        orch.run_wave_1()


def test_wave_orchestrator_wave1_lifecycle_and_seal(tmp_path: Path) -> None:
    """Wave 1 lifecycle should run fill, polish, export, rollout, OPD, and seal pre_attn."""
    # Create a valid Stage 2 attestation issued from measured metrics (the gate
    # requires the signed metrics provenance)
    from yeto.prm_v6 import stage2_k31_calibration

    att_file = tmp_path / "stage2_attestation.json"
    cal_cfg = tmp_path / "cal.yaml"
    cal_cfg.write_text("cluster:\n  num_nodes: 8\n  gpus_per_node: 8\n")
    metrics = tmp_path / "stage2_500step.json"
    metrics.write_text(json.dumps({
        "l27_dx_cosine_sim": 0.9995, "router_active_banks": 256, "router_load_max_mean_ratio": 1.75,
        "teacher_pointer_swap_max_delta_logit": 0.0, "sustained_steps": 500, "oom_detected": False,
        "measured_tokens_per_sec": 215000.0, "peak_hbm_gib": 168.5, "peak_cgroup_ram_tib": 2.15,
        "tmp_data_watermark_gib": 1650.0, "w4a8_fwd_active": True, "mxfp8_dx_active": True}))
    assert stage2_k31_calibration.main(["--config", str(cal_cfg), "--metrics-json", str(metrics),
                                        "--output", str(att_file)]) == 0

    pre_attn_file = tmp_path / "pre_attn.pt"
    pre_attn_file.write_bytes(b"INITIAL_K31_PRE_ATTN_WEIGHTS_16_LAYERS")

    plan = WavePlan(
        workspace_dir=str(tmp_path / "workspace"),
        stage2_attestation_path=str(att_file),
        waves={"wave_1": WaveConfig(wave_id=1, banks=list(range(64)))},
        allow_unsigned_attestation_for_test=True,  # the attestation above is signed without the HMAC key
    )

    orch = WaveOrchestrator(
        plan=plan,
        state_file=tmp_path / "state.json",
        pre_attn_file=pre_attn_file,
    )

    def long_context(drop_256k: float) -> dict:
        return {"wave_id": 1, "evaluations": [
            {"context_len": 65536, "task": "niah", "num_samples": 120, "baseline_accuracy": 0.96,
             "candidate_accuracy": 0.955},
            {"context_len": 262144, "task": "niah", "num_samples": 120, "baseline_accuracy": 0.90,
             "candidate_accuracy": 0.90 - drop_256k},
        ]}

    steps = dict(
        cpt_fill_fn=MagicMock(),
        cpt_polish_fn=MagicMock(),
        export_fn=MagicMock(),
        opd_rollout_fn=MagicMock(),
        opd_train_fn=MagicMock(return_value=0.021),
    )
    # OPD passes its D_KL, but 256k retrieval dropped 8 points against the base: no seal, no Wave 2.
    with pytest.raises(LongContextRegressionError, match="long-context regression gate FAILED"):
        orch.run_wave_1(long_context_gate_fn=lambda: long_context(0.08), **steps)
    blocked = OrchestratorState.load(tmp_path / "state.json")
    assert blocked.is_step_done("WAVE_1_WHITE_BOX_OPD") and not blocked.is_step_done("WAVE_1_SEAL_PRE_ATTN")
    assert blocked.sealed_pre_attn_sha256 is None and blocked.current_wave == 1

    orch.run_wave_1(long_context_gate_fn=lambda: long_context(0.01), **steps)
    assert steps["opd_train_fn"].call_count == 1  # the gate rerun does not redo OPD

    state = OrchestratorState.load(tmp_path / "state.json")
    assert state.is_step_done("WAVE_1_CPT_FILL_50PCT")
    assert state.is_step_done("WAVE_1_CPT_POLISH_50PCT")
    assert state.is_step_done("WAVE_1_HOST_EXPORT")
    assert state.is_step_done("WAVE_1_MORPH_SAMPLER_OPD")
    assert state.is_step_done("WAVE_1_WHITE_BOX_OPD")
    assert state.is_step_done("WAVE_1_POST_OPD_REEXPORT")
    assert state.is_step_done("WAVE_1_LONG_CONTEXT_GATE")
    assert state.is_step_done("WAVE_1_SEAL_PRE_ATTN")
    assert state.is_step_done("WAVE_1_WIPE_TMP_SLOTS")

    # Sealed pre_attn SHA-256 must match the file
    expected_hash = compute_file_sha256(pre_attn_file)
    assert state.sealed_pre_attn_sha256 == expected_hash
    assert state.current_wave == 2


def test_wave_orchestrator_wave2_pre_attn_tamper_hard_abort(tmp_path: Path) -> None:
    """Wave 2 must immediately abort with PreAttnTamperError if pre_attn drifts."""
    pre_attn_file = tmp_path / "pre_attn.pt"
    pre_attn_file.write_bytes(b"INITIAL_SEALED_PRE_ATTN")
    sealed_hash = compute_file_sha256(pre_attn_file)

    # Set up state with sealed hash
    state_file = tmp_path / "state.json"
    state = OrchestratorState(
        current_wave=2,
        sealed_pre_attn_sha256=sealed_hash,
        completed_steps=["GATE_STAGE2_VERIFIED", "WAVE_1_WIPE_TMP_SLOTS"],
    )
    state.save(state_file)

    plan = WavePlan(
        workspace_dir=str(tmp_path / "workspace"),
        waves={"wave_2": WaveConfig(wave_id=2, banks=list(range(64, 128)))},
    )

    orch = WaveOrchestrator(
        plan=plan,
        state_file=state_file,
        pre_attn_file=pre_attn_file,
    )

    # Tamper with pre_attn file
    pre_attn_file.write_bytes(b"TAMPERED_DRIFTED_PRE_ATTN_DATA")

    with pytest.raises(PreAttnTamperError, match="Pre-attn tampering detected in Wave 2"):
        orch.run_wave_n(wave_id=2)


def test_wave_orchestrator_crash_resume_idempotency(tmp_path: Path) -> None:
    """Interrupted wave orchestrator must resume without re-running completed steps."""
    pre_attn_file = tmp_path / "pre_attn.pt"
    pre_attn_file.write_bytes(b"SEALED_WEIGHTS")
    sealed_hash = compute_file_sha256(pre_attn_file)

    state_file = tmp_path / "state.json"
    state = OrchestratorState(
        current_wave=2,
        sealed_pre_attn_sha256=sealed_hash,
        completed_steps=["GATE_STAGE2_VERIFIED", "WAVE_2_CPT", "WAVE_2_HOST_EXPORT"],
    )
    state.save(state_file)

    plan = WavePlan(
        workspace_dir=str(tmp_path / "workspace"),
        waves={"wave_2": WaveConfig(wave_id=2, banks=list(range(64, 128)))},
    )

    orch = WaveOrchestrator(
        plan=plan,
        state_file=state_file,
        pre_attn_file=pre_attn_file,
    )

    mock_cpt = MagicMock()
    mock_rollout = MagicMock()

    orch.run_wave_n(
        wave_id=2,
        cpt_train_fn=mock_cpt,
        export_fn=MagicMock(),
        opd_rollout_fn=mock_rollout,
        opd_train_fn=MagicMock(return_value=0.022),
    )

    # Completed step WAVE_2_CPT must NOT have been re-run
    assert mock_cpt.call_count == 0
    # Pending step WAVE_2_MORPH_SAMPLER_OPD must have run
    assert mock_rollout.call_count == 1

    resumed_state = OrchestratorState.load(state_file)
    assert resumed_state.is_step_done("WAVE_2_WIPE_TMP_SLOTS")
    assert resumed_state.current_wave == 3


def test_snapshot_backup_and_single_node_loss_recovery(tmp_path: Path) -> None:
    """Orchestrator must backup snapshots and recover missing shard on single-node loss."""
    plan = WavePlan()
    orch = WaveOrchestrator(
        plan=plan,
        state_file=tmp_path / "state.json",
        pre_attn_file=tmp_path / "pre_attn.pt",
    )

    # Simulate 64 shards on cluster
    shards_dir = tmp_path / "active_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    source_shards: Dict[int, Path] = {}

    for s in range(64):
        s_file = shards_dir / f"shard_{s}.bin"
        s_file.write_bytes(f"STEP_1000_SHARD_DATA_{s}".encode("utf-8"))
        source_shards[s] = s_file

    backup_dir = tmp_path / "neighbor_backup"
    orch.create_snapshot_backup(step=1000, source_shards=source_shards, backup_dir=backup_dir)

    # Simulate node 7 losing its local NVMe shard
    lost_shard = shards_dir / "shard_7.bin"
    lost_shard.unlink()
    assert not lost_shard.exists()

    # Recovery from neighbor backup
    recovered_step = orch.recover_single_node_from_backup(
        failed_shard_id=7,
        active_shards_dir=shards_dir,
        backup_dir=backup_dir,
    )

    assert recovered_step == 1000
    assert lost_shard.exists()
    assert lost_shard.read_bytes() == b"STEP_1000_SHARD_DATA_7"


STAGE5_SEAL = {"pre_attn.L27.q_a_proj": "a1" * 32, "reader.L27.k1": "b2" * 32, "centerer.ema_mean": "c3" * 32}


def _write_real_wave_archive(export_dir: Path, wave_id: int, banks: List[int], salt: str = "",
                             sealed=STAGE5_SEAL) -> None:
    """Write a wave archive in the miles export_prm_manifest_and_archive layout."""
    import hashlib

    export_dir.mkdir(parents=True, exist_ok=True)
    shards = []
    for bank in banks:
        data = hashlib.sha256(f"{salt}w{wave_id}b{bank}".encode()).digest() * 4  # 128 B = 2 slots x 64 B
        name = f"prm_wave{wave_id}_layer27_bank{bank:03d}.bin"
        (export_dir / name).write_bytes(data)
        shards.append({"layer_idx": 27, "bank_id": bank, "file": name, "byte_offset": 0, "num_slots": 2,
                       "byte_size": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    manifest = {"format": "prm_v6_int4_sym_g32", "version": 1, "wave_id": wave_id, "hidden_size": 64,
                "group_size": 32, "num_slots_per_bank": 2, "total_banks": 256, "active_bank_ids": sorted(banks),
                "mount_layers": [27], "slot_stride_bytes": 64, "shards": shards}
    if sealed is not None:
        manifest["sealed_dense_sha256"] = sealed
    (export_dir / "prm_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _merged_state_audit(failing: List[int]):
    """A forward D_KL audit of the merged 256 banks: ``failing`` read 0.038 until they are tempered."""
    def audit(merge_dir: Path, manifest: dict) -> dict:
        audit.calls += 1
        per_bank = {str(b): 0.021 for b in manifest["active_bank_ids"]}
        for bank in failing:
            if bank not in manifest["tempered_subset"]:
                per_bank[str(bank)] = 0.038  # > 0.030 threshold
        return {"merged_256_bank_eval": True, "quant_format": "int4_sym_g32",
                "shard_set_sha256": manifest["shard_set_sha256"],
                "sealed_dense_sha256": manifest["sealed_dense_sha256"], "global": {"all_tokens": 500_000},
                "banks_without_tokens": [], "per_bank_p95_kl": per_bank}
    audit.calls = 0
    return audit


def test_stage_5_merge_audit_and_subset_tempering(tmp_path: Path) -> None:
    """Stage 5 merges the 4 real wave archives; 3 exceeding banks are tempered, 253 stay untouched."""
    plan = WavePlan(
        workspace_dir=str(tmp_path / "workspace"),
        stage5_merge_dir=str(tmp_path / "stage5_final"),
        kl_acceptance_threshold=0.030,
    )
    orch = WaveOrchestrator(
        plan=plan,
        state_file=tmp_path / "state.json",
        pre_attn_file=tmp_path / "pre_attn.pt",
    )
    orch.state.sealed_pre_attn_sha256 = normalize_sealed_dense_sha256(STAGE5_SEAL)
    orch.state.sealed_digest_scheme = "per_param_canonical"
    for w in range(1, 5):
        _write_real_wave_archive(plan.wave_export_dir(w), w, list(range((w - 1) * 64, w * 64)))

    target_dir = tmp_path / "stage5_final"
    wave_reports_stitched = {b: 0.021 for b in range(256)}  # every wave's own OPD report passes

    # The stitched wave-internal table is not a global audit of the merged state.
    with pytest.raises(WaveOrchestratorError, match="baseline only"):
        orch.run_stage_5(per_bank_kl_metrics=wave_reports_stitched, merge_output_dir=target_dir)
    assert not orch.state.is_completed

    baseline = orch.run_stage_5(per_bank_kl_metrics=wave_reports_stitched, merge_output_dir=target_dir,
                                merged_eval_fn=_merged_state_audit([]))
    initial_hashes: Dict[str, str] = {s["file"]: s["sha256"] for s in baseline["shards"]}
    assert len(initial_hashes) == 256
    assert baseline["sealed_dense_sha256"] == normalize_sealed_dense_sha256(STAGE5_SEAL)
    assert baseline["stage5_audit"]["merged_256_bank_eval"] is True and baseline["tempered_subset"] == []

    # The merged state shows 3 banks exceeding the threshold (e.g., Bank 12, 85, 201) that every
    # wave-internal report passed.
    exceeding_subset = [12, 85, 201]
    audit = _merged_state_audit(exceeding_subset)

    # Without a tempering executor Stage 5 refuses to fake tempered weights.
    with pytest.raises(Exception, match="no tempering executor"):
        orch.run_stage_5(per_bank_kl_metrics=wave_reports_stitched, merge_output_dir=target_dir,
                         merged_eval_fn=audit)

    def tempering_fn(banks: List[int]) -> Path:
        out = tmp_path / "tempered_archive"
        _write_real_wave_archive(out, 5, banks, salt="tempered")
        return out

    final_manifest = orch.run_stage_5(
        per_bank_kl_metrics=wave_reports_stitched,
        merge_output_dir=target_dir,
        tempering_fn=tempering_fn,
        merged_eval_fn=audit,
    )

    assert final_manifest["total_banks"] == 256
    assert final_manifest["tempered_subset"] == [12, 85, 201]
    assert final_manifest["stage5_audit_status"] == "passed"
    assert audit.calls == 3  # refused run, then before and after tempering

    for shard in final_manifest["shards"]:
        current_h = compute_file_sha256(target_dir / shard["file"])
        assert current_h == shard["sha256"]
        if shard["bank_id"] in exceeding_subset:
            # The 3 exceeding banks carry the tempered archive's bytes.
            assert shard["file"].startswith("tempered_") and current_h not in initial_hashes.values()
        else:
            # ALL other 253 banks are 100% byte-for-byte and hash identical!
            assert current_h == initial_hashes[shard["file"]], f"Compliant Bank {shard['bank_id']} was altered!"


def test_stage_5_refuses_waves_with_different_sealed_dense_digests(tmp_path: Path) -> None:
    """One wave trained against another pre_attn + Reader + EMA: nothing is copied."""
    plan = WavePlan(workspace_dir=str(tmp_path / "workspace"), stage5_merge_dir=str(tmp_path / "final"))
    orch = WaveOrchestrator(plan=plan, state_file=tmp_path / "state.json", pre_attn_file=tmp_path / "pre_attn.pt")
    orch.state.sealed_pre_attn_sha256 = normalize_sealed_dense_sha256(STAGE5_SEAL)
    orch.state.sealed_digest_scheme = "per_param_canonical"
    for w in range(1, 5):
        banks = list(range((w - 1) * 64, w * 64))
        sealed = dict(STAGE5_SEAL, **{"reader.L27.k1": "ff" * 32}) if w == 3 else STAGE5_SEAL
        _write_real_wave_archive(plan.wave_export_dir(w), w, banks, sealed=sealed)
    audit = _merged_state_audit([])
    with pytest.raises(Stage5MergeError, match=r"Wave\(s\) \[3\] carry a different sealed_dense_sha256"):
        orch.run_stage_5(merged_eval_fn=audit)
    assert not (tmp_path / "final").exists() and audit.calls == 0

    _write_real_wave_archive(plan.wave_export_dir(3), 3, list(range(128, 192)), sealed=None)
    with pytest.raises(Stage5MergeError, match="Wave 3 manifest records no sealed_dense_sha256"):
        orch.run_stage_5(merged_eval_fn=audit)
    assert not (tmp_path / "final").exists()

    _write_real_wave_archive(plan.wave_export_dir(3), 3, list(range(128, 192)))
    assert orch.run_stage_5(merged_eval_fn=audit)["covers_all_banks"] is True


def test_stage1_moe_gate_cli(tmp_path: Path):
    from yeto.prm_v6 import stage1_moe_gate

    # 1. Test --help
    parser = stage1_moe_gate.build_cli_parser()
    assert parser.description is not None

    # 2. Test execution and output: signing needs the measured evaluation output
    att_path = tmp_path / "stage1_cli_out.json"
    rc = stage1_moe_gate.main(["--model", "Qwen3-30B-A3B", "--hardware", "8xB200", "--output", str(att_path)])
    assert rc != 0 and not att_path.exists()
    metrics = tmp_path / "stage1_eval.json"
    metrics.write_text(json.dumps({"candidates": [{
        "candidate_id": "cand_reverse_kl", "kl_mode": "reverse_kl", "student_think_len": 1035.0,
        "teacher_think_len": 1000.0, "general_reasoning_score": 0.735, "baseline_general_score": 0.73,
        "target_domain_score": 0.81, "baseline_target_score": 0.79}]}))
    rc = stage1_moe_gate.main(["--model", "Qwen3-30B-A3B", "--hardware", "8xB200", "--metrics-json", str(metrics),
                               "--output", str(att_path)])
    assert rc == 0
    assert att_path.exists()

    # 3. Test --verify-only
    rc_verify = stage1_moe_gate.main(["--verify-only", str(att_path)])
    assert rc_verify == 0


def test_stage2_calibration_cli(tmp_path: Path):
    from yeto.prm_v6 import stage2_k31_calibration

    # 1. Test --help
    parser = stage2_k31_calibration.build_cli_parser()
    assert parser.description is not None

    # 2. Test execution and output: signing needs the measured 500-step metrics
    cfg_file = tmp_path / "plan.yaml"
    cfg_file.write_text("cluster:\n  num_nodes: 8\n  gpus_per_node: 8\n"
                        "schedule:\n  total_reserved_cpt_tokens: 400000000000\n  total_reserved_opd_tokens: 4000000000\n")
    att_path = tmp_path / "stage2_cli_out.json"
    rc = stage2_k31_calibration.main(["--config", str(cfg_file), "--output", str(att_path)])
    assert rc != 0 and not att_path.exists()
    metrics = tmp_path / "stage2_500step.json"
    metrics.write_text(json.dumps({
        "l27_dx_cosine_sim": 0.9994, "router_active_banks": 256, "router_load_max_mean_ratio": 1.75,
        "teacher_pointer_swap_max_delta_logit": 0.0, "sustained_steps": 500, "oom_detected": False,
        "measured_tokens_per_sec": 215000.0, "peak_hbm_gib": 168.5, "peak_cgroup_ram_tib": 2.15,
        "tmp_data_watermark_gib": 1650.0, "w4a8_fwd_active": True, "mxfp8_dx_active": True}))
    rc = stage2_k31_calibration.main(["--config", str(cfg_file), "--metrics-json", str(metrics),
                                      "--output", str(att_path)])
    assert rc == 0
    assert att_path.exists()
    assert json.loads(att_path.read_text())["cluster"] == "8x8_B200_64GPU"

    # 3. Test --verify-only
    rc_verify = stage2_k31_calibration.main(["--verify-only", str(att_path)])
    assert rc_verify == 0


def test_wave_orchestrator_cli(tmp_path: Path):
    from yeto.prm_v6 import wave_orchestrator

    # 1. Test --help
    parser = wave_orchestrator.build_cli_parser()
    assert parser.description is not None

    # 2. Test --resume-from-backup
    plan_file = tmp_path / "plan.yaml"
    plan_file.write_text("""cluster:
  num_nodes: 8
  gpus_per_node: 8
  storage:
    local_nvme_dir: /tmp/data
    workspace_shared_dir: /workspace
schedule:
  backup_interval_hours: 12.0
gates:
  stage1_attestation_path: /tmp/stage1.json
  stage2_attestation_path: /tmp/stage2.json
  kl_acceptance_threshold: 0.030
waves:
  wave_1:
    wave_id: 1
    banks: [0, 63]
stage5:
  merge_target_dir: /tmp/final
  final_serving_mode: "2x8 B200 ddr5_offload"
""")
    state_file = tmp_path / "state.json"
    rc = wave_orchestrator.main([
        "--plan", str(plan_file),
        "--state-file", str(state_file),
        "--resume-from-backup",
    ])
    assert rc == 0


def test_cluster_preflight_cli(tmp_path: Path):
    from yeto.prm_v6 import cluster_preflight

    # 1. Test --help
    parser = cluster_preflight.build_cli_parser()
    assert parser.description is not None

    # 2. Test clean node preflight with inventory
    inv_file = tmp_path / "inv.yaml"
    nodes = []
    for idx in range(1, 9):
        node_entry = {
            "name": f"b200-{idx:02d}",
            "hcas": [
                {"name": f"mlx5_{i}", "state": "ACTIVE", "rate_gbps": 400.0, "port": 1, "is_ethernet": False}
                for i in range(8)
            ],
            "topo_affinity": [
                {"gpu_index": i, "hca_name": f"mlx5_{i}", "topo_relation": "PIX"}
                for i in range(8)
            ],
            "memlock": "unlimited",
            "shm_gib": 32.0,
            "cgroup_memory_max_gib": 2703.36,
            "tmp_data_free_gib": 2200.0,
            "workspace_free_gib": 3500.0,
            "cpu_affinity_mask": "0-63,64-127",
        }
        nodes.append(node_entry)
    import yaml
    inv_file.write_text(yaml.dump({"nodes": nodes}))

    out_report = tmp_path / "preflight_report.json"
    rc = cluster_preflight.main(["--inventory", str(inv_file), "--output", str(out_report)])
    assert rc == 0
    assert out_report.exists()

