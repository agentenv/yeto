"""24-node PRM-V6 orchestration: launcher rendering, CLI state machine, Stage 5 merge, sampler groups."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

import pytest
import yaml

from yeto.prm_v6 import wave_orchestrator
from yeto.prm_v6.launcher import (
    B200_ACCEL_ENV,
    LaunchConfigError,
    LaunchError,
    MultiNodeTorchrunLauncher,
    ParallelTopology,
    PRMLaunchConfig,
    WaveLaunchSpec,
    derive_parallel_topology,
)
from yeto.prm_v6.opd_bank_stratifier import OPDBankStratifier, PromptCandidate, build_sampler_groups
from yeto.prm_v6.wave_orchestrator import (
    SEAL_SCHEME_PER_PARAM,
    KLAcceptanceError,
    LongContextRegressionError,
    MissingExecutorError,
    OrchestratorState,
    PreAttnTamperError,
    Stage5MergeError,
    WaveOrchestrator,
    WaveOrchestratorError,
    WavePlan,
    check_long_context_regression_gate,
    compute_file_sha256,
    cpt_awaiting_opd_step,
    load_verified_wave_manifest,
    normalize_sealed_dense_sha256,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PLAN_24 = REPO_ROOT / "examples" / "k31_prm_v6" / "wave_plan_24nodes.yaml"
BOOTSTRAP = REPO_ROOT / "examples" / "k31_prm_v6" / "bootstrap_24node_b200.py"
HOSTS_24 = [f"b200-{i}" for i in range(1, 25)]

TRAINER_FLAGS = [
    "--enable-prm-v6", "--wave-id", "--total-waves", "--banks-per-wave", "--hidden-size", "--jsonl-data",
    "--seq-len", "--global-batch-size", "--fill-steps", "--polish-steps", "--opd-steps", "--checkpoint-dir",
    "--export-dir", "--sealed-sha256-path", "--distributed-backend", "--ep-size", "--dp-size", "--edp-size", "--tp-size",
    "--require-native-blackwell-accel", "--no-moe-recompute", "--sealed-dense-state-path", "--hf-checkpoint",
    "--prm-router-path", "--sequence-parallel", "--block-fp8-backbone", "--sparse-grad", "--checkpoint-interval",
    "--prm-active-banks", "--opd-kl-report-path", "--metrics-jsonl", "--resume",
    "--lr-pre-attn", "--opd-kl-mode",
]


def _write_preflight(path: Path, hosts: List[str], node_ips: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    hcas = {h: "=" + ",".join(f"mlx5_{i + (n % 2)}" for i in range(8)) for n, h in enumerate(hosts)}
    nodes = {h: {"node_name": h, "passed": True, "nccl_env": {"NCCL_IB_HCA": hcas[h]},
                 "node_ip": (node_ips or {}).get(h, "")} for h in hosts}
    report = {"schema": "yeto.prm_v6.preflight_report/v2", "passed": True, "cluster_failures": [], "nodes": nodes}
    path.write_text(json.dumps(report), encoding="utf-8")
    return hcas


def _arg_value(argv: List[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


# ---------------------------------------------------------------------------------
# miles-format wave archives (export_prm_manifest_and_archive layout)
# ---------------------------------------------------------------------------------

STRIDE = 64
SLOTS = 2
MOUNT_LAYERS = [27, 30]
# The sealed dense state every wave is trained against: the per-parameter digest map Wave 1 seals and
# its canonical digest (what the orchestrator records and the merged manifest carries).
SEAL_MAP = {"pre_attn.L27": "ab" * 32, "reader.L27.q_proj": "cd" * 32, "centerer.ema_mean": "ef" * 32}
SEAL_DIGEST = normalize_sealed_dense_sha256(SEAL_MAP)
_UNSET = object()


def write_wave_archive(export_dir: Path, wave_id: int, banks: List[int], salt: str = "",
                       phase: Optional[str] = None, opd_steps: Optional[int] = None,
                       sealed=_UNSET, seal_key: str = "sealed_dense_sha256") -> Dict:
    export_dir.mkdir(parents=True, exist_ok=True)
    shards = []
    for layer in MOUNT_LAYERS:
        for bank in banks:
            data = hashlib.sha256(f"{salt}w{wave_id}l{layer}b{bank}".encode()).digest() * (SLOTS * STRIDE // 32)
            name = f"prm_wave{wave_id}_layer{layer:02d}_bank{bank:03d}.bin"
            (export_dir / name).write_bytes(data)
            shards.append({
                "layer_idx": layer, "bank_id": bank, "file": name, "byte_offset": 0,
                "num_slots": SLOTS, "byte_size": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            })
    manifest = {
        "format": "prm_v6_int4_sym_g32", "version": 1, "wave_id": wave_id, "hidden_size": 64,
        "group_size": 32, "num_slots_per_bank": SLOTS, "pkm_grid_size": 194, "pkm_heads": 8,
        "total_banks": 256, "active_bank_ids": sorted(banks), "mount_layers": MOUNT_LAYERS,
        "raw_slot_bytes": 72, "slot_stride_bytes": STRIDE, "shards": shards,
    }
    if phase is not None:
        manifest["phase"] = phase
    if opd_steps is not None:
        manifest["opd_steps"] = opd_steps
    seal = SEAL_MAP if sealed is _UNSET else sealed
    if seal is not None:
        manifest[seal_key] = seal
    (export_dir / "prm_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def merged_eval_report(manifest: Dict, kl: float = 0.02, over: Optional[Dict[int, float]] = None, **overrides) -> Dict:
    """A forward D_KL audit of the merged 256 banks, bound to ``manifest`` (the merged archive's)."""
    report = {
        "schema": "yeto.prm_v6.merged_256_bank_kl_report/v1", "merged_256_bank_eval": True,
        "quant_format": "int4_sym_g32", "shard_set_sha256": manifest["shard_set_sha256"],
        "sealed_dense_sha256": manifest["sealed_dense_sha256"], "global": {"all_tokens": 2_000_000},
        "banks_without_tokens": [], "per_mode_p95_kl": {"think": kl, "answer": kl},
        "per_bank_p95_kl": {str(b): kl for b in manifest["active_bank_ids"]},
    }
    for bank, value in (over or {}).items():
        report["per_bank_p95_kl"][str(bank)] = value
    report.update(overrides)
    return report


def merged_eval(failing: Optional[List[int]] = None, heal: bool = True, kl: float = 0.02):
    """``merged_eval_fn``: ``failing`` banks read 0.038 until tempered (``heal``), every other bank ``kl``."""
    def fn(merge_dir, manifest):
        fn.calls.append(manifest["shard_set_sha256"])
        over = {b: 0.038 for b in (failing or []) if not (heal and b in manifest["tempered_subset"])}
        return merged_eval_report(manifest, kl, over)
    fn.calls = []
    return fn


def long_context_report(drop_64k: float = 0.004, drop_256k: float = 0.006, **overrides) -> Dict:
    report = {"wave_id": 1, "baseline_model": "Kimi-K3.1 (frozen base)", "evaluations": [
        {"context_len": 65536, "task": "niah", "num_samples": 200, "baseline_accuracy": 0.97,
         "candidate_accuracy": 0.97 - drop_64k},
        {"context_len": 262144, "task": "niah", "num_samples": 200, "baseline_accuracy": 0.93,
         "candidate_accuracy": 0.93 - drop_256k},
    ]}
    report.update(overrides)
    return report


def opd_kl_report(wave_id: int, banks: List[int], kl: float = 0.021, **overrides) -> Dict:
    """The miles OPD acceptance report (prm_whitebox_opd.OPDKLAccumulator.report schema)."""
    report = {
        "schema": "miles.prm_v6.opd_kl_report/v1", "wave_id": wave_id, "p95_kl": kl, "global_p95_kl": kl,
        "max_bank_p95_kl": kl, "per_bank_p95_kl": {str(b): kl for b in banks},
        "global": {"all_tokens": 4096, "active_tokens": 3500, "p95_kl": kl},
        "failing_banks": [], "banks_without_tokens": [], "opd_steps": 255,
    }
    report.update(overrides)
    return report


def _wave_banks(w: int) -> List[int]:
    return list(range((w - 1) * 64, w * 64))


def _tmp_plan(tmp_path: Path, hosts: Optional[List[str]] = None) -> Path:
    """The production 24-node plan with every path redirected under tmp_path."""
    plan = yaml.safe_load(PLAN_24.read_text(encoding="utf-8"))
    ws, nvme = tmp_path / "workspace", tmp_path / "nvme"
    plan["cluster"]["storage"] = {"local_nvme_dir": str(nvme), "workspace_shared_dir": str(ws)}
    if hosts is not None:
        plan["cluster"]["hosts"] = hosts
        plan["cluster"]["num_nodes"] = len(hosts)
        plan.pop("parallelism", None)
    lc = plan["launcher"]
    lc["checkpoint_root"] = str(nvme / "prm_ckpt")
    lc["export_root"] = str(ws / "prm_waves")
    lc["sealed_sha256_path"] = str(ws / "prm_waves" / "sealed_pre_attn_sha256.json")
    lc["sealed_dense_state_path"] = str(ws / "prm_waves" / "sealed_pre_attn_dense.pt")
    lc["pid_state_dir"] = str(tmp_path / "pid_state")
    lc["remote_log_dir"] = str(nvme / "logs")
    lc["poll_interval_s"] = 0.0
    for w in range(1, 5):
        plan["waves"][f"wave_{w}"]["jsonl_data_path"] = str(ws / "data" / f"wave_{w}" / "*.jsonl")
        plan["waves"][f"wave_{w}"]["opd_replay_jsonl"] = str(ws / "prm_opd" / f"wave_{w}_opd_rollouts.jsonl")
    plan["gates"]["stage2_attestation_path"] = str(ws / "stage2.json")
    plan["long_context_gate"]["report_path"] = str(ws / "prm_waves" / "wave_1_int4_g32" / "long_context.json")
    plan["stage5"]["merge_target_dir"] = str(ws / "prm_final" / "merged")
    plan["stage5"]["merged_kl_report_path"] = str(ws / "prm_final" / "merged_kl.json")
    plan["stage5"]["tempering_replay_jsonl"] = str(ws / "prm_opd" / "stage5_temper_r{round}_rollouts.jsonl")
    out = tmp_path / "plan.yaml"
    out.write_text(yaml.safe_dump(plan), encoding="utf-8")
    return out


def _gate_passed_state(path: Path) -> None:
    OrchestratorState(completed_steps=["GATE_STAGE2_VERIFIED"]).save(path)


class FakeClusterLauncher(MultiNodeTorchrunLauncher):
    """Renders exactly like the real launcher, then plays the trainer's on-disk outputs."""

    calls: List[tuple] = []

    def launch_phase(self, wave, phase, *, resume=False):
        specs = self.render_all(wave, phase, resume=resume)
        assert len(specs) == self.config.num_nodes
        FakeClusterLauncher.calls.append((wave.wave_id, phase, specs))
        export_dir = Path(self.config.wave_export_dir(wave.wave_id))
        if phase == "cpt":
            write_wave_archive(export_dir, wave.wave_id, _wave_banks(wave.wave_id))
        else:
            # the trainer re-exports after OPD (manifest phase opd_done) and writes its KL report
            write_wave_archive(export_dir, wave.wave_id, _wave_banks(wave.wave_id), salt="opd",
                               phase="opd_done", opd_steps=wave.opd_steps)
            (export_dir / self.config.opd_kl_report_name).write_text(
                json.dumps(opd_kl_report(wave.wave_id, _wave_banks(wave.wave_id))))
            if wave.wave_id == 1:
                sealed = Path(self.config.sealed_sha256_path)
                sealed.write_text(json.dumps({"wave_id": 1, "sha256": SEAL_MAP,
                                              "per_rank_sha256": {"0": SEAL_MAP, "1": SEAL_MAP}}))
                # the 64k / 256k long-context evaluation of the post-OPD model
                (export_dir / "long_context.json").write_text(json.dumps(long_context_report()))
        return None

    def wipe_wave_checkpoints(self, wave_id):
        FakeClusterLauncher.calls.append((wave_id, "wipe", []))

    def launch_tempering(self, banks, *, round_idx, **kw):
        """Stage 5 subset tempering: the trainer re-exports exactly ``banks`` and writes their KL report."""
        argv = self.temper_trainer_args(banks, round_idx=round_idx, **kw)
        FakeClusterLauncher.calls.append((self.config.total_waves, "temper", argv))
        export_dir = Path(self.temper_export_dir(round_idx))
        write_wave_archive(export_dir, self.config.total_waves, sorted(banks), salt=f"temper{round_idx}",
                           phase="opd_done", opd_steps=kw["opd_steps"])
        (export_dir / self.config.opd_kl_report_name).write_text(
            json.dumps(opd_kl_report(self.config.total_waves, sorted(banks))))
        return None


def _fake_factory(config, dry_run):
    return FakeClusterLauncher(config, dry_run=dry_run, echo=lambda _msg: None)


# =================================================================================
# 1. Plan parsing + 24-node torchrun rendering
# =================================================================================


@pytest.mark.parametrize(
    "nodes,gpus,expected",
    [(24, 8, (32, 6, 24, 8, 1)), (8, 8, (32, 2, 8, 8, 1)), (1, 8, (4, 2, 8, 1, 1)), (2, 8, (16, 1, 2, 8, 1))],
)
def test_parallel_topology_derivation(nodes: int, gpus: int, expected: tuple) -> None:
    topo = derive_parallel_topology(nodes, gpus)
    assert (topo.ep, topo.edp, topo.dp, topo.tp, topo.pp) == expected
    assert topo.ep * topo.edp == nodes * gpus == topo.dp * topo.tp * topo.pp


def test_explicit_parallelism_must_match_cluster(tmp_path: Path) -> None:
    cfg = PRMLaunchConfig(hosts=HOSTS_24[:8], parallelism=ParallelTopology(8, 8, ep=32, edp=6, dp=8, tp=8))
    with pytest.raises(LaunchConfigError):
        _ = cfg.topology
    plan = yaml.safe_load(PLAN_24.read_text(encoding="utf-8"))
    with pytest.raises(LaunchConfigError, match="num_nodes=24 but 8 hosts"):
        PRMLaunchConfig.from_plan(plan, hosts=HOSTS_24[:8])


def test_wave_plan_24nodes_renders_all_nodes_with_full_accel_env(tmp_path: Path) -> None:
    raw = yaml.safe_load(PLAN_24.read_text(encoding="utf-8"))
    plan = WavePlan.from_dict(raw)
    assert (plan.num_nodes, plan.gpus_per_node, plan.total_gpus) == (24, 8, 192)
    assert plan.hosts == HOSTS_24
    assert [plan.waves[f"wave_{w}"].banks for w in range(1, 5)] == [_wave_banks(w) for w in range(1, 5)]
    assert raw["parallelism"] == {"ep": 32, "edp": 6, "dp": 24, "tp": 8, "pp": 1, "sequence_parallel": True}
    accel = raw["acceleration"]
    assert accel["require_native_blackwell_accel"] is True and accel["moe_activation_recompute"] is False
    assert accel["early_layer_no_grad_cutoff"] == "L0..L26"
    assert accel["deepep"] == {"hierarchical": True, "dispatch_dtype": "fp8", "combine_dtype": "bf16"}

    hcas = _write_preflight(tmp_path / "preflight.json", HOSTS_24)
    cfg = PRMLaunchConfig.from_plan(raw, preflight_report_path=str(tmp_path / "preflight.json"))
    launcher = MultiNodeTorchrunLauncher(cfg, dry_run=True, echo=lambda _m: None)
    t = launcher.topology
    assert (t.ep, t.edp, t.dp, t.tp, t.pp) == (32, 6, 24, 8, 1)

    spec = wave_orchestrator.wave_launch_spec(plan, plan.waves["wave_1"], cfg)
    # CPT 2040 x 8192 = 16.71M tok/step -> 5984 steps; OPD 480 x 8192 = 3.93M tok/step -> 255 steps.
    assert (cfg.global_batch_size, cfg.opd_global_batch_size) == (2040, 480)
    assert all(g % 24 == 0 and g % 6 == 0 for g in (cfg.global_batch_size, cfg.opd_global_batch_size))
    assert (spec.fill_steps, spec.polish_steps, spec.opd_steps) == (2992, 2992, 255)
    rendered = launcher.render_all(spec, "cpt")
    assert [s.host for s in rendered] == HOSTS_24
    for rank, node in enumerate(rendered):
        tr = node.torchrun_argv
        assert tr[0] == "torchrun"
        for flag in ("--nnodes=24", "--nproc_per_node=8", f"--node_rank={rank}", "--master_addr=b200-1",
                     "--master_port=29500", "--rdzv_backend=static"):
            assert flag in tr, (rank, flag)
        assert not [a for a in tr if "c10d" in a or a.startswith(("--rdzv_endpoint", "--rdzv_id"))]
        assert tr[tr.index("-m") + 1] == "miles.backends.megatron_utils.prm_cpt_trainer"
        args = node.trainer_argv
        for flag in TRAINER_FLAGS:
            assert flag in args, flag
        assert "--resume" in args  # the trainer starts clean without a checkpoint (allow_fresh)
        assert _arg_value(args, "--prm-active-banks") == ",".join(str(b) for b in range(64))
        assert _arg_value(args, "--opd-kl-report-path") == "/workspace/prm_waves/wave_1_int4_g32/opd_kl_report.json"
        assert _arg_value(args, "--metrics-jsonl") == "/tmp/data/yeto_prm_logs/wave1_cpt_metrics.jsonl"
        assert _arg_value(args, "--distributed-backend") == "nccl"
        assert [_arg_value(args, f) for f in ("--ep-size", "--dp-size", "--edp-size", "--tp-size")] == ["32", "24", "6", "8"]
        assert "--cpt-only" in args and "--opd-replay-jsonl" not in args
        assert _arg_value(args, "--checkpoint-interval") == "250"
        assert "-p" not in node.ssh_argv  # port comes from ~/.ssh/config
        assert _arg_value(args, "--hf-checkpoint") == "/workspace/prm_models/k31_pro"
        assert _arg_value(args, "--prm-router-path") == "/workspace/prm_attestations/router_hyb13.pt"
        assert _arg_value(args, "--sealed-dense-state-path") == "/workspace/prm_waves/sealed_pre_attn_dense.pt"
        assert _arg_value(args, "--sealed-sha256-path") == "/workspace/prm_waves/sealed_pre_attn_sha256.json"
        assert _arg_value(args, "--hidden-size") == "7168" and _arg_value(args, "--seq-len") == "8192"
        assert _arg_value(args, "--opd-steps") == "0"
        assert _arg_value(args, "--global-batch-size") == "2040"
        assert _arg_value(args, "--jsonl-data") == "/workspace/prm_data/wave_1/*.jsonl"
        assert _arg_value(args, "--export-dir") == "/workspace/prm_waves/wave_1_int4_g32"
        # 5.2: the production pre_attn LR and the KL mode are always explicit (never the trainer's 1e-4).
        assert float(_arg_value(args, "--lr-pre-attn")) == 1.5e-5
        assert _arg_value(args, "--opd-kl-mode") == "forward_kl"
        assert "--polish-long-seq-len" not in args  # off in the shipped plan
        for key, value in B200_ACCEL_ENV.items():
            assert node.env[key] == value
        assert node.env["NCCL_IB_HCA"] == hcas[node.host]
        assert node.env["MILES_PRM_BLOCK_FP8_BACKBONE"] == "1"
        assert node.env["MILES_REQUIRE_NATIVE_BLACKWELL_ACCEL"] == "1"
        assert "MILES_K31_KDA_BLOCK_FP8" not in node.env and "MILES_K31_KDA_BLOCK_FP8" not in node.remote_script
        assert node.env["NODE_RANK"] == str(rank) and node.env["NNODES"] == "24"
        assert node.env["MILES_K3_ATTN_RES_FUSED"] == "1" and node.env["MILES_K3_SITU_TRITON"] == "1"
        assert node.ssh_argv[0] == "ssh" and node.host in node.ssh_argv
        assert f"echo $$ > {node.remote_pidfile}" in node.remote_script and "exec torchrun" in node.remote_script
        assert "exec setsid -w bash -c" in node.remote_script
        assert "pkill" not in node.remote_script and "pgrep" not in node.remote_script

    opd = launcher.render_node(0, spec, "opd")
    assert "--resume" in opd.trainer_argv
    assert (_arg_value(opd.trainer_argv, "--fill-steps"), _arg_value(opd.trainer_argv, "--opd-steps")) == ("0", "255")
    assert _arg_value(opd.trainer_argv, "--global-batch-size") == "480"
    assert "--cpt-only" not in opd.trainer_argv
    assert _arg_value(opd.trainer_argv, "--opd-replay-jsonl") == "/workspace/prm_opd/wave_1_opd_rollouts.jsonl"
    assert "--sealed-dense-state-path" in opd.trainer_argv and "--hf-checkpoint" in opd.trainer_argv


def test_launcher_refuses_old_kda_block_fp8_env_and_dp_indivisible_batches() -> None:
    with pytest.raises(LaunchConfigError, match="MILES_K31_KDA_BLOCK_FP8"):
        MultiNodeTorchrunLauncher(PRMLaunchConfig(hosts=HOSTS_24, extra_env={"MILES_K31_KDA_BLOCK_FP8": "1"}))
    # 2052 divides by EDP=6 but not by dense DP=24 (Megatron would reject it).
    with pytest.raises(LaunchConfigError, match="multiple of dense DP=24"):
        MultiNodeTorchrunLauncher(PRMLaunchConfig(hosts=HOSTS_24, global_batch_size=2052))
    with pytest.raises(LaunchConfigError, match="opd_global_batch_size=492"):
        MultiNodeTorchrunLauncher(PRMLaunchConfig(hosts=HOSTS_24, opd_global_batch_size=492))


def test_plan_env_overrides_non_forbidden_defaults() -> None:
    raw = yaml.safe_load(PLAN_24.read_text(encoding="utf-8"))
    raw["env"]["NCCL_NVLS_ENABLE"] = "0"
    cfg = PRMLaunchConfig.from_plan(raw)
    launcher = MultiNodeTorchrunLauncher(cfg, dry_run=True, echo=lambda _m: None)
    spec = WaveLaunchSpec(wave_id=1, jsonl_data_path="/d/*.jsonl", fill_steps=1, polish_steps=1, opd_steps=1)
    node = launcher.render_node(3, spec, "cpt")
    assert node.env["NCCL_NVLS_ENABLE"] == "0" and node.env["MILES_PRM_BLOCK_FP8_BACKBONE"] == "1"
    assert any("NCCL_NVLS_ENABLE" in r and "0 (plan override)" in r for r in launcher.accel_selfcheck_table())
    raw["env"]["MILES_K31_KDA_BLOCK_FP8"] = "1"
    with pytest.raises(LaunchConfigError, match="MILES_K31_KDA_BLOCK_FP8"):
        MultiNodeTorchrunLauncher(PRMLaunchConfig.from_plan(raw))


def test_launcher_source_never_uses_fuzzy_process_matching() -> None:
    forbidden = ["pk" + "ill", "pg" + "rep", "kill" + "all"]
    for name in ("launcher.py", "wave_orchestrator.py"):
        src = (REPO_ROOT / "yeto" / "prm_v6" / name).read_text(encoding="utf-8")
        assert not [t for t in forbidden if t in src], name
    assert not [t for t in forbidden if t in BOOTSTRAP.read_text(encoding="utf-8")]


class _FakeProc:
    def __init__(self, pid: int, rc: Optional[int]) -> None:
        self.pid, self._rc = pid, rc

    def poll(self) -> Optional[int]:
        return self._rc


def test_launcher_runs_all_nodes_and_tears_down_on_first_failure(tmp_path: Path) -> None:
    hosts = HOSTS_24[:4]
    _write_preflight(tmp_path / "pf.json", hosts)
    run_calls: List[List[str]] = []

    def fake_run(argv, **_kw):
        run_calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, "", "")

    def make(rcs: Dict[str, Optional[int]]):
        popened: List[List[str]] = []

        def fake_popen(argv, **_kw):
            popened.append(argv)
            host = next(h for h in hosts if h in argv)
            return _FakeProc(pid=4_000_000 + hosts.index(host), rc=rcs[host])  # never-alive PIDs
        cfg = PRMLaunchConfig(hosts=hosts, preflight_report_path=str(tmp_path / "pf.json"), hf_checkpoint="/w/k31",
                              pid_state_dir=str(tmp_path / "pids"), poll_interval_s=0.0, teardown_grace_s=0.0)
        return MultiNodeTorchrunLauncher(cfg, popen_fn=fake_popen, run_fn=fake_run, echo=lambda _m: None), popened

    spec = WaveLaunchSpec(wave_id=1, jsonl_data_path="/data/*.jsonl", fill_steps=4, polish_steps=4, opd_steps=2)
    launcher, popened = make({h: 0 for h in hosts})
    result = launcher.launch_phase(spec, "cpt")
    assert result.returncodes == {h: 0 for h in hosts} and len(popened) == 4
    assert sum(1 for c in run_calls if "get_sparse_adamw_lib" in c[-1]) == 4  # one precompile per host
    assert not any((tmp_path / "pids" / h / "active_pid.json").exists() for h in hosts)

    run_calls.clear()
    launcher, _ = make({hosts[0]: None, hosts[1]: 3, hosts[2]: None, hosts[3]: None})
    with pytest.raises(LaunchError, match="exited with code 3"):
        launcher.launch_phase(spec, "cpt")
    terminates = [c for c in run_calls if "kill -TERM" in c[-1]]
    assert len(terminates) == 3  # the three still-running nodes, by their recorded pid files
    assert all("pkill" not in c[-1] and "pgrep" not in c[-1] for c in terminates)
    assert not any((tmp_path / "pids" / h / "active_pid.json").exists() for h in hosts)


def test_launcher_refuses_real_launch_without_hca_allowlist(tmp_path: Path) -> None:
    cfg = PRMLaunchConfig(hosts=HOSTS_24, pid_state_dir=str(tmp_path / "p"))
    popen_calls: List = []
    launcher = MultiNodeTorchrunLauncher(cfg, popen_fn=lambda *a, **k: popen_calls.append(a), echo=lambda _m: None)
    spec = WaveLaunchSpec(wave_id=1, jsonl_data_path="/d/*.jsonl", fill_steps=1, polish_steps=1, opd_steps=1)
    with pytest.raises(LaunchError, match="NCCL_IB_HCA is unresolved"):
        launcher.launch_phase(spec, "cpt")
    assert popen_calls == []


# =================================================================================
# 2. Orchestrator CLI: dry-run, empty executors, --cpt-only, --wave all
# =================================================================================


def test_cli_dry_run_prints_24_torchrun_commands_and_writes_no_state(tmp_path: Path, capsys) -> None:
    state_file = tmp_path / "state" / "state.json"
    rc = wave_orchestrator.main(["--plan", str(PLAN_24), "--state-file", str(state_file), "--wave", "all", "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert not state_file.exists() and not state_file.parent.exists()
    for w in range(1, 5):
        for phase in ("cpt", "opd"):
            for rank in range(24):
                assert out.count(f"torchrun_wave{w}_{phase}_node{rank}.log") == 1
    assert out.count("--nnodes=24 --nproc_per_node=8") == 4 * 2 * 24
    assert out.count("--rdzv_backend=static") == 4 * 2 * 24 and "c10d" not in out
    assert "12 (2x8 B200) sampler groups" in out and "EP=32 EDP=6 DP=24 TP=8 PP=1" in out


def test_dry_run_over_existing_state_leaves_it_byte_identical(tmp_path: Path) -> None:
    state_file = tmp_path / "state.json"
    _gate_passed_state(state_file)
    before = state_file.read_bytes()
    assert wave_orchestrator.main(["--plan", str(PLAN_24), "--state-file", str(state_file),
                                   "--wave", "1", "--cpt-only", "--dry-run"]) == 0
    assert state_file.read_bytes() == before
    assert not any("DONE" in s or s.startswith("WAVE_") for s in OrchestratorState.load(state_file).completed_steps)


def test_empty_executors_are_refused_not_marked_done(tmp_path: Path) -> None:
    state_file = tmp_path / "state.json"
    _gate_passed_state(state_file)
    plan = WavePlan.from_yaml(PLAN_24)
    orch = WaveOrchestrator(plan, state_file, tmp_path / "pre_attn.json")
    with pytest.raises(MissingExecutorError, match="Refusing to mark"):
        orch.run_wave_1()
    with pytest.raises(MissingExecutorError):
        orch.run_wave_1(cpt_fn=lambda: None, cpt_only=True)  # export verification still missing
    assert OrchestratorState.load(state_file).completed_steps == ["GATE_STAGE2_VERIFIED"]


def test_cli_real_mode_without_preflight_fails_before_any_step(tmp_path: Path, capsys) -> None:
    plan_path = _tmp_plan(tmp_path)
    state_file = tmp_path / "state.json"
    _gate_passed_state(state_file)
    rc = wave_orchestrator.main(["--plan", str(plan_path), "--state-file", str(state_file), "--wave", "1", "--cpt-only"])
    assert rc == 1
    assert "NCCL_IB_HCA is unresolved" in capsys.readouterr().err
    assert OrchestratorState.load(state_file).completed_steps == ["GATE_STAGE2_VERIFIED"]


def test_cli_cpt_only_records_awaiting_opd_then_resumes_opd(tmp_path: Path) -> None:
    hosts = HOSTS_24
    plan_path = _tmp_plan(tmp_path)
    _write_preflight(tmp_path / "pf.json", hosts)
    state_file = tmp_path / "state.json"
    _gate_passed_state(state_file)
    FakeClusterLauncher.calls = []
    base = ["--plan", str(plan_path), "--state-file", str(state_file), "--preflight-report", str(tmp_path / "pf.json")]

    assert wave_orchestrator.main(base + ["--wave", "1", "--cpt-only"], launcher_factory=_fake_factory) == 0
    state = OrchestratorState.load(state_file)
    for step in ("WAVE_1_CPT_FILL_50PCT", "WAVE_1_CPT_POLISH_50PCT", "WAVE_1_HOST_EXPORT", cpt_awaiting_opd_step(1)):
        assert state.is_step_done(step), step
    assert state.awaiting_opd_waves == [1]
    assert not state.is_step_done("WAVE_1_MORPH_SAMPLER_OPD") and not state.is_step_done("WAVE_1_WHITE_BOX_OPD")
    assert [(w, p) for w, p, _ in FakeClusterLauncher.calls] == [(1, "cpt")]
    cpt_specs = FakeClusterLauncher.calls[0][2]
    assert len(cpt_specs) == 24 and all("--cpt-only" in s.trainer_argv for s in cpt_specs)

    # Resume OPD later: CPT is not relaunched; missing rollout replay blocks first.
    assert wave_orchestrator.main(base + ["--wave", "1"], launcher_factory=_fake_factory) == 1
    assert OrchestratorState.load(state_file).awaiting_opd_waves == [1]
    replay = tmp_path / "workspace" / "prm_opd" / "wave_1_opd_rollouts.jsonl"
    replay.parent.mkdir(parents=True)
    replay.write_text('{"token_ids": [1, 2]}\n')
    assert wave_orchestrator.main(base + ["--wave", "1"], launcher_factory=_fake_factory) == 0
    state = OrchestratorState.load(state_file)
    assert state.awaiting_opd_waves == [] and state.current_wave == 2
    assert state.wave_metrics["wave_1_kl"] == pytest.approx(0.021)
    # 7.1: the seal is the canonical per-parameter digest, not the SHA-256 of the seal JSON file.
    seal_file = tmp_path / "workspace" / "prm_waves" / "sealed_pre_attn_sha256.json"
    assert state.sealed_pre_attn_sha256 == SEAL_DIGEST != compute_file_sha256(seal_file)
    assert state.sealed_digest_scheme == SEAL_SCHEME_PER_PARAM and set(state.sealed_per_rank_sha256) == {"0", "1"}
    assert state.is_step_done("WAVE_1_LONG_CONTEXT_GATE") and state.wave_metrics["wave_1_long_context"]["passed"]
    assert [(w, p) for w, p, _ in FakeClusterLauncher.calls] == [(1, "cpt"), (1, "opd"), (1, "wipe")]


def _all_waves_ready(tmp_path: Path):
    plan_path = _tmp_plan(tmp_path)
    _write_preflight(tmp_path / "pf.json", HOSTS_24)
    state_file = tmp_path / "state.json"
    _gate_passed_state(state_file)
    for w in range(1, 5):
        replay = tmp_path / "workspace" / "prm_opd" / f"wave_{w}_opd_rollouts.jsonl"
        replay.parent.mkdir(parents=True, exist_ok=True)
        replay.write_text('{"token_ids": [1]}\n')
    FakeClusterLauncher.calls = []
    base = ["--plan", str(plan_path), "--state-file", str(state_file), "--preflight-report", str(tmp_path / "pf.json")]
    return base, state_file, tmp_path / "workspace" / "prm_final"


def test_cli_wave_all_merges_real_binary_shards_and_waits_for_the_merged_state_audit(tmp_path: Path, capsys) -> None:
    base, state_file, final = _all_waves_ready(tmp_path)
    merged, report_path = final / "merged", final / "merged_kl.json"

    # 7.2: the four waves' own OPD reports all pass, yet they are a baseline only: Stage 5 merges the
    # archives and stops for the forward D_KL evaluation of the merged 256 banks.
    assert wave_orchestrator.main(base + ["--wave", "all"], launcher_factory=_fake_factory) == 1
    err = capsys.readouterr().err
    assert "audit pending" in err and "merged_256_bank_eval=true" in err and "--prm-router-path" in err
    state = OrchestratorState.load(state_file)
    assert state.current_wave == 5 and not state.is_completed
    assert state.is_step_done("STAGE_5_MERGED") and not state.is_step_done("STAGE_5_MERGE_AUDIT_TEMPER_DONE")
    pending = json.loads((merged / "prm_manifest.json").read_text())
    assert pending["stage5_audit_status"] == "pending" and pending["sealed_dense_sha256"] == SEAL_DIGEST

    # A stitched wave report in the audit's place is refused.
    stitched = {"per_bank_p95_kl": {str(b): 0.02 for b in range(256)}, "global": {"all_tokens": 9},
                "banks_without_tokens": [], "failing_banks": []}
    report_path.write_text(json.dumps(stitched))
    assert wave_orchestrator.main(base + ["--wave", "all"], launcher_factory=_fake_factory) == 1
    assert "not a merged-state audit" in capsys.readouterr().err
    assert not OrchestratorState.load(state_file).is_completed

    # The real merged-state report, bound to the merged shard set, completes Stage 5.
    report_path.write_text(json.dumps(merged_eval_report(pending, kl=0.019)))
    assert wave_orchestrator.main(base + ["--wave", "all"], launcher_factory=_fake_factory) == 0
    state = OrchestratorState.load(state_file)
    assert state.is_completed and state.is_step_done("STAGE_5_MERGE_AUDIT_TEMPER_DONE")
    # Each wave trained exactly once despite the reruns; nothing was tempered.
    assert sorted((w, p) for w, p, _ in FakeClusterLauncher.calls if p != "wipe") == sorted(
        (w, p) for w in range(1, 5) for p in ("cpt", "opd"))

    manifest = json.loads((merged / "prm_manifest.json").read_text())
    assert manifest["stage5_audit_status"] == "passed" and manifest["stage5_audit"]["merged_256_bank_eval"] is True
    assert manifest["stage5_audit"]["quant_format"] == "int4_sym_g32"
    assert {b["p95_kl"] for b in manifest["banks"].values()} == {0.019}
    assert {b["wave_opd_p95_kl"] for b in manifest["banks"].values()} == {0.021}  # baseline, kept apart
    assert manifest["total_banks"] == 256 and manifest["active_bank_ids"] == list(range(256))
    assert manifest["covers_all_banks"] is True and manifest["wave_ids"] == [1, 2, 3, 4]
    assert len(manifest["shards"]) == 256 * len(MOUNT_LAYERS)
    for shard in manifest["shards"]:
        data = (merged / shard["file"]).read_bytes()
        assert len(data) == shard["byte_size"] and hashlib.sha256(data).hexdigest() == shard["sha256"]
        assert b"PRM_V6_BANK" not in data
    assert manifest["pre_attn_sha256"] == manifest["sealed_dense_sha256"] == state.sealed_pre_attn_sha256
    assert manifest["sealed_dense_sha256_per_param"] == SEAL_MAP


def test_cli_stage5_default_tempering_executor_tempers_the_failing_subset(tmp_path: Path, capsys) -> None:
    """7.2: the CLI binds the default tempering executor: targeted replay check -> short OPD on the
    failing banks -> subset re-export replaces only their merged shards -> the merged state is audited again."""
    base, state_file, final = _all_waves_ready(tmp_path)
    merged, report_path = final / "merged", final / "merged_kl.json"
    argv = base + ["--wave", "all"]
    assert wave_orchestrator.main(argv, launcher_factory=_fake_factory) == 1
    capsys.readouterr()
    pending = json.loads((merged / "prm_manifest.json").read_text())
    before = {s["file"]: (merged / s["file"]).read_bytes() for s in pending["shards"]}
    failing = [12, 85, 201]
    report_path.write_text(json.dumps(merged_eval_report(pending, over={b: 0.038 for b in failing})))

    # The subset's targeted rollouts come first.
    assert wave_orchestrator.main(argv, launcher_factory=_fake_factory) == 1
    err = capsys.readouterr().err
    assert "targeted rollout replay for banks [12, 85, 201] not found" in err and "--wave-active-banks 12,85,201" in err
    assert not [c for c in FakeClusterLauncher.calls if c[1] == "temper"]
    replay = tmp_path / "workspace" / "prm_opd" / "stage5_temper_r1_rollouts.jsonl"
    replay.write_text('{"token_ids": [1, 2]}\n')

    # Tempering runs; the report of the archive before tempering no longer matches it.
    assert wave_orchestrator.main(argv, launcher_factory=_fake_factory) == 1
    assert "was not computed on this merged archive" in capsys.readouterr().err
    temper_calls = [c for c in FakeClusterLauncher.calls if c[1] == "temper"]
    assert len(temper_calls) == 1
    targv = temper_calls[0][2]
    assert _arg_value(targv, "--prm-active-banks") == "12,85,201" and _arg_value(targv, "--banks-per-wave") == "3"
    assert (_arg_value(targv, "--fill-steps"), _arg_value(targv, "--polish-steps")) == ("0", "0")
    assert _arg_value(targv, "--opd-steps") == "26"  # ceil(0.1B / (480 x 8192))
    assert _arg_value(targv, "--prm-init-archive-dir") == str(merged)
    assert _arg_value(targv, "--opd-replay-jsonl") == str(replay)
    assert float(_arg_value(targv, "--lr-pre-attn")) == 1.5e-5 and "--cpt-only" not in targv
    state = OrchestratorState.load(state_file)
    assert [r["banks"] for r in state.stage5_temper_rounds] == [failing] and not state.is_completed

    # The fresh evaluation of the tempered archive passes: Stage 5 completes without tempering again.
    tempered = json.loads((merged / "prm_manifest.json").read_text())
    assert tempered["tempered_subset"] == failing and tempered["shard_set_sha256"] != pending["shard_set_sha256"]
    report_path.write_text(json.dumps(merged_eval_report(tempered)))
    assert wave_orchestrator.main(argv + ["--stage5-only"], launcher_factory=_fake_factory) == 0
    assert len([c for c in FakeClusterLauncher.calls if c[1] == "temper"]) == 1
    final_manifest = json.loads((merged / "prm_manifest.json").read_text())
    assert final_manifest["stage5_audit_status"] == "passed" and final_manifest["tempered_subset"] == failing
    assert OrchestratorState.load(state_file).is_completed
    for shard in final_manifest["shards"]:
        data = (merged / shard["file"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == shard["sha256"]
        if shard["bank_id"] in failing:
            assert shard["file"].startswith("tempered_r1_") and shard["file"] not in before
        else:
            assert data == before[shard["file"]], shard["file"]  # the 253 compliant banks: identical bytes
    assert len(final_manifest["shards"]) == 256 * len(MOUNT_LAYERS)


# =================================================================================
# Stage 5 directly: missing / corrupt archives, seals, merged-state audit, tempering
# =================================================================================


def _stage5_setup(tmp_path: Path, **plan_kw):
    plan = WavePlan(workspace_dir=str(tmp_path / "ws"), stage5_merge_dir=str(tmp_path / "merged"), **plan_kw)
    orch = WaveOrchestrator(plan, tmp_path / "state.json", tmp_path / "pre_attn.json")
    orch.state.sealed_pre_attn_sha256 = SEAL_DIGEST
    orch.state.sealed_digest_scheme = SEAL_SCHEME_PER_PARAM
    dirs = {w: tmp_path / "ws" / "prm_waves" / f"wave_{w}_int4_g32" for w in range(1, 5)}
    for w, d in dirs.items():
        write_wave_archive(d, w, _wave_banks(w))
    return orch, dirs


def test_stage5_blocks_on_missing_or_corrupt_wave_archive(tmp_path: Path) -> None:
    orch, dirs = _stage5_setup(tmp_path)
    audit = merged_eval()
    victim = dirs[3] / "prm_wave3_layer30_bank150.bin"
    victim.unlink()
    with pytest.raises(Stage5MergeError, match="Shard file missing"):
        orch.run_stage_5(merged_eval_fn=audit)
    assert not (tmp_path / "merged" / "prm_manifest.json").exists()

    write_wave_archive(dirs[3], 3, _wave_banks(3))
    victim.write_bytes(b"\x00" * (SLOTS * STRIDE))  # same size, different bytes
    with pytest.raises(Stage5MergeError, match="SHA-256 mismatch"):
        orch.run_stage_5(merged_eval_fn=audit)

    (dirs[4] / "prm_manifest.json").unlink()
    write_wave_archive(dirs[3], 3, _wave_banks(3))
    with pytest.raises(Stage5MergeError, match="manifest not found"):
        orch.run_stage_5(merged_eval_fn=audit)
    assert not orch.state.is_completed and audit.calls == []


@pytest.mark.parametrize("break_wave, kw, needle", [
    (3, {"sealed": None}, "Wave 3 manifest records no sealed_dense_sha256"),
    (2, {"sealed": "0f" * 32}, r"Wave\(s\) \[2\] carry a different sealed_dense_sha256 than wave 1"),
    (4, {"sealed": {"pre_attn.L27": "ab" * 32}}, r"Wave\(s\) \[4\] carry a different"),  # one parameter less
    (1, {"sealed": "not-a-digest"}, "Wave 1 manifest has a malformed sealed dense digest"),
])
def test_stage5_refuses_a_missing_or_different_sealed_dense_digest_before_copying(tmp_path, break_wave, kw, needle):
    """7.1: the four manifests must carry one sealed dense digest; nothing is copied otherwise."""
    orch, dirs = _stage5_setup(tmp_path)
    write_wave_archive(dirs[break_wave], break_wave, _wave_banks(break_wave), **kw)
    audit = merged_eval()
    with pytest.raises(Stage5MergeError, match=needle):
        orch.run_stage_5(merged_eval_fn=audit)
    assert not (tmp_path / "merged").exists() and audit.calls == [] and not orch.state.is_completed


def test_stage5_seal_forms_compare_canonically_and_must_equal_the_wave1_seal(tmp_path: Path) -> None:
    orch, dirs = _stage5_setup(tmp_path)
    # Map form, digest form (upper case) and a pre-sealed_dense manifest (pre_attn_sha256 only) agree.
    write_wave_archive(dirs[2], 2, _wave_banks(2), sealed=SEAL_DIGEST.upper())
    write_wave_archive(dirs[3], 3, _wave_banks(3), sealed=SEAL_DIGEST, seal_key="pre_attn_sha256")
    manifest = orch.run_stage_5(merged_eval_fn=merged_eval())
    assert manifest["sealed_dense_sha256"] == SEAL_DIGEST and manifest["stage5_audit_status"] == "passed"

    # All four agree with each other but not with the seal Wave 1 recorded.
    other, other_dirs = _stage5_setup(tmp_path / "other")
    for w, d in other_dirs.items():
        write_wave_archive(d, w, _wave_banks(w), sealed="12" * 32)
    with pytest.raises(Stage5MergeError, match="the seal recorded after Wave 1 is"):
        other.run_stage_5(merged_eval_fn=merged_eval())
    assert not (tmp_path / "other" / "merged").exists()


def test_stage5_refuses_stitched_wave_reports_as_the_global_audit(tmp_path: Path) -> None:
    """7.2: only a forward D_KL audit of the merged int4_sym_g32 state, bound to the merged bytes, passes."""
    orch, _ = _stage5_setup(tmp_path)
    stitched = {b: 0.02 for b in range(256)}  # what merge_wave_kl_reports returns: every bank "passes"
    with pytest.raises(WaveOrchestratorError, match="baseline only and never replace it"):
        orch.run_stage_5(stitched)
    with pytest.raises(WaveOrchestratorError, match="has no merged-state"):
        orch.run_stage_5()
    with pytest.raises(WaveOrchestratorError, match="misses 1 of 256"):
        orch.run_stage_5({b: 0.02 for b in range(255)}, merged_eval_fn=merged_eval())
    pending = json.loads((tmp_path / "merged" / "prm_manifest.json").read_text())
    assert pending["stage5_audit_status"] == "pending" and not orch.state.is_completed

    good = merged_eval_report(pending)
    wave_report = dict(opd_kl_report(1, list(range(256))), shard_set_sha256=pending["shard_set_sha256"])
    cases = [
        (wave_report, "not a merged-state audit"),
        (dict(good, merged_256_bank_eval="true"), "not a merged-state audit"),
        (dict(good, quant_format="bf16"), "quant_format is 'bf16'"),
        (dict(good, wave_id=4), "wave-internal report"),
        (dict(good, shard_set_sha256="00" * 32), "was not computed on this merged archive"),
        (dict(good, sealed_dense_sha256="12" * 32), "another sealed dense state"),
        (dict(good, **{"global": {"all_tokens": 0}}), "counts 0 evaluated tokens"),
        (dict(good, banks_without_tokens=[7]), "never routed to"),
        (dict(good, per_bank_p95_kl={k: v for k, v in good["per_bank_p95_kl"].items() if k != "255"}),
         "misses 1 of 256 merged banks"),
        (dict(good, per_bank_p95_kl=dict(good["per_bank_p95_kl"], **{"3": float("nan")})), "finite number"),
    ]
    for report, needle in cases:
        with pytest.raises(WaveOrchestratorError, match=needle):
            orch.run_stage_5(stitched, merged_eval_report=report)
        assert not orch.state.is_completed, needle

    # Every bank passes but a mode regressed: bank tempering cannot fix it.
    with pytest.raises(KLAcceptanceError, match="mode"):
        orch.run_stage_5(merged_eval_report=dict(good, per_mode_p95_kl={"think": 0.05, "answer": 0.01}))

    manifest = orch.run_stage_5(stitched, merged_eval_report=good)
    assert orch.state.is_completed and manifest["stage5_audit_status"] == "passed"
    assert manifest["stage5_audit"]["wave_opd_baseline_recorded"] is True
    assert manifest["stage5_audit"]["evaluated_shard_set_sha256"] == manifest["shard_set_sha256"]


def _temper_into(tmp_path: Path):
    def temper(banks: List[int]) -> Path:
        temper.rounds.append(list(banks))
        out = tmp_path / f"tempered_{len(temper.rounds)}"
        write_wave_archive(out, 9, banks, salt=f"tempered{len(temper.rounds)}")
        return out
    temper.rounds = []
    return temper


def test_stage5_tempers_only_exceeding_banks_from_real_archive(tmp_path: Path) -> None:
    orch, _ = _stage5_setup(tmp_path)
    exceeding = [12, 85, 201]
    with pytest.raises(WaveOrchestratorError, match="no tempering executor"):
        orch.run_stage_5(merged_eval_fn=merged_eval(failing=exceeding))

    first = orch.run_stage_5(merged_eval_fn=merged_eval())
    before = {s["file"]: s["sha256"] for s in first["shards"]}
    merged = tmp_path / "merged"
    before_bytes = {name: (merged / name).read_bytes() for name in before}

    audit, temper = merged_eval(failing=exceeding), _temper_into(tmp_path)
    manifest = orch.run_stage_5(merged_eval_fn=audit, tempering_fn=temper)
    assert manifest["tempered_subset"] == exceeding and temper.rounds == [exceeding]
    # audited before tempering and again on the tempered archive (another shard set)
    assert len(audit.calls) == 2 and audit.calls[0] != audit.calls[1] == manifest["shard_set_sha256"]
    assert [r["banks"] for r in manifest["stage5_audit"]["tempering_rounds"]] == [exceeding]
    for shard in manifest["shards"]:
        if shard["bank_id"] in exceeding:
            assert shard["file"].startswith("tempered_r1_") and shard["sha256"] not in before.values()
        else:
            assert before[shard["file"]] == shard["sha256"] == compute_file_sha256(merged / shard["file"])
            assert (merged / shard["file"]).read_bytes() == before_bytes[shard["file"]]
    assert not any((merged / f"prm_wave{(b // 64) + 1}_layer27_bank{b:03d}.bin").exists() for b in exceeding)
    assert all(manifest["banks"][str(b)]["tempered"] == (b in exceeding) for b in range(256))

    # A rerun replays the recorded round (no executor needed) and lands on the same archive.
    again = orch.run_stage_5(merged_eval_fn=merged_eval(failing=exceeding))
    assert again["shard_set_sha256"] == manifest["shard_set_sha256"] and again["tempered_subset"] == exceeding
    assert temper.rounds == [exceeding]


def test_stage5_tempering_limits_come_from_the_plan(tmp_path: Path) -> None:
    raw = yaml.safe_load(PLAN_24.read_text(encoding="utf-8"))
    raw["stage5"].update(global_kl_threshold=0.025, tempering_max_banks=2, tempering_max_rounds=3)
    plan = WavePlan.from_dict(raw)
    assert (plan.stage5_kl_threshold, plan.stage5_tempering_max_banks, plan.stage5_tempering_max_rounds) == (0.025, 2, 3)
    assert WavePlan.from_yaml(PLAN_24).stage5_tempering_max_banks == 64
    for bad in (0, 65):
        raw["stage5"]["tempering_max_banks"] = bad
        with pytest.raises(WaveOrchestratorError, match="tempering_max_banks"):
            WavePlan.from_dict(raw)

    # tempering_max_banks: three failing banks are one too many.
    orch, _ = _stage5_setup(tmp_path / "cap", stage5_tempering_max_banks=2)
    temper = _temper_into(tmp_path / "cap")
    with pytest.raises(WaveOrchestratorError, match=r"Too many banks \(3 > 2\)"):
        orch.run_stage_5(merged_eval_fn=merged_eval(failing=[12, 85, 201]), tempering_fn=temper)
    assert temper.rounds == []

    # global_kl_threshold: 0.02 passes the 0.030 wave threshold but not a 0.015 Stage 5 one.
    strict, _ = _stage5_setup(tmp_path / "strict", stage5_global_kl_threshold=0.015, stage5_tempering_max_banks=64)
    with pytest.raises(WaveOrchestratorError, match=r"Too many banks \(256 > 64\)"):
        strict.run_stage_5(merged_eval_fn=merged_eval(kl=0.02), tempering_fn=_temper_into(tmp_path / "strict"))

    # tempering_max_rounds: banks that never heal stop Stage 5 instead of looping.
    stuck, _ = _stage5_setup(tmp_path / "stuck", stage5_tempering_max_rounds=2)
    temper = _temper_into(tmp_path / "stuck")
    with pytest.raises(KLAcceptanceError, match=r"still exceed D_KL 0.03 in the merged state after 2 tempering"):
        stuck.run_stage_5(merged_eval_fn=merged_eval(failing=[7], heal=False), tempering_fn=temper)
    assert temper.rounds == [[7], [7]] and not stuck.state.is_completed


def test_stage5_static_report_cannot_vouch_for_the_tempered_archive(tmp_path: Path) -> None:
    orch, _ = _stage5_setup(tmp_path)
    merged = tmp_path / "merged"
    with pytest.raises(WaveOrchestratorError, match="has no merged-state"):
        orch.run_stage_5()
    pending = json.loads((merged / "prm_manifest.json").read_text())
    temper = _temper_into(tmp_path)
    with pytest.raises(WaveOrchestratorError, match="Evaluate the merged state again"):
        orch.run_stage_5(merged_eval_report=merged_eval_report(pending, over={40: 0.05}), tempering_fn=temper)
    assert temper.rounds == [[40]] and not orch.state.is_completed
    tempered = json.loads((merged / "prm_manifest.json").read_text())
    assert tempered["stage5_audit_status"] == "pending" and tempered["tempered_subset"] == [40]
    # the old report is refused; a report of the tempered archive is accepted
    with pytest.raises(WaveOrchestratorError, match="was not computed on this merged archive"):
        orch.run_stage_5(merged_eval_report=merged_eval_report(pending))
    final = orch.run_stage_5(merged_eval_report=merged_eval_report(tempered))
    assert final["stage5_audit_status"] == "passed" and temper.rounds == [[40]]

    # A tempered archive of another sealed dense state or another geometry is refused.
    other, _ = _stage5_setup(tmp_path / "other")

    def wrong_seal(banks):
        out = tmp_path / "other" / "bad_seal"
        write_wave_archive(out, 9, banks, salt="x", sealed="12" * 32)
        return out

    with pytest.raises(Stage5MergeError, match="trained against sealed dense state"):
        other.run_stage_5(merged_eval_fn=merged_eval(failing=[3]), tempering_fn=wrong_seal)


def test_stage5_uses_the_miles_merge_cli_then_verifies_every_shard(tmp_path: Path) -> None:
    """7.1: merge_fn (the Miles merge_waves CLI) merges once; its result is verified against the wave
    manifests and its manifest keys are kept."""
    orch, dirs = _stage5_setup(tmp_path)
    merged = tmp_path / "merged"
    calls = []

    def miles_cli(wave_dirs, output_dir, sealed_digest):
        calls.append(([str(d) for d in wave_dirs], str(output_dir), sealed_digest))
        shards = []
        for d in wave_dirs:
            m = json.loads((d / "prm_manifest.json").read_text())
            for sh in m["shards"]:
                (output_dir / sh["file"]).write_bytes((d / sh["file"]).read_bytes())
                shards.append(sh)
        (output_dir / "prm_manifest.json").write_text(json.dumps({
            "format": "prm_v6_int4_sym_g32", "shards": shards, "sealed_dense_sha256": SEAL_MAP,
            "sqnr_summary": {"min_db": 21.3}, "merged_from": [{"wave_id": w} for w in (1, 2, 3, 4)]}))
        return {"status": "merged", "sealed_dense_sha256": sealed_digest}

    manifest = orch.run_stage_5(merged_eval_fn=merged_eval(), merge_fn=miles_cli)
    assert calls == [([str(dirs[w]) for w in (1, 2, 3, 4)], str(merged), SEAL_DIGEST)]
    assert manifest["sqnr_summary"] == {"min_db": 21.3} and len(manifest["merged_from"]) == 4
    assert manifest["sealed_dense_sha256"] == SEAL_DIGEST and manifest["stage5_audit"]["merged_by"].startswith("miles")
    orch.run_stage_5(merged_eval_fn=merged_eval(), merge_fn=miles_cli)
    assert len(calls) == 1  # a rerun does not copy 1.2 TB again

    # A CLI that recorded another seal, or left a wrong shard behind, is caught.
    bad, _ = _stage5_setup(tmp_path / "bad")
    with pytest.raises(Stage5MergeError, match="merge CLI recorded sealed_dense_sha256"):
        bad.run_stage_5(merged_eval_fn=merged_eval(),
                        merge_fn=lambda w, o, s: {"status": "merged", "sealed_dense_sha256": "12" * 32})

    launcher = MultiNodeTorchrunLauncher(PRMLaunchConfig(hosts=HOSTS_24, miles_root=str(tmp_path / "no_miles")))
    assert launcher.miles_merge_cli_available() is False
    argv = launcher.merge_waves_argv(["/w1", "/w2"], "/out", sealed_dense_sha256=SEAL_DIGEST, json_report="/r.json")
    assert argv[:3] == ["python3", "-m", "miles_plugins.models.kimi_k3.prm_v6.merge_waves"]
    assert argv[3:] == ["--wave-dirs", "/w1", "/w2", "--output-dir", "/out", "--sealed-dense-sha256", SEAL_DIGEST,
                        "--json-report", "/r.json"]
    rejected = MultiNodeTorchrunLauncher(
        PRMLaunchConfig(hosts=HOSTS_24),
        run_fn=lambda *a, **k: subprocess.CompletedProcess(a, 1, "", "merge_waves: merge rejected: seal"))
    with pytest.raises(LaunchError, match="rejected the Stage 5 merge"):
        rejected.run_merge_waves(["/w1"], "/out")


# =================================================================================
# 7.1: the sealed dense state is compared by its per-parameter digests
# =================================================================================


def test_seal_is_verified_by_per_parameter_digests_not_by_the_json_file_bytes(tmp_path: Path) -> None:
    seal_file = tmp_path / "sealed_pre_attn_sha256.json"
    seal = {"wave_id": 1, "sha256": SEAL_MAP, "per_rank_sha256": {"0": SEAL_MAP, "1": dict(SEAL_MAP, x="11" * 32)}}
    seal_file.write_text(json.dumps(seal))
    plan = WavePlan(workspace_dir=str(tmp_path / "ws"))
    orch = WaveOrchestrator(plan, tmp_path / "state.json", seal_file)
    # a state an older orchestrator wrote: the SHA-256 of the seal file's bytes
    orch.state.sealed_pre_attn_sha256 = compute_file_sha256(seal_file)
    orch.verify_pre_attn_hash(2, "pre-CPT")
    state = OrchestratorState.load(tmp_path / "state.json")
    assert state.sealed_pre_attn_sha256 == SEAL_DIGEST and state.sealed_digest_scheme == SEAL_SCHEME_PER_PARAM

    # Rewriting the same seal (key order, whitespace, upper-case digests) is not tampering.
    reordered = {"per_rank_sha256": {"1": dict(reversed(list(seal["per_rank_sha256"]["1"].items()))), "0": SEAL_MAP},
                 "sha256": {k: v.upper() for k, v in reversed(list(SEAL_MAP.items()))}, "wave_id": 1}
    seal_file.write_text(json.dumps(reordered, indent=4))
    assert compute_file_sha256(seal_file) != orch.state.sealed_pre_attn_sha256
    orch.verify_pre_attn_hash(2, "post-CPT")

    # One changed parameter digest is: on rank 0 ...
    seal_file.write_text(json.dumps(dict(seal, sha256=dict(SEAL_MAP, **{"pre_attn.L27": "00" * 32}))))
    with pytest.raises(PreAttnTamperError, match="Pre-attn tampering detected in Wave 3"):
        orch.verify_pre_attn_hash(3, "post-OPD")
    # ... or on another rank only (TP shards differ per rank).
    drifted = dict(seal, per_rank_sha256={"0": SEAL_MAP, "1": dict(SEAL_MAP, x="22" * 32)})
    seal_file.write_text(json.dumps(drifted))
    with pytest.raises(PreAttnTamperError, match=r"rank digests changed: \['1'\]"):
        orch.verify_pre_attn_hash(3, "post-OPD")
    seal_file.write_text(json.dumps({"wave_id": 1, "sha256": {}}))
    with pytest.raises(WaveOrchestratorError, match="empty seal"):
        orch.verify_pre_attn_hash(3, "post-OPD")

    assert normalize_sealed_dense_sha256(SEAL_DIGEST.upper()) == SEAL_DIGEST == normalize_sealed_dense_sha256(
        dict(reversed(list(SEAL_MAP.items()))))
    assert normalize_sealed_dense_sha256(None) is None and normalize_sealed_dense_sha256({}) is None
    with pytest.raises(ValueError):
        normalize_sealed_dense_sha256("abc")


# =================================================================================
# 7.3: Wave 1 long-context regression gate and the Polish long-sequence mix
# =================================================================================


def _wave1_ready_for_gate(tmp_path: Path, **plan_kw):
    plan = WavePlan(workspace_dir=str(tmp_path / "ws"), waves={"wave_1": wave_orchestrator.WaveConfig(
        wave_id=1, banks=_wave_banks(1))}, **plan_kw)
    state_file = tmp_path / "state.json"
    _gate_passed_state(state_file)
    seal_file = tmp_path / "seal.json"
    seal_file.write_text(json.dumps({"wave_id": 1, "sha256": SEAL_MAP}))
    return WaveOrchestrator(plan, state_file, seal_file), state_file


def _run_wave1(orch: WaveOrchestrator, gate_fn, wipe=None, **kw) -> None:
    orch.run_wave_1(cpt_fn=lambda: None, export_fn=lambda d: None, opd_rollout_fn=lambda: None,
                    opd_train_fn=lambda: 0.02, wipe_fn=wipe, long_context_gate_fn=gate_fn, **kw)


@pytest.mark.parametrize("report, needle", [
    (long_context_report(drop_256k=0.05), r"niah@262144: accuracy 0.8800 vs base 0.9300 \(drop 0.0500 > 0.0200\)"),
    (long_context_report(drop_64k=0.021), "niah@65536"),
    ({"wave_id": 1, "evaluations": long_context_report()["evaluations"][:1]}, "no evaluation at context length 262144"),
    ({"wave_id": 1, "evaluations": long_context_report()["evaluations"][1:]}, "no evaluation at context length 65536"),
    ({"wave_id": 1, "evaluations": [dict(e, num_samples=10) for e in long_context_report()["evaluations"]]},
     "10 samples < 50"),
    ({"wave_id": 1, "evaluations": []}, "lists no evaluations"),
    (long_context_report(wave_id=2), "is for wave 2"),
])
def test_wave1_long_context_regression_blocks_the_seal_and_wave2(tmp_path: Path, report, needle) -> None:
    orch, state_file = _wave1_ready_for_gate(tmp_path)
    wiped = []
    with pytest.raises(LongContextRegressionError, match=needle):
        _run_wave1(orch, lambda: report, wipe=lambda: wiped.append(1))
    state = OrchestratorState.load(state_file)
    # OPD passed its D_KL, yet nothing is sealed or wiped and the orchestrator stays in Wave 1
    assert state.is_step_done("WAVE_1_WHITE_BOX_OPD") and state.is_step_done("WAVE_1_POST_OPD_REEXPORT")
    for step in ("WAVE_1_LONG_CONTEXT_GATE", "WAVE_1_SEAL_PRE_ATTN", "WAVE_1_WIPE_TMP_SLOTS"):
        assert not state.is_step_done(step), step
    assert state.sealed_pre_attn_sha256 is None and state.current_wave == 1 and wiped == []
    orch.plan.waves["wave_2"] = wave_orchestrator.WaveConfig(wave_id=2, banks=_wave_banks(2))
    with pytest.raises(WaveOrchestratorError, match="SEALED_PRE_ATTN_SHA256 is not set"):
        orch.run_wave_n(2, cpt_train_fn=lambda: None, export_fn=lambda d: None)

    # After a retrain the gate passes and the wave seals (OPD is not run again).
    _run_wave1(orch, lambda: long_context_report(), wipe=lambda: wiped.append(1))
    state = OrchestratorState.load(state_file)
    assert state.is_step_done("WAVE_1_LONG_CONTEXT_GATE") and state.sealed_pre_attn_sha256 == SEAL_DIGEST
    assert state.current_wave == 2 and wiped == [1]
    assert state.wave_metrics["wave_1_long_context"]["per_context_len"]["262144"]["max_accuracy_drop"] == pytest.approx(0.006)


def test_wave1_long_context_gate_is_a_required_executor_and_reads_report_files(tmp_path: Path) -> None:
    orch, state_file = _wave1_ready_for_gate(tmp_path)
    with pytest.raises(MissingExecutorError, match="WAVE_1_LONG_CONTEXT_GATE"):
        _run_wave1(orch, None)
    assert OrchestratorState.load(state_file).completed_steps == ["GATE_STAGE2_VERIFIED"]
    _run_wave1(orch, None, cpt_only=True)  # CPT only: no OPD, no gate, no seal

    # 64000 / 256000-token evaluations count for 64k / 256k; a 256k run alone does not cover 64k.
    report = tmp_path / "lc.json"
    evals = [{"context_len": 64000, "task": "retrieval", "num_samples": 80, "baseline_accuracy": 0.9,
              "candidate_accuracy": 0.89},
             {"context_len": 256000, "task": "retrieval", "num_samples": 80, "baseline_accuracy": 0.8,
              "candidate_accuracy": 0.81}]
    report.write_text(json.dumps({"wave_id": 1, "evaluations": evals}))
    summary = check_long_context_regression_gate(report)
    assert summary["passed"] and set(summary["per_context_len"]) == {"65536", "262144"}
    with pytest.raises(LongContextRegressionError, match="stale"):
        check_long_context_regression_gate(report, min_mtime=report.stat().st_mtime + 3600)
    with pytest.raises(WaveOrchestratorError, match="not found"):
        check_long_context_regression_gate(tmp_path / "missing.json")

    # The gate's limits come from the plan; it cannot be configured below 64k + 256k.
    raw = yaml.safe_load(PLAN_24.read_text(encoding="utf-8"))
    gate = WavePlan.from_dict(raw).long_context_gate
    assert gate.enabled and gate.required_context_lens == [65536, 262144] and gate.max_accuracy_drop == 0.02
    raw["long_context_gate"]["required_context_lens"] = [65536]
    with pytest.raises(WaveOrchestratorError, match="must cover at least 64k"):
        WavePlan.from_dict(raw)

    # Disabled in the plan: sealing proceeds, and the state says the check was skipped.
    off, off_state = _wave1_ready_for_gate(tmp_path / "off", long_context_gate=wave_orchestrator.LongContextGateConfig(
        enabled=False))
    _run_wave1(off, None)
    state = OrchestratorState.load(off_state)
    assert state.sealed_pre_attn_sha256 == SEAL_DIGEST and not state.is_step_done("WAVE_1_LONG_CONTEXT_GATE")
    assert state.wave_metrics["wave_1_long_context"]["passed"] is None


def test_cli_blocks_the_wave1_seal_on_a_missing_stale_or_regressed_long_context_report(tmp_path: Path, capsys) -> None:
    class Regressed(FakeClusterLauncher):
        drop = 0.06

        def launch_phase(self, wave, phase, *, resume=False):
            super().launch_phase(wave, phase, resume=resume)
            report = Path(self.config.wave_export_dir(1)) / "long_context.json"
            if phase == "opd" and type(self).drop is None:
                report.unlink()
            elif phase == "opd":
                report.write_text(json.dumps(long_context_report(drop_256k=type(self).drop)))

    plan_path = _tmp_plan(tmp_path)
    _write_preflight(tmp_path / "pf.json", HOSTS_24)
    state_file = tmp_path / "state.json"
    _gate_passed_state(state_file)
    replay = tmp_path / "workspace" / "prm_opd" / "wave_1_opd_rollouts.jsonl"
    replay.parent.mkdir(parents=True)
    replay.write_text('{"token_ids": [1]}\n')
    FakeClusterLauncher.calls = []
    argv = ["--plan", str(plan_path), "--state-file", str(state_file), "--preflight-report", str(tmp_path / "pf.json"),
            "--wave", "1"]
    factory = lambda cfg, dry: Regressed(cfg, dry_run=dry, echo=lambda _m: None)  # noqa: E731

    assert wave_orchestrator.main(argv, launcher_factory=factory) == 1
    assert "long-context regression gate FAILED" in capsys.readouterr().err
    state = OrchestratorState.load(state_file)
    assert state.is_step_done("WAVE_1_WHITE_BOX_OPD") and not state.is_step_done("WAVE_1_SEAL_PRE_ATTN")
    assert state.current_wave == 1 and "wipe" not in [p for _, p, _ in FakeClusterLauncher.calls]

    report = tmp_path / "workspace" / "prm_waves" / "wave_1_int4_g32" / "long_context.json"
    report.unlink()
    assert wave_orchestrator.main(argv, launcher_factory=factory) == 1
    assert "long-context regression report not found" in capsys.readouterr().err
    report.write_text(json.dumps(long_context_report()))
    old = report.stat().st_mtime - 7200
    os.utime(report, (old, old))
    assert wave_orchestrator.main(argv, launcher_factory=factory) == 1
    assert "is stale" in capsys.readouterr().err

    report.write_text(json.dumps(long_context_report()))
    assert wave_orchestrator.main(argv, launcher_factory=factory) == 0
    state = OrchestratorState.load(state_file)
    assert state.is_step_done("WAVE_1_SEAL_PRE_ATTN") and state.current_wave == 2
    assert [p for _, p, _ in FakeClusterLauncher.calls].count("opd") == 1  # OPD itself ran once


def test_polish_long_sequence_mix_reaches_the_wave1_trainer_only() -> None:
    raw = yaml.safe_load(PLAN_24.read_text(encoding="utf-8"))
    raw["launcher"].update(polish_long_seq_len=32768, polish_long_seq_ratio=0.1)
    plan, cfg = WavePlan.from_dict(raw), PRMLaunchConfig.from_plan(raw)
    launcher = MultiNodeTorchrunLauncher(cfg, dry_run=True, echo=lambda _m: None)
    for phase in ("cpt", "opd"):
        args = launcher.trainer_args(wave_orchestrator.wave_launch_spec(plan, plan.waves["wave_1"], cfg), phase)
        assert (_arg_value(args, "--polish-long-seq-len"), _arg_value(args, "--polish-long-seq-ratio")) == ("32768", "0.1")
    wave2 = launcher.trainer_args(wave_orchestrator.wave_launch_spec(plan, plan.waves["wave_2"], cfg), "cpt")
    assert "--polish-long-seq-len" not in wave2 and "--polish-long-seq-ratio" not in wave2

    # The wave's own values win over the launcher's.
    raw["waves"]["wave_1"].update(polish_long_seq_len=65536, polish_long_seq_ratio=0.05)
    plan = WavePlan.from_dict(raw)
    args = launcher.trainer_args(wave_orchestrator.wave_launch_spec(plan, plan.waves["wave_1"], cfg), "cpt")
    assert (_arg_value(args, "--polish-long-seq-len"), _arg_value(args, "--polish-long-seq-ratio")) == ("65536", "0.05")

    for bad in ({"polish_long_seq_len": 32768}, {"polish_long_seq_ratio": 0.1},
                {"polish_long_seq_len": 4096, "polish_long_seq_ratio": 0.1},
                {"polish_long_seq_len": 32768, "polish_long_seq_ratio": 1.5}):
        with pytest.raises(LaunchConfigError, match="polish_long_seq"):
            MultiNodeTorchrunLauncher(PRMLaunchConfig(hosts=HOSTS_24, **bad))


def test_load_verified_wave_manifest_rejects_wrong_bank_set(tmp_path: Path) -> None:
    write_wave_archive(tmp_path / "w2", 2, _wave_banks(2)[:-1])
    with pytest.raises(Stage5MergeError, match="expected 64 banks"):
        load_verified_wave_manifest(tmp_path / "w2", expected_wave_id=2, expected_banks=_wave_banks(2))


# =================================================================================
# 3. OPD sampler groups over any host list
# =================================================================================


def test_stratifier_cuts_24_hosts_into_12_groups_covering_every_host() -> None:
    groups = build_sampler_groups(HOSTS_24)
    assert len(groups) == 12 and all(len(g) == 2 for g in groups)
    assert sorted(h for g in groups for h in g) == sorted(HOSTS_24)

    stratifier = OPDBankStratifier(min_tokens_per_bank=2_000, hosts=HOSTS_24)
    candidates = [PromptCandidate(prompt_id=f"p{i}", mode=m, token_count=500, primary_bank=i % 64)
                  for i, m in enumerate(["thinking", "non_thinking", "code_math", "agent_tool"] * 40)]
    plan = stratifier.stratify(candidates, wave_id=1, active_banks=list(range(64)), target_total_tokens=200_000)
    assert len(plan.shards) == 12
    covered = [n for s in plan.shards for n in s.node_ids]
    assert sorted(covered) == sorted(HOSTS_24) and len(set(covered)) == 24
    assert "b200-9" in covered and "b200-24" in covered
    assert all(s.total_tokens > 0 for s in plan.shards)
    assert plan.cli_args == ["--enable-return-routed-experts", "--prm-cache-mode", "salt", "--disable-cuda-graph"]
    assert plan.injected_flags["return_prm_routing"] is True  # request-level, not a server flag

    assert len(OPDBankStratifier(hosts=HOSTS_24[:8]).sampler_groups) == 4
    with pytest.raises(ValueError, match="cannot form whole"):
        build_sampler_groups(HOSTS_24[:7])
    with pytest.raises(ValueError, match="contradicts"):
        OPDBankStratifier(hosts=HOSTS_24, num_sampler_groups=4)
    with pytest.raises(ValueError, match="needs the cluster hosts"):
        OPDBankStratifier()


# =================================================================================
# 4. Bootstrap script
# =================================================================================


def _load_bootstrap():
    spec = importlib.util.spec_from_file_location("bootstrap_24node_b200", BOOTSTRAP)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_bootstrap_dry_run_renders_every_step_for_24_hosts(tmp_path: Path, capsys) -> None:
    bootstrap = _load_bootstrap()
    _write_preflight(tmp_path / "pf.json", HOSTS_24)
    calls: List = []
    rc = bootstrap.main(["--dry-run", "--preflight-report", str(tmp_path / "pf.json"), "--miles-ref", "c412589c"],
                        run_fn=lambda *a, **k: calls.append(a))
    assert rc == 0 and calls == []
    out = capsys.readouterr().out
    for step in ("env", "install", "precompile", "weights"):
        assert f"== step {step} on 24 host(s)" in out
    assert out.count("[dry-run] b200-") == 4 * 24
    assert "get_sparse_adamw_lib" in out and "pip install --no-deps" in out and "0001c88f" in out
    assert "--wave 1 --cpt-only" in out and "--preflight-report" in out
    assert "EP=32 EDP=6 DP=24 TP=8 PP=1" in out and "UNRESOLVED" not in out


def test_plan_pins_miles_to_an_immutable_commit(tmp_path: Path, capsys) -> None:
    """bootstrap.miles_ref is a 40-hex commit (a branch can be deleted or moved), and the default
    install step refuses any other checked-out HEAD."""
    ref = yaml.safe_load(PLAN_24.read_text())["bootstrap"]["miles_ref"]
    assert len(ref) == 40 and all(c in "0123456789abcdef" for c in ref), ref
    bootstrap = _load_bootstrap()
    _write_preflight(tmp_path / "pf.json", HOSTS_24)
    assert bootstrap.main(["--dry-run", "--preflight-report", str(tmp_path / "pf.json")],
                          run_fn=lambda *a, **k: pytest.fail("a dry run ran a command")) == 0
    out = capsys.readouterr().out
    assert f"@{ref}" in out and f"fetch --filter=blob:none origin {ref}" in out and f"expected {ref}" in out


def test_bootstrap_stops_at_first_failing_step() -> None:
    bootstrap = _load_bootstrap()

    def run_fn(argv, **_kw):
        rc = 1 if "b200-17" in argv and "nvidia-smi" in argv[-1] else 0
        return subprocess.CompletedProcess(argv, rc, "", "expected 8 B200 GPUs, found 7")

    assert bootstrap.main(["--skip", "weights"], run_fn=run_fn) == 1


def test_bootstrap_script_entrypoint_dry_run() -> None:
    proc = subprocess.run([sys.executable, str(BOOTSTRAP), "--dry-run", "--skip", "install,weights"],
                          capture_output=True, text=True, check=False, cwd=str(REPO_ROOT))
    assert proc.returncode == 0, proc.stderr
    assert "Dry run complete" in proc.stdout


# =================================================================================
# Stage gate: attestations must carry measured-metrics provenance
# =================================================================================


def test_wave1_gate_rejects_attestation_without_metrics_provenance(tmp_path: Path) -> None:
    from yeto.prm_v6 import stage2_k31_calibration
    from yeto.prm_v6.stage1_moe_gate import StageGateError

    cfg = tmp_path / "cal.yaml"
    cfg.write_text("cluster:\n  num_nodes: 24\n  gpus_per_node: 8\n")
    metrics = tmp_path / "stage2_500step.json"
    metrics.write_text(json.dumps({
        "l27_dx_cosine_sim": 0.9994, "router_active_banks": 256, "router_load_max_mean_ratio": 1.75,
        "teacher_pointer_swap_max_delta_logit": 0.0, "sustained_steps": 500, "oom_detected": False,
        "measured_tokens_per_sec": 800000.0, "peak_hbm_gib": 168.5, "peak_cgroup_ram_tib": 2.15,
        "tmp_data_watermark_gib": 1650.0, "w4a8_fwd_active": True, "mxfp8_dx_active": True}))
    signed = tmp_path / "stage2_signed.json"
    assert stage2_k31_calibration.main(["--config", str(cfg), "--metrics-json", str(metrics),
                                        "--output", str(signed)]) == 0

    legacy = tmp_path / "stage2_legacy.json"
    stage2_k31_calibration.Stage2K31CalibrationGate().calibrate_and_attest(
        stage2_k31_calibration.Stage2CalibrationInput(l27_dx_cosine_sim=0.9995), output_path=legacy)

    def gate(att: Path, state_name: str) -> WaveOrchestrator:
        plan = WavePlan(stage1_attestation_path=str(tmp_path / "no_stage1.json"), stage2_attestation_path=str(att),
                        allow_unsigned_attestation_for_test=True)
        return WaveOrchestrator(plan, tmp_path / state_name, tmp_path / "pre_attn.json")

    legacy_orch = gate(legacy, "legacy_state.json")
    with pytest.raises(StageGateError, match="provenance"):
        legacy_orch.check_stage2_gate()
    assert not (tmp_path / "legacy_state.json").exists()

    signed_orch = gate(signed, "signed_state.json")
    signed_orch.check_stage2_gate()
    assert OrchestratorState.load(tmp_path / "signed_state.json").is_step_done("GATE_STAGE2_VERIFIED")


# =================================================================================
# Trainer switches, checkpoint interval and SSH port resolution
# =================================================================================


def _spec() -> WaveLaunchSpec:
    return WaveLaunchSpec(wave_id=1, jsonl_data_path="/d/*.jsonl", fill_steps=1, polish_steps=1,
                          opd_steps=1, opd_replay_path="/r.jsonl")


def test_sequence_parallel_block_fp8_and_sparse_grad_follow_the_plan() -> None:
    raw = yaml.safe_load(PLAN_24.read_text(encoding="utf-8"))
    args = MultiNodeTorchrunLauncher(PRMLaunchConfig.from_plan(raw)).trainer_args(_spec(), "opd")
    assert {"--sequence-parallel", "--block-fp8-backbone", "--sparse-grad"} <= set(args)

    raw["parallelism"]["sequence_parallel"] = False
    raw["launcher"].update(block_fp8_backbone=False, sparse_grad=False)
    args = MultiNodeTorchrunLauncher(PRMLaunchConfig.from_plan(raw)).trainer_args(_spec(), "cpt")
    assert not {"--sequence-parallel", "--block-fp8-backbone", "--sparse-grad"} & set(args)
    # TP=1 (single node) never asks for sequence parallel.
    single = PRMLaunchConfig(hosts=["b200-1"], sequence_parallel=True)
    assert "--sequence-parallel" not in MultiNodeTorchrunLauncher(single).trainer_args(_spec(), "cpt")


def test_checkpoint_interval_is_always_explicit() -> None:
    raw = yaml.safe_load(PLAN_24.read_text(encoding="utf-8"))
    assert raw["launcher"]["checkpoint_interval"] == 250
    raw["launcher"]["checkpoint_interval"] = 400
    args = MultiNodeTorchrunLauncher(PRMLaunchConfig.from_plan(raw)).trainer_args(_spec(), "cpt")
    assert _arg_value(args, "--checkpoint-interval") == "400"
    default_args = MultiNodeTorchrunLauncher(PRMLaunchConfig(hosts=HOSTS_24)).trainer_args(_spec(), "opd")
    assert _arg_value(default_args, "--checkpoint-interval") == "250"
    with pytest.raises(LaunchConfigError, match="checkpoint_interval"):
        MultiNodeTorchrunLauncher(PRMLaunchConfig(hosts=HOSTS_24, checkpoint_interval=0))


def test_ssh_port_only_when_explicit(capsys) -> None:
    default = MultiNodeTorchrunLauncher(PRMLaunchConfig(hosts=HOSTS_24))
    argv = default.ssh_argv("b200-7", "true")
    assert "-p" not in argv and argv[-2] == "b200-7"
    pinned = MultiNodeTorchrunLauncher(PRMLaunchConfig(hosts=HOSTS_24, ssh_port=2222, ssh_user="ops"))
    argv = pinned.ssh_argv("b200-7", "true")
    assert argv[argv.index("-p") + 1] == "2222" and argv[-2] == "ops@b200-7"

    bootstrap = _load_bootstrap()
    assert bootstrap.main(["--dry-run", "--skip", "install,weights"]) == 0
    out = capsys.readouterr().out
    assert " -p " not in out
    assert bootstrap.main(["--dry-run", "--skip", "install,weights", "--ssh-port", "2222"]) == 0
    assert capsys.readouterr().out.count(" -p 2222 ") == 2 * 24
