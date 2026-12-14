"""24-node PRM-V6 orchestration: launcher rendering, CLI state machine, Stage 5 merge, sampler groups."""

from __future__ import annotations

import hashlib
import importlib.util
import json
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
    MissingExecutorError,
    OrchestratorState,
    Stage5MergeError,
    WaveOrchestrator,
    WaveOrchestratorError,
    WavePlan,
    compute_file_sha256,
    cpt_awaiting_opd_step,
    load_verified_wave_manifest,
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


def write_wave_archive(export_dir: Path, wave_id: int, banks: List[int], salt: str = "",
                       phase: Optional[str] = None, opd_steps: Optional[int] = None) -> Dict:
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
    (export_dir / "prm_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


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
    plan["stage5"]["merge_target_dir"] = str(ws / "prm_final" / "merged")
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
                sealed.write_text(json.dumps({"wave_id": 1, "sha256": {"pre_attn.L27": "ab" * 32}}))
        return None

    def wipe_wave_checkpoints(self, wave_id):
        FakeClusterLauncher.calls.append((wave_id, "wipe", []))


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
    assert state.sealed_pre_attn_sha256 == compute_file_sha256(tmp_path / "workspace" / "prm_waves" / "sealed_pre_attn_sha256.json")
    assert [(w, p) for w, p, _ in FakeClusterLauncher.calls] == [(1, "cpt"), (1, "opd"), (1, "wipe")]


def test_cli_wave_all_merges_real_binary_shards_without_attribute_error(tmp_path: Path) -> None:
    plan_path = _tmp_plan(tmp_path)
    _write_preflight(tmp_path / "pf.json", HOSTS_24)
    state_file = tmp_path / "state.json"
    _gate_passed_state(state_file)
    for w in range(1, 5):
        replay = tmp_path / "workspace" / "prm_opd" / f"wave_{w}_opd_rollouts.jsonl"
        replay.parent.mkdir(parents=True, exist_ok=True)
        replay.write_text('{"token_ids": [1]}\n')
    kl_report = tmp_path / "kl.json"
    kl_report.write_text(json.dumps({"per_bank_p95_kl": {str(b): 0.02 for b in range(256)}}))
    FakeClusterLauncher.calls = []
    base = ["--plan", str(plan_path), "--state-file", str(state_file), "--preflight-report", str(tmp_path / "pf.json")]

    # Without --per-bank-kl-report Stage 5 merges the four waves' own 64-bank OPD reports.
    assert wave_orchestrator.main(base + ["--wave", "all"], launcher_factory=_fake_factory) == 0
    state = OrchestratorState.load(state_file)
    assert state.is_completed and state.is_step_done("STAGE_5_MERGE_AUDIT_TEMPER_DONE")
    merged_manifest = json.loads((tmp_path / "workspace" / "prm_final" / "merged" / "prm_manifest.json").read_text())
    assert {b["p95_kl"] for b in merged_manifest["banks"].values()} == {0.021}
    # An explicit 256-bank report still wins.
    rc = wave_orchestrator.main(base + ["--wave", "all", "--per-bank-kl-report", str(kl_report)],
                                launcher_factory=_fake_factory)
    assert rc == 0
    state = OrchestratorState.load(state_file)
    assert state.is_completed and state.is_step_done("STAGE_5_MERGE_AUDIT_TEMPER_DONE")
    # Each wave trained exactly once despite the rerun.
    assert sorted((w, p) for w, p, _ in FakeClusterLauncher.calls if p != "wipe") == sorted(
        (w, p) for w in range(1, 5) for p in ("cpt", "opd"))

    merged = tmp_path / "workspace" / "prm_final" / "merged"
    manifest = json.loads((merged / "prm_manifest.json").read_text())
    assert manifest["total_banks"] == 256 and manifest["active_bank_ids"] == list(range(256))
    assert len(manifest["shards"]) == 256 * len(MOUNT_LAYERS)
    for shard in manifest["shards"]:
        data = (merged / shard["file"]).read_bytes()
        assert len(data) == shard["byte_size"] and hashlib.sha256(data).hexdigest() == shard["sha256"]
        assert b"PRM_V6_BANK" not in data
    assert manifest["pre_attn_sha256"] == state.sealed_pre_attn_sha256


# =================================================================================
# Stage 5 directly: missing / corrupt archives, KL report, tempering
# =================================================================================


def _stage5_setup(tmp_path: Path):
    plan = WavePlan(workspace_dir=str(tmp_path / "ws"), stage5_merge_dir=str(tmp_path / "merged"))
    orch = WaveOrchestrator(plan, tmp_path / "state.json", tmp_path / "pre_attn.json")
    orch.state.sealed_pre_attn_sha256 = "cd" * 32
    dirs = {w: tmp_path / "ws" / "prm_waves" / f"wave_{w}_int4_g32" for w in range(1, 5)}
    for w, d in dirs.items():
        write_wave_archive(d, w, _wave_banks(w))
    return orch, dirs


def test_stage5_blocks_on_missing_or_corrupt_wave_archive(tmp_path: Path) -> None:
    orch, dirs = _stage5_setup(tmp_path)
    kl = {b: 0.02 for b in range(256)}
    victim = dirs[3] / "prm_wave3_layer30_bank150.bin"
    victim.unlink()
    with pytest.raises(Stage5MergeError, match="Shard file missing"):
        orch.run_stage_5(kl)
    assert not (tmp_path / "merged" / "prm_manifest.json").exists()

    write_wave_archive(dirs[3], 3, _wave_banks(3))
    victim.write_bytes(b"\x00" * (SLOTS * STRIDE))  # same size, different bytes
    with pytest.raises(Stage5MergeError, match="SHA-256 mismatch"):
        orch.run_stage_5(kl)

    (dirs[4] / "prm_manifest.json").unlink()
    write_wave_archive(dirs[3], 3, _wave_banks(3))
    with pytest.raises(Stage5MergeError, match="manifest not found"):
        orch.run_stage_5(kl)
    assert not orch.state.is_completed


def test_stage5_requires_real_kl_report_covering_every_bank(tmp_path: Path) -> None:
    orch, _ = _stage5_setup(tmp_path)
    with pytest.raises(WaveOrchestratorError, match="per-bank p95 D_KL report"):
        orch.run_stage_5({})
    with pytest.raises(WaveOrchestratorError, match="misses 1 of 256"):
        orch.run_stage_5({b: 0.02 for b in range(255)})


def test_stage5_tempers_only_exceeding_banks_from_real_archive(tmp_path: Path) -> None:
    orch, _ = _stage5_setup(tmp_path)
    kl = {b: 0.021 for b in range(256)}
    exceeding = [12, 85, 201]
    for b in exceeding:
        kl[b] = 0.038
    with pytest.raises(WaveOrchestratorError, match="no tempering executor"):
        orch.run_stage_5(kl)

    first = orch.run_stage_5({b: 0.02 for b in range(256)})
    before = {s["file"]: s["sha256"] for s in first["shards"]}

    def temper(banks: List[int]) -> Path:
        out = tmp_path / "tempered"
        write_wave_archive(out, 9, banks, salt="tempered")
        return out

    manifest = orch.run_stage_5(kl, tempering_fn=temper)
    assert manifest["tempered_subset"] == exceeding
    merged = tmp_path / "merged"
    for shard in manifest["shards"]:
        if shard["bank_id"] in exceeding:
            assert shard["file"].startswith("tempered_") and shard["sha256"] not in before.values()
        else:
            assert before[shard["file"]] == shard["sha256"] == compute_file_sha256(merged / shard["file"])
    assert not any((merged / f"prm_wave{(b // 64) + 1}_layer27_bank{b:03d}.bin").exists() for b in exceeding)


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
        plan = WavePlan(stage1_attestation_path=str(tmp_path / "no_stage1.json"), stage2_attestation_path=str(att))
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
