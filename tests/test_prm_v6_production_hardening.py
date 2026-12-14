"""PRM-V6 24-node production hardening: wipe guard, resume, MASTER_ADDR, preflight verdict,
OPD KL report strictness, Stage 1/2 attestation re-verification, Stage 5 KL merge, OPD
stratifier -> rollout runner hand-off.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

import pytest
import yaml

from tests.test_prm_v6_orchestrator_24node import (
    HOSTS_24,
    PLAN_24,
    FakeClusterLauncher,
    _gate_passed_state,
    _tmp_plan,
    _wave_banks,
    _write_preflight,
    opd_kl_report,
    write_wave_archive,
)
from tests.test_prm_v6_preflight_24node import stage1_doc, stage2_doc
from yeto.prm_v6 import cluster_preflight as cp
from yeto.prm_v6 import launcher as launcher_mod
from yeto.prm_v6 import stage1_moe_gate, stage2_k31_calibration, wave_orchestrator
from yeto.prm_v6.launcher import (
    LaunchConfigError,
    LaunchError,
    MultiNodeTorchrunLauncher,
    PRMLaunchConfig,
    WaveLaunchSpec,
    load_preflight_report,
)
from yeto.prm_v6.opd_bank_stratifier import OPDBankStratifier, PromptCandidate
from yeto.prm_v6.stage1_moe_gate import StageGateError
from yeto.prm_v6.wave_orchestrator import (
    LauncherWaveExecutor,
    OrchestratorState,
    WaveOrchestrator,
    WaveOrchestratorError,
    WavePlan,
    merge_wave_kl_reports,
    read_opd_kl,
)
from yeto.sglang_prm_v6 import opd_rollout_runner as runner_mod


@pytest.fixture(autouse=True)
def _no_hmac_env(monkeypatch):
    monkeypatch.delenv(stage1_moe_gate.ATTESTATION_HMAC_KEY_ENV, raising=False)


def _spec(**kw) -> WaveLaunchSpec:
    base = dict(wave_id=1, jsonl_data_path="/d/*.jsonl", fill_steps=4, polish_steps=4, opd_steps=2,
                opd_replay_path="/r.jsonl", active_banks=list(range(64)))
    base.update(kw)
    return WaveLaunchSpec(**base)


# =================================================================================
# The post-OPD re-export gate stands between OPD and the NVMe wipe
# =================================================================================


def _executor(tmp_path: Path) -> tuple[WavePlan, LauncherWaveExecutor]:
    plan = WavePlan(workspace_dir=str(tmp_path / "ws"))
    return plan, LauncherWaveExecutor(plan, launcher=None)  # verify_export only reads the plan


@pytest.mark.parametrize("phase, opd_steps, ok", [
    (None, None, False), ("cpt_done", None, False), ("export_done", 3, False),
    ("opd_done", 0, False), ("opd_done", None, False), ("opd_done", "x", False), ("opd_done", 255, True),
])
def test_post_opd_reexport_requires_opd_done_and_opd_steps(tmp_path, phase, opd_steps, ok):
    plan, ex = _executor(tmp_path)
    d = plan.wave_export_dir(1)
    write_wave_archive(d, 1, _wave_banks(1), phase=phase, opd_steps=opd_steps)
    check = ex.verify_export(1, expected_phase="opd_done")
    if ok:
        check(d)
    else:
        with pytest.raises(WaveOrchestratorError, match="not the post-OPD re-export"):
            check(d)


@pytest.mark.parametrize("phase, ok", [(None, True), ("cpt_done", True), ("export_done", True), ("opd_done", False)])
def test_cpt_export_accepts_cpt_phases_or_none(tmp_path, phase, ok):
    plan, ex = _executor(tmp_path)
    d = plan.wave_export_dir(2)
    write_wave_archive(d, 2, _wave_banks(2), phase=phase)
    if ok:
        ex.verify_export(2)(d)
    else:
        with pytest.raises(WaveOrchestratorError, match="CPT export"):
            ex.verify_export(2)(d)


def test_wave1_never_wipes_when_the_reexport_is_still_the_cpt_archive(tmp_path):
    plan, ex = _executor(tmp_path)
    plan.waves["wave_1"] = wave_orchestrator.WaveConfig(wave_id=1, banks=_wave_banks(1))
    state_file = tmp_path / "state.json"
    _gate_passed_state(state_file)
    pre_attn = tmp_path / "pre_attn.json"
    pre_attn.write_text("{}")
    orch = WaveOrchestrator(plan, state_file, pre_attn)
    wipe = MagicMock()

    def cpt():
        write_wave_archive(plan.wave_export_dir(1), 1, _wave_banks(1), phase="cpt_done")

    with pytest.raises(WaveOrchestratorError, match="not the post-OPD re-export"):
        orch.run_wave_1(cpt_fn=cpt, export_fn=ex.verify_export(1), opd_rollout_fn=lambda: None,
                        opd_train_fn=lambda: 0.02, wipe_fn=wipe,
                        reexport_fn=ex.verify_export(1, expected_phase="opd_done"))
    wipe.assert_not_called()
    state = OrchestratorState.load(state_file)
    assert state.is_step_done("WAVE_1_WHITE_BOX_OPD")
    for step in ("WAVE_1_POST_OPD_REEXPORT", "WAVE_1_SEAL_PRE_ATTN", "WAVE_1_WIPE_TMP_SLOTS"):
        assert not state.is_step_done(step), step


class NoReexportLauncher(FakeClusterLauncher):
    """OPD writes a valid KL report but never re-exports (the archive stays the CPT one)."""

    def launch_phase(self, wave, phase, *, resume=True):
        FakeClusterLauncher.calls.append((wave.wave_id, phase, self.render_all(wave, phase)))
        export_dir = Path(self.config.wave_export_dir(wave.wave_id))
        if phase == "cpt":
            write_wave_archive(export_dir, wave.wave_id, _wave_banks(wave.wave_id))
        else:
            (export_dir / self.config.opd_kl_report_name).write_text(
                json.dumps(opd_kl_report(wave.wave_id, _wave_banks(wave.wave_id))))


def test_cli_stops_before_wipe_without_a_post_opd_archive(tmp_path, capsys):
    plan_path = _tmp_plan(tmp_path)
    _write_preflight(tmp_path / "pf.json", HOSTS_24)
    state_file = tmp_path / "state.json"
    _gate_passed_state(state_file)
    replay = tmp_path / "workspace" / "prm_opd" / "wave_1_opd_rollouts.jsonl"
    replay.parent.mkdir(parents=True)
    replay.write_text('{"token_ids": [1]}\n')
    FakeClusterLauncher.calls = []
    rc = wave_orchestrator.main(
        ["--plan", str(plan_path), "--state-file", str(state_file), "--preflight-report", str(tmp_path / "pf.json"),
         "--wave", "1"],
        launcher_factory=lambda cfg, dry: NoReexportLauncher(cfg, dry_run=dry, echo=lambda _m: None))
    assert rc == 1 and "not the post-OPD re-export" in capsys.readouterr().err
    assert [p for _, p, _ in FakeClusterLauncher.calls] == ["cpt", "opd"]  # no "wipe"
    assert not OrchestratorState.load(state_file).is_step_done("WAVE_1_WIPE_TMP_SLOTS")


# =================================================================================
# Trainer argv, config-derived env, process-group teardown
# =================================================================================


def test_both_phases_always_resume_and_pass_banks_report_and_metrics():
    launcher = MultiNodeTorchrunLauncher(PRMLaunchConfig(hosts=HOSTS_24))
    banks = list(range(128, 192))
    for phase in ("cpt", "opd"):
        args = launcher.trainer_args(_spec(wave_id=3, active_banks=list(reversed(banks))), phase, resume=False)
        assert args.count("--resume") == 1, phase
        assert args[args.index("--prm-active-banks") + 1] == ",".join(map(str, banks))
        assert args[args.index("--opd-kl-report-path") + 1] == "/workspace/prm_waves/wave_3_int4_g32/opd_kl_report.json"
        assert args[args.index("--metrics-jsonl") + 1] == f"/tmp/data/yeto_prm_logs/wave3_{phase}_metrics.jsonl"
    with pytest.raises(LaunchConfigError, match="lists 63 active banks"):
        launcher.trainer_args(_spec(active_banks=list(range(63))), "cpt")


def test_accel_env_follows_the_config_booleans():
    on = MultiNodeTorchrunLauncher(PRMLaunchConfig(hosts=HOSTS_24[:1])).node_env("b200-1", 0)
    assert on["MILES_REQUIRE_NATIVE_BLACKWELL_ACCEL"] == "1" and on["MILES_PRM_BLOCK_FP8_BACKBONE"] == "1"
    off_cfg = PRMLaunchConfig(hosts=HOSTS_24[:1], require_native_blackwell_accel=False, block_fp8_backbone=False)
    launcher = MultiNodeTorchrunLauncher(off_cfg)
    off = launcher.node_env("b200-1", 0)
    assert off["MILES_REQUIRE_NATIVE_BLACKWELL_ACCEL"] == "0" and off["MILES_PRM_BLOCK_FP8_BACKBONE"] == "0"
    args = launcher.trainer_args(_spec(), "cpt")
    assert "--require-native-blackwell-accel" not in args and "--block-fp8-backbone" not in args
    assert any("MILES_PRM_BLOCK_FP8_BACKBONE" in r and "= 0 (from launcher.block_fp8_backbone)" in r
               for r in launcher.accel_selfcheck_table())
    with pytest.raises(LaunchConfigError, match="contradicts the launcher switches"):
        MultiNodeTorchrunLauncher(PRMLaunchConfig(hosts=HOSTS_24[:1], block_fp8_backbone=False,
                                                  extra_env={"MILES_PRM_BLOCK_FP8_BACKBONE": "1"}))


def test_remote_script_leads_a_process_group_and_teardown_escalates():
    cfg = PRMLaunchConfig(hosts=HOSTS_24[:2], teardown_grace_s=7)
    launcher = MultiNodeTorchrunLauncher(cfg, dry_run=True, echo=lambda _m: None)
    node = launcher.render_node(1, _spec(), "cpt")
    assert "exec setsid -w bash -c" in node.remote_script
    assert subprocess.run(["bash", "-n", "-c", node.remote_script], check=False).returncode == 0
    inner = shlex.split(node.remote_script.split("exec setsid -w bash -c ", 1)[1])[0]
    assert inner.startswith(f"echo $$ > {node.remote_pidfile}; exec torchrun ")

    term = launcher.render_remote_terminate("b200-2", node.remote_pidfile)[-1]
    script = shlex.split(term)[-1]
    assert subprocess.run(["bash", "-n", "-c", script], check=False).returncode == 0
    assert 'kill -TERM -- "-$pid"' in script and 'kill -KILL -- "-$pid"' in script
    assert "while [ $i -lt 7 ]" in script and "grep -q torchrun" in script
    assert script.index("kill -TERM") < script.index("kill -KILL")
    for word in ("pk" + "ill", "pg" + "rep", "kill" + "all"):
        assert word not in script


# =================================================================================
# MASTER_ADDR resolution, SSH alias refusal, preflight cluster verdict
# =================================================================================


def test_master_addr_priority_explicit_then_preflight_node_ip_then_host(tmp_path):
    hosts = HOSTS_24[:4]
    _write_preflight(tmp_path / "pf.json", hosts, node_ips={"b200-1": "10.8.0.11"})
    from_pf = PRMLaunchConfig(hosts=hosts, preflight_report_path=str(tmp_path / "pf.json"))
    assert (from_pf.master_addr, from_pf.master_addr_source) == ("10.8.0.11", "preflight_node_ip")
    explicit = PRMLaunchConfig(hosts=hosts, master_addr="192.168.7.1", preflight_report_path=str(tmp_path / "pf.json"))
    assert (explicit.master_addr, explicit.master_addr_source) == ("192.168.7.1", "explicit")
    bare = PRMLaunchConfig(hosts=hosts)
    assert (bare.master_addr, bare.master_addr_source) == ("b200-1", "hosts[0]")
    node = MultiNodeTorchrunLauncher(from_pf, dry_run=True).render_node(2, _spec(), "cpt")
    assert "--master_addr=10.8.0.11" in node.torchrun_argv and node.env["MASTER_ADDR"] == "10.8.0.11"
    with pytest.raises(LaunchConfigError, match="Unknown launcher keys"):
        PRMLaunchConfig.from_plan({"cluster": {"hosts": hosts}, "launcher": {"bogus": 1}})


def _ssh_g(hostname: Optional[str], rc: int = 0, calls: Optional[List] = None):
    def run(argv, **_kw):
        if calls is not None:
            calls.append(argv)
        out = f"user ops\nhostname {hostname}\nport 22\n" if hostname else ""
        return subprocess.CompletedProcess(argv, rc, out, "")
    return run


def test_ssh_alias_master_addr_fails_closed(monkeypatch, tmp_path):
    monkeypatch.setattr(launcher_mod.shutil, "which", lambda _name: "/usr/bin/ssh")
    hosts = HOSTS_24[:2]
    cfg = PRMLaunchConfig(hosts=hosts)
    with pytest.raises(LaunchError, match="SSHPiper"):
        MultiNodeTorchrunLauncher(cfg, run_fn=_ssh_g("gw.sshpiper.example")).check_master_addr()
    calls: List = []
    MultiNodeTorchrunLauncher(cfg, run_fn=_ssh_g("B200-1", calls=calls)).check_master_addr()  # same host
    assert calls == [["ssh", "-G", "b200-1"]]
    MultiNodeTorchrunLauncher(cfg, run_fn=_ssh_g(None, rc=255)).check_master_addr()  # unknown: non-fatal
    # A preflight node_ip or an explicit address never asks ssh.
    _write_preflight(tmp_path / "pf.json", hosts, node_ips={"b200-1": "10.8.0.11"})
    calls.clear()
    pf = PRMLaunchConfig(hosts=hosts, preflight_report_path=str(tmp_path / "pf.json"))
    MultiNodeTorchrunLauncher(pf, run_fn=_ssh_g("gw", calls=calls)).check_master_addr()
    MultiNodeTorchrunLauncher(PRMLaunchConfig(hosts=hosts, master_addr="10.0.0.1"),
                              run_fn=_ssh_g("gw", calls=calls)).check_master_addr()
    assert calls == []
    monkeypatch.setattr(launcher_mod.shutil, "which", lambda _name: None)  # no local ssh: skipped
    MultiNodeTorchrunLauncher(cfg, run_fn=_ssh_g("gw")).check_master_addr()


def test_real_launch_refuses_alias_master_before_any_process(monkeypatch, tmp_path):
    monkeypatch.setattr(launcher_mod.shutil, "which", lambda _name: "/usr/bin/ssh")
    hosts = HOSTS_24[:2]
    _write_preflight(tmp_path / "pf.json", hosts)
    popened: List = []
    cfg = PRMLaunchConfig(hosts=hosts, preflight_report_path=str(tmp_path / "pf.json"), hf_checkpoint="/w",
                          pid_state_dir=str(tmp_path / "pids"))
    launcher = MultiNodeTorchrunLauncher(cfg, run_fn=_ssh_g("gateway"), popen_fn=lambda *a, **k: popened.append(a),
                                         echo=lambda _m: None)
    with pytest.raises(LaunchError, match="launcher.master_addr"):
        launcher.launch_phase(_spec(), "cpt")
    assert popened == []


@pytest.mark.parametrize("doc, needle", [
    ({"passed": False, "cluster_failures": ["Cluster has 23 nodes"], "nodes": {}}, "1 cluster failure"),
    ({"passed": False, "cluster_failures": [], "nodes": {}}, "did not pass"),
    ({"passed": True, "nodes": {}}, "no cluster_failures list"),
    ({"passed": True, "cluster_failures": [], "nodes": {"b200-1": {"passed": False}}}, "node b200-1 did not pass"),
])
def test_launcher_refuses_failed_cluster_preflight(tmp_path, doc, needle):
    path = tmp_path / "pf.json"
    path.write_text(json.dumps(doc))
    with pytest.raises(LaunchConfigError, match=needle):
        load_preflight_report(path)


def test_preflight_report_document_and_node_ip_parsing():
    assert cp.parse_node_ip("127.0.0.1 169.254.3.3 10.1.2.3 172.17.0.1 fd00::1") == "10.1.2.3"
    assert cp.parse_node_ip("2: ib0    inet 192.168.10.7/24 brd 192.168.10.255 scope global ib0") == "192.168.10.7"
    assert cp.parse_node_ip("::1 fe80::2") == ""
    node = {"name": "n1", "node_ip": "10.1.2.3", "hcas": [], "topo_affinity": []}
    reports, failures = cp.evaluate_cluster([node], expected_nodes=2)
    doc = cp.build_report_document(reports, failures)
    assert doc["passed"] is False and any("PRM-V6 requires exactly 2 nodes" in f for f in doc["cluster_failures"])
    assert doc["nodes"]["n1"]["node_ip"] == "10.1.2.3"
    assert cp.build_report_document({}, [])["passed"] is False  # an empty cluster never passes


# =================================================================================
# OPD KL report strictness; Stage 5 merges the four wave reports
# =================================================================================


def _write_report(path: Path, report: Dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report))
    return path


@pytest.mark.parametrize("overrides, needle", [
    ({"global": {"all_tokens": 0}}, "counts 0 distilled tokens"),
    ({"global": {}}, "counts None distilled tokens"),
    ({"banks_without_tokens": [3]}, "banks_without_tokens"),
    ({"failing_banks": [5, 9]}, "failing_banks"),
    ({"wave_id": 2}, "is for wave 2"),
    ({"per_bank_p95_kl": {"0": 0.01}}, "no per-bank p95 for 63"),
])
def test_read_opd_kl_rejects_empty_or_incomplete_reports(tmp_path, overrides, needle):
    report = opd_kl_report(1, _wave_banks(1))
    report.update(overrides)
    path = _write_report(tmp_path / "opd_kl_report.json", report)
    with pytest.raises(WaveOrchestratorError, match=needle):
        read_opd_kl(path, expected_wave_id=1, expected_banks=_wave_banks(1))


def test_read_opd_kl_accepts_a_complete_report_and_refuses_a_stale_one(tmp_path):
    path = _write_report(tmp_path / "opd_kl_report.json", opd_kl_report(1, _wave_banks(1), kl=0.024))
    assert read_opd_kl(path, expected_wave_id=1, expected_banks=_wave_banks(1), min_mtime=path.stat().st_mtime) == 0.024
    legacy = {k: v for k, v in opd_kl_report(1, _wave_banks(1)).items() if k != "global"}
    legacy["total_tokens"] = 10  # flat total_tokens is accepted too
    assert read_opd_kl(_write_report(tmp_path / "legacy.json", legacy)) == pytest.approx(0.021)
    old = path.stat().st_mtime - 3600
    os.utime(path, (old, old))
    with pytest.raises(WaveOrchestratorError, match="stale"):
        read_opd_kl(path, min_mtime=old + 3600)
    with pytest.raises(WaveOrchestratorError, match="lacks 'failing_banks'"):
        read_opd_kl(_write_report(tmp_path / "bare.json", {"p95_kl": 0.01, "total_tokens": 5,
                                                         "banks_without_tokens": []}))


def test_stage5_merges_the_four_64_bank_wave_reports(tmp_path):
    plan = WavePlan(workspace_dir=str(tmp_path / "ws"))
    for w in range(1, 5):
        _write_report(plan.wave_export_dir(w) / "opd_kl_report.json", opd_kl_report(w, _wave_banks(w), kl=0.01 * w))
    table = merge_wave_kl_reports(plan)
    assert sorted(table) == list(range(256)) and table[0] == 0.01 and table[255] == pytest.approx(0.04)
    _write_report(plan.wave_export_dir(3) / "opd_kl_report.json", opd_kl_report(3, _wave_banks(3), failing_banks=[130]))
    with pytest.raises(WaveOrchestratorError, match="failing_banks"):
        merge_wave_kl_reports(plan)
    (plan.wave_export_dir(3) / "opd_kl_report.json").unlink()
    with pytest.raises(WaveOrchestratorError, match="wave 3 OPD D_KL report not found"):
        merge_wave_kl_reports(plan)


def test_unreachable_shared_dir_gives_an_actionable_error(tmp_path):
    blocker = tmp_path / "workspace"
    blocker.write_text("not a directory")
    with pytest.raises(WaveOrchestratorError, match="mounts the plan's cluster.storage.workspace_shared_dir"):
        wave_orchestrator.ensure_shared_dir(blocker / "prm_waves" / "wave_1_int4_g32", "the Wave 1 export directory")


# =================================================================================
# Attestation re-verification, partition vs plan, GPU type
# =================================================================================


def _signed_stage2(tmp_path: Path, **over) -> tuple[Path, Path]:
    metrics = tmp_path / "stage2_500step.json"
    metrics.write_text(json.dumps(stage2_doc(**over)))
    plan = tmp_path / "cal_plan.yaml"
    plan.write_text(yaml.safe_dump({"cluster": {"num_nodes": 24, "gpus_per_node": 8, "gpu_type": "B200"}}))
    att = tmp_path / "stage2.json"
    assert stage2_k31_calibration.main(["--config", str(plan), "--metrics-json", str(metrics),
                                        "--output", str(att)]) == 0
    return att, metrics


def _resign(path: Path, mutate) -> None:
    data = json.loads(path.read_text())
    mutate(data)
    payload = {k: v for k, v in data.items() if k != "attestation_sha256"}
    data["attestation_sha256"] = stage1_moe_gate.compute_attestation_signature(payload)
    path.write_text(json.dumps(data))


@pytest.mark.parametrize("section, key, value, needle", [
    ("invariant_4_sustained_benchmark", "peak_hbm_gib", 180.0, "peak HBM"),
    ("invariant_4_sustained_benchmark", "oom_detected", True, "oom_detected"),
    ("invariant_4_sustained_benchmark", "sustained_steps", 100, "sustained steps"),
    ("invariant_0_hardware_accel", "w4a8_fwd_active", False, "w4a8_fwd_active"),
    ("invariant_0_hardware_accel", "mxfp8_dx_active", False, "mxfp8_dx_active=False"),
    ("invariant_1_l27_dx", "measured_cosine_sim", 0.95, "L27 dX cosine"),
    ("invariant_2_router_fit", "router_load_max_mean_ratio", 3.1, "router load"),
    ("invariant_3_teacher_pointer_swap", "max_delta_logit", 1e-3, "pointer-swap"),
])
def test_stage2_resigned_failing_numbers_are_rejected(tmp_path, section, key, value, needle):
    att, _ = _signed_stage2(tmp_path)
    stage2_k31_calibration.verify_stage2_attestation(att, require_metrics_provenance=True)
    _resign(att, lambda d: d["invariants"][section].__setitem__(key, value))
    with pytest.raises(StageGateError, match=needle):
        stage2_k31_calibration.verify_stage2_attestation(att, require_metrics_provenance=True)


def test_stage2_metrics_file_changed_after_signing_is_rejected(tmp_path):
    att, metrics = _signed_stage2(tmp_path)
    metrics.write_text(json.dumps(stage2_doc(peak_hbm_gib=174.0)))
    with pytest.raises(StageGateError, match="changed after signing"):
        stage2_k31_calibration.verify_stage2_attestation(att, require_metrics_provenance=True)
    metrics.unlink()  # not on this host: only the signed digest is checked
    assert stage2_k31_calibration.verify_stage2_attestation(att, require_metrics_provenance=True)


def test_hmac_key_from_environment_signs_and_verifies(tmp_path, monkeypatch):
    monkeypatch.setenv(stage1_moe_gate.ATTESTATION_HMAC_KEY_ENV, "ops-secret")
    att, _ = _signed_stage2(tmp_path)
    assert stage2_k31_calibration.verify_stage2_attestation(att, require_metrics_provenance=True)
    data = json.loads(att.read_text())
    payload = {k: v for k, v in data.items() if k != "attestation_sha256"}
    assert data["attestation_sha256"] != hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    # A forger without the key re-signs with plain SHA-256: refused.
    monkeypatch.delenv(stage1_moe_gate.ATTESTATION_HMAC_KEY_ENV)
    _resign(att, lambda d: d.__setitem__("cluster", "24x8_B200_192GPU"))
    monkeypatch.setenv(stage1_moe_gate.ATTESTATION_HMAC_KEY_ENV, "ops-secret")
    with pytest.raises(StageGateError, match="signature mismatch"):
        stage2_k31_calibration.verify_stage2_attestation(att)
    assert stage1_moe_gate.resolve_attestation_secret("explicit") == "explicit"


def test_stage1_resigned_numbers_and_changed_metrics_are_rejected(tmp_path):
    metrics = tmp_path / "stage1_eval.json"
    metrics.write_text(json.dumps(stage1_doc()))
    att = tmp_path / "stage1.json"
    assert stage1_moe_gate.main(["--metrics-json", str(metrics), "--output", str(att)]) == 0
    stage1_moe_gate.verify_stage1_attestation(att, require_metrics_provenance=True)
    original = att.read_text()

    _resign(att, lambda d: d["selected_candidate"].__setitem__("student_think_len", 1200.0))
    with pytest.raises(StageGateError, match="disagrees with the recorded lengths"):
        stage1_moe_gate.verify_stage1_attestation(att)
    _resign(att, lambda d: d["selected_candidate"].update(student_think_len=1200.0, think_length_drift=0.2))
    with pytest.raises(StageGateError, match="think drift"):
        stage1_moe_gate.verify_stage1_attestation(att)
    att.write_text(original)
    _resign(att, lambda d: d["gate_thresholds"].__setitem__("min_target_uplift", -1.0)
            or d["selected_candidate"].__setitem__("target_domain_score", 0.5))
    with pytest.raises(StageGateError, match="lacks the 0.001 uplift"):
        stage1_moe_gate.verify_stage1_attestation(att)
    att.write_text(original)
    metrics.write_text(json.dumps(stage1_doc(drift_student=1010.0)))
    with pytest.raises(StageGateError, match="changed after signing"):
        stage1_moe_gate.verify_stage1_attestation(att, require_metrics_provenance=True)


def test_gate_requires_configured_stage1_and_a_partition_matching_the_plan(tmp_path):
    att, _ = _signed_stage2(tmp_path)
    plan_raw = yaml.safe_load(PLAN_24.read_text(encoding="utf-8"))
    plan_raw["gates"]["stage1_attestation_path"] = str(tmp_path / "missing_stage1.json")
    plan_raw["gates"]["stage2_attestation_path"] = str(att)
    plan = WavePlan.from_dict(plan_raw)
    assert plan.require_stage1_attestation is True
    with pytest.raises(StageGateError, match="Stage 1 attestation not found"):
        WaveOrchestrator(plan, tmp_path / "s1.json", tmp_path / "pre.json").check_stage2_gate()

    plan_raw["gates"].pop("stage1_attestation_path")
    plan_raw["waves"]["wave_2"]["banks"] = list(range(60, 124))  # drifts from the attested 64..127
    plan = WavePlan.from_dict(plan_raw)
    with pytest.raises(StageGateError, match="Plan wave_2 banks differ from the Stage 2 partition_table"):
        WaveOrchestrator(plan, tmp_path / "s2.json", tmp_path / "pre.json").check_stage2_gate()
    assert not (tmp_path / "s2.json").exists()

    plan_raw["waves"]["wave_2"]["banks"] = [64, 127]
    WaveOrchestrator(WavePlan.from_dict(plan_raw), tmp_path / "s3.json", tmp_path / "pre.json").check_stage2_gate()
    assert OrchestratorState.load(tmp_path / "s3.json").is_step_done("GATE_STAGE2_VERIFIED")


@pytest.mark.parametrize("raw, model", [
    ("NVIDIA B200", "B200"), (" b200 ", "B200"), ("NVIDIA GB200", "GB200"), ("NVIDIA H100 80GB HBM3", "H100"),
    ("AMD Instinct MI355X", "MI355X"), ("NVIDIA B300 SXM6 AC", "B300"), ("Custom Accel X", "CustomAccelX"), ("", ""),
])
def test_normalize_gpu_type(raw, model):
    assert stage2_k31_calibration._normalize_gpu_type(raw) == model


def test_nvidia_prefixed_measured_gpu_matches_the_plan_and_labels_cleanly(tmp_path):
    att, _ = _signed_stage2(tmp_path, cluster={"num_nodes": 24, "gpus_per_node": 8, "gpu_type": "NVIDIA B200"})
    data = json.loads(att.read_text())
    assert data["cluster"] == "24x8_B200_192GPU" and data["cluster_topology"]["gpu_type"] == "B200"
    topo = stage2_k31_calibration.resolve_cluster_topology(
        cli={"gpu_type": "NVIDIA  B200"}, config_cluster={"num_nodes": 24}, measured_cluster={"gpu_model": "B200"})
    assert topo == {"num_nodes": 24, "gpus_per_node": 8, "gpu_type": "B200"}
    with pytest.raises(StageGateError, match="gpu_type='H200'"):
        stage2_k31_calibration.resolve_cluster_topology(
            cli={}, config_cluster={"num_nodes": 24, "gpu_type": "B200"}, measured_cluster={"gpu_type": "NVIDIA H200"})


# =================================================================================
# Stratifier plan -> rollout runner
# =================================================================================


def test_stratifier_plan_feeds_the_rollout_runner_with_token_ids(tmp_path):
    stratifier = OPDBankStratifier(min_tokens_per_bank=0, hosts=HOSTS_24[:4])
    pool = [PromptCandidate(prompt_id=f"p{i}", mode="thinking", token_count=6, primary_bank=i % 2,
                            prompt_text=f"q{i}", secondary_banks=[2],
                            metadata={"prompt_token_ids": [100 + i, 1, 2, 3, 4, 5], "system_prefix_len": 2})
            for i in range(4)]
    plan = stratifier.stratify(pool, wave_id=1, active_banks=[0, 1], target_total_tokens=24)
    doc = plan.to_dict()
    for shard in doc["shards"]:
        assert shard["prompt_count"] == len(shard["prompts"])
        for item in shard["prompts"]:
            assert set(item) >= {"prompt_id", "mode", "token_count", "primary_bank", "prompt_text",
                                 "secondary_banks", "metadata", "prompt_token_ids", "system_prefix_len"}
    assert sum(s["prompt_count"] for s in doc["shards"]) == len([p for s in plan.shards for p in s.prompts]) > 0
    path = tmp_path / "plan.json"
    plan.save_json(path)
    prompts = runner_mod.load_prompts(str(path))
    assert len(prompts) == sum(s["prompt_count"] for s in doc["shards"])
    assert {p.group for p in prompts} <= {0, 1} and all(p.system_prefix_len == 2 for p in prompts)
    assert all(len(p.prompt_token_ids) == 6 and p.primary_bank_id in (0, 1) for p in prompts)


def test_runner_rejects_file_is_not_a_jsonl_and_output_jsonl_is_honoured(tmp_path):
    assert runner_mod.OPD_REJECTS_JSONL.endswith(".ndjson")
    target = tmp_path / "prm_opd" / "wave_1_opd_rollouts.jsonl"
    cfg = runner_mod.OPDRolloutConfig(endpoints=["http://x"], output_dir=str(tmp_path / "prm_opd"),
                                      output_jsonl=str(target), max_retries=0, n_samples=1)

    def transport(_endpoint, _payload, _timeout):
        raise TimeoutError("slow")

    prompt = runner_mod.OPDPromptSpec(prompt_id="p", prompt_token_ids=[1, 2, 3], system_prefix_len=1)
    summary = runner_mod.OPDRolloutRunner(cfg, transport=transport).run([prompt])
    assert summary["output_jsonl"] == str(target) and target.exists()
    assert sorted(f.name for f in target.parent.glob("*.jsonl")) == ["wave_1_opd_rollouts.jsonl"]
    assert (tmp_path / "prm_opd" / "opd_rollout_rejects.ndjson").read_text().count("request_failed") == 1
    args = runner_mod.build_arg_parser().parse_args(
        ["--endpoints", "http://x", "--prompts", "p.jsonl", "--output-dir", "d", "--output-jsonl", "o.jsonl"])
    assert args.output_jsonl == "o.jsonl" and args.trust_remote_code is False


def test_runner_retries_with_a_fresh_rid_per_attempt(tmp_path, monkeypatch):
    monkeypatch.setattr(runner_mod.time, "sleep", lambda _s: None)
    rids: List[str] = []

    def transport(_endpoint, payload, _timeout):
        rids.append(payload["rid"])
        raise TimeoutError("still running on the server")

    cfg = runner_mod.OPDRolloutConfig(endpoints=["http://x"], output_dir=str(tmp_path), max_retries=2, n_samples=1)
    prompt = runner_mod.OPDPromptSpec(prompt_id="p7", prompt_token_ids=[1, 2], system_prefix_len=0)
    runner_mod.OPDRolloutRunner(cfg, transport=transport).run([prompt])
    assert rids == ["p7#0", "p7#0__retry1", "p7#0__retry2"]
