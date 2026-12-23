"""PRM-V6 24-node production hardening: wipe guard, resume, MASTER_ADDR, preflight verdict,
OPD KL report strictness, Stage 1/2 attestation re-verification, Stage 5 KL merge, OPD
stratifier -> rollout runner hand-off.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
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
    _arg_value,
    _wave_banks,
    _write_preflight,
    long_context_report,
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
    monkeypatch.delenv(stage1_moe_gate.ATTESTATION_REQUIRE_HMAC_ENV, raising=False)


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
                        reexport_fn=ex.verify_export(1, expected_phase="opd_done"),
                        long_context_gate_fn=long_context_report)
    wipe.assert_not_called()
    state = OrchestratorState.load(state_file)
    assert state.is_step_done("WAVE_1_WHITE_BOX_OPD")
    for step in ("WAVE_1_POST_OPD_REEXPORT", "WAVE_1_LONG_CONTEXT_GATE", "WAVE_1_SEAL_PRE_ATTN",
                 "WAVE_1_WIPE_TMP_SLOTS"):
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


def test_lr_pre_attn_and_opd_kl_mode_are_always_explicit():
    """5.2 / 7.4: never the trainer's own defaults (--lr-pre-attn falls back to 1e-4 there)."""
    launcher = MultiNodeTorchrunLauncher(PRMLaunchConfig(hosts=HOSTS_24))
    for phase in ("cpt", "opd"):
        args = launcher.trainer_args(_spec(), phase)
        assert args.count("--lr-pre-attn") == 1 and float(_arg_value(args, "--lr-pre-attn")) == 1.5e-5
        assert args.count("--opd-kl-mode") == 1 and _arg_value(args, "--opd-kl-mode") == "forward_kl"
        # the Stage 1 selected mode on the wave spec wins over the config default
        assert _arg_value(launcher.trainer_args(_spec(opd_kl_mode="reverse_kl"), phase), "--opd-kl-mode") == "reverse_kl"
    raw = yaml.safe_load(PLAN_24.read_text(encoding="utf-8"))
    assert raw["launcher"]["lr_pre_attn"] == 1.5e-5 and raw["launcher"]["opd_kl_mode"] == "forward_kl"
    raw["launcher"].update(lr_pre_attn=2e-5, opd_kl_mode="jsd")
    args = MultiNodeTorchrunLauncher(PRMLaunchConfig.from_plan(raw)).trainer_args(_spec(), "opd")
    assert float(_arg_value(args, "--lr-pre-attn")) == 2e-5 and _arg_value(args, "--opd-kl-mode") == "jsd"
    rows = MultiNodeTorchrunLauncher(PRMLaunchConfig.from_plan(raw)).accel_selfcheck_table()
    assert any("lr_pre_attn=2e-05" in r and "opd_kl_mode=jsd" in r for r in rows)

    for bad in ({"lr_pre_attn": 0.0}, {"lr_pre_attn": float("nan")}, {"lr_pre_attn": True}):
        with pytest.raises(LaunchConfigError, match="lr_pre_attn"):
            MultiNodeTorchrunLauncher(PRMLaunchConfig(hosts=HOSTS_24, **bad))
    with pytest.raises(LaunchConfigError, match="opd_kl_mode"):
        MultiNodeTorchrunLauncher(PRMLaunchConfig(hosts=HOSTS_24, opd_kl_mode="kl"))
    with pytest.raises(LaunchConfigError, match="not one of"):
        launcher.trainer_args(_spec(opd_kl_mode="symmetric"), "opd")


def test_opd_samplers_and_rollout_runner_get_the_router_and_sealed_dense_paths():
    raw = yaml.safe_load(PLAN_24.read_text(encoding="utf-8"))
    launcher = MultiNodeTorchrunLauncher(PRMLaunchConfig.from_plan(raw), dry_run=True, echo=lambda _m: None)
    assert launcher.opd_sampler_prm_args(2) == [
        "--prm-router-path", "/workspace/prm_attestations/router_hyb13.pt",
        "--prm-sealed-dense-path", "/workspace/prm_waves/sealed_pre_attn_dense.pt",
        "--prm-sealed-sha256-path", "/workspace/prm_waves/sealed_pre_attn_sha256.json",
        "--prm-archive-dir", "/workspace/prm_waves/wave_2_int4_g32",
    ]
    assert _arg_value(launcher.opd_sampler_prm_args(4, "/workspace/prm_final/merged"), "--prm-archive-dir") == (
        "/workspace/prm_final/merged")
    argv = launcher.render_opd_rollout_runner(
        _spec(wave_id=2, active_banks=list(range(64, 128)), opd_replay_path="/workspace/prm_opd/w2.jsonl"),
        endpoints=["http://b200-1:30000", "http://b200-3:30000"], prompts="/workspace/prm_opd/w2_plan.json",
        output_dir="/workspace/prm_opd/w2")
    assert argv[:3] == ["python3", "-m", "yeto.sglang_prm_v6.opd_rollout_runner"]
    # the runner's own parser accepts exactly what the launcher renders
    ns = runner_mod.build_arg_parser().parse_args(argv[3:])
    assert ns.prm_router_path == "/workspace/prm_attestations/router_hyb13.pt"
    assert ns.prm_sealed_dense_path == "/workspace/prm_waves/sealed_pre_attn_dense.pt"
    assert ns.prm_sealed_sha256_path == "/workspace/prm_waves/sealed_pre_attn_sha256.json"
    assert ns.prm_archive_dir == "/workspace/prm_waves/wave_2_int4_g32" and ns.wave_id == 2
    assert ns.output_jsonl == "/workspace/prm_opd/w2.jsonl" and ns.endpoints.count(",") == 1
    assert runner_mod.parse_bank_set(ns.wave_active_banks) == tuple(range(64, 128))

    # No fitted router: sampler arguments are refused, never rendered without it.
    bare = MultiNodeTorchrunLauncher(PRMLaunchConfig(hosts=HOSTS_24))
    with pytest.raises(LaunchConfigError, match="prm_router_path"):
        bare.opd_sampler_prm_args(1)
    plan = WavePlan.from_dict(raw)
    hint = LauncherWaveExecutor(plan, launcher).sampler_args_hint(1)
    assert "--prm-router-path /workspace/prm_attestations/router_hyb13.pt" in hint and "--prm-sealed-dense-path" in hint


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
    # A 7 s grace is raised to 45 s: strictly above torchrun's own 30 s rank SIGTERM->SIGKILL grace.
    assert launcher.teardown_wait_s() == 45 > launcher_mod.TORCHRUN_RANK_KILL_GRACE_S
    assert "while [ $i -lt 45 ]" in script and "grep -q torchrun" in script
    # Ranks lead their own sessions (start_new_session=True): recorded before SIGTERM, killed by group.
    assert 'ps -o pid= --ppid "$pid"' in script
    assert 'kill -KILL -- "-$c" 2>/dev/null || kill -KILL "$c" 2>/dev/null || true' in script
    assert (script.index("--ppid") < script.index("kill -TERM") < script.index('kill -KILL -- "-$pid"')
            < script.index('kill -KILL -- "-$c"'))
    for word in ("pk" + "ill", "pg" + "rep", "kill" + "all"):
        assert word not in script
    slow = MultiNodeTorchrunLauncher(PRMLaunchConfig(hosts=HOSTS_24[:2], teardown_grace_s=89.2), dry_run=True)
    assert slow.teardown_wait_s() == 90
    assert "while [ $i -lt 90 ]" in shlex.split(slow.render_remote_terminate("b200-1", "/p.pid")[-1])[-1]


def _proc_alive(pid: int) -> bool:
    """Alive and not a zombie (an orphan's zombie waits for its reaper)."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


_FAKE_TORCHRUN = r"""
import os, signal, subprocess, sys, time
torchrun_exits_on_term, kids_file = sys.argv[1] == "1", sys.argv[2]
rank = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(600)"
kids = [subprocess.Popen([sys.executable, "-c", rank], start_new_session=True) for _ in range(2)]
with open(kids_file, "w") as fh:
    fh.write(" ".join(str(k.pid) for k in kids))
signal.signal(signal.SIGTERM, (lambda *_: os._exit(0)) if torchrun_exits_on_term else signal.SIG_IGN)
time.sleep(600)
"""


@pytest.mark.skipif(not sys.platform.startswith("linux") or shutil.which("ps") is None,
                    reason="needs Linux /proc and procps ps --ppid")
@pytest.mark.parametrize("torchrun_exits_on_term", [True, False])
def test_remote_terminate_kills_ranks_in_their_own_sessions(tmp_path, monkeypatch, torchrun_exits_on_term):
    """torchrun dies (or hangs) on SIGTERM; its SIGTERM-ignoring ranks, each in its own session,
    must still be SIGKILLed instead of being orphaned."""
    monkeypatch.setattr(launcher_mod, "TEARDOWN_MIN_WAIT_S", 2)
    script_py, kids_file, pidfile = tmp_path / "torchrun_fake.py", tmp_path / "kids", tmp_path / "torchrun.pid"
    script_py.write_text(_FAKE_TORCHRUN)
    torchrun = subprocess.Popen([sys.executable, str(script_py), "1" if torchrun_exits_on_term else "0",
                                 str(kids_file)], start_new_session=True)
    reaper = threading.Thread(target=torchrun.wait, daemon=True)
    reaper.start()
    kids: List[int] = []
    try:
        deadline = time.time() + 20
        while time.time() < deadline and not (kids_file.exists() and len(kids_file.read_text().split()) == 2):
            time.sleep(0.05)
        kids = [int(p) for p in kids_file.read_text().split()]
        time.sleep(0.3)  # the fake torchrun has installed its SIGTERM handler
        pidfile.write_text(f"{torchrun.pid}\n")
        launcher = MultiNodeTorchrunLauncher(PRMLaunchConfig(hosts=HOSTS_24[:1], teardown_grace_s=0), dry_run=True)
        assert launcher.teardown_wait_s() == 2
        script = shlex.split(launcher.render_remote_terminate("b200-1", str(pidfile))[-1])[-1]
        subprocess.run(["bash", "-c", script], check=True, timeout=30)
        reaper.join(timeout=10)
        deadline = time.time() + 10
        while time.time() < deadline and any(_proc_alive(p) for p in kids):
            time.sleep(0.05)
        assert not any(_proc_alive(p) for p in kids), "rank processes were orphaned"
        assert torchrun.poll() is not None
    finally:
        for pid in [torchrun.pid, *kids]:
            if _proc_alive(pid):
                os.kill(pid, signal.SIGKILL)


def test_terminate_all_tears_nodes_down_concurrently(monkeypatch):
    hosts = HOSTS_24[:8]
    launcher = MultiNodeTorchrunLauncher(PRMLaunchConfig(hosts=hosts, teardown_grace_s=0))
    record = MagicMock(extra_metadata={"remote_pidfile": "/tmp/t.pid"})
    local = MagicMock()
    local.load_active_session.return_value = record
    monkeypatch.setattr(launcher, "_pid_manager", lambda _host: local)
    lock, active, peak, seen = threading.Lock(), [0], [0], []

    def remote(argv, **kw):
        assert kw["timeout"] == launcher.teardown_wait_s() + 60
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
            seen.append(argv[-2])
        time.sleep(0.3)
        with lock:
            active[0] -= 1
        if argv[-2] == hosts[3]:
            raise subprocess.TimeoutExpired(argv, 1)  # one stuck node never blocks the others
        return subprocess.CompletedProcess(argv, 0, "", "")

    launcher._run = remote
    started = time.monotonic()
    launcher.terminate_all()
    assert sorted(seen) == sorted(hosts) and peak[0] > 1
    assert time.monotonic() - started < 0.3 * len(hosts) / 2
    assert local.terminate_session.call_count == len(hosts)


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
    assert calls == [["ssh", "-G", *launcher_mod.DEFAULT_SSH_OPTIONS, "b200-1"]]
    # The probe uses the launch's own ssh options/port, so a -F SSHPiper config resolves the same way.
    calls.clear()
    piper = PRMLaunchConfig(hosts=hosts, ssh_user="ops", ssh_port=2222, ssh_options=["-F", "/etc/yeto/piper.conf"])
    with pytest.raises(LaunchError, match="SSHPiper"):
        MultiNodeTorchrunLauncher(piper, run_fn=_ssh_g("gw.sshpiper.example", calls=calls)).check_master_addr()
    assert calls == [["ssh", "-G", "-F", "/etc/yeto/piper.conf", "-p", "2222", "ops@b200-1"]]
    calls.clear()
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


class _OPDEndsWithSsh255Launcher(FakeClusterLauncher):
    """First OPD launch: the trainer finishes and writes its D_KL report, then ssh exits 255.
    Later OPD launches: Miles resumes in its ``completed`` phase and exits at once, so the
    report is not rewritten."""

    opd_launches: List[int] = []

    def launch_phase(self, wave, phase, *, resume=False):
        if phase != "opd":
            return super().launch_phase(wave, phase, resume=resume)
        type(self).opd_launches.append(wave.wave_id)
        if len(type(self).opd_launches) == 1:
            super().launch_phase(wave, phase, resume=resume)
            raise LaunchError(f"Wave {wave.wave_id} opd: node {self.config.hosts[2]} exited with code 255")
        FakeClusterLauncher.calls.append((wave.wave_id, phase, []))
        return None


def test_opd_rerun_keeps_the_first_launch_time_for_the_report_freshness_check(tmp_path, capsys):
    plan_path = _tmp_plan(tmp_path)
    _write_preflight(tmp_path / "pf.json", HOSTS_24)
    state_file = tmp_path / "state.json"
    _gate_passed_state(state_file)
    replay = tmp_path / "workspace" / "prm_opd" / "wave_1_opd_rollouts.jsonl"
    replay.parent.mkdir(parents=True)
    replay.write_text('{"token_ids": [1, 2]}\n')
    FakeClusterLauncher.calls, _OPDEndsWithSsh255Launcher.opd_launches = [], []
    factory = lambda cfg, dry: _OPDEndsWithSsh255Launcher(cfg, dry_run=dry, echo=lambda _m: None)  # noqa: E731
    base = ["--plan", str(plan_path), "--state-file", str(state_file), "--preflight-report", str(tmp_path / "pf.json"),
            "--wave", "1"]

    # 1) OPD trains and writes its report, then ssh exits 255: the step stays pending, the launch time is kept.
    before = time.time()
    assert wave_orchestrator.main(base, launcher_factory=factory) == 1
    assert "exited with code 255" in capsys.readouterr().err
    state = OrchestratorState.load(state_file)
    assert not state.is_step_done("WAVE_1_WHITE_BOX_OPD")
    first = state.opd_launch_started["wave_1"]
    assert before <= first <= time.time()
    report = tmp_path / "workspace" / "prm_waves" / "wave_1_int4_g32" / "opd_kl_report.json"
    assert report.is_file()

    # Pretend that launch was two hours ago (the report was written 100 s into it).
    state.opd_launch_started["wave_1"] = first - 7200
    state.save(state_file)
    os.utime(report, (first - 7100, first - 7100))

    # Rebinding min_mtime to the rerun's own start would call the untouched report stale forever.
    plan = WavePlan.from_yaml(plan_path)
    launch_cfg = launcher_mod.PRMLaunchConfig.from_plan(plan.raw, preflight_report_path=str(tmp_path / "pf.json"))
    with pytest.raises(WaveOrchestratorError, match="stale"):
        LauncherWaveExecutor(plan, factory(launch_cfg, False)).opd_train(1)()

    # 2) A report older than the first launch is still refused, and the recorded start is not moved.
    os.utime(report, (first - 7200 - 3600,) * 2)
    assert wave_orchestrator.main(base, launcher_factory=factory) == 1
    assert "is stale" in capsys.readouterr().err
    assert OrchestratorState.load(state_file).opd_launch_started == {"wave_1": first - 7200}

    # 3) The rerun (Miles exits from 'completed') accepts the report the first launch wrote.
    os.utime(report, (first - 7100, first - 7100))
    assert wave_orchestrator.main(base, launcher_factory=factory) == 0
    state = OrchestratorState.load(state_file)
    assert state.is_step_done("WAVE_1_WHITE_BOX_OPD") and state.wave_metrics["wave_1_kl"] == pytest.approx(0.021)
    assert state.opd_launch_started == {}  # dropped once the OPD step is DONE
    assert _OPDEndsWithSsh255Launcher.opd_launches == [1, 1, 1, 1]
    assert [(w, p) for w, p, _ in FakeClusterLauncher.calls] == [(1, "cpt"), (1, "opd"), (1, "opd"), (1, "opd"),
                                                                 (1, "opd"), (1, "wipe")]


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


@pytest.mark.parametrize("mutate, needle", [
    (lambda d: d["selected_candidate"].__setitem__("general_reasoning_score", float("inf")), "not a finite number"),
    (lambda d: d["selected_candidate"].__setitem__("target_domain_score", float("nan")), "not a finite number"),
    (lambda d: d["selected_candidate"].__setitem__("teacher_think_len", float("-inf")), "not a finite number"),
    (lambda d: d["gate_thresholds"].__setitem__("ni_margin", float("nan")), "gate_thresholds.ni_margin"),
    (lambda d: d["gate_thresholds"].__setitem__("min_target_uplift", float("-inf")), "min_target_uplift"),
    (lambda d: d["gate_thresholds"].__setitem__("max_think_drift_ratio", "lots"), "max_think_drift_ratio"),
    (lambda d: d["gate_thresholds"].__setitem__("ni_margin", [0.01]), "gate_thresholds.ni_margin"),
    (lambda d: d.__setitem__("gate_thresholds", [1, 2]), "gate_thresholds must be an object"),
])
def test_stage1_resigned_non_finite_or_non_numeric_values_are_gate_errors(tmp_path, mutate, needle):
    metrics = tmp_path / "stage1_eval.json"
    metrics.write_text(json.dumps(stage1_doc()))
    att = tmp_path / "stage1.json"
    assert stage1_moe_gate.main(["--metrics-json", str(metrics), "--output", str(att)]) == 0
    _resign(att, mutate)
    with pytest.raises(StageGateError, match=needle):
        stage1_moe_gate.verify_stage1_attestation(att)


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan"), "1e9", True])
def test_stage_metrics_refuse_infinity_and_nan(value):
    with pytest.raises(StageGateError, match="finite|must be a number"):
        stage1_moe_gate.require_number({"x": value}, "x", "metrics")
    assert stage1_moe_gate.finite_float("2.5", "x") == 2.5
    if not isinstance(value, str):
        with pytest.raises(StageGateError, match="finite number"):
            stage1_moe_gate.finite_float(value, "x")


@pytest.mark.parametrize("section, key, value", [
    ("invariant_4_sustained_benchmark", "peak_hbm_gib", float("-inf")),  # -inf <= any HBM limit
    ("invariant_4_sustained_benchmark", "sustained_steps", float("inf")),
    ("invariant_2_router_fit", "active_banks", float("inf")),
    ("invariant_1_l27_dx", "measured_cosine_sim", float("nan")),
])
def test_stage2_resigned_non_finite_numbers_are_rejected(tmp_path, section, key, value):
    att, _ = _signed_stage2(tmp_path)
    _resign(att, lambda d: d["invariants"][section].__setitem__(key, value))
    with pytest.raises(StageGateError, match="not a finite number"):
        stage2_k31_calibration.verify_stage2_attestation(att, require_metrics_provenance=True)


def test_stage2_non_numeric_inputs_are_gate_errors_not_tracebacks(tmp_path, capsys):
    metrics = tmp_path / "stage2_500step.json"
    metrics.write_text(json.dumps(stage2_doc()))
    plan = tmp_path / "cal_plan.yaml"
    plan.write_text(yaml.safe_dump({"cluster": {"num_nodes": 24, "gpus_per_node": 8, "gpu_type": "B200"},
                                    "schedule": {"total_reserved_cpt_tokens": "lots"}}))
    assert stage2_k31_calibration.main(["--config", str(plan), "--metrics-json", str(metrics)]) == 1
    assert "total_reserved_cpt_tokens must be a finite number" in capsys.readouterr().err
    plan.write_text(yaml.safe_dump({"cluster": {"num_nodes": 24, "gpus_per_node": 8, "gpu_type": "B200"},
                                    "schedule": {"total_reserved_opd_tokens": float("inf")}}))
    assert stage2_k31_calibration.main(["--config", str(plan), "--metrics-json", str(metrics)]) == 1
    assert "total_reserved_opd_tokens must be a finite number" in capsys.readouterr().err
    doc = stage2_doc()
    rec = doc.get("metrics") if isinstance(doc.get("metrics"), dict) else doc
    rec.pop("partition_table", None)
    rec["bank_load_scores"] = {str(b): (float("nan") if b == 7 else 1.0) for b in range(256)}
    metrics.write_text(json.dumps(doc))
    with pytest.raises(StageGateError, match=r"bank_load_scores\['7'\] must be a finite number"):
        stage2_k31_calibration.load_stage2_metrics(metrics, cli_cluster={"num_nodes": 24})


def _signed_stage1(tmp_path: Path) -> Path:
    metrics = tmp_path / "stage1_eval.json"
    metrics.write_text(json.dumps(stage1_doc()))
    att = tmp_path / "stage1.json"
    assert stage1_moe_gate.main(["--metrics-json", str(metrics), "--output", str(att)]) == 0
    return att


def test_production_verification_never_falls_back_to_unkeyed_sha256(tmp_path, monkeypatch):
    """7.4: with require_hmac_key an unset $YETO_PRM_ATTESTATION_HMAC_KEY is a gate error."""
    verify = stage1_moe_gate.verify_stage1_attestation
    att = _signed_stage1(tmp_path)  # signed without a key: plain SHA-256
    assert verify(att) is True  # the library default stays offline-friendly ...
    with pytest.raises(StageGateError, match="requires the HMAC key"):
        verify(att, require_hmac_key=True)  # ... production verification does not
    assert verify(att, require_hmac_key=True, allow_unsigned_sha256_for_test=True) is True
    assert stage1_moe_gate.main(["--verify-only", str(att)]) == 0
    assert stage1_moe_gate.main(["--verify-only", str(att), "--require-hmac-key"]) == 1
    monkeypatch.setenv(stage1_moe_gate.ATTESTATION_REQUIRE_HMAC_ENV, "1")
    with pytest.raises(StageGateError, match="YETO_PRM_ATTESTATION_HMAC_KEY is not set"):
        verify(att)
    assert stage1_moe_gate.main(["--verify-only", str(att)]) == 1
    assert verify(att, allow_unsigned_sha256_for_test=True) is True
    monkeypatch.delenv(stage1_moe_gate.ATTESTATION_REQUIRE_HMAC_ENV)

    # With the key, an attestation signed without it does not verify; one signed with it does.
    monkeypatch.setenv(stage1_moe_gate.ATTESTATION_HMAC_KEY_ENV, "ops-secret")
    with pytest.raises(StageGateError, match="signature mismatch"):
        verify(att, require_hmac_key=True)
    (tmp_path / "hmac").mkdir()
    keyed = _signed_stage1(tmp_path / "hmac")
    assert verify(keyed, require_hmac_key=True, require_metrics_provenance=True) is True
    assert stage1_moe_gate.main(["--verify-only", str(keyed), "--require-hmac-key", "--expected-model",
                                 "Qwen3-30B-A3B", "--expected-hardware", "8xB200"]) == 0
    assert stage1_moe_gate.main(["--verify-only", str(keyed), "--expected-hardware", "1xH100"]) == 1
    assert stage1_moe_gate.hmac_key_required(None) is False and stage1_moe_gate.hmac_key_required(True) is True
    assert stage1_moe_gate.hmac_key_required(True, allow_unsigned_sha256_for_test=True) is False


def test_stage1_model_hardware_and_selected_kl_mode_are_verified(tmp_path):
    verify = stage1_moe_gate.verify_stage1_attestation
    att = _signed_stage1(tmp_path)
    original = att.read_text()
    data = json.loads(original)
    assert (data["model"], data["hardware"], data["selected_kl_mode"]) == ("Qwen3-30B-A3B", "8xB200", "reverse_kl")
    assert verify(att, expected_model="Qwen3-30B-A3B", expected_hardware="8xB200") is True
    assert stage1_moe_gate.load_stage1_selected_kl_mode(att, require_metrics_provenance=True) == "reverse_kl"
    with pytest.raises(StageGateError, match="is for model 'Qwen3-30B-A3B', expected 'Kimi-K3.1'"):
        verify(att, expected_model="Kimi-K3.1")
    with pytest.raises(StageGateError, match="is for hardware '8xB200', expected '1xH100'"):
        verify(att, expected_hardware="1xH100")

    # Re-signed edits: an empty / missing model or hardware, or a KL mode that is not the candidate's.
    for mutate, needle in [
        (lambda d: d.__setitem__("model", ""), "has no 'model'"),
        (lambda d: d.pop("hardware"), "has no 'hardware'"),
        (lambda d: d.__setitem__("hardware", 8), "has no 'hardware'"),
        (lambda d: d.__setitem__("selected_kl_mode", "jsd"), "disagrees with selected_candidate.kl_mode"),
        (lambda d: d["selected_candidate"].__setitem__("kl_mode", "symmetric_kl") or d.pop("selected_kl_mode"),
         "not one of"),
    ]:
        att.write_text(original)
        _resign(att, mutate)
        with pytest.raises(StageGateError, match=needle):
            verify(att)
    # An attestation from before selected_kl_mode existed still yields the candidate's mode.
    att.write_text(original)
    _resign(att, lambda d: d.pop("selected_kl_mode"))
    assert stage1_moe_gate.load_stage1_selected_kl_mode(att) == "reverse_kl"


def _gated_plan(stage1: Path, stage2: Path, **gates) -> WavePlan:
    raw = yaml.safe_load(PLAN_24.read_text(encoding="utf-8"))
    raw["gates"].update(stage1_attestation_path=str(stage1), stage2_attestation_path=str(stage2), **gates)
    return WavePlan.from_dict(raw)


def test_orchestrator_gate_requires_hmac_checks_identity_and_records_the_kl_mode(tmp_path, monkeypatch):
    plan_defaults = WavePlan.from_yaml(PLAN_24)
    assert plan_defaults.allow_unsigned_attestation_for_test is False
    assert (plan_defaults.stage1_expected_model, plan_defaults.stage1_expected_hardware) == ("Qwen3-30B-A3B", "8xB200")
    stage1, (stage2, _) = _signed_stage1(tmp_path), _signed_stage2(tmp_path)

    # No key in the environment: the production plan refuses instead of checking an unkeyed SHA-256.
    with pytest.raises(StageGateError, match="requires the HMAC key"):
        WaveOrchestrator(_gated_plan(stage1, stage2), tmp_path / "a.json", tmp_path / "pre.json").check_stage2_gate()
    assert not (tmp_path / "a.json").exists()
    # The explicit test opt-out accepts them (and says so in the plan).
    unsigned = WaveOrchestrator(_gated_plan(stage1, stage2, allow_unsigned_sha256_for_test=True),
                                tmp_path / "u.json", tmp_path / "pre.json")
    unsigned.check_stage2_gate()
    assert OrchestratorState.load(tmp_path / "u.json").selected_kl_mode == "reverse_kl"

    # With the key, attestations signed without it are forgeries.
    monkeypatch.setenv(stage1_moe_gate.ATTESTATION_HMAC_KEY_ENV, "ops-secret")
    with pytest.raises(StageGateError, match="signature mismatch"):
        WaveOrchestrator(_gated_plan(stage1, stage2), tmp_path / "b.json", tmp_path / "pre.json").check_stage2_gate()
    (tmp_path / "hmac").mkdir()
    keyed1, (keyed2, _) = _signed_stage1(tmp_path / "hmac"), _signed_stage2(tmp_path / "hmac")
    with pytest.raises(StageGateError, match="is for hardware '8xB200', expected '1xH100'"):
        WaveOrchestrator(_gated_plan(keyed1, keyed2, stage1_expected_hardware="1xH100"),
                         tmp_path / "c.json", tmp_path / "pre.json").check_stage2_gate()
    orch = WaveOrchestrator(_gated_plan(keyed1, keyed2), tmp_path / "d.json", tmp_path / "pre.json")
    orch.check_stage2_gate()
    state = OrchestratorState.load(tmp_path / "d.json")
    assert state.is_step_done("GATE_STAGE2_VERIFIED") and state.selected_kl_mode == "reverse_kl"
    assert orch.selected_opd_kl_mode() == "reverse_kl"

    # A state gated before the KL mode was recorded picks it up from the attestation on the next run.
    OrchestratorState(completed_steps=["GATE_STAGE2_VERIFIED"]).save(tmp_path / "old.json")
    old = WaveOrchestrator(_gated_plan(keyed1, keyed2), tmp_path / "old.json", tmp_path / "pre.json")
    assert old.selected_opd_kl_mode() == ""
    old.check_stage2_gate()
    assert OrchestratorState.load(tmp_path / "old.json").selected_kl_mode == "reverse_kl"


def test_cli_passes_the_stage1_selected_kl_mode_to_the_opd_trainer(tmp_path, monkeypatch):
    """7.4: selected_kl_mode = reverse_kl in the verified Stage 1 attestation -> --opd-kl-mode reverse_kl."""
    monkeypatch.setenv(stage1_moe_gate.ATTESTATION_HMAC_KEY_ENV, "ops-secret")
    stage1, (stage2, _) = _signed_stage1(tmp_path), _signed_stage2(tmp_path)
    plan_path = _tmp_plan(tmp_path)
    raw = yaml.safe_load(plan_path.read_text(encoding="utf-8"))
    assert raw["launcher"]["opd_kl_mode"] == "forward_kl"  # the plan default the attestation overrides
    raw["gates"].update(stage1_attestation_path=str(stage1), stage2_attestation_path=str(stage2))
    plan_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    _write_preflight(tmp_path / "pf.json", HOSTS_24)
    replay = tmp_path / "workspace" / "prm_opd" / "wave_1_opd_rollouts.jsonl"
    replay.parent.mkdir(parents=True)
    replay.write_text('{"token_ids": [1]}\n')
    FakeClusterLauncher.calls = []
    state_file = tmp_path / "state.json"
    rc = wave_orchestrator.main(
        ["--plan", str(plan_path), "--state-file", str(state_file), "--preflight-report", str(tmp_path / "pf.json"),
         "--wave", "1"],
        launcher_factory=lambda cfg, dry: FakeClusterLauncher(cfg, dry_run=dry, echo=lambda _m: None))
    assert rc == 0
    assert OrchestratorState.load(state_file).selected_kl_mode == "reverse_kl"
    launches = [(p, specs) for _, p, specs in FakeClusterLauncher.calls if p in ("cpt", "opd")]
    assert [p for p, _ in launches] == ["cpt", "opd"]
    for _, specs in launches:
        assert len(specs) == 24
        assert all(_arg_value(s.trainer_argv, "--opd-kl-mode") == "reverse_kl" for s in specs)
        assert all(float(_arg_value(s.trainer_argv, "--lr-pre-attn")) == 1.5e-5 for s in specs)


def test_gate_requires_configured_stage1_and_a_partition_matching_the_plan(tmp_path):
    att, _ = _signed_stage2(tmp_path)
    plan_raw = yaml.safe_load(PLAN_24.read_text(encoding="utf-8"))
    plan_raw["gates"]["allow_unsigned_sha256_for_test"] = True  # these attestations are signed without a key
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
