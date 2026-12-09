"""Tests for launcher mTLS integration (``--syncer-tls plain|mtls``).

Verifies:
1. Default ``plain`` mode produces byte-identical syncer commands, zero TLS
   secrets, unchanged port probing, and unchanged ``LocalSyncer`` /
   ``fleet_syncer.syncer_listening`` behavior.
2. ``--syncer-tls mtls`` (and ``YETO_SYNCER_TLS=mtls``) generates path-only
   syncer CLI flags, distributes per-run CA/leaf certs strictly through
   secret channels (``secrets=`` / Modal secret envs / atomic 0600 files),
   never exposes private keys or raw PEMs in commands, logs, plain envs,
   or dry-run output, and never distributes the CA private key.
3. End-to-end mTLS readiness verification: ``LocalSyncer`` materializes 0600
   files and runs a real ``yeto-syncer --tls-mode mtls`` subprocess that
   passes ``probe_syncer_ports`` and ``fleet_syncer.syncer_listening`` while
   rejecting a mismatched CA.
"""

from __future__ import annotations

import base64
import json
import os
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from syncer_build import build_syncer
from yeto import cli
from yeto.launch import fleet_syncer
from yeto.launch.credentials import SECRET_ENV_NAMES, split_secret_envs
from yeto.launch.local_syncer import LocalSyncer
from yeto.launch.syncer import (
    SYNCER_TLS_ENV,
    _syncer_envs_and_secrets,
    _syncer_tls_materialize_prefix,
    clear_syncer_tls_bundles,
    get_or_create_syncer_tls_bundle,
    probe_syncer_ports,
    role_syncer_commands,
    syncer_command,
    syncer_tls_client_envs,
    syncer_tls_client_secrets,
    syncer_tls_enabled,
    syncer_tls_mode,
    syncer_tls_probe_config,
    syncer_tls_secrets,
    tcp_probe,
)
from yeto.protocol import (
    SYNCER_TLS_CA_PEM_B64_ENV,
    SYNCER_TLS_CERT_PEM_B64_ENV,
    SYNCER_TLS_KEY_PEM_B64_ENV,
    SYNCER_TLS_SERVER_NAME_ENV,
    SyncerTlsConfig,
)
from yeto.tls_pki import RunCa, default_syncer_server_name, verify_leaf_certificate

_PEM_PRIV_MARKER = "-----BEGIN " + "PRIVATE KEY-----"


def _base_sft_args(**overrides) -> SimpleNamespace:
    data = {
        "training_mode": "sft",
        "cluster_prefix": "mtls-sft-run",
        "quorum": 1,
        "grace_ms": 1000,
        "grace_gamma": 0.8,
        "grace_tau": 2.0,
        "pipeline": 2,
        "sync_interval_steps": 24.0,
        "delta_correction": "heloco",
        "total_steps": 10,
        "outer_lr": 0.7,
        "outer_momentum": 0.9,
        "syncer_region": "us-west-2",
        "syncer_memory": 32,
        "wandb": False,
    }
    data.update(overrides)
    return SimpleNamespace(**data)


def _base_rl_args(**overrides) -> SimpleNamespace:
    data = {
        "training_mode": "rl",
        "cluster_prefix": "mtls-rl-run",
        "quorum": 1,
        "grace_ms": 1000,
        "grace_gamma": 0.8,
        "grace_tau": 2.0,
        "pipeline": 2,
        "sync_interval_steps": 24.0,
        "delta_correction": "heloco",
        "total_steps": 10,
        "rl_total_fragment_steps": 10,
        "outer_lr": 0.7,
        "outer_momentum": 0.9,
        "syncer_region": "us-west-2",
        "syncer_memory": 32,
        "wandb": False,
    }
    data.update(overrides)
    return SimpleNamespace(**data)


@pytest.fixture(autouse=True)
def _clean_tls_state(monkeypatch):
    monkeypatch.delenv(SYNCER_TLS_ENV, raising=False)
    for key in (
        "YETO_SYNCER_TLS_CA",
        "YETO_SYNCER_TLS_CERT",
        "YETO_SYNCER_TLS_KEY",
        SYNCER_TLS_SERVER_NAME_ENV,
        SYNCER_TLS_CA_PEM_B64_ENV,
        SYNCER_TLS_CERT_PEM_B64_ENV,
        SYNCER_TLS_KEY_PEM_B64_ENV,
    ):
        monkeypatch.delenv(key, raising=False)
    clear_syncer_tls_bundles()
    yield
    clear_syncer_tls_bundles()


def test_default_plain_mode_is_byte_identical(monkeypatch):
    monkeypatch.setenv("YETO_ISLAND_HMAC_KEY", "a" * 64)

    sft_unset = _base_sft_args()
    sft_plain = _base_sft_args(syncer_tls="plain")
    assert syncer_tls_mode(sft_unset) == "plain"
    assert not syncer_tls_enabled(sft_unset)
    assert syncer_command(sft_unset, 2) == syncer_command(sft_plain, 2)
    assert "--tls-" not in syncer_command(sft_unset, 2)

    rl_unset = _base_rl_args()
    rl_plain = _base_rl_args(syncer_tls="plain")
    assert syncer_command(rl_unset, 2) == syncer_command(rl_plain, 2)
    assert role_syncer_commands(rl_unset, 2) == role_syncer_commands(rl_plain, 2)
    assert "--tls-" not in syncer_command(rl_unset, 2)

    assert syncer_tls_secrets(rl_unset) == {}
    assert syncer_tls_client_secrets(rl_unset, role="learner", member_id=0) == {}
    assert syncer_tls_client_envs(rl_unset) == {}
    assert syncer_tls_probe_config(rl_unset) is None

    # probe_syncer_ports keeps the exact 2-arg call signature in plain mode.
    seen_calls = []

    def fake_probe(host, port):
        seen_calls.append((host, port))
        return True, f"{host}:{port} reachable"

    probe_syncer_ports(rl_unset, "192.0.2.10", probe=fake_probe)
    assert seen_calls == [("192.0.2.10", 29400)]

    # CLI parser accepts --syncer-tls plain|mtls and defaults to plain behavior.
    parser = cli.build_parser()
    ns_default = parser.parse_args(["launch", "--gpu", "aws:1xa10g", "--model", "m", "--data", "d"])
    assert syncer_tls_mode(ns_default) == "plain"
    ns_mtls = parser.parse_args(
        ["launch", "--gpu", "aws:1xa10g", "--model", "m", "--data", "d", "--syncer-tls", "mtls"]
    )
    assert syncer_tls_mode(ns_mtls) == "mtls"

    with pytest.raises(ValueError, match="--syncer-tls"):
        syncer_tls_mode(_base_sft_args(syncer_tls="bogus"))


def test_mtls_command_generation_secret_distribution_and_redaction(tmp_path, monkeypatch):
    monkeypatch.setenv("YETO_ISLAND_HMAC_KEY", "b" * 64)
    args = _base_rl_args(syncer_tls="mtls", cluster_prefix="run-sec-check")
    assert syncer_tls_enabled(args)

    # Secrets travel only through secret envs, never plain envs or argv.
    syncer_sec = syncer_tls_secrets(args)
    assert set(syncer_sec) == {
        SYNCER_TLS_CA_PEM_B64_ENV,
        SYNCER_TLS_CERT_PEM_B64_ENV,
        SYNCER_TLS_KEY_PEM_B64_ENV,
    }
    assert set(syncer_sec) <= SECRET_ENV_NAMES

    plain_envs, split_secrets = split_secret_envs({**syncer_sec, "PLAIN_KEY": "ok"})
    assert plain_envs == {"PLAIN_KEY": "ok"}
    assert set(split_secrets) == set(syncer_sec)

    task_plain, task_secrets = _syncer_envs_and_secrets(args, {"YETO_RUN_GROUP": "run-sec-check"})
    assert task_plain == {"YETO_RUN_GROUP": "run-sec-check"}
    assert task_secrets is not None
    assert set(syncer_sec) <= set(task_secrets)

    # Verify the leaf cert distributed to the syncer is valid for the run and is NOT the CA key.
    bundle = get_or_create_syncer_tls_bundle(args)
    ca_pem = base64.b64decode(syncer_sec[SYNCER_TLS_CA_PEM_B64_ENV])
    cert_pem = base64.b64decode(syncer_sec[SYNCER_TLS_CERT_PEM_B64_ENV])
    key_pem = base64.b64decode(syncer_sec[SYNCER_TLS_KEY_PEM_B64_ENV])
    assert key_pem != bundle._ca._ca_key_pem
    identity = verify_leaf_certificate(
        cert_pem,
        ca_pem,
        expected_run_id="run-sec-check",
        expected_role="syncer",
        expected_member_id="actor",
    )
    assert identity.role == "syncer"

    # Learner leaf secrets carry learner-scoped identity and client routing envs carry SNI only.
    learner_sec = syncer_tls_client_secrets(args, role="learner", member_id=2)
    learner_envs = syncer_tls_client_envs(args)
    assert learner_envs == {
        SYNCER_TLS_ENV: "mtls",
        SYNCER_TLS_SERVER_NAME_ENV: default_syncer_server_name("run-sec-check"),
    }
    assert not (set(learner_envs) & set(learner_sec))
    learner_id = verify_leaf_certificate(
        base64.b64decode(learner_sec[SYNCER_TLS_CERT_PEM_B64_ENV]),
        base64.b64decode(learner_sec[SYNCER_TLS_CA_PEM_B64_ENV]),
        expected_run_id="run-sec-check",
        expected_role="learner",
        expected_member_id=2,
    )
    assert learner_id.member_id == "2"

    # Syncer command carries path flags only; zero private key material or base64 secrets.
    cmd = syncer_command(args, 2)
    assert "--tls-mode mtls" in cmd
    assert "--tls-ca ~/yeto-tls/ca.crt" in cmd
    assert "--tls-cert ~/yeto-tls/syncer.crt" in cmd
    assert "--tls-key ~/yeto-tls/syncer.key" in cmd
    assert "--tls-run-id run-sec-check" in cmd
    assert _PEM_PRIV_MARKER not in cmd
    for secret_val in (*syncer_sec.values(), *learner_sec.values()):
        assert secret_val not in cmd

    # Bundle repr and redacted dict never leak any private key.
    assert "key_redacted=True" in repr(bundle)
    assert _PEM_PRIV_MARKER not in repr(bundle)
    assert key_pem.decode("ascii") not in repr(bundle)
    redacted_json = json.dumps(bundle.to_redacted_dict())
    assert _PEM_PRIV_MARKER not in redacted_json
    assert key_pem.decode("ascii") not in redacted_json

    # Materialize shell prefix executes cleanly, writes 0600 files in 0700 dir, and unsets secret envs.
    tls_dir = tmp_path / "mat-tls"
    mat_args = _base_rl_args(syncer_tls="mtls", cluster_prefix="run-sec-check", syncer_tls_dir=str(tls_dir))
    prefix = _syncer_tls_materialize_prefix(mat_args)
    env = {
        **os.environ,
        **syncer_sec,
        "PATH": os.environ.get("PATH", ""),
    }
    check_cmd = (
        prefix
        + f"{sys.executable} -c \"import os; assert not os.environ.get('{SYNCER_TLS_KEY_PEM_B64_ENV}')\""
    )
    # Run the prefix using the current venv python via a tiny PATH shim if needed.
    res = subprocess.run(["/bin/sh", "-c", check_cmd], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert stat.S_IMODE(tls_dir.stat().st_mode) == 0o700
    for fname in ("ca.crt", "syncer.crt", "syncer.key"):
        fpath = tls_dir / fname
        assert fpath.is_file()
        assert stat.S_IMODE(fpath.stat().st_mode) == 0o600
    assert (tls_dir / "syncer.key").read_bytes() == key_pem


def test_mtls_env_var_enables_mode_and_ssh_listening_script(monkeypatch):
    monkeypatch.setenv(SYNCER_TLS_ENV, "mtls")
    args = _base_sft_args(cluster_prefix="env-mtls-run")
    assert syncer_tls_mode(args) == "mtls"
    assert syncer_tls_enabled(args)

    # Explicit --syncer-tls plain overrides YETO_SYNCER_TLS=mtls.
    plain_override = _base_sft_args(cluster_prefix="env-mtls-run", syncer_tls="plain")
    assert syncer_tls_mode(plain_override) == "plain"

    # fleet_syncer.syncer_listening remote SSH fallback uses mTLS probe script when mtls is active.
    captured_cmds = []

    def fake_run(cmd, **_kwargs):
        captured_cmds.append(cmd)
        return SimpleNamespace(returncode=0, stderr="")

    assert fleet_syncer.syncer_listening(
        args, head_mode=False, syncer_cluster="syncer-vm", run=fake_run
    ) is True
    assert len(captured_cmds) == 1
    remote_cmd = captured_cmds[0][-1]
    assert "PROTOCOL_TLS_CLIENT" in remote_cmd
    assert default_syncer_server_name("env-mtls-run") in remote_cmd
    assert "~/yeto-tls" in remote_cmd

    # Plain override uses the original plain TCP listen script.
    captured_cmds.clear()
    assert fleet_syncer.syncer_listening(
        plain_override, head_mode=False, syncer_cluster="syncer-vm", run=fake_run
    ) is True
    assert "PROTOCOL_TLS_CLIENT" not in captured_cmds[0][-1]
    assert "socket.create_connection" in captured_cmds[0][-1]


def test_local_syncer_mtls_and_real_port_readiness_probes(tmp_path):
    binary = build_syncer()
    # Pick an ephemeral free port so we never collide with any running process.
    probe_sock = socket.socket()
    probe_sock.bind(("127.0.0.1", 0))
    free_port = probe_sock.getsockname()[1]
    probe_sock.close()

    home_dir = tmp_path / "head-home"
    home_dir.mkdir(mode=0o700)
    tls_dir = home_dir / "yeto-tls"
    args = _base_sft_args(
        syncer_tls="mtls",
        cluster_prefix="local-mtls-ready",
        syncer_tls_dir=str(tls_dir),
    )

    # Seed env with base64 secret blobs to verify LocalSyncer strips them from the child env.
    sec_envs = syncer_tls_secrets(args)
    child_env = {**os.environ, **sec_envs, "HOME": str(home_dir), "TOKIO_WORKER_THREADS": "2"}
    local = LocalSyncer(
        args,
        num_learners=1,
        binary=str(binary),
        log_file=str(home_dir / "yeto-syncer.log"),
        env=child_env,
        home=str(home_dir),
    )
    assert local.tls_files is not None
    assert stat.S_IMODE(local.tls_files.key_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(tls_dir.stat().st_mode) == 0o700
    assert local.env is not None
    for secret_key in (
        SYNCER_TLS_CA_PEM_B64_ENV,
        SYNCER_TLS_CERT_PEM_B64_ENV,
        SYNCER_TLS_KEY_PEM_B64_ENV,
    ):
        assert secret_key not in local.env

    # Point the command at the free ephemeral port and start the real Rust mTLS syncer.
    local.command = local.command.replace("--port 29400", f"--port {free_port}")
    local.start()
    try:
        probe_tls = syncer_tls_probe_config(args)
        assert probe_tls is not None
        ok, detail = tcp_probe(
            "127.0.0.1",
            free_port,
            attempts=20,
            delay=0.2,
            timeout=3.0,
            tls_config=probe_tls,
        )
        assert ok, f"mTLS tcp_probe failed: {detail}"
        assert "(mTLS)" in detail

        # fleet_syncer.syncer_listening(head_mode=True) succeeds over mTLS on the real port.
        # Monkeypatch _head_ports to use our ephemeral port.
        from yeto.launch import syncer as syncer_mod

        orig_head_ports = syncer_mod._head_ports
        syncer_mod._head_ports = lambda _a: [free_port]
        try:
            assert fleet_syncer.syncer_listening(args, head_mode=True, syncer_cluster=None) is True
            details = probe_syncer_ports(args, "127.0.0.1")
            assert len(details) == 1 and "(mTLS)" in details[0]
        finally:
            syncer_mod._head_ports = orig_head_ports

        # A probe carrying a different run's CA fails fast on TLS verification.
        wrong_ca = RunCa.create("wrong-probe-run")
        wrong_tls = SyncerTlsConfig.from_material(
            wrong_ca.issue_leaf("controller", "bad"),
            server_name=default_syncer_server_name("local-mtls-ready"),
        )
        ok_bad, detail_bad = tcp_probe(
            "127.0.0.1",
            free_port,
            attempts=3,
            delay=0.05,
            timeout=2.0,
            tls_config=wrong_tls,
        )
        assert not ok_bad
        assert "mTLS verification failed" in detail_bad
    finally:
        local.stop()


def test_make_syncer_task_and_modal_island_keep_tls_in_secrets_only(monkeypatch):
    from types import ModuleType
    from yeto.gpu_spec import parse_gpu_spec
    from yeto.launch.modal_islands import build_modal_island_config
    from yeto.launch.syncer import make_syncer_task

    monkeypatch.setenv("YETO_ISLAND_HMAC_KEY", "c" * 64)

    class _FakeTask:
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)
            self.resources = None

        def set_resources(self, r):
            self.resources = r

    class _FakeResources:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    fake_sky = ModuleType("sky")
    fake_sky.Task = _FakeTask
    fake_sky.Resources = _FakeResources
    monkeypatch.setitem(sys.modules, "sky", fake_sky)

    args = _base_rl_args(syncer_tls="mtls", cluster_prefix="task-secret-check")
    # Force cross-build branch so build_syncer_binary() is not invoked.
    monkeypatch.setattr("platform.system", lambda: "Darwin")
    task = make_syncer_task(args, num_learners=2)
    assert task.secrets is not None
    for secret_key in (
        SYNCER_TLS_CA_PEM_B64_ENV,
        SYNCER_TLS_CERT_PEM_B64_ENV,
        SYNCER_TLS_KEY_PEM_B64_ENV,
    ):
        assert secret_key in task.secrets
        assert secret_key not in (task.envs or {})
        assert task.secrets[secret_key] not in task.run
        assert task.secrets[secret_key] not in task.setup
    assert _PEM_PRIV_MARKER not in task.run
    assert _PEM_PRIV_MARKER not in task.setup

    # Modal island config carries TLS secrets in cfg.envs (which Modal mounts as modal.Secret)
    # and never leaks them into run commands; plain mode adds zero TLS keys.
    spec = parse_gpu_spec("modal:1xh100")[0]
    dummy_task = SimpleNamespace(
        run="echo run",
        setup="",
        envs={"SYNCER_ADDR": "192.0.2.1:29400"},
        secrets={},
        file_mounts={},
    )
    modal_args = _base_sft_args(
        syncer_tls="mtls",
        cluster_prefix="task-secret-check",
        model="m",
        data="d",
        modal_env=[],
        modal_cpu=None,
        modal_memory_mb=None,
        modal_timeout=3600,
    )
    cfg = build_modal_island_config(modal_args, spec, 0, dummy_task, "192.0.2.1:29400")
    assert cfg.envs[SYNCER_TLS_ENV] == "mtls"
    assert cfg.envs[SYNCER_TLS_SERVER_NAME_ENV] == default_syncer_server_name("task-secret-check")
    assert SYNCER_TLS_KEY_PEM_B64_ENV in cfg.envs
    assert cfg.envs[SYNCER_TLS_KEY_PEM_B64_ENV] not in cfg.run_script

    plain_modal_args = _base_sft_args(
        syncer_tls="plain",
        cluster_prefix="task-secret-check",
        model="m",
        data="d",
        modal_env=[],
        modal_cpu=None,
        modal_memory_mb=None,
        modal_timeout=3600,
    )
    plain_cfg = build_modal_island_config(plain_modal_args, spec, 0, dummy_task, "192.0.2.1:29400")
    assert SYNCER_TLS_ENV not in plain_cfg.envs
    assert SYNCER_TLS_KEY_PEM_B64_ENV not in plain_cfg.envs

