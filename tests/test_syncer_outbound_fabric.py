"""Tests for ``--syncer-transport direct|outbound-fabric`` (zero-inbound syncer).

Covers:
1. Default ``direct`` transport remains byte-for-byte unchanged across SFT/RL
   commands, ``ports=``, ``ufw_setup``, ``probe_syncer_ports``, and
   ``fleet_syncer.syncer_listening``.
2. ``outbound-fabric`` forces TLS 1.3 mTLS (rejecting explicit ``plain``),
   validates gateway/service configuration, emits ``--outbound-gateway``,
   ``--outbound-service``, and ``--no-inbound-listener`` without leaking
   secrets, disables compute-side ``ports=`` and ``ufw_setup``, skips external
   TCP port probes, and polls the ``yeto-fabric gateway`` read-only ``/healthz``
   and ``/nodes`` endpoints.
3. End-to-end real-process test: real ``yeto-fabric gateway`` + real
   ``yeto-fabric proxy`` + real zero-inbound ``yeto-syncer`` (started via
   ``LocalSyncer`` with ``0600`` materialized mTLS files) + two real Python
   ``SyncerClient`` instances completing a full multi-island sync protocol
   round-trip with zero inbound ports on the syncer.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import secrets
import socket
import stat
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import pytest

from syncer_build import build_syncer
from yeto import cli
from yeto.fabric_client import build_gateway_cmd
from yeto.fragments import FragmentLayout, build_layout
from yeto.launch import fleet_syncer
from yeto.launch.credentials import SECRET_ENV_NAMES
from yeto.launch.local_syncer import LocalSyncer
from yeto.launch.syncer import (
    ISLAND_HMAC_KEY_ENV,
    SYNCER_OUTBOUND_GATEWAY_ADMIN_ENV,
    SYNCER_OUTBOUND_GATEWAY_ENV,
    SYNCER_OUTBOUND_NODE_ID_ENV,
    SYNCER_OUTBOUND_SERVER_NAME_ENV,
    SYNCER_OUTBOUND_SERVICE_ENV,
    SYNCER_TLS_ENV,
    SYNCER_TRANSPORT_ENV,
    _syncer_envs_and_secrets,
    check_fabric_gateway_syncer_ready,
    clear_syncer_tls_bundles,
    fabric_gateway_probe,
    get_or_create_syncer_tls_bundle,
    make_syncer_task,
    probe_syncer_ports,
    role_syncer_commands,
    syncer_command,
    syncer_needs_ufw,
    syncer_outbound_expected_services,
    syncer_outbound_fabric_enabled,
    syncer_outbound_gateway,
    syncer_outbound_gateway_admin_url,
    syncer_outbound_service,
    syncer_ports,
    syncer_tls_client_envs,
    syncer_tls_client_secrets,
    syncer_tls_enabled,
    syncer_tls_mode,
    syncer_tls_secrets,
    syncer_transport,
)
from yeto.protocol import (
    DTYPE_F32,
    SYNCER_TLS_CA_PEM_B64_ENV,
    SYNCER_TLS_CERT_PEM_B64_ENV,
    SYNCER_TLS_KEY_PEM_B64_ENV,
    SYNCER_TLS_SERVER_NAME_ENV,
    SyncerClient,
)
from yeto.tls_pki import verify_leaf_certificate

REPO_ROOT = Path(__file__).resolve().parents[1]
_PEM_PRIV_MARKER = "-----BEGIN " + "PRIVATE KEY-----"


def _base_sft_args(**overrides) -> SimpleNamespace:
    data = {
        "training_mode": "sft",
        "cluster_prefix": "outfab-sft-run",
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
        "loss_function": "ce",
    }
    data.update(overrides)
    return SimpleNamespace(**data)


def _base_rl_args(**overrides) -> SimpleNamespace:
    data = {
        "training_mode": "rl",
        "cluster_prefix": "outfab-rl-run",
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
        "loss_function": "ce",
    }
    data.update(overrides)
    return SimpleNamespace(**data)


@pytest.fixture(autouse=True)
def _clean_outbound_env(monkeypatch):
    for key in (
        SYNCER_TLS_ENV,
        SYNCER_TRANSPORT_ENV,
        SYNCER_OUTBOUND_GATEWAY_ENV,
        SYNCER_OUTBOUND_GATEWAY_ADMIN_ENV,
        SYNCER_OUTBOUND_SERVICE_ENV,
        SYNCER_OUTBOUND_SERVER_NAME_ENV,
        SYNCER_OUTBOUND_NODE_ID_ENV,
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


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _stop_proc(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def _cargo_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"{Path.home() / '.cargo/bin'}:{env.get('PATH', '')}"
    env.setdefault("CARGO_BUILD_JOBS", "2")
    env.setdefault("TOKIO_WORKER_THREADS", "4")
    return env


def _build_fabric_binary() -> Path:
    for candidate in (
        REPO_ROOT / "syncer/target/debug/yeto-fabric",
        REPO_ROOT / "syncer/target/release/yeto-fabric",
    ):
        if candidate.is_file():
            return candidate
    subprocess.run(
        [
            "cargo",
            "build",
            "--manifest-path",
            str(REPO_ROOT / "syncer/Cargo.toml"),
            "--bin",
            "yeto-fabric",
        ],
        check=True,
        env=_cargo_env(),
    )
    binary = REPO_ROOT / "syncer/target/debug/yeto-fabric"
    assert binary.is_file(), f"expected built yeto-fabric binary at {binary}"
    return binary


@pytest.fixture(scope="module")
def syncer_binary() -> Path:
    return build_syncer()


@pytest.fixture(scope="module")
def fabric_binary() -> Path:
    return _build_fabric_binary()


def _install_fake_sky(monkeypatch):
    """Install a lightweight fake ``sky`` module for task-plan inspection."""

    class FakeResources:
        def __init__(self, **kwargs):
            self.kwargs = dict(kwargs)
            self.ports = kwargs.get("ports")

    class FakeTask:
        def __init__(self, **kwargs):
            self.name = kwargs.get("name")
            self.setup = kwargs.get("setup")
            self.run = kwargs.get("run")
            self.workdir = kwargs.get("workdir")
            self.file_mounts = kwargs.get("file_mounts")
            self.envs = kwargs.get("envs")
            self.secrets = kwargs.get("secrets")
            self.resources = None

        def set_resources(self, res):
            self.resources = res

    fake_sky = SimpleNamespace(Task=FakeTask, Resources=FakeResources)
    monkeypatch.setitem(sys.modules, "sky", fake_sky)
    return fake_sky


def test_default_direct_transport_is_byte_identical(monkeypatch):
    monkeypatch.setenv("YETO_ISLAND_HMAC_KEY", "a" * 64)

    sft_unset = _base_sft_args()
    sft_direct = _base_sft_args(syncer_transport="direct")
    assert syncer_transport(sft_unset) == "direct"
    assert not syncer_outbound_fabric_enabled(sft_unset)
    assert syncer_command(sft_unset, 2) == syncer_command(sft_direct, 2)
    assert "--outbound-" not in syncer_command(sft_unset, 2)
    assert "--no-inbound-listener" not in syncer_command(sft_unset, 2)

    critic_spec = json.dumps({"execution": {"needs_critic": True}})
    rl_unset = _base_rl_args(rl_algorithm_spec_json=critic_spec)
    rl_direct = _base_rl_args(rl_algorithm_spec_json=critic_spec, syncer_transport="direct")
    assert syncer_command(rl_unset, 2) == syncer_command(rl_direct, 2)
    assert role_syncer_commands(rl_unset, 2) == role_syncer_commands(rl_direct, 2)

    # Ports and ufw behavior remain unchanged in direct mode.
    assert syncer_ports(rl_unset) == [29400, 29401]
    assert not syncer_needs_ufw(rl_unset)
    verda_direct = _base_rl_args(syncer_region="verda/fin-01")
    assert syncer_ports(verda_direct) is None
    assert syncer_needs_ufw(verda_direct)

    # probe_syncer_ports keeps the exact 2-arg call signature in direct plain mode.
    seen_calls: list[tuple[str, int]] = []

    def fake_probe(host, port):
        seen_calls.append((host, port))
        return True, f"{host}:{port} reachable"

    probe_syncer_ports(rl_unset, "198.51.100.10", probe=fake_probe)
    assert seen_calls == [("198.51.100.10", 29400), ("198.51.100.10", 29401)]

    # CLI parser accepts --syncer-transport and defaults to direct behavior.
    parser = cli.build_parser()
    ns_default = parser.parse_args(["launch", "--gpu", "aws:1xa10g", "--model", "m", "--data", "d"])
    assert syncer_transport(ns_default) == "direct"
    assert syncer_tls_mode(ns_default) == "plain"
    ns_out = parser.parse_args([
        "launch",
        "--gpu",
        "aws:1xa10g",
        "--model",
        "m",
        "--data",
        "d",
        "--syncer-transport",
        "outbound-fabric",
        "--syncer-outbound-gateway",
        "gw.example.com:8443",
        "--syncer-outbound-gateway-admin",
        "http://127.0.0.1:8444",
        "--syncer-outbound-service",
        "syncer-custom",
        "--syncer-outbound-server-name",
        "gw.example.com",
        "--syncer-outbound-node-id",
        "b300-head",
    ])
    assert syncer_transport(ns_out) == "outbound-fabric"
    assert syncer_tls_mode(ns_out) == "mtls"
    assert syncer_outbound_gateway(ns_out) == "gw.example.com:8443"
    assert syncer_outbound_gateway_admin_url(ns_out) == "http://127.0.0.1:8444"
    assert syncer_outbound_service(ns_out, role="actor") == "syncer-custom"


def test_outbound_fabric_validation_and_mandatory_mtls(monkeypatch):
    # Invalid transport mode is rejected.
    with pytest.raises(ValueError, match="--syncer-transport"):
        syncer_transport(_base_sft_args(syncer_transport="warp"))

    # Explicit plain TLS is refused under outbound-fabric (both CLI arg and env var).
    with pytest.raises(ValueError, match="requires mTLS"):
        syncer_tls_mode(
            _base_rl_args(
                syncer_transport="outbound-fabric",
                syncer_tls="plain",
                syncer_outbound_gateway="127.0.0.1:8443",
            )
        )
    monkeypatch.setenv(SYNCER_TLS_ENV, "plain")
    with pytest.raises(ValueError, match="requires mTLS"):
        syncer_tls_mode(
            _base_rl_args(
                syncer_transport="outbound-fabric",
                syncer_outbound_gateway="127.0.0.1:8443",
            )
        )
    monkeypatch.delenv(SYNCER_TLS_ENV)

    # Unset --syncer-tls is forced to mtls under outbound-fabric.
    auto_mtls = _base_rl_args(
        syncer_transport="outbound-fabric",
        syncer_outbound_gateway="127.0.0.1:8443",
    )
    assert syncer_tls_mode(auto_mtls) == "mtls"
    assert syncer_tls_enabled(auto_mtls)

    # Missing or malformed gateway is rejected.
    with pytest.raises(ValueError, match="--syncer-outbound-gateway"):
        syncer_outbound_gateway(_base_rl_args(syncer_transport="outbound-fabric"))
    with pytest.raises(ValueError, match="host:port"):
        syncer_outbound_gateway(
            _base_rl_args(
                syncer_transport="outbound-fabric",
                syncer_outbound_gateway="no-port-here",
            )
        )
    with pytest.raises(ValueError, match="host:port"):
        syncer_outbound_gateway(
            _base_rl_args(
                syncer_transport="outbound-fabric",
                syncer_outbound_gateway="gw.internal:99999",
            )
        )

    # Providing --syncer-outbound-gateway in direct mode is refused.
    with pytest.raises(ValueError, match="requires --syncer-transport outbound-fabric"):
        syncer_outbound_gateway(
            _base_rl_args(
                syncer_transport="direct",
                syncer_outbound_gateway="127.0.0.1:8443",
            )
        )

    # Env-var configuration works cleanly.
    monkeypatch.setenv(SYNCER_TRANSPORT_ENV, "outbound-fabric")
    monkeypatch.setenv(SYNCER_OUTBOUND_GATEWAY_ENV, "gw.internal:443")
    monkeypatch.setenv(SYNCER_OUTBOUND_GATEWAY_ADMIN_ENV, "127.0.0.1:8444/")
    env_args = _base_sft_args()
    assert syncer_outbound_fabric_enabled(env_args)
    assert syncer_tls_mode(env_args) == "mtls"
    assert syncer_outbound_gateway(env_args) == "gw.internal:443"
    assert syncer_outbound_gateway_admin_url(env_args) == "http://127.0.0.1:8444"


def test_outbound_fabric_zero_inbound_launch_plan_and_secret_redaction(monkeypatch):
    monkeypatch.setenv("YETO_ISLAND_HMAC_KEY", "c" * 64)
    _install_fake_sky(monkeypatch)

    critic_spec = json.dumps({"execution": {"needs_critic": True}})
    args = _base_rl_args(
        cluster_prefix="run-outfab-plan",
        rl_algorithm_spec_json=critic_spec,
        syncer_transport="outbound-fabric",
        syncer_outbound_gateway="gw.example.internal:443",
        syncer_outbound_gateway_admin="http://127.0.0.1:8444",
        syncer_outbound_node_id="own-b300-syncer",
        syncer_outbound_server_name="gw.example.internal",
        syncer_region="us-west-2",
    )

    # Zero inbound ports and no in-VM ufw across all clouds.
    assert syncer_ports(args) is None
    assert not syncer_needs_ufw(args)
    verda_out = _base_rl_args(
        syncer_transport="outbound-fabric",
        syncer_outbound_gateway="gw.example.internal:443",
        syncer_region="verda/fin-01",
    )
    assert syncer_ports(verda_out) is None
    assert not syncer_needs_ufw(verda_out)

    # Commands include mTLS path flags, outbound gateway/service, and --no-inbound-listener.
    role_cmds = role_syncer_commands(args, 2)
    assert "--tls-mode mtls" in role_cmds["actor"]
    assert "--outbound-gateway gw.example.internal:443" in role_cmds["actor"]
    assert "--outbound-service syncer-actor" in role_cmds["actor"]
    assert "--outbound-node-id own-b300-syncer" in role_cmds["actor"]
    assert "--outbound-server-name gw.example.internal" in role_cmds["actor"]
    assert "--no-inbound-listener" in role_cmds["actor"]
    assert "--outbound-service syncer-critic" in role_cmds["critic"]
    assert "--no-inbound-listener" in role_cmds["critic"]
    assert syncer_outbound_expected_services(args) == ["syncer-actor", "syncer-critic"]

    # Secrets travel strictly via secret envs (never plain envs, argv, or CA private key).
    full_cmd = syncer_command(args, 2)
    syncer_sec = syncer_tls_secrets(args)
    assert set(syncer_sec) <= SECRET_ENV_NAMES
    bundle = get_or_create_syncer_tls_bundle(args)
    ca_pem = base64.b64decode(syncer_sec[SYNCER_TLS_CA_PEM_B64_ENV])
    cert_pem = base64.b64decode(syncer_sec[SYNCER_TLS_CERT_PEM_B64_ENV])
    key_pem = base64.b64decode(syncer_sec[SYNCER_TLS_KEY_PEM_B64_ENV])
    assert key_pem != bundle._ca._ca_key_pem
    ident = verify_leaf_certificate(
        cert_pem,
        ca_pem,
        expected_run_id="run-outfab-plan",
        expected_role="syncer",
        expected_member_id="own-b300-syncer",
    )
    assert ident.member_id == "own-b300-syncer"
    assert _PEM_PRIV_MARKER not in full_cmd
    for val in syncer_sec.values():
        assert val not in full_cmd

    plain_envs, task_secrets = _syncer_envs_and_secrets(args, {"YETO_RUN_GROUP": "run-outfab-plan"})
    assert plain_envs == {"YETO_RUN_GROUP": "run-outfab-plan"}
    assert task_secrets is not None and set(syncer_sec) <= set(task_secrets)

    # Outer fabric mTLS handles transport encryption; islands do not receive inner-TLS envs.
    assert syncer_tls_client_envs(args) == {}
    assert syncer_tls_client_secrets(args, role="learner", member_id=0) == {}

    # SFT mode defaults outbound service to 'syncer' and emits --no-inbound-listener.
    sft_out = _base_sft_args(
        cluster_prefix="run-outfab-sft",
        syncer_transport="outbound-fabric",
        syncer_outbound_gateway="gw.example.internal:443",
    )
    sft_cmd = syncer_command(sft_out, 2)
    assert "--tls-mode mtls" in sft_cmd
    assert "--outbound-gateway gw.example.internal:443" in sft_cmd
    assert "--outbound-service syncer" in sft_cmd
    assert "--no-inbound-listener" in sft_cmd
    assert _PEM_PRIV_MARKER not in sft_cmd
    assert syncer_outbound_expected_services(sft_out) == ["syncer"]

    # make_syncer_task (cross-build path) opens zero ports and adds zero ufw rules.
    monkeypatch.setattr("platform.system", lambda: "Darwin")
    monkeypatch.setattr("platform.machine", lambda: "arm64")
    task = make_syncer_task(args, 2)
    assert task.resources.ports is None
    assert "ufw" not in (task.setup or "")
    assert "--no-inbound-listener" in (task.run or "")
    assert "--outbound-gateway gw.example.internal:443" in (task.run or "")
    assert task.secrets is not None and set(syncer_sec) <= set(task.secrets)
    assert _PEM_PRIV_MARKER not in (task.run or "")
    assert _PEM_PRIV_MARKER not in (task.setup or "")

    # make_syncer_task (same-arch Linux x86_64 path) also opens zero ports and skips ufw.
    monkeypatch.setattr("platform.system", lambda: "Linux")
    monkeypatch.setattr("platform.machine", lambda: "x86_64")
    monkeypatch.setattr("yeto.launch.syncer.build_syncer_binary", lambda: Path("/tmp/yeto-syncer"))
    linux_task = make_syncer_task(args, 2)
    assert linux_task.resources.ports is None
    assert "ufw" not in (linux_task.setup or "")
    assert "--no-inbound-listener" in (linux_task.run or "")
    assert linux_task.secrets is not None and set(syncer_sec) <= set(linux_task.secrets)

    # _make_head_task also opens zero ports and skips ufw_setup.
    monkeypatch.setattr("yeto.launcher.head_cloud_credentials", lambda _clouds: ({}, {}))
    monkeypatch.setattr("yeto.launcher.fleet_clouds", lambda _args: set())
    head_task = cli._make_head_task(args, {})
    assert head_task.resources.ports is None
    assert "ufw" not in (head_task.setup or "")


def test_outbound_fabric_skips_inbound_probes_and_polls_gateway_healthz(monkeypatch):
    critic_spec = json.dumps({"execution": {"needs_critic": True}})
    args = _base_rl_args(
        cluster_prefix="run-probe-gw",
        rl_algorithm_spec_json=critic_spec,
        syncer_transport="outbound-fabric",
        syncer_outbound_gateway="gw.internal:8443",
        syncer_outbound_gateway_admin="http://127.0.0.1:18444",
    )

    def forbidden_tcp_probe(*_a, **_kw):
        raise AssertionError("inbound TCP probe must never be called in outbound-fabric mode")

    # Simulate progressive gateway readiness across /healthz and /nodes.
    stage = {"n": 0}
    seen_urls: list[str] = []

    def fake_fetch(url: str, *, timeout: float = 5.0):
        seen_urls.append(url)
        if url.endswith("/healthz"):
            stage["n"] += 1
            if stage["n"] == 1:
                return 503, {"status": "draining", "draining": True, "nodes_online": 0}
            if stage["n"] == 2:
                return 200, {"status": "ok", "draining": False, "nodes_online": 0}
            return 200, {"status": "ok", "draining": False, "nodes_online": 1}
        assert url.endswith("/nodes")
        if stage["n"] == 3:
            return 200, {
                "nodes": [
                    {
                        "node_id": "actor",
                        "control_healthy_conns": 1,
                        "bulk_healthy_conns": 2,
                        "services": ["syncer-actor"],
                    }
                ]
            }
        return 200, {
            "nodes": [
                {
                    "node_id": "actor",
                    "control_healthy_conns": 1,
                    "bulk_healthy_conns": 2,
                    "services": ["syncer-actor", "syncer-critic"],
                }
            ]
        }

    ok, detail = fabric_gateway_probe(
        "http://127.0.0.1:18444",
        services=["syncer-actor", "syncer-critic"],
        attempts=5,
        delay=0.0,
        fetch=fake_fetch,
        sleep=lambda _s: None,
    )
    assert ok, detail
    assert "attempt 4" in detail
    assert any(u.endswith("/healthz") for u in seen_urls)
    assert any(u.endswith("/nodes") for u in seen_urls)

    # probe_syncer_ports skips TCP probe and delegates to gateway_probe.
    gw_calls: list[tuple[str, list[str], str | None]] = []

    def recording_gw_probe(admin_url, *, services, node_id=None):
        gw_calls.append((admin_url, list(services), node_id))
        return True, f"fabric gateway {admin_url} ready"

    details = probe_syncer_ports(
        args,
        "198.51.100.77",
        probe=forbidden_tcp_probe,
        gateway_probe=recording_gw_probe,
    )
    assert gw_calls == [("http://127.0.0.1:18444", ["syncer-actor", "syncer-critic"], None)]
    assert len(details) == 1 and "ready" in details[0]

    # Gateway failure raises RuntimeError before any island starts.
    with pytest.raises(RuntimeError, match="not registered on gateway"):
        probe_syncer_ports(
            args,
            "198.51.100.77",
            probe=forbidden_tcp_probe,
            gateway_probe=lambda admin_url, *, services, node_id=None: (False, "missing service"),
        )

    # Without admin URL, inbound port probing is still skipped cleanly.
    no_admin_args = _base_rl_args(
        syncer_transport="outbound-fabric",
        syncer_outbound_gateway="gw.internal:8443",
    )
    skipped = probe_syncer_ports(no_admin_args, "198.51.100.77", probe=forbidden_tcp_probe)
    assert skipped and "skipped inbound port probe" in skipped[0]

    # fleet_syncer.syncer_listening / wait_listening poll the gateway instead of 127.0.0.1 or ssh.
    def forbidden_ssh(*_a, **_kw):
        raise AssertionError("ssh inbound port check must never run in outbound-fabric mode")

    poll_state = {"calls": 0}

    def gw_check(admin_url, *, services, node_id=None):
        poll_state["calls"] += 1
        assert admin_url == "http://127.0.0.1:18444"
        assert list(services) == ["syncer-actor", "syncer-critic"]
        return (poll_state["calls"] >= 2, "ok" if poll_state["calls"] >= 2 else "waiting")

    never = fleet_syncer.wait_listening(
        lambda: fleet_syncer.syncer_listening(
            args,
            head_mode=True,
            syncer_cluster=None,
            run=forbidden_ssh,
            gateway_check=gw_check,
        ),
        lambda: None,
        where="gw.internal:8443",
        timeout_s=10.0,
        poll_s=0.0,
        sleep=lambda _s: None,
    )
    assert never is None
    assert poll_state["calls"] == 2

    # Without admin URL on a remote cluster, job logs with outbound startup marker suffice.
    fake_ops = SimpleNamespace(
        job_log_lines=lambda _c, _j: [
            "2026-12-09 INFO syncer outbound-only mode started (no inbound listener)"
        ]
    )
    assert (
        fleet_syncer.syncer_listening(
            no_admin_args,
            head_mode=False,
            syncer_cluster="syncer-vm",
            syncer_job=1,
            ops=fake_ops,
            run=forbidden_ssh,
        )
        is True
    )


def _small_layout(num_fragments: int = 2, params_per_frag: int = 128) -> FragmentLayout:
    specs = [(f"layer.{i}.weight", params_per_frag) for i in range(num_fragments)]
    return build_layout(specs, num_fragments)


def _wait_initial_cut(client: SyncerClient, num_fragments: int, timeout: float = 15.0) -> dict[int, int]:
    versions: dict[int, int] = {}
    deadline = time.monotonic() + timeout
    while len(versions) < num_fragments:
        client.check_health()
        for bcast in client.drain_updates():
            versions[bcast.fragment_id] = bcast.version
        if len(versions) >= num_fragments:
            break
        assert time.monotonic() < deadline, f"timed out waiting for initial cut: {versions}"
        time.sleep(0.01)
    client.mark_initial_cut_received()
    return versions


def test_outbound_fabric_real_gateway_syncer_and_python_clients_e2e(
    syncer_binary: Path,
    fabric_binary: Path,
    tmp_path: Path,
    monkeypatch,
):
    """Real end-to-end zero-inbound syncer through real ``yeto-fabric gateway`` + ``proxy``."""
    hmac_key = f"outfab-hmac-{secrets.token_hex(8)}"
    monkeypatch.setenv("YETO_ISLAND_HMAC_KEY", hmac_key)

    run_id = "run-outfab-e2e"
    gw_port = _free_tcp_port()
    admin_port = _free_tcp_port()
    static_fwd_port = _free_tcp_port()
    proxy_port = _free_tcp_port()
    unused_syncer_port = _free_tcp_port()

    # Keep the Unix socket path short for macOS sun_path length limits.
    short_dir = Path(tempfile.mkdtemp(prefix="yf-out-"))
    bridge_unix = short_dir / "gw.sock"
    tls_syncer_dir = tmp_path / "syncer-tls"
    tls_gw_dir = tmp_path / "gw-tls"
    admin_url = f"http://127.0.0.1:{admin_port}"

    args = _base_rl_args(
        cluster_prefix=run_id,
        quorum=2,
        grace_ms=50,
        grace_gamma=0.8,
        grace_tau=2.0,
        pipeline=1,
        sync_interval_steps=0.0,
        total_steps=2,
        rl_total_fragment_steps=2,
        syncer_transport="outbound-fabric",
        syncer_outbound_gateway=f"127.0.0.1:{gw_port}",
        syncer_outbound_gateway_admin=admin_url,
        syncer_outbound_service="syncer-actor",
        syncer_tls_dir=str(tls_syncer_dir),
    )

    bundle = get_or_create_syncer_tls_bundle(args)
    gw_written = bundle.gateway_material("gw-e2e").write_files(
        tls_gw_dir,
        ca_filename="ca.crt",
        cert_filename="gw.crt",
        key_filename="gw.key",
    )

    gw_log_path = tmp_path / "gateway.log"
    proxy_log_path = tmp_path / "proxy.log"
    gw_log = open(gw_log_path, "w", encoding="utf-8")
    proxy_log = open(proxy_log_path, "w", encoding="utf-8")
    gw_proc: subprocess.Popen | None = None
    proxy_proc: subprocess.Popen | None = None
    local_syncer: LocalSyncer | None = None
    clients: list[SyncerClient] = []

    try:
        gw_cmd = build_gateway_cmd(
            fabric_binary,
            listen=f"127.0.0.1:{gw_port}",
            tls_ca=gw_written.ca_path,
            tls_cert=gw_written.cert_path,
            tls_key=gw_written.key_path,
            run_id=run_id,
            bridge_unix=bridge_unix,
            admin_listen=f"127.0.0.1:{admin_port}",
            forwards=[f"127.0.0.1:{static_fwd_port}=actor/syncer-actor:bulk"],
        )
        gw_proc = subprocess.Popen(gw_cmd, stdout=gw_log, stderr=subprocess.STDOUT)

        # Wait for the gateway admin HTTP endpoint to come up.
        gw_deadline = time.monotonic() + 10.0
        while True:
            ok, detail = check_fabric_gateway_syncer_ready(
                admin_url,
                services=["syncer-actor"],
                timeout=1.0,
            )
            assert not ok, f"syncer should not be registered yet: {detail}"
            if "0 online nodes" in detail:
                break
            assert gw_proc.poll() is None, f"gateway exited early:\n{gw_log_path.read_text()}"
            assert time.monotonic() < gw_deadline, f"gateway /healthz not up: {detail}"
            time.sleep(0.05)

        # Start LocalSyncer using the launcher's exact outbound-fabric command & 0600 secrets.
        home_dir = tmp_path / "syncer-home"
        home_dir.mkdir(parents=True, exist_ok=True)
        syncer_env = {
            **_cargo_env(),
            "HOME": str(home_dir),
            ISLAND_HMAC_KEY_ENV: hmac_key,
            **syncer_tls_secrets(args),
        }
        local_syncer = LocalSyncer(
            args,
            num_learners=2,
            binary=str(syncer_binary),
            log_file=str(tmp_path / "syncer.log"),
            env=syncer_env,
            home=str(home_dir),
        )
        assert "--no-inbound-listener" in local_syncer.command
        assert f"--outbound-gateway 127.0.0.1:{gw_port}" in local_syncer.command
        assert "--outbound-service syncer-actor" in local_syncer.command
        assert local_syncer.tls_files is not None
        assert stat.S_IMODE(os.stat(local_syncer.tls_files.key_path).st_mode) == 0o600
        # Secret base64 envs were stripped before spawning the subprocess.
        assert SYNCER_TLS_KEY_PEM_B64_ENV not in (local_syncer.env or {})

        # Patch the unused --port so we can independently assert zero inbound bind on it.
        local_syncer.command = local_syncer.command.replace(
            "--port 29400", f"--port {unused_syncer_port}"
        )
        local_syncer.start()

        # 1. Verify readiness via launcher's probe_syncer_ports (skipping any inbound TCP probe)
        #    and fleet_syncer.syncer_listening against the real gateway /healthz + /nodes.
        def forbidden_tcp_probe(*_a, **_kw):
            raise AssertionError("inbound TCP probe must not run in outbound-fabric mode")

        probe_details = probe_syncer_ports(
            args,
            "127.0.0.1",
            probe=forbidden_tcp_probe,
            gateway_probe=lambda url, *, services, node_id=None: fabric_gateway_probe(
                url,
                services=services,
                node_id=node_id,
                attempts=60,
                delay=0.1,
                timeout=2.0,
            ),
        )
        assert probe_details and "syncer-actor" in probe_details[0]

        assert (
            fleet_syncer.syncer_listening(
                args,
                head_mode=True,
                syncer_cluster=None,
            )
            is True
        )

        # Confirm the syncer actually bound ZERO inbound TCP ports.
        syncer_log_text = (tmp_path / "syncer.log").read_text(encoding="utf-8", errors="replace")
        assert "syncer outbound-only mode started (no inbound listener)" in syncer_log_text
        assert "syncer listening port=" not in syncer_log_text
        with pytest.raises(OSError):
            socket.create_connection(("127.0.0.1", unused_syncer_port), timeout=0.5).close()

        # 2. Launch a real `yeto-fabric proxy --listen` for Learner 1 alongside the gateway's
        #    static TCP forward for Learner 0.
        proxy_cmd = [
            str(fabric_binary),
            "proxy",
            "--bridge-unix",
            str(bridge_unix),
            "--node-id",
            "actor",
            "--service",
            "syncer-actor",
            "--class",
            "bulk",
            "--listen",
            f"127.0.0.1:{proxy_port}",
        ]
        proxy_proc = subprocess.Popen(proxy_cmd, stdout=proxy_log, stderr=subprocess.STDOUT)
        proxy_deadline = time.monotonic() + 5.0
        while True:
            try:
                with socket.create_connection(("127.0.0.1", proxy_port), timeout=0.2):
                    break
            except OSError:
                assert proxy_proc.poll() is None, f"proxy exited:\n{proxy_log_path.read_text()}"
                assert time.monotonic() < proxy_deadline, "proxy listener did not bind in time"
                time.sleep(0.05)

        # 3. Connect two real Python SyncerClient instances (zero inbound ports on syncer).
        layout = _small_layout(num_fragments=2, params_per_frag=128)
        hmac_bytes = hmac_key.encode("ascii")
        learner0 = SyncerClient(
            ("127.0.0.1", static_fwd_port),
            learner_id=0,
            layout=layout,
            dtype=DTYPE_F32,
            num_streams=2,
            connect_timeout=15.0,
            hmac_key=hmac_bytes,
            tls_config=None,
        )
        learner1 = SyncerClient(
            ("127.0.0.1", proxy_port),
            learner_id=1,
            layout=layout,
            dtype=DTYPE_F32,
            num_streams=2,
            connect_timeout=15.0,
            hmac_key=hmac_bytes,
            tls_config=None,
        )
        clients.extend([learner0, learner1])
        learner0.start()
        learner1.start()

        for fid in range(layout.num_fragments):
            init_arr = np.full(layout.fragments[fid].numel, float(fid + 1), dtype=np.float32)
            learner0.send_init(fid, init_arr.tobytes())

        v0 = _wait_initial_cut(learner0, layout.num_fragments)
        v1 = _wait_initial_cut(learner1, layout.num_fragments)
        versions_by_learner = {0: v0, 1: v1}
        pushed_by_learner = {0: 0, 1: 0}

        deadline = time.monotonic() + 25.0
        while not (learner0._final_manifest is not None and learner1._final_manifest is not None):
            for lid, client in ((0, learner0), (1, learner1)):
                client.check_health()
                for req in client.drain_pulls():
                    delta = np.full(
                        layout.fragments[req.fragment_id].numel,
                        0.1 * (lid + 1),
                        dtype=np.float32,
                    )
                    pushed_by_learner[lid] += 1
                    client.push_fragment(
                        req.fragment_id,
                        req.global_step,
                        req.round_attempt,
                        versions_by_learner[lid][req.fragment_id],
                        pushed_by_learner[lid],
                        1,
                        32,
                        delta.tobytes(),
                    )
                for bcast in client.drain_updates():
                    versions_by_learner[lid][bcast.fragment_id] = bcast.version
            assert time.monotonic() < deadline, (
                f"timed out completing outbound-fabric syncer run: "
                f"versions={versions_by_learner} pushed={pushed_by_learner}\n"
                f"syncer log:\n{(tmp_path / 'syncer.log').read_text(errors='replace')}"
            )
            time.sleep(0.01)

        m0, frags0 = learner0.wait_for_final_fragments(timeout=15.0)
        m1, frags1 = learner1.wait_for_final_fragments(timeout=15.0)
        assert m0.global_step == 2 and m1.global_step == 2
        assert len(frags0) == layout.num_fragments and len(frags1) == layout.num_fragments
        learner0.acknowledge_finalization(m0, timeout=15.0)
        learner1.acknowledge_finalization(m1, timeout=15.0)

        assert pushed_by_learner[0] >= 2
        assert pushed_by_learner[1] >= 2
        assert max(versions_by_learner[0].values()) >= 1
        assert max(versions_by_learner[1].values()) >= 1

        # Wait for yeto-syncer to complete cleanly with exit code 0.
        assert local_syncer.proc is not None
        rc = local_syncer.proc.wait(timeout=15.0)
        assert rc == 0, (
            f"expected zero-inbound syncer exit 0, got {rc}\n"
            f"syncer log:\n{(tmp_path / 'syncer.log').read_text(errors='replace')}"
        )
    finally:
        for client in clients:
            try:
                client.close()
            except Exception:
                pass
        if local_syncer is not None:
            local_syncer.stop()
        _stop_proc(proxy_proc)
        _stop_proc(gw_proc)
        gw_log.close()
        proxy_log.close()
        try:
            bridge_unix.unlink(missing_ok=True)
            short_dir.rmdir()
        except OSError:
            pass
