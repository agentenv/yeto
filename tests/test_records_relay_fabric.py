"""Tests for ``records_relay.backend`` and ``tunnel.backend`` (``"ssh" | "fabric"``).

Verifies:
- ``agentic.setup.records_relay`` with ``backend="fabric"`` routes AgentENV and
  boat callbacks via unprivileged ``yeto-fabric`` without modifying
  ``sshd_config.d``, ``authorized_keys``, or ``iptables``.
- ``agentic.setup.tunnel`` with ``backend="fabric"`` runs ``yeto-fabric agent``
  for ``remote-docker`` sandboxes while keeping ``records_secret`` mandatory.
- ``RecordsCallbackPolicy`` and ``FabricRecordsIngressProxy`` enforce source
  CIDR filtering, constant-time URL path-secret validation, and Pre-Dispatch
  ``503`` + ``X-Yeto-Non-Delivery: 1`` propagation.
- ``YETO_FABRIC_BACKEND=legacy`` immediately forces one-variable rollback to
  SSH across both ``records_relay`` and ``tunnel`` with explicit mode logs.
- Application-layer local proxies (``gate_relay.py``, ``relay_trainer.py``)
  remain strictly decoupled from ``yeto-fabric``.
"""

from __future__ import annotations

import ast
import json
import logging
import os
import socket
import subprocess
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.test_agentenv_run_up import _spec as _agentenv_spec
from tests.test_agentic_records_relay import RELAY, _keys, fake_keygen
from tests.test_agentic_setup import FakeNode, _node, _spec as _docker_spec
from yeto.fabric_backend import FABRIC_BACKEND_ENV
from yeto.fabric_client import FabricNonDeliveryError, FabricStream
from yeto.launch import agentic_setup as su
from yeto.launch.nc import records_relay as rr

REPO_ROOT = Path(__file__).resolve().parents[1]


def _tls_files(tmp_path: Path) -> dict[str, dict[str, str]]:
    ca = tmp_path / "fabric-ca.pem"
    cert = tmp_path / "fabric-node.crt"
    key = tmp_path / "fabric-node.key"
    ca.write_text("FAKE-CA-DATA\n")
    cert.write_text("FAKE-CERT-DATA\n")
    key.write_text("SECRET-FABRIC-NODE-KEY\n")
    ca.chmod(0o644)
    cert.chmod(0o644)
    key.chmod(0o600)
    return {
        "tls_ca": {"path": str(ca)},
        "tls_cert": {"path": str(cert)},
        "tls_key": {"path": str(key)},
    }


def _fabric_agentenv_spec(
    tmp_path: Path,
    *,
    sampler_id: str = "k31-1",
    include_ssh_fallback: bool = False,
    provider: str = "agentenv",
    **relay_extra,
) -> dict:
    spec = _agentenv_spec(tmp_path)
    setup = spec["agentic"]["setup"]
    del setup["records_proxy"]
    if provider == "boat":
        setup["provider"] = "boat"
        spec["agentic"]["task_defaults"]["provider"] = "boat"
        del setup["agentenv"]
        boat_key = tmp_path / "boat.token"
        boat_key.write_text("fake-boat-token\n")
        boat_key.chmod(0o600)
        setup["boat"] = {"api_key": {"path": str(boat_key)}}
    relay = {
        "backend": "fabric",
        "host": RELAY,
        "gateway": f"{RELAY}:8443",
        "listen_port": "18281-18283",
        "allow_cidrs": ["198.51.100.7/32", "203.0.113.0/28"],
        "public_scheme": "https",
        **_tls_files(tmp_path),
        **relay_extra,
    }
    if include_ssh_fallback:
        relay["key"] = {"path": _keys(tmp_path)}
    setup["records_relay"] = relay
    spec["sampler_id"] = sampler_id
    return spec


def _fabric_docker_spec(tmp_path: Path, *, include_ssh_fallback: bool = False, **tunnel_extra) -> dict:
    spec = _docker_spec(tmp_path)
    setup = spec["agentic"]["setup"]
    tn = dict(setup["tunnel"])
    tn.update({
        "backend": "fabric",
        "gateway": "sandbox.example.org:8443",
        **_tls_files(tmp_path),
        **tunnel_extra,
    })
    if not include_ssh_fallback:
        tn.pop("key", None)
    setup["tunnel"] = tn
    return spec


# -- records_relay (AgentENV & boat) -------------------------------------------


@pytest.mark.parametrize("provider", ["agentenv", "boat"])
def test_records_relay_fabric_parse_dry_run_and_unprivileged_script(tmp_path, provider):
    spec = _fabric_agentenv_spec(tmp_path, provider=provider)
    setup = su.parse(spec, environ={})
    assert setup is not None
    relay = setup.relay
    assert relay is not None and relay.is_fabric
    assert relay.listen_port == 18282
    assert relay.target_port == 18080
    assert relay.public_base == f"https://{RELAY}:18282"
    assert su.local_problems(setup, environ={}) == []

    lines, problems = su.dry_run_report(spec, environ={})
    text = "\n".join(lines)
    assert problems == []
    assert "backend=fabric" in text
    assert "no sshd_config.d or iptables changes" in text
    assert "SECRET-FABRIC-NODE-KEY" not in text

    # Relay-host plan and script do not touch sshd_config.d, authorized_keys, iptables, or sudo.
    section = rr.load_section(spec, base_dir=tmp_path, environ={})
    p = rr.plan(section, shards=2, label="k31", environ={})
    assert p.is_fabric and p.grants == () and len(p.fabric_routes) == 2
    assert p.ports == (18281, 18282)

    desc = "\n".join(rr.describe(p, ssh_target=f"relay@{RELAY}"))
    assert "backend=fabric" in desc
    assert "none to sshd_config.d, authorized_keys, or iptables" in desc

    bash_script = rr.script(p)
    assert "sshd_config.d" not in bash_script
    assert "authorized_keys" not in bash_script
    assert "iptables" not in bash_script
    assert "sudo" not in bash_script
    assert "yeto-fabric" in bash_script

    # Execute the unprivileged script locally twice to verify idempotency.
    fake_home = tmp_path / "relay-home"
    fake_home.mkdir()
    run_env = {**os.environ, "HOME": str(fake_home)}
    first = subprocess.run(["bash", "-s"], input=bash_script, text=True, capture_output=True, env=run_env, check=True)
    assert f"{rr.RESULT} policy changed" in first.stdout
    assert f"{rr.RESULT} gateway changed" in first.stdout

    policy_path = fake_home / ".yeto" / "records-relay" / "k31" / "policy.json"
    policy = json.loads(policy_path.read_text())
    assert policy["backend"] == "fabric"
    assert policy["path_secret_required"] is True
    assert policy["allow_cidrs"] == ["198.51.100.7/32", "203.0.113.0/28"]
    assert len(policy["forwards"]) == 2

    second = subprocess.run(["bash", "-s"], input=bash_script, text=True, capture_output=True, env=run_env, check=True)
    assert f"{rr.RESULT} policy ok" in second.stdout
    assert f"{rr.RESULT} gateway ok" in second.stdout


def test_records_relay_fabric_node_provisioner(tmp_path):
    spec = _fabric_agentenv_spec(tmp_path)
    setup = su.parse(spec, environ={})
    assert setup is not None

    class SimpleFabricNode:
        alias = "nc-node"
        image = "vllm:latest"
        nvme = "/mnt/nvme"
        yeto_dir = "/tmp/yeto"
        python = "/usr/bin/python3"
        user = "yeto"

        def __init__(self):
            self.files: dict[str, tuple[str, str]] = {}
            self.commands: list[str] = []

        def put(self, text: str, remote: str, *, mode: str = "600") -> bool:
            self.files[remote] = (mode, text)
            return True

        def sh(self, command: str, *, timeout: float = 600, input: str | None = None):
            self.commands.append(command)
            if "YETO_INIT" in command:
                return SimpleNamespace(returncode=0, stdout="YETO_INIT systemd\n", stderr="")
            if "systemctl is-active" in command:
                return SimpleNamespace(returncode=0, stdout="inactive\n", stderr="")
            if "/healthz" in command:
                return SimpleNamespace(returncode=0, stdout='{"status":"ok"}', stderr="")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

    node = SimpleFabricNode()
    now = [0.0]
    prov = su.Provisioner(
        setup,
        node,
        environ={},
        clock=lambda: now[0],
        sleep=lambda s: now.__setitem__(0, now[0] + s),
    )
    prov.records_relay()
    assert prov.report["records_relay"] == "changed"
    assert node.files[f"{prov.relay_dir}/tls/node.key"][0] == "600"
    assert su.RELAY_FABRIC_UNIT_PATH in node.files
    assert "yeto-fabric" in node.files[su.RELAY_FABRIC_UNIT_PATH][1]
    assert su.RELAY_UNIT_PATH not in node.files


# -- remote-docker sandbox tunnel ----------------------------------------------


def test_remote_docker_tunnel_fabric_backend(tmp_path):
    spec = _fabric_docker_spec(tmp_path)
    setup = su.parse(spec, environ={})
    assert setup is not None and setup.tunnel is not None
    assert setup.tunnel.is_fabric
    assert su.local_problems(setup, environ={}) == []

    lines, problems = su.dry_run_report(spec, environ={})
    text = "\n".join(lines)
    assert problems == []
    assert "tunnel: backend=fabric" in text
    assert "records-proxy=127.0.0.1:18080:bulk" in text

    node = _node(FakeNode())
    argv = su.tunnel_run_argv(setup, node)
    assert "yeto.tunnel-backend=fabric" in argv
    assert "--service" in argv
    assert "records-proxy=127.0.0.1:18080:bulk" in argv
    assert "ssh" not in argv

    # Missing records_secret is still refused even in fabric mode.
    no_secret = _fabric_docker_spec(tmp_path)
    del no_secret["agentic"]["setup"]["records_secret"]
    with pytest.raises(ValueError, match="records_secret"):
        su.parse(no_secret, environ={})


# -- Path secret & CIDR filtering over FabricRecordsIngressProxy ---------------


def test_callback_policy_cidr_and_path_secret_validation():
    policy = rr.RecordsCallbackPolicy(
        allow_cidrs=("198.51.100.7/32", "203.0.113.0/28", "2001:db8::/32"),
        path_secret="super-secret-path-token-1234",
    )

    assert policy.authorize("198.51.100.7", "/super-secret-path-token-1234/v1/chat/completions") == (True, 200, "ok")
    assert policy.authorize("::ffff:198.51.100.7", "/super-secret-path-token-1234/v1/responses") == (True, 200, "ok")
    assert policy.authorize("203.0.113.10", "/super-secret-path-token-1234/t1/v1/chat") == (True, 200, "ok")
    assert policy.authorize("2001:db8::42", "/super-secret-path-token-1234/v1/chat") == (True, 200, "ok")

    # Wrong CIDR rejected.
    ok, code, reason = policy.authorize("192.0.2.5", "/super-secret-path-token-1234/v1/chat")
    assert (ok, code) == (False, 403) and "allow_cidrs" in reason

    # Wrong or missing path secret rejected without echoing the secret.
    ok2, code2, reason2 = policy.authorize("198.51.100.7", "/wrong-secret/v1/chat")
    assert (ok2, code2) == (False, 403) and "path secret" in reason2
    assert "super-secret-path-token-1234" not in reason2
    ok3, code3, _ = policy.authorize("198.51.100.7", "/")
    assert (ok3, code3) == (False, 403)


def test_fabric_records_ingress_proxy_enforces_cidr_secret_and_non_delivery():
    received_paths: list[str] = []

    class FakeRecordsProxyHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            received_paths.append(self.path)
            resp = json.dumps({"echo": body.decode("utf-8"), "path": self.path}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(resp)

    backend = ThreadingHTTPServer(("127.0.0.1", 0), FakeRecordsProxyHandler)
    backend_port = backend.server_address[1]
    backend_thread = threading.Thread(target=backend.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    backend_thread.start()

    fail_non_delivery = [False]

    def open_stream(node_id, service, *, channel_class="bulk", metadata=None, timeout_s=30.0):
        if fail_non_delivery[0]:
            raise FabricNonDeliveryError(f"node {node_id} disconnected")
        sock = socket.create_connection(("127.0.0.1", backend_port), timeout=timeout_s)
        return FabricStream(sock, node_id=node_id, service=service, channel_class=channel_class, metadata=metadata)

    secret = "records-secret-value-0123456789"
    try:
        # 1. Allowed loopback CIDR + path secret.
        policy = rr.RecordsCallbackPolicy(allow_cidrs=("127.0.0.0/8",), path_secret=secret)
        with rr.FabricRecordsIngressProxy(
            policy=policy, node_id="k31-1", stream_opener=open_stream
        ) as ingress:
            # Valid request passes through to RecordsProxy.
            req = urllib.request.Request(
                f"{ingress.base_url}/{secret}/traj-1/v1/chat/completions",
                data=b"hello-model",
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                assert resp.status == 200
                payload = json.loads(resp.read().decode("utf-8"))
                assert payload["echo"] == "hello-model"
                assert payload["path"].startswith(f"/{secret}/")
            assert ingress.forwarded == 1

            # Wrong secret gets 403 and never touches RecordsProxy.
            bad_req = urllib.request.Request(
                f"{ingress.base_url}/wrong-token/traj-1/v1/chat/completions",
                data=b"nope",
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(bad_req, timeout=5.0)
            assert exc_info.value.code == 403
            assert ingress.rejected_secret == 1
            assert ingress.forwarded == 1

            # Pre-Dispatch NonDelivery surfaces as 503 with X-Yeto-Non-Delivery: 1.
            fail_non_delivery[0] = True
            nd_req = urllib.request.Request(
                f"{ingress.base_url}/{secret}/traj-2/v1/chat/completions",
                data=b"retryable",
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as nd_exc:
                urllib.request.urlopen(nd_req, timeout=5.0)
            assert nd_exc.value.code == 503
            assert nd_exc.value.headers.get("X-Yeto-Non-Delivery") == "1"

        # 2. Disallowed CIDR rejects before opening any stream.
        fail_non_delivery[0] = False
        deny_policy = rr.RecordsCallbackPolicy(allow_cidrs=("203.0.113.0/24",), path_secret=secret)
        with rr.FabricRecordsIngressProxy(
            policy=deny_policy, node_id="k31-1", stream_opener=open_stream
        ) as ingress_denied:
            req = urllib.request.Request(
                f"{ingress_denied.base_url}/{secret}/traj-3/v1/chat/completions",
                data=b"blocked",
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as cidr_exc:
                urllib.request.urlopen(req, timeout=5.0)
            assert cidr_exc.value.code == 403
            assert ingress_denied.rejected_cidr == 1
            assert ingress_denied.forwarded == 0
    finally:
        backend.shutdown()
        backend.server_close()
        backend_thread.join(timeout=5.0)

    assert len(received_paths) == 1


# -- One-variable global rollback (YETO_FABRIC_BACKEND=legacy) -----------------


def test_global_fallback_reverts_records_relay_and_sandbox_tunnel_to_ssh(tmp_path, caplog):
    env = {FABRIC_BACKEND_ENV: "legacy"}

    # 1. records_relay falls back to SSH (sshd + authorized_keys + iptables) with explicit log.
    ae_spec = _fabric_agentenv_spec(tmp_path, include_ssh_fallback=True)
    with caplog.at_level(logging.WARNING, logger="yeto.fabric_backend"):
        setup = su.parse(ae_spec, environ=env)
        section = rr.load_section(ae_spec, base_dir=tmp_path, environ=env)
    assert setup is not None and setup.relay is not None and not setup.relay.is_fabric
    assert not section.is_fabric
    p = rr.plan(section, shards=2, label="k31", environ=env, run=fake_keygen)
    assert not p.is_fabric and len(p.grants) == 2
    assert "sshd_config.d" in rr.script(p)
    assert "YETO-RECORDS-RELAY" in rr.script(p)
    assert any("forced fallback by YETO_FABRIC_BACKEND=legacy" in r.message for r in caplog.records)

    # 2. remote-docker tunnel falls back to SSH with explicit log.
    caplog.clear()
    dk_spec = _fabric_docker_spec(tmp_path, include_ssh_fallback=True)
    with caplog.at_level(logging.WARNING, logger="yeto.fabric_backend"):
        dk_setup = su.parse(dk_spec, environ=env)
    assert dk_setup is not None and dk_setup.tunnel is not None and not dk_setup.tunnel.is_fabric
    assert any("forced fallback by YETO_FABRIC_BACKEND=legacy" in r.message for r in caplog.records)
    argv = su.tunnel_run_argv(dk_setup, _node(FakeNode()))
    assert "ssh" in argv


# -- Application-layer boundary preservation -----------------------------------


def test_application_layer_relays_remain_decoupled_from_fabric():
    """``gate_relay.py`` and ``relay_trainer.py`` must stay untouched by fabric transport."""
    for rel in (
        "yeto/rl/harness/gateway/gate_relay.py",
        "yeto/rl/adapters/verl/relay_trainer.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        imported: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)
        assert not any("fabric" in name for name in imported), f"{rel} unexpectedly imported fabric: {imported}"
