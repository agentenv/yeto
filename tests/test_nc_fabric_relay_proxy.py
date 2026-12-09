"""Tests for Phase 1 tunnel consolidation: native ``yeto-fabric`` WS-over-HTTPS
replacement for NC Workspace and site WebSocket relays, logical-route-hashed SSH
``ControlMaster`` reuse, strict host-key enforcement, and loopback throughput."""

from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from yeto.fabric_client import (
    FABRIC_BACKEND_ENV,
    resolve_fabric_backend,
    resolve_fabric_binary,
)
from yeto.launch import ssh_transport
from yeto.launch.nc import tunnel
from yeto.launch.node_inventory import Reach
from yeto.node import relay_proxy, transport

REPO_ROOT = Path(__file__).resolve().parents[1]


def _fabric_bin() -> Path:
    res = resolve_fabric_binary(repo_root=REPO_ROOT, allow_local_build=False)
    if res.path is None or not res.path.is_file():
        pytest.skip("yeto-fabric release binary not built locally")
    return res.path


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_tcp_ready(host: str, port: int, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)
    raise TimeoutError(f"{host}:{port} did not accept connections within {timeout_s}s")


def _start_echo_server(expected_bytes: int | None = None) -> tuple[int, threading.Event, threading.Thread]:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(16)
    srv.settimeout(0.2)
    port = int(srv.getsockname()[1])
    stop = threading.Event()

    def handle(conn: socket.socket) -> None:
        with conn:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            echoed = 0
            try:
                while True:
                    want = 65536 if expected_bytes is None else min(65536, expected_bytes - echoed)
                    if want <= 0:
                        break
                    data = conn.recv(want)
                    if not data:
                        break
                    conn.sendall(data)
                    echoed += len(data)
            except OSError:
                pass

    def serve() -> None:
        try:
            while not stop.is_set():
                try:
                    conn, _ = srv.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                threading.Thread(target=handle, args=(conn,), daemon=True).start()
        finally:
            srv.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    return port, stop, thread


def _start_sink_sha256_server(expected_bytes: int) -> tuple[int, dict[str, str], threading.Event, threading.Thread]:
    """Receive ``expected_bytes`` from a client, then send back its 64-byte hex SHA-256."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    srv.settimeout(0.5)
    port = int(srv.getsockname()[1])
    stop = threading.Event()
    result: dict[str, str] = {}

    def serve() -> None:
        try:
            while not stop.is_set():
                try:
                    conn, _ = srv.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                with conn:
                    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    h = hashlib.sha256()
                    received = 0
                    while received < expected_bytes:
                        chunk = conn.recv(256 * 1024)
                        if not chunk:
                            break
                        h.update(chunk)
                        received += len(chunk)
                    digest = h.hexdigest()
                    result["sha256"] = digest
                    result["bytes"] = str(received)
                    conn.sendall(digest.encode("ascii"))
                break
        finally:
            srv.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    return port, result, stop, thread


def _start_ws_relay(
    bin_path: Path,
    allow_file: Path,
    *,
    auth_token_file: Path | None = None,
    required_cookie: str | None = None,
) -> tuple[int, subprocess.Popen]:
    port = _free_port()
    argv = [
        str(bin_path),
        "ws-relay",
        "--listen",
        f"127.0.0.1:{port}",
        "--allow-file",
        str(allow_file),
        "--ping-interval-s",
        "15",
    ]
    if auth_token_file is not None:
        argv.extend(["--auth-token-file", str(auth_token_file)])
    if required_cookie is not None:
        argv.extend(["--required-cookie", required_cookie])
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    _wait_tcp_ready("127.0.0.1", port)
    return port, proc


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in (
        FABRIC_BACKEND_ENV,
        "YETO_FABRIC_BIN",
        "YETO_WS_CA",
        "YETO_WS_COOKIE",
        "YETO_WS_AUTH_TOKEN",
        relay_proxy.TOKEN_FILE_ENV,
        relay_proxy.NO_TOKEN_ENV,
        relay_proxy.PLAINTEXT_ENV,
        ssh_transport.MUX_ENV,
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv(relay_proxy.TOKEN_ENV, "site-secret-token")


# --- Backend resolution & dual-backend command generation -------------------


def test_backend_resolution_precedence_and_one_click_rollback():
    assert resolve_fabric_backend(None, env={}) == "legacy"
    assert resolve_fabric_backend("legacy", env={}) == "legacy"
    assert resolve_fabric_backend("fabric", env={}) == "fabric"
    assert resolve_fabric_backend(None, env={FABRIC_BACKEND_ENV: "rust"}) == "fabric"
    assert resolve_fabric_backend("legacy", env={FABRIC_BACKEND_ENV: "rust"}) == "legacy"
    # Emergency one-click kill-switch overrides component-level opt-in.
    assert resolve_fabric_backend("fabric", env={FABRIC_BACKEND_ENV: "legacy"}) == "legacy"
    with pytest.raises(ValueError, match="YETO_FABRIC_BACKEND"):
        resolve_fabric_backend(None, env={FABRIC_BACKEND_ENV: "bogus"})
    with pytest.raises(ValueError, match="backend"):
        resolve_fabric_backend("bogus", env={})


def test_default_legacy_commands_are_byte_identical(monkeypatch):
    # Legacy NC relay_start_command uses relay.mjs.
    legacy_start = tunnel.relay_start_command(["192.0.2.7:22"])
    assert "relay.mjs" in legacy_start
    assert "ws-relay" not in legacy_start

    # Opt-in fabric relay_start_command uses yeto-fabric ws-relay without node/relay.mjs.
    fabric_start = tunnel.relay_start_command(["192.0.2.7:22"], backend="fabric")
    assert "ws-relay" in fabric_start
    assert "relay.mjs" not in fabric_start
    assert "--allow-file" in fabric_start

    # Global YETO_FABRIC_BACKEND=legacy forces rollback even when backend="fabric" is requested.
    monkeypatch.setenv(FABRIC_BACKEND_ENV, "legacy")
    assert tunnel.relay_start_command(["192.0.2.7:22"], backend="fabric") == legacy_start


def test_reach_options_preserves_strict_host_key_and_hides_credentials(monkeypatch):
    # Legacy mode: exact existing options and ProxyCommand.
    legacy_site = transport.reach_options(Reach("relay", "wss://relay.example/yeto"))
    assert legacy_site[:2] == ["-o", "StrictHostKeyChecking=yes"]
    assert "--backend fabric" not in legacy_site[-1]
    assert "site-secret-token" not in " ".join(legacy_site)

    # Component opt-in via reach.backend="fabric" (object or dict).
    fabric_site_obj = SimpleNamespace(mode="relay", via="wss://relay.example/yeto", backend="fabric")
    opts_site = transport.reach_options(fabric_site_obj, node_id="node-east-1")
    assert opts_site[:2] == ["-o", "StrictHostKeyChecking=yes"]
    assert "--backend fabric" in opts_site[-1]
    assert "--node-id node-east-1" in opts_site[-1]
    assert "YETO_FABRIC_BACKEND=rust" in opts_site[-1]
    assert "site-secret-token" not in " ".join(opts_site)

    # NC route opt-in via dict reach + preserves StrictHostKeyChecking=yes & NC known_hosts/key.
    opts_nc = transport.reach_options({"mode": "relay", "via": "nc:4", "backend": "fabric"}, node_id="nc-a1")
    assert opts_nc[:2] == ["-o", "StrictHostKeyChecking=yes"]
    assert any(o.startswith("UserKnownHostsFile=") for o in opts_nc)
    assert any(o.startswith("IdentityFile=") for o in opts_nc)
    assert "YETO_FABRIC_BACKEND=rust" in opts_nc[-1]
    assert "YETO_FABRIC_NODE_ID=nc-a1" in opts_nc[-1]

    # Global env YETO_FABRIC_BACKEND=rust switches standard Reach without changing Reach fields.
    monkeypatch.setenv(FABRIC_BACKEND_ENV, "rust")
    env_opts = transport.reach_options(Reach("relay", "wss://relay.example/yeto"), node_id="node-env")
    assert "--backend fabric" in env_opts[-1]
    assert env_opts[:2] == ["-o", "StrictHostKeyChecking=yes"]

    # One-click rollback via YETO_FABRIC_BACKEND=legacy restores exact legacy ProxyCommand.
    monkeypatch.setenv(FABRIC_BACKEND_ENV, "legacy")
    rolled_back = transport.reach_options(fabric_site_obj, node_id="node-east-1")
    assert rolled_back == legacy_site


# --- SSH ControlMaster logical route hash -----------------------------------


def test_control_master_logical_route_hash_isolates_sites_and_nodes(tmp_path, monkeypatch):
    monkeypatch.setenv(ssh_transport.CONTROL_DIR_ENV, str(tmp_path / "ssh"))
    monkeypatch.setattr(ssh_transport, "user_controls", lambda target: False)

    # 1. Legacy relayed routes still keep ControlMaster=no / ControlPath=none.
    legacy_route = [*transport.reach_options(Reach("relay", "wss://a.example")), "ops@192.0.2.7"]
    assert ssh_transport.mux_options(legacy_route) == ["-o", "ControlMaster=no", "-o", "ControlPath=none"]

    # 2. Fabric relayed routes restore ControlMaster=auto with a logical-route-hashed ControlPath.
    reach_a = SimpleNamespace(mode="relay", via="wss://a.example", backend="fabric")
    reach_b = SimpleNamespace(mode="relay", via="wss://b.example", backend="fabric")
    route_a1 = [*transport.reach_options(reach_a, node_id="node-1"), "ops@192.0.2.7"]
    route_a1_repeat = [*transport.reach_options(reach_a, node_id="node-1"), "ops@192.0.2.7"]
    route_b1 = [*transport.reach_options(reach_b, node_id="node-1"), "ops@192.0.2.7"]
    route_a2 = [*transport.reach_options(reach_a, node_id="node-2"), "ops@192.0.2.7"]

    mux_a1 = ssh_transport.mux_options(route_a1)
    mux_a1_repeat = ssh_transport.mux_options(route_a1_repeat)
    mux_b1 = ssh_transport.mux_options(route_b1)
    mux_a2 = ssh_transport.mux_options(route_a2)

    assert "ControlMaster=auto" in mux_a1
    assert f"ControlPersist={ssh_transport.CONTROL_PERSIST}" in mux_a1
    assert mux_a1 == mux_a1_repeat  # same (via, node_id, host) reuses the master socket

    cp_a1 = next(o for o in mux_a1 if o.startswith("ControlPath="))
    cp_b1 = next(o for o in mux_b1 if o.startswith("ControlPath="))
    cp_a2 = next(o for o in mux_a2 if o.startswith("ControlPath="))
    assert cp_a1 != cp_b1  # same inner IP behind different relays NEVER share a master
    assert cp_a1 != cp_a2  # same relay & inner IP with different node_id NEVER share a master
    assert len(cp_a1.removeprefix("ControlPath=")) + 18 <= 104  # fits macOS/Linux sun_path

    # 3. NC routes also get distinct logical route hashes across accounts/nodes.
    nc_1 = [*transport.reach_options({"mode": "relay", "via": "nc:1", "backend": "fabric"}, node_id="t1"), "ubuntu@192.0.2.7"]
    nc_4 = [*transport.reach_options({"mode": "relay", "via": "nc:4", "backend": "fabric"}, node_id="t1"), "ubuntu@192.0.2.7"]
    assert ssh_transport.mux_options(nc_1) != ssh_transport.mux_options(nc_4)
    assert "ControlMaster=auto" in ssh_transport.mux_options(nc_1)

    # 4. YETO_SSH_MUX=off and YETO_FABRIC_BACKEND=legacy both disable ControlMaster on relayed routes.
    monkeypatch.setenv(ssh_transport.MUX_ENV, "off")
    assert ssh_transport.mux_options(route_a1) == ["-o", "ControlMaster=no", "-o", "ControlPath=none"]
    monkeypatch.delenv(ssh_transport.MUX_ENV)
    monkeypatch.setenv(FABRIC_BACKEND_ENV, "legacy")
    assert ssh_transport.mux_options(route_a1) == ["-o", "ControlMaster=no", "-o", "ControlPath=none"]


# --- Credential isolation & argv check --------------------------------------


def test_run_fabric_ws_proxy_never_puts_secrets_on_argv(tmp_path, monkeypatch):
    fake_bin = tmp_path / "yeto-fabric"
    fake_bin.write_text("#!/bin/sh\nexit 0\n")
    fake_bin.chmod(0o755)
    seen: dict[str, object] = {}

    def fake_run(argv, **kwargs):
        seen["argv"] = list(argv)
        seen["env"] = dict(kwargs["env"])
        return subprocess.CompletedProcess(argv, 0, stdout=b"", stderr=b"")

    ep = tunnel.Endpoint("https://gw.example/port/8791", "gardengate_port=secret-cookie", authorization="secret-bearer")
    assert tunnel.run_fabric_ws_proxy(ep, "192.0.2.7:22", fabric_bin=fake_bin, run=fake_run) == 0
    argv_text = " ".join(seen["argv"])
    assert "secret-cookie" not in argv_text
    assert "secret-bearer" not in argv_text
    assert seen["env"]["YETO_WS_COOKIE"] == "gardengate_port=secret-cookie"
    assert seen["env"]["YETO_WS_AUTH_TOKEN"] == "secret-bearer"


# --- End-to-end NC cookie refresh & allow-file hot-reload -------------------


def test_nc_fabric_proxy_refreshes_stale_cookie_on_401_and_respects_allow_file(tmp_path, monkeypatch):
    bin_path = _fabric_bin()
    monkeypatch.setenv("YETO_NC_STATE_DIR", str(tmp_path / "nc-state"))
    monkeypatch.setenv("YETO_FABRIC_BIN", str(bin_path))
    monkeypatch.setattr(tunnel, "node_bin", lambda: "node")
    monkeypatch.setattr(tunnel, "tool_dir", lambda: "tools")

    payload = b"SSH-2.0-OpenSSH_yeto_fabric_cookie_refresh\n" + (b"x" * 100_000)
    echo_port, stop_echo, echo_thread = _start_echo_server(expected_bytes=len(payload))
    allow_file = tmp_path / "relay-allow"
    allow_file.write_text(f"127.0.0.1:{echo_port}\n")
    relay_port, relay_proc = _start_ws_relay(
        bin_path,
        allow_file,
        required_cookie="gardengate_port=fresh-cookie-2",
    )

    try:
        # Seed a stale cached cookie (0600) so the first WS upgrade returns HTTP 401.
        cpath = tunnel.cookie_path(1, relay_port)
        cpath.write_text(json.dumps({
            "base_url": f"http://127.0.0.1:{relay_port}",
            "cookie": "gardengate_port=stale-cookie-1",
        }))
        cpath.chmod(0o600)

        refresh_calls = 0

        def fake_fetch(account: int, port: int = tunnel.RELAY_PORT, *, run=None) -> tunnel.Endpoint:
            nonlocal refresh_calls
            refresh_calls += 1

            def port_open_runner(argv, **kw):
                doc = {
                    "base_url": f"http://127.0.0.1:{relay_port}",
                    "cookie": "gardengate_port=fresh-cookie-2",
                }
                return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(doc) + "\n", stderr="")

            return orig_fetch(account, port, run=port_open_runner)

        orig_fetch = tunnel.fetch_endpoint
        monkeypatch.setattr(tunnel, "fetch_endpoint", fake_fetch)

        in_file = tmp_path / "stdin.bin"
        out_file = tmp_path / "stdout.bin"
        in_file.write_bytes(payload)

        with in_file.open("rb") as fin, out_file.open("wb") as fout:
            rc = tunnel.proxy(
                1,
                "127.0.0.1",
                echo_port,
                relay_port=relay_port,
                backend="fabric",
                fabric_bin=bin_path,
                stdin=fin,
                stdout=fout,
            )

        assert rc == 0
        assert refresh_calls == 1
        assert out_file.read_bytes() == payload
        assert (cpath.stat().st_mode & 0o777) == 0o600

        # Remove target from allow-file (hot-reload without restarting ws-relay) -> 403 refused!
        allow_file.write_text("127.0.0.1:1\n")
        with in_file.open("rb") as fin, out_file.open("wb") as fout:
            with pytest.raises(tunnel.HandshakeRefused) as exc_info:
                tunnel.proxy(
                    1,
                    "127.0.0.1",
                    echo_port,
                    relay_port=relay_port,
                    backend="fabric",
                    fabric_bin=bin_path,
                    stdin=fin,
                    stdout=fout,
                )
        assert exc_info.value.status == 403
    finally:
        relay_proc.terminate()
        relay_proc.wait(timeout=5)
        stop_echo.set()
        echo_thread.join(timeout=5)


# --- End-to-end site relay_proxy with 0600 Bearer token file ----------------


def test_site_relay_proxy_fabric_bearer_token_file_and_auth_rejection(tmp_path, monkeypatch):
    bin_path = _fabric_bin()
    monkeypatch.setenv("YETO_FABRIC_BIN", str(bin_path))
    monkeypatch.setenv(relay_proxy.PLAINTEXT_ENV, "1")  # loopback ws://
    monkeypatch.delenv(relay_proxy.TOKEN_ENV, raising=False)

    payload = b"SSH-2.0-site-relay-fabric\n" + os.urandom(256 * 1024)
    echo_port, stop_echo, echo_thread = _start_echo_server(expected_bytes=len(payload))
    allow_file = tmp_path / "site-allow"
    allow_file.write_text(f"127.0.0.1:{echo_port}\n")

    server_token_file = tmp_path / "server-token"
    server_token_file.write_text("bearer-tok-abc123\n")
    server_token_file.chmod(0o600)

    relay_port, relay_proc = _start_ws_relay(
        bin_path,
        allow_file,
        auth_token_file=server_token_file,
    )

    try:
        # 1. Non-0600 token file is rejected before dialing.
        bad_perm_file = tmp_path / "world-readable-token"
        bad_perm_file.write_text("bearer-tok-abc123\n")
        bad_perm_file.chmod(0o644)
        monkeypatch.setenv(relay_proxy.TOKEN_FILE_ENV, str(bad_perm_file))
        with pytest.raises(tunnel.TunnelError, match="chmod 600"):
            relay_proxy.proxy(f"ws://127.0.0.1:{relay_port}/yeto", "127.0.0.1", echo_port, backend="fabric")

        # 2. Wrong Bearer token -> 401 Unauthorized.
        wrong_token_file = tmp_path / "wrong-token"
        wrong_token_file.write_text("wrong-token\n")
        wrong_token_file.chmod(0o600)
        monkeypatch.setenv(relay_proxy.TOKEN_FILE_ENV, str(wrong_token_file))
        with pytest.raises(tunnel.HandshakeRefused) as exc_info:
            relay_proxy.proxy(f"ws://127.0.0.1:{relay_port}/yeto", "127.0.0.1", echo_port, backend="fabric")
        assert exc_info.value.status == 401

        # 3. Valid 0600 Bearer token file -> succeeds via native yeto-fabric proxy.
        monkeypatch.setenv(relay_proxy.TOKEN_FILE_ENV, str(server_token_file))
        in_file = tmp_path / "site-in.bin"
        out_file = tmp_path / "site-out.bin"
        in_file.write_bytes(payload)

        with in_file.open("rb") as fin, out_file.open("wb") as fout:
            rc = relay_proxy.proxy(
                f"ws://127.0.0.1:{relay_port}/yeto",
                "127.0.0.1",
                echo_port,
                backend="fabric",
                fabric_bin=bin_path,
                stdin=fin,
                stdout=fout,
            )
        assert rc == 0
        assert out_file.read_bytes() == payload
    finally:
        relay_proc.terminate()
        relay_proc.wait(timeout=5)
        stop_echo.set()
        echo_thread.join(timeout=5)


# --- Loopback throughput benchmark (> 10-30 MB/s legacy Python XOR ceiling) -


def test_fabric_ws_loopback_throughput_beats_legacy_python_ceiling(tmp_path, monkeypatch):
    """Transfer 32 MiB through native ``yeto-fabric proxy --outer-transport ws --stdio``
    and ``yeto-fabric ws-relay`` with SHA-256 verification and verify loopback throughput
    dramatically exceeds the 10-30 MB/s legacy pure-Python XOR masking ceiling."""
    bin_path = _fabric_bin()
    monkeypatch.setenv("YETO_FABRIC_BIN", str(bin_path))
    monkeypatch.setenv(relay_proxy.PLAINTEXT_ENV, "1")
    monkeypatch.setenv(relay_proxy.NO_TOKEN_ENV, "1")
    monkeypatch.delenv(relay_proxy.TOKEN_ENV, raising=False)

    total_bytes = 32 * 1024 * 1024
    sink_port, sink_res, stop_sink, sink_thread = _start_sink_sha256_server(total_bytes)

    allow_file = tmp_path / "bench-allow"
    allow_file.write_text(f"127.0.0.1:{sink_port}\n")
    relay_port, relay_proc = _start_ws_relay(bin_path, allow_file)

    try:
        chunk = bytes(range(256)) * 256  # 64 KiB repeating pattern
        expected_hasher = hashlib.sha256()
        num_chunks = total_bytes // len(chunk)
        for _ in range(num_chunks):
            expected_hasher.update(chunk)
        expected_sha = expected_hasher.hexdigest()

        proc = subprocess.Popen(
            [
                str(bin_path),
                "proxy",
                "--outer-transport",
                "ws",
                "--stdio",
                "--ws-url",
                f"ws://127.0.0.1:{relay_port}/yeto",
                "--ws-target",
                f"127.0.0.1:{sink_port}",
                "--ws-ping-interval-s",
                "0",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdin is not None and proc.stdout is not None

        t0 = time.perf_counter()
        for _ in range(num_chunks):
            proc.stdin.write(chunk)
        proc.stdin.flush()
        proc.stdin.close()
        returned_digest = proc.stdout.read().decode("ascii").strip()
        rc = proc.wait(timeout=30)
        elapsed_s = time.perf_counter() - t0

        assert rc == 0, f"yeto-fabric ws proxy failed: {proc.stderr.read().decode(errors='replace')}"
        assert returned_digest == expected_sha
        assert sink_res.get("sha256") == expected_sha
        assert int(sink_res.get("bytes", "0")) == total_bytes

        throughput_mb_s = (total_bytes / 1_000_000.0) / max(elapsed_s, 1e-6)
        assert throughput_mb_s > 60.0, (
            f"expected native yeto-fabric WS loopback throughput well above legacy 10-30 MB/s ceiling, "
            f"measured {throughput_mb_s:.2f} MB/s ({total_bytes} bytes in {elapsed_s:.3f}s)"
        )
    finally:
        relay_proc.terminate()
        relay_proc.wait(timeout=5)
        stop_sink.set()
        sink_thread.join(timeout=5)
