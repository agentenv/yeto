"""End-to-end contract tests for ``yeto.fabric_client`` and ``yeto-fabric``.

Verifies the frozen C5b stream-channel contract across Python <-> Rust
``yeto-fabric`` processes using real per-run mTLS PKI from ``yeto.tls_pki``,
including:
- chunked SHA-256-verified binary streaming over a 0600 Unix Domain Socket and
  loopback TCP bridge (both blocking and asyncio helpers),
- per-stream slow-consumer backpressure without deadlocking sibling streams,
- explicit Pre-Dispatch ``FabricNonDeliveryError``, ``FabricUnauthorizedError``,
  and HTTP ``X-Yeto-Non-Delivery: 1`` headers,
- graceful ``/drain`` with ``503 Draining`` and zero-interruption in-flight
  completion,
- ``yeto-fabric proxy --stdio`` forwarding and fail-fast startup validation, and
- three-tier binary distribution with mandatory SHA-256 verification.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
from pathlib import Path
import secrets
import socket
import stat
import subprocess
import threading
import time
import urllib.error
import urllib.request

import pytest

from yeto.fabric_client import (
    FabricBinaryVerificationError,
    FabricClient,
    FabricNonDeliveryError,
    FabricTransportError,
    FabricUnauthorizedError,
    build_agent_cmd,
    build_gateway_cmd,
    compute_file_sha256,
    resolve_fabric_binary,
)
from yeto.tls_pki import RunCa

REPO_ROOT = Path(__file__).resolve().parents[1]


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_until(predicate, *, timeout_s: float = 10.0, interval_s: float = 0.05) -> None:
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            if predicate():
                return
        except Exception as exc:  # pragma: no cover - retry loop
            last_err = exc
        time.sleep(interval_s)
    raise AssertionError(f"condition not satisfied within {timeout_s}s (last_err={last_err!r})")


def _stop_proc(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


@pytest.fixture(scope="module")
def fabric_binary() -> Path:
    """Locate or build the release ``yeto-fabric`` binary once per test module."""
    res = resolve_fabric_binary(repo_root=REPO_ROOT, allow_local_build=True, build_jobs=2)
    assert res.path is not None and res.path.is_file(), f"failed to resolve yeto-fabric: {res}"
    return res.path


class _EchoServer:
    """Loopback TCP echo server for verifying full-duplex binary payloads."""

    def __init__(self) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(32)
        self.port = int(self._sock.getsockname()[1])
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        self._sock.settimeout(0.2)
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    @staticmethod
    def _handle(conn: socket.socket) -> None:
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            while True:
                data = conn.recv(65536)
                if not data:
                    break
                conn.sendall(data)
            try:
                conn.shutdown(socket.SHUT_WR)
            except OSError:
                pass
        except OSError:
            pass
        finally:
            conn.close()

    def close(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout=2)


class _PausedSinkServer:
    """Local TCP service that withholds reads until ``release()`` is called."""

    def __init__(self) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(8)
        self.port = int(self._sock.getsockname()[1])
        self._stop = threading.Event()
        self.accepted = threading.Event()
        self.released = threading.Event()
        self.received_bytes = 0
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        self._sock.settimeout(0.2)
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn: socket.socket) -> None:
        try:
            self.accepted.set()
            self.released.wait(timeout=15.0)
            total = 0
            while True:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                total += len(chunk)
            self.received_bytes = total
            conn.sendall(total.to_bytes(8, "big"))
        except OSError:
            pass
        finally:
            conn.close()

    def release(self) -> None:
        self.released.set()

    def close(self) -> None:
        self.released.set()
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout=2)


class _MemoryObjectStore:
    """Minimal object-store double for testing Tier 1b prebuilt binary pulls."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def exists(self, key: str) -> bool:
        return key in self.objects

    def read(self, key: str) -> bytes:
        return self.objects[key]

    def write(self, key: str, data: bytes) -> None:
        self.objects[key] = data


def test_fabric_client_e2e_streaming_backpressure_errors_proxy_and_drain(
    fabric_binary: Path, tmp_path: Path
) -> None:
    run_id = "contract-e2e"
    ca = RunCa.create(run_id)
    gw_mat = ca.issue_leaf("fabric-gateway", "gw-0")
    node_mat = ca.issue_leaf("fabric-node", "node-0")
    gw_files = gw_mat.write_files(tmp_path / "gw-tls")
    node_files = node_mat.write_files(tmp_path / "node-tls")

    echo = _EchoServer()
    paused = _PausedSinkServer()
    dead_port = _free_tcp_port()

    gw_listen_port = _free_tcp_port()
    gw_admin_port = _free_tcp_port()
    gw_tcp_bridge_port = _free_tcp_port()
    gw_http_port = _free_tcp_port()
    # Keep Unix socket path short (< 104 bytes on macOS).
    unix_sock = Path(f"/tmp/yf-ct-{os.getpid()}-{secrets.token_hex(4)}.sock")

    gw_proc: subprocess.Popen | None = None
    ag_proc: subprocess.Popen | None = None
    try:
        gw_cmd = build_gateway_cmd(
            fabric_binary,
            listen=f"127.0.0.1:{gw_listen_port}",
            tls_ca=gw_files.ca_path,
            tls_cert=gw_files.cert_path,
            tls_key=gw_files.key_path,
            run_id=run_id,
            bridge_unix=unix_sock,
            bridge_tcp=f"127.0.0.1:{gw_tcp_bridge_port}",
            http_forward=f"127.0.0.1:{gw_http_port}",
            admin_listen=f"127.0.0.1:{gw_admin_port}",
            drain_timeout_s=10,
        )
        gw_proc = subprocess.Popen(
            gw_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )

        ag_cmd = build_agent_cmd(
            fabric_binary,
            gateway=f"127.0.0.1:{gw_listen_port}",
            tls_ca=node_files.ca_path,
            tls_cert=node_files.cert_path,
            tls_key=node_files.key_path,
            run_id=run_id,
            node_id="node-0",
            services=[
                f"echo=127.0.0.1:{echo.port}:bulk",
                f"ctrl-echo=127.0.0.1:{echo.port}:control",
                f"paused=127.0.0.1:{paused.port}:bulk",
                f"dead-svc=127.0.0.1:{dead_port}:bulk",
            ],
            control_conns=1,
            bulk_conns=1,  # Single bulk conn forces backpressure sibling isolation test.
            drain_timeout_s=10,
        )
        ag_proc = subprocess.Popen(
            ag_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )

        client = FabricClient(
            bridge_unix_path=unix_sock,
            admin_url=f"http://127.0.0.1:{gw_admin_port}",
        )

        def _node_ready() -> bool:
            if not unix_sock.exists():
                return False
            nodes = client.list_nodes()
            return any(
                n.node_id == "node-0"
                and n.control_healthy_conns >= 1
                and n.bulk_healthy_conns >= 1
                for n in nodes
            )

        _wait_until(_node_ready, timeout_s=10.0)

        # 1. Verify Unix bridge socket permissions are strictly 0600.
        sock_mode = stat.S_IMODE(os.stat(unix_sock).st_mode)
        assert sock_mode == 0o600, f"expected 0600 Unix bridge socket, got {sock_mode:o}"

        # 2. Chunked 4 MiB SHA-256-verified binary stream over Unix bridge.
        payload = bytes((i * 37 + 13) % 256 for i in range(4 * 1024 * 1024))
        expected_sha = hashlib.sha256(payload).hexdigest()
        with client.open_stream(
            "node-0",
            "echo",
            channel_class="bulk",
            metadata={"release_id": "rel-1", "shard": "0"},
        ) as stream:
            received = bytearray()

            def _writer() -> None:
                chunk_size = 128 * 1024
                for off in range(0, len(payload), chunk_size):
                    stream.write_all(payload[off : off + chunk_size])
                stream.shutdown_write()

            wt = threading.Thread(target=_writer)
            wt.start()
            while True:
                chunk = stream.read(128 * 1024)
                if not chunk:
                    break
                received.extend(chunk)
            wt.join(timeout=10)
            assert not wt.is_alive()
            assert len(received) == len(payload)
            assert hashlib.sha256(received).hexdigest() == expected_sha
            assert stream.bytes_sent == len(payload)
            assert stream.bytes_received == len(payload)

        # 3. Verify asyncio helper path + TCP bridge client on control channel.
        tcp_client = FabricClient(
            bridge_tcp_addr=("127.0.0.1", gw_tcp_bridge_port),
            admin_url=f"http://127.0.0.1:{gw_admin_port}",
        )

        async def _async_roundtrip() -> None:
            async with tcp_client.open_stream(
                "node-0", "ctrl-echo", channel_class="control"
            ) as s:
                msg = b"async-control-ping-payload"
                await s.awrite_all(msg)
                await s.ashutdown_write()
                got = await s.aread_exact(len(msg))
                assert got == msg

        asyncio.run(_async_roundtrip())

        # 4. Per-stream slow-consumer backpressure without deadlocking sibling stream.
        slow_stalled = threading.Event()
        slow_done = threading.Event()
        slow_error: list[BaseException] = []
        slow_written = [0]

        def _run_slow_stream() -> None:
            try:
                with client.open_stream("node-0", "paused", channel_class="bulk") as s:
                    s.settimeout(0.25)
                    block = b"\xAB" * (64 * 1024)
                    for _ in range(256):
                        try:
                            s.write_all(block)
                            slow_written[0] += len(block)
                        except FabricTransportError:
                            # Timeout triggered because per-stream window is saturated.
                            slow_stalled.set()
                            break
                    assert slow_stalled.is_set(), "slow stream should stall under backpressure"
                    s.settimeout(10.0)
                    s.shutdown_write()
                    ack = s.read_exact(8)
                    remote_count = int.from_bytes(ack, "big")
                    assert remote_count >= slow_written[0]
            except BaseException as exc:  # pragma: no cover - surfaced below
                slow_error.append(exc)
            finally:
                slow_done.set()

        slow_thread = threading.Thread(target=_run_slow_stream, daemon=True)
        slow_thread.start()
        assert slow_stalled.wait(timeout=10.0), "slow stream did not hit backpressure"

        # While slow stream is stalled on the single bulk connection, sibling stream succeeds.
        sib_payload = bytes((i * 17) % 251 for i in range(512 * 1024))
        with client.open_stream("node-0", "echo", channel_class="bulk") as sib:
            sib_out = bytearray()

            def _sib_writer() -> None:
                sib.write_all(sib_payload)
                sib.shutdown_write()

            st = threading.Thread(target=_sib_writer)
            st.start()
            while True:
                part = sib.read(65536)
                if not part:
                    break
                sib_out.extend(part)
            st.join(timeout=10)
            assert hashlib.sha256(sib_out).digest() == hashlib.sha256(sib_payload).digest()

        paused.release()
        assert slow_done.wait(timeout=10.0), "slow stream failed to drain after release"
        assert not slow_error, f"slow stream raised: {slow_error!r}"

        # 5. Pre-Dispatch NonDelivery and Unauthorized error classification.
        with pytest.raises(FabricNonDeliveryError):
            client.open_stream("missing-node", "echo", channel_class="bulk")

        with pytest.raises(FabricNonDeliveryError):
            client.open_stream("node-0", "dead-svc", channel_class="bulk")

        with pytest.raises(FabricUnauthorizedError):
            client.open_stream("node-0", "not-allowlisted", channel_class="bulk")

        bad_sock_client = FabricClient(bridge_unix_path=tmp_path / "does-not-exist.sock")
        with pytest.raises(FabricNonDeliveryError):
            bad_sock_client.open_stream("node-0", "echo", channel_class="bulk")

        # HTTP forwarder returns 503 + X-Yeto-Non-Delivery: 1 for offline node.
        req = urllib.request.Request(
            f"http://127.0.0.1:{gw_http_port}/v1/completions",
            headers={"X-Yeto-Node": "missing-node", "X-Yeto-Service": "echo"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=5.0)
        assert exc_info.value.code == 503
        assert exc_info.value.headers.get("X-Yeto-Non-Delivery") == "1"

        # 6. Subprocess `yeto-fabric proxy --stdio` end-to-end forwarding.
        proxy_payload = b"hello-over-yeto-fabric-proxy-stdio-" * 1024
        proxy_res = subprocess.run(
            [
                str(fabric_binary),
                "proxy",
                "--bridge-unix",
                str(unix_sock),
                "--node-id",
                "node-0",
                "--service",
                "echo",
                "--class",
                "bulk",
                "--stdio",
            ],
            input=proxy_payload,
            capture_output=True,
            timeout=10,
            check=True,
        )
        assert proxy_res.stdout == proxy_payload

        # 7. Metrics & healthz snapshot + graceful drain (503 Draining & in-flight completion).
        status, health = client.healthz()
        assert status == 200
        assert health["draining"] is False
        metrics = client.metrics()
        assert metrics["role"] == "gateway"
        assert metrics["nodes_online"] == 1
        assert metrics["bulk_bytes_tx"] >= len(payload)
        assert metrics["non_delivery_total"] >= 2
        assert metrics["unauthorized_total"] >= 1

        # Open an in-flight stream before triggering gateway /drain.
        inflight = client.open_stream("node-0", "echo", channel_class="bulk")
        inflight.write_all(b"before-drain")
        assert inflight.read_exact(len(b"before-drain")) == b"before-drain"

        drain_reply = client.drain()
        assert drain_reply["draining"] is True

        # Wait briefly for drain state to propagate; /healthz -> 503 and new open_stream -> NonDelivery.
        d_status, d_health = client.healthz()
        assert d_status == 503
        assert d_health["draining"] is True
        with pytest.raises(FabricNonDeliveryError):
            client.open_stream("node-0", "echo", channel_class="bulk")

        # Pre-existing in-flight stream finishes cleanly during drain!
        inflight.write_all(b"during-drain")
        assert inflight.read_exact(len(b"during-drain")) == b"during-drain"
        inflight.shutdown_write()
        assert inflight.read(16) == b""
        inflight.close()

        # Gateway exits with code 0 once active_streams reaches 0.
        assert gw_proc.wait(timeout=10) == 0
    finally:
        _stop_proc(ag_proc)
        _stop_proc(gw_proc)
        echo.close()
        paused.close()
        try:
            unix_sock.unlink(missing_ok=True)
        except OSError:
            pass


def test_fabric_client_rejects_insecure_unix_socket_mode(tmp_path: Path) -> None:
    sock_path = Path(f"/tmp/yf-perm-{os.getpid()}-{secrets.token_hex(4)}.sock")
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        srv.bind(str(sock_path))
        srv.listen(1)
        os.chmod(sock_path, 0o644)
        client = FabricClient(bridge_unix_path=sock_path)
        with pytest.raises(FabricUnauthorizedError, match="insecure Unix bridge socket"):
            client.open_stream("node-0", "echo")
    finally:
        srv.close()
        sock_path.unlink(missing_ok=True)


def test_fabric_binary_startup_validation_fails_fast(
    fabric_binary: Path, tmp_path: Path
) -> None:
    # 1. Missing certificate file exits non-zero promptly.
    res = subprocess.run(
        [
            str(fabric_binary),
            "gateway",
            "--listen",
            "127.0.0.1:0",
            "--tls-ca",
            str(tmp_path / "missing-ca.crt"),
            "--tls-cert",
            str(tmp_path / "missing.crt"),
            "--tls-key",
            str(tmp_path / "missing.key"),
        ],
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert res.returncode != 0

    # 2. Agent --node-id mismatching its own certificate URI SAN fails fast.
    ca = RunCa.create("run-mismatch")
    files = ca.issue_leaf("fabric-node", "real-node").write_files(tmp_path / "tls")
    res2 = subprocess.run(
        [
            str(fabric_binary),
            "agent",
            "--gateway",
            "127.0.0.1:9",
            "--tls-ca",
            str(files.ca_path),
            "--tls-cert",
            str(files.cert_path),
            "--tls-key",
            str(files.key_path),
            "--run-id",
            "run-mismatch",
            "--node-id",
            "spoofed-node",
            "--service",
            "echo=127.0.0.1:9999",
        ],
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert res2.returncode != 0
    assert "does not match" in res2.stderr


def test_three_tier_binary_distribution_and_sha256_verification(
    fabric_binary: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("YETO_FABRIC_BIN", raising=False)
    target = "x86_64-unknown-linux-musl"
    version = "0.1.0"
    fake_bin_bytes = b"#!/bin/sh\necho fake-fabric\n"
    good_sha = hashlib.sha256(fake_bin_bytes).hexdigest()

    # Tier 1a: Local prebuilt cache + SHA256SUMS passes verification.
    cache_dir = tmp_path / "cache1"
    bin_path = cache_dir / version / target / "yeto-fabric"
    bin_path.parent.mkdir(parents=True)
    bin_path.write_bytes(fake_bin_bytes)
    os.chmod(bin_path, 0o755)
    (cache_dir / version / "SHA256SUMS").write_text(
        f"{good_sha}  {target}/yeto-fabric\n", encoding="utf-8"
    )

    res1 = resolve_fabric_binary(
        target=target, version=version, cache_dir=cache_dir, allow_local_build=False
    )
    assert res1.tier == "prebuilt_cache"
    assert res1.path == bin_path
    assert res1.sha256 == good_sha

    # Tampered cached binary MUST be rejected immediately.
    bin_path.write_bytes(fake_bin_bytes + b"tampered")
    with pytest.raises(FabricBinaryVerificationError, match="SHA-256 mismatch"):
        resolve_fabric_binary(
            target=target, version=version, cache_dir=cache_dir, allow_local_build=False
        )

    # Tier 1b: Object store pull verifies SHA-256 and caches executable atomically.
    store = _MemoryObjectStore()
    store.write(f"runs/r1/_bin/{good_sha}/yeto-fabric", fake_bin_bytes)
    cache_dir2 = tmp_path / "cache2"
    res2 = resolve_fabric_binary(
        target=target,
        version=version,
        cache_dir=cache_dir2,
        expected_sha256=good_sha,
        store=store,
        store_prefix="runs/r1",
        allow_local_build=False,
    )
    assert res2.tier == "prebuilt_store"
    assert res2.path is not None and res2.path.is_file()
    assert compute_file_sha256(res2.path) == good_sha
    assert stat.S_IMODE(os.stat(res2.path).st_mode) & 0o111

    # Tampered object store binary MUST be rejected and NOT cached.
    bad_store = _MemoryObjectStore()
    bad_store.write(f"runs/r1/_bin/{good_sha}/yeto-fabric", b"corrupted")
    cache_dir3 = tmp_path / "cache3"
    with pytest.raises(FabricBinaryVerificationError, match="failed SHA-256 check"):
        resolve_fabric_binary(
            target=target,
            version=version,
            cache_dir=cache_dir3,
            expected_sha256=good_sha,
            store=bad_store,
            store_prefix="runs/r1",
            allow_local_build=False,
        )
    assert not (cache_dir3 / version / target / "yeto-fabric").exists()

    # Tier 2: Same-arch local release binary discovery.
    res_local = resolve_fabric_binary(
        cache_dir=tmp_path / "empty-cache",
        repo_root=REPO_ROOT,
        allow_local_build=False,
    )
    assert res_local.tier == "local_build"
    assert res_local.path == fabric_binary

    # Tier 3: Foreign target without prebuilt falls back to remote build command.
    res_remote = resolve_fabric_binary(
        target="riscv64gc-unknown-linux-musl",
        cache_dir=tmp_path / "empty-cache",
        repo_root=REPO_ROOT,
        allow_local_build=False,
    )
    assert res_remote.tier == "remote_build"
    assert res_remote.path is None
    assert "yeto-fabric" in res_remote.remote_build_command


def test_build_fabric_binaries_script_dry_run() -> None:
    script = REPO_ROOT / "scripts" / "build_fabric_binaries.sh"
    assert script.is_file()
    res = subprocess.run(
        [str(script), "--dry-run"],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    assert "x86_64-unknown-linux-musl" in res.stdout
    assert "aarch64-unknown-linux-musl" in res.stdout
    assert "SHA256SUMS" in res.stdout
