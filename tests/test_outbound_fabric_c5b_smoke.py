"""C5b (direct-weight-streaming) stream-channel contract smoke tests.

Exercises ``yeto.fabric_client.FabricClient`` against a zero-inbound simulated
cluster (real ``yeto-fabric gateway`` + pure-outbound ``yeto-fabric agent``
using per-run mTLS PKI from ``yeto.tls_pki``) to verify:

1. End-to-end streaming of 512 MiB (configurable via ``YETO_FABRIC_SMOKE_MIB``)
   of unique random chunks with exact byte-for-byte SHA-256 verification and
   sustained effective throughput measurement.
2. Per-stream backpressure against a stalled/slow receiver so neither gateway
   nor agent buffers unbounded memory, while sibling ``control`` and ``bulk``
   streams remain unblocked.
3. Immediate Pre-Dispatch ``FabricNonDeliveryError`` when a target compute node
   disconnects or goes offline.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import secrets
import shutil
import socket
import stat
import subprocess
import threading
import time

import pytest

from yeto.fabric_client import (
    FabricClient,
    FabricNonDeliveryError,
    FabricTransportError,
    build_agent_cmd,
    build_gateway_cmd,
    resolve_fabric_binary,
)
from yeto.tls_pki import RunCa

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_MIB_ENV = "YETO_FABRIC_SMOKE_MIB"
SMOKE_SKIP_BUILD_ENV = "YETO_FABRIC_SMOKE_SKIP_BUILD"


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_until(predicate, *, timeout_s: float = 15.0, interval_s: float = 0.03) -> None:
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            if predicate():
                return
        except Exception as exc:  # pragma: no cover - polling loop
            last_err = exc
        time.sleep(interval_s)
    raise AssertionError(f"condition not met within {timeout_s}s (last_err={last_err!r})")


def _stop_proc(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)


def _process_rss_bytes(pid: int) -> int | None:
    """Return resident set size in bytes for ``pid`` (portable Linux/macOS)."""
    try:
        out = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if out.returncode == 0 and out.stdout.strip().isdigit():
            return int(out.stdout.strip()) * 1024
    except OSError:
        return None
    return None


def _resolve_smoke_binary() -> tuple[Path, bool]:
    """Return ``(binary_path, was_prebuilt)`` or cleanly ``pytest.skip`` in CI."""
    res = resolve_fabric_binary(repo_root=REPO_ROOT, allow_local_build=False)
    if res.path is not None and res.path.is_file():
        return res.path, True

    if os.environ.get(SMOKE_SKIP_BUILD_ENV, "").strip().lower() in ("1", "true", "yes"):
        pytest.skip("yeto-fabric release binary not prebuilt and YETO_FABRIC_SMOKE_SKIP_BUILD=1")

    if not shutil.which("cargo"):
        pytest.skip("yeto-fabric release binary not prebuilt and cargo is unavailable")

    built = resolve_fabric_binary(repo_root=REPO_ROOT, allow_local_build=True, build_jobs=2)
    if built.path is None or not built.path.is_file():
        pytest.skip(f"unable to obtain yeto-fabric release binary: {built}")
    return built.path, False


def _smoke_payload_mib(was_prebuilt: bool) -> int:
    raw = os.environ.get(SMOKE_MIB_ENV, "").strip()
    if raw:
        val = int(raw)
        assert val > 0, f"{SMOKE_MIB_ENV} must be positive, got {val}"
        return val
    if was_prebuilt:
        return 512
    # Keep cold-built CI runs brisk unless YETO_FABRIC_SMOKE_MIB is explicitly requested.
    if os.environ.get("CI"):
        return 32
    return 512


@pytest.fixture(scope="module")
def fabric_smoke_env() -> tuple[Path, int]:
    bin_path, was_prebuilt = _resolve_smoke_binary()
    return bin_path, _smoke_payload_mib(was_prebuilt)


class _StreamingSha256Receiver:
    """Simulated C5b weight-stream receiver hashing incoming shards until EOF.

    Replies with ``[u64 big-endian bytes_received][64-byte ASCII hex SHA-256]``.
    """

    def __init__(self) -> None:
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(("127.0.0.1", 0))
        self._srv.listen(32)
        self._srv.settimeout(0.2)
        self.port = int(self._srv.getsockname()[1])
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    @staticmethod
    def _handle(conn: socket.socket) -> None:
        with conn:
            try:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                hasher = hashlib.sha256()
                buf = bytearray(256 * 1024)
                view = memoryview(buf)
                total = 0
                while True:
                    n = conn.recv_into(view)
                    if n == 0:
                        break
                    hasher.update(view[:n])
                    total += n
                reply = total.to_bytes(8, "big") + hasher.hexdigest().encode("ascii")
                conn.sendall(reply)
            except OSError:
                pass

    def close(self) -> None:
        self._stop.set()
        try:
            self._srv.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)


class _SlowBackpressureReceiver:
    """Receiver that stalls reading until ``release()`` is triggered, then verifies SHA-256."""

    def __init__(self) -> None:
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(("127.0.0.1", 0))
        self._srv.listen(8)
        self._srv.settimeout(0.2)
        self.port = int(self._srv.getsockname()[1])
        self._stop = threading.Event()
        self.accepted = threading.Event()
        self.released = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn: socket.socket) -> None:
        with conn:
            try:
                self.accepted.set()
                self.released.wait(timeout=20.0)
                hasher = hashlib.sha256()
                total = 0
                while True:
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    hasher.update(chunk)
                    total += len(chunk)
                conn.sendall(total.to_bytes(8, "big") + hasher.hexdigest().encode("ascii"))
            except OSError:
                pass

    def release(self) -> None:
        self.released.set()

    def close(self) -> None:
        self.released.set()
        self._stop.set()
        try:
            self._srv.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)


class _ControlPingServer:
    """Minimal control-plane echo server for verifying sibling stream liveness."""

    def __init__(self) -> None:
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(("127.0.0.1", 0))
        self._srv.listen(16)
        self._srv.settimeout(0.2)
        self.port = int(self._srv.getsockname()[1])
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    @staticmethod
    def _handle(conn: socket.socket) -> None:
        with conn:
            try:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                while True:
                    data = conn.recv(1024)
                    if not data:
                        break
                    conn.sendall(data)
            except OSError:
                pass

    def close(self) -> None:
        self._stop.set()
        try:
            self._srv.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)


def _launch_zero_inbound_cluster(
    *,
    fabric_bin: Path,
    tmp_path: Path,
    run_id: str,
    node_id: str,
    services: list[str],
    control_conns: int = 2,
    bulk_conns: int = 4,
) -> tuple[subprocess.Popen, subprocess.Popen, FabricClient, Path]:
    """Start a rendezvous gateway and a pure-outbound (0-inbound) compute agent."""
    ca = RunCa.create(run_id)
    gw_files = ca.issue_leaf("fabric-gateway", "gw-0").write_files(tmp_path / f"{run_id}-gw-tls")
    ag_files = ca.issue_leaf("fabric-node", node_id).write_files(tmp_path / f"{run_id}-ag-tls")

    gw_port = _free_tcp_port()
    admin_port = _free_tcp_port()
    unix_sock = Path(f"/tmp/yf-c5b-{os.getpid()}-{secrets.token_hex(4)}.sock")

    gw_cmd = build_gateway_cmd(
        fabric_bin,
        listen=f"127.0.0.1:{gw_port}",
        tls_ca=gw_files.ca_path,
        tls_cert=gw_files.cert_path,
        tls_key=gw_files.key_path,
        run_id=run_id,
        bridge_unix=unix_sock,
        admin_listen=f"127.0.0.1:{admin_port}",
        drain_timeout_s=15,
    )
    gw_proc = subprocess.Popen(gw_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    ag_cmd = build_agent_cmd(
        fabric_bin,
        gateway=f"127.0.0.1:{gw_port}",
        tls_ca=ag_files.ca_path,
        tls_cert=ag_files.cert_path,
        tls_key=ag_files.key_path,
        run_id=run_id,
        node_id=node_id,
        services=services,
        control_conns=control_conns,
        bulk_conns=bulk_conns,
        drain_timeout_s=15,
    )
    ag_proc = subprocess.Popen(ag_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    client = FabricClient(
        bridge_unix_path=unix_sock,
        admin_url=f"http://127.0.0.1:{admin_port}",
    )

    def _ready() -> bool:
        if not unix_sock.exists():
            return False
        return any(
            n.node_id == node_id
            and n.control_healthy_conns >= control_conns
            and n.bulk_healthy_conns >= bulk_conns
            for n in client.list_nodes()
        )

    _wait_until(_ready, timeout_s=15.0)
    assert stat.S_IMODE(os.stat(unix_sock).st_mode) == 0o600
    return gw_proc, ag_proc, client, unix_sock


def test_c5b_512mib_random_chunked_streaming_sha256_and_throughput(
    fabric_smoke_env: tuple[Path, int], tmp_path: Path
) -> None:
    """Stream 512 MiB of unique random verified shards across a 0-inbound cluster."""
    fabric_bin, total_mib = fabric_smoke_env
    total_bytes = total_mib * 1024 * 1024
    chunk_bytes = 1024 * 1024  # 1 MiB shards
    num_chunks = total_mib

    # Fresh cryptographically random entropy pool (4 MiB) sliced at unique prime
    # strides with a unique 8-byte shard header per MiB so all 512 MiB are
    # unique, incompressible, and stream with <32 MiB RSS overhead.
    entropy_pool = os.urandom(4 * 1024 * 1024)
    pool_span = len(entropy_pool) - (chunk_bytes - 8)
    receiver = _StreamingSha256Receiver()
    node_id = "own-b300-island-0"

    gw_proc: subprocess.Popen | None = None
    ag_proc: subprocess.Popen | None = None
    unix_sock: Path | None = None
    try:
        gw_proc, ag_proc, client, unix_sock = _launch_zero_inbound_cluster(
            fabric_bin=fabric_bin,
            tmp_path=tmp_path,
            run_id="c5b-smoke-512m",
            node_id=node_id,
            services=[f"weight-stream=127.0.0.1:{receiver.port}:bulk"],
            control_conns=2,
            bulk_conns=4,
        )

        sender_hasher = hashlib.sha256()
        t0 = time.perf_counter()
        with client.open_stream(
            node_id,
            "weight-stream",
            channel_class="bulk",
            metadata={
                "release_id": "rel-c5b-smoke-001",
                "total_bytes": str(total_bytes),
                "shard_bytes": str(chunk_bytes),
            },
            timeout_s=120.0,
        ) as stream:
            for shard_idx in range(num_chunks):
                off = (shard_idx * 4099) % pool_span
                shard = shard_idx.to_bytes(8, "big") + entropy_pool[off : off + chunk_bytes - 8]
                sender_hasher.update(shard)
                stream.write_all(shard)
            stream.shutdown_write()
            ack = stream.read_exact(72)
            assert stream.bytes_sent == total_bytes
        elapsed_s = max(time.perf_counter() - t0, 1e-9)

        remote_bytes = int.from_bytes(ack[:8], "big")
        remote_sha = ack[8:].decode("ascii")
        expected_sha = sender_hasher.hexdigest()

        assert remote_bytes == total_bytes
        assert remote_sha == expected_sha

        metrics = client.metrics()
        assert metrics["bulk_bytes_tx"] >= total_bytes

        throughput_mb_s = (total_bytes / 1_000_000.0) / elapsed_s
        throughput_mib_s = (total_bytes / (1024.0 * 1024.0)) / elapsed_s
        print(
            f"[c5b-smoke] streamed {total_mib} MiB ({total_bytes} bytes) in {elapsed_s:.3f}s "
            f"=> {throughput_mb_s:.2f} MB/s ({throughput_mib_s:.2f} MiB/s), sha256={expected_sha}"
        )
        assert throughput_mb_s > 30.0, (
            f"unexpectedly low C5b streaming throughput: {throughput_mb_s:.2f} MB/s"
        )
    finally:
        _stop_proc(ag_proc)
        _stop_proc(gw_proc)
        receiver.close()
        if unix_sock is not None:
            unix_sock.unlink(missing_ok=True)


def test_c5b_single_stream_backpressure_bounds_memory_and_keeps_siblings_alive(
    fabric_smoke_env: tuple[Path, int], tmp_path: Path
) -> None:
    """Slow receiver triggers per-stream backpressure without memory blowup or sibling stall."""
    fabric_bin, _ = fabric_smoke_env
    slow_rx = _SlowBackpressureReceiver()
    fast_rx = _StreamingSha256Receiver()
    ctrl_ping = _ControlPingServer()
    node_id = "own-b300-island-bp"

    gw_proc: subprocess.Popen | None = None
    ag_proc: subprocess.Popen | None = None
    unix_sock: Path | None = None
    try:
        gw_proc, ag_proc, client, unix_sock = _launch_zero_inbound_cluster(
            fabric_bin=fabric_bin,
            tmp_path=tmp_path,
            run_id="c5b-smoke-bp",
            node_id=node_id,
            services=[
                f"slow-weight=127.0.0.1:{slow_rx.port}:bulk",
                f"fast-weight=127.0.0.1:{fast_rx.port}:bulk",
                f"ctrl-ping=127.0.0.1:{ctrl_ping.port}:control",
            ],
            control_conns=1,
            bulk_conns=1,  # Single bulk TCP connection forces true Yamux per-stream isolation.
        )

        gw_rss_before = _process_rss_bytes(gw_proc.pid)
        ag_rss_before = _process_rss_bytes(ag_proc.pid)

        attempt_chunks = 1024  # 64 MiB attempted into stalled receiver
        chunk = os.urandom(64 * 1024)
        stalled = threading.Event()
        done = threading.Event()
        slow_errors: list[BaseException] = []
        written_bytes = [0]
        sent_hasher = hashlib.sha256()

        def _slow_sender() -> None:
            try:
                with client.open_stream(
                    node_id, "slow-weight", channel_class="bulk", timeout_s=15.0
                ) as stream:
                    stream.settimeout(0.25)
                    for _ in range(attempt_chunks):
                        try:
                            stream.write_all(chunk)
                            sent_hasher.update(chunk)
                            written_bytes[0] += len(chunk)
                        except FabricTransportError:
                            # Timeout triggered because per-stream flow control window saturated.
                            stalled.set()
                            break
                    assert stalled.is_set(), "sender never hit backpressure against stalled receiver"
                    stream.settimeout(20.0)
                    stream.shutdown_write()
                    ack = stream.read_exact(72)
                    remote_count = int.from_bytes(ack[:8], "big")
                    # Partial in-flight send at timeout boundary may have delivered extra bytes.
                    assert remote_count >= written_bytes[0]
            except BaseException as exc:  # pragma: no cover - surfaced below
                slow_errors.append(exc)
            finally:
                done.set()

        sender_thread = threading.Thread(target=_slow_sender, daemon=True)
        sender_thread.start()
        assert slow_rx.accepted.wait(timeout=10.0)
        assert stalled.wait(timeout=15.0), "slow stream did not stall under backpressure"

        # Verify bounded buffering: far less than the 64 MiB attempt was accepted before stall,
        # and gateway/agent RSS remained tightly bounded.
        assert written_bytes[0] < 32 * 1024 * 1024, (
            f"backpressure failed to bound in-flight buffer: wrote {written_bytes[0]} bytes"
        )
        gw_rss_stalled = _process_rss_bytes(gw_proc.pid)
        ag_rss_stalled = _process_rss_bytes(ag_proc.pid)
        if gw_rss_before is not None and gw_rss_stalled is not None:
            assert (gw_rss_stalled - gw_rss_before) < 64 * 1024 * 1024
        if ag_rss_before is not None and ag_rss_stalled is not None:
            assert (ag_rss_stalled - ag_rss_before) < 64 * 1024 * 1024

        # Sibling control stream stays responsive while slow bulk stream is stalled.
        with client.open_stream(node_id, "ctrl-ping", channel_class="control", timeout_s=5.0) as ctrl:
            t_ping = time.perf_counter()
            ctrl.write_all(b"ctrl-alive")
            assert ctrl.read_exact(10) == b"ctrl-alive"
            assert (time.perf_counter() - t_ping) < 1.0

        # Sibling bulk stream on the SAME single bulk connection completes with exact SHA-256.
        sib_payload = os.urandom(2 * 1024 * 1024)
        with client.open_stream(node_id, "fast-weight", channel_class="bulk", timeout_s=15.0) as sib:
            sib.write_all(sib_payload)
            sib.shutdown_write()
            sib_ack = sib.read_exact(72)
            assert int.from_bytes(sib_ack[:8], "big") == len(sib_payload)
            assert sib_ack[8:].decode("ascii") == hashlib.sha256(sib_payload).hexdigest()

        # Release stalled receiver and confirm clean drain.
        slow_rx.release()
        assert done.wait(timeout=20.0), "slow stream did not complete after receiver release"
        assert not slow_errors, f"slow stream raised error: {slow_errors!r}"
    finally:
        _stop_proc(ag_proc)
        _stop_proc(gw_proc)
        slow_rx.close()
        fast_rx.close()
        ctrl_ping.close()
        if unix_sock is not None:
            unix_sock.unlink(missing_ok=True)


def test_c5b_node_disconnect_returns_immediate_non_delivery(
    fabric_smoke_env: tuple[Path, int], tmp_path: Path
) -> None:
    """Offline / disconnected compute node immediately triggers Pre-Dispatch NonDelivery."""
    fabric_bin, _ = fabric_smoke_env
    receiver = _StreamingSha256Receiver()
    node_id = "own-b300-island-drop"

    gw_proc: subprocess.Popen | None = None
    ag_proc: subprocess.Popen | None = None
    unix_sock: Path | None = None
    try:
        gw_proc, ag_proc, client, unix_sock = _launch_zero_inbound_cluster(
            fabric_bin=fabric_bin,
            tmp_path=tmp_path,
            run_id="c5b-smoke-drop",
            node_id=node_id,
            services=[f"weight-stream=127.0.0.1:{receiver.port}:bulk"],
            control_conns=1,
            bulk_conns=2,
        )

        # Confirm healthy delivery before node disconnect.
        probe = os.urandom(256 * 1024)
        with client.open_stream(node_id, "weight-stream", channel_class="bulk", timeout_s=10.0) as s:
            s.write_all(probe)
            s.shutdown_write()
            ack = s.read_exact(72)
            assert int.from_bytes(ack[:8], "big") == len(probe)
            assert ack[8:].decode("ascii") == hashlib.sha256(probe).hexdigest()

        non_delivery_before = int(client.metrics().get("non_delivery_total", 0))

        # Simulate sudden compute node crash / NAT disconnect.
        ag_proc.kill()
        ag_proc.wait(timeout=5.0)
        ag_proc = None

        def _node_offline() -> bool:
            nodes = [n for n in client.list_nodes() if n.node_id == node_id]
            return not nodes or nodes[0].bulk_healthy_conns == 0

        _wait_until(_node_offline, timeout_s=10.0)

        # Dispatching to the offline node MUST fail immediately with FabricNonDeliveryError.
        t0 = time.perf_counter()
        with pytest.raises(FabricNonDeliveryError):
            client.open_stream(node_id, "weight-stream", channel_class="bulk", timeout_s=10.0)
        fail_elapsed_s = time.perf_counter() - t0
        assert fail_elapsed_s < 1.0, (
            f"offline node open_stream should fail immediately, took {fail_elapsed_s:.3f}s"
        )

        # Dispatching to a never-registered node also fails immediately with FabricNonDeliveryError.
        t1 = time.perf_counter()
        with pytest.raises(FabricNonDeliveryError):
            client.open_stream("offline-island-99", "weight-stream", channel_class="bulk", timeout_s=10.0)
        assert (time.perf_counter() - t1) < 1.0

        non_delivery_after = int(client.metrics().get("non_delivery_total", 0))
        assert non_delivery_after >= non_delivery_before + 2
    finally:
        _stop_proc(ag_proc)
        _stop_proc(gw_proc)
        receiver.close()
        if unix_sock is not None:
            unix_sock.unlink(missing_ok=True)
