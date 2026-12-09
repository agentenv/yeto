#!/usr/bin/env python3
"""Reproducible loopback / simulated-WAN benchmark suite for outbound-mtls-fabric.

Measures four quantitative metrics across real Rust binaries (``yeto-syncer``
and ``yeto-fabric``) and Python paths:

  (a) Legacy ``yeto/launch/nc/tunnel.py`` + ``relay.mjs`` pure-Python XOR/WS
      throughput vs native Rust ``yeto-fabric ws-relay`` + ``yeto-fabric proxy
      --outer-transport ws`` throughput (MB/s and speedup multiplier).
  (b) Plaintext ``yeto-syncer`` vs ``tokio-rustls`` TLS 1.3 mTLS ``yeto-syncer``
      throughput (both wire-speed multi-stream ``MSG_BW_PROBE`` and real
      two-island ``SyncerClient`` large-fragment training rounds), quantifying
      TLS 1.3 encryption overhead.
  (c) Zero Head-of-Line (HoL) blocking isolation: ``control`` pool probe
      latency (p50 / p99 / max ms) while ``bulk`` streams saturate the
      ``bulk`` pool over a 0-inbound outbound ``yeto-fabric`` tunnel.
  (d) Rolling graceful ``/drain`` on ``yeto-fabric``: zero interruption on an
      active in-flight SHA-256-verified stream while ``/healthz`` transitions
      to ``503 Draining`` and new stream requests immediately receive
      Pre-Dispatch ``FabricNonDeliveryError``.

Optional ``--rtt-ms <ms>`` inserts a portable user-space symmetric TCP delay
proxy (works on both Linux and macOS without root or netns) so WAN RTTs such as
50 ms can be reproduced anywhere.
"""

from __future__ import annotations

import argparse
from collections import deque
import contextlib
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from yeto.fabric_client import (
    FabricClient,
    FabricNonDeliveryError,
    build_agent_cmd,
    build_gateway_cmd,
    resolve_fabric_binary,
)
from yeto.fragments import build_layout
from yeto.launch.nc import tunnel as nc_tunnel
from yeto.protocol import DTYPE_F32, SyncerClient, SyncerTlsConfig
from yeto.tls_pki import RunCa, default_syncer_server_name
from yeto.wan_probe import probe_link

_SYNCER_PORT_RE = re.compile(r"syncer listening port=(\d+)")


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_tcp_ready(host: str, port: int, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.03)
    raise TimeoutError(f"{host}:{port} did not accept TCP connections within {timeout_s}s")


def _wait_until(predicate, *, timeout_s: float = 15.0, interval_s: float = 0.03) -> None:
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            if predicate():
                return
        except Exception as exc:
            last_err = exc
        time.sleep(interval_s)
    raise TimeoutError(f"condition not satisfied within {timeout_s}s (last_err={last_err!r})")


def _stop_proc(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return float(sorted_values[lo])
    frac = rank - lo
    return float(sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * frac)


def _resolve_binaries(
    *,
    fabric_bin: str | None,
    syncer_bin: str | None,
) -> tuple[Path, Path]:
    if fabric_bin:
        f_path = Path(fabric_bin).expanduser().resolve()
    else:
        res = resolve_fabric_binary(repo_root=REPO_ROOT, allow_local_build=False)
        if res.path is None or not res.path.is_file():
            raise FileNotFoundError(
                "yeto-fabric release binary not found; build it with: "
                "CARGO_BUILD_JOBS=2 cargo build --release --manifest-path syncer/Cargo.toml "
                "--bin yeto-syncer --bin yeto-fabric --locked"
            )
        f_path = res.path

    if syncer_bin:
        s_path = Path(syncer_bin).expanduser().resolve()
    else:
        candidates = (
            REPO_ROOT / "syncer" / "target" / "release" / "yeto-syncer",
            REPO_ROOT / "syncer" / "target" / "debug" / "yeto-syncer",
        )
        s_path = next((p for p in candidates if p.is_file()), candidates[0])
    if not f_path.is_file():
        raise FileNotFoundError(f"yeto-fabric binary not found: {f_path}")
    if not s_path.is_file():
        raise FileNotFoundError(
            f"yeto-syncer binary not found: {s_path}; build release binaries first"
        )
    return f_path, s_path


# ---------------------------------------------------------------------------
# Portable user-space RTT delay proxy (Linux & macOS, zero root privileges)
# ---------------------------------------------------------------------------


class _RttDelayProxy:
    """Transparent TCP proxy injecting symmetric one-way delay ``rtt_ms / 2``.

    Preserves byte ordering and half-close semantics while bounding in-flight
    buffered bytes per direction so TCP backpressure propagates naturally.
    """

    def __init__(self, target_host: str, target_port: int, rtt_ms: float) -> None:
        self._target = (target_host, int(target_port))
        self._half_rtt_s = max(0.0, float(rtt_ms) / 2000.0)
        self._max_queue_bytes = 16 * 1024 * 1024
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(("127.0.0.1", 0))
        self._srv.listen(64)
        self._srv.settimeout(0.2)
        self.port = int(self._srv.getsockname()[1])
        self._stop = threading.Event()
        self._conns: list[socket.socket] = []
        self._conns_lock = threading.Lock()
        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._accept_thread.start()

    def _register_conn(self, sock: socket.socket) -> None:
        with self._conns_lock:
            self._conns.append(sock)

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                client, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle_pair, args=(client,), daemon=True).start()

    def _handle_pair(self, client: socket.socket) -> None:
        try:
            upstream = socket.create_connection(self._target, timeout=5.0)
        except OSError:
            client.close()
            return
        for sock in (client, upstream):
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            self._register_conn(sock)

        t1 = threading.Thread(target=self._pump_delayed, args=(client, upstream), daemon=True)
        t2 = threading.Thread(target=self._pump_delayed, args=(upstream, client), daemon=True)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        for sock in (client, upstream):
            try:
                sock.close()
            except OSError:
                pass

    def _pump_delayed(self, src: socket.socket, dst: socket.socket) -> None:
        queue: deque[tuple[float, bytes | None]] = deque()
        queued_bytes = 0
        cond = threading.Condition()
        failed = False

        def writer() -> None:
            nonlocal queued_bytes, failed
            try:
                while True:
                    with cond:
                        while not queue and not failed:
                            cond.wait(timeout=0.1)
                            if self._stop.is_set() and not queue:
                                return
                        if failed:
                            return
                        deliver_at, payload = queue[0]
                        now = time.monotonic()
                        if deliver_at > now:
                            cond.wait(timeout=deliver_at - now)
                            continue
                        queue.popleft()
                        if payload is not None:
                            queued_bytes -= len(payload)
                        cond.notify_all()
                    if payload is None:
                        try:
                            dst.shutdown(socket.SHUT_WR)
                        except OSError:
                            pass
                        return
                    dst.sendall(payload)
            except OSError:
                with cond:
                    failed = True
                    cond.notify_all()

        wt = threading.Thread(target=writer, daemon=True)
        wt.start()
        try:
            while not self._stop.is_set():
                chunk = src.recv(65536)
                if not chunk:
                    break
                deliver_at = time.monotonic() + self._half_rtt_s
                with cond:
                    while queued_bytes >= self._max_queue_bytes and not failed and not self._stop.is_set():
                        cond.wait(timeout=0.05)
                    if failed or self._stop.is_set():
                        break
                    queue.append((deliver_at, chunk))
                    queued_bytes += len(chunk)
                    cond.notify_all()
        except OSError:
            pass
        finally:
            with cond:
                queue.append((time.monotonic() + self._half_rtt_s, None))
                cond.notify_all()
            wt.join(timeout=5.0)

    def close(self) -> None:
        self._stop.set()
        try:
            self._srv.close()
        except OSError:
            pass
        with self._conns_lock:
            for sock in self._conns:
                try:
                    sock.close()
                except OSError:
                    pass
            self._conns.clear()
        self._accept_thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Local benchmark target servers
# ---------------------------------------------------------------------------


class _Sha256SinkServer:
    """Accepts TCP connections, hashes ``expected_bytes``, replies with 64-byte hex SHA-256."""

    def __init__(self, expected_bytes: int | None = None) -> None:
        self._expected_bytes = expected_bytes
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

    def _handle(self, conn: socket.socket) -> None:
        with conn:
            try:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                hasher = hashlib.sha256()
                received = 0
                while True:
                    if self._expected_bytes is not None and received >= self._expected_bytes:
                        break
                    want = (
                        256 * 1024
                        if self._expected_bytes is None
                        else min(256 * 1024, self._expected_bytes - received)
                    )
                    chunk = conn.recv(want)
                    if not chunk:
                        break
                    hasher.update(chunk)
                    received += len(chunk)
                conn.sendall(hasher.hexdigest().encode("ascii"))
                try:
                    conn.shutdown(socket.SHUT_WR)
                except OSError:
                    pass
            except OSError:
                pass

    def close(self) -> None:
        self._stop.set()
        try:
            self._srv.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)


class _CountingSinkServer:
    """Reads until EOF on each connection and replies with 8-byte big-endian byte count."""

    def __init__(self) -> None:
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(("127.0.0.1", 0))
        self._srv.listen(64)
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
                buf = bytearray(256 * 1024)
                view = memoryview(buf)
                total = 0
                while True:
                    n = conn.recv_into(view)
                    if n == 0:
                        break
                    total += n
                conn.sendall(total.to_bytes(8, "big"))
            except OSError:
                pass

    def close(self) -> None:
        self._stop.set()
        try:
            self._srv.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)


class _PingEchoServer:
    """Echoes fixed 8-byte control probes immediately."""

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
                while True:
                    buf = bytearray()
                    while len(buf) < 8:
                        part = conn.recv(8 - len(buf))
                        if not part:
                            return
                        buf.extend(part)
                    conn.sendall(buf)
            except OSError:
                pass

    def close(self) -> None:
        self._stop.set()
        try:
            self._srv.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Benchmark (a): Legacy nc/tunnel.py + relay.mjs vs native yeto-fabric WS
# ---------------------------------------------------------------------------


@dataclass
class WsPathResult:
    impl: str
    total_bytes: int
    elapsed_s: float
    throughput_mb_s: float
    throughput_mib_s: float
    sha256_verified: bool


@dataclass
class WsComparisonResult:
    rtt_ms: float
    legacy: WsPathResult
    fabric_ws: WsPathResult
    speedup_x: float


def _make_pattern_chunk(size: int = 65536) -> bytes:
    seed = os.urandom(4096)
    repeats = (size + len(seed) - 1) // len(seed)
    return (seed * repeats)[:size]


def _bench_legacy_nc_ws(
    *,
    total_bytes: int,
    tmp_dir: Path,
    rtt_ms: float,
    node_bin: str | None,
) -> WsPathResult:
    chunk = _make_pattern_chunk(65536)
    assert total_bytes % len(chunk) == 0
    num_chunks = total_bytes // len(chunk)
    hasher = hashlib.sha256()
    for _ in range(num_chunks):
        hasher.update(chunk)
    expected_sha = hasher.hexdigest()

    sink = _Sha256SinkServer(expected_bytes=total_bytes)
    allow_file = tmp_dir / "legacy-allow"
    allow_file.write_text(f"127.0.0.1:{sink.port}\n", encoding="utf-8")

    relay_port = _free_tcp_port()
    relay_proc: subprocess.Popen | None = None
    rtt_proxy: _RttDelayProxy | None = None
    impl_name = "nc/tunnel.py + relay.mjs"

    resolved_node = node_bin or shutil.which("node")
    if not resolved_node:
        sink.close()
        raise RuntimeError(
            "node executable not found on PATH; install Node.js or pass --node-bin to benchmark relay.mjs"
        )

    try:
        env = dict(os.environ)
        env["RELAY_PORT"] = str(relay_port)
        env["RELAY_ALLOW"] = str(allow_file)
        relay_proc = subprocess.Popen(
            [resolved_node, str(nc_tunnel.RELAY_JS)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        _wait_tcp_ready("127.0.0.1", relay_port, timeout_s=10.0)

        dial_port = relay_port
        if rtt_ms > 0.0:
            rtt_proxy = _RttDelayProxy("127.0.0.1", relay_port, rtt_ms)
            dial_port = rtt_proxy.port

        endpoint = nc_tunnel.Endpoint(base_url=f"http://127.0.0.1:{dial_port}", cookie="gardengate_port=bench")
        in_r, in_w = os.pipe()
        out_r, out_w = os.pipe()
        pipe_err: list[BaseException] = []

        def _run_legacy_pipe() -> None:
            try:
                sock, rest = nc_tunnel.open_ws(endpoint, f"127.0.0.1:{sink.port}", timeout=15.0)
                with os.fdopen(in_r, "rb", buffering=0) as fin, os.fdopen(out_w, "wb", buffering=0) as fout:
                    nc_tunnel.pipe(sock, rest, stdin=fin, stdout=fout)
            except BaseException as exc:
                pipe_err.append(exc)
                for fd in (in_r, out_w):
                    try:
                        os.close(fd)
                    except OSError:
                        pass

        t0 = time.perf_counter()
        worker = threading.Thread(target=_run_legacy_pipe, daemon=True)
        worker.start()

        # Keep stdin open until the 64-byte SHA-256 reply arrives: nc/tunnel.py
        # sends WS Close (opcode 8) on stdin EOF, which makes relay.mjs tear
        # down the TCP socket immediately before reading the sink's response.
        writer = os.fdopen(in_w, "wb", buffering=0)
        try:
            for _ in range(num_chunks):
                writer.write(chunk)
            with os.fdopen(out_r, "rb", buffering=0) as reader:
                buf = bytearray()
                while len(buf) < 64:
                    part = reader.read(64 - len(buf))
                    if not part:
                        break
                    buf.extend(part)
                returned = buf.decode("ascii", errors="replace").strip()
        finally:
            writer.close()

        worker.join(timeout=30.0)
        elapsed_s = max(time.perf_counter() - t0, 1e-9)
        if pipe_err:
            raise RuntimeError(f"legacy nc/tunnel.py pipe failed: {pipe_err[0]!r}")
        sha_ok = returned == expected_sha
        if not sha_ok:
            raise AssertionError(
                f"legacy WS SHA-256 mismatch: expected {expected_sha}, got {returned!r}"
            )
        return WsPathResult(
            impl=impl_name,
            total_bytes=total_bytes,
            elapsed_s=round(elapsed_s, 6),
            throughput_mb_s=round(total_bytes / 1_000_000.0 / elapsed_s, 2),
            throughput_mib_s=round(total_bytes / (1024.0 * 1024.0) / elapsed_s, 2),
            sha256_verified=sha_ok,
        )
    finally:
        if rtt_proxy is not None:
            rtt_proxy.close()
        _stop_proc(relay_proc)
        sink.close()


def _bench_fabric_ws(
    *,
    fabric_bin: Path,
    total_bytes: int,
    tmp_dir: Path,
    rtt_ms: float,
) -> WsPathResult:
    chunk = _make_pattern_chunk(65536)
    assert total_bytes % len(chunk) == 0
    num_chunks = total_bytes // len(chunk)
    hasher = hashlib.sha256()
    for _ in range(num_chunks):
        hasher.update(chunk)
    expected_sha = hasher.hexdigest()

    sink = _Sha256SinkServer(expected_bytes=total_bytes)
    allow_file = tmp_dir / "fabric-ws-allow"
    allow_file.write_text(f"127.0.0.1:{sink.port}\n", encoding="utf-8")

    relay_port = _free_tcp_port()
    relay_proc: subprocess.Popen | None = None
    rtt_proxy: _RttDelayProxy | None = None
    try:
        relay_proc = subprocess.Popen(
            [
                str(fabric_bin),
                "ws-relay",
                "--listen",
                f"127.0.0.1:{relay_port}",
                "--allow-file",
                str(allow_file),
                "--ping-interval-s",
                "15",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        _wait_tcp_ready("127.0.0.1", relay_port, timeout_s=10.0)

        dial_port = relay_port
        if rtt_ms > 0.0:
            rtt_proxy = _RttDelayProxy("127.0.0.1", relay_port, rtt_ms)
            dial_port = rtt_proxy.port

        proxy_proc = subprocess.Popen(
            [
                str(fabric_bin),
                "proxy",
                "--outer-transport",
                "ws",
                "--stdio",
                "--ws-url",
                f"ws://127.0.0.1:{dial_port}/yeto",
                "--ws-target",
                f"127.0.0.1:{sink.port}",
                "--ws-ping-interval-s",
                "0",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proxy_proc.stdin is not None and proxy_proc.stdout is not None

        t0 = time.perf_counter()
        for _ in range(num_chunks):
            proxy_proc.stdin.write(chunk)
        proxy_proc.stdin.flush()
        proxy_proc.stdin.close()
        returned = proxy_proc.stdout.read().decode("ascii", errors="replace").strip()
        rc = proxy_proc.wait(timeout=60.0)
        elapsed_s = max(time.perf_counter() - t0, 1e-9)
        if rc != 0:
            stderr = proxy_proc.stderr.read().decode("utf-8", errors="replace") if proxy_proc.stderr else ""
            raise RuntimeError(f"yeto-fabric proxy ws failed (rc={rc}): {stderr[-500:]}")
        sha_ok = returned == expected_sha
        if not sha_ok:
            raise AssertionError(
                f"fabric WS SHA-256 mismatch: expected {expected_sha}, got {returned!r}"
            )
        return WsPathResult(
            impl="yeto-fabric ws-relay + proxy --outer-transport ws",
            total_bytes=total_bytes,
            elapsed_s=round(elapsed_s, 6),
            throughput_mb_s=round(total_bytes / 1_000_000.0 / elapsed_s, 2),
            throughput_mib_s=round(total_bytes / (1024.0 * 1024.0) / elapsed_s, 2),
            sha256_verified=sha_ok,
        )
    finally:
        if rtt_proxy is not None:
            rtt_proxy.close()
        _stop_proc(relay_proc)
        sink.close()


def run_bench_ws(
    *,
    fabric_bin: Path,
    tmp_dir: Path,
    legacy_mib: int,
    fabric_ws_mib: int,
    rtt_ms: float,
    node_bin: str | None,
) -> WsComparisonResult:
    legacy = _bench_legacy_nc_ws(
        total_bytes=legacy_mib * 1024 * 1024,
        tmp_dir=tmp_dir,
        rtt_ms=rtt_ms,
        node_bin=node_bin,
    )
    native = _bench_fabric_ws(
        fabric_bin=fabric_bin,
        total_bytes=fabric_ws_mib * 1024 * 1024,
        tmp_dir=tmp_dir,
        rtt_ms=rtt_ms,
    )
    speedup = native.throughput_mb_s / max(legacy.throughput_mb_s, 1e-9)
    return WsComparisonResult(
        rtt_ms=rtt_ms,
        legacy=legacy,
        fabric_ws=native,
        speedup_x=round(speedup, 2),
    )


# ---------------------------------------------------------------------------
# Benchmark (b): Plaintext yeto-syncer vs tokio-rustls TLS 1.3 mTLS yeto-syncer
# ---------------------------------------------------------------------------


@dataclass
class SyncerModeResult:
    mode: str
    streams: int
    bytes_per_direction: int
    upload_mb_s: float
    download_mb_s: float
    combined_mb_s: float
    upload_s: float
    download_s: float
    dual_island_steps: int
    dual_island_payload_bytes: int
    dual_island_elapsed_s: float
    dual_island_mb_s: float


@dataclass
class SyncerComparisonResult:
    rtt_ms: float
    plain: SyncerModeResult
    mtls: SyncerModeResult
    bw_probe_upload_overhead_pct: float
    bw_probe_download_overhead_pct: float
    bw_probe_combined_overhead_pct: float
    dual_island_overhead_pct: float


def _start_syncer_proc(
    *,
    syncer_bin: Path,
    tmp_dir: Path,
    name: str,
    learners: int,
    quorum: int,
    total_steps: int,
    mtls_run_ca: RunCa | None,
) -> tuple[subprocess.Popen, int, Path, Any]:
    cmd = [
        str(syncer_bin),
        "--port",
        "0",
        "--learners",
        str(learners),
        "--quorum",
        str(quorum),
        "--grace-ms",
        "20",
        "--min-round-interval-ms",
        "0",
        "--sync-interval-steps",
        "0",
        "--total-steps",
        str(total_steps),
        "--pipeline",
        "2",
    ]
    if mtls_run_ca is not None:
        srv_mat = mtls_run_ca.issue_leaf("syncer", "actor")
        srv_files = srv_mat.write_files(
            tmp_dir / f"{name}-tls",
            ca_filename="ca.crt",
            cert_filename="syncer.crt",
            key_filename="syncer.key",
        )
        cmd.extend([
            "--tls-mode",
            "mtls",
            "--tls-ca",
            str(srv_files.ca_path),
            "--tls-cert",
            str(srv_files.cert_path),
            "--tls-key",
            str(srv_files.key_path),
            "--tls-run-id",
            mtls_run_ca.run_id,
            "--tls-auth-only",
        ])
    else:
        cmd.append("--allow-unauthenticated-islands")

    log_path = tmp_dir / f"{name}.log"
    log_fh = open(log_path, "w", encoding="utf-8")
    env = dict(os.environ)
    env.setdefault("TOKIO_WORKER_THREADS", "4")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)

    deadline = time.monotonic() + 15.0
    port: int | None = None
    while time.monotonic() < deadline:
        if log_path.is_file():
            text = log_path.read_text(encoding="utf-8", errors="replace")
            m = _SYNCER_PORT_RE.search(text)
            if m:
                port = int(m.group(1))
                break
        if proc.poll() is not None:
            text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
            log_fh.close()
            raise RuntimeError(f"yeto-syncer ({name}) exited early ({proc.returncode}): {text[-1000:]}")
        time.sleep(0.02)
    if port is None:
        _stop_proc(proc)
        log_fh.close()
        raise TimeoutError(f"yeto-syncer ({name}) did not report listening port")
    return proc, port, log_path, log_fh


def _bench_one_syncer_mode(
    *,
    syncer_bin: Path,
    tmp_dir: Path,
    mode: str,
    probe_streams: int,
    probe_mib_per_dir: int,
    dual_island_steps: int,
    dual_island_frag_mib: int,
    rtt_ms: float,
) -> SyncerModeResult:
    run_ca = RunCa.create(f"bench-syncer-{mode}") if mode == "mtls" else None
    server_name = default_syncer_server_name(run_ca.run_id) if run_ca is not None else None

    proc, port, _, log_fh = _start_syncer_proc(
        syncer_bin=syncer_bin,
        tmp_dir=tmp_dir,
        name=f"syncer-{mode}",
        learners=2,
        quorum=2,
        total_steps=dual_island_steps,
        mtls_run_ca=run_ca,
    )
    rtt_proxy: _RttDelayProxy | None = None
    learners: list[SyncerClient] = []
    try:
        dial_addr = ("127.0.0.1", port)
        if rtt_ms > 0.0:
            rtt_proxy = _RttDelayProxy("127.0.0.1", port, rtt_ms)
            dial_addr = ("127.0.0.1", rtt_proxy.port)

        probe_tls = (
            SyncerTlsConfig.from_material(run_ca.issue_leaf("learner", 0), server_name=server_name)
            if run_ca is not None
            else None
        )
        # 1. Multi-stream wire-speed MSG_BW_PROBE measurement.
        probe_bytes = probe_mib_per_dir * 1024 * 1024
        probe_res = probe_link(
            dial_addr,
            streams=probe_streams,
            bytes_per_direction=probe_bytes,
            key=None,
            timeout=60.0,
            tls_config=probe_tls,
        )
        if probe_res.error is not None:
            raise RuntimeError(f"syncer ({mode}) bw_probe failed: {probe_res.error}")
        combined_s = max(probe_res.upload_seconds + probe_res.download_seconds, 1e-9)
        combined_mb_s = (probe_res.upload_bytes + probe_res.download_bytes) / 1_000_000.0 / combined_s

        # 2. Real two-island SyncerClient large-fragment push/merge/bcast rounds.
        num_frags = 2
        params_per_frag = (dual_island_frag_mib * 1024 * 1024) // 4  # float32
        layout = build_layout([(f"layer.{i}.w", params_per_frag) for i in range(num_frags)], num_frags)
        init_bytes = np.ones(params_per_frag, dtype=np.float32).tobytes()
        delta_bytes = np.full(params_per_frag, 0.01, dtype=np.float32).tobytes()
        frag_nbytes = len(delta_bytes)

        for lid in (0, 1):
            l_tls = (
                SyncerTlsConfig.from_material(run_ca.issue_leaf("learner", lid), server_name=server_name)
                if run_ca is not None
                else None
            )
            cli = SyncerClient(
                dial_addr,
                learner_id=lid,
                layout=layout,
                dtype=DTYPE_F32,
                num_streams=4,
                connect_timeout=20.0,
                max_reconnects=3,
                tls_config=l_tls,
            )
            cli.start()
            learners.append(cli)

        for fid in range(num_frags):
            learners[0].send_init(fid, init_bytes)

        versions: list[dict[int, int]] = [{}, {}]
        deadline = time.monotonic() + 30.0
        for idx, cli in enumerate(learners):
            while len(versions[idx]) < num_frags:
                cli.check_health()
                for bcast in cli.drain_updates():
                    versions[idx][bcast.fragment_id] = bcast.version
                if len(versions[idx]) >= num_frags:
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"syncer ({mode}) learner {idx} timed out waiting for init cut")
                time.sleep(0.005)
            cli.mark_initial_cut_received()

        # Run dual-island outer steps concurrently across both learners.
        island_bytes = [0, 0]
        island_errors: list[BaseException] = []
        t0 = time.perf_counter()

        def _drive_island(idx: int, cli: SyncerClient) -> None:
            try:
                step_deadline = time.monotonic() + 90.0
                pushed = 0
                bcasts = 0
                while True:
                    cli.check_health()
                    progressed = False
                    for req in cli.drain_pulls():
                        cli.push_fragment(
                            req.fragment_id,
                            req.global_step,
                            req.round_attempt,
                            versions[idx][req.fragment_id],
                            pushed + 1,
                            1,
                            64,
                            delta_bytes,
                        )
                        pushed += 1
                        progressed = True
                    for bcast in cli.drain_updates():
                        versions[idx][bcast.fragment_id] = bcast.version
                        bcasts += 1
                        progressed = True
                    if cli.finalizing.is_set():
                        manifest, final_frags = cli.wait_for_final_fragments(timeout=30.0)
                        assert len(final_frags) == num_frags
                        cli.acknowledge_finalization(manifest, timeout=30.0)
                        bcasts += len(final_frags)
                        break
                    if time.monotonic() >= step_deadline:
                        raise TimeoutError(
                            f"syncer ({mode}) learner {idx} stalled: pushed={pushed}, bcasts={bcasts}"
                        )
                    if not progressed:
                        time.sleep(0.001)
                island_bytes[idx] = (pushed + bcasts) * frag_nbytes
            except BaseException as exc:
                island_errors.append(exc)

        threads = [
            threading.Thread(target=_drive_island, args=(i, cli), daemon=True)
            for i, cli in enumerate(learners)
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=100.0)
        dual_elapsed_s = max(time.perf_counter() - t0, 1e-9)
        if island_errors:
            raise RuntimeError(f"syncer ({mode}) dual-island error: {island_errors[0]!r}")
        rc = proc.wait(timeout=20.0)
        if rc != 0:
            raise RuntimeError(f"syncer ({mode}) exited with code {rc}")
        dual_total_bytes = sum(island_bytes)
        dual_mb_s = dual_total_bytes / 1_000_000.0 / dual_elapsed_s

        return SyncerModeResult(
            mode=mode,
            streams=probe_streams,
            bytes_per_direction=probe_bytes,
            upload_mb_s=round(probe_res.upload_mbps, 2),
            download_mb_s=round(probe_res.download_mbps, 2),
            combined_mb_s=round(combined_mb_s, 2),
            upload_s=round(probe_res.upload_seconds, 6),
            download_s=round(probe_res.download_seconds, 6),
            dual_island_steps=dual_island_steps,
            dual_island_payload_bytes=dual_total_bytes,
            dual_island_elapsed_s=round(dual_elapsed_s, 6),
            dual_island_mb_s=round(dual_mb_s, 2),
        )
    finally:
        for cli in learners:
            try:
                cli.close()
            except Exception:
                pass
        if rtt_proxy is not None:
            rtt_proxy.close()
        _stop_proc(proc)
        log_fh.close()


def run_bench_syncer_mtls(
    *,
    syncer_bin: Path,
    tmp_dir: Path,
    probe_streams: int,
    probe_mib_per_dir: int,
    dual_island_steps: int,
    dual_island_frag_mib: int,
    rtt_ms: float,
) -> SyncerComparisonResult:
    plain = _bench_one_syncer_mode(
        syncer_bin=syncer_bin,
        tmp_dir=tmp_dir,
        mode="plain",
        probe_streams=probe_streams,
        probe_mib_per_dir=probe_mib_per_dir,
        dual_island_steps=dual_island_steps,
        dual_island_frag_mib=dual_island_frag_mib,
        rtt_ms=rtt_ms,
    )
    mtls = _bench_one_syncer_mode(
        syncer_bin=syncer_bin,
        tmp_dir=tmp_dir,
        mode="mtls",
        probe_streams=probe_streams,
        probe_mib_per_dir=probe_mib_per_dir,
        dual_island_steps=dual_island_steps,
        dual_island_frag_mib=dual_island_frag_mib,
        rtt_ms=rtt_ms,
    )

    def _overhead_pct(base_mb_s: float, tls_mb_s: float) -> float:
        return round((1.0 - tls_mb_s / max(base_mb_s, 1e-9)) * 100.0, 2)

    return SyncerComparisonResult(
        rtt_ms=rtt_ms,
        plain=plain,
        mtls=mtls,
        bw_probe_upload_overhead_pct=_overhead_pct(plain.upload_mb_s, mtls.upload_mb_s),
        bw_probe_download_overhead_pct=_overhead_pct(plain.download_mb_s, mtls.download_mb_s),
        bw_probe_combined_overhead_pct=_overhead_pct(plain.combined_mb_s, mtls.combined_mb_s),
        dual_island_overhead_pct=_overhead_pct(plain.dual_island_mb_s, mtls.dual_island_mb_s),
    )


# ---------------------------------------------------------------------------
# Benchmark (c): Control pool latency under full bulk saturation (0 HoL)
# ---------------------------------------------------------------------------


@dataclass
class HolIsolationResult:
    rtt_ms: float
    bulk_streams: int
    bulk_conns: int
    control_conns: int
    bulk_total_bytes: int
    bulk_elapsed_s: float
    bulk_throughput_mb_s: float
    idle_probes: int
    idle_p50_ms: float
    idle_p99_ms: float
    idle_max_ms: float
    under_load_probes: int
    under_load_p50_ms: float
    under_load_p95_ms: float
    under_load_p99_ms: float
    under_load_max_ms: float
    rust_native_bench_mb_s: float | None


def _start_fabric_pair(
    *,
    fabric_bin: Path,
    tmp_dir: Path,
    run_id: str,
    node_id: str,
    services: list[str],
    control_conns: int,
    bulk_conns: int,
    drain_timeout_s: int,
    rtt_ms: float,
) -> tuple[subprocess.Popen, subprocess.Popen, FabricClient, Path, _RttDelayProxy | None]:
    ca = RunCa.create(run_id)
    gw_files = ca.issue_leaf("fabric-gateway", "gw-0").write_files(tmp_dir / f"{run_id}-gw-tls")
    ag_files = ca.issue_leaf("fabric-node", node_id).write_files(tmp_dir / f"{run_id}-ag-tls")

    gw_port = _free_tcp_port()
    admin_port = _free_tcp_port()
    unix_sock = Path(f"/tmp/yf-bench-{os.getpid()}-{secrets.token_hex(4)}.sock")

    gw_cmd = build_gateway_cmd(
        fabric_bin,
        listen=f"127.0.0.1:{gw_port}",
        tls_ca=gw_files.ca_path,
        tls_cert=gw_files.cert_path,
        tls_key=gw_files.key_path,
        run_id=run_id,
        bridge_unix=unix_sock,
        admin_listen=f"127.0.0.1:{admin_port}",
        drain_timeout_s=drain_timeout_s,
    )
    gw_proc = subprocess.Popen(gw_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    _wait_tcp_ready("127.0.0.1", gw_port, timeout_s=10.0)

    rtt_proxy: _RttDelayProxy | None = None
    agent_gw_port = gw_port
    if rtt_ms > 0.0:
        rtt_proxy = _RttDelayProxy("127.0.0.1", gw_port, rtt_ms)
        agent_gw_port = rtt_proxy.port

    ag_cmd = build_agent_cmd(
        fabric_bin,
        gateway=f"127.0.0.1:{agent_gw_port}",
        tls_ca=ag_files.ca_path,
        tls_cert=ag_files.cert_path,
        tls_key=ag_files.key_path,
        run_id=run_id,
        node_id=node_id,
        services=services,
        control_conns=control_conns,
        bulk_conns=bulk_conns,
        drain_timeout_s=drain_timeout_s,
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
    return gw_proc, ag_proc, client, unix_sock, rtt_proxy


def _measure_control_rtts(
    client: FabricClient,
    node_id: str,
    service: str,
    *,
    count: int | None = None,
    stop_event: threading.Event | None = None,
    spacing_s: float = 0.002,
) -> list[float]:
    rtts_ms: list[float] = []
    with client.open_stream(node_id, service, channel_class="control", timeout_s=15.0) as stream:
        seq = 0
        while True:
            if count is not None and seq >= count:
                break
            if stop_event is not None and stop_event.is_set():
                break
            seq += 1
            ping = seq.to_bytes(8, "big")
            t0 = time.perf_counter()
            stream.write_all(ping)
            pong = stream.read_exact(8)
            rtt_ms = (time.perf_counter() - t0) * 1000.0
            if pong != ping:
                raise AssertionError(f"control ping mismatch: sent {ping!r}, got {pong!r}")
            rtts_ms.append(rtt_ms)
            if spacing_s > 0:
                time.sleep(spacing_s)
    return rtts_ms


def run_bench_hol_isolation(
    *,
    fabric_bin: Path,
    tmp_dir: Path,
    bulk_streams: int,
    bulk_conns: int,
    control_conns: int,
    min_bulk_mib: int,
    min_load_s: float,
    rtt_ms: float,
) -> HolIsolationResult:
    sink = _CountingSinkServer()
    ping = _PingEchoServer()
    node_id = "hol-node-0"
    gw_proc: subprocess.Popen | None = None
    ag_proc: subprocess.Popen | None = None
    unix_sock: Path | None = None
    rtt_proxy: _RttDelayProxy | None = None
    try:
        gw_proc, ag_proc, client, unix_sock, rtt_proxy = _start_fabric_pair(
            fabric_bin=fabric_bin,
            tmp_dir=tmp_dir,
            run_id="bench-hol",
            node_id=node_id,
            services=[
                f"bulk-sink=127.0.0.1:{sink.port}:bulk",
                f"ctrl-ping=127.0.0.1:{ping.port}:control",
            ],
            control_conns=control_conns,
            bulk_conns=bulk_conns,
            drain_timeout_s=15,
            rtt_ms=rtt_ms,
        )

        # 1. Idle control-pool baseline.
        idle_count = 30 if rtt_ms > 0.0 else 60
        idle_rtts = sorted(
            _measure_control_rtts(
                client,
                node_id,
                "ctrl-ping",
                count=idle_count,
                spacing_s=0.001,
            )
        )

        # 2. Saturate bulk pool across `bulk_streams` concurrent workers while
        #    probing the physically isolated control pool continuously.
        chunk = _make_pattern_chunk(256 * 1024)
        min_bytes_per_stream = max(len(chunk), (min_bulk_mib * 1024 * 1024) // bulk_streams)
        start_barrier = threading.Barrier(bulk_streams + 1)
        bulk_done = threading.Event()
        bulk_totals = [0] * bulk_streams
        bulk_errors: list[BaseException] = []
        load_end_target = [0.0]

        def _bulk_worker(idx: int) -> None:
            try:
                with client.open_stream(
                    node_id, "bulk-sink", channel_class="bulk", timeout_s=60.0
                ) as stream:
                    start_barrier.wait(timeout=15.0)
                    sent = 0
                    while sent < min_bytes_per_stream or time.monotonic() < load_end_target[0]:
                        stream.write_all(chunk)
                        sent += len(chunk)
                    stream.shutdown_write()
                    ack = stream.read_exact(8)
                    remote_count = int.from_bytes(ack, "big")
                    if remote_count != sent:
                        raise AssertionError(f"bulk worker {idx} count mismatch: {sent} vs {remote_count}")
                    bulk_totals[idx] = remote_count
            except BaseException as exc:
                bulk_errors.append(exc)

        workers = [
            threading.Thread(target=_bulk_worker, args=(i,), daemon=True)
            for i in range(bulk_streams)
        ]
        for w in workers:
            w.start()

        load_rtts: list[float] = []
        ctrl_errors: list[BaseException] = []

        def _ctrl_prober() -> None:
            try:
                rtts = _measure_control_rtts(
                    client,
                    node_id,
                    "ctrl-ping",
                    stop_event=bulk_done,
                    spacing_s=0.002,
                )
                load_rtts.extend(rtts)
            except BaseException as exc:
                ctrl_errors.append(exc)

        # Synchronize bulk workers start, then launch control probes under active load.
        t_bulk_start = time.perf_counter()
        load_end_target[0] = time.monotonic() + min_load_s
        start_barrier.wait(timeout=15.0)

        ctrl_thread = threading.Thread(target=_ctrl_prober, daemon=True)
        ctrl_thread.start()

        for w in workers:
            w.join(timeout=120.0)
        bulk_elapsed_s = max(time.perf_counter() - t_bulk_start, 1e-9)
        bulk_done.set()
        ctrl_thread.join(timeout=15.0)

        if bulk_errors:
            raise RuntimeError(f"bulk saturation worker failed: {bulk_errors[0]!r}")
        if ctrl_errors:
            raise RuntimeError(f"control probe worker failed: {ctrl_errors[0]!r}")

        load_rtts.sort()
        total_bulk_bytes = sum(bulk_totals)
        bulk_mb_s = total_bulk_bytes / 1_000_000.0 / bulk_elapsed_s

        # 3. Optional Rust-native `yeto-fabric bench --json` loopback reference when rtt_ms == 0.
        native_mb_s: float | None = None
        if rtt_ms <= 0.0:
            res = subprocess.run(
                [
                    str(fabric_bin),
                    "bench",
                    "--bytes",
                    str(min_bulk_mib * 1024 * 1024),
                    "--streams",
                    str(bulk_streams),
                    "--bulk-conns",
                    str(bulk_conns),
                    "--control-conns",
                    str(control_conns),
                    "--json",
                ],
                capture_output=True,
                text=True,
                timeout=60.0,
                check=True,
            )
            native_doc = json.loads(res.stdout)
            native_mb_s = round(float(native_doc["throughput_mb_s"]), 2)

        return HolIsolationResult(
            rtt_ms=rtt_ms,
            bulk_streams=bulk_streams,
            bulk_conns=bulk_conns,
            control_conns=control_conns,
            bulk_total_bytes=total_bulk_bytes,
            bulk_elapsed_s=round(bulk_elapsed_s, 6),
            bulk_throughput_mb_s=round(bulk_mb_s, 2),
            idle_probes=len(idle_rtts),
            idle_p50_ms=round(_percentile(idle_rtts, 50.0), 3),
            idle_p99_ms=round(_percentile(idle_rtts, 99.0), 3),
            idle_max_ms=round(idle_rtts[-1] if idle_rtts else 0.0, 3),
            under_load_probes=len(load_rtts),
            under_load_p50_ms=round(_percentile(load_rtts, 50.0), 3),
            under_load_p95_ms=round(_percentile(load_rtts, 95.0), 3),
            under_load_p99_ms=round(_percentile(load_rtts, 99.0), 3),
            under_load_max_ms=round(load_rtts[-1] if load_rtts else 0.0, 3),
            rust_native_bench_mb_s=native_mb_s,
        )
    finally:
        if rtt_proxy is not None:
            rtt_proxy.close()
        _stop_proc(ag_proc)
        _stop_proc(gw_proc)
        sink.close()
        ping.close()
        if unix_sock is not None:
            try:
                unix_sock.unlink(missing_ok=True)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Benchmark (d): Rolling graceful /drain with 0 in-flight interruption
# ---------------------------------------------------------------------------


@dataclass
class GracefulDrainResult:
    rtt_ms: float
    inflight_bytes: int
    inflight_sha256_match: bool
    inflight_interrupted: bool
    healthz_status_before_drain: int
    healthz_status_after_drain: int
    new_stream_probes: int
    new_streams_rejected_non_delivery: int
    new_stream_reject_p50_ms: float
    new_stream_reject_max_ms: float
    gateway_exit_code: int
    drain_exit_s: float


def run_bench_graceful_drain(
    *,
    fabric_bin: Path,
    tmp_dir: Path,
    inflight_mib: int,
    rtt_ms: float,
) -> GracefulDrainResult:
    chunk = _make_pattern_chunk(65536)
    total_bytes = inflight_mib * 1024 * 1024
    assert total_bytes % len(chunk) == 0
    total_chunks = total_bytes // len(chunk)
    half_chunks = total_chunks // 2

    sink = _Sha256SinkServer(expected_bytes=total_bytes)
    node_id = "drain-node-0"
    gw_proc: subprocess.Popen | None = None
    ag_proc: subprocess.Popen | None = None
    unix_sock: Path | None = None
    rtt_proxy: _RttDelayProxy | None = None
    try:
        gw_proc, ag_proc, client, unix_sock, rtt_proxy = _start_fabric_pair(
            fabric_bin=fabric_bin,
            tmp_dir=tmp_dir,
            run_id="bench-drain",
            node_id=node_id,
            services=[f"sha-sink=127.0.0.1:{sink.port}:bulk"],
            control_conns=1,
            bulk_conns=2,
            drain_timeout_s=20,
            rtt_ms=rtt_ms,
        )

        status_before, health_before = client.healthz()
        assert status_before == 200 and health_before.get("draining") is False

        hasher = hashlib.sha256()
        inflight = client.open_stream(node_id, "sha-sink", channel_class="bulk", timeout_s=30.0)
        interrupted = False
        sha_match = False
        reject_latencies_ms: list[float] = []
        rejected_count = 0
        new_stream_probes = 5

        try:
            # Stream first half before drain trigger.
            for _ in range(half_chunks):
                inflight.write_all(chunk)
                hasher.update(chunk)

            # Trigger rolling drain via POST /drain.
            drain_resp = client.drain()
            assert drain_resp.get("draining") is True
            status_after, health_after = client.healthz()
            assert status_after == 503 and health_after.get("draining") is True

            # Verify new streams immediately receive Pre-Dispatch NonDelivery.
            for _ in range(new_stream_probes):
                t_rej = time.perf_counter()
                try:
                    unexpected = client.open_stream(node_id, "sha-sink", channel_class="bulk", timeout_s=5.0)
                    unexpected.close()
                except FabricNonDeliveryError:
                    reject_latencies_ms.append((time.perf_counter() - t_rej) * 1000.0)
                    rejected_count += 1

            # Stream remaining half on the pre-existing in-flight stream while draining.
            for _ in range(total_chunks - half_chunks):
                inflight.write_all(chunk)
                hasher.update(chunk)
            inflight.shutdown_write()
            remote_sha = inflight.read_exact(64).decode("ascii")
            sha_match = remote_sha == hasher.hexdigest()
        except Exception:
            interrupted = True
            raise
        finally:
            t_close = time.perf_counter()
            inflight.close()

        exit_code = gw_proc.wait(timeout=20.0)
        drain_exit_s = time.perf_counter() - t_close
        reject_latencies_ms.sort()

        return GracefulDrainResult(
            rtt_ms=rtt_ms,
            inflight_bytes=total_bytes,
            inflight_sha256_match=sha_match,
            inflight_interrupted=interrupted,
            healthz_status_before_drain=status_before,
            healthz_status_after_drain=status_after,
            new_stream_probes=new_stream_probes,
            new_streams_rejected_non_delivery=rejected_count,
            new_stream_reject_p50_ms=round(_percentile(reject_latencies_ms, 50.0), 3),
            new_stream_reject_max_ms=round(reject_latencies_ms[-1] if reject_latencies_ms else 0.0, 3),
            gateway_exit_code=exit_code,
            drain_exit_s=round(drain_exit_s, 6),
        )
    finally:
        if rtt_proxy is not None:
            rtt_proxy.close()
        _stop_proc(ag_proc)
        _stop_proc(gw_proc)
        sink.close()
        if unix_sock is not None:
            try:
                unix_sock.unlink(missing_ok=True)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Report formatting and CLI
# ---------------------------------------------------------------------------


def _format_table(report: dict[str, Any]) -> str:
    lines: list[str] = []
    meta = report["meta"]
    lines.append("=" * 88)
    lines.append(
        f"outbound-mtls-fabric Benchmark Summary  (mode={meta['mode']}, rtt_ms={meta['rtt_ms']})"
    )
    lines.append("=" * 88)

    if "ws_throughput" in report:
        ws = report["ws_throughput"]
        leg = ws["legacy"]
        nat = ws["fabric_ws"]
        lines.append("\n(a) WebSocket Relay Throughput: Legacy Python XOR/WS vs Native yeto-fabric WS")
        lines.append(f"  {'Path':<50} {'Bytes':>12} {'Elapsed':>9} {'MB/s':>10} {'SHA256':>8}")
        lines.append("  " + "-" * 93)
        lines.append(
            f"  {leg['impl']:<50} {leg['total_bytes']:>12,} {leg['elapsed_s']:>8.3f}s "
            f"{leg['throughput_mb_s']:>10.2f} {str(leg['sha256_verified']):>8}"
        )
        lines.append(
            f"  {nat['impl']:<50} {nat['total_bytes']:>12,} {nat['elapsed_s']:>8.3f}s "
            f"{nat['throughput_mb_s']:>10.2f} {str(nat['sha256_verified']):>8}"
        )
        lines.append(f"  => Speedup: {ws['speedup_x']:.2f}x")

    if "syncer_mtls" in report:
        sm = report["syncer_mtls"]
        pl = sm["plain"]
        mt = sm["mtls"]
        lines.append("\n(b) yeto-syncer Plaintext vs tokio-rustls TLS 1.3 mTLS")
        lines.append(
            f"  {'Mode':<10} {'Upload MB/s':>13} {'Download MB/s':>14} {'Combined MB/s':>14} "
            f"{'2-Island MB/s':>14}"
        )
        lines.append("  " + "-" * 70)
        lines.append(
            f"  {'plain':<10} {pl['upload_mb_s']:>13.2f} {pl['download_mb_s']:>14.2f} "
            f"{pl['combined_mb_s']:>14.2f} {pl['dual_island_mb_s']:>14.2f}"
        )
        lines.append(
            f"  {'mtls':<10} {mt['upload_mb_s']:>13.2f} {mt['download_mb_s']:>14.2f} "
            f"{mt['combined_mb_s']:>14.2f} {mt['dual_island_mb_s']:>14.2f}"
        )
        lines.append(
            f"  => TLS 1.3 overhead: upload={sm['bw_probe_upload_overhead_pct']:+.2f}%, "
            f"download={sm['bw_probe_download_overhead_pct']:+.2f}%, "
            f"combined={sm['bw_probe_combined_overhead_pct']:+.2f}%, "
            f"2-island={sm['dual_island_overhead_pct']:+.2f}%"
        )

    if "hol_isolation" in report:
        hol = report["hol_isolation"]
        lines.append("\n(c) Zero Head-of-Line Blocking: Control Pool RTT Under Bulk Saturation")
        lines.append(
            f"  Bulk load ({hol['bulk_streams']} streams / {hol['bulk_conns']} bulk conns): "
            f"{hol['bulk_total_bytes']:,} bytes in {hol['bulk_elapsed_s']:.3f}s => "
            f"{hol['bulk_throughput_mb_s']:.2f} MB/s"
            + (
                f" (rust-native bench: {hol['rust_native_bench_mb_s']:.2f} MB/s)"
                if hol["rust_native_bench_mb_s"] is not None
                else ""
            )
        )
        lines.append(
            f"  {'Condition':<16} {'Probes':>8} {'p50 (ms)':>10} {'p95 (ms)':>10} {'p99 (ms)':>10} {'max (ms)':>10}"
        )
        lines.append("  " + "-" * 68)
        lines.append(
            f"  {'idle':<16} {hol['idle_probes']:>8} {hol['idle_p50_ms']:>10.3f} {'-':>10} "
            f"{hol['idle_p99_ms']:>10.3f} {hol['idle_max_ms']:>10.3f}"
        )
        lines.append(
            f"  {'bulk saturated':<16} {hol['under_load_probes']:>8} {hol['under_load_p50_ms']:>10.3f} "
            f"{hol['under_load_p95_ms']:>10.3f} {hol['under_load_p99_ms']:>10.3f} {hol['under_load_max_ms']:>10.3f}"
        )

    if "graceful_drain" in report:
        dr = report["graceful_drain"]
        lines.append("\n(d) Rolling Graceful /drain: Zero In-Flight Drop + Immediate NonDelivery")
        lines.append(
            f"  in-flight stream: {dr['inflight_bytes']:,} bytes, "
            f"sha256_match={dr['inflight_sha256_match']}, interrupted={dr['inflight_interrupted']}"
        )
        lines.append(
            f"  /healthz transition: {dr['healthz_status_before_drain']} -> {dr['healthz_status_after_drain']}"
        )
        lines.append(
            f"  new streams rejected (NonDelivery): "
            f"{dr['new_streams_rejected_non_delivery']}/{dr['new_stream_probes']} "
            f"(p50={dr['new_stream_reject_p50_ms']:.3f} ms, max={dr['new_stream_reject_max_ms']:.3f} ms)"
        )
        lines.append(
            f"  gateway exit_code={dr['gateway_exit_code']}, drain_exit_s={dr['drain_exit_s']:.3f}s"
        )

    lines.append("=" * 88)
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproducible benchmark suite for outbound-mtls-fabric (C5a)."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run smaller payloads and shorter windows for fast verification.",
    )
    parser.add_argument(
        "--rtt-ms",
        type=float,
        default=0.0,
        help="Optional simulated round-trip time in milliseconds via portable user-space TCP proxy (e.g. 50).",
    )
    parser.add_argument(
        "--only",
        type=str,
        default="ws,syncer,hol,drain",
        help="Comma-separated subset of benchmarks to run: ws,syncer,hol,drain.",
    )
    parser.add_argument(
        "--fabric-bin",
        type=str,
        default=None,
        help="Explicit path to yeto-fabric binary (defaults to release build).",
    )
    parser.add_argument(
        "--syncer-bin",
        type=str,
        default=None,
        help="Explicit path to yeto-syncer binary (defaults to release build).",
    )
    parser.add_argument(
        "--node-bin",
        type=str,
        default=None,
        help="Explicit path to node executable for legacy relay.mjs.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit only machine-readable JSON to stdout.",
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Optional file path to write the full JSON benchmark report.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    selected = {part.strip().lower() for part in args.only.split(",") if part.strip()}
    valid = {"ws", "syncer", "hol", "drain"}
    unknown = selected - valid
    if unknown:
        raise SystemExit(f"unknown benchmark(s) in --only: {sorted(unknown)}")

    fabric_bin, syncer_bin = _resolve_binaries(
        fabric_bin=args.fabric_bin,
        syncer_bin=args.syncer_bin,
    )

    if args.quick:
        legacy_ws_mib = 4
        fabric_ws_mib = 16
        probe_mib_per_dir = 64
        dual_island_steps = 2
        dual_island_frag_mib = 2
        hol_min_bulk_mib = 64
        hol_min_load_s = 0.5
        drain_inflight_mib = 8
    else:
        legacy_ws_mib = 16
        fabric_ws_mib = 128
        probe_mib_per_dir = 256
        dual_island_steps = 4
        dual_island_frag_mib = 4
        hol_min_bulk_mib = 256
        hol_min_load_s = 1.2
        drain_inflight_mib = 32

    # Scale down per-stream sizes gracefully when simulating high WAN RTT so runs stay brisk.
    if args.rtt_ms > 0.0 and not args.quick:
        legacy_ws_mib = min(legacy_ws_mib, 4)
        fabric_ws_mib = min(fabric_ws_mib, 16)
        probe_mib_per_dir = min(probe_mib_per_dir, 32)
        dual_island_steps = min(dual_island_steps, 2)
        dual_island_frag_mib = min(dual_island_frag_mib, 2)
        hol_min_bulk_mib = min(hol_min_bulk_mib, 32)
        drain_inflight_mib = min(drain_inflight_mib, 8)

    report: dict[str, Any] = {
        "meta": {
            "mode": "quick" if args.quick else "full",
            "rtt_ms": float(args.rtt_ms),
            "fabric_bin": str(fabric_bin),
            "syncer_bin": str(syncer_bin),
            "benchmarks": sorted(selected),
        }
    }

    with tempfile.TemporaryDirectory(prefix="yeto-c5a-bench-") as tmp_str:
        tmp_dir = Path(tmp_str)
        out_ctx = contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()
        with out_ctx:
            if "ws" in selected:
                report["ws_throughput"] = asdict(
                    run_bench_ws(
                        fabric_bin=fabric_bin,
                        tmp_dir=tmp_dir,
                        legacy_mib=legacy_ws_mib,
                        fabric_ws_mib=fabric_ws_mib,
                        rtt_ms=args.rtt_ms,
                        node_bin=args.node_bin,
                    )
                )
            if "syncer" in selected:
                report["syncer_mtls"] = asdict(
                    run_bench_syncer_mtls(
                        syncer_bin=syncer_bin,
                        tmp_dir=tmp_dir,
                        probe_streams=4,
                        probe_mib_per_dir=probe_mib_per_dir,
                        dual_island_steps=dual_island_steps,
                        dual_island_frag_mib=dual_island_frag_mib,
                        rtt_ms=args.rtt_ms,
                    )
                )
            if "hol" in selected:
                report["hol_isolation"] = asdict(
                    run_bench_hol_isolation(
                        fabric_bin=fabric_bin,
                        tmp_dir=tmp_dir,
                        bulk_streams=4,
                        bulk_conns=4,
                        control_conns=2,
                        min_bulk_mib=hol_min_bulk_mib,
                        min_load_s=hol_min_load_s,
                        rtt_ms=args.rtt_ms,
                    )
                )
            if "drain" in selected:
                report["graceful_drain"] = asdict(
                    run_bench_graceful_drain(
                        fabric_bin=fabric_bin,
                        tmp_dir=tmp_dir,
                        inflight_mib=drain_inflight_mib,
                        rtt_ms=args.rtt_ms,
                    )
                )

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(_format_table(report))
        print("\nJSON Summary:")
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
