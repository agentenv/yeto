"""Python stream-channel client and three-tier binary resolver for ``yeto-fabric``.

This module freezes the Python side of the ``yeto-fabric`` stream channel
contract consumed by downstream streaming components (including direct weight
streaming) and provides SHA-256-verified binary distribution across three tiers:

1. Prebuilt static binary cache (``~/.yeto/bin/<version>/<target>/yeto-fabric``)
   or run object store (``<prefix>/_bin/<sha256>/yeto-fabric``) with mandatory
   SHA-256 verification before execution.
2. Local same-architecture ``cargo build --release`` (or existing release binary).
3. Remote source-build fallback plan when cross-architecture prebuilt artifacts
   are unavailable.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import platform
import secrets
import shutil
import socket
import stat
import struct
import subprocess
from typing import Any, Mapping, Sequence
import urllib.error
import urllib.request

DEFAULT_FABRIC_VERSION = "0.1.0"
DEFAULT_BRIDGE_FRAME_MAX_BYTES = 64 * 1024
DEFAULT_CONTROL_NOTSENT_LOWAT = 64 * 1024
DEFAULT_BULK_NOTSENT_LOWAT = 128 * 1024
VALID_CHANNEL_CLASSES = frozenset({"control", "bulk"})


class FabricError(RuntimeError):
    """Base error raised by ``yeto.fabric_client``."""


class FabricNonDeliveryError(FabricError):
    """Pre-Dispatch error: the request never reached the target service.

    Callers may safely retry or fail over to another healthy node.
    """


class FabricUnauthorizedError(FabricError):
    """Authorization or service allowlist rejection (non-retryable)."""


class FabricTransportError(FabricError):
    """Post-Dispatch transport failure on an already-opened stream."""


class FabricBinaryVerificationError(FabricError):
    """Raised when a prebuilt ``yeto-fabric`` binary fails SHA-256 verification."""


@dataclass(frozen=True)
class NodePoolStatus:
    """Snapshot of a registered remote node's reverse pools on the gateway."""

    node_id: str
    control_conns: int
    control_healthy_conns: int
    bulk_conns: int
    bulk_healthy_conns: int
    draining_conns: int
    active_streams: int
    services: tuple[str, ...]
    last_seen_unix_ms: int
    bytes_tx: int
    bytes_rx: int

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "NodePoolStatus":
        return cls(
            node_id=str(data["node_id"]),
            control_conns=int(data.get("control_conns", 0)),
            control_healthy_conns=int(data.get("control_healthy_conns", 0)),
            bulk_conns=int(data.get("bulk_conns", 0)),
            bulk_healthy_conns=int(data.get("bulk_healthy_conns", 0)),
            draining_conns=int(data.get("draining_conns", 0)),
            active_streams=int(data.get("active_streams", 0)),
            services=tuple(str(s) for s in data.get("services", ())),
            last_seen_unix_ms=int(data.get("last_seen_unix_ms", 0)),
            bytes_tx=int(data.get("bytes_tx", 0)),
            bytes_rx=int(data.get("bytes_rx", 0)),
        )


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    received = 0
    while received < n:
        chunk_len = sock.recv_into(view[received:], n - received)
        if chunk_len == 0:
            raise EOFError(f"unexpected EOF after {received}/{n} bytes")
        received += chunk_len
    return bytes(buf)


def _write_json_frame(sock: socket.socket, payload: Mapping[str, Any]) -> None:
    encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if len(encoded) > DEFAULT_BRIDGE_FRAME_MAX_BYTES:
        raise FabricError(
            f"bridge control frame size {len(encoded)} exceeds {DEFAULT_BRIDGE_FRAME_MAX_BYTES}"
        )
    sock.sendall(struct.pack("!I", len(encoded)) + encoded)


def _read_json_frame(sock: socket.socket) -> dict[str, Any]:
    raw_len = _recv_exact(sock, 4)
    (length,) = struct.unpack("!I", raw_len)
    if length == 0 or length > DEFAULT_BRIDGE_FRAME_MAX_BYTES:
        raise FabricError(f"invalid bridge frame length {length}")
    raw = _recv_exact(sock, length)
    parsed = json.loads(raw.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise FabricError("bridge control frame must decode to a JSON object")
    return parsed


class FabricStream:
    """Authenticated full-duplex byte stream opened via ``FabricClient.open_stream``.

    Payloads are transported verbatim with zero framing or parsing overhead once
    the bridge handshake completes. Both blocking and ``asyncio`` helpers are
    exposed so trainers, gateways, and tests can share one stream contract.
    """

    def __init__(
        self,
        sock: socket.socket,
        *,
        node_id: str,
        service: str,
        channel_class: str,
        metadata: Mapping[str, str] | None = None,
    ) -> None:
        self._sock: socket.socket | None = sock
        self.node_id = node_id
        self.service = service
        self.channel_class = channel_class
        self.metadata: dict[str, str] = dict(metadata or {})
        self.bytes_sent: int = 0
        self.bytes_received: int = 0
        self._closed: bool = False

    def _require_sock(self) -> socket.socket:
        if self._closed or self._sock is None:
            raise FabricTransportError("fabric stream is already closed")
        return self._sock

    def settimeout(self, timeout_s: float | None) -> None:
        self._require_sock().settimeout(timeout_s)

    def read(self, size: int = 65536) -> bytes:
        """Read up to ``size`` bytes, returning ``b''`` on clean remote EOF."""
        sock = self._require_sock()
        try:
            if size < 0:
                chunks: list[bytes] = []
                while True:
                    part = sock.recv(65536)
                    if not part:
                        break
                    self.bytes_received += len(part)
                    chunks.append(part)
                return b"".join(chunks)
            data = sock.recv(size)
        except OSError as exc:
            raise FabricTransportError(f"fabric stream read failed: {exc}") from exc
        self.bytes_received += len(data)
        return data

    def read_exact(self, n: int) -> bytes:
        """Read exactly ``n`` bytes or raise ``FabricTransportError`` on early EOF."""
        sock = self._require_sock()
        try:
            data = _recv_exact(sock, n)
        except (EOFError, OSError) as exc:
            raise FabricTransportError(f"fabric stream read_exact({n}) failed: {exc}") from exc
        self.bytes_received += len(data)
        return data

    def write(self, data: bytes | bytearray | memoryview) -> int:
        """Write ``data`` to the stream and return the number of bytes written."""
        sock = self._require_sock()
        view = memoryview(data)
        if not view:
            return 0
        try:
            sent = sock.send(view)
        except OSError as exc:
            raise FabricTransportError(f"fabric stream write failed: {exc}") from exc
        self.bytes_sent += sent
        return sent

    def write_all(self, data: bytes | bytearray | memoryview) -> int:
        """Write all bytes in ``data`` to the stream."""
        sock = self._require_sock()
        view = memoryview(data)
        total = len(view)
        if total == 0:
            return 0
        try:
            sock.sendall(view)
        except OSError as exc:
            raise FabricTransportError(f"fabric stream write_all failed: {exc}") from exc
        self.bytes_sent += total
        return total

    def flush(self) -> None:
        """No-op for unbuffered socket streams; validates stream is still open."""
        self._require_sock()

    def shutdown_write(self) -> None:
        """Half-close the write side so the remote service observes clean EOF."""
        sock = self._require_sock()
        try:
            sock.shutdown(socket.SHUT_WR)
        except OSError as exc:
            raise FabricTransportError(f"fabric stream shutdown_write failed: {exc}") from exc

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            sock = self._sock
            self._sock = None
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass

    async def aread(self, size: int = 65536) -> bytes:
        return await asyncio.to_thread(self.read, size)

    async def aread_exact(self, n: int) -> bytes:
        return await asyncio.to_thread(self.read_exact, n)

    async def awrite_all(self, data: bytes | bytearray | memoryview) -> int:
        return await asyncio.to_thread(self.write_all, bytes(data))

    async def ashutdown_write(self) -> None:
        await asyncio.to_thread(self.shutdown_write)

    async def aclose(self) -> None:
        await asyncio.to_thread(self.close)

    def __enter__(self) -> "FabricStream":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    async def __aenter__(self) -> "FabricStream":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.aclose()


class FabricClient:
    """Client bridge to a local ``yeto-fabric gateway`` instance.

    Connects over a ``0600`` Unix Domain Socket (preferred) or loopback TCP
    bridge for data streams, and queries ``/nodes``, ``/metrics``, ``/healthz``,
    and ``POST /drain`` over the gateway's local admin HTTP endpoint.
    """

    def __init__(
        self,
        *,
        bridge_unix_path: Path | str | None = None,
        bridge_tcp_addr: tuple[str, int] | None = None,
        admin_url: str | None = None,
        verify_unix_socket_mode: bool = True,
    ) -> None:
        if bridge_unix_path is None and bridge_tcp_addr is None:
            raise ValueError("either bridge_unix_path or bridge_tcp_addr must be provided")
        self.bridge_unix_path = Path(bridge_unix_path) if bridge_unix_path is not None else None
        self.bridge_tcp_addr = bridge_tcp_addr
        self.admin_url = admin_url.rstrip("/") if admin_url else None
        self.verify_unix_socket_mode = verify_unix_socket_mode

    def _connect_bridge(self, timeout_s: float) -> socket.socket:
        if self.bridge_unix_path is not None:
            if not hasattr(socket, "AF_UNIX"):
                raise FabricNonDeliveryError("Unix Domain Sockets are unavailable on this platform")
            try:
                st = os.stat(self.bridge_unix_path)
            except OSError as exc:
                raise FabricNonDeliveryError(
                    f"fabric Unix bridge socket {self.bridge_unix_path} unavailable: {exc}"
                ) from exc
            if self.verify_unix_socket_mode:
                mode = stat.S_IMODE(st.st_mode)
                if mode & 0o077:
                    raise FabricUnauthorizedError(
                        f"refusing insecure Unix bridge socket {self.bridge_unix_path} with mode {mode:o} (expected 0600)"
                    )
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(timeout_s)
            try:
                sock.connect(str(self.bridge_unix_path))
                return sock
            except OSError as exc:
                sock.close()
                raise FabricNonDeliveryError(
                    f"failed connecting to fabric Unix bridge {self.bridge_unix_path}: {exc}"
                ) from exc

        assert self.bridge_tcp_addr is not None
        host, port = self.bridge_tcp_addr
        try:
            sock = socket.create_connection((host, int(port)), timeout=timeout_s)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            return sock
        except OSError as exc:
            raise FabricNonDeliveryError(
                f"failed connecting to fabric TCP bridge {host}:{port}: {exc}"
            ) from exc

    def open_stream(
        self,
        node_id: str,
        service: str,
        *,
        channel_class: str = "bulk",
        metadata: Mapping[str, str] | None = None,
        timeout_s: float = 30.0,
    ) -> FabricStream:
        """Open an authenticated bidirectional byte stream to ``(node_id, service)``."""
        norm_class = channel_class.strip().lower()
        if norm_class == "data":
            norm_class = "bulk"
        if norm_class not in VALID_CHANNEL_CLASSES:
            raise ValueError(
                f"invalid channel_class {channel_class!r}: expected 'control' or 'bulk'"
            )
        clean_meta = {str(k): str(v) for k, v in (metadata or {}).items()}
        sock = self._connect_bridge(timeout_s)
        try:
            _write_json_frame(
                sock,
                {
                    "node_id": str(node_id),
                    "service": str(service),
                    "channel_class": norm_class,
                    "metadata": clean_meta,
                },
            )
            resp = _read_json_frame(sock)
        except (EOFError, OSError, FabricError) as exc:
            sock.close()
            raise FabricNonDeliveryError(
                f"bridge handshake failed before dispatch: {exc}"
            ) from exc

        if not resp.get("ok"):
            sock.close()
            kind = str(resp.get("error_kind") or "non_delivery")
            reason = str(resp.get("reason") or "stream open rejected")
            if kind == "unauthorized":
                raise FabricUnauthorizedError(reason)
            if kind == "transport_reset":
                raise FabricTransportError(reason)
            raise FabricNonDeliveryError(reason)

        sock.settimeout(timeout_s)
        return FabricStream(
            sock,
            node_id=str(node_id),
            service=str(service),
            channel_class=norm_class,
            metadata=clean_meta,
        )

    def _admin_request(
        self,
        path: str,
        *,
        method: str = "GET",
        timeout_s: float = 5.0,
    ) -> tuple[int, dict[str, Any]]:
        if not self.admin_url:
            raise FabricError("admin_url is not configured on FabricClient")
        req = urllib.request.Request(f"{self.admin_url}{path}", method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                status = int(resp.status)
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            raw = exc.read().decode("utf-8", errors="replace")
        except OSError as exc:
            raise FabricTransportError(f"admin request {method} {path} failed: {exc}") from exc
        data = json.loads(raw) if raw.strip() else {}
        if not isinstance(data, dict):
            raise FabricTransportError(f"unexpected non-object admin JSON from {path}")
        return status, data

    def list_nodes(self, *, timeout_s: float = 5.0) -> list[NodePoolStatus]:
        """Return live pool status for all nodes registered on the gateway."""
        _, payload = self._admin_request("/nodes", timeout_s=timeout_s)
        raw_nodes = payload.get("nodes", [])
        return [NodePoolStatus.from_dict(item) for item in raw_nodes]

    def metrics(self, *, timeout_s: float = 5.0) -> dict[str, Any]:
        """Return structured JSON metrics from ``GET /metrics``."""
        _, payload = self._admin_request("/metrics", timeout_s=timeout_s)
        return payload

    def healthz(self, *, timeout_s: float = 5.0) -> tuple[int, dict[str, Any]]:
        """Query ``GET /healthz``, returning ``(http_status, json_body)``."""
        return self._admin_request("/healthz", timeout_s=timeout_s)

    def drain(self, *, timeout_s: float = 5.0) -> dict[str, Any]:
        """Trigger graceful drain via ``POST /drain``."""
        _, payload = self._admin_request("/drain", method="POST", timeout_s=timeout_s)
        return payload


# ---------------------------------------------------------------------------
# Three-tier binary distribution and SHA-256 verification
# ---------------------------------------------------------------------------


def default_cache_dir() -> Path:
    """Return default local prebuilt cache directory (``~/.yeto/bin``)."""
    override = os.environ.get("YETO_FABRIC_CACHE_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".yeto" / "bin"


def host_target_triple() -> str:
    """Return canonical target triple for the current host machine."""
    sys_name = platform.system().lower()
    machine = platform.machine().lower()
    arch_map = {
        "x86_64": "x86_64",
        "amd64": "x86_64",
        "aarch64": "aarch64",
        "arm64": "aarch64",
    }
    arch = arch_map.get(machine, machine)
    if sys_name == "linux":
        return f"{arch}-unknown-linux-musl"
    if sys_name == "darwin":
        return f"{arch}-apple-darwin"
    return f"{arch}-{sys_name}"


def compute_file_sha256(path: Path | str) -> str:
    """Return lowercase hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(256 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_binary_sha256(path: Path | str, expected_sha256: str) -> str:
    """Verify a binary file's SHA-256 digest; raise on mismatch."""
    expected = expected_sha256.strip().lower()
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise FabricBinaryVerificationError(
            f"invalid expected SHA-256 digest: {expected_sha256!r}"
        )
    actual = compute_file_sha256(path)
    if actual != expected:
        raise FabricBinaryVerificationError(
            f"SHA-256 mismatch for {path}: expected {expected}, got {actual}"
        )
    return actual


def parse_sha256sums(text: str) -> dict[str, str]:
    """Parse ``SHA256SUMS`` content into ``{relative_path: sha256_hex}``."""
    out: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        digest, rel = parts[0].strip().lower(), parts[1].strip().lstrip("*")
        if len(digest) == 64:
            out[rel] = digest
    return out


def _atomic_write_executable(dest: Path, data: bytes) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.{secrets.token_hex(8)}.tmp"
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o755)
        os.replace(tmp, dest)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return dest


@dataclass(frozen=True)
class FabricBinaryResolution:
    """Result of three-tier ``yeto-fabric`` binary resolution."""

    tier: str  # "prebuilt_cache" | "prebuilt_store" | "local_build" | "remote_build"
    target: str
    path: Path | None
    sha256: str | None
    remote_build_command: tuple[str, ...] = field(default_factory=tuple)


def _lookup_expected_sha256(
    *,
    expected_sha256: str | None,
    version_dir: Path,
    target: str,
) -> str | None:
    if expected_sha256 is not None:
        return expected_sha256.strip().lower()
    sums_path = version_dir / "SHA256SUMS"
    if sums_path.is_file():
        parsed = parse_sha256sums(sums_path.read_text(encoding="utf-8"))
        for key in (f"{target}/yeto-fabric", f"./{target}/yeto-fabric", "yeto-fabric"):
            if key in parsed:
                return parsed[key]
    return None


def resolve_fabric_binary(
    *,
    target: str | None = None,
    version: str = DEFAULT_FABRIC_VERSION,
    cache_dir: Path | str | None = None,
    expected_sha256: str | None = None,
    store: Any | None = None,
    store_prefix: str = "",
    repo_root: Path | str | None = None,
    allow_local_build: bool = True,
    build_jobs: int = 2,
    explicit_bin: Path | str | None = None,
) -> FabricBinaryResolution:
    """Resolve ``yeto-fabric`` using the three-tier distribution priority:

    1. **Prebuilt binary** (explicit path, local cache
       ``<cache_dir>/<version>/<target>/yeto-fabric``, or object store
       ``<store_prefix>/_bin/<sha256>/yeto-fabric``). When ``expected_sha256``
       or ``SHA256SUMS`` is available, verification is mandatory and mismatches
       raise :class:`FabricBinaryVerificationError` immediately.
    2. **Local same-architecture build** via ``cargo build --release --locked``
       when the host matches ``target`` and ``syncer/Cargo.toml`` is present.
    3. **Remote source-build fallback** returning a structured command plan
       compatible with remote build nodes when neither Tier 1 nor Tier 2 applies.
    """
    host_triple = host_target_triple()
    resolved_target = target or host_triple
    cache_root = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    version_dir = cache_root / version
    cached_bin = version_dir / resolved_target / "yeto-fabric"
    digest_required = _lookup_expected_sha256(
        expected_sha256=expected_sha256,
        version_dir=version_dir,
        target=resolved_target,
    )

    # Tier 1a: Explicit override path or YETO_FABRIC_BIN.
    override_raw = explicit_bin or os.environ.get("YETO_FABRIC_BIN", "").strip() or None
    if override_raw is not None:
        override_path = Path(override_raw)
        if not override_path.is_file():
            raise FabricError(f"configured yeto-fabric binary does not exist: {override_path}")
        actual = (
            verify_binary_sha256(override_path, digest_required)
            if digest_required is not None
            else compute_file_sha256(override_path)
        )
        return FabricBinaryResolution(
            tier="prebuilt_cache",
            target=resolved_target,
            path=override_path,
            sha256=actual,
        )

    # Tier 1b: Local prebuilt cache (~/.yeto/bin/<version>/<target>/yeto-fabric).
    if cached_bin.is_file():
        actual = (
            verify_binary_sha256(cached_bin, digest_required)
            if digest_required is not None
            else compute_file_sha256(cached_bin)
        )
        return FabricBinaryResolution(
            tier="prebuilt_cache",
            target=resolved_target,
            path=cached_bin,
            sha256=actual,
        )

    # Tier 1c: Object store pull (<store_prefix>/_bin/<sha256>/yeto-fabric).
    if store is not None and digest_required is not None:
        prefix = store_prefix.strip("/")
        remote_key = (
            f"{prefix}/_bin/{digest_required}/yeto-fabric"
            if prefix
            else f"_bin/{digest_required}/yeto-fabric"
        )
        if store.exists(remote_key):
            raw_bytes = store.read(remote_key)
            actual = hashlib.sha256(raw_bytes).hexdigest()
            if actual != digest_required:
                raise FabricBinaryVerificationError(
                    f"object store binary {remote_key} failed SHA-256 check: "
                    f"expected {digest_required}, got {actual}"
                )
            _atomic_write_executable(cached_bin, raw_bytes)
            return FabricBinaryResolution(
                tier="prebuilt_store",
                target=resolved_target,
                path=cached_bin,
                sha256=actual,
            )

    # Tier 2: Local same-architecture release build.
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[1]
    manifest = root / "syncer" / "Cargo.toml"
    same_arch = _same_host_arch(host_triple, resolved_target)
    if same_arch and manifest.is_file():
        release_bin = root / "syncer" / "target" / "release" / "yeto-fabric"
        if not release_bin.is_file() and allow_local_build and shutil.which("cargo"):
            env = dict(os.environ)
            env["CARGO_BUILD_JOBS"] = str(max(1, int(build_jobs)))
            subprocess.run(
                [
                    "cargo",
                    "build",
                    "--release",
                    "--manifest-path",
                    str(manifest),
                    "-p",
                    "yeto-fabric",
                    "--bin",
                    "yeto-fabric",
                    "--locked",
                ],
                check=True,
                env=env,
            )
        if release_bin.is_file():
            actual = (
                verify_binary_sha256(release_bin, digest_required)
                if digest_required is not None
                else compute_file_sha256(release_bin)
            )
            return FabricBinaryResolution(
                tier="local_build",
                target=resolved_target,
                path=release_bin,
                sha256=actual,
            )

    # Tier 3: Remote source-build fallback plan.
    remote_cmd = (
        "CARGO_BUILD_JOBS=2",
        "cargo",
        "build",
        "--release",
        "--manifest-path",
        "syncer/Cargo.toml",
        "-p",
        "yeto-fabric",
        "--bin",
        "yeto-fabric",
        "--locked",
    )
    return FabricBinaryResolution(
        tier="remote_build",
        target=resolved_target,
        path=None,
        sha256=digest_required,
        remote_build_command=remote_cmd,
    )


def _same_host_arch(host_triple: str, target_triple: str) -> bool:
    if host_triple == target_triple:
        return True
    # Treat linux-gnu and linux-musl on the same CPU architecture as locally buildable.
    host_parts = host_triple.split("-")
    tgt_parts = target_triple.split("-")
    if len(host_parts) >= 3 and len(tgt_parts) >= 3:
        return host_parts[0] == tgt_parts[0] and host_parts[2] == tgt_parts[2]
    return False


def build_gateway_cmd(
    binary: Path | str,
    *,
    listen: str,
    tls_ca: Path | str,
    tls_cert: Path | str,
    tls_key: Path | str,
    run_id: str | None = None,
    bridge_unix: Path | str | None = None,
    bridge_tcp: str | None = None,
    http_forward: str | None = None,
    admin_listen: str | None = None,
    forwards: Sequence[str] = (),
    drain_timeout_s: int = 300,
) -> list[str]:
    """Construct argv for launching ``yeto-fabric gateway`` (paths only, never key text)."""
    cmd = [
        str(binary),
        "gateway",
        "--listen",
        listen,
        "--tls-ca",
        str(tls_ca),
        "--tls-cert",
        str(tls_cert),
        "--tls-key",
        str(tls_key),
        "--drain-timeout-s",
        str(drain_timeout_s),
    ]
    if run_id:
        cmd.extend(["--run-id", run_id])
    if bridge_unix is not None:
        cmd.extend(["--bridge-unix", str(bridge_unix)])
    if bridge_tcp is not None:
        cmd.extend(["--bridge-tcp", bridge_tcp])
    if http_forward is not None:
        cmd.extend(["--http-forward", http_forward])
    if admin_listen is not None:
        cmd.extend(["--admin-listen", admin_listen])
    for fwd in forwards:
        cmd.extend(["--forward", fwd])
    return cmd


def build_agent_cmd(
    binary: Path | str,
    *,
    gateway: str,
    tls_ca: Path | str,
    tls_cert: Path | str,
    tls_key: Path | str,
    run_id: str,
    node_id: str,
    services: Sequence[str],
    server_name: str = "localhost",
    control_conns: int = 2,
    bulk_conns: int = 4,
    admin_listen: str | None = None,
    drain_timeout_s: int = 300,
) -> list[str]:
    """Construct argv for launching ``yeto-fabric agent`` (0 inbound compute ports)."""
    cmd = [
        str(binary),
        "agent",
        "--gateway",
        gateway,
        "--server-name",
        server_name,
        "--tls-ca",
        str(tls_ca),
        "--tls-cert",
        str(tls_cert),
        "--tls-key",
        str(tls_key),
        "--run-id",
        run_id,
        "--node-id",
        node_id,
        "--control-conns",
        str(control_conns),
        "--bulk-conns",
        str(bulk_conns),
        "--drain-timeout-s",
        str(drain_timeout_s),
    ]
    for svc in services:
        cmd.extend(["--service", svc])
    if admin_listen is not None:
        cmd.extend(["--admin-listen", admin_listen])
    return cmd


FABRIC_BACKEND_ENV = "YETO_FABRIC_BACKEND"
_VALID_FABRIC_ENV_VALUES = frozenset({"", "legacy", "rust", "fabric"})
_VALID_COMPONENT_BACKENDS = frozenset({"legacy", "fabric", "rust"})


def resolve_fabric_backend(
    component_backend: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    """Resolve effective tunnel backend (``"legacy"`` or ``"fabric"``).

    Precedence guarantees one-click rollback:

    1. ``YETO_FABRIC_BACKEND=legacy`` forces ``"legacy"`` even when a component
       config specifies ``backend="fabric"``.
    2. An explicit per-component ``"legacy"`` pins that route to ``"legacy"``.
    3. An explicit per-component ``"fabric"`` (or ``"rust"``) enables ``"fabric"``.
    4. ``YETO_FABRIC_BACKEND=rust`` (or ``"fabric"``) enables ``"fabric"`` when
       no per-component override is set.
    5. Default when neither is set: ``"legacy"``.
    """
    environ = os.environ if env is None else env
    env_raw = str(environ.get(FABRIC_BACKEND_ENV, "") or "").strip().lower()
    if env_raw not in _VALID_FABRIC_ENV_VALUES:
        raise ValueError(
            f"invalid {FABRIC_BACKEND_ENV}={env_raw!r}: expected 'legacy' or 'rust'"
        )

    comp = "" if component_backend is None else str(component_backend).strip().lower()
    if comp and comp not in _VALID_COMPONENT_BACKENDS:
        raise ValueError(
            f"invalid reach/tunnel backend {component_backend!r}: expected 'legacy' or 'fabric'"
        )

    if env_raw == "legacy":
        return "legacy"
    if comp == "legacy":
        return "legacy"
    if comp in ("fabric", "rust"):
        return "fabric"
    if env_raw in ("rust", "fabric"):
        return "fabric"
    return "legacy"

