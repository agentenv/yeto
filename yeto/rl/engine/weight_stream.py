"""Direct weight streaming protocol (``yeto.rl.weight-stream/v1``).

Provides the transport abstraction, binary framing, integrity verification,
out-of-order staging, persistent chunk-bitmap resume, atomic ``READY`` commit,
and loopback TLS 1.3 mTLS transport with programmable fault injection.

Architecture layers:
  * Transport contract: :class:`PeerIdentity`, :class:`ByteStream`,
    :class:`StreamListener`, and :class:`WeightStreamTransport`. Production
    deployments bind an outbound mTLS multiplexed fabric transport; unit tests
    and CPU simulations bind :class:`LoopbackMtlsTransport`.
  * Framing: fixed 14-byte big-endian header (``magic=b"YWS1"``,
    ``frame_type: u8``, ``flags: u8``, ``header_len: u32``,
    ``payload_len: u32``) followed by UTF-8 JSON metadata and raw binary
    payload read directly via ``readinto`` without extra copies.
  * Receiver state machine (:class:`DirectReleaseSession`): preflights local
    disk space (:func:`disk_space.check_free`), validates all relative paths
    against traversal and hidden/control-file overrides, verifies every chunk
    digest before ``os.pwrite`` into a ``.partial`` staging directory, persists
    verified chunk bitmaps in ``.bitmap.bin`` for ``RESUME`` handshakes,
    verifies whole-file SHA-256 against the signed ``RELEASE_MANIFEST``, and
    atomically commits via ``os.replace`` to ``READY``.

Direct streaming is strictly opt-in and disabled by default; importing this
module has no side effects on existing ``PolicyReleaseStore`` paths.
"""

from __future__ import annotations

import abc
import base64
import datetime
import enum
import hashlib
import ipaddress
import json
import logging
import math
import os
import posixpath
import queue
import re
import shutil
import socket
import ssl
import struct
import subprocess
import tempfile
import threading
import time
import urllib.parse
import uuid
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from yeto.protocol import set_tcp_notsent_lowat

from . import disk_space, parallel_hash, release_baseline, release_delta
from .policy_release import MAX_DELTA_RATIO, NodeUpload, PolicyRelease, PolicyReleaseError, RECORD

_log = logging.getLogger(__name__)

# ------------------------------------------------------------------ protocol constants

PROTOCOL_VERSION = "yeto.rl.weight-stream/v1"
SERVICE_PREFIX = "yeto.weight-stream.v1"

FRAME_MAGIC = b"YWS1"
FRAME_HEADER_FMT = ">4sBBII"
FRAME_HEADER_SIZE = struct.calcsize(FRAME_HEADER_FMT)
MAX_HEADER_BYTES = 4 * 1024 * 1024  # 4 MiB JSON metadata cap

DEFAULT_CHUNK_BYTES = 8 * 1024 * 1024  # 8 MiB
MIN_CHUNK_BYTES = 1024
MAX_CHUNK_BYTES = 64 * 1024 * 1024  # 64 MiB
MAX_PAYLOAD_BYTES = MAX_CHUNK_BYTES
DEFAULT_ACK_WINDOW = 8
MAX_ACK_WINDOW = 64
MAX_CHUNK_RETRIES = 3
DEFAULT_NODE_PUSHER_MAX_BUFFER_BYTES = 256 * 1024 * 1024  # 256 MiB hard per-node cap
DEFAULT_NODE_PUSHER_ENCODE_WORKERS = 4
MAX_NODE_PUSHER_ENCODE_WORKERS = 8
DEFAULT_MAX_RECONNECTS = 3
NO_BASELINE_REASON = "no_baseline"

HASH_SHA256 = parallel_hash.ALGO_SHA256
HASH_BLAKE3 = parallel_hash.ALGO_BLAKE3
HASH_SHA256_PARALLEL = parallel_hash.ALGO_SHA256_PARALLEL
SUPPORTED_HASH_ALGS = (HASH_SHA256, HASH_BLAKE3, HASH_SHA256_PARALLEL)
DEFAULT_STREAM_PARALLEL_STREAMS = 1
MAX_STREAM_PARALLEL_STREAMS = 16

MODE_FULL = "full"
MODE_DELTA = "delta"
VALID_MODES = (MODE_FULL, MODE_DELTA)

BITMAP_MAGIC = b"YWB1"
BITMAP_FILENAME = ".bitmap.bin"
RLE_MAGIC = b"R1"

SPIFFE_TRUST_DOMAIN = "yeto.local"
DEFAULT_ALLOWED_SENDER_ROLES = frozenset({"trainer", "seed", "relay"})
RESERVED_CONTROL_FILES = frozenset({
    "RELEASE.json",
    "LATEST.json",
    "PENDING.json",
    "BASELINE.json",
})
_HEX64_CHARS = frozenset("0123456789abcdef")
_DIGEST_READ_CHUNK = 1 << 20


def service_route(run_id: str, target_node_id: str) -> str:
    """Canonical multiplexed service route for a target node in a run."""
    if not run_id or "/" in run_id:
        raise ValueError(f"invalid run_id for service route: {run_id!r}")
    if not target_node_id or "/" in target_node_id:
        raise ValueError(f"invalid target_node_id for service route: {target_node_id!r}")
    return f"{SERVICE_PREFIX}/{run_id}/{target_node_id}"


# ------------------------------------------------------------------ exceptions


class WeightStreamError(RuntimeError):
    """Base error for direct weight streaming."""


class ProtocolError(WeightStreamError):
    """Wire framing, version, or schema violation."""


class InvalidPathError(ProtocolError):
    """Rejected path traversal, absolute path, or hidden/control filename."""


class AuthenticationError(WeightStreamError):
    """Peer certificate, run_id, or role authorization failure."""


class IntegrityError(WeightStreamError):
    """Chunk digest, whole-file SHA-256, size, or manifest verification failure."""


class DeltaBaseMissingError(WeightStreamError):
    """Local ``DeltaMirror`` lacks the base chain needed to materialize a streamed delta."""


class StreamAbortedError(WeightStreamError):
    """Stream aborted by peer or local cancellation."""

    def __init__(self, message: str, *, reason: str = "aborted") -> None:
        super().__init__(message)
        self.reason = reason


# ------------------------------------------------------------------ enums & core records


class FrameType(enum.IntEnum):
    HELLO = 1
    RESUME = 2
    FILE_META = 3
    CHUNK_DATA = 4
    CHUNK_ACK = 5
    CHUNK_NACK = 6
    RELEASE_MANIFEST = 7
    READY_ACK = 8
    ABORT = 9


class SessionState(str, enum.Enum):
    IDLE = "idle"
    RECEIVING = "receiving"
    PAUSED = "paused"
    MATERIALIZING = "materializing"
    READY = "ready"
    FAILED = "failed"
    FALLBACK_STORE = "fallback_store"
    ABORTED = "aborted"


@dataclass(frozen=True)
class PeerIdentity:
    """Authenticated peer identity propagated by the mTLS transport layer."""

    cluster_id: str
    node_id: str
    run_id: str
    role: str
    subject: str = ""

    def spiffe_uri(self) -> str:
        """Encode identity as a SPIFFE URI for X.509 SAN binding."""
        q = urllib.parse.quote
        return (
            f"spiffe://{SPIFFE_TRUST_DOMAIN}"
            f"/cluster/{q(self.cluster_id, safe='')}"
            f"/run/{q(self.run_id, safe='')}"
            f"/role/{q(self.role, safe='')}"
            f"/node/{q(self.node_id, safe='')}"
        )

    @classmethod
    def from_spiffe_uri(cls, uri: str, *, subject: str = "") -> "PeerIdentity":
        """Parse a SPIFFE SAN URI back into a :class:`PeerIdentity`."""
        parsed = urllib.parse.urlparse(uri)
        if parsed.scheme != "spiffe" or parsed.netloc != SPIFFE_TRUST_DOMAIN:
            raise AuthenticationError(f"unexpected peer SPIFFE URI trust domain: {uri!r}")
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) != 8 or parts[0] != "cluster" or parts[2] != "run" or parts[4] != "role" or parts[6] != "node":
            raise AuthenticationError(f"malformed peer SPIFFE URI: {uri!r}")
        unq = urllib.parse.unquote
        cluster_id, run_id, role, node_id = unq(parts[1]), unq(parts[3]), unq(parts[5]), unq(parts[7])
        if not (cluster_id and run_id and role and node_id):
            raise AuthenticationError(f"incomplete peer SPIFFE URI: {uri!r}")
        return cls(cluster_id=cluster_id, node_id=node_id, run_id=run_id, role=role, subject=subject)


@dataclass(frozen=True)
class ReleaseKey:
    """Unique identifier of a streamed policy release."""

    seq: int
    version: int
    path: str
    policy_hash: str

    def __post_init__(self) -> None:
        if int(self.seq) < 0:
            raise ProtocolError(f"invalid release seq: {self.seq!r}")
        if int(self.version) < 0:
            raise ProtocolError(f"invalid release version: {self.version!r}")
        validate_release_dir_name(self.path)
        if not isinstance(self.policy_hash, str) or not self.policy_hash:
            raise ProtocolError("release policy_hash must be a non-empty string")

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": int(self.seq),
            "version": int(self.version),
            "path": self.path,
            "policy_hash": self.policy_hash,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ReleaseKey":
        if not isinstance(data, Mapping):
            raise ProtocolError("release_key must be a JSON object")
        try:
            return cls(
                seq=int(data["seq"]),
                version=int(data["version"]),
                path=str(data["path"]),
                policy_hash=str(data["policy_hash"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ProtocolError(f"invalid release_key: {exc}") from exc


@dataclass(frozen=True)
class Frame:
    """Decoded protocol frame."""

    frame_type: FrameType
    header: dict[str, Any]
    payload: bytes = b""
    flags: int = 0


# ------------------------------------------------------------------ path & digest helpers


def validate_release_dir_name(name: str) -> str:
    """Validate a single release directory component (e.g. ``r1-v10``)."""
    if not isinstance(name, str) or not name:
        raise InvalidPathError("release directory name must be non-empty")
    if "\x00" in name or "/" in name or "\\" in name or ":" in name:
        raise InvalidPathError(f"illegal characters in release directory name: {name!r}")
    if name.startswith(".") or name in (".", ".."):
        raise InvalidPathError(f"hidden or traversal release directory name rejected: {name!r}")
    return name


def validate_relative_path(name: str) -> str:
    """Validate a relative file path inside a release directory.

    Rejects empty names, NUL bytes, backslashes, absolute paths, drive prefixes,
    ``..`` or ``.`` traversal segments, any hidden dot-prefixed segment (such as
    ``.bitmap.bin``, ``.yeto-*``, ``.partial``, ``.complete``), and reserved
    release control filenames (``RELEASE.json``, ``LATEST.json``, etc.).
    """
    if not isinstance(name, str) or not name:
        raise InvalidPathError("file path must be a non-empty string")
    if "\x00" in name:
        raise InvalidPathError(f"NUL byte in file path: {name!r}")
    if "\\" in name:
        raise InvalidPathError(f"backslash not allowed in file path: {name!r}")
    if name.startswith("/") or name.endswith("/"):
        raise InvalidPathError(f"absolute or trailing-slash file path rejected: {name!r}")
    parts = name.split("/")
    for idx, part in enumerate(parts):
        if not part:
            raise InvalidPathError(f"empty path segment rejected: {name!r}")
        if part in (".", ".."):
            raise InvalidPathError(f"path traversal segment rejected: {name!r}")
        if part.startswith("."):
            raise InvalidPathError(f"hidden control path rejected: {name!r}")
        if idx == 0 and ":" in part:
            raise InvalidPathError(f"drive-prefixed path rejected: {name!r}")
    norm = posixpath.normpath(name)
    if norm != name or norm.startswith("/") or norm.startswith(".."):
        raise InvalidPathError(f"non-canonical file path rejected: {name!r}")
    if parts[-1] in RESERVED_CONTROL_FILES or name in RESERVED_CONTROL_FILES:
        raise InvalidPathError(f"reserved control filename rejected: {name!r}")
    return name


def safe_join(root: Path, rel_path: str) -> Path:
    """Join ``root`` and ``rel_path`` after strict validation and containment check."""
    clean = validate_relative_path(rel_path)
    base = root.resolve()
    target = (base / clean).resolve()
    try:
        target.relative_to(base)
    except ValueError as exc:
        raise InvalidPathError(f"path escapes staging root: {rel_path!r}") from exc
    if target == base:
        raise InvalidPathError(f"path resolves to staging root itself: {rel_path!r}")
    return target


def _validate_sha256_hex(value: Any, *, field_name: str = "sha256") -> str:
    if not isinstance(value, str) or len(value) != 64 or not set(value).issubset(_HEX64_CHARS):
        raise ProtocolError(f"invalid {field_name} digest: {value!r}")
    return value


def _load_blake3_module() -> Any | None:
    return parallel_hash._load_blake3_module()


def blake3_available() -> bool:
    """Return True when the optional ``blake3`` package is installed."""
    return parallel_hash.blake3_available()


def default_stream_hash_alg(
    *,
    blake3_hasher: Callable[[bytes | bytearray | memoryview], str] | None = None,
) -> str:
    """Default parallel chunk hash algorithm: ``blake3`` when available, else ``sha256_parallel``."""
    if blake3_hasher is not None or blake3_available():
        return HASH_BLAKE3
    return HASH_SHA256_PARALLEL


def supported_hash_algs(*, blake3_hasher: Callable[[bytes | bytearray | memoryview], str] | None = None) -> tuple[str, ...]:
    """Hash algorithms supported by this node for per-chunk verification."""
    if blake3_hasher is not None or blake3_available():
        return (HASH_SHA256, HASH_SHA256_PARALLEL, HASH_BLAKE3)
    return (HASH_SHA256, HASH_SHA256_PARALLEL)


def negotiate_hash_alg(
    requested: str,
    *,
    supported: Sequence[str] | None = None,
) -> str:
    """Negotiate per-chunk hash algorithm during ``HELLO`` -> ``RESUME``.

    Prefers ``requested`` when supported by both sides; falls back from
    ``blake3`` to ``sha256_parallel`` when available, or to legacy ``sha256``.
    Unknown algorithms fail with :class:`ProtocolError`.
    """
    if requested not in SUPPORTED_HASH_ALGS:
        raise ProtocolError(f"unsupported hash algorithm: {requested!r}")
    avail = tuple(supported_hash_algs() if supported is None else supported)
    if requested in avail:
        return requested
    if requested == HASH_BLAKE3 and HASH_SHA256_PARALLEL in avail:
        return HASH_SHA256_PARALLEL
    if HASH_SHA256 in avail:
        return HASH_SHA256
    raise ProtocolError(f"no common hash algorithm (requested={requested!r}, supported={avail!r})")


def compute_chunk_digest(
    data: bytes | bytearray | memoryview,
    alg: str = HASH_SHA256,
    *,
    blake3_hasher: Callable[[bytes | bytearray | memoryview], str] | None = None,
) -> str:
    """Compute hex digest for a single chunk using ``blake3``, ``sha256_parallel``, or ``sha256``."""
    if alg == HASH_SHA256:
        return hashlib.sha256(data).hexdigest()
    if alg == HASH_SHA256_PARALLEL:
        return parallel_hash.hash_buffer(
            data,
            algo=parallel_hash.ALGO_SHA256_PARALLEL,
            chunk_bytes=parallel_hash.STREAM_SUBCHUNK_BYTES,
            allow_fallback=False,
        ).digest
    if alg == HASH_BLAKE3:
        if blake3_hasher is not None:
            return blake3_hasher(data)
        if not blake3_available():
            raise ProtocolError("blake3 hash algorithm requested but blake3 is not installed")
        return parallel_hash.hash_buffer(
            data,
            algo=parallel_hash.ALGO_BLAKE3,
            chunk_bytes=parallel_hash.STREAM_SUBCHUNK_BYTES,
            allow_fallback=False,
        ).digest
    raise ProtocolError(f"unsupported hash algorithm: {alg!r}")


def compute_file_sha256(path: Path) -> str:
    """Stream-compute whole-file SHA-256 hex digest via :mod:`.parallel_hash`."""
    return parallel_hash.hash_file(path, algo=parallel_hash.ALGO_SHA256).digest


def canonical_manifest_sha256(record: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 of a ``PolicyRelease``-compatible manifest record."""
    encoded = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


# ------------------------------------------------------------------ transport contracts


class ByteStream(abc.ABC):
    """Bidirectional authenticated byte stream with zero-copy ``readinto`` support."""

    @abc.abstractmethod
    def read_exact(self, n: int) -> bytes:
        """Read exactly ``n`` bytes or raise ``EOFError`` / ``OSError``."""

    @abc.abstractmethod
    def readinto_exact(self, buf: bytearray | memoryview) -> int:
        """Fill ``buf`` completely without extra copies; return ``len(buf)``."""

    @abc.abstractmethod
    def write_all(self, data: bytes | bytearray | memoryview) -> None:
        """Write all bytes in ``data`` to the stream."""

    def flush(self) -> None:
        """Flush any buffered outbound bytes."""

    @abc.abstractmethod
    def close_write(self) -> None:
        """Half-close the outbound write direction."""

    @abc.abstractmethod
    def close(self) -> None:
        """Close the stream and release underlying resources."""

    @abc.abstractmethod
    def peer_identity(self) -> PeerIdentity:
        """Return the mTLS-authenticated identity of the remote peer."""

    def set_timeout(self, timeout_s: float | None) -> None:
        """Set per-operation socket/stream timeout in seconds (optional)."""

    def __enter__(self) -> "ByteStream":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class StreamListener(abc.ABC):
    """Handle for a listening service endpoint."""

    @property
    @abc.abstractmethod
    def address(self) -> str:
        """Address/identifier of the bound listener."""

    @abc.abstractmethod
    def close(self) -> None:
        """Stop accepting new streams and release resources."""

    def __enter__(self) -> "StreamListener":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class WeightStreamTransport(abc.ABC):
    """Abstract mTLS multiplexed stream transport consumed by C5b.

    Decouples the weight-streaming protocol from the underlying transport
    fabric (outbound mTLS fabric in production vs. loopback TLS 1.3 mTLS in
    unit tests and CPU simulations).
    """

    @abc.abstractmethod
    def open_stream(
        self,
        peer_id: str,
        service: str,
        *,
        run_id: str,
        timeout_s: float = 30.0,
    ) -> ByteStream:
        """Open an authenticated bidirectional stream to ``peer_id`` for ``service``."""

    @abc.abstractmethod
    def listen(
        self,
        service: str,
        handler: Callable[[ByteStream], None],
    ) -> StreamListener:
        """Accept incoming authenticated streams for ``service`` and invoke ``handler``."""

    def peer_identity(self, stream: ByteStream) -> PeerIdentity:
        """Return the authenticated :class:`PeerIdentity` of ``stream``."""
        return stream.peer_identity()

    def close(self) -> None:
        """Close all listeners and release transport resources."""


# ------------------------------------------------------------------ binary frame codec


def encode_frame(
    frame_type: FrameType,
    header: Mapping[str, Any],
    payload: bytes | bytearray | memoryview = b"",
    *,
    flags: int = 0,
) -> bytes:
    """Serialize a protocol frame into a contiguous ``bytes`` buffer."""
    ftype = FrameType(frame_type)
    if not 0 <= int(flags) <= 255:
        raise ProtocolError(f"invalid frame flags: {flags!r}")
    header_bytes = json.dumps(header, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    if len(header_bytes) > MAX_HEADER_BYTES:
        raise ProtocolError(f"frame header {len(header_bytes)} bytes exceeds limit {MAX_HEADER_BYTES}")
    payload_len = len(payload)
    if payload_len > MAX_PAYLOAD_BYTES:
        raise ProtocolError(f"frame payload {payload_len} bytes exceeds limit {MAX_PAYLOAD_BYTES}")
    prefix = struct.pack(FRAME_HEADER_FMT, FRAME_MAGIC, int(ftype), int(flags), len(header_bytes), payload_len)
    if payload_len == 0:
        return prefix + header_bytes
    return prefix + header_bytes + bytes(payload)


def decode_frame_bytes(data: bytes | bytearray | memoryview) -> tuple[Frame, int]:
    """Decode one frame from an in-memory buffer; return ``(frame, bytes_consumed)``."""
    mv = memoryview(data)
    if len(mv) < FRAME_HEADER_SIZE:
        raise ProtocolError(f"truncated frame header: got {len(mv)} bytes, need {FRAME_HEADER_SIZE}")
    magic, raw_type, flags, header_len, payload_len = struct.unpack_from(FRAME_HEADER_FMT, mv, 0)
    if magic != FRAME_MAGIC:
        raise ProtocolError(f"bad frame magic {magic!r}, expected {FRAME_MAGIC!r}")
    try:
        frame_type = FrameType(raw_type)
    except ValueError as exc:
        raise ProtocolError(f"unknown frame type: {raw_type!r}") from exc
    if header_len > MAX_HEADER_BYTES:
        raise ProtocolError(f"frame header {header_len} bytes exceeds limit {MAX_HEADER_BYTES}")
    if payload_len > MAX_PAYLOAD_BYTES:
        raise ProtocolError(f"frame payload {payload_len} bytes exceeds limit {MAX_PAYLOAD_BYTES}")
    total = FRAME_HEADER_SIZE + header_len + payload_len
    if len(mv) < total:
        raise ProtocolError(f"truncated frame body: got {len(mv)} bytes, need {total}")
    header_raw = bytes(mv[FRAME_HEADER_SIZE : FRAME_HEADER_SIZE + header_len])
    try:
        header = json.loads(header_raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"malformed frame JSON header: {exc}") from exc
    if not isinstance(header, dict):
        raise ProtocolError("frame JSON header must be an object")
    payload = bytes(mv[FRAME_HEADER_SIZE + header_len : total])
    return Frame(frame_type=frame_type, header=header, payload=payload, flags=flags), total


def write_frame(
    stream: ByteStream,
    frame_type: FrameType,
    header: Mapping[str, Any],
    payload: bytes | bytearray | memoryview = b"",
    *,
    flags: int = 0,
) -> None:
    """Write a frame directly to ``stream`` without copying large payloads."""
    ftype = FrameType(frame_type)
    if not 0 <= int(flags) <= 255:
        raise ProtocolError(f"invalid frame flags: {flags!r}")
    header_bytes = json.dumps(header, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    if len(header_bytes) > MAX_HEADER_BYTES:
        raise ProtocolError(f"frame header {len(header_bytes)} bytes exceeds limit {MAX_HEADER_BYTES}")
    payload_len = len(payload)
    if payload_len > MAX_PAYLOAD_BYTES:
        raise ProtocolError(f"frame payload {payload_len} bytes exceeds limit {MAX_PAYLOAD_BYTES}")
    prefix = struct.pack(FRAME_HEADER_FMT, FRAME_MAGIC, int(ftype), int(flags), len(header_bytes), payload_len)
    stream.write_all(prefix + header_bytes)
    if payload_len:
        stream.write_all(payload)
    stream.flush()


def read_frame_into(
    stream: ByteStream,
    payload_buf: bytearray | memoryview,
    *,
    max_payload_bytes: int = MAX_PAYLOAD_BYTES,
) -> tuple[FrameType, int, dict[str, Any], memoryview]:
    """Read a frame directly into ``payload_buf`` with zero extra payload copies.

    Returns ``(frame_type, flags, header_dict, payload_view)`` where
    ``payload_view`` is a slice of ``payload_buf`` of length ``payload_len``.
    """
    raw_hdr = stream.read_exact(FRAME_HEADER_SIZE)
    magic, raw_type, flags, header_len, payload_len = struct.unpack(FRAME_HEADER_FMT, raw_hdr)
    if magic != FRAME_MAGIC:
        raise ProtocolError(f"bad frame magic {magic!r}, expected {FRAME_MAGIC!r}")
    try:
        frame_type = FrameType(raw_type)
    except ValueError as exc:
        raise ProtocolError(f"unknown frame type: {raw_type!r}") from exc
    if header_len > MAX_HEADER_BYTES:
        raise ProtocolError(f"frame header {header_len} bytes exceeds limit {MAX_HEADER_BYTES}")
    limit = min(max_payload_bytes, MAX_PAYLOAD_BYTES)
    if payload_len > limit:
        raise ProtocolError(f"frame payload {payload_len} bytes exceeds limit {limit}")
    if payload_len > len(payload_buf):
        raise ProtocolError(f"frame payload {payload_len} bytes exceeds buffer size {len(payload_buf)}")
    header_raw = stream.read_exact(header_len) if header_len else b"{}"
    try:
        header = json.loads(header_raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"malformed frame JSON header: {exc}") from exc
    if not isinstance(header, dict):
        raise ProtocolError("frame JSON header must be an object")
    view = memoryview(payload_buf)[:payload_len]
    if payload_len:
        stream.readinto_exact(view)
    return frame_type, flags, header, view


def read_frame(
    stream: ByteStream,
    *,
    payload_buf: bytearray | memoryview | None = None,
    max_payload_bytes: int = MAX_PAYLOAD_BYTES,
) -> Frame:
    """Read and decode a single frame from ``stream``."""
    raw_hdr = stream.read_exact(FRAME_HEADER_SIZE)
    magic, raw_type, flags, header_len, payload_len = struct.unpack(FRAME_HEADER_FMT, raw_hdr)
    if magic != FRAME_MAGIC:
        raise ProtocolError(f"bad frame magic {magic!r}, expected {FRAME_MAGIC!r}")
    try:
        frame_type = FrameType(raw_type)
    except ValueError as exc:
        raise ProtocolError(f"unknown frame type: {raw_type!r}") from exc
    if header_len > MAX_HEADER_BYTES:
        raise ProtocolError(f"frame header {header_len} bytes exceeds limit {MAX_HEADER_BYTES}")
    limit = min(max_payload_bytes, MAX_PAYLOAD_BYTES)
    if payload_len > limit:
        raise ProtocolError(f"frame payload {payload_len} bytes exceeds limit {limit}")
    header_raw = stream.read_exact(header_len) if header_len else b"{}"
    try:
        header = json.loads(header_raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"malformed frame JSON header: {exc}") from exc
    if not isinstance(header, dict):
        raise ProtocolError("frame JSON header must be an object")
    if payload_len == 0:
        payload = b""
    elif payload_buf is not None and len(payload_buf) >= payload_len:
        view = memoryview(payload_buf)[:payload_len]
        stream.readinto_exact(view)
        payload = bytes(view)
    else:
        payload = stream.read_exact(payload_len)
    return Frame(frame_type=frame_type, header=header, payload=payload, flags=flags)


# ------------------------------------------------------------------ typed frame builders


def hello_header(
    *,
    run_id: str,
    release_key: ReleaseKey,
    sender_node_id: str,
    sender_role: str = "trainer",
    hash_alg: str = HASH_SHA256,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    total_senders: int = 1,
    expected_files: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    if hash_alg not in SUPPORTED_HASH_ALGS:
        raise ProtocolError(f"unsupported hash_alg: {hash_alg!r}")
    if not MIN_CHUNK_BYTES <= int(chunk_bytes) <= MAX_CHUNK_BYTES:
        raise ProtocolError(f"chunk_bytes {chunk_bytes} outside [{MIN_CHUNK_BYTES}, {MAX_CHUNK_BYTES}]")
    if int(total_senders) < 1:
        raise ProtocolError(f"total_senders must be >= 1, got {total_senders!r}")
    clean_files: dict[str, int] = {}
    for fname, fsize in (expected_files or {}).items():
        clean_name = validate_relative_path(fname)
        size = int(fsize)
        if size < 0:
            raise ProtocolError(f"negative expected file size for {clean_name!r}: {size}")
        clean_files[clean_name] = size
    return {
        "protocol_version": PROTOCOL_VERSION,
        "run_id": run_id,
        "release_key": release_key.to_dict(),
        "sender_node_id": sender_node_id,
        "sender_role": sender_role,
        "hash_alg": hash_alg,
        "chunk_bytes": int(chunk_bytes),
        "total_senders": int(total_senders),
        "expected_files": clean_files,
    }


def resume_header(
    *,
    release_key: ReleaseKey,
    accepted_hash_alg: str,
    file_bitmaps: Mapping[str, str] | None = None,
    reject_reason: str | None = None,
) -> dict[str, Any]:
    hdr: dict[str, Any] = {
        "release_key": release_key.to_dict(),
        "accepted_hash_alg": accepted_hash_alg,
        "file_bitmaps": dict(file_bitmaps or {}),
    }
    if reject_reason is not None:
        hdr["reject_reason"] = reject_reason
    return hdr


def file_meta_header(
    *,
    file_name: str,
    wire_name: str,
    mode: str,
    wire_size: int,
    target_size: int,
    target_sha256: str,
    wire_sha256: str,
    num_chunks: int,
    delta_base: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    clean_file = validate_relative_path(file_name)
    clean_wire = validate_relative_path(wire_name)
    if mode not in VALID_MODES:
        raise ProtocolError(f"invalid file mode: {mode!r}")
    if int(wire_size) < 0 or int(target_size) < 0 or int(num_chunks) < 0:
        raise ProtocolError("file sizes and num_chunks must be non-negative")
    hdr: dict[str, Any] = {
        "file_name": clean_file,
        "wire_name": clean_wire,
        "mode": mode,
        "wire_size": int(wire_size),
        "target_size": int(target_size),
        "target_sha256": _validate_sha256_hex(target_sha256, field_name="target_sha256"),
        "wire_sha256": _validate_sha256_hex(wire_sha256, field_name="wire_sha256"),
        "num_chunks": int(num_chunks),
    }
    if delta_base is not None:
        hdr["delta_base"] = dict(delta_base)
    return hdr


def chunk_data_header(
    *,
    release_key: ReleaseKey,
    file_name: str,
    chunk_index: int,
    offset: int,
    length: int,
    encoding: str,
    chunk_digest: str,
) -> dict[str, Any]:
    clean_file = validate_relative_path(file_name)
    if encoding not in VALID_MODES:
        raise ProtocolError(f"invalid chunk encoding: {encoding!r}")
    if int(chunk_index) < 0 or int(offset) < 0 or int(length) <= 0:
        raise ProtocolError("invalid chunk coordinates")
    return {
        "release_key": release_key.to_dict(),
        "file_name": clean_file,
        "chunk_index": int(chunk_index),
        "offset": int(offset),
        "length": int(length),
        "encoding": encoding,
        "chunk_digest": str(chunk_digest),
    }


def chunk_ack_header(*, file_name: str, chunk_index: int, status: str = "ok") -> dict[str, Any]:
    return {
        "file_name": validate_relative_path(file_name),
        "chunk_index": int(chunk_index),
        "status": status,
    }


def chunk_nack_header(*, file_name: str, chunk_index: int, reason: str) -> dict[str, Any]:
    return {
        "file_name": validate_relative_path(file_name),
        "chunk_index": int(chunk_index),
        "status": "nack",
        "reason": reason,
    }


def release_manifest_header(*, release_key: ReleaseKey, record: Mapping[str, Any]) -> dict[str, Any]:
    rec_dict = dict(record)
    return {
        "release_key": release_key.to_dict(),
        "record": rec_dict,
        "manifest_sha256": canonical_manifest_sha256(rec_dict),
    }


def ready_ack_header(*, release_key: ReleaseKey, state: str, reason: str | None = None) -> dict[str, Any]:
    hdr: dict[str, Any] = {
        "release_key": release_key.to_dict(),
        "state": state,
    }
    if reason is not None:
        hdr["reason"] = reason
    return hdr


def abort_header(*, release_key: ReleaseKey | None, reason: str) -> dict[str, Any]:
    hdr: dict[str, Any] = {"state": "aborted", "reason": reason}
    if release_key is not None:
        hdr["release_key"] = release_key.to_dict()
    return hdr


# ------------------------------------------------------------------ chunk bitmap & RLE persistence


class ChunkBitmap:
    """Compact bitset tracking verified chunk indices for a single file."""

    def __init__(self, num_chunks: int) -> None:
        if num_chunks < 0:
            raise ValueError(f"num_chunks must be >= 0, got {num_chunks}")
        self.num_chunks = int(num_chunks)
        self._bits = bytearray((self.num_chunks + 7) // 8)
        self._count = 0

    def set(self, index: int) -> bool:
        """Mark ``index`` as verified; return True if it transitioned 0 -> 1."""
        if not 0 <= index < self.num_chunks:
            raise IndexError(f"chunk index {index} out of range [0, {self.num_chunks})")
        byte_idx = index >> 3
        mask = 1 << (index & 7)
        if self._bits[byte_idx] & mask:
            return False
        self._bits[byte_idx] |= mask
        self._count += 1
        return True

    def is_set(self, index: int) -> bool:
        if not 0 <= index < self.num_chunks:
            raise IndexError(f"chunk index {index} out of range [0, {self.num_chunks})")
        return bool(self._bits[index >> 3] & (1 << (index & 7)))

    def count_set(self) -> int:
        return self._count

    def is_complete(self) -> bool:
        return self._count == self.num_chunks

    def missing_indices(self) -> list[int]:
        return [i for i in range(self.num_chunks) if not self.is_set(i)]

    def completed_indices(self) -> list[int]:
        return [i for i in range(self.num_chunks) if self.is_set(i)]

    def encode_rle(self) -> bytes:
        """Run-length encode the bitmap as ``R1 | num_chunks:u32 | num_runs:u32 | (val:u8, len:u32)*``."""
        runs: list[tuple[int, int]] = []
        if self.num_chunks > 0:
            cur_val = 1 if self.is_set(0) else 0
            cur_len = 1
            for i in range(1, self.num_chunks):
                val = 1 if self.is_set(i) else 0
                if val == cur_val:
                    cur_len += 1
                else:
                    runs.append((cur_val, cur_len))
                    cur_val = val
                    cur_len = 1
            runs.append((cur_val, cur_len))
        out = bytearray(struct.pack(">2sII", RLE_MAGIC, self.num_chunks, len(runs)))
        for val, length in runs:
            out.extend(struct.pack(">BI", val, length))
        return bytes(out)

    @classmethod
    def decode_rle(cls, data: bytes, *, expected_num_chunks: int | None = None) -> "ChunkBitmap":
        if len(data) < 10:
            raise ProtocolError("truncated RLE bitmap")
        magic, num_chunks, num_runs = struct.unpack_from(">2sII", data, 0)
        if magic != RLE_MAGIC:
            raise ProtocolError(f"bad RLE bitmap magic: {magic!r}")
        if expected_num_chunks is not None and num_chunks != expected_num_chunks:
            raise ProtocolError(f"RLE bitmap num_chunks {num_chunks} != expected {expected_num_chunks}")
        if len(data) != 10 + num_runs * 5:
            raise ProtocolError("malformed RLE bitmap length")
        bm = cls(num_chunks)
        pos = 0
        offset = 10
        for _ in range(num_runs):
            val, run_len = struct.unpack_from(">BI", data, offset)
            offset += 5
            if val not in (0, 1) or run_len == 0 or pos + run_len > num_chunks:
                raise ProtocolError("corrupt RLE bitmap run")
            if val == 1:
                for idx in range(pos, pos + run_len):
                    bm.set(idx)
            pos += run_len
        if pos != num_chunks:
            raise ProtocolError(f"RLE bitmap decoded {pos} bits != {num_chunks}")
        return bm

    def to_b64(self) -> str:
        return base64.b64encode(self.encode_rle()).decode("ascii")

    @classmethod
    def from_b64(cls, raw: str, *, expected_num_chunks: int | None = None) -> "ChunkBitmap":
        try:
            data = base64.b64decode(raw.encode("ascii"), validate=True)
        except (ValueError, UnicodeEncodeError) as exc:
            raise ProtocolError(f"invalid base64 RLE bitmap: {exc}") from exc
        return cls.decode_rle(data, expected_num_chunks=expected_num_chunks)


# ------------------------------------------------------------------ receiver session & state machine


def _expected_chunk_length(wire_size: int, chunk_bytes: int, chunk_index: int, num_chunks: int) -> int:
    if num_chunks == 0 or wire_size == 0:
        return 0
    if chunk_index < num_chunks - 1:
        return chunk_bytes
    rem = wire_size - chunk_index * chunk_bytes
    return rem


def _pwrite_all(fd: int, data: bytes | bytearray | memoryview, offset: int) -> None:
    """Write every byte in ``data`` at ``offset`` via ``os.pwrite``, retrying short writes."""
    mv = memoryview(data)
    written = 0
    total = len(mv)
    while written < total:
        n = os.pwrite(fd, mv[written:], offset + written)
        if n <= 0:
            raise OSError("short os.pwrite returned 0 bytes")
        written += n


@dataclass
class _StagedFileState:
    file_name: str
    wire_name: str
    mode: str
    wire_size: int
    target_size: int
    target_sha256: str
    wire_sha256: str
    num_chunks: int
    chunk_bytes: int
    bitmap: ChunkBitmap
    verified: bool = False
    delta_base: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_name": self.file_name,
            "wire_name": self.wire_name,
            "mode": self.mode,
            "wire_size": self.wire_size,
            "target_size": self.target_size,
            "target_sha256": self.target_sha256,
            "wire_sha256": self.wire_sha256,
            "num_chunks": self.num_chunks,
            "chunk_bytes": self.chunk_bytes,
            "bitmap": self.bitmap.to_b64(),
            "verified": self.verified,
            "delta_base": self.delta_base,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "_StagedFileState":
        num_chunks = int(data["num_chunks"])
        return cls(
            file_name=validate_relative_path(str(data["file_name"])),
            wire_name=validate_relative_path(str(data["wire_name"])),
            mode=str(data["mode"]),
            wire_size=int(data["wire_size"]),
            target_size=int(data["target_size"]),
            target_sha256=_validate_sha256_hex(data["target_sha256"], field_name="target_sha256"),
            wire_sha256=_validate_sha256_hex(data["wire_sha256"], field_name="wire_sha256"),
            num_chunks=num_chunks,
            chunk_bytes=int(data["chunk_bytes"]),
            bitmap=ChunkBitmap.from_b64(str(data["bitmap"]), expected_num_chunks=num_chunks),
            verified=bool(data.get("verified", False)),
            delta_base=dict(data["delta_base"]) if data.get("delta_base") is not None else None,
        )


@dataclass
class ReceiverStats:
    """Counters for a :class:`DirectReleaseSession`."""

    chunks_received: int = 0
    chunks_duplicate: int = 0
    chunks_rejected_nack: int = 0
    chunks_resumed: int = 0
    bytes_received: int = 0
    wan_bytes: int = 0
    p2p_bytes: int = 0
    files_verified: int = 0
    resumes: int = 0
    digest_algo: str = HASH_SHA256
    verify_s: float = 0.0
    verify_bytes: int = 0
    verify_gib_s: float = 0.0
    started_at: float | None = None
    ready_at: float | None = None
    last_progress_at: float | None = None


class DirectReleaseSession:
    """Thread-safe receiver state machine for a single policy release.

    Multiple concurrent sender streams (e.g. 16 ``by-node`` trainer nodes) may
    feed chunks for disjoint files into the same session simultaneously. All
    in-flight bytes stay isolated in ``<cache_dir>/.stream-<path>.<tag>.partial``
    until every file declared in ``RELEASE_MANIFEST`` passes whole-file SHA-256
    verification and is atomically committed via ``os.replace`` to
    ``<cache_dir>/<path>``.
    """

    def __init__(
        self,
        cache_dir: Path,
        release_key: ReleaseKey,
        *,
        run_id: str,
        allowed_sender_roles: frozenset[str] = DEFAULT_ALLOWED_SENDER_ROLES,
        blake3_hasher: Callable[[bytes | bytearray | memoryview], str] | None = None,
        delta_materializer: Callable[[PolicyRelease, Path], Path] | None = None,
        on_file_verified: Callable[[str, Path], None] | None = None,
        on_chunk_verified: Callable[[str, int, int, bytes | bytearray | memoryview], None] | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.release_key = release_key
        self.run_id = run_id
        self.allowed_sender_roles = allowed_sender_roles
        self._blake3_hasher = blake3_hasher
        self._delta_materializer = delta_materializer
        self._on_file_verified = on_file_verified
        self._on_chunk_verified = on_chunk_verified

        tag_src = f"{run_id}:{release_key.seq}:{release_key.version}:{release_key.policy_hash}".encode("utf-8")
        self._run_tag = hashlib.sha256(tag_src).hexdigest()[:12]
        self.partial_dir = self.cache_dir / f".stream-{release_key.path}.{self._run_tag}.partial"
        self.target_dir = self.cache_dir / release_key.path
        self.bitmap_path = self.partial_dir / BITMAP_FILENAME

        self._lock = threading.RLock()
        self.state = SessionState.IDLE
        self.failure_reason: str | None = None
        self.hash_alg: str = HASH_SHA256
        self.chunk_bytes: int = DEFAULT_CHUNK_BYTES
        self.expected_files: dict[str, int] = {}
        self.files: dict[str, _StagedFileState] = {}
        self._fds: dict[str, int] = {}
        self._active_streams: int = 0
        self.committed_release: PolicyRelease | None = None
        self.ready_dir: Path | None = None
        self.stats = ReceiverStats()
        self._sender_roles: set[str] = set()
        self._last_peer_role: str | None = None
        self.last_disconnect_error: str | None = None

        # Reload existing bitmap checkpoint if resuming from an earlier session.
        self._load_bitmap_if_present()

    def _load_bitmap_if_present(self) -> None:
        if not self.bitmap_path.is_file():
            return
        raw = self.bitmap_path.read_bytes()
        if not raw.startswith(BITMAP_MAGIC):
            return
        try:
            payload = json.loads(raw[len(BITMAP_MAGIC) :].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return
        if payload.get("release_key") != self.release_key.to_dict():
            return
        if payload.get("run_id") != self.run_id:
            return
        self.hash_alg = str(payload.get("hash_alg", HASH_SHA256))
        self.chunk_bytes = int(payload.get("chunk_bytes", DEFAULT_CHUNK_BYTES))
        restored: dict[str, _StagedFileState] = {}
        for fname, fdata in (payload.get("files") or {}).items():
            st = _StagedFileState.from_dict(fdata)
            staged_path = safe_join(self.partial_dir, st.wire_name)
            if staged_path.is_file() and staged_path.stat().st_size == st.wire_size:
                restored[fname] = st
        self.files = restored
        if self.files:
            self.state = SessionState.PAUSED

    def _persist_bitmap(self) -> None:
        if not self.partial_dir.is_dir():
            return
        doc = {
            "run_id": self.run_id,
            "release_key": self.release_key.to_dict(),
            "hash_alg": self.hash_alg,
            "chunk_bytes": self.chunk_bytes,
            "files": {name: st.to_dict() for name, st in sorted(self.files.items())},
        }
        body = BITMAP_MAGIC + json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
        tmp = self.partial_dir / f".bitmap.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp, "wb") as fh:
            fh.write(body)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.bitmap_path)

    def _close_fd(self, file_name: str) -> None:
        fd = self._fds.pop(file_name, None)
        if fd is not None:
            try:
                os.fsync(fd)
            except OSError:
                pass
            try:
                os.close(fd)
            except OSError:
                pass

    def _close_all_fds(self) -> None:
        for name in list(self._fds):
            self._close_fd(name)

    def _open_fd(self, st: _StagedFileState) -> int:
        fd = self._fds.get(st.file_name)
        if fd is not None:
            return fd
        target = safe_join(self.partial_dir, st.wire_name)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(os.fspath(target), os.O_RDWR | os.O_CREAT, 0o644)
        try:
            cur_size = os.fstat(fd).st_size
            if cur_size != st.wire_size:
                os.ftruncate(fd, st.wire_size)
        except BaseException:
            os.close(fd)
            raise
        self._fds[st.file_name] = fd
        return fd

    def file_bitmaps_b64(self) -> dict[str, str]:
        """Return ``{file_name: base64(rle_bitmap)}`` for ``RESUME`` handshakes."""
        with self._lock:
            return {name: st.bitmap.to_b64() for name, st in sorted(self.files.items())}

    def verify_peer(self, peer: PeerIdentity, header: Mapping[str, Any]) -> None:
        """Enforce mTLS peer identity binding against ``run_id`` and sender role."""
        if peer.run_id != self.run_id:
            raise AuthenticationError(
                f"peer run_id {peer.run_id!r} != expected {self.run_id!r} (node={peer.node_id!r})"
            )
        if peer.role not in self.allowed_sender_roles:
            raise AuthenticationError(
                f"peer role {peer.role!r} is not authorized to push weights (allowed={sorted(self.allowed_sender_roles)})"
            )
        hdr_run = str(header.get("run_id") or "")
        if hdr_run != peer.run_id:
            raise AuthenticationError(f"HELLO run_id {hdr_run!r} != authenticated peer run_id {peer.run_id!r}")
        hdr_role = str(header.get("sender_role") or "")
        if hdr_role and hdr_role != peer.role:
            raise AuthenticationError(f"HELLO sender_role {hdr_role!r} != authenticated peer role {peer.role!r}")

    def handle_hello(
        self,
        header: Mapping[str, Any],
        peer: PeerIdentity,
        *,
        track_stream: bool = False,
    ) -> dict[str, Any]:
        """Validate ``HELLO``, check free disk space, and return a ``RESUME`` header."""
        with self._lock:
            if header.get("protocol_version") != PROTOCOL_VERSION:
                raise ProtocolError(
                    f"protocol version mismatch: {header.get('protocol_version')!r} != {PROTOCOL_VERSION!r}"
                )
            self.verify_peer(peer, header)
            rk = ReleaseKey.from_dict(header.get("release_key", {}))
            if rk != self.release_key:
                raise ProtocolError(f"HELLO release_key {rk} != session {self.release_key}")
            chunk_bytes = int(header.get("chunk_bytes", DEFAULT_CHUNK_BYTES))
            if not MIN_CHUNK_BYTES <= chunk_bytes <= MAX_CHUNK_BYTES:
                raise ProtocolError(f"invalid chunk_bytes: {chunk_bytes}")
            requested_alg = str(header.get("hash_alg", HASH_SHA256))
            accepted_alg = negotiate_hash_alg(
                requested_alg,
                supported=supported_hash_algs(blake3_hasher=self._blake3_hasher),
            )

            expected = header.get("expected_files") or {}
            if not isinstance(expected, Mapping):
                raise ProtocolError("expected_files must be a mapping")
            validated_expected: dict[str, int] = {}
            total_expected_bytes = 0
            for raw_name, raw_size in expected.items():
                clean = validate_relative_path(str(raw_name))
                size = int(raw_size)
                if size < 0:
                    raise ProtocolError(f"negative size for expected file {clean!r}")
                validated_expected[clean] = size
                total_expected_bytes += size

            # Account for bytes already staged when resuming so we do not double-count.
            already_staged = 0
            for name, st in self.files.items():
                if name in validated_expected:
                    already_staged += min(st.wire_size, validated_expected[name])
            remaining_need = max(0, total_expected_bytes - already_staged)

            # Disk preflight before creating .partial or accepting any bytes.
            if remaining_need > 0:
                try:
                    disk_space.check_free(
                        self.cache_dir,
                        remaining_need,
                        f"direct weight stream {self.release_key.path}",
                    )
                except disk_space.InsufficientDiskSpace as exc:
                    self.state = SessionState.FAILED
                    self.failure_reason = "insufficient_disk_space"
                    raise exc

            if self.files and chunk_bytes != self.chunk_bytes:
                # Chunk geometry changed across reconnect: discard incompatible partial state.
                self._close_all_fds()
                shutil.rmtree(self.partial_dir, ignore_errors=True)
                self.files.clear()
            elif self._active_streams == 0 and (
                self.state == SessionState.PAUSED or any(st.bitmap.count_set() > 0 for st in self.files.values())
            ):
                self.stats.resumes += 1
                resumed_now = sum(st.bitmap.count_set() for st in self.files.values())
                if resumed_now > self.stats.chunks_resumed:
                    self.stats.chunks_resumed = resumed_now

            now = time.monotonic()
            if self.stats.started_at is None:
                self.stats.started_at = now
            self.stats.last_progress_at = now
            self._sender_roles.add(peer.role)
            self._last_peer_role = peer.role
            self.hash_alg = accepted_alg
            self.stats.digest_algo = accepted_alg
            self.chunk_bytes = chunk_bytes
            self.expected_files.update(validated_expected)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self.partial_dir.mkdir(parents=True, exist_ok=True)
            self.state = SessionState.RECEIVING
            if track_stream:
                self._active_streams += 1
            self._persist_bitmap()
            return resume_header(
                release_key=self.release_key,
                accepted_hash_alg=self.hash_alg,
                file_bitmaps=self.file_bitmaps_b64(),
            )

    def handle_file_meta(self, header: Mapping[str, Any]) -> None:
        """Register file metadata and pre-allocate sparse staging file."""
        with self._lock:
            if self.state not in (SessionState.RECEIVING, SessionState.PAUSED):
                raise ProtocolError(f"FILE_META not allowed in state {self.state.value}")
            file_name = validate_relative_path(str(header.get("file_name", "")))
            wire_name = validate_relative_path(str(header.get("wire_name", file_name)))
            mode = str(header.get("mode", MODE_FULL))
            if mode not in VALID_MODES:
                raise ProtocolError(f"invalid file mode: {mode!r}")
            wire_size = int(header["wire_size"])
            target_size = int(header["target_size"])
            if wire_size < 0 or target_size < 0:
                raise ProtocolError("file sizes must be non-negative")
            target_sha256 = _validate_sha256_hex(header.get("target_sha256"), field_name="target_sha256")
            wire_sha256 = _validate_sha256_hex(header.get("wire_sha256"), field_name="wire_sha256")
            num_chunks = int(header["num_chunks"])
            expected_chunks = 0 if wire_size == 0 else math.ceil(wire_size / self.chunk_bytes)
            if num_chunks != expected_chunks:
                raise ProtocolError(
                    f"FILE_META num_chunks {num_chunks} != expected {expected_chunks} for size {wire_size}"
                )
            if self.expected_files and file_name in self.expected_files and wire_size > self.expected_files[file_name]:
                raise IntegrityError(
                    f"FILE_META wire_size {wire_size} exceeds HELLO declared size {self.expected_files[file_name]} "
                    f"for {file_name!r}"
                )

            existing = self.files.get(file_name)
            if (
                existing is not None
                and existing.wire_name == wire_name
                and existing.wire_size == wire_size
                and existing.wire_sha256 == wire_sha256
                and existing.target_sha256 == target_sha256
                and existing.num_chunks == num_chunks
            ):
                # Re-announced on resume: keep existing bitmap and staged bytes.
                if not existing.verified:
                    self._open_fd(existing)
                return

            # Fresh file or changed metadata: check disk space if not previously preflighted.
            if file_name not in self.expected_files and wire_size > 0:
                disk_space.check_free(
                    self.cache_dir,
                    wire_size,
                    f"direct weight stream file {file_name}",
                )

            if existing is not None:
                self._close_fd(file_name)
                old_path = safe_join(self.partial_dir, existing.wire_name)
                old_path.unlink(missing_ok=True)

            st = _StagedFileState(
                file_name=file_name,
                wire_name=wire_name,
                mode=mode,
                wire_size=wire_size,
                target_size=target_size,
                target_sha256=target_sha256,
                wire_sha256=wire_sha256,
                num_chunks=num_chunks,
                chunk_bytes=self.chunk_bytes,
                bitmap=ChunkBitmap(num_chunks),
                verified=False,
                delta_base=dict(header["delta_base"]) if header.get("delta_base") is not None else None,
            )
            self.files[file_name] = st
            self._open_fd(st)
            if wire_size == 0:
                self._verify_completed_file(st)
            self._persist_bitmap()

    def _record_verify_timing(self, nbytes: int, elapsed_s: float) -> None:
        self.stats.verify_s += max(0.0, elapsed_s)
        self.stats.verify_bytes += max(0, int(nbytes))
        if self.stats.verify_s > 0.0 and self.stats.verify_bytes > 0:
            self.stats.verify_gib_s = round(
                (self.stats.verify_bytes / (1024 ** 3)) / self.stats.verify_s,
                3,
            )

    def verify_metrics(self) -> dict[str, Any]:
        """Return structured verification algorithm, latency, and throughput metrics."""
        with self._lock:
            return {
                "digest_algo": self.stats.digest_algo,
                "verify_s": round(self.stats.verify_s, 6),
                "verify_bytes": int(self.stats.verify_bytes),
                "verify_gib_s": float(self.stats.verify_gib_s),
            }

    def handle_chunk_data(
        self,
        header: Mapping[str, Any],
        payload: bytes | bytearray | memoryview,
        *,
        sender_role: str | None = None,
    ) -> tuple[bool, dict[str, Any]]:
        """Verify chunk digest, write out-of-order via ``os.pwrite``, and return ACK/NACK."""
        with self._lock:
            if self.state != SessionState.RECEIVING:
                raise ProtocolError(f"CHUNK_DATA not allowed in state {self.state.value}")
            file_name = validate_relative_path(str(header.get("file_name", "")))
            st = self.files.get(file_name)
            if st is None:
                raise ProtocolError(f"CHUNK_DATA received before FILE_META for {file_name!r}")
            chunk_index = int(header["chunk_index"])
            offset = int(header["offset"])
            length = int(header["length"])
            if not 0 <= chunk_index < st.num_chunks:
                raise ProtocolError(f"chunk_index {chunk_index} out of range [0, {st.num_chunks})")
            expected_offset = chunk_index * st.chunk_bytes
            expected_len = _expected_chunk_length(st.wire_size, st.chunk_bytes, chunk_index, st.num_chunks)
            if offset != expected_offset or length != expected_len or len(payload) != length:
                raise IntegrityError(
                    f"chunk bounds mismatch for {file_name!r}[{chunk_index}]: "
                    f"offset={offset}/{expected_offset}, length={length}/{expected_len}, payload={len(payload)}"
                )
            if offset + length > st.wire_size:
                raise IntegrityError(f"chunk writes past declared wire_size for {file_name!r}")
            hash_alg = self.hash_alg
            blake3_hasher = self._blake3_hasher

        # Hash outside the session lock so multi-stream chunk striping verifies in parallel.
        verify_t0 = time.perf_counter()
        actual_digest = compute_chunk_digest(payload, hash_alg, blake3_hasher=blake3_hasher)
        verify_dt = max(time.perf_counter() - verify_t0, 1e-9)

        with self._lock:
            if self.state != SessionState.RECEIVING:
                raise ProtocolError(f"CHUNK_DATA not allowed in state {self.state.value}")
            st = self.files.get(file_name)
            if st is None:
                raise ProtocolError(f"CHUNK_DATA received before FILE_META for {file_name!r}")
            self._record_verify_timing(length, verify_dt)

            declared_digest = str(header.get("chunk_digest") or "")
            if actual_digest != declared_digest:
                self.stats.chunks_rejected_nack += 1
                return False, chunk_nack_header(
                    file_name=file_name,
                    chunk_index=chunk_index,
                    reason="digest_mismatch",
                )

            if st.verified or st.bitmap.is_set(chunk_index):
                self.stats.chunks_duplicate += 1
                return True, chunk_ack_header(file_name=file_name, chunk_index=chunk_index, status="duplicate")

            fd = self._open_fd(st)
            _pwrite_all(fd, payload, offset)
            st.bitmap.set(chunk_index)
            self.stats.chunks_received += 1
            self.stats.bytes_received += length
            self.stats.last_progress_at = time.monotonic()
            role = sender_role or self._last_peer_role
            if role == "trainer":
                self.stats.wan_bytes += length
            elif role in ("seed", "relay"):
                self.stats.p2p_bytes += length

            if self._on_chunk_verified is not None:
                self._on_chunk_verified(file_name, chunk_index, offset, payload)

            if st.bitmap.is_complete():
                self._verify_completed_file(st)
            self._persist_bitmap()
            return True, chunk_ack_header(file_name=file_name, chunk_index=chunk_index, status="ok")

    def _verify_completed_file(self, st: _StagedFileState) -> None:
        self._close_fd(st.file_name)
        staged_path = safe_join(self.partial_dir, st.wire_name)
        actual_size = staged_path.stat().st_size
        if actual_size != st.wire_size:
            staged_path.unlink(missing_ok=True)
            st.bitmap = ChunkBitmap(st.num_chunks)
            st.verified = False
            self._persist_bitmap()
            self.state = SessionState.FAILED
            self.failure_reason = "file_size_mismatch"
            raise IntegrityError(
                f"file {st.file_name!r} size {actual_size} != declared wire_size {st.wire_size}"
            )
        verify_t0 = time.perf_counter()
        actual_sha = compute_file_sha256(staged_path)
        self._record_verify_timing(actual_size, max(time.perf_counter() - verify_t0, 1e-9))
        if actual_sha != st.wire_sha256:
            staged_path.unlink(missing_ok=True)
            st.bitmap = ChunkBitmap(st.num_chunks)
            st.verified = False
            self._persist_bitmap()
            self.state = SessionState.FAILED
            self.failure_reason = "file_sha256_mismatch"
            raise IntegrityError(
                f"file {st.file_name!r} SHA-256 {actual_sha} != declared {st.wire_sha256}"
            )
        st.verified = True
        self.stats.files_verified += 1
        if self._on_file_verified is not None:
            self._on_file_verified(st.file_name, staged_path)

    def handle_release_manifest(self, header: Mapping[str, Any]) -> dict[str, Any]:
        """Verify complete manifest consistency and atomically commit to ``READY``."""
        with self._lock:
            if self.state == SessionState.READY:
                return ready_ack_header(release_key=self.release_key, state="ready")
            if self.state != SessionState.RECEIVING:
                raise ProtocolError(f"RELEASE_MANIFEST not allowed in state {self.state.value}")

            rk = ReleaseKey.from_dict(header.get("release_key", {}))
            if rk != self.release_key:
                raise ProtocolError(f"RELEASE_MANIFEST release_key {rk} != session {self.release_key}")
            record = header.get("record")
            if not isinstance(record, Mapping):
                raise ProtocolError("RELEASE_MANIFEST record must be a JSON object")
            expected_manifest_sha = str(header.get("manifest_sha256") or "")
            actual_manifest_sha = canonical_manifest_sha256(record)
            if expected_manifest_sha != actual_manifest_sha:
                self.state = SessionState.FAILED
                self.failure_reason = "manifest_sha256_mismatch"
                raise IntegrityError(
                    f"manifest SHA-256 {actual_manifest_sha} != declared {expected_manifest_sha}"
                )
            try:
                release = PolicyRelease.from_record(dict(record))
            except PolicyReleaseError as exc:
                raise ProtocolError(f"invalid release record in RELEASE_MANIFEST: {exc}") from exc

            if (
                release.seq != self.release_key.seq
                or release.version != self.release_key.version
                or release.path != self.release_key.path
                or release.policy_hash != self.release_key.policy_hash
            ):
                raise IntegrityError("RELEASE_MANIFEST record fields do not match release_key")

            manifest_files = release.files
            if not manifest_files:
                raise ProtocolError("RELEASE_MANIFEST must declare non-empty files mapping")

            self.state = SessionState.MATERIALIZING
            self._close_all_fds()

            # Validate every declared file path, presence, size, and SHA-256.
            expected_digests: dict[str, str] = {}
            if release.file_sha256:
                expected_digests.update(release.file_sha256)
            elif release.delta and isinstance(release.delta.get("files"), Mapping):
                for fname, entry in release.delta["files"].items():
                    expected_digests[str(fname)] = str(entry["sha256"])

            declared_wire_names: set[str] = set()
            for raw_name, declared_size in manifest_files.items():
                clean_name = validate_relative_path(str(raw_name))
                size = int(declared_size)
                if size < 0:
                    raise IntegrityError(f"negative declared size for {clean_name!r}")
                st = self._find_staged_file(clean_name)
                if st is None or not st.verified:
                    self.state = SessionState.FAILED
                    self.failure_reason = "incomplete_release"
                    raise IntegrityError(f"manifest file {clean_name!r} missing or unverified")
                if st.wire_size != size:
                    self.state = SessionState.FAILED
                    self.failure_reason = "file_size_mismatch"
                    raise IntegrityError(
                        f"manifest file {clean_name!r} size {st.wire_size} != declared {size}"
                    )
                staged_path = safe_join(self.partial_dir, st.wire_name)
                if not staged_path.is_file() or staged_path.stat().st_size != size:
                    self.state = SessionState.FAILED
                    self.failure_reason = "file_size_mismatch"
                    raise IntegrityError(f"staged file {clean_name!r} missing or wrong size on disk")
                expected_sha = expected_digests.get(st.file_name) or expected_digests.get(clean_name)
                if expected_sha is not None:
                    check_target = st.wire_sha256 if release.delta is None else st.target_sha256
                    if check_target != expected_sha:
                        self.state = SessionState.FAILED
                        self.failure_reason = "file_sha256_mismatch"
                        raise IntegrityError(
                            f"manifest SHA-256 mismatch for {clean_name!r}: {check_target} != {expected_sha}"
                        )
                    if release.delta is None:
                        disk_sha = compute_file_sha256(staged_path)
                        if disk_sha != expected_sha:
                            staged_path.unlink(missing_ok=True)
                            self.state = SessionState.FAILED
                            self.failure_reason = "file_sha256_mismatch"
                            raise IntegrityError(
                                f"on-disk SHA-256 mismatch for {clean_name!r}: {disk_sha} != {expected_sha}"
                            )
                declared_wire_names.add(st.wire_name)

            # Remove bitmap checkpoint file before atomic directory commit.
            self.bitmap_path.unlink(missing_ok=True)

            # Write RELEASE.json into partial staging directory.
            record_path = self.partial_dir / RECORD
            record_bytes = json.dumps(dict(record), sort_keys=True, indent=2).encode("utf-8")
            with open(record_path, "wb") as fh:
                fh.write(record_bytes)
                fh.flush()
                os.fsync(fh.fileno())

            # Materialize delta releases through DeltaMirror hook if applicable, else atomic rename.
            if release.delta is not None and self._delta_materializer is not None:
                try:
                    ready_path = self._delta_materializer(release, self.partial_dir)
                except IntegrityError:
                    shutil.rmtree(self.partial_dir, ignore_errors=True)
                    self.state = SessionState.FAILED
                    self.failure_reason = "chunk_corrupt"
                    raise
                except BaseException:
                    shutil.rmtree(self.partial_dir, ignore_errors=True)
                    self.state = SessionState.FALLBACK_STORE
                    self.failure_reason = "delta_base_missing"
                    raise
                shutil.rmtree(self.partial_dir, ignore_errors=True)
                self.ready_dir = ready_path
            else:
                self._atomic_commit_dir()
                self.ready_dir = self.target_dir

            self.committed_release = release
            self.stats.ready_at = time.monotonic()
            self.stats.last_progress_at = self.stats.ready_at
            self.state = SessionState.READY
            return ready_ack_header(release_key=self.release_key, state="ready")

    def delivery_source(self) -> str:
        """Infer ``direct_wan`` vs ``p2p_fanout`` from authenticated sender roles."""
        with self._lock:
            if self.stats.p2p_bytes > 0 and self.stats.wan_bytes == 0:
                return "p2p_fanout"
            if self.stats.wan_bytes > 0 or "trainer" in self._sender_roles:
                return "direct_wan"
            if "seed" in self._sender_roles or "relay" in self._sender_roles:
                return "p2p_fanout"
            return "direct_wan"

    def progress_counts(self) -> tuple[int, int]:
        """Return ``(verified_chunks, total_chunks)`` across staged files."""
        with self._lock:
            verified = sum(st.bitmap.count_set() for st in self.files.values())
            total = sum(st.num_chunks for st in self.files.values())
            return verified, total

    def _find_staged_file(self, name: str) -> _StagedFileState | None:
        if name in self.files:
            return self.files[name]
        for st in self.files.values():
            if st.wire_name == name:
                return st
        return None

    def _atomic_commit_dir(self) -> None:
        if self.target_dir.exists():
            aside = self.cache_dir / f".{self.release_key.path}.{os.getpid()}.{uuid.uuid4().hex}.stale"
            os.replace(self.target_dir, aside)
            shutil.rmtree(aside, ignore_errors=True)
        os.replace(self.partial_dir, self.target_dir)

    def pause(self) -> None:
        """Pause session after disconnect while preserving ``.partial`` and ``.bitmap.bin``."""
        with self._lock:
            self._close_all_fds()
            if self.state == SessionState.RECEIVING:
                self._persist_bitmap()
                self.state = SessionState.PAUSED

    def detach_stream(self, *, completed: bool = False) -> None:
        """Release one tracked incoming stream; pause only when no streams remain active."""
        with self._lock:
            self._active_streams = max(0, self._active_streams - 1)
            if self._active_streams == 0 and not completed and self.state == SessionState.RECEIVING:
                self._close_all_fds()
                self._persist_bitmap()
                self.state = SessionState.PAUSED

    def abort(self, *, reason: str = "aborted", cleanup: bool = True) -> None:
        """Abort session and optionally remove ``.partial`` staging directory."""
        with self._lock:
            self._close_all_fds()
            if self.state != SessionState.READY:
                if self.state != SessionState.FAILED:
                    self.state = SessionState.ABORTED
                    self.failure_reason = reason
                if cleanup:
                    shutil.rmtree(self.partial_dir, ignore_errors=True)

    def close(self) -> None:
        with self._lock:
            self._close_all_fds()


# ------------------------------------------------------------------ sender & receiver endpoints


@dataclass
class SendFileSpec:
    """Description of one local file to stream."""

    file_name: str
    local_path: Path
    wire_name: str | None = None
    mode: str = MODE_FULL
    target_size: int | None = None
    target_sha256: str | None = None
    wire_sha256: str | None = None
    delta_base: dict[str, Any] | None = None


@dataclass
class SenderStats:
    """Counters collected by :class:`DirectStreamSender`."""

    chunks_total: int = 0
    chunks_sent: int = 0
    chunks_skipped_resume: int = 0
    chunks_retransmitted: int = 0
    bytes_sent: int = 0
    accepted_hash_alg: str = HASH_SHA256
    parallel_streams_used: int = 1
    streams_reused: int = 0


class DirectStreamSender:
    """Client-side streamer pushing files and/or manifest over a :class:`WeightStreamTransport`."""

    def __init__(
        self,
        transport: WeightStreamTransport,
        *,
        sender_node_id: str,
        sender_role: str = "trainer",
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
        hash_alg: str | None = None,
        ack_window: int = DEFAULT_ACK_WINDOW,
        max_chunk_retries: int = MAX_CHUNK_RETRIES,
        max_parallel_streams: int | None = None,
        control_service: str | None = None,
        blake3_hasher: Callable[[bytes | bytearray | memoryview], str] | None = None,
    ) -> None:
        self.transport = transport
        self.sender_node_id = sender_node_id
        self.sender_role = sender_role
        self.chunk_bytes = int(chunk_bytes)
        self.hash_alg = (
            default_stream_hash_alg(blake3_hasher=blake3_hasher)
            if hash_alg is None
            else str(hash_alg)
        )
        self.ack_window = max(1, min(int(ack_window), MAX_ACK_WINDOW))
        self.max_chunk_retries = max(0, int(max_chunk_retries))
        if max_parallel_streams is None:
            inferred = int(getattr(transport, "max_parallel_streams", DEFAULT_STREAM_PARALLEL_STREAMS))
            self.max_parallel_streams = max(1, min(inferred, MAX_STREAM_PARALLEL_STREAMS))
        else:
            if (
                isinstance(max_parallel_streams, bool)
                or not isinstance(max_parallel_streams, int)
                or not 1 <= max_parallel_streams <= MAX_STREAM_PARALLEL_STREAMS
            ):
                raise ValueError(
                    f"max_parallel_streams must be an integer in [1, {MAX_STREAM_PARALLEL_STREAMS}], "
                    f"got {max_parallel_streams!r}"
                )
            self.max_parallel_streams = int(max_parallel_streams)
        self.control_service = (
            control_service
            if control_service is not None
            else getattr(transport, "control_service", None)
        )
        self._blake3_hasher = blake3_hasher

    def _acquire_bulk(
        self,
        peer_id: str,
        service: str,
        *,
        run_id: str,
        timeout_s: float,
    ) -> tuple[ByteStream, bool]:
        acquire_fn = getattr(self.transport, "acquire_bulk_stream", None)
        if callable(acquire_fn):
            stream = acquire_fn(peer_id, service, run_id=run_id, timeout_s=timeout_s)
            return stream, True
        return self.transport.open_stream(peer_id, service, run_id=run_id, timeout_s=timeout_s), False

    def _release_bulk(self, stream: ByteStream, *, pooled: bool, reusable: bool) -> None:
        if pooled:
            release_fn = getattr(self.transport, "release_bulk_stream", None)
            if callable(release_fn):
                release_fn(stream, reusable=reusable)
                return
        if reusable:
            try:
                stream.close_write()
            except OSError:
                pass
        stream.close()

    def _handshake_bulk_stream(
        self,
        *,
        peer_id: str,
        service: str,
        run_id: str,
        release_key: ReleaseKey,
        total_senders: int,
        expected_files: Mapping[str, int],
        timeout_s: float,
    ) -> tuple[ByteStream, bool, bool, str, dict[str, str]]:
        """Acquire a bulk stream and complete ``HELLO`` -> ``RESUME``, retrying once if a warm stream went stale."""
        hdr = hello_header(
            run_id=run_id,
            release_key=release_key,
            sender_node_id=self.sender_node_id,
            sender_role=self.sender_role,
            hash_alg=self.hash_alg,
            chunk_bytes=self.chunk_bytes,
            total_senders=total_senders,
            expected_files=expected_files,
        )
        for attempt in range(2):
            stream, pooled = self._acquire_bulk(peer_id, service, run_id=run_id, timeout_s=timeout_s)
            was_reused = bool(getattr(stream, "reused_from_pool", False))
            try:
                write_frame(stream, FrameType.HELLO, hdr)
                resp = read_frame(stream)
            except (EOFError, OSError, WeightStreamError) as exc:
                self._release_bulk(stream, pooled=pooled, reusable=False)
                if was_reused and attempt == 0 and not isinstance(
                    exc, (AuthenticationError, ProtocolError, StreamAbortedError)
                ):
                    continue
                raise
            try:
                if resp.frame_type == FrameType.ABORT:
                    raise StreamAbortedError(
                        f"peer aborted during HELLO: {resp.header.get('reason')}",
                        reason=str(resp.header.get("reason") or "aborted"),
                    )
                if resp.frame_type != FrameType.RESUME:
                    raise ProtocolError(f"expected RESUME after HELLO, got {resp.frame_type.name}")
                if resp.header.get("reject_reason"):
                    raise StreamAbortedError(
                        f"peer rejected HELLO: {resp.header['reject_reason']}",
                        reason=str(resp.header["reject_reason"]),
                    )
                accepted_alg = str(resp.header.get("accepted_hash_alg", HASH_SHA256))
                raw_bitmaps = {str(k): str(v) for k, v in (resp.header.get("file_bitmaps") or {}).items()}
                return stream, pooled, was_reused, accepted_alg, raw_bitmaps
            except BaseException:
                self._release_bulk(stream, pooled=pooled, reusable=False)
                raise
        raise ConnectionError("failed to acquire healthy bulk stream")

    def push_release(
        self,
        *,
        peer_id: str,
        service: str,
        run_id: str,
        release_key: ReleaseKey,
        files: Sequence[SendFileSpec],
        manifest_record: Mapping[str, Any] | None = None,
        total_senders: int = 1,
        chunk_order_fn: Callable[[list[int]], list[int]] | None = None,
        timeout_s: float = 30.0,
        max_parallel_streams: int | None = None,
    ) -> SenderStats:
        """Push ``files`` (and optional ``manifest_record``) to ``peer_id``."""
        eff_parallel = self.max_parallel_streams if max_parallel_streams is None else int(max_parallel_streams)
        if eff_parallel < 1 or eff_parallel > MAX_STREAM_PARALLEL_STREAMS:
            raise ValueError(
                f"max_parallel_streams must be in [1, {MAX_STREAM_PARALLEL_STREAMS}], got {eff_parallel!r}"
            )
        stats = SenderStats()
        prepared: list[tuple[SendFileSpec, int, str, str, int]] = []
        expected_files: dict[str, int] = {}
        for spec in files:
            clean_name = validate_relative_path(spec.file_name)
            wire_size = spec.local_path.stat().st_size
            wire_sha = spec.wire_sha256 or compute_file_sha256(spec.local_path)
            target_sha = spec.target_sha256 or wire_sha
            num_chunks = 0 if wire_size == 0 else math.ceil(wire_size / self.chunk_bytes)
            prepared.append((spec, wire_size, wire_sha, target_sha, num_chunks))
            expected_files[clean_name] = wire_size
            stats.chunks_total += num_chunks

        if eff_parallel > 1:
            return self._push_release_parallel(
                peer_id=peer_id,
                service=service,
                run_id=run_id,
                release_key=release_key,
                prepared=prepared,
                expected_files=expected_files,
                manifest_record=manifest_record,
                total_senders=total_senders,
                chunk_order_fn=chunk_order_fn,
                timeout_s=timeout_s,
                max_parallel_streams=eff_parallel,
                stats=stats,
            )

        with self.transport.open_stream(peer_id, service, run_id=run_id, timeout_s=timeout_s) as stream:
            write_frame(
                stream,
                FrameType.HELLO,
                hello_header(
                    run_id=run_id,
                    release_key=release_key,
                    sender_node_id=self.sender_node_id,
                    sender_role=self.sender_role,
                    hash_alg=self.hash_alg,
                    chunk_bytes=self.chunk_bytes,
                    total_senders=total_senders,
                    expected_files=expected_files,
                ),
            )
            resp = read_frame(stream)
            if resp.frame_type == FrameType.ABORT:
                raise StreamAbortedError(
                    f"peer aborted during HELLO: {resp.header.get('reason')}",
                    reason=str(resp.header.get("reason") or "aborted"),
                )
            if resp.frame_type != FrameType.RESUME:
                raise ProtocolError(f"expected RESUME after HELLO, got {resp.frame_type.name}")
            if resp.header.get("reject_reason"):
                raise StreamAbortedError(
                    f"peer rejected HELLO: {resp.header['reject_reason']}",
                    reason=str(resp.header["reject_reason"]),
                )
            accepted_alg = str(resp.header.get("accepted_hash_alg", HASH_SHA256))
            stats.accepted_hash_alg = accepted_alg
            raw_bitmaps = resp.header.get("file_bitmaps") or {}

            for spec, wire_size, wire_sha, target_sha, num_chunks in prepared:
                wire_name = spec.wire_name or spec.file_name
                target_size = wire_size if spec.target_size is None else int(spec.target_size)
                write_frame(
                    stream,
                    FrameType.FILE_META,
                    file_meta_header(
                        file_name=spec.file_name,
                        wire_name=wire_name,
                        mode=spec.mode,
                        wire_size=wire_size,
                        target_size=target_size,
                        target_sha256=target_sha,
                        wire_sha256=wire_sha,
                        num_chunks=num_chunks,
                        delta_base=spec.delta_base,
                    ),
                )
                if num_chunks == 0:
                    continue

                if spec.file_name in raw_bitmaps:
                    bm = ChunkBitmap.from_b64(str(raw_bitmaps[spec.file_name]), expected_num_chunks=num_chunks)
                else:
                    bm = ChunkBitmap(num_chunks)

                pending = bm.missing_indices()
                stats.chunks_skipped_resume += num_chunks - len(pending)
                if chunk_order_fn is not None:
                    pending = list(chunk_order_fn(pending))

                self._send_file_chunks(
                    stream=stream,
                    release_key=release_key,
                    spec=spec,
                    wire_size=wire_size,
                    num_chunks=num_chunks,
                    indices=pending,
                    hash_alg=accepted_alg,
                    stats=stats,
                )

            if manifest_record is not None:
                write_frame(
                    stream,
                    FrameType.RELEASE_MANIFEST,
                    release_manifest_header(release_key=release_key, record=manifest_record),
                )
                ack = read_frame(stream)
                if ack.frame_type == FrameType.ABORT:
                    raise StreamAbortedError(
                        f"peer aborted during RELEASE_MANIFEST: {ack.header.get('reason')}",
                        reason=str(ack.header.get("reason") or "aborted"),
                    )
                if ack.frame_type != FrameType.READY_ACK or ack.header.get("state") != "ready":
                    raise ProtocolError(f"unexpected response to RELEASE_MANIFEST: {ack.frame_type.name} {ack.header}")

            stream.close_write()
        return stats

    def _push_release_parallel(
        self,
        *,
        peer_id: str,
        service: str,
        run_id: str,
        release_key: ReleaseKey,
        prepared: list[tuple[SendFileSpec, int, str, str, int]],
        expected_files: Mapping[str, int],
        manifest_record: Mapping[str, Any] | None,
        total_senders: int,
        chunk_order_fn: Callable[[list[int]], list[int]] | None,
        timeout_s: float,
        max_parallel_streams: int,
        stats: SenderStats,
    ) -> SenderStats:
        """Stripe independent chunks across up to ``max_parallel_streams`` warm ``bulk`` streams.

        Control/manifest commits are sent over the isolated ``control`` channel
        (via :func:`push_release_manifest`) once all chunk stripes complete.
        """
        stats_lock = threading.Lock()
        stream0, pooled0, reused0, accepted_alg, raw_bitmaps = self._handshake_bulk_stream(
            peer_id=peer_id,
            service=service,
            run_id=run_id,
            release_key=release_key,
            total_senders=total_senders,
            expected_files=expected_files,
            timeout_s=timeout_s,
        )
        stats.accepted_hash_alg = accepted_alg
        if reused0:
            stats.streams_reused += 1

        # Announce zero-byte files immediately and collect pending (file_idx, chunk_idx) tasks.
        pending_tasks: list[tuple[int, int]] = []
        stream0_ok = True
        try:
            for file_idx, (spec, wire_size, wire_sha, target_sha, num_chunks) in enumerate(prepared):
                if num_chunks == 0:
                    wire_name = spec.wire_name or spec.file_name
                    target_size = wire_size if spec.target_size is None else int(spec.target_size)
                    write_frame(
                        stream0,
                        FrameType.FILE_META,
                        file_meta_header(
                            file_name=spec.file_name,
                            wire_name=wire_name,
                            mode=spec.mode,
                            wire_size=wire_size,
                            target_size=target_size,
                            target_sha256=target_sha,
                            wire_sha256=wire_sha,
                            num_chunks=0,
                            delta_base=spec.delta_base,
                        ),
                    )
                    continue
                if spec.file_name in raw_bitmaps:
                    bm = ChunkBitmap.from_b64(str(raw_bitmaps[spec.file_name]), expected_num_chunks=num_chunks)
                else:
                    bm = ChunkBitmap(num_chunks)
                pending = bm.missing_indices()
                stats.chunks_skipped_resume += num_chunks - len(pending)
                if chunk_order_fn is not None:
                    pending = list(chunk_order_fn(pending))
                for cidx in pending:
                    pending_tasks.append((file_idx, cidx))
        except BaseException:
            stream0_ok = False
            self._release_bulk(stream0, pooled=pooled0, reusable=False)
            raise

        if not pending_tasks:
            self._release_bulk(stream0, pooled=pooled0, reusable=stream0_ok)
            if manifest_record is not None:
                manifest_svc = self.control_service or service
                push_release_manifest(
                    self.transport,
                    peer_id=peer_id,
                    service=manifest_svc,
                    run_id=run_id,
                    release_key=release_key,
                    record=manifest_record,
                    sender_node_id=self.sender_node_id,
                    sender_role=self.sender_role,
                    chunk_bytes=self.chunk_bytes,
                    hash_alg=accepted_alg,
                    total_senders=total_senders,
                    timeout_s=timeout_s,
                )
            return stats

        k = min(max_parallel_streams, len(pending_tasks))
        stats.parallel_streams_used = k
        stripes: list[list[tuple[int, int]]] = [pending_tasks[i::k] for i in range(k)]

        def _run_stripe(worker_idx: int, tasks: list[tuple[int, int]]) -> None:
            if worker_idx == 0:
                stream = stream0
                pooled = pooled0
            else:
                stream, pooled, was_reused, _alg, _bms = self._handshake_bulk_stream(
                    peer_id=peer_id,
                    service=service,
                    run_id=run_id,
                    release_key=release_key,
                    total_senders=total_senders,
                    expected_files=expected_files,
                    timeout_s=timeout_s,
                )
                if was_reused:
                    with stats_lock:
                        stats.streams_reused += 1

            ok = False
            try:
                by_file: dict[int, list[int]] = {}
                file_order: list[int] = []
                for fidx, cidx in tasks:
                    if fidx not in by_file:
                        by_file[fidx] = []
                        file_order.append(fidx)
                    by_file[fidx].append(cidx)

                local_stats = SenderStats(accepted_hash_alg=accepted_alg)
                for fidx in file_order:
                    spec, wire_size, wire_sha, target_sha, num_chunks = prepared[fidx]
                    wire_name = spec.wire_name or spec.file_name
                    target_size = wire_size if spec.target_size is None else int(spec.target_size)
                    write_frame(
                        stream,
                        FrameType.FILE_META,
                        file_meta_header(
                            file_name=spec.file_name,
                            wire_name=wire_name,
                            mode=spec.mode,
                            wire_size=wire_size,
                            target_size=target_size,
                            target_sha256=target_sha,
                            wire_sha256=wire_sha,
                            num_chunks=num_chunks,
                            delta_base=spec.delta_base,
                        ),
                    )
                    self._send_file_chunks(
                        stream=stream,
                        release_key=release_key,
                        spec=spec,
                        wire_size=wire_size,
                        num_chunks=num_chunks,
                        indices=by_file[fidx],
                        hash_alg=accepted_alg,
                        stats=local_stats,
                    )
                with stats_lock:
                    stats.chunks_sent += local_stats.chunks_sent
                    stats.bytes_sent += local_stats.bytes_sent
                    stats.chunks_retransmitted += local_stats.chunks_retransmitted
                ok = True
            finally:
                self._release_bulk(stream, pooled=pooled, reusable=ok)

        first_exc: BaseException | None = None
        if k == 1:
            _run_stripe(0, stripes[0])
        else:
            with ThreadPoolExecutor(max_workers=k, thread_name_prefix="yeto-bulk-stripe") as pool:
                futs = [pool.submit(_run_stripe, idx, stripes[idx]) for idx in range(k)]
                for fut in futs:
                    try:
                        fut.result()
                    except BaseException as exc:
                        if first_exc is None:
                            first_exc = exc
            if first_exc is not None:
                raise first_exc

        if manifest_record is not None:
            manifest_svc = self.control_service or service
            push_release_manifest(
                self.transport,
                peer_id=peer_id,
                service=manifest_svc,
                run_id=run_id,
                release_key=release_key,
                record=manifest_record,
                sender_node_id=self.sender_node_id,
                sender_role=self.sender_role,
                chunk_bytes=self.chunk_bytes,
                hash_alg=accepted_alg,
                total_senders=total_senders,
                timeout_s=timeout_s,
            )
        return stats

    def _send_file_chunks(
        self,
        *,
        stream: ByteStream,
        release_key: ReleaseKey,
        spec: SendFileSpec,
        wire_size: int,
        num_chunks: int,
        indices: list[int],
        hash_alg: str,
        stats: SenderStats,
    ) -> None:
        retries: dict[int, int] = {}
        queue = list(indices)
        buf = bytearray(self.chunk_bytes)

        with open(spec.local_path, "rb") as fh:
            while queue:
                batch = queue[: self.ack_window]
                del queue[: self.ack_window]
                for idx in batch:
                    offset = idx * self.chunk_bytes
                    length = _expected_chunk_length(wire_size, self.chunk_bytes, idx, num_chunks)
                    fh.seek(offset)
                    view = memoryview(buf)[:length]
                    read_n = fh.readinto(view)
                    if read_n != length:
                        raise OSError(f"short read on {spec.local_path} at offset {offset}: {read_n} != {length}")
                    digest = compute_chunk_digest(view, hash_alg, blake3_hasher=self._blake3_hasher)
                    write_frame(
                        stream,
                        FrameType.CHUNK_DATA,
                        chunk_data_header(
                            release_key=release_key,
                            file_name=spec.file_name,
                            chunk_index=idx,
                            offset=offset,
                            length=length,
                            encoding=spec.mode,
                            chunk_digest=digest,
                        ),
                        view,
                    )
                    stats.chunks_sent += 1
                    stats.bytes_sent += length

                for _ in range(len(batch)):
                    reply = read_frame(stream)
                    if reply.frame_type == FrameType.CHUNK_ACK:
                        continue
                    if reply.frame_type == FrameType.CHUNK_NACK:
                        bad_idx = int(reply.header["chunk_index"])
                        count = retries.get(bad_idx, 0) + 1
                        if count > self.max_chunk_retries:
                            raise IntegrityError(
                                f"chunk {spec.file_name}[{bad_idx}] exceeded max retries ({self.max_chunk_retries})"
                            )
                        retries[bad_idx] = count
                        stats.chunks_retransmitted += 1
                        queue.insert(0, bad_idx)
                        continue
                    if reply.frame_type == FrameType.ABORT:
                        raise StreamAbortedError(
                            f"peer aborted during chunk transfer: {reply.header.get('reason')}",
                            reason=str(reply.header.get("reason") or "aborted"),
                        )
                    raise ProtocolError(f"unexpected frame while awaiting chunk ACK: {reply.frame_type.name}")


class DirectStreamReceiverServer:
    """Transport listener dispatching incoming streams into :class:`DirectReleaseSession`s."""

    def __init__(
        self,
        transport: WeightStreamTransport,
        *,
        cache_dir: Path,
        run_id: str,
        service: str,
        allowed_sender_roles: frozenset[str] = DEFAULT_ALLOWED_SENDER_ROLES,
        blake3_hasher: Callable[[bytes | bytearray | memoryview], str] | None = None,
        delta_materializer: Callable[[PolicyRelease, Path], Path] | None = None,
        on_file_verified: Callable[[str, Path], None] | None = None,
        on_chunk_verified: Callable[[str, int, int, bytes | bytearray | memoryview], None] | None = None,
        on_release_ready: Callable[[DirectReleaseSession], None] | None = None,
        on_session_failed: Callable[[ReleaseKey, str], None] | None = None,
    ) -> None:
        self.transport = transport
        self.cache_dir = Path(cache_dir)
        self.run_id = run_id
        self.service = service
        self.allowed_sender_roles = allowed_sender_roles
        self._blake3_hasher = blake3_hasher
        self._delta_materializer = delta_materializer
        self._on_file_verified = on_file_verified
        self._on_chunk_verified = on_chunk_verified
        self._on_release_ready = on_release_ready
        self._on_session_failed = on_session_failed

        self._lock = threading.Lock()
        self._sessions: dict[ReleaseKey, DirectReleaseSession] = {}
        self.security_rejections: list[str] = []
        self._listener: StreamListener | None = None

    def start(self) -> StreamListener:
        self._listener = self.transport.listen(self.service, self._handle_stream)
        return self._listener

    def get_session(self, release_key: ReleaseKey) -> DirectReleaseSession | None:
        with self._lock:
            return self._sessions.get(release_key)

    def session_for_seq(self, seq: int, *, path: str | None = None) -> DirectReleaseSession | None:
        target_seq = int(seq)
        with self._lock:
            matches = [sess for rk, sess in self._sessions.items() if rk.seq == target_seq]
        if path is not None:
            for sess in reversed(matches):
                if sess.release_key.path == path:
                    return sess
        return matches[-1] if matches else None

    def sessions_snapshot(self) -> dict[ReleaseKey, DirectReleaseSession]:
        with self._lock:
            return dict(self._sessions)

    def set_delta_materializer(self, fn: Callable[[PolicyRelease, Path], Path] | None) -> None:
        with self._lock:
            self._delta_materializer = fn
            for sess in self._sessions.values():
                sess._delta_materializer = fn

    def set_on_release_ready(self, fn: Callable[[DirectReleaseSession], None] | None) -> None:
        with self._lock:
            self._on_release_ready = fn

    def set_on_session_failed(self, fn: Callable[[ReleaseKey, str], None] | None) -> None:
        with self._lock:
            self._on_session_failed = fn

    def trigger_fallback(self, release_key: ReleaseKey, *, reason: str = "channel_down") -> bool:
        with self._lock:
            sess = self._sessions.get(release_key)
        if sess is None or sess.state == SessionState.READY:
            return False
        sess.close()
        sess.state = SessionState.FALLBACK_STORE
        sess.failure_reason = reason
        if self._on_session_failed is not None:
            self._on_session_failed(release_key, reason)
        return True

    def _get_or_create_session(self, release_key: ReleaseKey) -> DirectReleaseSession:
        with self._lock:
            sess = self._sessions.get(release_key)
            if sess is None:
                sess = DirectReleaseSession(
                    self.cache_dir,
                    release_key,
                    run_id=self.run_id,
                    allowed_sender_roles=self.allowed_sender_roles,
                    blake3_hasher=self._blake3_hasher,
                    delta_materializer=self._delta_materializer,
                    on_file_verified=self._on_file_verified,
                    on_chunk_verified=self._on_chunk_verified,
                )
                self._sessions[release_key] = sess
            return sess

    def _handle_stream(self, stream: ByteStream) -> None:
        session: DirectReleaseSession | None = None
        tracked = False
        rk: ReleaseKey | None = None
        completed = False
        try:
            peer = self.transport.peer_identity(stream)
            pending_hello: Frame | None = None
            while True:
                if pending_hello is not None:
                    hello = pending_hello
                    pending_hello = None
                else:
                    try:
                        hello = read_frame(stream)
                    except EOFError:
                        break
                if hello.frame_type != FrameType.HELLO:
                    raise ProtocolError(f"first frame must be HELLO, got {hello.frame_type.name}")
                rk = ReleaseKey.from_dict(hello.header.get("release_key", {}))
                # Verify peer identity BEFORE creating a session or any directory on disk.
                if peer.run_id != self.run_id or peer.role not in self.allowed_sender_roles:
                    raise AuthenticationError(
                        f"rejected unauthorized peer node={peer.node_id!r} run_id={peer.run_id!r} role={peer.role!r}"
                    )
                hdr_run = str(hello.header.get("run_id") or "")
                if hdr_run != peer.run_id:
                    raise AuthenticationError(
                        f"HELLO run_id {hdr_run!r} does not match peer cert run_id {peer.run_id!r}"
                    )
                session = self._get_or_create_session(rk)
                resume_hdr = session.handle_hello(hello.header, peer, track_stream=True)
                tracked = True
                completed = False
                write_frame(stream, FrameType.RESUME, resume_hdr)

                # Preallocate reusable zero-copy receive buffer sized to negotiated chunk_bytes.
                recv_buf = bytearray(session.chunk_bytes)
                reused_for_next_hello = False

                while True:
                    try:
                        ftype, flags, hdr, payload_view = read_frame_into(stream, recv_buf)
                    except EOFError:
                        if not completed and any(not st.verified for st in session.files.values()):
                            session.last_disconnect_error = "EOFError: stream closed before file completion"
                        break
                    if ftype == FrameType.HELLO:
                        # Warm pooled bulk connection starting a subsequent release/stripe.
                        pending_hello = Frame(
                            frame_type=ftype,
                            header=hdr,
                            payload=bytes(payload_view),
                            flags=flags,
                        )
                        reused_for_next_hello = True
                        break
                    if ftype == FrameType.FILE_META:
                        session.handle_file_meta(hdr)
                    elif ftype == FrameType.CHUNK_DATA:
                        ok, reply_hdr = session.handle_chunk_data(hdr, payload_view, sender_role=peer.role)
                        write_frame(stream, FrameType.CHUNK_ACK if ok else FrameType.CHUNK_NACK, reply_hdr)
                    elif ftype == FrameType.RELEASE_MANIFEST:
                        ack_hdr = session.handle_release_manifest(hdr)
                        write_frame(stream, FrameType.READY_ACK, ack_hdr)
                        completed = True
                        cb = self._on_release_ready
                        if cb is not None:
                            try:
                                cb(session)
                            except Exception as cb_exc:  # noqa: BLE001 - observer failure never breaks wire ACK
                                _log.warning("on_release_ready callback failed for %s: %s", rk.path, cb_exc)
                        break
                    elif ftype == FrameType.ABORT:
                        reason = str(hdr.get("reason") or "peer_abort")
                        session.abort(reason=reason)
                        completed = True
                        if self._on_session_failed is not None:
                            self._on_session_failed(rk, reason)
                        break
                    else:
                        raise ProtocolError(f"unexpected frame {ftype.name} during session")

                if session is not None and tracked:
                    session.detach_stream(completed=completed or session.state == SessionState.READY)
                    tracked = False
                if not reused_for_next_hello:
                    break
        except AuthenticationError as exc:
            with self._lock:
                self.security_rejections.append(str(exc))
            _log.warning("weight stream auth rejected: %s", exc)
            self._safe_send_abort(stream, rk, reason="auth_rejected")
        except DeltaBaseMissingError as exc:
            _log.warning("weight stream delta base missing: %s", exc)
            completed = True
            if session is not None:
                session.close()
                session.state = SessionState.FALLBACK_STORE
                session.failure_reason = "delta_base_missing"
            self._safe_send_abort(stream, rk, reason="delta_base_missing")
            if rk is not None and self._on_session_failed is not None:
                self._on_session_failed(rk, "delta_base_missing")
        except disk_space.InsufficientDiskSpace as exc:
            _log.warning("weight stream disk preflight rejected: %s", exc)
            self._safe_send_abort(stream, rk, reason="insufficient_disk_space")
            if rk is not None and self._on_session_failed is not None:
                self._on_session_failed(rk, "insufficient_disk_space")
        except (InvalidPathError, ProtocolError, IntegrityError) as exc:
            _log.warning("weight stream protocol/integrity failure: %s", exc)
            wire_reason = type(exc).__name__
            if session is not None and isinstance(exc, (InvalidPathError, IntegrityError)):
                prev_reason = session.failure_reason
                session.abort(reason=prev_reason or wire_reason, cleanup=True)
            self._safe_send_abort(stream, rk, reason=wire_reason)
            if rk is not None and self._on_session_failed is not None:
                self._on_session_failed(rk, wire_reason)
        except (OSError, EOFError) as exc:
            if session is not None and not completed:
                session.last_disconnect_error = f"{type(exc).__name__}: {exc}"
        finally:
            if session is not None and tracked:
                session.detach_stream(completed=completed)
            stream.close()

    @staticmethod
    def _safe_send_abort(stream: ByteStream, rk: ReleaseKey | None, *, reason: str) -> None:
        try:
            write_frame(stream, FrameType.ABORT, abort_header(release_key=rk, reason=reason))
        except OSError:
            pass

    def close(self) -> None:
        if self._listener is not None:
            self._listener.close()
            self._listener = None
        with self._lock:
            for sess in self._sessions.values():
                sess.close()


# ------------------------------------------------------------------ ephemeral mTLS test CA


class MtlsCertAuthority:
    """Ephemeral self-signed CA issuing TLS 1.3 mTLS certs with SPIFFE peer identity.

    Uses ``cryptography`` when installed (fast, pure in-memory keygen) and falls
    back to the ``openssl`` CLI with an ``-extfile`` config compatible with both
    OpenSSL 3.x and macOS LibreSSL.
    """

    def __init__(self, *, common_name: str = "yeto-test-ca", prefer_openssl_cli: bool = False) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="yeto-mtls-ca-")
        self.root = Path(self._tmpdir.name)
        self.ca_cert_path = self.root / "ca.crt"
        self.ca_key_path = self.root / "ca.key"
        self._ca_cert_obj: Any = None
        self._ca_key_obj: Any = None
        self._use_cryptography = (not prefer_openssl_cli) and self._has_cryptography()
        self._serial_lock = threading.Lock()
        self._serial = 1
        if self._use_cryptography:
            self._init_ca_cryptography(common_name)
        else:
            self._init_ca_openssl(common_name)

    @staticmethod
    def _has_cryptography() -> bool:
        try:
            import cryptography.x509  # noqa: F401
        except ImportError:
            return False
        return True

    def _next_serial(self) -> int:
        with self._serial_lock:
            self._serial += 1
            return self._serial

    def _init_ca_cryptography(self, common_name: str) -> None:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.x509.oid import NameOID

        key = ec.generate_private_key(ec.SECP256R1())
        now = datetime.datetime.now(datetime.timezone.utc)
        subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name)])
        cert = (
            x509.CertificateBuilder()
            .subject_name(subject)
            .issuer_name(subject)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(minutes=5))
            .not_valid_after(now + datetime.timedelta(days=1))
            .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
            .add_extension(
                x509.KeyUsage(
                    digital_signature=True,
                    content_commitment=False,
                    key_encipherment=False,
                    data_encipherment=False,
                    key_agreement=False,
                    key_cert_sign=True,
                    crl_sign=True,
                    encipher_only=False,
                    decipher_only=False,
                ),
                critical=True,
            )
            .sign(key, hashes.SHA256())
        )
        self._ca_key_obj = key
        self._ca_cert_obj = cert
        self.ca_key_path.write_bytes(
            key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.PKCS8,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )
        self.ca_cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))

    def _init_ca_openssl(self, common_name: str) -> None:
        cnf = self.root / "ca.cnf"
        cnf.write_text(
            "[req]\n"
            "distinguished_name = dn\n"
            "x509_extensions = v3_ca\n"
            "prompt = no\n"
            "[dn]\n"
            f"CN = {common_name}\n"
            "[v3_ca]\n"
            "basicConstraints = critical, CA:TRUE\n"
            "keyUsage = critical, keyCertSign, cRLSign, digitalSignature\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                "openssl",
                "req",
                "-x509",
                "-sha256",
                "-newkey",
                "ec",
                "-pkeyopt",
                "ec_paramgen_curve:prime256v1",
                "-pkeyopt",
                "ec_param_enc:named_curve",
                "-nodes",
                "-days",
                "1",
                "-config",
                os.fspath(cnf),
                "-keyout",
                os.fspath(self.ca_key_path),
                "-out",
                os.fspath(self.ca_cert_path),
            ],
            check=True,
            capture_output=True,
        )

    def issue_peer_cert(self, identity: PeerIdentity) -> tuple[Path, Path]:
        """Issue a leaf certificate bound to ``identity``; return ``(cert_path, key_path)``."""
        serial = self._next_serial()
        cert_path = self.root / f"peer-{serial}.crt"
        key_path = self.root / f"peer-{serial}.key"
        if self._use_cryptography:
            self._issue_cryptography(identity, cert_path, key_path)
        else:
            self._issue_openssl(identity, serial, cert_path, key_path)
        return cert_path, key_path

    def _issue_cryptography(self, identity: PeerIdentity, cert_path: Path, key_path: Path) -> None:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

        key = ec.generate_private_key(ec.SECP256R1())
        now = datetime.datetime.now(datetime.timezone.utc)
        subject = x509.Name([
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, identity.cluster_id),
            x509.NameAttribute(NameOID.ORGANIZATIONAL_UNIT_NAME, identity.role),
            x509.NameAttribute(NameOID.COMMON_NAME, f"{identity.node_id}.{identity.cluster_id}"),
        ])
        san = x509.SubjectAlternativeName([
            x509.DNSName("localhost"),
            x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
            x509.UniformResourceIdentifier(identity.spiffe_uri()),
        ])
        cert = (
            x509.CertificateBuilder()
            .subject_name(subject)
            .issuer_name(self._ca_cert_obj.subject)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(minutes=5))
            .not_valid_after(now + datetime.timedelta(days=1))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(san, critical=False)
            .add_extension(
                x509.ExtendedKeyUsage([
                    ExtendedKeyUsageOID.SERVER_AUTH,
                    ExtendedKeyUsageOID.CLIENT_AUTH,
                ]),
                critical=False,
            )
            .sign(self._ca_key_obj, hashes.SHA256())
        )
        key_path.write_bytes(
            key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.PKCS8,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )
        cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))

    def _issue_openssl(self, identity: PeerIdentity, serial: int, cert_path: Path, key_path: Path) -> None:
        csr_path = self.root / f"peer-{serial}.csr"
        ext_path = self.root / f"peer-{serial}.ext"
        req_cnf = self.root / f"peer-{serial}.cnf"
        req_cnf.write_text(
            "[req]\n"
            "distinguished_name = dn\n"
            "prompt = no\n"
            "[dn]\n"
            f"O = {identity.cluster_id}\n"
            f"OU = {identity.role}\n"
            f"CN = {identity.node_id}.{identity.cluster_id}\n",
            encoding="utf-8",
        )
        ext_path.write_text(
            "basicConstraints = critical, CA:FALSE\n"
            "keyUsage = critical, digitalSignature, keyEncipherment\n"
            "extendedKeyUsage = serverAuth, clientAuth\n"
            f"subjectAltName = DNS:localhost, IP:127.0.0.1, URI:{identity.spiffe_uri()}\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                "openssl",
                "req",
                "-new",
                "-sha256",
                "-newkey",
                "ec",
                "-pkeyopt",
                "ec_paramgen_curve:prime256v1",
                "-pkeyopt",
                "ec_param_enc:named_curve",
                "-nodes",
                "-config",
                os.fspath(req_cnf),
                "-keyout",
                os.fspath(key_path),
                "-out",
                os.fspath(csr_path),
            ],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [
                "openssl",
                "x509",
                "-req",
                "-sha256",
                "-in",
                os.fspath(csr_path),
                "-CA",
                os.fspath(self.ca_cert_path),
                "-CAkey",
                os.fspath(self.ca_key_path),
                "-set_serial",
                str(serial),
                "-days",
                "1",
                "-extfile",
                os.fspath(ext_path),
                "-out",
                os.fspath(cert_path),
            ],
            check=True,
            capture_output=True,
        )

    def close(self) -> None:
        self._tmpdir.cleanup()

    def __enter__(self) -> "MtlsCertAuthority":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def extract_peer_identity(ssl_sock: ssl.SSLSocket) -> PeerIdentity:
    """Extract and validate :class:`PeerIdentity` from a verified mTLS socket."""
    cert = ssl_sock.getpeercert()
    if not cert:
        raise AuthenticationError("peer presented no verified certificate")
    sans = cert.get("subjectAltName") or ()
    subject = str(cert.get("subject") or "")
    for kind, value in sans:
        if kind == "URI" and isinstance(value, str) and value.startswith(f"spiffe://{SPIFFE_TRUST_DOMAIN}/"):
            return PeerIdentity.from_spiffe_uri(value, subject=subject)
    raise AuthenticationError("peer certificate missing SPIFFE identity SAN URI")


# ------------------------------------------------------------------ programmable fault injector


@dataclass
class FaultInjector:
    """Programmable fault injector for :class:`LoopbackMtlsTransport` simulations.

    Supports rate limiting, mid-stream disconnects (by byte count or by chunk
    count), bit-flip payload tampering on targeted chunks, and chunk drops.
    """

    bandwidth_limit_bps: float | None = None
    disconnect_after_bytes: int | None = None
    disconnect_after_chunks: int | None = None
    max_disconnects: int = 1
    # {(file_name, chunk_index): remaining_corruptions}
    corrupt_chunks: dict[tuple[str, int], int] = field(default_factory=dict)
    # {(file_name, chunk_index): remaining_drops}
    drop_chunks: dict[tuple[str, int], int] = field(default_factory=dict)

    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    disconnects_triggered: int = field(default=0, init=False)
    corruptions_triggered: int = field(default=0, init=False)
    drops_triggered: int = field(default=0, init=False)
    bytes_sent: int = field(default=0, init=False)
    chunks_seen: int = field(default=0, init=False)

    def maybe_throttle(self, nbytes: int) -> None:
        if self.bandwidth_limit_bps is not None and self.bandwidth_limit_bps > 0 and nbytes > 0:
            time.sleep(nbytes / float(self.bandwidth_limit_bps))

    def record_bytes_and_check_disconnect(self, nbytes: int) -> bool:
        with self._lock:
            self.bytes_sent += nbytes
            if (
                self.disconnect_after_bytes is not None
                and self.disconnects_triggered < self.max_disconnects
                and self.bytes_sent >= self.disconnect_after_bytes
            ):
                self.disconnects_triggered += 1
                return True
            return False

    def inspect_outbound_chunk(self, file_name: str, chunk_index: int) -> tuple[bool, bool, bool]:
        """Inspect an outbound ``CHUNK_DATA`` frame before it is transmitted.

        Returns ``(should_disconnect_before, should_corrupt, should_drop)``.
        When ``disconnect_after_chunks == N``, the first ``N`` chunks are
        transmitted normally and the connection is severed before chunk ``N+1``
        so all ``N`` earlier chunks are guaranteed acknowledged and persisted
        before the outage.
        """
        with self._lock:
            if (
                self.disconnect_after_chunks is not None
                and self.disconnects_triggered < self.max_disconnects
                and self.chunks_seen >= self.disconnect_after_chunks
            ):
                self.disconnects_triggered += 1
                return True, False, False

            key = (file_name, chunk_index)
            should_corrupt = False
            if self.corrupt_chunks.get(key, 0) > 0:
                self.corrupt_chunks[key] -= 1
                self.corruptions_triggered += 1
                should_corrupt = True

            should_drop = False
            if self.drop_chunks.get(key, 0) > 0:
                self.drop_chunks[key] -= 1
                self.drops_triggered += 1
                should_drop = True

            self.chunks_seen += 1
            return False, should_corrupt, should_drop


# ------------------------------------------------------------------ loopback TLS 1.3 mTLS transport


class _TlsSocketByteStream(ByteStream):
    """Concrete :class:`ByteStream` backed by a TLS 1.3 ``ssl.SSLSocket``."""

    def __init__(
        self,
        sock: ssl.SSLSocket,
        peer: PeerIdentity,
        *,
        faults: FaultInjector | None = None,
    ) -> None:
        self._sock = sock
        self._peer = peer
        self._faults = faults
        self._closed = False
        # Track frame parser state on outbound writes when fault injection is enabled.
        self._pending_chunk_action: tuple[bool, bool, bool] | None = None
        self._pending_chunk_payload_left: int = 0

    def read_exact(self, n: int) -> bytes:
        if n == 0:
            return b""
        buf = bytearray(n)
        self.readinto_exact(buf)
        return bytes(buf)

    def readinto_exact(self, buf: bytearray | memoryview) -> int:
        mv = memoryview(buf)
        total = len(mv)
        got = 0
        while got < total:
            chunk = self._sock.recv_into(mv[got:])
            if chunk == 0:
                raise EOFError(f"stream closed after {got}/{total} bytes")
            got += chunk
        return total

    def write_all(self, data: bytes | bytearray | memoryview) -> None:
        if self._faults is None:
            self._sock.sendall(data)
            return

        payload_to_send: bytes | bytearray | memoryview = data
        disconnect_after = False
        drop_now = False

        if self._pending_chunk_payload_left > 0:
            # This write carries the binary payload of a previously inspected CHUNK_DATA header.
            action = self._pending_chunk_action
            self._pending_chunk_payload_left = max(0, self._pending_chunk_payload_left - len(data))
            if self._pending_chunk_payload_left == 0:
                self._pending_chunk_action = None
            if action is not None:
                disconnect_after, should_corrupt, drop_now = action
                if should_corrupt and len(data) > 0:
                    mutated = bytearray(data)
                    mutated[0] ^= 0x01
                    payload_to_send = mutated
        elif len(data) >= FRAME_HEADER_SIZE and bytes(memoryview(data)[:4]) == FRAME_MAGIC:
            _magic, raw_type, _flags, header_len, payload_len = struct.unpack_from(FRAME_HEADER_FMT, data, 0)
            if raw_type == int(FrameType.CHUNK_DATA) and len(data) == FRAME_HEADER_SIZE + header_len:
                hdr = json.loads(bytes(memoryview(data)[FRAME_HEADER_SIZE:]).decode("utf-8"))
                action = self._faults.inspect_outbound_chunk(str(hdr["file_name"]), int(hdr["chunk_index"]))
                if action[0]:  # disconnect_after_chunks reached: sever cleanly before next chunk
                    self.close_write()
                    self.close()
                    raise ConnectionResetError("fault injector triggered mid-stream disconnect")
                if action[2]:  # drop_chunks: abort connection abruptly before delivering chunk
                    self.close()
                    raise ConnectionResetError("fault injector dropped chunk")
                self._pending_chunk_action = action
                self._pending_chunk_payload_left = payload_len

        if drop_now:
            self.close()
            raise ConnectionResetError("fault injector dropped chunk")

        self._faults.maybe_throttle(len(payload_to_send))
        self._sock.sendall(payload_to_send)

        if disconnect_after or self._faults.record_bytes_and_check_disconnect(len(payload_to_send)):
            self.close()
            raise ConnectionResetError("fault injector triggered mid-stream disconnect")

    def close_write(self) -> None:
        if not self._closed:
            try:
                self._sock.shutdown(socket.SHUT_WR)
            except OSError:
                pass

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._sock.close()
            except OSError:
                pass

    def peer_identity(self) -> PeerIdentity:
        return self._peer

    def set_timeout(self, timeout_s: float | None) -> None:
        self._sock.settimeout(timeout_s)


class _LoopbackMtlsListener(StreamListener):
    def __init__(
        self,
        sock: socket.socket,
        ssl_ctx: ssl.SSLContext,
        handler: Callable[[ByteStream], None],
        *,
        on_tls_error: Callable[[Exception], None] | None = None,
    ) -> None:
        self._sock = sock
        self._ssl_ctx = ssl_ctx
        self._handler = handler
        self._on_tls_error = on_tls_error
        host, port = sock.getsockname()[:2]
        self._address = f"{host}:{port}"
        self._port = int(port)
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._thread_lock = threading.Lock()
        self._accept_thread = threading.Thread(
            target=self._accept_loop,
            name=f"yeto-mtls-accept-{port}",
            daemon=True,
        )
        self._accept_thread.start()

    @property
    def address(self) -> str:
        return self._address

    @property
    def port(self) -> int:
        return self._port

    def _accept_loop(self) -> None:
        self._sock.settimeout(0.2)
        while not self._stop.is_set():
            try:
                conn, _addr = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            t = threading.Thread(
                target=self._serve_conn,
                args=(conn,),
                name=f"yeto-mtls-conn-{self._port}",
                daemon=True,
            )
            with self._thread_lock:
                self._threads = [x for x in self._threads if x.is_alive()]
                self._threads.append(t)
            t.start()

    def _serve_conn(self, raw_conn: socket.socket) -> None:
        try:
            raw_conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            set_tcp_notsent_lowat(raw_conn, 2 * 1024 * 1024)
            raw_conn.settimeout(10.0)
            tls_conn = self._ssl_ctx.wrap_socket(raw_conn, server_side=True)
        except Exception as exc:
            try:
                raw_conn.close()
            except OSError:
                pass
            if self._on_tls_error is not None:
                self._on_tls_error(exc)
            return
        try:
            peer = extract_peer_identity(tls_conn)
            stream = _TlsSocketByteStream(tls_conn, peer)
        except Exception as exc:
            try:
                tls_conn.close()
            except OSError:
                pass
            if self._on_tls_error is not None:
                self._on_tls_error(exc)
            return
        try:
            self._handler(stream)
        finally:
            stream.close()

    def close(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._accept_thread.join(timeout=2.0)
        with self._thread_lock:
            threads = list(self._threads)
        for t in threads:
            t.join(timeout=2.0)


class LoopbackMtlsTransport(WeightStreamTransport):
    """TLS 1.3 mutual-TLS loopback transport with programmable fault injection.

    Multiple :class:`LoopbackMtlsTransport` instances sharing an
    :class:`MtlsCertAuthority` and peer directory (``peer_endpoints``) establish
    real mutual-TLS 1.3 connections over ``127.0.0.1`` with X.509 SPIFFE
    identity verification (``cluster_id``, ``run_id``, ``role``, ``node_id``).
    """

    def __init__(
        self,
        *,
        ca: MtlsCertAuthority,
        identity: PeerIdentity,
        peer_endpoints: dict[tuple[str, str], tuple[str, int]] | None = None,
        faults: FaultInjector | None = None,
        trust_ca_cert_path: Path | None = None,
    ) -> None:
        self.ca = ca
        self.identity = identity
        self.peer_endpoints: dict[tuple[str, str], tuple[str, int]] = (
            peer_endpoints if peer_endpoints is not None else {}
        )
        self.faults = faults
        self.cert_path, self.key_path = ca.issue_peer_cert(identity)
        self._trust_ca = trust_ca_cert_path or ca.ca_cert_path
        self._listeners: list[_LoopbackMtlsListener] = []
        self._lock = threading.Lock()
        self.tls_handshake_errors: list[str] = []

    def _make_server_context(self) -> ssl.SSLContext:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_3
        ctx.verify_mode = ssl.CERT_REQUIRED
        ctx.load_verify_locations(cafile=os.fspath(self._trust_ca))
        ctx.load_cert_chain(certfile=os.fspath(self.cert_path), keyfile=os.fspath(self.key_path))
        return ctx

    def _make_client_context(self) -> ssl.SSLContext:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_3
        ctx.check_hostname = True
        ctx.verify_mode = ssl.CERT_REQUIRED
        ctx.load_verify_locations(cafile=os.fspath(self._trust_ca))
        ctx.load_cert_chain(certfile=os.fspath(self.cert_path), keyfile=os.fspath(self.key_path))
        return ctx

    def _record_tls_error(self, exc: Exception) -> None:
        with self._lock:
            self.tls_handshake_errors.append(str(exc))

    def listen(
        self,
        service: str,
        handler: Callable[[ByteStream], None],
    ) -> StreamListener:
        srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv_sock.bind(("127.0.0.1", 0))
        srv_sock.listen(64)
        listener = _LoopbackMtlsListener(
            srv_sock,
            self._make_server_context(),
            handler,
            on_tls_error=self._record_tls_error,
        )
        with self._lock:
            self._listeners.append(listener)
        self.peer_endpoints[(self.identity.node_id, service)] = ("127.0.0.1", listener.port)
        return listener

    def open_stream(
        self,
        peer_id: str,
        service: str,
        *,
        run_id: str,
        timeout_s: float = 30.0,
    ) -> ByteStream:
        endpoint = self.peer_endpoints.get((peer_id, service))
        if endpoint is None:
            raise ConnectionError(f"no listening endpoint for peer={peer_id!r}, service={service!r}")
        host, port = endpoint
        raw_sock = socket.create_connection((host, port), timeout=timeout_s)
        raw_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        set_tcp_notsent_lowat(raw_sock, 2 * 1024 * 1024)
        client_ctx = self._make_client_context()
        try:
            tls_sock = client_ctx.wrap_socket(raw_sock, server_hostname="localhost")
        except ssl.SSLError as exc:
            raw_sock.close()
            raise AuthenticationError(f"mTLS handshake failed: {exc}") from exc
        except BaseException:
            raw_sock.close()
            raise
        tls_sock.settimeout(timeout_s)
        peer = extract_peer_identity(tls_sock)
        if peer.run_id != run_id:
            tls_sock.close()
            raise AuthenticationError(f"server peer run_id {peer.run_id!r} != expected {run_id!r}")
        return _TlsSocketByteStream(tls_sock, peer, faults=self.faults)

    def close(self) -> None:
        with self._lock:
            listeners = list(self._listeners)
            self._listeners.clear()
        for listener in listeners:
            listener.close()


# ------------------------------------------------------------------ per-node streaming pusher


@dataclass
class _PreparedPushItem:
    """Single file ready for chunked streaming by :class:`NodeStreamPusher`."""

    spec: SendFileSpec
    wire_size: int
    wire_sha256: str
    target_sha256: str
    num_chunks: int
    entry: release_delta.FileEntry | None = None
    reason: str | None = None
    cleanup_wire_path: bool = False


@dataclass
class NodePushReport:
    """Summary returned by :meth:`NodeStreamPusher.finish` for one trainer node."""

    node_id: str
    sizes: dict[str, int] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    entries: dict[str, release_delta.FileEntry] | None = None
    reasons: dict[str, int] = field(default_factory=dict)
    encode_s: float = 0.0
    push_s: float = 0.0
    stats: SenderStats = field(default_factory=SenderStats)
    manifest_acked: bool = False
    first_chunk_sent_at: dict[str, float] = field(default_factory=dict)

    def to_node_result(self, *, flips: dict[str, Any] | None = None) -> dict[str, Any]:
        """Convert to the dict shape consumed by ``release_nodes.publish_direct_node_shares``."""
        out: dict[str, Any] = {
            "sizes": dict(self.sizes),
            "errors": dict(self.errors),
            "flips": flips,
            "upload_s": round(self.push_s, 3),
            "push_s": round(self.push_s, 3),
            "stream_stats": asdict(self.stats),
        }
        if self.entries is not None:
            out["entries"] = {name: entry.to_dict() for name, entry in sorted(self.entries.items())}
            out["reasons"] = dict(sorted(self.reasons.items()))
            out["encode_s"] = round(self.encode_s, 3)
        return out


def _drain_stream_eof(stream: ByteStream) -> None:
    """Wait for the remote peer to finish reading frames and close its write side."""
    try:
        stream.close_write()
    except OSError:
        return
    try:
        while True:
            stream.read_exact(1)
    except (EOFError, OSError):
        pass


def push_release_manifest(
    transport: WeightStreamTransport,
    *,
    peer_id: str,
    service: str,
    run_id: str,
    release_key: ReleaseKey,
    record: Mapping[str, Any],
    sender_node_id: str,
    sender_role: str = "trainer",
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    hash_alg: str | None = None,
    total_senders: int = 1,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Open an isolated control stream to ``peer_id``, send ``RELEASE_MANIFEST``, and await ``READY_ACK``."""
    eff_hash = default_stream_hash_alg() if hash_alg is None else str(hash_alg)
    open_ctrl = getattr(transport, "open_control_stream", None)
    opener = open_ctrl if callable(open_ctrl) else transport.open_stream
    with opener(peer_id, service, run_id=run_id, timeout_s=timeout_s) as stream:
        write_frame(
            stream,
            FrameType.HELLO,
            hello_header(
                run_id=run_id,
                release_key=release_key,
                sender_node_id=sender_node_id,
                sender_role=sender_role,
                hash_alg=eff_hash,
                chunk_bytes=chunk_bytes,
                total_senders=total_senders,
                expected_files={},
            ),
        )
        resp = read_frame(stream)
        if resp.frame_type == FrameType.ABORT:
            raise StreamAbortedError(
                f"peer aborted during manifest HELLO: {resp.header.get('reason')}",
                reason=str(resp.header.get("reason") or "aborted"),
            )
        if resp.frame_type != FrameType.RESUME:
            raise ProtocolError(f"expected RESUME after HELLO, got {resp.frame_type.name}")
        if resp.header.get("reject_reason"):
            raise StreamAbortedError(
                f"peer rejected manifest HELLO: {resp.header['reject_reason']}",
                reason=str(resp.header["reject_reason"]),
            )
        write_frame(
            stream,
            FrameType.RELEASE_MANIFEST,
            release_manifest_header(release_key=release_key, record=record),
        )
        ack = read_frame(stream)
        if ack.frame_type == FrameType.ABORT:
            raise StreamAbortedError(
                f"peer aborted during RELEASE_MANIFEST: {ack.header.get('reason')}",
                reason=str(ack.header.get("reason") or "aborted"),
            )
        if ack.frame_type != FrameType.READY_ACK or ack.header.get("state") != "ready":
            raise ProtocolError(f"unexpected response to RELEASE_MANIFEST: {ack.frame_type.name} {ack.header}")
        stream.close_write()
        return dict(ack.header)


class NodeStreamPusher:
    """Per-node pipelined streamer with bounded host-memory buffering (<= 256 MiB).

    Each trainer node instantiates its own ``NodeStreamPusher`` and attaches
    :meth:`on_shard_written` to ``release_nodes.write_hf_shards_by_node``. As soon
    as a single shard is saved locally, it enters an optional bounded
    ``release_delta.encode_one`` worker pool (v1/v2, preserving
    ``MAX_DELTA_RATIO``, ``NO_BASE``, ``BASE_DIGEST`` and ``no_baseline``
    per-file fallbacks) and is immediately streamed chunk-by-chunk over an
    authenticated mTLS stream without waiting for remaining shards or aggregating
    weights across nodes.
    """

    _SENTINEL: Any = object()

    def __init__(
        self,
        transport: WeightStreamTransport,
        *,
        peer_id: str,
        service: str,
        run_id: str,
        release_key: ReleaseKey,
        staged_dir: str | os.PathLike[str],
        sender_node_id: str,
        sender_role: str = "trainer",
        total_senders: int = 1,
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
        hash_alg: str | None = None,
        ack_window: int = DEFAULT_ACK_WINDOW,
        max_chunk_retries: int = MAX_CHUNK_RETRIES,
        max_reconnects: int = DEFAULT_MAX_RECONNECTS,
        max_buffer_bytes: int = DEFAULT_NODE_PUSHER_MAX_BUFFER_BYTES,
        max_parallel_streams: int | None = None,
        encode: Mapping[str, Any] | None = None,
        encode_workers: int = DEFAULT_NODE_PUSHER_ENCODE_WORKERS,
        timeout_s: float = 30.0,
        blake3_hasher: Callable[[bytes | bytearray | memoryview], str] | None = None,
        on_chunk_sent: Callable[[str, int], None] | None = None,
    ) -> None:
        chunk_bytes_i = int(chunk_bytes)
        if not MIN_CHUNK_BYTES <= chunk_bytes_i <= MAX_CHUNK_BYTES:
            raise ValueError(f"chunk_bytes {chunk_bytes_i} outside [{MIN_CHUNK_BYTES}, {MAX_CHUNK_BYTES}]")
        max_buf_i = int(max_buffer_bytes)
        if max_buf_i < chunk_bytes_i or max_buf_i > DEFAULT_NODE_PUSHER_MAX_BUFFER_BYTES:
            raise ValueError(
                f"max_buffer_bytes {max_buf_i} must be in [{chunk_bytes_i}, {DEFAULT_NODE_PUSHER_MAX_BUFFER_BYTES}]"
            )
        workers_cap = max(1, min(int(encode_workers), MAX_NODE_PUSHER_ENCODE_WORKERS))
        max_slots = max(1, max_buf_i // chunk_bytes_i)
        workers_bounded = min(workers_cap, max_slots)

        self.transport = transport
        self.peer_id = peer_id
        self.service = service
        self.run_id = run_id
        self.release_key = release_key
        self.staged_dir = Path(staged_dir)
        self.sender_node_id = sender_node_id
        self.sender_role = sender_role
        self.total_senders = max(1, int(total_senders))
        self.chunk_bytes = chunk_bytes_i
        self.hash_alg = (
            default_stream_hash_alg(blake3_hasher=blake3_hasher)
            if hash_alg is None
            else str(hash_alg)
        )
        self.ack_window = max(1, min(int(ack_window), MAX_ACK_WINDOW))
        self.max_chunk_retries = max(0, int(max_chunk_retries))
        self.max_reconnects = max(0, int(max_reconnects))
        self.max_buffer_bytes = max_buf_i
        self.max_parallel_streams = (
            int(getattr(transport, "max_parallel_streams", DEFAULT_STREAM_PARALLEL_STREAMS))
            if max_parallel_streams is None
            else max(1, min(int(max_parallel_streams), MAX_STREAM_PARALLEL_STREAMS))
        )
        self.encode: dict[str, Any] | None = None if encode is None else dict(encode)
        self.encode_workers = workers_bounded
        self.timeout_s = float(timeout_s)
        self._blake3_hasher = blake3_hasher
        self._on_chunk_sent = on_chunk_sent

        # Resolve per-node baseline once if encoding is requested (same rules as release_nodes.encode_share).
        self._base_stamp: release_baseline.BaselineStamp | None = None
        self._base_dir: Path | None = None
        self._base_digests: Mapping[str, str] | None = None
        self._delta_fmt: int = 1
        self._delta_out: Path | None = None
        if self.encode is not None:
            self._base_stamp = release_baseline.BaselineStamp.coerce(self.encode.get("base"))
            found = None if self._base_stamp is None else release_baseline.current(self.staged_dir.parent)
            self._base_dir = found[0] if found is not None and found[1] == self._base_stamp else None
            self._base_digests = self.encode.get("base_sha256")
            if self._base_digests is None:
                self._base_dir = None
            self._delta_fmt = int(self.encode.get("fmt") or release_delta.delta_format())
            tag = re.sub(r"[^\w-]", "_", f"{self.sender_node_id}-{os.getpid()}-{uuid.uuid4().hex[:8]}")
            self._delta_out = self.staged_dir.parent / f".{self.staged_dir.name}.{tag}.stream-delta"
            shutil.rmtree(self._delta_out, ignore_errors=True)
            self._delta_out.mkdir(parents=True, exist_ok=True)

        # Fixed reusable single-chunk read/send buffer (strictly <= max_buffer_bytes).
        self._send_buf = bytearray(self.chunk_bytes)
        self.buffer_bytes_allocated = len(self._send_buf)

        queue_cap = max(2, min(32, max_slots))
        self._send_queue: queue.Queue[Any] = queue.Queue(maxsize=queue_cap)
        self._encode_sem = threading.BoundedSemaphore(max(2, min(16, max_slots)))
        self._encode_pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(
                max_workers=self.encode_workers,
                thread_name_prefix=f"yeto-stream-enc-{self.sender_node_id[:8]}",
            )
            if self.encode is not None
            else None
        )

        self._lock = threading.Lock()
        self._submitted: set[str] = set()
        self._encode_futures: list[Future[None]] = []
        self._closed = False
        self._aborted = threading.Event()
        self._failed = threading.Event()
        self._first_error: BaseException | None = None
        self._errors: dict[str, str] = {}
        self._sizes: dict[str, int] = {}
        self._entries: dict[str, release_delta.FileEntry] | None = {} if self.encode is not None else None
        self._reasons: dict[str, int] = {}
        self._encode_s_total: float = 0.0
        self._push_started: float | None = None
        self._push_ended: float | None = None
        self._stats = SenderStats()
        self._first_chunk_sent_at: dict[str, float] = {}
        self._manifest_record: dict[str, Any] | None = None
        self._manifest_acked = False

        self._sender_thread = threading.Thread(
            target=self._sender_loop,
            name=f"yeto-stream-push-{self.sender_node_id[:12]}",
            daemon=True,
        )
        self._sender_thread.start()

    def _record_error(self, file_name: str, exc: BaseException) -> None:
        with self._lock:
            self._errors.setdefault(file_name, f"{type(exc).__name__}: {exc}")
            if self._first_error is None:
                self._first_error = exc
        self._failed.set()

    def _put_send_item(self, item: Any) -> bool:
        while not self._failed.is_set() and not self._aborted.is_set():
            try:
                self._send_queue.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def on_shard_written(self, file_name: str, file_path: Path, file_size: int) -> None:
        """Callback invoked by ``release_nodes.write_hf_shards_by_node`` per shard."""
        _ = file_size
        self.submit_file(file_name, file_path)

    def submit_file(self, file_name: str, file_path: str | os.PathLike[str]) -> bool:
        """Enqueue a local file for immediate encode (if configured) and streaming.

        Idempotent per ``file_name`` so callers may submit shards via
        :meth:`on_shard_written` during export and then submit any remaining
        metadata files (such as ``model.safetensors.index.json``) afterwards.
        Returns True if the file was newly enqueued, False if already submitted.
        """
        clean_name = validate_relative_path(file_name)
        path = Path(file_path)
        with self._lock:
            if self._closed:
                raise WeightStreamError(f"cannot submit {clean_name!r}: NodeStreamPusher is already finished")
            if clean_name in self._submitted:
                return False
            self._submitted.add(clean_name)
        if self._failed.is_set() or self._aborted.is_set():
            return True

        if self._encode_pool is not None:
            while not self._encode_sem.acquire(timeout=0.05):
                if self._failed.is_set() or self._aborted.is_set():
                    return True
            if self._failed.is_set() or self._aborted.is_set():
                self._encode_sem.release()
                return True
            fut = self._encode_pool.submit(self._encode_and_enqueue, clean_name, path)
            with self._lock:
                self._encode_futures.append(fut)
        else:
            if not self._put_send_item((clean_name, path)):
                return True
        return True

    def _encode_and_enqueue(self, file_name: str, path: Path) -> None:
        try:
            if self._failed.is_set() or self._aborted.is_set():
                return
            item = self._prepare_encoded_item(file_name, path)
            if not self._put_send_item(item) and item.cleanup_wire_path:
                item.spec.local_path.unlink(missing_ok=True)
        except BaseException as exc:
            self._record_error(file_name, exc)
        finally:
            self._encode_sem.release()

    def _prepare_encoded_item(self, file_name: str, path: Path) -> _PreparedPushItem:
        assert self._delta_out is not None
        started = time.perf_counter()
        if self._base_dir is None:
            entry, out_path, _why = release_delta.encode_one(
                file_name, path, None, self._delta_out, fmt=self._delta_fmt, copy=False
            )
            why: str | None = NO_BASELINE_REASON if self._base_stamp is not None else None
        else:
            expected = None if self._base_digests is None else self._base_digests.get(file_name)
            if expected is None:
                entry, out_path, _why = release_delta.encode_one(
                    file_name, path, None, self._delta_out, fmt=self._delta_fmt, copy=False
                )
                why = release_delta.NO_BASE
            else:
                entry, out_path, why = release_delta.encode_one(
                    file_name,
                    path,
                    self._base_dir / file_name,
                    self._delta_out,
                    fmt=self._delta_fmt,
                    max_ratio=MAX_DELTA_RATIO,
                    base_sha256=expected,
                    copy=False,
                )
        elapsed = time.perf_counter() - started
        with self._lock:
            self._encode_s_total += elapsed
            assert self._entries is not None
            self._entries[file_name] = entry
            if why is not None:
                self._reasons[why] = self._reasons.get(why, 0) + 1

        is_delta = entry.mode == release_delta.DELTA
        wire_name = file_name + release_delta.DELTA_SUFFIX if is_delta else file_name
        wire_size = out_path.stat().st_size
        wire_sha = compute_file_sha256(out_path) if is_delta else entry.sha256
        num_chunks = 0 if wire_size == 0 else math.ceil(wire_size / self.chunk_bytes)
        delta_base = None
        if is_delta and self.encode is not None and isinstance(self.encode.get("base"), Mapping):
            delta_base = dict(self.encode["base"])
        spec = SendFileSpec(
            file_name=file_name,
            local_path=out_path,
            wire_name=wire_name,
            mode=MODE_DELTA if is_delta else MODE_FULL,
            target_size=entry.size,
            target_sha256=entry.sha256,
            wire_sha256=wire_sha,
            delta_base=delta_base,
        )
        return _PreparedPushItem(
            spec=spec,
            wire_size=wire_size,
            wire_sha256=wire_sha,
            target_sha256=entry.sha256,
            num_chunks=num_chunks,
            entry=entry,
            reason=why,
            cleanup_wire_path=is_delta,
        )

    def _prepare_full_item(self, file_name: str, path: Path) -> _PreparedPushItem:
        wire_size = path.stat().st_size
        wire_sha = compute_file_sha256(path)
        num_chunks = 0 if wire_size == 0 else math.ceil(wire_size / self.chunk_bytes)
        spec = SendFileSpec(
            file_name=file_name,
            local_path=path,
            wire_name=file_name,
            mode=MODE_FULL,
            target_size=wire_size,
            target_sha256=wire_sha,
            wire_sha256=wire_sha,
        )
        return _PreparedPushItem(
            spec=spec,
            wire_size=wire_size,
            wire_sha256=wire_sha,
            target_sha256=wire_sha,
            num_chunks=num_chunks,
        )

    def _open_and_handshake(self) -> tuple[ByteStream, str, dict[str, str]]:
        stream = self.transport.open_stream(
            self.peer_id,
            self.service,
            run_id=self.run_id,
            timeout_s=self.timeout_s,
        )
        try:
            write_frame(
                stream,
                FrameType.HELLO,
                hello_header(
                    run_id=self.run_id,
                    release_key=self.release_key,
                    sender_node_id=self.sender_node_id,
                    sender_role=self.sender_role,
                    hash_alg=self.hash_alg,
                    chunk_bytes=self.chunk_bytes,
                    total_senders=self.total_senders,
                    expected_files={},
                ),
            )
            resp = read_frame(stream)
            if resp.frame_type == FrameType.ABORT:
                raise StreamAbortedError(
                    f"peer aborted during HELLO: {resp.header.get('reason')}",
                    reason=str(resp.header.get("reason") or "aborted"),
                )
            if resp.frame_type != FrameType.RESUME:
                raise ProtocolError(f"expected RESUME after HELLO, got {resp.frame_type.name}")
            if resp.header.get("reject_reason"):
                raise StreamAbortedError(
                    f"peer rejected HELLO: {resp.header['reject_reason']}",
                    reason=str(resp.header["reject_reason"]),
                )
            accepted_alg = str(resp.header.get("accepted_hash_alg", HASH_SHA256))
            bitmaps = {str(k): str(v) for k, v in (resp.header.get("file_bitmaps") or {}).items()}
            with self._lock:
                self._stats.accepted_hash_alg = accepted_alg
            return stream, accepted_alg, bitmaps
        except BaseException:
            stream.close()
            raise

    def _stream_prepared_item(
        self,
        stream: ByteStream,
        accepted_alg: str,
        raw_bitmaps: dict[str, str],
        item: _PreparedPushItem,
    ) -> None:
        spec = item.spec
        wire_name = spec.wire_name or spec.file_name
        target_size = item.wire_size if spec.target_size is None else int(spec.target_size)
        write_frame(
            stream,
            FrameType.FILE_META,
            file_meta_header(
                file_name=spec.file_name,
                wire_name=wire_name,
                mode=spec.mode,
                wire_size=item.wire_size,
                target_size=target_size,
                target_sha256=item.target_sha256,
                wire_sha256=item.wire_sha256,
                num_chunks=item.num_chunks,
                delta_base=spec.delta_base,
            ),
        )
        if item.num_chunks == 0:
            return

        if spec.file_name in raw_bitmaps:
            bm = ChunkBitmap.from_b64(raw_bitmaps[spec.file_name], expected_num_chunks=item.num_chunks)
        else:
            bm = ChunkBitmap(item.num_chunks)
        pending = bm.missing_indices()
        skipped = item.num_chunks - len(pending)
        with self._lock:
            self._stats.chunks_skipped_resume += skipped

        retries: dict[int, int] = {}
        queue_idx = list(pending)
        with open(spec.local_path, "rb") as fh:
            while queue_idx:
                if self._aborted.is_set():
                    raise StreamAbortedError("pusher aborted locally", reason="local_abort")
                batch = queue_idx[: self.ack_window]
                del queue_idx[: self.ack_window]
                for idx in batch:
                    offset = idx * self.chunk_bytes
                    length = _expected_chunk_length(item.wire_size, self.chunk_bytes, idx, item.num_chunks)
                    fh.seek(offset)
                    view = memoryview(self._send_buf)[:length]
                    read_n = fh.readinto(view)
                    if read_n != length:
                        raise OSError(f"short read on {spec.local_path} at offset {offset}: {read_n} != {length}")
                    digest = compute_chunk_digest(view, accepted_alg, blake3_hasher=self._blake3_hasher)
                    write_frame(
                        stream,
                        FrameType.CHUNK_DATA,
                        chunk_data_header(
                            release_key=self.release_key,
                            file_name=spec.file_name,
                            chunk_index=idx,
                            offset=offset,
                            length=length,
                            encoding=spec.mode,
                            chunk_digest=digest,
                        ),
                        view,
                    )
                    now = time.perf_counter()
                    with self._lock:
                        self._stats.chunks_sent += 1
                        self._stats.bytes_sent += length
                        self._first_chunk_sent_at.setdefault(spec.file_name, now)
                    if self._on_chunk_sent is not None:
                        self._on_chunk_sent(spec.file_name, idx)

                for _ in range(len(batch)):
                    reply = read_frame(stream)
                    if reply.frame_type == FrameType.CHUNK_ACK:
                        continue
                    if reply.frame_type == FrameType.CHUNK_NACK:
                        bad_idx = int(reply.header["chunk_index"])
                        count = retries.get(bad_idx, 0) + 1
                        if count > self.max_chunk_retries:
                            raise IntegrityError(
                                f"chunk {spec.file_name}[{bad_idx}] exceeded max retries ({self.max_chunk_retries})"
                            )
                        retries[bad_idx] = count
                        with self._lock:
                            self._stats.chunks_retransmitted += 1
                        queue_idx.insert(0, bad_idx)
                        continue
                    if reply.frame_type == FrameType.ABORT:
                        raise StreamAbortedError(
                            f"peer aborted during chunk transfer: {reply.header.get('reason')}",
                            reason=str(reply.header.get("reason") or "aborted"),
                        )
                    raise ProtocolError(f"unexpected frame while awaiting chunk ACK: {reply.frame_type.name}")

    def _sender_loop(self) -> None:
        stream: ByteStream | None = None
        accepted_alg = self.hash_alg
        raw_bitmaps: dict[str, str] = {}
        try:
            while True:
                raw_item = self._send_queue.get()
                if raw_item is self._SENTINEL:
                    break
                if self._aborted.is_set() or self._failed.is_set():
                    if isinstance(raw_item, _PreparedPushItem) and raw_item.cleanup_wire_path:
                        raw_item.spec.local_path.unlink(missing_ok=True)
                    continue

                if isinstance(raw_item, _PreparedPushItem):
                    item = raw_item
                else:
                    fname, fpath = raw_item
                    try:
                        item = self._prepare_full_item(fname, fpath)
                    except BaseException as exc:
                        self._record_error(fname, exc)
                        continue

                if self._push_started is None:
                    self._push_started = time.perf_counter()
                with self._lock:
                    self._stats.chunks_total += item.num_chunks

                attempts = 0
                try:
                    while True:
                        try:
                            if stream is None:
                                stream, accepted_alg, raw_bitmaps = self._open_and_handshake()
                            self._stream_prepared_item(stream, accepted_alg, raw_bitmaps, item)
                            wire_name = item.spec.wire_name or item.spec.file_name
                            with self._lock:
                                self._sizes[wire_name] = item.wire_size
                            break
                        except (OSError, EOFError, ConnectionError) as exc:
                            if stream is not None:
                                stream.close()
                                stream = None
                            attempts += 1
                            if attempts > self.max_reconnects or self._aborted.is_set():
                                self._record_error(item.spec.file_name, exc)
                                break
                        except BaseException as exc:
                            self._record_error(item.spec.file_name, exc)
                            if stream is not None:
                                stream.close()
                                stream = None
                            break
                finally:
                    if item.cleanup_wire_path:
                        item.spec.local_path.unlink(missing_ok=True)

            # Optionally send RELEASE_MANIFEST on the active stream if requested by finish().
            if (
                self._manifest_record is not None
                and not self._failed.is_set()
                and not self._aborted.is_set()
            ):
                try:
                    if stream is None:
                        stream, accepted_alg, raw_bitmaps = self._open_and_handshake()
                    write_frame(
                        stream,
                        FrameType.RELEASE_MANIFEST,
                        release_manifest_header(release_key=self.release_key, record=self._manifest_record),
                    )
                    ack = read_frame(stream)
                    if ack.frame_type == FrameType.ABORT:
                        raise StreamAbortedError(
                            f"peer aborted during RELEASE_MANIFEST: {ack.header.get('reason')}",
                            reason=str(ack.header.get("reason") or "aborted"),
                        )
                    if ack.frame_type != FrameType.READY_ACK or ack.header.get("state") != "ready":
                        raise ProtocolError(
                            f"unexpected response to RELEASE_MANIFEST: {ack.frame_type.name} {ack.header}"
                        )
                    self._manifest_acked = True
                except BaseException as exc:
                    self._record_error("__manifest__", exc)
            if stream is not None:
                if not self._failed.is_set() and not self._aborted.is_set():
                    _drain_stream_eof(stream)
                stream.close()
                stream = None
        finally:
            if stream is not None:
                stream.close()
            if self._push_started is not None:
                self._push_ended = time.perf_counter()

    def abort(self, *, reason: str = "aborted") -> None:
        """Cancel pending work and clean up temporary delta files."""
        _ = reason
        self._aborted.set()
        with self._lock:
            self._closed = True
        if self._encode_pool is not None:
            self._encode_pool.shutdown(wait=True, cancel_futures=True)
            self._encode_pool = None
        # Drain any queued items so the sender thread can see the sentinel promptly.
        while True:
            try:
                leftover = self._send_queue.get_nowait()
                if isinstance(leftover, _PreparedPushItem) and leftover.cleanup_wire_path:
                    leftover.spec.local_path.unlink(missing_ok=True)
            except queue.Empty:
                break
        try:
            self._send_queue.put_nowait(self._SENTINEL)
        except queue.Full:
            pass
        if self._sender_thread.is_alive():
            self._sender_thread.join(timeout=max(5.0, self.timeout_s))
        if self._delta_out is not None:
            shutil.rmtree(self._delta_out, ignore_errors=True)

    def finish(
        self,
        *,
        manifest_record: Mapping[str, Any] | None = None,
        raise_on_error: bool = False,
    ) -> NodePushReport:
        """Wait for all submitted files to encode and stream, optionally commit manifest."""
        with self._lock:
            self._closed = True
            futures = list(self._encode_futures)
            if manifest_record is not None:
                self._manifest_record = dict(manifest_record)

        try:
            for fut in futures:
                try:
                    fut.result()
                except BaseException as exc:
                    self._record_error("__encode__", exc)
            if self._encode_pool is not None:
                self._encode_pool.shutdown(wait=True)
                self._encode_pool = None

            self._send_queue.put(self._SENTINEL)
            self._sender_thread.join()
        finally:
            if self._delta_out is not None:
                shutil.rmtree(self._delta_out, ignore_errors=True)

        push_s = 0.0
        if self._push_started is not None and self._push_ended is not None:
            push_s = max(0.0, self._push_ended - self._push_started)

        with self._lock:
            report = NodePushReport(
                node_id=self.sender_node_id,
                sizes=dict(sorted(self._sizes.items())),
                errors=dict(sorted(self._errors.items())),
                entries=None if self._entries is None else dict(sorted(self._entries.items())),
                reasons=dict(sorted(self._reasons.items())),
                encode_s=self._encode_s_total,
                push_s=push_s,
                stats=SenderStats(**asdict(self._stats)),
                manifest_acked=self._manifest_acked,
                first_chunk_sent_at=dict(self._first_chunk_sent_at),
            )
            first_error = self._first_error

        if raise_on_error and first_error is not None:
            raise first_error
        return report


class SingleWriterDirectStream:
    """Direct-stream adapter for a single-writer trainer feeding ``PolicyReleaseStore.release_staged``.

    Streams all files in ``staged`` via :class:`NodeStreamPusher` (supporting full
    and delta mixed encoding) and commits the final ``RELEASE_MANIFEST`` to the
    target peer before returning ``READY``.
    """

    def __init__(
        self,
        transport: WeightStreamTransport,
        *,
        peer_id: str,
        service: str,
        run_id: str,
        sender_node_id: str = "trainer-0",
        sender_role: str = "trainer",
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
        hash_alg: str | None = None,
        ack_window: int = DEFAULT_ACK_WINDOW,
        max_buffer_bytes: int = DEFAULT_NODE_PUSHER_MAX_BUFFER_BYTES,
        max_parallel_streams: int | None = None,
        archive_mode: str = "off",
        timeout_s: float = 30.0,
        blake3_hasher: Callable[[bytes | bytearray | memoryview], str] | None = None,
    ) -> None:
        self.transport = transport
        self.peer_id = peer_id
        self.service = service
        self.run_id = run_id
        self.sender_node_id = sender_node_id
        self.sender_role = sender_role
        self.chunk_bytes = int(chunk_bytes)
        self.hash_alg = (
            default_stream_hash_alg(blake3_hasher=blake3_hasher)
            if hash_alg is None
            else str(hash_alg)
        )
        self.ack_window = int(ack_window)
        self.max_buffer_bytes = int(max_buffer_bytes)
        self.max_parallel_streams = (
            int(getattr(transport, "max_parallel_streams", DEFAULT_STREAM_PARALLEL_STREAMS))
            if max_parallel_streams is None
            else max(1, min(int(max_parallel_streams), MAX_STREAM_PARALLEL_STREAMS))
        )
        self.archive_mode = str(archive_mode)
        self.timeout_s = float(timeout_s)
        self._blake3_hasher = blake3_hasher

    def prepare(
        self,
        *,
        seq: int,
        version: int,
        path: str,
        policy_hash: str,
        staged: Path,
        encode: Mapping[str, Any] | None = None,
        baseline: Mapping[str, Any] | None = None,
    ) -> "_SingleWriterDirectSession":
        _ = (staged, encode, baseline)
        rk = ReleaseKey(seq=int(seq), version=int(version), path=str(path), policy_hash=str(policy_hash))
        return _SingleWriterDirectSession(self, rk)


class _SingleWriterDirectSession:
    def __init__(self, parent: SingleWriterDirectStream, release_key: ReleaseKey) -> None:
        self._parent = parent
        self.release_key = release_key
        self.archive_mode = parent.archive_mode
        self._pusher: NodeStreamPusher | None = None
        self._report: NodePushReport | None = None

    def push(
        self,
        seq: int,
        path: str,
        staged: Path,
        *,
        encode: Mapping[str, Any] | None,
        delta_base: Any,
        digest_full: bool,
    ) -> NodeUpload:
        _ = (seq, path, delta_base, digest_full)
        pusher = NodeStreamPusher(
            self._parent.transport,
            peer_id=self._parent.peer_id,
            service=self._parent.service,
            run_id=self._parent.run_id,
            release_key=self.release_key,
            staged_dir=staged,
            sender_node_id=self._parent.sender_node_id,
            sender_role=self._parent.sender_role,
            total_senders=1,
            chunk_bytes=self._parent.chunk_bytes,
            hash_alg=self._parent.hash_alg,
            ack_window=self._parent.ack_window,
            max_buffer_bytes=self._parent.max_buffer_bytes,
            encode=encode,
            timeout_s=self._parent.timeout_s,
            blake3_hasher=self._parent._blake3_hasher,
        )
        self._pusher = pusher
        for p in sorted(staged.rglob("*")):
            if p.is_file() and p.relative_to(staged) != Path(RECORD):
                rel = p.relative_to(staged).as_posix()
                if not rel.startswith("."):
                    pusher.submit_file(rel, p)
        report = pusher.finish(raise_on_error=True)
        self._report = report
        nodes = {
            self._parent.sender_node_id: {
                "files": len(report.sizes),
                "upload_s": round(report.push_s, 3),
                "bytes": sum(report.sizes.values()),
                **({"encode_s": round(report.encode_s, 3), "reasons": dict(report.reasons)}
                   if report.entries is not None else {}),
            }
        }
        return NodeUpload(files=report.sizes, entries=report.entries, nodes=nodes)

    def commit_manifest(self, record: PolicyRelease) -> dict[str, Any]:
        push_release_manifest(
            self._parent.transport,
            peer_id=self._parent.peer_id,
            service=self._parent.service,
            run_id=self._parent.run_id,
            release_key=self.release_key,
            record=asdict(record),
            sender_node_id=self._parent.sender_node_id,
            sender_role=self._parent.sender_role,
            chunk_bytes=self._parent.chunk_bytes,
            hash_alg=self._parent.hash_alg,
            total_senders=1,
            timeout_s=self._parent.timeout_s,
        )
        bytes_sent = 0 if self._report is None else int(self._report.stats.bytes_sent)
        push_s = 0.0 if self._report is None else round(self._report.push_s, 3)
        return {
            "delivery_mode": "direct_stream",
            "direct_stream_bytes": bytes_sent,
            "direct_stream_s": push_s,
            "direct_ready_nodes": 1,
            "archive_mode": self.archive_mode,
            "archive_state": "synced" if self.archive_mode == "sync" else (
                "pending" if self.archive_mode == "async" else "off"
            ),
        }

    def abort(self, *, reason: str = "aborted") -> None:
        if self._pusher is not None:
            self._pusher.abort(reason=reason)

