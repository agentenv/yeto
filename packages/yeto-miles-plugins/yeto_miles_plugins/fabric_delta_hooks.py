"""Upstream Miles v0.2.1 delta-weight hook plugins for ``yeto-fabric`` streaming.

Provides the two standard upstream ``radixark/miles`` ``load_function`` hooks:

* :func:`post_write_fabric_push` — mounted on Trainer via
  ``--custom-update-weight-post-write-path``. Runs locally on each trainer rank
  immediately after upstream Miles finishes writing its per-rank ``disk-delta``
  shards, ``gpu-delta`` (``gap-zstd``) payload bundles, or standard ``full``
  shards. Never aggregates full weights onto a single node: each rank pushes
  only its own ready files via :class:`~yeto.rl.engine.weight_stream.DirectStreamSender`
  over :class:`~yeto.rl.engine.weight_stream_fabric.FabricWeightStreamTransport`
  (targeting each ``pool_zone``'s elected Seed(s) with bounded multi-stream
  parallelism and 1x WAN deduplication) and asynchronously enqueues the same
  local files into :class:`~yeto.rl.engine.weight_archive.AsyncArchiveQueue`
  for background R2/S3 durability without blocking trainer progression.

* :func:`pre_read_fabric_pull` — mounted on SGLang / Miles inference workers
  via ``--sglang-custom-pull-weights-pre-read-hook``. Waits on the local
  :class:`~yeto.rl.engine.engine_agent.EngineAgent` /
  :class:`~yeto.rl.engine.weight_fanout.FanoutNode` /
  :class:`~yeto.rl.engine.weight_stream.DirectReleaseSession` (respecting the
  WAN ``late_joiner_grace_s`` default of ``15.0`` s) until the release is
  verified and atomically committed to ``READY`` (via direct Seed WAN stream or
  in-pool ``weight_fanout`` mTLS tree), transparently falling back to
  :class:`~yeto.rl.engine.policy_release.PolicyReleaseStore` on timeout,
  channel failure, corrupt chunks, Seed loss, late joiner expiry, or missing
  delta base with one of the 6 standardized ``fallback_reason`` values.

Packaging & capability integration:
  This module uses only the Python standard library at import time and loads
  ``yeto.rl.engine.*`` lazily when hooks execute, so it imports cleanly both
  standalone (as a PEP 420 namespace package) and inside the Change 1
  ``packages/yeto-miles-plugins/`` wheel without requiring ``torch`` or CUDA.
  :data:`REQUIRED_MILES_CAPABILITIES` and :data:`REQUIRED_MILES_CAPABILITIES_BY_MODE`
  declare the capability contracts consumed by Change 1's ``capability_probe.py``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import concurrent.futures
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import errno
import hashlib
import inspect
import json
import logging
import os
from pathlib import Path
import re
import shutil
import socket
import sys
import threading
import time
from typing import Any
import uuid

_log = logging.getLogger(__name__)

# ------------------------------------------------------------------ plugin & capability metadata

HOOK_SCHEMA = "yeto.miles.fabric-delta-hooks/v1"

POST_WRITE_HOOK_FLAG = "--custom-update-weight-post-write-path"
PRE_READ_HOOK_FLAG = "--sglang-custom-pull-weights-pre-read-hook"
POST_WRITE_HOOK_PATH = "yeto_miles_plugins.fabric_delta_hooks:post_write_fabric_push"
PRE_READ_HOOK_PATH = "yeto_miles_plugins.fabric_delta_hooks:pre_read_fabric_pull"

HOOK_ENTRYPOINTS: Mapping[str, str] = {
    POST_WRITE_HOOK_FLAG: POST_WRITE_HOOK_PATH,
    PRE_READ_HOOK_FLAG: PRE_READ_HOOK_PATH,
}

WEIGHT_MODE_DISK_DELTA = "disk-delta"
WEIGHT_MODE_GPU_DELTA = "gpu-delta"
WEIGHT_MODE_FULL = "full"
SUPPORTED_WEIGHT_MODES: tuple[str, ...] = (
    WEIGHT_MODE_DISK_DELTA,
    WEIGHT_MODE_GPU_DELTA,
    WEIGHT_MODE_FULL,
)

# Capability identifiers aligned with yeto.rl.adapters.miles.capability_probe
CAPABILITY_WEIGHT_HOOKS = "weight_hooks"
CAPABILITY_DISK_DELTA = "disk_delta"
CAPABILITY_GPU_DELTA = "gpu_delta"

REQUIRED_MILES_CAPABILITIES_DISK_DELTA: tuple[str, ...] = (
    CAPABILITY_WEIGHT_HOOKS,
    CAPABILITY_DISK_DELTA,
)
REQUIRED_MILES_CAPABILITIES_GPU_DELTA: tuple[str, ...] = (
    CAPABILITY_WEIGHT_HOOKS,
    CAPABILITY_GPU_DELTA,
)
REQUIRED_MILES_CAPABILITIES_FULL: tuple[str, ...] = (
    CAPABILITY_WEIGHT_HOOKS,
)
REQUIRED_MILES_CAPABILITIES_ALL: tuple[str, ...] = (
    CAPABILITY_WEIGHT_HOOKS,
    CAPABILITY_DISK_DELTA,
    CAPABILITY_GPU_DELTA,
)

# Default module-level contract constant discovered by Change 1's capability_probe.py
REQUIRED_MILES_CAPABILITIES: tuple[str, ...] = REQUIRED_MILES_CAPABILITIES_DISK_DELTA

REQUIRED_MILES_CAPABILITIES_BY_MODE: Mapping[str, tuple[str, ...]] = {
    WEIGHT_MODE_DISK_DELTA: REQUIRED_MILES_CAPABILITIES_DISK_DELTA,
    "disk_delta": REQUIRED_MILES_CAPABILITIES_DISK_DELTA,
    WEIGHT_MODE_GPU_DELTA: REQUIRED_MILES_CAPABILITIES_GPU_DELTA,
    "gpu_delta": REQUIRED_MILES_CAPABILITIES_GPU_DELTA,
    "gap-zstd": REQUIRED_MILES_CAPABILITIES_GPU_DELTA,
    "gap_zstd": REQUIRED_MILES_CAPABILITIES_GPU_DELTA,
    WEIGHT_MODE_FULL: REQUIRED_MILES_CAPABILITIES_FULL,
}

# ------------------------------------------------------------------ transport & fallback constants

DEFAULT_WAN_LATE_JOINER_GRACE_S = 15.0
DEFAULT_STREAM_CHUNK_TIMEOUT_S = 30.0
DEFAULT_STREAM_TIMEOUT_S = 120.0
DEFAULT_STREAM_PUSH_TIMEOUT_S = 30.0
DEFAULT_POLL_INTERVAL_S = 0.02
DEFAULT_CHUNK_BYTES = 8 * 1024 * 1024
DEFAULT_ACK_WINDOW = 8
DEFAULT_MAX_CHUNK_RETRIES = 3
DEFAULT_MAX_PARALLEL_STREAMS = 4
MAX_PARALLEL_STREAMS = 16
DEFAULT_INCOMPLETE_RETRY_BASE_S = 0.5
DEFAULT_INCOMPLETE_RETRY_MAX_S = 5.0
DEFAULT_INCOMPLETE_RETRY_TIMEOUT_S = 60.0

EVENT_POST_WRITE_PUSH = "rl_fabric_delta_post_write"
EVENT_PRE_READ_PULL = "rl_fabric_delta_pre_read"

DELIVERY_DIRECT_WAN = "direct_wan"
DELIVERY_P2P_FANOUT = "p2p_fanout"
DELIVERY_STORE_FALLBACK = "object_store_fallback"
DELIVERY_SOURCES: tuple[str, ...] = (
    DELIVERY_DIRECT_WAN,
    DELIVERY_P2P_FANOUT,
    DELIVERY_STORE_FALLBACK,
)

FALLBACK_CHANNEL_DOWN = "channel_down"
FALLBACK_CHUNK_CORRUPT = "chunk_corrupt"
FALLBACK_SEED_LOST = "seed_lost"
FALLBACK_LATE_JOINER = "late_joiner"
FALLBACK_DELTA_BASE_MISSING = "delta_base_missing"
FALLBACK_TIMEOUT = "timeout"
FALLBACK_REASONS: tuple[str, ...] = (
    FALLBACK_CHANNEL_DOWN,
    FALLBACK_CHUNK_CORRUPT,
    FALLBACK_SEED_LOST,
    FALLBACK_LATE_JOINER,
    FALLBACK_DELTA_BASE_MISSING,
    FALLBACK_TIMEOUT,
)

_SKIP_FILENAMES = frozenset({
    "RELEASE.json",
    "LATEST.json",
    "PENDING.json",
    "BASELINE.json",
    ".complete",
    ".bitmap.bin",
})
_HARDLINK_FALLBACK_ERRNOS = frozenset({
    errno.EXDEV,
    errno.EPERM,
    errno.EACCES,
    errno.EOPNOTSUPP,
    errno.EMLINK,
    errno.ENOSYS,
    getattr(errno, "ENOTSUP", errno.EOPNOTSUPP),
})

# Environment variable fallbacks when Miles invokes hooks inside Ray rank actors
ENV_RUN_ID = "YETO_FABRIC_RUN_ID"
ENV_RUN_ID_FALLBACK = "YETO_RUN_ID"
ENV_BRIDGE_UNIX = "YETO_FABRIC_BRIDGE_UNIX"
ENV_BRIDGE_TCP = "YETO_FABRIC_BRIDGE_TCP"
ENV_ADMIN_URL = "YETO_FABRIC_ADMIN_URL"
ENV_ZONE_SEEDS_JSON = "YETO_FABRIC_ZONE_SEEDS_JSON"
ENV_NODE_ID = "YETO_FABRIC_NODE_ID"
ENV_NODE_ID_FALLBACK = "YETO_NODE_ID"
ENV_CLUSTER_ID = "YETO_CLUSTER_ID"
ENV_LATE_JOINER_GRACE_S = "YETO_FABRIC_LATE_JOINER_GRACE_S"
ENV_MAX_PARALLEL_STREAMS = "YETO_FABRIC_MAX_PARALLEL_STREAMS"
ENV_MAX_PARALLEL_STREAMS_FALLBACK = "YETO_DIRECT_STREAM_PARALLEL_STREAMS"
ENV_CHUNK_BYTES = "YETO_FABRIC_CHUNK_BYTES"
ENV_CHUNK_MIB = "YETO_RELEASE_STREAM_CHUNK_MIB"
ENV_HASH_ALG = "YETO_FABRIC_HASH_ALG"
ENV_HASH_ALG_FALLBACK = "YETO_RELEASE_STREAM_HASH"

_INDEX_JSON_NAME = "model.safetensors.index.json"
_DIR_RELEASE_RE = re.compile(r"^r(?P<seq>\d+)[_-]v(?P<version>\d+)$")
_DIR_VERSION_RE = re.compile(r"(?:^|[_-])(?:weight[_-]?|version[_-]?|step[_-]?)?v?(?P<version>\d+)$")


# ------------------------------------------------------------------ exceptions


class FabricHookError(RuntimeError):
    """Base error raised by ``fabric_delta_hooks``."""


class FabricHookConfigError(FabricHookError, ValueError):
    """Invalid hook configuration or missing required hook context fields."""


class FabricPullError(FabricHookError):
    """Raised when both direct-stream wait and ``PolicyReleaseStore`` fallback fail."""

    def __init__(
        self,
        message: str,
        *,
        fallback_reason: str,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(message)
        self.fallback_reason = fallback_reason
        self.cause = cause


# ------------------------------------------------------------------ capability helpers


def normalize_weight_mode(
    raw_mode: Any = None,
    *,
    delta_format: Any = None,
    file_names: Sequence[str] = (),
) -> str:
    """Normalize an upstream Miles weight transfer mode to ``disk-delta``, ``gpu-delta``, or ``full``."""
    if raw_mode is not None and str(raw_mode).strip():
        norm = str(raw_mode).strip().lower().replace("_", "-")
        if norm in ("disk-delta", "disk"):
            return WEIGHT_MODE_DISK_DELTA
        if norm in ("gpu-delta", "gpu", "gap-zstd"):
            return WEIGHT_MODE_GPU_DELTA
        if norm in ("full", "standard", "checkpoint", "hf"):
            return WEIGHT_MODE_FULL
        raise FabricHookConfigError(
            f"unsupported weight mode {raw_mode!r}; expected one of {SUPPORTED_WEIGHT_MODES}"
        )

    if delta_format is not None and str(delta_format).strip():
        fmt = str(delta_format).strip().lower().replace("_", "-")
        if "gap-zstd" in fmt or "gpu" in fmt:
            return WEIGHT_MODE_GPU_DELTA
        if "disk" in fmt or "delta" in fmt:
            return WEIGHT_MODE_DISK_DELTA

    lowered = [str(name).lower() for name in file_names]
    if any(
        name.endswith((".gap.zstd", ".gap-zstd", ".gap_zstd", ".zst", ".zstd"))
        or "gap-zstd" in name
        or "gap_zstd" in name
        for name in lowered
    ):
        return WEIGHT_MODE_GPU_DELTA
    if any(name.endswith(".delta") or ".delta." in name for name in lowered):
        return WEIGHT_MODE_DISK_DELTA
    return WEIGHT_MODE_FULL


def required_miles_capabilities(mode: str | None = None) -> tuple[str, ...]:
    """Return the tuple of Miles capability names required for ``mode``."""
    if mode is None:
        return REQUIRED_MILES_CAPABILITIES
    key = str(mode).strip().lower()
    if key in REQUIRED_MILES_CAPABILITIES_BY_MODE:
        return REQUIRED_MILES_CAPABILITIES_BY_MODE[key]
    normalized = normalize_weight_mode(mode)
    return REQUIRED_MILES_CAPABILITIES_BY_MODE[normalized]


def plugin_descriptor() -> dict[str, Any]:
    """Return machine-readable metadata for ``yeto_miles_plugins.registry`` and ``capability_probe``."""
    return {
        "schema": HOOK_SCHEMA,
        "name": "fabric_delta_hooks",
        "hooks": dict(HOOK_ENTRYPOINTS),
        "supported_weight_modes": list(SUPPORTED_WEIGHT_MODES),
        "required_capabilities": list(REQUIRED_MILES_CAPABILITIES),
        "required_capabilities_by_mode": {
            mode: list(REQUIRED_MILES_CAPABILITIES_BY_MODE[mode])
            for mode in SUPPORTED_WEIGHT_MODES
        },
    }


def _normalize_fallback_reason(reason: str | None) -> str:
    """Map an arbitrary failure string into one of the 6 standard fallback reasons."""
    if not reason:
        return FALLBACK_CHANNEL_DOWN
    lower = str(reason).strip().lower()
    if lower in FALLBACK_REASONS:
        return lower
    if any(tok in lower for tok in ("delta_base", "missing_base", "base_missing", "no_local_mirror", "no_base")):
        return FALLBACK_DELTA_BASE_MISSING
    if "seed" in lower or lower == "fallback_store":
        return FALLBACK_SEED_LOST
    if any(
        tok in lower
        for tok in (
            "corrupt",
            "sha256",
            "digest",
            "integrity",
            "size_mismatch",
            "manifest",
            "incomplete_release",
            "relay_corrupt",
        )
    ):
        return FALLBACK_CHUNK_CORRUPT
    if "timeout" in lower or "stall" in lower:
        return FALLBACK_TIMEOUT
    if "late" in lower:
        return FALLBACK_LATE_JOINER
    return FALLBACK_CHANNEL_DOWN


# ------------------------------------------------------------------ lazy Yeto runtime imports


def _load_yeto_engine() -> tuple[Any, Any, Any]:
    """Lazily import core Yeto weight-streaming modules (never loads torch/CUDA)."""
    from yeto.rl.engine import policy_release as pr  # noqa: PLC0415
    from yeto.rl.engine import weight_stream as ws  # noqa: PLC0415
    try:
        from yeto.rl.engine import weight_stream_fabric as wsf  # noqa: PLC0415
    except ImportError:  # pragma: no cover - defensive in minimal envs
        wsf = None
    return ws, pr, wsf


# ------------------------------------------------------------------ runtime configuration & results


@dataclass
class FabricPostWriteRuntime:
    """Process-level configuration for :func:`post_write_fabric_push`."""

    run_id: str
    zone_seeds: Mapping[str, Sequence[str]] | Callable[[], Mapping[str, Sequence[str]]] = field(
        default_factory=dict
    )
    sender: Any = None
    transport: Any = None
    archive_queue: Any = None
    sender_node_id: str | None = None
    sender_role: str = "trainer"
    chunk_bytes: int = DEFAULT_CHUNK_BYTES
    hash_alg: str | None = None
    ack_window: int = DEFAULT_ACK_WINDOW
    max_chunk_retries: int = DEFAULT_MAX_CHUNK_RETRIES
    max_parallel_streams: int = DEFAULT_MAX_PARALLEL_STREAMS
    stream_timeout_s: float = DEFAULT_STREAM_PUSH_TIMEOUT_S
    service_fn: Callable[[str, str], str] | None = None
    manifest_record_builder: Callable[..., Mapping[str, Any]] | None = None
    max_local_rank_bytes: int | None = None
    fail_open_on_stream_error: bool = True
    strict_auth: bool = True
    blake3_hasher: Callable[[bytes | bytearray | memoryview], str] | None = None
    on_event: Callable[[dict[str, Any]], None] | None = None


@dataclass
class FabricPreReadRuntime:
    """Process-level configuration for :func:`pre_read_fabric_pull`."""

    run_id: str | None = None
    engine_id: str | None = None
    pool_zone: str | None = None
    engine_agent: Any = None
    receiver: Any = None
    release_store: Any = None
    late_joiner_grace_s: float = DEFAULT_WAN_LATE_JOINER_GRACE_S
    stream_timeout_s: float = DEFAULT_STREAM_TIMEOUT_S
    chunk_timeout_s: float = DEFAULT_STREAM_CHUNK_TIMEOUT_S
    poll_interval_s: float = DEFAULT_POLL_INTERVAL_S
    incomplete_retry_base_s: float = DEFAULT_INCOMPLETE_RETRY_BASE_S
    incomplete_retry_max_s: float = DEFAULT_INCOMPLETE_RETRY_MAX_S
    incomplete_retry_timeout_s: float = DEFAULT_INCOMPLETE_RETRY_TIMEOUT_S
    verify_ready: bool = True
    base_checker: Callable[[Mapping[str, Any]], bool] | None = None
    available_base_versions: set[int] | frozenset[int] | None = None
    clock: Callable[[], float] = time.monotonic
    sleep_fn: Callable[[float], None] = time.sleep
    on_event: Callable[[dict[str, Any]], None] | None = None


@dataclass(frozen=True)
class ZonePushResult:
    """Outcome of pushing one rank's payload into one ``pool_zone``."""

    pool_zone: str
    seed_id: str | None
    attempted_seeds: tuple[str, ...]
    ok: bool
    bytes_sent: int = 0
    chunks_total: int = 0
    chunks_sent: int = 0
    chunks_skipped_resume: int = 0
    chunks_retransmitted: int = 0
    accepted_hash_alg: str = "sha256"
    streams_used: int = 0
    duration_s: float = 0.0
    error: str | None = None
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PostWritePushResult:
    """Structured return value of :func:`post_write_fabric_push`."""

    run_id: str
    seq: int
    version: int
    path: str
    policy_hash: str
    weight_mode: str
    compression: str
    rank: int
    world_size: int
    sender_node_id: str
    local_files: tuple[str, ...]
    file_sizes: dict[str, int]
    file_sha256: dict[str, str]
    local_bytes: int
    zone_results: dict[str, ZonePushResult]
    manifest_committed: bool = False
    manifest_record: dict[str, Any] | None = None
    archive_job: Any = None
    archive_state: str = "none"
    wan_bytes: int = 0
    chunks_sent: int = 0
    chunks_skipped_resume: int = 0
    parallel_streams_used: int = 0
    push_s: float = 0.0
    archive_enqueue_s: float = 0.0
    total_s: float = 0.0
    required_capabilities: tuple[str, ...] = ()
    noop: bool = False
    noop_reason: str | None = None
    engines_count: int = 0

    @property
    def succeeded_zones(self) -> tuple[str, ...]:
        return tuple(sorted(z for z, res in self.zone_results.items() if res.ok))

    @property
    def failed_zones(self) -> tuple[str, ...]:
        return tuple(sorted(z for z, res in self.zone_results.items() if not res.ok))

    @property
    def direct_push_ok(self) -> bool:
        return bool(self.zone_results) and all(res.ok for res in self.zone_results.values())

    @property
    def ok(self) -> bool:
        if self.noop:
            return True
        if self.direct_push_ok:
            return True
        return self.archive_state in ("pending", "running", "archived")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": HOOK_SCHEMA,
            "run_id": self.run_id,
            "seq": self.seq,
            "version": self.version,
            "path": self.path,
            "policy_hash": self.policy_hash,
            "weight_mode": self.weight_mode,
            "compression": self.compression,
            "rank": self.rank,
            "world_size": self.world_size,
            "sender_node_id": self.sender_node_id,
            "local_files": list(self.local_files),
            "local_bytes": self.local_bytes,
            "zones_targeted": sorted(self.zone_results),
            "zones_succeeded": list(self.succeeded_zones),
            "zones_failed": list(self.failed_zones),
            "direct_push_ok": self.direct_push_ok,
            "noop": self.noop,
            "noop_reason": self.noop_reason,
            "engines_count": self.engines_count,
            "manifest_committed": self.manifest_committed,
            "archive_state": self.archive_state,
            "wan_bytes": self.wan_bytes,
            "chunks_sent": self.chunks_sent,
            "chunks_skipped_resume": self.chunks_skipped_resume,
            "parallel_streams_used": self.parallel_streams_used,
            "push_s": round(self.push_s, 4),
            "archive_enqueue_s": round(self.archive_enqueue_s, 4),
            "total_s": round(self.total_s, 4),
            "required_capabilities": list(self.required_capabilities),
            "zone_results": {z: r.to_dict() for z, r in sorted(self.zone_results.items())},
        }


@dataclass
class PreReadPullResult:
    """Structured return value of :func:`pre_read_fabric_pull` (also ``os.PathLike``)."""

    ready_dir: Path
    seq: int | None
    version: int | None
    path: str | None
    weight_mode: str
    delivery_source: str
    used_fallback: bool
    fallback_reason: str | None = None
    release: Any = None
    pool_zone: str | None = None
    engine_id: str | None = None
    wan_bytes: int = 0
    p2p_bytes: int = 0
    store_bytes: int = 0
    chunks_total: int = 0
    chunks_resumed: int = 0
    wait_s: float = 0.0
    verify_s: float = 0.0
    fallback_s: float = 0.0
    total_s: float = 0.0
    late_joiner_grace_s: float = 0.0

    def __fspath__(self) -> str:
        return os.fspath(self.ready_dir)

    @property
    def direct_hit(self) -> bool:
        return not self.used_fallback

    @property
    def fanout_bytes(self) -> int:
        return int(self.p2p_bytes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": HOOK_SCHEMA,
            "ready_dir": str(self.ready_dir),
            "seq": self.seq,
            "version": self.version,
            "path": self.path,
            "weight_mode": self.weight_mode,
            "pool_zone": self.pool_zone,
            "engine_id": self.engine_id,
            "delivery_source": self.delivery_source,
            "used_fallback": self.used_fallback,
            "direct_hit": self.direct_hit,
            "fallback_reason": self.fallback_reason,
            "wan_bytes": int(self.wan_bytes),
            "p2p_bytes": int(self.p2p_bytes),
            "fanout_bytes": int(self.p2p_bytes),
            "store_bytes": int(self.store_bytes),
            "chunks_total": int(self.chunks_total),
            "chunks_resumed": int(self.chunks_resumed),
            "wait_s": round(self.wait_s, 4),
            "verify_s": round(self.verify_s, 4),
            "fallback_s": round(self.fallback_s, 4),
            "total_s": round(self.total_s, 4),
            "late_joiner_grace_s": round(self.late_joiner_grace_s, 4),
        }


# ------------------------------------------------------------------ global & lazy per-process runtime registry

_RUNTIME_LOCK = threading.RLock()
_POST_WRITE_RUNTIME: FabricPostWriteRuntime | None = None
_PRE_READ_RUNTIME: FabricPreReadRuntime | None = None
_LAZY_POST_WRITE_CACHE: dict[tuple[Any, ...], FabricPostWriteRuntime] = {}


def reset_lazy_post_write_runtime() -> None:
    """Close and clear any lazily bootstrapped per-process post-write runtimes."""
    with _RUNTIME_LOCK:
        cached = list(_LAZY_POST_WRITE_CACHE.values())
        _LAZY_POST_WRITE_CACHE.clear()
    for rt in cached:
        transport = getattr(rt, "transport", None)
        if transport is not None:
            close_fn = getattr(transport, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:  # noqa: BLE001
                    pass


def _parse_bridge_tcp(raw: Any) -> tuple[str, int]:
    if isinstance(raw, tuple) and len(raw) == 2:
        host, port = str(raw[0]).strip(), int(raw[1])
        if not host or port <= 0 or port > 65535:
            raise FabricHookConfigError(f"invalid fabric bridge TCP address: {raw!r}")
        return host, port
    text = str(raw).strip()
    host, sep, port_s = text.rpartition(":")
    if not sep or not host or not port_s.isdigit():
        raise FabricHookConfigError(
            f"invalid {ENV_BRIDGE_TCP} {raw!r}: expected 'host:port'"
        )
    port = int(port_s)
    if port <= 0 or port > 65535:
        raise FabricHookConfigError(f"invalid port in {ENV_BRIDGE_TCP}: {raw!r}")
    return host.strip("[]"), port


def _bootstrap_lazy_post_write_runtime(
    *,
    ctx: Any,
    extra: Mapping[str, Any],
    run_id: str,
    sender_node_id: str,
    sender_role: str,
    chunk_bytes: int,
    hash_alg: str | None,
    ack_window: int,
    max_chunk_retries: int,
    max_parallel_streams: int,
) -> FabricPostWriteRuntime | None:
    """Lazily bootstrap and cache a per-process runtime from env/view inside Ray rank actors.

    Reads ``YETO_FABRIC_BRIDGE_UNIX`` / ``YETO_FABRIC_BRIDGE_TCP`` (or matching
    fields on ``view``) and constructs ``FabricClient`` ->
    ``FabricWeightStreamTransport(max_parallel_streams=...)`` ->
    ``DirectStreamSender``. Returns ``None`` when no bridge endpoint is set.
    """
    bridge_unix_raw = (
        _ctx_get(ctx, ("fabric_bridge_unix", "bridge_unix_path", "yeto_fabric_bridge_unix"), extra=extra)
        or os.environ.get(ENV_BRIDGE_UNIX, "").strip()
        or None
    )
    bridge_tcp_raw = (
        _ctx_get(ctx, ("fabric_bridge_tcp", "bridge_tcp_addr", "yeto_fabric_bridge_tcp"), extra=extra)
        or os.environ.get(ENV_BRIDGE_TCP, "").strip()
        or None
    )
    if not bridge_unix_raw and not bridge_tcp_raw:
        return None

    admin_url = (
        _ctx_get(ctx, ("fabric_admin_url", "admin_url", "yeto_fabric_admin_url"), extra=extra)
        or os.environ.get(ENV_ADMIN_URL, "").strip()
        or None
    )
    cluster_id = (
        str(
            _ctx_get(ctx, ("cluster_id", "yeto_cluster_id"), extra=extra)
            or os.environ.get(ENV_CLUSTER_ID, "").strip()
            or "trainer"
        ).strip()
        or "trainer"
    )
    bridge_unix = None if not bridge_unix_raw else str(bridge_unix_raw).strip()
    bridge_tcp = None if not bridge_tcp_raw else _parse_bridge_tcp(bridge_tcp_raw)

    cache_key = (
        run_id,
        bridge_unix,
        bridge_tcp,
        admin_url,
        cluster_id,
        sender_node_id,
        sender_role,
        int(max_parallel_streams),
        int(chunk_bytes),
        hash_alg,
        int(ack_window),
        int(max_chunk_retries),
    )
    with _RUNTIME_LOCK:
        cached = _LAZY_POST_WRITE_CACHE.get(cache_key)
        if cached is not None:
            return cached

    ws, _pr, wsf = _load_yeto_engine()
    if wsf is None:
        raise FabricHookConfigError(
            "FabricWeightStreamTransport is unavailable for lazy rank-process bootstrap"
        )
    from yeto.fabric_client import FabricClient  # noqa: PLC0415

    client = FabricClient(
        bridge_unix_path=bridge_unix,
        bridge_tcp_addr=bridge_tcp,
        admin_url=admin_url,
    )
    local_ident = ws.PeerIdentity(
        cluster_id=cluster_id,
        node_id=sender_node_id,
        run_id=run_id,
        role=sender_role,
    )
    transport_kw: dict[str, Any] = {
        "run_id": run_id,
        "local_identity": local_ident,
        "client": client,
        "cluster_id": cluster_id,
    }
    try:
        if "max_parallel_streams" in inspect.signature(wsf.FabricWeightStreamTransport.__init__).parameters:
            transport_kw["max_parallel_streams"] = int(max_parallel_streams)
    except (TypeError, ValueError):
        pass
    transport = wsf.FabricWeightStreamTransport(**transport_kw)
    sender = _build_sender(
        ws=ws,
        sender=None,
        transport=transport,
        sender_node_id=sender_node_id,
        sender_role=sender_role,
        chunk_bytes=chunk_bytes,
        hash_alg=hash_alg,
        ack_window=ack_window,
        max_chunk_retries=max_chunk_retries,
        max_parallel_streams=max_parallel_streams,
        blake3_hasher=None,
    )
    rt = FabricPostWriteRuntime(
        run_id=run_id,
        sender=sender,
        transport=transport,
        sender_node_id=sender_node_id,
        sender_role=sender_role,
        chunk_bytes=chunk_bytes,
        hash_alg=hash_alg,
        ack_window=ack_window,
        max_chunk_retries=max_chunk_retries,
        max_parallel_streams=max_parallel_streams,
    )
    with _RUNTIME_LOCK:
        existing = _LAZY_POST_WRITE_CACHE.get(cache_key)
        if existing is not None:
            transport.close()
            return existing
        _LAZY_POST_WRITE_CACHE[cache_key] = rt
    return rt


def configure_post_write_runtime(
    runtime: FabricPostWriteRuntime | None,
) -> FabricPostWriteRuntime | None:
    """Register (or clear with ``None``) the process-wide post-write hook runtime."""
    global _POST_WRITE_RUNTIME
    with _RUNTIME_LOCK:
        previous = _POST_WRITE_RUNTIME
        _POST_WRITE_RUNTIME = runtime
    return previous


def get_post_write_runtime() -> FabricPostWriteRuntime | None:
    with _RUNTIME_LOCK:
        return _POST_WRITE_RUNTIME


def configure_pre_read_runtime(
    runtime: FabricPreReadRuntime | None,
) -> FabricPreReadRuntime | None:
    """Register (or clear with ``None``) the process-wide pre-read hook runtime."""
    global _PRE_READ_RUNTIME
    with _RUNTIME_LOCK:
        previous = _PRE_READ_RUNTIME
        _PRE_READ_RUNTIME = runtime
    return previous


def get_pre_read_runtime() -> FabricPreReadRuntime | None:
    with _RUNTIME_LOCK:
        return _PRE_READ_RUNTIME


@contextmanager
def fabric_hooks_runtime(
    *,
    post_write: FabricPostWriteRuntime | None = None,
    pre_read: FabricPreReadRuntime | None = None,
) -> Any:
    """Scoped context manager setting post-write and/or pre-read runtimes."""
    prev_pw = configure_post_write_runtime(post_write) if post_write is not None else None
    prev_pr = configure_pre_read_runtime(pre_read) if pre_read is not None else None
    try:
        yield
    finally:
        if post_write is not None:
            configure_post_write_runtime(prev_pw)
        if pre_read is not None:
            configure_pre_read_runtime(prev_pr)


# ------------------------------------------------------------------ defensive context extraction


def _ctx_get(ctx: Any, names: Sequence[str], default: Any = None, *, extra: Mapping[str, Any] | None = None) -> Any:
    """Defensively read the first present key/attribute across ``extra`` and ``ctx``."""
    if extra:
        for name in names:
            if name in extra and extra[name] is not None:
                return extra[name]
    if ctx is None:
        return default
    if isinstance(ctx, Mapping):
        for name in names:
            if name in ctx and ctx[name] is not None:
                return ctx[name]
        for nested_key in ("custom_update_weight_post_write_config", "yeto_rl_direct_stream_hook_env", "args"):
            nested = ctx.get(nested_key)
            if nested is not None and nested is not ctx:
                found = _ctx_get(nested, names, None)
                if found is not None:
                    return found
        return default
    for name in names:
        val = getattr(ctx, name, None)
        if val is not None:
            return val
    for nested_attr in ("custom_update_weight_post_write_config", "yeto_rl_direct_stream_hook_env", "args"):
        nested = getattr(ctx, nested_attr, None)
        if nested is not None and nested is not ctx:
            found = _ctx_get(nested, names, None)
            if found is not None:
                return found
    return default


def _normalize_zone_seeds(raw: Any) -> dict[str, tuple[str, ...]]:
    """Normalize ``zone_seeds`` from mapping, callable, sequence, or JSON string."""
    if callable(raw):
        raw = raw()
    if raw is None:
        env_raw = os.environ.get(ENV_ZONE_SEEDS_JSON, "").strip()
        if not env_raw:
            return {}
        try:
            raw = json.loads(env_raw)
        except json.JSONDecodeError as exc:
            raise FabricHookConfigError(f"invalid {ENV_ZONE_SEEDS_JSON}: {exc}") from exc
    if isinstance(raw, Mapping):
        out: dict[str, tuple[str, ...]] = {}
        for zone, seeds in raw.items():
            zone_name = str(zone).strip()
            if not zone_name:
                raise FabricHookConfigError("pool_zone key in zone_seeds must be non-empty")
            if isinstance(seeds, str):
                seed_list = [seeds.strip()] if seeds.strip() else []
            elif isinstance(seeds, Iterable):
                seed_list = [str(s).strip() for s in seeds if str(s).strip()]
            else:
                raise FabricHookConfigError(
                    f"zone_seeds[{zone_name!r}] must be a seed ID or sequence of seed IDs"
                )
            if seed_list:
                # Deduplicate preserving priority order (primary Seed first, backup Seed second)
                out[zone_name] = tuple(dict.fromkeys(seed_list))
        return out
    if isinstance(raw, (list, tuple)):
        seed_list = [str(s).strip() for s in raw if str(s).strip()]
        return {"default": tuple(dict.fromkeys(seed_list))} if seed_list else {}
    raise FabricHookConfigError(f"zone_seeds must be a mapping or sequence, got {type(raw).__name__}")


def _clamp_parallel_streams(value: int | None) -> int:
    if value is None:
        env_val = (
            os.environ.get(ENV_MAX_PARALLEL_STREAMS, "").strip()
            or os.environ.get(ENV_MAX_PARALLEL_STREAMS_FALLBACK, "").strip()
        )
        if env_val:
            try:
                value = int(env_val)
            except ValueError as exc:
                raise FabricHookConfigError(f"invalid {ENV_MAX_PARALLEL_STREAMS}={env_val!r}") from exc
        else:
            value = DEFAULT_MAX_PARALLEL_STREAMS
    if isinstance(value, bool):
        raise FabricHookConfigError(f"max_parallel_streams must be an integer in [1, {MAX_PARALLEL_STREAMS}], got {value!r}")
    n = int(value)
    if n < 1 or n > MAX_PARALLEL_STREAMS:
        raise FabricHookConfigError(
            f"max_parallel_streams must be in [1, {MAX_PARALLEL_STREAMS}], got {n}"
        )
    return n


def _parse_int_field(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    text = str(raw).strip()
    if not text:
        return None
    if text.isdigit():
        return int(text, 10)
    try:
        return int(text)
    except ValueError:
        return None


def _read_hf_index_metadata(directory: Path | None) -> dict[str, Any]:
    """Read ``metadata`` from ``<directory>/model.safetensors.index.json`` if present."""
    if directory is None or not directory.is_dir():
        return {}
    index_path = directory / _INDEX_JSON_NAME
    if not index_path.is_file():
        return {}
    try:
        doc = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    meta = doc.get("metadata") if isinstance(doc, Mapping) else None
    return dict(meta) if isinstance(meta, Mapping) else {}


def _infer_seq_version_from_dir(directory: Path | None) -> tuple[int | None, int | None]:
    """Parse ``(seq, version)`` from a version directory name (e.g. ``weight_v000001`` or ``r3-v12``)."""
    if directory is None:
        return None, None
    name = directory.name.strip()
    if not name:
        return None, None
    m_rel = _DIR_RELEASE_RE.fullmatch(name)
    if m_rel:
        return int(m_rel.group("seq")), int(m_rel.group("version"))
    m_ver = _DIR_VERSION_RE.search(name)
    if m_ver:
        ver = int(m_ver.group("version"))
        return None, ver
    return None, None


def _list_dir_weight_files(directory: Path) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    if not directory.is_dir():
        return found
    for top, dirs, filenames in os.walk(directory):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        filenames.sort()
        top_path = Path(top)
        for fname in filenames:
            fpath = top_path / fname
            rel = fpath.relative_to(directory).as_posix()
            if _is_skippable_rel(rel):
                continue
            if fpath.is_file():
                found.append((rel, fpath))
    return found


def _detect_rank_world(ctx: Any, extra: Mapping[str, Any]) -> tuple[int, int]:
    rank_raw = _ctx_get(ctx, ("rank", "node_rank", "trainer_rank", "dp_rank"), extra=extra)
    world_raw = _ctx_get(ctx, ("world_size", "num_ranks", "total_senders", "num_nodes"), extra=extra)
    if rank_raw is None:
        rank_raw = _parse_int_field(os.environ.get("RANK"))
    if world_raw is None:
        world_raw = _parse_int_field(os.environ.get("WORLD_SIZE"))
    if (rank_raw is None or world_raw is None) and "torch.distributed" in sys.modules:
        dist_mod = sys.modules.get("torch.distributed")
        try:
            if dist_mod is not None and dist_mod.is_available() and dist_mod.is_initialized():
                if rank_raw is None:
                    rank_raw = int(dist_mod.get_rank())
                if world_raw is None:
                    world_raw = int(dist_mod.get_world_size())
        except Exception:  # noqa: BLE001
            pass
    rank = 0 if rank_raw is None else int(rank_raw)
    world_size = max(1, 1 if world_raw is None else int(world_raw))
    return rank, world_size


def _is_skippable_rel(rel: str) -> bool:
    if not rel or rel.endswith(".tmp"):
        return True
    parts = rel.split("/")
    for part in parts:
        if not part or part.startswith("."):
            return True
    if parts[-1] in _SKIP_FILENAMES or parts[0] in _SKIP_FILENAMES:
        return True
    return False


def _collect_local_rank_specs(
    ctx: Any,
    *,
    extra: Mapping[str, Any],
    directory: Path | None,
    index_meta: Mapping[str, Any],
    weight_mode_hint: str | None,
    delta_format_hint: str | None,
    ws: Any,
) -> tuple[list[Any], Path | None, str, str, dict[str, Any] | None]:
    """Extract per-rank local ``SendFileSpec`` list without reading any other node's files."""
    if directory is not None:
        base_dir: Path | None = directory
    else:
        base_dir_raw = _ctx_get(
            ctx,
            ("output_dir", "stage_dir", "write_dir", "bundle_dir", "payload_dir", "source_dir", "weight_dir", "dir"),
            extra=extra,
        )
        base_dir = Path(base_dir_raw) if base_dir_raw is not None else None

    raw_files = _ctx_get(
        ctx,
        ("files", "shard_paths", "written_files", "delta_files", "bundle_files", "payload_files", "shards"),
        extra=extra,
    )
    single_bundle = _ctx_get(ctx, ("bundle_path", "payload_path", "delta_path"), extra=extra)
    if raw_files is None and single_bundle is not None:
        raw_files = [single_bundle]

    raw_delta_base = _ctx_get(ctx, ("delta_base",), extra=extra)
    base_version = _ctx_get(ctx, ("base_version", "delta_base_version"), extra=extra)
    if base_version is None and index_meta.get("base_version") is not None:
        base_version = _parse_int_field(index_meta.get("base_version"))
    base_seq = _ctx_get(ctx, ("base_seq", "delta_base_seq"), extra=extra)
    base_path = _ctx_get(ctx, ("base_path", "delta_base_path"), extra=extra)

    collected: list[tuple[str, Path, Mapping[str, Any] | None]] = []

    if raw_files is not None:
        if isinstance(raw_files, (str, os.PathLike)):
            raw_files = [raw_files]
        if isinstance(raw_files, Mapping):
            # Mapping of {rel_name: local_path | metadata_dict}
            for rel_key, item in sorted(raw_files.items()):
                if isinstance(item, Mapping):
                    p_raw = item.get("local_path") or item.get("path")
                    if p_raw is None:
                        raise FabricHookConfigError(f"file entry for {rel_key!r} missing local_path")
                    p = Path(p_raw)
                    if not p.is_absolute() and base_dir is not None:
                        p = base_dir / p
                    collected.append((str(rel_key), p, item))
                else:
                    p = Path(item)
                    if not p.is_absolute() and base_dir is not None:
                        p = base_dir / p
                    collected.append((str(rel_key), p, None))
        else:
            for entry in raw_files:
                if isinstance(entry, ws.SendFileSpec):
                    collected.append((entry.file_name, Path(entry.local_path), {"_spec": entry}))
                elif isinstance(entry, tuple) and len(entry) == 2:
                    rel_name, p_raw = entry
                    p = Path(p_raw)
                    if not p.is_absolute() and base_dir is not None:
                        p = base_dir / p
                    collected.append((str(rel_name), p, None))
                elif isinstance(entry, Mapping):
                    p_raw = entry.get("local_path") or entry.get("path")
                    if p_raw is None:
                        raise FabricHookConfigError(f"file mapping entry missing path: {entry!r}")
                    p = Path(p_raw)
                    if not p.is_absolute() and base_dir is not None:
                        p = base_dir / p
                    rel_raw = entry.get("file_name") or entry.get("name") or entry.get("rel_path")
                    if rel_raw is None:
                        if base_dir is not None:
                            try:
                                rel_raw = p.resolve().relative_to(base_dir.resolve()).as_posix()
                            except ValueError:
                                rel_raw = p.name
                        else:
                            rel_raw = p.name
                    collected.append((str(rel_raw), p, entry))
                else:
                    p = Path(entry)
                    if not p.is_absolute() and base_dir is not None:
                        p = base_dir / p
                    if base_dir is not None:
                        try:
                            rel_raw = p.resolve().relative_to(base_dir.resolve()).as_posix()
                        except ValueError:
                            rel_raw = p.name
                    else:
                        rel_raw = p.name
                    collected.append((str(rel_raw), p, None))
    elif base_dir is not None:
        if not base_dir.is_dir():
            raise FileNotFoundError(f"post-write output directory does not exist: {base_dir}")
        for top, dirs, filenames in os.walk(base_dir):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            filenames.sort()
            top_path = Path(top)
            for fname in filenames:
                fpath = top_path / fname
                rel = fpath.relative_to(base_dir).as_posix()
                if _is_skippable_rel(rel):
                    continue
                if fpath.is_file():
                    collected.append((rel, fpath, None))
    else:
        raise FabricHookConfigError(
            "post_write_fabric_push requires at least one of files/shard_paths/bundle_path/output_dir in ctx"
        )

    if not collected:
        raise FabricHookConfigError("post_write_fabric_push found zero local weight files to push")

    if weight_mode_hint is None and delta_format_hint is None and index_meta:
        idx_enc = str(index_meta.get("delta_encoding") or "").strip().lower()
        idx_comp = str(index_meta.get("compression_format") or "").strip().lower()
        if "gap-zstd" in idx_enc or "gap-zstd" in idx_comp or "gpu" in idx_enc:
            delta_format_hint = "gap-zstd"
        elif idx_enc or index_meta.get("base_version") is not None:
            delta_format_hint = "disk-delta"

    weight_mode = normalize_weight_mode(
        weight_mode_hint,
        delta_format=delta_format_hint,
        file_names=[rel for rel, _, _ in collected],
    )
    compression_raw = (
        _ctx_get(ctx, ("compression", "delta_format"), extra=extra)
        or index_meta.get("compression_format")
    )
    if compression_raw:
        compression = str(compression_raw)
    elif weight_mode == WEIGHT_MODE_GPU_DELTA:
        compression = "gap-zstd"
    elif weight_mode == WEIGHT_MODE_DISK_DELTA:
        compression = "disk-delta"
    else:
        compression = "none"

    delta_base_info: dict[str, Any] | None = None
    if isinstance(raw_delta_base, Mapping):
        delta_base_info = dict(raw_delta_base)
    elif any(v is not None for v in (base_version, base_seq, base_path)):
        delta_base_info = {}
        if base_seq is not None:
            delta_base_info["base_seq"] = int(base_seq)
        if base_version is not None:
            delta_base_info["base_version"] = int(base_version)
        if base_path is not None:
            delta_base_info["base_path"] = str(base_path)
    if delta_base_info is not None:
        delta_base_info.setdefault("weight_mode", weight_mode)
        delta_base_info.setdefault("compression", compression)

    default_wire_mode = ws.MODE_DELTA if weight_mode in (WEIGHT_MODE_DISK_DELTA, WEIGHT_MODE_GPU_DELTA) else ws.MODE_FULL

    specs: list[Any] = []
    seen_names: set[str] = set()
    for rel_name, local_path, meta in collected:
        clean_name = ws.validate_relative_path(rel_name)
        if clean_name in seen_names:
            continue
        seen_names.add(clean_name)
        if not local_path.is_file():
            raise FileNotFoundError(f"local weight file does not exist: {local_path} (for {clean_name!r})")

        if meta is not None and "_spec" in meta:
            existing_spec = meta["_spec"]
            wire_sha = existing_spec.wire_sha256 or ws.compute_file_sha256(local_path)
            target_sha = existing_spec.target_sha256 or wire_sha
            specs.append(
                ws.SendFileSpec(
                    file_name=clean_name,
                    local_path=local_path,
                    wire_name=existing_spec.wire_name or clean_name,
                    mode=existing_spec.mode,
                    target_size=existing_spec.target_size,
                    target_sha256=target_sha,
                    wire_sha256=wire_sha,
                    delta_base=existing_spec.delta_base if existing_spec.delta_base is not None else delta_base_info,
                )
            )
            continue

        wire_size = local_path.stat().st_size
        meta_map = meta or {}
        wire_sha = meta_map.get("wire_sha256") or ws.compute_file_sha256(local_path)
        target_sha = meta_map.get("target_sha256") or meta_map.get("sha256") or wire_sha
        target_size = wire_size if meta_map.get("target_size") is None else int(meta_map["target_size"])
        file_mode = str(meta_map.get("mode") or default_wire_mode)
        if file_mode not in ws.VALID_MODES:
            file_mode = default_wire_mode
        wire_name = str(meta_map.get("wire_name") or clean_name)
        ws.validate_relative_path(wire_name)
        file_delta_base = meta_map.get("delta_base")
        if file_delta_base is None and file_mode == ws.MODE_DELTA:
            file_delta_base = delta_base_info

        specs.append(
            ws.SendFileSpec(
                file_name=clean_name,
                local_path=local_path,
                wire_name=wire_name,
                mode=file_mode,
                target_size=target_size,
                target_sha256=str(target_sha),
                wire_sha256=str(wire_sha),
                delta_base=dict(file_delta_base) if isinstance(file_delta_base, Mapping) else None,
            )
        )

    return specs, base_dir, weight_mode, compression, delta_base_info


def _derive_policy_hash(
    *,
    version: int,
    weight_mode: str,
    file_sha256: Mapping[str, str],
    rank: int,
) -> str:
    h = hashlib.sha256()
    h.update(f"{weight_mode}:{version}:{rank}:".encode("utf-8"))
    for name, digest in sorted(file_sha256.items()):
        h.update(name.encode("utf-8"))
        h.update(b"=")
        h.update(str(digest).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:32]


def _build_default_manifest_record(
    *,
    pr: Any,
    seq: int,
    version: int,
    path: str,
    policy_hash: str,
    weight_mode: str,
    compression: str,
    rank: int,
    world_size: int,
    file_sizes: Mapping[str, int],
    file_sha256: Mapping[str, str],
    delta_base_info: Mapping[str, Any] | None,
    explicit_delta: Mapping[str, Any] | None = None,
    extra_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    upstream_meta: dict[str, Any] = {
        "schema": HOOK_SCHEMA,
        "mode": weight_mode,
        "compression": compression,
        "rank": int(rank),
        "world_size": int(world_size),
        "required_capabilities": list(required_miles_capabilities(weight_mode)),
    }
    if delta_base_info:
        upstream_meta["delta_base"] = dict(delta_base_info)

    manifest_field: dict[str, Any] = {"upstream_miles_delta": upstream_meta}
    if extra_manifest:
        manifest_field.update(dict(extra_manifest))

    delta_field = dict(explicit_delta) if isinstance(explicit_delta, Mapping) else None
    # PolicyRelease / DirectReleaseSession invariant: when release.delta is set,
    # target digests live in release.delta["files"], while file_sha256 stays None.
    record = pr.PolicyRelease(
        seq=int(seq),
        version=int(version),
        policy_hash=str(policy_hash),
        path=str(path),
        released_at=time.time(),
        weights=pr.FULL,
        files={str(k): int(v) for k, v in sorted(file_sizes.items())},
        delta=delta_field,
        file_sha256=None if delta_field is not None else {str(k): str(v) for k, v in sorted(file_sha256.items())},
        manifest=manifest_field,
    )
    return asdict(record)


def build_combined_manifest_record(
    rank_results: Sequence[PostWritePushResult],
    *,
    delta: Mapping[str, Any] | None = None,
    extra_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a global ``RELEASE_MANIFEST`` from per-rank metadata without aggregating weights.

    Only lightweight JSON metadata (file sizes and SHA-256 digests from each
    rank's :class:`PostWritePushResult`) is merged on the coordinating rank;
    zero tensor bytes ever leave a trainer node to another trainer node.
    """
    if not rank_results:
        raise FabricHookConfigError("rank_results must be non-empty")
    _ws, pr, _wsf = _load_yeto_engine()
    first = rank_results[0]
    merged_sizes: dict[str, int] = {}
    merged_sha256: dict[str, str] = {}
    ranks_seen: list[int] = []
    for res in rank_results:
        if (res.seq, res.version, res.path, res.policy_hash) != (
            first.seq,
            first.version,
            first.path,
            first.policy_hash,
        ):
            raise FabricHookConfigError(
                f"mismatched release identity across ranks: {(res.seq, res.version, res.path)} "
                f"!= {(first.seq, first.version, first.path)}"
            )
        ranks_seen.append(res.rank)
        for fname, size in res.file_sizes.items():
            if fname in merged_sizes and merged_sizes[fname] != size:
                raise FabricHookConfigError(f"conflicting size for {fname!r} across ranks")
            merged_sizes[fname] = int(size)
        for fname, digest in res.file_sha256.items():
            if fname in merged_sha256 and merged_sha256[fname] != digest:
                raise FabricHookConfigError(f"conflicting sha256 for {fname!r} across ranks")
            merged_sha256[fname] = str(digest)

    manifest_extra = dict(extra_manifest or {})
    manifest_extra.setdefault("ranks_included", sorted(set(ranks_seen)))
    return _build_default_manifest_record(
        pr=pr,
        seq=first.seq,
        version=first.version,
        path=first.path,
        policy_hash=first.policy_hash,
        weight_mode=first.weight_mode,
        compression=first.compression,
        rank=min(ranks_seen),
        world_size=max(first.world_size, len(set(ranks_seen))),
        file_sizes=merged_sizes,
        file_sha256=merged_sha256,
        delta_base_info=None,
        explicit_delta=delta,
        extra_manifest=manifest_extra,
    )


# ------------------------------------------------------------------ sender creation & multi-stream push


def _build_sender(
    *,
    ws: Any,
    sender: Any,
    transport: Any,
    sender_node_id: str,
    sender_role: str,
    chunk_bytes: int,
    hash_alg: str | None,
    ack_window: int,
    max_chunk_retries: int,
    max_parallel_streams: int,
    blake3_hasher: Callable[[bytes | bytearray | memoryview], str] | None,
) -> Any:
    if sender is not None:
        return sender
    if transport is None:
        raise FabricHookConfigError(
            "post_write_fabric_push requires either a DirectStreamSender or a WeightStreamTransport"
        )
    kwargs: dict[str, Any] = {
        "sender_node_id": sender_node_id,
        "sender_role": sender_role,
        "chunk_bytes": int(chunk_bytes),
        "ack_window": int(ack_window),
        "max_chunk_retries": int(max_chunk_retries),
        "blake3_hasher": blake3_hasher,
    }
    if hash_alg is not None:
        kwargs["hash_alg"] = str(hash_alg)
    try:
        sig = inspect.signature(ws.DirectStreamSender.__init__)
        if "max_parallel_streams" in sig.parameters:
            kwargs["max_parallel_streams"] = int(max_parallel_streams)
    except (TypeError, ValueError):
        pass
    return ws.DirectStreamSender(transport, **kwargs)


def _partition_specs(specs: Sequence[Any], buckets: int) -> list[list[Any]]:
    k = max(1, min(int(buckets), len(specs)))
    out: list[list[Any]] = [[] for _ in range(k)]
    # Round-robin by descending file size to balance bytes across concurrent streams.
    ordered = sorted(specs, key=lambda s: (-Path(s.local_path).stat().st_size, s.file_name))
    for idx, spec in enumerate(ordered):
        out[idx % k].append(spec)
    return [bucket for bucket in out if bucket]


def _push_specs_to_seed(
    *,
    ws: Any,
    sender: Any,
    seed_id: str,
    service: str,
    run_id: str,
    release_key: Any,
    specs: Sequence[Any],
    manifest_record: Mapping[str, Any] | None,
    total_senders: int,
    timeout_s: float,
    max_parallel_streams: int,
) -> tuple[Any, int]:
    """Push ``specs`` to one ``seed_id``, using native parallel chunk striping when supported."""
    supports_parallel_kw = False
    try:
        supports_parallel_kw = "max_parallel_streams" in inspect.signature(sender.push_release).parameters
    except (TypeError, ValueError):
        supports_parallel_kw = False

    if supports_parallel_kw:
        stats = sender.push_release(
            peer_id=seed_id,
            service=service,
            run_id=run_id,
            release_key=release_key,
            files=specs,
            manifest_record=manifest_record,
            total_senders=total_senders,
            timeout_s=timeout_s,
            max_parallel_streams=max_parallel_streams,
        )
        used = int(getattr(stats, "parallel_streams_used", 1) or 1)
        return stats, max(1, used)

    if len(specs) <= 1 or max_parallel_streams <= 1:
        stats = sender.push_release(
            peer_id=seed_id,
            service=service,
            run_id=run_id,
            release_key=release_key,
            files=specs,
            manifest_record=manifest_record,
            total_senders=total_senders,
            timeout_s=timeout_s,
        )
        return stats, 1

    buckets = _partition_specs(specs, max_parallel_streams)
    agg = ws.SenderStats()
    streams_used = len(buckets)

    def _push_bucket(bucket: list[Any]) -> Any:
        return sender.push_release(
            peer_id=seed_id,
            service=service,
            run_id=run_id,
            release_key=release_key,
            files=bucket,
            manifest_record=None,
            total_senders=max(total_senders, len(buckets)),
            timeout_s=timeout_s,
        )

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=len(buckets),
        thread_name_prefix=f"yeto-hook-push-{seed_id[:10]}",
    ) as pool:
        futs = [pool.submit(_push_bucket, bucket) for bucket in buckets]
        for fut in futs:
            st = fut.result()
            agg.chunks_total += int(st.chunks_total)
            agg.chunks_sent += int(st.chunks_sent)
            agg.chunks_skipped_resume += int(st.chunks_skipped_resume)
            agg.chunks_retransmitted += int(st.chunks_retransmitted)
            agg.bytes_sent += int(st.bytes_sent)
            agg.accepted_hash_alg = str(st.accepted_hash_alg)

    if manifest_record is not None:
        sender.push_release(
            peer_id=seed_id,
            service=service,
            run_id=run_id,
            release_key=release_key,
            files=[],
            manifest_record=manifest_record,
            total_senders=max(total_senders, len(buckets)),
            timeout_s=timeout_s,
        )
        streams_used += 1

    return agg, streams_used


def _push_zone_with_failover(
    *,
    ws: Any,
    pool_zone: str,
    seeds: tuple[str, ...],
    sender: Any,
    run_id: str,
    release_key: Any,
    specs: Sequence[Any],
    manifest_record: Mapping[str, Any] | None,
    total_senders: int,
    timeout_s: float,
    max_parallel_streams: int,
    service_fn: Callable[[str, str], str],
    strict_auth: bool,
) -> ZonePushResult:
    """Push 1x WAN copy into ``pool_zone``, failing over primary -> backup Seed on error."""
    started = time.perf_counter()
    attempted: list[str] = []
    last_error: BaseException | None = None

    for seed_id in seeds:
        attempted.append(seed_id)
        service = service_fn(run_id, seed_id)
        try:
            stats, streams_used = _push_specs_to_seed(
                ws=ws,
                sender=sender,
                seed_id=seed_id,
                service=service,
                run_id=run_id,
                release_key=release_key,
                specs=specs,
                manifest_record=manifest_record,
                total_senders=total_senders,
                timeout_s=timeout_s,
                max_parallel_streams=max_parallel_streams,
            )
            return ZonePushResult(
                pool_zone=pool_zone,
                seed_id=seed_id,
                attempted_seeds=tuple(attempted),
                ok=True,
                bytes_sent=int(stats.bytes_sent),
                chunks_total=int(stats.chunks_total),
                chunks_sent=int(stats.chunks_sent),
                chunks_skipped_resume=int(stats.chunks_skipped_resume),
                chunks_retransmitted=int(stats.chunks_retransmitted),
                accepted_hash_alg=str(stats.accepted_hash_alg),
                streams_used=streams_used,
                duration_s=round(time.perf_counter() - started, 4),
            )
        except ws.InvalidPathError:
            raise
        except ws.AuthenticationError:
            if strict_auth:
                raise
            last_error = ws.AuthenticationError(f"authentication failed pushing to seed {seed_id!r}")
        except ws.StreamAbortedError as exc:
            if strict_auth and getattr(exc, "reason", None) == "auth_rejected":
                raise ws.AuthenticationError(
                    f"seed {seed_id!r} rejected authentication: {exc}"
                ) from exc
            last_error = exc
            _log.warning(
                "fabric push to pool_zone=%s seed=%s aborted (%s); trying next seed if available",
                pool_zone,
                seed_id,
                exc,
            )
        except BaseException as exc:  # noqa: BLE001 - fail over to backup Seed or object-store archive
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            last_error = exc
            _log.warning(
                "fabric push to pool_zone=%s seed=%s failed (%s: %s); trying next seed if available",
                pool_zone,
                seed_id,
                type(exc).__name__,
                exc,
            )

    reason_raw = getattr(last_error, "fallback_reason", None) or getattr(last_error, "reason", None)
    if reason_raw is None and last_error is not None:
        if isinstance(last_error, TimeoutError):
            reason_raw = FALLBACK_TIMEOUT
        else:
            reason_raw = f"{type(last_error).__name__}: {last_error}"
    return ZonePushResult(
        pool_zone=pool_zone,
        seed_id=attempted[-1] if attempted else None,
        attempted_seeds=tuple(attempted),
        ok=False,
        duration_s=round(time.perf_counter() - started, 4),
        error=None if last_error is None else f"{type(last_error).__name__}: {last_error}",
        fallback_reason=_normalize_fallback_reason(reason_raw),
    )


# ------------------------------------------------------------------ non-blocking AsyncArchiveQueue enqueue


def _dir_matches_specs(source_dir: Path, specs: Sequence[Any]) -> bool:
    if not source_dir.is_dir():
        return False
    expected = {spec.file_name: Path(spec.local_path).resolve() for spec in specs}
    found: dict[str, Path] = {}
    for top, dirs, filenames in os.walk(source_dir):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        top_path = Path(top)
        for fname in filenames:
            fpath = top_path / fname
            rel = fpath.relative_to(source_dir).as_posix()
            if _is_skippable_rel(rel):
                continue
            if fpath.is_file():
                found[rel] = fpath.resolve()
    return found == expected


def _enqueue_local_archive(
    *,
    archive_queue: Any,
    release: Any,
    specs: Sequence[Any],
    base_dir: Path | None,
    is_delta_base: bool,
) -> tuple[Any, str]:
    """Enqueue this rank's local files into ``AsyncArchiveQueue`` without blocking."""
    if archive_queue is None:
        return None, "none"

    if base_dir is not None and _dir_matches_specs(base_dir, specs):
        job = archive_queue.enqueue(release, base_dir, is_delta_base=is_delta_base)
        state = str(getattr(getattr(job, "state", None), "value", getattr(job, "state", "pending")))
        return job, state

    # Stage a zero-copy hardlink directory of ONLY this rank's files on the same filesystem.
    # AsyncArchiveQueue.enqueue creates its own `.archive-r<seq>-v<ver>` hardlink snapshot
    # inside snapshot_root (or tmp_dir.parent) synchronously before returning, so tmp_dir can
    # be removed immediately after enqueue() returns.
    anchor_parent = base_dir if (base_dir is not None and base_dir.is_dir()) else Path(specs[0].local_path).parent
    tmp_dir = anchor_parent / f".yeto-hook-archive-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    tmp_dir.mkdir(parents=True, exist_ok=False)
    try:
        for spec in specs:
            src = Path(spec.local_path)
            dst = tmp_dir / spec.file_name
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(src, dst)
            except OSError as exc:
                if exc.errno not in _HARDLINK_FALLBACK_ERRNOS:
                    raise
                shutil.copy2(src, dst)
        job = archive_queue.enqueue(release, tmp_dir, is_delta_base=is_delta_base)
        state = str(getattr(getattr(job, "state", None), "value", getattr(job, "state", "pending")))
        return job, state
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ------------------------------------------------------------------ Trainer post-write hook


def post_write_fabric_push(
    view: Any = None,
    directory: str | os.PathLike[str] | None = None,
    engines: Sequence[Any] | None = None,
    /,
    *,
    ctx: Any = None,
    runtime: FabricPostWriteRuntime | None = None,
    sender: Any = None,
    transport: Any = None,
    archive_queue: Any = None,
    zone_seeds: Any = None,
    run_id: str | None = None,
    commit_manifest: bool | None = None,
    manifest_record: Mapping[str, Any] | None = None,
    max_parallel_streams: int | None = None,
    service_fn: Callable[[str, str], str] | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    **extra_kwargs: Any,
) -> PostWritePushResult:
    """Upstream Miles ``--custom-update-weight-post-write-path`` hook entrypoint.

    Matches the exact upstream Miles ``UpdateWeightFromDiskDelta`` call signature::

        hook(view, directory, list(rollout_engines))

    where ``view`` is Miles's ``ImmutableNamespace`` (merged args + hook config),
    ``directory`` is ``delta_dir`` (empty baseline call -> clean no-op) or
    ``_version_dir`` (per-version directory containing rank shards and
    ``model.safetensors.index.json``), and ``engines`` is the rollout engine
    roster. Also accepts legacy 1-argument ``post_write_fabric_push(ctx, ...)``
    and keyword-only invocations.

    When invoked inside a Ray trainer rank actor where
    :func:`configure_post_write_runtime` was not called in-process, lazily
    bootstraps and caches a per-process ``FabricClient`` ->
    ``FabricWeightStreamTransport`` -> ``DirectStreamSender`` from
    ``YETO_FABRIC_BRIDGE_UNIX`` / ``YETO_FABRIC_BRIDGE_TCP`` and
    ``YETO_FABRIC_RUN_ID`` / ``YETO_FABRIC_ZONE_SEEDS_JSON``.
    """
    t0 = time.perf_counter()
    eff_ctx = ctx if (view is None and ctx is not None) else view
    pos_dir = Path(directory) if directory is not None else None
    engines_count = 0 if engines is None else len(engines)

    rt = runtime if runtime is not None else get_post_write_runtime()
    eff_on_event = on_event or _ctx_get(eff_ctx, ("on_event",), extra=extra_kwargs) or (
        rt.on_event if rt is not None else None
    )

    rank, world_size = _detect_rank_world(eff_ctx, extra_kwargs)
    sender_node_id = str(
        _ctx_get(eff_ctx, ("sender_node_id", "node_id", "yeto_fabric_node_id", "yeto_node_id"), extra=extra_kwargs)
        or (rt.sender_node_id if rt is not None and rt.sender_node_id else None)
        or os.environ.get(ENV_NODE_ID, "").strip()
        or os.environ.get(ENV_NODE_ID_FALLBACK, "").strip()
        or f"trainer-rank-{rank}"
    )
    sender_role = str(
        _ctx_get(eff_ctx, ("sender_role",), extra=extra_kwargs)
        or (rt.sender_role if rt is not None else "trainer")
    )

    weight_mode_hint = _ctx_get(
        eff_ctx,
        ("weight_mode", "mode", "update_weight_mode", "update_weight_transfer_mode", "delta_mode"),
        extra=extra_kwargs,
    )
    delta_format_hint = _ctx_get(eff_ctx, ("delta_format", "compression"), extra=extra_kwargs)

    # Resolve candidate directory early so Miles baseline calls (empty delta_dir right after
    # rmtree+makedirs, or non-sender rank without local files) return a clean no-op without
    # requiring version metadata or network transport.
    cand_dir = pos_dir
    if cand_dir is None:
        raw_dir = _ctx_get(
            eff_ctx,
            ("output_dir", "stage_dir", "write_dir", "bundle_dir", "payload_dir", "source_dir", "weight_dir", "dir"),
            extra=extra_kwargs,
        )
        if raw_dir is not None:
            cand_dir = Path(raw_dir)

    has_explicit_files = (
        _ctx_get(
            eff_ctx,
            (
                "files",
                "shard_paths",
                "written_files",
                "delta_files",
                "bundle_files",
                "payload_files",
                "shards",
                "bundle_path",
                "payload_path",
                "delta_path",
            ),
            extra=extra_kwargs,
        )
        is not None
    )
    index_meta = _read_hf_index_metadata(cand_dir)

    if pos_dir is not None and not has_explicit_files:
        if not pos_dir.is_dir():
            noop_mode = normalize_weight_mode(weight_mode_hint, delta_format=delta_format_hint) if (
                weight_mode_hint or delta_format_hint
            ) else WEIGHT_MODE_DISK_DELTA
            noop_res = PostWritePushResult(
                run_id=str(
                    run_id
                    or _ctx_get(eff_ctx, ("run_id", "yeto_fabric_run_id", "yeto_run_id"), extra=extra_kwargs)
                    or (rt.run_id if rt is not None else "")
                    or os.environ.get(ENV_RUN_ID, "").strip()
                ),
                seq=0,
                version=0,
                path=pos_dir.name or "baseline",
                policy_hash="",
                weight_mode=noop_mode,
                compression="none",
                rank=rank,
                world_size=world_size,
                sender_node_id=sender_node_id,
                local_files=(),
                file_sizes={},
                file_sha256={},
                local_bytes=0,
                zone_results={},
                manifest_committed=False,
                archive_state="none",
                total_s=time.perf_counter() - t0,
                required_capabilities=required_miles_capabilities(noop_mode),
                noop=True,
                noop_reason="no_local_rank_files",
                engines_count=engines_count,
            )
            if eff_on_event is not None:
                eff_on_event({"event": EVENT_POST_WRITE_PUSH, **noop_res.to_dict()})
            return noop_res
        if not index_meta and not _list_dir_weight_files(pos_dir):
            noop_mode = normalize_weight_mode(weight_mode_hint, delta_format=delta_format_hint) if (
                weight_mode_hint or delta_format_hint
            ) else WEIGHT_MODE_DISK_DELTA
            noop_res = PostWritePushResult(
                run_id=str(
                    run_id
                    or _ctx_get(eff_ctx, ("run_id", "yeto_fabric_run_id", "yeto_run_id"), extra=extra_kwargs)
                    or (rt.run_id if rt is not None else "")
                    or os.environ.get(ENV_RUN_ID, "").strip()
                ),
                seq=0,
                version=0,
                path=pos_dir.name or "baseline",
                policy_hash="",
                weight_mode=noop_mode,
                compression="none",
                rank=rank,
                world_size=world_size,
                sender_node_id=sender_node_id,
                local_files=(),
                file_sizes={},
                file_sha256={},
                local_bytes=0,
                zone_results={},
                manifest_committed=False,
                archive_state="none",
                total_s=time.perf_counter() - t0,
                required_capabilities=required_miles_capabilities(noop_mode),
                noop=True,
                noop_reason="baseline_empty_dir",
                engines_count=engines_count,
            )
            if eff_on_event is not None:
                eff_on_event({"event": EVENT_POST_WRITE_PUSH, **noop_res.to_dict()})
            return noop_res

    ws, pr, _wsf = _load_yeto_engine()

    eff_run_id = (
        run_id
        or _ctx_get(eff_ctx, ("run_id", "yeto_fabric_run_id", "yeto_run_id"), extra=extra_kwargs)
        or (rt.run_id if rt is not None else None)
        or os.environ.get(ENV_RUN_ID, "").strip()
        or os.environ.get(ENV_RUN_ID_FALLBACK, "").strip()
    )
    if not eff_run_id:
        raise FabricHookConfigError(
            "post_write_fabric_push requires run_id (via view/ctx, kwargs, FabricPostWriteRuntime, or YETO_FABRIC_RUN_ID)"
        )

    eff_zone_seeds = _normalize_zone_seeds(
        zone_seeds
        if zone_seeds is not None
        else (
            _ctx_get(
                eff_ctx,
                ("zone_seeds", "pool_zone_seeds", "seed_targets", "seeds", "yeto_fabric_zone_seeds"),
                extra=extra_kwargs,
            )
            or (rt.zone_seeds if rt is not None else None)
        )
    )
    if not eff_zone_seeds:
        raise FabricHookConfigError(
            "post_write_fabric_push requires non-empty zone_seeds mapping pool_zone -> Seed node ID(s)"
        )

    chunk_bytes_raw = _ctx_get(eff_ctx, ("chunk_bytes",), extra=extra_kwargs)
    if chunk_bytes_raw is None:
        chunk_mib_raw = (
            _ctx_get(eff_ctx, ("rl_release_stream_chunk_mib",), extra=extra_kwargs)
            or os.environ.get(ENV_CHUNK_MIB, "").strip()
            or None
        )
        env_cb = os.environ.get(ENV_CHUNK_BYTES, "").strip()
        if env_cb:
            chunk_bytes_raw = int(env_cb)
        elif chunk_mib_raw is not None:
            chunk_bytes_raw = int(chunk_mib_raw) * (1 << 20)
        elif rt is not None:
            chunk_bytes_raw = rt.chunk_bytes
        else:
            chunk_bytes_raw = DEFAULT_CHUNK_BYTES
    chunk_bytes = int(chunk_bytes_raw)

    hash_alg_raw = (
        _ctx_get(eff_ctx, ("hash_alg", "rl_release_stream_hash"), extra=extra_kwargs)
        or os.environ.get(ENV_HASH_ALG, "").strip()
        or os.environ.get(ENV_HASH_ALG_FALLBACK, "").strip()
        or None
    )
    hash_alg = (
        str(hash_alg_raw)
        if hash_alg_raw is not None
        else (rt.hash_alg if rt is not None else None)
    )
    ack_window = int(
        _ctx_get(eff_ctx, ("ack_window",), extra=extra_kwargs)
        or (rt.ack_window if rt is not None else DEFAULT_ACK_WINDOW)
    )
    max_chunk_retries = int(
        _ctx_get(eff_ctx, ("max_chunk_retries",), extra=extra_kwargs)
        or (rt.max_chunk_retries if rt is not None else DEFAULT_MAX_CHUNK_RETRIES)
    )
    eff_parallel = _clamp_parallel_streams(
        max_parallel_streams
        if max_parallel_streams is not None
        else (
            _ctx_get(
                eff_ctx,
                ("max_parallel_streams", "rl_direct_stream_parallel_streams", "yeto_fabric_max_parallel_streams"),
                extra=extra_kwargs,
            )
            if _ctx_get(
                eff_ctx,
                ("max_parallel_streams", "rl_direct_stream_parallel_streams", "yeto_fabric_max_parallel_streams"),
                extra=extra_kwargs,
            )
            is not None
            else (rt.max_parallel_streams if rt is not None else None)
        )
    )

    eff_sender = sender or _ctx_get(eff_ctx, ("sender", "direct_stream_sender"), extra=extra_kwargs) or (
        rt.sender if rt is not None else None
    )
    eff_transport = transport or _ctx_get(eff_ctx, ("transport", "fabric_transport"), extra=extra_kwargs) or (
        rt.transport if rt is not None else None
    )
    if eff_sender is None and eff_transport is None:
        lazy_rt = _bootstrap_lazy_post_write_runtime(
            ctx=eff_ctx,
            extra=extra_kwargs,
            run_id=eff_run_id,
            sender_node_id=sender_node_id,
            sender_role=sender_role,
            chunk_bytes=chunk_bytes,
            hash_alg=hash_alg,
            ack_window=ack_window,
            max_chunk_retries=max_chunk_retries,
            max_parallel_streams=eff_parallel,
        )
        if lazy_rt is not None:
            rt = lazy_rt if rt is None else rt
            eff_sender = lazy_rt.sender
            eff_transport = lazy_rt.transport

    eff_archive = (
        archive_queue
        if archive_queue is not None
        else (
            _ctx_get(eff_ctx, ("archive_queue",), extra=extra_kwargs)
            if _ctx_get(eff_ctx, ("archive_queue",), extra=extra_kwargs) is not None
            else (rt.archive_queue if rt is not None else None)
        )
    )
    archive_enabled = _ctx_get(eff_ctx, ("archive_enabled",), default=True, extra=extra_kwargs)
    if not archive_enabled:
        eff_archive = None

    version_raw = _ctx_get(
        eff_ctx, ("version", "weight_version", "policy_version", "step", "rollout_id"), extra=extra_kwargs
    )
    dir_seq, dir_ver = _infer_seq_version_from_dir(cand_dir)
    if version_raw is None and index_meta.get("version") is not None:
        version_raw = _parse_int_field(index_meta.get("version"))
    if version_raw is None and dir_ver is not None:
        version_raw = dir_ver
    if version_raw is None:
        raise FabricHookConfigError(
            "post_write_fabric_push requires version/weight_version/policy_version in ctx, "
            "model.safetensors.index.json metadata, or version directory name"
        )
    version = int(version_raw)
    seq_raw = _ctx_get(eff_ctx, ("seq", "release_seq"), extra=extra_kwargs)
    if seq_raw is None and dir_seq is not None:
        seq_raw = dir_seq
    seq = version if seq_raw is None else int(seq_raw)
    path_str = str(_ctx_get(eff_ctx, ("path", "release_path"), extra=extra_kwargs) or f"r{seq}-v{version}")
    ws.validate_release_dir_name(path_str)

    specs, base_dir, weight_mode, compression, delta_base_info = _collect_local_rank_specs(
        eff_ctx,
        extra=extra_kwargs,
        directory=pos_dir,
        index_meta=index_meta,
        weight_mode_hint=weight_mode_hint,
        delta_format_hint=delta_format_hint,
        ws=ws,
    )

    file_sizes = {spec.file_name: Path(spec.local_path).stat().st_size for spec in specs}
    file_sha256 = {spec.file_name: str(spec.wire_sha256) for spec in specs}
    local_bytes = sum(file_sizes.values())

    max_local_rank_bytes = _ctx_get(eff_ctx, ("max_local_rank_bytes",), extra=extra_kwargs)
    if max_local_rank_bytes is None and rt is not None:
        max_local_rank_bytes = rt.max_local_rank_bytes
    if max_local_rank_bytes is not None and local_bytes > int(max_local_rank_bytes):
        raise FabricHookConfigError(
            f"rank {rank} local payload ({local_bytes} bytes) exceeds max_local_rank_bytes "
            f"({int(max_local_rank_bytes)} bytes); full-weight single-node aggregation is prohibited"
        )

    policy_hash = str(
        _ctx_get(eff_ctx, ("policy_hash",), extra=extra_kwargs)
        or _derive_policy_hash(
            version=version,
            weight_mode=weight_mode,
            file_sha256=file_sha256,
            rank=rank,
        )
    )
    release_key = ws.ReleaseKey(seq=seq, version=version, path=path_str, policy_hash=policy_hash)

    stream_timeout_s = float(
        _ctx_get(eff_ctx, ("stream_timeout_s", "timeout_s"), extra=extra_kwargs)
        or (rt.stream_timeout_s if rt is not None else DEFAULT_STREAM_PUSH_TIMEOUT_S)
    )
    eff_service_fn = (
        service_fn
        or _ctx_get(eff_ctx, ("service_fn",), extra=extra_kwargs)
        or (rt.service_fn if rt is not None and rt.service_fn is not None else None)
        or ws.service_route
    )
    fail_open = bool(
        _ctx_get(
            eff_ctx,
            ("fail_open_on_stream_error",),
            default=(rt.fail_open_on_stream_error if rt is not None else True),
            extra=extra_kwargs,
        )
    )
    strict_auth = bool(
        _ctx_get(
            eff_ctx,
            ("strict_auth",),
            default=(rt.strict_auth if rt is not None else True),
            extra=extra_kwargs,
        )
    )
    blake3_hasher = rt.blake3_hasher if rt is not None else None

    eff_sender = _build_sender(
        ws=ws,
        sender=eff_sender,
        transport=eff_transport,
        sender_node_id=sender_node_id,
        sender_role=sender_role,
        chunk_bytes=chunk_bytes,
        hash_alg=hash_alg,
        ack_window=ack_window,
        max_chunk_retries=max_chunk_retries,
        max_parallel_streams=eff_parallel,
        blake3_hasher=blake3_hasher,
    )

    explicit_record = manifest_record or _ctx_get(eff_ctx, ("manifest_record", "release_record"), extra=extra_kwargs)
    if commit_manifest is None:
        ctx_commit = _ctx_get(eff_ctx, ("commit_manifest", "is_manifest_committer"), extra=extra_kwargs)
        should_commit = bool(ctx_commit) if ctx_commit is not None else (
            explicit_record is not None or world_size == 1
        )
    else:
        should_commit = bool(commit_manifest)

    explicit_delta = _ctx_get(eff_ctx, ("delta",), extra=extra_kwargs)
    extra_manifest = _ctx_get(eff_ctx, ("manifest",), extra=extra_kwargs)
    built_record: dict[str, Any] | None = None
    if explicit_record is not None:
        built_record = dict(explicit_record)
    elif should_commit:
        if rt is not None and rt.manifest_record_builder is not None:
            built_record = dict(
                rt.manifest_record_builder(
                    release_key=release_key,
                    specs=specs,
                    weight_mode=weight_mode,
                    compression=compression,
                    rank=rank,
                    world_size=world_size,
                    delta_base=delta_base_info,
                )
            )
        else:
            built_record = _build_default_manifest_record(
                pr=pr,
                seq=seq,
                version=version,
                path=path_str,
                policy_hash=policy_hash,
                weight_mode=weight_mode,
                compression=compression,
                rank=rank,
                world_size=world_size,
                file_sizes=file_sizes,
                file_sha256=file_sha256,
                delta_base_info=delta_base_info,
                explicit_delta=explicit_delta,
                extra_manifest=extra_manifest,
            )

    # 1. Enqueue into AsyncArchiveQueue first (non-blocking hardlink snapshot)
    # so R2/S3 fallback durability is guaranteed even if direct WAN links drop mid-step.
    archive_t0 = time.perf_counter()
    archive_job: Any = None
    archive_state = "none"
    if eff_archive is not None:
        archive_record_dict = built_record or _build_default_manifest_record(
            pr=pr,
            seq=seq,
            version=version,
            path=path_str,
            policy_hash=policy_hash,
            weight_mode=weight_mode,
            compression=compression,
            rank=rank,
            world_size=world_size,
            file_sizes=file_sizes,
            file_sha256=file_sha256,
            delta_base_info=delta_base_info,
            explicit_delta=explicit_delta,
            extra_manifest=extra_manifest,
        )
        archive_release = pr.PolicyRelease.from_record(archive_record_dict)
        is_delta_base = bool(
            _ctx_get(eff_ctx, ("is_delta_base",), default=(weight_mode == WEIGHT_MODE_FULL), extra=extra_kwargs)
        )
        archive_job, archive_state = _enqueue_local_archive(
            archive_queue=eff_archive,
            release=archive_release,
            specs=specs,
            base_dir=base_dir,
            is_delta_base=is_delta_base,
        )
    archive_enqueue_s = time.perf_counter() - archive_t0

    # 2. Push 1x WAN per pool_zone concurrently to each zone's primary (or backup) Seed.
    push_t0 = time.perf_counter()
    zone_results: dict[str, ZonePushResult] = {}
    zone_items = list(eff_zone_seeds.items())
    if len(zone_items) == 1:
        z_name, z_seeds = zone_items[0]
        zone_results[z_name] = _push_zone_with_failover(
            ws=ws,
            pool_zone=z_name,
            seeds=z_seeds,
            sender=eff_sender,
            run_id=eff_run_id,
            release_key=release_key,
            specs=specs,
            manifest_record=built_record if should_commit else None,
            total_senders=world_size,
            timeout_s=stream_timeout_s,
            max_parallel_streams=eff_parallel,
            service_fn=eff_service_fn,
            strict_auth=strict_auth,
        )
    else:
        zone_workers = min(len(zone_items), eff_parallel)
        per_zone_streams = max(1, eff_parallel // zone_workers)
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=zone_workers,
            thread_name_prefix="yeto-hook-zones",
        ) as pool:
            futs = {
                pool.submit(
                    _push_zone_with_failover,
                    ws=ws,
                    pool_zone=z_name,
                    seeds=z_seeds,
                    sender=eff_sender,
                    run_id=eff_run_id,
                    release_key=release_key,
                    specs=specs,
                    manifest_record=built_record if should_commit else None,
                    total_senders=world_size,
                    timeout_s=stream_timeout_s,
                    max_parallel_streams=per_zone_streams,
                    service_fn=eff_service_fn,
                    strict_auth=strict_auth,
                ): z_name
                for z_name, z_seeds in zone_items
            }
            for fut, z_name in futs.items():
                zone_results[z_name] = fut.result()
    push_s = time.perf_counter() - push_t0

    wan_bytes = sum(r.bytes_sent for r in zone_results.values())
    chunks_sent = sum(r.chunks_sent for r in zone_results.values())
    chunks_skipped = sum(r.chunks_skipped_resume for r in zone_results.values())
    streams_used = sum(r.streams_used for r in zone_results.values())
    req_caps = required_miles_capabilities(weight_mode)
    total_s = time.perf_counter() - t0

    result = PostWritePushResult(
        run_id=eff_run_id,
        seq=seq,
        version=version,
        path=path_str,
        policy_hash=policy_hash,
        weight_mode=weight_mode,
        compression=compression,
        rank=rank,
        world_size=world_size,
        sender_node_id=sender_node_id,
        local_files=tuple(sorted(file_sizes)),
        file_sizes=file_sizes,
        file_sha256=file_sha256,
        local_bytes=local_bytes,
        zone_results=zone_results,
        manifest_committed=bool(should_commit and all(r.ok for r in zone_results.values())),
        manifest_record=built_record,
        archive_job=archive_job,
        archive_state=archive_state,
        wan_bytes=wan_bytes,
        chunks_sent=chunks_sent,
        chunks_skipped_resume=chunks_skipped,
        parallel_streams_used=streams_used,
        push_s=push_s,
        archive_enqueue_s=archive_enqueue_s,
        total_s=total_s,
        required_capabilities=req_caps,
        noop=False,
        noop_reason=None,
        engines_count=engines_count,
    )

    if eff_on_event is not None:
        eff_on_event({"event": EVENT_POST_WRITE_PUSH, **result.to_dict()})

    if not result.direct_push_ok and not fail_open:
        failed_summary = {z: r.error for z, r in zone_results.items() if not r.ok}
        raise FabricHookError(
            f"direct fabric push failed for zones {sorted(failed_summary)}: {failed_summary}"
        )

    return result


def commit_fabric_release_manifest(
    *,
    release_key: Any,
    record: Mapping[str, Any],
    zone_seeds: Any,
    run_id: str,
    sender: Any = None,
    transport: Any = None,
    sender_node_id: str = "trainer-rank-0",
    sender_role: str = "trainer",
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    hash_alg: str | None = None,
    total_senders: int = 1,
    stream_timeout_s: float = DEFAULT_STREAM_PUSH_TIMEOUT_S,
    service_fn: Callable[[str, str], str] | None = None,
    max_parallel_streams: int = DEFAULT_MAX_PARALLEL_STREAMS,
    strict_auth: bool = True,
) -> dict[str, ZonePushResult]:
    """Commit ``RELEASE_MANIFEST`` to every target ``pool_zone`` after multi-rank shard pushes."""
    ws, _pr, _wsf = _load_yeto_engine()
    eff_zones = _normalize_zone_seeds(zone_seeds)
    if not eff_zones:
        raise FabricHookConfigError("commit_fabric_release_manifest requires non-empty zone_seeds")
    eff_parallel = _clamp_parallel_streams(max_parallel_streams)
    eff_service_fn = service_fn or ws.service_route
    eff_sender = _build_sender(
        ws=ws,
        sender=sender,
        transport=transport,
        sender_node_id=sender_node_id,
        sender_role=sender_role,
        chunk_bytes=chunk_bytes,
        hash_alg=hash_alg,
        ack_window=DEFAULT_ACK_WINDOW,
        max_chunk_retries=DEFAULT_MAX_CHUNK_RETRIES,
        max_parallel_streams=eff_parallel,
        blake3_hasher=None,
    )
    results: dict[str, ZonePushResult] = {}
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(len(eff_zones), eff_parallel),
        thread_name_prefix="yeto-hook-manifest",
    ) as pool:
        futs = {
            pool.submit(
                _push_zone_with_failover,
                ws=ws,
                pool_zone=z_name,
                seeds=z_seeds,
                sender=eff_sender,
                run_id=run_id,
                release_key=release_key,
                specs=(),
                manifest_record=record,
                total_senders=total_senders,
                timeout_s=stream_timeout_s,
                max_parallel_streams=1,
                service_fn=eff_service_fn,
                strict_auth=strict_auth,
            ): z_name
            for z_name, z_seeds in eff_zones.items()
        }
        for fut, z_name in futs.items():
            results[z_name] = fut.result()
    return results


# ------------------------------------------------------------------ SGLang / Miles pre-read hook


def _find_session_in_receiver(
    receiver: Any,
    *,
    release_key: Any = None,
    seq: int | None = None,
    version: int | None = None,
    path: str | None = None,
) -> Any:
    if receiver is None:
        return None
    if release_key is not None:
        get_sess = getattr(receiver, "get_session", None)
        if callable(get_sess):
            found = get_sess(release_key)
            if found is not None:
                return found
    if seq is not None:
        by_seq = getattr(receiver, "session_for_seq", None)
        if callable(by_seq):
            found = by_seq(int(seq), path=path)
            if found is not None:
                return found
    snap_fn = getattr(receiver, "sessions_snapshot", None)
    if callable(snap_fn):
        snap = snap_fn() or {}
        candidates = list(snap.values())
        for sess in reversed(candidates):
            rk = getattr(sess, "release_key", None)
            if rk is None:
                continue
            if path is not None and rk.path == path:
                return sess
            if seq is not None and int(rk.seq) == int(seq):
                return sess
            if version is not None and int(rk.version) == int(version):
                return sess
    return None


def _receiver_fallback_reason(
    receiver: Any,
    *,
    seq: int | None = None,
    path: str | None = None,
) -> str | None:
    if receiver is None or seq is None:
        return None
    fn = getattr(receiver, "fallback_reason_for_seq", None)
    if callable(fn):
        return fn(int(seq), path=path)
    return None


def _extract_required_delta_base(ctx: Any, release: Any, extra: Mapping[str, Any]) -> dict[str, Any] | None:
    """Extract required delta base info from ``ctx`` or ``release`` metadata if applicable."""
    raw = _ctx_get(ctx, ("delta_base", "required_delta_base"), extra=extra)
    base_version = _ctx_get(ctx, ("base_version", "delta_base_version", "required_base_version"), extra=extra)
    base_seq = _ctx_get(ctx, ("base_seq", "delta_base_seq"), extra=extra)
    base_path = _ctx_get(ctx, ("base_path", "delta_base_path"), extra=extra)
    base_dir = _ctx_get(ctx, ("delta_base_dir", "base_dir"), extra=extra)

    info: dict[str, Any] = {}
    if isinstance(raw, Mapping):
        info.update(raw)
    if release is not None:
        rel_delta = getattr(release, "delta", None)
        if isinstance(rel_delta, Mapping):
            for k in ("base_seq", "base_version", "base_path"):
                if rel_delta.get(k) is not None:
                    info.setdefault(k, rel_delta[k])
        rel_manifest = getattr(release, "manifest", None)
        if isinstance(rel_manifest, Mapping):
            up = rel_manifest.get("upstream_miles_delta")
            if isinstance(up, Mapping) and isinstance(up.get("delta_base"), Mapping):
                for k, v in up["delta_base"].items():
                    if v is not None:
                        info.setdefault(k, v)
    if base_version is not None:
        info["base_version"] = int(base_version)
    if base_seq is not None:
        info["base_seq"] = int(base_seq)
    if base_path is not None:
        info["base_path"] = str(base_path)
    if base_dir is not None:
        info["base_dir"] = str(base_dir)
    return info or None


def _is_delta_base_missing(
    base_info: Mapping[str, Any] | None,
    *,
    base_checker: Callable[[Mapping[str, Any]], bool] | None,
    available_base_versions: set[int] | frozenset[int] | None,
) -> bool:
    if not base_info:
        return False
    if base_checker is not None:
        return not bool(base_checker(base_info))
    if available_base_versions is not None and base_info.get("base_version") is not None:
        if int(base_info["base_version"]) not in available_base_versions:
            return True
    if base_info.get("base_dir") is not None:
        if not Path(str(base_info["base_dir"])).is_dir():
            return True
    return False


def _cleanup_corrupt_session(session: Any, release_store: Any = None, release: Any = None) -> None:
    if session is not None:
        try:
            session.close()
        except Exception:  # noqa: BLE001
            pass
        for attr in ("partial_dir", "ready_dir", "target_dir"):
            d = getattr(session, attr, None)
            if d is not None:
                p = Path(d)
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
    if release_store is not None and release is not None:
        cache_dir = getattr(release_store, "cache_dir", None)
        if cache_dir is not None and getattr(release, "path", None):
            target = Path(cache_dir) / str(release.path)
            if target.is_dir():
                shutil.rmtree(target, ignore_errors=True)


def _mark_fallback(receiver: Any, session: Any, reason: str, ws: Any) -> None:
    if receiver is not None and session is not None:
        trig = getattr(receiver, "trigger_fallback", None)
        if callable(trig):
            try:
                trig(session.release_key, reason=reason)
                return
            except Exception:  # noqa: BLE001
                pass
    if session is not None:
        try:
            session.close()
        except Exception:  # noqa: BLE001
            pass
        if getattr(session, "state", None) != ws.SessionState.READY:
            session.state = ws.SessionState.FALLBACK_STORE
            session.failure_reason = reason


def _resolve_release_object(
    *,
    ctx: Any,
    extra: Mapping[str, Any],
    pr: Any,
    session: Any,
    release_store: Any,
    seq: int | None,
    version: int | None,
    path: str | None,
) -> Any:
    raw = _ctx_get(ctx, ("release", "policy_release", "manifest_record", "release_record"), extra=extra)
    if raw is not None:
        if isinstance(raw, pr.PolicyRelease):
            return raw
        if isinstance(raw, Mapping):
            return pr.PolicyRelease.from_record(dict(raw))

    if session is not None and getattr(session, "committed_release", None) is not None:
        return session.committed_release

    if release_store is not None:
        records_fn = getattr(release_store, "records", None)
        if callable(records_fn):
            try:
                records = list(records_fn())
            except Exception:  # noqa: BLE001
                records = []
            for rec in reversed(records):
                if path is not None and rec.path == path:
                    return rec
                if seq is not None and int(rec.seq) == int(seq):
                    return rec
                if version is not None and int(rec.version) == int(version):
                    return rec
        latest_fn = getattr(release_store, "latest", None)
        if callable(latest_fn):
            latest = latest_fn()
            if latest is not None:
                if (
                    (path is None or latest.path == path)
                    and (seq is None or int(latest.seq) == int(seq))
                    and (version is None or int(latest.version) == int(version))
                ):
                    return latest
    return None


def _dir_regular_bytes(directory: Path) -> int:
    if not directory.is_dir():
        return 0
    total = 0
    for root, _dirs, files in os.walk(directory, followlinks=False):
        root_p = Path(root)
        for name in files:
            fp = root_p / name
            try:
                if fp.is_file() and not fp.is_symlink():
                    total += fp.stat().st_size
            except OSError:
                continue
    return total


def _session_telemetry(session: Any, ready_dir: Path, release: Any) -> tuple[str, int, int, int, int]:
    source_fn = getattr(session, "delivery_source", None)
    delivery_source = str(source_fn()) if callable(source_fn) else DELIVERY_DIRECT_WAN
    prog_fn = getattr(session, "progress_counts", None)
    verified_chunks, total_chunks = prog_fn() if callable(prog_fn) else (0, 0)
    stats = getattr(session, "stats", None)
    wan_bytes = int(getattr(stats, "wan_bytes", 0)) if stats is not None else 0
    p2p_bytes = int(getattr(stats, "p2p_bytes", 0)) if stats is not None else 0
    chunks_resumed = int(getattr(stats, "chunks_resumed", 0)) if stats is not None else 0
    bytes_received = int(getattr(stats, "bytes_received", 0)) if stats is not None else 0

    if wan_bytes == 0 and p2p_bytes == 0:
        fallback_total = bytes_received
        if fallback_total == 0 and release is not None and getattr(release, "files", None):
            fallback_total = sum(int(v) for v in release.files.values())
        if fallback_total == 0:
            fallback_total = _dir_regular_bytes(ready_dir)
        if delivery_source == DELIVERY_P2P_FANOUT:
            p2p_bytes = fallback_total
        else:
            wan_bytes = fallback_total

    return delivery_source, wan_bytes, p2p_bytes, max(int(total_chunks), int(verified_chunks)), chunks_resumed


def pre_read_fabric_pull(
    view: Any = None,
    *pos_args: Any,
    ctx: Any = None,
    runtime: FabricPreReadRuntime | None = None,
    engine_agent: Any = None,
    receiver: Any = None,
    session: Any = None,
    release_store: Any = None,
    late_joiner_grace_s: float | None = None,
    stream_timeout_s: float | None = None,
    chunk_timeout_s: float | None = None,
    poll_interval_s: float | None = None,
    incomplete_retry_base_s: float | None = None,
    incomplete_retry_max_s: float | None = None,
    incomplete_retry_timeout_s: float | None = None,
    verify_ready: bool | None = None,
    base_checker: Callable[[Mapping[str, Any]], bool] | None = None,
    available_base_versions: set[int] | frozenset[int] | None = None,
    force_from_store: bool = False,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    **extra_kwargs: Any,
) -> PreReadPullResult:
    """Upstream SGLang/Miles ``--sglang-custom-pull-weights-pre-read-hook`` entrypoint.

    Accepts both 1-argument ``pre_read_fabric_pull(ctx, ...)`` and positional
    upstream call forms such as ``pre_read_fabric_pull(view, directory, ...)`` or
    ``pre_read_fabric_pull(view, target_version, local_dir, source_dir)``.

    Waits for the local ``EngineAgent`` / ``FanoutNode`` / ``DirectReleaseSession``
    to verify and atomically commit the requested release to ``READY`` (honoring
    WAN ``late_joiner_grace_s``, default ``15.0`` s). On timeout, channel loss,
    Seed loss, corrupt chunk/manifest, late-joiner expiry, or missing delta base,
    transparently falls back to ``PolicyReleaseStore`` with exponential
    ``ReleaseIncomplete`` backoff and a standardized ``fallback_reason``.
    """
    t0 = time.perf_counter()
    ws, pr, _wsf = _load_yeto_engine()

    # Positional-tolerant extraction for upstream SGLang/Miles call signatures:
    # e.g., (view, directory, engines) or (view, target_version, local_checkpoint_dir, source_dir).
    eff_ctx = ctx if (view is None and ctx is not None) else view
    pos_version: int | None = None
    pos_dir: Path | None = None
    for arg in pos_args:
        if arg is None:
            continue
        if isinstance(arg, int) and not isinstance(arg, bool) and pos_version is None:
            pos_version = int(arg)
        elif isinstance(arg, (str, os.PathLike)):
            text = os.fspath(arg)
            if pos_version is None and text.strip().isdigit():
                pos_version = int(text.strip(), 10)
            elif pos_dir is None:
                pos_dir = Path(text)

    pos_index_meta = _read_hf_index_metadata(pos_dir)
    pos_dir_seq, pos_dir_ver = _infer_seq_version_from_dir(pos_dir)

    rt = runtime if runtime is not None else get_pre_read_runtime()
    eff_agent = engine_agent or _ctx_get(eff_ctx, ("engine_agent", "agent"), extra=extra_kwargs) or (
        rt.engine_agent if rt is not None else None
    )
    agent_ds = getattr(eff_agent, "direct_stream", None) if eff_agent is not None else None

    eff_receiver = (
        receiver
        or _ctx_get(eff_ctx, ("receiver", "fanout_node", "stream_receiver"), extra=extra_kwargs)
        or (getattr(agent_ds, "receiver", None) if agent_ds is not None else None)
        or (rt.receiver if rt is not None else None)
    )
    eff_session = session or _ctx_get(eff_ctx, ("session", "direct_session"), extra=extra_kwargs)
    eff_store = (
        release_store
        or _ctx_get(eff_ctx, ("release_store", "store", "policy_release_store"), extra=extra_kwargs)
        or (getattr(eff_agent, "releases", None) if eff_agent is not None else None)
        or (rt.release_store if rt is not None else None)
    )

    pool_zone = (
        _ctx_get(eff_ctx, ("pool_zone",), extra=extra_kwargs)
        or (getattr(agent_ds, "pool_zone", None) if agent_ds is not None else None)
        or (getattr(eff_receiver, "pool_zone", None) if eff_receiver is not None else None)
        or (rt.pool_zone if rt is not None else None)
    )
    engine_id = (
        _ctx_get(eff_ctx, ("engine_id",), extra=extra_kwargs)
        or (getattr(eff_agent, "engine_id", None) if eff_agent is not None else None)
        or (getattr(eff_receiver, "engine_id", None) if eff_receiver is not None else None)
        or (rt.engine_id if rt is not None else None)
    )

    version_raw = _ctx_get(
        eff_ctx, ("version", "weight_version", "target_version", "policy_version", "step"), extra=extra_kwargs
    )
    if version_raw is None and pos_version is not None:
        version_raw = pos_version
    if version_raw is None and pos_index_meta.get("version") is not None:
        version_raw = _parse_int_field(pos_index_meta.get("version"))
    if version_raw is None and pos_dir_ver is not None:
        version_raw = pos_dir_ver
    version = None if version_raw is None else int(version_raw)
    seq_raw = _ctx_get(eff_ctx, ("seq", "release_seq"), extra=extra_kwargs)
    if seq_raw is None and pos_dir_seq is not None:
        seq_raw = pos_dir_seq
    seq = version if (seq_raw is None and version is not None) else (None if seq_raw is None else int(seq_raw))
    path_raw = _ctx_get(eff_ctx, ("path", "release_path"), extra=extra_kwargs)
    path_str = None if path_raw is None else str(path_raw)
    release_key = _ctx_get(eff_ctx, ("release_key",), extra=extra_kwargs)

    if release_key is None and eff_session is not None:
        release_key = getattr(eff_session, "release_key", None)
    if release_key is not None:
        if seq is None:
            seq = int(release_key.seq)
        if version is None:
            version = int(release_key.version)
        if path_str is None:
            path_str = str(release_key.path)

    # Also extract seq/version/path from a provided PolicyRelease/record if present.
    ctx_release = _resolve_release_object(
        ctx=eff_ctx,
        extra=extra_kwargs,
        pr=pr,
        session=eff_session,
        release_store=None,
        seq=seq,
        version=version,
        path=path_str,
    )
    if ctx_release is not None:
        if seq is None:
            seq = int(ctx_release.seq)
        if version is None:
            version = int(ctx_release.version)
        if path_str is None:
            path_str = str(ctx_release.path)
        if release_key is None:
            release_key = ws.ReleaseKey(
                seq=int(ctx_release.seq),
                version=int(ctx_release.version),
                path=str(ctx_release.path),
                policy_hash=str(ctx_release.policy_hash),
            )

    weight_mode_hint = _ctx_get(
        eff_ctx,
        ("weight_mode", "mode", "update_weight_mode", "update_weight_transfer_mode", "delta_mode"),
        extra=extra_kwargs,
    )
    delta_format_hint = _ctx_get(eff_ctx, ("delta_format", "compression"), extra=extra_kwargs)
    if weight_mode_hint is None and delta_format_hint is None and pos_index_meta.get("delta_encoding"):
        delta_format_hint = "disk-delta"
    weight_mode = normalize_weight_mode(weight_mode_hint, delta_format=delta_format_hint)

    def _pick_float(
        explicit: float | None,
        ctx_keys: Sequence[str],
        agent_attr: str | None,
        rt_attr: str | None,
        default: float,
        env_var: str | None = None,
    ) -> float:
        if explicit is not None:
            return float(explicit)
        val = _ctx_get(eff_ctx, ctx_keys, extra=extra_kwargs)
        if val is not None:
            return float(val)
        if agent_ds is not None and agent_attr is not None:
            av = getattr(agent_ds, agent_attr, None)
            if av is not None:
                return float(av)
        if rt is not None and rt_attr is not None:
            rv = getattr(rt, rt_attr, None)
            if rv is not None:
                return float(rv)
        if env_var:
            ev = os.environ.get(env_var, "").strip()
            if ev:
                return float(ev)
        return float(default)

    eff_grace_s = _pick_float(
        late_joiner_grace_s,
        ("late_joiner_grace_s",),
        "late_joiner_grace_s",
        "late_joiner_grace_s",
        DEFAULT_WAN_LATE_JOINER_GRACE_S,
        env_var=ENV_LATE_JOINER_GRACE_S,
    )
    eff_stream_timeout_s = _pick_float(
        stream_timeout_s,
        ("stream_timeout_s", "timeout_s"),
        "stream_timeout_s",
        "stream_timeout_s",
        DEFAULT_STREAM_TIMEOUT_S,
    )
    eff_chunk_timeout_s = _pick_float(
        chunk_timeout_s,
        ("chunk_timeout_s",),
        "chunk_timeout_s",
        "chunk_timeout_s",
        DEFAULT_STREAM_CHUNK_TIMEOUT_S,
    )
    eff_poll_s = max(
        0.002,
        _pick_float(
            poll_interval_s,
            ("poll_interval_s",),
            "poll_interval_s",
            "poll_interval_s",
            DEFAULT_POLL_INTERVAL_S,
        ),
    )
    eff_retry_base_s = _pick_float(
        incomplete_retry_base_s,
        ("incomplete_retry_base_s",),
        "incomplete_retry_base_s",
        "incomplete_retry_base_s",
        DEFAULT_INCOMPLETE_RETRY_BASE_S,
    )
    eff_retry_max_s = _pick_float(
        incomplete_retry_max_s,
        ("incomplete_retry_max_s",),
        "incomplete_retry_max_s",
        "incomplete_retry_max_s",
        DEFAULT_INCOMPLETE_RETRY_MAX_S,
    )
    eff_retry_timeout_s = _pick_float(
        incomplete_retry_timeout_s,
        ("incomplete_retry_timeout_s",),
        "incomplete_retry_timeout_s",
        "incomplete_retry_timeout_s",
        DEFAULT_INCOMPLETE_RETRY_TIMEOUT_S,
    )

    eff_verify = bool(
        verify_ready
        if verify_ready is not None
        else _ctx_get(eff_ctx, ("verify_ready",), default=(rt.verify_ready if rt is not None else True), extra=extra_kwargs)
    )
    eff_base_checker = base_checker or _ctx_get(eff_ctx, ("base_checker",), extra=extra_kwargs) or (
        rt.base_checker if rt is not None else None
    )
    eff_avail_bases = available_base_versions
    if eff_avail_bases is None:
        raw_bases = _ctx_get(eff_ctx, ("available_base_versions",), extra=extra_kwargs)
        if raw_bases is not None:
            eff_avail_bases = frozenset(int(v) for v in raw_bases)
        elif rt is not None and rt.available_base_versions is not None:
            eff_avail_bases = frozenset(int(v) for v in rt.available_base_versions)

    clock = rt.clock if rt is not None else time.monotonic
    sleep_fn = rt.sleep_fn if rt is not None else time.sleep
    eff_on_event = on_event or _ctx_get(eff_ctx, ("on_event",), extra=extra_kwargs) or (
        rt.on_event if rt is not None else None
    )

    def _emit_and_return(res: PreReadPullResult) -> PreReadPullResult:
        if eff_on_event is not None:
            eff_on_event({"event": EVENT_PRE_READ_PULL, **res.to_dict()})
        return res

    # Phase 1: wait on local DirectReleaseSession / FanoutNode / EngineAgent until READY.
    wait_t0 = time.perf_counter()
    fallback_reason: str | None = None
    corrupt_force_store = bool(force_from_store)
    active_session = eff_session or _find_session_in_receiver(
        eff_receiver, release_key=release_key, seq=seq, version=version, path=path_str
    )
    recv_fb = _receiver_fallback_reason(eff_receiver, seq=seq, path=path_str)

    if force_from_store:
        raw_reason = recv_fb or (getattr(active_session, "failure_reason", None) if active_session is not None else None)
        fallback_reason = _normalize_fallback_reason(raw_reason) if raw_reason else FALLBACK_CHANNEL_DOWN
    else:
        # 1a. Wait within WAN late_joiner_grace_s for an incoming direct/fanout session.
        if active_session is None and recv_fb is None and eff_grace_s > 0.0 and eff_receiver is not None:
            grace_deadline = clock() + eff_grace_s
            while active_session is None and recv_fb is None and clock() < grace_deadline:
                remaining = max(0.0, grace_deadline - clock())
                sleep_fn(min(eff_poll_s, remaining))
                active_session = _find_session_in_receiver(
                    eff_receiver, release_key=release_key, seq=seq, version=version, path=path_str
                )
                recv_fb = _receiver_fallback_reason(eff_receiver, seq=seq, path=path_str)

        if recv_fb is not None and (
            active_session is None or getattr(active_session, "state", None) != ws.SessionState.READY
        ):
            fallback_reason = _normalize_fallback_reason(recv_fb)
        elif active_session is None:
            fallback_reason = FALLBACK_LATE_JOINER
        else:
            wait_started = clock()
            last_progress_at = wait_started
            prog_fn = getattr(active_session, "progress_counts", None)
            last_chunks = prog_fn()[0] if callable(prog_fn) else 0

            while True:
                recv_fb = _receiver_fallback_reason(eff_receiver, seq=seq, path=path_str)
                state = getattr(active_session, "state", None)
                if recv_fb is not None and state != ws.SessionState.READY:
                    fallback_reason = _normalize_fallback_reason(recv_fb)
                    break

                if state == ws.SessionState.READY:
                    ready_dir = getattr(active_session, "ready_dir", None)
                    if ready_dir is not None and Path(ready_dir).is_dir():
                        ready_path = Path(ready_dir)
                        rel_obj = getattr(active_session, "committed_release", None) or ctx_release
                        verify_t0 = time.perf_counter()
                        if eff_verify and rel_obj is not None:
                            try:
                                pr.check_release_files(rel_obj, ready_path)
                            except BaseException:  # noqa: BLE001 - corrupt direct copy triggers clean store fallback
                                _cleanup_corrupt_session(active_session, eff_store, rel_obj)
                                _mark_fallback(eff_receiver, active_session, FALLBACK_CHUNK_CORRUPT, ws)
                                fallback_reason = FALLBACK_CHUNK_CORRUPT
                                corrupt_force_store = True
                                break
                        verify_s = time.perf_counter() - verify_t0

                        # Check local delta-base availability for upstream disk-delta / gpu-delta.
                        base_info = _extract_required_delta_base(eff_ctx, rel_obj, extra_kwargs)
                        if base_info is None and pos_index_meta.get("base_version") is not None:
                            bv = _parse_int_field(pos_index_meta.get("base_version"))
                            if bv is not None:
                                base_info = {"base_version": bv}
                        if _is_delta_base_missing(
                            base_info,
                            base_checker=eff_base_checker,
                            available_base_versions=eff_avail_bases,
                        ):
                            _mark_fallback(eff_receiver, active_session, FALLBACK_DELTA_BASE_MISSING, ws)
                            fallback_reason = FALLBACK_DELTA_BASE_MISSING
                            break

                        source, wan_b, p2p_b, c_tot, c_res = _session_telemetry(active_session, ready_path, rel_obj)
                        rk = getattr(active_session, "release_key", None)
                        return _emit_and_return(
                            PreReadPullResult(
                                ready_dir=ready_path,
                                seq=seq if seq is not None else (int(rk.seq) if rk is not None else None),
                                version=version if version is not None else (int(rk.version) if rk is not None else None),
                                path=path_str or (str(rk.path) if rk is not None else ready_path.name),
                                weight_mode=weight_mode,
                                delivery_source=source,
                                used_fallback=False,
                                fallback_reason=None,
                                release=rel_obj,
                                pool_zone=pool_zone,
                                engine_id=engine_id,
                                wan_bytes=wan_b,
                                p2p_bytes=p2p_b,
                                store_bytes=0,
                                chunks_total=c_tot,
                                chunks_resumed=c_res,
                                wait_s=time.perf_counter() - wait_t0,
                                verify_s=verify_s,
                                fallback_s=0.0,
                                total_s=time.perf_counter() - t0,
                                late_joiner_grace_s=eff_grace_s,
                            )
                        )

                if state in (ws.SessionState.FAILED, ws.SessionState.FALLBACK_STORE, ws.SessionState.ABORTED):
                    raw_reason = recv_fb or getattr(active_session, "failure_reason", None)
                    fallback_reason = _normalize_fallback_reason(raw_reason)
                    if fallback_reason == FALLBACK_CHUNK_CORRUPT:
                        _cleanup_corrupt_session(active_session, eff_store, ctx_release)
                        corrupt_force_store = True
                    break

                now = clock()
                cur_chunks = prog_fn()[0] if callable(prog_fn) else last_chunks
                if cur_chunks != last_chunks:
                    last_chunks = cur_chunks
                    last_progress_at = now

                if (
                    state == ws.SessionState.PAUSED
                    and getattr(active_session, "_active_streams", 0) == 0
                    and getattr(active_session, "last_disconnect_error", None) is not None
                    and (now - last_progress_at) >= eff_chunk_timeout_s
                ):
                    fallback_reason = FALLBACK_CHANNEL_DOWN
                    _mark_fallback(eff_receiver, active_session, FALLBACK_CHANNEL_DOWN, ws)
                    break

                if (now - wait_started) >= eff_stream_timeout_s or (
                    state in (ws.SessionState.RECEIVING, ws.SessionState.PAUSED)
                    and (now - last_progress_at) >= eff_chunk_timeout_s
                ):
                    fallback_reason = FALLBACK_TIMEOUT
                    _mark_fallback(eff_receiver, active_session, FALLBACK_TIMEOUT, ws)
                    break

                rem = min(
                    eff_poll_s,
                    max(0.0, eff_stream_timeout_s - (now - wait_started)),
                    max(0.0, eff_chunk_timeout_s - (now - last_progress_at)),
                )
                sleep_fn(max(0.002, rem))

    wait_s = time.perf_counter() - wait_t0
    assert fallback_reason is not None

    # Phase 2: transparent fallback to PolicyReleaseStore with ReleaseIncomplete retry backoff.
    fallback_t0 = time.perf_counter()
    prior_wan = 0
    prior_p2p = 0
    prior_resumed = 0
    prior_total_chunks = 0
    if active_session is not None:
        st_obj = getattr(active_session, "stats", None)
        if st_obj is not None:
            prior_wan = int(getattr(st_obj, "wan_bytes", 0))
            prior_p2p = int(getattr(st_obj, "p2p_bytes", 0))
            prior_resumed = int(getattr(st_obj, "chunks_resumed", 0))
        pf = getattr(active_session, "progress_counts", None)
        if callable(pf):
            prior_total_chunks = int(pf()[1])

    if eff_store is None:
        raise FabricPullError(
            f"direct weight stream unavailable (fallback_reason={fallback_reason!r}) "
            "and no PolicyReleaseStore configured for fallback",
            fallback_reason=fallback_reason,
        )

    retry_deadline = clock() + eff_retry_timeout_s
    attempt = 0
    last_err: BaseException | None = None
    resolved_dir: Path | None = None
    resolved_release: Any = ctx_release
    verify_s = 0.0

    while True:
        resolved_release = _resolve_release_object(
            ctx=eff_ctx,
            extra=extra_kwargs,
            pr=pr,
            session=active_session,
            release_store=eff_store,
            seq=seq,
            version=version,
            path=path_str,
        )
        if resolved_release is None:
            last_err = pr.ReleaseIncomplete(
                f"release seq={seq} version={version} path={path_str!r} not yet visible in PolicyReleaseStore"
            )
        else:
            try:
                resolved_path = Path(eff_store.resolve(resolved_release, from_store=corrupt_force_store))
                v_t0 = time.perf_counter()
                if eff_verify:
                    pr.check_release_files(resolved_release, resolved_path)
                verify_s = time.perf_counter() - v_t0
                resolved_dir = resolved_path
                last_err = None
                break
            except pr.ReleaseIncomplete as exc:
                last_err = exc
            except BaseException as exc:  # noqa: BLE001
                last_err = exc
                break

        # While backing off on ReleaseIncomplete (async R2/S3 upload still finishing),
        # adopt a live direct/fanout session if it finished READY meanwhile.
        if eff_receiver is not None and not corrupt_force_store and fallback_reason != FALLBACK_DELTA_BASE_MISSING:
            live = _find_session_in_receiver(
                eff_receiver, release_key=release_key, seq=seq, version=version, path=path_str
            )
            if (
                live is not None
                and getattr(live, "state", None) == ws.SessionState.READY
                and getattr(live, "ready_dir", None) is not None
                and Path(live.ready_dir).is_dir()
            ):
                live_rel = getattr(live, "committed_release", None) or resolved_release
                live_path = Path(live.ready_dir)
                try:
                    v_t0 = time.perf_counter()
                    if eff_verify and live_rel is not None:
                        pr.check_release_files(live_rel, live_path)
                    v_s = time.perf_counter() - v_t0
                except BaseException:  # noqa: BLE001
                    _cleanup_corrupt_session(live, eff_store, live_rel)
                else:
                    source, wan_b, p2p_b, c_tot, c_res = _session_telemetry(live, live_path, live_rel)
                    rk = getattr(live, "release_key", None)
                    return _emit_and_return(
                        PreReadPullResult(
                            ready_dir=live_path,
                            seq=seq if seq is not None else (int(rk.seq) if rk is not None else None),
                            version=version if version is not None else (int(rk.version) if rk is not None else None),
                            path=path_str or (str(rk.path) if rk is not None else live_path.name),
                            weight_mode=weight_mode,
                            delivery_source=source,
                            used_fallback=False,
                            fallback_reason=None,
                            release=live_rel,
                            pool_zone=pool_zone,
                            engine_id=engine_id,
                            wan_bytes=wan_b,
                            p2p_bytes=p2p_b,
                            store_bytes=0,
                            chunks_total=c_tot,
                            chunks_resumed=c_res,
                            wait_s=wait_s,
                            verify_s=v_s,
                            fallback_s=time.perf_counter() - fallback_t0,
                            total_s=time.perf_counter() - t0,
                            late_joiner_grace_s=eff_grace_s,
                        )
                    )

        now = clock()
        if now >= retry_deadline:
            break
        delay = min(eff_retry_max_s, eff_retry_base_s * (2.0**attempt))
        delay = min(delay, max(0.0, retry_deadline - now))
        attempt += 1
        if delay > 0.0:
            sleep_fn(delay)

    fallback_s = time.perf_counter() - fallback_t0
    if resolved_dir is None:
        raise FabricPullError(
            f"direct weight stream fallback to PolicyReleaseStore failed "
            f"(fallback_reason={fallback_reason!r}): {last_err}",
            fallback_reason=fallback_reason,
            cause=last_err,
        ) from last_err

    store_bytes = (
        sum(int(v) for v in (resolved_release.files or {}).values())
        if resolved_release is not None and getattr(resolved_release, "files", None)
        else _dir_regular_bytes(resolved_dir)
    )
    return _emit_and_return(
        PreReadPullResult(
            ready_dir=resolved_dir,
            seq=seq if seq is not None else (int(resolved_release.seq) if resolved_release is not None else None),
            version=(
                version
                if version is not None
                else (int(resolved_release.version) if resolved_release is not None else None)
            ),
            path=path_str or (str(resolved_release.path) if resolved_release is not None else resolved_dir.name),
            weight_mode=weight_mode,
            delivery_source=DELIVERY_STORE_FALLBACK,
            used_fallback=True,
            fallback_reason=fallback_reason,
            release=resolved_release,
            pool_zone=pool_zone,
            engine_id=engine_id,
            wan_bytes=prior_wan,
            p2p_bytes=prior_p2p,
            store_bytes=store_bytes,
            chunks_total=prior_total_chunks,
            chunks_resumed=prior_resumed,
            wait_s=wait_s,
            verify_s=verify_s,
            fallback_s=fallback_s,
            total_s=time.perf_counter() - t0,
            late_joiner_grace_s=eff_grace_s,
        )
    )


__all__ = [
    "CAPABILITY_DISK_DELTA",
    "CAPABILITY_GPU_DELTA",
    "CAPABILITY_WEIGHT_HOOKS",
    "DEFAULT_ACK_WINDOW",
    "DEFAULT_CHUNK_BYTES",
    "DEFAULT_INCOMPLETE_RETRY_BASE_S",
    "DEFAULT_INCOMPLETE_RETRY_MAX_S",
    "DEFAULT_INCOMPLETE_RETRY_TIMEOUT_S",
    "DEFAULT_MAX_CHUNK_RETRIES",
    "DEFAULT_MAX_PARALLEL_STREAMS",
    "DEFAULT_POLL_INTERVAL_S",
    "DEFAULT_STREAM_CHUNK_TIMEOUT_S",
    "DEFAULT_STREAM_PUSH_TIMEOUT_S",
    "DEFAULT_STREAM_TIMEOUT_S",
    "DEFAULT_WAN_LATE_JOINER_GRACE_S",
    "DELIVERY_DIRECT_WAN",
    "DELIVERY_P2P_FANOUT",
    "DELIVERY_SOURCES",
    "DELIVERY_STORE_FALLBACK",
    "EVENT_POST_WRITE_PUSH",
    "EVENT_PRE_READ_PULL",
    "FALLBACK_CHANNEL_DOWN",
    "FALLBACK_CHUNK_CORRUPT",
    "FALLBACK_DELTA_BASE_MISSING",
    "FALLBACK_LATE_JOINER",
    "FALLBACK_REASONS",
    "FALLBACK_SEED_LOST",
    "FALLBACK_TIMEOUT",
    "FabricHookConfigError",
    "FabricHookError",
    "FabricPostWriteRuntime",
    "FabricPreReadRuntime",
    "FabricPullError",
    "HOOK_ENTRYPOINTS",
    "HOOK_SCHEMA",
    "MAX_PARALLEL_STREAMS",
    "POST_WRITE_HOOK_FLAG",
    "POST_WRITE_HOOK_PATH",
    "PRE_READ_HOOK_FLAG",
    "PRE_READ_HOOK_PATH",
    "PostWritePushResult",
    "PreReadPullResult",
    "REQUIRED_MILES_CAPABILITIES",
    "REQUIRED_MILES_CAPABILITIES_ALL",
    "REQUIRED_MILES_CAPABILITIES_BY_MODE",
    "REQUIRED_MILES_CAPABILITIES_DISK_DELTA",
    "REQUIRED_MILES_CAPABILITIES_GPU_DELTA",
    "REQUIRED_MILES_CAPABILITIES_FULL",
    "SUPPORTED_WEIGHT_MODES",
    "WEIGHT_MODE_DISK_DELTA",
    "WEIGHT_MODE_FULL",
    "WEIGHT_MODE_GPU_DELTA",
    "ZonePushResult",
    "build_combined_manifest_record",
    "commit_fabric_release_manifest",
    "configure_post_write_runtime",
    "configure_pre_read_runtime",
    "fabric_hooks_runtime",
    "get_post_write_runtime",
    "get_pre_read_runtime",
    "normalize_weight_mode",
    "plugin_descriptor",
    "post_write_fabric_push",
    "pre_read_fabric_pull",
    "required_miles_capabilities",
    "reset_lazy_post_write_runtime",
]
