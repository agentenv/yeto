"""Tiered local fast-recovery weight cache for :class:`~.engine_agent.EngineAgent`.

When an inference server exits unexpectedly (for example vLLM exit 137 or a
watchdog kill) while the engine host stays alive, restarting from local
``/dev/shm`` avoids slow disk reads or cross-network object-store downloads.
At the same time, writing multi-hundred-GiB checkpoints blindly into ``/dev/shm``
inside a container (for instance one started with ``--shm-size 64g``) causes
``ENOSPC``, NCCL/RCCL shared-memory crashes, or host OOM kills.

:class:`WeightFastCache` sits between :class:`~.engine_agent.EngineAgent` and
:class:`~.policy_release.PolicyReleaseStore` (opt-in via
``engine_agent.fast_cache``; disabled by default) and enforces three hard
guardrails before writing the first byte to ``/dev/shm``:

1. **Quota guardrail** (``max_shm_gib``): bytes staged under this agent's
   namespace plus the incoming release must not exceed ``max_shm_gib``.
2. **tmpfs free-space guardrail** (``min_shm_free_gib``): ``os.statvfs`` free
   space on ``shm_dir`` after staging must stay at or above
   ``min_shm_free_gib`` (leaving headroom for NCCL/RCCL and container IPC).
3. **Host available-memory guardrail** (``min_host_available_gib``): host
   ``MemAvailable`` from :func:`~.host_memory.node_memory` after staging must
   stay at or above ``min_host_available_gib``.

If any guardrail cannot be met (even after evicting unpinned, non-serving
entries), the cache never raises ``ENOSPC`` and leaves no partial files; it
emits a structured fallback event and seamlessly returns the local NVMe
``cache_dir`` path.

Directory layout under ``shm_dir`` is isolated by ``engine_id`` and
``store_key``::

    <shm_dir>/<engine_id>/<store_key>/
      r<seq>-v<version>/                 # exact release files (no extra files inside)
      r<seq>-v<version>.manifest.json    # sibling integrity manifest (sizes + sha256)
      r<seq>-v<version>.overlay/         # optional partial-overlay symlinks to base_dir

Placing the manifest next to the release directory keeps the release directory
byte-for-byte identical to the source directory so checkpoint loaders and
digest verifiers never see unexpected files.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
import time
import uuid
from collections.abc import Callable, Collection, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from .host_memory import node_memory, release_host_memory
from .parallel_hash import (
    ALGO_AUTO,
    ALGO_BLAKE3,
    ALGO_SHA256,
    ALGO_SHA256_PARALLEL,
    DEFAULT_CHUNK_BYTES as DEFAULT_HASH_CHUNK_BYTES,
    MIN_CHUNK_BYTES as MIN_HASH_CHUNK_BYTES,
    ParallelHasher,
    SUPPORTED_HASH_ALGOS,
    VALID_CONFIG_ALGOS,
    blake3_available,
    default_hash_algo,
    default_hash_workers,
    resolve_hash_algo,
)
from .policy_release import LORA, PolicyRelease, check_complete, check_release_files
from .release_overlay import is_partial_release

GIB = 1024 ** 3
MIB = 1024 ** 2
_COPY_CHUNK = 1 << 20

DEFAULT_SHM_DIR = "/dev/shm/yeto-weights"
DEFAULT_MAX_SHM_GIB = 48.0
DEFAULT_MIN_SHM_FREE_GIB = 8.0
DEFAULT_MIN_HOST_AVAILABLE_GIB = 64.0

MODE_AUTO = "auto"
MODE_SHM_ONLY_IF_FITS = "shm_only_if_fits"
MODE_NVME_PINNED = "nvme_pinned"
FAST_CACHE_MODES = (MODE_AUTO, MODE_SHM_ONLY_IF_FITS, MODE_NVME_PINNED)

TIER_SHM: Literal["shm"] = "shm"
TIER_NVME: Literal["nvme"] = "nvme"
TIER_STORE: Literal["store"] = "store"
TIER_MISS: Literal["miss"] = "miss"

MANIFEST_SCHEMA = "yeto.rl.weight-fast-cache/v1"
MANIFEST_SUFFIX = ".manifest.json"
OVERLAY_SUFFIX = ".overlay"
MERGED_SUFFIX = ".merged"
STAGING_PREFIX = ".staging."

STAGED_EVENT = "rl_engine_agent_fast_cache_staged"
VERIFIED_EVENT = "rl_engine_agent_fast_cache_verified"
FALLBACK_EVENT = "rl_engine_agent_fast_cache_fallback"
INVALID_EVENT = "rl_engine_agent_fast_cache_invalid"
EVICTED_EVENT = "rl_engine_agent_fast_cache_evicted"
CLEANUP_EVENT = "rl_engine_agent_fast_cache_cleanup"

FAST_CACHE_KEYS = frozenset({
    "enabled",
    "shm_dir",
    "max_shm_gib",
    "min_shm_free_gib",
    "min_host_available_gib",
    "mode",
    "verify_sha256",
    "hash_algo",
    "hash_chunk_bytes",
    "hash_workers",
})

_SAFE_SEGMENT = re.compile(r"[^A-Za-z0-9_.-]+")


def _safe_segment(value: str, label: str) -> str:
    text = str(value).strip()
    if not text or text in (".", ".."):
        raise ValueError(f"{label} must be a non-empty path segment, got {value!r}")
    cleaned = _SAFE_SEGMENT.sub("_", text).strip(".")
    if not cleaned:
        raise ValueError(f"{label} produced an empty path segment from {value!r}")
    return cleaned


@dataclass(frozen=True)
class FastCacheConfig:
    """Configuration for :class:`WeightFastCache` (``engine_agent.fast_cache``)."""

    enabled: bool = False
    shm_dir: Path = Path(DEFAULT_SHM_DIR)
    max_shm_gib: float = DEFAULT_MAX_SHM_GIB
    min_shm_free_gib: float = DEFAULT_MIN_SHM_FREE_GIB
    min_host_available_gib: float = DEFAULT_MIN_HOST_AVAILABLE_GIB
    mode: str = MODE_AUTO
    verify_sha256: bool = True
    hash_algo: str = ALGO_AUTO
    hash_chunk_bytes: int = DEFAULT_HASH_CHUNK_BYTES
    hash_workers: int | None = None

    @property
    def max_shm_bytes(self) -> int:
        return int(self.max_shm_gib * GIB)

    @property
    def min_shm_free_bytes(self) -> int:
        return int(self.min_shm_free_gib * GIB)

    @property
    def min_host_available_bytes(self) -> int:
        return int(self.min_host_available_gib * GIB)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "shm_dir": str(self.shm_dir),
            "max_shm_gib": self.max_shm_gib,
            "min_shm_free_gib": self.min_shm_free_gib,
            "min_host_available_gib": self.min_host_available_gib,
            "mode": self.mode,
            "verify_sha256": self.verify_sha256,
            "hash_algo": self.hash_algo,
            "hash_chunk_bytes": self.hash_chunk_bytes,
            "hash_workers": self.hash_workers,
        }


def parse_fast_cache_config(raw: Any, *, where: str = "engine_agent.fast_cache") -> FastCacheConfig | None:
    """Parse and validate ``engine_agent.fast_cache`` (None when unset)."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"{where} must be a mapping, got {type(raw).__name__}")
    unknown = sorted(set(raw) - FAST_CACHE_KEYS)
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown} (known: {sorted(FAST_CACHE_KEYS)})")

    enabled = raw.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError(f"{where}.enabled must be a boolean, got {enabled!r}")

    shm_dir_raw = raw.get("shm_dir", DEFAULT_SHM_DIR)
    if not isinstance(shm_dir_raw, (str, os.PathLike)) or not str(shm_dir_raw).strip():
        raise ValueError(f"{where}.shm_dir must be a non-empty path, got {shm_dir_raw!r}")
    shm_dir = Path(str(shm_dir_raw)).expanduser()

    def _nonneg_float(key: str, default: float) -> float:
        value = raw.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise ValueError(f"{where}.{key} must be a number >= 0, got {value!r}")
        return float(value)

    max_shm_gib = _nonneg_float("max_shm_gib", DEFAULT_MAX_SHM_GIB)
    min_shm_free_gib = _nonneg_float("min_shm_free_gib", DEFAULT_MIN_SHM_FREE_GIB)
    min_host_available_gib = _nonneg_float("min_host_available_gib", DEFAULT_MIN_HOST_AVAILABLE_GIB)

    mode = raw.get("mode", MODE_AUTO)
    if not isinstance(mode, str) or mode not in FAST_CACHE_MODES:
        raise ValueError(f"{where}.mode must be one of {list(FAST_CACHE_MODES)}, got {mode!r}")

    verify_sha256 = raw.get("verify_sha256", True)
    if not isinstance(verify_sha256, bool):
        raise ValueError(f"{where}.verify_sha256 must be a boolean, got {verify_sha256!r}")

    hash_algo = raw.get("hash_algo", ALGO_AUTO)
    if not isinstance(hash_algo, str) or hash_algo.strip().lower() not in VALID_CONFIG_ALGOS:
        raise ValueError(
            f"{where}.hash_algo must be one of {list(VALID_CONFIG_ALGOS)}, got {hash_algo!r}"
        )
    hash_algo = hash_algo.strip().lower()

    hash_chunk_bytes = raw.get("hash_chunk_bytes", DEFAULT_HASH_CHUNK_BYTES)
    if (
        isinstance(hash_chunk_bytes, bool)
        or not isinstance(hash_chunk_bytes, int)
        or hash_chunk_bytes < MIN_HASH_CHUNK_BYTES
    ):
        raise ValueError(
            f"{where}.hash_chunk_bytes must be an integer >= {MIN_HASH_CHUNK_BYTES}, got {hash_chunk_bytes!r}"
        )

    hash_workers_raw = raw.get("hash_workers", None)
    if hash_workers_raw is None:
        hash_workers: int | None = None
    elif isinstance(hash_workers_raw, bool) or not isinstance(hash_workers_raw, int) or hash_workers_raw < 1:
        raise ValueError(f"{where}.hash_workers must be a positive integer or null, got {hash_workers_raw!r}")
    else:
        hash_workers = int(hash_workers_raw)

    return FastCacheConfig(
        enabled=enabled,
        shm_dir=shm_dir,
        max_shm_gib=max_shm_gib,
        min_shm_free_gib=min_shm_free_gib,
        min_host_available_gib=min_host_available_gib,
        mode=mode,
        verify_sha256=verify_sha256,
        hash_algo=hash_algo,
        hash_chunk_bytes=int(hash_chunk_bytes),
        hash_workers=hash_workers,
    )


@dataclass(frozen=True)
class StageResult:
    """Outcome of staging a release into the tiered cache."""

    tier: Literal["shm", "nvme"]
    directory: Path
    bytes_staged: int = 0
    reason: str | None = None
    stage_s: float = 0.0
    digest_algo: str | None = None
    stage_gib_s: float = 0.0


@dataclass(frozen=True)
class CacheLookup:
    """Outcome of looking up a release for fast recovery or loading."""

    tier: Literal["shm", "nvme", "miss"]
    directory: Path | None
    invalid_reason: str | None = None
    verify_s: float = 0.0
    digest_algo: str | None = None
    verified_bytes: int = 0
    verify_gib_s: float = 0.0
    recovery_s: float = 0.0
    legacy_manifest: bool = False


def _existing_parent(path: Path) -> Path:
    cur = path
    while not cur.exists():
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    return cur


def _dir_real_bytes(directory: Path) -> int:
    """Total bytes of regular non-symlink files under ``directory``."""
    if not directory.is_dir():
        return 0
    total = 0
    for root, _dirs, files in os.walk(directory, followlinks=False):
        root_path = Path(root)
        for name in files:
            entry = root_path / name
            try:
                if entry.is_symlink():
                    continue
                total += entry.stat().st_size
            except OSError:
                continue
    return total


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_COPY_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_file_with_sha256(source: Path, dest: Path) -> tuple[int, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    size = 0
    with source.open("rb") as reader, dest.open("wb") as writer:
        while chunk := reader.read(_COPY_CHUNK):
            digest.update(chunk)
            writer.write(chunk)
            size += len(chunk)
    return size, digest.hexdigest()


_ORIG_COPY_FILE_WITH_SHA256 = _copy_file_with_sha256


class WeightFastCache:
    """Guardrailed ``/dev/shm`` + local NVMe fast-recovery weight cache.

    ``statvfs`` and ``meminfo`` are injectable so CPU unit tests can exercise
    exact container tmpfs limits (e.g. 64 GiB ``/dev/shm`` with a 207 GB K3.1
    release) and host ``MemAvailable`` pressure deterministically.
    """

    def __init__(
        self,
        config: FastCacheConfig,
        *,
        engine_id: str,
        store_key: str,
        emit: Callable[..., None] | None = None,
        statvfs: Callable[[Path], Any] = os.statvfs,
        meminfo: Callable[[], Mapping[str, int]] = node_memory,
        release_memory: Callable[[], Any] = release_host_memory,
        clock: Callable[[], float] = time.monotonic,
        timer: Callable[[], float] = time.perf_counter,
        wall: Callable[[], float] = time.time,
        blake3_hasher: Callable[[bytes | bytearray | memoryview], str] | None = None,
    ) -> None:
        self.config = config
        self.engine_id = _safe_segment(engine_id, "engine_id")
        self.store_key = _safe_segment(store_key, "store_key")
        self._emit_fn = emit
        self._statvfs = statvfs
        self._meminfo = meminfo
        self._release_memory = release_memory
        self.clock = clock
        self.timer = timer
        self.wall = wall
        self._blake3_hasher = blake3_hasher

        self._digest_algo = resolve_hash_algo(
            config.hash_algo,
            allow_fallback=True,
            blake3_hasher=blake3_hasher,
        )
        self._hasher = ParallelHasher(
            algo=self._digest_algo,
            chunk_bytes=config.hash_chunk_bytes,
            workers=config.hash_workers,
            allow_fallback=True,
            blake3_hasher=blake3_hasher,
        )

        self.engine_root = self.config.shm_dir / self.engine_id
        self.namespace_dir = self.engine_root / self.store_key

        self._lock = threading.RLock()
        self._pins: dict[str, int] = {}  # release.path -> pin count
        self._last_used: dict[str, float] = {}  # release.path -> monotonic timestamp
        self._nvme_dirs: dict[str, Path] = {}  # release.path -> last known NVMe path
        self.serving: str | None = None

        self._hits_shm = 0
        self._hits_nvme = 0
        self._fallbacks = 0
        self._invalidations = 0
        self._evictions = 0
        self._last_verify_algo: str | None = None
        self._last_verify_s: float = 0.0
        self._last_verify_gib_s: float = 0.0
        self._last_recovery_s: float = 0.0

    @property
    def digest_algo(self) -> str:
        """Resolved digest algorithm used when staging new ``/dev/shm`` entries."""
        return self._digest_algo

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled)

    def _emit(self, event: str, **fields: Any) -> None:
        if self._emit_fn is not None:
            self._emit_fn(event, engine_id=self.engine_id, **fields)

    def entry_dir(self, release_path: str) -> Path:
        return self.namespace_dir / _safe_segment(release_path, "release.path")

    def manifest_path(self, release_path: str) -> Path:
        return self.namespace_dir / f"{_safe_segment(release_path, 'release.path')}{MANIFEST_SUFFIX}"

    def _overlay_dir(self, release_path: str) -> Path:
        return self.namespace_dir / f"{_safe_segment(release_path, 'release.path')}{OVERLAY_SUFFIX}"

    def _merged_dir(self, release_path: str) -> Path:
        return self.namespace_dir / f"{_safe_segment(release_path, 'release.path')}{MERGED_SUFFIX}"

    # ------------------------------------------------------------------ pins
    @contextmanager
    def pinned(self, release: PolicyRelease) -> Iterator[None]:
        """Prevent eviction or pruning of ``release`` while an engine op reads it."""
        name = str(release.path)
        with self._lock:
            self._pins[name] = self._pins.get(name, 0) + 1
            self._last_used[name] = self.clock()
        try:
            yield
        finally:
            with self._lock:
                count = self._pins.get(name, 0) - 1
                if count <= 0:
                    self._pins.pop(name, None)
                else:
                    self._pins[name] = count

    def is_pinned(self, release_path: str) -> bool:
        with self._lock:
            return self._pins.get(str(release_path), 0) > 0

    def register_nvme(self, release: PolicyRelease, directory: Path) -> None:
        with self._lock:
            self._nvme_dirs[str(release.path)] = Path(directory)

    def nvme_dir_of(self, release: PolicyRelease) -> Path | None:
        with self._lock:
            return self._nvme_dirs.get(str(release.path))

    # ------------------------------------------------------------------ metrics / guardrails
    def shm_used_bytes(self) -> int:
        """Bytes currently occupied by regular files in this instance's shm namespace."""
        return _dir_real_bytes(self.namespace_dir)

    def _shm_free_bytes(self) -> int | None:
        probe = _existing_parent(self.namespace_dir)
        try:
            st = self._statvfs(probe)
            return int(st.f_bavail) * int(st.f_frsize)
        except OSError:
            return None

    def _host_available_bytes(self) -> int | None:
        try:
            info = self._meminfo()
        except Exception:  # noqa: BLE001 - guardrail fails closed when unreadable
            return None
        if not isinstance(info, Mapping) or "MemAvailable" not in info:
            return None
        try:
            return int(info["MemAvailable"]) * MIB
        except (TypeError, ValueError):
            return None

    def _cached_names(self) -> list[str]:
        """Release names currently stored in ``namespace_dir``, LRU first."""
        if not self.namespace_dir.is_dir():
            return []
        names: list[str] = []
        for child in self.namespace_dir.iterdir():
            if not child.is_dir():
                continue
            name = child.name
            if name.startswith(".") or name.endswith(OVERLAY_SUFFIX) or name.endswith(MERGED_SUFFIX):
                continue
            names.append(name)
        with self._lock:
            return sorted(names, key=lambda n: (self._last_used.get(n, 0.0), n))

    def _remove_entry(self, release_path: str) -> int:
        """Remove one release directory plus its manifest and derived overlay/merged dirs.

        Returns approximate regular-file bytes freed.
        """
        freed = 0
        for path in (
            self.entry_dir(release_path),
            self._overlay_dir(release_path),
            self._merged_dir(release_path),
        ):
            if path.is_dir():
                freed += _dir_real_bytes(path)
                shutil.rmtree(path, ignore_errors=True)
        manifest = self.manifest_path(release_path)
        if manifest.exists():
            try:
                freed += manifest.stat().st_size
            except OSError:
                pass
            manifest.unlink(missing_ok=True)
        with self._lock:
            self._last_used.pop(release_path, None)
        return freed

    def _evict_entries(
        self,
        *,
        exclude: Collection[str],
        include_serving: bool,
        target_free_bytes: int | None,
        reason: str,
    ) -> tuple[list[str], int]:
        """Evict unpinned entries in LRU order; returns ``(evicted_names, freed_bytes)``."""
        protected = set(exclude)
        if not include_serving and self.serving:
            protected.add(self.serving)
        evicted: list[str] = []
        freed = 0
        for name in self._cached_names():
            if name in protected or self.is_pinned(name):
                continue
            freed += self._remove_entry(name)
            evicted.append(name)
            if target_free_bytes is not None and freed >= target_free_bytes:
                break
        if evicted:
            with self._lock:
                self._evictions += len(evicted)
            self._release_memory()
            self._emit(
                EVICTED_EVENT,
                reason=reason,
                evicted=evicted,
                freed_bytes=freed,
                freed_gib=round(freed / GIB, 3),
            )
        return evicted, freed

    def _estimate_target_bytes(
        self,
        release: PolicyRelease,
        source_dir: Path,
        *,
        base_dir: Path | None = None,
    ) -> int:
        """Bytes that staging ``source_dir`` into ``/dev/shm`` will consume.

        Regular non-symlink files in ``source_dir`` are counted (symlinks to a
        read-only ``base_dir`` are preserved as symlinks and take negligible
        tmpfs space). When ``release.files`` declares a larger size than files
        currently visible, the larger value is used so tests and full releases
        cannot under-estimate. For LoRA releases that ``PortReleaseLoader``
        merges into ``<dir>.merged``, ``base_dir``'s size is included so the
        merged checkpoint cannot overflow ``/dev/shm``.
        """
        disk_bytes = _dir_real_bytes(source_dir)
        declared = sum(int(v) for v in (release.files or {}).values()) if release.files else 0
        # For partial releases where source_dir may contain symlinks to base_dir,
        # disk_bytes only counts regular hot files; if source_dir has no symlinks
        # and release.files is populated, max(disk_bytes, declared) is safe.
        has_symlinks = any(p.is_symlink() for p in source_dir.rglob("*")) if source_dir.is_dir() else False
        needed = disk_bytes if has_symlinks else max(disk_bytes, declared)
        if release.weights == LORA and base_dir is not None and Path(base_dir).is_dir():
            needed += _dir_real_bytes(Path(base_dir))
        return needed

    def _guardrail_violation(
        self,
        needed_bytes: int,
        *,
        replacing_bytes: int = 0,
    ) -> tuple[str, dict[str, Any]] | None:
        """Check all three hard guardrails; returns ``(reason, details)`` or None."""
        net_bytes = max(0, needed_bytes - replacing_bytes)
        used = self.shm_used_bytes()
        max_shm = self.config.max_shm_bytes
        if needed_bytes > max_shm or (used - replacing_bytes) + needed_bytes > max_shm:
            return (
                "exceeds_max_shm_gib",
                {
                    "needed_gib": round(needed_bytes / GIB, 3),
                    "used_gib": round(used / GIB, 3),
                    "max_shm_gib": self.config.max_shm_gib,
                },
            )

        shm_free = self._shm_free_bytes()
        if shm_free is None:
            return ("shm_statvfs_unavailable", {"shm_dir": str(self.config.shm_dir)})
        if shm_free - net_bytes < self.config.min_shm_free_bytes:
            return (
                "insufficient_shm_free",
                {
                    "needed_gib": round(needed_bytes / GIB, 3),
                    "shm_free_gib": round(shm_free / GIB, 3),
                    "min_shm_free_gib": self.config.min_shm_free_gib,
                },
            )

        min_host = self.config.min_host_available_bytes
        if min_host > 0:
            host_avail = self._host_available_bytes()
            if host_avail is None:
                return (
                    "host_memory_unknown",
                    {"min_host_available_gib": self.config.min_host_available_gib},
                )
            if host_avail - net_bytes < min_host:
                return (
                    "insufficient_host_memory",
                    {
                        "needed_gib": round(needed_bytes / GIB, 3),
                        "host_available_gib": round(host_avail / GIB, 3),
                        "min_host_available_gib": self.config.min_host_available_gib,
                    },
                )
        return None

    def check_memory_pressure(
        self,
        *,
        serving: str | None = None,
        pinned: Collection[str] = (),
    ) -> list[str]:
        """Proactively evict ``/dev/shm`` entries when host ``MemAvailable`` drops
        below ``min_host_available_gib``.

        Evicts non-serving unpinned entries first; if ``MemAvailable`` is still
        below the threshold, evicts unpinned serving entries too (they remain
        recoverable from local NVMe). Pinned entries are never touched.
        """
        if not self.enabled or self.config.mode == MODE_NVME_PINNED:
            return []
        min_host = self.config.min_host_available_bytes
        if min_host <= 0:
            return []
        with self._lock:
            if serving is not None:
                self.serving = serving
            host_avail = self._host_available_bytes()
            if host_avail is None or host_avail >= min_host:
                return []
            deficit = min_host - host_avail
            evicted, _freed = self._evict_entries(
                exclude=pinned,
                include_serving=False,
                target_free_bytes=deficit,
                reason="host_memory_pressure",
            )
            host_after = self._host_available_bytes()
            if host_after is not None and host_after < min_host:
                more, _more_freed = self._evict_entries(
                    exclude=pinned,
                    include_serving=True,
                    target_free_bytes=min_host - host_after,
                    reason="host_memory_pressure_critical",
                )
                evicted.extend(more)
            return evicted

    # ------------------------------------------------------------------ stage
    def stage(
        self,
        release: PolicyRelease,
        source_dir: Path,
        *,
        serving: str | None = None,
        base_dir: Path | None = None,
    ) -> StageResult:
        """Stage a verified release into ``/dev/shm`` when guardrails allow, or
        fall back cleanly to ``source_dir`` on local NVMe."""
        source = Path(source_dir)
        self.register_nvme(release, source)
        if not self.enabled:
            return StageResult(tier=TIER_NVME, directory=source, reason="disabled")
        if self.config.mode == MODE_NVME_PINNED:
            return StageResult(tier=TIER_NVME, directory=source, reason="mode_nvme_pinned")
        if not source.is_dir():
            return StageResult(tier=TIER_NVME, directory=source, reason="source_missing")

        began = self.timer()
        with self._lock:
            if serving is not None:
                self.serving = serving
            # Already staged and valid?
            existing_info = self._check_shm_entry_locked(release)
            if existing_info[0] is not None:
                self._last_used[release.path] = self.clock()
                return StageResult(
                    tier=TIER_SHM,
                    directory=existing_info[0],
                    bytes_staged=0,
                    stage_s=round(self.timer() - began, 3),
                    digest_algo=existing_info[2],
                )

            needed_bytes = self._estimate_target_bytes(release, source, base_dir=base_dir)
            existing_dir = self.entry_dir(release.path)
            replacing_bytes = _dir_real_bytes(existing_dir) if existing_dir.is_dir() else 0

            violation = self._guardrail_violation(needed_bytes, replacing_bytes=replacing_bytes)
            if violation is not None and needed_bytes <= self.config.max_shm_bytes:
                # Try evicting non-serving unpinned older entries to make room.
                self._evict_entries(
                    exclude=(release.path,),
                    include_serving=False,
                    target_free_bytes=needed_bytes,
                    reason="make_room_for_stage",
                )
                violation = self._guardrail_violation(needed_bytes, replacing_bytes=replacing_bytes)

            if violation is not None:
                reason, details = violation
                self._fallbacks += 1
                self._emit(
                    FALLBACK_EVENT,
                    seq=int(release.seq),
                    version=int(release.version),
                    path=release.path,
                    reason=reason,
                    partial=is_partial_release(release.manifest),
                    **details,
                )
                return StageResult(
                    tier=TIER_NVME,
                    directory=source,
                    bytes_staged=0,
                    reason=reason,
                    stage_s=round(self.timer() - began, 3),
                )

            # All three guardrails passed: atomically stage into /dev/shm.
            try:
                staged_dir, staged_bytes, used_algo = self._atomic_stage_locked(release, source)
            except OSError as error:
                self._fallbacks += 1
                self._emit(
                    FALLBACK_EVENT,
                    seq=int(release.seq),
                    version=int(release.version),
                    path=release.path,
                    reason="os_error",
                    error=f"{type(error).__name__}: {error}"[:300],
                )
                return StageResult(
                    tier=TIER_NVME,
                    directory=source,
                    bytes_staged=0,
                    reason="os_error",
                    stage_s=round(self.timer() - began, 3),
                )

            raw_elapsed = max(self.timer() - began, 1e-9)
            elapsed = round(raw_elapsed, 3)
            stage_gib_s = round((staged_bytes / GIB) / raw_elapsed, 3) if staged_bytes > 0 else 0.0
            self._last_used[release.path] = self.clock()
            self._emit(
                STAGED_EVENT,
                seq=int(release.seq),
                version=int(release.version),
                path=release.path,
                tier=TIER_SHM,
                bytes=staged_bytes,
                gib=round(staged_bytes / GIB, 3),
                stage_s=elapsed,
                stage_gib_s=stage_gib_s,
                digest_algo=used_algo,
                chunk_bytes=self.config.hash_chunk_bytes,
                hash_workers=self._hasher.workers,
                partial=is_partial_release(release.manifest),
            )
            return StageResult(
                tier=TIER_SHM,
                directory=staged_dir,
                bytes_staged=staged_bytes,
                stage_s=elapsed,
                digest_algo=used_algo,
                stage_gib_s=stage_gib_s,
            )

    def _atomic_stage_locked(self, release: PolicyRelease, source: Path) -> tuple[Path, int, str]:
        """Copy regular files and preserve symlinks into a temporary staging dir,
        atomically publish into place, and write the sibling integrity manifest."""
        self.namespace_dir.mkdir(parents=True, exist_ok=True)
        nonce = f"{os.getpid()}.{uuid.uuid4().hex[:8]}"
        safe_name = _safe_segment(release.path, "release.path")
        staging_dir = self.namespace_dir / f"{STAGING_PREFIX}{safe_name}.{nonce}"
        manifest_tmp = self.namespace_dir / f"{STAGING_PREFIX}{safe_name}.{nonce}{MANIFEST_SUFFIX}"
        final_dir = self.entry_dir(release.path)
        final_manifest = self.manifest_path(release.path)

        files_meta: dict[str, dict[str, Any]] = {}
        symlinks_meta: dict[str, str] = {}
        total_bytes = 0
        old_backup: Path | None = None
        use_legacy_copy_hook = _copy_file_with_sha256 is not _ORIG_COPY_FILE_WITH_SHA256
        used_algo = ALGO_SHA256 if use_legacy_copy_hook else self._digest_algo
        recorded_digests = release.file_sha256 or {}
        try:
            staging_dir.mkdir(parents=True, exist_ok=False)
            entries = sorted(source.rglob("*"), key=lambda p: p.relative_to(source).as_posix())
            for item in entries:
                rel = item.relative_to(source).as_posix()
                dest = staging_dir / rel
                if item.is_symlink():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    target = os.readlink(item)
                    os.symlink(target, dest)
                    symlinks_meta[rel] = target
                elif item.is_dir():
                    dest.mkdir(parents=True, exist_ok=True)
                elif item.is_file():
                    if use_legacy_copy_hook:
                        size, digest = _copy_file_with_sha256(item, dest)
                        entry: dict[str, Any] = {"size": size, "sha256": digest, "digest": digest}
                    else:
                        size, res = self._hasher.copy_and_hash_file(item, dest)
                        used_algo = res.algo
                        if res.algo == ALGO_SHA256:
                            entry = {"size": size, "sha256": res.digest, "digest": res.digest}
                        else:
                            entry = {"size": size, "digest": res.digest}
                            if rel in recorded_digests:
                                entry["release_sha256"] = recorded_digests[rel]
                    files_meta[rel] = entry
                    total_bytes += size

            manifest_doc = {
                "schema": MANIFEST_SCHEMA,
                "digest_algo": used_algo,
                "chunk_bytes": self.config.hash_chunk_bytes,
                "engine_id": self.engine_id,
                "store_key": self.store_key,
                "seq": int(release.seq),
                "version": int(release.version),
                "path": release.path,
                "policy_hash": release.policy_hash,
                "partial": is_partial_release(release.manifest),
                "total_bytes": total_bytes,
                "staged_at": round(self.wall(), 3),
                "files": files_meta,
                "symlinks": symlinks_meta,
            }
            manifest_tmp.write_text(json.dumps(manifest_doc, indent=1, sort_keys=True), encoding="utf-8")

            # Atomically replace final_dir (moving any previous directory aside first).
            if final_dir.exists():
                old_backup = self.namespace_dir / f".old.{safe_name}.{nonce}"
                final_dir.rename(old_backup)
            staging_dir.rename(final_dir)
            manifest_tmp.replace(final_manifest)
            if old_backup is not None:
                shutil.rmtree(old_backup, ignore_errors=True)
                old_backup = None
            return final_dir, total_bytes, used_algo
        except BaseException:
            shutil.rmtree(staging_dir, ignore_errors=True)
            manifest_tmp.unlink(missing_ok=True)
            if old_backup is not None and old_backup.exists() and not final_dir.exists():
                try:
                    old_backup.rename(final_dir)
                except OSError:
                    shutil.rmtree(old_backup, ignore_errors=True)
            raise

    # ------------------------------------------------------------------ lookup / verify
    def lookup(self, release: PolicyRelease, *, nvme_dir: Path | None = None) -> CacheLookup:
        """Look up ``release`` in ``/dev/shm`` first, then local NVMe.

        A corrupted ``/dev/shm`` entry is immediately removed and reported via
        :data:`INVALID_EVENT` before falling back to local NVMe (or ``miss`` so
        the caller re-fetches from the object store).
        """
        began = self.timer()
        invalid_reason: str | None = None
        with self._lock:
            candidate_nvme = Path(nvme_dir) if nvme_dir is not None else self._nvme_dirs.get(str(release.path))
            if nvme_dir is not None:
                self._nvme_dirs[str(release.path)] = Path(nvme_dir)

            if self.enabled and self.config.mode != MODE_NVME_PINNED:
                verified, reason, algo, verified_bytes, legacy_manifest = self._check_shm_entry_locked(release)
                if verified is not None:
                    raw_elapsed = max(self.timer() - began, 1e-9)
                    verify_s = round(raw_elapsed, 6)
                    verify_gib_s = round((verified_bytes / GIB) / raw_elapsed, 3) if verified_bytes > 0 else 0.0
                    self._last_used[release.path] = self.clock()
                    self._hits_shm += 1
                    self._last_verify_algo = algo
                    self._last_verify_s = verify_s
                    self._last_verify_gib_s = verify_gib_s
                    self._last_recovery_s = verify_s
                    self._emit(
                        VERIFIED_EVENT,
                        seq=int(release.seq),
                        version=int(release.version),
                        path=release.path,
                        tier=TIER_SHM,
                        fast_cache_hit=TIER_SHM,
                        digest_algo=algo,
                        bytes=verified_bytes,
                        verify_s=verify_s,
                        verify_gib_s=verify_gib_s,
                        recovery_s=verify_s,
                        legacy_manifest=legacy_manifest,
                    )
                    return CacheLookup(
                        tier=TIER_SHM,
                        directory=verified,
                        verify_s=verify_s,
                        digest_algo=algo,
                        verified_bytes=verified_bytes,
                        verify_gib_s=verify_gib_s,
                        recovery_s=verify_s,
                        legacy_manifest=legacy_manifest,
                    )
                if reason is not None:
                    invalid_reason = reason

        if candidate_nvme is not None and candidate_nvme.is_dir():
            nvme_began = self.timer()
            if self._verify_nvme(release, candidate_nvme):
                nvme_bytes = _dir_real_bytes(candidate_nvme)
                nvme_elapsed = max(self.timer() - nvme_began, 1e-9)
                total_elapsed = max(self.timer() - began, 1e-9)
                verify_s = round(total_elapsed, 6)
                verify_gib_s = round((nvme_bytes / GIB) / nvme_elapsed, 3) if nvme_bytes > 0 else 0.0
                with self._lock:
                    self._hits_nvme += 1
                    self._last_verify_algo = ALGO_SHA256
                    self._last_verify_s = verify_s
                    self._last_verify_gib_s = verify_gib_s
                    self._last_recovery_s = verify_s
                self._emit(
                    VERIFIED_EVENT,
                    seq=int(release.seq),
                    version=int(release.version),
                    path=release.path,
                    tier=TIER_NVME,
                    fast_cache_hit=TIER_NVME,
                    digest_algo=ALGO_SHA256,
                    bytes=nvme_bytes,
                    verify_s=verify_s,
                    verify_gib_s=verify_gib_s,
                    recovery_s=verify_s,
                    invalid_reason=invalid_reason,
                )
                return CacheLookup(
                    tier=TIER_NVME,
                    directory=candidate_nvme,
                    invalid_reason=invalid_reason,
                    verify_s=verify_s,
                    digest_algo=ALGO_SHA256,
                    verified_bytes=nvme_bytes,
                    verify_gib_s=verify_gib_s,
                    recovery_s=verify_s,
                )
        total_elapsed = round(max(self.timer() - began, 0.0), 6)
        return CacheLookup(
            tier=TIER_MISS,
            directory=None,
            invalid_reason=invalid_reason,
            verify_s=total_elapsed,
            recovery_s=total_elapsed,
        )

    def _verify_shm_locked(self, release: PolicyRelease) -> Path | None:
        verified, _reason, _algo, _nbytes, _legacy = self._check_shm_entry_locked(release)
        return verified

    def _check_shm_entry_locked(
        self,
        release: PolicyRelease,
    ) -> tuple[Path | None, str | None, str | None, int, bool]:
        """Validate a ``/dev/shm`` entry.

        Returns ``(dir, reason, digest_algo, verified_bytes, legacy_manifest)``:
        ``(dir, None, algo, bytes, legacy)`` on hit, ``(None, None, None, 0, False)``
        on clean miss, or ``(None, reason, algo, bytes, legacy)`` after removing a
        corrupted entry.
        """
        target = self.entry_dir(release.path)
        manifest_file = self.manifest_path(release.path)
        if not target.exists() and not manifest_file.exists():
            return None, None, None, 0, False

        check_began = self.timer()
        manifest_algo: str | None = None
        verified_bytes = 0
        legacy_manifest = False

        def _invalidate(reason: str, *, file_name: str | None = None) -> tuple[None, str, str | None, int, bool]:
            raw_elapsed = max(self.timer() - check_began, 1e-9)
            verify_s = round(raw_elapsed, 6)
            verify_gib_s = round((verified_bytes / GIB) / raw_elapsed, 3) if verified_bytes > 0 else 0.0
            self._remove_entry(release.path)
            self._invalidations += 1
            self._emit(
                INVALID_EVENT,
                seq=int(release.seq),
                version=int(release.version),
                path=release.path,
                reason=reason,
                file=file_name,
                digest_algo=manifest_algo,
                verify_s=verify_s,
                verify_gib_s=verify_gib_s,
            )
            return None, reason, manifest_algo, verified_bytes, legacy_manifest

        if not target.is_dir():
            return _invalidate("missing_directory")
        if not manifest_file.is_file():
            return _invalidate("missing_manifest")
        try:
            doc = json.loads(manifest_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return _invalidate("corrupt_manifest")
        if not isinstance(doc, Mapping) or doc.get("schema") != MANIFEST_SCHEMA:
            return _invalidate("manifest_schema_mismatch")
        if (
            doc.get("engine_id") != self.engine_id
            or doc.get("store_key") != self.store_key
            or doc.get("seq") != int(release.seq)
            or doc.get("version") != int(release.version)
            or doc.get("path") != release.path
            or doc.get("policy_hash") != release.policy_hash
        ):
            return _invalidate("manifest_identity_mismatch")

        raw_algo = doc.get("digest_algo")
        if raw_algo is None:
            # Backward compatibility: legacy yeto.rl.weight-fast-cache/v1 manifests omit
            # digest_algo and store single-file SHA-256 digests under files[rel]["sha256"].
            legacy_manifest = True
            manifest_algo = ALGO_SHA256
            manifest_chunk_bytes = DEFAULT_HASH_CHUNK_BYTES
        else:
            if not isinstance(raw_algo, str) or raw_algo not in SUPPORTED_HASH_ALGOS:
                return _invalidate("unsupported_digest_algo")
            manifest_algo = raw_algo
            raw_chunk = doc.get("chunk_bytes", DEFAULT_HASH_CHUNK_BYTES)
            if isinstance(raw_chunk, bool) or not isinstance(raw_chunk, int) or raw_chunk < MIN_HASH_CHUNK_BYTES:
                return _invalidate("manifest_structure_invalid")
            manifest_chunk_bytes = int(raw_chunk)
            if manifest_algo == ALGO_BLAKE3 and self._blake3_hasher is None and not blake3_available():
                return _invalidate("unsupported_digest_algo")

        files = doc.get("files")
        symlinks = doc.get("symlinks")
        if not isinstance(files, Mapping) or not isinstance(symlinks, Mapping):
            return _invalidate("manifest_structure_invalid")

        # Verify every regular file recorded in the manifest.
        recorded_sizes = release.files or {}
        recorded_digests = release.file_sha256 or {}
        for rel, meta in files.items():
            if not isinstance(meta, Mapping):
                return _invalidate("manifest_file_entry_invalid", file_name=str(rel))
            fpath = target / str(rel)
            if fpath.is_symlink() or not fpath.is_file():
                return _invalidate("missing_file", file_name=str(rel))
            try:
                actual_size = fpath.stat().st_size
            except OSError:
                return _invalidate("stat_failed", file_name=str(rel))
            expected_size = meta.get("size")
            if expected_size is None or actual_size != int(expected_size):
                return _invalidate("size_mismatch", file_name=str(rel))
            if rel in recorded_sizes and actual_size != int(recorded_sizes[rel]):
                return _invalidate("release_size_mismatch", file_name=str(rel))
            if self.config.verify_sha256:
                if manifest_algo == ALGO_SHA256:
                    expected_digest = meta.get("sha256") if meta.get("sha256") is not None else meta.get("digest")
                    if not isinstance(expected_digest, str):
                        return _invalidate("sha256_mismatch", file_name=str(rel))
                    try:
                        ok, res = self._hasher.verify_file(
                            fpath,
                            expected_digest,
                            algo=ALGO_SHA256,
                            chunk_bytes=manifest_chunk_bytes,
                        )
                    except OSError:
                        return _invalidate("read_failed", file_name=str(rel))
                    verified_bytes += res.size_bytes
                    if not ok:
                        return _invalidate("sha256_mismatch", file_name=str(rel))
                    if rel in recorded_digests and res.digest != recorded_digests[rel]:
                        return _invalidate("release_sha256_mismatch", file_name=str(rel))
                else:
                    expected_digest = meta.get("digest")
                    if not isinstance(expected_digest, str) or not expected_digest:
                        return _invalidate("digest_mismatch", file_name=str(rel))
                    try:
                        ok, res = self._hasher.verify_file(
                            fpath,
                            expected_digest,
                            algo=manifest_algo,
                            chunk_bytes=manifest_chunk_bytes,
                        )
                    except OSError:
                        return _invalidate("read_failed", file_name=str(rel))
                    except ValueError:
                        return _invalidate("unsupported_digest_algo", file_name=str(rel))
                    verified_bytes += res.size_bytes
                    if not ok:
                        return _invalidate("digest_mismatch", file_name=str(rel))
                    if rel in recorded_digests:
                        recorded_meta_sha = meta.get("release_sha256")
                        if recorded_meta_sha is not None and recorded_meta_sha != recorded_digests[rel]:
                            return _invalidate("release_sha256_mismatch", file_name=str(rel))
            else:
                verified_bytes += actual_size

        # Verify every symlink recorded in the manifest still points at a live target.
        for rel, expected_link in symlinks.items():
            lpath = target / str(rel)
            if not lpath.is_symlink():
                return _invalidate("missing_symlink", file_name=str(rel))
            try:
                if os.readlink(lpath) != str(expected_link) or not lpath.exists():
                    return _invalidate("broken_symlink", file_name=str(rel))
            except OSError:
                return _invalidate("broken_symlink", file_name=str(rel))

        # Verify every file declared by the release record is present with exact size.
        for rel, expected_size in recorded_sizes.items():
            fpath = target / str(rel)
            if not fpath.is_file():
                return _invalidate("release_file_missing", file_name=str(rel))
            try:
                if fpath.stat().st_size != int(expected_size):
                    return _invalidate("release_file_size_mismatch", file_name=str(rel))
            except OSError:
                return _invalidate("release_file_stat_failed", file_name=str(rel))

        return target, None, manifest_algo, verified_bytes, legacy_manifest

    @staticmethod
    def _verify_nvme(release: PolicyRelease, directory: Path) -> bool:
        try:
            check_complete(release, directory)
            check_release_files(release, directory)
        except Exception:  # noqa: BLE001 - corrupt NVMe copy falls through to store re-fetch
            return False
        return True

    # ------------------------------------------------------------------ prune / cleanup
    def prune_except(
        self,
        keep_paths: Collection[str] = (),
        *,
        pinned: Collection[str] = (),
    ) -> list[str]:
        """Remove unpinned ``/dev/shm`` entries outside ``keep_paths`` plus any
        stray staging artifacts."""
        if not self.enabled or not self.namespace_dir.is_dir():
            return []
        keep = {str(p) for p in keep_paths} | {str(p) for p in pinned}
        removed: list[str] = []
        with self._lock:
            # Clean any leftover staging files/directories from interrupted copies.
            for child in list(self.namespace_dir.iterdir()):
                if child.name.startswith(STAGING_PREFIX) or child.name.startswith(".old."):
                    if child.is_dir():
                        shutil.rmtree(child, ignore_errors=True)
                    else:
                        child.unlink(missing_ok=True)
            for name in self._cached_names():
                if name in keep or self.is_pinned(name):
                    continue
                self._remove_entry(name)
                removed.append(name)
            # Clean orphan manifests / overlays / merged dirs whose base was dropped.
            for child in list(self.namespace_dir.iterdir()):
                for suffix in (MANIFEST_SUFFIX, OVERLAY_SUFFIX, MERGED_SUFFIX):
                    if child.name.endswith(suffix):
                        stem = child.name[:-len(suffix)]
                        if stem not in keep and not self.is_pinned(stem):
                            if child.is_dir():
                                shutil.rmtree(child, ignore_errors=True)
                            else:
                                child.unlink(missing_ok=True)
        if removed:
            self._release_memory()
        return removed

    def cleanup(self) -> int:
        """Delete this engine instance's ``/dev/shm`` namespace directory on exit
        and return freed memory pages to the OS. Safe to call multiple times."""
        self._hasher.shutdown_pool()
        if not self.enabled:
            return 0
        freed = 0
        with self._lock:
            if self.engine_root.exists():
                freed = _dir_real_bytes(self.engine_root)
                shutil.rmtree(self.engine_root, ignore_errors=True)
            self._last_used.clear()
            self._pins.clear()
        if freed > 0:
            self._release_memory()
        self._emit(CLEANUP_EVENT, shm_root=str(self.engine_root), freed_bytes=freed, freed_gib=round(freed / GIB, 3))
        return freed

    def status(self) -> dict[str, Any]:
        """Snapshot of fast-cache state for ``GET /agent/state``."""
        with self._lock:
            used = self.shm_used_bytes() if self.enabled else 0
            return {
                "enabled": self.enabled,
                "mode": self.config.mode,
                "shm_dir": str(self.namespace_dir),
                "used_bytes": used,
                "used_gib": round(used / GIB, 3),
                "max_shm_gib": self.config.max_shm_gib,
                "min_shm_free_gib": self.config.min_shm_free_gib,
                "min_host_available_gib": self.config.min_host_available_gib,
                "digest_algo": self._digest_algo,
                "hash_chunk_bytes": self.config.hash_chunk_bytes,
                "hash_workers": self._hasher.workers,
                "cached_releases": self._cached_names() if self.enabled else [],
                "pinned": sorted(self._pins),
                "hits_shm": self._hits_shm,
                "hits_nvme": self._hits_nvme,
                "fallbacks": self._fallbacks,
                "invalidations": self._invalidations,
                "evictions": self._evictions,
                "last_verify_algo": self._last_verify_algo,
                "last_verify_s": self._last_verify_s,
                "last_verify_gib_s": self._last_verify_gib_s,
                "last_recovery_s": self._last_recovery_s,
            }
