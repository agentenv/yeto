"""Asynchronous object-store sidecar archiving for direct-stream weight releases.

When direct weight streaming delivers a release straight from trainer nodes to
samplers, object-store persistence (R2/S3 or a checkpoint store) no longer needs
to sit on the hot-swap critical path. :class:`AsyncArchiveQueue` decouples live
direct-stream commits from durable object-store archiving:

* **Immutable hardlink snapshots** (``.archive-r<seq>-v<ver>/``): created
  atomically before :meth:`AsyncArchiveQueue.enqueue` returns (falling back to
  file copies when crossing filesystems), so the caller may immediately promote,
  overwrite, or delete the staged source directory without affecting the
  background upload.
* **Three explicit modes** (:class:`ArchiveMode`):
  - ``async`` (default): snapshot synchronously, upload and commit in a single
    ordered background worker thread with optional bandwidth pacing and
    exponential backoff retries.
  - ``sync``: snapshot and upload synchronously on the caller's thread before
    returning; permanent errors are raised after emitting a failure event.
  - ``off``: zero snapshot and zero upload; emits an explicit
    ``archive_state="off"`` event and logs a startup warning about late joiners.
* **Bounded backlog and scratch-disk protection**: enforces ``max_pending``
  (default 2) and local scratch free-space preflight via
  :func:`.disk_space.check_free`. Under pressure, non-critical intermediate
  snapshots are skipped (or backpressure blocks) while **never** skipping a
  release that is protected as a :class:`.policy_release.DeltaChain` base or
  depended on by another queued/incoming delta release.
* **Atomic record commit order**: after all weight files finish uploading,
  commits ``RELEASE.json`` first and ``LATEST.json`` second, removes the
  ``.archive-r<seq>-v<ver>/`` snapshot, and emits a structured
  ``rl_policy_archived`` event. Failed uploads never forge ``LATEST.json``.

This module belongs to the framework-neutral core and has no backend, cloud, or
Ray dependencies.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import shutil
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any

from yeto.rl.quant.schemes import RELEASE_DIR

from . import disk_space
from .hf_export import COMPLETE_MARKER
from .object_store import TMP_SUFFIX, is_fatal_store_error, upload_file
from .policy_release import LATEST, RECORD, DeltaChain, PolicyRelease, PolicyReleaseStore
from .resume import CheckpointStore

EVENT_ARCHIVED = "rl_policy_archived"
EVENT_TELEMETRY = "rl_direct_stream_telemetry"
ARCHIVE_DIR_PREFIX = ".archive-"
DEFAULT_MAX_PENDING = 2
DEFAULT_MAX_DISK_BYTES: int | None = None
DEFAULT_MAX_RETRIES = 3
DEFAULT_BACKOFF_BASE_S = 0.5
DEFAULT_BACKOFF_MAX_S = 30.0
DEFAULT_BACKOFF_FACTOR = 2.0

OFF_MODE_WARNING = (
    "object-store archiving is disabled (archive_mode='off'): late-joining or "
    "restarted sampler nodes will not be able to recover missed releases from "
    "the object store"
)

_SKIP_SNAPSHOT_FILES = frozenset({
    COMPLETE_MARKER,
    RECORD,
    "BASELINE.json",
    "PENDING.json",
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
_log = logging.getLogger(__name__)


class ArchiveError(RuntimeError):
    """Base error raised by :class:`AsyncArchiveQueue`."""


class ArchiveFatalError(ArchiveError):
    """Non-retryable archive error (fails immediately without backoff)."""


class ArchiveClosedError(ArchiveError):
    """Raised when enqueueing into a closed :class:`AsyncArchiveQueue`."""


class _ArchiveAborted(BaseException):
    """Internal control-flow signal used when closing with ``drain=False``."""


class ArchiveMode(str, Enum):
    """Object-store archiving mode for direct-stream releases."""

    ASYNC = "async"
    SYNC = "sync"
    OFF = "off"

    @classmethod
    def parse(cls, value: str | ArchiveMode) -> ArchiveMode:
        if isinstance(value, cls):
            return value
        normalized = str(value).strip().lower()
        for member in cls:
            if member.value == normalized:
                return member
        allowed = ", ".join(m.value for m in cls)
        raise ValueError(f"unknown archive mode {value!r}; expected one of: {allowed}")


class ArchiveState(str, Enum):
    """Lifecycle state of a single release archive job."""

    PENDING = "pending"
    RUNNING = "running"
    ARCHIVED = "archived"
    SKIPPED = "skipped"
    FAILED = "failed"
    OFF = "off"


class BackpressurePolicy(str, Enum):
    """How :class:`AsyncArchiveQueue` reacts when ``max_pending`` is reached."""

    SKIP_BUSY = "skip_busy"
    WAIT = "wait"

    @classmethod
    def parse(cls, value: str | BackpressurePolicy) -> BackpressurePolicy:
        if isinstance(value, cls):
            return value
        normalized = str(value).strip().lower()
        for member in cls:
            if member.value == normalized:
                return member
        allowed = ", ".join(m.value for m in cls)
        raise ValueError(f"unknown backpressure policy {value!r}; expected one of: {allowed}")


_TERMINAL_STATES = frozenset({
    ArchiveState.ARCHIVED,
    ArchiveState.SKIPPED,
    ArchiveState.FAILED,
    ArchiveState.OFF,
})


@dataclass
class ArchiveJob:
    """One release tracked by :class:`AsyncArchiveQueue`."""

    release: PolicyRelease
    snapshot_dir: Path | None = None
    source_dir: Path | None = None
    files: dict[str, int] = field(default_factory=dict)
    store_bytes: int = 0
    protected_base: bool = False
    snapshot_used_copy: bool = False
    enqueued_at: float = 0.0
    started_at: float | None = None
    finished_at: float | None = None
    duration_s: float = 0.0
    retries: int = 0
    state: ArchiveState = ArchiveState.PENDING
    skip_reason: str | None = None
    error: str | None = None
    telemetry: dict[str, Any] = field(default_factory=dict)

    @property
    def seq(self) -> int:
        return int(self.release.seq)

    @property
    def version(self) -> int:
        return int(self.release.version)

    @property
    def path(self) -> str:
        return str(self.release.path)

    @property
    def is_terminal(self) -> bool:
        return self.state in _TERMINAL_STATES


@dataclass
class ArchiveMetrics:
    """Point-in-time counters and state summary of :class:`AsyncArchiveQueue`."""

    enqueued: int = 0
    archived: int = 0
    skipped: int = 0
    failed: int = 0
    off: int = 0
    retries: int = 0
    backpressure_events: int = 0
    space_guard_events: int = 0
    disk_quota_events: int = 0
    bytes_archived: int = 0
    pending_count: int = 0
    pending_bytes: int = 0
    active_count: int = 0
    last_archive_s: float = 0.0
    last_error: str | None = None
    wan_bytes: int = 0
    fanout_bytes: int = 0
    direct_hit_rate: float | None = None
    last_fallback_reason: str | None = None
    fallback_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def snapshot_dir_name(seq: int, version: int) -> str:
    """Canonical immutable snapshot directory name: ``.archive-r<seq>-v<ver>``."""
    return f"{ARCHIVE_DIR_PREFIX}r{int(seq)}-v{int(version)}"


def _iter_source_files(source_dir: Path, skip_names: frozenset[str]) -> list[tuple[str, Path]]:
    """Sorted ``(relative_posix, absolute_path)`` pairs to include in an archive snapshot."""
    found: list[tuple[str, Path]] = []
    for top, dirs, filenames in os.walk(source_dir):
        dirs.sort()
        filenames.sort()
        top_path = Path(top)
        for name in filenames:
            if name.endswith(TMP_SUFFIX):
                continue
            path = top_path / name
            rel = path.relative_to(source_dir)
            if rel.parts[0] in skip_names or name in skip_names:
                continue
            if path.is_file():
                found.append((rel.as_posix(), path))
    return found


def _directory_weight_bytes(source_dir: Path, skip_names: frozenset[str] = _SKIP_SNAPSHOT_FILES) -> int:
    return sum(path.stat().st_size for _, path in _iter_source_files(source_dir, skip_names))


def create_hardlink_snapshot(
    source_dir: str | os.PathLike[str],
    snapshot_root: str | os.PathLike[str],
    *,
    seq: int,
    version: int,
    skip_names: Iterable[str] = _SKIP_SNAPSHOT_FILES,
) -> tuple[Path, dict[str, int], bool]:
    """Atomically create ``<snapshot_root>/.archive-r<seq>-v<ver>/`` from ``source_dir``.

    Every weight file is hardlinked into a temporary directory first and then
    renamed into place. When hardlinking is not supported (for example,
    ``EXDEV`` across filesystems), individual files fall back safely to
    :func:`shutil.copy2`.

    Returns ``(snapshot_path, {relative_path: size_bytes}, used_copy_fallback)``.
    """
    src_root = Path(source_dir)
    if not src_root.is_dir():
        raise FileNotFoundError(f"archive source directory does not exist: {src_root}")
    root = Path(snapshot_root)
    root.mkdir(parents=True, exist_ok=True)

    skip = frozenset(skip_names)
    final_name = snapshot_dir_name(seq, version)
    target = root / final_name
    tmp = root / f"{final_name}.{os.getpid()}.{uuid.uuid4().hex[:8]}{TMP_SUFFIX}"
    tmp.mkdir(parents=True, exist_ok=False)

    files: dict[str, int] = {}
    used_copy = False
    try:
        for rel, src_path in _iter_source_files(src_root, skip):
            dst_path = tmp / rel
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(src_path, dst_path)
            except OSError as exc:
                if exc.errno not in _HARDLINK_FALLBACK_ERRNOS:
                    raise
                shutil.copy2(src_path, dst_path)
                used_copy = True
            files[rel] = dst_path.stat().st_size

        if target.exists():
            stale = root / f"{final_name}.stale.{os.getpid()}.{uuid.uuid4().hex[:8]}"
            try:
                os.rename(target, stale)
            except FileNotFoundError:
                stale = None
            if stale is not None:
                shutil.rmtree(stale, ignore_errors=True)
        os.rename(tmp, target)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise

    return target, files, used_copy


def cleanup_stale_snapshots(snapshot_root: str | os.PathLike[str]) -> list[Path]:
    """Remove leftover ``.archive-*`` directories from an interrupted process."""
    root = Path(snapshot_root)
    removed: list[Path] = []
    if not root.is_dir():
        return removed
    for entry in sorted(root.iterdir()):
        if entry.name.startswith(ARCHIVE_DIR_PREFIX) and entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry, ignore_errors=True)
            removed.append(entry)
    return removed


def _remove_snapshot(snapshot_dir: Path | None) -> None:
    if snapshot_dir is None:
        return
    shutil.rmtree(snapshot_dir, ignore_errors=True)


def _store_parts(store: Any, default_release_dir: str) -> tuple[CheckpointStore | None, Any, str]:
    """Resolve ``(checkpoint_store, object_store, release_dir)`` from supported store types."""
    if store is None:
        return None, None, default_release_dir
    if isinstance(store, PolicyReleaseStore):
        return store.store, store.store.objects, store.release_dir
    if isinstance(store, CheckpointStore):
        return store, store.objects, default_release_dir
    # Duck-typed ObjectStore (has write / read / list).
    if all(hasattr(store, attr) for attr in ("read", "write", "list")):
        return None, store, default_release_dir
    raise TypeError(f"unsupported archive store type: {type(store).__name__}")


def _delta_base_path(release: PolicyRelease) -> str | None:
    if release.delta is None:
        return None
    raw = release.delta.get("base_path")
    return str(raw) if raw else None


class AsyncArchiveQueue:
    """Background object-store archiver with hardlink snapshots and disk/backlog guards.

    Parameters
    ----------
    store:
        Target :class:`PolicyReleaseStore`, :class:`CheckpointStore`, or
        :class:`ObjectStore`. May be ``None`` when ``mode == ArchiveMode.OFF``
        or when a custom ``upload_fn`` handles persistence on its own.
    mode:
        ``async`` (background thread), ``sync`` (blocking on caller thread), or
        ``off`` (no-op with explicit ``archive_state="off"`` events).
    snapshot_root:
        Directory where immutable ``.archive-r<seq>-v<ver>/`` snapshots are
        created. Defaults to ``source_dir.parent`` per job when ``None``.
    release_dir:
        Store prefix for releases when ``store`` is a raw ``CheckpointStore`` or
        ``ObjectStore`` (default :data:`RELEASE_DIR`).
    max_pending:
        Hard ceiling on unarchived jobs (in-flight + queued snapshots, default 2).
    backpressure:
        ``skip_busy`` (default: skip non-critical intermediate jobs while
        protecting delta bases) or ``wait`` (block until a slot opens).
    max_mbps:
        Optional upload bandwidth cap in MB/s (``1e6`` bytes/s). ``None`` disables
        pacing.
    min_free_bytes:
        Additional local scratch free-space floor (bytes) added to each
        snapshot's size when checking :func:`disk_space.check_free`.
    max_retries:
        Maximum retry attempts after an initial upload failure (default 3).
    backoff_base_s / backoff_max_s / backoff_factor:
        Exponential retry backoff parameters.
    delta_chain:
        Optional :class:`DeltaChain` whose active base is automatically
        protected from skipping.
    is_base_fn:
        Optional predicate ``(PolicyRelease) -> bool`` marking releases that
        must never be skipped.
    upload_fn:
        Optional custom uploader ``(ArchiveJob) -> int | None`` overriding the
        default file-upload step. When ``store`` is also provided, ``RELEASE.json``
        and ``LATEST.json`` are still committed in order after ``upload_fn``
        succeeds.
    on_event:
        Optional callback receiving each structured ``rl_policy_archived`` event
        dictionary.
    clock / sleep_fn:
        Injectable monotonic clock and sleep functions for deterministic tests.
    """

    def __init__(
        self,
        store: Any = None,
        *,
        mode: str | ArchiveMode = ArchiveMode.ASYNC,
        snapshot_root: str | os.PathLike[str] | None = None,
        release_dir: str = RELEASE_DIR,
        max_pending: int = DEFAULT_MAX_PENDING,
        backpressure: str | BackpressurePolicy = BackpressurePolicy.SKIP_BUSY,
        max_mbps: float | None = None,
        min_free_bytes: int = 0,
        max_disk_bytes: int | None = DEFAULT_MAX_DISK_BYTES,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base_s: float = DEFAULT_BACKOFF_BASE_S,
        backoff_max_s: float = DEFAULT_BACKOFF_MAX_S,
        backoff_factor: float = DEFAULT_BACKOFF_FACTOR,
        delta_chain: DeltaChain | None = None,
        is_base_fn: Callable[[PolicyRelease], bool] | None = None,
        upload_fn: Callable[[ArchiveJob], int | None] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        on_telemetry: Callable[[dict[str, Any]], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] | None = None,
        worker_name: str = "yeto-weight-archive",
    ) -> None:
        self.mode = ArchiveMode.parse(mode)
        self.backpressure = BackpressurePolicy.parse(backpressure)
        if int(max_pending) < 1:
            raise ValueError("max_pending must be >= 1")
        if max_mbps is not None and float(max_mbps) <= 0:
            raise ValueError("max_mbps must be > 0 when set")
        if int(min_free_bytes) < 0:
            raise ValueError("min_free_bytes must be >= 0")
        if max_disk_bytes is not None and int(max_disk_bytes) <= 0:
            raise ValueError("max_disk_bytes must be > 0 when set")
        if int(max_retries) < 0:
            raise ValueError("max_retries must be >= 0")
        if float(backoff_base_s) < 0 or float(backoff_max_s) < 0 or float(backoff_factor) < 1.0:
            raise ValueError("invalid backoff configuration")

        self._ckpt_store, self._objects, self.release_dir = _store_parts(store, str(release_dir))
        self._store = store
        self._upload_fn = upload_fn
        if self.mode != ArchiveMode.OFF and self._store is None and self._upload_fn is None:
            raise ValueError("store or upload_fn is required when archive mode is not 'off'")

        self.snapshot_root = None if snapshot_root is None else Path(snapshot_root)
        self.max_pending = int(max_pending)
        self.max_mbps = None if max_mbps is None else float(max_mbps)
        self.min_free_bytes = int(min_free_bytes)
        self.max_disk_bytes = None if max_disk_bytes is None else int(max_disk_bytes)
        self.max_retries = int(max_retries)
        self.backoff_base_s = float(backoff_base_s)
        self.backoff_max_s = float(backoff_max_s)
        self.backoff_factor = float(backoff_factor)
        self._delta_chain = delta_chain
        self._is_base_fn = is_base_fn
        self._on_event = on_event
        self._telemetry_hooks: list[Callable[[dict[str, Any]], None]] = []
        if on_telemetry is not None:
            self._telemetry_hooks.append(on_telemetry)
        self._clock = clock
        self._sleep_fn = sleep_fn
        self._worker_name = str(worker_name)

        self._admit_lock = threading.Lock()
        self._cond = threading.Condition(threading.Lock())
        self._abort_event = threading.Event()
        self._queued: deque[ArchiveJob] = deque()
        self._active: ArchiveJob | None = None
        self._jobs: dict[int, ArchiveJob] = {}
        self._protected_paths: set[str] = set()
        self._unavailable_paths: set[str] = set()
        self._highest_committed_seq: int = -1
        self._metrics = ArchiveMetrics()
        self._telemetry_samples: int = 0
        self._telemetry_hit_rate_sum: float = 0.0
        self._closed = False
        self._drain_on_close = True
        self._worker: threading.Thread | None = None

        if self.mode == ArchiveMode.OFF:
            _log.warning(OFF_MODE_WARNING)
        elif self.mode == ArchiveMode.ASYNC:
            self._worker = threading.Thread(target=self._worker_loop, name=self._worker_name, daemon=True)
            self._worker.start()

    def __enter__(self) -> AsyncArchiveQueue:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close(drain=True)

    # -------------------------------------------------------------- inspection
    @property
    def closed(self) -> bool:
        with self._cond:
            return self._closed

    @property
    def pending_count(self) -> int:
        """Number of unarchived jobs currently active or waiting in the queue."""
        with self._cond:
            return self._pending_count_locked()

    @property
    def pending_bytes(self) -> int:
        """Total bytes held by active and queued archive snapshots."""
        with self._cond:
            return self._pending_bytes_locked()

    def _pending_count_locked(self) -> int:
        return len(self._queued) + (1 if self._active is not None else 0)

    def _pending_bytes_locked(self) -> int:
        total = sum(int(j.store_bytes) for j in self._queued)
        if self._active is not None:
            total += int(self._active.store_bytes)
        return total

    def register_telemetry_hook(self, hook: Callable[[dict[str, Any]], None]) -> None:
        """Register an observer receiving structured direct-stream & archive telemetry."""
        with self._cond:
            self._telemetry_hooks.append(hook)

    def record_transfer_telemetry(
        self,
        *,
        seq: int | None = None,
        version: int | None = None,
        direct_hit_rate: float | None = None,
        wan_bytes: int = 0,
        fanout_bytes: int = 0,
        fallback_reason: str | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record structured direct-stream/fanout transfer telemetry and notify hooks."""
        with self._cond:
            self._metrics.wan_bytes += max(0, int(wan_bytes))
            self._metrics.fanout_bytes += max(0, int(fanout_bytes))
            if direct_hit_rate is not None:
                self._telemetry_samples += 1
                self._telemetry_hit_rate_sum += float(direct_hit_rate)
                self._metrics.direct_hit_rate = round(
                    self._telemetry_hit_rate_sum / self._telemetry_samples, 4
                )
            if fallback_reason:
                reason_str = str(fallback_reason)
                self._metrics.last_fallback_reason = reason_str
                self._metrics.fallback_counts[reason_str] = (
                    self._metrics.fallback_counts.get(reason_str, 0) + 1
                )
            payload: dict[str, Any] = {
                "event": EVENT_TELEMETRY,
                "seq": seq,
                "version": version,
                "direct_hit_rate": (
                    None if direct_hit_rate is None else round(float(direct_hit_rate), 4)
                ),
                "wan_bytes": max(0, int(wan_bytes)),
                "fanout_bytes": max(0, int(fanout_bytes)),
                "fallback_reason": fallback_reason,
                "pending_count": self._pending_count_locked(),
                "pending_bytes": self._pending_bytes_locked(),
                "archive_mode": self.mode.value,
                **(dict(extra) if extra else {}),
            }
            hooks = list(self._telemetry_hooks)
        self._dispatch_telemetry(payload, hooks)
        return payload

    def telemetry_snapshot(self) -> dict[str, Any]:
        """Return aggregated direct-stream & archive telemetry counters."""
        m = self.metrics()
        return {
            "direct_hit_rate": m.direct_hit_rate,
            "wan_bytes": m.wan_bytes,
            "fanout_bytes": m.fanout_bytes,
            "fallback_reason": m.last_fallback_reason,
            "fallback_counts": dict(m.fallback_counts),
            "pending_count": m.pending_count,
            "pending_bytes": m.pending_bytes,
            "backpressure_events": m.backpressure_events,
            "space_guard_events": m.space_guard_events,
            "disk_quota_events": m.disk_quota_events,
            "bytes_archived": m.bytes_archived,
            "archived": m.archived,
            "skipped": m.skipped,
            "failed": m.failed,
        }

    def _dispatch_telemetry(
        self,
        payload: dict[str, Any],
        hooks: list[Callable[[dict[str, Any]], None]],
    ) -> None:
        for hook in hooks:
            try:
                hook(dict(payload))
            except Exception as exc:  # noqa: BLE001 - observer failure never breaks archiving
                _log.warning("archive telemetry hook failed: %s: %s", type(exc).__name__, exc)

    def metrics(self) -> ArchiveMetrics:
        """Return a thread-safe snapshot of queue metrics."""
        with self._cond:
            return ArchiveMetrics(
                enqueued=self._metrics.enqueued,
                archived=self._metrics.archived,
                skipped=self._metrics.skipped,
                failed=self._metrics.failed,
                off=self._metrics.off,
                retries=self._metrics.retries,
                backpressure_events=self._metrics.backpressure_events,
                space_guard_events=self._metrics.space_guard_events,
                disk_quota_events=self._metrics.disk_quota_events,
                bytes_archived=self._metrics.bytes_archived,
                pending_count=self._pending_count_locked(),
                pending_bytes=self._pending_bytes_locked(),
                active_count=1 if self._active is not None else 0,
                last_archive_s=self._metrics.last_archive_s,
                last_error=self._metrics.last_error,
                wan_bytes=self._metrics.wan_bytes,
                fanout_bytes=self._metrics.fanout_bytes,
                direct_hit_rate=self._metrics.direct_hit_rate,
                last_fallback_reason=self._metrics.last_fallback_reason,
                fallback_counts=dict(self._metrics.fallback_counts),
            )

    def get_job(self, seq: int) -> ArchiveJob | None:
        with self._cond:
            return self._jobs.get(int(seq))

    def protect_base(self, release_path: str) -> None:
        """Explicitly mark ``release_path`` as a protected delta base."""
        with self._cond:
            self._protected_paths.add(str(release_path))

    def unprotect_base(self, release_path: str) -> None:
        """Remove an explicit base protection mark for ``release_path``."""
        with self._cond:
            self._protected_paths.discard(str(release_path))

    # ------------------------------------------------------------ enqueue flow
    def enqueue(
        self,
        release: PolicyRelease,
        source_dir: str | os.PathLike[str] | None,
        *,
        is_delta_base: bool = False,
        telemetry: Mapping[str, Any] | None = None,
    ) -> ArchiveJob:
        """Submit ``release`` for archiving according to :attr:`mode`.

        In ``async`` mode, creates the immutable ``.archive-r<seq>-v<ver>/``
        hardlink snapshot before returning so ``source_dir`` can be deleted or
        reused immediately by the caller.
        """
        events_to_emit: list[tuple[ArchiveJob, int]] = []
        sync_error: BaseException | None = None

        with self._admit_lock:
            with self._cond:
                if self._closed:
                    raise ArchiveClosedError("cannot enqueue into a closed AsyncArchiveQueue")

            now = self._clock()
            if self.mode == ArchiveMode.OFF:
                job = ArchiveJob(
                    release=release,
                    snapshot_dir=None,
                    source_dir=None if source_dir is None else Path(source_dir),
                    store_bytes=0,
                    protected_base=bool(is_delta_base),
                    enqueued_at=now,
                    finished_at=now,
                    duration_s=0.0,
                    state=ArchiveState.OFF,
                    telemetry=dict(telemetry or {}),
                )
                with self._cond:
                    self._jobs[job.seq] = job
                    self._metrics.off += 1
                    pending = self._pending_count_locked()
                self._emit_event(job, pending)
                return job

            if source_dir is None:
                raise ValueError("source_dir is required when archive mode is not 'off'")
            src_path = Path(source_dir)
            if not src_path.is_dir():
                raise FileNotFoundError(f"archive source directory does not exist: {src_path}")

            snap_root = self.snapshot_root if self.snapshot_root is not None else src_path.parent
            need_bytes = _directory_weight_bytes(src_path)
            incoming_protected = bool(is_delta_base) or self._release_is_protected(release)

            # Check if this delta release depends on a base that was skipped or failed locally.
            base_path = _delta_base_path(release)
            if base_path is not None:
                with self._cond:
                    base_unavailable = base_path in self._unavailable_paths
                if base_unavailable:
                    job = ArchiveJob(
                        release=release,
                        source_dir=src_path,
                        store_bytes=0,
                        protected_base=incoming_protected,
                        enqueued_at=now,
                        finished_at=now,
                        state=ArchiveState.SKIPPED,
                        skip_reason="delta_base_unavailable",
                        error=f"delta base {base_path} was skipped or failed archiving",
                    )
                    with self._cond:
                        self._jobs[job.seq] = job
                        self._unavailable_paths.add(job.path)
                        self._metrics.skipped += 1
                        pending = self._pending_count_locked()
                    self._emit_event(job, pending)
                    return job

            if self.mode == ArchiveMode.SYNC:
                job, sync_error = self._enqueue_sync(
                    release, src_path, snap_root, need_bytes, incoming_protected, now, events_to_emit
                )
            else:
                job = self._enqueue_async(
                    release, src_path, snap_root, need_bytes, incoming_protected, now, events_to_emit
                )
            if telemetry:
                job.telemetry.update(dict(telemetry))

        for ev_job, ev_pending in events_to_emit:
            self._emit_event(ev_job, ev_pending)

        if sync_error is not None:
            raise sync_error
        return job

    def _enqueue_sync(
        self,
        release: PolicyRelease,
        src_path: Path,
        snap_root: Path,
        need_bytes: int,
        incoming_protected: bool,
        now: float,
        events_to_emit: list[tuple[ArchiveJob, int]],
    ) -> tuple[ArchiveJob, BaseException | None]:
        try:
            self._check_scratch_free(snap_root, need_bytes, release)
        except disk_space.InsufficientDiskSpace as exc:
            job = ArchiveJob(
                release=release,
                source_dir=src_path,
                store_bytes=0,
                protected_base=incoming_protected,
                enqueued_at=now,
                finished_at=self._clock(),
                state=ArchiveState.FAILED,
                error=f"{type(exc).__name__}: {exc}",
            )
            with self._cond:
                self._jobs[job.seq] = job
                self._unavailable_paths.add(job.path)
                self._metrics.space_guard_events += 1
                self._metrics.failed += 1
                self._metrics.last_error = job.error
                pending = self._pending_count_locked()
            events_to_emit.append((job, pending))
            return job, exc

        snapshot_dir, files, used_copy = create_hardlink_snapshot(
            src_path, snap_root, seq=release.seq, version=release.version
        )
        job = ArchiveJob(
            release=release,
            snapshot_dir=snapshot_dir,
            source_dir=src_path,
            files=files,
            store_bytes=sum(files.values()),
            protected_base=incoming_protected,
            snapshot_used_copy=used_copy,
            enqueued_at=now,
            state=ArchiveState.PENDING,
        )
        with self._cond:
            self._jobs[job.seq] = job
            self._active = job
            self._metrics.enqueued += 1

        try:
            self._execute_job(job, raise_on_failure=True)
            return job, None
        except BaseException as exc:
            return job, exc
        finally:
            with self._cond:
                self._active = None
                pending = self._pending_count_locked()
                self._cond.notify_all()
            events_to_emit.append((job, pending))

    def _enqueue_async(
        self,
        release: PolicyRelease,
        src_path: Path,
        snap_root: Path,
        need_bytes: int,
        incoming_protected: bool,
        now: float,
        events_to_emit: list[tuple[ArchiveJob, int]],
    ) -> ArchiveJob:
        # 1. Enforce max_pending backlog ceiling.
        admitted_or_skipped = self._apply_backlog_guard(
            release, src_path, incoming_protected, now, events_to_emit
        )
        if admitted_or_skipped is not None:
            return admitted_or_skipped

        # 2. Enforce local scratch free-space preflight (evicting skippable jobs if needed).
        space_result = self._apply_space_guard(
            release, src_path, snap_root, need_bytes, incoming_protected, now, events_to_emit
        )
        if space_result is not None:
            return space_result

        # 3. Create immutable hardlink snapshot before returning to caller.
        snapshot_dir, files, used_copy = create_hardlink_snapshot(
            src_path, snap_root, seq=release.seq, version=release.version
        )
        job = ArchiveJob(
            release=release,
            snapshot_dir=snapshot_dir,
            source_dir=src_path,
            files=files,
            store_bytes=sum(files.values()),
            protected_base=incoming_protected,
            snapshot_used_copy=used_copy,
            enqueued_at=now,
            state=ArchiveState.PENDING,
        )
        with self._cond:
            if self._closed:
                _remove_snapshot(snapshot_dir)
                raise ArchiveClosedError("AsyncArchiveQueue closed during enqueue")
            self._jobs[job.seq] = job
            self._queued.append(job)
            self._metrics.enqueued += 1
            self._cond.notify_all()
        return job

    def _apply_backlog_guard(
        self,
        release: PolicyRelease,
        src_path: Path,
        incoming_protected: bool,
        now: float,
        events_to_emit: list[tuple[ArchiveJob, int]],
    ) -> ArchiveJob | None:
        """Enforce ``max_pending`` without ever breaking DeltaChain base dependencies.

        Returns a terminal :class:`ArchiveJob` if the incoming release itself is
        skipped, else ``None`` when the caller may proceed to snapshot and queue.
        """
        with self._cond:
            while self._pending_count_locked() >= self.max_pending:
                if self._closed:
                    raise ArchiveClosedError("AsyncArchiveQueue closed while waiting for backlog slot")
                self._metrics.backpressure_events += 1

                if self.backpressure == BackpressurePolicy.SKIP_BUSY:
                    evicted = self._evict_oldest_skippable_locked(
                        reason="queue_full", incoming_release=release
                    )
                    if evicted is not None:
                        pending = self._pending_count_locked()
                        events_to_emit.append((evicted, pending))
                        continue

                    if not incoming_protected:
                        job = ArchiveJob(
                            release=release,
                            source_dir=src_path,
                            store_bytes=0,
                            protected_base=False,
                            enqueued_at=now,
                            finished_at=self._clock(),
                            state=ArchiveState.SKIPPED,
                            skip_reason="queue_full",
                        )
                        self._jobs[job.seq] = job
                        self._unavailable_paths.add(job.path)
                        self._metrics.skipped += 1
                        pending = self._pending_count_locked()
                        events_to_emit.append((job, pending))
                        return job

                # Either policy is WAIT, or all queued jobs + incoming are protected
                # DeltaChain bases that must not be skipped: wait for a slot.
                self._cond.wait()
        return None

    def _apply_space_guard(
        self,
        release: PolicyRelease,
        src_path: Path,
        snap_root: Path,
        need_bytes: int,
        incoming_protected: bool,
        now: float,
        events_to_emit: list[tuple[ArchiveJob, int]],
    ) -> ArchiveJob | None:
        """Verify local scratch space via :func:`disk_space.check_free`.

        When free space is tight, evicts skippable queued snapshots first. If
        space remains insufficient, skips non-protected incoming releases or
        waits for in-flight uploads to free their snapshots for protected bases.
        """
        while True:
            quota_exceeded = False
            with self._cond:
                if (
                    self.max_disk_bytes is not None
                    and self._pending_bytes_locked() + int(need_bytes) > self.max_disk_bytes
                ):
                    quota_exceeded = True
            if quota_exceeded:
                with self._cond:
                    self._metrics.space_guard_events += 1
                    self._metrics.disk_quota_events += 1
                    evicted = self._evict_oldest_skippable_locked(
                        reason="disk_quota_exceeded", incoming_release=release
                    )
                    if evicted is not None:
                        pending = self._pending_count_locked()
                        events_to_emit.append((evicted, pending))
                        continue

                    if (
                        (incoming_protected or self.backpressure == BackpressurePolicy.WAIT)
                        and self._active is not None
                        and not self._closed
                    ):
                        self._metrics.backpressure_events += 1
                        self._cond.wait()
                        if self._closed:
                            raise ArchiveClosedError("AsyncArchiveQueue closed while waiting for disk quota")
                        continue

                    if not incoming_protected and self.backpressure == BackpressurePolicy.SKIP_BUSY:
                        job = ArchiveJob(
                            release=release,
                            source_dir=src_path,
                            store_bytes=0,
                            protected_base=False,
                            enqueued_at=now,
                            finished_at=self._clock(),
                            state=ArchiveState.SKIPPED,
                            skip_reason="disk_quota_exceeded",
                            error=(
                                f"pending archive bytes {self._pending_bytes_locked()} + {need_bytes} "
                                f"exceeds max_disk_bytes {self.max_disk_bytes}"
                            ),
                        )
                        self._jobs[job.seq] = job
                        self._unavailable_paths.add(job.path)
                        self._metrics.skipped += 1
                        pending = self._pending_count_locked()
                        events_to_emit.append((job, pending))
                        return job

                    job = ArchiveJob(
                        release=release,
                        source_dir=src_path,
                        store_bytes=0,
                        protected_base=incoming_protected,
                        enqueued_at=now,
                        finished_at=self._clock(),
                        state=ArchiveState.FAILED,
                        error=(
                            f"pending archive bytes {self._pending_bytes_locked()} + {need_bytes} "
                            f"exceeds max_disk_bytes {self.max_disk_bytes}"
                        ),
                    )
                    self._jobs[job.seq] = job
                    self._unavailable_paths.add(job.path)
                    self._metrics.failed += 1
                    self._metrics.last_error = job.error
                    pending = self._pending_count_locked()
                    events_to_emit.append((job, pending))
                    return job
            try:
                self._check_scratch_free(snap_root, need_bytes, release)
                return None
            except disk_space.InsufficientDiskSpace as exc:
                with self._cond:
                    self._metrics.space_guard_events += 1
                    evicted = self._evict_oldest_skippable_locked(
                        reason="insufficient_disk_space", incoming_release=release
                    )
                    if evicted is not None:
                        pending = self._pending_count_locked()
                        events_to_emit.append((evicted, pending))
                        continue

                    if incoming_protected and self._active is not None and not self._closed:
                        # A protected delta base waits for the active upload to finish
                        # and unlink its snapshot before giving up.
                        self._metrics.backpressure_events += 1
                        self._cond.wait()
                        if self._closed:
                            raise ArchiveClosedError("AsyncArchiveQueue closed while waiting for scratch space")
                        continue

                    if not incoming_protected and self.backpressure == BackpressurePolicy.SKIP_BUSY:
                        job = ArchiveJob(
                            release=release,
                            source_dir=src_path,
                            store_bytes=0,
                            protected_base=False,
                            enqueued_at=now,
                            finished_at=self._clock(),
                            state=ArchiveState.SKIPPED,
                            skip_reason="insufficient_disk_space",
                            error=f"{type(exc).__name__}: {exc}",
                        )
                        self._jobs[job.seq] = job
                        self._unavailable_paths.add(job.path)
                        self._metrics.skipped += 1
                        pending = self._pending_count_locked()
                        events_to_emit.append((job, pending))
                        return job

                    # Space is still insufficient with no skippable jobs and no
                    # in-flight uploads left to reclaim: report failure explicitly.
                    job = ArchiveJob(
                        release=release,
                        source_dir=src_path,
                        store_bytes=0,
                        protected_base=incoming_protected,
                        enqueued_at=now,
                        finished_at=self._clock(),
                        state=ArchiveState.FAILED,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    self._jobs[job.seq] = job
                    self._unavailable_paths.add(job.path)
                    self._metrics.failed += 1
                    self._metrics.last_error = job.error
                    pending = self._pending_count_locked()
                    events_to_emit.append((job, pending))
                    _log.error(
                        "archive space guard rejected %s: %s",
                        release.path,
                        job.error,
                    )
                    return job

    def _check_scratch_free(self, snap_root: Path, need_bytes: int, release: PolicyRelease) -> None:
        disk_space.check_free(
            snap_root,
            int(need_bytes) + self.min_free_bytes,
            f"archive snapshot of release r{release.seq}-v{release.version}",
        )

    def _release_is_protected(self, release: PolicyRelease) -> bool:
        with self._cond:
            if release.path in self._protected_paths:
                return True
            if self._delta_chain is not None:
                base = self._delta_chain.base()
                if base is not None and base.release.path == release.path:
                    return True
        if self._is_base_fn is not None and self._is_base_fn(release):
            return True
        return False

    def _protected_paths_locked(self, incoming_release: PolicyRelease | None = None) -> set[str]:
        """Compute all release paths that must not be skipped (transitive over delta bases)."""
        protected = set(self._protected_paths)
        if self._delta_chain is not None:
            base = self._delta_chain.base()
            if base is not None:
                protected.add(base.release.path)

        by_path: dict[str, PolicyRelease] = {}
        if self._active is not None:
            by_path[self._active.path] = self._active.release
            if self._active.protected_base:
                protected.add(self._active.path)
        for job in self._queued:
            by_path[job.path] = job.release
            if job.protected_base or (self._is_base_fn is not None and self._is_base_fn(job.release)):
                protected.add(job.path)
        if incoming_release is not None:
            by_path[incoming_release.path] = incoming_release
            if self._is_base_fn is not None and self._is_base_fn(incoming_release):
                protected.add(incoming_release.path)

        frontier: list[str] = []
        for rel in by_path.values():
            bp = _delta_base_path(rel)
            if bp is not None:
                frontier.append(bp)
        while frontier:
            bp = frontier.pop()
            if bp in protected:
                continue
            protected.add(bp)
            parent = by_path.get(bp)
            if parent is not None:
                grandparent = _delta_base_path(parent)
                if grandparent is not None and grandparent not in protected:
                    frontier.append(grandparent)
        return protected

    def _evict_oldest_skippable_locked(
        self,
        *,
        reason: str,
        incoming_release: PolicyRelease | None = None,
    ) -> ArchiveJob | None:
        """Evict the oldest non-protected job from ``_queued`` and delete its snapshot."""
        protected = self._protected_paths_locked(incoming_release)
        for idx, candidate in enumerate(self._queued):
            if candidate.path in protected:
                continue
            del self._queued[idx]
            _remove_snapshot(candidate.snapshot_dir)
            candidate.snapshot_dir = None
            candidate.state = ArchiveState.SKIPPED
            candidate.skip_reason = reason
            candidate.finished_at = self._clock()
            self._unavailable_paths.add(candidate.path)
            self._metrics.skipped += 1
            return candidate
        return None

    # ------------------------------------------------------------ worker loop
    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._queued and not self._closed:
                    self._cond.wait()
                if self._closed and (not self._drain_on_close or not self._queued):
                    return
                if not self._queued:
                    continue
                job = self._queued.popleft()
                self._active = job

            self._execute_job(job, raise_on_failure=False)

            with self._cond:
                self._active = None
                pending = self._pending_count_locked()
                self._cond.notify_all()
            self._emit_event(job, pending)

    def _execute_job(self, job: ArchiveJob, *, raise_on_failure: bool) -> None:
        job.started_at = self._clock()
        job.state = ArchiveState.RUNNING

        last_error: BaseException | None = None
        try:
            for attempt in range(self.max_retries + 1):
                if self._should_abort():
                    raise _ArchiveAborted()
                try:
                    uploaded_bytes = self._upload_and_commit(job)
                    job.store_bytes = uploaded_bytes
                    job.duration_s = max(0.0, self._clock() - job.started_at)
                    job.finished_at = self._clock()
                    job.state = ArchiveState.ARCHIVED
                    job.error = None
                    with self._cond:
                        self._metrics.archived += 1
                        self._metrics.bytes_archived += uploaded_bytes
                        self._metrics.last_archive_s = job.duration_s
                    return
                except _ArchiveAborted:
                    raise
                except Exception as exc:  # noqa: BLE001 - explicit retry / failure reporting
                    last_error = exc
                    retryable = self._is_retryable(exc, job)
                    if not retryable or attempt >= self.max_retries or self._should_abort():
                        break
                    job.retries += 1
                    with self._cond:
                        self._metrics.retries += 1
                    delay = min(
                        self.backoff_max_s,
                        self.backoff_base_s * (self.backoff_factor ** attempt),
                    )
                    _log.warning(
                        "archive upload of %s failed (attempt %d/%d, retry in %.2fs): %s: %s",
                        job.path,
                        attempt + 1,
                        self.max_retries + 1,
                        delay,
                        type(exc).__name__,
                        exc,
                    )
                    self._sleep(delay)

            # Permanent failure: never write LATEST.json; report explicitly.
            assert last_error is not None
            job.duration_s = max(0.0, self._clock() - job.started_at)
            job.finished_at = self._clock()
            job.state = ArchiveState.FAILED
            job.error = f"{type(last_error).__name__}: {last_error}"
            with self._cond:
                self._unavailable_paths.add(job.path)
                self._metrics.failed += 1
                self._metrics.last_error = job.error
            _log.error(
                "archive upload of %s permanently failed after %d retries: %s",
                job.path,
                job.retries,
                job.error,
            )
            if raise_on_failure:
                if isinstance(last_error, ArchiveError):
                    raise last_error
                raise ArchiveError(
                    f"archive of {job.path} failed after {job.retries} retries: {job.error}"
                ) from last_error
        except _ArchiveAborted:
            job.duration_s = max(0.0, self._clock() - job.started_at)
            job.finished_at = self._clock()
            job.state = ArchiveState.SKIPPED
            job.skip_reason = "queue_closed"
            with self._cond:
                self._unavailable_paths.add(job.path)
                self._metrics.skipped += 1
        finally:
            _remove_snapshot(job.snapshot_dir)
            job.snapshot_dir = None

    def _is_retryable(self, exc: BaseException, job: ArchiveJob) -> bool:
        if isinstance(exc, ArchiveFatalError):
            return False
        if is_fatal_store_error(exc):
            return False
        if isinstance(exc, FileNotFoundError) and (job.snapshot_dir is None or not job.snapshot_dir.is_dir()):
            return False
        return True

    def _upload_and_commit(self, job: ArchiveJob) -> int:
        if job.snapshot_dir is None or not job.snapshot_dir.is_dir():
            raise FileNotFoundError(f"archive snapshot missing for {job.path}")

        uploaded_bytes = 0
        if self._upload_fn is not None:
            t0 = self._clock()
            result = self._upload_fn(job)
            uploaded_bytes = job.store_bytes if result is None else int(result)
            self._pace_bytes(uploaded_bytes, elapsed_s=max(0.0, self._clock() - t0))
        else:
            uploaded_bytes = self._upload_snapshot_to_store(job)

        if self._should_abort():
            raise _ArchiveAborted()

        if self._store is not None:
            self._commit_release_records(job)

        return uploaded_bytes

    def _upload_snapshot_to_store(self, job: ArchiveJob) -> int:
        assert job.snapshot_dir is not None
        prefix = f"{self.release_dir}/{job.path}"
        files = sorted(job.files.items())
        total_bytes = 0

        if self._objects is not None:
            for rel_name, size in files:
                if self._should_abort():
                    raise _ArchiveAborted()
                src = job.snapshot_dir / rel_name
                t0 = self._clock()
                upload_file(self._objects, f"{prefix}/{rel_name}", src)
                total_bytes += int(size)
                self._pace_bytes(int(size), elapsed_s=max(0.0, self._clock() - t0))
            return total_bytes

        assert self._ckpt_store is not None
        t0 = self._clock()
        self._ckpt_store.put_directory(job.snapshot_dir, prefix)
        self._ckpt_store.evict_local(prefix)
        total_bytes = sum(int(size) for _, size in files)
        self._pace_bytes(total_bytes, elapsed_s=max(0.0, self._clock() - t0))
        return total_bytes

    def _commit_release_records(self, job: ArchiveJob) -> None:
        """Commit ``RELEASE.json`` first, then ``LATEST.json`` (never regressing ``seq``)."""
        record = job.release
        if record.files is None and job.files:
            record = replace(record, files=dict(sorted(job.files.items())))
        payload = json.dumps(asdict(record), sort_keys=True).encode("utf-8")

        record_key = f"{self.release_dir}/{record.path}/{RECORD}"
        latest_key = f"{self.release_dir}/{LATEST}"

        if self._objects is not None:
            self._objects.write(record_key, payload)
            if self._should_update_latest(record.seq):
                self._objects.write(latest_key, payload)
                self._highest_committed_seq = max(self._highest_committed_seq, int(record.seq))
        elif self._ckpt_store is not None:
            # Two ordered puts guarantee RELEASE.json is durable before LATEST.json.
            self._ckpt_store.put_files({record_key: payload})
            if self._should_update_latest(record.seq):
                self._ckpt_store.put_files({latest_key: payload})
                self._highest_committed_seq = max(self._highest_committed_seq, int(record.seq))

    def _should_update_latest(self, seq: int) -> bool:
        return int(seq) >= self._highest_committed_seq

    def _pace_bytes(self, num_bytes: int, *, elapsed_s: float) -> None:
        if self.max_mbps is None or num_bytes <= 0:
            return
        target_s = float(num_bytes) / (self.max_mbps * 1_000_000.0)
        remaining = target_s - float(elapsed_s)
        if remaining > 0.0:
            self._sleep(remaining)

    def _sleep(self, seconds: float) -> None:
        if seconds <= 0.0:
            return
        if self._sleep_fn is not None:
            self._sleep_fn(seconds)
            if self._should_abort():
                raise _ArchiveAborted()
            return
        if self._abort_event.wait(seconds):
            raise _ArchiveAborted()

    def _should_abort(self) -> bool:
        return self._abort_event.is_set()

    # -------------------------------------------------------- events & sync
    def _emit_event(self, job: ArchiveJob, pending_count: int) -> None:
        with self._cond:
            hooks = list(self._telemetry_hooks)
            pending_bytes = self._pending_bytes_locked()
        if self._on_event is None and not hooks:
            return
        archive_ok = job.state in (ArchiveState.ARCHIVED, ArchiveState.OFF)
        store_bytes = int(job.store_bytes) if job.state == ArchiveState.ARCHIVED else 0
        payload: dict[str, Any] = {
            "event": EVENT_ARCHIVED,
            "seq": job.seq,
            "version": job.version,
            "path": job.path,
            "archive_mode": self.mode.value,
            "archive_state": job.state.value,
            "archive_ok": archive_ok,
            "store_bytes": store_bytes,
            "archive_bytes": store_bytes,
            "duration_s": round(float(job.duration_s), 6),
            "archive_s": round(float(job.duration_s), 3),
            "retries": int(job.retries),
            "pending_count": int(pending_count),
            "pending_bytes": int(pending_bytes),
            "skip_reason": job.skip_reason,
            "error": job.error,
        }
        if job.telemetry:
            for key in ("direct_hit_rate", "wan_bytes", "fanout_bytes", "fallback_reason"):
                if key in job.telemetry:
                    payload[key] = job.telemetry[key]
        if self._on_event is not None:
            try:
                self._on_event(payload)
            except Exception as exc:  # noqa: BLE001 - observer failure never breaks archiving
                _log.warning("rl_policy_archived event callback failed for %s: %s: %s",
                             job.path, type(exc).__name__, exc)
        if hooks:
            self._dispatch_telemetry(payload, hooks)

    def wait_idle(self, timeout_s: float | None = None) -> bool:
        """Block until all active and queued archive jobs finish.

        Returns ``True`` when idle, ``False`` if ``timeout_s`` elapsed first.
        """
        deadline = None if timeout_s is None else self._clock() + float(timeout_s)
        with self._cond:
            while self._pending_count_locked() > 0:
                if deadline is None:
                    self._cond.wait()
                else:
                    remaining = deadline - self._clock()
                    if remaining <= 0.0:
                        return False
                    self._cond.wait(timeout=remaining)
            return True

    def wait_for(self, seq: int, timeout_s: float | None = None) -> ArchiveJob | None:
        """Block until the job for ``seq`` reaches a terminal state (or timeout)."""
        deadline = None if timeout_s is None else self._clock() + float(timeout_s)
        target_seq = int(seq)
        with self._cond:
            while True:
                job = self._jobs.get(target_seq)
                if job is not None and job.is_terminal:
                    return job
                if self._closed and self._pending_count_locked() == 0:
                    return job
                if deadline is None:
                    self._cond.wait()
                else:
                    remaining = deadline - self._clock()
                    if remaining <= 0.0:
                        return job
                    self._cond.wait(timeout=remaining)

    def _drop_queued_locked(self, dropped: list[tuple[ArchiveJob, int]]) -> None:
        while self._queued:
            job = self._queued.popleft()
            _remove_snapshot(job.snapshot_dir)
            job.snapshot_dir = None
            job.state = ArchiveState.SKIPPED
            job.skip_reason = "queue_closed"
            job.finished_at = self._clock()
            self._unavailable_paths.add(job.path)
            self._metrics.skipped += 1
            dropped.append((job, self._pending_count_locked()))

    def close(self, *, drain: bool = True, timeout_s: float | None = None) -> bool:
        """Shut down the archive queue gracefully.

        When ``drain=True`` (default), waits for in-flight and queued jobs to
        finish uploading and clean up their snapshots. When ``drain=False``,
        immediately aborts retries/pacing, drops not-yet-started queued jobs,
        and cleans up all snapshot directories.

        Returns ``True`` when the background worker has exited cleanly.
        """
        dropped: list[tuple[ArchiveJob, int]] = []
        with self._cond:
            if not self._closed:
                self._closed = True
                self._drain_on_close = bool(drain)
                if not drain:
                    self._abort_event.set()
                    self._drop_queued_locked(dropped)
                self._cond.notify_all()
            elif not drain and not self._abort_event.is_set():
                # Escalate a draining close to an immediate abort.
                self._drain_on_close = False
                self._abort_event.set()
                self._drop_queued_locked(dropped)
                self._cond.notify_all()
            worker = self._worker

        for job, pending in dropped:
            self._emit_event(job, pending)

        if worker is None:
            return True
        worker.join(timeout=timeout_s)
        return not worker.is_alive()
