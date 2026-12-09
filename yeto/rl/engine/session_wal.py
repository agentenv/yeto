"""Local NVMe SQLite WAL and content-addressed binary sidecar store for SessionHost.

Persists active SessionHost state (host metadata, groups, trials, gateway sessions,
compaction segments, and per-turn token streams with large R3/top-K arrays) so a
host process can recover idempotently after a crash or restart without losing
in-flight trajectories.

Storage layout under ``wal_dir`` (directory mode ``0700``, file mode ``0600``):

* ``session_host.lock`` -- exclusive non-blocking ``fcntl.flock`` preventing two
  live SessionHost processes from operating on the same WAL (split-brain guard).
* ``session_host.db`` (plus ``-wal`` / ``-shm``) -- SQLite database in WAL mode
  with ``synchronous=FULL`` and ``foreign_keys=ON``, holding the 6 tables:
  ``host_meta``, ``groups``, ``trials``, ``sessions``, ``segments``, and ``turns``.
* ``blobs/<sha256[:2]>/<sha256>.npy`` -- content-addressed ``.npy`` sidecar files
  for large arrays (R3 ``routed_experts``, ``top_ids``, ``top_logprobs``, and
  long token/logprob vectors), written atomically via temp file + ``fsync`` +
  ``os.replace`` and verified by SHA-256, shape, and dtype on read.

Write ordering and GC invariants:

1. A turn writes and fsyncs all binary sidecar files *before* committing the SQLite
   transaction that references them.
2. Only the newest turn of each ``(session_id, segment_index)`` keeps an ``r3_blob``
   reference (matching :class:`yeto.rl.harness.gateway.records.RecordingBackend`);
   earlier turns in that segment have ``r3_blob`` cleared and unreferenced files
   unlinked immediately after commit.
3. When a group settles or is abandoned (:meth:`SessionWAL.settle_group`), all
   sidecar blob references for that group are cleared, unreferenced files are
   removed from disk immediately, and periodic WAL checkpoints keep disk usage
   bounded over long runs.

Neutral core module: stdlib + numpy only (no framework, adapter, or cloud imports).
"""

from __future__ import annotations

import fcntl
import hashlib
import io
import json
import os
import sqlite3
import threading
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = 1
DB_FILENAME = "session_host.db"
LOCK_FILENAME = "session_host.lock"
BLOBS_DIRNAME = "blobs"
DIR_MODE = 0o700
FILE_MODE = 0o600
DEFAULT_CHECKPOINT_INTERVAL_S = 60.0
DEFAULT_INLINE_ARRAY_THRESHOLD = 2048

HOST_ACTIVE = "ACTIVE"
HOST_CLEAN_STOP = "CLEAN_STOP"
HOST_STATUSES = frozenset({HOST_ACTIVE, HOST_CLEAN_STOP})

GROUP_QUEUED = "QUEUED"
GROUP_ACTIVE = "ACTIVE"
GROUP_SETTLED = "SETTLED"
GROUP_ABANDONED = "ABANDONED"
GROUP_STATUSES = frozenset({GROUP_QUEUED, GROUP_ACTIVE, GROUP_SETTLED, GROUP_ABANDONED})
ACTIVE_GROUP_STATUSES = (GROUP_QUEUED, GROUP_ACTIVE)
TERMINAL_GROUP_STATUSES = (GROUP_SETTLED, GROUP_ABANDONED)

TRIAL_OPENING = "OPENING"
TRIAL_RUNNING = "RUNNING"
TRIAL_COMPLETED = "COMPLETED"
TRIAL_FAILED = "FAILED"
TRIAL_SETTLED = "SETTLED"
TRIAL_STATUSES = frozenset({TRIAL_OPENING, TRIAL_RUNNING, TRIAL_COMPLETED, TRIAL_FAILED, TRIAL_SETTLED})

_BLOB_COLUMNS = (
    "prompt_added_blob",
    "completion_blob",
    "logprobs_blob",
    "top_ids_blob",
    "top_logprobs_blob",
    "r3_blob",
)

_UNSET = object()

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS host_meta (
  id                 INTEGER PRIMARY KEY CHECK (id = 1),
  schema_version     INTEGER NOT NULL,
  run_prefix         TEXT NOT NULL,
  sampler_id         TEXT NOT NULL,
  incarnation        TEXT NOT NULL,
  epoch              INTEGER NOT NULL,
  proxy_listen       TEXT NOT NULL,
  path_secret_sha256 TEXT,
  status             TEXT NOT NULL,
  updated_at         REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS groups (
  group_key         TEXT PRIMARY KEY,
  rollout_id        INTEGER NOT NULL,
  position          INTEGER NOT NULL,
  dispense_position INTEGER,
  item_json         TEXT NOT NULL,
  round_cursor_json TEXT,
  group_version     INTEGER,
  started_at        REAL,
  status            TEXT NOT NULL,
  updated_at        REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS trials (
  trajectory_id       TEXT PRIMARY KEY,
  group_key           TEXT NOT NULL REFERENCES groups(group_key) ON DELETE CASCADE,
  slot_index          INTEGER NOT NULL,
  attempt             INTEGER NOT NULL,
  proxy_token         TEXT NOT NULL,
  sandbox_handle_json TEXT,
  agent_sentinel_path TEXT,
  status              TEXT NOT NULL,
  verdict_json        TEXT,
  last_turn_at        REAL,
  updated_at          REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
  session_id           TEXT PRIMARY KEY,
  trajectory_id        TEXT NOT NULL REFERENCES trials(trajectory_id) ON DELETE CASCADE,
  chain_id             INTEGER NOT NULL,
  affinity             TEXT,
  tools_json           TEXT NOT NULL,
  chain_messages_json  TEXT NOT NULL,
  chain_generated_json TEXT NOT NULL,
  gateway_state_json   TEXT NOT NULL,
  updated_at           REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS segments (
  session_id           TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
  segment_index        INTEGER NOT NULL,
  head_json            TEXT NOT NULL,
  base_index           INTEGER NOT NULL,
  n_context            INTEGER NOT NULL,
  last_stop            TEXT,
  last_finish          TEXT,
  compaction_meta_json TEXT NOT NULL,
  PRIMARY KEY (session_id, segment_index)
);

CREATE TABLE IF NOT EXISTS turns (
  session_id        TEXT NOT NULL,
  segment_index     INTEGER NOT NULL,
  turn_index        INTEGER NOT NULL,
  kind              TEXT NOT NULL,
  prompt_added_blob TEXT NOT NULL,
  stop_added_json   TEXT NOT NULL,
  completion_blob   TEXT NOT NULL,
  logprobs_blob     TEXT NOT NULL,
  finish_reason     TEXT NOT NULL,
  policy_version    INTEGER,
  provenance_json   TEXT NOT NULL,
  render_diff       INTEGER,
  parse_error       TEXT,
  top_ids_blob      TEXT,
  top_logprobs_blob TEXT,
  r3_blob           TEXT,
  r3_cut            INTEGER NOT NULL DEFAULT 0,
  served_at         REAL,
  PRIMARY KEY (session_id, segment_index, turn_index),
  FOREIGN KEY (session_id, segment_index) REFERENCES segments(session_id, segment_index) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_groups_status ON groups(status);
CREATE INDEX IF NOT EXISTS idx_trials_group_key ON trials(group_key);
CREATE INDEX IF NOT EXISTS idx_sessions_trajectory_id ON sessions(trajectory_id);
"""


class SessionWALError(RuntimeError):
    """Base error for SessionHost WAL persistence and recovery."""


class SessionWALLockError(SessionWALError):
    """Another live process already holds the exclusive WAL lock."""


class SessionWALMismatchError(SessionWALError):
    """Existing WAL metadata does not match the current host identity or schema."""


class SessionWALCorruptionError(SessionWALError):
    """A WAL record or content-addressed binary sidecar is missing or corrupted."""


def path_secret_digest(secret: str | bytes | None) -> str | None:
    """SHA-256 hex digest of a proxy path secret (None when unset; never stores plaintext)."""
    if secret is None:
        return None
    raw = secret.encode("utf-8") if isinstance(secret, str) else bytes(secret)
    if not raw:
        return None
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class BlobRef:
    """Reference to one content-addressed ``.npy`` sidecar file."""

    path: str
    sha256: str
    shape: tuple[int, ...]
    dtype: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "sha256": self.sha256,
            "shape": list(self.shape),
            "dtype": self.dtype,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> "BlobRef":
        try:
            path = str(doc["path"])
            sha256 = str(doc["sha256"])
            shape = tuple(int(d) for d in doc["shape"])
            dtype = str(doc["dtype"])
        except (KeyError, TypeError, ValueError) as exc:
            raise SessionWALCorruptionError(f"malformed sidecar blob reference: {doc!r}") from exc
        if not path or len(sha256) != 64:
            raise SessionWALCorruptionError(f"invalid sidecar blob reference: {doc!r}")
        return cls(path=path, sha256=sha256, shape=shape, dtype=dtype)

    @classmethod
    def from_json(cls, raw: str) -> "BlobRef":
        try:
            doc = json.loads(raw)
        except ValueError as exc:
            raise SessionWALCorruptionError(f"invalid sidecar blob JSON: {exc}") from exc
        if not isinstance(doc, Mapping):
            raise SessionWALCorruptionError(f"sidecar blob JSON must be an object, got {type(doc).__name__}")
        return cls.from_dict(doc)


@dataclass(frozen=True)
class HostMeta:
    schema_version: int
    run_prefix: str
    sampler_id: str
    incarnation: str
    epoch: int
    proxy_listen: str
    path_secret_sha256: str | None
    status: str
    updated_at: float


@dataclass(frozen=True)
class GroupRow:
    group_key: str
    rollout_id: int
    position: int
    dispense_position: int | None
    item: dict[str, Any]
    round_cursor: dict[str, Any] | None
    group_version: int | None
    started_at: float | None
    status: str
    updated_at: float


@dataclass(frozen=True)
class TrialRow:
    trajectory_id: str
    group_key: str
    slot_index: int
    attempt: int
    proxy_token: str
    sandbox_handle: dict[str, Any] | None
    agent_sentinel_path: str | None
    status: str
    verdict: dict[str, Any] | None
    last_turn_at: float | None
    updated_at: float


@dataclass(frozen=True)
class SessionRow:
    session_id: str
    trajectory_id: str
    chain_id: int
    affinity: str | None
    tools: list[dict[str, Any]]
    chain_messages: list[dict[str, Any]]
    chain_generated: list[dict[str, Any]]
    gateway_state: dict[str, Any]
    updated_at: float


@dataclass(frozen=True)
class SegmentRow:
    session_id: str
    segment_index: int
    head: list[dict[str, Any]]
    base_index: int
    n_context: int
    last_stop: str | None
    last_finish: str | None
    compaction_meta: dict[str, Any]


@dataclass(frozen=True)
class TurnRow:
    session_id: str
    segment_index: int
    turn_index: int
    kind: str
    prompt_added: tuple[int, ...]
    stop_added: tuple[int, ...]
    completion: tuple[int, ...]
    logprobs: tuple[float, ...]
    finish_reason: str
    policy_version: int | None
    provenance: dict[str, str]
    render_diff: int | None
    parse_error: str | None
    top_ids: np.ndarray | None
    top_logprobs: np.ndarray | None
    routed_experts: np.ndarray | None
    r3_cut: bool
    served_at: float | None


@dataclass(frozen=True)
class SessionSnapshot:
    session: SessionRow
    segments: list[SegmentRow]
    turns_by_segment: dict[int, list[TurnRow]] = field(default_factory=dict)


@dataclass(frozen=True)
class TrialSnapshot:
    trial: TrialRow
    sessions: list[SessionSnapshot] = field(default_factory=list)


@dataclass(frozen=True)
class GroupSnapshot:
    group: GroupRow
    trials: list[TrialSnapshot] = field(default_factory=list)


@dataclass(frozen=True)
class TurnCommitResult:
    r3_ref: BlobRef | None
    top_ids_ref: BlobRef | None
    top_logprobs_ref: BlobRef | None
    evicted_r3_blobs: int


@dataclass(frozen=True)
class GCStats:
    blobs_deleted: int
    groups_purged: int
    orphan_blobs_deleted: int
    checkpointed: bool


def _dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _loads_obj(raw: str | None, *, default: Any = None) -> Any:
    if raw is None:
        return default
    try:
        return json.loads(raw)
    except ValueError as exc:
        raise SessionWALCorruptionError(f"corrupted JSON in WAL: {exc}") from exc


def _ensure_dir_mode(path: Path, mode: int = DIR_MODE) -> None:
    path.mkdir(parents=True, exist_ok=True, mode=mode)
    os.chmod(path, mode)


def _ensure_file_mode(path: Path, mode: int = FILE_MODE) -> None:
    if path.exists():
        os.chmod(path, mode)


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _extract_blob_path(raw: str | None) -> str | None:
    if not raw or not raw.startswith("{"):
        return None
    try:
        doc = json.loads(raw)
    except ValueError:
        return None
    if isinstance(doc, Mapping) and isinstance(doc.get("path"), str):
        return doc["path"]
    return None


class SessionWAL:
    """Thread-safe local NVMe SQLite WAL + content-addressed ``.npy`` sidecar store."""

    def __init__(
        self,
        wal_dir: str | os.PathLike[str],
        *,
        checkpoint_interval_s: float = DEFAULT_CHECKPOINT_INTERVAL_S,
        inline_array_threshold: int = DEFAULT_INLINE_ARRAY_THRESHOLD,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if checkpoint_interval_s <= 0:
            raise ValueError(f"checkpoint_interval_s must be positive, got {checkpoint_interval_s!r}")
        if inline_array_threshold < 0:
            raise ValueError(f"inline_array_threshold must be >= 0, got {inline_array_threshold!r}")
        self.wal_dir = Path(wal_dir).expanduser().resolve()
        if self.wal_dir == Path("/"):
            raise ValueError("wal_dir must not be the filesystem root '/'")
        self.db_path = self.wal_dir / DB_FILENAME
        self.lock_path = self.wal_dir / LOCK_FILENAME
        self.blobs_dir = self.wal_dir / BLOBS_DIRNAME
        self.checkpoint_interval_s = float(checkpoint_interval_s)
        self.inline_array_threshold = int(inline_array_threshold)
        self._clock = clock
        self._lock = threading.RLock()
        self._closed = False
        self._last_checkpoint = float(clock())
        self._lock_fd: int | None = None
        self._conn: sqlite3.Connection | None = None

        _ensure_dir_mode(self.wal_dir, DIR_MODE)
        _ensure_dir_mode(self.blobs_dir, DIR_MODE)

        self._acquire_exclusive_lock()
        try:
            self._open_db()
        except BaseException:
            self._release_exclusive_lock()
            raise

    def __enter__(self) -> "SessionWAL":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _acquire_exclusive_lock(self) -> None:
        fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, FILE_MODE)
        try:
            os.fchmod(fd, FILE_MODE)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SessionWALLockError(
                    f"session WAL at {self.wal_dir} is already locked by another active SessionHost process"
                ) from None
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            payload = f"pid={os.getpid()} acquired_at={self._clock():.3f}\n".encode("utf-8")
            os.write(fd, payload)
            os.fsync(fd)
        except BaseException:
            os.close(fd)
            raise
        self._lock_fd = fd

    def _release_exclusive_lock(self) -> None:
        fd = self._lock_fd
        self._lock_fd = None
        if fd is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(fd)
            except OSError:
                pass

    def _open_db(self) -> None:
        if not self.db_path.exists():
            # Pre-create with 0600 so the file is never world-readable even briefly.
            fd = os.open(self.db_path, os.O_CREAT | os.O_RDWR, FILE_MODE)
            os.close(fd)
        else:
            _ensure_file_mode(self.db_path, FILE_MODE)
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=FULL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA busy_timeout=5000")
            conn.executescript(_SCHEMA_SQL)
            conn.commit()
        except BaseException:
            conn.close()
            raise
        self._conn = conn
        self._harden_db_files()

    def _harden_db_files(self) -> None:
        for suffix in ("", "-wal", "-shm"):
            _ensure_file_mode(Path(f"{self.db_path}{suffix}"), FILE_MODE)

    def _require_open(self) -> sqlite3.Connection:
        if self._closed or self._conn is None:
            raise SessionWALError("SessionWAL is closed")
        return self._conn

    def close(self) -> None:
        """Close SQLite connection and release the exclusive WAL lock (idempotent)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            conn = self._conn
            self._conn = None
            if conn is not None:
                try:
                    conn.close()
                finally:
                    self._harden_db_files()
            self._release_exclusive_lock()

    # -- host_meta ------------------------------------------------------------

    def read_host_meta(self) -> HostMeta | None:
        with self._lock:
            conn = self._require_open()
            row = conn.execute("SELECT * FROM host_meta WHERE id = 1").fetchone()
            if row is None:
                return None
            return HostMeta(
                schema_version=int(row["schema_version"]),
                run_prefix=str(row["run_prefix"]),
                sampler_id=str(row["sampler_id"]),
                incarnation=str(row["incarnation"]),
                epoch=int(row["epoch"]),
                proxy_listen=str(row["proxy_listen"]),
                path_secret_sha256=None if row["path_secret_sha256"] is None else str(row["path_secret_sha256"]),
                status=str(row["status"]),
                updated_at=float(row["updated_at"]),
            )

    def init_or_resume_host(
        self,
        *,
        run_prefix: str,
        sampler_id: str,
        incarnation: str,
        proxy_listen: str,
        path_secret_sha256: str | None = None,
        max_recovery_age_s: float | None = None,
    ) -> tuple[HostMeta, bool]:
        """Initialize a fresh WAL or validate and resume an existing one.

        Returns ``(host_meta, recovered_incarnation)`` where
        ``recovered_incarnation`` is True when unsettled active groups within
        ``max_recovery_age_s`` caused this boot to preserve the prior
        ``incarnation`` while bumping ``epoch``. Raises
        :class:`SessionWALMismatchError` if the existing WAL belongs to a
        different run, sampler, proxy address, secret digest, or schema version.
        """
        with self._lock:
            conn = self._require_open()
            now = float(self._clock())
            existing = self.read_host_meta()
            if existing is None:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO host_meta (
                            id, schema_version, run_prefix, sampler_id, incarnation,
                            epoch, proxy_listen, path_secret_sha256, status, updated_at
                        ) VALUES (1, ?, ?, ?, ?, 1, ?, ?, ?, ?)
                        """,
                        (
                            SCHEMA_VERSION,
                            str(run_prefix),
                            str(sampler_id),
                            str(incarnation),
                            str(proxy_listen),
                            path_secret_sha256,
                            HOST_ACTIVE,
                            now,
                        ),
                    )
                self._harden_db_files()
                meta = self.read_host_meta()
                assert meta is not None
                return meta, False

            if existing.schema_version != SCHEMA_VERSION:
                raise SessionWALMismatchError(
                    f"session WAL schema_version {existing.schema_version} != supported {SCHEMA_VERSION}"
                )
            for field_name, got, want in (
                ("run_prefix", existing.run_prefix, str(run_prefix)),
                ("sampler_id", existing.sampler_id, str(sampler_id)),
                ("proxy_listen", existing.proxy_listen, str(proxy_listen)),
                ("path_secret_sha256", existing.path_secret_sha256, path_secret_sha256),
            ):
                if got != want:
                    raise SessionWALMismatchError(
                        f"session WAL {field_name} mismatch: WAL has {got!r}, spec has {want!r}"
                    )

            active_count = int(
                conn.execute(
                    "SELECT COUNT(*) FROM groups WHERE status IN (?, ?)",
                    ACTIVE_GROUP_STATUSES,
                ).fetchone()[0]
            )
            within_age = (
                max_recovery_age_s is None
                or (now - existing.updated_at) <= float(max_recovery_age_s)
            )
            continue_incarnation = active_count > 0 and within_age
            effective_incarnation = existing.incarnation if continue_incarnation else str(incarnation)
            next_epoch = existing.epoch + 1
            with conn:
                conn.execute(
                    """
                    UPDATE host_meta
                    SET incarnation = ?, epoch = ?, status = ?, updated_at = ?
                    WHERE id = 1
                    """,
                    (effective_incarnation, next_epoch, HOST_ACTIVE, now),
                )
            self._harden_db_files()
            meta = self.read_host_meta()
            assert meta is not None
            return meta, continue_incarnation

    def touch_host_meta(self) -> None:
        """Refresh ``host_meta.updated_at`` to mark the host alive."""
        with self._lock:
            conn = self._require_open()
            with conn:
                conn.execute("UPDATE host_meta SET updated_at = ? WHERE id = 1", (float(self._clock()),))

    def mark_clean_stop(self) -> None:
        """Record a graceful stop and run a WAL checkpoint."""
        with self._lock:
            conn = self._require_open()
            with conn:
                conn.execute(
                    "UPDATE host_meta SET status = ?, updated_at = ? WHERE id = 1",
                    (HOST_CLEAN_STOP, float(self._clock())),
                )
            self.checkpoint("TRUNCATE")

    # -- sidecar binary blobs -------------------------------------------------

    def _resolve_blob_path(self, rel_path: str) -> Path:
        candidate = (self.wal_dir / rel_path).resolve()
        try:
            candidate.relative_to(self.blobs_dir)
        except ValueError as exc:
            raise SessionWALCorruptionError(f"blob path escapes blobs_dir: {rel_path!r}") from exc
        return candidate

    def write_blob(self, array: Any) -> BlobRef:
        """Atomically persist ``array`` as a content-addressed ``.npy`` sidecar file."""
        arr = np.asarray(array)
        if arr.dtype == object:
            raise ValueError("sidecar blobs do not support object arrays")
        buf = io.BytesIO()
        np.save(buf, arr, allow_pickle=False)
        raw = buf.getvalue()
        digest = hashlib.sha256(raw).hexdigest()
        rel_path = f"{BLOBS_DIRNAME}/{digest[:2]}/{digest}.npy"
        target = self._resolve_blob_path(rel_path)

        if not target.exists():
            _ensure_dir_mode(target.parent, DIR_MODE)
            tmp_name = f".{digest}.{os.getpid()}.{threading.get_ident()}.{time.monotonic_ns()}.tmp"
            tmp_path = target.parent / tmp_name
            fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, FILE_MODE)
            try:
                view = memoryview(raw)
                written = 0
                while written < len(raw):
                    written += os.write(fd, view[written:])
                os.fsync(fd)
            except BaseException:
                os.close(fd)
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            os.close(fd)
            try:
                os.replace(tmp_path, target)
            except BaseException:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            _ensure_file_mode(target, FILE_MODE)
            _fsync_dir(target.parent)
        return BlobRef(
            path=rel_path,
            sha256=digest,
            shape=tuple(int(d) for d in arr.shape),
            dtype=str(arr.dtype),
        )

    def read_blob(self, ref: BlobRef | str) -> np.ndarray:
        """Read and verify a sidecar ``.npy`` blob (SHA-256, shape, and dtype)."""
        parsed = BlobRef.from_json(ref) if isinstance(ref, str) else ref
        target = self._resolve_blob_path(parsed.path)
        try:
            raw = target.read_bytes()
        except FileNotFoundError as exc:
            raise SessionWALCorruptionError(f"missing sidecar blob {parsed.path}") from exc
        except OSError as exc:
            raise SessionWALCorruptionError(f"unreadable sidecar blob {parsed.path}: {exc}") from exc
        digest = hashlib.sha256(raw).hexdigest()
        if digest != parsed.sha256:
            raise SessionWALCorruptionError(
                f"sidecar blob checksum mismatch for {parsed.path}: expected {parsed.sha256}, got {digest}"
            )
        try:
            arr = np.load(io.BytesIO(raw), allow_pickle=False)
        except (ValueError, OSError) as exc:
            raise SessionWALCorruptionError(f"corrupted .npy payload in {parsed.path}: {exc}") from exc
        if tuple(int(d) for d in arr.shape) != parsed.shape or str(arr.dtype) != parsed.dtype:
            raise SessionWALCorruptionError(
                f"sidecar blob metadata mismatch for {parsed.path}: expected shape={parsed.shape} "
                f"dtype={parsed.dtype}, got shape={arr.shape} dtype={arr.dtype}"
            )
        return arr

    def _encode_seq_field(self, values: Sequence[int] | Sequence[float], *, dtype: str) -> tuple[str, list[str]]:
        if len(values) <= self.inline_array_threshold:
            return json.dumps(list(values), separators=(",", ":")), []
        ref = self.write_blob(np.asarray(values, dtype=dtype))
        return ref.to_json(), [ref.path]

    def _decode_seq_field(self, raw: str, *, as_int: bool, load_arrays: bool) -> tuple[Any, ...]:
        parsed = _loads_obj(raw)
        if isinstance(parsed, list):
            return tuple(int(x) for x in parsed) if as_int else tuple(float(x) for x in parsed)
        if isinstance(parsed, Mapping) and "path" in parsed:
            if not load_arrays:
                return ()
            arr = self.read_blob(BlobRef.from_dict(parsed))
            values = arr.tolist()
            return tuple(int(x) for x in values) if as_int else tuple(float(x) for x in values)
        raise SessionWALCorruptionError(f"unexpected sequence encoding in WAL: {type(parsed).__name__}")

    def _referenced_blob_paths(self, conn: sqlite3.Connection) -> set[str]:
        cols = ", ".join(_BLOB_COLUMNS)
        refs: set[str] = set()
        for row in conn.execute(f"SELECT {cols} FROM turns"):
            for col in _BLOB_COLUMNS:
                rel = _extract_blob_path(row[col])
                if rel is not None:
                    refs.add(rel)
        return refs

    def _unlink_unreferenced(self, conn: sqlite3.Connection, candidates: Collection[str]) -> int:
        if not candidates:
            return 0
        still_used = self._referenced_blob_paths(conn)
        deleted = 0
        for rel in sorted(set(candidates)):
            if rel in still_used:
                continue
            try:
                target = self._resolve_blob_path(rel)
            except SessionWALCorruptionError:
                continue
            try:
                target.unlink()
                deleted += 1
            except FileNotFoundError:
                continue
            except OSError:
                continue
            try:
                if target.parent != self.blobs_dir and not any(target.parent.iterdir()):
                    target.parent.rmdir()
            except OSError:
                pass
        return deleted

    # -- groups ---------------------------------------------------------------

    def upsert_group(
        self,
        group_key: str,
        *,
        rollout_id: int,
        position: int,
        item: Mapping[str, Any],
        dispense_position: int | None = None,
        round_cursor: Mapping[str, Any] | None = None,
        group_version: int | None = None,
        started_at: float | None = None,
        status: str = GROUP_QUEUED,
    ) -> None:
        if status not in GROUP_STATUSES:
            raise ValueError(f"invalid group status {status!r}")
        with self._lock:
            conn = self._require_open()
            now = float(self._clock())
            with conn:
                conn.execute(
                    """
                    INSERT INTO groups (
                        group_key, rollout_id, position, dispense_position, item_json,
                        round_cursor_json, group_version, started_at, status, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(group_key) DO UPDATE SET
                        rollout_id = excluded.rollout_id,
                        position = excluded.position,
                        dispense_position = excluded.dispense_position,
                        item_json = excluded.item_json,
                        round_cursor_json = excluded.round_cursor_json,
                        group_version = excluded.group_version,
                        started_at = excluded.started_at,
                        status = excluded.status,
                        updated_at = excluded.updated_at
                    """,
                    (
                        str(group_key),
                        int(rollout_id),
                        int(position),
                        None if dispense_position is None else int(dispense_position),
                        _dumps(dict(item)),
                        None if round_cursor is None else _dumps(dict(round_cursor)),
                        None if group_version is None else int(group_version),
                        None if started_at is None else float(started_at),
                        status,
                        now,
                    ),
                )

    def update_group_status(
        self,
        group_key: str,
        status: str,
        *,
        group_version: Any = _UNSET,
        started_at: Any = _UNSET,
        round_cursor: Any = _UNSET,
    ) -> None:
        if status not in GROUP_STATUSES:
            raise ValueError(f"invalid group status {status!r}")
        with self._lock:
            conn = self._require_open()
            sets = ["status = ?", "updated_at = ?"]
            params: list[Any] = [status, float(self._clock())]
            if group_version is not _UNSET:
                sets.append("group_version = ?")
                params.append(None if group_version is None else int(group_version))
            if started_at is not _UNSET:
                sets.append("started_at = ?")
                params.append(None if started_at is None else float(started_at))
            if round_cursor is not _UNSET:
                sets.append("round_cursor_json = ?")
                params.append(None if round_cursor is None else _dumps(dict(round_cursor)))
            params.append(str(group_key))
            with conn:
                conn.execute(f"UPDATE groups SET {', '.join(sets)} WHERE group_key = ?", params)

    def settle_group(
        self,
        group_key: str,
        *,
        status: str = GROUP_SETTLED,
        purge_blobs: bool = True,
    ) -> int:
        """Mark a group ``SETTLED`` or ``ABANDONED``, immediately reclaim its sidecar
        blobs, and run a periodic WAL checkpoint if ``checkpoint_interval_s`` elapsed.

        Returns the number of sidecar blob files deleted from disk.
        """
        if status not in TERMINAL_GROUP_STATUSES:
            raise ValueError(f"settle_group status must be one of {TERMINAL_GROUP_STATUSES}, got {status!r}")
        with self._lock:
            conn = self._require_open()
            now = float(self._clock())
            candidates: list[str] = []
            with conn:
                if purge_blobs:
                    candidates = self._collect_and_clear_group_blobs(conn, str(group_key))
                conn.execute(
                    "UPDATE groups SET status = ?, updated_at = ? WHERE group_key = ?",
                    (status, now, str(group_key)),
                )
                if status == GROUP_SETTLED:
                    conn.execute(
                        "UPDATE trials SET status = ?, updated_at = ? WHERE group_key = ?",
                        (TRIAL_SETTLED, now, str(group_key)),
                    )
            deleted = self._unlink_unreferenced(conn, candidates) if candidates else 0
            self._maybe_periodic_checkpoint(now)
            return deleted

    def _collect_and_clear_group_blobs(self, conn: sqlite3.Connection, group_key: str) -> list[str]:
        cols = ", ".join(f"t.{col}" for col in _BLOB_COLUMNS)
        rows = conn.execute(
            f"""
            SELECT {cols}
            FROM turns AS t
            JOIN sessions AS s ON s.session_id = t.session_id
            JOIN trials AS tr ON tr.trajectory_id = s.trajectory_id
            WHERE tr.group_key = ?
            """,
            (group_key,),
        ).fetchall()
        candidates: list[str] = []
        for row in rows:
            for col in _BLOB_COLUMNS:
                rel = _extract_blob_path(row[col])
                if rel is not None:
                    candidates.append(rel)
        conn.execute(
            """
            UPDATE turns
            SET
                prompt_added_blob = CASE WHEN prompt_added_blob LIKE '{%' THEN '[]' ELSE prompt_added_blob END,
                completion_blob = CASE WHEN completion_blob LIKE '{%' THEN '[]' ELSE completion_blob END,
                logprobs_blob = CASE WHEN logprobs_blob LIKE '{%' THEN '[]' ELSE logprobs_blob END,
                top_ids_blob = NULL,
                top_logprobs_blob = NULL,
                r3_blob = NULL,
                r3_cut = 0
            WHERE session_id IN (
                SELECT s.session_id
                FROM sessions AS s
                JOIN trials AS tr ON tr.trajectory_id = s.trajectory_id
                WHERE tr.group_key = ?
            )
            """,
            (group_key,),
        )
        return candidates

    # -- trials ---------------------------------------------------------------

    def upsert_trial(
        self,
        trajectory_id: str,
        *,
        group_key: str,
        slot_index: int,
        attempt: int,
        proxy_token: str,
        sandbox_handle: Mapping[str, Any] | None = None,
        agent_sentinel_path: str | None = None,
        status: str = TRIAL_OPENING,
        verdict: Mapping[str, Any] | None = None,
        last_turn_at: float | None = None,
    ) -> None:
        if status not in TRIAL_STATUSES:
            raise ValueError(f"invalid trial status {status!r}")
        with self._lock:
            conn = self._require_open()
            now = float(self._clock())
            with conn:
                conn.execute(
                    """
                    INSERT INTO trials (
                        trajectory_id, group_key, slot_index, attempt, proxy_token,
                        sandbox_handle_json, agent_sentinel_path, status, verdict_json,
                        last_turn_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(trajectory_id) DO UPDATE SET
                        group_key = excluded.group_key,
                        slot_index = excluded.slot_index,
                        attempt = excluded.attempt,
                        proxy_token = excluded.proxy_token,
                        sandbox_handle_json = excluded.sandbox_handle_json,
                        agent_sentinel_path = excluded.agent_sentinel_path,
                        status = excluded.status,
                        verdict_json = excluded.verdict_json,
                        last_turn_at = excluded.last_turn_at,
                        updated_at = excluded.updated_at
                    """,
                    (
                        str(trajectory_id),
                        str(group_key),
                        int(slot_index),
                        int(attempt),
                        str(proxy_token),
                        None if sandbox_handle is None else _dumps(dict(sandbox_handle)),
                        None if agent_sentinel_path is None else str(agent_sentinel_path),
                        status,
                        None if verdict is None else _dumps(dict(verdict)),
                        None if last_turn_at is None else float(last_turn_at),
                        now,
                    ),
                )

    def update_trial(
        self,
        trajectory_id: str,
        *,
        sandbox_handle: Any = _UNSET,
        agent_sentinel_path: Any = _UNSET,
        status: Any = _UNSET,
        verdict: Any = _UNSET,
        last_turn_at: Any = _UNSET,
    ) -> None:
        if status is not _UNSET and status not in TRIAL_STATUSES:
            raise ValueError(f"invalid trial status {status!r}")
        with self._lock:
            conn = self._require_open()
            sets = ["updated_at = ?"]
            params: list[Any] = [float(self._clock())]
            if sandbox_handle is not _UNSET:
                sets.append("sandbox_handle_json = ?")
                params.append(None if sandbox_handle is None else _dumps(dict(sandbox_handle)))
            if agent_sentinel_path is not _UNSET:
                sets.append("agent_sentinel_path = ?")
                params.append(None if agent_sentinel_path is None else str(agent_sentinel_path))
            if status is not _UNSET:
                sets.append("status = ?")
                params.append(status)
            if verdict is not _UNSET:
                sets.append("verdict_json = ?")
                params.append(None if verdict is None else _dumps(dict(verdict)))
            if last_turn_at is not _UNSET:
                sets.append("last_turn_at = ?")
                params.append(None if last_turn_at is None else float(last_turn_at))
            params.append(str(trajectory_id))
            with conn:
                conn.execute(f"UPDATE trials SET {', '.join(sets)} WHERE trajectory_id = ?", params)

    # -- sessions & segments --------------------------------------------------

    def upsert_session(
        self,
        session_id: str,
        *,
        trajectory_id: str,
        chain_id: int,
        affinity: str | None = None,
        tools: Sequence[Mapping[str, Any]] = (),
        chain_messages: Sequence[Mapping[str, Any]] = (),
        chain_generated: Sequence[Mapping[str, Any]] = (),
        gateway_state: Mapping[str, Any] | None = None,
    ) -> None:
        with self._lock:
            conn = self._require_open()
            now = float(self._clock())
            with conn:
                conn.execute(
                    """
                    INSERT INTO sessions (
                        session_id, trajectory_id, chain_id, affinity, tools_json,
                        chain_messages_json, chain_generated_json, gateway_state_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(session_id) DO UPDATE SET
                        trajectory_id = excluded.trajectory_id,
                        chain_id = excluded.chain_id,
                        affinity = excluded.affinity,
                        tools_json = excluded.tools_json,
                        chain_messages_json = excluded.chain_messages_json,
                        chain_generated_json = excluded.chain_generated_json,
                        gateway_state_json = excluded.gateway_state_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        str(session_id),
                        str(trajectory_id),
                        int(chain_id),
                        None if affinity is None else str(affinity),
                        _dumps([dict(t) for t in tools]),
                        _dumps([dict(m) for m in chain_messages]),
                        _dumps([dict(m) for m in chain_generated]),
                        _dumps(dict(gateway_state or {})),
                        now,
                    ),
                )

    def upsert_segment(
        self,
        session_id: str,
        segment_index: int,
        *,
        head: Sequence[Mapping[str, Any]] = (),
        base_index: int = 0,
        n_context: int = 0,
        last_stop: str | None = None,
        last_finish: str | None = None,
        compaction_meta: Mapping[str, Any] | None = None,
    ) -> None:
        with self._lock:
            conn = self._require_open()
            with conn:
                conn.execute(
                    """
                    INSERT INTO segments (
                        session_id, segment_index, head_json, base_index, n_context,
                        last_stop, last_finish, compaction_meta_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(session_id, segment_index) DO UPDATE SET
                        head_json = excluded.head_json,
                        base_index = excluded.base_index,
                        n_context = excluded.n_context,
                        last_stop = excluded.last_stop,
                        last_finish = excluded.last_finish,
                        compaction_meta_json = excluded.compaction_meta_json
                    """,
                    (
                        str(session_id),
                        int(segment_index),
                        _dumps([dict(m) for m in head]),
                        int(base_index),
                        int(n_context),
                        last_stop,
                        last_finish,
                        _dumps(dict(compaction_meta or {})),
                    ),
                )

    # -- turns ----------------------------------------------------------------

    def record_turn(
        self,
        session_id: str,
        segment_index: int,
        turn_index: int,
        *,
        kind: str,
        prompt_added: Sequence[int],
        completion: Sequence[int],
        logprobs: Sequence[float],
        finish_reason: str,
        provenance: Mapping[str, Any],
        stop_added: Sequence[int] = (),
        policy_version: int | None = None,
        render_diff: int | None = None,
        parse_error: str | None = None,
        top_ids: Any = None,
        top_logprobs: Any = None,
        routed_experts: Any = None,
        r3_cut: bool = False,
        served_at: float | None = None,
        segment_update: Mapping[str, Any] | None = None,
        session_update: Mapping[str, Any] | None = None,
    ) -> TurnCommitResult:
        """Persist one completed turn atomically.

        Writes and fsyncs all binary sidecar files first, then commits the
        ``turns`` row (plus optional ``segment_update`` / ``session_update`` and
        ``trials.last_turn_at``) inside one SQLite transaction. Clears ``r3_blob``
        from all earlier turns in the same segment and unlinks unreferenced
        replaced R3 sidecar files after commit.
        """
        new_blobs: list[str] = []
        prompt_blob, added = self._encode_seq_field(prompt_added, dtype="int64")
        new_blobs.extend(added)
        completion_blob, added = self._encode_seq_field(completion, dtype="int64")
        new_blobs.extend(added)
        logprobs_blob, added = self._encode_seq_field(logprobs, dtype="float64")
        new_blobs.extend(added)

        top_ids_ref = self.write_blob(top_ids) if top_ids is not None else None
        if top_ids_ref is not None:
            new_blobs.append(top_ids_ref.path)
        top_logprobs_ref = self.write_blob(top_logprobs) if top_logprobs is not None else None
        if top_logprobs_ref is not None:
            new_blobs.append(top_logprobs_ref.path)
        r3_ref = self.write_blob(routed_experts) if routed_experts is not None else None
        if r3_ref is not None:
            new_blobs.append(r3_ref.path)

        with self._lock:
            conn = self._require_open()
            now = float(self._clock())
            evict_candidates: list[str] = []
            try:
                with conn:
                    # Collect earlier turns' r3_blob in the same segment (and any overwritten row's blobs).
                    prev_r3 = conn.execute(
                        """
                        SELECT r3_blob FROM turns
                        WHERE session_id = ? AND segment_index = ? AND turn_index < ? AND r3_blob IS NOT NULL
                        """,
                        (str(session_id), int(segment_index), int(turn_index)),
                    ).fetchall()
                    for row in prev_r3:
                        rel = _extract_blob_path(row["r3_blob"])
                        if rel is not None:
                            evict_candidates.append(rel)

                    existing_same = conn.execute(
                        f"SELECT {', '.join(_BLOB_COLUMNS)} FROM turns "
                        "WHERE session_id = ? AND segment_index = ? AND turn_index = ?",
                        (str(session_id), int(segment_index), int(turn_index)),
                    ).fetchone()
                    if existing_same is not None:
                        for col in _BLOB_COLUMNS:
                            rel = _extract_blob_path(existing_same[col])
                            if rel is not None:
                                evict_candidates.append(rel)

                    conn.execute(
                        """
                        UPDATE turns
                        SET r3_blob = NULL, r3_cut = 0
                        WHERE session_id = ? AND segment_index = ? AND turn_index < ? AND r3_blob IS NOT NULL
                        """,
                        (str(session_id), int(segment_index), int(turn_index)),
                    )
                    conn.execute(
                        """
                        INSERT INTO turns (
                            session_id, segment_index, turn_index, kind, prompt_added_blob,
                            stop_added_json, completion_blob, logprobs_blob, finish_reason,
                            policy_version, provenance_json, render_diff, parse_error,
                            top_ids_blob, top_logprobs_blob, r3_blob, r3_cut, served_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(session_id, segment_index, turn_index) DO UPDATE SET
                            kind = excluded.kind,
                            prompt_added_blob = excluded.prompt_added_blob,
                            stop_added_json = excluded.stop_added_json,
                            completion_blob = excluded.completion_blob,
                            logprobs_blob = excluded.logprobs_blob,
                            finish_reason = excluded.finish_reason,
                            policy_version = excluded.policy_version,
                            provenance_json = excluded.provenance_json,
                            render_diff = excluded.render_diff,
                            parse_error = excluded.parse_error,
                            top_ids_blob = excluded.top_ids_blob,
                            top_logprobs_blob = excluded.top_logprobs_blob,
                            r3_blob = excluded.r3_blob,
                            r3_cut = excluded.r3_cut,
                            served_at = excluded.served_at
                        """,
                        (
                            str(session_id),
                            int(segment_index),
                            int(turn_index),
                            str(kind),
                            prompt_blob,
                            json.dumps([int(t) for t in stop_added], separators=(",", ":")),
                            completion_blob,
                            logprobs_blob,
                            str(finish_reason),
                            None if policy_version is None else int(policy_version),
                            _dumps({str(k): str(v) for k, v in provenance.items()}),
                            None if render_diff is None else int(render_diff),
                            parse_error,
                            None if top_ids_ref is None else top_ids_ref.to_json(),
                            None if top_logprobs_ref is None else top_logprobs_ref.to_json(),
                            None if r3_ref is None else r3_ref.to_json(),
                            int(bool(r3_cut)),
                            None if served_at is None else float(served_at),
                        ),
                    )
                    if segment_update:
                        self._apply_segment_update(conn, str(session_id), int(segment_index), segment_update)
                    if session_update:
                        self._apply_session_update(conn, str(session_id), session_update, now)
                    conn.execute(
                        """
                        UPDATE trials
                        SET last_turn_at = ?, updated_at = ?
                        WHERE trajectory_id = (SELECT trajectory_id FROM sessions WHERE session_id = ?)
                        """,
                        (now, now, str(session_id)),
                    )
            except BaseException:
                # Best-effort cleanup of newly written blobs not referenced by any committed turn.
                self._unlink_unreferenced(conn, new_blobs)
                raise

            evicted = self._unlink_unreferenced(conn, evict_candidates)
            return TurnCommitResult(
                r3_ref=r3_ref,
                top_ids_ref=top_ids_ref,
                top_logprobs_ref=top_logprobs_ref,
                evicted_r3_blobs=evicted,
            )

    @staticmethod
    def _apply_segment_update(
        conn: sqlite3.Connection,
        session_id: str,
        segment_index: int,
        update: Mapping[str, Any],
    ) -> None:
        sets: list[str] = []
        params: list[Any] = []
        if "head" in update:
            sets.append("head_json = ?")
            params.append(_dumps([dict(m) for m in update["head"]]))
        if "base_index" in update:
            sets.append("base_index = ?")
            params.append(int(update["base_index"]))
        if "n_context" in update:
            sets.append("n_context = ?")
            params.append(int(update["n_context"]))
        if "last_stop" in update:
            sets.append("last_stop = ?")
            params.append(update["last_stop"])
        if "last_finish" in update:
            sets.append("last_finish = ?")
            params.append(update["last_finish"])
        if "compaction_meta" in update:
            sets.append("compaction_meta_json = ?")
            params.append(_dumps(dict(update["compaction_meta"] or {})))
        if sets:
            params.extend([session_id, segment_index])
            conn.execute(
                f"UPDATE segments SET {', '.join(sets)} WHERE session_id = ? AND segment_index = ?",
                params,
            )

    @staticmethod
    def _apply_session_update(
        conn: sqlite3.Connection,
        session_id: str,
        update: Mapping[str, Any],
        now: float,
    ) -> None:
        sets = ["updated_at = ?"]
        params: list[Any] = [now]
        if "affinity" in update:
            sets.append("affinity = ?")
            params.append(update["affinity"])
        if "tools" in update:
            sets.append("tools_json = ?")
            params.append(_dumps([dict(t) for t in update["tools"]]))
        if "chain_messages" in update:
            sets.append("chain_messages_json = ?")
            params.append(_dumps([dict(m) for m in update["chain_messages"]]))
        if "chain_generated" in update:
            sets.append("chain_generated_json = ?")
            params.append(_dumps([dict(m) for m in update["chain_generated"]]))
        if "gateway_state" in update:
            sets.append("gateway_state_json = ?")
            params.append(_dumps(dict(update["gateway_state"] or {})))
        params.append(session_id)
        conn.execute(f"UPDATE sessions SET {', '.join(sets)} WHERE session_id = ?", params)

    # -- reads & recovery snapshots -------------------------------------------

    def _row_to_group(self, row: sqlite3.Row) -> GroupRow:
        return GroupRow(
            group_key=str(row["group_key"]),
            rollout_id=int(row["rollout_id"]),
            position=int(row["position"]),
            dispense_position=None if row["dispense_position"] is None else int(row["dispense_position"]),
            item=_loads_obj(row["item_json"]),
            round_cursor=_loads_obj(row["round_cursor_json"]),
            group_version=None if row["group_version"] is None else int(row["group_version"]),
            started_at=None if row["started_at"] is None else float(row["started_at"]),
            status=str(row["status"]),
            updated_at=float(row["updated_at"]),
        )

    def _row_to_trial(self, row: sqlite3.Row) -> TrialRow:
        return TrialRow(
            trajectory_id=str(row["trajectory_id"]),
            group_key=str(row["group_key"]),
            slot_index=int(row["slot_index"]),
            attempt=int(row["attempt"]),
            proxy_token=str(row["proxy_token"]),
            sandbox_handle=_loads_obj(row["sandbox_handle_json"]),
            agent_sentinel_path=None if row["agent_sentinel_path"] is None else str(row["agent_sentinel_path"]),
            status=str(row["status"]),
            verdict=_loads_obj(row["verdict_json"]),
            last_turn_at=None if row["last_turn_at"] is None else float(row["last_turn_at"]),
            updated_at=float(row["updated_at"]),
        )

    def _row_to_session(self, row: sqlite3.Row) -> SessionRow:
        return SessionRow(
            session_id=str(row["session_id"]),
            trajectory_id=str(row["trajectory_id"]),
            chain_id=int(row["chain_id"]),
            affinity=None if row["affinity"] is None else str(row["affinity"]),
            tools=_loads_obj(row["tools_json"], default=[]),
            chain_messages=_loads_obj(row["chain_messages_json"], default=[]),
            chain_generated=_loads_obj(row["chain_generated_json"], default=[]),
            gateway_state=_loads_obj(row["gateway_state_json"], default={}),
            updated_at=float(row["updated_at"]),
        )

    def _row_to_segment(self, row: sqlite3.Row) -> SegmentRow:
        return SegmentRow(
            session_id=str(row["session_id"]),
            segment_index=int(row["segment_index"]),
            head=_loads_obj(row["head_json"], default=[]),
            base_index=int(row["base_index"]),
            n_context=int(row["n_context"]),
            last_stop=None if row["last_stop"] is None else str(row["last_stop"]),
            last_finish=None if row["last_finish"] is None else str(row["last_finish"]),
            compaction_meta=_loads_obj(row["compaction_meta_json"], default={}),
        )

    def _row_to_turn(self, row: sqlite3.Row, *, load_arrays: bool) -> TurnRow:
        top_ids = self.read_blob(row["top_ids_blob"]) if (load_arrays and row["top_ids_blob"]) else None
        top_logprobs = self.read_blob(row["top_logprobs_blob"]) if (load_arrays and row["top_logprobs_blob"]) else None
        routed_experts = self.read_blob(row["r3_blob"]) if (load_arrays and row["r3_blob"]) else None
        return TurnRow(
            session_id=str(row["session_id"]),
            segment_index=int(row["segment_index"]),
            turn_index=int(row["turn_index"]),
            kind=str(row["kind"]),
            prompt_added=self._decode_seq_field(row["prompt_added_blob"], as_int=True, load_arrays=load_arrays),
            stop_added=tuple(int(x) for x in _loads_obj(row["stop_added_json"], default=[])),
            completion=self._decode_seq_field(row["completion_blob"], as_int=True, load_arrays=load_arrays),
            logprobs=self._decode_seq_field(row["logprobs_blob"], as_int=False, load_arrays=load_arrays),
            finish_reason=str(row["finish_reason"]),
            policy_version=None if row["policy_version"] is None else int(row["policy_version"]),
            provenance=_loads_obj(row["provenance_json"], default={}),
            render_diff=None if row["render_diff"] is None else int(row["render_diff"]),
            parse_error=None if row["parse_error"] is None else str(row["parse_error"]),
            top_ids=top_ids,
            top_logprobs=top_logprobs,
            routed_experts=routed_experts,
            r3_cut=bool(row["r3_cut"]),
            served_at=None if row["served_at"] is None else float(row["served_at"]),
        )

    def list_groups(self, *, statuses: Collection[str] | None = None) -> list[GroupRow]:
        with self._lock:
            conn = self._require_open()
            if statuses is None:
                rows = conn.execute("SELECT * FROM groups ORDER BY rollout_id, position, group_key").fetchall()
            else:
                vals = list(statuses)
                if not vals:
                    return []
                placeholders = ", ".join("?" for _ in vals)
                rows = conn.execute(
                    f"SELECT * FROM groups WHERE status IN ({placeholders}) ORDER BY rollout_id, position, group_key",
                    vals,
                ).fetchall()
            return [self._row_to_group(r) for r in rows]

    def list_trials(
        self,
        group_key: str | None = None,
        *,
        statuses: Collection[str] | None = None,
    ) -> list[TrialRow]:
        with self._lock:
            conn = self._require_open()
            clauses: list[str] = []
            params: list[Any] = []
            if group_key is not None:
                clauses.append("group_key = ?")
                params.append(str(group_key))
            if statuses is not None:
                vals = list(statuses)
                if not vals:
                    return []
                placeholders = ", ".join("?" for _ in vals)
                clauses.append(f"status IN ({placeholders})")
                params.extend(vals)
            where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
            rows = conn.execute(
                f"SELECT * FROM trials{where} ORDER BY group_key, slot_index, attempt, trajectory_id",
                params,
            ).fetchall()
            return [self._row_to_trial(r) for r in rows]

    def _load_session_snapshot(self, conn: sqlite3.Connection, row: sqlite3.Row, *, load_arrays: bool) -> SessionSnapshot:
        session = self._row_to_session(row)
        seg_rows = conn.execute(
            "SELECT * FROM segments WHERE session_id = ? ORDER BY segment_index",
            (session.session_id,),
        ).fetchall()
        segments = [self._row_to_segment(r) for r in seg_rows]
        turns_by_segment: dict[int, list[TurnRow]] = {seg.segment_index: [] for seg in segments}
        turn_rows = conn.execute(
            "SELECT * FROM turns WHERE session_id = ? ORDER BY segment_index, turn_index",
            (session.session_id,),
        ).fetchall()
        for t_row in turn_rows:
            turn = self._row_to_turn(t_row, load_arrays=load_arrays)
            turns_by_segment.setdefault(turn.segment_index, []).append(turn)
        return SessionSnapshot(session=session, segments=segments, turns_by_segment=turns_by_segment)

    def load_trial(self, trajectory_id: str, *, load_arrays: bool = True) -> TrialSnapshot | None:
        with self._lock:
            conn = self._require_open()
            t_row = conn.execute("SELECT * FROM trials WHERE trajectory_id = ?", (str(trajectory_id),)).fetchone()
            if t_row is None:
                return None
            trial = self._row_to_trial(t_row)
            s_rows = conn.execute(
                "SELECT * FROM sessions WHERE trajectory_id = ? ORDER BY chain_id, session_id",
                (trial.trajectory_id,),
            ).fetchall()
            sessions = [self._load_session_snapshot(conn, s, load_arrays=load_arrays) for s in s_rows]
            return TrialSnapshot(trial=trial, sessions=sessions)

    def load_group(self, group_key: str, *, load_arrays: bool = True) -> GroupSnapshot | None:
        with self._lock:
            conn = self._require_open()
            g_row = conn.execute("SELECT * FROM groups WHERE group_key = ?", (str(group_key),)).fetchone()
            if g_row is None:
                return None
            group = self._row_to_group(g_row)
            t_rows = conn.execute(
                "SELECT * FROM trials WHERE group_key = ? ORDER BY slot_index, attempt, trajectory_id",
                (group.group_key,),
            ).fetchall()
            trials: list[TrialSnapshot] = []
            for t_row in t_rows:
                trial = self._row_to_trial(t_row)
                s_rows = conn.execute(
                    "SELECT * FROM sessions WHERE trajectory_id = ? ORDER BY chain_id, session_id",
                    (trial.trajectory_id,),
                ).fetchall()
                sessions = [self._load_session_snapshot(conn, s, load_arrays=load_arrays) for s in s_rows]
                trials.append(TrialSnapshot(trial=trial, sessions=sessions))
            return GroupSnapshot(group=group, trials=trials)

    def load_active_groups(self, *, load_arrays: bool = True) -> list[GroupSnapshot]:
        """Load every ``QUEUED`` or ``ACTIVE`` group with its full trial/session/turn tree."""
        with self._lock:
            groups = self.list_groups(statuses=ACTIVE_GROUP_STATUSES)
            out: list[GroupSnapshot] = []
            for group in groups:
                snap = self.load_group(group.group_key, load_arrays=load_arrays)
                if snap is not None:
                    out.append(snap)
            return out

    # -- GC & checkpoint ------------------------------------------------------

    def gc_group_blobs(self, group_key: str) -> int:
        """Clear blob references for ``group_key`` and delete any unreferenced sidecar files."""
        with self._lock:
            conn = self._require_open()
            with conn:
                candidates = self._collect_and_clear_group_blobs(conn, str(group_key))
            return self._unlink_unreferenced(conn, candidates)

    def checkpoint(self, mode: str = "TRUNCATE") -> tuple[int, int, int]:
        """Execute ``PRAGMA wal_checkpoint(<mode>)`` and return ``(busy, log, checkpointed)``."""
        mode_up = mode.upper()
        if mode_up not in ("PASSIVE", "FULL", "RESTART", "TRUNCATE"):
            raise ValueError(f"unsupported SQLite checkpoint mode {mode!r}")
        with self._lock:
            conn = self._require_open()
            row = conn.execute(f"PRAGMA wal_checkpoint({mode_up})").fetchone()
            self._last_checkpoint = float(self._clock())
            self._harden_db_files()
            return (int(row[0]), int(row[1]), int(row[2]))

    def _maybe_periodic_checkpoint(self, now: float) -> bool:
        if (now - self._last_checkpoint) >= self.checkpoint_interval_s:
            self.checkpoint("TRUNCATE")
            return True
        return False

    def gc_and_checkpoint(
        self,
        *,
        purge_settled_older_than_s: float = 0.0,
        sweep_orphan_blobs: bool = True,
        truncate: bool = True,
    ) -> GCStats:
        """Purge terminal groups older than ``purge_settled_older_than_s``, sweep
        unreferenced or orphaned sidecar blobs/tmp files, and checkpoint the WAL."""
        with self._lock:
            conn = self._require_open()
            now = float(self._clock())
            cutoff = now - float(purge_settled_older_than_s)
            terminal_keys = [
                str(r["group_key"])
                for r in conn.execute(
                    "SELECT group_key FROM groups WHERE status IN (?, ?) AND updated_at <= ?",
                    (*TERMINAL_GROUP_STATUSES, cutoff),
                ).fetchall()
            ]
            blob_candidates: list[str] = []
            with conn:
                for key in terminal_keys:
                    blob_candidates.extend(self._collect_and_clear_group_blobs(conn, key))
                if terminal_keys:
                    placeholders = ", ".join("?" for _ in terminal_keys)
                    conn.execute(f"DELETE FROM groups WHERE group_key IN ({placeholders})", terminal_keys)
            blobs_deleted = self._unlink_unreferenced(conn, blob_candidates)
            orphan_deleted = self._sweep_orphan_blobs(conn) if sweep_orphan_blobs else 0
            self.checkpoint("TRUNCATE" if truncate else "PASSIVE")
            return GCStats(
                blobs_deleted=blobs_deleted,
                groups_purged=len(terminal_keys),
                orphan_blobs_deleted=orphan_deleted,
                checkpointed=True,
            )

    def _sweep_orphan_blobs(self, conn: sqlite3.Connection) -> int:
        referenced = self._referenced_blob_paths(conn)
        removed = 0
        if not self.blobs_dir.exists():
            return 0
        for shard in sorted(self.blobs_dir.iterdir()):
            if not shard.is_dir():
                try:
                    shard.unlink()
                    removed += 1
                except OSError:
                    pass
                continue
            for entry in sorted(shard.iterdir()):
                if not entry.is_file():
                    continue
                rel = entry.relative_to(self.wal_dir).as_posix()
                if entry.name.endswith(".tmp") or rel not in referenced:
                    try:
                        entry.unlink()
                        removed += 1
                    except OSError:
                        pass
            try:
                if not any(shard.iterdir()):
                    shard.rmdir()
            except OSError:
                pass
        return removed

    def disk_usage_bytes(self) -> int:
        """Total bytes currently stored under ``wal_dir`` (DB, WAL/SHM, lock, and blobs)."""
        total = 0
        if not self.wal_dir.exists():
            return 0
        for path in self.wal_dir.rglob("*"):
            if path.is_file():
                try:
                    total += path.stat().st_size
                except OSError:
                    pass
        return total
