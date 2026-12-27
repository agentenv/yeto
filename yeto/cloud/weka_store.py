"""A shared WekaFS mount. The checkpoint tree and the object API use the same files."""

from __future__ import annotations

import contextlib
import fcntl
import json
import math
import os
import random
import re
import socket
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from yeto.rl.engine.object_store import LINK_UNSUPPORTED, DirectoryObjectStore, ObjectStoreError, _fsync_dir
from yeto.rl.engine.resume import LATEST, CheckpointStore, _fsync

WEKA_SCHEME = "weka"
URI_ENV = "YETO_RL_STORE_WEKA_URI"
VERIFY_MOUNT_ENV = "YETO_RL_STORE_WEKA_VERIFY_MOUNT"
LOCK_TTL_ENV = "YETO_RL_STORE_WEKA_LOCK_TTL_S"
UNSAFE_FUSE_FSTYPES = frozenset({"s3fs", "fuse.s3fs", "goofys", "fuse.goofys", "gcsfuse", "fuse.gcsfuse",
                                "mountpoint-s3", "fuse.mountpoint-s3", "rclone", "fuse.rclone", "ossfs", "fuse.ossfs"})
WEKA_FSTYPES = frozenset({"wekafs", "fuse.wekafs"})


def parse_weka_uri(uri: str) -> str:
    scheme, _, raw = uri.partition("://")
    path = PurePosixPath("/" + raw.lstrip("/"))
    if scheme != WEKA_SCHEME or path == PurePosixPath("/") or ".." in path.parts or "\0" in raw:
        raise ValueError(f"invalid WekaFS URI {uri!r}, expected weka:///absolute/path without '..'")
    return str(path)


def island_envs(uri: str) -> dict[str, str]:
    from yeto.rl.engine.resume import STORE_IMPL_ENV

    parse_weka_uri(uri)
    return {STORE_IMPL_ENV: "yeto.cloud.weka_store:store_from_env", URI_ENV: uri,
            **{k: os.environ[k] for k in (LOCK_TTL_ENV, VERIFY_MOUNT_ENV) if k in os.environ}}


def detect_mount_fstype(path: str | os.PathLike[str], *, mounts_path: str = "/proc/mounts") -> str | None:
    target = Path(path).expanduser().resolve()
    try:
        lines = Path(mounts_path).read_text(errors="surrogateescape").splitlines()
    except OSError:
        return None
    best, found = 0, None
    for line in lines:
        fields = line.split()
        if len(fields) < 3:
            continue
        mount = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), fields[1])
        if len(mount) >= best and target.is_relative_to(mount):
            best, found = len(mount), fields[2].lower()
            # Generic FUSE mounts often put the driver only in fs_spec.
            source = fields[0].lower().split(":", 1)[0].split("#", 1)[0].rsplit("/", 1)[-1]
            if source in UNSAFE_FUSE_FSTYPES:
                found = source
    return found


def _verify(env: Mapping[str, str]) -> bool:
    return env.get(VERIFY_MOUNT_ENV, "").strip().lower() in ("true", "1", "yes", "on")


def check_weka_mount(path: str | os.PathLike[str], *, verify_mount: bool | None = None,
                     mounts_path: str = "/proc/mounts") -> str | None:
    fs = detect_mount_fstype(path, mounts_path=mounts_path)
    if fs in UNSAFE_FUSE_FSTYPES:
        raise ObjectStoreError(f"unsafe FUSE bucket mount {fs} at {path} lacks atomic POSIX store operations")
    bucket = Path("~/yeto-checkpoint-store").expanduser()
    target = Path(path).expanduser()
    if fs not in WEKA_FSTYPES and (target.is_relative_to(bucket) or target.resolve().is_relative_to(bucket.resolve())):
        raise ObjectStoreError(f"unsafe bucket mount at {path}, expected a verified wekafs mount")
    if verify_mount is None:
        verify_mount = _verify(os.environ)
    if verify_mount and fs not in WEKA_FSTYPES:
        raise ObjectStoreError(f"expected a wekafs mount at {path}, detected {fs or 'unknown filesystem'}")
    return fs


@dataclass(frozen=True)
class _Lock:
    stat: os.stat_result
    owner: str | None


def _read_lock(path: Path) -> _Lock:
    with path.open("rb") as fh:
        st = os.fstat(fh.fileno())
        try:
            record = json.load(fh)
            owner = record.get("owner", record.get("token"))
        except (ValueError, AttributeError):
            owner = None  # legacy incomplete locks are still subject to the full TTL
        return _Lock(st, owner)


class WekaObjectStore(DirectoryObjectStore):
    kind = WEKA_SCHEME
    buffer_shards = True
    atomic_create = True
    conditional_writes = True

    def __init__(self, root: str | os.PathLike[str], *, verify_mount: bool | None = None,
                 mounts_path: str = "/proc/mounts", lock_timeout_s: float = 150,
                 stale_lock_s: float | None = None, environ: Mapping[str, str] | None = None) -> None:
        super().__init__(root)
        env = os.environ if environ is None else environ
        self.fstype = check_weka_mount(self.root, verify_mount=_verify(env) if verify_mount is None else verify_mount,
                                       mounts_path=mounts_path)
        self.stale_lock_s = float(env.get(LOCK_TTL_ENV, "120") if stale_lock_s is None else stale_lock_s)
        self.lock_timeout_s = float(lock_timeout_s)
        if not (0 < self.stale_lock_s < math.inf and 0 <= self.lock_timeout_s < math.inf):
            raise ValueError("WekaFS lock TTL must be positive and timeout non-negative")
        self.lock_path = self.root / ".weka-replace-if.tmp"

    def local_path_for(self, key: str) -> Path:
        """The object and the mounted file share the same namespace."""
        return self._path(key)

    def _link(self, tmp: Path, path: Path) -> None:
        try:
            os.link(tmp, path)
        except OSError as error:
            if self.fstype in WEKA_FSTYPES or error.errno not in LINK_UNSUPPORTED:
                raise
            # Local directory emulation without hard links. Serialize the
            # check and rename on the stable directory inode across processes.
            fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                if path.exists():
                    raise FileExistsError(path)
                os.replace(tmp, path)
            finally:
                os.close(fd)

    @contextlib.contextmanager
    def _probe(self, *, pin: bool = False) -> Iterator[tuple[Path, os.stat_result]]:
        """Sample the filesystem clock. Pin probes used as retirement claims."""
        path = self.root / f".probe.{uuid.uuid4().hex}.tmp"
        with path.open("xb") as fh:
            try:
                if pin:
                    os.fchmod(fh.fileno(), 0o644)
                    fcntl.flock(fh, fcntl.LOCK_EX)
                yield path, os.fstat(fh.fileno())
            finally:
                path.unlink(missing_ok=True)

    @contextlib.contextmanager
    def _reap_lock(self) -> Iterator[float]:
        """Serialize retirement and the final publish check across all owners.

        A probe becomes the mutex by link. Only an expired, unlocked probe
        can be abandoned by a crashed process. Never modify another UID's file.
        """
        claim = self.root / ".weka-replace-if.reap.lock.tmp"
        deadline = time.monotonic() + self.lock_timeout_s
        while True:
            with self._probe(pin=True) as (probe, st):
                try:
                    self._link(probe, claim)
                except FileExistsError:
                    try:
                        with claim.open("rb") as fh:
                            old = os.fstat(fh.fileno())
                            if st.st_mtime - old.st_mtime > self.stale_lock_s:
                                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                                if os.path.samestat(old, claim.stat()):
                                    claim.unlink()
                                    continue
                    except FileNotFoundError:
                        continue
                    except BlockingIOError:
                        pass
                else:
                    try:
                        yield st.st_mtime
                    finally:
                        with contextlib.suppress(FileNotFoundError):
                            if os.path.samestat(st, claim.stat()):
                                claim.unlink()
                    return
            if time.monotonic() >= deadline:
                raise ObjectStoreError("timed out waiting for WekaFS lock retirement")
            time.sleep(0.005)

    def _matches(self, lock: _Lock, *, stale_at: float | None = None) -> bool:
        try:
            current = _read_lock(self.lock_path)
            return (os.path.samestat(lock.stat, current.stat) and current.owner == lock.owner
                    and (stale_at is None or stale_at - current.stat.st_mtime > self.stale_lock_s)
                    and os.path.samestat(current.stat, self.lock_path.stat()))
        except FileNotFoundError:
            return False

    def _verify_lock_held(self, lock: _Lock) -> None:
        if not self._matches(lock):
            raise ObjectStoreError("WekaFS lock lost before publication")

    def _publish_locked(self, tmp: Path, path: Path, lock: _Lock) -> None:
        with self._reap_lock() as now:
            if now - lock.stat.st_mtime > self.stale_lock_s:
                raise ObjectStoreError("WekaFS lock expired before publication")
            self._verify_lock_held(lock)
            os.replace(tmp, path)
        _fsync_dir(path.parent)

    def write_exclusive(self, key: str, data: bytes) -> None:
        path = self._path(key)
        with self._staged(path, data) as tmp, self._replace_lock() as lock:
            self._publish_locked(tmp, path, lock)

    def _retire(self, lock: _Lock | None = None) -> bool:
        """Release our generation, or recheck a stale observation under the mutex."""
        reaping = lock is None
        if lock is None:
            try:
                lock = _read_lock(self.lock_path)
            except FileNotFoundError:
                return True  # raced a release, try acquiring again
            with self._probe() as (_, probe):
                if probe.st_mtime - lock.stat.st_mtime <= self.stale_lock_s:
                    return False
        with self._reap_lock() as now:
            if not self._matches(lock, stale_at=now if reaping else None):
                return False
            try:
                if reaping:
                    stale = self.root / f".reap.{uuid.uuid4().hex}.tmp"
                    os.replace(self.lock_path, stale)
                    stale.unlink()
                else:
                    self.lock_path.unlink()
            except FileNotFoundError:
                return False
            return True

    def _acquire(self) -> _Lock:
        # Stage afresh on every attempt. Time spent waiting for the previous
        # owner must not count against the new lock's filesystem timestamp.
        token = uuid.uuid4().hex
        tmp = self.root / f".weka-lock.{token}.tmp"
        with tmp.open("x") as fh:
            try:
                os.fchmod(fh.fileno(), 0o644)
                json.dump(dict(owner=token, host=socket.gethostname(), pid=os.getpid(), acquired_at=time.time()), fh)
                fh.flush()
                os.fsync(fh.fileno())
                lock = _Lock(os.fstat(fh.fileno()), token)
                self._link(tmp, self.lock_path)
                return lock
            finally:
                tmp.unlink(missing_ok=True)

    @contextlib.contextmanager
    def _replace_lock(self) -> Iterator[_Lock]:
        self.root.mkdir(parents=True, exist_ok=True)
        deadline, delay = time.monotonic() + self.lock_timeout_s, 0.005
        while True:
            try:
                lock = self._acquire()
                break
            except FileExistsError:
                if self._retire():
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ObjectStoreError(f"timed out waiting for WekaFS lock {self.lock_path}") from None
                time.sleep(min(remaining, random.uniform(delay / 2, delay)))
                delay = min(delay * 2, 0.25)
        try:
            self._verify_lock_held(lock)
            yield lock
        finally:
            self._retire(lock)


class WekaStore(CheckpointStore):
    kind = WEKA_SCHEME

    def __init__(self, root: str | os.PathLike[str], **kwargs: Any) -> None:
        super().__init__(root)
        self.objects = WekaObjectStore(self.root, **kwargs)
        self.uri = f"{WEKA_SCHEME}://{self.root.absolute()}"

    def commit(self, paths: Sequence[str] | None = None) -> float:
        start = time.monotonic()
        dirs = {self.root}
        files = {self.root / LATEST}
        for rel in paths or ():
            path = self.root / rel
            dirs.add(path.parent)
            if path.is_dir():
                # put_directory commits a whole checkpoint by directory name.
                for top, _, names in os.walk(path):
                    dirs.add(Path(top))
                    files.update(Path(top, name) for name in names)
            else:
                files.add(path)
        for path in files:
            with contextlib.suppress(FileNotFoundError):  # deleted, or before the first cut
                _fsync(path)
        for directory in sorted(dirs, key=lambda d: len(d.parts), reverse=True):
            if directory.is_dir():
                _fsync_dir(directory)
        return time.monotonic() - start


def store_from_env(path, *, environ=None, **kwargs) -> WekaStore:
    return WekaStore(path, environ=environ, **kwargs)


def store_from_uri(uri, *, environ=None, **kwargs) -> WekaStore:
    return store_from_env(parse_weka_uri(uri), environ=environ, **kwargs)


def head_objects(uri, *, environ=None, **kwargs) -> WekaObjectStore:
    return WekaObjectStore(parse_weka_uri(uri), environ=environ, **kwargs)


class WekaStoreFiles:
    """The head's StoreFiles port over the same shared directory."""

    def __init__(self, root: str | os.PathLike[str], **kwargs: Any) -> None:
        self.objects = WekaObjectStore(root, **kwargs)

    def read(self, rel: str) -> bytes | None:
        return self.objects.read(rel)

    def write(self, rel: str, data: bytes) -> None:
        self.objects.write(rel, data)
