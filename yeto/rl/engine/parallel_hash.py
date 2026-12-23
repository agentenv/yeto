"""Parallel chunked BLAKE3 / multi-threaded SHA-256 weight verification.

Eliminates the single-threaded Python SHA-256 verification bottleneck on
high-bandwidth local storage (such as ``/dev/shm`` fast recovery and direct
weight streaming) while maintaining full backward compatibility with legacy
single-file SHA-256 manifests.

Supported algorithms:
  * ``blake3``: multi-threaded SIMD BLAKE3 hashing when the optional ``blake3``
    package is installed (uses ``max_threads`` and ``update_mmap`` when
    available).
  * ``sha256_parallel``: automatic zero-extra-dependency fallback computing a
    deterministic domain-separated Merkle root over fixed-size chunks (default
    8 MiB) via a bounded :class:`concurrent.futures.ThreadPoolExecutor`. Each
    chunk invokes OpenSSL's GIL-releasing ``hashlib.sha256`` across worker
    threads with zero-copy ``mmap`` file views (falling back to bounded
    ``os.pread`` when ``mmap`` is unavailable).
  * ``sha256``: legacy single-stream whole-file SHA-256 hex digest for reading
    existing ``yeto.rl.weight-fast-cache/v1`` manifests or explicit legacy
    verification.
"""

from __future__ import annotations

import collections
import concurrent.futures
import hashlib
import mmap
import os
import struct
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ALGO_BLAKE3 = "blake3"
ALGO_SHA256_PARALLEL = "sha256_parallel"
ALGO_SHA256 = "sha256"
ALGO_AUTO = "auto"

SUPPORTED_HASH_ALGOS: tuple[str, ...] = (
    ALGO_BLAKE3,
    ALGO_SHA256_PARALLEL,
    ALGO_SHA256,
)
VALID_CONFIG_ALGOS: tuple[str, ...] = (
    ALGO_AUTO,
    ALGO_BLAKE3,
    ALGO_SHA256_PARALLEL,
    ALGO_SHA256,
)

DEFAULT_CHUNK_BYTES = 8 * 1024 * 1024  # 8 MiB chunks
STREAM_SUBCHUNK_BYTES = 1 * 1024 * 1024  # 1 MiB subchunks for parallel stream-chunk hashing
MIN_CHUNK_BYTES = 1024
MAX_DEFAULT_WORKERS = 8
_LEGACY_READ_CHUNK = 4 * 1024 * 1024  # 4 MiB read buffer for legacy sha256
_GIB = 1024 ** 3
_SHA256_PARALLEL_DOMAIN = b"yeto.sha256_parallel.v1:"


def _load_blake3_module() -> Any | None:
    try:
        import blake3  # type: ignore[import-not-found]
    except ImportError:
        return None
    return blake3


def blake3_available() -> bool:
    """Return True when the optional ``blake3`` package is importable."""
    return _load_blake3_module() is not None


def default_hash_workers(cpu_count: int | None = None) -> int:
    """Bounded default worker thread count: ``min(8, max(2, cpu_count // 4))``."""
    if cpu_count is None:
        cpus = os.cpu_count() or 4
    else:
        if isinstance(cpu_count, bool) or not isinstance(cpu_count, int) or cpu_count < 1:
            raise ValueError(f"cpu_count must be an integer >= 1, got {cpu_count!r}")
        cpus = cpu_count
    return min(MAX_DEFAULT_WORKERS, max(2, cpus // 4))


def default_hash_algo(*, prefer_blake3: bool = True) -> str:
    """Default parallel hash algorithm: ``blake3`` when installed, else ``sha256_parallel``."""
    if prefer_blake3 and blake3_available():
        return ALGO_BLAKE3
    return ALGO_SHA256_PARALLEL


def resolve_hash_algo(
    algo: str | None = None,
    *,
    allow_fallback: bool = True,
    blake3_hasher: Callable[[bytes | bytearray | memoryview], str] | None = None,
) -> str:
    """Validate and resolve a configured or requested hash algorithm name."""
    if algo is None or algo == ALGO_AUTO:
        if blake3_hasher is not None:
            return ALGO_BLAKE3
        return default_hash_algo()
    if not isinstance(algo, str):
        raise ValueError(f"hash algorithm must be a string, got {algo!r}")
    norm = algo.strip().lower()
    if norm == ALGO_AUTO:
        if blake3_hasher is not None:
            return ALGO_BLAKE3
        return default_hash_algo()
    if norm == ALGO_BLAKE3:
        if blake3_hasher is not None or blake3_available():
            return ALGO_BLAKE3
        if allow_fallback:
            return ALGO_SHA256_PARALLEL
        raise ValueError("hash algorithm 'blake3' requested but 'blake3' package is not installed")
    if norm in (ALGO_SHA256_PARALLEL, ALGO_SHA256):
        return norm
    raise ValueError(
        f"unsupported hash algorithm {algo!r} (expected one of {list(VALID_CONFIG_ALGOS)})"
    )


def _validate_chunk_bytes(chunk_bytes: int) -> int:
    if isinstance(chunk_bytes, bool) or not isinstance(chunk_bytes, int) or chunk_bytes < MIN_CHUNK_BYTES:
        raise ValueError(f"chunk_bytes must be an integer >= {MIN_CHUNK_BYTES}, got {chunk_bytes!r}")
    return int(chunk_bytes)


def _validate_workers(workers: int | None) -> int:
    if workers is None:
        return default_hash_workers()
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError(f"workers must be an integer >= 1, got {workers!r}")
    return int(workers)


@dataclass(frozen=True)
class HashResult:
    """Digest and throughput metrics produced by a hash or verification pass."""

    digest: str
    algo: str
    size_bytes: int
    chunk_bytes: int
    workers: int
    elapsed_s: float

    @property
    def throughput_gib_s(self) -> float:
        """Observed hashing throughput in GiB/s."""
        if self.size_bytes <= 0 or self.elapsed_s <= 0.0:
            return 0.0
        return (self.size_bytes / _GIB) / self.elapsed_s


# ------------------------------------------------------------------ core implementations


def _finalize_sha256_parallel(total_len: int, chunk_bytes: int, leaf_digests: Sequence[bytes]) -> str:
    root = hashlib.sha256(_SHA256_PARALLEL_DOMAIN)
    root.update(struct.pack(">QQ", int(total_len), int(chunk_bytes)))
    for leaf in leaf_digests:
        root.update(leaf)
    return root.hexdigest()


def _make_blake3_hasher(mod: Any, *, workers: int) -> Any:
    ctor = mod.blake3
    try:
        return ctor(max_threads=workers)
    except TypeError:
        return ctor()


def _blake3_buffer(
    mv: memoryview,
    *,
    chunk_bytes: int,
    workers: int,
    blake3_hasher: Callable[[bytes | bytearray | memoryview], str] | None = None,
) -> str:
    if blake3_hasher is not None:
        return str(blake3_hasher(mv))
    mod = _load_blake3_module()
    if mod is None:
        raise ValueError("hash algorithm 'blake3' requested but 'blake3' package is not installed")
    hasher = _make_blake3_hasher(mod, workers=workers)
    total = len(mv)
    if total == 0:
        return str(hasher.hexdigest())
    if total <= chunk_bytes:
        hasher.update(mv)
        return str(hasher.hexdigest())
    for off in range(0, total, chunk_bytes):
        sub = mv[off : min(total, off + chunk_bytes)]
        try:
            hasher.update(sub)
        finally:
            sub.release()
    return str(hasher.hexdigest())


def _blake3_file(
    path: Path,
    *,
    size_bytes: int,
    chunk_bytes: int,
    workers: int,
    blake3_hasher: Callable[[bytes | bytearray | memoryview], str] | None = None,
) -> str:
    if blake3_hasher is not None:
        if size_bytes == 0:
            return str(blake3_hasher(b""))
        with path.open("rb") as fh:
            try:
                with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                    mv = memoryview(mm)
                    try:
                        return str(blake3_hasher(mv))
                    finally:
                        mv.release()
            except (OSError, ValueError):
                return str(blake3_hasher(fh.read()))

    mod = _load_blake3_module()
    if mod is None:
        raise ValueError("hash algorithm 'blake3' requested but 'blake3' package is not installed")
    hasher = _make_blake3_hasher(mod, workers=workers)
    if size_bytes == 0:
        return str(hasher.hexdigest())
    update_mmap = getattr(hasher, "update_mmap", None)
    if callable(update_mmap):
        try:
            update_mmap(os.fspath(path))
            return str(hasher.hexdigest())
        except (OSError, ValueError, TypeError):
            hasher = _make_blake3_hasher(mod, workers=workers)
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_bytes)
            if not chunk:
                break
            hasher.update(chunk)
    return str(hasher.hexdigest())


def _sha256_parallel_buffer(
    mv: memoryview,
    *,
    chunk_bytes: int,
    workers: int,
    executor: concurrent.futures.ThreadPoolExecutor | None = None,
) -> str:
    total = len(mv)
    if total == 0:
        return _finalize_sha256_parallel(0, chunk_bytes, ())
    ranges = [(off, min(total, off + chunk_bytes)) for off in range(0, total, chunk_bytes)]
    if len(ranges) == 1 or workers <= 1:
        leaves: list[bytes] = []
        for s, e in ranges:
            sub = mv[s:e]
            try:
                leaves.append(hashlib.sha256(sub).digest())
            finally:
                sub.release()
        return _finalize_sha256_parallel(total, chunk_bytes, leaves)

    def _hash_range(bounds: tuple[int, int]) -> bytes:
        s, e = bounds
        sub = mv[s:e]
        try:
            return hashlib.sha256(sub).digest()
        finally:
            sub.release()

    if executor is not None:
        leaves = list(executor.map(_hash_range, ranges))
    else:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(workers, len(ranges)),
            thread_name_prefix="yeto-phash",
        ) as pool:
            leaves = list(pool.map(_hash_range, ranges))
    return _finalize_sha256_parallel(total, chunk_bytes, leaves)


def _pread_exact(fd: int, offset: int, length: int) -> bytes:
    parts: list[bytes] = []
    pos = offset
    remaining = length
    while remaining > 0:
        piece = os.pread(fd, remaining, pos)
        if not piece:
            raise EOFError(f"short os.pread at offset {pos}: {remaining} bytes remaining")
        parts.append(piece)
        pos += len(piece)
        remaining -= len(piece)
    return parts[0] if len(parts) == 1 else b"".join(parts)


def _sha256_parallel_file_pread(
    fd: int,
    *,
    size_bytes: int,
    chunk_bytes: int,
    workers: int,
    executor: concurrent.futures.ThreadPoolExecutor | None = None,
) -> str:
    ranges = [(off, min(size_bytes, off + chunk_bytes)) for off in range(0, size_bytes, chunk_bytes)]
    if len(ranges) == 1 or workers <= 1:
        leaves = [hashlib.sha256(_pread_exact(fd, s, e - s)).digest() for s, e in ranges]
        return _finalize_sha256_parallel(size_bytes, chunk_bytes, leaves)

    def _hash_pread(bounds: tuple[int, int]) -> bytes:
        s, e = bounds
        return hashlib.sha256(_pread_exact(fd, s, e - s)).digest()

    leaves = []
    batch_size = max(2, workers * 2)
    owns_pool = executor is None
    pool = executor or concurrent.futures.ThreadPoolExecutor(
        max_workers=min(workers, len(ranges)),
        thread_name_prefix="yeto-phash",
    )
    try:
        for i in range(0, len(ranges), batch_size):
            batch = ranges[i : i + batch_size]
            leaves.extend(pool.map(_hash_pread, batch))
    finally:
        if owns_pool:
            pool.shutdown(wait=True)
    return _finalize_sha256_parallel(size_bytes, chunk_bytes, leaves)


def _sha256_parallel_file(
    path: Path,
    *,
    size_bytes: int,
    chunk_bytes: int,
    workers: int,
    executor: concurrent.futures.ThreadPoolExecutor | None = None,
) -> str:
    if size_bytes == 0:
        return _finalize_sha256_parallel(0, chunk_bytes, ())
    fd = os.open(os.fspath(path), os.O_RDONLY)
    try:
        try:
            mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
        except (OSError, ValueError):
            return _sha256_parallel_file_pread(
                fd,
                size_bytes=size_bytes,
                chunk_bytes=chunk_bytes,
                workers=workers,
                executor=executor,
            )
        try:
            mv = memoryview(mm)
            try:
                return _sha256_parallel_buffer(
                    mv,
                    chunk_bytes=chunk_bytes,
                    workers=workers,
                    executor=executor,
                )
            finally:
                mv.release()
        finally:
            mm.close()
    finally:
        os.close(fd)


def _sha256_legacy_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_LEGACY_READ_CHUNK)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _read_exact_chunk(reader: Any, chunk_bytes: int) -> bytes:
    """Read up to ``chunk_bytes`` bytes, looping only on short non-EOF reads."""
    first = reader.read(chunk_bytes)
    if not first or len(first) == chunk_bytes:
        return first
    parts = [first]
    got = len(first)
    while got < chunk_bytes:
        more = reader.read(chunk_bytes - got)
        if not more:
            break
        parts.append(more)
        got += len(more)
    return b"".join(parts)


# ------------------------------------------------------------------ public API


def hash_buffer(
    data: bytes | bytearray | memoryview,
    *,
    algo: str | None = None,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    workers: int | None = None,
    allow_fallback: bool = True,
    blake3_hasher: Callable[[bytes | bytearray | memoryview], str] | None = None,
    executor: concurrent.futures.ThreadPoolExecutor | None = None,
) -> HashResult:
    """Compute digest of an in-memory buffer with throughput timing."""
    eff_algo = resolve_hash_algo(algo, allow_fallback=allow_fallback, blake3_hasher=blake3_hasher)
    eff_chunk = _validate_chunk_bytes(chunk_bytes)
    eff_workers = 1 if eff_algo == ALGO_SHA256 else _validate_workers(workers)

    mv = memoryview(data)
    size_bytes = len(mv)
    t0 = time.perf_counter()
    try:
        if eff_algo == ALGO_BLAKE3:
            digest = _blake3_buffer(
                mv,
                chunk_bytes=eff_chunk,
                workers=eff_workers,
                blake3_hasher=blake3_hasher,
            )
        elif eff_algo == ALGO_SHA256_PARALLEL:
            digest = _sha256_parallel_buffer(
                mv,
                chunk_bytes=eff_chunk,
                workers=eff_workers,
                executor=executor,
            )
        else:
            digest = hashlib.sha256(mv).hexdigest()
    finally:
        mv.release()
    elapsed = max(time.perf_counter() - t0, 1e-9)
    return HashResult(
        digest=digest,
        algo=eff_algo,
        size_bytes=size_bytes,
        chunk_bytes=eff_chunk,
        workers=eff_workers,
        elapsed_s=elapsed,
    )


def hash_file(
    path: Path | str,
    *,
    algo: str | None = None,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    workers: int | None = None,
    allow_fallback: bool = True,
    blake3_hasher: Callable[[bytes | bytearray | memoryview], str] | None = None,
    executor: concurrent.futures.ThreadPoolExecutor | None = None,
) -> HashResult:
    """Compute digest of a file on disk or ``/dev/shm`` with throughput timing."""
    eff_algo = resolve_hash_algo(algo, allow_fallback=allow_fallback, blake3_hasher=blake3_hasher)
    eff_chunk = _validate_chunk_bytes(chunk_bytes)
    eff_workers = 1 if eff_algo == ALGO_SHA256 else _validate_workers(workers)
    fpath = Path(path)
    size_bytes = fpath.stat().st_size

    t0 = time.perf_counter()
    if eff_algo == ALGO_BLAKE3:
        digest = _blake3_file(
            fpath,
            size_bytes=size_bytes,
            chunk_bytes=eff_chunk,
            workers=eff_workers,
            blake3_hasher=blake3_hasher,
        )
    elif eff_algo == ALGO_SHA256_PARALLEL:
        digest = _sha256_parallel_file(
            fpath,
            size_bytes=size_bytes,
            chunk_bytes=eff_chunk,
            workers=eff_workers,
            executor=executor,
        )
    else:
        digest = _sha256_legacy_file(fpath)
    elapsed = max(time.perf_counter() - t0, 1e-9)
    return HashResult(
        digest=digest,
        algo=eff_algo,
        size_bytes=size_bytes,
        chunk_bytes=eff_chunk,
        workers=eff_workers,
        elapsed_s=elapsed,
    )


def verify_buffer(
    data: bytes | bytearray | memoryview,
    expected_digest: str,
    *,
    algo: str | None = None,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    workers: int | None = None,
    allow_fallback: bool = False,
    blake3_hasher: Callable[[bytes | bytearray | memoryview], str] | None = None,
    executor: concurrent.futures.ThreadPoolExecutor | None = None,
) -> tuple[bool, HashResult]:
    """Verify ``data`` against ``expected_digest`` and return ``(matched, result)``."""
    res = hash_buffer(
        data,
        algo=algo,
        chunk_bytes=chunk_bytes,
        workers=workers,
        allow_fallback=allow_fallback,
        blake3_hasher=blake3_hasher,
        executor=executor,
    )
    ok = isinstance(expected_digest, str) and res.digest == expected_digest
    return ok, res


def verify_file(
    path: Path | str,
    expected_digest: str,
    *,
    algo: str | None = None,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    workers: int | None = None,
    allow_fallback: bool = False,
    blake3_hasher: Callable[[bytes | bytearray | memoryview], str] | None = None,
    executor: concurrent.futures.ThreadPoolExecutor | None = None,
) -> tuple[bool, HashResult]:
    """Verify file at ``path`` against ``expected_digest`` and return ``(matched, result)``."""
    res = hash_file(
        path,
        algo=algo,
        chunk_bytes=chunk_bytes,
        workers=workers,
        allow_fallback=allow_fallback,
        blake3_hasher=blake3_hasher,
        executor=executor,
    )
    ok = isinstance(expected_digest, str) and res.digest == expected_digest
    return ok, res


def copy_and_hash_file(
    source: Path | str,
    dest: Path | str,
    *,
    algo: str | None = None,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    workers: int | None = None,
    allow_fallback: bool = True,
    blake3_hasher: Callable[[bytes | bytearray | memoryview], str] | None = None,
    executor: concurrent.futures.ThreadPoolExecutor | None = None,
) -> tuple[int, HashResult]:
    """Copy ``source`` to ``dest`` while computing its digest in a single pass.

    Produces the exact same digest as :func:`hash_file` on ``dest`` for all
    three supported algorithms (``blake3``, ``sha256_parallel``, ``sha256``),
    while bounding in-flight memory for ``sha256_parallel``.
    """
    eff_algo = resolve_hash_algo(algo, allow_fallback=allow_fallback, blake3_hasher=blake3_hasher)
    eff_chunk = _validate_chunk_bytes(chunk_bytes)
    eff_workers = 1 if eff_algo == ALGO_SHA256 else _validate_workers(workers)
    src = Path(source)
    dst = Path(dest)
    dst.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    total_size = 0

    if eff_algo == ALGO_SHA256:
        hasher = hashlib.sha256()
        with src.open("rb") as reader, dst.open("wb") as writer:
            while True:
                chunk = reader.read(_LEGACY_READ_CHUNK)
                if not chunk:
                    break
                writer.write(chunk)
                hasher.update(chunk)
                total_size += len(chunk)
        digest = hasher.hexdigest()
    elif eff_algo == ALGO_BLAKE3:
        if blake3_hasher is not None:
            with src.open("rb") as reader, dst.open("wb") as writer:
                while True:
                    chunk = reader.read(eff_chunk)
                    if not chunk:
                        break
                    writer.write(chunk)
                    total_size += len(chunk)
            res = hash_file(
                dst,
                algo=ALGO_BLAKE3,
                chunk_bytes=eff_chunk,
                workers=eff_workers,
                allow_fallback=False,
                blake3_hasher=blake3_hasher,
            )
            elapsed = max(time.perf_counter() - t0, 1e-9)
            return total_size, HashResult(
                digest=res.digest,
                algo=eff_algo,
                size_bytes=total_size,
                chunk_bytes=eff_chunk,
                workers=eff_workers,
                elapsed_s=elapsed,
            )
        mod = _load_blake3_module()
        if mod is None:
            raise ValueError("hash algorithm 'blake3' requested but 'blake3' package is not installed")
        hasher = _make_blake3_hasher(mod, workers=eff_workers)
        with src.open("rb") as reader, dst.open("wb") as writer:
            while True:
                chunk = reader.read(eff_chunk)
                if not chunk:
                    break
                writer.write(chunk)
                hasher.update(chunk)
                total_size += len(chunk)
        digest = str(hasher.hexdigest())
    else:
        # sha256_parallel: stream exact chunk_bytes blocks to disk and hash chunks in parallel
        # with bounded in-flight futures so host memory stays capped.
        owns_pool = executor is None and eff_workers > 1
        pool = executor
        if owns_pool:
            pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=eff_workers,
                thread_name_prefix="yeto-phash-copy",
            )
        leaves: list[bytes] = []
        pending: collections.deque[concurrent.futures.Future[bytes]] = collections.deque()
        max_inflight = max(2, eff_workers * 2)
        try:
            with src.open("rb") as reader, dst.open("wb") as writer:
                while True:
                    chunk = _read_exact_chunk(reader, eff_chunk)
                    if not chunk:
                        break
                    writer.write(chunk)
                    total_size += len(chunk)
                    if pool is None:
                        leaves.append(hashlib.sha256(chunk).digest())
                    else:
                        pending.append(pool.submit(lambda b: hashlib.sha256(b).digest(), chunk))
                        if len(pending) >= max_inflight:
                            leaves.append(pending.popleft().result())
            while pending:
                leaves.append(pending.popleft().result())
        except BaseException:
            for fut in pending:
                fut.cancel()
            raise
        finally:
            if owns_pool and pool is not None:
                pool.shutdown(wait=True)
        digest = _finalize_sha256_parallel(total_size, eff_chunk, leaves)

    elapsed = max(time.perf_counter() - t0, 1e-9)
    return total_size, HashResult(
        digest=digest,
        algo=eff_algo,
        size_bytes=total_size,
        chunk_bytes=eff_chunk,
        workers=eff_workers,
        elapsed_s=elapsed,
    )


class ParallelHasher:
    """Reusable parallel file/buffer verifier sharing a bounded thread pool."""

    def __init__(
        self,
        *,
        algo: str | None = None,
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
        workers: int | None = None,
        allow_fallback: bool = True,
        blake3_hasher: Callable[[bytes | bytearray | memoryview], str] | None = None,
    ) -> None:
        self.algo = resolve_hash_algo(algo, allow_fallback=allow_fallback, blake3_hasher=blake3_hasher)
        self.chunk_bytes = _validate_chunk_bytes(chunk_bytes)
        self.workers = 1 if self.algo == ALGO_SHA256 else _validate_workers(workers)
        self.allow_fallback = allow_fallback
        self._blake3_hasher = blake3_hasher
        self._lock = threading.Lock()
        self._pool: concurrent.futures.ThreadPoolExecutor | None = None
        self._closed = False

    def _get_pool(self) -> concurrent.futures.ThreadPoolExecutor | None:
        if self.workers <= 1:
            return None
        with self._lock:
            if self._closed:
                return None
            if self._pool is None:
                self._pool = concurrent.futures.ThreadPoolExecutor(
                    max_workers=self.workers,
                    thread_name_prefix="yeto-phash",
                )
            return self._pool

    def hash_buffer(self, data: bytes | bytearray | memoryview, *, algo: str | None = None,
                    chunk_bytes: int | None = None) -> HashResult:
        eff_algo = self.algo if algo is None else algo
        eff_chunk = self.chunk_bytes if chunk_bytes is None else chunk_bytes
        pool = self._get_pool() if eff_algo == ALGO_SHA256_PARALLEL else None
        return hash_buffer(
            data,
            algo=eff_algo,
            chunk_bytes=eff_chunk,
            workers=self.workers,
            allow_fallback=self.allow_fallback,
            blake3_hasher=self._blake3_hasher,
            executor=pool,
        )

    def hash_file(self, path: Path | str, *, algo: str | None = None,
                  chunk_bytes: int | None = None) -> HashResult:
        eff_algo = self.algo if algo is None else algo
        eff_chunk = self.chunk_bytes if chunk_bytes is None else chunk_bytes
        pool = self._get_pool() if eff_algo == ALGO_SHA256_PARALLEL else None
        return hash_file(
            path,
            algo=eff_algo,
            chunk_bytes=eff_chunk,
            workers=self.workers,
            allow_fallback=self.allow_fallback,
            blake3_hasher=self._blake3_hasher,
            executor=pool,
        )

    def verify_buffer(self, data: bytes | bytearray | memoryview, expected_digest: str, *,
                      algo: str | None = None, chunk_bytes: int | None = None) -> tuple[bool, HashResult]:
        eff_algo = self.algo if algo is None else algo
        eff_chunk = self.chunk_bytes if chunk_bytes is None else chunk_bytes
        pool = self._get_pool() if eff_algo == ALGO_SHA256_PARALLEL else None
        return verify_buffer(
            data,
            expected_digest,
            algo=eff_algo,
            chunk_bytes=eff_chunk,
            workers=self.workers,
            allow_fallback=False,
            blake3_hasher=self._blake3_hasher,
            executor=pool,
        )

    def verify_file(self, path: Path | str, expected_digest: str, *,
                    algo: str | None = None, chunk_bytes: int | None = None) -> tuple[bool, HashResult]:
        eff_algo = self.algo if algo is None else algo
        eff_chunk = self.chunk_bytes if chunk_bytes is None else chunk_bytes
        pool = self._get_pool() if eff_algo == ALGO_SHA256_PARALLEL else None
        return verify_file(
            path,
            expected_digest,
            algo=eff_algo,
            chunk_bytes=eff_chunk,
            workers=self.workers,
            allow_fallback=False,
            blake3_hasher=self._blake3_hasher,
            executor=pool,
        )

    def copy_and_hash_file(self, source: Path | str, dest: Path | str) -> tuple[int, HashResult]:
        pool = self._get_pool() if self.algo == ALGO_SHA256_PARALLEL else None
        return copy_and_hash_file(
            source,
            dest,
            algo=self.algo,
            chunk_bytes=self.chunk_bytes,
            workers=self.workers,
            allow_fallback=self.allow_fallback,
            blake3_hasher=self._blake3_hasher,
            executor=pool,
        )

    def shutdown_pool(self) -> None:
        """Shut down the internal worker pool without permanently closing this hasher."""
        with self._lock:
            pool = self._pool
            self._pool = None
        if pool is not None:
            pool.shutdown(wait=True)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            pool = self._pool
            self._pool = None
        if pool is not None:
            pool.shutdown(wait=True)

    def __enter__(self) -> "ParallelHasher":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = [
    "ALGO_AUTO",
    "ALGO_BLAKE3",
    "ALGO_SHA256",
    "ALGO_SHA256_PARALLEL",
    "DEFAULT_CHUNK_BYTES",
    "HashResult",
    "MIN_CHUNK_BYTES",
    "ParallelHasher",
    "STREAM_SUBCHUNK_BYTES",
    "SUPPORTED_HASH_ALGOS",
    "VALID_CONFIG_ALGOS",
    "blake3_available",
    "copy_and_hash_file",
    "default_hash_algo",
    "default_hash_workers",
    "hash_buffer",
    "hash_file",
    "resolve_hash_algo",
    "verify_buffer",
    "verify_file",
]
