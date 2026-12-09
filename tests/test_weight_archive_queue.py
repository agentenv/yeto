"""Tests for asynchronous object-store archiving (yeto.rl.engine.weight_archive)."""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from yeto.rl.engine import disk_space
from yeto.rl.engine.hf_export import COMPLETE_MARKER
from yeto.rl.engine.object_store import DirectoryObjectStore
from yeto.rl.engine.policy_release import (
    LATEST,
    RECORD,
    DeltaChain,
    PolicyRelease,
    PolicyReleaseStore,
)
from yeto.rl.engine.resume import CheckpointStore
from yeto.rl.engine.weight_archive import (
    ARCHIVE_DIR_PREFIX,
    DEFAULT_MAX_PENDING,
    EVENT_ARCHIVED,
    OFF_MODE_WARNING,
    ArchiveClosedError,
    ArchiveError,
    ArchiveFatalError,
    ArchiveJob,
    ArchiveMode,
    ArchiveState,
    AsyncArchiveQueue,
    BackpressurePolicy,
    cleanup_stale_snapshots,
    create_hardlink_snapshot,
    snapshot_dir_name,
)


class _RecordingObjectStore(DirectoryObjectStore):
    """DirectoryObjectStore wrapper that records write order and supports fault/delay injection."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.lock = threading.Lock()
        self.writes: list[str] = []
        self.write_file_hook: Any = None
        self.write_hook: Any = None

    def write(self, key: str, data: bytes) -> None:
        if self.write_hook is not None:
            self.write_hook(key, data)
        super().write(key, data)
        with self.lock:
            self.writes.append(key)

    def write_file(self, key: str, source: str | os.PathLike[str]) -> None:
        if self.write_file_hook is not None:
            self.write_file_hook(key, Path(source))
        super().write_file(key, source)
        with self.lock:
            self.writes.append(key)


class _ObjectBackedStore(CheckpointStore):
    """Minimal CheckpointStore backed by a DirectoryObjectStore for PolicyReleaseStore tests."""

    def __init__(self, root: Path, objects: DirectoryObjectStore) -> None:
        super().__init__(root)
        self.objects = objects


def _make_release(
    seq: int,
    version: int,
    *,
    files: dict[str, int] | None = None,
    delta_base: PolicyRelease | None = None,
) -> PolicyRelease:
    delta = None
    if delta_base is not None:
        delta = {
            "base_seq": delta_base.seq,
            "base_path": delta_base.path,
            "base_version": delta_base.version,
            "ratio": 0.1,
            "files": {},
        }
    return PolicyRelease(
        seq=seq,
        version=version,
        policy_hash=f"hash-r{seq}-v{version}",
        path=f"r{seq}-v{version}",
        released_at=float(seq),
        files=files,
        delta=delta,
    )


def _stage_weights(
    directory: Path,
    payloads: dict[str, bytes] | None = None,
    *,
    include_markers: bool = False,
) -> dict[str, bytes]:
    directory.mkdir(parents=True, exist_ok=True)
    if payloads is None:
        payloads = {
            "model-00001.safetensors": b"shard-1-" + bytes(range(256)) * 64,
            "model-00002.safetensors": b"shard-2-" + bytes(range(255, -1, -1)) * 64,
            "model.safetensors.index.json": json.dumps({"weight_map": {"w": "model-00001.safetensors"}}).encode(),
        }
    for rel, data in payloads.items():
        path = directory / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if include_markers:
        (directory / COMPLETE_MARKER).write_text("ok", encoding="utf-8")
        (directory / "BASELINE.json").write_text('{"seq": 1}', encoding="utf-8")
        (directory / "PENDING.json").write_text('{"seq": 1}', encoding="utf-8")
        (directory / RECORD).write_text('{"stale": true}', encoding="utf-8")
    return payloads


def _remaining_snapshots(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return [p for p in root.iterdir() if p.name.startswith(ARCHIVE_DIR_PREFIX)]


def test_slow_r2_does_not_block_direct_stream_hot_swap(tmp_path: Path) -> None:
    """Rate-limited R2 (5x slower than direct stream) never stalls direct-stream commit."""
    objects = _RecordingObjectStore(tmp_path / "objects")
    store = PolicyReleaseStore(
        _ObjectBackedStore(tmp_path / "ckpt", objects),
        cache_dir=tmp_path / "cache",
    )
    snap_root = tmp_path / "snapshots"
    events: list[dict[str, Any]] = []

    # 200 KB release: direct-stream hot-swap ~20 ms, R2 throttled to ~2 MB/s (~100 ms = 5x slower).
    payload = {"model-00001.safetensors": b"A" * 100_000, "model-00002.safetensors": b"B" * 100_000}
    src = tmp_path / "staged-r1"
    _stage_weights(src, payload)
    release = _make_release(1, 5)

    with AsyncArchiveQueue(
        store,
        mode=ArchiveMode.ASYNC,
        snapshot_root=snap_root,
        max_mbps=1.0,  # 200 KB / 1 MB/s = 0.20s archive wire time
        on_event=events.append,
    ) as queue:
        t0 = time.monotonic()
        job = queue.enqueue(release, src)
        enqueue_elapsed = time.monotonic() - t0

        # Direct-stream hot-swap commits immediately while R2 archive is still uploading.
        assert enqueue_elapsed < 0.08
        assert job.state in (ArchiveState.PENDING, ArchiveState.RUNNING)
        assert store.latest() is None  # slow R2 has not finished yet

        assert queue.wait_idle(timeout_s=5.0)
        archive_elapsed = time.monotonic() - t0

    assert archive_elapsed >= 0.16  # pacing enforced (~5x slower than enqueue/hot-swap)
    assert job.state == ArchiveState.ARCHIVED
    latest = store.latest()
    assert latest is not None and latest.seq == 1 and latest.version == 5
    assert len(events) == 1
    ev = events[0]
    assert ev["event"] == EVENT_ARCHIVED
    assert ev["seq"] == 1
    assert ev["version"] == 5
    assert ev["archive_state"] == "archived"
    assert ev["archive_ok"] is True
    assert ev["store_bytes"] == 200_000
    assert ev["retries"] == 0
    assert ev["pending_count"] == 0
    assert ev["duration_s"] >= 0.15
    assert _remaining_snapshots(snap_root) == []


def test_hardlink_snapshot_survives_immediate_source_delete_and_commits_in_order(tmp_path: Path) -> None:
    """Deleting/overwriting source right after enqueue preserves byte-exact archive and commit order."""
    objects = _RecordingObjectStore(tmp_path / "objects")
    store = PolicyReleaseStore(
        _ObjectBackedStore(tmp_path / "ckpt", objects),
        cache_dir=tmp_path / "cache",
    )
    snap_root = tmp_path / "snapshots"
    upload_started = threading.Event()
    allow_upload = threading.Event()

    def hold_first_file(key: str, source: Path) -> None:
        upload_started.set()
        assert allow_upload.wait(timeout=5.0)

    objects.write_file_hook = hold_first_file

    src = tmp_path / "staged-v10"
    payloads = _stage_weights(
        src,
        {
            "model-00001.safetensors": os.urandom(32_768),
            "sub/model-00002.safetensors": os.urandom(16_384),
            "config.json": b'{"arch":"k31"}',
        },
        include_markers=True,
    )
    orig_ino = (src / "model-00001.safetensors").stat().st_ino
    release = _make_release(2, 10)

    with AsyncArchiveQueue(store, mode="async", snapshot_root=snap_root) as queue:
        job = queue.enqueue(release, src)
        assert upload_started.wait(timeout=5.0)

        snap_dir = snap_root / snapshot_dir_name(2, 10)
        assert snap_dir.is_dir()
        # Hardlink shares the exact same inode as source before deletion.
        assert (snap_dir / "model-00001.safetensors").stat().st_ino == orig_ino
        assert not (snap_dir / COMPLETE_MARKER).exists()
        assert not (snap_dir / "BASELINE.json").exists()
        assert not (snap_dir / "PENDING.json").exists()
        assert not (snap_dir / RECORD).exists()

        # Immediately delete the original source directory before upload proceeds.
        shutil.rmtree(src)
        assert not src.exists()

        allow_upload.set()
        assert queue.wait_idle(timeout_s=5.0)

    assert job.state == ArchiveState.ARCHIVED
    assert not (snap_root / snapshot_dir_name(2, 10)).exists()

    # Verify strict upload order: weights -> RELEASE.json -> LATEST.json.
    record_key = f"{store.release_dir}/r2-v10/{RECORD}"
    latest_key = f"{store.release_dir}/{LATEST}"
    assert objects.writes[-2] == record_key
    assert objects.writes[-1] == latest_key
    for rel in payloads:
        weight_key = f"{store.release_dir}/r2-v10/{rel}"
        assert objects.writes.index(weight_key) < objects.writes.index(record_key)

    # Verify PolicyReleaseStore can resolve and bytes match bit-for-bit.
    latest = store.latest()
    assert latest is not None and latest.seq == 2 and latest.version == 10
    resolved = store.resolve(latest)
    for rel, expected in payloads.items():
        actual = (resolved / rel).read_bytes()
        assert hashlib.sha256(actual).hexdigest() == hashlib.sha256(expected).hexdigest()


def test_hardlink_snapshot_falls_back_to_copy_on_exdev(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cross-filesystem EXDEV during os.link falls back cleanly to copy2."""
    src = tmp_path / "src"
    payloads = _stage_weights(src, {"weights.safetensors": b"cross-fs-bytes-1234"})
    snap_root = tmp_path / "snaps"

    def fake_link(_src: Any, _dst: Any) -> None:
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    monkeypatch.setattr(os, "link", fake_link)
    snap_dir, files, used_copy = create_hardlink_snapshot(src, snap_root, seq=3, version=12)

    assert used_copy is True
    assert snap_dir == snap_root / ".archive-r3-v12"
    assert files == {"weights.safetensors": len(payloads["weights.safetensors"])}
    assert (snap_dir / "weights.safetensors").read_bytes() == payloads["weights.safetensors"]

    removed = cleanup_stale_snapshots(snap_root)
    assert removed == [snap_dir]
    assert not snap_dir.exists()


def test_max_pending_skip_busy_evicts_skippable_intermediate_and_keeps_latest(tmp_path: Path) -> None:
    """When backlog hits max_pending=2, non-base intermediate job is skipped and snapshot freed."""
    objects = _RecordingObjectStore(tmp_path / "objects")
    snap_root = tmp_path / "snaps"
    r1_started = threading.Event()
    release_r1 = threading.Event()
    events: list[dict[str, Any]] = []

    def hook(key: str, _src: Path) -> None:
        if "/r1-v1/" in key:
            r1_started.set()
            assert release_r1.wait(timeout=5.0)

    objects.write_file_hook = hook

    d1, d2, d3 = tmp_path / "d1", tmp_path / "d2", tmp_path / "d3"
    _stage_weights(d1, {"w.safetensors": b"v1" * 100})
    _stage_weights(d2, {"w.safetensors": b"v2" * 100})
    _stage_weights(d3, {"w.safetensors": b"v3" * 100})

    with AsyncArchiveQueue(
        objects,
        mode=ArchiveMode.ASYNC,
        snapshot_root=snap_root,
        max_pending=DEFAULT_MAX_PENDING,  # 2
        backpressure=BackpressurePolicy.SKIP_BUSY,
        on_event=events.append,
    ) as queue:
        j1 = queue.enqueue(_make_release(1, 1), d1)
        assert r1_started.wait(timeout=5.0)

        j2 = queue.enqueue(_make_release(2, 2), d2)
        assert queue.pending_count == 2
        assert (snap_root / snapshot_dir_name(2, 2)).is_dir()

        # Enqueue r3 while r1 is active and r2 is queued -> r2 evicted, r3 admitted.
        j3 = queue.enqueue(_make_release(3, 3), d3)
        assert j2.state == ArchiveState.SKIPPED
        assert j2.skip_reason == "queue_full"
        assert not (snap_root / snapshot_dir_name(2, 2)).exists()
        assert queue.pending_count == 2

        release_r1.set()
        assert queue.wait_idle(timeout_s=5.0)
        m = queue.metrics()

    assert j1.state == ArchiveState.ARCHIVED
    assert j2.state == ArchiveState.SKIPPED
    assert j3.state == ArchiveState.ARCHIVED
    assert m.archived == 2
    assert m.skipped == 1
    assert m.backpressure_events >= 1
    assert _remaining_snapshots(snap_root) == []

    by_seq = {ev["seq"]: ev for ev in events}
    assert by_seq[2]["archive_state"] == "skipped"
    assert by_seq[2]["skip_reason"] == "queue_full"
    assert by_seq[2]["archive_ok"] is False
    assert by_seq[3]["archive_state"] == "archived"


def test_delta_chain_bases_are_never_skipped_under_backpressure(tmp_path: Path) -> None:
    """DeltaChain bases and delta base_path dependencies are never skipped when queue is full."""
    objects = _RecordingObjectStore(tmp_path / "objects")
    snap_root = tmp_path / "snaps"
    r1_started = threading.Event()
    release_r1 = threading.Event()
    events: list[dict[str, Any]] = []

    def hook(key: str, _src: Path) -> None:
        if "/r1-v1/" in key:
            r1_started.set()
            assert release_r1.wait(timeout=5.0)

    objects.write_file_hook = hook

    chain = DeltaChain(full_every=4)
    d1, d2, d3 = tmp_path / "d1", tmp_path / "d2", tmp_path / "d3"
    _stage_weights(d1, {"w.safetensors": b"full-1"})
    _stage_weights(d2, {"w.safetensors.ydelta": b"delta-2"})
    _stage_weights(d3, {"w.safetensors.ydelta": b"delta-3"})

    r1 = _make_release(1, 1)
    r2 = _make_release(2, 2, delta_base=r1)
    r3 = _make_release(3, 3, delta_base=r2)

    with AsyncArchiveQueue(
        objects,
        mode=ArchiveMode.ASYNC,
        snapshot_root=snap_root,
        max_pending=2,
        backpressure=BackpressurePolicy.SKIP_BUSY,
        delta_chain=chain,
        on_event=events.append,
    ) as queue:
        chain.advance(r1, d1)
        j1 = queue.enqueue(r1, d1, is_delta_base=True)
        assert r1_started.wait(timeout=5.0)

        chain.advance(r2, d2)
        j2 = queue.enqueue(r2, d2)  # protected via DeltaChain.base() == r2 AND r3's base_path

        # Now r3 also becomes the next base in the chain -> cannot skip r2 or r3,
        # so enqueue(r3) applies controlled backpressure until r1 finishes.
        chain.advance(r3, d3)
        enqueued_r3 = threading.Event()
        holder: list[ArchiveJob] = []

        def submit_r3() -> None:
            holder.append(queue.enqueue(r3, d3))
            enqueued_r3.set()

        t = threading.Thread(target=submit_r3)
        t.start()
        # Wait briefly: enqueue(r3) must be blocked by backpressure, not skipping r2 or r3.
        assert not enqueued_r3.wait(timeout=0.1)
        assert j2.state == ArchiveState.PENDING

        release_r1.set()
        t.join(timeout=5.0)
        assert enqueued_r3.is_set()
        assert queue.wait_idle(timeout_s=5.0)
        m = queue.metrics()

    j3 = holder[0]
    assert [j1.state, j2.state, j3.state] == [ArchiveState.ARCHIVED] * 3
    assert m.skipped == 0
    assert m.backpressure_events >= 1
    assert objects.exists("policy-releases/r1-v1/RELEASE.json")
    assert objects.exists("policy-releases/r2-v2/RELEASE.json")
    assert objects.exists("policy-releases/r3-v3/RELEASE.json")


def test_eviction_spares_protected_base_and_evicts_unprotected_job(tmp_path: Path) -> None:
    """When queue holds [protected_base, unprotected], eviction skips the unprotected one."""
    objects = _RecordingObjectStore(tmp_path / "objects")
    snap_root = tmp_path / "snaps"
    r1_started = threading.Event()
    release_r1 = threading.Event()

    def hook(key: str, _src: Path) -> None:
        if "/r1-v1/" in key:
            r1_started.set()
            assert release_r1.wait(timeout=5.0)

    objects.write_file_hook = hook

    dirs = [tmp_path / f"d{i}" for i in range(1, 5)]
    for i, d in enumerate(dirs, start=1):
        _stage_weights(d, {"w.safetensors": f"payload-{i}".encode()})

    r1 = _make_release(1, 1)
    r2 = _make_release(2, 2)
    r3 = _make_release(3, 3, delta_base=r2)  # r3 depends on r2, so r2 is protected
    r4 = _make_release(4, 4)  # full release; does not depend on r3

    with AsyncArchiveQueue(objects, snapshot_root=snap_root, max_pending=3) as queue:
        j1 = queue.enqueue(r1, dirs[0])
        assert r1_started.wait(timeout=5.0)
        j2 = queue.enqueue(r2, dirs[1])
        j3 = queue.enqueue(r3, dirs[2])
        # Queue has active=r1, queued=[r2 (base of r3), r3 (leaf delta)].
        # Enqueueing r4 must spare r2 and evict r3.
        j4 = queue.enqueue(r4, dirs[3])
        assert j2.state == ArchiveState.PENDING
        assert j3.state == ArchiveState.SKIPPED
        assert j3.skip_reason == "queue_full"
        release_r1.set()
        assert queue.wait_idle(timeout_s=5.0)

    assert j1.state == ArchiveState.ARCHIVED
    assert j2.state == ArchiveState.ARCHIVED
    assert j3.state == ArchiveState.SKIPPED
    assert j4.state == ArchiveState.ARCHIVED


def test_delta_with_unavailable_base_is_not_archived_as_orphan(tmp_path: Path) -> None:
    """If a release was skipped, a later delta referencing it as base_path is safely skipped."""
    objects = _RecordingObjectStore(tmp_path / "objects")
    r1_started = threading.Event()
    release_r1 = threading.Event()
    events: list[dict[str, Any]] = []

    def hook(key: str, _src: Path) -> None:
        if "/r1-v1/" in key:
            r1_started.set()
            assert release_r1.wait(timeout=5.0)

    objects.write_file_hook = hook
    d1, d2, d3 = tmp_path / "d1", tmp_path / "d2", tmp_path / "d3"
    for d in (d1, d2, d3):
        _stage_weights(d, {"w.safetensors": b"data"})

    r1 = _make_release(1, 1)
    r2 = _make_release(2, 2)
    r3 = _make_release(3, 3, delta_base=r2)

    with AsyncArchiveQueue(objects, snapshot_root=tmp_path / "snaps", max_pending=1, on_event=events.append) as queue:
        queue.enqueue(r1, d1)
        assert r1_started.wait(timeout=5.0)
        j2 = queue.enqueue(r2, d2)  # max_pending=1 and r2 unprotected -> skipped
        assert j2.state == ArchiveState.SKIPPED

        release_r1.set()
        assert queue.wait_idle(timeout_s=5.0)

        # Now r3 arrives claiming base_path="r2-v2" which was skipped.
        j3 = queue.enqueue(r3, d3)
        assert j3.state == ArchiveState.SKIPPED
        assert j3.skip_reason == "delta_base_unavailable"
        assert not objects.exists("policy-releases/r3-v3/RELEASE.json")


def test_scratch_space_guard_evicts_skippable_or_skips_incoming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Low scratch free space triggers disk_space.check_free guard without leaking snapshots."""
    objects = _RecordingObjectStore(tmp_path / "objects")
    snap_root = tmp_path / "snaps"
    r1_started = threading.Event()
    release_r1 = threading.Event()
    events: list[dict[str, Any]] = []

    def hook(key: str, _src: Path) -> None:
        if "/r1-v1/" in key:
            r1_started.set()
            assert release_r1.wait(timeout=5.0)

    objects.write_file_hook = hook

    d1, d2, d3, d4 = (tmp_path / f"d{i}" for i in range(1, 5))
    for d in (d1, d2, d3, d4):
        _stage_weights(d, {"w.safetensors": b"X" * 10_000})

    # Simulate free space tracked dynamically as snapshots are evicted.
    free_state = {"bytes": 100_000}

    def fake_free(_path: Any) -> int:
        # Each existing snapshot reduces simulated free bytes by 40_000.
        existing = len(_remaining_snapshots(snap_root))
        return max(0, free_state["bytes"] - existing * 40_000)

    monkeypatch.setattr(disk_space, "free_bytes", fake_free)

    with AsyncArchiveQueue(
        objects,
        snapshot_root=snap_root,
        max_pending=3,
        on_event=events.append,
    ) as queue:
        j1 = queue.enqueue(_make_release(1, 1), d1)
        assert r1_started.wait(timeout=5.0)
        j2 = queue.enqueue(_make_release(2, 2), d2)
        # Now 2 snapshots exist -> simulated free = 20_000. Lower baseline so
        # r3 fails check_free until r2's snapshot is evicted (free jumps from 5_000 to 45_000).
        free_state["bytes"] = 85_000
        j3 = queue.enqueue(_make_release(3, 3), d3, is_delta_base=True)
        assert j2.state == ArchiveState.SKIPPED
        assert j2.skip_reason == "insufficient_disk_space"
        assert j3.state == ArchiveState.PENDING

        # Critically low disk: protected j3 is spared and unprotected j4 is skipped.
        free_state["bytes"] = 1_000
        j4 = queue.enqueue(_make_release(4, 4), d4)
        assert j3.state == ArchiveState.PENDING
        assert j4.state == ArchiveState.SKIPPED
        assert j4.skip_reason == "insufficient_disk_space"
        assert j4.snapshot_dir is None
        assert not (snap_root / snapshot_dir_name(4, 4)).exists()

        release_r1.set()
        assert queue.wait_idle(timeout_s=5.0)
        m = queue.metrics()

    assert j1.state == ArchiveState.ARCHIVED
    assert j3.state == ArchiveState.ARCHIVED
    assert m.space_guard_events >= 2
    assert _remaining_snapshots(snap_root) == []

    # Sync mode raises InsufficientDiskSpace explicitly and records the failure.
    sync_events: list[dict[str, Any]] = []
    with AsyncArchiveQueue(
        objects,
        mode=ArchiveMode.SYNC,
        snapshot_root=snap_root,
        on_event=sync_events.append,
    ) as sync_queue:
        with pytest.raises(disk_space.InsufficientDiskSpace):
            sync_queue.enqueue(_make_release(5, 5), d4)
        assert sync_queue.metrics().space_guard_events == 1
        assert sync_queue.metrics().failed == 1
        assert sync_events[0]["archive_state"] == "failed"


def test_scratch_space_guard_waits_for_active_snapshot_for_protected_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Protected delta base waits for active upload to reclaim scratch space before failing."""
    objects = _RecordingObjectStore(tmp_path / "objects")
    snap_root = tmp_path / "snaps"
    r1_started = threading.Event()
    release_r1 = threading.Event()

    def hook(key: str, _src: Path) -> None:
        if "/r1-v1/" in key:
            r1_started.set()
            assert release_r1.wait(timeout=5.0)

    objects.write_file_hook = hook
    d1, d2 = tmp_path / "d1", tmp_path / "d2"
    _stage_weights(d1, {"w.safetensors": b"1" * 10_000})
    _stage_weights(d2, {"w.safetensors": b"2" * 10_000})

    # Only enough space for 1 snapshot at a time: once r1's snapshot is removed, r2 fits.
    monkeypatch.setattr(
        disk_space,
        "free_bytes",
        lambda _p: 50_000 if len(_remaining_snapshots(snap_root)) == 0 else 1_000,
    )

    with AsyncArchiveQueue(objects, snapshot_root=snap_root, max_pending=2) as queue:
        j1 = queue.enqueue(_make_release(1, 1), d1)
        assert r1_started.wait(timeout=5.0)

        done = threading.Event()
        out: list[ArchiveJob] = []

        def submit_base() -> None:
            out.append(queue.enqueue(_make_release(2, 2), d2, is_delta_base=True))
            done.set()

        t = threading.Thread(target=submit_base)
        t.start()
        assert not done.wait(timeout=0.08)

        release_r1.set()
        t.join(timeout=5.0)
        assert done.is_set()
        assert queue.wait_idle(timeout_s=5.0)

    assert j1.state == ArchiveState.ARCHIVED
    assert out[0].state == ArchiveState.ARCHIVED


def test_transient_failures_retry_with_exponential_backoff_and_succeed(tmp_path: Path) -> None:
    """Transient upload errors retry with exponential backoff and succeed without data loss."""
    objects = _RecordingObjectStore(tmp_path / "objects")
    snap_root = tmp_path / "snaps"
    attempts = {"count": 0}
    sleeps: list[float] = []
    events: list[dict[str, Any]] = []

    def flaky_write(key: str, _src: Path) -> None:
        if key.endswith("model-00001.safetensors"):
            attempts["count"] += 1
            if attempts["count"] <= 2:
                raise ConnectionError(f"transient network reset #{attempts['count']}")

    objects.write_file_hook = flaky_write

    src = tmp_path / "src"
    _stage_weights(src, {"model-00001.safetensors": b"important-weights"})
    release = _make_release(1, 1)

    with AsyncArchiveQueue(
        objects,
        snapshot_root=snap_root,
        max_retries=3,
        backoff_base_s=0.25,
        backoff_factor=2.0,
        backoff_max_s=5.0,
        sleep_fn=sleeps.append,
        on_event=events.append,
    ) as queue:
        job = queue.enqueue(release, src)
        shutil.rmtree(src)  # retries must still read from the hardlink snapshot
        assert queue.wait_idle(timeout_s=5.0)
        m = queue.metrics()

    assert job.state == ArchiveState.ARCHIVED
    assert job.retries == 2
    assert sleeps == [0.25, 0.5]
    assert m.archived == 1
    assert m.retries == 2
    assert objects.exists("policy-releases/r1-v1/RELEASE.json")
    assert objects.exists("policy-releases/LATEST.json")
    assert events[-1]["retries"] == 2
    assert events[-1]["archive_state"] == "archived"
    assert _remaining_snapshots(snap_root) == []


def test_permanent_failure_reports_explicitly_without_forging_latest(tmp_path: Path) -> None:
    """Exhausted retries emit failure event, leave LATEST untouched, and keep worker alive."""
    objects = _RecordingObjectStore(tmp_path / "objects")
    snap_root = tmp_path / "snaps"
    sleeps: list[float] = []
    events: list[dict[str, Any]] = []

    def fail_r1(key: str, _src: Path) -> None:
        if "/r1-v1/" in key:
            raise TimeoutError("R2 bucket throttled")

    objects.write_file_hook = fail_r1

    d1, d2 = tmp_path / "d1", tmp_path / "d2"
    _stage_weights(d1, {"w.safetensors": b"bad-1"})
    _stage_weights(d2, {"w.safetensors": b"good-2"})

    with AsyncArchiveQueue(
        objects,
        snapshot_root=snap_root,
        max_retries=2,
        backoff_base_s=0.1,
        backoff_factor=2.0,
        sleep_fn=sleeps.append,
        on_event=events.append,
    ) as queue:
        j1 = queue.enqueue(_make_release(1, 1), d1)
        done_j1 = queue.wait_for(1, timeout_s=5.0)
        assert done_j1 is j1
        assert j1.state == ArchiveState.FAILED
        assert j1.retries == 2
        assert "TimeoutError" in (j1.error or "")
        assert sleeps == [0.1, 0.2]
        assert not objects.exists("policy-releases/r1-v1/RELEASE.json")
        assert not objects.exists("policy-releases/LATEST.json")
        assert _remaining_snapshots(snap_root) == []

        # Worker stays healthy and archives subsequent releases cleanly.
        j2 = queue.enqueue(_make_release(2, 2), d2)
        assert queue.wait_idle(timeout_s=5.0)
        m = queue.metrics()

    assert j2.state == ArchiveState.ARCHIVED
    assert objects.exists("policy-releases/r2-v2/RELEASE.json")
    latest = json.loads(objects.read("policy-releases/LATEST.json").decode("utf-8"))
    assert latest["seq"] == 2
    assert m.failed == 1
    assert m.archived == 1
    assert events[0]["archive_state"] == "failed"
    assert events[0]["archive_ok"] is False
    assert "TimeoutError" in events[0]["error"]


def test_fatal_store_error_fails_without_retry(tmp_path: Path) -> None:
    """Fatal credentials/permission errors fail immediately with zero retries."""
    objects = _RecordingObjectStore(tmp_path / "objects")
    sleeps: list[float] = []

    def deny(_key: str, _src: Path) -> None:
        raise ArchiveFatalError("AccessDenied: bucket credentials invalid")

    objects.write_file_hook = deny
    src = tmp_path / "src"
    _stage_weights(src, {"w.safetensors": b"x"})

    with AsyncArchiveQueue(
        objects,
        snapshot_root=tmp_path / "snaps",
        max_retries=3,
        sleep_fn=sleeps.append,
    ) as queue:
        job = queue.enqueue(_make_release(1, 1), src)
        assert queue.wait_idle(timeout_s=5.0)

    assert job.state == ArchiveState.FAILED
    assert job.retries == 0
    assert sleeps == []


def test_sync_mode_blocks_and_raises_on_permanent_failure(tmp_path: Path) -> None:
    """Sync mode uploads inline on CheckpointStore and raises on permanent errors."""
    ckpt = CheckpointStore(tmp_path / "local-store")
    store = PolicyReleaseStore(ckpt)
    snap_root = tmp_path / "snaps"
    events: list[dict[str, Any]] = []

    src = tmp_path / "src"
    payloads = _stage_weights(src, {"model-00001.safetensors": b"sync-bytes"})
    with AsyncArchiveQueue(store, mode=ArchiveMode.SYNC, snapshot_root=snap_root, on_event=events.append) as queue:
        job = queue.enqueue(_make_release(1, 3), src)
        assert job.state == ArchiveState.ARCHIVED
        assert queue.pending_count == 0
        latest = store.latest()
        assert latest is not None and latest.seq == 1 and latest.version == 3
        resolved = store.resolve(latest)
        assert (resolved / "model-00001.safetensors").read_bytes() == payloads["model-00001.safetensors"]
        assert _remaining_snapshots(snap_root) == []
        assert events[-1]["archive_mode"] == "sync"
        assert events[-1]["archive_state"] == "archived"

    # Sync failure raises ArchiveError and still emits failure event & cleans snapshot.
    fail_events: list[dict[str, Any]] = []
    with AsyncArchiveQueue(
        mode=ArchiveMode.SYNC,
        snapshot_root=snap_root,
        max_retries=1,
        backoff_base_s=0.0,
        upload_fn=lambda _job: (_ for _ in ()).throw(RuntimeError("boom")),
        on_event=fail_events.append,
    ) as failing_queue:
        with pytest.raises(ArchiveError, match="boom"):
            failing_queue.enqueue(_make_release(2, 4), src)
        assert failing_queue.metrics().failed == 1
        assert fail_events[0]["archive_state"] == "failed"
        assert _remaining_snapshots(snap_root) == []


def test_off_mode_performs_zero_uploads_and_emits_off_event(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Off mode performs zero disk snapshots or store writes and emits archive_state='off'."""
    objects = _RecordingObjectStore(tmp_path / "objects")
    snap_root = tmp_path / "snaps"
    events: list[dict[str, Any]] = []

    with caplog.at_level(logging.WARNING):
        with AsyncArchiveQueue(
            objects,
            mode=ArchiveMode.OFF,
            snapshot_root=snap_root,
            on_event=events.append,
        ) as queue:
            job = queue.enqueue(_make_release(5, 25), None)
            m = queue.metrics()

    assert OFF_MODE_WARNING in caplog.text
    assert job.state == ArchiveState.OFF
    assert job.snapshot_dir is None
    assert job.store_bytes == 0
    assert objects.writes == []
    assert not snap_root.exists()
    assert m.off == 1
    assert m.archived == 0
    assert len(events) == 1
    assert events[0]["event"] == EVENT_ARCHIVED
    assert events[0]["archive_mode"] == "off"
    assert events[0]["archive_state"] == "off"
    assert events[0]["archive_ok"] is True
    assert events[0]["store_bytes"] == 0


def test_concurrent_enqueue_and_graceful_close_drain_and_abort(tmp_path: Path) -> None:
    """Concurrent enqueue under WAIT policy drains cleanly; close(drain=False) aborts without leaks."""
    objects = _RecordingObjectStore(tmp_path / "objects-drain")
    snap_root = tmp_path / "snaps-drain"
    events: list[dict[str, Any]] = []

    queue = AsyncArchiveQueue(
        objects,
        mode=ArchiveMode.ASYNC,
        snapshot_root=snap_root,
        max_pending=2,
        backpressure=BackpressurePolicy.WAIT,
        on_event=events.append,
    )

    jobs: list[ArchiveJob] = []
    lock = threading.Lock()

    def producer(seq: int) -> None:
        src = tmp_path / f"concurrent-src-{seq}"
        _stage_weights(src, {"w.safetensors": f"seq-{seq}".encode() * 64})
        job = queue.enqueue(_make_release(seq, seq * 2), src)
        shutil.rmtree(src)
        with lock:
            jobs.append(job)

    threads = [threading.Thread(target=producer, args=(i,)) for i in range(1, 9)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)

    assert queue.close(drain=True, timeout_s=10.0) is True
    assert queue.closed is True
    assert len(jobs) == 8
    assert all(j.state == ArchiveState.ARCHIVED for j in jobs)
    assert queue.metrics().archived == 8
    assert queue.pending_count == 0
    assert _remaining_snapshots(snap_root) == []
    assert len(events) == 8

    # Enqueue after close must fail explicitly.
    late_src = tmp_path / "late"
    _stage_weights(late_src, {"w.safetensors": b"late"})
    with pytest.raises(ArchiveClosedError):
        queue.enqueue(_make_release(9, 18), late_src)

    # Now test close(drain=False): drops queued items and aborts active backoff promptly.
    abort_snaps = tmp_path / "snaps-abort"
    abort_events: list[dict[str, Any]] = []
    started = threading.Event()

    def slow_flaky(job: ArchiveJob) -> int:
        started.set()
        raise ConnectionError("stalled link")

    abort_queue = AsyncArchiveQueue(
        mode=ArchiveMode.ASYNC,
        snapshot_root=abort_snaps,
        max_pending=3,
        max_retries=5,
        backoff_base_s=30.0,  # would hang 30s if abort did not wake sleep
        upload_fn=slow_flaky,
        on_event=abort_events.append,
    )
    a1, a2, a3 = tmp_path / "a1", tmp_path / "a2", tmp_path / "a3"
    for d in (a1, a2, a3):
        _stage_weights(d, {"w.safetensors": b"abort-test"})
    aj1 = abort_queue.enqueue(_make_release(1, 1), a1)
    assert started.wait(timeout=5.0)
    aj2 = abort_queue.enqueue(_make_release(2, 2), a2)
    aj3 = abort_queue.enqueue(_make_release(3, 3), a3)

    t0 = time.monotonic()
    assert abort_queue.close(drain=False, timeout_s=5.0) is True
    assert time.monotonic() - t0 < 2.0
    assert aj1.state == ArchiveState.SKIPPED and aj1.skip_reason == "queue_closed"
    assert aj2.state == ArchiveState.SKIPPED and aj2.skip_reason == "queue_closed"
    assert aj3.state == ArchiveState.SKIPPED and aj3.skip_reason == "queue_closed"
    assert _remaining_snapshots(abort_snaps) == []
    assert len(abort_events) == 3


def test_validation_and_observer_error_isolation(tmp_path: Path) -> None:
    """Invalid options fail fast and a broken on_event callback never breaks archiving."""
    with pytest.raises(ValueError):
        ArchiveMode.parse("invalid")
    with pytest.raises(ValueError):
        BackpressurePolicy.parse("invalid")
    with pytest.raises(ValueError):
        AsyncArchiveQueue(mode=ArchiveMode.ASYNC)
    with pytest.raises(ValueError):
        AsyncArchiveQueue(DirectoryObjectStore(tmp_path / "o"), max_pending=0)
    with pytest.raises(ValueError):
        AsyncArchiveQueue(DirectoryObjectStore(tmp_path / "o"), max_mbps=0.0)

    objects = _RecordingObjectStore(tmp_path / "objects")
    src = tmp_path / "src"
    _stage_weights(src, {"w.safetensors": b"ok"})

    def bad_observer(_event: dict[str, Any]) -> None:
        raise RuntimeError("observer crashed")

    with AsyncArchiveQueue(objects, snapshot_root=tmp_path / "snaps", on_event=bad_observer) as queue:
        job = queue.enqueue(_make_release(1, 1), src)
        assert queue.wait_idle(timeout_s=5.0)

    assert job.state == ArchiveState.ARCHIVED
    assert objects.exists("policy-releases/LATEST.json")
