"""Offline shared-mount, publication, fencing and control-plane checks."""

import errno
import json
import os
import stat
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from yeto.cloud import weka_store as weka
from yeto.launch import island_lifecycle, storage, trainer_island
from yeto.launch.pool.shard_alloc import ShardAllocator
from yeto.launch.pool.store_lock import StoreLock
from yeto.node import store as node_store
from yeto.rl import fleet, up, up_consistency
from yeto.rl.engine import resume, store_dispense, trainer_lease
from yeto.rl.engine.object_store import DirectoryObjectStore, ObjectStoreError


@pytest.mark.parametrize("uri", ["weka:///mnt/weka//a/./", "weka://mnt/weka/a"])
def test_uri_and_launch(uri):
    args = SimpleNamespace(rl_checkpoint_store=uri, rl_single_island_no_sync=True)
    assert weka.parse_weka_uri(uri) == "/mnt/weka/a"
    assert storage.rl_checkpoint_store_plan(args) == ("/mnt/weka/a", None)
    assert storage.island_store_path(args, uri + "/peer", flag="--peer") == "/mnt/weka/a/peer"
    assert storage.resumes_in_new_container(args)
    assert not storage.mounts_store_bucket(args, "together")
    assert not storage.mounts_store_bucket(args, "aws")
    assert fleet.substore_uri("weka:///mnt/weka/a", "fleet/plan.json") == "weka:///mnt/weka/a/fleet/plan.json"


@pytest.mark.parametrize("uri", ["weka://", "weka:///", "weka://.", "weka://../secret", "weka:///root/../a", "s3://x"])
def test_bad_uri(uri):
    with pytest.raises(ValueError):
        weka.parse_weka_uri(uri)


def test_mounts(tmp_path):
    mounts = tmp_path / "mounts"
    mounts.write_text(r"""x / ext4 rw
x /mnt/weka wekafs rw
x /mnt/weka/folder\040name fuse.rclone rw
""")
    assert weka.detect_mount_fstype("/mnt/wekabc", mounts_path=mounts) == "ext4"
    assert weka.check_weka_mount("/mnt/weka/foo", verify_mount=True, mounts_path=mounts) == "wekafs"
    with pytest.raises(ObjectStoreError, match="rclone"):
        weka.check_weka_mount("/mnt/weka/folder name/sub", verify_mount=False, mounts_path=mounts)
    mounts.unlink()
    assert weka.detect_mount_fstype(tmp_path, mounts_path=mounts) is None
    with pytest.raises(ObjectStoreError, match="wekafs"):
        weka.store_from_env(tmp_path, mounts_path=mounts, environ={weka.VERIFY_MOUNT_ENV: "1"})


@pytest.mark.parametrize("fs", sorted(weka.UNSAFE_FUSE_FSTYPES))
def test_mount_refusal_unconditional(tmp_path, fs, monkeypatch):
    monkeypatch.setattr(weka, "detect_mount_fstype", lambda *a, **kw: fs)
    with pytest.raises(ObjectStoreError, match="bucket mount"):
        weka.WekaStore(tmp_path, verify_mount=False)
    for store in (tmp_path, DirectoryObjectStore(tmp_path), resume.CheckpointStore(tmp_path),
                  SimpleNamespace(objects=DirectoryObjectStore(tmp_path)), store_dispense.DirObjects(tmp_path)):
        with pytest.raises(store_dispense.DispenseError, match="bucket mount"):
            store_dispense.ledger_objects(store)


def test_store_paths_and_ledger(tmp_path):
    uri = f"weka://{tmp_path}"
    args = SimpleNamespace(rl_checkpoint_store=uri)
    env = storage.store_object_envs(args, "together", num_nodes=2)
    assert env[weka.URI_ENV] == uri and env[resume.STORE_IMPL_ENV] == "yeto.cloud.weka_store:store_from_env"
    env[weka.LOCK_TTL_ENV] = "77"
    store = resume.store_for(tmp_path, environ=env)
    assert isinstance(store, weka.WekaStore) and store.objects.stale_lock_s == 77
    assert resume.store_at(uri, environ={}).root == resume.store_for(uri, environ={}).root == tmp_path
    assert isinstance(store_dispense.ledger_objects(uri), weka.WekaObjectStore)
    assert store_dispense.ledger_objects(store) is store.objects
    assert store_dispense.ledger_objects(store.objects) is store.objects
    run = SimpleNamespace(cfg={"store": uri}, env=env)
    head = up.Run._objects(run)
    files = weka.WekaStoreFiles(tmp_path)
    assert files.read("a") is None
    for key in ("ab", "aa", "ac"):
        files.write(key, b"value")
    assert head.read("ab") == trainer_island.head_store_objects(uri).read("ab") == b"value"
    meta, now = store.objects.list_meta("a", start_after="aa", end="ac")
    assert meta == [("ab", (tmp_path / "ab").stat().st_mtime)] and now >= meta[0][1]
    lock = StoreLock.acquire(head, "fleet/pool")
    assert lock and StoreLock.acquire(store.objects, "fleet/pool") is None
    lock.release()
    assert StoreLock.acquire(store.objects, "fleet/pool").token > lock.token
    lease = trainer_lease.TrainerLease.claim(trainer_lease.lease_objects(store), incarnation="one")
    assert trainer_lease.TrainerLease.current(head) == lease.generation
    with ThreadPoolExecutor(6) as pool:
        numbers = list(pool.map(lambda n: ShardAllocator(head, "samplers").allocate(), range(12)))
    assert len(set(numbers)) == 12


@pytest.mark.parametrize("link_error", [None, errno.EPERM, errno.EXDEV, errno.ENOTSUP])
def test_one_winner(tmp_path, monkeypatch, link_error):
    if link_error:
        def unsupported(*args):
            raise OSError(link_error, "no link")

        monkeypatch.setattr(os, "link", unsupported)
    objects = weka.WekaObjectStore(tmp_path)
    with ThreadPoolExecutor(8) as pool:
        winners = list(pool.map(lambda i: objects.create("key", str(i).encode()), range(16)))
    assert sum(winners) == 1
    assert objects.read("key") == str(winners.index(True)).encode()
    assert list(tmp_path.iterdir()) == [tmp_path / "key"]


def test_stale_lock_race_and_token(tmp_path):
    obj = weka.WekaObjectStore(tmp_path, stale_lock_s=5)
    obj.write("key", b"original")
    obj.lock_path.write_text(json.dumps({"acquired_at": time.time() - 10, "token": "lost"}))
    os.utime(obj.lock_path, (1, 1))
    with ThreadPoolExecutor(8) as pool:
        winners = list(pool.map(lambda i: obj.replace_if("key", str(i).encode(), b"original"), range(12)))
    assert sum(winners) == 1
    assert obj.list("") == ["key"]
    with obj._replace_lock():
        doc = json.loads(obj.lock_path.read_text())
        assert set(doc) == {"host", "pid", "owner", "acquired_at"}
        with pytest.raises(ObjectStoreError, match="timed out"):
            weka.WekaObjectStore(tmp_path, lock_timeout_s=0).write_exclusive("key", b"wrong")
        obj.lock_path.write_text(json.dumps({**doc, "owner": "new-owner"}))
    assert json.loads(obj.lock_path.read_text())["owner"] == "new-owner"


def test_publication_fsync_and_cleanup(tmp_path, monkeypatch):
    store = weka.WekaStore(tmp_path)
    src = tmp_path / "src"
    src.write_bytes(b"content")
    calls = []
    real = os.fsync

    def spy(fd):
        calls.append(os.fstat(fd).st_ino)
        real(fd)

    monkeypatch.setattr(os, "fsync", spy)
    store.objects.write_file("LATEST", src)
    assert calls == [(tmp_path / "LATEST").stat().st_ino, tmp_path.stat().st_ino]
    store.commit()
    assert calls[:2] == calls[2:]
    with pytest.raises(FileNotFoundError):
        store.objects.write_file("dest", tmp_path / "missing")
    assert not list(tmp_path.glob("*.tmp"))


def test_onsite_service_and_head_share_the_store(tmp_path):
    from yeto.rl import fleet_service

    uri = f"weka://{tmp_path}/run"
    site = fleet_service.Onsite({"run": "test", "store": uri}, "syncer")
    site.objects.write("fleet/plan.json", b"plan")
    assert weka.WekaStoreFiles(tmp_path / "run").read(rel="fleet/plan.json") == b"plan"


@pytest.mark.parametrize("code", [errno.EINVAL, errno.EPERM, errno.EBADF, errno.EIO])
def test_directory_fsync_only_ignores_unsupported_errors(tmp_path, monkeypatch, code):
    real = os.fsync

    def sync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(code, "fsync")
        real(fd)

    monkeypatch.setattr(os, "fsync", sync)
    objects = weka.WekaObjectStore(tmp_path)
    if code == errno.EIO:
        with pytest.raises(OSError, match="fsync"):
            objects.write("record", b"data")
    else:
        assert objects.create("record", b"data")
        objects.write("record", b"more")


def test_stale_incomplete_lock_and_non_fallback_io_failure(tmp_path, monkeypatch):
    store = weka.WekaObjectStore(tmp_path, lock_timeout_s=0)
    store.lock_path.write_bytes(b"{")
    os.utime(store.lock_path, (1, 1))
    store.write_exclusive("value", b"data")

    def broken_link(*args):
        raise OSError(errno.EIO, "remote error")

    monkeypatch.setattr(os, "link", broken_link)
    with pytest.raises(OSError, match="remote error"):
        store.create("other", b"data")
    assert list(tmp_path.iterdir()) == [tmp_path / "value"]


def test_a_crashed_reaper_does_not_permanently_block_the_store(tmp_path):
    store = weka.WekaObjectStore(tmp_path, lock_timeout_s=1)
    store.lock_path.write_text(json.dumps({"token": "abandoned", "acquired_at": 1}))
    os.utime(store.lock_path, (1, 1))
    abandoned = tmp_path / ".weka-replace-if.reap.lock.tmp"
    abandoned.touch()
    os.utime(abandoned, (1, 1))
    store.write_exclusive("value", b"data")
    assert list(tmp_path.iterdir()) == [tmp_path / "value"]


def test_failed_fallback_can_be_retried(tmp_path, monkeypatch):
    objects = weka.WekaObjectStore(tmp_path)
    real = os.replace

    def unsupported(*args):
        raise OSError(errno.EXDEV, "no links")

    def fail_publish(tmp, path):
        if path == tmp_path / "key":
            raise OSError(errno.EIO, "write failure")
        real(tmp, path)

    monkeypatch.setattr(os, "link", unsupported)
    monkeypatch.setattr(os, "replace", fail_publish)
    with pytest.raises(OSError, match="write failure"):
        objects.create("key", b"claim")
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(os, "replace", real)
    assert objects.create("key", b"claim")


@pytest.mark.parametrize("driver", ["mountpoint-s3", "goofys", "s3fs", "gcsfuse", "rclone", "ossfs"])
def test_generic_fuse_driver_in_source(tmp_path, driver):
    mounts = tmp_path / "mounts"
    mounts.write_text(f"x / ext4 rw\n{driver} {tmp_path} fuse rw\n")
    with pytest.raises(ObjectStoreError, match=driver):
        weka.check_weka_mount(tmp_path / "run", mounts_path=mounts, verify_mount=False)


@pytest.mark.parametrize("bucket_home", [False, True])
def test_all_object_entrypoints_reject_unsafe_mounts(monkeypatch, tmp_path, bucket_home):
    root = tmp_path
    if bucket_home:
        monkeypatch.setenv("HOME", str(tmp_path))
        root = root / "yeto-checkpoint-store" / "child"
    fs = "ext4" if bucket_home else "fuse.s3fs"
    monkeypatch.setattr(weka, "detect_mount_fstype", lambda *args, **kw: fs)
    uri = f"weka://{root}"
    for path in [str(root), uri]:
        with pytest.raises(ObjectStoreError, match="bucket mount"):
            node_store.open_objects(path)
    for store in [root, uri, DirectoryObjectStore(root), resume.CheckpointStore(root),
                  SimpleNamespace(objects=DirectoryObjectStore(root))]:
        with pytest.raises(trainer_lease.TrainerLeaseError, match="bucket mount"):
            trainer_lease.lease_objects(store)
        with pytest.raises(store_dispense.DispenseError, match="bucket mount"):
            store_dispense.ledger_objects(store)
    if bucket_home:
        with pytest.raises(store_dispense.DispenseError, match="bucket mount"):
            store_dispense.ledger_objects("~/yeto-checkpoint-store/a")
        fs = "wekafs"
        assert store_dispense.ledger_objects(uri).root == root


def test_weka_control_plane_and_normalized_pool_store(tmp_path):
    uri = f"weka://{tmp_path}"
    head = island_lifecycle.store_objects(uri)
    head.write("syncer", b"ready")
    for objects in [trainer_lease.lease_objects(uri), node_store.open_objects(uri)]:
        assert isinstance(objects, weka.WekaObjectStore) and objects.read("syncer") == b"ready"
    cfg = {"provider": {"kind": "together", "store": "weka://mnt/weka/a"}}
    canonical = "weka:///mnt/weka/a"
    args = SimpleNamespace(rl_checkpoint_store=canonical + "/")
    assert up_consistency.pool_store(cfg) == canonical
    assert not up_consistency.store_problems(canonical, args, cfg)
    run = SimpleNamespace(cfg={"store": canonical + "/"}, pools=[SimpleNamespace(data_path="r2", load=lambda: cfg)],
                          fleet_plan=lambda: None, pool_doc=lambda _: {"finished": True})
    assert up.Run.pools_data_ended(run)
    with pytest.raises(ValueError, match="--peer"):
        storage.island_store_path(SimpleNamespace(rl_checkpoint_store="modal-volume://vol"), uri, flag="--peer")


def test_weka_commit_syncs_contents_and_parents(tmp_path, monkeypatch):
    store = weka.WekaStore(tmp_path)
    folder = tmp_path / "models"
    folder.mkdir()
    for file in [tmp_path / "LATEST", folder / "weights"]:
        file.write_bytes(b"ok")
    calls = []
    monkeypatch.setattr(os, "fsync", lambda fd: calls.append(os.fstat(fd).st_ino))
    store.commit(paths=["models/weights", "models/deleted"])
    assert set(calls) == {p.stat().st_ino for p in (tmp_path, folder, folder / "weights", tmp_path / "LATEST")}
    assert calls[-1] == tmp_path.stat().st_ino
    calls.clear()
    store.commit(paths=["models"])
    assert (folder / "weights").stat().st_ino in calls and folder.stat().st_ino in calls


@pytest.mark.parametrize("link_error", [errno.EPERM, errno.EXDEV, errno.ENOTSUP, errno.EOPNOTSUPP])
def test_directory_fallback_readers_only_see_complete_winner(tmp_path, monkeypatch, link_error):
    objects = DirectoryObjectStore(tmp_path)
    real_replace = os.replace
    payload = b"complete" * 65536
    publishing, proceed = threading.Event(), threading.Event()

    def unsupported(*args):
        raise OSError(link_error, "no link")

    def publish(tmp, path):
        assert tmp.read_bytes() == payload and not path.exists()
        publishing.set()
        assert proceed.wait(5)
        real_replace(tmp, path)

    monkeypatch.setattr(os, "link", unsupported)
    monkeypatch.setattr(os, "replace", publish)
    with ThreadPoolExecutor(4) as pool:
        futures = [pool.submit(objects.create, "key", payload) for _ in range(4)]
        try:
            assert publishing.wait(5)
            assert objects.read("key") is None and objects.list("") == []
        finally:
            proceed.set()
        assert sum(f.result() for f in futures) == 1
    assert objects.read("key") == payload and objects.list("") == ["key"]
    assert not list(tmp_path.glob("key.*.tmp"))


def test_lock_published_complete_after_fsync_even_with_private_umask(tmp_path, monkeypatch):
    store = weka.WekaObjectStore(tmp_path)
    sync, link = os.fsync, os.link
    synced = set()

    def observed_sync(fd):
        sync(fd)
        synced.add(os.fstat(fd).st_ino)

    def observed_link(tmp, path):
        if path == store.lock_path:
            assert not path.exists()
            assert tmp.stat().st_ino in synced
            assert stat.S_IMODE(tmp.stat().st_mode) == 0o644
            assert json.loads(tmp.read_text())["owner"]
        link(tmp, path)

    monkeypatch.setattr(os, "fsync", observed_sync)
    monkeypatch.setattr(os, "link", observed_link)
    mask = os.umask(0o077)
    try:
        with store._replace_lock() as lock:
            record = json.loads(store.lock_path.read_text())
            assert record["owner"] == lock.owner and record["pid"] == os.getpid()
            assert record["host"] and record["acquired_at"] > 0
    finally:
        os.umask(mask)
    assert not list(tmp_path.iterdir())


def test_lock_failed_write_never_links_partial_record(tmp_path, monkeypatch):
    store = weka.WekaObjectStore(tmp_path)

    def broken(record, fh):
        fh.write("{")
        assert not store.lock_path.exists()
        raise OSError(errno.ENOSPC, "full")

    monkeypatch.setattr(json, "dump", broken)
    with pytest.raises(OSError, match="full"), store._replace_lock():
        pytest.fail("partial lock acquired")
    assert not list(tmp_path.iterdir())


def test_reaping_uses_only_server_clock_and_no_cross_uid_utime(tmp_path, monkeypatch):
    store = weka.WekaObjectStore(tmp_path, lock_timeout_s=0, stale_lock_s=60)
    store.lock_path.write_text(json.dumps({"owner": "fresh", "acquired_at": 1}))
    monkeypatch.setattr(time, "time", lambda: 10**12)
    with pytest.raises(ObjectStoreError, match="timed out"):
        store.write_exclusive("key", b"data")
    store.lock_path.write_text(json.dumps({"owner": "old", "acquired_at": 10**12}))
    os.utime(store.lock_path, (1, 1))
    monkeypatch.setattr(os, "utime", lambda *_a, **_kw: pytest.fail("changed foreign metadata"))
    monkeypatch.setattr(time, "time", lambda: 0)
    store.write_exclusive("key", b"data")
    assert store.read("key") == b"data"


@pytest.mark.parametrize("lost", ["inode", "owner", "removed", "expired"])
def test_lost_lock_fences_commit_and_preserves_successor(tmp_path, monkeypatch, lost):
    store = weka.WekaObjectStore(tmp_path)
    store.write("key", b"initial")
    publish = store._publish_locked

    def take_over(tmp, path, lock):
        if lost == "inode":
            successor = tmp_path / "successor"
            successor.write_bytes(store.lock_path.read_bytes())
            os.replace(successor, store.lock_path)
        elif lost == "owner":
            store.lock_path.write_text(json.dumps({"owner": "another"}))
        elif lost == "removed":
            store.lock_path.unlink()
        else:
            store.stale_lock_s = 1e-9
            time.sleep(0.01)
        publish(tmp, path, lock)

    monkeypatch.setattr(store, "_publish_locked", take_over)
    with pytest.raises(ObjectStoreError, match="lock"):
        store.replace_if("key", b"wrong", b"initial")
    assert store.read("key") == b"initial"
    assert store.lock_path.exists() == (lost in ("inode", "owner"))


def test_lost_during_acquire_raises_store_error(tmp_path, monkeypatch):
    store = weka.WekaObjectStore(tmp_path)
    link = os.link

    def reap(tmp, path):
        link(tmp, path)
        if path == store.lock_path:
            path.unlink()

    monkeypatch.setattr(os, "link", reap)
    with pytest.raises(ObjectStoreError, match="lost"):
        store.write_exclusive("key", b"never")
    assert not list(tmp_path.iterdir())


def test_two_stale_reapers_cannot_retire_a_fresh_successor(tmp_path, monkeypatch):
    store = weka.WekaObjectStore(tmp_path, stale_lock_s=60)
    store.lock_path.write_text(json.dumps({"owner": "old"}))
    os.utime(store.lock_path, (1, 1))
    observed, resume_reaper = threading.Event(), threading.Event()
    read = weka._read_lock

    def pause(path):
        lock = read(path)
        if not observed.is_set():
            observed.set()
            assert resume_reaper.wait(5)
        return lock

    monkeypatch.setattr(weka, "_read_lock", pause)
    with ThreadPoolExecutor(1) as pool:
        late = pool.submit(store._retire)
        assert observed.wait(5)
        assert store._retire()
        with store._replace_lock() as current:
            resume_reaper.set()
            assert not late.result()
            store._verify_lock_held(current)
    assert not list(tmp_path.iterdir())


def test_fuse_mount_and_dashboard_dispatch(tmp_path):
    from yeto.dashboard import cli
    from yeto.dashboard.store_tapes import open_objects

    mounts = tmp_path / "mounts"
    mounts.write_text(f"weka {tmp_path} fuse.wekafs rw 0 0\n")
    assert weka.check_weka_mount(tmp_path, mounts_path=mounts, verify_mount=True) == "fuse.wekafs"
    uri = f"weka://{tmp_path}/runs/test"
    objects = open_objects(uri)
    assert isinstance(objects, weka.WekaObjectStore)
    objects.write("tapes/check", b"visible")
    assert cli._store(SimpleNamespace(store=uri)).objects.read("tapes/check") == b"visible"


def test_unmerged_weka_shards_drive_the_held_trainer(tmp_path):
    from yeto.rl.engine.rollout_data_path import open_r2
    from yeto.rl.engine.sample_buffer import UnmergedShards, needs_shards, open_trainer_buffer
    from yeto.rl.engine.trainer_lifecycle import SampleIndexEntry

    uri = f"weka://{tmp_path}/run"
    store = resume.store_for(uri)
    assert store.objects.buffer_shards and needs_shards(store) and needs_shards(store.objects)
    args = SimpleNamespace(rl_checkpoint_store=uri, rollout_batch_size=1, tuning="full")
    islands = SimpleNamespace(release_incarnation=lambda *_: True, start_events=list)
    head = trainer_island.object_store_binding(args, store.objects, islands, journal_dir=tmp_path)
    assert isinstance(head.buffer.unmerged, UnmergedShards)
    assert head.buffer.backlog(0).samples == 0
    path = open_r2({"store": uri, "sampler_id": "roll-1"}, environ={})
    assert path.samples.shard == "roll-1"
    ref = path.samples.write_payload("test", b"committed")
    path.samples.append(SampleIndexEntry("test", 0, ref, 3, 1.0))
    assert head.buffer.backlog(0).batches == 1 and not store.objects.list("sample-buffer/index/")
    consumer = open_trainer_buffer(store, batch_size=1)
    assert consumer.entries()[0].sample_id == "test"
    assert head.buffer.backlog(0).batches == 1
    assert not head.buffer.unmerged.pending(consumer.shard_positions(1))[0]


def test_unmerged_shards_normalize_active_and_retired_member_names(tmp_path):
    from yeto.rl.engine.member_table import MemberTableWriter
    from yeto.rl.engine.sample_buffer import FileSampleBuffer, UnmergedShards, shard_index
    from yeto.rl.engine.trainer_lifecycle import SampleIndexEntry

    objects = weka.WekaObjectStore(tmp_path)
    table = MemberTableWriter(objects, "pool", "roll")
    table.publish(["roll-a/1", "roll-b/2"])
    view = UnmergedShards(objects, environ={"YETO_RL_MEMBER_TABLE": "1"})
    writer = FileSampleBuffer(objects, batch_size=1, index=shard_index("roll-a/1"))
    writer.append(SampleIndexEntry("g", 0, writer.write_payload("g", b"group"), 1, 1.0))
    writer.mark_data_end()
    pending, ended = view.pending({})
    assert [entry.sample_id for entry in pending] == ["g"] and not ended
    table.publish(["roll-a/1"], retired=["roll-b/2"])
    assert view.pending({"roll-a_1": 1}) == ([], True)


@pytest.mark.parametrize("config", [{"rl_buffer_shards": ["one"]}, {"island_env": ["YETO_RL_MEMBER_TABLE=1"]},
                                    {"island_env": ["YETO_SAMPLE_BUFFER_SHARDS=one"]}])
def test_scheduler_also_counts_explicit_shards_on_other_object_stores(tmp_path, config):
    from yeto.rl.engine.sample_buffer import FileSampleBuffer, shard_index
    from yeto.rl.engine.trainer_lifecycle import SampleIndexEntry

    objects = DirectoryObjectStore(tmp_path)
    args = SimpleNamespace(rollout_batch_size=1, **config)
    islands = SimpleNamespace(release_incarnation=lambda *_: True, start_events=list)
    head = trainer_island.object_store_binding(args, objects, islands, journal_dir=tmp_path)
    writer = FileSampleBuffer(objects, batch_size=1, index=shard_index("one"))
    writer.append(SampleIndexEntry("g", 0, writer.write_payload("g", b"group"), 1, 1.0))
    assert head.buffer.backlog(0).samples == 1


@pytest.mark.parametrize("dynamic", [False, True])
def test_held_trainer_waits_for_each_member_to_end(tmp_path, dynamic):
    from yeto.rl.engine.member_table import MemberTableWriter
    from yeto.rl.engine.sample_buffer import FileSampleBuffer, shard_index

    objects = weka.WekaObjectStore(tmp_path)
    args = SimpleNamespace(rollout_batch_size=1, rl_buffer_shards=["roll-0"], island_env=[])
    if dynamic:
        args.island_env = ["YETO_RL_MEMBER_TABLE=1"]
        table = MemberTableWriter(objects, "pool", "roll")
        table.publish(["roll-0", "roll-1"])
    else:
        args.rl_buffer_shards.append("roll-1")
    islands = SimpleNamespace(release_incarnation=lambda *_: True, start_events=list)
    head = trainer_island.object_store_binding(args, objects, islands, journal_dir=tmp_path)
    FileSampleBuffer(objects, batch_size=1, index=shard_index("roll-0")).mark_data_end()
    assert not head.buffer.backlog(0).data_ended
    if dynamic:
        table.publish(["roll-0"], retired=["roll-1"])
    else:
        FileSampleBuffer(objects, batch_size=1, index=shard_index("roll-1")).mark_data_end()
    assert head.buffer.backlog(0).data_ended
