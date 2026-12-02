"""The store lock of ``yeto sandbox prepare`` / ``validate`` (``yeto.sandbox.store_lock``)."""

from __future__ import annotations

import json
import threading

import pytest
from test_rl_object_store import URI, FakeS3

from yeto.cloud import s3_store
from yeto.rl.engine.object_store import DirectoryObjectStore
from yeto.sandbox.store_lock import StoreLock, StoreLockBusy, StoreLockError

KEY = "sandbox/prepare.lock"


class Clock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


@pytest.fixture(params=["directory", "s3"])
def objects(request, tmp_path):
    if request.param == "directory":
        return DirectoryObjectStore(tmp_path / "store")
    return s3_store.S3ObjectStore(URI, client=FakeS3())


def test_one_of_two_contenders_wins(objects):
    clock = Clock()
    a = StoreLock(objects, KEY, holder="a", lease_s=60, clock=clock)
    b = StoreLock(objects, KEY, holder="b", lease_s=60, clock=clock)
    assert a.acquire() is True
    assert b.acquire() is False
    assert a.acquire() is True  # re-entrant for the holder
    assert a.current()["holder"] == "a"


def test_dead_holder_is_taken_over_after_its_lease(objects):
    clock = Clock()
    a = StoreLock(objects, KEY, holder="a", lease_s=60, clock=clock)
    assert a.acquire()
    clock.now += 59
    b = StoreLock(objects, KEY, holder="b", lease_s=60, clock=clock)
    assert not b.acquire()
    clock.now += 2  # a stopped renewing ("died")
    assert b.acquire()
    assert b.current()["holder"] == "b"
    # the old holder finds it lost the lock and writes nothing
    assert a.lost() and a.renew() is False
    a.release()
    assert b.current()["holder"] == "b" and not b.current()["released"]
    c = StoreLock(objects, KEY, holder="c", lease_s=60, clock=clock)
    assert not c.acquire()


def test_renew_keeps_the_lock_and_release_frees_it(objects):
    clock = Clock()
    a = StoreLock(objects, KEY, holder="a", lease_s=60, clock=clock)
    assert a.acquire()
    clock.now += 50
    assert a.renew()
    clock.now += 50  # past the first lease, within the renewed one
    b = StoreLock(objects, KEY, holder="b", lease_s=60, clock=clock)
    assert not b.acquire()
    a.release()
    assert b.acquire()


def test_racing_takers_of_an_expired_lock_get_one_winner(objects):
    clock = Clock()
    assert StoreLock(objects, KEY, holder="dead", lease_s=10, clock=clock).acquire()
    clock.now += 11
    takers = [StoreLock(objects, KEY, holder=f"t{i}", lease_s=10, clock=clock) for i in range(2)]
    # both read the expired record before either creates the next generation
    gens = [t._generations() for t in takers]
    assert gens[0] == gens[1] == [1]
    assert [t.acquire() for t in takers].count(True) == 1


def test_threads_race_for_the_lock(tmp_path):
    objects = DirectoryObjectStore(tmp_path / "store")
    barrier = threading.Barrier(8)
    won: list[str] = []

    def contend(i: int) -> None:
        lock = StoreLock(objects, KEY, holder=f"h{i}", lease_s=600)
        barrier.wait()
        if lock.acquire():
            won.append(lock.holder)

    threads = [threading.Thread(target=contend, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(won) == 1
    assert json.loads(objects.read(f"{KEY}/00000001.json"))["holder"] == won[0]


def test_context_manager_raises_when_busy(objects):
    clock = Clock()
    with StoreLock(objects, KEY, holder="a", lease_s=600, clock=clock) as held:
        assert held.generation == 1
        with pytest.raises(StoreLockBusy, match="'a'"), StoreLock(objects, KEY, holder="b", lease_s=600, clock=clock):
            pass
    with StoreLock(objects, KEY, holder="b", lease_s=600, clock=clock) as held:
        assert held.generation == 2


def test_refuses_a_store_without_atomic_create(tmp_path):
    objects = s3_store.S3ObjectStore(URI, client=FakeS3(conditional=False))
    lock = StoreLock(objects, KEY, holder="a", lease_s=60)
    with pytest.raises(StoreLockError):
        lock.acquire()


def test_a_holder_known_dead_is_taken_over_before_its_lease_ends(objects):
    first = StoreLock(objects, "locks/prep", holder="h:1", lease_s=600)
    assert first.acquire()
    alive = StoreLock(objects, "locks/prep", holder="h:2", lease_s=600, dead=lambda record: False)
    assert not alive.acquire()
    taker = StoreLock(objects, "locks/prep", holder="h:2", lease_s=600,
                      dead=lambda record: record["holder"] == "h:1")
    assert taker.acquire()
    assert first.lost()
