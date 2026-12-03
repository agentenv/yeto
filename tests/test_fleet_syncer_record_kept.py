"""6.7 F1: a syncer that keeps running across ``yeto run down`` / ``yeto run up`` writes its
record again when the record is gone from the run store, so the islands of the next run up
find it without a restart of the syncer service."""

from __future__ import annotations

import json
from types import SimpleNamespace

from yeto.launch import fleet_syncer
from yeto.rl import island_launches
from yeto.rl.engine.object_store import DirectoryObjectStore

EXTRA = {"service": "10.0.0.9", "service_node": "site-s", "service_generation": 3, "key_id": "abc"}


class Running:
    """A head-mode syncer that runs until ``finish`` is set."""

    def __init__(self) -> None:
        self.done = False

    def probe(self):
        return None

    def exited_ok(self):
        return self.done

    def finished(self):
        return self.done


def _args(tmp_path):
    return SimpleNamespace(cluster_prefix="r-f1", rl_syncer_epoch=4, rl_sync_max_learners=2,
                           rl_checkpoint_store=str(tmp_path / "store"))


def test_a_record_gone_while_the_syncer_runs_is_written_again_for_the_next_run_up(tmp_path, monkeypatch):
    store = DirectoryObjectStore(tmp_path / "store")
    monkeypatch.setattr(fleet_syncer, "wait_listening", lambda *a, **k: None)
    syncer, polls, recorded = Running(), [], []

    def sleep(_s):
        polls.append(island_launches.read_syncer_record(store))
        if len(polls) == 1:  # run down, then run up: the record is gone, the syncer still runs
            store.delete(island_launches.SYNCER_RECORD)
        elif len(polls) == 3:
            syncer.done = True

    rc = fleet_syncer.serve(_args(tmp_path), "10.0.0.9:29400", 2, clusters=[], head_mode=True, local_syncer=syncer,
                            record_extra=EXTRA, on_record=recorded.append, early_finish=True, objects=store,
                            sleep=sleep, stopped=lambda: None)
    assert rc == 0
    rec = island_launches.read_syncer_record(store)
    assert rec is not None and rec["addr"] == "10.0.0.9:29400" and rec["syncer_epoch"] == 4
    assert rec["service_generation"] == 3 and rec["service"] == "10.0.0.9"
    assert polls[1] is not None, "written again at the poll after it was gone"
    assert len(recorded) == 2  # the first record, then the one written again (on_record: the heartbeat's running)


def test_a_record_that_is_there_is_never_rewritten(tmp_path):
    store = DirectoryObjectStore(tmp_path / "store")
    newer = dict(EXTRA, service_generation=7)
    island_launches.write_syncer_record(store, addr="10.0.0.9:29400", syncer_epoch=5, learners=2, max_learners=2,
                                        run="r-f1", extra=newer)
    before = store.read(island_launches.SYNCER_RECORD)
    assert fleet_syncer.keep_record(_args(tmp_path), "10.0.0.9:29400", 2, objects=store, extra=EXTRA) is None
    assert store.read(island_launches.SYNCER_RECORD) == before
    assert json.loads(before)["service_generation"] == 7


def test_a_store_error_is_said_and_tried_again(tmp_path, capsys):
    class Broken:
        def read(self, key):
            raise OSError("store down")

    assert fleet_syncer.keep_record(_args(tmp_path), "10.0.0.9:29400", 2, objects=Broken(), extra=EXTRA) is None
    assert "tried again at the next poll" in capsys.readouterr().err


def test_the_service_watcher_says_why_it_waits_when_the_record_is_gone(tmp_path, monkeypatch):
    store = DirectoryObjectStore(tmp_path / "store")
    monkeypatch.setenv("YETO_ISLAND_HMAC_KEY", "k")
    kid = fleet_syncer.environ_key_id()
    beat = [0.0]
    logs: list[str] = []

    def sleep(_s):
        beat[0] += 30
        fleet_syncer.write_service_status(store, host="10.0.0.9", state=fleet_syncer.SERVICE_RUNNING, key=kid,
                                          generation=3, clock=lambda: 1000 + beat[0])

    fleet_syncer.write_service_status(store, host="10.0.0.9", state=fleet_syncer.SERVICE_RUNNING, key=kid,
                                      generation=3, clock=lambda: 1000.0)
    ticks = iter(range(0, 10_000, 5))
    args = SimpleNamespace(rl_fleet_syncer_service="10.0.0.9", cluster_prefix="r-f1-watch",
                           rl_checkpoint_store=str(tmp_path / "store"))
    rc = fleet_syncer.watch_service(args, objects=store, sleep=sleep, clock=lambda: float(next(ticks)), wait_s=20,
                                    poll_s=5, log=logs.append)
    assert rc == 1
    assert any("its record is not in the run store; the service writes it again" in line for line in logs), logs
