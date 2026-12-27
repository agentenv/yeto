"""``yeto run up`` runtime of an island fleet, island by island (:mod:`yeto.rl.up_fleet_runtime`):
the first-group wait, starvation and release stall per island, the data end per island,
the fleet's spend and budget, per-island trips (``FleetStops``) and the restart init.
Every island's ``trainer<k>/`` is a local directory store."""

from __future__ import annotations

import copy
import json
import types

import pytest

from tests.test_run_up_fleet import _cfg, _write, files  # noqa: F401
from yeto.breakers.events import clear_stop_reason, current_stop_reason
from yeto.launch.rollout.pools import PoolRef
from yeto.rl import up
from yeto.rl.engine.object_store import DirectoryObjectStore

STORE = "s3://b/runs/r"
MIN = 60.0


class Clock:
    def __init__(self):
        self.t = 1_000_000.0
        self.hooks = []

    def time(self):
        return self.t

    def sleep(self, s):
        self.t += s
        for hook in list(self.hooks):
            hook(self.t)


@pytest.fixture
def fleet_run(files, monkeypatch, tmp_path):  # noqa: F811
    """A two-island fleet (_cfg: island 0 east = i0-vllm + i0-sglang, island 1 west =
    i1-sglang) on a local store; ``build(**edits)`` returns the Run."""
    clock = Clock()
    monkeypatch.setattr(up, "time", types.SimpleNamespace(time=clock.time, monotonic=clock.time, sleep=clock.sleep,
                                                         gmtime=lambda *a: __import__("time").gmtime(*a),
                                                         strftime=lambda *a: __import__("time").strftime(*a)))
    from yeto import runs

    monkeypatch.setattr(runs, "RUNS_DIR", tmp_path / "runs")
    root = tmp_path / "bucket"
    nc_dir = tmp_path / "nc"
    nc_dir.mkdir()

    def objects_of(self, store):
        rel = str(store)[len(STORE):].strip("/")
        return DirectoryObjectStore(root / rel) if rel else DirectoryObjectStore(root)

    monkeypatch.setattr(up.Run, "_objects", lambda self: DirectoryObjectStore(root))
    monkeypatch.setattr(up.Run, "_objects_of", objects_of)
    monkeypatch.setattr("yeto.launch.nc.pool_run.pool_process", lambda cfg: {"alive": True})
    clear_stop_reason()

    def build(cfg=None, **extra):
        cfg = cfg or _cfg(files, **extra)
        cfg.setdefault("env", {})["YETO_NC_STATE_DIR"] = str(nc_dir)
        run = up.Run(up.load_config(_write(files, cfg)))
        run.clock = clock
        run.root = root
        run.nc_dir = nc_dir
        run.calls = []
        run._cmd = lambda argv, *, log, timeout=None: run.calls.append(list(argv)) or 0
        return run

    yield build
    clear_stop_reason()


def _store(run, k):
    return DirectoryObjectStore(run.root / f"trainer{k}")


def _groups(run, k, shard, n, *, end=False, start=0):
    from yeto.rl.engine.buffer_payload import encode_group
    from yeto.rl.engine.sample_buffer import FileSampleBuffer, shard_index
    from yeto.rl.engine.trainer_lifecycle import SampleIndexEntry

    writer = FileSampleBuffer(_store(run, k), batch_size=1, index=shard_index(shard))
    for i in range(start, start + n):
        ref = writer.write_payload(f"{shard}-{i}", encode_group([{"i": i}]))
        writer.append(SampleIndexEntry(f"{shard}-{i}", 1, ref, 8, float(i + 1)))
    if end:
        writer.mark_data_end()


def _pool_state(run, shard_base, *, finished=False, members=()):
    doc = {"members": list(members)}
    if finished:
        doc["finished"] = "sampler exited 0 on the data end"
    (run.nc_dir / f"pool-{shard_base}.json").write_text(json.dumps(doc))


def _ledger(run, *, slots, trained=(), running=()):
    """The fleet's shared task ledger: ``trained`` slots settled, ``running`` = [(slot, holder)]."""
    from yeto.rl.engine import store_dispense as sd

    ledger = sd.ledger_objects(DirectoryObjectStore(run.root / "fleet" / "dispense"))
    ledger.write("task-dispense/plan.json", json.dumps({"slots": slots, "rows": slots}).encode())
    for p in trained:
        ledger.write(f"task-dispense/done/{sd._pkey(p)}.trained", b"{}")
    for p, holder in running:
        ledger.write(f"task-dispense/claims/{sd._pkey(p)}/{sd._akey(0)}",
                     json.dumps({"holder": holder, "lease_s": 1e9}).encode())


def _events(run):
    path = run.dir / "events.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _out(capsys):
    return [line.split(" [rl up] ", 1)[1] for line in capsys.readouterr().out.splitlines() if " [rl up] " in line]


def _stops(run):
    return [c for c in run.calls if "pool-stop" in c]


# -- the first group (2.6) -------------------------------------------------------------------

def test_the_first_group_wait_waits_only_for_the_island_without_one(fleet_run, capsys):
    run = fleet_run(first_group={"timeout_s": 3600, "poll_s": 60})
    _groups(run, 0, "vl-i0-0", 1)
    polls = []
    run.clock.hooks.append(lambda t: polls.append(t) or (len(polls) == 3 and _groups(run, 1, "sg-i1-0", 2)))
    assert run.wait_first_group() is None
    out = _out(capsys)
    waits = [line for line in out if line.startswith("first group: waiting")]
    assert waits == ["first group: waiting for island 1 (west) (island 0 (east) has a group)"]  # logged once
    assert "first group: island 0 (east): 1 object(s) in s3://b/runs/r/trainer0" in out
    assert "first group: island 1 (west): 2 object(s) in s3://b/runs/r/trainer1" in out
    assert len(polls) == 3
    assert run.state["steps"]["first_group"]["islands"] == [0, 1]
    assert run.state["steps"]["first_group"]["objects"] == 3
    assert run.buffer_objects() == 0  # the run store's root holds no buffer: why the wait is per island


def test_an_island_past_its_first_group_timeout_stops_alone(fleet_run, capsys):
    run = fleet_run(first_group={"timeout_s": 300, "poll_s": 60})
    _groups(run, 0, "sg-i0-1", 1)
    assert run.wait_first_group() is None  # island 0 has a group: the fleet's trainers start
    assert [c[-1] for c in _stops(run)] == [run.pools[2].config]  # island 1's pool only
    trips = [e for e in _events(run) if e.get("name") == "run.first_group"]
    assert len(trips) == 1 and trips[0]["scope"] == {"island": "1", "island_name": "west"}
    assert trips[0]["stop_reason"] == "breaker:run.first_group"
    assert run.fleet_rt().stops().stop_reason(1) == "breaker:run.first_group"
    assert run.fleet_rt().stops().stop_reason(0) is None
    assert run.state["fleet_stops"]["islands"][1]["stop_reason"] == "breaker:run.first_group"
    assert run.state["fleet_island_stops"]["1"]["pools"] == ["i1-sglang"]
    assert current_stop_reason() is None  # an island's trip is not the run up's stop reason
    assert any(line.startswith("CRITICAL fleet_island_stop: island 1 (west): run.first_group") for line in _out(capsys))


def test_an_island_whose_pools_all_failed_stops_without_waiting_for_the_timeout(fleet_run, capsys):
    """Island 1's only pool failed for good (deterministic sampler start failures): it is
    stopped at the next poll, not at run.first_group's timeout; island 0 waits on."""
    run = fleet_run(first_group={"timeout_s": 3600, "poll_s": 60})
    _groups(run, 0, "sg-i0-1", 1)
    doc = {"members": [], "failed": "2 sampler(s) in a row failed their start checks: SamplerLoadFatal"}
    (run.nc_dir / f"pool-{run.pools[2].load()['shard_base']}.json").write_text(json.dumps(doc))
    start = run.clock.t
    assert run.wait_first_group() is None
    assert run.clock.t - start <= 60  # one poll, not the hour
    assert run.fleet_rt().stops().stop_reason(1) == "breaker:run.first_group"
    assert run.fleet_rt().stops().stop_reason(0) is None
    assert [c[-1] for c in _stops(run)] == [run.pools[2].config]
    out = _out(capsys)
    assert any(line.startswith("CRITICAL fleet_island_pools_failed: island 1 (west)") for line in out)


def test_an_island_with_one_pool_not_failed_is_not_stopped(fleet_run):
    run = fleet_run()
    doc = {"members": [], "failed": "SamplerLoadFatal"}
    (run.nc_dir / f"pool-{run.pools[0].load()['shard_base']}.json").write_text(json.dumps(doc))
    run.fleet_rt().pools_failed_check()  # island 0 has two pools, one failed: it runs on
    assert run.fleet_rt().active() == [0, 1] and not _stops(run)


def test_no_island_with_a_group_ends_the_wait_as_before(fleet_run):
    run = fleet_run(first_group={"timeout_s": 120, "poll_s": 60})
    assert run.wait_first_group() == "first group timed out"
    assert run.fleet_all_stopped() == "breaker:run.first_group"
    assert len(_stops(run)) == 3  # both islands' pools


def test_a_restarted_run_up_keeps_the_islands_an_earlier_trip_stopped(fleet_run):
    run = fleet_run(first_group={"timeout_s": 120, "poll_s": 60})
    _groups(run, 0, "sg-i0-0", 1)
    run.wait_first_group()
    again = up.Run(run.cfg)
    assert again.fleet_rt().stops().stop_reason(1) == "breaker:run.first_group"
    assert again.fleet_rt().active() == [0]


def _trainer_exit(run):
    """The launcher exited at once: breach() records run.trainer_exit for every island."""
    run.state["procs"] = {"trainer": {"pid": 1, "log": "/nonexistent", "offset": 0}}
    return run.breach()


def test_a_restart_after_a_trainer_exit_does_not_stop_every_island(fleet_run, monkeypatch):
    """The previous launcher exited at once (run.trainer_exit, fleet-wide, recorded on
    every island). The next run up of the same run starts a new trainer: it must not take
    the old stop for its own and STOP the new launch, and it drives the pools again."""
    run = fleet_run()
    monkeypatch.setattr(up, "_alive", lambda pid: False)
    monkeypatch.setattr(up, "_worker_alive", lambda name: False)
    assert _trainer_exit(run) == "trainer: launcher exited without a result"
    assert [r["stop_reason"] for r in run.state["fleet_stops"]["islands"]] == ["breaker:run.trainer_exit"] * 2
    assert run.fleet_all_stopped() == "breaker:run.trainer_exit"
    # the restarted run up
    again = up.Run(run.cfg)
    again._cmd = lambda argv, **kw: 0
    assert again.fleet_all_stopped() is None and again.fleet_rt().active() == [0, 1]
    assert [again.fleet_rt().pool_restart_refusal(r.name) for r in again.pools] == [None, None, None]
    stopped = types.SimpleNamespace(stopped="process exit", finished=None, manual_released={}, budget=None,
                                    live=lambda: [], _event=lambda *a, **k: None)
    again._restart_stopped_pool("i1-sglang", stopped)
    assert stopped.stopped is None  # driven again
    monkeypatch.setattr(up.Run, "_spawn", lambda self, name, argv: 4242)
    again.trainer()
    assert [r["stop_reason"] for r in again.state["fleet_stops"]["islands"]] == [None, None]
    assert again.fleet_all_stopped() is None


def test_a_restart_replays_only_the_islands_own_trips(fleet_run, monkeypatch, capsys):
    run = fleet_run()
    run.fleet_rt().trip_island(1, "run.starvation", value=7200, limit=3600, why="no group")
    monkeypatch.setattr(up, "_alive", lambda pid: False)
    monkeypatch.setattr(up, "_worker_alive", lambda name: False)
    _trainer_exit(run)  # then the launch died: every island recorded
    assert run.fleet_all_stopped() is not None
    again = up.Run(run.cfg)
    again._cmd = lambda argv, **kw: 0
    rt = again.fleet_rt()
    assert rt.island_stopped(1) == "breaker:run.starvation" and rt.island_stopped(0) is None
    assert again.fleet_all_stopped() is None
    # island 1's pool stays stopped; island 0's are driven again
    stopped = types.SimpleNamespace(stopped="breaker", finished=None, manual_released={}, budget=None,
                                    live=lambda: [], _event=lambda *a, **k: None)
    again._restart_stopped_pool("i1-sglang", stopped)
    assert stopped.stopped == "breaker"
    assert "island 1 (west) stays stopped (breaker:run.starvation" in _out(capsys)[-1]
    again._restart_stopped_pool("i0-vllm", stopped)
    assert stopped.stopped is None
    # subprocess pools: island 1's loop is not spawned
    monkeypatch.setattr("yeto.launch.nc.pool_run.pool_process", lambda cfg: {"alive": False})
    spawned = []
    monkeypatch.setattr(up.Run, "_spawn", lambda self, name, argv: spawned.append(argv[argv.index("--config") + 1]))
    monkeypatch.setattr(up.Run, "_restart_stopped_pool_states", lambda self, refs: None)
    again.pool()
    assert spawned == [again.pools[0].config, again.pools[1].config]


def test_a_run_up_whose_islands_all_stay_stopped_is_refused(fleet_run):
    run = fleet_run()
    for k in (0, 1):
        run.fleet_rt().trip_island(k, "run.starvation", value=1, limit=1, why="x")
    again = up.Run(run.cfg)
    with pytest.raises(up.RunUpRefused, match="every island of the fleet stays stopped"):
        again.pool()


# -- starvation and release stall per island (2.6, 3.5 wiring) --------------------------------

def test_a_starving_island_stops_alone_and_the_fleet_goes_on(fleet_run, capsys):
    run = fleet_run(breakers={"run": {"starvation": {"alert_s": 1800, "stop_s": 3600, "unhealthy_s": 600,
                                                     "check_s": 60}}})
    run.state["procs"] = {"trainer": {"pid": 1, "log": "/nonexistent"}}
    _pool_state(run, "vl-i0", members=[{"ticket": "a", "state": "ready"}])
    _pool_state(run, "sg-i0", members=[{"ticket": "b", "state": "ready"}])
    _pool_state(run, "sg-i1", members=[])  # island 1: no sampler at all
    n = 0
    for _ in range(80):
        n += 1
        _groups(run, 0, "vl-i0-0", 1, start=n)  # island 0 keeps writing
        assert run.starvation_check(run.clock.t) is None
        run.clock.t += 60
    rt = run.fleet_rt()
    assert rt.stops().stop_reason(1) == "breaker:run.starvation" and rt.stops().stop_reason(0) is None
    assert run.fleet_all_stopped() is None
    assert [c[-1] for c in _stops(run)] == [run.pools[2].config]  # island 1's pool only
    out = _out(capsys)
    assert any(line.startswith("CRITICAL trainer_starvation_alert: island 1 (west):") for line in out)
    assert not any("island 0 (east)" in line and "starvation" in line for line in out)
    warns = [e for e in _events(run) if e["name"] == "run.starvation" and e["state"] == "warn"]
    assert [e["scope"]["island"] for e in warns] == ["1"]


def test_every_island_stopped_ends_the_launch(fleet_run, monkeypatch):
    run = fleet_run()
    rt = run.fleet_rt()
    for k in (0, 1):
        rt.trip_island(k, "run.starvation", value=7200, limit=3600, why="no group")
    assert run.fleet_all_stopped() == "breaker:run.starvation"
    flagged = []
    monkeypatch.setattr(run, "flag_stop", lambda name, key, event, why, **kw: flagged.append((name, key, event, why)))
    run.fleet_stop(run.fleet_all_stopped())
    assert flagged == [("run.starvation", "fleet_stop", "fleet_all_islands_stopped",
                        "every island stopped (island 0 (east): breaker:run.starvation, island 1 (west): "
                        "breaker:run.starvation)")]


def test_a_release_stall_is_judged_per_island(fleet_run, capsys):
    run = fleet_run(breakers={"run": {"release_stall": {"limit_s": 1800, "check_s": 60, "action": "stop"}}})
    run.state["procs"] = {"trainer": {"pid": 1, "started": "x"}}
    _store(run, 0).write("policy-releases/LATEST.json", json.dumps({"seq": 0, "path": "r0-v0"}).encode())
    _store(run, 1).write("policy-releases/LATEST.json", json.dumps({"seq": 0, "path": "r0-v0"}).encode())
    for i in range(1, 60):
        _store(run, 0).write("policy-releases/LATEST.json", json.dumps({"seq": i, "path": f"r{i}-v{i}"}).encode())
        assert run.release_stall_check(run.clock.t) is None
        run.clock.t += 60
    rt = run.fleet_rt()
    assert rt.stops().stop_reason(1) == "breaker:run.release_stall" and rt.stops().stop_reason(0) is None
    assert any(line.startswith("CRITICAL trainer_release_stall_alert: island 1 (west):") for line in _out(capsys))
    assert not run.latest_release()[0]  # the run store's root holds no release


# -- the data end per island (3.3) -------------------------------------------------------------

def test_one_island_running_out_of_data_first(fleet_run, capsys):
    from yeto.rl.engine.sample_buffer import FileSampleBuffer

    run = fleet_run()
    _ledger(run, slots=6, trained=range(5), running=[(5, "sg-i1-0")])  # island 1 still holds slot 5
    _groups(run, 0, "vl-i0-0", 3, end=True)
    _groups(run, 1, "sg-i1-0", 2)
    for base in ("vl-i0", "sg-i0"):
        _pool_state(run, base, finished=True, members=[{"ticket": "t", "state": "gone"}])
    _pool_state(run, "sg-i1", members=[{"ticket": "u", "state": "ready"}])
    assert not run.seal_data_end()
    rt = run.fleet_rt()
    assert rt.ended(0) and not rt.ended(1) and "data_ended" not in run.state
    assert sorted(run.state["fleet_data_ended"]["0"]["sealed"]) == ["sg-i0-0", "sg-i0-1", "vl-i0-1", "vl-i0-2"]
    trainer0 = FileSampleBuffer(_store(run, 0), batch_size=1, merge_shards=True,
                                expected_shards=run.fleet_plan().islands[0].buffer_shards())
    trainer1 = FileSampleBuffer(_store(run, 1), batch_size=1, merge_shards=True,
                                expected_shards=run.fleet_plan().islands[1].buffer_shards())
    trainer0.refresh()
    trainer1.refresh()
    assert trainer0.data_ended and len(trainer0) == 3
    assert not trainer1.data_ended  # island 1 goes on
    assert rt.active() == [1]
    assert any(line.startswith("data end: island 0 (east): every pool of it finished") for line in _out(capsys))
    # island 1's pool finishes its last slot: the fleet's data ended
    _ledger(run, slots=6, trained=range(6))
    _pool_state(run, "sg-i1", finished=True, members=[{"ticket": "u", "state": "gone"}])
    assert run.seal_data_end()
    trainer1.refresh()
    assert trainer1.data_ended and run.state["data_ended"]["islands"] == 2
    assert any(line.startswith("data end: every island's data ended") for line in _out(capsys))


def test_an_island_holding_a_slot_of_the_shared_ledger_is_not_ended(fleet_run, capsys):
    run = fleet_run()
    _ledger(run, slots=3, trained=range(2), running=[(2, "sg-i0-1")])  # island 0's own sampler holds it
    for base in ("vl-i0", "sg-i0"):
        _pool_state(run, base, finished=True)
    _pool_state(run, "sg-i1", members=[{"ticket": "u", "state": "ready"}])
    assert not run.seal_data_end() and not run.fleet_rt().ended(0)
    assert any("CRITICAL data_end_incomplete: island 0 (east)" in line for line in _out(capsys))
    _ledger(run, slots=4, trained=range(2))  # queued / unclaimed slots: nothing is settled for anyone
    assert not run.fleet_rt().settled(0)


def test_island_ledgers_settle_each_island_alone(fleet_run, files):  # noqa: F811
    from yeto.rl.engine import store_dispense as sd

    cfg = _cfg(files)
    cfg["fleet"]["dispense"] = "island"
    run = fleet_run(cfg)
    assert [run.dispense_ledger(i)[0] for i in range(3)] == [f"{STORE}/trainer0"] * 2 + [f"{STORE}/trainer1"]
    # one ledger per island (dispense: island): island 0's settled, island 1's not
    for k, (slots, done) in enumerate(((2, 2), (2, 1))):
        ledger = sd.ledger_objects(_store(run, k))
        ledger.write("task-dispense/plan.json", json.dumps({"slots": slots, "rows": slots}).encode())
        for p in range(done):
            ledger.write(f"task-dispense/done/{sd._pkey(p)}.trained", b"{}")
    assert run.fleet_rt().settled(0) and not run.fleet_rt().settled(1)


def test_an_island_with_a_miles_sampler_seals_only_its_pools(fleet_run, files, capsys):  # noqa: F811
    from yeto.rl.engine.sample_buffer import FileSampleBuffer

    cfg = _cfg(files)
    cfg["islands"][1]["samplers"].insert(0, {"kind": "miles", "name": "miles", "gpu": "modal:1x1xl40s",
                                             "usd_per_h": 1.5})
    # a Miles sampler claiming from the pools' store ledger reads --data as their local prompt file
    (files / "p.jsonl").write_text('{"q": "1 + 1"}\n')
    argv = cfg["fleet"]["trainer_argv"]
    argv[argv.index("--data") + 1] = str(files / "p.jsonl")
    run = fleet_run(cfg)
    west = run.fleet_plan().islands[1]
    (miles,) = west.miles_samplers
    assert west.buffer_shards() == [miles.shard, "sg-i1-0", "sg-i1-1"]
    _ledger(run, slots=2, trained=range(2))
    _pool_state(run, "sg-i1", finished=True)
    _groups(run, 1, miles.shard, 1)  # the Miles sampler island still writes
    assert not run.seal_data_end()
    assert run.state["fleet_pools_ended"]["1"]["sealed"] == ["sg-i1-0", "sg-i1-1"]
    assert not run.fleet_rt().ended(1) and 1 in run.fleet_rt().active()
    reader = FileSampleBuffer(_store(run, 1), batch_size=1, merge_shards=True, expected_shards=west.buffer_shards())
    reader.refresh()
    assert not reader.data_ended and len(reader) == 1  # the Miles shard goes on
    assert any("keep feeding its trainer" in line for line in _out(capsys))
    assert "sg-i1-0" in run.data_end_shards() and miles.shard not in run.data_end_shards()
    assert not run.seal_data_end()  # sealed once: nothing logged or written again
    assert not any(line.startswith("data end:") for line in _out(capsys))
    # a trip of that island writes its island STOP (the launch releases its trainer, which its
    # Miles sampler follows) and stops its pools
    run.fleet_rt().trip_island(1, "run.starvation", value=1, limit=1, why="x")
    assert any("Miles sampler island(s) i1-miles follow its trainer" in line for line in _out(capsys))
    assert run._objects().read("fleet/trainers/1/STOP") is not None
    assert run._objects().read("fleet/trainers/0/STOP") is None


def test_the_data_end_shards_are_every_islands(fleet_run):
    run = fleet_run()
    assert run.data_end_shards() == ["vl-i0-0", "vl-i0-1", "vl-i0-2", "sg-i0-0", "sg-i0-1", "sg-i1-0", "sg-i1-1"]
    _pool_state(run, "vl-i0", finished=True)
    _pool_state(run, "sg-i0", finished=True)
    assert not run.pools_data_ended()  # island 1's pool has no state
    _pool_state(run, "sg-i1", finished=True)
    assert run.pools_data_ended()


# -- spend and budget (3.4) --------------------------------------------------------------------

def test_the_fleet_spend_counts_pools_each_islands_trainer_and_the_syncer(fleet_run):
    run = fleet_run(syncer={"usd_per_h": 0.5}, budget={"usd": 1000, "wall_h": 100, "nc_usd_per_h": 0})
    now = run.clock.t
    run.state.update({"run_t0": now - 7200, "trainer_t0": now - 3600,
                      "ups": [{"pid": 1, "start": now - 7200, "seen": now, "end": None}]})
    _pool_state(run, "vl-i0", members=[{"state": "ready", "granted": now - 7200}])   # 2 h x $4
    _pool_state(run, "sg-i0", members=[{"state": "ready", "granted": now - 3600}])   # 1 h x $2
    _pool_state(run, "sg-i1", members=[{"state": "gone", "granted": now - 7200, "charged_to": now - 5400}])  # 0.5 h x $2
    spend = run.fleet_rt().spend()
    assert spend.pools_usd == pytest.approx(8 + 2 + 1)
    assert spend.islands_usd == pytest.approx((8.0, 8.0))  # one launch: each island's trainer 1 h
    assert spend.syncer_usd == pytest.approx(0.5)
    assert run.spend_usd() == pytest.approx(27.5)
    assert run.status()["fleet"]["spend"] == {"usd": 27.5, "pools_usd": 11.0, "islands_usd": [8.0, 8.0],
                                              "syncer_usd": 0.5}


def test_a_pool_the_desired_state_removed_still_counts_in_the_fleet_spend(fleet_run):
    """The reconciler's removal hook drops the pool from the ones run up drives, but the hours
    its machines billed (and a member left billed: to now) stay in run.budget, across ups;
    a pool scaled to 0 keeps its released members' hours too."""
    run = fleet_run(syncer={"usd_per_h": 0.5}, budget={"usd": 1000, "wall_h": 100, "nc_usd_per_h": 0})
    now = run.clock.t
    run.state.update({"run_t0": now - 7200, "trainer_t0": now - 3600,
                      "ups": [{"pid": 1, "start": now - 7200, "seen": now, "end": None}]})
    _pool_state(run, "vl-i0", members=[{"state": "gone", "granted": now - 7200, "charged_to": now - 3600}])  # scaled to 0: 1 h x $4
    _pool_state(run, "sg-i0", members=[{"state": "ready", "granted": now - 3600}])   # 1 h x $2
    _pool_state(run, "sg-i1", members=[{"state": "gone", "granted": now - 7200, "charged_to": now - 5400},
                                       {"state": "ready", "granted": now - 1800}])  # 0.5 h + 0.5 h left billed, x $2
    before = run.fleet_rt().spend().pools_usd
    assert before == pytest.approx(4 + 2 + 2)
    run.retire_pool("i1-sglang")
    assert [r.name for r in run.pools] == ["i0-vllm", "i0-sglang"]
    assert run.fleet_rt().spend().pools_usd == pytest.approx(before)
    run.clock.t += 1800  # its member left billed keeps billing; the scaled-to-0 pool does not
    assert run.fleet_rt().spend().pools_usd == pytest.approx(before + 0.5 * 2 + 0.5 * 2)
    again = up.Run(copy.deepcopy(run.cfg))  # the next up: from the state file, its pools from the desired state
    again.pools = [r for r in again.pools if r.name != "i1-sglang"]
    assert [r.name for r, _at in again.retired_pools()] == ["i1-sglang"]
    assert again.retired_pool_spend(run.clock.t) == [pytest.approx((1.5, 2.0))]


def test_a_removed_pool_added_again_or_sharing_a_state_file_is_counted_once(fleet_run):
    run = fleet_run(syncer={"usd_per_h": 0.5}, budget={"usd": 1000, "wall_h": 100, "nc_usd_per_h": 0})
    now = run.clock.t
    run.state.update({"run_t0": now - 3600, "ups": [{"pid": 1, "start": now - 3600, "seen": now, "end": None}]})
    for base in ("vl-i0", "sg-i0", "sg-i1"):
        _pool_state(run, base, members=[{"state": "ready", "granted": now - 3600}])
    pools = list(run.pools)
    run.retire_pool("i1-sglang")
    run.retire_pool("i1-sglang")  # a second removal of a pool already gone: no second row
    assert run.fleet_rt().spend().pools_usd == pytest.approx(4 + 2 + 2)
    run.pools = pools  # added again under its name: the current pool counts it
    assert run.retired_pools() == [] and run.fleet_rt().spend().pools_usd == pytest.approx(4 + 2 + 2)
    run.retire_pool("i1-sglang")
    renamed = PoolRef("i1-sglang-b", pools[2].config, usd_per_h=pools[2].usd_per_h)
    run.pools = [*run.pools, renamed]  # a new name on the removed pool's state file (shard base)
    assert run.retired_pools() == [] and run.fleet_rt().spend().pools_usd == pytest.approx(4 + 2 + 2)


def test_a_removed_pool_without_a_readable_state_bills_its_estimate_to_its_removal(fleet_run):
    run = fleet_run(syncer={"usd_per_h": 0.5}, budget={"usd": 1000, "wall_h": 100, "nc_usd_per_h": 0})
    now = run.clock.t
    run.state.update({"run_t0": now - 3600, "ups": [{"pid": 1, "start": now - 3600, "seen": now, "end": None}]})
    run.retire_pool("i1-sglang")  # no pool state: its target (1) for the up time until its removal
    run.clock.t += 3600
    run.state["ups"][0]["seen"] = run.clock.t
    ((hours, usd),) = run.retired_pool_spend()
    assert hours == pytest.approx(1.0) and usd == pytest.approx(2.0)


def _one_hour_each(run):
    """Every pool of the fixture with one member ready for 1 h: pools 4 + 2 + 2 = 8 USD."""
    now = run.clock.t
    run.state.update({"run_t0": now - 3600, "ups": [{"pid": 1, "start": now - 3600, "seen": now, "end": None}]})
    for base in ("vl-i0", "sg-i0", "sg-i1"):
        _pool_state(run, base, members=[{"state": "ready", "granted": now - 3600}])


def test_a_pool_removed_re_added_under_a_new_name_and_removed_again_is_counted_once(fleet_run):
    """REV2 M1: both removals read the same state file (one shard base): one row counts it."""
    run = fleet_run(syncer={"usd_per_h": 0.5}, budget={"usd": 1000, "wall_h": 100, "nc_usd_per_h": 0})
    _one_hour_each(run)
    sg1 = run.pools[2]
    run.retire_pool("i1-sglang")
    run.pools = [*run.pools, PoolRef("i1-sglang-b", sg1.config, usd_per_h=sg1.usd_per_h)]
    run.retire_pool("i1-sglang-b")
    assert [r.name for r, _at in run.retired_pools()] == ["i1-sglang-b"]  # the last removal of shard base sg-i1
    assert run.fleet_rt().spend().pools_usd == pytest.approx(4 + 2 + 2)
    again = up.Run(copy.deepcopy(run.cfg))  # the next up reads the same rows from the state file
    again.pools = list(run.pools)
    assert again.fleet_rt().spend().pools_usd == pytest.approx(4 + 2 + 2)


def test_a_pool_re_added_under_its_name_on_a_new_shard_base_keeps_the_old_pools_hours(fleet_run):
    """REV2 M2: the reconfigure refusal tells the operator to remove the pool and add it again
    for a new shard base; resolve then rewrites ``pools/<name>.json`` with the new one. The
    removed pool is its frozen shard base: its billed hours still count, the new pool's too."""
    run = fleet_run(syncer={"usd_per_h": 0.5}, budget={"usd": 1000, "wall_h": 100, "nc_usd_per_h": 0})
    _one_hour_each(run)
    sg1 = run.pools[2]
    run.retire_pool("i1-sglang")
    assert run.state["retired_pools"][-1]["shard_base"] == "sg-i1"
    cfg = sg1.load()
    with open(sg1.config, "w") as fh:  # what resolve writes for the pool added again under its name
        json.dump(dict(cfg, shard_base="sg-i1b"), fh)
    run.pools = [*run.pools, PoolRef("i1-sglang", sg1.config, usd_per_h=sg1.usd_per_h)]
    _pool_state(run, "sg-i1b", members=[{"state": "ready", "granted": run.clock.t - 1800}])  # 0.5 h x $2
    assert [(r.name, r.shard_base) for r, _at in run.retired_pools()] == [("i1-sglang", "sg-i1")]
    assert run.fleet_rt().spend().pools_usd == pytest.approx(4 + 2 + 2 + 1)
    run.retire_pool("i1-sglang")  # the new one removed too: both shard bases count
    assert sorted(r.shard_base for r, _at in run.retired_pools()) == ["sg-i1", "sg-i1b"]
    assert run.fleet_rt().spend().pools_usd == pytest.approx(4 + 2 + 2 + 1)


def test_a_removed_pool_without_a_readable_config_is_skipped_while_the_same_pool_runs(fleet_run):
    """A row whose config was unreadable at its removal has no shard base: it is the current
    pool of the same name and config file (counted there), else it counts on its own."""
    run = fleet_run(syncer={"usd_per_h": 0.5}, budget={"usd": 1000, "wall_h": 100, "nc_usd_per_h": 0})
    _one_hour_each(run)
    pools = list(run.pools)
    run.state["retired_pools"] = [{"name": "i1-sglang", "config": pools[2].config, "usd_per_h": 2.0,
                                   "removed_at": "2026-01-01T00:00:00Z"}]  # a row of the first version
    assert run.retired_pools() == []  # its config file still reads: shard base sg-i1, a current pool's
    import os  # noqa: PLC0415

    os.replace(pools[2].config, pools[2].config + ".moved")  # unreadable now, for the row and the pool
    assert run.retired_pools() == []  # no shard base: the current pool of that name and file is it
    run.state["retired_pools"][0]["config"] = str(run.dir / "gone.json")
    assert [r.name for r, _at in run.retired_pools()] == ["i1-sglang"]  # another file: counted on its own


def test_the_single_trainer_spend_counts_a_removed_pool(fleet_run):
    """The spend_usd of a run without a fleet plan (a control-plane store, one trainer) has
    the removed pools in it too, clamped as the fleet's spend clamps them."""
    run = fleet_run(syncer={"usd_per_h": 0.5}, budget={"usd": 1000, "wall_h": 100, "nc_usd_per_h": 0})
    _one_hour_each(run)
    run.fleet_plan = lambda: None
    before = run.spend_usd()
    assert before == pytest.approx(4 + 2 + 2)
    run.retire_pool("i1-sglang")
    assert [r.name for r in run.pools] == ["i0-vllm", "i0-sglang"] and run.spend_usd() == pytest.approx(before)
    run.retired_pool_spend = lambda now=None: [(1.0, float("nan")), (1.0, -1000.0), (float("inf"), 2.0), (1.0, 2.0)]
    assert run.spend_usd() == pytest.approx(4 + 2 + 2)  # fleet_spend's clamp: no NaN, nothing negative


@pytest.mark.parametrize("value", [5, 3.5, True, "x", {"name": "i1-sglang"}])
def test_a_corrupt_retired_pools_value_never_raises_out_of_the_breaker(fleet_run, capsys, value):
    """REV2 M3: a retired_pools that is not a list is skipped (one WARNING per up); the
    breaker and the heartbeat run; retire_pool keeps the old value aside and starts a list."""
    run = fleet_run(syncer={"usd_per_h": 0.5}, budget={"usd": 1000, "wall_h": 100, "nc_usd_per_h": 0})
    _one_hour_each(run)
    run.state["retired_pools"] = value
    assert run.retired_pools() == [] and run.retired_pools() == []
    assert run.fleet_rt().spend().pools_usd == pytest.approx(4 + 2 + 2)
    assert run.breach(trainer=False) is None
    run.up_heartbeat()
    run.fleet_plan = lambda: None
    assert run.spend_usd() == pytest.approx(4 + 2 + 2)
    assert sum("WARNING: the state's retired_pools is a" in line for line in _out(capsys)) == 1
    run.fleet_plan = up.Run.fleet_plan.__get__(run)
    run.retire_pool("i1-sglang")
    assert run.state["retired_pools_unreadable"] == value
    assert [r["name"] for r in run.state["retired_pools"]] == ["i1-sglang"]
    assert [r.name for r in run.pools] == ["i0-vllm", "i0-sglang"]
    assert run.fleet_rt().spend().pools_usd == pytest.approx(4 + 2 + 2)
    on_disk = json.loads(run.state_path.read_text())
    assert on_disk["retired_pools_unreadable"] == value and len(on_disk["retired_pools"]) == 1


def test_a_retired_pools_row_that_is_not_a_pool_is_skipped_with_one_warning(fleet_run, capsys):
    run = fleet_run(syncer={"usd_per_h": 0.5}, budget={"usd": 1000, "wall_h": 100, "nc_usd_per_h": 0})
    _one_hour_each(run)
    run.retire_pool("i1-sglang")
    run.state["retired_pools"] = [7, None, "x", {"name": ""}, {"config": "c"}, *run.state["retired_pools"]]
    assert [r.name for r, _at in run.retired_pools()] == ["i1-sglang"]
    assert run.fleet_rt().spend().pools_usd == pytest.approx(4 + 2 + 2)
    assert run.breach(trainer=False) is None
    assert sum("retired_pools row of the state is not a removed pool" in line for line in _out(capsys)) == 1


@pytest.mark.parametrize("price", ["abc", [2.0], float("nan"), float("inf"), -1000.0, True])
def test_a_removed_pools_bad_price_neither_poisons_nor_lowers_the_spend(fleet_run, price):
    """REV2 M3: a row's usd_per_h that is not a finite, non-negative number is not used: with
    a pool state the pool is billed from it at its config's price (no NaN, nothing negative),
    in the fleet spend and the single-trainer one alike; the breaker still trips."""
    import math  # noqa: PLC0415

    run = fleet_run(syncer={"usd_per_h": 0.5}, budget={"usd": 1000, "wall_h": 100, "nc_usd_per_h": 0})
    _one_hour_each(run)
    sg1 = run.pools[2]
    config_rate = run.node_usd_per_h(PoolRef(sg1.name, sg1.config))  # its price without the override
    assert math.isfinite(config_rate) and config_rate > 0
    run.retire_pool("i1-sglang")
    run.state["retired_pools"][-1]["usd_per_h"] = price
    fleet = run.fleet_rt().spend().pools_usd
    assert math.isfinite(fleet) and fleet == pytest.approx(4 + 2 + config_rate)
    run.fleet_plan = lambda: None
    single = run.spend_usd()
    assert math.isfinite(single) and single == pytest.approx(4 + 2 + config_rate)
    run.cfg.setdefault("budget", {})["usd"] = 5  # the breaker still sees the spend
    assert run.breach(trainer=False) is not None


@pytest.mark.parametrize("price", [float("nan"), -1000.0, "abc"])
def test_a_removed_pool_without_a_state_or_a_price_is_priced_from_its_config_or_skipped(fleet_run, capsys, price):
    """No pool state: a bad usd_per_h is priced from the frozen config as a pool without
    one; with neither a config nor a price the row is skipped with one WARNING (no NaN)."""
    import math  # noqa: PLC0415

    run = fleet_run(syncer={"usd_per_h": 0.5}, budget={"usd": 1000, "wall_h": 100, "nc_usd_per_h": 0})
    now = run.clock.t
    run.state.update({"run_t0": now - 3600, "ups": [{"pid": 1, "start": now - 3600, "seen": now, "end": None}]})
    sg1 = run.pools[2]
    config_rate = run.node_usd_per_h(PoolRef(sg1.name, sg1.config))
    run.retire_pool("i1-sglang")
    run.state["retired_pools"][-1]["usd_per_h"] = price
    ((hours, usd),) = run.retired_pool_spend()
    assert hours == pytest.approx(1.0) and usd == pytest.approx(config_rate)
    row = run.state["retired_pools"][-1]
    row["pool"], row["config"] = None, str(run.dir / "missing.json")  # nothing to price it by
    run.fleet_plan = lambda: None
    for _ in range(2):
        assert run.retired_pool_spend() == []
        assert math.isfinite(run.spend_usd())
    assert sum("is not a price and its config is unreadable" in line for line in _out(capsys)) == 1


def test_the_budget_stops_the_whole_fleet(fleet_run):
    run = fleet_run(syncer={"usd_per_h": 1.0}, budget={"usd": 20, "wall_h": 100, "nc_usd_per_h": 0})
    now = run.clock.t
    run.state.update({"t0": now - 3600, "run_t0": now - 3600, "trainer_t0": now - 3600,
                      "ups": [{"pid": 1, "start": now - 3600, "seen": now, "end": None}]})
    for base in ("vl-i0", "sg-i0", "sg-i1"):
        _pool_state(run, base, members=[{"state": "ready", "granted": now - 3600}])
    why = run.breach(trainer=False)
    assert why == "budget $25.00"  # pools 8 + trainers 16 + syncer 1
    assert run.state["breaker"]["stop_reason"] == "breaker:run.budget"
    rt = run.fleet_rt()
    assert rt.stops().fleet_stop_reason == "breaker:run.budget"
    assert [rt.stops().stop_reason(k) for k in (0, 1)] == ["breaker:run.budget"] * 2
    (event,) = [e for e in _events(run) if e["name"] == "run.budget"]
    assert event["stop_reason"] == "breaker:run.budget" and event["value"] == 25.0 and event["limit"] == 20
    assert '"islands_usd": [8.0, 8.0]' in event["detail"] and '"syncer_usd": 1.0' in event["detail"]
    assert run.limit_breach(why)  # on_breach: the launch (every island and the syncer) stops


# -- breakers.pools under the compiled names (3.4) ---------------------------------------------

def test_breakers_pools_take_the_compiled_pool_names(fleet_run):
    run = fleet_run(breakers={"pools": {"i1-sglang": {"engine_stall": {"limit_s": 1200}}}})
    assert run.fleet_preflight() is None
    # the override reaches island 1's copy of the pool only (its merged pool config)
    assert run.pools[2].config.endswith("pools/i1-sglang.json")
    assert json.dumps(run.pools[2].load()).count("1200") == 1 and "1200" not in json.dumps(run.pools[1].load())
    run = fleet_run(breakers={"pools": {"sglang": {"engine_stall": {"limit_s": 1200}}}})
    problem = run.fleet_preflight()
    assert problem.startswith("breakers.pools.sglang: no pool of the fleet is named 'sglang'; a fleet's pools run as "
                              "i<k>-<name> (this one as i0-sglang / i1-sglang)")


def test_island_thresholds_come_from_each_islands_resolve(fleet_run):
    run = fleet_run(breakers={"run": {"first_group": {"timeout_s": 900}}})
    rt = run.fleet_rt()
    assert [rt.resolved(k).get("run.first_group.timeout_s") for k in (0, 1)] == [900, 900]


# -- the restart init (2.6) --------------------------------------------------------------------

def test_a_round_cuts_off_restart_names_the_islands_holding_a_release(fleet_run, monkeypatch, capsys):
    from yeto.rl.engine import policy_release

    run = fleet_run()
    run.cfg["trainer"]["argv"] += ["--rl-round-cuts", "off"]
    run.state["steps"] = {"trainer": {"at": "x"}}
    seen = []

    def records(objects):
        seen.append(objects.root.name)
        return [types.SimpleNamespace(derived_from=None, policy_hash="h")] if objects.root.name == "trainer1" else []

    monkeypatch.setattr(policy_release, "records_in_objects", records)
    argv = run.trainer_argv()
    assert "--rl-init-from-release" not in argv and "--rl-ledger-set-aside-before" in argv
    assert seen == ["trainer0", "trainer1"]
    out = _out(capsys)
    assert any(line.startswith("WARNING: trainer restart with --rl-round-cuts off: island 1 (west) hold(s) policy "
                               "releases") for line in out)
    assert run.state["steps"]["trainer_init_from_release"]["islands_with_release"] == ["island 1 (west)"]


# -- status --------------------------------------------------------------------------------------

def test_status_shows_each_island(fleet_run, monkeypatch):
    run = fleet_run()
    monkeypatch.setattr(up.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout="{}", stderr="",
                                                                                     returncode=0))
    _groups(run, 1, "sg-i1-0", 2)
    run.fleet_rt().trip_island(0, "run.starvation", value=1, limit=1, why="x")
    fleet = run.status()["fleet"]
    assert [(i["index"], i["name"], i["buffer_objects"], i["stop_reason"]) for i in fleet["islands"]] == [
        (0, "east", 0, "breaker:run.starvation"), (1, "west", 2, None)]
    assert fleet["stop_reason"] is None


# -- integration: the documented two-island example through run up's drive loop --------------

def _example(tmp_path):
    from tests.test_run_up_fleet import EXAMPLE

    text = EXAMPLE.read_text()
    for placeholder, value in (("<bucket>", "b"), ("<run>", "r"), ("<store.env>", str(tmp_path / "store.env")),
                               ("<sampler-spec.vllm.json>", str(tmp_path / "vllm.json")),
                               ("<sampler-spec.sglang.json>", str(tmp_path / "sglang.json")),
                               ("<sampler-image>", "registry/sampler@sha256:" + "0" * 64),
                               ("<modal-secret>", "store-secret"), ("<volume>", "weights")):
        text = text.replace(placeholder, value)
    cfg = json.loads(text)
    cfg["first_group"] = {"timeout_s": 4800, "poll_s": 60}
    cfg["syncer"] = {"usd_per_h": 0.5}
    return cfg


def test_the_two_island_example_runs_island_by_island_through_the_monitor(fleet_run, tmp_path, monkeypatch, capsys):
    """Two islands' pools write shards and groups under trainer0/ and trainer1/, the
    trainers release there, island 0 runs out of data first, then island 1: run up's
    first-group wait and monitor judge each island in its own sub-directory, and the
    spend counts every pool, both island trainers and the syncer."""
    run = fleet_run(_example(tmp_path))
    plan = run.fleet_plan()
    assert [i.name for i in plan.islands] == ["mixed", "sglang"]
    assert [p.shard_base for i in plan.islands for p in i.pools] == ["r-vllm-i0", "r-sglang-i0", "r-sglang-i1"]
    clock = run.clock
    t_start = clock.t
    for base in ("r-vllm-i0", "r-sglang-i0", "r-sglang-i1"):
        _pool_state(run, base, members=[{"ticket": f"{base}-t", "state": "ready", "granted": t_start}])
    _groups(run, 0, "r-vllm-i0-0", 2)  # island 0 sampled first; island 1's pool is still starting
    alive = {"trainer": True}
    monkeypatch.setattr(up, "_alive", lambda pid: alive["trainer"])
    monkeypatch.setattr(up.Run, "dashboard", lambda self: None)

    def trainer(self):
        self.state["procs"] = {"trainer": {"pid": 4242, "log": str(tmp_path / "trainer.log"), "started": "s"}}
        self.state.setdefault("trainer_t0", clock.t)
        self.mark("trainer")

    monkeypatch.setattr(up.Run, "trainer", trainer)
    monkeypatch.setattr(up.Run, "on_trainer_finished", lambda self: True)
    seen: list[str] = []
    step = {"n": 0}

    def timeline(t):
        step["n"] += 1
        n = step["n"]
        if n == 1:  # first-group wait: island 1's first group
            _groups(run, 1, "r-sglang-i1-0", 1)
        elif n == 2:  # monitor: both islands sample and release
            _groups(run, 0, "r-sglang-i0-0", 2)
            _groups(run, 1, "r-sglang-i1-0", 2, start=1)
            for k in (0, 1):
                _store(run, k).write("policy-releases/LATEST.json", json.dumps({"seq": 1, "path": "r1-v1"}).encode())
            _ledger(run, slots=10, trained=range(6), running=[(6, "r-sglang-i1-0"), (7, "r-sglang-i1-0")])
        elif n == 3:  # island 0 ran out of data: its pools finished; island 1 still holds two slots
            _ledger(run, slots=10, trained=range(8), running=[(8, "r-sglang-i1-0"), (9, "r-sglang-i1-0")])
            _groups(run, 0, "r-vllm-i0-0", 0, end=True)  # its sampler ended on the data end itself
            for base in ("r-vllm-i0", "r-sglang-i0"):
                _pool_state(run, base, finished=True,
                            members=[{"ticket": f"{base}-t", "state": "gone", "granted": t_start, "charged_to": t}])
        elif n == 4:
            seen.append("island0-ended" if run.fleet_rt().ended(0) and not run.fleet_rt().ended(1) else "?")
            _groups(run, 1, "r-sglang-i1-1", 2)
        elif n == 5:  # island 1 finished its slots: the fleet's data ended
            _ledger(run, slots=10, trained=range(10))
            _pool_state(run, "r-sglang-i1", finished=True,
                        members=[{"ticket": "r-sglang-i1-t", "state": "gone", "granted": t_start, "charged_to": t}])
        elif n == 7:  # the syncer's final version: the launch ends SUCCEEDED
            (tmp_path / "trainer.log").write_text("[launcher] run finished: SUCCEEDED (exit code 0)\n")
            alive["trainer"] = False

    clock.hooks.append(timeline)
    assert up._drive(run, types.SimpleNamespace(trainer_now=False, no_monitor=False)) == 0
    out = _out(capsys)
    # the first group, island by island
    assert "first group: waiting for island 1 (sglang) (island 0 (mixed) has a group)" in out
    assert run.state["fleet_first_group"].keys() == {"0", "1"}
    # the data end, island by island: island 0 first, then the fleet
    assert seen == ["island0-ended"]
    ended = run.state["fleet_data_ended"]
    assert sorted(ended["0"]["sealed"]) == sorted(set(plan.islands[0].buffer_shards()) - {"r-vllm-i0-0"})
    assert sorted(ended["1"]["sealed"]) == sorted(plan.islands[1].buffer_shards())
    assert run.state["data_ended"]["islands"] == 2
    lines = [line for line in out if line.startswith("data end:")]
    assert lines[0].startswith("data end: island 0 (mixed)") and lines[1].startswith("data end: island 1 (sglang)")
    assert lines[2].startswith("data end: every island's data ended")
    # no island starved, none stopped, no budget trip
    assert not any("starvation" in line or "fleet_island_stop" in line for line in out)
    assert run.fleet_rt().stops().running() == (0, 1) and _stops(run) == []
    # the spend: pools (node hours x their price) + 2 island trainers x $8/h + the syncer $0.5/h
    spend = run.fleet_rt().spend(clock.t)
    hours = run.trainer_hours(clock.t)
    pools = sum(run.node_hours(i, clock.t) * price for i, price in enumerate((4.0, 2.0, 2.0)))
    assert spend.total_usd == pytest.approx(pools + hours * 16.0 + hours * 0.5)
    assert spend.islands_usd == pytest.approx((hours * 8.0, hours * 8.0)) and hours > 0
    assert run.spend_usd() == pytest.approx(spend.total_usd)


def test_fleet_first_group_ignores_end_only_islands(fleet_run):
    run = fleet_run(first_group={"timeout_s": 120, "poll_s": 60})
    _groups(run, 0, "vl-i0-0", 0, end=True)
    _groups(run, 1, "sg-i1-0", 1)
    assert run.wait_first_group() is None
    assert run.state["steps"]["first_group"]["islands"] == [1]
    assert run.fleet_rt().stops().stop_reason(0) == "breaker:run.first_group"
