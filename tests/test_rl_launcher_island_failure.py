"""launcher.run() terminates, tears everything down and exits 4 when a fixed-roster
RL island fails for good (Modal and sky islands, with and without a syncer)."""

from __future__ import annotations

import types

import pytest

import yeto.launcher as launcher
import yeto.modal_runner as modal_runner
from test_rl_algorithm_provenance import _fake_sky, _launcher_args  # noqa: F401  (fixture)


@pytest.fixture(autouse=True)
def _no_modal_listing(monkeypatch):
    # provider listing after teardown: nothing listed (= stopped) unless a test says so
    monkeypatch.setattr("yeto.launch.modal_islands._list_modal_apps", lambda: [])
    monkeypatch.setattr("yeto.launch.modal_islands.MODAL_STOP_VERIFY_DELAY_S", 0.0)


class Status:
    def __init__(self, text):
        self.text = text

    def is_terminal(self):
        return self.text in ("SUCCEEDED", "FAILED")

    def __str__(self):
        return f"JobStatus.{self.text}"


class Clock:
    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t

    def sleep(self, seconds):
        import time

        time.sleep(0.005)  # let the log-tail threads run (real time passes too)
        self.t += seconds
        if self.t > 36000:  # a hang in fake time: fail instead of looping forever
            raise AssertionError("controller did not terminate")


def _setup(monkeypatch, tmp_path, *, failing, clock, record, succeeding=(), log_lines=()):
    from yeto import runs

    monkeypatch.setattr(runs, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(launcher, "prepare_launch_args", launcher._prepare_rl_args)
    monkeypatch.setattr(launcher, "warn_if_model_wont_fit", lambda *a, **k: None)
    monkeypatch.setattr(launcher, "make_syncer_task", lambda *a, **k: object())
    monkeypatch.setattr(launcher, "_tail", lambda *a, **k: None)
    monkeypatch.setattr(launcher, "_tail_modal", lambda *a, **k: None)
    monkeypatch.setattr(launcher, "FAILED_RUN_DRAIN_S", 0.0, raising=False)
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr("yeto.launch.teardown.terminate_and_verify",
                        lambda sky, name, **k: record.append(("terminate", name)) or True)
    monkeypatch.setattr(modal_runner, "resolve_syncer_for_modal", lambda addr, public: addr)

    class FakeModalOps:
        def __init__(self, app_name):
            self.app_name, self.owner = app_name, {}

        def define(self, cfg):
            pass

        def deploy(self):
            pass

        def spawn(self, cfg):
            call = f"fc-{cfg.learner_id}-{len(self.owner)}"
            self.owner[call] = cfg.learner_id
            record.append(("spawn", cfg.learner_id))
            return call

        def status(self, call_id):
            island = self.owner[call_id]
            return ("FAILED" if island in failing
                    else "SUCCEEDED" if island in succeeding else "RUNNING")

        def cancel(self, call_id):
            record.append(("cancel", call_id))

        def app_status(self):  # provider view after stop (teardown check)
            return None if getattr(self, "_stopped", False) else ("deployed", 1)

        def stop_app(self):
            self._stopped = True
            record.append(("stop_app",))

        def tail_logs(self, call_id, entries=100):
            return list(log_lines) if self.owner.get(call_id) in failing else []

    class FakeSkyOps:  # sky side of RoutingOps (sky islands and the syncer)
        def job_status(self, cluster, job_id):
            if "-l" in cluster:
                island = int(cluster.split("-l")[1].split("-")[0])
                if island in failing:
                    return Status("FAILED")
                if island in succeeding:
                    return Status("SUCCEEDED")
            return Status("RUNNING")

        def job_alive(self, cluster, job_id):
            return False

        def cluster_up(self, cluster):
            return True

        def relaunch(self, task, cluster):
            record.append(("relaunch", cluster))
            return 7

        def down(self, cluster):
            record.append(("down", cluster))

        def rl_strict_failure(self, cluster, job_id):
            return next((line for line in log_lines if "[yeto-" in line), None) if "-l" in cluster else None

        def now(self):
            return clock.now()

        def sleep(self, seconds):
            clock.sleep(seconds)

    monkeypatch.setattr(modal_runner, "ModalOps", FakeModalOps)
    monkeypatch.setattr(launcher, "SkySDKOps", FakeSkyOps)
    import sys

    sky = sys.modules["sky"]
    sky.launch = lambda task, **kw: f"rid-{kw.get('cluster_name')}"
    sky.stream_and_get = lambda rid: (1, types.SimpleNamespace(head_ip="10.0.0.1"))
    # the launcher probes every syncer port before starting islands
    monkeypatch.setattr("yeto.launch.syncer.tcp_probe", lambda host, port, **kw: (True, f"{host}:{port} reachable"))


@pytest.mark.parametrize("provider", ["modal", "sky"])
@pytest.mark.parametrize("syncer", [True, False])
@pytest.mark.parametrize("recover_timeout", [0.0, 600.0])
def test_island_failure_exits_4_and_tears_everything_down(
        monkeypatch, tmp_path, provider, syncer, recover_timeout):
    record, clock = [], Clock()
    _setup(monkeypatch, tmp_path, failing={0}, clock=clock, record=record)
    one = "modal:1xa100" if provider == "modal" else "aws:1xa100@us-east-1"
    gpu = f"{one},{one}" if syncer else one
    extra = ("--controller", "local", "--rl-image", "docker:ghcr.io/x/y@sha256:" + "a" * 64)
    if not syncer:
        extra += ("--rl-single-island-no-sync",)
    args = _launcher_args("ports", extra, gpu=gpu)
    args.keep = False
    args.recover_timeout = recover_timeout
    args.controller_poll = 30.0
    code = launcher.run(args)
    assert code == launcher.ISLAND_FAILED_EXIT == 4
    assert clock.t < 36000
    names = launcher.learner_cluster_names(args.cluster_prefix, launcher.parse_gpu_spec(gpu))
    # the controller downs the failed island itself (Modal: cancels its call;
    # sky: FakeSkyOps.down), the finally block tears down the rest
    if provider == "modal":
        assert [r for r in record if r[0] == "cancel" and r[1].startswith("fc-0-")]
        assert record.count(("stop_app",)) == 1
        if syncer:  # the surviving island is cancelled by the finally block
            assert [r for r in record if r[0] == "cancel" and r[1].startswith("fc-1-")]
    else:
        assert ("down", names[0]) in record  # controller
        assert ("terminate", names[0]) not in record  # not torn down twice
        for name in names[1:]:
            assert ("terminate", name) in record  # finally
    if syncer:
        assert ("terminate", f"{args.cluster_prefix}-syncer") in record
    if recover_timeout > 0:  # bounded relaunches of the failing island
        relaunches = [r for r in record if r[0] in ("relaunch",)] + [
            r for r in record if r == ("spawn", 0)][1:]
        assert 1 <= len(relaunches) <= launcher.FIXED_ROSTER_MAX_RELAUNCHES


@pytest.mark.parametrize("provider", ["modal", "sky"])
def test_error_after_finalized_is_success_no_recovery(monkeypatch, tmp_path, provider):
    """2a 7.6: both islands finalized, then island 1 dies in ray.shutdown (job FAILED)
    and the syncer stops -- a completed run, not an island failure."""
    from yeto.rl import event_echo

    record, clock = [], Clock()
    _setup(monkeypatch, tmp_path, failing={1}, succeeding={0}, clock=clock, record=record)
    fin = {i: event_echo.format_record({"island_id": i, "time_unix": 1.0,
                                        "event": "rl_learner_finalized"}) for i in (0, 1)}

    def feed_all(*args, **kwargs):  # the tail thread delivers each island's finalized record
        collector = args[-1]
        if collector is not None:
            island = 0 if "-l0-" in str(collector.path) else 1
            collector.feed(fin[island])

    monkeypatch.setattr(launcher, "_tail_modal", feed_all)
    monkeypatch.setattr(launcher, "_tail", feed_all)
    one = "modal:1xa100" if provider == "modal" else "aws:1xa100@us-east-1"
    args = _launcher_args("ports", ("--controller", "local", "--rl-image",
                                    "docker:ghcr.io/x/y@sha256:" + "a" * 64), gpu=f"{one},{one}")
    args.keep, args.recover_timeout, args.controller_poll = False, 600.0, 30.0
    args.output = str(tmp_path / "out")
    code = launcher.run(args)
    assert code in (0, 2), code  # 2: Modal artifact not fetchable over ssh
    assert not [r for r in record if r[0] == "relaunch"]
    assert [r for r in record if r[0] == "spawn"] in ([("spawn", 0), ("spawn", 1)], [])


def _rows(app, *rows):
    return [{"app_id": i, "description": app, "state": st, "tasks": str(t),
             "created_at": c} for i, st, t, c in rows]


def _run_one_modal(monkeypatch, tmp_path, listing):
    record, clock = [], Clock()
    _setup(monkeypatch, tmp_path, failing={0}, clock=clock, record=record)
    args = _launcher_args("ports", ("--controller", "local", "--rl-single-island-no-sync",
                                    "--rl-image", "docker:ghcr.io/x/y@sha256:" + "a" * 64),
                          gpu="modal:1xa100")
    args.keep, args.recover_timeout = False, 0.0
    app = modal_runner.modal_app_name(args.cluster_prefix)
    monkeypatch.setattr("yeto.launch.modal_islands._list_modal_apps", lambda: listing(app))
    code = launcher.run(args)
    from yeto import runs

    rec = __import__("json").loads((runs.run_dir(args.cluster_prefix) / "teardown.json").read_text())
    return code, rec


def test_modal_app_still_running_after_stop_warns_and_exits_5(monkeypatch, tmp_path, capsys):
    code, rec = _run_one_modal(monkeypatch, tmp_path, lambda app: _rows(
        app, ("ap-new", "deployed", 1, "2999-01-01T00:00:00+00:00")))
    assert code == launcher.TEARDOWN_UNVERIFIED_EXIT == 5
    assert "not confirmed stopped" in capsys.readouterr().err
    assert rec["confirmed_stopped"] is False and rec["this_run_app_ids"] == ["ap-new"]
    assert len(rec["checks"]) == launcher.MODAL_STOP_VERIFY_ATTEMPTS


def test_modal_app_stopping_for_a_minute_is_confirmed(monkeypatch, tmp_path):
    """Measured over 8 runs: Modal took 17-60 s from the app stop to
    "stopped, 0 tasks" (30 s cancellation grace + 30 s runner shutdown grace); 5 checks
    about 5 s apart reported a stopping app as not stopped and the run exited 5."""
    calls = []

    def listing(app):  # 12 checks (~60 s at 5 s) still stopping, then stopped
        calls.append(1)
        if len(calls) <= 12:
            return _rows(app, ("ap-new", "stopping...", 1, "2999-01-01T00:00:00+00:00"))
        return _rows(app, ("ap-new", "stopped", 0, "2999-01-01T00:00:00+00:00"))

    code, rec = _run_one_modal(monkeypatch, tmp_path, listing)
    assert code == 4 and rec["confirmed_stopped"] is True  # 4: the island failed, not 5
    assert len(rec["checks"]) == 13


def test_modal_stop_check_waits_about_two_minutes():
    # launcher's own bindings: the autouse fixture patches only the module's delay
    wait = (launcher.MODAL_STOP_VERIFY_ATTEMPTS - 1) * launcher.MODAL_STOP_VERIFY_DELAY_S
    assert wait >= 120.0  # twice the slowest observed stop (60 s)


def test_same_name_old_stopped_new_running_is_not_confirmed(monkeypatch, tmp_path):
    code, rec = _run_one_modal(monkeypatch, tmp_path, lambda app: _rows(
        app, ("ap-old", "stopped", 0, "2020-01-01T00:00:00+00:00"),
        ("ap-new", "deployed", 1, "2999-01-01T00:00:00+00:00")))
    assert code == 5 and rec["confirmed_stopped"] is False
    assert rec["this_run_app_ids"] == ["ap-new"]  # only this run's row, by created_at


def test_same_name_rows_all_stopped_is_confirmed(monkeypatch, tmp_path):
    code, rec = _run_one_modal(monkeypatch, tmp_path, lambda app: _rows(
        app, ("ap-old", "stopped", 0, "2020-01-01T00:00:00+00:00"),
        ("ap-new", "stopped", 0, "2999-01-01T00:00:00+00:00")))
    assert code == 4 and rec["confirmed_stopped"] is True  # 4: the island failed


def test_old_same_name_row_still_running_also_blocks(monkeypatch, tmp_path):
    code, rec = _run_one_modal(monkeypatch, tmp_path, lambda app: _rows(
        app, ("ap-old", "deployed", 2, "2020-01-01T00:00:00+00:00"),
        ("ap-new", "stopped", 0, "2999-01-01T00:00:00+00:00")))
    assert code == 5 and rec["confirmed_stopped"] is False


def test_run_manifest_records_image_and_pins(monkeypatch, tmp_path, capsys):
    import json as _json

    import yeto.rl as rl
    from yeto import runs

    record, clock = [], Clock()
    _setup(monkeypatch, tmp_path, failing={0}, clock=clock, record=record)
    # an sm90 card: the default Miles image is refused on an A100 (trainer_image_check)
    args = _launcher_args("ports", ("--controller", "local", "--rl-single-island-no-sync"),
                          gpu="modal:1xh100")
    args.keep, args.recover_timeout = False, 0.0
    launcher.run(args)
    manifest = _json.loads((runs.run_dir(args.cluster_prefix) / "run_manifest.json").read_text())
    assert manifest["rl_image"] == rl.MILES_NEXT_IMAGE  # the ports default, no override
    assert manifest["miles_commit"] == rl.MILES_NEXT_COMMIT
    assert manifest["sglang_commit"] == rl.SGLANG_NEXT_COMMIT
    # dual write (transition: digest = source tree hash)
    from yeto.rl.engine.algorithm import AlgorithmSpec

    assert manifest["code_pack_digest"] == manifest["source_sha256"] == args.source_sha256
    assert manifest["code_pack_mode"] == "source-tree"
    assert manifest["semantic_sha256"] == AlgorithmSpec.from_dict(
        _json.loads(args.rl_algorithm_spec_json)).semantic_sha256()
    out = capsys.readouterr().out
    assert f"image {rl.MILES_NEXT_IMAGE}" in out and rl.MILES_NEXT_COMMIT in out


def test_stalled_run_exits_6_and_tears_down(monkeypatch, tmp_path, capsys):
    """The syncer connection died; islands keep RUNNING with no new event."""
    from yeto.rl import event_echo

    record, clock = [], Clock()
    _setup(monkeypatch, tmp_path, failing=set(), clock=clock, record=record)

    def one_event(*args, **kwargs):  # each island logs one event, then nothing
        collector = args[-1]
        if collector is not None:
            collector.feed(event_echo.format_record(
                {"island_id": 0, "time_unix": 1.0, "event": "rl_engine_selected"}))

    monkeypatch.setattr(launcher, "_tail_modal", one_event)
    args = _launcher_args("ports", ("--controller", "local", "--rl-image",
                                    "docker:ghcr.io/x/y@sha256:" + "a" * 64),
                          gpu="modal:1xa100,modal:1xa100")
    args.keep, args.recover_timeout, args.controller_poll = False, 600.0, 30.0
    args.rl_stall_timeout = 900.0
    assert launcher.run(args) == launcher.RUN_STALLED_EXIT == 6
    assert 900 <= clock.t < 1000  # bounded by the stall timeout, no endless waiting
    assert "run stalled" in capsys.readouterr().err
    assert record.count(("stop_app",)) == 1  # every resource torn down
    assert not [r for r in record if r[0] == "relaunch"]


@pytest.mark.parametrize("lines,said", [
    # Modal re-ran the island in a second container
    (("container ta-A", "container ta-B"), ("Modal container changed", "ta-A -> ta-B")),
    # the function's retries re-ran it in the same container (no resume store: from scratch)
    (("container ta-A attempt a1", "container ta-A attempt b2"), ("same container ta-A", "a1 -> b2")),
])
def test_modal_container_change_exits_7_and_stops_the_app(monkeypatch, tmp_path, capsys, lines, said):
    record, clock = [], Clock()
    _setup(monkeypatch, tmp_path, failing=set(), clock=clock, record=record)

    def moved(*args, **kwargs):
        for line in lines:
            kwargs["guard"].feed("[modal-island 0] rank 0 " + line)

    monkeypatch.setattr(launcher, "_tail_modal", moved)
    args = _launcher_args("ports", ("--controller", "local", "--rl-image",
                                    "docker:ghcr.io/x/y@sha256:" + "a" * 64),
                          gpu="modal:1xa100,modal:1xa100")
    args.keep, args.recover_timeout, args.controller_poll = False, 600.0, 30.0
    args.rl_stall_timeout = 900.0
    assert launcher.run(args) == launcher.CONTAINER_CHANGED_EXIT == 7
    err = capsys.readouterr().err
    assert all(text in err for text in said)
    assert ("stop_app",) in record


def test_stall_detection_disabled_with_zero(monkeypatch, tmp_path):
    ctl = launcher.FleetController(
        learners={}, syncer=None, sky_ops=types.SimpleNamespace(now=lambda: 0.0),
        poll_interval=30, recover_timeout=0, progress_probe=lambda: 5, stall_timeout=0.0)
    ctl._check_stall()  # never raises when disabled


def _run_single_modal_no_sync(monkeypatch, tmp_path, *, ok, output=None, finalized=True):
    """One Modal island, --rl-single-island-no-sync (verl)."""
    from yeto.rl import event_echo

    record, clock = [], Clock()
    _setup(monkeypatch, tmp_path, failing=set() if ok else {0},
           succeeding={0} if ok else set(), clock=clock, record=record)
    fin = event_echo.format_record({"island_id": 0, "time_unix": 1.0,
                                    "event": "rl_learner_finalized"})

    def feed(*args, **kwargs):
        collector = args[-1]
        if collector is not None and finalized:
            collector.feed(fin)

    monkeypatch.setattr(launcher, "_tail_modal", feed)
    args = _launcher_args("ports", ("--controller", "local", "--rl-single-island-no-sync",
                                    "--rl-image", "docker:ghcr.io/x/y@sha256:" + "a" * 64),
                          gpu="modal:1xa100")
    args.keep, args.recover_timeout, args.controller_poll = False, 0.0, 30.0
    args.output = output
    return launcher.run(args)


def test_single_modal_no_sync_success_exits_0(monkeypatch, tmp_path, capsys):
    assert _run_single_modal_no_sync(monkeypatch, tmp_path, ok=True) == 0
    assert "not fetchable over ssh" in capsys.readouterr().err  # still explained


def test_single_modal_no_sync_explicit_output_still_exits_2(monkeypatch, tmp_path):
    code = _run_single_modal_no_sync(monkeypatch, tmp_path, ok=True,
                                     output=str(tmp_path / "out"))
    assert code == 2


def test_single_modal_no_sync_failure_semantics_unchanged(monkeypatch, tmp_path):
    assert _run_single_modal_no_sync(monkeypatch, tmp_path, ok=False, finalized=False) == 4
    assert _run_single_modal_no_sync(monkeypatch, tmp_path / "b", ok=True,
                                     finalized=False) == launcher.NO_SYNC_INCOMPLETE_EXIT


@pytest.mark.parametrize("no_sync", [True, False])
def test_launcher_run_skips_syncer_in_no_sync_mode(monkeypatch, tmp_path, no_sync):
    """--rl-single-island-no-sync: no syncer task, no syncer cluster launched."""
    import sys

    record, clock = [], Clock()
    _setup(monkeypatch, tmp_path, failing={0}, clock=clock, record=record)
    syncer_tasks, launched, announced = [], [], []
    monkeypatch.setattr(launcher, "make_syncer_task",
                        lambda *a, **k: syncer_tasks.append(a) or object())
    sky = sys.modules["sky"]
    monkeypatch.setattr(sky, "launch",
                        lambda task, **kw: launched.append(kw["cluster_name"])
                        or f"rid-{kw['cluster_name']}")
    one = "aws:1xa100@us-east-1"
    extra = ("--controller", "local", "--rl-image", "docker:ghcr.io/x/y@sha256:" + "a" * 64)
    if no_sync:
        extra += ("--rl-single-island-no-sync",)
    args = _launcher_args("ports", extra, gpu=one if no_sync else f"{one},{one}")
    args.keep, args.recover_timeout, args.controller_poll = False, 0.0, 30.0
    assert launcher.run(args, on_clusters=announced.extend) == launcher.ISLAND_FAILED_EXIT
    syncers = [n for n in launched + announced if n.endswith("-syncer")]
    if no_sync:
        assert syncer_tasks == [] and syncers == []
        assert launched  # the island itself was launched
    else:
        assert len(syncer_tasks) == 1 and syncers


@pytest.mark.parametrize("outcome", ["exhausted", "fatal", "stop", "gave_up"])
def test_held_together_runs_without_a_fleet_controller(tmp_path, monkeypatch, outcome):
    from yeto import runs
    from yeto.launch import trainer_loop
    from yeto.rl.engine.trainer_lifecycle import BacklogStats

    _setup(monkeypatch, tmp_path, failing=set(), clock=Clock(), record=[])
    args = _launcher_args("ports", ("--controller", "local", "--rl-single-island-no-sync",
                                    "--rl-trainer-scheduler", "s1", "--rl-trainer-island", "0",
                                    "--rl-trainer-scheduler-interval", "0.001", "--rl-code-pack", "off",
                                    "--rl-checkpoint-store", f"weka://{tmp_path}/run"),
                          gpu="together:8xB200")
    args.rl_together_config = {"cluster_id": "test", "image": "trainer"}
    args.keep, args.recover_timeout, args.controller_poll = False, 0.0, 30.0
    monkeypatch.setattr(launcher, "FleetController", lambda **kw: pytest.fail("no ordinary learners"))
    ticks = []

    def backlog(version):
        ticks.append(version)
        if outcome == "fatal":
            raise LookupError("scheduler failed")
        if outcome == "gave_up":
            raise trainer_loop.TrainerLoopGaveUp("too many failures")
        if outcome == "stop":
            runs.stop_flag_path(args.cluster_prefix).touch()
        return BacklogStats(batches=0, samples=0, data_ended=outcome == "exhausted" and len(ticks) >= 2)

    def bind(args, island):
        assert island.cloud == "together" and island.sky_task is not None
        return trainer_loop.CloudTrainerBinding(lifecycle=lambda _: None, buffer=types.SimpleNamespace(backlog=backlog),
                                                 cuts=types.SimpleNamespace(latest=lambda: None))

    monkeypatch.setattr(trainer_loop, "binding_factory", bind)
    if outcome == "fatal":
        with pytest.raises(LookupError, match="scheduler failed"):
            launcher.run(args)
    else:
        expected = {"stop": launcher.RUN_STOPPED_EXIT, "exhausted": 0, "gave_up": launcher.TRAINER_GAVE_UP_EXIT}
        assert launcher.run(args) == expected[outcome]
    assert ticks
    if outcome == "exhausted":
        assert len(ticks) >= 2


def test_only_scheduled_trainer_reports_real_progress_to_idle_guard(tmp_path, monkeypatch):
    """One scheduler-owned trainer has no ordinary fleet collector."""
    from yeto.cost.guard import CostGuard
    from yeto.launch import trainer_island, trainer_loop
    from yeto.rl.event_echo import format_record

    _setup(monkeypatch, tmp_path, failing=set(), clock=Clock(), record=[])
    args = _launcher_args("ports", ("--controller", "local", "--rl-single-island-no-sync",
                                    "--rl-trainer-scheduler", "resident", "--rl-trainer-island", "0",
                                    "--rl-code-pack", "off", "--rl-checkpoint-store", f"weka://{tmp_path}/run"),
                          gpu="together:8xB200")
    args.rl_together_config = {"cluster_id": "test", "image": "trainer"}
    args.keep, args.recover_timeout, args.controller_poll = False, 0.0, 30.0
    # Drive the real guard with a fake clock, with no background thread or billing API.
    guards, stops = [], []

    def capture(guard):
        guard.billing = None
        guard.graceful_stop = stops.append
        guards.append(guard)
        return guard

    monkeypatch.setattr(CostGuard, "start", capture)

    def simulate(args, run, *, island, **kw):
        assert island.cloud == "together"
        path = trainer_island.incarnation_tape(island.events_dir, island.name, 2)
        events = trainer_island.IslandEvents(path)
        guard, = guards
        limit = guard.config.idle.idle_after_s + guard.config.idle.stop_after_s
        for interval in range(1, 4):
            now = guard.start_ts + interval * limit
            line = format_record({"event": "rl_round_trained", "time_unix": now, "island_id": 0})
            events.feed(line)
            events.feed(line)
            guard.clock = lambda: now
            guard.tick()
            assert guard.idle.last_progress == now
            assert not stops
        guard.clock = lambda: now + limit + 1
        guard.tick()
        assert len(stops) == 1 and "no progress" in stops[0]
        raise StopIteration("tested progress")

    monkeypatch.setattr(trainer_loop, "run_with_trainer_loop", simulate)
    with pytest.raises(StopIteration, match="tested progress"):
        launcher.run(args)
