"""A session host stops on SIGTERM / SIGINT (``HostStopSignals``): the host stops,
the run does not. It runs without the reclaim marker, so before this the signal
ended the process at once, with no leave and its dispensed rows and sandboxes left
to the next incarnation's sweeps.

* A real host process (fake engine pool, fake registry, a dispenser that counts its
  rows) gets SIGTERM while a round is in flight: the round settles and is written,
  no new round starts, the host leaves STOPPED with ``signal``, gives its rows back,
  stops its registry and its side of the pool and exits 0, with no
  ``rl_learner_finalized``. An engine pool's run end (``engine_role.RunEndWatch``)
  does not take that leave for the end of the run; a host started again (a new
  incarnation) joins, continues from the next round and stops the same way.
* The handlers are set on a session host only, never with the reclaim marker armed
  (that route owns the signals) and never off the main thread; they are put back
  when the run ends. A sampler without ``session_host`` keeps its signal handling.

CPU only."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from yeto.rl.engine import engine_sampler_entry as entry

REPO = Path(__file__).resolve().parents[1]
GROUPS_PER_ROUND = 2


def _host_child(tmp: str, phase: str) -> None:
    """One host process of :func:`test_a_session_host_stops_on_sigterm_and_a_new_incarnation_continues`:
    ``entry.main`` over a pool session host spec, with a fake engine pool. The second
    engine call of the process (its second round) writes ``in-flight-<phase>`` and
    waits for ``go-<phase>`` (the parent signals in between)."""
    from tests.test_session_host_engine_pool import _pool_spec
    from tests.test_stage1_gaps import _sampler_spec
    from yeto.rl.engine import session_host as sh
    from yeto.rl.engine.host_loader import build_host_pool

    root = Path(tmp)
    spec = _sampler_spec(root, num_rollouts=100_000, max_backlog_groups=1_000_000)
    spec["session_host"] = _pool_spec(31000, 32000)["session_host"]
    sh.check_session_host_static = lambda spec, **kw: sh.parse_session_host(spec)  # no host machine here
    sh.refuse_session_host_start = lambda spec, environ, **kw: sh.parse_session_host(spec)
    calls = [0]

    def pool(spec_, host, **kw):
        engine = entry.build_engine({**spec_, "engine": _sampler_spec(root)["engine"]})
        engine.pool_member = True

        def held(generate):
            def call(*a, **k):
                calls[0] += 1
                if calls[0] == 2:
                    (root / f"in-flight-{phase}").write_text("1")
                    deadline = time.monotonic() + 30
                    while not (root / f"go-{phase}").exists() and time.monotonic() < deadline:
                        time.sleep(0.01)
                return generate(*a, **k)

            return call

        engine.generate, engine.generate_tokens = held(engine.generate), held(engine.generate_tokens)
        built = build_host_pool([("e0", engine)], wait_limit_s=host.wait_limit_s, health_failures=1,
                                probe_interval_s=None)
        built.registry = SimpleNamespace(stop=lambda: (root / f"registry-stopped-{phase}").write_text("1"))
        return built

    entry.session_host_pool = pool
    real_prompts = entry.build_prompts

    class Dispensed:  # the store dispenser's close: the rows it holds go back
        def __init__(self, inner):
            self.__dict__["_inner"] = inner

        def __getattr__(self, name):
            return getattr(self.__dict__["_inner"], name)

        def __call__(self, *a, **k):
            return self.__dict__["_inner"](*a, **k)

        def close(self):
            with open(root / f"closed-{phase}", "a") as out:
                out.write("1\n")
            return {"returned": 2}

    entry.build_prompts = lambda spec_, env=None: Dispensed(real_prompts(spec_, env))
    path = root / "spec.json"
    path.write_text(json.dumps(spec))
    sys.exit(entry.main(["--spec", str(path)]))


def _wait_for(path: Path, proc: subprocess.Popen, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while not path.exists():
        if proc.poll() is not None:
            out, _ = proc.communicate()
            pytest.fail(f"the host process ended (exit {proc.returncode}) before {path.name}:\n{out[-3000:]}")
        if time.monotonic() > deadline:
            proc.kill()
            pytest.fail(f"no {path.name} within {timeout:g} s")
        time.sleep(0.02)


def _sigterm_host(tmp_path: Path, phase: str) -> tuple[dict, list[dict], str]:
    """Run one host process, SIGTERM it while its second round is in flight:
    ``(its member record, its tape, its output)``."""
    env = {k: v for k, v in os.environ.items() if k != "YETO_SPOT_RECLAIM_MARKER"}  # a host runs without it
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO), env.get("PYTHONPATH")]))
    members = tmp_path / "store" / "sample-buffer" / "members" / "ppu4"
    before = set(members.glob("*.json")) if members.is_dir() else set()
    proc = subprocess.Popen(
        [sys.executable, "-c", "import sys; from tests.test_session_host_sigterm import _host_child; "
                               "_host_child(sys.argv[1], sys.argv[2])", str(tmp_path), phase],
        cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        _wait_for(tmp_path / f"in-flight-{phase}", proc)  # its second round, held in its engine call
        proc.send_signal(signal.SIGTERM)
        time.sleep(0.5)  # the handler runs on the host's main thread before the held call returns
        (tmp_path / f"go-{phase}").write_text("1")
        out, _ = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 0, out[-3000:]
    [member_file] = set(members.glob("*.json")) - before
    member = json.loads(member_file.read_text())
    tape_file = tmp_path / "tape" / f"events.{member['incarnation']}.jsonl"
    return member, [json.loads(line) for line in tape_file.read_text().splitlines()], out


def _run_ended(tmp_path: Path) -> str | None:
    """The engine pool's own verdict (``engine_role.RunEndWatch``) on the run store."""
    from yeto.launch.nc.engine_role import RunEndWatch
    from yeto.rl.engine.resume import store_for

    store = store_for(str(tmp_path / "store"))
    return RunEndWatch(lambda: store, host_sampler="ppu4", started_at=0.0)()


def test_a_session_host_stops_on_sigterm_and_a_new_incarnation_continues(tmp_path):
    member, tape, out = _sigterm_host(tmp_path, "1")
    names = [e["event"] for e in tape]
    rounds = names.count("rl_sampler_engine_round")
    assert member["leave_reason"] == "STOPPED" and member["detail"]["signal"] == "SIGTERM"
    # the round in flight at the signal settled and was written; none started after it
    assert member["rounds"] == rounds == 2
    assert member["detail"]["buffer_end"] == GROUPS_PER_ROUND * rounds
    assert names.count("rl_sampler_stopped") == 1 and "rl_sampler_leave" in names
    assert (tmp_path / "closed-1").read_text() == "1\n"  # the dispensed rows went back once
    assert [e["returned"] for e in tape if e["event"] == "rl_dispense_close"] == [2]
    assert (tmp_path / "registry-stopped-1").exists()  # the registry, then the host's pool, stopped
    assert any(e["event"] == "rl_engine_pool_stats" and e.get("final") for e in tape)
    assert "rl_learner_finalized" not in names  # the run goes on: the next host incarnation continues
    assert "leaving STOPPED: {'signal': 'SIGTERM'}" in out and "reclaim" not in out
    assert _run_ended(tmp_path) is None  # the engine pool keeps its engines for the host that comes back

    again, tape2, _out = _sigterm_host(tmp_path, "2")  # the host started again: a new incarnation
    assert again["incarnation"] != member["incarnation"]
    assert again["resume"]["next_rollout_id"] == 2 and member["incarnation"] in again["resume"]["incarnations"]
    names2 = [e["event"] for e in tape2]
    assert "rl_sampler_join" in names2
    assert [e["rollout_id"] for e in tape2 if e["event"] == "rl_sampler_engine_round"] == [2, 3]
    assert again["leave_reason"] == "STOPPED" and again["detail"]["buffer_end"] == GROUPS_PER_ROUND * 4
    assert _run_ended(tmp_path) is None


# ------------------------------------------------------------------ the handlers

class _Signals:
    """A signal module stand-in: records what is set and hands back the previous handler."""

    SIGTERM, SIGINT = 15, 2

    def __init__(self):
        self.handlers = {15: "term-before", 2: "int-before"}

    def signal(self, num, handler):
        previous, self.handlers[num] = self.handlers[num], handler
        return previous


HOST_SPEC = {"session_host": {"host": "setup"}}


def test_the_stop_handlers_are_set_on_a_session_host_only_and_put_back():
    signals = _Signals()
    assert entry.HostStopSignals.install_for({}, {}, signals) is None
    assert entry.HostStopSignals.install_for(HOST_SPEC, {"YETO_SPOT_RECLAIM_MARKER": "/tmp/m"}, signals) is None
    assert signals.handlers == {15: "term-before", 2: "int-before"}
    host = entry.HostStopSignals.install_for(HOST_SPEC, {}, signals)
    assert host is not None and all(callable(h) for h in signals.handlers.values())
    assert not host.stop_with(None)() and host.reason_with(None)() is None
    signals.handlers[15](15, None)
    signals.handlers[2](2, None)  # a second signal: the stop is already under way
    assert host.received == "SIGTERM" and host.stop_with(lambda: False)()
    host.restore()
    assert signals.handlers == {15: "term-before", 2: "int-before"}


def test_off_the_main_thread_no_handler_is_set():
    signals, out = _Signals(), []
    worker = threading.Thread(target=lambda: out.append(entry.HostStopSignals.install_for(HOST_SPEC, {}, signals)))
    worker.start()
    worker.join()
    assert out == [None] and signals.handlers == {15: "term-before", 2: "int-before"}


def test_a_signal_leaves_stopped_unless_the_run_ended_or_the_data_path_has_a_reason_of_its_own():
    from yeto.rl.pool_client import LeaveReason

    signals = _Signals()
    host = entry.HostStopSignals.install_for(HOST_SPEC, {}, signals)
    signals.handlers[15](15, None)
    assert host.reason_with(None)() == (LeaveReason.STOPPED, {"signal": "SIGTERM"})
    assert host.reason_with(lambda: None)() == (LeaveReason.STOPPED, {"signal": "SIGTERM"})
    assert entry.HostStopSignals.host_stopped(*host.reason_with(None)())
    own = (LeaveReason.FENCED, {"fenced": "other run"})
    assert host.reason_with(lambda: own)() == own
    host.run_ended = lambda: True  # the island's stop or the trainers' end came too: the run ended
    assert host.reason_with(None)() is None  # FINISHED, as without a signal
    assert not entry.HostStopSignals.host_stopped(LeaveReason.FINISHED, {"signal": "SIGTERM"})
    assert not entry.HostStopSignals.host_stopped(LeaveReason.STOPPED, {})


def test_a_sampler_without_session_host_keeps_its_signal_handling(tmp_path):
    from tests.test_stage1_gaps import _sampler_spec

    before = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    during: list[dict] = []

    def on_event(event, **fields):
        if event == "rl_sampler_start":
            during.append({sig: signal.getsignal(sig) for sig in before})

    assert entry.run(_sampler_spec(tmp_path), environ={}, resource_sampler=lambda emit: None,
                     on_event=on_event) == 2
    assert during == [before] and {sig: signal.getsignal(sig) for sig in before} == before


# ------------------------------------------------------------------ in process: when the signal comes

def _host_run(tmp_path, monkeypatch, *, num_rollouts, signals_on_call=None, signal_on_event=None,
              on_event=None, incarnation="inc1", on_island=None, **over):
    """``run`` of a pool session host in this process (fake engine pool): the signal
    handler is called as the kernel would, ``signals_on_call[n]`` times in the n-th
    engine call, once at the tape event ``signal_on_event``; ``on_event`` sees every
    event too, ``on_island`` the island the run built. ``(rounds, member, tape)``."""
    from tests.test_session_host_engine_pool import _pool_spec
    from tests.test_stage1_gaps import _sampler_spec
    from yeto.rl.engine import session_host as sh
    from yeto.rl.engine.host_loader import build_host_pool

    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    spec = _sampler_spec(tmp_path, num_rollouts=num_rollouts, max_backlog_groups=1_000_000, **over)
    spec["session_host"] = _pool_spec(31000, 32000)["session_host"]
    monkeypatch.setattr(sh, "check_session_host_static", lambda spec, **kw: sh.parse_session_host(spec))
    monkeypatch.setattr(sh, "refuse_session_host_start", lambda spec, environ, **kw: sh.parse_session_host(spec))
    calls = [0]

    def deliver(times=1):
        for _ in range(times):
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)

    def pool(spec_, host, **kw):
        engine = entry.build_engine({**spec_, "engine": _sampler_spec(tmp_path)["engine"]})
        engine.pool_member = True

        def counted(generate):
            def call(*a, **k):
                calls[0] += 1
                deliver((signals_on_call or {}).get(calls[0], 0))
                return generate(*a, **k)

            return call

        engine.generate, engine.generate_tokens = counted(engine.generate), counted(engine.generate_tokens)
        built = build_host_pool([("e0", engine)], wait_limit_s=host.wait_limit_s, health_failures=1,
                                probe_interval_s=None)
        built.registry = SimpleNamespace(stop=lambda: None)
        return built

    monkeypatch.setattr(entry, "session_host_pool", pool)
    if on_island is not None:
        build = entry.build_engine_sampler

        def built_island(*a, **k):
            island = build(*a, **k)
            on_island(island)
            return island

        monkeypatch.setattr(entry, "build_engine_sampler", built_island)

    def seen(event, **fields):
        if event == signal_on_event:
            deliver()
        if on_event is not None:
            on_event(event, **fields)

    try:
        rounds = entry.run(spec, environ={}, incarnation=incarnation, resource_sampler=lambda emit: None,
                           on_event=seen)
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    member = json.loads((tmp_path / "store" / "sample-buffer" / "members" / "ppu4" / f"{incarnation}.json")
                        .read_text())
    tape = [json.loads(line) for line in (tmp_path / "tape" / f"events.{incarnation}.jsonl").read_text().splitlines()]
    return rounds, member, tape


def test_a_signal_after_the_data_end_leaves_finished_and_ends_the_run(tmp_path, monkeypatch):
    """The loop wrote its data end (the run reached ``num_rollouts``) before the signal
    came: the run ended, not only the host. FINISHED, ``rl_learner_finalized``, the
    engine pool's run end."""
    rounds, member, tape = _host_run(tmp_path, monkeypatch, num_rollouts=2, signal_on_event="rl_sampler_data_end")
    names = [e["event"] for e in tape]
    assert rounds == 2 and member["leave_reason"] == "FINISHED" and "signal" not in member["detail"]
    assert "rl_learner_finalized" in names and "rl_sampler_data_end" in names
    assert _run_ended(tmp_path) is not None


def test_a_signal_in_the_last_round_leaves_stopped_and_the_next_incarnation_ends_the_data(tmp_path, monkeypatch):
    """A signal during the last round: the round runs out and is written, but the loop
    writes no data end (that would end the run for a host that was only stopped). The
    host leaves STOPPED; the next incarnation has no round left, writes the data end
    and leaves FINISHED, which ends the run."""
    rounds, member, tape = _host_run(tmp_path, monkeypatch, num_rollouts=2, signals_on_call={2: 1})
    names = [e["event"] for e in tape]
    assert rounds == 2 and member["leave_reason"] == "STOPPED" and member["detail"]["signal"] == "SIGTERM"
    assert member["detail"]["buffer_end"] == GROUPS_PER_ROUND * 2  # the last round was written
    assert "rl_sampler_stopped" in names and "rl_sampler_data_end" not in names
    assert "rl_learner_finalized" not in names and _run_ended(tmp_path) is None
    rounds, member, tape = _host_run(tmp_path, monkeypatch, num_rollouts=2, incarnation="inc2")
    names = [e["event"] for e in tape]
    assert rounds == 0 and member["leave_reason"] == "FINISHED"
    assert "rl_sampler_data_end" in names and "rl_learner_finalized" in names
    assert _run_ended(tmp_path) is not None


def test_a_second_signal_gives_up_the_round_in_flight_and_still_leaves_stopped(tmp_path, monkeypatch):
    """Two signals in round 2's engine call: the round is cut as a reclaim cuts it (its
    groups are not written), the host leaves STOPPED at once, the run goes on."""
    rounds, member, tape = _host_run(tmp_path, monkeypatch, num_rollouts=100, signals_on_call={2: 2})
    names = [e["event"] for e in tape]
    assert member["leave_reason"] == "STOPPED" and member["detail"]["signal"] == "SIGTERM"
    assert member["detail"]["buffer_end"] == GROUPS_PER_ROUND  # round 1 only: round 2 was given up
    assert member["detail"]["dropped_groups"] == GROUPS_PER_ROUND
    assert "rl_learner_finalized" not in names and _run_ended(tmp_path) is None


def test_one_signal_lets_the_round_in_flight_finish_and_write(tmp_path, monkeypatch):
    rounds, member, _tape = _host_run(tmp_path, monkeypatch, num_rollouts=100, signals_on_call={2: 1})
    assert rounds == 2 and member["leave_reason"] == "STOPPED"
    assert member["detail"]["buffer_end"] == GROUPS_PER_ROUND * 2 and member["detail"]["dropped_groups"] == 0


def test_trainers_that_ended_after_the_loops_last_poll_still_make_the_leave_finished(tmp_path, monkeypatch):
    """The run end asks ``trainers_ended()`` again at the leave, not what the loop's last
    poll saw: a trainer end written after that poll (here: right after the loop stopped
    for the signal) makes the leave FINISHED and ends the run."""
    from yeto.rl.engine.resume import store_for
    from yeto.rl.engine.sampler_resume import write_trainer_end

    def trainer_ends(event, **fields):
        if event == "rl_sampler_stopped":
            write_trainer_end(store_for(str(tmp_path / "store")), "trainer0")

    _rounds, member, tape = _host_run(tmp_path, monkeypatch, num_rollouts=None, until_trainers_end=1,
                                      signals_on_call={2: 1}, on_event=trainer_ends)
    assert member["leave_reason"] == "FINISHED"
    assert "rl_learner_finalized" in [e["event"] for e in tape]


def test_a_dispenser_fence_while_the_stopped_host_settles_leaves_fenced(tmp_path, monkeypatch):
    """The settle after a signal reports to the task dispenser too: a fence there
    (WorkContract superseded, the store ledger's end) is the dispenser's verdict, as in
    the loop. The host leaves FENCED and ``run`` returns (exit 0), not INFRA_FAILED."""
    from yeto.rl.engine.task_dispense import DispenseFencedEnd

    def fenced_settle(island):
        def settle():
            raise DispenseFencedEnd("this incarnation was fenced")

        island.round.settle_stopped = settle

    rounds, member, tape = _host_run(tmp_path, monkeypatch, num_rollouts=100, signals_on_call={2: 1},
                                     on_island=fenced_settle)
    assert rounds == 2 and member["leave_reason"] == "FENCED" and member["detail"]["fenced"] == "dispenser"
    assert "rl_sampler_dispense_fenced" in [e["event"] for e in tape] and _run_ended(tmp_path) is None
