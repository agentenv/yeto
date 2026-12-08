"""A session host stops on SIGTERM / SIGINT (``HostStopSignals``): it runs without
the reclaim marker, so before this the signal ended the process at once, with no
leave and its dispensed rows and sandboxes left to the next incarnation's sweeps.

* A real host process (fake engine pool, fake registry, a dispenser that counts its
  rows) gets SIGTERM while a round is in flight: the round settles and is written,
  no new round starts, the host leaves FINISHED with ``signal``, gives its rows
  back, stops its registry and pool, writes ``rl_learner_finalized`` and exits 0.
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


def _host_child(tmp: str) -> None:
    """The host process of :func:`test_a_session_host_settles_the_round_in_flight_and_leaves_on_sigterm`:
    ``entry.main`` over a pool session host spec, with a fake engine pool. The second
    engine call (round 2) writes ``in-flight`` and waits for ``go`` (the parent signals in between)."""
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
                    (root / "in-flight").write_text("1")
                    deadline = time.monotonic() + 30
                    while not (root / "go").exists() and time.monotonic() < deadline:
                        time.sleep(0.01)
                return generate(*a, **k)

            return call

        engine.generate, engine.generate_tokens = held(engine.generate), held(engine.generate_tokens)
        built = build_host_pool([("e0", engine)], wait_limit_s=host.wait_limit_s, health_failures=1,
                                probe_interval_s=None)
        built.registry = SimpleNamespace(stop=lambda: (root / "registry-stopped").write_text("1"))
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
            with open(root / "closed", "a") as out:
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


def test_a_session_host_settles_the_round_in_flight_and_leaves_on_sigterm(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "YETO_SPOT_RECLAIM_MARKER"}  # a host runs without it
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO), env.get("PYTHONPATH")]))
    proc = subprocess.Popen(
        [sys.executable, "-c", "import sys; from tests.test_session_host_sigterm import _host_child; "
                               "_host_child(sys.argv[1])", str(tmp_path)],
        cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        _wait_for(tmp_path / "in-flight", proc)  # the second round is in flight, held in its engine call
        proc.send_signal(signal.SIGTERM)
        time.sleep(0.5)  # the handler runs on the host's main thread before the held call returns
        (tmp_path / "go").write_text("1")
        out, _ = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 0, out[-3000:]
    [member_file] = (tmp_path / "store" / "sample-buffer" / "members" / "ppu4").glob("*.json")
    member = json.loads(member_file.read_text())
    tape = [json.loads(line) for p in (tmp_path / "tape").glob("events.*.jsonl")
            for line in p.read_text().splitlines()]
    names = [e["event"] for e in tape]
    rounds = names.count("rl_sampler_engine_round")
    assert member["leave_reason"] == "FINISHED" and member["detail"]["signal"] == "SIGTERM"
    # the round in flight at the signal settled and was written; none started after it
    assert member["rounds"] == rounds == 2
    assert member["detail"]["buffer_end"] == GROUPS_PER_ROUND * rounds
    assert names.count("rl_sampler_stopped") == 1
    assert (tmp_path / "closed").read_text() == "1\n"  # the dispensed rows went back once
    assert [e["returned"] for e in tape if e["event"] == "rl_dispense_close"] == [2]
    assert (tmp_path / "registry-stopped").exists()  # the registry, then the pool, stopped
    assert any(e["event"] == "rl_engine_pool_stats" and e.get("final") for e in tape)
    assert names.index("rl_sampler_leave") < names.index("rl_learner_finalized")
    assert "leaving FINISHED: {'signal': 'SIGTERM'}" in out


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


def test_a_signal_leaves_finished_unless_the_data_path_has_a_reason_of_its_own():
    from yeto.rl.pool_client import LeaveReason

    signals = _Signals()
    host = entry.HostStopSignals.install_for(HOST_SPEC, {}, signals)
    signals.handlers[15](15, None)
    assert host.reason_with(None)() == (LeaveReason.FINISHED, {"signal": "SIGTERM"})
    assert host.reason_with(lambda: None)() == (LeaveReason.FINISHED, {"signal": "SIGTERM"})
    own = (LeaveReason.FENCED, {"fenced": "other run"})
    assert host.reason_with(lambda: own)() == own


def test_a_sampler_without_session_host_keeps_its_signal_handling(tmp_path, monkeypatch):
    from tests.test_stage1_gaps import _sampler_spec

    monkeypatch.setenv("YETO_SPOT_RECLAIM_MARKER", str(tmp_path / "reclaim-marker"))
    before = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    during: list[dict] = []

    def on_event(event, **fields):
        if event == "rl_sampler_start":
            during.append({sig: signal.getsignal(sig) for sig in before})

    assert entry.run(_sampler_spec(tmp_path), environ={}, resource_sampler=lambda emit: None,
                     on_event=on_event) == 2
    assert during == [before] and {sig: signal.getsignal(sig) for sig in before} == before
