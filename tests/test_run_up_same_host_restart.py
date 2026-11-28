"""B8/N2: ``systemctl restart`` of an on-site control unit on the same host. The unit runs
with ``KillMode=process`` (the islands and workers outlive it), so the earlier run up's
trainer launch and its ``yeto launch`` worker still run when the new run up starts. Its
preflight ran the trainer launch's dry run, which refused "already has a live worker", and
the unit never came up again. A run up that holds ``up.lock`` (no other run up of this run is
alive on this host) adopts that launch when every live worker is the launch's own; a worker
that is not (another ``yeto launch`` with the same run name) is still refused by the dry run."""

from __future__ import annotations

import os
import subprocess
import sys
import time

import pytest

from tests.test_run_up_consistency import setup  # noqa: F401 - the fixture
from yeto import runs
from yeto.rl import up

SLEEP = "import time; time.sleep(120)"


def _worker_argv(name: str) -> list[str]:
    # argv tokens as ``runs.worker_pids`` finds a worker: ``yeto.cli _worker <name>``
    return [sys.executable, "-c", SLEEP, "yeto.cli", "_worker", name]


@pytest.fixture
def procs():
    started: list[subprocess.Popen] = []
    yield started
    for p in started:  # only the processes this test started, one by one
        if p.poll() is None:
            p.kill()
            p.wait(timeout=10)


def _launcher_with_worker(procs, name: str) -> tuple[subprocess.Popen, int]:
    """A trainer launch process whose child is the run's worker (as ``yeto launch`` forks it)."""
    code = ("import subprocess, sys, time; "
            f"p = subprocess.Popen({_worker_argv(name)!r}); print(p.pid, flush=True); time.sleep(120)")
    launcher = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    procs.append(launcher)
    worker = int(launcher.stdout.readline())
    procs.append(_Pid(worker))
    _wait_found(name, worker)
    return launcher, worker


class _Pid:
    """A grandchild PID (the launcher's worker) handled like a Popen by the fixture."""

    def __init__(self, pid: int):
        self.pid = pid

    def poll(self):
        try:
            os.kill(self.pid, 0)
        except ProcessLookupError:
            return 0
        return None

    def kill(self):
        try:
            os.kill(self.pid, 9)
        except ProcessLookupError:
            pass

    def wait(self, timeout=None):
        return 0


def _wait_found(name: str, pid: int) -> None:
    for _ in range(100):
        if pid in runs.worker_pids(name):
            return
        time.sleep(0.05)
    raise AssertionError(f"worker {pid} of {name} not visible to ps")


def _run(setup, name: str, monkeypatch, trainer_pid: int | None):  # noqa: F811
    setup.argv += ["--cluster-prefix", name]
    run = setup.make()
    monkeypatch.setattr(runs, "load_run", lambda n: None)  # this host's run registry: not read in tests
    if trainer_pid is not None:
        run.state.setdefault("procs", {})["trainer"] = {"pid": trainer_pid, "log": "x", "started": "t"}
    return run


def _dry_runs(run) -> list[list[str]]:
    return [c for c in run.calls if "launch" in c and "--dry-run" in c]


def test_a_restarted_run_up_adopts_its_own_live_trainer_launch(setup, procs, monkeypatch):  # noqa: F811
    name = f"b8a{os.getpid()}"
    launcher, worker = _launcher_with_worker(procs, name)
    run = _run(setup, name, monkeypatch, launcher.pid)
    assert run.adoptable_trainer_launch() == launcher.pid
    assert run.preflight() is True
    assert _dry_runs(run) == []  # the dry run that refused the live worker is not run
    assert run.state["steps"]["trainer_launch_adopted"]["pid"] == launcher.pid
    assert run._spawn("trainer", ["never-run"]) == launcher.pid  # adopted, nothing started  # noqa: SLF001


def test_a_worker_that_is_not_the_launchs_own_is_still_refused(setup, procs, monkeypatch):  # noqa: F811
    name = f"b8b{os.getpid()}"
    launcher, _worker = _launcher_with_worker(procs, name)
    stranger = subprocess.Popen(_worker_argv(name))  # another `yeto launch` of the same run name
    procs.append(stranger)
    _wait_found(name, stranger.pid)
    run = _run(setup, name, monkeypatch, launcher.pid)
    assert run.adoptable_trainer_launch() is None
    run.preflight()
    assert len(_dry_runs(run)) == 1  # its dry run decides (and refuses the live worker)


def test_no_recorded_or_live_trainer_launch_runs_the_dry_run(setup, procs, monkeypatch):  # noqa: F811
    name = f"b8c{os.getpid()}"
    orphan = subprocess.Popen(_worker_argv(name))  # a worker but no launch this run up recorded
    procs.append(orphan)
    _wait_found(name, orphan.pid)
    run = _run(setup, name, monkeypatch, None)
    assert run.adoptable_trainer_launch() is None
    run.preflight()
    assert len(_dry_runs(run)) == 1
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    run = _run(setup, name + "d", monkeypatch, dead.pid)
    assert run.adoptable_trainer_launch() is None


def test_a_second_live_run_up_of_the_run_on_this_host_is_refused(setup):  # noqa: F811
    """Two control planes of one run on one host: ``up.lock`` refuses the second before any
    adoption is looked at."""
    first, second = setup.make(), setup.make()
    assert first.lock_up() is None
    assert second.lock_up() == os.getpid()
