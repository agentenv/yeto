"""A child forked from run up never runs run up's exit drain: its interpreter exit (atexit,
inherited with the fork) and its signal handlers stop none of the parent's sampler pools,
delete none of its boat VMs and print no billing banner for them. Each case runs in a fresh
interpreter (no pytest threads at the fork) whose child exits through the real ``sys.exit``
path, so the inherited atexit hooks run exactly as they would in a forked worker."""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest

CONTROLLER = textwrap.dedent("""
    import os, sys
    from yeto.launch.pool import controller as rc

    class Recording:
        drain_on_exit, slots = True, {}
        def __init__(self, marker):
            self.marker = marker
        def stop(self, why, **kw):
            with open(self.marker, "a") as fh:
                fh.write(f"{os.getpid()} stop {why}\\n")
            with rc._ACTIVE_LOCK:
                rc._ACTIVE.remove(self)
            return {}

    marker = sys.argv[1]
    with rc._ACTIVE_LOCK:
        rc._ACTIVE.append(Recording(marker))  # as RolloutController.start registers it
    MODE = sys.argv[2]
    pid = os.fork()
    if pid == 0:
        if MODE == "repopulated":  # the child registers the parent's controller again
            rc._ACTIVE.append(Recording(marker))
        if MODE == "explicit":
            assert rc.drain_active("process exit") == {}
        sys.exit(0)  # the child's interpreter exit: inherited atexit hooks run
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0, status
    with open(marker, "a") as fh:
        fh.write("child exited\\n")
    with rc._ACTIVE_LOCK:
        assert len(rc._ACTIVE) == 1, "the parent's controller is still registered"
    # the parent's own exit drains it (the real atexit hook)
""")

BOAT = textwrap.dedent("""
    import os, sys
    from yeto.rl.harness.harbor import boat_pool as bp

    class Pool:
        def __init__(self, marker):
            self.marker = marker
        def close_now(self):
            with open(self.marker, "a") as fh:
                fh.write(f"{os.getpid()} delete\\n")
            return 1

    marker = sys.argv[1]
    keep = Pool(marker)
    bp.register_for_exit(keep)
    pid = os.fork()
    if pid == 0:
        sys.exit(0)
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0, status
    with open(marker, "a") as fh:
        fh.write("child exited\\n")
""")


def _run(script: str, *argv: str) -> None:
    proc = subprocess.run([sys.executable, "-c", script, *argv], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def _lines(path) -> list[str]:
    return path.read_text().splitlines()


@pytest.mark.parametrize("mode", ["plain", "repopulated", "explicit"])
def test_a_forked_child_s_exit_never_drains_the_parent_s_pools(tmp_path, mode):
    marker = tmp_path / "marker"
    _run(CONTROLLER, str(marker), mode)
    lines = _lines(marker)
    # nothing before the child exited: the only stop is the parent's own, at its exit
    assert lines[0] == "child exited", lines
    assert len(lines) == 2 and lines[1].endswith("stop process exit"), lines


def test_a_forked_child_s_exit_deletes_none_of_the_parent_s_boat_vms(tmp_path):
    marker = tmp_path / "marker"
    _run(BOAT, str(marker))
    lines = _lines(marker)
    assert lines[0] == "child exited", lines
    assert len(lines) == 2 and lines[1].endswith(" delete"), lines


def test_the_exit_drain_is_bound_to_the_process_that_imported_it(monkeypatch):
    from yeto.launch.pool import controller as rc

    calls = []
    monkeypatch.setattr(rc, "drain_active", lambda why: calls.append(why) or {})
    monkeypatch.setattr(rc, "_OWNER_PID", -1)  # as in a forked child
    rc._exit_drain()
    assert calls == []
    monkeypatch.setattr(rc, "_OWNER_PID", __import__("os").getpid())
    rc._exit_drain()
    assert calls == ["process exit"]


def test_the_undriven_banner_is_never_printed_by_a_forked_child(monkeypatch):
    import os
    import types

    from yeto.rl import up

    logs = []
    monkeypatch.setattr(up, "_log", logs.append)
    member = types.SimpleNamespace(ticket="t1")
    pool = types.SimpleNamespace(live=lambda: [member])
    run = types.SimpleNamespace(controller=types.SimpleNamespace(stopped=None, pools={"p": pool}))
    run._banner_pid = -1  # registered by another process: this is a child forked from it
    up.Run._undriven_banner(run)
    assert logs == []
    run._banner_pid = os.getpid()
    up.Run._undriven_banner(run)
    assert len(logs) == 1 and "STILL BILLING" in logs[0]
