"""The node agent's forward never leaves an ssh behind and never starts on a held port.

A killed forward used to leave its ssh child running (an orphan whose sshd session on
the far side kept the forwarded port), and every later forward failed to bind. Now ssh
runs in its own process group, stopped by its recorded PID when the loop ends, and the
forwarded ports are checked before each start (a held one names its holder).
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from yeto.launch import agentic_node_agent as agent


def test_forward_specs_and_the_probe_command():
    argv = ["ssh", "-N", "-F", "/r/config", "-R", "127.0.0.1:18080:127.0.0.1:18080", "-L9000:db:5432", "relay"]
    assert agent.forward_specs(argv) == [("remote", "127.0.0.1", 18080), ("local", None, 9000)]
    probe = agent._probe_argv(argv, "ss -Hltnp")
    assert probe == ["ssh", "-F", "/r/config", "relay", "ss -Hltnp"]


def test_a_held_local_port_is_reported_with_its_holder_and_ssh_is_not_started(tmp_path):
    with socket.socket() as held:
        held.bind(("127.0.0.1", 0))
        held.listen(1)
        port = held.getsockname()[1]
        argv = ["ssh", "-N", "-L", f"127.0.0.1:{port}:127.0.0.1:80", "box"]
        found = agent.forward_port_holders(argv)
        assert [(h["side"], h["port"]) for h in found] == [("local", port)]
        assert str(os.getpid()) in found[0]["holder"] or "unknown" in found[0]["holder"]
        events, started, sleeps = tmp_path / "t.jsonl", [], []
        agent.tunnel_loop(argv, events, popen=lambda *a, **k: started.append(a), sleep=sleeps.append,
                          clock=iter(range(0, 1000, 7)).__next__, max_attempts=2)
    assert started == [] and sleeps == [2.0, 4.0]  # backs off, never starts on the held port
    recs = [json.loads(line) for line in events.read_text().splitlines()]
    assert [r["state"] for r in recs] == ["port_busy", "port_busy"] and recs[0]["port"] == port


def test_a_remote_port_held_by_an_old_sshd_session_is_named():
    calls = []

    def run(argv, **kw):
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout='LISTEN 0 128 127.0.0.1:18080 0.0.0.0:* '
                                                   'users:(("sshd",pid=4242,fd=9))\n')

    argv = ["ssh", "-N", "-F", "/r/config", "-R", "127.0.0.1:18080:127.0.0.1:18080", "relay"]
    (held,) = agent.forward_port_holders(argv, run=run)
    assert held == {"side": "remote", "port": 18080,
                    "holder": 'LISTEN 0 128 127.0.0.1:18080 0.0.0.0:* users:(("sshd",pid=4242,fd=9))'}
    assert calls[0][:4] == ["ssh", "-F", "/r/config", "relay"] and "sport = :18080" in calls[0][-1]
    free = agent.forward_port_holders(argv, run=lambda a, **k: SimpleNamespace(returncode=1, stdout=""))
    assert free == []


def test_the_loop_stops_ssh_s_process_group_when_it_is_terminated(tmp_path):
    """SIGTERM reaches the loop while the forward is up (the handler raises SystemExit):
    the ssh child's whole process group is stopped by its recorded PID on the way out."""
    signals = []

    class Proc:
        pid = 4321
        returncode = None

        def __init__(self):
            self.waits = 0

        def wait(self, timeout=None):
            self.waits += 1
            if self.waits == 1:
                raise subprocess.TimeoutExpired("ssh", timeout)  # still up after settle_s
            if self.waits == 2:
                agent._terminate(signal.SIGTERM, None)  # the signal arrives during the long wait
            return 0

    procs, kwargs = [], []

    def popen(argv, **kw):
        kwargs.append(kw)
        procs.append(Proc())
        return procs[-1]

    with pytest.raises(SystemExit) as stop:
        agent.tunnel_loop(["ssh", "-N", "box"], tmp_path / "t.jsonl", popen=popen, sleep=lambda s: None,
                          holders=None, killpg=lambda pid, sig: signals.append((pid, sig)), max_attempts=3)
    assert stop.value.code == 128 + signal.SIGTERM
    assert kwargs[0]["start_new_session"] is True and len(procs) == 1
    assert signals[0] == (4321, signal.SIGTERM)


@pytest.mark.skipif(sys.platform == "win32", reason="process groups")
def test_stop_child_ends_the_ssh_and_what_it_started(tmp_path):
    """A real child in its own session that started a grandchild: both are gone after
    stop_child, and nothing outside that process group is signalled."""
    pidfile = tmp_path / "grandchild.pid"
    code = ("import subprocess, sys, time; "
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
            f"open({str(pidfile)!r}, 'w').write(str(p.pid)); time.sleep(60)")
    proc = subprocess.Popen([sys.executable, "-c", code], start_new_session=True)
    try:
        deadline = time.monotonic() + 10
        while not pidfile.exists() or not pidfile.read_text():
            assert time.monotonic() < deadline
            time.sleep(0.02)
        grandchild = int(pidfile.read_text())
        agent.stop_child(proc, grace_s=5)
        assert proc.poll() is not None
        deadline = time.monotonic() + 5
        while True:
            try:
                os.kill(grandchild, 0)
            except ProcessLookupError:
                break
            try:  # reaped by init, or a zombie of the dead child: either way it no longer runs
                state = subprocess.run(["ps", "-o", "stat=", "-p", str(grandchild)], capture_output=True,
                                       text=True).stdout.strip()
            except OSError:
                state = ""
            if not state or state.startswith("Z"):
                break
            assert time.monotonic() < deadline, "the grandchild outlived its forward"
            time.sleep(0.05)
    finally:
        if proc.poll() is None:
            os.kill(proc.pid, signal.SIGKILL)
            proc.wait()
