"""``SdkAgentenvClient.command_status`` never parks a caller thread on a stream that does
not end (12-07: a validate process hung at exit for 30+ min on a deleted microVM's
``CommandHandle.wait``). Fake ``e2b`` only."""

from __future__ import annotations

import subprocess
import sys
import textwrap
import threading
import time
import types
from pathlib import Path

import pytest

from yeto.rl.harness.harbor import agentenv_client as ac


class _NotFoundException(Exception):
    pass


class _CommandExitException(Exception):
    def __init__(self, exit_code, stdout="", stderr=""):
        super().__init__(f"exit {exit_code}")
        self.exit_code, self.stdout, self.stderr = exit_code, stdout, stderr


class _Info:
    def __init__(self, state="running"):
        self.state = state


class _FakeSandbox:
    info: object = _Info()
    lookups = 0

    @classmethod
    def get_info(cls, sandbox_id, **opts):
        cls.lookups += 1
        if isinstance(cls.info, BaseException):
            raise cls.info
        return cls.info


class _Handle:
    """A background command whose ``wait`` returns ``result`` once ``release`` is set
    (never, unless a test sets it), as the SDK's bidi stream of a deleted microVM."""

    def __init__(self, result=None, error=None, blocked=True):
        self.release = threading.Event()
        if not blocked:
            self.release.set()
        self.result, self.error = result, error
        self.disconnected = False

    def wait(self):
        self.release.wait()
        if self.error is not None:
            raise self.error
        return self.result

    def disconnect(self):
        self.disconnected = True


@pytest.fixture
def client(monkeypatch):
    e2b = types.ModuleType("e2b")
    e2b.Sandbox = _FakeSandbox
    e2b.CommandExitException = _CommandExitException
    monkeypatch.setitem(sys.modules, "e2b", e2b)
    _FakeSandbox.info, _FakeSandbox.lookups = _Info(), 0
    c = ac.SdkAgentenvClient(api_key="k", api_url="http://gw.test", sandbox_url="http://gw.test")
    c._wait_slice_s = 0.05
    return c


def _status(c, sid="sb-1", pid=7, within=2.0):
    t0 = time.monotonic()
    out = c.command_status(sid, pid)
    assert time.monotonic() - t0 < within
    return out


def test_finished_command_is_returned_and_cached(client):
    client._handles[("sb-1", 7)] = _Handle(types.SimpleNamespace(exit_code=0, stdout="ok", stderr=""), blocked=False)
    first = _status(client)
    assert (first.running, first.exit_code, first.stdout) == (False, 0, "ok")
    assert _status(client) is first and ("sb-1", 7) not in client._handles


def test_nonzero_exit_is_a_status_not_an_error(client):
    client._handles[("sb-1", 7)] = _Handle(error=_CommandExitException(3, "", "boom"), blocked=False)
    got = _status(client)
    assert (got.running, got.exit_code, got.stderr) == (False, 3, "boom")


def test_other_wait_errors_propagate(client):
    client._handles[("sb-1", 7)] = _Handle(error=RuntimeError("stream reset"), blocked=False)
    with pytest.raises(RuntimeError, match="stream reset"):
        _status(client)


def test_a_wait_that_never_ends_answers_running_within_the_slice(client):
    handle = _Handle(types.SimpleNamespace(exit_code=0, stdout="late", stderr=""))
    client._handles[("sb-1", 7)] = handle
    for _ in range(3):  # the same waiter thread is polled, not a new wait per call
        assert _status(client, within=1.0).running is True
    assert len(client._waiters) == 1 and _FakeSandbox.lookups == 0  # probe interval not reached
    handle.release.set()
    deadline = time.monotonic() + 2.0
    while (got := _status(client)).running and time.monotonic() < deadline:
        pass
    assert (got.running, got.stdout) == (False, "late") and not client._waiters


def test_deleted_sandbox_raises_instead_of_waiting_for_ever(client):
    """The microVM was deleted under the command: its stream never ends; the probe
    says it is gone and command_status raises (the trial fails, nothing hangs)."""
    client._probe_interval_s = 0.0
    handle = _Handle()
    client._handles[("sb-1", 7)] = handle
    _FakeSandbox.info = _NotFoundException("sandbox sb-1 not found")
    with pytest.raises(ac.AgentenvError, match="sb-1 is gone while command 7 ran"):
        _status(client)
    assert handle.disconnected and not client._waiters and ("sb-1", 7) not in client._handles


@pytest.mark.parametrize("info", [_Info("running"), ConnectionError("gateway reset"), RuntimeError("HTTP 502")])
def test_a_live_sandbox_or_a_failed_lookup_keeps_waiting(client, info):
    """Only a lookup that says the microVM does not exist ends the wait: a gateway
    hiccup is not a deletion."""
    client._probe_interval_s = 0.0
    client._handles[("sb-1", 7)] = _Handle()
    _FakeSandbox.info = info
    assert _status(client).running is True and _FakeSandbox.lookups == 1


def test_killed_state_is_gone(client):
    client._probe_interval_s = 0.0
    client._handles[("sb-1", 7)] = _Handle()
    _FakeSandbox.info = _Info("killed")
    with pytest.raises(ac.AgentenvError, match="state killed"):
        _status(client)


def test_delete_and_stop_drop_the_waiter(client, monkeypatch):
    client._handles[("sb-1", 7)] = h7 = _Handle()
    client._handles[("sb-1", 8)] = types.SimpleNamespace(kill=lambda: None, wait=threading.Event().wait)
    assert _status(client, pid=7).running and _status(client, pid=8).running
    client.stop_command("sb-1", 8)
    assert ("sb-1", 8) not in client._waiters
    monkeypatch.setattr(_FakeSandbox, "kill", classmethod(lambda cls, sandbox_id, **o: None), raising=False)
    exc = types.ModuleType("e2b.exceptions")
    exc.SandboxException = type("SandboxException", (Exception,), {})
    monkeypatch.setitem(sys.modules, "e2b.exceptions", exc)
    client.delete("sb-1")
    assert not client._waiters and h7.disconnected


CHILD = textwrap.dedent("""
    import asyncio, sys, threading, types
    e2b = types.ModuleType("e2b")
    class Sandbox:
        @classmethod
        def get_info(cls, sandbox_id, **opts):
            return types.SimpleNamespace(state="running")
    e2b.Sandbox = Sandbox
    e2b.CommandExitException = type("CommandExitException", (Exception,), {})
    sys.modules["e2b"] = e2b
    from yeto.rl.harness.harbor import agentenv_client as ac
    c = ac.SdkAgentenvClient(api_key="k", api_url="http://gw.test", sandbox_url="http://gw.test")
    c._wait_slice_s = 0.5
    c._handles[("sb-1", 7)] = types.SimpleNamespace(wait=threading.Event().wait)  # never returns

    async def main():
        # as vm_exec: the status call in the loop's default executor, bounded by wait_for
        try:
            await asyncio.wait_for(asyncio.to_thread(c.command_status, "sb-1", 7), 0.2)
        except asyncio.TimeoutError:
            print("timed out", flush=True)

    asyncio.run(main())
    print("done", flush=True)
""")


def test_process_exits_although_a_command_stream_never_ends():
    """The P10 hang end to end: a status call parked on a stream that never ends must
    not hold ``asyncio.run``'s executor shutdown or the interpreter's exit."""
    root = Path(__file__).resolve().parents[1]
    t0 = time.monotonic()
    proc = subprocess.run([sys.executable, "-c", CHILD], cwd=root, capture_output=True, text=True, timeout=60,
                          env={"PYTHONPATH": str(root), "PATH": "/usr/bin:/bin"})
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.split() == ["timed", "out", "done"]
    assert time.monotonic() - t0 < 30
