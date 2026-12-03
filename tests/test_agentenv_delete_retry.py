"""A trial whose microVM delete fails (an AgentENV gateway outage) must not leave the
microVM running until its TTL: the delete is retried with a backoff, a delete still
failing is remembered and retried by the process sweeper and at pool close, and the
sweeper deletes this incarnation's microVMs no trial holds (never a fresh one, never
another run's, shard's or incarnation's). Fakes only; no gateway is contacted."""

from __future__ import annotations

import asyncio
import logging

import pytest

from tests.test_harbor_agentenv import FakeAgentenv, _sandbox
from yeto.rl.harness.harbor import agentenv_labels as al
from yeto.rl.harness.harbor import agentenv_sandbox as asb
from yeto.rl.harness.harbor.agentenv_client import AgentenvError, AgentenvQuota
from yeto.rl.harness.harbor.agentenv_pool import AgentenvSandboxPool
from yeto.rl.harness.harbor.agentenv_sandbox import SandboxSpec

ENV = {"YETO_SANDBOX_RUN_LABEL": "run-a", "YETO_SANDBOX_SHARD": "run-a-1", "YETO_SAMPLER_INCARNATION": "inc-1"}
OWN = {"yeto_run": "run-a", "yeto_shard": "run-a-1", "yeto_inc": "inc-1"}
NOW = 1_000_000.0


@pytest.fixture(autouse=True)
def _fresh_tracker(monkeypatch):
    monkeypatch.setattr(asb, "_TRACKER", asb._Tracker())
    monkeypatch.setenv(asb.SWEEP_INTERVAL_ENV, "0")  # no background thread in tests


class FlakyDelete(FakeAgentenv):
    """The gateway refuses the first ``failures`` deletes (``upstream unavailable``)."""

    def __init__(self, failures: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self.failures = failures
        self.attempts = 0

    def delete(self, sandbox_id: str) -> None:
        self.attempts += 1
        if self.failures > 0:
            self.failures -= 1
            raise AgentenvError("agentenv delete failed: SandboxUnreachableException: upstream unavailable")
        super().delete(sandbox_id)


def _started(fake: FakeAgentenv):
    box = _sandbox(fake)
    asyncio.run(box.start(SandboxSpec(template="img")))
    return box


def test_a_delete_that_fails_for_a_moment_is_retried_with_a_backoff():
    fake = FlakyDelete(failures=2)
    box = _started(fake)
    slept = []

    async def sleep(seconds):
        slept.append(seconds)

    box._sleep = sleep
    asyncio.run(box.close())
    assert fake.deleted == ["sb_1"] and fake.attempts == 3
    assert slept == [asb.DELETE_BACKOFF_S, asb.DELETE_BACKOFF_S * 2]
    assert asb.undeleted_ids() == [] and asb._TRACKER.snapshot()[0] == set()


def test_a_delete_that_keeps_failing_is_remembered_and_retried_later():
    fake = FlakyDelete(failures=asb.DELETE_ATTEMPTS)
    box = _started(fake)
    asyncio.run(box.close())  # never raises: the trial is unwinding
    assert fake.attempts == asb.DELETE_ATTEMPTS and fake.deleted == []
    assert asb.undeleted_ids() == ["sb_1"] and box.sandbox_id is None
    assert asb.retry_undeleted() == ["sb_1"]  # the gateway is back
    assert fake.deleted == ["sb_1"] and asb.undeleted_ids() == []


def test_the_pool_close_retries_failed_deletes_once_and_lists_the_rest_critical(caplog):
    fake = FlakyDelete(failures=100)
    box = _started(fake)
    asyncio.run(box.close())
    pool = AgentenvSandboxPool(fake, AgentenvQuota(2, 30))
    with caplog.at_level(logging.CRITICAL):
        asyncio.run(pool.close())
    assert asb.undeleted_ids() == ["sb_1"]
    assert any(r.levelno == logging.CRITICAL and "sb_1" in r.getMessage() for r in caplog.records)
    fake.failures = 0
    assert pool.close_now() == 0 and asb.undeleted_ids() == [] and fake.deleted == ["sb_1"]


def test_a_released_non_reusable_sandbox_with_a_failing_delete_is_still_retried():
    fake = FlakyDelete(failures=asb.DELETE_ATTEMPTS)
    pool = AgentenvSandboxPool(fake, AgentenvQuota(2, 30))

    async def trial():
        box = await pool.acquire(SandboxSpec(template="img"), name="t__env", sleep=asb.asyncio.sleep,
                                 poll_interval_s=0.0)
        box._sleep = lambda _s: asyncio.sleep(0)
        await pool.release(box, reusable=False)  # a trial whose exec hit SandboxUnreachable

    asyncio.run(trial())
    assert asb.undeleted_ids() == ["sb_1"]
    assert asb.sweep_once(object(), environ=ENV) == ["sb_1"] and fake.deleted == ["sb_1"]


class Listing:
    def __init__(self, rows):
        self.rows, self.deleted, self.queries = rows, [], []

    def list_sandboxes(self, metadata):
        self.queries.append(metadata)
        return self.rows  # a gateway that ignores the filter: every row is checked again

    def delete(self, sandbox_id):
        self.deleted.append(sandbox_id)


def _row(sid, meta, age_s, name=None):
    meta = {**meta, **({"yeto_name": name} if name else {})}
    return al.Listed(sid, meta, "running", None if age_s is None else NOW - age_s)


def test_the_untracked_sweep_deletes_only_this_incarnations_old_untracked_microvms():
    rows = [
        _row("leaked", OWN, 1800, "t1__env"),
        _row("held", OWN, 1800, "t2__env"),                       # a trial or the pool holds it
        _row("fresh", OWN, 60, "t3__env"),                        # younger than the grace
        _row("no-start", OWN, None, "t4__env"),                   # age unknown: never
        _row("creating", OWN, 1800, "t5__env"),                   # its create is in flight
        _row("old-inc", {**OWN, "yeto_inc": "inc-0"}, 1800),      # sweep_stale's job, not this one
        _row("other-shard", {**OWN, "yeto_shard": "run-a-0"}, 1800),
        _row("other-run", {**OWN, "yeto_run": "run-b"}, 1800),
        _row("user", {"owner": "someone"}, 1800),
        _row("bare", {}, 1800),
    ]
    client, events = Listing(rows), []
    deleted = al.sweep_untracked(client, al.owner_from_env(ENV), tracked_ids={"held"},
                                 creating_names={"t5__env"}, grace_s=900, now=NOW,
                                 emit=lambda e, **f: events.append((e, f)))
    assert deleted == ["leaked"] and client.deleted == ["leaked"]
    assert client.queries == [OWN]
    assert events == [("rl_sandbox_untracked_removed",
                       {"provider": "agentenv", "shard": "run-a-1", "removed": 1, "found": 1})]
    # no incarnation (or no owner): nothing can be told apart, nothing is deleted
    assert al.sweep_untracked(client, al.Owner("run-a", "run-a-1", ""), tracked_ids=(), creating_names=(),
                              grace_s=0, now=NOW) == []
    assert al.sweep_untracked(client, None, tracked_ids=(), creating_names=(), grace_s=0, now=NOW) == []


def test_the_sweep_never_takes_a_microvm_whose_create_has_not_returned(monkeypatch):
    """The race: the gateway lists a new microVM before its create call returns its id.
    Its name is tracked from before the create, so even a zero grace leaves it alone."""
    for key, value in ENV.items():
        monkeypatch.setenv(key, value)
    swept = []

    class Racing(FakeAgentenv):
        def create(self, **kwargs):
            sid = super().create(**kwargs)
            row = al.Listed(sid, {**kwargs["metadata"]}, "running", NOW - 10_000)
            swept.extend(asb.sweep_once(Listing([row]), now=NOW, grace_s=0, environ=ENV))
            return sid

    fake = Racing()
    box = _started(fake)
    assert swept == [] and box.sandbox_id == "sb_1"
    # once created it is tracked by id: still never swept while the trial holds it
    row = al.Listed("sb_1", {**OWN, "yeto_name": "task__abc__env"}, "running", NOW - 10_000)
    assert asb.sweep_once(Listing([row]), now=NOW, grace_s=0, environ=ENV) == []
    asyncio.run(box.close())
    assert asb._TRACKER.snapshot() == (set(), set(), {})


def test_parse_listing_reads_started_at():
    rows = al.parse_listing([{"sandboxID": "a", "metadata": {}, "startedAt": "2026-11-30T21:17:11.042958415Z"},
                             {"sandboxID": "b", "metadata": {}, "startedAt": "2026-11-30T21:16:33Z"},
                             {"sandboxID": "c", "metadata": {}, "startedAt": "junk"},
                             {"sandboxID": "d", "metadata": {}}])
    assert rows[0].started_at == pytest.approx(1796073431.042958, abs=1e-3)
    assert rows[1].started_at == 1796073393.0
    assert rows[2].started_at is None and rows[3].started_at is None


class BlackHole(FakeAgentenv):
    """A gateway that stops answering after the start: every call blocks in its thread
    (until ``release`` is set at the end of the test, so no thread outlives it)."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        import threading

        self.dark = False
        self.release = threading.Event()
        self.calls: list[str] = []

    def _hang(self, what: str) -> None:
        self.calls.append(what)
        self.release.wait(30)

    def start_command(self, sandbox_id, command, **kw):
        if self.dark:
            self._hang("start_command")
        return super().start_command(sandbox_id, command, **kw)

    def command_status(self, sandbox_id, process_id):
        if self.dark:
            self._hang("command_status")
        return super().command_status(sandbox_id, process_id)

    def stop_command(self, sandbox_id, process_id):
        if self.dark:
            self._hang("stop_command")
        super().stop_command(sandbox_id, process_id)

    def usage_seconds(self, sandbox_id):
        if self.dark:
            self._hang("usage_seconds")
        return None

    def delete(self, sandbox_id):
        if self.dark:
            self._hang("delete")
        super().delete(sandbox_id)


@pytest.mark.parametrize("stage", ["command_status", "start_command"])
def test_close_returns_within_its_bound_against_a_black_holed_gateway(monkeypatch, stage):
    """The gateway stops answering mid-trial: the compose down (whose status call blocks
    until the command ends, or whose start never returns) and the delete each hit their
    own bound, close() returns within close_bound_s, and the microVM it could not delete
    is recorded for the retry (undeleted_ids) instead of being forgotten."""
    import time

    monkeypatch.setattr(asb, "_COMPOSE_DOWN_TIMEOUT_S", 0.3)
    monkeypatch.setattr(asb, "CLOSE_DOWN_GRACE_S", 0.2)
    monkeypatch.setattr(asb, "CLOSE_DELETE_TIMEOUT_S", 0.4)
    monkeypatch.setattr(asb, "STOP_COMMAND_TIMEOUT_S", 0.1)
    monkeypatch.setattr(asb, "USAGE_READ_TIMEOUT_S", 0.1)
    fake = BlackHole()
    box = _started(fake)
    sandbox_id = box.sandbox_id
    box._compose_project = "yeto-web-1"  # a compose project was brought up
    if stage == "command_status":  # the down's command starts, its status call never returns
        fake.start_command = lambda sandbox_id, command, **kw: FakeAgentenv.start_command(fake, sandbox_id, command, **kw)
    fake.dark = True

    async def timed_close() -> float:
        began = time.monotonic()
        try:
            await box.close()
            return time.monotonic() - began
        finally:
            fake.release.set()  # let the blocked client threads end (asyncio.run joins them)

    took = asyncio.run(timed_close())
    assert took < asb.close_bound_s() + 0.5, took
    assert stage in fake.calls
    assert asb.undeleted_ids() == [sandbox_id] and box.sandbox_id is None
    assert asb.held_count() == 1  # still counted as held: it may run until the retry deletes it


def test_an_exec_timeout_holds_when_the_status_call_blocks(monkeypatch):
    """The client's status call may block until the command ends (the SDK's wait); the
    exec's timeout still fires and the command is stopped."""
    import time

    monkeypatch.setattr(asb, "STOP_COMMAND_TIMEOUT_S", 0.1)
    fake = BlackHole()
    box = _started(fake)
    fake.start_command = lambda sandbox_id, command, **kw: FakeAgentenv.start_command(fake, sandbox_id, command, **kw)
    fake.dark = True

    async def timed_exec() -> float:
        began = time.monotonic()
        try:
            with pytest.raises(RuntimeError, match="timed out after 0.2 seconds"):
                await box.vm_exec("sleep 999", timeout_s=0.2)
            return time.monotonic() - began
        finally:
            fake.release.set()

    assert asyncio.run(timed_exec()) < 2.0
    assert "command_status" in fake.calls
