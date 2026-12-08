"""Ownership stays with the session host: the host process, not an engine, is
the sampler whose identity the sandbox labels, the dispenser's lease and the buffer
carry, so an engine that restarts or is replaced changes none of them.

* Two engine restarts during trials: every trial container keeps the host's
  incarnation label (the one the sampler entry exports for its run) and the stale
  sweep removes none of them.
* An engine replacement longer than the dispenser lease: the host's renewal goes on
  while the pool waits for an engine, it still holds the position, no other sampler
  is given it, and the group is written once an engine is back. Once with injected
  clocks over four leases; once in real time with the dispenser's own renewal
  thread while the call waits in the pool."""
from __future__ import annotations

import json
import os
import threading
import time

import pytest

from tests.test_session_host_loader import _AgentEngine, _Clock, _pool
from yeto.rl.engine import engine_sampler_entry as entry
from yeto.rl.engine import store_dispense as sd
from yeto.rl.engine.host_loader import HostEnginePool
from yeto.rl.engine.sampler_resume import new_incarnation
from yeto.rl.engine.engine_pool import DOWN, UP
from yeto.rl.engine.sampler_engine import SamplingParams
from yeto.rl.engine.task_dispense import DISPENSE_POSITION_KEY
from yeto.sandbox import trial_labels as tl

HOST_INC = "host-inc-1"
SAMPLING = SamplingParams(max_tokens=2, temperature=1.0, n=1)


class _Docker:
    """The labelled containers of one sandbox host (sweep_stale's docker API)."""

    def __init__(self):
        self.rows: list[dict] = []
        self.removed: list[str] = []

    def run(self, labels):
        self.rows.append({"id": f"c{len(self.rows)}", "labels": {**labels, tl.PROJECT_KEY: labels[tl.TRIAL_KEY]}})

    def labelled_containers(self, keys, *filters, all_=False):
        return [dict(r) for r in self.rows if r["id"] not in self.removed]

    def remove(self, ids):
        self.removed += list(ids)

    def remove_networks(self, *filters):
        pass


def _restart(pool, engine, name):
    """The engine's node restarts its server: the pool takes it out on the failed
    probe, then readmits it."""
    engine.up = False
    pool.probe()
    assert pool.engine_states()[name]["state"] == DOWN
    engine.up = True
    pool.probe()
    assert pool.engine_states()[name]["state"] == UP


def test_engine_restarts_never_change_the_trial_labels_and_the_sweep_keeps_the_hosts_trials(monkeypatch):
    """The labels come from what the sampler entry exports for its run (its
    incarnation and sampler id, ``_member_incarnation_env``), not from the engines."""
    monkeypatch.setenv(tl.RUN_LABEL_ENV, "run-1")  # the launcher's run label
    for name in (tl.INCARNATION_ENV, tl.SHARD_ENV):
        monkeypatch.delenv(name, raising=False)
    incarnation = new_incarnation()  # what the sampler entry gives its run
    pool, engines = _pool("e0", "e1")
    docker = _Docker()
    labels = []
    with entry._member_incarnation_env(os.environ, incarnation, shard="host-0"):
        for k, restart in enumerate((None, "e0", "e1")):
            if restart is not None:
                _restart(pool, engines[restart], restart)
            assert pool.generate_tokens([[1, 2]], SAMPLING, affinity=f"trial-{k}")[0][0].token_ids
            labels.append(tl.trial_labels(f"trial-{k}"))
            docker.run(labels[-1])
            assert tl.sweep_stale(docker, tl.owner_from_env()) == 0
        assert {lab[tl.INC_KEY] for lab in labels} == {incarnation}
        assert {lab[tl.SHARD_KEY] for lab in labels} == {"host-0"}
        assert docker.removed == [] and pool.stats()["readmitted"] == 2  # both engines restarted
        # the sweep itself works: a container of an earlier host incarnation goes
        docker.run({**tl.trial_labels("old-trial"), tl.INC_KEY: "host-inc-0"})
        assert tl.sweep_stale(docker, tl.owner_from_env()) == 1 and docker.removed == ["c3"]
    assert tl.INCARNATION_ENV not in os.environ  # the entry restores the environment


class _ClockedDir(sd.DirObjects):
    """DirObjects with the server time of an object store from an injected clock:
    each key's LastModified and the listing's Date."""

    def __init__(self, root):
        super().__init__(root)
        self.now = 1_000_000.0
        self.stamps: dict[str, float] = {}
        self.lock = threading.Lock()

    def write(self, key, data):
        super().write(key, data)
        with self.lock:
            self.stamps[key] = self.now

    def create(self, key, data):
        created = super().create(key, data)
        if created:
            with self.lock:
                self.stamps[key] = self.now
        return created

    def list_meta(self, prefix, *, start_after="", end=""):
        keys, _ = super().list_meta(prefix, start_after=start_after, end=end)
        with self.lock:
            return [(k, self.stamps.get(k, 0.0)) for k, _ in keys], self.now


LEASE_S = 30.0


def _dispenser(path, objects, clock, holder, incarnation):
    cfg = {"backend": "store", "namespace": "run/dispense", "lease_s": LEASE_S, "max_redo": 1,
           "scan_s": 0.0, "max_scan_s": 0.0}
    return sd.StoreDispensedPrompts.open(path, cfg, store=objects, holder=holder, incarnation=incarnation,
                                         input_key="text", label_key=None, groups_per_round=1,
                                         task_key="metadata", renew=False, sleep=clock.sleep, clock=clock)


def _prompts(tmp_path):
    path = tmp_path / "prompts.jsonl"
    path.write_text(json.dumps({"text": "q0", "metadata": {"task_id": "t0"}}) + "\n")
    return path


@pytest.mark.parametrize("renewing", [True, False])
def test_an_engine_replacement_longer_than_the_lease_keeps_the_hosts_position(tmp_path, renewing):
    """The pool waits 4 leases for an engine; the host's renewal (its own thread in
    the sampler, driven here at the lease / 3 cadence) never stops, so no other
    sampler is given the position. Without renewal (the control) the same wait
    loses it: the clocks really pass the lease."""
    objects = _ClockedDir(tmp_path / "bucket")
    path = _prompts(tmp_path)
    clock = _Clock()
    host = _dispenser(path, objects, clock, "host-0", HOST_INC)
    other = _dispenser(path, objects, clock, "s-1", "j1")
    (item,) = host(0)
    slot = item.metadata[DISPENSE_POSITION_KEY]
    seen = {"renewed": 0, "taken": [], "holds": [], "last_renew": clock.now}
    engines: dict[str, _AgentEngine] = {}

    def tick(_n):
        objects.now = 1_000_000.0 + clock.now
        if renewing and clock.now - seen["last_renew"] >= host.renew_period():
            seen["renewed"] += host.renew()
            seen["last_renew"] = clock.now
        got, _ended = other._claim(1)
        seen["taken"] += got
        seen["holds"].append(host.still_holds(slot))
        if clock.now >= 4 * LEASE_S:  # the replacement node is up
            engines["e0"].up = True
            pool.probe()

    clock.on_sleep = tick
    pool, members = _pool("e0", clock=clock, wait_limit_s=900.0, poll_s=5.0)
    engines.update(members)
    engines["e0"].up = False
    pool.probe()
    assert pool.engine_states()["e0"]["state"] == DOWN
    out = pool.generate_tokens([[1, 2]], SAMPLING, affinity="trial-0")
    assert out[0][0].token_ids and pool.wait_s >= 4 * LEASE_S
    if renewing:
        assert seen["renewed"] >= 4 * 3 - 1 and seen["taken"] == [] and all(seen["holds"])
        host.written(0, [slot])
        (task,) = sd.status(objects, "run/dispense")["tasks"]
        assert task["state"] == "trained" and task["fails"] == {}
    else:
        assert seen["taken"] == [slot] and not host.still_holds(slot)


class _WallDir(_ClockedDir):
    """:class:`_ClockedDir` whose server time is the wall clock."""

    @property
    def now(self):
        return time.time()

    @now.setter
    def now(self, _value):
        pass


REAL_LEASE_S = 3.0
DOWN_S = 2.5 * REAL_LEASE_S


@pytest.mark.timeout(60)
@pytest.mark.parametrize("renewing", [True, False])
def test_the_hosts_renewal_thread_keeps_its_position_while_every_engine_is_down(tmp_path, renewing):
    """Real time: the host's dispenser renews on its own thread (``renew=True``) while
    a call waits in the pool for 2.5 leases with every engine down; another sampler
    scanning all along is never given the position. The control without the thread
    loses it."""
    objects = _WallDir(tmp_path / "bucket")
    path = _prompts(tmp_path)
    cfg = {"backend": "store", "namespace": "run/dispense", "lease_s": REAL_LEASE_S, "max_redo": 1,
           "scan_s": 0.0, "max_scan_s": 0.0}

    def dispenser(holder, incarnation, renew):
        return sd.StoreDispensedPrompts.open(path, cfg, store=objects, holder=holder, incarnation=incarnation,
                                             input_key="text", label_key=None, groups_per_round=1,
                                             task_key="metadata", renew=renew)

    host = dispenser("host-0", HOST_INC, renewing)
    other = dispenser("s-1", "j1", False)
    (item,) = host(0)
    slot = item.metadata[DISPENSE_POSITION_KEY]
    engine = _AgentEngine("e0")
    pool = HostEnginePool({"e0": engine}, probe_interval_s=None, health_failures=1, threaded=False,
                          wait_limit_s=60.0, poll_s=0.1)
    pool.start(None, 0)
    engine.up = False
    pool.probe()
    assert pool.up_ids() == []
    seen = {"taken": [], "holds": []}
    renewals = getattr(host, "_renewals", 0)

    def outage():  # every engine is down for DOWN_S; another sampler scans all along
        ends = time.monotonic() + DOWN_S
        while time.monotonic() < ends:
            got, _ended = other._claim(1)
            seen["taken"] += got
            seen["holds"].append(host.still_holds(slot))
            time.sleep(0.25)
        engine.up = True
        pool.probe()

    side = threading.Thread(target=outage, daemon=True)
    side.start()
    try:
        out = pool.generate_tokens([[1, 2]], SAMPLING, affinity="trial-0")  # waits in the pool
        side.join(30)
        assert out[0][0].token_ids and pool.wait_s >= 2 * REAL_LEASE_S
        if renewing:
            assert host._renewer is not None and host._renewer.is_alive()
            assert host._renewals - renewals >= 4  # the thread renewed during the wait (lease / 3 cadence)
            assert seen["taken"] == [] and all(seen["holds"])
        else:
            assert seen["taken"] == [slot] and not host.still_holds(slot)
    finally:
        pool.stop()
        host.close()
        other.close()
