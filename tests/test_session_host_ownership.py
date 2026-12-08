"""Ownership stays with the session host (D7): the host process, not an engine, is
the sampler whose identity the sandbox labels, the dispenser's lease and the buffer
carry, so an engine that restarts or is replaced changes none of them.

* Two engine restarts during trials: every trial container keeps the host's
  incarnation label and the stale sweep removes none of them.
* An engine replacement longer than the dispenser lease: the host's renewal goes on
  while the pool waits for an engine, it still holds the position, no other sampler
  is given it, and the group is written once an engine is back.

Injected clocks (the pool's waits and the store's server time), no real sleep."""
from __future__ import annotations

import json
import threading

import pytest

from tests.test_session_host_loader import _AgentEngine, _Clock, _pool
from yeto.rl.engine import store_dispense as sd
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


def _restart(pool, engine, name, incarnation):
    """The engine's node restarts its server (a new engine incarnation): the pool
    takes it out on the failed call or probe, then readmits it."""
    engine.up = False
    pool.probe()
    assert pool.engine_states()[name]["state"] == DOWN
    engine.incarnation = incarnation
    engine.up = True
    pool.probe()
    assert pool.engine_states()[name]["state"] == UP


def test_engine_restarts_never_change_the_trial_labels_and_the_sweep_keeps_the_hosts_trials(monkeypatch):
    monkeypatch.setenv(tl.RUN_LABEL_ENV, "run-1")
    monkeypatch.setenv(tl.SHARD_ENV, "host-0")
    monkeypatch.setenv(tl.INCARNATION_ENV, HOST_INC)
    pool, engines = _pool("e0", "e1")
    for name, engine in engines.items():
        engine.incarnation = f"{name}-inc-0"
    docker = _Docker()
    labels = []
    for k, restart in enumerate((None, ("e0", "e0-inc-1"), ("e1", "e1-inc-1"))):
        if restart is not None:
            _restart(pool, engines[restart[0]], *restart)
        assert pool.generate_tokens([[1, 2]], SAMPLING, affinity=f"trial-{k}")[0][0].token_ids
        labels.append(tl.trial_labels(f"trial-{k}"))
        docker.run(labels[-1])
        assert tl.sweep_stale(docker, tl.owner_from_env()) == 0
    assert {lab[tl.INC_KEY] for lab in labels} == {HOST_INC}
    assert {lab[tl.SHARD_KEY] for lab in labels} == {"host-0"}
    assert {e.incarnation for e in engines.values()} == {"e0-inc-1", "e1-inc-1"}  # both engines restarted
    assert docker.removed == [] and pool.stats()["readmitted"] == 2
    # the sweep itself works: a container of an earlier host incarnation goes
    docker.run({**tl.trial_labels("old-trial"), tl.INC_KEY: "host-inc-0"})
    assert tl.sweep_stale(docker, tl.owner_from_env()) == 1 and docker.removed == ["c3"]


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
