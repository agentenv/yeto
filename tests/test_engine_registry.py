"""Engine registration (yeto.rl.engine.engine_registry): the engine agent's record in
the member store (join, beat, leave) and the session host's poll that adds engines to
its pool and takes them out (left, gone, stale), with every record that would point
the host anywhere but the loopback ends of its engine tunnels refused.

Local stores, fake engines and an injected clock: no network, no machine."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from tests.test_engine_agent import _spec
from tests.test_rl_engine_pool import _Clock, _Engine
from yeto.rl.engine import engine_agent_entry as entry
from yeto.rl.engine import engine_registry as reg
from yeto.rl.engine.engine_pool import DOWN, UP, BY_EXTERNAL, EnginePool
from yeto.rl.engine.resume import store_for
from yeto.rl.engine.session_host import EngineEntry, EnginePorts

PORTS = EnginePorts(vllm_ports=(31000, 31015), agent_ports=(32000, 32015))


class Wall:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def _store(tmp_path):
    root = tmp_path / "store"
    root.mkdir(parents=True, exist_ok=True)
    return store_for(str(root))


def _record(engine_id="nc-0", incarnation="aa11", *, k=0, state=reg.UP, beat=0, at=1_000_000.0, **over):
    doc = {"engine_id": engine_id, "incarnation": incarnation, "vllm": f"http://127.0.0.1:{31000 + k}",
           "agent": f"http://127.0.0.1:{32000 + k}", "state": state, "joined_at": at, "heartbeat_at": at,
           "beat": beat, "left_at": None, "leave_reason": None}
    doc.update(over)
    return doc


def _put(store, doc):
    from yeto.rl.engine.sampler_resume import _put_record

    _put_record(store, reg.record_key(doc["engine_id"], doc["incarnation"]), doc)


class FakePool:
    """Records the registry's calls; ``fail_adds`` raise from the next adds."""

    def __init__(self):
        self.calls: list[tuple] = []
        self.fail_adds = 0

    def add(self, engine_id, engine, *, start=True):
        if self.fail_adds:
            self.fail_adds -= 1
            raise RuntimeError("attach timed out")
        self.calls.append(("add", engine_id, engine.entry.vllm, engine.entry.agent))

    def mark_down(self, engine_id, reason):
        self.calls.append(("down", engine_id, reason))


class Built:
    def __init__(self, record):
        self.entry = record.entry


def _registry(store, pool=None, *, clock=None, wall=None, events=None, **kw):
    clock = clock or _Clock()
    wall = wall or Wall()
    events = [] if events is None else events
    registry = reg.EngineRegistry(store, Built, ports=PORTS, clock=clock, wall=wall, threaded=False,
                                  emit=lambda event, **fields: events.append({"event": event, **fields}),
                                  stale_s=60, retry_s=30, poll_s=5, **kw)
    if pool is not None:
        registry.attach(pool)
    return registry, clock, wall, events


# ------------------------------------------------------------------ the agent's side
def test_the_agent_registers_after_its_start_beats_and_leaves_when_stopped(tmp_path):
    spec = _spec(tmp_path)
    spec["engine_agent"]["register"] = {"vllm": "http://127.0.0.1:31003", "agent": "http://127.0.0.1:32003",
                                        "heartbeat_s": 0.05}
    store = store_for(spec["store"])
    stop, bound, codes = threading.Event(), {}, []
    thread = threading.Thread(target=lambda: codes.append(entry.run(
        spec, environ={}, incarnation="inc7", stop=stop, resource_sampler=lambda emit: None,
        on_server=lambda server, agent: bound.update(agent=agent))), daemon=True)
    thread.start()
    key = reg.record_key("e0", "inc7")
    path = Path(spec["store"]) / key
    deadline = time.monotonic() + 10
    while (not path.exists() or json.loads(path.read_text())["beat"] < 2) and time.monotonic() < deadline:
        time.sleep(0.02)
    live = reg.EngineRecord.parse(json.loads(path.read_text()), ports=PORTS)
    assert live.state == reg.UP and live.beat >= 2 and bound["agent"].state()["checked"]
    assert (live.vllm, live.agent, live.engine_id, live.incarnation) == (
        "http://127.0.0.1:31003", "http://127.0.0.1:32003", "e0", "inc7")
    stop.set()
    thread.join(10)
    assert codes == [0]
    (key_read, doc), = reg.read_records(store)
    assert key_read == key and doc["state"] == reg.LEFT and doc["leave_reason"] == "stopped"
    tape = tmp_path / "tapes" / "agent.inc7.jsonl"
    events = [json.loads(line)["event"] for line in tape.read_text().splitlines()]
    # registered only once the engine started checked, deregistered at the stop
    assert events.index("rl_engine_agent_start") < events.index(reg.AGENT_REGISTERED_EVENT)
    assert reg.AGENT_DEREGISTERED_EVENT in events


def test_an_agent_without_register_writes_no_record(tmp_path):
    spec = _spec(tmp_path)
    stop, codes = threading.Event(), []
    thread = threading.Thread(target=lambda: codes.append(entry.run(
        spec, environ={}, incarnation="inc8", stop=stop, resource_sampler=lambda emit: None)), daemon=True)
    thread.start()
    tape = tmp_path / "tapes" / "agent.inc8.jsonl"
    deadline = time.monotonic() + 10
    while (not tape.exists() or "rl_engine_agent_start" not in tape.read_text()) and time.monotonic() < deadline:
        time.sleep(0.02)
    stop.set()
    thread.join(10)
    assert codes == [0] and reg.read_records(store_for(spec["store"])) == []


@pytest.mark.parametrize("register, match", [
    ({"vllm": "http://0.0.0.0:31000", "agent": "http://127.0.0.1:32000"}, "http://127.0.0.1:<port>"),
    ({"vllm": "http://10.1.2.3:31000", "agent": "http://127.0.0.1:32000"}, "http://127.0.0.1:<port>"),
    ({"vllm": "https://127.0.0.1:31000", "agent": "http://127.0.0.1:32000"}, "http://127.0.0.1:<port>"),
    ({"vllm": "http://127.0.0.1:31000", "agent": "http://127.0.0.1:31000"}, "same port"),
    ({"vllm": "http://127.0.0.1:31000", "agent": "http://127.0.0.1:32000", "heartbeat_s": 0}, "heartbeat_s"),
    ({"vllm": "http://127.0.0.1:31000", "agent": "http://127.0.0.1:32000", "beat": 1}, "unknown keys"),
])
def test_a_register_section_that_names_anything_but_the_loopback_is_refused(tmp_path, register, match):
    spec = _spec(tmp_path)
    spec["engine_agent"]["register"] = register
    with pytest.raises(entry.AgentSpecError, match=match):
        entry.check_agent_spec(spec)


def test_a_failed_store_write_is_an_event_and_the_next_beat_writes_again():
    events = []

    class Flaky:
        def __init__(self):
            self.objects, self.fail, self.data = self, 1, {}

        def write(self, key, data):
            if self.fail:
                self.fail -= 1
                raise OSError("store unreachable")
            self.data[key] = json.loads(data)

    store = Flaky()
    registration = reg.EngineRegistration(
        store, reg.RegisterSettings("http://127.0.0.1:31000", "http://127.0.0.1:32000", 30.0), engine_id="nc-0",
        incarnation="aa11", emit=lambda event, **fields: events.append(event))
    assert registration.join(beat_thread=False) is False
    assert events == [reg.AGENT_REGISTER_FAILED_EVENT] and store.data == {}
    assert registration.beat() is True and store.data[reg.record_key("nc-0", "aa11")]["beat"] == 1
    assert registration.leave("stopped") and store.data[reg.record_key("nc-0", "aa11")]["state"] == reg.LEFT
    assert registration.leave("again") is False and registration.beat() is False


# ------------------------------------------------------------------ the host's side
def test_the_host_adds_a_live_engine_and_takes_it_out_when_its_agent_leaves(tmp_path):
    store, pool = _store(tmp_path), FakePool()
    registry, clock, wall, events = _registry(store, pool)
    assert registry.poll() == {}
    _put(store, _record(k=3, engine_id="nc-3"))
    assert registry.poll() == {"nc-3": "add"}
    assert pool.calls == [("add", "nc-3", "http://127.0.0.1:31003", "http://127.0.0.1:32003")]
    assert registry.admitted() == {"nc-3": "aa11"}
    clock.now += 5
    wall.t += 5
    _put(store, _record(k=3, engine_id="nc-3", beat=1, at=wall.t))
    assert registry.poll() == {} and len(pool.calls) == 1  # one beat more: nothing to do
    _put(store, _record(k=3, engine_id="nc-3", beat=2, state=reg.LEFT, leave_reason="stopped"))
    assert registry.poll() == {"nc-3": "down:left"}
    assert pool.calls[-1] == ("down", "nc-3", "engine registry: its agent left: stopped")
    assert registry.admitted() == {} and registry.poll() == {}
    assert [e["event"] for e in events] == [reg.HOST_ADDED_EVENT, reg.HOST_DOWN_EVENT]


def test_a_beat_that_stops_takes_the_engine_out_and_a_beat_that_moves_again_brings_it_back(tmp_path):
    store, pool = _store(tmp_path), FakePool()
    registry, clock, wall, _ = _registry(store, pool)
    _put(store, _record())
    registry.poll()
    clock.now += 61  # no beat for longer than stale_s (the host's own clock)
    assert registry.poll() == {"nc-0": "down:stale"}
    assert pool.calls[-1][:2] == ("down", "nc-0") and "has not moved" in pool.calls[-1][2]
    clock.now += 100
    assert registry.poll() == {}  # still stale: nothing more
    _put(store, _record(beat=1))
    assert registry.poll() == {"nc-0": "add"} and pool.calls[-1][0] == "add"


def test_a_record_that_disappears_takes_its_engine_out(tmp_path):
    store, pool = _store(tmp_path), FakePool()
    registry, *_ = _registry(store, pool)
    _put(store, _record())
    registry.poll()
    (Path(store.root) / reg.record_key("nc-0", "aa11")).unlink()
    assert registry.poll() == {"nc-0": "down:gone"}


def test_a_new_incarnation_replaces_the_old_one_under_the_same_id(tmp_path):
    store, pool = _store(tmp_path), FakePool()
    registry, clock, wall, events = _registry(store, pool)
    _put(store, _record())
    registry.poll()
    # the agent restarted in place: its old record is stale (no leave), the new one beats
    _put(store, _record(incarnation="bb22", at=wall.t + 30))
    assert registry.poll() == {"nc-0": "add"} and registry.admitted() == {"nc-0": "bb22"}
    assert events[-1]["replaced"] == "aa11"
    clock.now += 61
    _put(store, _record(incarnation="bb22", at=wall.t + 30, beat=1))
    assert registry.poll() == {}  # the old incarnation going stale takes nothing out
    assert [c[0] for c in pool.calls] == ["add", "add"]


def test_an_old_record_seen_first_waits_for_a_beat(tmp_path):
    store, pool = _store(tmp_path), FakePool()
    registry, clock, wall, _ = _registry(store, pool)
    _put(store, _record(at=wall.t - 3600))  # the host restarted; this node went away an hour ago
    assert registry.poll() == {} and pool.calls == []
    _put(store, _record(at=wall.t - 3600, beat=1))  # it beats after all (its clock is off)
    assert registry.poll() == {"nc-0": "add"}


def test_a_failed_add_is_tried_again_after_retry_s(tmp_path):
    store, pool = _store(tmp_path), FakePool()
    registry, clock, _, events = _registry(store, pool)
    pool.fail_adds = 1
    _put(store, _record())
    assert registry.poll() == {"nc-0": "add"} and pool.calls == []
    assert events[-1]["event"] == reg.HOST_ADD_FAILED_EVENT and "attach timed out" in events[-1]["error"]
    clock.now += 10
    _put(store, _record(beat=1))
    assert registry.poll() == {}  # within retry_s
    clock.now += 25
    _put(store, _record(beat=2))
    assert registry.poll() == {"nc-0": "add"} and pool.calls[-1][0] == "add"


@pytest.mark.parametrize("over, why", [
    ({"vllm": "http://192.0.2.7:31000"}, "http://127.0.0.1:<port>"),
    ({"agent": "http://127.0.0.1:32000/x"}, "http://127.0.0.1:<port>"),
    ({"vllm": "http://127.0.0.1:30999", "agent": "http://127.0.0.1:31999"}, "outside"),
    ({"agent": "http://127.0.0.1:32005"}, "is not the agent port"),
    ({"state": "booting"}, "state must be"),
    ({"engine_id": "../x"}, "engine_id"),
    ({"beat": "x"}, "required numbers"),
])
def test_a_record_that_points_anywhere_else_is_refused_once_and_never_added(tmp_path, over, why):
    store, pool = _store(tmp_path), FakePool()
    registry, _, _, events = _registry(store, pool)
    doc = _record(**over)
    from yeto.rl.engine.sampler_resume import _put_record

    _put_record(store, reg.record_key("nc-0", "aa11"), doc)
    assert registry.poll() == {} and registry.poll() == {} and pool.calls == []
    refused = [e for e in events if e["event"] == reg.HOST_REFUSED_EVENT]
    assert len(refused) == 1 and why in refused[0]["reason"]


def test_a_record_stored_under_another_key_is_refused(tmp_path):
    store, pool = _store(tmp_path), FakePool()
    registry, _, _, events = _registry(store, pool)
    from yeto.rl.engine.sampler_resume import _put_record

    _put_record(store, reg.record_key("nc-9", "aa11"), _record())
    assert registry.poll() == {} and "names" in events[-1]["reason"]


def test_first_engines_waits_for_a_record_and_hands_back_engines_for_the_pool(tmp_path):
    store, pool = _store(tmp_path), FakePool()
    registry, clock, wall, _ = _registry(store)
    slept = []

    def sleep(seconds):
        slept.append(seconds)
        clock.now += seconds
        if len(slept) == 2:
            _put(store, _record(k=1, engine_id="nc-1"))

    engines = registry.first_engines(wait_s=60, sleep=sleep)
    assert [eid for eid, _ in engines] == ["nc-1"] and engines[0][1].entry == EngineEntry(
        "nc-1", "http://127.0.0.1:31001", "http://127.0.0.1:32001")
    registry.attach(pool)
    assert registry.poll() == {} and pool.calls == []  # admitted with the pool's constructor
    empty, empty_clock, _, _ = _registry(_store(tmp_path / "empty"))
    assert empty.first_engines(wait_s=10, sleep=lambda s: setattr(empty_clock, "now", empty_clock.now + s)) == []


def test_the_registry_drives_a_real_engine_pool(tmp_path):
    """add / mark_down as EnginePool takes them: the engine attaches to the release
    the pool serves, a leave takes it out for good (no readmission by the probes)."""
    store = _store(tmp_path)
    clock = _Clock()
    built: dict[str, _Engine] = {}

    def build(record):
        engine = built[record.engine_id] = _Engine(int(record.engine_id.rpartition("-")[2]))
        return engine

    pool = EnginePool({"nc-0": _Engine(0)}, clock=clock, sleep=clock.sleep, probe_interval_s=None)
    pool.start(None, 5)
    registry = reg.EngineRegistry(store, build, ports=PORTS, clock=clock, wall=Wall(), threaded=False, stale_s=60)
    registry.attach(pool)
    _put(store, _record(k=1, engine_id="nc-1"))
    assert registry.poll() == {"nc-1": "add"}
    assert built["nc-1"].starts == [(None, 5)] and pool.engine_states()["nc-1"]["state"] == UP
    _put(store, _record(k=1, engine_id="nc-1", beat=1, state=reg.LEFT, leave_reason="fatal: heal failures"))
    assert registry.poll() == {"nc-1": "down:left"}
    state = pool.engine_states()["nc-1"]
    assert state["state"] == DOWN and state["down_by"] == BY_EXTERNAL and "fatal: heal failures" in state["down_reason"]
    pool.probe()
    assert pool.engine_states()["nc-1"]["state"] == DOWN  # an external take-out is not readmitted by probes
    pool.stop()


def test_the_record_round_trips_and_names_its_static_entry():
    record = reg.EngineRecord.parse(_record(k=2, engine_id="nc-2"), ports=PORTS)
    assert reg.EngineRecord.parse(record.as_dict(), ports=PORTS) == record
    assert record.entry == EngineEntry("nc-2", "http://127.0.0.1:31002", "http://127.0.0.1:32002")
    assert record.key == "sample-buffer/engine-members/nc-2.aa11.json"
