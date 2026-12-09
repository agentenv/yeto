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
           "beat": beat, "left_at": None, "leave_reason": None, "heartbeat_s": 10.0}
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

    def remove(self, engine_id):
        self.calls.append(("remove", engine_id))


class Built:
    def __init__(self, record):
        self.entry = record.entry


def _registry(store, pool=None, *, clock=None, wall=None, events=None, **kw):
    clock = clock or _Clock()
    wall = wall or Wall()
    events = [] if events is None else events
    registry = reg.EngineRegistry(store, Built, ports=PORTS, verify=kw.pop("verify", None), clock=clock, wall=wall,
                                  threaded=False,
                                  emit=lambda event, **fields: events.append({"event": event, **fields}),
                                  stale_s=60, retry_s=30, poll_s=5, **{"listeners": None, **kw})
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
    assert pool.calls[-1] == ("remove", "nc-3")  # a leave is final: the engine leaves the pool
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
    assert registry.poll() == {"nc-0": "down:gone"} and pool.calls[-1] == ("remove", "nc-0")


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
    """add / mark_down / remove as EnginePool takes them: the engine attaches to the
    release the pool serves, a stale beat marks it down (no readmission by the probes),
    a leave removes it."""
    store = _store(tmp_path)
    clock = _Clock()
    built: dict[str, _Engine] = {}

    def build(record):
        engine = built[record.engine_id] = _Engine(int(record.engine_id.rpartition("-")[2]))
        return engine

    pool = EnginePool({"nc-0": _Engine(0)}, clock=clock, sleep=clock.sleep, probe_interval_s=None)
    pool.start(None, 5)
    registry = reg.EngineRegistry(store, build, ports=PORTS, verify=None, clock=clock, wall=Wall(), threaded=False,
                                  stale_s=60, listeners=None)
    registry.attach(pool)
    _put(store, _record(k=1, engine_id="nc-1"))
    assert registry.poll() == {"nc-1": "add"}
    assert built["nc-1"].starts == [(None, 5)] and pool.engine_states()["nc-1"]["state"] == UP
    clock.now += 61  # its beat stopped
    assert registry.poll() == {"nc-1": "down:stale"}
    state = pool.engine_states()["nc-1"]
    assert state["state"] == DOWN and state["down_by"] == BY_EXTERNAL and "has not moved" in state["down_reason"]
    pool.probe()
    assert pool.engine_states()["nc-1"]["state"] == DOWN  # an external take-out is not readmitted by probes
    _put(store, _record(k=1, engine_id="nc-1", beat=1))
    assert registry.poll() == {"nc-1": "add"} and pool.engine_states()["nc-1"]["state"] == UP
    _put(store, _record(k=1, engine_id="nc-1", beat=2, state=reg.LEFT, leave_reason="fatal: heal failures"))
    assert registry.poll() == {"nc-1": "down:left"} and "nc-1" not in pool.engine_states()
    pool.stop()


def test_the_record_round_trips_and_names_its_static_entry():
    record = reg.EngineRecord.parse(_record(k=2, engine_id="nc-2"), ports=PORTS)
    assert reg.EngineRecord.parse(record.as_dict(), ports=PORTS) == record
    assert record.entry == EngineEntry("nc-2", "http://127.0.0.1:31002", "http://127.0.0.1:32002")
    assert record.key == "sample-buffer/engine-members/nc-2.aa11.json"


# ------------------------------------------------------------------ review regressions
def test_the_registry_needs_the_hosts_port_ranges(tmp_path):
    with pytest.raises(TypeError):
        reg.EngineRegistry(_store(tmp_path), Built, verify=None)  # no ports: no record could be checked
    with pytest.raises(TypeError):
        reg.EngineRegistry(_store(tmp_path), Built, ports=PORTS)  # no verify: say so explicitly


@pytest.mark.parametrize("url", ["http://127.0.0.1:31000#frag", "http://127.0.0.1:31000?", "http://127.0.0.1:31000?a=1",
                                 "http://127.0.0.1:31000#"])
def test_an_endpoint_with_a_query_or_fragment_is_refused(url):
    with pytest.raises(reg.RegistrationError, match="http://127.0.0.1:<port>"):
        reg.loopback_url(url, "vllm")
    with pytest.raises(reg.RegistrationError):
        reg.EngineRecord.parse(_record(vllm=url), ports=PORTS)


def test_vllm_and_agent_ports_must_be_the_same_slot(tmp_path):
    with pytest.raises(reg.RegistrationError, match="same slot"):
        reg.EngineRecord.parse(_record(vllm="http://127.0.0.1:31001", agent="http://127.0.0.1:32002"), ports=PORTS)
    assert reg.EngineRecord.parse(_record(k=15, engine_id="nc-9"), ports=PORTS).slot(PORTS) == 15


def test_one_port_slot_serves_one_engine_id_and_a_later_claim_is_refused(tmp_path):
    store, pool = _store(tmp_path), FakePool()
    registry, clock, wall, events = _registry(store, pool)
    _put(store, _record(engine_id="nc-0", k=0))
    assert registry.poll() == {"nc-0": "add"}
    _put(store, _record(engine_id="nc-7", incarnation="cc33", k=0, at=wall.t + 1))  # the same ports, later
    assert registry.poll() == {} and registry.poll() == {}
    refused = [e for e in events if e["event"] == reg.HOST_REFUSED_EVENT]
    assert len(refused) == 1 and "slot 0" in refused[0]["reason"] and "nc-0" in refused[0]["reason"]
    _put(store, _record(engine_id="nc-0", k=0, beat=1, state=reg.LEFT, leave_reason="stopped"))
    assert registry.poll() == {"nc-0": "down:left", "nc-7": "add"}  # the slot is free again


def test_two_new_records_on_one_slot_admit_the_earlier_one_only(tmp_path):
    store, pool = _store(tmp_path), FakePool()
    registry, clock, wall, events = _registry(store, pool)
    _put(store, _record(engine_id="nc-1", incarnation="bb", k=2, at=wall.t))
    _put(store, _record(engine_id="nc-2", incarnation="cc", k=2, at=wall.t + 5))
    assert registry.poll() == {"nc-1": "add"}
    assert [e["key"] for e in events if e["event"] == reg.HOST_REFUSED_EVENT] == [reg.record_key("nc-2", "cc")]


def test_a_take_out_waits_while_the_same_engine_is_being_added(tmp_path):
    """Regression: a stale / left record of the admitted incarnation while a newer one
    is being attached must not mark the id down under the new engine."""
    store = _store(tmp_path)
    gate, entered = threading.Event(), threading.Event()

    class SlowPool(FakePool):
        def add(self, engine_id, engine, *, start=True):
            if engine.entry.vllm.endswith("31000") and len(self.calls) >= 1:
                entered.set()
                assert gate.wait(10)
            super().add(engine_id, engine, start=start)

    pool = SlowPool()
    clock, wall, events = _Clock(), Wall(), []
    registry = reg.EngineRegistry(store, Built, ports=PORTS, verify=None, clock=clock, wall=wall, threaded=True,
                                  stale_s=60, retry_s=30, poll_s=5, listeners=None,
                                  emit=lambda event, **fields: events.append({"event": event, **fields}))
    registry.attach(pool)
    _put(store, _record(incarnation="aa11"))
    registry.poll()
    deadline = time.monotonic() + 5
    while registry.admitted() != {"nc-0": "aa11"} and time.monotonic() < deadline:
        time.sleep(0.01)
    _put(store, _record(incarnation="bb22", at=wall.t + 1))
    assert registry.poll() == {"nc-0": "add"}
    assert entered.wait(5)
    clock.now += 61  # both go stale while the attach of bb22 is still running
    assert registry.poll() == {}  # no take-out under an add in flight
    gate.set()
    deadline = time.monotonic() + 5
    while registry.admitted() != {"nc-0": "bb22"} and time.monotonic() < deadline:
        time.sleep(0.01)
    assert [c[0] for c in pool.calls] == ["add", "add"]
    assert registry.poll() == {"nc-0": "down:stale"} and pool.calls[-1][0] == "down"


class CountingObjects:
    def __init__(self):
        self.data, self.reads, self.deleted = {}, [], []

    def write(self, key, data):
        self.data[key] = data if isinstance(data, bytes) else data.encode()

    def read(self, key):
        self.reads.append(key)
        return self.data.get(key)

    def list(self, prefix):
        return sorted(k for k in self.data if k.startswith(prefix))

    def delete(self, key):
        self.deleted.append(key)
        self.data.pop(key, None)


def test_left_records_are_not_read_again_and_old_records_are_cleaned_up():
    from types import SimpleNamespace

    from yeto.rl.engine.sampler_resume import _put_record

    objects = CountingObjects()
    store = SimpleNamespace(objects=objects)
    pool = FakePool()
    registry, clock, wall, events = _registry(store, pool, expire_s=600)
    _put_record(store, reg.record_key("nc-0", "aa11"), _record())
    _put_record(store, reg.record_key("nc-1", "dead"), _record(engine_id="nc-1", incarnation="dead", k=1,
                                                               at=wall.t - 7200))
    registry.poll()
    _put_record(store, reg.record_key("nc-0", "aa11"), _record(beat=1, state=reg.LEFT, leave_reason="stopped"))
    registry.poll()
    objects.reads.clear()
    for _ in range(3):
        clock.now += 5
        registry.poll()
    assert reg.record_key("nc-0", "aa11") not in objects.reads  # a left record is final: not read again
    clock.now += 600
    wall.t += 600
    registry.poll()
    assert sorted(objects.deleted) == [reg.record_key("nc-0", "aa11"), reg.record_key("nc-1", "dead")]
    assert {e["key"] for e in events if e["event"] == reg.HOST_EXPIRED_EVENT} == set(objects.deleted)
    assert registry.poll() == {} and not registry._seen and not registry._left


def test_the_registrys_memory_of_refusals_and_retries_is_bounded(tmp_path):
    store, pool = _store(tmp_path), FakePool()
    registry, clock, wall, _ = _registry(store, pool)
    from yeto.rl.engine.sampler_resume import _put_record

    for i in range(20):
        _put_record(store, reg.record_key(f"nc-{i}", "aa11"), _record(engine_id=f"nc-{i}", state="booting"))
    registry.poll()
    assert len(registry._refused) == 20
    for i in range(20):
        (Path(store.root) / reg.record_key(f"nc-{i}", "aa11")).unlink()
    registry.poll()
    assert registry._refused == {}
    pool.fail_adds = 1
    _put(store, _record())
    registry.poll()
    assert "nc-0" in registry._retry_at
    (Path(store.root) / reg.record_key("nc-0", "aa11")).unlink()
    registry.poll()
    assert registry._retry_at == {}


def test_a_beat_slower_than_a_third_of_stale_s_is_refused_on_both_sides(tmp_path):
    spec = _spec(tmp_path)
    spec["engine_agent"]["register"] = {"vllm": "http://127.0.0.1:31000", "agent": "http://127.0.0.1:32000",
                                        "heartbeat_s": reg.DEFAULT_STALE_S / 3 + 1}
    with pytest.raises(entry.AgentSpecError, match="a third of"):
        entry.check_agent_spec(spec)
    store, pool = _store(tmp_path), FakePool()
    registry, _, _, events = _registry(store, pool)  # stale_s 60
    _put(store, _record(heartbeat_s=30.0))
    assert registry.poll() == {} and pool.calls == []
    assert "heartbeat_s 30" in events[-1]["reason"]


def test_a_beat_writes_the_store_without_holding_the_registrations_lock():
    held = []

    class Watch:
        def __init__(self):
            self.objects = self
            self.registration = None

        def write(self, key, data):
            if self.registration is not None:
                held.append(self.registration._lock.locked())

    store = Watch()
    registration = reg.EngineRegistration(
        store, reg.RegisterSettings("http://127.0.0.1:31000", "http://127.0.0.1:32000", 30.0), engine_id="nc-0",
        incarnation="aa11", emit=lambda event, **fields: None)
    store.registration = registration
    registration.join(beat_thread=False)
    registration.beat()
    registration.leave("stopped")
    assert held == [False, False, False]


def test_an_agent_whose_registration_cannot_be_built_exits_non_zero(tmp_path, monkeypatch):
    spec = _spec(tmp_path)
    spec["engine_agent"]["register"] = {"vllm": "http://127.0.0.1:31000", "agent": "http://127.0.0.1:32000"}

    def broken(*a, **k):
        raise OSError("no store credentials")

    monkeypatch.setattr(reg, "registration_of", broken)
    code = entry.run(spec, environ={}, incarnation="inc5", stop=threading.Event(), resource_sampler=lambda emit: None)
    assert code == entry.FATAL_EXIT_CODE
    tape = tmp_path / "tapes" / "agent.inc5.jsonl"
    events = [json.loads(line) for line in tape.read_text().splitlines()]
    failed = [e for e in events if e.get("event") == reg.AGENT_REGISTER_FAILED_EVENT]
    assert failed and "no store credentials" in failed[0]["error"]
    assert "rl_engine_agent_start" not in [e.get("event") for e in events]  # refused before the engine starts


def test_a_fatal_agent_writes_its_leave_before_the_grace_sleep(tmp_path, monkeypatch):
    spec = _spec(tmp_path)
    spec["engine_agent"]["register"] = {"vllm": "http://127.0.0.1:31000", "agent": "http://127.0.0.1:32000",
                                        "heartbeat_s": 30}
    path = Path(spec["store"]) / reg.record_key("e0", "inc6")
    states_at_sleep = []
    real_sleep = time.sleep

    def sleep(seconds):
        if seconds == entry.FATAL_GRACE_S:
            states_at_sleep.append(json.loads(path.read_text())["state"] if path.exists() else None)
        real_sleep(min(seconds, 0.01))

    monkeypatch.setattr(entry.time, "sleep", sleep)
    stop, bound, codes = threading.Event(), {}, []
    thread = threading.Thread(target=lambda: codes.append(entry.run(
        spec, environ={}, incarnation="inc6", stop=stop, resource_sampler=lambda emit: None,
        on_server=lambda server, agent: bound.update(agent=agent))), daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not path.exists() and time.monotonic() < deadline:
        real_sleep(0.02)
    agent = bound["agent"]
    agent.fatal = "heal failures"
    stop.set()
    thread.join(10)
    assert codes == [entry.FATAL_EXIT_CODE] and states_at_sleep == [reg.LEFT]


def test_a_loopback_listener_passes_and_an_exposed_engine_port_is_refused(tmp_path):
    store, pool = _store(tmp_path), FakePool()
    listen = [[("127.0.0.1", 31000), ("127.0.0.1", 32000)]]
    registry, clock, wall, events = _registry(store, pool, listeners=lambda: listen[0])
    _put(store, _record())
    assert registry.poll() == {"nc-0": "add"}
    listen[0] = [("0.0.0.0", 31000), ("127.0.0.1", 32000)]  # GatewayPorts forced the forward onto every interface
    clock.now += 5
    _put(store, _record(beat=1))
    assert registry.poll() == {"nc-0": "down:exposed"} and pool.calls[-1][0] == "remove"
    exposed = [e for e in events if e["event"] == reg.HOST_PORT_EXPOSED_EVENT]
    assert exposed and exposed[0]["port"] == 31000 and exposed[0]["address"] == "0.0.0.0"
    clock.now += 5
    _put(store, _record(beat=2))
    assert registry.poll() == {} and len([e for e in events if e["event"] == reg.HOST_PORT_EXPOSED_EVENT]) == 1


# ------------------------------------------------------------------ graceful reclaim & drain
class DrainableFakePool(FakePool):
    """FakePool implementing ``drain_engine`` to assert drain runs strictly before remove."""

    def drain_engine(self, engine_id, *, mode="turn_cut", timeout_s=30.0, reason="reclaimed_for_trainer"):
        self.calls.append(("drain_engine", engine_id, mode, timeout_s, reason))
        return type("Report", (), {
            "drained_clean": True, "aborted_calls": 0, "waited_s": 0.0,
            "last_engine_reclaimed": False, "already_down": False,
        })()


def test_registration_drain_beats_and_leaves_reclaimed_for_trainer(tmp_path):
    store = _store(tmp_path)
    events = []
    settings = reg.register_settings({
        "vllm": "http://127.0.0.1:31002", "agent": "http://127.0.0.1:32002",
        "heartbeat_s": 10.0, "node": "spare-2",
    })
    registration = reg.EngineRegistration(
        store, settings, engine_id="eng-2", incarnation="inc2",
        emit=lambda ev, **f: events.append({"event": ev, **f}),
    )
    assert registration.join(beat_thread=False) is True
    assert registration.record.node == "spare-2"
    assert registration.drain(reg.RECLAIM_LEAVE_REASON, mode="graceful_drain", timeout_s=15.0) is True
    assert registration.record.state == reg.DRAINING
    assert registration.record.drain_mode == "graceful_drain"
    assert registration.record.drain_timeout_s == 15.0
    assert registration.beat() is True and registration.record.state == reg.DRAINING
    assert registration.leave(reg.RECLAIM_LEAVE_REASON) is True
    assert registration.record.state == reg.LEFT and registration.record.leave_reason == reg.RECLAIM_LEAVE_REASON
    assert registration.drain("again") is False
    assert [e["event"] for e in events] == [
        reg.AGENT_REGISTERED_EVENT, reg.AGENT_DRAINING_EVENT, reg.AGENT_DEREGISTERED_EVENT,
    ]
    # Legacy records without optional fields keep exact backward-compatible keys
    legacy = reg.EngineRecord.parse(_record(k=1, engine_id="nc-1"), ports=PORTS)
    assert legacy.node is None and "node" not in legacy.as_dict() and "drain_mode" not in legacy.as_dict()


def test_registry_drains_before_removing_on_reclaimed_leave_draining_and_same_run_reclaim(tmp_path):
    store, pool = _store(tmp_path), DrainableFakePool()
    reclaimed: list[tuple[str, dict]] = []
    registry, clock, wall, events = _registry(
        store, pool, run_id="run-1", on_reclaim=lambda eid, info: reclaimed.append((eid, dict(info))),
    )
    # 1. leave("reclaimed_for_trainer") triggers drain_engine strictly before remove
    _put(store, _record(k=0, engine_id="nc-0"))
    assert registry.poll() == {"nc-0": "add"}
    _put(store, _record(k=0, engine_id="nc-0", beat=1, state=reg.LEFT, leave_reason=reg.RECLAIM_LEAVE_REASON))
    assert registry.poll() == {"nc-0": "down:reclaimed"}
    assert [c[0] for c in pool.calls] == ["add", "drain_engine", "remove"]
    assert any(e["event"] == reg.HOST_DRAINED_EVENT and e["engine_id"] == "nc-0" for e in events)
    assert len(reclaimed) == 1 and reclaimed[0][0] == "nc-0"

    # 2. state="draining" triggers drain_engine with record's drain_mode/drain_timeout_s before remove
    pool.calls.clear()
    _put(store, _record(k=1, engine_id="nc-1", node="spare-1"))
    assert registry.poll() == {"nc-1": "add"}
    _put(store, _record(k=1, engine_id="nc-1", beat=1, state=reg.DRAINING, node="spare-1",
                        leave_reason=reg.RECLAIM_LEAVE_REASON, drain_mode="graceful_drain", drain_timeout_s=12.0))
    assert registry.poll() == {"nc-1": "down:reclaimed"}
    assert pool.calls[1] == ("drain_engine", "nc-1", "graceful_drain", 12.0, reg.RECLAIM_LEAVE_REASON)
    assert pool.calls[2] == ("remove", "nc-1")

    # 3. Same-run fleet/nodes/<name>/reclaim.json evicts matching node; cross-run is strictly ignored
    pool.calls.clear()
    _put(store, _record(k=2, engine_id="nc-2", node="spare-2"))
    assert registry.poll() == {"nc-2": "add"}
    reclaim_path = Path(store.root) / "fleet" / "nodes" / "spare-2" / "reclaim.json"
    reclaim_path.parent.mkdir(parents=True, exist_ok=True)
    reclaim_path.write_text(json.dumps({
        "node": "spare-2", "run_id": "other-run", "engine_id": "nc-2",
        "state": "requested", "mode": "turn_cut", "drain_timeout_s": 5.0,
    }))
    assert registry.poll() == {}  # cross-run ignored

    reclaim_path.write_text(json.dumps({
        "node": "spare-2", "run_id": "run-1", "engine_id": "nc-2",
        "state": "requested", "mode": "turn_cut", "drain_timeout_s": 7.0,
    }))
    assert registry.poll() == {"nc-2": "down:reclaimed"}
    assert pool.calls[1] == ("drain_engine", "nc-2", "turn_cut", 7.0, reg.RECLAIM_LEAVE_REASON)
    assert pool.calls[2] == ("remove", "nc-2")
    # While same-run reclaim.json stays requested, nc-2 is not re-admitted
    _put(store, _record(k=2, engine_id="nc-2", incarnation="bb22", at=wall.t + 1, node="spare-2"))
    assert registry.poll() == {}
    reclaim_path.unlink()
    assert registry.poll() == {"nc-2": "add"}
    unread, _, _, unread_events = _registry(_store(tmp_path / "u"), FakePool(), listeners=lambda: None)
    _put(unread.store, _record())
    assert unread.poll() == {"nc-0": "add"}  # no ss here: an event, the check is skipped
    assert [e["event"] for e in unread_events].count(reg.HOST_LISTEN_UNREAD_EVENT) == 1


def test_local_listeners_parses_ss():
    from types import SimpleNamespace

    out = ("LISTEN 0 128 127.0.0.1:31000 0.0.0.0:*\nLISTEN 0 128 0.0.0.0:31001 0.0.0.0:*\n"
           "LISTEN 0 128 [::]:32001 [::]:*\nLISTEN 0 128 *:32002 *:*\n")
    got = reg.local_listeners(run=lambda argv, **kw: SimpleNamespace(returncode=0, stdout=out))
    assert got == [("127.0.0.1", 31000), ("0.0.0.0", 31001), ("::", 32001), ("*", 32002)]
    assert reg.local_listeners(run=lambda argv, **kw: (_ for _ in ()).throw(OSError("no ss"))) is None


# ------------------------------------------------------------------ second review (59314fe0d)
def test_an_agent_that_is_another_engine_or_incarnation_is_refused(tmp_path):
    store, pool = _store(tmp_path), FakePool()
    answers = {"nc-0": ("nc-0", "old1")}
    registry, clock, wall, events = _registry(store, pool, verify=lambda r: None if answers[r.engine_id] == (
        r.engine_id, r.incarnation) else f"agent is {answers[r.engine_id]}")
    _put(store, _record(incarnation="aa11"))
    assert registry.poll() == {"nc-0": "add"} and pool.calls == []  # the port answers another incarnation
    refused = [e for e in events if e["event"] == reg.HOST_REFUSED_EVENT]
    assert len(refused) == 1 and "identity" in refused[0]["reason"]
    answers["nc-0"] = ("nc-0", "aa11")
    clock.now += 31
    _put(store, _record(incarnation="aa11", beat=1))
    assert registry.poll() == {"nc-0": "add"} and pool.calls[-1][0] == "add"


def test_agent_identity_check_reads_the_agents_state_with_the_secret():
    import io

    seen = {}

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def opener(request, timeout):
        seen.update(url=request.full_url, secret=request.get_header("X-yeto-agent-secret"))
        return Response(json.dumps({"engine_id": "nc-0", "incarnation": "aa11"}).encode())

    verify = reg.agent_identity_check("s3cret", opener=opener)
    record = reg.EngineRecord.parse(_record(), ports=PORTS)
    assert verify(record) is None and seen == {"url": "http://127.0.0.1:32000/agent/state", "secret": "s3cret"}
    other = reg.EngineRecord.parse(_record(incarnation="bb22"), ports=PORTS)
    assert "not the record's" in verify(other)


@pytest.mark.parametrize("address, exposed", [("127.0.0.1", False), ("127.0.0.2", False), ("::1", False),
                                              ("::ffff:127.0.0.1", False), ("0.0.0.0", True), ("::", True),
                                              ("*", True), ("192.0.2.5", True)])
def test_every_loopback_address_counts_as_loopback(address, exposed):
    assert reg.is_loopback(address) is not exposed


# ------------------------------------------------------------------ the host pool's stop and readmission
def test_a_stopped_host_pool_admits_no_engine_even_one_whose_admission_was_in_flight(tmp_path):
    from tests.test_session_host_loader import _AgentEngine, _pool
    from yeto.rl.engine.engine_pool import PoolStopped

    store = _store(tmp_path)
    pool, _engines = _pool("nc-0")
    gate, entered, built = threading.Event(), threading.Event(), []

    def build(record):
        entered.set()
        gate.wait(5)
        built.append(_AgentEngine(record.engine_id))
        return built[-1]

    registry = reg.EngineRegistry(store, build, ports=PORTS, verify=None, clock=_Clock(), wall=Wall(),
                                  threaded=True, stale_s=60, listeners=None)
    registry.attach(pool)
    pool.registry = registry
    _put(store, _record(k=1, engine_id="nc-1"))
    assert registry.poll() == {"nc-1": "add"}
    assert entered.wait(5)
    stopper = threading.Thread(target=pool.stop)
    stopper.start()  # the registry's stop waits for the admission in flight
    gate.set()
    stopper.join(15)
    assert not stopper.is_alive() and built
    assert "nc-1" not in pool.members() and registry.admitted() == {}
    with pytest.raises(PoolStopped, match="not admitted"):
        pool.add("nc-2", _AgentEngine("nc-2"))
    assert "nc-2" not in pool.members()


def test_an_engine_whose_port_now_answers_as_another_agent_is_not_put_back(tmp_path):
    from tests.test_session_host_loader import _pool

    store = _store(tmp_path)
    pool, engines = _pool("nc-0")
    answer = {"reason": None}
    registry, _clock, _wall, events = _registry(store, verify=lambda record: answer["reason"])
    _put(store, _record())
    assert [eid for eid, _ in registry.first_engines(wait_s=0)] == ["nc-0"]
    registry.attach(pool)
    pool.registry = registry
    engines["nc-0"].up = False
    pool.probe()
    assert pool.engine_states()["nc-0"]["state"] == DOWN
    engines["nc-0"].up = True
    answer["reason"] = "the agent at http://127.0.0.1:32000 is engine 'nc-9' incarnation 'zz'"
    pool.probe()
    assert pool.engine_states()["nc-0"]["state"] == DOWN  # another agent answers on its port
    assert [e["reason"] for e in events if e["event"] == reg.HOST_REFUSED_EVENT] == [f"identity: {answer['reason']}"]
    answer["reason"] = None
    pool.probe()
    assert pool.engine_states()["nc-0"]["state"] == UP
    pool.stop()


def test_a_pool_stopped_while_an_engine_attaches_takes_it_back_out_and_stops_it():
    from tests.test_session_host_loader import _AgentEngine, _pool
    from yeto.rl.engine.engine_pool import PoolStopped

    class Attaching(_AgentEngine):
        def __init__(self, name):
            super().__init__(name)
            self.gate, self.entered, self.stops = threading.Event(), threading.Event(), 0

        def start(self, release, version):
            self.entered.set()
            self.gate.wait(5)
            return super().start(release, version)

        def stop(self):
            self.stops += 1
            return super().stop()

    pool, _engines = _pool("nc-0")
    engine, refused = Attaching("nc-1"), []

    def add():
        try:
            pool.add("nc-1", engine)
        except PoolStopped as error:
            refused.append(str(error))

    adder = threading.Thread(target=add)
    adder.start()
    assert engine.entered.wait(5)
    pool.stop()
    engine.gate.set()
    adder.join(10)
    assert refused and "while engine nc-1 attached" in refused[0]
    assert "nc-1" not in pool.members() and engine.stops >= 1


def test_an_engine_whose_identity_cannot_be_read_stays_down_until_it_can(tmp_path):
    from tests.test_session_host_loader import _pool

    store = _store(tmp_path)
    pool, engines = _pool("nc-0")
    unread = {"now": False}

    def verify(record):
        if unread["now"]:
            raise OSError("agent state timed out")
        return None

    registry, _clock, _wall, _events = _registry(store, verify=verify)
    _put(store, _record())
    assert [eid for eid, _ in registry.first_engines(wait_s=0)] == ["nc-0"]
    registry.attach(pool)
    pool.registry = registry
    engines["nc-0"].up = False
    pool.probe()
    engines["nc-0"].up, unread["now"] = True, True
    pool.probe()
    assert pool.engine_states()["nc-0"]["state"] == DOWN  # no answer to who it is: not put back
    unread["now"] = False
    pool.probe()
    assert pool.engine_states()["nc-0"]["state"] == UP
    pool.stop()
