"""Weight switches at turn boundaries (``agentic.weight_switch: turn``, CPU).

Real pieces: :class:`TurnSwitch`, ``AgenticRound`` (``run_agent_task``,
``finish_sample``, ``GroupWriter``, ``FileSampleBuffer``), ``build_engine_sampler``
with ``SamplerLoop`` and ``PolicyFollower``. Fakes: an engine whose calls block
until the test lets them end (or an abort ends them), a token recorder whose
turns are real model calls through the switch, a harness that makes them.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from yeto.rl.adapters.sampler_engines.fake import FakeEngine
from yeto.rl.agentic import HarnessConfigError, TokenTurn, TrialVerdict
from yeto.rl.engine import agentic_round as ar
from yeto.rl.engine.agentic_round import DRAIN_EVENT, GROUP_EVENT, AgenticRound
from yeto.rl.engine.buffer_payload import GroupWriter, decode_group
from yeto.rl.engine.engine_sampler import EngineSamplerConfig, PromptItem, build_engine_sampler
from yeto.rl.engine.policy_age import is_over_age
from yeto.rl.engine.policy_release import PolicyFollower, PolicyReleaseStore
from yeto.rl.engine.resume import CheckpointStore
from yeto.rl.engine.sample_buffer import FileSampleBuffer
from yeto.rl.engine.sampler_checks import PostLoadChecks
from yeto.rl.engine.sampler_engine import Provenance, SamplerEngineError, SamplingParams
from yeto.rl.engine.turn_switch import FIRST_CALLS_EVENT, SWITCH_EVENT, TurnSwitch, reloads_in_place, turn_switched

REPO = Path(__file__).resolve().parents[1]
SAMPLING = SamplingParams(max_tokens=4)
N = 2


def _wait(predicate, timeout=30.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.002)


class GatedEngine(FakeEngine):
    """A call whose first prompt token is in ``blocks`` runs until its event is set;
    ``abort_generations`` ends every call running then with the vLLM abort error."""

    def __init__(self, **kw: Any) -> None:
        super().__init__(token_reply=lambda prompt, i: [8, 9], **kw)
        self.blocks: dict[int, threading.Event] = {}
        self.entered: list[int] = []
        self.aborts = 0
        self._abort_epoch = 0
        self._lock = threading.Lock()

    def generate_tokens(self, prompts, sampling, *, stop_token_ids=()):
        key = int(prompts[0][0])
        with self._lock:
            self.entered.append(key)
            epoch = self._abort_epoch
        gate = self.blocks.get(key)
        while gate is not None and not gate.is_set():
            if self._abort_epoch != epoch:
                raise SamplerEngineError("vllm finish_reason 'abort'")
            time.sleep(0.002)
        return super().generate_tokens(prompts, sampling, stop_token_ids=stop_token_ids)

    def abort_generations(self):
        with self._lock:
            self.aborts += 1
            self._abort_epoch += 1
            self.blocks.clear()  # the aborted requests are gone: sent again, they run through


class NoAbortEngine(GatedEngine):
    abort_generations = None  # an engine without the capability (sglang-server)


def _engine(cls=GatedEngine, **kw):
    engine = cls(**kw)
    engine.start(None, 0)
    return engine


class _Call(threading.Thread):
    def __init__(self, switch: TurnSwitch, key: int) -> None:
        super().__init__(daemon=True)
        self.switch, self.key = switch, key
        self.result: Any = None
        self.error: BaseException | None = None
        self.start()

    def run(self) -> None:
        try:
            (group,) = self.switch.generate_tokens([[self.key, 1, 2]], SAMPLING)
            self.result = group[0]
        except BaseException as error:  # noqa: BLE001 - the test asserts on it
            self.error = error


class _Switch(threading.Thread):
    def __init__(self, switch: TurnSwitch, load) -> None:
        super().__init__(daemon=True)
        self.switch, self.load = switch, load
        self.error: BaseException | None = None
        self.start()

    def run(self) -> None:
        try:
            self.switch.switch(self.load, seq=1)
        except BaseException as error:  # noqa: BLE001
            self.error = error


def _events(events, name):
    return [f for n, f in events if n == name]


# ---------------------------------------------------------------------- the switch
def test_running_calls_end_on_the_old_weights_before_the_load():
    engine = _engine()
    events: list = []
    switch = TurnSwitch(engine, wait_s=30.0, emit=lambda n, **f: events.append((n, f)))
    for key in (1, 2, 3):
        engine.blocks[key] = threading.Event()
    calls = [_Call(switch, key) for key in (1, 2, 3)]
    _wait(lambda: len(engine.entered) == 3)
    sw = _Switch(switch, lambda: engine.load(Path("r1"), 1))
    _wait(lambda: switch.closed)
    time.sleep(0.05)
    assert engine.served_version() == 0 and switch.holds_weights()  # three calls still run
    for key in (1, 2, 3):
        engine.blocks[key].set()
    for thread in (*calls, sw):
        thread.join(10)
    assert sw.error is None and not switch.closed
    assert [(c.result.weight_version, c.result.final_weight_version) for c in calls] == [(0, 0)] * 3
    assert all(c.error is None for c in calls)
    after = _Call(switch, 4)
    after.join(10)
    assert after.result.weight_version == 1 and after.result.final_weight_version == 1
    (event,) = _events(events, SWITCH_EVENT)
    assert event["seq"] == 1 and event["from_version"] == 0 and event["to_version"] == 1 and event["loaded"]
    assert event["in_flight_at_close"] == 3 and event["aborted_calls"] == 0 and event["resent_calls"] == 0
    assert event["blocked_calls"] == 0 and event["wait_limit_s"] == 30.0 and engine.aborts == 0
    assert set(event) >= {"closed_at", "opened_at", "pause_s", "wait_s", "load_s", "resent_prompt_tokens"}
    assert event["pause_s"] == round(event["opened_at"] - event["closed_at"], 3)
    assert event["pause_s"] + 0.002 >= event["wait_s"] >= 0.05  # the event times are rounded to 1 ms each


def test_a_call_past_the_wait_is_aborted_and_sent_again_on_the_new_weights():
    engine = _engine()
    events: list = []
    switch = TurnSwitch(engine, wait_s=0.05, emit=lambda n, **f: events.append((n, f)))
    engine.blocks[7] = threading.Event()  # never set: only the abort ends it
    call = _Call(switch, 7)
    _wait(lambda: engine.entered == [7])
    sw = _Switch(switch, lambda: engine.load(Path("r1"), 1))
    sw.join(10)
    call.join(10)
    assert sw.error is None and call.error is None  # the harness never sees the abort
    assert engine.aborts == 1 and engine.entered == [7, 7]  # the same request, sent again
    assert call.result.weight_version == 1 and call.result.final_weight_version == 1  # one version only
    assert switch.aborted_total == 1 and switch.resent_total == 1
    (event,) = _events(events, SWITCH_EVENT)
    assert event["aborted_calls"] == 1 and event["resent_calls"] == 1 and event["resent_prompt_tokens"] == 3
    assert event["wait_s"] >= 0.05
    _wait(lambda: _events(events, FIRST_CALLS_EVENT))
    (first,) = _events(events, FIRST_CALLS_EVENT)
    assert first["calls"] == 1 and first["policy_version"] == 1 and first["prompt_tokens_max"] == 3


def test_a_call_that_arrives_while_the_gate_is_closed_waits_for_the_load():
    engine = _engine()
    events: list = []
    switch = TurnSwitch(engine, wait_s=30.0, emit=lambda n, **f: events.append((n, f)))
    engine.blocks[1] = threading.Event()
    running = _Call(switch, 1)
    _wait(lambda: engine.entered == [1])
    sw = _Switch(switch, lambda: engine.load(Path("r1"), 1))
    _wait(lambda: switch.closed)
    held = _Call(switch, 2)  # e.g. a sidecar call the gateway does not record: the same engine path
    time.sleep(0.05)
    assert engine.entered == [1] and held.result is None  # held in the switch, not sent
    engine.blocks[1].set()
    for thread in (running, sw, held):
        thread.join(10)
    assert held.error is None and held.result.weight_version == 1
    assert running.result.weight_version == 0
    (event,) = _events(events, SWITCH_EVENT)
    assert event["blocked_calls"] == 1
    _wait(lambda: _events(events, FIRST_CALLS_EVENT))
    assert _events(events, FIRST_CALLS_EVENT)[0]["calls"] == 1


def test_without_abort_the_switch_waits_for_the_running_call():
    engine = _engine(NoAbortEngine)
    switch = TurnSwitch(engine, wait_s=0.01)
    engine.blocks[1] = threading.Event()
    call = _Call(switch, 1)
    _wait(lambda: engine.entered == [1])
    sw = _Switch(switch, lambda: engine.load(Path("r1"), 1))
    time.sleep(0.1)  # ten times the wait: nothing to abort with, so it waits
    assert switch.closed and engine.served_version() == 0
    engine.blocks[1].set()
    sw.join(10)
    call.join(10)
    assert call.result.weight_version == 0 and engine.served_version() == 1 and switch.aborted_total == 0


def test_an_idle_switch_loads_at_once():
    engine = _engine()
    switch = TurnSwitch(engine, wait_s=30.0)
    seen = []

    def load():
        seen.append((switch.closed, switch.holds_weights()))
        engine.load(Path("r1"), 1)

    started = time.monotonic()
    switch.switch(load)
    assert time.monotonic() - started < 1.0
    assert seen == [(True, False)] and not switch.closed and switch.holds_weights()


def test_a_failed_load_opens_the_gate_and_reports_it():
    engine = _engine()
    events: list = []
    switch = TurnSwitch(engine, wait_s=30.0, emit=lambda n, **f: events.append((n, f)))
    engine.fail_load = "boom"
    with pytest.raises(SamplerEngineError, match="boom"):
        switch.switch(lambda: engine.load(Path("r1"), 1))
    assert not switch.closed
    (event,) = _events(events, SWITCH_EVENT)
    assert event["loaded"] is False and event["to_version"] == 0
    call = _Call(switch, 1)
    call.join(10)
    assert call.result.weight_version == 0


def test_a_load_outside_the_switch_inside_a_call_is_stamped_with_both_versions():
    """The records proxy refuses such a completion (one generation, two versions)."""
    engine = _engine()
    switch = TurnSwitch(engine, wait_s=30.0)
    engine.blocks[1] = threading.Event()
    call = _Call(switch, 1)
    _wait(lambda: engine.entered == [1])
    engine.load(Path("r1"), 1)  # not through the switch
    engine.blocks[1].set()
    call.join(10)
    assert (call.result.weight_version, call.result.final_weight_version) == (0, 1)


def test_an_error_of_a_call_not_aborted_reaches_the_caller():
    engine = _engine()
    switch = TurnSwitch(engine, wait_s=30.0)
    engine.stopped = True
    call = _Call(switch, 1)
    call.join(10)
    assert isinstance(call.error, SamplerEngineError) and switch.resent_total == 0


def test_the_switch_is_the_engine_for_everything_else():
    engine = _engine()
    switch = TurnSwitch(engine, wait_s=1.0)
    assert switch.identity == engine.identity and switch.max_model_len == engine.max_model_len
    assert switch.served_version() == 0 and turn_switched(switch) and not turn_switched(engine)
    with pytest.raises(ValueError, match="wait_s"):
        TurnSwitch(engine, wait_s=-1)


def test_routing_keywords_reach_the_engine_and_none_are_added():
    seen = []

    class Routed:
        def served_version(self):
            return 3

        def generate_tokens(self, prompts, sampling, *, stop_token_ids=(), **routing):
            seen.append(routing)
            return [[]]

    switch = TurnSwitch(Routed(), wait_s=1.0)
    switch.generate_tokens([[1, 2]], None, affinity="session-7")
    switch.generate_tokens([[1, 2]], None)
    assert seen == [{"affinity": "session-7"}, {}]


def test_the_switch_passes_the_token_engine_check_by_its_class_members():
    # Python 3.12 checks a runtime protocol with inspect.getattr_static: __getattr__ is
    # invisible to it, so every TokenSamplerEngine member must be on the class
    import inspect
    import typing

    from yeto.rl.engine.sampler_engine import TokenSamplerEngine

    switch = TurnSwitch(_engine(), wait_s=1.0)
    members = sorted(typing._get_protocol_attrs(TokenSamplerEngine))
    missing = [m for m in members if not hasattr(inspect.getattr_static(switch, m, None), "__get__")
               and inspect.getattr_static(switch, m, None) is None]
    assert missing == [] and isinstance(switch, TokenSamplerEngine)


def test_reloads_in_place_reads_the_engine():
    assert reloads_in_place(FakeEngine()) and not reloads_in_place(FakeEngine(in_place=False))

    class Server:
        class config:  # noqa: N801 - a ServerConfig stand-in
            in_place_reload = False

    assert not reloads_in_place(Server())
    Server.config.in_place_reload = True
    assert reloads_in_place(Server())


# ---------------------------------------------------------------------- the spec
def _k31_spec() -> dict:
    return json.loads((REPO / "examples/k31/sampler-spec.nc-mi355x-vllm-agentic-262k.json").read_text())


def test_turn_is_accepted_on_an_in_place_vllm_and_sglang_engine():
    spec = _k31_spec()
    assert ar.turn_settings(spec) is None and ar.spec_drains(spec)  # the example as it is: drain
    spec["agentic"]["weight_switch"] = "turn"
    assert ar.turn_settings(spec) == pytest.approx(8192 * 0.05) and not ar.spec_drains(spec)
    spec["agentic"]["turn_wait_s"] = 120
    assert ar.turn_settings(spec) == 120.0
    spec["agentic"]["turn_wait_s"] = None
    assert ar.turn_settings(spec) is None
    sglang = {"engine": {"adapter": "sglang-server", "server": {"in_place_reload": True}},
              "agentic": {"weight_switch": "turn", "turn_max_tokens": 1024}}
    assert ar.turn_settings(sglang) == pytest.approx(1024 * 0.05)
    fake = {"engine": {"adapter": "fake", "kwargs": {}}, "agentic": {"weight_switch": "turn", "turn_wait_s": 5}}
    assert ar.turn_settings(fake) == 5.0
    assert ar.drain_timeout_warning(spec) is None  # no drain, no drain warning


def test_a_long_post_load_probe_in_turn_mode_is_warned():
    spec = _k31_spec()
    assert ar.turn_checks_warning(spec) is None  # drain: the checks run while no call is held
    spec["agentic"]["weight_switch"] = "turn"
    warning = ar.turn_checks_warning(spec)  # the example keeps the default probe length
    assert warning is not None and "checks.fixed_max_tokens 2048" in warning and "about 102.4 s" in warning
    spec["checks"]["fixed_max_tokens"] = 96
    assert ar.turn_checks_warning(spec) is None
    spec["checks"]["fixed_max_tokens"] = 4096
    spec["checks"]["fixed_prompts"] = []  # no probe at all
    assert ar.turn_checks_warning(spec) is None


def test_turn_is_refused_on_an_engine_that_restarts_to_load():
    spec = _k31_spec()
    spec["agentic"]["weight_switch"] = "turn"
    spec["engine"]["server"]["in_place_reload"] = False
    with pytest.raises(HarnessConfigError, match=r"weight_switch turn needs an engine that loads a release into "
                                                  r"the running server \(engine.server.in_place_reload true\)"):
        ar.turn_settings(spec)
    with pytest.raises(HarnessConfigError, match="turn_wait_s must be a number >= 0"):
        ar.turn_settings({"engine": {"adapter": "fake"}, "agentic": {"weight_switch": "turn", "turn_wait_s": -1}})
    with pytest.raises(HarnessConfigError, match="weight_switch must be one of"):
        ar.turn_settings({"agentic": {"weight_switch": "tokens"}})


def test_the_round_refuses_turn_without_a_switch_or_an_in_place_engine(tmp_path):
    def make(engine, **kw):
        sampling = SamplingParams(max_tokens=8, n=N)
        return AgenticRound(engine, GroupWriter(FileSampleBuffer(CheckpointStore(tmp_path), batch_size=1), "s"),
                            recorder=None, harness=None, max_in_flight=1, max_response_len=8, min_samples=1,
                            prompts=lambda r: [], sampling=sampling, weight_switch="turn",
                            provenance=Provenance.of(engine.identity, sampler_id="s", sampling=sampling),
                            emit=lambda n, **f: None, loop=_NoLoop(), **kw)

    engine = _engine()
    with pytest.raises(ValueError, match="needs the TurnSwitch"):
        make(engine)
    restart = _engine(in_place=False)
    with pytest.raises(ValueError, match="in_place_reload"):
        make(restart, turn_switch=TurnSwitch(restart, wait_s=1.0))
    switch = TurnSwitch(engine, wait_s=1.0)
    rnd = make(engine, turn_switch=switch)
    assert rnd.turn_switch is switch and rnd.loads_in_round and not rnd.live
    assert rnd.holds_weights()  # the gate is open
    switch._closed = True
    assert not rnd.holds_weights()  # closed, nothing running: the follower may load


class _NoLoop:
    def close(self):
        pass


# ---------------------------------------------------------------------- the round
class TurnRecorder:
    """Each harness turn is a real model call through the switch; the turn's version
    is the one the switch stamped on the completion."""

    def __init__(self, switch: TurnSwitch) -> None:
        self.switch = switch
        self.turns: dict[str, list[TokenTurn]] = {}

    async def open(self, trajectory_id, sampling_params):
        self.turns[trajectory_id] = []
        return f"http://unused/{trajectory_id}"

    async def call(self, trajectory_id):
        turns = self.turns[trajectory_id]
        stream = list(turns[-1].prompt_ids + turns[-1].completion_ids) if turns else [1, 2]
        prompt = (*stream, 5) if turns else tuple(stream)
        (group,) = await asyncio.to_thread(self.switch.generate_tokens, [list(prompt)], SAMPLING)
        c = group[0]
        turns.append(TokenTurn(prompt_ids=prompt, completion_ids=c.token_ids, completion_logprobs=c.logprobs,
                               policy_version=c.weight_version))

    async def close(self, trajectory_id):
        return self.turns.pop(trajectory_id)


class TurnHarness:
    """Two model calls per trial; between them a trial of a prompt in ``pauses``
    waits until its event is set."""

    def __init__(self, recorder: TurnRecorder, *, on_start=None) -> None:
        self.recorder = recorder
        self.pauses: dict[str, threading.Event] = {}
        self.midway: list[str] = []
        self.on_start = on_start or (lambda prompt: None)

    async def run(self, task, endpoint):
        tid = endpoint.rsplit("/", 1)[-1]
        prompt = tid.split("-")[2]
        self.on_start(prompt)
        await self.recorder.call(tid)
        self.midway.append(tid)
        pause = self.pauses.get(prompt)
        while pause is not None and not pause.is_set():
            await asyncio.sleep(0.005)
        await self.recorder.call(tid)
        return TrialVerdict(rewards={"reward": 1.0})


class Prompts:
    def __init__(self, rounds: dict[int, list[str]]) -> None:
        self.rounds = rounds

    def __call__(self, rollout_id):
        return [PromptItem(p, f"task {p}", metadata={"agent_task": {"instance_id": "fix-git", "agent_name": "x"}})
                for p in self.rounds.get(rollout_id, [])]


def _entries(tmp_path: Path):
    reader = FileSampleBuffer(CheckpointStore(tmp_path), batch_size=1)
    reader.refresh()
    entries = [s.entry for s in reader.select("t", 100)]
    return entries, {e.sample_id: decode_group(reader.read_payload(e.payload_ref)) for e in entries}


def test_a_trial_across_a_turn_switch_stays_in_its_group_with_both_versions(tmp_path):
    engine = _engine()
    events: list = []
    switch = TurnSwitch(engine, wait_s=30.0)
    recorder = TurnRecorder(switch)
    harness = TurnHarness(recorder)
    harness.pauses["a"] = threading.Event()
    sampling = SamplingParams(max_tokens=8, n=N)
    buffer = FileSampleBuffer(CheckpointStore(tmp_path), batch_size=1)
    rnd = AgenticRound(engine, GroupWriter(buffer, "s"), recorder=recorder, harness=harness, max_in_flight=4,
                       max_response_len=64, min_samples=1, task_defaults={"provider": "docker"},
                       prompts=Prompts({0: ["a"]}), sampling=sampling,
                       provenance=Provenance.of(engine.identity, sampler_id="s", sampling=sampling),
                       emit=lambda n, **f: events.append((n, f)), weight_switch="turn", turn_switch=switch,
                       release_poll_s=0.0, wait_s=0.005)
    rnd.release_pending = lambda: 9  # never drained for in turn mode
    try:
        rnd(0)
        _wait(lambda: len(harness.midway) == N)  # both trials made their v0 call and wait on a "tool"
        assert switch.switch(lambda: engine.load(Path("r1"), 1)) is not None  # nothing runs: at once
        harness.pauses["a"].set()
        rnd.flush()
    finally:
        rnd.close()
    entries, payloads = _entries(tmp_path)
    assert [(e.sample_id, e.behavior_version) for e in entries] == [("s-r0-a", 0)]
    for sample in payloads["s-r0-a"]:
        assert sample["metadata"]["weight_version"] == "0" and sample["metadata"]["final_weight_version"] == "1"
    (group,) = _events(events, GROUP_EVENT)
    assert group["kept"] == N and group["lost"] == {} and group["versions"] == [0, 1]
    assert group["weight_switch"] == "turn" and not _events(events, DRAIN_EVENT)
    switches = _events(events, SWITCH_EVENT)  # the round wires its emit into the switch
    assert len(switches) == 1 and switches[0]["from_version"] == 0 and switches[0]["to_version"] == 1
    # the trainer's age rule is unchanged: a group is as old as its oldest token's version
    assert is_over_age(entries[0].behavior_version, 3, 2) and not is_over_age(entries[0].behavior_version, 2, 2)


def test_the_island_loads_through_the_switch_while_trials_run(tmp_path):
    store = CheckpointStore(tmp_path)
    releases = PolicyReleaseStore(store)
    buffer = FileSampleBuffer(store, batch_size=1)
    engine = GatedEngine()
    events: list = []
    switch = TurnSwitch(engine, wait_s=30.0)
    recorder = TurnRecorder(switch)

    def publish(prompt):
        if prompt == "a" and releases.latest() is None:
            releases.release(1, "h1", lambda d: (d / "model.safetensors").write_text("w"))

    harness = TurnHarness(recorder, on_start=publish)
    harness.pauses["a"] = threading.Event()
    config = EngineSamplerConfig(sampler_id="s", num_rollouts=2, max_backlog_groups=100,
                                 sampling=SamplingParams(max_tokens=8, n=N), max_prompt_tokens=1024, poll_s=0.0,
                                 live_poll_s=0.01)

    class AfterLoad(Prompts):
        def __call__(self, rollout_id):
            if rollout_id:  # round 1 starts once the release loaded (while "a" still runs)
                _wait(lambda: engine.served_version() == 1)
                harness.pauses["a"].set()
            return super().__call__(rollout_id)

    def make(engine_, writer, **kw):
        return AgenticRound(engine_, writer, recorder=recorder, harness=harness, max_in_flight=4,
                            max_response_len=64, min_samples=1, task_defaults={"provider": "docker"},
                            release_poll_s=0.0, wait_s=0.005, weight_switch="turn", turn_switch=switch, **kw)

    island = build_engine_sampler(config, engine=engine, releases=releases, buffer=buffer,
                                  emit=lambda n, **f: events.append((n, f)), prompts=AfterLoad({0: ["a"], 1: ["b"]}),
                                  reward=lambda item, c: 0.0, sleep=lambda s: None, make_round=make,
                                  checks=PostLoadChecks(expected_expert_matrices=None, require_fixed_answers=False))
    assert isinstance(island.follower, PolicyFollower) and island.follower.live_update is True
    assert island.follower.switch == switch.switch and island.follower.hold == island.round.holds_weights
    try:
        assert island.run() == 2
    finally:
        island.round.close()
    entries, payloads = _entries(tmp_path)
    assert {e.sample_id: e.behavior_version for e in entries} == {"s-r0-a": 0, "s-r1-b": 1}
    assert {s["metadata"]["final_weight_version"] for s in payloads["s-r0-a"]} == {"1"}
    assert not _events(events, DRAIN_EVENT)
    (event,) = _events(events, SWITCH_EVENT)
    assert event["seq"] is not None and event["to_version"] == 1 and event["loaded"]
    groups = _events(events, GROUP_EVENT)
    assert all(g["lost"] == {} for g in groups)


def test_round_factory_wraps_the_proxy_engine_in_the_switch(tmp_path, monkeypatch):
    """round_factory checks the switch before anything starts and hands the switch to
    both the records proxy and the round."""
    from yeto.rl.harness import chat_templates, harbor
    from yeto.rl.harness.gateway import proxy as proxy_mod
    from yeto.rl.harness.gateway import recorder as recorder_mod

    seen = {}

    class Proxy:
        def __init__(self, engine, *a, **kw):
            seen["engine"] = engine

    monkeypatch.setattr(proxy_mod, "RecordsProxy", Proxy)
    monkeypatch.setattr(recorder_mod, "ProxyTokenRecorder", lambda *a, **k: object())
    monkeypatch.setattr(chat_templates.ChatTemplate, "load", classmethod(lambda cls, *a, **k: object()))
    monkeypatch.setattr(harbor, "HarborHarness", lambda *a, **k: object())
    monkeypatch.setattr(harbor.HarborSettings, "from_env",
                        classmethod(lambda cls: harbor.HarborSettings(tasks_dir=Path("tasks"))))
    spec = {"sampling": {"n": 2}, "base_dir": str(tmp_path),
            "engine": {"adapter": "fake", "kwargs": {}},
            "agentic": {"template": "chatml", "turn_max_tokens": 64, "max_in_flight": 2, "max_response_len": 128,
                        "weight_switch": "turn", "turn_wait_s": 7}}
    engine = _engine()
    make = ar.round_factory(spec, engine, {})
    assert isinstance(seen["engine"], TurnSwitch) and seen["engine"].engine is engine
    assert seen["engine"].wait_s == 7.0
    sampling = SamplingParams(max_tokens=8, n=2)
    rnd = make(engine, GroupWriter(FileSampleBuffer(CheckpointStore(tmp_path), batch_size=1), "s"),
               prompts=lambda r: [], sampling=sampling, emit=lambda n, **f: None,
               provenance=Provenance.of(engine.identity, sampler_id="s", sampling=sampling))
    try:
        assert rnd.turn_switch is seen["engine"] and rnd.weight_switch == "turn"
    finally:
        rnd.close()
    spec["agentic"]["weight_switch"] = "drain"
    ar.round_factory(spec, engine, {})
    assert seen["engine"] is engine  # drain: the engine itself, as before
    restart = _engine(in_place=False)
    spec["agentic"]["weight_switch"] = "turn"
    spec["engine"]["kwargs"] = {"in_place": False}
    with pytest.raises(HarnessConfigError, match="in_place_reload"):
        ar.round_factory(spec, restart, {})


def test_vllm_abort_generations_aborts_then_resumes():
    from yeto.rl.adapters.sampler_engines.server import ServerConfig
    from yeto.rl.adapters.sampler_engines.vllm_server import VllmOptions, VllmServerEngine

    calls = []

    class Proc:
        pid = 1

        def poll(self):
            return None

    def http(method, url, body, timeout):
        calls.append((method, url.split("8000", 1)[1]))
        return 200, {}

    def config(in_place):
        return ServerConfig(base_dir=Path("/m"), card_model="MI355X", device_family="rocm", engine_version="v",
                            precision="mxfp4", quant_scheme="mxfp4", topology="tp8", max_model_len=4096,
                            port=8000, in_place_reload=in_place)

    rocm = VllmOptions(platform="rocm", tp=8)
    engine = VllmServerEngine(config(True), rocm, http=http, run=lambda argv: "")
    engine._process = Proc()
    engine.abort_generations()
    assert calls == [("POST", "/pause?mode=abort"), ("POST", "/resume")]
    off = VllmServerEngine(config(False), rocm, http=http, run=lambda argv: "")
    off._process = Proc()
    with pytest.raises(SamplerEngineError, match="dev-mode routers"):
        off.abort_generations()
