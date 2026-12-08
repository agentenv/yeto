"""The session host end to end: an engine sampler whose
engine is a pool of ``vllm-agent`` engines, its loader and release store over the
engines' agents, and the records proxy over the pool.

* With no engine up the host waits (``rl_sampler_waiting reason=engines``) without
  a limit and never resolves a release on its own disk.
* The records proxy routes each trajectory by its id; a call the pool cannot place
  within its wait limit ends the trajectory (409, invalidated, the trial is not run
  again) instead of a 502 the agent would retry; a call the turn switch aborts is
  sent again and never reaches the proxy; the engine calls run on their own executor.
* Real HTTP end to end: two engine agents (``EngineAgent`` over a fake node engine)
  and two fake vLLM servers, the host pool, ``AgentResolvingReleases``,
  ``PoolReleaseLoader``, a turn switch, the records proxy and a Codex-like harness.
  One vLLM server dies after its first completion; the trajectory finishes on the
  other engine, no trial is ABORTED, the group is written and the pool counts the
  migration.

CPU only; the Qwen3 tokenizer from the local HF cache (skip if absent)."""
from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from test_agentic_engine_sampler import TASK, Agent
from test_records_proxy import SCRIPT, SIGNED, ScriptedModel, _template, responses_body, user_item
from yeto.rl.adapters.sampler_engines.fake import FakeEngine
from yeto.rl.engine import engine_agent as ea
from yeto.rl.engine import engine_agent_entry as agent_entry
from yeto.rl.engine import engine_sampler_entry as entry
from yeto.rl.engine.agentic_round import AgenticRound
from yeto.rl.engine.buffer_payload import decode_group
from yeto.rl.engine.engine_pool import CallAborted, EnginePool, NoHealthyEngine
from yeto.rl.engine.engine_provenance import TURN_ENGINE_ID
from yeto.rl.engine.engine_sampler import EngineSamplerConfig, PromptItem, build_engine_sampler
from yeto.rl.engine.host_loader import WAITING_EVENT, AgentResolvingReleases, PoolReleaseLoader, build_host_pool
from yeto.rl.engine.policy_release import PolicyReleaseStore
from yeto.rl.engine.resume import CheckpointStore
from yeto.rl.engine.sample_buffer import FileSampleBuffer
from yeto.rl.engine.sampler_checks import PostLoadChecks
from yeto.rl.engine.sampler_engine import SamplerEngineError, SamplingParams
from yeto.rl.engine.session_host import parse_session_host
from yeto.rl.engine.turn_switch import TurnSwitch
from yeto.rl.harness.gateway.proxy import RecordsProxy
from yeto.rl.harness.gateway.recorder import ProxyTokenRecorder

pytest.importorskip("aiohttp")

SECRET = "host-secret"
SECRET_ENV = "YETO_TEST_AGENT_SECRET"


@pytest.fixture(scope="module")
def qwen():
    return _template("qwen3")


def _host_spec(engines, **server):
    """A sampler spec's engine section and ``session_host`` with ``engines``
    (``[(id, vllm url, agent url)]``), the secret in :data:`SECRET_ENV`."""
    values = dict(base_dir="/remote/models/base", card_model="MI355X", device_family="rocm",
                  engine_version="k31-test", precision="bf16", quant_scheme="bf16", topology="tp8",
                  max_model_len=32768, host="127.0.0.1", port=30000, in_place_reload=True,
                  start_timeout_s=2.0, request_timeout_s=30.0)
    values.update(server)
    return {"engine": {"factory": "yeto.rl.adapters.sampler_engines.from_spec:build", "adapter": "vllm-server",
                       "platform": "rocm", "server": values,
                       "options": {"tp": 8, "agent_state_ttl_s": 0.0, "agent_poll_s": 0.05}},
            "session_host": {"host": "setup", "docker_host": "unix:///var/run/docker.sock",
                             "proxy_listen": "127.0.0.1:18080", "tokenizer": "/srv/tokenizer",
                             "engines": {"static": [{"id": i, "vllm": v, "agent": a} for i, v, a in engines],
                                         "agent_secret": {"env": SECRET_ENV}, "wait_limit_s": 30,
                                         "health_failures": 1, "prefetch_quorum_s": 30}}}


def _free_port():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ------------------------------------------------------------------ start: wait for the engines

def test_the_host_waits_for_its_engines_and_never_resolves_a_release_itself(tmp_path, monkeypatch):
    """No engine answers (nothing listens at their ports): the start waits with the
    ``rl_sampler_waiting reason=engines`` heartbeat until the island stops it;
    ``start_on_latest`` takes the newest release's version and resolves nothing."""
    monkeypatch.setenv(SECRET_ENV, SECRET)
    monkeypatch.setenv("YETO_RL_RELEASE_SPREAD_S", "0")
    spec = _host_spec([(f"e{k}", f"http://127.0.0.1:{_free_port()}", f"http://127.0.0.1:{_free_port()}")
                       for k in range(2)])
    host = parse_session_host(spec)
    pool = entry.session_host_pool(spec, host)
    assert sorted(pool.members()) == ["e0", "e1"]
    assert {type(m.engine).__name__ for m in pool.members().values()} == {"AgentEngine"}
    assert pool.wait_limit_s == 30 and pool.health_failures == 1
    releases = PolicyReleaseStore(CheckpointStore(tmp_path / "store"), keep=4)
    releases.release(1, "h1", lambda d: (d / "model.safetensors").write_text("w"))

    def no_resolve(*a, **k):
        raise AssertionError("the session host resolved a release on its own disk")

    monkeypatch.setattr(PolicyReleaseStore, "resolve", no_resolve)
    events: list[tuple[str, dict]] = []
    config = entry.host_start_on_latest(releases, EngineSamplerConfig(sampler_id="host-0", num_rollouts=1,
                                                                      max_backlog_groups=4,
                                                                      sampling=SamplingParams(max_tokens=8),
                                                                      max_prompt_tokens=64),
                                        lambda event, **f: events.append((event, f)))
    assert config.base_version == 1
    assert events == [("rl_sampler_start_on_latest", {"base_version": 1, "base_dir": None,
                                                      "resolved_on": "engines"})]
    waits: list[dict] = []
    loader = PoolReleaseLoader(pool, lambda event, **f: waits.append(f) if event == WAITING_EVENT else None,
                               should_stop=lambda: len(waits) >= 3, heartbeat_s=0.0, poll_s=0.01)
    try:
        loader.start(None, config.base_version, release=releases.latest())
    finally:
        pool.stop()
    assert len(waits) == 3 and not loader.started and not loader.ready
    assert {w["reason"] for w in waits} == {"engines"}
    assert all(set(w["engines"]) == {"e0", "e1"} for w in waits)


def test_the_sandbox_gate_of_a_session_host_counts_its_own_daemon(tmp_path):
    """The gate of a session host takes the entry of ``session_host.host`` and
    reaches that host's daemon through ``session_host.docker_host`` (its own socket);
    without ``session_host`` the same spec takes the remote ``docker_host`` as before."""
    from yeto.rl.engine import store_dispense as sd
    from yeto.sandbox.gate import gate_from_spec

    envs = {"run": "r1", "hosts": [{"name": "sbx-a", "docker_host": "ssh://sbx@192.0.2.11", "max_sandboxes": 64},
                                   {"name": "sbx-b", "docker_host": "ssh://sbx@192.0.2.12", "max_sandboxes": 64}]}
    spec = {"sampling": {"n": 8}, "agentic": {"task_defaults": {"provider": "remote-docker"}, "envs": envs}}
    hosted = {**spec, "session_host": {"host": "sbx-b", "docker_host": "unix:///run/docker.sock",
                                       "proxy_listen": "172.17.0.1:18080", "tokenizer": "/srv/tokenizer",
                                       "engines": {"static": [{"id": "e0", "vllm": "http://127.0.0.1:31000",
                                                               "agent": "http://127.0.0.1:32000"}],
                                                   "agent_secret": {"env": SECRET_ENV}}}}
    reached: list[str] = []

    def factory(host):
        reached.append(host.docker_host)
        return None

    env = {"HARBOR_ENV_KWARGS": '{"docker_host": "ssh://sbx@192.0.2.11"}'}
    gate = gate_from_spec(hosted, sd.DirObjects(tmp_path), environ=env, docker_factory=factory)
    assert gate.host_name == "sbx-b" and reached == ["unix:///run/docker.sock"]
    gate = gate_from_spec(hosted, sd.DirObjects(tmp_path), environ={**env, "YETO_SANDBOX_HOST": "sbx-a"},
                          docker_factory=factory)
    assert gate.host_name == "sbx-a" and reached[-1] == "unix:///run/docker.sock"  # the name wins, the socket stays
    gate = gate_from_spec(spec, sd.DirObjects(tmp_path), environ=env, docker_factory=factory)
    assert gate.host_name == "sbx-a" and reached[-1] == "ssh://sbx@192.0.2.11"  # no session host: as before


def test_round_factory_on_a_session_host(tmp_path, monkeypatch):
    """The host's tokenizer directory, the records proxy on ``proxy_listen`` (also its
    public base, no path secret needed for the local bridge), its own engine
    executor, and a round that does not stop while no engine serves."""
    from pathlib import Path

    from yeto.rl.engine import agentic_round as ar
    from yeto.rl.engine.buffer_payload import GroupWriter
    from yeto.rl.engine.sampler_engine import Provenance
    from yeto.rl.harness import chat_templates, harbor
    from yeto.rl.harness.gateway import proxy as proxy_mod
    from yeto.rl.harness.gateway import recorder as recorder_mod

    seen: dict = {}

    class Proxy:
        def __init__(self, engine, *a, **kw):
            seen["engine"], seen["proxy_kw"] = engine, kw

    def recorder(proxy, **kw):
        seen["recorder_kw"] = kw
        return object()

    def load(cls, name, *, tokenizer_path=None, **kw):
        seen["tokenizer"] = tokenizer_path
        return object()

    monkeypatch.setattr(proxy_mod, "RecordsProxy", Proxy)
    monkeypatch.setattr(recorder_mod, "ProxyTokenRecorder", recorder)
    monkeypatch.setattr(chat_templates.ChatTemplate, "load", classmethod(load))
    monkeypatch.setattr(harbor, "HarborHarness", lambda *a, **k: object())
    monkeypatch.setattr(harbor.HarborSettings, "from_env",
                        classmethod(lambda cls: harbor.HarborSettings(tasks_dir=Path("tasks"))))
    spec = {"sampling": {"n": 2}, "base_dir": "/models/not-on-this-host", "engine": {"adapter": "fake", "kwargs": {}},
            "agentic": {"template": "chatml", "turn_max_tokens": 64, "max_in_flight": 3, "max_response_len": 128,
                        "weight_switch": "drain"},
            "session_host": {"host": "setup", "docker_host": "unix:///var/run/docker.sock",
                             "proxy_listen": "172.17.0.1:18080", "tokenizer": "/srv/tokenizer",
                             "engines": {"static": [{"id": "e0", "vllm": "http://127.0.0.1:31000",
                                                     "agent": "http://127.0.0.1:32000"}],
                                         "agent_secret": {"env": SECRET_ENV}}}}
    engine = FakeEngine()
    engine.start(None, 0)
    make = ar.round_factory(spec, engine, {})
    assert seen["tokenizer"] == "/srv/tokenizer"
    assert (seen["recorder_kw"]["host"], seen["recorder_kw"]["port"]) == ("172.17.0.1", 18080)
    assert seen["recorder_kw"]["public_base"] == "http://172.17.0.1:18080"
    executor = seen["proxy_kw"]["engine_executor"]
    assert executor._max_workers == 3 + 4
    sampling = SamplingParams(max_tokens=8, n=2)
    rnd = make(engine, GroupWriter(FileSampleBuffer(CheckpointStore(tmp_path), batch_size=1), "s"),
               prompts=lambda r: [], sampling=sampling, emit=lambda n, **f: None,
               provenance=Provenance.of(engine.identity, sampler_id="s", sampling=sampling))
    try:
        assert rnd.engine_waits is True and executor in rnd.loop.executors
    finally:
        rnd.close()
    plain = {k: v for k, v in spec.items() if k != "session_host"}
    ar.round_factory(plain, engine, {})
    assert seen["tokenizer"] == "/models/not-on-this-host" and "engine_executor" not in seen["proxy_kw"]
    assert seen["recorder_kw"]["public_base"] is None


# ------------------------------------------------------------------ the records proxy over a pool

class _Member(FakeEngine):
    """A pool member over a scripted model: blocks on ``gate``; its abort ends the
    calls in flight (only those) as vLLM's ``/pause?mode=abort`` does; records the
    calling thread."""

    pool_member = True

    def __init__(self, model):
        super().__init__(token_reply=model, in_place=True)
        self.gate: threading.Event | None = None
        self.entered = threading.Event()
        self.faults: list[Exception] = []
        self.threads: list[str] = []
        self.calls = 0
        self.running: set = set()
        self.aborted: set = set()
        self._lock = threading.Lock()

    def generate_tokens(self, prompts, sampling, *, stop_token_ids=()):
        token = object()
        with self._lock:
            self.calls += 1
            self.running.add(token)
            self.threads.append(threading.current_thread().name)
        try:
            self.entered.set()
            gate = self.gate
            if gate is not None:
                assert gate.wait(10)
                self.gate = None
            with self._lock:
                aborted = token in self.aborted
                fault = self.faults.pop(0) if self.faults else None
            if aborted:
                raise SamplerEngineError("vllm finish_reason 'abort'")
            if fault is not None:
                raise fault
            return super().generate_tokens(prompts, sampling, stop_token_ids=stop_token_ids)
        finally:
            with self._lock:
                self.running.discard(token)
                self.aborted.discard(token)

    def abort_generations(self):
        with self._lock:  # only the calls running now, as vLLM's abort
            self.aborted |= self.running
        if self.gate is not None:
            self.gate.set()

    def check_health(self):
        pass


def _member_pool(qwen, *, replies=3, **kw):
    member = _Member(ScriptedModel(qwen, copy.deepcopy(SCRIPT)[:replies]))
    kw.setdefault("probe_interval_s", None)
    pool = EnginePool({"e0": member}, **kw)
    pool.start(None, 5)
    return pool, member


def test_an_engine_outage_past_the_wait_limit_ends_the_trajectory_not_a_502(qwen):
    from aiohttp.test_utils import TestClient, TestServer

    pool, member = _member_pool(qwen, wait_limit_s=0.0)
    proxy = RecordsProxy(TurnSwitch(pool, wait_s=30.0), qwen, model="policy", signed_sampling=SIGNED)
    tid = proxy.open("traj-outage")
    pool.mark_down("e0", "the node is being replaced")

    async def go():
        async with TestClient(TestServer(proxy.app())) as client:
            url = f"{proxy.path(tid)}/v1/responses"
            body = responses_body([user_item("read a.txt")])
            first = await client.post(url, json=body)
            again = await client.post(url, json=body)  # an agent that tries again anyway
            return first.status, await first.text(), again.status

    status, text, again = asyncio.run(go())
    assert status == 409 and again == 409, text
    invalid = proxy.gateway.snapshot(tid)["invalidated"]
    assert invalid.startswith("engine_unavailable: engine pool: no engine up")
    assert member.calls == 0 and pool.stats()["waits"] >= 1
    pool.stop()


def test_the_pools_no_healthy_engine_never_reaches_the_agent_as_an_engine_error(qwen):
    """Directly at the backend: NoHealthyEngine becomes the gateway's trajectory end
    (the records gateway's TrajectoryInvalid), any other engine error stays a 502."""
    from yeto.rl.harness.gateway.core import TrajectoryInvalid

    pool, member = _member_pool(qwen, wait_limit_s=0.0)
    proxy = RecordsProxy(pool, qwen, model="policy", signed_sampling=SIGNED)
    pool.mark_down("e0", "x")
    with pytest.raises(TrajectoryInvalid, match="engine_unavailable"):
        asyncio.run(proxy.handle("responses", responses_body([user_item("go")]), trajectory_id="t"))
    pool.mark_up("e0")
    member.faults.append(SamplerEngineError("vllm returned 0 choices for 1 x 1"))
    with pytest.raises(SamplerEngineError) as info:
        asyncio.run(proxy.handle("responses", responses_body([user_item("go")]), trajectory_id="u"))
    assert not isinstance(info.value, (NoHealthyEngine, CallAborted))
    pool.stop()


def test_a_call_the_turn_switch_aborts_is_sent_again_and_never_reaches_the_proxy(qwen):
    """The switch closes the gate, gives the running call no time (wait_s 0) and
    aborts it on the pool: the pool ends it with CallAborted, the switch sends it
    again after the load, and the proxy records one turn at the new version. The
    call carries its session's affinity key and runs on the records executor."""
    pool, member = _member_pool(qwen)
    switch = TurnSwitch(pool, wait_s=0.0)
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="records-engine")
    proxy = RecordsProxy(switch, qwen, model="policy", signed_sampling=SIGNED, engine_executor=executor)
    callers: list[str] = []
    inner = switch.generate_tokens_routed
    keys: list = []

    def recording(*args, **kw):
        callers.append(threading.current_thread().name)
        keys.append(kw.get("affinity"))
        return inner(*args, **kw)

    switch.generate_tokens_routed = recording
    member.gate = threading.Event()
    out: dict = {}

    def turn():
        try:
            out["response"] = asyncio.run(proxy.handle("responses", responses_body([user_item("go")]),
                                                       trajectory_id="traj-a"))
        except BaseException as error:  # noqa: BLE001 - handed to the test
            out["error"] = error

    caller = threading.Thread(target=turn, daemon=True)
    caller.start()
    assert member.entered.wait(10)
    switch.switch(lambda: pool.load(None, 6))
    caller.join(10)
    assert "error" not in out, repr(out.get("error"))
    assert out["response"]["status"] == "completed"
    assert pool.stats()["aborted"] == 1 and switch.aborted_total == 1 and switch.resent_total == 1
    records = proxy.records("traj-a")
    turns = [t for s in records["sessions"] for seg in s["samples"] for t in seg["turns"]]
    assert [t["policy_version"] for t in turns] == [6]
    assert [t["provenance"][TURN_ENGINE_ID] for t in turns] == ["e0"]
    assert keys and all(key is not None and key.startswith("traj-a/") for key in keys)
    assert pool.last_route(keys[0]).engine_id == "e0"
    assert callers and all(name.startswith("records-engine") for name in callers)
    pool.stop()
    executor.shutdown(wait=False)


def test_a_turn_switch_load_with_no_engine_up_opens_the_gate_at_once(qwen):
    """turn mode, every engine out: the load raises NoEngineToLoad at once instead of
    waiting for an engine with the gate closed; the call after it waits in the pool,
    the engine brought back attaches to the new release and the turn is recorded at
    the new version."""
    from yeto.rl.engine.engine_pool import NoEngineToLoad

    pool, member = _member_pool(qwen, wait_limit_s=60.0, poll_s=0.01)
    pool._sleep = None  # wait on the pool's condition: a readmission wakes it
    switch = TurnSwitch(pool, wait_s=30.0)
    proxy = RecordsProxy(switch, qwen, model="policy", signed_sampling=SIGNED)
    pool.take_out("e0", "the node restarts its server")
    began = time.monotonic()
    with pytest.raises(NoEngineToLoad):
        switch.switch(lambda: pool.load(None, 6))
    assert time.monotonic() - began < 2.0 and not switch._closed
    assert pool.served_version() == 6 and member.served_version() == 5  # nothing serves v6 yet
    out: dict = {}
    turn = threading.Thread(target=lambda: out.update(asyncio.run(
        proxy.handle("responses", responses_body([user_item("go")]), trajectory_id="t"))), daemon=True)
    turn.start()
    _wait(lambda: pool.stats()["waits"] >= 1)
    assert member.calls == 0
    pool.probe()  # the engine is back: attached to v6 before it is put back
    turn.join(10)
    assert out["status"] == "completed" and member.served_version() == 6
    records = proxy.records("t")
    versions = [t["policy_version"] for s in records["sessions"] for seg in s["samples"] for t in seg["turns"]]
    assert versions == [6]
    pool.stop()


def test_turns_served_by_a_pool_carry_served_at_and_single_engine_records_are_unchanged(qwen):
    from test_records_proxy import engine_for

    pool, member = _member_pool(qwen)
    proxy = RecordsProxy(TurnSwitch(pool, wait_s=30.0), qwen, model="policy", signed_sampling=SIGNED)
    before = time.time()
    asyncio.run(proxy.handle("responses", responses_body([user_item("go")]), trajectory_id="t"))
    (turn,) = [t for s in proxy.records("t")["sessions"] for seg in s["samples"] for t in seg["turns"]]
    # served_at is rounded to the millisecond: either way of a bound by at most half of one
    assert before - 0.001 <= turn["served_at"] <= time.time() + 0.001 and "served_at" not in turn["provenance"]
    pool.stop()
    single = RecordsProxy(engine_for(ScriptedModel(qwen, copy.deepcopy(SCRIPT))), qwen, model="policy",
                          signed_sampling=SIGNED)
    asyncio.run(single.handle("responses", responses_body([user_item("go")]), trajectory_id="t"))
    (turn,) = [t for s in single.records("t")["sessions"] for seg in s["samples"] for t in seg["turns"]]
    assert "served_at" not in turn  # one engine: the records as before


def test_rl_sampler_start_names_the_host_incarnation_only_on_a_session_host(tmp_path, qwen):
    def start_event(**kw):
        events: list[tuple[str, dict]] = []
        store = CheckpointStore(tmp_path / str(len(list(tmp_path.iterdir()))))
        build_engine_sampler(
            EngineSamplerConfig(sampler_id="s-0", num_rollouts=1, max_backlog_groups=4,
                                sampling=SamplingParams(max_tokens=8), max_prompt_tokens=64),
            releases=PolicyReleaseStore(store), buffer=FileSampleBuffer(store, batch_size=1),
            emit=lambda name, **f: events.append((name, f)), prompts=lambda rid: [], reward=lambda item, c: 0.0,
            checks=PostLoadChecks(expected_expert_matrices=None, require_fixed_answers=False),
            sleep=lambda s: None, incarnation="inc-7", **kw)
        (start,) = [f for name, f in events if name == "rl_sampler_start"]
        return start

    engine = FakeEngine()
    assert "incarnation" not in start_event(engine=engine)  # the old topology: unchanged
    member = _Member(ScriptedModel(qwen, []))
    pool = build_host_pool({"e0": member}, probe_interval_s=None)
    try:
        assert start_event(engine=pool, loader=PoolReleaseLoader(pool, lambda name, **f: None))["incarnation"] \
            == "inc-7"
    finally:
        pool.stop()


class _TolerantAgent(Agent):
    """The Codex-like harness that, like a real agent, ends its run on a refused
    request instead of asserting (the outer layer then reads the gateway)."""

    async def run(self, task, endpoint):
        import aiohttp

        from yeto.rl.agentic import TrialVerdict

        self.calls += 1
        self.endpoints.append(endpoint)
        self.before_request()
        async with aiohttp.ClientSession() as http:
            async with http.post(f"{endpoint}/responses", json=responses_body([user_item("read a.txt")])) as reply:
                self.statuses.append(reply.status)
        return TrialVerdict(rewards={"reward": 1.0})


@pytest.mark.timeout(60)
def test_a_trial_whose_engine_wait_ran_out_ends_aborted_and_is_not_run_again(tmp_path, qwen):
    """One trial at a time; the engine goes during the first one and never comes back.
    The first trial's call waited the pool's limit: ABORTED on the invalidated trajectory
    (token_alignment: engine_unavailable), never run again although infra retries are
    allowed. The second trial is held while no engine is up, and after the same limit
    without one it ends as lost (engine_unavailable) instead of being held for ever: the
    group is dropped below min_samples and the island ends."""
    member = _Member(ScriptedModel(qwen, copy.deepcopy(SCRIPT)))
    pool = build_host_pool({"e0": member}, wait_limit_s=0.0, probe_interval_s=None)
    agent = _TolerantAgent([1.0, 1.0])
    agent.statuses = []
    # the engine goes while the round's trials run (no engine up: no new round starts)
    agent.before_request = lambda: pool.mark_down("e0", "replaced")
    events: list[tuple[str, dict]] = []
    island = _gated_island(tmp_path, qwen, pool, agent, events, max_in_flight=1)
    try:
        island.run()
    finally:
        island.round.close()
        pool.stop()
    assert agent.calls == 1 and agent.statuses == [409] and member.calls == 0
    (group,) = [f for n, f in events if n == "rl_agentic_group"]
    assert group["written"] is False and group["dropped_reason"] == "below_min_samples"
    assert group["lost"] == {"token_alignment": 1, "engine_unavailable": 1}


@pytest.mark.timeout(60)
@pytest.mark.parametrize("ends_by", ["hold_limit", "stop"])
def test_an_island_whose_engines_never_come_back_ends_in_bounded_time(tmp_path, qwen, ends_by):
    """Every engine gone for good while a trial is queued: the island ends within the
    hold limit (the pool's wait limit), or, without one, as soon as the sampler is asked
    to stop (trainers ended, handed off), never held for ever."""
    member = _Member(ScriptedModel(qwen, copy.deepcopy(SCRIPT)))
    pool = build_host_pool({"e0": member}, wait_limit_s=0.0, probe_interval_s=None)
    agent = _TolerantAgent([1.0, 1.0])
    agent.statuses = []
    agent.before_request = lambda: pool.mark_down("e0", "replaced")
    events: list[tuple[str, dict]] = []
    island = _gated_island(tmp_path, qwen, pool, agent, events, max_in_flight=1)
    stopping = threading.Event()
    if ends_by == "hold_limit":
        island.round.engine_hold_s = 1.0
    else:
        island.round.engine_hold_s = None  # no limit: only the stop ends the hold
        island.round.should_stop = stopping.is_set
        threading.Timer(1.0, stopping.set).start()
    began = time.monotonic()
    try:
        island.run()
    finally:
        island.round.close()
        pool.stop()
    assert time.monotonic() - began < 15.0 and agent.calls == 1
    (group,) = [f for n, f in events if n == "rl_agentic_group"]
    assert group["lost"].get("engine_unavailable") == 1


def _gated_island(tmp_path, qwen, pool, agent, events, *, max_in_flight, min_samples=2, wait_s=0.05):
    switch = TurnSwitch(pool, wait_s=30.0)
    proxy = RecordsProxy(switch, qwen, model="policy", signed_sampling=SIGNED, sampler_id="host-0")
    recorder = ProxyTokenRecorder(proxy)
    store = CheckpointStore(tmp_path)
    config = EngineSamplerConfig(sampler_id="host-0", num_rollouts=1, max_backlog_groups=100,
                                 sampling=SamplingParams(max_tokens=256, n=2), max_prompt_tokens=1024, base_version=5)

    def make(engine_, writer, **kw):
        return AgenticRound(engine_, writer, recorder=recorder, harness=agent, max_in_flight=max_in_flight,
                            max_response_len=4096, max_prompt_len=4096, min_samples=min_samples,
                            task_defaults={"provider": "boat", "model_name": "policy"}, infra_retries=2,
                            weight_switch="turn", turn_switch=switch, engine_waits=True, wait_s=wait_s, **kw)

    return build_engine_sampler(
        config, engine=pool, releases=PolicyReleaseStore(store), buffer=FileSampleBuffer(store, batch_size=1),
        emit=lambda name, **f: events.append((name, f)),
        prompts=lambda rid: [PromptItem("row0", "TB2.1 task t0", metadata={"row": 0, "agent_task": dict(TASK)})],
        reward=lambda item, c: 0.0, checks=PostLoadChecks(expected_expert_matrices=None, require_fixed_answers=False),
        sleep=lambda s: None, make_round=make, loader=PoolReleaseLoader(pool, lambda name, **f: None))


def test_no_queued_trial_starts_while_no_engine_is_up(tmp_path, qwen):
    """One trial at a time: the engine goes during the first one (its call ends the
    trajectory, wait limit 0). The second trial is queued and does not start while no
    engine is up (it would run into the same outage); it starts once the engine is
    back and its call is answered."""
    member = _Member(ScriptedModel(qwen, copy.deepcopy(SCRIPT)))
    pool = build_host_pool({"e0": member}, wait_limit_s=0.0, probe_interval_s=None)
    agent = _TolerantAgent([1.0, 1.0])
    agent.statuses = []
    marks: dict = {}

    def before_request():
        if agent.calls == 1:
            pool.mark_down("e0", "replaced")

            def back():  # the replacement node comes up a while after the first trial ended
                _wait(lambda: len(agent.statuses) == 1, timeout=10)
                time.sleep(0.5)
                marks["calls_while_down"] = agent.calls
                pool.mark_up("e0")

            threading.Thread(target=back, daemon=True).start()

    agent.before_request = before_request
    events: list[tuple[str, dict]] = []
    island = _gated_island(tmp_path, qwen, pool, agent, events, max_in_flight=1, min_samples=1)
    island.round.engine_hold_s = 30.0  # the pool's wait limit (0 here, for the first call) is not the hold's
    try:
        island.run()
    finally:
        island.round.close()
        pool.stop()
    assert marks["calls_while_down"] == 1  # the queued trial waited for the engine
    assert agent.calls == 2 and agent.statuses == [409, 200] and member.calls == 1


def test_the_waiting_heartbeat_of_a_host_with_no_engine_says_engines(tmp_path, qwen):
    member = _Member(ScriptedModel(qwen, []))
    pool = build_host_pool({"e0": member}, probe_interval_s=None)
    events: list[tuple[str, dict]] = []
    island = _gated_island(tmp_path, qwen, pool, _TolerantAgent([]), events, max_in_flight=1)
    try:
        pool.mark_down("e0", "replaced")
        island.loop.heartbeat_s = 0.0
        stops = iter([False, False, True])
        island.loop.should_stop = lambda: next(stops)
        assert island.loop._admit(0) is False
    finally:
        island.round.close()
        pool.stop()
    waits = [f for n, f in events if n == "rl_sampler_waiting"]
    assert waits and {f["reason"] for f in waits} == {"engines"}


def test_the_records_executor_runs_the_engine_call_in_the_callers_context(qwen):
    import contextvars

    from yeto.rl.harness.gateway.records import RecordingBackend

    var: contextvars.ContextVar[str] = contextvars.ContextVar("trial")
    seen: list = []

    class _Ctx(FakeEngine):
        def generate_tokens(self, prompts, sampling, *, stop_token_ids=()):
            seen.append((var.get(None), threading.current_thread().name))
            return super().generate_tokens(prompts, sampling, stop_token_ids=stop_token_ids)

    engine = _Ctx(token_reply=lambda prompt, i: [7])
    engine.start(None, 0)
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="records-engine")
    backend = RecordingBackend(engine, qwen, executor=executor)

    async def call():
        var.set("trial-7")
        return await backend._generate([1, 2], SamplingParams(max_tokens=1))

    try:
        (group,), route = asyncio.run(call())
    finally:
        executor.shutdown(wait=True)
    assert route is None and seen == [("trial-7", seen[0][1])] and seen[0][1].startswith("records-engine")


def test_a_request_replaying_one_that_ended_the_trajectory_ends_too_without_another_engine_call():
    """Two identical requests of one trajectory (an agent's retry while the first runs):
    the second replays the first. The first ends the trajectory (an engine outage);
    the replay must end too, not locate again and send the call into the outage."""
    from test_harness_gateway import SIGNED as GATEWAY_SIGNED
    from test_harness_gateway import FakeBackend

    from yeto.rl.harness.gateway import Gateway, GatewayConfig
    from yeto.rl.harness.gateway.core import TrajectoryEnded, TrajectoryInvalid

    class _Outage(FakeBackend):
        def __init__(self):
            super().__init__([])
            self.release = asyncio.Event()

        async def chat(self, session_id, messages, sampling):
            self.calls.append(session_id)
            await self.release.wait()
            raise TrajectoryEnded("engine_unavailable: engine pool: no engine up")

    backend = _Outage()
    gw = Gateway(GatewayConfig(model="qwen35", signed_sampling=GATEWAY_SIGNED, replay_retries=True), backend)
    body = {"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "fix it"}]}

    async def go():
        first = asyncio.create_task(gw.handle("chat", copy.deepcopy(body), trajectory_id="t"))
        await asyncio.sleep(0.05)
        second = asyncio.create_task(gw.handle("chat", copy.deepcopy(body), trajectory_id="t"))
        await asyncio.sleep(0.05)
        backend.release.set()
        return await asyncio.gather(first, second, return_exceptions=True)

    results = asyncio.run(go())
    assert all(isinstance(r, TrajectoryInvalid) for r in results), results
    assert len(backend.calls) == 1 and gw.replays.get("t", 0) == 0


# ------------------------------------------------------------------ real HTTP end to end

class _Shared:
    """The model both fake vLLM servers serve (one scripted conversation stream) and
    the kill switch: the first server to answer a completion dies right after it."""

    def __init__(self, model):
        self.model = model
        self.lock = threading.Lock()
        self.victim: _FakeVllm | None = None


class _FakeVllm(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, shared, name):
        super().__init__(("127.0.0.1", 0), _VllmHandler)
        self.shared, self.name = shared, name
        self.dead = False
        self.completions = 0
        self.refused = 0
        self.resumes = 0

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server_address[1]}"

    def resume(self):
        self.resumes += 1
        return {}

    def complete(self, body):
        choices = []
        with self.shared.lock:
            for i, prompt in enumerate(body["prompt"]):
                ids = self.shared.model(tuple(int(t) for t in prompt), i)
                choices.append({"index": i, "text": "", "finish_reason": "stop",
                                "logprobs": {"tokens": [f"token_id:{t}" for t in ids],
                                             "token_logprobs": [-0.25] * len(ids)}})
            self.completions += 1
            if self.shared.victim is None:
                self.shared.victim = self
        return {"choices": choices}


class _VllmHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_GET(self):
        self._route("GET")

    def do_POST(self):
        self._route("POST")

    def _route(self, method):
        server: _FakeVllm = self.server  # type: ignore[assignment]
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}") if length else {}
        if server.dead:  # the process is gone: the connection drops without an answer
            server.refused += 1
            self.close_connection = True
            return
        routes = {("GET", "/health"): lambda: {}, ("GET", "/version"): lambda: {"version": "0.33.0"},
                  ("GET", "/v1/models"): lambda: {"data": [{"id": "yeto-policy", "max_model_len": 32768}]},
                  ("POST", "/v1/completions"): lambda: server.complete(body),
                  ("POST", "/pause?mode=abort"): lambda: {}, ("POST", "/resume"): lambda: server.resume()}
        handler = routes.get((method, self.path))
        status, answer = (200, handler()) if handler else (404, {"error": self.path})
        data = json.dumps(answer).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        if self.path == "/v1/completions" and server.shared.victim is server:
            server.dead = True  # killed right after its first completion


def survivor_name(shared):
    return "e1" if shared.victim.name == "e0" else "e0"


def _serve(server):
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _wait(predicate, timeout=20.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


@pytest.mark.timeout(120)
def test_a_session_host_finishes_a_group_over_http_when_one_engine_dies(tmp_path, qwen, monkeypatch):
    monkeypatch.setenv("YETO_RL_RELEASE_SPREAD_S", "0")
    monkeypatch.setenv(SECRET_ENV, SECRET)
    n, groups = 2, 1
    store = CheckpointStore(tmp_path / "store")
    host_releases = PolicyReleaseStore(store, keep=4)
    host_releases.release(1, "h1", lambda d: (d / "model.safetensors").write_text("w"))

    def no_resolve(*a, **k):
        raise AssertionError("the session host resolved a release on its own disk")

    host_releases.resolve = no_resolve  # the agents' own stores fetch (same bucket, their caches)
    shared = _Shared(ScriptedModel(qwen, copy.deepcopy(SCRIPT) * (n * groups)))
    servers, agents, nodes = [], [], []
    try:
        for k in range(2):
            vllm = _serve(_FakeVllm(shared, f"e{k}"))
            node = FakeEngine(expert_matrices=None)
            agent = ea.EngineAgent(node, PolicyReleaseStore(store, keep=4, cache_dir=tmp_path / f"cache{k}"),
                                   engine_id=f"e{k}", incarnation=f"node-inc-{k}", emit=lambda e, **f: None,
                                   checks=PostLoadChecks(expected_expert_matrices=None, fixed_prompts=(),
                                                         probe_pairs=(("Q", " 7"),)))
            server = _serve(agent_entry.make_server(agent, port=0, secret=SECRET))
            agent.boot()
            servers += [vllm, server]
            agents.append((agent, f"http://127.0.0.1:{server.server_address[1]}", vllm))
            nodes.append(node)
        spec = _host_spec([(f"e{k}", vllm.url, url) for k, (_, url, vllm) in enumerate(agents)])
        host = parse_session_host(spec)
        pool = entry.session_host_pool(spec, host)
        pool.poll_s, pool.probe_interval_s = 0.05, 0.1
        events: list[tuple[str, dict]] = []
        emit = lambda name, **f: events.append((name, f))  # noqa: E731
        pool.on_event = emit  # as engine_sampler_entry wires it
        releases = AgentResolvingReleases(host_releases, pool, quorum_s=host.prefetch_quorum_s, poll_s=0.05,
                                          emit=emit)
        loader = PoolReleaseLoader(pool, emit, poll_s=0.05)
        switch = TurnSwitch(pool, wait_s=30.0)
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="records-engine")
        proxy = RecordsProxy(switch, qwen, model="policy", signed_sampling=SIGNED, sampler_id="host-0",
                             engine_executor=executor)
        recorder = ProxyTokenRecorder(proxy)
        agent = Agent([1.0, 0.0])
        buffer = FileSampleBuffer(store, batch_size=1)
        config = entry.host_start_on_latest(host_releases, EngineSamplerConfig(
            sampler_id="host-0", num_rollouts=1, max_backlog_groups=100,
            sampling=SamplingParams(max_tokens=256, n=n), max_prompt_tokens=1024), emit)

        def make(engine_, writer, **kw):
            return AgenticRound(engine_, writer, recorder=recorder, harness=agent, max_in_flight=1,
                                max_response_len=4096, max_prompt_len=4096, min_samples=n,
                                task_defaults={"provider": "boat", "model_name": "policy"},
                                weight_switch="turn", turn_switch=switch, engine_waits=True, **kw)

        island = build_engine_sampler(
            config, engine=pool, releases=releases, buffer=buffer, emit=emit,
            prompts=lambda rid: [PromptItem(f"row{g}", f"TB2.1 task t{g}",
                                            metadata={"row": g, "agent_task": dict(TASK)}) for g in range(groups)],
            reward=lambda item, c: 0.0, sleep=lambda s: None, make_round=make, loader=loader)
        try:
            assert island.run() == 1
            # a newer release over the same agents: fetched on the engine up (never on this
            # host), then loaded and checked there through the turn switch
            r2 = host_releases.release(2, "h2", lambda d: (d / "model.safetensors").write_text("w2"))
            fetched = releases.resolve(r2)
            assert fetched.directory is None and list(fetched.engines) == [survivor_name(shared)]
            switch.switch(lambda: loader(r2))
            assert loader.last_load["engines_loaded"] == [survivor_name(shared)]
        finally:
            island.round.close()
            pool.stop()
            executor.shutdown(wait=False)
        # both engines started on r1 through their agents; only the survivor took r2
        victim_index = int(shared.victim.name[1:])
        assert nodes[victim_index].served_version() == 1 and nodes[1 - victim_index].served_version() == 2
        # one engine died after its first completion; the trajectory went on on the other
        victim = shared.victim
        assert victim is not None and victim.dead and victim.refused >= 1 and victim.completions == 1
        survivor = next(v for _, _, v in agents if v is not victim)
        assert victim.resumes >= 1 and survivor.resumes >= 1  # the adapter resumes its server after every attach
        assert survivor.completions == n * 3 - 1
        stats = pool.stats()
        assert stats["migrations"] >= 1 and pool.engine_states()[victim.name]["state"] == "down"
        # an engine whose start found the release still downloading went down (load) and came back
        downs = [f for name, f in events if name == "rl_engine_pool_down" and f["by"] != "load"]
        assert [d["engine_id"] for d in downs] == [victim.name] and downs[0]["by"] in ("call", "health")
        (last_stats,) = [f for name, f in events if name == "rl_engine_pool_stats"][-1:]
        assert last_stats["final"] is True and last_stats["migrations"] == stats["migrations"]
        (round_event,) = [f for name, f in events if name == "rl_sampler_engine_round"]
        assert round_event["agentic"]["trials"] == n and round_event["agentic"]["kept"] == n
        assert round_event["agentic"]["lost_rate"] == 0.0 and round_event["groups"] == groups
        assert not [f for name, f in events if name == "rl_agentic_group" and f.get("lost")]
        reader = FileSampleBuffer(store, batch_size=1)
        reader.refresh()
        entries = [s.entry for s in reader.select("t", 100)]
        assert len(entries) == groups and {e.behavior_version for e in entries} == {1}
        samples = decode_group(reader.read_payload(entries[0].payload_ref))
        assert [s["reward"] for s in samples] == [1.0, 0.0]
        assert all(s["metadata"]["agent"]["yeto_agent_outcome"] == "ok" for s in samples)
        assert "served_at" not in json.dumps(samples)  # per-turn serving times stay in the records
        assert any(name == "rl_sampler_load_checked" for name, _ in events)
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()
