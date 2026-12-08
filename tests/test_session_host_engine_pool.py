"""A session host whose engines an engine pool registers (``session_host.engines.pool``):
the host builds its pool from the engine records in the member store
(:class:`~yeto.rl.engine.engine_registry.EngineRegistry`), adds an engine that
registers later and takes out one whose record left, over real HTTP (two engine
agents over fake node engines, two fake vLLM servers, the ``vllm-agent`` adapters
the spec's engine factory builds). CPU only."""
from __future__ import annotations

import concurrent.futures
import json
import random
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from yeto.rl.adapters.sampler_engines.fake import FakeEngine
from yeto.rl.engine import engine_agent as ea
from yeto.rl.engine import engine_agent_entry as agent_entry
from yeto.rl.engine import engine_registry as reg
from yeto.rl.engine import engine_sampler_entry as entry
from yeto.rl.engine.host_loader import WAITING_EVENT, PoolReleaseLoader
from yeto.rl.engine.policy_release import PolicyReleaseStore
from yeto.rl.engine.resume import CheckpointStore, store_for
from yeto.rl.engine.sampler_checks import PostLoadChecks
from yeto.rl.engine.sampler_engine import SamplingParams
from yeto.rl.engine.session_host import parse_session_host
from yeto.rl.event_echo import FINALIZED_EVENT

SECRET = "host-secret"
SECRET_ENV = "YETO_TEST_POOL_AGENT_SECRET"


def _pool_spec(vbase: int, abase: int, size: int = 2) -> dict:
    server = dict(base_dir="/remote/models/base", card_model="MI355X", device_family="rocm",
                  engine_version="k31-test", precision="bf16", quant_scheme="bf16", topology="tp8",
                  max_model_len=32768, host="127.0.0.1", port=30000, in_place_reload=True,
                  start_timeout_s=2.0, request_timeout_s=30.0)
    return {"engine": {"factory": "yeto.rl.adapters.sampler_engines.from_spec:build", "adapter": "vllm-server",
                       "platform": "rocm", "server": server,
                       "options": {"tp": 8, "agent_state_ttl_s": 0.0, "agent_poll_s": 0.05}},
            "session_host": {"host": "setup", "docker_host": "unix:///var/run/docker.sock",
                             "proxy_listen": "127.0.0.1:18080", "tokenizer": "/srv/tokenizer",
                             "engines": {"pool": {"vllm_ports": f"{vbase}-{vbase + size - 1}",
                                                  "agent_ports": f"{abase}-{abase + size - 1}"},
                                         "agent_secret": {"env": SECRET_ENV}, "wait_limit_s": 30,
                                         "health_failures": 1, "prefetch_quorum_s": 30}}}


def _port_blocks(size: int) -> tuple[int, int]:
    """Two blocks of ``size`` free consecutive ports on 127.0.0.1 (vLLM, agents)."""
    rng = random.Random()
    for _ in range(200):
        base = rng.randrange(20000, 60000 - 2 * size)
        socks = []
        try:
            for port in range(base, base + 2 * size):
                s = socket.socket()
                socks.append(s)
                s.bind(("127.0.0.1", port))
        except OSError:
            continue
        finally:
            for s in socks:
                s.close()
        return base, base + size
    raise RuntimeError("no free port block")


class _Vllm(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int, name: str):
        super().__init__(("127.0.0.1", port), _VllmHandler)
        self.name = name
        self.completions = 0
        self.delay_s = 0.0

    def complete(self, body: dict) -> dict:
        time.sleep(self.delay_s)  # calls in flight together spread over the engines
        self.completions += 1
        ids = [7, 8, 9]
        return {"choices": [{"index": i, "text": "", "finish_reason": "stop",
                             "logprobs": {"tokens": [f"token_id:{t}" for t in ids],
                                          "token_logprobs": [-0.5] * len(ids)}}
                            for i, _ in enumerate(body["prompt"])]}


class _VllmHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_GET(self):
        self._route("GET")

    def do_POST(self):
        self._route("POST")

    def _route(self, method):
        server: _Vllm = self.server  # type: ignore[assignment]
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}") if length else {}
        routes = {("GET", "/health"): lambda: {}, ("GET", "/version"): lambda: {"version": "0.33.0"},
                  ("GET", "/v1/models"): lambda: {"data": [{"id": "yeto-policy", "max_model_len": 32768}]},
                  ("POST", "/v1/completions"): lambda: server.complete(body),
                  ("POST", "/pause?mode=abort"): lambda: {}, ("POST", "/resume"): lambda: {}}
        handler = routes.get((method, self.path))
        status, answer = (200, handler()) if handler else (404, {"error": self.path})
        data = json.dumps(answer).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def _serve(server):
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _wait(predicate, timeout=20.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


@pytest.mark.timeout(120)
def test_a_pool_host_finds_its_engines_in_the_member_store_and_routes_over_them(tmp_path, monkeypatch):
    monkeypatch.setenv("YETO_RL_RELEASE_SPREAD_S", "0")
    monkeypatch.setenv(SECRET_ENV, SECRET)
    vbase, abase = _port_blocks(2)
    member_store = store_for(str(tmp_path / "members"))
    release_store = CheckpointStore(tmp_path / "releases")
    host_releases = PolicyReleaseStore(release_store, keep=4)
    host_releases.release(1, "h1", lambda d: (d / "model.safetensors").write_text("w"))
    events: list[tuple[str, dict]] = []
    emit = lambda name, **f: events.append((name, f))  # noqa: E731
    servers, vllms, registrations = [], {}, {}
    pool = None
    try:
        for k in range(2):
            engine_id = f"e{k}"
            vllms[engine_id] = _serve(_Vllm(vbase + k, engine_id))
            agent = ea.EngineAgent(FakeEngine(expert_matrices=None),
                                   PolicyReleaseStore(release_store, keep=4, cache_dir=tmp_path / f"cache{k}"),
                                   engine_id=engine_id, incarnation=f"inc{k}", emit=lambda e, **f: None,
                                   checks=PostLoadChecks(expected_expert_matrices=None, fixed_prompts=(),
                                                         probe_pairs=(("Q", " 7"),)))
            server = _serve(agent_entry.make_server(agent, port=abase + k, secret=SECRET))
            agent.boot()
            servers += [vllms[engine_id], server]
            registrations[engine_id] = reg.EngineRegistration(
                member_store, reg.RegisterSettings(vllm=f"http://127.0.0.1:{vbase + k}",
                                                   agent=f"http://127.0.0.1:{abase + k}"),
                engine_id=engine_id, incarnation=f"inc{k}", emit=emit)
        assert registrations["e0"].join(beat_thread=False)  # only e0 is up when the host starts
        spec = _pool_spec(vbase, abase)
        host = parse_session_host(spec)
        pool = entry.session_host_pool(spec, host, store=member_store, emit=emit,
                                       registry_kw={"poll_s": 0.05, "retry_s": 0.05, "listeners": None},
                                       heartbeat_s=0.05)
        pool.poll_s, pool.probe_interval_s = 0.05, 0.1
        assert sorted(pool.members()) == ["e0"] and pool.registry is not None
        assert {type(m.engine).__name__ for m in pool.members().values()} == {"AgentEngine"}
        PoolReleaseLoader(pool, emit, poll_s=0.05).start(None, 1, release=host_releases.latest())
        assert pool.up_ids() == ["e0"]
        # e1 registers later: the registry checks its agent's identity and adds it on the pool's release
        # (an add whose release is still downloading on the node is tried again after retry_s)
        assert registrations["e1"].join(beat_thread=False)
        _wait(lambda: sorted(pool.up_ids()) == ["e0", "e1"])
        assert pool.registry.admitted() == {"e0": "inc0", "e1": "inc1"}
        for vllm in vllms.values():
            vllm.delay_s = 0.3
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as calls:
            routes = set(calls.map(lambda i: pool.generate_tokens_routed(
                [[1, 2, 3]], SamplingParams(max_tokens=4), affinity=f"t{i}").route.engine_id, range(4)))
        assert routes == {"e0", "e1"}
        assert vllms["e0"].completions >= 1 and vllms["e1"].completions >= 1
        added = [f["engine_id"] for name, f in events if name == reg.HOST_ADDED_EVENT]
        assert added == ["e0", "e1"]
        failed = [f for name, f in events if name == reg.HOST_ADD_FAILED_EVENT]
        assert all(f["engine_id"] == "e1" and "not on the node's disk yet" in f["error"] for f in failed)
        assert not [f for name, f in events if name == reg.HOST_REFUSED_EVENT]
        # e0's agent leaves (lease end): its engine is removed, every call goes to e1
        assert registrations["e0"].leave("lease end")
        _wait(lambda: sorted(pool.members()) == ["e1"])
        before = vllms["e0"].completions
        routes = {pool.generate_tokens_routed([[4, 5]], SamplingParams(max_tokens=4), affinity=f"u{i}")
                  .route.engine_id for i in range(3)}
        assert routes == {"e1"} and vllms["e0"].completions == before
        (down,) = [f for name, f in events if name == reg.HOST_DOWN_EVENT]
        assert down["engine_id"] == "e0" and down["why"] == "left" and down["removed"] is True
    finally:
        if pool is not None:
            pool.stop()
            assert pool.registry._thread is not None and not pool.registry._thread.is_alive()
        for server in servers:
            server.shutdown()
            server.server_close()


@pytest.mark.timeout(120)
def test_a_stopped_host_pool_leaves_the_engines_serving_and_a_new_host_takes_them_over(tmp_path, monkeypatch):
    """What a host stopped by SIGTERM stops is its own side of the pool: the engines
    are detached, never signalled or deregistered (no agent call, the agents still
    serve the release, their records stay). A host started again builds its pool
    from the same records and routes over the same engines with no new load."""
    monkeypatch.setenv("YETO_RL_RELEASE_SPREAD_S", "0")
    monkeypatch.setenv(SECRET_ENV, SECRET)
    from yeto.rl.adapters.sampler_engines.vllm_agent import AgentEngine

    vbase, abase = _port_blocks(2)
    member_store = store_for(str(tmp_path / "members"))
    release_store = CheckpointStore(tmp_path / "releases")
    host_releases = PolicyReleaseStore(release_store, keep=4)
    host_releases.release(1, "h1", lambda d: (d / "model.safetensors").write_text("w"))
    emit = lambda name, **f: None  # noqa: E731
    servers, agents, nodes, registrations = [], {}, {}, {}
    pools = []
    agent_calls: list[tuple[str, str]] = []
    real_call = AgentEngine.agent_call

    def counted(self, method, path, *a, **k):
        agent_calls.append((method, path))
        return real_call(self, method, path, *a, **k)

    monkeypatch.setattr(AgentEngine, "agent_call", counted)

    def host_pool():
        spec = _pool_spec(vbase, abase)
        pool = entry.session_host_pool(spec, parse_session_host(spec), store=member_store, emit=emit,
                                       registry_kw={"poll_s": 0.05, "retry_s": 0.05, "listeners": None},
                                       heartbeat_s=0.05)
        pools.append(pool)
        pool.poll_s, pool.probe_interval_s = 0.05, 0.1
        PoolReleaseLoader(pool, emit, poll_s=0.05).start(None, 1, release=host_releases.latest())
        return pool

    try:
        for k in range(2):
            engine_id = f"e{k}"
            servers.append(_serve(_Vllm(vbase + k, engine_id)))
            nodes[engine_id] = FakeEngine(expert_matrices=None)
            agents[engine_id] = ea.EngineAgent(
                nodes[engine_id], PolicyReleaseStore(release_store, keep=4, cache_dir=tmp_path / f"cache{k}"),
                engine_id=engine_id, incarnation=f"inc{k}", emit=lambda e, **f: None,
                checks=PostLoadChecks(expected_expert_matrices=None, fixed_prompts=(), probe_pairs=(("Q", " 7"),)))
            servers.append(_serve(agent_entry.make_server(agents[engine_id], port=abase + k, secret=SECRET)))
            agents[engine_id].boot()
            registrations[engine_id] = reg.EngineRegistration(
                member_store, reg.RegisterSettings(vllm=f"http://127.0.0.1:{vbase + k}",
                                                   agent=f"http://127.0.0.1:{abase + k}"),
                engine_id=engine_id, incarnation=f"inc{k}", emit=emit)
            assert registrations[engine_id].join(beat_thread=False)
        first = host_pool()
        _wait(lambda: sorted(first.up_ids()) == ["e0", "e1"])
        served = {eid: agents[eid].state()["served"] for eid in agents}
        assert all(s is not None for s in served.values())
        before = len(agent_calls)
        first.stop()  # what the SIGTERM'd host stops (its run's finally: engine.stop())
        assert agent_calls[before:] == []  # no agent was told anything: the engines keep running
        assert {eid: agents[eid].state()["served"] for eid in agents} == served
        assert not any(node.stopped for node in nodes.values())
        records = [record for _key, record in reg.read_records(member_store)]
        assert sorted((r["engine_id"], r["state"]) for r in records) == [("e0", reg.UP), ("e1", reg.UP)]
        second = host_pool()  # the host started again
        _wait(lambda: sorted(second.up_ids()) == ["e0", "e1"])
        assert second.registry.admitted() == {"e0": "inc0", "e1": "inc1"}
        assert {eid: agents[eid].state()["served"] for eid in agents} == served  # nothing loaded again
        routes = {second.generate_tokens_routed([[1, 2, 3]], SamplingParams(max_tokens=4), affinity=f"t{i}")
                  .route.engine_id for i in range(4)}
        assert routes <= {"e0", "e1"} and routes
    finally:
        for pool in pools:
            pool.stop()
        for server in servers:
            server.shutdown()
            server.server_close()


def test_a_pool_host_waits_for_its_first_engine_and_a_stop_before_one_raises(tmp_path, monkeypatch):
    monkeypatch.setenv(SECRET_ENV, SECRET)
    spec = _pool_spec(31000, 32000)
    events: list[tuple[str, dict]] = []
    waits = lambda: sum(1 for name, _ in events if name == WAITING_EVENT)  # noqa: E731
    with pytest.raises(entry.HostStopped, match="stopped before any engine of the engine pool registered"):
        entry.session_host_pool(spec, parse_session_host(spec), store=store_for(str(tmp_path / "m")),
                                emit=lambda name, **f: events.append((name, f)), should_stop=lambda: waits() >= 3,
                                registry_kw={"poll_s": 0.01, "listeners": None}, heartbeat_s=0.01)
    assert waits() == 3
    assert {f["reason"] for name, f in events if name == WAITING_EVENT} == {"engines"}
    with pytest.raises(entry.SamplerSpecError, match="member store"):
        entry.session_host_pool(spec, parse_session_host(spec), store=None)


def test_the_host_reads_the_agent_secret_from_its_file_or_variable(tmp_path):
    spec = _pool_spec(31000, 32000)
    host = parse_session_host(spec)
    assert entry.host_agent_secret(host, {SECRET_ENV: f" {SECRET}\n"}) == SECRET
    with pytest.raises(entry.SamplerSpecError, match="is empty"):
        entry.host_agent_secret(host, {})
    secret = tmp_path / "agent.secret"
    secret.write_text(SECRET + "\n")
    spec["session_host"]["engines"]["agent_secret"] = {"path": str(secret)}
    assert entry.host_agent_secret(parse_session_host(spec), {}) == SECRET


# ------------------------------------------------------------------ run(): a stop before the first engine

def _run_spec(tmp_path):
    """A small engine sampler spec with a pool session host; the host checks that need
    its machine (socket, tokenizer, agentic sandbox) are stubbed by the callers."""
    from tests.test_stage1_gaps import _sampler_spec

    spec = _sampler_spec(tmp_path)
    spec["session_host"] = _pool_spec(31000, 32000)["session_host"]
    return spec


@pytest.fixture
def host_run(tmp_path, monkeypatch):
    """``run(spec, **kw) -> (rounds, member record, tape events, should_stop seen)``
    with the session host's machine checks stubbed and ``session_host_pool`` raising
    :class:`HostStopped` (after reading its stop once)."""
    import signal

    from yeto.rl.engine import session_host as sh

    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}  # a marker installs its own
    monkeypatch.setenv("YETO_SPOT_RECLAIM_MARKER", str(tmp_path / "reclaim-marker"))
    monkeypatch.setattr(sh, "check_session_host_static", lambda spec, **kw: sh.parse_session_host(spec))
    monkeypatch.setattr(sh, "refuse_session_host_start", lambda spec, environ, **kw: sh.parse_session_host(spec))
    seen, while_waiting = [], []

    def stopped(spec, host, *, should_stop, **kw):
        for hook in while_waiting:  # what happens while the host waits (a reclaim)
            hook()
        seen.append(should_stop())
        raise entry.HostStopped("session_host.engines.pool: stopped before any engine of the engine pool "
                                "registered")

    monkeypatch.setattr(entry, "session_host_pool", stopped)

    def run(environ=None, *, waiting=None, **kw):
        while_waiting[:] = [] if waiting is None else [waiting]
        spec = _run_spec(tmp_path)
        rounds = entry.run(spec, environ={} if environ is None else environ, incarnation="inc1",
                           resource_sampler=lambda emit: None, **kw)
        member = json.loads((tmp_path / "store" / "sample-buffer" / "members" / "ppu4" / "inc1.json").read_text())
        tape = [json.loads(line) for p in (tmp_path / "tape").glob("events.*.jsonl")
                for line in p.read_text().splitlines()]
        return rounds, member, [e["event"] for e in tape], seen

    yield run
    for sig, handler in handlers.items():
        signal.signal(sig, handler)


def test_a_host_stopped_before_its_first_engine_leaves_finished(host_run):
    rounds, member, events, _seen = host_run(stop=lambda: True)
    assert rounds == 0 and member["leave_reason"] == "FINISHED"
    assert member["detail"]["engines"] == "none registered"
    assert FINALIZED_EVENT in events and "rl_sampler_leave" in events


def test_a_host_reclaimed_before_its_first_engine_leaves_preempted(host_run, tmp_path):
    marker = tmp_path / "reclaim-marker"
    rounds, member, events, seen = host_run(environ={"YETO_SPOT_RECLAIM_MARKER": str(marker)},
                                            waiting=lambda: marker.write_text("{}"))
    assert seen == [True]
    assert rounds == 0 and member["leave_reason"] == "PREEMPTED"
    assert FINALIZED_EVENT not in events  # the next incarnation continues the tape


def _run_ended(tmp_path):
    """The engine pool's own verdict (``engine_role.RunEndWatch``) on the host's run store."""
    from yeto.launch.nc.engine_role import RunEndWatch

    store = store_for(str(tmp_path / "store"))
    return RunEndWatch(lambda: store, host_sampler="ppu4", started_at=0.0)()


def test_a_sigterm_while_the_host_waits_for_its_first_engine_stops_the_host_not_the_run(host_run, tmp_path):
    """A session host runs without the reclaim marker: SIGTERM stops the host (the
    handler is called as the signal would), also before any engine registered. It
    leaves STOPPED, which an engine pool's run end does not count, and writes no
    ``rl_learner_finalized``; a plain stop still leaves FINISHED and ends the run."""
    import signal

    rounds, member, events, seen = host_run(waiting=lambda: signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None))
    assert seen == [True]
    assert rounds == 0 and member["leave_reason"] == "STOPPED"
    assert member["detail"]["signal"] == "SIGTERM" and member["detail"]["engines"] == "none registered"
    assert FINALIZED_EVENT not in events and "rl_sampler_leave" in events
    assert _run_ended(tmp_path) is None
    _rounds, member, events, _seen = host_run(stop=lambda: True)  # the island's stop: the run ends
    assert member["leave_reason"] == "FINISHED" and FINALIZED_EVENT in events
    assert _run_ended(tmp_path) is not None


def test_a_host_started_with_the_reclaim_marker_gets_no_host_stop_handlers(host_run, tmp_path):
    """With the marker armed (refused at start; here the refusal is stubbed) the reclaim
    route owns the signals: ``install_marker_signals``, never the host's stop handlers."""
    import signal

    marker = tmp_path / "reclaim-marker"
    handlers = []
    host_run(environ={"YETO_SPOT_RECLAIM_MARKER": str(marker)},
             waiting=lambda: handlers.append(signal.getsignal(signal.SIGTERM)))
    (handler,) = handlers
    assert callable(handler) and not isinstance(getattr(handler, "__self__", None), entry.HostStopSignals)
    handler(signal.SIGTERM, None)
    assert marker.exists()  # the marker route's handler: it writes the marker
    _rounds, _member, _events, _seen = host_run(waiting=lambda: handlers.append(signal.getsignal(signal.SIGTERM)))
    assert isinstance(getattr(handlers[-1], "__self__", None), entry.HostStopSignals)  # without it: the host's


def test_a_pending_handoff_request_does_not_stop_the_wait_for_the_first_engine(host_run, tmp_path):
    from yeto.rl.engine.sampler_resume import request_handoff

    request_handoff(store_for(str(tmp_path / "store")), "ppu4", "ppu5")
    _rounds, _member, _events, seen = host_run()
    assert seen == [False]  # join_check judges the request later, with the island's stop


def test_a_host_sets_docker_host_to_its_own_daemon_or_refuses_another(host_run):
    env: dict[str, str] = {}
    host_run(environ=env, stop=lambda: True)
    assert env["DOCKER_HOST"] == "unix:///var/run/docker.sock"
    with pytest.raises(entry.SamplerSpecError, match="DOCKER_HOST is ssh://sbx@192.0.2.11"):
        host_run(environ={"DOCKER_HOST": "ssh://sbx@192.0.2.11"}, stop=lambda: True)
    host_run(environ={"DOCKER_HOST": "unix:///var/run/docker.sock/"}, stop=lambda: True)  # the same daemon


def test_without_session_host_docker_host_is_untouched(tmp_path, monkeypatch):
    from tests.test_stage1_gaps import _sampler_spec

    monkeypatch.setenv("YETO_SPOT_RECLAIM_MARKER", str(tmp_path / "reclaim-marker"))
    env: dict[str, str] = {}
    assert entry.run(_sampler_spec(tmp_path), environ=env, resource_sampler=lambda emit: None) == 2
    assert "DOCKER_HOST" not in env


def test_a_stopped_host_gives_its_dispenser_rows_back_once(host_run, monkeypatch):
    real = entry.build_prompts
    closes = []

    class Counting:
        def __init__(self, inner):
            self.__dict__["_inner"] = inner

        def __getattr__(self, name):
            return getattr(self.__dict__["_inner"], name)

        def close(self):
            closes.append(1)
            return {"returned": 2}

    monkeypatch.setattr(entry, "build_prompts", lambda spec, env: Counting(real(spec, env)))
    rounds, member, events, _seen = host_run(stop=lambda: True)
    assert rounds == 0 and member["leave_reason"] == "FINISHED"
    assert closes == [1] and events.count("rl_dispense_close") == 1


def _stopped_leave(**over):
    """``host_stopped_leave`` with recording fakes: ``(rounds, calls)``."""
    from types import SimpleNamespace

    calls = {"leave": [], "emit": [], "exit": [], "close": 0}

    class Prompts:
        def close(self):
            calls["close"] += 1
            return {"returned": 3}

    kw = dict(reclaimed=False, fenced=False, stop_reason=None,
              lease=SimpleNamespace(detail=lambda: {"fenced_by": "inc9"}), until=None,
              trainers_ended=SimpleNamespace(seen=False),
              leave=lambda reason, **detail: calls["leave"].append((reason.name, detail)),
              emit=lambda event, **fields: calls["emit"].append(event),
              node=SimpleNamespace(exit=lambda code, reason: calls["exit"].append((code, reason))),
              prompts=Prompts())
    kw.update(over)
    return entry.host_stopped_leave(entry.HostStopped("stopped"), **kw), calls


def test_a_fenced_host_stopped_before_its_first_engine_leaves_fenced():
    rounds, calls = _stopped_leave(fenced=True)
    assert rounds == 0 and calls["leave"][0][0] == "FENCED" and calls["leave"][0][1]["fenced_by"] == "inc9"
    assert calls["close"] == 1 and calls["exit"] == [(0, "FENCED")] and FINALIZED_EVENT in calls["emit"]


def test_a_reclaim_wins_over_a_fence_and_the_stop_reason():
    _rounds, calls = _stopped_leave(reclaimed=True, fenced=True, stop_reason=lambda: 1 / 0)
    assert calls["leave"][0][0] == "PREEMPTED" and calls["exit"] == [(entry.RECLAIM_EXIT_CODE, "PREEMPTED")]
    assert calls["close"] == 1 and FINALIZED_EVENT not in calls["emit"]


def test_the_callers_stop_reason_names_the_leave():
    from yeto.rl.pool_client import LeaveReason

    _rounds, calls = _stopped_leave(stop_reason=lambda: (LeaveReason.FENCED, {"fenced": "other run"}))
    assert calls["leave"] == [("FENCED", {"rounds": 0, "dropped_groups": 0, "engines": "none registered",
                                          "fenced": "other run"})]


def test_only_a_session_hosts_leave_names_the_stale_request_it_took_over():
    stale = ("ppu5", "20.0")
    assert entry.stale_handoff_detail(object(), stale) == {entry.STALE_HANDOFF_DETAIL: ["ppu5", "20.0"]}
    assert entry.stale_handoff_detail(None, stale) == {}  # any other sampler: its member record is unchanged
    assert entry.stale_handoff_detail(object(), None) == {}
