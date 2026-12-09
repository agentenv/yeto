"""End-to-end CPU integration tests for WAN transport non-delivery and group affinity.

Wires the full session-host stack without shallow mocks:
  SessionHost spec parsing & static validation -> session_host_pool (HostEnginePool +
  AgentEngine / AttachedServer + real httpx_call over loopback HTTP) -> TurnSwitch ->
  RecordsProxy / RecordingBackend (TITO + group_key + affinity + turn_provenance) ->
  ProxyTokenRecorder (real aiohttp HTTP server) -> AgenticRound (real HTTP multi-turn
  harness) -> FileSampleBuffer -> XhwGuard.

Covers four end-to-end scenarios:
  (a) Normal multi-group sampling with prompt-group affinity clustering + XhwGuard
      de-collinearization and accurate quarantine of a single drifting engine.
  (b) Healthy-engine Post-Dispatch failures (500/503 without x-yeto-non-delivery, and
      real httpx.ReadTimeout) fail immediately without consuming request_retries or
      replaying prefill on peer engines.
  (c) Healthy-engine Pre-Dispatch failures (503 with x-yeto-non-delivery: 1, and real
      httpx.ConnectError) replay transparently across engines with complete buffer writes.
  (d) Engine crash mid-trajectory (_engine_at_fault=True) takes the faulty engine down
      and seamlessly migrates in-flight multi-turn trajectories to the surviving peer,
      producing complete samples, migration provenance, complete event tape, and zero leaks.
"""

from __future__ import annotations

import copy
import json
import math
import random
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
import pytest

from test_records_proxy import (  # noqa: F401 - qwen pytest fixture
    SIGNED,
    assistant,
    call,
    echo,
    model_text,
    qwen,
    responses_body,
    tool_output,
    turn_end,
    user_item,
)
from yeto.rl.adapters.miles import buffer_rollout as br
from yeto.rl.adapters.sampler_engines.fake import FakeEngine
from yeto.rl.adapters.sampler_engines.server import NON_DELIVERY_HEADER, httpx_call
from yeto.rl.agentic import TrialVerdict
from yeto.rl.engine import engine_agent as ea
from yeto.rl.engine import engine_agent_entry as agent_entry
from yeto.rl.engine import engine_sampler_entry as entry
from yeto.rl.engine import session_host as sh
from yeto.rl.engine import xhw_guard as xg
from yeto.rl.engine.agentic_round import AgenticRound
from yeto.rl.engine.buffer_payload import GroupWriter, decode_group
from yeto.rl.engine.engine_pool import DOWN_EVENT, STATS_EVENT, UP_EVENT
from yeto.rl.engine.engine_sampler import PromptItem
from yeto.rl.engine.host_loader import PoolReleaseLoader
from yeto.rl.engine.policy_release import PolicyReleaseStore
from yeto.rl.engine.resume import CheckpointStore
from yeto.rl.engine.sample_buffer import FileSampleBuffer
from yeto.rl.engine.sampler_checks import PostLoadChecks
from yeto.rl.engine.sampler_engine import Provenance, SamplingParams
from yeto.rl.engine.turn_switch import TurnSwitch
from yeto.rl.harness.chat_templates import ChatTemplate
from yeto.rl.harness.gateway.proxy import RecordsProxy
from yeto.rl.harness.gateway.recorder import ProxyTokenRecorder

SECRET = "e2e-host-agent-secret"
SECRET_ENV = "YETO_TEST_WAN_E2E_AGENT_SECRET"
AGENT_TASK = {"instance_id": "wan-e2e-task", "agent_name": "codex"}


def _free_ports(count: int) -> list[int]:
    """Reserve ``count`` distinct unused localhost TCP ports."""
    rng = random.Random()
    for _ in range(200):
        base = rng.randrange(22000, 58000 - count)
        socks: list[socket.socket] = []
        try:
            for port in range(base, base + count):
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("127.0.0.1", port))
                socks.append(sock)
        except OSError:
            continue
        finally:
            for sock in socks:
                sock.close()
        return list(range(base, base + count))
    raise RuntimeError(f"could not find {count} free localhost ports")


def _encode_script(template: ChatTemplate, messages: list[dict[str, Any]]) -> list[list[int]]:
    """Pre-encode scripted assistant messages (with stop token) for thread-safe serving."""
    encoded: list[list[int]] = []
    for msg in messages:
        reply = model_text(template, msg)
        ids = list(template.encode(reply))
        stop_id = template.encode(turn_end(template, msg))[0]
        encoded.append([*ids, stop_id])
    return encoded


class _MockVllmServer(ThreadingHTTPServer):
    """Real HTTP/1.1 mock vLLM server supporting multi-turn scripted token replies and fault injection."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        port: int,
        engine_id: str,
        template: ChatTemplate,
        encoded_turns: list[list[int]],
    ) -> None:
        super().__init__(("127.0.0.1", port), _MockVllmHandler)
        self.engine_id = engine_id
        self.template = template
        self.encoded_turns = encoded_turns
        self.lock = threading.Lock()
        self.healthy = True
        self.completions_received = 0
        self.completions_succeeded = 0
        self.health_checks = 0
        self.faults: list[dict[str, Any]] = []
        self.on_completion_index: Callable[[int, _MockVllmServer], dict[str, Any] | None] | None = None
        self.cancel_delays = threading.Event()

    def next_fault(self) -> dict[str, Any] | None:
        with self.lock:
            self.completions_received += 1
            call_idx = self.completions_received
            fault = self.faults.pop(0) if self.faults else None
            hook = self.on_completion_index
        if fault is None and hook is not None:
            fault = hook(call_idx, self)
        return fault

    def complete(self, body: dict[str, Any]) -> dict[str, Any]:
        prompts = body["prompt"]
        choices = []
        for idx, prompt_ids in enumerate(prompts):
            text = self.template.decode(prompt_ids)
            turn_idx = text.count("tool_result_")
            token_ids = self.encoded_turns[min(turn_idx, len(self.encoded_turns) - 1)]
            choices.append(
                {
                    "index": idx,
                    "text": "",
                    "finish_reason": "stop",
                    "logprobs": {
                        "tokens": [f"token_id:{t}" for t in token_ids],
                        "token_logprobs": [-0.25] * len(token_ids),
                    },
                }
            )
        with self.lock:
            self.completions_succeeded += 1
        return {"choices": choices}


class _MockVllmHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def _send_json(self, status: int, payload: Any, headers: dict[str, str] | None = None) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def _dispatch(self, method: str) -> None:
        server: _MockVllmServer = self.server  # type: ignore[assignment]
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}") if length else {}

        if (method, self.path) == ("GET", "/health"):
            with server.lock:
                server.health_checks += 1
                is_healthy = server.healthy
            if is_healthy:
                self._send_json(200, {})
            else:
                self._send_json(503, {"error": "server crashed"})
            return

        if (method, self.path) == ("GET", "/version"):
            self._send_json(200, {"version": "0.33.0"})
            return

        if (method, self.path) == ("GET", "/v1/models"):
            self._send_json(200, {"data": [{"id": "yeto-policy", "max_model_len": 32768}]})
            return

        if (method, self.path) in (("POST", "/pause?mode=abort"), ("POST", "/resume")):
            self._send_json(200, {})
            return

        if (method, self.path) == ("POST", "/v1/completions"):
            fault = server.next_fault()
            if fault is not None:
                kind = fault["kind"]
                if kind == "http":
                    self._send_json(
                        int(fault["status"]),
                        fault.get("body", {"error": f"injected {fault['status']}"}),
                        headers=fault.get("headers"),
                    )
                    return
                if kind == "delay":
                    server.cancel_delays.wait(timeout=float(fault["seconds"]))
                    try:
                        self._send_json(200, server.complete(body))
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    return
                if kind == "crash_reset":
                    with server.lock:
                        server.healthy = False
                    # Drop the TCP connection mid-response to trigger real RemoteProtocolError (status=0).
                    self.close_connection = True
                    return
                if kind == "crash_500":
                    with server.lock:
                        server.healthy = False
                    self._send_json(500, {"error": "engine died mid-prefill"})
                    return
            self._send_json(200, server.complete(body))
            return

        self._send_json(404, {"error": self.path})


class _HttpCodexHarness:
    """Multi-turn HTTP harness speaking Responses API against ProxyTokenRecorder."""

    def __init__(
        self,
        *,
        max_turns: int = 3,
        reward_fn: Callable[[str], float] | None = None,
    ) -> None:
        self.max_turns = max_turns
        self.reward_fn = reward_fn or (lambda _tid: 1.0)
        self.http_statuses: list[tuple[str, int, int]] = []
        self._lock = threading.Lock()

    async def run(self, task: Any, endpoint: str) -> TrialVerdict:
        items: list[dict[str, Any]] = [user_item(f"solve {task.trajectory_id}")]
        url = f"{endpoint}/responses"
        timeout = aiohttp.ClientTimeout(total=30.0)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            for turn in range(self.max_turns):
                async with session.post(url, json=responses_body(copy.deepcopy(items))) as resp:
                    status = resp.status
                    data = await resp.json()
                with self._lock:
                    self.http_statuses.append((task.trajectory_id, turn, status))
                if status != 200:
                    raise RuntimeError(f"gateway HTTP {status}: {data}")
                items += echo(data["output"])
                tool_calls = [out for out in data["output"] if out["type"] == "function_call"]
                if not tool_calls:
                    return TrialVerdict(rewards={"reward": float(self.reward_fn(task.trajectory_id))})
                for out in tool_calls:
                    items.append(tool_output(out["call_id"], f"tool_result_{turn}"))
        raise RuntimeError(f"exceeded max_turns={self.max_turns} without final message")


def _session_host_spec(
    engine_endpoints: list[tuple[str, int, int]],
    *,
    proxy_port: int,
    request_timeout_s: float = 15.0,
    health_failures: int = 1,
    group_affinity: bool = True,
    group_overflow_slack: int = 8,
) -> dict[str, Any]:
    """Build a valid sampler spec with a static ``session_host`` section."""
    return {
        "sampler_id": "host-0",
        "engine": {
            "factory": "yeto.rl.adapters.sampler_engines.from_spec:build",
            "adapter": "vllm-server",
            "platform": "rocm",
            "server": {
                "base_dir": "/remote/models/base",
                "card_model": "MI355X",
                "device_family": "rocm",
                "engine_version": "k31-e2e",
                "precision": "bf16",
                "quant_scheme": "bf16",
                "topology": "tp8",
                "max_model_len": 32768,
                "host": "127.0.0.1",
                "port": 30000,
                "in_place_reload": True,
                "start_timeout_s": 5.0,
                "request_timeout_s": request_timeout_s,
            },
            "options": {
                "tp": 8,
                "agent_state_ttl_s": 0.0,
                "agent_poll_s": 0.05,
            },
        },
        "agentic": {
            "task_defaults": {"provider": "remote-docker"},
            "envs": {
                "hosts": [
                    {
                        "name": "sbx-host-0",
                        "docker_host": "ssh://sbx@192.0.2.10",
                        "preemptible": False,
                    }
                ]
            },
        },
        "session_host": {
            "host": "sbx-host-0",
            "docker_host": "unix:///var/run/docker.sock",
            "proxy_listen": f"127.0.0.1:{proxy_port}",
            "tokenizer": "/srv/tokenizer",
            "engines": {
                "static": [
                    {
                        "id": eid,
                        "vllm": f"http://127.0.0.1:{vport}",
                        "agent": f"http://127.0.0.1:{aport}",
                    }
                    for eid, vport, aport in engine_endpoints
                ],
                "agent_secret": {"env": SECRET_ENV},
                "wait_limit_s": 10.0,
                "health_failures": health_failures,
                "prefetch_quorum_s": 10.0,
                "group_affinity": group_affinity,
                "group_overflow_slack": group_overflow_slack,
            },
        },
    }


def _share_matrix_cond(rows: list[dict[str, float]], sources: list[str]) -> tuple[int, float]:
    """Column-normalized rank and condition number matching xhw_guard._identifiability."""
    n = len(sources)
    index = {s: i for i, s in enumerate(sources)}
    x = np.zeros((len(rows), n), dtype=np.float64)
    for r, shares in enumerate(rows):
        for s, w in shares.items():
            x[r, index[s]] = w
    norms = np.linalg.norm(x, axis=0)
    xs = x / np.where(norms > 0, norms, 1.0)
    sv = np.linalg.svd(xs, compute_uv=False) if x.size else np.zeros(0)
    rank = int((sv > 1e-9 * (sv[0] if sv.size else 1.0)).sum()) if sv.size else 0
    cond = float(sv[0] / sv[-1]) if sv.size == n and sv.size and sv[-1] > 0 else math.inf
    return rank, cond


class _SessionHostCluster:
    """Manages real mock vLLM + EngineAgent servers, SessionHost pool, TurnSwitch, and RecordsProxy."""

    def __init__(
        self,
        tmp_path: Path,
        template: ChatTemplate,
        script_messages: list[dict[str, Any]],
        *,
        num_engines: int = 2,
        request_timeout_s: float = 15.0,
        health_failures: int = 1,
        request_retries: int = 2,
        max_resends: int = 4,
        group_affinity: bool = True,
        group_overflow_slack: int = 8,
    ) -> None:
        self.tmp_path = tmp_path
        self.template = template
        self.events: list[tuple[str, dict[str, Any]]] = []
        self._events_lock = threading.Lock()
        self.servers: list[ThreadingHTTPServer] = []
        self._server_threads: list[threading.Thread] = []
        self.vllms: dict[str, _MockVllmServer] = {}
        self.agents: dict[str, ea.EngineAgent] = {}

        encoded = _encode_script(template, script_messages)
        ports = _free_ports(num_engines * 2 + 1)
        proxy_port = ports[-1]
        endpoints: list[tuple[str, int, int]] = []

        release_store = CheckpointStore(tmp_path / "releases")
        host_releases = PolicyReleaseStore(release_store, keep=4)
        host_releases.release(1, "hash-v1", lambda d: (d / "model.safetensors").write_text("weights"))
        self.release = host_releases.latest()

        try:
            for k in range(num_engines):
                eid = f"e{k}"
                vport, aport = ports[2 * k], ports[2 * k + 1]
                endpoints.append((eid, vport, aport))

                vllm = _MockVllmServer(vport, eid, template, encoded)
                vllm_thread = threading.Thread(target=vllm.serve_forever, daemon=True, name=f"mock-vllm-{eid}")
                vllm_thread.start()
                self._server_threads.append(vllm_thread)
                self.vllms[eid] = vllm
                self.servers.append(vllm)

                agent = ea.EngineAgent(
                    FakeEngine(expert_matrices=None),
                    PolicyReleaseStore(release_store, keep=4, cache_dir=tmp_path / f"cache-{eid}"),
                    engine_id=eid,
                    incarnation=f"inc-{eid}",
                    emit=lambda _e, **_f: None,
                    checks=PostLoadChecks(
                        expected_expert_matrices=None,
                        fixed_prompts=(),
                        probe_pairs=(("Q", " 7"),),
                    ),
                )
                agent_srv = agent_entry.make_server(agent, port=aport, secret=SECRET)
                agent_thread = threading.Thread(target=agent_srv.serve_forever, daemon=True, name=f"mock-agent-{eid}")
                agent_thread.start()
                self._server_threads.append(agent_thread)
                agent.boot()
                agent.prefetch(asdict(self.release))
                deadline = time.monotonic() + 10.0
                while not agent.ready(int(self.release.seq)).get("on_disk"):
                    assert time.monotonic() < deadline, f"agent {eid} did not finish prefetching release"
                    time.sleep(0.01)
                self.agents[eid] = agent
                self.servers.append(agent_srv)

            self.spec = _session_host_spec(
                endpoints,
                proxy_port=proxy_port,
                request_timeout_s=request_timeout_s,
                health_failures=health_failures,
                group_affinity=group_affinity,
                group_overflow_slack=group_overflow_slack,
            )
            self.parsed_host = sh.check_session_host_static(self.spec)
            assert self.parsed_host is not None

            self.pool = entry.session_host_pool(self.spec, self.parsed_host)
            self.pool.probe_interval_s = None
            self.pool.poll_s = 0.05
            self.pool.request_retries = request_retries
            self.pool.max_resends = max_resends
            self.pool.on_event = self.emit

            PoolReleaseLoader(self.pool, self.emit, poll_s=0.05).start(None, 1, release=self.release)
            assert sorted(self.pool.up_ids()) == [f"e{k}" for k in range(num_engines)]
        except BaseException:
            for srv in self.servers:
                srv.shutdown()
                srv.server_close()
            raise

        self.switch = TurnSwitch(self.pool, wait_s=30.0)
        self.proxy = RecordsProxy(
            self.switch,
            template,
            model="policy",
            signed_sampling=SIGNED,
            sampler_id="host-0",
        )
        self.recorder = ProxyTokenRecorder(self.proxy)
        self.buffer_root = tmp_path / "buffer"
        self.buffer = FileSampleBuffer(CheckpointStore(self.buffer_root), batch_size=1)

    def emit(self, _event: str, /, **fields: Any) -> None:
        with self._events_lock:
            self.events.append((_event, fields))

    def build_round(
        self,
        *,
        harness: Any,
        prompts_fn: Callable[[int], list[PromptItem]],
        n: int,
        max_in_flight: int = 4,
        min_samples: int = 1,
        infra_retries: int = 0,
    ) -> AgenticRound:
        sampling = SamplingParams(max_tokens=256, n=n)
        provenance = Provenance.of(self.pool.identity, sampler_id="host-0", sampling=sampling)
        return AgenticRound(
            self.pool,
            GroupWriter(self.buffer, "host-0"),
            recorder=self.recorder,
            harness=harness,
            max_in_flight=max_in_flight,
            max_response_len=2048,
            min_samples=min_samples,
            infra_retries=infra_retries,
            infra_retry_backoff_s=0.0,
            task_defaults={"provider": "remote-docker"},
            prompts=prompts_fn,
            sampling=sampling,
            provenance=provenance,
            incarnation="inc-host-0",
            emit=self.emit,
            weight_switch="turn",
            turn_switch=self.switch,
            release_poll_s=0.0,
            wait_s=0.005,
        )

    def read_entries(self) -> list[tuple[Any, list[dict[str, Any]]]]:
        reader = FileSampleBuffer(CheckpointStore(self.buffer_root), batch_size=1)
        reader.refresh()
        out = []
        for selected in reader.select("trainer-0", 1000):
            samples = decode_group(reader.read_payload(selected.entry.payload_ref))
            out.append((selected.entry, samples))
        return out

    def events_of(self, name: str) -> list[dict[str, Any]]:
        with self._events_lock:
            return [f for n, f in self.events if n == name]

    def close(self) -> None:
        for vllm in self.vllms.values():
            vllm.cancel_delays.set()
        self.pool.stop()
        for srv in self.servers:
            srv.shutdown()
            srv.server_close()
        for thread in self._server_threads:
            thread.join(timeout=5.0)
            assert not thread.is_alive(), f"server thread {thread.name} did not exit"


TWO_TURN_SCRIPT = [
    assistant("inspect files", calls=[call("c0", "ls")]),
    assistant("all done", content="Completed the task."),
]

THREE_TURN_SCRIPT = [
    assistant("check workspace", calls=[call("c0", "ls")]),
    assistant("read file", calls=[call("c1", "cat a.txt")]),
    assistant("finished", content="The file says hello."),
]


# ====================================================================== Scenario (a)
@pytest.mark.timeout(120)
def test_e2e_group_affinity_and_xhw_guard_quarantines_drifting_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, qwen: ChatTemplate  # noqa: F811
) -> None:
    """(a) Multi-group multi-turn sampling clusters each prompt group on its primary
    engine, releases group_affinity cleanly via forget_group, and feeds real buffer
    provenance into XhwGuard(max_cond=20) to quarantine only the drifting engine."""
    monkeypatch.setenv("YETO_RL_RELEASE_SPREAD_S", "0")
    monkeypatch.setenv(SECRET_ENV, SECRET)

    cluster = _SessionHostCluster(
        tmp_path,
        qwen,
        TWO_TURN_SCRIPT,
        num_engines=2,
        group_affinity=True,
        group_overflow_slack=8,
    )
    harness = _HttpCodexHarness(max_turns=2)
    groups_per_step = 3
    trials_per_group = 3
    num_steps = 4

    def prompts_for_round(rollout_id: int) -> list[PromptItem]:
        if rollout_id >= num_steps:
            return []
        return [
            PromptItem(
                f"p{rollout_id}_{g}",
                f"task {rollout_id}-{g}",
                metadata={"agent_task": dict(AGENT_TASK)},
            )
            for g in range(groups_per_step)
        ]

    rnd = cluster.build_round(
        harness=harness,
        prompts_fn=prompts_for_round,
        n=trials_per_group,
        max_in_flight=3,  # finish each group's 3 trials together while keeping slack well below overflow
        min_samples=trials_per_group,
    )
    try:
        assert cluster.parsed_host.group_affinity is True
        assert cluster.pool.group_affinity is True

        for step in range(num_steps):
            rnd(step)
            rnd.flush()

        # Every group was forgotten when its trials ended; zero leaked affinity bindings.
        assert cluster.pool._group_affinity == {}
        assert cluster.pool._affinity == {}
        assert cluster.proxy.backend.groups == {}
        assert cluster.proxy.backend.sessions == {}

        entries = cluster.read_entries()
        assert len(entries) == num_steps * groups_per_step

        # Verify each prompt group clustered on a single primary engine with 0 migrations.
        for buf_entry, samples in entries:
            assert len(samples) == trials_per_group
            engines_map = buf_entry.provenance["engines"]
            assert len(engines_map) == 1
            only_eid = next(iter(engines_map))
            assert engines_map[only_eid]["turns"] == trials_per_group * 2
            assert buf_entry.provenance["engine_migrations"] == 0
            for sample in samples:
                assert sample["status"] == "completed"
                assert sample["metadata"]["agent_turns"] == 2
                assert sample["metadata"]["provenance"]["engine_migrations"] == 0
                assert list(sample["metadata"]["provenance"]["engines"]) == [only_eid]

        # Feed real buffer entry provenances per rollout step into XhwGuard (e1 drifts, e0 clean).
        truth = {"e0": 0.02, "e1": 0.30}
        guard = xg.XhwGuard(window=4, min_rounds=2, action="quarantine", max_cond=20.0)
        by_step: dict[int, list[Any]] = {}
        for buf_entry, _samples in entries:
            assert buf_entry.sampler_round is not None
            by_step.setdefault(int(buf_entry.sampler_round["rollout_id"]), []).append(buf_entry)

        step_share_rows: list[dict[str, float]] = []
        all_sources: set[str] = set()
        drift_source: str | None = None
        clean_source: str | None = None
        last_xhw_event: dict[str, Any] = {}

        for step in range(num_steps):
            step_tokens: dict[str, float] = {}
            step_groups: dict[str, int] = {}
            for buf_entry in by_step[step]:
                prov = buf_entry.provenance
                tok_total = sum(int(v["tokens"]) for v in prov["engines"].values())
                split = xg.split_tokens(prov, tok_total)
                for src, tok in split.items():
                    step_tokens[src] = step_tokens.get(src, 0.0) + tok
                    all_sources.add(src)
                    if src.startswith("host-0@e1|"):
                        drift_source = src
                    elif src.startswith("host-0@e0|"):
                        clean_source = src
                main_src = xg.group_source(prov)
                step_groups[main_src] = step_groups.get(main_src, 0) + 1

            total_tok = sum(step_tokens.values())
            shares = {s: t / total_tok for s, t in step_tokens.items()}
            step_share_rows.append(shares)
            step_abs_diff = sum(truth[s.split("|")[0].split("@")[1]] * w for s, w in shares.items())

            xhw_event = guard.observe(
                step,
                step_tokens,
                {
                    "train_rollout_logprob_abs_diff": step_abs_diff,
                    "train_rollout_kl": 0.002,
                    "sc_is_clipped": 0.001,
                },
                source_groups=step_groups,
            )
            cluster.emit("rl_xhw_mismatch", **xhw_event)
            last_xhw_event = xhw_event

        assert drift_source is not None and clean_source is not None
        rank, cond = _share_matrix_cond(step_share_rows, sorted(all_sources))
        assert rank == 2
        assert cond < 5.0  # well below max_cond=20

        # Drifting engine e1 is quarantined (never held as collinear); healthy e0 stays ok.
        assert set(last_xhw_event["actions"]) == {drift_source}
        assert last_xhw_event["actions"][drift_source]["action"] == "quarantine"
        assert last_xhw_event["sources"][drift_source]["level"] == "act"
        assert last_xhw_event["sources"][drift_source]["action"] == "quarantine"
        assert "held" not in last_xhw_event["sources"][drift_source]
        assert last_xhw_event["sources"][clean_source]["level"] == "ok"
        assert last_xhw_event["sources"][clean_source]["action"] is None

        # Applying XhwGuard's quarantine action to the real BatchReader filters out drifting e1 groups
        # while continuing to serve healthy e0 groups.
        reader_buf = FileSampleBuffer(CheckpointStore(cluster.buffer_root), batch_size=1)
        batch_reader = br.BatchReader(reader_buf, max_policy_age=4, prefetch=False, read_workers=1)
        batch_reader.set_xhw_actions(last_xhw_event["actions"])
        e0_group_count = sum(1 for e, _ in entries if xg.group_source(e.provenance) == clean_source)
        e1_group_count = sum(1 for e, _ in entries if xg.group_source(e.provenance) == drift_source)
        assert e0_group_count > 0 and e1_group_count > 0
        taken, rep = batch_reader.take(0, e0_group_count, current_version=1)
        assert len(taken) == e0_group_count
        assert set(rep.position_sources.values()) == {clean_source}
        assert rep.quarantined_groups > 0

        stats = cluster.pool.stats()
        assert stats["group_affinity_hits"] > 0
        assert stats["migrations"] == 0
        assert stats["post_dispatch_failures"] == 0

        # Verify event tape coverage across pool, agentic round, and xhw_guard.
        cluster.pool.emit_stats()
        assert len(cluster.events_of(UP_EVENT)) == 2
        assert len(cluster.events_of("rl_agentic_group")) == num_steps * groups_per_step
        assert len(cluster.events_of("rl_sampler_engine_round")) >= num_steps
        assert len(cluster.events_of("rl_xhw_mismatch")) == num_steps
        assert len(cluster.events_of(STATS_EVENT)) >= 1
    finally:
        rnd.close()
        cluster.close()

    assert cluster.pool._prober is None
    assert not rnd.loop._thread.is_alive()
    assert all(s["inflight"] == 0 for s in cluster.pool.engine_states().values())


# ====================================================================== Scenario (b)
@pytest.mark.timeout(120)
def test_e2e_healthy_engine_post_dispatch_5xx_and_read_timeout_fail_immediately_without_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, qwen: ChatTemplate  # noqa: F811
) -> None:
    """(b) Post-Dispatch 500, 503 (without x-yeto-non-delivery), and real httpx.ReadTimeout
    on a healthy engine fail at once: request_retries is never spent, peer engine e1 receives
    zero prefill calls, post_dispatch_failures increments, and events are taped."""
    monkeypatch.setenv("YETO_RL_RELEASE_SPREAD_S", "0")
    monkeypatch.setenv(SECRET_ENV, SECRET)

    cluster = _SessionHostCluster(
        tmp_path,
        qwen,
        TWO_TURN_SCRIPT,
        num_engines=2,
        request_timeout_s=0.25,
        health_failures=1,
        request_retries=2,
        group_affinity=True,
    )
    harness = _HttpCodexHarness(max_turns=2)

    # Group rotation assigns round 0 -> e0, round 1 -> e1, round 2 -> e0.
    # Inject a distinct Post-Dispatch fault on each round's target engine while both remain healthy.
    cluster.vllms["e0"].faults = [
        {"kind": "http", "status": 500, "body": {"error": "post-dispatch 500"}},
        {"kind": "delay", "seconds": 0.75},
    ]
    cluster.vllms["e1"].faults = [
        {"kind": "http", "status": 503, "body": {"error": "post-dispatch 503 overloaded"}},
    ]

    prompts_by_round = {
        0: [PromptItem("post-500", "task 500", metadata={"agent_task": dict(AGENT_TASK)})],
        1: [PromptItem("post-503", "task 503", metadata={"agent_task": dict(AGENT_TASK)})],
        2: [PromptItem("post-timeout", "task timeout", metadata={"agent_task": dict(AGENT_TASK)})],
        3: [PromptItem("healthy-ok", "task ok", metadata={"agent_task": dict(AGENT_TASK)})],
    }

    rnd = cluster.build_round(
        harness=harness,
        prompts_fn=lambda r: prompts_by_round.get(r, []),
        n=1,
        max_in_flight=1,
        min_samples=1,
        infra_retries=0,
    )
    try:
        # Three rounds hitting Post-Dispatch failures: each fails immediately without replaying to its peer.
        fault_plan = [
            (0, "e0", "e1"),  # HTTP 500 without non-delivery header
            (1, "e1", "e0"),  # HTTP 503 without non-delivery header
            (2, "e0", "e1"),  # real httpx.ReadTimeout
        ]
        for expected_idx, (rid, target_id, peer_id) in enumerate(fault_plan, start=1):
            before = {eid: srv.completions_received for eid, srv in cluster.vllms.items()}
            rnd(rid)
            rnd.flush()
            # Target engine saw exactly 1 call; peer engine saw strictly 0 calls (no second prefill).
            assert cluster.vllms[target_id].completions_received == before[target_id] + 1
            assert cluster.vllms[peer_id].completions_received == before[peer_id]
            assert cluster.vllms["e0"].completions_succeeded == 0
            assert cluster.vllms["e1"].completions_succeeded == 0

            stats = cluster.pool.stats()
            assert stats["post_dispatch_failures"] == expected_idx
            assert stats["request_failures"] == expected_idx
            assert stats["resends"] == 0
            assert stats["marked_down"] == 0
            assert all(s["state"] == "up" and s["failures"] == 0 for s in cluster.pool.engine_states().values())

            # Group and trajectory affinities are cleanly released even on dropped groups.
            assert cluster.pool._group_affinity == {}
            assert cluster.pool._affinity == {}

        # RecordsProxy translated each EngineUnavailable into HTTP 502 and wrote no corrupted buffer entries.
        assert [status for _, _, status in harness.http_statuses] == [502, 502, 502]
        assert cluster.read_entries() == []

        # Emit pool stats event and confirm tape records post_dispatch_failures accurately.
        cluster.pool.emit_stats()
        stats_events = cluster.events_of(STATS_EVENT)
        assert stats_events[-1]["post_dispatch_failures"] == 3
        assert stats_events[-1]["request_failures"] == 3
        assert stats_events[-1]["resends"] == 0
        assert stats_events[-1]["engines_up"] == 2

        group_events = cluster.events_of("rl_agentic_group")
        assert len(group_events) == 3
        assert all(ev["written"] is False and ev["dropped_reason"] == "below_min_samples" for ev in group_events)

        # Round 3: pool stays completely healthy and completes normally after the Post-Dispatch failures.
        rnd(3)
        rnd.flush()
        entries = cluster.read_entries()
        assert len(entries) == 1
        assert entries[0][0].sampler_round is not None
        assert int(entries[0][0].sampler_round["rollout_id"]) == 3
        assert len(entries[0][1]) == 1 and entries[0][1][0]["status"] == "completed"
        assert cluster.pool.stats()["post_dispatch_failures"] == 3
        assert cluster.pool._group_affinity == {}
        assert cluster.pool._affinity == {}
    finally:
        rnd.close()
        cluster.close()

    assert cluster.pool._prober is None
    assert not rnd.loop._thread.is_alive()
    assert all(s["inflight"] == 0 for s in cluster.pool.engine_states().values())


# ====================================================================== Scenario (c)
@pytest.mark.timeout(120)
def test_e2e_healthy_engine_pre_dispatch_failures_replay_transparently_across_engines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, qwen: ChatTemplate  # noqa: F811
) -> None:
    """(c) Pre-Dispatch failures on healthy e0 — (c1) HTTP 503 with x-yeto-non-delivery: 1
    and (c2) real httpx.ConnectError against an unbound localhost port — replay transparently
    onto peer engine e1 without dropping groups or marking e0 down."""
    monkeypatch.setenv("YETO_RL_RELEASE_SPREAD_S", "0")
    monkeypatch.setenv(SECRET_ENV, SECRET)

    cluster = _SessionHostCluster(
        tmp_path,
        qwen,
        TWO_TURN_SCRIPT,
        num_engines=2,
        health_failures=1,
        request_retries=2,
        group_affinity=True,
    )
    harness = _HttpCodexHarness(max_turns=2)

    # (c1) First round: e0 rejects turn 0 with Pre-Dispatch 503 + x-yeto-non-delivery: 1 header.
    cluster.vllms["e0"].faults = [
        {
            "kind": "http",
            "status": 503,
            "headers": {NON_DELIVERY_HEADER: "1"},
            "body": {"error": "proxy rejected before dispatch"},
        }
    ]

    # (c2) Prepare a real closed localhost port so httpx_call raises a genuine httpx.ConnectError
    # on e0's first /v1/completions of round 1 while GET /health still reaches healthy e0.
    dead_port = _free_ports(1)[0]
    e0_adapter = cluster.pool.member("e0").engine
    inject_connect_error = {"armed": False, "fired": 0}

    def wrapped_http(method: str, url: str, body: Any, timeout_s: float, headers: Any = None) -> tuple[int, Any]:
        if inject_connect_error["armed"] and method == "POST" and url.endswith("/v1/completions"):
            inject_connect_error["armed"] = False
            inject_connect_error["fired"] += 1
            return httpx_call(method, f"http://127.0.0.1:{dead_port}/v1/completions", body, timeout_s, headers=headers)
        return httpx_call(method, url, body, timeout_s, headers=headers)

    e0_adapter._http = wrapped_http

    prompts_by_round = {
        0: [PromptItem("pre-503", "task pre-503", metadata={"agent_task": dict(AGENT_TASK)})],
        1: [PromptItem("pre-conn", "task pre-conn", metadata={"agent_task": dict(AGENT_TASK)})],
    }

    rnd = cluster.build_round(
        harness=harness,
        prompts_fn=lambda r: prompts_by_round.get(r, []),
        n=2,
        max_in_flight=1,
        min_samples=2,
        infra_retries=0,
    )
    try:
        # Round 0 (c1): 503 + x-yeto-non-delivery: 1 on e0 replays trial 0 transparently onto e1;
        # e0 stays healthy and still serves trial 1 via its primary group binding.
        rnd(0)
        rnd.flush()

        assert cluster.vllms["e0"].completions_received == 3  # 1 pre-dispatch 503 + 2 turns of trial 1
        assert cluster.vllms["e0"].completions_succeeded == 2
        assert cluster.vllms["e1"].completions_received == 2  # replayed turn 0 + affinity turn 1 of trial 0
        assert cluster.vllms["e1"].completions_succeeded == 2
        stats0 = cluster.pool.stats()
        assert stats0["post_dispatch_failures"] == 0
        assert stats0["request_failures"] == 1
        assert stats0["resends"] == 0
        assert stats0["marked_down"] == 0
        assert all(s["state"] == "up" for s in cluster.pool.engine_states().values())

        # Round 1 (c2): real httpx.ConnectError on e0 replays trial 0 transparently onto e1
        # without ever reaching e0's HTTP server; trial 1 still runs cleanly on healthy e0.
        e0_before_recv = cluster.vllms["e0"].completions_received
        e0_before_succ = cluster.vllms["e0"].completions_succeeded
        e1_before_succ = cluster.vllms["e1"].completions_succeeded

        # Make e0 strictly preferred by resetting last_group_seq so e0 is picked first in round 1.
        with cluster.pool._cond:
            cluster.pool._entries["e0"].last_group_seq = 0
            cluster.pool._entries["e1"].last_group_seq = 999
        inject_connect_error["armed"] = True

        rnd(1)
        rnd.flush()

        assert inject_connect_error["fired"] == 1
        # ConnectError never reached e0's server: e0 received only trial 1's 2 successful turns.
        assert cluster.vllms["e0"].completions_received == e0_before_recv + 2
        assert cluster.vllms["e0"].completions_succeeded == e0_before_succ + 2
        assert cluster.vllms["e1"].completions_succeeded == e1_before_succ + 2

        stats1 = cluster.pool.stats()
        assert stats1["post_dispatch_failures"] == 0
        assert stats1["request_failures"] == 2
        assert stats1["resends"] == 0
        assert stats1["marked_down"] == 0
        assert all(s["state"] == "up" for s in cluster.pool.engine_states().values())

        # Both rounds wrote complete groups to FileSampleBuffer with every HTTP call returning 200 to the agent.
        assert all(status == 200 for _, _, status in harness.http_statuses)
        entries = cluster.read_entries()
        assert len(entries) == 2
        for buf_entry, samples in entries:
            assert len(samples) == 2
            assert all(s["status"] == "completed" and s["metadata"]["agent_turns"] == 2 for s in samples)
            assert buf_entry.provenance["engine_migrations"] == 0
            # Trial 0 replayed onto e1 (2 turns); trial 1 stayed on healthy primary e0 (2 turns).
            assert [list(s["metadata"]["provenance"]["engines"]) for s in samples] == [["e1"], ["e0"]]

        assert cluster.pool._group_affinity == {}
        assert cluster.pool._affinity == {}
        assert cluster.proxy.backend.groups == {}
    finally:
        rnd.close()
        cluster.close()

    assert cluster.pool._prober is None
    assert not rnd.loop._thread.is_alive()
    assert all(s["inflight"] == 0 for s in cluster.pool.engine_states().values())


# ====================================================================== Scenario (d)
@pytest.mark.timeout(120)
def test_e2e_crashed_engine_at_fault_migrates_in_flight_trajectories_seamlessly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, qwen: ChatTemplate  # noqa: F811
) -> None:
    """(d) Two 3-turn trajectories establish affinity on e0 during turn 0; on turn 1 e0
    crashes mid-request (connection reset + /health 503 -> _engine_at_fault=True). EnginePool
    takes e0 down (by='call'), emits rl_engine_pool_down, and migrates both in-flight
    trajectories seamlessly onto e1 to finish turns 1 and 2 with complete provenance and tape."""
    monkeypatch.setenv("YETO_RL_RELEASE_SPREAD_S", "0")
    monkeypatch.setenv(SECRET_ENV, SECRET)

    cluster = _SessionHostCluster(
        tmp_path,
        qwen,
        THREE_TURN_SCRIPT,
        num_engines=2,
        health_failures=1,
        request_retries=0,  # prove migration goes through _engine_at_fault + max_resends, not request_retries
        max_resends=4,
        group_affinity=True,
        group_overflow_slack=8,
    )
    harness = _HttpCodexHarness(max_turns=3)

    # Synchronize the 2 sibling trials so both finish turn 0 on e0 before turn 1 triggers e0's crash.
    turn0_barrier = threading.Barrier(2, timeout=15.0)
    orig_complete = cluster.vllms["e0"].complete

    def synced_e0_complete(body: dict[str, Any]) -> dict[str, Any]:
        result = orig_complete(body)
        if cluster.vllms["e0"].completions_succeeded <= 2:
            turn0_barrier.wait()
        return result

    cluster.vllms["e0"].complete = synced_e0_complete  # type: ignore[method-assign]
    # On the 3rd completion request (the first turn-1 call on e0), e0 crashes mid-flight:
    # /health flips to 503 and the socket drops -> RemoteProtocolError (status=0, non_delivery=False)
    # -> _engine_at_fault=True -> e0 marked down (by='call') -> seamless migration to e1.
    cluster.vllms["e0"].on_completion_index = (
        lambda idx, _srv: {"kind": "crash_reset"} if idx >= 3 else None
    )

    rnd = cluster.build_round(
        harness=harness,
        prompts_fn=lambda r: [PromptItem("crash-g0", "task crash", metadata={"agent_task": dict(AGENT_TASK)})]
        if r == 0
        else [],
        n=2,
        max_in_flight=2,
        min_samples=2,
        infra_retries=0,
    )
    try:
        rnd(0)
        rnd.flush()
        cluster.pool.emit_stats()

        # Both 3-turn trials succeeded with 200 OK on every gateway call and wrote a complete group.
        assert len(harness.http_statuses) == 6
        assert all(status == 200 for _, _, status in harness.http_statuses)

        entries = cluster.read_entries()
        assert len(entries) == 1
        buf_entry, samples = entries[0]
        assert len(samples) == 2

        # Provenance shows turn 0 on e0, turns 1-2 on e1, and 1 migration per trajectory (2 total).
        for sample in samples:
            assert sample["status"] == "completed"
            assert sample["metadata"]["agent_turns"] == 3
            assert sample["response_length"] > 0
            sprov = sample["metadata"]["provenance"]
            assert sprov["engine_migrations"] == 1
            assert set(sprov["engines"]) == {"e0", "e1"}
            assert sprov["engines"]["e0"]["turns"] == 1
            assert sprov["engines"]["e1"]["turns"] == 2
            assert sprov["engines"]["e0"]["tokens"] > 0
            assert sprov["engines"]["e1"]["tokens"] > 0

        gprov = buf_entry.provenance
        assert gprov["engine_migrations"] == 2
        assert set(gprov["engines"]) == {"e0", "e1"}
        assert gprov["engines"]["e0"]["turns"] == 2
        assert gprov["engines"]["e1"]["turns"] == 4

        # Pool state and counters reflect _engine_at_fault=True crash failover, not post_dispatch_failures.
        states = cluster.pool.engine_states()
        assert states["e0"]["state"] == "down" and states["e0"]["down_by"] == "call"
        assert states["e1"]["state"] == "up" and states["e1"]["inflight"] == 0

        stats = cluster.pool.stats()
        assert stats["migrations"] == 2
        assert stats["resends"] >= 1
        assert stats["marked_down"] == 1
        assert stats["post_dispatch_failures"] == 0
        assert stats["affinity_hits"] >= 2  # turn 2 on both trajectories stayed on e1

        # Verify complete event tape fields across pool and agentic round.
        up_events = cluster.events_of(UP_EVENT)
        assert {ev["engine_id"] for ev in up_events} == {"e0", "e1"}
        assert all("time_unix" in ev and ev["version"] == 1 for ev in up_events)

        down_events = cluster.events_of(DOWN_EVENT)
        assert len(down_events) == 1
        down_ev = down_events[0]
        assert down_ev["engine_id"] == "e0"
        assert down_ev["by"] == "call"
        assert down_ev["voided_calls"] >= 1
        assert isinstance(down_ev["call_affinity"], str) and down_ev["call_affinity"]
        assert "time_unix" in down_ev

        stats_events = cluster.events_of(STATS_EVENT)
        assert len(stats_events) >= 1
        last_stats = stats_events[-1]
        assert last_stats["migrations"] == 2
        assert last_stats["resends"] >= 1
        assert last_stats["post_dispatch_failures"] == 0
        assert last_stats["engines_up"] == 1
        assert last_stats["engine_states"] == {"e0": "down", "e1": "up"}

        group_events = cluster.events_of("rl_agentic_group")
        assert len(group_events) == 1
        assert group_events[0]["written"] is True
        assert group_events[0]["kept"] == 2
        assert group_events[0]["lost"] == {}

        round_events = cluster.events_of("rl_sampler_engine_round")
        assert len(round_events) >= 1
        assert any(ev["agentic"]["kept"] == 2 and ev["agentic"]["lost"] == {} for ev in round_events)

        # No leaked routing or session state.
        assert cluster.pool._group_affinity == {}
        assert cluster.pool._affinity == {}
        assert cluster.proxy.backend.groups == {}
        assert cluster.proxy.backend.sessions == {}
    finally:
        rnd.close()
        cluster.close()

    # Close event emitted and all threads / resources cleanly shut down.
    assert len(cluster.events_of("rl_agentic_close")) == 1
    assert cluster.pool._prober is None
    assert not rnd.loop._thread.is_alive()
    assert all(s["inflight"] == 0 for s in cluster.pool.engine_states().values())
