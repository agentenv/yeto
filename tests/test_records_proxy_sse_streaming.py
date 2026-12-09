"""Gateway passthrough SSE streaming, StreamingSamplerEngine, and pre/post first-delta
fault-fence tests (CPU).

Covers:
* Task 2.1: ``StreamingSamplerEngine`` protocol, ``VllmServerEngine`` and
  ``AgentEngine`` (``vllm-agent``) incremental SSE consumption over a real local
  fake HTTP SSE server, field-by-field parity with non-streaming ``Completion``
  (including ``token_ids``, ``logprobs``, ``top_logprobs``, R3 ``routed_experts``,
  and ``finish_reason``), plus R3 fail-closed and safe-fallback guards;
* Task 2.2: ``EnginePool`` and ``TurnSwitch`` pre/post first-delta
  ``emitted_to_client`` fault fence (pre-emit failover/replay succeeds with
  buffer reset; post-emit failure/abort raises ``StreamAbortedAfterEmit`` with
  zero silent replay);
* Task 2.3: ``agentic.proxy.streaming_mode`` (``buffered`` default vs
  ``passthrough``), ``IncrementalDeltaEmitter`` trailing-prefix buffering for
  tool/control markers across templates, Chat / Responses / Messages full-path
  SSE streaming parity with ``buffered``, mid-stream disconnect atomic TITO
  guarantee (no partial ``TurnRecord``), and CompactionRL ``KIND_SUMMARY``
  isolation.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import http.server
import io
import json
import socketserver
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer
from test_records_proxy import (
    SCRIPT,
    SIGNED,
    TOOLS,
    ScriptedModel,
    _compaction_proxy,
    _template,
    assistant,
    call,
    echo,
    engine_for,
    responses_body,
    tool_output,
    user_item,
)

from yeto.rl.adapters.sampler_engines.fake import FAKE_IDENTITY, FakeEngine
from yeto.rl.adapters.sampler_engines.server import ServerConfig, httpx_stream_sse
from yeto.rl.adapters.sampler_engines.vllm_agent import AgentEngine, VllmAgentOptions
from yeto.rl.adapters.sampler_engines.vllm_server import VllmOptions, VllmServerEngine
from yeto.rl.agentic import HarnessConfigError
from yeto.rl.engine import agentic_round as ar
from yeto.rl.engine.engine_pool import EnginePool
from yeto.rl.engine.sampler_engine import (
    FINISH_STOP,
    Completion,
    EngineUnavailable,
    SamplerEngineError,
    SamplingParams,
    StreamAbortedAfterEmit,
    StreamingSamplerEngine,
    supports_streaming,
)
from yeto.rl.engine.turn_switch import TurnSwitch
from yeto.rl.harness.chat_templates import ChatTemplate, TemplateSpec
from yeto.rl.harness.gateway.proxy import RecordsProxy
from yeto.rl.harness.gateway.streaming import (
    DELTA_CONTENT,
    DELTA_REASONING,
    STREAMING_BUFFERED,
    STREAMING_PASSTHROUGH,
    IncrementalDeltaEmitter,
)


@pytest.fixture(scope="module")
def qwen() -> ChatTemplate:
    return _template("qwen3")


@pytest.fixture(scope="module")
def glm() -> ChatTemplate:
    return _template("glm5")


# ------------------------------------------------------------------ Task 2.1: fake HTTP SSE upstream
def _encode_r3(array: np.ndarray) -> str:
    buf = io.BytesIO()
    np.save(buf, array, allow_pickle=False)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class _FakeVllmSseServer:
    """Real local HTTP server speaking both non-streaming JSON and streaming SSE
    for ``POST /v1/completions`` (plus ``/health``, ``/version``, ``/v1/models``,
    ``/resume``, and ``/agent/*``)."""

    def __init__(
        self,
        *,
        tokens: list[int],
        logprobs: list[float],
        texts: list[str],
        top_logprobs: list[dict[str, float]] | None = None,
        routed_experts_b64: str | None = None,
        include_r3_in_stream: bool = True,
        finish_reason: str = "stop",
        drop_after_chunks: int | None = None,
        agent_secret: str = "test-secret",
        moe_layers: int = 2,
        dense_layers: int = 1,
    ) -> None:
        self.tokens = list(tokens)
        self.logprobs = list(logprobs)
        self.texts = list(texts)
        self.top_logprobs = top_logprobs
        self.routed_experts_b64 = routed_experts_b64
        self.include_r3_in_stream = include_r3_in_stream
        self.finish_reason = finish_reason
        self.drop_after_chunks = drop_after_chunks
        self.agent_secret = agent_secret
        self.moe_layers = moe_layers
        self.dense_layers = dense_layers
        self.requests: list[tuple[str, str, Any]] = []
        self._server: _ReusableHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def start(self) -> None:
        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, status: int, payload: Any) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                owner.requests.append(("GET", self.path, None))
                if self.path == "/health":
                    self._send_json(200, {})
                elif self.path == "/version":
                    self._send_json(200, {"version": "0.0.0+mum.14d1ec2336"})
                elif self.path == "/v1/models":
                    self._send_json(200, {"data": [{"id": "yeto-policy", "max_model_len": 32768}]})
                elif self.path == "/agent/state":
                    self._send_json(200, {
                        "engine_id": "e0", "incarnation": "inc-1", "checked": True,
                        "served": {"seq": None, "version": 1, "policy_hash": None},
                        "r3_layers": {"moe_layers": owner.moe_layers, "dense_layers": owner.dense_layers},
                    })
                else:
                    self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length else b""
                body = json.loads(raw.decode("utf-8")) if raw else None
                owner.requests.append(("POST", self.path, body))
                if self.path == "/resume":
                    self._send_json(200, {})
                    return
                if self.path == "/agent/attach":
                    self._send_json(200, {
                        "attached": True, "report": None,
                        "state": {
                            "engine_id": "e0", "incarnation": "inc-1", "checked": True,
                            "served": {"seq": None, "version": int(body["version"]), "policy_hash": None},
                            "r3_layers": {"moe_layers": owner.moe_layers, "dense_layers": owner.dense_layers},
                        },
                    })
                    return
                if self.path != "/v1/completions":
                    self._send_json(404, {"error": "not found"})
                    return
                prompts = body["prompt"]
                prompt_ids = prompts[0] if isinstance(prompts, list) and prompts and isinstance(prompts[0], list) else []
                if not body.get("stream"):
                    lp: dict[str, Any] = {
                        "tokens": [f"token_id:{t}" for t in owner.tokens],
                        "token_logprobs": list(owner.logprobs),
                    }
                    if owner.top_logprobs is not None:
                        lp["top_logprobs"] = list(owner.top_logprobs)
                    choice: dict[str, Any] = {
                        "index": 0,
                        "text": "".join(owner.texts),
                        "finish_reason": owner.finish_reason,
                        "logprobs": lp,
                        "prompt_token_ids": prompt_ids,
                    }
                    if owner.routed_experts_b64 is not None:
                        choice["routed_experts"] = owner.routed_experts_b64
                    self._send_json(200, {"choices": [choice]})
                    return

                # Streaming SSE response (chunked transfer or close-delimited)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                for i, (tid, lpv, txt) in enumerate(zip(owner.tokens, owner.logprobs, owner.texts)):
                    if owner.drop_after_chunks is not None and i >= owner.drop_after_chunks:
                        # Abrupt mid-stream disconnect before finish_reason
                        self.wfile.flush()
                        return
                    is_last = i == len(owner.tokens) - 1
                    chunk_lp: dict[str, Any] = {
                        "tokens": [f"token_id:{tid}"],
                        "token_logprobs": [lpv],
                    }
                    if owner.top_logprobs is not None:
                        chunk_lp["top_logprobs"] = [owner.top_logprobs[i]]
                    choice_chunk: dict[str, Any] = {
                        "index": 0,
                        "text": txt,
                        "logprobs": chunk_lp,
                        "finish_reason": owner.finish_reason if is_last else None,
                    }
                    if is_last:
                        choice_chunk["prompt_token_ids"] = prompt_ids
                        if owner.routed_experts_b64 is not None and owner.include_r3_in_stream:
                            choice_chunk["routed_experts"] = owner.routed_experts_b64
                    frame = f"data: {json.dumps({'choices': [choice_chunk]})}\n\n".encode("utf-8")
                    self.wfile.write(frame)
                    self.wfile.flush()
                # Final usage-only frame (as stream_options={"include_usage": True} produces)
                usage_frame = f"data: {json.dumps({'choices': [], 'usage': {'prompt_tokens': len(prompt_ids), 'completion_tokens': len(owner.tokens)}})}\n\n"
                self.wfile.write(usage_frame.encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self._server = _ReusableHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


class _ReusableHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _vllm_config(tmp_path: Path, port: int) -> ServerConfig:
    (tmp_path / "config.json").write_text(json.dumps({
        "num_hidden_layers": 3, "first_k_dense_replace": 1, "n_routed_experts": 8,
    }))
    return ServerConfig(
        base_dir=tmp_path, card_model="MI355X", device_family="amd",
        engine_version="0.0.0+mum.14d1ec2336", precision="mxfp4", quant_scheme="mxfp4",
        topology="tp8", max_model_len=32768, host="127.0.0.1", port=port, in_place_reload=True,
    )


def test_vllm_server_and_agent_stream_parity_with_non_streaming(tmp_path: Path):
    """Real fake HTTP SSE upstream: ``VllmServerEngine`` and ``AgentEngine``
    ``generate_tokens_stream`` match non-streaming ``generate_tokens`` field for
    field (tokens, logprobs, top_logprobs, R3 routed_experts, finish_reason)."""
    prompt = [10, 20, 30, 40]
    tokens = [101, 102, 103]
    logprobs = [-0.25, -0.5, -0.125]
    texts = ["hel", "lo ", "world"]
    top_lp = [
        {"token_id:101": -0.25, "token_id:10": -1.0},
        {"token_id:102": -0.5, "token_id:11": -1.5},
        {"token_id:103": -0.125, "token_id:12": -2.0},
    ]
    # shape [prompt + completion - 1, dense + moe, top_k] = [6, 3, 2], layer 0 dense all-zero
    raw_r3 = np.zeros((len(prompt) + len(tokens) - 1, 3, 2), dtype=np.uint16)
    raw_r3[:, 1:, :] = np.arange(1, 1 + 6 * 2 * 2, dtype=np.uint16).reshape(6, 2, 2) % 8
    r3_b64 = _encode_r3(raw_r3)

    server = _FakeVllmSseServer(
        tokens=tokens, logprobs=logprobs, texts=texts, top_logprobs=top_lp,
        routed_experts_b64=r3_b64, include_r3_in_stream=True,
    )
    server.start()
    try:
        port = int(server.url.rsplit(":", 1)[1])
        cfg = _vllm_config(tmp_path, port)
        opts = VllmOptions(
            platform="rocm", top_logprobs_num=2, return_routed_experts=True,
            stream_routed_experts=True, moe_layers=2,
        )

        class _DummyProc:
            pid = 99999

            def poll(self) -> int | None:
                return None

            def send_signal(self, sig: int) -> None:
                return

            def kill(self) -> None:
                return

            def wait(self, timeout: float | None = None) -> int:
                return 0

        vllm_eng = VllmServerEngine(
            cfg, opts, spawn=lambda _a, _e: _DummyProc(),
            run=lambda _a: json.dumps([{"gpu": i} for i in range(4)]), http_stream=httpx_stream_sse,
        )
        vllm_eng.start(tmp_path, 1)
        assert isinstance(vllm_eng, StreamingSamplerEngine)
        assert supports_streaming(vllm_eng) is True

        sampling = SamplingParams(max_tokens=16, temperature=1.0, top_p=1.0)
        ref = vllm_eng.generate_tokens([prompt], sampling)[0][0]
        deltas: list[tuple[int, ...]] = []
        streamed = vllm_eng.generate_tokens_stream([prompt], sampling, on_delta=lambda ids: deltas.append(tuple(ids)))[0][0]

        assert deltas == [(101,), (102,), (103,)]
        assert streamed.token_ids == ref.token_ids == tuple(tokens)
        assert streamed.logprobs == ref.logprobs == tuple(logprobs)
        assert streamed.text == ref.text == "hello world"
        assert streamed.finish_reason == ref.finish_reason == FINISH_STOP
        assert streamed.prompt_token_ids == ref.prompt_token_ids == tuple(prompt)
        assert np.array_equal(streamed.top_logprobs_ids, ref.top_logprobs_ids)
        assert np.array_equal(streamed.top_logprobs, ref.top_logprobs)
        assert np.array_equal(streamed.routed_experts, ref.routed_experts)
        assert streamed.routed_experts.shape == (6, 2, 2)

        # Verify request wire fields: stream=True and stream_options={"include_usage": True}
        stream_reqs = [b for m, p, b in server.requests if m == "POST" and p == "/v1/completions" and b.get("stream")]
        assert len(stream_reqs) == 1
        assert stream_reqs[0]["stream"] is True
        assert stream_reqs[0]["stream_options"] == {"include_usage": True}

        # Same parity through vllm-agent (AgentEngine)
        agent_opts = VllmAgentOptions(
            platform="rocm", top_logprobs_num=2, return_routed_experts=True,
            stream_routed_experts=True, agent_url=server.url,
        )
        agent_eng = AgentEngine(cfg, agent_opts, secret="test-secret", http_stream=httpx_stream_sse)
        agent_eng.start(None, 1)
        assert isinstance(agent_eng, StreamingSamplerEngine)
        assert supports_streaming(agent_eng) is True
        agent_deltas: list[tuple[int, ...]] = []
        agent_out = agent_eng.generate_tokens_stream(
            [prompt], sampling, on_delta=lambda ids: agent_deltas.append(tuple(ids)))[0][0]
        assert agent_deltas == [(101,), (102,), (103,)]
        assert agent_out.token_ids == ref.token_ids
        assert agent_out.logprobs == ref.logprobs
        assert np.array_equal(agent_out.top_logprobs_ids, ref.top_logprobs_ids)
        assert np.array_equal(agent_out.routed_experts, ref.routed_experts)
    finally:
        server.stop()


def test_vllm_r3_streaming_guard_and_fail_closed(tmp_path: Path):
    """With R3 on and ``stream_routed_experts=False`` (default for pinned vLLM),
    ``supports_streaming`` is False (gateway falls back to buffered); direct
    streaming without R3 in the final frame fails closed instead of dropping R3."""
    prompt = [10, 20, 30]
    server = _FakeVllmSseServer(
        tokens=[101, 102], logprobs=[-0.1, -0.2], texts=["hi", "!"],
        routed_experts_b64=None, include_r3_in_stream=False,
    )
    server.start()
    try:
        port = int(server.url.rsplit(":", 1)[1])
        cfg = _vllm_config(tmp_path, port)
        opts = VllmAgentOptions(
            platform="rocm", return_routed_experts=True, agent_url=server.url,
        )
        eng = AgentEngine(cfg, opts, secret="test-secret", http_stream=httpx_stream_sse)
        eng.start(None, 1)
        assert supports_streaming(eng) is False  # safe default: do not advertise stream R3
        with pytest.raises(SamplerEngineError, match="routed_experts"):
            eng.generate_tokens_stream([prompt], SamplingParams(max_tokens=8))

        # Aborted / truncated SSE stream fails closed
        server.include_r3_in_stream = False
        server.drop_after_chunks = 1
        no_r3 = AgentEngine(
            cfg, VllmAgentOptions(platform="rocm", return_routed_experts=False, agent_url=server.url),
            secret="test-secret", http_stream=httpx_stream_sse,
        )
        no_r3.start(None, 1)
        assert supports_streaming(no_r3) is True
        seen: list[tuple[int, ...]] = []
        with pytest.raises(SamplerEngineError, match="finish_reason None"):
            no_r3.generate_tokens_stream([prompt], SamplingParams(max_tokens=8), on_delta=lambda d: seen.append(tuple(d)))
        assert seen == [(101,)]
    finally:
        server.stop()


# ------------------------------------------------------------------ Task 2.2: TurnSwitch & EnginePool fault fence
class _PoolStreamEngine:
    """Fake pool member implementing ``StreamingSamplerEngine`` with injectable
    pre-emit and post-emit failures."""

    pool_member = True
    in_place = True

    def __init__(
        self,
        eid: str,
        *,
        tokens: tuple[int, ...] = (11, 12, 13),
        fail_before_delta: bool = False,
        fail_after_first_delta: bool = False,
        fail_healthy: bool = False,
        non_delivery: bool = False,
        wait_event: threading.Event | None = None,
        after_first_event: threading.Event | None = None,
    ) -> None:
        self.eid = eid
        self.tokens = tokens
        self.fail_before_delta = fail_before_delta
        self.fail_after_first_delta = fail_after_first_delta
        self.fail_healthy = fail_healthy
        self.non_delivery = non_delivery
        self.wait_event = wait_event
        self.after_first_event = after_first_event
        self.healthy_flag = True
        self.calls = 0
        self.aborts = 0
        self._version = 1

    @property
    def identity(self):
        return FAKE_IDENTITY

    @property
    def max_model_len(self) -> int:
        return 4096

    def start(self, release_dir: Any, version: int) -> Any:
        from yeto.rl.engine.sampler_engine import RELOAD_RESTART, LoadReport

        self._version = int(version)
        return LoadReport(reload_mode=RELOAD_RESTART, pause_s=0.0)

    def load(self, release_dir: Any, version: int) -> Any:
        from yeto.rl.engine.sampler_engine import RELOAD_IN_PLACE, LoadReport

        self._version = int(version)
        return LoadReport(reload_mode=RELOAD_IN_PLACE, pause_s=0.0)

    def served_version(self) -> int | None:
        return self._version if self.healthy_flag else None

    def check_health(self) -> None:
        if not self.healthy_flag:
            raise EngineUnavailable(f"{self.eid} down", status=0)

    def generate(self, prompts: Sequence[str], sampling: SamplingParams) -> list[list[Completion]]:
        raise NotImplementedError

    def generate_tokens(self, prompts: Sequence[Sequence[int]], sampling: SamplingParams, *,
                        stop_token_ids: Sequence[int] = ()) -> list[list[Completion]]:
        return self.generate_tokens_stream(prompts, sampling, stop_token_ids=stop_token_ids)

    def generate_tokens_stream(
        self,
        prompts: Sequence[Sequence[int]],
        sampling: SamplingParams,
        *,
        stop_token_ids: Sequence[int] = (),
        on_delta: Callable[[Sequence[int]], None] | None = None,
    ) -> list[list[Completion]]:
        self.calls += 1
        if self.fail_before_delta:
            if not self.fail_healthy:
                self.healthy_flag = False
            raise EngineUnavailable(f"{self.eid} pre-emit fail", status=0, non_delivery=self.non_delivery)
        for idx, tid in enumerate(self.tokens):
            if on_delta is not None:
                on_delta((tid,))
            if idx == 0 and self.after_first_event is not None:
                self.after_first_event.set()
            if idx == 0 and self.wait_event is not None:
                self.wait_event.wait(10.0)
            if idx == 0 and self.fail_after_first_delta:
                if not self.fail_healthy:
                    self.healthy_flag = False
                raise EngineUnavailable(f"{self.eid} mid-stream crash", status=0, non_delivery=False)
        return [[Completion(
            token_ids=self.tokens, logprobs=tuple(-0.1 for _ in self.tokens),
            text="", finish_reason=FINISH_STOP, prompt_token_ids=tuple(prompts[0]),
        )]]

    def abort_generations(self) -> None:
        self.aborts += 1
        if self.wait_event is not None:
            self.wait_event.set()

    def score(self, prompt: str, continuation: str) -> list[float]:
        return [-0.1]

    def loaded_expert_matrices(self) -> int | None:
        return None

    def weight_gib_per_card(self) -> float | None:
        return None

    def stop(self) -> None:
        return


def test_engine_pool_pre_emit_failover_vs_post_emit_no_replay():
    """EnginePool migrates seamlessly before the first visible delta (resetting
    buffered state), and refuses silent replay after the first visible delta."""
    # Case 1: failure BEFORE first visible delta (even if a buffered token arrived) -> migrates cleanly
    e1 = _PoolStreamEngine("e1", tokens=(99, 100), fail_after_first_delta=True)
    e2 = _PoolStreamEngine("e2", tokens=(21, 22, 23))
    pool = EnginePool({"e1": e1, "e2": e2}, probe_interval_s=None)
    pool.start(None, 1)

    emitted_flag = False
    resets = 0
    seen: list[int] = []

    def on_delta(chunk: Sequence[int]) -> None:
        nonlocal emitted_flag
        for tid in chunk:
            seen.append(int(tid))
            if tid != 99:  # token 99 represents a held-back marker prefix (not yet emitted to client)
                emitted_flag = True

    def on_reset() -> None:
        nonlocal resets
        resets += 1
        seen.clear()

    routed = pool.generate_tokens_stream_routed(
        [[1, 2]], SamplingParams(max_tokens=8), affinity="t1",
        on_delta=on_delta, emitted=lambda: emitted_flag, on_reset=on_reset,
    )
    assert routed.route.engine_id == "e2"
    assert routed.route.attempts == 2
    assert resets == 1
    assert seen == [21, 22, 23]
    assert e1.calls == 1 and e2.calls == 1

    # Case 2: failure AFTER first visible delta -> StreamAbortedAfterEmit, NEVER replays on e2
    e3 = _PoolStreamEngine("e3", tokens=(31, 32), fail_after_first_delta=True)
    e4 = _PoolStreamEngine("e4", tokens=(41, 42))
    pool2 = EnginePool({"e3": e3, "e4": e4}, probe_interval_s=None)
    pool2.start(None, 1)
    emitted2 = False

    def on_delta2(chunk: Sequence[int]) -> None:
        nonlocal emitted2
        emitted2 = True

    with pytest.raises(StreamAbortedAfterEmit, match="after first delta"):
        pool2.generate_tokens_stream_routed(
            [[1, 2]], SamplingParams(max_tokens=8), affinity="t2",
            on_delta=on_delta2, emitted=lambda: emitted2,
        )
    assert e3.calls == 1
    assert e4.calls == 0  # MUST NOT silently replay on another engine
    assert pool2.engine_states()["e3"]["state"] == "down"


def test_turn_switch_pre_emit_replay_vs_post_emit_abort():
    """TurnSwitch replays an aborted streaming turn if no delta was emitted yet,
    and raises ``StreamAbortedAfterEmit`` without replay if a delta was emitted."""
    # Case 1: aborted BEFORE first visible delta -> replays on v2
    entered = threading.Event()
    release = threading.Event()

    class _PreEmitAbortEngine(_PoolStreamEngine):
        def generate_tokens_stream(self, prompts, sampling, *, stop_token_ids=(), on_delta=None):
            if self.calls == 0:
                self.calls += 1
                entered.set()
                release.wait(10.0)
                raise SamplerEngineError("aborted before first delta")
            return super().generate_tokens_stream(prompts, sampling, stop_token_ids=stop_token_ids, on_delta=on_delta)

        def abort_generations(self):
            self.aborts += 1
            release.set()

    eng1 = _PreEmitAbortEngine("e1", tokens=(51, 52))
    sw1 = TurnSwitch(eng1, wait_s=0.0)
    resets = 0
    out_holder: list[Any] = []

    def run_call() -> None:
        out_holder.append(sw1.generate_tokens_stream(
            [[1, 2]], SamplingParams(max_tokens=8),
            on_delta=lambda _c: None, emitted=lambda: False,
            on_reset=lambda: None,
        ))

    def on_reset() -> None:
        nonlocal resets
        resets += 1

    t1 = threading.Thread(
        target=lambda: out_holder.append(sw1.generate_tokens_stream(
            [[1, 2]], SamplingParams(max_tokens=8),
            on_delta=lambda _c: None, emitted=lambda: False, on_reset=on_reset)),
        daemon=True,
    )
    t1.start()
    assert entered.wait(5.0)
    sw1.switch(lambda: eng1.load(Path("r2"), 2))
    t1.join(5.0)
    assert len(out_holder) == 1
    assert out_holder[0][0][0].weight_version == 2
    assert eng1.calls == 2 and resets == 1 and sw1.resent_total == 1

    # Case 2: aborted AFTER first visible delta -> raises StreamAbortedAfterEmit, NO replay
    first_emitted = threading.Event()
    abort_gate = threading.Event()
    eng2 = _PoolStreamEngine("e2", tokens=(61, 62), wait_event=abort_gate, after_first_event=first_emitted)
    sw2 = TurnSwitch(eng2, wait_s=0.0)
    emitted_flag = False
    err_holder: list[BaseException] = []

    def on_delta_mark(chunk: Sequence[int]) -> None:
        nonlocal emitted_flag
        emitted_flag = True

    def run_post_emit() -> None:
        try:
            sw2.generate_tokens_stream(
                [[1, 2]], SamplingParams(max_tokens=8),
                on_delta=on_delta_mark, emitted=lambda: emitted_flag,
            )
        except BaseException as exc:  # noqa: BLE001
            err_holder.append(exc)

    t2 = threading.Thread(target=run_post_emit, daemon=True)
    t2.start()
    assert first_emitted.wait(5.0)
    sw2.switch(lambda: eng2.load(Path("r2"), 2))
    t2.join(5.0)
    assert len(err_holder) == 1 and isinstance(err_holder[0], StreamAbortedAfterEmit)
    assert eng2.calls == 1  # MUST NOT replay on v2
    assert sw2.resent_total == 0


def test_turn_switch_over_engine_pool_pre_and_post_emit_fence():
    """Combined TurnSwitch + EnginePool: pre-emit switch abort replays on the
    new version, post-emit switch abort raises ``StreamAbortedAfterEmit``
    without replaying on any pool member."""
    # Case 1: pre-emit abort inside EnginePool -> replays on v2
    entered = threading.Event()
    gate = threading.Event()

    class _SlowStartMember(_PoolStreamEngine):
        def generate_tokens_stream(self, prompts, sampling, *, stop_token_ids=(), on_delta=None):
            if self._version == 1:
                self.calls += 1
                entered.set()
                gate.wait(10.0)
                raise EngineUnavailable("aborted on v1", status=0)
            return super().generate_tokens_stream(prompts, sampling, stop_token_ids=stop_token_ids, on_delta=on_delta)

        def abort_generations(self):
            self.aborts += 1
            gate.set()

    m1 = _SlowStartMember("m1", tokens=(71, 72))
    m2 = _PoolStreamEngine("m2", tokens=(73, 74))
    pool = EnginePool({"m1": m1, "m2": m2}, probe_interval_s=None)
    pool.start(None, 1)
    sw = TurnSwitch(pool, wait_s=0.0)
    resets = 0
    results: list[Any] = []

    def reset_cb() -> None:
        nonlocal resets
        resets += 1

    t = threading.Thread(
        target=lambda: results.append(sw.generate_tokens_stream_routed(
            [[1, 2]], SamplingParams(max_tokens=8), affinity="a1",
            on_delta=lambda _c: None, emitted=lambda: False, on_reset=reset_cb)),
        daemon=True,
    )
    t.start()
    assert entered.wait(5.0)
    sw.switch(lambda: pool.load(Path("r2"), 2))
    t.join(5.0)
    assert len(results) == 1
    assert results[0].completions[0][0].weight_version == 2
    assert resets == 1 and sw.resent_total == 1

    # Case 2: post-emit abort inside EnginePool -> StreamAbortedAfterEmit, m4 never touched
    first_emitted = threading.Event()
    gate2 = threading.Event()
    m3 = _PoolStreamEngine("m3", tokens=(81, 82), wait_event=gate2, after_first_event=first_emitted)
    m4 = _PoolStreamEngine("m4", tokens=(83, 84))
    pool2 = EnginePool({"m3": m3, "m4": m4}, probe_interval_s=None)
    pool2.start(None, 1)
    sw2 = TurnSwitch(pool2, wait_s=0.0)
    emitted2 = False
    errs: list[BaseException] = []

    def mark_emitted(_chunk: Sequence[int]) -> None:
        nonlocal emitted2
        emitted2 = True

    def run_post() -> None:
        try:
            sw2.generate_tokens_stream_routed(
                [[1, 2]], SamplingParams(max_tokens=8), affinity="a2",
                on_delta=mark_emitted, emitted=lambda: emitted2)
        except BaseException as exc:  # noqa: BLE001
            errs.append(exc)

    t2 = threading.Thread(target=run_post, daemon=True)
    t2.start()
    assert first_emitted.wait(5.0)
    sw2.switch(lambda: pool2.load(Path("r2"), 2))
    t2.join(5.0)
    assert len(errs) == 1 and isinstance(errs[0], StreamAbortedAfterEmit)
    assert m3.calls == 1 and m4.calls == 0 and sw2.resent_total == 0

    # Case 3: external mark_down AFTER first delta -> StreamAbortedAfterEmit, no failover
    first_emitted3 = threading.Event()
    gate3 = threading.Event()
    m5 = _PoolStreamEngine("m5", tokens=(91, 92), wait_event=gate3, after_first_event=first_emitted3)
    m6 = _PoolStreamEngine("m6", tokens=(93, 94))
    pool3 = EnginePool({"m5": m5, "m6": m6}, probe_interval_s=None)
    pool3.start(None, 1)
    emitted3 = False
    errs3: list[BaseException] = []

    def mark3(_chunk: Sequence[int]) -> None:
        nonlocal emitted3
        emitted3 = True

    def run_down() -> None:
        try:
            pool3.generate_tokens_stream_routed(
                [[1, 2]], SamplingParams(max_tokens=8), affinity="a3",
                on_delta=mark3, emitted=lambda: emitted3)
        except BaseException as exc:  # noqa: BLE001
            errs3.append(exc)

    t3 = threading.Thread(target=run_down, daemon=True)
    t3.start()
    assert first_emitted3.wait(5.0)
    pool3.mark_down("m5", "reclaimed")
    t3.join(5.0)
    gate3.set()
    assert len(errs3) == 1 and isinstance(errs3[0], StreamAbortedAfterEmit)
    assert m5.calls == 1 and m6.calls == 0


# ------------------------------------------------------------------ Task 2.3: IncrementalDeltaEmitter & full proxy SSE
_DS_BAR = chr(0xFF5C)
_DS_EOS_TOK = f"<{_DS_BAR}end▁of▁sentence{_DS_BAR}>"
_DS_TAG = f"{_DS_BAR}DSML{_DS_BAR}"


class _CharTokenizer:
    """Minimal byte-level stand-in tokenizer for deterministic character-by-character
    emitter unit tests."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text == "<|end_of_msg|>":
            return [9001]
        if text == "<|im_end|>":
            return [9002]
        if text == _DS_EOS_TOK:
            return [9003]
        if text == "<|endoftext|>":
            return [9004]
        return [ord(c) for c in text]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        out = []
        for tid in ids:
            if tid == 9001:
                out.append("<|end_of_msg|>")
            elif tid == 9002:
                out.append("<|im_end|>")
            elif tid == 9003:
                out.append(_DS_EOS_TOK)
            elif tid == 9004:
                out.append("<|endoftext|>")
            else:
                out.append(chr(tid))
        return "".join(out)


def test_incremental_delta_emitter_marker_holdback_across_templates():
    """Verify char-by-char holdback never leaks raw control/tool markers and
    emits false-prefix text (like ``<toolbox``) cleanly across Qwen3, Kimi K3.1,
    and DeepSeek-V4.1."""
    from yeto.rl.harness.chat_templates import TEMPLATES

    tok = _CharTokenizer()

    # 1. Qwen3: <think> + content with false-prefix "<toolbox" + real "<tool_call>"
    qwen_tpl = ChatTemplate(TEMPLATES["qwen3"], tok)
    em = IncrementalDeltaEmitter(qwen_tpl)
    raw_qwen = '<think>\nplan step\n</think>\nUse <toolbox now.\n<tool_call>{"name":"ls","arguments":{}}</tool_call>'
    deltas = []
    for tid in tok.encode(raw_qwen):
        deltas.extend(em.feed_tokens([tid]))
    reasoning = "".join(d.text for d in deltas if d.kind == DELTA_REASONING)
    content = "".join(d.text for d in deltas if d.kind == DELTA_CONTENT)
    assert reasoning == "plan step"
    assert content == "Use <toolbox now."
    assert "<tool_call>" not in content and "</think>" not in reasoning and "<think>" not in reasoning

    # 2. Kimi K3.1: opened think -> <|close|>think<|sep|><|open|>response<|sep|>...<|close|>response<|sep|><|open|>call ...
    k3_tpl = ChatTemplate(TEMPLATES["kimi_k31"], tok)
    em_k3 = IncrementalDeltaEmitter(k3_tpl)
    raw_k3 = (
        'thinking hard<|close|>think<|sep|>'
        '<|open|>response<|sep|>Answer here<|close|>response<|sep|>'
        '<|open|>call tool="bash" index="0"<|sep|><|close|>call<|sep|>'
    )
    deltas_k3 = []
    for tid in tok.encode(raw_k3) + [9001]:
        deltas_k3.extend(em_k3.feed_tokens([tid]))
    assert "".join(d.text for d in deltas_k3 if d.kind == DELTA_REASONING) == "thinking hard"
    assert "".join(d.text for d in deltas_k3 if d.kind == DELTA_CONTENT) == "Answer here"
    assert all("<|open|>" not in d.text and "<|close|>" not in d.text for d in deltas_k3)

    # 3. DeepSeek-V4.1: opened think -> </think> + content + DSML tool call
    ds_tpl = ChatTemplate(TEMPLATES["deepseek_v41"], tok)
    em_ds = IncrementalDeltaEmitter(ds_tpl)
    ds_raw = f'ds think</think>Visible reply\n\n<{_DS_TAG} calls><{_DS_TAG} invoke name="sh">\n</{_DS_TAG} invoke>'
    deltas_ds = []
    for tid in tok.encode(ds_raw) + [9003]:
        deltas_ds.extend(em_ds.feed_tokens([tid]))
    assert "".join(d.text for d in deltas_ds if d.kind == DELTA_REASONING) == "ds think"
    assert "".join(d.text for d in deltas_ds if d.kind == DELTA_CONTENT) == "Visible reply"
    assert all("DSML" not in d.text for d in deltas_ds)

    # 4. Template without declared stream_markers opts out safely
    custom_spec = TemplateSpec(name="custom_no_markers", tokenizer="none", parser=lambda t: {"role": "assistant", "content": t},
                               stop_tokens=("<|im_end|>",))
    custom_tpl = ChatTemplate(custom_spec, tok)
    assert IncrementalDeltaEmitter.can_stream(custom_tpl) is False


def _parse_sse_events(raw_text: str) -> list[tuple[str | None, Any]]:
    """Parse raw SSE text into ``[(event_name, parsed_json_or_DONE)]``."""
    events: list[tuple[str | None, Any]] = []
    ev_name: str | None = None
    data_lines: list[str] = []
    for line in raw_text.splitlines():
        if not line:
            if data_lines:
                payload = "\n".join(data_lines)
                events.append((ev_name, "[DONE]" if payload == "[DONE]" else json.loads(payload)))
                data_lines.clear()
            ev_name = None
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            ev_name = line[6:].strip()
        elif line.startswith("data:"):
            val = line[5:]
            if val.startswith(" "):
                val = val[1:]
            data_lines.append(val)
    return events


def _chat_body(messages: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
    chat_tools = [{"type": "function", "function": {k: t[k] for k in ("name", "description", "parameters") if k in t}}
                  for t in TOOLS]
    return {"model": "policy", "messages": messages, "tools": chat_tools, **kw}


def _messages_body(messages: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
    anth_tools = [{"name": t["name"], "description": t.get("description", ""), "input_schema": t["parameters"]}
                  for t in TOOLS]
    return {"model": "policy", "system": "You are a coding agent.", "messages": messages,
            "tools": anth_tools, "max_tokens": SIGNED["max_tokens"], **kw}


def _run_http_sse_turn(proxy: RecordsProxy, entry: str, body: dict[str, Any], tid: str) -> tuple[int, str]:
    path_suffix = {"chat": "chat/completions", "responses": "responses", "messages": "messages"}[entry]

    async def go() -> tuple[int, str]:
        async with TestClient(TestServer(proxy.app())) as client:
            resp = await client.post(f"{proxy.path(tid)}/v1/{path_suffix}", json={**body, "stream": True})
            return resp.status, await resp.text()

    return asyncio.run(go())


@pytest.mark.parametrize("entry", ["chat", "responses", "messages"])
def test_passthrough_matches_buffered_turn_records_token_for_token(qwen, entry: str):
    """Across Chat, Responses, and Anthropic Messages, ``streaming_mode='passthrough'``
    streams incremental deltas and produces byte/token-identical ``TurnRecord``
    (token_ids, loss_mask, logprobs, top_logprobs, routed_experts) to ``buffered``."""
    script_turn = [assistant("thinking step by step", content="Here is the answer.",
                             calls=[call("c1", "ls")])]

    def run_mode(mode: str):
        eng = FakeEngine(
            token_reply=ScriptedModel(qwen, copy.deepcopy(script_turn)),
            routed_experts=(8, 2, 2), top_logprobs_num=2,
        )
        eng.start(None, 3)
        proxy = RecordsProxy(eng, qwen, model="policy", signed_sampling=SIGNED, streaming_mode=mode)
        tid = proxy.open("t1")
        if entry == "chat":
            body = _chat_body([{"role": "user", "content": "list files"}])
        elif entry == "responses":
            body = responses_body([user_item("list files")])
        else:
            body = _messages_body([{"role": "user", "content": "list files"}])
        status, raw = _run_http_sse_turn(proxy, entry, body, tid)
        return status, raw, proxy.records(tid)

    st_buf, raw_buf, rec_buf = run_mode(STREAMING_BUFFERED)
    st_pass, raw_pass, rec_pass = run_mode(STREAMING_PASSTHROUGH)
    assert st_buf == 200 and st_pass == 200

    # Compare TurnRecord fields token-for-token (including R3 and top_logprobs arrays)
    t_buf = rec_buf["sessions"][0]["samples"][0]["turns"][0]
    t_pass = rec_pass["sessions"][0]["samples"][0]["turns"][0]
    for key in ("prompt_added", "completion", "logprobs", "finish_reason", "policy_version", "provenance", "render_diff"):
        assert t_pass[key] == t_buf[key], key
    assert np.array_equal(t_pass["top_ids"], t_buf["top_ids"])
    assert np.array_equal(t_pass["top_logprobs"], t_buf["top_logprobs"])
    assert np.array_equal(t_pass["routed_experts"], t_buf["routed_experts"])
    assert rec_pass["sessions"][0]["samples"][0]["token_ids"] == rec_buf["sessions"][0]["samples"][0]["token_ids"]
    assert rec_pass["sessions"][0]["samples"][0]["loss_mask"] == rec_buf["sessions"][0]["samples"][0]["loss_mask"]

    # Verify passthrough emitted multiple incremental deltas and NEVER leaked raw tool markers
    events = _parse_sse_events(raw_pass)
    assert "<tool_call>" not in raw_pass and "</think>" not in raw_pass
    if entry == "chat":
        chunks = [p for _, p in events if isinstance(p, dict)]
        assert len(chunks) > 3  # incremental deltas + tool_calls + final chunk
        text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        reasoning = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks)
        tool_calls = [tc for c in chunks for tc in (c["choices"][0]["delta"].get("tool_calls") or [])]
        assert text == "Here is the answer."
        assert reasoning == "thinking step by step"
        assert len(tool_calls) == 1 and tool_calls[0]["function"]["name"] == "shell"
        assert events[-1][1] == "[DONE]"
    elif entry == "responses":
        text_deltas = [p["delta"] for name, p in events if name == "response.output_text.delta"]
        reasoning_deltas = [p["delta"] for name, p in events if name == "response.reasoning_text.delta"]
        completed = [p["response"] for name, p in events if name == "response.completed"]
        assert len(text_deltas) >= 2 and "".join(text_deltas) == "Here is the answer."
        assert len(reasoning_deltas) >= 2 and "".join(reasoning_deltas) == "thinking step by step"
        assert len(completed) == 1
        assert any(it["type"] == "function_call" and it["name"] == "shell" for it in completed[0]["output"])
    else:
        text_deltas = [p["delta"]["text"] for name, p in events
                       if name == "content_block_delta" and p["delta"]["type"] == "text_delta"]
        think_deltas = [p["delta"]["thinking"] for name, p in events
                        if name == "content_block_delta" and p["delta"]["type"] == "thinking_delta"]
        tool_starts = [p["content_block"] for name, p in events
                       if name == "content_block_start" and p["content_block"]["type"] == "tool_use"]
        assert len(text_deltas) >= 2 and "".join(text_deltas) == "Here is the answer."
        assert len(think_deltas) >= 2 and "".join(think_deltas) == "thinking step by step"
        assert len(tool_starts) == 1 and tool_starts[0]["name"] == "shell"


def test_passthrough_delivers_first_delta_before_turn_completes(qwen):
    """Verify true incremental delivery: the client receives SSE content deltas
    BEFORE the engine finishes generating the rest of the turn."""
    gate = threading.Event()
    reply_ids = list(ScriptedModel(qwen, [assistant(None, content="Hello streaming world!")])((), 0))

    class _GatedStreamEngine(FakeEngine):
        def generate_tokens_stream(self, prompts, sampling, *, stop_token_ids=(), on_delta=None):
            half = max(1, len(reply_ids) // 2)
            for tid in reply_ids[:half]:
                if on_delta is not None:
                    on_delta((tid,))
            gate.wait(5.0)
            for tid in reply_ids[half:]:
                if on_delta is not None:
                    on_delta((tid,))
            return self.generate_tokens(prompts, sampling, stop_token_ids=stop_token_ids)

    eng = _GatedStreamEngine(token_reply=lambda _p, _i: reply_ids)
    eng.start(None, 3)
    proxy = RecordsProxy(eng, qwen, model="policy", signed_sampling=SIGNED, streaming_mode=STREAMING_PASSTHROUGH)
    tid = proxy.open("t-live")

    async def go() -> tuple[bytes, bytes]:
        async with TestClient(TestServer(proxy.app())) as client:
            async with client.post(
                f"{proxy.path(tid)}/v1/chat/completions",
                json={**_chat_body([{"role": "user", "content": "hi"}]), "stream": True},
            ) as resp:
                assert resp.status == 200
                first_chunk = await asyncio.wait_for(resp.content.readany(), timeout=5.0)
                assert not gate.is_set()  # arrived BEFORE the second half was released!
                gate.set()
                rest = await asyncio.wait_for(resp.content.read(), timeout=5.0)
                return first_chunk, rest

    first_chunk, rest = asyncio.run(go())
    assert b"chat.completion.chunk" in first_chunk
    events = _parse_sse_events((first_chunk + rest).decode("utf-8"))
    assembled = "".join(p["choices"][0]["delta"].get("content", "") for _, p in events if isinstance(p, dict))
    assert assembled == "Hello streaming world!"
    assert len(proxy.records(tid)["sessions"][0]["samples"][0]["turns"]) == 1


@pytest.mark.parametrize("entry", ["chat", "responses", "messages"])
def test_passthrough_mid_stream_failure_writes_error_event_and_no_partial_record(qwen, entry: str):
    """When the engine fails AFTER emitting the first visible delta, the proxy
    emits a protocol SSE error event, closes the stream, and commits ZERO tokens
    to ``RecordingBackend``."""
    reply_ids = list(ScriptedModel(qwen, [assistant("thinking aloud", content="partial output before crash")])((), 0))
    cut = max(2, len(reply_ids) - 3)

    class _CrashingStreamEngine(FakeEngine):
        def generate_tokens_stream(self, prompts, sampling, *, stop_token_ids=(), on_delta=None):
            for tid in reply_ids[:cut]:
                if on_delta is not None:
                    on_delta((tid,))
            raise StreamAbortedAfterEmit("upstream engine crashed mid-stream")

    eng = _CrashingStreamEngine(token_reply=lambda _p, _i: reply_ids)
    eng.start(None, 3)
    proxy = RecordsProxy(eng, qwen, model="policy", signed_sampling=SIGNED, streaming_mode=STREAMING_PASSTHROUGH)
    tid = proxy.open("t-crash")
    body = (_chat_body([{"role": "user", "content": "go"}]) if entry == "chat"
            else responses_body([user_item("go")]) if entry == "responses"
            else _messages_body([{"role": "user", "content": "go"}]))
    status, raw = _run_http_sse_turn(proxy, entry, body, tid)
    assert status == 200  # SSE headers already sent with the first delta
    events = _parse_sse_events(raw)
    if entry == "messages":
        assert any(name == "error" and p.get("type") == "error" for name, p in events)
    else:
        assert any(isinstance(p, dict) and "error" in p and p["error"]["code"] == 502 for _, p in events)
    # Atomic TITO: NO partial turn or tokens recorded!
    rec = proxy.records(tid)
    samples = [seg for s in rec["sessions"] for seg in s["samples"]]
    assert all(seg["token_ids"] == [] and seg["turns"] == [] for seg in samples)


def test_compaction_summary_turn_never_streams_to_client_in_passthrough_mode(glm):
    """In ``passthrough`` mode, a CompactionRL ``KIND_SUMMARY`` turn stays
    buffered (only keep-alive comments if slow) and never leaks summary text;
    the subsequent ``KIND_ACTION`` turn streams normally and records match
    ``buffered`` token-for-token."""
    def run_compaction(mode: str):
        proxy, eng = _compaction_proxy(glm)
        proxy.streaming_mode = mode
        proxy.keepalive_s = 0.04
        orig_gen = eng.generate_tokens
        stream_calls = 0
        non_stream_calls = 0

        def wrapped_gen(prompts, sampling, *, stop_token_ids=()):
            nonlocal non_stream_calls
            non_stream_calls += 1
            if mode == STREAMING_PASSTHROUGH:
                # Slow down the KIND_SUMMARY turn so keep-alive fires while summary runs
                time.sleep(0.09)
            return orig_gen(prompts, sampling, stop_token_ids=stop_token_ids)

        def wrapped_stream(prompts, sampling, *, stop_token_ids=(), on_delta=None):
            nonlocal stream_calls
            stream_calls += 1
            out = orig_gen(prompts, sampling, stop_token_ids=stop_token_ids)
            if on_delta is not None and out and out[0]:
                for tid in out[0][0].token_ids:
                    on_delta((tid,))
            return out

        eng.generate_tokens = wrapped_gen
        eng.generate_tokens_stream = wrapped_stream
        tid = proxy.open("t-comp")
        items: list[dict[str, Any]] = [user_item("inspect the directory")]
        raws: list[str] = []
        for step in range(3):
            st, raw = _run_http_sse_turn(proxy, "responses", responses_body(items), tid)
            assert st == 200
            raws.append(raw)
            ev = _parse_sse_events(raw)
            output = next(p["response"]["output"] for n, p in ev if n == "response.completed")
            items = items + echo(output)
            calls = [it for it in output if it["type"] == "function_call"]
            if calls:
                items.extend(tool_output(c["call_id"], f"result {step}") for c in calls)
        return raws, proxy.records(tid), stream_calls, non_stream_calls

    raws_buf, rec_buf, s_buf, ns_buf = run_compaction(STREAMING_BUFFERED)
    raws_pass, rec_pass, s_pass, ns_pass = run_compaction(STREAMING_PASSTHROUGH)

    assert s_buf == 0 and ns_buf == 4
    # 3 KIND_ACTION turns streamed; 1 KIND_SUMMARY turn stayed non-streaming!
    assert s_pass == 3 and ns_pass == 1
    # Compaction happened on the 3rd request: keep-alive emitted, ZERO summary content leaked
    assert ": keep-alive\n\n" in raws_pass[2]
    assert "<summary>" not in raws_pass[2]
    assert "1. listed files" not in raws_pass[2]
    assert "The file says hello." in raws_pass[2]
    assert rec_pass["counters"]["compactions"] == 1
    assert rec_pass["sessions"][0]["samples"][0]["token_ids"] == rec_buf["sessions"][0]["samples"][0]["token_ids"]
    assert rec_pass["sessions"][0]["samples"][1]["token_ids"] == rec_buf["sessions"][0]["samples"][1]["token_ids"]
    assert rec_pass["sessions"][0]["samples"][0]["loss_mask"] == rec_buf["sessions"][0]["samples"][0]["loss_mask"]
    assert rec_pass["sessions"][0]["samples"][1]["loss_mask"] == rec_buf["sessions"][0]["samples"][1]["loss_mask"]


def test_streaming_mode_config_validation(qwen):
    """``agentic.proxy.streaming_mode`` defaults to ``buffered``, accepts
    ``passthrough``, and rejects invalid values."""
    assert ar._streaming_mode_setting({}) == STREAMING_BUFFERED
    assert ar._streaming_mode_setting({"streaming_mode": None}) == STREAMING_BUFFERED
    assert ar._streaming_mode_setting({"streaming_mode": "buffered"}) == STREAMING_BUFFERED
    assert ar._streaming_mode_setting({"streaming_mode": "passthrough"}) == STREAMING_PASSTHROUGH
    with pytest.raises(HarnessConfigError, match="streaming_mode"):
        ar._streaming_mode_setting({"streaming_mode": "invalid"})

    eng = engine_for(ScriptedModel(qwen, SCRIPT))
    with pytest.raises(ValueError, match="streaming_mode"):
        RecordsProxy(eng, qwen, model="policy", signed_sampling=SIGNED, streaming_mode="invalid")
