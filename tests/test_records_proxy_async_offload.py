"""Gateway async CPU offloading and executor isolation tests.

Covers:
* token-for-token parity between inline execution and bounded ``render_executor``
  offloading (Chat, Responses, sidecar, CompactionRL);
* event-loop responsiveness under artificial 250 ms slow template renders
  (event-loop scheduling jitter stays in milliseconds, SSE keep-alive heartbeats
  and concurrent probes are not starved);
* physical isolation between ``engine_executor`` and ``render_executor`` (a
  saturated ``engine_executor`` never blocks ``render_executor`` work);
* large JSON body (> ``OFFLOAD_JSON_BYTES``) and ``_records_dumps`` offloading;
* ``agentic.proxy.render_workers`` configuration parsing and clean shutdown in
  ``agentic_round.round_factory``.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import json
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer
from test_records_proxy import (
    SCRIPT,
    SIGNED,
    ScriptedModel,
    _compaction_proxy,
    _template,
    assistant,
    call,
    engine_for,
    responses_body,
    run_codex,
    user_item,
)

from yeto.rl.adapters.sampler_engines.fake import FakeEngine
from yeto.rl.agentic import HarnessConfigError
from yeto.rl.engine import agentic_round as ar
from yeto.rl.engine.buffer_payload import GroupWriter
from yeto.rl.engine.resume import CheckpointStore
from yeto.rl.engine.sample_buffer import FileSampleBuffer
from yeto.rl.engine.sampler_engine import Provenance, SamplingParams
from yeto.rl.harness.chat_templates import ChatTemplate
from yeto.rl.harness.gateway.proxy import OFFLOAD_JSON_BYTES, RecordsProxy


@pytest.fixture(scope="module")
def qwen() -> ChatTemplate:
    return _template("qwen3")


@pytest.fixture(scope="module")
def glm() -> ChatTemplate:
    return _template("glm5")


class _TrackingExecutor(concurrent.futures.ThreadPoolExecutor):
    """ThreadPoolExecutor that records submitted function names and worker threads."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.submitted: list[str] = []
        self.worker_threads: set[str] = set()
        self._track_lock = threading.Lock()

    def submit(self, fn: Any, /, *args: Any, **kwargs: Any) -> concurrent.futures.Future:
        name = getattr(fn, "__name__", type(fn).__name__)
        with self._track_lock:
            self.submitted.append(name)

        def wrapped(*a: Any, **kw: Any) -> Any:
            with self._track_lock:
                self.worker_threads.add(threading.current_thread().name)
            return fn(*a, **kw)

        return super().submit(wrapped, *args, **kwargs)


def test_render_executor_output_is_token_for_token_identical_to_inline(qwen, glm):
    """Responses loop, sidecar call, and CompactionRL produce identical tokens, masks,
    logprobs, and counters with ``render_executor`` vs inline execution."""
    def run_responses(use_executor: bool):
        executor = _TrackingExecutor(max_workers=2, thread_name_prefix="records-cpu") if use_executor else None
        try:
            engine = engine_for(ScriptedModel(qwen, copy.deepcopy(SCRIPT)))
            proxy = RecordsProxy(engine, qwen, model="policy", signed_sampling=SIGNED, max_chains=1,
                                 render_executor=executor)
            outputs = run_codex(proxy, "t1")
            sidecar_engine = engine_for(ScriptedModel(qwen, [assistant("aux", content="sidecar ok")]))
            proxy.backend.engine = sidecar_engine
            sidecar_out = asyncio.run(proxy.backend.sidecar(
                "t1", [{"role": "user", "content": "summarize"}], SIGNED))
            stripped = [[{k: v for k, v in item.items() if k != "id"} for item in o["output"]] for o in outputs]
            if executor is not None:
                assert any(name.startswith("records-cpu") for name in executor.worker_threads)
            return stripped, proxy.records("t1"), [p for p, *_ in engine.token_requests], sidecar_out["choices"][0]["message"]
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

    assert run_responses(True) == run_responses(False)

    def run_compaction(use_executor: bool):
        executor = _TrackingExecutor(max_workers=2, thread_name_prefix="records-cpu") if use_executor else None
        try:
            proxy, engine = _compaction_proxy(glm)
            proxy.render_executor = executor
            proxy.backend.render_executor = executor
            outputs = run_codex(proxy, "t")
            if executor is not None:
                assert any(name.startswith("records-cpu") for name in executor.worker_threads)
            stripped = [[{k: v for k, v in item.items() if k != "id"} for item in o["output"]] for o in outputs]
            return stripped, proxy.records("t"), [p for p, *_ in engine.token_requests]
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

    ref_compact = run_compaction(False)
    offload_compact = run_compaction(True)
    assert offload_compact == ref_compact
    assert offload_compact[1]["counters"]["compactions"] == 1


def test_slow_250ms_template_render_does_not_block_event_loop_or_keepalives(qwen):
    """With 4 concurrent 250 ms slow renders on ``render_executor``, the aiohttp event
    loop stays responsive (millisecond jitter), SSE keep-alive comments emit during the
    render, concurrent probes answer promptly, and the 4 renders execute in parallel."""
    render_delay_s = 0.25
    render_threads: list[str] = []
    threads_lock = threading.Lock()
    orig_render = qwen.render

    slow_template = copy.copy(qwen)

    def slow_render(*args: Any, **kwargs: Any) -> str:
        with threads_lock:
            render_threads.append(threading.current_thread().name)
        time.sleep(render_delay_s)
        return orig_render(*args, **kwargs)

    slow_template.render = slow_render  # type: ignore[method-assign]

    n_concurrent = 4
    replies = [assistant("thinking", content=f"answer-{i}") for i in range(n_concurrent)]
    reply_lock = threading.Lock()

    class _ThreadSafeModel:
        def __call__(self, prompt: tuple[int, ...], index: int) -> list[int]:
            with reply_lock:
                msg = replies.pop(0)
            from test_records_proxy import model_text, turn_end

            ids = qwen.encode(model_text(qwen, msg))
            return ids + [qwen.encode(turn_end(qwen, msg))[0]]

    engine = engine_for(_ThreadSafeModel())
    render_exec = concurrent.futures.ThreadPoolExecutor(max_workers=n_concurrent, thread_name_prefix="records-cpu")
    engine_exec = concurrent.futures.ThreadPoolExecutor(max_workers=n_concurrent, thread_name_prefix="records-engine")
    proxy = RecordsProxy(engine, slow_template, model="policy", signed_sampling=SIGNED,
                         engine_executor=engine_exec, render_executor=render_exec)
    # Enable short SSE keep-alive interval so keep-alives must fire while the 250 ms render runs.
    proxy.keepalive_s = 0.05

    tids = [proxy.open(f"slow-{i}") for i in range(n_concurrent)]

    async def scenario() -> tuple[float, float, list[bytes], list[tuple[int, float]]]:
        async with TestClient(TestServer(proxy.app())) as client:
            loop_jitters: list[float] = []
            stop_probe = asyncio.Event()

            async def loop_latency_probe() -> None:
                while not stop_probe.is_set():
                    t0 = time.monotonic()
                    await asyncio.sleep(0.01)
                    loop_jitters.append(time.monotonic() - t0 - 0.01)

            async def send_stream(tid: str, idx: int) -> bytes:
                body = {"model": "policy", "stream": True,
                        "messages": [{"role": "user", "content": f"hello {idx}"}]}
                resp = await client.post(f"{proxy.path(tid)}/v1/chat/completions", json=body)
                assert resp.status == 200
                return await resp.read()

            async def concurrent_http_probe() -> tuple[int, float]:
                await asyncio.sleep(0.04)  # wait until slow renders are active in worker threads
                t0 = time.monotonic()
                resp = await client.post("/t/nonexistent/badtoken/v1/chat/completions", json={})
                elapsed = time.monotonic() - t0
                return resp.status, elapsed

            probe_task = asyncio.create_task(loop_latency_probe())
            t_start = time.monotonic()
            stream_tasks = [asyncio.create_task(send_stream(tid, i)) for i, tid in enumerate(tids)]
            http_probes = [asyncio.create_task(concurrent_http_probe()) for _ in range(3)]
            stream_bodies = await asyncio.gather(*stream_tasks)
            probe_results = await asyncio.gather(*http_probes)
            total_s = time.monotonic() - t_start
            stop_probe.set()
            await probe_task
            return total_s, max(loop_jitters) if loop_jitters else 0.0, list(stream_bodies), list(probe_results)

    try:
        total_s, max_jitter_s, stream_bodies, probe_results = asyncio.run(scenario())
    finally:
        render_exec.shutdown(wait=True)
        engine_exec.shutdown(wait=True)

    # 1. Event-loop scheduling jitter stays well below one 250 ms render (millisecond scale).
    assert max_jitter_s < 0.08, f"event loop stalled for {max_jitter_s * 1000:.1f} ms"
    # 2. Keep-alive heartbeats were emitted while the 250 ms renders ran.
    assert all(b": keep-alive\n\n" in body for body in stream_bodies)
    assert all(b"data: [DONE]\n\n" in body for body in stream_bodies)
    # 3. Concurrent HTTP probes answered immediately while renders were running.
    assert all(status == 403 and elapsed < 0.12 for status, elapsed in probe_results), probe_results
    # 4. All 4 renders ran on records-cpu workers in parallel (far faster than 4 * 0.25s = 1.0s serial).
    assert len(render_threads) == n_concurrent
    assert all(name.startswith("records-cpu") for name in render_threads), render_threads
    assert total_s < 0.85, f"4 parallel 250 ms renders took {total_s:.3f}s (expected parallel execution)"


def test_saturated_engine_executor_never_starves_render_executor(qwen):
    """When every thread in ``engine_executor`` is blocked waiting on a stalled engine,
    ``render_executor`` stays completely available for large JSON decoding, template
    rendering/parsing, and ``/records`` serialization."""
    engine_gate = threading.Event()
    entered_count = 0
    entered_lock = threading.Lock()
    both_blocked = threading.Event()
    engine_threads: list[str] = []

    class _BlockingEngine(FakeEngine):
        def generate_tokens(self, prompts, sampling, *, stop_token_ids=()):
            nonlocal entered_count
            with entered_lock:
                engine_threads.append(threading.current_thread().name)
                entered_count += 1
                if entered_count >= 2:
                    both_blocked.set()
            assert engine_gate.wait(timeout=10)
            return super().generate_tokens(prompts, sampling, stop_token_ids=stop_token_ids)

    script = [assistant("r0", content="ok0"), assistant("r1", content="ok1")]
    engine = _BlockingEngine(token_reply=ScriptedModel(qwen, script))
    engine.start(None, 1)

    engine_exec = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="records-engine")
    render_exec = _TrackingExecutor(max_workers=2, thread_name_prefix="records-cpu")
    proxy = RecordsProxy(engine, qwen, model="policy", signed_sampling=SIGNED,
                         engine_executor=engine_exec, render_executor=render_exec)
    tid0 = proxy.open("blk-0")
    tid1 = proxy.open("blk-1")
    tid_ctrl = proxy.open("ctrl-0")

    async def scenario() -> tuple[int, dict[str, Any], float]:
        async with TestClient(TestServer(proxy.app(control=True))) as client:
            # Saturate both engine_executor workers.
            body = {"model": "policy", "messages": [{"role": "user", "content": "wait"}]}
            t0 = asyncio.create_task(client.post(f"{proxy.path(tid0)}/v1/chat/completions", json=body))
            t1 = asyncio.create_task(client.post(f"{proxy.path(tid1)}/v1/chat/completions", json=body))
            await asyncio.to_thread(both_blocked.wait, 5.0)
            assert both_blocked.is_set(), "engine_executor threads did not saturate"

            # While engine_executor is 100% blocked, exercise render_executor via:
            # (a) large (> 256 KiB) JSON body decode + validation refusal (400), and
            # (b) /records JSON serialization on render_executor.
            start = time.monotonic()
            large_invalid = json.dumps(["not-a-dict", "x" * (OFFLOAD_JSON_BYTES + 16384)]).encode("utf-8")
            bad_resp = await client.post(
                f"{proxy.path(tid_ctrl)}/v1/chat/completions",
                data=large_invalid,
                headers={"Content-Type": "application/json"},
            )
            rec_resp = await client.get(f"{proxy.path(tid_ctrl)}/records")
            rec_json = await rec_resp.json()
            elapsed = time.monotonic() - start

            # Release engine_executor and finish the two blocked calls cleanly.
            engine_gate.set()
            r0, r1 = await asyncio.gather(t0, t1)
            assert r0.status == 200 and r1.status == 200
            return bad_resp.status, rec_json, elapsed

    try:
        bad_status, rec_json, elapsed = asyncio.run(scenario())
    finally:
        engine_gate.set()
        engine_exec.shutdown(wait=True)
        render_exec.shutdown(wait=True)

    assert bad_status == 400
    assert rec_json["trajectory_id"] == "ctrl-0"
    assert elapsed < 0.5, f"render_executor calls stalled for {elapsed:.3f}s while engine_executor was full"
    assert all(name.startswith("records-engine") for name in engine_threads)
    assert any(name.startswith("records-cpu") for name in render_exec.worker_threads)
    assert "_decode_json_bytes" in render_exec.submitted
    assert "_records_dumps" in render_exec.submitted


def test_json_body_threshold_and_records_dumps_r3_offload(qwen):
    """Bodies <= OFFLOAD_JSON_BYTES decode inline; bodies > OFFLOAD_JSON_BYTES and
    control ``/records`` (with numpy R3 arrays) offload to ``render_executor``."""
    engine = engine_for(ScriptedModel(qwen, [assistant("ok", content="hi"), assistant("ok2", content="hi2")]),
                        max_model_len=1_000_000)
    render_exec = _TrackingExecutor(max_workers=2, thread_name_prefix="records-cpu")
    proxy = RecordsProxy(engine, qwen, model="policy", signed_sampling=SIGNED, render_executor=render_exec)
    tid = proxy.open("traj-json")

    async def scenario() -> dict[str, Any]:
        async with TestClient(TestServer(proxy.app(control=True))) as client:
            # Small payload -> stays inline (no _decode_json_bytes submission).
            small = {"model": "policy", "messages": [{"role": "user", "content": "small"}]}
            r_small = await client.post(f"{proxy.path(tid)}/v1/chat/completions", json=small)
            assert r_small.status == 200
            assert "_decode_json_bytes" not in render_exec.submitted

            # Large payload (> 256 KiB) -> offloaded to render_executor.
            large_text = "x" * (OFFLOAD_JSON_BYTES + 4096)
            large = {"model": "policy", "messages": [{"role": "user", "content": large_text}]}
            tid2 = proxy.open("traj-large")
            r_large = await client.post(f"{proxy.path(tid2)}/v1/chat/completions", json=large)
            assert r_large.status == 200
            assert "_decode_json_bytes" in render_exec.submitted

            # Attach a synthetic numpy R3 array to verify _records_dumps offloads cleanly.
            session = next(iter(proxy.backend.sessions.values()))
            session.segments[0].turns[-1].routed_experts = np.arange(12, dtype=np.uint16).reshape(3, 2, 2)
            rec = await client.get(f"{proxy.path(tid)}/records")
            assert rec.status == 200
            assert "_records_dumps" in render_exec.submitted
            return await rec.json()

    try:
        records = asyncio.run(scenario())
    finally:
        render_exec.shutdown(wait=True)

    r3 = records["sessions"][0]["samples"][0]["turns"][-1]["routed_experts"]
    assert r3 == [[[0, 1], [2, 3]], [[4, 5], [6, 7]], [[8, 9], [10, 11]]]


def test_round_factory_render_workers_config_and_shutdown(tmp_path, monkeypatch):
    """``agentic.proxy.render_workers`` configures the isolated ``records-cpu`` pool,
    survives session_host proxy_listen override, defaults cleanly, rejects bad values,
    and shuts down on ``AgenticRound.close()``."""
    from yeto.rl.harness import chat_templates, harbor
    from yeto.rl.harness.gateway import proxy as proxy_mod
    from yeto.rl.harness.gateway import recorder as recorder_mod

    seen: dict[str, Any] = {}

    class _ProxyStub:
        def __init__(self, engine, *a, **kw):
            seen["proxy_kw"] = kw

    monkeypatch.setattr(proxy_mod, "RecordsProxy", _ProxyStub)
    monkeypatch.setattr(recorder_mod, "ProxyTokenRecorder", lambda proxy, **kw: object())
    monkeypatch.setattr(chat_templates.ChatTemplate, "load", classmethod(lambda cls, name, **kw: object()))
    monkeypatch.setattr(harbor, "HarborHarness", lambda *a, **k: object())
    monkeypatch.setattr(harbor.HarborSettings, "from_env",
                        classmethod(lambda cls: harbor.HarborSettings(tasks_dir=Path("tasks"))))
    monkeypatch.setenv("YETO_TEST_AGENT_SECRET", "s" * 32)

    engine = FakeEngine()
    engine.start(None, 0)
    sampling = SamplingParams(max_tokens=8, n=2)

    def base_spec(*, with_host: bool, proxy_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
        agentic: dict[str, Any] = {
            "template": "chatml", "turn_max_tokens": 64, "max_in_flight": 3,
            "max_response_len": 128, "weight_switch": "drain",
        }
        if proxy_cfg is not None:
            agentic["proxy"] = proxy_cfg
        spec: dict[str, Any] = {"sampling": {"n": 2}, "base_dir": "/models/b",
                                "engine": {"adapter": "fake", "kwargs": {}}, "agentic": agentic}
        if with_host:
            spec["session_host"] = {
                "host": "setup", "docker_host": "unix:///var/run/docker.sock",
                "proxy_listen": "192.0.2.1:18080", "tokenizer": "/srv/tokenizer",
                "engines": {"static": [{"id": "e0", "vllm": "http://127.0.0.1:31000",
                                        "agent": "http://127.0.0.1:32000"}],
                            "agent_secret": {"env": "YETO_TEST_AGENT_SECRET"}},
            }
        return spec

    def build_and_close(spec: dict[str, Any]) -> tuple[dict[str, Any], list[Any]]:
        seen.clear()
        make = ar.round_factory(spec, engine, {})
        rnd = make(engine, GroupWriter(FileSampleBuffer(CheckpointStore(tmp_path), batch_size=1), "s"),
                   prompts=lambda r: [], sampling=sampling, emit=lambda n, **f: None,
                   provenance=Provenance.of(engine.identity, sampler_id="s", sampling=sampling))
        executors = list(rnd.loop.executors)
        rnd.close()
        return dict(seen["proxy_kw"]), executors

    # 1. Session host default: both engine_executor and render_executor created & shut down.
    kw, executors = build_and_close(base_spec(with_host=True))
    eng_ex = kw["engine_executor"]
    ren_ex = kw["render_executor"]
    assert eng_ex is not ren_ex
    assert eng_ex._max_workers == 3 + 4
    assert ren_ex._max_workers == ar.default_render_workers()
    assert eng_ex in executors and ren_ex in executors
    assert eng_ex._shutdown and ren_ex._shutdown

    # 2. Session host with explicit render_workers (must not be clobbered by proxy_listen).
    kw, executors = build_and_close(base_spec(with_host=True, proxy_cfg={"render_workers": 3}))
    assert kw["render_executor"]._max_workers == 3
    assert kw["render_executor"] in executors and kw["render_executor"]._shutdown

    # 3. Session host with render_workers=0 disables render_executor.
    kw, executors = build_and_close(base_spec(with_host=True, proxy_cfg={"render_workers": 0}))
    assert "render_executor" not in kw and "engine_executor" in kw

    # 4. Plain sampler with render_workers omitted: unchanged inline mode.
    kw, executors = build_and_close(base_spec(with_host=False))
    assert "render_executor" not in kw and "engine_executor" not in kw and executors == []

    # 5. Plain sampler with explicit render_workers=2: enabled & shut down on close.
    kw, executors = build_and_close(base_spec(with_host=False, proxy_cfg={"host": "127.0.0.1", "port": 0, "render_workers": 2}))
    assert kw["render_executor"]._max_workers == 2
    assert kw["render_executor"] in executors and kw["render_executor"]._shutdown
    assert "engine_executor" not in kw

    # 6. Invalid render_workers values rejected fail-closed.
    for bad in (-1, True, False, "4", 2.5):
        with pytest.raises(HarnessConfigError, match="agentic.proxy.render_workers"):
            ar.round_factory(base_spec(with_host=False, proxy_cfg={"render_workers": bad}), engine, {})
