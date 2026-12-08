"""The records proxy's Anthropic Messages entry (``/v1/messages``, Claude Code) on CPU.

The model is the scripted Qwen3 :class:`FakeEngine` of ``test_records_proxy``:
each reply is the template's own rendering of a scripted assistant message.
Checked here: Anthropic tool definitions render as the Chat entry's
functions; a Claude Code-like loop records the same stream as the Chat entry;
the non-streamed reply and the event stream (text, a tool call, an error after
the keep-alive headers, pings) follow the Messages API; errors answer the
Anthropic error body; the Harbor claude-code environment.
"""

from __future__ import annotations

import asyncio
import copy
import json
import threading
from typing import Any

import pytest
from test_records_proxy import SIGNED, ScriptedModel, _template, assistant, call, engine_for

from yeto.rl.agentic import AgentTask, HarnessConfigError
from yeto.rl.engine.sampler_engine import SamplerEngineError
from yeto.rl.harness.chat_templates import ChatTemplate
from yeto.rl.harness.gateway.proxy import RecordsProxy, chat_tools
from yeto.rl.harness.gateway.translate import UnsupportedShape, chat_to_messages, messages_to_messages

SCHEMA = {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}
ANTHROPIC_TOOLS = [{"name": "shell", "description": "run a command", "input_schema": SCHEMA,
                    "cache_control": {"type": "ephemeral"}}]
CHAT_TOOLS = [{"type": "function", "function": {"name": "shell", "description": "run a command", "parameters": SCHEMA}}]
SYSTEM = "You are a coding agent."
SCRIPT = [assistant("look first", calls=[call("x", "ls")]),
          assistant("now read", calls=[call("x", "cat a.txt")]),
          assistant("done", content="The file says hello.")]
TEXT_REPLY = assistant("", content="Hello there.")


@pytest.fixture(scope="module")
def qwen() -> ChatTemplate:
    return _template("qwen3")


def proxy_for(template: ChatTemplate, replies: list[dict[str, Any]], **kw: Any) -> tuple[RecordsProxy, Any]:
    engine = engine_for(ScriptedModel(template, copy.deepcopy(replies)))
    return RecordsProxy(engine, template, model="policy", signed_sampling=SIGNED, **kw), engine


def messages_body(history: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
    """What Claude Code sends: system blocks, Anthropic tools, the signed max_tokens."""
    return {"model": "policy", "max_tokens": SIGNED["max_tokens"], "tools": ANTHROPIC_TOOLS,
            "system": [{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
            "messages": copy.deepcopy(history), **kw}


def tool_results(reply: dict[str, Any], turn: int) -> dict[str, Any] | None:
    """Claude Code's next user turn: one tool_result block per tool_use."""
    blocks = [{"type": "tool_result", "tool_use_id": b["id"], "content": [{"type": "text", "text": f"result {turn}"}]}
              for b in reply["content"] if b["type"] == "tool_use"]
    return {"role": "user", "content": blocks} if blocks else None


def chat_loop(proxy: RecordsProxy, tid: str) -> None:
    """The same conversation over the Chat entry (pi-like echo)."""
    history = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "read a.txt"}]
    for turn in range(len(SCRIPT)):
        body = {"model": "policy", "max_tokens": SIGNED["max_tokens"], "tools": CHAT_TOOLS,
                "messages": copy.deepcopy(history)}
        reply = asyncio.run(proxy.handle("chat", body, trajectory_id=tid))["choices"][0]["message"]
        history.append({k: v for k, v in reply.items() if k in ("role", "content", "reasoning_content", "tool_calls")})
        history += [{"role": "tool", "tool_call_id": c["id"], "content": f"result {turn}"}
                    for c in reply.get("tool_calls") or ()]


def sample_of(proxy: RecordsProxy, tid: str) -> dict[str, Any]:
    records = proxy.records(tid)
    assert records["gateway"]["chains_total"] == 1 and records["gateway"]["invalidated"] is None
    (session,) = records["sessions"]
    (sample,) = session["samples"]
    return sample


def stream_of(sample: dict[str, Any]) -> tuple[list[int], list[int], list[float]]:
    return list(sample["token_ids"]), list(sample["loss_mask"]), list(sample["logprobs"])


def sse_events(text: str) -> list[dict[str, Any]]:
    """Every SSE event of a Messages stream; each is named after its payload's type."""
    events = []
    for chunk in text.split("\n\n"):
        if not chunk:
            continue
        name, data = chunk.split("\n")
        assert name.startswith("event: ") and data.startswith("data: "), chunk
        event = json.loads(data[len("data: "):])
        assert event["type"] == name[len("event: "):]
        events.append(event)
    return events


def accumulate(events: list[dict[str, Any]]) -> dict[str, Any]:
    """The message a Messages SDK builds from the events."""
    message: dict[str, Any] = {}
    partial: dict[int, str] = {}
    for event in events:
        kind = event["type"]
        if kind == "message_start":
            message = copy.deepcopy(event["message"])
        elif kind == "content_block_start":
            assert event["index"] == len(message["content"])
            message["content"].append(copy.deepcopy(event["content_block"]))
        elif kind == "content_block_delta":
            block, delta = message["content"][event["index"]], event["delta"]
            if delta["type"] == "text_delta":
                block["text"] += delta["text"]
            elif delta["type"] == "thinking_delta":
                block["thinking"] += delta["thinking"]
            elif delta["type"] == "signature_delta":
                block["signature"] = delta["signature"]
            else:
                assert delta["type"] == "input_json_delta"
                partial[event["index"]] = partial.get(event["index"], "") + delta["partial_json"]
        elif kind == "content_block_stop":
            if event["index"] in partial:
                message["content"][event["index"]]["input"] = json.loads(partial.pop(event["index"]))
        elif kind == "message_delta":
            message.update(event["delta"])
            message["usage"].update(event["usage"])
    return message


async def post(client: Any, proxy: RecordsProxy, tid: str, body: dict[str, Any], **kw: Any) -> Any:
    # Claude Code posts to /v1/messages?beta=true: the route ignores the query
    return await client.post(f"{proxy.path(tid)}/v1/messages?beta=true", json=body, **kw)


def serve(proxy: RecordsProxy, go: Any) -> Any:
    from aiohttp.test_utils import TestClient, TestServer

    async def run() -> Any:
        async with TestClient(TestServer(proxy.app())) as client:
            return await go(client)

    return asyncio.run(run())


# ---------------------------------------------------------------------- tools and records
def test_anthropic_tools_render_as_the_chat_entrys_functions(qwen):
    body = messages_body([{"role": "user", "content": [{"type": "text", "text": "read a.txt"}]}])
    tools = chat_tools("messages", body)
    assert tools == CHAT_TOOLS
    assert chat_tools("messages", {"tools": [{**ANTHROPIC_TOOLS[0], "type": "custom", "strict": True}]}) == CHAT_TOOLS
    chat = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "read a.txt"}],
            "tools": CHAT_TOOLS}
    assert messages_to_messages(body) == chat_to_messages(chat)
    assert (qwen.render(messages_to_messages(body), tools=tools, add_generation_prompt=True)
            == qwen.render(chat_to_messages(chat), tools=chat_tools("chat", chat), add_generation_prompt=True))


def test_typed_tools_tool_search_and_schemaless_tools_are_refused():
    with pytest.raises(UnsupportedShape, match="Input tag 'advisor_20260301' found using 'type'"):
        chat_tools("messages", {"tools": [*ANTHROPIC_TOOLS, {"type": "advisor_20260301", "name": "advisor"}]})
    with pytest.raises(UnsupportedShape, match="Input tag 'web_search_20250305'"):
        chat_tools("messages", {"tools": [{"type": "web_search_20250305", "name": "web_search"}]})
    with pytest.raises(UnsupportedShape, match="defer_loading"):
        chat_tools("messages", {"tools": [{**ANTHROPIC_TOOLS[0], "defer_loading": True}]})
    with pytest.raises(UnsupportedShape, match="input_schema"):
        chat_tools("messages", {"tools": [{"name": "shell"}]})
    with pytest.raises(UnsupportedShape, match='messages.1: Unexpected role "system"'):
        messages_to_messages({"messages": [{"role": "user", "content": "hi"},
                                           {"role": "system", "content": "a reminder"}]})


def test_a_claude_code_loop_over_streamed_messages_records_what_the_chat_entry_records(qwen):
    """Three streamed turns (two tool calls, a final answer), each reply echoed
    back as Claude Code does (thinking with its signature, tool_use input
    objects, tool_result blocks): one chain, the same token stream as the Chat
    entry, and the streamed message equals the non-streamed reply."""
    proxy, engine = proxy_for(qwen, SCRIPT, max_chains=1)
    tid = proxy.open("cc")

    async def go(client: Any) -> list[dict[str, Any]]:
        history: list[dict[str, Any]] = [{"role": "user", "content": [{"type": "text", "text": "read a.txt"}]}]
        replies = []
        for turn in range(len(SCRIPT)):
            reply = await post(client, proxy, tid, messages_body(history, stream=True))
            assert reply.status == 200 and reply.headers["Content-Type"].startswith("text/event-stream")
            message = accumulate(sse_events(await reply.text()))
            replies.append(message)
            history.append({"role": "assistant", "content": message["content"]})
            results = tool_results(message, turn)
            if results is not None:
                history.append(results)
        return replies

    replies = serve(proxy, go)
    assert [[b["type"] for b in r["content"]] for r in replies] == [["thinking", "tool_use"]] * 2 + [["thinking", "text"]]
    assert [r["stop_reason"] for r in replies] == ["tool_use", "tool_use", "end_turn"]
    assert [b["input"] for r in replies[:2] for b in r["content"] if b["type"] == "tool_use"] == \
        [{"cmd": "ls"}, {"cmd": "cat a.txt"}]
    assert replies[-1]["content"][-1]["text"] == "The file says hello."

    reference, _ = proxy_for(qwen, SCRIPT, max_chains=1)
    reference.open("chat")
    chat_loop(reference, "chat")
    assert stream_of(sample_of(proxy, tid)) == stream_of(sample_of(reference, "chat"))
    assert len(engine.token_requests) == len(SCRIPT)


def test_the_non_streamed_reply_is_a_messages_api_message(qwen):
    proxy, _ = proxy_for(qwen, SCRIPT[:1])
    tid = proxy.open("t")

    async def go(client: Any) -> tuple[int, dict[str, Any]]:
        reply = await post(client, proxy, tid, messages_body([{"role": "user", "content": "read a.txt"}]))
        return reply.status, await reply.json()

    status, message = serve(proxy, go)
    assert status == 200
    assert message["id"].startswith("msg_") and message["type"] == "message" and message["role"] == "assistant"
    assert message["model"] == "policy" and message["stop_reason"] == "tool_use" and message["stop_sequence"] is None
    thinking, tool_use = message["content"]
    assert thinking["type"] == "thinking" and thinking["thinking"] == "look first" and thinking["signature"]
    assert tool_use["type"] == "tool_use" and tool_use["name"] == "shell" and tool_use["input"] == {"cmd": "ls"}
    usage = message["usage"]
    assert usage["input_tokens"] > 0 and usage["output_tokens"] > 0
    assert usage["cache_creation_input_tokens"] == usage["cache_read_input_tokens"] == 0


# ---------------------------------------------------------------------- event streams
def _stream(qwen: ChatTemplate, reply: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The events of one streamed call and the non-streamed reply of the same call."""
    proxy, _ = proxy_for(qwen, [reply])
    tid = proxy.open("t")
    history = [{"role": "user", "content": "read a.txt"}]

    async def go(client: Any) -> list[dict[str, Any]]:
        response = await post(client, proxy, tid, messages_body(history, stream=True))
        assert response.status == 200
        return sse_events(await response.text())

    events = serve(proxy, go)
    other, _ = proxy_for(qwen, [reply])
    return events, asyncio.run(other.handle("messages", messages_body(history), trajectory_id="t"))


def test_a_streamed_text_reply_is_the_messages_event_sequence(qwen):
    events, whole = _stream(qwen, TEXT_REPLY)
    assert [e["type"] for e in events] == ["message_start", "content_block_start", "content_block_delta",
                                           "content_block_stop", "message_delta", "message_stop"]
    start = events[0]["message"]
    assert start["id"].startswith("msg_") and start["type"] == "message" and start["role"] == "assistant"
    assert start["model"] == "policy" and start["content"] == []
    assert start["stop_reason"] is None and start["stop_sequence"] is None
    assert start["usage"] == {**whole["usage"], "output_tokens": 0}
    assert events[1] == {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}
    assert events[2] == {"type": "content_block_delta", "index": 0,
                         "delta": {"type": "text_delta", "text": "Hello there."}}
    assert events[3] == {"type": "content_block_stop", "index": 0}
    assert events[4] == {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                         "usage": {"output_tokens": whole["usage"]["output_tokens"]}}
    assert events[5] == {"type": "message_stop"}
    assert {**accumulate(events), "id": whole["id"]} == whole


def test_a_streamed_tool_call_is_the_messages_event_sequence(qwen):
    events, whole = _stream(qwen, SCRIPT[0])
    assert [e["type"] for e in events] == [
        "message_start",
        "content_block_start", "content_block_delta", "content_block_delta", "content_block_stop",  # thinking
        "content_block_start", "content_block_delta", "content_block_stop",  # tool_use
        "message_delta", "message_stop"]
    thinking, tool_use = whole["content"]
    assert events[1] == {"type": "content_block_start", "index": 0,
                         "content_block": {"type": "thinking", "thinking": "", "signature": ""}}
    assert events[2]["delta"] == {"type": "thinking_delta", "thinking": "look first"}
    assert events[3]["delta"] == {"type": "signature_delta", "signature": thinking["signature"]}
    assert events[4] == {"type": "content_block_stop", "index": 0}
    assert events[5] == {"type": "content_block_start", "index": 1, "content_block": {
        "type": "tool_use", "id": tool_use["id"], "name": "shell", "input": {}}}
    assert events[6]["index"] == 1 and events[6]["delta"]["type"] == "input_json_delta"
    assert json.loads(events[6]["delta"]["partial_json"]) == {"cmd": "ls"}  # the whole input, one delta
    assert events[7] == {"type": "content_block_stop", "index": 1}
    assert events[8] == {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                         "usage": {"output_tokens": whole["usage"]["output_tokens"]}}
    assert events[9] == {"type": "message_stop"}
    assert {**accumulate(events), "id": whole["id"]} == whole


def test_a_long_streamed_call_pings_then_streams_its_reply(qwen):
    proxy, engine = proxy_for(qwen, [TEXT_REPLY])
    proxy.ping_s = 0.05  # without compaction too: a Messages stream always keeps alive
    assert proxy.keepalive_s is None
    tid = proxy.open("slow")
    gate = threading.Event()
    real = engine.generate_tokens

    def slow(*args: Any, **kwargs: Any) -> Any:
        gate.wait(10)
        return real(*args, **kwargs)

    engine.generate_tokens = slow

    async def go(client: Any) -> tuple[int, str]:
        call_ = asyncio.ensure_future(post(client, proxy, tid, messages_body([{"role": "user", "content": "hi"}],
                                                                            stream=True)))
        await asyncio.sleep(0.3)
        gate.set()
        reply = await call_
        return reply.status, await reply.text()

    status, text = serve(proxy, go)
    events = sse_events(text)
    pings = [e for e in events if e["type"] == "ping"]
    assert status == 200 and len(pings) >= 2 and all(e == {"type": "ping"} for e in pings)
    assert [e["type"] for e in events[len(pings):]] == ["message_start", "content_block_start", "content_block_delta",
                                                        "content_block_stop", "message_delta", "message_stop"]
    assert accumulate(events[len(pings):])["content"] == [{"type": "text", "text": "Hello there."}]


def test_an_error_after_the_stream_started_is_an_error_event(qwen):
    """The engine fails after the 200: pings, then one error event (Anthropic
    error body), no message events; nothing is recorded and the trajectory stays valid."""
    proxy, engine = proxy_for(qwen, [TEXT_REPLY])
    proxy.ping_s = 0.05
    tid = proxy.open("slow")
    gate = threading.Event()

    def failing(*args: Any, **kwargs: Any) -> Any:
        gate.wait(10)
        raise SamplerEngineError("HTTP 0: ReadTimeout")

    engine.generate_tokens = failing

    async def go(client: Any) -> tuple[int, str]:
        call_ = asyncio.ensure_future(post(client, proxy, tid, messages_body([{"role": "user", "content": "hi"}],
                                                                            stream=True)))
        await asyncio.sleep(0.2)
        gate.set()
        reply = await call_
        return reply.status, await reply.text()

    status, text = serve(proxy, go)
    events = sse_events(text)
    assert status == 200
    assert [e["type"] for e in events[:-1]] == ["ping"] * (len(events) - 1) and len(events) >= 2
    assert events[-1] == {"type": "error", "error": {"type": "api_error", "message": "HTTP 0: ReadTimeout"}}
    assert proxy.gateway.snapshot(tid)["invalidated"] is None
    assert not [t for session in proxy.records(tid)["sessions"] for sample in session["samples"]
                for t in sample["token_ids"]]


# ---------------------------------------------------------------------- errors
def test_errors_answer_their_status_with_the_anthropic_error_body(qwen):
    proxy, engine = proxy_for(qwen, [TEXT_REPLY])
    tid = proxy.open("t")
    user = {"role": "user", "content": "hi"}
    real = engine.generate_tokens
    failures = [SamplerEngineError("HTTP 0: ReadTimeout")]

    def flaky(*args: Any, **kwargs: Any) -> Any:
        if failures:
            raise failures.pop()
        return real(*args, **kwargs)

    engine.generate_tokens = flaky

    async def go(client: Any) -> list[tuple[int, dict[str, Any]]]:
        out = []
        for body in (messages_body([user, {"role": "system", "content": "a reminder"}], stream=True),
                     messages_body([user], tools=[*ANTHROPIC_TOOLS, {"type": "advisor_20260301", "name": "advisor"}]),
                     messages_body([user], temperature=0.2),
                     messages_body([user], stop_sequences=["\n\nHuman:"])):
            reply = await post(client, proxy, tid, body)
            out.append((reply.status, await reply.json()))
        wrong = await client.post(f"/t/{tid}/{'x' * 43}/v1/messages", json=messages_body([user]))
        out.append((wrong.status, await wrong.json()))
        for _ in range(2):  # the engine fails once (502, retryable), then the resend is served
            reply = await post(client, proxy, tid, messages_body([user]))
            out.append((reply.status, await reply.json()))
        tokens = await client.post(f"{proxy.path(tid)}/v1/messages/count_tokens", json=messages_body([user]))
        out.append((tokens.status, {}))
        return out

    (system, advisor, override, stop, forbidden, failed, served, count_tokens) = serve(proxy, go)
    for (status, body), kind in ((system, "invalid_request_error"), (advisor, "invalid_request_error"),
                                 (override, "invalid_request_error"), (stop, "invalid_request_error"),
                                 (forbidden, "permission_error"), (failed, "api_error")):
        assert set(body) == {"type", "error"} and body["type"] == "error" and body["error"]["type"] == kind, body
    assert system[0] == 400 and 'Unexpected role "system"' in system[1]["error"]["message"]
    assert advisor[0] == 400 and "Input tag 'advisor_20260301'" in advisor[1]["error"]["message"]
    assert override[0] == 400 and "temperature" in override[1]["error"]["message"]
    assert stop[0] == 400 and "stop_sequences" in stop[1]["error"]["message"]
    assert forbidden[0] == 403 and failed[0] == 502
    assert served[0] == 200 and served[1]["content"] == [{"type": "text", "text": "Hello there."}]
    assert count_tokens[0] == 404  # not served: Claude Code estimates
    assert proxy.gateway.snapshot(tid)["invalidated"] is None


# ---------------------------------------------------------------------- Harbor claude-code
def test_claude_code_agent_env_points_at_the_messages_route():
    from yeto.rl.harness.harbor.trial import agent_env

    env = agent_env("claude-code", "http://relay.example/k/s3cret/t/traj-1/tok/v1/", max_tokens=1024)
    assert env == {"ANTHROPIC_BASE_URL": "http://relay.example/k/s3cret/t/traj-1/tok", "ANTHROPIC_API_KEY": "dummy",
                   "CLAUDE_CODE_GATEWAY_HINT_HEADERS": "1", "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
                   "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1", "CLAUDE_STREAM_IDLE_TIMEOUT_MS": "1800000",
                   "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "1024"}
    assert "CLAUDE_CODE_MAX_OUTPUT_TOKENS" not in agent_env("claude-code", "http://r/v1")
    assert "CLAUDE_CODE_GATEWAY_HINT_HEADERS" not in agent_env("codex", "http://r/v1")
    with pytest.raises(HarnessConfigError, match="/v1"):
        agent_env("claude-code", "http://r/t/x/tok")


def test_build_trial_config_for_claude_code(tmp_path):
    pytest.importorskip("harbor.models.trial.config", exc_type=ImportError)  # Harbor needs Python >= 3.12
    from yeto.rl.harness.harbor.trial import HarborSettings, build_trial_config

    (tmp_path / "tasks" / "hello").mkdir(parents=True)
    settings = HarborSettings(tasks_dir=tmp_path / "tasks", trials_dir=tmp_path / "trials", turn_max_tokens=2048)
    task = AgentTask(task_id="hello", agent="claude-code", provider="docker", model_name="policy")
    config = build_trial_config(task, "http://relay/t/traj-1/tok/v1", settings)
    assert config.agent.name == "claude-code"
    assert config.agent.model_name == "policy"  # Harbor sends it as ANTHROPIC_MODEL; the gateway fixes the model
    assert config.agent.env["ANTHROPIC_BASE_URL"] == "http://relay/t/traj-1/tok"
    assert config.agent.env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "2048"
    assert config.agent.env["CLAUDE_CODE_GATEWAY_HINT_HEADERS"] == "1"
    assert config.agent.env["CLAUDE_CODE_ATTRIBUTION_HEADER"] == "0"
