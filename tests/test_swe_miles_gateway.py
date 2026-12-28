"""Yeto SWE proxy to buffer replay with the real tokenizer and session hooks."""

import asyncio
import json
import os

import numpy as np
import pytest

from yeto.rl.adapters.sampler_engines.fake import FakeEngine
from yeto.rl.agentic import AgentTask, AgentTrajectory, Outcome, TrialVerdict
from yeto.rl.agentic.admission import HarnessMetrics
from yeto.rl.agentic.finish import finish_sample
from yeto.rl.engine.agentic_round import agentic_samples
from yeto.rl.engine.buffer_payload import check_trials, decode_group, encode_group
from yeto.rl.engine.engine_sampler import PromptItem
from yeto.rl.harness.chat_templates import ChatTemplate
from yeto.rl.harness.gateway import miles_tree as mt


@pytest.fixture(scope="module")
def template():
    tokenizer = os.environ.get("DSV41_TEST_TOKENIZER")
    if os.getenv("MILES_IMAGE_TEST") != "1" or not tokenizer:
        pytest.skip("set MILES_IMAGE_TEST=1 and DSV41_TEST_TOKENIZER inside the pinned Miles image")
    return ChatTemplate.load("deepseek_v41", tokenizer_path=tokenizer)


@pytest.mark.parametrize("entry", ["responses", "messages"])
def test_yeto_native_multicompaction(template, entry):
    completions = []

    def reply(prompt, index):
        base = [{"role": "user", "content": "synthetic"}]
        msg = {
            "role": "assistant",
            "reasoning_content": "thinking",
            "content": f"next action {len(completions)}",
        }
        before = template.render(base, add_generation_prompt=True)
        after = template.render(base + [msg], add_generation_prompt=False)
        answer = after[len(before) :].split(template.spec.stop_tokens[0])[0]
        ids = template.encode(answer) + [template.stop_token_ids[0]]
        completions.append(ids)
        return ids

    engine = FakeEngine(max_model_len=262144, routed_experts=(16, 3, 2), token_reply=reply)
    engine.start(None, 0)
    proxy = mt.MilesTreeProxy(
        engine,
        template,
        model="model",
        signed_sampling={"max_tokens": 65536, "top_p": 1.0, "temperature": 1.0},
        clamp_request_tokens=True,
    )
    recorder = mt.MilesTreeRecorder(proxy)
    tid = "native-trial"
    proxy.open(tid)
    recorder._open.add(tid)
    tools = (
        [dict(type="function", name="run", parameters={"type": "object"})]
        if entry == "responses"
        else [dict(name="run", input_schema={"type": "object"})]
    )

    async def ask(history, summary=False):
        tag = None
        body = {"model": "model", "tools": tools}
        if entry == "responses":
            body.update(input=history, store=False, parallel_tool_calls=False)
            if summary:
                body.update(
                    tools=[], client_metadata={"x-codex-turn-metadata": '{"request_kind":"compaction"}'}
                )
        else:
            body.update(messages=history)
            tag = "compaction" if summary else None
        response = await proxy.handle(entry, body, trajectory_id=tid, call_class=tag)
        if entry == "responses":
            return history + response["output"]
        return history + [dict(role="assistant", content=response["content"])]

    def user(text):
        return dict(role="user", content=text)

    async def run():
        first = await ask([user("task")])
        await ask(first + [user("retry")])
        await ask(first + [user("retry")])
        await ask(first + [user("summarize")], summary=True)
        for i in range(4):
            current = await ask([user(f"compacted task {i}")])
            await ask(current + [user("summarize")], summary=True)
        await ask([user("final context")])
        assert proxy.records(tid)["native_summary_nodes"] == [3, 5, 7, 9, 11]
        task = AgentTask(
            task_id="test",
            agent="codex" if entry == "responses" else "claude-code",
            provider="docker",
            trajectory_id=tid,
        )
        trajectory = AgentTrajectory(
            task=task,
            outcome=Outcome.OK,
            reward=1.0,
            reason="verified",
            verdict=TrialVerdict(rewards={"reward": 1.0}),
        )
        return await finish_sample(
            trajectory, recorder, tid, HarnessMetrics(), segmented=True, max_response_len=262144
        )

    finished = asyncio.run(run())
    assert finished.trajectory.outcome == Outcome.OK, finished.trajectory.reason
    rows = agentic_samples(
        PromptItem("prompt", "task"),
        finished,
        version=0,
        provenance={},
        group_index=0,
        index=0,
        max_model_len=262144,
    )
    rows = decode_group(encode_group(rows, codec="raw"))
    assert not proxy.trials and not proxy.backend.sessions
    assert check_trials(rows) == [list(range(7))]
    meta = [row["metadata"]["compaction"] for row in rows]
    from yeto.rl.engine.timeline import compaction_stats

    stats = compaction_stats(rows)
    assert stats["compacted_trials"] == 1 and stats["compactions"] == 5
    assert stats["trainable_tokens"] == sum(map(len, completions)) - len(completions[1])
    assert [m["node_id"] for m in meta] == [2, 3, 5, 7, 9, 11, 12]
    assert [n for m in meta for n in m["native_summary_nodes"]] == [3, 5, 7, 9, 11]
    assert [m["path_node_ids"] for m in meta[:2]] == [[0, 2], [0, 3]]
    kept = [t for i, ids in enumerate(completions) if i != 1 for t in ids]
    trained = [
        t
        for row in rows
        for t, mask in zip(row["tokens"][-len(row["loss_mask"]) :], row["loss_mask"])
        if mask
    ]
    assert trained == kept
    for row in rows:
        assert len(row["rollout_routed_experts"]) == len(row["tokens"]) - 1
    span = len(rows[0]["tokens"]) - len(rows[0]["loss_mask"]) + len(completions[0]) - 1
    np.testing.assert_array_equal(
        rows[0]["rollout_routed_experts"][:span], rows[1]["rollout_routed_experts"][:span]
    )


@pytest.mark.parametrize("entry", ["messages", "responses"])
def test_long_tool_result_then_native_summary(template, entry):
    from yeto.rl.agentic.tokens import join_turns

    calls = []

    def reply(prompt, i):
        msg = dict(role="assistant", reasoning_content="synthetic", content="")
        if not calls:
            msg["tool_calls"] = [
                dict(id="sample", type="function", function=dict(name="run", arguments='{"index":1}'))
            ]
        else:
            msg["content"] = "summary of observation" if len(calls) == 1 else "done"
        base = [dict(role="user", content="synthetic")]
        before = template.render(base, add_generation_prompt=True)
        after = template.render(base + [msg], add_generation_prompt=False)
        ids = template.encode(after[len(before) :].split(template.spec.stop_tokens[0])[0]) + [
            template.stop_token_ids[0]
        ]
        calls.append((prompt, ids))
        return ids

    engine = FakeEngine(max_model_len=262144, routed_experts=(16, 3, 2), token_reply=reply)
    engine.start(None, 0)
    proxy = mt.MilesTreeProxy(
        engine, template, model="model", signed_sampling={"max_tokens": 65536}, clamp_request_tokens=True
    )
    recorder = mt.MilesTreeRecorder(proxy)
    tid = "long-tool"
    proxy.open(tid)
    recorder._open.add(tid)
    response_api = entry == "responses"
    tools = (
        [dict(type="function", name="run", parameters={"type": "object"})]
        if response_api
        else [dict(name="run", input_schema={"type": "object"})]
    )
    key = "input" if response_api else "messages"
    req = {key: [dict(role="user", content="task")], "tools": tools, "model": "model"}
    if response_api:
        req.update(store=False, parallel_tool_calls=False)

    async def replay():
        answer = await proxy.handle(entry, req, trajectory_id=tid)
        obs = " code" * 261500
        summary = dict(req)
        if response_api:
            (tool,) = [a for a in answer["output"] if a["type"] == "function_call"]
            summary.update(
                input=req[key]
                + answer["output"]
                + [
                    dict(type="function_call_output", call_id=tool["call_id"], output=obs),
                    dict(type="message", role="user", content="please summarize"),
                ],
                tools=[],
                client_metadata={"x-codex-turn-metadata": '{"request_kind":"compaction"}'},
            )
        else:
            (tool,) = [a for a in answer["content"] if a["type"] == "tool_use"]
            summary.update(
                messages=req[key]
                + [
                    dict(role="assistant", content=answer["content"]),
                    dict(
                        role="user", content=[dict(type="tool_result", tool_use_id=tool["id"], content=obs)]
                    ),
                ]
            )
        await proxy.handle(
            entry, summary, trajectory_id=tid, call_class=None if response_api else "compaction"
        )
        req[key] = [dict(role="user", content="task and summary of observation")]
        await proxy.handle(entry, req, trajectory_id=tid)
        return await recorder.close_segments(tid)

    first, last = asyncio.run(replay())
    assert first.path_node_ids == (0, 1) and first.native_summary_nodes == (1,)
    assert last.path_node_ids == (2,) and len(calls) == 3
    stream = join_turns(first.turns, max_response_len=262144)
    assert not stream.truncated and 261500 <= len(stream.response_ids) < 262144
    assert stream.prompt_ids + stream.response_ids == tuple(calls[1][0]) + tuple(calls[1][1])
    assert len(stream.routed_experts) == len(stream.prompt_ids) + len(stream.response_ids) - 1
    assert [t for t, m in zip(stream.response_ids, stream.response_mask) if m] == calls[0][1] + calls[1][1]


def test_codex_custom_tool_round_trip_and_incomplete_response():
    pytest.importorskip("starlette")
    from yeto.rl.harness.gateway.miles_wire import client_reply, codex_request

    user = {"role": "user", "content": "Edit one file"}
    args = json.dumps({"input": "synthetic edit"})
    body = dict(input=[user], store=False, tools=[dict(type="custom", name="apply_patch")])
    _, tools, custom = codex_request(body)
    assert custom == {"apply_patch"} and tools[0]["function"]["name"] == "apply_patch"
    choice = dict(
        message=dict(
            role="assistant",
            content="",
            reasoning_content="edit",
            tool_calls=[dict(type="function", id="a", function=dict(name="apply_patch", arguments=args))],
        ),
        finish_reason="tool_calls",
    )
    response = client_reply("responses", dict(id="resp_test", choices=[choice]), "model", custom, True)
    assert b"response.custom_tool_call_input.delta" in response.sse
    assert b"response.completed" in response.sse
    assert response["output"][-1]["type"] == "custom_tool_call"
    assert response["output"][-1]["input"] == "synthetic edit"
    reasoning = response["output"][0]
    assert reasoning["encrypted_content"].startswith("miles_rc_v1:")
    body["input"] += [
        {k: v for k, v in reasoning.items() if k != "summary"},
        response["output"][-1],
        dict(type="custom_tool_call_output", call_id="a", output="ok"),
    ]
    messages, _, _ = codex_request(body)
    assert messages[1] == choice["message"] and messages[-1]["role"] == "tool"
    truncated = dict(
        choices=[dict(message={"role": "assistant", "content": "partial"}, finish_reason="length")]
    )
    output = client_reply("responses", truncated, "model", custom, True)
    assert output["status"] == "incomplete" and output["incomplete_details"]["reason"] == "max_output_tokens"
    assert b"response.incomplete" in output.sse and b"response.completed" not in output.sse


@pytest.mark.parametrize("entry", ["messages", "responses"])
def test_miles_truncated_branch_and_retry(template, entry):
    from types import SimpleNamespace

    from miles.rollout.session.v2.session_state import _render_token_ids

    from yeto.rl.agentic.tokens import join_turns

    calls = []
    partial = template.encode("work</think>partial answer")
    final = template.encode("ok</think>done") + list(template.stop_token_ids)

    def reply(prompt, index):
        calls.append(tuple(prompt))
        return final if len(calls) > 1 else partial

    engine = FakeEngine(max_model_len=262144, routed_experts=(16, 3, 2), token_reply=reply)
    engine.start(None, 0)
    proxy = mt.MilesTreeProxy(
        engine, template, model="model", signed_sampling={"max_tokens": 65536}, clamp_request_tokens=True
    )
    tid = "cut"
    proxy.open(tid)
    recorder = mt.MilesTreeRecorder(proxy)
    recorder._open.add(tid)
    key = "input" if entry == "responses" else "messages"
    size = "max_output_tokens" if entry == "responses" else "max_tokens"
    req = dict(model="model", stream=True, **{key: [dict(role="user", content="start")], size: len(partial)})
    if entry == "responses":
        req.update(store=False, parallel_tool_calls=False)

    async def replay():
        first = await proxy.handle(entry, req, trajectory_id=tid)
        if entry == "responses":
            assert first["status"] == "incomplete" and b"response.incomplete" in first.sse
            history = req[key] + first["output"]
        else:
            assert first["stop_reason"] == "max_tokens" and b"max_tokens" in first.sse
            history = req[key] + [dict(role="assistant", content=first["content"])]
        tree = proxy.trials[tid].tree
        parent = tree.nodes[0]
        assert parent.truncated
        tito = proxy.backend.miles_tito
        prefix = list(calls[0]) + partial
        ref = SimpleNamespace(
            path_messages=parent.path_messages,
            completion_span=parent.completion_span,
            truncated=True,
            token_ids=prefix,
        )
        for suffix in ("continue", "try a different ending"):
            followup = dict(role="user", content=suffix)
            req.update({key: history + [followup], size: 128})
            await proxy.handle(entry, req, trajectory_id=tid)
            assert tree.nodes[-1].parent is parent
            want = _render_token_ids(
                ref,
                parent.path_messages() + [followup],
                template_args=tito.chat_template_kwargs,
                tito_tokenizer=tito,
                allow_truncated_continuation=True,
            )
            assert list(calls[-1]) == want
            assert len(want) > len(prefix) and want[: len(prefix)] == prefix
        return await recorder.close_segments(tid)

    leaves = asyncio.run(replay())
    assert [part.path_node_ids for part in leaves] == [(0, 1), (0, 2)]
    trained = []
    for leaf in leaves:
        row = join_turns(leaf.turns, max_response_len=262144)
        assert len(row.routed_experts) == len(row.prompt_ids) + len(row.response_ids) - 1
        trained.extend(t for t, m in zip(row.response_ids, row.response_mask) if m)
    assert trained == partial + final + final


def test_miles_output_parser_and_truncated_reasoning(template):
    from types import SimpleNamespace

    from miles.rollout.session.v2.session_state import _render_token_ids
    from miles.utils.chat_template_utils.deepseek import encode_plain_text

    from yeto.rl.harness.gateway.miles_wire import parse_output

    engine = FakeEngine(max_model_len=262144)
    engine.start(None, 0)
    proxy = mt.MilesTreeProxy(engine, template, model="model", signed_sampling={"max_tokens": 65536})
    tito = proxy.backend.miles_tito
    data = encode_plain_text(tito.tokenizer, "literal </think> marker") + template.encode("</think>body")
    msg = parse_output(tito, SimpleNamespace(token_ids=data, finish_reason="stop"), [])
    assert msg["reasoning_content"] == "literal </think> marker" and msg["content"] == "body"
    user = dict(role="user", content="start")
    ids = tito.apply_chat_template([user], tokenize=True, add_generation_prompt=True)
    for text in ("unfinished", 'done</think>\n\n<\uff5cDSML\uff5c calls>\n<\uff5cDSML\uff5c invoke name="run">'):
        cut = template.encode(text)
        response = dict(role="assistant", content="partial")
        history = [user, response]
        messages = [*history, dict(role="user", content="continue")]
        parent = SimpleNamespace(
            path_messages=lambda: history,
            completion_span=(len(ids), len(ids) + len(cut)),
            truncated=True,
            token_ids=ids + cut,
        )
        expected = _render_token_ids(
            parent,
            messages,
            template_args=tito.chat_template_kwargs,
            tito_tokenizer=tito,
            allow_truncated_continuation=True,
        )
        segment = SimpleNamespace(
            n_context=2, turns=[SimpleNamespace(completion=cut)], last_finish="length", token_ids=ids + cut
        )
        prompt = proxy.backend._tito_prompt(segment, messages, [])
        assert prompt.stop and ids + cut + list(prompt.stop) + list(prompt.tail) == expected


@pytest.mark.parametrize("entry", ["responses", "messages"])
def test_buffered_sse_over_http(template, entry):
    from aiohttp.test_utils import TestClient, TestServer

    ids = template.encode("plan</think>partial")
    engine = FakeEngine(max_model_len=262144, token_reply=lambda prompt, i: ids)
    engine.start(None, 0)
    proxy = mt.MilesTreeProxy(
        engine, template, model="model", signed_sampling={"max_tokens": 65536}, clamp_request_tokens=True
    )
    tid = proxy.open("http-cut")
    key, size = ("input", "max_output_tokens") if entry == "responses" else ("messages", "max_tokens")
    request = dict(model="model", stream=True, **{key: [dict(role="user", content="start")], size: len(ids)})
    if entry == "responses":
        request.update(store=False, parallel_tool_calls=False)

    async def run():
        async with TestClient(TestServer(proxy.app())) as client:
            async with client.post(proxy.path(tid) + "/v1/" + entry, json=request) as response:
                assert response.status == 200 and response.content_type == "text/event-stream"
                events = [
                    json.loads(line[6:])
                    for line in (await response.text()).splitlines()
                    if line.startswith("data: {")
                ]
                if entry == "responses":
                    assert events[-1]["type"] == "response.incomplete"
                    assert events[-1]["response"]["incomplete_details"]["reason"] == "max_output_tokens"
                else:
                    assert events[-1]["type"] == "message_stop"
                    assert any(event.get("delta", {}).get("stop_reason") == "max_tokens" for event in events)
        proxy.forget(tid)

    asyncio.run(run())
