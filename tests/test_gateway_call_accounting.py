"""Gateway call accounting (CPU): sidecar calls, chain breaks and rebase losses in the round event.

* sidecar calls (``x-claude-code-request-class`` compaction / auxiliary /
  subagent, ``x-yeto-call-class: sidecar``) are sampled and answered but leave
  the chains and the records untouched, counted per class with their tokens
  (Claude Code's ``x-claude-1p-request-class`` is not read);
* the engine sampler's round event sums the gateway's chain breaks by reason,
  the sidecar calls, and the policy tokens a rebase turned into context.

The proxy tests use the Qwen3-0.6B tokenizer from the local HF cache (skip if
absent; tests/hf_assets.py).
"""

from __future__ import annotations

import asyncio
import copy
from pathlib import Path
from typing import Any

import pytest
from test_harness_gateway import SIGNED as GATEWAY_SIGNED
from test_harness_gateway import FakeBackend, tool_reply
from test_records_proxy import (SCRIPT, ScriptedModel, _template, assistant, echo, engine_for, model_text,
                                responses_body, tool_output, user_item)

from yeto.rl.agentic import TokenTurn, TrialVerdict
from yeto.rl.agentic.tokens import join_turns
from yeto.rl.engine.agentic_round import CALL_ACCOUNTING, SIDECAR_CLASSES as ROUND_SIDECAR_CLASSES, AgenticRound
from yeto.rl.engine.timeline import TITO_CHAIN_BREAK_REASONS
from yeto.rl.harness.gateway import ChainBreakReason, Gateway, GatewayConfig, GatewayError, LocateKind
from yeto.rl.harness.gateway.core import (SIDECAR_CLASSES, SamplingOverrideError, TrajectoryInvalid,
                                          sidecar_class)
from yeto.rl.harness.gateway.proxy import RecordsProxy
from yeto.rl.harness.gateway.recorder import ProxyTokenRecorder, call_accounting

SIGNED = {"max_tokens": 256, "temperature": 1.0, "top_p": 1.0}
U = {"role": "system", "content": "S"}, {"role": "user", "content": "fix it"}


def run(coro):
    return asyncio.run(coro)


class SidecarBackend(FakeBackend):
    """:class:`FakeBackend` that also answers sidecar calls (without sessions)."""

    def __init__(self, replies: list[dict[str, Any]]) -> None:
        super().__init__(replies)
        self.sidecar_calls: list[tuple[str, list[dict[str, Any]], dict[str, Any], list]] = []

    async def sidecar(self, trajectory_id, messages, sampling, tools):
        self.sidecar_calls.append((trajectory_id, copy.deepcopy(messages), dict(sampling), list(tools)))
        return {"choices": [{"index": 0, "message": {"role": "assistant", "content": "summary"},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 7, "total_tokens": 47}}


def gateway(replies: list[dict[str, Any]], *, signed: dict[str, Any] | None = None) -> tuple[Gateway, SidecarBackend]:
    backend = SidecarBackend(replies)
    return Gateway(GatewayConfig(model="qwen35", signed_sampling=signed or GATEWAY_SIGNED), backend), backend


# ----------------------------------------------------------------- headers

def test_sidecar_class_reads_the_claude_code_and_yeto_headers_case_insensitively():
    for value in ("compaction", "auxiliary", "subagent"):
        assert sidecar_class({"x-claude-code-request-class": value}) == value
    assert sidecar_class({"X-Claude-Code-Request-Class": " Compaction "}) == "compaction"
    assert sidecar_class({"x-yeto-call-class": "sidecar"}) == "sidecar"
    assert sidecar_class({"X-Yeto-Call-Class": "SIDECAR"}) == "sidecar"
    # a policy turn: main, an unknown value or no header
    for headers in ({"x-claude-code-request-class": "main"}, {"x-claude-code-request-class": "title"},
                    {"x-yeto-call-class": "main"}, {}, {"content-type": "application/json"}):
        assert sidecar_class(headers) is None
    assert set(SIDECAR_CLASSES) == set(ROUND_SIDECAR_CLASSES)  # the round's copy of the names
    assert {r.value for r in ChainBreakReason} == set(TITO_CHAIN_BREAK_REASONS)


# Claude Code (2.1.339) sends a second class header whose value is not the call's
# class: ``main`` on a compaction call, ``blocking-subagent`` on a subagent call.
# Only x-claude-code-request-class marks a sidecar call; reading the 1p header
# would record compaction calls as policy turns.
CC_COMPACTION_HEADERS = {"x-claude-code-request-class": "compaction", "x-claude-1p-request-class": "main"}
CC_SUBAGENT_HEADERS = {"x-claude-code-request-class": "subagent", "x-claude-1p-request-class": "blocking-subagent"}


def test_sidecar_class_reads_the_claude_code_header_not_the_1p_request_class():
    assert sidecar_class(CC_COMPACTION_HEADERS) == "compaction"
    assert sidecar_class(CC_SUBAGENT_HEADERS) == "subagent"
    for headers in (CC_COMPACTION_HEADERS, CC_SUBAGENT_HEADERS):  # whichever header comes first
        assert sidecar_class(dict(reversed(headers.items()))) == headers["x-claude-code-request-class"]


# ----------------------------------------------------------------- gateway core

def test_sidecar_call_leaves_the_chain_untouched_and_is_counted_with_its_tokens():
    gw, backend = gateway([tool_reply("c1", "bash", '{"cmd":"ls"}'), {"role": "assistant", "content": "done"}])
    first = [*U]
    run(gw.handle("chat", {"messages": first}, trajectory_id="t"))
    registry = gw.registry("t")
    (chain,) = registry.chains
    before = (copy.deepcopy(chain.messages), list(chain.hashes), list(chain.generated), dict(registry.chain_breaks))
    history = [*first, tool_reply("c1", "bash", '{"cmd":"ls"}'), {"role": "tool", "tool_call_id": "c1", "content": "a"}]
    # full history + one user message: what a compaction request looks like
    summary = {"messages": [*history, {"role": "user", "content": "Summarize."}], "max_tokens": 64}
    reply = run(gw.handle("chat", summary, trajectory_id="t", call_class="compaction",
                          tools=[{"type": "function", "function": {"name": "bash"}}]))
    assert reply["choices"][0]["message"]["content"] == "summary"
    after = (chain.messages, chain.hashes, chain.generated, dict(registry.chain_breaks))
    assert after == before and len(registry.chains) == 1 and backend.sessions == ["s0"]
    (tid, sent, sampling, tools), = backend.sidecar_calls
    assert tid == "t" and sent[-1] == {"role": "user", "content": "Summarize."} and tools[0]["function"]["name"] == "bash"
    assert sampling == {**GATEWAY_SIGNED, "max_tokens": 64}  # lowered; the rest signed
    # the next policy turn continues the chain as if the sidecar call never happened
    run(gw.handle("chat", {"messages": history}, trajectory_id="t"))
    assert backend.sessions == ["s0"] and len(registry.chains) == 1 and registry.chain_breaks == {}
    snap = gw.snapshot("t")
    assert snap["sidecar_calls"] == {"compaction": 1}
    assert snap["sidecar_prompt_tokens"] == {"compaction": 40} and snap["sidecar_completion_tokens"] == {"compaction": 7}
    assert call_accounting(snap) == {"chain_breaks": {}, "sidecar_calls": {"compaction": 1},
                                     "sidecar_prompt_tokens": {"compaction": 40},
                                     "sidecar_completion_tokens": {"compaction": 7}}
    gw.forget("t")
    assert "t" not in gw.sidecars


def test_unmarked_full_history_plus_user_is_still_a_continue_and_the_snapshot_is_unchanged():
    gw, backend = gateway([tool_reply("c1", "bash", "{}"), {"role": "assistant", "content": "ok"}])
    run(gw.handle("chat", {"messages": [*U]}, trajectory_id="t"))
    history = [*U, tool_reply("c1", "bash", "{}"), {"role": "user", "content": "Summarize."}]
    assert gw.registry("t").locate(history).kind is LocateKind.continue_
    run(gw.handle("chat", {"messages": history}, trajectory_id="t"))
    assert backend.sessions == ["s0"] and not backend.sidecar_calls
    assert not {"sidecar_calls", "sidecar_prompt_tokens", "sidecar_completion_tokens"} & set(gw.snapshot("t"))


def test_sidecar_max_tokens_may_be_lower_never_higher_and_the_other_fields_stay_signed():
    signed = {"temperature": 1.0, "top_p": 1.0, "max_tokens": 8192}
    gw, backend = gateway([], signed=signed)
    body = {"messages": [*U]}
    run(gw.handle("chat", {**body, "max_tokens": 512}, trajectory_id="t", call_class="auxiliary"))
    assert backend.sidecar_calls[-1][2]["max_tokens"] == 512
    run(gw.handle("responses", {"store": False, "input": [user_item("hi")], "max_output_tokens": 300},
                  trajectory_id="t", call_class="sidecar"))
    assert backend.sidecar_calls[-1][2]["max_tokens"] == 300  # the signed key carries the lower value
    run(gw.handle("chat", {**body, "max_tokens": 8192}, trajectory_id="t", call_class="subagent"))
    with pytest.raises(SamplingOverrideError, match="above the signed max_tokens"):
        run(gw.handle("chat", {**body, "max_tokens": 8193}, trajectory_id="t", call_class="compaction"))
    for bad in (0, -1, True, "512", 1.5):
        with pytest.raises(SamplingOverrideError):
            run(gw.handle("chat", {**body, "max_tokens": bad}, trajectory_id="t", call_class="compaction"))
    with pytest.raises(SamplingOverrideError, match="temperature"):
        run(gw.handle("chat", {**body, "temperature": 0.2}, trajectory_id="t", call_class="compaction"))
    with pytest.raises(SamplingOverrideError, match="model"):
        run(gw.handle("chat", {**body, "model": "other"}, trajectory_id="t", call_class="compaction"))
    # a policy turn still has to repeat the signed value
    with pytest.raises(SamplingOverrideError, match="signed sampling field"):
        run(gw.handle("chat", {**body, "max_tokens": 512}, trajectory_id="t"))
    assert gw.snapshot("t")["sidecar_calls"] == {"auxiliary": 1, "sidecar": 1, "subagent": 1}
    assert gw.registry("t").chains == [] and backend.sessions == []


def test_sidecar_needs_a_backend_that_samples_without_recording_and_an_invalid_trajectory_refuses_it():
    gw = Gateway(GatewayConfig(model="qwen35", signed_sampling=GATEWAY_SIGNED), FakeBackend([]))
    with pytest.raises(GatewayError, match="sidecar"):
        run(gw.handle("chat", {"messages": [*U]}, trajectory_id="t", call_class="compaction"))
    gw, backend = gateway([])
    gw.invalidated["t"] = "chain limit 1 exceeded: retry_fork"
    with pytest.raises(TrajectoryInvalid):
        run(gw.handle("chat", {"messages": [*U]}, trajectory_id="t", call_class="compaction"))
    assert not backend.sidecar_calls


# ----------------------------------------------------------------- records proxy (HTTP)

@pytest.fixture(scope="module")
def qwen():
    return _template("qwen3")


def _strip_sidecar(records: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(records)
    for key in ("sidecar_calls", "sidecar_prompt_tokens", "sidecar_completion_tokens"):
        out["gateway"].pop(key, None)
    return out


def test_proxy_sidecar_over_any_entry_records_nothing_and_the_next_turn_continues(qwen):
    pytest.importorskip("aiohttp")
    from aiohttp.test_utils import TestClient, TestServer

    summary = assistant("", content="Summary: listed the files.")
    replies = [SCRIPT[0], summary, assistant("", content="aux"), SCRIPT[1], SCRIPT[2]]
    engine = engine_for(ScriptedModel(qwen, replies))
    proxy = RecordsProxy(engine, qwen, model="policy", signed_sampling=SIGNED, max_chains=1)
    tid = proxy.open("traj-sidecar")

    async def go():
        async with TestClient(TestServer(proxy.app())) as client:
            base = f"{proxy.path(tid)}/v1"
            items = [user_item("read a.txt")]
            first = await client.post(f"{base}/responses", json=responses_body(copy.deepcopy(items)))
            assert first.status == 200, await first.text()
            items += echo((await first.json())["output"])
            items.append(tool_output(items[-1]["call_id"], "result 0"))
            before = _strip_sidecar(proxy.records(tid))
            prompts = len(engine.token_requests)
            # another message list, no tools, a lower max_tokens: a compaction call over the chat entry
            reply = await client.post(f"{base}/chat/completions", headers={"X-Claude-Code-Request-Class": "compaction"},
                                      json={"model": "policy", "max_tokens": 128,
                                            "messages": [{"role": "system", "content": "Summarize."},
                                                         {"role": "user", "content": "read a.txt"}]})
            assert reply.status == 200, await reply.text()
            usage = (await reply.json())["usage"]
            assert (await reply.json())["choices"][0]["message"]["content"] == "Summary: listed the files."
            aux = await client.post(f"{base}/responses", headers={"x-yeto-call-class": "sidecar"},
                                    json=responses_body([user_item("title?")], tools=[]))
            assert aux.status == 200, await aux.text()
            too_long = await client.post(f"{base}/chat/completions", headers={"x-yeto-call-class": "sidecar"},
                                         json={"model": "policy", "max_tokens": 257,
                                               "messages": [{"role": "user", "content": "x"}]})
            assert too_long.status == 400
            assert len(engine.token_requests) == prompts + 2  # both sampled, the refused one not
            assert _strip_sidecar(proxy.records(tid)) == before  # no record, no counter, no chain
            for turn in (1, 2):
                nxt = await client.post(f"{base}/responses", json=responses_body(copy.deepcopy(items)))
                assert nxt.status == 200, await nxt.text()
                items += echo((await nxt.json())["output"])
                items += [tool_output(o["call_id"], f"result {turn}") for o in (await nxt.json())["output"]
                          if o["type"] == "function_call"]
            return usage

    usage = run(go())
    records = proxy.records(tid)
    gateway_snap = records["gateway"]
    assert gateway_snap["invalidated"] is None and gateway_snap["chains_total"] == 1  # max_chains=1 held
    assert gateway_snap["tito_chain_breaks"] == {}
    assert gateway_snap["sidecar_calls"] == {"compaction": 1, "sidecar": 1}
    assert gateway_snap["sidecar_prompt_tokens"]["compaction"] == usage["prompt_tokens"] > 0
    assert gateway_snap["sidecar_completion_tokens"]["compaction"] == usage["completion_tokens"] > 0
    (session,) = records["sessions"]
    (sample,) = session["samples"]
    assert len(sample["turns"]) == 3  # the three policy turns only
    # the compaction call's prompt is its own rendering (system + user), with no tools
    sidecar_prompt = list(engine.token_requests[1][0][0])
    assert sidecar_prompt == qwen.encode(qwen.render([{"role": "system", "content": "Summarize."},
                                                      {"role": "user", "content": "read a.txt"}],
                                                     tools=[], add_generation_prompt=True))


def test_messages_entry_sidecar_calls_stream_with_pings_and_leave_the_claude_code_loop_untouched(qwen):
    """A Claude Code loop over /v1/messages with a streamed compaction call (slow
    enough to ping) and a non-streamed auxiliary call between its turns: both are
    answered in the Messages format and counted, the loop records the stream the
    Chat entry records without them, and one chain holds."""
    pytest.importorskip("aiohttp")
    import threading

    from test_gateway_anthropic_messages import SCRIPT as CC_SCRIPT
    from test_gateway_anthropic_messages import (accumulate, chat_loop, messages_body, post, sample_of, serve,
                                                 sse_events, stream_of, tool_results)

    summary, title = assistant("", content="Summary: listed the files."), assistant("", content="Read a file")
    replies = [CC_SCRIPT[0], summary, title, CC_SCRIPT[1], CC_SCRIPT[2]]
    engine = engine_for(ScriptedModel(qwen, copy.deepcopy(replies)))
    proxy = RecordsProxy(engine, qwen, model="policy", signed_sampling=SIGNED, max_chains=1)
    proxy.ping_s = 0.05
    tid = proxy.open("cc-sidecar")
    gate, real = threading.Event(), engine.generate_tokens

    def slow_second_call(*args: Any, **kwargs: Any) -> Any:
        if len(engine.token_requests) == 1:  # the compaction call: long enough to ping
            gate.wait(10)
        return real(*args, **kwargs)

    engine.generate_tokens = slow_second_call

    async def go(client: Any) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
        history: list[dict[str, Any]] = [{"role": "user", "content": [{"type": "text", "text": "read a.txt"}]}]
        events, aux = [], {}
        for turn in range(len(CC_SCRIPT)):
            if turn == 1:
                body = messages_body(history + [{"role": "user", "content": "Summarize the conversation."}],
                                     max_tokens=128, tools=[], stream=True)
                call_ = asyncio.ensure_future(post(client, proxy, tid, body,
                                                   headers={"x-claude-code-request-class": "compaction"}))
                await asyncio.sleep(0.3)
                gate.set()
                reply = await call_
                assert reply.status == 200, await reply.text()
                events = sse_events(await reply.text())
                reply = await post(client, proxy, tid,
                                   messages_body([{"role": "user", "content": "A title?"}], max_tokens=32, tools=[]),
                                   headers={"X-Claude-Code-Request-Class": "auxiliary"})
                assert reply.status == 200, await reply.text()
                aux = await reply.json()
            reply = await post(client, proxy, tid, messages_body(history, stream=True))
            assert reply.status == 200, await reply.text()
            message = accumulate(sse_events(await reply.text()))
            history.append({"role": "assistant", "content": message["content"]})
            results = tool_results(message, turn)
            if results is not None:
                history.append(results)
        return events, aux, message

    events, aux, last = serve(proxy, go)
    pings = [e for e in events if e["type"] == "ping"]
    assert len(pings) >= 2  # PR-E's keep-alive still runs for a sidecar stream
    assert [e["type"] for e in events[len(pings):]] == ["message_start", "content_block_start", "content_block_delta",
                                                        "content_block_stop", "message_delta", "message_stop"]
    assert accumulate(events[len(pings):])["content"] == [{"type": "text", "text": "Summary: listed the files."}]
    assert aux["type"] == "message" and aux["content"] == [{"type": "text", "text": "Read a file"}]
    assert last["content"][-1]["text"] == "The file says hello."
    snap = proxy.records(tid)["gateway"]
    assert snap["sidecar_calls"] == {"compaction": 1, "auxiliary": 1} and snap["tito_chain_breaks"] == {}
    assert snap["sidecar_completion_tokens"]["auxiliary"] == aux["usage"]["output_tokens"]
    assert engine.token_requests[1][1].max_tokens == 128 and engine.token_requests[2][1].max_tokens == 32
    reference = RecordsProxy(engine_for(ScriptedModel(qwen, copy.deepcopy(CC_SCRIPT))), qwen, model="policy",
                             signed_sampling=SIGNED, max_chains=1)
    reference.open("chat")
    chat_loop(reference, "chat")
    assert stream_of(sample_of(proxy, tid)) == stream_of(sample_of(reference, "chat"))


def test_claude_codes_1p_request_class_header_leaves_its_sidecar_calls_out_of_the_records(qwen):
    """A Claude Code loop over /v1/messages whose compaction and subagent calls carry
    both class headers, as Claude Code sends them: both are sidecar calls, so the
    chain and the records stay as they were and only the counters move."""
    pytest.importorskip("aiohttp")
    from test_gateway_anthropic_messages import SCRIPT as CC_SCRIPT
    from test_gateway_anthropic_messages import messages_body, post, sample_of, serve, tool_results

    summary, found = assistant("", content="Summary: listed the files."), assistant("", content="a.txt")
    engine = engine_for(ScriptedModel(qwen, copy.deepcopy([CC_SCRIPT[0], summary, found, *CC_SCRIPT[1:]])))
    proxy = RecordsProxy(engine, qwen, model="policy", signed_sampling=SIGNED, max_chains=1)
    tid = proxy.open("cc-1p-header")

    def state() -> tuple[Any, ...]:
        (chain,) = proxy.gateway.registry(tid).chains
        return copy.deepcopy((chain.messages, chain.hashes, chain.generated)), _strip_sidecar(proxy.records(tid))

    def calls(name: str) -> int:
        return proxy.records(tid)["gateway"].get("sidecar_calls", {}).get(name, 0)

    async def go(client: Any) -> None:
        history: list[dict[str, Any]] = [{"role": "user", "content": [{"type": "text", "text": "read a.txt"}]}]
        for turn in range(len(CC_SCRIPT)):
            if turn == 1:
                before, compactions = state(), calls("compaction")
                # the full history plus the summary request, with the signed max_tokens and the tools:
                # read as a policy turn, it would continue the chain and be recorded
                body = messages_body(history + [{"role": "user", "content": "Summarize the conversation."}])
                reply = await post(client, proxy, tid, body, headers=CC_COMPACTION_HEADERS)
                assert reply.status == 200, await reply.text()
                assert (await reply.json())["content"] == [{"type": "text", "text": "Summary: listed the files."}]
                assert state() == before and calls("compaction") == compactions + 1
                body = messages_body([{"role": "user", "content": "Find the file to read."}])
                reply = await post(client, proxy, tid, body, headers=CC_SUBAGENT_HEADERS)
                assert reply.status == 200, await reply.text()
                assert state() == before and calls("subagent") == 1
            reply = await post(client, proxy, tid, messages_body(history))
            assert reply.status == 200, await reply.text()
            message = await reply.json()
            history.append({"role": "assistant", "content": message["content"]})
            results = tool_results(message, turn)
            if results is not None:
                history.append(results)

    serve(proxy, go)
    assert len(sample_of(proxy, tid)["turns"]) == len(CC_SCRIPT)  # one chain, the policy turns only
    snap = proxy.records(tid)["gateway"]
    assert snap["sidecar_calls"] == {"compaction": 1, "subagent": 1} and snap["tito_chain_breaks"] == {}


# ----------------------------------------------------------------- join: rebase loss

def _turn(prompt: list[int], completion: list[int]) -> TokenTurn:
    return TokenTurn(prompt_ids=tuple(prompt), completion_ids=tuple(completion),
                     completion_logprobs=tuple([-0.5] * len(completion)))


def test_rebase_counts_the_policy_tokens_it_turns_into_context():
    p0 = [1, 2, 3]
    c0 = [10, 11, 12, 13]
    c1 = [20, 21]
    p1 = [*p0, *c0, 7, 7]
    rewritten = [*p0, 9, 9, 9, *c1, 8]  # starts with the first prompt, does not extend the stream
    seg = join_turns([_turn(p0, c0), _turn(p1, c1), _turn(rewritten, [30, 31, 32])], rebase=True)
    assert seg.rebased_turns == 1 and seg.rebase_dropped_tokens == len(c0) + len(c1)
    assert sum(seg.response_mask) == 3
    clean = join_turns([_turn(p0, c0), _turn(p1, c1)], rebase=True)
    assert clean.rebased_turns == 0 and clean.rebase_dropped_tokens == 0


# ----------------------------------------------------------------- the round event

class Agent:
    """Codex-like harness (three Responses turns). Trials in ``rewrite`` edit the
    first tool output before their third turn (a history_rewrite: a new chain, and
    the join rebases); trials in ``sidecar`` send one compaction call after their
    first turn."""

    def __init__(self, *, rewrite: set[int] = frozenset(), sidecar: set[int] = frozenset()) -> None:
        self.rewrite, self.sidecar = set(rewrite), set(sidecar)
        self.calls = 0
        self.usage: list[dict[str, int]] = []

    async def run(self, task: Any, endpoint: str) -> TrialVerdict:
        import aiohttp

        index = self.calls
        self.calls += 1
        items = [user_item("read a.txt")]
        async with aiohttp.ClientSession() as http:
            for turn in range(3):
                if turn == 1 and index in self.sidecar:
                    body = {"model": "policy", "max_tokens": 128,
                            "messages": [{"role": "user", "content": "Summarize the work so far."}]}
                    async with http.post(f"{endpoint}/chat/completions", json=body,
                                         headers={"x-claude-code-request-class": "compaction"}) as reply:
                        assert reply.status == 200, await reply.text()
                        self.usage.append((await reply.json())["usage"])
                if turn == 2 and index in self.rewrite:
                    k = next(i for i, item in enumerate(items) if item["type"] == "function_call_output")
                    items[k] = {**items[k], "output": "result 0, edited by the harness"}
                async with http.post(f"{endpoint}/responses", json=responses_body(copy.deepcopy(items))) as reply:
                    assert reply.status == 200, await reply.text()
                    response = await reply.json()
                items += echo(response["output"])
                items += [tool_output(o["call_id"], f"result {turn}")
                          for o in response["output"] if o["type"] == "function_call"]
        return TrialVerdict(rewards={"reward": float(index)})


def _round_event(tmp_path: Path, template, agent: Agent, replies: list[dict[str, Any]], *, n: int = 2):
    from yeto.rl.engine.engine_sampler import EngineSamplerConfig, PromptItem, build_engine_sampler
    from yeto.rl.engine.policy_release import PolicyReleaseStore
    from yeto.rl.engine.resume import CheckpointStore
    from yeto.rl.engine.sample_buffer import FileSampleBuffer
    from yeto.rl.engine.sampler_checks import PostLoadChecks
    from yeto.rl.engine.sampler_engine import SamplingParams

    store = CheckpointStore(tmp_path)
    engine = engine_for(ScriptedModel(template, replies), max_model_len=8192)
    proxy = RecordsProxy(engine, template, model="policy", signed_sampling=SIGNED, sampler_id="modal-0")
    recorder = ProxyTokenRecorder(proxy)
    events: list[tuple[str, dict]] = []
    config = EngineSamplerConfig(sampler_id="modal-0", num_rollouts=1, max_backlog_groups=100,
                                 sampling=SamplingParams(max_tokens=256, n=n), max_prompt_tokens=1024)
    task = {"instance_id": "fix-git", "agent_name": "codex", "trajectory_id": "row-traj"}

    def prompts(rollout_id: int) -> list[PromptItem]:
        return [PromptItem("row0", "TB2.1 task t0", metadata={"row": 0, "agent_task": dict(task)})]

    def make(engine_, writer, **kw):
        return AgenticRound(engine_, writer, recorder=recorder, harness=agent, max_in_flight=1,
                            max_response_len=4096, max_prompt_len=4096, min_samples=1,
                            task_defaults={"provider": "boat", "model_name": "policy"}, **kw)

    island = build_engine_sampler(config, engine=engine, releases=PolicyReleaseStore(store),
                                  buffer=FileSampleBuffer(store, batch_size=1),
                                  emit=lambda name, **f: events.append((name, f)), prompts=prompts,
                                  reward=lambda item, c: 0.0,
                                  checks=PostLoadChecks(expected_expert_matrices=None, require_fixed_answers=False),
                                  sleep=lambda s: None, make_round=make)
    try:
        assert island.run() == 1
    finally:
        island.round.close()
    (round_event,) = [f for name, f in events if name == "rl_sampler_engine_round"]
    return round_event["agentic"], recorder


def _completion_len(template, message: dict[str, Any]) -> int:
    return len(template.encode(model_text(template, message))) + 1  # ScriptedModel adds the stop token


def test_round_event_counts_chain_breaks_rebase_losses_and_sidecar_calls(tmp_path, qwen):
    pytest.importorskip("aiohttp")
    summary = assistant("", content="Summary: listed the files.")
    # trial 0: rewrite + sidecar (4 engine calls), trial 1: clean (3)
    replies = [SCRIPT[0], summary, SCRIPT[1], SCRIPT[2], *copy.deepcopy(SCRIPT)]
    agent = Agent(rewrite={0}, sidecar={0})
    agentic, recorder = _round_event(tmp_path, qwen, agent, replies)
    assert agentic["trials"] == 2 and agentic["kept"] == 2, agentic
    assert agentic["chain_breaks"] == {**dict.fromkeys(TITO_CHAIN_BREAK_REASONS, 0), "history_rewrite": 1}
    assert agentic["rebase_trials"] == 1
    # the rewritten trial's first two completions (chain 0) lost their gradient
    assert agentic["rebase_dropped_trainable_tokens"] == _completion_len(qwen, SCRIPT[0]) + _completion_len(qwen, SCRIPT[1])
    (usage,) = agent.usage
    assert agentic["sidecar_calls"] == {**dict.fromkeys(SIDECAR_CLASSES, 0), "compaction": 1}
    assert agentic["sidecar_prompt_tokens"]["compaction"] == usage["prompt_tokens"] > 0
    assert agentic["sidecar_completion_tokens"] == {**dict.fromkeys(SIDECAR_CLASSES, 0),
                                                    "compaction": usage["completion_tokens"]}
    assert recorder._accounting == {}  # taken by finish_sample


def test_round_event_call_accounting_is_zero_without_breaks_or_sidecar_calls(tmp_path, qwen):
    pytest.importorskip("aiohttp")
    agentic, _ = _round_event(tmp_path, qwen, Agent(), copy.deepcopy(SCRIPT) * 2)
    assert agentic["kept"] == 2
    for name, keys in CALL_ACCOUNTING.items():
        assert agentic[name] == dict.fromkeys(sorted(keys), 0), name
    assert agentic["rebase_trials"] == 0 and agentic["rebase_dropped_trainable_tokens"] == 0
