"""SWE-specific bridges for Miles Session v2 on the pinned DSV4.1 image.

Yeto consumes raw SGLang token IDs, so use the very same output parser as
SGLang's Chat endpoint before calling Miles' message and client adapters.
The heavy imports live on the native sampler path, not in the controller.
"""

from __future__ import annotations

import json
import time
import uuid

from yeto.rl.harness.chat_templates import TemplateError

from . import miles_responses
from .translate import OMITTED_TOOL_TYPES, UnsupportedShape


class ClientReply(dict):
    """The JSON reply and its buffered SSE form for the gateway's keepalive transport."""

    def __init__(self, content, sse=None):
        super().__init__(content)
        self.sse = sse


def codex_request(body):
    # The adapter is the original SWE Miles patch (git blob 2baac3fe4c).
    # Do not silently omit an unsupported item from a training prompt.
    items = body.get("input")
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict) or item.get("type", "message") not in {
                "message",
                "reasoning",
                "function_call",
                "function_call_output",
                "custom_tool_call",
                "custom_tool_call_output",
            }:
                raise UnsupportedShape("unsupported item in stateless Codex history")
            if item.get("type", "message") == "message" and item.get("role") not in {
                "system",
                "developer",
                "user",
                "assistant",
            }:
                raise UnsupportedShape("unsupported Codex message role")
    for tool in body.get("tools") or ():
        if not isinstance(tool, dict) or tool.get("type") not in OMITTED_TOOL_TYPES | {
            "function",
            "custom",
        }:
            raise UnsupportedShape("unsupported Codex tool type")
    try:
        payload, _, _, custom = miles_responses.parse_responses_request(
            json.dumps(body).encode()
        )
        data = json.loads(payload)
        return data["messages"], data.get("tools", []), custom
    except (TypeError, ValueError, KeyError) as exc:
        raise UnsupportedShape(str(exc)) from exc


def claude_request(body, default_tokens):
    from miles.rollout.session import anthropic_adapter as adapter
    from sglang.srt.entrypoints.anthropic.serving import (
        convert_to_chat_completion_request,
    )

    try:
        req = adapter._parse_anthropic_request(
            json.dumps({"max_tokens": default_tokens, **body}).encode()
        )
        request, history = adapter._strip_anthropic_reasoning_history(req)
        chat = convert_to_chat_completion_request(request, merge_inline_system=False)
        data = chat.model_dump(
            mode="json", exclude_none=True, exclude_unset=True, by_alias=True
        )
        adapter._restore_anthropic_reasoning_history(data, history)
        return data["messages"], data.get("tools", []), frozenset()
    except (TypeError, ValueError, KeyError) as exc:
        raise UnsupportedShape(str(exc)) from exc


def client_reply(entry, reply, model, custom, stream):
    if entry == "responses":
        args = dict(model=model, custom_tool_names=custom)
        payload = json.loads(
            miles_responses.chat_response_to_responses_json(reply, **args)
        )
        sse = (
            miles_responses.chat_response_to_responses_sse(reply, **args)
            if stream
            else None
        )
        return ClientReply(payload, sse)
    if entry == "messages":
        from miles.rollout.session import anthropic_adapter as adapter
        from sglang.srt.entrypoints.anthropic.serving import convert_response
        from sglang.srt.entrypoints.openai.protocol import ChatCompletionResponse

        response = ChatCompletionResponse.model_validate(
            dict(reply, model=model, object="chat.completion", created=int(time.time()))
        )
        envelope = convert_response(response).model_copy(update={"id": response.id})
        sse = None
        if stream:
            events = adapter.anthropic_utils.to_anthropic_fake_sse_events(
                response, model=model, id_factory=lambda: response.id
            )
            sse = adapter._anthropic_sse_body(events)
        return ClientReply(json.loads(adapter._anthropic_wire_json(envelope)), sse)
    return reply


def parse_output(tito, completion, tools):
    from miles.utils.chat_template_utils.deepseek import _deepseek_recipe
    from sglang.srt.parser.deepseek_recipe_output import (
        DeepSeekRecipeOutputParser,
        whole_tool_calls,
    )

    recipe = _deepseek_recipe("dsv41", tito.tokenizer)
    parser = DeepSeekRecipeOutputParser(
        recipe,
        thinking_stage=recipe.parse_start(
            thinking=tito.chat_template_kwargs["thinking"]
        ),
        parse_tool_calls=bool(tools),
    )
    ids = list(completion.token_ids)
    reason = {"type": "length" if completion.finish_reason == "length" else "stop"}
    if ids and ids[-1] == tito.tokenizer.eos_token_id:
        reason["matched"] = ids[-1]
    try:
        delta = parser.finish(ids, reason)
        calls = whole_tool_calls(delta)
    except (ValueError, TypeError, KeyError, RuntimeError) as exc:
        raise TemplateError("SGLang could not parse this V4.1 generation") from exc
    message = {"role": "assistant", "content": delta.content}
    if delta.reasoning:
        message["reasoning_content"] = delta.reasoning
    if calls:
        message["tool_calls"] = [
            {
                "type": "function",
                "id": "call_" + uuid.uuid4().hex[:24],
                "function": {"name": call.name, "arguments": call.arguments},
            }
            for call in calls
        ]
    return message
