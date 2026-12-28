"""OpenAI Responses API (/v1/responses) adapter for Miles Session Server.

Translates stateless OpenAI Responses API requests (as spoken by OpenAI Codex CLI
v0.118+ / v0.179.0 where ``wire_api = "chat"`` was removed) into canonical
Chat Completions payloads routed through ``SessionCore.chat_completions`` (v1/v2)
so every turn receives native TITO token tracking, R3 routing replay, and
per-session Bearer authentication.

Reasoning round-trip for exact TITO prefix preservation:
- When a backend completion carries ``reasoning_content``, this adapter emits a
  Responses ``reasoning`` output item whose ``encrypted_content`` holds the
  exact UTF-8 reasoning string encoded as ``"miles_rc_v1:" + base64``.
- Because Codex CLI passes ``include: ["reasoning.encrypted_content"]`` and
  echoes reasoning items back in subsequent ``input`` turns, the adapter decodes
  ``encrypted_content`` back into ``assistant["reasoning_content"]`` verbatim.
"""

from __future__ import annotations

import base64
from collections.abc import Collection
import json
import uuid
from typing import Any

from starlette.responses import Response

_REASONING_PREFIX = "miles_rc_v1:"
_JSON_MEDIA_TYPE = "application/json"


def _encode_reasoning(text: str) -> str:
    return _REASONING_PREFIX + base64.b64encode(text.encode("utf-8")).decode("ascii")


def _decode_reasoning(item: dict[str, Any]) -> str | None:
    enc = item.get("encrypted_content")
    if isinstance(enc, str) and enc.startswith(_REASONING_PREFIX):
        try:
            return base64.b64decode(enc[len(_REASONING_PREFIX) :].encode("ascii")).decode("utf-8")
        except Exception:
            pass
    parts: list[str] = []
    for block in item.get("content") or item.get("summary") or []:
        if isinstance(block, dict) and isinstance(block.get("text"), str):
            parts.append(block["text"])
        elif isinstance(block, str):
            parts.append(block)
    return "\n".join(parts) if parts else None


def _extract_content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for blk in content:
            if isinstance(blk, str):
                parts.append(blk)
            elif isinstance(blk, dict):
                text = blk.get("text")
                if isinstance(text, str):
                    parts.append(text)
                elif blk.get("type") == "input_text" and isinstance(blk.get("content"), str):
                    parts.append(blk["content"])
        return "\n".join(parts)
    return str(content)


def _normalize_system_messages(
    messages: list[dict[str, Any]], *, merge_inline_system: bool
) -> list[dict[str, Any]]:
    """Collapse consecutive leading system messages and optionally fold inline system turns."""
    if not messages:
        return messages

    leading_sys: list[str] = []
    idx = 0
    while idx < len(messages) and messages[idx].get("role") == "system":
        text = messages[idx].get("content") or ""
        if text:
            leading_sys.append(text)
        idx += 1

    out: list[dict[str, Any]] = []
    if leading_sys:
        out.append({"role": "system", "content": "\n\n".join(leading_sys)})

    for msg in messages[idx:]:
        if merge_inline_system and msg.get("role") == "system":
            out.append({**msg, "role": "user"})
        else:
            out.append(msg)
    return out


def parse_responses_request(
    body: bytes, *, merge_inline_system: bool = False
) -> tuple[bytes, str, bool, frozenset[str]]:
    """Convert an OpenAI Responses API JSON body to a Chat Completions JSON body.

    Returns ``(chat_body_bytes, model_name, want_stream, custom_tool_names)``.
    Raises ``ValueError`` on malformed input or unsupported stateful requests.
    """
    try:
        raw = json.loads(body)
    except Exception as exc:
        raise ValueError(f"Invalid JSON in /v1/responses request: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("/v1/responses request body must be a JSON object")
    if raw.get("previous_response_id"):
        raise ValueError(
            "previous_response_id is not supported by stateless /v1/responses; resend full input history"
        )

    model = str(raw.get("model") or "model")
    want_stream = bool(raw.get("stream", False))

    messages: list[dict[str, Any]] = []
    instructions = raw.get("instructions")
    if isinstance(instructions, str) and instructions.strip():
        messages.append({"role": "system", "content": instructions})

    raw_input = raw.get("input")
    if isinstance(raw_input, str):
        items: list[Any] = [{"type": "message", "role": "user", "content": raw_input}]
    elif isinstance(raw_input, list):
        items = raw_input
    elif raw_input is None:
        items = []
    else:
        raise ValueError("input must be a string or list of items")

    pending_reasoning: str | None = None
    pending_assistant: dict[str, Any] | None = None

    def flush_assistant() -> None:
        nonlocal pending_assistant, pending_reasoning
        if pending_assistant is not None:
            if pending_reasoning is not None and "reasoning_content" not in pending_assistant:
                pending_assistant["reasoning_content"] = pending_reasoning
            messages.append(pending_assistant)
            pending_assistant = None
            pending_reasoning = None
        else:
            # Clear orphan reasoning before a non-assistant boundary so it cannot leak forward.
            pending_reasoning = None

    for item in items:
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        if item_type is None and "role" in item:
            item_type = "message"

        if item_type == "reasoning":
            decoded = _decode_reasoning(item)
            if decoded is not None:
                pending_reasoning = (
                    f"{pending_reasoning}\n{decoded}" if pending_reasoning else decoded
                )
            continue

        if item_type == "message":
            role = str(item.get("role") or "user")
            if role == "developer":
                role = "system"
            text = _extract_content_text(item.get("content"))
            if role == "assistant":
                if pending_assistant is None:
                    pending_assistant = {"role": "assistant", "content": text}
                else:
                    prev = pending_assistant.get("content") or ""
                    pending_assistant["content"] = f"{prev}{text}" if prev else text
                if pending_reasoning is not None:
                    pending_assistant["reasoning_content"] = pending_reasoning
                    pending_reasoning = None
            else:
                flush_assistant()
                messages.append({"role": role, "content": text})
            continue

        if item_type in ("function_call", "custom_tool_call"):
            if pending_assistant is None:
                pending_assistant = {"role": "assistant", "content": ""}
            if pending_reasoning is not None:
                pending_assistant["reasoning_content"] = pending_reasoning
                pending_reasoning = None
            call_id = str(item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:8]}")
            name = str(item.get("name") or "")
            if item_type == "function_call":
                raw_args = item.get("arguments")
                if isinstance(raw_args, str):
                    args_str = raw_args
                elif raw_args is None:
                    args_str = "{}"
                else:
                    args_str = json.dumps(raw_args, ensure_ascii=False)
            else:
                # Reversible mapping for Responses custom_tool_call (e.g. Codex `apply_patch`):
                # wrap freeform `input` into `{"input": ...}` matching the function-tool schema!
                raw_input_val = item.get("input")
                if raw_input_val is None:
                    wrapped_input = ""
                elif isinstance(raw_input_val, str):
                    wrapped_input = raw_input_val
                else:
                    wrapped_input = json.dumps(raw_input_val, ensure_ascii=False)
                args_str = json.dumps({"input": wrapped_input}, ensure_ascii=False)
            pending_assistant.setdefault("tool_calls", []).append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": args_str},
                }
            )
            continue

        if item_type in ("function_call_output", "custom_tool_call_output"):
            flush_assistant()
            out_val = item.get("output")
            if isinstance(out_val, str):
                out_text = out_val
            elif isinstance(out_val, list):
                out_text = _extract_content_text(out_val)
            elif out_val is None:
                out_text = ""
            else:
                out_text = json.dumps(out_val, ensure_ascii=False)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": str(item.get("call_id") or ""),
                    "content": out_text,
                }
            )
            continue

    flush_assistant()
    messages = _normalize_system_messages(messages, merge_inline_system=merge_inline_system)
    if not messages:
        raise ValueError("/v1/responses request produced empty messages list")

    chat_tools: list[dict[str, Any]] = []
    custom_tool_names: set[str] = set()
    for tool in raw.get("tools") or []:
        if not isinstance(tool, dict):
            continue
        ttype = tool.get("type")
        if ttype == "function" and tool.get("name"):
            fn_spec: dict[str, Any] = {
                "name": str(tool["name"]),
                "parameters": tool.get("parameters") or {"type": "object", "properties": {}},
            }
            if tool.get("description") is not None:
                fn_spec["description"] = str(tool["description"])
            chat_tools.append({"type": "function", "function": fn_spec})
        elif ttype == "custom" and tool.get("name"):
            # R3-P1-04: Preserve Responses custom tools (e.g. Codex `apply_patch`) as OpenAI function
            # tools with a single string `input` parameter so DeepSeek-V4.1 can invoke them cleanly
            # and responses map reversibly back to `custom_tool_call` items for TITO alignment!
            tool_name = str(tool["name"])
            custom_tool_names.add(tool_name)
            desc_parts: list[str] = []
            if tool.get("description") is not None:
                desc_parts.append(str(tool["description"]))
            fmt = tool.get("format")
            if isinstance(fmt, dict):
                fmt_def = fmt.get("definition")
                if isinstance(fmt_def, str) and fmt_def.strip():
                    fmt_type = fmt.get("type") or "custom"
                    fmt_syntax = fmt.get("syntax") or "text"
                    desc_parts.append(f"Input format ({fmt_type}/{fmt_syntax}):\n{fmt_def}")
            params = tool.get("parameters")
            if not isinstance(params, dict):
                params = {
                    "type": "object",
                    "properties": {
                        "input": {
                            "type": "string",
                            "description": "Raw text input for the custom tool.",
                        }
                    },
                    "required": ["input"],
                }
            fn_spec = {
                "name": tool_name,
                "parameters": params,
            }
            if desc_parts:
                fn_spec["description"] = "\n\n".join(desc_parts)
            chat_tools.append({"type": "function", "function": fn_spec})

    chat_req: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
    }
    if chat_tools:
        chat_req["tools"] = chat_tools
        tool_choice = raw.get("tool_choice")
        if tool_choice in ("auto", "none", "required"):
            chat_req["tool_choice"] = tool_choice
        elif (
            isinstance(tool_choice, dict)
            and tool_choice.get("type") in ("function", "custom")
            and tool_choice.get("name")
        ):
            chat_req["tool_choice"] = {"type": "function", "function": {"name": tool_choice["name"]}}
        if raw.get("parallel_tool_calls") is not None:
            chat_req["parallel_tool_calls"] = bool(raw["parallel_tool_calls"])

    max_out = raw.get("max_output_tokens")
    if isinstance(max_out, int) and max_out > 0:
        chat_req["max_tokens"] = max_out
    if raw.get("temperature") is not None:
        chat_req["temperature"] = raw["temperature"]
    if raw.get("top_p") is not None:
        chat_req["top_p"] = raw["top_p"]

    chat_bytes = json.dumps(chat_req, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return chat_bytes, model, want_stream, frozenset(custom_tool_names)


def responses_request_to_chat_request(
    body: bytes, *, merge_inline_system: bool = False
) -> tuple[bytes, str, bool]:
    """Convert an OpenAI Responses API JSON body to a Chat Completions JSON body.

    Returns ``(chat_body_bytes, model_name, want_stream)``.
    Raises ``ValueError`` on malformed input.
    """
    chat_bytes, model, want_stream, _ = parse_responses_request(
        body, merge_inline_system=merge_inline_system
    )
    return chat_bytes, model, want_stream


def _unwrap_custom_tool_input(args: Any) -> str:
    """Extract raw freeform `input` string from a custom tool's JSON function arguments."""
    parsed: Any = args
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
        except Exception:
            return args
    if isinstance(parsed, dict) and "input" in parsed:
        val = parsed["input"]
        if isinstance(val, str):
            return val
        return "" if val is None else json.dumps(val, ensure_ascii=False)
    if isinstance(args, str):
        return args
    return json.dumps(args or {}, ensure_ascii=False)


def _build_responses_envelope(
    chat_resp: dict[str, Any],
    *,
    model: str,
    custom_tool_names: Collection[str] = (),
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    resp_id = str(chat_resp.get("id") or f"resp_{uuid.uuid4().hex[:12]}")
    choices = chat_resp.get("choices") or []
    choice = choices[0] if choices else {}
    msg = choice.get("message") or {}
    finish_reason = choice.get("finish_reason") or "stop"
    reasoning = msg.get("reasoning_content")
    content = msg.get("content") or ""
    tool_calls = msg.get("tool_calls") or []
    usage = chat_resp.get("usage") or {}
    custom_names = set(custom_tool_names) if custom_tool_names else set()

    output_items: list[dict[str, Any]] = []
    if isinstance(reasoning, str) and reasoning:
        output_items.append(
            {
                "id": f"rs_{uuid.uuid4().hex[:12]}",
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": reasoning}],
                "encrypted_content": _encode_reasoning(reasoning),
            }
        )
    if isinstance(content, str) and content:
        output_items.append(
            {
                "id": f"msg_{uuid.uuid4().hex[:12]}",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": content, "annotations": []}],
            }
        )
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        call_id = str(tc.get("id") or f"call_{uuid.uuid4().hex[:8]}")
        fn_name = str(fn.get("name") or "")
        args = fn.get("arguments")
        if fn_name in custom_names:
            output_items.append(
                {
                    "id": f"ctc_{uuid.uuid4().hex[:12]}",
                    "type": "custom_tool_call",
                    "status": "completed",
                    "call_id": call_id,
                    "name": fn_name,
                    "input": _unwrap_custom_tool_input(args),
                }
            )
            continue
        if not isinstance(args, str):
            args = json.dumps(args or {}, ensure_ascii=False)
        output_items.append(
            {
                "id": f"fc_{uuid.uuid4().hex[:12]}",
                "type": "function_call",
                "status": "completed",
                "call_id": call_id,
                "name": fn_name,
                "arguments": args,
            }
        )

    status = "incomplete" if finish_reason == "length" else "completed"
    envelope: dict[str, Any] = {
        "id": resp_id,
        "object": "response",
        "status": status,
        "model": model,
        "output": output_items,
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": int(usage.get("completion_tokens") or 0),
            "total_tokens": int(usage.get("total_tokens") or 0),
        },
    }
    if status == "incomplete":
        envelope["incomplete_details"] = {"reason": "max_output_tokens"}
    return envelope, output_items


def chat_response_to_responses_json(
    chat_resp: dict[str, Any],
    *,
    model: str,
    custom_tool_names: Collection[str] = (),
) -> bytes:
    envelope, _ = _build_responses_envelope(
        chat_resp, model=model, custom_tool_names=custom_tool_names
    )
    return json.dumps(envelope, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def chat_response_to_responses_sse(
    chat_resp: dict[str, Any],
    *,
    model: str,
    custom_tool_names: Collection[str] = (),
) -> bytes:
    envelope, output_items = _build_responses_envelope(
        chat_resp, model=model, custom_tool_names=custom_tool_names
    )
    events: list[str] = []

    def emit(ev_type: str, payload: dict[str, Any]) -> None:
        data = json.dumps({"type": ev_type, **payload}, separators=(",", ":"), ensure_ascii=False)
        events.append(f"event: {ev_type}\ndata: {data}\n\n")

    emit(
        "response.created",
        {
            "response": {
                "id": envelope["id"],
                "object": "response",
                "status": "in_progress",
                "model": model,
                "output": [],
            }
        },
    )

    for out_idx, item in enumerate(output_items):
        itype = item["type"]
        if itype == "reasoning":
            emit("response.output_item.added", {"output_index": out_idx, "item": {**item, "summary": []}})
            summary_text = item["summary"][0]["text"] if item.get("summary") else ""
            if summary_text:
                emit(
                    "response.reasoning_summary_text.delta",
                    {
                        "item_id": item["id"],
                        "output_index": out_idx,
                        "summary_index": 0,
                        "delta": summary_text,
                    },
                )
            emit("response.output_item.done", {"output_index": out_idx, "item": item})
        elif itype == "message":
            emit(
                "response.output_item.added",
                {"output_index": out_idx, "item": {**item, "status": "in_progress", "content": []}},
            )
            text = item["content"][0]["text"] if item.get("content") else ""
            if text:
                emit(
                    "response.output_text.delta",
                    {
                        "item_id": item["id"],
                        "output_index": out_idx,
                        "content_index": 0,
                        "delta": text,
                    },
                )
            emit("response.output_item.done", {"output_index": out_idx, "item": item})
        elif itype == "function_call":
            emit(
                "response.output_item.added",
                {"output_index": out_idx, "item": {**item, "status": "in_progress", "arguments": ""}},
            )
            if item.get("arguments"):
                emit(
                    "response.function_call_arguments.delta",
                    {
                        "item_id": item["id"],
                        "output_index": out_idx,
                        "delta": item["arguments"],
                    },
                )
            emit("response.output_item.done", {"output_index": out_idx, "item": item})
        elif itype == "custom_tool_call":
            emit(
                "response.output_item.added",
                {"output_index": out_idx, "item": {**item, "status": "in_progress", "input": ""}},
            )
            if item.get("input"):
                emit(
                    "response.custom_tool_call_input.delta",
                    {
                        "item_id": item["id"],
                        "output_index": out_idx,
                        "delta": item["input"],
                    },
                )
            emit("response.output_item.done", {"output_index": out_idx, "item": item})

    terminal_event = "response.incomplete" if envelope["status"] == "incomplete" else "response.completed"
    emit(terminal_event, {"response": envelope})
    return "".join(events).encode("utf-8")


def responses_error_response(
    status_code: int,
    message: str,
    *,
    err_type: str = "invalid_request_error",
    headers: dict[str, str] | None = None,
) -> Response:
    payload = json.dumps({"error": {"message": message, "type": err_type}}, separators=(",", ":")).encode("utf-8")
    return Response(content=payload, status_code=status_code, headers=headers, media_type=_JSON_MEDIA_TYPE)
