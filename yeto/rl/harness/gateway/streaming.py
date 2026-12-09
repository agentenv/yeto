"""Incremental SSE delta emission for ``agentic.proxy.streaming_mode=passthrough``.

Provides:

* :class:`IncrementalDeltaEmitter`: template-aware incremental state machine
  that decodes engine token-id chunks into client-facing ``reasoning`` and
  ``content`` deltas while holding back any trailing suffix that could match
  template control or tool-call markers (never leaking raw template tokens);
* :class:`StreamSink`: thread-safe bridge between the blocking engine worker
  thread and the ``aiohttp`` event loop, maintaining the ``emitted_to_client``
  fence used by ``TurnSwitch`` and ``EnginePool``;
* protocol-specific SSE stream writers for OpenAI Chat Completions, OpenAI
  Responses, and Anthropic Messages that reconcile against the authoritative
  end-of-stream parsed reply and emit protocol error events on mid-stream
  failures.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import secrets
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from yeto.rl.harness.chat_templates import ChatTemplate, StreamMarkerSpec

STREAMING_BUFFERED = "buffered"
STREAMING_PASSTHROUGH = "passthrough"
STREAMING_MODES = (STREAMING_BUFFERED, STREAMING_PASSTHROUGH)

DELTA_REASONING = "reasoning"
DELTA_CONTENT = "content"


@dataclass(frozen=True)
class StreamDelta:
    """One client-visible incremental text delta."""

    kind: str  # DELTA_REASONING | DELTA_CONTENT
    text: str


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def _sse_event(event: dict[str, Any]) -> bytes:
    return f"event: {event['type']}\n".encode() + b"data: " + _canonical_json(event) + b"\n\n"


def _trailing_prefix_hold(buf: str, markers: Sequence[str]) -> int:
    """Length of the longest suffix of ``buf`` that is a non-empty proper prefix
    of any marker in ``markers`` (0 when none matches)."""
    if not buf or not markers:
        return 0
    max_len = min(len(buf), max((len(m) for m in markers), default=0) - 1)
    if max_len <= 0:
        return 0
    for length in range(max_len, 0, -1):
        suffix = buf[-length:]
        for marker in markers:
            if len(marker) > length and marker.startswith(suffix):
                return length
    return 0


def _safe_flush_len(buf: str, markers: Sequence[str], *, hold_trailing_chars: str = "") -> int:
    """Characters from the start of ``buf`` that can be emitted immediately
    without risking leaking a marker prefix or parser-stripped trailing
    whitespace."""
    hold = _trailing_prefix_hold(buf, markers)
    end = len(buf) - hold
    if hold_trailing_chars and end > 0:
        while end > 0 and buf[end - 1] in hold_trailing_chars:
            end -= 1
    return end


def _find_earliest(buf: str, markers: Sequence[str]) -> tuple[int, str] | None:
    """``(pos, marker)`` of the earliest occurrence in ``buf`` of any marker in
    ``markers`` (longest match wins on ties), or None."""
    best_pos = -1
    best_marker = ""
    for marker in markers:
        if not marker:
            continue
        pos = buf.find(marker)
        if pos >= 0 and (best_pos < 0 or pos < best_pos or (pos == best_pos and len(marker) > len(best_marker))):
            best_pos = pos
            best_marker = marker
    return (best_pos, best_marker) if best_pos >= 0 else None


class IncrementalDeltaEmitter:
    """Template-aware incremental decoder and marker-safe delta emitter.

    Tracks the model output through template channels (``MAYBE_THINK`` ->
    ``THINK`` -> ``BETWEEN_CHANNELS`` -> ``CONTENT`` -> ``IN_TOOL`` / ``DONE``)
    using :class:`~yeto.rl.harness.chat_templates.StreamMarkerSpec`. Any suffix
    that may begin a template control or tool-call marker is held back until
    disambiguated; once a tool-call marker is entered, raw emission stops and
    structured tool calls are emitted cleanly from the authoritative end-of-stream
    parse.
    """

    _MAYBE_THINK = "maybe_think"
    _THINK = "think"
    _BETWEEN = "between"
    _CONTENT = "content"
    _IN_TOOL = "in_tool"
    _DONE = "done"

    def __init__(self, template: ChatTemplate) -> None:
        markers = template.spec.stream_markers
        if markers is None:
            raise ValueError(f"template {template.spec.name!r} declares no stream_markers for passthrough SSE")
        self.template = template
        self.markers: StreamMarkerSpec = markers
        self._stop_tokens: tuple[str, ...] = tuple(template.spec.stop_tokens)
        self._thinking_enabled = self._resolve_thinking(template)
        self.reset()

    @staticmethod
    def can_stream(template: ChatTemplate) -> bool:
        """True when ``template`` declares safe boundary markers for passthrough SSE."""
        return template.spec.stream_markers is not None

    @staticmethod
    def _resolve_thinking(template: ChatTemplate) -> bool:
        kw = template.spec.thinking_kwarg
        if kw is None:
            return False
        return bool(template.spec.template_kwargs.get(kw, True))

    def reset(self) -> None:
        """Reset all buffered state (valid only before any delta was emitted)."""
        m = self.markers
        self._all_ids: list[int] = []
        self._decoded_len = 0
        self._anchor_ids: list[int] = []
        self._anchor_text = ""
        self._pending_ids: list[int] = []
        self._stopped = False
        self._buf = ""
        self._reasoning_started = False
        self._content_started = False
        self.emitted_reasoning = ""
        self.emitted_content = ""
        self.emitted_any = False

        if m.think_opened_by_prompt and self._thinking_enabled:
            self._state = self._THINK
        elif m.think_open is not None and not m.think_opened_by_prompt:
            self._state = self._MAYBE_THINK
        else:
            self._state = self._CONTENT

    def feed_tokens(self, new_ids: Sequence[int]) -> list[StreamDelta]:
        """Consume newly generated engine token ids and return any safe,
        client-visible deltas."""
        if self._stopped or self._state in (self._IN_TOOL, self._DONE):
            return []
        accepted: list[int] = []
        for raw_tid in new_ids:
            tid = int(raw_tid)
            if self.template.stop_text(tid) is not None:
                self._stopped = True
                break
            accepted.append(tid)
        if not accepted:
            return []
        text = self._decode_incremental(accepted)
        if not text:
            return []
        self._buf += text
        return self._drain()

    def _decode_incremental(self, accepted: list[int]) -> str:
        """O(1) anchored incremental decode with full-decode fallback if a
        tokenizer merges across the anchor boundary."""
        self._all_ids.extend(accepted)
        self._pending_ids.extend(accepted)
        combined = self.template.decode(self._anchor_ids + self._pending_ids)
        if "�" in combined:
            return ""
        if self._anchor_text and not combined.startswith(self._anchor_text):
            full = self.template.decode(self._all_ids)
            if "�" in full[self._decoded_len:]:
                return ""
            delta = full[self._decoded_len:]
            self._decoded_len = len(full)
            self._anchor_ids = self._all_ids[-1:]
            self._anchor_text = self.template.decode(self._anchor_ids)
            self._pending_ids.clear()
            return delta
        delta = combined[len(self._anchor_text):]
        self._decoded_len += len(delta)
        self._anchor_ids = self._pending_ids[-1:]
        self._anchor_text = self.template.decode(self._anchor_ids)
        self._pending_ids.clear()
        return delta

    def _record(self, deltas: list[StreamDelta], kind: str, text: str) -> None:
        if not text:
            return
        deltas.append(StreamDelta(kind=kind, text=text))
        if kind == DELTA_REASONING:
            self.emitted_reasoning += text
            self._reasoning_started = True
        else:
            self.emitted_content += text
            self._content_started = True
        self.emitted_any = True

    def _drain(self) -> list[StreamDelta]:
        deltas: list[StreamDelta] = []
        m = self.markers
        while self._buf and self._state not in (self._IN_TOOL, self._DONE):
            if self._state == self._MAYBE_THINK:
                think_open = m.think_open or ""
                if self._buf.startswith(think_open):
                    self._buf = self._buf[len(think_open):]
                    self._state = self._THINK
                    continue
                if think_open.startswith(self._buf):
                    break  # wait for more characters to disambiguate <think>
                self._state = self._CONTENT
                continue

            if self._state == self._THINK:
                if m.strip_reasoning_newlines and not self._reasoning_started:
                    stripped = self._buf.lstrip("\n")
                    if not stripped:
                        self._buf = ""
                        break
                    self._buf = stripped
                watch = tuple(x for x in (m.think_close, *self._stop_tokens) if x)
                found = _find_earliest(self._buf, watch)
                if found is not None:
                    pos, marker = found
                    chunk = self._buf[:pos]
                    if m.strip_reasoning_newlines:
                        chunk = chunk.rstrip("\n")
                    self._record(deltas, DELTA_REASONING, chunk)
                    self._buf = self._buf[pos + len(marker):]
                    if marker == m.think_close:
                        self._state = self._BETWEEN if m.response_open else self._CONTENT
                    else:
                        self._state = self._DONE
                    continue
                hold_chars = "\n" if m.strip_reasoning_newlines else ""
                flush_n = _safe_flush_len(self._buf, watch, hold_trailing_chars=hold_chars)
                if flush_n <= 0:
                    break
                self._record(deltas, DELTA_REASONING, self._buf[:flush_n])
                self._buf = self._buf[flush_n:]
                break

            if self._state == self._BETWEEN:
                watch = tuple(x for x in (m.response_open, *m.tool_markers, *self._stop_tokens) if x)
                found = _find_earliest(self._buf, watch)
                if found is not None:
                    pos, marker = found
                    self._buf = self._buf[pos + len(marker):]
                    if marker == m.response_open:
                        self._state = self._CONTENT
                    elif marker in m.tool_markers:
                        self._state = self._IN_TOOL
                    else:
                        self._state = self._DONE
                    continue
                # In between explicit channels (e.g. Kimi XTML): hold back without emitting raw markers.
                break

            if self._state == self._CONTENT:
                if m.strip_content_leading and not self._content_started:
                    stripped = self._buf.lstrip(m.strip_content_leading)
                    if not stripped:
                        self._buf = ""
                        break
                    self._buf = stripped
                watch = tuple(x for x in (*m.tool_markers, m.response_close, *self._stop_tokens) if x)
                found = _find_earliest(self._buf, watch)
                if found is not None:
                    pos, marker = found
                    chunk = self._buf[:pos]
                    if m.strip_content_trailing:
                        chunk = chunk.rstrip(m.strip_content_trailing)
                    self._record(deltas, DELTA_CONTENT, chunk)
                    self._buf = self._buf[pos + len(marker):]
                    if marker in m.tool_markers:
                        self._state = self._IN_TOOL
                    elif marker == m.response_close:
                        self._state = self._BETWEEN
                    else:
                        self._state = self._DONE
                    continue
                flush_n = _safe_flush_len(self._buf, watch, hold_trailing_chars=m.strip_content_trailing)
                if flush_n <= 0:
                    break
                self._record(deltas, DELTA_CONTENT, self._buf[:flush_n])
                self._buf = self._buf[flush_n:]
                break
        return deltas


class StreamSink:
    """Thread-safe sink connecting the engine worker thread's ``on_delta`` to
    the ``aiohttp`` event loop's SSE writer, tracking ``emitted_to_client``."""

    def __init__(
        self,
        emitter: IncrementalDeltaEmitter,
        loop: asyncio.AbstractEventLoop,
        queue: "asyncio.Queue[StreamDelta]",
    ) -> None:
        self.emitter = emitter
        self._loop = loop
        self._queue = queue
        self._emitted = threading.Event()
        self._lock = threading.Lock()
        self._closed = False

    def on_tokens(self, token_ids: Sequence[int]) -> None:
        """Called on the engine worker thread for each arrived token-id chunk."""
        with self._lock:
            if self._closed:
                return
            deltas = self.emitter.feed_tokens(token_ids)
            if not deltas:
                return
            # Commit the emitted_to_client fence BEFORE enqueuing to the event loop
            # so no concurrent failure/abort can ever silently replay after any
            # visible delta has been scheduled for transmission.
            self._emitted.set()
            for delta in deltas:
                try:
                    self._loop.call_soon_threadsafe(self._queue.put_nowait, delta)
                except RuntimeError:
                    return

    def on_reset(self) -> None:
        """Reset buffered emitter state before a pre-emit retry/migration."""
        with self._lock:
            if not self._emitted.is_set():
                self.emitter.reset()

    def emitted(self) -> bool:
        """True once at least one client-visible content/reasoning delta has been committed."""
        return self._emitted.is_set()

    def close(self) -> None:
        """Stop forwarding further deltas (e.g. after client disconnect)."""
        with self._lock:
            self._closed = True


# ------------------------------------------------------------------ SSE writers
class ChatStreamWriter:
    """Incremental SSE writer for OpenAI ``/v1/chat/completions``."""

    def __init__(self, *, completion_id: str | None = None) -> None:
        self.completion_id = completion_id or f"chatcmpl-{secrets.token_hex(8)}"
        self.started = False
        self.emitted_reasoning = ""
        self.emitted_content = ""

    def emit_delta(self, delta: StreamDelta) -> bytes:
        payload: dict[str, Any] = {}
        if not self.started:
            payload["role"] = "assistant"
            self.started = True
        if delta.kind == DELTA_REASONING:
            payload["reasoning_content"] = delta.text
            self.emitted_reasoning += delta.text
        else:
            payload["content"] = delta.text
            self.emitted_content += delta.text
        chunk = {
            "id": self.completion_id,
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": payload, "finish_reason": None}],
        }
        return b"data: " + json.dumps(chunk).encode() + b"\n\n"

    def finish(self, result: dict[str, Any]) -> bytes:
        choice = result["choices"][0]
        message = choice["message"]
        chunks: list[bytes] = []
        cid = result.get("id") or self.completion_id

        final_reasoning = message.get("reasoning_content")
        if isinstance(final_reasoning, str) and final_reasoning.startswith(self.emitted_reasoning):
            rem = final_reasoning[len(self.emitted_reasoning):]
            if rem:
                chunks.append(self._chunk(cid, {"reasoning_content": rem}, None))
        final_content = message.get("content") or ""
        if isinstance(final_content, str) and final_content.startswith(self.emitted_content):
            rem = final_content[len(self.emitted_content):]
            if rem:
                chunks.append(self._chunk(cid, {"content": rem}, None))

        if message.get("tool_calls"):
            tool_calls = [{"index": i, **call} for i, call in enumerate(message["tool_calls"])]
            chunks.append(self._chunk(cid, {"tool_calls": tool_calls}, None))

        final_delta: dict[str, Any] = {}
        if not self.started:
            final_delta["role"] = "assistant"
            self.started = True
        final_chunk = {
            "id": cid,
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": final_delta, "finish_reason": choice["finish_reason"]}],
            "usage": result.get("usage"),
        }
        chunks.append(b"data: " + json.dumps(final_chunk).encode() + b"\n\n")
        chunks.append(b"data: [DONE]\n\n")
        return b"".join(chunks)

    def _chunk(self, cid: str, delta: dict[str, Any], finish_reason: str | None) -> bytes:
        if not self.started:
            delta = {"role": "assistant", **delta}
            self.started = True
        chunk = {
            "id": cid,
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        return b"data: " + json.dumps(chunk).encode() + b"\n\n"

    def error(self, status: int, exc: BaseException) -> bytes:
        err = {"type": type(exc).__name__, "message": str(exc), "code": status}
        return b"data: " + json.dumps({"error": err}).encode() + b"\n\n"


class ResponsesStreamWriter:
    """Incremental SSE writer for OpenAI ``/v1/responses``."""

    def __init__(self, request_body: dict[str, Any], *, number: int) -> None:
        self._request = request_body
        self._number = number
        self._resp_id = f"resp_yeto_{number}"
        self._created_at = int(time.time())
        self._tag = secrets.token_hex(8)
        self.started = False
        self._output_index = 0
        self._open_kind: str | None = None  # "reasoning" | "message" | None
        self._open_item_id: str | None = None
        self._open_index: int | None = None
        self.emitted_reasoning = ""
        self.emitted_content = ""
        self._reasoning_done = False
        self._message_done = False

    def _base_response(self, *, status: str, output: list[dict[str, Any]],
                       usage: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "id": self._resp_id,
            "object": "response",
            "created_at": self._created_at,
            "status": status,
            "error": None,
            "incomplete_details": None,
            "instructions": self._request.get("instructions"),
            "max_output_tokens": None,
            "max_tool_calls": None,
            "model": self._request.get("model"),
            "output": output,
            "parallel_tool_calls": False,
            "previous_response_id": None,
            "prompt_cache_key": self._request.get("prompt_cache_key"),
            "reasoning": {"effort": "xhigh", "summary": "none"},
            "safety_identifier": None,
            "service_tier": "default",
            "store": False,
            "temperature": None,
            "text": {"format": {"type": "text"}},
            "tool_choice": "auto",
            "tools": self._request.get("tools") or [],
            "top_logprobs": 0,
            "top_p": None,
            "truncation": "disabled",
            "usage": usage or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
            "user": None,
            "metadata": {},
        }

    def _ensure_created(self, events: list[dict[str, Any]]) -> None:
        if not self.started:
            self.started = True
            events.append({"type": "response.created",
                           "response": self._base_response(status="in_progress", output=[])})

    def _close_open(self, events: list[dict[str, Any]], *, final_item: dict[str, Any] | None = None) -> None:
        if self._open_kind is None:
            return
        assert self._open_index is not None and self._open_item_id is not None
        if self._open_kind == "reasoning":
            item = final_item or {
                "type": "reasoning", "id": self._open_item_id, "summary": [],
                "content": [{"type": "reasoning_text", "text": self.emitted_reasoning}],
            }
            events.append({"type": "response.output_item.done", "output_index": self._open_index, "item": item})
            self._reasoning_done = True
        elif self._open_kind == "message":
            text = (final_item["content"][0]["text"]
                    if final_item and final_item.get("content") else self.emitted_content)
            events.append({"type": "response.output_text.done", "item_id": self._open_item_id,
                           "output_index": self._open_index, "content_index": 0, "text": text})
            item = final_item or {
                "type": "message", "id": self._open_item_id, "role": "assistant", "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
            events.append({"type": "response.output_item.done", "output_index": self._open_index, "item": item})
            self._message_done = True
        self._open_kind = None
        self._open_item_id = None
        self._open_index = None

    def emit_delta(self, delta: StreamDelta) -> bytes:
        events: list[dict[str, Any]] = []
        self._ensure_created(events)
        if delta.kind == DELTA_REASONING:
            if self._open_kind != "reasoning":
                self._close_open(events)
                item_id = f"rs_{self._tag}"
                idx = self._output_index
                self._output_index += 1
                self._open_kind, self._open_item_id, self._open_index = "reasoning", item_id, idx
                events.append({"type": "response.output_item.added", "output_index": idx,
                               "item": {"type": "reasoning", "id": item_id, "status": "in_progress",
                                        "summary": [], "content": []}})
            self.emitted_reasoning += delta.text
            events.append({"type": "response.reasoning_text.delta", "item_id": self._open_item_id,
                           "output_index": self._open_index, "content_index": 0, "delta": delta.text})
        else:
            if self._open_kind != "message":
                self._close_open(events)
                item_id = f"msg_{self._tag}"
                idx = self._output_index
                self._output_index += 1
                self._open_kind, self._open_item_id, self._open_index = "message", item_id, idx
                events.append({"type": "response.output_item.added", "output_index": idx,
                               "item": {"type": "message", "id": item_id, "role": "assistant",
                                        "status": "in_progress", "content": []}})
            self.emitted_content += delta.text
            events.append({"type": "response.output_text.delta", "item_id": self._open_item_id,
                           "output_index": self._open_index, "content_index": 0, "delta": delta.text})
        return b"".join(_sse_event(e) for e in events)

    def finish(self, result: dict[str, Any]) -> bytes:
        events: list[dict[str, Any]] = []
        self._ensure_created(events)
        output = copy.deepcopy(result["output"])

        # Align item ids for already-streamed items so output_item.done and response.completed match.
        reasoning_item = next((it for it in output if it["type"] == "reasoning"), None)
        message_item = next((it for it in output if it["type"] == "message"), None)
        if reasoning_item is not None and (self._open_kind == "reasoning" or self._reasoning_done):
            reasoning_item["id"] = f"rs_{self._tag}"
        if message_item is not None and (self._open_kind == "message" or self._message_done):
            message_item["id"] = f"msg_{self._tag}"

        if self._open_kind == "reasoning":
            if reasoning_item is not None:
                final_text = "".join(c.get("text", "") for c in reasoning_item.get("content") or [])
                if final_text.startswith(self.emitted_reasoning):
                    rem = final_text[len(self.emitted_reasoning):]
                    if rem:
                        self.emitted_reasoning += rem
                        events.append({"type": "response.reasoning_text.delta", "item_id": self._open_item_id,
                                       "output_index": self._open_index, "content_index": 0, "delta": rem})
            self._close_open(events, final_item=reasoning_item)
        elif self._open_kind == "message":
            if message_item is not None:
                final_text = "".join(c.get("text", "") for c in message_item.get("content") or [])
                if final_text.startswith(self.emitted_content):
                    rem = final_text[len(self.emitted_content):]
                    if rem:
                        self.emitted_content += rem
                        events.append({"type": "response.output_text.delta", "item_id": self._open_item_id,
                                       "output_index": self._open_index, "content_index": 0, "delta": rem})
            self._close_open(events, final_item=message_item)

        for item in output:
            if item["type"] == "reasoning" and self._reasoning_done:
                continue
            if item["type"] == "message" and self._message_done:
                continue
            idx = self._output_index
            self._output_index += 1
            added = copy.deepcopy(item)
            added["status"] = "in_progress"
            if item["type"] == "function_call":
                added["arguments"] = ""
            events.append({"type": "response.output_item.added", "output_index": idx, "item": added})
            if item["type"] == "function_call":
                events.append({"type": "response.function_call_arguments.delta", "item_id": item["id"],
                               "output_index": idx, "delta": item["arguments"]})
                events.append({"type": "response.function_call_arguments.done", "item_id": item["id"],
                               "output_index": idx, "arguments": item["arguments"]})
            events.append({"type": "response.output_item.done", "output_index": idx, "item": item})

        completed = self._base_response(status="completed", output=output, usage=result["usage"])
        events.append({"type": "response.completed", "response": completed})
        chunks = [_sse_event(e) for e in events]
        chunks.append(b"data: [DONE]\n\n")
        return b"".join(chunks)

    def error(self, status: int, exc: BaseException) -> bytes:
        err = {"type": type(exc).__name__, "message": str(exc), "code": status}
        return b"data: " + json.dumps({"error": err}).encode() + b"\n\n"


class MessagesStreamWriter:
    """Incremental SSE writer for Anthropic ``/v1/messages``."""

    def __init__(self, *, model: str, error_types: dict[int, str]) -> None:
        self._model = model
        self._error_types = error_types
        self._msg_id = f"msg_{secrets.token_hex(8)}"
        self.started = False
        self._block_index = 0
        self._open_kind: str | None = None  # "thinking" | "text" | None
        self._open_index: int | None = None
        self.emitted_reasoning = ""
        self.emitted_content = ""
        self._thinking_done = False
        self._text_done = False

    def _ensure_started(self, events: list[dict[str, Any]], *, message: dict[str, Any] | None = None) -> None:
        if not self.started:
            self.started = True
            usage = (message or {}).get("usage") or {
                "input_tokens": 0, "output_tokens": 0,
                "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
            }
            start = {
                "id": (message or {}).get("id", self._msg_id),
                "type": "message",
                "role": "assistant",
                "model": (message or {}).get("model", self._model),
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {**usage, "output_tokens": 0},
            }
            events.append({"type": "message_start", "message": start})

    def _close_open(self, events: list[dict[str, Any]], *, signature: str | None = None) -> None:
        if self._open_kind is None:
            return
        assert self._open_index is not None
        if self._open_kind == "thinking":
            sig = signature or hashlib.sha256(self.emitted_reasoning.encode("utf-8")).hexdigest()
            events.append({"type": "content_block_delta", "index": self._open_index,
                           "delta": {"type": "signature_delta", "signature": sig}})
            events.append({"type": "content_block_stop", "index": self._open_index})
            self._thinking_done = True
        elif self._open_kind == "text":
            events.append({"type": "content_block_stop", "index": self._open_index})
            self._text_done = True
        self._open_kind = None
        self._open_index = None

    def emit_delta(self, delta: StreamDelta) -> bytes:
        events: list[dict[str, Any]] = []
        self._ensure_started(events)
        if delta.kind == DELTA_REASONING:
            if self._open_kind != "thinking":
                self._close_open(events)
                idx = self._block_index
                self._block_index += 1
                self._open_kind, self._open_index = "thinking", idx
                events.append({"type": "content_block_start", "index": idx,
                               "content_block": {"type": "thinking", "thinking": "", "signature": ""}})
            self.emitted_reasoning += delta.text
            events.append({"type": "content_block_delta", "index": self._open_index,
                           "delta": {"type": "thinking_delta", "thinking": delta.text}})
        else:
            if self._open_kind != "text":
                self._close_open(events)
                idx = self._block_index
                self._block_index += 1
                self._open_kind, self._open_index = "text", idx
                events.append({"type": "content_block_start", "index": idx,
                               "content_block": {"type": "text", "text": ""}})
            self.emitted_content += delta.text
            events.append({"type": "content_block_delta", "index": self._open_index,
                           "delta": {"type": "text_delta", "text": delta.text}})
        return b"".join(_sse_event(e) for e in events)

    def finish(self, result: dict[str, Any]) -> bytes:
        events: list[dict[str, Any]] = []
        self._ensure_started(events, message=result)
        blocks = result["content"]
        thinking_block = next((b for b in blocks if b["type"] == "thinking"), None)
        text_block = next((b for b in blocks if b["type"] == "text"), None)

        if self._open_kind == "thinking":
            if thinking_block is not None:
                final_thinking = thinking_block["thinking"]
                if final_thinking.startswith(self.emitted_reasoning):
                    rem = final_thinking[len(self.emitted_reasoning):]
                    if rem:
                        self.emitted_reasoning += rem
                        events.append({"type": "content_block_delta", "index": self._open_index,
                                       "delta": {"type": "thinking_delta", "thinking": rem}})
                self._close_open(events, signature=thinking_block.get("signature"))
            else:
                self._close_open(events)
        elif self._open_kind == "text":
            if text_block is not None:
                final_text = text_block["text"]
                if final_text.startswith(self.emitted_content):
                    rem = final_text[len(self.emitted_content):]
                    if rem:
                        self.emitted_content += rem
                        events.append({"type": "content_block_delta", "index": self._open_index,
                                       "delta": {"type": "text_delta", "text": rem}})
            self._close_open(events)

        for block in blocks:
            kind = block["type"]
            if kind == "thinking" and self._thinking_done:
                continue
            if kind == "text" and self._text_done:
                continue
            idx = self._block_index
            self._block_index += 1
            if kind == "text":
                opened = {"type": "text", "text": ""}
                deltas = [{"type": "text_delta", "text": block["text"]}]
            elif kind == "thinking":
                opened = {"type": "thinking", "thinking": "", "signature": ""}
                deltas = [{"type": "thinking_delta", "thinking": block["thinking"]},
                          {"type": "signature_delta", "signature": block["signature"]}]
            elif kind == "tool_use":
                opened = {"type": "tool_use", "id": block["id"], "name": block["name"], "input": {}}
                deltas = [{"type": "input_json_delta", "partial_json": json.dumps(block["input"], ensure_ascii=False)}]
            else:
                raise ValueError(f"no Messages stream form for a {kind!r} block")
            events.append({"type": "content_block_start", "index": idx, "content_block": opened})
            events += [{"type": "content_block_delta", "index": idx, "delta": d} for d in deltas]
            events.append({"type": "content_block_stop", "index": idx})

        usage = result["usage"]
        events.append({"type": "message_delta",
                       "delta": {"stop_reason": result["stop_reason"],
                                 "stop_sequence": result.get("stop_sequence")},
                       "usage": {"output_tokens": usage["output_tokens"]}})
        events.append({"type": "message_stop"})
        return b"".join(_sse_event(e) for e in events)

    def error(self, status: int, exc: BaseException) -> bytes:
        payload = {"type": "error", "error": {"type": self._error_types.get(status, "api_error"), "message": str(exc)}}
        return _sse_event(payload)


def make_stream_writer(entry: str, body: dict[str, Any], *, model: str, number: int,
                       messages_error_types: dict[int, str]) -> Any:
    """Create the protocol-specific incremental SSE writer for ``entry``."""
    if entry == "messages":
        return MessagesStreamWriter(model=model, error_types=messages_error_types)
    if entry == "responses":
        return ResponsesStreamWriter(body, number=number)
    return ChatStreamWriter()
