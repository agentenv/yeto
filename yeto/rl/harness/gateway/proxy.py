"""Records proxy: the gateway plus :class:`.records.RecordingBackend`, with an
HTTP shell.

Sits in front of a sampler engine. An agent gets a per-trajectory base URL
(Harbor's built-in codex agent speaks Responses, pi Chat, Claude Code
Anthropic Messages)::

    POST /trajectories                         -> {"trajectory_id", "base_url"}   (control, opt-in)
    POST /t/{tid}/{token}/v1/responses         (Codex; stream:true answers SSE)
    POST /t/{tid}/{token}/v1/chat/completions
    POST /t/{tid}/{token}/v1/messages          (Anthropic Messages; stream:true answers its event stream)
    GET  /t/{tid}/{token}/records              token ids, loss mask, log-probs, source (control, opt-in)
    POST /t/{tid}/{token}/close                (control, opt-in)

Access (threat model: every sandbox on a sampler is hostile to every other):

* each trajectory gets its own random ``token`` (:meth:`RecordsProxy.open`,
  256 bits) and every route under ``/t/{tid}/`` checks it in constant time;
  an unknown trajectory, a wrong token or another trajectory's token answer
  the same 403.  The trajectory id alone (often guessable) grants nothing,
  and a leaked token reaches one trajectory only, until it is forgotten.
* the control routes (create, records, close) are not served unless
  ``app(control=True)`` asks for them (never on a port a sandbox can reach);
  when served they also need a peer in
  ``control_peers`` (default loopback) that came without a forwarding header
  (a tunnel hop); :class:`~.recorder.ProxyTokenRecorder` serves no control
  route at all (it reads records in process), so a sandbox can only call the
  model routes of its own trajectory.
* the deployment's shared path secret (``/k/<secret>/``, recorder) stays as
  a second layer in front of all of this.

The sampling fields stay signed by the gateway (a request may not change them).
Errors fail closed: an invalid trajectory answers 409, an unsupported or
malformed request 400, a body over :data:`MAX_REQUEST_BYTES` 413, a draining
member 503, a failed engine call 502 (nothing is recorded for it, so the agent
may retry the same request), except an engine pool that found no engine within
its wait limit: that ends the trajectory (409, :class:`~.records.EngineOutage`).

Sidecar calls: every model route reads the request headers alike
(:func:`~.core.sidecar_class`); a call marked as a sidecar
(``x-claude-code-request-class`` ``compaction`` / ``auxiliary`` /
``subagent``, or ``x-yeto-call-class: sidecar``) is sampled with its own tool
schemas and answered, but recorded nowhere and counted per class
(:mod:`.core` module doc).

Request size: the agent sends its whole history on every call (with context
compaction it keeps growing past the engine's window), megabytes of JSON at a
262k-token context.  The model routes read their body with their own limit
(:data:`MAX_REQUEST_BYTES`, checked after the token) instead of aiohttp's
``client_max_size``: that one is the root application's, so an app mounted as a
sub-app (the recorder's ``/k/<secret>/`` prefix) would get aiohttp's 1 MiB
default.

With ``compaction`` the gateway replays a lost reply to a resent request
(:class:`~.core.GatewayConfig` ``replay_retries``) and fails closed on any
other fork or break from a session that has compacted (``session_compacted``):
a new session would start from the whole history, past the engine's window.
A request for a forgotten trajectory (a detached or cancelled trial whose body
was still arriving) is refused with 403 (:meth:`RecordsProxy.handle`, and the
route checks the token again after the body), so no state is made again for it.

Keep-alive (with ``compaction``): a compacting call samples a summary and the
next segment's first action in one request, which can outlast the agent's HTTP
idle timeout.  A streamed call still running after :data:`KEEPALIVE_S` gets
its 200 and SSE headers then, and a ``: keep-alive`` comment every
:data:`KEEPALIVE_S` until the reply (SSE comments are ignored by SSE clients);
an error after that point is an SSE ``data: {"error": ...}`` event (its HTTP
status as ``code``).  A call answered within :data:`KEEPALIVE_S` and every
non-streamed call answer as before.  The call goes on if the client leaves
(its resend gets the reply, :class:`~.core.GatewayConfig` ``replay_retries``).

Anthropic Messages (``/v1/messages``, Claude Code): tools are read in the
Anthropic form (:func:`~.translate.messages_tools`), errors answer the
Anthropic error body (``{"type": "error", "error": {"type", "message"}}``,
:data:`MESSAGES_ERROR_TYPES`).  A streamed call is the event sequence
``message_start``, per content block ``content_block_start`` / one
``content_block_delta`` (``text_delta``; ``thinking_delta`` and
``signature_delta``; ``input_json_delta`` with the whole input) /
``content_block_stop``, ``message_delta`` (stop reason, output tokens) and
``message_stop``, written once the reply is complete (no token streaming).
It always keeps alive, compaction or not: a call still running after
:data:`PING_S` gets its 200 then and a ``ping`` event every :data:`PING_S`
until the reply; an error after that point is an ``error`` event.  A call
answered sooner answers its HTTP status (a client's recovery keys on it).
``count_tokens`` is not served (Claude Code estimates instead).
"""

from __future__ import annotations

import asyncio
import copy
import hmac
import ipaddress
import json
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from contextvars import ContextVar
from typing import Any

from yeto.rl.compaction import CompactionConfig
from yeto.rl.engine.sampler_engine import (
    SamplerEngineError,
    TokenSamplerEngine,
    supports_streaming,
)
from yeto.rl.harness.chat_templates import ChatTemplate, TemplateError

from .core import (
    AdmissionClosed,
    Gateway,
    GatewayConfig,
    GatewayError,
    SamplingOverrideError,
    TrajectoryInvalid,
    sidecar_class,
)
from .records import ContextFull, RecordingBackend
from .streaming import (
    STREAMING_BUFFERED,
    STREAMING_MODES,
    STREAMING_PASSTHROUGH,
    IncrementalDeltaEmitter,
    StreamDelta,
    StreamSink,
    make_stream_writer,
)
from .translate import OMITTED_TOOL_TYPES, UnsupportedShape, messages_tools

# The trajectory whose request is being served.  Engine calls run in a thread
# started by ``asyncio.to_thread``, which copies this context: an engine that
# owns no version of its own (verl's rollout) can tag what it saw per trajectory.
CURRENT_TRAJECTORY: ContextVar[str | None] = ContextVar("records_proxy_trajectory", default=None)

Message = dict[str, Any]

TOKEN_BYTES = 32
# Request body limit of the model routes (module doc); about 4M tokens of history.
MAX_REQUEST_BYTES = 64 * 1024**2
# Bodies larger than this (256 KiB) decode JSON on ``render_executor`` when configured.
OFFLOAD_JSON_BYTES = 256 * 1024
_READ_CHUNK = 1 << 20
KEEPALIVE_S = 30.0  # SSE comment interval of a long streamed call with compaction (module doc)
PING_S = 15.0  # ping interval of a long streamed Messages call (module doc)
# Anthropic error type of each status a model route answers (module doc: Anthropic Messages)
MESSAGES_ERROR_TYPES = {400: "invalid_request_error", 403: "permission_error", 409: "invalid_request_error",
                        413: "request_too_large", 502: "api_error", 503: "overloaded_error"}
SSE_HEADERS = {"Content-Type": "text/event-stream", "Cache-Control": "no-cache"}
FORGOTTEN_KEPT = 4096  # forgotten trajectory ids remembered to refuse their late requests
LOOPBACK_PEERS: tuple[str, ...] = ("127.0.0.0/8", "::1/128")
# A request that carries one of these came through a proxy or tunnel hop: its
# socket peer is the hop, not the caller, so it never passes the control check.
FORWARDING_HEADERS = ("Forwarded", "X-Forwarded-For", "X-Forwarded-Host", "X-Real-IP")


class TrajectoryForbidden(GatewayError):
    """Unknown trajectory, wrong token or a control call from outside ``control_peers`` (HTTP 403)."""


class RequestTooLarge(GatewayError):
    """A request body over the model routes' limit (HTTP 413)."""


def _decode_json_bytes(raw: bytes, charset: str) -> Any:
    return json.loads(raw.decode(charset))


async def read_json_body(request: Any, limit: int, *, executor: Any = None,
                         offload_bytes: int = OFFLOAD_JSON_BYTES) -> Any:
    """The request body as JSON, at most ``limit`` bytes (module doc: request size).

    Reads the payload stream itself, so the limit holds however the app is
    mounted; a declared length over the limit is refused before reading. When
    ``executor`` is provided and the payload exceeds ``offload_bytes``, UTF-8
    decoding and ``json.loads`` run on ``executor`` so multi-megabyte histories
    do not stall the event loop."""
    if request.content_length is not None and request.content_length > limit:
        raise RequestTooLarge(f"request body of {request.content_length} bytes exceeds {limit}")
    chunks, size = [], 0
    while chunk := await request.content.read(_READ_CHUNK):
        size += len(chunk)
        if size > limit:
            raise RequestTooLarge(f"request body exceeds {limit} bytes")
        chunks.append(chunk)
    raw = b"".join(chunks)
    charset = request.charset or "utf-8"
    if executor is not None and size > offload_bytes:
        return await asyncio.get_running_loop().run_in_executor(executor, _decode_json_bytes, raw, charset)
    return _decode_json_bytes(raw, charset)


def chat_tools(entry: str, body: dict[str, Any]) -> list[Message]:
    """The request's tool schemas in Chat form (Responses tools are flat,
    Messages tools Anthropic's).  Responses types in :data:`OMITTED_TOOL_TYPES`
    are left out of the prompt."""
    tools = body.get("tools") or []
    if entry == "messages":
        return messages_tools(tools)
    if entry != "responses":
        return list(tools)
    out = []
    for tool in tools:
        if isinstance(tool, dict) and tool.get("type") in OMITTED_TOOL_TYPES:
            continue
        if not isinstance(tool, dict) or tool.get("type") != "function":
            raise UnsupportedShape(f"unsupported tool {tool!r}")
        function = {k: tool[k] for k in ("name", "description", "parameters") if k in tool}
        out.append({"type": "function", "function": function})
    return out


class RecordsProxy:
    """Gateway + records backend for one engine and one chat template."""

    def __init__(self, engine: TokenSamplerEngine, template: ChatTemplate, *, model: str,
                 signed_sampling: dict[str, Any], sampler_id: str = "records-proxy",
                 compaction: CompactionConfig | None = None, max_chains: int | None = None,
                 harness_board: Any = None, member: str | None = None,
                 r3_response_len: int | None = None, engine_executor: Any = None,
                 render_executor: Any = None, streaming_mode: str = STREAMING_BUFFERED,
                 wal: Any = None, progress_table: Any = None, clamp_request_tokens: bool = False) -> None:
        if streaming_mode not in STREAMING_MODES:
            raise ValueError(f"streaming_mode must be one of {STREAMING_MODES}, got {streaming_mode!r}")
        self.streaming_mode = streaming_mode
        self.render_executor = render_executor
        self.wal = wal
        self.backend = RecordingBackend(engine, template, sampler_id=sampler_id, compaction=compaction,
                                        r3_response_len=r3_response_len, executor=engine_executor,
                                        render_executor=render_executor, wal=wal, progress_table=progress_table)
        self.gateway = Gateway(GatewayConfig(
            model=model, signed_sampling=dict(signed_sampling), max_chains=max_chains,
            clamp_request_tokens=clamp_request_tokens,
            keeps_history_reasoning=template.spec.keeps_history_reasoning,
            harness_board=harness_board, member=member, replay_retries=compaction is not None,
            session_compacted=None if compaction is None else self._session_compacted), self.backend)
        if wal is not None:
            self.backend._export_gateway_state = self.gateway.export_session_state
        self.max_request_bytes = MAX_REQUEST_BYTES
        self.keepalive_s: float | None = None if compaction is None else KEEPALIVE_S
        self.ping_s = PING_S
        self._forgotten: OrderedDict[str, None] = OrderedDict()  # under _tokens_lock
        self._calls: set[asyncio.Future[Any]] = set()  # keep-alive calls still running
        self._responses = 0
        self._tokens: dict[str, str] = {}
        self._tokens_lock = threading.Lock()  # open/forget run on several event loops

    def open(self, trajectory_id: str | None = None, *, group_key: str | None = None) -> str:
        """Register a trajectory and give it a fresh random token (module doc); returns its id.

        An id that is already open is refused: a second opener would otherwise
        learn nothing but could still race the first one's state. ``group_key``
        optionally binds the trajectory to a prompt group for pooled routing."""
        trajectory_id = trajectory_id or f"traj-{secrets.token_hex(8)}"
        if "/" in trajectory_id or not trajectory_id:
            raise TrajectoryForbidden(f"bad trajectory id {trajectory_id!r}")
        token = secrets.token_urlsafe(TOKEN_BYTES)
        with self._tokens_lock:
            if trajectory_id in self._tokens:
                raise TrajectoryForbidden(f"trajectory {trajectory_id!r} is already open")
            self._tokens[trajectory_id] = token
            self._forgotten.pop(trajectory_id, None)
        if group_key is not None:
            self.backend.register_group(trajectory_id, group_key)
        return trajectory_id

    def restore_trajectory(
        self,
        trajectory_id: str,
        token: str,
        *,
        sessions: Sequence[Any] = (),
        group_key: str | None = None,
        tools: Sequence[Message] | None = None,
    ) -> str:
        """Restore an active trajectory with its original ``(trajectory_id, token)`` and
        recorded sessions/chains/turns from WAL snapshots.

        Returning agents calling the original ``/t/{trajectory_id}/{token}/v1`` URL
        seamlessly continue their TITO token stream with zero drift."""
        if "/" in trajectory_id or not trajectory_id:
            raise TrajectoryForbidden(f"bad trajectory id {trajectory_id!r}")
        if not isinstance(token, str) or not token:
            raise TrajectoryForbidden("restore_trajectory requires a non-empty proxy token")
        with self._tokens_lock:
            if trajectory_id in self._tokens:
                raise TrajectoryForbidden(f"trajectory {trajectory_id!r} is already open")
            self._tokens[trajectory_id] = token
            self._forgotten.pop(trajectory_id, None)
        if group_key is not None:
            self.backend.register_group(trajectory_id, group_key)
        if tools is not None:
            self.backend.tools[trajectory_id] = [copy.deepcopy(dict(t)) for t in tools]
        gateway_sessions: list[Mapping[str, Any]] = []
        for snap in sessions:
            self.backend.restore_session(snap, group_key=group_key)
            s_row = snap["session"] if isinstance(snap, Mapping) else snap.session
            if isinstance(s_row, Mapping):
                gateway_sessions.append(s_row)
            else:
                gateway_sessions.append({
                    "session_id": s_row.session_id,
                    "chain_id": s_row.chain_id,
                    "chain_messages": s_row.chain_messages,
                    "chain_generated": s_row.chain_generated,
                    "gateway_state": s_row.gateway_state,
                })
        if gateway_sessions:
            self.gateway.restore_trajectory(trajectory_id, gateway_sessions)
        return trajectory_id

    def restore_from_trial_snapshot(self, snapshot: Any, *, group_key: str | None = None) -> str:
        """Convenience wrapper around :meth:`restore_trajectory` for a WAL ``TrialSnapshot``."""
        trial = snapshot["trial"] if isinstance(snapshot, Mapping) else snapshot.trial
        sessions = snapshot.get("sessions", ()) if isinstance(snapshot, Mapping) else snapshot.sessions
        tid = trial["trajectory_id"] if isinstance(trial, Mapping) else trial.trajectory_id
        tok = trial["proxy_token"] if isinstance(trial, Mapping) else trial.proxy_token
        gk = group_key
        if gk is None:
            gk = trial.get("group_key") if isinstance(trial, Mapping) else trial.group_key
        return self.restore_trajectory(str(tid), str(tok), sessions=sessions, group_key=gk)

    def token(self, trajectory_id: str) -> str:
        """The token of an open trajectory (the trainer side only; never logged)."""
        with self._tokens_lock:
            token = self._tokens.get(trajectory_id)
        if token is None:
            raise TrajectoryForbidden("trajectory is not open")
        return token

    def path(self, trajectory_id: str) -> str:
        """``/t/{tid}/{token}``: the prefix of the trajectory's routes."""
        return f"/t/{trajectory_id}/{self.token(trajectory_id)}"

    def authorized(self, trajectory_id: str, token: str) -> bool:
        """Constant-time check of ``token`` against the open trajectory's own token."""
        with self._tokens_lock:
            expected = self._tokens.get(trajectory_id)
        # Compare against a dummy for unknown ids so timing does not tell which ids are open.
        ok = hmac.compare_digest((expected or "\0" * 43).encode(), token.encode())
        return ok and expected is not None

    async def handle(self, entry: str, body: dict[str, Any], *, trajectory_id: str,
                     call_class: str | None = None, stream_sink: Any = None) -> dict[str, Any]:
        """One model call. ``call_class``: the sidecar class of the request
        (:func:`~.core.sidecar_class` of its headers; module doc), None for a policy turn."""
        with self._tokens_lock:
            if trajectory_id in self._forgotten:  # its trial was detached or cancelled meanwhile
                raise TrajectoryForbidden(f"trajectory {trajectory_id!r} was forgotten")
        tools = chat_tools(entry, body)
        if call_class is None:  # a sidecar call renders its own tools; the trajectory's stay fixed
            self.backend.declare_tools(trajectory_id, tools)
        token = CURRENT_TRAJECTORY.set(trajectory_id)
        try:
            try:
                result = await self.gateway.handle(
                    entry, body, trajectory_id=trajectory_id, call_class=call_class,
                    tools=None if call_class is None else tools,
                    stream_sink=stream_sink if call_class is None else None)
            except (TemplateError, ContextFull):
                if self.wal is not None and call_class is None:
                    await self.backend.persist_trajectory_wal(trajectory_id)
                raise
            if self.wal is not None and call_class is None:
                await self.backend.persist_trajectory_wal(trajectory_id)
            return result
        finally:
            CURRENT_TRAJECTORY.reset(token)

    def _session_compacted(self, session_id: str) -> bool:
        session = self.backend.sessions.get(session_id)
        return session is not None and len(session.segments) > 1

    def records(self, trajectory_id: str) -> dict[str, Any]:
        out = self.backend.records(trajectory_id)
        out["gateway"] = self.gateway.snapshot(trajectory_id)
        return out

    def close(self, trajectory_id: str) -> None:
        self.gateway.close(trajectory_id)

    def forget(self, trajectory_id: str) -> None:
        """Drop the trajectory's state in the gateway and the backend (after close and records)."""
        self.gateway.forget(trajectory_id)
        self.backend.forget(trajectory_id)
        with self._tokens_lock:
            self._tokens.pop(trajectory_id, None)
            self._forgotten[trajectory_id] = None
            self._forgotten.move_to_end(trajectory_id)
            while len(self._forgotten) > FORGOTTEN_KEPT:
                self._forgotten.popitem(last=False)

    def forget_group(self, group_key: str) -> None:
        """Drop a finished prompt group's routing state in the backend and engine pool."""
        self.backend.forget_group(group_key)

    # ------------------------------------------------------------------ HTTP
    def app(self, *, public_url: str = "", control: bool = False,
            control_peers: Iterable[str] = LOOPBACK_PEERS) -> Any:
        """The HTTP shell (module doc): the model routes only, unless ``control=True``."""
        from aiohttp import web

        networks = tuple(ipaddress.ip_network(peer, strict=False) for peer in control_peers)

        def control_peer(request: web.Request) -> bool:
            if any(name in request.headers for name in FORWARDING_HEADERS):
                return False
            try:
                address = ipaddress.ip_address((request.remote or "").split("%", 1)[0])
            except ValueError:
                return False
            return any(address in net for net in networks)

        def check(request: web.Request, *, control_route: bool) -> str:
            trajectory_id = request.match_info["tid"]
            if control_route and not control_peer(request):
                raise TrajectoryForbidden("forbidden")
            if not self.authorized(trajectory_id, request.match_info["token"]):
                raise TrajectoryForbidden("forbidden")
            return trajectory_id

        async def create(request: web.Request) -> web.Response:
            if not control_peer(request):
                return _error(403, TrajectoryForbidden("forbidden"))
            trajectory_id = self.open()
            base = public_url or f"{request.scheme}://{request.host}"
            return web.json_response({"trajectory_id": trajectory_id,
                                      "base_url": f"{base}{self.path(trajectory_id)}/v1"})

        def sse(entry: str, body: dict[str, Any], result: dict[str, Any]) -> bytes:
            self._responses += 1
            if getattr(result, "sse", None) is not None:
                return result.sse
            if entry == "messages":
                return _messages_sse(result)
            return _responses_sse(body, result, self._responses) if entry == "responses" else _chat_sse(result)

        async def keepalive_stream(request: web.Request, entry: str, body: dict[str, Any],
                                   call: "asyncio.Future[dict[str, Any]]", interval: float) -> web.StreamResponse:
            """The 200 and SSE headers now, comments (Messages: ping events) until
            the reply (module doc: keep-alive)."""
            beat = _sse_event({"type": "ping"}) if entry == "messages" else b": keep-alive\n\n"
            response = web.StreamResponse(headers=SSE_HEADERS)
            try:
                await response.prepare(request)
                while not (await asyncio.wait({call}, timeout=interval))[0]:
                    await response.write(beat)
                exc = call.exception()
                if exc is None:
                    payload = sse(entry, body, call.result())
                else:
                    status = _status(exc)
                    if status is None:
                        raise exc
                    if entry == "messages":
                        payload = _sse_event(_messages_error(status, exc))
                    else:
                        error = {"type": type(exc).__name__, "message": str(exc), "code": status}
                        payload = b"data: " + json.dumps({"error": error}).encode() + b"\n\n"
                await response.write(payload)
                await response.write_eof()
            except ConnectionError:  # the client left; the call goes on (its resend is replayed)
                pass
            return response

        async def passthrough_stream(request: web.Request, entry: str, body: dict[str, Any],
                                     trajectory_id: str, call_class: str | None,
                                     interval: float | None) -> web.StreamResponse:
            """Incremental SSE passthrough (``streaming_mode="passthrough"``).

            Streams safe content/reasoning deltas as engine tokens arrive while
            keeping keep-alive/ping beats alive during prefill, TurnSwitch waits
            and CompactionRL summary turns. TITO accounting stays atomic on the
            backend: partial turns are never recorded."""
            emitter = IncrementalDeltaEmitter(self.backend.template)
            queue: asyncio.Queue[StreamDelta] = asyncio.Queue()
            loop = asyncio.get_running_loop()
            sink = StreamSink(emitter, loop, queue)
            self._responses += 1
            writer = make_stream_writer(entry, body, model=self.gateway.config.model,
                                        number=self._responses, messages_error_types=MESSAGES_ERROR_TYPES)
            beat = _sse_event({"type": "ping"}) if entry == "messages" else b": keep-alive\n\n"
            call = asyncio.ensure_future(self.handle(entry, body, trajectory_id=trajectory_id,
                                                     call_class=call_class, stream_sink=sink))
            self._calls.add(call)
            call.add_done_callback(self._calls.discard)
            call.add_done_callback(lambda f: f.cancelled() or f.exception())
            response: web.StreamResponse | None = None

            async def ensure_prepared() -> web.StreamResponse:
                nonlocal response
                if response is None:
                    response = web.StreamResponse(headers=SSE_HEADERS)
                    await response.prepare(request)
                return response

            async def drain_queue() -> None:
                while True:
                    try:
                        delta = queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    resp = await ensure_prepared()
                    await resp.write(writer.emit_delta(delta))

            try:
                while not call.done():
                    await drain_queue()
                    if call.done():
                        break
                    get_task: asyncio.Task[StreamDelta] = asyncio.ensure_future(queue.get())
                    try:
                        done, _ = await asyncio.wait({call, get_task}, timeout=interval,
                                                     return_when=asyncio.FIRST_COMPLETED)
                        if get_task in done and not get_task.cancelled():
                            delta = get_task.result()
                            resp = await ensure_prepared()
                            await resp.write(writer.emit_delta(delta))
                            await drain_queue()
                        elif not done and interval is not None:
                            resp = await ensure_prepared()
                            await resp.write(beat)
                    finally:
                        if not get_task.done():
                            get_task.cancel()
                            try:
                                await get_task
                            except asyncio.CancelledError:
                                pass
                await drain_queue()
                exc = call.exception()
                if exc is None:
                    result = call.result()
                    if response is None:
                        return web.Response(body=sse(entry, body, result), headers=SSE_HEADERS)
                    payload = writer.finish(result) if writer.started else sse(entry, body, result)
                    await response.write(payload)
                    await response.write_eof()
                    return response
                status = _status(exc)
                if status is None:
                    raise exc
                if response is None:
                    return _error(status, exc, entry)
                await response.write(writer.error(status, exc))
                await response.write_eof()
                return response
            except ConnectionError:
                return response if response is not None else web.StreamResponse(headers=SSE_HEADERS)
            finally:
                sink.close()

        def entry_route(entry: str) -> Any:
            async def route(request: web.Request) -> web.StreamResponse:
                try:
                    trajectory_id = check(request, control_route=False)
                except TrajectoryForbidden as exc:
                    return _error(403, exc, entry)
                try:
                    body = await read_json_body(request, self.max_request_bytes, executor=self.render_executor)
                    if not self.authorized(trajectory_id, request.match_info["token"]):
                        return _error(403, TrajectoryForbidden("forbidden"), entry)  # forgotten while the body arrived
                    if not isinstance(body, dict):
                        raise UnsupportedShape(f"request body must be a JSON object, got {type(body).__name__}")
                    call_class = sidecar_class(request.headers)  # any entry: module doc, sidecar calls
                    keepalive = self.ping_s if entry == "messages" else self.keepalive_s
                    interval = keepalive if body.get("stream") else None
                    if (self.streaming_mode == STREAMING_PASSTHROUGH and body.get("stream")
                            and call_class is None and supports_streaming(self.backend.engine)
                            and IncrementalDeltaEmitter.can_stream(self.backend.template)):
                        return await passthrough_stream(request, entry, body, trajectory_id, call_class, interval)
                    if interval is None:
                        result = await self.handle(entry, body, trajectory_id=trajectory_id, call_class=call_class)
                    else:
                        # a task of its own: the call goes on whatever happens to this handler
                        call = asyncio.ensure_future(self.handle(entry, body, trajectory_id=trajectory_id,
                                                                 call_class=call_class))
                        self._calls.add(call)
                        call.add_done_callback(self._calls.discard)
                        call.add_done_callback(lambda f: f.cancelled() or f.exception())  # a left client's error
                        if not (await asyncio.wait({call}, timeout=interval))[0]:
                            return await keepalive_stream(request, entry, body, call, interval)
                        result = call.result()
                except Exception as exc:  # noqa: BLE001 - mapped to its status, others raise
                    status = _status(exc)
                    if status is None:
                        raise
                    return _error(status, exc, entry)
                if not body.get("stream"):
                    return web.json_response(result)
                return web.Response(body=sse(entry, body, result), headers=SSE_HEADERS)
            return route

        async def records(request: web.Request) -> web.Response:
            try:
                trajectory_id = check(request, control_route=True)
            except TrajectoryForbidden as exc:
                return _error(403, exc)
            data = self.records(trajectory_id)
            if self.render_executor is not None:
                text = await asyncio.get_running_loop().run_in_executor(self.render_executor, _records_dumps, data)
                return web.Response(text=text, content_type="application/json")
            return web.json_response(data, dumps=_records_dumps)

        async def close(request: web.Request) -> web.Response:
            try:
                trajectory_id = check(request, control_route=True)
            except TrajectoryForbidden as exc:
                return _error(403, exc)
            self.close(trajectory_id)
            return web.json_response({"closed": True})

        app = web.Application(client_max_size=MAX_REQUEST_BYTES)
        app.router.add_post("/t/{tid}/{token}/v1/responses", entry_route("responses"))
        app.router.add_post("/t/{tid}/{token}/v1/chat/completions", entry_route("chat"))
        app.router.add_post("/t/{tid}/{token}/v1/messages", entry_route("messages"))  # Claude Code adds ?beta=true
        if control:
            app.router.add_post("/trajectories", create)
            app.router.add_get("/t/{tid}/{token}/records", records)
            app.router.add_post("/t/{tid}/{token}/close", close)
        return app


def _status(exc: BaseException) -> int | None:
    """HTTP status of a model-route failure (module doc); None: not a request failure (raise)."""
    if isinstance(exc, TrajectoryForbidden):
        return 403
    if isinstance(exc, (UnsupportedShape, SamplingOverrideError, TemplateError, json.JSONDecodeError,
                        UnicodeDecodeError)):
        return 400
    if isinstance(exc, RequestTooLarge):
        return 413
    if isinstance(exc, AdmissionClosed):
        return 503
    if isinstance(exc, (TrajectoryInvalid, GatewayError)):
        return 409
    if isinstance(exc, SamplerEngineError):  # upstream timeout / bad reply; nothing recorded, retryable
        return 502
    return None


def _error(status: int, exc: Exception, entry: str = "") -> Any:
    from aiohttp import web

    if entry == "messages":
        return web.json_response(_messages_error(status, exc), status=status)
    return web.json_response({"error": {"type": type(exc).__name__, "message": str(exc)}}, status=status)


def _messages_error(status: int, exc: BaseException) -> dict[str, Any]:
    """The Anthropic error body (module doc: Anthropic Messages)."""
    return {"type": "error", "error": {"type": MESSAGES_ERROR_TYPES.get(status, "api_error"), "message": str(exc)}}


def _responses_sse(request: dict[str, Any], response: dict[str, Any], number: int) -> bytes:
    """Responses API event stream: created, per-item added/(arguments)/done, completed.

    One event per output item, no token streaming.  ``instructions`` echoes the
    request (the client owns its system prompt).
    """
    output = response["output"]
    completed = {
        "id": f"resp_yeto_{number}",
        "object": "response",
        "created_at": int(time.time()),
        "status": "completed",
        "error": None,
        "incomplete_details": None,
        "instructions": request.get("instructions"),
        "max_output_tokens": None,
        "max_tool_calls": None,
        "model": request.get("model"),
        "output": output,
        "parallel_tool_calls": False,
        "previous_response_id": None,
        "prompt_cache_key": request.get("prompt_cache_key"),
        "reasoning": {"effort": "xhigh", "summary": "none"},
        "safety_identifier": None,
        "service_tier": "default",
        "store": False,
        "temperature": None,
        "text": {"format": {"type": "text"}},
        "tool_choice": "auto",
        "tools": request.get("tools") or [],
        "top_logprobs": 0,
        "top_p": None,
        "truncation": "disabled",
        "usage": response["usage"],
        "user": None,
        "metadata": {},
    }
    events: list[dict[str, Any]] = [
        {"type": "response.created", "response": {**completed, "status": "in_progress", "output": []}}]
    for index, item in enumerate(output):
        added = copy.deepcopy(item)
        added["status"] = "in_progress"
        if item["type"] == "function_call":
            added["arguments"] = ""
        events.append({"type": "response.output_item.added", "output_index": index, "item": added})
        if item["type"] == "function_call":
            events.append({"type": "response.function_call_arguments.delta", "item_id": item["id"],
                           "output_index": index, "delta": item["arguments"]})
            events.append({"type": "response.function_call_arguments.done", "item_id": item["id"],
                           "output_index": index, "arguments": item["arguments"]})
        events.append({"type": "response.output_item.done", "output_index": index, "item": item})
    events.append({"type": "response.completed", "response": completed})
    chunks = [f"event: {event['type']}\n".encode() + b"data: " + _canonical_json(event) + b"\n\n"
              for event in events]
    chunks.append(b"data: [DONE]\n\n")
    return b"".join(chunks)


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def _sse_event(event: dict[str, Any]) -> bytes:
    """One named SSE event: the event name is the payload's ``type``."""
    return f"event: {event['type']}\n".encode() + b"data: " + _canonical_json(event) + b"\n\n"


def _messages_sse(message: dict[str, Any]) -> bytes:
    """Anthropic Messages event stream of a whole reply (module doc: Anthropic Messages).

    ``message_start`` carries the message without content and with no output
    tokens yet; ``message_delta`` carries the stop reason and the output tokens."""
    usage = message["usage"]
    start = {**message, "content": [], "stop_reason": None, "stop_sequence": None,
             "usage": {**usage, "output_tokens": 0}}
    events: list[dict[str, Any]] = [{"type": "message_start", "message": start}]
    for index, block in enumerate(message["content"]):
        kind = block["type"]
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
        events.append({"type": "content_block_start", "index": index, "content_block": opened})
        events += [{"type": "content_block_delta", "index": index, "delta": delta} for delta in deltas]
        events.append({"type": "content_block_stop", "index": index})
    events.append({"type": "message_delta",
                   "delta": {"stop_reason": message["stop_reason"], "stop_sequence": message.get("stop_sequence")},
                   "usage": {"output_tokens": usage["output_tokens"]}})
    events.append({"type": "message_stop"})
    return b"".join(_sse_event(event) for event in events)


def _chat_sse(completion: dict[str, Any]) -> bytes:
    """One chunk with the whole message, then ``[DONE]`` (no token streaming)."""
    choice = completion["choices"][0]
    delta = {k: v for k, v in choice["message"].items() if k in ("role", "content", "reasoning_content", "tool_calls")}
    if delta.get("tool_calls"):
        delta["tool_calls"] = [{"index": i, **call} for i, call in enumerate(delta["tool_calls"])]
    chunk = {"id": completion.get("id", "chatcmpl"), "object": "chat.completion.chunk",
             "choices": [{"index": 0, "delta": delta, "finish_reason": choice["finish_reason"]}],
             "usage": completion.get("usage")}
    return b"data: " + json.dumps(chunk).encode() + b"\n\ndata: [DONE]\n\n"


def _records_dumps(value: Any) -> str:
    """JSON of the records with the engine's rollout arrays as nested lists."""
    return json.dumps(value, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v))
