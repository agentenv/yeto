"""Records backend: the gateway ``SessionBackend`` that samples a ``SamplerEngine``
directly and records every token.

The gateway (:class:`.core.Gateway`) keeps doing what it does for the Miles
session server: Responses/Chat/Messages -> canonical chat, chain location,
signed sampling. This backend replaces the session server behind it:

* one backend session = one append-only token stream (TITO: token in, token
  out). The first turn renders the chat template; a later turn appends only the
  ids of the new messages after the tokens the engine generated, so the
  recorded ids are the ids the engine saw and sampled;
* per token: id, loss mask (1 = sampled by the policy), log-probability, and
  per turn the policy version and the source (:class:`Provenance`; behind an
  engine pool also the engine that served the call, :func:`turn_provenance`, the
  session's calls kept on one engine by its affinity key). The affinity key is
  per records session, not per trajectory: a trajectory whose chain broke or that
  forked a new session on a retry may continue on another engine (a cold prefix
  cache there; the new session's first turn is not marked ``migrated``), and a
  sidecar call carries no key (the pool sends it to the least busy engine). The turn's
  version is the one served across the call (a reload inside it fails the turn
  closed); a live-update engine's completion version; behind a turn switch
  (:mod:`yeto.rl.engine.turn_switch`, where a call may wait at the closed gate
  through a load) the version the switch stamped on the completion, refused
  when it changed inside the call;
* Drift check: each turn compares the stream with a fresh tokenization of
  the full rendering and records the first differing position. The stream is
  what trains; a drift means the template does not reproduce the generated
  text (counted, not fatal);
* one rendering per turn: a turn needs the rendering of the history the last
  turn was sampled on, which is the last turn's own rendering. The session
  keeps it (:class:`_RenderMemo`) with a private copy of the messages, and a
  turn reuses it only when the history is the same, type for type
  (:func:`_same`); otherwise it renders again. Rendering is a pure function of
  the messages and tool schemas, so the ids, masks and counters are the ones
  a second rendering gives (a 262k-token Kimi-K3.1 history costs ~250 ms per
  rendering on one core; with ``render_executor`` set, rendering, encoding,
  parsing and compaction rebuilds run off the event loop);
* optional context compaction (CompactionRL, :mod:`yeto.rl.compaction`): when
  ``C - |h| < T_comp`` the policy writes a summary in the current segment
  (trainable), and the next segment starts from ``system + task + u_resume(S) +
  last k steps`` (``task``: the first user message, verbatim, with
  ``keep_task_message``; cut to ``task_message_max_tokens`` only when it would
  keep the rebuilt context over the trigger). With ``keep_last_step_max_tokens``,
  a rebuild that fits no whole step keeps the last one with its tool output cut.
  The rebuilt context is prompt (mask 0). One training sample per segment, as in
  the Codex bridge.
* R3 rows to the training window (``r3_response_len``): an engine returns one
  routing row per stream position (``[len(prompt) + len(completion) - 1, L_moe,
  top_k]``; GBs at a 1M context), but ``join_turns`` keeps only the first
  ``len(first prompt) + max_response_len - 1`` rows of the last turn. With
  ``r3_response_len`` set to that ``max_response_len`` each turn's rows are cut
  to the window (a copy, so the full array is freed) as soon as the call
  returns; the joined rows are the same. A compaction segment is a sample of
  its own: its window starts at its own first prompt.

Engine pools (a session host's :class:`~yeto.rl.engine.engine_pool.EnginePool`, also
behind a turn switch): besides the session's affinity key above, each recorded turn
carries ``served_at`` (unix seconds the call returned; turns of any other engine
have no such key, and samples never read it). A
call the pool could not place on any engine within its wait limit
(:class:`~yeto.rl.engine.engine_pool.NoHealthyEngine`) ends the trajectory as an
infrastructure failure (:class:`EngineOutage`: the gateway invalidates it, so the
agent is not answered 502 and does not send it again into the same outage). With
``executor`` the blocking engine calls run on that executor instead of the event
loop's default one: a call waiting for an engine holds its thread for minutes, and
with every engine down those waits would take every default thread the trials'
other blocking work needs.

The chat completion carries SGLang's ``meta_info.output_token_logprobs``, so a
Miles session server can also sit behind this backend.
"""

from __future__ import annotations

import asyncio
import contextvars
import copy
import functools
import inspect
import itertools
import json
import threading
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from yeto.rl.compaction import (
    MIN_CUT_TOKENS,
    CompactionConfig,
    extract_summary,
    first_task_message,
    salvage_summary,
    should_compact,
    truncate_middle,
)
from yeto.rl.engine.engine_provenance import TURN_ENGINE_ID, TURN_MIGRATED
from yeto.rl.engine.sampler_engine import (
    FINISH_LENGTH,
    Completion,
    Provenance,
    SamplerEngineError,
    SamplingParams,
    TokenSamplerEngine,
    completion_version,
    routes_calls,
    supports_streaming,
    updates_during_generation,
)
from yeto.rl.engine.turn_switch import turn_switched
from yeto.rl.harness.chat_templates import ChatTemplate, TemplateError, first_difference
from yeto.rl.version_spans import WeightVersionSpans

from .core import GatewayError, TrajectoryEnded

Message = dict[str, Any]

KIND_ACTION = "action"
KIND_SUMMARY = "summary"
# Keep optional offsets in the existing WAL JSON column, outside the public provenance.
_WAL_VERSION_SPANS = "_yeto_weight_version_spans"
# Stands in for the newest messages in a summary request they leave no room in (RecordingBackend._compact).
OMITTED_FROM_SUMMARY = "[output left out: too long for the summary request]"
# counter, and the parse_error after ``context_full: ``, of a summary request that did not fit
COMPACTION_NO_ROOM = "compaction_no_room"


class RecordsMismatch(GatewayError):
    """The stream cannot be continued token-exactly (fail closed)."""


class ContextFull(GatewayError):
    """The prompt leaves no room for a reply within ``max_model_len``."""


class EngineOutage(TrajectoryEnded):
    """No engine took the call within the engine pool's wait limit: the trajectory
    ends as an infrastructure failure (module doc)."""


def _accepts_kwarg(fn: Any, name: str) -> bool:
    """Whether ``fn`` accepts ``name`` as a keyword argument (explicit or via ``**kwargs``)."""
    if not callable(fn):
        return False
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if name in params:
        return params[name].kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _routed_accepts_kwarg(engine: Any, name: str) -> bool:
    """Whether a routing engine (or the pool behind a TurnSwitch) accepts ``name``."""
    if not _accepts_kwarg(getattr(engine, "generate_tokens_routed", None), name):
        return False
    if turn_switched(engine):
        inner = getattr(engine, "engine", None)
        if inner is not None and not _accepts_kwarg(getattr(inner, "generate_tokens_routed", None), name):
            return False
    return True


def _routed_accepts_group_key(engine: Any) -> bool:
    """Whether a routing engine (or the pool behind a TurnSwitch) accepts ``group_key``."""
    return _routed_accepts_kwarg(engine, "group_key")


def _generate_accepts_kwarg(engine: Any, name: str) -> bool:
    """Whether ``engine.generate_tokens`` (and the engine behind a TurnSwitch) accepts ``name``."""
    if not _accepts_kwarg(getattr(engine, "generate_tokens", None), name):
        return False
    if turn_switched(engine):
        inner = getattr(engine, "engine", None)
        if inner is not None and not _accepts_kwarg(getattr(inner, "generate_tokens", None), name):
            return False
    return True


def _no_healthy_engine(error: BaseException) -> bool:
    from yeto.rl.engine.engine_pool import NoHealthyEngine  # noqa: PLC0415 - only an engine pool raises it

    return isinstance(error, NoHealthyEngine)


def _turn_record(turn: TurnRecord) -> dict[str, Any]:
    record = vars(turn).copy()
    if not turn.weight_version_spans:
        record.pop("weight_version_spans", None)
    if record.get("served_at") is None:  # an engine without routing: the records as before
        record.pop("served_at", None)
    return record


def sampling_params(signed: Mapping[str, Any]) -> SamplingParams:
    """Gateway signed sampling (OpenAI field names) -> :class:`SamplingParams`."""
    if int(signed.get("n", 1)) != 1:
        raise GatewayError("the records proxy samples one completion per request (n=1)")
    max_tokens = next((signed[k] for k in ("max_tokens", "max_completion_tokens", "max_output_tokens") if k in signed), None)
    if max_tokens is None:
        raise GatewayError("signed sampling must set max_tokens")
    stop = signed.get("stop") or ()
    return SamplingParams(
        max_tokens=int(max_tokens), temperature=float(signed.get("temperature", 1.0)),
        top_p=float(signed.get("top_p", 1.0)), top_k=int(signed.get("top_k", -1)),
        seed=None if signed.get("seed") is None else int(signed["seed"]),
        stop=(stop,) if isinstance(stop, str) else tuple(stop),
        repetition_penalty=float(signed.get("repetition_penalty", 1.0)),
        frequency_penalty=float(signed.get("frequency_penalty", 0.0)),
        presence_penalty=float(signed.get("presence_penalty", 0.0)),
    ).check()


@dataclass
class TurnRecord:
    """One engine call. ``prompt_added``: mask-0 ids appended before it;
    ``completion``: the sampled ids (mask 1, stop token included when the
    engine returned it). ``stop_added``: a stop token the engine did not
    return, added with mask 0. ``render_diff``: first position where the
    stream differs from a fresh tokenization (None: aligned). ``parse_error``:
    the policy failed after this completion: the completion is not valid
    model output for the template (HTTP 400), or the next prompt no longer
    fits the context (``context_full: ...``, HTTP 409).  The sampled ids stay
    in the stream."""

    turn: int
    kind: str
    prompt_added: tuple[int, ...]
    completion: tuple[int, ...]
    logprobs: tuple[float, ...]
    finish_reason: str
    policy_version: int | None
    provenance: dict[str, str]
    stop_added: tuple[int, ...] = ()
    render_diff: int | None = None
    parse_error: str | None = None
    # engine rollout arrays (None without them): top-K ``[len(completion), K]``,
    # R3 ``[len(prompt) + len(completion) - 1, L_moe, top_k]``; only the newest
    # turn of a segment keeps its R3 (it covers every earlier position)
    top_ids: Any = None
    top_logprobs: Any = None
    routed_experts: Any = None
    routed_experts_cut: bool = False  # only the training window's rows (RecordingBackend.r3_response_len)
    # unix seconds the engine call returned; an engine pool's calls only (None: not recorded,
    # and left out of the records)
    served_at: float | None = None
    # generated (loss_mask == 1) tokens inside the template's reasoning block (0 for non-thinking models)
    thinking_tokens: int = 0
    weight_version_spans: WeightVersionSpans = ()


@dataclass
class Segment:
    """One training sample. Context = ``head + history[base:]``; ``n_context``:
    context messages through the last generated assistant message."""

    index: int
    head: list[Message]
    base: int
    token_ids: list[int] = field(default_factory=list)
    loss_mask: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    turns: list[TurnRecord] = field(default_factory=list)
    n_context: int = 0
    last_stop: str | None = None  # stop token text of the last turn (None: not returned)
    last_finish: str | None = None
    kept_steps: int | None = None
    summary_ok: bool | None = None
    # the summary the segment ends with hit its max_tokens without a closed <summary> tag (None: no summary)
    summary_truncated: bool | None = None
    # rebuilt context (index > 0; None on the first segment): the task message was cut
    # (None: no task message kept), the kept last step's tool output was cut
    task_truncated: bool | None = None
    last_step_truncated: bool | None = None

    def extend(self, ids: Sequence[int], *, mask: int, logprobs: Sequence[float] | None = None) -> None:
        self.token_ids.extend(int(t) for t in ids)
        self.loss_mask.extend([mask] * len(ids))
        self.logprobs.extend([0.0] * len(ids) if logprobs is None else [float(x) for x in logprobs])

    def sample(self) -> dict[str, Any]:
        return {"segment": self.index, "token_ids": list(self.token_ids), "loss_mask": list(self.loss_mask),
                "logprobs": list(self.logprobs), "kept_steps": self.kept_steps, "summary_ok": self.summary_ok,
                "summary_truncated": self.summary_truncated,
                "task_truncated": self.task_truncated, "last_step_truncated": self.last_step_truncated,
                "turns": [_turn_record(t) for t in self.turns]}


@dataclass(frozen=True)
class _Prompt:
    """Ids to append before the next sample. ``stop``: a stop token the engine
    ended on but did not return (mask 0); ``tail``: the new messages (mask 0);
    ``render_diff``: drift position (None: aligned or not checked);
    ``prefill_dropped``: the history form omits the last generation prompt's
    prefill. Both are counted when the prompt is sampled (:meth:`RecordingBackend._sample`),
    not when it is built: a compaction turn builds prompts it never samples."""

    stop: tuple[int, ...]
    tail: tuple[int, ...]
    render_diff: int | None = None
    prefill_dropped: bool = False

    def __len__(self) -> int:
        return len(self.stop) + len(self.tail)


@dataclass(frozen=True)
class _RenderMemo:
    """The last generation-prompt rendering of a session: ``text`` =
    ``render(context, tools=tools, add_generation_prompt=True)``; ``context``
    and ``tools`` are private copies (the caller's messages may change later)."""

    context: list[Message]
    tools: list[Message] | None
    text: str

    def leads(self, context: Sequence[Message], tools: Sequence[Message] | None) -> bool:
        """The memo's messages are the first messages of ``context`` and its tools
        are ``tools``, type for type (:func:`_same`)."""
        return (len(self.context) <= len(context) and _same(tools, self.tools)
                and all(_same(a, b) for a, b in zip(self.context, context)))

    @classmethod
    def after(cls, lead: _RenderMemo | None, context: Sequence[Message], tools: Sequence[Message] | None,
              text: str) -> _RenderMemo:
        """The memo of ``context``'s rendering; ``lead`` (one that :meth:`leads` it)
        gives the copies of its messages, so only the new messages are copied."""
        if lead is None:
            return cls(copy.deepcopy(list(context)), copy.deepcopy(None if tools is None else list(tools)), text)
        return cls(lead.context + copy.deepcopy(list(context[len(lead.context):])), lead.tools, text)


_SCALARS = (str, int, bool, type(None), bytes)


def _same(a: Any, b: Any) -> bool:
    """Structural equality that also compares types and dict key order (``True``
    is not ``1``, ``(1,)`` is not ``[1]``, ``-0.0`` is not ``0.0``): equal values
    render to the same text. Other types are never the same (render again)."""
    kind = type(a)
    if kind is not type(b):
        return False
    if kind is dict:
        return len(a) == len(b) and all(_same(ka, kb) and _same(va, vb)
                                        for (ka, va), (kb, vb) in zip(a.items(), b.items()))
    if kind is list or kind is tuple:
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if kind is float:
        return repr(a) == repr(b)
    return kind in _SCALARS and a == b


def turn_provenance(engine: Any, route: Any, *, sampler_id: str, sampling: SamplingParams) -> dict[str, str]:
    """The source record of one turn: ``Provenance.to_record()`` of the engine; for a
    call an engine pool routed (``route``: its ``engine_pool.Route``), of the engine
    that served it, plus its ``engine_id`` and ``migrated`` ``"true"`` when the
    session moved to that engine for this call. A single engine's turn has no more
    keys than before."""
    if route is None:
        return Provenance.of(engine.identity, sampler_id=sampler_id, sampling=sampling).to_record()
    record = Provenance.of(route.identity, sampler_id=sampler_id, sampling=sampling).to_record()
    record[TURN_ENGINE_ID] = str(route.engine_id)
    if route.migrated:
        record[TURN_MIGRATED] = "true"
    return record


def _first_difference(a: list[int], b: Sequence[int]) -> int | None:
    """:func:`first_difference`, the aligned case (every turn without drift) at C speed."""
    return None if a == b else first_difference(a, b)


@dataclass
class _Session:
    trajectory_id: str
    segments: list[Segment]
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    turns: int = 0
    render_memo: _RenderMemo | None = None  # the last _prompt rendering (RecordingBackend._prompt)
    forgotten: bool = False  # RecordingBackend.forget dropped it; a request still in flight stops
    # the first user message of the session's first segment, kept by every rebuilt context
    # (keep_task_message); a private copy taken at the first compaction
    task_message: Message | None = None
    # the key an engine that routes calls keeps the session's calls on one engine by
    affinity: str | None = None
    # optional prompt-group routing key shared by trials of the same prompt group
    group_key: str | None = None
    session_id: str = ""
    # WAL bookkeeping (durable mode only): (segment_index, turn_index) -> (stop_added, parse_error)
    _persisted_turns: dict[tuple[int, int], tuple[tuple[int, ...], str | None]] = field(default_factory=dict)


def _common_prefix(a: str, b: str) -> str:
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return a[:n]


def _atomic_step_starts(messages: Sequence[Message]) -> list[int]:
    """Indexes of the assistant messages (a step = assistant + its tool outputs)."""
    return [i for i, m in enumerate(messages) if m.get("role") == "assistant"]


class RecordingBackend:
    """``SessionBackend`` over a :class:`TokenSamplerEngine` (module doc)."""

    executor: Any = None  # the engine calls' executor (None: the event loop's default one)
    render_executor: Any = None  # CPU-bound render/encode/parse executor (None: run inline)
    wal: Any = None  # optional SessionWAL (None: pure in-memory mode)
    progress_table: Any = None  # optional GroupProgressTable (None: fast lane disabled)

    miles_tito: Any = None  # only the SWE Miles session-v2 proxy installs this

    def __init__(self, engine: TokenSamplerEngine, template: ChatTemplate, *, sampler_id: str = "records-proxy",
                 compaction: CompactionConfig | None = None, check_render: bool = True,
                 r3_response_len: int | None = None, executor: Any = None,
                 render_executor: Any = None, wal: Any = None, progress_table: Any = None) -> None:
        if r3_response_len is not None and int(r3_response_len) <= 0:
            raise ValueError("r3_response_len must be positive")
        if not isinstance(engine, TokenSamplerEngine):
            raise TypeError(f"{type(engine).__name__} has no generate_tokens (TokenSamplerEngine)")
        self.engine = engine
        self.template = template
        self.sampler_id = sampler_id
        self.compaction = compaction
        self.check_render = check_render
        self.r3_response_len = None if r3_response_len is None else int(r3_response_len)
        self.executor = executor  # None: the event loop's default executor (module doc)
        self.render_executor = render_executor  # None: run render/encode/parse inline on the event loop
        self.wal = wal  # None: pure in-memory mode (zero WAL I/O)
        self._export_gateway_state: Any = None  # optional hook wired by RecordsProxy when wal is set
        self.progress_table = progress_table
        self.sessions: dict[str, _Session] = {}
        self.tools: dict[str, list[Message]] = {}
        self.counters: dict[str, Counter[str]] = {}
        self.groups: dict[str, str] = {}
        self._groups_lock = threading.Lock()
        self._ids = itertools.count()
        self._next_id = 0

    async def _run_render(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        """Run CPU-bound template rendering/encoding/parsing on ``render_executor``
        when configured, keeping the event loop responsive under 262k-1M histories;
        when ``render_executor`` is None, execute inline."""
        if self.render_executor is None:
            return func(*args, **kwargs)
        call = functools.partial(func, *args, **kwargs)
        return await asyncio.get_running_loop().run_in_executor(
            self.render_executor, functools.partial(contextvars.copy_context().run, call))

    # -------------------------------------------------------------- gateway seam
    def register_group(self, trajectory_id: str, group_key: str | None) -> None:
        """Associate ``trajectory_id`` with a prompt-group routing key (None clears it)."""
        with self._groups_lock:
            if group_key is None:
                self.groups.pop(trajectory_id, None)
            else:
                self.groups[trajectory_id] = str(group_key)

    def declare_tools(self, trajectory_id: str, tools: Sequence[Message] | None) -> None:
        """Tool schemas of a trajectory (rendered into the prompt); fixed once set."""
        tools = list(tools or [])
        known = self.tools.setdefault(trajectory_id, tools)
        if known != tools:
            raise RecordsMismatch("tool schemas changed within a trajectory; the rendered prompt would change")

    async def create_session(self, trajectory_id: str) -> str:
        n = next(self._ids)
        while n < self._next_id or f"rec{n}" in self.sessions:
            n = next(self._ids)
        self._next_id = n + 1
        session_id = f"rec{n}"
        with self._groups_lock:
            group_key = self.groups.get(trajectory_id)
        self.sessions[session_id] = _Session(trajectory_id, [Segment(0, head=[], base=0)],
                                             affinity=f"{trajectory_id}/{session_id}", group_key=group_key,
                                             session_id=session_id)
        self.counters.setdefault(trajectory_id, Counter())
        return session_id

    async def chat(self, session_id: str, messages: list[Message], sampling: dict[str, Any], *,
                   stream_sink: Any = None) -> dict[str, Any]:
        session = self.sessions.get(session_id)
        if session is None:
            raise RecordsMismatch(f"no records session {session_id!r} (the trajectory was forgotten)")
        params = sampling_params(sampling)
        async with session.lock:
            self._check_alive(session)  # forgotten while this request waited for the lock
            segment = session.segments[-1]
            context = segment.head + list(messages[segment.base:])
            pending = await self._run_render(self._prompt, session, segment, context)
            self._check_alive(session)  # forgotten while the prompt rendered
            if self._should_compact(session, segment, pending):
                # Compaction summary turns (KIND_SUMMARY) never stream to the client.
                await self._compact(session, segment, context, params)
                self._check_alive(session)  # forgotten during the summary turn
                segment = session.segments[-1]
                context = segment.head + list(messages[segment.base:])
                pending = await self._run_render(self._prompt, session, segment, context)
                self._check_alive(session)
            elif segment.last_finish == FINISH_LENGTH and self.miles_tito is None:
                raise RecordsMismatch("cannot continue a stream after a length-truncated turn without compaction")
            completion = await self._sample(session, segment, pending, params, kind=KIND_ACTION,
                                            stream_sink=stream_sink)
            segment.n_context = len(context) + 1
            prompt_tokens = len(segment.token_ids) - len(completion.token_ids)
        try:
            if self.miles_tito is None:
                message = await self._run_render(self._parse, completion)
            else:
                from .miles_wire import parse_output

                message = await self._run_render(parse_output, self.miles_tito, completion,
                                                 self.tools.get(session.trajectory_id))
        except TemplateError as exc:  # malformed model output: the policy's failure
            segment.turns[-1].parse_error = str(exc)[:500]
            self._counters(session)["policy_output_errors"] += 1
            raise
        return self._chat_response(session_id, message, completion, prompt_tokens=prompt_tokens)

    def _render_sidecar_prompt(self, messages: list[Message], tools: list[Message]) -> list[int]:
        """Render and encode a sidecar prompt in one worker call (segment_encoding
        requires render and encode to run on the same thread)."""
        if self.miles_tito is not None:
            return list(self._tito_prompt(None, messages, tools).tail)
        text = self.template.render(messages, tools=tools, add_generation_prompt=True)
        return list(self.template.encode(text))

    async def sidecar(self, trajectory_id: str, messages: list[Message], sampling: dict[str, Any],
                      tools: Sequence[Message] | None = None) -> dict[str, Any]:
        """One sidecar call (gateway module doc): ``messages`` rendered with their
        own ``tools``, sampled and parsed like a turn, but nothing is recorded: no
        session, no counter, no tool schemas declared, no compaction."""
        params = sampling_params(sampling)
        prompt = await self._run_render(self._render_sidecar_prompt, list(messages), list(tools or []))
        room = int(self.engine.max_model_len) - len(prompt)
        if room < 1:
            raise ContextFull(f"sidecar prompt has {len(prompt)} tokens; max_model_len is {self.engine.max_model_len}")
        params = params.replace(max_tokens=min(params.max_tokens, room))
        (group,), _ = await self._generate(prompt, params)
        completion = group[0]
        if self.miles_tito is None:
            message = await self._run_render(self._parse, completion)
        else:
            from .miles_wire import parse_output

            message = await self._run_render(parse_output, self.miles_tito, completion, tools)
        return self._chat_response(f"sidecar-{trajectory_id}", message, completion, prompt_tokens=len(prompt))

    async def _generate(self, prompt: list[int], params: SamplingParams, *,
                        affinity: str | None = None, group_key: str | None = None) -> tuple[Any, Any]:
        """``(completions, route)`` of one blocking engine call off the event loop (module
        doc: executor, an engine outage). An engine that routes calls
        (:func:`~yeto.rl.engine.sampler_engine.routes_calls`) gets ``affinity`` (None: a
        sidecar call, the least busy engine) and optionally ``group_key``, ``fast_lane``
        and ``priority`` (from :attr:`progress_table`), and gives the call's route; any
        other engine is called as before (with optional ``priority`` when configured) and
        gives route None."""
        fast_lane = False
        priority: int | None = None
        table = getattr(self, "progress_table", None)
        if table is not None and group_key is not None:
            hint = table.call_hint(group_key, pool_version=self.engine.served_version())
            fast_lane = bool(getattr(hint, "fast_lane", False))
            priority = getattr(hint, "priority", None)
        if routes_calls(self.engine):  # several engines: the session's calls stay on one (prefix cache)
            routed_kw: dict[str, Any] = {"stop_token_ids": self.template.stop_token_ids, "affinity": affinity}
            if group_key is not None and _routed_accepts_group_key(self.engine):
                routed_kw["group_key"] = group_key
            if fast_lane and _routed_accepts_kwarg(self.engine, "fast_lane"):
                routed_kw["fast_lane"] = True
            if priority is not None and _routed_accepts_kwarg(self.engine, "priority"):
                routed_kw["priority"] = int(priority)
            call = functools.partial(self.engine.generate_tokens_routed, [prompt], params, **routed_kw)
        else:
            gen_kw: dict[str, Any] = {"stop_token_ids": self.template.stop_token_ids}
            if priority is not None and _generate_accepts_kwarg(self.engine, "priority"):
                gen_kw["priority"] = int(priority)
            call = functools.partial(self.engine.generate_tokens, [prompt], params, **gen_kw)
        try:
            if self.executor is None:
                result = await asyncio.to_thread(call)
            else:
                # the caller's context goes along, as asyncio.to_thread does
                result = await asyncio.get_running_loop().run_in_executor(
                    self.executor, functools.partial(contextvars.copy_context().run, call))
        except SamplerEngineError as error:
            if _no_healthy_engine(error):
                raise EngineOutage(f"engine_unavailable: {error}"[:600]) from error
            raise
        if routes_calls(self.engine):
            return result.completions, result.route
        return result, None

    async def _generate_stream(self, prompt: list[int], params: SamplingParams, *,
                               affinity: str | None = None, group_key: str | None = None,
                               stream_sink: Any) -> tuple[Any, Any]:
        """Streaming counterpart of :meth:`_generate` for ``passthrough`` SSE.

        Forwards ``stream_sink`` callbacks to ``generate_tokens_stream`` (or
        ``generate_tokens_stream_routed`` on an engine pool) off the event loop."""
        fast_lane = False
        priority: int | None = None
        table = getattr(self, "progress_table", None)
        if table is not None and group_key is not None:
            hint = table.call_hint(group_key, pool_version=self.engine.served_version())
            fast_lane = bool(getattr(hint, "fast_lane", False))
            priority = getattr(hint, "priority", None)
        if routes_calls(self.engine):
            extra: dict[str, Any] = {} if group_key is None else {"group_key": group_key}
            target = self.engine.engine if turn_switched(self.engine) else self.engine
            routed_stream = getattr(target, "generate_tokens_stream_routed", None)
            if fast_lane and _accepts_kwarg(routed_stream, "fast_lane"):
                extra["fast_lane"] = True
            if priority is not None and _accepts_kwarg(routed_stream, "priority"):
                extra["priority"] = int(priority)
            call = functools.partial(
                self.engine.generate_tokens_stream_routed, [prompt], params,
                stop_token_ids=self.template.stop_token_ids, affinity=affinity,
                on_delta=stream_sink.on_tokens, emitted=stream_sink.emitted, on_reset=stream_sink.on_reset,
                **extra)
        elif turn_switched(self.engine):
            stream_kw: dict[str, Any] = {}
            inner_stream = getattr(self.engine.engine, "generate_tokens_stream", None)
            if priority is not None and _accepts_kwarg(inner_stream, "priority"):
                stream_kw["priority"] = int(priority)
            call = functools.partial(
                self.engine.generate_tokens_stream, [prompt], params,
                stop_token_ids=self.template.stop_token_ids,
                on_delta=stream_sink.on_tokens, emitted=stream_sink.emitted, on_reset=stream_sink.on_reset,
                **stream_kw)
        else:
            stream_kw = {}
            if priority is not None and _accepts_kwarg(getattr(self.engine, "generate_tokens_stream", None), "priority"):
                stream_kw["priority"] = int(priority)
            call = functools.partial(
                self.engine.generate_tokens_stream, [prompt], params,
                stop_token_ids=self.template.stop_token_ids, on_delta=stream_sink.on_tokens, **stream_kw)
        try:
            if self.executor is None:
                result = await asyncio.to_thread(call)
            else:
                result = await asyncio.get_running_loop().run_in_executor(
                    self.executor, functools.partial(contextvars.copy_context().run, call))
        except SamplerEngineError as error:
            if _no_healthy_engine(error):
                raise EngineOutage(f"engine_unavailable: {error}"[:600]) from error
            raise
        if routes_calls(self.engine):
            return result.completions, result.route
        return result, None

    # -------------------------------------------------------------- records
    def records(self, trajectory_id: str) -> dict[str, Any]:
        sessions = [(sid, s) for sid, s in self.sessions.items() if s.trajectory_id == trajectory_id]
        return {"trajectory_id": trajectory_id, "template": self.template.spec.name,
                "template_verified": self.template.spec.verified,
                "sessions": [{"session_id": sid, "samples": [seg.sample() for seg in s.segments]} for sid, s in sessions],
                "counters": dict(self.counters.get(trajectory_id, Counter()))}

    def forget(self, trajectory_id: str) -> None:
        """Drop everything recorded for the trajectory (after its records were read)."""
        for session_id in [sid for sid, s in self.sessions.items() if s.trajectory_id == trajectory_id]:
            session = self.sessions.pop(session_id)
            session.forgotten = True
            if routes_calls(self.engine) and session.affinity is not None:
                self.engine.forget(session.affinity)  # the pool's affinity and last route of the session
        self.tools.pop(trajectory_id, None)
        self.counters.pop(trajectory_id, None)
        with self._groups_lock:
            self.groups.pop(trajectory_id, None)

    def forget_group(self, group_key: str) -> None:
        """Drop a finished prompt group's routing state from this backend and the engine pool."""
        key = str(group_key)
        with self._groups_lock:
            for tid in [tid for tid, gk in self.groups.items() if gk == key]:
                self.groups.pop(tid, None)
        if routes_calls(self.engine):
            forget = getattr(self.engine, "forget_group", None)
            if callable(forget):
                forget(key)

    # -------------------------------------------------------------- durable WAL
    def persist_session_wal(self, session_id: str) -> None:
        """Atomically persist one session's metadata, segments, and new/modified turns to WAL."""
        if self.wal is None:
            return
        session = self.sessions.get(session_id)
        if session is None or session.forgotten:
            return
        if callable(self._export_gateway_state):
            chain_id, chain_messages, chain_generated, gateway_state = self._export_gateway_state(
                session.trajectory_id, session_id)
        else:
            chain_id, chain_messages, chain_generated, gateway_state = 0, [], [], {}
        gw = dict(gateway_state)
        gw["backend_counters"] = dict(self.counters.get(session.trajectory_id, Counter()))
        gw["task_message"] = copy.deepcopy(session.task_message)
        gw["session_turns"] = int(session.turns)
        gw["group_key"] = session.group_key
        self.wal.upsert_session(
            session_id,
            trajectory_id=session.trajectory_id,
            chain_id=int(chain_id),
            affinity=session.affinity,
            tools=self.tools.get(session.trajectory_id, ()),
            chain_messages=chain_messages,
            chain_generated=chain_generated,
            gateway_state=gw,
        )
        for seg in session.segments:
            compaction_meta = {
                "kept_steps": seg.kept_steps,
                "summary_ok": seg.summary_ok,
                "summary_truncated": seg.summary_truncated,
                "task_truncated": seg.task_truncated,
                "last_step_truncated": seg.last_step_truncated,
            }
            self.wal.upsert_segment(
                session_id,
                seg.index,
                head=seg.head,
                base_index=seg.base,
                n_context=seg.n_context,
                last_stop=seg.last_stop,
                last_finish=seg.last_finish,
                compaction_meta=compaction_meta,
            )
            for turn in seg.turns:
                key = (int(seg.index), int(turn.turn))
                marker = (tuple(turn.stop_added), turn.parse_error)
                if session._persisted_turns.get(key) != marker:
                    self.wal.record_turn(
                        session_id,
                        int(seg.index),
                        int(turn.turn),
                        kind=turn.kind,
                        prompt_added=turn.prompt_added,
                        stop_added=turn.stop_added,
                        completion=turn.completion,
                        logprobs=turn.logprobs,
                        finish_reason=turn.finish_reason,
                        policy_version=turn.policy_version,
                        provenance=({**turn.provenance, _WAL_VERSION_SPANS: json.dumps(turn.weight_version_spans)}
                                    if turn.weight_version_spans else turn.provenance),
                        render_diff=turn.render_diff,
                        parse_error=turn.parse_error,
                        top_ids=turn.top_ids,
                        top_logprobs=turn.top_logprobs,
                        routed_experts=turn.routed_experts,
                        r3_cut=bool(turn.routed_experts_cut),
                        served_at=turn.served_at,
                    )
                    session._persisted_turns[key] = marker

    async def _persist_session_wal_async(self, session_id: str) -> None:
        if self.wal is None:
            return
        if self.render_executor is not None:
            await asyncio.get_running_loop().run_in_executor(
                self.render_executor, self.persist_session_wal, session_id)
        else:
            await asyncio.to_thread(self.persist_session_wal, session_id)

    async def persist_trajectory_wal(self, trajectory_id: str) -> None:
        """Persist every live session belonging to ``trajectory_id`` to WAL before replying."""
        if self.wal is None:
            return
        sids = [sid for sid, s in list(self.sessions.items()) if s.trajectory_id == trajectory_id and not s.forgotten]
        for sid in sids:
            await self._persist_session_wal_async(sid)

    def restore_session(self, snapshot: Any, *, group_key: str | None = None) -> _Session:
        """Rebuild one :class:`_Session` (segments, token streams, turns, sidecars) from a WAL
        :class:`~yeto.rl.engine.session_wal.SessionSnapshot` (or mapping equivalent)."""
        if isinstance(snapshot, Mapping):
            s_row = snapshot["session"]
            seg_rows = list(snapshot.get("segments") or ())
            turns_by_seg = dict(snapshot.get("turns_by_segment") or {})
        else:
            s_row = snapshot.session
            seg_rows = list(snapshot.segments)
            turns_by_seg = dict(snapshot.turns_by_segment)

        def _get(obj: Any, attr: str, default: Any = None) -> Any:
            return obj.get(attr, default) if isinstance(obj, Mapping) else getattr(obj, attr, default)

        session_id = str(_get(s_row, "session_id"))
        trajectory_id = str(_get(s_row, "trajectory_id"))
        affinity = _get(s_row, "affinity")
        tools = list(_get(s_row, "tools") or ())
        gw_state = _get(s_row, "gateway_state") or {}
        if not isinstance(gw_state, Mapping):
            gw_state = {}
        eff_group = group_key if group_key is not None else gw_state.get("group_key")
        if eff_group is not None:
            eff_group = str(eff_group)
            self.register_group(trajectory_id, eff_group)

        segments: list[Segment] = []
        persisted: dict[tuple[int, int], tuple[tuple[int, ...], str | None]] = {}
        max_turn = -1
        for seg_row in sorted(seg_rows, key=lambda r: int(_get(r, "segment_index", 0))):
            seg_idx = int(_get(seg_row, "segment_index", 0))
            meta = _get(seg_row, "compaction_meta") or {}
            if not isinstance(meta, Mapping):
                meta = {}
            seg = Segment(
                index=seg_idx,
                head=[copy.deepcopy(dict(m)) for m in (_get(seg_row, "head") or ())],
                base=int(_get(seg_row, "base_index", 0)),
                n_context=int(_get(seg_row, "n_context", 0)),
                last_stop=_get(seg_row, "last_stop"),
                last_finish=_get(seg_row, "last_finish"),
                kept_steps=meta.get("kept_steps"),
                summary_ok=meta.get("summary_ok"),
                summary_truncated=meta.get("summary_truncated"),
                task_truncated=meta.get("task_truncated"),
                last_step_truncated=meta.get("last_step_truncated"),
            )
            seg_turns = turns_by_seg.get(seg_idx, turns_by_seg.get(str(seg_idx), ()))
            for t_row in sorted(seg_turns, key=lambda t: int(_get(t, "turn_index", _get(t, "turn", 0)))):
                t_idx = int(_get(t_row, "turn_index", _get(t_row, "turn", 0)))
                max_turn = max(max_turn, t_idx)
                prompt_added = tuple(int(x) for x in (_get(t_row, "prompt_added") or ()))
                stop_added = tuple(int(x) for x in (_get(t_row, "stop_added") or ()))
                completion = tuple(int(x) for x in (_get(t_row, "completion") or ()))
                logprobs = tuple(float(x) for x in (_get(t_row, "logprobs") or ()))
                prov = {str(k): str(v) for k, v in (_get(t_row, "provenance") or {}).items()}
                spans = json.loads(prov.pop(_WAL_VERSION_SPANS)) if _WAL_VERSION_SPANS in prov else (
                    _get(t_row, "weight_version_spans") or ())
                rec = TurnRecord(
                    turn=t_idx,
                    kind=str(_get(t_row, "kind", KIND_ACTION)),
                    prompt_added=prompt_added,
                    completion=completion,
                    logprobs=logprobs,
                    finish_reason=str(_get(t_row, "finish_reason", "stop")),
                    policy_version=_get(t_row, "policy_version"),
                    weight_version_spans=tuple(tuple(span) for span in spans),
                    provenance=prov,
                    stop_added=stop_added,
                    render_diff=_get(t_row, "render_diff"),
                    parse_error=_get(t_row, "parse_error"),
                    top_ids=_get(t_row, "top_ids"),
                    top_logprobs=_get(t_row, "top_logprobs"),
                    routed_experts=_get(t_row, "routed_experts"),
                    routed_experts_cut=bool(_get(t_row, "r3_cut", _get(t_row, "routed_experts_cut", False))),
                    served_at=_get(t_row, "served_at"),
                )
                seg.extend(rec.prompt_added, mask=0)
                seg.extend(rec.completion, mask=1, logprobs=rec.logprobs)
                if rec.stop_added:
                    seg.extend(rec.stop_added, mask=0)
                seg.turns.append(rec)
                persisted[(seg_idx, t_idx)] = (rec.stop_added, rec.parse_error)
            segments.append(seg)
        if not segments:
            segments = [Segment(0, head=[], base=0)]

        saved_turns = int(gw_state.get("session_turns") or 0)
        task_msg = gw_state.get("task_message")
        session = _Session(
            trajectory_id=trajectory_id,
            segments=segments,
            turns=max(saved_turns, max_turn + 1),
            task_message=None if task_msg is None else copy.deepcopy(dict(task_msg)),
            affinity=affinity or f"{trajectory_id}/{session_id}",
            group_key=eff_group,
            session_id=session_id,
            _persisted_turns=persisted,
        )
        self.sessions[session_id] = session
        if session_id.startswith("rec") and session_id[3:].isdigit():
            self._next_id = max(self._next_id, int(session_id[3:]) + 1)
        if tools or trajectory_id not in self.tools:
            self.tools[trajectory_id] = [copy.deepcopy(dict(t)) for t in tools]
        restored_counters = gw_state.get("backend_counters")
        if isinstance(restored_counters, Mapping):
            self.counters[trajectory_id] = Counter({str(k): int(v) for k, v in restored_counters.items()})
        else:
            self.counters.setdefault(trajectory_id, Counter())
        return session

    # -------------------------------------------------------------- internals
    @staticmethod
    def _check_alive(session: _Session) -> None:
        if session.forgotten:
            raise RecordsMismatch(f"trajectory {session.trajectory_id!r} was forgotten while a request was in flight")

    def _counters(self, session: _Session) -> Counter[str]:
        """The trajectory's counters; a forgotten one gets none (RecordsMismatch, no new entry)."""
        self._check_alive(session)
        return self.counters[session.trajectory_id]

    def _tito_prompt(self, segment: Segment | None, context: list[Message], tools: list[Message] | None) -> _Prompt:
        from miles.rollout.session.errors import SessionError
        from miles.rollout.session.linear_trajectory import (
            assert_continuation_roles,
            assert_no_server_message_keys,
        )

        tito = self.miles_tito
        args = dict(tito.chat_template_kwargs, tools=tools or None)
        try:
            if segment is None or not segment.turns:
                assert_no_server_message_keys(context, tito)
                ids = tito.apply_chat_template(context, tokenize=True, add_generation_prompt=True, template_args=args)
                return _Prompt(stop=(), tail=tuple(ids))
            n = segment.n_context
            if len(context) <= n:
                raise RecordsMismatch("no new messages on a continued Miles turn")
            assert_no_server_message_keys(context[n:], tito)
            assert_continuation_roles(context, appended_from=n, fixed_template=tito.FIXED_TEMPLATE)
            # Miles merge_tokens for this family is prefix + additional IDs.
            # Keep the existing prefix in the recorder instead of copying it.
            # Any closer belongs to the NEXT prompt (mask 0), never to the
            # sampled completion. A fork before the cut must not inherit it.
            closer = ()
            if segment.last_finish == FINISH_LENGTH:
                start = len(segment.token_ids) - len(segment.turns[-1].completion)
                closer = tuple(tito.close_truncated_turn(segment.token_ids, start))
            tail = tito.tokenize_additional_messages(context[:n], context, template_args=args)
            return _Prompt(stop=closer, tail=tuple(tail))
        except (SessionError, ValueError, TypeError, KeyError, AssertionError) as exc:
            raise RecordsMismatch(f"Miles TITO rejected the prompt: {exc}") from exc

    def _prompt(self, session: _Session, segment: Segment, context: list[Message]) -> _Prompt:
        """What to append before the next sample (the whole prompt on a segment's first turn)."""
        tools = self.tools.get(session.trajectory_id)
        if self.miles_tito is not None:
            return self._tito_prompt(segment, context, tools)
        memo = session.render_memo
        if memo is not None and not memo.leads(context, tools):
            memo = None  # another history (a new segment, a summary request, an edited history)
        full = self.template.render(context, tools=tools, add_generation_prompt=True)
        try:
            session.render_memo = _RenderMemo.after(memo, context, tools, full)
        except (TypeError, copy.Error, RecursionError):  # not copyable: no memo, the next turn renders again
            session.render_memo = None
        if not segment.turns:
            return _Prompt(stop=(), tail=tuple(self.template.encode(full)))
        if segment.last_finish == FINISH_LENGTH:
            if self.compaction is not None and len(segment.token_ids) >= int(self.engine.max_model_len):
                # cut because the stream reached the engine context, not by the turn's max_tokens:
                # the trajectory ran out of context (as a compacted one that no compaction can help)
                self._context_full(session, segment, f"the stream has {len(segment.token_ids)} tokens after a "
                                                     f"turn cut at max_model_len {self.engine.max_model_len}")
            if self.compaction is None:
                raise RecordsMismatch("cannot continue a stream after a length-truncated turn")
            # Reconstruct the missing stop as masked prompt tokens for a possible summary.
            # chat() still refuses to append another action to this truncated segment.
        if len(context) < segment.n_context:
            raise RecordsMismatch("history is shorter than the recorded stream")
        if memo is not None and len(memo.context) == segment.n_context - 1:
            start = memo.text  # the last turn's rendering of these same messages (module doc)
        else:
            start = self.template.render(context[: segment.n_context - 1], tools=tools, add_generation_prompt=True)
        prefill_dropped = False
        if not full.startswith(start):
            # The generation prompt may end in a template prefill that the history form of the
            # turn omits (Qwen3 enable_thinking=False: ``<think>\n\n</think>\n\n``). The
            # prefill is template text the engine saw as prompt ids, not sampled text: the stream
            # keeps it, and only the turns before it must render unchanged.
            head = self.template.render(context[: segment.n_context - 1], tools=tools, add_generation_prompt=False)
            if not (start.startswith(head) and full.startswith(head)):
                raise RecordsMismatch("the rendering of the earlier turns changed (template rewrites history)")
            start = head + _common_prefix(start[len(head):], full[len(head):])
            prefill_dropped = True
        stop_ids: tuple[int, ...] = ()
        if segment.last_stop is None:  # the engine ended on a stop token but did not return it
            found = sorted((full.find(s, len(start)), s) for s in self.template.spec.stop_tokens)
            found = [(pos, s) for pos, s in found if pos >= 0]
            if not found:
                raise RecordsMismatch("no stop token after the last assistant turn in the rendering")
            pos, stop = found[0]
            stop_ids = tuple(self.template.encode(stop))
        else:
            stop = segment.last_stop
            pos = full.find(stop, len(start))
            if pos < 0:
                raise RecordsMismatch(f"the rendering has no {stop!r} after the last assistant turn")
        tail = tuple(self.template.encode(full[pos + len(stop):]))
        diff = None
        if self.check_render:
            diff = _first_difference([*segment.token_ids, *stop_ids, *tail], self.template.encode(full))
        return _Prompt(stop=stop_ids, tail=tail, render_diff=diff, prefill_dropped=prefill_dropped)

    def _should_compact(self, session: _Session, segment: Segment, pending: _Prompt) -> bool:
        """Compact before this turn (``C - |h| < T_comp``, a step in the segment to summarize).

        A segment is not compacted again when no compaction is left
        (``max_compactions``) or when it already started over the trigger (its
        rebuilt context, even with no kept step, crossed ``C - T_comp``: another
        summary would only repeat every turn). Such a segment runs until the
        context reaches ``C``, then :class:`ContextFull` ends the trajectory (the
        policy's budget, as :meth:`_sample`'s ``max_model_len``)."""
        cfg = self.compaction
        if cfg is None:
            return False
        if not any(t.kind == KIND_ACTION for t in segment.turns):
            return False  # no step to summarize yet
        used = len(segment.token_ids) + len(pending)
        if not should_compact(used, cfg):
            return False
        opened_over = segment.index > 0 and should_compact(len(segment.turns[0].prompt_added), cfg)
        if not opened_over and (cfg.max_compactions is None or len(session.segments) <= cfg.max_compactions):
            return True
        if used >= cfg.context_budget:
            left = "no compaction is left" if not opened_over else "the segment started over the compaction trigger"
            self._counters(session)["context_budget_full"] += 1
            self._context_full(session, segment, f"prompt has {used} tokens; context_budget is "
                                                 f"{cfg.context_budget} and {left}")
        return False

    def _context_full(self, session: _Session, segment: Segment, message: str) -> None:
        """End the trajectory at a full context (raises :class:`ContextFull`): marked
        ``context_full: ...`` on the segment's last sampled turn, as :meth:`_sample`
        does at ``max_model_len`` (the trajectory ran out of context; not a parse failure)."""
        if segment.turns:
            segment.turns[-1].parse_error = f"context_full: {message}"
        self._counters(session)["context_full"] += 1
        raise ContextFull(message)

    async def _compact(self, session: _Session, segment: Segment, context: list[Message],
                       params: SamplingParams) -> None:
        """Summary turn in this segment, then open the next one (CompactionRL eq. 8/9).

        ``history`` is the agent's own messages in this segment's context
        (``messages[segment.base:]``); the next segment keeps the last ``k``
        whole steps (assistant + its tool outputs), ``k`` reduced while the
        rebuilt context would trigger again (as :func:`yeto.rl.compaction.rebuild_context`).
        Its head is ``system + task + u_resume(S)``: ``task`` is the session's first
        user message (``keep_task_message``), cut to ``task_message_max_tokens``
        when the head would trigger with it whole (counter ``task_message_truncated``).
        When no whole step fits and ``keep_last_step_max_tokens`` is set, the last
        step moves into the head with its tool outputs cut to that many tokens in
        all (the assistant message whole; counter ``compaction_last_step_truncated``),
        when that fits; the agent's own copy of the step is then behind ``base``.

        The summary turn samples ``cfg.summary_max_tokens`` (else the turn's
        ``max_tokens`` capped at :data:`~yeto.rl.compaction.DEFAULT_SUMMARY_MAX_TOKENS`).
        When the newest messages leave the engine less room than that (a large
        tool output), they are replaced by a note in the summary request only
        (this segment is not continued); the next segment still
        keeps them verbatim when they fit. The summary is read from the parsed
        reply's content (the response channel; a ``<summary>`` drafted in the
        reasoning does not count); with no content (cut inside the reasoning)
        the reasoning text is kept, ``summary_ok`` False. A reply cut
        at its length, without a closed ``<summary>``, with tool calls (not run)
        or that does not parse still opens the next segment, with ``summary_ok``
        False and a counter. ``summary_ok`` means a complete summary; a reply cut
        at its ``max_tokens`` before one is ``summary_truncated`` (counter
        ``summary_truncated``, apart from ``summary_not_ok``) and the next
        segment resumes from the sections it got to
        (:func:`~yeto.rl.compaction.salvage_summary`)."""
        cfg = self.compaction
        assert cfg is not None
        counters = self._counters(session)
        params = params.replace(max_tokens=cfg.summary_tokens(params.max_tokens))
        request = {"role": "user", "content": cfg.summary_prompt}
        pending = await self._run_render(self._prompt, session, segment, context + [request])
        self._check_alive(session)
        room = int(self.engine.max_model_len) - len(segment.token_ids) - len(pending)
        if room < params.max_tokens and len(context) > segment.n_context:
            newest = [{**m, "content": OMITTED_FROM_SUMMARY} for m in context[segment.n_context:]]
            pending = await self._run_render(self._prompt, session, segment,
                                             context[: segment.n_context] + newest + [request])
            self._check_alive(session)
            counters["summary_newest_omitted"] += 1
        prompt_len = len(segment.token_ids) + len(pending)
        if prompt_len >= int(self.engine.max_model_len):  # nothing left to write the summary in
            counters[COMPACTION_NO_ROOM] += 1
            self._context_full(session, segment, f"{COMPACTION_NO_ROOM}: the summary request has {prompt_len} "
                                                 f"tokens; max_model_len is {self.engine.max_model_len}")
        completion = await self._sample(session, segment, pending, params, kind=KIND_SUMMARY)
        self._check_alive(session)  # forgotten while the engine wrote it
        reply, decoded_fallback = await self._run_render(self._parse_summary, completion)
        self._check_alive(session)
        from_reasoning = False
        if reply is None:
            counters["summary_parse_errors"] += 1
            text = decoded_fallback or ""
        else:
            text = str(reply.get("content") or "")
            if not text.strip():  # cut inside the reasoning: what was written (never a good summary)
                text, from_reasoning = str(reply.get("reasoning_content") or ""), True
            if reply.get("tool_calls"):  # against the request; never run, the agent does not see this turn
                counters["summary_tool_calls"] += 1
        summary, ok = extract_summary(text)
        segment.summary_ok = (ok and bool(summary) and reply is not None and not from_reasoning
                              and not reply.get("tool_calls"))
        # cut at its max_tokens before a complete summary: counted apart from a malformed one, and the
        # next segment resumes from the sections it got to (the turn trains as generated either way)
        segment.summary_truncated = completion.finish_reason == FINISH_LENGTH and not segment.summary_ok
        counters["compactions"] += 1
        if segment.summary_truncated:
            counters["summary_truncated"] += 1
            summary, sections = salvage_summary(text)
            if sections:
                counters["summary_truncated_sections"] += sections
        elif not segment.summary_ok:
            counters["summary_not_ok"] += 1

        tools = self.tools.get(session.trajectory_id)
        task = self._task_message(session, segment, context) if cfg.keep_task_message else None
        head, first, kept, task_cut, step_cut, counter_deltas, no_room_used = await self._run_render(
            self._plan_compacted_segment, segment, context, summary, cfg, tools, task)
        self._check_alive(session)
        counters = self._counters(session)
        for key in counter_deltas:
            counters[key] += 1
        if no_room_used is not None:
            counters[COMPACTION_NO_ROOM] += 1
            self._context_full(session, segment, f"{COMPACTION_NO_ROOM}: the rebuilt context has {no_room_used} "
                                                 f"tokens; max_model_len is {self.engine.max_model_len}")
        session.segments.append(Segment(len(session.segments), head=head, base=segment.base + first, kept_steps=kept,
                                        task_truncated=task_cut,
                                        last_step_truncated=None if cfg.keep_last_step_max_tokens is None
                                        else bool(step_cut)))
        if self.wal is not None and session.session_id:
            await self._persist_session_wal_async(session.session_id)

    def _parse_summary(self, completion: Completion) -> tuple[Message | None, str | None]:
        """Parse a summary completion, or decode its raw text when parsing fails."""
        try:
            return self._parse(completion), None
        except TemplateError:
            return None, self.template.decode(self._strip_stop(completion.token_ids))

    def _plan_compacted_segment(
        self, segment: Segment, context: list[Message], summary: str, cfg: CompactionConfig,
        tools: list[Message] | None, task: Message | None,
    ) -> tuple[list[Message], int, int, bool | None, bool | None, list[str], int | None]:
        """Pure CPU computation of the rebuilt compaction segment's head and kept steps
        (runs on ``render_executor`` so all render+encode probes stay off the event loop
        and on one worker thread for ``segment_encoding``)."""
        systems = list(itertools.takewhile(lambda m: m.get("role") == "system", context))
        resume = {"role": "user", "content": cfg.resume_template.format(summary=summary)}
        history = context[len(segment.head):]
        steps = _atomic_step_starts(history)

        def tokens(rebuilt: list[Message]) -> int:
            return len(self.template.encode(self.template.render(rebuilt, tools=tools, add_generation_prompt=True)))

        counter_deltas: list[str] = []
        head = systems + [resume]
        task_cut: bool | None = None
        if task is not None:
            head, task_cut = systems + [task, resume], False
            if should_compact(tokens(head), cfg):  # the whole task would keep the rebuilt context over the trigger
                short, task_cut = self._cut_message(task, cfg.task_message_max_tokens)
                if task_cut:
                    head = systems + [short, resume]
                    counter_deltas.append("task_message_truncated")
        kept, first, step_cut = 0, len(history), None
        no_room_used: int | None = None
        for k in range(min(cfg.keep_recent_steps, len(steps)), 0, -1):
            if not should_compact(tokens(head + history[steps[-k]:]), cfg):
                kept, first = k, steps[-k]
                break
        else:
            last = self._cut_last_step(history[steps[-1]:]) if steps and cfg.keep_recent_steps else None
            if last is not None and not should_compact(tokens(head + last), cfg):
                head, kept, step_cut = head + last, 1, True  # the step is in the head, the agent's copy behind base
                counter_deltas.append("compaction_last_step_truncated")
            else:
                used = tokens(head)
                if used >= int(self.engine.max_model_len):  # the next segment could not sample a token
                    no_room_used = used
                elif should_compact(used, cfg):  # even k = 0 is over the trigger: _should_compact will not compact it again
                    counter_deltas.append("compaction_rebuild_over_budget")
        return head, first, kept, task_cut, step_cut, counter_deltas, no_room_used

    @staticmethod
    def _task_message(session: _Session, segment: Segment, context: list[Message]) -> Message | None:
        """Keep the initial user instructions together across segment rebuilds."""
        if session.task_message is None and segment.index == 0:
            task = first_task_message(context)
            if task is not None:
                session.task_message = copy.deepcopy(task)
                # Codex sends environment context before the actual user task.
                # Merge only the initial text messages in the rebuilt context.
                initial = []
                for message in context:
                    if message.get("role") == "assistant":
                        break
                    if message.get("role") == "user":
                        initial.append(message.get("content"))
                if len(initial) > 1 and all(isinstance(text, str) for text in initial):
                    session.task_message["content"] = "\n\n".join(initial)
        return session.task_message

    def _cut_message(self, message: Message, max_tokens: int) -> tuple[Message, bool]:
        """``(message, cut)``: a copy with its text content cut in the middle to about
        ``max_tokens`` policy tokens (:func:`~yeto.rl.compaction.truncate_middle`);
        the message itself when it fits or has no text content."""
        content = message.get("content")
        if not isinstance(content, str):
            return message, False
        text, dropped = truncate_middle(content, max_tokens, self.template.text_ids, self.template.decode)
        return ({**message, "content": text}, True) if dropped else (message, False)

    def _cut_last_step(self, step: list[Message]) -> list[Message] | None:
        """The last step (assistant message + its outputs) with the outputs cut to
        ``keep_last_step_max_tokens`` in all, split evenly; the assistant message is
        kept whole. None when the option is off or nothing is cut."""
        cap = self.compaction.keep_last_step_max_tokens if self.compaction is not None else None
        outputs = len(step) - 1
        if cap is None or outputs < 1:
            return None
        each = max(cap // outputs, MIN_CUT_TOKENS)
        cut = [self._cut_message(m, each) for m in step[1:]]
        if not any(was_cut for _, was_cut in cut):
            return None
        return [copy.deepcopy(step[0]), *(copy.deepcopy(m) for m, _ in cut)]

    async def _sample(self, session: _Session, segment: Segment, pending: _Prompt, params: SamplingParams,
                      *, kind: str, stream_sink: Any = None) -> Completion:
        prompt = [*segment.token_ids, *pending.stop, *pending.tail]
        room = int(self.engine.max_model_len) - len(prompt)
        if room < 1:
            message = f"prompt has {len(prompt)} tokens; max_model_len is {self.engine.max_model_len}"
            # The policy filled its own context (a budget, like a token cap): mark it on the last
            # sampled turn so the outer layer trains it as a 0 instead of an infrastructure abort.
            if segment.turns:
                segment.turns[-1].parse_error = f"context_full: {message}"
            self._counters(session)["context_full"] += 1
            raise ContextFull(message)
        params = params.replace(max_tokens=min(params.max_tokens, room))
        version = self.engine.served_version()
        # Compaction summary turns (KIND_SUMMARY) never stream to the client.
        if kind == KIND_ACTION and stream_sink is not None and supports_streaming(self.engine):
            (group,), route = await self._generate_stream(prompt, params, affinity=session.affinity,
                                                          group_key=session.group_key,
                                                          stream_sink=stream_sink)
        else:
            (group,), route = await self._generate(prompt, params, affinity=session.affinity,
                                                   group_key=session.group_key)
        served_at = None if route is None else round(time.time(), 3)  # a pool's call: when it returned
        completion = group[0]
        if updates_during_generation(self.engine):  # a live reload may fall inside the call
            version = completion_version(completion, version, live=True)  # its first token's version
        elif turn_switched(self.engine):  # turn: the call may have waited at the gate through a load
            if completion.final_weight_version not in (None, completion.weight_version):
                raise RecordsMismatch(f"served version changed from {completion.weight_version} to "
                                      f"{completion.final_weight_version} during the turn; one generation "
                                      "must come from one version")
            version = completion_version(completion, version, live=True)  # the version the switch stamped
        elif self.engine.served_version() != version:  # a reload during the call: version unknown
            raise RecordsMismatch(f"served version changed from {version} during the turn; "
                                  "the turn's behavior version is unknown")
        self._check_alive(session)  # forgotten while the engine sampled: nothing more is recorded
        if completion.prompt_token_ids and tuple(completion.prompt_token_ids) != tuple(prompt):
            raise RecordsMismatch("the engine reports other prompt ids than the proxy sent")
        counters = self._counters(session)
        if pending.render_diff is not None:  # drift and prefill of the stream that is sampled (and trained)
            counters["render_drift_turns"] += 1
        if pending.prefill_dropped:
            counters["prefill_dropped_turns"] += 1
        if pending.stop:
            segment.turns[-1].stop_added = pending.stop
            counters["stop_added"] += 1
        segment.extend(pending.stop, mask=0)
        segment.extend(pending.tail, mask=0)
        segment.extend(completion.token_ids, mask=1, logprobs=completion.logprobs)
        last = completion.token_ids[-1] if completion.token_ids else None
        segment.last_stop = None if last is None else self.template.stop_text(last)
        segment.last_finish = completion.finish_reason
        provenance = turn_provenance(self.engine, route, sampler_id=self.sampler_id, sampling=params)
        if segment.turns:
            segment.turns[-1].routed_experts = None  # superseded by this turn's rows
            segment.turns[-1].routed_experts_cut = False
        counter = getattr(self.template, "count_thinking_tokens", None)
        thinking_tokens = int(counter(prompt, completion.token_ids)) if callable(counter) else 0
        segment.turns.append(TurnRecord(
            top_ids=completion.top_logprobs_ids, top_logprobs=completion.top_logprobs,
            routed_experts=completion.routed_experts,
            turn=session.turns, kind=kind, prompt_added=pending.tail, completion=tuple(completion.token_ids),
            logprobs=tuple(completion.logprobs), finish_reason=completion.finish_reason,
            policy_version=version, provenance=provenance, render_diff=pending.render_diff,
            weight_version_spans=getattr(completion, "weight_version_spans", ()),
            served_at=served_at, thinking_tokens=thinking_tokens))
        self._cut_routed_experts(session, segment, segment.turns[-1])
        session.turns += 1
        table = getattr(self, "progress_table", None)
        if table is not None and session.group_key is not None:
            if version is not None:
                table.update_version(session.group_key, int(version), pool_version=self.engine.served_version())
            engine_id = getattr(route, "engine_id", None) if route is not None else None
            if engine_id is not None:
                table.set_primary_engine(session.group_key, engine_id)
        return completion

    def _r3_rows_cap(self, trajectory_id: str, segment: Segment | None = None) -> int | None:
        """Rows of R3 ``join_turns`` can use for the trajectory: its first recorded
        call's prompt + ``r3_response_len`` - 1 (module doc); in a compaction
        segment (index > 0, joined as a sample of its own) the segment's first
        call's prompt instead. None (keep every row) without ``r3_response_len``
        or while that first call is not recorded."""
        if self.r3_response_len is None:
            return None
        if segment is not None and segment.index > 0:
            # a segment's first call appends its whole prompt (no stop token before it)
            return len(segment.turns[0].prompt_added) + self.r3_response_len - 1 if segment.turns else None
        # records() lists sessions in creation order and segments in order: the
        # join's first turn is the first turn of the trajectory's first segment
        first = next((s for s in self.sessions.values() if s.trajectory_id == trajectory_id), None)
        if first is None or not first.segments[0].turns:
            return None
        return len(first.segments[0].turns[0].prompt_added) + self.r3_response_len - 1

    def _cut_routed_experts(self, session: _Session, segment: Segment, record: TurnRecord) -> None:
        rows = record.routed_experts
        cap = self._r3_rows_cap(session.trajectory_id, segment)
        if rows is None or cap is None or len(rows) <= cap:
            return
        record.routed_experts = rows[:cap].copy()  # a copy: the full array is not kept alive
        record.routed_experts_cut = True

    def _strip_stop(self, ids: Sequence[int]) -> list[int]:
        ids = list(ids)
        return ids[:-1] if ids and self.template.stop_text(ids[-1]) is not None else ids

    def _parse(self, completion: Completion) -> Message:
        return self.template.parse(self.template.decode(self._strip_stop(completion.token_ids)))

    @staticmethod
    def _chat_response(session_id: str, message: Message, completion: Completion, *, prompt_tokens: int) -> dict[str, Any]:
        finish = "length" if completion.finish_reason == FINISH_LENGTH else ("tool_calls" if message.get("tool_calls") else "stop")
        n = len(completion.token_ids)
        return {"id": f"chatcmpl-{session_id}", "object": "chat.completion",
                "choices": [{"index": 0, "message": message, "finish_reason": finish,
                             "meta_info": {"output_token_logprobs": [[lp, tid, None] for lp, tid in
                                                                     zip(completion.logprobs, completion.token_ids)],
                                           "prompt_tokens": prompt_tokens, "completion_tokens": n}}],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": n, "total_tokens": prompt_tokens + n}}
