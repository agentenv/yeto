"""Gateway core: entry -> canonical chat -> chain location -> session backend -> entry response (tasks 4.1/4.2).

``SessionBackend`` is the only I/O seam (fake in CPU tests; the Session Server
chat route in production).  Sampling parameters are *signed* gateway config:
a request may repeat them verbatim but never override them.  ``max_chains=1``
is the first-batch Codex assertion (R-D5a): any fork/break invalidates the
trajectory instead of training a second chain.

IR-2/IR-4 wiring (``GatewayConfig.harness_board``, a ``tool_wait.HarnessBoard``
or its actor handle; optional, None by default): when a board is given,
``allow_new_session(member)`` is asked before every ``create_session`` (drain
closes admission -> ``AdmissionClosed``, the caller re-targets or waits for
undrain; the trajectory is *not* invalidated), ``enter_session``/``exit_session``
bracket each backend session, and the session counters are mirrored with
``record_session_mismatch`` / ``record_chain_break(reason)`` so the load sample
sees them.  The records proxy of the engine sampler wires no board: the chain
breaks by reason are in each trajectory's :meth:`Gateway.snapshot`
(``tito_chain_breaks``), which the recorder reads into the round event.

Sidecar calls (``handle(call_class=...)``): a call the harness marks as not a
policy turn (:func:`sidecar_class` reads the request headers: Claude Code's
``x-claude-code-request-class`` of ``compaction``, ``auxiliary`` or
``subagent``, or ``x-yeto-call-class: sidecar``) is sampled by the backend's
``sidecar`` and answered as usual, but it is not located, extends no chain,
writes no record and can trigger no break; it is counted per class with its
tokens (``sidecar_calls`` / ``sidecar_prompt_tokens`` /
``sidecar_completion_tokens`` in the snapshot, only once there is one).  Its
``max_tokens`` may be below the signed value (never above); the other signed
fields are checked as for a policy turn.  Any other header value, or none, is
a policy turn as before.

Retry replay (``GatewayConfig.replay_retries``, off by default; the records
proxy turns it on with context compaction): a harness that lost a reply (an
HTTP timeout, a dropped connection) sends the same request again.  Without
replay that request diverges at the generated message it never received, a
``retry_fork``: a new session that starts from the whole history, which after a
compaction no longer fits the engine's context.  With replay, a request equal to
the history a chain's newest generation answered gets that generation's reply
again (``retry_replays``), without an engine call; one that arrives while the
generation is still running waits for it.  Any other divergence is located as
before.

Fork after compaction (``GatewayConfig.session_compacted``, set by the records
proxy with compaction): any other fork or break from a chain whose backend
session has compacted would open a session from message 0 (past the engine's
window, and a stream the segment join refuses), so it fails closed instead:
the trajectory is invalid (``compaction_fork_lost: <reason>``, counted).
"""
from __future__ import annotations

import asyncio
import copy
import secrets
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from yeto.rl.engine.tool_wait import _call as _board_call
from yeto.rl.engine.tool_wait import _resolve as _board_resolve

from .chains import Chain, ChainBreakReason, ChainRegistry, Locate, LocateKind, SessionMismatch
from .context import ContextProvider, IdentityContextProvider
from .translate import (
    UnsupportedShape,
    chat_to_messages,
    completion_to_chat,
    completion_to_messages,
    completion_to_responses,
    messages_to_messages,
    responses_to_messages,
)

ENTRIES = ("responses", "chat", "messages")
SAMPLING_FIELDS = ("temperature", "top_p", "top_k", "max_tokens", "max_output_tokens", "max_completion_tokens",
                   "logprobs", "top_logprobs", "n", "seed", "frequency_penalty", "presence_penalty", "stop",
                   "stop_sequences")  # stop_sequences: the Messages name of stop
# in the order records.sampling_params reads the signed value
MAX_TOKENS_FIELDS = ("max_tokens", "max_completion_tokens", "max_output_tokens")

# Sidecar calls (module doc): the request headers that mark one, and the classes counted.
CLAUDE_CODE_CLASS_HEADER = "x-claude-code-request-class"
CLAUDE_CODE_SIDECAR_CLASSES = ("compaction", "auxiliary", "subagent")
YETO_CALL_CLASS_HEADER = "x-yeto-call-class"
YETO_SIDECAR = "sidecar"
SIDECAR_CLASSES = (*CLAUDE_CODE_SIDECAR_CLASSES, YETO_SIDECAR)


def sidecar_class(headers: Mapping[str, str]) -> str | None:
    """The sidecar class a request's headers mark (module doc), None for a policy
    turn. Header names and values are case-insensitive; any entry (Responses,
    Chat, Messages) reads them alike."""
    marks = {str(k).lower(): str(v).strip().lower() for k, v in headers.items()}
    claude = marks.get(CLAUDE_CODE_CLASS_HEADER)
    if claude in CLAUDE_CODE_SIDECAR_CLASSES:
        return claude
    return YETO_SIDECAR if marks.get(YETO_CALL_CLASS_HEADER) == YETO_SIDECAR else None


class GatewayError(RuntimeError):
    pass


class SamplingOverrideError(GatewayError):
    pass


class TrajectoryInvalid(GatewayError):
    """Fail closed: the trajectory must be aborted (never a 0 reward)."""


class TrajectoryEnded(GatewayError):
    """The backend ended the trajectory (an infrastructure failure under it, e.g. no
    engine within an engine pool's wait limit): the gateway invalidates it with this
    message, so this call and every later one answer :class:`TrajectoryInvalid`."""


class AdmissionClosed(GatewayError):
    """IR-2: the member is draining; no new session may open (re-target / wait)."""


class SessionBackend(Protocol):
    # Optional: ``async sidecar(trajectory_id, messages, sampling, tools) -> completion``
    # samples a sidecar call without recording it (module doc); without it a sidecar
    # call is refused.
    async def create_session(self, trajectory_id: str) -> str: ...
    async def chat(self, session_id: str, messages: list[dict[str, Any]], sampling: dict[str, Any]) -> dict[str, Any]: ...


@dataclass
class SidecarTally:
    """One trajectory's sidecar calls (module doc) per class, with their tokens."""

    calls: Counter[str] = field(default_factory=Counter)
    prompt_tokens: Counter[str] = field(default_factory=Counter)
    completion_tokens: Counter[str] = field(default_factory=Counter)

    def add(self, call_class: str, usage: Mapping[str, Any] | None) -> None:
        usage = usage or {}
        self.calls[call_class] += 1
        self.prompt_tokens[call_class] += int(usage.get("prompt_tokens") or 0)
        self.completion_tokens[call_class] += int(usage.get("completion_tokens") or 0)

    def snapshot(self) -> dict[str, dict[str, int]]:
        return {"sidecar_calls": dict(self.calls), "sidecar_prompt_tokens": dict(self.prompt_tokens),
                "sidecar_completion_tokens": dict(self.completion_tokens)}


@dataclass
class GatewayConfig:
    model: str
    signed_sampling: dict[str, Any]
    allowed_append_roles: tuple[str, ...] = ("user", "tool")
    keeps_history_reasoning: bool = True
    max_chains: int | None = None  # 1 for the first Codex batch
    context_provider: ContextProvider = field(default_factory=IdentityContextProvider)
    # tool_wait.HarnessBoard (local or actor handle), IR-2/IR-4; optional (module doc)
    harness_board: Any = None
    member: str | None = None  # admission key of the rollout member this gateway targets
    replay_retries: bool = False  # a resent request gets the reply it lost (module doc)
    session_compacted: Callable[[str], bool] | None = None  # backend session id -> has compacted (module doc)
    clamp_request_tokens: bool = False  # remote clients may request fewer tokens as context fills

    @classmethod
    def from_codex_profile(cls, profile_name: str, signed_sampling: dict[str, Any], **overrides: Any) -> "GatewayConfig":
        """Build a config whose ``model`` / ``allowed_append_roles`` / ``keeps_history_reasoning``
        come from the signed codex backend profile (rl-fn-codex-rollout).

        ``keeps_history_reasoning`` cannot be overridden: it is the profile's
        declaration about its fixed TITO template, not a runtime knob.
        """
        if "keeps_history_reasoning" in overrides:
            raise ValueError("keeps_history_reasoning is declared by the codex profile")
        from yeto.rl.codex_backend import stock_codex_backend_profile, stock_codex_keeps_history_reasoning, stock_codex_tito_model

        profile = stock_codex_backend_profile(profile_name)
        overrides.setdefault("model", stock_codex_tito_model(profile_name))
        overrides.setdefault("allowed_append_roles", tuple(profile["tito_allowed_append_roles"]))
        return cls(signed_sampling=signed_sampling, keeps_history_reasoning=stock_codex_keeps_history_reasoning(profile_name), **overrides)


class Gateway:
    def __init__(self, config: GatewayConfig, backend: SessionBackend) -> None:
        self.config = config
        self.backend = backend
        self.registries: dict[str, ChainRegistry] = {}
        self.invalidated: dict[str, str] = {}
        # replay_retries: per (trajectory, chain) the newest generation, as
        # (messages it answered, future of its completion); counted replays per trajectory
        self._generations: dict[tuple[str, int], tuple[int, asyncio.Future[dict[str, Any]]]] = {}
        self._restored_generations: dict[tuple[str, int], tuple[int, dict[str, Any]]] = {}
        self.replays: Counter[str] = Counter()
        self.forks_lost: Counter[str] = Counter()
        self.sidecars: dict[str, SidecarTally] = {}

    def _board(self, method: str, *args: Any) -> Any:
        board = self.config.harness_board
        return None if board is None else _board_resolve(_board_call(board, method, *args))

    def registry(self, trajectory_id: str) -> ChainRegistry:
        return self.registries.setdefault(
            trajectory_id,
            ChainRegistry(allowed_append_roles=self.config.allowed_append_roles, keeps_history_reasoning=self.config.keeps_history_reasoning),
        )

    def _check_sampling(self, body: dict[str, Any], *, sidecar: bool = False) -> dict[str, Any]:
        """The signed sampling for ``body``; ``sidecar``: its max-tokens field may lower
        the signed one (module doc)."""
        signed = self.config.signed_sampling
        sampling = dict(signed)
        for name in SAMPLING_FIELDS:
            if (sidecar or self.config.clamp_request_tokens) and name in MAX_TOKENS_FIELDS and body.get(name) is not None:
                self._lower_max_tokens(sampling, name, body[name])
                continue
            if name in body and name in signed and body[name] != signed[name]:
                raise SamplingOverrideError(f"{name} is a signed sampling field")
            if name in body and name not in signed and body[name] not in (None, False):
                raise SamplingOverrideError(f"{name} may not be set by the harness")
        if body.get("model") not in (None, self.config.model):
            raise SamplingOverrideError("model is fixed by the gateway")
        return sampling

    def _lower_max_tokens(self, sampling: dict[str, Any], name: str, value: Any) -> None:
        """A sidecar call's ``name`` (one of :data:`MAX_TOKENS_FIELDS`) replaces the
        signed max tokens when it is not above them."""
        signed = self.config.signed_sampling
        key = next((k for k in MAX_TOKENS_FIELDS if k in signed), None)
        if key is None:
            raise SamplingOverrideError(f"{name} may not be set by the harness")
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise SamplingOverrideError(f"{name} must be a positive integer, got {value!r}")
        if value > signed[key] and not self.config.clamp_request_tokens:
            raise SamplingOverrideError(f"{name} {value} is above the signed {key} {signed[key]}")
        sampling[key] = min(int(sampling[key]), value)

    async def handle(self, entry: str, body: dict[str, Any], *, trajectory_id: str, compaction_window: bool = False,
                     call_class: str | None = None, tools: list[dict[str, Any]] | None = None,
                     stream_sink: Any = None) -> dict[str, Any]:
        """Answer one model call of ``trajectory_id``. ``call_class``: a sidecar class
        (:func:`sidecar_class`; module doc), None for a policy turn; ``tools``: the
        request's tool schemas in Chat form, rendered into a sidecar call's prompt
        (a policy turn renders the tools the backend has for the trajectory).
        ``stream_sink``: optional incremental SSE sink forwarded to the backend on
        normal policy turns when ``streaming_mode="passthrough"``."""
        if entry not in ENTRIES:
            raise UnsupportedShape(f"unknown entry {entry!r}")
        if trajectory_id in self.invalidated:
            raise TrajectoryInvalid(self.invalidated[trajectory_id])
        if call_class is not None:
            return await self._sidecar(entry, body, trajectory_id, call_class, tools)
        sampling = self._check_sampling(body)
        messages = {"responses": responses_to_messages, "chat": chat_to_messages, "messages": messages_to_messages}[entry](body)
        registry = self.registry(trajectory_id)
        while True:
            try:
                located = registry.locate(messages, compaction_window=compaction_window)
            except SessionMismatch as exc:
                self.invalidated[trajectory_id] = f"tito_session_mismatch: {exc}"
                self._board("record_session_mismatch")
                raise TrajectoryInvalid(self.invalidated[trajectory_id]) from exc
            generation = self._replayable(trajectory_id, messages, located)
            if generation is None:
                break
            try:
                completion = await asyncio.shield(generation)
            except Exception:  # noqa: BLE001 - the first request failed and answered its own error: locate again
                if trajectory_id in self.invalidated:  # it ended the trajectory (an engine outage): so does this one
                    raise TrajectoryInvalid(self.invalidated[trajectory_id]) from None
                continue
            if trajectory_id in self.invalidated:
                raise TrajectoryInvalid(self.invalidated[trajectory_id])
            if self.registries.get(trajectory_id) is not registry:  # forgotten while the first request ran
                raise TrajectoryInvalid(f"trajectory {trajectory_id!r} was forgotten while a request was in flight")
            self.replays[trajectory_id] += 1
            return self._reply(entry, copy.deepcopy(completion))
        if located.kind is LocateKind.continue_:
            chain = located.chain
            assert chain is not None
            registry.extend(chain, messages, located.prefix_len)
        else:
            if located.kind is not LocateKind.first and self.config.max_chains is not None and len(registry.chains) >= self.config.max_chains:
                reason = located.reason.value if located.reason else located.kind.value
                self.invalidated[trajectory_id] = f"chain limit {self.config.max_chains} exceeded: {reason}"
                registry.chain_breaks[reason] += 1
                self._board("record_chain_break", reason)
                raise TrajectoryInvalid(self.invalidated[trajectory_id])
            compacted = self.config.session_compacted
            if located.chain is not None and compacted is not None and compacted(located.chain.session_id):
                reason = located.reason.value if located.reason else located.kind.value
                self.invalidated[trajectory_id] = (f"compaction_fork_lost: {reason} at message {located.prefix_len} "
                                                   f"of chain {located.chain.chain_id}, whose session has compacted")
                registry.chain_breaks[reason] += 1
                self.forks_lost[trajectory_id] += 1
                self._board("record_chain_break", reason)
                raise TrajectoryInvalid(self.invalidated[trajectory_id])
            if self.config.harness_board is not None and not self._board("allow_new_session", self.config.member):
                raise AdmissionClosed(f"member {self.config.member!r} is draining; session for {trajectory_id!r} refused")
            session_id = await self.backend.create_session(trajectory_id)
            self._board("enter_session", session_id, self.config.member)
            chain = registry.open_chain(session_id, messages, located)
            if located.reason is not None:
                self._board("record_chain_break", located.reason.value)
        provided = self.config.context_provider.provide(trajectory_id, chain.chain_id, list(chain.messages))

        def _backend_chat() -> Any:
            if stream_sink is None:
                return self.backend.chat(chain.session_id, provided, sampling)
            return self.backend.chat(chain.session_id, provided, sampling, stream_sink=stream_sink)

        if not self.config.replay_retries:
            completion = await self._ended(trajectory_id, _backend_chat())
            registry.record_generation(chain, dict(completion["choices"][0]["message"]))
            return self._reply(entry, completion)
        key = (trajectory_id, chain.chain_id)
        generation: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        generation.add_done_callback(lambda f: f.cancelled() or f.exception())  # retrieved, never logged
        self._generations[key] = (len(chain.messages), generation)
        try:
            completion = await self._ended(trajectory_id, _backend_chat())
            registry.record_generation(chain, dict(completion["choices"][0]["message"]))
        except BaseException as exc:
            if self._generations.get(key, (0, None))[1] is generation:
                del self._generations[key]
            generation.set_exception(exc if isinstance(exc, Exception) else GatewayError("generation cancelled"))
            raise
        generation.set_result(copy.deepcopy(completion))
        return self._reply(entry, completion)

    async def _sidecar(self, entry: str, body: dict[str, Any], trajectory_id: str, call_class: str,
                       tools: list[dict[str, Any]] | None) -> dict[str, Any]:
        """A sidecar call (module doc): sampled and answered, no chain, no record."""
        if call_class not in SIDECAR_CLASSES:
            raise UnsupportedShape(f"unknown sidecar class {call_class!r}")
        sample = getattr(self.backend, "sidecar", None)
        if sample is None:
            raise GatewayError(f"{type(self.backend).__name__} cannot answer a sidecar call without recording it")
        sampling = self._check_sampling(body, sidecar=True)
        messages = {"responses": responses_to_messages, "chat": chat_to_messages, "messages": messages_to_messages}[entry](body)
        if not messages:
            raise UnsupportedShape("empty message history")
        tally = self.sidecars.setdefault(trajectory_id, SidecarTally())
        completion = await self._ended(trajectory_id, sample(trajectory_id, messages, sampling, list(tools or [])))
        if self.sidecars.get(trajectory_id) is tally:  # not forgotten while it ran
            tally.add(call_class, completion.get("usage"))
        return self._reply(entry, completion)

    async def _ended(self, trajectory_id: str, call: Any) -> Any:
        """``await call``; a :class:`TrajectoryEnded` from the backend invalidates the
        trajectory and is answered as :class:`TrajectoryInvalid`."""
        try:
            return await call
        except TrajectoryEnded as exc:
            self.invalidated.setdefault(trajectory_id, str(exc))
            raise TrajectoryInvalid(self.invalidated[trajectory_id]) from exc

    def _replayable(self, trajectory_id: str, messages: list[dict[str, Any]],
                    located: Locate) -> "asyncio.Future[dict[str, Any]] | None":
        """The newest generation of the located chain when ``messages`` is the
        history it answered (module doc: retry replay), else None."""
        chain: Chain | None = located.chain
        if not self.config.replay_retries or chain is None:
            return None
        entry = self._generations.get((trajectory_id, chain.chain_id))
        if entry is None:
            restored = self._restored_generations.get((trajectory_id, chain.chain_id))
            if restored is not None:
                answered_r, payload_r = restored
                fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
                fut.set_result(copy.deepcopy(payload_r))
                entry = (answered_r, fut)
                self._generations[(trajectory_id, chain.chain_id)] = entry
        if entry is None or entry[0] != len(messages) or located.prefix_len != len(messages):
            return None
        answered, generation = entry
        if generation.done():  # recorded (a failed one is dropped): the request stops before the generated message
            done = located.kind is LocateKind.fork and len(chain.messages) == answered + 1 and chain.generated[-1]
            return generation if done else None
        # running: the chain already holds the request (appended by the first one)
        return generation if located.kind is LocateKind.continue_ and len(chain.messages) == answered else None

    def _reply(self, entry: str, completion: dict[str, Any]) -> dict[str, Any]:
        response_id = secrets.token_hex(8)
        if entry == "responses":
            return completion_to_responses(completion, response_id=response_id)
        if entry == "messages":
            return completion_to_messages(completion, response_id=response_id, model=self.config.model)
        return completion_to_chat(completion)

    def close(self, trajectory_id: str) -> None:
        """End of trajectory: every backend session of its chains leaves ``harness_in_flight``."""
        registry = self.registries.get(trajectory_id)
        if registry is None:
            return
        for chain in registry.chains:
            self._board("exit_session", chain.session_id)

    def forget(self, trajectory_id: str) -> None:
        """Drop the trajectory's chain state (after :meth:`close`; a long-lived gateway would grow)."""
        self.registries.pop(trajectory_id, None)
        self.invalidated.pop(trajectory_id, None)
        self.replays.pop(trajectory_id, None)
        self.forks_lost.pop(trajectory_id, None)
        self.sidecars.pop(trajectory_id, None)
        for key in [k for k in self._generations if k[0] == trajectory_id]:
            del self._generations[key]
        for key in [k for k in self._restored_generations if k[0] == trajectory_id]:
            del self._restored_generations[key]

    def export_session_state(self, trajectory_id: str, session_id: str) -> tuple[int, list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        """Serialize chain messages, generated flags, and gateway bookkeeping for WAL persistence."""
        registry = self.registries.get(trajectory_id)
        chain = None if registry is None else next((c for c in registry.chains if c.session_id == session_id), None)
        chain_id = 0 if chain is None else int(chain.chain_id)
        chain_messages = [] if chain is None else [copy.deepcopy(m) for m in chain.messages]
        chain_generated = [] if chain is None else [{"generated": bool(g)} for g in chain.generated]
        state: dict[str, Any] = {
            "parent_chain": None if chain is None else chain.parent_chain,
            "fork_index": None if chain is None else chain.fork_index,
            "break_reason": None if (chain is None or chain.break_reason is None) else chain.break_reason.value,
            "chain_breaks": {} if registry is None else dict(registry.chain_breaks),
            "session_mismatch": 0 if registry is None else int(registry.session_mismatch),
            "invalidated": self.invalidated.get(trajectory_id),
            "replays": int(self.replays.get(trajectory_id, 0)),
            "forks_lost": int(self.forks_lost.get(trajectory_id, 0)),
        }
        sidecars = self.sidecars.get(trajectory_id)
        if sidecars is not None and sidecars.calls:
            state["sidecars"] = sidecars.snapshot()
        if self.config.replay_retries and chain is not None:
            key = (trajectory_id, chain.chain_id)
            gen_entry = self._generations.get(key)
            if gen_entry is not None and gen_entry[1].done() and not gen_entry[1].cancelled() and gen_entry[1].exception() is None:
                state["last_generation_answered"] = int(gen_entry[0])
                state["last_generation_completion"] = copy.deepcopy(gen_entry[1].result())
            elif key in self._restored_generations:
                answered_r, payload_r = self._restored_generations[key]
                state["last_generation_answered"] = int(answered_r)
                state["last_generation_completion"] = copy.deepcopy(payload_r)
        return chain_id, chain_messages, chain_generated, state

    def restore_trajectory(self, trajectory_id: str, sessions: list[Mapping[str, Any]]) -> None:
        """Rebuild ``ChainRegistry`` and per-trajectory gateway state from WAL session snapshots."""
        registry = ChainRegistry(
            allowed_append_roles=self.config.allowed_append_roles,
            keeps_history_reasoning=self.config.keeps_history_reasoning,
        )
        ordered = sorted(sessions, key=lambda s: int(s.get("chain_id", 0)))
        for entry in ordered:
            chain_id = int(entry.get("chain_id", len(registry.chains)))
            session_id = str(entry["session_id"])
            raw_state = entry.get("gateway_state") if isinstance(entry.get("gateway_state"), Mapping) else {}
            raw_break = raw_state.get("break_reason")
            break_reason = ChainBreakReason(raw_break) if isinstance(raw_break, str) and raw_break else None
            chain = Chain(
                chain_id=chain_id,
                session_id=session_id,
                parent_chain=None if raw_state.get("parent_chain") is None else int(raw_state["parent_chain"]),
                fork_index=None if raw_state.get("fork_index") is None else int(raw_state["fork_index"]),
                break_reason=break_reason,
            )
            messages = list(entry.get("chain_messages") or ())
            raw_generated = list(entry.get("chain_generated") or ())
            for idx, msg in enumerate(messages):
                if idx < len(raw_generated):
                    item = raw_generated[idx]
                    gen = bool(item["generated"]) if isinstance(item, Mapping) and "generated" in item else bool(item)
                else:
                    gen = msg.get("role") == "assistant"
                chain.append(copy.deepcopy(dict(msg)), generated=gen)
            registry.chains.append(chain)
            if isinstance(raw_state.get("chain_breaks"), Mapping):
                registry.chain_breaks = Counter({str(k): int(v) for k, v in raw_state["chain_breaks"].items()})
            if raw_state.get("session_mismatch") is not None:
                registry.session_mismatch = int(raw_state["session_mismatch"])
            if raw_state.get("invalidated"):
                self.invalidated[trajectory_id] = str(raw_state["invalidated"])
            if raw_state.get("replays"):
                self.replays[trajectory_id] = int(raw_state["replays"])
            if raw_state.get("forks_lost"):
                self.forks_lost[trajectory_id] = int(raw_state["forks_lost"])
            if isinstance(raw_state.get("sidecars"), Mapping):
                sc = raw_state["sidecars"]
                self.sidecars[trajectory_id] = SidecarTally(
                    calls=Counter({str(k): int(v) for k, v in (sc.get("sidecar_calls") or {}).items()}),
                    prompt_tokens=Counter({str(k): int(v) for k, v in (sc.get("sidecar_prompt_tokens") or {}).items()}),
                    completion_tokens=Counter({str(k): int(v) for k, v in (sc.get("sidecar_completion_tokens") or {}).items()}),
                )
            if (self.config.replay_retries
                    and raw_state.get("last_generation_answered") is not None
                    and isinstance(raw_state.get("last_generation_completion"), Mapping)):
                self._restored_generations[(trajectory_id, chain_id)] = (
                    int(raw_state["last_generation_answered"]),
                    copy.deepcopy(dict(raw_state["last_generation_completion"])),
                )
        self.registries[trajectory_id] = registry

    def snapshot(self, trajectory_id: str) -> dict[str, Any]:
        snap = self.registry(trajectory_id).snapshot()
        snap["invalidated"] = self.invalidated.get(trajectory_id)
        if self.config.replay_retries:
            snap["retry_replays"] = self.replays[trajectory_id]
        if self.config.session_compacted is not None:
            snap["compaction_fork_lost"] = self.forks_lost[trajectory_id]
        sidecars = self.sidecars.get(trajectory_id)
        if sidecars is not None and sidecars.calls:  # only once there is one (module doc)
            snap.update(sidecars.snapshot())
        return snap
