"""Weight switches at turn boundaries (``agentic.weight_switch: turn``).

An agentic engine sampler with ``weight_switch`` ``turn`` loads each release
into the running engine between two model calls of a trajectory, never inside
one. The records proxy calls the engine through a :class:`TurnSwitch` (its
``engine``), and the follower loads every release through
:meth:`TurnSwitch.switch`:

1. the gate closes: a model call that arrives now waits in the switch (the
   harness only sees a slower reply; it gets no error);
2. the calls already running on the engine end by themselves, or, once they
   ran ``wait_s`` past the close, are aborted through the engine's
   ``abort_generations`` (an engine without it is waited for). An aborted call
   returns nothing to the records proxy: it records no token of it;
3. the release loads (``load``);
4. the gate opens: the held calls and the aborted ones (sent again, the same
   request) go to the engine on the new weights.

So every completion comes from one weight version, which the switch stamps on
it (``Completion.weight_version`` / ``final_weight_version``, the version served
when the call started / ended; an engine that stamps its own keeps them). A
trajectory's turns may come from several versions, as on a live-update engine.

Events (``emit``): :data:`SWITCH_EVENT` per switch, when the gate opens;
:data:`FIRST_CALLS_EVENT` once every call the opening released (held or
resent) has returned: their seconds, i.e. the prefill of their whole stream on
the cleared prefix cache plus their decode.

When wrapping an :class:`~.engine_pool.EnginePool` (``supports_rolling_load``)
with an explicit :class:`~.engine_pool.RollingConfig` and more healthy engines
than ``max_concurrent_reloads``, :meth:`TurnSwitch.switch` delegates the reload
to the pool's staggered multi-batch switch instead of closing a single pool-wide
gate: healthy engines in other batches keep serving throughout, per-call version
stamps come from the serving engine's :attr:`~.engine_pool.Route.version`, and
:data:`SWITCH_EVENT` carries a ``rolling`` breakdown (batch count, per-batch
durations, rolling-window ``version_span``, affinity waits and overflows). With
``rolling=None`` (the default) or when healthy engines do not exceed
``max_concurrent_reloads`` (including a single healthy engine), the full-pool
synchronous gate runs unchanged.

The engine calls run on worker threads (``asyncio.to_thread`` in the records
proxy) and the switch on the follower's thread; one lock orders them.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import statistics
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

from .engine_pool import CallAborted, RollingConfig
from .sampler_engine import (
    StreamAbortedAfterEmit,
    routes_calls,
    supports_streaming,
    updates_during_generation,
)

_UNSET = object()

logger = logging.getLogger(__name__)

SWITCH_EVENT = "rl_agentic_turn_switch"
FIRST_CALLS_EVENT = "rl_agentic_turn_first_calls"
# After the abort: the longest wait for the aborted calls to return before the release loads
# anyway (a call that returns later is discarded and sent again like the others).
ABORT_GRACE_S = 60.0
# turn_wait_s derived from the spec when it is not set: turn_max_tokens at this many seconds
# per token, a conservative decode speed (the measured K3.1 ITL is about 40 ms).
DEFAULT_TURN_S_PER_TOKEN = 0.05
_POLL_S = 0.5  # the switch's own wake-up period while it waits on the running calls


def turn_switched(engine: Any) -> bool:
    """Optional capability: the engine is a :class:`TurnSwitch` (attribute
    ``turn_switched``): it stamps each completion with the one version it ran on,
    and the version served before the call is no evidence (the call may wait at the
    closed gate through a load)."""
    return getattr(engine, "turn_switched", False) is True


def reloads_in_place(engine: Any) -> bool:
    """Whether ``engine`` loads a release into the running server (attribute
    ``reloads_in_place``, else ``config.in_place_reload`` of a server engine, else
    ``in_place`` of the fake engine). A restart would end every running call and
    take minutes: the ``turn`` switch needs an in-place load."""
    declared = getattr(engine, "reloads_in_place", None)
    if isinstance(declared, bool):
        return declared
    config = getattr(engine, "config", None)
    if isinstance(getattr(config, "in_place_reload", None), bool):
        return bool(config.in_place_reload)
    return getattr(engine, "in_place", False) is True


@dataclasses.dataclass(eq=False)
class _Call:
    prompt_tokens: int
    started: float  # monotonic
    version: int | None
    aborted: bool = False
    released: bool = False  # sent when the gate opened (held or resent): FIRST_CALLS_EVENT


@dataclasses.dataclass
class _Released:
    seq: int | None
    to_version: int | None
    pending: int = 0
    seconds: list[float] = dataclasses.field(default_factory=list)
    prompt_tokens: list[int] = dataclasses.field(default_factory=list)


class TurnSwitch:
    """The engine of the records proxy in ``turn`` mode (module doc). Every
    attribute but the gated ``generate_tokens`` is the wrapped engine's.

    ``wait_s``: the longest a running call is waited for after the close before
    it is aborted (None: waited for until it ends). ``emit``: the round's event
    writer. ``clock``: monotonic seconds; ``wall``: the event times."""

    turn_switched = True

    def __init__(self, engine: Any, *, wait_s: float | None, emit: Callable[..., None] | None = None,
                 clock: Callable[[], float] = time.monotonic, wall: Callable[[], float] = time.time,
                 abort_grace_s: float = ABORT_GRACE_S, rolling: RollingConfig | None = None) -> None:
        if wait_s is not None and not 0 <= float(wait_s) < float("inf"):
            raise ValueError(f"wait_s must be a number >= 0 or None, got {wait_s!r}")
        self.engine = engine
        self.wait_s = None if wait_s is None else float(wait_s)
        self.emit = emit or (lambda *_a, **_k: None)
        self.clock = clock
        self.wall = wall
        self.abort_grace_s = float(abort_grace_s)
        self.rolling = rolling
        self._cond = threading.Condition()
        self._closed = False
        self._epoch = 0  # incremented by every close
        self._running: set[_Call] = set()
        self._held = 0  # calls waiting at the closed gate now
        self._blocked = 0  # calls that waited at the gate during the current switch
        self._released: _Released | None = None
        self.switches = 0
        self.aborted_total = 0
        self.resent_total = 0

    def __getattr__(self, name: str) -> Any:  # the wrapped engine's other attributes
        if name == "engine":  # not set yet (a copy, or before __init__ ran)
            raise AttributeError(name)
        return getattr(self.engine, name)

    # The TokenSamplerEngine members, defined on the class: on Python 3.12 a runtime
    # protocol check reads members with inspect.getattr_static, which does not see
    # __getattr__ (the records proxy refuses an engine that fails the check).
    @property
    def identity(self) -> Any:
        return self.engine.identity

    @property
    def max_model_len(self) -> int:
        return self.engine.max_model_len

    def start(self, release_dir: Any, version: int) -> Any:
        return self.engine.start(release_dir, version)

    def load(self, release_dir: Any, version: int) -> Any:
        return self.engine.load(release_dir, version)

    def served_version(self) -> int | None:
        return self.engine.served_version()

    def generate(self, prompts: Sequence[str], sampling: Any) -> list[list[Any]]:
        return self.engine.generate(prompts, sampling)

    def score(self, prompt: str, continuation: str) -> list[float]:
        return self.engine.score(prompt, continuation)

    def loaded_expert_matrices(self) -> int | None:
        return self.engine.loaded_expert_matrices()

    def weight_gib_per_card(self) -> float | None:
        return self.engine.weight_gib_per_card()

    def stop(self) -> None:
        self.engine.stop()

    # ------------------------------------------------------------------ state
    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def supports_streaming(self) -> bool:
        """Whether the wrapped engine safely supports incremental streaming."""
        return supports_streaming(self.engine)

    def generating(self) -> int:
        """Engine calls running now (held calls are not running)."""
        with self._cond:
            return len(self._running)

    def holds_weights(self) -> bool:
        """False only while the gate is closed and no call runs on the engine: the
        release may load then (``AgenticRound.holds_weights`` in turn mode)."""
        with self._cond:
            return not (self._closed and not self._running)

    # ------------------------------------------------------------------ engine calls (worker threads)
    def generate_tokens(self, prompts: Sequence[Sequence[int]], sampling: Any, *,
                        stop_token_ids: Sequence[int] = (), **routing: Any) -> list[list[Any]]:
        """The engine's ``generate_tokens`` behind the gate (module doc). Other
        keywords (an engine pool's ``affinity`` / ``group_key``) go to the engine unchanged."""
        if self.rolling is not None and callable(getattr(self.engine, "generate_tokens_routed", None)):
            return self.generate_tokens_routed(prompts, sampling, stop_token_ids=stop_token_ids,
                                               **routing).completions
        out, version = self._gated(prompts, lambda: self.engine.generate_tokens(
            prompts, sampling, stop_token_ids=stop_token_ids, **routing))
        return self._stamp(out, version)

    def generate_tokens_routed(self, prompts: Sequence[Sequence[int]], sampling: Any, *,
                               stop_token_ids: Sequence[int] = (), **routing: Any) -> Any:
        """An engine pool's ``generate_tokens_routed`` behind the gate: its
        completions stamped as :meth:`generate_tokens` stamps them (preferring the
        serving engine's ``route.version`` when present), with the route of the call
        that returned them (a call aborted at a switch and sent again has the route
        of the last send). Routing keywords (``affinity``, ``group_key``) are
        forwarded unchanged. Only for an engine that routes calls
        (``sampler_engine.routes_calls``)."""
        routed, version = self._gated(prompts, lambda: self.engine.generate_tokens_routed(
            prompts, sampling, stop_token_ids=stop_token_ids, **routing))
        route_version = getattr(getattr(routed, "route", None), "version", None)
        if route_version is not None:
            return dataclasses.replace(routed, completions=self._stamp(
                routed.completions, route_version, ended=route_version))
        return dataclasses.replace(routed, completions=self._stamp(routed.completions, version))

    def generate_tokens_stream(
        self,
        prompts: Sequence[Sequence[int]],
        sampling: Any,
        *,
        stop_token_ids: Sequence[int] = (),
        on_delta: Callable[[Sequence[int]], None] | None = None,
        emitted: Callable[[], bool] | None = None,
        on_reset: Callable[[], None] | None = None,
        **routing: Any,
    ) -> list[list[Any]]:
        """Streaming ``generate_tokens_stream`` behind the gate with pre/post
        first-delta fault semantics:

        * before the first client-visible delta (``emitted()`` is False), an
          abort at a weight switch still replays on the new weights (after
          calling ``on_reset`` if provided);
        * after the first client-visible delta (``emitted()`` is True), an
          abort or engine failure raises :class:`StreamAbortedAfterEmit` and is
          never silently replayed."""
        def make_send(guarded_delta: Callable[[Sequence[int]], None]) -> Callable[[], Any]:
            if routes_calls(self.engine):
                return lambda: self.engine.generate_tokens_stream(
                    prompts, sampling, stop_token_ids=stop_token_ids,
                    on_delta=guarded_delta, emitted=emitted, on_reset=on_reset, **routing)
            return lambda: self.engine.generate_tokens_stream(
                prompts, sampling, stop_token_ids=stop_token_ids, on_delta=guarded_delta, **routing)

        out, version = self._gated_stream(
            prompts, make_send, on_delta=on_delta, emitted=emitted, on_reset=on_reset)
        return self._stamp(out, version)

    def generate_tokens_stream_routed(
        self,
        prompts: Sequence[Sequence[int]],
        sampling: Any,
        *,
        stop_token_ids: Sequence[int] = (),
        on_delta: Callable[[Sequence[int]], None] | None = None,
        emitted: Callable[[], bool] | None = None,
        on_reset: Callable[[], None] | None = None,
        **routing: Any,
    ) -> Any:
        """Routed streaming generation behind the gate (``EnginePool``)."""
        def make_send(guarded_delta: Callable[[Sequence[int]], None]) -> Callable[[], Any]:
            return lambda: self.engine.generate_tokens_stream_routed(
                prompts, sampling, stop_token_ids=stop_token_ids,
                on_delta=guarded_delta, emitted=emitted, on_reset=on_reset, **routing)

        routed, version = self._gated_stream(
            prompts, make_send, on_delta=on_delta, emitted=emitted, on_reset=on_reset)
        return dataclasses.replace(routed, completions=self._stamp(routed.completions, version))

    def _gated_stream(
        self,
        prompts: Sequence[Sequence[int]],
        make_send: Callable[[Callable[[Sequence[int]], None]], Callable[[], Any]],
        *,
        on_delta: Callable[[Sequence[int]], None] | None,
        emitted: Callable[[], bool] | None,
        on_reset: Callable[[], None] | None,
    ) -> tuple[Any, int | None]:
        """Streaming counterpart of :meth:`_gated` enforcing the
        ``emitted_to_client`` pre/post first-delta fence."""
        tokens = sum(len(p) for p in prompts)
        released = False
        while True:
            attempt_lock = threading.Lock()
            attempt_closed = False
            attempt_emitted = False

            def guarded_delta(chunk: Sequence[int]) -> None:
                nonlocal attempt_emitted
                with attempt_lock:
                    if attempt_closed:
                        return
                    if on_delta is not None:
                        on_delta(chunk)
                    if emitted is None or emitted():
                        attempt_emitted = True

            def freeze_emitted() -> bool:
                nonlocal attempt_closed
                with attempt_lock:
                    attempt_closed = True
                    return attempt_emitted or (emitted is not None and bool(emitted()))

            call = self._enter(tokens, released)
            send = make_send(guarded_delta)
            try:
                out = send()
            except StreamAbortedAfterEmit:
                self._leave(call, ok=False, count_resend=False)
                raise
            except BaseException as exc:
                was_emitted = freeze_emitted()
                if self._leave(call, ok=False, count_resend=not was_emitted):
                    if was_emitted:
                        raise StreamAbortedAfterEmit(
                            "turn switch aborted streaming generation after first delta was emitted to client",
                            cause=exc,
                        ) from exc
                    if on_reset is not None:
                        on_reset()
                    released = True
                    continue
                if was_emitted:
                    raise StreamAbortedAfterEmit(
                        f"streaming generation failed after first delta was emitted to client: {exc}",
                        cause=exc,
                    ) from exc
                raise
            was_emitted = freeze_emitted()
            if self._leave(call, ok=True, count_resend=not was_emitted):
                if was_emitted:
                    raise StreamAbortedAfterEmit(
                        "turn switch aborted streaming generation after first delta was emitted to client"
                    )
                if on_reset is not None:
                    on_reset()
                released = True
                continue
            return out, call.version

    def _gated(self, prompts: Sequence[Sequence[int]], send: Callable[[], Any]) -> tuple[Any, int | None]:
        """``send()`` behind the gate until it returns from one weight version: what
        it returned and the version served when that send entered."""
        tokens = sum(len(p) for p in prompts)
        released = False
        while True:
            call = self._enter(tokens, released)
            try:
                out = send()
            except CallAborted as error:
                if self._leave(call, ok=False, pool_aborted=bool(getattr(error, "rolling", False))):
                    released = True
                    continue  # locally aborted by a rolling batch: nothing recorded, resend cleanly
                raise
            except BaseException:
                if self._leave(call, ok=False):
                    released = True
                    continue  # aborted at a switch: nothing was recorded, send it again after the gate opens
                raise
            if self._leave(call, ok=True):
                released = True
                continue  # an output that may span the load: discarded, sent again
            return out, call.version

    def _enter(self, tokens: int, released: bool) -> _Call:
        with self._cond:
            if self._closed:
                self._blocked += 1
                self._held += 1
                try:
                    while self._closed:
                        self._cond.wait()
                finally:
                    self._held -= 1
                released = True
            call = _Call(prompt_tokens=tokens, started=self.clock(), version=self.engine.served_version(),
                         released=released and self._released is not None)
            if call.released:
                self._released.pending += 1
            self._running.add(call)
            return call

    def _leave(self, call: _Call, *, ok: bool, pool_aborted: bool = False, count_resend: bool = True) -> bool:
        """End ``call``; True when it must be sent again (aborted at a switch)."""
        with self._cond:
            self._running.discard(call)
            self._cond.notify_all()
            aborted = call.aborted or pool_aborted
            if call.released:
                self._note_released(call, ok=ok and not aborted)
            if aborted:
                if count_resend:
                    self.resent_total += 1
                return True
            return False

    def _note_released(self, call: _Call, *, ok: bool) -> None:
        batch = self._released
        if batch is None:
            return
        batch.pending -= 1
        if ok:
            batch.seconds.append(self.clock() - call.started)
            batch.prompt_tokens.append(call.prompt_tokens)
        if batch.pending <= 0 and self._held == 0:  # a woken held call still to enter counts in _held
            self._released = None
            self._emit_first_calls(batch)

    def _emit_first_calls(self, batch: _Released) -> None:
        if not batch.seconds:
            return
        self.emit(FIRST_CALLS_EVENT, seq=batch.seq, policy_version=batch.to_version, calls=len(batch.seconds),
                  first_call_s_p50=round(statistics.median(batch.seconds), 3),
                  first_call_s_max=round(max(batch.seconds), 3),
                  prompt_tokens_max=max(batch.prompt_tokens))

    def _stamp(self, out: list[list[Any]], started: int | None, *, ended: Any = _UNSET) -> list[list[Any]]:
        if updates_during_generation(self.engine):
            return out  # the engine's own per-completion versions
        final = self.engine.served_version() if ended is _UNSET else ended
        return [[c if c.weight_version is not None else dataclasses.replace(
            c, weight_version=started, final_weight_version=final) for c in group] for group in out]

    # ------------------------------------------------------------------ the switch (follower thread)
    def _should_roll(self) -> bool:
        return (self.rolling is not None
                and getattr(self.engine, "supports_rolling_load", False) is True
                and callable(getattr(self.engine, "up_ids", None))
                and callable(getattr(self.engine, "rolling_context", None))
                and len(self.engine.up_ids()) > self.rolling.max_concurrent_reloads)

    def switch(self, load: Callable[[], Any], *, seq: int | None = None) -> Any:
        """Close the gate, let the running calls end (abort them past ``wait_s``),
        run ``load`` (the release's load into the engine), open the gate; returns
        what ``load`` returned. The gate opens also when ``load`` raises.

        When :attr:`rolling` is configured on a multi-engine pool whose healthy
        engine count exceeds ``max_concurrent_reloads``, delegates staggered
        per-batch switching to the pool without closing the pool-wide gate."""
        if self._should_roll():
            return self._switch_rolling(load, seq=seq)
        with self._cond:
            if self._released is not None:  # the previous switch's released calls: report what returned
                batch, self._released = self._released, None
                self._emit_first_calls(batch)
            self._closed = True
            self._epoch += 1
            self._blocked = 0
            closed_wall, closed = self.wall(), self.clock()
            from_version = self.engine.served_version()
            in_flight = len(self._running)
            limit = None if self.wait_s is None else closed + self.wait_s
            abort = getattr(self.engine, "abort_generations", None)
            if not callable(abort):
                limit = None  # no abort: the running calls are waited for
            while self._running and (limit is None or self.clock() < limit):
                self._cond.wait(_POLL_S if limit is None else max(0.0, min(_POLL_S, limit - self.clock())))
            waited = self.clock() - closed
            victims = list(self._running)
            for call in victims:
                call.aborted = True
        aborted = 0
        if victims:
            aborted = len(victims)
            self.aborted_total += aborted
            try:
                abort()
            except Exception as error:  # noqa: BLE001 - the calls are discarded either way
                logger.warning("turn switch: abort_generations failed (%r); the aborted calls are "
                               "discarded when they return", error)
            with self._cond:
                grace = self.clock() + self.abort_grace_s
                while any(c in self._running for c in victims) and self.clock() < grace:
                    self._cond.wait(max(0.0, min(_POLL_S, grace - self.clock())))
        load_started = self.clock()
        ok = False
        rolling_ctx = getattr(self.engine, "rolling_context", None)
        guard = rolling_ctx(None) if callable(rolling_ctx) else contextlib.nullcontext()
        try:
            with guard:
                result = load()
            ok = True
            return result
        finally:
            load_s = self.clock() - load_started
            with self._cond:
                self._closed = False
                opened_wall = closed_wall + (self.clock() - closed)  # one clock for every duration
                blocked = self._blocked
                to_version = self.engine.served_version()
                self._released = _Released(seq=seq, to_version=to_version)
                self.switches += 1
                self._cond.notify_all()
            closed_at, opened_at = round(closed_wall, 3), round(opened_wall, 3)
            self.emit(SWITCH_EVENT, seq=seq, from_version=from_version, to_version=to_version, loaded=ok,
                      closed_at=closed_at, opened_at=opened_at,
                      pause_s=round(opened_at - closed_at, 3),  # the total pause, by the event's own times
                      in_flight_at_close=in_flight,
                      wait_s=round(waited, 3), wait_limit_s=self.wait_s,
                      aborted_calls=aborted, resent_calls=aborted,
                      resent_prompt_tokens=sum(c.prompt_tokens for c in victims),
                      load_s=round(load_s, 3), blocked_calls=blocked)

    def _switch_rolling(self, load: Callable[[], Any], *, seq: int | None = None) -> Any:
        assert self.rolling is not None
        with self._cond:
            if self._released is not None:
                batch, self._released = self._released, None
                self._emit_first_calls(batch)
            self._epoch += 1
            closed_wall, closed = self.wall(), self.clock()
            from_version = self.engine.served_version()
            in_flight = len(self._running)
        effective = dataclasses.replace(
            self.rolling,
            wait_s=self.wait_s if self.rolling.wait_s is None else self.rolling.wait_s,
            abort_grace_s=self.abort_grace_s,
        )
        ok = False
        summary: dict[str, Any] | None = None
        try:
            with self.engine.rolling_context(effective) as ctx:
                try:
                    result = load()
                    ok = True
                    return result
                finally:
                    summary = ctx.summary
        finally:
            elapsed = max(self.clock() - closed, 0.0)
            opened_wall = closed_wall + elapsed
            to_version = self.engine.served_version()
            aborted = int((summary or {}).get("aborted_calls", 0))
            with self._cond:
                self.aborted_total += aborted
                self.switches += 1
            if summary is None:
                span = self.engine.version_span() if callable(getattr(self.engine, "version_span", None)) else (None, None)
                summary = {
                    "batches": 0,
                    "planned_batches": 0,
                    "max_concurrent_reloads": int(effective.max_concurrent_reloads),
                    "inter_batch_delay_s": round(float(effective.inter_batch_delay_s), 3),
                    "affinity_wait_s": round(float(effective.affinity_wait_s), 3),
                    "per_batch_s": [],
                    "batch_details": [],
                    "version_span": list(span) if span != (None, None) else None,
                    "affinity_waits": 0,
                    "affinity_overflows": 0,
                    "in_flight_at_close": in_flight,
                    "wait_s": 0.0,
                    "aborted_calls": 0,
                    "resent_prompt_tokens": 0,
                    "load_s": round(elapsed, 3),
                    "stopped_early": False,
                }
            rolling_payload = {k: summary[k] for k in (
                "batches", "planned_batches", "max_concurrent_reloads", "inter_batch_delay_s",
                "affinity_wait_s", "per_batch_s", "batch_details", "version_span",
                "affinity_waits", "affinity_overflows", "stopped_early",
            )}
            closed_at, opened_at = round(closed_wall, 3), round(opened_wall, 3)
            self.emit(SWITCH_EVENT, seq=seq, from_version=from_version, to_version=to_version, loaded=ok,
                      closed_at=closed_at, opened_at=opened_at,
                      pause_s=round(opened_at - closed_at, 3),
                      in_flight_at_close=int(summary["in_flight_at_close"]),
                      wait_s=round(float(summary["wait_s"]), 3), wait_limit_s=effective.wait_s,
                      aborted_calls=aborted, resent_calls=aborted,
                      resent_prompt_tokens=int(summary["resent_prompt_tokens"]),
                      load_s=round(float(summary["load_s"]), 3), blocked_calls=0,
                      rolling=rolling_payload)
