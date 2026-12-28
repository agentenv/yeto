"""The engine sampler island: ``SamplerLoop`` over a ``SamplerEngine`` adapter
(rl-hetero-sampler-engines).

The Miles sampler island (``adapters.miles.sampler_island``) lets Miles drive
SGLang. This island drives any engine behind the port instead, so the same
loop, buffer writer, reward call and release follower serve SGLang on PPU and
vllm-ascend on 910B. Per round (:class:`EngineRound`):

1. take the round's prompts (``prompts(rollout_id)``);
2. ``engine.generate`` with the run's :class:`SamplingParams` (one value for
   every source of the run, checked at start);
3. cut looping completions (:class:`~.loop_guard.LoopGuard`, off by default);
4. score each completion (``reward(item, completion)``);
5. write one group per prompt to the buffer (:class:`~.buffer_payload.GroupWriter`)
   with the behavior version the engine serves and the source record
   (:class:`~.sampler_engine.Provenance`) in the index entry;
6. write ``rl_sampler_engine_round`` (finish reasons, tokens, provenance key).

``rl_sampler_start`` names the sampler's ``island`` (the learner id of the trainer
it feeds, None outside a fleet of islands) and its ``store``, so a dashboard and
the run's data-end check bind it to its trainer without parsing the store path.
``store`` is the store's URI (``s3://bucket/runs/<run>/trainer<k>``, what the launch
plan names) wherever the store has one, never a host's staging directory; that
directory is ``local_store`` then.

Replacement (the engine-sampler side of C1's :mod:`.sampler_resume`):
each group's sample id carries the incarnation, the round and the prompt row,
so a new incarnation never writes an earlier one's payload name; each index
entry carries a :class:`~.sampler_resume.SamplerRound` record; a round already
in the buffer is never generated or written again (:class:`~.sampler_resume.RoundGuard`);
after the reclaim marker no group is written.

:func:`build_engine_sampler` wires the island: the start checks, the engine
start on the base weights with the post-load checks (:mod:`.sampler_checks`;
a failure there stops the island), the follower and the loop. The caller
starts the resource sampler of its device family
(``telemetry.ResourceSampler`` with ``card_telemetry.collector_for``) and
calls ``island.run()``. The process entry (``python -m yeto.rl.engine.engine_sampler
--spec SPEC.json``, :func:`main`) does both from a spec file (:mod:`.engine_sampler_entry`).
"""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .buffer_payload import (
    ENGINE_META,
    ROLLOUT_ROUTED_EXPERTS,
    ROLLOUT_TOP_LOGPROBS,
    ROLLOUT_TOP_LOGPROBS_IDS,
    TOP_LOGPROBS_DTYPE,
    TOP_LOGPROBS_IDS_DTYPE,
    GroupWriter,
    routed_experts_uint16,
)
from .loop_guard import LoopGuard
from .policy_release import LORA, PolicyFollower, PolicyRelease, PolicyReleaseStore, ReleaseNotLoaded, checkpoint_fingerprint
from .policy_versions import engine_weight_version
from .sampler_breakers import trip
from .sampler_checks import PortReleaseLoader, PostLoadChecks, SamplerLoadFatal, check_sampling_fits
from .sampler_engine import (
    FINISH_STOP,
    Completion,
    Provenance,
    SamplerEngine,
    SamplerEngineError,
    SamplingParams,
    completion_version,
    returns_routed_experts,
    top_logprobs_num,
    updates_during_generation,
    version_fields,
)
from .sample_buffer import ShardFenced
from .sampler_loop import SamplerLoop
from .sampler_resume import RoundGuard, SamplerResume, SamplerRound
from .task_dispense import DISPENSE_POSITION_KEY

DISPENSE_ATTEMPT_KEY = "dispense_attempt"  # store_dispense.ATTEMPT_KEY (that module imports this one)

ROUND_EVENT = "rl_sampler_engine_round"
START_EVENT = "rl_sampler_start"
WRITE_DEFERRED_EVENT = "rl_sampler_write_deferred"  # a group write waiting for a store read
DEFAULT_WRITE_RETRY_S = 5.0
WRITE_DEFERRED_REPORT_S = 60.0
# the longest group writes wait for a store that does not answer (spec write_defer_max_s):
# the read outage a sampler rides out without giving up a task in flight
DEFAULT_WRITE_DEFER_MAX_S = 600.0
STORE_UNREAD = "store_unread"  # why a group was not written: the store never said whose the task is


@dataclass(frozen=True)
class PromptItem:
    """One prompt of a round; ``label`` and ``metadata`` go to the reward and payload."""

    prompt_id: str
    prompt: str
    label: Any = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


Reward = Callable[[PromptItem, Completion], float]


def unique_prompt_ids(items: Sequence[PromptItem]) -> list[PromptItem]:
    """``items`` with a prompt id that repeats in the round made unique.

    A dispenser can hand out the same row twice in one round (two dispense
    positions of one row across an epoch wrap of a small dataset, or a requeued
    row next to its fresh copy). The round's names -- the buffer group key and
    the agentic recorder sessions ``<incarnation>-r<rollout>-<prompt>-<j>`` --
    are built from the prompt id, so a repeat would collide; the second copy
    gets its dispense position (else its position in the round) appended.
    """
    seen: set[str] = set()
    out = []
    for position, item in enumerate(items):
        if item.prompt_id in seen:
            spot = dispense_position(item)
            tag = f"p{spot}" if spot is not None else f"i{position}"
            prompt_id = f"{item.prompt_id}-{tag}"
            while prompt_id in seen:
                prompt_id = f"{prompt_id}-i{position}"
            item = PromptItem(prompt_id=prompt_id, prompt=item.prompt, label=item.label, metadata=item.metadata)
        seen.add(item.prompt_id)
        out.append(item)
    return out


def _accepted_kwargs(fn: Callable[..., Any], kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """The keyword arguments of ``kwargs`` that ``fn`` accepts (all with ``**kwargs``)."""
    import inspect  # noqa: PLC0415

    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return dict(kwargs)
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in params}


def dispense_position(item: PromptItem) -> int | None:
    """The task-dispenser position of a prompt's row, None without one."""
    spot = item.metadata.get(DISPENSE_POSITION_KEY)
    return spot if isinstance(spot, int) and not isinstance(spot, bool) else None


def dispense_attempt(item: PromptItem) -> int | None:
    """The store dispenser's attempt a prompt was claimed under (its metadata
    ``store_dispense.ATTEMPT_KEY``); None for a prompt of any other source."""
    attempt = item.metadata.get(DISPENSE_ATTEMPT_KEY)
    return attempt if isinstance(attempt, int) and not isinstance(attempt, bool) else None


def sample_record(item: PromptItem, completion: Completion, *, reward: float, version: int,
                  provenance: Mapping[str, str], group_index: int, index: int,
                  engine_meta: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """One sample in the buffer payload (the ``Sample.to_dict()`` keys the
    trainer readers use; ``tokens`` is prompt + response when the engine gave
    the prompt tokens, else the response only and ``prompt_tokens_known`` False).
    The rollout arrays of the completion (R3 routed experts as ``uint16``, the
    top-K log-probs as ``int32`` / ``float32``) are written under the
    :mod:`.buffer_payload` field names when the engine returned them;
    ``engine_meta`` (``version_fields`` ...) goes to ``metadata.engine``."""
    import numpy

    response = list(completion.token_ids)
    prompt_ids = list(completion.prompt_token_ids)
    record = {
        "group_index": group_index, "index": index, "prompt": item.prompt,
        "response": completion.text, "label": item.label,
        "tokens": prompt_ids + response, "response_length": len(response),
        "rollout_log_probs": list(completion.logprobs), "reward": float(reward),
        "status": "completed" if completion.finish_reason == FINISH_STOP else "truncated",
        "metadata": {**dict(item.metadata), "prompt_id": item.prompt_id,
                     "weight_version": engine_weight_version(int(version)),
                     "finish_reason": completion.finish_reason,
                     "prompt_tokens_known": bool(prompt_ids), "provenance": dict(provenance),
                     **({} if completion.final_weight_version is None else
                        {"final_weight_version": engine_weight_version(int(completion.final_weight_version))}),
                     **({} if engine_meta is None else {ENGINE_META: dict(engine_meta)})},
    }
    if completion.routed_experts is not None:
        record[ROLLOUT_ROUTED_EXPERTS] = routed_experts_uint16(completion.routed_experts,
                                                               where=f"prompt {item.prompt_id}")
    if completion.top_logprobs is not None:
        record[ROLLOUT_TOP_LOGPROBS_IDS] = numpy.asarray(completion.top_logprobs_ids).astype(TOP_LOGPROBS_IDS_DTYPE)
        record[ROLLOUT_TOP_LOGPROBS] = numpy.asarray(completion.top_logprobs).astype(TOP_LOGPROBS_DTYPE)
    return record


def _quantile(xs: Sequence[float], q: float) -> float | None:
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def round_summary(scored: Sequence[tuple[Any, Sequence[Mapping[str, Any]]]]) -> dict[str, Any]:
    """Reward / response-length / truncation summary of one round's scored groups
    for ``rl_sampler_engine_round`` (the dashboard's sampler table). ``truncated``
    counts samples whose status is ``truncated``; ``zero_variance_seen`` the groups
    whose samples all scored the same (whether or not they are dropped)."""
    rewards = [float(x.get("reward", 0.0)) for _, group in scored for x in group]
    lengths = [float(x.get("response_length", 0)) for _, group in scored for x in group]
    if not rewards:
        return {}
    mean = sum(rewards) / len(rewards)
    return {
        "reward_mean": mean,
        "reward_std": math.sqrt(sum((r - mean) ** 2 for r in rewards) / len(rewards)),
        "reward_p10": _quantile(rewards, 0.1), "reward_p50": _quantile(rewards, 0.5),
        "reward_p90": _quantile(rewards, 0.9),
        "resp_len_mean": sum(lengths) / len(lengths), "resp_len_p95": _quantile(lengths, 0.95),
        "truncated": sum(x.get("status") == "truncated" for _, group in scored for x in group),
        "zero_variance_seen": sum(zero_variance(group) for _, group in scored),
    }


def zero_variance(samples: Sequence[Mapping[str, Any]]) -> bool:
    """Whether every sample of a group scored the same reward (no GRPO advantage)."""
    rewards = {float(sample.get("reward", 0.0)) for sample in samples}
    return len(rewards) <= 1


def engine_meta(engine: SamplerEngine, sampling: SamplingParams) -> dict[str, Any]:
    """``metadata.engine`` of every sample of a round (:mod:`.buffer_payload`)."""
    return {"version_fields": version_fields(engine, sampling),
            "routed_experts": returns_routed_experts(engine),
            "top_logprobs_num": top_logprobs_num(engine)}


_completion_version = completion_version  # moved to sampler_engine (the records proxy uses it)


class EngineRound:
    """``generate(rollout_id)`` of the :class:`SamplerLoop` (module doc)."""

    def __init__(self, engine: SamplerEngine, writer: GroupWriter, *,
                 prompts: Callable[[int], Sequence[PromptItem]], reward: Reward,
                 sampling: SamplingParams, provenance: Provenance, emit: Callable[..., None],
                 loop_guard: LoopGuard | None = None, incarnation: str | None = None,
                 resume: SamplerResume | None = None,
                 data_cursor: Callable[[int], Mapping[str, int]] | None = None,
                 reclaimed: Callable[[], bool] = lambda: False,
                 unchecked_in_flight: Callable[[], bool] = lambda: False) -> None:
        """``incarnation``: this process's id (``sampler_resume.new_incarnation``);
        with it, sample ids are ``<sampler>-<incarnation>-r<round>-<prompt id>`` and
        every entry carries its round record. ``resume``: where the earlier
        incarnations got to (its rounds are refused). ``data_cursor(rollout_id)``:
        the prompt source's position after the round drew its prompts.
        ``unchecked_in_flight()``: True when a load during this round's generation
        left weights that did not pass the post-load checks (an engine that
        updates during a generation); the round's groups are then not written."""
        self.engine = engine
        self.writer = writer
        self.prompts = prompts
        self.reward = reward
        self.sampling = sampling.check()
        self.provenance = provenance
        self.emit = emit
        self.loop_guard = loop_guard
        self.incarnation = None if incarnation is None else str(incarnation)
        self.guard = None if resume is None else RoundGuard(resume)
        self.data_cursor = data_cursor
        self.reclaimed = reclaimed
        self.unchecked_in_flight = unchecked_in_flight
        self.engine_meta = engine_meta(engine, self.sampling)
        self.dropped_groups = 0  # groups not written because the island is leaving
        # Read right before every group write; True = another incarnation
        # holds the island's lease (incarnation_lease), so nothing more is written
        self.write_fenced: Callable[[], bool] = lambda: False
        # True while write_fenced refuses only because the lease could not be read for too
        # long (IncarnationLease.unknown): the group then waits (_write_refusal), it is not dropped
        self.write_unknown: Callable[[], bool] = lambda: False
        self.write_retry_s = DEFAULT_WRITE_RETRY_S
        self.write_defer_max_s = DEFAULT_WRITE_DEFER_MAX_S
        self.sleep: Callable[[float], None] = time.sleep
        self.monotonic: Callable[[], float] = time.monotonic  # the write wait's clock (injectable)
        self.deferred_writes = 0  # group writes that waited for a store read
        # the loop's stop (build_engine_sampler): a group waiting for the store is given up
        self.should_stop: Callable[[], bool] = lambda: False
        self._unread_since: float | None = None  # when the store stopped answering the write checks
        # spec drop_zero_variance_groups: a group whose samples all score the same
        # reward carries no GRPO advantage; it is scored, counted and not written
        self.drop_zero_variance = False

    def _dispense_plan(self) -> str | None:
        """The identity of the store dispenser the prompts come from
        (``StoreDispensedPrompts.plan_id``); None for any other prompt source."""
        plan = getattr(self.prompts, "plan_id", None)
        return plan if isinstance(plan, str) and plan else None

    def _round_record(self, rollout_id: int, last: bool, position: int | None = None,
                      cursor: Mapping[str, int] | None = None, attempt: int | None = None,
                      plan: str | None = None) -> dict[str, Any] | None:
        """``cursor``: the data cursor taken when the round drew its prompts
        (default: read now; a streaming round reads it at the draw). ``attempt``:
        the store dispenser's attempt of the task at ``position``; ``plan``: that
        dispenser's identity."""
        if self.incarnation is None:
            return None
        if cursor is None and self.data_cursor is not None:
            cursor = self.data_cursor(rollout_id)
        return SamplerRound(self.writer.sampler_id, self.incarnation, rollout_id,
                            data_cursor=cursor, last=last, dispense_position=position,
                            dispense_attempt=attempt, dispense_plan=plan).record()

    def _written(self, rollout_id: int, positions: list[int], keep: Sequence[int] = (),
                 requeue: Sequence[int] = (), outcome: Mapping[int, Mapping[str, Any]] | None = None,
                 dropped: Sequence[int] = (), unreachable: Sequence[int] = ()) -> None:
        """Prompts from the task dispenser learn which groups are in the buffer.
        ``keep``: positions still generating (a streaming round), not released;
        ``requeue``: groups lost to infrastructure (given out again, counted
        toward the redo limit); ``outcome``: per-position detail for the log;
        ``dropped``: groups whose task is settled without a write (the store
        dispenser; a definition error, one reward on every trial); ``unreachable``:
        requeued groups lost only to an unreachable sandbox gateway (the store
        dispenser gives them out again without counting them)."""
        written = getattr(self.prompts, "written", None)
        if callable(written):
            extra: dict[str, Any] = {"keep": sorted(keep)} if keep else {}
            if requeue:
                extra["requeue"] = sorted(requeue)
            if outcome:
                extra["outcome"] = dict(outcome)
            if dropped:
                extra["dropped"] = sorted(dropped)
            if unreachable:
                extra["unreachable"] = sorted(unreachable)
            extra = _accepted_kwargs(written, extra)  # an older written() takes none of these
            result = dict(written(rollout_id, positions, unwritten="release", **extra) or {})
            result.pop("rollout_id", None)
            self.emit("rl_dispense_written", rollout_id=rollout_id, **result)

    def __call__(self, rollout_id: int) -> None:
        rollout_id = int(rollout_id)
        if self.guard is not None:
            self.guard.check(rollout_id)
        items = unique_prompt_ids(list(self.prompts(rollout_id)))
        version = self.engine.served_version()
        if version is None:
            raise SamplerEngineError("the engine serves no version; it cannot generate")
        groups = self.engine.generate([item.prompt for item in items], self.sampling)
        if len(groups) != len(items):
            raise SamplerEngineError(f"engine returned {len(groups)} groups for {len(items)} prompts")
        live = updates_during_generation(self.engine)
        if not live and self.engine.served_version() != version:  # a reload would mix versions
            raise SamplerEngineError(f"served version changed from v{version} during round {rollout_id}")
        if live and self.unchecked_in_flight():  # some tokens may come from weights that failed a check
            self.dropped_groups += len(items)
            self.emit(ROUND_EVENT, rollout_id=rollout_id, policy_version=version, groups=0,
                      samples=0, response_tokens=0, finish={}, source=self.provenance.key(),
                      dropped_groups=len(items), dropped_reason="unchecked_weights_in_flight")
            self._written(rollout_id, [])
            return
        record = self.provenance.to_record()
        finish: Counter[str] = Counter()
        tokens = 0
        scored = []
        for position, (item, group) in enumerate(zip(items, groups)):
            if len(group) != self.sampling.n:
                raise SamplerEngineError(f"prompt {item.prompt_id}: {len(group)} completions, "
                                         f"expected n={self.sampling.n}")
            samples = []
            for j, completion in enumerate(group):
                if self.loop_guard is not None:
                    completion = self.loop_guard.apply(completion)
                finish[completion.finish_reason] += 1
                tokens += len(completion.token_ids)
                samples.append(sample_record(
                    item, completion, reward=self.reward(item, completion),
                    version=_completion_version(completion, version, live=live),
                    provenance=record, group_index=position,
                    index=position * self.sampling.n + j, engine_meta=self.engine_meta))
            scored.append((item, samples))
        # dashboard: the round's reward / length / truncation summary over every
        # scored group (observation only; what is written is unchanged)
        extra: dict[str, Any] = round_summary(scored)
        if self.drop_zero_variance:
            kept = [(item, samples) for item, samples in scored if not zero_variance(samples)]
            extra["zero_variance_groups"] = len(scored) - len(kept)
            scored = kept
        self._write_scored(rollout_id, version, scored, finish=finish, tokens=tokens, record=record,
                           extra=extra)

    def _hold_verdict(self, position: int) -> bool | None:
        """The prompts' dispenser still gives this island the position: True (also
        for a source without the check), False, or None when a store ledger could
        not be read (``StoreDispensedPrompts.hold_verdict``)."""
        verdict = getattr(self.prompts, "hold_verdict", None)
        if callable(verdict):
            answer = verdict(position)
            return None if answer is None else bool(answer)
        check = getattr(self.prompts, "still_holds", None)
        return True if not callable(check) else bool(check(position))

    def _write_refusal(self, spot: int | None) -> str | None:
        """Right before a group write: None (write it) or why not -- ``reclaimed``
        (leaving: the replacement owns the shard), ``fenced`` (another incarnation
        holds the lease), ``dispense_lost`` (the dispenser gave the task out
        again) or ``store_unread``. While the store cannot say (the lease unread
        for too long, the claim's state unread) the group is neither written nor
        dropped: this waits and asks again every ``write_retry_s``, so a read
        outage costs no trial in flight (their claims are renewed meanwhile, by
        writes). The wait has two ends besides an answer: the loop was asked to
        stop, or the store has not answered a write check for ``write_defer_max_s``
        (counted from the first check it failed, over all groups: once past it,
        each group asks once). The group is then given up as ``store_unread``:
        not written, its task released (not counted toward the redo limit) so a
        sampler that can read takes it, and this sampler goes on."""
        since = reported = None
        while True:
            if self.reclaimed():
                return "reclaimed"
            unknown = None
            if self.write_fenced():
                if self.write_unknown():
                    unknown = "lease_unread"
                elif self.write_fenced():  # asked twice: a fence is sticky, "unread" may have just ended
                    return "fenced"
                else:
                    continue
            elif spot is not None:
                held = self._hold_verdict(spot)
                if held is not None:
                    self._unread_since = None
                    return None if held else "dispense_lost"
                unknown = "claim_unread"
            else:
                self._unread_since = None
                return None
            now = getattr(self, "monotonic", time.monotonic)()
            if self._unread_since is None:
                self._unread_since = now
                if unknown == "lease_unread":  # one per outage: group writes wait for a lease read
                    trip(self.emit, "sampler.incarnation_lease", None, None, legacy_event=WRITE_DEFERRED_EVENT,
                         detail="the incarnation lease stayed unread too long: group writes wait")
            stopping = self.should_stop()
            if stopping or now - self._unread_since >= self.write_defer_max_s:
                self.emit(WRITE_DEFERRED_EVENT, reason=unknown, dispense_position=spot, given_up=True,
                          waited_s=round(now - (since or now), 1),
                          store_unread_s=round(now - self._unread_since, 1))
                if not stopping:  # the loop's stop gives a group up too, but that is no breaker
                    trip(self.emit, "sampler.write_defer", round(now - self._unread_since, 1),
                         self.write_defer_max_s, legacy_event=WRITE_DEFERRED_EVENT,
                         detail=f"{unknown}: group given up, task released")
                return STORE_UNREAD
            if since is None:
                since = now
                self.deferred_writes += 1
            if reported is None or now - reported >= WRITE_DEFERRED_REPORT_S:
                reported = now
                self.emit(WRITE_DEFERRED_EVENT, reason=unknown, dispense_position=spot,
                          waited_s=round(now - since, 1))
            self.sleep(self.write_retry_s)

    def _write_group(self, rollout_id: int, item: PromptItem, group: Sequence[Mapping[str, Any]], *,
                     record: Mapping[str, str], last: bool,
                     cursor: Mapping[str, int] | None = None) -> int | None:
        """Write one scored group (key ``<incarnation>-r<round>-<prompt id>``, its
        round record) and mark its round written; returns its dispenser position."""
        prefix = "" if self.incarnation is None else f"{self.incarnation}-"
        spot = dispense_position(item)
        self.writer.write(group, group_key=f"{prefix}r{int(rollout_id)}-{item.prompt_id}", provenance=record,
                          sampler_round=self._round_record(int(rollout_id), last, spot, cursor,
                                                           dispense_attempt(item), self._dispense_plan()))
        if self.guard is not None:
            self.guard.written(int(rollout_id))
        return spot

    def _write_scored(self, rollout_id: int, version: int, scored: Sequence[tuple[PromptItem, list[dict]]], *,
                      finish: Mapping[str, int], tokens: int, record: Mapping[str, str],
                      samples: int | None = None, extra: Mapping[str, Any] | None = None) -> int:
        """Write one round's scored groups (after the reclaim marker none) and its
        round event; returns the groups written. ``samples``: the round's sample
        count (default: the finish counts); ``extra``: more round-event fields."""
        rollout_id = int(rollout_id)
        written = 0
        dispensed: list[int] = []
        for position, (item, group) in enumerate(scored):
            # ``fenced`` is an early stop, not the fence: the write itself refuses (ShardFenced)
            # once the shard has another owner; what is not written goes back through ``_written``
            refusal = self._write_refusal(dispense_position(item))
            if refusal in ("reclaimed", "fenced"):  # leaving: the replacement owns the shard
                self.dropped_groups += len(scored) - position
                break
            if refusal is not None:  # a store ledger gave it out again
                self.dropped_groups += 1
                continue
            try:
                spot = self._write_group(rollout_id, item, group, record=record, last=position == len(scored) - 1)
            except ShardFenced:  # the shard changed owner since the check: the write was refused
                self.dropped_groups += len(scored) - position
                break
            written += 1
            if spot is not None:
                dispensed.append(spot)
        self._written(rollout_id, dispensed)
        self.emit(ROUND_EVENT, rollout_id=rollout_id, policy_version=version,
                  groups=written, samples=sum(finish.values()) if samples is None else int(samples),
                  response_tokens=tokens, finish=dict(sorted(finish.items())), source=self.provenance.key(),
                  dropped_groups=len(scored) - written, **dict(extra or {}))
        return written


DEFAULT_RELOAD_MAX_DEFER_S = 600.0  # spec reload_max_defer_s (EngineSamplerConfig)


@dataclass
class EngineSamplerConfig:
    """What the run config gives an engine sampler island."""

    sampler_id: str
    num_rollouts: int
    max_backlog_groups: int
    sampling: SamplingParams
    max_prompt_tokens: int
    base_version: int = 0
    base_dir: Path | None = None  # None: the engine's configured base weights
    require_release: bool | None = None
    initial_lora_dir: Path | None = None
    initial_lora_release: PolicyRelease | None = None
    min_round_s: float | None = None
    poll_s: float = 5.0
    live_poll_s: float | None = None  # store poll during a round (engines that update live); None: poll_s
    # the longest a ready release waits on a streaming round's running trials before it is
    # loaded anyway (PolicyFollower.max_defer_s); None: no bound
    reload_max_defer_s: float | None = DEFAULT_RELOAD_MAX_DEFER_S
    loop_guard: LoopGuard | None = None
    max_consecutive_load_failures: int = 3
    # the partial-experts selection the run trains (Kimi-K3.1): releases of another
    # selection are refused (sampler_checks.PortReleaseLoader); None: no check
    expert_selection_sha256: str | None = None
    # the trainable expert sets only (manifest.partial_experts.trainable_sha256): any EP layout of
    # the same experts is accepted; when set it replaces expert_selection_sha256's check
    expert_trainable_sha256: str | None = None
    # skip groups whose samples all score the same reward (DAPO dynamic sampling)
    drop_zero_variance_groups: bool = False
    # the learner id of the trainer this sampler feeds (an external pool of a synced
    # trainer: its sub-directory trainer<k>); None: no island. Identity only: the
    # start event carries it, with the store the sampler reads and writes
    island: int | None = None
    # the store's URI where it has one (s3://..., the key a dashboard matches against the
    # launch plan's ``store``), else the spec's store path
    store: str | None = None
    local_store: str | None = None  # the spec's store path on this host, when ``store`` is its URI


@dataclass
class EngineSamplerIsland:
    loop: SamplerLoop
    loader: PortReleaseLoader
    follower: PolicyFollower
    round: EngineRound

    resume: SamplerResume | None = None

    def run(self, start: int | None = None) -> int:
        """Rounds from ``start`` (default: the resume point, else 0)."""
        if start is None:
            start = 0 if self.resume is None else self.resume.next_rollout_id
        return self.loop.run(start)


def started_on_release(releases: PolicyReleaseStore, base_version: int):
    """The newest release when the engine started on it (a sampler after a trainer phase,
    ``role_switch.sampler_spec_on_release``), so the follower serves it and never loads it
    again; None otherwise (the base weights, or a newer release the follower loads)."""
    latest = releases.latest() if int(base_version) > 0 else None
    return latest if latest is not None and int(latest.version) == int(base_version) else None


def _start_live_lora(loader: PortReleaseLoader, releases: PolicyReleaseStore, base_dir: Path | None,
                     seed: PolicyRelease, directory: Path) -> PolicyRelease:
    """Refresh the resolved seed after the base load. A trainer may advance
    several releases and prune the old shared directory while the server starts."""
    from .policy_release import ReleaseIncomplete, check_release_files

    try:
        loader.engine.start(base_dir, 0)
    except SamplerEngineError as error:
        raise SamplerLoadFatal(f"live LoRA base startup failed: {error}") from error
    latest = releases.latest()
    if latest is not None and latest.seq > seed.seq:
        if latest.weights != LORA:
            raise SamplerLoadFatal("live LoRA requires the newest release to be an adapter")
        try:
            fresh = Path(releases.resolve(latest))
        except ReleaseIncomplete:
            # Keep the verified older adapter while publication completes.
            # Re-resolve it because its files may have been pruned too.
            directory = Path(releases.resolve(seed))
        else:
            seed, directory = latest, fresh
    check_release_files(seed, directory)
    # Base is already ready. Use the normal load hook for adapter checks and
    # policy validation, without launching a second server.
    loader(seed, directory)
    return seed


def build_engine_sampler(config: EngineSamplerConfig, *, engine: SamplerEngine,
                         releases: PolicyReleaseStore, buffer: Any, emit: Callable[..., None],
                         prompts: Callable[[int], Sequence[PromptItem]], reward: Reward,
                         checks: PostLoadChecks | None = None,
                         should_stop: Callable[[], bool] = lambda: False,
                         sleep: Callable[[float], None] | None = None,
                         incarnation: str | None = None, resume: SamplerResume | None = None,
                         data_cursor: Callable[[int], Mapping[str, int]] | None = None,
                         reclaimed: Callable[[], bool] | None = None,
                         make_round: Callable[..., EngineRound] | None = None,
                         loader: Any = None,
                         ) -> EngineSamplerIsland:
    """Check the sampling against the engine, start it on the base weights,
    run the post-load checks, and return the wired island (module doc).
    ``should_stop``: the loop starts no new round. ``reclaimed``: also stop
    writing the current round's groups (default: ``should_stop``). ``make_round``:
    builds the round instead of :class:`EngineRound` with the same arguments
    (:class:`~.agentic_round.AgenticRound`, bound to its own settings).
    A round with ``streams`` True (trials run across the loop's rounds)
    sets the follower's ``live_update`` (its ``loads_in_round``: ``live`` or
    ``turn``), holds loads while its trials run (``holds_weights``), reads pending
    releases (``release_pending``) and, in ``turn`` mode, has the follower load
    through its switch (``follower.switch``).

    ``loader``: the follower's load hook instead of a :class:`~.sampler_checks.PortReleaseLoader`
    over ``engine`` (a session host: :class:`~.host_loader.PoolReleaseLoader`, with
    ``releases`` an :class:`~.host_loader.AgentResolvingReleases`). Its ``start`` gets the
    release the engines start on (``started_on_release``) and waits for them itself; its
    ``base_fingerprint`` is the follower's; with ``unchecked_never_serves`` no round
    ever counts as run on unchecked weights."""
    sampling = config.sampling.check()
    check_sampling_fits(sampling, engine, max_prompt_tokens=config.max_prompt_tokens)
    provenance = Provenance.of(engine.identity, sampler_id=config.sampler_id, sampling=sampling,
                               routed_experts=returns_routed_experts(engine))
    emit(START_EVENT, sampler_id=config.sampler_id, num_rollouts=int(config.num_rollouts),
         max_backlog_groups=int(config.max_backlog_groups), sampling=sampling.to_dict(),
         sampling_digest=sampling.digest(), allow_penalties=sampling.allow_penalties,
         max_prompt_tokens=int(config.max_prompt_tokens), provenance=provenance.to_record(),
         loop_guard=None if config.loop_guard is None else vars(config.loop_guard).copy(),
         island=config.island, store=config.store,
         **({} if config.local_store is None else {"local_store": config.local_store}),
         # a session host: its incarnation owns the sandboxes, leases and writes (the engines are not it)
         **({} if loader is None else {"incarnation": incarnation}))
    injected = loader is not None
    start_version = int(config.base_version)
    if loader is None:
        loader = PortReleaseLoader(engine, checks or PostLoadChecks(), emit, base_dir=config.base_dir,
                                   max_consecutive_failures=config.max_consecutive_load_failures,
                                   expected_selection_sha256=config.expert_selection_sha256,
                                   expected_trainable_sha256=config.expert_trainable_sha256)
        start_release = config.initial_lora_release or started_on_release(releases, start_version)
        try:
            if start_release is not None and start_release.weights == LORA:
                directory = config.initial_lora_dir or Path(releases.resolve(start_release))
                if getattr(engine, "requires_lora_seed", False) is True:
                    start_release = _start_live_lora(loader, releases, config.base_dir, start_release, directory)
                else:
                    loader.start(directory, int(start_release.version), release=start_release)
                start_version = int(start_release.version)
            else:
                loader.start(config.base_dir, start_version)
        except ReleaseNotLoaded as error:  # no served version to fall back to
            raise SamplerLoadFatal(f"the engine failed its start checks: {error}") from error
        base_fingerprint = checkpoint_fingerprint(
            config.base_dir or getattr(getattr(engine, "config", None), "base_dir", None))
    else:  # a session host: the engines start on the newest release when they were started on it
        # (and on a newer one when every engine refused it: the loader reads ``latest`` again)
        start_release = started_on_release(releases, start_version)
        loader.start(config.base_dir, start_version, release=start_release,
                     latest=None if start_release is None else releases.latest)
        started = getattr(loader, "started_on", None)
        if started is not None:
            start_release, start_version = started[0], int(started[1])
        base_fingerprint = getattr(loader, "base_fingerprint", None)
    # background download: a 207 GB Kimi-K3.1 release took longer to fetch than a
    # trainer step, and the engines idled through it
    follower = PolicyFollower(releases, loader, version=start_version,
                              live_update=updates_during_generation(engine), background_download=True,
                              max_defer_s=config.reload_max_defer_s,
                              # a synced trainer's v0 of this very checkpoint is adopted, not loaded
                              base_fingerprint=base_fingerprint)
    follower.release = start_release
    engine_round = (make_round or EngineRound)(engine, GroupWriter(buffer, config.sampler_id), prompts=prompts,
                               reward=reward, sampling=sampling, provenance=provenance, emit=emit,
                               loop_guard=config.loop_guard, incarnation=incarnation,
                               resume=resume, data_cursor=data_cursor,
                               reclaimed=should_stop if reclaimed is None else reclaimed)
    if config.drop_zero_variance_groups:
        engine_round.drop_zero_variance = True
    if getattr(engine_round, "streams", False):  # a streaming agentic round
        # live / turn load while the trials run; turn loads through the round's switch
        follower.live_update = getattr(engine_round, "loads_in_round", engine_round.live)
        follower.hold = engine_round.holds_weights
        turn_switch = getattr(engine_round, "turn_switch", None)
        if turn_switch is not None:
            follower.switch = turn_switch.switch
        engine_round.release_pending = follower.pending_seq
        engine_round.release_ready = follower.prefetch
        engine_round.weights_state = loader.weights_state
    extra = {} if sleep is None else {"sleep": sleep}
    loop: SamplerLoop
    if injected and getattr(loader, "unchecked_never_serves", False):
        engine_round.unchecked_in_flight = lambda: False  # a failed engine leaves the pool at once
    else:
        engine_round.unchecked_in_flight = lambda: loop.unchecked_in_flight
    if injected and hasattr(engine_round, "engines_up"):  # no queued trial starts while no engine is up
        engine_round.engines_up = lambda: bool(loader.ready)
        # held that long without an engine, the queued trials end as lost (a call's own wait limit)
        engine_round.engine_hold_s = getattr(engine, "wait_limit_s", None)
    engine_round.should_stop = should_stop  # a group waiting for the store is given up on a stop
    loop = SamplerLoop(follower=follower, buffer=buffer, generate=engine_round,
                       num_rollouts=int(config.num_rollouts),
                       max_backlog_groups=int(config.max_backlog_groups), emit=emit,
                       poll_s=config.poll_s, should_stop=should_stop,
                       min_round_s=config.min_round_s, loaded_fields=loader.loaded_fields,
                       require_release=(getattr(engine, "supports_lora_hotload", False)
                                        if config.require_release is None else config.require_release),
                       ready=lambda: loader.ready, live_poll_s=config.live_poll_s, **extra)
    if (isinstance(loader, PortReleaseLoader) and getattr(engine_round, "streams", False)
            and engine_round.live):
        engine_round.validation_pending = loader.validation_pending
        engine_round.check_refresh = loop.check_refresh
        # The group-level failure counter survives retries and round boundaries.
        # A blanket round flag would also discard groups begun after recovery.
        engine_round.unchecked_in_flight = lambda: False

        def interrupt_validation() -> bool:
            if not loader.validation_pending():
                return False
            engine.stop()
            return True

        loop.interrupt_validation = interrupt_validation
        if getattr(engine, "requires_lora_seed", False) is True:
            loop.stopped_before_end = should_stop
    if injected and callable(getattr(loader, "not_ready_reason", None)):
        loop.not_ready_reason = loader.not_ready_reason  # rl_sampler_waiting reason: engines
    if getattr(engine_round, "warmup_max_in_flight", None) is not None:  # agentic warm-up cap
        engine_round.trainer_trained = loop.trainer_trained
    return EngineSamplerIsland(loop=loop, loader=loader, follower=follower, round=engine_round,
                               resume=resume)


def main(argv: Sequence[str] | None = None) -> int:
    """Process entry: build the island from a spec file and run it
    (:mod:`.engine_sampler_entry`)."""
    from .engine_sampler_entry import main as entry_main  # noqa: PLC0415 - keeps this module's imports lean

    return entry_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
