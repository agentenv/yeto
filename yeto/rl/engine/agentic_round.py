"""Agentic rounds of the engine sampler island.

The engine sampler (:mod:`.engine_sampler`) writes one buffer group per prompt.
An agentic round writes one group per *task*: ``sampling.n`` agent trials of
the task (Harbor, e.g. Codex in a boat sandbox), each calling the island's own
engine through a token recorder (the records proxy,
:mod:`yeto.rl.harness.gateway.recorder`), so the group's samples carry the
exact ids the engine saw and sampled and their log-probs.

Nothing here is new agent logic; per trial the round runs the neutral layer:

1. ``recorder.open`` -> the OpenAI base URL the agent calls;
2. :func:`yeto.rl.agentic.run_agent_task` (admission, harness, wall-clock cap,
   verdict -> outcome; the reward is the Harbor verifier's);
3. :func:`yeto.rl.agentic.finish.finish_sample` (close, join the calls into one
   token stream, ABORTED on misalignment).

Lost trajectories: an ABORTED trial (infrastructure failure, Harbor timeout,
misaligned tokens) and, with ``weight_switch`` ``drain``, a trial whose calls
were served by another weight version than its group's are left out of their
group (never trained, never in a group baseline, as Miles' ``check_no_aborted``
and verl's ``isolate_rows``). A group with fewer than ``min_samples`` kept
trials is not written. The round event carries the counts (``agentic``:
trials, kept, lost by reason, loss rate, reward and response-length means).

Streaming: the round is no barrier. The island keeps up to
``max_in_flight`` trials running; a call ``round(rollout_id)`` registers the
round's tasks (each task's ``n`` trials together, one group) and returns as
soon as every registered trial has started and a slot is free, so the sampler
loop draws the next round while the earlier ones still run. A group is
settled (filtered, scored, written) as soon as its ``n`` trials ended, by the
calling thread inside a later call; a slow trial holds back its own group
only. The sampler loop calls :meth:`AgenticRound.flush` after its last round.
The rollout id stays the numbering and resume unit:

* group key ``<incarnation>-r<round>-<prompt id>``, and the
  ``sampler_round`` record of the group's own round, whose data cursor is the
  one taken when that round drew its prompts (``resume_point`` refuses two
  cursors per round); ``last`` is on the group whose write settled the round's
  final group (a round whose final group is not written reads as partial);
* :class:`~.sampler_resume.RoundGuard` refuses a round already in the buffer
  at the draw; a new incarnation resumes after the newest round with an entry,
  so a round of the old incarnation still running then is never written by
  anyone (its dispenser rows are released when the old one closes or is fenced;
  its rows of a JSONL slot are skipped);
* after the reclaim marker no new group starts and no group is written;
* dispenser rows (``written``): each settled group reports its own row (trained
  when written, released when not) and ``keep`` names the rows still in the
  stream, so they are neither released nor dropped.

Weight switches (``weight_switch``; the default ``auto`` is ``live`` on an
engine with ``updates_during_generation``, else ``drain``):

* ``drain``: a pending release (read every ``release_poll_s``) whose
  download finished (``release_ready``; the follower prefetches it in the
  background meanwhile, the engine keeps generating) stops new groups; the started groups finish (``drain_timeout_s``: then their trials
  are cancelled and lost as ``drain_timeout``), the call returns and the loop
  loads the release before the next call. While a group runs the follower loads
  nothing (``holds_weights``), so every group is of one version.
* ``live`` (an engine with ``updates_during_generation`` only): the loop loads
  each release into the running engine; no trial is lost for its version. A
  sample's version is the oldest one its turns were served by (the trainer's
  ``max_policy_age`` gate and TIS on ``rollout_log_probs`` handle the lag);
  ``metadata.final_weight_version`` is the newest (the key the live engine
  round uses); the records proxy takes each turn's version from the engine's
  completion (first token) instead of refusing a turn a reload fell inside.
* ``turn`` (an engine that reloads in place, :func:`~.turn_switch.reloads_in_place`):
  the records proxy calls the engine through a :class:`~.turn_switch.TurnSwitch`
  and the follower loads each release through it while the trials run: the gate
  closes, the running model calls end (or are aborted after ``turn_wait_s`` and
  sent again on the new weights), the release loads, the gate opens. A model
  call is never served by two versions; a trial's turns may be, and it stays in
  its group with its versions counted as in ``live`` (no trial is lost for its
  version). ``holds_weights`` is False only while the gate is closed and no call
  runs. Optional ``agentic.turn_rolling`` (default off: absent, ``null``, or
  ``false``) enables staggered multi-batch reloads on a multi-engine pool
  (:func:`turn_rolling_settings`). Events: :data:`~.turn_switch.SWITCH_EVENT`
  per switch and :data:`~.turn_switch.FIRST_CALLS_EVENT` after it.

Events: ``rl_agentic_group`` per settled group (group seconds from its first
trial's start, each trial's seconds, behavior version and lag, in-flight
utilization over its life, drain wait during it); ``rl_agentic_drain`` per
drain; the round event per call (the groups it settled) with the ``agentic``
fields above plus ``in_flight``, ``in_flight_utilization`` and ``drain_wait_s``.

A lost trial's container keeps the only evidence of why it was lost, and a Modal
container's ``/tmp`` goes with the container. So the group event also carries
``lost_details``: per lost trial its reason, exception type and redacted message,
how many model calls it recorded (0 = nothing of the policy's reached the gateway,
so it failed around the agent rather than in a model call), its trial directory
and the redacted tail of that directory's logs. Bounded per trial, per group
(``lost_details_omitted`` counts the rest) and per island by
:mod:`yeto.rl.agentic.diagnostics`, and absent when nothing was lost. The tape
uploader copies it into the run store with the rest of the tape, so a group that
lost every trial -- and wrote no group data at all -- is still attributable.

Gateway call accounting (``agentic``, from the records proxy's records of each
trial the call settled, kept or ABORTED; a cancelled trial has none):
``chain_breaks`` by reason, ``sidecar_calls`` / ``sidecar_prompt_tokens`` /
``sidecar_completion_tokens`` by sidecar class (every known key, 0 when none;
:data:`CALL_ACCOUNTING`), ``rebase_trials`` (trials whose joined stream a
rebase restarted) and ``rebase_dropped_trainable_tokens`` (the policy tokens
those rebases turned into context: sampled, never trained).

Buffer sample (``engine_sampler.sample_record`` keys, so the trainer readers
are unchanged): ``tokens`` = prompt ids + response ids of the joined stream,
``response_length``, ``rollout_log_probs`` (0 at mask-0 positions),
``loss_mask`` (the response mask: 1 = sampled by the policy, 0 = tool output
and template tokens), ``reward``; ``metadata`` adds the trial outcome fields.

CompactionRL (a records proxy with a ``compaction`` config): a trial the proxy
compacted writes one sample per compaction segment (:func:`agentic_samples`)
into its group: the same ``group_index`` and ``index``, the trial's reward,
each segment's own tokens, mask, log-probs, top-K, R3 and weight versions, and
``metadata.compaction`` (``schema``, ``trajectory_id``, ``segment_index``,
``num_segments``, ``context_budget``, ``summary_ok``, ``kept_steps``, the
segment's trained tokens ``segment_tokens`` and those of the later segments
``tokens_after``; ``summary_ok``: the summary the segment ends with is whole,
None on the last; ``kept_steps``: steps its rebuilt context kept, None on the
first; ``summary_tokens``: tokens its summary turn generated, 0 on the last;
``retry_replays``: the trial's resent requests answered from a lost reply,
the same on every segment, None with replay off). Only the last segment can be ``truncated``: cut at
``max_response_len``, or the context filled (after the last compaction, or no
room for a summary request). A trial with no compaction is the sample above,
without ``metadata.compaction``; on a compacting proxy it is ``truncated`` too
when the context filled. The round event counts the trials that ended with no
room for a summary (``agentic.compaction_no_room``, only when there are any),
and the segments whose rebuilt context cut the task message or the kept last
step's tool output (``agentic.compaction_task_truncated`` /
``agentic.compaction_last_step_truncated``, likewise; ``metadata.compaction``
then carries ``task_truncated`` / ``last_step_truncated``).

Engine provenance (several engines behind an engine pool): the
records proxy names the engine of each turn (its provenance ``engine_id``, and
``migrated`` when the session moved to that engine for the call). A sample's
``metadata.provenance`` (and its group's buffer entry ``provenance``) is then
summed from its turns: the island's record plus ``engines`` {engine id:
{``turns``, ``tokens`` (the generated tokens of its turns), and the engine's
``device_family``, ``card_model``, ``engine``, ``engine_version``,
``precision``}} and ``engine_migrations`` (turns that moved a session). The
trainer side's per-source guard splits the group's tokens over these engines
(:func:`~.xhw_guard.split_tokens`; the helpers are in :mod:`.engine_provenance`). R3 is unchanged: the rows of the last turn,
whose prefill covers the whole stream (a turn on a new engine prefills it
again there). With one engine no turn names an engine: the provenance is the
island's record as before, with no more keys.

The trials run on one event loop thread kept for the island's life (the
recorder's HTTP server lives on that loop); the engine calls run in its
executor, sized to the in-flight limit. Groups are written on the calling
(sampler loop) thread only.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import dataclasses
import inspect
import logging
import os
import re
import statistics
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from yeto.rl.version_spans import AGENTIC_WEIGHT_SPANS

from .buffer_payload import (ENGINE_META, ROLLOUT_ROUTED_EXPERTS, ROLLOUT_TOP_LOGPROBS, ROLLOUT_TOP_LOGPROBS_IDS,
                             TOP_LOGPROBS_DTYPE, TOP_LOGPROBS_IDS_DTYPE, routed_experts_uint16)
from .engine_sampler import (DEFAULT_RELOAD_MAX_DEFER_S, ROUND_EVENT, EngineRound, PromptItem, dispense_position,
                             unique_prompt_ids)
from .sample_buffer import ShardFenced
from .policy_versions import engine_weight_version
from .sampler_breakers import trip
from .sampler_engine import (FINISH_LENGTH, FINISH_STOP, SamplerEngineError, returns_routed_experts,
                             supports_streaming, updates_during_generation)
from .timeline import (CALL_ACCOUNTING, COMPACTION_KEY, SIDECAR_CLASSES, CallTally,  # noqa: F401 - re-exported
                       CompactionTally, compaction_config, compaction_log_line, drained_fields, live_segments,
                       segment_bucket)
from .turn_switch import DEFAULT_TURN_S_PER_TOKEN, TurnSwitch, reloads_in_place
from .engine_provenance import TURN_ENGINE_ID, TURN_MIGRATED, group_provenance, sample_provenance  # noqa: F401

logger = logging.getLogger(__name__)
AGENT_TASK_KEY = "agent_task"
LOST_VERSION = "served_by_other_version"
def resolve_weight_switch(switch: str, engine: Any) -> str:
    """``auto`` -> ``live`` on an engine that updates during a generation, else ``drain``."""
    if switch != "auto":
        return switch
    return "live" if updates_during_generation(engine) else "drain"


LOST_DRAIN = "drain_timeout"  # cancelled when a drain reached its timeout
TURN_NEEDS_IN_PLACE = ("weight_switch turn needs an engine that loads a release into the running server "
                       "(engine.server.in_place_reload true): a restart would end every running model call "
                       "and hold the gate closed for the whole start")
LOST_SESSION_COLLISION = "session_collision"  # its recorder session id was already open
# held while no engine was up (a session host) past engine_hold_s, or the sampler stopped meanwhile
LOST_NO_ENGINE = "engine_unavailable"
WEIGHT_SWITCHES = ("auto", "drain", "live", "turn")
GROUP_EVENT = "rl_agentic_group"
# after a drain's timeout cancelled its trials: the longest wait for a cancelled trial to
# end before the drain stops waiting for it (a trial blocked in a sandbox tool call can
# ignore the cancel until its own agent timeout, an hour, with the engine idle)
ABANDON_GRACE_S = 120.0
# A call that waits (every slot busy, or held by detached trials) writes this event every
# WAIT_BEAT_S: the event tape keeps moving, and the wait and its cause can be read from it.
WAIT_EVENT = "rl_agentic_waiting"
WAIT_BEAT_S = 60.0
# After a draw that gave no task while trials still ran (a store dispenser holding its
# groups, no sandbox room for a whole group yet), the stream asks for the next round only
# once a trial ended, a group settled or this long passed: before, the loop drew an empty
# round every fraction of a second while one trial of a group ran on (measured on Modal:
# 100 rounds for 3 groups, which used up num_rollouts and ended the shard's data).
EMPTY_DRAW_HOLD_S = 30.0
CLOSE_WAIT_S = 2.0  # close(): the longest wait for the cancelled trials to end
LOOP_CLOSE_WAIT_S = 2.0  # LoopThread.close(): the longest wait for the loop's other tasks to end
RETRY_EVENT = "rl_agentic_trial_retry"
LOST_EVENT = "rl_agentic_trial_lost"  # one token_alignment loss: error, call, token window, trial_dir
# ``rl_agentic_group`` carries one bounded, redacted diagnostic per lost trial
# (``lost_details``: exception, model calls, trial log tail) for at most this many of
# them; the rest are counted in ``lost_details_omitted``
# (:mod:`yeto.rl.agentic.diagnostics` owns the collection and every size bound).
LOST_DETAILS_PER_GROUP = 3
DEFAULT_INFRA_RETRIES = 2  # per trial slot (spec agentic.infra_retries)
# A slot run again after an infrastructure failure waits backoff_s * 2**(attempt - 1) first,
# at most INFRA_RETRY_BACKOFF_MAX_S, less the time the failed trial already ran: a gateway
# that refuses connections fails a trial in milliseconds, and the retries ran back to back.
# AgenticRound's own default is no wait; round_factory reads spec agentic.infra_retry_backoff_s.
DEFAULT_INFRA_RETRY_BACKOFF_S = 5.0
INFRA_RETRY_BACKOFF_MAX_S = 60.0
# group endings (rl_agentic_group dropped_reason) that are not the infrastructure's either way
GROUP_DEFINITION_ERROR = "definition_error"  # every trial lost to the task's own definition
# a group lost only to an unreachable sandbox gateway: given out again without counting
# toward the dispenser's redo limit (StoreDispensedPrompts.written ``unreachable``)
GATEWAY_UNREACHABLE = "gateway_unreachable"
# Trial exceptions of a task definition the sandbox cannot run (a compose service unhealthy
# or exited): another sandbox fails the same way.
DEFINITION_EXCEPTIONS = frozenset({"ComposeDefinitionError"})
# A transport failure that never reached the gateway (DNS, refused or reset connection, a
# connect or read timeout), by the exception's class name as the clients report it
# (``agentenv_client._error_text``: "agentenv create failed: ConnectError: ..."), or a proxy
# in front of it answering that the gateway is down (502 / 503 / 504). A 500 is the gateway
# answering: an infrastructure failure that counts.
_UNREACHABLE_RE = re.compile(
    r"\b(?:ConnectError|ConnectTimeout|ReadTimeout|WriteTimeout|PoolTimeout|ConnectionError|"
    r"ConnectionRefusedError|ConnectionResetError|ConnectionAbortedError|RemoteProtocolError|"
    r"NetworkError|ProxyError|URLError|gaierror|AgentenvUnreachable)\b|Connection refused|"
    r"Connection reset|No route to host|Network is unreachable|Name or service not known|"
    r"nodename nor servname provided|Temporary failure in name resolution|\bHTTP (?:502|503|504)\b")
# The AgentENV client's class for a control-plane call the gateway did not answer
# (``agentenv_client.AgentenvUnreachable``: create, connect, set_network, set_ttl, fork,
# delete, list). Harbor records the class name, so it is told apart even when the call
# failed after the policy ran (e.g. the network policy put back after the agent phase).
UNREACHABLE_EXCEPTIONS = frozenset({"AgentenvUnreachable"})
# ABORTED reasons that are never an infrastructure failure before the policy ran: the outer
# wall-clock cap (a timeout; retrying it would favour short solutions), a closing gate, and the
# token checks of finish_sample
_NOT_INFRA = frozenset({"wall_clock_cap", "admission_draining", "token_alignment",
                        "prompt_exceeds_prompt_length", "policy_output_error"})
DRAIN_EVENT = "rl_agentic_drain"
# A trial whose sandbox provider or harness could not import a module (the image lacks
# that provider's dependency; harbor.trial.missing_module, not a racing first import of
# a package with an import cycle) is a configuration error, never retried; this many in
# a row (no trial that got further in between) stop the sampler (SandboxDependencyError)
DEPENDENCY_STREAK_N = 3
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")


class LoopThread:
    """One asyncio loop on a daemon thread; :meth:`run` blocks for a coroutine's result."""

    def __init__(self, *, workers: int) -> None:
        self.loop = asyncio.new_event_loop()
        self.loop.set_default_executor(concurrent.futures.ThreadPoolExecutor(max_workers=max(4, int(workers))))
        self.executors: list[concurrent.futures.Executor] = []  # more executors of the loop's work, shut at close
        self._thread = threading.Thread(target=self.loop.run_forever, name="agentic-round", daemon=True)
        self._thread.start()

    def run(self, coro: Any, timeout: float | None = None) -> Any:
        """``coro``'s result; with ``timeout``, a coroutine still running then is
        cancelled and :class:`TimeoutError` raised."""
        future = asyncio.run_coroutine_threadsafe(coro, self.loop)
        try:
            return future.result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            future.cancel()
            raise

    def cancel_pending(self, timeout_s: float) -> None:
        """Cancel every task still pending on the loop (a recorder request still in the
        engine: aiohttp does not cancel a handler whose client left) and give them up to
        ``timeout_s`` to end."""

        async def cancel() -> None:
            tasks = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.wait(tasks, timeout=timeout_s)

        if self._thread.is_alive() and not self.loop.is_closed():
            asyncio.run_coroutine_threadsafe(cancel(), self.loop).result(timeout=timeout_s + 5)

    def close(self) -> None:
        """Cancel what still runs on the loop, stop it and close it. A loop that is only
        stopped keeps its tasks and its selector until the garbage collector finds them,
        in whatever runs then ("Task was destroyed but it is pending!", unclosed loop)."""
        if self.loop.is_closed():
            return
        try:
            self.cancel_pending(LOOP_CLOSE_WAIT_S)
            if self._thread.is_alive():
                asyncio.run_coroutine_threadsafe(self.loop.shutdown_asyncgens(), self.loop).result(
                    timeout=LOOP_CLOSE_WAIT_S)
        except Exception:  # noqa: BLE001 - still stop the loop
            pass
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(timeout=10)
        if not self._thread.is_alive():
            self.loop.close()
        for executor in self.executors:
            executor.shutdown(wait=False, cancel_futures=True)


def session_id(*parts: Any) -> str:
    """A recorder session id (a URL path segment) from the round's names."""
    return _UNSAFE.sub("_", "-".join(str(p) for p in parts))[:180]


def _turn_versions(turns: Sequence[Any]) -> list[int]:
    versions = []
    for turn in turns:
        spans = getattr(turn, "weight_version_spans", ())
        if spans:
            versions.extend(v for a, b, v in spans if a < b)
        elif turn.policy_version is not None:
            versions.append(int(turn.policy_version))
    return versions


def agentic_sample(item: PromptItem, finished: Any, *, version: int, provenance: Mapping[str, str],
                   group_index: int, index: int, versions: tuple[int, int] | None = None,
                   engine_meta: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """One kept trial as a buffer sample (module doc). ``versions``: the oldest and
    newest weight version of its turns (``live``): ``weight_version`` is the
    oldest and ``final_weight_version`` (as :func:`~.engine_sampler.sample_record`'s)
    the newest."""
    trajectory, seg = finished.trajectory, finished.segments
    response = list(seg.response_ids)
    meta = trajectory.to_metadata()
    last = finished.turns[-1].finish_reason if finished.turns else None
    # A last turn the engine cut at its length limit ends the trajectory as
    # surely as a segment over max_response_len: both are truncated.
    truncated = seg.truncated or last == FINISH_LENGTH
    record = {
        "group_index": group_index, "index": index, "prompt": item.prompt,
        "response": "", "label": item.label,
        "tokens": list(seg.prompt_ids) + response, "response_length": len(response),
        "rollout_log_probs": [float(x) for x in seg.response_logprobs],
        "loss_mask": [int(m) for m in seg.response_mask],
        "reward": float(trajectory.reward),
        "status": "truncated" if truncated else "completed",
        "metadata": {**{k: v for k, v in item.metadata.items() if k != AGENT_TASK_KEY},
                     "prompt_id": item.prompt_id, "task_id": trajectory.task.task_id,
                     "trajectory_id": trajectory.task.trajectory_id,
                     "weight_version": engine_weight_version(int(version)),
                     "finish_reason": FINISH_LENGTH if truncated else (last or FINISH_STOP),
                     "prompt_tokens_known": True, "provenance": sample_provenance(provenance, finished.turns),
                     "agent_turns": len(finished.turns),
                     "thinking_tokens": sum(int(getattr(t, "thinking_tokens", 0) or 0) for t in finished.turns),
                     "agent": {k: meta[k] for k in ("yeto_agent_outcome", "outcome_reason", "eval_report",
                                                    "agent_metrics", "trial_dir")},
                     **({} if versions is None else
                        {"final_weight_version": engine_weight_version(int(versions[1]))})},
    }
    calls = getattr(seg, "weight_version_calls", ())
    if calls:
        # Only retained output tokens count. A trial may have queued before the
        # first observed version, or a rebase / response cut may have removed calls.
        retained = [v for call in calls for _, _, v in call]
        record["metadata"].update(weight_version=engine_weight_version(min(retained)),
                                  final_weight_version=engine_weight_version(max(retained)))
        record["metadata"][AGENTIC_WEIGHT_SPANS] = True
        record["weight_versions"] = [
            {"spans": [{"version": engine_weight_version(v), "abs_start": a, "abs_end": b}
                       for a, b, v in call],
             "prefill_spans": [], "output_start": call[0][0], "prompt_tokens": call[0][0]}
            for call in calls]
    # the rollout arrays under the single-turn sample's names and dtypes (sample_record)
    routed, top_ids = getattr(seg, "routed_experts", None), getattr(seg, "response_top_ids", None)
    if routed is not None:
        record[ROLLOUT_ROUTED_EXPERTS] = routed_experts_uint16(routed,
                                                               where=f"prompt {item.prompt_id}")
    if top_ids is not None:
        import numpy

        record[ROLLOUT_TOP_LOGPROBS_IDS] = numpy.asarray(top_ids).astype(TOP_LOGPROBS_IDS_DTYPE)
        record[ROLLOUT_TOP_LOGPROBS] = numpy.asarray(seg.response_top_logprobs).astype(TOP_LOGPROBS_DTYPE)
    if engine_meta is not None:
        record["metadata"][ENGINE_META] = dict(engine_meta)
    return record


COMPACTION_SCHEMA = 1
CONTEXT_FULL = "context_full"  # RecordingBackend's parse_error prefix when the prompt fills max_model_len
COMPACTION_NO_ROOM = "compaction_no_room"  # records.COMPACTION_NO_ROOM (not imported: the gateway is optional)
# Optional booleans of a rebuilt segment's ``metadata.compaction``: its rebuilt context cut the
# task message / the kept last step's tool output (records ``keep_task_message`` /
# ``keep_last_step_max_tokens``). The round event counts the segments with each set
# (``agentic.compaction_<flag>``, only when there are any).
COMPACTION_REBUILD_FLAGS = ("task_truncated", "last_step_truncated")
# Optional boolean of a segment that ends with a summary: it hit the summary turn's max_tokens
# before a complete summary (``summary_ok`` is False then; the turn trains as generated).
COMPACTION_SUMMARY_FLAGS = ("summary_truncated",)


def agentic_samples(item: PromptItem, finished: Any, *, version: int, provenance: Mapping[str, str],
                    group_index: int, index: int, versions: tuple[int, int] | None = None,
                    engine_meta: Mapping[str, Any] | None = None,
                    start_version: int | None = None, max_model_len: int | None = None) -> list[dict[str, Any]]:
    """One kept trial as its buffer samples (module doc): :func:`agentic_sample`
    for a trial with one stream; one sample per compaction segment for a
    compacted one (``finished.parts``: its segments with a trained token). ``version`` / ``versions``: the trial's
    (drain: every segment's; live: the fallback of a segment no turn version
    is known for). Live (``versions`` given), each segment's versions are its
    own turns' (the first segment's also the version served when the trial
    started, ``start_version``). ``max_model_len``: the engine context length, written
    into every segment's ``metadata.compaction`` when known (a segment can grow past
    ``context_budget`` up to it; the trainer checks its rows against it)."""
    parts = tuple(getattr(finished, "parts", ()) or ())
    if not parts:
        sample = agentic_sample(item, finished, version=version, provenance=provenance, group_index=group_index,
                                index=index, versions=versions, engine_meta=engine_meta)
        if getattr(finished, "compacting", False) and _context_full(finished.turns):
            # compaction on, yet the context filled (the summary request did not fit): truncated
            sample["status"], sample["metadata"]["finish_reason"] = "truncated", FINISH_LENGTH
        return [sample]
    trained = [int(sum(part.tokens.response_mask)) for part in parts]
    samples = []
    for number, part in enumerate(parts):
        lo = hi = int(version)
        if versions is not None:
            seen = _turn_versions(part.turns)
            if number == 0 and start_version is not None:
                seen.append(int(start_version))
            lo, hi = (min(seen), max(seen)) if seen else (int(versions[0]), int(versions[1]))
        one = dataclasses.replace(finished, segments=part.tokens, turns=part.turns, parts=())
        sample = agentic_sample(item, one, version=lo, provenance=provenance, group_index=group_index,
                                index=index, versions=None if versions is None else (lo, hi),
                                engine_meta=engine_meta)
        meta = sample["metadata"]
        if number < len(parts) - 1:  # it ended with its summary; the trial went on
            # a summary cut at its max_tokens is still the segment's end, not a truncated trial:
            # the engine's finish reason of the summary turn moves to summary_finish_reason
            sample["status"] = "completed"
            reason_key = "branch_finish_reason" if hasattr(part, "node_id") else "summary_finish_reason"
            meta[reason_key] = meta["finish_reason"]
            meta["finish_reason"] = FINISH_STOP
        elif _context_full(part.turns):  # full after the last compaction, or no room for a summary
            sample["status"], meta["finish_reason"] = "truncated", FINISH_LENGTH
        meta["compaction"] = {"schema": COMPACTION_SCHEMA, "trajectory_id": finished.trajectory.task.trajectory_id,
                              "segment_index": number, "num_segments": len(parts),
                              "context_budget": part.context_budget, "summary_ok": part.summary_ok,
                              "kept_steps": part.kept_steps, "segment_tokens": trained[number],
                              "tokens_after": sum(trained[number + 1:]),
                              "summary_tokens": int(part.summary_tokens), "retry_replays": part.retry_replays}
        if hasattr(part, "node_id"):
            meta["compaction"].update(branch_leaf=True, node_id=part.node_id,
                                      path_node_ids=list(part.path_node_ids),
                                      native_summary_nodes=list(part.native_summary_nodes))
        if max_model_len is not None:
            meta["compaction"]["max_model_len"] = int(max_model_len)
        for key in (*COMPACTION_SUMMARY_FLAGS, *COMPACTION_REBUILD_FLAGS):  # only from a records proxy that reports them
            if getattr(part, key, None) is not None:
                meta["compaction"][key] = bool(getattr(part, key))
        samples.append(sample)
    return samples


def _context_full(turns: Sequence[Any]) -> bool:
    return bool(turns) and str(getattr(turns[-1], "policy_error", None) or "").startswith(CONTEXT_FULL)


def compaction_no_room(finished: Any) -> bool:
    """The trial ended because its summary request did not fit (records ``compaction_no_room``)."""
    turns = getattr(finished, "turns", ())
    last = getattr(turns[-1], "policy_error", None) if turns else None
    return str(last or "").startswith(f"{CONTEXT_FULL}: {COMPACTION_NO_ROOM}")


def infra_failure(result: Any) -> str | None:
    """The failure name when ``result`` (a finished trial) is an
    infrastructure failure *before the policy produced anything* -- ABORTED with no
    model call recorded (sandbox start, image pull, agent install, a harness error)
    -- else None. Such a trial is unbiased to run again; a trial that called the
    model, a timeout and a policy-limit outcome are never retried."""
    from yeto.rl.agentic import Outcome
    from yeto.rl.agentic.outcome import POLICY_LIMIT_EXCEPTIONS
    from yeto.rl.harness.harbor.trial import NOT_RETRIED_EXCEPTIONS

    trajectory = getattr(result, "trajectory", None)
    if trajectory is None or trajectory.outcome is not Outcome.ABORTED or getattr(result, "turns", ()):
        return None
    name = str(trajectory.reason or "").split(":", 1)[0].strip() or "aborted"
    verdict = trajectory.verdict
    exc = None if verdict is None else verdict.exception_type
    if name in _NOT_INFRA or name in NOT_RETRIED_EXCEPTIONS or name in POLICY_LIMIT_EXCEPTIONS \
            or exc in NOT_RETRIED_EXCEPTIONS or exc in POLICY_LIMIT_EXCEPTIONS or missing_dependency(result):
        return None
    return name


def _abort_text(result: Any) -> tuple[str | None, str]:
    """``(exception type, "<reason> <message>")`` of an ABORTED trial (empty text otherwise)."""
    from yeto.rl.agentic import Outcome

    trajectory = getattr(result, "trajectory", None)
    if trajectory is None or trajectory.outcome is not Outcome.ABORTED:
        return None, ""
    verdict = trajectory.verdict
    exc = None if verdict is None else verdict.exception_type
    message = "" if verdict is None else str(getattr(verdict, "exception_message", "") or "")
    detail = str(getattr(trajectory, "error_detail", "") or "")
    return exc, " ".join(x for x in (str(trajectory.reason or ""), message, detail) if x)


def definition_error(result: Any) -> bool:
    """``result`` (a finished trial) is ABORTED on the task's own definition
    (:data:`DEFINITION_EXCEPTIONS`: a compose service unhealthy or exited, a project
    the sandbox cannot run): no other sandbox runs it either."""
    exc, text = _abort_text(result)
    name = text.split(":", 1)[0].strip()
    return exc in DEFINITION_EXCEPTIONS or name in DEFINITION_EXCEPTIONS


def gateway_unreachable(result: Any) -> bool:
    """``result`` (a finished trial) was ABORTED because the sandbox gateway did not
    answer. Such a failure says nothing about the task. Two shapes:

    * an infrastructure failure before the policy ran (:func:`infra_failure`) whose
      error is a transport error or 502 / 503 / 504 from a proxy in front of the
      gateway (:data:`_UNREACHABLE_RE`, any call: control plane or the envd data plane);
    * at any point, an AgentENV control-plane call the gateway did not answer
      (:data:`UNREACHABLE_EXCEPTIONS`, raised by the client by structure, not by text).
      After the policy ran only this one counts: a data-plane error then may be the
      agent's own doing (it can break envd inside its microVM, never the control plane).
    """
    exc, text = _abort_text(result)
    if not text and exc is None:
        return False
    name = str(result.trajectory.reason or "").split(":", 1)[0].strip()
    if infra_failure(result) is not None:
        return bool(_UNREACHABLE_RE.search(f"{exc or ''} {text}"))
    if name in _NOT_INFRA:  # e.g. the wall-clock cap: the trial was cut, whatever failed next
        return False
    return exc in UNREACHABLE_EXCEPTIONS or name in UNREACHABLE_EXCEPTIONS


def retry_backoff(base_s: float, attempt: int, ran_s: float | None = None) -> float:
    """Seconds slot attempt ``attempt`` (1 = the first retry) waits before it starts:
    ``base_s * 2**(attempt - 1)``, at most :data:`INFRA_RETRY_BACKOFF_MAX_S`, less what the
    failed trial ran (``ran_s``); 0 with ``base_s`` 0."""
    if base_s <= 0 or attempt < 1:
        return 0.0
    wait = min(INFRA_RETRY_BACKOFF_MAX_S, float(base_s) * 2 ** (int(attempt) - 1))
    return round(max(0.0, wait - float(ran_s or 0.0)), 3)


def missing_dependency(result: Any) -> str | None:
    """The import error of ``result`` (a finished trial) when it is ABORTED before any
    model call on an ``ImportError`` / ``ModuleNotFoundError`` that names a module the
    image does not have (its sandbox provider or harness module), else None. An import
    that raced another trial's first import of a package with an import cycle
    ("partially initialized module", :func:`~yeto.rl.harness.harbor.trial.missing_module`)
    is not one: it stays an infrastructure failure, retried."""
    from yeto.rl.agentic import Outcome
    from yeto.rl.harness.harbor.trial import missing_module

    trajectory = getattr(result, "trajectory", None)
    if trajectory is None or trajectory.outcome is not Outcome.ABORTED or getattr(result, "turns", ()):
        return None
    verdict = trajectory.verdict
    reason = str(trajectory.reason or "")
    head, _, tail = reason.partition(":")
    exc = (None if verdict is None else verdict.exception_type) or head.strip()
    message = (str(getattr(verdict, "exception_message", "") or "").strip() if verdict is not None else "") \
        or tail.strip()
    if not missing_module(exc, message):
        return None
    return f"{exc}: {message}" if message else exc


def retry_error(result: Any, name: str) -> tuple[str, str]:
    """``(exception type, short message)`` of an infrastructure failure for its retry
    event: the verdict's exception (a Harbor trial), else the harness exception that
    aborted the trial (``AgentTrajectory.error_detail``). The message is redacted (no
    secrets, no URL path or query) and cut to one short line
    (:func:`yeto.rl.engine.init_from_release.redact_detail`); empty when there is none."""
    trajectory = getattr(result, "trajectory", None)
    verdict = getattr(trajectory, "verdict", None)
    error_type = str(getattr(verdict, "exception_type", None) or name)
    raw = getattr(verdict, "exception_message", "") if verdict is not None else ""
    raw = raw or getattr(trajectory, "error_detail", "") or ""
    if not raw:
        return error_type, ""
    try:
        from .init_from_release import redact_detail  # noqa: PLC0415

        return error_type, redact_detail(raw)
    except Exception:  # noqa: BLE001 - a detail never fails the retry
        return error_type, ""


class _Lost:
    """A trial that ended without a result (cancelled at a drain's timeout or at close)."""

    def __init__(self, reason: str) -> None:
        self.reason = reason


@dataclasses.dataclass(eq=False)
class _Group:
    """One task's ``n`` trials in the stream (registered together, written together)."""

    rollout_id: int
    position: int  # in its round
    item: PromptItem
    sessions: list[str]
    started: int = 0  # trials started
    done: int = 0  # trials ended
    results: list[Any] = dataclasses.field(default_factory=list)
    trial_s: list[float | None] = dataclasses.field(default_factory=list)
    start_versions: list[int | None] = dataclasses.field(default_factory=list)
    version: int | None = None  # the served version when its first trial started
    started_at: float | None = None
    busy_at_start: float = 0.0
    drain_at_start: float = 0.0
    utilization: float | None = None  # mean trials in flight / max_in_flight over its life
    drain_s: float = 0.0  # drain waits during its life
    retry_slots: deque = dataclasses.field(default_factory=deque)  # slots to run again
    retries: list[int] = dataclasses.field(default_factory=list)  # infra retries per slot
    retry_reasons: list[str] = dataclasses.field(default_factory=list)
    backoff: dict[int, float] = dataclasses.field(default_factory=dict)  # slot -> wait before its retry
    abandoned: bool = False  # a drain timed out on it: no slot of it runs again
    # failed engine loads counted when its first trial started (AgenticRound.weights_state);
    # None: a trial of it started while a failed load awaited its restart
    weights_mark: int | None = 0

    def __post_init__(self) -> None:
        n = len(self.sessions)
        self.results, self.trial_s, self.start_versions = [None] * n, [None] * n, [None] * n
        self.retries = [0] * n
        self.base_sessions = list(self.sessions)

    @property
    def pending(self) -> bool:
        """Trials still to start: unstarted slots or slots to run again."""
        return self.started < len(self.sessions) or bool(self.retry_slots)

    @property
    def spot(self) -> int | None:
        return dispense_position(self.item)

    @property
    def group_key(self) -> str:
        """Prompt-group routing key shared by all trials (including retries) of this group."""
        return f"r{self.rollout_id}:{self.item.prompt_id}"


@dataclasses.dataclass
class _RoundState:
    """A round (rollout id) with groups not settled yet: its data cursor (taken when
    it drew its prompts) and how many of its groups are still open."""

    cursor: Mapping[str, int] | None
    open: int


@dataclasses.dataclass
class _Tally:
    """What one call (or the flush) settled: the round event's fields."""

    trials: int = 0
    written: int = 0
    dropped: int = 0
    small: int = 0
    # (round the group was given out in, wall time it was dropped) per group below min_samples:
    # a group of an earlier round can settle in this call (design 8.1, rl_breaker rollout_id)
    small_at: list[tuple[int, float]] = dataclasses.field(default_factory=list)
    tokens: int = 0
    samples: int = 0
    lost: Counter[str] = dataclasses.field(default_factory=Counter)
    finish: Counter[str] = dataclasses.field(default_factory=Counter)
    rewards: list[float] = dataclasses.field(default_factory=list)
    lengths: list[int] = dataclasses.field(default_factory=list)
    retried: Counter[str] = dataclasses.field(default_factory=Counter)  # infra retries
    zero_variance: int = 0  # groups not written for one reward on every kept trial
    refilled: int = 0  # groups written whole only thanks to a retry
    no_room: int = 0  # kept trials that ended with no room for a compaction summary
    rebuild_cuts: Counter[str] = dataclasses.field(default_factory=Counter)  # COMPACTION_REBUILD_FLAGS set
    compaction: CompactionTally = dataclasses.field(default_factory=CompactionTally)  # written samples
    calls: CallTally = dataclasses.field(default_factory=CallTally)  # gateway call accounting (module doc)
    fast_lane_promoted: int = 0
    fast_lane_demoted: int = 0
    fast_lane_calls: int = 0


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


def _by_round(entries: Sequence[tuple[int, float]]) -> list[tuple[int, list[float]]]:
    """``[(round, wall time)]`` -> ``[(round, [wall times])]`` by round."""
    out: dict[int, list[float]] = {}
    for origin, at in entries:
        out.setdefault(int(origin), []).append(float(at))
    return sorted(out.items())


def _late(origin: int, reported: int, what: str) -> str:
    """``rl_breaker`` detail of drops in round ``origin`` written at the end of call ``reported``."""
    return f"round {origin}: {what}" + ("" if origin == reported else f" (reported at the end of round {reported})")


def _when_fields(origin: int, reported: int, at: Sequence[float]) -> dict[str, Any]:
    return {"rollout_id": int(origin), "reported_rollout_id": int(reported),
            "first_unix": round(min(at), 3), "last_unix": round(max(at), 3)}


class AgenticRound(EngineRound):
    """``generate(rollout_id)`` of the sampler loop for agentic tasks (module doc).

    ``recorder``: a :class:`~yeto.rl.agentic.TokenRecorder` in front of this
    island's engine; ``harness``: an :class:`~yeto.rl.agentic.AgentHarness`;
    ``task_defaults``: :meth:`AgentTask.from_mapping` defaults (provider, agent
    version, model name, budget); ``sampling_params``: what each recorder
    session is opened with (checked against the proxy's signed sampling).

    Streaming (module doc): ``weight_switch`` ``auto`` (default: ``live``
    when the engine updates during a generation, else ``drain``), ``drain``,
    ``live`` or ``turn`` (``turn_switch``: the :class:`~.turn_switch.TurnSwitch`
    the recorder's proxy calls the engine through); ``drain_timeout_s``: the longest drain before the trials still
    running are cancelled (None: wait for them; each is capped by its
    ``AgentBudget``); ``release_poll_s``: how often a drain-mode call reads the
    pending release; ``wait_s``: the calling thread's wake-up period.

    ``infra_retries``: a trial that failed on infrastructure before
    the policy produced anything (:func:`infra_failure`) runs again in its slot
    with a new session, at most this many times per slot, so its group is still
    written whole instead of short (dropped by a trainer that trains whole
    groups). No trial gets a wall-clock cap beyond its own budget.
    ``infra_retry_backoff_s``: such a retry first waits :func:`retry_backoff`
    (holding its in-flight slot; a drain or close cancels the wait like a trial).

    A group not written because every trial was lost to the task's own definition
    (:func:`definition_error`) ends ``definition_error``: the store dispenser settles
    its task ``dropped``. A group lost only to an unreachable gateway
    (:func:`gateway_unreachable`) is given out again without counting toward the
    redo limit (``unreachable``).

    ``infra_streak``: groups in a row lost to infrastructure
    (:class:`~.infra_streak.InfraStreak`, breaker ``sampler.infra_streak``; None:
    not counted). Its ``pause`` action holds the store dispenser's new claims."""

    streams = True  # build_engine_sampler wires the follower to the stream

    def __init__(self, engine: Any, writer: Any, *, recorder: Any, harness: Any, max_in_flight: int,
                 max_response_len: int, max_prompt_len: int | None = None, min_samples: int = 2,
                 task_defaults: Mapping[str, Any] | None = None,
                 harness_mix: Sequence[str] | None = None, harness_mix_seed: int = 42,
                 sampling_params: Mapping[str, Any] | None = None,
                 loop: LoopThread | None = None, weight_switch: str = "auto",
                 drain_timeout_s: float | None = None, release_poll_s: float = 5.0, wait_s: float = 0.5,
                 abandon_grace_s: float = ABANDON_GRACE_S,
                 infra_retries: int = DEFAULT_INFRA_RETRIES, infra_streak: Any = None,
                 infra_retry_backoff_s: float = 0.0, drop_zero_variance: bool = False,
                 clock: Callable[[], float] = time.monotonic,
                 warmup_max_in_flight: int | None = None, turn_switch: Any = None,
                 engine_waits: bool = False, wal: Any = None, fast_lane: Any = None,
                 progress_table: Any = None, **kwargs: Any) -> None:
        kwargs.setdefault("reward", lambda item, completion: 0.0)  # the verifier's reward is used
        super().__init__(engine, writer, **kwargs)
        if int(min_samples) < 1 or int(min_samples) > int(self.sampling.n):
            raise ValueError(f"min_samples must be in [1, n={self.sampling.n}], got {min_samples}")
        if weight_switch not in WEIGHT_SWITCHES:
            raise ValueError(f"weight_switch must be one of {WEIGHT_SWITCHES}, got {weight_switch!r}")
        weight_switch = resolve_weight_switch(weight_switch, engine)
        if weight_switch == "live" and not updates_during_generation(engine):
            raise ValueError("weight_switch live needs an engine that updates its weights during a "
                             "generation (updates_during_generation)")
        if weight_switch == "turn":
            if turn_switch is None:
                raise ValueError("weight_switch turn needs the TurnSwitch the records proxy calls the engine through")
            if not reloads_in_place(engine):
                raise ValueError(TURN_NEEDS_IN_PLACE)
            turn_switch.emit = self.emit
        self.turn_switch = turn_switch if weight_switch == "turn" else None
        # a session host's engine pool: with no engine up the calls wait in the pool, a round is no error
        self.engine_waits = bool(engine_waits)
        # optional SessionWAL for durable SessionHost persistence/recovery (None: pure in-memory)
        self.wal = wal
        self.recorder = recorder
        self.harness = harness
        self.max_in_flight = int(max_in_flight)
        # round_factory doc: until the trainer has trained (trainer_trained), at most this many trials
        self.warmup_max_in_flight = None if warmup_max_in_flight is None else int(warmup_max_in_flight)
        self.trainer_trained: Callable[[], bool] = lambda: True  # the sampler wires the store's answer
        self._warm = self.warmup_max_in_flight is None
        self.max_response_len = int(max_response_len)
        self.max_prompt_len = None if max_prompt_len is None else int(max_prompt_len)
        self.min_samples = int(min_samples)
        self.task_defaults = dict(task_defaults or {})
        self.harness_mix = tuple(harness_mix or ())
        self.harness_mix_seed = harness_mix_seed
        self.sampling_params = dict(sampling_params or {"temperature": self.sampling.temperature,
                                                        "top_p": self.sampling.top_p})
        # The round imports harbor lazily on two threads: the caller's (the round's breaker
        # events) and the loop's (a finished trial's infra-failure check). harbor/__init__
        # imports .trial, which imports the package back, so a first import of both at once
        # fails (ImportError on a partially initialized module, or _DeadlockError). Imported
        # here, before the loop runs anything, it is already loaded on both. A HarborHarness
        # has loaded it before; another harness (a test stub) had not. The package imports
        # no optional dependency at its top; if it ever fails, the lazy imports stay as before.
        try:
            import yeto.rl.harness.harbor  # noqa: F401
        except ImportError:
            pass
        self.loop = loop or LoopThread(workers=self.max_in_flight + 8)
        self.lost: Counter[str] = Counter()  # over the island's life
        self.trials = 0
        self.weight_switch = weight_switch
        self.live = weight_switch == "live"
        # live / turn: releases load while trials run (the follower's live_update), no drain;
        # a trial keeps its turns' versions (the oldest is its behavior version)
        self.loads_in_round = weight_switch in ("live", "turn")
        self.drain_timeout_s = None if drain_timeout_s is None else float(drain_timeout_s)
        self.abandon_grace_s = float(abandon_grace_s)
        self._detached: set[asyncio.Task] = set()  # cancelled trials the drain stopped waiting for
        self._closing: set[asyncio.Task] = set()  # recorder sessions of detached trials being closed
        self._closed = False  # close() ran (or runs): a second close does nothing
        self.detached_total = 0
        self.release_poll_s = float(release_poll_s)
        self.wait_s = float(wait_s)
        self.clock = self.monotonic = clock  # also the group write wait (EngineRound._write_refusal)
        if int(infra_retries) < 0:
            raise ValueError(f"infra_retries must be >= 0, got {infra_retries}")
        self.infra_retries = int(infra_retries)
        if not 0 <= float(infra_retry_backoff_s) < float("inf"):
            raise ValueError(f"infra_retry_backoff_s must be a number >= 0, got {infra_retry_backoff_s}")
        self.infra_retry_backoff_s = float(infra_retry_backoff_s)
        # spec drop_zero_variance_groups (build_engine_sampler sets it): a group whose kept
        # trials all scored the same reward is not written; its task is settled dropped
        self.drop_zero_variance = bool(drop_zero_variance)
        self.zero_variance_total = 0
        self.retries_total: Counter[str] = Counter()  # over the island's life (loop thread)
        self.retries_exhausted = 0
        # (round, wall time) per slot out of retries not yet in an rl_breaker (loop thread appends)
        self._exhausted_at: deque[tuple[int, float]] = deque()
        self._retry_events: deque[dict[str, Any]] = deque()
        self.infra_streak = infra_streak
        if infra_streak is not None:
            infra_streak.emit = self.emit
            if infra_streak.action == "pause":
                if hasattr(self.prompts, "paused"):  # the store dispenser: no new claim while paused
                    self.prompts.paused = infra_streak.paused
                else:
                    logger.warning("sampler.infra_streak action pause needs the store dispenser "
                                   "(prompts.dispense backend store); it only warns here")
        # the seq of a release newer than the served one (build_engine_sampler: the follower's)
        self.release_pending: Callable[[], int | None] = lambda: None
        # True once the pending release is on local disk (build_engine_sampler: the
        # follower's prefetch, which starts its background download): a drain starts
        # only then, so the engine keeps generating while the release downloads and
        # the loop loads it as soon as the drain ends
        # May return the seq of the release that is ready instead of True: the drain is
        # then for that release (the follower loads it even when a newer one was
        # published meanwhile).
        self.release_ready: Callable[[], int | bool] = lambda: True
        # (clean, failed loads): False while a failed load awaits its restart, and how many loads
        # failed after touching it (build_engine_sampler: the loader's). A group whose trials
        # ran across such a failure is not written: a forced or live load that failed part
        # way leaves served_version at the old version while the weights are neither release.
        self.weights_state: Callable[[], tuple[bool, int]] = lambda: (True, 0)
        self.validation_pending: Callable[[], bool] = lambda: False
        self.check_refresh: Callable[[], None] = lambda: None
        # the stream: the loop thread starts and ends trials, the calling thread settles groups
        self._gate: Any = None
        self._queue: deque[_Group] = deque()  # groups with trials not started yet
        self._running: dict[asyncio.Task, tuple[_Group, int]] = {}
        # (trials running, clock) at the last draw that gave no task (None: it gave some)
        self._empty_draw: tuple[int, float] | None = None
        self._finished: deque[_Group] = deque()  # groups whose trials all ended, not settled
        self._unsettled: list[_Group] = []
        self._rounds: dict[int, _RoundState] = {}
        # a session host stopped by a signal (engine_sampler_entry.HostStopSignals): no new group starts
        # and the stream hands back at once (settle_stopped then settles the started groups). Read on
        # the loop thread: keep it a flag read
        self.stops_new_groups: Callable[[], bool] = lambda: False
        self._left_unstarted = False
        self._wake = threading.Event()
        self._error: BaseException | None = None
        self._dependency_streak = 0  # trials in a row that could not import their provider's module
        self.session_collisions = 0  # trials lost to a recorder session id already open
        self._open_started = 0  # groups with a trial started and one not ended
        self._drain_started: float | None = None  # drain state (calling thread)
        self._drain_cut_at: float | None = None  # when the drain's timeout cancelled its trials
        self._drain_abandoned = 0
        self._drain_detached = 0
        self._drain_by_segments: Counter[str] = Counter()  # metrics: the cut trials by segment count
        self._drained_segments: dict[str, int | None] = {}  # metrics: session -> segments when cut
        self._drain_id = 0
        self._drain_quiet_at: float | None = None  # when the drain's last trial ended
        self._drain_timer: asyncio.TimerHandle | None = None  # loop thread
        self._paused = False  # draining: no new group starts
        # a session host: False while no engine is up, and then no queued trial starts (the
        # running ones wait in the pool); None: always. After engine_hold_s without an engine
        # (None: no limit), or on a stop, the held trials end as lost (LOST_NO_ENGINE)
        self.engines_up: Callable[[], bool] | None = None
        self.engine_hold_s: float | None = None
        self._no_engine_since: float | None = None
        self._cancel_reason = LOST_DRAIN
        self._busy, self._busy_mark = 0.0, clock()  # trial-seconds in flight
        self._drain_total, self._drain_since = 0.0, None
        self._drain_seq: int | None = None
        self._drain_in_flight = 0
        self._drained_seq: int | None = None
        self._pending_seq: int | None = None
        self._release_read = -float("inf")
        self._pending_ready = False
        self._outcomes_mark: dict[str, int] = {}
        self._last_rollout: int | None = None
        # diagnostic bytes this island may still put on its tape (diagnostics.DetailBudget,
        # built on the first lost trial: the agentic package is imported lazily here)
        self._lost_budget: Any = None
        # optional GroupProgressTable for group-blocking fast-lane scheduling (default off)
        self.fast_lane: Any = None
        self.progress_table: Any = None
        if progress_table is not None:
            self.progress_table = progress_table
            self.fast_lane = getattr(progress_table, "config", fast_lane)
        elif fast_lane is not None and getattr(fast_lane, "enabled", False):
            from .group_progress import GroupProgressTable  # noqa: PLC0415

            self.fast_lane = fast_lane
            self.progress_table = GroupProgressTable(
                fast_lane, max_in_flight=self.in_flight_cap(), clock=self.clock)
        if self.progress_table is not None:
            setter = getattr(self.recorder, "set_progress_table", None)
            if callable(setter):
                setter(self.progress_table)

    def _lost_detail(self, result: Any, *, reason: str, trial: int) -> dict[str, Any] | None:
        """One lost trial's bounded, redacted evidence for the group event, or None
        (:func:`yeto.rl.agentic.diagnostics.lost_trial_detail`).

        Never raises: this runs while a group is being settled, and a group that would
        have trained must not be lost to the collection of a diagnostic about another."""
        try:
            from yeto.rl.agentic.diagnostics import DetailBudget, lost_trial_detail  # noqa: PLC0415

            if self._lost_budget is None:
                self._lost_budget = DetailBudget()
            return lost_trial_detail(result, reason=reason, trial=trial, budget=self._lost_budget)
        except Exception as exc:  # noqa: BLE001 - diagnosis never costs a group
            logger.warning("lost trial %s (%s): no diagnostic, %r", trial, reason, exc)
            return None

    def holds_weights(self) -> bool:
        """``drain``: True while a group's trials run (the follower loads nothing then).
        ``turn``: False only while the switch's gate is closed and no model call runs
        on the engine (:meth:`~.turn_switch.TurnSwitch.holds_weights`)."""
        if self.turn_switch is not None:
            return self.turn_switch.holds_weights()
        return self._open_started > 0

    def close(self) -> int:
        """End of the island: cancel the trials still running, delete the pooled
        boat sandboxes (the account returns to the sandboxes other runs hold), then
        stop the recorder's server and the loop; returns the VMs deleted. The loop runs
        while the pools are deleted, so a cancelled trial's cleanup that outlives the
        trials' grace (a sandbox delete under ``asyncio.shield``) still runs then. Only
        the recorder's own connections are cut, and only the loop's close cancels what
        is left on it. A second close does nothing."""
        if self._closed:
            return 0
        self._closed = True
        deleted = 0
        stopping = None
        try:
            try:
                self._on_loop(self._cancel_all, "closed", timeout=CLOSE_WAIT_S + 5)  # bounded: a blocked loop
                stopping = self._start_recorder_stop()
                self.loop.run(self._wait_cancelled(CLOSE_WAIT_S), timeout=CLOSE_WAIT_S + 5)
            except Exception:  # noqa: BLE001 - the loop may be gone already
                pass
            from yeto.rl.harness.harbor.boat_pool import close_pools_now

            deleted = int(close_pools_now() or 0)
        finally:
            if self.progress_table is not None:
                self.progress_table.clear()
            try:
                self._finish_recorder_stop(stopping)
            finally:
                self.loop.close()
        self.emit("rl_agentic_close", boat_vms_deleted=deleted, lost_total=dict(sorted(self.lost.items())),
                  trials_total=self.trials)
        return deleted

    def _start_recorder_stop(self) -> concurrent.futures.Future | None:
        """Start stopping the recorder's HTTP server on this round's loop, once the
        trials are cancelled: it stops listening and, within the trials' grace (twice the
        recorder's ``SHUTDOWN_TIMEOUT_S``), cancels the requests still in it (aiohttp does
        not cancel a handler whose client left) and waits for them. Nothing else on the
        loop is touched."""
        aclose = getattr(self.recorder, "aclose", None)
        if aclose is None:
            return None
        return asyncio.run_coroutine_threadsafe(aclose(), self.loop.loop)

    def _finish_recorder_stop(self, stopping: concurrent.futures.Future | None) -> None:
        """Wait (bounded) for the server stop :meth:`_start_recorder_stop` started, then
        for the trials it ended: a trial whose request the stop cut sees the connection
        close a few loop turns later, and ends then rather than by the loop's close.
        Errors do not fail the close (the loop closes anyway)."""
        if stopping is None:
            return
        from yeto.rl.harness.gateway.recorder import SHUTDOWN_TIMEOUT_S

        try:
            stopping.result(timeout=2 * SHUTDOWN_TIMEOUT_S + 1)
            self.loop.run(self._wait_cancelled(SHUTDOWN_TIMEOUT_S), timeout=SHUTDOWN_TIMEOUT_S + 5)
        except (Exception, asyncio.CancelledError):  # noqa: BLE001 - the loop closes anyway
            stopping.cancel()

    # ------------------------------------------------------------------ trials
    def _task(self, item: PromptItem, session: str) -> Any:
        from yeto.rl.agentic import AgentTask, HarnessConfigError

        row = item.metadata.get(AGENT_TASK_KEY)
        if not isinstance(row, Mapping):
            raise HarnessConfigError(f"prompt {item.prompt_id}: no {AGENT_TASK_KEY} mapping")
        try:
            task = AgentTask.from_mapping(row, defaults=self.task_defaults, harness_mix=self.harness_mix,
                                          harness_mix_seed=self.harness_mix_seed)
        except ValueError as exc:
            raise HarnessConfigError(f"prompt {item.prompt_id}: {exc}") from exc
        return dataclasses.replace(task, trajectory_id=session)

    async def _trial(self, item: PromptItem, session: str, gate: Any, *,
                     group_key: str | None = None, slot_index: int = 0, attempt: int = 0) -> Any:
        from yeto.rl.agentic import Outcome, run_agent_task
        from yeto.rl.agentic.finish import finish_sample

        task = self._task(item, session)
        open_kw: dict[str, Any] = {}
        if group_key is not None and _accepts_kwarg(self.recorder.open, "group_key"):
            open_kw["group_key"] = group_key
        endpoint = await self.recorder.open(session, self.sampling_params, **open_kw)
        wal = self.wal
        handle_tok = None
        durable_tok = None
        if wal is not None and group_key is not None:
            from yeto.sandbox.handle import DURABLE_AGENT_MODE, SANDBOX_HANDLE_CALLBACK

            from .session_wal import TRIAL_OPENING, TRIAL_RUNNING

            token_fn = getattr(self.recorder, "token", None)
            proxy_token = str(token_fn(session)) if callable(token_fn) else ""
            wal.upsert_trial(
                session,
                group_key=group_key,
                slot_index=int(slot_index),
                attempt=int(attempt),
                proxy_token=proxy_token,
                status=TRIAL_OPENING,
            )

            def _on_sandbox_handle(handle: Any, sentinel_path: str | None) -> None:
                h_dict = handle.to_dict() if hasattr(handle, "to_dict") else dict(handle)
                wal.update_trial(
                    session,
                    sandbox_handle=h_dict,
                    agent_sentinel_path=sentinel_path,
                    status=TRIAL_RUNNING,
                )

            handle_tok = SANDBOX_HANDLE_CALLBACK.set(_on_sandbox_handle)
            durable_tok = DURABLE_AGENT_MODE.set(True)
        try:
            trajectory = await run_agent_task(task, self.harness, endpoint, gate)
        except BaseException as exc:
            if wal is not None and not isinstance(exc, asyncio.CancelledError):
                from .session_wal import TRIAL_FAILED

                wal.update_trial(session, status=TRIAL_FAILED)
            try:
                await self.recorder.close(session)
            except Exception:  # noqa: BLE001 - the trial's error is the one to report
                pass
            raise
        finally:
            if handle_tok is not None:
                from yeto.sandbox.handle import DURABLE_AGENT_MODE, SANDBOX_HANDLE_CALLBACK

                SANDBOX_HANDLE_CALLBACK.reset(handle_tok)
                if durable_tok is not None:
                    DURABLE_AGENT_MODE.reset(durable_tok)
        if wal is not None:
            from .session_recovery import serialize_verdict
            from .session_wal import TRIAL_COMPLETED, TRIAL_FAILED

            if trajectory.outcome is Outcome.ABORTED:
                wal.update_trial(session, status=TRIAL_FAILED)
            else:
                wal.update_trial(session, status=TRIAL_COMPLETED, verdict=serialize_verdict(trajectory))
        return await finish_sample(trajectory, self.recorder, session, gate.metrics,
                                   max_response_len=self.max_response_len, max_prompt_len=self.max_prompt_len,
                                   segmented=True)  # one sample per compaction segment (module doc)

    async def _reattach_trial(self, item: PromptItem, session: str, gate: Any, recovered: Any,
                              endpoint: str) -> Any:
        """Monitor a reattached live trial after durable SessionHost recovery and finish its sample."""
        from yeto.rl.agentic import AgentTrajectory, Outcome
        from yeto.rl.agentic.finish import finish_sample
        from yeto.rl.agentic.outcome import classify

        task = self._task(item, session)
        reattach_fn = getattr(self.harness, "reattach", None)
        wal = self.wal
        try:
            if not callable(reattach_fn):
                raise RuntimeError(f"harness {type(self.harness).__name__} does not support durable reattach")
            async with gate.admit() as admission:
                verdict = await asyncio.wait_for(
                    reattach_fn(task, endpoint, recovered.handle,
                                sentinel_path=recovered.trial.agent_sentinel_path),
                    timeout=task.budget.wall_clock_s,
                )
            outcome, reward, reason = classify(
                verdict, abort_timeout_without_verifier=task.abort_timeout_without_verifier)
            trajectory = AgentTrajectory(
                task=task, outcome=outcome, reward=reward, reason=reason,
                verdict=verdict, policy_version=admission.policy_version,
            )
            gate.metrics.record_outcome(trajectory.outcome)
            if wal is not None:
                from .session_recovery import serialize_verdict
                from .session_wal import TRIAL_COMPLETED, TRIAL_FAILED

                if trajectory.outcome is Outcome.ABORTED:
                    wal.update_trial(session, status=TRIAL_FAILED)
                else:
                    wal.update_trial(session, status=TRIAL_COMPLETED, verdict=serialize_verdict(trajectory))
        except asyncio.CancelledError:
            try:
                await self.recorder.close(session)
            except Exception:  # noqa: BLE001
                pass
            raise
        except Exception as exc:  # noqa: BLE001 - reattach failure is infrastructure ABORTED
            if wal is not None:
                from .session_wal import TRIAL_FAILED

                wal.update_trial(session, status=TRIAL_FAILED)
            trajectory = AgentTrajectory(
                task=task, outcome=Outcome.ABORTED, reward=0.0,
                reason=f"reattach_failed:{type(exc).__name__}",
                verdict=None,
                policy_version=self.engine.served_version(),
                error_detail=str(exc)[:2000],
            )
            gate.metrics.record_outcome(trajectory.outcome)
        return await finish_sample(trajectory, self.recorder, session, gate.metrics,
                                   max_response_len=self.max_response_len, max_prompt_len=self.max_prompt_len,
                                   segmented=True)

    async def _reattach_timed(self, group: _Group, j: int, recovered: Any, endpoint: str, started: float) -> Any:
        try:
            return await self._reattach_trial(group.item, group.sessions[j], self._gate, recovered, endpoint)
        finally:
            group.trial_s[j] = round(self.clock() - started, 3)

    def recover_from_plan(self, plan: Any) -> int:
        """Phase 4 of durable SessionHost recovery: restore trajectories in the records
        proxy before starting its HTTP socket, reattach live sandboxes, replay completed
        verdicts, retry failed slots, and emit ``rl_session_host_recovered``."""
        from .session_recovery import (
            LOST_HOST_CRASH_SANDBOX_LOST,
            RECOVERED_EVENT,
            deserialize_trajectory,
        )

        if not plan.recovered_groups:
            self.emit(RECOVERED_EVENT, **plan.event_fields())
            return 0

        async def _apply() -> int:
            from yeto.rl.agentic import AdmissionGate, AgentTrajectory, Outcome
            from yeto.rl.agentic.finish import FinishedSample, finish_sample

            if self._gate is None:
                self._gate = AdmissionGate(self.max_in_flight, policy_version=self.engine.served_version)

            # 4a: register every surviving/completed trajectory under its original URL token BEFORE listening.
            restore_fn = getattr(self.recorder, "restore", None)
            if not callable(restore_fn):
                raise RuntimeError(f"recorder {type(self.recorder).__name__} does not support durable restore")
            reattach_tids: set[str] = set()
            for rg in plan.recovered_groups:
                for rt in rg.trials_by_slot.values():
                    if rt.state in ("reattach", "completed"):
                        await restore_fn(
                            rt.trial.trajectory_id,
                            rt.trial.proxy_token,
                            self.sampling_params,
                            sessions=rt.sessions,
                            group_key=rg.group.group_key,
                            start_server=False,
                        )
                        if rt.state == "reattach":
                            reattach_tids.add(rt.trial.trajectory_id)

            # 4b: bind and start the records proxy HTTP server on its original proxy_listen.
            base_url = await self.recorder.start()
            endpoints = {
                tid: f"{base_url}{self.recorder.proxy.path(tid)}/v1"
                for tid in reattach_tids
            }

            # 4c: rebuild _Group state, reattach running trials, finish completed ones, queue retries/unstarted.
            prefix = self.incarnation or "s"
            now = self.clock()
            ready, failed_loads = self.weights_state()
            for rg in plan.recovered_groups:
                rid = int(rg.group.rollout_id)
                base_sessions = [
                    session_id(prefix, f"r{rid}", rg.item.prompt_id, j)
                    for j in range(self.sampling.n)
                ]
                group = _Group(rid, int(rg.group.position), rg.item, list(base_sessions))
                group.version = (
                    int(rg.group.group_version)
                    if rg.group.group_version is not None
                    else self.engine.served_version()
                )
                group.started_at = now
                group.busy_at_start = self._busy_now()
                group.drain_at_start = self._drain_now()
                group.weights_mark = failed_loads if ready else None
                group.started = len(group.sessions)
                if rid in self._rounds:
                    self._rounds[rid].open += 1
                else:
                    self._rounds[rid] = _RoundState(cursor=rg.group.round_cursor, open=1)
                self._unsettled.append(group)
                self._open_started += 1
                self._last_rollout = rid if self._last_rollout is None else max(self._last_rollout, rid)
                if self.progress_table is not None:
                    self.progress_table.register_group(
                        group.group_key, rollout_id=group.rollout_id,
                        total_trials=len(group.sessions), started_at=now)

                done_now = 0
                for j in range(self.sampling.n):
                    rt = rg.trials_by_slot.get(j)
                    group.start_versions[j] = group.version
                    if rt is None:
                        group.retry_slots.append(j)
                        if group not in self._queue:
                            self._queue.append(group)
                        continue
                    group.sessions[j] = rt.trial.trajectory_id
                    group.retries[j] = int(rt.trial.attempt)
                    if self.progress_table is not None:
                        self.progress_table.on_trial_start(
                            group.group_key, version=group.version, is_retry=False,
                            now=now, pool_version=self.engine.served_version())
                    if rt.state == "completed":
                        task = self._task(rg.item, rt.trial.trajectory_id)
                        traj = deserialize_trajectory(task, rt.trial.verdict or {})
                        finished = await finish_sample(
                            traj, self.recorder, rt.trial.trajectory_id, self._gate.metrics,
                            max_response_len=self.max_response_len, max_prompt_len=self.max_prompt_len,
                            segmented=True,
                        )
                        group.results[j] = finished
                        done_now += 1
                    elif rt.state == "reattach":
                        self._tick()
                        ep = endpoints[rt.trial.trajectory_id]
                        t = self.loop.loop.create_task(self._reattach_timed(group, j, rt, ep, now))
                        self._running[t] = (group, j)
                        t.add_done_callback(self._trial_done)
                    else:
                        reason = rt.failure_reason or LOST_HOST_CRASH_SANDBOX_LOST
                        task = self._task(rg.item, rt.trial.trajectory_id)
                        synthetic = FinishedSample(
                            trajectory=AgentTrajectory(
                                task=task, outcome=Outcome.ABORTED, reward=0.0, reason=reason,
                                verdict=None,
                                policy_version=group.version,
                            ),
                            segments=None,
                            turns=(),
                        )
                        if not self._retry(group, j, synthetic):
                            group.results[j] = _Lost(reason)
                            done_now += 1
                if done_now:
                    self._ended(group, done_now)
            self._fill()
            self._wake.set()
            return len(plan.recovered_groups)

        count = int(self.loop.run(_apply()))
        self.emit(RECOVERED_EVENT, **plan.event_fields())
        return count

    # ------------------------------------------------------------------ the stream (loop thread)
    def _on_loop(self, fn: Callable[..., Any], *args: Any, timeout: float | None = None) -> Any:
        """Run ``fn`` on the loop thread and return its result (:meth:`LoopThread.run`)."""
        async def call() -> Any:
            return fn(*args)

        return self.loop.run(call(), timeout=timeout)

    def _busy_now(self) -> float:
        return self._busy + len(self._running) * (self.clock() - self._busy_mark)

    def _tick(self) -> None:
        """Close the in-flight integral before the running count changes."""
        now = self.clock()
        self._busy += len(self._running) * (now - self._busy_mark)
        self._busy_mark = now

    def _drain_now(self) -> float:
        return self._drain_total + (0.0 if self._drain_since is None else self.clock() - self._drain_since)

    def _enqueue(self, groups: Sequence[_Group]) -> None:
        if self.progress_table is not None:
            for group in groups:
                self.progress_table.register_group(
                    group.group_key, rollout_id=group.rollout_id, total_trials=len(group.sessions))
        self._queue.extend(groups)
        self._fill()

    def _next_queued_group(self, *, fresh: bool) -> _Group | None:
        if self.progress_table is None:
            return next((g for g in self._queue if g.started_at is not None or fresh), None)
        eligible = [g for g in self._queue if g.started_at is not None or fresh]
        if not eligible:
            return None
        active_keys = self.progress_table.active_group_keys(
            now=self.clock(), pool_version=self.engine.served_version())
        if active_keys:
            rank = {key: idx for idx, key in enumerate(active_keys)}
            fast = [g for g in eligible if g.group_key in rank]
            if fast:
                # Most urgent active fast-lane group first (retry slots break ties ahead of new slots).
                return min(fast, key=lambda g: (rank[g.group_key], 0 if g.retry_slots else 1))
        return eligible[0]

    def _fill(self) -> None:
        """Start queued trials up to ``max_in_flight``: the rest of a started group
        always, a new group unless draining or reclaimed; none while no engine is up
        (``engines_up``: the stream starts them once one is, or ends them as lost after
        ``engine_hold_s`` without one). With ``progress_table`` enabled, active
        fast-lane groups' remaining unstarted and retry slots launch first."""
        if self.engines_up is not None and not self.engines_up():
            now = self.clock()
            if not self._queue:
                return
            if self._no_engine_since is None:
                self._no_engine_since = now
            elif self.engine_hold_s is not None and now - self._no_engine_since >= self.engine_hold_s:
                self._give_up_held()
            return
        self._no_engine_since = None
        # a detached trial still holds its admission slot and its sandbox until it ends
        while len(self._running) + len(self._detached) < self.in_flight_cap() and self._error is None:
            fresh = not self._paused and not self.reclaimed() and not self.stops_new_groups()
            group = self._next_queued_group(fresh=fresh)
            if group is None:
                return
            self._start(group)

    def _start(self, group: _Group) -> None:
        if self._gate is None:
            from yeto.rl.agentic import AdmissionGate

            self._gate = AdmissionGate(self.max_in_flight, policy_version=self.engine.served_version)
        is_retry = bool(group.retry_slots)
        if is_retry:
            j = group.retry_slots.popleft()
        else:
            j = group.started
            group.started += 1
        if not group.pending:
            self._queue.remove(group)
        now = self.clock()
        ready, failed = self.weights_state()
        if group.started_at is None:
            group.started_at, group.busy_at_start, group.drain_at_start = now, self._busy_now(), self._drain_now()
            self._open_started += 1
            group.weights_mark = failed if ready else None
        elif not ready:
            group.weights_mark = None
        version = self.engine.served_version()
        group.start_versions[j] = version
        if group.version is None:
            group.version = version
        if self.wal is not None and group.started_at == now:
            from .session_wal import GROUP_ACTIVE

            self.wal.update_group_status(
                group.group_key, GROUP_ACTIVE, group_version=group.version, started_at=time.time())
        if self.progress_table is not None:
            self.progress_table.on_trial_start(
                group.group_key, version=version, is_retry=is_retry, now=now, pool_version=version)
        self._tick()
        task = self.loop.loop.create_task(self._timed(group, j, now))
        self._running[task] = (group, j)
        task.add_done_callback(self._trial_done)

    async def _timed(self, group: _Group, j: int, started: float) -> Any:
        wait = group.backoff.pop(j, 0.0)
        if wait > 0:  # a retry after an infrastructure failure (retry_backoff)
            await asyncio.sleep(wait)
            started = self.clock()
        try:
            return await self._trial(group.item, group.sessions[j], self._gate, group_key=group.group_key,
                                     slot_index=j, attempt=group.retries[j])
        finally:
            group.trial_s[j] = round(self.clock() - started, 3)

    def _trial_done(self, task: asyncio.Task) -> None:
        self._tick()
        if task in self._detached:  # already counted lost by the drain (_detach_running)
            self._detached.discard(task)
            if not task.cancelled():
                task.exception()  # retrieved: its result or error is dropped
            self._fill()  # its slot is free again
            self._wake.set()
            return
        group, j = self._running.pop(task)
        if task.cancelled():
            result: Any = _Lost(self._cancel_reason)
        elif task.exception() is not None:
            from yeto.rl.agentic import SessionAlreadyOpen

            error = task.exception()
            if isinstance(error, SessionAlreadyOpen):  # this trial only: lost and counted
                self.session_collisions += 1
                result = _Lost(LOST_SESSION_COLLISION)
            else:
                if self._error is None:  # raised on the calling thread: the island stops
                    self._error = error
                result = _Lost(type(error).__name__)
        else:
            result = task.result()
        self._dependency(group, result)
        if self._retry(group, j, result):
            self._fill()
            self._wake.set()
            return
        group.results[j] = result
        self._ended(group, 1)
        self._fill()
        self._wake.set()

    def _dependency(self, group: _Group, result: Any) -> None:
        """Count the trials in a row that could not import their sandbox provider's or
        harness's module (:func:`missing_dependency`); :data:`DEPENDENCY_STREAK_N` of them
        stop the sampler with a :class:`~yeto.rl.agentic.SandboxDependencyError` naming
        the provider and the module (loop thread). A trial that got further resets it."""
        if isinstance(result, _Lost):
            return
        error = missing_dependency(result)
        if error is None:
            self._dependency_streak = 0
            return
        self._dependency_streak += 1
        if self._dependency_streak < DEPENDENCY_STREAK_N or self._error is not None:
            return
        from yeto.rl.agentic import SandboxDependencyError

        try:
            provider = self._task(group.item, "dependency-check").provider
        except Exception:  # noqa: BLE001 - the row's own error is not this one
            provider = "unknown"
        self._error = SandboxDependencyError(
            f"sandbox provider {provider!r} (prompt {group.item.prompt_id}): {error}; "
            f"{self._dependency_streak} trials in a row failed on it before the agent ran, and every "
            "trial fails the same way: install that provider's dependency in the sampler image, or "
            "fix the provider (the data row's metadata provider overrides agentic.task_defaults.provider)")

    def _retry(self, group: _Group, j: int, result: Any) -> bool:
        """Put slot ``j`` back in the stream when ``result`` is an infrastructure
        failure before the policy ran and the slot has retries left (loop thread)."""
        name = infra_failure(result)
        if name is None or self._error is not None or self.reclaimed():
            return False
        # a trial that finished just before a drain gave up on it (its cancel came too
        # late) or while draining must not start again: the drain waits for it to end
        if group.abandoned or self._paused:
            return False
        if group.retries[j] >= self.infra_retries:
            self.retries_exhausted += 1
            self._exhausted_at.append((int(group.rollout_id), time.time()))
            return False
        group.retries[j] += 1
        group.retry_reasons.append(name)
        self.retries_total[name] += 1
        group.sessions[j] = session_id(group.base_sessions[j], f"a{group.retries[j]}")
        backoff = retry_backoff(self.infra_retry_backoff_s, group.retries[j], group.trial_s[j])
        if backoff > 0:
            group.backoff[j] = backoff
        group.retry_slots.append(j)
        if group not in self._queue:
            self._queue.appendleft(group)  # a started group's trials go first
        error_type, detail = retry_error(result, name)
        self._retry_events.append(dict(rollout_id=group.rollout_id, prompt_id=group.item.prompt_id, slot=j,
                  attempt=group.retries[j], reason=name, trial_s=group.trial_s[j],
                  retries_total=sum(self.retries_total.values()),
                  error_type=error_type, detail=detail, backoff_s=backoff))  # emitted by the calling thread
        if self.progress_table is not None:
            self.progress_table.on_trial_retry(
                group.group_key, now=self.clock(), pool_version=self.engine.served_version())
        return True

    def _ended(self, group: _Group, trials: int, *, was_running: bool = True) -> None:
        group.done += trials
        if self.progress_table is not None:
            self.progress_table.on_trial_done(
                group.group_key, count=trials, was_running=was_running,
                now=self.clock(), pool_version=self.engine.served_version())
        if group.done < len(group.sessions):
            return
        forget_group = getattr(self.recorder, "forget_group", None)
        if callable(forget_group):
            forget_group(group.group_key)
        life = self.clock() - (group.started_at or 0.0)
        busy = self._busy_now() - group.busy_at_start
        group.utilization = round(busy / (life * self.max_in_flight), 4) if life > 0 else None
        group.drain_s = round(self._drain_now() - group.drain_at_start, 3)
        self._open_started -= 1
        self._finished.append(group)
        self._mark_quiet()

    def _give_up_held(self) -> int:
        """No engine for ``engine_hold_s``, or the sampler stopped while none was up: every
        queued trial ends as lost (:data:`LOST_NO_ENGINE`), as a started one whose call
        waited out the pool's limit would, and its group settles by the usual rules
        (loop thread); returns how many trials."""
        given = 0
        now = self.clock()
        for group in list(self._queue):
            self._queue.remove(group)
            if group.started_at is None:  # never started: settled like a started group
                group.started_at, group.busy_at_start, group.drain_at_start = now, self._busy_now(), self._drain_now()
                group.version = self.engine.served_version()
                self._open_started += 1
            slots = [*range(group.started, len(group.sessions)), *group.retry_slots]
            for j in slots:
                group.results[j] = _Lost(LOST_NO_ENGINE)
            group.started = len(group.sessions)
            group.retry_slots.clear()
            given += len(slots)
            self._ended(group, len(slots), was_running=False)
        self._no_engine_since = None
        self._wake.set()
        return given

    def _abandon(self) -> int:
        """A drain reached its timeout: cancel the running trials and give up the
        unstarted trials of started groups (lost as ``drain_timeout``); returns
        how many trials."""
        self._cancel_reason = LOST_DRAIN
        abandoned = 0
        for group in [g for g in self._queue if g.started_at is not None]:
            self._queue.remove(group)
            slots = [*range(group.started, len(group.sessions)), *group.retry_slots]
            rest = len(slots)
            for j in slots:
                group.results[j] = _Lost(LOST_DRAIN)
                self._drained_segments[group.sessions[j]] = 0  # metrics: never started
            group.started = len(group.sessions)
            group.retry_slots.clear()
            group.abandoned = True
            abandoned += rest
            self._ended(group, rest, was_running=False)
        for task, (group, _j) in list(self._running.items()):
            self._note_drained(group.sessions[_j])  # metrics only: its segments before the cancel
            group.abandoned = True  # cancel() is a no-op on a task whose callback is pending
            task.cancel()
            abandoned += 1
        self._wake.set()
        return abandoned

    def _note_drained(self, session: str) -> None:
        """Metrics: the segment count of a trial a drain cuts, read while its records
        session is still open (``rl_agentic_drain`` and the round's ``by_segments``)."""
        n = live_segments(self.recorder, session)
        self._drained_segments[session] = n
        self._drain_by_segments[segment_bucket(n)] += 1

    def _detach_running(self) -> int:
        """The cancelled trials of a timed-out drain that still run after
        ``abandon_grace_s``: count them lost (``drain_timeout``) and stop waiting
        for them, so the drain ends and the release loads; when such a trial ends
        later its result is dropped (loop thread). Returns how many."""
        self._tick()
        detached = 0
        for task, (group, j) in list(self._running.items()):
            del self._running[task]
            self._detached.add(task)
            group.abandoned = True
            group.results[j] = _Lost(LOST_DRAIN)
            self._ended(group, 1)
            detached += 1
            # Not cancelled a second time: that could interrupt a sandbox teardown the first
            # cancel started. Its model calls end here: it gets no tokens from the weights loaded next
            closing = self.loop.loop.create_task(self._close_session(group.sessions[j]))
            self._closing.add(closing)
            closing.add_done_callback(self._closing.discard)
        self.detached_total += detached
        self._wake.set()
        return detached

    async def _close_session(self, session: str) -> None:
        try:
            await self.recorder.close(session)
        except Exception:  # noqa: BLE001 - best effort: the session may be closed already
            pass

    def _cancel_all(self, reason: str) -> None:
        self._cancel_reason = reason
        self._queue.clear()
        if self.progress_table is not None:
            self.progress_table.clear()
        self._disarm()
        for task in [*self._running, *self._detached]:
            task.cancel()

    async def _wait_cancelled(self, timeout_s: float) -> None:
        """Give the cancelled trials (running and detached) up to ``timeout_s`` to
        end, and retrieve the errors of the detached ones (loop thread)."""
        tasks = [*self._running, *self._detached, *self._closing]
        if tasks:
            await asyncio.wait(tasks, timeout=timeout_s)
        for task in list(self._detached):
            if task.done() and not task.cancelled():
                task.exception()

    # ------------------------------------------------------------------ the stream (calling thread)
    def _raise(self) -> None:
        if self._error is not None:
            raise self._error

    def _release_due(self) -> int | None:
        """A pending release this island has not drained for yet (read at most
        every ``release_poll_s``), else None."""
        now = self.clock()
        if now - self._release_read >= self.release_poll_s:
            self._release_read = now
            self._pending_seq = self.release_pending()
            self._pending_ready = False
            if self._pending_seq is not None and self._pending_seq != self._drained_seq:
                ready = self.release_ready()
                self._pending_ready = ready is not False and ready is not None
                if self._pending_ready and not isinstance(ready, bool):  # the seq that is on disk
                    self._pending_seq = int(ready)
                    self._pending_ready = self._pending_seq != self._drained_seq
        seq = self._pending_seq
        if seq is None or seq == self._drained_seq or not self._pending_ready:
            return None
        return int(seq)

    def _ran_on_unchecked(self, group: _Group) -> bool:
        """A load failed after touching the engine while ``group``'s trials ran, or one
        of them started on unchecked weights (``weights_state``)."""
        return group.weights_mark is None or self.weights_state()[1] != group.weights_mark

    def _wants_work(self) -> bool:
        if self.reclaimed() or self.stops_new_groups():
            return True
        if self._queue or len(self._running) >= self.in_flight_cap():
            return False
        empty = self._empty_draw  # the last draw found nothing at this load: wait for a trial to end
        return not (empty is not None and len(self._running) >= empty[0]
                    and self.clock() - empty[1] < EMPTY_DRAW_HOLD_S)

    def in_flight_cap(self) -> int:
        """``max_in_flight``, or the warm-up cap until the trainer has trained (round_factory
        doc). Reads a flag only: the trials' loop thread calls it, and the store is asked on
        the calling thread (:meth:`_poll_warmup`)."""
        if self._warm:
            return self.max_in_flight
        return min(self.max_in_flight, int(self.warmup_max_in_flight))

    def _poll_warmup(self) -> None:
        """Calling thread: ask whether the trainer has trained; lift the warm-up cap once
        (``rl_agentic_warmup_done``) and let the loop start the trials it now may."""
        if self._warm:
            return
        try:
            trained = bool(self.trainer_trained())
        except Exception:  # noqa: BLE001 - a store that cannot say: keep the warm-up cap
            trained = False
        if trained:
            self._warm = True
            if self.progress_table is not None:
                self.progress_table.set_max_in_flight(
                    self.in_flight_cap(), now=self.clock(), pool_version=self.engine.served_version())
            self.emit("rl_agentic_warmup_done", max_in_flight=self.max_in_flight,
                      warmup_max_in_flight=self.warmup_max_in_flight)
            self._on_loop(self._fill)

    def _stream(self, tally: _Tally, *, final: bool) -> None:
        """Settle the groups that end until the stream wants the next round's
        tasks, or until a drain ends (``final``: until every group is settled)."""
        beat = self.clock()
        while True:
            self._wake.clear()
            self.check_refresh()
            if self.validation_pending() and (self._closed or self.reclaimed() or self.should_stop()):
                return
            self._poll_warmup()
            while self._retry_events:
                self.emit(RETRY_EVENT, **self._retry_events.popleft())
            if self._paused and self._error is None:
                # No trial runs and every group that ended is written: the loop may load.
                # The groups are written before the load, not after it: a sampler that
                # dies in the load (or is stopped) then has lost nothing it finished.
                # The cut and the detach are timers of the loop, so these writes do
                # not delay them.
                if self._open_started == 0 and not self._finished:
                    self._end_drain()
                    return
            if self._finished:
                # Only test the barrier AFTER observing a finished group. A
                # later update cannot affect its already-complete tokens. The
                # failure counter is rechecked in _settle, even after restart.
                # Leave the queue intact while validation runs so active trials
                # keep sampling and a stop never waits on a validator lock.
                if not self.validation_pending():
                    self._settle(self._finished.popleft(), tally)
                    self._empty_draw = None  # a settled group frees its task's room: draw again
                    continue  # one group per pass
            self._raise()
            if self._paused:
                if self.reclaimed():
                    self._end_drain()
                    return
            elif final:
                if self.stops_new_groups() and not self._left_unstarted:
                    self._leave_unstarted()  # a signal during the flush: the unstarted groups never start
                if not self._unsettled or self.reclaimed():
                    return
            else:
                seq = None if self.loads_in_round else self._release_due()
                if seq is not None:
                    self._begin_drain(seq)
                    continue
                if self._wants_work():
                    return
            now = self.clock()
            if now - beat >= WAIT_BEAT_S:
                beat = now
                self.emit(WAIT_EVENT, in_flight=len(self._running), detached_in_flight=len(self._detached),
                          queued_groups=len(self._queue), draining=self._paused,
                          policy_version=self.engine.served_version())
            if self.engines_up is not None and self._queue:  # trials held while no engine was up
                stop = getattr(self, "should_stop", None)
                if callable(stop) and stop() and not self.engines_up():
                    self._on_loop(self._give_up_held)  # stopping: no engine will take them
                else:
                    self._on_loop(self._fill)
            self._wake.wait(self.wait_s)

    # The drain's deadlines run as timers on the loop thread, so a slow settle on the
    # calling thread (writing a group of long rows takes tens of seconds) delays neither.
    def _arm_cut(self, drain_id: int) -> None:
        self._disarm()
        self._drain_timer = self.loop.loop.call_later(float(self.drain_timeout_s), self._cut, drain_id)

    def _mark_quiet(self) -> None:
        """Note when the drain's last trial ended (loop thread)."""
        if self._paused and self._open_started == 0 and self._drain_quiet_at is None:
            self._drain_quiet_at = self.clock()

    def _disarm(self) -> None:
        if self._drain_timer is not None:
            self._drain_timer.cancel()
            self._drain_timer = None

    def _cut(self, drain_id: int) -> None:
        """``drain_timeout_s`` after the drain began: cancel the trials still running."""
        self._drain_timer = None
        if drain_id != self._drain_id or not self._paused or self._open_started == 0:
            return  # the drain is over (every trial ended by itself): nothing was cut
        self._drain_abandoned = self._abandon()
        self._drain_cut_at = self.clock()
        if self._open_started > 0:
            self._drain_timer = self.loop.loop.call_later(self.abandon_grace_s, self._detach, drain_id)

    def _detach(self, drain_id: int) -> None:
        """``abandon_grace_s`` after the cut: stop waiting for the trials that ignored it."""
        self._drain_timer = None
        if drain_id != self._drain_id or not self._paused or self._open_started == 0:
            return
        self._drain_detached = self._detach_running()

    def _begin_drain(self, seq: int) -> None:
        self._drain_seq = seq
        self._drain_since = self.clock()
        self._drain_in_flight = len(self._running)
        self._drain_started = self._drain_since
        self._drain_cut_at = None
        self._drain_abandoned = 0
        self._drain_detached = 0
        self._drain_by_segments = Counter()
        self._drain_id += 1
        self._drain_quiet_at = None
        self._paused = True
        self._on_loop(self._mark_quiet)
        if self.drain_timeout_s is not None:
            self._on_loop(self._arm_cut, self._drain_id)

    def _end_drain(self) -> None:
        """No trial runs and no group waits to be written: the loop may load the
        pending release. New groups stay paused until the next call (after the
        loop's load). ``timed_out``: the
        drain reached its timeout with trials still running (they were cancelled)."""
        self._on_loop(self._disarm)
        now = self.clock()
        started = self._drain_started if self._drain_started is not None else now
        waited = now - started
        quiet = self._drain_quiet_at if self._drain_quiet_at is not None else now
        if self._drain_since is not None:
            self._drain_total += now - self._drain_since
        self._drain_since = None
        self._drained_seq = self._drain_seq
        self._drain_started = None
        self.emit(DRAIN_EVENT, seq=self._drain_seq, policy_version=self.engine.served_version(),
                  waited_s=round(waited, 3), in_flight=self._drain_in_flight,
                  timed_out=self._drain_cut_at is not None, abandoned_trials=int(self._drain_abandoned),
                  detached_trials=int(self._drain_detached),
                  # until no trial ran; the rest of waited_s is the write of the groups that ended
                  trials_ended_s=round(max(0.0, quiet - started), 3),
                  detached_in_flight=len(self._detached),
                  # compaction on: the cut trials by segment count (absent otherwise: old field set)
                  **(drained_fields(self._drain_by_segments) if compaction_config(self.recorder) is not None
                     else {}))
        lost = int(self._drain_abandoned) + int(self._drain_detached)
        if self._drain_cut_at is not None and lost:
            trip(self.emit, "sampler.drain", round(waited, 3), self.drain_timeout_s, count=lost,
                 legacy_event=DRAIN_EVENT, detail=f"release seq {self._drain_seq}: {lost} trial(s) cut")

    def _settle(self, group: _Group, tally: _Tally) -> None:
        """Filter, score and write one group whose trials all ended (module doc)."""
        from yeto.rl.agentic import Outcome

        n = len(group.sessions)
        lost: Counter[str] = Counter()
        kept: list[tuple[Any, int, int, int | None]] = []  # (finished, behavior, newest, start version)
        alignment_reports = rebased = 0  # rl_agentic_trial_lost events / kept trials whose stream restarted
        aborted = definition = unreachable = 0  # trials ABORTED / on the task's definition / no gateway
        lost_details: list[dict[str, Any]] = []  # what the lost trials' containers knew (bounded, redacted)
        details_omitted = 0
        for j, finished in enumerate(group.results):
            drained = self._drained_segments.pop(group.sessions[j], None)  # metrics: segments when a drain cut it
            if isinstance(finished, _Lost):
                lost[finished.reason] += 1
                tally.compaction.lose(finished, finished.reason, drained)
                continue
            tally.calls.add_calls(getattr(finished, "calls", None))
            if finished.segments is None or finished.trajectory.outcome is Outcome.ABORTED:
                aborted += 1
                definition += int(definition_error(finished))
                unreachable += int(gateway_unreachable(finished))
                name = str(finished.trajectory.reason).split(":", 1)[0] or "aborted"
                lost[name] += 1
                tally.compaction.lose(finished, name)
                if getattr(finished, "loss", None) is not None:  # token_alignment: what broke, for the tape
                    alignment_reports += 1
                    self.emit(LOST_EVENT, rollout_id=group.rollout_id, prompt_id=group.item.prompt_id,
                              trial=j, reason=str(finished.trajectory.reason), **finished.loss)
                # the container is about to go: carry its evidence out with the group event
                if len(lost_details) < LOST_DETAILS_PER_GROUP:
                    detail = self._lost_detail(finished, reason=name, trial=j)
                    if detail is not None:
                        lost_details.append(detail)
                else:
                    details_omitted += 1
                continue
            streams = [p.tokens for p in getattr(finished, "parts", ())] or [finished.segments]
            rebased += tally.calls.add_rebases(streams)
            turns = _turn_versions(finished.turns)
            start = group.start_versions[j]
            if self.loads_in_round:  # the oldest version of any turn: the trainer's age gate and TIS see it
                # A queued version need not have produced a token. For fully
                # attributed rows match the age gate and tape to the retained
                # spans only, including after a rebase or a response cut.
                calls = [getattr(stream, "weight_version_calls", ()) for stream in streams]
                if calls and all(calls):
                    seen = [v for stream in calls for call in stream for _, _, v in call]
                else:
                    seen = [v for v in (start, *turns) if v is not None]
                if not seen:  # no version is known for any of its tokens
                    lost[LOST_VERSION] += 1
                    tally.compaction.lose(finished, LOST_VERSION)
                    continue
                kept.append((finished, min(seen), max(seen), start))
            elif start != group.version or any(v != group.version for v in turns):
                lost[LOST_VERSION] += 1
                tally.compaction.lose(finished, LOST_VERSION)
            else:
                kept.append((finished, int(group.version), int(group.version), start))
        self._unsettled.remove(group)
        rid = group.rollout_id
        state = self._rounds[rid]
        state.open -= 1
        if state.open == 0:
            del self._rounds[rid]
        tally.trials += n
        tally.lost.update(lost)
        tally.retried.update(group.retry_reasons)
        reason = None
        if not kept and definition == n:  # the task cannot run: dropped once, never given out again
            reason = GROUP_DEFINITION_ERROR
        elif len(kept) < self.min_samples:
            reason = "below_min_samples"
            tally.small += 1
            tally.small_at.append((int(rid), time.time()))
        elif self.drop_zero_variance and len({float(f.trajectory.reward) for f, *_ in kept}) <= 1:
            reason = "zero_variance"  # no GRPO advantage (spec drop_zero_variance_groups)
            tally.zero_variance += 1
            self.zero_variance_total += 1
        elif (self.loads_in_round and self.unchecked_in_flight()) or self._ran_on_unchecked(group):
            reason = "unchecked_weights_in_flight"  # tokens of weights that failed a load or check
        else:  # reclaimed / fenced / dispense_lost; waits while the store cannot say (EngineRound)
            reason = self._write_refusal(group.spot)
        if reason is not None and reason != "below_min_samples":
            self.dropped_groups += 1
            tally.dropped += 1
        record = self.provenance.to_record()
        behavior = min((v for _, v, _, _ in kept), default=None)
        newest = max((v for _, _, v, _ in kept), default=None)
        if reason is None:
            samples = []
            for j, (finished, version, top, start) in enumerate(kept):
                # one sample, or one per compaction segment: the trial's index and reward on each
                trial = agentic_samples(group.item, finished, version=version, provenance=record,
                                        group_index=group.position, index=group.position * n + j,
                                        versions=(version, top) if self.loads_in_round else None,
                                        engine_meta=self.engine_meta, start_version=start,
                                        max_model_len=engine_max_model_len(self.engine))
                for sample in trial:
                    tally.finish[sample["metadata"]["finish_reason"]] += 1
                    tally.tokens += sample["response_length"]
                    rebuilt = sample["metadata"].get("compaction") or {}
                    tally.rebuild_cuts.update(key for key in COMPACTION_REBUILD_FLAGS if rebuilt.get(key))
                tally.rewards.append(trial[0]["reward"])  # per trial, not per segment
                tally.no_room += int(compaction_no_room(finished))
                tally.lengths.append(sum(int(sum(sample["loss_mask"])) for sample in trial))
                samples.extend(trial)
            try:
                self._write_group(rid, group.item, samples, record=group_provenance(record, samples),
                                  last=state.open == 0,
                                  cursor=state.cursor)
            except ShardFenced:  # the shard changed owner since the check: the write was refused
                reason = "fenced"
                self.dropped_groups += 1
                tally.dropped += 1
            else:
                tally.written += 1
                if group.retry_reasons and len(kept) == n:
                    tally.refilled += 1
                tally.samples += len(samples)
                tally.compaction.add(samples)
        if reason is not None:  # kept trials of a group not written, by segment count
            tally.compaction.drop([entry[0] for entry in kept], reason)
        written = reason is None and group.spot is not None
        # below_min_samples: the trials were lost to infrastructure (ABORTED, version, drain), not
        # scored wrong (a 0 reward is kept): the task goes out again, counted toward the redo limit;
        # when every ABORTED trial found no gateway (``unreachable``), not counted (the store
        # dispenser; another dispenser counts it as before). definition_error / zero_variance: the
        # store dispenser settles the task ``dropped`` (``dropped``; another one requeues it / releases it)
        spot = group.spot
        requeue = [spot] if reason in ("below_min_samples", GROUP_DEFINITION_ERROR) and spot is not None else []
        no_gateway = [spot] if (reason == "below_min_samples" and spot is not None and unreachable
                                and unreachable == aborted) else []
        dropped = [spot] if reason in (GROUP_DEFINITION_ERROR, "zero_variance") and spot is not None else []
        outcome = {} if spot is None else {spot: {
            "reason": reason, "kept": len(kept), "trials": n, "lost": dict(sorted(lost.items())),
            "retry_reasons": list(group.retry_reasons),
            "token_alignment_reports": alignment_reports, "stream_rebased": rebased}}
        self._written(rid, [spot] if written else [],
                      keep=[g.spot for g in self._unsettled if g.spot is not None],
                      requeue=requeue, outcome=outcome, dropped=dropped, unreachable=no_gateway)
        if self.wal is not None:
            from .session_wal import GROUP_ABANDONED, GROUP_SETTLED

            self.wal.settle_group(
                group.group_key,
                status=GROUP_SETTLED if reason is None else GROUP_ABANDONED,
                purge_blobs=True,
            )
        if self.infra_streak is not None:  # a zero-variance group ran its trials: it ends the streak
            self.infra_streak.group(None if reason == "zero_variance" else reason, lost)
        served = self.engine.served_version()
        fast_lane_fields: dict[str, Any] = {}
        if self.progress_table is not None:
            now = self.clock()
            prog = self.progress_table.remove_group(group.group_key, now=now, pool_version=served)
            if prog is not None:
                if prog.ever_promoted:
                    tally.fast_lane_promoted += 1
                if prog.demoted:
                    tally.fast_lane_demoted += 1
                tally.fast_lane_calls += int(prog.fast_lane_calls)
                fast_lane_fields["fast_lane"] = {
                    "promoted": bool(prog.ever_promoted),
                    "demoted": bool(prog.demoted),
                    "boost_s": round(prog.boost_s(now), 3),
                    "calls": int(prog.fast_lane_calls),
                }
        self.emit(GROUP_EVENT, rollout_id=rid, prompt_id=group.item.prompt_id, written=reason is None,
                  dropped_reason=reason, trials=n, kept=len(kept), lost=dict(sorted(lost.items())),
                  behavior_version=behavior, versions=None if behavior is None else [behavior, newest],
                  version_lag=None if behavior is None or served is None else int(served) - behavior,
                  group_s=round(self.clock() - (group.started_at or self.clock()), 3),
                  trial_s=list(group.trial_s), in_flight_utilization=group.utilization,
                  drain_wait_s=group.drain_s, weight_switch=self.weight_switch,
                  infra_retries=list(group.retries), retry_reasons=list(group.retry_reasons),
                  retried_trials=len(group.retry_reasons), lost_trials=sum(lost.values()),
                  **({"definition_error_trials": definition} if definition else {}),
                  **({"gateway_unreachable_trials": unreachable} if unreachable else {}),
                  # absent when no trial was lost with a result: a healthy group's event is
                  # byte-for-byte the event it was before
                  **({"lost_details": lost_details} if lost_details else {}),
                  **({"lost_details_omitted": details_omitted} if details_omitted else {}),
                  **fast_lane_fields)
        # the trials' arrays (R3 up to a whole segment per compaction segment) are in the buffer
        # now or never will be: a group object kept alive elsewhere does not keep them
        group.results = [r if isinstance(r, _Lost) else None for r in group.results]

    def _outcomes(self) -> dict[str, int]:
        """The admission counters: totals since the last round event, in flight now."""
        if self._gate is None:
            return {}
        now = self._gate.metrics.snapshot()
        out = {k: v - self._outcomes_mark.get(k, 0) if k.endswith("_total") else v for k, v in now.items()}
        self._outcomes_mark = now
        return out

    def _emit_round(self, rollout_id: int, tally: _Tally, *, started: float, busy: float, drain: float,
                    **extra: Any) -> None:
        self.lost.update(tally.lost)
        self.trials += tally.trials
        n_lost = sum(tally.lost.values())
        span = self.clock() - started
        agentic = {"trials": tally.trials, "kept": tally.trials - n_lost, "lost": dict(sorted(tally.lost.items())),
                   "lost_rate": round(n_lost / tally.trials, 4) if tally.trials else 0.0,
                   "groups_below_min": tally.small, "outcomes": self._outcomes(),
                   "reward_mean": round(statistics.fmean(tally.rewards), 4) if tally.rewards else None,
                   "policy_tokens_mean": round(statistics.fmean(tally.lengths), 1) if tally.lengths else None,
                   "lost_total": dict(sorted(self.lost.items())), "trials_total": self.trials,
                   "weight_switch": self.weight_switch, "in_flight": len(self._running),
                   # cancelled trials a drain stopped waiting for: each holds a slot and a sandbox
                   "detached_in_flight": len(self._detached), "detached_total": self.detached_total,
                   "in_flight_utilization": round((self._busy_now() - busy) / (span * self.max_in_flight), 4)
                   if span > 0 else None,
                   "drain_wait_s": round(self._drain_now() - drain, 3),
                   "infra_retries": dict(sorted(tally.retried.items())), "groups_refilled": tally.refilled,
                   # trials run again after an infra failure / trials missing from their group
                   "retried_trials": sum(tally.retried.values()), "lost_trials": n_lost,
                   "infra_retries_total": dict(sorted(self.retries_total.items())),
                   "infra_retries_exhausted_total": self.retries_exhausted,
                   "session_collisions_total": self.session_collisions,
                   # gateway call accounting (module doc)
                   **tally.calls.fields()}
        if self.drop_zero_variance:  # only with spec drop_zero_variance_groups (absent otherwise)
            agentic["zero_variance_groups"] = tally.zero_variance
            agentic["zero_variance_groups_total"] = self.zero_variance_total
        if self.progress_table is not None:  # absent when fast lane is disabled
            snap = self.progress_table.snapshot(now=self.clock(), pool_version=self.engine.served_version())
            agentic["fast_lane"] = {
                "active_groups": snap["active_groups"],
                "active_trials": snap["active_trials"],
                "tracked_groups": snap["tracked_groups"],
                "cap": snap["cap"],
                "promoted_groups": tally.fast_lane_promoted,
                "demoted_groups": tally.fast_lane_demoted,
                "promoted_groups_total": snap["promoted_groups_total"],
                "demoted_groups_total": snap["demoted_groups_total"],
                "calls": tally.fast_lane_calls,
                "calls_total": snap["fast_lane_calls_total"],
            }
        if tally.no_room:  # CompactionRL only (absent without compaction)
            agentic[COMPACTION_NO_ROOM] = tally.no_room
        for key, count in sorted(tally.rebuild_cuts.items()):  # likewise, only when a rebuild cut text
            agentic[f"compaction_{key}"] = count
        cfg = compaction_config(self.recorder)
        compaction = tally.compaction.summary(enabled=cfg is not None,
                                              max_compactions=getattr(cfg, "max_compactions", None))
        if compaction is not None:  # absent without compaction data (old field set)
            agentic[COMPACTION_KEY] = compaction
            # one GRPO unit is a trial: with segments the per-sample means weight long trials more
            agentic["reward_mean"] = compaction["reward_mean_trial"]
            agentic["policy_tokens_mean"] = compaction["policy_tokens_mean_trial"]
            logger.info("agentic round %s %s", rollout_id, compaction_log_line(compaction))
        from yeto.rl.harness.harbor.breaker_settings import trip_events as harness_trip_events

        for event in harness_trip_events(self.harness, scope={"rollout_id": int(rollout_id)}):  # aggregated
            self.emit(event.pop("event"), **event)
        self.emit(ROUND_EVENT, rollout_id=int(rollout_id), policy_version=self.engine.served_version(),
                  groups=tally.written, samples=tally.samples, response_tokens=tally.tokens,
                  finish=dict(sorted(tally.finish.items())), source=self.provenance.key(),
                  dropped_groups=tally.dropped, agentic=agentic, **extra)
        self._round_breakers(rollout_id, tally)

    def _round_breakers(self, rollout_id: int, tally: _Tally) -> None:
        """The drops this call settled, one ``rl_breaker`` per entry and per round they
        happened in (design 8.1, aggregated per round): groups below ``min_samples`` and
        trials whose infra retries ran out. Written at the end of call ``rollout_id``, they
        can belong to an earlier round (a group settles after its own call returned): each
        record carries that round (``rollout_id``), the call that reported it
        (``reported_rollout_id``) and when the drops happened (``first_unix`` / ``last_unix``;
        ``time_unix`` stays the time of the record)."""
        exhausted: list[tuple[int, float]] = []
        while True:  # the loop thread appends: take what is there now
            try:
                exhausted.append(self._exhausted_at.popleft())
            except IndexError:
                break
        for origin, at in _by_round(tally.small_at):
            trip(self.emit, "sampler.min_samples", None, self.min_samples, count=len(at),
                 legacy_event=GROUP_EVENT, detail=_late(origin, rollout_id, f"{len(at)} group(s) not written"),
                 extra=_when_fields(origin, rollout_id, at))
        for origin, at in _by_round(exhausted):
            trip(self.emit, "sampler.infra_retries", self.infra_retries, self.infra_retries, count=len(at),
                 legacy_event=RETRY_EVENT, detail=_late(origin, rollout_id, f"{len(at)} trial(s) out of retries"),
                 extra=_when_fields(origin, rollout_id, at))

    # ------------------------------------------------------------------ round
    def __call__(self, rollout_id: int) -> None:
        """Register round ``rollout_id``'s tasks in the stream, then settle the
        groups that end until the stream wants more tasks or a drain ends."""
        rollout_id = int(rollout_id)
        self._raise()
        if self.guard is not None:
            self.guard.check(rollout_id)
        items = unique_prompt_ids(list(self.prompts(rollout_id)))
        if self.engine.served_version() is None and not self.engine_waits:
            raise SamplerEngineError("the engine serves no version; it cannot generate")
        prefix = self.incarnation or "s"
        groups = []
        for position, item in enumerate(items):
            sessions = [session_id(prefix, f"r{rollout_id}", item.prompt_id, j) for j in range(self.sampling.n)]
            self._task(item, sessions[0])  # a row without a valid task fails before any trial starts
            groups.append(_Group(rollout_id, position, item, sessions))
        started, busy, drain = self.clock(), self._busy_now(), self._drain_now()
        self._last_rollout = rollout_id
        self._empty_draw = None if groups else (len(self._running), started)
        if groups:
            cursor = None if self.data_cursor is None else self.data_cursor(rollout_id)
            self._rounds[rollout_id] = _RoundState(cursor=cursor, open=len(groups))
            self._unsettled.extend(groups)
            if self.wal is not None:
                from .session_recovery import serialize_prompt_item
                from .session_wal import GROUP_QUEUED

                for group in groups:
                    self.wal.upsert_group(
                        group.group_key,
                        rollout_id=group.rollout_id,
                        position=group.position,
                        dispense_position=group.spot,
                        item=serialize_prompt_item(group.item),
                        round_cursor=None if cursor is None else dict(cursor),
                        group_version=group.version,
                        started_at=None,
                        status=GROUP_QUEUED,
                    )
        self._paused = False  # a drain ended at the previous call; the loop loaded what it could
        seq = None if self.loads_in_round else self._release_due()
        if seq is not None:  # before any of this round's groups start
            self._begin_drain(seq)
        self._on_loop(self._enqueue, groups)
        tally = _Tally()
        self._stream(tally, final=False)
        self._emit_round(rollout_id, tally, started=started, busy=busy, drain=drain)

    def settle_stopped(self) -> int:
        """A session host stopped by a signal (``stops_new_groups``), after its loop
        stopped: the groups that never started leave the stream unrun (no trial of
        theirs ran; their dispensed rows go back with the dispenser's close, their round
        stays partial for the resume point), and the started groups run their trials to
        the end and settle as after the last round (:meth:`flush`; a reclaim, or the
        second signal, cuts that short). Returns the groups left unrun."""
        unrun = self._leave_unstarted()
        if self.reclaimed():  # the second signal: nothing is written, close() cancels what runs
            return unrun
        self.flush()
        return unrun

    def _leave_unstarted(self) -> int:
        """Calling thread: take the groups that never started out of the stream (their
        rows go back with the next dispenser report: neither written nor kept)."""
        self._left_unstarted = True  # no round call follows: no group is queued after this
        unrun = self._on_loop(self._drop_unstarted)
        if unrun:
            print(f"[agentic-round] stopping: {unrun} group(s) that never started are left unrun", flush=True)
        return unrun

    def _drop_unstarted(self) -> int:
        """Loop thread: take the groups no trial of which started out of the stream."""
        unstarted = [g for g in self._queue if g.started_at is None]
        for group in unstarted:
            self._queue.remove(group)
            self._unsettled.remove(group)
            if self.wal is not None:
                from .session_wal import GROUP_ABANDONED

                self.wal.settle_group(group.group_key, status=GROUP_ABANDONED, purge_blobs=True)
            if self.progress_table is not None:
                self.progress_table.remove_group(
                    group.group_key, now=self.clock(), pool_version=self.engine.served_version())
        return len(unstarted)

    def flush(self) -> None:
        """After the last round (the sampler loop): settle every group still in the stream."""
        if self.stops_new_groups():  # those would never start: the stream could not end
            self._leave_unstarted()
        if not self._unsettled:
            return
        started, busy, drain = self.clock(), self._busy_now(), self._drain_now()
        self._paused = False
        self._on_loop(self._fill)
        tally = _Tally()
        self._stream(tally, final=True)
        self._emit_round(-1 if self._last_rollout is None else self._last_rollout, tally,
                         started=started, busy=busy, drain=drain, flush=True)


# ----------------------------------------------------------------------------- spec
def reload_max_defer_s(spec: Mapping[str, Any]) -> float | None:
    """The spec's ``reload_max_defer_s`` as the sampler reads it (absent: the default;
    ``null``: no bound)."""
    if "reload_max_defer_s" in spec and spec["reload_max_defer_s"] is None:
        return None
    return float(spec.get("reload_max_defer_s", DEFAULT_RELOAD_MAX_DEFER_S))


def effective_drain_timeout(drain_timeout_s: float | None, max_defer_s: float | None) -> float | None:
    """The longest a ``drain`` weight switch waits on running trials:
    min(``agentic.drain_timeout_s``, ``reload_max_defer_s``), either one unset
    (None) meaning no bound from it. In drain mode the follower defers nothing
    itself (the drain holds the weights), so ``reload_max_defer_s`` bounds a
    release's wait only through this limit; without it a drain waited for its
    slowest trial (an agent timeout of an hour) with the engine idle."""
    bounds = [float(v) for v in (drain_timeout_s, max_defer_s) if v is not None]
    return min(bounds) if bounds else None


def drain_settings(spec: Mapping[str, Any], *, drain: bool, resolved: Any = None) -> tuple[float | None, float]:
    """``(drain_timeout_s, abandon_grace_s)`` of the round built from ``spec``
    (:func:`round_factory`). ``drain``: the weight switch resolved to ``drain``;
    the cut is then min(``agentic.drain_timeout_s``, ``reload_max_defer_s``)
    (:func:`effective_drain_timeout`), else ``agentic.drain_timeout_s`` as written
    (a live round never drains). A value that is not a finite number >= 0
    (``abandon_grace_s``: also ``null``) is a :class:`HarnessConfigError`. The
    values are the breaker registry's ``sampler.drain`` (``resolved``: the spec's
    resolved breakers, default resolved here), read once the spec's own values
    passed these checks."""
    from yeto.rl.agentic import HarnessConfigError

    section = spec.get("agentic") if isinstance(spec.get("agentic"), Mapping) else {}

    def number(key: str, default: float | None, *, nullable: bool) -> float | None:
        value = section.get(key, default)
        if value is None and nullable:
            return None
        try:
            number_ = None if isinstance(value, bool) else float(value)
        except (TypeError, ValueError):
            number_ = None
        if number_ is None or not 0 <= number_ < float("inf"):
            raise HarnessConfigError(f"spec agentic.{key} must be a number >= 0"
                                     f"{' or null' if nullable else ''}, got {value!r}")
        return number_

    number("drain_timeout_s", None, nullable=True)
    number("abandon_grace_s", ABANDON_GRACE_S, nullable=False)
    if drain:
        try:
            defer = reload_max_defer_s(spec)
        except (TypeError, ValueError):
            defer = float("nan")
        if defer is not None and not 0 < defer < float("inf"):
            raise HarnessConfigError("spec reload_max_defer_s must be a number > 0 or null, "
                                     f"got {spec.get('reload_max_defer_s')!r}")
    if resolved is None:
        from .sampler_breakers import spec_breakers  # noqa: PLC0415

        resolved = spec_breakers(spec)
    cut = resolved.get("sampler.drain.timeout_s")
    if drain:
        cut = effective_drain_timeout(cut, resolved.get("sampler.drain.reload_max_defer_s"))
    return cut, resolved.get("sampler.drain.abandon_grace_s")


def spec_live_engine(spec: Mapping[str, Any]) -> bool:
    """Whether the spec's engine updates its weights during a generation, read from
    the spec alone (``engine.options.live_update``; the engine itself declares it
    with ``updates_during_generation``)."""
    engine = spec.get("engine") if isinstance(spec.get("engine"), Mapping) else {}
    options = engine.get("options") if isinstance(engine.get("options"), Mapping) else {}
    return options.get("live_update") is True


def spec_in_place_reload(spec: Mapping[str, Any]) -> bool:
    """Whether the spec's engine loads a release into the running server, read from
    the spec alone (an HTTP-server adapter: ``engine.server.in_place_reload``; the
    ``fake`` adapter: its ``kwargs.in_place``, default true;
    :func:`~.turn_switch.reloads_in_place` asks the engine itself)."""
    engine = spec.get("engine") if isinstance(spec.get("engine"), Mapping) else {}
    if engine.get("adapter") == "fake":
        kwargs = engine.get("kwargs") if isinstance(engine.get("kwargs"), Mapping) else {}
        return kwargs.get("in_place", True) is True
    server = engine.get("server") if isinstance(engine.get("server"), Mapping) else {}
    return server.get("in_place_reload") is True


def spec_drains(spec: Mapping[str, Any]) -> bool:
    """Whether the spec's agentic sampler switches weights by a drain: ``drain``, or
    ``auto`` on an engine without live updates (``live`` and ``turn`` load while the
    trials run)."""
    section = spec.get("agentic") if isinstance(spec.get("agentic"), Mapping) else {}
    switch = str(section.get("weight_switch", "auto"))
    return not (switch in ("live", "turn") or (switch == "auto" and spec_live_engine(spec)))


TURN_ROLLING_KEYS = frozenset({"max_concurrent_reloads", "inter_batch_delay_s", "affinity_wait_s"})


def turn_rolling_settings(spec: Mapping[str, Any]) -> Any:
    """Parse and validate ``agentic.turn_rolling`` (None when absent, ``null``, or
    ``false``). Rolling staggered turn switches require ``agentic.weight_switch:
    "turn"`` and an object ``{"max_concurrent_reloads": int >= 1,
    "inter_batch_delay_s": float >= 0 (default 0.0), "affinity_wait_s": float >= 0
    (default 15.0)}``. Any unknown key, non-``turn`` weight switch, or invalid value
    raises :class:`HarnessConfigError`."""
    from yeto.rl.agentic import HarnessConfigError

    from .engine_pool import (
        DEFAULT_ROLLING_AFFINITY_WAIT_S,
        DEFAULT_ROLLING_INTER_BATCH_DELAY_S,
        RollingConfig,
    )

    section = spec.get("agentic") if isinstance(spec.get("agentic"), Mapping) else {}
    raw = section.get("turn_rolling")
    if raw is None or raw is False:
        return None
    switch = str(section.get("weight_switch", "auto"))
    if switch != "turn":
        raise HarnessConfigError(
            f"spec agentic.turn_rolling requires agentic.weight_switch 'turn', got {switch!r}")
    if not isinstance(raw, Mapping):
        raise HarnessConfigError(
            f"spec agentic.turn_rolling must be an object, false, or null, got {raw!r}")
    extra = sorted(set(raw) - TURN_ROLLING_KEYS)
    if extra:
        raise HarnessConfigError(
            f"spec agentic.turn_rolling: unknown keys {extra} (known: {sorted(TURN_ROLLING_KEYS)})")
    max_reloads = raw.get("max_concurrent_reloads")
    if isinstance(max_reloads, bool) or not isinstance(max_reloads, int) or max_reloads < 1:
        raise HarnessConfigError(
            f"spec agentic.turn_rolling.max_concurrent_reloads must be an integer >= 1, got {max_reloads!r}")
    delay = raw.get("inter_batch_delay_s", DEFAULT_ROLLING_INTER_BATCH_DELAY_S)
    if (isinstance(delay, bool) or not isinstance(delay, (int, float))
            or not 0.0 <= float(delay) < float("inf")):
        raise HarnessConfigError(
            f"spec agentic.turn_rolling.inter_batch_delay_s must be a finite number >= 0, got {delay!r}")
    affinity_wait = raw.get("affinity_wait_s", DEFAULT_ROLLING_AFFINITY_WAIT_S)
    if (isinstance(affinity_wait, bool) or not isinstance(affinity_wait, (int, float))
            or not 0.0 <= float(affinity_wait) < float("inf")):
        raise HarnessConfigError(
            f"spec agentic.turn_rolling.affinity_wait_s must be a finite number >= 0, got {affinity_wait!r}")
    return RollingConfig(
        max_concurrent_reloads=int(max_reloads),
        inter_batch_delay_s=float(delay),
        affinity_wait_s=float(affinity_wait),
    )


def fast_lane_settings(spec: Mapping[str, Any]) -> Any:
    """Parse and validate ``agentic.fast_lane`` (and optional
    ``session_host.engines.fast_lane``). Returns :class:`~.group_progress.FastLaneConfig`
    when enabled, else ``None`` (absent, ``null``, ``false``, or ``enabled: false``).
    Invalid values, unknown keys, or disagreeing declarations between ``agentic`` and
    ``session_host.engines`` raise :class:`HarnessConfigError`."""
    from yeto.rl.agentic import HarnessConfigError

    from .group_progress import parse_fast_lane_config

    section = spec.get("agentic") if isinstance(spec.get("agentic"), Mapping) else {}
    raw_agentic = section.get("fast_lane")
    sh_section = spec.get("session_host") if isinstance(spec.get("session_host"), Mapping) else {}
    sh_engines = sh_section.get("engines") if isinstance(sh_section.get("engines"), Mapping) else {}
    raw_host = sh_engines.get("fast_lane")

    cfg_agentic = None
    cfg_host = None
    try:
        if raw_agentic is not None:
            cfg_agentic = parse_fast_lane_config(raw_agentic, where="spec agentic.fast_lane")
        if raw_host is not None:
            cfg_host = parse_fast_lane_config(raw_host, where="spec session_host.engines.fast_lane")
    except ValueError as exc:
        raise HarnessConfigError(str(exc)) from None

    if cfg_agentic is not None and cfg_host is not None and cfg_agentic != cfg_host:
        raise HarnessConfigError(
            "spec agentic.fast_lane and session_host.engines.fast_lane are both set and differ")
    cfg = cfg_agentic if cfg_agentic is not None else cfg_host
    if cfg is None or not cfg.enabled:
        return None
    return cfg


def turn_settings(spec: Mapping[str, Any]) -> float | None:
    """Check the spec's weight switch and return ``turn_wait_s`` (None: not ``turn``).
    ``agentic.weight_switch`` must be one of :data:`WEIGHT_SWITCHES`; ``turn`` needs
    an engine that reloads in place (:func:`spec_in_place_reload`).
    ``agentic.turn_wait_s``: the longest a running model call is waited for after a
    switch closed the gate before it is aborted and sent again (a number >= 0;
    ``null``: never aborted); absent: ``turn_max_tokens`` x
    :data:`~.turn_switch.DEFAULT_TURN_S_PER_TOKEN`. Also validates optional
    ``agentic.turn_rolling`` (:func:`turn_rolling_settings`). A bad value is a
    :class:`HarnessConfigError`."""
    from yeto.rl.agentic import HarnessConfigError

    section = spec.get("agentic") if isinstance(spec.get("agentic"), Mapping) else {}
    switch = str(section.get("weight_switch", "auto"))
    if switch not in WEIGHT_SWITCHES:
        raise HarnessConfigError(f"spec agentic.weight_switch must be one of {WEIGHT_SWITCHES}, got {switch!r}")
    if switch != "turn":
        turn_rolling_settings(spec)
        return None
    if not spec_in_place_reload(spec):
        raise HarnessConfigError(f"spec agentic.{TURN_NEEDS_IN_PLACE}")
    turn_rolling_settings(spec)
    if "turn_wait_s" not in section:
        try:
            return float(int(section["turn_max_tokens"]) * DEFAULT_TURN_S_PER_TOKEN)
        except (KeyError, TypeError, ValueError) as exc:
            raise HarnessConfigError("spec agentic.turn_wait_s is unset and turn_max_tokens gives no default: "
                                     f"{exc!r}") from exc
    value = section["turn_wait_s"]
    if value is None:
        return None
    try:
        wait = None if isinstance(value, bool) else float(value)
    except (TypeError, ValueError):
        wait = None
    if wait is None or not 0 <= wait < float("inf"):
        raise HarnessConfigError(f"spec agentic.turn_wait_s must be a number >= 0 or null, got {value!r}")
    return wait


# turn_checks_warning: a post-load probe estimated longer than this (s) is warned about
TURN_CHECKS_WARN_S = 30.0


def turn_checks_warning(spec: Mapping[str, Any]) -> str | None:
    """A warning for a ``turn`` spec whose post-load probe adds a long pause to every
    switch. The loader runs the post-load checks inside the load, and in ``turn`` mode
    the load runs with the gate closed: every fixed prompt is answered greedily up to
    ``checks.fixed_max_tokens`` output tokens (default 2048) before the gate opens. At
    :data:`~.turn_switch.DEFAULT_TURN_S_PER_TOKEN` s per token an estimate above
    :data:`TURN_CHECKS_WARN_S` is warned (a small model in the GPU rehearsal kept
    writing to the limit: 73 s of a 76 s load at 2048, 4 s at 96). None: not ``turn``,
    no fixed prompt, or a short probe."""
    from .sampler_checks import PostLoadChecks

    section = spec.get("agentic") if isinstance(spec.get("agentic"), Mapping) else {}
    if str(section.get("weight_switch", "auto")) != "turn":
        return None
    checks = spec.get("checks") if isinstance(spec.get("checks"), Mapping) else {}
    if "fixed_prompts" in checks and not checks["fixed_prompts"]:
        return None
    try:
        tokens = int(checks.get("fixed_max_tokens", PostLoadChecks.fixed_max_tokens))
    except (TypeError, ValueError):
        return None  # a bad value is the checks' own error
    seconds = tokens * DEFAULT_TURN_S_PER_TOKEN
    if seconds <= TURN_CHECKS_WARN_S:
        return None
    return (f"weight_switch turn: every switch runs the post-load checks with the gate closed, and the fixed-prompt "
            f"probe may generate up to checks.fixed_max_tokens {tokens} tokens per prompt (about {seconds:g} s at "
            f"{DEFAULT_TURN_S_PER_TOKEN:g} s/token), all of it added to every pause (load_s of "
            f"rl_agentic_turn_switch); set checks.fixed_max_tokens to the answer length the model needs")


# drain_timeout_warning: the smallest drain cut suggested with agentic.compaction (not measured):
# the uncompacted K3.1 trial p90 (about 980 s) + 3 compactions x about 380 s (a summary of
# turn_max_tokens 8192 at 40 ms ITL, an uncached 262k prefill at about 5.8k tok/s, the next
# segment's first prefill), rounded up
COMPACTION_DRAIN_FLOOR_S = 2400.0


def drain_timeout_warning(spec: Mapping[str, Any], *, live_engine: bool | None = None) -> str | None:
    """A warning for a spec that resolves to the ``drain`` weight switch and whose
    ``agentic.drain_timeout_s`` (or no ``drain_timeout_s``) exceeds
    ``reload_max_defer_s``: the drain is cut at ``reload_max_defer_s``
    (:func:`effective_drain_timeout`). ``weight_switch: auto`` resolves as the
    sampler does (:func:`resolve_weight_switch`): ``live`` on a live-update engine
    (``live_engine``; None: read from the spec, :func:`spec_live_engine`), so
    such a spec gets no warning.

    With ``agentic.compaction`` set, a drain that has a cut is also warned: a
    compacted trial is a long one (it filled the context budget at least once,
    and each compaction adds a summary turn and an uncached prefill of the next
    segment), and a trial still running at the cut is lost with all its
    segments (its reward never comes, so none of them trains)."""
    section = spec.get("agentic") if isinstance(spec.get("agentic"), Mapping) else None
    if section is None:
        return None
    switch = str(section.get("weight_switch", "auto"))
    live = spec_live_engine(spec) if live_engine is None else bool(live_engine)
    if switch in ("live", "turn") or (switch == "auto" and live):
        return None
    cap = reload_max_defer_s(spec)
    if cap is None:
        return None
    drain = section.get("drain_timeout_s")
    return drain_cut_warning(None if drain is None else float(drain), cap,
                             compaction=section.get("compaction") is not None)


def drain_cut_warning(drain: float | None, cap: float, *, compaction: bool = False) -> str | None:
    """The warning of a drain-mode sampler's cut (:func:`drain_timeout_warning`, the
    dependency rule in :mod:`yeto.breakers.rules_timing`): ``drain`` the
    ``agentic.drain_timeout_s`` (None: unset), ``cap`` the ``reload_max_defer_s``."""
    note = None
    if compaction:
        cut = effective_drain_timeout(drain, cap)
        note = (f"agentic.compaction with the drain weight switch: every release cuts the trials still running "
                f"{cut:g} s after its drain began, and a cut compacted trial is lost with all its segments "
                f"(compacted trials are the long ones, each compaction adds a summary turn), so the groups' "
                f"baselines come from the short trials; prefer weight_switch live on an engine with live_update, "
                f"else raise drain_timeout_s and reload_max_defer_s together to at least "
                f"{COMPACTION_DRAIN_FLOOR_S:g} s (an estimate for a 262k budget and 3 compactions; measure the "
                f"compacted trials' wall time) and release less often (--rl-release-every N with "
                f"--rl-max-policy-age raised to match); watch rl_agentic_drain abandoned_trials")
    if drain is not None and drain <= cap:
        return note
    shown = "unset (no bound)" if drain is None else f"{drain:g} s"
    return ("" if note is None else f"{note}; ") + (
            f"agentic.drain_timeout_s is {shown}, above reload_max_defer_s {cap:g} s: a drain-mode weight switch "
            f"waits at most {cap:g} s on running trials, then cancels them (lost as drain_timeout); set "
            f"drain_timeout_s <= reload_max_defer_s to make that explicit")


def engine_max_model_len(engine: Any) -> int | None:
    """The engine's own ``max_model_len`` (None: it gives none, or cannot tell yet)."""
    try:
        limit = getattr(engine, "max_model_len", None) if engine is not None else None
    except Exception:  # noqa: BLE001 - an engine that cannot tell yet
        return None
    return int(limit) if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0 else None


def spec_compaction(spec: Mapping[str, Any], engine: Any = None) -> Any:
    """The records proxy's :class:`~yeto.rl.compaction.CompactionConfig` from the spec's
    ``agentic.compaction`` (:func:`yeto.rl.compaction.config_from_spec`), or None
    without one. ``context_budget`` is checked against the engine's own
    ``max_model_len`` when the engine gives one, else the spec's. Raises
    :class:`~yeto.rl.agentic.HarnessConfigError`."""
    from yeto.rl.agentic import HarnessConfigError
    from yeto.rl.compaction import config_from_spec

    try:
        limit = getattr(engine, "max_model_len", None) if engine is not None else None
        limit = int(limit) if isinstance(limit, int) and not isinstance(limit, bool) else None
    except Exception:  # noqa: BLE001 - an engine that cannot tell yet: the spec's value
        limit = None
    try:
        return config_from_spec(spec, max_model_len=limit)
    except (TypeError, ValueError) as exc:
        raise HarnessConfigError(f"spec {exc}") from exc


def proxy_compaction_trials(build: Callable[..., Any]) -> Callable[..., Any]:
    """``build`` (a Harbor trial-config builder) that refuses a task whose agent compacts
    its own history (:data:`~yeto.rl.harness.harbor.pi_config.PROXY_COMPACTION_AGENTS`):
    with the records proxy compacting, the agent's own compaction must stay off. The
    refusal is a :class:`~yeto.rl.agentic.HarnessConfigError` (it stops the sampler,
    as every trial-config error does). pi gets the longer call timeout of a
    compacting round (:func:`~yeto.rl.harness.harbor.pi_config.use_proxy_compaction_timeouts`)."""
    from yeto.rl.agentic import HarnessConfigError
    from yeto.rl.harness.harbor.pi_config import PROXY_COMPACTION_AGENTS, use_proxy_compaction_timeouts

    def checked(task: Any, endpoint: str) -> Any:
        if str(task.agent) not in PROXY_COMPACTION_AGENTS:
            raise HarnessConfigError(
                f"task {task.task_id}: agent {task.agent!r} may compact its own history, which the records "
                f"proxy's agentic.compaction cannot follow; use {', '.join(sorted(PROXY_COMPACTION_AGENTS))}")
        config = build(task, endpoint)
        use_proxy_compaction_timeouts(config.agent)  # a compacting call is longer (pi_config)
        return config

    return checked


# Upper bound for the default CPU render worker pool (``agentic.proxy.render_workers``).
DEFAULT_RENDER_WORKERS_CAP = 8


def default_render_workers() -> int:
    """Default thread count for the records proxy's isolated CPU render executor."""
    return max(1, min(os.cpu_count() or 4, DEFAULT_RENDER_WORKERS_CAP))


def _render_workers_setting(proxy_cfg: Mapping[str, Any], *, session_host: bool) -> int | None:
    """Thread count for ``RecordsProxy``'s ``render_executor``, or None to run inline.

    Explicit ``agentic.proxy.render_workers``: ``0`` disables offloading and an
    int >= 1 sizes the bounded ``records-cpu`` thread pool on either a session
    host or a plain agentic sampler. When omitted or ``None``, a session host
    defaults to :func:`default_render_workers` while a plain sampler stays
    inline (unchanged behavior).
    """
    from yeto.rl.agentic import HarnessConfigError

    if "render_workers" not in proxy_cfg or proxy_cfg["render_workers"] is None:
        return default_render_workers() if session_host else None
    raw = proxy_cfg["render_workers"]
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise HarnessConfigError(f"spec agentic.proxy.render_workers must be an int >= 0, got {raw!r}")
    return None if raw == 0 else raw


def _streaming_mode_setting(proxy_cfg: Mapping[str, Any]) -> str:
    """``agentic.proxy.streaming_mode``: ``"buffered"`` (default) or ``"passthrough"``."""
    from yeto.rl.agentic import HarnessConfigError
    from yeto.rl.harness.gateway.streaming import STREAMING_BUFFERED, STREAMING_MODES

    if "streaming_mode" not in proxy_cfg or proxy_cfg["streaming_mode"] is None:
        return STREAMING_BUFFERED
    raw = proxy_cfg["streaming_mode"]
    if not isinstance(raw, str) or raw not in STREAMING_MODES:
        raise HarnessConfigError(
            f"spec agentic.proxy.streaming_mode must be one of {STREAMING_MODES}, got {raw!r}")
    return raw


def harness_settings(
    section: Mapping[str, Any], environ: Mapping[str, str] | None = None,
) -> tuple[str | None, tuple[str, ...], int]:
    """Validate the same harness settings at preflight and on the sampler."""
    from yeto.rl.agentic import HarnessConfigError
    from yeto.rl.agentic.types import is_safe_id

    mix = section.get("harness_mix")
    if "harness_mix" in section and (not isinstance(mix, list) or not mix or not all(map(is_safe_id, mix))):
        raise HarnessConfigError("spec agentic.harness_mix must be a non-empty list of safe agent names")
    seed = section.get("harness_mix_seed", 42)
    if type(seed) is not int:
        raise HarnessConfigError("spec agentic.harness_mix_seed must be an integer")
    url = section.get("agent_server_url")
    if url is not None:
        from yeto.rl.harness.harbor.agent_server import resolve_agent_server_url

        url = resolve_agent_server_url(url, environ)
    return url, tuple(mix or ()), seed


def round_factory(spec: Mapping[str, Any], engine: Any, environ: Mapping[str, str], *,
                  wal: Any = None) -> Callable[..., AgenticRound]:
    """``make_round`` of :func:`~.engine_sampler.build_engine_sampler` from the
    spec's ``agentic`` section (``engine_sampler_entry``):

    * ``template`` (a :mod:`yeto.rl.harness.chat_templates` name), ``tokenizer``
      (default ``base_dir``), ``model`` (the model name the agent sends);
      ``template_kwargs`` (optional): extra template variables over the
      template's own;
    * ``turn_max_tokens``: the signed ``max_tokens`` of each model call;
    * ``max_response_len`` / ``max_prompt_len``: the trainer's row widths (a
      longer stream is cut / ABORTED);
    * ``max_in_flight``: concurrent trials; ``min_samples`` (default 2);
    * ``warmup_max_in_flight`` (optional, absent: off): until the trainer has
      released trained weights (a release above v0 in the store: with
      ``--rl-release-every N`` that is N rounds after its first trained round),
      at most this many trials run (min with ``max_in_flight``): a trainer that
      never trains does not cost a full pool of sandboxes (a fleet run opened 52
      boat sandboxes while its trainers failed their first step). Once it has,
      the full cap holds for good. The store is read on the sampler's calling
      thread, never on the trials' loop;
    * ``weight_switch``: ``auto`` (default: ``live`` on a live-update engine,
      else ``drain``), ``drain``, ``live`` or ``turn`` (an engine that reloads in
      place; ``turn_wait_s``, :func:`turn_settings`: the records proxy calls the
      engine through a :class:`~.turn_switch.TurnSwitch`; optional
      ``turn_rolling``, default off, enables staggered multi-batch reloads via
      :func:`turn_rolling_settings`); ``drain_timeout_s``
      (default None); in drain mode the drain is cut at
      min(``drain_timeout_s``, the spec's ``reload_max_defer_s``)
      (:func:`effective_drain_timeout`; a larger ``drain_timeout_s`` is logged
      as a warning); ``abandon_grace_s`` (default 120): after the drain's
      timeout cancelled its trials, the longest wait for one that ignores the
      cancel (blocked in a sandbox tool call) before it is counted lost and
      the drain ends (>= 0). Both deadlines are timers of the trials' loop
      (a group being written does not delay them): the last trial ends at
      most the cut + the grace after the drain began (``trials_ended_s`` of
      the drain event). The groups that ended are written before the drain
      ends and the release loads, so ``waited_s`` is ``trials_ended_s`` + the
      time to write what was still unwritten (nothing a finished trial
      produced is in memory only while the engine loads).
      A detached trial keeps its admission slot and its sandbox until it ends
      by itself (at most its agent timeout): until then that many fewer new
      trials start (``agentic.detached_in_flight`` in the round event). Its
      recorder session is closed, so it gets no further model output; its
      sandbox is left to the trial's own teardown;
    * ``proxy``: ``{"host", "port", "render_workers", "streaming_mode"}`` of the records proxy;
      the public base and the path secret come from
      ``YETO_RECORDS_PROXY_PUBLIC_BASE`` and ``YETO_RECORDS_PROXY_SECRET_FILE``
      (the Modal tunnel, written in the container). ``render_workers`` (optional
      int >= 0) sizes the isolated CPU worker pool (``records-cpu``) that
      offloads template rendering, encoding, parsing and large JSON
      serialization off the ``aiohttp`` event loop (``0`` disables offloading;
      defaults to ``min(cpu_count, 8)`` on a session host and inline otherwise).
      ``streaming_mode`` (optional, default ``"buffered"``) selects buffered SSE
      or incremental token SSE (``"passthrough"``);
    * ``infra_retries``: runs again of a trial that failed on infrastructure before
      the policy ran, per slot (default 2; 0 = off);
    * ``infra_retry_backoff_s``: the first such retry's wait, doubled per retry of
      the slot, at most 60 s, less what the failed trial ran (default 5; 0 = none);
    * ``infra_streak`` (optional): ``{"enabled", "max_n", "cooldown_s", "action"}``
      of breaker ``sampler.infra_streak`` (:mod:`.infra_streak`; default on, 5
      groups, ``warn``; ``pause`` holds the store dispenser's claims for up to 300 s);
    * ``task_defaults``: :meth:`AgentTask.from_mapping` defaults; ``provider``
      falls back to ``HARBOR_ENV_TYPE``;
    * ``harness_mix`` assigns one agent per task using ``harness_mix_seed`` (default 42).
      An explicit row agent wins. ``agent_server_url`` runs trials on a remote Harbor
      server (HTTP(S) base URL, or ``from_env`` for ``HARBOR_AGENT_SERVER_URL``).
    * ``compaction`` (optional, default off): the records proxy's context
      compaction (:func:`spec_compaction`; one training sample per segment).

    A session host (the spec's ``session_host``, :mod:`.session_host`): the tokenizer
    is ``session_host.tokenizer`` (the host has no model weights); the records proxy
    listens on ``session_host.proxy_listen`` (the docker bridge address the local
    sandboxes reach) and that address is the public base unless
    ``YETO_RECORDS_PROXY_PUBLIC_BASE`` names another; the records proxy's engine calls
    run on an executor of their own (``max_in_flight`` + 4 threads,
    :class:`~yeto.rl.harness.gateway.records.RecordingBackend`), and a round never
    stops for an engine pool with no engine up (the calls wait in the pool).

    ``min_samples``, ``infra_retries``, the drain and ``infra_streak`` are read
    through the breaker registry (``yeto.rl.engine.sampler_breakers``; the keys
    above are its spec aliases). Harbor's settings (task directories, trials,
    provider kwargs) are the environment variables both backends read
    (``HarborSettings.from_env``)."""
    from functools import partial
    from pathlib import Path

    from yeto.rl.agentic import HarnessConfigError
    from yeto.rl.harness.chat_templates import ChatTemplate
    from yeto.rl.harness.gateway import records_env
    from yeto.rl.harness.gateway.proxy import RecordsProxy
    from yeto.rl.harness.gateway.recorder import ProxyTokenRecorder

    from .session_host import parse_session_host, resolve_proxy_secret

    section = dict(spec["agentic"])
    server_url, mix, mix_seed = harness_settings(section, environ)
    host = parse_session_host(spec)  # None without session_host: every line below as before
    try:
        sampling = dict(spec["sampling"])
        signed = {"max_tokens": int(section["turn_max_tokens"]),
                  "temperature": float(sampling.get("temperature", 1.0)), "top_p": float(sampling.get("top_p", 1.0))}
        tokenizer = host.tokenizer if host is not None else section.get("tokenizer") or spec.get("base_dir")
        template = ChatTemplate.load(str(section["template"]), tokenizer_path=tokenizer,
                                     trust_remote_code=bool(section.get("trust_remote_code", False)))
        if section.get("template_kwargs"):  # e.g. Kimi-K3.1's {"thinking_effort": "low"}
            spec_ = template.spec
            template = ChatTemplate(dataclasses.replace(spec_, template_kwargs={
                **spec_.template_kwargs, **dict(section["template_kwargs"])}), template.tokenizer)
        model = str(section.get("model", "model"))
        max_in_flight = int(section["max_in_flight"])
        warmup = section.get("warmup_max_in_flight")
        if warmup is not None and (isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 1):
            raise ValueError(f"warmup_max_in_flight {warmup!r} (an int >= 1, or absent)")
        max_response_len = int(section["max_response_len"])
        switch = str(section.get("weight_switch", "auto"))
    except (KeyError, TypeError, ValueError) as exc:
        raise HarnessConfigError(f"spec agentic section: bad or missing {exc}") from exc
    proxy_cfg = dict(section.get("proxy") or {})
    render_workers = _render_workers_setting(proxy_cfg, session_host=host is not None)
    streaming_mode = _streaming_mode_setting(proxy_cfg)
    path_secret = resolve_proxy_secret(host, environ)
    public_base = str(environ.get(records_env.PROXY_PUBLIC_BASE_ENV, "") or "").strip() or None
    if host is not None and public_base is None and host.proxy_public_base:
        public_base = host.proxy_public_base
    if public_base and not path_secret:
        raise HarnessConfigError("a public records-proxy base needs a path secret (the tunnel is public)")
    if host is not None:  # the sandboxes reach the proxy on its configured listen/public address
        proxy_cfg = {**proxy_cfg, "host": host.proxy_host, "port": host.proxy_port}
        bridge = f"[{host.proxy_host}]" if ":" in host.proxy_host else host.proxy_host
        public_base = public_base or f"http://{bridge}:{host.proxy_port}"
    compaction = spec_compaction(spec, engine)
    if compaction is not None:
        from yeto.rl.compaction import describe, segment_width, summary_length_note

        logger.info("agentic.compaction: %s", describe(compaction))
        _width, width_warning = segment_width(spec, compaction, max_model_len=getattr(engine, "max_model_len", None))
        if width_warning is not None:
            logger.warning(width_warning)
        length_note = summary_length_note(compaction, int(section["turn_max_tokens"]),
                                          getattr(engine, "max_model_len", None))
        if length_note is not None:
            logger.info(length_note)
    turn_wait_s = turn_settings(spec)  # a bad weight_switch / turn_wait_s / turn_rolling: before anything starts
    turn_rolling = turn_rolling_settings(spec)
    fast_lane = fast_lane_settings(spec)
    turn_switch = None
    if switch == "turn":
        if not reloads_in_place(engine):
            raise HarnessConfigError(f"spec agentic.{TURN_NEEDS_IN_PLACE}")
        turn_switch = TurnSwitch(engine, wait_s=turn_wait_s, rolling=turn_rolling)
    progress_table = None
    if fast_lane is not None:
        from .group_progress import GroupProgressTable

        initial_cap = min(max_in_flight, int(warmup)) if warmup is not None else max_in_flight
        progress_table = GroupProgressTable(fast_lane, max_in_flight=initial_cap)
    engine_executor = None
    if host is not None:  # its own threads: calls waiting for an engine never take the loop's default ones
        engine_executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_in_flight + 4,
                                                                thread_name_prefix="records-engine")
    render_executor = None
    if render_workers is not None:  # isolated CPU pool: long template renders never stall the event loop
        render_executor = concurrent.futures.ThreadPoolExecutor(max_workers=render_workers,
                                                                thread_name_prefix="records-cpu")
    owned_executors = [ex for ex in (engine_executor, render_executor) if ex is not None]
    try:
        from yeto.rl.harness.gateway.streaming import STREAMING_PASSTHROUGH, IncrementalDeltaEmitter

        proxy_engine = turn_switch or engine
        if streaming_mode == STREAMING_PASSTHROUGH:
            if not supports_streaming(proxy_engine):
                if returns_routed_experts(proxy_engine):
                    logger.warning(
                        "agentic.proxy.streaming_mode='passthrough' with R3 enabled: engine does not "
                        "advertise streaming R3 support; safely falling back to buffered SSE so R3 "
                        "routed_experts are never dropped")
                else:
                    logger.warning(
                        "agentic.proxy.streaming_mode='passthrough': engine %s does not support "
                        "streaming; safely falling back to buffered SSE", type(proxy_engine).__name__)
            elif not IncrementalDeltaEmitter.can_stream(template):
                logger.warning(
                    "agentic.proxy.streaming_mode='passthrough': template %r declares no stream_markers; "
                    "safely falling back to buffered SSE", template.spec.name)
        proxy_executors: dict[str, Any] = {}
        if engine_executor is not None:
            proxy_executors["engine_executor"] = engine_executor
        if render_executor is not None:
            proxy_executors["render_executor"] = render_executor
        if streaming_mode == STREAMING_PASSTHROUGH:
            proxy_executors["streaming_mode"] = streaming_mode
        if wal is not None:
            proxy_executors["wal"] = wal
        if progress_table is not None:
            proxy_executors["progress_table"] = progress_table
        native = section.get("miles_session_v2", False)
        if type(native) is not bool:
            raise HarnessConfigError("agentic.miles_session_v2 must be a boolean")
        proxy_class, recorder_class = RecordsProxy, ProxyTokenRecorder
        if native:
            from yeto.rl.harness.gateway.miles_tree import MilesTreeProxy, MilesTreeRecorder, register_native_sampler

            if not server_url or wal is not None or compaction is not None:
                raise HarnessConfigError("Miles session v2 requires external Harbor without proxy compaction or WAL")
            if max_response_len < int(engine.max_model_len):
                raise HarnessConfigError("Miles session v2 must fit a full engine context in each training row")
            proxy_class, recorder_class = MilesTreeProxy, MilesTreeRecorder
        proxy = proxy_class(proxy_engine, template, model=model, signed_sampling=signed,
                             clamp_request_tokens=bool(server_url),
                             sampler_id=str(spec.get("sampler_id", "records-proxy")),
                             compaction=compaction,  # None (no agentic.compaction): as before
                             r3_response_len=max_response_len,  # R3 rows cut to the training window
                             **proxy_executors)
        recorder = recorder_class(proxy, host=str(proxy_cfg.get("host", "127.0.0.1")),
                                      port=int(proxy_cfg.get("port", 0)), public_base=public_base,
                                      path_secret=path_secret,
                                      allow_compaction=True)  # one buffer sample per compaction segment
        defaults = {"model_name": model, **dict(section.get("task_defaults") or {})}
        if server_url:
            from yeto.rl.harness.harbor import HarborAgentServerHarness

            harness = HarborAgentServerHarness(server_url, sampling_params=signed)
            defaults.setdefault("provider", "agent-server")
        else:
            from yeto.rl.harness.harbor import HarborHarness, HarborSettings, build_trial_config

            settings = dataclasses.replace(HarborSettings.from_env(), turn_max_tokens=signed["max_tokens"])
            build = partial(build_trial_config, settings=settings)
            if compaction is not None:
                build = proxy_compaction_trials(build)
            harness = HarborHarness(build, setup_retries=settings.setup_retries)
            provider = str(environ.get("HARBOR_ENV_TYPE", "") or "").strip().lower()
            if provider:
                defaults.setdefault("provider", provider)
        if switch not in WEIGHT_SWITCHES:
            raise HarnessConfigError(f"spec agentic.weight_switch must be one of {WEIGHT_SWITCHES}, got {switch!r}")
        switch = resolve_weight_switch(switch, engine)
        if switch == "live" and not updates_during_generation(engine):
            raise HarnessConfigError("spec agentic.weight_switch live needs an engine with live_update")
        if not server_url and defaults.get("provider"):
            # A trial waiting for a sandbox slot would spend its wall-clock budget waiting:
            # the cap (harness.sandbox_caps.max_sandboxes, required for remote-docker) must cover max_in_flight.
            from yeto.rl.harness.harbor.agentenv_client import check_in_flight_cap as check_agentenv_cap
            from yeto.rl.harness.harbor.boat_client import check_in_flight_cap
            from yeto.rl.harness.harbor.capacity import process_limits

            if defaults["provider"] == "boat":
                check_in_flight_cap(max_in_flight)
            if defaults["provider"] == "agentenv":
                check_agentenv_cap(max_in_flight)
            slots = process_limits().slots(str(defaults["provider"]))
            if slots is not None and slots.limit < max_in_flight:
                raise HarnessConfigError(f"agentic.max_in_flight {max_in_flight} exceeds the {defaults['provider']} "
                                         f"sandbox cap {slots.limit} (harness.sandbox_caps.max_sandboxes, "
                                         "env HARBOR_MAX_SANDBOXES)")
        from yeto.breakers import BreakerConfigError

        from .infra_streak import InfraStreak, startup_line
        from .sampler_breakers import spec_breakers

        try:  # min_samples, infra_retries, the drain: the breaker registry's sampler entries
            limits = spec_breakers(spec)
        except BreakerConfigError as exc:
            raise HarnessConfigError(f"spec agentic section: {exc}") from exc
        drain_timeout_s, abandon_grace_s = drain_settings(spec, drain=switch == "drain", resolved=limits)  # checked first
        infra_retries = limits.get("sampler.infra_retries.max_n")
        backoff = section.get("infra_retry_backoff_s", DEFAULT_INFRA_RETRY_BACKOFF_S)
        if isinstance(backoff, bool) or not isinstance(backoff, (int, float)) or not 0 <= backoff < float("inf"):
            raise HarnessConfigError(f"spec agentic.infra_retry_backoff_s must be a number >= 0, got {backoff!r}")
        min_samples = limits.get("sampler.min_samples.min_n")
        print(startup_line(InfraStreak.of(limits)), flush=True)
        if switch == "drain":
            warning = drain_timeout_warning(spec, live_engine=False)
            if warning is not None:
                logger.warning(warning)
        if switch == "turn":
            warning = turn_checks_warning(spec)
            if warning is not None:
                logger.warning(warning)
        loop = LoopThread(workers=max_in_flight + 8)
        loop.executors.extend(owned_executors)
    except BaseException:
        for executor in owned_executors:
            executor.shutdown(wait=False, cancel_futures=True)
        raise

    def make(engine_: Any, writer: Any, **kwargs: Any) -> AgenticRound:
        if native:
            register_native_sampler(spec, kwargs.get("incarnation"))
        return AgenticRound(engine_, writer, recorder=recorder, harness=harness, max_in_flight=max_in_flight,
                            max_response_len=max_response_len,
                            max_prompt_len=None if section.get("max_prompt_len") is None
                            else int(section["max_prompt_len"]),
                            min_samples=min_samples, task_defaults=defaults,
                            harness_mix=mix, harness_mix_seed=mix_seed,
                            sampling_params={"temperature": signed["temperature"], "top_p": signed["top_p"]},
                            weight_switch=switch, drain_timeout_s=drain_timeout_s, loop=loop,
                            abandon_grace_s=abandon_grace_s,
                            infra_retries=infra_retries, infra_streak=InfraStreak.of(limits),
                            infra_retry_backoff_s=float(backoff), warmup_max_in_flight=warmup,
                            **({"turn_switch": turn_switch} if turn_switch is not None else {}),
                            **({"progress_table": progress_table} if progress_table is not None else {}),
                            **({"engine_waits": True} if host is not None else {}),
                            **({"wal": wal} if wal is not None else {}), **kwargs)

    return make
