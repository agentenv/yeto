"""Metadata extraction that runs *inside* the Miles rollout process.

Upstream rollout functions call, at the end of every training rollout::

    rollout_sample_filter_path(args, data)                  # the kept groups
    rollout_all_samples_process_path(args, all_samples, data_source)

``record_trained_groups`` remembers which groups were actually kept (the
dynamic-sampling filter plus the batch-size cap decide this, and only ``data``
reflects the cap), without modifying them. ``extract_rollout_metadata`` then
reduces every group to a small JSON-able record (ids, policy token, reward
summary, token counts) and ships it to a sink; tokens, logprobs and tensors
never leave the rollout process.

Sinks (``YETO_ROLLOUT_META_SINK``):

* ``ray:<actor_name>`` (default ``ray:yeto_rollout_meta``) -- a named Ray actor
  created by :class:`~.rollout.RayMetadataSink` in the driver;
* ``dir:<path>`` -- one atomic JSON file per rollout (single-node / tests).

The same sink carries the other direction for one value: the driver-side
``MilesRolloutPool`` stores the published policy token
(``yeto:<rollout_id>:<policy_tensor_hash>``) before each rollout, and
``policy_buffer_filter`` (``--buffer-filter-path``) reads it inside the rollout
process to keep only complete groups of exactly that policy -- the ports
equivalent of legacy ``_complete_group_for_policy`` group-reuse filtering.

Import-light: nothing here imports miles or torch.
"""

from __future__ import annotations

import json
import math
import os
import statistics
import tempfile
import threading
from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from yeto.rl.adapters.miles.ext_args import ext_attr
from yeto.rl.adapters.miles.proc_state import pop_proc_state, proc_state, set_proc_state, take_runtime_stats

META_SINK_ENV = "YETO_ROLLOUT_META_SINK"
DEFAULT_SINK_ACTOR = "yeto_rollout_meta"
# Per-step seconds of the last metadata hook run (printed by record_trained_groups)
_HOOK_TIMES: dict[str, float] = {}


def _timed(name: str, fn: Any, *args: Any, **kwargs: Any) -> Any:
    import time

    started = time.monotonic()
    try:
        return fn(*args, **kwargs)
    finally:
        _HOOK_TIMES[name] = _HOOK_TIMES.get(name, 0.0) + time.monotonic() - started
DEFAULT_SINK = f"ray:{DEFAULT_SINK_ACTOR}"
METADATA_SCHEMA = "yeto-rollout-meta-v1"
_TRAINED_ATTR = "_yeto_trained_group_keys"
# Kept-sample stop tokens masked for a 0.0 placeholder logprob this rollout.
_PLACEHOLDER_ATTR = "_yeto_placeholder_logprob_tokens"
_BOUNDED_FILTER_STATE_ATTR = "_yeto_bounded_filter_state"
# Per-round algorithm counters reported by rollout-side algorithm code AFTER
# the all-samples hook ran (e.g. the rl-algo-seq-and-adv reward dispatcher's
# non-zero advantage count, computed in reward post-processing). They travel
# as a separate sink record keyed by rollout_id and are merged into that
# rollout's metadata by the driver-side reader, so they are never attributed
# to the next round.
ROUND_META_SCHEMA = "yeto-rl-round-metadata-v1"
# The cross-version IS estimate of a fully_async round, sent after the round's
# metadata (the prefill scoring runs in the background, off the rollout's critical path)
LATE_META_SCHEMA = "yeto-rl-late-round-metadata-v1"
# buffer_stale_groups: groups the sample-buffer reader passed over this round
# because they were older than max_policy_age (consumed, not trained)
# buffer_xhw_quarantined / buffer_xhw_downweighted: groups the xhw guard passed over /
# scaled this round (yeto.rl.engine.xhw_guard)
# buffer_incomplete_groups / buffer_dropped_small_groups / buffer_carried_over_groups /
# buffer_padded_samples: short groups trained, groups too small to train, whole groups
# held for the next round, loss-free padding samples (BatchReader group_size)
BUFFER_FILL_KEYS = ("buffer_incomplete_groups", "buffer_dropped_small_groups",
                    "buffer_carried_over_groups", "buffer_padded_samples")
# buffer_compacted_groups / _trials / _samples: groups with compacted trials trained this
# round, those trials, and their segment samples (reported only when there are any)
BUFFER_COMPACTED_KEYS = ("buffer_compacted_groups", "buffer_compacted_trials", "buffer_compacted_samples")
# buffer_damaged_payload_groups: groups the reader passed over because their payload
# is missing or is not a group; buffer_duplicate_task_groups: because an earlier group
# of the buffer holds their store-dispenser task (both consumed, not trained);
# buffer_duplicate_task_unverified_groups: of those, the ones whose earlier group this
# trainer process did not judge itself (below a restored watermark)
# buffer_unidentified_groups: groups of a version no record names, passed over by a
# trainer that resumed behind its releases (BatchReader.set_unidentified_gate)
# buffer_read_cursor / buffer_read_shards {shard: position}: where the trainer's buffer
# reader stands after the round's takes (the driver's cache for the policy releases)
ROUND_METADATA_KEYS = frozenset({"nonzero_advantages", "buffer_stale_groups", "buffer_unidentified_groups",
                                 "buffer_read_cursor",
                                 "buffer_xhw_quarantined", "buffer_xhw_downweighted",
                                 "buffer_damaged_payload_groups", "buffer_duplicate_task_groups",
                                 "buffer_duplicate_task_unverified_groups", *BUFFER_FILL_KEYS,
                                 *BUFFER_COMPACTED_KEYS})
# buffer_source_tokens {source: tokens}, buffer_source_groups {group source: groups},
# buffer_source_stats {source: {stat: value}}: the per-source composition and rollout-side
# statistics of the round (xhw guard)
# buffer_stale_by_segments {segment bucket: stale trials} (with compaction only)
ROUND_METADATA_DICT_KEYS = frozenset({"buffer_source_tokens", "buffer_source_groups", "buffer_source_stats",
                                      "buffer_stale_by_segments",
                                      "buffer_read_shards"})
# buffer_stale_positions: the task-dispenser positions of those groups,
# as row runs (data_split.row_runs); only groups whose sampler had a dispenser
# buffer_unidentified_versions: [[version, groups], ...]; buffer_unidentified_positions:
# their task-dispenser positions as row runs
ROUND_METADATA_LIST_KEYS = frozenset({"buffer_stale_positions", "buffer_unidentified_versions",
                                      "buffer_unidentified_positions"})
# buffer_damaged_payloads: one record per such group ({"position", "sample_id",
# "payload_ref", "reason"[, "dispense_position"]}); buffer_duplicate_tasks: ({"slot",
# "position", "sample_id", "first_position", "first_sample_id", "first_trained_here"
# [, "plan", "attempt"]}); BatchReader's TakeReport
ROUND_METADATA_RECORD_KEYS = frozenset({"buffer_damaged_payloads", "buffer_duplicate_tasks"})


def current_round_id(samples: Sequence[Any] = (), sink: str | None = None) -> int | None:
    """The training round of the rollout being processed.

    Authoritative source: the round the driver set for this rollout
    (:func:`put_rollout_round`), else the version of the policy token it
    published (``yeto:<rollout_id>:<hash>``; the two differ only under rollout
    ahead). ``Sample.rollout_id`` is NOT used when either exists: in
    multi-segment agentic rollouts it is a trajectory key (Miles
    ``agentic_tool_call.py``), not the round. Without both (unit fixtures,
    legacy) the first sample's ``rollout_id`` is the fallback.
    """
    try:
        explicit = current_rollout_round(sink)
        token = current_policy_token(sink) if explicit is None else None
    except ImportError:  # no Ray in this process (unit fixtures): no published token
        explicit = token = None
    if explicit is not None:
        return explicit
    if token:
        from yeto.rl.core import parse_policy_snapshot_token

        return parse_policy_snapshot_token(token)[0]
    return next(
        (s.rollout_id for s in samples if getattr(s, "rollout_id", None) is not None), None
    )


def record_round_metadata(
    args: Any, samples_or_rollout_id: Any, *, sink: str | None = None, **counts: Any
) -> None:
    """Rollout side: report this rollout's per-round counters (call once per rollout)."""

    del args
    unknown = sorted(set(counts) - ROUND_METADATA_KEYS - ROUND_METADATA_LIST_KEYS - ROUND_METADATA_DICT_KEYS
                     - ROUND_METADATA_RECORD_KEYS)
    if unknown:
        raise RuntimeError(f"unknown per-round metadata keys {unknown}")
    for key, value in counts.items():
        if key in ROUND_METADATA_DICT_KEYS:
            if not isinstance(value, Mapping) or not all(isinstance(k, str) for k in value):
                raise RuntimeError(f"per-round metadata {key} must be a mapping with str keys")
            continue
        if key in ROUND_METADATA_RECORD_KEYS:
            if not isinstance(value, list) or any(
                    not isinstance(record, Mapping) or not all(isinstance(k, str) for k in record)
                    for record in value):
                raise RuntimeError(f"per-round metadata {key} must be a list of mappings with str keys")
            continue
        if key in ROUND_METADATA_LIST_KEYS:
            if not isinstance(value, list) or any(
                    not isinstance(run, list) or any(isinstance(v, bool) or not isinstance(v, int)
                                                     for v in run) for run in value):
                raise RuntimeError(f"per-round metadata {key} must be a list of int runs")
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise RuntimeError(f"per-round metadata {key} must be a non-negative int")
    if isinstance(samples_or_rollout_id, int) and not isinstance(samples_or_rollout_id, bool):
        rollout_id = samples_or_rollout_id
    else:
        rollout_id = current_round_id(_flat(samples_or_rollout_id), sink)
    if rollout_id is None:
        raise RuntimeError("per-round metadata needs the rollout id")
    put_to_sink({"schema": ROUND_META_SCHEMA, "rollout_id": int(rollout_id), **counts}, sink)
POLICY_TOKEN_FILE = "policy-token"
_REUSABLE_STATUSES = frozenset({"completed", "truncated"})


def _flat(group: Sequence[Any]) -> list[Any]:
    out: list[Any] = []
    for item in group:
        if isinstance(item, (list, tuple)):
            out.extend(item)
        else:
            out.append(item)
    return out


def _group_key(group: Sequence[Any]) -> tuple[Any, ...]:
    return tuple(getattr(s, "index", None) for s in _flat(group))


def _load_miles_tokenizer(args: Any) -> Any:
    from miles.utils.processing_utils import load_tokenizer  # cached by Miles

    return load_tokenizer(args.hf_checkpoint, trust_remote_code=True)


def record_trained_groups(args: Any, data: Sequence[Sequence[Any]]) -> None:
    """``--rollout-sample-filter-path`` hook: remember the kept groups.

    Shared by rl-algo-grpo-knobs (sample filters) and the
    reconfiguration ledger. Spec-selected sample filters run first
    (``yeto.rl.algos.sample_filters``: overlong filter sets
    ``remove_sample=True`` on truncated samples; default config: untouched).
    Filtered samples are the ledger's terminal ``filtered``. Over-sampling
    leaves no reusable remainder: Miles does not return surplus kept groups
    to its buffer (``sglang_rollout.py:505-510``); only samples aborted under
    ``--partial-rollout`` go back.
    """
    with one_sink_view():
        _record_trained_groups(args, data)


def _record_trained_groups(args: Any, data: Sequence[Sequence[Any]]) -> None:
    import time

    from yeto.rl.algos.sample_filters import apply_sample_filters
    from yeto.rl.harness.reasoning_loss_mask import apply_from_args as apply_reasoning_loss_policy

    marks = [("start", time.monotonic())]
    apply_sample_filters(args, data)
    marks.append(("sample_filters", time.monotonic()))
    # Side effect beyond filtering: with --codex-exclude-reasoning-from-loss
    # this sets loss_mask 1 -> 0 on generated reasoning tokens of the kept samples
    # (before Miles converts them to train data). Default: returns at once, no sample touched.
    apply_reasoning_loss_policy(args, data, tokenizer_loader=_load_miles_tokenizer)
    marks.append(("reasoning_mask", time.monotonic()))
    # A stop token forced by the engine's grammar mask (SGLang returns
    # logprob exactly 0.0 under the masked distribution) is not a model choice:
    # loss_mask 1 -> 0 before Miles converts the samples to train data.
    from yeto.rl.harness.placeholder_logprob_mask import apply_to_groups as mask_placeholder_logprobs

    set_proc_state(args, _PLACEHOLDER_ATTR,
                   mask_placeholder_logprobs(data, tokenizer_loader=_load_miles_tokenizer, args=args))
    marks.append(("placeholder_mask", time.monotonic()))
    # CompactionRL: the masks above may drop optimised tokens; the per-segment
    # counts (tokens_after, gae_length) must follow the final masks.
    from yeto.rl.compaction import refresh_segment_counts

    refresh_segment_counts([s for group in data for s in _flat(group)])
    refresh_compaction_counts([s for group in data for s in _flat(group)])
    marks.append(("segment_counts", time.monotonic()))
    set_proc_state(args, _TRAINED_ATTR, {_group_key(group) for group in data})
    # The dispenser learns which of its rows entered this training batch
    from .task_dispense import on_trained as dispense_on_trained

    dispense_on_trained(data)
    marks.append(("dispense", time.monotonic()))
    # Full-parameter islands: bind the exact accepted batch, after the
    # final loss masks, for the role streams to read at the round boundary.
    from .full_parameter.evidence import evidence_enabled, persist_published_round_evidence

    if evidence_enabled(args):
        persist_published_round_evidence(
            args, data, current_policy_token(), published_policies(),
            rollout_id=current_rollout_round(),
        )
    if getattr(args, "fully_async", False):
        # Miles' fully_async drains finished groups and runs no
        # all-samples hook; the trained groups are the round report, with the
        # prompt ledger's counts (groups drawn, stale groups dropped).
        from .fully_async_prompts import current as current_prompt_ledger

        ledger = current_prompt_ledger()
        if ledger is None:
            raise RuntimeError("fully_async round without the yeto prompt ledger")
        ledger.mark_trained(data)
        counts = ledger.take_round_counts()
        marks.append(("ledger", time.monotonic()))
        extract_rollout_metadata(args, data, round_counts=counts)
        marks.append(("round_metadata", time.monotonic()))
    # Where the hook's time goes (it runs on the rollout's critical path)
    detail = " ".join(f"{k}={v:.3f}" for k, v in sorted(_HOOK_TIMES.items()))
    _HOOK_TIMES.clear()
    print(f"[rl] sample filter hook: total={marks[-1][1] - marks[0][1]:.3f}s "
          + " ".join(f"{name}={t - prev:.3f}" for (_, prev), (name, t) in zip(marks, marks[1:]))
          + (f" [{detail}]" if detail else ""), flush=True)


def refresh_compaction_counts(samples: Sequence[Any]) -> int:
    """``refresh_segment_counts`` for async GRPO's segment samples: the trial's
    ``metadata.compaction`` (``segment_tokens``, ``tokens_after`` = N_{>s}) counts the
    tokens the final loss masks train. Only that nested dict is replaced (a new one; the
    decoded payload keeps its own); the top-level CompactionRL keys are never written
    (Miles reads ``metadata.tokens_after`` as the PPO cross-segment layout). Returns the
    segment samples whose counts changed (0 without any)."""
    trials: dict[Any, list[Any]] = {}
    for row, sample in enumerate(samples):
        meta = compaction_meta(sample)
        if meta is None or not isinstance(meta.get("segment_index"), int):
            continue
        key = (getattr(sample, "group_index", None), meta.get("trajectory_id"), trial_key(sample, row))
        trials.setdefault(key, []).append(sample)
    changed = 0
    for segments in trials.values():
        segments.sort(key=lambda s: s.metadata[COMPACTION_KEY]["segment_index"])
        tokens = [sum(1 for m in (getattr(s, "loss_mask", None) or ()) if m) for s in segments]
        for k, sample in enumerate(segments):
            meta = sample.metadata[COMPACTION_KEY]
            new = {"segment_tokens": tokens[k], "tokens_after": sum(tokens[k + 1:])}
            if any(meta.get(name) != value for name, value in new.items()):
                changed += 1
                sample.metadata[COMPACTION_KEY] = {**meta, **new}
    return changed


def _reward(args: Any, sample: Any) -> float:
    getter = getattr(sample, "get_reward_value", None)
    value = getter(args) if callable(getter) else getattr(sample, "reward", None)
    try:
        value = float(value)
    except (TypeError, ValueError):
        return math.nan
    return value


def _versions(sample: Any) -> set[str]:
    versions: set[str] = set()
    for call in getattr(sample, "weight_versions", None) or ():
        for span in getattr(call, "spans", None) or ():
            versions.add(str(span.version))
    if not versions:
        meta = getattr(sample, "metadata", None) or {}
        legacy = meta.get("weight_version")
        if legacy is not None:
            versions.add(str(legacy))
    return versions


def _status(sample: Any) -> str:
    status = getattr(sample, "status", None)
    return str(getattr(status, "value", status) or "")


from yeto.rl.adapters.miles import carry_over as _carry  # noqa: E402
from yeto.rl.engine.buffer_payload import COMPACTION_KEY, compaction_meta, trial_key, trial_rows  # noqa: E402
from yeto.rl.engine.policy_age import token_version  # noqa: E402
from yeto.rl.engine.policy_versions import (  # noqa: E402
    PublishedPolicies,
    engine_version_matches,
    engine_version_number,
)


def group_record(args: Any, group: Sequence[Any]) -> dict[str, Any]:
    samples = _flat(group)
    indices = [getattr(s, "index", None) for s in samples]
    group_index = getattr(samples[0], "group_index", None) if samples else None
    if group_index is None:
        # the 3.6 ledger keys groups on Miles' monotonic sample_group_index;
        # a sample index is not a group identity (fail closed)
        raise RuntimeError(
            f"rollout group without group_index (sample indices {indices}); "
            "the yeto ledger needs Miles' data-source group_index"
        )
    versions: set[str] = set()
    for s in samples:
        versions |= _versions(s)
    if len(versions) == 1:
        token = next(iter(versions))
    elif not versions:
        token = ""
    else:  # mixed policies inside one group can never match one snapshot
        token = "mixed:" + "|".join(sorted(versions))
    carry = {}
    if versions and _carry.max_policy_age(args) > 0:
        # agentic-rollout-utilization 4.1: under a limit > 0 a carried-over group
        # spans versions; its token names the OLDEST one (the driver checks it
        # is a published version within the window) and its version segments
        # are listed. Unparsable tokens keep "mixed:" (refused, fail closed).
        numbered = {v: engine_version_number(v) for v in versions}
        if None not in numbered.values():
            token = min(versions, key=lambda v: numbered[v])
            # a group with no per-token versions (a sample-buffer group from an engine
            # sampler: one generating version per sample) names that version itself,
            # so the trainer's token check defers to the driver's age window like
            # for a carried-over group
            carry = _carry.group_versions_record(group) or {
                "policy_versions": sorted({int(numbered[v]) for v in versions})}
    rewards = [_reward(args, s) for s in samples]
    if any(compaction_meta(s) is not None for s in samples):
        # compacted trials: one reward per trial (its segments share it), as Miles centers
        rewards = [rewards[trial[0]] for trial in trial_rows(samples)]
    finite = [r for r in rewards if math.isfinite(r)]
    return {
        "group_id": f"g{group_index}",
        "sample_ids": [f"s{i}" for i in indices],
        "policy_token": token,
        "reward_mean": statistics.fmean(finite) if finite else math.nan,
        "reward_std": statistics.pstdev(finite) if finite else math.nan,
        "token_count": int(
            sum(int(getattr(s, "effective_response_length", None) or getattr(s, "response_length", 0) or 0) for s in samples)
        ),
        "aborted": any(_status(s) == "aborted" for s in samples),
        "_key": list(_group_key(group)),
        **carry,
    }


def _quantile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolated quantile (numpy default); None when empty."""
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo = math.floor(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def _advantage(sample: Any) -> float | None:
    for name in ("advantage", "advantages"):
        value = getattr(sample, name, None)
        if value is None:
            value = (getattr(sample, "metadata", None) or {}).get(name)
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            value = statistics.fmean(value) if value else None
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        return value if math.isfinite(value) else None
    return None


def batch_summary(args: Any, samples: Sequence[Any]) -> dict[str, float | None]:
    """fleet-dashboard 1.3: summary of the trained samples of one rollout.

    Advantages are computed train-side by Miles; ``adv_*`` is filled only when
    the samples carry an ``advantage`` value (else None, never inferred).
    """
    lengths = [
        float(getattr(s, "effective_response_length", None) or getattr(s, "response_length", 0) or 0)
        for s in samples
    ]
    # resp_len_* count the loss-mask tokens (what the model generated); a multi-turn
    # sample's response_length also holds the tool / env tokens between its turns.
    full = [float(getattr(s, "response_length", 0) or 0) for s in samples]
    rewards = [r for r in (_reward(args, s) for s in samples) if math.isfinite(r)]
    advs = [a for a in (_advantage(s) for s in samples) if a is not None]
    n = len(samples)
    return {
        "adv_mean": statistics.fmean(advs) if advs else None,
        "adv_std": statistics.pstdev(advs) if advs else None,
        "resp_len_mean": statistics.fmean(lengths) if lengths else None,
        "resp_full_len_mean": statistics.fmean(full) if full else None,
        "resp_len_p95": _quantile(lengths, 0.95),
        "truncated_frac": sum(_status(s) == "truncated" for s in samples) / n if n else None,
        "reward_p10": _quantile(rewards, 0.10),
        "reward_p50": _quantile(rewards, 0.50),
        "reward_p90": _quantile(rewards, 0.90),
    }


def _bucket_of(sample: Any) -> str:
    meta = getattr(sample, "metadata", None) or {}
    value = meta.get("difficulty") if isinstance(meta, dict) else None
    return str(value) if value not in (None, "") else "unknown"


def batch_summary_by_bucket(args: Any, samples: Sequence[Any]) -> dict[str, dict[str, float | int | None]]:
    """rl-eval-difficulty-buckets 4.1: trained samples grouped by their row's
    ``metadata.difficulty`` (missing = ``unknown``): count, reward mean, success
    rate (reward > 0), truncated fraction, mean response length. Scalars only."""
    groups: dict[str, list[Any]] = {}
    for s in samples:
        groups.setdefault(_bucket_of(s), []).append(s)
    out: dict[str, dict[str, float | int | None]] = {}
    for bucket in sorted(groups):
        rows = groups[bucket]
        rewards = [r for r in (_reward(args, s) for s in rows) if math.isfinite(r)]
        lengths = [float(getattr(s, "effective_response_length", None) or getattr(s, "response_length", 0) or 0)
                   for s in rows]
        n = len(rows)
        out[bucket] = {
            "n": n,
            "reward_mean": statistics.fmean(rewards) if rewards else None,
            "success_rate": sum(r > 0 for r in rewards) / len(rewards) if rewards else None,
            "truncated_frac": sum(_status(s) == "truncated" for s in rows) / n,
            "resp_len_mean": statistics.fmean(lengths) if lengths else None,
        }
    return out


BATCH_SUMMARY_ENV = "YETO_RL_BATCH_SUMMARY"


# Set by the sample-buffer reader (buffer_rollout_miles): its trained batch has no
# rollout-side summary otherwise, and the dashboard's per-round reward distribution,
# response length and truncation read it. Observation only.
BUFFER_READER_ATTR = "_yeto_buffer_reader_round"


def buffer_summary_enabled(args: Any) -> bool:
    return batch_summary_enabled(args) or bool(proc_state(args, BUFFER_READER_ATTR))


def batch_summary_enabled(args: Any) -> bool:
    """On with ``--rl-observe-timeline`` (``args.yeto_rl_observe_timeline``),
    ``--rl-batch-summary`` (``args.yeto_rl_batch_summary``, which the launcher
    sends to full-parameter islands with asynchronous rounds, ``--rl-round-summary``) or
    ``YETO_RL_BATCH_SUMMARY=1``; otherwise the metadata key set is unchanged."""
    return (bool(ext_attr(args, "rl_observe_timeline", False))
            or bool(ext_attr(args, "rl_batch_summary", False))
            or os.environ.get(BATCH_SUMMARY_ENV) == "1")


def build_metadata(
    args: Any, all_samples: Iterable[Sequence[Any]], sink: str | None = None, *,
    defer_estimate: bool = False,
) -> dict[str, Any]:
    trained = proc_state(args, _TRAINED_ATTR)
    if trained is None:
        raise RuntimeError(
            "rollout metadata hook ran without record_trained_groups; "
            "--rollout-sample-filter-path must be the yeto recorder"
        )
    from yeto.rl.algos.sample_filters import group_filtered_samples, metadata_fields

    extra = metadata_fields(args)
    sample_filter_counts = extra.get("filtered_samples")
    all_samples = list(all_samples)  # iterated twice (groups, then harness counters)
    tool_wait = 0.0
    rollout_id = None
    groups, filtered, aborted = [], 0, 0
    trained_samples: list[Any] = []
    for group in all_samples:
        samples = _flat(group)
        if not samples:
            continue
        if rollout_id is None:
            rollout_id = _timed("round_id", current_round_id, samples, sink)
        record = _timed("group_record", group_record, args, group)
        tool_wait += sum(float(getattr(x, "non_generation_time", 0.0) or 0.0) for x in samples)
        aborted += int(record.pop("aborted"))
        key = tuple(record.pop("_key"))
        if key in trained:
            if sample_filter_counts:
                # terminal ledger state ``filtered`` (alignment A2/F5)
                record["filtered_samples"] = group_filtered_samples(group)
            groups.append(record)
            trained_samples.extend(samples)
        else:
            filtered += 1
    if len(groups) != len(trained):
        raise RuntimeError(
            f"trained groups ({len(trained)}) not all present in all_samples ({len(groups)} matched)"
        )
    groups.sort(key=lambda g: g["group_id"])
    payload = {
        "schema": METADATA_SCHEMA,
        "rollout_id": rollout_id,
        "groups": groups,
        "completed": len(groups),
        "filtered": filtered,
        "aborted": aborted,
        "trained_sample_indices": sorted(
            int(i[1:]) for g in groups for i in g["sample_ids"] if i[1:].lstrip("-").isdigit()
        ),
        **extra,
    }
    placeholder = int(proc_state(args, _PLACEHOLDER_ATTR) or 0)
    if placeholder:  # absent when 0 (old key set kept)
        from yeto.rl.harness.placeholder_logprob_mask import COUNT_KEY as _PLACEHOLDER_KEY

        payload[_PLACEHOLDER_KEY] = placeholder
    limit = _carry.max_policy_age(args)
    if limit > 0:
        # agentic-rollout-utilization 4.1: carry-over accounting (limit > 0 only;
        # the default key set is unchanged).
        payload.update(_timed("carry_over", carry_over_fields, args, trained_samples, sink,
                              defer_estimate_for=rollout_id if defer_estimate and rollout_id is not None
                              else None))
        # 5.1/5.3: agentic suspension between turns (absent when not in use)
        payload.update(_carry.suspend_fields(args, all_samples))
    if tool_wait > 0:
        # 1.7: time trajectories spent outside generation (tool calls), summed
        # over every generated sample (Miles Sample.non_generation_time).
        # Absent when no sample reported any: the default key set is unchanged.
        payload["tool_wait_seconds"] = tool_wait
    if trained_samples and buffer_summary_enabled(args):
        payload["batch_summary"] = batch_summary(args, trained_samples)
        if any(_bucket_of(s) != "unknown" for s in trained_samples):
            # 4.1: only when rows carry a difficulty (old key set kept otherwise)
            payload["batch_summary_by_bucket"] = batch_summary_by_bucket(args, trained_samples)
    if trained_samples and batch_summary_enabled(args):
        # rl-fn-codex-rollout 1.0 (observe only): one record per trained sample
        # (task_id / trajectory_id / reward / signed success) so the tape can
        # tell *which* task scored (``rl_trajectory_reward``). Absent on the
        # default path (old key set kept).
        payload[TRAJECTORY_REWARDS_KEY] = trajectory_reward_records(
            args, all_samples, trained, limit=trajectory_records_limit(args))
        rows = round_data_rows(trained_samples)
        if rows is not None:  # only on an island that reads a row slot
            payload[ROUND_DATA_ROWS_KEY] = rows
    harness = harness_counters(all_samples)
    if harness:  # IR-3/IR-4: absent when no sample reported any (old key set kept)
        payload.update(harness)
    calls = call_accounting(all_samples)
    if calls is not None:  # records_generate trials only: absent otherwise (old key set kept)
        payload[CALL_ACCOUNTING_PAYLOAD_KEY] = calls
    if trained_samples:
        # context compaction: the trained batch's segment / trial metrics (after the
        # segment counts were refreshed by record_trained_groups); absent when no
        # trained sample carries metadata.compaction (old key set kept)
        from yeto.rl.engine.timeline import COMPACTION_KEY as STATS_KEY, compaction_stats

        stats = _timed("compaction", compaction_stats, trained_samples)
        if stats is not None:
            payload[STATS_KEY] = stats
    if harness.get(TITO_SESSION_MISMATCH_KEY) and batch_summary_enabled(args):
        # Observe only: the per-record mismatches, truncated and capped,
        # so the driver can tape them as ``rl_harness_mismatch``. Absent on the
        # default path and when there is nothing to report (old key set kept).
        records = harness_mismatch_records(
            all_samples, limit=mismatch_records_limit(args), text_limit=mismatch_text_limit(args))
        if records:
            payload[TITO_SESSION_MISMATCH_RECORDS_KEY] = records
    return payload


# carry-over field: why the cross-version IS estimate did not run (absent when it ran)
CROSS_VERSION_ESTIMATE_SKIPPED = "cross_version_estimate_skipped"


def carry_over_fields(args: Any, trained_samples: Sequence[Any],
                      sink: str | None = None, scorer: Any = None, *,
                      defer_estimate_for: int | None = None) -> dict[str, Any]:
    """4.1 rollout-metadata fields under a limit > 0: what the buffer filter carried
    in / discarded this round, the trained cross-version tokens and the estimated
    cross-version IS truncated fraction (:mod:`.carry_over`).

    ``defer_estimate_for`` (a rollout id): the estimate (one prefill of every
    cross-version sample, about 1 s on A10G) runs in a background thread and goes
    to the sink as a :data:`LATE_META_SCHEMA` record; the fields here then say
    ``cross_version_estimate: "deferred"``. Its only reader, the policy-age
    governor, runs after the train step."""
    token = current_policy_token(sink)
    version = token_version(token) if token else None
    fields: dict[str, Any] = {"max_policy_age": _carry.max_policy_age(args)}
    fields.update(_carry.take_carry_stats(args, version))
    if version is None:
        return fields
    crossed, total = _carry.cross_version_tokens(trained_samples, version)
    fields["cross_version_tokens"] = crossed
    fields["trained_response_tokens"] = total
    if crossed:
        if scorer is None:
            skipped = _carry.router_scoring_unavailable(args)
            if skipped is not None:
                # no endpoint to score against: say why once, score nothing
                fields[CROSS_VERSION_ESTIMATE_SKIPPED] = skipped
                return fields
        scorer = scorer if scorer is not None else _carry.router_prefill_scorer(args)
        if defer_estimate_for is None:
            fields.update(_carry.estimate_cross_version_truncation(args, trained_samples, version, scorer))
        else:
            _estimate_in_background(args, list(trained_samples), version, scorer, sink,
                                    rollout_id=int(defer_estimate_for))
            fields["cross_version_estimate"] = "deferred"
    return fields


def _estimate_in_background(args: Any, samples: list[Any], version: int, scorer: Any,
                            sink: str | None, *, rollout_id: int) -> None:
    import threading

    def run() -> None:
        try:
            late = _carry.estimate_cross_version_truncation(args, samples, version, scorer)
        except Exception as exc:  # noqa: BLE001 - an estimate: unknown, never guessed
            late = {"cross_version_truncated_fraction": None,
                    "cross_version_estimate_error": f"{type(exc).__name__}: {str(exc)[:200]}"}
        put_to_sink({"schema": LATE_META_SCHEMA, "rollout_id": rollout_id, **late}, sink)

    threading.Thread(target=run, name=f"yeto-xv-estimate-{rollout_id}", daemon=True).start()


# IR-3/IR-4 sample-metadata keys written by agentic generate code (codex-harness
# codex_openenv_generate): summed per rollout into the metadata payload.
# Neutral names and values live in the core port (decoupling 4.11); re-exported.
from yeto.rl.engine.rollout_meta import (  # noqa: E402
    EXPECTED_POLICY_VERSION_KEY,
    POLICY_AGE_VIOLATION_KEY,
    TITO_CHAIN_BREAKS_KEY,
    TITO_SESSION_MISMATCH_KEY,
    counter_value,
)


def expected_policy_version(sample: Any = None, sink: str | None = None) -> str | None:
    """Rollout side (IR-3): the driver's target policy token for this rollout.

    The prompt sample's metadata ``expected_policy_version`` wins when the
    data source carries it; otherwise the token the driver published through
    the metadata sink (``MilesRolloutPool.generate`` -> ``set_policy_token``).
    None = the driver did not publish one (agentic generate must refuse).
    """
    meta = getattr(sample, "metadata", None) if sample is not None else None
    if isinstance(meta, dict) and meta.get(EXPECTED_POLICY_VERSION_KEY):
        return str(meta[EXPECTED_POLICY_VERSION_KEY])
    return current_policy_token(sink)


TITO_SESSION_MISMATCH_RECORDS_KEY = "tito_session_mismatch_records"
MISMATCH_RECORDS_MAX_ENV = "YETO_RL_MISMATCH_TAPE_MAX"
MISMATCH_TEXT_MAX_ENV = "YETO_RL_MISMATCH_TEXT_MAX"


def _limit_from(args: Any, attr: str, env: str, default: int) -> int:
    value = ext_attr(args, attr, None)
    if value is None:
        value = os.environ.get(env)
    try:
        return max(0, int(value)) if value not in (None, "") else default
    except (TypeError, ValueError):
        return default


def mismatch_records_limit(args: Any = None) -> int:
    """Per-round cap on taped mismatch records (``args.yeto_rl_mismatch_tape_max``
    or ``YETO_RL_MISMATCH_TAPE_MAX``; default HARNESS_MISMATCH_MAX_PER_ROUND)."""
    from yeto.rl.engine.timeline import HARNESS_MISMATCH_MAX_PER_ROUND

    return _limit_from(args, "yeto_rl_mismatch_tape_max", MISMATCH_RECORDS_MAX_ENV,
                       HARNESS_MISMATCH_MAX_PER_ROUND)


def mismatch_text_limit(args: Any = None) -> int:
    """Per-field text cap (``args.yeto_rl_mismatch_text_max`` or
    ``YETO_RL_MISMATCH_TEXT_MAX``; default HARNESS_MISMATCH_TEXT_MAX)."""
    from yeto.rl.engine.timeline import HARNESS_MISMATCH_TEXT_MAX

    return _limit_from(args, "yeto_rl_mismatch_text_max", MISMATCH_TEXT_MAX_ENV,
                       HARNESS_MISMATCH_TEXT_MAX)


def _clip(value: Any, limit: int) -> tuple[str, bool]:
    text = "" if value is None else str(value)
    return (text[:limit], True) if len(text) > limit else (text, False)


def _int_or(value: Any, default: int) -> int:
    try:
        return default if value is None or isinstance(value, bool) else int(value)
    except (TypeError, ValueError):
        return default


def harness_mismatch_records(
    all_samples: Iterable[Sequence[Any]], *, limit: int, text_limit: int,
) -> list[dict[str, Any]]:
    """The per-record ``tito_session_mismatch`` dicts of every sample
    (upstream ``Mismatch.to_dict``: type/segment_index/expected_text/actual_text/
    detail), flattened in sample order, texts cut to ``text_limit`` chars and at
    most ``limit`` records. Int / bool / dict values of the key (harness bridge
    counters) carry no records and are skipped."""
    out: list[dict[str, Any]] = []
    if limit <= 0:
        return out
    for group in all_samples:
        for s in _flat(group):
            meta = getattr(s, "metadata", None)
            if not isinstance(meta, dict):
                continue
            value = meta.get(TITO_SESSION_MISMATCH_KEY)
            if not isinstance(value, (list, tuple)):
                continue
            for i, rec in enumerate(value):
                if len(out) >= limit:
                    return out
                if not isinstance(rec, dict):
                    rec = {"detail": repr(rec)}
                expected, cut_e = _clip(rec.get("expected_text"), text_limit)
                actual, cut_a = _clip(rec.get("actual_text"), text_limit)
                detail, cut_d = _clip(rec.get("detail"), text_limit)
                kind = rec.get("type", rec.get("kind"))
                kind = getattr(kind, "value", kind)
                out.append({
                    "sample_index": _int_or(getattr(s, "index", None), -1),
                    "group_index": _int_or(getattr(s, "group_index", None), -1),
                    "record_index": i,
                    "kind": "" if kind is None else str(kind),
                    "segment_index": _int_or(rec.get("segment_index"), -1),
                    "expected_text": expected,
                    "actual_text": actual,
                    "detail": detail,
                    "truncated": bool(cut_e or cut_a or cut_d),
                })
    return out


TRAJECTORY_REWARDS_KEY = "trajectory_rewards"
TRAJECTORY_RECORDS_ENV = "YETO_RL_TRAJECTORY_TAPE_MAX"
TRAJECTORY_RECORDS_DEFAULT = 256


def trajectory_records_limit(args: Any = None) -> int:
    return _limit_from(args, "yeto_rl_trajectory_tape_max", TRAJECTORY_RECORDS_ENV, TRAJECTORY_RECORDS_DEFAULT)


def trajectory_reward_records(
    args: Any, all_samples: Iterable[Sequence[Any]], trained: Any = None, *, limit: int,
) -> list[dict[str, Any]]:
    """rl-fn-codex-rollout 1.0 (observe only): per-sample reward records of the
    trained groups (every group when ``trained`` is None): Miles sample/group
    index, ``metadata["task_id"]`` (Terminal-Bench task), ``metadata["trajectory_id"]``
    (or ``sample.rollout_id``: siblings of one trajectory share a reward, R-D5a),
    the reward the trainer sees, the signed ``metadata["success"]`` bit (None =
    no verdict) and the aborted flag; at most ``limit`` records in sample order."""
    out: list[dict[str, Any]] = []
    if limit <= 0:
        return out
    carry_round = current_round_id((), None) if _carry.max_policy_age(args) > 0 else None
    for group in all_samples:
        samples = _flat(group)
        if not samples or (trained is not None and _group_key(group) not in trained):
            continue
        for s in samples:
            if len(out) >= limit:
                return out
            meta = _metadata(s)
            reward = _reward(args, s)
            success = meta.get("success")
            trajectory = meta.get("trajectory_id")
            if trajectory is None:
                trajectory = getattr(s, "rollout_id", None)
            out.append({
                "sample_index": _int_or(getattr(s, "index", None), -1),
                "group_index": _int_or(getattr(s, "group_index", None), -1),
                "task_id": "" if meta.get("task_id") is None else str(meta.get("task_id")),
                "trajectory_id": "" if trajectory is None else str(trajectory),
                "reward": float(reward) if math.isfinite(reward) else None,
                "success": success if isinstance(success, bool) else None,
                "aborted": _status(s) == "aborted",
                **_data_row(meta),
                **trajectory_diagnostics(meta),
                **(_carry.trajectory_fields(s, carry_round)
                   if _carry.max_policy_age(args) > 0 else {}),
            })
    return out


ROUND_DATA_ROWS_KEY = "round_data_rows"


def round_data_rows(trained_samples: Iterable[Any]) -> dict[str, Any] | None:
    """Task assignment: ``{"samples": n, "rows": data_split.row_runs(...)}``
    of every trained sample that carries its --data row
    (``metadata[DATA_ROW_KEY]``), however many there are (the reward records
    stop at a limit); None when none does (no row slot)."""
    from yeto.rl.engine.data_split import row_runs

    rows = [row["data_row"] for row in (_data_row(_metadata(s)) for s in trained_samples) if row]
    if not rows:
        return None
    return {"samples": len(rows), "rows": row_runs(rows)}


def _metadata(sample: Any) -> dict[str, Any]:
    meta = getattr(sample, "metadata", None)
    return meta if isinstance(meta, dict) else {}


_DIAGNOSTIC_COUNTERS = ("turns", "terminal_calls", "submit_calls", "parse_failures",
                        "max_seq_len_hit", "timed_out")


def _data_row(meta: dict[str, Any]) -> dict[str, int]:
    """Task assignment: ``{"data_row": n}`` when the island reads a row slot
    (the row's number in the unsplit data); {} otherwise."""
    from yeto.rl.engine.data_split import DATA_ROW_KEY

    row = meta.get(DATA_ROW_KEY)
    return {"data_row": row} if isinstance(row, int) and not isinstance(row, bool) else {}


def trajectory_diagnostics(meta: dict[str, Any]) -> dict[str, Any]:
    """Codex exit status, agent counters and the signed
    ``testsh_rc`` from the harness metadata; only the keys that are present."""
    out: dict[str, Any] = {}
    status = meta.get("exit_status")
    if isinstance(status, str) and status:
        out["exit_status"] = status[:64]
    metrics = meta.get("agent_metrics")
    if isinstance(metrics, dict):
        for key in _DIAGNOSTIC_COUNTERS:
            value = metrics.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                out[key] = value
        reason = metrics.get("end_reason")
        if isinstance(reason, str) and reason:
            out["end_reason"] = reason[:160]
        etime = metrics.get("evaluate_time")  # seconds spent grading
        if isinstance(etime, (int, float)) and not isinstance(etime, bool) and etime >= 0:
            out["evaluate_time"] = round(float(etime), 3)
        kind = metrics.get("end_kind")
        if isinstance(kind, str) and kind:
            out["end_kind"] = kind[:32]
        for key in ("turn_completion_tokens", "turn_context_tokens", "turn_tool_output_bytes"):
            values = metrics.get(key)
            if isinstance(values, list):
                out[key] = [v if isinstance(v, int) and not isinstance(v, bool) else None
                            for v in values[:256]]
        last = metrics.get("last_completion")
        if isinstance(last, dict):
            for key, limit in (("finish_reason", 16), ("tool_names", 96), ("content_head", 200), ("reasoning_tail", 200)):
                if isinstance(last.get(key), str):
                    out[f"last_{key}"] = last[key][:limit]
            for key in ("content_chars", "reasoning_chars", "tool_calls"):
                value = last.get(key)
                if isinstance(value, int) and not isinstance(value, bool):
                    out[f"last_{key}"] = value
            tokens = last.get("completion_tokens")
            if tokens is None or (isinstance(tokens, int) and not isinstance(tokens, bool)):
                out["last_completion_tokens"] = tokens
    from yeto.rl.engine.trajectory_timing import timing_fields

    out.update(timing_fields(meta))  # agentic-rollout-utilization 1.3
    log = meta.get("verifier_log")
    if isinstance(log, str):
        out["verifier_log"] = log[-2000:]
    outcome = meta.get("tbench_trusted_outcome")
    if isinstance(outcome, dict) and "testsh_rc" in outcome:
        rc = outcome.get("testsh_rc")
        out["testsh_rc"] = rc if isinstance(rc, int) and not isinstance(rc, bool) else None
    return out


def harness_counters(all_samples: Iterable[Sequence[Any]]) -> dict[str, Any]:
    """Sum the IR-3/IR-4 per-sample counters; only keys with a non-zero total."""
    age = mismatch = 0
    breaks: dict[str, int] = {}
    for group in all_samples:
        for s in _flat(group):
            meta = getattr(s, "metadata", None)
            if not isinstance(meta, dict):
                continue
            age += counter_value(meta.get(POLICY_AGE_VIOLATION_KEY))
            mismatch += counter_value(meta.get(TITO_SESSION_MISMATCH_KEY))
            for reason, n in (meta.get(TITO_CHAIN_BREAKS_KEY) or {}).items():
                breaks[str(reason)] = breaks.get(str(reason), 0) + int(n or 0)
    out: dict[str, Any] = {}
    if age:
        out[POLICY_AGE_VIOLATION_KEY] = age
    if mismatch:
        out[TITO_SESSION_MISMATCH_KEY] = mismatch
    if breaks:
        out[TITO_CHAIN_BREAKS_KEY] = breaks
    return out


# The round's gateway call accounting (call_accounting), taped as ``rl_round_trained.agentic``
CALL_ACCOUNTING_PAYLOAD_KEY = "agentic"


def call_accounting(all_samples: Iterable[Sequence[Any]]) -> dict[str, Any] | None:
    """The gateway call accounting of the round's trials: the per-sample records of
    ``records_generate`` (``metadata["gateway_calls"]``) summed over every generated
    sample, kept, filtered or ABORTED, as the engine sampler's round event counts every
    trial it settled (``timeline.CallTally`` fields, the same keys). None when no
    sample carries one."""
    from yeto.rl.engine.timeline import CALL_ACCOUNTING_KEY, CallTally

    tally, seen = CallTally(), False
    for group in all_samples:
        for s in _flat(group):
            record = _metadata(s).get(CALL_ACCOUNTING_KEY)
            if isinstance(record, Mapping):
                tally.add_fields(record)
                seen = True
    return tally.fields() if seen else None


# --------------------------------------------------------------------------
# Sinks
# --------------------------------------------------------------------------


def _jsonable(payload: dict[str, Any]) -> str:
    def fix(value):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, dict):
            return {k: fix(v) for k, v in value.items()}
        if isinstance(value, list):
            return [fix(v) for v in value]
        return value

    return json.dumps(fix(payload), sort_keys=True, separators=(",", ":"))


def put_to_sink(payload: dict[str, Any], sink: str | None = None) -> None:
    sink = sink or os.environ.get(META_SINK_ENV) or DEFAULT_SINK
    kind, _, target = sink.partition(":")
    encoded = _jsonable(payload)
    if kind == "dir":
        directory = Path(target)
        directory.mkdir(parents=True, exist_ok=True)
        rid = payload.get("rollout_id")
        prefix = "round" if payload.get("schema") == ROUND_META_SCHEMA else "rollout"
        name = f"{prefix}-{rid if rid is not None else 'latest'}.json"
        fd, tmp = tempfile.mkstemp(dir=directory, prefix=".tmp-")
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(encoded)
        os.replace(tmp, directory / name)
        return
    if kind == "ray":
        _sink_call(target, "put", encoded)
        return
    raise ValueError(f"unknown rollout metadata sink {sink!r}")


def _sink_target(sink: str | None) -> tuple[str, str]:
    kind, _, target = (sink or os.environ.get(META_SINK_ENV) or DEFAULT_SINK).partition(":")
    if kind not in ("dir", "ray"):
        raise ValueError(f"unknown rollout metadata sink {sink!r}")
    return kind, target


# Inside one hook run (:func:`one_sink_view`) each sink value is read once and
# the sink actor is looked up once (ray.get_actor is a GCS round trip per call)
_SINK_VIEW = threading.local()


def _sink_call(target: str, actor_method: str, *call_args: Any) -> Any:
    import ray

    name = target or DEFAULT_SINK_ACTOR
    memo = getattr(_SINK_VIEW, "memo", None)
    actor = None if memo is None else memo.get(("actor", name))
    if actor is None:
        actor = ray.get_actor(name)
        if memo is not None:
            memo[("actor", name)] = actor
    return ray.get(getattr(actor, actor_method).remote(*call_args))


@contextmanager
def one_sink_view():
    """Within this block every sink value (policy token, published map, policy-age
    limit) is read at most once per (sink, value) and reused (the metadata
    hook read the limit from the sink actor once per sample, ~70 actor calls a
    round). A value another process writes while a block runs is seen from the
    next block on (before, two reads inside one hook run could see two values;
    now one run sees one view). A write from this thread inside the block drops
    that value from the view. The sink actor handle is looked up once per block.
    Nested blocks share the outer view."""
    if getattr(_SINK_VIEW, "memo", None) is not None:
        yield
        return
    _SINK_VIEW.memo = {}
    try:
        yield
    finally:
        _SINK_VIEW.memo = None


def _sink_write(sink: str | None, file_name: str, text: str, actor_method: str, value: Any) -> None:
    """Driver side: store one value (atomic file under ``dir:``, actor call under ``ray:``)."""
    kind, target = _sink_target(sink)
    memo = getattr(_SINK_VIEW, "memo", None)
    if memo is not None:
        memo.pop((kind, target, file_name), None)
    if kind == "dir":
        directory = Path(target)
        directory.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=directory, prefix=".tmp-")
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp, directory / file_name)
        return
    _sink_call(target, actor_method, value)


def _sink_read(sink: str | None, file_name: str, actor_method: str) -> Any:
    """Rollout side: the stored value (file text under ``dir:``), None when unset."""
    kind, target = _sink_target(sink)
    memo = getattr(_SINK_VIEW, "memo", None)
    key = (kind, target, file_name)
    if memo is not None and key in memo:
        return memo[key]
    if kind == "dir":
        path = Path(target) / file_name
        value = path.read_text(encoding="utf-8") if path.exists() else None
    else:
        value = _sink_call(target, actor_method)
    if memo is not None:
        memo[key] = value
    return value


def put_policy_token(token: str, sink: str | None = None) -> None:
    """Driver side: publish the token the next rollout must be sampled from."""
    _sink_write(sink, POLICY_TOKEN_FILE, token, "set_token", token)


def current_policy_token(sink: str | None = None) -> str | None:
    """Rollout side: the token stored by :func:`put_policy_token`, if any."""
    return _sink_read(sink, POLICY_TOKEN_FILE, "get_token")


ROLLOUT_ROUND_FILE = "rollout-round"


def put_rollout_round(rollout_id: int, sink: str | None = None) -> None:
    """Driver side: the round the next rollout is generated for. It equals the
    token's version, except under rollout ahead (one above: the batch trains after
    the next publication)."""
    _sink_write(sink, ROLLOUT_ROUND_FILE, str(int(rollout_id)), "set_round", int(rollout_id))


def current_rollout_round(sink: str | None = None) -> int | None:
    """Rollout side: the round stored by :func:`put_rollout_round`, if any."""
    value = _sink_read(sink, ROLLOUT_ROUND_FILE, "get_round")
    return None if value is None else int(value)


PUBLISHED_POLICIES_FILE = "published-policies.json"


def put_published_policies(policies: Mapping[str, str], sink: str | None = None) -> None:
    """Driver side: the published versions in the policy-age window
    (version -> weight hash); the rollout side names trajectory policies from it."""
    payload = json.dumps(dict(policies), sort_keys=True)
    _sink_write(sink, PUBLISHED_POLICIES_FILE, payload, "set_policies", payload)


def published_policies(sink: str | None = None) -> PublishedPolicies:
    """Rollout side: the map stored by :func:`put_published_policies` (empty if none)."""
    payload = _sink_read(sink, PUBLISHED_POLICIES_FILE, "get_policies")
    return PublishedPolicies.from_dict(json.loads(payload) if payload else None)


MAX_POLICY_AGE_FILE = "max-policy-age"


def put_max_policy_age(limit: int, sink: str | None = None) -> None:
    """Driver side (3.5 governor fallback): lower the rollout's policy-age limit."""
    _sink_write(sink, MAX_POLICY_AGE_FILE, str(int(limit)), "set_limit", int(limit))


def max_policy_age_override(sink: str | None = None) -> int | None:
    """Rollout side: the limit set by :func:`put_max_policy_age` (None = not lowered)."""
    value = _sink_read(sink, MAX_POLICY_AGE_FILE, "get_limit")
    return None if value is None else int(value)


def sink_available() -> bool:
    """Whether a metadata sink is reachable here (neutral port, decoupling 4.11).

    An explicit ``YETO_ROLLOUT_META_SINK`` counts; otherwise the default Ray
    actor sink needs an initialised Ray in this process.
    """

    if os.environ.get(META_SINK_ENV):
        return True
    try:
        import ray
    except ImportError:
        return False
    return bool(ray.is_initialized())


def group_matches_policy(group: Sequence[Any], token: str | None, size: int | None) -> bool:
    """Legacy ``_complete_group_for_policy`` over upstream sample versions."""

    samples = _flat(group)
    if not token or not samples or (size is not None and len(group) != size):
        return False
    for sample in samples:
        versions = _versions(sample)
        if _status(sample) not in _REUSABLE_STATUSES or not versions or not all(
            engine_version_matches(v, token) for v in versions
        ):
            return False
    return True


def policy_buffer_filter(args: Any, _rollout_id: Any, buffer: list, num_samples: int) -> list:
    """``--buffer-filter-path``: reuse only complete groups of the published policy.

    Groups from any other policy (or incomplete ones) are dropped from the
    buffer, exactly as legacy filtered its completed-group queue.
    """
    with one_sink_view():
        return _policy_buffer_filter(args, _rollout_id, buffer, num_samples)


def _policy_buffer_filter(args: Any, _rollout_id: Any, buffer: list, num_samples: int) -> list:
    token = current_policy_token()
    limit = _carry.max_policy_age(args)
    if limit > 0:
        # agentic-rollout-utilization 4.1: unfinished groups put back by Miles'
        # partial-rollout abort continue while within the policy-age limit.
        version = token_version(token) if token else None
        if version is None:
            raise RuntimeError(f"carry-over buffer filter without a published policy token ({token!r})")
        return _carry.carry_over_buffer_filter(args, buffer, num_samples,
                                               current_version=version, limit=limit)
    size = getattr(args, "n_samples_per_prompt", None)
    kept = [g for g in buffer if group_matches_policy(g, token, size)]
    selected, buffer[:] = kept[:num_samples], kept[num_samples:]
    return selected


_OFFSET_ATTR = "_yeto_data_source_offset"
_GROUP_INDEX_ATTR = "_yeto_data_source_group_index"


def submitted_groups(args: Any, data_source: Any) -> int | None:
    """Prompt groups drawn from the data source this rollout (over-sampling included).

    Miles ``generate_rollout`` submits ``over_sampling_batch_size`` groups at a
    time and aborts the ones still in flight once enough are accepted; those
    never reach ``all_samples``. The drawn count is the advance of the data
    source's monotonic ``sample_group_index`` since the previous rollout
    (agentic-rollout-utilization 1.1: survives an epoch wrap-around, which a
    small task set hits every round under over-sampling). Sources without it
    fall back to the ``sample_offset`` advance (a wrap-around: unknown). First
    rollout or a buffer source: unknown -> None, never guessed.
    """
    source = getattr(data_source, "__self__", data_source)
    offset = getattr(source, "sample_offset", None)
    index = getattr(source, "sample_group_index", None)
    index = index if isinstance(index, int) and not isinstance(index, bool) else None
    previous_index = proc_state(args, _GROUP_INDEX_ATTR)
    previous = proc_state(args, _OFFSET_ATTR)
    set_proc_state(args, _GROUP_INDEX_ATTR, index)
    set_proc_state(args, _OFFSET_ATTR, offset if isinstance(offset, int) else None)
    if getattr(source, "buffer", None):
        return None
    if index is not None:
        if not isinstance(previous_index, int) or index < previous_index:
            return None
        return index - previous_index
    if not isinstance(offset, int) or not isinstance(previous, int) or offset < previous:
        return None
    return offset - previous


_CURSOR_FIELDS = ("sample_offset", "epoch_id", "sample_group_index", "sample_index")


def data_cursor(data_source: Any) -> tuple[dict[str, int] | None, int | None]:
    """Data source position and reuse-buffer length (cut-audit §3).

    Read in the rollout process after the rollout drew its prompts (Miles
    ``RolloutDataSource`` attributes; ``get_buffer_length`` on the buffered
    source). Missing or non-integer fields: unknown (None), never guessed.
    """
    source = getattr(data_source, "__self__", data_source)
    if source is None:
        return None, None
    cursor = {f: getattr(source, f, None) for f in _CURSOR_FIELDS}
    known = {k: int(v) for k, v in cursor.items() if isinstance(v, int) and not isinstance(v, bool)}
    length = None
    getter = getattr(source, "get_buffer_length", None)
    try:
        if callable(getter):
            length = int(getter())
        elif isinstance(getattr(source, "buffer", None), list):
            length = len(source.buffer)
    except Exception:  # noqa: BLE001 - unknown, reported as None
        length = None
    return (known if len(known) == len(_CURSOR_FIELDS) else None), length


ELASTIC_METADATA_ENV = "YETO_RL_ELASTIC_METADATA"


def elastic_metadata_enabled(args: Any) -> bool:
    """Report data cursor/buffer length only when the ledger or round cuts are on.

    Off by default so the default metadata (and ``carried_over=None``) is
    unchanged. Set ``args.yeto_rl_elastic_metadata`` or the environment
    variable in the rollout process before it starts.
    """
    import os

    return bool(ext_attr(args, "rl_elastic_metadata", False)) or os.environ.get(
        ELASTIC_METADATA_ENV) == "1"


def extract_rollout_metadata(
    args: Any,
    all_samples: Any,
    data_source: Any = None,
    *,
    round_counts: Mapping[str, Any] | None = None,
) -> None:
    """``--rollout-all-samples-process-path`` hook (under fully_async: called by
    :func:`record_trained_groups` with the trained groups)."""

    with one_sink_view():
        _extract_rollout_metadata(args, all_samples, data_source, round_counts=round_counts)


def _extract_rollout_metadata(args: Any, all_samples: Any, data_source: Any, *,
                              round_counts: Mapping[str, Any] | None) -> None:
    try:
        payload = rollout_metadata_payload(args, all_samples, data_source, round_counts=round_counts)
        _timed("put", put_to_sink, payload)
    finally:
        # Reset per-rollout state: the bounded filter keys its memo on
        # ``yeto_rl_policy_version`` which legacy advanced per round; here the
        # rollout boundary is the reset point.
        from yeto.rl.algos.sample_filters import reset as _reset_sample_filters

        _reset_sample_filters(args)
        for attr in (_TRAINED_ATTR, _BOUNDED_FILTER_STATE_ATTR, _PLACEHOLDER_ATTR):
            pop_proc_state(args, attr)


def rollout_metadata_payload(args: Any, all_samples: Any, data_source: Any, *,
                             round_counts: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The rollout metadata record of one round (``METADATA_SCHEMA``), after
    :func:`record_trained_groups` saw the trained groups: the one writer of the
    generate path (:func:`extract_rollout_metadata`) and of the debug-rollout replay
    (:func:`report_replayed_rollout`)."""
    # fully_async (round_counts): the trainer is waiting for this batch; the
    # cross-version estimate is read only after its train step
    payload = _timed("build", build_metadata, args, all_samples,
                     defer_estimate=round_counts is not None)
    if elastic_metadata_enabled(args):
        cursor, buffer_length = data_cursor(data_source)
        if cursor is not None:
            payload["data_cursor"] = cursor
        if buffer_length is not None:
            payload["buffer_length"] = buffer_length
    submitted = _timed("submitted", submitted_groups, args, data_source)
    if round_counts is not None:
        from yeto.rl.engine.overlap import ROLLOUT_OVERLAP_MODE

        # Overlap: groups drawn this round finish in later rounds, so
        # the draws and Miles' stale drops are reported as they are
        # (stale_dropped_groups None = unknown), not balanced per round.
        payload.update(round_counts, execution_mode=ROLLOUT_OVERLAP_MODE)
    elif submitted is not None and payload.get("max_policy_age"):
        # 4.1: under partial rollout the abort does not discard; the groups
        # submitted (new + resubmitted from the buffer) and not completed
        # went back to the buffer to continue next round.
        generated = payload["completed"] + payload["filtered"]
        payload["submitted_groups"] = submitted
        payload["carried_out_groups"] = max(
            0, submitted + int(payload.get("resubmitted_groups", 0)) - generated)
        if "suspended_groups" in payload:
            # 5.1 agentic: the fork counted the groups it kept at this cut-off
            payload["carried_out_groups"] = int(payload["suspended_groups"])
    elif submitted is not None:
        generated = payload["completed"] + payload["filtered"]
        payload["submitted_groups"] = submitted
        # submitted but not completed when the batch filled: aborted in
        # flight (partial_rollout off -> their prompts are consumed, never
        # trained: terminal, A2/F5 'filtered' with reason aborted_in_flight)
        payload["aborted_in_flight_groups"] = max(0, submitted - generated)
    # agentic-rollout-utilization 1.2: the fork's abort() tally (Miles fork)
    # is exact, first rollout included; absent on
    # older images -> the offset-derived count above (tokens unknown).
    from yeto.rl.engine.rollout_cutoff import discard_stats_fields

    payload.update(discard_stats_fields(take_runtime_stats(args, "abort_discard")))
    # rl-algo-supplement 2.6: the over-sampling tally (MetricGatherer; the
    # same numbers are Miles' rollout/over_sampling/* metrics). Absent on
    # older images -> no field, unknown
    from yeto.rl.engine.ports import over_sampling_fields

    over_sampling = over_sampling_fields(take_runtime_stats(args, "over_sampling"))
    if over_sampling is not None:
        payload["over_sampling"] = over_sampling
    return payload


# --------------------------------------------------------------------------
# Debug-rollout replay (TEST ONLY: image adopt's trainer smoke)
# --------------------------------------------------------------------------

REPLAY_HOOK_ATTR = "_yeto_replay_metadata"


def replay_groups(samples: Sequence[Any]) -> list[list[Any]]:
    """The groups of a rollout dump's flat sample list (Miles saves ``list(data)``
    flattened): samples by ``group_index``, groups in first-seen order."""
    groups: dict[Any, list[Any]] = {}
    for sample in samples:
        groups.setdefault(getattr(sample, "group_index", None), []).append(sample)
    return list(groups.values())


def stamp_replay_policy(samples: Sequence[Any], token: str | None) -> int:
    """Stamp every replayed sample with the publication the driver bound this round
    to (what an engine stamps on the samples it generates): a dump's own versions,
    if any, belong to the run that recorded it. Returns the samples stamped (0
    without a token: they keep what they carry and the driver refuses the round)."""
    if not token:
        return 0
    for sample in samples:
        if isinstance(getattr(sample, "weight_versions", None), list):
            sample.weight_versions = []
        meta = getattr(sample, "metadata", None)
        if meta is None:
            sample.metadata = meta = {}
        meta["weight_version"] = token
    return len(samples)


def report_replayed_rollout(args: Any, samples: Sequence[Any], data_source: Any = None) -> None:
    """Debug-rollout replay: Miles' rollout executor reads the dump and calls no
    generate function, so neither metadata hook runs and the driver waits for a
    record that never comes (``RolloutMetadataError: no rollout metadata``, own-cluster
    rehearsal phase E). Run the generate path's own hooks over the dump's samples,
    stamped with the round's publication: the same record, from the same writer."""
    samples = list(samples)
    stamp_replay_policy(samples, current_policy_token())
    groups = replay_groups(samples)
    record_trained_groups(args, groups)
    extract_rollout_metadata(args, groups, data_source)


def install_replay_metadata(executor: Any) -> bool:
    """Runs INSIDE the rollout executor (``MilesRolloutPool._in_executor``): wrap the
    debug-rollout loader Miles' executor calls (``rollout_executor.load_debug_rollout_data``,
    a module global) so every replayed rollout reports its metadata. Idempotent."""
    from miles.ray.rollout import rollout_executor as upstream

    load = upstream.load_debug_rollout_data
    if getattr(load, REPLAY_HOOK_ATTR, False):
        return True
    source = getattr(executor, "data_source", None)

    def load_and_report(args: Any, rollout_id: int) -> Any:
        data, metadata = load(args, rollout_id=rollout_id)
        report_replayed_rollout(args, data, source)
        return data, metadata

    setattr(load_and_report, REPLAY_HOOK_ATTR, True)
    upstream.load_debug_rollout_data = load_and_report
    return True
