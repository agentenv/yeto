"""Forge V2 intra-group low-quantile joint thinking-length + turn penalty shaper.

Registration module listed in :data:`yeto.rl.algos.EXTENSION_MODULES`. It adds,
through the frozen reward-pipeline and extension registries (zero changes to
``reward_pipeline`` signatures and default-off for all runs):

* reward shaper ``joint_length_turn_penalty`` registered via
  :func:`yeto.rl.algos.reward_pipeline.register_reward_shaper`;
* mechanism ``features:joint_length_turn_penalty`` (default-off, undeclared
  until GPU smoke);
* pre-GPU parameter validation enforcing ``0 < max_penalty < min_reward_margin``
  so a penalized high-reward rollout can never flip below an unpenalized
  low-reward rollout.

For each Prompt Group (from :func:`yeto.rl.algos.reward_pipeline.reward_groups`),
the shaper merges multi-segment rollouts by :func:`rollout_segments` (summing
each segment's ``metadata["thinking_tokens"]`` and ``metadata["agent_turns"]``
so every compaction segment of a trial receives the exact same shaped reward),
computes the intra-group low-quantile baselines ``Q_think`` and ``Q_turns``, and
applies a bounded geometric-mean penalty::

    B_think = max(min_thinking_tokens, Q_think * thinking_slack_ratio)
    B_turns = max(min_turns,           Q_turns * turns_slack_ratio)
    H_think = max(max_i T_i, B_think)
    H_turns = max(max_i K_i, B_turns)
    e_think = clip((T_i - B_think) / max(H_think - B_think, 1.0), 0.0, 1.0)
    e_turns = clip((K_i - B_turns) / max(H_turns - B_turns, 1.0), 0.0, 1.0)
    penalty = max_penalty * sqrt(e_think * e_turns)

Only rollouts exceeding *both* baselines receive a non-zero penalty; single-axis
outliers (deep thinking solved in few turns, or many brief tool probes) incur 0.

Import-light: no torch/miles at import time.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from typing import Any

from yeto.rl.engine.algorithm import register_mechanism

from . import reward_pipeline as rp

logger = logging.getLogger(__name__)

SHAPER_NAME = "joint_length_turn_penalty"
MECHANISM = ("features", SHAPER_NAME)

DEFAULT_THINKING_QUANTILE = 0.25
DEFAULT_TURNS_QUANTILE = 0.25
DEFAULT_THINKING_SLACK_RATIO = 1.5
DEFAULT_TURNS_SLACK_RATIO = 1.5
DEFAULT_MIN_THINKING_TOKENS = 0
DEFAULT_MIN_TURNS = 1
DEFAULT_MIN_REWARD_MARGIN = 1.0
DEFAULT_PENALIZE_ONLY_POSITIVE = False

ALLOWED_PARAMS: frozenset[str] = frozenset({
    "max_penalty",
    "min_reward_margin",
    "thinking_quantile",
    "turns_quantile",
    "thinking_slack_ratio",
    "turns_slack_ratio",
    "min_thinking_tokens",
    "min_turns",
    "penalize_only_positive",
})


def linear_quantile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile in ``[0, 1]`` (pure Python, no numpy/torch)."""

    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    if n == 0:
        return 0.0
    if n == 1:
        return ordered[0]
    pos = float(q) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (pos - lo) * (ordered[hi] - ordered[lo])


def _finite_number(params: Mapping[str, Any], key: str, *, default: float | None = None,
                   required: bool = False) -> tuple[float | None, str | None]:
    if key not in params or params[key] is None:
        if required:
            return None, f"{SHAPER_NAME}.{key} is required"
        return default, None
    value = params[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None, f"{SHAPER_NAME}.{key} must be a number, got {value!r}"
    out = float(value)
    if not math.isfinite(out):
        return None, f"{SHAPER_NAME}.{key} must be finite, got {value!r}"
    return out, None


def _non_neg_int_param(params: Mapping[str, Any], key: str, *, default: int,
                       minimum: int) -> tuple[int | None, str | None]:
    if key not in params or params[key] is None:
        return default, None
    value = params[key]
    if isinstance(value, bool) or not isinstance(value, int):
        return None, f"{SHAPER_NAME}.{key} must be an integer, got {value!r}"
    if value < minimum:
        return None, f"{SHAPER_NAME}.{key} must be >= {minimum}, got {value!r}"
    return value, None


def _validate_joint_penalty(params: Mapping[str, Any], spec: Any) -> list[str]:
    problems: list[str] = []
    unknown = sorted(set(params) - ALLOWED_PARAMS)
    if unknown:
        problems.append(f"{SHAPER_NAME}: unknown parameters {unknown}")

    max_penalty, err = _finite_number(params, "max_penalty", required=True)
    if err:
        problems.append(err)
    elif max_penalty is not None and max_penalty <= 0.0:
        problems.append(f"{SHAPER_NAME}.max_penalty must be > 0, got {max_penalty!r}")

    margin, err = _finite_number(params, "min_reward_margin", default=DEFAULT_MIN_REWARD_MARGIN)
    if err:
        problems.append(err)
    elif margin is not None and margin <= 0.0:
        problems.append(f"{SHAPER_NAME}.min_reward_margin must be > 0, got {margin!r}")

    if (max_penalty is not None and margin is not None
            and max_penalty > 0.0 and margin > 0.0 and not max_penalty < margin):
        problems.append(
            f"{SHAPER_NAME} requires 0 < max_penalty < min_reward_margin to prevent positive/negative "
            f"ranking flips, got max_penalty={max_penalty}, min_reward_margin={margin}"
        )

    for key, default in (("thinking_quantile", DEFAULT_THINKING_QUANTILE),
                         ("turns_quantile", DEFAULT_TURNS_QUANTILE)):
        q, err = _finite_number(params, key, default=default)
        if err:
            problems.append(err)
        elif q is not None and not 0.0 < q < 1.0:
            problems.append(f"{SHAPER_NAME}.{key} must be in (0, 1), got {q!r}")

    for key, default in (("thinking_slack_ratio", DEFAULT_THINKING_SLACK_RATIO),
                         ("turns_slack_ratio", DEFAULT_TURNS_SLACK_RATIO)):
        ratio, err = _finite_number(params, key, default=default)
        if err:
            problems.append(err)
        elif ratio is not None and ratio < 1.0:
            problems.append(f"{SHAPER_NAME}.{key} must be >= 1.0, got {ratio!r}")

    for key, default, minimum in (("min_thinking_tokens", DEFAULT_MIN_THINKING_TOKENS, 0),
                                  ("min_turns", DEFAULT_MIN_TURNS, 1)):
        _, err = _non_neg_int_param(params, key, default=default, minimum=minimum)
        if err:
            problems.append(err)

    if "penalize_only_positive" in params and not isinstance(params["penalize_only_positive"], bool):
        problems.append(
            f"{SHAPER_NAME}.penalize_only_positive must be a boolean, "
            f"got {params['penalize_only_positive']!r}"
        )

    return problems


def _read_metric(sample: Any, key: str) -> tuple[int, bool]:
    """Read a non-negative integer metric from ``sample.metadata`` -> ``(value, present)``."""

    metadata = getattr(sample, "metadata", None)
    if not isinstance(metadata, Mapping) or key not in metadata or metadata[key] is None:
        return 0, False
    raw = metadata[key]
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
        return 0, False
    return max(0, int(raw)), True


def joint_penalty_values(
    thinking_totals: Sequence[int],
    turns_totals: Sequence[int],
    raw_rewards: Sequence[float],
    *,
    max_penalty: float,
    min_reward_margin: float = DEFAULT_MIN_REWARD_MARGIN,
    thinking_quantile: float = DEFAULT_THINKING_QUANTILE,
    turns_quantile: float = DEFAULT_TURNS_QUANTILE,
    thinking_slack_ratio: float = DEFAULT_THINKING_SLACK_RATIO,
    turns_slack_ratio: float = DEFAULT_TURNS_SLACK_RATIO,
    min_thinking_tokens: int = DEFAULT_MIN_THINKING_TOKENS,
    min_turns: int = DEFAULT_MIN_TURNS,
    penalize_only_positive: bool = DEFAULT_PENALIZE_ONLY_POSITIVE,
) -> list[float]:
    """Compute per-rollout non-negative penalties for one Prompt Group."""

    n = len(thinking_totals)
    if len(turns_totals) != n or len(raw_rewards) != n:
        raise ValueError("thinking_totals, turns_totals and raw_rewards must have equal length")
    if not 0.0 < max_penalty < min_reward_margin:
        raise ValueError(
            f"{SHAPER_NAME} requires 0 < max_penalty < min_reward_margin, "
            f"got max_penalty={max_penalty}, min_reward_margin={min_reward_margin}"
        )
    if n <= 1:
        return [0.0] * n

    q_think = linear_quantile(thinking_totals, thinking_quantile)
    q_turns = linear_quantile(turns_totals, turns_quantile)
    b_think = max(float(min_thinking_tokens), q_think * thinking_slack_ratio)
    b_turns = max(float(min_turns), q_turns * turns_slack_ratio)
    h_think = max(float(max(thinking_totals)), b_think)
    h_turns = max(float(max(turns_totals)), b_turns)
    denom_think = max(h_think - b_think, 1.0)
    denom_turns = max(h_turns - b_turns, 1.0)

    penalties: list[float] = []
    for thinking, turns, reward in zip(thinking_totals, turns_totals, raw_rewards, strict=True):
        if penalize_only_positive and float(reward) <= 0.0:
            penalties.append(0.0)
            continue
        e_think = min(max((float(thinking) - b_think) / denom_think, 0.0), 1.0)
        e_turns = min(max((float(turns) - b_turns) / denom_turns, 0.0), 1.0)
        penalty = max_penalty * math.sqrt(e_think * e_turns)
        penalties.append(min(max(penalty, 0.0), max_penalty))
    return penalties


def joint_length_turn_penalty(args, samples, rewards, params) -> list[float]:
    """Apply Forge V2 intra-group low-quantile joint thinking-length + turn soft penalty.

    Multi-segment rollouts (same ``rollout_key``) sum ``metadata["thinking_tokens"]``
    and ``metadata["agent_turns"]`` across all sibling segments and receive the same
    shaped reward on every segment.
    """

    if not samples:
        return []
    problems = _validate_joint_penalty(params, None)
    if problems:
        raise rp.RewardPipelineError("; ".join(problems))

    max_penalty = float(params["max_penalty"])
    min_reward_margin = float(params.get("min_reward_margin", DEFAULT_MIN_REWARD_MARGIN))
    thinking_quantile = float(params.get("thinking_quantile", DEFAULT_THINKING_QUANTILE))
    turns_quantile = float(params.get("turns_quantile", DEFAULT_TURNS_QUANTILE))
    thinking_slack_ratio = float(params.get("thinking_slack_ratio", DEFAULT_THINKING_SLACK_RATIO))
    turns_slack_ratio = float(params.get("turns_slack_ratio", DEFAULT_TURNS_SLACK_RATIO))
    min_thinking_tokens = int(params.get("min_thinking_tokens", DEFAULT_MIN_THINKING_TOKENS))
    min_turns = int(params.get("min_turns", DEFAULT_MIN_TURNS))
    penalize_only_positive = bool(params.get("penalize_only_positive", DEFAULT_PENALIZE_ONLY_POSITIVE))

    groups = rp.reward_groups(args, samples)
    shaped = [float(r) for r in rewards]
    missing_thinking = 0
    missing_turns = 0

    for rows in groups:
        segments = rp.rollout_segments(samples, rows)
        shared_raw = rp.shared_rollout_rewards(rewards, segments)
        if len(segments) <= 1:
            continue
        thinking_totals: list[int] = []
        turns_totals: list[int] = []
        for _, seg_rows in segments:
            t_sum = 0
            k_sum = 0
            for row in seg_rows:
                t_val, t_ok = _read_metric(samples[row], "thinking_tokens")
                k_val, k_ok = _read_metric(samples[row], "agent_turns")
                if not t_ok:
                    missing_thinking += 1
                if not k_ok:
                    missing_turns += 1
                t_sum += t_val
                k_sum += k_val
            thinking_totals.append(t_sum)
            turns_totals.append(k_sum)
        penalties = joint_penalty_values(
            thinking_totals,
            turns_totals,
            shared_raw,
            max_penalty=max_penalty,
            min_reward_margin=min_reward_margin,
            thinking_quantile=thinking_quantile,
            turns_quantile=turns_quantile,
            thinking_slack_ratio=thinking_slack_ratio,
            turns_slack_ratio=turns_slack_ratio,
            min_thinking_tokens=min_thinking_tokens,
            min_turns=min_turns,
            penalize_only_positive=penalize_only_positive,
        )
        for (_, seg_rows), raw_val, penalty in zip(segments, shared_raw, penalties, strict=True):
            value = float(raw_val) - penalty
            for row in seg_rows:
                shaped[row] = value

    if missing_thinking == len(samples) or missing_turns == len(samples):
        logger.warning(
            "%s: missing sample metadata across batch (missing thinking_tokens=%d/%d, "
            "agent_turns=%d/%d); penalty may be inactive",
            SHAPER_NAME, missing_thinking, len(samples), missing_turns, len(samples),
        )
    return shaped


def _uses_joint_penalty(spec) -> bool:
    return any(dict(item)["name"] == SHAPER_NAME for item in spec.advantage.reward_shapers)


rp.register_reward_shaper(SHAPER_NAME, joint_length_turn_penalty, validate=_validate_joint_penalty)
register_mechanism(*MECHANISM, _uses_joint_penalty)
