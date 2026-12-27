"""Harness verdict -> OK / POLICY_LIMIT / ABORTED (formerly part of the Codex harness).

yeto rule, kept from the Codex harness: an infrastructure failure is never a
0 reward.  Only exceptions known to be the policy's own budget become a
trainable negative; every other exception, and a missing verifier result,
is ABORTED (fail closed).  Miles' Harbor example scores those 0 instead
(``AgentError``); the yeto outer layer replaces that mapping.

Exception names are Harbor's (``trial/errors.py``, ``llms/base.py``,
``agents/installed/base.py`` at the pinned commit); a renamed class in a newer
Harbor falls through to ABORTED, which is the safe direction.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from .trust import verified_reward
from .types import AgentTrajectory, Outcome, TrialVerdict

# The policy ran out of its own budget: time, or sequence/context length.
POLICY_LIMIT_EXCEPTIONS = frozenset({
    "AgentTimeoutError",
    "MaxSeqLenExceededError",
    "SingleTurnMaxSeqLenExceededError",
    "ContextLengthExceededError",
    "ContextWindowExceededError",
    "OutputLengthExceededError",
    "OutputTokenExceededError",
})

# Reason given when the outer wall-clock cap fires (the harness never returned).
WALL_CLOCK_REASON = "wall_clock_cap"

# The agent process exited non-zero.  On its own this is ABORTED (could be the
# sandbox); with a recorded malformed model reply it is the policy's failure.
AGENT_EXIT_EXCEPTIONS = frozenset({"NonZeroAgentExitCodeError"})
POLICY_OUTPUT_ERROR_REASON = "policy_output_error"


def policy_output_failure(trajectory: AgentTrajectory, policy_errors: Sequence[str],
                          *, reward_range: tuple[float, float] = (0.0, 1.0)) -> AgentTrajectory:
    """ABORTED by the agent's exit after the recorder refused a malformed model reply -> POLICY_LIMIT.

    A tool call that is not valid JSON, and
    a conversation that outgrew the context (the policy's own length budget),
    are the policy's failures, trained as a negative, not infrastructure aborts.
    The reward is the verifier's if it ran (:class:`~.types.Outcome` POLICY_LIMIT,
    as :func:`classify` scores the other policy-limit exceptions), else the low
    end of the range: a trial whose agent filled the context after the verifier
    had already scored it is trained on that score, not on a 0.
    Fail closed: only the agent-exit exception, and only with a recorded
    refusal, is re-classified; every other ABORTED stays ABORTED.
    """
    verdict = trajectory.verdict
    if (trajectory.outcome is not Outcome.ABORTED or not policy_errors or verdict is None
            or verdict.exception_type not in AGENT_EXIT_EXCEPTIONS):
        return trajectory
    low, high = reward_range
    reward = verified_reward(verdict.rewards, low=low, high=high) if verdict.rewards else low
    return replace(trajectory, outcome=Outcome.POLICY_LIMIT, reward=reward,
                   reason=f"{POLICY_OUTPUT_ERROR_REASON}: {policy_errors[0][:200]}")


def classify(verdict: TrialVerdict, *, reward_range: tuple[float, float] = (0.0, 1.0),
             abort_timeout_without_verifier: bool = False) -> tuple[Outcome, float, str]:
    """Return ``(outcome, reward, reason)`` for one verdict.

    A verifier result that breaks the trust rules raises
    :class:`~yeto.rl.agentic.trust.TrustViolation` (the run stops; a tampered
    verdict is not an infrastructure hiccup).
    """
    low, high = reward_range
    rewards = verdict.rewards
    exc = verdict.exception_type
    if abort_timeout_without_verifier and exc == "AgentTimeoutError" and not rewards:
        return Outcome.ABORTED, 0.0, "agent_timeout_without_verifier"
    if exc in POLICY_LIMIT_EXCEPTIONS:
        reward = verified_reward(rewards, low=low, high=high) if rewards else low
        return Outcome.POLICY_LIMIT, reward, exc
    if exc is not None:
        return Outcome.ABORTED, 0.0, exc
    if not rewards:
        return Outcome.ABORTED, 0.0, "no_verifier_result"
    return Outcome.OK, verified_reward(rewards, low=low, high=high), "verified"
