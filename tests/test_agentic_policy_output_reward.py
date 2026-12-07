"""``policy_output_failure``: a POLICY_LIMIT trial keeps the verifier's reward.

A trial whose agent exited after the recorder refused a malformed reply, or after the
conversation outgrew the context, is the policy's own failure (POLICY_LIMIT, trained),
and :class:`~yeto.rl.agentic.types.Outcome` states the reward is the verifier's if it
ran. A real agentic run (vLLM + AgentENV, codex) hit ``context_full`` on trials the
verifier had already scored, and those samples were trained as 0.
"""

from __future__ import annotations

import pytest

from yeto.rl.agentic.outcome import classify, policy_output_failure
from yeto.rl.agentic.trust import TrustViolation
from yeto.rl.agentic.types import AgentTask, AgentTrajectory, Outcome, TrialVerdict

CONTEXT_FULL = "context_full: prompt has 17077 tokens; max_model_len is 16384"


def _aborted(rewards, exception_type="NonZeroAgentExitCodeError"):
    task = AgentTask(task_id="t", agent="codex", provider="agentenv", trajectory_id="s1")
    verdict = TrialVerdict(rewards=rewards, exception_type=exception_type)
    return AgentTrajectory(task=task, outcome=Outcome.ABORTED, reward=0.0,
                           reason=exception_type, verdict=verdict)


def test_scored_trial_keeps_the_verifier_reward():
    out = policy_output_failure(_aborted({"reward": 0.8971}), [CONTEXT_FULL])
    assert out.outcome is Outcome.POLICY_LIMIT
    assert out.reward == pytest.approx(0.8971)
    assert out.reason.startswith("policy_output_error: context_full")


def test_without_a_verifier_result_the_reward_is_the_low_end():
    assert policy_output_failure(_aborted(None), [CONTEXT_FULL]).reward == 0.0
    assert policy_output_failure(_aborted({}), [CONTEXT_FULL]).reward == 0.0
    assert policy_output_failure(_aborted({"reward": 0.5}), [CONTEXT_FULL],
                                 reward_range=(-1.0, 1.0)).reward == pytest.approx(0.5)
    assert policy_output_failure(_aborted(None), [CONTEXT_FULL], reward_range=(-1.0, 1.0)).reward == -1.0


def test_same_reward_as_the_other_policy_limit_exceptions():
    rewards = {"reward": 0.25}
    outcome, reward, _ = classify(TrialVerdict(rewards=rewards, exception_type="AgentTimeoutError"))
    assert outcome is Outcome.POLICY_LIMIT
    assert policy_output_failure(_aborted(rewards), [CONTEXT_FULL]).reward == reward


def test_a_tampered_reward_still_stops_the_run():
    with pytest.raises(TrustViolation):
        policy_output_failure(_aborted({"reward": 7.0}), [CONTEXT_FULL])


@pytest.mark.parametrize("trajectory, errors", [
    (_aborted({"reward": 1.0}), []),
    (_aborted({"reward": 1.0}, exception_type="AgentenvError"), [CONTEXT_FULL]),
])
def test_every_other_aborted_stays_aborted_with_reward_zero(trajectory, errors):
    out = policy_output_failure(trajectory, errors)
    assert out.outcome is Outcome.ABORTED and out.reward == 0.0
