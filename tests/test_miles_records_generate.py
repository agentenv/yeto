"""The Miles Harbor path with the records proxy as recorder (CPU).

Real pieces: ``records_generate.run_sample`` (outer layer, outcome rules,
``finish_sample``, sample filling), ``ProxyTokenRecorder`` over HTTP, the gateway
and recording backend, ``SGLangRouterEngine`` (its HTTP call replaced by the
scripted model), and for the gateway call accounting the rollout metadata hook,
the batch handle and the driver's ``rl_round_trained`` fields.  Fakes: the agent
(Codex-like Responses loop), Miles' Sample.
"""

from __future__ import annotations

import asyncio
import copy
from types import SimpleNamespace

import pytest
from test_gateway_call_accounting import Agent, _completion_len
from test_records_proxy import SCRIPT, SIGNED, ScriptedModel, _template, assistant
from test_verl_rollout_engine import IDENTITY, ExitOnErrorAgent, MalformedSecondReply
from test_verl_records_recorder import CodexLikeAgent

from yeto.rl.adapters.miles import records_generate as rg
from yeto.rl.adapters.miles import rollout_meta_hook as hook
from yeto.rl.adapters.miles.rollout import handle_from_metadata
from yeto.rl.agentic import OUTCOME_KEY
from yeto.rl.engine.driver import IslandDriver
from yeto.rl.engine.timeline import CALL_ACCOUNTING, CALL_ACCOUNTING_KEY, SIDECAR_CLASSES, TITO_CHAIN_BREAK_REASONS
from yeto.rl.harness.gateway.proxy import RecordsProxy
from yeto.rl.harness.gateway.recorder import ProxyTokenRecorder

pytest.importorskip("aiohttp")

MILES_SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "max_new_tokens": 256}
ARGS = SimpleNamespace(rollout_max_response_len=4096, n_samples_per_prompt=4, grpo_std_normalization=True)


@pytest.fixture(scope="module")
def qwen():
    return _template("qwen3")


def _router_http(model: ScriptedModel, calls: list):
    def http(url: str, body: dict) -> dict:
        calls.append(body)
        ids = model(tuple(body["input_ids"]), 0)
        return {"text": "", "meta_info": {"output_token_logprobs": [[-0.5, t, None] for t in ids],
                                          "finish_reason": {"type": "stop"}}}
    return http


def _run(qwen, agent, model, monkeypatch):
    monkeypatch.setenv("HARBOR_ENV_TYPE", "boat")
    calls: list = []
    engine = rg.SGLangRouterEngine("http://router", max_model_len=8192, identity=IDENTITY,
                                   http=_router_http(model, calls))
    recorder = ProxyTokenRecorder(RecordsProxy(engine, qwen, model="policy", signed_sampling=SIGNED, max_chains=1))
    sample = SimpleNamespace(metadata={"instance_id": "fix-git", "agent_name": "codex"}, tokens=[],
                             response_length=0, loss_mask=None, rollout_log_probs=None, status=None,
                             reward=None, remove_sample=False)

    async def go():
        try:
            return await rg.run_sample(sample, MILES_SAMPLING, ARGS, recorder=recorder, harness=agent)
        finally:
            await recorder.aclose()

    return asyncio.run(go()), calls


def test_sample_carries_the_tokens_the_router_sampled(qwen, monkeypatch):
    out, calls = _run(qwen, CodexLikeAgent(), ScriptedModel(qwen, copy.deepcopy(SCRIPT)), monkeypatch)
    assert out.metadata[OUTCOME_KEY] == "ok" and out.reward == 1.0 and out.status.name == "COMPLETED"
    assert len(calls) == 3 and calls[0]["return_logprob"] is True
    assert calls[0]["sampling_params"]["stop_token_ids"] == list(qwen.stop_token_ids)
    assert len(out.loss_mask) == len(out.rollout_log_probs) == out.response_length
    assert out.tokens[:len(calls[-1]["input_ids"])] == calls[-1]["input_ids"]  # trained == sampled
    assert all(lp == -0.5 for lp, m in zip(out.rollout_log_probs, out.loss_mask) if m)
    assert out.metadata["model_calls"] == 3 and out.metadata["truncated"] is False


def test_malformed_reply_is_a_trained_zero(qwen, monkeypatch):
    out, _ = _run(qwen, ExitOnErrorAgent(), MalformedSecondReply(qwen, copy.deepcopy(SCRIPT)), monkeypatch)
    assert out.metadata[OUTCOME_KEY] == "policy_limit" and out.reward == 0.0
    assert sum(out.loss_mask) > 0 and not out.remove_sample


def test_infrastructure_exit_is_aborted_and_never_trained(qwen, monkeypatch):
    out, _ = _run(qwen, ExitOnErrorAgent("EnvironmentStartTimeoutError"),
                  MalformedSecondReply(qwen, copy.deepcopy(SCRIPT)), monkeypatch)
    assert out.metadata[OUTCOME_KEY] == "aborted" and out.status.name == "ABORTED"
    assert out.remove_sample and out.loss_mask == [0] and out.reward == 0.0


def _s(reward, outcome="ok"):
    return SimpleNamespace(reward=reward, metadata={OUTCOME_KEY: outcome}, remove_sample=False)


def test_reward_post_process_leaves_aborted_out_of_the_group_baseline():
    samples = [_s(1.0), _s(0.0), _s(0.0, "aborted"), _s(0.0, "policy_limit"),  # group 1
               _s(0.0), _s(0.0), _s(0.0), _s(0.0)]  # group 2: no variance
    raw, adv = rg.reward_post_process(ARGS, samples)
    assert raw == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    mean, std = 1 / 3, (((2 / 3) ** 2 + 2 * (1 / 3) ** 2) / 2) ** 0.5
    assert adv[0] == pytest.approx((1 - mean) / (std + 1e-6)) and adv[1] == pytest.approx(-mean / (std + 1e-6))
    assert adv[2] == 0.0 and samples[2].remove_sample and not samples[0].remove_sample
    assert adv[4:] == [0.0] * 4  # all-zero group: no gradient (expected for most TB2.1 groups)
    with pytest.raises(ValueError, match="whole groups"):
        rg.reward_post_process(ARGS, samples[:3])


# ----------------------------------------------------------------- gateway call accounting

def _group(qwen, agent, replies, monkeypatch, *, n=2):
    """``n`` trials of one prompt group through one recorder (Miles keeps one per loop)."""
    monkeypatch.setenv("HARBOR_ENV_TYPE", "boat")
    engine = rg.SGLangRouterEngine("http://router", max_model_len=8192, identity=IDENTITY,
                                   http=_router_http(ScriptedModel(qwen, replies), []))
    recorder = ProxyTokenRecorder(RecordsProxy(engine, qwen, model="policy", signed_sampling=SIGNED))

    async def go():
        out = []
        try:
            for j in range(n):
                sample = SimpleNamespace(metadata={"instance_id": "fix-git", "agent_name": "codex"}, tokens=[],
                                         response_length=0, loss_mask=None, rollout_log_probs=None, status=None,
                                         reward=None, remove_sample=False, index=j, group_index=0,
                                         weight_versions=None)
                out.append(await rg.run_sample(sample, MILES_SAMPLING, ARGS, recorder=recorder, harness=agent))
        finally:
            await recorder.aclose()
        return out

    return asyncio.run(go()), recorder


def _round_trained(monkeypatch, data):
    """The Miles round event of ``data`` (the round's groups): the rollout metadata hook's
    payload, the batch handle the driver builds from it, and its ``rl_round_trained`` fields."""
    monkeypatch.setattr(hook, "current_round_id", lambda *a, **kw: 3)
    args = SimpleNamespace()
    hook.record_trained_groups(args, data)
    payload = hook.build_metadata(args, data)
    batch = handle_from_metadata(payload, rollout_id=3, policy_version=3, policy_hash="a" * 64, data_pack=None)
    driver = SimpleNamespace(trainer=SimpleNamespace())
    return payload, batch, IslandDriver._train_fields(driver, batch, SimpleNamespace(train_step=7), 1.0)


def test_miles_round_event_counts_chain_breaks_rebase_losses_and_sidecar_calls(qwen, monkeypatch):
    pytest.importorskip("aiohttp")
    summary = assistant("", content="Summary: listed the files.")
    # trial 0: rewrite + sidecar (4 router calls), trial 1: clean (3)
    replies = [SCRIPT[0], summary, SCRIPT[1], SCRIPT[2], *copy.deepcopy(SCRIPT)]
    agent = Agent(rewrite={0}, sidecar={0})
    samples, recorder = _group(qwen, agent, replies, monkeypatch)
    # the rewritten trial is kept: its stream restarts at the re-rendered call (as on verl and the engine sampler)
    assert [s.metadata[OUTCOME_KEY] for s in samples] == ["ok", "ok"] and not samples[0].remove_sample
    dropped = _completion_len(qwen, SCRIPT[0]) + _completion_len(qwen, SCRIPT[1])
    assert sum(samples[0].loss_mask) == _completion_len(qwen, SCRIPT[2])
    assert samples[0].metadata[CALL_ACCOUNTING_KEY]["rebase_dropped_trainable_tokens"] == dropped
    assert recorder._accounting == {}  # taken by finish_sample
    payload, batch, fields = _round_trained(monkeypatch, [samples])
    agentic = fields["agentic"]
    assert payload["agentic"] == batch.agentic == agentic
    assert agentic["chain_breaks"] == {**dict.fromkeys(TITO_CHAIN_BREAK_REASONS, 0), "history_rewrite": 1}
    assert agentic["rebase_trials"] == 1
    # the rewritten trial's first two completions (chain 0) lost their gradient
    assert agentic["rebase_dropped_trainable_tokens"] == dropped
    (usage,) = agent.usage
    assert agentic["sidecar_calls"] == {**dict.fromkeys(SIDECAR_CLASSES, 0), "compaction": 1}
    assert agentic["sidecar_prompt_tokens"] == {**dict.fromkeys(SIDECAR_CLASSES, 0),
                                                "compaction": usage["prompt_tokens"]}
    assert agentic["sidecar_completion_tokens"] == {**dict.fromkeys(SIDECAR_CLASSES, 0),
                                                    "compaction": usage["completion_tokens"]}
    assert usage["prompt_tokens"] > 0 and usage["completion_tokens"] > 0


def test_miles_round_event_call_accounting_is_zero_without_breaks_or_sidecar_calls(qwen, monkeypatch):
    pytest.importorskip("aiohttp")
    samples, _ = _group(qwen, Agent(), copy.deepcopy(SCRIPT) * 2, monkeypatch)
    _, _, fields = _round_trained(monkeypatch, [samples])
    agentic = fields["agentic"]
    for name, keys in CALL_ACCOUNTING.items():  # every reason and class, 0
        assert agentic[name] == dict.fromkeys(sorted(keys), 0), name
    assert agentic["rebase_trials"] == 0 and agentic["rebase_dropped_trainable_tokens"] == 0


def test_an_aborted_trial_still_counts_its_calls_and_other_samples_add_no_field(qwen, monkeypatch):
    pytest.importorskip("aiohttp")
    out, _ = _run(qwen, ExitOnErrorAgent("EnvironmentStartTimeoutError"),
                  MalformedSecondReply(qwen, copy.deepcopy(SCRIPT)), monkeypatch)
    assert out.metadata[OUTCOME_KEY] == "aborted"
    record = out.metadata[CALL_ACCOUNTING_KEY]  # an ABORTED trial's counts reach the round too
    assert record["chain_breaks"] == dict.fromkeys(sorted(TITO_CHAIN_BREAK_REASONS), 0)
    assert record["rebase_trials"] == 0 and record["rebase_dropped_trainable_tokens"] == 0
    # a round without records_generate samples (another generate function, a buffer of an
    # engine sampler): no payload key, no handle field, no event field
    plain = [[SimpleNamespace(metadata={"instance_id": "t"}, index=j, group_index=0, reward=1.0, status=None,
                              response_length=1, weight_versions=None, remove_sample=False,
                              loss_mask=[1], rollout_log_probs=[-0.5], tokens=[1, 2]) for j in range(2)]]
    payload, batch, fields = _round_trained(monkeypatch, plain)
    assert "agentic" not in payload and batch.agentic is None and "agentic" not in fields
