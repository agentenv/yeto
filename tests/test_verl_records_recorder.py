"""On verl: HarborAgentLoop with the records proxy as its token recorder (CPU).

Real pieces: ``HarborAgentLoop.run``, the outer layer, ``ProxyTokenRecorder``
serving a ``RecordsProxy`` over HTTP on 127.0.0.1, the gateway and the
recording backend, and for the gateway call accounting the verl rollout port
(``VerlRolloutPool.generate``), the batch handle and the driver's
``rl_round_trained`` fields.  Fakes: verl's agent-loop module (stub, as in
``test_agentic_harbor``), verl's trainer and TransferQueue (the rows hold the
loop's ``AgentLoopOutput`` fields, as verl's TQ agent loop stores them), the
engine (scripted ``FakeEngine``) and the agent (a harness that calls the
recorder URL over OpenAI Responses, as Harbor's codex agent would).
Tokenizer: Qwen3-0.6B from the local HF cache (skip if absent).
"""

from __future__ import annotations

import asyncio
import copy
import sys
import types
from types import SimpleNamespace
from typing import Any

import pytest
import test_agentic_harbor as agentic
from test_agentic_harbor import _make_loop
from test_records_proxy import (
    SCRIPT,
    SIGNED,
    ScriptedModel,
    _template,
    assistant,
    echo,
    engine_for,
    responses_body,
    tool_output,
    user_item,
)

from yeto.rl.agentic import OUTCOME_KEY, HarnessConfigError, TrialVerdict
from yeto.rl.engine.timeline import CALL_ACCOUNTING, CALL_ACCOUNTING_KEY, SIDECAR_CLASSES, TITO_CHAIN_BREAK_REASONS
from yeto.rl.harness.gateway.proxy import RecordsProxy
from yeto.rl.harness.gateway.recorder import ProxyTokenRecorder, recorder_from_env, turns_from_records

pytest.importorskip("aiohttp")

verl_loop = agentic.verl_loop  # the verl agent-loop stub fixture

ROW = {"extra_info": {"agent_task": {"task_id": "fix-git", "agent": "codex", "provider": "boat",
                                     "trajectory_id": "traj-1"}}}
VERL_SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "repetition_penalty": 1.0, "logprobs": True}


@pytest.fixture(scope="module")
def qwen():
    return _template("qwen3")


class CodexLikeAgent:
    """Harness stand-in: a Codex-like Responses loop against the recorder URL (as Harbor's codex agent)."""

    def __init__(self, turns: int = 3) -> None:
        self.turns = turns
        self.endpoints: list[str] = []

    async def run(self, task: Any, endpoint: str) -> TrialVerdict:
        import aiohttp

        self.endpoints.append(endpoint)
        items = [user_item("read a.txt")]
        async with aiohttp.ClientSession() as http:
            for turn in range(self.turns):
                async with http.post(f"{endpoint}/responses", json=responses_body(copy.deepcopy(items))) as reply:
                    assert reply.status == 200, await reply.text()
                    response = await reply.json()
                items += echo(response["output"])
                items += [tool_output(o["call_id"], f"result {turn}")
                          for o in response["output"] if o["type"] == "function_call"]
        return TrialVerdict(rewards={"reward": 1.0})


def _proxy(template, script=SCRIPT) -> RecordsProxy:
    return RecordsProxy(engine_for(ScriptedModel(template, copy.deepcopy(script))), template,
                        model="policy", signed_sampling=SIGNED, max_chains=1)


def test_recorder_feeds_the_verl_loop_the_tokens_the_engine_sampled(verl_loop, qwen):
    loop_mod, _ = verl_loop
    proxy = _proxy(qwen)
    recorder = ProxyTokenRecorder(proxy)
    agent = CodexLikeAgent()
    loop = _make_loop(loop_mod, recorder, agent, prompt_length=4096, response_length=4096)

    async def go():
        try:
            out = await loop.run(VERL_SAMPLING, **ROW)
        finally:
            await recorder.aclose()
        return out

    out = asyncio.run(go())
    assert out.extra_fields[OUTCOME_KEY] == "ok" and out.reward_score == 1.0 and out.num_turns == 6
    (endpoint,) = agent.endpoints
    assert endpoint.startswith("http://127.0.0.1:") and "/t/traj-1-" in endpoint
    # prompt + response is the engine's last prompt + its completion: trained == sampled
    engine = proxy.backend.engine
    last_prompt = list(engine.token_requests[-1][0][0])
    assert out.prompt_ids + out.response_ids[:len(last_prompt) - len(out.prompt_ids)] == last_prompt
    assert len(out.response_ids) == len(out.response_mask) == len(out.response_logprobs)
    assert sum(out.response_mask) > 0 and out.response_mask[-1] == 1
    assert all(lp == 0.0 for lp, m in zip(out.response_logprobs, out.response_mask) if m == 0)
    assert out.extra_fields["provenance"]["engine"] == "fake"
    assert out.extra_fields["length_capped_turns"] == 0
    assert proxy.backend.sessions == {} and proxy.gateway.registries == {}  # forgotten after close


def test_one_recorder_per_event_loop_from_the_env_factory(verl_loop, qwen, monkeypatch):
    """verl builds one agent loop per sample; the factory runs once per event loop."""
    loop_mod, _ = verl_loop
    built: list[ProxyTokenRecorder] = []
    module = type(sys)("t_n2w_recorder_factory")

    def make() -> ProxyTokenRecorder:
        built.append(recorder_from_env())
        return built[-1]

    module.make, module.proxy = make, lambda: _proxy(qwen, SCRIPT * 2)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setenv(loop_mod.RECORDER_ENV, f"{module.__name__}:make")
    monkeypatch.setenv("YETO_RECORDS_PROXY", f"{module.__name__}:proxy")
    loop_mod._recorders.clear()
    agent = CodexLikeAgent()
    cls = type("Loop", (loop_mod.HarborAgentLoop,), {"harness_factory": staticmethod(lambda: agent)})
    rollout = agentic.SimpleNamespace(prompt_length=4096, response_length=4096)
    cfg = agentic.SimpleNamespace(actor_rollout_ref=agentic.SimpleNamespace(rollout=rollout))
    tok = agentic.SimpleNamespace(pad_token_id=0, eos_token_id=2)

    async def two_samples():
        loops = [cls(cfg, None, tok, None, None, None) for _ in range(2)]  # one per sample, as verl does
        try:
            return await asyncio.gather(*(loop.run(VERL_SAMPLING, **ROW) for loop in loops))
        finally:
            for recorder in built:
                await recorder.aclose()

    outs = asyncio.run(two_samples())
    assert [o.extra_fields[OUTCOME_KEY] for o in outs] == ["ok", "ok"]
    assert len(built) == 1  # shared: one proxy, one HTTP server for the loop
    assert len(set(agent.endpoints)) == 2  # same task row, two recorder sessions
    loop_mod._recorders.clear()


def test_recorder_refuses_other_sampling_and_unknown_sessions(qwen):
    recorder = ProxyTokenRecorder(_proxy(qwen))

    async def go():
        with pytest.raises(HarnessConfigError, match="temperature"):
            await recorder.open("s1", {**VERL_SAMPLING, "temperature": 0.7})
        with pytest.raises(HarnessConfigError, match="not open"):
            await recorder.close("s2")
        await recorder.open("s3", VERL_SAMPLING)
        with pytest.raises(HarnessConfigError, match="already open"):
            await recorder.open("s3", VERL_SAMPLING)
        assert await recorder.close("s3") == []  # the agent never called: no turns
        await recorder.aclose()

    asyncio.run(go())


def test_estimator_other_than_yeto_grpo_is_refused(verl_loop):
    loop_mod, _ = verl_loop
    for estimator, ok in (("grpo", False), ("yeto_grpo", True)):
        cfg = agentic.SimpleNamespace(algorithm=agentic.SimpleNamespace(adv_estimator=estimator))
        if ok:
            loop_mod.check_estimator(cfg)
        else:
            with pytest.raises(HarnessConfigError, match="yeto_grpo"):
                loop_mod.check_estimator(cfg)
    loop_mod.check_estimator(agentic.SimpleNamespace())  # stub config: not checked


def test_turns_from_records_refuses_a_stream_no_turn_accounts_for():
    sample = {"segment": 0, "token_ids": [1, 2, 3, 4], "loss_mask": [0, 1, 0, 0],
              "turns": [{"turn": 0, "prompt_added": [1], "completion": [2], "logprobs": [-0.1],
                         "stop_added": []}]}
    from yeto.rl.agentic import TokenAlignmentError

    with pytest.raises(TokenAlignmentError, match="no turn accounts for"):
        turns_from_records({"sessions": [{"samples": [sample]}]})
    sample = {**sample, "token_ids": [1, 2], "loss_mask": [0, 1]}
    (turn,) = turns_from_records({"sessions": [{"samples": [sample]}]})
    assert (turn.prompt_ids, turn.completion_ids, turn.completion_logprobs) == ((1,), (2,), (-0.1,))


def test_a_trial_error_is_not_hidden_by_a_failing_recorder_close(verl_loop):
    loop_mod, _ = verl_loop

    class BrokenClose(agentic._Recorder):
        async def close(self, trajectory_id):
            raise RuntimeError("recorder gone")

    class Crash:
        async def run(self, task, endpoint):
            raise KeyboardInterrupt  # not an Exception: the outer layer lets it through

    loop = _make_loop(loop_mod, BrokenClose([]), Crash())
    with pytest.raises(KeyboardInterrupt):
        asyncio.run(loop.run({}, **ROW))


# ----------------------------------------------------------------- gateway call accounting

def _loop_outputs(loop_mod, qwen, agent, replies, *, n=2):
    """``n`` trials of one row through one recorder (verl keeps one per event loop)."""
    proxy = RecordsProxy(engine_for(ScriptedModel(qwen, replies), max_model_len=8192), qwen, model="policy",
                         signed_sampling=SIGNED)
    recorder = ProxyTokenRecorder(proxy)
    loop = _make_loop(loop_mod, recorder, agent, prompt_length=4096, response_length=4096)

    async def go():
        try:
            return [await loop.run(VERL_SAMPLING, **ROW) for _ in range(n)]
        finally:
            await recorder.aclose()

    return asyncio.run(go()), recorder


class _TQRows:
    """What ``tq.kv_batch_get`` returns: indexable fields and ``to_padded_tensor``."""

    def __init__(self, rows):
        self.rows = rows

    def __getitem__(self, name):
        return [r[name] for r in self.rows]

    def to_padded_tensor(self):
        import numpy as np
        import torch

        return {"uid": np.array([r["uid"] for r in self.rows], dtype=object),
                "prompts": torch.tensor([[1, 2] for _ in self.rows]),
                "rm_scores": torch.tensor([[0.0, r["reward"]] for r in self.rows]),
                "response_mask": torch.tensor([[1, 1] for _ in self.rows])}


class _VerlTrainer:
    """verl's v1 trainer as ``VerlRolloutPool.generate`` uses it: one batch of ``rows``."""

    def __init__(self, rows):
        self.rows = rows  # key -> TransferQueue row
        self.global_steps = 1
        self.timing_raw = {}
        self.config = SimpleNamespace(data=SimpleNamespace(train_batch_size=1, gen_batch_size=None),
                                      actor_rollout_ref=SimpleNamespace(rollout=SimpleNamespace(temperature=1.0)))
        self.reward_loop_manager = SimpleNamespace(reward_loop_worker_handles=object())  # rewards in the loop
        self.replay_buffer = self

    def _fetch_one_gen_batch(self):
        return ["row0"]

    def prepare_step(self):
        self._fetch_one_gen_batch()
        return {}

    def on_sample_begin(self):
        return None

    def on_sample_end(self):
        return None

    def sample(self, *, global_steps, partition_id, batch_size):
        tags = [{"global_steps": global_steps, **({"is_padding": True} if r["uid"] == "pad" else {})}
                for r in self.rows.values()]
        return SimpleNamespace(keys=list(self.rows), partition_id=partition_id, tags=tags, extra_info={}), {}

    def _balance_batch(self, batch, metrics):
        return batch


def _verl_round(monkeypatch, outputs, *, padding=False):
    """The verl round event of one row group (the loop's ``outputs``): the rollout port's
    batch handle and its ``rl_round_trained`` fields. ``padding``: verl appends a padding
    row, a copy of the first row's fields (``padding_utils.upsample_batch_to_divisible_size``)."""
    pytest.importorskip("torch")
    from yeto.rl.adapters.verl.ports_impl import VerlRolloutPool
    from yeto.rl.engine.driver import IslandDriver

    rows = {f"u0_{k}": {"uid": "u0", "reward": float(out.reward_score or 0.0), "response_mask": [1, 1],
                        "extra_fields": dict(out.extra_fields)} for k, out in enumerate(outputs)}
    if padding:
        rows["pad_0_0"] = {**copy.deepcopy(next(iter(rows.values()))), "uid": "pad", "reward": 0.0}
    monkeypatch.setitem(sys.modules, "transfer_queue", types.SimpleNamespace(
        kv_batch_get=lambda *, keys, partition_id, select_fields: _TQRows([rows[k] for k in keys])))
    skip = types.ModuleType("verl.utils.skip")
    skip.SkipManager = SimpleNamespace(set_step=lambda step: None)
    monkeypatch.setitem(sys.modules, "verl.utils", types.ModuleType("verl.utils"))
    monkeypatch.setitem(sys.modules, "verl.utils.skip", skip)
    island = SimpleNamespace(trainer=_VerlTrainer(rows), published=(0, "0" * 64), learner_id=0, pending=None,
                             append_jsonl=lambda name, record: None)
    batch = VerlRolloutPool(island).generate(0)
    driver = SimpleNamespace(trainer=SimpleNamespace())
    return batch, IslandDriver._train_fields(driver, batch, SimpleNamespace(train_step=7), 1.0)


def test_verl_round_event_counts_chain_breaks_rebase_losses_and_sidecar_calls(verl_loop, qwen, monkeypatch):
    from test_gateway_call_accounting import Agent, _completion_len

    loop_mod, _ = verl_loop
    summary = assistant("", content="Summary: listed the files.")
    # trial 0: rewrite + sidecar (4 engine calls), trial 1: clean (3)
    replies = [SCRIPT[0], summary, SCRIPT[1], SCRIPT[2], *copy.deepcopy(SCRIPT)]
    agent = Agent(rewrite={0}, sidecar={0})
    outs, recorder = _loop_outputs(loop_mod, qwen, agent, replies)
    # the rewritten trial is kept: its stream restarts at the re-rendered call
    assert [o.extra_fields[OUTCOME_KEY] for o in outs] == ["ok", "ok"]
    dropped = _completion_len(qwen, SCRIPT[0]) + _completion_len(qwen, SCRIPT[1])
    assert sum(outs[0].response_mask) == _completion_len(qwen, SCRIPT[2])
    record = outs[0].extra_fields[CALL_ACCOUNTING_KEY]  # this trial's counts, in its sample
    assert record["rebase_trials"] == 1 and record["rebase_dropped_trainable_tokens"] == dropped
    assert outs[1].extra_fields[CALL_ACCOUNTING_KEY]["chain_breaks"]["history_rewrite"] == 0
    assert recorder._accounting == {}  # taken by finish_sample
    # verl's padding row copies the rewritten trial's fields: not a trial, not counted
    batch, fields = _verl_round(monkeypatch, outs, padding=True)
    agentic_fields = fields["agentic"]
    assert batch.agentic == agentic_fields and len(batch.groups) == 1
    assert agentic_fields["chain_breaks"] == {**dict.fromkeys(TITO_CHAIN_BREAK_REASONS, 0), "history_rewrite": 1}
    assert agentic_fields["rebase_trials"] == 1
    # the rewritten trial's first two completions (chain 0) lost their gradient
    assert agentic_fields["rebase_dropped_trainable_tokens"] == dropped
    (usage,) = agent.usage
    assert agentic_fields["sidecar_calls"] == {**dict.fromkeys(SIDECAR_CLASSES, 0), "compaction": 1}
    assert agentic_fields["sidecar_prompt_tokens"] == {**dict.fromkeys(SIDECAR_CLASSES, 0),
                                                       "compaction": usage["prompt_tokens"]}
    assert agentic_fields["sidecar_completion_tokens"] == {**dict.fromkeys(SIDECAR_CLASSES, 0),
                                                           "compaction": usage["completion_tokens"]}
    assert usage["prompt_tokens"] > 0 and usage["completion_tokens"] > 0


def test_verl_round_event_call_accounting_is_zero_without_breaks_or_sidecar_calls(verl_loop, qwen, monkeypatch):
    from test_gateway_call_accounting import Agent

    loop_mod, _ = verl_loop
    outs, _ = _loop_outputs(loop_mod, qwen, Agent(), copy.deepcopy(SCRIPT) * 2)
    assert [o.extra_fields[OUTCOME_KEY] for o in outs] == ["ok", "ok"]
    _, fields = _verl_round(monkeypatch, outs)
    agentic_fields = fields["agentic"]
    for name, keys in CALL_ACCOUNTING.items():  # every reason and class, 0
        assert agentic_fields[name] == dict.fromkeys(sorted(keys), 0), name
    assert agentic_fields["rebase_trials"] == 0 and agentic_fields["rebase_dropped_trainable_tokens"] == 0


class _InfraFailure(CodexLikeAgent):
    """One model call, then the sandbox fails (an ABORTED trial)."""

    async def run(self, task: Any, endpoint: str) -> TrialVerdict:
        await super().run(task, endpoint)
        return TrialVerdict(rewards=None, exception_type="EnvironmentStartTimeoutError")


def test_an_aborted_trial_still_counts_its_calls_and_other_rows_add_no_field(verl_loop, qwen, monkeypatch):
    loop_mod, _ = verl_loop
    (out,), _ = _loop_outputs(loop_mod, qwen, _InfraFailure(turns=1), copy.deepcopy(SCRIPT), n=1)
    assert out.extra_fields[OUTCOME_KEY] == "aborted" and out.response_mask == [0]
    record = out.extra_fields[CALL_ACCOUNTING_KEY]  # an ABORTED trial's counts reach the round too
    assert record["chain_breaks"] == dict.fromkeys(sorted(TITO_CHAIN_BREAK_REASONS), 0)
    assert record["rebase_trials"] == 0 and record["rebase_dropped_trainable_tokens"] == 0
    _, fields = _verl_round(monkeypatch, [out])
    assert fields["agentic"] == record
    # a round without HarborAgentLoop rows (a single-turn verl island): no handle field, no event field
    plain = [SimpleNamespace(reward_score=1.0, extra_fields={"turn_scores": []}) for _ in range(2)]
    batch, fields = _verl_round(monkeypatch, plain)
    assert batch.agentic is None and "agentic" not in fields

