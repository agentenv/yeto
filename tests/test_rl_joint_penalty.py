"""Tests for agentic thinking-token accounting and the Forge V2 joint penalty shaper.

Covers:
- Task 3.1: per-turn ``thinking_tokens`` collection across Kimi-K3.1 (multi-token XTML
  markers with segment encoding), Qwen3 (single-token ``<think>``/``</think>`` markers via
  ``ReasoningMarkers``), prompt-opened thinking templates (Qwen3.8), non-thinking templates
  (``qwen3_2507`` / ``thinking=False``), and multi-segment CompactionRL samples aggregated
  by ``rollout_key``.
- Task 3.2: ``joint_length_turn_penalty`` reward shaper (a) joint-only penalty vs single-axis
  zero penalty, (b) pre-GPU rejection of ``max_penalty >= min_reward_margin`` and invalid
  parameters, (c) strict order preservation between positive and negative rollouts under
  maximum legal penalty, (d) compatibility with ``score_centering`` (``std_normalization=False``)
  and standard GRPO, (e) explicit rejection with binary advantage transforms (``maxrl``/``mapo``),
  and (f) identical shaped rewards and advantages across CompactionRL segments of one trial.
"""

from __future__ import annotations

import asyncio
import dataclasses
import math
import sys
import types
from types import SimpleNamespace
from typing import Any

import pytest

from yeto.rl.agentic import AgentTask, AgentTrajectory, Outcome, TokenSegments, TokenTurn, join_turns
from yeto.rl.agentic.finish import CompactionSegment, FinishedSample
from yeto.rl.algos import grpo_knobs as gk
from yeto.rl.algos import joint_penalty as jp
from yeto.rl.algos import reward_pipeline as rp
from yeto.rl.algos import score_centering as sc
from yeto.rl.adapters.sampler_engines.fake import FakeEngine
from yeto.rl.engine.agentic_round import agentic_sample, agentic_samples
from yeto.rl.engine.algorithm import AlgorithmSpec
from yeto.rl.engine.engine_sampler import PromptItem
from yeto.rl.engine.sampler_engine import FINISH_STOP
from yeto.rl.harness.chat_templates import TEMPLATES, ChatTemplate
from yeto.rl.harness.gateway.recorder import segments_from_records, turns_from_records
from yeto.rl.harness.gateway.records import RecordingBackend

O, C, S = "<|open|>", "<|close|>", "<|sep|>"
K3_STOP = "<|end_of_msg|>"
QWEN_STOP = "<|im_end|>"


# --------------------------------------------------------------------------
# Lightweight deterministic tokenizers & scripted engine (no HF downloads)
# --------------------------------------------------------------------------


class _VocabTokenizer:
    """Whitespace/special-token tokenizer for deterministic CPU unit tests."""

    def __init__(self, specials: list[str], *, role_format: str = "qwen3") -> None:
        self._role_format = role_format
        self.unk_token_id = 0
        self._to_id: dict[str, int] = {"<unk>": 0}
        self._to_tok: dict[int, str] = {0: "<unk>"}
        self._specials = sorted(specials, key=len, reverse=True)
        for tok in specials:
            self._intern(tok)

    def _intern(self, piece: str) -> int:
        if piece not in self._to_id:
            tid = len(self._to_id)
            self._to_id[piece] = tid
            self._to_tok[tid] = piece
        return self._to_id[piece]

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._to_id.get(token, self.unk_token_id)

    def _tokenize_plain(self, text: str) -> list[int]:
        ids: list[int] = []
        for word in text.split(" "):
            if word:
                ids.append(self._intern(f"w:{word}"))
        return ids

    def _encode_text_piece(self, text: str, *, allow_special_tokens: bool) -> list[int]:
        if not text:
            return []
        if not allow_special_tokens:
            return self._tokenize_plain(text)
        ids: list[int] = []
        pos = 0
        while pos < len(text):
            matched = None
            for sp in self._specials:
                if text.startswith(sp, pos):
                    matched = sp
                    break
            if matched is not None:
                ids.append(self._intern(matched))
                pos += len(matched)
                continue
            next_sp = len(text)
            for sp in self._specials:
                idx = text.find(sp, pos)
                if idx != -1 and idx < next_sp:
                    next_sp = idx
            chunk = text[pos:next_sp]
            ids.extend(self._tokenize_plain(chunk))
            pos = next_sp
        return ids

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        return self._encode_text_piece(text, allow_special_tokens=True)

    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        parts: list[str] = []
        for tid in ids:
            tok = self._to_tok[int(tid)]
            if tok.startswith("w:"):
                parts.append(tok[2:])
            else:
                parts.append(tok)
        out: list[str] = []
        for idx, piece in enumerate(parts):
            if idx > 0 and piece not in self._specials and parts[idx - 1] not in self._specials:
                out.append(" ")
            out.append(piece)
        return "".join(out)

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: Any = None,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = True,
        preserve_thinking: bool = False,
        **kwargs: Any,
    ) -> str:
        assert not tokenize
        out: list[str] = []
        for msg in messages:
            role = msg["role"]
            body = msg.get("content") or ""
            reasoning = msg.get("reasoning_content")
            if role == "assistant" and reasoning is not None:
                body = f"<think>{reasoning}</think>{body}"
            if role == "assistant" and msg.get("tool_calls"):
                for call in msg["tool_calls"]:
                    fn = call["function"]
                    body += f'<tool_call>{{"name":"{fn["name"]}","arguments":{fn["arguments"]}}}</tool_call>'
            out.append(f"<|im_start|>{role} {body}{QWEN_STOP}")
        if add_generation_prompt:
            if self._role_format == "qwen38":
                opener = "<think>" if enable_thinking else "<think></think>"
                out.append(f"<|im_start|>assistant {opener}")
            elif self._role_format == "qwen3_2507":
                out.append("<|im_start|>assistant ")
            else:
                opener = "" if enable_thinking else "<think></think>"
                out.append(f"<|im_start|>assistant {opener}")
        return "".join(out)


class _K3Segment:
    def __init__(self, text: str, allow_special: bool) -> None:
        self.text = text
        self.allow_special = allow_special


def _build_k3_chat_segments(
    messages: list[dict[str, Any]],
    *,
    tools: Any = None,
    add_generation_prompt: bool = False,
    thinking: bool = True,
    thinking_effort: str = "max",
    **kwargs: Any,
) -> list[_K3Segment]:
    segs: list[_K3Segment] = []
    for msg in messages:
        role = msg["role"]
        segs.append(_K3Segment(f'{O}message role="{role}"{S}', True))
        if role == "assistant":
            if thinking and msg.get("reasoning_content") is not None:
                segs.append(_K3Segment(f"{O}think{S}", True))
                segs.append(_K3Segment(str(msg["reasoning_content"]), False))
                segs.append(_K3Segment(f"{C}think{S}", True))
            segs.append(_K3Segment(f"{O}response{S}", True))
            segs.append(_K3Segment(str(msg.get("content") or ""), False))
            segs.append(_K3Segment(f"{C}response{S}", True))
        else:
            segs.append(_K3Segment(str(msg.get("content") or ""), False))
        segs.append(_K3Segment(f"{C}message{S}{K3_STOP}", True))
    if add_generation_prompt:
        segs.append(_K3Segment(f'{O}message role="assistant"{S}', True))
        segs.append(_K3Segment(f"{O}think{S}" if thinking else f"{O}response{S}", True))
    return segs


def _make_kimi_k31_template(*, thinking: bool = True) -> ChatTemplate:
    mod_name = "_yeto_test_fake_k31_tokenizer"
    mod = types.ModuleType(mod_name)
    mod.build_chat_segments = _build_k3_chat_segments  # type: ignore[attr-defined]
    sys.modules[mod_name] = mod

    class FakeK31Tokenizer(_VocabTokenizer):
        pass

    FakeK31Tokenizer.__module__ = mod_name
    tok = FakeK31Tokenizer([O, C, S, K3_STOP], role_format="kimi_k31")
    base = TEMPLATES["kimi_k31"]
    spec = dataclasses.replace(base, template_kwargs={"thinking": thinking})
    return ChatTemplate(spec, tok)


def _scripted_engine(replies: list[tuple[list[int], str]], *, max_model_len: int = 4096) -> FakeEngine:
    """``FakeEngine`` serving pre-encoded token replies in order."""

    queue = iter(replies)

    def reply(_prompt, _i):
        ids, _finish = next(queue)
        return list(ids)

    engine = FakeEngine(token_reply=reply, max_model_len=max_model_len)
    engine.start(None, 1)
    return engine


def _make_prompt_item(prompt_id: str = "p0") -> PromptItem:
    return PromptItem(prompt_id=prompt_id, prompt="solve task", label="", metadata={})


def _make_trajectory(trajectory_id: str = "traj-0", reward: float = 1.0) -> AgentTrajectory:
    task = AgentTask(task_id="task-1", agent="codex", provider="local", trajectory_id=trajectory_id)
    return AgentTrajectory(task=task, outcome=Outcome.OK, reward=reward, reason="ok", verdict=None)


# --------------------------------------------------------------------------
# Task 3.1 tests: thinking_tokens collection across templates & compaction
# --------------------------------------------------------------------------


def test_kimi_k31_multiturn_thinking_tokens_excludes_prompt_and_tools():
    """Kimi-K3.1 multi-token XTML markers count only generated reasoning tokens across turns."""

    template = _make_kimi_k31_template(thinking=True)
    tok = template.tokenizer

    def k3_reply(thought: str, answer: str, *, finish: str = FINISH_STOP) -> tuple[list[int], str]:
        ids = (
            tok._encode_text_piece(thought, allow_special_tokens=False)
            + tok._encode_text_piece(f"{C}think{S}{O}response{S}", allow_special_tokens=True)
            + tok._encode_text_piece(answer, allow_special_tokens=False)
            + tok._encode_text_piece(f"{C}response{S}{C}message{S}{K3_STOP}", allow_special_tokens=True)
        )
        return ids, finish

    # 3 turns with 4, 3, and 5 generated reasoning tokens = 12 total.
    replies = [
        k3_reply("plan step one now", "call1"),
        k3_reply("check output carefully", "call2"),
        k3_reply("verify final answer works well", "done"),
    ]
    backend = RecordingBackend(_scripted_engine(replies), template, check_render=False)

    async def run() -> dict[str, Any]:
        sid = await backend.create_session("k3-t1")
        msgs: list[dict[str, Any]] = [
            {"role": "user", "content": f"fix bug {O}think{S} ignored prompt words"},
        ]
        for turn_idx in range(3):
            resp = await backend.chat(sid, msgs, {"max_tokens": 128})
            msgs.append(resp["choices"][0]["message"])
            if turn_idx < 2:
                # Tool output deliberately contains literal marker strings; must NOT be counted.
                msgs.append({
                    "role": "tool",
                    "content": f"stdout {O}think{S} fake reasoning inside tool output {C}think{S}",
                })
        return backend.records("k3-t1")

    records = asyncio.run(run())
    turns = turns_from_records(records)
    assert [t.thinking_tokens for t in turns] == [4, 3, 5]

    seg = join_turns(turns, max_response_len=1024)
    finished = FinishedSample(trajectory=_make_trajectory("k3-t1", 1.0), segments=seg, turns=turns)
    sample = agentic_sample(
        _make_prompt_item(), finished, version=1, provenance={"engine": "fake"},
        group_index=0, index=0,
    )
    assert sample["metadata"]["agent_turns"] == 3
    assert sample["metadata"]["thinking_tokens"] == 12


def test_kimi_k31_truncated_inside_think_and_thinking_disabled():
    """Truncated thinking counts all generated tokens; ``thinking=False`` counts 0."""

    t_on = _make_kimi_k31_template(thinking=True)
    tok = t_on.tokenizer
    prompt = tok.encode(f'{O}message role="assistant"{S}{O}think{S}')
    cut_comp = tok._encode_text_piece("still reasoning without close tag", allow_special_tokens=False)
    assert t_on.count_thinking_tokens(prompt, cut_comp) == 5

    t_off = _make_kimi_k31_template(thinking=False)
    off_prompt = t_off.tokenizer.encode(f'{O}message role="assistant"{S}{O}response{S}')
    off_comp = t_off.tokenizer._encode_text_piece(
        f"direct answer{C}response{S}{C}message{S}{K3_STOP}", allow_special_tokens=True,
    )
    assert t_off.count_thinking_tokens(off_prompt, off_comp) == 0


def test_qwen3_multiturn_thinking_tokens_and_prompt_opened_template():
    """Qwen3 single-token markers count generated reasoning only; prompt/tool markers are isolated."""

    tok = _VocabTokenizer(["<|im_start|>", QWEN_STOP, "<think>", "</think>"], role_format="qwen3")
    template = ChatTemplate(TEMPLATES["qwen3"], tok)

    def qwen_reply(thought: str, answer: str) -> tuple[list[int], str]:
        ids = tok.encode(f"<think>{thought}</think>{answer}{QWEN_STOP}")
        return ids, FINISH_STOP

    # Open marker is generated by the policy (loss_mask == 1), close marker is excluded ->
    # 1 (open) + len(thought words): (1+3)=4, (1+2)=3, (1+4)=5 => total 12.
    replies = [
        qwen_reply("first thought tokens", "act1"),
        qwen_reply("second thought", "act2"),
        qwen_reply("final check looks good", "done"),
    ]
    backend = RecordingBackend(_scripted_engine(replies), template, check_render=False)

    async def run() -> dict[str, Any]:
        sid = await backend.create_session("q3-t1")
        msgs: list[dict[str, Any]] = [
            {"role": "user", "content": "solve <think> unclosed marker in user prompt"},
        ]
        for turn_idx in range(3):
            resp = await backend.chat(sid, msgs, {"max_tokens": 128})
            msgs.append(resp["choices"][0]["message"])
            if turn_idx < 2:
                # Tool output contains an unclosed <think>; stop token isolates it from next turn.
                msgs.append({"role": "tool", "content": "tool log <think> not policy tokens"})
        return backend.records("q3-t1")

    records = asyncio.run(run())
    turns = turns_from_records(records)
    assert [t.thinking_tokens for t in turns] == [4, 3, 5]

    seg = join_turns(turns, max_response_len=1024)
    finished = FinishedSample(trajectory=_make_trajectory("q3-t1", 1.0), segments=seg, turns=turns)
    sample = agentic_sample(
        _make_prompt_item(), finished, version=1, provenance={"engine": "fake"},
        group_index=0, index=0,
    )
    assert sample["metadata"]["agent_turns"] == 3
    assert sample["metadata"]["thinking_tokens"] == 12

    # Prompt-opened template (qwen38): <think> is in prompt (mask 0), so only generated body counts.
    tok38 = _VocabTokenizer(["<|im_start|>", QWEN_STOP, "<think>", "</think>"], role_format="qwen38")
    t38 = ChatTemplate(TEMPLATES["qwen38"], tok38)
    prompt38 = tok38.encode(f"<|im_start|>user hi{QWEN_STOP}<|im_start|>assistant <think>")
    comp38 = tok38.encode(f"three thinking words</think>final answer{QWEN_STOP}")
    assert t38.count_thinking_tokens(prompt38, comp38) == 3

    # Disabled thinking via template_kwargs -> 0.
    t_off = ChatTemplate(
        dataclasses.replace(TEMPLATES["qwen3"], template_kwargs={"enable_thinking": False}), tok,
    )
    assert t_off.count_thinking_tokens(prompt38, comp38) == 0


def test_non_thinking_model_records_zero_thinking_tokens():
    """Non-thinking templates (e.g. ``qwen3_2507``) always record 0 thinking tokens."""

    tok = _VocabTokenizer(["<|im_start|>", QWEN_STOP, "<think>", "</think>"], role_format="qwen3_2507")
    template = ChatTemplate(TEMPLATES["qwen3_2507"], tok)
    replies = [
        (tok.encode(f"<think>literal tags in plain model</think>hello{QWEN_STOP}"), FINISH_STOP),
        (tok.encode(f"second turn answer{QWEN_STOP}"), FINISH_STOP),
    ]
    backend = RecordingBackend(_scripted_engine(replies), template, check_render=False)

    async def run() -> dict[str, Any]:
        sid = await backend.create_session("nt-1")
        msgs: list[dict[str, Any]] = [{"role": "user", "content": "hi"}]
        for idx in range(2):
            resp = await backend.chat(sid, msgs, {"max_tokens": 128})
            msgs.append(resp["choices"][0]["message"])
            if idx == 0:
                msgs.append({"role": "user", "content": "next"})
        return backend.records("nt-1")

    records = asyncio.run(run())
    turns = turns_from_records(records)
    assert [t.thinking_tokens for t in turns] == [0, 0]
    seg = join_turns(turns, max_response_len=1024)
    finished = FinishedSample(trajectory=_make_trajectory("nt-1", 1.0), segments=seg, turns=turns)
    sample = agentic_sample(
        _make_prompt_item(), finished, version=1, provenance={"engine": "fake"},
        group_index=0, index=0,
    )
    assert sample["metadata"]["agent_turns"] == 2
    assert sample["metadata"]["thinking_tokens"] == 0


def test_compaction_segments_preserve_per_segment_counts_for_rollout_key_aggregation():
    """CompactionRL parts record per-segment turns & thinking tokens and share one ``rollout_key``."""

    def fake_turn(prompt_len: int, comp_len: int, thinking: int) -> TokenTurn:
        return TokenTurn(
            prompt_ids=tuple(range(1, prompt_len + 1)),
            completion_ids=tuple(range(100, 100 + comp_len)),
            completion_logprobs=tuple([-0.1] * comp_len),
            finish_reason=FINISH_STOP,
            thinking_tokens=thinking,
        )

    # Segment 0: 4 turns, 800 thinking tokens total.
    part0_turns = (
        fake_turn(2, 2, 200),
        fake_turn(4, 2, 200),
        fake_turn(6, 2, 200),
        fake_turn(8, 2, 200),
    )
    # Segment 1: 2 turns, 300 thinking tokens total.
    part1_turns = (
        fake_turn(3, 2, 150),
        fake_turn(5, 2, 150),
    )
    tok0 = TokenSegments((1, 2), (10, 11), (1, 1), (-0.1, -0.1))
    tok1 = TokenSegments((3, 4), (12, 13), (1, 1), (-0.1, -0.1))
    parts = (
        CompactionSegment(turns=part0_turns, tokens=tok0, context_budget=1024, summary_ok=True),
        CompactionSegment(turns=part1_turns, tokens=tok1, context_budget=1024, kept_steps=1),
    )
    finished = FinishedSample(
        trajectory=_make_trajectory("comp-1", 1.0),
        segments=tok1,
        turns=(*part0_turns, *part1_turns),
        parts=parts,
        compacting=True,
    )
    samples = agentic_samples(
        _make_prompt_item(), finished, version=1, provenance={"engine": "fake"},
        group_index=7, index=42,
    )
    assert len(samples) == 2
    assert samples[0]["metadata"]["agent_turns"] == 4
    assert samples[0]["metadata"]["thinking_tokens"] == 800
    assert samples[1]["metadata"]["agent_turns"] == 2
    assert samples[1]["metadata"]["thinking_tokens"] == 300
    # Both segments share group_index and index so rollout_key merges them to 6 turns & 1100 thinking.
    assert samples[0]["group_index"] == samples[1]["group_index"] == 7
    assert samples[0]["index"] == samples[1]["index"] == 42

    # Verify segments_from_records also carries thinking_tokens cleanly.
    raw_records = {
        "sessions": [{
            "samples": [
                {
                    "segment": 0, "token_ids": [1, 2, 3], "loss_mask": [0, 1, 1], "logprobs": [0.0, -0.1, -0.2],
                    "turns": [{"turn": 0, "kind": "action", "prompt_added": (1,), "completion": (2, 3),
                               "logprobs": (-0.1, -0.2), "thinking_tokens": 2}],
                },
                {
                    "segment": 1, "token_ids": [4, 5], "loss_mask": [0, 1], "logprobs": [0.0, -0.3],
                    "turns": [{"turn": 1, "kind": "action", "prompt_added": (4,), "completion": (5,),
                               "logprobs": (-0.3,), "thinking_tokens": 1}],
                },
            ],
        }],
    }
    segs = segments_from_records(raw_records, context_budget=1024)
    assert [t.thinking_tokens for seg in segs for t in seg.turns] == [2, 1]


# --------------------------------------------------------------------------
# Task 3.2 helpers
# --------------------------------------------------------------------------


class _Sample:
    """Minimal Miles-compatible Sample stand-in for reward_pipeline tests."""

    def __init__(
        self,
        reward: float,
        *,
        group_index: int = 0,
        index: int = 0,
        thinking_tokens: int = 0,
        agent_turns: int = 1,
        rollout_id: Any = None,
        response_length: int = 16,
    ) -> None:
        self._reward = float(reward)
        self.group_index = group_index
        self.index = index
        self.rollout_id = rollout_id
        self.response_length = response_length
        self.metadata: dict[str, Any] = {
            "thinking_tokens": thinking_tokens,
            "agent_turns": agent_turns,
        }

    def get_reward_value(self, _args: Any) -> float:
        return self._reward


def _joint_spec(
    shaper_params: dict[str, Any],
    *,
    score_centering: bool = False,
    transform: str = rp.DEFAULT_TRANSFORM,
    reward_binary: bool = False,
) -> AlgorithmSpec:
    shaper = {"name": jp.SHAPER_NAME, **shaper_params}
    if score_centering:
        base = sc.score_centering_spec()
        payload = base.structured_dict()
        payload["advantage"]["reward_postprocess"] = rp.dispatcher_ref().to_dict()
        payload["advantage"]["reward_shapers"] = [shaper]
        return gk.with_pipeline_plugins(AlgorithmSpec.from_dict(payload))
    spec = AlgorithmSpec(advantage={
        "estimator": "grpo",
        "reward_postprocess": rp.dispatcher_ref(),
        "reward_shapers": [shaper],
        "transform": transform,
        "reward_binary": reward_binary,
    })
    return gk.with_pipeline_plugins(spec)


def _pipeline_args(spec: AlgorithmSpec, *, grpo_std_normalization: bool = True) -> SimpleNamespace:
    attrs = gk.runtime_attrs(spec)
    return SimpleNamespace(
        advantage_estimator="grpo",
        rewards_normalization=True,
        grpo_std_normalization=grpo_std_normalization,
        n_samples_per_prompt=4,
        rollout_batch_size=1,
        multi_lora=False,
        **attrs,
    )


# --------------------------------------------------------------------------
# Task 3.2 (a)-(f) tests
# --------------------------------------------------------------------------


def test_a_joint_only_penalty_and_single_axis_zero():
    """(a) Only rollouts exceeding both thinking and turns thresholds are penalized; single-axis outliers get 0."""

    params = {
        "max_penalty": 0.2,
        "min_reward_margin": 1.0,
        "thinking_quantile": 0.25,
        "turns_quantile": 0.25,
        "thinking_slack_ratio": 1.5,
        "turns_slack_ratio": 1.5,
    }
    # 8 successful rollouts in one group:
    # - 5 concise baseline rollouts: (400 thinking, 2 turns)
    # - sample A (idx 5): (2000, 10) -> exceeds both B_think=600 and B_turns=3 -> full penalty 0.2
    # - sample B (idx 6): (2000, 2)  -> high thinking, low turns -> 0 penalty
    # - sample C (idx 7): (400, 10)  -> short thinking, high turns -> 0 penalty
    samples = [
        *[_Sample(1.0, group_index=0, index=i, thinking_tokens=400, agent_turns=2) for i in range(5)],
        _Sample(1.0, group_index=0, index=5, thinking_tokens=2000, agent_turns=10),
        _Sample(1.0, group_index=0, index=6, thinking_tokens=2000, agent_turns=2),
        _Sample(1.0, group_index=0, index=7, thinking_tokens=400, agent_turns=10),
    ]
    spec = _joint_spec(params)
    assert spec.rejections() == []
    assert ("features", jp.SHAPER_NAME) in spec.required_mechanisms()

    args = _pipeline_args(spec)
    shaped = jp.joint_length_turn_penalty(args, samples, [1.0] * len(samples), params)
    assert shaped[:5] == [1.0] * 5
    assert shaped[5] == pytest.approx(0.8)  # sample A penalized by max_penalty=0.2
    assert shaped[6] == pytest.approx(1.0)  # sample B (thinking only) -> 0 penalty
    assert shaped[7] == pytest.approx(1.0)  # sample C (turns only) -> 0 penalty

    # Smooth intermediate value check: e_think = 0.5, e_turns = 0.5 -> penalty = 0.5 * max_penalty.
    mid_penalties = jp.joint_penalty_values(
        [400, 400, 400, 400, 1300, 2000],
        [2, 2, 2, 2, 6, 9],
        [1.0] * 6,
        max_penalty=0.2,
        thinking_quantile=0.25,
        turns_quantile=0.25,
        thinking_slack_ratio=1.5,
        turns_slack_ratio=1.5,
    )
    # Q_think=400 -> B_think=600, H_think=2000 -> e_think(1300) = 700/1400 = 0.5
    # Q_turns=2   -> B_turns=3,   H_turns=9    -> e_turns(6)    = 3/6 = 0.5
    assert mid_penalties[4] == pytest.approx(0.2 * math.sqrt(0.5 * 0.5))
    assert mid_penalties[5] == pytest.approx(0.2)

    # Single-rollout group incurs zero penalty.
    assert jp.joint_penalty_values([2000], [10], [1.0], max_penalty=0.2) == [0.0]


@pytest.mark.parametrize("bad_params,expected_substr", [
    ({"max_penalty": 1.0, "min_reward_margin": 1.0}, "ranking flip"),
    ({"max_penalty": 1.5, "min_reward_margin": 1.0}, "ranking flip"),
    ({"max_penalty": 0.5, "min_reward_margin": 0.5}, "ranking flip"),
    ({"max_penalty": 0.0, "min_reward_margin": 1.0}, "max_penalty must be > 0"),
    ({"max_penalty": -0.1, "min_reward_margin": 1.0}, "max_penalty must be > 0"),
    ({"min_reward_margin": 1.0}, "max_penalty is required"),
    ({"max_penalty": 0.2, "thinking_quantile": 0.0}, "thinking_quantile must be in (0, 1)"),
    ({"max_penalty": 0.2, "turns_quantile": 1.0}, "turns_quantile must be in (0, 1)"),
    ({"max_penalty": 0.2, "thinking_slack_ratio": 0.9}, "thinking_slack_ratio must be >= 1.0"),
    ({"max_penalty": 0.2, "min_turns": 0}, "min_turns must be >= 1"),
    ({"max_penalty": 0.2, "min_thinking_tokens": -1}, "min_thinking_tokens must be >= 0"),
    ({"max_penalty": 0.2, "penalize_only_positive": "yes"}, "penalize_only_positive must be a boolean"),
    ({"max_penalty": 0.2, "bogus": 1}, "unknown parameters"),
])
def test_b_invalid_penalty_and_margin_rejected_before_gpu(bad_params, expected_substr):
    """(b) ``max_penalty >= min_reward_margin`` and malformed parameters are rejected pre-GPU."""

    spec = _joint_spec(bad_params)
    problems = spec.rejections()
    assert problems, f"expected rejection for {bad_params}"
    assert any(expected_substr in p for p in problems), problems


def test_c_legal_max_penalty_never_flips_positive_negative_order():
    """(c) A maximally penalized correct rollout stays strictly above an unpenalized wrong rollout."""

    params = {"max_penalty": 0.2, "min_reward_margin": 1.0}
    samples = [
        _Sample(1.0, group_index=0, index=0, thinking_tokens=200, agent_turns=2),
        _Sample(1.0, group_index=0, index=1, thinking_tokens=200, agent_turns=2),
        _Sample(1.0, group_index=0, index=2, thinking_tokens=2000, agent_turns=12),  # verbose correct
        _Sample(0.0, group_index=0, index=3, thinking_tokens=200, agent_turns=2),    # concise wrong
    ]
    spec = _joint_spec(params)
    assert spec.rejections() == []
    shaped = jp.joint_length_turn_penalty(_pipeline_args(spec), samples, [1.0, 1.0, 1.0, 0.0], params)
    assert shaped[2] == pytest.approx(0.8)
    assert shaped[3] == pytest.approx(0.0)
    assert shaped[2] > shaped[3]

    # With penalize_only_positive=True, verbose wrong rollouts are left at raw reward 0.0.
    pos_only = {**params, "penalize_only_positive": True}
    samples_wrong = [
        _Sample(1.0, group_index=0, index=0, thinking_tokens=200, agent_turns=2),
        _Sample(1.0, group_index=0, index=1, thinking_tokens=200, agent_turns=2),
        _Sample(0.0, group_index=0, index=2, thinking_tokens=2000, agent_turns=12),  # verbose wrong
    ]
    shaped_pos = jp.joint_length_turn_penalty(
        _pipeline_args(_joint_spec(pos_only)), samples_wrong, [1.0, 1.0, 0.0], pos_only,
    )
    assert shaped_pos[2] == pytest.approx(0.0)


def test_d_compatible_with_score_centering_and_standard_grpo(monkeypatch):
    """(d) Works with both ``score_centering`` (``std_normalization=False``) and standard GRPO."""

    params = {"max_penalty": 0.2, "min_reward_margin": 1.0}
    emitted: list[dict[str, Any]] = []
    monkeypatch.setattr(rp, "emit_event", lambda _args, event: emitted.append(event))

    # 1. score_centering (std_normalization=False)
    sc_spec = _joint_spec(params, score_centering=True)
    assert sc_spec.rejections() == []
    assert ("losses", "score_centering") in sc_spec.required_mechanisms()
    assert ("features", jp.SHAPER_NAME) in sc_spec.required_mechanisms()
    sc_samples = [
        _Sample(1.0, group_index=0, index=0, thinking_tokens=300, agent_turns=2),
        _Sample(1.0, group_index=0, index=1, thinking_tokens=300, agent_turns=2),
        _Sample(1.0, group_index=0, index=2, thinking_tokens=300, agent_turns=2),
        _Sample(1.0, group_index=0, index=3, thinking_tokens=2000, agent_turns=10),  # verbose correct
        _Sample(0.0, group_index=0, index=4, thinking_tokens=300, agent_turns=2),    # wrong
    ]
    sc_shaped, sc_adv = rp.post_process(_pipeline_args(sc_spec, grpo_std_normalization=False), sc_samples)
    assert sc_shaped == pytest.approx([1.0, 1.0, 1.0, 0.8, 0.0])
    # Mean is 0.76 -> concise correct +0.24 > verbose correct +0.04 > wrong -0.76
    assert sc_adv[0] == pytest.approx(0.24, abs=1e-5)
    assert sc_adv[3] == pytest.approx(0.04, abs=1e-5)
    assert sc_adv[4] == pytest.approx(-0.76, abs=1e-5)
    assert sc_adv[0] > sc_adv[3] > sc_adv[4]
    assert [s.metadata[rp.RAW_REWARD_METADATA_KEY] for s in sc_samples] == [1.0, 1.0, 1.0, 1.0, 0.0]
    assert emitted and emitted[-1]["event"] == rp.REWARD_SUMMARY_EVENT
    assert emitted[-1]["shaped_samples"] == 1

    # 2. Standard GRPO (policy_loss + grpo_default with std_normalization=True)
    grpo_spec = _joint_spec(params, score_centering=False)
    assert grpo_spec.rejections() == []
    grpo_samples = [
        _Sample(1.0, group_index=0, index=0, thinking_tokens=300, agent_turns=2),
        _Sample(1.0, group_index=0, index=1, thinking_tokens=300, agent_turns=2),
        _Sample(1.0, group_index=0, index=2, thinking_tokens=300, agent_turns=2),
        _Sample(1.0, group_index=0, index=3, thinking_tokens=2000, agent_turns=10),
        _Sample(0.0, group_index=0, index=4, thinking_tokens=300, agent_turns=2),
    ]
    grpo_shaped, grpo_adv = rp.post_process(_pipeline_args(grpo_spec, grpo_std_normalization=True), grpo_samples)
    assert grpo_shaped == pytest.approx([1.0, 1.0, 1.0, 0.8, 0.0])
    assert grpo_adv[0] > grpo_adv[3] > 0.0 > grpo_adv[4]

    # Default off: plain AlgorithmSpec() neither selects the shaper nor requires its mechanism.
    default_spec = AlgorithmSpec()
    assert default_spec.advantage.reward_shapers == ()
    assert ("features", jp.SHAPER_NAME) not in default_spec.required_mechanisms()


@pytest.mark.parametrize("transform", ["maxrl", "mapo"])
def test_e_rejected_with_binary_advantage_transforms(transform):
    """(e) Combining ``joint_length_turn_penalty`` with ``maxrl`` or ``mapo`` is rejected pre-GPU."""

    spec = _joint_spec(
        {"max_penalty": 0.2, "min_reward_margin": 1.0},
        transform=transform,
        reward_binary=True,
    )
    problems = spec.rejections()
    assert any("[seq_adv_binary_overlong]" in p and jp.SHAPER_NAME in p for p in problems), problems


def test_f_compaction_segments_share_identical_shaped_reward_and_advantage(monkeypatch):
    """(f) Multi-segment CompactionRL rollouts aggregate full-trial totals and share shaped reward."""

    monkeypatch.setattr(rp, "emit_event", lambda _args, _event: None)
    params = {"max_penalty": 0.2, "min_reward_margin": 1.0}
    spec = _joint_spec(params, score_centering=True)
    args = _pipeline_args(spec, grpo_std_normalization=False)

    # Group 0 has 4 unique trials:
    # - Trials 0, 1, 2: concise single-segment rollouts (200 thinking, 2 turns)
    # - Trial 3: 2 compaction segments sharing index=3:
    #     seg 0: 4 turns, 800 thinking; seg 1: 2 turns, 300 thinking -> trial totals = 6 turns, 1100 thinking.
    samples = [
        _Sample(1.0, group_index=0, index=0, thinking_tokens=200, agent_turns=2),
        _Sample(1.0, group_index=0, index=1, thinking_tokens=200, agent_turns=2),
        _Sample(1.0, group_index=0, index=2, thinking_tokens=200, agent_turns=2),
        _Sample(1.0, group_index=0, index=3, thinking_tokens=800, agent_turns=4),
        _Sample(1.0, group_index=0, index=3, thinking_tokens=300, agent_turns=2),
    ]
    shaped, adv = rp.post_process(args, samples)
    # Both segments of trial 3 receive the exact same penalty (0.2) -> shaped 0.8 and identical advantage.
    assert shaped[3] == pytest.approx(0.8)
    assert shaped[4] == pytest.approx(0.8)
    assert shaped[3] == shaped[4]
    assert adv[3] == adv[4]
    assert adv[0] > adv[3]

    # Cross-segment joint case: seg 0 alone has high thinking + 1 turn; seg 1 alone has low thinking + 5 turns.
    # Neither segment exceeds both axes on its own, but aggregated trial totals (1100 thinking, 6 turns) do.
    split_axis_samples = [
        _Sample(1.0, group_index=0, index=0, thinking_tokens=200, agent_turns=2),
        _Sample(1.0, group_index=0, index=1, thinking_tokens=200, agent_turns=2),
        _Sample(1.0, group_index=0, index=2, thinking_tokens=200, agent_turns=2),
        _Sample(1.0, group_index=0, index=3, thinking_tokens=1000, agent_turns=1),
        _Sample(1.0, group_index=0, index=3, thinking_tokens=100, agent_turns=5),
    ]
    shaped_split, adv_split = rp.post_process(args, split_axis_samples)
    assert shaped_split[3] == pytest.approx(0.8)
    assert shaped_split[4] == pytest.approx(0.8)
    assert adv_split[3] == adv_split[4]


def test_missing_metadata_warns_and_negative_thinking_tokens_rejected(caplog):
    """Missing thinking/turns metadata warns rather than silently misbehaving; negative TokenTurn is refused."""

    from yeto.rl.agentic import TokenAlignmentError

    with pytest.raises(TokenAlignmentError, match="thinking_tokens"):
        TokenTurn(prompt_ids=(1,), completion_ids=(2,), completion_logprobs=(-0.1,), thinking_tokens=-1)

    bare_samples = [
        SimpleNamespace(group_index=0, index=0, metadata={}),
        SimpleNamespace(group_index=0, index=1, metadata={}),
    ]
    params = {"max_penalty": 0.2, "min_reward_margin": 1.0}
    spec = _joint_spec(params)
    with caplog.at_level("WARNING", logger=jp.__name__):
        shaped = jp.joint_length_turn_penalty(_pipeline_args(spec), bare_samples, [1.0, 0.0], params)
    assert shaped == [1.0, 0.0]
    assert any("missing sample metadata" in rec.message for rec in caplog.records)

