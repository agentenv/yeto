"""Framework-neutral agentic task, verdict and trajectory.

The yeto core only knows these types.  A harness (Harbor today) turns an
:class:`AgentTask` into a :class:`TrialVerdict`; the outer layer
(``yeto.rl.agentic.runner``) classifies the verdict into an :class:`Outcome`;
a backend adapter (Miles agent function, verl ``HarborAgentLoop``) turns the
result into its own sample type.  Nothing here imports Harbor, Miles or verl.
"""

from __future__ import annotations

import enum
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from yeto.rl.version_spans import WeightVersionSpans, check_version_spans

_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,255}\Z")


def is_safe_id(value: Any) -> bool:
    return isinstance(value, str) and _SAFE_ID.fullmatch(value) is not None


_TASK_KEYS = frozenset({
    "task_id", "instance_id", "agent", "agent_name", "provider", "backend", "agent_version", "model_name",
    "agent_timeout_s", "agent_timeout_sec", "verifier_timeout_s", "verifier_timeout_sec", "wall_clock_s",
    "max_seq_len", "trajectory_id", "abort_timeout_without_verifier", "agent_template",
})


def _extra_metadata(row: Mapping[str, Any]) -> dict[str, Any]:
    extra = {}
    for key, value in row.items():
        if key in _TASK_KEYS or not isinstance(key, str):
            continue
        try:
            json.dumps(value, allow_nan=False)
        except (TypeError, ValueError, OverflowError):
            continue  # Backend rows can also carry local, non-JSON objects.
        extra[key] = value
    return extra


def _mixed_agent(names: Sequence[str], seed: int, task_id: str, metadata: Mapping[str, Any]) -> str:
    """Use only the task and seed so retries and every trial in a group agree."""
    digest = hashlib.sha256(f"{seed}:{task_id}".encode()).digest()
    index = int.from_bytes(digest, "big")
    agent = names[index % len(names)]
    if agent == "pi" and (metadata.get("is_alpine") or task_id.startswith("tt_go__")
                          or task_id == "lcb__cve-2025-32440"):
        others = [name for name in names if name != "pi"]
        if others:
            agent = others[index % len(others)]
    return agent


class Outcome(str, enum.Enum):
    """How a trajectory ended, from the trainer's point of view.

    * ``OK``: the verifier gave a verdict; train on it.
    * ``POLICY_LIMIT``: the policy hit its own budget (agent timeout, sequence
      or context length).  A trainable negative: reward is the verifier's if it
      ran, else 0.
    * ``ABORTED``: infrastructure failed (sandbox, verifier, sampler endpoint,
      unknown error).  No verdict exists, so the sample must never be trained
      on as a 0 reward; the backend drops it (Miles: ``Sample.Status.ABORTED``).
    """

    OK = "ok"
    POLICY_LIMIT = "policy_limit"
    ABORTED = "aborted"


@dataclass(frozen=True)
class AgentBudget:
    """Per-trajectory limits the harness enforces; ``None`` = harness default."""

    agent_timeout_s: float | None = None
    wall_clock_s: float = 7200.0
    max_seq_len: int | None = None
    verifier_timeout_s: float | None = None

    def __post_init__(self) -> None:
        if self.agent_timeout_s is not None and not self.agent_timeout_s > 0:
            raise ValueError("agent_timeout_s must be positive")
        if self.verifier_timeout_s is not None and not self.verifier_timeout_s > 0:
            raise ValueError("verifier_timeout_s must be positive")
        if not self.wall_clock_s > 0:
            raise ValueError("wall_clock_s must be positive")
        if self.agent_timeout_s is not None and self.agent_timeout_s >= self.wall_clock_s:
            raise ValueError("agent_timeout_s must be below wall_clock_s (the outer cap)")
        if self.max_seq_len is not None and self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")


@dataclass(frozen=True)
class AgentTask:
    """One agentic sample: which task, which agent, which sandbox provider.

    ``task_id`` names a task directory under the harness's task root (Harbor
    task format); ``agent`` is a harness agent name (``codex``, ``terminus-2``);
    ``agent_version`` pins the agent build (``None`` = harness default, which
    for Harbor's codex agent means ``@latest`` -- avoid that in training).
    """

    task_id: str
    agent: str
    provider: str
    agent_version: str | None = None
    model_name: str = "model"
    budget: AgentBudget = field(default_factory=AgentBudget)
    trajectory_id: str | None = None
    abort_timeout_without_verifier: bool = False
    agent_template: str | None = None
    extra_metadata: Mapping[str, Any] = field(default_factory=dict, compare=False, hash=False)

    def __post_init__(self) -> None:
        if not isinstance(self.abort_timeout_without_verifier, bool):
            raise ValueError("abort_timeout_without_verifier must be a boolean")
        for name in ("task_id", "agent", "provider"):
            value = getattr(self, name)
            if not is_safe_id(value):
                raise ValueError(f"AgentTask.{name} is not a safe identifier: {value!r}")

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any], *, defaults: Mapping[str, Any] | None = None,
                     harness_mix: Sequence[str] | None = None, harness_mix_seed: int = 42) -> "AgentTask":
        """Build from a data row (``instance_id`` is accepted as Miles' name for ``task_id``)."""
        def normalized(values: Mapping[str, Any]) -> dict[str, Any]:
            result = {k: v for k, v in values.items() if v is not None}
            for alias, key in (("backend", "provider"), ("agent_timeout_sec", "agent_timeout_s"),
                               ("verifier_timeout_sec", "verifier_timeout_s")):
                if alias in result:
                    result.setdefault(key, result[alias])
            metadata = result.get("metadata")
            if isinstance(metadata, Mapping) and metadata.get("agent_template") is not None:
                result.setdefault("agent_template", metadata["agent_template"])
            return result

        base, overrides = normalized(defaults or {}), normalized(row)
        merged = {**base, **overrides}
        task_id = merged.get("task_id", merged.get("instance_id"))
        extra = _extra_metadata(row)
        agent_name = merged.get("agent", merged.get("agent_name"))
        if harness_mix and "agent" not in overrides and isinstance(task_id, str):
            agent_name = _mixed_agent(harness_mix, harness_mix_seed, task_id, extra)
        agent = _optional_float(merged.get("agent_timeout_s"))
        verifier = _optional_float(merged.get("verifier_timeout_s"))
        wall = float(merged.get("wall_clock_s", AgentBudget.wall_clock_s))
        raised_timeout = any(
            key in overrides and float(overrides[key]) > float(base.get(key, 0))
            for key in ("agent_timeout_s", "verifier_timeout_s")
        )
        if "wall_clock_s" not in overrides and ("wall_clock_s" not in base or raised_timeout):
            wall = max(wall, (agent or 0) + (verifier or 0) + 600)
        budget = AgentBudget(
            agent_timeout_s=agent,
            verifier_timeout_s=verifier,
            wall_clock_s=wall,
            max_seq_len=_optional_int(merged.get("max_seq_len")),
        )
        return cls(
            task_id=task_id,
            agent=agent_name,
            provider=merged.get("provider"),
            agent_version=merged.get("agent_version"),
            model_name=str(merged.get("model_name", "model")),
            budget=budget,
            trajectory_id=merged.get("trajectory_id"),
            agent_template=merged.get("agent_template"),
            abort_timeout_without_verifier=merged.get("abort_timeout_without_verifier", False),
            extra_metadata=extra,
        )


@dataclass(frozen=True)
class TrialVerdict:
    """What a harness reports for one trial, before yeto classifies it.

    ``rewards`` is the verifier's output and the only source of reward
    (trust boundary); ``None`` means the verifier never produced a result.
    ``exception_type`` is the harness's exception class name, if any.
    """

    rewards: Mapping[str, float] | None
    exception_type: str | None = None
    exception_message: str = ""
    timings_s: Mapping[str, float] = field(default_factory=dict)
    agent_metrics: Mapping[str, Any] = field(default_factory=dict)
    trial_dir: str | None = None


@dataclass(frozen=True, slots=True)
class PromptPrefix(Sequence[int]):
    """Read-only view of one prompt in a recorder's immutable token stream."""

    source: tuple[int, ...] = field(repr=False)
    end: int

    def __post_init__(self):
        if not isinstance(self.source, tuple) or not 0 <= self.end <= len(self.source):
            raise ValueError("prompt prefix is outside its token stream")

    def __len__(self):
        return self.end

    def __iter__(self):
        from itertools import islice
        return islice(self.source, self.end)

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(self.end)
            if step < 0:
                return self.source[:self.end][key]
            return self.source[start:stop:step]
        pos = key if key >= 0 else self.end + key
        if not 0 <= pos < self.end:
            raise IndexError(key)
        return self.source[pos]


@dataclass(frozen=True)
class TokenTurn:
    """One model call as the token recorder saw it (prompt rendered by the sampler).

    ``policy_version`` and ``provenance`` (the sampler source record,
    ``Provenance.to_record()``) are what the recorder knows about the call;
    None when it does not record them.  ``finish_reason``: the engine's reason
    (``stop`` / ``length``; ``length`` = the call hit its token cap).
    ``policy_error``: the policy's own failure the recorder saw after this
    call: a malformed reply (e.g. a tool call that is not valid JSON) or a
    conversation that no longer fits the context (``context_full: ...``).
    The tokens were sampled and are kept; the agent got an error.
    """

    prompt_ids: tuple[int, ...] | PromptPrefix
    completion_ids: tuple[int, ...]
    completion_logprobs: tuple[float, ...]
    policy_version: int | None = None
    provenance: Mapping[str, str] | None = None
    finish_reason: str | None = None
    policy_error: str | None = None
    # Rollout arrays of the engine (None when it returned none): top-K
    # log-probs ``[len(completion), K]`` (ids / values) and R3 routed experts
    # ``[len(prompt) + len(completion) - 1, L_moe, top_k]`` (the engine's rows
    # for every position of the call, as a single-turn sample's).
    # ``routed_experts_cut``: the recorder kept only the leading rows (its
    # training window, ``RecordingBackend.r3_response_len``).
    completion_top_ids: Any = field(default=None, compare=False)
    completion_top_logprobs: Any = field(default=None, compare=False)
    routed_experts: Any = field(default=None, compare=False)
    routed_experts_cut: bool = field(default=False, compare=False)
    # generated (loss_mask == 1) tokens inside the template's reasoning block (0 for non-thinking models)
    thinking_tokens: int = 0
    weight_version_spans: WeightVersionSpans = ()

    def __post_init__(self) -> None:
        if self.weight_version_spans:
            check_version_spans(self.weight_version_spans, len(self.completion_ids), TokenAlignmentError)
        if isinstance(self.thinking_tokens, bool) or self.thinking_tokens < 0:
            raise TokenAlignmentError(f"thinking_tokens must be a non-negative integer, got {self.thinking_tokens!r}")
        if (self.completion_top_ids is None) != (self.completion_top_logprobs is None):
            raise TokenAlignmentError("turn top-K ids and log-probs come together")
        if self.completion_top_ids is not None:
            import numpy

            ids, vals = numpy.asarray(self.completion_top_ids), numpy.asarray(self.completion_top_logprobs)
            if ids.ndim != 2 or ids.shape != vals.shape or ids.shape[0] != len(self.completion_ids):
                raise TokenAlignmentError(f"turn top-K {ids.shape}/{vals.shape} does not cover "
                                          f"{len(self.completion_ids)} completion tokens")
        if self.routed_experts is not None:
            rows = len(self.prompt_ids) + len(self.completion_ids) - 1
            shape = getattr(self.routed_experts, "shape", None)
            fits = shape is not None and len(shape) == 3 and (
                0 < shape[0] < rows if self.routed_experts_cut else shape[0] == rows)
            if not fits:
                raise TokenAlignmentError(f"turn routed experts {shape} do not cover {rows} positions")
        if len(self.completion_ids) != len(self.completion_logprobs):
            raise TokenAlignmentError(
                f"turn has {len(self.completion_ids)} completion tokens but "
                f"{len(self.completion_logprobs)} logprobs")
        if not all(math.isfinite(lp) and lp <= 0.0 for lp in self.completion_logprobs):
            raise TokenAlignmentError("completion logprobs must be finite and <= 0")


class TokenAlignmentError(ValueError):
    """Recorded tokens do not form one consistent token stream.

    ``turn``/``position``: the call whose prompt broke the stream and the first
    differing token index; ``stream``/``prompt``: the recorded stream and that
    call's prompt ids (for the loss report's decoded context; may be None)."""

    def __init__(self, message: str, *, turn: int | None = None, position: int | None = None,
                 stream: Sequence[int] | None = None, prompt: Sequence[int] | None = None) -> None:
        super().__init__(message)
        self.turn, self.position = turn, position
        self.stream = None if stream is None else tuple(stream)
        self.prompt = None if prompt is None else tuple(prompt)


@dataclass(frozen=True)
class TokenSegments:
    """A whole trajectory as one prompt + one response with a loss mask.

    ``response_mask`` is 1 for tokens the policy generated and 0 for tokens the
    environment appended (tool output, next user message).  Logprobs of
    mask-0 tokens are 0.0 placeholders and never enter the loss.
    """

    prompt_ids: tuple[int, ...]
    response_ids: tuple[int, ...]
    response_mask: tuple[int, ...]
    response_logprobs: tuple[float, ...]
    truncated: bool = False
    # ``[len(response), K]``; mask-0 rows hold id -1 / log-prob -inf (Miles' fill
    # between turns). R3 ``[len(prompt) + len(response) - 1, L_moe, top_k]``:
    # the last turn's rows, which cover the whole stream as a single-turn
    # sample's cover prompt and response (Miles' turn merge keeps the last too).
    response_top_ids: Any = field(default=None, compare=False)
    response_top_logprobs: Any = field(default=None, compare=False)
    routed_experts: Any = field(default=None, compare=False)
    # calls whose prompt did not extend the stream and restarted it (``join_turns(rebase=True)``):
    # the earlier completions became mask-0 context; every trained token is still the sampled one
    rebased_turns: int = field(default=0, compare=False)
    # mask-1 tokens those restarts turned into context (their gradient is lost)
    rebase_dropped_tokens: int = field(default=0, compare=False)
    # One list of exact (absolute start, absolute end, version) spans per retained call.
    weight_version_calls: tuple[WeightVersionSpans, ...] = field(default=(), compare=False)

    def __post_init__(self) -> None:
        n = len(self.response_ids)
        if len(self.response_mask) != n or len(self.response_logprobs) != n:
            raise TokenAlignmentError(
                f"response ids/mask/logprobs lengths differ: {n}/"
                f"{len(self.response_mask)}/{len(self.response_logprobs)}")
        if any(m not in (0, 1) for m in self.response_mask):
            raise TokenAlignmentError("response_mask must hold only 0 and 1")


@dataclass(frozen=True)
class AgentTrajectory:
    """The classified result of one agentic sample, backend-neutral."""

    task: AgentTask
    outcome: Outcome
    reward: float
    reason: str
    verdict: TrialVerdict | None
    policy_version: int | None = None
    tokens: TokenSegments | None = None
    # Metrics the outer layer adds, also without a verdict (suspension counters).
    extra_metrics: Mapping[str, Any] = field(default_factory=dict)
    # The message of a harness exception that aborted the trial without a verdict (raw:
    # an event redacts and shortens it, agentic_round); never in the sample metadata.
    error_detail: str = ""

    def to_metadata(self) -> dict[str, Any]:
        """Flat, JSON-safe fields a backend sample can carry."""
        verdict = self.verdict
        return {
            OUTCOME_KEY: self.outcome.value,
            "reward": self.reward,
            "outcome_reason": self.reason,
            "policy_version": self.policy_version,
            "eval_report": dict(verdict.rewards or {}) if verdict else {},
            "agent_metrics": {**(dict(verdict.agent_metrics) if verdict else {}),
                              **(dict(verdict.timings_s) if verdict else {}),
                              **dict(self.extra_metrics)},
            "trial_dir": verdict.trial_dir if verdict else None,
        }


OUTCOME_KEY = "yeto_agent_outcome"


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _optional_int(value: Any) -> int | None:
    return None if value is None else int(value)
