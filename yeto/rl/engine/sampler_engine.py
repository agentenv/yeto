"""The ``SamplerEngine`` port: one interface for every inference engine a
sampler island drives (rl-hetero-sampler-engines).

The sampler island's loop, buffer writer, reward call and release follower are
engine-neutral. Everything that depends on the engine (process start, HTTP API,
weight reload, vendor patches and environment) lives in an adapter that
implements :class:`SamplerEngine`. Adapters: ``sglang-server`` (PPU, stage 1)
and ``vllm-server`` (vllm-ascend on 910B, stage 2; upstream vLLM on CUDA / ROCm), in
:mod:`yeto.rl.adapters.sampler_engines`. Tests use
:class:`yeto.rl.adapters.sampler_engines.fake.FakeEngine`.

The port has four kinds of operation:

* ``load(release_dir, version)``: serve the weights of a release. The adapter
  reloads in place or restarts the engine; :class:`LoadReport` says which and
  how long the engine did not serve (``reload_mode``, ``pause_s``);
* ``generate(prompts, sampling)``: ``sampling.n`` completions per prompt, each
  with the per-token log-probabilities the engine sampled from;
* ``score(prompt, continuation)``: teacher-forced log-probabilities of a fixed
  continuation (the post-load log-prob probe, :mod:`.sampler_checks`);
* introspection for the post-load checks: ``served_version()``,
  ``loaded_expert_matrices()``, ``weight_gib_per_card()``.

Who uses it: :class:`yeto.rl.engine.sampler_checks.PortReleaseLoader` (the
``PolicyFollower`` load hook) and :mod:`yeto.rl.engine.engine_sampler`
(the island's round). A records proxy can wrap a ``SamplerEngine``
and forward every call; the port has no hidden state the proxy must copy.

Sampling parameters are the same for every source of a run (A-INF 5, a
guard): :class:`SamplingParams` is built once from the run config, and
:meth:`SamplingParams.check` refuses repetition penalties, which change the
behavior distribution away from the model's own distribution.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from yeto.rl.version_spans import WeightVersionSpans, check_version_spans

# finish_reason of a completion. ``loop_abort``: the island cut a repeating
# completion (:mod:`.loop_guard`); the kept tokens are unchanged.
FINISH_STOP = "stop"
FINISH_LENGTH = "length"
FINISH_LOOP_ABORT = "loop_abort"
FINISH_REASONS = (FINISH_STOP, FINISH_LENGTH, FINISH_LOOP_ABORT)

# reload_mode of a LoadReport.
RELOAD_IN_PLACE = "in_place"
RELOAD_RESTART = "restart"
RELOAD_MODES = (RELOAD_IN_PLACE, RELOAD_RESTART)

# Neutral values of the repetition penalties (no change to the distribution).
NEUTRAL_PENALTIES = {"repetition_penalty": 1.0, "frequency_penalty": 0.0, "presence_penalty": 0.0}

# score_centering (Miles ``--loss-type score_centering``) takes the sampled token's
# log-prob and the top-K log-probs as the behavior distribution q, at the trainer's
# fixed sampling (temperature 1, top_p 1, no top-k). vLLM returns raw log-probs
# (before temperature, penalties, top-p / top-k), SGLang the temperature-scaled ones
# before the top-p / top-k cut, penalties included (``SGLANG_RETURN_ORIGINAL_LOGPROB``
# drops the temperature). At any other sampling, or with either log-prob mode switch,
# q is not the distribution the tokens were sampled from: the gradient is wrong while
# every metric looks normal.
SCORE_CENTERING_SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": -1}
NO_TOP_K = (-1, 0)  # top_k values that set no top-k limit (vLLM and SGLang)
LOGPROBS_MODE_FLAG = "--logprobs-mode"  # vLLM: which log-probs the server returns
SGLANG_ORIGINAL_LOGPROB_ENV = "SGLANG_RETURN_ORIGINAL_LOGPROB"
TRUE_ENV_VALUES = ("1", "true", "yes", "on")


def score_centering_sampling_problems(sampling: Mapping[str, Any]) -> list[str]:
    """Why ``sampling`` (:class:`SamplingParams` fields; an absent or null field is
    the default) is not the sampling score_centering's behavior distribution holds
    at: temperature 1, top_p 1, top_k -1 / 0, neutral penalties ([] when it is)."""
    out = []
    for name, want in (("temperature", 1.0), ("top_p", 1.0), *NEUTRAL_PENALTIES.items()):
        value = sampling.get(name)
        if value is None:
            continue
        try:
            same = not isinstance(value, bool) and float(value) == want
        except (TypeError, ValueError):
            same = False
        if not same:
            out.append(f"sampling.{name} {value!r} (needs {want:g})")
    top_k = sampling.get("top_k")
    if top_k is not None:
        try:
            same = not isinstance(top_k, bool) and float(top_k) in NO_TOP_K
        except (TypeError, ValueError):
            same = False
        if not same:
            out.append(f"sampling.top_k {top_k!r} (needs -1 or 0: no top-k limit)")
    return out


def score_centering_logprob_mode_problems(extra_args: Sequence[Any] = (),
                                          env: Mapping[str, Any] | None = None) -> list[str]:
    """The log-prob mode switches in an engine's ``extra_args`` / environment that make
    the returned log-probs another distribution than the one sampled from: vLLM
    ``--logprobs-mode`` (any value; its default ``raw_logprobs`` is what the
    score_centering sampling needs) and a true ``SGLANG_RETURN_ORIGINAL_LOGPROB``."""
    out = []
    for arg in extra_args or ():
        flag = str(arg).split("=", 1)[0].replace("_", "-")
        if flag == LOGPROBS_MODE_FLAG:
            out.append(f"vLLM {LOGPROBS_MODE_FLAG} in extra_args ({arg!r})")
            break
    value = (env or {}).get(SGLANG_ORIGINAL_LOGPROB_ENV)
    if value is not None and str(value).strip().lower() in TRUE_ENV_VALUES:
        out.append(f"{SGLANG_ORIGINAL_LOGPROB_ENV}={value}")
    return out


class SamplerEngineError(RuntimeError):
    """An engine call failed (start, load, generate, score)."""


class EngineUnavailable(SamplerEngineError):
    """The engine did not serve the call: no connection, a timeout or an HTTP 5xx
    (``status``: the HTTP status, 0 when nothing answered). ``non_delivery`` is
    True only when the request was definitively not delivered to the remote
    engine (Pre-Dispatch: connect failure / timeout, pool or proxy failure before
    dispatch, detached adapter, or explicit pre-dispatch proxy rejection); it
    defaults to False (Post-Dispatch: request may have reached the engine) so
    healthy-engine ``request_retries`` never replay expensive prefills on
    ambiguous failures. A request the engine refused (HTTP 4xx, a malformed
    answer) stays a plain :class:`SamplerEngineError`."""

    def __init__(self, message: str, *, status: int = 0, non_delivery: bool = False) -> None:
        super().__init__(message)
        self.status = int(status)
        self.non_delivery = bool(non_delivery)


class StreamAbortedAfterEmit(SamplerEngineError):
    """A streaming generation failed or was aborted after at least one content
    delta was already emitted to the client.

    Callers (``EnginePool``, ``TurnSwitch``, ``RecordingBackend``) must not
    silently replay this call on another engine or after a weight switch, and
    must not record any partial turn."""

    def __init__(self, message: str, *, cause: BaseException | None = None) -> None:
        super().__init__(message)
        self.cause = cause
        self.emitted_to_client = True


class SamplingConfigError(ValueError):
    """The sampling parameters are not allowed for a rollout (guard)."""


@dataclass(frozen=True)
class SamplingParams:
    """Sampling parameters of one run, identical for every sampler source.

    ``max_tokens`` comes from the task config, never from an adapter default:
    a source with a lower limit would truncate more and bias the per-source
    reward (A-INF 5.1). ``allow_penalties`` must be set explicitly (and is
    written to the tape) to use a non-neutral penalty."""

    max_tokens: int
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1  # -1: no top-k limit
    n: int = 1
    seed: int | None = None
    stop: tuple[str, ...] = ()
    repetition_penalty: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    allow_penalties: bool = False

    def check(self) -> "SamplingParams":
        if int(self.max_tokens) < 1:
            raise SamplingConfigError(f"max_tokens must be >= 1, got {self.max_tokens}")
        if int(self.n) < 1:
            raise SamplingConfigError(f"n must be >= 1, got {self.n}")
        if not self.allow_penalties:
            changed = {name: getattr(self, name) for name, neutral in NEUTRAL_PENALTIES.items()
                       if float(getattr(self, name)) != neutral}
            if changed:
                raise SamplingConfigError(
                    f"rollout sampling sets {changed}; repetition penalties change the behavior "
                    "distribution and engines differ in whether the returned log-probs include "
                    "them. Use the loop guard (finish_reason loop_abort) instead, or set "
                    "allow_penalties explicitly (recorded in the tape)")
        return self

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["stop"] = list(self.stop)
        return out

    def digest(self) -> str:
        """Short digest of the parameters; equal on every source of a run."""
        text = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    def replace(self, **changes: Any) -> "SamplingParams":
        return SamplingParams(**{**{f.name: getattr(self, f.name) for f in fields(self)}, **changes})


@dataclass(frozen=True)
class Completion:
    """One completion: response tokens, the log-probability of each sampled
    token (same length), the response text and why it ended.
    ``prompt_token_ids``: the prompt as the engine tokenized it (empty when the
    engine does not return it; the trainer then tokenizes the prompt text).
    ``weight_version``: the oldest policy version that produced a token of this
    completion. Only an engine that updates its weights during a generation
    (:func:`updates_during_generation`) sets it; None: the version the engine
    served for the whole round. ``final_weight_version``: the newest such
    version (the version served when the completion ended); equal to
    ``weight_version`` unless an update came in while it was generating, so
    its tokens' log-probs come from more than one version."""

    token_ids: tuple[int, ...]
    logprobs: tuple[float, ...]
    text: str
    finish_reason: str
    prompt_token_ids: tuple[int, ...] = ()
    weight_version: int | None = None
    final_weight_version: int | None = None
    # R3: the experts the engine routed each token to, ``uint16[T, L_moe, top_k]``
    # over prompt + response - 1 positions (the Miles convention; None: the
    # engine does not return them). Original expert ids, not local slots.
    routed_experts: Any = field(default=None, compare=False, repr=False)
    # score_centering: the top-K candidate ids and their log-probs at every
    # response position, ``int32[T_resp, K]`` and ``float32[T_resp, K]``.
    top_logprobs_ids: Any = field(default=None, compare=False, repr=False)
    top_logprobs: Any = field(default=None, compare=False, repr=False)
    # (start, end, version), half-open offsets within the sampled completion.
    weight_version_spans: WeightVersionSpans = ()

    def __post_init__(self) -> None:
        if self.weight_version_spans:
            check_version_spans(self.weight_version_spans, len(self.token_ids), SamplerEngineError)
            versions = [v for _, _, v in self.weight_version_spans]
            object.__setattr__(self, "weight_version", min(versions))
            object.__setattr__(self, "final_weight_version", max(versions))
        if len(self.token_ids) != len(self.logprobs):
            raise SamplerEngineError(f"completion has {len(self.token_ids)} tokens but "
                                     f"{len(self.logprobs)} log-probs")
        if self.finish_reason not in FINISH_REASONS:
            raise SamplerEngineError(f"unknown finish_reason {self.finish_reason!r} "
                                     f"(known: {FINISH_REASONS})")
        if (self.top_logprobs_ids is None) != (self.top_logprobs is None):
            raise SamplerEngineError("top_logprobs_ids and top_logprobs come together")
        if self.top_logprobs is not None:
            ids, vals = self.top_logprobs_ids, self.top_logprobs
            if tuple(ids.shape) != tuple(vals.shape) or ids.ndim != 2 or ids.shape[0] != len(self.token_ids):
                raise SamplerEngineError(f"top log-probs of shape {tuple(vals.shape)} (ids {tuple(ids.shape)}) "
                                         f"for {len(self.token_ids)} response tokens; expected [T_resp, K]")
        if self.routed_experts is not None and self.routed_experts.ndim != 3:
            raise SamplerEngineError(f"routed_experts has {self.routed_experts.ndim} dims, expected "
                                     "[T, L_moe, top_k]")

    def cut(self, keep: int) -> "Completion":
        """The completion's first ``keep`` response tokens, with every per-token
        array cut the same way (the loop guard). The routed experts cover the
        prompt too: ``len(prompt) + keep - 1`` rows stay when the prompt length is
        known, else the array is dropped (its row for the prompt is unknown)."""
        keep = int(keep)
        end = len(self.token_ids[:keep])
        spans = tuple((a, min(b, end), v) for a, b, v in self.weight_version_spans if a < end)
        if not end and self.weight_version_spans:
            spans = ((0, 0, self.weight_version_spans[0][2]),)
        experts = self.routed_experts
        if experts is not None:
            rows = len(self.prompt_token_ids) + keep - 1 if self.prompt_token_ids else None
            experts = None if rows is None else experts[:max(rows, 0)]
        return Completion(
            token_ids=self.token_ids[:keep], logprobs=self.logprobs[:keep], text=self.text,
            finish_reason=self.finish_reason, prompt_token_ids=self.prompt_token_ids,
            weight_version=self.weight_version, final_weight_version=self.final_weight_version,
            weight_version_spans=spans,
            routed_experts=experts,
            top_logprobs_ids=None if self.top_logprobs_ids is None else self.top_logprobs_ids[:keep],
            top_logprobs=None if self.top_logprobs is None else self.top_logprobs[:keep])


@dataclass(frozen=True)
class LoadReport:
    """What one ``load`` did. ``pause_s``: seconds the engine served no request."""

    reload_mode: str
    pause_s: float
    detail: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.reload_mode not in RELOAD_MODES:
            raise SamplerEngineError(f"unknown reload_mode {self.reload_mode!r}")


@dataclass(frozen=True)
class EngineIdentity:
    """The source facts of an engine (the provenance of its samples).

    ``precision``: the weight precision class (``bf16``, ``w4a8``, ``mxfp4``...);
    ``quant_scheme``: the release scheme the engine serves (``bf16`` for trained
    weights; else the ``derived_from.scheme`` of a derived release);
    ``topology``: the parallel layout of one engine instance (``tp8``, ``dp8``,
    ``tp4``...)."""

    engine: str
    engine_version: str
    device_family: str
    card_model: str
    precision: str
    quant_scheme: str
    topology: str


@runtime_checkable
class SamplerEngine(Protocol):
    """The port (module doc). Every method may raise :class:`SamplerEngineError`."""

    @property
    def identity(self) -> EngineIdentity: ...

    @property
    def max_model_len(self) -> int:
        """Prompt plus response token limit of the served model."""
        ...

    def start(self, release_dir: Path | None, version: int) -> LoadReport:
        """Start the engine on a release (None: the base weights it was configured with)."""
        ...

    def load(self, release_dir: Path, version: int) -> LoadReport:
        """Serve the weights of ``release_dir`` as policy ``version``."""
        ...

    def served_version(self) -> int | None:
        """The policy version the engine serves (None: not started)."""
        ...

    def generate(self, prompts: Sequence[str], sampling: SamplingParams) -> list[list[Completion]]:
        """``sampling.n`` completions for each prompt, in prompt order."""
        ...

    def score(self, prompt: str, continuation: str) -> list[float]:
        """Teacher-forced log-probabilities of the continuation tokens."""
        ...

    def loaded_expert_matrices(self) -> int | None:
        """Quantized routed-expert matrices the engine loaded (None: it cannot tell)."""
        ...

    def weight_gib_per_card(self) -> float | None:
        """Weight memory per card after the load (None: it cannot tell)."""
        ...

    def stop(self) -> None:
        """Stop the engine (idempotent)."""
        ...


def updates_during_generation(engine: Any) -> bool:
    """Optional capability: the engine loads new weights while a generation runs
    (attribute ``updates_during_generation``, default False). Such an engine sets
    ``Completion.weight_version`` on every completion, so each sample carries the
    version that produced it (the trainer's staleness gate and importance weights
    use it). Declared by ``sglang-server`` with ``live_update`` (pause, update
    from disk, continue)."""
    return getattr(engine, "updates_during_generation", False) is True


def routes_calls(engine: Any) -> bool:
    """Optional capability: the engine routes each call to one of several engines
    (attribute ``routes_calls``, default False; :class:`~.engine_pool.EnginePool`).
    Such an engine takes ``generate_tokens(..., affinity=<key>)`` (calls with one key
    stay on one engine while it is up) and has ``generate_tokens_routed`` (the
    completions with the :class:`~.engine_pool.Route` of the call) and
    ``forget(key)``. Any other engine is called without these keywords: a single
    engine's ``generate_tokens`` does not take them."""
    return getattr(engine, "routes_calls", False) is True


def returns_routed_experts(engine: Any) -> bool:
    """Optional capability: the engine returns the experts it routed each token
    to (R3; attribute ``returns_routed_experts``, default False). Declared by
    ``sglang-server`` and upstream ``vllm-server`` (platform cuda / rocm) with
    ``return_routed_experts``; vllm-ascend, R3 off and the fake engine do not, and
    their samples carry ``provenance.routed_experts`` ``"false"`` so a trainer that
    needs R3 refuses them early."""
    return getattr(engine, "returns_routed_experts", False) is True


def top_logprobs_num(engine: Any) -> int:
    """Optional capability: the top-K candidates per response token the engine
    returns (attribute ``top_logprobs_num``, default 0 = none)."""
    try:
        return max(0, int(getattr(engine, "top_logprobs_num", 0) or 0))
    except (TypeError, ValueError):
        return 0


def version_fields(engine: Any, sampling: SamplingParams) -> dict[str, Any]:
    """``engine.version_fields`` of every sample (score_centering checks them
    against the trainer's ``--rollout-temperature/top-p/top-k`` and fp32 head):
    the engine's ``fp32_lm_head`` attribute (default False) and the run's
    sampling parameters."""
    return {"fp32_lm_head": getattr(engine, "fp32_lm_head", False) is True,
            "temperature": float(sampling.temperature), "top_p": float(sampling.top_p),
            "top_k": int(sampling.top_k)}


def version_fields_mismatch(have: Mapping[str, Any], want: Mapping[str, Any]) -> list[str]:
    """The sampling fields of a sample's ``engine.version_fields`` (``have``) that differ
    from the trainer's (``want``: ``temperature``, ``top_p``, ``top_k``); top_k -1 and
    0 both mean no limit. A field missing or unreadable in ``have`` differs."""
    out = []
    for name in ("temperature", "top_p", "top_k"):
        if name not in want:
            continue
        value = have.get(name)
        try:
            got = float(value)
            ref = float(want[name])
            same = not isinstance(value, bool) and (got == ref or (name == "top_k" and got in NO_TOP_K
                                                                   and ref in NO_TOP_K))
        except (TypeError, ValueError):
            same = False
        if not same:
            out.append(f"{name} {value!r} (trainer {want[name]!r})")
    return out


def completion_version(completion: Completion, served: int, *, live: bool) -> int:
    """The behavior version of one completion: the round's served version, or the
    completion's own on an engine that updates during a generation (it must give
    one)."""
    if not live:
        if completion.weight_version not in (None, served):
            raise SamplerEngineError(f"completion of v{completion.weight_version} in a round served "
                                     f"at v{served}; the engine does not update during a generation")
        return served
    if completion.weight_version is None:
        raise SamplerEngineError("an engine that updates during a generation must give each "
                                 "completion its weight_version")
    return int(completion.weight_version)


@runtime_checkable
class TokenSamplerEngine(SamplerEngine, Protocol):
    """Optional capability: generate from prompt token ids.

    The records proxy renders the chat template once and sends the ids, so the
    engine never re-tokenizes the prompt and the recorded prompt tokens are the
    tokens the engine conditioned on. ``stop_token_ids``: ids that end a turn in
    the served chat template; an adapter returns the stop token in
    ``token_ids`` when the engine reports it (the proxy handles both cases)."""

    def generate_tokens(self, prompts: Sequence[Sequence[int]], sampling: SamplingParams, *,
                        stop_token_ids: Sequence[int] = ()) -> list[list[Completion]]:
        """``sampling.n`` completions for each token-id prompt, in prompt order."""
        ...


@runtime_checkable
class StreamingSamplerEngine(TokenSamplerEngine, Protocol):
    """Optional capability: stream completion token ids incrementally as chunks
    arrive from the engine.

    ``on_delta`` is invoked synchronously on the engine call thread with each
    newly generated batch of response token ids. Returns the exact same final
    :class:`Completion` structure as :meth:`TokenSamplerEngine.generate_tokens`
    (including complete ``token_ids``, ``logprobs``, ``top_logprobs_ids``,
    ``top_logprobs``, ``routed_experts``, ``prompt_token_ids``, ``finish_reason``
    and weight versions)."""

    def generate_tokens_stream(
        self,
        prompts: Sequence[Sequence[int]],
        sampling: SamplingParams,
        *,
        stop_token_ids: Sequence[int] = (),
        on_delta: Callable[[Sequence[int]], None] | None = None,
    ) -> list[list[Completion]]:
        """Stream ``sampling.n`` completions for each token-id prompt."""
        ...


def supports_streaming(engine: Any) -> bool:
    """Whether ``engine`` can safely serve incremental streaming generations.

    Respects an explicit boolean ``supports_streaming`` attribute (used by
    adapters or wrappers such as ``VllmServerEngine`` when R3 streaming is not
    enabled, ``EnginePool``, and ``TurnSwitch``); otherwise checks
    :class:`StreamingSamplerEngine`."""
    declared = getattr(engine, "supports_streaming", None)
    if isinstance(declared, bool):
        return declared
    return isinstance(engine, StreamingSamplerEngine)


# ---------------------------------------------------------------------- provenance
UNKNOWN = "unknown"


@dataclass(frozen=True)
class Provenance:
    """The source of a buffer entry (rl-hetero-sampler-engines).

    Data only: it never enters ``algorithm_sha256`` or the session contract
    hash. The behavior policy version stays in the entry's ``behavior_version``.
    An entry written before this field exists reads as :meth:`unknown`."""

    device_family: str
    card_model: str
    engine: str
    engine_version: str
    precision: str
    quant_scheme: str
    topology: str = UNKNOWN
    sampler_id: str = UNKNOWN
    sampling_digest: str = UNKNOWN
    # "true" / "false": whether the samples carry R3 routed experts (:func:`returns_routed_experts`)
    routed_experts: str = UNKNOWN

    # The per-source metrics group by these fields (A-INF 4.1).
    KEY_FIELDS = ("device_family", "card_model", "engine", "engine_version", "precision",
                  "topology")

    @classmethod
    def unknown(cls) -> "Provenance":
        return cls(*([UNKNOWN] * 6))

    def returns_routed_experts(self) -> bool | None:
        """True / False when the source said whether it returns R3 routed experts, else None."""
        return {"true": True, "false": False}.get(self.routed_experts)

    @classmethod
    def of(cls, identity: EngineIdentity, *, sampler_id: str, sampling: SamplingParams,
           routed_experts: bool | None = None) -> "Provenance":
        return cls(device_family=identity.device_family, card_model=identity.card_model,
                   engine=identity.engine, engine_version=identity.engine_version,
                   precision=identity.precision, quant_scheme=identity.quant_scheme,
                   topology=identity.topology, sampler_id=str(sampler_id),
                   sampling_digest=sampling.digest(),
                   routed_experts=UNKNOWN if routed_experts is None else str(bool(routed_experts)).lower())

    @classmethod
    def from_record(cls, record: Mapping[str, Any] | None) -> "Provenance":
        """The provenance of an index record field; missing or partial -> ``unknown``."""
        if not isinstance(record, Mapping):
            return cls.unknown()
        names = [f.name for f in fields(cls)]
        return cls(**{name: str(record.get(name, UNKNOWN)) for name in names})

    def to_record(self) -> dict[str, str]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def key(self) -> str:
        """The grouping key as one string, ``family/card/engine@version/precision/topology``."""
        return (f"{self.device_family}/{self.card_model}/{self.engine}@{self.engine_version}/"
                f"{self.precision}/{self.topology}")
