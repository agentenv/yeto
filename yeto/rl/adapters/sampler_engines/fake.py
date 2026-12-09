"""A fake :class:`~yeto.rl.engine.sampler_engine.SamplerEngine` for CPU tests.

Deterministic: the token ids and log-probs of a completion depend only on the
prompt, the sample index and the served version. Faults are injected by
attribute (``expert_matrices``, ``answers``, ``probe_shift``, ``fail_load``).

Heterogeneous simulation (off by default): :func:`fake_identity` builds the
identity of another device family / card / engine, :func:`fake_sampler_fleet`
builds several such engines, and ``logprob_bias`` / ``logprob_noise`` shift the
rollout log-probs of one engine (a source whose numerics drift).
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from yeto.rl.engine.sampler_engine import (
    FINISH_LENGTH,
    FINISH_STOP,
    RELOAD_IN_PLACE,
    RELOAD_RESTART,
    Completion,
    EngineIdentity,
    LoadReport,
    SamplerEngineError,
    SamplingParams,
)

FAKE_IDENTITY = EngineIdentity(engine="fake", engine_version="0", device_family="cpu",
                               card_model="none", precision="bf16", quant_scheme="bf16",
                               topology="tp1")


# device_family -> a representative card (labels only; nothing is checked against them)
FAKE_CARDS = {"cpu": "none", "nvidia": "B300", "amd": "MI355X", "ascend": "910B", "ppu": "PPU"}


def fake_identity(device_family: str = "cpu", card_model: str | None = None, *, engine: str = "fake",
                  engine_version: str = "0", precision: str = "bf16", quant_scheme: str = "bf16",
                  topology: str = "tp1") -> EngineIdentity:
    """The identity of a fake engine on another device family / card. With no
    arguments it is :data:`FAKE_IDENTITY`."""
    card = card_model if card_model is not None else FAKE_CARDS.get(device_family, device_family)
    return EngineIdentity(engine=engine, engine_version=engine_version, device_family=device_family,
                          card_model=card, precision=precision, quant_scheme=quant_scheme, topology=topology)


def _unit(*parts: object) -> float:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


class FakeEngine:
    """In-memory engine. ``answers``: prompt -> greedy answer text (fixed-prompt
    check); other prompts get ``"fake answer"``. ``tokens_for``: response length
    per (prompt, sample index); a completion that reaches ``max_tokens`` ends
    with ``length``."""

    def __init__(self, *, identity: EngineIdentity = FAKE_IDENTITY, max_model_len: int = 4096,
                 in_place: bool = True, expert_matrices: int | None = 36_288,
                 weight_gib: float | None = None, answers: Mapping[str, str] | None = None,
                 tokens_for: Callable[[str, int], int] = lambda prompt, i: 4 + i,
                 token_ids_for: Callable[[str, int, int], list[int]] | None = None,
                 token_reply: Callable[[tuple[int, ...], int], Sequence[int]] | None = None,
                 routed_experts: tuple[int, int, int] | None = None,
                 routed_experts_pad_rows: int = 0,
                 top_logprobs_num: int = 0, fp32_lm_head: bool = False,
                 expert_file_update: bool = False, logprob_bias: float = 0.0,
                 logprob_noise: float = 0.0, sampler_id: str | None = None) -> None:
        """``routed_experts``: ``(num_experts, moe_layers, top_k)`` -> every completion
        carries R3 ids ``uint16[T, moe_layers, top_k]`` drawn below ``num_experts``
        (T = prompt + response - 1; the fake's text prompts count as one token);
        ``routed_experts_pad_rows``: the last rows of that array hold the pad id
        (0xFFFF, positions the engine routed nothing for, as Miles writes -1);
        ``top_logprobs_num``: K top candidates per response token (the sampled
        token first, then K-1 others). ``expert_file_update``: ``load`` applies a
        release the K3.1 way (:mod:`.k31_release`): when the release carries a
        change manifest naming only routed-expert files, the fake takes the expert
        tensors file by file (recorded in ``expert_updates``) instead of a full
        reload; anything else falls back to the full load with the plan's reason.

        ``logprob_bias``: added to every rollout log-prob (and ``score``) this
        engine returns; ``logprob_noise``: plus a deterministic per-token noise
        uniform in ``[-logprob_noise, logprob_noise]``; both clamped at 0. Zero
        (the default) returns the exact log-probs of before. ``sampler_id``
        names this engine as a buffer source (:meth:`provenance`)."""
        self._identity = identity
        self._max_model_len = int(max_model_len)
        self.in_place = bool(in_place)
        self.expert_matrices = expert_matrices
        self.weight_gib = weight_gib
        self.answers = dict(answers or {})
        self.tokens_for = tokens_for
        self.token_ids_for = token_ids_for
        self.token_reply = token_reply  # generate_tokens: (prompt ids, sample index) -> reply ids
        self.token_requests: list[tuple[tuple[tuple[int, ...], ...], SamplingParams, tuple[int, ...]]] = []
        self.probe_shift = 0.0  # added to every score log-prob (a "silently wrong" load)
        self.fail_load: str | None = None  # raise this message on the next load
        self._version: int | None = None
        self.release_dir: Path | None = None
        self.loads: list[tuple[str | None, int]] = []
        self.requests: list[tuple[tuple[str, ...], SamplingParams]] = []
        self.stopped = False
        self.routed_experts_shape = routed_experts
        self.routed_experts_pad_rows = int(routed_experts_pad_rows)
        self.returns_routed_experts = routed_experts is not None
        self.top_logprobs_num = int(top_logprobs_num)
        self.fp32_lm_head = bool(fp32_lm_head)
        self.expert_file_update = bool(expert_file_update)
        self.expert_updates: list[dict] = []  # one record per file-level expert update taken
        self.logprob_bias = float(logprob_bias)
        self.logprob_noise = float(logprob_noise)
        if self.logprob_noise < 0:
            raise ValueError("logprob_noise must be >= 0")
        self.sampler_id = sampler_id

    def provenance(self) -> dict[str, str]:
        """The buffer-entry provenance of this engine (``xhw_guard.source_key`` reads it)."""
        ident = self._identity
        return {"sampler_id": self.sampler_id or f"fake-{ident.device_family}-{ident.card_model}",
                "engine": ident.engine, "engine_version": ident.engine_version,
                "card_model": ident.card_model, "device_family": ident.device_family}

    def _logprob(self, *key: object) -> float:
        """The rollout log-prob of one token: ``-_unit(key)``, shifted when a bias or
        noise is set (the unshifted value is exactly the default one)."""
        value = -_unit(*key)
        if self.logprob_bias == 0.0 and self.logprob_noise == 0.0:
            return value
        if self.logprob_noise:
            value += (2.0 * _unit(*key, "noise") - 1.0) * self.logprob_noise
        return min(value + self.logprob_bias, 0.0)

    def _arrays(self, key: object, ids: Sequence[int], prompt_tokens: int) -> dict:
        """The optional per-token arrays of one completion (constructor doc)."""
        import numpy

        from yeto.rl.engine.buffer_payload import ROUTED_EXPERTS_PAD

        out: dict = {}
        if self.routed_experts_shape is not None:
            experts, layers, top_k = self.routed_experts_shape
            rows = max(prompt_tokens + len(ids) - 1, 0)
            rng = numpy.random.default_rng(int(_unit(key, "experts") * 2**31))
            routed = rng.integers(0, experts, size=(rows, layers, top_k), dtype=numpy.uint16)
            if self.routed_experts_pad_rows > 0 and rows:
                routed[max(rows - self.routed_experts_pad_rows, 0):] = ROUTED_EXPERTS_PAD
            out["routed_experts"] = routed
        if self.top_logprobs_num > 0:
            k = self.top_logprobs_num
            top_ids = numpy.zeros((len(ids), k), dtype=numpy.int32)
            top_vals = numpy.zeros((len(ids), k), dtype=numpy.float32)
            for t, token in enumerate(ids):
                top_ids[t, 0] = int(token)
                top_ids[t, 1:] = [(int(token) + c) % 1000 for c in range(1, k)]
                top_vals[t] = [-_unit(key, t, c) for c in range(k)]
            out["top_logprobs_ids"], out["top_logprobs"] = top_ids, top_vals
        return out

    @property
    def identity(self) -> EngineIdentity:
        return self._identity

    @property
    def max_model_len(self) -> int:
        return self._max_model_len

    def start(self, release_dir: Path | None, version: int) -> LoadReport:
        self.stopped = False
        return self._serve(release_dir, version, RELOAD_RESTART)

    def load(self, release_dir: Path, version: int) -> LoadReport:
        detail = self._expert_file_update(Path(release_dir)) if self.expert_file_update and self.in_place else {}
        return self._serve(release_dir, version, RELOAD_IN_PLACE if self.in_place else RELOAD_RESTART,
                           detail=detail)

    def _expert_file_update(self, release_dir: Path) -> dict:
        """The K3.1 file-level path over a release directory (constructor doc):
        the load record of the sglang-server adapter, ``expert_update`` True with
        the plan's counts, or ``expert_update_fallback`` with the plan's reason."""
        from . import k31_release

        changed = k31_release.changed_files_of(release_dir)
        if changed is None:
            return {"expert_update_fallback": "no_change_manifest"}
        try:
            plan = k31_release.expert_update_plan(release_dir, changed)
        except k31_release.FileSparseUnavailable as error:
            return {"expert_update_fallback": error.reason, "expert_update_fallback_detail": str(error)[:300]}
        record = {"expert_update": True, "files": len(plan.files), "tensors": plan.tensor_count,
                  "experts": plan.expert_count, "layers": sorted(plan.experts)}
        self.expert_updates.append({"release_dir": str(release_dir), **record,
                                    "experts_by_layer": {int(k): list(v) for k, v in plan.experts.items()}})
        return record

    def _serve(self, release_dir: Path | None, version: int, mode: str, *,
               detail: Mapping[str, object] | None = None) -> LoadReport:
        if self.fail_load is not None:
            message, self.fail_load = self.fail_load, None
            raise SamplerEngineError(message)
        self.release_dir = None if release_dir is None else Path(release_dir)
        self._version = int(version)
        self.loads.append((None if release_dir is None else str(release_dir), int(version)))
        return LoadReport(reload_mode=mode, pause_s=0.0, detail=dict(detail or {}))

    def served_version(self) -> int | None:
        return self._version

    def generate(self, prompts: Sequence[str], sampling: SamplingParams) -> list[list[Completion]]:
        if self._version is None or self.stopped:
            raise SamplerEngineError("fake engine is not serving")
        self.requests.append((tuple(prompts), sampling))
        out = []
        for prompt in prompts:
            group = []
            for i in range(int(sampling.n)):
                if prompt in self.answers:
                    text = self.answers[prompt]
                    ids = [ord(c) for c in text][: sampling.max_tokens]
                else:
                    length = int(self.tokens_for(prompt, i))
                    ids = (self.token_ids_for(prompt, i, length) if self.token_ids_for
                           else [int(_unit(prompt, i, k) * 1000) for k in range(length)])
                    ids = ids[: sampling.max_tokens]
                    text = "fake answer"
                finish = FINISH_LENGTH if len(ids) >= sampling.max_tokens else FINISH_STOP
                logprobs = tuple(self._logprob(prompt, i, k, self._version) for k in range(len(ids)))
                group.append(Completion(token_ids=tuple(ids), logprobs=logprobs, text=text,
                                        finish_reason=finish, **self._arrays((prompt, i), ids, 1)))
            out.append(group)
        return out

    def generate_tokens(self, prompts: Sequence[Sequence[int]], sampling: SamplingParams, *,
                        stop_token_ids: Sequence[int] = ()) -> list[list[Completion]]:
        """Token-id prompts. The reply is ``token_reply(prompt, i)`` cut at the
        first stop token (kept) and at ``max_tokens``; text is left empty, so a
        caller must decode the ids itself (as the records proxy does)."""
        if self._version is None or self.stopped:
            raise SamplerEngineError("fake engine is not serving")
        stops = {int(t) for t in stop_token_ids}
        keyed = [tuple(int(t) for t in p) for p in prompts]
        self.token_requests.append((tuple(keyed), sampling, tuple(sorted(stops))))
        out = []
        for prompt in keyed:
            group = []
            for i in range(int(sampling.n)):
                reply = (list(self.token_reply(prompt, i)) if self.token_reply
                         else [int(_unit(prompt, i, k) * 1000) for k in range(int(self.tokens_for(str(prompt), i)))])
                ids: list[int] = []
                for token in reply[: sampling.max_tokens]:
                    ids.append(int(token))
                    if token in stops:
                        break
                finish = FINISH_STOP if (ids and ids[-1] in stops) or len(ids) < sampling.max_tokens else FINISH_LENGTH
                logprobs = tuple(self._logprob(prompt, i, k, self._version) for k in range(len(ids)))
                group.append(Completion(token_ids=tuple(ids), logprobs=logprobs, text="",
                                        finish_reason=finish, prompt_token_ids=prompt,
                                        **self._arrays((prompt, i), ids, len(prompt))))
            out.append(group)
        return out

    def generate_tokens_stream(
        self,
        prompts: Sequence[Sequence[int]],
        sampling: SamplingParams,
        *,
        stop_token_ids: Sequence[int] = (),
        on_delta: Callable[[Sequence[int]], None] | None = None,
    ) -> list[list[Completion]]:
        """Stream token-id completions one token at a time via ``on_delta`` and
        return the exact same :class:`Completion` list as :meth:`generate_tokens`."""
        out = self.generate_tokens(prompts, sampling, stop_token_ids=stop_token_ids)
        if on_delta is not None and out and out[0]:
            for tid in out[0][0].token_ids:
                on_delta((tid,))
        return out

    def score(self, prompt: str, continuation: str) -> list[float]:
        if self._version is None:
            raise SamplerEngineError("fake engine is not serving")
        return [self._logprob(prompt, continuation, k) - self.probe_shift for k in range(len(continuation))]

    def loaded_expert_matrices(self) -> int | None:
        return self.expert_matrices

    def weight_gib_per_card(self) -> float | None:
        return self.weight_gib

    def stop(self) -> None:
        self.stopped = True


def fake_sampler_fleet(sources: Sequence[Mapping[str, object]], **common: object) -> dict[str, FakeEngine]:
    """Several fake engines, one per source: each mapping holds ``sampler_id`` and
    optionally ``device_family``, ``card_model``, ``engine``, ``engine_version``,
    ``logprob_bias``, ``logprob_noise``; ``common`` goes to every :class:`FakeEngine`."""
    fleet: dict[str, FakeEngine] = {}
    for spec in sources:
        spec = dict(spec)
        sid = str(spec.pop("sampler_id"))
        if sid in fleet:
            raise ValueError(f"duplicate sampler_id {sid!r}")
        ident = {k: spec.pop(k) for k in ("device_family", "card_model", "engine", "engine_version") if k in spec}
        fleet[sid] = FakeEngine(identity=fake_identity(**ident), sampler_id=sid, **spec, **common)
    return fleet
