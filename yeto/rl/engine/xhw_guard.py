"""Per-source guard of the train/rollout log-prob mismatch (opt-in, ``YETO_RL_XHW_GUARD``).

A buffer trainer trains on groups from several sampler shards, possibly on different
hardware and engines (NC MI355X vLLM next to B300 SGLang). With
``rollout_logprobs_as_old`` the rollout log-probs are the IS denominator, so a source
whose numerics drift biases the update. Miles reports the mismatch only per step
(``train_rollout_logprob_abs_diff``, ``train_rollout_kl``, ``sc_is_clipped``); this module

* names each group's **source** (``sampler_id`` + engine + engine version + card, from
  the buffer entry's provenance) -- :func:`source_key`; a group whose turns an engine
  pool routed (provenance ``engines``, ``agentic_round`` module doc) has one source per
  engine (``<sampler_id>@<engine id>``, :func:`engine_source_key`) and its tokens are
  split over them by the tokens each engine generated (:func:`split_tokens`): the
  attribution below then solves per engine. Every per-group action goes by the group's
  main engine, the one that generated most of it (:func:`group_source`): a quarantine
  passes a several-engine group over only when its main engine is quarantined, a
  downweight scales only the groups whose main engine it is, and the rollout-side stats
  and group counts are its. The readers report the groups by group source
  (``buffer_source_groups``) and the guard's ``would_empty_batch`` counts them the same
  way. With prompt-group affinity routing enabled (``EnginePool(..., group_affinity=True)``,
  the default when ``AgenticRound`` passes ``group_key``), each prompt group's trials
  concentrate on a single primary engine (spilling over only when the primary crosses its
  in-flight / token watermark or goes down), so distinct groups land on distinct engines
  and the share matrix stays well-conditioned (condition number near 1.0, well below
  ``max_cond``) allowing ``quarantine`` to act within a few windows. Only when group
  affinity is disabled or heavy overflow spreads every group evenly across engines does
  the share matrix become nearly collinear (held as ``collinear``, warn only). An engine
  that is the main engine of no group is never acted on in effect, whatever its estimate;
* attributes the step values to the sources by their token share: a step from one
  source is exact; a mixed window is solved by least squares over the trailing steps
  (:class:`SourceAttribution`);
* judges each source against warn / act limits on a trailing window and returns an
  action per source (:class:`XhwGuard`): ``warn`` only, or ``quarantine`` (the reader
  passes its groups over for ``quarantine_rounds`` rounds, then lets one probe round
  through), ``downweight`` (its groups' advantages scaled by ``weight``; exact only
  without GRPO std normalization), or ``stop`` (the driver raises).
* acts only on what it can attribute: a mixed (non-exact) estimate acts only when the
  window's share matrix has full rank, a condition number <= ``max_cond``, two or more
  residual degrees of freedom, and the estimate minus ``confidence_z`` standard errors
  is still over the limit; a mixed clip-only trip needs abs_diff or KL over too; a
  quarantine that would leave no live source is not applied. Each of these is
  reported as a warn with ``held`` [{metric, reason, ...}].

Rollout-side statistics that need no trainer pass (sampled-token log-prob, top-K head
mass, non-finite values) are computed per source at read time (:func:`rollout_stats`):
an engine whose kernels break shows there one round before the trainer sees it.

Switching ``rollout_logprobs_as_old`` off is not a fallback for score centering: its
loss reads ``rollout_log_probs`` and the rollout top-K directly (Miles
``score_centering_loss.py``), the recomputed old log-probs only add a diagnostic.

``YETO_RL_XHW_GUARD=warn_abs_diff=0.10,act_abs_diff=0.15,warn_kl=0.03,act_kl=0.06,
warn_clip=0.01,act_clip=0.03,window=3,min_rounds=2,action=quarantine,quarantine_rounds=8,
weight=0.5,max_cond=20,confidence_z=2`` (every key optional; ``1``/``on`` = defaults). Unset: nothing changes.
Readers: the Miles buffer reader (every action) and the verl buffer trainer's feed
(``adapters/verl/buffer_feed.py``: warn, quarantine, stop; downweight is refused there).
A launch over several device families gets a preflight warning advising this switch
(``launch_preflight.xhw_family_advice``); it is never turned on for you.

Import-light: no torch, no Miles (numpy only inside :func:`rollout_stats` and a mixed
window's identifiability check).
"""

from __future__ import annotations

import math
import os
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

# a several-engine group's buffer entry provenance (engine_provenance module doc)
from .engine_provenance import ENGINE_MIGRATIONS, ENGINES  # noqa: F401

ENV = "YETO_RL_XHW_GUARD"
SCHEMA = "yeto-xhw-guard-v1"
UNKNOWN = "unknown"
# Step metrics this guard reads (Miles names; with or without the "train/" prefix)
METRICS = {"abs_diff": "train_rollout_logprob_abs_diff", "kl": "train_rollout_kl", "clip": "sc_is_clipped"}
ACTIONS = ("warn", "quarantine", "downweight", "stop")
SEP = "|"
# residual degrees of freedom a mixed (non-exact) estimate needs before it may act
MIN_DOF = 2
# floor of a mixed solve's per-step residual noise, as a fraction of the warn limit
# (measured healthy MI355X step-to-step spread of abs_diff: ~0.01 = 0.1 x warn)
NOISE_FLOOR = 0.1


class XhwGuardConfigError(ValueError):
    pass


class XhwGuardStop(RuntimeError):
    """A source crossed the act limits with ``action=stop``."""


OFF_VALUES = ("", "0", "off", "false")  # the guard is off (unset counts too)
FLOAT_KEYS = frozenset({f"{lvl}_{m}" for lvl in ("warn", "act") for m in METRICS}
                       | {"weight", "max_cond", "confidence_z"})
INT_KEYS = frozenset({"window", "min_rounds", "quarantine_rounds"})


def parse_spec(raw: str | None) -> dict[str, Any] | None:
    """A ``YETO_RL_XHW_GUARD`` value as its keys (``{}``: the defaults); None when the
    guard is off. The breaker registry reads the same value through it
    (``yeto.breakers.layers.trainer``)."""
    raw = (raw or "").strip()
    if raw in OFF_VALUES:
        return None
    if raw in ("1", "on", "true"):
        return {}
    values: dict[str, Any] = {}
    for part in raw.split(","):
        key, eq, value = part.strip().partition("=")
        if not eq or key not in FLOAT_KEYS | INT_KEYS | {"action"}:
            raise XhwGuardConfigError(f"{ENV}={raw!r}: unknown or malformed {part!r}")
        try:
            values[key] = float(value) if key in FLOAT_KEYS else int(value) if key in INT_KEYS else value
        except ValueError:
            raise XhwGuardConfigError(f"{ENV}={raw!r}: bad value in {part!r}") from None
    return values


def source_key(provenance: Mapping[str, Any] | None, shard: str | None = None) -> str:
    """``sampler_id|engine|engine_version|card_model`` of a buffer entry (``unknown`` parts
    for entries without provenance; ``shard`` stands in for a missing sampler id)."""
    p = dict(provenance or {})
    sampler = str(p.get("sampler_id") or UNKNOWN)
    if sampler == UNKNOWN:
        sampler = shard or UNKNOWN
    parts = (sampler, p.get("engine"), p.get("engine_version"), p.get("card_model"))
    return SEP.join(str(x) if x not in (None, "") else UNKNOWN for x in parts)


def _engine_tokens(provenance: Mapping[str, Any] | None) -> dict[str, int]:
    """{engine id: generated tokens > 0} of a several-engine group (empty otherwise)."""
    engines = (provenance or {}).get(ENGINES) if isinstance(provenance, Mapping) else None
    if not isinstance(engines, Mapping):
        return {}
    out = {}
    for engine_id, entry in engines.items():
        try:
            tokens = int((entry or {}).get("tokens", 0))
        except (TypeError, ValueError, AttributeError):
            continue
        if tokens > 0:
            out[str(engine_id)] = tokens
    return out


def engine_source_key(provenance: Mapping[str, Any] | None, engine_id: str, shard: str | None = None) -> str:
    """The source of one engine of a several-engine group: :func:`source_key` with the
    engine's own engine / engine version / card and ``<sampler_id>@<engine id>``."""
    p = dict(provenance or {})
    entry = (p.get(ENGINES) or {}).get(engine_id) or {}
    p.update({k: entry[k] for k in ("engine", "engine_version", "card_model") if entry.get(k)})
    sampler, rest = source_key(p, shard).split(SEP, 1)
    return f"{sampler}@{str(engine_id).replace(SEP, '_')}{SEP}{rest}"


def split_tokens(provenance: Mapping[str, Any] | None, tokens: int, shard: str | None = None) -> dict[str, int]:
    """A group's ``tokens`` by source: all to :func:`source_key`, or for a several-engine
    group split over its engines by the tokens each generated (whole tokens, largest
    remainder; they add up to ``tokens``)."""
    engines = _engine_tokens(provenance)
    if not engines:
        return {source_key(provenance, shard): int(tokens)}
    total = sum(engines.values())
    exact = {engine_id: int(tokens) * n / total for engine_id, n in sorted(engines.items())}
    whole = {engine_id: math.floor(x) for engine_id, x in exact.items()}
    rest = int(tokens) - sum(whole.values())
    for engine_id in sorted(exact, key=lambda e: (whole[e] - exact[e], e))[:max(rest, 0)]:
        whole[engine_id] += 1
    return {engine_source_key(provenance, engine_id, shard): n for engine_id, n in whole.items()}


def group_sources(provenance: Mapping[str, Any] | None, shard: str | None = None) -> list[str]:
    """Every source of a group: its engines' (:func:`engine_source_key`), or its one
    :func:`source_key`."""
    engines = _engine_tokens(provenance)
    if not engines:
        return [source_key(provenance, shard)]
    return [engine_source_key(provenance, engine_id, shard) for engine_id in sorted(engines)]


def group_source(provenance: Mapping[str, Any] | None, shard: str | None = None) -> str:
    """The one source a group's per-group bookkeeping goes to: :func:`source_key`, or
    the engine that generated most of a several-engine group (ties: the lowest id)."""
    engines = _engine_tokens(provenance)
    if not engines:
        return source_key(provenance, shard)
    top = min(engines, key=lambda engine_id: (-engines[engine_id], engine_id))
    return engine_source_key(provenance, top, shard)


def source_fields(key: str) -> dict[str, str]:
    parts = (key.split(SEP) + [UNKNOWN] * 4)[:4]
    return dict(zip(("sampler_id", "engine", "engine_version", "card_model"), parts))


def step_value(train_metrics: Mapping[str, Any], name: str) -> float | None:
    for key in (name, f"train/{name}"):
        value = train_metrics.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            return float(value)
    return None


# ------------------------------------------------------------------ rollout-side stats
def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def rollout_stats(samples: Iterable[Mapping[str, Any]], *, low_head_mass: float = 0.9) -> dict[str, float]:
    """Per-source rollout-side numbers of a set of buffer samples (no trainer needed).

    ``tokens``; ``sampled_lp_mean`` (mean sampled-token log-prob = minus a cross-entropy
    estimate); ``head_mass_mean`` (mean of sum(exp(top-K)) over tokens with top-K);
    ``low_head_mass_frac`` (tokens whose top-K mass is below ``low_head_mass``);
    ``nonfinite`` (non-finite sampled log-probs; the -inf pads of the top-K are not counted)."""
    import numpy as np

    tokens = nonfinite = head_tokens = low = 0
    lp_sum = mass_sum = 0.0
    for sample in samples:
        lps = sample.get("rollout_log_probs")
        if lps is not None and len(lps):
            lp = np.asarray(lps, dtype=np.float64).reshape(-1)
            ok = np.isfinite(lp)
            tokens += int(ok.sum())
            nonfinite += int((~ok).sum())
            lp_sum += float(lp[ok].sum())
        top = sample.get("rollout_top_logprobs")
        if top is not None and len(top):
            t = np.asarray(top, dtype=np.float64)
            if t.ndim == 2:
                mass = np.where(np.isfinite(t), np.exp(np.minimum(t, 0.0)), 0.0).sum(-1)
                head_tokens += int(mass.shape[0])
                mass_sum += float(mass.sum())
                low += int((mass < low_head_mass).sum())
    return {"tokens": float(tokens), "nonfinite": float(nonfinite),
            "sampled_lp_mean": lp_sum / tokens if tokens else math.nan,
            "head_mass_mean": mass_sum / head_tokens if head_tokens else math.nan,
            "low_head_mass_frac": low / head_tokens if head_tokens else math.nan}


# ------------------------------------------------------------------ attribution
def _solve(rows: Sequence[tuple[Mapping[str, float], float]], sources: Sequence[str]) -> dict[str, float]:
    """Non-negative least squares of ``value = sum_s share_s * x_s`` (small: a few
    sources). Sources the rows cannot separate get the value of the rows they appear in;
    such values are never acted on (:func:`_identifiability`)."""
    n = len(sources)
    index = {s: i for i, s in enumerate(sources)}
    a = [[0.0] * n for _ in range(n)]
    b = [0.0] * n
    for shares, value in rows:
        vec = [0.0] * n
        for s, w in shares.items():
            vec[index[s]] = w
        for i in range(n):
            b[i] += vec[i] * value
            for j in range(n):
                a[i][j] += vec[i] * vec[j]
    active = list(range(n))
    x = [0.0] * n
    for _ in range(n):  # active-set: drop variables that come out negative
        m = len(active)
        mat = [[a[i][j] for j in active] + [b[i]] for i in active]
        ok = True
        for c in range(m):  # Gauss-Jordan with partial pivoting
            p = max(range(c, m), key=lambda r: abs(mat[r][c]))
            if abs(mat[p][c]) < 1e-12:
                ok = False
                break
            mat[c], mat[p] = mat[p], mat[c]
            for r in range(m):
                if r != c:
                    f = mat[r][c] / mat[c][c]
                    for k in range(c, m + 1):
                        mat[r][k] -= f * mat[c][k]
        if not ok:
            break
        sol = {active[c]: mat[c][m] / mat[c][c] for c in range(m)}
        neg = [i for i, v in sol.items() if v < 0]
        if not neg:
            x = [sol.get(i, 0.0) for i in range(n)]
            return {s: x[index[s]] for s in sources}
        active = [i for i in active if i not in neg]
        if not active:
            break
    # rank deficient: each source gets the share-weighted mean of the rows it is in
    out = {}
    for s in sources:
        num = den = 0.0
        for shares, value in rows:
            w = shares.get(s, 0.0)
            num += w * value
            den += w
        out[s] = num / den if den else math.nan
    return out


def _identifiability(rows: Sequence[tuple[Mapping[str, float], float]], sources: Sequence[str],
                     solved: Mapping[str, float], max_cond: float) -> tuple[str | None, dict[str, Any], dict[str, float]]:
    """Whether a mixed window can name each source, and how sure the estimate is.

    Returns ``(reason, diagnostics, se)``: ``reason`` is ``None`` when the design matrix
    (rows x sources, token shares) has full column rank, a condition number (columns
    scaled to unit norm) at most ``max_cond`` and at least ``MIN_DOF`` residual degrees
    of freedom (one is too few: a residual that is small by chance passes noise); else ``rank_deficient`` / ``collinear`` / ``no_residual_dof``. ``se`` is the
    least-squares standard error of each source's estimate (inf when unidentifiable)."""
    import numpy as np

    n = len(sources)
    index = {s: i for i, s in enumerate(sources)}
    x = np.zeros((len(rows), n))
    y = np.zeros(len(rows))
    for r, (shares, value) in enumerate(rows):
        for s, w in shares.items():
            x[r, index[s]] = w
        y[r] = value
    norms = np.linalg.norm(x, axis=0)
    xs = x / np.where(norms > 0, norms, 1.0)
    sv = np.linalg.svd(xs, compute_uv=False) if x.size else np.zeros(0)
    rank = int((sv > 1e-9 * (sv[0] if sv.size else 1.0)).sum()) if sv.size else 0
    cond = float(sv[0] / sv[-1]) if sv.size == n and sv.size and sv[-1] > 0 else math.inf
    dof = len(rows) - n
    diag = {"rank": rank, "sources": n, "rows": len(rows), "cond": cond}
    inf = {s: math.inf for s in sources}
    if rank < n:
        return "rank_deficient", diag, inf
    if not cond <= max_cond:
        return "collinear", diag, inf
    if dof < MIN_DOF:
        return "no_residual_dof", diag, inf
    beta = np.array([solved[s] for s in sources])
    resid = y - x @ beta
    diag["residual_rms"] = math.sqrt(float(resid @ resid) / dof)
    unit = np.linalg.inv(x.T @ x)
    # few residual degrees of freedom estimate the noise poorly: widen by Student's t.
    # se = residual_rms * se_unit; the guard floors residual_rms (a residual small by
    # chance must not make a noisy solve look sure)
    t = _T975.get(dof, 1.96) / 1.96
    return None, diag, {s: t * math.sqrt(max(float(unit[i, i]), 0.0)) for s, i in index.items()}


# two-sided 95% Student-t quantiles by degrees of freedom (normal beyond 10)
_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


@dataclass
class SourceAttribution:
    """Trailing window of (token shares, step value) rows for one metric.

    A window with several sources keeps at least ``sources + MIN_DOF`` rows, so a
    mixed solve always has a residual to judge its own confidence by."""

    window: int = 3
    max_cond: float = 20.0
    rows: deque = field(default_factory=deque)

    def add(self, shares: Mapping[str, float], value: float) -> None:
        self.rows.append((dict(shares), float(value)))
        while len(self.rows) > max(1, self.window):
            n = len({s for sh, _ in self.rows for s in sh})
            if n > 1 and len(self.rows) <= n + MIN_DOF:
                break
            self.rows.popleft()

    def estimate(self) -> dict[str, dict[str, Any]]:
        """{source: {"value", "exact" (1 when a single-source step of the window names
        it), "rounds", "identifiable", "se", "se_unit", "reason", "design"}}. A mixed (non-exact) estimate is
        ``identifiable`` only when the window separates every source (see
        :func:`_identifiability`); ``se`` is its standard error (0 for exact)."""
        sources = sorted({s for shares, _ in self.rows for s in shares})
        if not sources:
            return {}
        rows = list(self.rows)
        solved = _solve(rows, sources)
        mixed = any(len(shares) > 1 for shares, _ in rows)
        reason, diag, se_unit = _identifiability(rows, sources, solved, self.max_cond) if mixed else (None, {}, {})
        out = {}
        for s in sources:
            alone = [v for shares, v in rows if set(shares) == {s}]
            seen = sum(1 for shares, _ in rows if shares.get(s, 0.0) > 0)
            value = sum(alone) / len(alone) if alone else solved[s]
            out[s] = {"value": value, "exact": 1.0 if alone else 0.0, "rounds": float(seen),
                      "identifiable": bool(alone) or reason is None,
                      "se_unit": 0.0 if alone else se_unit.get(s, 0.0),
                      "se": 0.0 if alone else se_unit.get(s, 0.0) * diag.get("residual_rms", math.inf),
                      "reason": None if alone else reason, "design": diag}
        return out


# ------------------------------------------------------------------ policy
@dataclass(frozen=True)
class Limits:
    abs_diff: float
    kl: float
    clip: float


@dataclass
class XhwGuard:
    """Judges every source each round; see the module doc for the env syntax.

    Defaults (measured, Kimi-K3.1-Pro, rollout top-128, R3 on, step 1 = pure numerics):
    B300 SGLang -> B300 Megatron abs_diff 0.023-0.028 / KL 0.0013-0.0016; MI355X vLLM
    ``amd-article`` -> B300 abs_diff 0.076-0.099 / KL 0.015-0.020 / clipfrac 0.40-0.55%.
    warn sits above the MI355X band (0.10 / 0.03 / 1%), act at about 2x it."""

    warn: Limits = Limits(0.10, 0.03, 0.01)
    act: Limits = Limits(0.15, 0.06, 0.03)
    window: int = 3
    min_rounds: int = 2
    action: str = "quarantine"
    quarantine_rounds: int = 8
    weight: float = 0.5
    # a mixed (non-exact) estimate acts only when the window separates the sources
    # (condition number of the share matrix <= max_cond) and its lower bound
    # value - confidence_z * se is over the act limit; else it only warns
    max_cond: float = 20.0
    confidence_z: float = 2.0
    _attr: dict[str, SourceAttribution] = field(default_factory=dict, init=False)
    _state: dict[str, dict[str, Any]] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if self.action not in ACTIONS:
            raise XhwGuardConfigError(f"{ENV}: action must be one of {ACTIONS}")
        if self.window < 1 or self.min_rounds < 1 or self.quarantine_rounds < 1 or not 0 < self.weight <= 1:
            raise XhwGuardConfigError(f"{ENV}: needs window, min_rounds, quarantine_rounds >= 1 and 0 < weight <= 1")
        for name in ("abs_diff", "kl", "clip"):
            w, a = getattr(self.warn, name), getattr(self.act, name)
            if not (0 < w <= a):
                raise XhwGuardConfigError(f"{ENV}: needs 0 < warn_{name} <= act_{name}")
        if not (self.max_cond >= 1 and self.confidence_z >= 0):
            raise XhwGuardConfigError(f"{ENV}: needs max_cond >= 1 and confidence_z >= 0")
        self._attr = {m: SourceAttribution(self.window, self.max_cond) for m in METRICS}

    @classmethod
    def from_env(cls, environ: Mapping[str, str] = os.environ) -> "XhwGuard | None":
        values = parse_spec(environ.get(ENV))
        if values is None:
            return None
        base = cls.__dataclass_fields__
        limits = {lvl: Limits(*(values.pop(f"{lvl}_{m}", getattr(base[lvl].default, m)) for m in METRICS))
                  for lvl in ("warn", "act")}
        return cls(**limits, **values)

    # ---------------------------------------------------------------- per round
    def observe(self, rollout_id: int, source_tokens: Mapping[str, float],
                train_metrics: Mapping[str, Any], *,
                source_groups: Mapping[str, int] | None = None) -> dict[str, Any]:
        """Record one trained step; returns the ``rl_xhw_mismatch`` event fields:
        per-source estimates, level (ok/warn/act), the action now in force, and
        ``actions`` {source: {"action", "until_round"/"weight"}} for the reader.

        ``source_groups``: the round's trained groups by group source
        (:func:`group_source`, the reader's ``source_groups``), the rule the readers
        quarantine by. A quarantine of ``s`` is held (``would_empty_batch``) when no
        group of the round has a group source other than ``s`` that is not
        quarantined already; without it, when no other source had tokens. For
        single-source groups both say the same."""
        total = float(sum(v for v in source_tokens.values() if v > 0))
        shares = {s: float(v) / total for s, v in source_tokens.items() if v > 0} if total else {}
        step = {name: step_value(train_metrics, metric) for name, metric in METRICS.items()}
        for name, value in step.items():
            if value is not None and shares:
                self._attr[name].add(shares, value)
        estimates = {name: self._attr[name].estimate() for name in METRICS}
        sources: dict[str, Any] = {}
        stop: list[str] = []
        # sources that can still feed the trainer: only those that fed this round (a
        # source that dropped out but is still in the window rows is not live). With the
        # groups by group source, the sources groups belong to: a several-engine group is
        # passed over only when its main engine is quarantined, so its minor engines feed
        # nothing of their own
        if source_groups is None:
            live = set(shares)
        else:
            live = {k for k, n in source_groups.items()
                    if int(n) > 0 and (k not in source_tokens or float(source_tokens[k]) > 0)}
        for s in sorted(set(shares) | set(self._state)):
            st = self._state.setdefault(s, {"level": "ok", "action": None, "until_round": None, "trips": 0})
            if st["action"] == "quarantine" and st["until_round"] is not None and rollout_id >= st["until_round"]:
                st.update(action=None, until_round=None)  # probe: let the next round through
            row = {**source_fields(s), "share": shares.get(s, 0.0)}
            level, over, held = "ok", [], []
            rounds = 0.0
            for name in METRICS:
                e = estimates[name].get(s)
                if e is None:
                    continue
                row[name], row[f"{name}_exact"] = e["value"], bool(e["exact"])
                rounds = max(rounds, e["rounds"])
                v = e["value"]
                if not math.isfinite(v):
                    continue
                limit = getattr(self.act, name)
                if v > limit and not e["identifiable"]:
                    # the window cannot separate this source from the others: warn only
                    held.append({"metric": name, "reason": e["reason"], **e["design"]})
                    if level == "ok":
                        level = "warn"
                elif v > limit and v - self.confidence_z * self._se(name, e) <= limit:
                    # e.g. a saturated (clipped at 0) log-prob leaves a residual the
                    # solve hands to clean sources: too unsure to act on
                    held.append({"metric": name, "reason": "low_confidence", "se": self._se(name, e), **e["design"]})
                    if level == "ok":
                        level = "warn"
                elif v > limit:
                    over.append(name)
                    level = "act"
                elif v > getattr(self.warn, name) and level == "ok":
                    level = "warn"
            if over == ["clip"] and not row.get("clip_exact"):
                # the clip fraction of a source whose log-probs saturate at 0 moves with
                # the tokens it sampled; a mixed solve leaks that residual to clean
                # sources. A mixed clip estimate acts only with abs_diff or KL over too.
                held.append({"metric": "clip", "reason": "clip_mixed_uncorroborated"})
                over, level = [], "warn"
            row["rounds"] = int(rounds)
            judged = rounds >= self.min_rounds
            if not judged and level == "act":
                level = "warn"  # too few rounds to act on
            if (level == "act" and st["action"] is None and s in shares and self.action == "quarantine"
                    and not (live - {s} - self._quarantined())):
                # quarantining the last live source would leave the trainer nothing to read
                held.append({"metric": None, "reason": "would_empty_batch"})
                level = "warn"
            row["level"], row["over"] = level, over
            if held:
                row["held"] = held
            if level == "act" and st["action"] is None and s in shares:
                st["trips"] += 1
                if self.action == "quarantine":
                    st.update(action="quarantine", until_round=int(rollout_id) + 1 + self.quarantine_rounds)
                    for attr in self._attr.values():  # the probe round re-measures from scratch
                        attr.rows = deque(r for r in attr.rows if s not in r[0])
                elif self.action == "downweight":
                    st.update(action="downweight", until_round=None)
                elif self.action == "stop":
                    stop.append(s)
            if level == "ok" and st["action"] == "downweight" and judged:
                st.update(action=None)
            st["level"] = level
            row.update(action=st["action"], until_round=st["until_round"], trips=st["trips"])
            sources[s] = row
        event = {"schema": SCHEMA, "rollout_id": int(rollout_id),
                 "step": {k: v for k, v in step.items()}, "sources": sources,
                 "actions": self.actions(), "policy": self.action,
                 "warn": vars(self.warn), "act": vars(self.act)}
        if stop:
            raise XhwGuardStop(f"rollout {rollout_id}: sources over the act limits: {stop} "
                               f"({ {s: sources[s]['over'] for s in stop} })")
        return event

    def _se(self, name: str, e: Mapping[str, Any]) -> float:
        """Standard error of a mixed estimate with the residual noise floored at
        ``NOISE_FLOOR`` x the warn limit (0 for an exact estimate)."""
        if e["exact"]:
            return 0.0
        rms = max(e["design"].get("residual_rms", math.inf), NOISE_FLOOR * getattr(self.warn, name))
        return e["se_unit"] * rms

    def _quarantined(self) -> set[str]:
        return {s for s, st in self._state.items() if st["action"] == "quarantine"}

    def actions(self) -> dict[str, dict[str, Any]]:
        out = {}
        for s, st in sorted(self._state.items()):
            if st["action"] == "quarantine":
                out[s] = {"action": "quarantine", "until_round": st["until_round"]}
            elif st["action"] == "downweight":
                out[s] = {"action": "downweight", "weight": self.weight}
        return out


# ------------------------------------------------------------------ reader side
def downweight_group(samples: Sequence[dict[str, Any]], weight: float) -> list[dict[str, Any]]:
    """Scale a group's centered rewards by ``weight`` around the group mean: with
    group-centered advantages and no std normalization (the K3.1 score-centering
    recipe) every advantage is scaled by exactly ``weight``; the group mean (and the
    reward metrics' mean) is unchanged."""
    rewards = [s.get("reward") for s in samples]
    if not samples or any(not _finite(r) for r in rewards):
        return [dict(s) for s in samples]
    mean = sum(rewards) / len(rewards)
    out = []
    for sample, r in zip(samples, rewards):
        sample = dict(sample)
        metadata = dict(sample.get("metadata") or {})
        metadata["yeto_xhw_downweight"] = {"weight": float(weight), "reward": float(r)}
        sample.update(reward=mean + float(weight) * (float(r) - mean), metadata=metadata)
        out.append(sample)
    return out
