"""``IslandDriver``: yeto-owned colocated-serial RL island loop.

Each round runs, strictly in this order (the colocated serial loop of the spec):

1. generate complete groups with the currently published policy;
2. one trainer optimizer step (then the per-round grad_norm invariant);
3. the outer-sync bridge at the safe boundary (the only place trainer weights
   change besides the optimizer step);
4. one full publication, acknowledged by every rollout member;
5. the next round.

Offload/onload follows the serial colocated branch of upstream ``train.py``:
the trainer is resident while it trains, while the bridge applies a cut, and
while the publisher reads its weights; it is offloaded before generation.
Rollout-side offload is internal to the adapter (the ``RolloutPool`` port has
no offload verb).

The driver talks to the engine only through ``yeto.rl.engine.ports``. Outer
synchronization is a :class:`SyncSession` (see ``bridges.py``). Island progress
checkpoints never contain LoRA or optimizer state; restart applies the
authoritative cut with an optimizer reset.

Execution profiles. With ``profile=None`` the driver
keeps the original behaviour byte-for-byte (execution mode label
``colocated-serial``, no extra events). With an :class:`ExecutionProfile`:

* the profile's AlgorithmSpec binding is checked in :meth:`handshake`, before
  any engine verb, and the placement kind must match the mode
  (``colocated`` <-> ``colocated-serial``, ``fixed-partition`` <->
  ``partitioned-*``);
* ``partitioned-serial`` runs the same algorithm order on disjoint trainer and
  rollout GPU groups: no offload/onload, one batch in flight, and readiness
  (``generate_blockers``/``train_blockers``) is enforced from a
  :class:`ReadinessSnapshot` before every generation and train step, on top of
  the original per-group policy-token check;
* ``partitioned-overlap`` runs only the age-0 overlap implemented in
  ``overlap.py`` (task 2.3): evaluation of the published policy on the rollout
  GPUs overlaps train/outer_sync of the same round and is joined before the
  next publication. Every other overlap of the execution profile is refused.

Rollout ahead (``rollout_ahead`` module) is opt-in (``rollout_ahead = 1``,
bounded staleness only): the engines generate the next round's batch with the
published policy while the trainer trains and runs the sync boundary; the
driver waits for that batch before the next publication, so a weight update
never runs while the engines generate. Off, the loop and its tape are unchanged.

Reconfiguration is opt-in (``controller=``): the
loop offers the :class:`~yeto.rl.engine.controller.IslandController` one safe
point per round boundary -- after the round's publication was acknowledged
and before the next generation (every optimizer step returned, no gradient
accumulation open, no batch in flight, outer boundary returned non-stop). The
controller runs at most one transaction there; while it runs, admission of new
generations is fenced. ``ledger=`` records every batch
``prepared -> optimizer_applied -> outer_recorded`` durably (3.6). Without
either, the loop and its event tape are unchanged.

Observation (task 1.7) is opt-in (``observe=True``): it adds
``rl_timeline_span`` / ``rl_readiness`` / ``rl_round_labels`` events tagged with
the profile contract hash, config epoch and weight transport. Off, the event
tape is identical to the original driver's.
"""

from __future__ import annotations

import dataclasses
import json
from contextlib import contextmanager
import math
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from yeto.rl.core import (
    LocalRoundStats,
    StrictRlInvariantError,
    require_nonzero_learning_rate,
)
from yeto.rl.pool_client import LeaveReason

from . import phase_profile
from .algorithm import AlgorithmSpec
from .buffer_payload import data_end_kind, passed_over_of
from .capabilities import BackendTraits, EngineCapabilities
from .execution_profile import (
    ExecutionProfile,
    ProfileError,
    ReadinessSnapshot,
    check_algorithm_contract,
    generate_blockers,
    require,
    train_blockers,
)
from .engine_outage import EnginesLost
from . import trainer_breakers
from .nan_skip import NanSkipPolicy
from .xhw_guard import XhwGuard, XhwGuardStop
from .leave_reason import leave_reason_for
from .offpolicy_correction import OFFPOLICY_GATE_EVENT, gate_from_carry_over
from .overlap import EvalOverlap, EvalStarter, overlap_refusal
from .ports import (
    Placement,
    PolicyState,
    PublicationCause,
    Publisher,
    RolloutBatchHandle,
    RolloutPool,
    TrainerGroup,
)
from .policy_versions import PolicyVersionConflict, PublishedPolicies
from .rollout_ahead import EVENT as ROLLOUT_AHEAD_EVENT
from .rollout_ahead import PendingBatch
from .rollout_ahead import driver_problems as rollout_ahead_problems
from .trainable_state import TrainableState, require_supported_layout

EXECUTION_MODE = "colocated-serial"
# Modes the driver can run (partitioned-overlap: eval||train/outer_sync only, 2.3).
DRIVER_MODES = frozenset({"colocated-serial", "partitioned-serial", "partitioned-overlap"})
_MODE_PLACEMENT = {
    "colocated-serial": "colocated",
    "partitioned-serial": "fixed-partition",
    "partitioned-overlap": "fixed-partition",
}
# Neutral weight transport by placement when the placement does not name one
# (decoupling 2.6): colocated shares on the device, a fixed partition
# broadcasts. The recorded label is the backend's name for it
# (EngineCapabilities.traits.weight_transport_names).
_DEFAULT_TRANSPORT = {"colocated": "same-device-ipc", "fixed-partition": "collective-broadcast"}
# Timeline role per driver phase (execution_profile.TASK_ROLE vocabulary).
_PHASE_ROLE = {
    "generate": "rollout",
    "train": "trainer",
    "sync": "trainer",
    "apply": "trainer",
    "publish": "trainer+rollout",
    "eval": "rollout",
    "offload": "trainer",
    "checkpoint": "trainer",
    "rollout_offload": "rollout",
    "onload": "trainer",
}
_PHASE_TASK = {"sync": "outer_sync"}


FAULT_INJECTION_ENV = "YETO_RL_FAULT_INJECTION"
FAULT_INJECTION_FILE = "yeto-rl-fault-injection.json"  # at the repo root
# Set by the Modal runner: 0 for an island's first container, k for its k-th re-run.
MODAL_INCARNATION_ENV = "YETO_MODAL_INCARNATION"


def load_fault_injection(environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Test-only fault injection; empty = off (default).

    Source: the JSON file named by ``YETO_RL_FAULT_INJECTION``, else
    ``<repo>/yeto-rl-fault-injection.json`` (present only in an experiment's
    frozen code snapshot). Keys: ``publish_delay_s``; ``round_delay_s`` (sleep
    before each round's rollout, to emulate a slow island) with optional
    ``round_delay_islands`` (learner ids it applies to; default every island).
    ``exit_at_round`` and ``exit_islands`` (the island process exits with
    code 137 before that rollout, only in its first Modal container, so a
    re-run of the island is a fresh process that rejoins). With
    ``exit_rejoined_after_rounds`` n the first re-run (incarnation 1) of those
    islands exits once more, before the n-th round it runs itself (its round
    ids depend on where it rejoined). ``catch_up_incarnations``: re-runs of
    those islands that rejoin by catch-up (every fragment from the syncer,
    fresh optimizer state) although the launcher asked for peer recovery
    (:func:`catch_up_incarnation`); together they test both state sources in
    one run.
    """
    import os

    environ = os.environ if environ is None else environ
    path = environ.get(FAULT_INJECTION_ENV)
    candidate = Path(path) if path else Path(__file__).resolve().parents[3] / FAULT_INJECTION_FILE
    if not candidate.is_file():
        return {}
    raw = json.loads(candidate.read_text(encoding="utf-8"))
    unknown = sorted(set(raw) - {"publish_delay_s", "round_delay_s", "round_delay_islands",
                              "exit_at_round", "exit_islands", "exit_rejoined_after_rounds",
                              "catch_up_incarnations"})
    if unknown:
        raise ValueError(f"unknown fault injection keys {unknown}")
    out: dict[str, Any] = {}
    for key in ("publish_delay_s", "round_delay_s"):
        delay = float(raw.get(key, 0.0))
        if not math.isfinite(delay) or delay < 0:
            raise ValueError(f"{key} must be a non-negative number")
        if delay:
            out[key] = delay
    if "round_delay_islands" in raw:
        islands = raw["round_delay_islands"]
        if not isinstance(islands, list) or not all(isinstance(i, int) and not isinstance(i, bool) for i in islands):
            raise ValueError("round_delay_islands must be a list of learner ids")
        if "round_delay_s" in out:
            out["round_delay_islands"] = sorted(set(islands))
    if "exit_at_round" in raw:
        round_id, islands = raw["exit_at_round"], raw.get("exit_islands")
        if type(round_id) is not int or round_id < 1:
            raise ValueError("exit_at_round must be a positive rollout id")
        if not isinstance(islands, list) or not islands or not all(type(i) is int for i in islands):
            raise ValueError("exit_at_round needs exit_islands, a list of learner ids")
        out["exit_at_round"] = round_id
        out["exit_islands"] = sorted(set(islands))
    elif "exit_islands" in raw:
        raise ValueError("exit_islands needs exit_at_round")
    if "exit_rejoined_after_rounds" in raw:
        rounds = raw["exit_rejoined_after_rounds"]
        if "exit_at_round" not in out:
            raise ValueError("exit_rejoined_after_rounds needs exit_at_round")
        if type(rounds) is not int or rounds < 1:
            raise ValueError("exit_rejoined_after_rounds must be a positive round count")
        out["exit_rejoined_after_rounds"] = rounds
    if "catch_up_incarnations" in raw:
        incarnations = raw["catch_up_incarnations"]
        if (not isinstance(incarnations, list) or not incarnations
                or not all(type(i) is int and i >= 1 for i in incarnations)):
            raise ValueError("catch_up_incarnations must be a list of re-run numbers >= 1")
        out["catch_up_incarnations"] = sorted(set(incarnations))
    return out


def catch_up_incarnation(environ: Mapping[str, str] | None = None) -> int | None:
    """Test-only: this island process's incarnation when the fault injection
    makes it rejoin by catch-up instead of peer recovery, else None."""
    import os

    environ = os.environ if environ is None else environ
    incarnation = int(environ.get(MODAL_INCARNATION_ENV, "0") or 0)
    injected = load_fault_injection(environ).get("catch_up_incarnations", ())
    return incarnation if incarnation in injected else None


class DriverError(RuntimeError):
    """The island loop cannot continue safely."""


class IslandRecoveryRequired(DriverError):
    """A node or the trainer is lost and cannot be recovered; the island stops
    (LEAVE reason INFRA_FAILED, not a failed training check)."""


class RebuildNotStarted(DriverError):
    """4.4: the trainer rebuild was refused before ``rebuild()`` ran (trainer untouched)."""


class PublicationError(DriverError):
    """A publication was incomplete or did not match the requested policy."""

    def __init__(self, message: str = "", *, cause: PublicationCause = PublicationCause.OTHER,
                 engine_ids: Any = ()) -> None:
        super().__init__(message)
        self.cause = PublicationCause(cause)
        self.engine_ids = tuple(sorted(str(e) for e in engine_ids))


class PolicyIdentityError(DriverError):
    """Generated groups were not sampled from the published policy."""


class PolicyAgeExceeded(PolicyIdentityError):
    """Groups older than max_policy_age reached a rollout that cannot drop them."""


class RoundFailedError(DriverError):
    """The trainer reported a failed optimizer step; nothing was committed."""


def policy_token(rollout_id: int, policy_hash: str) -> str:
    """Rollout policy token, ``yeto:<rollout_id>:<policy_tensor_hash>``."""

    from yeto.rl.core import policy_snapshot_token

    return policy_snapshot_token(rollout_id, policy_hash)


@dataclass(frozen=True)
class TrainStepMetrics:
    """Scalar trainer telemetry for the round just trained.

    ``LocalStepReceipt`` carries no grad_norm, so the driver reads it from the
    trainer's optional ``step_metrics()`` verb (see report: port gap).
    """

    grad_norm: float
    loss: float | None = None
    pg_loss: float | None = None
    lr: float | None = None
    mean_kl: float | None = None
    ess_ratio: float | None = None
    clip_fraction: float | None = None
    train_step: int | None = None
    # LR each optimizer step of the round applied (read inside the step, before
    # the scheduler advances; ``lr`` is the engine's logged post-step value).
    applied_lrs: tuple[float, ...] | None = None
    # Fraction of loss tokens a masking mechanism removed this round
    # (rl-algorithm-capabilities); None when the engine does not report it,
    # which keeps the stricter original gradient rule.
    masked_fraction: float | None = None
    # agentic-rollout-utilization 3.2: truncated / cross-version tokens of the
    # importance-sampling correction (version_segments.cross_version_is); None
    # when no token crossed a version or the engine does not report it.
    cross_version_truncated_fraction: float | None = None


@dataclass(frozen=True)
class SyncStart:
    """Authoritative starting point returned by a sync session."""

    state: TrainableState  # already applied to the trainer
    rollout_id: int
    finished: bool = False


@dataclass(frozen=True)
class SyncBoundary:
    state: TrainableState  # already applied; published next as rollout_id + 1
    stop: bool = False


class SyncSession(Protocol):
    def start(self, driver: "IslandDriver") -> SyncStart: ...

    def boundary(
        self, driver: "IslandDriver", *, rollout_id: int, stats: LocalRoundStats
    ) -> SyncBoundary: ...

    def published(self, driver: "IslandDriver", *, rollout_id: int, policy_hash: str) -> None: ...

    def finish(self, driver: "IslandDriver") -> None: ...

    def close(self, reason: int = LeaveReason.FINISHED) -> None:
        """End the session; ``reason`` is the LEAVE code (``LeaveReason``) for
        sessions with a coordinator, ignored by the others."""

    # Optional: whether the round ``rollout_id`` is the island's last one
    # (strict: local_round_id >= global_rounds; decoupled: the final cut is
    # known).  Sessions without it are treated as non-final.
    # def is_final_round(self, driver, *, rollout_id: int) -> bool: ...

    # Optional: the outer phase at the round-boundary safe
    # point, one of ``pause_audit.OUTER_PHASES``. Sessions without it are at
    # the pausable phase (the safe point is only offered after a non-stop
    # boundary and a complete publication).
    # def outer_phase(self, driver, *, rollout_id: int) -> str: ...


class ProgressStore(Protocol):
    def after_generate(
        self, *, rollout_id: int, policy_token: str, metrics: Mapping[str, float]
    ) -> None: ...


ECHO_EVENTS_FILE = "yeto-rl-echo-events"  # at the repo root (experiment snapshots only)
# One echo mechanism: yeto.rl.event_echo (YETO_RL_ECHO_EVENTS=1, echoed by the
# single tape writer ``append_record``). The snapshot marker file used by the
# infra experiments just turns that switch on.
if (Path(__file__).resolve().parents[3] / ECHO_EVENTS_FILE).is_file():
    from yeto.rl.event_echo import enable_echo as _enable_echo

    _enable_echo()


class EventTape:
    """JSONL RL event tape in the legacy format (``island_id``, ``time_unix``)."""

    def __init__(self, path: str | Path, island_id: int, *, args: Any = None) -> None:
        self.path = Path(path).expanduser()
        self.island_id = int(island_id)
        self.args = args

    def append(self, event: Mapping[str, Any]) -> None:
        from yeto.rl.event_echo import append_record

        if self.args is not None:
            from .events import write_event

            write_event(self.args, dict(event))
            return
        record = {"island_id": self.island_id, "time_unix": time.time(), **event}
        append_record(self.path, record)


# fleet-dashboard 1.3: rollout batch summary keys copied into rl_round_trained.
BATCH_SUMMARY_KEYS = (
    "adv_mean", "adv_std", "resp_len_mean", "resp_len_p95", "truncated_frac",
    "reward_p10", "reward_p50", "reward_p90",
)
# Copied only when the summary has it (keeps the field set of older summaries):
# whole response length incl. tool / env tokens; resp_len_* count loss-mask tokens.
BATCH_SUMMARY_OPTIONAL_KEYS = ("resp_full_len_mean",)


def _round_metrics(batch: RolloutBatchHandle) -> dict[str, float]:
    return {
        "active_groups": float(len(batch.groups)),
        "cancelled_groups": float(batch.aborted),
        "tool_wait_seconds": float(getattr(batch, "tool_wait_seconds", None) or 0.0),
        "group_p50_seconds": 0.0,
        "group_p95_seconds": 0.0,
        "group_p99_seconds": 0.0,
    }


def policy_age_fields(groups: Sequence[Any], basis: int) -> dict[str, Any]:
    """``rl_round_trained`` policy-age summary of the trained groups: a group's age is
    ``basis`` (the trainer's gate version) minus its oldest behavior version.
    ``policy_age_groups``: {age: groups}. Nothing when no group names its versions."""
    ages = []
    for group in groups:
        versions = getattr(group, "policy_versions", None)
        if versions:
            ages.append(max(0, int(basis) - min(int(v) for v in versions)))
    if not ages:
        return {}
    buckets: dict[str, int] = {}
    for age in sorted(ages):
        buckets[str(age)] = buckets.get(str(age), 0) + 1
    return {"policy_age_mean": sum(ages) / len(ages), "policy_age_max": max(ages),
            "policy_age_groups": buckets}


def _filtered_samples(batch: RolloutBatchHandle) -> int | None:
    counts = [getattr(g, "filtered_samples", None) for g in batch.groups]
    if all(c is None for c in counts):
        return None
    return sum(int(c or 0) for c in counts)


def _dynamic_filter_counts(batch: RolloutBatchHandle) -> dict[str, int]:
    """Legacy ``rl/dynamic_filter/*`` round stats from the rollout metadata.

    The all-samples hook sees every generated group; ``filtered`` counts the
    generated groups that were not trained this round (dynamic-filter drops
    and over-sampling leftovers; whether leftovers are reused
    ``carried_over`` -- is audited in 4.1). ``replacement_attempts`` is a PROXY
    (the engine does not report its resample count); ``rl_round_trained`` records
    the source of each value. Unknown (None) keeps the defaults.
    """
    filtered = getattr(batch, "filtered", None)
    if filtered is None:
        return {}
    trained = len(batch.groups)
    return {
        "dynamic_filter_generated_groups": trained + int(filtered),
        "dynamic_filter_dropped_groups": int(filtered),
        "dynamic_filter_replacement_attempts": int(filtered),
    }


def _batch_token(batch: RolloutBatchHandle) -> str:
    """The token of the publication that generated ``batch`` (serial: the one
    published for its round; rollout ahead: the one before)."""
    return policy_token(batch.policy_version, batch.policy_hash)


def _nonzero_advantage_count(batch) -> int | None:
    """``batch.nonzero_advantages`` as ``LocalRoundStats.nonzero_advantage_count`` (an
    int within the trained samples, else None)."""
    value = getattr(batch, "nonzero_advantages", None)
    if value is None or isinstance(value, bool):
        return None
    try:
        count = int(value)
    except (TypeError, ValueError):
        return None
    total = sum(len(g.sample_ids) for g in batch.groups)
    return count if 0 <= count <= total else None


def _sample_ids_sha256(batch: RolloutBatchHandle) -> str:
    import hashlib

    ids = sorted(f"{g.group_id}/{s}" for g in batch.groups for s in g.sample_ids)
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


BUFFER_FILL_FIELDS = {"buffer_incomplete_groups": "incomplete_groups",
                      "buffer_dropped_small_groups": "dropped_small_groups",
                      "buffer_carried_over_groups": "carried_over_groups",
                      "buffer_padded_samples": "padded_samples"}


def _damaged_payloads(batch: Any) -> dict[str, Any] | None:
    """The fields of ``rl_buffer_damaged_payload_skipped`` for a round whose reader
    passed over groups with a missing or undecodable payload (None: it did not)."""
    count = getattr(batch, "buffer_damaged_payload_groups", None)
    if not count:
        return None
    return {"damaged_groups": int(count), "payloads": list(getattr(batch, "buffer_damaged_payloads", None) or ())}


def _duplicate_tasks(batch: Any) -> dict[str, Any] | None:
    """The fields of ``rl_buffer_duplicate_task_skipped`` for a round whose reader
    passed over groups of a task an earlier group holds (None: it did not)."""
    count = getattr(batch, "buffer_duplicate_task_groups", None)
    if not count:
        return None
    return {"duplicate_groups": int(count),
            "unverified_groups": int(getattr(batch, "buffer_duplicate_task_unverified_groups", None) or 0),
            "tasks": list(getattr(batch, "buffer_duplicate_tasks", None) or ())}


def _stale_by_segments(batch: Any) -> dict[str, Any]:
    """``stale_by_segments`` of ``rl_buffer_stale_skipped`` (context compaction only)."""
    by = getattr(batch, "buffer_stale_by_segments", None)
    return {"stale_by_segments": {str(k): int(v) for k, v in by.items()}} if by else {}


def _buffer_fill(batch: Any) -> dict[str, int]:
    """The sample-buffer reader's short-group handling of a round (reported fields only)."""
    return {name: int(value) for key, name in BUFFER_FILL_FIELDS.items()
            if (value := getattr(batch, key, None)) is not None}


def _group_trials(group: Any) -> int:
    """Trials of one trained group: its distinct sample ids. The segments of a
    compacted trial (CompactionRL) share the trial's sample index; without
    compaction every sample is one trial and this is ``len(sample_ids)``."""
    return len(set(group.sample_ids))


def _pooled_reward(batch: RolloutBatchHandle) -> tuple[float, float]:
    """Reward mean / std over the batch's trials (groups weighted by their trial count)."""
    total = sum(_group_trials(g) for g in batch.groups)
    if total == 0:
        return 0.0, 0.0
    mean = sum(g.reward_mean * _group_trials(g) for g in batch.groups) / total
    second = (
        sum((g.reward_std**2 + g.reward_mean**2) * _group_trials(g) for g in batch.groups)
        / total
    )
    return mean, math.sqrt(max(0.0, second - mean * mean))


def defer_digest(driver: Any) -> bool:
    """A colocated trainer that offloads for the publication hashes the policy
    while it offloads (``deferred`` digest, read at the publication). Needs a
    policy state that supports it; ``YETO_RL_DEFERRED_DIGEST=0`` turns it off."""
    import os

    if os.environ.get("YETO_RL_DEFERRED_DIGEST", "1").strip().lower() in {"0", "false", "no", "off"}:
        return False
    return (bool(getattr(driver, "colocated", False)) and bool(getattr(driver, "publish_offloaded", False))
            and bool(getattr(driver.policy_state, "supports_deferred_digest", False)))


def verify_publication(driver: Any, version: int) -> bool:
    """Does the publication of policy ``version`` hash the policy and read the
    engine weight checksums back? Yes on the first publication, on a round whose safe
    point keeps a round cut (resume relies on its policy hash), on every K-th version
    (K = the round-cut interval) and, with ``--rl-verify-every-round``, always. Without
    round cuts, or with a policy state that cannot skip it, every round is verified.
    ``--rl-verify-every N`` (``driver.verify_every``) replaces K by N and also
    verifies the last round (:func:`_verify_on_interval`).
    The other rounds still check that the trainer holds the policy (weights version)."""
    if bool(getattr(driver, "verify_every_round", False)):
        return True
    if not bool(getattr(getattr(driver, "policy_state", None), "supports_unverified_rounds", False)):
        return True
    if bool(getattr(driver, "measure_no_verify", False)):
        # --rl-measure-no-verify: a measurement run with no release; train_options
        # admits it only there, so no reader of the hash exists
        return False
    interval = getattr(driver, "verify_every", None)
    if interval is not None:
        return _verify_on_interval(driver, int(version), int(interval))
    if bool(getattr(driver.policy_state, "full_digest_at_boundaries", False)):
        # The other rounds carry a light content digest
        # (verl Megatron, adapters/verl/local_digest), so the full check runs on the
        # first round, every round cut and the last round only.
        return _verify_on_interval(driver, int(version), None)
    cuts = getattr(getattr(driver, "sync", None), "round_cuts", None)
    every = int(getattr(cuts, "every", 0) or 0)
    if cuts is None or every <= 1:
        return True
    if getattr(driver, "published_version", None) is None:
        return True
    cut_due = getattr(driver.sync, "cut_due", None)
    if callable(cut_due) and cut_due(int(version)):
        return True
    return int(version) % every == 0


def _verify_on_interval(driver: Any, version: int, interval: int | None) -> bool:
    """``--rl-verify-every N`` (no-sync island): verify the first publication,
    every N-th version, the policy of the last round and every round that keeps a
    round cut (a cut needs the content hash); the round-cut interval does not apply.
    ``interval`` None: no periodic rounds."""
    if (interval is not None and interval <= 1) or getattr(driver, "published_version", None) is None:
        return True
    sync = getattr(driver, "sync", None)
    cut_due = getattr(sync, "cut_due", None)
    if callable(cut_due) and cut_due(version):
        return True
    final = getattr(sync, "is_final_round", None)
    if callable(final) and final(driver, rollout_id=version - 1):
        return True
    return interval is not None and version % interval == 0


class IslandDriver:
    def __init__(
        self,
        *,
        learner_id: int,
        rollout: RolloutPool,
        trainer: TrainerGroup,
        policy_state: PolicyState,
        publisher: Publisher,
        placement: Placement,
        capabilities: EngineCapabilities,
        algorithm: AlgorithmSpec,
        sync: SyncSession,
        events: EventTape,
        layout: str = "lora",
        progress: ProgressStore | None = None,
        evaluate: Callable[[int], Mapping[str, float]] | None = None,
        eval_interval: int | None = None,
        evaluate_start: EvalStarter | None = None,
        max_rollouts: int | None = None,
        profile: ExecutionProfile | None = None,
        observe: bool = False,
        config_epoch: int = 0,
        clock: Callable[[], float] = time.monotonic,
        controller: Any = None,
        ledger: Any = None,
        elastic_hook: Any = None,
    ) -> None:
        self.learner_id = int(learner_id)
        self.rollout = rollout
        self.trainer = trainer
        self.policy_state = policy_state
        self.publisher = publisher
        self.placement = placement
        self.capabilities = capabilities
        self.algorithm = algorithm
        self.sync = sync
        self.events = events
        self.layout = layout
        self.progress = progress
        self.evaluate = evaluate
        self.eval_interval = eval_interval
        self.max_rollouts = max_rollouts
        self.colocated = False
        self.placement_kind: str | None = None  # set by handshake()
        # Colocated trainers that can publish while offloaded (declared by the
        # backend: traits.publish_while_offloaded, and enabled for this run by the
        # trainer's publish_offloaded) are offloaded right after the sync boundary,
        # so the publication and the engines' KV resume never share the GPU with
        # the resident training state (otherwise the full-parameter run runs out of memory).
        self.traits = getattr(capabilities, "traits", None) or BackendTraits()
        self.publish_offloaded = bool(self.traits.publish_while_offloaded
                                      and getattr(trainer, "publish_offloaded", False))
        self._trainer_offloaded = False
        self.expected_token: str | None = None
        self.published_version: int | None = None
        self.rounds_completed = 0
        # Optimizer steps the trainer's scheduler has counted (4.2/4.4 cut
        # progress): set by every apply, advanced by every trained round.
        self.local_step = 0
        self.outer_version: int | None = None  # syncer version of the applied cut (elastic)
        # Relay mode (the groups come from external merged cuts; set by the
        # backend's relay wiring). None (default): every identity check is unchanged.
        self.external_policy: Any = None
        self.profile = profile
        self.observe = bool(observe)
        self.config_epoch = int(config_epoch)
        self.clock = clock
        self.execution_mode = profile.execution_mode if profile is not None else EXECUTION_MODE
        self.weight_transport: str | None = None
        self.trained_version: int | None = None
        limits = trainer_breakers.resolved(names=(trainer_breakers.NAN, trainer_breakers.XHW_GUARD))
        # opt-in (trainer.nan, YETO_RL_NAN_SKIP): a non-finite grad_norm skips the round instead of failing
        self.nan_skip: NanSkipPolicy | None = trainer_breakers.nan_skip_policy(limits)
        # opt-in (trainer.xhw_guard, YETO_RL_XHW_GUARD): per-source train/rollout mismatch guard of
        # a buffer trainer; ``xhw_actions_sink`` hands its actions to the buffer reader (set by the
        # Miles trainer wiring; None: the guard only reports)
        self.xhw_guard: XhwGuard | None = trainer_breakers.xhw_guard(limits)
        self.xhw_actions_sink: Any = None
        self._open_span: tuple[str, float, int | None] | None = None
        self.fault_injection = load_fault_injection()
        self._rounds_in_process = 0  # rounds this process started (fault injection)
        self.controller = controller
        self.ledger = ledger
        # Elastic wiring: optional ``elastic.ElasticHook``; None keeps
        # the safe point exactly as before (no event, no read, no decision).
        self.elastic_hook = elastic_hook
        # Failure-path node-loss attribution (tasks 3.3): how long a failed
        # round waits for the controller to confirm a lost node before the
        # original error is re-raised; ``sleep`` is injectable for tests.
        self.node_loss_grace_s = 60.0
        self.node_loss_poll_s = 2.0
        self.sleep: Callable[[float], None] = time.sleep
        # Trainer worker liveness while the round waits for its batch (a buffer trainer
        # waits for sampler groups with idle trainer workers): seconds between probes of
        # ``trainer.watch_workers``; None (default) or 0: no probe.
        self.trainer_probe_s: float | None = None
        self.published_state: TrainableState | None = None
        # Published versions within the policy-age window (version -> hash)
        self.published_policies = PublishedPolicies()
        # Where a restarted island's data position comes from when it is not
        # the rollout data source (e.g. "buffer_lane": a synced trainer's lane cursor
        # log); None: the data source cursor is restored (_restore_data_cursor).
        self.data_position_owner: str | None = None
        # Why a restart above rollout 0 with no recorded data cursor is not refused
        # (None: it is): "sample_buffer" for a trainer that reads the sample buffer
        # and draws no prompts (``_restore_data_cursor``).
        self.data_cursor_optional: str | None = None
        # The weights this process loaded at start are the base checkpoint (policy v0),
        # not a release: set by the wiring of a relaunched single trainer
        # (``_restore_base_policy``).
        self.base_policy_is_start_state = False
        # Task assignment: an island whose rounds count from 0 in every process
        # (full parameter) keeps its data position in the run store
        # (``data_position.DataPositionLog``, set by the adapter entry); None: off.
        self.data_positions: Any = None
        # The rollout side's end of the data (``data_end_kind``) met while
        # the batch generated ahead was joined; the run ends after the round
        # that joined it (``_join_ahead``). None: the data goes on.
        self._data_end: BaseException | None = None
        # --rl-export-hf-rounds: the model of chosen rounds as HF directories in the
        # store (``hf_export.HfRoundExports``, set by the adapter entry); None: off.
        self.hf_exports: Any = None
        # () -> ((version, policy hash), ...) published before this process
        # started (e.g. the store's policy releases); None: none to restore.
        self.published_policy_history: Callable[[], Iterable[tuple[int, str]]] | None = None
        self.at_safe_point = False
        self.last_applied_lrs: list[float] | None = None
        self.eval_overlap: EvalOverlap | None = None
        if profile is not None and profile.execution_mode == "partitioned-overlap" and evaluate_start:
            self.eval_overlap = EvalOverlap(evaluate_start, emit=self.emit, clock=self.clock)

    # -- events ----------------------------------------------------------
    def emit(self, event: str, **fields: Any) -> None:
        record = {"event": event, **fields}
        self.events.append(record)
        if event == "rl_breaker" and self.breaker_status is not None:
            self.breaker_status.note(record)  # its last trip in the next status snapshot
        feed = getattr(getattr(self, "elastic_hook", None), "feed", None)
        if self.observe and callable(feed):
            feed(record)  # in-memory mirror, independent of the tape path

    def phase(self, name: str, **fields: Any) -> None:
        self._last_phase = (name, fields.get("rollout_id"))
        self._account_phase(name)
        phase_profile.on_phase(name, fields.get("rollout_id"))  # no-op unless --rl-profile-trainer
        if self.observe:
            self._close_span()
            self._open_span = (name, self.clock(), fields.get("rollout_id"))
        self.emit("rl_driver_phase", phase=name, **fields)

    @property
    def _gated(self) -> bool:
        """Readiness gating runs only in partitioned modes.

        colocated-serial keeps the original behaviour exactly (the train
        gate would require a full rollout_batch_size of groups, which the original driver does
        not). In partitioned-serial the gate largely duplicates the original checks
        (publication manifest, per-group token); it is kept as the hook that
        partitioned-overlap will need, not as independent evidence (F4).
        """
        return self.profile is not None and self.execution_mode != "colocated-serial"

    # -- observation (task 1.7; opt-in) ------------------------------------
    @property
    def profile_hash(self) -> str | None:
        return self.profile.contract_hash if self.profile is not None else None

    def _labels(self) -> dict[str, Any]:
        return {
            "profile_hash": self.profile_hash,
            "config_epoch": self.config_epoch,
            "execution_mode": self.execution_mode,
            "weight_transport": self.weight_transport,
        }

    # -- per-round time breakdown ------------------------------------------
    #: emit ``rl_round_phases`` each round (off: the recorded reference tapes stay
    #: byte-identical; the trainer islands turn it on)
    round_phases: bool = False
    _phase_mark: tuple[str, float] | None = None
    _round_phase_seconds: dict[str, float] | None = None

    def _account_phase(self, name: str | None) -> None:
        """Charge the time since the previous phase change to that phase; ``name``
        (None: stop the clock) starts the next one."""
        if not self.round_phases:  # off: not even a clock read (the reference tapes)
            return
        now = self.clock()
        if self._round_phase_seconds is None:
            self._round_phase_seconds = {}
        if self._phase_mark is not None:
            previous, since = self._phase_mark
            self._round_phase_seconds[previous] = (
                self._round_phase_seconds.get(previous, 0.0) + max(0.0, now - since))
        self._phase_mark = None if name is None else (name, now)

    def _emit_round_phases(self, rollout_id: int, *, train_seconds: float | None = None,
                           tokens: int | None = None) -> None:
        """``rl_round_phases``: the wall seconds of every driver phase since the
        previous round's publication (the wait for samples, train, sync, export,
        publish, ...), so the share of a round the trainer computes is on the tape
        without the observation spans. The clock keeps running into the next round."""
        if not self.round_phases:
            return
        current = None if self._phase_mark is None else self._phase_mark[0]
        self._account_phase(current)
        seconds = dict(self._round_phase_seconds or {})
        self._round_phase_seconds = {}
        wall = sum(seconds.values())
        self.emit("rl_round_phases", rollout_id=rollout_id,
                  phase_seconds={k: round(v, 3) for k, v in sorted(seconds.items())},
                  wall_seconds=round(wall, 3),
                  train_seconds=None if train_seconds is None else round(float(train_seconds), 3),
                  trained_tokens=tokens,
                  train_fraction=(round(float(train_seconds) / wall, 4)
                                  if train_seconds is not None and wall > 0 else None))

    def _close_span(self) -> None:
        if not self.observe or self._open_span is None:
            return
        name, start, rollout_id = self._open_span
        self._open_span = None
        if name not in _PHASE_ROLE:
            return
        self.emit(
            "rl_timeline_span",
            task=_PHASE_TASK.get(name, name),
            role=_PHASE_ROLE[name],
            kind="transfer" if name in ("publish", "offload", "onload") else "compute",
            start=start,
            end=self.clock(),
            rollout_id=rollout_id,
            profile_hash=self.profile_hash,
            epoch=self.config_epoch,
            weight_transport=self.weight_transport,
        )

    def _snapshot(
        self, rollout_id: int, *, safe_point: bool = True, **fields: Any
    ) -> ReadinessSnapshot:
        trained = self.trained_version if self.trained_version is not None else rollout_id
        published = self.published_version if self.published_version is not None else -1
        snap = ReadinessSnapshot(
            rollout_id=rollout_id,
            optimizer_step=self.rounds_completed,
            trained_policy_version=trained,
            published_policy_version=published,
            publication_complete=self.expected_token is not None,
            driver_safe_point=safe_point,
            config_epoch=self.config_epoch,
            eval_in_flight=self.eval_overlap.in_flight if self.eval_overlap is not None else 0,
            **fields,
        )
        if self.observe:
            self.emit(
                "rl_readiness",
                rollout_id=rollout_id,
                trained_policy_version=snap.trained_policy_version,
                published_policy_version=snap.published_policy_version,
                ready_groups=len(snap.ready_group_ids),
                inflight_batches=snap.inflight_batches,
                **({"eval_in_flight": snap.eval_in_flight} if self.eval_overlap else {}),
                policy_age=max(0, snap.trained_policy_version - snap.published_policy_version),
                t=self.clock(),
                profile_hash=self.profile_hash,
                epoch=self.config_epoch,
                weight_transport=self.weight_transport,
            )
        return snap

    # -- startup -----------------------------------------------------------
    def handshake(self) -> None:
        """Capability check; runs before any engine verb is called."""

        require_supported_layout(self.layout, self.capabilities.parameter_layouts)
        if self.profile is not None:
            refusal = overlap_refusal(self.profile)
            if self.execution_mode not in DRIVER_MODES or refusal:
                raise DriverError(
                    f"execution mode {self.execution_mode!r} is not runnable: "
                    f"{refusal or 'unknown mode'}"
                )
            if self.execution_mode == "partitioned-overlap" and (
                self.eval_overlap is None or self.evaluate is None or not self.eval_interval
            ):
                raise DriverError(
                    "partitioned-overlap needs evaluate, eval_interval and evaluate_start "
                    "(the eval||train overlap is its only overlapped task)"
                )
            try:
                check_algorithm_contract(self.profile, self.algorithm)
            except ProfileError as error:
                raise DriverError(f"execution profile rejected: {error}") from error
        description = self.placement.describe()
        if self.profile is not None and description.kind != _MODE_PLACEMENT[self.execution_mode]:
            raise DriverError(
                f"{self.execution_mode} needs placement "
                f"{_MODE_PLACEMENT[self.execution_mode]!r}, got {description.kind!r}"
            )
        self.capabilities.check(
            layout=self.layout,
            placement=description.kind,
            execution_mode=self.execution_mode,
            algorithm=self.algorithm,
            **(
                {"max_policy_age": self.profile.max_policy_age}
                if self.profile is not None
                else {}
            ),
        )
        critic_problems = self._critic_run_problems()
        if critic_problems:
            raise DriverError("algorithm spec rejected for this run: " + "; ".join(critic_problems))
        if not callable(getattr(self.trainer, "step_metrics", None)):
            raise DriverError(
                "trainer group does not report grad_norm; the per-round "
                "gradient invariant cannot be checked"
            )
        self.placement_kind = description.kind
        self.colocated = description.kind == "colocated"
        self.weight_transport = self.traits.transport_label(str(
            description.extra.get("weight_transport")
            or _DEFAULT_TRANSPORT.get(description.kind, "unknown")
        ))
        extra_start: dict[str, Any] = {}
        if self.profile is not None and self.observe:
            # observe=False keeps rl_driver_start byte-identical to the original driver.
            extra_start = {"profile_hash": self.profile_hash, "config_epoch": self.config_epoch}
        self.emit(
            "rl_driver_start",
            **extra_start,
            execution_mode=self.execution_mode,
            placement=description.kind,
            **{"rl/algorithm_spec_sha256": self.algorithm.sha256()},
            runtime_fingerprint=self.capabilities.runtime_fingerprint,
            **({"eval_guard": dict(self.eval_guard_report)} if self.eval_guard_report else {}),
            **({"island_tasks": dict(self.island_tasks)} if self.island_tasks else {}),
            **({"data_slot": self.data_slot} if self.data_slot else {}),
            **({"data_streams": dict(self.data_streams)} if self.data_streams else {}),
            **self._code_identity(),
        )

    def _code_identity(self) -> dict[str, str]:
        """rl-identity-tiering dual write; absent without a code digest."""

        from yeto.provenance import CODE_PACK_MODE_SOURCE_TREE

        if not self.code_pack_digest:
            return {}
        mode = getattr(self, "code_pack_mode", None) or CODE_PACK_MODE_SOURCE_TREE
        return {"semantic_sha256": self.algorithm.semantic_sha256(),
                "code_pack_digest": self.code_pack_digest, "code_pack_mode": mode}

    # -- helpers used by sync sessions -----------------------------------
    def apply_policy(
        self, state: TrainableState, *, optimizer: str, local_step: int,
        outer_version: int | None = None,
    ) -> TrainableState:
        """Apply one cut to the (resident) trainer and verify it round-trips.

        ``outer_version``: the syncer's global outer version of this cut
        when it differs in kind from the island's local ``policy_version`` (elastic:
        a re-JOINed island's local counter runs ahead of the syncer).  The local
        version stays the publication/ledger counter; every event that is compared
        ACROSS islands carries ``sync/outer_version`` instead."""

        self.phase("apply", policy_version=state.policy_version, optimizer=optimizer)
        started = time.monotonic()
        self.policy_state.apply(state, optimizer=optimizer, local_step=local_step)
        self.local_step = int(local_step)
        self.outer_version = None if outer_version is None else int(outer_version)
        applied = self.policy_state.export()
        expected = state.policy_tensor_hash()
        if applied.policy_tensor_hash() != expected:
            raise StrictRlInvariantError(
                "policy_hash_mismatch_after_apply",
                "policy hash mismatch after trainer apply",
            )
        self.emit(
            "rl_policy_apply",
            policy_version=state.policy_version,
            optimizer=optimizer,
            local_step=local_step,
            partial_fragment_apply=optimizer == "preserve",
            **{
                "sync/global_policy_hash": expected,
                "sync/apply_seconds": time.monotonic() - started,
                **({} if outer_version is None else {"sync/outer_version": int(outer_version)}),
            },
        )
        return state

    def export_local(self) -> TrainableState:
        return self.policy_state.export()

    def export_local_resident(self, *, policy_version: int):
        """rl-publish-fastpath: the local policy as a trainer-resident handle (digests
        only, tensors stay in the trainer), or None when the policy state cannot hash
        in place (fakes, other backends) or the fast path is turned off
        (``YETO_RL_PUBLISH_FASTPATH=0``); callers then fall back to :meth:`export_local`."""

        import os

        if os.environ.get("YETO_RL_PUBLISH_FASTPATH", "1").strip().lower() in {"0", "false", "no", "off"}:
            return None
        export_digest = getattr(self.policy_state, "export_digest", None)
        if not callable(export_digest):
            return None
        if not verify_publication(self, int(policy_version)):
            state = self.policy_state.export_identity(policy_version=int(policy_version))
            if state is not None:
                return state
        if defer_digest(self):
            return export_digest(policy_version=int(policy_version), deferred=True)
        return export_digest(policy_version=int(policy_version))

    # -- per-round steps -------------------------------------------------
    def publish(self, state: TrainableState, *, rollout_id: int) -> None:
        pending = self._ahead
        if pending is not None and not pending.joined:
            # rollout ahead: a weight write into engines that generate is refused
            raise PublicationError(f"publication of policy v{rollout_id} while the engines "
                                   f"generate rollout {pending.rollout_id}")
        if state.policy_version != rollout_id:
            raise PublicationError(
                f"publication of policy version {state.policy_version} "
                f"for rollout {rollout_id}"
            )
        outage = getattr(self, "engine_outage", None)
        if outage is not None and not outage.guard_publish(state, rollout_id):
            return  # engines gone; published after the engines are back
        expected_hash = state.policy_tensor_hash()
        # refused before any engine is touched when the version names other weights
        try:
            self.published_policies.check(rollout_id, expected_hash)
        except PolicyVersionConflict as error:
            raise PublicationError(str(error)) from error
        self.phase("publish", policy_version=rollout_id)
        delay = self.fault_injection.get("publish_delay_s")
        if delay:
            self.emit("rl_fault_injected", kind="publish_delay", seconds=delay,
                      policy_version=rollout_id)
            time.sleep(delay)
        result = self.publisher.publish(state)
        manifest = result.manifest
        if (
            manifest.publication_mode != "full"
            or manifest.target_policy_version != rollout_id
            or manifest.target_policy_hash != expected_hash
        ):
            raise PublicationError(
                "publisher acknowledged a different policy: "
                f"v{manifest.target_policy_version} {manifest.target_policy_hash}"
            )
        members = frozenset(self.rollout.members())
        # an engineless pool (trainer-only island) has no member to acknowledge;
        # every other pool must have at least one and all must acknowledge
        engineless = bool(getattr(self.rollout, "engineless", False))
        if (not members and not engineless) or result.members != members:
            missing = sorted(members - result.members)
            raise PublicationError(
                f"partial publication of policy v{rollout_id}; unacknowledged "
                f"rollout members: {missing}"
            )
        self._record_published_policy(rollout_id, expected_hash)
        self.expected_token = policy_token(rollout_id, expected_hash)
        self.published_version = rollout_id
        self.published_state = state
        if self.external_policy is not None:
            # Relay mode: the merged version this publication gates on
            from .merged_release import merged_version as _merged_version

            self.external_policy.published(rollout_id, _merged_version(self, state))
        self.sync.published(self, rollout_id=rollout_id, policy_hash=expected_hash)
        self.emit(
            "rl_publication",
            policy_version=rollout_id,
            **{
                "rl/policy_token": self.expected_token,
                # Only on a round whose policy content was not hashed (recorded tapes
                # of verified rounds stay byte-identical)
                **({"sync/publication_verified": False} if getattr(state, "verified", True) is False else {}),
                "sync/publication_payload_bytes": manifest.payload_bytes,
                "sync/publication_payload_hash": manifest.payload_hash,
                "sync/publication_members": sorted(result.members),
                **({} if getattr(self, "outer_version", None) is None
                   else {"sync/outer_version": self.outer_version}),
            },
        )

    def _record_published_policy(self, version: int, policy_hash: str) -> None:
        """Record a completed publication (checked before it started).

        The inference engines serve the plain version number; the version ->
        weight hash map is kept here and handed to the rollout side, which
        names every trajectory's policy in its evidence from it."""
        self.published_policies.record(version, policy_hash)
        self.published_policies.retain_from(self._policy_age_basis(version) - self._max_policy_age())
        setter = getattr(self.rollout, "set_published_policies", None)
        if callable(setter):
            setter(self.published_policies)

    def _policy_age_basis(self, version: int) -> int:
        """The version the published-policy window is kept against: ``version``,
        or a lower basis the island's buffer reader gates ``max_policy_age`` on
        (``policy_age_basis``: a synced trainer's merged version). The window must
        not forget a version the reader still accepts: the trajectory evidence of
        such a group names its policy from this map (``age_floor``: one basis)."""
        basis = getattr(self, "policy_age_basis", None)
        gate = basis() if callable(basis) else None
        return int(version) if gate is None else min(int(version), int(gate))

    def _continue_above_own_releases(self, start: Any) -> Any:
        """A sync session whose rounds count from 0 in every process (full
        parameter: ``continue_version_account_at``) over a store that already holds
        this island's releases (``published_policy_history``: a relaunch, or a peer
        recovery) continues its version account above them. The island's buffer
        holds groups its samplers generated with those releases, and a version
        number the store already names must never be published again with other
        weights (its groups would be named by the wrong policy, and a release at or
        below LATEST is never released: the samplers stay on LATEST). The start is
        ``max(the session's start, newest release + 1)``; the restored table
        (:meth:`_restore_published_policies`) then names the buffered groups.

        Sessions without the verb (they count their own account: a single
        trainer's ``LocalOnlySync.resume_at``, the decoupled snapshot) and stores
        without releases (a first start) are left as they are."""
        continue_at = getattr(self.sync, "continue_version_account_at", None)
        history = getattr(self, "published_policy_history", None)
        if not callable(continue_at) or not callable(history):
            return start
        released = sorted({int(version) for version, _ in history()})
        if not released or int(start.rollout_id) > released[-1]:
            return start
        rollout_id = released[-1] + 1
        continued = continue_at(self, rollout_id)
        if int(continued.rollout_id) != rollout_id or continued.state.policy_version != rollout_id:
            raise DriverError(f"{type(self.sync).__name__} continued its version account at "
                              f"v{continued.state.policy_version} (rollout {continued.rollout_id}), "
                              f"not above its releases at v{rollout_id}")
        self.emit("rl_version_account_continued", rollout_id=rollout_id,
                  session_start=int(start.rollout_id), latest_release_version=released[-1],
                  released_versions=released[-8:])
        return continued

    def _restore_published_policies(self, start_rollout_id: int) -> None:
        """A restarted island learns the versions published before it
        started, so groups the samplers generated with them pass the policy-age
        check. Only versions below the start version within the policy-age window
        are restored; the start version and later ones are published again.

        A session that counts its rounds from 0 and has releases continues above
        them first (:meth:`_continue_above_own_releases`), so its start here is above
        them and the table is restored. A start at rollout 0 (a first start, or a
        session without the verb) has nothing below it and reads no store."""
        history = getattr(self, "published_policy_history", None)
        if start_rollout_id <= 0 or not callable(history):
            return
        oldest = start_rollout_id - self._max_policy_age()
        restored = {}
        for version, policy_hash in history():
            version = int(version)
            if oldest <= version < start_rollout_id and policy_hash:
                restored[version] = str(policy_hash)
        if not restored:
            return
        for version, policy_hash in sorted(restored.items()):
            self.published_policies.record(version, policy_hash)
        setter = getattr(self.rollout, "set_published_policies", None)
        if callable(setter):
            setter(self.published_policies)
        self.emit("rl_published_policies_restored", rollout_id=start_rollout_id,
                  versions=sorted(restored))

    def _restore_base_policy(self, start: Any) -> None:
        """The base policy v0 is never released (the samplers start on the base
        checkpoint themselves), so no release record names it, yet a relaunch whose
        start version K is within ``max_policy_age`` of 0 reads groups of v0 inside
        its window: early in a run nearly every buffered group is one. Two records
        still name v0:

        * the weights this process loaded, when it restored no round cut and loaded
          the base checkpoint (``base_policy_is_start_state``: not a release,
          ``--rl-init-from-release``): the start state's hash is v0's;
        * the batch ledger restored with a round cut: round 0 was trained from v0
          and recorded its policy token.

        With neither (a cut whose ledger does not hold round 0), v0 stays unnamed and
        its groups are passed over like those of a pruned release
        (``rl_buffer_unidentified_policy_gate`` then says ``base_version_named`` False)."""
        start_rollout_id = int(start.rollout_id)
        if (start_rollout_id <= 0 or start_rollout_id - self._max_policy_age() > 0
                or not callable(getattr(self, "published_policy_history", None))
                or self.published_policies.hash_of(0) is not None):
            return
        policy_hash, source = None, None
        if getattr(self.sync, "continues_releases_without_cut", False):
            if getattr(self, "base_policy_is_start_state", False):
                policy_hash, source = start.state.policy_tensor_hash(), "start_state"
        elif self.ledger is not None:
            from .policy_age import token_version

            token = str((self.ledger.batch(0) or {}).get("policy_token") or "")
            if token_version(token) == 0:
                policy_hash, source = token.split(":", 2)[2], "ledger"
        if not policy_hash:
            return
        self.published_policies.record(0, str(policy_hash))
        setter = getattr(self.rollout, "set_published_policies", None)
        if callable(setter):
            setter(self.published_policies)
        self.emit("rl_base_policy_restored", rollout_id=start_rollout_id, source=source,
                  policy_hash=str(policy_hash))

    def _gate_unidentified_policies(self, start_rollout_id: int) -> None:
        """A relaunched trainer whose account continues over the store's releases
        (``published_policy_history``) starts at vK and reads its sample buffer on
        from an earlier position: a cut's watermark, or where the newest release is
        trained up to. The store keeps the newest two releases, so a group it reads
        inside the policy-age window may be of a version below K that no record
        names any more. Its policy cannot be identified; training it under a guessed
        label is not an option, and refusing it (PolicyIdentityError) stopped every
        start on the same group. The rollout side is told the versions below K this
        driver restored (``set_unidentified_policy_gate``); its reader consumes such
        a group untrained and counts it (``rl_buffer_unidentified_policy_skipped``).

        Only below K: versions from K on are this process's own publications, and a
        group naming an unpublished one, or a label with another hash, is still an
        identity error, as in a run that starts here (which gets no gate)."""
        setter = getattr(self.rollout, "set_unidentified_policy_gate", None)
        if (start_rollout_id <= 0 or not callable(setter)
                or not callable(getattr(self, "published_policy_history", None))):
            return
        known = sorted(v for v in self.published_policies.hashes() if v < start_rollout_id)
        setter(int(start_rollout_id), known)
        in_window = start_rollout_id - self._max_policy_age() <= 0
        self.emit("rl_buffer_unidentified_policy_gate", rollout_id=start_rollout_id,
                  start_version=int(start_rollout_id), known_versions=known,
                  # the base policy has no release record (_restore_base_policy)
                  **({"base_version_named": 0 in known} if in_window else {}))

    def _with_policy_labels(self, batch: RolloutBatchHandle) -> RolloutBatchHandle:
        """Name every group's generating policy by its label.

        A group reports the engine weight version of its tokens (the plain
        version number). The label comes from the published map; a version that
        no publication in the window recorded keeps its raw value, and the
        checks below refuse it."""
        published = self.published_policies
        labels = [published.label_of_engine_version(g.policy_token) for g in batch.groups]
        if all(label in (None, g.policy_token) for label, g in zip(labels, batch.groups)):
            return batch
        groups = tuple(
            g if label is None else dataclasses.replace(g, policy_token=label)
            for label, g in zip(labels, batch.groups)
        )
        return dataclasses.replace(batch, groups=groups)

    def _inject_exit(self, rollout_id: int) -> None:
        """Test-only: kill this island process (``exit_at_round`` in the first
        Modal container; ``exit_rejoined_after_rounds`` in the first re-run)."""
        import os

        self._rounds_in_process += 1
        if self.learner_id not in self.fault_injection.get("exit_islands", ()):
            return
        incarnation = os.environ.get(MODAL_INCARNATION_ENV, "0")
        if incarnation == "0":
            hit = self.fault_injection.get("exit_at_round") == rollout_id
        elif incarnation == "1":
            hit = self.fault_injection.get("exit_rejoined_after_rounds") == self._rounds_in_process
        else:
            hit = False
        if not hit:
            return
        self.emit("rl_fault_injected", kind="process_exit", rollout_id=rollout_id,
                  incarnation=int(incarnation), rounds_in_process=self._rounds_in_process)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(137)

    def _refuse_if_recovery_required(self) -> None:
        """3.7 (recovery-design.md F13): an island that opened in RECOVERY_REQUIRED
        (restart recovery impossible or failed) never publishes, generates or
        trains; the run fails before the first publication."""
        error = getattr(self.controller, "recovery_required", None) if self.controller else None
        if error:
            self.emit("rl_reconfiguration", rollout_id=None, result="RECOVERY_REQUIRED",
                      error=str(error), config_epoch=self.config_epoch)
            raise IslandRecoveryRequired(f"island is RECOVERY_REQUIRED: {error}")

    def _probe_nodes(self, rollout_id: int) -> None:
        """Before each round ask the controller whether every
        island node is still alive; a loss is RECOVERY_REQUIRED and ends the run
        (no partial-node training or generation)."""
        check = getattr(self.controller, "check_nodes", None) if self.controller else None
        if not callable(check):
            return
        error = check()
        if error:
            self.emit("rl_reconfiguration", rollout_id=rollout_id, result="RECOVERY_REQUIRED",
                      error=str(error), config_epoch=self.config_epoch)
            raise IslandRecoveryRequired(f"island is RECOVERY_REQUIRED: {error}")

    def _classify_failure(self, rollout_id: int | None, error: BaseException) -> None:
        """Failure-path node-loss attribution (tasks 3.3):
        when a round/publication fails on a multi-node island, the first symptom
        of a lost node is usually an engine error (e.g. no eligible rollout
        engines), long before the GCS marks the node DEAD.  Poll
        ``controller.check_nodes()`` for ``node_loss_grace_s``; a confirmed loss
        is journaled by the controller and emitted as RECOVERY_REQUIRED, and the
        run ends with ``DriverError`` chained to the original error.  If no node
        loss is confirmed in the grace period the original error propagates.
        Single-node islands / no controller never poll.  KeyboardInterrupt and
        SystemExit are never attributed."""
        if isinstance(error, (KeyboardInterrupt, SystemExit)):
            return
        if isinstance(error, IslandRecoveryRequired):
            return  # already attributed by _probe_nodes/_classify_failure
        if data_end_kind(error) is not None:
            return  # the end of the data is no node loss
        check = getattr(self.controller, "check_nodes", None) if self.controller else None
        if not callable(check) or not getattr(self.controller, "topology", None):
            return
        deadline = self.clock() + float(self.node_loss_grace_s)
        while True:
            try:
                lost = check()
            except Exception as probe_error:  # fail closed: probe failure counts as loss
                lost = f"node probe failed: {probe_error!r}"
            if lost:
                self.emit("rl_reconfiguration", rollout_id=rollout_id, result="RECOVERY_REQUIRED",
                          error=str(lost), config_epoch=self.config_epoch,
                          cause=f"{type(error).__name__}: {error}")
                raise IslandRecoveryRequired(f"island is RECOVERY_REQUIRED: {lost}") from error
            remaining = deadline - self.clock()
            if remaining <= 0:
                return
            self.sleep(min(float(self.node_loss_poll_s), remaining))

    def _confirm_recovery(self, rollout_id: int) -> None:
        """3.7 restart recovery: after the first full publication covered the
        rebuilt members, the controller verifies them (members, policy token,
        router admission, trainer layout, ledger) and reopens admission; a failed
        verification is RECOVERY_REQUIRED and ends the run (nothing consumed)."""
        confirm = getattr(self.controller, "confirm_recovery", None) if self.controller else None
        if not callable(confirm):
            return
        from .controller import RecoveryRequired

        pending = getattr(self.controller, "recovery_pending", None)
        try:
            confirm(self)
        except RecoveryRequired as error:
            self.emit("rl_reconfiguration", rollout_id=rollout_id, result="RECOVERY_REQUIRED",
                      error=str(error), config_epoch=self.config_epoch)
            raise IslandRecoveryRequired(f"island is RECOVERY_REQUIRED: {error}") from error
        if pending is not None:
            members = sorted(self.rollout.members())
            self.emit("rl_reconfiguration", rollout_id=rollout_id, result="RECOVERED",
                      recovery_id=pending.get("recovery_id"), config_epoch=self.config_epoch,
                      members=members)
            # A restart recovery re-serves the committed membership of an
            # epoch whose ``rl_membership`` record went on the *previous*
            # incarnation's tape (or never, when the learner died right at
            # COMMITTED). Re-emit it here so a tape-only consumer gets the
            # membership view of this epoch; the journal (epochs.json /
            # ``recovery verified``) is unchanged and stays authoritative.
            journal = getattr(self.controller, "journal", None)
            epochs = getattr(journal, "epochs", None)
            config_epoch = pending.get("config_epoch", self.config_epoch)
            self.emit("rl_membership", config_epoch=config_epoch, members=members,
                      tx_id=getattr(epochs, "last_tx_id", None), kind="recovered",
                      round=rollout_id, recovery_id=pending.get("recovery_id"))

    def _offload_trainer(self, rollout_id: int) -> None:
        self.phase("offload", rollout_id=rollout_id)
        self.trainer.offload()
        self._trainer_offloaded = True

    def _generate(self, rollout_id: int) -> RolloutBatchHandle:
        outage = getattr(self, "engine_outage", None)
        if outage is not None and outage.active:
            self._recover_engines(rollout_id, where="generate", error=None)
        self._before_generate(rollout_id, policy_version=rollout_id)
        self.phase("generate", rollout_id=rollout_id, policy_version=rollout_id)
        offload_rollout = getattr(self.rollout, "offload_after_generate", None)
        split_offload = callable(offload_rollout) and bool(getattr(self.rollout, "offloads_after_generate", False))
        if split_offload:
            self.rollout.defer_offload = True
        with self._load_sampler(rollout_id):
            # IR-3: the rollout side learns the target policy token up front.
            batch = self._generate_watched(rollout_id)
        # A colocated rollout that frees its memory after generating (Miles
        # --offload-rollout) does it in its own phase, not inside "generate"
        if split_offload:
            self.phase("rollout_offload", rollout_id=rollout_id)
            offload_rollout()
        return self._accept_batch(rollout_id, batch)

    def _generate_watched(self, rollout_id: int) -> Any:
        """``rollout.generate``; with an engine outage object a generation
        that lost its engines is rewound, the engines restored and the policy
        republished, and the batch generated again."""
        outage = getattr(self, "engine_outage", None)
        if outage is None:
            with self._trainer_watch(rollout_id, "generate"):
                return self.rollout.generate(rollout_id, expected_policy_version=self.expected_token)
        while True:
            read = getattr(self.rollout, "data_cursor", None)
            cursor = read() if callable(read) else None
            error: BaseException | None = None
            try:
                with outage.watch():
                    batch = self.rollout.generate(rollout_id, expected_policy_version=self.expected_token)
            except Exception as exc:  # noqa: BLE001 - classified right below
                if not outage.lost(exc):
                    raise
                error = exc
            else:
                if not outage.lost(None):
                    return batch
            self._rewind_lost_batch(rollout_id, cursor)
            self._recover_engines(rollout_id, where="generate", error=error)

    @contextmanager
    def _trainer_watch(self, rollout_id: int, where: str):
        """Around a wait for the round's batch: probe the trainer workers every
        ``trainer_probe_s`` (``trainer.watch_workers``). A worker found dead ends the
        wait (the backend interrupts it) and the island with RECOVERY_REQUIRED (LEAVE
        INFRA_FAILED, the launcher relaunches it), as a train call into the dead worker
        would have, instead of the island waiting with a dead trainer until the sample
        wait limit. No probe without ``trainer_probe_s`` or a trainer without the verb."""
        watch = getattr(self.trainer, "watch_workers", None)
        probe_s = getattr(self, "trainer_probe_s", None)
        if not callable(watch) or not probe_s or float(probe_s) <= 0:
            yield
            return
        with watch(float(probe_s)) as loss:
            try:
                yield
            except BaseException as error:
                if loss.reason is None:
                    raise
                self._raise_trainer_lost(rollout_id, where, loss.reason, error)
        if loss.reason is not None:  # the wait returned although a worker died meanwhile
            self._raise_trainer_lost(rollout_id, where, loss.reason, None)

    def _raise_trainer_lost(self, rollout_id: int, where: str, reason: str,
                            error: BaseException | None) -> None:
        self.emit("rl_reconfiguration", rollout_id=rollout_id, result="RECOVERY_REQUIRED",
                  error=str(reason), config_epoch=self.config_epoch, cause="trainer_worker_lost",
                  where=where)
        raise IslandRecoveryRequired(f"island is RECOVERY_REQUIRED: {reason}") from error

    def _rewind_lost_batch(self, rollout_id: int, cursor: Any) -> None:
        """The prompts of a lost batch are read again (best effort: the backend's
        ``seek_data_cursor``, when it has one)."""
        seek = getattr(self.rollout, "seek_data_cursor", None)
        result: Any = "no cursor"
        if cursor is not None and callable(seek):
            try:
                result = seek(cursor)
            except Exception as exc:  # noqa: BLE001
                result = f"seek failed: {type(exc).__name__}: {exc}"
        self.emit("rl_engine_outage", phase="batch_lost", rollout_id=rollout_id,
                  rewind=str(result)[:300])

    def _recover_engines(self, rollout_id: int | None, *, where: str,
                         error: BaseException | None) -> None:
        """Wait for the engines, restore them, publish the deferred policy
        (else republish the current one) to them."""
        outage = self.engine_outage
        record = outage.recover(rollout_id, where=where, error=error)
        deferred = outage.take_deferred()
        if deferred is not None:
            state, version = deferred
            self.publish(state, rollout_id=version)
        else:
            self._republish_current()
        self.emit("rl_engine_outage", phase="restored", rollout_id=rollout_id,
                  policy_version=self.published_version, outage=outage.outages,
                  **{k: v for k, v in record.items() if k not in ("phase", "rollout_id")})

    def _republish_current(self) -> None:
        """The published policy again, into engines that started without it."""
        state = getattr(self, "published_state", None)
        if state is None:
            raise PublicationError("engine outage: no published policy to restore")
        result = self.publisher.publish(state)
        members = frozenset(self.rollout.members())
        if result.manifest.target_policy_version != self.published_version or result.members != members:
            raise PublicationError(
                f"engine outage: republication of v{self.published_version} reached "
                f"{sorted(result.members)} of {sorted(members)}")

    def _before_generate(self, rollout_id: int, *, policy_version: int) -> None:
        """Refuse to start the batch of ``rollout_id`` unless the engines serve the
        complete publication of ``policy_version`` (serial: the same id; rollout
        ahead: one version behind) and admission is open."""
        if self.published_version != policy_version or self.expected_token is None:
            raise PublicationError(
                f"rollout {rollout_id} has no complete publication manifest"
            )
        if self.controller is not None and not self.controller.admission_open:
            # 3.3 admission fence: no new batch while a reconfiguration holds it.
            raise DriverError(f"generation of rollout {rollout_id} refused: admission fenced")
        if self.colocated and not self._trainer_offloaded:
            self._offload_trainer(rollout_id)
        if self.eval_overlap is not None:
            self.eval_overlap.before_generate(rollout_id)
        if self._gated:
            require(
                generate_blockers(self.profile, self._snapshot(rollout_id)),
                f"generation of rollout {rollout_id}",
            )

    def _accept_batch(self, rollout_id: int, batch: RolloutBatchHandle) -> RolloutBatchHandle:
        """Check a generated batch of ``rollout_id`` against the publication the
        engines served while they generated it (``published_version`` and
        ``expected_token``; the next publication waits for this check)."""
        if self.external_policy is not None:
            return self._accept_external_batch(rollout_id, batch)
        version = self.published_version
        if batch.rollout_id != rollout_id or batch.policy_version != version:
            raise PolicyIdentityError(
                f"rollout pool returned rollout {batch.rollout_id} "
                f"(policy v{batch.policy_version}) for rollout {rollout_id}"
            )
        batch = self._with_policy_labels(batch)
        stale = getattr(batch, "buffer_stale_groups", None)
        if stale is not None:
            # The sample-buffer reader consumed these groups without training
            # them (older than max_policy_age); one event per round, 0 included.
            positions = getattr(batch, "buffer_stale_positions", None)
            self.emit("rl_buffer_stale_skipped", rollout_id=rollout_id,
                      stale_groups=int(stale), max_policy_age=self._max_policy_age(),
                      # The dispenser positions of those groups (row runs)
                      **({"stale_positions": positions} if positions else {}),
                      **_buffer_fill(batch), **_stale_by_segments(batch))
        if (damaged := _damaged_payloads(batch)) is not None:
            self.emit("rl_buffer_damaged_payload_skipped", rollout_id=rollout_id, **damaged)
        if (duplicates := _duplicate_tasks(batch)) is not None:
            self.emit("rl_buffer_duplicate_task_skipped", rollout_id=rollout_id, **duplicates)
        unidentified = getattr(batch, "buffer_unidentified_groups", None)
        if unidentified:
            # Consumed untrained by the reader of a trainer that resumed behind its
            # releases (_gate_unidentified_policies): no record names their version.
            positions = getattr(batch, "buffer_unidentified_positions", None)
            self.emit("rl_buffer_unidentified_policy_skipped", rollout_id=rollout_id,
                      unidentified_policy_groups=int(unidentified),
                      versions=getattr(batch, "buffer_unidentified_versions", None),
                      max_policy_age=self._max_policy_age(),
                      **({"positions": positions} if positions else {}))
        violations = getattr(batch, "policy_age_violation", None)
        if violations:
            # IR-3 (age 0): a sample generated by a policy other than the
            # expected token was ABORTED on the rollout side; the driver never
            # trains on that batch silently.
            raise PolicyIdentityError(
                f"rollout {rollout_id}: {violations} sample(s) not generated by "
                f"{self.expected_token} (policy_age_violation)"
            )
        mismatched = batch.mismatched_groups(self.expected_token)
        segmented = tuple(g for g in batch.groups
                          if getattr(g, "policy_versions", None)
                          and set(g.policy_versions) != {version})
        limit = self._max_policy_age()
        if limit == 0 and segmented:
            # Limit 0: a token generated by an older version is never trained.
            raise PolicyIdentityError(
                f"rollout {rollout_id}: groups with tokens from older policy versions "
                f"(max_policy_age=0): {', '.join(g.group_id for g in segmented)}")
        if limit > 0 and (mismatched or segmented):
            # agentic-rollout-utilization 2.3: groups (or version segments) up to
            # max_policy_age versions old are accepted; the engine discards older
            # ones (policy_age.split_by_age), so one reaching here is an error.
            # Over-age groups (older than the window, otherwise well-formed) are
            # discarded and reported (_discard_over_age); identity errors stay fatal.
            from .policy_age import split_batch_ages

            # the same basis as the reader's gate and the published-policy window
            # (_policy_age_basis: a synced trainer's merged version)
            over_age, problems = split_batch_ages(
                tuple(dict.fromkeys(mismatched + segmented)), self._policy_age_basis(version), limit,
                {**self.published_policies.hashes(), version: batch.policy_hash})
            if problems:
                raise PolicyIdentityError(
                    f"rollout {rollout_id}: groups outside the policy-age window "
                    f"(max_policy_age={limit}): " + "; ".join(problems))
            if over_age:
                batch = self._discard_over_age(rollout_id, batch, over_age, version, limit)
            mismatched = ()
        if mismatched or policy_token(version, batch.policy_hash) != self.expected_token:
            detail = ", ".join(f"{g.group_id}={g.policy_token}" for g in mismatched)
            raise PolicyIdentityError(
                f"groups not sampled from {self.expected_token}: "
                f"{detail or batch.policy_hash}"
            )
        if not batch.groups:
            raise PolicyIdentityError(f"rollout {rollout_id} produced no complete group")
        if limit > 0:
            # Evidence: the generating policy of every accepted group (its
            # label carries the weight hash of that version), so a round's
            # trajectories can be matched against the publications.
            self.emit("rl_group_policies", rollout_id=rollout_id, groups=[
                [g.group_id, g.policy_token,
                 None if g.policy_versions is None else sorted(set(g.policy_versions))]
                for g in batch.groups])
        return self._finish_accept(rollout_id, batch)

    def _discard_over_age(self, rollout_id: int, batch: RolloutBatchHandle,
                          over_age: Sequence[Any], basis_version: int, limit: int
                          ) -> RolloutBatchHandle:
        """Drop groups older than the policy-age window from ``batch``.

        One ``rl_policy_age_discarded`` event names each group (id, oldest
        behavior version), the basis version and the limit, with the
        ``over_age_discarded_*`` counts the carry-over statistics use. The
        groups leave the trained data only through the rollout port's
        ``discard_groups(batch, group_ids)``; a rollout without it cannot drop
        them from its opaque payload, so the round is refused rather than
        silently trained (PolicyAgeExceeded)."""
        from .policy_age import oldest_version

        ids = tuple(g.group_id for g in over_age)
        self.emit("rl_policy_age_discarded", rollout_id=rollout_id,
                  basis_version=int(basis_version), max_policy_age=int(limit),
                  groups=[[g.group_id, oldest_version(g)] for g in over_age],
                  over_age_discarded_groups=len(over_age),
                  over_age_discarded_trajectories=sum(len(g.sample_ids) for g in over_age),
                  over_age_discarded_tokens=sum(int(g.token_count) for g in over_age))
        discard = getattr(self.rollout, "discard_groups", None)
        if not callable(discard):
            raise PolicyAgeExceeded(
                f"rollout {rollout_id}: groups older than max_policy_age={limit} "
                f"(basis v{basis_version}): {', '.join(ids)}; the rollout cannot drop "
                "them from its payload (no discard_groups) -- its reader must skip them")
        kept = discard(batch, ids)
        left = {g.group_id for g in kept.groups} & set(ids)
        if left:
            raise PolicyIdentityError(
                f"rollout {rollout_id}: discard_groups kept over-age groups {sorted(left)}")
        return kept

    def _accept_external_batch(self, rollout_id: int, batch: RolloutBatchHandle) -> RolloutBatchHandle:
        """Relay mode (``yeto.rl.engine.external_policy``): the groups were
        generated by merged cuts the syncer broadcast to spot samplers, not by this
        island's publications. The batch still names the publication the round
        trains from (``expected_token``); each group names the merged version of
        its cut, and its age is counted in merged versions against the trainer's
        merged version at that publication."""
        from .external_policy import EXTERNAL_MERGED_CUT

        version = self.published_version
        if batch.rollout_id != rollout_id or batch.policy_version != version:
            raise PolicyIdentityError(
                f"rollout pool returned rollout {batch.rollout_id} "
                f"(policy v{batch.policy_version}) for rollout {rollout_id}"
            )
        stale = getattr(batch, "buffer_stale_groups", None)
        if stale is not None:
            self.emit("rl_buffer_stale_skipped", rollout_id=rollout_id,
                      stale_groups=int(stale), max_policy_age=self._max_policy_age(),
                      **_buffer_fill(batch), **_stale_by_segments(batch))
        if (damaged := _damaged_payloads(batch)) is not None:
            self.emit("rl_buffer_damaged_payload_skipped", rollout_id=rollout_id, **damaged)
        if (duplicates := _duplicate_tasks(batch)) is not None:
            self.emit("rl_buffer_duplicate_task_skipped", rollout_id=rollout_id, **duplicates)
        violations = getattr(batch, "policy_age_violation", None)
        if violations:
            raise PolicyIdentityError(
                f"rollout {rollout_id}: {violations} sample(s) not generated by "
                f"{self.expected_token} (policy_age_violation)"
            )
        if policy_token(version, batch.policy_hash) != self.expected_token:
            raise PolicyIdentityError(
                f"rollout {rollout_id} does not train from {self.expected_token}: {batch.policy_hash}")
        merged = self.external_policy.merged_at(version)
        if merged is None:
            raise PolicyIdentityError(
                f"rollout {rollout_id}: no merged version was recorded for publication v{version}")
        limit = self._max_policy_age()
        problems, ages = self.external_policy.check_groups(batch.groups, merged, limit)
        if problems:
            raise PolicyIdentityError(
                f"rollout {rollout_id}: groups outside the merged policy-age window "
                f"(merged version {merged}, max_policy_age={limit}): " + "; ".join(problems))
        if not batch.groups:
            raise PolicyIdentityError(f"rollout {rollout_id} produced no complete group")
        # the trainer's own check before training applies the same rule (Miles
        # rollout.require_policy_tokens): its groups name merged versions, not publications
        batch = dataclasses.replace(batch, external_cut=(merged, limit))
        self.emit("rl_group_policies", rollout_id=rollout_id, kind=EXTERNAL_MERGED_CUT,
                  merged_version=merged, max_policy_age=limit,
                  ages={str(age): n for age, n in ages.items()}, groups=[
                      [g.group_id, g.policy_token,
                       None if g.policy_versions is None else sorted(set(g.policy_versions))]
                      for g in batch.groups])
        return self._finish_accept(rollout_id, batch)

    def _finish_accept(self, rollout_id: int, batch: RolloutBatchHandle) -> RolloutBatchHandle:
        """The checks after the policy identity of an accepted batch."""
        if self.eval_overlap is not None:
            self.eval_overlap.after_generate(
                rollout_id, token=self.expected_token, published_version=self.published_version
            )
        bad = [
            g.group_id
            for g in batch.groups
            if not (math.isfinite(g.reward_mean) and math.isfinite(g.reward_std))
        ]
        if bad:
            # NaN would read as "zero variance" in the gradient invariant and
            # poison the pooled reward statistics; refuse before training.
            raise StrictRlInvariantError(
                "nonfinite_reward",
                f"rollout {rollout_id}: non-finite reward in groups {bad}",
            )
        return batch

    def _check_gradient(self, rollout_id: int, batch, receipt, metrics) -> None:
        if not receipt.optimizer_step_succeeded:
            raise RoundFailedError(f"rollout {rollout_id}: optimizer step failed")
        grad_norm = float(metrics.grad_norm)
        if not math.isfinite(grad_norm):
            if self.nan_skip is None:
                raise StrictRlInvariantError(
                    "nonfinite_grad_norm", f"rollout {rollout_id}: grad_norm={grad_norm}"
                )
            # Miles dropped the optimizer step (weights unchanged); count it and go on
            stop = self.nan_skip.skipped_round()
            self.emit("rl_nan_skip", rollout_id=rollout_id, grad_norm=str(grad_norm),
                      groups=len(batch.groups), **self.nan_skip.fields())
            if stop:
                raise StrictRlInvariantError("nan_skip_breaker", f"rollout {rollout_id}: {stop}")
            return
        if self.nan_skip is not None:
            self.nan_skip.finite_round()
        # Per-algorithm rule (rl-algorithm-capabilities); default GRPO:
        # some group has non-zero reward variance, exactly as in the original driver. A
        # description without the per-algorithm API keeps the original rule.
        r0_expects = any(g.reward_std > 0 for g in batch.groups)
        judge = getattr(self.algorithm, "gradient_expectation", None)
        if callable(judge):
            expects_gradient, relaxed_by = judge(batch, metrics)
        else:
            expects_gradient, relaxed_by = r0_expects, None
        if expects_gradient and grad_norm == 0.0:
            if relaxed_by and relaxed_by.startswith("tightened:"):
                # A mechanism rule requires a gradient the original rule cannot see.
                raise StrictRlInvariantError(
                    "zero_grad_norm_with_required_gradient",
                    f"rollout {rollout_id}: {relaxed_by[len('tightened:'):]} requires a "
                    "gradient but grad_norm is 0; adapter gradients are not flowing",
                )
            raise StrictRlInvariantError(
                "zero_grad_norm_with_nonzero_advantages",
                f"rollout {rollout_id}: non-zero advantages produced grad_norm 0; "
                "adapter gradients are not flowing",
            )
        if grad_norm == 0.0 and r0_expects:
            # A declared mechanism legitimately lifted the expectation; the
            # event names how (full mask vs a mechanism's gradient rule).
            masked = bool(relaxed_by) and relaxed_by.startswith("masked:")
            self.emit(
                "rl_zero_gradient_masked" if masked else "rl_zero_gradient_rule_relaxed",
                rollout_id=rollout_id,
                masked_fraction=metrics.masked_fraction,
                relaxed_by=relaxed_by,
            )

    def _stats(self, rollout_id, batch, metrics, rollout_seconds, train_seconds):
        reward_mean, reward_std = _pooled_reward(batch)
        groups = len(batch.groups)
        return LocalRoundStats(
            island_id=self.learner_id,
            local_round_id=rollout_id + 1,
            base_policy_version=rollout_id,
            active_groups=groups,
            completed_groups=groups,
            cancelled_groups=int(batch.aborted),
            completed_trajectories=sum(_group_trials(g) for g in batch.groups),
            action_tokens=sum(int(g.token_count) for g in batch.groups),
            tool_wait_seconds=float(getattr(batch, "tool_wait_seconds", None) or 0.0),
            group_p50_seconds=0.0,
            group_p95_seconds=0.0,
            group_p99_seconds=0.0,
            reward_mean=reward_mean,
            reward_std=reward_std,
            zero_variance_group_ratio=sum(g.reward_std == 0 for g in batch.groups) / groups,
            mean_kl=metrics.mean_kl,
            ess_ratio=metrics.ess_ratio,
            clip_fraction=metrics.clip_fraction,
            # Not measured here: the engine step exposes no update norm. None, never a fake 0.0;
            # the decoupled bridge fills it from submitted fragment deltas when it has any.
            delta_l2_norm=None,
            rollout_seconds=rollout_seconds,
            train_seconds=train_seconds,
            train_step=metrics.train_step,
            loss=metrics.loss,
            pg_loss=metrics.pg_loss,
            # None for a round YETO_RL_NAN_SKIP skipped (non-finite, no optimizer step)
            grad_norm=metrics.grad_norm if math.isfinite(float(metrics.grad_norm)) else None,
            lr=metrics.lr,
            applied_lr=None if not metrics.applied_lrs else min(metrics.applied_lrs),
            applied_lrs=metrics.applied_lrs or None,
            # Was never set, so every rl_local_round carried null
            nonzero_advantage_count=_nonzero_advantage_count(batch),
            **_dynamic_filter_counts(batch),
        )

    def _train_fields(self, batch, metrics, train_seconds: float) -> dict[str, Any]:
        """fleet-dashboard 1.2/1.3: round training stats for ``rl_round_trained``."""
        probe = getattr(self.trainer, "round_metrics", None)
        train_metrics = dict(probe() or {}) if callable(probe) else {}
        tokens = sum(int(g.token_count) for g in batch.groups)
        fields: dict[str, Any] = {
            "train_step": metrics.train_step,
            "train_metrics": {str(k): float(v) for k, v in train_metrics.items()},
            "step_seconds": float(train_seconds),
            "tok_per_s": tokens / train_seconds if train_seconds > 0 else None,
        }
        summary = getattr(batch, "batch_summary", None) or {}
        for key in BATCH_SUMMARY_KEYS:
            fields[key] = summary.get(key)
        for key in BATCH_SUMMARY_OPTIONAL_KEYS:
            if summary.get(key) is not None:
                fields[key] = summary[key]
        by_bucket = getattr(batch, "batch_summary_by_bucket", None)
        if by_bucket:  # rl-eval-difficulty-buckets 4.1; absent = old field set
            fields["batch_summary_by_bucket"] = {str(b): dict(v) for b, v in by_bucket.items()}
        compaction = getattr(batch, "compaction", None)
        if compaction:  # context compaction (W&B train/compaction/*); absent = old field set
            fields["compaction"] = dict(compaction)
        agentic = getattr(batch, "agentic", None)
        if agentic:  # gateway call accounting (Miles records_generate, verl HarborAgentLoop); absent = old field set
            fields["agentic"] = dict(agentic)
        # A buffer trainer (its batch came from the sample buffer) has no
        # rollout-side batch summary: add the trained batch's pooled reward and
        # the step's grad norm, which the dashboard's per-round charts read
        # (they were empty). Other tapes keep their field set.
        if getattr(batch, "buffer_stale_groups", None) is None:
            return fields
        if batch.groups:
            mean, std = _pooled_reward(batch)
            if math.isfinite(mean):
                fields["reward_mean"] = mean
                fields["reward_std"] = std if math.isfinite(std) else None
        grad_norm = getattr(metrics, "grad_norm", None)
        if isinstance(grad_norm, (int, float)) and math.isfinite(grad_norm):
            fields["grad_norm"] = float(grad_norm)
        # The PPO KL of a buffer step is 0 by construction (one optimizer step on
        # the batch's own old logprobs); its policy drift is the train-vs-rollout
        # KL, written as ``mean_kl``. The dashboard reads train_rollout_kl and
        # ppo_kl from train_metrics and shows them apart (train-rollout KL / PPO KL).
        kl = train_metrics.get("train_rollout_kl")
        if isinstance(kl, (int, float)) and math.isfinite(kl):
            fields["mean_kl"] = float(kl)
        return fields

    def _guard_sources(self, rollout_id: int, batch, train_metrics: dict[str, Any]) -> None:
        """YETO_RL_XHW_GUARD: judge each sampler source of this buffer round
        (``rl_xhw_mismatch``) and hand the actions to the reader for the next takes."""
        tokens = getattr(batch, "buffer_source_tokens", None)
        if self.xhw_guard is None or tokens is None:
            return
        try:
            event = self.xhw_guard.observe(rollout_id, tokens, train_metrics,
                                           source_groups=getattr(batch, "buffer_source_groups", None))
        except XhwGuardStop as exc:
            self.emit("rl_xhw_mismatch", rollout_id=rollout_id, stop=str(exc))
            raise StrictRlInvariantError("xhw_guard_stop", str(exc)) from exc
        event["rollout_stats"] = getattr(batch, "buffer_source_stats", None)
        event["quarantined_groups"] = getattr(batch, "buffer_xhw_quarantined", None)
        event["downweighted_groups"] = getattr(batch, "buffer_xhw_downweighted", None)
        event.pop("schema", None)
        event.pop("rollout_id", None)
        self.emit("rl_xhw_mismatch", rollout_id=rollout_id, **event)
        acted = int(event["quarantined_groups"] or 0) + int(event["downweighted_groups"] or 0)
        if acted:  # the reader applied the last round's actions: one record per round
            trainer_breakers.trip(trainer_breakers.XHW_GUARD, self.emit, action=self.xhw_guard.action,
                                  count=acted, detail=f"rollout {rollout_id}: {acted} groups quarantined "
                                  "or downweighted", legacy_event="rl_xhw_mismatch")
        if callable(self.xhw_actions_sink):
            self.xhw_actions_sink(event["actions"])

    def _mismatch_fields(self) -> dict[str, Any]:
        """Mismatch metrics with profile/epoch/transport labels; nothing when absent."""
        probe = getattr(self.trainer, "algorithm_metrics", None)
        values = dict(probe() or {}) if callable(probe) else {}
        if not values:
            return {}
        return {"mismatch": values, **{f"label/{k}": v for k, v in self._labels().items()}}

    load_sample_interval_s = 5.0
    #: first load sample this many seconds into generate (None: min(1 s, interval)).
    #: fnA try27: generate lasted ~5 s == interval, so a first sample at +interval
    #: mostly landed after generate finished -> 0 rl_load_sample.
    load_sample_first_delay_s: float | None = None
    # fleet-dashboard 2.1/2.2 (opt-in; None = not started, tape unchanged).
    heartbeat_interval_s: float | None = None
    resource_sample_interval_s: float | None = None
    # rl_breaker_status snapshots (yeto.breakers.status.StatusThread, not started yet); None: none
    breaker_status: Any = None
    _resource_sampler: Any = None

    def _heartbeat_state(self) -> dict[str, Any]:
        span = getattr(self, "_last_phase", None) or (None, None)
        return {
            "phase": span[0],
            "rollout_id": span[1],
            "policy_version": self.published_version,
            "trained_version": self.trained_version,
            "rounds_completed": self.rounds_completed,
            **self._labels(),
        }

    @contextmanager
    def _telemetry_threads(self):
        """2.1/2.2: heartbeat + resource sampler for the duration of ``run``."""
        from .telemetry import HeartbeatThread, ResourceSampler

        threads = []
        try:
            if self.heartbeat_interval_s:
                threads.append(HeartbeatThread(
                    self.emit, self._heartbeat_state, interval_s=self.heartbeat_interval_s,
                    clock=self.clock).start())
            if self.resource_sample_interval_s:
                self._resource_sampler = ResourceSampler(
                    self.emit, interval_s=self.resource_sample_interval_s, clock=self.clock,
                    labels=self._labels)
                threads.append(self._resource_sampler.start())
            if self.breaker_status is not None:
                threads.append(self.breaker_status.start())
            yield
        finally:
            for thread in threads:
                thread.stop()

    @contextmanager
    def _load_sampler(self, rollout_id: int):
        """1.7 (observe only): sample engine in-flight counts while generating."""
        probe = getattr(self.rollout, "load_sample", None)
        if not self.observe or not callable(probe):
            yield
            return
        import threading

        stop = threading.Event()

        interval = self.load_sample_interval_s
        first = self.load_sample_first_delay_s
        first = min(1.0, interval) if first is None else first

        def loop() -> None:
            delay = first
            while not stop.wait(delay):
                delay = interval
                try:
                    sample = probe()
                except Exception as exc:  # noqa: BLE001 - observation must not kill the sampler
                    import logging

                    logging.getLogger(__name__).warning(
                        "yeto load_sample probe raised %s: %s", type(exc).__name__, exc)
                    continue
                sampler = getattr(self, "_resource_sampler", None)
                if sample is not None and sampler is not None:
                    # 2.2: peaks come from the resource sampler's NVML probe
                    sample = dict(sample)
                    for key, value in sampler.take_peaks().items():
                        if sample.get(key) is None:
                            sample[key] = value
                if sample is not None:
                    self.emit("rl_load_sample", rollout_id=rollout_id, **sample,
                              t=self.clock(), profile_hash=self.profile_hash,
                              epoch=self.config_epoch,
                              weight_transport=self.weight_transport)

        thread = threading.Thread(target=loop, name="yeto-load-sampler", daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join(timeout=self.load_sample_interval_s + 5)
            # One terminal probe after generate so a
            # round whose loads mostly land after the last tick still leaves a
            # final ``rl_load_sample`` (``terminal=True``). Observe only, so it runs
            # off the round's critical path (a synchronous probe cost ~0.1 s/round).
            self._join_terminal_probe()
            self._terminal_probe = threading.Thread(
                target=self._terminal_load_sample, args=(probe, rollout_id),
                name="yeto-load-sample-terminal", daemon=True)
            self._terminal_probe.start()

    def _join_terminal_probe(self) -> None:
        """Wait (bounded) for the previous round's terminal load probe: at most one runs."""
        thread = getattr(self, "_terminal_probe", None)
        if thread is not None:
            thread.join(timeout=self.load_sample_interval_s + 5)
            self._terminal_probe = None

    def _terminal_load_sample(self, probe: Callable[[], Any], rollout_id: int) -> None:
        try:
            sample = probe()
        except Exception as exc:  # noqa: BLE001 - observation must not kill the round
            import logging

            logging.getLogger(__name__).warning(
                "yeto terminal load_sample probe raised %s: %s", type(exc).__name__, exc)
            return
        if sample is not None:
            self.emit("rl_load_sample", rollout_id=rollout_id, **dict(sample),
                      t=self.clock(), profile_hash=self.profile_hash,
                      epoch=self.config_epoch,
                      weight_transport=self.weight_transport, terminal=True)

    def _emit_round_labels(self, rollout_id, batch, metrics) -> None:
        """Per-round algorithm metrics carry the same profile/epoch/transport labels."""

        values = {
            "rl/clip_fraction": metrics.clip_fraction,
            "rl/masked_fraction": getattr(metrics, "masked_fraction", None),
            "rl/mean_kl": metrics.mean_kl,
            "rl/ess_ratio": metrics.ess_ratio,
            "rl/groups": len(batch.groups),
            "rl/aborted_groups": int(batch.aborted),
            # Terminal filtered vs non-terminal carried_over; None when
            # the engine does not report it (never inferred from aborted).
            "rl/filtered_groups": batch.filtered,
            "rl/carried_over_groups": batch.carried_over,
        }
        # rl-algo-supplement 2.6: the engine's over-sampling tally; nothing when
        # not reported (older Miles image, no over-sampling)
        for key, value in sorted((getattr(batch, "over_sampling", None) or {}).items()):
            values[f"rl/over_sampling/{key}"] = value
        placeholder = getattr(batch, "placeholder_logprob_tokens", None)
        if placeholder is not None:  # absent when not reported
            values["rl/placeholder_logprob_tokens"] = int(placeholder)
        extra = getattr(self.trainer, "algorithm_metrics", None)
        if callable(extra):
            values.update({str(k): v for k, v in dict(extra() or {}).items()})
        self.emit("rl_round_labels", rollout_id=rollout_id, t=self.clock(), **self._labels(),
                  **values)

    def _emit_harness_mismatches(self, rollout_id: int, batch: Any) -> None:
        """Observe only: one ``rl_harness_mismatch`` per TITO session
        mismatch record the rollout reported (rollout_meta_hook truncated and
        capped them; the cap is re-applied here for engines that do not)."""
        records = getattr(batch, "tito_session_mismatch_records", None)
        if not records:
            return
        from .timeline import (HARNESS_MISMATCH_EVENT, HARNESS_MISMATCH_MAX_PER_ROUND,
                               HARNESS_MISMATCH_SCHEMA)

        for record in tuple(records)[:HARNESS_MISMATCH_MAX_PER_ROUND]:
            fields = {k: record.get(k) for k in HARNESS_MISMATCH_SCHEMA
                      if k not in ("rollout_id", "policy_version")}
            self.emit(HARNESS_MISMATCH_EVENT, rollout_id=rollout_id,
                      policy_version=int(getattr(batch, "policy_version", rollout_id)),
                      t=self.clock(), **self._labels(), **fields)

    def _max_policy_age(self) -> int:
        """agentic-rollout-utilization 2.3: the profile's limit (0 without a
        profile), or 0 once the 3.5 governor fell back (never back up)."""
        governor = getattr(self, "_policy_age_governor", None)
        if governor is not None:
            return governor.limit
        profile = getattr(self, "profile", None)
        return int(getattr(profile, "max_policy_age", 0) or 0)

    def _govern_policy_age(self, rollout_id: int, metrics: Any) -> None:
        """agentic-rollout-utilization 3.2/3.5: report the cross-version truncated
        fraction; warn above the threshold and fall back to limit 0 for the rest
        of the run above the fallback threshold. Limit 0: nothing happens."""
        fraction = getattr(metrics, "cross_version_truncated_fraction", None)
        if self._max_policy_age() == 0 or fraction is None:
            return
        from .version_segments import PolicyAgeGovernor

        governor = getattr(self, "_policy_age_governor", None)
        if governor is None:
            governor = self._policy_age_governor = PolicyAgeGovernor(self._max_policy_age())
        seen = len(governor.events)
        before = governor.limit
        governor.observe(rollout_id, float(fraction))
        for event in governor.events[seen:]:
            fields = {k: v for k, v in event.items() if k != "event"}
            self.emit(event["event"], t=self.clock(), **fields)
        if governor.limit != before:
            setter = getattr(self.rollout, "set_max_policy_age", None)
            if callable(setter):
                setter(governor.limit)

    def _emit_rollout_cutoff(self, rollout_id: int, batch: Any) -> None:
        """agentic-rollout-utilization 1.2: one ``rl_rollout_cutoff`` per round whose
        over-sampled rollout cut off in-flight groups (policy-age limit 0: discarded).
        Nothing is emitted when nothing was cut off or nothing is reported."""
        from .rollout_cutoff import CUTOFF_EVENT, cutoff_report

        report = cutoff_report(batch)
        if report is None:
            return
        self.emit(CUTOFF_EVENT, rollout_id=rollout_id,
                  policy_version=int(getattr(batch, "policy_version", rollout_id)),
                  t=self.clock(), **self._labels(), **report.fields())

    def _emit_carry_over(self, rollout_id: int, batch: Any) -> None:
        """agentic-rollout-utilization 4.1: one ``rl_rollout_carry_over`` per round of a
        limit > 0 run (carried in / back, discarded over the limit, cross-version
        tokens and truncation). Limit 0: nothing (default tapes unchanged).
        A rollout that overlaps training (fully_async) reports its own
        ``execution_mode``; it replaces the profile's step-scheduling label."""
        fields = getattr(batch, "carry_over", None)
        if not fields:
            return
        fields = dict(fields)
        groups = getattr(batch, "groups", ()) or ()
        gate = gate_from_carry_over(fields, kept=len(groups),
                                    backend=getattr(batch, "backend", None) or "unknown")
        if gate:  # Its own event per round
            self.emit(OFFPOLICY_GATE_EVENT, rollout_id=rollout_id,
                      policy_version=int(getattr(batch, "policy_version", rollout_id)),
                      t=self.clock(), **self._labels(), **gate)
        self.emit("rl_rollout_carry_over", rollout_id=rollout_id,
                  policy_version=int(getattr(batch, "policy_version", rollout_id)),
                  t=self.clock(), **{**self._labels(), **dict(fields)},
                  trained_groups_with_older_tokens=sum(
                      1 for g in groups if getattr(g, "policy_versions", None)
                      and min(g.policy_versions) < rollout_id),
                  cross_version_truncated_fraction=getattr(
                      batch, "cross_version_truncated_fraction", None))

    def _emit_trajectory_rewards(self, rollout_id: int, batch: Any) -> None:
        """rl-fn-codex-rollout 1.0 (observe only): one ``rl_trajectory_reward`` per
        trained sample the rollout reported (task_id + reward), capped per round."""
        records = getattr(batch, "trajectory_rewards", None)
        if not records:
            return
        from .timeline import (TRAJECTORY_REWARD_EVENT, TRAJECTORY_REWARD_MAX_PER_ROUND,
                               TRAJECTORY_REWARD_OPTIONAL, TRAJECTORY_REWARD_SCHEMA)

        for record in tuple(records)[:TRAJECTORY_REWARD_MAX_PER_ROUND]:
            fields = {k: record.get(k) for k in TRAJECTORY_REWARD_SCHEMA
                      if k not in ("rollout_id", "policy_version")}
            fields.update({k: record[k] for k in TRAJECTORY_REWARD_OPTIONAL if k in record})
            self.emit(TRAJECTORY_REWARD_EVENT, rollout_id=rollout_id,
                      policy_version=int(getattr(batch, "policy_version", rollout_id)),
                      t=self.clock(), **self._labels(), **fields)

    def _emit_round_data_rows(self, rollout_id: int, batch: Any) -> None:
        """Task assignment (observe only): one ``rl_round_data_rows`` with every
        --data row the round trained, as compact runs (not capped per sample)."""
        rows = getattr(batch, "round_data_rows", None)
        if not rows:
            return
        from .data_split import run_row_count
        from .timeline import ROUND_DATA_ROWS_EVENT

        runs = [[int(v) for v in run] for run in rows["rows"]]
        self.emit(ROUND_DATA_ROWS_EVENT, rollout_id=rollout_id,
                  policy_version=int(getattr(batch, "policy_version", rollout_id)),
                  t=self.clock(), **self._labels(), samples=int(rows["samples"]),
                  row_count=run_row_count(runs), rows=runs)

    def _is_final_round(self, rollout_id: int) -> bool:
        probe = getattr(self.sync, "is_final_round", None)
        return bool(probe(self, rollout_id=rollout_id)) if callable(probe) else False

    # rl-eval-difficulty-buckets 5.2: optional exporter that writes the
    # published policy of an eval version to the durable eval store and queues it
    # for the eval island; the driver never waits for that evaluation. None = off.
    eval_export: Callable[..., Mapping[str, Any] | None] | None = None
    # rl-eval-difficulty-buckets 2.2: start-time hold-out check report,
    # written into rl_driver_start as ``eval_guard`` only when set.
    eval_guard_report: Mapping[str, Any] | None = None
    # rl-per-island-tasks: this island's task ids and prompt-file SHA256, written
    # into rl_driver_start as ``island_tasks`` only when the island has its own list.
    island_tasks: Mapping[str, Any] | None = None
    # Task assignment: the island's row slot "I/N" (``data_split.DataSlot``),
    # recorded in rl_driver_start only when the island reads a part of --data.
    data_slot: str | None = None
    # The task dispenser's streams and the ones this island takes
    # ({"streams": [...], "accept": [...] | None}), in rl_driver_start only when set.
    data_streams: Mapping[str, Any] | None = None
    # This island's code identity, written into
    # rl_driver_start with ``semantic_sha256`` only when set.
    code_pack_digest: str | None = None
    code_pack_mode: str | None = None  # None: the transition (source tree hash)
    # The island's StartPhases; the first
    # optimizer step records ``first_step_done`` (None: not recorded).
    start_phases: Any = None
    # Rollout ahead (``rollout_ahead`` module, --rl-rollout-ahead): 1 = the
    # engines generate the next round's batch while the trainer trains this
    # round and runs its sync boundary; 0 = serial rounds. Set by the adapter entry.
    rollout_ahead: int = 0
    _ahead: PendingBatch | None = None  # the batch the engines generate ahead

    def _export_eval_version(self, rollout_id: int, *, final: bool) -> None:
        state = self.published_state
        if self.eval_export is None or state is None:
            return
        manifest = self.eval_export(rollout_id, state, self.expected_token, final=final)
        if manifest:
            self.emit("rl_eval_export", policy_version=rollout_id,
                      **{"rl/policy_token": manifest.get("rl/policy_token")},
                      policy_tensor_hash=manifest.get("policy_tensor_hash"),
                      bytes=sum(int(f.get("bytes", 0)) for f in (manifest.get("files") or {}).values()),
                      seconds=manifest.get("export_seconds"), final=bool(final))

    def _maybe_eval(self, rollout_id: int, *, force: bool = False, defer: bool = False) -> None:
        self._export_eval_version(rollout_id, final=force and rollout_id != 0)
        if self.evaluate is None or not self.eval_interval:
            return
        if not force and rollout_id % self.eval_interval:
            return
        if defer and self.eval_overlap is not None:
            # 2.3: started after the next generation, joined before the next publish.
            self.eval_overlap.schedule(
                rollout_id, token=self.expected_token, published_version=self.published_version
            )
            return
        self.phase("eval", rollout_id=rollout_id)
        metrics = self.evaluate(rollout_id)
        self.emit(
            "rl_eval",
            policy_version=rollout_id,
            **{"rl/policy_token": self.expected_token},
            **{f"eval/{k}": float(v) for k, v in dict(metrics).items()},
        )

    def _join_eval(self) -> None:
        if self.eval_overlap is None:
            return
        done = self.eval_overlap.before_publish(
            token=self.expected_token, published_version=self.published_version
        )
        if done is None:
            return
        if self.observe and done["begin"] is not None and done["end"] is not None:
            # The eval's real interval (recorded inside the eval coroutine), not
            # the generate->join window, so overlap with train is falsifiable.
            self.emit(
                "rl_timeline_span", task="eval", role="rollout", kind="compute",
                start=done["begin"], end=done["end"], rollout_id=done["rollout_id"],
                profile_hash=self.profile_hash, epoch=self.config_epoch,
            )
        self.emit(
            "rl_eval",
            policy_version=done["rollout_id"],
            overlapped=True,
            **{"rl/policy_token": done["token"]},
            **{f"eval/{k}": float(v) for k, v in done["metrics"].items()},
        )

    def run_round(self, rollout_id: int) -> SyncBoundary:
        self.at_safe_point = False
        # An island in RECOVERY_REQUIRED never prepares or trains
        # another batch; the safe point already raised, this guards the ledger path itself.
        if self.controller is not None and getattr(self.controller, "recovery_required", None):
            raise IslandRecoveryRequired(f"island is RECOVERY_REQUIRED: {self.controller.recovery_required}")
        self._probe_nodes(rollout_id)
        started = time.monotonic()
        self._inject_round_delay(rollout_id)
        batch = self._take_batch(rollout_id)
        rollout_seconds = time.monotonic() - started
        if self.ledger is not None:
            self.ledger.prepare(batch, policy_token=_batch_token(batch))
        try:
            self._start_ahead(rollout_id + 1)
            boundary = self._train_round(rollout_id, batch, rollout_seconds)
        except BaseException as error:
            self._abandon_ahead()
            if self.ledger is not None and self.ledger.state(rollout_id) == "prepared":
                self.ledger.discard(rollout_id, error=f"{type(error).__name__}: {error}")
            self._classify_failure(rollout_id, error)
            raise
        # Every island's wall time per round, whatever its placement
        # (generate + train + outer boundary + publish), for cross-island comparison.
        self.emit("rl_round_wall", rollout_id=rollout_id, placement=self.placement_kind,
                  round_seconds=time.monotonic() - started, rollout_seconds=rollout_seconds)
        return boundary

    # -- rollout ahead (``rollout_ahead`` module) ----------------------------------
    def _refuse_unsupported_rollout_ahead(self) -> None:
        problems = rollout_ahead_problems(self)
        if problems:
            raise DriverError(f"rollout_ahead {self.rollout_ahead} needs " + "; ".join(problems))

    def _take_batch(self, rollout_id: int) -> RolloutBatchHandle:
        """The batch that trains in ``rollout_id``: the one the engines generated
        ahead during the previous round, else one generated now (serial)."""
        pending, self._ahead = self._ahead, None
        if pending is None:
            return self._generate(rollout_id)
        if pending.rollout_id != rollout_id or not pending.joined:
            raise DriverError(f"rollout {rollout_id}: the batch generated ahead is rollout "
                              f"{pending.rollout_id} (joined: {pending.joined})")
        return pending.batch

    def _start_ahead(self, rollout_id: int) -> None:
        """Start the batch of ``rollout_id`` on the engines with the policy published
        now (one version behind the policy that will train it), before the trainer
        trains ``rollout_id - 1``. Nothing starts after a known final round."""
        if not self.rollout_ahead or self._is_final_round(rollout_id - 1):
            return
        outage = getattr(self, "engine_outage", None)
        if outage is not None and (outage.active or not outage.port.engines_alive()):
            return  # the next round generates serially after the engines are back
        self._before_generate(rollout_id, policy_version=rollout_id - 1)
        read = getattr(self.rollout, "data_cursor", None)
        cursor = read() if self.data_positions is not None and callable(read) else None
        pending = PendingBatch(rollout_id=rollout_id, policy_version=rollout_id - 1, handle=None,
                               data_cursor=cursor, started_at=time.monotonic(),
                               started_clock=self.clock())
        pending.sampler.enter_context(self._load_sampler(rollout_id))
        try:
            pending.handle = self.rollout.start_generate(
                rollout_id, expected_policy_version=self.expected_token)
        except BaseException:
            pending.sampler.close()
            raise
        self._ahead = pending

    def _join_ahead(self, *, stop: bool) -> None:
        """Wait for the batch the engines generate ahead, so the publication that
        follows may write their weights, and check it against the publication that
        generated it. ``stop``: the run ends; the batch is discarded untrained."""
        pending = self._ahead
        if pending is None:
            return
        self._ahead = None  # a failed join leaves nothing in flight
        self.phase("generate_wait", rollout_id=pending.rollout_id,
                   policy_version=pending.policy_version)
        waited = time.monotonic()
        failure: Exception | None = None
        data_end = False
        outage = getattr(self, "engine_outage", None)
        try:
            with pending.sampler:
                if outage is None:
                    with self._trainer_watch(pending.rollout_id, "generate_wait"):
                        batch = self.rollout.finish_generate(pending.handle)
                else:
                    batch = self._finish_ahead_watched(pending, stop=stop)
            if not stop:
                pending.batch = self._accept_batch(pending.rollout_id, batch)
        except Exception as error:
            data_end = not stop and self._ends_on_data_end(error)
            if not (stop or data_end):
                raise
            # nothing trains a discarded batch; only idle engines matter. A
            # batch that met the end of the data ends the run after this round
            failure = error
            if data_end:
                self._data_end = error
        self._emit_ahead(pending, wait_seconds=time.monotonic() - waited,
                         discarded=stop or data_end, failure=failure)
        if not (stop or data_end):
            self._ahead = pending

    def _finish_ahead_watched(self, pending: PendingBatch, *, stop: bool) -> Any:
        """Join the batch generated ahead; lost engines -> restore them and
        generate that batch again now, with the policy it was started with (the one
        still published: the next publication comes after this join)."""
        outage = self.engine_outage
        error: BaseException | None = None
        try:
            with outage.watch():
                batch = self.rollout.finish_generate(pending.handle)
        except Exception as exc:  # noqa: BLE001 - classified right below
            if not outage.lost(exc):
                raise
            error = exc
        else:
            if not outage.lost(None):
                return batch
        if stop:
            raise error or EnginesLost("engines lost while the final batch generated ahead")
        self._rewind_lost_batch(pending.rollout_id, pending.data_cursor)
        self._recover_engines(pending.rollout_id, where="generate_wait", error=error)
        return self._generate_watched(pending.rollout_id)

    def _emit_ahead(self, pending: PendingBatch, *, wait_seconds: float, discarded: bool,
                    failure: Exception | None) -> None:
        """One event per batch generated ahead. ``generate_seconds`` runs from its
        start to the end of the join: the generation time when ``wait_seconds`` > 0,
        an upper bound otherwise."""
        self.emit(ROLLOUT_AHEAD_EVENT, rollout_id=pending.rollout_id,
                  policy_version=pending.policy_version,
                  generate_seconds=time.monotonic() - pending.started_at,
                  wait_seconds=wait_seconds,
                  **({"discarded": True} if discarded else {}),
                  **({"error": f"{type(failure).__name__}: {failure}"} if failure else {}))
        if self.observe:
            self.emit("rl_timeline_span", task="generate", role="rollout", kind="compute",
                      start=pending.started_clock, end=self.clock(), rollout_id=pending.rollout_id,
                      profile_hash=self.profile_hash, epoch=self.config_epoch,
                      weight_transport=self.weight_transport)

    def _abandon_ahead(self) -> None:
        """A round failed (or the run ends) with a batch still generating ahead: stop
        its observation and ask the pool to drop it; the original error comes first."""
        pending, self._ahead = self._ahead, None
        if pending is None or pending.joined:
            return
        pending.sampler.close()
        cancel = getattr(self.rollout, "cancel_generate", None)
        if callable(cancel):
            try:
                cancel(pending.handle)
            except Exception:  # noqa: BLE001 - must not mask the round's own error
                pass

    def _inject_round_delay(self, rollout_id: int) -> None:
        """Test-only slow island: sleep before the rollout, inside the round wall time."""
        delay = self.fault_injection.get("round_delay_s")
        islands = self.fault_injection.get("round_delay_islands")
        if not delay or (islands is not None and self.learner_id not in islands):
            return
        self.emit("rl_fault_injected", kind="round_delay", seconds=delay, rollout_id=rollout_id)
        time.sleep(delay)

    def _train_round(self, rollout_id: int, batch: RolloutBatchHandle,
                     rollout_seconds: float) -> SyncBoundary:
        if self.progress is not None:
            self.progress.after_generate(
                rollout_id=rollout_id,
                policy_token=_batch_token(batch),
                metrics={**_round_metrics(batch), "rollout_seconds": rollout_seconds},
            )
        if self.colocated:
            self.phase("onload", rollout_id=rollout_id)
            self.trainer.onload()
            self._trainer_offloaded = False
        if self._gated:
            # Every group carries the published token (checked in _generate);
            # the batch is one complete, single-policy batch.
            snap = self._snapshot(
                rollout_id,
                ready_group_ids=tuple(g.group_id for g in batch.groups),
                group_policy_versions={g.group_id: batch.policy_version for g in batch.groups},
                inflight_batches=1,
            )
            # The batch size is the engine's (partial rollouts / filtering may
            # yield fewer groups, as in the original driver); only policy identity is gated here.
            blockers = [
                b for b in train_blockers(self.profile, snap) if "complete groups ready" not in b
            ]
            require(blockers, f"train step of rollout {rollout_id}")
        self.phase("train", rollout_id=rollout_id)
        started = time.monotonic()
        receipt = self.trainer.train_step(batch)
        train_seconds = time.monotonic() - started
        if self.start_phases is not None:
            self.start_phases.mark_once("first_step_done")
        raw = self.trainer.step_metrics()
        metrics = raw if isinstance(raw, TrainStepMetrics) else TrainStepMetrics(**dict(raw))
        rollout_fraction = getattr(batch, "cross_version_truncated_fraction", None)
        late = getattr(self.rollout, "late_cross_version_fraction", None)
        if rollout_fraction is None and callable(late):
            # Estimated in the background while this step trained (Miles fully_async)
            rollout_fraction = late(rollout_id)
        if metrics.cross_version_truncated_fraction is None and rollout_fraction is not None:
            # agentic-rollout-utilization 4.1: an engine that estimates the
            # cross-version truncation on the rollout side (Miles carry-over)
            # reports it on the batch; the trainer metric wins when both exist.
            metrics = dataclasses.replace(
                metrics, cross_version_truncated_fraction=float(rollout_fraction))
        self._check_gradient(rollout_id, batch, receipt, metrics)
        self.trained_version = rollout_id + 1
        # rl-resume-from-checkpoint: a round cut records the next round's lr from this
        self.last_applied_lrs = list(metrics.applied_lrs) if metrics.applied_lrs else None
        if self.ledger is not None:
            self.ledger.optimizer_applied(
                rollout_id, input_batch_hash=getattr(receipt, "input_batch_hash", None)
            )
        # Per-round accounting of this island (rl-algo-grpo-knobs 7.2,
        # rl-algo-seq-and-adv): what was trained, masked and counted.
        train_fields = self._train_fields(batch, metrics, train_seconds)
        self.emit(
            "rl_round_trained",
            rollout_id=rollout_id,
            trained_groups=len(batch.groups),
            trained_samples=sum(len(g.sample_ids) for g in batch.groups),
            trained_sample_ids_sha256=_sample_ids_sha256(batch),
            masked_fraction=metrics.masked_fraction,
            clip_fraction=metrics.clip_fraction,
            **(policy_age_fields(batch.groups, self._policy_age_basis(self.published_version))
               if self.published_version is not None else {}),
            # agentic-rollout-utilization 3.2 (only when reported: default tapes unchanged)
            **({"cross_version_truncated_fraction": metrics.cross_version_truncated_fraction}
               if getattr(metrics, "cross_version_truncated_fraction", None) is not None else {}),
            applied_lrs=list(metrics.applied_lrs) if metrics.applied_lrs else None,
            # rl_local_round dynamic_filter_* provenance: generated/dropped are
            # counted from the all-samples hook; replacement_attempts is a proxy
            # (= groups not trained), not the engine's actual resample count.
            **(
                {"dynamic_filter_source": {
                    "generated_groups": "all_samples_hook_completed_groups",
                    "dropped_groups": "all_samples_hook_not_trained",
                    "replacement_attempts": "proxy_filtered",
                }}
                if getattr(batch, "filtered", None) is not None
                else {}
            ),
            nonzero_advantages=getattr(batch, "nonzero_advantages", None),
            # Terminal ``filtered`` at sample level: samples of trained
            # groups masked by a spec-selected sample filter; None when
            # no sample filter is configured.
            filtered_samples=_filtered_samples(batch),
            tool_wait_seconds=getattr(batch, "tool_wait_seconds", None),
            submitted_groups=getattr(batch, "submitted_groups", None),
            aborted_in_flight_groups=getattr(batch, "aborted_in_flight_groups", None),
            **self._mismatch_fields(),
            # YETO_RL_NAN_SKIP on: the run's skip tally (only then: default tapes unchanged)
            **({"nan_skipped": self.nan_skip.skipped, "nan_skip_fraction": self.nan_skip.fields()["nan_skip_fraction"]}
               if self.nan_skip is not None else {}),
            # fleet-dashboard 1.2/1.3 (optional fields, None when unreported)
            **train_fields,
            # The rollout data cursor after this batch (only
            # when the rollout reports it, i.e. --rl-elastic metadata; else absent)
            **({"data_cursor": dict(batch.data_cursor)}
               if getattr(batch, "data_cursor", None) else {}),
        )
        self._guard_sources(rollout_id, batch, train_fields.get("train_metrics") or {})
        self._emit_critic_round(rollout_id)
        self.local_step += (
            int(self.profile.optimizer_steps_per_round) if self.profile is not None else 1
        )
        stats = self._stats(rollout_id, batch, metrics, rollout_seconds, train_seconds)
        self._emit_rollout_cutoff(rollout_id, batch)
        self._emit_carry_over(rollout_id, batch)
        self._govern_policy_age(rollout_id, metrics)
        if self.observe:
            self._emit_round_labels(rollout_id, batch, metrics)
            self._emit_harness_mismatches(rollout_id, batch)
            self._emit_trajectory_rewards(rollout_id, batch)
            self._emit_round_data_rows(rollout_id, batch)
        # Zero-LR invariant: a non-final round must not commit a zero update.
        require_nonzero_learning_rate(stats, final_round=self._is_final_round(rollout_id))
        self.phase("sync", rollout_id=rollout_id)
        boundary = self.sync.boundary(self, rollout_id=rollout_id, stats=stats)
        if self.ledger is not None:
            self.ledger.outer_recorded(rollout_id, next_policy_version=rollout_id + 1)
        self._record_data_position(rollout_id)
        self._commit_round_data(rollout_id)
        self._export_hf_round(rollout_id, boundary)
        self._join_eval()
        self._join_ahead(stop=boundary.stop)
        if self.colocated and self.publish_offloaded:
            # A round cut due at the next safe point writes the trainer state now,
            # while it is resident, instead of waking the offloaded trainer for it
            cut_due = getattr(self.sync, "cut_due", None)
            if callable(cut_due) and cut_due(rollout_id + 1):
                self.phase("checkpoint", rollout_id=rollout_id)
                self.sync.prepare_cut(self, rollout_id=rollout_id + 1, state=boundary.state)
            self._offload_trainer(rollout_id)
        self.publish(boundary.state, rollout_id=rollout_id + 1)
        self._close_span()
        self._emit_round_phases(rollout_id, train_seconds=train_seconds,
                                tokens=sum(int(g.token_count) for g in batch.groups))
        self.rounds_completed += 1
        return boundary

    # -- reconfiguration safe point (3.1) -------------------------------------
    def safe_point_snapshot(self, rollout_id: int) -> ReadinessSnapshot:
        """The island at a round boundary (serial safe point).

        Reached only between ``publish`` of rollout ``rollout_id`` and its
        generation: the previous optimizer step returned (no gradient
        accumulation open), its batch was consumed, the outer boundary returned
        a non-stop result and every member acknowledged the policy. Engine
        in-flight counts come from the rollout's optional ``trajectory_load``
        probe; without it the serial boundary itself proves that no request is
        active (``generate`` returned).
        """
        probe = getattr(self.trainer, "grad_accumulation_open", None)
        grad_open = bool(probe()) if callable(probe) else False
        load_probe = getattr(self.rollout, "trajectory_load", None)
        load = load_probe() if callable(load_probe) else None
        load = dict(load or {})
        unconsumed = self.ledger.unconsumed() if self.ledger is not None else []
        return ReadinessSnapshot(
            rollout_id=rollout_id,
            optimizer_step=self.rounds_completed,
            trained_policy_version=(
                self.trained_version if self.trained_version is not None else rollout_id
            ),
            published_policy_version=(
                self.published_version if self.published_version is not None else -1
            ),
            publication_complete=self.expected_token is not None,
            active_requests=int(load.get("active_requests") or 0),
            tool_wait=int(load.get("tool_wait") or 0),
            # 2.3: a deferred/overlapped eval still holds the rollout role; the
            # controller's WAIT_SAFE refuses to drain/remove until it is joined.
            eval_in_flight=self.eval_overlap.in_flight if self.eval_overlap is not None else 0,
            inflight_batches=len(unconsumed),
            grad_accumulation_open=grad_open,
            driver_safe_point=self.at_safe_point,
            config_epoch=self.config_epoch,
        )

    def outer_phase(self, rollout_id: int) -> str:
        """The outer-sync phase at this safe point (3.8; pause_audit.OUTER_PHASES)."""
        from .pause_audit import PAUSABLE_PHASE

        probe = getattr(self.sync, "outer_phase", None)
        return str(probe(self, rollout_id=rollout_id)) if callable(probe) else PAUSABLE_PHASE

    def refuse_reconfiguration_for_finalization(self, rollout_id: int) -> None:
        """3.8/X6: once the run is finalizing no switch may start; a pending
        request is cancelled (journaled) and later requests are rejected."""
        if self.controller is None:
            return
        refuse = getattr(self.controller, "enter_finalization", None)
        if not callable(refuse):
            return
        poll = getattr(self.controller, "poll_commands", None)
        if callable(poll):
            poll()
        cancelled = refuse(rollout_id=rollout_id)
        for request_id in cancelled:
            self.emit("rl_reconfiguration", rollout_id=rollout_id, result="CANCELLED",
                      request_id=request_id, error="finalization refuses reconfiguration",
                      config_epoch=self.config_epoch)

    def safe_point(self, rollout_id: int) -> str | None:
        """Offer the controller the round-boundary safe point; returns its result phase."""
        self.at_safe_point = True
        cut = getattr(self.sync, "at_safe_point", None)
        if callable(cut):  # Round cut (LocalOnlySync + store)
            cut(self, rollout_id=rollout_id)
        if self.controller is None:
            return None
        poll = getattr(self.controller, "poll_commands", None)
        if callable(poll):
            poll()
        if self.elastic_hook is not None:
            # recommend: record a suggestion; auto: AutoController.step -> the same
            # controller.request entry, executed below in this very safe point.
            self.elastic_hook.at_safe_point(self, rollout_id)
        if not self.controller.has_pending() and not self.controller.recovery_required:
            return None
        # A reconfiguration syncs the checkpoint store itself; no round cut may still
        # be committing it in the background
        join_commit = getattr(getattr(self.sync, "round_cuts", None), "join_commit", None)
        if callable(join_commit):
            join_commit(self)
        epoch_before = self.config_epoch
        self.phase("reconfigure", rollout_id=rollout_id, config_epoch=epoch_before)
        from .controller import RecoveryRequired

        # 2.3 + 3.x: an eval scheduled but not yet started (it starts after the
        # next generation, on whatever rollout members the reconfiguration leaves).
        eval_due = (
            {"eval_due": None if self.eval_overlap.due is None else self.eval_overlap.due[0]}
            if self.eval_overlap is not None else {}
        )
        outer_phase = self.outer_phase(rollout_id)
        try:
            result = self.controller.run_at_safe_point(
                self, self.safe_point_snapshot(rollout_id), outer_phase=outer_phase
            )
        except RecoveryRequired as error:
            self.emit("rl_reconfiguration", rollout_id=rollout_id, result="RECOVERY_REQUIRED",
                      error=str(error), config_epoch=self.config_epoch, **eval_due)
            raise IslandRecoveryRequired(f"island is RECOVERY_REQUIRED: {error}") from error
        if result is not None:
            # the reason of a refusal (REBUILT_OLD: structured publication cause + the
            # disagreeing engine ids) rides on the tape record
            outcome = getattr(self.controller, "last_outcome", None) or {}
            why = ({k: outcome[k] for k in ("error", "cause", "inconsistent_engines")
                    if k in outcome} if outcome.get("phase") == result else {})
            self.emit("rl_reconfiguration", rollout_id=rollout_id, result=result,
                      config_epoch_from=epoch_before, config_epoch=self.config_epoch,
                      members=sorted(self.rollout.members()), **why, **eval_due)
        return result

    # -- same-shape trainer rebuild (4.4) --------------------------------------
    def rebuild_trainer(self, rebuild: Callable[[], Any], *, cut_policy_hash: str) -> Any:
        """Replace the trainer behind the ports and re-publish the same policy (4.4).

        Called at a safe point. ``rebuild`` swaps the handle behind the
        adapter's swappable actor and restores the cut (e.g. a closure over the
        backend's same-shape rebuild helper); the port objects
        stay, so there is no rebind, no ``initialize`` and no
        ``after_local_train`` (the sync session is not called). Before and
        after, the trainer's policy hash must equal the cut's
        ``progress.policy_hash`` and the currently published policy; the
        re-publication goes through the same publisher/member check as
        :meth:`publish` but does not notify the sync session (no outer effect).
        """
        state = self.published_state
        if state is None or self.published_version is None:
            raise RebuildNotStarted("trainer rebuild before any publication")
        if not self.at_safe_point:
            raise RebuildNotStarted("trainer rebuild outside a safe point")
        published_hash = state.policy_tensor_hash()
        if cut_policy_hash != published_hash:
            raise RebuildNotStarted(
                f"cut policy {cut_policy_hash} is not the published policy {published_hash}"
            )
        self.phase("rebuild", rollout_id=self.published_version)
        result = rebuild()
        restored = self.policy_state.export().policy_tensor_hash()
        if restored != cut_policy_hash:
            raise StrictRlInvariantError(
                "policy_hash_mismatch_after_rebuild",
                f"restored trainer holds {restored}, the cut holds {cut_policy_hash}",
            )
        rollout_id = self.published_version
        if self._rollout_colocated():
            # Colocated: the engines share the GPUs and still hold exactly this
            # policy (checked above: restored == cut == published), resident since
            # the last publish. Publishing again would ask the inference engine to
            # resume weights that were never offloaded (SGLang: KeyError 'weights',
            # scheduler exit), so the
            # engines are left as they are; only the trainer was rebuilt.
            members = frozenset(self.rollout.members())
            self.emit(
                "rl_trainer_rebuilt",
                policy_version=rollout_id,
                republished=False,
                republish_skipped="colocated: engines already hold the published policy",
                **{"rl/policy_token": self.expected_token,
                   "sync/publication_members": sorted(members)},
            )
            return result
        result_pub = self.publisher.publish(state)
        manifest = result_pub.manifest
        if (manifest.target_policy_version != rollout_id
                or manifest.target_policy_hash != cut_policy_hash):
            raise PublicationError("re-publication after rebuild acknowledged another policy")
        members = frozenset(self.rollout.members())
        engineless = bool(getattr(self.rollout, "engineless", False))
        if (not members and not engineless) or result_pub.members != members:
            raise PublicationError(
                f"partial re-publication after rebuild; missing {sorted(members - result_pub.members)}"
            )
        self.emit(
            "rl_trainer_rebuilt",
            policy_version=rollout_id,
            **{"rl/policy_token": self.expected_token,
               "sync/publication_members": sorted(result_pub.members)},
        )
        return result

    def _rollout_colocated(self) -> bool:
        describe = getattr(self.placement, "describe", None)
        kind = getattr(describe(), "kind", None) if callable(describe) else None
        if kind is not None:
            return kind == "colocated"
        return self.execution_mode == "colocated-serial"

    def _restore_data_cursor(self, start_rollout_id: int) -> None:
        """Restart (strict ``SyncStart.rollout_id`` = v > 0): seek the rollout data
        source to the cursor recorded after rollout v-1 drew its prompts.

        The trainer restarts from the syncer's authoritative policy and the
        ledger rebases to v, but a restarted rollout process starts its data
        source where a fresh run's would (e.g. offset 0, group index 0 in the
        backend's data source). Its group ids ARE that counter, so rollout v
        would re-draw the groups trained in rollout 0 and ``ledger.prepare``
        refuses them (GPU evidence a4s8-2r2 r6: ``groups ['g0'..'g3'] were
        already trained in rollout 0`` on every restart attempt). Fail closed:
        a recorded cursor the pool cannot seek to, a seek that does not land on
        the recorded cursor, or no recorded cursor for a restart above 0 on a
        pool that reports cursors -> DriverError (no silent re-training)."""
        if start_rollout_id <= 0:
            return
        owner = getattr(self, "data_position_owner", None)
        if owner is not None:
            # The island reads no data source (a synced trainer reads its
            # buffer lane, whose cursor log resumes it); no data cursor to restore.
            self.emit("rl_data_cursor_restored", rollout_id=start_rollout_id, source=owner)
            return
        seek = getattr(self.rollout, "seek_data_cursor", None)
        from_cut = getattr(self.sync, "resume_data_cursor", None)
        cut_cursor = from_cut() if callable(from_cut) else None
        if cut_cursor is not None and callable(seek):
            # Resume from a round cut: the cut read the data source at the safe
            # point (after fully_async put its untrained groups back), so
            # its cursor wins over the ledger's per-round record.
            landed = seek(cut_cursor)
            landed = None if landed is None else {k: int(v) for k, v in dict(landed).items()}
            if landed != cut_cursor:
                raise DriverError(f"restart at rollout {start_rollout_id}: data source seek "
                                  f"to the cut's cursor {cut_cursor} landed on {landed}")
            confirm = getattr(getattr(self, "trainer", None), "confirm_resumed_data_cursor", None)
            if callable(confirm):  # the landed cursor vs the cut's resume manifest
                confirm(landed)
            self.emit("rl_data_cursor_restored", rollout_id=start_rollout_id, source="round_cut",
                      data_cursor=dict(landed))
            return
        cursor = self.ledger.restart_cursor(start_rollout_id) if self.ledger is not None else None
        fallback = getattr(self.sync, "restart_cursor_fallback", None)
        # The whole-round fallback is for an island with NO record of rollout v-1
        # (empty/absent ledger: fresh container, joined at base_version > 0). A
        # ledger that recorded v-1 without a cursor stays fail-closed below.
        unrecorded = self.ledger is None or self.ledger.state(start_rollout_id - 1) is None
        if cursor is None and unrecorded and callable(seek) and callable(fallback):
            # Elastic and strict sessions: advance by whole rounds from the
            # fresh position.
            read = getattr(self.rollout, "data_cursor", None)
            wanted = fallback(read() if callable(read) else None, start_rollout_id)
            if wanted is not None:
                landed = seek(wanted)
                landed = None if landed is None else {k: int(v) for k, v in dict(landed).items()}
                if landed != wanted:
                    raise DriverError(f"restart at rollout {start_rollout_id}: data source seek "
                                      f"to {wanted} landed on {landed}")
                self.emit("cursor_restored", rollout_id=start_rollout_id, source="base_version",
                          data_cursor=dict(landed))
                return
        if cursor is None:
            optional = getattr(self, "data_cursor_optional", None)
            if optional is not None:
                # The island draws nothing from the data source (a buffer trainer):
                # a launch with no cut and no ledger record of rollout v-1 (a new
                # container that continues above the store's releases) leaves it as is.
                self.emit("rl_data_cursor_restored", rollout_id=start_rollout_id, source=optional,
                          data_cursor=None)
                return
            if callable(seek):
                raise DriverError(
                    f"restart at rollout {start_rollout_id}: the ledger holds no data cursor "
                    f"for rollout {start_rollout_id - 1}; the data source cannot be resumed"
                )
            return  # pools without a seekable data source (fakes) report no cursor
        if not callable(seek):
            raise DriverError(
                f"restart at rollout {start_rollout_id}: the ledger recorded data cursor "
                f"{cursor} but the rollout pool cannot seek its data source"
            )
        landed = seek(cursor)
        landed = None if landed is None else {k: int(v) for k, v in dict(landed).items()}
        if landed != {k: int(v) for k, v in cursor.items()}:
            raise DriverError(
                f"restart at rollout {start_rollout_id}: data source seek to {cursor} "
                f"landed on {landed}"
            )
        self.emit("rl_data_cursor_restored", rollout_id=start_rollout_id,
                  data_cursor=dict(landed))

    def _resume_data_position(self) -> None:
        """Task assignment (``data_position`` module doc): a process that joined
        a running pool continues at the island's last recorded data position; a
        process that starts the run writes a start record. Fail closed: a recorded
        position the pool cannot seek to, or a seek that lands elsewhere, raises."""
        log = self.data_positions
        if log is None:
            return
        read = getattr(self.rollout, "data_cursor", None)
        if not getattr(self.sync, "joined_running_pool", False):
            self._write_data_position(log.start, read() if callable(read) else None)
            return
        record = log.last()
        if record is None or record.cursor is None:
            self.emit("rl_data_position_unknown", slot=log.slot,
                      reason="no recorded data position" if record is None
                      else "the last record has no data cursor")
            return
        seek = getattr(self.rollout, "seek_data_cursor", None)
        if not callable(seek):
            raise DriverError(f"rejoin: the data position log holds {record.cursor} but the "
                              "rollout pool cannot seek its data source")
        landed = seek(record.cursor)
        landed = None if landed is None else {k: int(v) for k, v in dict(landed).items()}
        if landed != record.cursor:
            raise DriverError(f"rejoin: data source seek to the recorded position "
                              f"{record.cursor} landed on {landed}")
        self.emit("rl_data_position_restored", after_round=record.round, slot=log.slot,
                  data_cursor=dict(landed))

    def _record_data_position(self, rollout_id: int) -> None:
        """Task assignment: the data cursor after this round's sync boundary.
        Rollout ahead: the cursor read before the next batch drew its prompts, so a
        relaunch draws that untrained batch's rows again."""
        log = self.data_positions
        read = getattr(self.rollout, "data_cursor", None)
        if log is None or not callable(read):
            return
        pending = self._ahead
        cursor = pending.data_cursor if pending is not None else read()
        self._write_data_position(log.record, rollout_id, cursor)

    def _export_hf_round(self, rollout_id: int, boundary: SyncBoundary) -> None:
        """--rl-export-hf-rounds: this round's model as an HF directory in the store
        (``hf_export`` module doc), before the next publication; ``final`` is the
        round whose boundary stops the island (before its final ACK)."""
        exports = self.hf_exports
        if exports is None or not exports.due(rollout_id, final=boundary.stop):
            return
        from .hf_export import HF_EXPORT_EVENT

        self.phase("hf_export", rollout_id=rollout_id)
        record = exports.export(rollout_id, policy_version=boundary.state.policy_version,
                                final=boundary.stop)
        self.emit(HF_EXPORT_EVENT, rollout_id=rollout_id, t=self.clock(), **record)

    def _write_data_position(self, write: Callable[..., None], *fields: Any) -> None:
        """A record the store refuses costs a relaunch some rows read again, never
        the round: the failure goes on the tape and the island trains on."""
        try:
            write(*fields)
        except OSError as error:
            self.emit("rl_data_position_write_failed", error=f"{type(error).__name__}: {error}")

    def _emit_critic_round(self, rollout_id: int) -> None:
        """rl-algo-critic-family 4.4: per-round critic record on the tape (layout
        hashes, param mode, init source, critic weight hash, value metrics).
        Nothing for a critic-free algorithm, so its tape is unchanged."""

        execution = getattr(self.algorithm, "execution", None)
        probe = getattr(self.trainer, "critic_round_receipt", None)
        if execution is None or not execution.needs_critic or not callable(probe):
            return
        receipt = probe(rollout_id)
        if receipt is not None:
            self.emit("rl_critic_round", **receipt.to_event())

    def _critic_run_problems(self) -> list[str]:
        """rl-algo-critic-family 2.3: critic run-level rejections of the
        composition root (before any engine verb)."""

        execution = getattr(self.algorithm, "execution", None)
        if execution is None or not execution.needs_critic:
            return []
        from yeto.rl.algos.critic import critic_run_problems

        return critic_run_problems(self.algorithm, {
            "elastic": self.elastic_hook is not None,
            "sync_preset": getattr(self.sync, "OUTER_SYNC_KIND", None),
        })

    # ``--rl-ledger-set-aside-before T`` (unix seconds; ``yeto run up`` sets it on a trainer
    # restart): rounds recorded before T belong to an earlier launch
    ledger_set_aside_before: float | None = None

    def _set_aside_ledger_of_a_base_restart(self, start_rollout_id: int) -> None:
        """A launch that restored no round cut starts from the weights its process loaded:
        at rollout 0, or at vK when the store holds releases up to vK (the version
        account continues above them, ``LocalOnlySync.continues_releases_without_cut``).
        Rounds an earlier launch recorded in the ledger on the island's volume are not
        this history: ``rebase`` would refuse the ones at or above the start (LedgerError)
        after the whole trainer start-up, and ``prepare`` every group they trained that
        the buffer hands over again. With ``ledger_set_aside_before`` and every recorded
        round older than it, the earlier ledger moves to ``ledger.before-<ts>`` instead.
        A round recorded by this launch (an in-place restart) is still refused."""
        cutoff = self.ledger_set_aside_before
        from_base = start_rollout_id == 0 or bool(
            getattr(self.sync, "continues_releases_without_cut", False))
        recorded = self.ledger.recorded_rollouts() if from_base and cutoff is not None else []
        set_aside = getattr(self.ledger, "set_aside", None)
        if not recorded or not callable(set_aside):
            return
        last = self.ledger.last_recorded_at()
        if last is None or last >= float(cutoff):
            return  # this launch's own rounds (or no time to tell): rebase refuses them
        import time as _time

        dest = set_aside(_time.strftime("%Y%m%dT%H%M%SZ", _time.gmtime()))
        self.emit("rl_ledger_set_aside", rollout_id=start_rollout_id, recorded_rollouts=recorded[-8:],
                  recorded_count=len(recorded), moved_to=str(dest),
                  why="start from the base (rollout 0) over a ledger of an earlier attempt"
                  if start_rollout_id == 0 else
                  "start without a round cut above the store's releases over a ledger of "
                  "an earlier attempt")

    def run(self) -> TrainableState:
        with self._telemetry_threads():
            return self._run()

    def _run(self) -> TrainableState:
        self.handshake()
        self._refuse_if_recovery_required()
        self._refuse_unsupported_rollout_ahead()
        failure: BaseException | None = None
        try:
            try:
                start = None
                try:
                    start = session_start = self.sync.start(self)
                    start = self._continue_above_own_releases(start)
                    self._restore_published_policies(start.rollout_id)
                    self._restore_base_policy(start)
                    self._gate_unidentified_policies(start.rollout_id)
                    # A continued account (_continue_above_own_releases) only moves the
                    # version labels: the trainer state is the session's (a full-parameter
                    # island: the syncer's fragments), not the earlier process's rounds, and
                    # its data goes on at its data position log. So the ledger set-aside,
                    # the rebase (an earlier process's applied round is superseded, never
                    # recovered into the outer state) and the data cursor see the session's
                    # own start.
                    if self.ledger is not None:
                        self._set_aside_ledger_of_a_base_restart(session_start.rollout_id)
                        self.ledger.rebase(session_start.rollout_id)
                        self._restore_data_cursor(session_start.rollout_id)
                    elif callable(getattr(self.sync, "restart_cursor_fallback", None)):
                        # 0.23: an elastic island without --rl-elastic has no batch
                        # ledger, yet must still not re-draw rounds below base_version
                        # (1b: rollouts 3, 4 re-trained rollouts 0, 1). Same
                        # for a strict island relaunched at v > 0 (verl V2 island 1).
                        self._restore_data_cursor(session_start.rollout_id)
                    self._resume_data_position()
                    state = start.state
                    self.publish(state, rollout_id=start.rollout_id)
                    self._confirm_recovery(start.rollout_id)
                except BaseException as error:
                    self._classify_failure(
                        start.rollout_id if start is not None else None, error)
                    raise
                self._maybe_eval(start.rollout_id, force=start.rollout_id == 0,
                                 defer=not start.finished)
                rollout_id = start.rollout_id
                finished = start.finished
                data_end: BaseException | None = None
                while not finished:
                    if self.max_rollouts is not None and rollout_id >= self.max_rollouts:
                        raise DriverError("run reached max_rollouts without a stop")
                    self.safe_point(rollout_id)
                    self._inject_exit(rollout_id)
                    try:
                        boundary = self.run_round(rollout_id)
                    except BaseException as error:
                        if not self._ends_on_data_end(error):
                            raise
                        # The samplers ended and nothing trainable is left;
                        # The task dispenser has no rows left for this island.
                        # The rounds so far are trained and published: end FINISHED
                        self._emit_data_end(rollout_id, error)
                        if rollout_id == start.rollout_id:
                            self._refuse_zero_round_data_end(rollout_id, error)
                        data_end = error
                        break
                    state = boundary.state
                    rollout_id += 1
                    if self._data_end is not None and not boundary.stop:
                        # the batch generated ahead met the end of the data: the
                        # round just trained is the last one (``_join_ahead``)
                        self._emit_data_end(rollout_id, self._data_end)
                        data_end = self._data_end
                        break
                    self._maybe_eval(rollout_id, force=boundary.stop, defer=not boundary.stop)
                    finished = boundary.stop
                self.refuse_reconfiguration_for_finalization(rollout_id)
                # A native trainer's last update still needs its cut before
                # closing the buffer reader or draining the release writer.
                cut_first = (getattr(self.sync, "require_matching_release", False)
                             and getattr(self.publisher, "waiting_for_cut", None) is not None)
                if cut_first:
                    self.sync.finish(self)
                self._drain_releases()  # the last trained policy reaches the store (a final release)
                self._close_rollout_data(rollout_id)
                self._emit_run_end(rollout_id, data_end)
                self.phase("finish", rollout_id=rollout_id)
                self._close_span()
                if not cut_first:
                    self.sync.finish(self)
                return state
            except StrictRlInvariantError as error:
                trainer_breakers.trip(trainer_breakers.strict_breaker(error.metric), self.emit,
                                      detail=f"{error.metric}: {error}", legacy_event="rl_strict_failure")
                self.emit(
                    "rl_strict_failure",
                    metric=error.metric,
                    value=1,
                    error=f"{type(error).__name__}: {error}",
                )
                raise
        except BaseException as error:
            failure = error
            raise
        finally:
            self._abandon_ahead()
            self._join_terminal_probe()  # its rl_load_sample lands before the tape closes
            if self.eval_overlap is not None:
                self.eval_overlap.abort()  # no orphan eval task on error/cancel paths
            self._close_sync(failure)

    def _ends_on_data_end(self, error: BaseException) -> bool:
        """Whether ``error`` is the rollout side's end of the data and this island
        may end on its own on it (a strict roster may not)."""
        return (data_end_kind(error) is not None
                and bool(getattr(self.sync, "ends_on_data_end", True)))

    def _refuse_zero_round_data_end(self, rollout_id: int, error: BaseException) -> None:
        """The buffer ended before this incarnation trained a round (breaker
        ``trainer.zero_rounds``): every group left was infra-failed, stale or
        non-finite, or none came. A normal end (exit 0) would hide that, so the
        island stops abnormally (a deterministic stop: a relaunch reads the same
        ended buffer). Only the sample buffer's end; a task dispenser's end
        (``dispense_ended``) ends as before."""
        kind = data_end_kind(error)
        if kind != "buffer_exhausted":
            return
        text = f"{type(error).__name__}: {error}"
        detail = (f"0 rounds trained: the sample buffer ended at rollout {rollout_id} before this trainer "
                  f"incarnation trained a round ({text})")
        trainer_breakers.trip(trainer_breakers.ZERO_ROUNDS, self.emit, value=0, scope={"rollout_id": int(rollout_id)},
                              detail=detail, legacy_event="rl_buffer_exhausted")
        print(f"[rl] {detail}", file=sys.stderr, flush=True)
        raise trainer_breakers.stop_error(DriverError(detail), trainer_breakers.ZERO_ROUNDS) from error

    def _emit_data_end(self, rollout_id: int, error: BaseException) -> None:
        kind = data_end_kind(error)
        text = f"{type(error).__name__}: {error}"
        if kind == "buffer_exhausted":
            # what the reader's last take passed over (it returned no round to report them)
            passed_over = passed_over_of(text)
            self.emit("rl_buffer_exhausted", rollout_id=rollout_id, error=text,
                      **({"passed_over": passed_over} if passed_over else {}))
        else:
            self.emit("rl_data_ended", rollout_id=rollout_id, source=kind, error=text)
        end = getattr(self.sync, "end_on_data", None)
        if callable(end):  # e.g. full parameter: the island leaves without a final cut
            end(self)

    def _emit_run_end(self, rollout_id: int, data_end: BaseException | None) -> None:
        """``rl_run_end``: why this island ends normally (the process exits 0).
        ``reason``: ``data_ended`` (``source``: ``buffer_exhausted``, every sampler
        shard ended and the buffer is read to its end; ``dispense_ended``, the task
        dispenser has no rows left), ``total_steps`` (the rounds of ``--total-steps``
        are trained), ``stop_after_rounds`` (``--rl-stop-after-rounds``) or ``stopped``
        (the sync ended the run: a global round count, the syncer finalizing)."""
        fields: dict[str, Any] = {"rollout_id": int(rollout_id)}
        num_rollout = getattr(self.sync, "num_rollout", None)
        if data_end is not None:
            fields.update(reason="data_ended", source=data_end_kind(data_end))
        elif isinstance(num_rollout, int) and not isinstance(num_rollout, bool):
            fields.update(reason="total_steps" if rollout_id >= num_rollout else
                          "stop_after_rounds" if getattr(self.sync, "stop_after", None) is not None else "stopped",
                          num_rollout=num_rollout)
        else:
            fields.update(reason="stopped")
        self.emit("rl_run_end", **fields)
        print(f"[rl] run ends normally: {fields['reason']}"
              + (f" ({fields['source']})" if fields.get("source") else "")
              + f" after rollout {rollout_id}", file=sys.stderr, flush=True)

    def _commit_round_data(self, rollout_id: int) -> None:
        """The rows of ``rollout_id`` trained and passed the sync boundary;
        the rollout side reports them trained to the task dispenser now (a pool
        without a dispenser has no ``commit_dispensed``). An island that dies
        before this point leaves the round's rows unreported, and the dispenser
        hands them out again (``adapters.miles.task_dispense`` module doc)."""
        commit = getattr(self.rollout, "commit_dispensed", None)
        if not callable(commit):
            return
        try:
            result = commit(rollout_id)
        except Exception as error:  # noqa: BLE001 - bookkeeping must not fail a trained round
            # the rows stay held; the next commit includes them (rounds <= its id)
            self.emit("rl_dispense_commit", rollout_id=rollout_id, acked=False,
                      error=f"{type(error).__name__}: {error}")
            return
        if result is not None:
            # acked False: the report stays queued and is sent when the head answers again
            self.emit("rl_dispense_commit", rollout_id=rollout_id, **dict(result))

    def _close_rollout_data(self, rollout_id: int) -> None:
        """A finished island gives its untrained dispensed rows back (a
        batch generated ahead and discarded, prefetched blocks) before it ends."""
        close = getattr(self.rollout, "close_dispensed", None)
        if not callable(close):
            return
        try:
            result = close()
        except Exception as error:  # noqa: BLE001 - the lease returns them anyway
            self.emit("rl_dispense_close", rollout_id=rollout_id,
                      error=f"{type(error).__name__}: {error}")
            return
        if result is not None:
            self.emit("rl_dispense_close", rollout_id=rollout_id, **dict(result))

    def _drain_releases(self) -> None:
        """A policy release still uploading in the background (a trainer island's
        staged release) reaches the store before the run ends; its error fails the run."""
        drain = getattr(self.publisher, "drain_releases", None)
        if callable(drain):
            drain()

    def _close_sync(self, failure: BaseException | None) -> None:
        """Close the bridge with the LEAVE reason of this departure.
        A failed departure's detail goes to the island tape (``island_leave``);
        only the code goes on the wire. A finished run adds no tape record."""
        reason = leave_reason_for(failure)
        if failure is not None:
            self._record_leave(reason, failure)
        if self.data_positions is not None:
            self._close_data_positions()
        self.sync.close(reason)

    def _close_data_positions(self) -> None:
        """Wait for the last data position commit; a commit that failed or did not
        end goes on the tape (the tape must not mask the run's own error)."""
        log = self.data_positions
        try:
            ended = log.close()
            if log.commit_errors or not ended:
                self.emit("rl_data_position_commit", ended=ended, errors=log.commit_errors[-5:])
        except Exception:  # noqa: BLE001 - closing the session comes first
            pass

    def _record_leave(self, reason: LeaveReason, failure: BaseException) -> None:
        try:
            from . import trainer_breakers  # noqa: PLC0415 - import-light, read on the way out

            breaker = trainer_breakers.breaker_of(failure)
            if breaker is None and isinstance(failure, StrictRlInvariantError):
                breaker = trainer_breakers.strict_breaker(failure.metric)
            self.emit("island_leave", reason=int(reason), reason_name=reason.name,
                      error_type=type(failure).__name__, error=str(failure),
                      **({"breaker": breaker} if breaker else {}))
        except Exception:  # noqa: BLE001 - the tape must not mask the original error
            pass
