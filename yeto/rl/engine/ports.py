"""Role-based engine ports. Import-light: no torch/ray/miles.

yeto's driver talks to an RL engine only through these roles. Return types
reuse ``yeto.rl.contracts``. Engine-internal units (cells, CellStatus) never
appear here. The elastic-reconfiguration verbs (rollout membership, trainer
cut, role transfer) are NOT part of the R0 protocol. The rollout-membership
verbs are defined as separate optional protocols (:class:`ElasticRolloutPool`,
:class:`MemberPublisher`, :class:`ReconfigurablePlacement`) so R0 adapters keep
satisfying the base protocols; an adapter advertises a verb via
``EngineCapabilities.port_verbs`` only once it implements it (3.4a).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal, Protocol, runtime_checkable

from yeto.rl.contracts import InferencePublicationManifest, LocalStepReceipt

from .algorithm import AlgorithmSpec
from .capabilities import EngineCapabilities
from .trainable_state import TrainableState

class PublicationCause(str, Enum):
    """Why a (member) publication was refused: journaled in REBUILD_OLD /
    REBUILT_OLD and on the tape's ``rl_reconfiguration`` error."""

    PAYLOAD_MISMATCH = "payload_mismatch"  # engine read-back differs from the published payload
    TOKEN_MISMATCH = "token_mismatch"  # an engine does not report the policy token
    UPDATE_FAILED = "update_failed"  # update_weights / update_weight_version raised
    LORA_UNVERIFIABLE = "lora_unverifiable"  # LoRA mode but the read-back has no adapter keys
    OTHER = "other"


OptimizerMode = Literal["preserve", "reset"]
PlacementKind = Literal["colocated", "fixed-partition"]

__all__ = [
    "PublicationCause",
    "AlgorithmSpec",
    "EngineCapabilities",
    "GroupMetadata",
    "ElasticRolloutPool",
    "InferencePublicationManifest",
    "LocalStepReceipt",
    "MemberPublisher",
    "Placement",
    "PlacementDescription",
    "PolicyState",
    "PublicationResult",
    "Publisher",
    "ReconfigurablePlacement",
    "RolloutBatchHandle",
    "RolloutPool",
    "TrainableState",
    "TrainerGroup",
]


@dataclass(frozen=True)
class GroupMetadata:
    """Per-group metadata extracted inside the rollout process."""

    group_id: str
    sample_ids: tuple[str, ...]
    policy_token: str  # "yeto:<rollout_id>:<policy_hash>"
    reward_mean: float
    reward_std: float
    token_count: int
    # Samples of this kept group masked out of the loss by a spec-selected
    # sample filter (rl-algo-grpo-knobs; ledger terminal state
    # ``filtered``, alignment A2/F5). None: no sample filter configured.
    filtered_samples: int | None = None
    # agentic-rollout-utilization 2.3/3.1: the policy versions that generated
    # this group's tokens (version segments of carried-over trajectories).
    # None = every token from ``policy_token``'s version (limit 0 always).
    policy_versions: tuple[int, ...] | None = None


@dataclass(frozen=True)
class RolloutBatchHandle:
    """Opaque rollout result; yeto sees metadata only, never tokens/tensors.

    ``payload`` is the engine's data reference (e.g. a Ray ObjectRef to the
    upstream ``rollout_data_pack``); yeto code MUST NOT dereference it.
    """

    rollout_id: int
    policy_version: int
    policy_hash: str
    groups: tuple[GroupMetadata, ...]
    completed: int
    aborted: int
    payload: Any = field(default=None, repr=False, compare=False)
    # alignment A2/F5: groups the algorithm intentionally dropped this round
    # (terminal ``filtered``) and reusable leftovers (non-terminal
    # ``carried_over``). None = the engine does not report it (3.6/4.1).
    filtered: int | None = None
    carried_over: int | None = None
    # Non-zero advantages counted by the rollout-side reward dispatcher
    # (rl-algo-seq-and-adv R2); None = not reported. Read by per-algorithm
    # gradient expectations (``gradient_expectation(batch, metrics)``).
    nonzero_advantages: int | None = None
    # Groups a sample-buffer reader passed over this round as older than
    # max_policy_age (consumed, never trained); None = not a buffer reader.
    buffer_stale_groups: int | None = None
    # The task-dispenser positions of those groups (row runs,
    # ``data_split.row_runs``); None when no stale group had one.
    buffer_stale_positions: list[list[int]] | None = None
    # Groups inside the window that a trainer resumed behind its releases passed over
    # because no record names their version (consumed, never trained): the count,
    # ``[[version, groups], ...]`` and their task-dispenser positions (row runs).
    # None = none this round, or not a buffer reader.
    buffer_unidentified_groups: int | None = None
    buffer_unidentified_versions: list[list[int]] | None = None
    buffer_unidentified_positions: list[list[int]] | None = None
    # xhw guard (yeto.rl.engine.xhw_guard): the round's tokens and rollout-side
    # statistics per source, and the groups a quarantine passed over / a downweight
    # scaled; None = not reported (no buffer reader).
    buffer_source_tokens: dict[str, int] | None = None
    # the trained groups by group source (xhw_guard.group_source: a several-engine group by its
    # main engine), what a quarantine passes over; None = not reported
    buffer_source_groups: dict[str, int] | None = None
    buffer_source_stats: dict[str, dict[str, float]] | None = None
    buffer_xhw_quarantined: int | None = None
    buffer_xhw_downweighted: int | None = None
    # BatchReader group_size: short groups trained, groups too small to train, whole
    # groups carried to the next round, loss-free padding samples; None = not reported
    buffer_incomplete_groups: int | None = None
    buffer_dropped_small_groups: int | None = None
    buffer_carried_over_groups: int | None = None
    buffer_padded_samples: int | None = None
    # Groups the reader passed over because their payload is missing or is not a
    # group (consumed, never trained), and one record per group (position,
    # sample_id, payload_ref, reason; at most the reader's cap); None = none
    buffer_damaged_payload_groups: int | None = None
    buffer_damaged_payloads: list[dict[str, Any]] | None = None
    # Groups the reader passed over because an earlier group of the buffer holds
    # their store-dispenser task (consumed, never trained); of those, the ones whose
    # earlier group this trainer process did not judge itself; one record per group
    # (slot, position, sample_id, first_position, first_sample_id); None = none
    buffer_duplicate_task_groups: int | None = None
    buffer_duplicate_task_unverified_groups: int | None = None
    buffer_duplicate_tasks: list[dict[str, Any]] | None = None
    # Summed non-generation (tool) time of the rollout's
    # samples; None = not reported.
    tool_wait_seconds: float | None = None
    # Groups drawn from the data source (over-sampling included) and those
    # aborted in flight; None = unknown (see rollout_meta_hook.submitted_groups).
    submitted_groups: int | None = None
    aborted_in_flight_groups: int | None = None
    # agentic-rollout-utilization 1.2: what the cut-off discarded (trajectories,
    # response tokens already generated, groups whose tokens are unknown);
    # None = the engine does not report it (see engine.rollout_cutoff).
    aborted_in_flight_trajectories: int | None = None
    aborted_in_flight_tokens: int | None = None
    aborted_in_flight_unknown_groups: int | None = None
    # Engine mechanism that aborted them, recorded in the ledger's
    # ``engine_discarded`` entry (adapter-supplied, decoupling 2.7/E18).
    abort_mechanism: str | None = field(default=None, compare=False)
    # CutContext.data: the rollout data source position
    # after this rollout drew its prompts ({sample_offset, epoch_id,
    # sample_group_index, sample_index}) and its reuse-buffer length (0 on the
    # ports path, cut-audit §3). None = not reported.
    data_cursor: Mapping[str, int] | None = field(default=None, compare=False)
    buffer_length: int | None = None
    # IR-3: samples whose actual weight_version(s) differed from the driver's
    # expected_policy_version (ABORTED on the rollout side). None = not reported.
    policy_age_violation: int | None = None
    # Trained stop tokens whose generation logprob was an exact 0.0
    # placeholder (grammar-forced), loss_mask set to 0. None = not reported / 0.
    placeholder_logprob_tokens: int | None = None
    # fleet-dashboard 1.3: trained-batch summary (adv_mean/adv_std,
    # resp_len_mean/p95, truncated_frac, reward_p10/p50/p90); None = not reported.
    batch_summary: Mapping[str, float | None] | None = field(default=None, compare=False)
    # rl-eval-difficulty-buckets 4.1: per-difficulty summary of the trained
    # batch ({bucket: {n, reward_mean, success_rate, truncated_frac,
    # resp_len_mean}}); None = rows carry no difficulty / not reported.
    batch_summary_by_bucket: Mapping[str, Mapping[str, Any]] | None = field(default=None, compare=False)
    # Per-record TITO session mismatches
    # (rollout_meta_hook.harness_mismatch_records, truncated/capped); None = not
    # reported (default path). The driver tapes them as ``rl_harness_mismatch``.
    tito_session_mismatch_records: tuple[Mapping[str, Any], ...] | None = field(
        default=None, compare=False)
    # rl-fn-codex-rollout 1.0 (observe only): per-sample reward records
    # (rollout_meta_hook.trajectory_reward_records: task_id/trajectory_id/reward/
    # success); None = not reported. The driver tapes them as ``rl_trajectory_reward``.
    trajectory_rewards: tuple[Mapping[str, Any], ...] | None = field(default=None, compare=False)
    # Every --data row the round trained,
    # ``{"samples": n, "rows": data_split.row_runs(...)}``, not capped like the
    # reward records; None = not reported. The driver tapes it as ``rl_round_data_rows``.
    round_data_rows: Mapping[str, Any] | None = field(default=None, compare=False)
    # agentic-rollout-utilization 4.1 (limit > 0 only; None at limit 0): what the
    # round carried in from / back to the engine's buffer and discarded over the
    # limit (``carry_over.CARRY_FIELDS`` + carried_out_groups, cross_version_tokens,
    # trained_response_tokens, ...), and the estimated cross-version IS
    # truncated fraction the 3.5 governor reads (None = nothing crossed / unknown).
    carry_over: Mapping[str, Any] | None = field(default=None, compare=False)
    cross_version_truncated_fraction: float | None = None
    # rl-algo-supplement 2.4/2.6: the engine's over-sampling tally of the round
    # (:data:`OVER_SAMPLING_KEYS`: submit batch sizes, refill calls, filtered /
    # kept / surplus groups, groups in flight at the end). None = not reported.
    over_sampling: Mapping[str, int] | None = field(default=None, compare=False)
    # Context compaction (async GRPO segments): the trained batch's
    # ``timeline.compaction_stats`` (taped as ``rl_round_trained.compaction``) and the
    # stale trials by segment bucket (``rl_buffer_stale_skipped.stale_by_segments``).
    # None = no compaction in the round (the default field set).
    compaction: Mapping[str, Any] | None = field(default=None, compare=False)
    buffer_stale_by_segments: Mapping[str, int] | None = field(default=None, compare=False)
    # Gateway call accounting of the round's records-proxy trials (Miles ``records_generate``,
    # verl ``HarborAgentLoop``: ``timeline.CallTally`` fields, taped as ``rl_round_trained.agentic``).
    # None = not reported.
    agentic: Mapping[str, Any] | None = field(default=None, compare=False)
    # The engine backend that built
    # this batch ("miles", "verl", ...), set by the adapter; it labels the
    # driver's ``offpolicy_gate`` event. None = not reported ("unknown").
    backend: str | None = field(default=None, compare=False)

    # Relay mode: (merged version, policy-age limit) the driver checked the
    # groups' external merged cuts against (``external_policy``); None off relay mode.
    external_cut: tuple[int, int] | None = field(default=None, compare=False)

    def mismatched_groups(self, expected_token: str) -> tuple[GroupMetadata, ...]:
        return tuple(g for g in self.groups if g.policy_token != expected_token)


@dataclass(frozen=True)
class PublicationResult:
    """Full publication plus the member set that acknowledged it."""

    manifest: InferencePublicationManifest
    members: frozenset[str]


@dataclass(frozen=True)
class PlacementDescription:
    kind: PlacementKind
    trainer_gpus: tuple[str, ...]
    rollout_gpus: tuple[str, ...]
    extra: Mapping[str, Any] = field(default_factory=dict, compare=False)


@runtime_checkable
class RolloutPool(Protocol):
    # IR-3: ``expected_policy_version`` is the driver's policy token
    # (``driver.policy_token(rollout_id, policy_hash)``); the pool hands it to
    # the rollout side so agentic generate code can compare it with the
    # per-call ``weight_version`` the engines report (age 0: must be equal).
    def generate(
        self, rollout_id: int, *, expected_policy_version: str | None = None
    ) -> RolloutBatchHandle: ...
    def abort(self) -> None: ...
    def members(self) -> frozenset[str]: ...
    # Optional (4.2): def data_cursor(self) -> Mapping[str, int] | None: ...
    #   the data cursor of the last generated batch (RolloutBatchHandle.data_cursor).
    # Optional (restart, 3.6/3.7): def seek_data_cursor(self, cursor: Mapping[str, int])
    #   -> Mapping[str, int]: move the data source to ``cursor`` (the ledger's
    #   restart point) and return the cursor it now reports; a pool whose
    #   batches carry ``data_cursor`` MUST implement it (driver fails closed).
    # Optional (rollout ahead, ``rollout_ahead`` module):
    #   def start_generate(self, rollout_id, *, expected_policy_version=None) -> Any
    #     start the batch with the published policy and return while it generates;
    #   def finish_generate(self, pending) -> RolloutBatchHandle: wait for it (the
    #     engines are idle afterwards); def cancel_generate(self, pending) -> None.
    # Rollout-membership verbs: see ElasticRolloutPool below.


@runtime_checkable
class ElasticRolloutPool(RolloutPool, Protocol):
    """Rollout membership verbs (island elastic reconfiguration).

    ``epoch`` is the membership epoch the caller (yeto controller journal, the
    single authority, 3.3a) expects the engine to be at; a mismatch is refused
    and a repeated call right after it committed is idempotent. Members are
    opaque yeto member ids (never cells). ``plan_add`` is pure: it names the
    members ``add_engines(count)`` will start, so the caller can journal them
    before acting. ``drain`` stops admission to ``members`` (they keep their
    in-flight requests) and waits until none is in flight; it returns False at
    the deadline without aborting anything; ``undrain`` cancels a drain.
    """

    def plan_add(self, count: int) -> frozenset[str]: ...
    def add_engines(
        self, count: int, *, epoch: int, members: frozenset[str] | None = None
    ) -> frozenset[str]: ...
    def remove_engines(self, members: frozenset[str], *, epoch: int) -> frozenset[str]: ...
    def drain(self, members: frozenset[str], deadline: float) -> bool: ...
    def undrain(self, members: frozenset[str]) -> None: ...
    def membership_status(self) -> Mapping[str, Any]: ...
    def restore_membership(
        self, *, epoch: int, incomplete: Any, last_op: Any, expected_current_epoch: int
    ) -> Mapping[str, Any]: ...


@runtime_checkable
class TrainerGroup(Protocol):
    def train_step(self, batch: RolloutBatchHandle) -> LocalStepReceipt: ...
    def onload(self) -> None: ...
    def offload(self) -> None: ...
    # Trainer-cut and role-transfer verbs are optional: see :class:`CuttableTrainer` (advertised via
    # EngineCapabilities.port_verbs, not part of the R0 protocol so R0 fakes
    # stay conforming).


@runtime_checkable
class CuttableTrainer(TrainerGroup, Protocol):
    """Optional trainer verbs for cuts and resharding (decoupling 2.2).

    Types are core types: :class:`~yeto.rl.engine.cut.CutContext`,
    :class:`~yeto.rl.engine.cut.RestoreExpectation`,
    :class:`~yeto.rl.engine.cut.CutManifest`,
    :class:`~yeto.rl.engine.reshard_plan.ReshardPlan`.

    ``restore_cut`` is only for a freshly built trainer; any exception from it
    means RECOVERY_REQUIRED (never resume on that trainer). Same-shape rebuild
    (4.3) goes through the backend's rebuild helper over a swappable actor: the
    driver keeps its port objects (no rebind) and re-publishes through
    ``IslandDriver.rebuild_trainer`` (4.4). ``reshard_problems`` answers whether
    the backend can execute a DP change (empty list = feasible); a trainer
    without it cannot take trainer edges.
    """

    def layout(self) -> dict[str, int]: ...  # from the launch config
    def actual_layout(self) -> dict[str, int]: ...  # read back from the ranks
    def save_cut(self, *, epoch: int, context: Any) -> str: ...  # cut id
    def restore_cut(self, cut_id: str, *, epoch: int, root: str, expect: Any,
                    shared_filesystem: bool = True) -> Any: ...
    def reshard_problems(self, plan: Any, *, args: Any = None, spec: Any = None,
                         spec_sha256: str | None = None, certified: Any = None) -> list[str]: ...


@runtime_checkable
class PolicyState(Protocol):
    def export(self) -> TrainableState: ...
    def apply(
        self,
        state: TrainableState,
        *,
        optimizer: OptimizerMode,
        local_step: int,
    ) -> None: ...


@runtime_checkable
class Publisher(Protocol):
    def publish(self, state: TrainableState) -> PublicationResult: ...


@runtime_checkable
class MemberPublisher(Publisher, Protocol):
    """Member-scoped publication.

    Publishes ``state`` to exactly ``members`` at membership ``epoch``; every
    other member keeps its weights and version. New members stay out of
    routing until their payload read-back matches the publication, and the
    result lists only members that acknowledged it. ``token_rollout_id``
    selects the policy token (the version already served by the others).
    """

    def publish_members(
        self,
        state: TrainableState,
        members: frozenset[str],
        *,
        epoch: int,
        token_rollout_id: int | None = None,
    ) -> PublicationResult: ...


@runtime_checkable
class Placement(Protocol):
    def describe(self) -> PlacementDescription: ...


@runtime_checkable
class ReconfigurablePlacement(Placement, Protocol):
    """``Placement.reconfigure(plan, epoch)`` (a rollout-membership verb).

    ``plan`` is the target :class:`PlacementDescription`; ``epoch`` is the
    config epoch the new placement is committed as (current + 1). Only plans
    that keep the trainer GPUs are accepted; role transfer is a separate verb.
    """

    def reconfigure(self, plan: PlacementDescription, *, epoch: int) -> PlacementDescription: ...


# rl-algo-supplement 2.4/2.6: keys of ``RolloutBatchHandle.over_sampling``
# (Miles fork ``args.rollout_over_sampling_stats``, MetricGatherer). Identities:
# submitted + resumed == completed + failed + inflight_at_end and
# completed == filtered + kept + surplus.
OVER_SAMPLING_KEYS = (
    "submit_calls", "refill_calls", "submitted_groups", "submit_batch_size_first",
    "submit_batch_size_max", "completed_groups", "filtered_groups", "kept_groups",
    "surplus_groups", "inflight_groups_at_end", "resumed_groups", "failed_groups",
)


def over_sampling_fields(stats: Mapping[str, Any] | None) -> dict[str, int] | None:
    """Validate an engine's over-sampling tally. Missing, a missing key or a
    non-negative-int violation: None (unknown, never guessed)."""

    if not isinstance(stats, Mapping):
        return None
    out: dict[str, int] = {}
    for key in OVER_SAMPLING_KEYS:
        value = stats.get(key)
        if type(value) is not int or value < 0:
            return None
        out[key] = value
    return out
