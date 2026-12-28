"""Outer-sync sessions for :class:`yeto.rl.engine.driver.IslandDriver`.

The strict-avg and decoupled protocol state machines are reused unchanged:
``yeto.rl.bridge.StrictRlBridge`` and ``yeto.rl.decoupled.DecoupledRlBridge``.
Every call into Miles internals (actor
``apply_trainable_state``/``export_trainable_state``, SGLang
``update_weight_version``) goes through the ``PolicyState`` port (via
``driver.apply_policy``) and the ``Publisher`` port (via ``driver.publish``).

Island progress checkpoints keep their on-disk formats (strict schema 3,
decoupled schema 4) through the core progress module
(:mod:`yeto.rl.engine.progress`); they never contain LoRA tensors or
optimizer state.

Sync modes (rl-code-quality-cleanup 2.6; the one place these rules are written
down).  The island
delta is ``local - base`` in ``StrictRlBridge.submit_local_state`` (strict) and
the fragment bridges in ``yeto.rl.decoupled`` (decoupled); the merge is on the
Rust syncer.

| mode | merge weight | staleness | finish |
|---|---|---|---|
| strict (``StrictAvgSync``, ``DualStrictAvgSync`` for the critic) | syncer ``--learner-weight equal`` (launcher RL default); ``tokens2-over-steps`` = ``merge::learner_weight`` when chosen | ``--max-base-lag 0``: every island trains from the exact global version v and pushes against v; quorum = all islands | stop when the committed version reaches ``global_rounds``; ``finish`` checks the final policy equals the committed one |
| decoupled (``DecoupledSync``) | same syncer flags as strict (``equal``, ``--max-base-lag 0``), per fragment | fragments rotate with ``--pipeline`` fragments in flight; each fragment is merged against its own fragment version | stop when the syncer is finalizing or a submission reaches ``total_fragment_steps``; ``learner_budget_steps`` consolidates into one final cut |
| island pool (``PoolAvgSync``) | syncer ``--learner-weight`` (``tokens2-over-steps`` by default here); a late delta is carried with ``carry_gamma^lag`` | a delta whose base lags the round by more than ``--rl-sync-max-base-lag`` is rejected (``carry_lag_exceeded``); a round merges at quorum ``theta`` of capacity (at least ``q_min``) or at the soft deadline; islands hold leases and re-JOIN after an expiry | the syncer sends the final cut after ``total_steps`` and waits ``final_grace_s`` for the islands still connected |
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Mapping
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch

from yeto.rl.bridge import BridgeConfig, StrictRlBridge
from yeto.rl.core import (
    CanonicalLoraState,
    LocalRoundStats,
    PolicySnapshot,
    canonical_state,
    policy_hash,
    policy_tensor_hash,
)
from yeto.rl import pool_client
from yeto.rl.pool_client import (
    DEFAULT_ISLAND_LEASE_S,
    LeaveReason,
    PoolClientConfig,
    PoolFinished,
)

from . import progress as legacy_progress
from .pause_audit import PAUSABLE_PHASE
from .sync_timing import SyncTiming, unix_now
from .backend_identity import config_island_contract_sha256
from .policy_digest import is_resident
from .driver import IslandDriver, SyncBoundary, SyncStart
from .leave_reason import sendable
from .trainable_state import TrainableState


def _lora(state: TrainableState) -> CanonicalLoraState:
    return state.to_lora()


def learned_layout(config: Any, initial: CanonicalLoraState) -> Any:
    """``config`` with the layout of the island's first export when it predicts none
    (``layout_hash`` None and no ``expected_specs``: a native LoRA export whose layout
    the CPU cannot derive, Kimi-K3.1). Every island learns it the same way; the
    syncer's session contract (built from the layout) refuses islands whose layouts
    differ. A config that predicts a layout is returned unchanged."""
    if getattr(config, "layout_hash", None) is not None or tuple(getattr(config, "expected_specs", ()) or ()):
        return config
    return replace(config, expected_specs=tuple(initial.specs), layout_hash=initial.layout_hash)


def _at_version(state: CanonicalLoraState, version: int) -> CanonicalLoraState:
    return canonical_state(
        version,
        state.tensors,
        base_model_revision=state.base_model_revision,
        lora_config_hash=state.lora_config_hash,
        layout_hash=state.layout_hash,
        expected_specs=state.specs,
    )


def _local_state(driver: Any, version: int) -> Any:
    """rl-publish-fastpath: with no outer sync nothing on the driver reads the tensors,
    so keep them in the trainer and bring back only the digests; drivers without the
    fast path get the full export as before."""

    resident = getattr(driver, "export_local_resident", None)
    state = resident(policy_version=version) if callable(resident) else None
    if state is not None:
        return state
    exported = driver.export_local()
    if is_resident(exported):  # a full-parameter trainer exports no tensors at all
        return exported.with_version(version)
    return TrainableState.from_lora(_at_version(_lora(exported), version))


# ---------------------------------------------------------------------------
# Round cuts at the safe point (shared by the no-sync and the synced islands)
# ---------------------------------------------------------------------------
class RoundCutHooks:
    """The driver's round-cut hooks (``at_safe_point`` / ``cut_due`` / ``prepare_cut``)
    over ``self.round_cuts`` (:class:`~.round_cut.RoundCutCheckpoint`, wired when a
    checkpoint store is configured; None: no cuts).

    :class:`LocalOnlySync` resumes from its cuts. A synced island
    (``--rl-checkpoint-store`` with a syncer) only writes them -- for offline
    evaluation and as the island's own record; at start its syncer stays
    authoritative for the policy -- and cuts periodically only (no final cut:
    the syncer holds the final policy)."""

    round_cuts: Any = None

    def _cut_final(self, rollout_id: int) -> bool:
        """Is the cut at the safe point before ``rollout_id`` the run's last one?"""
        return False

    def at_safe_point(self, driver: IslandDriver, *, rollout_id: int, final: bool = False) -> None:
        """M4: keep a round cut at the safe point when one is due (``--rl-cut-every`` /
        ``--rl-cut-auto-mtbf-s``, and at the end). A failed cut is reported, not fatal:
        the previous pointer stays valid."""
        if self.round_cuts is None:
            return
        try:
            info = (self.round_cuts.save(driver, rollout_id=rollout_id, final=True,
                                         **({"trigger": self.final_trigger} if self.final_trigger else {}))
                    if final else self.round_cuts.save(driver, rollout_id=rollout_id))
        except Exception as error:  # noqa: BLE001
            driver.emit("rl_round_cut", rollout_id=rollout_id, ok=False, error=repr(error)[:2000])
            if getattr(self, "require_matching_release", False):
                raise
            return
        if info is not None:
            driver.emit("rl_round_cut", rollout_id=rollout_id, ok=True, **info)
            driver.emit("rl_cut_saved", rollout_id=rollout_id, **{
                k: info.get(k) for k in ("cut_id", "cut_bytes", "save_s", "store_copy_s",
                                         "store_commit_s", "total_s", "write_bytes_per_s",
                                         "policy_hash", "store_synced", "latest_seq", "pruned",
                                         "incarnation_index", "final", "trainer_onloaded_for_cut",
                                         "store_commit", "prepared_before_offload")})

        if getattr(self, "require_matching_release", False):
            publish = getattr(getattr(driver, "publisher", None), "release_committed", None)
            if callable(publish):
                publish(info)

    def cut_due(self, rollout_id: int) -> bool:
        """A round cut is due at the safe point before ``rollout_id``."""
        return self.round_cuts is not None and self.round_cuts.due(
            rollout_id, final=self._cut_final(rollout_id))

    def prepare_cut(self, driver: IslandDriver, *, rollout_id: int, state: Any) -> None:
        """Write the trainer part of the cut due at the next safe point while the
        trainer is still resident (the driver calls this right before it offloads a
        colocated trainer for the publication). A failure is reported, not fatal: the
        safe point then cuts the usual way."""
        if self.round_cuts is None:
            return
        try:
            self.round_cuts.prepare(driver, rollout_id=rollout_id, state=state,
                                    final=self._cut_final(rollout_id))
        except Exception as error:  # noqa: BLE001
            driver.emit("rl_cut_prepare_failed", rollout_id=rollout_id, error=repr(error)[:2000])


# ---------------------------------------------------------------------------
# No outer sync (single island smoke; task 4.1)
# ---------------------------------------------------------------------------
class LocalOnlySync(RoundCutHooks):
    """Train-only island: the local result is the next policy."""

    # the next launch restores the newest round cut (a synced island only writes its cuts)
    resumes_from_round_cuts = True

    def __init__(self, num_rollout: int) -> None:
        if num_rollout < 1:
            raise ValueError("num_rollout must be positive")
        self.num_rollout = num_rollout
        # M4: miles_adapter.round_cut.RoundCutCheckpoint, wired when
        # a checkpoint store is configured (resume from the newest round cut).
        self.round_cuts: Any = None
        # rl-resume-from-checkpoint: our own stop after this many rounds (exclusive
        # rollout id; None = run to num_rollout). A final cut is kept at the stop.
        self.stop_after: int | None = None
        # Trigger of the final cut (None = MANUAL); the
        # trainer lifecycle sets SCHEDULED for a stop the trainer scheduler ordered.
        self.final_trigger: str | None = None
        # The version the island's account continues at
        # (:meth:`resume_at`); 0 = this process starts the account at v0.
        self.resumed_at = 0
        # --rl-round-cuts off: no round cut keeps the buffer watermark; a callable()
        # :meth:`start` runs instead (the buffer read position of the release the
        # trainer continues from; sampler_island._resume_single_trainer)
        self.buffer_start_without_cuts: Any = None
        # Set by :meth:`start`: the account continues above the store's releases
        # (:meth:`resume_at`) and no round cut was restored, so the island holds the
        # weights its process loaded and nothing an earlier launch trained.
        self.continues_releases_without_cut = False
        # An imported native optimizer must never be advanced to a release by
        # changing only its version number. Enabled by the SWE trainer at startup.
        self.require_matching_release = False

    def resume_at(self, version: int, *, behind_round_cuts: bool = False) -> None:
        """Continue the version account at ``version`` K instead
        of at 0, for a buffer trainer that found releases up to vK in its store
        (``merged_release.ResumedReleases``): its first publication is vK, its rounds
        are K, K+1, ..., up to ``num_rollout`` (``--total-steps``, the run's rounds,
        not this process's): the process trains the ``num_rollout - K`` rounds left
        and ends at once when ``K >= num_rollout``, as a round-cut resume does.

        Refused when the round cuts are wired first. Wired before them (a buffer
        trainer binds its publisher first), a round cut behind ``version`` continues
        at ``version`` (:meth:`start`). ``behind_round_cuts``: wired after them (a
        Miles single trainer wires its round cuts before its releases), the same
        holds -- ``version`` is a floor under the round cut's start round, not a
        second start round."""
        if int(version) < 0:
            raise ValueError(f"the version account cannot start below 0, got {version!r}")
        if self.round_cuts is not None and not behind_round_cuts:
            raise ValueError("a resumed version account and a round-cut resume both set the "
                             "start round; this island has round cuts configured")
        self.resumed_at = int(version)

    def _matching_release(self, driver: IslandDriver, cut: Mapping[str, Any] | None) -> str | None:
        """Validate a native trainer's cut before restoring any buffer cursor."""
        from .round_cut import RoundCutError

        version = self.resumed_at
        if cut is None:
            if version:
                raise RoundCutError(f"native trainer found release v{version} but no committed trainer cut")
        else:
            rid = int(cut["next_rollout_id"])
            # A crash after committing the checkpoint but before publishing
            # the corresponding LoRA. Only a cut explicitly written in this
            # order may lead by one. The restored tensors must still match it.
            if (rid == version + 1 and cut.get("release_after_cut") is True
                    and cut.get("policy_version") == rid and cut.get("policy_hash")
                    and callable(getattr(getattr(driver, "publisher", None), "release_committed", None))):
                return cut["policy_hash"]
            if rid != version or int(cut.get("policy_version", -1)) != version:
                raise RoundCutError(f"native trainer cut at v{rid} does not match release v{version}")
        history = getattr(driver, "published_policy_history", None)
        records = list(history()) if callable(history) else []
        if not records and not version and cut is None:
            return None  # First launch. The trainer will publish its own v0.
        hashes = {digest for v, digest in records if int(v) == version}
        if len(hashes) != 1 or not next(iter(hashes)) or max(int(v) for v, _ in records) != version:
            raise RoundCutError(f"native trainer requires an unambiguous policy hash for release v{version}")
        digest = hashes.pop()
        if cut is not None and cut.get("policy_hash") != digest:
            raise RoundCutError(f"native trainer cut policy hash does not match release v{version}")
        return digest

    def start(self, driver: IslandDriver) -> SyncStart:
        pointer = getattr(self.round_cuts, "pointer", None)
        if self.require_matching_release and (self.round_cuts is None or callable(pointer)):
            self._matching_release(driver, pointer() if callable(pointer) else None)
        resumed = self.round_cuts.resume(driver) if self.round_cuts is not None else None
        expected = self._matching_release(driver, resumed) if self.require_matching_release else None
        if self.round_cuts is None and callable(self.buffer_start_without_cuts):
            self.buffer_start_without_cuts()
        rollout_id = self.resumed_at if resumed is None else int(resumed["next_rollout_id"])
        self.continues_releases_without_cut = resumed is None and self.resumed_at > 0
        if resumed is not None and self.resumed_at > rollout_id:
            # The store already holds releases up to vK above this round cut (they were
            # released after the cut). Retraining from the cut and naming its rounds
            # v(cut)..vK would give those numbers other weights than the store's; the
            # account continues at vK instead (as a relaunch without a cut does), so
            # the first trained round releases vK+1 and every version names one set of weights.
            driver.emit("rl_round_cut_behind_releases", cut_rollout_id=rollout_id,
                        latest_release_version=self.resumed_at)
            rollout_id = self.resumed_at
        state = _local_state(driver, rollout_id)
        if expected is not None and state.policy_tensor_hash() != expected:
            from .round_cut import RoundCutError

            origin = "imported v0 seed" if rollout_id == 0 else f"release v{rollout_id}"
            raise RoundCutError(f"native trainer cannot verify {origin}: loaded policy tensor hash differs")
        publisher = getattr(driver, "publisher", None)
        if self.require_matching_release and callable(getattr(publisher, "release_committed", None)):
            publisher.cut_after_version = rollout_id
            if rollout_id > self.resumed_at:
                driver.emit("rl_resume_pending_release", policy_version=rollout_id, policy_hash=expected)
        return SyncStart(state, rollout_id, finished=rollout_id >= self._end())

    def resume_data_cursor(self) -> dict[str, int] | None:
        """The data cursor recorded by the round cut this run resumed from (None:
        no resume, or the cut recorded none). The driver seeks to it first."""
        cursor = getattr(self.round_cuts, "resume_data_cursor", None)
        return None if cursor is None else dict(cursor)

    def _end(self) -> int:
        # the run's rounds (rollout ids are the version account's, also after resume_at)
        return self.num_rollout if self.stop_after is None else min(self.num_rollout, int(self.stop_after))

    def _cut_final(self, rollout_id: int) -> bool:
        return rollout_id >= self._end()

    def is_final_round(self, driver, *, rollout_id: int) -> bool:
        return rollout_id + 1 >= self.num_rollout

    def boundary(self, driver, *, rollout_id, stats) -> SyncBoundary:
        check = getattr(self.round_cuts, "check_first_round", None)
        if callable(check):  # resume: the first resumed round's lr continues (raises)
            check(driver, rollout_id=rollout_id, applied_lrs=getattr(stats, "applied_lrs", None))
        local = _local_state(driver, rollout_id + 1)
        driver.emit("rl_local_round", **asdict(stats))
        stop = rollout_id + 1 >= self._end()
        if stop and rollout_id + 1 < self.num_rollout:
            driver.emit("rl_stop_requested", rollout_id=rollout_id, stop_after=self.stop_after,
                        num_rollout=self.num_rollout, reason="--rl-stop-after-rounds")
        return SyncBoundary(local, stop=stop)

    def published(self, driver, *, rollout_id, policy_hash) -> None:
        pass

    def finish(self, driver) -> None:
        """rl-resume-from-checkpoint: the last round (or our own stop) always leaves a
        cut, so a later launch continues from exactly here."""
        version = getattr(driver, "published_version", None)
        if self.round_cuts is not None and version is not None:
            # after the last round's boundary + publish the island is at a round-boundary
            # safe point (nothing in flight); the cut requires it settled (it is refused with
            # "the outer commit of this cut is not settled" without this)
            driver.at_safe_point = True
            self.at_safe_point(driver, rollout_id=int(version), final=True)

    def close(self, reason: int = LeaveReason.FINISHED) -> None:
        pass  # no coordinator: nothing to LEAVE


_FRESH_CURSOR = {"sample_offset": 0, "epoch_id": 0, "sample_group_index": 0, "sample_index": 0}


def whole_round_restart_cursor(current: Mapping[str, int] | None, start_rollout_id: int,
                               groups_per_round: int | None) -> dict[str, int] | None:
    """Data cursor for an island that (re)starts at ``start_rollout_id`` > 0 with no
    recorded cursor (empty or absent batch ledger, e.g. a fresh container): skip
    ``start * groups_per_round`` groups from the data source's fresh position (same
    shift as ``cut_injection.write_shifted_dataset_state``). ``current`` is the
    pool's cursor as read now (None -> the Miles-shaped fresh cursor); a pool's
    cursor must carry ``sample_offset`` (groups drawn so far), and
    ``sample_group_index`` moves with it when present. None when unknown.

    Shared by strict and elastic sync (strict had none before, so a verl island
    relaunched at v2 re-drew its rollout-0 prompts)."""
    if not groups_per_round or start_rollout_id <= 0:
        return None
    cur = {k: int(v) for k, v in dict(current or {}).items()} or dict(_FRESH_CURSOR)
    if "sample_offset" not in cur:
        return None
    groups = int(start_rollout_id) * int(groups_per_round)
    cur["sample_offset"] += groups
    if "sample_group_index" in cur:
        cur["sample_group_index"] += groups
    return cur


# ---------------------------------------------------------------------------
# Strict-avg
# ---------------------------------------------------------------------------
class StrictIslandProgress:
    """Strict island progress in the legacy schema-3 file (no LoRA/optimizer).

    The rollout process may already have written this round's record together
    with its completed-group queue (legacy ``_save_completed_groups``); that
    record is kept. Otherwise the driver writes this generation's metrics with
    an empty queue, replacing any record a killed learner left for the same
    round (as legacy's recovery rewrites it).
    """

    def __init__(self, args: Any) -> None:
        self.args = args
        self.path = Path(args.yeto_rl_completed_groups_path).expanduser()

    def _load(self) -> dict | None:
        if not self.path.is_file():
            return None
        try:
            payload = torch.load(self.path, map_location="cpu", weights_only=True)
        except Exception:  # the local queue is disposable, global state is not
            return None
        return payload if isinstance(payload, dict) else None

    def after_generate(self, *, rollout_id, policy_token, metrics) -> None:
        payload = self._load()
        if (
            payload is not None
            and payload.get("schema_version") == legacy_progress._ISLAND_CHECKPOINT_SCHEMA
            and payload.get("policy_version") == rollout_id
            and payload.get("config") == legacy_progress._island_checkpoint_config(self.args)
            and isinstance(payload.get("rollout_metrics"), Mapping)
            and payload["rollout_metrics"]
            and payload.get("completed_groups")
        ):
            return
        legacy_progress._atomic_save_island_checkpoint(
            self.path,
            {
                "schema_version": legacy_progress._ISLAND_CHECKPOINT_SCHEMA,
                "config": legacy_progress._island_checkpoint_config(self.args),
                "local_round_id": rollout_id + 1,
                "policy_version": rollout_id,
                "rollout_metrics": {k: float(v) for k, v in metrics.items()},
                "local_round_stats": None,
                "completed_groups": [],
            },
        )

    def commit_round(self, stats: LocalRoundStats) -> None:
        # Same contract as legacy ``_BridgeRuntime.record_local_round``.
        legacy_progress.record_strict_local_round(self, stats)


class _PortsStrictRuntime:
    """``IslandRuntime`` for ``StrictRlBridge``; applies happen via the driver."""

    def __init__(self, initial: CanonicalLoraState, progress: StrictIslandProgress | None):
        self.initial = initial
        self.progress = progress

    def initialize(self) -> CanonicalLoraState:
        if self.initial is None:
            raise RuntimeError("initial policy was already consumed")
        initial, self.initial = self.initial, None
        return initial

    def apply_global_policy(self, _state: CanonicalLoraState) -> None:
        pass

    def record_local_round(self, stats: LocalRoundStats) -> None:
        if self.progress is not None:
            self.progress.commit_round(stats)


class StrictAvgSync(RoundCutHooks):
    """Strict-avg at the safe boundary: export+PUSH, wait v+1, reset-apply."""

    # a strict roster has every island train every round: one island cannot end on
    # its own when its buffer is exhausted
    ends_on_data_end = False

    def __init__(
        self,
        config: BridgeConfig,
        *,
        progress: StrictIslandProgress | None = None,
        client_factory: Callable[[StrictRlBridge], Any] | None = None,
    ) -> None:
        self.config = config
        self.progress = progress
        self.client_factory = client_factory
        self.bridge: StrictRlBridge | None = None
        self.current: CanonicalLoraState | None = None
        self.permit = None
        self._submit_ts: float | None = None  # When the last PUSH was handed over

    def _apply(self, driver: IslandDriver, state: CanonicalLoraState) -> TrainableState:
        return driver.apply_policy(
            TrainableState.from_lora(state),
            optimizer="reset",
            # Scheduler progress is counted in optimizer steps, not rounds:
            # every strict round runs ``local_optimizer_steps`` steps.
            local_step=state.policy_version * self.config.local_optimizer_steps,
        )

    def start(self, driver: IslandDriver) -> SyncStart:
        initial = _lora(driver.export_local())
        self.config = learned_layout(self.config, initial)
        self.bridge = StrictRlBridge(_PortsStrictRuntime(initial, self.progress), self.config)
        if self.client_factory is not None:
            self.bridge.client.close()
            self.bridge.client = self.client_factory(self.bridge)
        del initial
        self.bridge.start()
        self.current = self.bridge.wait_for_initial_policy()
        state = self._apply(driver, self.current)
        version = self.current.policy_version
        finished = version >= self.config.global_rounds
        if not finished:
            self.permit = self.bridge.wait_for_round()
        return SyncStart(state, version, finished)

    def restart_cursor_fallback(self, current: Mapping[str, int] | None,
                                start_rollout_id: int) -> dict[str, int] | None:
        """A strict island relaunched at v > 0 without a ledger cursor (new
        container, or no ``--rl-elastic`` ledger) must not re-draw rounds 0..v-1."""
        return whole_round_restart_cursor(current, start_rollout_id,
                                          getattr(self.config, "groups_per_round", None))

    def is_final_round(self, driver, *, rollout_id: int) -> bool:
        # Strict: local round ``rollout_id + 1`` is the last iff it reaches
        # global_rounds.
        return rollout_id + 1 >= self.config.global_rounds

    def boundary(self, driver, *, rollout_id, stats) -> SyncBoundary:
        self._submit(driver, rollout_id=rollout_id, stats=stats)
        return self._commit(driver, self._await(driver, rollout_id=rollout_id))

    # boundary = _submit -> _await -> _commit; DualStrictAvgSync (rl-algo-critic-family
    # 4.2.3) interleaves the actor and critic channels between the three steps.
    def _submit(self, driver, *, rollout_id, stats) -> None:
        if self.current is None or self.permit is None:
            raise RuntimeError("strict sync called outside an active round")
        if rollout_id != self.current.policy_version:
            raise RuntimeError("rollout ID differs from the global policy version")
        driver.phase("export_push", rollout_id=rollout_id)
        # The strict delta is taken against the exact base version.
        local = _at_version(_lora(driver.export_local()), rollout_id)
        self.bridge.submit_local_state(self.permit, self.current, local, stats)
        self._submit_ts = unix_now()
        self.bridge.release_current(rollout_id)
        self.current = None

    def _await(self, driver, *, rollout_id) -> CanonicalLoraState:
        driver.phase("wait_global", policy_version=rollout_id + 1)
        current = self.bridge.wait_for_global_policy(rollout_id + 1)
        # The strict client receives broadcasts in the background, so the
        # receive time is not separated: the wait includes it.
        timing = SyncTiming(self._submit_ts, unix_now())
        driver.emit("rl_sync_timing", rollout_id=rollout_id, outer_sync="strict", **timing.fields())
        return current

    def _commit(self, driver, current: CanonicalLoraState) -> SyncBoundary:
        state = self._apply(driver, current)
        self.current = current
        stop = current.policy_version >= self.config.global_rounds
        self.permit = None if stop else self.bridge.wait_for_round()
        return SyncBoundary(state, stop)

    def published(self, driver, *, rollout_id, policy_hash) -> None:
        pass

    def outer_phase(self, driver, *, rollout_id: int) -> str:
        """3.8: pausable only while the next PULL permit is held and the syncer
        has not started finalizing (pause_audit.md: strict row)."""
        client = getattr(self.bridge, "client", None)
        finalizing = getattr(client, "finalizing", None)
        if finalizing is not None and finalizing.is_set():
            return "finalizing"
        if self.current is None:
            return "in-boundary"
        if self.permit is None:
            return "stop-round"
        return PAUSABLE_PHASE

    def finish(self, driver) -> None:
        if self.bridge is None or self.current is None:
            raise RuntimeError("finalized an uninitialized strict sync")
        final = self.bridge.finalize()
        if policy_hash(final) != policy_hash(self.current):
            raise RuntimeError("final policy differs from the committed global policy")

    def close(self, reason: int = LeaveReason.FINISHED) -> None:
        if self.bridge is not None:  # strict roster: no LEAVE semantics
            self.bridge.client.close()


def _pool_local_round_fields(stats: LocalRoundStats, base_version: int, payload_bytes: int) -> dict:
    """0.24: the strict bridge's ``rl_local_round`` fields (yeto/rl/bridge.py
    ``_record_submission``) for an island-pool round; base = the syncer's outer version."""
    return {
        **asdict(stats),
        "rl/active_groups": stats.active_groups,
        "rl/completed_groups": stats.completed_groups,
        "rl/cancelled_groups": stats.cancelled_groups,
        "rl/completed_trajectories": stats.completed_trajectories,
        "rl/action_tokens": stats.action_tokens,
        "rl/tool_wait_seconds": stats.tool_wait_seconds,
        "rl/reward_mean": stats.reward_mean,
        "rl/reward_std": stats.reward_std,
        "rl/rollout_seconds": stats.rollout_seconds,
        "rl/group_p50_seconds": stats.group_p50_seconds,
        "rl/group_p95_seconds": stats.group_p95_seconds,
        "rl/group_p99_seconds": stats.group_p99_seconds,
        "rl/zero_variance_group_ratio": stats.zero_variance_group_ratio,
        "rl/global_policy_version": base_version,
        "rl/rollout_policy_version": base_version,
        "rl/mixed_version_group_count": 0,
        "rl/local_delta_norm": stats.delta_l2_norm,
        "rl/current_vs_rollout_kl": stats.mean_kl,
        "rl/ess_ratio": stats.ess_ratio,
        "rl/clip_fraction": stats.clip_fraction,
        "sync/bytes_sent": payload_bytes,
    }


def _combined_delta_norm(submissions) -> float | None:
    """sqrt of the summed squared submission norms; None when nothing was submitted or
    any submission is unmeasured (an empty round has no measured delta, not a 0.0 one)."""
    norms = [s.delta_l2_norm for s in submissions]
    if not norms or any(n is None for n in norms):
        return None
    return math.sqrt(sum(n * n for n in norms))


def _flat(state: CanonicalLoraState, specs) -> torch.Tensor:
    """The LoRA vector as one flat f32 tensor in ``specs`` order."""
    parts = [state.tensors[spec.name].detach().to(torch.float32).reshape(-1) for spec in specs]
    return torch.cat(parts) if parts else torch.zeros(0, dtype=torch.float32)


def _unflat(flat: torch.Tensor, version: int, template: CanonicalLoraState, specs) -> CanonicalLoraState:
    tensors, offset = {}, 0
    for spec in specs:
        tensors[spec.name] = flat[offset:offset + spec.numel].reshape(spec.shape).clone()
        offset += spec.numel
    if offset != flat.numel():
        from yeto.rl.core import StrictRlInvariantError

        raise StrictRlInvariantError("layout_hash_mismatch",
                                     f"pool base has {flat.numel()} values, layout needs {offset}")
    return canonical_state(version, tensors, base_model_revision=template.base_model_revision,
                           lora_config_hash=template.lora_config_hash,
                           layout_hash=template.layout_hash, expected_specs=specs)


class PoolAvgSync(RoundCutHooks):
    """Sync session of a LoRA island in a dynamic island pool.

    Same session interface as :class:`StrictAvgSync`, on the fragment-round
    syncer with membership options (lease, capacity quorum, soft deadline,
    carry discount, final grace): join at start (island 0 seeds the initial
    vector when the syncer has none yet), one delta per boundary (theta - base as one
    flat f32 fragment; c_tokens = ``stats.action_tokens``, c_steps =
    ``local_optimizer_steps``), then the next base is reset-applied. The
    driver's rollout ids stay local round ids; the syncer's outer version is
    tracked separately (``base_version``) because a late island may see it
    jump. Leaves the pool at finish/close.
    """

    OUTER_SYNC_KIND = "elastic"

    def __init__(self, config: BridgeConfig, *, progress: StrictIslandProgress | None = None,
                 client: Any = None, syncer_epoch: int = 0, base_wait_s: float = 3600.0,
                 groups_per_round: int | None = None, lease_s: float | None = None) -> None:
        self.config = config
        # the syncer's --island-lease-s; the client heartbeats every lease_s/3
        self.lease_s = DEFAULT_ISLAND_LEASE_S if lease_s is None else float(lease_s)
        # 0.21: groups one round draws from the data source; used to advance the
        # cursor on a restart whose ledger holds no cursor (fresh machine).
        self._sleep = __import__("time").sleep
        self.groups_per_round = groups_per_round if groups_per_round is not None else getattr(
            config, "groups_per_round", None)
        self.progress = progress
        self.syncer_epoch = int(syncer_epoch)
        self.base_wait_s = base_wait_s
        self.client = client
        self.template: CanonicalLoraState | None = None
        self.specs = None
        self.base: torch.Tensor | None = None
        self.base_version: int | None = None
        self.in_boundary = False
        self.left = False
        self._leave_lock = threading.Lock()

    def _client(self):
        if self.client is None:
            from yeto.rl.bridge import _session_contract
            from yeto.rl.core import build_avg_layout

            c = self.config
            layout = build_avg_layout(self.specs)
            config = PoolClientConfig(
                c.syncer_addr, c.learner_id, lease_s=self.lease_s, syncer_epoch=self.syncer_epoch,
                session_contract_hash=_session_contract(layout, config_island_contract_sha256(c)),
                compat_group=getattr(c, "compat_group", None), wan_streams=c.wan_streams)
            # looked up on the module at call time: tests substitute the client class
            self.client = pool_client.PoolIslandClient(config, layout, on_event=self._client_event)
        return self.client

    _TAPE_CLIENT_EVENTS = ("elastic_rejoin", "elastic_rejoin_failed", "elastic_debug_pause",
                           "elastic_debug_pause_end")

    def _client_event(self, ev: dict) -> None:
        """0.22: re-JOIN outcomes go onto the island tape."""
        driver = getattr(self, "_driver", None)
        if driver is not None and ev.get("event") in self._TAPE_CLIENT_EVENTS:
            fields = {k: v for k, v in ev.items() if k != "event"}
            driver.emit(ev["event"], **fields)

    def _base_timing(self, submit_ts: float, base) -> SyncTiming:
        """Timing of ``base``; the client records receive time only
        for its latest base, so an older one has no global_ready_ts."""
        timing = getattr(self.client, "latest_base_timing", None)
        if timing is None or getattr(self.client, "latest_base", None) is not base:
            return SyncTiming(submit_ts, None)
        ready_ts, recv_seconds = timing
        return SyncTiming(submit_ts, ready_ts, recv_seconds)

    def _wait(self, newer_than):
        base = self.client.wait_base(newer_than=newer_than, timeout_s=self.base_wait_s)
        if base is None:
            raise RuntimeError(f"no syncer base newer than {newer_than} within "
                               f"{self.base_wait_s}s; errors: {self.client.errors}")
        return base

    def _apply(self, driver: IslandDriver, base, rollout_id: int) -> TrainableState:
        self.base, self.base_version = base.params, int(base.outer_version)
        state = _unflat(self.base, rollout_id, self.template, self.specs)
        return driver.apply_policy(TrainableState.from_lora(state), optimizer="reset",
                                   local_step=rollout_id * self.config.local_optimizer_steps,
                                   outer_version=int(base.outer_version))

    def start(self, driver: IslandDriver) -> SyncStart:
        self.template = _lora(driver.export_local())
        self.config = learned_layout(self.config, self.template)
        # The syncer layout orders tensors by spec (core.build_avg_layout).
        self.specs = tuple(sorted(self.config.expected_specs or ())) or tuple(sorted(self.template.specs))
        self._driver = driver
        injected = self.client is not None  # a client built by _client() already reports to the tape
        client = self._client()
        if injected and getattr(client, "_on_event", None) is not None \
                and not getattr(client, "_tape_hooked", False):
            inner = client._on_event  # an injected client: chain the tape hook

            def chained(ev, _inner=inner):
                _inner(ev)
                self._client_event(ev)
            client._on_event, client._tape_hooked = chained, True
        client.final_outer_version = int(self.config.global_rounds)  # syncer total_steps (0.26)
        ack = client.join()
        driver.phase("elastic_join", catch_up=ack.catch_up, base_version=ack.base_version)
        base = client.wait_base(newer_than=None, timeout_s=1.0)
        if base is None:
            if int(self.config.learner_id) == 0:  # the syncer takes INIT from island 0 only
                client.elastic_init(_flat(self.template, self.specs))
            base = self._wait(None)
        # 0.21: a restarted island resumes after its own trained rounds and never
        # behind the syncer's version (the driver then seeks the data cursor).
        ledger = getattr(driver, "ledger", None)
        ledger_next = ledger.next_rollout_id() if ledger is not None else 0
        start = max(ledger_next, int(base.outer_version), 0)
        if start > 0:
            driver.phase("elastic_resume", rollout_id=start, ledger_next=ledger_next,
                         base_version=ack.base_version, outer_version=base.outer_version)
        self.client.inner_step = start * self.config.local_optimizer_steps
        state = self._apply(driver, base, start)
        return SyncStart(state, start, start >= self.config.global_rounds)

    def debug_delay_s(self) -> float:
        """0.25: ``YETO_RL_ELASTIC_DEBUG_DELAY`` = "ISLAND:S[,...]" (bare S = all)."""
        import os

        from yeto.rl.pool_client import DEBUG_DELAY_ENV, parse_elastic_debug_delay

        spec = os.environ.get(DEBUG_DELAY_ENV, "")
        if not spec:
            return 0.0

        table = parse_elastic_debug_delay(spec)
        return float(table.get(int(self.config.learner_id), table.get(-1, 0.0)))

    def debug_pause(self) -> tuple[int, float] | None:
        """``YETO_RL_ELASTIC_DEBUG_PAUSE`` = "ISLAND:AFTER_V:S[,...]" -> (after_v, s) for this island."""
        import os

        from yeto.rl.pool_client import DEBUG_PAUSE_ENV, parse_elastic_debug_pause

        spec = os.environ.get(DEBUG_PAUSE_ENV, "")
        if not spec:
            return None
        return parse_elastic_debug_pause(spec).get(int(self.config.learner_id))

    def _maybe_pause_link(self, driver) -> None:
        """Test switch: once per process, after a base >= AFTER_V was applied."""
        if getattr(self, "_pause_done", False):
            return
        pause = self.debug_pause()
        if pause is None or self.base_version is None or self.base_version < pause[0]:
            return
        self._pause_done = True
        driver.phase("elastic_debug_pause_armed", base_version=self.base_version, pause_s=pause[1])
        self.client.pause_link(pause[1])

    def restart_cursor_fallback(self, current: Mapping[str, int] | None,
                                start_rollout_id: int) -> dict[str, int] | None:
        """0.21: the ledger has no cursor for ``start_rollout_id`` (e.g. a fresh
        machine joining at base_version > 0): see :func:`whole_round_restart_cursor`."""
        return whole_round_restart_cursor(current, start_rollout_id, self.groups_per_round)

    def _reached_final(self) -> bool:
        """A pool island ends once it applied the syncer's final outer
        version, not after ``global_rounds`` LOCAL rounds.  A re-JOINed island lost
        rounds (its delta refused while it was not a member) yet its local rollout
        id kept counting, so on the local count it would leave before the last
        outer step.  When base == rollout_id + 1 (no rejoin) both rules agree.
        Extra rounds past the local schedule run at the trainer's tail learning
        rate (linear decay: 0) -- known limitation."""
        return self.base_version is not None and self.base_version >= self.config.global_rounds

    def is_final_round(self, driver, *, rollout_id: int) -> bool:
        if self.base_version is not None:
            return self.base_version + 1 >= self.config.global_rounds
        return rollout_id + 1 >= self.config.global_rounds

    def boundary(self, driver, *, rollout_id, stats) -> SyncBoundary:
        if self.base is None:
            raise RuntimeError("pool sync called outside an active round")
        if rollout_id + 1 > self.config.global_rounds:
            driver.phase("elastic_extra_round", rollout_id=rollout_id, base_version=self.base_version)
        self.in_boundary = True
        driver.phase("export_push", rollout_id=rollout_id, base_version=self.base_version)
        update = _flat(_lora(driver.export_local()), self.specs) - self.base
        sent_on = self.base_version
        stats = replace(stats, delta_l2_norm=float(torch.linalg.vector_norm(update)))
        delay = self.debug_delay_s()
        if delay > 0:  # 0.25 test switch (heartbeats continue on their own thread)
            driver.phase("elastic_debug_delay", rollout_id=rollout_id, delay_s=delay)
            self._sleep(delay)
        driver.emit("rl_local_round", **_pool_local_round_fields(stats, sent_on, 4 * update.numel()),
                    **{"sync/base_outer_version": sent_on})
        self.client.inner_step += self.config.local_optimizer_steps
        try:
            self.client.raise_if_finished()
            self.client.delta_tensor(base_version=sent_on, c_tokens=int(stats.action_tokens),
                                     c_steps=self.config.local_optimizer_steps, update=update)
            submit_ts = unix_now()
            if self.progress is not None:
                self.progress.commit_round(stats)
            driver.phase("wait_global", base_version=sent_on)
            base = self._wait(sent_on)
            driver.emit("rl_sync_timing", rollout_id=rollout_id, outer_sync="elastic",
                        base_version=int(base.outer_version),
                        **self._base_timing(submit_ts, base).fields())
            state = self._apply(driver, base, rollout_id + 1)
            self._maybe_pause_link(driver)
        except PoolFinished as done:
            return self._finished(driver, done, rollout_id=rollout_id, sent_on=sent_on)
        self.in_boundary = False
        return SyncBoundary(state, self._reached_final())

    def _finished(self, driver, done, *, rollout_id: int, sent_on: int) -> SyncBoundary:
        """0.26: the syncer ended the run while this (late) island was still
        pushing: end normally on the final cut (exit 0), not BrokenPipe/exit 1."""
        base = self.client.latest_base
        driver.emit("elastic_finished", rollout_id=rollout_id, reason=done.reason,
                    final_outer_version=done.final_outer_version, sent_on=sent_on,
                    base_version=None if base is None else base.outer_version)
        self.leave(LeaveReason.FINISHED)
        self.in_boundary = False
        if base is not None and base.outer_version > sent_on:
            state = self._apply(driver, base, rollout_id + 1)
        else:
            state = TrainableState.from_lora(_at_version(_lora(driver.export_local()), rollout_id + 1))
        return SyncBoundary(state, True)

    def published(self, driver, *, rollout_id, policy_hash) -> None:
        pass

    def outer_phase(self, driver, *, rollout_id: int) -> str:
        return "in-boundary" if self.in_boundary else PAUSABLE_PHASE

    def finish(self, driver) -> None:
        self.leave(LeaveReason.FINISHED)

    def leave(self, reason: int) -> bool:
        """Leave the pool once per process; True when this call left (the first
        reason wins: a reclaim listener's PREEMPTED is not overwritten by the
        driver's close). The reason goes on the island tape; a failure to
        close is reported as ``elastic_leave_failed``, never raised: the driver
        may be propagating the original error."""
        with self._leave_lock:
            if self.client is None or self.left:
                return False
            self.left = True
        code = sendable(reason)
        driver = getattr(self, "_driver", None)
        try:
            not_sent = self.client.leave(code)
        except Exception as error:  # noqa: BLE001 - the syncer may already be gone
            if driver is not None:
                driver.emit("elastic_leave_failed", reason=int(code), reason_name=code.name,
                            error_type=type(error).__name__, error=str(error))
            return False
        if driver is not None:
            # sent=False: no LEAVE reached the syncer (e.g. the run had already
            # ended), so its tape has no pool_leave for this island.
            extra = {} if not_sent is None else {"not_sent": not_sent}
            driver.emit("elastic_leave", reason=int(code), reason_name=code.name,
                        sent=not_sent is None, **extra)
        return True

    def close(self, reason: int = LeaveReason.FINISHED) -> None:
        if self.client is not None:
            self.leave(reason)
            self.client.close()


# ---------------------------------------------------------------------------
# Strict-avg with a critic: two syncer channels, one atomic commit
# ---------------------------------------------------------------------------
class CrossChannelCommitError(RuntimeError):
    """The actor or critic channel did not reach v+1: neither role was applied."""


class _CriticDriverView:
    """What StrictAvgSync needs from a driver, for the critic role: export and
    apply go to the trainer's critic (full-parameter tensors, critic layout)."""

    def __init__(self, driver: IslandDriver, identity: tuple[str, str]) -> None:
        # identity: (base model revision, critic_layout_hash). The critic layout
        # hash (value head, param_mode, real dtypes) rides as the channel's config
        # hash; the channel's tensor layout hash is the canonical fp32 one.
        self.driver = driver
        self.base_model_revision, self.critic_layout_hash = identity

    PREFIX = "critic."

    def critic_state(self, version: int, tensors=None) -> CanonicalLoraState:
        tensors = self.driver.trainer.export_critic_state() if tensors is None else tensors
        return canonical_state(
            version,
            {self.PREFIX + k: v for k, v in tensors.items()},
            base_model_revision=self.base_model_revision,
            lora_config_hash=self.critic_layout_hash,
        )

    def export_local(self) -> TrainableState:
        return TrainableState.from_lora(self.critic_state(0))

    def apply_policy(self, state: TrainableState, *, optimizer: str, local_step: int) -> TrainableState:
        # The critic keeps its own optimizer state across rounds (saved by the round
        # cut, 4.3); only the weights are replaced by the committed average.
        del optimizer, local_step
        written = self.driver.trainer.import_critic_state(
            {k[len(self.PREFIX):]: v for k, v in state.to_lora().tensors.items()})
        # Evidence of the applied average (both hashes over FP32 values): the
        # channel's canonical critic state, and the critic masters as written
        # back (import_critic_state re-hashes them; bf16 params are checked
        # against their master casts there).
        self.driver.emit(
            "rl_critic_apply",
            policy_version=state.policy_version,
            **{"sync/global_critic_hash": state.policy_tensor_hash(),
               "rl/critic/applied_weights_sha256": written},
        )
        return state

    def phase(self, name: str, **fields: Any) -> None:
        self.driver.phase(f"critic_{name}", **fields)

    def emit(self, event: str, **fields: Any) -> None:
        self.driver.emit(event, channel="critic", **fields)


class DualStrictAvgSync:
    """Strict-avg of actor (LoRA, actor syncer) + critic (full parameters, critic
    syncer). Round v -> v+1 is applied to the trainer only when BOTH channels
    returned v+1; otherwise neither is applied, ``CrossChannelCommitError`` is
    raised and the island stays at the last committed round v (in memory when
    ``keep_committed``; durably through the round cut, whose critic round must
    equal the actor round, 4.3)."""

    # a strict roster has every island train every round: one island cannot end on
    # its own when its buffer is exhausted
    ends_on_data_end = False

    OUTER_SYNC_KIND = "strict"

    def __init__(self, config: BridgeConfig, *, critic_syncer_addr: tuple[str, int],
                 progress: StrictIslandProgress | None = None,
                 client_factory: Callable[[StrictRlBridge], Any] | None = None,
                 critic_client_factory: Callable[[StrictRlBridge], Any] | None = None,
                 keep_committed: bool = False) -> None:
        self.config = config
        self.critic_syncer_addr = critic_syncer_addr
        self.actor = StrictAvgSync(config, progress=progress, client_factory=client_factory)
        self.critic: StrictAvgSync | None = None
        self.critic_client_factory = critic_client_factory
        self.view: _CriticDriverView | None = None
        self.keep_committed = keep_committed
        self.committed: tuple[int, TrainableState, dict] | None = None
        self.committed_version: int | None = None

    def _critic_config(self, driver: IslandDriver) -> BridgeConfig:
        layout = driver.trainer.critic_layout()
        self.view = _CriticDriverView(driver, (self.config.base_model_revision, layout))
        initial = self.view.critic_state(0)
        tape = Path(self.config.event_tape)
        return replace(
            self.config,
            syncer_addr=self.critic_syncer_addr,
            expected_specs=initial.specs,
            lora_config_hash=layout,
            layout_hash=initial.layout_hash,
            event_tape=str(tape.with_name(tape.stem + "-critic" + tape.suffix)),
            audit_dir=None,
        )

    def _remember(self, driver: IslandDriver, version: int) -> None:
        self.committed_version = version
        if self.keep_committed:
            self.committed = (version, driver.export_local(), driver.trainer.export_critic_state())

    def start(self, driver: IslandDriver) -> SyncStart:
        self.critic = StrictAvgSync(self._critic_config(driver), client_factory=self.critic_client_factory)
        critic = self.critic.start(self.view)
        start = self.actor.start(driver)
        if critic.rollout_id == start.rollout_id - 1 and not critic.finished:
            critic = self._critic_catchup(driver, critic.rollout_id, start)
        if critic.rollout_id != start.rollout_id or critic.finished != start.finished:
            raise CrossChannelCommitError(
                f"actor channel starts at round {start.rollout_id}, critic channel at {critic.rollout_id}")
        self._remember(driver, start.rollout_id)
        return start

    def _critic_catchup(self, driver: IslandDriver, version: int, actor: SyncStart) -> SyncStart:
        """The island died after the actor channel committed round ``version + 1``
        but before its critic push for that round reached the critic syncer (a
        ~2.4 GB upload). The fixed-roster critic syncer still
        waits for this learner's round-``version + 1`` contribution, and the trained
        critic of that round is lost. Submit the committed critic unchanged (zero
        delta) so the critic channel also reaches ``version + 1``; the other islands'
        critic updates are kept. Recorded as ``rl_critic_catchup``."""
        driver.phase("critic_catchup", policy_version=version + 1)
        stats = LocalRoundStats(
            island_id=self.config.learner_id, local_round_id=version + 1,
            base_policy_version=version, active_groups=0, completed_groups=0,
            cancelled_groups=0, completed_trajectories=0, action_tokens=0,
            tool_wait_seconds=0.0, group_p50_seconds=0.0, group_p95_seconds=0.0,
            group_p99_seconds=0.0, reward_mean=0.0, reward_std=0.0,
            zero_variance_group_ratio=0.0, mean_kl=None, ess_ratio=None,
            clip_fraction=None, delta_l2_norm=0.0, rollout_seconds=0.0, train_seconds=0.0)
        self.critic._submit(self.view, rollout_id=version, stats=stats)
        state = self.critic._await(self.view, rollout_id=version)
        if state.policy_version != actor.rollout_id:
            raise CrossChannelCommitError(
                f"critic catch-up returned v{state.policy_version}, actor is at v{actor.rollout_id}")
        boundary = self.critic._commit(self.view, state)
        driver.emit("rl_critic_catchup", policy_version=state.policy_version,
                    **{"sync/global_critic_hash": state.policy_tensor_hash()})
        return SyncStart(boundary.state, state.policy_version, boundary.stop)

    def restart_cursor_fallback(self, current, start_rollout_id: int):
        return self.actor.restart_cursor_fallback(current, start_rollout_id)

    def is_final_round(self, driver, *, rollout_id: int) -> bool:
        return self.actor.is_final_round(driver, rollout_id=rollout_id)

    def boundary(self, driver, *, rollout_id, stats) -> SyncBoundary:
        target = rollout_id + 1
        try:
            # push both channels before waiting on either (no cross-channel wait cycle)
            self.actor._submit(driver, rollout_id=rollout_id, stats=stats)
            self.critic._submit(self.view, rollout_id=rollout_id, stats=stats)
            actor = self.actor._await(driver, rollout_id=rollout_id)
            critic = self.critic._await(self.view, rollout_id=rollout_id)
            if actor.policy_version != target or critic.policy_version != target:
                raise CrossChannelCommitError(
                    f"channels returned actor v{actor.policy_version} / critic v{critic.policy_version}, "
                    f"expected v{target}")
        except Exception as error:
            self._rollback(driver)
            raise CrossChannelCommitError(
                f"round {target} not committed: {error}; neither actor nor critic applied, "
                f"the island stays at committed round {self.committed_version}") from error
        self.critic._commit(self.view, critic)
        boundary = self.actor._commit(driver, actor)
        self._remember(driver, target)
        driver.phase("dual_commit", policy_version=target)
        return boundary

    def _rollback(self, driver: IslandDriver) -> None:
        if self.committed is None:
            return  # durable rollback: restore the last round cut (critic round == actor round)
        version, actor, critic = self.committed
        driver.apply_policy(actor, optimizer="reset", local_step=version * self.config.local_optimizer_steps)
        driver.trainer.import_critic_state(critic)

    def published(self, driver, *, rollout_id, policy_hash) -> None:
        pass

    def outer_phase(self, driver, *, rollout_id: int) -> str:
        return self.actor.outer_phase(driver, rollout_id=rollout_id)

    def finish(self, driver) -> None:
        self.actor.finish(driver)
        self.critic.finish(self.view)

    def close(self, reason: int = LeaveReason.FINISHED) -> None:
        self.actor.close(reason)
        if self.critic is not None:
            self.critic.close(reason)


# ---------------------------------------------------------------------------
# Decoupled
# ---------------------------------------------------------------------------
class DecoupledIslandProgress:
    """Decoupled island progress in the legacy schema-4 file."""

    def __init__(self, args: Any) -> None:
        self.args = args

    def after_generate(self, *, rollout_id, policy_token, metrics) -> None:
        payload = legacy_progress._load_decoupled_checkpoint(self.args)
        if (
            payload is None
            or payload.get("next_rollout_id") != rollout_id
            or payload.get("policy_token") != policy_token
        ):
            raise RuntimeError("decoupled RL progress changed during rollout")
        if payload.get("rollout_metrics"):
            return  # written by the rollout process with its group queue
        legacy_progress._save_decoupled_checkpoint(
            self.args,
            snapshot=PolicySnapshot(
                rollout_id, tuple(payload["fragment_versions"]), payload["policy_hash"]
            ),
            optimizer_steps=payload["optimizer_steps"],
            action_tokens=payload["action_tokens"],
            rollout_metrics=metrics,
            local_round_stats=payload.get("local_round_stats"),
            completed_groups=payload["completed_groups"],
        )


class DecoupledSync(RoundCutHooks):
    """Run-until-stop decoupled fragments through PolicyState/Publisher.

    Mirrors ``DecoupledMilesPolicySync`` step for step; ``_record_local_round``
    is the legacy implementation (called unbound, it only needs
    ``_append_event`` and ``snapshot``).
    """

    # read by the driver handshake (rl-algo-critic-family 2.3: no critic here)
    OUTER_SYNC_KIND = "decoupled"

    def __init__(
        self,
        args: Any,
        *,
        bridge_factory: Callable[..., Any] | None = None,
        client_factory: Callable[[Any], Any] | None = None,
    ) -> None:
        self.args = args
        self.bridge_factory = bridge_factory
        self.client_factory = client_factory
        self.bridge = None
        self.current: CanonicalLoraState | None = None
        self.snapshot: PolicySnapshot | None = None
        self.optimizer_steps = 0
        self.action_tokens = 0
        self.finished = False
        self._driver: IslandDriver | None = None
        # Wall seconds blocked on the syncer in the current boundary.
        self._remote_wait_seconds = 0.0

    # legacy-compatible helpers ------------------------------------------
    def _append_event(self, event: dict[str, Any]) -> None:
        self._driver.events.append(event)

    def _publish_outer_version(self, versions) -> None:
        """A synced buffer trainer (a decoupled synced group: ``sample_roles``
        module doc) states the merged version of its fragment cut on the driver
        (``IslandDriver.outer_version``): every fragment merged at least that many
        times (``full_parameter_sync.merged_version``, the same numbering). Its
        samplers follow its local versions, so this is evidence (``rl_publication``
        carries it), not the gate. Colocated decoupled islands keep their tapes."""
        if getattr(self.args, "yeto_rl_sample_lane", None) is None:
            return
        from .full_parameter_sync import merged_version

        self._driver.outer_version = merged_version(tuple(versions))
        self._driver.fragment_versions = tuple(int(v) for v in versions)

    _record_local_round = legacy_progress.DecoupledProgress._record_local_round
    _record_final_payload = legacy_progress.DecoupledProgress._record_final_payload
    _save_progress = legacy_progress.DecoupledProgress._save_progress

    def _apply(self, state: CanonicalLoraState, *, reset: bool) -> CanonicalLoraState:
        self._driver.apply_policy(
            TrainableState.from_lora(state),
            optimizer="reset" if reset else "preserve",
            local_step=self.optimizer_steps,
        )
        return state

    def _snapshot_state(self, snapshot: PolicySnapshot) -> TrainableState:
        self._driver.emit(
            "rl_policy_snapshot",
            **{
                "rl/rollout_id": snapshot.rollout_id,
                "rl/policy_token": snapshot.token,
                "rl/policy_hash": snapshot.policy_hash,
                "rl/fragment_versions": list(snapshot.fragment_versions),
                "rl/canonical_layout_hash": self.current.layout_hash,
                "rl/sync_layout_fingerprint": self.args.yeto_rl_sync_layout_fingerprint,
                "rl/mixed_version_group_count": 0,
            },
        )
        return TrainableState.from_lora(_at_version(self.current, snapshot.rollout_id))

    # session -------------------------------------------------------------
    def start(self, driver: IslandDriver) -> SyncStart:
        from yeto.rl import decoupled

        self._driver = driver
        args = self.args
        initial = _lora(driver.export_local())
        adapter = getattr(args, "yeto_rl_initial_adapter", None)
        adapter_sha = getattr(args, "yeto_rl_initial_adapter_sha256", None)
        if (adapter is None) != (adapter_sha is None):
            raise ValueError(
                "decoupled RL initial adapter path and SHA256 must be set together"
            )
        parent_hash = None
        if adapter is not None:
            from yeto.rl.initial_adapter import load_initial_adapter

            initial = load_initial_adapter(
                adapter, adapter_sha, model=args.yeto_rl_model, expected=initial
            )
            parent_hash = policy_tensor_hash(initial)
        checkpoint_error = None
        try:
            checkpoint = legacy_progress._load_decoupled_checkpoint(args)
        except RuntimeError as error:
            checkpoint, checkpoint_error = None, error
        if checkpoint is not None:
            self.optimizer_steps = checkpoint["optimizer_steps"]
            self.action_tokens = checkpoint["action_tokens"]

        factory = self.bridge_factory or decoupled.DecoupledRlBridge
        self.bridge = factory(initial, args.yeto_rl_bridge_config)
        if self.client_factory is not None:
            self.bridge.client.close()
            self.bridge.client = self.client_factory(self.bridge)
        self.bridge.start()
        cut = self.bridge.wait_for_initial_cut(
            optimizer_steps=self.optimizer_steps, action_tokens=self.action_tokens
        )
        versions = cut.fragment_versions
        if any(versions) and checkpoint is None:
            detail = "missing" if checkpoint_error is None else str(checkpoint_error)
            raise RuntimeError(
                f"nonzero decoupled RL cut has no valid island checkpoint: {detail}"
            )
        if (
            parent_hash is not None
            and not any(versions)
            and policy_tensor_hash(cut.state) != parent_hash
        ):
            raise RuntimeError(
                "decoupled RL initial adapter policy differs from version-zero cut"
            )
        if parent_hash is not None and checkpoint is None:
            self._append_event(
                {
                    "event": "rl_initial_adapter",
                    "parent_adapter_sha256": adapter_sha,
                    "parent_policy_hash": parent_hash,
                }
            )
        if checkpoint is not None and any(
            current < saved for current, saved in zip(versions, checkpoint["fragment_versions"])
        ):
            raise RuntimeError("decoupled RL syncer cut predates island checkpoint")
        # Restart: the authoritative cut is applied with an optimizer reset.
        self.current = self._apply(_at_version(cut.state, self.optimizer_steps), reset=True)
        self.bridge.commit_initial_cut(
            cut, optimizer_steps=self.optimizer_steps, action_tokens=self.action_tokens
        )
        self.snapshot = PolicySnapshot.create(self.optimizer_steps, self.current, versions)
        self._publish_outer_version(versions)
        self._save_progress(self.snapshot, stats=None)
        startup_manifest = getattr(self.bridge, "startup_final_manifest", None)
        if startup_manifest is not None:
            self.bridge.acknowledge_finalization(startup_manifest)
            self._record_final_payload(self.bridge.final_payload_bytes_received)
            self.finished = True
        return SyncStart(
            self._snapshot_state(self.snapshot), self.snapshot.rollout_id, self.finished
        )

    def published(self, driver, *, rollout_id, policy_hash) -> None:
        if (
            self.snapshot is None
            or rollout_id != self.snapshot.rollout_id
            or policy_hash != self.snapshot.policy_hash
        ):
            raise RuntimeError("published policy differs from the decoupled snapshot")
        self.args.yeto_rl_policy_token = self.snapshot.token

    def _commit_final_cut(self, manifest, final, *, stats, final_payload_bytes_received=0):
        self.current = self._apply(final, reset=False)
        self.snapshot = PolicySnapshot.create(
            final.policy_version, self.current, manifest.versions
        )
        self._publish_outer_version(manifest.versions)
        self._save_progress(self.snapshot, stats=stats)
        self.bridge.acknowledge_finalization(manifest)
        if final_payload_bytes_received:
            self._record_final_payload(final_payload_bytes_received)
        self.finished = True
        return SyncBoundary(self._snapshot_state(self.snapshot), stop=True)

    def _finish(self, *, policy_version, stats) -> SyncBoundary:
        manifest, final = self._remote_wait(self.bridge.wait_for_final_cut, policy_version=policy_version)
        return self._commit_final_cut(
            manifest,
            final,
            stats=stats,
            final_payload_bytes_received=self.bridge.final_payload_bytes_received,
        )

    def outer_phase(self, driver, *, rollout_id: int) -> str:
        # Decoupled is not pause-certified (pause_audit); report finalization
        # anyway so the veto reason is the precise one.
        if self.bridge is not None and self.bridge.finalizing:
            return "finalizing"
        return PAUSABLE_PHASE

    def is_final_round(self, driver, *, rollout_id: int) -> bool:
        # Decoupled: final once the syncer's final cut is known (finalizing),
        # or this round exhausts the island's optional step budget.
        if self.bridge is not None and self.bridge.finalizing:
            return True
        budget = getattr(self.args, "yeto_rl_learner_budget_steps", None)
        return budget is not None and budget == self.optimizer_steps + 1

    def boundary(self, driver, *, rollout_id, stats) -> SyncBoundary:
        import time

        started = time.monotonic()
        self._remote_wait_seconds = 0.0
        result = self._boundary(driver, rollout_id=rollout_id, stats=stats)
        self._append_event(
            {
                "event": "rl_sync_hook",
                "rl/rollout_id": rollout_id,
                "sync/hook_seconds": time.monotonic() - started,
                "sync/remote_quorum_wait_seconds": self._remote_wait_seconds,
                "sync/finalization": result.stop,
            }
        )
        return result

    def _remote_wait(self, call, *args, **kwargs):
        """Run a bridge call that blocks on the syncer and add its wall time
        to this boundary's ``sync/remote_quorum_wait_seconds``. A
        normal decoupled round does not block, so the value stays 0 there."""
        import time

        started = time.monotonic()
        try:
            return call(*args, **kwargs)
        finally:
            self._remote_wait_seconds += time.monotonic() - started

    def _boundary(self, driver, *, rollout_id, stats) -> SyncBoundary:
        if (
            self.current is None
            or self.snapshot is None
            or rollout_id != self.snapshot.rollout_id
            or self.args.yeto_rl_policy_token != self.snapshot.token
        ):
            raise RuntimeError("decoupled synchronization outside its policy snapshot")
        next_rollout_id = rollout_id + 1
        local = _at_version(_lora(driver.export_local()), next_rollout_id)
        self.optimizer_steps += 1
        self.action_tokens += stats.action_tokens
        if self.optimizer_steps != next_rollout_id:
            raise RuntimeError("decoupled RL optimizer progress diverged from rollout ID")
        if self.bridge.finalizing:
            self._record_local_round(stats, rollout_id=rollout_id)
            return self._finish(policy_version=next_rollout_id, stats=stats)
        if getattr(self.args, "yeto_rl_learner_budget_steps", None) == self.optimizer_steps:
            consolidation = self._remote_wait(
                self.bridge.consolidate_budget, local, optimizer_steps=self.optimizer_steps, action_tokens=self.action_tokens
            )
            stats = replace(
                stats,
                delta_l2_norm=_combined_delta_norm(consolidation.submissions),
            )
            self._record_local_round(
                stats,
                rollout_id=rollout_id,
                submissions=consolidation.submissions,
                additional_payload_bytes_received=consolidation.bytes_received,
            )
            return self._commit_final_cut(consolidation.manifest, consolidation.state, stats=stats)

        driver.phase("drain_bcast", rollout_id=rollout_id)
        batch = self.bridge.drain_broadcasts(
            local, optimizer_steps=self.optimizer_steps, action_tokens=self.action_tokens
        )
        current = batch.state
        if batch.fragment_ids:
            current = self._apply(current, reset=False)
            self.bridge.commit_broadcasts(
                batch, optimizer_steps=self.optimizer_steps, action_tokens=self.action_tokens
            )
        driver.phase("drain_pull", rollout_id=rollout_id)
        submissions = self.bridge.submit_ready(
            current, optimizer_steps=self.optimizer_steps, action_tokens=self.action_tokens
        )
        stats = replace(
            stats,
            delta_l2_norm=_combined_delta_norm(submissions),
        )
        self._record_local_round(
            stats, rollout_id=rollout_id, batch=batch, submissions=submissions
        )
        if self.bridge.finalizing or any(
            s.global_step == self.args.yeto_rl_total_fragment_steps for s in submissions
        ):
            return self._finish(policy_version=next_rollout_id, stats=stats)
        self.current = current
        self.snapshot = PolicySnapshot.create(
            next_rollout_id, current, self.bridge.fragment_versions
        )
        self._publish_outer_version(self.snapshot.fragment_versions)
        self._save_progress(self.snapshot, stats=stats)
        return SyncBoundary(self._snapshot_state(self.snapshot), stop=False)

    def finish(self, driver) -> None:
        if not self.finished:
            raise RuntimeError("stopped before decoupled RL finalization")

    def close(self, reason: int = LeaveReason.FINISHED) -> None:
        if self.bridge is not None:  # no LEAVE semantics
            self.bridge.close()
