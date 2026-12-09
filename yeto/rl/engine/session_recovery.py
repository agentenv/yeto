"""Four-stage crash recovery state machine for durable SessionHost restarts.

When ``session_host.durable.enabled`` is true, a restarting SessionHost runs
four strictly ordered recovery phases before admitting new rollout rounds:

* **Phase 1 (WAL validation, lock, and incarnation continuity)** -- acquire the
  exclusive WAL ``flock``, verify ``run_prefix`` / ``sampler_id`` /
  ``proxy_listen`` / ``path_secret_sha256`` / ``schema_version``, quarantine
  corrupted SQLite files, enforce ``max_recovery_age_s``, and preserve the
  prior ``incarnation`` (while incrementing ``epoch``) when active groups exist
  within the recovery window. Verify shard lease continuity so a fenced or
  superseded host never hijacks another owner's shard.
* **Phase 2 (Buffer deduplication and dispenser reconciliation)** -- match WAL
  active groups against ``buffer.entries()`` so groups already written before a
  crash are marked ``SETTLED`` without duplicate writes; reconcile remaining
  groups with ``prompts.recover(entries, keep_positions=..., sweep_orphans=False)``
  and ``still_holds`` so live claims stay protected while expired/reassigned
  groups are abandoned and cleaned up.
* **Phase 3 (Concurrent sandbox probing and protected stale sweep)** -- probe
  every remaining live trial's :class:`~yeto.sandbox.handle.SandboxHandle`
  concurrently under ``reattach_timeout_s``, verify run/shard ownership, place
  surviving sandboxes in the protected whitelist (``exclude_ids`` /
  ``exclude_projects``), idempotently tear down lost/deduped/abandoned
  sandboxes, and only then sweep unregistered stale orphans.
* **Phase 4 (Gateway restoration and hot reattach)** -- implemented in concert
  with :meth:`yeto.rl.engine.agentic_round.AgenticRound.recover_from_plan`:
  restore all live trajectories under their original ``(trajectory_id,
  proxy_token)`` and recorded TITO token streams before opening the HTTP socket,
  attach reattach monitor tasks / completed verdicts / retryable failed slots,
  and emit :data:`RECOVERED_EVENT`.

Neutral core module: stdlib + local ``yeto.rl.engine`` / ``yeto.sandbox`` only.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
import shutil
import sqlite3
import time
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from yeto.sandbox.handle import ProbeResult, SandboxHandle, probe_docker_handle, teardown_docker_handle

from .engine_sampler import PromptItem
from .session_host import DurableConfig
from .session_wal import (
    ACTIVE_GROUP_STATUSES,
    DB_FILENAME,
    DIR_MODE,
    GROUP_ABANDONED,
    GROUP_SETTLED,
    TRIAL_COMPLETED,
    TRIAL_FAILED,
    TRIAL_OPENING,
    TRIAL_RUNNING,
    GroupRow,
    HostMeta,
    SessionSnapshot,
    SessionWAL,
    SessionWALCorruptionError,
    SessionWALLockError,
    SessionWALMismatchError,
    TrialRow,
)

logger = logging.getLogger(__name__)

RECOVERED_EVENT = "rl_session_host_recovered"
WAL_QUARANTINED_EVENT = "rl_session_host_wal_quarantined"
LOST_HOST_CRASH_SANDBOX_LOST = "host_crash_sandbox_lost"
LOST_WAL_CORRUPTED = "wal_sidecar_corrupted"


# -- serialization helpers for PromptItem & TrialVerdict ----------------------


def serialize_prompt_item(item: PromptItem) -> dict[str, Any]:
    """Serialize a :class:`PromptItem` into a JSON-safe mapping for WAL ``groups.item_json``."""
    return {
        "prompt_id": str(item.prompt_id),
        "prompt": str(item.prompt),
        "label": item.label,
        "metadata": dict(item.metadata),
    }


def deserialize_prompt_item(doc: Mapping[str, Any]) -> PromptItem:
    """Reconstruct a :class:`PromptItem` from WAL ``groups.item_json``."""
    return PromptItem(
        prompt_id=str(doc["prompt_id"]),
        prompt=str(doc.get("prompt") or ""),
        label=doc.get("label"),
        metadata=dict(doc.get("metadata") or {}),
    )


def serialize_verdict(trajectory: Any) -> dict[str, Any]:
    """Serialize an ``AgentTrajectory`` (including its ``TrialVerdict``) for WAL ``trials.verdict_json``."""
    verdict = getattr(trajectory, "verdict", None)
    return {
        "outcome": getattr(getattr(trajectory, "outcome", None), "value", str(getattr(trajectory, "outcome", ""))),
        "reward": float(getattr(trajectory, "reward", 0.0)),
        "reason": str(getattr(trajectory, "reason", "")),
        "policy_version": getattr(trajectory, "policy_version", None),
        "extra_metrics": dict(getattr(trajectory, "extra_metrics", None) or {}),
        "verdict": None if verdict is None else {
            "rewards": None if verdict.rewards is None else dict(verdict.rewards),
            "exception_type": verdict.exception_type,
            "exception_message": str(verdict.exception_message or ""),
            "timings_s": dict(verdict.timings_s or {}),
            "agent_metrics": dict(verdict.agent_metrics or {}),
            "trial_dir": verdict.trial_dir,
        },
    }


def deserialize_trajectory(task: Any, doc: Mapping[str, Any]) -> Any:
    """Reconstruct an :class:`~yeto.rl.agentic.AgentTrajectory` from WAL ``trials.verdict_json``."""
    from yeto.rl.agentic import AgentTrajectory, Outcome, TrialVerdict

    v_doc = doc.get("verdict")
    verdict = None
    if isinstance(v_doc, Mapping):
        raw_rewards = v_doc.get("rewards")
        verdict = TrialVerdict(
            rewards=None if raw_rewards is None else {str(k): float(v) for k, v in raw_rewards.items()},
            exception_type=v_doc.get("exception_type"),
            exception_message=str(v_doc.get("exception_message") or ""),
            timings_s={str(k): float(v) for k, v in (v_doc.get("timings_s") or {}).items()},
            agent_metrics=dict(v_doc.get("agent_metrics") or {}),
            trial_dir=v_doc.get("trial_dir"),
        )
    raw_outcome = str(doc.get("outcome") or Outcome.OK.value)
    try:
        outcome = Outcome(raw_outcome)
    except ValueError:
        outcome = Outcome.ABORTED
    return AgentTrajectory(
        task=task,
        outcome=outcome,
        reward=float(doc.get("reward", 0.0)),
        reason=str(doc.get("reason") or ""),
        verdict=verdict,
        policy_version=doc.get("policy_version"),
        extra_metrics=dict(doc.get("extra_metrics") or {}),
    )


# -- recovery data structures -------------------------------------------------


@dataclass(frozen=True)
class Phase1Result:
    """Outcome of Phase 1 (WAL open, lock, metadata validation, and incarnation continuity)."""

    wal: SessionWAL
    host_meta: HostMeta
    continued_incarnation: bool
    wal_quarantined: bool = False
    quarantine_path: str | None = None
    started_mono: float = field(default_factory=time.monotonic)


@dataclass(frozen=True)
class RecoveredTrial:
    """One slot's latest trial classified during Phases 2-3 for Phase 4 restoration."""

    trial: TrialRow
    sessions: list[SessionSnapshot] = field(default_factory=list)
    state: str = "failed"  # "completed" | "reattach" | "failed"
    handle: SandboxHandle | None = None
    probe_result: ProbeResult | None = None
    failure_reason: str | None = None
    preserved_turns: int = 0


@dataclass(frozen=True)
class RecoveredGroup:
    """One active WAL group ready for Phase 4 injection into :class:`AgenticRound`."""

    group: GroupRow
    item: PromptItem
    trials_by_slot: dict[int, RecoveredTrial] = field(default_factory=dict)


@dataclass
class RecoveryPlan:
    """Complete output of Phases 1-3 handed to Phase 4 (:meth:`AgenticRound.recover_from_plan`)."""

    wal: SessionWAL
    host_meta: HostMeta
    continued_incarnation: bool
    wal_quarantined: bool = False
    quarantine_path: str | None = None
    expired_groups: int = 0
    deduped_groups: int = 0
    abandoned_groups: int = 0
    recovered_groups: list[RecoveredGroup] = field(default_factory=list)
    protected_sandbox_ids: frozenset[str] = frozenset()
    protected_compose_projects: frozenset[str] = frozenset()
    keep_positions: frozenset[int] = frozenset()
    reattached_trials: int = 0
    completed_trials: int = 0
    failed_trials: int = 0
    corrupted_trials: int = 0
    preserved_turns: int = 0
    swept_orphans: int = 0
    fenced_by: str | None = None
    reason: str = "clean"
    recovery_s: float = 0.0

    @property
    def max_recovered_rollout_id(self) -> int | None:
        if not self.recovered_groups:
            return None
        return max(int(g.group.rollout_id) for g in self.recovered_groups)

    def event_fields(self) -> dict[str, Any]:
        """Structured fields for the ``rl_session_host_recovered`` event tape record."""
        return {
            "epoch": int(self.host_meta.epoch),
            "incarnation": str(self.host_meta.incarnation),
            "continued_incarnation": bool(self.continued_incarnation),
            "reason": str(self.reason),
            "recovered_groups": len(self.recovered_groups),
            "reattached_trials": int(self.reattached_trials),
            "completed_trials": int(self.completed_trials),
            "failed_trials": int(self.failed_trials),
            "corrupted_trials": int(self.corrupted_trials),
            "deduped_groups": int(self.deduped_groups),
            "abandoned_groups": int(self.abandoned_groups),
            "expired_groups": int(self.expired_groups),
            "preserved_turns": int(self.preserved_turns),
            "protected_sandboxes": len(self.protected_sandbox_ids),
            "kept_positions": len(self.keep_positions),
            "swept_orphans": int(self.swept_orphans),
            "wal_quarantined": bool(self.wal_quarantined),
            "recovery_s": round(float(self.recovery_s), 3),
            **({"fenced_by": self.fenced_by} if self.fenced_by is not None else {}),
            **({"quarantine_path": self.quarantine_path} if self.quarantine_path is not None else {}),
        }


# -- Phase 1: WAL open, quarantine, validation & lease check ------------------


def _quarantine_corrupted_db(wal_dir: Path, *, clock: Callable[[], float] = time.time) -> str:
    """Move corrupted SQLite DB/WAL/SHM files into ``<wal_dir>/quarantine-<ts>/``."""
    ts = int(clock() * 1000)
    target = wal_dir / f"quarantine-{ts}"
    suffix_idx = 0
    while target.exists():
        suffix_idx += 1
        target = wal_dir / f"quarantine-{ts}-{suffix_idx}"
    target.mkdir(parents=True, exist_ok=True, mode=DIR_MODE)
    os.chmod(target, DIR_MODE)
    for ext in ("", "-wal", "-shm"):
        src = wal_dir / f"{DB_FILENAME}{ext}"
        if src.exists():
            shutil.move(str(src), str(target / src.name))
    return str(target)


def phase1_open_wal(
    durable: DurableConfig,
    *,
    run_prefix: str,
    sampler_id: str,
    incarnation: str,
    proxy_listen: str,
    path_secret_sha256: str | None = None,
    clock: Callable[[], float] = time.time,
) -> Phase1Result:
    """Phase 1: acquire exclusive WAL lock, validate identity, quarantine corrupted DB if needed."""
    started = time.monotonic()
    wal_dir = Path(durable.wal_dir).expanduser().resolve()
    quarantined = False
    quarantine_path: str | None = None

    def _open_and_init() -> tuple[SessionWAL, HostMeta, bool]:
        wal = SessionWAL(
            wal_dir,
            checkpoint_interval_s=durable.checkpoint_interval_s,
            clock=clock,
        )
        try:
            meta, continued = wal.init_or_resume_host(
                run_prefix=run_prefix,
                sampler_id=sampler_id,
                incarnation=incarnation,
                proxy_listen=proxy_listen,
                path_secret_sha256=path_secret_sha256,
                max_recovery_age_s=durable.max_recovery_age_s,
            )
            return wal, meta, continued
        except BaseException:
            wal.close()
            raise

    try:
        wal, meta, continued = _open_and_init()
    except (SessionWALLockError, SessionWALMismatchError):
        raise
    except (sqlite3.DatabaseError, SessionWALCorruptionError) as exc:
        logger.warning("corrupted session WAL at %s (%s); quarantining and starting fresh", wal_dir, exc)
        quarantine_path = _quarantine_corrupted_db(wal_dir, clock=clock)
        quarantined = True
        wal, meta, continued = _open_and_init()

    return Phase1Result(
        wal=wal,
        host_meta=meta,
        continued_incarnation=continued,
        wal_quarantined=quarantined,
        quarantine_path=quarantine_path,
        started_mono=started,
    )


def check_lease_continuity(
    member_store: Any,
    sampler_id: str,
    incarnation: str,
    *,
    buffer: Any = None,
    prompts: Any = None,
) -> str | None:
    """Verify no other incarnation took over ``sampler_id`` while this host was down.

    Returns the superseding incarnation name (or ``"retired"``) if fenced, else None.
    """
    owner = getattr(buffer, "owner", None)
    if owner is not None and getattr(owner, "incarnation", None) not in (None, incarnation):
        return str(owner.incarnation)
    if member_store is not None:
        from .incarnation_lease import read_lease

        prev = read_lease(member_store, sampler_id)
        if isinstance(prev, Mapping):
            holder = prev.get("incarnation")
            if holder is not None and str(holder) != str(incarnation):
                return str(holder)
    ledger = getattr(prompts, "ledger", None)
    is_retired = getattr(ledger, "is_retired", None)
    if callable(is_retired):
        try:
            if is_retired():
                return "retired"
        except Exception:  # noqa: BLE001 - unreadable store checked later by lease/dispenser
            pass
    return None


# -- provider probe / teardown / sweep dispatch -------------------------------


async def probe_sandbox_handle(
    handle: SandboxHandle,
    *,
    timeout_s: float = 30.0,
    probe_fn: Callable[[SandboxHandle, float], Awaitable[ProbeResult]] | None = None,
) -> ProbeResult:
    """Probe one :class:`SandboxHandle` with a hard ``timeout_s`` bound."""
    async def _dispatch() -> ProbeResult:
        if probe_fn is not None:
            return await probe_fn(handle, timeout_s)
        if handle.provider == "remote-docker":
            return await probe_docker_handle(handle, timeout_s=timeout_s)
        if handle.provider == "agentenv":
            from yeto.rl.harness.harbor.agentenv_env import AgentenvEnvironment

            return await AgentenvEnvironment.probe(handle, timeout_s=timeout_s)
        if handle.provider == "boat":
            from yeto.rl.harness.harbor.boat_env import BoatEnvironment

            return await BoatEnvironment.probe(handle, timeout_s=timeout_s)
        return ProbeResult(alive=False, reason="unsupported_provider", state="invalid", owner_matched=False)

    try:
        return await asyncio.wait_for(_dispatch(), timeout=float(timeout_s))
    except asyncio.TimeoutError:
        return ProbeResult(alive=False, reason="timeout", state="unknown", owner_matched=False)
    except Exception as exc:  # noqa: BLE001 - one probe failure never blocks other trials
        return ProbeResult(alive=False, reason="probe_error", state="unknown", owner_matched=False,
                           detail=f"{type(exc).__name__}: {exc}"[:300])


async def teardown_sandbox_handle(
    handle: SandboxHandle,
    *,
    teardown_fn: Callable[[SandboxHandle], Awaitable[None]] | None = None,
) -> None:
    """Idempotently tear down a sandbox handle; errors are logged and suppressed."""
    try:
        if teardown_fn is not None:
            await teardown_fn(handle)
            return
        if handle.provider == "remote-docker":
            await teardown_docker_handle(handle)
            return
        if handle.provider == "agentenv":
            from yeto.rl.harness.harbor.agentenv_env import AgentenvEnvironment

            await AgentenvEnvironment.teardown_handle(handle)
            return
        if handle.provider == "boat":
            from yeto.rl.harness.harbor.boat_env import BoatEnvironment

            await BoatEnvironment.teardown_handle(handle)
    except Exception as exc:  # noqa: BLE001 - best-effort cleanup
        logger.warning("durable recovery teardown of %s:%s failed: %r", handle.provider, handle.sandbox_id, exc)


def _call_prompts_recover(
    prompts: Any,
    entries: Sequence[Any],
    *,
    keep_positions: Collection[int] = (),
    sweep_orphans: bool = False,
) -> dict[str, Any]:
    recover = getattr(prompts, "recover", None)
    if not callable(recover):
        return {}
    kwargs: dict[str, Any] = {}
    try:
        params = inspect.signature(recover).parameters
        has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        params, has_var_kw = {}, True
    if keep_positions and (has_var_kw or "keep_positions" in params):
        kwargs["keep_positions"] = keep_positions
    if has_var_kw or "sweep_orphans" in params:
        kwargs["sweep_orphans"] = sweep_orphans
    return dict(recover(entries, **kwargs) or {})


def _default_protected_sweep(
    spec: Mapping[str, Any],
    env: Mapping[str, str],
    prompts: Any,
    emit: Callable[..., None],
    *,
    exclude_ids: frozenset[str],
    exclude_projects: frozenset[str],
) -> int:
    """Sweep stale orphan sandboxes across providers while skipping protected live IDs."""
    swept = 0
    # 1. remote-docker via prompts.gate (if present) or sweep_gate
    gate = getattr(prompts, "gate", None)
    if gate is None and isinstance(spec.get("agentic"), Mapping) and spec["agentic"].get("envs"):
        try:
            from yeto.sandbox.gate import gate_from_spec

            gate = gate_from_spec(spec, None, environ=env)
        except Exception as exc:  # noqa: BLE001
            logger.warning("durable recovery: could not open sweep gate: %r", exc)
            gate = None
    gate_sweep = getattr(gate, "sweep_stale", None)
    if callable(gate_sweep):
        try:
            n = int(gate_sweep(exclude_ids=exclude_ids, exclude_projects=exclude_projects) or 0)
            if n:
                swept += n
                emit("rl_sandbox_orphans_removed", removed=n)
        except TypeError:
            if not exclude_ids and not exclude_projects:
                n = int(gate_sweep() or 0)
                if n:
                    swept += n
                    emit("rl_sandbox_orphans_removed", removed=n)
        except Exception as exc:  # noqa: BLE001
            logger.warning("durable recovery: docker stale sweep failed: %r", exc)

    # 2. agentenv
    from .engine_sampler_entry import sweep_agentenv_orphans

    removed_ae = sweep_agentenv_orphans(spec, env, emit, exclude_ids=exclude_ids)
    swept += len(removed_ae)

    # 3. boat
    agentic = spec.get("agentic") if isinstance(spec.get("agentic"), Mapping) else {}
    defaults = agentic.get("task_defaults") if isinstance(agentic.get("task_defaults"), Mapping) else {}
    provider = str(env.get("HARBOR_ENV_TYPE") or defaults.get("provider") or "").strip().lower()
    if provider == "boat" and env.get("YETO_BOAT_RUN_ID"):
        try:
            from yeto.rl.harness.harbor.boat_labels import sweep_stale_incarnations

            removed_boat = sweep_stale_incarnations(env, exclude_ids=exclude_ids)
            if removed_boat:
                swept += len(removed_boat)
                emit("rl_sandbox_orphans_removed", provider="boat", removed=len(removed_boat))
        except Exception as exc:  # noqa: BLE001
            logger.warning("durable recovery: boat stale sweep failed: %r", exc)
    return swept


def _parse_handle(raw: Mapping[str, Any] | None) -> SandboxHandle | None:
    if not isinstance(raw, Mapping):
        return None
    try:
        return SandboxHandle.from_dict(raw)
    except (TypeError, ValueError):
        return None


def _collect_group_handles(wal: SessionWAL, group_key: str) -> list[SandboxHandle]:
    handles: list[SandboxHandle] = []
    for tr in wal.list_trials(group_key):
        h = _parse_handle(tr.sandbox_handle)
        if h is not None:
            handles.append(h)
    return handles


def _effective_run_label(spec: Mapping[str, Any], env: Mapping[str, str], run_label: str | None) -> str:
    if run_label is not None:
        return str(run_label)
    for key in ("YETO_SANDBOX_RUN_LABEL", "YETO_NC_RUN_PREFIX", "YETO_BOAT_RUN_ID"):
        val = str(env.get(key) or "").strip()
        if val:
            return val
    return str(spec.get("run_prefix") or "").strip()


# -- Phases 2 & 3: reconcile buffer/dispenser, probe sandboxes, protected sweep


async def reconcile_and_probe_async(
    phase1: Phase1Result,
    *,
    spec: Mapping[str, Any],
    env: Mapping[str, str],
    durable: DurableConfig,
    sampler_id: str,
    buffer_entries: Sequence[Any],
    prompts: Any,
    emit: Callable[..., None],
    fenced_by: str | None = None,
    probe_fn: Callable[[SandboxHandle, float], Awaitable[ProbeResult]] | None = None,
    teardown_fn: Callable[[SandboxHandle], Awaitable[None]] | None = None,
    sweep_fn: Callable[[frozenset[str], frozenset[str]], int] | None = None,
    run_label: str | None = None,
) -> RecoveryPlan:
    """Execute Phases 2 and 3 of crash recovery and return a :class:`RecoveryPlan`."""
    wal = phase1.wal
    meta = phase1.host_meta
    plan = RecoveryPlan(
        wal=wal,
        host_meta=meta,
        continued_incarnation=phase1.continued_incarnation,
        wal_quarantined=phase1.wal_quarantined,
        quarantine_path=phase1.quarantine_path,
        fenced_by=fenced_by,
    )
    if phase1.wal_quarantined:
        emit(WAL_QUARANTINED_EVENT, wal_dir=str(wal.wal_dir), quarantine_path=phase1.quarantine_path)

    active_groups = wal.list_groups(statuses=ACTIVE_GROUP_STATUSES)
    teardown_handles: list[SandboxHandle] = []

    def _run_sweep(excl_ids: frozenset[str], excl_projects: frozenset[str]) -> int:
        if sweep_fn is not None:
            return int(sweep_fn(excl_ids, excl_projects) or 0)
        return _default_protected_sweep(
            spec, env, prompts, emit, exclude_ids=excl_ids, exclude_projects=excl_projects)

    # Case 1: fenced by another owner OR recovery window exceeded -> abandon all stale WAL groups.
    if fenced_by is not None or (not phase1.continued_incarnation and active_groups):
        for g in active_groups:
            teardown_handles.extend(_collect_group_handles(wal, g.group_key))
            wal.settle_group(g.group_key, status=GROUP_ABANDONED, purge_blobs=True)
        if teardown_handles:
            await asyncio.gather(*(teardown_sandbox_handle(h, teardown_fn=teardown_fn) for h in teardown_handles))
        plan.expired_groups = len(active_groups) if fenced_by is None else 0
        plan.abandoned_groups = len(active_groups) if fenced_by is not None else 0
        plan.reason = "fenced" if fenced_by is not None else "max_recovery_age_exceeded"
        if fenced_by is None:
            _call_prompts_recover(prompts, buffer_entries, keep_positions=(), sweep_orphans=False)
            plan.swept_orphans = _run_sweep(frozenset(), frozenset())
        plan.recovery_s = time.monotonic() - phase1.started_mono
        return plan

    # Case 2: clean / fresh boot with no active groups in WAL.
    if not active_groups:
        _call_prompts_recover(prompts, buffer_entries, keep_positions=(), sweep_orphans=False)
        plan.swept_orphans = _run_sweep(frozenset(), frozenset())
        plan.reason = "wal_quarantined" if phase1.wal_quarantined else ("fresh" if meta.epoch == 1 else "clean")
        plan.recovery_s = time.monotonic() - phase1.started_mono
        return plan

    # Stage 2a: Buffer deduplication (groups written to buffer before crash, prior to WAL settle).
    written_sample_ids: set[str] = set()
    written_positions: set[int] = set()
    for entry in buffer_entries:
        sid = getattr(entry, "sample_id", None)
        if sid is not None:
            written_sample_ids.add(str(sid))
        sround = getattr(entry, "sampler_round", None)
        if isinstance(sround, Mapping) and sround.get("sampler") == sampler_id and sround.get("dispense_position") is not None:
            written_positions.add(int(sround["dispense_position"]))

    post_dedup: list[GroupRow] = []
    for g in active_groups:
        prompt_id = str(g.item.get("prompt_id") or "")
        expected_sample_id = f"{sampler_id}-{meta.incarnation}-r{g.rollout_id}-{prompt_id}"
        in_buffer = expected_sample_id in written_sample_ids or (
            g.dispense_position is not None and int(g.dispense_position) in written_positions
        )
        if in_buffer:
            teardown_handles.extend(_collect_group_handles(wal, g.group_key))
            wal.settle_group(g.group_key, status=GROUP_SETTLED, purge_blobs=True)
            plan.deduped_groups += 1
        else:
            post_dedup.append(g)

    # Stage 2b: Dispenser reconciliation with keep_positions (no orphan sweep yet!).
    candidate_positions = frozenset(
        int(g.dispense_position) for g in post_dedup if g.dispense_position is not None
    )
    _call_prompts_recover(prompts, buffer_entries, keep_positions=candidate_positions, sweep_orphans=False)

    still_holds_fn = getattr(prompts, "still_holds", None)
    kept_groups: list[GroupRow] = []
    kept_positions: set[int] = set()
    for g in post_dedup:
        if g.dispense_position is not None and callable(still_holds_fn):
            if not bool(still_holds_fn(int(g.dispense_position))):
                teardown_handles.extend(_collect_group_handles(wal, g.group_key))
                wal.settle_group(g.group_key, status=GROUP_ABANDONED, purge_blobs=True)
                plan.abandoned_groups += 1
                continue
            kept_positions.add(int(g.dispense_position))
        kept_groups.append(g)
    plan.keep_positions = frozenset(kept_positions)

    # Stage 3a: Load trial snapshots (isolating per-trial sidecar corruption) & collect live handles.
    eff_run = _effective_run_label(spec, env, run_label)
    # Map (group_key, slot_index) -> trial info for concurrent probing
    probe_targets: list[tuple[str, int, TrialRow, list[SessionSnapshot], SandboxHandle, int]] = []
    group_trials: dict[str, dict[int, RecoveredTrial]] = {}
    group_items: dict[str, PromptItem] = {}

    for g in kept_groups:
        group_items[g.group_key] = deserialize_prompt_item(g.item)
        slots_map: dict[int, RecoveredTrial] = {}
        group_trials[g.group_key] = slots_map
        raw_trials = wal.list_trials(g.group_key)
        latest_by_slot: dict[int, TrialRow] = {}
        for tr in raw_trials:
            prev = latest_by_slot.get(tr.slot_index)
            if prev is None or tr.attempt >= prev.attempt:
                latest_by_slot[tr.slot_index] = tr

        for slot_idx, tr in sorted(latest_by_slot.items()):
            try:
                snap = wal.load_trial(tr.trajectory_id, load_arrays=True)
            except SessionWALCorruptionError as exc:
                logger.warning("durable recovery: trial %s sidecar corrupted (%s); marking failed", tr.trajectory_id, exc)
                wal.update_trial(tr.trajectory_id, status=TRIAL_FAILED)
                handle = _parse_handle(tr.sandbox_handle)
                if handle is not None:
                    teardown_handles.append(handle)
                slots_map[slot_idx] = RecoveredTrial(
                    trial=tr, sessions=[], state="failed", handle=handle, failure_reason=LOST_WAL_CORRUPTED)
                plan.corrupted_trials += 1
                plan.failed_trials += 1
                continue

            sessions = [] if snap is None else list(snap.sessions)
            n_turns = sum(len(turns) for s in sessions for turns in s.turns_by_segment.values())
            if tr.status == TRIAL_COMPLETED and tr.verdict is not None:
                slots_map[slot_idx] = RecoveredTrial(
                    trial=tr, sessions=sessions, state="completed", preserved_turns=n_turns)
                plan.completed_trials += 1
                plan.preserved_turns += n_turns
            elif tr.status in (TRIAL_OPENING, TRIAL_RUNNING):
                handle = _parse_handle(tr.sandbox_handle)
                if handle is not None:
                    probe_targets.append((g.group_key, slot_idx, tr, sessions, handle, n_turns))
                else:
                    wal.update_trial(tr.trajectory_id, status=TRIAL_FAILED)
                    slots_map[slot_idx] = RecoveredTrial(
                        trial=tr, sessions=[], state="failed",
                        failure_reason=f"{LOST_HOST_CRASH_SANDBOX_LOST}:no_handle")
                    plan.failed_trials += 1
            else:
                handle = _parse_handle(tr.sandbox_handle)
                if handle is not None:
                    teardown_handles.append(handle)
                slots_map[slot_idx] = RecoveredTrial(
                    trial=tr, sessions=[], state="failed", handle=handle,
                    failure_reason=LOST_HOST_CRASH_SANDBOX_LOST)
                plan.failed_trials += 1

    protected_ids: set[str] = set()
    protected_projects: set[str] = set()
    if probe_targets:
        probe_results = await asyncio.gather(
            *(probe_sandbox_handle(item[4], timeout_s=durable.reattach_timeout_s, probe_fn=probe_fn)
              for item in probe_targets)
        )
        for (g_key, slot_idx, tr, sessions, handle, n_turns), res in zip(probe_targets, probe_results):
            run_ok = (not eff_run or not handle.run_label or handle.run_label == eff_run)
            shard_ok = (not handle.shard or handle.shard == sampler_id)
            owner_ok = bool(res.owner_matched) and run_ok and shard_ok
            if res.alive and owner_ok:
                protected_ids.add(handle.sandbox_id)
                if handle.compose_project:
                    protected_projects.add(handle.compose_project)
                group_trials[g_key][slot_idx] = RecoveredTrial(
                    trial=tr,
                    sessions=sessions,
                    state="reattach",
                    handle=handle,
                    probe_result=res,
                    preserved_turns=n_turns,
                )
                plan.reattached_trials += 1
                plan.preserved_turns += n_turns
            else:
                reason_tag = res.reason or ("owner_mismatch" if not owner_ok else "dead")
                wal.update_trial(tr.trajectory_id, status=TRIAL_FAILED)
                if owner_ok and reason_tag != "owner_mismatch":
                    teardown_handles.append(handle)
                group_trials[g_key][slot_idx] = RecoveredTrial(
                    trial=tr,
                    sessions=[],
                    state="failed",
                    handle=handle,
                    probe_result=res,
                    failure_reason=f"{LOST_HOST_CRASH_SANDBOX_LOST}:{reason_tag}",
                )
                plan.failed_trials += 1

    # Stage 3b: Idempotently tear down lost/deduped/abandoned sandboxes, then protected sweep.
    if teardown_handles:
        await asyncio.gather(*(teardown_sandbox_handle(h, teardown_fn=teardown_fn) for h in teardown_handles))

    plan.protected_sandbox_ids = frozenset(protected_ids)
    plan.protected_compose_projects = frozenset(protected_projects)
    plan.swept_orphans = _run_sweep(plan.protected_sandbox_ids, plan.protected_compose_projects)

    for g in kept_groups:
        plan.recovered_groups.append(
            RecoveredGroup(
                group=g,
                item=group_items[g.group_key],
                trials_by_slot=group_trials[g.group_key],
            )
        )
    plan.reason = "recovered" if plan.recovered_groups else ("deduped" if plan.deduped_groups else "abandoned")
    plan.recovery_s = time.monotonic() - phase1.started_mono
    return plan


def reconcile_and_probe(
    phase1: Phase1Result,
    *,
    spec: Mapping[str, Any],
    env: Mapping[str, str],
    durable: DurableConfig,
    sampler_id: str,
    buffer_entries: Sequence[Any],
    prompts: Any,
    emit: Callable[..., None],
    fenced_by: str | None = None,
    probe_fn: Callable[[SandboxHandle, float], Awaitable[ProbeResult]] | None = None,
    teardown_fn: Callable[[SandboxHandle], Awaitable[None]] | None = None,
    sweep_fn: Callable[[frozenset[str], frozenset[str]], int] | None = None,
    run_label: str | None = None,
) -> RecoveryPlan:
    """Synchronous entry point for Phases 2 and 3 (used by ``engine_sampler_entry``)."""
    return asyncio.run(
        reconcile_and_probe_async(
            phase1,
            spec=spec,
            env=env,
            durable=durable,
            sampler_id=sampler_id,
            buffer_entries=buffer_entries,
            prompts=prompts,
            emit=emit,
            fenced_by=fenced_by,
            probe_fn=probe_fn,
            teardown_fn=teardown_fn,
            sweep_fn=sweep_fn,
            run_label=run_label,
        )
    )
