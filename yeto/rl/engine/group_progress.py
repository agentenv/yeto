"""Thread-safe prompt-group progress table and group-blocking fast lane.

Tracks active prompt groups in an agentic sampler so trailing trials blocking
a nearly finished or aging group can be prioritized across three cooperating
scheduling points (all opt-in, disabled by default):

1. ``AgenticRound._fill``: launches remaining unstarted and infrastructure-retry
   slots of fast-lane groups ahead of ordinary queued groups;
2. ``RecordingBackend`` -> ``EnginePool``: wakes fast-lane waiters ahead of
   ordinary waiters when engines recover and optionally keeps low-concurrency
   routing headroom (``reserve_slots``) without breaking per-trajectory prefix
   cache affinity or inflating ``engine_migrations``;
3. ``VllmServerEngine``: when ``pass_vllm_priority`` is explicitly enabled,
   forwards an integer ``priority`` field on ``POST /v1/completions`` (lower
   value = higher priority in vLLM ``--scheduling-policy priority``).

Two starvation guards bound fast-lane promotion:

* concurrency share cap: ``active_fast_trials <= max(1, int(max_in_flight * max_share))``;
  candidates beyond the cap queue by urgency ``(-version_lag, remaining_trials, started_at)``;
* per-group boost duration cap: a group's cumulative time in ``fast_lane_active``
  never exceeds ``max_boost_s``; once exceeded it is permanently demoted to
  normal priority and its quota immediately flows to waiting candidates.

Memory stays bounded: callers remove every group on settlement or drop
(:meth:`GroupProgressTable.remove_group`) and clear on shutdown
(:meth:`GroupProgressTable.clear`).
"""

from __future__ import annotations

import dataclasses
import math
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

DEFAULT_REMAINING_TRIALS_THRESHOLD = 2
DEFAULT_MAX_SHARE = 0.25
DEFAULT_MAX_BOOST_S = 300.0
DEFAULT_PRIORITY_VALUE = -1
DEFAULT_RESERVE_SLOTS = 0
DEFAULT_MAX_GROUPS = 4096

FAST_LANE_KEYS = frozenset({
    "enabled",
    "remaining_trials_threshold",
    "version_lag_threshold",
    "age_s_threshold",
    "max_share",
    "max_boost_s",
    "priority_value",
    "pass_vllm_priority",
    "reserve_slots",
})


@dataclass(frozen=True)
class FastLaneConfig:
    """Configuration for group-blocking fast-lane scheduling (disabled by default)."""

    enabled: bool = False
    remaining_trials_threshold: int = DEFAULT_REMAINING_TRIALS_THRESHOLD
    version_lag_threshold: int | None = None
    age_s_threshold: float | None = None
    max_share: float = DEFAULT_MAX_SHARE
    max_boost_s: float = DEFAULT_MAX_BOOST_S
    priority_value: int = DEFAULT_PRIORITY_VALUE
    pass_vllm_priority: bool = False
    reserve_slots: int = DEFAULT_RESERVE_SLOTS

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError(f"fast_lane.enabled must be a boolean, got {self.enabled!r}")
        if not isinstance(self.pass_vllm_priority, bool):
            raise ValueError(f"fast_lane.pass_vllm_priority must be a boolean, got {self.pass_vllm_priority!r}")
        if (isinstance(self.remaining_trials_threshold, bool)
                or not isinstance(self.remaining_trials_threshold, int)
                or self.remaining_trials_threshold < 0):
            raise ValueError(
                "fast_lane.remaining_trials_threshold must be an integer >= 0, "
                f"got {self.remaining_trials_threshold!r}")
        if self.version_lag_threshold is not None and (
                isinstance(self.version_lag_threshold, bool)
                or not isinstance(self.version_lag_threshold, int)
                or self.version_lag_threshold < 1):
            raise ValueError(
                "fast_lane.version_lag_threshold must be an integer >= 1 or null, "
                f"got {self.version_lag_threshold!r}")
        if self.age_s_threshold is not None:
            if (isinstance(self.age_s_threshold, bool)
                    or not isinstance(self.age_s_threshold, (int, float))
                    or not math.isfinite(float(self.age_s_threshold))
                    or float(self.age_s_threshold) <= 0.0):
                raise ValueError(
                    "fast_lane.age_s_threshold must be a finite number > 0 or null, "
                    f"got {self.age_s_threshold!r}")
        if (isinstance(self.max_share, bool)
                or not isinstance(self.max_share, (int, float))
                or not math.isfinite(float(self.max_share))
                or not 0.0 < float(self.max_share) <= 1.0):
            raise ValueError(f"fast_lane.max_share must be a finite number in (0, 1], got {self.max_share!r}")
        if (isinstance(self.max_boost_s, bool)
                or not isinstance(self.max_boost_s, (int, float))
                or not math.isfinite(float(self.max_boost_s))
                or float(self.max_boost_s) <= 0.0):
            raise ValueError(f"fast_lane.max_boost_s must be a finite number > 0, got {self.max_boost_s!r}")
        if isinstance(self.priority_value, bool) or not isinstance(self.priority_value, int):
            raise ValueError(f"fast_lane.priority_value must be an integer, got {self.priority_value!r}")
        if (isinstance(self.reserve_slots, bool)
                or not isinstance(self.reserve_slots, int)
                or self.reserve_slots < 0):
            raise ValueError(f"fast_lane.reserve_slots must be an integer >= 0, got {self.reserve_slots!r}")

    def fast_lane_cap(self, max_in_flight: int) -> int:
        """Maximum concurrent fast-lane trials allowed under ``max_in_flight``."""
        return max(1, int(max(1, int(max_in_flight)) * float(self.max_share)))


def parse_fast_lane_config(raw: Any, *, where: str = "fast_lane") -> FastLaneConfig:
    """Parse ``raw`` (``null``, ``bool``, or mapping) into :class:`FastLaneConfig`.

    Raises :class:`ValueError` on unknown keys or invalid values, even when
    ``enabled`` is ``false`` so spec typos fail statically before launch.
    """
    if raw is None or raw is False:
        return FastLaneConfig(enabled=False)
    if raw is True:
        return FastLaneConfig(enabled=True)
    if not isinstance(raw, Mapping):
        raise ValueError(f"{where} must be an object, boolean, or null, got {raw!r}")
    extra = sorted(set(raw) - FAST_LANE_KEYS)
    if extra:
        raise ValueError(f"{where}: unknown keys {extra} (known: {sorted(FAST_LANE_KEYS)})")
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError(f"{where}.enabled must be a boolean, got {enabled!r}")
    age = raw.get("age_s_threshold")
    return FastLaneConfig(
        enabled=enabled,
        remaining_trials_threshold=raw.get("remaining_trials_threshold", DEFAULT_REMAINING_TRIALS_THRESHOLD),
        version_lag_threshold=raw.get("version_lag_threshold"),
        age_s_threshold=None if age is None else (age if isinstance(age, bool) else float(age)),
        max_share=raw.get("max_share", DEFAULT_MAX_SHARE)
        if isinstance(raw.get("max_share", DEFAULT_MAX_SHARE), bool)
        else float(raw.get("max_share", DEFAULT_MAX_SHARE)),
        max_boost_s=raw.get("max_boost_s", DEFAULT_MAX_BOOST_S)
        if isinstance(raw.get("max_boost_s", DEFAULT_MAX_BOOST_S), bool)
        else float(raw.get("max_boost_s", DEFAULT_MAX_BOOST_S)),
        priority_value=raw.get("priority_value", DEFAULT_PRIORITY_VALUE),
        pass_vllm_priority=raw.get("pass_vllm_priority", False),
        reserve_slots=raw.get("reserve_slots", DEFAULT_RESERVE_SLOTS),
    )


@dataclass(frozen=True)
class CallHint:
    """Per-call scheduling hint returned by :meth:`GroupProgressTable.call_hint`."""

    fast_lane: bool = False
    priority: int | None = None


NORMAL_HINT = CallHint(fast_lane=False, priority=None)


@dataclass
class GroupProgress:
    """Real-time progress and fast-lane state of one active prompt group."""

    group_key: str
    rollout_id: int
    total_trials: int
    started_trials: int = 0
    done_trials: int = 0
    running_trials: int = 0
    started_at: float | None = None
    oldest_version: int | None = None
    primary_engine_id: str | None = None
    fast_lane_active: bool = False
    promoted_at: float | None = None
    boost_elapsed_s: float = 0.0
    demoted: bool = False
    ever_promoted: bool = False
    fast_lane_calls: int = 0

    @property
    def remaining_trials(self) -> int:
        return max(0, self.total_trials - self.done_trials)

    def version_lag(self, pool_version: int | None) -> int:
        if pool_version is None or self.oldest_version is None:
            return 0
        return max(0, int(pool_version) - int(self.oldest_version))

    def age_s(self, now: float) -> float:
        if self.started_at is None:
            return 0.0
        return max(0.0, float(now) - self.started_at)

    def boost_s(self, now: float) -> float:
        total = self.boost_elapsed_s
        if self.fast_lane_active and self.promoted_at is not None:
            total += max(0.0, float(now) - self.promoted_at)
        return total


class GroupProgressTable:
    """Bounded, thread-safe table of active prompt-group progress and fast-lane state.

    Protected by one :class:`threading.Lock`. Never calls external engine or I/O
    callbacks while holding the lock: callers supply ``pool_version`` directly.
    """

    def __init__(
        self,
        config: FastLaneConfig,
        *,
        max_in_flight: int,
        clock: Callable[[], float] = time.monotonic,
        max_groups: int = DEFAULT_MAX_GROUPS,
    ) -> None:
        if isinstance(max_in_flight, bool) or int(max_in_flight) < 1:
            raise ValueError(f"max_in_flight must be >= 1, got {max_in_flight!r}")
        if isinstance(max_groups, bool) or int(max_groups) < 1:
            raise ValueError(f"max_groups must be >= 1, got {max_groups!r}")
        self.config = config
        self._max_in_flight = int(max_in_flight)
        self._clock = clock
        self._max_groups = int(max_groups)
        self._lock = threading.Lock()
        self._groups: dict[str, GroupProgress] = {}
        self._promotions_total = 0
        self._demotions_total = 0
        self._fast_lane_calls_total = 0
        self._normal_calls_total = 0

    @property
    def max_in_flight(self) -> int:
        with self._lock:
            return self._max_in_flight

    def set_max_in_flight(self, max_in_flight: int, *, now: float | None = None,
                          pool_version: int | None = None) -> None:
        """Update the concurrency ceiling (e.g. when warm-up completes) and reconcile."""
        if isinstance(max_in_flight, bool) or int(max_in_flight) < 1:
            raise ValueError(f"max_in_flight must be >= 1, got {max_in_flight!r}")
        with self._lock:
            self._max_in_flight = int(max_in_flight)
            self._reconcile_locked(self._now(now), pool_version)

    def _now(self, now: float | None) -> float:
        return float(self._clock() if now is None else now)

    def _is_candidate_locked(self, group: GroupProgress, now: float, pool_version: int | None) -> bool:
        if group.demoted or group.remaining_trials <= 0 or group.started_trials <= 0:
            return False
        cfg = self.config
        if group.done_trials >= 1 and group.remaining_trials <= cfg.remaining_trials_threshold:
            return True
        if cfg.version_lag_threshold is not None and group.version_lag(pool_version) >= cfg.version_lag_threshold:
            return True
        if cfg.age_s_threshold is not None and group.age_s(now) >= cfg.age_s_threshold:
            return True
        return False

    def _urgency_key(self, group: GroupProgress, pool_version: int | None) -> tuple[int, int, float, str]:
        started = float("inf") if group.started_at is None else group.started_at
        return (-group.version_lag(pool_version), group.remaining_trials, started, group.group_key)

    def _deactivate_locked(self, group: GroupProgress, now: float) -> None:
        if group.fast_lane_active:
            if group.promoted_at is not None:
                group.boost_elapsed_s += max(0.0, now - group.promoted_at)
            group.fast_lane_active = False
            group.promoted_at = None

    def _reconcile_locked(self, now: float, pool_version: int | None) -> list[str]:
        """Under ``self._lock``: expire timed-out boosts and assign fast-lane quota.

        Returns the active ``group_key``s ordered from highest to lowest urgency.
        """
        if not self.config.enabled:
            for group in self._groups.values():
                self._deactivate_locked(group, now)
            return []

        # Pass 1: finalize finished groups and demote any group that hit max_boost_s.
        max_boost = float(self.config.max_boost_s)
        for group in self._groups.values():
            if group.remaining_trials <= 0:
                self._deactivate_locked(group, now)
                continue
            if group.fast_lane_active and group.boost_s(now) >= max_boost:
                self._deactivate_locked(group, now)
                group.demoted = True
                self._demotions_total += 1

        # Pass 2: rank eligible candidates by (-version_lag, remaining_trials, started_at).
        candidates = [g for g in self._groups.values() if self._is_candidate_locked(g, now, pool_version)]
        candidates.sort(key=lambda g: self._urgency_key(g, pool_version))

        # Pass 3: admit candidates within bounded concurrency share cap.
        cap = self.config.fast_lane_cap(self._max_in_flight)
        used = 0
        chosen: list[GroupProgress] = []
        chosen_keys: set[str] = set()
        for group in candidates:
            cost = group.remaining_trials
            if used + cost <= cap:
                used += cost
                chosen.append(group)
                chosen_keys.add(group.group_key)

        # Deactivate groups that fell out of the chosen set (preserving cumulative boost time).
        for group in self._groups.values():
            if group.fast_lane_active and group.group_key not in chosen_keys:
                self._deactivate_locked(group, now)

        # Activate newly admitted groups.
        for group in chosen:
            if not group.fast_lane_active:
                group.fast_lane_active = True
                group.promoted_at = now
                if not group.ever_promoted:
                    group.ever_promoted = True
                    self._promotions_total += 1

        return [group.group_key for group in chosen]

    # ------------------------------------------------------------------ mutations
    def register_group(
        self,
        group_key: str,
        *,
        rollout_id: int,
        total_trials: int,
        started_at: float | None = None,
        primary_engine_id: str | None = None,
    ) -> GroupProgress:
        """Register an active prompt group (bounded by ``max_groups``)."""
        key = str(group_key)
        total = max(1, int(total_trials))
        with self._lock:
            entry = GroupProgress(
                group_key=key,
                rollout_id=int(rollout_id),
                total_trials=total,
                started_at=None if started_at is None else float(started_at),
                primary_engine_id=primary_engine_id,
            )
            self._groups[key] = entry
            # Defensive safety cap in case a caller ever drops a group without removing it.
            while len(self._groups) > self._max_groups:
                oldest_key = next(iter(self._groups))
                if oldest_key == key:
                    break
                self._groups.pop(oldest_key, None)
            return dataclasses.replace(entry)

    def on_trial_start(
        self,
        group_key: str,
        *,
        version: int | None = None,
        is_retry: bool = False,
        now: float | None = None,
        pool_version: int | None = None,
    ) -> GroupProgress | None:
        """Record a trial starting (or restarting from a retry slot) for ``group_key``."""
        key = str(group_key)
        ts = self._now(now)
        with self._lock:
            group = self._groups.get(key)
            if group is None:
                return None
            if not is_retry:
                group.started_trials = min(group.total_trials, group.started_trials + 1)
            group.running_trials += 1
            if group.started_at is None:
                group.started_at = ts
            if version is not None:
                v = int(version)
                group.oldest_version = v if group.oldest_version is None else min(group.oldest_version, v)
            effective_pool_v = version if pool_version is None else pool_version
            self._reconcile_locked(ts, effective_pool_v)
            return dataclasses.replace(group)

    def on_trial_retry(
        self,
        group_key: str,
        *,
        now: float | None = None,
        pool_version: int | None = None,
    ) -> GroupProgress | None:
        """Record a running trial failing on infra and re-entering the retry queue."""
        key = str(group_key)
        ts = self._now(now)
        with self._lock:
            group = self._groups.get(key)
            if group is None:
                return None
            group.running_trials = max(0, group.running_trials - 1)
            self._reconcile_locked(ts, pool_version)
            return dataclasses.replace(group)

    def on_trial_done(
        self,
        group_key: str,
        *,
        count: int = 1,
        was_running: bool = True,
        now: float | None = None,
        pool_version: int | None = None,
    ) -> GroupProgress | None:
        """Record ``count`` trials ending (completed, lost, or abandoned)."""
        key = str(group_key)
        n = max(0, int(count))
        ts = self._now(now)
        with self._lock:
            group = self._groups.get(key)
            if group is None:
                return None
            group.done_trials = min(group.total_trials, group.done_trials + n)
            if was_running:
                group.running_trials = max(0, group.running_trials - n)
            self._reconcile_locked(ts, pool_version)
            return dataclasses.replace(group)

    def update_version(
        self,
        group_key: str,
        version: int | None,
        *,
        now: float | None = None,
        pool_version: int | None = None,
    ) -> None:
        """Observe an engine policy version used by a turn of ``group_key``."""
        if version is None:
            return
        key = str(group_key)
        ts = self._now(now)
        v = int(version)
        with self._lock:
            group = self._groups.get(key)
            if group is None:
                return
            group.oldest_version = v if group.oldest_version is None else min(group.oldest_version, v)
            self._reconcile_locked(ts, pool_version)

    def set_primary_engine(self, group_key: str, engine_id: str | None) -> None:
        """Record the prompt group's primary engine identifier."""
        if engine_id is None:
            return
        key = str(group_key)
        with self._lock:
            group = self._groups.get(key)
            if group is not None and group.primary_engine_id is None:
                group.primary_engine_id = str(engine_id)

    def remove_group(
        self,
        group_key: str,
        *,
        now: float | None = None,
        pool_version: int | None = None,
    ) -> GroupProgress | None:
        """Remove a settled or dropped group and immediately reassign freed quota."""
        key = str(group_key)
        ts = self._now(now)
        with self._lock:
            group = self._groups.pop(key, None)
            if group is not None:
                self._deactivate_locked(group, ts)
            self._reconcile_locked(ts, pool_version)
            return None if group is None else dataclasses.replace(group)

    def clear(self) -> None:
        """Drop all tracked groups (e.g. on sampler shutdown)."""
        with self._lock:
            self._groups.clear()

    # ------------------------------------------------------------------ queries
    def refresh(self, *, now: float | None = None, pool_version: int | None = None) -> list[str]:
        """Reconcile boost expirations and quota assignments; return active group keys."""
        ts = self._now(now)
        with self._lock:
            return self._reconcile_locked(ts, pool_version)

    def active_group_keys(self, *, now: float | None = None, pool_version: int | None = None) -> list[str]:
        """Currently active fast-lane group keys ordered from most to least urgent."""
        return self.refresh(now=now, pool_version=pool_version)

    def is_fast_lane(self, group_key: str, *, now: float | None = None,
                     pool_version: int | None = None) -> bool:
        """Whether ``group_key`` currently holds an active fast-lane slot."""
        key = str(group_key)
        ts = self._now(now)
        with self._lock:
            self._reconcile_locked(ts, pool_version)
            group = self._groups.get(key)
            return bool(group is not None and group.fast_lane_active)

    def call_hint(
        self,
        group_key: str | None,
        *,
        now: float | None = None,
        pool_version: int | None = None,
        record: bool = True,
    ) -> CallHint:
        """Return :class:`CallHint` (``fast_lane`` and optional vLLM ``priority``) for one call."""
        if not self.config.enabled or not group_key:
            return NORMAL_HINT
        key = str(group_key)
        ts = self._now(now)
        with self._lock:
            self._reconcile_locked(ts, pool_version)
            group = self._groups.get(key)
            if group is not None and group.fast_lane_active:
                if record:
                    group.fast_lane_calls += 1
                    self._fast_lane_calls_total += 1
                priority = int(self.config.priority_value) if self.config.pass_vllm_priority else None
                return CallHint(fast_lane=True, priority=priority)
            if record:
                self._normal_calls_total += 1
            priority = 0 if self.config.pass_vllm_priority else None
            return CallHint(fast_lane=False, priority=priority)

    def group(self, group_key: str) -> GroupProgress | None:
        """Return a snapshot copy of one active group's progress, or ``None``."""
        with self._lock:
            group = self._groups.get(str(group_key))
            return None if group is None else dataclasses.replace(group)

    def snapshot(self, *, now: float | None = None, pool_version: int | None = None) -> dict[str, Any]:
        """Thread-safe summary metrics for sampler events and diagnostics."""
        ts = self._now(now)
        with self._lock:
            self._reconcile_locked(ts, pool_version)
            active = [g for g in self._groups.values() if g.fast_lane_active]
            candidates = [g for g in self._groups.values() if self._is_candidate_locked(g, ts, pool_version)]
            return {
                "tracked_groups": len(self._groups),
                "active_groups": len(active),
                "active_trials": sum(g.remaining_trials for g in active),
                "active_running_trials": sum(g.running_trials for g in active),
                "candidate_groups": len(candidates),
                "cap": self.config.fast_lane_cap(self._max_in_flight),
                "promoted_groups_total": self._promotions_total,
                "demoted_groups_total": self._demotions_total,
                "fast_lane_calls_total": self._fast_lane_calls_total,
                "normal_calls_total": self._normal_calls_total,
            }

    def __len__(self) -> int:
        with self._lock:
            return len(self._groups)
