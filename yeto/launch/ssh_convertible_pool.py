"""SSH bare-metal bidirectional elastic pool (``rollout <-> trainer``).

Extends Yeto's convertible pool (:mod:`.convertible_pool`) from Modal-only clouds
to own bare-metal SSH inventories (:mod:`.node_inventory`), enabling lossless
bidirectional role transitions (such as ``1T4R <-> 2T3R``) driven by backlog
hysteresis and rollout capacity ratios while reusing proven SSH primitives:

* **Cross-run leasing & fencing**: mandatory shared ``lease_store`` via
  :class:`~.node_lease.NodeLeases`, plus :mod:`~.node_quarantine` /
  :class:`~.island_spares.NodeRecords` quarantine on fault or timeout.
* **Lossless rollout drain**: :meth:`yeto.rl.engine.engine_pool.EnginePool.drain_engine`
  (``turn_cut`` or ``graceful_drain``) drains active turns and fails over any
  interrupted call to healthy ``UP`` peers (zero dropped trajectories).
* **Deterministic container lifecycle**: stops/starts only deterministic
  ``yeto-engine-<id>`` + dual reverse-tunnel containers (via :class:`~.ssh_sampler_pool.SshEngineOps`
  / :mod:`~.nc.engine_role`) and deterministic trainer containers
  (``yeto-<run>-<island>-inc<k>-r<rank>`` via :mod:`~.ssh_trainer_island`),
  never fuzzy ``pkill`` or touching unrelated host processes.
* **GPU VRAM zeroing verification**: runs :func:`~.island_spares.gpu_idle_check_script`
  and :func:`~.island_spares.parse_gpu_idle_check` before every role handoff.
* **Published policy checksum verification**: on ``trainer -> rollout``, verifies
  the reloaded engine weight checksum against the published policy release
  manifest before admitting the engine ``UP`` into :class:`EnginePool` /
  :class:`EngineRegistry`.
* **Last-rollout-node & anti-oscillation invariants**: unconditionally preserves
  ``rollout_capable_nodes >= max(1, min_rollout_nodes)`` (at least 1) and uses
  :class:`~.convertible.HysteresisConfig` watermarks and ``min_dwell_s`` cooldown.
"""

from __future__ import annotations

import json
import math
import subprocess
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from yeto.rl.engine.convertible import (
    ConversionError,
    ConversionPort,
    ConversionScheduler,
    ConvertibleNode,
    HysteresisConfig,
    InflightTrajectory,
    LastRolloutNodeError,
    NodeClass,
    NodePool,
    NodeProfile,
    NodeSpec,
    Role,
    TrainerNeeds,
    validate_nodes,
)
from yeto.rl.engine.convertible_remote import (
    ConvertibleGate,
    ConvertibleIslands,
    NodeCommandWriter,
    TO_TRAINER,
)
from yeto.rl.engine.engine_pool import (
    DRAIN_MODES,
    DRAIN_MODE_GRACEFUL,
    DRAIN_MODE_TURN_CUT,
)
from yeto.rl.engine.engine_registry import mark_engine_left
from yeto.rl.engine.sample_buffer import BUFFER_DIR, INDEX, CommittedBacklog, FileSampleBuffer
from yeto.rl.engine.sample_roles import convertible_islands, node_name as island_node_name
from yeto.rl.engine.trainer_lifecycle import (
    BacklogStats,
    CutRef,
    Decision,
    Hold,
    LifecycleState,
    Start,
    Stop,
)
from yeto.rl.pool_client import LeaveReason
from yeto.rl.engine.trainer_remote import (
    RemoteTrainerError,
    RemoteTrainerLifecycle,
    StoreCutLog,
    consumed_watermark,
)
from yeto.rl.engine.trainer_scheduler import S1Config, S1Scheduler

from . import fabric_groups
from .island_spares import (
    DEFAULT_DRAIN_TIMEOUT_S,
    GPU_IDLE_MAX_MIB,
    SAME_AS_ISLAND,
    NodeRecords,
    gpu_idle_check_script,
    parse_gpu_idle_check,
)
from .node_inventory import (
    FABRIC_UNAVAILABLE,
    FABRIC_UNGROUPED,
    InventoryError,
    Node,
    lease_store_of,
    load_inventory,
)
from .node_lease import NodeLeases
from .node_quarantine import run_store_quarantines, shared_quarantines

SSH_PARAMETER_SOURCE_DOMAIN = "ssh"
SSH_ELASTIC_TRANSITION_EVENT = "ssh_elastic_transition"
SSH_ELASTIC_REFUSED_EVENT = "ssh_elastic_transition_refused"
SSH_ELASTIC_QUARANTINED_EVENT = "ssh_elastic_node_quarantined"

DIRECTION_ROLLOUT_TO_TRAINER = "rollout_to_trainer"
DIRECTION_TRAINER_TO_ROLLOUT = "trainer_to_rollout"
LEASE_ROLE_ENGINE = "engine"
LEASE_ROLE_TRAINER = "trainer"


class SshElasticError(RuntimeError):
    """Configuration, admission, or runtime error in an SSH bidirectional elastic pool."""


# ---------------------------------------------------------------------------
# Configuration & admission validation
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SshElasticConfig:
    """Declarative policy for an SSH bare-metal bidirectional elastic pool."""

    min_trainers: int = 0
    max_trainers: int = 2
    min_rollout_nodes: int = 1
    drain_mode: str = DRAIN_MODE_TURN_CUT
    drain_timeout_s: float = DEFAULT_DRAIN_TIMEOUT_S
    transition_timeout_s: float = 300.0
    scale_up_backlog: int = 4
    scale_down_backlog: int = 1
    min_dwell_s: float = 60.0
    gpu_idle_max_mib: float = GPU_IDLE_MAX_MIB
    trainer_precision: str = "bf16"
    quarantine_on_fault: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.min_trainers, bool) or not isinstance(self.min_trainers, int) \
                or self.min_trainers < 0:
            raise ValueError(f"ssh elastic min_trainers must be an integer >= 0, got {self.min_trainers!r}")
        if isinstance(self.max_trainers, bool) or not isinstance(self.max_trainers, int) \
                or self.max_trainers < max(1, self.min_trainers):
            raise ValueError(
                f"ssh elastic max_trainers must be an integer >= max(1, min_trainers={self.min_trainers}), "
                f"got {self.max_trainers!r}"
            )
        if isinstance(self.min_rollout_nodes, bool) or not isinstance(self.min_rollout_nodes, int) \
                or self.min_rollout_nodes < 1:
            raise ValueError(
                f"ssh elastic min_rollout_nodes must be an integer >= 1 "
                f"(the last rollout-capable node is never converted), got {self.min_rollout_nodes!r}"
            )
        if self.drain_mode not in DRAIN_MODES:
            raise ValueError(f"ssh elastic drain_mode must be one of {DRAIN_MODES}, got {self.drain_mode!r}")
        for key in ("drain_timeout_s", "transition_timeout_s", "min_dwell_s", "gpu_idle_max_mib"):
            val = getattr(self, key)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0:
                raise ValueError(f"ssh elastic {key} must be a finite number >= 0, got {val!r}")
        if self.transition_timeout_s <= 0:
            raise ValueError(f"ssh elastic transition_timeout_s must be > 0, got {self.transition_timeout_s!r}")
        # Validate hysteresis bounds via HysteresisConfig.
        self.hysteresis()

    def hysteresis(self) -> HysteresisConfig:
        return HysteresisConfig(
            scale_up_backlog=self.scale_up_backlog,
            scale_down_backlog=self.scale_down_backlog,
            min_dwell_s=float(self.min_dwell_s),
            min_rollout_nodes=int(self.min_rollout_nodes),
            min_trainers=int(self.min_trainers),
            max_trainers=int(self.max_trainers),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_trainers": self.min_trainers,
            "max_trainers": self.max_trainers,
            "min_rollout_nodes": self.min_rollout_nodes,
            "drain_mode": self.drain_mode,
            "drain_timeout_s": self.drain_timeout_s,
            "transition_timeout_s": self.transition_timeout_s,
            "scale_up_backlog": self.scale_up_backlog,
            "scale_down_backlog": self.scale_down_backlog,
            "min_dwell_s": self.min_dwell_s,
            "gpu_idle_max_mib": self.gpu_idle_max_mib,
            "trainer_precision": self.trainer_precision,
            "quarantine_on_fault": self.quarantine_on_fault,
        }

    @classmethod
    def from_mapping(
        cls,
        raw: Mapping[str, Any],
        *,
        allow_extra: Iterable[str] = (),
    ) -> SshElasticConfig:
        if not isinstance(raw, Mapping):
            raise ValueError(f"ssh elastic config must be a mapping, got {type(raw).__name__}")
        allowed = {
            "min_trainers", "max_trainers", "min_rollout_nodes", "drain_mode",
            "drain_timeout_s", "transition_timeout_s", "scale_up_backlog",
            "scale_down_backlog", "min_dwell_s", "gpu_idle_max_mib",
            "trainer_precision", "quarantine_on_fault",
        }
        unknown = sorted(set(raw) - allowed - set(allow_extra))
        if unknown:
            raise ValueError(
                f"unknown ssh_elastic key(s) {unknown} "
                f"(known: {sorted(allowed | set(allow_extra))})"
            )
        kwargs: dict[str, Any] = {}
        for key in allowed:
            if key in raw and raw[key] is not None:
                kwargs[key] = raw[key]
        return cls(**kwargs)


def ssh_elastic_config_from_args(args: Any, *, num_nodes: int) -> SshElasticConfig:
    """Resolve :class:`SshElasticConfig` from CLI/launch ``args``.

    Reads ``--rl-ssh-elastic-config`` (JSON string or dict) when present, failing
    closed on malformed JSON, unknown keys, or invalid bounds. Otherwise derives
    safe defaults from ``args`` and ``num_nodes``.
    """
    raw = getattr(args, "rl_ssh_elastic_config", None)
    if raw is not None:
        if isinstance(raw, SshElasticConfig):
            return raw
        if isinstance(raw, str):
            try:
                parsed = json.loads(raw)
            except ValueError as exc:
                raise ValueError(f"--rl-ssh-elastic-config invalid JSON: {exc}") from None
            if not isinstance(parsed, dict):
                raise ValueError(
                    f"--rl-ssh-elastic-config must decode to a JSON object, got {type(parsed).__name__}"
                )
            mapping: Mapping[str, Any] = parsed
        elif isinstance(raw, Mapping):
            mapping = raw
        else:
            raise ValueError(f"--rl-ssh-elastic-config must be a JSON string or mapping, got {raw!r}")
        return SshElasticConfig.from_mapping(
            mapping,
            allow_extra=("inventory", "lease_store", "usd_per_node_hour", "nodes"),
        )

    a_hard = max(0, int(getattr(args, "rl_max_policy_age", 0) or 0))
    dwell = getattr(args, "rl_trainer_start_seconds", None)
    return SshElasticConfig(
        min_trainers=0,
        max_trainers=max(1, int(num_nodes) - 1),
        min_rollout_nodes=1,
        scale_up_backlog=max(2, a_hard + 1),
        scale_down_backlog=0,
        min_dwell_s=float(60.0 if dwell is None else dwell),
    )


def validate_ssh_elastic_nodes(
    nodes: Sequence[Node],
    *,
    lease_store: str | None = None,
    min_trainers: int = 1,
    max_trainers: int = 2,
    min_rollout_nodes: int = 1,
    trainer_precision: str = "bf16",
    node_specs: Sequence[NodeSpec] = (),
    lease_objects: Any = None,
    run_objects: Any = None,
    where: str = "ssh elastic pool",
) -> list[str]:
    """Fail-closed admission checks for an SSH bidirectional elastic pool.

    Returns a list of human-readable problem strings (empty when admissible):
    1. Shared ``lease_store`` MUST be declared in the inventory (prevents multi-run conflicts);
    2. ``min_rollout_nodes`` MUST be ``>= 1`` and total nodes MUST leave at least
       ``min_rollout_nodes`` rollout-capable nodes even at ``max_trainers``;
    3. Convertible nodes MUST be non-spot, trainer-precision, and hardware-compatible
       (same ``device_family``, ``cpu_arch``, ``card``, ``cards_per_node``, ``runtime``);
    4. Multi-node training (``max_trainers >= 2``) MUST satisfy ``fabric_group`` placement
       when the inventory declares ``fabric_group`` (no ``unavailable`` / ungrouped nodes).
    """
    problems: list[str] = []
    store = lease_store if lease_store is not None else lease_store_of(nodes)
    if not store:
        problems.append(
            f"{where}: SSH bidirectional elastic pool requires a shared lease_store in the node inventory "
            "(set top-level `lease_store: s3://...` or shared directory path)"
        )

    if isinstance(min_rollout_nodes, bool) or not isinstance(min_rollout_nodes, int) or min_rollout_nodes < 1:
        problems.append(
            f"{where}: min_rollout_nodes must be >= 1 (got {min_rollout_nodes!r}; "
            "the last rollout-capable node is never converted)"
        )
        eff_min_rollout = 1
    else:
        eff_min_rollout = min_rollout_nodes

    if isinstance(min_trainers, bool) or not isinstance(min_trainers, int) or min_trainers < 0:
        problems.append(f"{where}: min_trainers must be >= 0 (got {min_trainers!r})")
        eff_min_trainers = 0
    else:
        eff_min_trainers = min_trainers

    if isinstance(max_trainers, bool) or not isinstance(max_trainers, int) or max_trainers < max(1, eff_min_trainers):
        problems.append(
            f"{where}: max_trainers must be >= max(1, min_trainers={eff_min_trainers}) (got {max_trainers!r})"
        )
        eff_max_trainers = max(1, eff_min_trainers)
    else:
        eff_max_trainers = max_trainers

    if node_specs:
        try:
            validate_nodes(node_specs, trainer_precision=trainer_precision)
        except ValueError as exc:
            problems.append(f"{where}: {exc}")

    node_list = list(nodes)
    if not node_list:
        problems.append(f"{where}: SSH node inventory has no nodes")
        return problems

    # Exclude quarantined nodes when stores are readable.
    names = [n.name for n in node_list]
    quarantined: dict[str, dict[str, Any]] = {}
    if lease_objects is not None:
        quarantined.update(shared_quarantines(lease_objects, names))
    if run_objects is not None:
        for name, doc in run_store_quarantines(run_objects, names).items():
            quarantined.setdefault(name, doc)
    healthy = [n for n in node_list if n.name not in quarantined]

    min_needed = max(2, eff_min_trainers + eff_min_rollout)
    if len(healthy) < min_needed:
        problems.append(
            f"{where}: needs at least {min_needed} healthy node(s) "
            f"(min_trainers={eff_min_trainers} + min_rollout_nodes={eff_min_rollout}, minimum 2), "
            f"got {len(healthy)} healthy of {len(node_list)} total"
        )
    if len(healthy) - eff_max_trainers < eff_min_rollout:
        problems.append(
            f"{where}: max_trainers={eff_max_trainers} across {len(healthy)} healthy node(s) leaves "
            f"{len(healthy) - eff_max_trainers} rollout node(s), below min_rollout_nodes={eff_min_rollout}"
        )

    # Hardware homogeneity across trainer-eligible / convertible nodes.
    spec_by_name = {s.name: s for s in node_specs}
    trainer_eligible = [
        n for n in healthy
        if n.name not in spec_by_name or spec_by_name[n.name].node_class is not NodeClass.ROLLOUT
    ]
    if len(trainer_eligible) >= 2:
        ref = trainer_eligible[0]
        for node in trainer_eligible[1:]:
            mismatch = [
                f"{key} {getattr(node, key)!r} != {ref.name} {getattr(ref, key)!r}"
                for key in SAME_AS_ISLAND
                if getattr(node, key) != getattr(ref, key)
            ]
            if mismatch:
                problems.append(
                    f"{where}: convertible/trainer node {node.name} is hardware-incompatible with "
                    f"{ref.name}: {'; '.join(mismatch)}"
                )

    # Fabric group constraints when scaling to multi-node trainers.
    if eff_max_trainers >= 2 and fabric_groups.grouped(node_list):
        bad_fg = [
            n.name for n in trainer_eligible
            if n.fabric_group in (None, FABRIC_UNGROUPED, FABRIC_UNAVAILABLE)
        ]
        if bad_fg and len(trainer_eligible) - len(bad_fg) < eff_max_trainers:
            problems.append(
                f"{where}: node(s) {bad_fg} have unusable fabric_group for multi-node elastic "
                f"training (max_trainers={eff_max_trainers})"
            )
        ok, msg, _hint_only = fabric_groups.check_placement(
            trainer_eligible, eff_max_trainers, inventory=node_list
        )
        if not ok:
            problems.append(f"{where}: fabric_group placement failed for max_trainers={eff_max_trainers}: {msg}")

    return problems


def check_ssh_elastic_nodes(nodes: Sequence[Node], **kwargs: Any) -> None:
    """Raise :class:`SshElasticError` if :func:`validate_ssh_elastic_nodes` finds any problem."""
    problems = validate_ssh_elastic_nodes(nodes, **kwargs)
    if problems:
        raise SshElasticError("; ".join(problems))


# ---------------------------------------------------------------------------
# Control ports for deterministic SSH engine & trainer operations
# ---------------------------------------------------------------------------
class SshEngineControl(Protocol):
    """Deterministic SSH engine container and weight-load operations."""

    def stop_engine_containers(self, node: Node, engine_id: str, *, timeout_s: float) -> tuple[bool, str]: ...
    def verify_gpu_idle(self, node: Node, *, timeout_s: float, max_mib: float) -> tuple[bool, str]: ...
    def start_engine_containers(self, node: Node, engine_id: str, *, timeout_s: float) -> tuple[bool, str]: ...
    def load_published_policy(
        self,
        node: Node,
        engine_id: str,
        version: int,
        *,
        manifest: Mapping[str, Any] | None = None,
        timeout_s: float,
    ) -> str | None: ...
    def register_engine_up(
        self,
        node: Node,
        engine_id: str,
        *,
        version: int,
        checksum: str | None = None,
    ) -> None: ...


class SshTrainerControl(Protocol):
    """Deterministic SSH trainer incarnation scale-up / cut-point / stop operations."""

    def start_trainer_member(
        self,
        node: Node,
        *,
        incarnation: int,
        rank: int,
        resume_checkpoint: str | None = None,
        timeout_s: float = 300.0,
    ) -> str: ...
    def wait_safe_cut_point(self, node: Node, *, timeout_s: float = 300.0) -> Mapping[str, Any]: ...
    def stop_trainer_member(
        self,
        node: Node,
        *,
        container: str,
        timeout_s: float = 60.0,
    ) -> tuple[bool, str]: ...


class DefaultSshEngineControl:
    """Production :class:`SshEngineControl` composing :class:`~.ssh_sampler_pool.SshEngineOps`
    (or direct deterministic SSH commands) and :class:`~.engine_pool.EnginePool` using
    deterministic container names only (zero fuzzy ``pkill``)."""

    def __init__(
        self,
        engine_ops: Any = None,
        *,
        engine_pool: Any = None,
        ssh_ops: Any = None,
        container_cmd: str = "docker",
        logs_dir: str = "/tmp/yeto-engine-logs",
        load_policy: Callable[[Node, str, int, Mapping[str, Any] | None], str | None] | None = None,
        start_member: Callable[[Node, str], Any] | None = None,
    ) -> None:
        self.engine_ops = engine_ops
        self.engine_pool = engine_pool
        self._ssh_ops = ssh_ops
        self._container_cmd = str(container_cmd)
        self._logs_dir = str(logs_dir)
        self._load_policy = load_policy
        self._start_member = start_member

    def _run_ssh(self, node: Node, script: str, *, timeout: float) -> Any:
        if self.engine_ops is not None and hasattr(self.engine_ops, "ssh"):
            return self.engine_ops.ssh(node, script, timeout=timeout)
        if self._ssh_ops is not None:
            return self._ssh_ops.run(node, script, timeout=timeout)
        from .ssh_trainer_island import SshOps

        return SshOps().run(node, script, timeout=timeout)

    def stop_engine_containers(self, node: Node, engine_id: str, *, timeout_s: float) -> tuple[bool, str]:
        grace = min(30, int(max(1, timeout_s)))
        try:
            if self.engine_ops is not None and hasattr(self.engine_ops, "_stop_result"):
                out = self.engine_ops._stop_result(node, engine_id, grace_s=grace)  # noqa: SLF001
            else:
                from .nc import engine_role

                cmd = engine_role.stop_engine_command(
                    engine_id,
                    container_cmd=self._container_cmd,
                    logs_dir=self._logs_dir,
                    grace_s=grace,
                )
                out = self._run_ssh(node, cmd, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return False, f"deterministic stop of {engine_id} on {node.name} timed out"
        except Exception as exc:  # noqa: BLE001
            return False, f"deterministic stop of {engine_id} on {node.name} failed: {exc}"
        stdout = out.stdout.decode(errors="replace") if isinstance(out.stdout, bytes) else str(out.stdout or "")
        stderr = out.stderr.decode(errors="replace") if isinstance(out.stderr, bytes) else str(out.stderr or "")
        if int(out.returncode) == 255 or "stopped" not in stdout:
            return False, f"stop failed (rc {out.returncode}): {(stdout + stderr).strip()[-300:]}"
        return True, "stopped"

    def verify_gpu_idle(self, node: Node, *, timeout_s: float, max_mib: float) -> tuple[bool, str]:
        if self.engine_ops is not None and hasattr(self.engine_ops, "verify_gpu_idle"):
            prev = getattr(self.engine_ops, "_gpu_idle_max_mib", None)
            try:
                self.engine_ops._gpu_idle_max_mib = max_mib  # noqa: SLF001
                return self.engine_ops.verify_gpu_idle(node, timeout=timeout_s)
            finally:
                self.engine_ops._gpu_idle_max_mib = prev  # noqa: SLF001
        script = gpu_idle_check_script(node.device_family)
        try:
            out = self._run_ssh(node, script, timeout=timeout_s)
        except Exception as exc:  # noqa: BLE001
            return False, f"GPU idle check unreachable ({type(exc).__name__}: {exc})"
        stdout = out.stdout.decode(errors="replace") if isinstance(out.stdout, bytes) else str(out.stdout or "")
        return parse_gpu_idle_check(stdout, int(out.returncode), max_mib=max_mib)

    def start_engine_containers(self, node: Node, engine_id: str, *, timeout_s: float) -> tuple[bool, str]:
        if self._start_member is not None:
            try:
                self._start_member(node, engine_id)
                return True, f"started yeto-engine-{engine_id}"
            except Exception as exc:  # noqa: BLE001
                return False, f"engine start failed on {node.name}: {exc}"
        if self.engine_ops is not None and hasattr(self.engine_ops, "start_member"):
            try:
                self.engine_ops.start_member(node, engine_id, timeout_s=timeout_s)
                return True, f"started yeto-engine-{engine_id}"
            except TypeError:
                try:
                    self.engine_ops.start_member(node, engine_id)
                    return True, f"started yeto-engine-{engine_id}"
                except Exception as exc:  # noqa: BLE001
                    return False, f"engine start failed on {node.name}: {exc}"
            except Exception as exc:  # noqa: BLE001
                return False, f"engine start failed on {node.name}: {exc}"
        return False, f"no start_member hook or SshEngineOps configured to start {engine_id} on {node.name}"

    def load_published_policy(
        self,
        node: Node,
        engine_id: str,
        version: int,
        *,
        manifest: Mapping[str, Any] | None = None,
        timeout_s: float,
    ) -> str | None:
        if self._load_policy is not None:
            return self._load_policy(node, engine_id, version, manifest)
        if self.engine_ops is not None and hasattr(self.engine_ops, "load_published_policy"):
            return self.engine_ops.load_published_policy(
                node, engine_id, version, manifest=manifest, timeout_s=timeout_s
            )
        return None

    def register_engine_up(
        self,
        node: Node,
        engine_id: str,
        *,
        version: int,
        checksum: str | None = None,
    ) -> None:
        if self.engine_pool is not None and hasattr(self.engine_pool, "mark_up"):
            self.engine_pool.mark_up(engine_id)


class DefaultSshTrainerControl:
    """Production :class:`SshTrainerControl` executing deterministic trainer container
    naming and stop via :mod:`~.ssh_trainer_island` (zero fuzzy ``pkill``)."""

    def __init__(
        self,
        *,
        run_id: str,
        island: str = "convertible",
        ssh_ops: Any = None,
        start_hook: Callable[[Node, int, int, str | None], str] | None = None,
        cut_hook: Callable[[Node, float], Mapping[str, Any]] | None = None,
    ) -> None:
        self.run_id = str(run_id)
        self.island = str(island)
        self._ssh_ops = ssh_ops
        self._start_hook = start_hook
        self._cut_hook = cut_hook

    def _run_ssh(self, node: Node, script: str, *, timeout: float) -> Any:
        if self._ssh_ops is not None:
            return self._ssh_ops.run(node, script, timeout=timeout)
        from .ssh_trainer_island import SshOps

        return SshOps().run(node, script, timeout=timeout)

    def start_trainer_member(
        self,
        node: Node,
        *,
        incarnation: int,
        rank: int,
        resume_checkpoint: str | None = None,
        timeout_s: float = 300.0,
    ) -> str:
        if self._start_hook is not None:
            return str(self._start_hook(node, incarnation, rank, resume_checkpoint))
        raise SshElasticError(
            f"no start_hook configured to start trainer incarnation {incarnation} on {node.name}"
        )

    def wait_safe_cut_point(self, node: Node, *, timeout_s: float = 300.0) -> Mapping[str, Any]:
        if self._cut_hook is not None:
            return self._cut_hook(node, timeout_s)
        return {}

    def stop_trainer_member(
        self,
        node: Node,
        *,
        container: str,
        timeout_s: float = 60.0,
    ) -> tuple[bool, str]:
        from .ssh_trainer_island import kill_script, remote_paths

        paths = remote_paths(self.run_id, self.island, 0)
        script = kill_script(paths, grace_s=min(30, int(max(1, timeout_s))), container=container)
        try:
            out = self._run_ssh(node, script, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return False, f"trainer container {container} stop timed out on {node.name}"
        except Exception as exc:  # noqa: BLE001
            return False, f"trainer container {container} stop failed on {node.name}: {exc}"
        if int(out.returncode) == 255:
            return False, f"trainer container {container} stop unreachable (rc 255)"
        return True, "stopped"


# ---------------------------------------------------------------------------
# Structured transition result
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SshTransitionResult:
    """Outcome and structured audit record of one SSH bidirectional role transition."""

    node: str
    direction: str  # DIRECTION_ROLLOUT_TO_TRAINER | DIRECTION_TRAINER_TO_ROLLOUT
    ok: bool
    reason: str
    seconds: float
    phases: Mapping[str, float]
    idle_window_s: float
    lease_role_before: str
    lease_role_after: str
    drain_report: Any = None
    gpu_idle_detail: str = ""
    policy_version: int | None = None
    policy_checksum: str | None = None
    expected_checksum: str | None = None
    container_name: str | None = None
    quarantined: bool = False
    failed_stage: str | None = None
    error: str | None = None

    def event(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "event": SSH_ELASTIC_TRANSITION_EVENT,
            "node": self.node,
            "direction": self.direction,
            "ok": self.ok,
            "reason": self.reason,
            "seconds": round(float(self.seconds), 6),
            "idle_window_s": round(float(self.idle_window_s), 6),
            "phases": {k: round(float(v), 6) for k, v in self.phases.items()},
            "lease_role_before": self.lease_role_before,
            "lease_role_after": self.lease_role_after,
            "quarantined": self.quarantined,
        }
        if self.gpu_idle_detail:
            doc["gpu_idle_detail"] = self.gpu_idle_detail
        if self.drain_report is not None:
            doc["drain"] = {
                "mode": getattr(self.drain_report, "mode", None),
                "drained_clean": getattr(self.drain_report, "drained_clean", None),
                "aborted_calls": getattr(self.drain_report, "aborted_calls", 0),
                "waited_s": getattr(self.drain_report, "waited_s", 0.0),
                "last_engine_reclaimed": getattr(self.drain_report, "last_engine_reclaimed", False),
            }
        if self.policy_version is not None:
            doc["policy_version"] = self.policy_version
            doc["policy_checksum"] = self.policy_checksum
            doc["expected_checksum"] = self.expected_checksum
        if self.container_name:
            doc["container_name"] = self.container_name
        if self.failed_stage:
            doc["failed_stage"] = self.failed_stage
        if self.error:
            doc["error"] = self.error
        return doc


# ---------------------------------------------------------------------------
# ConversionPort adapter for ConvertibleNode
# ---------------------------------------------------------------------------
class SshNodeConversionPort:
    """Implements :class:`~yeto.rl.engine.convertible.ConversionPort` backed by
    :class:`SshConvertibleBackend` for a single SSH convertible node."""

    def __init__(self, backend: SshConvertibleBackend, node_name: str) -> None:
        self._backend = backend
        self._node_name = node_name
        self._last_checksum: str | None = None

    def stop_requests(self) -> list[InflightTrajectory]:
        self._backend._port_stop_requests(self._node_name)  # noqa: SLF001
        return []

    def release_rollout(self) -> None:
        self._backend._port_release_rollout(self._node_name)  # noqa: SLF001

    def onload_trainer(self) -> None:
        self._backend._port_onload_trainer(self._node_name)  # noqa: SLF001

    def offload_trainer(self) -> None:
        self._backend._port_offload_trainer(self._node_name)  # noqa: SLF001

    def resume_rollout(self, version: int) -> str | None:
        self._last_checksum = self._backend._port_resume_rollout(self._node_name, version)  # noqa: SLF001
        return self._last_checksum

    def accept_requests(self) -> None:
        self._backend._port_accept_requests(self._node_name)  # noqa: SLF001


# ---------------------------------------------------------------------------
# SSH Convertible Backend & Bidirectional Elastic Pool Orchestrator
# ---------------------------------------------------------------------------
class SshConvertibleBackend:
    """``ConvertibleBackend`` for bare-metal SSH clusters and runtime orchestrator
    for lossless bidirectional ``rollout <-> trainer`` transitions (``1T4R <-> 2T3R``).

    Can be instantiated with zero arguments to satisfy the stateless
    :class:`~.convertible_pool.ConvertibleBackend` protocol (``check``,
    ``node_profiles``, ``trainer_needs``, ``binding``), or with runtime handles
    (``nodes``, ``leases``, ``engine_pool``, ``engine_control``, ``trainer_control``,
    ``records``, ``config``) to execute live bidirectional transitions.
    """

    cloud = "ssh"

    def __init__(
        self,
        *,
        run_id: str = "ssh-elastic",
        island: str = "island0",
        nodes: Sequence[Node] = (),
        node_specs: Sequence[NodeSpec] = (),
        leases: NodeLeases | None = None,
        engine_pool: Any = None,
        engine_control: SshEngineControl | None = None,
        trainer_control: SshTrainerControl | None = None,
        records: NodeRecords | None = None,
        registry_store: Any = None,
        release_store: Any = None,
        engine_ids: Mapping[str, str] | None = None,
        config: SshElasticConfig | None = None,
        initial_trainer_nodes: Iterable[str] = (),
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
        emit: Callable[[str, dict[str, Any]], None] | None = None,
        trainer_scheduler: Any = None,
    ) -> None:
        self.run_id = str(run_id)
        self.island = str(island)
        self.config = config or SshElasticConfig()
        self.leases = leases
        self.engine_pool = engine_pool
        self.engine_control = engine_control
        self.trainer_control = trainer_control
        self.records = records
        self.registry_store = registry_store
        self.release_store = release_store
        self.clock = clock
        self.wall = wall
        self._emit_cb = emit
        self._lock = threading.Lock()
        self.events: list[dict[str, Any]] = []
        self.transitions: list[SshTransitionResult] = []
        self._incarnation = 1
        self._trainer_containers: dict[str, str] = {}
        self._node_by_name: dict[str, Node] = {n.name: n for n in nodes}
        self._engine_id_of: dict[str, str] = {
            n.name: (engine_ids[n.name] if engine_ids and n.name in engine_ids else f"eng-{n.name}")
            for n in nodes
        }
        self._quarantined: set[str] = set()
        self._last_resume_checkpoint: str | None = None

        # Build NodePool and ConversionScheduler when runtime nodes are supplied.
        self.pool: NodePool | None = None
        self.scheduler: ConversionScheduler | None = None
        if nodes:
            specs = list(node_specs) if node_specs else [
                NodeSpec(n.name, NodeClass.CONVERTIBLE) for n in nodes
            ]
            conv_nodes = [
                ConvertibleNode(spec, SshNodeConversionPort(self, spec.name), clock=clock)
                for spec in specs
                if spec.node_class is NodeClass.CONVERTIBLE
            ]
            self.pool = NodePool(specs, conv_nodes)
            init_trainers = set(initial_trainer_nodes)
            for name in init_trainers:
                if name in self.pool.convertible:
                    self.pool.convertible[name].role = Role.TRAINER
            inner = trainer_scheduler or S1Scheduler(
                S1Config(a_hard=max(1, self.config.scale_down_backlog), start_seconds=60.0),
                clock=clock,
            )
            self.scheduler = ConversionScheduler(
                inner=inner,
                pool=self.pool,
                group_size=1,
                record=self._record_decision,
                needs=TrainerNeeds(
                    precision=self.config.trainer_precision,
                    gpus=max((n.cards_per_node for n in nodes), default=1),
                    domains=tuple(sorted({
                        f"ssh/{n.fabric_group}" if n.fabric_group else SSH_PARAMETER_SOURCE_DOMAIN
                        for n in nodes
                    })),
                ),
                profiles=self._runtime_profile,
                hysteresis=self.config.hysteresis(),
                clock=clock,
            )

    # ------------------------------------------------------------------
    # ConvertibleBackend protocol methods (used by convertible_pool.py)
    # ------------------------------------------------------------------
    def _inventory_nodes(self, args: Any) -> Any:
        nodes = getattr(args, "rl_node_inventory_nodes", None)
        if nodes is not None:
            return nodes
        inv_path = getattr(args, "rl_node_inventory", None)
        if not inv_path:
            raise SystemExit(
                "an SSH convertible pool requires --rl-node-inventory <inventory.yaml> "
                "with a shared lease_store"
            )
        try:
            return load_inventory(inv_path)
        except (OSError, InventoryError, ValueError) as exc:
            raise SystemExit(f"--rl-node-inventory {inv_path}: {exc}") from None

    def check(self, args: Any) -> None:
        """Fail-closed admission check for an SSH bidirectional convertible pool."""
        from yeto.gpu_spec import parse_gpu_spec
        from .storage import is_object_store_uri

        if getattr(args, "rl_trainer_island", None) is not None:
            raise SystemExit(
                "--rl-trainer-island: a convertible pool holds no trainer island back; "
                "a convertible node becomes the trainer"
            )
        specs = parse_gpu_spec(args.gpu)
        islands = convertible_islands(args)
        if len(specs) < 2 or islands != list(range(len(specs))):
            raise SystemExit(
                "--rl-node-class islandM=convertible: a convertible pool declares every "
                f"--gpu island convertible, at least two (got {len(specs)} island(s), "
                f"convertible {islands})"
            )
        clouds = sorted({s.cloud for s in specs})
        if clouds != ["ssh"]:
            raise SystemExit(f"SshConvertibleBackend requires ssh: islands (got {clouds})")

        nodes = self._inventory_nodes(args)
        lease_store = lease_store_of(nodes)
        if not lease_store:
            raise SystemExit(
                "an SSH bidirectional elastic pool requires a shared lease_store at the top of "
                "--rl-node-inventory (fail-closed: prevents multi-run conflicts)"
            )

        store = str(getattr(args, "rl_checkpoint_store", None) or "")
        if not is_object_store_uri(store):
            raise SystemExit(
                "an SSH convertible pool needs an s3:// or oss:// --rl-checkpoint-store: "
                "the buffer, cuts, and node channels live there"
            )

        from . import trainer_loop

        declared = trainer_loop.node_specs(args)
        if len(nodes) < len(specs):
            raise SystemExit(
                f"ssh convertible pool: --gpu declares {len(specs)} island(s) but "
                f"--rl-node-inventory lists only {len(nodes)} node(s)"
            )
        try:
            ecfg = ssh_elastic_config_from_args(args, num_nodes=len(nodes))
        except ValueError as exc:
            raise SystemExit(f"ssh convertible pool: {exc}") from None
        problems = validate_ssh_elastic_nodes(
            nodes,
            lease_store=lease_store,
            min_trainers=ecfg.min_trainers,
            max_trainers=ecfg.max_trainers,
            min_rollout_nodes=ecfg.min_rollout_nodes,
            trainer_precision=trainer_loop.TRAINER_PRECISION,
            node_specs=declared,
            where="ssh convertible pool",
        )
        if problems:
            raise SystemExit("; ".join(problems))

    def node_profiles(self, args: Any, nodes: Sequence[NodeSpec]) -> list[NodeProfile]:
        from yeto.gpu_spec import parse_gpu_spec
        from yeto.memory_estimate import gpu_capacity_gib

        declared = {s.name: s for s in nodes}
        specs = parse_gpu_spec(args.gpu)
        inv_nodes = list(self._inventory_nodes(args))
        out: list[NodeProfile] = []
        for idx, m in enumerate(convertible_islands(args)):
            spec = specs[m]
            node = declared[island_node_name(m)]
            inv = inv_nodes[idx] if idx < len(inv_nodes) else None
            gpu = inv.card if inv is not None else str(spec.gpu).rstrip("!")
            gpus = inv.cards_per_node if inv is not None else int(spec.gpus_per_node)
            mem_gb = float(inv.hbm_gib) if inv is not None else gpu_capacity_gib(gpu)
            fg = getattr(inv, "fabric_group", None) if inv is not None else None
            domain = f"ssh/{fg}" if fg else SSH_PARAMETER_SOURCE_DOMAIN
            out.append(
                NodeProfile(
                    node.name,
                    spot=node.spot,
                    precision=node.precision,
                    gpu=gpu,
                    gpus=gpus,
                    gpu_memory_gb=mem_gb,
                    domain=domain,
                )
            )
        return out

    def trainer_needs(self, args: Any, precision: str) -> TrainerNeeds:
        from yeto.gpu_spec import parse_gpu_spec
        from yeto.memory_estimate import estimate_for_launch

        specs = parse_gpu_spec(args.gpu)
        peaks = []
        for spec in specs:
            try:
                est = estimate_for_launch(args, spec, margin=1.0)
            except Exception:  # noqa: BLE001
                est = {}
            if est.get("estimated") and est.get("peak_gib") is not None:
                peaks.append(float(est["peak_gib"]))
        gpus = int(getattr(args, "actor_num_gpus_per_node", 0) or specs[0].gpus_per_node)
        inv_nodes = list(self._inventory_nodes(args))
        domains = tuple(sorted({
            f"ssh/{n.fabric_group}" if n.fabric_group else SSH_PARAMETER_SOURCE_DOMAIN
            for n in inv_nodes
        })) or (SSH_PARAMETER_SOURCE_DOMAIN,)
        return TrainerNeeds(
            precision=precision,
            memory_gb=max(peaks) if peaks else None,
            gpus=gpus,
            domains=domains,
        )

    def binding(
        self,
        args: Any,
        *,
        journal_dir: Path,
        nodes: Sequence[NodeSpec],
        precision: str,
        files: Any = None,
        engine_pool: Any = None,
        engine_control: SshEngineControl | None = None,
        trainer_control: SshTrainerControl | None = None,
        leases: NodeLeases | None = None,
        records: NodeRecords | None = None,
        config: SshElasticConfig | None = None,
    ) -> Any:
        """Build the production :class:`~.trainer_island.CloudTrainerBinding` for an
        SSH bidirectional convertible pool, wiring live :class:`NodeLeases`,
        :class:`NodeRecords`, :class:`DefaultSshEngineControl`,
        :class:`DefaultSshTrainerControl`, hysteresis :class:`ConversionScheduler`,
        and :class:`SshConvertibleIslands` / :class:`SshConvertibleGate`."""
        from . import node_lease
        from .convertible_pool import MIRROR_DIR, MergedBacklog
        from .storage import store_client_environ
        from .trainer_island import CloudTrainerBinding, MirrorStore, head_store_objects

        inv_nodes = self._inventory_nodes(args)
        lease_store = lease_store_of(inv_nodes)
        if not lease_store:
            raise SshElasticError(
                "SSH convertible pool binding requires a shared lease_store in --rl-node-inventory"
            )
        elastic_cfg = config or ssh_elastic_config_from_args(args, num_nodes=len(inv_nodes))
        run_id = str(getattr(args, "cluster_prefix", None) or "ssh-elastic")
        environ = store_client_environ(args)

        if files is None:
            store = str(getattr(args, "rl_checkpoint_store", None) or "")
            files = head_store_objects(store, environ)

        if leases is None:
            identity = node_lease.local_identity(Path(journal_dir) / "ssh-elastic-leases.json")
            lease_objects = node_lease.open_objects(lease_store, environ)
            leases = node_lease.for_inventory(
                inv_nodes,
                f"{run_id}/trainer",
                identity=identity,
                objects=lease_objects,
            )
        if records is None:
            shared_obj = getattr(leases, "objects", None) if leases is not None else None
            records = NodeRecords(files, run_id=run_id, shared=shared_obj)

        eng_ctrl: SshEngineControl = (
            engine_control
            if engine_control is not None
            else DefaultSshEngineControl(engine_pool=engine_pool)
        )
        trn_ctrl: SshTrainerControl = (
            trainer_control
            if trainer_control is not None
            else DefaultSshTrainerControl(run_id=run_id, island="convertible")
        )

        # Map each declared convertible island (island0..islandM) to its SSH inventory node.
        conv_indices = convertible_islands(args)
        declared_map = {s.name: s for s in nodes}
        island_to_node: dict[str, str] = {}
        node_to_island: dict[str, str] = {}
        runtime_specs: list[NodeSpec] = []
        for pos, m in enumerate(conv_indices):
            iname = island_node_name(m)
            inv_node = inv_nodes[pos]
            island_to_node[iname] = inv_node.name
            node_to_island[inv_node.name] = iname
            decl = declared_map.get(iname)
            runtime_specs.append(
                NodeSpec(
                    inv_node.name,
                    NodeClass.CONVERTIBLE,
                    spot=decl.spot if decl is not None else False,
                    precision=decl.precision if decl is not None else precision,
                    capacity=decl.capacity if decl is not None else 1.0,
                )
            )

        runtime_backend = SshConvertibleBackend(
            run_id=run_id,
            island="convertible",
            nodes=list(inv_nodes[: len(conv_indices)]),
            node_specs=runtime_specs,
            leases=leases,
            engine_pool=engine_pool,
            engine_control=eng_ctrl,
            trainer_control=trn_ctrl,
            records=records,
            registry_store=files,
            release_store=files,
            config=elastic_cfg,
        )

        poll_s = float(getattr(args, "rl_trainer_command_poll_seconds", None) or 5.0)
        base_islands = ConvertibleIslands(
            files,
            self.node_profiles(args, nodes),
            self.trainer_needs(args, precision),
            poll_s=poll_s,
        )
        direct_control = engine_control is not None or trainer_control is not None
        ssh_islands = SshConvertibleIslands(
            base_islands,
            runtime_backend,
            island_to_node=island_to_node,
            node_to_island=node_to_island,
            direct_control=direct_control,
        )
        cuts = StoreCutLog(files)
        mirror = MirrorStore(Path(journal_dir) / MIRROR_DIR, files, [f"{BUFFER_DIR}/{INDEX}"])
        lifecycles: list[RemoteTrainerLifecycle] = []

        def lifecycle(first: int) -> RemoteTrainerLifecycle:
            lifecycles.append(
                RemoteTrainerLifecycle(ssh_islands, files, first_incarnation=first, poll_s=poll_s)
            )
            return lifecycles[-1]

        def watermark() -> int:
            return consumed_watermark(cuts, lifecycles[-1] if lifecycles else None)

        def wrap(scheduler: Any, record: Callable[..., None]) -> SshConvertibleGate:
            ssh_islands.set_record(record)
            return SshConvertibleGate(scheduler, ssh_islands, runtime_backend)

        buffer = CommittedBacklog(
            FileSampleBuffer(mirror, batch_size=int(args.rollout_batch_size)),
            watermark,
        )
        return CloudTrainerBinding(
            lifecycle=lifecycle,
            buffer=MergedBacklog(
                files,
                tuple(n.name for n in base_islands.nodes),
                buffer,
                max_policy_age=int(getattr(args, "rl_max_policy_age", 0) or 0),
            ),
            cuts=cuts,
            release_orphan=ssh_islands.release_incarnation,
            data_ended=ssh_islands.data_ended,
            start_events=ssh_islands.start_events,
            spec={
                "backend": "ssh_convertible",
                "lease_store": lease_store,
                "nodes": [inv_nodes[pos].name for pos in range(len(conv_indices))],
                "elastic_config": elastic_cfg.to_dict(),
            },
            wrap_scheduler=wrap,
            on_finished=ssh_islands.finish,
        )

    # ------------------------------------------------------------------
    # Runtime bidirectional orchestration (rollout <-> trainer)
    # ------------------------------------------------------------------
    def _emit(self, event_name: str, payload: Mapping[str, Any]) -> None:
        doc = {"event": event_name, "at": round(float(self.wall()), 3), **dict(payload)}
        self.events.append(doc)
        if self._emit_cb is not None:
            self._emit_cb(event_name, doc)

    def _record_decision(self, kind: str, tx_id: str | None = None, **fields: Any) -> None:
        self._emit(kind, {"tx_id": tx_id, **fields})

    def _runtime_profile(self, name: str) -> NodeProfile | None:
        node = self._node_by_name.get(name)
        if node is None or self.pool is None:
            return None
        spec = self.pool.specs[name]
        domain = f"ssh/{node.fabric_group}" if node.fabric_group else SSH_PARAMETER_SOURCE_DOMAIN
        return NodeProfile(
            name=name,
            spot=spec.spot,
            precision=spec.precision,
            gpu=node.card,
            gpus=node.cards_per_node,
            gpu_memory_gb=float(node.hbm_gib),
            domain=domain,
            capacity=spec.capacity,
        )

    def _require_runtime(self, node_name: str) -> tuple[Node, ConvertibleNode, str]:
        if self.pool is None or node_name not in self._node_by_name:
            raise SshElasticError(f"unknown SSH elastic node {node_name!r}")
        if node_name not in self.pool.convertible:
            raise SshElasticError(f"node {node_name!r} is not a convertible node")
        return self._node_by_name[node_name], self.pool.convertible[node_name], self._engine_id_of[node_name]

    def _is_quarantined(self, name: str) -> bool:
        if name in self._quarantined:
            return True
        if self.records is not None and self.records.quarantined(name) is not None:
            self._quarantined.add(name)
            return True
        return False

    def _check_fabric_group_for_trainer(self, node: Node) -> None:
        if not fabric_groups.grouped(list(self._node_by_name.values())):
            return
        if self.pool is None:
            return
        current_trainers = [
            self._node_by_name[n] for n in self.pool.trainer_nodes() if n in self._node_by_name
        ]
        if not current_trainers:
            return
        groups = {t.fabric_group for t in current_trainers}
        if node.fabric_group in (None, FABRIC_UNGROUPED, FABRIC_UNAVAILABLE) or node.fabric_group not in groups:
            raise SshElasticError(
                f"node {node.name} fabric_group {node.fabric_group!r} does not match active trainer "
                f"fabric_group(s) {sorted(str(g) for g in groups)}"
            )

    def _resolve_manifest_checksum(
        self,
        version: int,
        expected_checksum: str | None,
    ) -> tuple[str | None, Mapping[str, Any] | None]:
        manifest: Mapping[str, Any] | None = None
        if self.release_store is not None:
            if hasattr(self.release_store, "latest"):
                rel = self.release_store.latest()
                if rel is not None:
                    manifest = {
                        "version": getattr(rel, "version", None),
                        "engine_checksum": getattr(rel, "engine_checksum", None),
                        "sha256": getattr(rel, "sha256", None),
                        "policy_hash": getattr(rel, "policy_hash", None),
                    }
            elif hasattr(self.release_store, "read"):
                raw = self.release_store.read("policy-releases/LATEST.json")
                if raw is not None:
                    manifest = json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))
        if expected_checksum is None and manifest is not None:
            if manifest.get("version") is not None and int(manifest["version"]) != int(version):
                raise ConversionError(
                    f"published manifest version {manifest['version']} != requested rollout version {version}"
                )
            expected_checksum = manifest.get("engine_checksum") or manifest.get("sha256")
        return expected_checksum, manifest

    def _quarantine_fault(
        self,
        node: Node,
        conv: ConvertibleNode,
        engine_id: str,
        *,
        stage: str,
        reason: str,
        cleanup_engine: bool,
        cleanup_trainer: bool,
    ) -> bool:
        """Deterministically clean up containers on ``node``, quarantine it without
        leaking leases, and fence it out of the pool without affecting healthy peers."""
        owed: list[dict[str, Any]] = []
        if cleanup_engine and self.engine_control is not None:
            try:
                ok, detail = self.engine_control.stop_engine_containers(
                    node, engine_id, timeout_s=min(60.0, self.config.transition_timeout_s)
                )
                if not ok:
                    owed.append({
                        "kind": "engine",
                        "run_id": self.run_id,
                        "island": self.island,
                        "incarnation": self._incarnation,
                        "engine_id": engine_id,
                        "container": f"yeto-engine-{engine_id}",
                        "detail": detail[:200],
                    })
            except Exception as exc:  # noqa: BLE001
                owed.append({
                    "kind": "engine",
                    "run_id": self.run_id,
                    "island": self.island,
                    "incarnation": self._incarnation,
                    "engine_id": engine_id,
                    "container": f"yeto-engine-{engine_id}",
                    "detail": f"{type(exc).__name__}: {exc}"[:200],
                })
        if cleanup_trainer and self.trainer_control is not None:
            cname = self._trainer_containers.pop(node.name, None)
            if cname:
                try:
                    ok, detail = self.trainer_control.stop_trainer_member(
                        node, container=cname, timeout_s=min(60.0, self.config.transition_timeout_s)
                    )
                    if not ok:
                        owed.append({
                            "kind": "trainer",
                            "run_id": self.run_id,
                            "island": self.island,
                            "incarnation": self._incarnation,
                            "container": cname,
                            "detail": detail[:200],
                        })
                except Exception as exc:  # noqa: BLE001
                    owed.append({
                        "kind": "trainer",
                        "run_id": self.run_id,
                        "island": self.island,
                        "incarnation": self._incarnation,
                        "container": cname,
                        "detail": f"{type(exc).__name__}: {exc}"[:200],
                    })

        # Mark engine down in pool/registry if still present.
        if self.engine_pool is not None and hasattr(self.engine_pool, "mark_down"):
            try:
                self.engine_pool.mark_down(engine_id, f"quarantined:{stage}")
            except Exception:  # noqa: BLE001
                pass
        if self.registry_store is not None:
            try:
                mark_engine_left(self.registry_store, engine_id, reason=f"quarantined:{stage}", wall=self.wall)
            except Exception:  # noqa: BLE001
                pass

        quarantined = False
        if self.config.quarantine_on_fault:
            self._quarantined.add(node.name)
            quarantined = True
            if self.records is not None:
                self.records.quarantine(
                    node.name,
                    island=self.island,
                    reason=f"ssh elastic {stage} failed: {reason}",
                    owed=owed,
                )

        # Always release the lease handle so broken transitions NEVER leak leases;
        # the shared quarantine record in lease_store prevents re-pick until released.
        if self.leases is not None:
            try:
                self.leases.release(node)
            except Exception:  # noqa: BLE001
                pass

        conv.role = Role.FAILED
        self._emit(
            SSH_ELASTIC_QUARANTINED_EVENT,
            {
                "level": "alert",
                "node": node.name,
                "engine_id": engine_id,
                "stage": stage,
                "reason": reason[:300],
                "quarantined": quarantined,
                "owed_stops": len(owed),
                "lease_released": self.leases is not None,
            },
        )
        return quarantined

    def _timed(self, phases: dict[str, float], stage: str, fn: Callable[[], Any]) -> Any:
        t0 = self.clock()
        try:
            return fn()
        finally:
            phases[stage] = max(0.0, float(self.clock()) - t0)

    def convert_rollout_to_trainer(
        self,
        node_name: str,
        *,
        reason: str = "backlog_scale_up",
        resume_checkpoint: str | None = None,
    ) -> SshTransitionResult:
        """Execute lossless ``rollout -> trainer`` transition on SSH node ``node_name``."""
        with self._lock:
            node, conv, engine_id = self._require_runtime(node_name)
            assert self.pool is not None
            if self._is_quarantined(node_name):
                raise SshElasticError(f"node {node_name} is quarantined")
            if conv.role is not Role.ROLLOUT:
                raise ConversionError(
                    f"node {node_name}: rollout -> trainer requires role rollout, got {conv.role.value}"
                )

            # Unconditional last-rollout-node refusal before touching anything on the node.
            floor_rollout = max(1, int(self.config.min_rollout_nodes))
            try:
                self.pool.check_conversion([node_name], min_rollout_nodes=floor_rollout)
            except LastRolloutNodeError as exc:
                self._emit(
                    SSH_ELASTIC_REFUSED_EVENT,
                    {
                        "node": node_name,
                        "direction": DIRECTION_ROLLOUT_TO_TRAINER,
                        "reason": "last_rollout_node",
                        "rollout_nodes": len(self.pool.doing_rollout()),
                        "min_rollout_nodes": floor_rollout,
                    },
                )
                raise exc

            self._check_fabric_group_for_trainer(node)

            # Verify lease ownership before mutating the node.
            if self.leases is not None:
                res = self.leases.acquire(
                    node,
                    metadata={"purpose": LEASE_ROLE_ENGINE, "engine_id": engine_id, "run_id": self.run_id},
                )
                if not res.ok:
                    raise SshElasticError(
                        f"node {node_name}: lease held by {res.holder} (blocked={res.blocked})"
                    )

            t0 = self.clock()
            idle_t0: float | None = None
            phases: dict[str, float] = {}
            drain_report: Any = None
            gpu_detail = ""
            container: str | None = None
            conv.role = Role.TO_TRAINER

            def _fail(stage: str, err: str, *, cleanup_trainer: bool = False) -> SshTransitionResult:
                quarantined = self._quarantine_fault(
                    node,
                    conv,
                    engine_id,
                    stage=stage,
                    reason=err,
                    cleanup_engine=True,
                    cleanup_trainer=cleanup_trainer,
                )
                now = self.clock()
                result = SshTransitionResult(
                    node=node_name,
                    direction=DIRECTION_ROLLOUT_TO_TRAINER,
                    ok=False,
                    reason=reason,
                    seconds=max(0.0, now - t0),
                    phases=phases,
                    idle_window_s=max(0.0, now - idle_t0) if idle_t0 is not None else 0.0,
                    lease_role_before=LEASE_ROLE_ENGINE,
                    lease_role_after="released",
                    drain_report=drain_report,
                    gpu_idle_detail=gpu_detail,
                    quarantined=quarantined,
                    failed_stage=stage,
                    error=err,
                )
                self.transitions.append(result)
                self._emit(SSH_ELASTIC_TRANSITION_EVENT, result.event())
                return result

            # 1. Drain engine in EnginePool (turn_cut or graceful_drain -> 0 dropped trials)
            try:
                if self.engine_pool is not None and hasattr(self.engine_pool, "drain_engine"):
                    drain_report = self._timed(
                        phases,
                        "drain_engine",
                        lambda: self.engine_pool.drain_engine(
                            engine_id,
                            mode=self.config.drain_mode,
                            timeout_s=self.config.drain_timeout_s,
                            reason=f"elastic_to_trainer:{reason}",
                        ),
                    )
                if self.registry_store is not None:
                    mark_engine_left(
                        self.registry_store,
                        engine_id,
                        reason=f"elastic_to_trainer:{reason}",
                        wall=self.wall,
                    )
            except Exception as exc:  # noqa: BLE001
                return _fail("drain_engine", f"{type(exc).__name__}: {exc}")

            idle_t0 = self.clock()

            # 2. Deterministically stop engine + dual tunnel containers
            if self.engine_control is not None:
                try:
                    ok, detail = self._timed(
                        phases,
                        "stop_engine_containers",
                        lambda: self.engine_control.stop_engine_containers(
                            node, engine_id, timeout_s=self.config.transition_timeout_s
                        ),
                    )
                except Exception as exc:  # noqa: BLE001
                    return _fail("stop_engine_containers", f"{type(exc).__name__}: {exc}")
                if not ok:
                    return _fail("stop_engine_containers", detail)

            # 3. Verify GPU compute processes == 0 and VRAM zeroed
            if self.engine_control is not None:
                try:
                    gpu_ok, gpu_detail = self._timed(
                        phases,
                        "verify_gpu_idle",
                        lambda: self.engine_control.verify_gpu_idle(
                            node,
                            timeout_s=min(60.0, self.config.transition_timeout_s),
                            max_mib=self.config.gpu_idle_max_mib,
                        ),
                    )
                except Exception as exc:  # noqa: BLE001
                    return _fail("verify_gpu_idle", f"{type(exc).__name__}: {exc}")
                if not gpu_ok:
                    return _fail("verify_gpu_idle", gpu_detail)

            # 4. Atomic lease role handoff -> trainer
            if self.leases is not None:
                try:
                    updated = self._timed(
                        phases,
                        "handoff_lease_to_trainer",
                        lambda: self.leases.update_metadata(
                            node,
                            {
                                "purpose": LEASE_ROLE_TRAINER,
                                "preemptible": False,
                                "run_id": self.run_id,
                            },
                        ),
                    )
                except Exception as exc:  # noqa: BLE001
                    return _fail("handoff_lease_to_trainer", f"{type(exc).__name__}: {exc}")
                if not updated:
                    return _fail("handoff_lease_to_trainer", "lease renewal/handoff rejected (lease lost)")

            # 5. Start trainer member / incarnation resume from latest checkpoint
            if self.trainer_control is not None:
                rank = len(self.pool.trainer_nodes())
                ckpt = resume_checkpoint if resume_checkpoint is not None else self._last_resume_checkpoint
                try:
                    container = self._timed(
                        phases,
                        "start_trainer_member",
                        lambda: self.trainer_control.start_trainer_member(
                            node,
                            incarnation=self._incarnation,
                            rank=rank,
                            resume_checkpoint=ckpt,
                            timeout_s=self.config.transition_timeout_s,
                        ),
                    )
                    self._trainer_containers[node_name] = str(container)
                except Exception as exc:  # noqa: BLE001
                    return _fail("start_trainer_member", f"{type(exc).__name__}: {exc}", cleanup_trainer=True)
            else:
                from .ssh_trainer_island import container_name as trainer_container_name

                container = trainer_container_name(
                    self.run_id, self.island, self._incarnation, len(self.pool.trainer_nodes())
                )
                self._trainer_containers[node_name] = container

            self._incarnation += 1
            now = self.clock()
            conv.role = Role.TRAINER
            if self.scheduler is not None:
                self.scheduler.mark_conversion(at=now, nodes=[node_name])

            result = SshTransitionResult(
                node=node_name,
                direction=DIRECTION_ROLLOUT_TO_TRAINER,
                ok=True,
                reason=reason,
                seconds=max(0.0, now - t0),
                phases=phases,
                idle_window_s=max(0.0, now - idle_t0),
                lease_role_before=LEASE_ROLE_ENGINE,
                lease_role_after=LEASE_ROLE_TRAINER,
                drain_report=drain_report,
                gpu_idle_detail=gpu_detail,
                container_name=container,
            )
            self.transitions.append(result)
            self._emit(SSH_ELASTIC_TRANSITION_EVENT, result.event())
            return result

    def convert_trainer_to_rollout(
        self,
        node_name: str,
        *,
        published_version: int,
        expected_checksum: str | None = None,
        reason: str = "backlog_scale_down",
        force: bool = False,
    ) -> SshTransitionResult:
        """Execute lossless ``trainer -> rollout`` transition on SSH node ``node_name``."""
        with self._lock:
            node, conv, engine_id = self._require_runtime(node_name)
            assert self.pool is not None
            if self._is_quarantined(node_name):
                raise SshElasticError(f"node {node_name} is quarantined")
            if conv.role is not Role.TRAINER:
                raise ConversionError(
                    f"node {node_name}: trainer -> rollout requires role trainer, got {conv.role.value}"
                )
            if not force and len(self.pool.trainer_nodes()) - 1 < self.config.min_trainers:
                raise SshElasticError(
                    f"node {node_name}: releasing trainer leaves fewer than min_trainers={self.config.min_trainers}"
                )

            t0 = self.clock()
            idle_t0: float | None = None
            phases: dict[str, float] = {}
            gpu_detail = ""
            actual_checksum: str | None = None
            resolved_expected = expected_checksum
            manifest: Mapping[str, Any] | None = None
            conv.role = Role.TO_ROLLOUT

            def _fail(
                stage: str,
                err: str,
                *,
                cleanup_engine: bool = False,
                cleanup_trainer: bool = True,
            ) -> SshTransitionResult:
                quarantined = self._quarantine_fault(
                    node,
                    conv,
                    engine_id,
                    stage=stage,
                    reason=err,
                    cleanup_engine=cleanup_engine,
                    cleanup_trainer=cleanup_trainer,
                )
                now = self.clock()
                result = SshTransitionResult(
                    node=node_name,
                    direction=DIRECTION_TRAINER_TO_ROLLOUT,
                    ok=False,
                    reason=reason,
                    seconds=max(0.0, now - t0),
                    phases=phases,
                    idle_window_s=max(0.0, now - idle_t0) if idle_t0 is not None else 0.0,
                    lease_role_before=LEASE_ROLE_TRAINER,
                    lease_role_after="released",
                    gpu_idle_detail=gpu_detail,
                    policy_version=published_version,
                    policy_checksum=actual_checksum,
                    expected_checksum=resolved_expected,
                    quarantined=quarantined,
                    failed_stage=stage,
                    error=err,
                )
                self.transitions.append(result)
                self._emit(SSH_ELASTIC_TRANSITION_EVENT, result.event())
                return result

            # 1. Wait for safe trainer step/checkpoint cut-point
            if self.trainer_control is not None:
                try:
                    cut_info = self._timed(
                        phases,
                        "wait_trainer_cut_point",
                        lambda: self.trainer_control.wait_safe_cut_point(
                            node, timeout_s=self.config.transition_timeout_s
                        ),
                    )
                    if isinstance(cut_info, Mapping):
                        if cut_info.get("checkpoint"):
                            self._last_resume_checkpoint = str(cut_info["checkpoint"])
                        if resolved_expected is None and cut_info.get("published_checksum"):
                            resolved_expected = str(cut_info["published_checksum"])
                except Exception as exc:  # noqa: BLE001
                    return _fail("wait_trainer_cut_point", f"{type(exc).__name__}: {exc}")

            idle_t0 = self.clock()

            # 2. Gracefully & deterministically stop trainer container on releasing node
            container = self._trainer_containers.get(node_name)
            if self.trainer_control is not None:
                if not container:
                    from .ssh_trainer_island import container_name as trainer_container_name

                    container = trainer_container_name(self.run_id, self.island, self._incarnation, 0)
                try:
                    ok, detail = self._timed(
                        phases,
                        "stop_trainer_container",
                        lambda: self.trainer_control.stop_trainer_member(
                            node, container=container, timeout_s=self.config.transition_timeout_s
                        ),
                    )
                except Exception as exc:  # noqa: BLE001
                    return _fail("stop_trainer_container", f"{type(exc).__name__}: {exc}")
                if not ok:
                    return _fail("stop_trainer_container", detail)
                self._trainer_containers.pop(node_name, None)

            # 3. Verify GPU VRAM zeroing & 0 compute processes
            if self.engine_control is not None:
                try:
                    gpu_ok, gpu_detail = self._timed(
                        phases,
                        "verify_gpu_idle",
                        lambda: self.engine_control.verify_gpu_idle(
                            node,
                            timeout_s=min(60.0, self.config.transition_timeout_s),
                            max_mib=self.config.gpu_idle_max_mib,
                        ),
                    )
                except Exception as exc:  # noqa: BLE001
                    return _fail("verify_gpu_idle", f"{type(exc).__name__}: {exc}")
                if not gpu_ok:
                    return _fail("verify_gpu_idle", gpu_detail)

            # 4. Atomic lease role handoff -> engine
            if self.leases is not None:
                try:
                    updated = self._timed(
                        phases,
                        "handoff_lease_to_engine",
                        lambda: self.leases.update_metadata(
                            node,
                            {
                                "purpose": LEASE_ROLE_ENGINE,
                                "preemptible": True,
                                "engine_id": engine_id,
                                "run_id": self.run_id,
                            },
                        ),
                    )
                except Exception as exc:  # noqa: BLE001
                    return _fail("handoff_lease_to_engine", f"{type(exc).__name__}: {exc}")
                if not updated:
                    return _fail("handoff_lease_to_engine", "lease renewal/handoff rejected (lease lost)")

            # 5. Start inference engine agent + tunnels deterministically
            if self.engine_control is not None:
                try:
                    ok, detail = self._timed(
                        phases,
                        "start_engine_containers",
                        lambda: self.engine_control.start_engine_containers(
                            node, engine_id, timeout_s=self.config.transition_timeout_s
                        ),
                    )
                except Exception as exc:  # noqa: BLE001
                    return _fail(
                        "start_engine_containers",
                        f"{type(exc).__name__}: {exc}",
                        cleanup_engine=True,
                        cleanup_trainer=False,
                    )
                if not ok:
                    return _fail(
                        "start_engine_containers",
                        detail,
                        cleanup_engine=True,
                        cleanup_trainer=False,
                    )

            # 6. Load latest published policy version and validate checksum against manifest
            try:
                resolved_expected, manifest = self._resolve_manifest_checksum(
                    published_version, resolved_expected
                )
            except Exception as exc:  # noqa: BLE001
                return _fail(
                    "verify_policy_checksum",
                    f"{type(exc).__name__}: {exc}",
                    cleanup_engine=True,
                    cleanup_trainer=False,
                )

            if self.engine_control is not None:
                try:
                    actual_checksum = self._timed(
                        phases,
                        "verify_policy_checksum",
                        lambda: self.engine_control.load_published_policy(
                            node,
                            engine_id,
                            published_version,
                            manifest=manifest,
                            timeout_s=self.config.transition_timeout_s,
                        ),
                    )
                except Exception as exc:  # noqa: BLE001
                    return _fail(
                        "verify_policy_checksum",
                        f"{type(exc).__name__}: {exc}",
                        cleanup_engine=True,
                        cleanup_trainer=False,
                    )
                if resolved_expected is not None and actual_checksum != resolved_expected:
                    return _fail(
                        "verify_policy_checksum",
                        f"published policy checksum mismatch for version {published_version}: "
                        f"engine reported {actual_checksum!r} != expected {resolved_expected!r}",
                        cleanup_engine=True,
                        cleanup_trainer=False,
                    )

            # 7. Admit / register engine UP in EnginePool / EngineRegistry
            if self.engine_control is not None:
                try:
                    self._timed(
                        phases,
                        "register_engine_up",
                        lambda: self.engine_control.register_engine_up(
                            node,
                            engine_id,
                            version=published_version,
                            checksum=actual_checksum,
                        ),
                    )
                except Exception as exc:  # noqa: BLE001
                    return _fail(
                        "register_engine_up",
                        f"{type(exc).__name__}: {exc}",
                        cleanup_engine=True,
                        cleanup_trainer=False,
                    )
            elif self.engine_pool is not None and hasattr(self.engine_pool, "mark_up"):
                try:
                    self._timed(
                        phases,
                        "register_engine_up",
                        lambda: self.engine_pool.mark_up(engine_id),
                    )
                except Exception as exc:  # noqa: BLE001
                    return _fail(
                        "register_engine_up",
                        f"{type(exc).__name__}: {exc}",
                        cleanup_engine=True,
                        cleanup_trainer=False,
                    )

            now = self.clock()
            conv.role = Role.ROLLOUT
            if self.scheduler is not None:
                self.scheduler.mark_conversion(at=now, nodes=[node_name])

            result = SshTransitionResult(
                node=node_name,
                direction=DIRECTION_TRAINER_TO_ROLLOUT,
                ok=True,
                reason=reason,
                seconds=max(0.0, now - t0),
                phases=phases,
                idle_window_s=max(0.0, now - idle_t0),
                lease_role_before=LEASE_ROLE_TRAINER,
                lease_role_after=LEASE_ROLE_ENGINE,
                gpu_idle_detail=gpu_detail,
                policy_version=published_version,
                policy_checksum=actual_checksum,
                expected_checksum=resolved_expected,
                container_name=f"yeto-engine-{engine_id}",
            )
            self.transitions.append(result)
            self._emit(SSH_ELASTIC_TRANSITION_EVENT, result.event())
            return result

    def step(
        self,
        backlog: BacklogStats,
        *,
        published_version: int | None = None,
        expected_checksum: str | None = None,
    ) -> list[SshTransitionResult]:
        """Evaluate the hysteresis scheduler on ``backlog`` and execute any decided
        ``rollout <-> trainer`` conversions."""
        if self.scheduler is None:
            raise SshElasticError("SshConvertibleBackend has no runtime pool/scheduler configured")
        decision = self.scheduler.decide(backlog)
        results: list[SshTransitionResult] = []
        for name in decision.to_trainer:
            results.append(
                self.convert_rollout_to_trainer(name, reason=decision.note or "backlog_scale_up")
            )
        for name in decision.to_rollout:
            if published_version is None:
                raise ConversionError("trainer -> rollout requires published_version")
            results.append(
                self.convert_trainer_to_rollout(
                    name,
                    published_version=published_version,
                    expected_checksum=expected_checksum,
                    reason=decision.note or "backlog_scale_down",
                    force=backlog.data_ended,
                )
            )
        return results

    def topology_summary(self) -> dict[str, Any]:
        """Current live ``<T>T<R>R`` topology snapshot and metrics."""
        if self.pool is None:
            return {"trainers": 0, "rollout": 0, "quarantined": len(self._quarantined), "ratio": "0T0R"}
        trainers = self.pool.trainer_nodes()
        rollout = self.pool.doing_rollout()
        return {
            "trainers": len(trainers),
            "rollout": len(rollout),
            "trainer_nodes": sorted(trainers),
            "rollout_nodes": sorted(rollout),
            "quarantined_nodes": sorted(self._quarantined),
            "ratio": f"{len(trainers)}T{len(rollout)}R",
            "metrics": self.scheduler.metrics() if self.scheduler is not None else self.pool.idle_metrics(),
        }

    # Internal ConversionPort hooks for ConvertibleNode compatibility
    def _port_stop_requests(self, node_name: str) -> None:
        engine_id = self._engine_id_of[node_name]
        if self.engine_pool is not None and hasattr(self.engine_pool, "drain_engine"):
            self.engine_pool.drain_engine(
                engine_id, mode=self.config.drain_mode, timeout_s=self.config.drain_timeout_s
            )

    def _port_release_rollout(self, node_name: str) -> None:
        node = self._node_by_name[node_name]
        engine_id = self._engine_id_of[node_name]
        if self.engine_control is not None:
            ok, detail = self.engine_control.stop_engine_containers(
                node, engine_id, timeout_s=self.config.transition_timeout_s
            )
            if not ok:
                raise ConversionError(detail)
            gpu_ok, gpu_detail = self.engine_control.verify_gpu_idle(
                node, timeout_s=min(60.0, self.config.transition_timeout_s), max_mib=self.config.gpu_idle_max_mib
            )
            if not gpu_ok:
                raise ConversionError(gpu_detail)

    def _port_onload_trainer(self, node_name: str) -> None:
        node = self._node_by_name[node_name]
        if self.leases is not None:
            if not self.leases.update_metadata(
                node, {"purpose": LEASE_ROLE_TRAINER, "preemptible": False, "run_id": self.run_id}
            ):
                raise ConversionError("lease handoff to trainer failed")
        if self.trainer_control is not None:
            cname = self.trainer_control.start_trainer_member(
                node,
                incarnation=self._incarnation,
                rank=0,
                resume_checkpoint=self._last_resume_checkpoint,
                timeout_s=self.config.transition_timeout_s,
            )
            self._trainer_containers[node_name] = str(cname)
            self._incarnation += 1

    def _port_offload_trainer(self, node_name: str) -> None:
        node = self._node_by_name[node_name]
        if self.trainer_control is not None:
            self.trainer_control.wait_safe_cut_point(node, timeout_s=self.config.transition_timeout_s)
            cname = self._trainer_containers.pop(node_name, f"yeto-{self.run_id}-{self.island}-inc0-r0")
            ok, detail = self.trainer_control.stop_trainer_member(
                node, container=cname, timeout_s=self.config.transition_timeout_s
            )
            if not ok:
                raise ConversionError(detail)
        if self.engine_control is not None:
            gpu_ok, gpu_detail = self.engine_control.verify_gpu_idle(
                node, timeout_s=min(60.0, self.config.transition_timeout_s), max_mib=self.config.gpu_idle_max_mib
            )
            if not gpu_ok:
                raise ConversionError(gpu_detail)

    def _port_resume_rollout(self, node_name: str, version: int) -> str | None:
        node = self._node_by_name[node_name]
        engine_id = self._engine_id_of[node_name]
        if self.leases is not None:
            if not self.leases.update_metadata(
                node,
                {
                    "purpose": LEASE_ROLE_ENGINE,
                    "preemptible": True,
                    "engine_id": engine_id,
                    "run_id": self.run_id,
                },
            ):
                raise ConversionError("lease handoff to engine failed")
        if self.engine_control is not None:
            ok, detail = self.engine_control.start_engine_containers(
                node, engine_id, timeout_s=self.config.transition_timeout_s
            )
            if not ok:
                raise ConversionError(detail)
            return self.engine_control.load_published_policy(
                node, engine_id, version, timeout_s=self.config.transition_timeout_s
            )
        return None

    def _port_accept_requests(self, node_name: str) -> None:
        node = self._node_by_name[node_name]
        engine_id = self._engine_id_of[node_name]
        if self.engine_control is not None:
            self.engine_control.register_engine_up(node, engine_id, version=0)
        elif self.engine_pool is not None and hasattr(self.engine_pool, "mark_up"):
            self.engine_pool.mark_up(engine_id)


class SshConvertibleIslands:
    """``TrainerIslands`` adapter wiring :class:`SshConvertibleBackend` into
    :class:`~yeto.rl.engine.trainer_remote.RemoteTrainerLifecycle` for live
    ``trainer_loop`` runs.

    Every ``launch()`` drives :meth:`SshConvertibleBackend.convert_rollout_to_trainer`
    (``EnginePool.drain_engine``, deterministic engine container stop, GPU VRAM
    zeroing verification, atomic ``NodeLeases`` handoff ``engine -> trainer``,
    trainer container launch) before issuing the incarnation command; every
    ``release()`` drives :meth:`SshConvertibleBackend.convert_trainer_to_rollout`
    (safe cut-point, deterministic trainer stop, GPU VRAM zeroing verification,
    atomic lease handoff ``trainer -> engine``, deterministic engine start,
    published policy checksum validation against ``LATEST.json``, and
    ``EnginePool`` ``UP`` re-admission).
    """

    def __init__(
        self,
        inner: ConvertibleIslands,
        backend: SshConvertibleBackend,
        *,
        island_to_node: Mapping[str, str],
        node_to_island: Mapping[str, str],
        direct_control: bool = False,
    ) -> None:
        self.inner = inner
        self.backend = backend
        self.island_to_node = dict(island_to_node)
        self.node_to_island = dict(node_to_island)
        self.direct_control = bool(direct_control)

    @property
    def nodes(self) -> Sequence[NodeProfile]:
        return self.inner.nodes

    @property
    def pending(self) -> Any:
        return self.inner.pending

    @pending.setter
    def pending(self, value: Any) -> None:
        self.inner.pending = value

    def set_record(self, record: Callable[..., None]) -> None:
        self.inner.record = record

        def _emit_to_journal(event_name: str, payload: Mapping[str, Any]) -> None:
            fields = dict(payload)
            tx_id = fields.pop("tx_id", None)
            fields.pop("kind", None)
            record(event_name, tx_id=tx_id, **fields)

        self.backend._emit_cb = _emit_to_journal  # noqa: SLF001

    def plan(self) -> Any:
        from dataclasses import replace
        from yeto.rl.engine.convertible import select_group
        from yeto.rl.engine.convertible_remote import ROLLOUT

        statuses = self.inner.statuses()
        rolling = [
            n
            for n in self.inner.nodes
            if self.inner._alive(statuses.get(n.name))  # noqa: SLF001
            and statuses[n.name].get("role") == ROLLOUT
            and not self.backend._is_quarantined(self.island_to_node.get(n.name, n.name))  # noqa: SLF001
        ]
        candidates = [
            replace(
                n,
                inflight=statuses[n.name].get("inflight"),
                capacity=statuses[n.name].get("capacity"),
            )
            for n in rolling
        ]
        floor_rollout = max(1, int(self.backend.config.min_rollout_nodes))
        return select_group(
            candidates,
            self.inner.needs,
            group_size=self.inner.group_size,
            rollout_nodes=[n.name for n in rolling],
            min_rollout_nodes=floor_rollout,
        )

    def data_ended(self) -> bool:
        return self.inner.data_ended()

    def _latest_release_info(self) -> tuple[int, str | None]:
        version = 0
        expected_checksum: str | None = None
        raw = self.inner.files.read("policy-releases/LATEST.json")
        if raw:
            try:
                doc = json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))
                if isinstance(doc, Mapping):
                    if doc.get("version") is not None:
                        version = int(doc["version"])
                    expected_checksum = doc.get("engine_checksum") or doc.get("sha256")
            except (ValueError, TypeError):
                pass
        return version, expected_checksum

    def _reported_rollout_checksum(self, island_name: str, incarnation: int) -> str | None:
        """Read the policy checksum actually reported by the remote convertible node
        (from its ``to_rollout`` event or live ``status.json``), never echoing the manifest."""
        for rec in reversed(self.inner.node_events(island_name)):
            if (
                rec.get("event") == "node_conversion"
                and rec.get("direction") == "to_rollout"
                and int(rec.get("incarnation", -1)) == incarnation
            ):
                chk = rec.get("policy_checksum") or rec.get("checksum") or rec.get("sha256")
                if chk:
                    return str(chk)
        status = self.inner.statuses().get(island_name)
        if isinstance(status, Mapping):
            chk = status.get("policy_checksum") or status.get("engine_checksum") or status.get("sha256")
            if chk:
                return str(chk)
        return None

    def launch(self, incarnation: int, resume_from: CutRef | None) -> Any:
        selection = self.inner.pending or self.plan()
        if not selection.group:
            raise RemoteTrainerError(
                f"no convertible SSH node for incarnation {incarnation}: {selection.note}"
            )
        island_name = selection.group[0]
        inv_node = self.island_to_node.get(island_name, island_name)
        ckpt = None if resume_from is None else resume_from.cut_id

        if self.direct_control:
            try:
                res = self.backend.convert_rollout_to_trainer(
                    inv_node,
                    reason=f"incarnation:{incarnation}",
                    resume_checkpoint=ckpt,
                )
            except (SshElasticError, ConversionError, LastRolloutNodeError) as exc:
                raise RemoteTrainerError(
                    f"SSH rollout -> trainer failed on {inv_node}: {exc}"
                ) from exc
            if not res.ok:
                raise RemoteTrainerError(
                    f"SSH rollout -> trainer failed on {inv_node} at {res.failed_stage}: {res.error}"
                )
            self.inner.pending = selection
            return self.inner.launch(incarnation, resume_from)

        # Channel-driven ConvertibleIslands mode: validate floor, fabric_group, and lease
        # ownership first, hand off the NodeLeases metadata atomically, then deliver
        # TO_TRAINER via NodeCommandWriter so the remote ConvertibleNodeAgent executes its
        # local container transition cleanly without premature container termination.
        try:
            node, conv, engine_id = self.backend._require_runtime(inv_node)  # noqa: SLF001
            assert self.backend.pool is not None
            if self.backend._is_quarantined(inv_node):  # noqa: SLF001
                raise SshElasticError(f"node {inv_node} is quarantined")
            floor_rollout = max(1, int(self.backend.config.min_rollout_nodes))
            self.backend.pool.check_conversion([inv_node], min_rollout_nodes=floor_rollout)
            self.backend._check_fabric_group_for_trainer(node)  # noqa: SLF001
            if self.backend.leases is not None:
                acq = self.backend.leases.acquire(
                    node,
                    metadata={"purpose": LEASE_ROLE_ENGINE, "engine_id": engine_id, "run_id": self.backend.run_id},
                )
                if not acq.ok:
                    raise SshElasticError(
                        f"node {inv_node}: lease held by {acq.holder} (blocked={acq.blocked})"
                    )
                if not self.backend.leases.update_metadata(
                    node,
                    {"purpose": LEASE_ROLE_TRAINER, "preemptible": False, "run_id": self.backend.run_id},
                ):
                    raise SshElasticError(f"node {inv_node}: lease handoff to trainer rejected")
        except (SshElasticError, ConversionError, LastRolloutNodeError) as exc:
            raise RemoteTrainerError(
                f"SSH rollout -> trainer failed on {inv_node}: {exc}"
            ) from exc

        self.inner.pending = selection
        job = self.inner.launch(incarnation, resume_from)
        conv.role = Role.TRAINER
        if self.backend.scheduler is not None:
            self.backend.scheduler.mark_conversion(at=self.backend.clock(), nodes=[inv_node])
        return job

    def events(self, job: Any) -> list[Mapping[str, Any]]:
        return self.inner.events(job)

    def alive(self, job: Any) -> bool:
        return self.inner.alive(job)

    def release(self, job: Any) -> bool:
        inv_node = self.island_to_node.get(job.node, job.node)
        version, expected_checksum = self._latest_release_info()

        if self.direct_control:
            try:
                res = self.backend.convert_trainer_to_rollout(
                    inv_node,
                    published_version=version,
                    expected_checksum=expected_checksum,
                    reason=f"release:{job.incarnation}",
                    force=True,
                )
            except (SshElasticError, ConversionError, LastRolloutNodeError) as exc:
                self.backend._emit(  # noqa: SLF001
                    SSH_ELASTIC_TRANSITION_EVENT,
                    {
                        "node": inv_node,
                        "direction": DIRECTION_TRAINER_TO_ROLLOUT,
                        "ok": False,
                        "reason": f"release:{job.incarnation}",
                        "failed_stage": "release",
                        "error": str(exc),
                    },
                )
                return False
            return bool(res.ok)

        # Channel-driven ConvertibleIslands mode: wait for the remote node's to_rollout
        # event, validate its actually reported policy checksum against LATEST.json
        # (fail-closed: never echo the manifest), then atomically return lease metadata.
        try:
            node, conv, engine_id = self.backend._require_runtime(inv_node)  # noqa: SLF001
        except (SshElasticError, ConversionError, LastRolloutNodeError) as exc:
            self.backend._emit(  # noqa: SLF001
                SSH_ELASTIC_TRANSITION_EVENT,
                {
                    "node": inv_node,
                    "direction": DIRECTION_TRAINER_TO_ROLLOUT,
                    "ok": False,
                    "reason": f"release:{job.incarnation}",
                    "failed_stage": "release",
                    "error": str(exc),
                },
            )
            return False

        returned = self.inner.release(job)
        if not returned:
            self.backend._quarantine_fault(  # noqa: SLF001
                node,
                conv,
                engine_id,
                stage="release_timeout",
                reason=f"node {job.node} did not complete to_rollout for incarnation {job.incarnation}",
                cleanup_engine=False,
                cleanup_trainer=False,
            )
            return False

        reported_checksum = self._reported_rollout_checksum(job.node, job.incarnation)
        if expected_checksum is not None and reported_checksum != expected_checksum:
            self.backend._quarantine_fault(  # noqa: SLF001
                node,
                conv,
                engine_id,
                stage="verify_policy_checksum",
                reason=(
                    f"channel node {job.node} reported policy checksum {reported_checksum!r} "
                    f"!= expected {expected_checksum!r} for version {version}"
                ),
                cleanup_engine=False,
                cleanup_trainer=False,
            )
            return False

        if self.backend.leases is not None:
            updated = self.backend.leases.update_metadata(
                node,
                {
                    "purpose": LEASE_ROLE_ENGINE,
                    "preemptible": True,
                    "engine_id": engine_id,
                    "run_id": self.backend.run_id,
                },
            )
            if not updated:
                self.backend._quarantine_fault(  # noqa: SLF001
                    node,
                    conv,
                    engine_id,
                    stage="handoff_lease_to_engine",
                    reason="lease handoff back to engine rejected (lease lost)",
                    cleanup_engine=False,
                    cleanup_trainer=False,
                )
                return False

        conv.role = Role.ROLLOUT
        if self.backend.scheduler is not None:
            self.backend.scheduler.mark_conversion(at=self.backend.clock(), nodes=[inv_node])
        self.backend._emit(  # noqa: SLF001
            SSH_ELASTIC_TRANSITION_EVENT,
            {
                "node": inv_node,
                "direction": DIRECTION_TRAINER_TO_ROLLOUT,
                "ok": True,
                "reason": f"release:{job.incarnation}",
                "policy_version": version,
                "policy_checksum": reported_checksum,
                "expected_checksum": expected_checksum,
                "lease_role_before": LEASE_ROLE_TRAINER,
                "lease_role_after": LEASE_ROLE_ENGINE,
            },
        )
        return True

    def release_incarnation(self, incarnation: int) -> bool:
        return self.inner.release_incarnation(incarnation)

    def start_events(self) -> list[Mapping[str, Any]]:
        return list(self.inner.start_events()) + list(self.backend.events)

    def finish(self) -> None:
        try:
            self.inner.finish()
        finally:
            if self.backend.leases is not None:
                try:
                    self.backend.leases.stop_keeper()
                except Exception:  # noqa: BLE001
                    pass
                self.backend.leases.release_all()


class SshConvertibleGate:
    """``TrainerScheduler`` decorator wiring :class:`SshConvertibleBackend`'s
    hysteresis watermarks, ``min_dwell_s`` anti-oscillation cooldown, and
    unconditional ``rollout_capable_nodes >= 1`` refusal into ``TrainerLoop.tick()``.

    Note: ``TrainerLoop`` manages one convertible :class:`RemoteTrainerLifecycle`
    slot (``0T -> 1T`` in an all-convertible pool, or permanent ``1T + 1 convertible
    = 2T3R``). Multi-convertible-slot scaling (``max_trainers >= 2`` convertible
    nodes converted simultaneously) is orchestrated directly via
    :class:`SshConvertibleBackend` + :class:`ConversionScheduler`.
    """

    def __init__(
        self,
        inner: Any,
        islands: SshConvertibleIslands,
        backend: SshConvertibleBackend,
    ) -> None:
        self.inner = inner
        self.islands = islands
        self.backend = backend

    def decide(
        self,
        backlog: Any,
        lifecycle_state: LifecycleState,
        prices: Mapping[str, float] | None = None,
    ) -> Decision:
        sched = self.backend.scheduler
        if sched is not None:
            conv_dec = sched.decide(backlog, prices)
            if conv_dec.to_trainer:
                inv_node = conv_dec.to_trainer[0]
                island_name = self.islands.node_to_island.get(inv_node, inv_node)
                selection = self.islands.plan()
                if selection.group and island_name in selection.group:
                    self.islands.pending = selection
                else:
                    from yeto.rl.engine.convertible import Selection

                    self.islands.pending = Selection(
                        group=(island_name,),
                        ranking=selection.ranking,
                        refused=selection.refused,
                        lost_capacity=conv_dec.lost_capacity,
                        note=conv_dec.note,
                    )
                if lifecycle_state in (LifecycleState.COLD, LifecycleState.STOPPED):
                    return Start()
                return Hold()
            if conv_dec.to_rollout:
                if lifecycle_state is LifecycleState.TRAINING:
                    reason = LeaveReason.FINISHED if backlog.data_ended else LeaveReason.STOPPED
                    return Stop(reason=reason)
                return Hold()
            if conv_dec.note.startswith("hold:") or sched._uses_hysteresis():  # noqa: SLF001
                return Hold()
        decision = self.inner.decide(backlog, lifecycle_state, prices)
        if not isinstance(decision, Start):
            return decision
        selection = self.islands.plan()
        if not selection.group:
            self.islands.inner._journal("hold", selection=selection, batches=backlog.batches)  # noqa: SLF001
            return Hold()
        self.islands.pending = selection
        return decision

    def restore(self, records: Iterable[Mapping[str, Any]]) -> bool:
        restore = getattr(self.inner, "restore", None)
        return bool(restore(records)) if callable(restore) else False

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


__all__ = [
    "DIRECTION_ROLLOUT_TO_TRAINER",
    "DIRECTION_TRAINER_TO_ROLLOUT",
    "DRAIN_MODE_GRACEFUL",
    "DRAIN_MODE_TURN_CUT",
    "DefaultSshEngineControl",
    "DefaultSshTrainerControl",
    "LEASE_ROLE_ENGINE",
    "LEASE_ROLE_TRAINER",
    "SSH_ELASTIC_QUARANTINED_EVENT",
    "SSH_ELASTIC_REFUSED_EVENT",
    "SSH_ELASTIC_TRANSITION_EVENT",
    "SSH_PARAMETER_SOURCE_DOMAIN",
    "SshConvertibleBackend",
    "SshConvertibleGate",
    "SshConvertibleIslands",
    "SshElasticConfig",
    "SshElasticError",
    "SshEngineControl",
    "SshNodeConversionPort",
    "SshTrainerControl",
    "SshTransitionResult",
    "check_ssh_elastic_nodes",
    "ssh_elastic_config_from_args",
    "validate_ssh_elastic_nodes",
]
