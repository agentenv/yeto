"""Miles wiring of the ports full-parameter sync.

``island_entry`` stores one :class:`FullParameterSyncConfig` on the Miles
args; :func:`build_full_parameter_sync` turns it into the engine-neutral
:class:`~yeto.rl.engine.full_parameter_sync.FullParameterSync` over one
:class:`MilesFullParameterRoleStream` per trainable role.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from yeto.rl.adapters.miles.ext_args import ext_attr
from yeto.rl.adapters.miles.full_parameter.role_stream import (
    MilesFullParameterRoleStream,
    RoleStreamConfig,
)
from yeto.rl.engine.full_parameter_sync import (
    FullParameterPolicyState,
    FullParameterSync,
    FullParameterSyncProfile,
    RolePairing,
)
from yeto.rl.engine.shape_free_layout import (
    LAYOUT_MODES,
    LAYOUT_SHAPE_BOUND,
    LAYOUT_SHAPE_FREE,
    Granularity,
)
from yeto.rl.trajectory_evidence import (
    TrajectoryBatchEvidence,
    read_trajectory_batch_evidence,
    trajectory_batch_evidence_path,
)

CONFIG_ATTRIBUTE = "yeto_rl_full_parameter_config"


@dataclass(frozen=True)
class FullParameterSyncConfig:
    """Every trainable role's stream config, actor first, plus the profile kind."""

    roles: tuple[RoleStreamConfig, ...]
    sweep: bool = False
    # Lead cap (``--sweep-max-local-rounds-ahead``); None = off.
    # Island-local: not part of the session contract or the syncer profile.
    max_local_rounds_ahead: int | None = None
    # Layout mode (``shape-bound`` default for zero drift; ``shape-free`` for
    # heterogeneous parallel shapes across trainer islands).
    layout_mode: str = LAYOUT_SHAPE_BOUND
    granularity: Granularity | None = None

    def __post_init__(self) -> None:
        if self.layout_mode not in LAYOUT_MODES:
            raise ValueError(
                f"full-parameter layout_mode must be one of {LAYOUT_MODES}, got {self.layout_mode!r}"
            )
        if self.granularity is not None and not isinstance(self.granularity, Granularity):
            raise TypeError(
                f"full-parameter granularity must be a Granularity or None, got {type(self.granularity).__name__}"
            )
        if self.layout_mode == LAYOUT_SHAPE_BOUND and self.granularity is not None:
            raise ValueError("shape-free granularity requires layout_mode='shape-free'")
        role_granularities = [role.shape_free for role in self.roles if role.shape_free is not None]
        unique = set(role_granularities)
        if len(unique) > 1:
            raise ValueError(f"roles disagree on shape-free granularity: {sorted(unique, key=repr)}")
        if role_granularities and len(role_granularities) != len(self.roles) and self.layout_mode == LAYOUT_SHAPE_BOUND:
            raise ValueError("all roles in a full-parameter session must share the same layout mode")
        if self.granularity is not None and unique and next(iter(unique)) != self.granularity:
            raise ValueError(
                f"session granularity {self.granularity} disagrees with role granularity {next(iter(unique))}"
            )
        self.profile()

    @property
    def effective_layout_mode(self) -> str:
        if self.layout_mode == LAYOUT_SHAPE_FREE or any(r.shape_free is not None for r in self.roles):
            return LAYOUT_SHAPE_FREE
        return LAYOUT_SHAPE_BOUND

    @property
    def effective_granularity(self) -> Granularity | None:
        if self.effective_layout_mode != LAYOUT_SHAPE_FREE:
            return None
        if self.granularity is not None:
            return self.granularity
        for role in self.roles:
            if role.shape_free is not None:
                return role.shape_free
        return Granularity()

    def profile(self) -> FullParameterSyncProfile:
        return FullParameterSyncProfile.from_configs(
            self.by_role(), sweep=self.sweep, max_local_rounds_ahead=self.max_local_rounds_ahead)

    def by_role(self) -> dict[str, RoleStreamConfig]:
        return {config.role: config for config in self.roles}


def read_round_evidence(args: Any, rollout_id: int) -> TrajectoryBatchEvidence:
    """The immutable trajectory evidence Miles persisted for ``rollout_id``."""

    directory = ext_attr(args, "rl_trajectory_evidence_dir", None)
    if type(directory) is not str:
        raise RuntimeError("Miles trajectory evidence directory is unavailable")
    path = trajectory_batch_evidence_path(directory, rollout_id)
    if not path.exists():
        raise RuntimeError("Miles did not persist this rollout's trajectory evidence")
    evidence = read_trajectory_batch_evidence(path)
    if evidence.rollout_id != rollout_id:
        raise RuntimeError("trajectory evidence rollout identity changed")
    return evidence


def build_full_parameter_sync(
    miles_args: Any, *, runner: Any, groups: Mapping[str, Any]
) -> FullParameterSync:
    config = getattr(miles_args, CONFIG_ATTRIBUTE, None)
    if not isinstance(config, FullParameterSyncConfig):
        raise TypeError("Miles full-parameter sync configuration is missing")
    configs = config.by_role()
    granularity = config.effective_granularity
    streams = {
        role: MilesFullParameterRoleStream(
            stream
            if granularity is None or stream.shape_free is not None
            else replace(stream, shape_free=granularity)
        )
        for role, stream in configs.items()
    }
    pairing = RolePairing(streams, config.profile())
    return FullParameterSync(
        pairing,
        groups=groups,
        run=runner.run,
        trajectories=lambda rollout_id: read_round_evidence(miles_args, rollout_id),
    )


class MilesFullParameterPolicyState(FullParameterPolicyState):
    """``PolicyState`` of a Miles full-parameter island: the actor stream's cut
    (:class:`~yeto.rl.engine.full_parameter_sync.FullParameterPolicyState`)."""
