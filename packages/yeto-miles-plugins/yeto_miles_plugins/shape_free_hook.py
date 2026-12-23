"""Upstream Miles extension hook for shape-free full-parameter Decoupled DiLoCo.

Inspects each Megatron rank's local trainable parameters (global layer/expert
names, ``partition_dim``, packed ``partition_sizes`` such as GatedDeltaNet /
Mamba ``in_proj`` and ``conv1d``, and ``expert`` / ``allreduce=False`` flags)
and emits engine-neutral :class:`yeto.rl.engine.shape_free_layout.RankParameters`.

This module is standalone and compatible with ``packages/yeto-miles-plugins/``
so upstream Miles trainer groups can invoke it via ``TrainGroup.run_plugin``
without hard-forking Miles core transport code:

* :func:`collect_rank_parameters` — inspects one rank's local trainable
  parameters and parallel coordinates, failing closed if ``ETP != 1`` or if
  packed ``partition_sizes`` are inconsistent;
* :func:`build_shape_free_plan` — builds the island's :class:`ShapeFreePlan`
  using :func:`yeto.rl.engine.shape_free_layout.plan_shape_free_layout`;
* :func:`export_rank_fragments` / :func:`apply_rank_fragments` /
  :func:`apply_merged_fragments` — bit-exact FP32 owner fragment slicing and
  island-local write-back to every holder (owner, DP replicas, and cross-TP
  holders of replicated dense parameters);
* :func:`reassemble_global_tensors` — exact inverse of Megatron's TP/PP/EP
  parameter sharding (including packed ``partition_sizes``) for verification
  and cross-shape round-trip tests.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    from yeto.rl.engine.shape_free_layout import (
        Granularity,
        LocalParameter,
        OwnedFragment,
        RankParameters,
        ShapeFreePlan,
    )


def _sf() -> Any:
    import yeto.rl.engine.shape_free_layout as sf

    return sf


def _expert_of(name: str) -> Any:
    from yeto.rl.moe_layout import expert_of

    return expert_of(name)


def _np() -> Any:
    import numpy as np

    return np

PLUGIN_NAME = "shape_free_diloco"
PLUGIN_VERSION = "1"
PLUGIN_CAPABILITY = "shape_free_layout"
PLUGIN_MODULE = "yeto_miles_plugins.shape_free_hook"

COLLECT_RANK_PARAMETERS = f"{PLUGIN_MODULE}.collect_rank_parameters"
INSTALL_OWNER_MAP = f"{PLUGIN_MODULE}.install_owner_map"
EXPORT_SHAPE_FREE_FRAGMENTS = f"{PLUGIN_MODULE}.export_shape_free_fragments"
APPLY_SHAPE_FREE_FRAGMENTS = f"{PLUGIN_MODULE}.apply_shape_free_fragments"

_ACTOR_STATE_ATTR = "_yeto_shape_free_state"

_LOCAL_LAYER_RE = re.compile(r"((?:^|\.)(?:decoder|mtp)\.layers\.)(\d+)(\.)")
_LOCAL_EXPERT_WEIGHT_RE = re.compile(r"(\.experts\.(?:[^.]+\.)*weight)(\d+)\Z")
_LOCAL_EXPERT_INDEX_RE = re.compile(r"(\.local_experts\.)(\d+)(\.)")


@dataclass(frozen=True)
class RankParallelCoordinates:
    """Megatron parallel topology and replica rank groups for one trainer rank."""

    global_rank: int
    tp_rank: int
    tp_size: int
    pp_rank: int = 0
    pp_size: int = 1
    ep_rank: int = 0
    ep_size: int = 1
    cp_rank: int = 0
    cp_size: int = 1
    dp_rank: int = 0
    dp_size: int = 1
    etp_size: int = 1
    dense_ranks: tuple[int, ...] = ()
    expert_ranks: tuple[int, ...] | None = None
    tensor_parallel_ranks: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        sf_err = _sf().ShapeFreeLayoutError
        if self.etp_size != 1:
            raise sf_err(
                f"rank {self.global_rank}: shape-free layout requires expert tensor parallelism "
                f"ETP == 1, got ETP={self.etp_size}"
            )
        for name in ("tp_size", "pp_size", "ep_size", "cp_size", "dp_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise sf_err(f"rank {self.global_rank}: {name} must be >= 1, got {value!r}")
        for rname, sname in (
            ("tp_rank", "tp_size"),
            ("pp_rank", "pp_size"),
            ("ep_rank", "ep_size"),
            ("cp_rank", "cp_size"),
            ("dp_rank", "dp_size"),
        ):
            rval, sval = getattr(self, rname), getattr(self, sname)
            if isinstance(rval, bool) or not isinstance(rval, int) or not 0 <= rval < sval:
                raise sf_err(
                    f"rank {self.global_rank}: {rname}={rval} outside [0, {sval})"
                )
        dense = tuple(int(r) for r in self.dense_ranks) if self.dense_ranks else (
            (int(self.global_rank),) if self.dp_size == 1 and self.cp_size == 1 else ()
        )
        tp_ranks = tuple(int(r) for r in self.tensor_parallel_ranks) if self.tensor_parallel_ranks else (
            (int(self.global_rank),) if self.tp_size == 1 else ()
        )
        expert = None if self.expert_ranks is None else tuple(int(r) for r in self.expert_ranks)
        object.__setattr__(self, "dense_ranks", dense)
        object.__setattr__(self, "tensor_parallel_ranks", tp_ranks)
        object.__setattr__(self, "expert_ranks", expert)
        if len(self.tensor_parallel_ranks) != self.tp_size:
            raise sf_err(
                f"rank {self.global_rank}: tensor_parallel_ranks length "
                f"{len(self.tensor_parallel_ranks)} != tp_size {self.tp_size}"
            )
        if self.tensor_parallel_ranks[self.tp_rank] != self.global_rank:
            raise sf_err(
                f"rank {self.global_rank}: tensor_parallel_ranks[{self.tp_rank}] != {self.global_rank}"
            )
        if self.global_rank not in self.dense_ranks:
            raise sf_err(
                f"rank {self.global_rank}: dense_ranks {self.dense_ranks} does not contain rank"
            )
        if self.expert_ranks is not None and self.global_rank not in self.expert_ranks:
            raise sf_err(
                f"rank {self.global_rank}: expert_ranks {self.expert_ranks} does not contain rank"
            )

    @property
    def shard_id(self) -> str:
        return (
            f"tp{self.tp_rank}-of-{self.tp_size}."
            f"pp{self.pp_rank}-of-{self.pp_size}."
            f"ep{self.ep_rank}-of-{self.ep_size}."
            f"cp{self.cp_rank}-of-{self.cp_size}."
            f"dp{self.dp_rank}-of-{self.dp_size}"
        )

    @property
    def topology_tuple(self) -> tuple[int, int, int, int, int, int, int, int, int, int]:
        return (
            self.tp_rank, self.tp_size,
            self.pp_rank, self.pp_size,
            self.ep_rank, self.ep_size,
            self.cp_rank, self.cp_size,
            self.dp_rank, self.dp_size,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "global_rank": self.global_rank,
            "tp_rank": self.tp_rank,
            "tp_size": self.tp_size,
            "pp_rank": self.pp_rank,
            "pp_size": self.pp_size,
            "ep_rank": self.ep_rank,
            "ep_size": self.ep_size,
            "cp_rank": self.cp_rank,
            "cp_size": self.cp_size,
            "dp_rank": self.dp_rank,
            "dp_size": self.dp_size,
            "etp_size": self.etp_size,
            "dense_ranks": list(self.dense_ranks),
            "expert_ranks": None if self.expert_ranks is None else list(self.expert_ranks),
            "tensor_parallel_ranks": list(self.tensor_parallel_ranks),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RankParallelCoordinates:
        return cls(
            global_rank=int(data["global_rank"]),
            tp_rank=int(data["tp_rank"]),
            tp_size=int(data["tp_size"]),
            pp_rank=int(data.get("pp_rank", 0)),
            pp_size=int(data.get("pp_size", 1)),
            ep_rank=int(data.get("ep_rank", 0)),
            ep_size=int(data.get("ep_size", 1)),
            cp_rank=int(data.get("cp_rank", 0)),
            cp_size=int(data.get("cp_size", 1)),
            dp_rank=int(data.get("dp_rank", 0)),
            dp_size=int(data.get("dp_size", 1)),
            etp_size=int(data.get("etp_size", 1)),
            dense_ranks=tuple(int(r) for r in data.get("dense_ranks", ())),
            expert_ranks=None if data.get("expert_ranks") is None else tuple(int(r) for r in data["expert_ranks"]),
            tensor_parallel_ranks=tuple(int(r) for r in data.get("tensor_parallel_ranks", ())),
        )


def rewrite_global_parameter_name(
    name: str,
    *,
    layer_offset: int = 0,
    expert_offset: int = 0,
) -> str:
    """Fold Megatron PP ``layer_offset`` and EP ``expert_offset`` into a global parameter name."""

    out = name
    if layer_offset:
        out = _LOCAL_LAYER_RE.sub(
            lambda m: f"{m.group(1)}{int(m.group(2)) + int(layer_offset)}{m.group(3)}",
            out,
            count=1,
        )
    if expert_offset:
        if _LOCAL_EXPERT_WEIGHT_RE.search(out):
            out = _LOCAL_EXPERT_WEIGHT_RE.sub(
                lambda m: f"{m.group(1)}{int(m.group(2)) + int(expert_offset)}",
                out,
                count=1,
            )
        elif _LOCAL_EXPERT_INDEX_RE.search(out):
            out = _LOCAL_EXPERT_INDEX_RE.sub(
                lambda m: f"{m.group(1)}{int(m.group(2)) + int(expert_offset)}{m.group(3)}",
                out,
                count=1,
            )
    return out


def inspect_parameter_partition(
    name: str,
    param: Any,
    *,
    tp_size: int = 1,
    expert_tp_size: int = 1,
) -> LocalParameter:
    """Inspect one Megatron trainable parameter and return its :class:`LocalParameter`.

    Handles:
    * Megatron ``allreduce=False`` / ``is_expert`` / global expert names;
    * ``tensor_model_parallel`` + ``partition_dim`` (column-parallel dim 0,
      row-parallel dim 1);
    * packed ``partition_sizes`` (e.g. GatedDeltaNet / Mamba ``in_proj``
      ``(z, x, B, C, dt)`` and ``conv1d`` ``(x, B, C)``);
    * Megatron SwiGLU ``partition_stride > 1`` when ``partition_sizes`` is not
      explicitly populated.
    """

    del tp_size
    sf = _sf()
    shape = tuple(int(dim) for dim in param.shape)
    if not shape or any(dim <= 0 for dim in shape):
        raise sf.ShapeFreeLayoutError(f"{name!r}: invalid local parameter shape {shape}")

    explicit_expert = getattr(param, "is_expert", None)
    allreduce = getattr(param, "allreduce", None)
    inferred_expert = _expert_of(name) is not None
    is_expert = bool(explicit_expert) if explicit_expert is not None else ((allreduce is False) or inferred_expert)

    raw_dim = getattr(param, "partition_dim", None)
    tp_marked = bool(getattr(param, "tensor_model_parallel", False))
    dim = None if raw_dim is None or int(raw_dim) < 0 else int(raw_dim)

    if is_expert:
        if expert_tp_size != 1:
            raise sf.ShapeFreeLayoutError(
                f"{name!r}: expert tensor parallelism ETP={expert_tp_size} != 1 is unsupported"
            )
        if tp_marked or dim is not None:
            raise sf.ShapeFreeLayoutError(
                f"{name!r}: expert parameter cannot be tensor-parallel split (ETP must be 1)"
            )
        return sf.LocalParameter(name=name, shape=shape, expert=True, partition_dim=None, partition_sizes=())

    if tp_marked and dim is None:
        raise sf.ShapeFreeLayoutError(
            f"{name!r}: tensor_model_parallel=True requires a non-negative partition_dim"
        )
    if dim is None:
        return sf.LocalParameter(name=name, shape=shape, expert=False, partition_dim=None, partition_sizes=())
    if not 0 <= dim < len(shape):
        raise sf.ShapeFreeLayoutError(
            f"{name!r}: partition_dim {dim} is out of bounds for shape {shape}"
        )

    raw_sizes = getattr(param, "partition_sizes", None)
    raw_stride = int(getattr(param, "partition_stride", 1) or 1)
    if raw_sizes is not None and len(raw_sizes) > 0:
        sizes = tuple(int(size) for size in raw_sizes)
        if any(size <= 0 for size in sizes):
            raise sf.ShapeFreeLayoutError(
                f"{name!r}: packed partition_sizes must be positive integers, got {sizes}"
            )
        if sum(sizes) != shape[dim]:
            raise sf.ShapeFreeLayoutError(
                f"{name!r}: packed partition_sizes {sizes} sum to {sum(sizes)}, "
                f"expected local dim {dim} size {shape[dim]}"
            )
    elif raw_stride > 1:
        if shape[dim] % raw_stride != 0:
            raise sf.ShapeFreeLayoutError(
                f"{name!r}: local dim {dim} size {shape[dim]} is not divisible by "
                f"partition_stride {raw_stride}"
            )
        sizes = (shape[dim] // raw_stride,) * raw_stride
    else:
        sizes = (shape[dim],)

    return sf.LocalParameter(
        name=name,
        shape=shape,
        expert=False,
        partition_dim=dim,
        partition_sizes=sizes,
    )


def _is_trainable(param: Any) -> bool:
    return bool(getattr(param, "requires_grad", True))


def resolve_global_parameters(
    actor: Any,
    *,
    named_params: Iterable[tuple[str, Any]] | None = None,
    layer_offset: int | None = None,
    expert_offset: int | None = None,
    include_frozen: bool = False,
) -> list[tuple[str, Any]]:
    """Resolve ``(global_name, param)`` pairs for trainable parameters on ``actor``."""

    eff_layer_offset = int(
        getattr(actor, "layer_offset", 0) if layer_offset is None else layer_offset
    )
    eff_expert_offset = int(
        getattr(actor, "expert_offset", 0) if expert_offset is None else expert_offset
    )

    pairs: list[tuple[str, Any]] = []
    if named_params is not None:
        raw_iter = named_params
    elif hasattr(actor, "global_named_parameters"):
        raw_iter = actor.global_named_parameters()
    elif hasattr(actor, "named_parameters"):
        raw_iter = actor.named_parameters()
    elif hasattr(actor, "named"):
        raw_iter = actor.named
    else:
        raw_iter = _resolve_miles_or_megatron_named_parameters(actor)

    seen: set[str] = set()
    for local_name, param in raw_iter:
        if not include_frozen and not _is_trainable(param):
            continue
        global_name = rewrite_global_parameter_name(
            str(local_name),
            layer_offset=eff_layer_offset,
            expert_offset=eff_expert_offset,
        )
        if global_name in seen:
            raise _sf().ShapeFreeLayoutError(f"duplicate global parameter name on rank: {global_name!r}")
        seen.add(global_name)
        pairs.append((global_name, param))
    return pairs


def _resolve_miles_or_megatron_named_parameters(actor: Any) -> list[tuple[str, Any]]:
    model = getattr(actor, "model", actor)
    args = getattr(actor, "args", None)
    if args is not None:
        try:
            from miles.backends.megatron_utils.named_weights import named_params_and_buffers

            param_ids: set[int] = set()
            chunks = list(model) if isinstance(model, (list, tuple)) else [model]
            for chunk in chunks:
                if hasattr(chunk, "parameters"):
                    for p in chunk.parameters():
                        param_ids.add(id(p))
            return [
                (name, tensor)
                for name, tensor in named_params_and_buffers(args, model)
                if not param_ids or id(tensor) in param_ids
            ]
        except ImportError:
            pass
    chunks = list(model) if isinstance(model, (list, tuple)) else [model]
    out: list[tuple[str, Any]] = []
    for chunk in chunks:
        if hasattr(chunk, "named_parameters"):
            out.extend(chunk.named_parameters())
    return out


def extract_parallel_coordinates(
    actor: Any,
    *,
    coords: RankParallelCoordinates | Mapping[str, Any] | None = None,
) -> RankParallelCoordinates:
    """Extract Megatron parallel coordinates & replica groups from ``actor``."""

    if isinstance(coords, RankParallelCoordinates):
        return coords
    if isinstance(coords, Mapping):
        return RankParallelCoordinates.from_dict(coords)

    explicit = getattr(actor, "shape_free_coords", None) or getattr(actor, "parallel_coordinates", None)
    if isinstance(explicit, RankParallelCoordinates):
        return explicit
    if isinstance(explicit, Mapping):
        return RankParallelCoordinates.from_dict(explicit)

    topology = getattr(actor, "topology", None)
    replication = getattr(actor, "replication", None)
    if topology is not None and replication is not None:
        tp_ranks = tuple(int(r) for r in getattr(actor, "tp_ranks", getattr(actor, "tensor_parallel_ranks", ())))
        etp_size = int(getattr(actor, "expert_tensor_parallel_size", getattr(actor, "etp_size", 1)))
        return RankParallelCoordinates(
            global_rank=int(getattr(replication, "global_rank", getattr(actor, "rank", 0))),
            tp_rank=int(topology.tp_rank),
            tp_size=int(topology.tp_size),
            pp_rank=int(topology.pp_rank),
            pp_size=int(topology.pp_size),
            ep_rank=int(topology.ep_rank),
            ep_size=int(topology.ep_size),
            cp_rank=int(topology.cp_rank),
            cp_size=int(topology.cp_size),
            dp_rank=int(topology.dp_rank),
            dp_size=int(topology.dp_size),
            etp_size=etp_size,
            dense_ranks=tuple(int(r) for r in replication.dense_ranks),
            expert_ranks=(
                None if replication.expert_ranks is None else tuple(int(r) for r in replication.expert_ranks)
            ),
            tensor_parallel_ranks=tp_ranks,
        )

    return _extract_from_megatron_parallel_state()


def _extract_from_megatron_parallel_state() -> RankParallelCoordinates:
    try:
        import torch.distributed as dist
        from megatron.core import parallel_state as mpu
    except ImportError as exc:
        raise _sf().ShapeFreeLayoutError(
            "cannot extract parallel coordinates: neither actor coordinates nor "
            "megatron.core.parallel_state are available"
        ) from exc

    global_rank = int(dist.get_rank())
    tp_rank = int(mpu.get_tensor_model_parallel_rank())
    tp_size = int(mpu.get_tensor_model_parallel_world_size())
    pp_rank = int(mpu.get_pipeline_model_parallel_rank())
    pp_size = int(mpu.get_pipeline_model_parallel_world_size())
    ep_rank = int(mpu.get_expert_model_parallel_rank())
    ep_size = int(mpu.get_expert_model_parallel_world_size())
    cp_rank = int(mpu.get_context_parallel_rank())
    cp_size = int(mpu.get_context_parallel_world_size())
    dp_rank = int(mpu.get_data_parallel_rank())
    dp_size = int(mpu.get_data_parallel_world_size())
    etp_size = int(getattr(mpu, "get_expert_tensor_parallel_world_size", lambda: 1)())

    tp_group = mpu.get_tensor_model_parallel_group()
    dp_group = mpu.get_data_parallel_group(with_context_parallel=True)
    tp_ranks = tuple(int(r) for r in dist.get_process_group_ranks(tp_group))
    dense_ranks = tuple(int(r) for r in dist.get_process_group_ranks(dp_group))
    expert_dp_getter = getattr(mpu, "get_expert_data_parallel_group", None)
    if expert_dp_getter is not None:
        expert_ranks = tuple(int(r) for r in dist.get_process_group_ranks(expert_dp_getter()))
    else:
        expert_ranks = dense_ranks

    return RankParallelCoordinates(
        global_rank=global_rank,
        tp_rank=tp_rank,
        tp_size=tp_size,
        pp_rank=pp_rank,
        pp_size=pp_size,
        ep_rank=ep_rank,
        ep_size=ep_size,
        cp_rank=cp_rank,
        cp_size=cp_size,
        dp_rank=dp_rank,
        dp_size=dp_size,
        etp_size=etp_size,
        dense_ranks=dense_ranks,
        expert_ranks=expert_ranks,
        tensor_parallel_ranks=tp_ranks,
    )


def collect_rank_parameters(
    actor: Any,
    *,
    role: str = "actor",
    coords: RankParallelCoordinates | Mapping[str, Any] | None = None,
    named_params: Iterable[tuple[str, Any]] | None = None,
    layer_offset: int | None = None,
    expert_offset: int | None = None,
    include_frozen: bool = False,
) -> RankParameters:
    """Upstream Miles extension hook: emit :class:`RankParameters` for one Megatron rank."""

    del role
    rank_coords = extract_parallel_coordinates(actor, coords=coords)
    pairs = resolve_global_parameters(
        actor,
        named_params=named_params,
        layer_offset=layer_offset,
        expert_offset=expert_offset,
        include_frozen=include_frozen,
    )
    local_params = tuple(
        sorted(
            inspect_parameter_partition(
                name,
                param,
                tp_size=rank_coords.tp_size,
                expert_tp_size=rank_coords.etp_size,
            )
            for name, param in pairs
        )
    )
    return _sf().RankParameters(
        key=rank_coords,
        shard_id=rank_coords.shard_id,
        rank=rank_coords.global_rank,
        tp_rank=rank_coords.tp_rank,
        tp_size=rank_coords.tp_size,
        dense_ranks=rank_coords.dense_ranks,
        expert_ranks=rank_coords.expert_ranks,
        tensor_parallel_ranks=rank_coords.tensor_parallel_ranks,
        parameters=local_params,
    )


def rank_parameters_to_dict(rank_params: RankParameters) -> dict[str, Any]:
    """Serialize :class:`RankParameters` into a plain JSON/RPC-safe dict."""

    key_data = rank_params.key.to_dict() if isinstance(rank_params.key, RankParallelCoordinates) else rank_params.key
    return {
        "key": key_data,
        "shard_id": rank_params.shard_id,
        "rank": rank_params.rank,
        "tp_rank": rank_params.tp_rank,
        "tp_size": rank_params.tp_size,
        "dense_ranks": list(rank_params.dense_ranks),
        "expert_ranks": None if rank_params.expert_ranks is None else list(rank_params.expert_ranks),
        "tensor_parallel_ranks": list(rank_params.tensor_parallel_ranks),
        "parameters": [
            {
                "name": p.name,
                "shape": list(p.shape),
                "expert": bool(p.expert),
                "partition_dim": p.partition_dim,
                "partition_sizes": list(p.partition_sizes),
            }
            for p in rank_params.parameters
        ],
    }


def rank_parameters_from_dict(data: Mapping[str, Any]) -> RankParameters:
    """Deserialize a dict produced by :func:`rank_parameters_to_dict`."""

    sf = _sf()
    raw_key = data.get("key")
    key = RankParallelCoordinates.from_dict(raw_key) if isinstance(raw_key, Mapping) else raw_key
    return sf.RankParameters(
        key=key,
        shard_id=str(data["shard_id"]),
        rank=int(data["rank"]),
        tp_rank=int(data["tp_rank"]),
        tp_size=int(data["tp_size"]),
        dense_ranks=tuple(int(r) for r in data["dense_ranks"]),
        expert_ranks=None if data.get("expert_ranks") is None else tuple(int(r) for r in data["expert_ranks"]),
        tensor_parallel_ranks=tuple(int(r) for r in data["tensor_parallel_ranks"]),
        parameters=tuple(
            sf.LocalParameter(
                name=str(item["name"]),
                shape=tuple(int(d) for d in item["shape"]),
                expert=bool(item["expert"]),
                partition_dim=None if item.get("partition_dim") is None else int(item["partition_dim"]),
                partition_sizes=tuple(int(s) for s in item.get("partition_sizes", ())),
            )
            for item in data["parameters"]
        ),
    )


def build_shape_free_plan(
    rank_params: Sequence[RankParameters | Mapping[str, Any]],
    granularity: Granularity,
    *,
    algorithm: str = "grpo",
    components: Sequence[Any],
    role: str = "actor",
    minimum_fragments: int = 1,
    max_fragment_bytes: int = 2 << 30,
    stream_role: str | None = None,
    matrix_merge: str = "avg",
) -> ShapeFreePlan:
    """Build an island's global :class:`ShapeFreePlan` from rank parameter reports."""

    sf = _sf()
    normalized = tuple(
        item if isinstance(item, sf.RankParameters) else rank_parameters_from_dict(item)
        for item in rank_params
    )
    return sf.plan_shape_free_layout(
        normalized,
        algorithm=algorithm,
        components=components,
        role=role,
        granularity=granularity,
        minimum_fragments=minimum_fragments,
        max_fragment_bytes=max_fragment_bytes,
        stream_role=stream_role,
        matrix_merge=matrix_merge,
    )


# ------------------------------------------------------------------ tensor helpers


def _to_f32_flat_numpy(tensor: Any) -> np.ndarray:
    """Read a numpy array or torch tensor as a contiguous 1D float32 numpy array."""

    np = _np()
    if isinstance(tensor, np.ndarray):
        arr = np.ascontiguousarray(tensor, dtype=np.float32).reshape(-1)
    elif hasattr(tensor, "detach"):
        arr = tensor.detach().to(dtype=_torch_f32()).cpu().contiguous().numpy().reshape(-1)
    else:
        arr = np.ascontiguousarray(np.asarray(tensor, dtype=np.float32)).reshape(-1)
    if not np.isfinite(arr).all():
        raise ValueError("shape-free parameter tensor contains NaN or Inf")
    return arr


def _torch_f32():
    import torch

    return torch.float32


def _write_f32_segment(tensor: Any, start: int, stop: int, values: np.ndarray) -> None:
    """Write flat float32 slice ``values`` into ``tensor.reshape(-1)[start:stop]``."""

    np = _np()
    if isinstance(tensor, np.ndarray):
        flat = tensor.reshape(-1)
        flat[start:stop] = values.astype(tensor.dtype, copy=False)
        return
    if hasattr(tensor, "detach"):
        import torch

        with torch.no_grad():
            src = torch.from_numpy(np.array(values, dtype=np.float32, copy=True))
            target = tensor.detach().reshape(-1)[start:stop]
            target.copy_(src.to(device=target.device, dtype=target.dtype))
        return
    raise TypeError(f"unsupported tensor type for shape-free write-back: {type(tensor)!r}")


def export_owned_fragment(fragment: OwnedFragment, local_tensors: Mapping[str, Any]) -> bytes:
    """Extract one owned fragment's canonical little-endian FP32 bytes."""

    np = _np()
    parts: list[np.ndarray] = []
    total = 0
    for name, start, stop in fragment.members:
        flat = _to_f32_flat_numpy(local_tensors[name])
        if not 0 <= start <= stop <= flat.size:
            raise ValueError(
                f"fragment {fragment.fragment_id}: member {name!r} range [{start}, {stop}) "
                f"exceeds tensor numel {flat.size}"
            )
        seg = flat[start:stop]
        parts.append(seg)
        total += seg.size
    if total != fragment.numel:
        raise RuntimeError(
            f"fragment {fragment.fragment_id}: exported {total} scalars, expected {fragment.numel}"
        )
    if not parts:
        return b""
    joined = np.ascontiguousarray(np.concatenate(parts), dtype="<f4")
    return joined.tobytes()


def export_rank_fragments(
    plan: ShapeFreePlan,
    rank: int,
    local_tensors: Mapping[str, Any],
    *,
    fragment_ids: Sequence[int] | None = None,
) -> dict[int, bytes]:
    """Export every fragment owned by ``rank`` as canonical little-endian FP32 bytes."""

    wanted = None if fragment_ids is None else set(int(fid) for fid in fragment_ids)
    out: dict[int, bytes] = {}
    for fragment in plan.owned_fragments(rank):
        if wanted is not None and fragment.fragment_id not in wanted:
            continue
        out[fragment.fragment_id] = export_owned_fragment(fragment, local_tensors)
    return out


def apply_rank_fragments(
    plan: ShapeFreePlan,
    rank: int,
    local_tensors: Mapping[str, Any],
    fragment_bytes: Mapping[int, bytes | bytearray | memoryview | np.ndarray],
    *,
    master_tensors: Mapping[str, Any] | None = None,
) -> int:
    """Write merged outer FP32 bytes into ``rank``'s local (and optional master) tensors.

    Writes every fragment whose writer set includes ``rank`` (owner, DP replicas,
    and cross-TP holders of replicated dense parameters). Returns the number of
    distinct local parameters updated on ``rank``.
    """

    np = _np()
    touched: set[str] = set()
    for fragment in plan.fragments:
        if fragment.fragment_id not in fragment_bytes:
            continue
        writers = plan.fragment_writers(fragment.fragment_id)
        if rank not in writers:
            continue
        raw = fragment_bytes[fragment.fragment_id]
        if isinstance(raw, np.ndarray):
            arr = np.ascontiguousarray(raw, dtype="<f4").reshape(-1)
        else:
            arr = np.frombuffer(memoryview(raw).cast("B"), dtype="<f4")
        if arr.size != fragment.numel:
            raise ValueError(
                f"fragment {fragment.fragment_id}: payload has {arr.size} f32 values, "
                f"expected {fragment.numel}"
            )
        if not np.isfinite(arr).all():
            raise ValueError(f"fragment {fragment.fragment_id}: merged payload has NaN or Inf")
        offset = 0
        for name, start, stop in fragment.members:
            length = stop - start
            segment = arr[offset : offset + length]
            if master_tensors is not None and name in master_tensors:
                _write_f32_segment(master_tensors[name], start, stop, segment)
            _write_f32_segment(local_tensors[name], start, stop, segment)
            touched.add(name)
            offset += length
    return len(touched)


def apply_merged_fragments(
    plan: ShapeFreePlan,
    local_tensors_by_rank: Mapping[int, Mapping[str, Any]],
    merged_fragments: Mapping[int, bytes | bytearray | memoryview | np.ndarray],
    *,
    master_tensors_by_rank: Mapping[int, Mapping[str, Any]] | None = None,
) -> int:
    """Fan out merged outer bytes from each owner to every DP/TP holder on the island."""

    total_written = 0
    for rank in sorted(plan.ranks):
        masters = None if master_tensors_by_rank is None else master_tensors_by_rank.get(rank)
        total_written += apply_rank_fragments(
            plan,
            rank,
            local_tensors_by_rank[rank],
            merged_fragments,
            master_tensors=masters,
        )
    return total_written


def reassemble_global_tensors(
    plan: ShapeFreePlan,
    local_tensors_by_rank: Mapping[int, Mapping[str, Any]],
    *,
    verify_replicas: bool = True,
) -> dict[str, np.ndarray]:
    """Reassemble every global parameter tensor from an island's per-rank local tensors.

    Exact inverse of Megatron TP/PP/EP sharding, including packed ``partition_sizes``
    (e.g. GDN/Mamba ``in_proj`` and ``conv1d``). When ``verify_replicas`` is True,
    asserts that all DP replicas (and cross-TP holders of replicated dense tensors)
    are bit-identical.
    """

    np = _np()
    sf = _sf()
    globals_map = sf.global_parameters(tuple(plan.ranks.values()))
    holders_by_param: dict[str, list[RankParameters]] = {}
    for rank_info in plan.ranks.values():
        for local in rank_info.parameters:
            holders_by_param.setdefault(local.name, []).append(rank_info)

    reassembled: dict[str, np.ndarray] = {}
    for name, gparam in sorted(globals_map.items()):
        rank_infos = holders_by_param.get(name, ())
        if not rank_infos:
            raise sf.ShapeFreeLayoutError(f"no rank holds global parameter {name!r}")
        if not gparam.split:
            first_rank = rank_infos[0]
            ref = _to_f32_flat_numpy(local_tensors_by_rank[first_rank.rank][name]).reshape(gparam.shape).copy()
            if verify_replicas:
                ref_bytes = ref.tobytes()
                for other in rank_infos[1:]:
                    got = _to_f32_flat_numpy(local_tensors_by_rank[other.rank][name]).reshape(gparam.shape)
                    if got.tobytes() != ref_bytes:
                        raise RuntimeError(
                            f"replica mismatch for {name!r}: rank {first_rank.rank} vs rank {other.rank}"
                        )
            reassembled[name] = ref
            continue

        tp_size = rank_infos[0].tp_size
        dim = gparam.partition_dim
        assert dim is not None
        by_tp: dict[int, np.ndarray] = {}
        for rank_info in rank_infos:
            local_spec = next(p for p in rank_info.parameters if p.name == name)
            arr = _to_f32_flat_numpy(local_tensors_by_rank[rank_info.rank][name]).reshape(local_spec.shape).copy()
            if rank_info.tp_rank not in by_tp:
                by_tp[rank_info.tp_rank] = arr
            elif verify_replicas and by_tp[rank_info.tp_rank].tobytes() != arr.tobytes():
                raise RuntimeError(
                    f"DP replica mismatch for TP-split {name!r} at tp_rank={rank_info.tp_rank}"
                )
        if set(by_tp) != set(range(tp_size)):
            raise sf.ShapeFreeLayoutError(
                f"{name!r}: missing TP shards {sorted(set(range(tp_size)) - set(by_tp))}"
            )
        blocks: list[np.ndarray] = []
        local_offset = 0
        for global_block in gparam.block_sizes:
            local_block = global_block // tp_size
            for tp_rank in range(tp_size):
                shard = by_tp[tp_rank]
                idx = [slice(None)] * shard.ndim
                idx[dim] = slice(local_offset, local_offset + local_block)
                blocks.append(shard[tuple(idx)])
            local_offset += local_block
        full = np.ascontiguousarray(np.concatenate(blocks, axis=dim), dtype=np.float32)
        if tuple(full.shape) != gparam.shape:
            raise RuntimeError(
                f"reassembled {name!r} has shape {tuple(full.shape)}, expected {gparam.shape}"
            )
        reassembled[name] = full
    return reassembled


# ------------------------------------------------------------------ Miles run_plugin rank hooks


def install_owner_map(
    actor: Any,
    *,
    plan: ShapeFreePlan,
    rank: int | None = None,
) -> dict[str, Any]:
    """Miles ``run_plugin`` rank hook: install island-local owner map & fragment memberships."""

    rank_id = int(extract_parallel_coordinates(actor).global_rank if rank is None else rank)
    owned = plan.owned_fragments(rank_id)
    writer_fragments = tuple(
        fragment for fragment in plan.fragments if rank_id in plan.fragment_writers(fragment.fragment_id)
    )
    state = {
        "rank": rank_id,
        "layout_hash": plan.layout.layout_hash,
        "granularity": plan.granularity,
        "owner_map": plan.owner_maps[rank_id],
        "owned_fragments": owned,
        "writer_fragments": writer_fragments,
        "plan": plan,
    }
    setattr(actor, _ACTOR_STATE_ATTR, state)
    return {
        "rank": rank_id,
        "owned_fragment_ids": [f.fragment_id for f in owned],
        "writer_fragment_ids": [f.fragment_id for f in writer_fragments],
    }


def export_shape_free_fragments(
    actor: Any,
    *,
    fragment_ids: Sequence[int] | None = None,
    use_masters: bool = True,
) -> dict[int, bytes]:
    """Miles ``run_plugin`` rank hook: export this rank's owned shape-free fragments."""

    state = getattr(actor, _ACTOR_STATE_ATTR, None)
    if state is None:
        raise RuntimeError("shape-free owner map not installed on rank actor")
    tensors = _actor_tensor_map(actor, use_masters=use_masters)
    return export_rank_fragments(state["plan"], state["rank"], tensors, fragment_ids=fragment_ids)


def apply_shape_free_fragments(
    actor: Any,
    *,
    fragment_bytes: Mapping[int, bytes | bytearray | memoryview | np.ndarray],
) -> int:
    """Miles ``run_plugin`` rank hook: write merged outer fragment bytes to this rank."""

    state = getattr(actor, _ACTOR_STATE_ATTR, None)
    if state is None:
        raise RuntimeError("shape-free owner map not installed on rank actor")
    local_tensors = _actor_tensor_map(actor, use_masters=False)
    master_tensors = _actor_master_map(actor)
    return apply_rank_fragments(
        state["plan"],
        state["rank"],
        local_tensors,
        fragment_bytes,
        master_tensors=master_tensors,
    )


def _actor_tensor_map(actor: Any, *, use_masters: bool) -> dict[str, Any]:
    pairs = resolve_global_parameters(actor)
    if use_masters:
        masters = _actor_master_map(actor)
        if masters:
            return {name: masters.get(name, param) for name, param in pairs}
    return dict(pairs)


def _actor_master_map(actor: Any) -> dict[str, Any] | None:
    masters = getattr(actor, "master_params", None)
    if isinstance(masters, Mapping):
        return dict(masters)
    pairs = resolve_global_parameters(actor)
    found = {
        name: getattr(param, "main_param")
        for name, param in pairs
        if getattr(param, "main_param", None) is not None
        and not getattr(param, "main_param_sharded", False)
    }
    return found or None


PLUGIN_METADATA: dict[str, Any] = {
    "name": PLUGIN_NAME,
    "version": PLUGIN_VERSION,
    "capability": PLUGIN_CAPABILITY,
    "module": PLUGIN_MODULE,
    "hooks": {
        "collect_rank_parameters": COLLECT_RANK_PARAMETERS,
        "install_owner_map": INSTALL_OWNER_MAP,
        "export_shape_free_fragments": EXPORT_SHAPE_FREE_FRAGMENTS,
        "apply_shape_free_fragments": APPLY_SHAPE_FREE_FRAGMENTS,
    },
}


def register_plugin() -> dict[str, Any]:
    """Return plugin metadata & hook paths for ``yeto-miles-plugins`` discovery."""

    return dict(PLUGIN_METADATA)
