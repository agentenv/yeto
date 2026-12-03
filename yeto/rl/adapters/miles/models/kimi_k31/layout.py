"""Offline full-parameter manifests and fragment layout of a Kimi-K3.1 trainer island.

A synced K3.1 trainer (``--tuning full --rl-model-recipe kimi_k31`` behind the
full-parameter sync) trains only the selected experts, so its Miles FP32 master
manifests (``full_parameter_state.full_parameter_shard_manifest``) list exactly
the trainable half of every split MoE layer:
``module.module.decoder.layers.L.mlp.experts.trainable.linear_fc1.weightS`` (gate and
up stacked, ``[2 x moe_ffn, latent]``) and ``...linear_fc2.weightS`` (``[latent,
moe_ffn]``), with L the global layer (the HF layer) and S the global EP slot
(``named_params_and_buffers`` globalizes local index j as ``ep_rank x n_local + j``;
the trainable half is local slots ``[0, k_local)``, ``miles_plugins.models.kimi_k3
.permute.SlotLayout``). Nothing else requires grad (router, bias, attention, the
frozen half: ``partial_experts.freeze_all_but_trainable_experts``).

Which rank lists which expert (Miles ``full_parameter_state._local_layout``): every
rank of an expert data-parallel group (EDP = TP x CP x DP / EP ranks of one stage and
one EP rank) holds the same experts; Miles gives each to one of them, largest first
(ties by name) to the least-loaded rank (ties by group order,
``_replica_owners``), and only the owner lists it. Megatron's expert rank order is
``tp-ep-dp-pp`` with expert TP 1, so within a stage rank r has EP rank ``r % EP`` and
sits at position ``r // EP`` of its EDP group; the dense coordinates of the shard id
follow ``tp-cp-dp-pp`` (Miles reports ``dp`` as the data-parallel-with-CP group:
position ``cp + CP x dp`` of ``DP x CP``).

The island's fragment layout then comes from the function the island itself uses
(:func:`yeto.rl.local_learner.fit_owner_affine_layout`), so ``--fragments`` is
checked before anything is ordered (``yeto.launch.fragment_preflight``). Tests
compare these manifests against Miles' own ``_local_layout`` on fake (meta) ranks.

Import-light: no torch.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import prod

from yeto.rl.local_learner import (
    ComponentIdentity,
    ParameterLayout,
    ParameterSpec,
    fit_owner_affine_layout,
    layout_stream_role,
)

from .model import MOE_FFN_HIDDEN_SIZE, MOE_LATENT_SIZE

_PREFIX = "module.module."
FC1_SHAPE = (2 * MOE_FFN_HIDDEN_SIZE, MOE_LATENT_SIZE)
FC2_SHAPE = (MOE_LATENT_SIZE, MOE_FFN_HIDDEN_SIZE)


class KimiK31LayoutError(ValueError):
    """The planned parallelism is outside the offline layout's scope."""


@dataclass(frozen=True)
class RankManifest:
    """One trainer rank's FP32 master specs it owns: ``(Miles global name, shape)``."""

    rank: int
    tp_rank: int
    tp_size: int
    pp_rank: int
    pp_size: int
    ep_rank: int
    ep_size: int
    cp_rank: int
    cp_size: int
    dp_rank: int  # position in the data-parallel-with-CP group (Miles intra_dp_cp)
    dp_size: int
    specs: tuple[tuple[str, tuple[int, ...]], ...]

    @property
    def shard_id(self) -> str:
        """Miles ``FullParameterTopology.shard_id``."""
        return (f"tp{self.tp_rank}-of-{self.tp_size}.pp{self.pp_rank}-of-{self.pp_size}."
                f"ep{self.ep_rank}-of-{self.ep_size}.cp{self.cp_rank}-of-{self.cp_size}."
                f"dp{self.dp_rank}-of-{self.dp_size}")

    @property
    def numel(self) -> int:
        return sum(prod(shape) for _, shape in self.specs)

    def parameter_specs(self, role: str = "actor") -> tuple[ParameterSpec, ...]:
        return tuple(ParameterSpec(role, name, shape, "float32", prod(shape), self.shard_id)
                     for name, shape in self.specs)


def trainable_name(layer: int, projection: str, slot: int) -> str:
    """Miles' global name of one trainable-half expert projection (module doc)."""
    return f"{_PREFIX}decoder.layers.{layer}.mlp.experts.trainable.{projection}.weight{slot}"


def balanced_owners(specs: Sequence[tuple[str, tuple[int, ...]]], group: int) -> dict[str, int]:
    """Miles ``_replica_owners`` for one replica group: largest parameter first (ties by
    name) to the least-loaded position (ties by group order)."""
    load = [0] * group
    owners: dict[str, int] = {}
    for name, shape in sorted(specs, key=lambda spec: (-prod(spec[1]), spec[0])):
        position = min(range(group), key=lambda index: (load[index], index))
        load[position] += prod(shape)
        owners[name] = position
    return owners


def stage_layers(moe_layers: Sequence[int], split: Sequence[int]) -> list[list[int]]:
    """The MoE layers of each pipeline stage of ``split`` (layers per stage, global
    order: layer 0 is the dense one)."""
    stages, start = [], 0
    for count in split:
        stages.append([layer for layer in moe_layers if start <= layer < start + count])
        start += count
    return stages


def rank_manifests(*, moe_layers: Sequence[int], num_experts: int, num_trainable: int, tp: int, pp: int,
                   ep: int, cp: int = 1, dp: int = 1, split: Sequence[int],
                   expert_shape: tuple[int, int] = (MOE_FFN_HIDDEN_SIZE, MOE_LATENT_SIZE)) -> tuple[RankManifest, ...]:
    """Every trainer rank's owned trainable-expert specs (module doc), in global rank order.
    ``expert_shape``: ``(moe_ffn, latent)`` of the experts (default Kimi-K3.1-Pro's)."""
    ffn, latent = (int(v) for v in expert_shape)
    fc1_shape, fc2_shape = (2 * ffn, latent), (latent, ffn)
    for name, value in (("TP", tp), ("PP", pp), ("EP", ep), ("CP", cp), ("DP", dp)):
        if int(value) < 1:
            raise KimiK31LayoutError(f"{name} must be positive")
    if len(split) != pp or any(int(count) < 1 for count in split):
        raise KimiK31LayoutError(f"the pipeline split {list(split)} does not have {pp} non-empty stages")
    per_stage = tp * cp * dp
    if per_stage % ep:
        raise KimiK31LayoutError(f"EP {ep} does not divide TP x CP x DP = {per_stage}")
    if num_experts % ep or num_trainable % ep:
        raise KimiK31LayoutError(f"EP {ep} must divide {num_experts} experts and {num_trainable} trainable")
    edp = per_stage // ep
    n_local, k_local = num_experts // ep, num_trainable // ep
    stages = stage_layers(sorted(int(layer) for layer in moe_layers), split)
    owned: dict[int, list[tuple[str, tuple[int, ...]]]] = {}
    for pp_rank, layers in enumerate(stages):
        for ep_rank in range(ep):
            held = [(trainable_name(layer, projection, ep_rank * n_local + j), shape)
                    for layer in layers for j in range(k_local)
                    for projection, shape in (("linear_fc1", fc1_shape), ("linear_fc2", fc2_shape))]
            owner = balanced_owners(held, edp)
            for name, shape in held:
                rank = pp_rank * per_stage + ep_rank + ep * owner[name]
                owned.setdefault(rank, []).append((name, shape))
    manifests = []
    for rank in range(pp * per_stage):
        pp_rank, r = divmod(rank, per_stage)
        tp_rank, cp_rank, dp_rank = r % tp, (r // tp) % cp, r // (tp * cp)
        specs = tuple(sorted(owned.get(rank, ())))
        if not specs and stages[pp_rank]:
            raise KimiK31LayoutError(
                f"rank {rank} owns no trainable expert: its expert data-parallel group ({edp} ranks) has "
                "more ranks than parameters (Miles refuses it)")
        manifests.append(RankManifest(rank, tp_rank, tp, pp_rank, pp, r % ep, ep, cp_rank, cp,
                                      cp_rank + cp * dp_rank, cp * dp, specs))
    return tuple(manifests)


def offline_layout(manifests: Sequence[RankManifest], *, minimum_fragments: int, max_fragment_bytes: int = 2 << 30,
                   matrix_merge: str = "avg", algorithm: str = "grpo", role: str = "actor",
                   model_revision: str = "0" * 40, config_sha256: str = "0" * 64,
                   subset: object | None = None) -> ParameterLayout:
    """The island's fragment layout for these manifests (``MilesChunkedFullParameterAdapter.create``
    with ``--fragments``, the fragment byte bound and ``--rl-sync-matrix-merge``). The
    fragment count does not depend on the component identity; the layout hash does (the
    default identity gives no usable hash). ``subset``: the selection's
    ``ExpertSubset`` to run the island's expert partition check on the specs."""
    specs = tuple(spec for manifest in manifests for spec in manifest.parameter_specs(role))
    if subset is not None:
        from yeto.rl.moe_layout import check_expert_partition

        check_expert_partition(specs, subset=subset)
    return fit_owner_affine_layout(
        algorithm=algorithm,
        components=(ComponentIdentity(role=role, model_revision=model_revision, config_hash=config_sha256),),
        specs=specs,
        minimum_fragments=minimum_fragments,
        max_fragment_bytes=max_fragment_bytes,
        stream_role=layout_stream_role(algorithm, role),
        matrix_merge=matrix_merge,
    )


@dataclass(frozen=True)
class FragmentPlan:
    """What :func:`plan_fragments` found."""

    fragments: int  # the count the island's layout has for the requested --fragments
    minimum: int  # the smallest --fragments the island accepts
    ranks: int
    trainable_numel: int
    exact: bool  # False: Megatron's stage split is a guess (no first/last flags, PP not dividing)


def plan_fragments(*, moe_layers: Sequence[int], num_experts: int, num_trainable: int, tp: int, pp: int,
                   ep: int, cp: int, dp: int, split: Sequence[int], fragments: int,
                   max_fragment_bytes: int = 2 << 30, matrix_merge: str = "avg",
                   exact: bool = True,
                   expert_shape: tuple[int, int] = (MOE_FFN_HIDDEN_SIZE, MOE_LATENT_SIZE)) -> FragmentPlan:
    """The fragment count a K3.1 island builds for ``--fragments fragments`` and the
    smallest ``--fragments`` it accepts."""
    manifests = rank_manifests(moe_layers=moe_layers, num_experts=num_experts, num_trainable=num_trainable,
                               tp=tp, pp=pp, ep=ep, cp=cp, dp=dp, split=split, expert_shape=expert_shape)
    layout = offline_layout(manifests, minimum_fragments=1, max_fragment_bytes=max_fragment_bytes,
                            matrix_merge=matrix_merge)
    minimum = layout.fragments.num_fragments
    count = minimum
    if fragments > minimum:
        count = offline_layout(manifests, minimum_fragments=fragments, max_fragment_bytes=max_fragment_bytes,
                               matrix_merge=matrix_merge).fragments.num_fragments
    return FragmentPlan(fragments=count, minimum=minimum, ranks=len(manifests),
                        trainable_numel=sum(m.numel for m in manifests), exact=exact)


def manifests_by_shard(manifests: Sequence[RankManifest]) -> Mapping[str, RankManifest]:
    return {manifest.shard_id: manifest for manifest in manifests}


__all__ = ["FC1_SHAPE", "FC2_SHAPE", "FragmentPlan", "KimiK31LayoutError", "RankManifest", "balanced_owners",
           "manifests_by_shard", "offline_layout", "plan_fragments", "rank_manifests", "stage_layers",
           "trainable_name"]
