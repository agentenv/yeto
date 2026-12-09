"""Trainable-state export/apply executed *inside* every Megatron rank .

Loaded by upstream's generic entry point (``michaellchung/miles`` ``yeto/ports``):
``TrainGroup.run_plugin(fn_path, kwargs)`` -> ``train_actor.run_plugin`` ->
``load_function(fn_path)(actor, **kwargs)`` on every rank of every cell (the
ports path guarantees a single cell). Every function here is collective: all
ranks must enter it.

Ported from the agentenv fork's ``megatron_backends/.../trainable_state.py``
onto upstream's structure (Bridge-based LoRA under ``megatron_utils/lora/``;
``actor.model`` / ``actor.optimizer`` / ``actor.opt_param_scheduler`` /
``actor.weights_backuper``), with the #64 gradient-flow invariant:

* never assign ``Parameter.data`` across dtypes. To expose an FP32 master as
  the module parameter (Bridge conversion reads module parameters), a *new*
  ``Parameter`` sharing the master storage with ``requires_grad=False`` is
  placed temporarily in ``module._parameters[name]`` and the original
  Parameter object is restored afterwards (:func:`masters_as_module_parameters`);
* after apply, every adapter Parameter is still the registered object with
  ``requires_grad=True`` (:func:`assert_grad_flow_intact`), so the next step's
  grad accumulation hooks still fire.

torch / megatron / miles are imported lazily; importing this module is cheap.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Protocol

from yeto.rl.adapters.miles.ext_args import ext_attr
from yeto.rl.megatron_masters import MegatronMasterError

CANONICAL_PREFIX = "base_model.model."
OPTIMIZER_MODES = ("preserve", "reset")

_PLUGIN_MODULE = "yeto.rl.adapters.miles.state_plugin"
EXPORT_STATE = f"{_PLUGIN_MODULE}.export_state"
# rl-publish-fastpath: export + hash on the trainer, return only the digests.
EXPORT_DIGEST = f"{_PLUGIN_MODULE}.export_digest"
COLLECT_DIGEST = f"{_PLUGIN_MODULE}.collect_digest"
WEIGHTS_VERSION = f"{_PLUGIN_MODULE}.weights_version"
# A no-sync full-parameter island: per-rank digest of every model parameter.
EXPORT_FULL_DIGEST = f"{_PLUGIN_MODULE}.export_full_digest"

# rl-publish-fastpath: version of the weights this trainer process holds.
# Kept in each trainer process (module state), bumped on every path that writes
# trainable weights: each optimizer step (wrapped train_one_step), apply_state,
# cut restore (cut_plugin).  The process id makes a rebuilt / restarted trainer
# (counter back to 0) never look like the old one.
_WEIGHTS_PROCESS_ID = __import__("uuid").uuid4().hex
_WEIGHTS_VERSION = 0


def bump_weights_version() -> int:
    global _WEIGHTS_VERSION
    _WEIGHTS_VERSION += 1
    return _WEIGHTS_VERSION


def current_weights_version() -> dict[str, Any]:
    return {"process_id": _WEIGHTS_PROCESS_ID, "version": _WEIGHTS_VERSION}


def weights_version(actor: Any) -> dict[str, Any] | None:
    """Plugin: the main rank's weights version (other ranks None, as export_state)."""

    install_grad_norm_recorder()
    return current_weights_version() if _is_main_rank(actor) else None
APPLY_STATE = f"{_PLUGIN_MODULE}.apply_state"
GRAD_NORM = f"{_PLUGIN_MODULE}.grad_norm"
ALIGN_WEIGHT_VERSION = f"{_PLUGIN_MODULE}.align_weight_version"
APPLIED_LRS = f"{_PLUGIN_MODULE}.applied_lrs"
STEP_LOSSES = f"{_PLUGIN_MODULE}.step_losses"
# Run in the actor's processes before its first train: a full-parameter actor
# never calls a LoRA state plugin, which would otherwise install the recorders.
ACTOR_RECORDERS = f"{_PLUGIN_MODULE}.install_actor_recorders"
# rl-algo-critic-family 3.2: run in the critic's processes before its train.
CRITIC_RECORDERS = f"{_PLUGIN_MODULE}.install_critic_recorders"
# A liveness probe of every rank (the driver while a round waits for its batch)
PING_WORKER = f"{_PLUGIN_MODULE}.ping_worker"
EXPLAINED_VARIANCE_KEY = "explained_variance"


# One error type for this module and the masters it re-exports (yeto.rl.megatron_masters),
# so ``except StatePluginError`` still catches a master that cannot be read.
StatePluginError = MegatronMasterError


@dataclass(frozen=True)
class AdapterBinding:
    """One trainable adapter tensor: canonical PEFT name <-> Megatron Parameter."""

    name: str
    parameter: Any  # torch.nn.Parameter registered in the model
    to_hf: Callable[[Any], Any]  # megatron tensor -> canonical HF tensor
    from_hf: Callable[[Any], Any]  # canonical HF tensor -> megatron-shaped tensor
    # One parameter holding several experts; ``name`` is its representative
    # and the policy tensors come from :class:`PackedAdapterPolicy`.
    packed: bool = False
    # One expert of a grouped-expert adapter (Bridge ``GroupedExpertLinearAdapter``,
    # parameter ``[local experts, ...]``): its local index. Every local expert
    # has its own binding and canonical name; they share ``parameter``.
    slot: int | None = None


# --------------------------------------------------------------------------
# Packed adapters with a sparse sync policy
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PackedSlotWrites:
    """Writes into one packed master: zero ``frozen``, copy each ``(slot, value)``."""

    frozen: slice
    updates: tuple[tuple[int, Any], ...]


class PackedAdapterPolicy(Protocol):
    """A model whose adapter parameters pack several experts each.

    Megatron-Bridge binds a packed parameter to one representative canonical
    name but exports one tensor per expert.  The sync policy carries only the
    per-expert tensors in :meth:`carried_names`; the other slots are frozen at
    zero.  A model runtime registers its policy with
    :func:`register_packed_adapter_policy`; the model details stay there.
    """

    def packed_name(self, side: Any) -> str | None:
        """Representative name of a packed Bridge adapter side, else ``None``."""

    def is_expert_name(self, name: str) -> bool:
        """Whether ``name`` is one expert's slice of a packed adapter."""

    def carried_names(self) -> frozenset[str]:
        """Every per-expert name the sync policy carries (all ranks, all stages)."""

    def check_frozen_slots(self, name: str, master: Any) -> None:
        """Raise if a frozen slot of this rank's packed FP32 master is nonzero."""

    def slot_writes(self, name: str, packed_shape: tuple[int, ...], tensors: Mapping[str, Any]) -> PackedSlotWrites:
        """This rank's writes of the carried tensors into the packed parameter."""

    def carried_bytes(self, packed: Sequence[tuple[str, tuple[int, ...]]]) -> int:
        """FP32 bytes of the carried tensors, given ``(name, shape)`` of local packed bindings."""


_PACKED_POLICY: PackedAdapterPolicy | None = None


def register_packed_adapter_policy(policy: PackedAdapterPolicy) -> None:
    """Install the process's packed-adapter policy once.

    A second registration of the same type keeps the first policy; another
    type is refused.
    """

    global _PACKED_POLICY
    if _PACKED_POLICY is None:
        _PACKED_POLICY = policy
    elif type(_PACKED_POLICY) is not type(policy):
        raise StatePluginError(
            f"packed-adapter policy {type(_PACKED_POLICY).__name__} is already registered"
        )


def packed_adapter_policy() -> PackedAdapterPolicy | None:
    return _PACKED_POLICY


# One run_plugin return carries the whole policy; above this the export needs
# a chunked transport, which the packed path does not have yet.
MAX_PACKED_EXPORT_BYTES = 2 * 1024**3


def _packed_policy_for(actor: Any, bindings: Sequence[AdapterBinding]) -> PackedAdapterPolicy | None:
    """The registered policy when these bindings include a packed parameter.

    Export and apply both call this before touching any state, so an
    unsupported actor is refused before a partial write.
    """

    packed = [b for b in bindings if b.packed]
    if not packed:
        return None
    if _PACKED_POLICY is None:  # pragma: no cover - bindings come from the policy
        raise StatePluginError("packed adapter bindings without a packed-adapter policy")
    has_distributed, _owned = distributed_ranges(getattr(actor, "optimizer", None))
    if has_distributed or not all(has_complete_master(b.parameter) for b in packed):
        raise StatePluginError("packed adapters need complete FP32 masters, not a distributed optimizer")
    return _PACKED_POLICY


def _require_packed_export_fits(policy: PackedAdapterPolicy, bindings: Sequence[AdapterBinding]) -> None:
    size = policy.carried_bytes([(b.name, tuple(b.parameter.shape)) for b in bindings if b.packed])
    if size > MAX_PACKED_EXPORT_BYTES:
        raise StatePluginError(
            f"packed adapter export is about {size / 1024**3:.1f} GiB, above the "
            f"{MAX_PACKED_EXPORT_BYTES / 1024**3:.0f} GiB single-return limit; it needs chunked transport"
        )


def _require_carried(policy: PackedAdapterPolicy, names: Iterable[str], what: str) -> None:
    expert_names = {name for name in names if policy.is_expert_name(name)}
    carried = policy.carried_names()
    if expert_names != carried:
        missing, extra = sorted(carried - expert_names), sorted(expert_names - carried)
        raise StatePluginError(f"{what} packed expert LoRA mismatch: missing={missing[:4]}, extra={extra[:4]}")


# The FP32 masters (complete and DistributedOptimizer-sharded) live in the
# backend-neutral yeto.rl.megatron_masters (the verl Megatron island
# reads them too); re-exported here under the names this module always had.
from yeto.rl.megatron_masters import (  # noqa: E402,F401
    _dp_all_reduce_sum,
    _is_distributed,
    _leaf_for,
    _leaf_members,
    _optimizer_leaves,
    _single_rank_dp,
    assert_grad_flow_intact,
    distributed_ranges,
    full_masters,
    has_complete_master,
    master_of,
    masters_as_module_parameters,
    needs_gather,
    parameter_owners,
    write_masters,
)


def refresh_actor_backup(actor: Any) -> None:
    """Refresh Miles' pinned host copy of the actor weights after an in-place write.

    Only an *existing* "actor" backup is refreshed.  Miles skips that backup when it is
    not needed (fixed partition; colocated LoRA, where the memory saver's host copy of
    the frozen base serves weight sync), and ``backup("actor")`` on a backuper that
    never took one allocates a fresh pinned copy of every weight -- the whole frozen
    base per rank (+133 GB host on Qwen3.8-27B, Ray OOM-killed the island).
    A backuper without ``backup_tags`` (older Miles) keeps the unconditional refresh.
    """
    backuper = getattr(actor, "weights_backuper", None)
    if backuper is None:
        return
    tags = getattr(backuper, "backup_tags", None)
    if tags is not None and "actor" not in tags:
        return
    backuper.backup("actor")




# --------------------------------------------------------------------------
# Binding resolution
# --------------------------------------------------------------------------


def _canonical(name: str) -> str:
    return name if name.startswith(CANONICAL_PREFIX) else CANONICAL_PREFIX + name


def _no_conversion(_tensor: Any) -> Any:
    raise StatePluginError("a packed adapter converts through its PackedAdapterPolicy")


# Megatron-Bridge members the bindings use beyond its collective export, kept in
# the ``_bridge_*`` functions below so a Bridge upgrade is checked in one place.
# Verified against the pinned Megatron-Bridge a0c6d6e09b0bd4d208c2d936608319d5ab456d87:
# ``MegatronParamMapping.local_hf_param_specs`` (the collective-free HF view of one
# local parameter), ``_local_hf_sharding`` with ``tp_rank`` / ``ep_rank`` (how
# ``local_hf_params`` describes a TP/ETP shard; ``models/conversion/param_mapping.py``)
# and ``MegatronPeftBridge._resolve_hf_adapter_param_name`` (the HF name of one
# expert's adapter, as ``build_adapter_conversion_tasks`` resolves expert 0;
# ``models/conversion/peft_bridge.py``).


def _bridge_hf_name(mapping: Any) -> str:
    """The HF name of one adapter parameter, without a collective.

    ``mapping.megatron_to_hf`` would broadcast over the PP group, and each stage
    resolves only its own bindings, so the stages' collectives would not pair up.
    """

    specs = mapping.local_hf_param_specs()
    if len(specs) != 1 or specs[0].split_count != 1:
        raise StatePluginError(f"ambiguous LoRA mapping for {mapping.hf_param!r}")
    return specs[0].name


def _bridge_local_shard(mapping: Any, parameter: Any, tensor: Any) -> Any:
    """This rank's shard of a complete canonical tensor, in its own dtype.

    The same split as ``mapping.hf_to_megatron`` (Column: dim 0, Row: dim 1,
    Replicated: whole), taken locally: no scatter, and no cast of the FP32
    value to the bf16 model dtype, so the master gets the canonical value.
    """

    _group, dim, size = mapping._local_hf_sharding(parameter, None)
    if dim is None or size == 1:
        return tensor
    if tensor.shape[dim] % size:
        raise StatePluginError(f"LoRA tensor {mapping.hf_param!r} does not split into {size} TP shards")
    return tensor.chunk(size, dim=dim)[mapping.tp_rank]


_ADAPTER_SUFFIX = {"linear_in": ".linear_in.weight", "linear_out": ".linear_out.weight"}


def _bridge_expert_hf_names(model_bridge: Any, task: Any, which: str, num_local: int,
                            ep_rank: int) -> list[str]:
    """HF names of this rank's local experts of one grouped-expert adapter side.

    Bridge names expert ``g`` of a grouped linear ``<prefix>.weight<g>``; local
    expert ``i`` on EP rank ``r`` is ``g = r * num_local + i`` (Megatron's
    ``local_expert_indices_offset``), the order Bridge's export gathers them in.
    """

    registry = model_bridge.mapping_registry()
    names = [
        model_bridge._resolve_hf_adapter_param_name(
            registry, task.global_base_prefix, _ADAPTER_SUFFIX[which],
            f".weight{ep_rank * num_local + local}", task.adapter_key)
        for local in range(num_local)
    ]
    if None in names or len(set(names)) != num_local:
        # e.g. an HF checkpoint that stores all experts in one tensor: Bridge then
        # exports one stacked adapter tensor, not one per expert
        raise StatePluginError(
            f"grouped-expert LoRA of {task.global_base_prefix!r} has no per-expert HF names "
            f"(got {names[:2]}); only checkpoints with one HF tensor per expert are supported")
    return names


def _collective_only(_tensor: Any) -> Any:
    raise StatePluginError("a grouped-expert adapter exports through the Bridge collective export")


def _grouped_expert_bindings(model_bridge: Any, task: Any, side: Any, which: str) -> list[AdapterBinding]:
    """One binding per local expert of a grouped-expert adapter side.

    Miles builds expert LoRA with ``share_expert_adapters=False``: Bridge's
    ``GroupedExpertLinearAdapter`` holds one low-rank pair per local expert in a
    ``[local experts, ...]`` parameter. Expert tensor parallelism is 1 (Miles and
    the launcher pin it), so a local expert's slice is the complete canonical tensor.
    """

    param, mapping = side.param_weight, side.mapping
    if mapping.tp_size != 1:
        raise StatePluginError(
            f"grouped-expert LoRA of {task.global_base_prefix!r} needs expert tensor parallel size 1, "
            f"not {mapping.tp_size}")
    num_local = int(param.shape[0])
    names = _bridge_expert_hf_names(model_bridge, task, which, num_local, int(mapping.ep_rank))
    shape = tuple(param.shape[1:])

    def from_hf(tensor, _shape=shape, _base=task.global_base_prefix):
        if tuple(tensor.shape) != _shape:
            raise StatePluginError(f"expert LoRA of {_base!r} expects {_shape}, got {tuple(tensor.shape)}")
        return tensor

    return [AdapterBinding(_canonical(name), param, _collective_only, from_hf, slot=local)
            for local, name in enumerate(names)]


def _refuse_unsupported_expert_layout(task: Any) -> None:
    """Grouped experts must carry one adapter per expert (Bridge
    ``select_grouped_expert_adapter`` with ``share_expert_adapters=False`` and no
    ``experts_shared_outer_loras``, Miles' default). The other two Bridge layouts
    have no per-expert canonical tensor for both factors:

    * shared (``share_expert_adapters=True``): one ``ParallelLinearAdapter`` for all
      local experts of an EP rank;
    * shared-outer (``--experts-shared-outer-loras``, ``SharedOuterGroupedExpertAdapter``):
      one factor per expert, the other shared by every expert.
    """

    prefix = getattr(task, "global_base_prefix", "")
    if ".experts.linear_fc" not in prefix or ".local_experts." in prefix:
        return
    if not getattr(task, "requires_expert_splits", False):
        raise StatePluginError(
            f"expert LoRA of {prefix!r} shares one adapter across the local experts "
            "(Bridge share_expert_adapters=True); canonical sync needs one adapter per expert")
    weights = [getattr(t, "param_weight", None) for t in (task.linear_in_task, task.linear_out_task)]
    if all(w is not None for w in weights) and weights[0].ndim != weights[1].ndim:
        raise StatePluginError(
            f"expert LoRA of {prefix!r} uses shared outer factors (--experts-shared-outer-loras); "
            "canonical sync needs one adapter per expert for both factors")


def _refuse_ungathered_experts(task: Any, side: Any) -> None:
    """Bridge exports the adapters of SequentialMLP experts (``local_experts``)
    without an EP gather, so the main rank would miss the other ranks' experts."""

    if ".local_experts." in getattr(task, "global_base_prefix", "") and int(side.mapping.ep_size) > 1:
        raise StatePluginError(
            f"expert LoRA on SequentialMLP experts ({task.global_base_prefix!r}) under expert "
            "parallelism: Megatron-Bridge exports only each rank's own experts; use grouped GEMM "
            "experts (--moe-grouped-gemm) or EP 1")


def adapter_bindings(actor: Any) -> tuple[AdapterBinding, ...]:
    """Resolve (and cache) adapter bindings via Megatron-Bridge conversion tasks.

    Tests (and alternative backends) may preset ``actor._yeto_adapter_bindings``.
    """

    cached = getattr(actor, "_yeto_adapter_bindings", None)
    if cached is not None:
        return tuple(cached)

    # Upstream's cached bridge: Miles owns the remote-code decision for its checkpoint.
    from miles.backends.megatron_utils.hf_export import _get_hf_bridge

    bridge = _get_hf_bridge(actor.args.hf_checkpoint)
    model_bridge = getattr(bridge, "_model_bridge", None)
    build_tasks = getattr(model_bridge, "build_adapter_conversion_tasks", None)
    if build_tasks is None:
        raise StatePluginError("Megatron-Bridge lacks adapter conversion tasks")
    bindings = []
    policy = packed_adapter_policy()
    tasks_by_base = build_tasks(actor.model)
    for base_name in sorted(tasks_by_base):
        for task in sorted(tasks_by_base[base_name], key=lambda t: t.adapter_key or ""):
            if policy is None:
                _refuse_unsupported_expert_layout(task)
            for side in (task.linear_in_task, task.linear_out_task):
                if side.param_weight is None:
                    continue
                packed_name = None if policy is None else policy.packed_name(side)
                if packed_name is not None:
                    bindings.append(AdapterBinding(_canonical(packed_name), side.param_weight,
                                                   _no_conversion, _no_conversion, packed=True))
                    continue
                if getattr(task, "requires_expert_splits", False):
                    which = "linear_in" if side is task.linear_in_task else "linear_out"
                    bindings.extend(_grouped_expert_bindings(model_bridge, task, side, which))
                    continue
                _refuse_ungathered_experts(task, side)
                name = _canonical(_bridge_hf_name(side.mapping))

                def to_hf(tensor, _side=side):
                    return next(iter(_side.mapping.megatron_to_hf(tensor, _side.megatron_module).values()))

                def from_hf(tensor, _side=side):
                    return _bridge_local_shard(_side.mapping, _side.param_weight, tensor)

                bindings.append(AdapterBinding(name, side.param_weight, to_hf, from_hf))
    names = [b.name for b in bindings]
    if not names or len(names) != len(set(names)):
        raise StatePluginError("Megatron produced an empty or duplicate LoRA mapping")
    trainable = {id(p) for chunk in actor.model for p in chunk.parameters() if p.requires_grad}
    if {id(b.parameter) for b in bindings} != trainable:
        raise StatePluginError("adapter conversion does not cover every trainable parameter")
    actor._yeto_adapter_bindings = tuple(sorted(bindings, key=lambda b: b.name))
    return actor._yeto_adapter_bindings


def _model_parallel(actor: Any) -> bool:
    args = actor.args
    return any(
        int(getattr(args, name, 1) or 1) > 1
        for name in (
            "tensor_model_parallel_size",
            "pipeline_model_parallel_size",
            "expert_model_parallel_size",
        )
    )


def _is_main_rank(actor: Any) -> bool:
    flag = getattr(actor, "_is_first_replica_megatron_main_rank", None)
    if flag is not None:
        return bool(flag)
    try:
        import torch.distributed as dist
    except ImportError:  # pragma: no cover
        return True
    return not dist.is_initialized() or dist.get_rank() == 0


def _barrier() -> None:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist.barrier()


@contextmanager
def trainer_resident(actor: Any):
    """Run a state plugin on a resident trainer, restoring its residency.

    Upstream ``--offload-train`` actors start asleep (``sleep()`` at the end of
    init) and ``update_weights`` works while asleep, so export/apply can be
    reached with the Megatron memory paused and the process groups destroyed.
    Wake the actor for the plugin and put it back to sleep afterwards.
    """

    asleep = bool(getattr(actor, "_asleep", False)) and bool(
        getattr(getattr(actor, "args", None), "offload_train", False)
    )
    if asleep:
        actor.wake_up()
    try:
        yield
    finally:
        if asleep:
            actor.sleep()


# --------------------------------------------------------------------------
# Plugins (signature: fn(actor, **kwargs))
# --------------------------------------------------------------------------


def export_state(actor: Any, *, policy_version: int) -> dict[str, Any] | None:
    """Canonical FP32 PEFT tensors on the first-replica main rank, else ``None``."""

    install_grad_norm_recorder()
    with trainer_resident(actor):
        return _export_state(actor, policy_version=policy_version)


def _digest_staging(actor: Any) -> Any:
    """The pinned host buffer this trainer's digests reuse every round. A
    deferred digest still hashing it is waited for first."""
    from yeto.rl.engine.policy_digest import HostStaging

    _wait_deferred_digest(actor)
    staging = getattr(actor, "_yeto_digest_staging", None)
    if staging is None:
        staging = actor._yeto_digest_staging = HostStaging()
    return staging


def export_digest(
    actor: Any, *, policy_version: int, base_model_revision: str, lora_config_hash: str,
    deferred: bool = False,
) -> dict[str, Any] | None:
    """rl-publish-fastpath: :func:`export_state` on the trainer, but return only the
    publication digests (policy tensor hash, payload hash/bytes, specs) instead of
    the tensors.  The hash definitions are those of ``yeto.rl.core.policy_tensor_hash``
    and ``publish.payload_digest`` (see ``policy_digest``); only where they run moves.

    ``deferred`` (sync colocated mode): return once the tensors are staged on the
    host (layout only, ``"deferred": True``) and hash them in a thread of this
    process, so the trainer can offload meanwhile; :func:`collect_digest` returns
    the digest (the same values)."""

    from yeto.rl.engine.policy_digest import digest_canonical_tensors, layout_hash_of

    import time

    started = time.monotonic()
    install_grad_norm_recorder()
    with trainer_resident(actor):
        # the tensors are only hashed here, so they may be staged in one pinned buffer
        exported = _export_state(actor, policy_version=policy_version, staging=_digest_staging(actor))
    export_seconds = round(time.monotonic() - started, 3)
    if exported is None:
        return None
    tensors = exported["tensors"]
    specs = [(name, tuple(int(d) for d in value.shape)) for name, value in sorted(tensors.items())]

    def digest() -> Any:
        return digest_canonical_tensors(
            tensors,
            base_model_revision=base_model_revision,
            lora_config_hash=lora_config_hash,
            layout_hash=layout_hash_of(specs),
        )

    out = {"policy_version": int(policy_version), "export_seconds": export_seconds,
           "weights": current_weights_version()}
    if not deferred:
        return {**out, "digest": digest().to_wire()}
    from concurrent.futures import ThreadPoolExecutor

    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="yeto-digest-deferred")
    actor._yeto_deferred_digest = (int(policy_version), pool.submit(digest))
    pool.shutdown(wait=False)
    return {**out, "deferred": True, "specs": [[n, list(shape)] for n, shape in specs]}


def collect_digest(actor: Any, *, policy_version: int) -> dict[str, Any] | None:
    """The digest of the deferred :func:`export_digest` of ``policy_version`` (waits
    for its hashing thread). Reads no trainer state (the trainer may be offloaded);
    ``None`` on ranks that export nothing."""
    pending = getattr(actor, "_yeto_deferred_digest", None)
    if pending is None:
        if not _is_main_rank(actor):
            return None
        raise StatePluginError(f"no deferred digest of policy v{policy_version} on this rank")
    version, future = pending
    actor._yeto_deferred_digest = None
    if version != int(policy_version):
        raise StatePluginError(f"the deferred digest is of policy v{version}, not v{policy_version}")
    return {"policy_version": version, "digest": future.result().to_wire()}


def _wait_deferred_digest(actor: Any) -> None:
    """The staged tensors of a deferred digest are views of the reused buffer: let an
    uncollected hashing finish before the buffer is written again."""
    pending = getattr(actor, "_yeto_deferred_digest", None)
    if pending is not None:
        try:
            pending[1].result()
        except Exception:  # noqa: BLE001 - collect_digest reports it; only the buffer matters here
            pass


FULL_SHARD_PREFIX = b"yeto-rl-full-parameter-shard-v1\0"


MODEL_COMPANION_MODULE_NAME = "model_companion"  # ModelCompanionInstallationUtils.install's add_module name


def is_companion_parameter(name: str) -> bool:
    """Mirror of upstream ``ModelCompanionInstallationUtils.is_companion_parameter``
    (``"model_companion" in name.split(".")``), usable where Miles is not importable."""
    return MODEL_COMPANION_MODULE_NAME in name.split(".")


def model_companions(model: Sequence[Any]) -> list[Any]:
    """Upstream's ``ModelCompanion`` submodules of the model chunks."""
    from miles.backends.training_utils.model_companion import _get_companions_of_model

    return list(_get_companions_of_model(model))


def export_full_digest(actor: Any, *, policy_version: int) -> dict[str, Any]:
    """Plugin of a no-sync full-parameter island: hash this rank's model shard.

    Every rank returns its own shard digest (name, dtype, shape and raw bytes of
    each local parameter, sorted by name); the caller combines the ranks in
    ``run_plugin`` order.  No tensor leaves the trainer and no collective runs.
    The main rank also reports its weights version (rl-publish-fastpath).
    """

    import hashlib
    import time

    import torch

    install_grad_norm_recorder()
    started = time.monotonic()
    digest = hashlib.sha256(FULL_SHARD_PREFIX)
    total = 0
    count = 0
    with trainer_resident(actor):
        named: dict[str, Any] = {}
        for index, chunk in enumerate(actor.model):
            for name, param in chunk.named_parameters():
                # upstream's ModelCompanion (sample_consumptions, weight_version) is
                # a submodule: its parameters change every step and differ between
                # islands, so the same weights would hash differently
                if is_companion_parameter(name):
                    continue
                named[f"{index}.{name}"] = param
        for name in sorted(named):
            value = named[name].detach()
            if value.device.type != "cpu":
                value = value.to("cpu")
            value = value.contiguous()
            encoded = name.encode("utf-8")
            digest.update(len(encoded).to_bytes(4, "little"))
            digest.update(encoded)
            digest.update(f"{value.dtype}|{list(value.shape)}".encode("ascii"))
            raw = value.view(torch.uint8) if value.dim() else value.reshape(1).view(torch.uint8)
            digest.update(memoryview(raw.numpy()).cast("B"))
            total += raw.numel()
            count += 1
    return {
        "policy_version": int(policy_version),
        "shard_hash": digest.hexdigest(),
        "shard_bytes": total,
        "shard_tensors": count,
        "hash_seconds": round(time.monotonic() - started, 3),
        "weights": current_weights_version() if _is_main_rank(actor) else None,
    }


def is_native_flash_next(actor: Any) -> bool:
    """Qwen3.8-Flash-Next (qwen4_exp) trains through Miles' native LoRA plugin.

    The pinned Megatron-Bridge has no qwen4_exp bridge, so ``adapter_bindings``
    cannot resolve its adapters; the learner marks the run explicitly
    (``yeto_rl_native_lora_export``) and this module dispatches on that.
    """

    return ext_attr(getattr(actor, "args", None), "rl_native_lora_export", None) == "qwen3_8_next"


# recipes whose LoRA lives in Miles' native adapter slots (raw bridge mode)
NATIVE_SLOTS_EXPORTS = frozenset({"kimi_k31", "deepseek_v41"})


def is_native_slots(actor: Any) -> bool:
    """Kimi-K3.1 LoRA trains in Miles' raw bridge mode: its adapter is read and written
    through Miles' adapter slots (:mod:`.native_slots_state`), not Bridge conversion
    tasks. The learner marks the run (``yeto_rl_native_lora_export = "kimi_k31"``)."""

    return ext_attr(getattr(actor, "args", None), "rl_native_lora_export", None) in NATIVE_SLOTS_EXPORTS


def _export_native_slots(actor: Any, *, policy_version: int, staging: Any = None) -> dict[str, Any] | None:
    from yeto.rl.engine.policy_digest import NonFiniteTensor, stage_f32_on_host

    from . import native_slots_state

    try:
        tensors = native_slots_state.export_tensors(actor, is_main=_is_main_rank(actor))
    except native_slots_state.NativeSlotsError as error:
        raise StatePluginError(str(error)) from None
    if tensors is None:
        return None
    try:
        out = stage_f32_on_host(tensors, staging)
    except NonFiniteTensor as error:
        raise StatePluginError(str(error)) from None
    return {"policy_version": int(policy_version), "tensors": out}


def _flash_next_exporter() -> Callable[[Any], Iterable[Any]]:
    from miles_plugins.models.qwen3_8_next.lora import export_qwen3_8_next_lora_hf_chunks

    return export_qwen3_8_next_lora_hf_chunks


_FN_LAYER_RE = re.compile(r"\.layers\.(\d+)\.")
# Tensors per layer emitted by Miles c35702e ``export_qwen3_8_next_lora_hf_chunks``:
# GDN attention 5 projections x A/B, QSA q/k/v/o x A/B, shared expert
# gate/up/down x A/B, routed experts gate_up/down x A/B (every layer is MoE).
_FN_ATTN_TENSORS = {"linear_attn": 10, "self_attn": 8}
_FN_MLP_TENSORS = {"mlp.shared_expert": 6, "mlp.experts": 4}


def _fn_layer(name: str) -> int:
    match = _FN_LAYER_RE.search(name)
    if match is None:
        raise StatePluginError(f"Flash-Next LoRA tensor {name!r} has no layer index")
    return int(match.group(1))


def merge_pp_stage_exports(stages: Sequence[Mapping[str, Any]], *, num_layers: int | None = None) -> dict[str, Any]:
    """Merge per-PP-stage Flash-Next exports (stage order) into one full-model dict.

    Miles names adapters with Megatron's global ``layer_number - 1``, so names
    are already global: nothing is renumbered.  Refuses duplicate names across
    stages, overlapping / out-of-order stage layer ranges, missing layers and
    layers whose tensor count is not GDN/QSA attention + shared + routed experts.
    """

    merged: dict[str, Any] = {}
    previous_max = -1
    for index, stage in enumerate(stages):
        if not stage:
            raise StatePluginError(f"Flash-Next PP stage {index} exported no LoRA tensors")
        layers = {_fn_layer(name) for name in stage}
        if min(layers) <= previous_max:
            raise StatePluginError(
                f"Flash-Next PP stage {index} layers {sorted(layers)} overlap or precede earlier stages "
                f"(max {previous_max}); names must carry global layer indices")
        previous_max = max(layers)
        for name, value in stage.items():
            if name in merged:
                raise StatePluginError(f"duplicate Flash-Next LoRA tensor {name!r} across PP stages")
            merged[name] = value
    per_layer: dict[int, list[str]] = {}
    for name in merged:
        per_layer.setdefault(_fn_layer(name), []).append(name)
    expected_layers = range(num_layers) if num_layers else range(max(per_layer) + 1)
    missing = sorted(set(expected_layers) - set(per_layer))
    extra = sorted(set(per_layer) - set(expected_layers))
    if missing or extra:
        raise StatePluginError(f"Flash-Next LoRA export missing layers {missing} / unexpected layers {extra}")
    for layer, names in sorted(per_layer.items()):
        attention = [kind for kind in _FN_ATTN_TENSORS if any(f".{kind}." in n for n in names)]
        if len(attention) != 1:
            raise StatePluginError(f"Flash-Next layer {layer} has attention kinds {attention}")
        want = _FN_ATTN_TENSORS[attention[0]] + sum(_FN_MLP_TENSORS.values())
        if len(names) != want:
            raise StatePluginError(f"Flash-Next layer {layer} exported {len(names)} tensors, expected {want}")
    return merged


def _torch_group(group: Any) -> Any:
    """The registered torch ProcessGroup behind a Miles ``ReloadableProcessGroup``."""

    inner = group.__dict__.get("group") if hasattr(group, "__dict__") else None
    return inner if inner is not None else group


def _pp_gather_default(local: dict[str, Any] | None, is_main: bool) -> list[dict[str, Any] | None] | None:
    """Gather each PP stage's export to the main rank over the PP group.

    Only the PP group that contains the main rank carries tensors (one tiny
    flag all-gather per group decides); others send ``None``.  Returns the
    stage-ordered list on the main rank, ``None`` elsewhere.  Without PP (or
    without torch.distributed) the local export is the whole model.
    """

    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return [local] if is_main else None
    from megatron.core import mpu

    if mpu.get_pipeline_model_parallel_world_size() <= 1:
        return [local] if is_main else None
    # Miles wraps groups in ReloadableProcessGroup; torch's gather_object resolves
    # ``dst`` through the group registry, which only knows the inner group.
    group = _torch_group(mpu.get_pipeline_model_parallel_group())
    size = dist.get_world_size(group)
    flags: list[Any] = [None] * size
    dist.all_gather_object(flags, (bool(is_main), dist.get_rank()), group=group)
    mains = [rank for flag, rank in flags if flag]
    if not mains:
        return None
    if len(mains) != 1:
        raise StatePluginError(f"multiple Flash-Next main ranks in one PP group: {mains}")
    gathered: list[Any] | None = [None] * size if is_main else None
    dist.gather_object(local, gathered, dst=mains[0], group=group)
    return gathered  # PP group ranks are in stage order


def _export_flash_next(actor: Any, *, policy_version: int, exporter=None, pp_gather=None) -> dict[str, Any] | None:
    """Fingerprint export for the no-sync Flash-Next island.

    Uses Miles' own collective HF export (every rank must call it: TP/EP
    gathers inside one PP stage). Names are Miles' SGLang adapter names
    (``model.language_model.layers.N...lora_{A,B}.weight`` with global N, q/k/v
    share one A, expert tensors padded to ``--lora-rank``) under the canonical
    prefix; values are the bf16 model copies upcast to fp32.  Miles only covers
    the local PP stage, so every stage's export is gathered over the PP group
    to the main rank (last stage) and merged into the full model.  The layout is
    learned from the first export (MilesPolicyState with
    ``expected_layout_hash=None``) and pinned after.  The state is never applied
    back (``apply_state`` refuses Flash-Next).
    """

    import torch

    exporter = exporter or _flash_next_exporter()
    pp_gather = pp_gather or _pp_gather_default
    is_main = _is_main_rank(actor)
    # Miles' TP/EP gathers leave stage-complete tensors on every rank; keep
    # them only on the main rank's PP peers (same TP/DP coordinates).
    retain = is_main or _tp_ep_leader(actor)
    tensors: dict[str, Any] = {}
    with torch.no_grad():
        for chunk in exporter(actor.model):
            for raw_name, value in chunk:
                name = _canonical(raw_name)
                if name in tensors:
                    raise StatePluginError(f"duplicate Flash-Next LoRA tensor {name!r}")
                tensors[name] = (
                    value.detach().to(device="cpu", dtype=torch.float32).contiguous().clone()
                    if retain
                    else None
                )
    if not tensors:
        raise StatePluginError("Flash-Next native LoRA export produced no tensors")
    stages = pp_gather(tensors if retain else None, is_main)
    if not is_main:
        return None
    if not stages or any(stage is None for stage in stages):
        raise StatePluginError("Flash-Next PP gather is missing a stage export")
    num_layers = getattr(getattr(actor, "args", None), "num_layers", None)
    merged = merge_pp_stage_exports(stages, num_layers=int(num_layers) if num_layers else None)
    print(
        "[rl] Flash-Next native LoRA export: per-PP-stage tensors "
        f"{[len(stage) for stage in stages]}, merged {len(merged)}",
        flush=True,
    )
    for name, value in merged.items():
        if not torch.isfinite(value).all().item():
            raise StatePluginError(f"{name!r} contains NaN or Inf")
    return {"policy_version": int(policy_version), "tensors": dict(sorted(merged.items()))}


def _tp_ep_leader(actor: Any) -> bool:
    """Miles' main-rank test minus the last-stage clause: the main rank's PP peers."""

    try:
        import torch.distributed as dist
        from megatron.core import mpu
    except ImportError:  # pragma: no cover
        return False
    if not (dist.is_available() and dist.is_initialized()):
        return False
    return (
        mpu.get_tensor_model_parallel_rank() == 0
        and mpu.get_data_parallel_rank(with_context_parallel=True) == 0
    )


def _export_state(actor: Any, *, policy_version: int, staging: Any = None) -> dict[str, Any] | None:
    """``staging`` (a :class:`~yeto.rl.engine.policy_digest.HostStaging`): copy the
    tensors into its pinned buffer with one GPU synchronization; the result is then
    only valid until the next call with it (digest path). Same values either way."""

    import torch

    from yeto.rl.engine.policy_digest import NonFiniteTensor, stage_f32_on_host

    if is_native_flash_next(actor):
        return _export_flash_next(actor, policy_version=policy_version)
    if is_native_slots(actor):
        return _export_native_slots(actor, policy_version=policy_version, staging=staging)
    bindings = adapter_bindings(actor)
    params = _unique_parameters(bindings)
    tensors: dict[str, Any] = {}
    with torch.no_grad():
        # Packed and grouped-expert parameters export one tensor per expert only through the Bridge.
        if (_model_parallel(actor) or _packed_policy_for(actor, bindings) is not None
                or any(b.slot is not None for b in bindings)):
            tensors = _collective_export(actor, bindings)
        else:
            masters = full_masters(getattr(actor, "optimizer", None), params)
            for b, master in zip(bindings, masters, strict=True):
                tensors[b.name] = b.to_hf(master)
        if not _is_main_rank(actor):
            return None
        try:
            out = stage_f32_on_host(tensors, staging)
        except NonFiniteTensor as error:
            raise StatePluginError(str(error)) from None
    assert_grad_flow_intact(actor.model, params)
    return {"policy_version": int(policy_version), "tensors": out}


def _unique_parameters(bindings: Sequence[AdapterBinding]) -> list[Any]:
    """Each bound parameter once, in binding order (grouped experts share one)."""

    seen: dict[int, Any] = {}
    for b in bindings:
        seen.setdefault(id(b.parameter), b.parameter)
    return list(seen.values())


def _collective_export(actor: Any, bindings: Sequence[AdapterBinding]) -> dict[str, Any]:
    """TP/PP/EP: Bridge adapter export is collective; masters exposed per rank."""

    import torch
    from miles.backends.megatron_utils.hf_export import _get_hf_bridge
    from miles.utils import megatron_bridge_utils

    bridge = _get_hf_bridge(actor.args.hf_checkpoint)
    retain = _is_main_rank(actor)
    expected = {b.name for b in bindings}
    tensors: dict[str, Any] = {}
    names: set[str] = set()
    params = _unique_parameters(bindings)
    opt = getattr(actor, "optimizer", None)
    policy = _packed_policy_for(actor, bindings)
    if policy is not None:
        _require_packed_export_fits(policy, bindings)
    # DistributedOptimizer (e.g. EP>1 with dense DP>1): no main_param on the
    # parameter; gather the full FP32 master within each owning leaf's DP group.
    masters = full_masters(opt, params) if needs_gather(opt, params) else None
    if policy is not None:
        # Frozen slots are checked once in the packed masters; the per-expert
        # copies of frozen experts are dropped from the export below.
        by_param = dict(zip((id(p) for p in params), masters or [master_of(p) for p in params], strict=True))
        for b in bindings:
            if b.packed:
                policy.check_frozen_slots(b.name, by_param[id(b.parameter)])
        carried = policy.carried_names()
        expected = {b.name for b in bindings if not b.packed}
    with masters_as_module_parameters(actor.model, params, masters):
        with megatron_bridge_utils.patch_megatron_model(actor.model):
            for item in bridge.export_adapter_weights(actor.model, cpu=False, show_progress=False):
                name = _canonical(item[0])
                if policy is not None and policy.is_expert_name(name) and name not in carried:
                    continue
                names.add(name)
                if retain:
                    value = item[1].detach().to(device="cpu", dtype=torch.float32).contiguous()
                    prev = tensors.get(name)
                    if prev is not None and not torch.equal(prev, value):
                        raise StatePluginError(f"conflicting collective LoRA tensor {name!r}")
                    tensors[name] = value
    # Local bindings only cover this rank's stage; the exported name set is global.
    if retain and not expected <= names:
        raise StatePluginError(f"collective LoRA export misses local tensors: {sorted(expected - names)[:4]}")
    if policy is not None:
        _require_carried(policy, names, "exported")
    return tensors


def _optimizer_children(optimizer: Any) -> list[Any]:
    return list(getattr(optimizer, "chained_optimizers", None) or (optimizer,))


def _copy_masters_to_model(actor: Any, bindings: Sequence[AdapterBinding]) -> None:
    if all(getattr(b.parameter, "main_param", None) is None for b in bindings):
        return  # FP32 params are their own masters
    for child in _optimizer_children(actor.optimizer):
        copy = getattr(child, "_copy_main_params_to_model_params", None)
        if copy is None:
            raise StatePluginError("Megatron optimizer lacks main-to-model copy")
        copy()


def reset_optimizer_moments(optimizer: Any) -> None:
    """Zero moments in place; the optimizer object and its param groups survive."""

    try:
        from miles.backends.megatron_utils.optimizer_state_reset import reset_optimizer_states
    except ImportError:
        reset_optimizer_states = None
    if reset_optimizer_states is not None:
        reset_optimizer_states(optimizer)
        return
    import torch

    def leaves(opt):
        for attr in ("chained_optimizers", "sub_optimizers"):
            if hasattr(opt, attr):
                for child in getattr(opt, attr):
                    yield from leaves(child)
                return
        inner = getattr(opt, "optimizer", None)
        yield from (leaves(inner) if inner is not None else (opt,))

    for leaf in leaves(optimizer):
        for state in leaf.state.values():
            for key, value in state.items():
                if key == "step":
                    if isinstance(value, torch.Tensor):
                        value.zero_()
                    else:
                        state[key] = 0
                elif key in ("exp_avg", "exp_avg_sq", "momentum_buffer", "moment2_buffer"):
                    value.zero_()


def align_scheduler(actor: Any, local_step: int) -> int:
    """Scheduler progress := ``local_step`` optimizer steps (in samples, as Megatron counts)."""

    scheduler = getattr(actor, "opt_param_scheduler", None)
    batch = int(actor.args.global_batch_size)
    target = int(local_step) * batch
    if scheduler is None or batch <= 0 or scheduler.num_steps % batch:
        raise StatePluginError("Megatron scheduler progress is not an integral optimizer step")
    if scheduler.num_steps > target:
        raise StatePluginError(
            f"Megatron scheduler ({scheduler.num_steps // batch} steps) is ahead of local step {local_step}"
        )
    if scheduler.num_steps < target:
        scheduler.step(increment=target - scheduler.num_steps)
    return target


def apply_state(
    actor: Any,
    *,
    tensors: Mapping[str, Any],
    policy_version: int,
    local_step: int,
    optimizer: str,
) -> dict[str, Any]:
    """Write canonical tensors into FP32 masters, then the model copies.

    Returns an identical summary on every rank.
    """

    install_grad_norm_recorder()
    bump_weights_version()  # rl-publish-fastpath: written (or partly) from here on
    with trainer_resident(actor):
        return _apply_state(
            actor,
            tensors=tensors,
            policy_version=policy_version,
            local_step=local_step,
            optimizer=optimizer,
        )


def _apply_state(
    actor: Any,
    *,
    tensors: Mapping[str, Any],
    policy_version: int,
    local_step: int,
    optimizer: str,
) -> dict[str, Any]:

    import torch

    if optimizer not in OPTIMIZER_MODES:
        raise StatePluginError(f"optimizer mode must be one of {OPTIMIZER_MODES}")
    if is_native_flash_next(actor):
        # The no-sync Flash-Next island never applies a state; its export is a
        # lossy (bf16, tied q/k/v A, padded) fingerprint, not an apply contract.
        raise StatePluginError("Flash-Next native LoRA has no apply_state contract (no-sync only)")
    if is_native_slots(actor):
        return _apply_native_slots(actor, tensors=tensors, policy_version=policy_version,
                                   local_step=local_step, optimizer=optimizer)
    bindings = adapter_bindings(actor)
    params = _unique_parameters(bindings)
    policy = _packed_policy_for(actor, bindings)
    unpacked = [b for b in bindings if not b.packed]
    packed = [b for b in bindings if b.packed]
    local = {b.name for b in unpacked}
    incoming = set(tensors)
    if policy is not None:
        _require_carried(policy, incoming, "applied")
        incoming = {name for name in incoming if not policy.is_expert_name(name)}
    # Under PP a rank holds a stage; every local tensor must be supplied and
    # (single-stage) nothing unknown may be supplied.
    missing = sorted(local - incoming)
    extra = sorted(incoming - local) if not _model_parallel(actor) else []
    if missing or extra:
        raise StatePluginError(f"global LoRA mapping mismatch: missing={missing[:4]}, extra={extra[:4]}")
    with torch.no_grad():
        for name, value in tensors.items():
            if value.dtype != torch.float32 or not torch.isfinite(value).all().item():
                raise StatePluginError(f"{name!r} is not finite FP32")
        targets = _apply_targets(unpacked, tensors)
        slot_writes = [
            (master_of(b.parameter), policy.slot_writes(b.name, tuple(b.parameter.shape), tensors))
            for b in packed
        ]
        scheduler_samples = align_scheduler(actor, local_step)
        opt = getattr(actor, "optimizer", None)
        written = _unique_parameters(unpacked)
        sharded = write_masters(opt, written, [targets[id(p)] for p in written])
        for master, writes in slot_writes:
            master[writes.frozen].zero_()
            for slot, value in writes.updates:
                master[slot].copy_(value)
        if not sharded:
            _copy_masters_to_model(actor, bindings)
    _barrier()
    if optimizer == "reset":
        reset_optimizer_moments(actor.optimizer)
    refresh_actor_backup(actor)
    assert_grad_flow_intact(actor.model, params)
    return {
        "policy_version": int(policy_version),
        "tensors": len(tensors),
        "optimizer": optimizer,
        "scheduler_samples": scheduler_samples,
    }


def _apply_targets(bindings: Sequence[AdapterBinding], tensors: Mapping[str, Any]) -> dict[int, Any]:
    """This rank's master value of every bound parameter (keyed by ``id``).

    A grouped-expert parameter stacks its local experts' tensors in slot order;
    every slot must be bound exactly once.
    """

    import torch

    singles: dict[int, Any] = {}
    slots: dict[int, dict[int, Any]] = {}
    for b in bindings:
        value = b.from_hf(tensors[b.name].to(device=b.parameter.device))
        if b.slot is None:
            singles[id(b.parameter)] = (b, value)
        else:
            slots.setdefault(id(b.parameter), {})[b.slot] = value
    targets = {}
    for key, (b, value) in singles.items():
        if value.numel() != b.parameter.numel():
            raise StatePluginError(f"global LoRA shape mismatch for {b.name!r}")
        targets[key] = value.reshape(b.parameter.shape)
    shapes = {id(b.parameter): tuple(b.parameter.shape) for b in bindings}
    for key, by_slot in slots.items():
        if sorted(by_slot) != list(range(shapes[key][0])):
            raise StatePluginError(f"grouped-expert LoRA slots {sorted(by_slot)} do not cover {shapes[key][0]} experts")
        targets[key] = torch.stack([by_slot[i] for i in range(len(by_slot))])
    return targets


def _apply_native_slots(actor: Any, *, tensors: Mapping[str, Any], policy_version: int,
                        local_step: int, optimizer: str) -> dict[str, Any]:
    """:func:`_apply_state` over Miles' adapter slots (Kimi-K3.1 LoRA, :mod:`.native_slots_state`)."""
    import torch

    from . import native_slots_state

    with torch.no_grad():
        for name, value in tensors.items():
            if value.dtype != torch.float32 or not torch.isfinite(value).all().item():
                raise StatePluginError(f"{name!r} is not finite FP32")
        scheduler_samples = align_scheduler(actor, local_step)
        try:
            native_slots_state.apply_tensors(actor, tensors)
        except native_slots_state.NativeSlotsError as error:
            raise StatePluginError(str(error)) from None
    _barrier()
    if optimizer == "reset":
        reset_optimizer_moments(actor.optimizer)
    refresh_actor_backup(actor)
    params = list(actor.adapter_slots.slot_parameters(0))
    assert_grad_flow_intact(actor.model, params)
    return {
        "policy_version": int(policy_version),
        "tensors": len(tensors),
        "optimizer": optimizer,
        "scheduler_samples": scheduler_samples,
    }


# Megatron's per-step grad norms, recorded in this rank's process. Upstream
# ``train`` does not return them, and once the step is done the optimizer's
# ``get_grad_norm`` recomputes over already-consumed buffers (observed 0.0 on
# GPU while Miles logged a non-zero ``train/grad_norm``).
_STEP_GRAD_NORMS: list[float] = []
# LR each optimizer step applies, read on entry to ``train_one_step`` (before
# ``optimizer.step()`` and the scheduler step that follows it); upstream logs
# only the post-step LR (fix-decoupled-lr-schedule).
_STEP_APPLIED_LRS: list[float] = []
# Per optimizer step: ``pg_clipfrac`` from the loss dict ``train_one_step``
# returns (last pipeline stage only) and the step's loss token count. Upstream
# returns only micro-batch-averaged metrics, so the token count is None.
_STEP_LOSSES: list[dict[str, float | None]] = []
_CLIPFRAC_KEYS = ("pg_clipfrac", "train/pg_clipfrac")
_RECORDER_INSTALLED = False


def install_grad_norm_recorder() -> bool:
    """Wrap upstream ``train_one_step`` to record the grad norm it returns.

    Idempotent; called from every state plugin, and the trainer installs it in
    every actor process before the first training step (ACTOR_RECORDERS).
    """

    global _RECORDER_INSTALLED
    if _RECORDER_INSTALLED:
        return True
    try:
        from miles.backends.megatron_utils import model as megatron_model
    except ImportError:
        return False
    original = getattr(megatron_model, "train_one_step", None)
    if original is None:
        return False

    def train_one_step(*args: Any, **kwargs: Any):
        _record_applied_lr(original, args, kwargs)
        _arm_grad_audit(original, args, kwargs)
        _EV_STATS.clear()
        _POLICY_STATS.clear()
        try:
            if ext_attr(args[0] if args else kwargs.get("args"), "rl_profile_trainer", False):
                from .train_profile import profiled  # observation (--rl-profile-trainer)

                result = profiled(original, *args, **kwargs)
            else:
                result = original(*args, **kwargs)
        finally:
            bump_weights_version()  # rl-publish-fastpath: any step may have written weights
        try:
            norm = result[1]
            _STEP_GRAD_NORMS.append(float(norm.item() if hasattr(norm, "item") else norm))
        except (TypeError, IndexError, ValueError):
            pass
        _record_step_losses(result)
        return result

    megatron_model.train_one_step = train_one_step
    _RECORDER_INSTALLED = True
    # Opt-in until verified on GPU (hot path: per-micro-batch tensor reductions).
    if os.environ.get("YETO_POLICY_METRICS") == "1":
        install_policy_metrics_recorder()
    # yeto/dual_clipfrac (k31 pins; ports-v1's fork reports dual_clipfrac itself):
    # a pass-through unless the run sets eps_clip_c.
    if _pin_lacks_fork_dual_clipfrac():
        try:
            install_dual_clipfrac_recorder()
        except ImportError as exc:  # an observation metric never stops the trainer; said loudly
            import sys

            print(f"[yeto] {DUAL_CLIPFRAC_KEY} is not reported: {exc!r}", file=sys.stderr, flush=True)
    return True


# rl-algo-supplement follow-up: per optimizer step, sufficient
# statistics of the advantages Miles trains on and of the PPO ratio against the clip
# bounds.  Observation only: the wrapped functions' return values are passed through
# untouched.  Per rank (no data-parallel / CP reduction).  Reset on entry to
# train_one_step; written into the step-loss record by ``_record_step_losses``.
_POLICY_STATS: dict[str, float] = {}
_POLICY_METRICS_INSTALLED = False
POLICY_STAT_KEYS = (
    "yeto/adv_tokens", "yeto/adv_token_mean", "yeto/adv_token_var",
    "yeto/adv_samples", "yeto/adv_sample_mean", "yeto/adv_sample_var",
    "yeto/ratio_tokens", "yeto/ratio_pos_adv_tokens", "yeto/ratio_neg_adv_tokens",
    "yeto/ratio_above_high_pos_adv", "yeto/ratio_below_low_neg_adv",
    "yeto/ratio_min", "yeto/ratio_max", "yeto/clip_eps_low", "yeto/clip_eps_high",
    "yeto/clipfrac_recomputed",
)


def _add(key: str, value: float) -> None:
    _POLICY_STATS[key] = _POLICY_STATS.get(key, 0.0) + float(value)


def accumulate_advantage_stats(advantages: Any, loss_masks: Any = None) -> None:
    """Token- and sample-level sums of the (loss-masked) advantages of one micro-batch.

    ``advantages`` / ``loss_masks``: per-sample 1-D tensors (Miles ``batch`` layout).
    """
    for i, adv in enumerate(advantages):
        adv = adv.detach().double().flatten()
        if loss_masks is not None and i < len(loss_masks) and loss_masks[i] is not None:
            mask = loss_masks[i].detach().flatten().bool()
            if mask.numel() == adv.numel():
                adv = adv[mask]
        if adv.numel() == 0:
            continue
        _add("_tok_n", adv.numel())
        _add("_tok_s", float(adv.sum()))
        _add("_tok_s2", float((adv * adv).sum()))
        m = float(adv.mean())
        _add("_smp_n", 1)
        _add("_smp_s", m)
        _add("_smp_s2", m * m)


def accumulate_ratio_stats(ppo_kl: Any, advantages: Any, eps_clip: float, eps_clip_high: float) -> None:
    """Counts behind ``pg_clipfrac`` for the standard PPO clip (tokens with A != 0 only:
    Miles zeroes ppo_kl and A on masked tokens, so those never count)."""
    import torch

    with torch.no_grad():
        kl = ppo_kl.detach().double().flatten()
        adv = advantages.detach().double().flatten()
        ratio = torch.exp(-kl)
        pos, neg = adv > 0, adv < 0
        active = pos | neg
        _add("_r_n", int(active.sum()))
        _add("_r_pos", int(pos.sum()))
        _add("_r_neg", int(neg.sum()))
        _add("_r_hi", int((pos & (ratio > 1 + eps_clip_high)).sum()))
        _add("_r_lo", int((neg & (ratio < 1 - eps_clip)).sum()))
        if bool(active.any()):
            r = ratio[active]
            lo, hi = float(r.min()), float(r.max())
            _POLICY_STATS["_r_min"] = min(_POLICY_STATS.get("_r_min", lo), lo)
            _POLICY_STATS["_r_max"] = max(_POLICY_STATS.get("_r_max", hi), hi)
        _POLICY_STATS["_eps_lo"] = float(eps_clip)
        _POLICY_STATS["_eps_hi"] = float(eps_clip_high)


def step_policy_stats(stats: dict[str, float] | None = None) -> dict[str, float]:
    """The step's ``yeto/*`` advantage and ratio metrics (population variances);
    keys without data are omitted, never filled in."""
    st = _POLICY_STATS if stats is None else stats
    out: dict[str, float] = {}
    n = st.get("_tok_n", 0.0)
    if n > 0:
        mean = st["_tok_s"] / n
        out.update({"yeto/adv_tokens": n, "yeto/adv_token_mean": mean,
                    "yeto/adv_token_var": max(st["_tok_s2"] / n - mean * mean, 0.0)})
    k = st.get("_smp_n", 0.0)
    if k > 0:
        mean = st["_smp_s"] / k
        out.update({"yeto/adv_samples": k, "yeto/adv_sample_mean": mean,
                    "yeto/adv_sample_var": max(st["_smp_s2"] / k - mean * mean, 0.0)})
    if "_eps_lo" in st:
        rn = st.get("_r_n", 0.0)
        out.update({"yeto/ratio_tokens": rn, "yeto/ratio_pos_adv_tokens": st.get("_r_pos", 0.0),
                    "yeto/ratio_neg_adv_tokens": st.get("_r_neg", 0.0),
                    "yeto/ratio_above_high_pos_adv": st.get("_r_hi", 0.0),
                    "yeto/ratio_below_low_neg_adv": st.get("_r_lo", 0.0),
                    "yeto/clip_eps_low": st["_eps_lo"], "yeto/clip_eps_high": st["_eps_hi"]})
        if "_r_min" in st:
            out.update({"yeto/ratio_min": st["_r_min"], "yeto/ratio_max": st["_r_max"]})
        if rn > 0:
            out["yeto/clipfrac_recomputed"] = (st.get("_r_hi", 0.0) + st.get("_r_lo", 0.0)) / rn
    return out


LOSS_HUB_LOSSES = "miles.backends.training_utils.loss.hub.losses"


def miles_module_or_absent(name: str) -> Any | None:
    """Import an upstream Miles module; None only when Miles itself is not
    installed (the CPU venv). With Miles present a missing module means the
    upstream path moved, which must fail loudly instead of switching a
    recorder off (the loss_hub -> loss/hub move went unnoticed this way)."""
    import importlib
    import sys
    from importlib.util import find_spec

    try:
        return importlib.import_module(name)
    except ImportError:
        if "miles" in sys.modules or find_spec("miles") is not None:
            raise
        return None


def install_policy_metrics_recorder() -> bool:
    """Wrap Miles ``policy_loss_function`` (advantage stats) and the
    ``compute_policy_loss`` it calls (ratio vs clip counts); idempotent."""

    global _POLICY_METRICS_INSTALLED
    if _POLICY_METRICS_INSTALLED:
        return True
    losses = miles_module_or_absent(LOSS_HUB_LOSSES)
    if losses is None:
        return False
    original_fn = getattr(losses, "policy_loss_function", None)
    original_cpl = getattr(losses, "compute_policy_loss", None)
    if original_fn is None:
        return False

    def policy_loss_function(args, batch, logits, sum_of_sample_mean):
        try:
            accumulate_advantage_stats(batch["advantages"], batch.get("loss_masks"))
        except (KeyError, RuntimeError, TypeError, ValueError, AttributeError):
            pass
        return original_fn(args, batch, logits, sum_of_sample_mean)

    losses.policy_loss_function = policy_loss_function
    if original_cpl is not None:
        def compute_policy_loss(ppo_kl, advantages, eps_clip, eps_clip_high, *rest, **kw):
            result = original_cpl(ppo_kl, advantages, eps_clip, eps_clip_high, *rest, **kw)
            try:
                accumulate_ratio_stats(ppo_kl, advantages, eps_clip, eps_clip_high)
            except (RuntimeError, TypeError, ValueError):
                pass
            return result

        losses.compute_policy_loss = compute_policy_loss
    _POLICY_METRICS_INSTALLED = True
    return True


# --------------------------------------------------------------------------
# yeto/dual_clipfrac: the fork's dual_clipfrac metric (ports-v1 2be012421), not
# ported to Miles k31/b8 and reproduced here from the two module-global names the
# k31 loss/hub policy_loss_function calls at call time:
#
# * ``losses.policy_loss_function`` (wrapped) opens a per-call tap in a
#   contextvar carrying its ``sum_of_sample_mean``;
# * ``losses.response_layout`` (wrapped, only while a tap is open) hands the loss
#   a view of its layout that records the reducer the loss rebuilds with the
#   TIS / RS masks (``layout.reducer(modified_response_masks)``), which is the
#   reducer the fork reduced dual_clipfrac with;
# * ``losses.compute_policy_loss`` (wrapped) computes the fork's per-token
#   indicator from its inputs (ppo_kl, clean_advantages, eps_clip, eps_clip_high,
#   eps_clip_c), with the fork's eager ops (``compute_dual_clipfrac``);
#
# and, after the loss returns, ``metrics["yeto/dual_clipfrac"]`` = that reducer
# of the indicator, detached. Reported only when dual-clip is on (``eps_clip_c``
# set) and the default variant runs (the fork reported it only there); the loss,
# its gradient and every other metric are untouched.
# --------------------------------------------------------------------------
DUAL_CLIPFRAC_KEY = "yeto/dual_clipfrac"
LOSS_HUB_MATH_UTILS = "miles.backends.training_utils.loss.hub.math_utils"
_DUAL_CLIPFRAC_INSTALLED = False


class _DualClipTap:
    """One ``policy_loss_function`` call with dual-clip on."""

    __slots__ = ("reducer", "indicator")

    def __init__(self, reducer: Any) -> None:
        self.reducer = reducer  # the reducer the loss reduces its metrics with last
        self.indicator: Any = None


class _ReducerRecordingLayout:
    """The loss's response layout, recording the reducers it builds."""

    __slots__ = ("_layout", "_tap")

    def __init__(self, layout: Any, tap: _DualClipTap) -> None:
        self._layout = layout
        self._tap = tap

    def __getattr__(self, name: str) -> Any:
        return getattr(self._layout, name)

    def reducer(self, loss_masks: Any) -> Any:
        built = self._layout.reducer(loss_masks)
        self._tap.reducer = built
        return built


def dual_clip_indicator(safe_exp_neg_ppo_kl: Callable[[Any], Any], ppo_kl: Any, advantages: Any,
                        eps_clip: float, eps_clip_high: float, eps_clip_c: float) -> Any:
    """The fork's ``compute_dual_clipfrac`` (2be012421): per token, 1.0 where the
    dual-clip bound ``-c * A`` is the active term of the PPO loss (``A < 0``)."""
    import torch

    with torch.no_grad():
        ratio = safe_exp_neg_ppo_kl(ppo_kl)
        pg_losses1 = -ratio * advantages
        pg_losses2 = -ratio.clamp(1 - eps_clip, 1 + eps_clip_high) * advantages
        clip_pg_losses1 = torch.maximum(pg_losses1, pg_losses2)
        pg_losses3 = -eps_clip_c * advantages
        return ((advantages < 0) & (pg_losses3 < clip_pg_losses1)).float()


def _pin_lacks_fork_dual_clipfrac() -> bool:
    """The k31 lineage reports no dual_clipfrac of its own (B8 dropped it)."""
    from .pins import current_miles_commit, lineage_of

    lineage = lineage_of(current_miles_commit())
    return lineage is not None and lineage.name == "k31"


def install_dual_clipfrac_recorder() -> bool:
    """Wrap Miles ``policy_loss_function`` / ``response_layout`` /
    ``compute_policy_loss`` so the policy loss reports ``yeto/dual_clipfrac``
    (see above); idempotent. False when Miles (or the fork's ratio helper) is
    absent."""

    global _DUAL_CLIPFRAC_INSTALLED
    if _DUAL_CLIPFRAC_INSTALLED:
        return True
    losses = miles_module_or_absent(LOSS_HUB_LOSSES)
    if losses is None:
        return False
    math_utils = miles_module_or_absent(LOSS_HUB_MATH_UTILS)
    safe_exp = getattr(math_utils, "_safe_exp_neg_ppo_kl", None) if math_utils is not None else None
    original_fn = getattr(losses, "policy_loss_function", None)
    original_cpl = getattr(losses, "compute_policy_loss", None)
    if original_fn is None or original_cpl is None or safe_exp is None:
        return False
    import contextvars

    tap_var: contextvars.ContextVar[_DualClipTap | None] = contextvars.ContextVar(
        "yeto_dual_clip_tap", default=None)

    def policy_loss_function(args, batch, logits, sum_of_sample_mean):
        if getattr(args, "eps_clip_c", None) is None:
            return original_fn(args, batch, logits, sum_of_sample_mean)
        tap = _DualClipTap(sum_of_sample_mean)
        token = tap_var.set(tap)
        try:
            loss, metrics = original_fn(args, batch, logits, sum_of_sample_mean)
        finally:
            tap_var.reset(token)
        if tap.indicator is not None and isinstance(metrics, dict):
            metrics[DUAL_CLIPFRAC_KEY] = tap.reducer(tap.indicator).clone().detach()
        return loss, metrics

    def compute_policy_loss(ppo_kl, advantages, eps_clip, eps_clip_high, *rest, **kw):
        result = original_cpl(ppo_kl, advantages, eps_clip, eps_clip_high, *rest, **kw)
        tap = tap_var.get()
        eps_clip_c = rest[0] if rest else kw.get("eps_clip_c")
        if tap is not None and eps_clip_c is not None:
            tap.indicator = dual_clip_indicator(safe_exp, ppo_kl, advantages, eps_clip, eps_clip_high,
                                                eps_clip_c)
        return result

    losses.policy_loss_function = policy_loss_function
    losses.compute_policy_loss = compute_policy_loss
    original_layout = getattr(losses, "response_layout", None)
    if original_layout is not None:
        def response_layout(*args, **kwargs):
            layout = original_layout(*args, **kwargs)
            tap = tap_var.get()
            if tap is None:
                return layout
            # the reducer of the loss's metrics until TIS / RS rebuilds it
            tap.reducer = layout.sum_of_sample_mean
            return _ReducerRecordingLayout(layout, tap)

        losses.response_layout = response_layout
    _DUAL_CLIPFRAC_INSTALLED = True
    return True


_VALUE_METRICS_INSTALLED = False
# Explained-variance sufficient statistics over every micro-batch of the
# current optimizer step (critic process): n, sum G, sum G^2, sum R, sum R^2
# with R = G - v.  Per-micro-batch EV is undefined at the default
# --micro-batch-size 1 under PPO with gamma = lambd = 1 and no KL reward: one
# sample's returns are one constant, Var(G) = 0 (observed: every
# round's explained_variance missing).  Reset on entry to train_one_step.
_EV_STATS: list[float] = []


def _accumulate_ev_stats(returns: Any, values: Any, mask: Any = None) -> None:
    returns = returns.detach().double().flatten()
    values = values.detach().double().flatten()
    if mask is not None:
        keep = mask.detach().flatten().bool()
        returns, values = returns[keep], values[keep]
    residual = returns - values
    add = [float(returns.numel()), float(returns.sum()), float((returns * returns).sum()),
           float(residual.sum()), float((residual * residual).sum())]
    if not _EV_STATS:
        _EV_STATS.extend([0.0] * 5)
    for i, value in enumerate(add):
        _EV_STATS[i] += value


# Var(G) at or below this fraction of mean(G^2) (floor 1) is rounding noise,
# not return spread. Miles' returns are advantages + values in fp32, so a
# step whose rewards are all 0 leaves |G| ~ 1e-8 instead of exactly 0; EV then
# divides by ~1e-16 (observed EV -3.3e12).
_EV_RELATIVE_VARIANCE_FLOOR = 1e-8


def _degenerate_return_variance(var_g: float, mean_g2: float) -> bool:
    return not var_g > _EV_RELATIVE_VARIANCE_FLOOR * max(1.0, mean_g2)


def step_explained_variance(stats: list[float] | None = None) -> float | None:
    """EV over all tokens of the step's micro-batches (population variances);
    None without >= 2 tokens or when Var(G) is 0."""

    n, sg, sg2, sr, sr2 = (stats if stats is not None else _EV_STATS) or [0.0] * 5
    if n < 2:
        return None
    var_g = sg2 / n - (sg / n) ** 2
    if _degenerate_return_variance(var_g, sg2 / n):
        return None
    var_r = max(sr2 / n - (sr / n) ** 2, 0.0)
    return 1.0 - var_r / var_g


def explained_variance(returns: Any, values: Any, mask: Any = None) -> float | None:
    """``1 - Var(returns - values) / Var(returns)`` over the (masked) tokens.

    ``values`` are the critic's pre-update predictions (``batch["values"]``),
    ``returns`` the GAE returns Miles computed (``batch["returns"]``); yeto
    computes no return or advantage itself. None when Var(returns) is 0 or
    there are fewer than two tokens.
    """

    import torch

    returns = returns.detach().float().flatten()
    values = values.detach().float().flatten()
    if mask is not None:
        keep = mask.detach().flatten().bool()
        returns, values = returns[keep], values[keep]
    if returns.numel() < 2:
        return None
    variance = torch.var(returns, unbiased=False)
    if _degenerate_return_variance(float(variance), float((returns.double() ** 2).mean())):
        return None
    return float(1.0 - torch.var(returns - values, unbiased=False) / variance)


def install_value_metrics_recorder() -> bool:
    """Wrap upstream ``value_loss_function`` to collect explained variance (3.2).

    Each micro-batch adds its (masked) returns / old values to the step's
    sufficient statistics; ``_record_step_losses`` writes the step-level
    ``explained_variance`` into the step-loss record next to ``value_loss``.
    Per-rank (no data-parallel reduction); the loss dict is left unchanged.
    """

    global _VALUE_METRICS_INSTALLED
    if _VALUE_METRICS_INSTALLED:
        return True
    losses = miles_module_or_absent(LOSS_HUB_LOSSES)
    if losses is None:
        return False
    original = getattr(losses, "value_loss_function", None)
    if original is None:
        return False

    def value_loss_function(args, batch, logits, sum_of_sample_mean):
        loss, reported = original(args, batch, logits, sum_of_sample_mean)
        try:
            import torch

            masks = batch.get("loss_masks")
            _accumulate_ev_stats(
                torch.cat(batch["returns"], dim=0),
                torch.cat(batch["values"], dim=0),
                torch.cat(masks, dim=0) if masks else None,
            )
        except (KeyError, RuntimeError, TypeError, ValueError):
            pass
        return loss, reported

    losses.value_loss_function = value_loss_function
    _VALUE_METRICS_INSTALLED = True
    return True


CRITIC_STATE_SUMMARY = f"{_PLUGIN_MODULE}.critic_state_summary"


def critic_state_summary(actor: Any) -> dict[str, Any]:
    """Plugin (critic process): this rank's trainable critic parameter specs and
    the content hash of their values (rl-algo-critic-family 4.1/4.4).

    The colocated critic is asleep (memory paused) between its train steps;
    reading paused parameters fails with ``CUDA error: invalid argument``
    (observed on GPU), so wake it like the other plugins."""

    with trainer_resident(actor):
        return _critic_state_summary(actor)


def _critic_state_summary(actor: Any) -> dict[str, Any]:
    from yeto.rl.critic_state import critic_weights_sha256

    tensors: dict[str, Any] = {}
    specs = []
    for index, chunk in enumerate(actor.model):
        for name, parameter in chunk.named_parameters():
            if not parameter.requires_grad:
                continue
            key = f"{index}:{name}"
            specs.append((key, list(parameter.shape), str(parameter.dtype)))
            tensors[key] = parameter.detach()
    return {"rank": _rank(), "specs": specs, "weights_sha256": critic_weights_sha256(tensors)}


EXPORT_CRITIC_TENSORS = f"{_PLUGIN_MODULE}.export_critic_tensors"
IMPORT_CRITIC_TENSORS = f"{_PLUGIN_MODULE}.import_critic_tensors"
SAVE_CRITIC_CUT = f"{_PLUGIN_MODULE}.save_critic_cut"
RESTORE_CRITIC_CUT = f"{_PLUGIN_MODULE}.restore_critic_cut"


def _critic_parameters(actor: Any) -> dict[str, Any]:
    """``index:name`` -> trainable critic parameter of this rank (same keys as
    critic_state_summary)."""

    out = {}
    for index, chunk in enumerate(actor.model):
        for name, parameter in chunk.named_parameters():
            if parameter.requires_grad:
                out[f"{index}:{name}"] = parameter
    return out


def _rank() -> int:
    import torch

    return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0


# rl-algo-critic-family (user decision 2026-10-07): the critic's two-island
# state is its FP32 optimizer masters, not the (bf16) model parameters.
# Export reads the masters (Megatron DistributedOptimizer: this rank's main
# shard, gathered over the owning DP group by ``full_masters``; complete
# ``main_param``; or the FP32 parameter itself when it is its own master).
# Write-back writes the masters (``write_masters``) and regenerates every
# low-precision model parameter from them (the cast the optimizer's
# main->model copy does after a step), so the next optimizer step continues
# from the average instead of overwriting it with the stale masters. Hashes
# (syncer channel, write-back check, round-cut) are over the FP32 masters.
# A low-precision parameter without any FP32 master is refused.
#
# Critic optimizer state (moments, step counts, LR scheduler) is kept across
# strict-avg rounds -- only the weights are replaced; the actor's optimizer is
# reset every round. This is the first-version choice.


def _critic_masters(actor: Any, params: Mapping[str, Any]) -> dict[str, Any]:
    """``key -> FP32 master`` (parameter shape) for the sorted critic keys.

    Collective over the DP group when masters are DistributedOptimizer
    shards: every rank calls it with the same keys in the same order.
    """

    keys = sorted(params)
    optimizer = getattr(actor, "optimizer", None)
    leaves = [leaf for leaf in _optimizer_leaves(optimizer) if _is_distributed(leaf)] if optimizer is not None else []
    # Single-rank DP groups need no collective: gather on the CPU, so the
    # export/import does not need a full FP32 critic copy on the GPU
    # (observed OOM with the actor still resident).
    device = "cpu" if leaves and all(_single_rank_dp(leaf) for leaf in leaves) else None
    masters = full_masters(optimizer, [params[k] for k in keys], device=device)
    return dict(zip(keys, masters, strict=True))


def _write_critic_masters(actor: Any, params: Mapping[str, Any], targets: Mapping[str, Any]) -> None:
    """Write FP32 ``targets`` into the critic masters, then set each
    low-precision model parameter from its master."""

    import torch

    keys = sorted(params)
    plist = [params[k] for k in keys]
    # Targets stay where they are (CPU from the syncer); copy_ moves each one.
    tlist = [targets[k].to(dtype=torch.float32) for k in keys]
    write_masters(getattr(actor, "optimizer", None), plist, tlist)
    for param, target in zip(plist, tlist, strict=True):
        if param.dtype != torch.float32:
            # complete-master params: write_masters only set the master;
            # sharded ones were already set (idempotent cast).
            param.data.copy_(target.to(dtype=param.dtype))


def _masters_cpu(masters: Mapping[str, Any]) -> dict[str, Any]:
    import torch

    return {k: m.detach().to("cpu", torch.float32).contiguous().clone() for k, m in masters.items()}


def _export_critic_tensors(actor: Any) -> dict[str, Any]:
    """Plugin (critic process, 4.2.2): this rank's full-parameter critic FP32
    masters (CPU copies) with their content hash, for the critic syncer channel."""

    import torch

    from yeto.rl.critic_state import critic_weights_sha256

    with torch.no_grad():
        tensors = _masters_cpu(_critic_masters(actor, _critic_parameters(actor)))
    return {"rank": _rank(), "tensors": tensors, "weights_sha256": critic_weights_sha256(tensors)}


def _import_critic_tensors(actor: Any, *, by_rank: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """Plugin (critic process, 4.2.2): ``by_rank[rank] = {"tensors", "sha256"}``;
    write the averaged critic tensors of this rank into the FP32 masters,
    regenerate the model parameters from them, then re-hash the masters
    against ``sha256`` and check every model parameter equals its master cast.

    A name/shape mismatch is refused before any write; a hash mismatch after the
    write is returned as a refusal (the caller treats the critic as dirty and
    rolls back to the last committed round)."""

    import torch

    from yeto.rl.critic_state import critic_weights_sha256

    rank = _rank()
    if rank not in by_rank:
        return {"refused": f"no critic tensors for rank {rank}", "rank": rank}
    tensors, expect_sha256 = by_rank[rank]["tensors"], by_rank[rank]["sha256"]
    params = _critic_parameters(actor)
    if set(params) != set(tensors):
        return {"refused": f"critic tensor names differ: missing {sorted(set(params) - set(tensors))[:4]}, "
                           f"unexpected {sorted(set(tensors) - set(params))[:4]}"}
    for key, value in tensors.items():
        if tuple(value.shape) != tuple(params[key].shape):
            return {"refused": f"critic tensor {key} shape {tuple(value.shape)} != {tuple(params[key].shape)}"}
    if critic_weights_sha256(tensors) != expect_sha256:
        return {"refused": "incoming critic tensors differ from their announced hash"}
    try:
        with torch.no_grad():
            _write_critic_masters(actor, params, tensors)
            masters = _critic_masters(actor, params)
            written = _masters_cpu(masters)
            stale = [k for k, p in params.items() if p.dtype != torch.float32
                     and not torch.equal(p.detach(), masters[k].to(device=p.device, dtype=p.dtype).view(p.shape))]
    except StatePluginError as error:
        return {"refused": f"critic masters: {error}", "rank": rank}
    got = critic_weights_sha256(written)
    if got != expect_sha256:
        return {"refused": f"written critic hash {got[:12]} != expected {expect_sha256[:12]}",
                "rank": rank, "weights_sha256": got}
    if stale:
        return {"refused": f"critic model parameters not regenerated from masters: {stale[:4]}",
                "rank": rank, "weights_sha256": got}
    return {"rank": rank, "weights_sha256": got}


def _save_critic_cut(actor: Any, *, directory: str, round_id: int) -> dict[str, Any]:
    """Plugin (critic process, 4.3): this rank's critic FP32 masters + optimizer +
    LR-scheduler state into ``directory/rank-<r>/`` via CriticCheckpointStore
    (manifest committed last). The weights hash is over the FP32 masters, the
    same as the critic syncer channel."""

    import torch

    from yeto.rl.critic_state import CriticCheckpointStore

    rank = _rank()
    with torch.no_grad():
        weights = _masters_cpu(_critic_masters(actor, _critic_parameters(actor)))
    scheduler = getattr(actor, "opt_param_scheduler", None)
    manifest = CriticCheckpointStore(os.path.join(directory, f"rank-{rank}")).save(
        round_id=int(round_id), weights=weights,
        optimizer={"optimizer": actor.optimizer.state_dict(),
                   "scheduler": scheduler.state_dict() if scheduler is not None else None},
    )
    return {"rank": rank, **manifest}


def _restore_critic_cut(actor: Any, *, directory: str, actor_round: int,
                       critic_round: int) -> dict[str, Any]:
    """Plugin (critic process, 4.3): load this rank's critic round (refuses a
    critic round != actor round and a manifest mismatch), load the optimizer
    state, then write the saved FP32 masters (after the optimizer load, so they
    win) and regenerate the model parameters; re-hash the masters."""

    import torch

    from yeto.rl.critic_state import CriticCheckpointStore, CriticStateError, critic_weights_sha256

    rank = _rank()
    try:
        weights, state = CriticCheckpointStore(os.path.join(directory, f"rank-{rank}")).restore(
            actor_round=int(actor_round), critic_round=int(critic_round))
    except (CriticStateError, OSError, KeyError, ValueError) as error:
        return {"refused": f"{type(error).__name__}: {error}", "rank": rank}
    params = _critic_parameters(actor)
    if set(params) != set(weights):
        return {"refused": "critic checkpoint tensor names differ from the running critic", "rank": rank}
    actor.optimizer.load_state_dict(state["optimizer"])
    scheduler = getattr(actor, "opt_param_scheduler", None)
    if scheduler is not None and state.get("scheduler") is not None:
        scheduler.load_state_dict(state["scheduler"])
    try:
        with torch.no_grad():
            _write_critic_masters(actor, params, weights)
            written = _masters_cpu(_critic_masters(actor, params))
    except StatePluginError as error:
        return {"refused": f"critic masters: {error}", "rank": rank}
    return {"rank": rank, "weights_sha256": critic_weights_sha256(written)}


def export_critic_tensors(actor: Any) -> dict[str, Any]:
    with trainer_resident(actor):
        return _export_critic_tensors(actor)


def import_critic_tensors(actor: Any, **kwargs: Any) -> dict[str, Any]:
    with trainer_resident(actor):
        return _import_critic_tensors(actor, **kwargs)


def save_critic_cut(actor: Any, **kwargs: Any) -> dict[str, Any]:
    with trainer_resident(actor):
        return _save_critic_cut(actor, **kwargs)


def restore_critic_cut(actor: Any, **kwargs: Any) -> dict[str, Any]:
    with trainer_resident(actor):
        return _restore_critic_cut(actor, **kwargs)


def install_actor_recorders(actor: Any) -> bool:
    """Plugin: the per-step recorders in an actor process (idempotent).

    Also installs the train-gap probe (``train_gap_probe``): timing
    of the R3 replay fill before each step, and the ``YETO_REPLAY_FILL``
    choice. A bad ``YETO_REPLAY_FILL`` stops the run here; any other probe
    failure is printed and ignored."""

    from .train_gap_probe import install_best_effort

    installed = install_grad_norm_recorder()
    install_best_effort(actor)
    return installed


def install_critic_recorders(actor: Any) -> bool:
    """Plugin: the per-step recorders in a critic process (idempotent)."""

    del actor
    return install_grad_norm_recorder() and install_value_metrics_recorder()


def _record_applied_lr(original: Any, args: tuple, kwargs: dict) -> float | None:
    import inspect

    from yeto.rl.applied_lr import optimizer_lr

    optimizer = inspect.signature(original).bind_partial(*args, **kwargs).arguments.get("optimizer")
    if optimizer is None:
        return None
    lr = optimizer_lr(optimizer)
    _STEP_APPLIED_LRS.append(lr)
    return lr


def _record_step_losses(result: Any) -> None:
    try:
        losses = result[0]
    except (TypeError, IndexError):
        return
    if not isinstance(losses, dict) or not losses:
        return  # not the last pipeline stage
    clipfrac = None
    for key in _CLIPFRAC_KEYS:
        if losses.get(key) is not None:
            raw = losses[key]
            clipfrac = float(raw.item() if hasattr(raw, "item") else raw)
            break
    scalars = {}
    for key, raw in losses.items():
        try:
            scalars[str(key)] = float(raw.item() if hasattr(raw, "item") else raw)
        except (TypeError, ValueError):
            continue
    ev = step_explained_variance()
    if ev is not None:
        scalars[EXPLAINED_VARIANCE_KEY] = ev
    scalars.update(step_policy_stats())
    _STEP_LOSSES.append({"pg_clipfrac": clipfrac, "loss_tokens": None, "metrics": scalars})


def step_losses(actor: Any) -> list[dict[str, float | None]]:
    """Per-step ``pg_clipfrac`` / loss token records since the last call (then cleared)."""

    del actor
    values = list(_STEP_LOSSES)
    _STEP_LOSSES.clear()
    return values


def applied_lrs(actor: Any) -> list[float]:
    """LRs applied by the optimizer steps since the last call (then cleared)."""

    del actor
    values = list(_STEP_APPLIED_LRS)
    _STEP_APPLIED_LRS.clear()
    return values


def _arm_grad_audit(original: Any, args: tuple, kwargs: dict) -> bool:
    """``YETO_RL_AUDIT_GRADS=1``: capture this step's pre-clip LoRA gradients.

    Same capture point and semantics as the legacy hook (``yeto.rl.grad_audit``):
    entry of ``optimizer.step()``, after DP reduction, before clipping.
    """

    from types import SimpleNamespace

    from yeto.rl import grad_audit

    if not grad_audit.enabled():
        return False
    import inspect

    bound = inspect.signature(original).bind_partial(*args, **kwargs).arguments
    miles_args, model = bound.get("args"), bound.get("model")
    holder = SimpleNamespace(args=miles_args, model=model)

    def bindings():
        cached = _GRAD_BINDINGS.get(id(model))
        if cached is None:
            cached = tuple(
                grad_audit.GradBinding(grad_audit.canonical_grad_name(b.name), b.parameter, b.to_hf)
                for b in adapter_bindings(holder)
            )
            _GRAD_BINDINGS[id(model)] = cached
        return cached

    return grad_audit.arm(
        miles_args,
        bound.get("rollout_id", 0),
        bound.get("step_id", 0),
        bound.get("optimizer"),
        bindings,
        engine="ports",
    )


_GRAD_BINDINGS: dict[int, Any] = {}


def align_weight_version(actor: Any, *, next_version: int) -> None:
    """Plugin: make Miles' next ``update_weights`` stamp ``next_version``.

    Upstream (#3423) takes the version it writes to the inference engines and
    gives the rollout executor from the model companions' ``weight_version``
    parameter: ``train_one_step`` bumps it once per optimizer step and
    ``update_weights`` reads it (``_get_actor_weight_version``). The update
    itself no longer increments anything, so the companions are set to
    ``next_version`` itself (the fully_async staleness filter subtracts the
    engine-reported yeto version from the executor's, so both must be yeto's).
    A colocated or asleep actor publishes from its CPU backup
    (``weights_backuper.get("actor")``), whose companion entries are refreshed
    too. yeto's versions are monotonic, as the executor's ``set_weight_version``
    requires.
    """

    from .full_parameter.rank_state import set_model_weight_version

    companions = model_companions(actor.model) if getattr(actor, "model", None) is not None else []
    if not companions:
        if getattr(getattr(actor, "args", None), "debug_train_only", False):
            # trainer-only island (Miles --debug-train-only): no engine; update_weights
            # returns early and the policy release carries the version (Modal run-11)
            return
        raise RuntimeError("the trainer model has no companion to carry the policy version")
    # k31/b2 Miles: full_parameter_state.set_model_weight_version (companions and
    # their CPU backup); allow_realign handles multi-optimizer-step rounds where
    # train_one_step bumped the unpublished counter past yeto's round version.
    set_model_weight_version(actor, int(next_version), allow_realign=True)


def ping_worker(actor: Any) -> bool:
    """Plugin: answers True. Its call proves the rank's process is alive
    (``MilesTrainerGroup.watch_workers``); it touches no state."""
    return True


def grad_norm(actor: Any) -> float:
    """Norm of the last step's gradients (Megatron's own reduction when available).

    Must run after ``train`` and before ``offload``. Clipping may have scaled
    the value; the driver's invariant only depends on it being zero or not.
    """

    import math

    import torch

    if _STEP_GRAD_NORMS:
        norms = list(_STEP_GRAD_NORMS)
        _STEP_GRAD_NORMS.clear()
        return max(norms)
    getter = getattr(actor.optimizer, "get_grad_norm", None)
    if callable(getter):
        value = getter()
        return float(value.item() if isinstance(value, torch.Tensor) else value)
    total = 0.0
    for chunk in actor.model:
        for p in chunk.parameters():
            if not p.requires_grad:
                continue
            g = getattr(p, "main_grad", None)
            if g is None:
                g = p.grad
            if g is not None:
                total += float(g.detach().float().pow(2).sum().item())
    return math.sqrt(total)
