"""ReconfigurationCut shard save/restore executed inside every Megatron rank.

Loaded through ``TrainGroup.run_plugin`` like :mod:`.state_plugin`; every
function is collective-safe (no collective inside; every rank writes/reads
only its own shard). Separate from Miles' default checkpoint path: the ports
engine keeps ``--no-save-optim/--no-load-optim/--no-save-rng/--no-load-rng``
and never sets ``--save``/``--load``; a cut is written and read only here.

One shard per rank holds (4.1 audit, ``cut-audit.md``):

* the model copies (bf16 or fp32) of the trainable parameters, keyed by
  parameter name: the LoRA adapters of a LoRA trainer, every trainable
  parameter of a full-parameter trainer (key ``adapter`` in both cases);
* the optimizer state keyed by parameter name, including the FP32 main copy
  (``param``), the moments and the step/hyper-parameters -- produced by the
  the vendored fork-M5 helpers ``yeto.rl.adapters.miles.dp_invariant_state``
  (Float16Optimizer, DistributedOptimizer range shards and plain fp32 are
  covered there);
* the LR scheduler ``state_dict`` (``num_steps`` in samples);
* Python / NumPy / Torch CPU / CUDA / Megatron CUDA-tracker RNG
  (``capture_rng_state``; restored exactly -- same-shape only);
* Megatron global counters (``iteration``, ``consumed_train_samples``) when present.

Same-shape only: the shard coordinate (tp, pp, dp, sizes; with EP>1 also
ep, etp_size, edp, edp_size) must match on restore, and a range-tagged
(DistributedOptimizer) shard is written back only onto identical per-parameter
ranges of the rebuilt optimizer -- no peer shard is read (TP/PP>1 and EP>1
included). Refused like fork-M5: fp16 (loss-scaler state not saved),
precision-aware optimizer (except as the FP32 CPU-offload path), partial DistOpt instances, CP>1 outside same-shape LoRA, and a trainer
whose trainable parameters mix LoRA adapters with others; the DP-resharding
restore also refuses EP>1 and TP/PP>1 with DistOpt. A full-parameter shard
holds the whole model copy on every DP rank plus this rank's optimizer range
(Qwen3-0.6B at DP=1, estimated: 1.2 GB bf16 model + 7.2 GB FP32 master and moments). torch / miles are imported lazily.
"""

from __future__ import annotations

import contextlib

import hashlib
import os
from collections.abc import Mapping
from contextlib import contextmanager
from typing import Any

from .state_plugin import (
    bump_weights_version,
    _STEP_APPLIED_LRS,
    _STEP_GRAD_NORMS,
    _STEP_LOSSES,
    StatePluginError,
    install_grad_norm_recorder,
    refresh_actor_backup,
    trainer_resident,
)

_MODULE = "yeto.rl.adapters.miles.cut_plugin"
SAVE_CUT_SHARD = f"{_MODULE}.save_cut_shard"
FINISH_CUT_SHARD = f"{_MODULE}.finish_cut_shard"
POLL_CUT_SHARD = f"{_MODULE}.poll_cut_shard"
RESTORE_CUT_SHARD = f"{_MODULE}.restore_cut_shard"
SHARD_SCHEMA = "yeto.cut_shard/v1"
# Opt-in: read the optimizer back right after the load and report where a mismatch arises.
RESTORE_DIAGNOSTICS_ENV = "YETO_RL_CUT_RESTORE_DIAGNOSTICS"


class CutPluginError(StatePluginError):
    pass


# --------------------------------------------------------------------------
# Backend (Miles fork-M5 helpers); tests preset ``actor._yeto_cut_backend``.
# --------------------------------------------------------------------------


def is_adapter_param_name(name: str) -> bool:
    """Native LoRA, shared outer expert projections and Megatron Bridge adapters."""
    return any(part in name for part in ("lora_", "shared_outer", ".adapter.linear_in", ".adapter.linear_out"))


class MilesCutBackend:
    def coord(self) -> dict[str, int]:
        import torch.distributed as dist
        from miles.backends.training_utils.parallel import get_parallel_state

        ps = get_parallel_state()
        return {
            "global_rank": dist.get_rank() if dist.is_initialized() else 0,
            "tp": ps.tp.rank, "pp": ps.pp.rank, "dp": ps.intra_dp.rank, "dp_size": ps.intra_dp.size,
            "tp_size": ps.tp.size, "pp_size": ps.pp.size,
            "cp_size": ps.cp.size, "ep_size": ps.ep.size,
            **({"cp": ps.cp.rank} if ps.cp.size > 1 else {}),
            **_expert_coord(ps),
        }

    def named_parameters(self, model: Any) -> list[tuple[str, Any]]:
        # Same naming as fork-M5 ``_named_parameters`` (virtual-pipeline chunks get a prefix).
        if len(model) == 1:
            return list(model[0].named_parameters())
        return [(f"chunk{i}.{n}", p) for i, chunk in enumerate(model) for n, p in chunk.named_parameters()]

    def is_adapter(self, name: str) -> bool:
        return is_adapter_param_name(name)

    def _dps(self):
        # vendored from the ports-v1 fork (M5); the k31 Miles has no dp_invariant_state
        from . import dp_invariant_state

        return dp_invariant_state

    def export_optimizer(self, optimizer: Any, named: list, *, on_device: bool = False) -> Any:
        """The fork's named optimizer export. ``on_device``: the tensors are
        device copies (same layout, not yet on the host); :func:`to_host` turns the
        result into exactly the host export."""
        export = self._dps().export_named_optimizer_state
        if on_device:
            export = _device_export(self._dps())
        if _UNSAFE_STATE_READS[0]:  # diagnostic only: verify the fork fix without the yeto guard
            return export(optimizer, named)
        with side_effect_free_state(optimizer):
            return export(optimizer, named)

    def check_optimizer(self, optimizer: Any, named: list, states: list) -> Any:
        """Merge the DP shards of one (tp, pp) (DistOpt ranges) and validate against ``optimizer``."""
        dps = self._dps()
        merged = dps.merge_named_optimizer_states(states)
        dps.check_named_optimizer_state(optimizer, named, merged)
        return merged

    def load_optimizer(self, optimizer: Any, named: list, merged: Any) -> None:
        self._dps().load_named_optimizer_state(optimizer, named, merged)

    def capture_rng(self) -> Any:
        return self._dps().capture_rng_state()

    def restore_rng(self, state: Any) -> None:
        self._dps().restore_rng_state(state)

    def megatron_counters(self) -> dict[str, int]:
        try:
            from megatron.training.global_vars import get_args
        except ImportError:
            return {}
        margs = get_args()
        return {k: int(getattr(margs, k)) for k in ("iteration", "consumed_train_samples")
                if getattr(margs, k, None) is not None}

    def param_layout(self, actor: Any, named: list) -> dict[str, Any]:
        """Where each local parameter sits in the whole model (offline cut -> HF merge).

        Uses the trainer's own weight-sync rules: Miles global naming (pipeline-layer
        and expert offsets) and its TP partition checks for GLU and grouped experts."""
        from miles.backends.megatron_utils.named_weights import named_params_and_buffers
        from miles.backends.megatron_utils.update_weight.hf_weight_iterator_direct import (
            _check_and_fix_partition,
            _is_unmarked_grouped_expert_weight,
            is_routed_expert_param,
        )
        from miles.backends.training_utils.parallel import get_parallel_state

        from yeto.rl.engine.param_layout import build_param_layout

        args = actor.args
        global_of = {id(p): n for n, p in named_params_and_buffers(args, actor.model)}
        global_names = {local: global_of[id(p)] for local, p in named if id(p) in global_of}

        def partition_of(global_name: str, param: Any) -> tuple[bool, int, int]:
            tp = bool(getattr(param, "tensor_model_parallel", False)) or _is_unmarked_grouped_expert_weight(
                global_name, param)
            if not tp:
                return False, -1, 1
            stride, dim = _check_and_fix_partition(args, global_name, int(getattr(param, "partition_stride", 1)),
                                                   int(getattr(param, "partition_dim", -1)))
            return True, dim, stride

        ps = get_parallel_state()
        ranks = {"tp_rank": ps.tp.rank, "tp_size": ps.tp.size, "pp_rank": ps.pp.rank, "pp_size": ps.pp.size,
                 "ep_rank": ps.ep.rank, "ep_size": ps.ep.size, "etp_rank": ps.etp.rank, "etp_size": ps.etp.size}
        return build_param_layout(named, global_names=global_names, partition_of=partition_of,
                                  is_expert=is_routed_expert_param, ranks=ranks,
                                  num_experts=megatron_field(args, "num_experts", None))

    def set_megatron_counters(self, counters: Mapping[str, int]) -> None:
        if not counters:
            return
        from megatron.training.global_vars import get_args

        margs = get_args()
        # Miles' args namespace refuses writes outside its mutable windows (GPU-A it11c: the
        # resume restore failed on consumed_train_samples); ``iteration`` is not one of its
        # declared mutable fields, so a restore, which sets the whole counter state, opens all
        window = getattr(margs, "force_all_mutable", None) or getattr(margs, "mutable", None)
        with window() if callable(window) else contextlib.nullcontext():
            for key, value in counters.items():
                setattr(margs, key, int(value))


def _device_export(dps: Any) -> Any:
    """``export_named_optimizer_state`` keeping each tensor on its device.

    The Miles fork takes ``device=None`` for this (fork branch with device export); the
    pinned image's fork does not yet, and then this module builds the same
    entries from the fork's own ``optimizer_slots`` -- the fork function's body
    without its ``.cpu()`` (tests pin the equality with the fork's host export)."""
    import inspect

    export = dps.export_named_optimizer_state
    if "device" in inspect.signature(export).parameters:
        return lambda optimizer, named: export(optimizer, named, device=None)

    def export_on_device(optimizer: Any, named: list) -> dict[str, Any]:
        import copy

        entries = {}
        for slot in dps.optimizer_slots(optimizer, named):
            tensors, scalars = {}, {}
            for key, value in slot.get().items():
                value = value.detach()
                if value.dim() == 0:
                    scalars[key] = value.clone()
                    continue
                flat = value.reshape(-1).clone()
                if flat.numel() != slot.end - slot.start:
                    raise dps.DpInvariantStateError(
                        f"{slot.name!r}: state {key!r} has {flat.numel()} elements but the owned range is "
                        f"[{slot.start}, {slot.end})"
                    )
                tensors[key] = flat
            entries[slot.name] = {
                "numel": slot.model_param.numel(),
                "shape": tuple(slot.model_param.shape),
                "start": slot.start,
                "end": slot.end,
                "tensors": tensors,
                "scalars": scalars,
                "hyper": {k: copy.deepcopy(v) for k, v in slot.group.items() if k != "params"},
            }
        return {"format": dps.NAMED_STATE_FORMAT, "entries": entries}

    return export_on_device


def _expert_coord(ps: Any) -> dict[str, int]:
    """EP coordinates for the same-shape check (only when EP>1: older cuts stay comparable)."""
    if int(ps.ep.size) <= 1:
        return {}
    out = {"ep": int(ps.ep.rank), "etp_size": int(ps.etp.size)}
    try:
        from megatron.core import parallel_state as mpu

        out["edp"] = int(mpu.get_expert_data_parallel_rank())
        out["edp_size"] = int(mpu.get_expert_data_parallel_world_size())
    except (ImportError, AttributeError, AssertionError, RuntimeError):
        pass
    return out


def _state_dicts(optimizer: Any) -> list[Any]:
    """The per-parameter ``state`` mappings under an optimizer (ChainedOptimizer members,
    Megatron wrappers' inner torch optimizer)."""
    out, seen = [], set()
    stack = [optimizer]
    while stack:
        obj = stack.pop()
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        chained = getattr(obj, "chained_optimizers", None)
        if chained:
            # Megatron's ChainedOptimizer.optimizer asserts a single member (an MoE model
            # chains the dense and the expert optimizer; Modal run-14 failed the cut here)
            stack.extend(chained)
        else:
            stack.append(getattr(obj, "optimizer", None))
        state = getattr(obj, "state", None)
        if isinstance(state, Mapping):
            out.append(state)
    return out


@contextmanager
def side_effect_free_state(optimizer: Any):
    """Reading optimizer state must not create state entries.

    Megatron's ``_get_main_param_and_optimizer_states`` indexes the torch
    optimizer's ``state`` defaultdict, which creates an empty entry per main
    param on a freshly built optimizer; fork-M5's loader then sees a non-empty
    state, skips ``_init_optimizer_states_with_dummy_values`` and its setter
    copies only keys that exist -> exp_avg/exp_avg_sq silently not restored
    (GPU C1 diagnostic 2, 2026-09-30). Entries created during the read that are
    still empty are removed afterwards.
    """
    before = [(state, set(state.keys())) for state in _state_dicts(optimizer)]
    try:
        yield
    finally:
        for state, keys in before:
            for key in [k for k in state.keys() if k not in keys and not state[k]]:
                del state[key]


# Per rank process; False = default (side-effect-free reads). Only the GPU harness diagnostic
# sub-run turns it on (plugin below), to check the fork-M5 fix on a real DistOpt.
_UNSAFE_STATE_READS = [False]
SET_UNSAFE_STATE_READS = "yeto.rl.adapters.miles.cut_plugin.set_unsafe_state_reads"


def set_unsafe_state_reads(actor: Any, *, enabled: bool) -> dict[str, Any]:
    """Diagnostic switch (GPU harness): read optimizer state WITHOUT the
    side-effect-free guard in this rank process."""
    del actor
    _UNSAFE_STATE_READS[0] = bool(enabled)
    return {"unsafe_state_reads": _UNSAFE_STATE_READS[0]}


def _backend(actor: Any) -> Any:
    return getattr(actor, "_yeto_cut_backend", None) or MilesCutBackend()


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------


def megatron_field(args: Any, name: str, default: Any = None) -> Any:
    """A Megatron field of the Miles configuration.

    Miles (k31) keeps the Megatron fields on ``args.backend`` (the trainer
    backend config); the ports-v1 namespace carried them flat. Read the typed
    backend first, then the flat spelling, then ``default``: a plain
    ``getattr(args, "fp16", ...)`` on the new config silently answers the
    default, which hides --fp16, the distributed optimizer or EP>1 from the
    checks below.
    """
    backend = getattr(args, "backend", None)
    if backend is not None and not isinstance(backend, str) and hasattr(backend, name):
        return getattr(backend, name)
    return getattr(args, name, default)


def config_problems(args: Any, coord: Mapping[str, int] | None = None, *, reshard: bool = False) -> list[str]:
    """Configurations whose trainer state a cut cannot carry (mirrors fork-M5's parse-time check).

    Same-shape cut (default): TP/PP>1 with DistributedOptimizer and EP>1 are
    carried -- every rank saves and restores only its own optimizer ranges
    (dense and expert DP shards alike) and the post-restore republish gathers
    full FP32 masters per optimizer leaf (state_plugin._collective_export,
    fdf43c9c). ``reshard=True`` (DP-changing restore, 4.6) merges the DP shards
    of one (tp, pp) and stays restricted: no EP>1 (expert parameters of
    different EP ranks share names), no TP/PP>1 with DistributedOptimizer.
    """
    out = []
    if megatron_field(args, "fp16", False):
        out.append("--fp16 keeps a dynamic loss-scaler state that the cut does not carry")
    if megatron_field(args, "use_precision_aware_optimizer", False):
        out += _precision_aware_problems(args)
    if int(megatron_field(args, "num_distributed_optimizer_instances", 1) or 1) > 1:
        out.append("--num-distributed-optimizer-instances > 1 (partial DP optimizer groups)")
    cp = int((coord or {}).get("cp_size") or megatron_field(args, "context_parallel_size", 1) or 1)
    ep = int((coord or {}).get("ep_size") or megatron_field(args, "expert_model_parallel_size", 1) or 1)
    tp = int(megatron_field(args, "tensor_model_parallel_size", 1) or 1)
    pp = int(megatron_field(args, "pipeline_model_parallel_size", 1) or 1)
    if reshard and (tp > 1 or pp > 1) and megatron_field(args, "use_distributed_optimizer", False):
        out.append("DP resharding with TP/PP>1 and DistributedOptimizer-sharded masters is not supported "
                   "(same-shape cuts are)")
    if cp > 1 and (reshard or not (megatron_field(args, "lora_rank", 0)
                                  or getattr(args, "parameter_mode", None) == "lora")):
        out.append("CP>1 requires a same-shape LoRA cut")
    if reshard and ep > 1:
        out.append("DP resharding with EP>1 is not supported (same-shape cuts are)")
    return out


_FP32_NAMES = ("fp32", "float32", "torch.float32")


def _precision_aware_problems(args: Any) -> list[str]:
    """The precision-aware optimizer is carried only as Megatron's CPU-offload path with FP32 state.

    ``--optimizer-cpu-offload`` requires ``--use-precision-aware-optimizer``;
    its HybridDeviceOptimizer keeps standalone FP32 masters and moments, which
    the fork's name-keyed export reads unscaled (Miles ``dp_invariant_state``). On the device the precision-aware path keeps scaled or
    low-precision state, which a cut does not represent.
    """
    if not megatron_field(args, "optimizer_cpu_offload", False):
        return ["--use-precision-aware-optimizer without --optimizer-cpu-offload stores scaled/low-precision "
                "state (not supported)"]
    low = [name for name in ("main_params_dtype", "exp_avg_dtype", "exp_avg_sq_dtype")
           if str(megatron_field(args, name, "fp32")) not in _FP32_NAMES]
    return [f"--optimizer-cpu-offload with non-FP32 {low} (not supported)"] if low else []


def _require(actor: Any, backend: Any, *, reshard: bool = False) -> dict[str, int]:
    coord = backend.coord()
    problems = config_problems(actor.args, coord, reshard=reshard)
    if coord.get("cp_size", 1) > 1 and not problems:
        if _tuning(backend, _adapters(actor, backend)) != "lora":
            problems.append("CP>1 requires adapter-only trainable parameters")
    if getattr(actor, "optimizer", None) is None:
        problems.append("the trainer has no optimizer")
    if getattr(actor, "opt_param_scheduler", None) is None:
        problems.append("the trainer has no LR scheduler")
    if reshard and not problems and (coord.get("tp_size", 1) > 1 or coord.get("pp_size", 1) > 1):
        from .state_plugin import distributed_ranges

        if distributed_ranges(actor.optimizer)[0]:
            problems.append("DP resharding with TP/PP>1 and DistributedOptimizer-sharded masters is not supported")
    if problems:
        raise CutPluginError("ReconfigurationCut unsupported: " + "; ".join(problems))
    return coord


def _adapters(actor: Any, backend: Any) -> list[tuple[str, Any]]:
    """The parameters a cut carries: the LoRA adapters of a LoRA trainer, else every
    trainable parameter of a full-parameter trainer (the shard's ``adapter`` entry
    then holds the full model copy). A mix -- LoRA adapters plus other trainable
    parameters -- is refused: neither set alone is the trainer's state."""
    every = backend.named_parameters(actor.model)
    trainable = [(n, p) for n, p in every if p.requires_grad]
    adapters = [(n, p) for n, p in every if backend.is_adapter(n)]
    if not adapters:
        if not trainable:
            raise CutPluginError("the trainer has no trainable parameters: nothing to cut")
        return trainable
    if {id(p) for _, p in adapters} != {id(p) for _, p in trainable}:
        raise CutPluginError("trainable parameters other than LoRA adapters exist; the cut would miss them")
    return adapters


def _tuning(backend: Any, named: list) -> str:
    """``lora`` or ``full`` (what :func:`_adapters` selected)."""
    return "lora" if any(backend.is_adapter(n) for n, _ in named) else "full"


# --------------------------------------------------------------------------
# Deterministic digest of a nested state (tensors by raw bytes)
# --------------------------------------------------------------------------


def state_digest(value: Any) -> str:
    digest = hashlib.sha256()
    _feed(digest, value)
    return digest.hexdigest()


def _feed(digest: Any, value: Any) -> None:
    import numpy as np
    import torch

    if isinstance(value, torch.Tensor):
        shape = tuple(value.shape)
        t = value.detach().to("cpu").contiguous().reshape(-1)
        digest.update(f"T{t.dtype}{shape}".encode())
        # a buffer, not a bytes copy: same digest, and hashlib releases the GIL while it
        # hashes (a background cut writer must not stall the training thread)
        digest.update(t.view(torch.uint8).numpy() if t.numel() else b"")
    elif isinstance(value, np.ndarray):
        digest.update(f"N{value.dtype}{value.shape}".encode())
        digest.update(np.ascontiguousarray(value).view(np.uint8) if value.size else b"")
    elif isinstance(value, Mapping):
        digest.update(b"{")
        for key in sorted(value, key=repr):
            digest.update(repr(key).encode())
            _feed(digest, value[key])
        digest.update(b"}")
    elif isinstance(value, (list, tuple)):
        digest.update(b"[" if isinstance(value, list) else b"(")
        for item in value:
            _feed(digest, item)
        digest.update(b"]")
    else:
        digest.update(repr(value).encode())


_NDARRAY = "__yeto_ndarray__"


def to_safe(value: Any) -> Any:
    """Encode NumPy arrays/scalars (e.g. ``np.random.get_state()``) for ``torch.load(weights_only=True)``."""
    import numpy as np
    import torch

    if isinstance(value, np.ndarray):
        raw = np.ascontiguousarray(value)
        return {_NDARRAY: torch.frombuffer(bytearray(raw.tobytes()), dtype=torch.uint8),
                "dtype": raw.dtype.str, "shape": list(raw.shape)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {k: to_safe(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(to_safe(v) for v in value)
    if isinstance(value, list):
        return [to_safe(v) for v in value]
    return value


def from_safe(value: Any) -> Any:
    import numpy as np

    if isinstance(value, Mapping):
        if _NDARRAY in value:
            data = value[_NDARRAY].numpy().tobytes()
            return np.frombuffer(data, dtype=np.dtype(value["dtype"])).reshape(value["shape"]).copy()
        return {k: from_safe(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(from_safe(v) for v in value)
    if isinstance(value, list):
        return [from_safe(v) for v in value]
    return value


def _sha256(path: str) -> str:
    from yeto.rl.engine.cut import sha256_file

    return sha256_file(path)


def component_digests(value: Any, *, depth: int = 5, prefix: str = "") -> dict[str, str]:
    """Digest per nested component (mapping keys up to ``depth``) -- names what differs
    when an overall state digest does not match (GPU C1 attempt 4)."""
    if depth <= 0 or not isinstance(value, Mapping):
        return {prefix or ".": state_digest(value)}
    out: dict[str, str] = {}
    for key in sorted(value, key=repr):
        out.update(component_digests(value[key], depth=depth - 1, prefix=f"{prefix}/{key}"))
    return out


def state_diff(saved: Any, now: Any, *, path: str = "", out: list | None = None, limit: int = 400) -> list:
    """Leaf-level differences between two snapshots: (path, kind, detail) -- dtype/shape
    or max |a-b| for tensors, repr for others. Used when a restore does not reproduce the cut."""
    import torch

    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(saved, Mapping) and isinstance(now, Mapping):
        for key in sorted(set(saved) | set(now), key=repr):
            if key not in saved or key not in now:
                out.append((f"{path}/{key}", "missing", "saved" if key not in saved else "restored"))
                continue
            state_diff(saved[key], now[key], path=f"{path}/{key}", out=out, limit=limit)
        return out
    if isinstance(saved, torch.Tensor) and isinstance(now, torch.Tensor):
        a, b = saved.detach().cpu(), now.detach().cpu()
        if a.dtype != b.dtype or a.shape != b.shape:
            out.append((path, "meta", f"{a.dtype}{tuple(a.shape)} vs {b.dtype}{tuple(b.shape)}"))
        elif not torch.equal(a, b):
            d = (a.double() - b.double()).abs()
            out.append((path, "value", f"max={d.max().item():.3e} n={int((d > 0).sum())}/{d.numel()}"))
        return out
    if isinstance(saved, (list, tuple)) and isinstance(now, (list, tuple)) and len(saved) == len(now):
        for i, (a, b) in enumerate(zip(saved, now)):
            state_diff(a, b, path=f"{path}[{i}]", out=out, limit=limit)
        return out
    if state_digest(saved) != state_digest(now):
        out.append((path, "other", f"{saved!r:.80} vs {now!r:.80}"))
    return out


def _entry_tensors(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Tensors of one optimizer entry: top-level ones and one level of groups (fork-M5
    ``tensors``/``scalars``; other formats' ``state``), ``hyper`` excluded."""
    import torch

    out = {}
    for key, value in entry.items():
        if isinstance(value, torch.Tensor):
            out[key] = value
        elif isinstance(value, Mapping) and key != "hyper":
            out.update({f"{key}:{k}": v for k, v in value.items() if isinstance(v, torch.Tensor)})
    return out


def optimizer_diff(a: Mapping[str, Any] | None, b: Mapping[str, Any] | None) -> dict[str, Any]:
    """Per optimizer-state key (param / exp_avg / exp_avg_sq / scalars / hyper) between two
    name-keyed optimizer states (fork-M5 format): entries that differ, max |a-b|, max
    relative diff, dtype pairs, and range/shape mismatches (DistOpt [start, end))."""
    import torch

    out: dict[str, Any] = {"entries": 0, "keys": {}, "ranges": 0, "missing": []}
    ea = (a or {}).get("entries", {})
    eb = (b or {}).get("entries", {})
    out["missing"] = sorted(set(ea) ^ set(eb))[:10]
    for name in sorted(set(ea) & set(eb)):
        x, y = ea[name], eb[name]
        out["entries"] += 1
        if any(x.get(k) != y.get(k) for k in ("start", "end", "numel")) or tuple(x.get("shape", ())) != tuple(
                y.get("shape", ())):
            out["ranges"] += 1
        fx, fy = _entry_tensors(x), _entry_tensors(y)
        for key in sorted(set(fx) | set(fy)):
            stat = out["keys"].setdefault(key, {"differ": 0, "max_abs": 0.0, "max_rel": 0.0,
                                                "dtypes": set()})
            u, v = fx.get(key), fy.get(key)
            if u is None or v is None:
                stat["differ"] += 1
                stat["dtypes"].add("missing")
                continue
            u, v = u.detach().cpu(), v.detach().cpu()
            stat["dtypes"].add(f"{u.dtype}->{v.dtype}")
            if u.shape != v.shape:
                stat["differ"] += 1
                continue
            if not torch.equal(u, v):
                stat["differ"] += 1
                d = (u.double() - v.double()).abs()
                stat["max_abs"] = max(stat["max_abs"], float(d.max()))
                denom = u.double().abs().clamp_min(1e-30)
                stat["max_rel"] = max(stat["max_rel"], float((d / denom).max()))
        if x.get("hyper") != y.get("hyper"):
            out["keys"].setdefault("hyper", {"differ": 0})["differ"] += 1
    for stat in out["keys"].values():
        if "dtypes" in stat:
            stat["dtypes"] = sorted(stat["dtypes"])
    return out


def miles_counters(actor: Any) -> dict[str, int]:
    """Miles trainer-process counters a rebuilt trainer must continue from.

    ``weight_version``: the published weight version, whose only source is the
    model companion (``full_parameter.rank_state.model_weight_version``; the
    ports-v1 updater counter is read on that pin). The rollout executor refuses
    a version that goes backwards, so a rebuilt trainer starting at 0 fails its
    first re-publication ("Engine weight version went backwards: 4 -> 1"). The
    companion is saved with the checkpoint and the cut carries it here.
    No carrier -> {}.
    """
    from .full_parameter.rank_state import model_weight_version

    version = model_weight_version(actor)
    return {} if version is None else {"weight_version": int(version)}


def set_miles_counters(actor: Any, counters: Mapping[str, int]) -> None:
    if "weight_version" in counters:
        from .full_parameter.rank_state import can_set_model_weight_version, set_model_weight_version

        if not can_set_model_weight_version(actor):
            raise CutPluginError(_NO_WEIGHT_VERSION_CARRIER)
        set_model_weight_version(actor, int(counters["weight_version"]))


_NO_WEIGHT_VERSION_CARRIER = ("the cut carries a weight version but the trainer has no model companion "
                              "(nor a weight_updater counter) to carry it")


def _can_carry_weight_version(actor: Any) -> bool:
    from .full_parameter.rank_state import can_set_model_weight_version

    return can_set_model_weight_version(actor)


def train_state_digest(snap: Mapping[str, Any]) -> str:
    """Digest of the training state WITHOUT the publication counter (``miles_counters``):
    a re-publication legitimately advances ``weight_version`` without touching the
    trainable state (GPU harness pre-step comparisons)."""
    return state_digest({k: v for k, v in snap.items() if k != "miles_counters"})


def _entry_moments(entry: Mapping[str, Any]) -> Mapping[str, Any]:
    """Moment tensors of one named-export entry (fork-M5 ``tensors`` or a plain ``state``)."""
    return entry.get("tensors") or entry.get("state") or {}


def _entry_step(entry: Mapping[str, Any]) -> Any:
    """Adam step of one named-export entry: per-parameter state (torch Adam) or the
    group hyper-parameters (TE/apex fused Adam); None before the first step."""
    for source in (entry.get("scalars"), entry.get("state"), entry.get("hyper")):
        if isinstance(source, Mapping) and source.get("step") is not None:
            return source["step"]
    return None


def resume_inputs(actor: Any) -> dict[str, Any]:
    """What :func:`resume_rank_state` reads from the live trainer: the optimizer
    group lrs and the Megatron LR scheduler progress."""
    from yeto.rl.engine.resume_manifest import scheduler_progress_of

    return {"lrs": [float(g["lr"]) for g in getattr(actor.optimizer, "param_groups", ()) if "lr" in g],
            "scheduler_progress": scheduler_progress_of(actor.opt_param_scheduler)}


def resume_rank_state(actor: Any, optimizer_named: Any, *, lrs: list[float] | None = None,
                      scheduler_progress: int | None = None) -> dict[str, Any]:
    """This rank's :class:`~yeto.rl.engine.resume_manifest.OptimizerResumeState` (as a dict),
    read from the named optimizer export and the Megatron LR scheduler.
    ``lrs`` / ``scheduler_progress`` (from :func:`resume_inputs`, taken at the step
    boundary) replace the reads of ``actor`` (then ``None`` is allowed)."""
    from yeto.rl.engine.resume_manifest import build_rank_state

    if lrs is None or scheduler_progress is None:
        live = resume_inputs(actor)
        lrs = live["lrs"] if lrs is None else lrs
        scheduler_progress = live["scheduler_progress"] if scheduler_progress is None else scheduler_progress
    entries = (optimizer_named or {}).get("entries") or {}
    steps = [s for s in (_entry_step(e) for e in entries.values()) if s is not None]
    return build_rank_state(
        steps_by_group={"named": steps},
        scheduler_progress=int(scheduler_progress),
        lrs=list(lrs),
        moments_by_name={n: _entry_moments(e) for n, e in entries.items()},
    ).to_dict()


def _native_owned_ranges(actor: Any, named: list, exported: Any, step: int) -> dict[str, tuple[int, int, int]]:
    """Check every locally owned Adam range before reducing the state to sampled fingerprints."""
    from .dp_invariant_state import optimizer_slots
    from yeto.rl.engine.resume_manifest import MOMENT_KEYS, _as_int_step

    owned = {s.name: (int(s.start), int(s.end), int(s.model_param.numel()))
             for s in optimizer_slots(actor.optimizer, named) if s.end > s.start}
    entries = (exported or {}).get("entries", {})
    if set(owned) != set(entries):
        raise CutPluginError(f"native Adam entries differ from local optimizer slots: {sorted(set(owned) ^ set(entries))[:4]}")
    for name, (start, end, size) in owned.items():
        e = entries[name]
        if (e.get("start", 0), e.get("end", size), e.get("numel", size)) != (start, end, size):
            raise CutPluginError(f"{name}: native Adam range differs from the local optimizer slot")
        value = _entry_step(e)
        if value is None or _as_int_step(value) != step:
            raise CutPluginError(f"{name}: missing or inconsistent native Adam step, expected {step}")
        moments = _entry_moments(e)
        for key in ("param", *MOMENT_KEYS):
            tensor = moments.get(key, e.get("param") if key == "param" else None)
            if tensor is None or tensor.numel() != end - start:
                raise CutPluginError(f"{name}: missing or incomplete native Adam {key} for [{start}, {end})")
    return owned


def resume_state(actor: Any, *, required_adam_step: int | None = None) -> dict[str, Any]:
    """Plugin: ``{"path": shard name, "resume": rank state}`` of the live trainer (first-step check)."""
    import torch

    try:
        backend = _backend(actor)
        coord = _require(actor, backend)
        with trainer_resident(actor):
            named = _adapters(actor, backend)
            with torch.no_grad():
                exported = backend.export_optimizer(actor.optimizer, named)
            result = {"path": shard_name(coord), "resume": resume_rank_state(actor, exported)}
            if required_adam_step is not None:
                result.update(coord=dict(coord), adapter_names=[n for n, _ in named],
                              owned_ranges=_native_owned_ranges(actor, named, exported, required_adam_step))
            return result
    except Exception as error:  # noqa: BLE001 -- returned, not raised (see save_cut_shard)
        return {REFUSED: f"{type(error).__name__}: {error}", REFUSAL_KIND: "failed_before_write"}


RESUME_STATE = f"{_MODULE}.resume_state"


def _add_param_layout(snap: dict[str, Any], actor: Any, backend: Any, named: list) -> None:
    """R-5: a full-parameter shard records its ``param_layout`` for the offline TP/PP/EP
    merge. Save and restore both call this, so the restored state digest covers the same
    keys as the saved one."""
    layout = getattr(backend, "param_layout", None)
    if _tuning(backend, named) != "full" or not callable(layout):
        return
    try:
        snap["param_layout"] = layout(actor, named)
    except Exception as error:  # the cut stays valid for resume; only the offline merge refuses it
        snap["param_layout"] = {"error": f"{type(error).__name__}: {error}"}


def _snapshot(actor: Any, backend: Any, named: list, *, on_device: bool = False) -> dict[str, Any]:
    """The shard state at this step boundary. ``on_device``: the adapter and
    optimizer tensors are device copies (device-to-device, no wait for the host);
    :func:`to_host` later makes them exactly the host snapshot."""
    if on_device:
        adapter = {n: p.detach().clone() for n, p in named}
        optimizer_named = backend.export_optimizer(actor.optimizer, named, on_device=True)
    else:
        adapter = {n: p.detach().to("cpu").clone() for n, p in named}
        optimizer_named = backend.export_optimizer(actor.optimizer, named)
    return {
        "adapter": adapter,
        "optimizer_named": optimizer_named,
        "scheduler": actor.opt_param_scheduler.state_dict(),
        "megatron_counters": backend.megatron_counters(),
        "miles_counters": miles_counters(actor),
    }


def to_host(value: Any) -> Any:
    """``value`` with every non-CPU tensor copied to the host (containers rebuilt,
    everything else as it is). A CPU tensor is returned as it is."""
    import torch

    if isinstance(value, torch.Tensor):
        return value if value.device.type == "cpu" else value.to("cpu")
    if isinstance(value, dict):
        return {k: to_host(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_host(v) for v in value]
    if isinstance(value, tuple):
        return tuple(to_host(v) for v in value)
    return value


# Device copies of a background cut need this much free device memory besides
# their own size (twice the copies: the allocator's rounding and what training
# allocates next); below it the capture stays on the host path
DEVICE_COPY_ENV = "YETO_RL_CUT_DEVICE_COPY"
DEVICE_COPY_HEADROOM_BYTES = 1 << 30


def _device_copy_plan(actor: Any, named: list) -> tuple[bool, str]:
    """(copy on the device?, why): the device path needs CUDA parameters, a trainer
    that stays resident, and free memory for the copies (adapter + FP32 master +
    two Adam moments, estimated)."""
    import torch

    if os.environ.get(DEVICE_COPY_ENV, "1").strip().lower() in {"0", "false", "no", "off"}:
        return False, "disabled"
    devices = {p.device for _, p in named}
    if len(devices) != 1 or next(iter(devices)).type != "cuda":
        return False, "not_cuda"
    need = sum(p.numel() * (p.element_size() + 3 * 4) for _, p in named)
    free, _total = torch.cuda.mem_get_info(next(iter(devices)))
    if free < 2 * need + DEVICE_COPY_HEADROOM_BYTES:
        return False, f"low_device_memory(free={free},need={need})"
    if _sleeps_after_cut(actor):
        # --offload-train: the trainer sleeps right after the cut (colocated), so nothing
        # may read the device copies later (they failed with "CUDA error: invalid
        # argument" in GPU run e1g-yeto-miles-sync-1): they are staged on the host
        # before the capture returns (_stage)
        return True, "ok_staged"
    return True, "ok"


def _sleeps_after_cut(actor: Any) -> bool:
    return bool(getattr(getattr(actor, "args", None), "offload_train", False))


# --------------------------------------------------------------------------
# Plugins
# --------------------------------------------------------------------------


def shard_name(coord: Mapping[str, int]) -> str:
    # intra_dp excludes CP, so different CP ranks otherwise overwrite each other.
    suffix = ""
    if coord.get("cp_size", 1) > 1:
        suffix = f"_cp{coord['cp'] if 'cp' in coord else coord['global_rank']}"
    return f"trainer_tp{coord['tp']}_pp{coord['pp']}_dp{coord['dp']}{suffix}.pt"


REFUSED = "refused"  # key of a "nothing written" result (reason text)
REFUSAL_KIND = "refusal_kind"  # "refused" (deliberate) | "failed_before_write"


# Shards being written by a background thread of this rank, by cut id
_PENDING_SHARDS: dict[str, Any] = {}


# ``save_cut_shard(background=HOST_BACKGROUND)``: a host copy written by a
# thread of this rank, no other copy (peer snapshots of a 30B trainer: 8 ranks x
# about 59 GB of host memory next to a training container at about 289 GiB of 768)
HOST_BACKGROUND = "host"


def save_cut_shard(actor: Any, *, directory: str, cut_id: str, background: bool | str = False) -> dict[str, Any]:
    """Write this rank's shard (tmp + fsync + rename) and return its summary.

    A refusal (unsupported configuration, not at a step boundary, ...) is
    RETURNED as ``{"refused": reason}`` instead of raised: Miles marks a cell
    errored on any ``run_plugin`` exception (GPU run 2026-09-30), which
    would turn a clean "no cut" into a dead trainer.

    ``background``: take the state now (at this step boundary) and write, hash
    and summarize it off the training thread (:func:`_write_background`), so
    training goes on; returns ``{"pending": cut_id}``. :func:`finish_cut_shard`
    returns the summary, :func:`poll_cut_shard` says whether it is ready.

    ``background="host"`` (:data:`HOST_BACKGROUND`, peer snapshots): the
    state is copied to host memory here (the host path of :func:`_capture`) and a
    thread of this rank writes the shard from that copy (:func:`_write_refusing`,
    the inline write's code), without the device copies, the shared-memory buffer
    and the writer process of the device background path: those hold up to three copies of the
    shard at once, about 1.4 TB on an 8-rank 30B trainer.
    """
    host = background == HOST_BACKGROUND
    try:
        with trainer_resident(actor):
            captured = _capture(actor, cut_id=cut_id, device_copy=bool(background) and not host)
    except CutPluginError as error:
        return {REFUSED: str(error), REFUSAL_KIND: "refused"}
    if host:
        captured["capture"] = {**captured["capture"], "reason": "host_background"}
    if not background:
        try:
            return _write_refusing(captured, directory=directory, cut_id=cut_id)
        finally:
            _release_capture(captured, cut_id)
    from concurrent.futures import ThreadPoolExecutor

    if cut_id in _PENDING_SHARDS:
        return {REFUSED: f"cut {cut_id} is already being written", REFUSAL_KIND: "refused"}
    # Read before the hand-off: the writer owns ``captured`` from submit on, and the
    # host writer empties it (_release_capture) once written, possibly before submit returns
    started = {"pending": cut_id, "coord": dict(captured["coord"]), "capture": dict(captured["capture"])}
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"yeto-cut-{cut_id}")
    write = _write_host_background if host else _write_background
    _PENDING_SHARDS[cut_id] = (pool, pool.submit(write, captured, directory=directory, cut_id=cut_id))
    pool.shutdown(wait=False)
    return started


def poll_cut_shard(actor: Any, *, cut_id: str) -> dict[str, Any]:
    """Whether this rank's background write of ``cut_id`` finished (never waits):
    ``{"done": bool}``; ``done`` with ``"missing"`` when nothing is pending."""
    pending = _PENDING_SHARDS.get(cut_id)
    if pending is None:
        return {"done": True, "missing": True}
    return {"done": bool(pending[1].done())}


def _write_host_background(captured: dict[str, Any], *, directory: str, cut_id: str) -> dict[str, Any]:
    """Thread of the trainer process: :func:`_write_refusing` of a host capture,
    then the host copy is released (:func:`_release_capture`) before the
    summary is ready."""
    try:
        result = _write_refusing(captured, directory=directory, cut_id=cut_id)
    except BaseException:
        _remove_partial(directory, captured["coord"])
        raise
    finally:
        _release_capture(captured, cut_id)
    return {**result, "writer": {"mode": "host_thread"}}


def _release_capture(captured: dict[str, Any], cut_id: str) -> None:
    """Drop the host copy of a written (or refused) host capture and give its
    memory back to the OS (:mod:`yeto.rl.engine.host_memory`). The
    caller holds the last reference: the capture is emptied in place."""
    from yeto.rl.engine.host_memory import anonymous_rss_mib

    held = anonymous_rss_mib()
    captured.clear()
    _release_host_memory(f"released {cut_id}", rss_anon_mib_with_copy=held)


def _release_host_memory(what: str, **fields: Any) -> None:
    """:func:`yeto.rl.engine.host_memory.release_host_memory`, logged for the driver."""
    import json

    from yeto.rl.engine.host_memory import release_host_memory

    print(f"yeto cut host memory {what} " + json.dumps({**fields, **release_host_memory()}), flush=True)


def finish_cut_shard(actor: Any, *, cut_id: str) -> dict[str, Any]:
    """The summary of a background :func:`save_cut_shard` (waits for its thread).
    Its ``writer`` key says where the shard was serialized and hashed."""
    pending = _PENDING_SHARDS.pop(cut_id, None)
    if pending is None:
        return {REFUSED: f"no background write of cut {cut_id} on this rank", REFUSAL_KIND: "failed_before_write"}
    try:
        return pending[1].result()
    except Exception as error:  # noqa: BLE001 - reported like a refusal: the cut is not committed
        return {REFUSED: f"background write of cut {cut_id} failed: {error!r}", REFUSAL_KIND: "failed"}


def _write_refusing(captured: dict[str, Any], *, directory: str, cut_id: str) -> dict[str, Any]:
    try:
        return _write(_with_resume(_on_host(captured)), directory=directory, cut_id=cut_id)
    except CutPluginError as error:
        return {REFUSED: str(error), REFUSAL_KIND: "refused"}


# A background cut is serialized (torch.save), hashed and committed in a
# writer process of this rank, not in a thread of the trainer process: the writer
# thread competed with training (each trained token about 8 % slower while it ran,
# GPU runs e1g/e1h). The trainer copies the state into shared memory and hands it
# over; the writer process writes the same file and summary. "0" keeps the thread.
WRITER_PROCESS_ENV = "YETO_RL_CUT_WRITER_PROCESS"
_WRITER: list[Any] = []  # this rank's writer process pool (one worker), started lazily


def _writer_enabled() -> bool:
    return os.environ.get(WRITER_PROCESS_ENV, "1").strip().lower() not in {"0", "false", "no", "off"}


def _writer_init() -> None:
    """Writer process start: below training in CPU priority, one intra-op thread."""
    import torch

    try:
        os.nice(10)
    except OSError:
        pass
    torch.set_num_threads(1)


def _writer_pool() -> Any:
    if not _WRITER:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        import torch.multiprocessing  # noqa: F401 - registers the shared-memory tensor pickling

        # spawn: the trainer has CUDA initialized (fork would copy it); the child never touches CUDA
        _WRITER.append(ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"),
                                           initializer=_writer_init))
        import atexit

        atexit.register(_drop_writer_pool)  # stop it before interpreter teardown
    return _WRITER[0]


def _drop_writer_pool() -> None:
    if _WRITER:
        _WRITER.pop().shutdown(wait=False, cancel_futures=True)


def _remove_partial(directory: str, coord: Mapping[str, int]) -> None:
    """Remove what a dead writer process left of this rank's shard (no summary was
    returned, so no manifest names it)."""
    final = os.path.join(directory, shard_name(coord))
    for path in (final + ".tmp", final):
        if os.path.exists(path):
            os.remove(path)


def _write_background(captured: dict[str, Any], *, directory: str, cut_id: str) -> dict[str, Any]:
    """Thread of the trainer process: the state to the host and into one shared buffer
    (:func:`_pack`), then the writer process serializes, hashes and summarizes it.
    When the writer process fails (it died, the state did not pickle, ...) this thread
    writes the same shard itself and the summary's ``writer`` says so (``mode=thread``,
    ``fallback``)."""
    try:
        try:
            skeleton, layout, flat = _pack(_on_host(captured))
        finally:
            _STAGING.free.set()  # a staged snapshot (sync cuts) is copied out or dropped
    except CutPluginError as error:
        return {REFUSED: str(error), REFUSAL_KIND: "refused"}
    fallback = "disabled"
    if _writer_enabled():
        try:
            result = _writer_pool().submit(_write_packed, skeleton, layout, flat,
                                           directory=directory, cut_id=cut_id).result()
            return {**result, "writer": {"mode": "process"}}
        except Exception as error:  # noqa: BLE001 - fall back to this thread, say why
            _drop_writer_pool()
            fallback = f"writer process failed: {error!r}"[:500]
            print("yeto cut writer fallback " + repr({"cut_id": cut_id, "reason": fallback}), flush=True)
            _remove_partial(directory, captured["coord"])
    return {**_write_refusing(_unpack(skeleton, layout, flat), directory=directory, cut_id=cut_id),
            "writer": {"mode": "thread", "fallback": fallback}}


class _Staging:
    """The reused host buffer of :func:`_stage` (pinned when CUDA is available) and
    whether a staged snapshot still lives in it (set again once :func:`_pack` copied
    it out). One per trainer process."""

    ALIGN = 64

    def __init__(self) -> None:
        import threading

        self.buffer = None
        self.free = threading.Event()
        self.free.set()

    def flat(self, nbytes: int):
        import torch

        if self.buffer is None or self.buffer.numel() < nbytes:
            self.buffer = None
            self.buffer = torch.empty(nbytes, dtype=torch.uint8, pin_memory=torch.cuda.is_available())
        return self.buffer


_STAGING = _Staging()
STAGING_WAIT_S = 600.0


def _tensors(value: Any, out: list) -> list:
    import torch

    if isinstance(value, torch.Tensor):
        out.append(value)
    elif isinstance(value, Mapping):
        for v in value.values():
            _tensors(v, out)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _tensors(v, out)
    return out


def _stage(snap: Any, *, include_cpu: bool = False) -> Any:
    """``snap`` with every contiguous non-CPU tensor replaced by a view of the
    process's staging buffer holding its exact bytes (copied asynchronously, ONE
    synchronization at the end); other tensors (CPU unless ``include_cpu``, a test
    hook; non-contiguous) are copied to the host on their own as :func:`to_host` does. The views are valid until
    :func:`_pack` copies them out (the writer thread then marks the buffer free)."""
    import torch

    if not _STAGING.free.wait(STAGING_WAIT_S):
        raise CutPluginError("the previous cut's staged state was never handed to its writer")
    stageable = [t for t in _tensors(snap, [])
                 if (include_cpu or t.device.type != "cpu") and t.is_contiguous()]
    if not stageable:
        return to_host(snap)
    _STAGING.free.clear()
    align = _Staging.ALIGN
    offsets, total = {}, 0
    for t in stageable:
        if id(t) not in offsets:
            offsets[id(t)] = total
            total += -(-t.numel() * t.element_size() // align) * align
    flat = _STAGING.flat(total)
    views: dict[int, Any] = {}

    def staged(value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            if id(value) in offsets:
                if id(value) not in views:
                    start = offsets[id(value)]
                    view = flat[start:start + value.numel() * value.element_size()].view(value.dtype)
                    view = view.view(value.shape)
                    view.copy_(value, non_blocking=True)
                    views[id(value)] = view
                return views[id(value)]
            return value if value.device.type == "cpu" else value.to("cpu")
        if isinstance(value, dict):
            return {k: staged(v) for k, v in value.items()}
        if isinstance(value, list):
            return [staged(v) for v in value]
        if isinstance(value, tuple):
            return tuple(staged(v) for v in value)
        return value

    try:
        out = staged(snap)
        devices = {t.device for t in stageable if t.device.type == "cuda"}
        for device in devices:
            torch.cuda.synchronize(device)  # every staged copy is complete
    except BaseException:
        _STAGING.free.set()
        raise
    return out



_PACKED = "__yeto_packed__"


def _pack(value: Any) -> tuple[Any, list, Any]:
    """(skeleton, layout, flat): ``value`` with every packable CPU tensor replaced by
    ``{_PACKED: index}`` and its bytes copied into ONE shared-memory buffer ``flat``
    (``layout[index]`` = offset, dtype, shape). Packable: contiguous and the sole
    owner of its whole storage, so :func:`_unpack` rebuilds a tensor that saves to
    the same bytes. Other tensors stay in the skeleton, moved to shared memory one by
    one. One buffer is one file descriptor to hand over: per-tensor sharing passed
    about 400 descriptors per cut through the trainer process's resource sharer
    while the next round trained (measured in a background-cut profile run)."""
    import torch

    tensors: list = []
    _collect(value, tensors)
    owners: dict[int, int] = {}
    for t in tensors:
        key = t.untyped_storage().data_ptr()
        owners[key] = owners.get(key, 0) + 1

    staging = _STAGING.buffer
    staged_ptr = None if staging is None else staging.untyped_storage().data_ptr()

    def packable(t: Any) -> bool:
        storage = t.untyped_storage()
        if staged_ptr is not None and storage.data_ptr() == staged_ptr and t.device.type == "cpu":
            return t.is_contiguous() and t.numel() > 0  # a view of the staging buffer: copied out
        return (t.device.type == "cpu" and t.is_contiguous() and t.storage_offset() == 0
                and storage.nbytes() == t.numel() * t.element_size() and owners[storage.data_ptr()] == 1
                and t.numel() > 0)

    chosen = [t for t in tensors if packable(t)]
    offsets, total = {}, 0
    for t in chosen:
        offsets[id(t)] = total
        total += -(-t.numel() * t.element_size() // 64) * 64
    flat = torch.empty(max(total, 1), dtype=torch.uint8).share_memory_()
    layout: list = []

    def walk(v: Any) -> Any:
        if isinstance(v, torch.Tensor):
            if id(v) not in offsets:
                return v.share_memory_() if v.device.type == "cpu" else v
            start, nbytes = offsets[id(v)], v.numel() * v.element_size()
            flat[start:start + nbytes].copy_(v.reshape(-1).view(torch.uint8))
            layout.append((start, v.dtype, tuple(v.shape)))
            return {_PACKED: len(layout) - 1}
        if isinstance(v, dict):
            return {k: walk(x) for k, x in v.items()}
        if isinstance(v, list):
            return [walk(x) for x in v]
        if isinstance(v, tuple):
            return tuple(walk(x) for x in v)
        return v

    return walk(value), layout, flat


def _collect(value: Any, out: list) -> None:
    import torch

    if isinstance(value, torch.Tensor):
        out.append(value)
    elif isinstance(value, Mapping):
        for v in value.values():
            _collect(v, out)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _collect(v, out)


def _unpack(skeleton: Any, layout: list, flat: Any) -> Any:
    """The value :func:`_pack` packed: every packed tensor is a fresh tensor holding
    its own copy of the bytes."""
    import torch

    def walk(v: Any) -> Any:
        if isinstance(v, dict) and _PACKED in v and len(v) == 1:
            start, dtype, shape = layout[v[_PACKED]]
            numel = 1
            for d in shape:
                numel *= int(d)
            nbytes = numel * torch.empty((), dtype=dtype).element_size()
            return flat[start:start + nbytes].clone().view(dtype).view(shape)
        if isinstance(v, dict):
            return {k: walk(x) for k, x in v.items()}
        if isinstance(v, list):
            return [walk(x) for x in v]
        if isinstance(v, tuple):
            return tuple(walk(x) for x in v)
        return v

    return walk(skeleton)


def _write_packed(skeleton: Any, layout: list, flat: Any, *, directory: str, cut_id: str) -> dict[str, Any]:
    """Writer process: :func:`_write_refusing` of the unpacked state."""
    return _write_refusing(_unpack(skeleton, layout, flat), directory=directory, cut_id=cut_id)


def _capture(actor: Any, *, cut_id: str, device_copy: bool = False) -> dict[str, Any]:
    """Everything the shard and its summary need, read at the step boundary.

    Host path: CPU copies, taken here. ``device_copy`` (background cuts): the
    adapter and optimizer tensors are copied device-to-device here and reach the
    host in the writer thread (:func:`_on_host`), so the trainer waits only for
    the device copies. The device path is skipped (host path, reason in
    ``capture``) without CUDA parameters, with too little free device memory, or
    when a device copy runs out of memory; the shard is the same either way."""
    import torch

    backend = _backend(actor)
    coord = _require(actor, backend)
    if _STEP_GRAD_NORMS or _STEP_APPLIED_LRS or _STEP_LOSSES:
        raise CutPluginError("per-step records not drained: the cut is not at an optimizer-step boundary")
    import json
    import time

    marks = [time.monotonic()]
    named = _adapters(actor, backend)
    on_device, reason = _device_copy_plan(actor, named) if device_copy else (False, "inline")
    with torch.no_grad():
        snap = None
        if on_device:
            try:
                snap = _snapshot(actor, backend, named, on_device=True)
            except torch.cuda.OutOfMemoryError:
                snap, on_device, reason = None, False, "device_oom"
                torch.cuda.empty_cache()
        if snap is None:
            snap = _snapshot(actor, backend, named)
        _add_param_layout(snap, actor, backend, named)
        ready = None
        if on_device and _sleeps_after_cut(actor):
            snap = _stage(snap)  # host views; the device copies are dropped here
        elif on_device and any(p.is_cuda for _, p in named):
            ready = torch.cuda.Event()
            ready.record()
        marks.append(time.monotonic())
        rng = backend.capture_rng()
    capture = {"mode": "device" if on_device else "host", "reason": reason}
    captured = {"coord": coord, "snap": snap, "rng": rng, "capture": capture, "ready": ready,
                "scheduler_samples": int(actor.opt_param_scheduler.num_steps),
                "tuning": _tuning(backend, named), "adapter_names": sorted(n for n, _ in named),
                # what resume_rank_state reads from the live trainer, as it is now
                "resume_inputs": resume_inputs(actor)}
    marks.append(time.monotonic())
    if not on_device:
        captured["resume"] = resume_rank_state(actor, snap["optimizer_named"], **captured["resume_inputs"])
    marks.append(time.monotonic())
    # Diagnosis: where the step-boundary capture of a cut goes (driver log only)
    print("yeto cut capture timing " + json.dumps({**dict(zip(
        ("snapshot_s", "rng_tuning_s", "resume_state_s"),
        (round(b - a, 3) for a, b in zip(marks, marks[1:])))), "capture": capture}), flush=True)
    return captured


def _on_host(captured: dict[str, Any]) -> dict[str, Any]:
    """``captured`` with its device copies on the host (runs off the training
    thread). Host captures are returned as they are."""
    ready = captured.get("ready")
    if ready is None and "resume" in captured:
        return captured
    if ready is not None:
        ready.synchronize()  # the device copies are complete (whatever stream training uses)
    return {**captured, "snap": to_host(captured["snap"]), "ready": None}


def _with_resume(captured: dict[str, Any]) -> dict[str, Any]:
    """``captured`` with the sharded-optimizer resume state a device capture defers (computed from
    the host snapshot and the step-boundary resume inputs)."""
    if "resume" in captured:
        return captured
    return {**captured, "resume": resume_rank_state(None, captured["snap"]["optimizer_named"],
                                                    **captured["resume_inputs"])}


def _write(captured: dict[str, Any], *, directory: str, cut_id: str) -> dict[str, Any]:
    import torch

    coord, snap, rng = captured["coord"], captured["snap"], captured["rng"]
    shard = {"schema": SHARD_SCHEMA, "cut_id": cut_id, "coord": dict(coord), **snap, "rng": rng}
    os.makedirs(directory, exist_ok=True)
    name = shard_name(coord)
    final = os.path.join(directory, name)
    if os.path.exists(final):
        raise CutPluginError(f"cut shard {final} already exists (cuts are immutable)")
    tmp = final + ".tmp"
    from . import cut_injection

    kill = cut_injection.is_rank(coord, cut_injection.save_kill_rank())
    with open(tmp, "wb") as fh:
        if kill:  # test-only (G-4.5): die with a half-written temp file
            import io

            buffer = io.BytesIO()
            torch.save(_interned(to_safe(shard)), buffer)
            data = buffer.getvalue()
            fh.write(data[: len(data) // 2])
            fh.flush()
            os.fsync(fh.fileno())
            cut_injection.kill_now(f"save_cut shard {name} half written")
        torch.save(_interned(to_safe(shard)), fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, final)
    from yeto.rl.engine.cut import push_shard_from_rank

    digest, size = _sha256(final), os.path.getsize(final)  # before the push drops the local copy
    pushed = push_shard_from_rank(final) or {}  # staged store: this rank uploads its own shard
    return {
        **pushed,
        "path": name,
        "sha256": digest,
        "bytes": size,
        "coord": dict(coord),
        "scheduler_samples": captured["scheduler_samples"],
        "has_optimizer_state": snap["optimizer_named"] is not None,
        "has_rng": rng is not None,
        "state_digest": state_digest(snap),
        "train_state_digest": train_state_digest(snap),
        "weight_version": (snap.get("miles_counters") or {}).get("weight_version"),
        "rng_digest": state_digest(rng),
        "components": component_digests({"state": snap, "rng": rng}),
        "tuning": captured["tuning"],
        "adapter_tensors": len(captured["adapter_names"]),
        "adapter_names": captured["adapter_names"],
        "optimizer_names": sorted((snap["optimizer_named"] or {}).get("entries", {})),
        "resume": captured["resume"],
    }


def _interned(value: Any) -> Any:
    """``value`` with every string interned. Pickle writes a string once per object
    and back-references repeats of the same object; interning makes that depend on
    the values only, so a shard serialized in the writer process (whose strings
    arrived unpickled, as separate objects) has the same bytes as one serialized in
    the trainer."""
    import sys

    if isinstance(value, str):
        return sys.intern(value)
    if isinstance(value, dict):
        return {_interned(k): _interned(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_interned(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_interned(v) for v in value)
    return value


def _load_verified(directory: str, entry: Mapping[str, Any], cut_id: str) -> dict[str, Any]:
    import torch

    from yeto.rl.engine.cut import drop_fetched_shard, fetch_shard_to_rank

    path = os.path.join(directory, entry["path"])
    # a shard another node wrote (multi-node island, one stage per node): from the
    # object store into this node's stage; dropped again once loaded
    try:
        fetched = fetch_shard_to_rank(path)
    except Exception as error:  # noqa: BLE001 - reported as the missing shard below
        raise CutPluginError(f"cut shard {path} is not on this node and could not be fetched: "
                             f"{type(error).__name__}: {error}") from None
    if not os.path.isfile(path) or os.path.getsize(path) != int(entry["bytes"]):
        raise CutPluginError(f"cut shard {path} is missing or truncated")
    if _sha256(path) != entry["sha256"]:
        raise CutPluginError(f"cut shard {path} checksum mismatch")
    # weights_only: a cut shard is data, never code (test_provenance).
    shard = from_safe(torch.load(path, map_location="cpu", weights_only=True))
    if fetched is not None:
        drop_fetched_shard(path)
    if shard.get("schema") != SHARD_SCHEMA or shard.get("cut_id") != cut_id:
        raise CutPluginError(f"{path} is not a shard of cut {cut_id!r}")
    return shard


def _is_ranged(state: Any) -> bool:
    entries = (state or {}).get("entries") if isinstance(state, Mapping) else None
    return bool(entries) and all(isinstance(e, Mapping) and {"start", "end", "numel", "tensors"} <= set(e)
                                 for e in entries.values())


def optimizer_ranges(state: Any) -> dict[str, tuple[int, int, int]]:
    """{name: (start, end, numel)} of a range-tagged (fork-M5) optimizer export."""
    return {n: (int(e["start"]), int(e["end"]), int(e["numel"])) for n, e in (state or {}).get("entries", {}).items()}


def range_problems(saved: Any, fresh: Any) -> list[str]:
    """Saved per-rank optimizer ranges vs the rebuilt optimizer's (fail closed on any difference)."""
    a, b = optimizer_ranges(saved), optimizer_ranges(fresh)
    out = [f"{n}: missing in the {'cut' if n not in a else 'rebuilt optimizer'}" for n in sorted(set(a) ^ set(b))]
    out += [f"{n}: cut range {a[n]} != rebuilt {b[n]}" for n in sorted(set(a) & set(b)) if a[n] != b[n]]
    return out


def local_states(state: Mapping[str, Any]) -> list[dict[str, Any]]:
    """This rank's shard plus zero fillers for the ranges other DP ranks own.

    The fork-M5 merge requires full coverage; the fillers satisfy it and are
    never written (the loader slices exactly this rank's ``[start, end)``).
    """
    import torch

    fillers: list[dict[str, Any]] = []
    for name, e in state["entries"].items():
        start, end, numel = int(e["start"]), int(e["end"]), int(e["numel"])
        for lo, hi in ((0, start), (end, numel)):
            if hi <= lo:
                continue
            piece = {**e, "start": lo, "end": hi,
                     "tensors": {k: torch.zeros(hi - lo, dtype=v.dtype) for k, v in e["tensors"].items()}}
            for filler in fillers:
                if name not in filler["entries"]:
                    filler["entries"][name] = piece
                    break
            else:
                fillers.append({**{k: v for k, v in state.items() if k != "entries"}, "entries": {name: piece}})
    return [dict(state)] + fillers


def _peer_entries(files: list[Mapping[str, Any]], coord: Mapping[str, int]) -> list[Mapping[str, Any]]:
    """Other DP ranks' shards for the same tensor, pipeline and context ranks."""
    own = shard_name(coord)
    return [
        f for f in files
        if f["path"] != own
        and (f.get("coord") or {}).get("tp") == coord["tp"]
        and (f.get("coord") or {}).get("pp") == coord["pp"]
        and (f.get("coord") or {}).get("cp", 0) == coord.get("cp", 0)
    ]


REWIND_SCHEDULER = f"{_MODULE}.rewind_scheduler"


def rewind_scheduler(actor: Any, *, expected_samples: int | None = None) -> dict[str, Any]:
    """Set the LR scheduler progress back to 0 before a cut restore into a trainer
    that trained before in this process: a convertible node that converts again
    (its earlier stint stepped the scheduler; :func:`check_scheduler` refuses a
    scheduler past 0 because the load adds the saved progress). Everything else
    the restore overwrites, and its digest check still compares the restored
    adapter, optimizer, scheduler and counters with the cut."""
    scheduler = actor.opt_param_scheduler
    before = int(scheduler.num_steps)
    if expected_samples is not None and before != expected_samples:
        raise CutPluginError(f"native LoRA scheduler advanced from {expected_samples} to {before} before restore")
    scheduler.num_steps = 0
    return {"rewound_from": before}


def _scheduler_steps(state: Mapping[str, Any]) -> int:
    return int(state["num_iters"] if "num_iters" in state else state["num_steps"])


def check_scheduler(scheduler: Any, saved: Mapping[str, Any]) -> None:
    """Pre-check before Megatron ``OptimizerParamScheduler.load_state_dict``.

    Megatron's load ends with ``step(increment=num_steps)``, i.e. it ADDS the
    saved progress: restore_cut is only for a freshly built trainer whose
    scheduler is at 0. Hyper-parameters are compared strictly (the
    ``_check_and_set`` values: max/min lr, warmup/decay steps and style,
    weight-decay schedule), independent of ``override``/``use_checkpoint``
    flags -- a cut restores the same run.
    """
    if int(scheduler.num_steps) != 0:
        raise CutPluginError(
            f"LR scheduler already at {scheduler.num_steps}: restore_cut only restores into a freshly built trainer"
        )
    current = scheduler.state_dict()
    skip = {"num_steps", "num_iters"}
    diff = sorted(k for k in set(current) | set(saved) if k not in skip and current.get(k) != saved.get(k))
    if diff:
        raise CutPluginError(f"LR scheduler hyper-parameters differ from the cut: {diff}")


def rank_coords(actor: Any) -> dict[str, int]:
    """This rank's actual parallel coordinate (read back after a rebuild)."""
    return _backend(actor).coord()


RANK_COORDS = f"{_MODULE}.rank_coords"


def rebase_full_parameter_tracking(actor: Any) -> None:
    """After a restore loads the donor's LR scheduler, move Miles' full-parameter
    scheduler anchor to it. Without this the island's first global apply fails
    with "scheduler progress has no local-step receipt": the
    restored progress has no local step behind it on this trainer. A trainer
    without full-parameter tracking (LoRA cut path) is left alone."""
    from .full_parameter.rank_state import rank_policy_version

    if rank_policy_version(actor) is None:
        return
    try:
        from miles.backends.megatron_utils.full_parameter_state import rebase_full_parameter_scheduler_anchor
    except ImportError as exc:
        raise CutPluginError("this Miles cannot rebase full-parameter scheduler tracking after a restore") from exc
    rebase_full_parameter_scheduler_anchor(actor, reason="peer snapshot restore")


def forget_full_parameter_resident(actor: Any) -> None:
    """A restore writes the optimizer masters: Miles must not treat any
    fragment as already held by them (the resident-fragment apply skip).
    A Miles without that skip has nothing to forget."""
    try:
        from miles.backends.megatron_utils import full_parameter_state
    except ImportError:
        return
    forget = getattr(full_parameter_state, "forget_full_parameter_resident_fragments", None)
    if forget is not None:
        forget(actor)


def restore_cut_shard(actor: Any, *, directory: str, files: list[Mapping[str, Any]], cut_id: str) -> dict[str, Any]:
    """Verify and load this rank's shard; return the post-restore summary (identical digests expected)."""
    install_grad_norm_recorder()  # a rebuilt trainer process has no recorder yet
    bump_weights_version()  # rl-publish-fastpath: restore writes trainable weights
    forget_full_parameter_resident(actor)
    _inject_restore_sleep(actor)
    progress = {"written": False}
    try:
        with trainer_resident(actor):
            return _restore(actor, directory=directory, files=files, cut_id=cut_id, progress=progress)
    except Exception as error:  # noqa: BLE001
        if progress["written"]:
            raise  # state partly written: the trainer is unusable (RECOVERY_REQUIRED)
        # Nothing written: the trainer is untouched; return instead of raising so
        # Miles does not mark the cell errored (see save_cut_shard). A deliberate
        # refusal (CutPluginError) and any other failure before the first write
        # are told apart by REFUSAL_KIND; the trainer side raises CutError for both.
        kind = "refused" if isinstance(error, CutPluginError) else "failed_before_write"
        return {REFUSED: f"{type(error).__name__}: {error}", REFUSAL_KIND: kind}
    finally:
        # The loaded shard's host tensors are garbage once the trainer
        # holds their values (or the restore was refused).
        _release_host_memory(f"after restoring {cut_id}")


def _inject_restore_sleep(actor: Any) -> None:
    """Test-only (G-4.5): one rank sleeps before the restore."""
    from . import cut_injection

    target = cut_injection.restore_sleep()
    if target is not None and cut_injection.is_rank(_backend(actor).coord(), target[0]):
        import time

        time.sleep(target[1])


def _inject_restore_kill(coord: Mapping[str, int]) -> None:
    """Test-only (G-4.5): die after the adapter write, before the optimizer."""
    from . import cut_injection

    if cut_injection.is_rank(coord, cut_injection.restore_kill_rank()):
        cut_injection.kill_now("restore_cut after the adapter write")


def _restore(actor: Any, *, directory: str, files: list[Mapping[str, Any]], cut_id: str,
             progress: dict[str, bool] | None = None) -> dict[str, Any]:
    progress = progress if progress is not None else {"written": False}
    import torch

    backend = _backend(actor)
    coord = _require(actor, backend)
    name = shard_name(coord)
    entry = next((f for f in files if f["path"] == name), None)
    if entry is None:
        raise CutPluginError(f"cut {cut_id!r} has no shard for {name} (layout changed?)")
    shard = _load_verified(directory, entry, cut_id)
    saved = {k: v for k, v in shard["coord"].items() if k != "global_rank"}
    now = {k: v for k, v in coord.items() if k != "global_rank"}
    if saved != now:
        raise CutPluginError(f"shard coordinate {saved} != this rank {now} (same-shape restore only)")
    named = _adapters(actor, backend)
    adapter = shard["adapter"]
    names = {n for n, _ in named}
    if set(adapter) != names:
        raise CutPluginError(
            f"adapter names differ: missing={sorted(names - set(adapter))[:4]} extra={sorted(set(adapter) - names)[:4]}"
        )
    for n, p in named:
        if tuple(adapter[n].shape) != tuple(p.shape) or adapter[n].dtype != p.dtype:
            raise CutPluginError(f"adapter {n!r} shape/dtype differs from the rebuilt trainer")
    if shard["optimizer_named"] is None or shard["rng"] is None:
        raise CutPluginError("cut shard lacks optimizer state or RNG")
    if _is_ranged(shard["optimizer_named"]):
        # Same shape: this rank writes back exactly the ranges it saved (FP32 main and
        # moment shards of every DistOpt leaf -- dense and expert DP groups alike); no
        # peer shard is read, so EP ranks never mix their same-named expert params.
        fresh = backend.export_optimizer(actor.optimizer, named)
        problems = range_problems(shard["optimizer_named"], fresh)
        if problems:
            raise CutPluginError("optimizer shard ranges differ from the rebuilt trainer (same-shape restore "
                                 "only): " + "; ".join(problems[:4]))
        states = local_states(shard["optimizer_named"])
    else:
        states = [shard["optimizer_named"]]
        for peer in _peer_entries(files, coord):
            states.append(_load_verified(directory, peer, cut_id)["optimizer_named"])
    # Validate against the rebuilt optimizer and scheduler before any write.
    merged = backend.check_optimizer(actor.optimizer, named, states)
    check_scheduler(actor.opt_param_scheduler, shard["scheduler"])
    if "weight_version" in (shard.get("miles_counters") or {}) and not _can_carry_weight_version(actor):
        raise CutPluginError(_NO_WEIGHT_VERSION_CARRIER)
    progress["written"] = True
    with torch.no_grad():
        for n, p in named:
            p.data.copy_(adapter[n].to(device=p.device))
        _inject_restore_kill(coord)
        backend.load_optimizer(actor.optimizer, named, merged)
        # Opt-in diagnostics (a full optimizer export costs time and host memory on a
        # large model): the state read right after the load, to split "the load wrote
        # something else" from "changed afterwards" (GPU C1 diagnostic 2).
        after_load = (backend.export_optimizer(actor.optimizer, named)
                      if os.environ.get(RESTORE_DIAGNOSTICS_ENV) == "1" else None)
    actor.opt_param_scheduler.load_state_dict(shard["scheduler"])
    if int(actor.opt_param_scheduler.num_steps) != _scheduler_steps(shard["scheduler"]):
        raise CutPluginError("LR scheduler progress after restore differs from the cut")
    rebase_full_parameter_tracking(actor)
    backend.set_megatron_counters(shard.get("megatron_counters") or {})
    set_miles_counters(actor, shard.get("miles_counters") or {})
    refresh_actor_backup(actor)  # colocated update_weights may read the CPU backup
    for n, p in named:
        if not p.requires_grad:
            raise CutPluginError(f"adapter parameter {n!r} no longer requires grad")
    backend.restore_rng(shard["rng"])  # last: nothing below may consume randomness
    with torch.no_grad():
        snap = _snapshot(actor, backend, named)
        _add_param_layout(snap, actor, backend, named)  # the save digests include it
    rng_now = backend.capture_rng()
    summary = {
        "path": name,
        "coord": dict(coord),
        "scheduler_samples": int(actor.opt_param_scheduler.num_steps),
        "state_digest": state_digest(snap),
        "rng_digest": state_digest(rng_now),
        "components": component_digests({"state": snap, "rng": rng_now}),
        "resume": resume_rank_state(actor, snap["optimizer_named"]),
    }
    saved_snap = {k: shard.get(k) for k in snap}
    if state_digest(saved_snap) != summary["state_digest"]:
        # cut vs final re-export: free (both already in memory); the after-load split
        # only with the opt-in diagnostics
        summary["optimizer_cut_vs_reexport"] = optimizer_diff(shard.get("optimizer_named"), snap["optimizer_named"])
        if after_load is not None:
            summary["optimizer_cut_vs_after_load"] = optimizer_diff(shard.get("optimizer_named"), after_load)
            summary["optimizer_after_load_vs_reexport"] = optimizer_diff(after_load, snap["optimizer_named"])
        diffs = state_diff(saved_snap, snap)
        kinds: dict[str, int] = {}
        for p_, kind, _ in diffs:
            leaf = p_.rsplit("/", 1)[-1]
            kinds[f"{kind}:{leaf}"] = kinds.get(f"{kind}:{leaf}", 0) + 1
        summary["diff"] = {"count": len(diffs), "by_leaf": kinds, "first": diffs[:30]}
    return summary


# --------------------------------------------------------------------------
# DP resharding restore
# --------------------------------------------------------------------------

RESTORE_RESHARDED_SHARD = f"{_MODULE}.restore_resharded_shard"


def _same_tp_pp(files: list[Mapping[str, Any]], coord: Mapping[str, int]) -> list[Mapping[str, Any]]:
    return [f for f in files if (f.get("coord") or {}).get("tp") == coord["tp"]
            and (f.get("coord") or {}).get("pp") == coord["pp"]]


def _slice_check(export: Mapping[str, Any], merged: Mapping[str, Any]) -> list[str]:
    """After a load, this rank's re-exported ranges must equal the merged (gathered) state."""
    import torch

    out = []
    for name, entry in (export or {}).get("entries", {}).items():
        full = merged.get(name)
        if full is None:
            out.append(f"{name}: not in the cut")
            continue
        start, end = int(entry["start"]), int(entry["end"])
        if set(entry["tensors"]) != set(full["tensors"]) or set(entry["scalars"]) != set(full["scalars"]):
            # e.g. exp_avg/exp_avg_sq silently not restored (lazy optimizer state, GPU C1 diagnostic 2)
            out.append(f"{name}: restored state keys {sorted(entry['tensors'])}+{sorted(entry['scalars'])} "
                       f"!= cut {sorted(full['tensors'])}+{sorted(full['scalars'])}")
            continue
        for key, piece in entry["tensors"].items():
            want = full["tensors"][key][start:end]
            if not torch.equal(piece.reshape(-1).to(want.dtype), want):
                out.append(f"{name}.{key}[{start}:{end}] differs from the cut")
        for key, value in entry["scalars"].items():
            if not torch.equal(torch.as_tensor(value), torch.as_tensor(full["scalars"][key])):
                out.append(f"{name}.{key} (scalar) differs from the cut")
    return out


def restore_resharded_shard(
    actor: Any, *, directory: str, files: list[Mapping[str, Any]], cut_id: str,
    source_dp: int, rng_policy: str = "keep_on_dp_change",
) -> dict[str, Any]:
    """Load a cut written at another DP size into this freshly built rank.

    Every DP shard of this rank's (tp, pp) is read and verified; the adapter
    model copy, the LR scheduler and the Megatron counters are DP-replicated
    and must be identical in all of them. The named optimizer state (FP32
    main, moments, step, hyper-parameters) is merged over the source DP ranks
    (fork-M5 ``merge_named_optimizer_states``) and sliced to the range this
    rank owns now. RNG: 'keep_on_dp_change' keeps the fresh RNG of this
    process when DP changed (the caller records the seed mapping); with an
    unchanged DP the saved RNG of the same coordinate is restored exactly.
    Everything is validated before the first write.
    """
    install_grad_norm_recorder()
    bump_weights_version()  # rl-publish-fastpath: restore writes trainable weights
    forget_full_parameter_resident(actor)
    with trainer_resident(actor):
        return _restore_resharded(actor, directory=directory, files=files, cut_id=cut_id,
                                  source_dp=int(source_dp), rng_policy=rng_policy)


def _restore_resharded(actor, *, directory, files, cut_id, source_dp, rng_policy):
    import torch

    backend = _backend(actor)
    coord = _require(actor, backend, reshard=True)
    group = _same_tp_pp(files, coord)
    if len(group) != source_dp:
        raise CutPluginError(f"cut has {len(group)} DP shards for tp{coord['tp']}/pp{coord['pp']}, expected {source_dp}")
    shards = [_load_verified(directory, entry, cut_id) for entry in group]
    for shard in shards:
        saved = shard["coord"]
        for key in ("tp", "pp", "tp_size", "pp_size", "cp_size", "ep_size"):
            if int(saved.get(key, 1)) != int(coord.get(key, 1)):
                raise CutPluginError(f"shard {key}={saved.get(key)} != this rank {coord.get(key)} (only DP may change)")
        if int(saved["dp_size"]) != source_dp:
            raise CutPluginError(f"shard dp_size {saved['dp_size']} != source DP {source_dp}")
        if shard["optimizer_named"] is None or shard["rng"] is None:
            raise CutPluginError("cut shard lacks optimizer state or RNG")
    first = shards[0]
    for shard in shards[1:]:
        for key in ("adapter", "scheduler", "megatron_counters", "miles_counters"):
            if state_digest(shard.get(key)) != state_digest(first.get(key)):
                raise CutPluginError(f"DP shards disagree on the replicated {key}")
    dp_changes = int(coord["dp_size"]) != source_dp
    if dp_changes and rng_policy != "keep_on_dp_change":
        raise CutPluginError(f"RNG policy {rng_policy!r} cannot change DP {source_dp} -> {coord['dp_size']}")
    own_rng = None
    if not dp_changes:
        own = next((s for s in shards if int(s["coord"]["dp"]) == int(coord["dp"])), None)
        if own is None:
            raise CutPluginError("no shard for this DP rank although DP is unchanged")
        own_rng = own["rng"]
    named = _adapters(actor, backend)
    adapter = first["adapter"]
    names = {n for n, _ in named}
    if set(adapter) != names:
        raise CutPluginError(f"adapter names differ from the cut: {sorted(names ^ set(adapter))[:4]}")
    for n, p in named:
        if tuple(adapter[n].shape) != tuple(p.shape) or adapter[n].dtype != p.dtype:
            raise CutPluginError(f"adapter {n!r} shape/dtype differs from the rebuilt trainer")
    merged = backend.check_optimizer(actor.optimizer, named, [s["optimizer_named"] for s in shards])
    check_scheduler(actor.opt_param_scheduler, first["scheduler"])
    if "weight_version" in (first.get("miles_counters") or {}) and not _can_carry_weight_version(actor):
        raise CutPluginError(_NO_WEIGHT_VERSION_CARRIER)
    # ---- writes ----
    with torch.no_grad():
        for n, p in named:
            p.data.copy_(adapter[n].to(device=p.device))
        backend.load_optimizer(actor.optimizer, named, merged)
    actor.opt_param_scheduler.load_state_dict(first["scheduler"])
    if int(actor.opt_param_scheduler.num_steps) != _scheduler_steps(first["scheduler"]):
        raise CutPluginError("LR scheduler progress after restore differs from the cut")
    rebase_full_parameter_tracking(actor)
    backend.set_megatron_counters(first.get("megatron_counters") or {})
    set_miles_counters(actor, first.get("miles_counters") or {})  # same counter on the resharded path
    refresh_actor_backup(actor)
    if own_rng is not None:
        backend.restore_rng(own_rng)
    with torch.no_grad():
        export = backend.export_optimizer(actor.optimizer, named)
        adapters_now = {n: p.detach().to("cpu").clone() for n, p in named}
    problems = _slice_check(export, merged)
    if state_digest(adapters_now) != state_digest(adapter):
        problems.append("adapter after restore differs from the cut")
    if problems:
        raise CutPluginError("resharded restore mismatch: " + "; ".join(problems[:4]))
    return {
        "coord": dict(coord),
        "source_dp": source_dp,
        "scheduler_samples": int(actor.opt_param_scheduler.num_steps),
        # identical on every rank of a (tp, pp): the gathered full state
        "full_state_digest": state_digest({"adapter": adapter, "optimizer": merged,
                                           "scheduler": first["scheduler"]}),
        "rng": "restored" if own_rng is not None else "fresh",
        "rng_digest": state_digest(backend.capture_rng()),
        "optimizer_names": sorted(export.get("entries", {})),
        "adapter_names": sorted(names),
        # Run-wide resume assertions (Adam step, scheduler, LRs) at the new DP
        "path": shard_name(coord),
        "resume": resume_rank_state(actor, export),
    }



TRAIN_PARALLEL_CONFIG = f"{_MODULE}.train_parallel_config"


def train_parallel_config(actor: Any) -> dict[str, Any]:
    """The config the rank advertised to the rollout side (Megatron actor ``train_parallel_config``)."""
    return dict(getattr(actor, "train_parallel_config", None) or {})


# --------------------------------------------------------------------------
# GPU harness read-outs: no writes, no randomness consumed.
# --------------------------------------------------------------------------

# Determinism (= launcher --rl-deterministic-trainer, entry.DETERMINISM_ENV).
DETERMINISM_ENV = {
    "NCCL_ALGO": "Ring",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    "NVIDIA_TF32_OVERRIDE": "0",
}
# Recorded, not required: Megatron --deterministic-mode applies its own default.
DETERMINISM_INFO_ENV = ("NVTE_ALLOW_NONDETERMINISTIC_ALGO",)
STATE_SUMMARY = f"{_MODULE}.state_summary"
RANK_DETERMINISM = f"{_MODULE}.rank_determinism"


def rank_determinism(actor: Any) -> dict[str, Any]:
    """What this rank actually runs with (all must hold, else environment-blocked)."""
    env = {k: os.environ.get(k) for k in DETERMINISM_ENV}
    return {
        "info_env": {k: os.environ.get(k) for k in DETERMINISM_INFO_ENV},
        "coord": _backend(actor).coord(),
        "env": env,
        "env_ok": env == DETERMINISM_ENV,
        "deterministic_mode": bool(getattr(actor.args, "deterministic_mode", False)),
        "lora_dropout": getattr(actor.args, "lora_dropout", None),
    }


def state_summary(actor: Any) -> dict[str, Any]:
    """Digests of this rank's full trainer state for the bitwise arm comparison.

    ``tensors``: sha256 per adapter tensor and per optimizer entry/state key
    (diagnostics when the overall digest differs); ``moments_nonzero``: number
    of optimizer entries whose ``exp_avg`` has a non-zero element;
    ``bf16_master_mismatch``: adapter model copies that differ from their FP32
    master cast to the model dtype over the owned range.
    """
    with trainer_resident(actor):
        return _state_summary(actor)


def _state_summary(actor: Any) -> dict[str, Any]:
    import torch

    backend = _backend(actor)
    named = _adapters(actor, backend)
    with torch.no_grad():
        snap = _snapshot(actor, backend, named)
    rng = backend.capture_rng()
    tensors = {f"adapter/{n}": state_digest(t) for n, t in snap["adapter"].items()}
    entries = (snap["optimizer_named"] or {}).get("entries", {})
    moments_nonzero, mismatch = 0, []
    by_name = dict(named)
    for name, entry in sorted(entries.items()):
        tensors[f"optimizer/{name}"] = state_digest(entry)
        flat = entry.get("tensors") if "tensors" in entry else entry.get("state")
        exp_avg = (flat or {}).get("exp_avg")
        if exp_avg is not None and bool(torch.count_nonzero(exp_avg)):
            moments_nonzero += 1
        master = (flat or {}).get("param", entry.get("param"))
        model = by_name.get(name)
        if master is not None and model is not None and model.dtype != torch.float32:
            start, end = int(entry.get("start", 0)), int(entry.get("end", model.numel()))
            copy = model.detach().reshape(-1)[start:end].to("cpu")
            if not torch.equal(copy, master.reshape(-1).to(model.dtype).to("cpu")):
                mismatch.append(name)
    return {
        "coord": backend.coord(),
        "state_digest": state_digest(snap),
        "train_state_digest": train_state_digest(snap),
        "weight_version": (snap.get("miles_counters") or {}).get("weight_version"),
        "rng_digest": state_digest(rng),
        "scheduler_samples": int(actor.opt_param_scheduler.num_steps),
        "tensors": tensors,
        "optimizer_entries": len(entries),
        "moments_nonzero": moments_nonzero,
        "bf16_master_mismatch": mismatch,
    }
