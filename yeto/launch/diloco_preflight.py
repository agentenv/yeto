"""Launch checks of full-parameter synced (decoupled DiLoCo) trainer islands.

A trainer island behind the full-parameter sync (``--tuning full`` with
``--rl-sync-preset full-parameter``, not ``--rl-single-island-no-sync``) holds
more than a buffer trainer: FP32 anchors of every fragment and the in-flight
broadcasts on its hosts, and a syncer whose head keeps params + momentum of every
trainable parameter. These checks run in the dry run, before anything is
ordered, so a layout or memory problem is not found only after the islands load:

* ``--fragments`` of a Kimi-K3.1 island (:func:`check_k31_fragments`, called by
  ``fragment_preflight.check_fragment_layout``): the layout is planned offline
  from the selection and the parallel shape
  (``adapters.miles.models.kimi_k31.layout``); a mismatch is refused with the count
  the islands build.
* optimizer offload over replicated masters (:func:`check_offload_masters`): the
  same rule the island's Miles config applies
  (``run_config_rules.full_parameter_offload_replica_gap``).
* the syncer's host memory (:func:`syncer_memory`): 8 B x trainable parameters
  (params + momentum) split over ``--syncer-shards`` processes that share one
  syncer host (``--syncer-memory``), plus each shard's in-flight rounds; refused
  under ``--preflight-memory error`` when above the host's line.

The islands' host memory (anchors, in-flight broadcasts, optimizer offload, per
node) is part of ``k31_checks.host_estimate`` and the ``ssh:`` host-memory
preflight (``launch_preflight.host_memory_preflight``). A buffer trainer is never
checked here.
"""

from __future__ import annotations

import math
import sys
from typing import Any

SYNCER_STATE_BYTES = 8  # f32 params + f32 outer momentum per trainable parameter (syncer head_memory.rs)


def synced(args) -> bool:
    from .k31_checks import synced_full_parameter_island

    return synced_full_parameter_island(args)


def _k31_selection(args) -> dict[str, Any] | None:
    from .k31_checks import _launch_selection

    return _launch_selection(args)


def _trainer_world(args, per_island, specs) -> list[int]:
    """Trainer cards of every trainer island of the launch (fixed partitions: the trainer's share)."""
    from ..rl.engine.sample_roles import SAMPLER, island_roles
    from .topology import rl_trainer_shape

    roles = island_roles(args, len(specs))
    worlds = []
    for iargs, spec in [(iargs, spec) for m, (iargs, spec) in enumerate(zip(per_island, specs))
                        if roles.get(m) != SAMPLER]:
        try:
            nodes, gpus = rl_trainer_shape(iargs, spec)
        except ValueError:
            continue
        worlds.append(int(nodes) * int(gpus))
    return worlds


def _dims(args) -> tuple[int, int, int, int]:
    return tuple(max(1, int(getattr(args, name, 1) or 1))  # type: ignore[return-value]
                 for name in ("tensor_parallel", "pipeline_parallel", "context_parallel", "expert_parallel"))


# --- 9.4: --fragments of a Kimi-K3.1 island ---------------------------------------------------------------

def _expert_shapes(args) -> tuple[int, int]:
    """(moe_ffn, latent) of the experts: the local config.json's when it has them (a cut-down
    checkpoint), else Kimi-K3.1-Pro's."""
    from ..rl.engine import backends
    from .k31_checks import _model_config, _text_config

    k31 = backends.module("kimi_k31_model", "miles")

    cfg = _model_config(getattr(args, "model", ""))
    text = _text_config(cfg) if cfg else {}
    ffn = text.get("moe_intermediate_size") or k31.MOE_FFN_HIDDEN_SIZE
    latent = text.get("routed_expert_hidden_size") or text.get("moe_latent_size") or k31.MOE_LATENT_SIZE
    return int(ffn), int(latent)


def k31_fragment_plan(args, *, world: int) -> dict[str, Any] | None:
    """The fragment layout a Kimi-K3.1 island of ``world`` trainer cards builds for this launch's
    ``--fragments`` (``kimi_k31.layout.plan_fragments``), else None (not a synced K3.1 full
    form, an invalid selection, a shape-free layout)."""
    if not synced(args) or getattr(args, "rl_sync_layout", "shape-bound") != "shape-bound":
        return None
    summary = _k31_selection(args)
    if summary is None:
        return None
    import os

    from ..rl.engine import backends
    from .k31_checks import _env_settings, _split_flags, pipeline_split

    k31_layout = backends.module("kimi_k31_layout", "miles")
    selection = backends.module("expert_selection", "miles").ExpertSelection.load_file(os.path.expanduser(str(args.rl_expert_selection)))
    tp, pp, cp, ep = _dims(args)
    if world % (tp * pp * cp):
        return None  # the shape checks refuse it with their own message
    dp = world // (tp * pp * cp)
    layers = sorted(int(layer) for layer in selection.trainable)
    num_layers = max(layers) + 1
    first, last = _split_flags(_env_settings(args).get("YETO_MILES_TRAIN_EXTRA_ARGV", ""))
    split = pipeline_split(num_layers, pp, first, last)
    exact = first is not None or last is not None or num_layers % pp == 0
    ffn, latent = _expert_shapes(args)
    fragments = int(getattr(args, "fragments", 1) or 1)
    max_bytes = int(getattr(args, "rl_sync_fragment_max_bytes", 2 << 30))
    merge = getattr(args, "rl_sync_matrix_merge", "avg")
    try:
        plan = k31_layout.plan_fragments(
            moe_layers=layers, num_experts=selection.num_experts, num_trainable=selection.num_trainable,
            tp=tp, pp=pp, ep=ep, cp=cp, dp=dp, split=split, fragments=fragments, max_fragment_bytes=max_bytes,
            matrix_merge=merge, exact=exact, expert_shape=(ffn, latent))
    except (k31_layout.KimiK31LayoutError, RuntimeError) as error:
        return {"error": str(error), "world": world}
    return {"fragments": plan.fragments, "minimum_fragments": plan.minimum, "requested": fragments,
            "ranks": plan.ranks, "trainable_params": plan.trainable_numel, "exact": plan.exact,
            "shape": f"TP{tp} x PP{pp} x CP{cp} x EP{ep} x DP{dp}", "split": list(split),
            "max_fragment_bytes": max_bytes, "matrix_merge": merge, "world": world}


def check_k31_fragments(args, per_island, specs) -> dict[str, Any] | None:
    """Refuse (ValueError) a ``--fragments`` the Kimi-K3.1 trainer islands' layout does not have;
    a guessed stage split (PP not dividing the layers, no first/last stage flags) only warns."""
    plans = [plan for world in sorted(set(_trainer_world(args, per_island, specs)))
             if (plan := k31_fragment_plan(args, world=world)) is not None]
    for plan in plans:
        if "error" in plan:
            raise ValueError(f"Kimi-K3.1 full-parameter layout of a {plan['world']}-card trainer island cannot be "
                             f"built: {plan['error']}")
        if plan["fragments"] == plan["requested"]:
            continue
        detail = (f"the Kimi-K3.1 full-parameter layout of the trainer islands ({plan['shape']}, stages "
                  f"{'/'.join(map(str, plan['split']))} layers, {plan['trainable_params']:,} trainable expert "
                  f"parameters, FP32 fragments of at most {plan['max_fragment_bytes']} bytes "
                  f"(--rl-sync-fragment-max-bytes), matrix merge {plan['matrix_merge']}) has {plan['fragments']} "
                  f"fragments over {plan['ranks']} owner ranks (the fewest it accepts: {plan['minimum_fragments']})")
        if not plan["exact"]:
            print(f"[launcher] WARNING: --fragments {plan['requested']} may not match: by estimate {detail} "
                  "(Megatron's stage split is guessed: set --decoder-first/last-pipeline-num-layers in "
                  "YETO_MILES_TRAIN_EXTRA_ARGV); an island refuses a mismatched layout after it has built the model",
                  file=sys.stderr, flush=True)
            continue
        raise ValueError(f"--fragments {plan['requested']} does not match the layout the trainer islands build: "
                         f"{detail}; every island would refuse it after loading the model. "
                         f"Set --fragments {plan['fragments']}")
    return plans[0] if plans else None


# --- 9.3: optimizer offload over replicated masters --------------------------------------------------------

def check_offload_masters(args, per_island, specs) -> None:
    """Refuse (ValueError) a synced full-parameter launch whose optimizer offload would shard a
    replicated FP32 master (``run_config_rules.full_parameter_offload_replica_gap``): the island's
    Miles config refuses the same before the model loads; here it is refused before any order."""
    if not synced(args) or float(getattr(args, "rl_optimizer_offload_fraction", 0.0) or 0.0) <= 0:
        return
    if (getattr(args, "rl_backend", None) or "miles") != "miles":
        return
    from ..rl.engine import backends

    full_parameter_offload_replica_gap = backends.module("run_config_rules", "miles").full_parameter_offload_replica_gap

    tp, pp, cp, ep = _dims(args)
    k31 = getattr(args, "rl_model_recipe", None) == "kimi_k31"
    for world in sorted(set(_trainer_world(args, per_island, specs))):
        if world % (tp * pp * cp):
            continue
        gap = full_parameter_offload_replica_gap(
            data_parallel=world // (tp * pp * cp), context_parallel=cp, tensor_parallel=tp, expert_parallel=ep,
            dense_trainable=not k31, experts_trainable=True if k31 else None)
        if gap is not None:
            raise ValueError(f"a {world}-card synced trainer island: {gap}")


# --- 9.5: the syncer's host memory -------------------------------------------------------------------------

def syncer_memory(args, specs, *, num_learners: int, out=None) -> dict[str, Any] | None:
    """Host memory of the syncer of a synced Kimi-K3.1 launch (module doc), refused under
    ``--preflight-memory error`` (``warn``: a warning, ``off``: not checked) when above the
    syncer host's line; None for another launch (its trainable count is not known offline),
    a fleet island (the fleet's syncer runs elsewhere) or a launch without a syncer."""
    from ..launch_preflight import PreflightError, memory_config
    from ..rl.engine.sample_roles import FLEET_ROLE_ISLAND, fleet_role
    from .image_smoke import HOST_REFUSE_FRACTION, HOST_RESERVE_GIB, host_memory_verdict
    from .syncer import syncer_shard_count

    out = sys.stderr if out is None else out
    if not synced(args) or fleet_role(args) == FLEET_ROLE_ISLAND:
        return None
    summary = _k31_selection(args)
    if summary is None:
        return None
    from ..rl.engine import backends

    k31 = backends.module("kimi_k31_model", "miles")
    gib = 1024 ** 3
    shards = syncer_shard_count(args)
    ffn, latent = _expert_shapes(args)  # a cut-down checkpoint's own expert size, else K3.1-Pro's
    expert_params = 3 * ffn * latent if (ffn, latent) != (k31.MOE_FFN_HIDDEN_SIZE, k31.MOE_LATENT_SIZE) \
        else int(k31.EXPERT_PARAMETERS)
    params = int(summary["num_trainable"]) * int(summary["moe_layers"]) * expert_params
    resident = SYNCER_STATE_BYTES * params / gib
    pipeline = max(1, int(getattr(args, "rl_sync_fragment_pipeline", None) or 2))
    fragment = int(getattr(args, "rl_sync_fragment_max_bytes", None) or 2 << 30) / gib
    rounds = pipeline * (max(1, int(num_learners)) + 1) * fragment  # one shard's buffered rounds
    per_shard = resident / shards + rounds
    need = shards * per_shard
    have = float(getattr(args, "syncer_memory", 32) or 32)
    usable, verdict = host_memory_verdict(need, have)
    line = HOST_REFUSE_FRACTION * usable
    min_memory = math.ceil(need / HOST_REFUSE_FRACTION + HOST_RESERVE_GIB)
    room = line - rounds  # what one shard's resident state may take on a host of its own
    min_shards = math.ceil(resident / room) if room > 0 else None
    record = {"trainable_params": params, "shards": shards, "resident_gib": round(resident, 1),
              "resident_gib_per_shard": round(resident / shards, 1), "rounds_gib_per_shard": round(rounds, 1),
              "need_gib": round(need, 1), "syncer_memory_gb": have, "verdict": verdict or "ok",
              "min_syncer_memory_gb": min_memory,
              "basis": (f"{SYNCER_STATE_BYTES} B x {params:,} trainable parameters (params + momentum) over "
                        f"{shards} shard(s) on one syncer host, + {pipeline} in-flight round(s) x "
                        f"({num_learners} learner pushes + 1) x {fragment:g} GiB per shard")}
    mode, _margin = memory_config(args)
    if mode == "off" or verdict is None:
        return record
    what = (f"syncer host memory (Kimi-K3.1 synced islands): ~{need:,.0f} GiB = {shards} shard(s) x "
            f"({resident / shards:,.0f} GiB params + momentum, {SYNCER_STATE_BYTES} B x {params:,} trainable "
            f"parameters / {shards}, + {rounds:g} GiB in-flight rounds) on the syncer host's --syncer-memory "
            f"{have:g} GB ({usable:,.1f} usable)")
    if verdict == "warn":
        print(f"[preflight] WARNING: {what}: little headroom", file=out, flush=True)
        return record
    fix = (f"the shards share that host, so raise --syncer-memory to at least {min_memory} (or "
           "--syncer-instance-type with as much memory), or train fewer experts")
    if resident / shards > room and min_shards is not None:
        fix += (f"; one shard alone ({resident / shards:,.0f} GiB) is over a {have:g} GB host: shards on hosts of "
                f"this size would need --syncer-shards >= {min_shards}")
    text = (f"[preflight] STOP: {what}, over the {HOST_REFUSE_FRACTION:.0%} line {line:,.1f} GiB: the syncer "
            f"would run out of memory; {fix}")
    if mode == "error":
        raise PreflightError(text + "\n[preflight]   no cloud resource was created; switch: "
                             "--preflight-memory {error,warn,off}")
    print(text + "\n[preflight]   --preflight-memory warn: continuing anyway", file=out, flush=True)
    return record


__all__ = [
    "SYNCER_STATE_BYTES",
    "check_k31_fragments",
    "check_offload_masters",
    "k31_fragment_plan",
    "synced",
    "syncer_memory",
]
