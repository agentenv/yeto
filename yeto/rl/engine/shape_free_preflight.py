"""Fail-closed shape-free full-parameter DiLoCo preflight & flag parsing.

Engine-neutral and import-light (no torch, ray or miles): validates fleet
``layout_mode`` (``shape-bound`` default vs ``shape-free``), session
:class:`~yeto.rl.engine.shape_free_layout.Granularity` equality across islands,
and per-island parallel-shape compatibility before any GPU process starts:

1. ``TP | tp_units`` (island tensor parallel size divides ``tp_units``);
2. ``EP | expert_classes`` and ``expert_classes | num_experts`` (when
   ``num_experts`` is declared);
3. ``PP > 1 -> split_layers=True`` (pipeline-parallel islands require layer
   splitting so no placement class spans two stages);
4. ``ETP == 1`` (expert tensor parallelism must be 1);
5. Cross-island ``Granularity`` and ``layout_mode`` equality.

When ``layout_mode`` is omitted or ``shape-bound`` (and no island opts into
``shape-free``), :func:`validate_fleet_shape_free` returns a clean pass with no
extra summary lines so existing ``shape-bound`` fleets have zero drift.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from yeto.rl.engine.shape_free_layout import (
    LAYOUT_MODES,
    LAYOUT_SHAPE_BOUND,
    LAYOUT_SHAPE_FREE,
    Granularity,
)

GRANULARITY_KEYS = frozenset({"tp_units", "expert_classes", "dense_groups", "split_layers"})
_GPU_CLUSTER_RE = re.compile(r"(?:^|:)(?P<nodes>\d+)x(?P<gpus>\d+)x", re.IGNORECASE)
_SINGLE_GPU_RE = re.compile(r"(?:^|:)(?P<gpus>\d+)x[a-zA-Z]", re.IGNORECASE)


class ShapeFreePreflightError(ValueError):
    """Fail-closed error raised when shape-free fleet preflight fails."""

    def __init__(self, problems: Sequence[str]) -> None:
        cleaned = tuple(str(p) for p in problems if str(p))
        if not cleaned:
            cleaned = ("shape-free preflight failed",)
        self.problems = cleaned
        super().__init__("; ".join(cleaned))


@dataclass(frozen=True)
class IslandShapeSpec:
    """One training island's parallel shape & optional per-island layout/granularity."""

    name: str
    tp: int = 1
    pp: int = 1
    ep: int = 1
    cp: int = 1
    etp: int = 1
    dp: int | None = None
    world_size: int | None = None
    num_experts: int | None = None
    granularity: Granularity | None = None
    layout_mode: str | None = None

    def describe_shape(self) -> str:
        parts = [f"TP={self.tp}", f"PP={self.pp}", f"EP={self.ep}", f"CP={self.cp}", f"ETP={self.etp}"]
        if self.dp is not None:
            parts.append(f"DP={self.dp}")
        elif self.world_size is not None and self.tp > 0 and self.pp > 0 and self.cp > 0:
            denom = self.tp * self.pp * self.cp
            if self.world_size % denom == 0:
                parts.append(f"DP={self.world_size // denom}")
        if self.world_size is not None:
            parts.append(f"world={self.world_size}")
        return ", ".join(parts)


@dataclass(frozen=True)
class ShapeFreePreflightReport:
    """Structured result of :func:`validate_fleet_shape_free`."""

    layout_mode: str
    granularity: Granularity | None
    islands: tuple[IslandShapeSpec, ...]
    problems: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.problems

    def summary_lines(self) -> list[str]:
        """Dry-run summary lines (empty for default ``shape-bound`` for zero drift)."""

        if self.layout_mode != LAYOUT_SHAPE_FREE or self.granularity is None:
            return []
        g = self.granularity
        lines = [
            "fleet: layout_mode=shape-free "
            f"(tp_units={g.tp_units}, expert_classes={g.expert_classes}, "
            f"dense_groups={g.dense_groups}, split_layers={str(g.split_layers).lower()})"
        ]
        for idx, island in enumerate(self.islands):
            lines.append(f"fleet: island {idx} ({island.name}) shape: {island.describe_shape()}")
        return lines

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "layout_mode": self.layout_mode,
            "granularity": None if self.granularity is None else granularity_to_dict(self.granularity),
            "islands": [
                {
                    "name": i.name,
                    "tp": i.tp,
                    "pp": i.pp,
                    "ep": i.ep,
                    "cp": i.cp,
                    "etp": i.etp,
                    "dp": i.dp,
                    "world_size": i.world_size,
                    "num_experts": i.num_experts,
                }
                for i in self.islands
            ],
            "problems": list(self.problems),
        }


def granularity_to_dict(granularity: Granularity) -> dict[str, Any]:
    return {
        "tp_units": granularity.tp_units,
        "expert_classes": granularity.expert_classes,
        "dense_groups": granularity.dense_groups,
        "split_layers": granularity.split_layers,
    }


def _parse_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
    raise ValueError(f"shape_free_granularity.{field_name} must be a boolean, got {value!r}")


def _parse_pos_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"shape_free_granularity.{field_name} must be a positive integer, got {value!r}")
    if isinstance(value, int):
        if value < 1:
            raise ValueError(f"shape_free_granularity.{field_name} must be >= 1, got {value!r}")
        return value
    if isinstance(value, str) and value.strip().isdigit() and int(value.strip()) >= 1:
        return int(value.strip())
    raise ValueError(f"shape_free_granularity.{field_name} must be a positive integer, got {value!r}")


def parse_shape_free_granularity(
    raw: Granularity | Mapping[str, Any] | str | None,
) -> Granularity:
    """Parse ``Granularity`` from a dataclass, dict, JSON object, or ``k=v,k=v`` string."""

    if raw is None:
        return Granularity()
    if isinstance(raw, Granularity):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise ValueError("shape_free_granularity string must not be empty")
        if text.startswith("{"):
            try:
                parsed = json.loads(text)
            except ValueError as exc:
                raise ValueError(f"invalid JSON for shape_free_granularity: {exc}") from None
            if not isinstance(parsed, dict):
                raise ValueError(f"shape_free_granularity JSON must be an object, got {type(parsed).__name__}")
            mapping: Mapping[str, Any] = parsed
        else:
            kv: dict[str, Any] = {}
            for item in text.split(","):
                piece = item.strip()
                if not piece:
                    continue
                if "=" not in piece:
                    raise ValueError(
                        f"invalid shape_free_granularity item {piece!r}; expected JSON or key=value pairs"
                    )
                k, v = piece.split("=", 1)
                k = k.strip()
                if k in kv:
                    raise ValueError(f"duplicate shape_free_granularity key {k!r}")
                kv[k] = v.strip()
            mapping = kv
    elif isinstance(raw, Mapping):
        mapping = raw
    else:
        raise ValueError(
            f"shape_free_granularity must be a mapping, JSON/kv string, or Granularity, got {raw!r}"
        )

    unknown = sorted(set(mapping) - GRANULARITY_KEYS)
    if unknown:
        raise ValueError(
            f"unknown shape_free_granularity keys {unknown} (allowed: {sorted(GRANULARITY_KEYS)})"
        )
    return Granularity(
        tp_units=_parse_pos_int(mapping["tp_units"], "tp_units") if "tp_units" in mapping else 1,
        expert_classes=(
            _parse_pos_int(mapping["expert_classes"], "expert_classes")
            if "expert_classes" in mapping
            else 8
        ),
        dense_groups=(
            _parse_pos_int(mapping["dense_groups"], "dense_groups")
            if "dense_groups" in mapping
            else 8
        ),
        split_layers=(
            _parse_bool(mapping["split_layers"], "split_layers")
            if "split_layers" in mapping
            else False
        ),
    )


def resolve_layout_flags(args: Any) -> tuple[str, Granularity | None]:
    """Resolve ``(layout_mode, granularity)`` from canonical CLI/island ``args``.

    Reads the single canonical flag set (``--rl-sync-layout`` and
    ``--rl-sync-shape-free-{tp-units,expert-classes,dense-groups,split-layers}``)
    consumed by ``rl_island_task._rl_layout_flags`` and
    ``island_entry.shape_free_granularity``. Defaults strictly to
    ``("shape-bound", None)`` and fails closed if non-default granularity flags
    are supplied under ``shape-bound``.
    """

    mode_raw = getattr(args, "rl_sync_layout", None)
    mode = LAYOUT_SHAPE_BOUND if mode_raw is None else str(mode_raw)
    if mode not in LAYOUT_MODES:
        raise ValueError(f"--rl-sync-layout must be one of {LAYOUT_MODES}, got {mode_raw!r}")

    tp_units = _parse_pos_int(getattr(args, "rl_sync_shape_free_tp_units", 1), "tp_units")
    expert_classes = _parse_pos_int(
        getattr(args, "rl_sync_shape_free_expert_classes", 8), "expert_classes"
    )
    dense_groups = _parse_pos_int(getattr(args, "rl_sync_shape_free_dense_groups", 8), "dense_groups")
    split_layers = bool(getattr(args, "rl_sync_shape_free_split_layers", False))

    if mode == LAYOUT_SHAPE_BOUND:
        non_default = []
        if tp_units != 1:
            non_default.append(f"--rl-sync-shape-free-tp-units={tp_units}")
        if expert_classes != 8:
            non_default.append(f"--rl-sync-shape-free-expert-classes={expert_classes}")
        if dense_groups != 8:
            non_default.append(f"--rl-sync-shape-free-dense-groups={dense_groups}")
        if split_layers:
            non_default.append("--rl-sync-shape-free-split-layers")
        if non_default:
            raise ValueError(
                f"shape-free granularity flag(s) {', '.join(non_default)} require "
                "--rl-sync-layout shape-free"
            )
        return LAYOUT_SHAPE_BOUND, None

    return LAYOUT_SHAPE_FREE, Granularity(
        tp_units=tp_units,
        expert_classes=expert_classes,
        dense_groups=dense_groups,
        split_layers=split_layers,
    )


def shape_free_argv_flags(layout_mode: str, granularity: Granularity | None) -> list[str]:
    """Canonical trainer argv flags for ``layout_mode`` and ``granularity``.

    Emits only the canonical ``--rl-sync-layout`` and
    ``--rl-sync-shape-free-*`` flags forwarded by ``rl_island_task._rl_layout_flags``
    and read by ``island_entry.shape_free_granularity``. Returns ``[]`` for
    ``shape-bound`` so existing configs emit zero extra flags.
    """

    if layout_mode not in LAYOUT_MODES:
        raise ValueError(f"layout_mode must be one of {LAYOUT_MODES}, got {layout_mode!r}")
    if layout_mode == LAYOUT_SHAPE_BOUND:
        if granularity is not None:
            raise ValueError("shape_free_granularity requires layout_mode='shape-free'")
        return []
    g = granularity or Granularity()
    flags = [
        "--rl-sync-layout",
        LAYOUT_SHAPE_FREE,
        "--rl-sync-shape-free-tp-units",
        str(g.tp_units),
        "--rl-sync-shape-free-expert-classes",
        str(g.expert_classes),
        "--rl-sync-shape-free-dense-groups",
        str(g.dense_groups),
    ]
    if g.split_layers:
        flags.append("--rl-sync-shape-free-split-layers")
    return flags


def verify_cross_island_granularity(
    island_granularities: Mapping[str, Granularity | None],
    *,
    expected: Granularity | None = None,
) -> list[str]:
    """Verify every island declares the exact same :class:`Granularity`."""

    problems: list[str] = []
    ref_name: str | None = "fleet" if expected is not None else None
    ref_gran: Granularity | None = expected
    for name, gran in island_granularities.items():
        if gran is None:
            continue
        if ref_gran is None:
            ref_name, ref_gran = name, gran
            continue
        if gran != ref_gran:
            diffs = []
            for key in ("tp_units", "expert_classes", "dense_groups", "split_layers"):
                a, b = getattr(ref_gran, key), getattr(gran, key)
                if a != b:
                    diffs.append(f"{key}: {ref_name}={a!r} vs {name}={b!r}")
            problems.append(
                f"shape-free granularity mismatch between {ref_name} and island {name!r} "
                f"({', '.join(diffs)})"
            )
    return problems


def validate_island_shape(
    island: IslandShapeSpec,
    granularity: Granularity,
    *,
    num_experts: int | None = None,
) -> list[str]:
    """Fail-closed compatibility check for one training island against ``granularity``."""

    problems: list[str] = []
    where = f"island {island.name!r} ({island.describe_shape()})"

    for field_name in ("tp", "pp", "ep", "cp", "etp"):
        val = getattr(island, field_name)
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            problems.append(f"{where}: {field_name.upper()} must be a positive integer, got {val!r}")
    if problems:
        return problems

    if island.etp != 1:
        problems.append(
            f"{where}: expert tensor parallelism ETP={island.etp} is unsupported; "
            "shape-free layout requires ETP == 1"
        )
    if granularity.tp_units % island.tp != 0:
        problems.append(
            f"{where}: TP={island.tp} does not divide shape_free_granularity.tp_units="
            f"{granularity.tp_units} (require TP | tp_units)"
        )
    if granularity.expert_classes % island.ep != 0:
        problems.append(
            f"{where}: EP={island.ep} does not divide shape_free_granularity.expert_classes="
            f"{granularity.expert_classes} (require EP | expert_classes)"
        )

    eff_experts = island.num_experts if island.num_experts is not None else num_experts
    if eff_experts is not None:
        if isinstance(eff_experts, bool) or not isinstance(eff_experts, int) or eff_experts < 0:
            problems.append(f"{where}: num_experts must be a non-negative integer, got {eff_experts!r}")
        elif eff_experts > 0:
            if eff_experts % granularity.expert_classes != 0:
                problems.append(
                    f"{where}: shape_free_granularity.expert_classes={granularity.expert_classes} "
                    f"does not divide num_experts={eff_experts} "
                    "(require EP | expert_classes | num_experts)"
                )
            if eff_experts % island.ep != 0:
                problems.append(
                    f"{where}: EP={island.ep} does not divide num_experts={eff_experts}"
                )

    if island.pp > 1 and not granularity.split_layers:
        problems.append(
            f"{where}: PP={island.pp} > 1 requires shape_free_granularity.split_layers=true "
            "(no placement class may span two pipeline stages)"
        )

    if island.world_size is not None:
        if isinstance(island.world_size, bool) or not isinstance(island.world_size, int) or island.world_size < 1:
            problems.append(f"{where}: world_size must be a positive integer, got {island.world_size!r}")
        else:
            model_parallel = island.tp * island.pp * island.cp
            if island.world_size % model_parallel != 0:
                problems.append(
                    f"{where}: world_size={island.world_size} is not divisible by "
                    f"TP*PP*CP={model_parallel}"
                )
            else:
                per_stage = island.world_size // island.pp
                if island.ep > 1 and per_stage % island.ep != 0:
                    problems.append(
                        f"{where}: ranks per pipeline stage ({per_stage}) is not divisible by "
                        f"EP={island.ep}"
                    )
                dp = per_stage // (island.tp * island.cp)
                if island.dp is not None and island.dp != dp:
                    problems.append(
                        f"{where}: declared DP={island.dp} disagrees with "
                        f"world_size/(TP*PP*CP)={dp}"
                    )
                if not granularity.split_layers and eff_experts == 0 and dp > granularity.dense_groups:
                    problems.append(
                        f"{where}: DP={dp} exceeds dense_groups={granularity.dense_groups} "
                        "without MoE experts or split_layers (some ranks would own no class)"
                    )

    return problems


# ------------------------------------------------------------------ config / argv extraction


def _argv_values(argv: Sequence[str], flag: str) -> list[str]:
    out: list[str] = []
    items = [str(a) for a in argv]
    for idx, token in enumerate(items):
        if token == flag and idx + 1 < len(items):
            out.append(items[idx + 1])
        elif token.startswith(flag + "="):
            out.append(token.split("=", 1)[1])
    return out


def _argv_last(argv: Sequence[str], *flags: str) -> str | None:
    found: str | None = None
    items = [str(a) for a in argv]
    flag_set = set(flags)
    for idx, token in enumerate(items):
        if token in flag_set and idx + 1 < len(items):
            found = items[idx + 1]
        else:
            for fl in flag_set:
                if token.startswith(fl + "="):
                    found = token.split("=", 1)[1]
    return found


def _has_switch(argv: Sequence[str], flag: str) -> bool:
    return any(str(a) == flag for a in argv)


def _infer_world_size_from_gpu(gpu: Any) -> int | None:
    if not isinstance(gpu, str) or not gpu.strip():
        return None
    text = gpu.strip().split("@", 1)[0]
    m = _GPU_CLUSTER_RE.search(text)
    if m:
        return int(m.group("nodes")) * int(m.group("gpus"))
    m2 = _SINGLE_GPU_RE.search(text)
    if m2:
        return int(m2.group("gpus"))
    return None


def _parse_island_placement_overrides(trainer_argv: Sequence[str]) -> dict[int, dict[str, int]]:
    """Parse ``--rl-island-placement <idx>:key=val,...`` parallel-shape overrides."""

    out: dict[int, dict[str, int]] = {}
    key_map = {
        "tensor-parallel": "tp",
        "tp": "tp",
        "pipeline-parallel": "pp",
        "pp": "pp",
        "expert-parallel": "ep",
        "ep": "ep",
        "context-parallel": "cp",
        "cp": "cp",
        "expert-tensor-parallel": "etp",
        "etp": "etp",
    }
    for entry in _argv_values(trainer_argv, "--rl-island-placement"):
        idx_str, sep, rest = entry.partition(":")
        if not sep or not idx_str.strip().isdigit():
            continue
        target = out.setdefault(int(idx_str.strip()), {})
        for part in rest.split(","):
            if "=" not in part:
                continue
            k, v = part.split("=", 1)
            mapped = key_map.get(k.strip())
            if mapped and v.strip().isdigit():
                target[mapped] = int(v.strip())
    return out


def _int_from_mapping(mapping: Mapping[str, Any], *keys: str) -> int | None:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            val = mapping[key]
            if isinstance(val, bool):
                raise ValueError(f"{key} must be an integer, got {val!r}")
            return int(val)
    return None


def _extract_granularity_from_argv(argv: Sequence[str]) -> Granularity | None:
    tp_u = _argv_last(argv, "--rl-sync-shape-free-tp-units")
    ex_c = _argv_last(argv, "--rl-sync-shape-free-expert-classes")
    dg = _argv_last(argv, "--rl-sync-shape-free-dense-groups")
    sl = _has_switch(argv, "--rl-sync-shape-free-split-layers")
    if tp_u is None and ex_c is None and dg is None and not sl:
        return None
    data: dict[str, Any] = {}
    if tp_u is not None:
        data["tp_units"] = tp_u
    if ex_c is not None:
        data["expert_classes"] = ex_c
    if dg is not None:
        data["dense_groups"] = dg
    if sl:
        data["split_layers"] = True
    return parse_shape_free_granularity(data)


def _extract_layout_mode_from_argv(argv: Sequence[str]) -> str | None:
    return _argv_last(argv, "--rl-sync-layout")


def _extract_island_spec(
    idx: int,
    raw: IslandShapeSpec | Mapping[str, Any],
    *,
    base_argv: Sequence[str],
    placement_overrides: Mapping[int, Mapping[str, int]],
    default_num_experts: int | None,
) -> IslandShapeSpec:
    if isinstance(raw, IslandShapeSpec):
        return raw
    if not isinstance(raw, Mapping):
        raise ValueError(f"islands[{idx}] must be an IslandShapeSpec or mapping, got {raw!r}")

    name = str(raw.get("name") or f"island-{idx}")
    trainer = raw.get("trainer") if isinstance(raw.get("trainer"), Mapping) else {}
    parallel = (
        trainer.get("parallel")
        if isinstance(trainer.get("parallel"), Mapping)
        else raw.get("parallel")
        if isinstance(raw.get("parallel"), Mapping)
        else raw.get("shape")
        if isinstance(raw.get("shape"), Mapping)
        else {}
    )
    island_argv = [str(a) for a in (trainer.get("argv") or raw.get("argv") or ())]
    combined_argv = [*base_argv, *island_argv]
    override = placement_overrides.get(idx, {})

    def pick_dim(
        short: str,
        long_keys: tuple[str, ...],
        argv_flags: tuple[str, ...],
        default: int = 1,
    ) -> int:
        for src in (parallel, trainer, raw):
            v = _int_from_mapping(src, short, *long_keys)
            if v is not None:
                return v
        if short in override:
            return int(override[short])
        av = _argv_last(island_argv, *argv_flags)
        if av is not None:
            return int(av)
        av_base = _argv_last(base_argv, *argv_flags)
        if av_base is not None:
            return int(av_base)
        return default

    tp = pick_dim("tp", ("tensor_parallel", "tensor_model_parallel_size"),
                  ("--tensor-parallel", "--tensor-model-parallel-size"), 1)
    pp = pick_dim("pp", ("pipeline_parallel", "pipeline_model_parallel_size"),
                  ("--pipeline-parallel", "--pipeline-model-parallel-size"), 1)
    ep = pick_dim("ep", ("expert_parallel", "expert_model_parallel_size"),
                  ("--expert-parallel", "--expert-model-parallel-size"), 1)
    cp = pick_dim("cp", ("context_parallel", "context_parallel_size"),
                  ("--context-parallel", "--context-parallel-size"), 1)
    etp = pick_dim("etp", ("expert_tensor_parallel", "expert_tensor_parallel_size"),
                   ("--expert-tensor-parallel", "--expert-tensor-parallel-size"), 1)

    dp: int | None = None
    for src in (parallel, trainer, raw):
        dp = _int_from_mapping(src, "dp", "data_parallel")
        if dp is not None:
            break

    world_size: int | None = None
    for src in (parallel, trainer, raw):
        world_size = _int_from_mapping(src, "world_size", "num_gpus")
        if world_size is not None:
            break
        if "nodes" in src and "gpus_per_node" in src:
            world_size = int(src["nodes"]) * int(src["gpus_per_node"])
            break
    if world_size is None:
        world_size = _infer_world_size_from_gpu(trainer.get("gpu") or raw.get("gpu"))

    n_experts: int | None = None
    for src in (parallel, trainer, raw):
        n_experts = _int_from_mapping(src, "num_experts")
        if n_experts is not None:
            break
    if n_experts is None:
        av_exp = _argv_last(combined_argv, "--num-experts")
        if av_exp is not None and av_exp.isdigit():
            n_experts = int(av_exp)
    if n_experts is None:
        n_experts = default_num_experts

    raw_gran = (
        raw.get("shape_free_granularity")
        if "shape_free_granularity" in raw
        else trainer.get("shape_free_granularity")
        if "shape_free_granularity" in trainer
        else None
    )
    island_gran = (
        parse_shape_free_granularity(raw_gran)
        if raw_gran is not None
        else _extract_granularity_from_argv(island_argv)
    )
    island_mode = (
        raw.get("layout_mode")
        if "layout_mode" in raw
        else trainer.get("layout_mode")
        if "layout_mode" in trainer
        else _extract_layout_mode_from_argv(island_argv)
    )
    if island_mode is not None:
        island_mode = str(island_mode)

    return IslandShapeSpec(
        name=name,
        tp=tp,
        pp=pp,
        ep=ep,
        cp=cp,
        etp=etp,
        dp=dp,
        world_size=world_size,
        num_experts=n_experts,
        granularity=island_gran,
        layout_mode=island_mode,
    )


def validate_fleet_shape_free(
    fleet_or_cfg: Mapping[str, Any] | None = None,
    islands: Sequence[IslandShapeSpec | Mapping[str, Any]] | None = None,
    *,
    layout_mode: str | None = None,
    granularity: Granularity | Mapping[str, Any] | str | None = None,
    num_experts: int | None = None,
    trainer_argv: Sequence[str] | None = None,
    raise_on_error: bool = True,
) -> ShapeFreePreflightReport:
    """Validate a fleet's shape-free full-parameter DiLoCo configuration (fail-closed).

    Accepts either:
    * a full ``run.json`` config dict (with ``fleet`` and ``islands`` keys), OR
    * a ``fleet`` section dict plus ``islands``, OR
    * explicit ``islands=[IslandShapeSpec(...), ...]`` + ``layout_mode`` + ``granularity``.

    When ``layout_mode`` resolves to ``shape-bound`` (the default) and no
    ``shape_free_granularity`` or island ``shape-free`` opt-in is present,
    returns an OK report with empty ``summary_lines()`` (zero drift).

    When ``raise_on_error=True`` (default), raises :class:`ShapeFreePreflightError`
    (a ``ValueError`` subclass) listing every violated constraint and offending
    island name.
    """

    problems: list[str] = []

    fleet_section: Mapping[str, Any] = {}
    raw_islands: Sequence[IslandShapeSpec | Mapping[str, Any]] = ()
    if isinstance(fleet_or_cfg, Mapping):
        if "fleet" in fleet_or_cfg or "islands" in fleet_or_cfg:
            fleet_section = (
                fleet_or_cfg.get("fleet") if isinstance(fleet_or_cfg.get("fleet"), Mapping) else {}
            )
            raw_islands = fleet_or_cfg.get("islands") or () if islands is None else islands
        else:
            fleet_section = fleet_or_cfg
            raw_islands = () if islands is None else islands
    elif islands is not None:
        raw_islands = islands

    base_argv = [
        str(a)
        for a in (
            trainer_argv
            if trainer_argv is not None
            else (fleet_section.get("trainer_argv") or ())
        )
    ]

    # Resolve fleet layout_mode
    cfg_mode = layout_mode if layout_mode is not None else fleet_section.get("layout_mode")
    argv_mode: str | None = None
    try:
        argv_mode = _extract_layout_mode_from_argv(base_argv)
    except ValueError as exc:
        problems.append(f"fleet.trainer_argv: {exc}")

    if cfg_mode is not None and argv_mode is not None and str(cfg_mode) != str(argv_mode):
        problems.append(
            f"fleet.layout_mode={cfg_mode!r} conflicts with fleet.trainer_argv layout flag "
            f"{argv_mode!r}"
        )
    eff_mode = str(cfg_mode if cfg_mode is not None else (argv_mode or LAYOUT_SHAPE_BOUND))
    if eff_mode not in LAYOUT_MODES:
        problems.append(f"fleet.layout_mode must be one of {list(LAYOUT_MODES)}, got {eff_mode!r}")

    # Resolve fleet granularity
    raw_cfg_gran = (
        granularity
        if granularity is not None
        else fleet_section.get("shape_free_granularity")
    )
    parsed_cfg_gran: Granularity | None = None
    if raw_cfg_gran is not None:
        try:
            parsed_cfg_gran = parse_shape_free_granularity(raw_cfg_gran)
        except ValueError as exc:
            problems.append(f"fleet.shape_free_granularity: {exc}")

    parsed_argv_gran: Granularity | None = None
    try:
        parsed_argv_gran = _extract_granularity_from_argv(base_argv)
    except ValueError as exc:
        problems.append(f"fleet.trainer_argv: {exc}")

    if (
        parsed_cfg_gran is not None
        and parsed_argv_gran is not None
        and parsed_cfg_gran != parsed_argv_gran
    ):
        problems.append(
            f"fleet.shape_free_granularity ({granularity_to_dict(parsed_cfg_gran)}) conflicts "
            f"with fleet.trainer_argv granularity ({granularity_to_dict(parsed_argv_gran)})"
        )

    eff_num_experts = num_experts
    if eff_num_experts is None and "num_experts" in fleet_section and fleet_section["num_experts"] is not None:
        eff_num_experts = int(fleet_section["num_experts"])

    placement_overrides = _parse_island_placement_overrides(base_argv)
    island_specs: list[IslandShapeSpec] = []
    for idx, item in enumerate(raw_islands):
        try:
            island_specs.append(
                _extract_island_spec(
                    idx,
                    item,
                    base_argv=base_argv,
                    placement_overrides=placement_overrides,
                    default_num_experts=eff_num_experts,
                )
            )
        except ValueError as exc:
            problems.append(str(exc))

    # Validate cross-island layout_mode consistency
    for spec in island_specs:
        if spec.layout_mode is not None:
            if spec.layout_mode not in LAYOUT_MODES:
                problems.append(
                    f"island {spec.name!r}: invalid layout_mode {spec.layout_mode!r} "
                    f"(expected one of {list(LAYOUT_MODES)})"
                )
            elif spec.layout_mode != eff_mode:
                problems.append(
                    f"layout_mode mismatch: fleet uses {eff_mode!r} but island {spec.name!r} "
                    f"declares {spec.layout_mode!r}"
                )

    if eff_mode == LAYOUT_SHAPE_BOUND:
        if raw_cfg_gran is not None or parsed_argv_gran is not None:
            problems.append(
                "shape_free_granularity is configured while layout_mode is 'shape-bound'; "
                "set layout_mode='shape-free' or remove shape_free_granularity"
            )
        for spec in island_specs:
            if spec.granularity is not None:
                problems.append(
                    f"island {spec.name!r}: declares shape_free_granularity while fleet "
                    "layout_mode is 'shape-bound'"
                )
        report = ShapeFreePreflightReport(
            layout_mode=LAYOUT_SHAPE_BOUND,
            granularity=None,
            islands=tuple(island_specs),
            problems=tuple(problems),
        )
        if problems and raise_on_error:
            raise ShapeFreePreflightError(problems)
        return report

    # shape-free mode
    eff_gran: Granularity | None = (
        parsed_cfg_gran
        if parsed_cfg_gran is not None
        else parsed_argv_gran
        if parsed_argv_gran is not None
        else next((s.granularity for s in island_specs if s.granularity is not None), None)
        or Granularity()
    )

    # Cross-island granularity equality check
    island_grans = {spec.name: spec.granularity for spec in island_specs if spec.granularity is not None}
    expected_gran = parsed_cfg_gran if parsed_cfg_gran is not None else parsed_argv_gran
    problems.extend(verify_cross_island_granularity(island_grans, expected=expected_gran))

    # Per-island shape compatibility checks
    if eff_gran is not None:
        for spec in island_specs:
            problems.extend(
                validate_island_shape(spec, eff_gran, num_experts=eff_num_experts)
            )

    report = ShapeFreePreflightReport(
        layout_mode=eff_mode,
        granularity=eff_gran,
        islands=tuple(island_specs),
        problems=tuple(problems),
    )
    if problems and raise_on_error:
        raise ShapeFreePreflightError(problems)
    return report
