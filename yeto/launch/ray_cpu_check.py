"""The Ray CPU slots a Miles island asks for, against the vCPUs of its ``ssh:`` nodes.

Ray leaves an actor whose CPU request it cannot place ``PENDING_CREATION`` with no error.
A one-card LoRA buffer trainer (``--rl-sample-role trainer --tuning lora`` on one GPU)
keeps the colocated form (``run_config``: GPU-verified, T-LSMP i): its rollout engine
shares the trainer GPU, so Miles starts the router as well. On a 4-vCPU g5.xlarge the
island Ray has 4 CPU slots and the island asks for 4.2: Miles' TrainerController stayed
``PENDING_CREATION`` and the driver waited in ``RayWorkerManager.launch`` until the
1800 s stall timeout (own-cluster rehearsal phase F, F2). The same node ran the
trainer-only form (``--tuning full``, 4.0 slots) to the end.

What a Miles island holds (Miles ``miles/ray/specs``, ``miles/ray/placement_group``):

* the placement group: one bundle ``{"GPU": 1, "CPU": 1}`` per island GPU (the trainer
  ranks, the engines of a colocated or fixed-partition island and the standby GPUs are
  laid out over it);
* outside it, on the island Ray: the TrainerController, the RolloutExecutor and the
  InferenceController (1 CPU each, :data:`CONTROLLER_CPUS`), plus the SGLang router
  (0.2, :data:`ROUTER_CPUS`) when the island starts engines (every form but the
  trainer-only one, Miles' debug train-only mode; image adopt's rollout-dump replay
  smoke is that mode whatever its placement).

The island's Ray is started with one CPU slot per vCPU of each node (a Miles island's
``ray start`` passes no ``--num-cpus``), so :func:`shortfall` compares the sum of the
nodes' ``nproc`` with :func:`need`. The sum is the weakest condition Ray needs (an
actor may go to any node with a free slot), so a FAIL here is a launch that cannot
start; one that passes may still wait (another workload holds slots), which the
island's own watch (``yeto.rl.adapters.miles.ray_pending``) reports at run time.

Only a Miles island is checked (a verl island starts its Ray with
``max(vCPUs, 32)`` slots and checks its own need, ``adapters/verl/ray_resources``);
a sampler or convertible island, whose form is decided elsewhere, is not checked.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

# miles/ray/specs/{train,rollout,inference}.py: num_cpus_per_worker=1 of each controller
CONTROLLER_CPUS = {"TrainerController": 1.0, "RolloutExecutor": 1.0, "InferenceController": 1.0}
# miles/ray/specs/inference.py RouterSpec: SchedulingSpec.single, num_cpus_per_worker 0.2
ROUTER_CPUS = 0.2
# miles/ray/placement_group.py: bundles [{"GPU": 1, "CPU": 1}] per GPU
PLACEMENT_CPUS_PER_GPU = 1.0

COLOCATED, TRAINER_ONLY, FIXED_PARTITION = "colocated", "trainer-only", "fixed-partition"
CHECK_NAME = "ray_cpus"
# images.TEST_REPLAY_ENV: image adopt's rollout-dump replay (yeto.rl.adapters.miles.config.TEST_DEBUG_ROLLOUT_ENV)
TEST_REPLAY_ENV = "YETO_TEST_MILES_LOAD_DEBUG_ROLLOUT_DATA"


@dataclass(frozen=True)
class RayCpuNeed:
    """What a Miles island asks the island Ray for (module doc)."""

    form: str
    gpus: int

    @property
    def engines(self) -> bool:
        return self.form != TRAINER_ONLY

    @property
    def total(self) -> float:
        return (self.gpus * PLACEMENT_CPUS_PER_GPU + sum(CONTROLLER_CPUS.values())
                + (ROUTER_CPUS if self.engines else 0.0))

    def breakdown(self) -> str:
        parts = [f"placement group {self.gpus} x {PLACEMENT_CPUS_PER_GPU:g}",
                 *(f"{name} {cpus:g}" for name, cpus in CONTROLLER_CPUS.items())]
        if self.engines:
            parts.append(f"router {ROUTER_CPUS:g}")
        return " + ".join(parts)


def island_form(args: Any, gpus: int | None = None) -> str | None:
    """The form of the Miles island a ``yeto launch`` namespace starts (the rule of
    ``yeto.rl.engine.run_config.resolve_rl_run_config``), None when it is not checked
    here: not a Miles RL launch, or a sampler / convertible island (module doc)."""
    if getattr(args, "training_mode", "rl") != "rl":
        return None
    from .rl_backend import _rl_backend_module

    if getattr(_rl_backend_module(args, "launch_flags"), "ISLAND_RAY_MIN_CPUS", None):
        return None  # verl: its own Ray CPU floor and check (rl_island_task.island_ray_min_cpus)
    if _replays_dumps(args):
        return TRAINER_ONLY  # image adopt's trainer smoke: Miles debug_train_only, no engine, no router
    role = str(getattr(args, "rl_sample_role", None) or "both")
    rollout = getattr(args, "rollout_num_gpus", None) or 0
    placement = str(getattr(args, "rl_placement", None) or "colocated")
    if role == "trainer":
        if getattr(args, "tuning", "lora") == "full":
            return TRAINER_ONLY
        # a LoRA buffer trainer: trainer-only on more than one GPU, colocated on one
        gpus = _island_gpus(args) if gpus is None else gpus
        return TRAINER_ONLY if (gpus or 1) > 1 and not rollout else COLOCATED
    if role != "both":
        return None
    if rollout or placement == "fixed-partition":
        return FIXED_PARTITION
    return COLOCATED


def _replays_dumps(args: Any) -> bool:
    """Whether the launch replays rollout dumps (``images.trainer_only_replay``: image
    adopt's trainer smoke). Its island runs Miles' debug train-only mode whatever the
    placement says: no engine and no router (a 1-card LoRA smoke on a 4-vCPU g5.xlarge
    trained, checkpointed and resumed in own-cluster rehearsal phase F). Reads the
    island env itself: ``images`` imports this module, so it cannot import ``images``."""
    from .modal_islands import parse_island_env

    try:
        return bool(parse_island_env(args).get(TEST_REPLAY_ENV))
    except (AttributeError, TypeError, ValueError):
        return False


def _island_gpus(args: Any) -> int | None:
    """GPUs of the first island of ``args.gpu`` (None: not known from the argv)."""
    from ..gpu_spec import parse_gpu_spec

    try:
        specs = parse_gpu_spec(str(getattr(args, "gpu", "") or ""))
    except (ValueError, TypeError):
        return None
    if not specs:
        return None
    spec = specs[0]
    try:
        return int(spec.num_nodes) * int(spec.gpus_per_node)
    except (AttributeError, TypeError, ValueError):
        return None


def island_role_args(launch_args: Any, entry: str | None = None) -> Any:
    """``launch_args`` as the island of ``--gpu`` entry ``entry`` (default: the first
    ``ssh:`` one) sees its sample role (``sample_roles.island_args``); the launch's own
    args when the islands' roles do not resolve (the launch's checks name that)."""
    from ..gpu_spec import parse_gpu_spec
    from ..rl.engine import sample_roles

    try:
        specs = parse_gpu_spec(str(getattr(launch_args, "gpu", "") or ""))
        entries = [e.strip() for e in str(launch_args.gpu).split(",") if e.strip()]
        if entry is not None and len(entries) == len(specs) and entry in entries:
            index = entries.index(entry)
        else:
            index = next(i for i, spec in enumerate(specs) if spec.cloud == "ssh")
        return sample_roles.island_args(launch_args, index, len(specs))
    except (ValueError, TypeError, AttributeError, StopIteration):
        return launch_args


def need(launch_args: Any, nodes: Sequence[Any], entry: str | None = None) -> RayCpuNeed | None:
    """The Ray CPU need of the island of ``--gpu`` entry ``entry`` that the launch
    ``launch_args`` starts on ``nodes`` (inventory nodes: their ``cards_per_node`` are the
    island's GPUs); None when it is not checked (:func:`island_form`)."""
    if not nodes:
        return None
    gpus = sum(int(getattr(n, "cards_per_node", 0) or 0) for n in nodes)
    form = island_form(island_role_args(launch_args, entry), gpus)
    if form is None:
        return None
    return RayCpuNeed(form=form, gpus=gpus)


def parse_nproc(text: str) -> int | None:
    """The vCPU count of a node's ``nproc`` output (None: unreadable)."""
    for word in str(text or "").split():
        if word.isdigit() and int(word) > 0:
            return int(word)
    return None


def fix(want: RayCpuNeed, have: float) -> str:
    short = want.total - have
    lines = [f"use nodes with at least {_ceil(want.total)} vCPUs in all ({_ceil(short)} more)"]
    if want.form == COLOCATED:
        lines.append("or run the trainer-only form, which starts no engine and no router "
                     f"({want.total - ROUTER_CPUS:g} slots: --tuning full, or a LoRA buffer trainer on "
                     "more than one GPU)")
    return "; ".join(lines)


def _ceil(value: float) -> int:
    whole = int(value)
    return whole if whole >= value else whole + 1


def shortfall(want: RayCpuNeed | None, vcpus: Iterable[tuple[str, int | None]]) -> str | None:
    """The FAIL detail when the nodes' vCPUs (``(name, nproc)``; an unread count is
    skipped) sum to fewer than ``want.total``; None when they fit, when nothing is
    checked, or when no count was read."""
    if want is None:
        return None
    rows = [(name, n) for name, n in vcpus if n]
    if not rows:
        return None
    have = float(sum(n for _, n in rows))
    if have >= want.total:
        return None
    shown = ", ".join(f"{name} {n}" for name, n in rows)
    return (f"the {want.form} Miles island asks the island Ray for {want.total:g} CPU slots "
            f"({want.breakdown()}) but its node(s) have {have:g} vCPUs ({shown}): {want.total - have:g} short. "
            f"Ray would leave an actor PENDING_CREATION with no error until the stall timeout")


NPROC = "nproc"


def check_nodes(want: RayCpuNeed | None, nodes: Sequence[Any], run: Any) -> tuple[str, str] | None:
    """``(detail, fix)`` of a FAIL when the nodes' ``nproc`` (``run(node, "nproc")`` ->
    ``(returncode, text)``) sums below ``want``; None otherwise (nothing is run without a need)."""
    if want is None:
        return None
    counts = []
    for node in nodes:
        rc, text = run(node, NPROC)
        counts.append((node.name, parse_nproc(text) if rc == 0 else None))
    problem = shortfall(want, counts)
    if problem is None:
        return None
    return problem, fix(want, float(sum(n for _, n in counts if n)))
