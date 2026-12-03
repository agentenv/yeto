"""Launch preflight checks (change launch-preflight-guards).

Two checks run BEFORE the launcher creates any cloud resource:

* thread preflight: the number of threads of this user (the same number as
  ``ps -L -u <user> | wc -l`` without the header line).  The multinode_run.sh thread
  guard (THREAD_MAX 3300, ulimit -u 4096) tears down a live run when the user
  goes over its limit, so a launch must not start near that limit.
* memory preflight: an upper-bound estimate of the per-GPU memory peak of each
  island (``yeto.memory_estimate``); a launch that is known to run out of GPU
  memory stops here, at zero cost.

Both checks have an explicit off switch; using it prints a warning and the
launcher records it in the run manifest (``preflight`` key).

The launcher calls :func:`thread_preflight` and :func:`memory_preflight`; the
rest of this module is pure Python and reads /proc only, so the unit tests can
give it a fake /proc directory and a fake clock.
"""

from __future__ import annotations

import copy
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

# ---------------------------------------------------------------------------
# defaults (design decision 1)
# ---------------------------------------------------------------------------
THREAD_MODES = ("wait", "error", "off")
DEFAULT_THREAD_MODE = "wait"
DEFAULT_THREAD_START = 2800
DEFAULT_THREAD_HARD = 3000
DEFAULT_THREAD_WAIT_S = 1800.0
THREAD_POLL_S = 30.0

MEMORY_MODES = ("error", "warn", "off")
DEFAULT_MEMORY_MODE = "error"
DEFAULT_MEMORY_MARGIN = 0.9

SKY_API_RESTART = "sky api stop && sky api start"


class PreflightError(ValueError):
    """A preflight check refused the launch (no cloud resource was created)."""


class NoProcFilesystem(PreflightError):
    """The launcher host has no /proc (macOS, BSD): the thread count cannot be read."""


# ---------------------------------------------------------------------------
# thread counting
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ThreadCount:
    total: int
    sky_api: int
    sky_api_found: bool
    processes: int

    @property
    def sky_api_share(self) -> float:
        return self.sky_api / self.total if self.total else 0.0

    def to_dict(self) -> dict:
        return {"total": self.total, "sky_api_server": self.sky_api,
                "sky_api_server_found": self.sky_api_found, "processes": self.processes}


def _status_fields(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if sep:
            out[key.strip()] = value.strip()
    return out


def _is_sky_api(cmdline: str) -> bool:
    # The API server runs as ``python -m sky.server.server``; its request
    # executors rename themselves ``SkyPilot:executor:<kind>:<pid>``.
    return "sky.server" in cmdline or cmdline.startswith("SkyPilot:")


def count_threads(proc_root: str | os.PathLike[str] = "/proc", uid: int | None = None) -> ThreadCount:
    """Sum ``Threads:`` of every process of ``uid`` under ``proc_root``.

    Processes of the SkyPilot API server (command line contains
    ``sky.server``, its executors and every descendant) are summed apart.
    A process that ends while it is read is skipped."""

    root = Path(proc_root)
    if not root.is_dir():
        raise NoProcFilesystem(f"thread preflight: {root} does not exist on this host ({sys.platform})")
    uid = os.getuid() if uid is None else int(uid)
    procs: dict[int, tuple[int, int, str]] = {}  # pid -> (ppid, threads, cmdline)
    try:
        entries = list(root.iterdir())
    except OSError as e:
        raise PreflightError(f"thread preflight: cannot read {root}: {e}") from e
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            fields = _status_fields((entry / "status").read_text(encoding="utf-8", errors="replace"))
            uids = fields.get("Uid", "").split()
            if not uids or int(uids[0]) != uid:
                continue
            threads = int(fields.get("Threads", "0") or 0)
            ppid = int(fields.get("PPid", "0") or 0)
            try:
                raw = (entry / "cmdline").read_bytes()
            except OSError:
                raw = b""
            cmd = raw.replace(b"\0", b" ").decode("utf-8", errors="replace").strip()
        except (OSError, ValueError):
            continue
        procs[int(entry.name)] = (ppid, threads, cmd)
    sky_roots = {pid for pid, (_, _, cmd) in procs.items() if _is_sky_api(cmd)}
    sky = set()
    for pid in procs:
        seen = set()
        cur = pid
        while cur in procs and cur not in seen:
            if cur in sky_roots:
                sky.add(pid)
                break
            seen.add(cur)
            cur = procs[cur][0]
    total = sum(t for _, t, _ in procs.values())
    return ThreadCount(total=total, sky_api=sum(procs[p][1] for p in sky),
                       sky_api_found=bool(sky_roots), processes=len(procs))


# ---------------------------------------------------------------------------
# thread preflight (tasks 1.3, 1.4)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ThreadConfig:
    mode: str = DEFAULT_THREAD_MODE
    start: int = DEFAULT_THREAD_START
    hard: int = DEFAULT_THREAD_HARD
    wait_s: float = DEFAULT_THREAD_WAIT_S
    poll_s: float = THREAD_POLL_S

    @classmethod
    def from_args(cls, args) -> "ThreadConfig":
        cfg = cls(
            mode=getattr(args, "preflight_threads", None) or DEFAULT_THREAD_MODE,
            start=int(getattr(args, "preflight_thread_start", None) or DEFAULT_THREAD_START),
            hard=int(getattr(args, "preflight_thread_hard", None) or DEFAULT_THREAD_HARD),
            wait_s=float(DEFAULT_THREAD_WAIT_S if getattr(args, "preflight_thread_wait_s", None) is None
                         else args.preflight_thread_wait_s),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.mode not in THREAD_MODES:
            raise PreflightError(f"--preflight-threads must be one of {THREAD_MODES}, got {self.mode!r}")
        if self.start < 1 or self.hard < 1:
            raise PreflightError("--preflight-thread-start and --preflight-thread-hard must be >= 1")
        if self.start > self.hard:
            raise PreflightError(f"--preflight-thread-start ({self.start}) must not be above "
                                 f"--preflight-thread-hard ({self.hard})")
        if self.wait_s < 0:
            raise PreflightError("--preflight-thread-wait-s must be >= 0")


def thread_message(count: ThreadCount, cfg: ThreadConfig, headline: str) -> str:
    """The text of a thread preflight error or wait line."""

    if count.sky_api_found:
        sky = (f"SkyPilot API server: {count.sky_api} threads "
               f"({count.sky_api_share:.0%} of {count.total})")
    else:
        sky = "SkyPilot API server: not found"
    return "\n".join([
        f"[preflight] {headline}",
        f"[preflight]   user threads {count.total}, start threshold {cfg.start}, hard limit {cfg.hard}",
        f"[preflight]   {sky}",
        f"[preflight]   to free threads: `{SKY_API_RESTART}` -- first make sure no launch is in "
        "progress (a restart cancels a running sky.launch)",
        "[preflight]   do not run local tests that start Ray (gcs_server/raylet) while a GPU "
        "launch is live",
        "[preflight]   switch: --preflight-threads {wait,error,off}",
    ])


def thread_relaxations(cfg: ThreadConfig) -> dict:
    """The thread settings that are looser than the defaults, as ``{name: [value, default]}``.

    The check is on by default; a run may only loosen it with an explicit flag, and the
    launcher prints and records every loosened value (empty dict: defaults or stricter)."""

    relaxed = {}
    if cfg.mode == "off":
        relaxed["mode"] = ["off", DEFAULT_THREAD_MODE]
    if cfg.start > DEFAULT_THREAD_START:
        relaxed["start"] = [cfg.start, DEFAULT_THREAD_START]
    if cfg.hard > DEFAULT_THREAD_HARD:
        relaxed["hard"] = [cfg.hard, DEFAULT_THREAD_HARD]
    if cfg.mode == "wait" and cfg.wait_s > DEFAULT_THREAD_WAIT_S:
        relaxed["wait_s"] = [cfg.wait_s, DEFAULT_THREAD_WAIT_S]
    return relaxed


def thread_preflight(args, *, counter: Callable[[], ThreadCount] | None = None,
                     clock: Callable[[], float] = time.monotonic,
                     sleep: Callable[[float], None] | None = None,
                     out=None) -> dict:
    """Run the thread preflight; return the manifest record.

    Below ``start``: continue.  ``start`` <= n < ``hard``: ``wait`` re-reads every
    ``poll_s`` until below ``start`` (error after ``wait_s``), ``error`` stops now.
    n >= ``hard``: stop now in every mode.  ``off``: no read, a warning."""

    out = sys.stderr if out is None else out
    # Looked up at call time, so a patched ``time.sleep`` is honoured.
    sleep = time.sleep if sleep is None else sleep
    cfg = ThreadConfig.from_args(args)
    relaxed = thread_relaxations(cfg)
    if relaxed:
        print("[preflight] WARNING: thread preflight RELAXED by explicit flags: "
              + ", ".join(f"{k} {v[0]} (default {v[1]})" for k, v in relaxed.items()),
              file=out, flush=True)
    if cfg.mode == "off":
        print("[preflight] WARNING: thread preflight is OFF (--preflight-threads off); the "
              "multinode_run.sh thread guard may tear down this run", file=out, flush=True)
        return {"mode": "off", "disabled": True, "relaxed": relaxed}
    counter = counter or count_threads
    started = clock()
    try:
        count = counter()
    except NoProcFilesystem as error:
        # The guard protects a Linux launcher host (its multinode_run.sh thread limit);
        # a host without /proc (a macOS laptop) has neither the guard nor the reading.
        print(f"[preflight] thread preflight SKIPPED: {error}; the per-user thread guard it "
              "protects runs on Linux launcher hosts only", file=out, flush=True)
        return {"mode": cfg.mode, "skipped": "no /proc on the launcher host", "platform": sys.platform,
                "relaxed": relaxed}
    readings = [count.total]
    waited = False
    while True:
        if count.total >= cfg.hard:
            raise PreflightError(thread_message(
                count, cfg, f"STOP: user threads {count.total} >= hard limit {cfg.hard}; "
                "no cloud resource was created"))
        if count.total < cfg.start:
            break
        if cfg.mode == "error":
            raise PreflightError(thread_message(
                count, cfg, f"STOP: user threads {count.total} >= start threshold {cfg.start} "
                "(--preflight-threads error); no cloud resource was created"))
        elapsed = clock() - started
        if elapsed >= cfg.wait_s:
            raise PreflightError(thread_message(
                count, cfg, f"STOP: user threads still {count.total} >= {cfg.start} after waiting "
                f"{elapsed:.0f} s (limit {cfg.wait_s:.0f} s); no cloud resource was created"))
        print(thread_message(count, cfg, f"WAIT: user threads {count.total} >= start threshold "
                             f"{cfg.start}; re-reading in {cfg.poll_s:.0f} s "
                             f"({elapsed:.0f}/{cfg.wait_s:.0f} s waited)"), file=out, flush=True)
        waited = True
        sleep(cfg.poll_s)
        count = counter()
        readings.append(count.total)
    print(f"[preflight] threads OK: {count.total} < {cfg.start} "
          f"(SkyPilot API server {count.sky_api if count.sky_api_found else 'not found'})",
          file=out, flush=True)
    return {"mode": cfg.mode, "start": cfg.start, "hard": cfg.hard, "wait_s": cfg.wait_s,
            "waited": waited, "readings": readings, "relaxed": relaxed, **count.to_dict()}


# ---------------------------------------------------------------------------
# memory preflight (tasks 2.3, 2.4, 2.5)
# ---------------------------------------------------------------------------
@dataclass
class MemoryReport:
    mode: str
    margin: float
    islands: list[dict] = field(default_factory=list)
    disabled: bool = False

    def to_dict(self) -> dict:
        return {"mode": self.mode, "margin": self.margin, "disabled": self.disabled,
                "islands": self.islands}


def memory_config(args) -> tuple[str, float]:
    mode = getattr(args, "preflight_memory", None) or DEFAULT_MEMORY_MODE
    if mode not in MEMORY_MODES:
        raise PreflightError(f"--preflight-memory must be one of {MEMORY_MODES}, got {mode!r}")
    margin = getattr(args, "preflight_memory_margin", None)
    margin = DEFAULT_MEMORY_MARGIN if margin is None else float(margin)
    if not 0 < margin <= 1:
        raise PreflightError("--preflight-memory-margin must be in (0, 1]")
    return mode, margin


def island_memory_estimates(args, specs: Iterable, *, margin: float) -> list[dict]:
    """Per-island estimate records (dry-run ``memory_estimate`` and manifest). A sampler
    island of a pair or synced group is estimated as its rollout engine; every other
    island with the launch's own arguments, as before."""

    from .memory_estimate import SAMPLER, estimate_for_launch

    specs = list(specs)
    roles = _island_sample_roles(args, len(specs))
    out = []
    for learner_id, spec in enumerate(specs):
        island = args
        if roles.get(learner_id) == SAMPLER:
            island = copy.copy(args)
            island.rl_sample_role = SAMPLER
        est = estimate_for_launch(island, spec, margin=margin)
        out.append({"learner_id": learner_id, **est})
    return out


def _island_sample_roles(args, num_islands: int) -> dict[int, str]:
    """``sample_roles.island_roles`` of an RL launch ({} otherwise, or when the roles do
    not parse: the launch checks refuse those with their own message)."""
    if getattr(args, "training_mode", "sft") != "rl":
        return {}
    from .rl.engine import sample_roles

    try:
        return sample_roles.island_roles(args, num_islands)
    except ValueError:
        return {}


def _advisory_label(rec: dict) -> str:
    if rec.get("role") == "sampler":
        return "WARNING (sampler engine estimate, advisory only):"
    return "WARNING (model not calibrated, advisory only):"


def memory_preflight(args, specs, *, out=None) -> dict:
    """Estimate every island's per-GPU peak; refuse (mode ``error``) when one
    is above ``margin`` x GPU memory.  Unknown model: warn, record, continue."""

    out = sys.stderr if out is None else out
    mode, margin = memory_config(args)
    if mode == "off":
        print("[preflight] WARNING: GPU memory preflight is OFF (--preflight-memory off); "
              "an out-of-memory island is found only after it is paid for", file=out, flush=True)
        return MemoryReport(mode, margin, disabled=True).to_dict()
    report = MemoryReport(mode, margin, island_memory_estimates(args, specs, margin=margin))
    over = []
    for rec in report.islands:
        if rec.get("estimated_by"):  # the Kimi-K3.1 full form: k31_checks (kimi_k31_full.memory)
            print(f"[preflight] island {rec['learner_id']} {rec['gpu']}: {rec.get('reason')}", file=out, flush=True)
            continue
        if not rec.get("estimated"):
            print(f"[preflight] WARNING: GPU memory not estimated for island {rec['learner_id']} "
                  f"(memory not estimated): {rec.get('reason')}", file=out, flush=True)
            continue
        print(f"[preflight] island {rec['learner_id']} {rec['gpu']}: estimated peak "
              f"{rec['peak_gib']:.1f} GiB / limit {rec['limit_gib']:.1f} GiB "
              f"({'OK' if rec['fits'] else 'OVER'})", file=out, flush=True)
        if not rec["fits"]:
            if rec.get("calibrated"):
                over.append(rec)
            else:
                # design Risks: constants are calibrated on Qwen3.5-4B only; for
                # other models an over-limit estimate warns and never refuses.
                print(format_memory_refusal(rec).replace("STOP:", _advisory_label(rec), 1), file=out, flush=True)
    if over:
        text = "\n".join(format_memory_refusal(rec) for rec in over)
        if mode == "error":
            raise PreflightError(text + "\n[preflight]   no cloud resource was created; switch: "
                                 "--preflight-memory {error,warn,off}")
        print(text + "\n[preflight]   --preflight-memory warn: continuing anyway", file=out, flush=True)
    host_memory_preflight(args, specs, report.islands, mode=mode, out=out)
    return report.to_dict()


# A node this small with no host estimate gets a note (a big node, e.g. a 2 TB B300 node,
# gets none: an unknown model there is not a host-memory risk worth a line).
HOST_NOTE_BELOW_GIB = 256.0


def host_memory_preflight(args, specs, islands: list[dict], *, mode: str, out) -> None:
    """Host memory of every trainer island whose nodes declare it (the ``ssh:`` islands:
    the inventory's ``host_memory_gib``): ``memory_estimate.host_estimate_for_launch`` — the
    cards' host share (``memory_estimate.host_state_gib_per_card``) x the island's cards per
    node plus the rest of the island (``image_smoke.HOST_BASE_GIB``); for the Kimi-K3.1 full
    form its own model of the busiest node (``k31_checks.host_estimate``) — on the smallest trainer node of
    the inventory (the islands take their nodes at launch time); an island whose model or
    GPU the GPU estimate does not know is not estimated (a note on a small node). The image smoke's line
    (``image_smoke.host_memory_verdict``): above 0.9 of the usable memory the launch is
    refused (``--preflight-memory warn``: a warning), above 0.8 a warning. Adds
    ``host_need_gib``/``host_memory_gib``/``host_verdict`` to the island record."""
    from .launch.image_smoke import HOST_BASE_GIB, HOST_REFUSE_FRACTION, host_memory_verdict
    from .launch.node_inventory import island_nodes
    from .memory_estimate import host_estimate_for_launch

    nodes = getattr(args, "rl_node_inventory_nodes", None)
    if not nodes:
        return
    trainers = [n for n in island_nodes(list(nodes), "trainer") if float(n.host_memory_gib or 0) > 0]
    if not trainers:
        return
    node = min(trainers, key=lambda n: float(n.host_memory_gib))
    refused = []
    for rec, spec in zip(islands, specs):
        if getattr(spec, "cloud", None) != "ssh" or rec.get("role") == "sampler":
            continue
        have = float(node.host_memory_gib)
        host = host_estimate_for_launch(args, spec)
        if host is None:
            if have < HOST_NOTE_BELOW_GIB:
                print(f"[preflight] WARNING: host memory not estimated for island {rec['learner_id']} "
                      f"on {have:g} GiB node {node.name}: {rec.get('reason') or 'no host estimate'}",
                      file=out, flush=True)
            continue
        need = host["need_gib"]
        usable, verdict = host_memory_verdict(need, have)
        rec.update(host_need_gib=need, host_memory_gib=have, host_verdict=verdict or "ok")
        k31 = host.get("k31")
        if k31 is not None:  # the K3.1 full form: k31_checks.host_estimate, per node
            busiest = k31["busiest_node"]
            what = (f"island {rec['learner_id']} host memory (Kimi-K3.1 full form): ~{need:g} GiB on node "
                    f"{busiest} of the island ({k31['host_optimizer_gib_per_node'][busiest]:g} GiB of host "
                    f"optimizer state; {k31['basis']}) of node {node.name}'s {have:g} GiB ({usable:.1f} GiB "
                    "usable)" + "".join(f"; {note}" for note in k31["notes"]))
            fix = ("train fewer experts (a selection with a smaller --num-trainable), lower "
                   "--rl-optimizer-offload-fraction (that share of the state then sits on the GPUs), use "
                   "nodes with more host memory, or pass --preflight-memory warn")
            synced = k31.get("synced")
            if synced is not None:  # a synced (full-parameter sync) island: the sync's host share, per part
                node0 = k31["node0_extra_gib"]
                parts = [f"optimizer offload (fit) {k31['fit_gib'][busiest]:g}",
                         f"FP32 sync anchors {synced['anchor_gib_per_node'][busiest]:g}",
                         f"in-flight broadcasts {synced['inflight_broadcast_gib_per_node'][busiest]:g}"]
                if busiest == 0:
                    parts += [f"sample-buffer read-ahead {node0['sample_buffer_inflight']:g}",
                              f"Ray head and processes {node0['base']:g}"]
                what += (f"; synced island, node {busiest} parts (GiB): " + ", ".join(parts)
                         + f"; anchors {'all on node 0' if synced['anchor_placement'] == 'node0' else 'on owner nodes'}"
                         f" (raw sum without the host fit: {synced['audit_raw_gib_per_node'][busiest]:g} GiB)")
                fix = ("train fewer experts (a selection with a smaller --num-trainable), lower "
                       "--rl-optimizer-offload-fraction, spread the island over more nodes, use nodes with more "
                       "host memory, or pass --preflight-memory warn")
        else:
            cards, per_card, basis = host["cards"], host["per_card_gib"], host["basis"]
            share = per_card * cards
            synced = host.get("synced")
            sync_text, at = "", ""
            if synced is not None:  # a synced full-parameter island: the sync's host share on its busiest node
                busiest = host["busiest_node"]
                anchor = synced["anchor_gib_per_node"][busiest]
                staged = synced["inflight_broadcast_gib_per_node"][busiest]
                placed = "all on node 0" if synced["anchor_placement"] == "node0" else "on the owner nodes"
                sync_text = (f" + ~{anchor + staged:.1f} GiB of the full-parameter sync (FP32 anchors {anchor:.1f}, "
                             f"in-flight broadcasts and forwarded chunks {staged:.1f}; anchors {placed})")
                at = f" on node {busiest} of the island"
            what = (f"island {rec['learner_id']} host memory: ~{share:.1f} GiB ({cards} card(s) x "
                    f"{per_card:.2f} GiB, {basis}) + ~{HOST_BASE_GIB:g} GiB for "
                    f"Ray, the trainer processes and the launcher's containers{sync_text} = ~{need} GiB{at} of "
                    f"node {node.name}'s {have:g} GiB ({usable:.1f} GiB usable)")
            fix = ("use nodes with more host memory, LoRA (--tuning lora), or add swap and pass "
                   "--preflight-memory warn")
        if verdict == "refuse":
            refused.append(f"[preflight] STOP: {what}, over the {HOST_REFUSE_FRACTION:.0%} line "
                           f"{HOST_REFUSE_FRACTION * usable:.1f} GiB: the kernel would OOM-kill the trainer; "
                           + fix)
        elif verdict == "warn":
            print(f"[preflight] WARNING: {what}: little headroom", file=out, flush=True)
    if refused:
        text = "\n".join(refused)
        if mode == "error":
            raise PreflightError(text + "\n[preflight]   no cloud resource was created; switch: "
                                 "--preflight-memory {error,warn,off}")
        print(text + "\n[preflight]   --preflight-memory warn: continuing anyway", file=out, flush=True)


def format_memory_refusal(rec: dict) -> str:
    head = f"[preflight] STOP: island {rec['learner_id']} ({rec['gpu']}, {rec['gpu_mem_gib']} GiB) "
    if rec.get("role") == "sampler" and not rec.get("engine_fits", True):
        parts = rec["parts_gib"]
        head += (f"sampler engine: weights + one context {parts['weights'] + parts['kv_cache_one_context']:.1f} GiB "
                 f"> --sglang-mem-fraction-static share {rec['engine_gib']:.1f} GiB per GPU "
                 f"(engine TP {rec['engine_tp']})")
    else:
        head += (f"estimated peak {rec['peak_gib']:.1f} GiB > {rec['margin']:.0%} limit "
                 f"{rec['limit_gib']:.1f} GiB per GPU")
    lines = [head, "[preflight]   parts (GiB):"]
    for key, value in rec["parts_gib"].items():
        lines.append(f"[preflight]     {key:<22} {value:8.2f}")
    if rec.get("suggestions"):
        lines.append("[preflight]   suggestions that fit (estimated peak after the change):")
        for s in rec["suggestions"]:
            lines.append(f"[preflight]     - {s['change']}: {s['peak_gib']:.1f} GiB")
    else:
        lines.append("[preflight]   no tried suggestion fits ("
                     + ("wider engine, higher --sglang-mem-fraction-static, shorter context, larger GPU)"
                        if rec.get("role") == "sampler" else "shorter context, 2x GPUs, larger GPU)"))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI (tasks 1.2, 2.4, 3.1): one call from cli._add_launch_args
# ---------------------------------------------------------------------------
def add_cli_args(p) -> None:
    g = p.add_argument_group("launch preflight (before any cloud resource)")
    g.add_argument("--preflight-threads", choices=THREAD_MODES, default=DEFAULT_THREAD_MODE,
                   help="user thread count check before launch: wait (default) re-reads every "
                   f"{THREAD_POLL_S:.0f} s while start <= threads < hard; error stops at once; off "
                   "skips it (recorded in the run manifest). threads >= hard always stops")
    g.add_argument("--preflight-thread-start", type=int, default=DEFAULT_THREAD_START, metavar="N",
                   help=f"launch only below N user threads (default {DEFAULT_THREAD_START})")
    g.add_argument("--preflight-thread-hard", type=int, default=DEFAULT_THREAD_HARD, metavar="N",
                   help=f"stop at once at N user threads or more (default {DEFAULT_THREAD_HARD})")
    g.add_argument("--preflight-thread-wait-s", type=float, default=DEFAULT_THREAD_WAIT_S,
                   metavar="S", help=f"wait limit of --preflight-threads wait (default "
                   f"{DEFAULT_THREAD_WAIT_S:.0f})")
    g.add_argument("--preflight-memory", choices=MEMORY_MODES, default=DEFAULT_MEMORY_MODE,
                   help="per-GPU memory peak estimate of each RL island (a Kimi-K3.1 full-form trainer: "
                   "its busiest pipeline stage against the B300 budget with / without expandable "
                   "segments), the host memory of each ssh: trainer node (a synced full-parameter island: per "
                   "node, with the sync's anchors and in-flight broadcasts) and the syncer host of synced "
                   "Kimi-K3.1 islands (--syncer-memory): error (default) stops when above the limit, warn "
                   "prints and continues, off skips it (recorded)")
    g.add_argument("--preflight-memory-margin", type=float, default=DEFAULT_MEMORY_MARGIN,
                   metavar="F", help="allowed peak as a fraction of GPU memory (default 0.9)")
    g.add_argument("--preflight-model", choices=("check", "warn", "off"), default=None,
                   help="check that the trainer's --model (Hub repository, Modal volume snapshot, "
                   "object-store URI or local directory) exists, is readable and lists every weight "
                   "shard its index names (one LIST, no download): check (default; env "
                   "YETO_PREFLIGHT_MODEL) stops before any order, warn prints and continues, off skips it")
    g.add_argument("--skip-preflight", action="store_true",
                   help="do not run the cluster preflight of an ssh: trainer island (yeto preflight "
                   "--no-bench: node checks and TCP ports) before the launch; by default a FAIL refuses "
                   "the launch and a WARN is printed")
    g.add_argument("--rl-island-override", action="append", default=None,
                   metavar="ISLAND:KEY=VALUE",
                   help="NEGATIVE TEST ONLY: give one island another value of rl_lr_schedule, "
                   "rl_max_policy_age or identity_test_salt (repeatable); needs "
                   "--rl-negative-test-run")
    g.add_argument("--rl-negative-join-delay-s", type=float, default=None, metavar="S",
                   help="negative-test run: an overridden island waits S seconds before it starts "
                   "(default 180), so the unchanged island sets the syncer's session contract "
                   "and the overridden one is refused")
    g.add_argument("--rl-island-role", action="append", default=None, metavar="ISLAND:ROLE",
                   help="rl-spot-cost-saving phase 2 (elastic only): ROLE anchor (on-demand, keeps "
                   "the latest weights and the cut) or droppable (spot, comes back from the syncer "
                   "base, never from a checkpoint store); repeatable; an island without a role is "
                   "an anchor; replaces --spot")
    g.add_argument("--rl-island-sample-role", action="append", default=None, metavar="ISLAND:ROLE",
                   help="One launch of sampler islands and a trainer "
                   "island over one --rl-checkpoint-store (ROLE sampler or trainer, one entry per "
                   "--gpu island; exactly one trainer, one or more samplers; several samplers "
                   "split --total-steps). Needs --rl-single-island-no-sync: no "
                   "syncer, each island runs as a one-learner no-sync island with that "
                   "--rl-sample-role. With one sampler, combine with --rl-trainer-scheduler s1 "
                   "--rl-trainer-island M to start and stop the trainer island")
    g.add_argument("--rl-sampler-follow", choices=("merged", "trainer"), default="merged",
                   help="a synced group (--rl-sample-role trainer --rl-island-sample-role "
                   "M:sampler): which model the sampler islands load. merged (default): the "
                   "trainer with learner id 0 releases the merged version, and every sampler "
                   "feeds every trainer's buffer lane. trainer (Miles): sampler j feeds trainer "
                   "j %% K only and loads that trainer's own local policy, released every "
                   "version; each trainer and its samplers share a sub-directory "
                   "trainer<k> of --rl-checkpoint-store (sample_roles module doc). With "
                   "--rl-island-buffer-shards and no sampler island, the samplers are external "
                   "pools bound to trainer k through trainer<k>; with both, a trainer reads its "
                   "sampler islands and its pools")
    g.add_argument("--rl-island-buffer-shards", action="append", default=None, metavar="K:A,B",
                   help="synced trainers fed by external sampler pools (--rl-sample-role trainer, "
                   "a syncer, --rl-sampler-follow trainer): the buffer shards the pools bound to "
                   "the trainer with learner id K write in trainer<K>/ of --rl-checkpoint-store; "
                   "repeatable. Without --rl-island-sample-role every island is a trainer (K: its "
                   "island index), every island named, and trainer K reads exactly these shards "
                   "(--rl-buffer-shards). With sampler islands (--rl-island-sample-role M:sampler) "
                   "trainer K also reads the shards of the sampler islands bound to it")
    g.add_argument("--rl-island-sampler-follows", action="append", default=None, metavar="M:K",
                   help="with --rl-island-sample-role M:sampler and --rl-island-buffer-shards: "
                   "sampler island M feeds the trainer with learner id K only (default: sampler "
                   "j feeds trainer j %% K); repeatable, every sampler island named once")
    g.add_argument("--rl-island-dispense-store", action="append", default=None, metavar="M:STORE",
                   help="with --rl-island-sampler-follows and --rl-store-dispense: sampler island M "
                   "claims its rows from the store ledger under STORE (a URI on the bucket of "
                   "--rl-checkpoint-store, e.g. an island fleet's <store>/fleet/dispense) that the "
                   "external pools claim from, under its shard name island<M>, instead of its data "
                   "slot; repeatable")
    g.add_argument("--rl-island-release-every", action="append", default=None, metavar="K:N",
                   help="with --rl-island-buffer-shards: the trainer with learner id K releases every "
                   "N-th local version (its own --rl-release-every); repeatable")
    g.add_argument("--rl-island-max-policy-age", action="append", default=None, metavar="K:N",
                   help="with --rl-island-buffer-shards: the trainer with learner id K's own "
                   "--rl-max-policy-age (at least its release cadence, at most the algorithm spec's "
                   "execution.max_policy_staleness); repeatable. It gates only that trainer's own "
                   "buffer: every trainer binds the launch-wide --rl-max-policy-age into its syncer "
                   "session contract, so trainers with different limits merge")
    g.add_argument("--rl-island-sample-wait-s", action="append", default=None, metavar="K:S",
                   help="with --rl-island-buffer-shards: the trainer with learner id K's own "
                   "--rl-sample-wait-s (seconds without a new group while a round fills); repeatable")
    g.add_argument("--rl-island-buffer-max-prompt-len", action="append", default=None, metavar="K:N",
                   help="with --rl-island-buffer-shards, on a backend whose buffer trainer sizes its "
                   "prompt rows (verl): the trainer with learner id K's prompt row width, the widest "
                   "first prompt its pools write (their agentic.max_prompt_len; an island fleet's "
                   "compile writes it); refused when the rows do not fit --seq-len; repeatable")
    g.add_argument("--rl-sampler-spot", action="store_true",
                   help="with --rl-island-sample-role: the sampler islands use spot (preemptible) "
                   "capacity, the trainer island stays on demand; a reclaimed sampler island is "
                   "started again and continues after its last round in the buffer")
    g.add_argument("--rl-negative-test-run", action="store_true",
                   help="mark this run as a negative-test run (required by --rl-island-override); "
                   "a normal run refuses to resume its checkpoint store and `yeto merge` refuses "
                   "its adapters")


def launch_preflight(args, specs, *, counter=None, sleep=None, clock=time.monotonic,
                     out=None) -> dict:
    """Thread then memory preflight; the ``preflight`` record of the run manifest.
    Raises PreflightError (no cloud resource created)."""
    threads = thread_preflight(args, counter=counter, sleep=sleep, clock=clock, out=out)
    memory = memory_preflight(args, specs, out=out)
    return {"threads": threads, "memory": memory}


def launch_uses_sky(args, specs) -> bool:
    """The launch sends sky requests: a head (a sky cluster), a syncer cluster (every
    launch but ``--rl-single-island-no-sync``), or an island on a sky cloud (not
    ``modal:`` / ``ssh:``)."""
    if getattr(args, "controller", "local") == "head":
        return True
    if not getattr(args, "rl_single_island_no_sync", False):
        return True
    return any(s.cloud not in ("modal", "ssh") for s in specs)


def pre_cloud_checks(args, *, counter=None, sleep=None, clock=time.monotonic, out=None,
                     threads: bool = True) -> dict:
    """Every launch-preflight-guards check that must pass before any cloud
    resource, on PREPARED args (``prepare_launch_args`` already ran), except the
    thread check when ``threads`` is False (the launcher runs it earlier, before
    ``sky_patches.install``).  Stores the manifest record on
    ``args._launch_preflight_manifest`` and returns it."""
    from .gpu_spec import parse_gpu_spec
    from . import island_overrides as io

    specs = parse_gpu_spec(args.gpu)
    record = dict(getattr(args, "_launch_preflight_manifest", None) or {})
    preflight = dict(record.get("preflight") or {})
    if threads:
        preflight["threads"] = thread_preflight(args, counter=counter, sleep=sleep, clock=clock, out=out)
    preflight["memory"] = memory_preflight(args, specs, out=out)
    from .launch.model_check import preflight_trainer_model

    preflight["model"] = preflight_trainer_model(args, out=out)  # before any order
    from .launch.trainer_image_check import check_trainer_images

    check_trainer_images(args, specs, out=out)  # an image its cards cannot run: refused here
    from .launch.trainer_provision import check_sky_prices

    check_sky_prices(args, specs)  # --budget-usd and a sky island no price covers: refused here
    from .launch.storage import store_access_notes

    for note in store_access_notes(args, specs):  # a store sky Storage cannot mount: by object API
        print(note, file=out or sys.stderr, flush=True)
    xhw = xhw_family_advice(args, specs, out=out)
    if xhw is not None:  # only a launch over several device families gets the record
        preflight["xhw"] = xhw
    from .launch.downlink_demand import downlink_preflight

    downlink = downlink_preflight(args, out=out)  # a WARNING only, never a refusal
    from .launch.syncer_disk import vm_disk_warning

    disk = vm_disk_warning(args) if downlink is not None else None  # only with --syncer-disk-gib set
    if disk:
        print(disk, file=out or sys.stdout, flush=True)
    if downlink is not None:  # only a launch with a syncer gets the record
        preflight["downlink"] = downlink
    check_policy_age_spec(args)  # global flag (island copies: island_overrides.check_island_args)
    if launch_uses_sky(args, specs):  # its sky API server must run this Python's sky version
        from . import sky_patches

        sky_patches.require_matching_api_server(out=out)
        if any(s.cloud == "verda" for s in specs) and os.environ.get(sky_patches.SERVER_CHECK_ENV) != "off":
            # sky provisions Verda in its API server: that server's patch, not this Python's
            preflight["verda_patched"] = sky_patches.require_patched_server(
                sky_patches.verda.TARGET_MODULE, "Verda island", out=out)
    num_islands = len(specs) + max(0, getattr(args, "external_learners", 0) or 0)
    overrides = io.overrides_of(args, len(specs))
    for island in overrides:
        io.island_args(args, island, overrides)  # re-run the per-parameter checks on the copy
    io.check_resume_before_launch(args, out=out)
    if overrides or getattr(args, "rl_negative_test_run", False):
        io.print_warning(args, overrides, out=out)
    record["preflight"] = preflight
    record.update(io.manifest_fields(args, overrides))
    from .cloud import droppable

    record.update(droppable.manifest_fields(droppable.admit(args, [s.cloud for s in specs])))
    record["islands_checked"] = num_islands
    args._launch_preflight_manifest = record
    return record


def dry_run_memory(args, specs) -> list[dict] | None:
    """Task 2.5: per-island ``memory_estimate`` of ``yeto launch --dry-run``
    (None when ``--preflight-memory off``)."""
    mode, margin = memory_config(args)
    if mode == "off":
        return None
    islands = island_memory_estimates(args, specs, margin=margin)
    # the host memory refuses the dry run too (``yeto run up`` checks every island's launch
    # with a dry run before it orders anything): a node it would OOM is found before the
    # pools and the syncer are paid for
    host_memory_preflight(args, specs, islands, mode=mode, out=sys.stderr)
    return islands


def xhw_family_advice(args, specs, *, out=None, environ=None) -> dict | None:
    """An RL launch whose islands sit on more than one device family (e.g. CUDA
    samplers next to an Ascend or ROCm trainer): the rollout log-probs of one family
    are the IS denominator of another's update, and ``YETO_RL_XHW_GUARD`` (off by
    default) is the per-source check of that mismatch. Warn and advise turning it
    on; never refuse, never turn it on. Returns the manifest record, or None for a
    single-family (or non-RL) launch."""
    if getattr(args, "training_mode", "sft") != "rl":
        return None
    from .gpu_spec import UnknownCard, device_family_of
    from .rl.engine.xhw_guard import ENV, XhwGuard

    families: dict[str, list[int]] = {}
    for index, spec in enumerate(specs):
        try:
            family = device_family_of(spec.gpu)
        except (UnknownCard, ValueError):
            continue  # an unknown card fails elsewhere with its own message
        families.setdefault(family, []).append(index)
    if len(families) < 2:
        return None
    env = os.environ if environ is None else environ
    try:
        enabled = XhwGuard.from_env(env) is not None
    except ValueError:
        enabled = True  # a malformed value is refused by the island with its own message
    listed = ", ".join(f"{f}: islands {v}" for f, v in sorted(families.items()))
    if not enabled:
        print(f"[preflight] WARNING: RL islands on several device families ({listed}); the "
              "rollout log-probs of one family become the IS denominator of another's update "
              f"and nothing checks their per-source mismatch. Consider {ENV}=1 (warn/quarantine "
              "per sampler source; default off, not turned on for you)", file=out, flush=True)
    return {"device_families": {f: v for f, v in sorted(families.items())},
            "xhw_guard": enabled}


def print_dry_run_memory(memory: list[dict] | None, *, out=None) -> None:
    """Say on stderr what the dry-run JSON records under ``memory_estimate`` when an island
    is not estimated or over the limit, with the suggestions (text only; the dry run's
    result and the real launch's ``--preflight-memory`` decision are unchanged)."""
    out = sys.stderr if out is None else out
    for rec in memory or ():
        if rec.get("estimated_by"):  # the Kimi-K3.1 full form: k31_checks (kimi_k31_full.memory)
            print(f"[preflight] island {rec.get('learner_id')} {rec.get('gpu')}: {rec.get('reason')}",
                  file=out, flush=True)
        elif not rec.get("estimated"):
            print(f"[preflight] WARNING: GPU memory not estimated for island {rec.get('learner_id')}: "
                  f"{rec.get('reason')}", file=out, flush=True)
        elif not rec.get("fits"):
            text = format_memory_refusal(rec)
            label = ("WARNING (dry run; a real launch stops here with --preflight-memory error):"
                     if rec.get("calibrated") else _advisory_label(rec))
            print(text.replace("STOP:", label, 1), file=out, flush=True)


def check_compat_groups(args, specs) -> None:
    """Islands that merge through the syncer must declare one compat group.
    Under ``--rl-identity relaxed`` compat_group is provenance only: mixed
    cards are admitted and the launcher only warns.

    The group is part of every island's session contract
    (``BackendIdentity.compat_group``), so a synced launch whose trainer islands
    sit on different cards (an H100 and an L40S island) has the syncer refuse
    the second island's HELLO only after both containers booted. Refuse that
    before any cloud resource unless ``--rl-compat-group`` declares one group
    for every island (an operator decision: numeric tolerance not calibrated).
    Sampler islands of a synced group and no-sync / store-coupled launches have
    no syncer session and are not checked."""
    if getattr(args, "training_mode", "sft") != "rl" or getattr(args, "rl_compat_group", None):
        return
    if getattr(args, "rl_single_island_no_sync", False):
        return
    from .hw.catalog import UnknownCardType, compat_group
    from .rl.engine import sample_roles

    n = len(specs)
    if sample_roles.is_store_coupled(args) or sample_roles.is_convertible_pool(args):
        return
    members = sorted(sample_roles.synced_group_learners(args, n)) or list(range(n))
    groups: dict[str, list[int]] = {}
    for m in members:
        try:
            groups.setdefault(compat_group(specs[m].gpu), []).append(m)
        except (UnknownCardType, ValueError):
            return  # an unknown card fails in the island task with its own message
    if len(groups) > 1:
        listed = ", ".join(f"{g}: islands {v}" for g, v in sorted(groups.items()))
        if getattr(args, "rl_identity", "strict") == "relaxed":
            print(f"[launcher] WARNING: synced islands on different cards ({listed}) merge in one "
                  "session (--rl-identity relaxed); compat_group is provenance only, numeric "
                  "tolerance not calibrated", flush=True)
            return
        raise PreflightError(
            f"synced islands on different cards ({listed}) would be refused by the syncer "
            "(the compat group is part of the session contract); put them on one card type "
            "or pass --rl-compat-group <vendor>-<card> to declare one group for all "
            "(or --rl-identity relaxed)")


def check_policy_age_spec(args) -> None:
    """``--rl-max-policy-age N`` (global or a per-island override) needs an
    algorithm spec with ``execution.max_policy_staleness >= N`` -- the same rule
    the Miles island applies in its config translation (adapters/miles/config.py)
    and its A1 preflight, now checked before any cloud resource (a run once failed this check
    only on the island). The dependency rule D15
    (:func:`yeto.breakers.rules_data.policy_age_problem`).
    Needs prepared args (``rl_algorithm_spec_json`` resolved). A trainer island's
    own limit (``--rl-island-max-policy-age K:N``, synced trainers fed by external
    pools) goes through the same rule."""
    if getattr(args, "training_mode", "sft") != "rl":
        return
    ages = {None: int(getattr(args, "rl_max_policy_age", 0) or 0)}
    if getattr(args, "rl_island_max_policy_age", None) and getattr(args, "gpu", None):
        from .gpu_spec import parse_gpu_spec
        from .rl.engine.sample_roles import island_trainer_overrides

        for island, kv in island_trainer_overrides(args, len(parse_gpu_spec(args.gpu))).items():
            if "rl_max_policy_age" in kv:
                ages[island] = kv["rl_max_policy_age"]
    if not any(ages.values()):
        return
    import json as _json

    from .breakers.rules_data import policy_age_problem
    from .breakers.rules_facts import policy_staleness

    raw = getattr(args, "rl_algorithm_spec_json", None)
    tolerated = policy_staleness(_json.loads(raw)) if raw else 0
    for island, age in ages.items():
        problem = age and policy_age_problem(age, tolerated, backend=getattr(args, "rl_backend", None))
        if problem:
            raise PreflightError(problem if island is None else f"trainer island {island}: {problem}")


def breaker_findings(args) -> list:
    """The dependency rules between breaker thresholds (:mod:`yeto.breakers.rules`)
    over a ``yeto launch``: the launch and trainer layers this process applies (the
    stall timer against the sample wait, finite limits, ...). Reads the launch argv
    as written (``args._launch_argv``) and the resolve of ``--breakers`` when one was
    given (``args._breakers_resolved``); [] when nothing resolves (the launch reports why)."""
    from . import breakers

    sources = breakers.Sources(argv=[str(a) for a in getattr(args, "_launch_argv", None) or ()])
    resolved = getattr(args, "_breakers_resolved", None)
    if resolved is None:
        try:
            resolved = breakers.resolve(sources, strict=False)
        except ValueError:
            return []
    return breakers.preflight(resolved, sources=sources)


def breaker_rules(args, *, out=None) -> int:
    """``yeto launch --dry-run``: print :func:`breaker_findings` (stderr); 1 when one
    is an error (decision 6: it would refuse the start), else 0."""
    import sys as _sys

    from .breakers.rules import format_finding

    out = _sys.stderr if out is None else out
    code = 0
    for finding in breaker_findings(args):
        tag = {"error": "ERROR", "warn": "WARNING", "info": "note"}[finding.level]
        print(f"[yeto] {tag}: {format_finding(finding)}", file=out)
        code = 1 if finding.level == "error" else code
    return code


# ---------------------------------------------------------------------------
# Modal SDK (a --gpu modal:* launch drives Modal through this interpreter)

MODAL_PROXY_ENVS = ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy")
MODAL_PROXY_INSTALL = "pip install 'modal[api-proxy-support]==1.6.3'"
MODAL_DISABLE_PROXY_ENV = "MODAL_DISABLE_API_PROXY"


def _modal_truthy(value) -> bool:
    """Modal's own boolean config rule (modal.config._to_boolean)."""
    return str(value).lower() not in {"", "0", "false"}


def _modal_profile_disables_proxy() -> bool:
    """``disable_api_proxy`` of the active ``~/.modal.toml`` profile (env ignored)."""
    try:
        from modal.config import config  # noqa: PLC0415

        return bool(config.get("disable_api_proxy", use_env=False))
    except Exception:  # noqa: BLE001 - an old client without the setting, a broken toml
        return False


def _env_proxy(env, scheme: str) -> str | None:
    """The ``<scheme>_proxy`` variable urllib.request.getproxies_environment would
    use: a lower-case variable wins, an empty one turns the proxy off."""
    lower, upper = f"{scheme}_proxy", f"{scheme.upper()}_PROXY"
    if lower in env:
        return lower if env[lower] else None
    return upper if env.get(upper) else None


def _system_proxies() -> dict:
    """urllib's OS proxy settings, which it reads only when no ``*_proxy`` variable
    is set (macOS System Settings, the Windows registry); {} elsewhere."""
    import urllib.request  # noqa: PLC0415

    reader = {"darwin": "getproxies_macosx_sysconf", "win32": "getproxies_registry"}.get(sys.platform)
    try:
        return dict(getattr(urllib.request, reader)()) if reader else {}
    except Exception:  # noqa: BLE001 - unreadable settings: as urllib, no proxy
        return {}


def modal_proxy(environ=None, *, profile_disables=None, system_proxies=None) -> str | None:
    """What Modal's client will proxy its TLS connections through (None: direct),
    by the client's own rules (modal/_utils/proxy_support.get_proxy_url, modal
    1.6.3): ``MODAL_DISABLE_API_PROXY`` (the environment, else the active
    ``.modal.toml`` profile) turns proxying off; otherwise urllib's ``https``
    then ``all`` proxy, from the environment or, with no ``*_proxy`` variable at
    all, from the OS settings. Returns the variable's name or a description."""
    env = os.environ if environ is None else environ
    if MODAL_DISABLE_PROXY_ENV in env:
        if _modal_truthy(env[MODAL_DISABLE_PROXY_ENV]):
            return None
    elif (profile_disables or _modal_profile_disables_proxy)():
        return None
    if any(k.lower().endswith("_proxy") and v for k, v in env.items()):
        return _env_proxy(env, "https") or _env_proxy(env, "all")
    proxies = (system_proxies or _system_proxies)()
    return next((f"the system {k} proxy" for k in ("https", "all") if proxies.get(k)), None)


def modal_sdk_problem(environ=None, find_spec=None, **proxy_kw) -> str | None:
    """Why this Python cannot drive Modal (None: it can). The SDK must import; when
    Modal's client will use a proxy (:func:`modal_proxy`: ``HTTPS_PROXY`` /
    ``ALL_PROXY`` or a system proxy, unless ``MODAL_DISABLE_API_PROXY`` turns it
    off) it needs ``aiohttp_socks`` and ``python_socks`` too (the
    ``api-proxy-support`` extra), else the first call fails."""
    import importlib.util  # noqa: PLC0415

    find = find_spec or importlib.util.find_spec
    if find("modal") is None:
        return (f"the Modal SDK is not importable by {sys.executable}: pip install 'yeto[modal]' "
                "(or pip install modal)")
    proxy = modal_proxy(environ, **proxy_kw)
    if proxy is None:
        return None
    missing = [m for m in ("aiohttp_socks", "python_socks") if find(m) is None]
    if missing:
        return (f"{proxy} is set, so Modal goes through the proxy and needs {' and '.join(missing)}, "
                f"which {sys.executable} cannot import: {MODAL_PROXY_INSTALL} (or set "
                f"{MODAL_DISABLE_PROXY_ENV}=1 when Modal is reachable without the proxy)")
    return None
