#!/usr/bin/env python3
"""One-shot bootstrap for Kimi K3.1 PRM-V6 CPT on 24 x 8 B200 (bare metal or container).

Steps, each run on every host over SSH in parallel (a failing host stops the run
before the next step):

1. ``env``        8 x B200 (sm_100), CUDA torch + torchrun, ``ulimit -l unlimited``,
                  active IB ports, local NVMe and shared workspace mounted.
2. ``install``    Install the PRM-V6 Miles in place (``git fetch`` + detached checkout
                  + ``pip install --no-deps -e``), bypassing the old ``0001c88f`` trainer
                  image's Miles. A dirty checkout is refused, never overwritten.
3. ``precompile`` Build ``sparse_adamw_avx512.so`` once per host so the 8 local ranks
                  never race the compiler at trainer start.
4. ``weights``    K3.1 weights present (``config.json`` + safetensors index + shards)
                  and the wave-1 JSONL corpus resolvable; optional R2 listing.
5. Print the ``--cpt-only`` orchestrator command (and its ``--dry-run`` twin).

``--dry-run`` prints every command and exits 0 without touching any host.

Example::

    python examples/k31_prm_v6/bootstrap_24node_b200.py --hostfile hosts_24.txt \\
        --preflight-report preflight_24.json --miles-ref <commit> --dry-run
"""

from __future__ import annotations

import argparse
import concurrent.futures
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import yaml  # noqa: E402

from yeto.prm_v6.launcher import (  # noqa: E402
    LaunchConfigError,
    MultiNodeTorchrunLauncher,
    PRMLaunchConfig,
)

DEFAULT_PLAN = REPO_ROOT / "examples" / "k31_prm_v6" / "wave_plan_24nodes.yaml"
BOOTSTRAP_STEPS = ("env", "install", "precompile", "weights")


def _bash(script: str) -> str:
    return f"set -euo pipefail; {script}"


def render_env_check(plan: Mapping[str, Any], cfg: PRMLaunchConfig) -> str:
    boot = plan.get("bootstrap") or {}
    storage = (plan.get("cluster") or {}).get("storage") or {}
    gpu_name = shlex.quote(str(boot.get("expected_gpu_name", "B200")))
    cc = shlex.quote(str(boot.get("expected_compute_capability", "10.0")))
    nvme = shlex.quote(str(storage.get("local_nvme_dir", "/tmp/data")))
    ws = shlex.quote(str(storage.get("workspace_shared_dir", "/workspace")))
    n = cfg.gpus_per_node
    return _bash(
        f"g=$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -c {gpu_name} || true); "
        f'[ "$g" -eq {n} ] || {{ echo "expected {n} {gpu_name} GPUs, found $g" >&2; exit 1; }}; '
        "cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | sort -u | tr -d ' '); "
        f'[ "$cc" = {cc} ] || {{ echo "compute capability $cc != {cc}" >&2; exit 1; }}; '
        'ml=$(ulimit -l); [ "$ml" = unlimited ] || { echo "ulimit -l is $ml, needs unlimited" >&2; exit 1; }; '
        "ib=$(ibv_devinfo 2>/dev/null | grep -c PORT_ACTIVE || true); "
        f'[ "$ib" -ge {n} ] || {{ echo "only $ib active IB ports (< {n})" >&2; exit 1; }}; '
        f"test -d {nvme} && test -w {nvme}; test -d {ws}; "
        f"df -B1 --output=avail {nvme} | tail -1; "
        f"{shlex.quote(cfg.python_bin)} -c "
        + shlex.quote("import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, torch.version.cuda)")
        + f"; command -v {shlex.quote(cfg.torchrun_bin)}"
    )


def render_install(plan: Mapping[str, Any], cfg: PRMLaunchConfig, repo: str, ref: str) -> str:
    boot = plan.get("bootstrap") or {}
    old = str(boot.get("superseded_image_commit", ""))
    root = shlex.quote(cfg.miles_root)
    py = shlex.quote(cfg.python_bin)
    check_ref = ""
    if all(c in "0123456789abcdef" for c in ref.lower()) and len(ref) >= 7:
        check_ref = (
            f'case "$head" in {shlex.quote(ref.lower())}*) ;; '
            f'*) echo "checked out $head, expected {ref}" >&2; exit 1;; esac; '
        )
    check_old = (
        f'[ "$head" != {shlex.quote(old)} ] || {{ echo "still on superseded image Miles {old[:8]}" >&2; exit 1; }}; '
        if old else ""
    )
    return _bash(
        f"if [ -d {root}/.git ]; then "
        f'  [ -z "$(git -C {root} status --porcelain --untracked-files=no)" ] || '
        f'{{ echo "{cfg.miles_root} has local changes; refusing to overwrite" >&2; exit 1; }}; '
        f"else git clone --filter=blob:none {shlex.quote(repo)} {root}; fi; "
        f"git -C {root} fetch --filter=blob:none origin {shlex.quote(ref)}; "
        f"git -C {root} checkout --detach FETCH_HEAD; "
        f"head=$(git -C {root} rev-parse HEAD); echo \"miles HEAD $head\"; "
        f"{check_ref}{check_old}"
        f"{py} -m pip install --no-deps --no-build-isolation -e {root}; "
        f"cd {root} && {py} -c "
        + shlex.quote(
            "import miles.backends.megatron_utils.prm_cpt_trainer, miles_plugins.models.kimi_k3.prm_v6; "
            "print('miles PRM-V6 import ok')"
        )
    )


def render_weights_check(plan: Mapping[str, Any], weights_dir: str, jsonl_glob: str) -> str:
    d = shlex.quote(weights_dir)
    script = (
        f"test -f {d}/config.json || {{ echo 'missing {weights_dir}/config.json' >&2; exit 1; }}; "
        f"test -f {d}/model.safetensors.index.json || "
        f"{{ echo 'missing {weights_dir}/model.safetensors.index.json' >&2; exit 1; }}; "
        f"n=$(find {d} -maxdepth 1 -name '*.safetensors' | wc -l); "
        f'[ "$n" -gt 0 ] || {{ echo "no safetensors shards in {weights_dir}" >&2; exit 1; }}; '
        'echo "weights shards: $n"; '
    )
    if jsonl_glob:
        script += (
            f"compgen -G {shlex.quote(jsonl_glob)} >/dev/null || "
            f"{{ echo 'no JSONL matches {jsonl_glob}' >&2; exit 1; }}; "
            f"echo \"jsonl files: $(compgen -G {shlex.quote(jsonl_glob)} | wc -l)\""
        )
    return _bash(script)


def render_r2_check(r2_uri: str, profile: str) -> List[str]:
    # Endpoint comes from the environment so no account id is written into the plan.
    return [
        "bash", "-c",
        f'aws s3 ls {shlex.quote(r2_uri)} --profile {shlex.quote(profile)} --endpoint-url "$R2_ENDPOINT_URL" | head',
    ]


def build_steps(
    plan: Mapping[str, Any],
    launcher: MultiNodeTorchrunLauncher,
    *,
    repo: str,
    ref: str,
    weights_dir: str,
    jsonl_glob: str,
    skip: Sequence[str] = (),
) -> List[tuple[str, Dict[str, List[str]]]]:
    """Return ``[(step, {host: ssh_argv})]`` in run order."""
    cfg = launcher.config
    scripts = {
        "env": render_env_check(plan, cfg),
        "install": render_install(plan, cfg, repo, ref),
        "weights": render_weights_check(plan, weights_dir, jsonl_glob),
    }
    steps: List[tuple[str, Dict[str, List[str]]]] = []
    for name in BOOTSTRAP_STEPS:
        if name in skip:
            continue
        if name == "precompile":
            per_host = {h: launcher.render_precompile(h) for h in cfg.hosts}
        else:
            per_host = {h: launcher.ssh_argv(h, scripts[name]) for h in cfg.hosts}
        steps.append((name, per_host))
    return steps


def run_step(
    name: str,
    per_host: Mapping[str, List[str]],
    run_fn: Callable[..., Any] = subprocess.run,
    max_workers: int = 24,
) -> List[str]:
    """Run one step on all hosts in parallel; return the failure messages."""
    failures: List[str] = []

    def _one(host: str) -> Optional[str]:
        proc = run_fn(per_host[host], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
            return f"[{name}] {host}: exit {proc.returncode}: {' | '.join(tail)}"
        return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for result in pool.map(_one, list(per_host)):
            if result:
                failures.append(result)
    return failures


def orchestrator_command(plan_path: Path, hosts_arg: List[str], preflight: Optional[str], dry_run: bool) -> str:
    argv = [
        "python", "-m", "yeto.prm_v6.wave_orchestrator",
        "--plan", str(plan_path),
        "--wave", "1",
        "--cpt-only",
        *hosts_arg,
    ]
    if preflight:
        argv += ["--preflight-report", preflight]
    if dry_run:
        argv.append("--dry-run")
    return shlex.join(argv)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Bootstrap 24 x 8 B200 nodes for Kimi K3.1 PRM-V6 CPT.", allow_abbrev=False
    )
    parser.add_argument("--plan", default=str(DEFAULT_PLAN), help="Wave plan YAML (default: %(default)s).")
    parser.add_argument("--hosts", default=None, help="Comma-separated hosts in node-rank order.")
    parser.add_argument("--hostfile", default=None, help="One host per line, node-rank order.")
    parser.add_argument("--preflight-report", default=None, help="cluster_preflight JSON report (NCCL_IB_HCA).")
    parser.add_argument("--miles-repo", default=None, help="Miles git URL (default: plan bootstrap.miles_repository).")
    parser.add_argument("--miles-ref", default=None, help="Miles commit/branch (default: plan bootstrap.miles_ref).")
    parser.add_argument("--weights-dir", default=None, help="K3.1 weights dir (default: plan bootstrap.weights.local_dir).")
    parser.add_argument("--r2-uri", default=None, help="Optional R2 URI to list (default: plan bootstrap.weights.r2_uri).")
    parser.add_argument("--r2-profile", default="yeto-r2", help="AWS CLI profile for R2 (default: %(default)s).")
    parser.add_argument("--ssh-port", type=int, default=None,
                        help="SSH port for every host; default: per-host Port from ~/.ssh/config.")
    parser.add_argument("--skip", default="", help=f"Comma-separated steps to skip from {BOOTSTRAP_STEPS}.")
    parser.add_argument("--dry-run", action="store_true", help="Print every command; touch no host.")
    return parser


def _hosts_from_args(args: argparse.Namespace) -> Optional[List[str]]:
    if args.hosts and args.hostfile:
        raise LaunchConfigError("Pass --hosts or --hostfile, not both")
    if args.hosts:
        return [h.strip() for h in args.hosts.split(",") if h.strip()]
    if args.hostfile:
        lines = Path(args.hostfile).read_text(encoding="utf-8").splitlines()
        return [ln.split("#", 1)[0].split()[0] for ln in lines if ln.split("#", 1)[0].strip()]
    return None


def main(argv: Optional[Sequence[str]] = None, *, run_fn: Callable[..., Any] = subprocess.run) -> int:
    args = build_parser().parse_args(argv)
    plan_path = Path(args.plan)
    if not plan_path.is_file():
        print(f"Error: plan not found: {plan_path}", file=sys.stderr)
        return 1
    plan = yaml.safe_load(plan_path.read_text(encoding="utf-8")) or {}
    boot = plan.get("bootstrap") or {}
    weights_cfg = boot.get("weights") or {}

    try:
        cfg = PRMLaunchConfig.from_plan(plan, hosts=_hosts_from_args(args), preflight_report_path=args.preflight_report)
        if args.ssh_port:
            cfg.ssh_port = args.ssh_port
        launcher = MultiNodeTorchrunLauncher(cfg, dry_run=True)
    except (LaunchConfigError, OSError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1

    repo = args.miles_repo or str(boot.get("miles_repository", ""))
    ref = args.miles_ref or str(boot.get("miles_ref", ""))
    if not repo or not ref:
        print("Error: Miles repository and ref are required (plan bootstrap.* or --miles-repo/--miles-ref)",
              file=sys.stderr)
        return 1
    weights_dir = args.weights_dir or str(weights_cfg.get("local_dir", ""))
    r2_uri = args.r2_uri if args.r2_uri is not None else str(weights_cfg.get("r2_uri", ""))
    jsonl_glob = str(((plan.get("waves") or {}).get("wave_1") or {}).get("jsonl_data_path", ""))
    skip = [s.strip() for s in args.skip.split(",") if s.strip()]
    unknown = sorted(set(skip) - set(BOOTSTRAP_STEPS))
    if unknown:
        print(f"Error: unknown --skip steps {unknown}", file=sys.stderr)
        return 1

    topo = launcher.topology
    print(f"PRM-V6 bootstrap: {cfg.num_nodes} nodes x {cfg.gpus_per_node} GPUs, "
          f"EP={topo.ep} EDP={topo.edp} DP={topo.dp} TP={topo.tp} PP={topo.pp}; miles {repo}@{ref}")
    for row in launcher.accel_selfcheck_table():
        print(f"  {row}")

    steps = build_steps(plan, launcher, repo=repo, ref=ref, weights_dir=weights_dir, jsonl_glob=jsonl_glob, skip=skip)
    for name, per_host in steps:
        print(f"== step {name} on {len(per_host)} host(s)")
        if args.dry_run:
            for host, argv_ in per_host.items():
                print(f"[dry-run] {host}: {shlex.join(argv_)}")
            continue
        failures = run_step(name, per_host, run_fn=run_fn)
        if failures:
            for line in failures:
                print(line, file=sys.stderr)
            print(f"Bootstrap stopped at step {name}: {len(failures)} host(s) failed.", file=sys.stderr)
            return 1
        print(f"   ok on all {len(per_host)} hosts")

    if r2_uri and "weights" not in skip:
        argv_ = render_r2_check(r2_uri, args.r2_profile)
        print(f"== R2 weights listing: {shlex.join(argv_)}")
        if not args.dry_run:
            proc = run_fn(argv_, capture_output=True, text=True, check=False)
            if proc.returncode != 0 or not (proc.stdout or "").strip():
                print(f"R2 listing failed for {r2_uri}: {(proc.stderr or '').strip()[-300:]}", file=sys.stderr)
                return 1

    hosts_arg = ["--hosts", ",".join(cfg.hosts)] if (args.hosts or args.hostfile) else []
    if args.hostfile:
        hosts_arg = ["--hostfile", args.hostfile]
    print("\nCPT-only launch (check the per-node commands with the --dry-run line first):")
    try:
        shown_plan = plan_path.resolve().relative_to(REPO_ROOT)
    except ValueError:
        shown_plan = plan_path
    print("  " + orchestrator_command(shown_plan, hosts_arg, args.preflight_report, dry_run=True))
    print("  " + orchestrator_command(shown_plan, hosts_arg, args.preflight_report, dry_run=False))
    if args.dry_run:
        print("Dry run complete: no host was contacted.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
