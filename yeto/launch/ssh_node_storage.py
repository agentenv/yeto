"""Node-local storage of an SSH trainer island (``ssh_trainer_island``).

A trainer node of an ``ssh:`` island keeps several large things on its own disk:

* the stage of an ``s3://`` / ``oss://`` store (``s3_store.STAGE_ENV``): each node
  writes its cut shards and node 0 its policy releases there, uploads them by
  object API and then drops the local copy (``evict_local_file`` / ``evict_local``);
* the staging of a full policy release (``YETO_RL_RELEASE_STAGING``, else the
  system temp dir): a 128-expert Kimi-K3.1 release is about 207 GB. It is hard
  linked into the store stage, which only works when both are on one mount;
* temporary files (``TMPDIR``: HF round exports, compile caches), the init
  release (``~/yeto-init-release``: the newest release, downloaded by every node
  before its Ray starts, reused by the next start when it is still there) and
  the island's Ray directory (``~/miles-ray``: session logs, object spilling).

Modal gives each container one local disk for all of them. On a docker node the
defaults land in the container's writable layer: the Docker data root on the
root disk, gone with the container (``docker run --rm``), and a hard link from
``/tmp`` into a bind-mounted stage fails (``EXDEV``), so each release is copied
once more. A node's inventory ``scratch`` (an absolute host path on its NVMe)
moves all of it under ``<scratch>/<run id>``, mounted into a docker trainer at
:data:`CONTAINER_SCRATCH` (one mount: the release staging and the stage share
it, so the link works), and kept across the island's incarnations.

The trainer's ``~/yeto-output`` (the event tape and the files a run writes next
to it) goes into the incarnation's state directory on the node, which a docker
trainer already mounts, so the tape outlives the container like Modal's tape
Volume does.

The object store credential: by default the launcher's store credential goes
into the start script, which reaches the node on the SSH session's stdin (no
argv, no file) and the container by variable name (``docker run -e NAME``). A
node's inventory ``store_env_file`` (an owner-only env file the operator put on
the node) replaces it, as ``--modal-store-secret`` does on Modal: the launcher
ships no credential (:func:`nodes_hold_store_credentials`), a docker trainer
reads the file with ``--env-file`` and a rootfs trainer sources it; the preflight
refuses a file that is not ``0600``-strict (group or others may read it).

When the head releases an incarnation it copies each node's ``~/yeto-output``
back (:func:`output_fetch_script`, :func:`extract_tar_stream`) into its events
dir, as the launcher pulls a Modal island's tape Volume at teardown: the files
of the tape suffixes up to :data:`TAPE_MAX_FILE_BYTES` each. A failed copy is a
warning; the files stay on the node.

Nothing here deletes the running launch's ``<scratch>/<run id>``: the writers free what
they wrote (evicted cut shards and releases, the release staging at each start), and the
preflight checks the free space (``scratch_min_free_gib``). Files a docker trainer wrote
there belong to the container's user (root). One exception: a fleet island launch (``yeto
run up``, ``--rl-fleet-role island``) runs under ``<prefix>-m<n>`` after its n-th move or
restart after ``yeto run down``, and never under an earlier name again, so its start removes
the directories of the earlier names of the same island (:func:`earlier_island_run_ids`:
``<prefix>`` and ``<prefix>-m1`` .. ``<prefix>-m<n-1>``, their staging and Ray spill: 3-11
GiB each in rehearsal 6.7, which filled the disk the image store shares). Only those exact
names under the node's scratch: never another run's directory, never this launch's own.
"""

from __future__ import annotations

import os
import re
import shlex
from collections.abc import Mapping
from pathlib import Path

from .node_inventory import Node

CONTAINER_SCRATCH = "/yeto-scratch"  # the node's <scratch>/<run id> inside a docker trainer
# sampler_island.STAGING_ENV (not imported: the launch layer does not import the Miles adapter)
RELEASE_STAGING_ENV = "YETO_RL_RELEASE_STAGING"
TMPDIR_ENV = "TMPDIR"
# under the scratch root
STORE_STAGE_DIR = "store-stage"
RELEASE_STAGING_DIR = "release-staging"
TMP_DIR = "tmp"
# $HOME entries of a docker trainer that point into the scratch root: (name in $HOME,
# directory under the scratch root); the run script and the island use the $HOME paths
HOME_LINKS = (("yeto-init-release", "init-release"), ("miles-ray", "miles-ray"))
OUTPUT_DIR = "yeto-output"  # $HOME/yeto-output of a docker trainer: in the incarnation's state dir
_GIB = 1 << 30


def run_dir_name(run_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "-", str(run_id)) or "run"


def host_scratch(node: Node, run_id: str) -> str | None:
    """``<scratch>/<run id>`` on the node (None: the node declares no scratch)."""
    return None if node.scratch is None else f"{node.scratch}/{run_dir_name(run_id)}"


def job_scratch(node: Node, run_id: str) -> str | None:
    """The scratch root as the trainer sees it: :data:`CONTAINER_SCRATCH` in a docker
    trainer, the host path on a rootfs node."""
    if node.scratch is None:
        return None
    return CONTAINER_SCRATCH if node.runtime == "docker" else host_scratch(node, run_id)


def staged_envs(env: Mapping[str, str]) -> list[str]:
    """The stage variables of the stores ``env`` stages: a staged ``s3://`` store
    (its stage set), an ``oss://`` store (always staged, default stage if unset)."""
    from ..cloud import oss_store, s3_store

    out = [s3_store.STAGE_ENV] if env.get(s3_store.STAGE_ENV) else []
    return out + ([oss_store.STAGE_ENV] if env.get(oss_store.STAGE_ENV) or env.get(oss_store.URI_ENV) else [])


def scratch_env(node: Node, run_id: str, env: Mapping[str, str]) -> dict[str, str]:
    """The variables that move the node-local data under the scratch root: the
    release staging, ``TMPDIR`` and, when ``env`` stages a store, the stage. A
    variable the node's inventory ``env`` sets is left to it. {} without scratch."""
    root = job_scratch(node, run_id)
    if root is None:
        return {}
    out = {RELEASE_STAGING_ENV: f"{root}/{RELEASE_STAGING_DIR}", TMPDIR_ENV: f"{root}/{TMP_DIR}"}
    for name in staged_envs(env):  # a staged store's stage moves; an unstaged one stays unstaged
        out[name] = f"{root}/{STORE_STAGE_DIR}"
    return {k: v for k, v in out.items() if k not in node.env}


# processes of a staged store's many-file upload on an SSH trainer node (s3_store
# UPLOAD_PROCESSES_ENV) unless the launcher or the inventory sets it: node 0 pushes
# each 207 GB Kimi-K3.1 release alone, and one process tops out near 270 MB/s
UPLOAD_PROCESSES = 4


def transfer_env(node: Node, env: Mapping[str, str]) -> dict[str, str]:
    """The upload processes of a staged store on this node ({} when ``env`` stages
    no store, or the run or the node's inventory env already says)."""
    from ..cloud.s3_store import UPLOAD_PROCESSES_ENV

    if not staged_envs(env) or env.get(UPLOAD_PROCESSES_ENV) or UPLOAD_PROCESSES_ENV in node.env:
        return {}
    return {UPLOAD_PROCESSES_ENV: str(UPLOAD_PROCESSES)}


def docker_options(node: Node, run_id: str) -> list[str]:
    """``docker run`` options of the node-local storage: the scratch root's volume and
    the store credential's env file ([] without either)."""
    if node.runtime != "docker":
        return []
    host = host_scratch(node, run_id)
    out = [] if host is None else ["-v", f"{host}:{CONTAINER_SCRATCH}"]
    return out + (["--env-file", node.store_env_file] if node.store_env_file else [])


def nodes_hold_store_credentials(nodes: list[Node]) -> bool:
    """Whether the trainer nodes read the store credential from their own env file
    (inventory ``store_env_file``): then the launcher ships none. All or none of
    the nodes: a mix raises ValueError."""
    holding = [n.name for n in nodes if n.store_env_file]
    if holding and len(holding) != len(nodes):
        raise ValueError(f"inventory store_env_file is set on {holding} but not on "
                         f"{[n.name for n in nodes if not n.store_env_file]}: set it on every trainer node")
    return bool(nodes) and bool(holding)


_MOVED = re.compile(r"^(?P<base>.+)-m(?P<n>[1-9][0-9]*)$")


def earlier_island_run_ids(run_id: str) -> tuple[str, ...]:
    """The run ids a fleet island launch ``run_id`` had before (``island_launches.island_prefix``:
    ``<prefix>`` for its first machines, ``<prefix>-m<n>`` after its n-th move): ``<prefix>``
    and ``<prefix>-m1`` .. ``<prefix>-m<n-1>``; () for a first incarnation."""
    match = _MOVED.match(str(run_id))
    if match is None:
        return ()
    base, n = match["base"], int(match["n"])
    return (base, *(f"{base}-m{k}" for k in range(1, n)))


def stale_cleanup(node: Node, run_id: str, stale: tuple[str, ...] | list[str]) -> str:
    """Start-script lines that remove ``<scratch>/<id>`` for each ``stale`` run id (never
    ``run_id``'s own) on the node: as the SSH user, else ``sudo -n`` (a docker trainer's
    files are root's); one that stays is a warning, never a failed start. "" without scratch."""
    if node.scratch is None:
        return ""
    own = run_dir_name(run_id)
    lines = []
    for other in dict.fromkeys(run_dir_name(r) for r in stale):
        if other == own:
            continue
        q = shlex.quote(f"{node.scratch}/{other}")
        lines.append(
            f"if [ -d {q} ]; then echo \"[yeto] removing the scratch of earlier island launch {other}: \"$(du -sh {q} "
            f"2>/dev/null | cut -f1)\"\"; rm -rf -- {q} 2>/dev/null || sudo -n rm -rf -- {q} 2>/dev/null || "
            f"echo \"[yeto] WARN: {q} not removed (files of another user; remove it by hand)\" >&2; fi")
    return "".join(line + "\n" for line in lines)


def host_prepare(node: Node, run_id: str, *, stale: tuple[str, ...] | list[str] = ()) -> str:
    """Start-script lines that remove the scratch of a fleet island's earlier launches
    (``stale``, :func:`stale_cleanup`) and create ``<scratch>/<run id>`` on the node before the
    job ("" without scratch): docker would create a missing bind source as root."""
    host = host_scratch(node, run_id)
    return "" if host is None else stale_cleanup(node, run_id, stale) + f"mkdir -p {shlex.quote(host)}\n"


def job_prelude(node: Node, run_id: str, state_dir: str | None) -> str:
    """Bash lines the trainer job runs first: the scratch directories, and in a docker
    trainer the ``$HOME`` links into them (:data:`HOME_LINKS`) and ``~/yeto-output``
    into the incarnation's state directory ``state_dir`` (its path in the container).
    A ``$HOME`` entry that already exists is left alone."""
    lines = []
    if node.store_env_file and node.runtime != "docker":  # docker reads it with --env-file
        lines.append(f"set -a; . {shlex.quote(node.store_env_file)}; set +a")
    root = job_scratch(node, run_id)
    if root is not None:
        dirs = [TMP_DIR, RELEASE_STAGING_DIR] + ([d for _, d in HOME_LINKS] if node.runtime == "docker" else [])
        lines.append("mkdir -p " + " ".join(shlex.quote(f"{root}/{d}") for d in dirs))
        if node.runtime == "docker":
            lines += [f'[ -e "$HOME/{name}" ] || ln -s {shlex.quote(f"{root}/{d}")} "$HOME/{name}"'
                      for name, d in HOME_LINKS]
    if node.runtime == "docker" and state_dir is not None:
        out = shlex.quote(f"{state_dir}/{OUTPUT_DIR}")
        lines.append(f'mkdir -p {out} && {{ [ -e "$HOME/{OUTPUT_DIR}" ] || ln -s {out} "$HOME/{OUTPUT_DIR}"; }}')
    return "".join(line + "\n" for line in lines)


class ScratchError(RuntimeError):
    """A node's scratch directory cannot hold the run."""


def preflight_script(node: Node, run_id: str) -> str | None:
    """Create ``<scratch>/<run id>``, prove it writable and print its free space in KiB
    (``df -Pk``); None without scratch."""
    host = host_scratch(node, run_id)
    if host is None:
        return None
    q = shlex.quote(host)
    probe = shlex.quote(f"{host}/.yeto-write-probe")
    return (f"mkdir -p {q} && touch {probe} && rm -f {probe} && "
            f"df -Pk {q} | awk 'NR == 2 {{ print $4 }}'")


def scratch_floor(node: Node, plan_floor: tuple[float, str] | None = None) -> tuple[float | None, str]:
    """``(GiB, where)`` of the free space a node's scratch must have: the inventory's
    ``scratch_min_free_gib``, else ``plan_floor`` (``(GiB, basis)`` of the launch plan: a
    Kimi-K3.1 full form's ``k31_checks.scratch_need``, as the cluster preflight's
    ``disk_scratch`` check uses it), else none."""
    if node.scratch_min_free_gib is not None:
        return float(node.scratch_min_free_gib), "the inventory asks for"
    if plan_floor is not None:
        return float(plan_floor[0]), f"the launch plan asks for ({plan_floor[1]})" if plan_floor[1] else \
            "the launch plan asks for"
    return None, ""


def check_preflight(node: Node, returncode: int, stdout: str, stderr: str = "", *,
                    plan_floor: tuple[float, str] | None = None) -> float:
    """The free GiB :func:`preflight_script` reported; raises :class:`ScratchError` when
    the directory is not writable or has less than :func:`scratch_floor` (the inventory's
    ``scratch_min_free_gib``, else the launch plan's ``plan_floor``)."""
    if returncode != 0:
        raise ScratchError(f"node {node.name}: scratch {node.scratch} is not a writable directory "
                           f"(rc {returncode}): {(stderr or stdout).strip()[-300:]}")
    lines = [line.strip() for line in str(stdout).splitlines() if line.strip()]
    try:
        free_gib = int(lines[-1]) * 1024 / _GIB
    except (IndexError, ValueError):
        raise ScratchError(f"node {node.name}: df of scratch {node.scratch} gave no free size: "
                           f"{str(stdout).strip()[-200:]!r}") from None
    want, where = scratch_floor(node, plan_floor)
    if want is not None and free_gib < want:
        raise ScratchError(f"node {node.name}: scratch {node.scratch} has {free_gib:.0f} GiB free, "
                           f"{where} {want:.0f} GiB (a Kimi-K3.1 node holds the staged releases and a cut "
                           "shard; free older runs' <scratch>/<run id> directories)")
    return free_gib


def env_file_preflight_script(node: Node) -> str | None:
    """Print the mode of the node's store env file (it must be a readable file)."""
    if not node.store_env_file:
        return None
    q = shlex.quote(node.store_env_file)
    return f"test -f {q} && test -r {q} && stat -c %a {q}"


def check_env_file(node: Node, returncode: int, stdout: str) -> None:
    """Raise :class:`ScratchError` unless the env file exists and only its owner may read it."""
    if returncode != 0:
        raise ScratchError(f"node {node.name}: store_env_file {node.store_env_file} is not a file the "
                           f"SSH user can read (rc {returncode})")
    mode = str(stdout).strip().splitlines()[-1:] or [""]
    try:
        bits = int(mode[0], 8)
    except ValueError:
        raise ScratchError(f"node {node.name}: no mode for store_env_file {node.store_env_file}: "
                           f"{str(stdout).strip()[-100:]!r}") from None
    if bits & 0o077:
        raise ScratchError(f"node {node.name}: store_env_file {node.store_env_file} has mode {mode[0]}: it "
                           "holds the object store key; chmod 600 it (group and others must not read it)")


NO_SCRATCH_WARNING = (
    "[launcher] warning: SSH docker trainer node(s) {nodes} declare no inventory scratch: the store "
    "stage, the release staging, temp files and the init release go into the container's writable "
    "layer (the Docker data root, usually the root disk) and are lost with the container; set "
    "scratch: /path/on/nvme for each node")


def no_scratch_warning(nodes: list[Node], *, staged: bool) -> str | None:
    """The warning for docker nodes without scratch on a run with a staged store."""
    missing = [n.name for n in nodes if n.runtime == "docker" and n.scratch is None]
    return NO_SCRATCH_WARNING.format(nodes=missing) if missing and staged else None


# what the head copies back from a node's ~/yeto-output (modal_runner.TAPE_SUFFIXES /
# TAPE_MAX_FILE_BYTES: the files the Modal tape Volume carries home)
TAPE_SUFFIXES = (".jsonl", ".json", ".csv", ".log", ".txt", ".pt")
TAPE_MAX_FILE_BYTES = 256 * 1024 * 1024
OUTPUT_FETCH_TIMEOUT_S = 600.0


def output_dir(node: Node, state_dir: str) -> str:
    """The node's ``~/yeto-output`` as the SSH shell sees it: the incarnation's state
    dir on a docker node (:func:`job_prelude`), the login home on a rootfs node."""
    return f"{state_dir}/{OUTPUT_DIR}" if node.runtime == "docker" else f"$HOME/{OUTPUT_DIR}"


def output_fetch_script(directory: str) -> str:
    """Bash that writes a tar of the tape files under ``directory`` (``$HOME``
    expands) to stdout; an empty archive when there is none. ``directory`` comes from
    :func:`output_dir` (no quotes in it)."""
    names = " -o ".join(f"-name '*{suffix}'" for suffix in TAPE_SUFFIXES)
    limit_k = TAPE_MAX_FILE_BYTES // 1024
    return (f'd="{directory}"\n'
            'if [ ! -d "$d" ]; then tar -cf - -T /dev/null; exit 0; fi\n'
            f'cd "$d" && find . -type f \\( {names} \\) -size -{limit_k + 1}k -print0 '
            '| tar --null -T - -cf -\n')


def extract_tar_stream(stream, target) -> int:
    """Extract the regular files of a tar stream under ``target`` (nothing outside it:
    no absolute names, no ``..``, no links); the number of files written."""
    import tarfile
    from pathlib import Path, PurePosixPath

    target = Path(target)
    count = 0
    try:
        archive = tarfile.open(fileobj=stream, mode="r|")  # noqa: SIM115 - closed by the with below
    except tarfile.ReadError:  # no bytes at all (the remote side wrote nothing)
        return 0
    with archive:
        for member in archive:
            name = PurePosixPath(member.name)
            if not member.isfile() or name.is_absolute() or ".." in name.parts:
                continue
            parts = [p for p in name.parts if p not in (".", "")]
            if not parts:
                continue
            out = target.joinpath(*parts)
            out.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            if source is None:
                continue
            with open(out, "wb") as fh:
                while chunk := source.read(1 << 20):
                    fh.write(chunk)
            count += 1
    return count


def validate_prm_v6_storage(
    *,
    optimizer_checkpoint_path: str | Path,
    tmp_data_free_bytes: int,
    shard_size_bytes: int = int(830 * (1 << 30)),
    margin_bytes: int = int(100 * (1 << 30)),
    workspace_free_bytes: int | None = None,
    workspace_path: str = "/workspace",
) -> None:
    """Validate PRM-V6 tiered storage configuration.

    1. Rejects any sparse optimizer checkpoint path pointing under /workspace or shared network filesystems.
    2. Verifies local NVMe (/tmp/data) free space covers dual rolling slots (>= 2 * shard_size + margin).
    3. Verifies /workspace headroom maintains at least 1.0 TB safety reserve if workspace_free_bytes is given.
    """
    ckpt_str = str(optimizer_checkpoint_path).strip()
    norm_ckpt = os.path.normpath(ckpt_str)
    norm_ws = os.path.normpath(workspace_path)

    # Check if pointing under workspace or common shared network mount paths
    shared_prefixes = (norm_ws, "/mnt/shared", "/shared", "/mnt/juicefs", "/mnt/nfs")
    if any(norm_ckpt == p or norm_ckpt.startswith(f"{p}/") for p in shared_prefixes):
        raise ValueError(
            f"PRM-V6 sparse optimizer checkpoint path cannot point under /workspace or shared network FS "
            f"(got {ckpt_str!r}); must use fast local NVMe storage such as /tmp/data"
        )

    needed_bytes = 2 * shard_size_bytes + margin_bytes
    if tmp_data_free_bytes < needed_bytes:
        free_gib = tmp_data_free_bytes / (1 << 30)
        needed_gib = needed_bytes / (1 << 30)
        raise ValueError(
            f"/tmp/data free space {free_gib:.1f} GiB is insufficient for dual rolling optimizer slots; "
            f"requires at least {needed_gib:.1f} GiB (2 * {shard_size_bytes / (1 << 30):.0f} GiB + "
            f"{margin_bytes / (1 << 30):.0f} GiB margin)"
        )

    if workspace_free_bytes is not None:
        min_ws_reserve = 1000 * (1 << 30)  # 1.0 TB reserve
        if workspace_free_bytes < min_ws_reserve:
            ws_free_gib = workspace_free_bytes / (1 << 30)
            raise ValueError(
                f"/workspace free space {ws_free_gib:.1f} GiB is below the 1000.0 GiB (1.0 TB) "
                "safety reserve required for base weights, int4 archives, and rolling data"
            )

