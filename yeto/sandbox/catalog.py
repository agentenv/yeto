"""The task catalog of an AgentENV warm-up, and fetching its tasks at their commits.

A catalog (``agentic.envs.catalog``, or ``yeto sandbox --catalog``) is one YAML or
JSON file; upgrading the task bank means editing it and nothing else::

    schema: yeto-task-catalog/1
    tasks:
      - task_id: cve-2024-785          # [A-Za-z0-9][A-Za-z0-9_.-], up to 128 chars; unique
        repo: https://github.com/org/tasks.git   # anything ``git clone`` takes
        commit: 0123456789abcdef0123456789abcdef01234567   # full 40-hex SHA, lower case
        path: tasks/cve-2024-785       # optional: the task directory inside the repo

Keys other than these are refused (top level and entries alike). ``commit`` must be
the full SHA (no branch, tag or short SHA), so a catalog always names the same
content. ``path`` is relative and POSIX (no ``..``, no leading ``/``); missing or
``""`` means the repository root.

Task banks keep shared image archives, manifests and their checksum lists in the
bank root's ``environment/`` while ``path`` points at ``tasks/<id>``: when ``path``
is not the root, the nearest ``environment/`` directory above the task (``<bank>/
environment`` in a repository of several banks, else the repository root's) is also
exported, only it and not the rest of the repository, to
``<stage_root>/<task_id>/.repo-environment/``.

:func:`load_catalog` reports every problem of the file at once, before anything is
fetched. :func:`fetch_task` keeps one bare mirror per repository URL under
``cache_root`` and exports the task directory of the pinned commit to
``<stage_root>/<task_id>``. Tasks of one repository share that mirror, so the commands
that write it (the clone or fetch that brings the commit in, ``git lfs fetch``) hold a
per-repository lock and run one at a time; everything that only reads it (``git
archive``, ``cat-file``, ``show``, ``git lfs smudge``) runs outside the lock, so several
tasks of one repository export at once instead of queueing behind each other.
Private repositories authenticate through git itself
(a credential helper, ``GH_TOKEN`` for the gh helper, ssh keys): yeto never holds
or splices a token, and git is run with ``GIT_TERMINAL_PROMPT=0`` so a missing
credential fails instead of waiting for a prompt.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tarfile
import threading
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from yeto.sandbox.agentenv_types import (
    REPO_ENVIRONMENT,
    CatalogEntry,
    TaskDefinitionError,
    WarmupInfraError,
)

SCHEMA = "yeto-task-catalog/1"
TASK_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
COMMIT_RE = re.compile(r"[0-9a-f]{40}")
ENTRY_KEYS = ("task_id", "repo", "commit", "path")
LFS_POINTER = b"version https://git-lfs.github.com/spec/v1"

GitFn = Callable[..., subprocess.CompletedProcess]


class CatalogError(ValueError):
    """A bad catalog file; ``problems`` lists every one found."""

    def __init__(self, path: Path | str, problems: list[str]) -> None:
        super().__init__(f"task catalog {path}: {len(problems)} problem(s):\n" +
                         "\n".join(f"  - {p}" for p in problems))
        self.problems = problems


def _norm_path(value: str) -> str | None:
    """``path`` normalised (``""`` for the root), or None when it is not a safe relative path."""
    if "\\" in value or value.startswith("/"):
        return None
    parts = [p for p in PurePosixPath(value).parts if p != "."]
    if any(p == ".." for p in parts):
        return None
    return "/".join(parts)


def parse_catalog(doc: Any, *, source: Path | str = "<catalog>") -> list[CatalogEntry]:
    """A loaded catalog document -> its entries (module doc); raises :class:`CatalogError`."""
    problems: list[str] = []
    if not isinstance(doc, Mapping):
        raise CatalogError(source, ["the top level must be an object with 'schema' and 'tasks'"])
    if doc.get("schema") != SCHEMA:
        problems.append(f"schema must be {SCHEMA!r}, got {doc.get('schema')!r}")
    unknown = sorted(str(k) for k in set(doc) - {"schema", "tasks"})
    if unknown:
        problems.append(f"unknown top-level keys {unknown}")
    tasks = doc.get("tasks")
    if not isinstance(tasks, list):
        problems.append("'tasks' must be a list")
        tasks = []
    entries: list[CatalogEntry] = []
    seen: dict[str, int] = {}
    for i, t in enumerate(tasks):
        where = f"tasks[{i}]"
        if not isinstance(t, Mapping):
            problems.append(f"{where}: not an object")
            continue
        tid = t.get("task_id")
        if isinstance(tid, str) and tid:
            where = f"tasks[{i}] ({tid})"
        bad = len(problems)
        unknown = sorted(str(k) for k in set(t) - set(ENTRY_KEYS))
        if unknown:
            problems.append(f"{where}: unknown keys {unknown} (known: {list(ENTRY_KEYS)})")
        missing = [k for k in ("task_id", "repo", "commit") if not isinstance(t.get(k), str) or not t[k].strip()]
        if missing:
            problems.append(f"{where}: missing {missing}")
        if isinstance(tid, str) and tid and not TASK_ID_RE.fullmatch(tid):
            problems.append(f"{where}: task_id must be [A-Za-z0-9][A-Za-z0-9_.-], up to 128 chars")
        repo = t.get("repo")
        if isinstance(repo, str) and repo.strip().startswith("-"):
            problems.append(f"{where}: repo must not start with '-'")
        commit = t.get("commit")
        if isinstance(commit, str) and commit.strip() and not COMMIT_RE.fullmatch(commit):
            problems.append(f"{where}: commit must be a full 40-hex lower-case SHA, got {commit!r} "
                            "(no branch, tag or short SHA: the catalog must pin the content)")
        raw_path = t.get("path", "")
        path = None
        if raw_path is None:
            path = ""
        elif not isinstance(raw_path, str):
            problems.append(f"{where}: path must be a string")
        else:
            path = _norm_path(raw_path)
            if path is None:
                problems.append(f"{where}: path must be relative inside the repository "
                                f"(no '..', no leading '/'), got {raw_path!r}")
        if isinstance(tid, str) and tid:
            if tid in seen:
                problems.append(f"{where}: duplicate task_id {tid!r} (first at tasks[{seen[tid]}])")
            else:
                seen[tid] = i
        if len(problems) == bad:
            entries.append(CatalogEntry(task_id=tid, repo=repo.strip(), commit=commit, path=path or ""))
    if problems:
        raise CatalogError(source, problems)
    return entries


def load_catalog(path: str | os.PathLike[str]) -> list[CatalogEntry]:
    """Read and check a ``yeto-task-catalog/1`` file (YAML or JSON)."""
    p = Path(path).expanduser()
    try:
        doc = yaml.safe_load(p.read_text())
    except (OSError, yaml.YAMLError) as exc:
        raise CatalogError(p, [f"cannot read: {exc}"]) from exc
    return parse_catalog(doc, source=p)


# ------------------------------------------------------------------ fetching

_cache_locks: dict[str, threading.Lock] = {}
_cache_locks_guard = threading.Lock()


def _cache_lock(path: Path) -> threading.Lock:
    with _cache_locks_guard:
        return _cache_locks.setdefault(str(path), threading.Lock())


def mirror_path(cache_root: Path, repo: str) -> Path:
    """The bare mirror of ``repo`` under ``cache_root``."""
    return Path(cache_root) / f"{hashlib.sha256(repo.encode()).hexdigest()[:24]}.git"


def _git_env() -> dict[str, str]:
    return {**os.environ, "GIT_TERMINAL_PROMPT": "0"}


def _write_git(mirror: Path | None = None) -> list[str]:
    """``git`` for a command that writes the mirror, with automatic gc off.

    Exports read the mirror without the lock (:func:`fetch_task`), so no write may delete
    an object another thread is reading: ``gc.auto=0`` keeps a clone or fetch from
    repacking and pruning behind its back (``-c`` reaches the git processes it starts
    itself through ``GIT_CONFIG_PARAMETERS``). A fetch only adds objects and refs, and
    ``--prune`` drops refs, not objects, so the mirror the exports read only grows -- as
    this cache did before, having no gc of its own either.
    """
    return ["git", "-c", "gc.auto=0", *(["-C", str(mirror)] if mirror is not None else [])]


def _run(git: GitFn, argv: list[str], what: str, **kw: Any) -> subprocess.CompletedProcess:
    kw.setdefault("capture_output", True)
    try:
        r = git(argv, check=False, env=_git_env(), **kw)
    except OSError as exc:  # no git binary
        raise WarmupInfraError(f"{what}: cannot run git: {exc}") from exc
    return r


def _fail(r: subprocess.CompletedProcess, what: str) -> WarmupInfraError:
    err = r.stderr.decode(errors="replace") if isinstance(r.stderr, bytes) else str(r.stderr or "")
    return WarmupInfraError(f"{what} failed (exit {r.returncode}): {err.strip()[-800:]}")


def _has_commit(git: GitFn, mirror: Path, commit: str) -> bool:
    r = _run(git, ["git", "-C", str(mirror), "cat-file", "-e", f"{commit}^{{commit}}"], "git cat-file")
    return r.returncode == 0


def _ensure_commit(entry: CatalogEntry, mirror: Path, git: GitFn) -> None:
    """Clone or update the mirror until it holds ``entry.commit``."""
    if not mirror.exists():
        mirror.parent.mkdir(parents=True, exist_ok=True)
        tmp = mirror.with_name(f"{mirror.name}.tmp-{uuid.uuid4().hex[:8]}")
        r = _run(git, [*_write_git(), "clone", "--mirror", "--quiet", "--", entry.repo, str(tmp)],
                 f"git clone {entry.repo}")
        if r.returncode != 0:
            shutil.rmtree(tmp, ignore_errors=True)
            raise _fail(r, f"git clone {entry.repo}")
        try:
            tmp.rename(mirror)
        except OSError:  # another process cloned it meanwhile
            shutil.rmtree(tmp, ignore_errors=True)
    elif _has_commit(git, mirror, entry.commit):
        return
    else:
        r = _run(git, [*_write_git(mirror), "fetch", "--quiet", "--prune", "origin"],
                 f"git fetch {entry.repo}")
        if r.returncode != 0:
            raise _fail(r, f"git fetch {entry.repo}")
    if _has_commit(git, mirror, entry.commit):
        return
    # Not on any ref (a force-pushed branch, a PR head): servers that allow fetching a
    # reachable SHA still serve it.
    _run(git, [*_write_git(mirror), "fetch", "--quiet", "origin", entry.commit], f"git fetch {entry.commit}")
    if not _has_commit(git, mirror, entry.commit):
        raise TaskDefinitionError("B1", f"commit {entry.commit} of task {entry.task_id} is not in {entry.repo}")


def _repo_path(entry: CatalogEntry, rel: str, bank_env: str | None) -> str:
    """The repository path of ``rel``, a path inside the staged task."""
    head, _, rest = rel.partition("/")
    if bank_env and head == REPO_ENVIRONMENT:
        return f"{bank_env}/{rest}"
    return f"{entry.path}/{rel}" if entry.path else rel


def _bank_environment(git: GitFn, mirror: Path, entry: CatalogEntry) -> str | None:
    """The nearest ``environment/`` above the task directory at the commit, if any."""
    parts = entry.path.split("/") if entry.path else []
    for depth in range(len(parts) - 1, -1, -1):
        candidate = "/".join(parts[:depth] + ["environment"])
        if _is_tree(git, mirror, f"{entry.commit}:{candidate}"):
            return candidate
    return None


def _is_tree(git: GitFn, mirror: Path, tree: str) -> bool:
    r = _run(git, ["git", "-C", str(mirror), "cat-file", "-t", tree], "git cat-file", text=True)
    return r.returncode == 0 and (r.stdout or "").strip() == "tree"


def _export(git: GitFn, mirror: Path, tree: str, dest: Path, tar: Path, what: str) -> None:
    """Extract ``tree`` (``<commit>:<dir>``) into ``dest`` through ``git archive``."""
    r = _run(git, ["git", "-C", str(mirror), "archive", "--format=tar", f"--output={tar}", tree], "git archive")
    if r.returncode != 0:
        raise _fail(r, f"git archive {what}")
    dest.mkdir()
    with tarfile.open(tar) as tf:
        tf.extractall(dest, filter="tar")  # symlinks kept as committed
    tar.unlink()


def _uses_lfs(git: GitFn, mirror: Path, entry: CatalogEntry, exported: Path) -> bool:
    """A ``.gitattributes`` on the way to (or inside) the exported directories routes files to LFS."""
    texts: list[str] = []
    parts = entry.path.split("/") if entry.path else []
    for depth in range(len(parts)):  # the root and every ancestor above the task directory
        rel = "/".join(parts[:depth] + [".gitattributes"])
        r = _run(git, ["git", "-C", str(mirror), "show", f"{entry.commit}:{rel}"], "git show", text=True)
        if r.returncode == 0:
            texts.append(r.stdout or "")
    texts += [p.read_text(errors="replace") for p in exported.rglob(".gitattributes") if p.is_file()]
    return any(re.search(r"(^|\s)filter=lfs(\s|$)", t, re.MULTILINE) for t in texts)


def _lfs_fetch(git: GitFn, mirror: Path, entry: CatalogEntry, bank_env: str | None) -> None:
    """Bring the export's LFS objects into the mirror (it writes it: hold the lock)."""
    r = _run(git, ["git", "lfs", "version"], "git lfs version")
    if r.returncode != 0:
        raise WarmupInfraError(f"task {entry.task_id} uses Git LFS but git-lfs is not available on this machine "
                               "(install git-lfs and run `git lfs install`)")
    include = ["--include", f"{entry.path}/**,{bank_env or 'environment'}/**"] if entry.path else []
    r = _run(git, [*_write_git(mirror), "lfs", "fetch", "origin", entry.commit, *include], "git lfs fetch")
    if r.returncode != 0:
        raise _fail(r, f"git lfs fetch {entry.repo}")


def _lfs_smudge(git: GitFn, mirror: Path, entry: CatalogEntry, exported: Path,
                bank_env: str | None) -> None:
    """Replace the LFS pointer files of the export by their content.

    Only reads the mirror: :func:`_lfs_fetch` put every object this export needs in its
    LFS store first, so this runs outside the lock, beside another task's export.
    """
    for f in sorted(exported.rglob("*")):
        if not f.is_file() or f.is_symlink():
            continue
        with f.open("rb") as fh:
            if fh.read(len(LFS_POINTER)) != LFS_POINTER:
                continue
        out = f.with_name(f".{f.name}.lfs-{uuid.uuid4().hex[:8]}")
        with f.open("rb") as src, out.open("wb") as dst:
            r = _run(git, ["git", "-C", str(mirror), "lfs", "smudge", "--",
                           _repo_path(entry, f.relative_to(exported).as_posix(), bank_env)],
                     "git lfs smudge", capture_output=False, stdin=src, stdout=dst, stderr=subprocess.PIPE)
        if r.returncode != 0:
            out.unlink(missing_ok=True)
            raise _fail(r, f"git lfs smudge {f.relative_to(exported)}")
        out.replace(f)


def fetch_task(entry: CatalogEntry, stage_root: Path, *, cache_root: Path, git: GitFn = subprocess.run) -> Path:
    """Export the task directory of ``entry`` at its commit to ``<stage_root>/<task_id>``.

    The repository's bare mirror under ``cache_root`` is cloned once, fetched only when
    the commit is missing from it, and the export replaces an older copy atomically
    (a temporary directory renamed into place). Only the commands that write the mirror
    hold the per-repository lock, so tasks of one repository clone or fetch one at a time
    but export (and smudge) at once (module doc). When ``path`` is not the root, the
    bank's ``environment/`` (shared image archives, manifests and checksum lists) is
    exported too, to ``<stage_root>/<task_id>/.repo-environment/`` (module doc). LFS
    files of both are fetched when a ``.gitattributes`` routes files to LFS. ``git`` is called like
    :func:`subprocess.run`. Raises :class:`WarmupInfraError` when git, the network or
    the credentials fail (the next run retries) and ``TaskDefinitionError("B1")``
    when the commit or the task directory does not exist in the repository.
    """
    stage_root, cache_root = Path(stage_root), Path(cache_root)
    mirror = mirror_path(cache_root, entry.repo)
    with _cache_lock(mirror):  # the commands that write the mirror, one at a time per repository
        _ensure_commit(entry, mirror, git)
    tree = f"{entry.commit}:{entry.path}" if entry.path else f"{entry.commit}^{{tree}}"
    if not _is_tree(git, mirror, tree):
        if not _has_commit(git, mirror, entry.commit):
            # The commit was in the mirror a moment ago (``_ensure_commit``) and nothing yeto
            # runs deletes an object (``_write_git``): something outside it did. Infra, not a
            # verdict on the task -- the next run fetches or clones the mirror again.
            raise WarmupInfraError(f"catalog cache {mirror} lost commit {entry.commit} of task "
                                   f"{entry.task_id} after fetching it (an outside `git gc`?)")
        raise TaskDefinitionError("B1", f"task {entry.task_id}: no directory {entry.path!r} at commit "
                                        f"{entry.commit} of {entry.repo}")
    stage_root.mkdir(parents=True, exist_ok=True)
    tag = uuid.uuid4().hex[:8]
    tmp = stage_root / f".{entry.task_id}.tmp-{tag}"
    tar = stage_root / f".{entry.task_id}.tmp-{tag}.tar"
    try:
        _export(git, mirror, tree, tmp, tar, entry.commit)
        bank_env = _bank_environment(git, mirror, entry)
        if bank_env:
            if (tmp / REPO_ENVIRONMENT).exists():
                raise TaskDefinitionError("B1", f"task {entry.task_id}: {entry.path}/{REPO_ENVIRONMENT} is "
                                                "reserved for the bank's environment/")
            _export(git, mirror, f"{entry.commit}:{bank_env}", tmp / REPO_ENVIRONMENT, tar,
                    f"{entry.commit}:{bank_env}")
        if _uses_lfs(git, mirror, entry, tmp):
            with _cache_lock(mirror):  # git lfs fetch writes the mirror's LFS store
                _lfs_fetch(git, mirror, entry, bank_env)
            _lfs_smudge(git, mirror, entry, tmp, bank_env)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        tar.unlink(missing_ok=True)
        raise
    target = stage_root / entry.task_id
    old = stage_root / f".{entry.task_id}.old-{tag}"
    if target.exists() or target.is_symlink():
        target.rename(old)
    tmp.rename(target)
    shutil.rmtree(old, ignore_errors=True)
    return target
