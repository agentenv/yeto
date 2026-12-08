"""Task catalog (``yeto-task-catalog/1``) parsing and fetching tasks at their commits."""

from __future__ import annotations

import json
import subprocess
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from yeto.sandbox.agentenv_types import (
    CatalogEntry,
    TaskDefinitionError,
    WarmupInfraError,
)
from yeto.sandbox.catalog import (
    REPO_ENVIRONMENT,
    CatalogError,
    fetch_task,
    load_catalog,
    mirror_path,
)

SHA = "0123456789abcdef0123456789abcdef01234567"


def _no_git(*a, **k):
    raise AssertionError(f"git must not be called: {a}")


# ------------------------------------------------------------------ catalog


def test_catalog_yaml_and_json(tmp_path):
    y = tmp_path / "c.yaml"
    y.write_text(f"schema: yeto-task-catalog/1\ntasks:\n"
                 f"  - {{task_id: t1, repo: https://x/r.git, commit: {SHA}, path: tasks/t1/}}\n"
                 f"  - {{task_id: t2, repo: https://x/r.git, commit: {SHA}}}\n")
    assert load_catalog(y) == [CatalogEntry("t1", "https://x/r.git", SHA, "tasks/t1"),
                               CatalogEntry("t2", "https://x/r.git", SHA, "")]
    j = tmp_path / "c.json"
    j.write_text(json.dumps({"schema": "yeto-task-catalog/1",
                             "tasks": [{"task_id": "a.b-1", "repo": "/srv/r", "commit": SHA, "path": "./x"}]}))
    assert load_catalog(j) == [CatalogEntry("a.b-1", "/srv/r", SHA, "x")]


def test_catalog_reports_every_problem_at_once_without_git(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "run", _no_git)
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"schema": "yeto-task-catalog/1", "tasks": [
        {"task_id": "t1", "repo": "r", "commit": SHA},
        {"task_id": "t1", "repo": "r", "commit": SHA},                 # duplicate
        {"task_id": "t2", "commit": SHA},                             # missing repo
        {"task_id": "t3", "repo": "r", "commit": "main"},             # branch name
        {"task_id": "t4", "repo": "r", "commit": SHA[:12]},           # short SHA
        {"task_id": "t5", "repo": "r", "commit": SHA.upper()},        # not lower case
        {"task_id": "bad/id", "repo": "r", "commit": SHA},            # illegal task_id
        {"task_id": "t6", "repo": "r", "commit": SHA, "path": "../x"},
        {"task_id": "t7", "repo": "r", "commit": SHA, "path": "/abs"},
        {"task_id": "t8", "repo": "r", "commit": SHA, "branch": "x"},  # unknown key
    ]}))
    with pytest.raises(CatalogError) as ei:
        load_catalog(p)
    text = "\n".join(ei.value.problems)
    assert len(ei.value.problems) == 9
    assert "duplicate task_id 't1'" in text
    assert "tasks[2] (t2): missing ['repo']" in text
    for tid in ("t3", "t4", "t5"):
        assert f"({tid}): commit must be a full 40-hex" in text
    assert "(bad/id): task_id must be" in text
    assert "(t6): path must be relative" in text and "(t7): path must be relative" in text
    assert "(t8): unknown keys ['branch']" in text


def test_catalog_schema_and_shape(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("schema: other\ntasks: {}\nextra: 1\n")
    with pytest.raises(CatalogError) as ei:
        load_catalog(p)
    assert len(ei.value.problems) == 3


# ------------------------------------------------------------------ fetching


def _sh(cwd: Path, *argv: str) -> str:
    return subprocess.run(["git", "-C", str(cwd), *argv], check=True, capture_output=True, text=True,
                          env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
                               "GIT_COMMITTER_EMAIL": "t@t", "HOME": str(cwd), "PATH": "/usr/bin:/bin:"
                               "/opt/homebrew/bin:/usr/local/bin"}).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "origin"
    (r / "tasks" / "t1" / "tests").mkdir(parents=True)
    _sh(tmp_path, "init", "-q", "-b", "main", str(r))
    (r / "tasks" / "t1" / "task.toml").write_text("v = 1\n")
    (r / "tasks" / "t1" / "tests" / "test.sh").write_text("echo ok\n")
    (r / "README").write_text("root\n")
    _sh(r, "add", "-A")
    _sh(r, "commit", "-qm", "one")
    first = _sh(r, "rev-parse", "HEAD")
    (r / "tasks" / "t1" / "task.toml").write_text("v = 2\n")
    (r / "tasks" / "t1" / "new.txt").write_text("later\n")
    _sh(r, "add", "-A")
    _sh(r, "commit", "-qm", "two")  # the default branch moved past the pinned commit
    return {"dir": r, "first": first, "second": _sh(r, "rev-parse", "HEAD")}


class Recorder:
    def __init__(self):
        self.calls: list[list[str]] = []

    def __call__(self, argv, **kw):
        self.calls.append(list(argv))
        return subprocess.run(argv, **kw)  # noqa: PLW1510 - the caller passes check

    def ran(self, word: str) -> int:
        return sum(1 for c in self.calls if word in c)


def test_fetch_gets_the_pinned_commit_and_reuses_the_cache(tmp_path, repo):
    git = Recorder()
    entry = CatalogEntry("t1", str(repo["dir"]), repo["first"], "tasks/t1")
    out = fetch_task(entry, tmp_path / "stage", cache_root=tmp_path / "cache", git=git)
    assert out == tmp_path / "stage" / "t1"
    assert (out / "task.toml").read_text() == "v = 1\n"
    assert (out / "tests" / "test.sh").read_text() == "echo ok\n"
    assert not (out / "new.txt").exists() and not (out / "README").exists()
    assert git.ran("clone") == 1
    (out / "stray").write_text("x")
    git.calls.clear()
    out = fetch_task(entry, tmp_path / "stage", cache_root=tmp_path / "cache", git=git)
    assert git.ran("clone") == 0 and git.ran("fetch") == 0  # the commit is already in the mirror
    assert not (out / "stray").exists()  # the old copy is replaced, not merged
    assert sorted(p.name for p in (tmp_path / "stage").iterdir()) == ["t1"]  # no temporaries left


def test_fetch_updates_the_mirror_for_a_newer_commit(tmp_path, repo):
    git = Recorder()
    first = CatalogEntry("t1", str(repo["dir"]), repo["first"], "tasks/t1")
    fetch_task(first, tmp_path / "stage", cache_root=tmp_path / "cache", git=git)
    (repo["dir"] / "tasks" / "t1" / "task.toml").write_text("v = 3\n")
    _sh(repo["dir"], "commit", "-qam", "three")
    third = CatalogEntry("t1", str(repo["dir"]), _sh(repo["dir"], "rev-parse", "HEAD"), "tasks/t1")
    git.calls.clear()
    out = fetch_task(third, tmp_path / "stage", cache_root=tmp_path / "cache", git=git)
    assert git.ran("clone") == 0 and git.ran("fetch") == 1
    assert (out / "task.toml").read_text() == "v = 3\n"


def test_fetch_repository_root(tmp_path, repo):
    entry = CatalogEntry("whole", str(repo["dir"]), repo["second"])
    out = fetch_task(entry, tmp_path / "stage", cache_root=tmp_path / "cache")
    assert (out / "README").read_text() == "root\n"
    assert (out / "tasks" / "t1" / "new.txt").is_file()


def test_missing_commit_or_path_is_a_definition_error(tmp_path, repo):
    gone = CatalogEntry("t1", str(repo["dir"]), "f" * 40, "tasks/t1")
    with pytest.raises(TaskDefinitionError) as ei:
        fetch_task(gone, tmp_path / "stage", cache_root=tmp_path / "cache")
    assert ei.value.item == "B1"
    nopath = CatalogEntry("t1", str(repo["dir"]), repo["first"], "tasks/nope")
    with pytest.raises(TaskDefinitionError) as ei:
        fetch_task(nopath, tmp_path / "stage", cache_root=tmp_path / "cache")
    assert ei.value.item == "B1"
    assert not (tmp_path / "stage" / "t1").exists()


def test_unreachable_repository_is_an_infra_error(tmp_path):
    entry = CatalogEntry("t1", str(tmp_path / "no-such-repo"), SHA)
    with pytest.raises(WarmupInfraError):
        fetch_task(entry, tmp_path / "stage", cache_root=tmp_path / "cache")
    assert not any((tmp_path / "cache").iterdir())  # no half clone left behind


def test_git_runs_without_prompting(tmp_path, repo):
    seen = []

    def git(argv, **kw):
        seen.append(kw["env"].get("GIT_TERMINAL_PROMPT"))
        return subprocess.run(argv, **kw)  # noqa: PLW1510 - the caller passes check

    fetch_task(CatalogEntry("t1", str(repo["dir"]), repo["first"], "tasks/t1"), tmp_path / "s",
               cache_root=tmp_path / "c", git=git)
    assert seen and set(seen) == {"0"}


def _lfs_repo(tmp_path, repo):
    r = repo["dir"]
    (r / ".gitattributes").write_text("*.bin filter=lfs diff=lfs merge=lfs -text\n")
    (r / "tasks" / "t1" / "big.bin").write_bytes(
        b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 3\n")
    _sh(r, "add", "-A")
    _sh(r, "commit", "-qm", "lfs")
    return CatalogEntry("t1", str(r), _sh(r, "rev-parse", "HEAD"), "tasks/t1")


def test_lfs_without_git_lfs_is_an_infra_error(tmp_path, repo):
    entry = _lfs_repo(tmp_path, repo)

    def git(argv, **kw):
        if argv[1:3] == ["lfs", "version"]:
            return subprocess.CompletedProcess(argv, 1, "", "git: 'lfs' is not a git command")
        return subprocess.run(argv, **kw)  # noqa: PLW1510 - the caller passes check

    with pytest.raises(WarmupInfraError, match="git-lfs is not available"):
        fetch_task(entry, tmp_path / "stage", cache_root=tmp_path / "cache", git=git)
    assert not (tmp_path / "stage" / "t1").exists()


def test_lfs_pointers_are_replaced_by_their_content(tmp_path, repo):
    entry = _lfs_repo(tmp_path, repo)
    lfs = []

    def git(argv, **kw):
        if "lfs" in argv:
            lfs.append(argv[argv.index("lfs") + 1])
            if lfs[-1] == "smudge":
                assert kw["stdin"].read().startswith(b"version https://git-lfs")
                kw["stdout"].write(b"BIG")
            return subprocess.CompletedProcess(argv, 0, b"", b"")
        return subprocess.run(argv, **kw)  # noqa: PLW1510 - the caller passes check

    out = fetch_task(entry, tmp_path / "stage", cache_root=tmp_path / "cache", git=git)
    assert lfs == ["version", "fetch", "smudge"]
    assert (out / "big.bin").read_bytes() == b"BIG"
    assert (out / "task.toml").read_text() == "v = 2\n"


def _add_root_environment(repo):
    r = repo["dir"]
    (r / "environment").mkdir()
    (r / "environment" / "manifest.md").write_text("sha256 ...\n")
    (r / "environment" / "img.tar.gz.part-aa").write_bytes(b"part")
    _sh(r, "add", "-A")
    _sh(r, "commit", "-qm", "archives")
    return _sh(r, "rev-parse", "HEAD")


def test_repository_root_environment_is_exported_beside_the_task(tmp_path, repo):
    sha = _add_root_environment(repo)
    out = fetch_task(CatalogEntry("t1", str(repo["dir"]), sha, "tasks/t1"), tmp_path / "stage",
                     cache_root=tmp_path / "cache")
    env = out / REPO_ENVIRONMENT
    assert (env / "manifest.md").read_text() == "sha256 ...\n"
    assert (env / "img.tar.gz.part-aa").read_bytes() == b"part"
    assert sorted(p.name for p in out.iterdir()) == [REPO_ENVIRONMENT, "new.txt", "task.toml", "tests"]
    # the repository root as the task: environment/ is already in it, nothing extra
    whole = fetch_task(CatalogEntry("whole", str(repo["dir"]), sha), tmp_path / "stage",
                       cache_root=tmp_path / "cache")
    assert (whole / "environment" / "manifest.md").is_file() and not (whole / REPO_ENVIRONMENT).exists()


def test_the_nearest_bank_environment_is_exported(tmp_path, repo):
    # A repository of several banks: <bank>/environment serves <bank>/tasks/<id>.
    _add_root_environment(repo)
    r = repo["dir"]
    (r / "bank-a" / "tasks" / "t2").mkdir(parents=True)
    (r / "bank-a" / "tasks" / "t2" / "task.toml").write_text("v = 1\n")
    (r / "bank-a" / "environment").mkdir()
    (r / "bank-a" / "environment" / "image-archives.sha256").write_text("bank a\n")
    _sh(r, "add", "-A")
    _sh(r, "commit", "-qm", "bank a")
    sha = _sh(r, "rev-parse", "HEAD")
    out = fetch_task(CatalogEntry("t2", str(r), sha, "bank-a/tasks/t2"), tmp_path / "stage",
                     cache_root=tmp_path / "cache")
    assert sorted(p.name for p in (out / REPO_ENVIRONMENT).iterdir()) == ["image-archives.sha256"]
    # a task outside any bank still gets the repository root's
    out = fetch_task(CatalogEntry("t1", str(r), sha, "tasks/t1"), tmp_path / "stage",
                     cache_root=tmp_path / "cache")
    assert (out / REPO_ENVIRONMENT / "manifest.md").is_file()


def test_no_root_environment_no_extra_directory(tmp_path, repo):
    out = fetch_task(CatalogEntry("t1", str(repo["dir"]), repo["second"], "tasks/t1"), tmp_path / "stage",
                     cache_root=tmp_path / "cache")
    assert not (out / REPO_ENVIRONMENT).exists()


def test_lfs_covers_the_root_environment(tmp_path, repo):
    _add_root_environment(repo)
    r = repo["dir"]
    # A machine with git-lfs installed would clean the files into real pointers on add;
    # this repository keeps them as written.
    for key, value in (("filter.lfs.clean", "cat"), ("filter.lfs.smudge", "cat"),
                       ("filter.lfs.process", ""), ("filter.lfs.required", "false")):
        _sh(r, "config", key, value)
    (r / ".gitattributes").write_text("*.part-* filter=lfs diff=lfs merge=lfs -text\n")
    (r / "environment" / "img.tar.gz.part-ab").write_bytes(
        b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 3\n")
    _sh(r, "add", "-A")
    _sh(r, "commit", "-qm", "lfs archive")
    entry = CatalogEntry("t1", str(r), _sh(r, "rev-parse", "HEAD"), "tasks/t1")
    calls = []

    def git(argv, **kw):
        if "lfs" in argv:
            calls.append(argv[argv.index("lfs") + 1:])
            if calls[-1][0] == "smudge":
                kw["stdout"].write(b"ARC")
            return subprocess.CompletedProcess(argv, 0, b"", b"")
        return subprocess.run(argv, **kw)  # noqa: PLW1510 - the caller passes check

    out = fetch_task(entry, tmp_path / "stage", cache_root=tmp_path / "cache", git=git)
    assert ["fetch", "origin", entry.commit, "--include", "tasks/t1/**,environment/**"] in calls
    assert ["smudge", "--", "environment/img.tar.gz.part-ab"] in calls  # the repository path, for attributes
    assert (out / REPO_ENVIRONMENT / "img.tar.gz.part-ab").read_bytes() == b"ARC"
    assert (out / REPO_ENVIRONMENT / "img.tar.gz.part-aa").read_bytes() == b"part"  # not a pointer: untouched


def test_mirror_is_keyed_by_url(tmp_path):
    assert mirror_path(tmp_path, "https://a/r.git") != mirror_path(tmp_path, "https://b/r.git")
    assert mirror_path(tmp_path, "https://a/r.git").suffix == ".git"


# ------------------------------------------------------------------ concurrency


class FakeGit:
    """Enough of git for :func:`fetch_task`, watching what runs beside what.

    Each command that writes the mirror (clone, fetch) counts itself while it runs, so
    ``peak_writers`` says whether two of them ever overlapped. Each ``git archive`` waits
    at ``barrier``, so two tasks of one repository finish only if they export at the same
    time: with the export under the per-repository lock the first would hold the barrier
    until it times out.
    """

    def __init__(self, tar: bytes, *, task_path: str, parties: int = 2) -> None:
        self.tar, self.task_path = tar, task_path
        self.barrier = threading.Barrier(parties)
        self.lock = threading.Lock()
        self.present: set[str] = set()  # the commits the mirror holds
        self.writers = self.peak_writers = 0
        self.calls: list[list[str]] = []

    def __call__(self, argv, **kw):
        argv = list(argv)
        with self.lock:
            self.calls.append(argv)
        if "clone" in argv:
            return self._writing(argv, lambda: Path(argv[-1]).mkdir(parents=True))
        if "fetch" in argv:  # `fetch --prune origin` brings no commit; `fetch origin <sha>` does
            sha = argv[-1] if len(argv[-1]) == 40 else None
            return self._writing(argv, lambda: self.present.add(sha) if sha else None)
        if "cat-file" in argv:
            if "-e" in argv:
                return self._out(argv, 0 if argv[-1].partition("^")[0] in self.present else 1)
            return self._out(argv, 0, "tree\n") if argv[-1].endswith(f":{self.task_path}") else self._out(argv, 1)
        if "archive" in argv:
            self.barrier.wait(timeout=20)  # both exports of the repository, at once
            out = next(a for a in argv if a.startswith("--output="))
            Path(out[len("--output="):]).write_bytes(self.tar)
            return self._out(argv, 0)
        if "show" in argv:
            return self._out(argv, 1)  # no .gitattributes anywhere: nothing goes through LFS
        raise AssertionError(f"unexpected git command: {argv}")

    def _writing(self, argv, do):
        with self.lock:
            self.writers += 1
            self.peak_writers = max(self.peak_writers, self.writers)
        try:
            time.sleep(0.05)  # long enough that an unlocked second writer would be seen
            with self.lock:
                do()
        finally:
            with self.lock:
                self.writers -= 1
        return self._out(argv, 0)

    @staticmethod
    def _out(argv, code, stdout=""):
        return subprocess.CompletedProcess(argv, code, stdout, "")

    def ran(self, word: str) -> int:
        return sum(1 for c in self.calls if word in c)


def _one_file_tar(tmp_path: Path) -> bytes:
    src = tmp_path / "export-src"
    src.mkdir()
    (src / "task.toml").write_text("v = 1\n")
    out = tmp_path / "export.tar"
    with tarfile.open(out, "w") as tf:
        tf.add(src / "task.toml", arcname="task.toml")
    return out.read_bytes()


def test_two_tasks_of_one_repository_export_at_once_but_write_the_mirror_in_turn(tmp_path):
    """The per-repository lock covers the mirror's writes only: tasks of one repository
    clone and fetch one at a time (they share the mirror) but export at the same time --
    an export of a task bank's GB-sized archives is most of a fetch, and used to queue."""
    repo = "https://git.example/bank.git"
    git = FakeGit(_one_file_tar(tmp_path), task_path="tasks/t1")
    entries = [CatalogEntry(f"t{i}", repo, str(i) * 40, "tasks/t1") for i in (1, 2)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(fetch_task, e, tmp_path / "stage", cache_root=tmp_path / "cache", git=git)
                   for e in entries]
        out = [f.result(timeout=60) for f in futures]
    assert [p.name for p in out] == ["t1", "t2"]
    assert all((p / "task.toml").read_text() == "v = 1\n" for p in out)
    assert git.peak_writers == 1, "a clone or fetch of one mirror must still run alone"
    assert git.ran("clone") == 1, "the mirror is cloned once and reused"
    assert git.ran("archive") == 2
    assert all("gc.auto=0" in c for c in git.calls if "clone" in c or "fetch" in c), \
        "a write must not gc the mirror an export is reading outside the lock"


def test_a_commit_that_vanishes_from_the_mirror_is_infra_not_the_tasks_fault(tmp_path):
    """Nothing yeto runs deletes a mirror object, but an outside ``git gc`` could: the
    export then fails as infra (retried), not as a B1 verdict recorded against the task."""
    git = FakeGit(_one_file_tar(tmp_path), task_path="tasks/none", parties=1)
    entry = CatalogEntry("t1", "https://git.example/bank.git", "1" * 40, "tasks/t1")

    def forgetful(argv, **kw):
        if "cat-file" in argv and "-t" in argv:
            git.present.clear()  # gone by the time the export, outside the lock, looks
        return git(argv, **kw)

    with pytest.raises(WarmupInfraError, match="lost commit"):
        fetch_task(entry, tmp_path / "stage", cache_root=tmp_path / "cache", git=forgetful)
    assert git.ran("archive") == 0
