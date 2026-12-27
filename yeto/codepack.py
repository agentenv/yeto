"""Run code packs (development mode).

A code pack fixes the code of one run. The launcher makes it once, at the first
start of the run, from the local git work tree:

* ``commit``: ``git rev-parse HEAD``;
* the dirty patch: ``git diff --binary --cached HEAD`` over a temporary index that
  holds every tracked and every untracked, not ignored file (the real index is not
  touched); ``patch_sha`` is its sha256, ``dirty`` is true when it is not empty;
* a deterministic tar of the resulting tree (sorted entries, zero times and owners,
  modes reduced to 0644/0755), with :data:`PACK_INFO` as the first entry;
* ``digest``: the sha256 of the tar bytes.

The tar is uploaded to the run's checkpoint store under ``code_packs/<digest>.tar``
and recorded in the run manifest. Every later start of the run (resume, island
replacement, re-JOIN) takes the same pack from the manifest, unpacks it into a local
cache and uses that directory as the island workdir. The island checks the unpacked
tree against the digest before it starts (:func:`verify_tree`) and refuses to start
on a mismatch. The pack changes only through :func:`upgrade_record` (explicit
upgrade): it requires an equal semantic hash and appends "pack A -> pack B" to the
manifest record.

Release mode: the code is a layer of the island image
(``scripts/build_yeto_release_image.sh``); the image digest is the pack digest and
nothing is uploaded (:func:`release_pack`). The island checks its tree against the
image's release manifest (:func:`verify_release_tree`); the registry pull by digest
checks the image itself.

Storage backends are pluggable (:func:`register_pack_store`); this module holds the
neutral core and a directory backend. Cloud backends live with their cloud code.
"""

from __future__ import annotations

import argparse
import fnmatch
import functools
import hashlib
import io
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable, Mapping, Protocol

CODE_PACK_MODE_GIT_PATCH = "git-patch"
CODE_PACK_MODE_RELEASE = "release"
CODE_PACK_MODES = (CODE_PACK_MODE_GIT_PATCH, CODE_PACK_MODE_RELEASE)
# Written into the release image layer by scripts/build_yeto_release_image.sh.
RELEASE_MANIFEST = "/opt/yeto/release-manifest.json"
RELEASE_SCHEMA = "yeto-release-v1"
PACK_INFO = "CODEPACK.json"
PACK_DIR = "code_packs"
PACK_FORMAT = 1
# Never packed: the same paths the Modal workdir mount drops, plus Python caches.
PACK_EXCLUDE = (".git", ".venv", ".claude", "syncer/target", "RLinf-main",
                "**/__pycache__", "**/*.pyc")


class CodePackError(RuntimeError):
    """A pack cannot be made, found, or does not match its digest."""


# ---------------------------------------------------------------------------
# pack record
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CodePack:
    """What the run manifest records for one pack. A release pack has no commit on
    the launcher side (the island reads it from the image's release manifest), no
    patch, and the image reference as ``pack_uri``."""

    commit: str | None
    dirty: bool
    patch_sha: str
    digest: str
    pack_uri: str | None = None
    mode: str = CODE_PACK_MODE_GIT_PATCH
    upgrades: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def record(self) -> dict[str, Any]:
        out = asdict(self)
        out["upgrades"] = [dict(u) for u in self.upgrades]
        return out

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> "CodePack":
        if record.get("mode") not in CODE_PACK_MODES:
            raise CodePackError(f"code pack mode {record.get('mode')!r} is not one of {CODE_PACK_MODES}")
        commit = record.get("commit")
        return cls(commit=None if commit is None else str(commit), dirty=bool(record["dirty"]),
                   patch_sha=str(record["patch_sha"]), digest=str(record["digest"]),
                   pack_uri=record.get("pack_uri"), mode=str(record["mode"]),
                   upgrades=tuple(dict(u) for u in record.get("upgrades") or ()))


# ---------------------------------------------------------------------------
# building
# ---------------------------------------------------------------------------
def _git(repo: Path, *argv: str, env: Mapping[str, str] | None = None) -> bytes:
    try:
        return subprocess.run(["git", *argv], cwd=repo, check=True, capture_output=True,
                              env=None if env is None else {**os.environ, **env}).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        detail = getattr(e, "stderr", b"") or b""
        raise CodePackError(f"git {' '.join(argv)} failed in {repo}: "
                            f"{detail.decode(errors='replace').strip() or e}") from e


def _excluded(path: str) -> bool:
    parts = PurePosixPath(path).parts
    for pattern in PACK_EXCLUDE:
        if pattern.startswith("**/"):
            leaf = pattern[3:]
            if any(fnmatch.fnmatch(part, leaf) for part in parts):
                return True
        elif path == pattern or path.startswith(pattern + "/"):
            return True
    return False


def pack_file_list(repo: str | os.PathLike[str]) -> list[str]:
    """Tracked and untracked, not ignored files that exist now, sorted, minus
    :data:`PACK_EXCLUDE`."""

    raw = _git(Path(repo), "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    names = {name for name in raw.decode("utf-8").split("\0") if name}
    root = Path(repo)
    return sorted(n for n in names
                  if not _excluded(n) and ((root / n).is_symlink() or (root / n).is_file()))


def dirty_patch(repo: str | os.PathLike[str]) -> bytes:
    """``HEAD`` → work tree as one binary patch, untracked (not ignored) files
    included. Uses a temporary index; the repository index is not changed."""

    root = Path(repo)
    git_dir = Path(_git(root, "rev-parse", "--absolute-git-dir").decode().strip())
    with tempfile.TemporaryDirectory() as tmp:
        index = Path(tmp) / "index"
        if (git_dir / "index").is_file():
            # copy2 keeps the index mtime: git re-reads a file whose mtime is not older
            # than the index ("racily clean"); a fresh mtime on the copy would hide an
            # edit of the same size made in the same second as the last index write.
            shutil.copy2(git_dir / "index", index)
        env = {"GIT_INDEX_FILE": str(index)}
        _git(root, "add", "-A", "--", ".", env=env)
        return _git(root, "diff", "--binary", "--cached", "--no-color", "--no-ext-diff",
                    "HEAD", "--", ".", env=env)


def _tar_bytes(root: Path, files: Iterable[str], info: Mapping[str, Any] | None) -> bytes:
    """The deterministic tar of ``files`` under ``root``, :data:`PACK_INFO` first."""

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        def add(name: str, *, data: bytes | None = None, link: str | None = None,
                mode: int = 0o644) -> None:
            entry = tarfile.TarInfo(name)
            entry.mtime = 0
            entry.uid = entry.gid = 0
            entry.uname = entry.gname = ""
            entry.mode = mode
            if link is not None:
                entry.type = tarfile.SYMTYPE
                entry.linkname = link
                tar.addfile(entry)
            else:
                entry.size = len(data or b"")
                tar.addfile(entry, io.BytesIO(data or b""))

        if info is not None:
            add(PACK_INFO, data=(json.dumps(info, sort_keys=True, indent=1) + "\n").encode())
        for name in files:
            path = root / name
            if path.is_symlink():
                add(name, link=os.readlink(path), mode=0o777)
            else:
                executable = os.stat(path).st_mode & 0o111
                add(name, data=path.read_bytes(), mode=0o755 if executable else 0o644)
    return buf.getvalue()


def workdir_archive(root: Path) -> bytes:
    """Snapshot an arbitrary workdir, preserving an existing CodePack manifest."""
    root = root.expanduser().resolve(strict=True)
    if not root.is_dir():
        raise CodePackError(f"not a workdir: {root}")
    excluded = {".git", ".venv", "__pycache__", ".pytest_cache", ".env", "_yeto_code"}
    if (root / ".git").is_file() or (root / ".git" / "HEAD").is_file():
        files = [name for name in pack_file_list(root) if excluded.isdisjoint(Path(name).parts)]
    else:
        files = []
        for parent, dirs, names in os.walk(root):
            dirs[:] = sorted(set(dirs) - excluded)
            for name in [*names, *(d for d in dirs if Path(parent, d).is_symlink())]:
                rel = Path(parent, name).relative_to(root).as_posix()
                if name not in excluded and not _excluded(rel):
                    files.append(rel)
    for name in files:
        path = root / name
        if path.is_symlink():
            link = Path(os.readlink(path))
            if link.is_absolute() or ".." in link.parts or not path.resolve().is_relative_to(root):
                raise CodePackError(f"unsafe workdir symlink: {name}")
        elif not path.is_file():
            raise CodePackError(f"unsupported workdir entry: {name}")
    return _tar_bytes(root, sorted(files), None)


def build_pack(repo: str | os.PathLike[str]) -> tuple[CodePack, bytes]:
    """Make the pack of the work tree at ``repo``: ``(record without URI, tar bytes)``."""

    root = Path(repo)
    commit = _git(root, "rev-parse", "HEAD").decode().strip()
    patch = dirty_patch(root)
    files = pack_file_list(root)
    patch_sha = hashlib.sha256(patch).hexdigest()
    info = {"format": PACK_FORMAT, "mode": CODE_PACK_MODE_GIT_PATCH, "commit": commit,
            "dirty": bool(patch), "patch_sha": patch_sha, "files": files,
            "executables": _executables(root, files)}
    data = _tar_bytes(root, files, info)
    pack = CodePack(commit=commit, dirty=bool(patch), patch_sha=patch_sha,
                    digest=hashlib.sha256(data).hexdigest())
    return pack, data


# ---------------------------------------------------------------------------
# checking and unpacking
# ---------------------------------------------------------------------------
def read_pack_info(tree: str | os.PathLike[str]) -> dict[str, Any]:
    path = Path(tree) / PACK_INFO
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise CodePackError(f"{path}: no readable code pack info ({e})") from e


def tree_digest(tree: str | os.PathLike[str]) -> str:
    """Rebuild the tar from an unpacked tree (the files its :data:`PACK_INFO` lists)
    and return its sha256. A missing or changed listed file changes the digest."""

    root = Path(tree)
    info = read_pack_info(root)
    files = list(info.get("files") or [])
    missing = [n for n in files if not ((root / n).is_symlink() or (root / n).is_file())]
    if missing:
        raise CodePackError(f"{root}: {len(missing)} packed file(s) missing, e.g. {missing[0]}")
    return hashlib.sha256(_tar_bytes(root, files, info)).hexdigest()


def _executables(root: Path, files: Iterable[str]) -> list[str]:
    """The listed regular files with an executable bit (the pack records them as 0o755)."""
    return [n for n in files
            if not (root / n).is_symlink() and os.stat(root / n).st_mode & 0o111]


def restore_executables(tree: str | os.PathLike[str]) -> list[str]:
    """Set the executable bit again on the files the pack info lists as executable
    and returns the ones it changed. A transport may drop the bit: sky's workdir
    upload to a remote API server goes through a zip that the server unpacks
    without file modes (T-C1b). A pack without the list (older packs) is left alone."""
    root = Path(tree)
    fixed = []
    for name in read_pack_info(root).get("executables") or []:
        path = root / name
        if path.is_file() and not path.is_symlink():
            mode = os.stat(path).st_mode
            if not mode & 0o111:
                os.chmod(path, mode | 0o755)
                fixed.append(name)
    return fixed


def verify_tree(tree: str | os.PathLike[str], expected: str) -> str:
    """Refuse a tree whose rebuilt tar does not have the digest ``expected``
    (after :func:`restore_executables`: modes are part of the digest)."""

    restore_executables(tree)
    actual = tree_digest(tree)
    if actual != expected.lower():
        raise CodePackError(f"code pack digest mismatch: run manifest has {expected.lower()}, "
                            f"{tree} has {actual}")
    return actual


def _safe_member(member: tarfile.TarInfo) -> None:
    path = PurePosixPath(member.name)
    if path.is_absolute() or ".." in path.parts or not (member.isfile() or member.issym()):
        raise CodePackError(f"unsafe code pack entry {member.name!r}")
    if member.issym():
        target = PurePosixPath(member.linkname)
        if target.is_absolute() or ".." in (path.parent / target).parts:
            raise CodePackError(f"code pack symlink {member.name!r} leaves the tree")


# The pack's entries carry mtime 0 (a deterministic tar); an unpacked tree gets this
# time instead. sky zips a workdir it uploads to a remote API server, and ZIP refuses
# timestamps before 1980 ("ZIP does not support timestamps before 1980", T-C1b).
UNPACKED_MTIME = 946684800  # 2000-01-01T00:00:00Z


def _stamp_times(tree: Path) -> None:
    """Give every entry of ``tree`` :data:`UNPACKED_MTIME` (links themselves, not
    their targets). The digest covers names and bytes only, so it is unchanged."""
    for path in [tree, *tree.rglob("*")]:
        os.utime(path, (UNPACKED_MTIME, UNPACKED_MTIME), follow_symlinks=False)


def unpack(data: bytes, digest: str, cache_root: str | os.PathLike[str]) -> Path:
    """Check ``data`` against ``digest`` and unpack it to ``<cache_root>/<digest>``
    (reused when already there and intact; a tree unpacked before
    :data:`UNPACKED_MTIME` existed gets its times now). Returns the tree."""

    if hashlib.sha256(data).hexdigest() != digest.lower():
        raise CodePackError(f"downloaded code pack does not have digest {digest}")
    dest = Path(cache_root).expanduser() / digest.lower()
    if dest.is_dir():
        try:
            verify_tree(dest, digest)
            _stamp_times(dest)
            return dest
        except CodePackError:
            shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{digest[:12]}-", dir=dest.parent))
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tar:
            members = tar.getmembers()
            for member in members:
                _safe_member(member)
            tar.extractall(staging, members=members, filter="tar")
        _stamp_times(staging)
        verify_tree(staging, digest)
        try:
            staging.rename(dest)
        except OSError:
            # another process (a second launch from the same checkout) unpacked the
            # same digest first: keep its tree when it is intact
            if not dest.is_dir():
                raise
            verify_tree(dest, digest)
            shutil.rmtree(staging, ignore_errors=True)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return dest


# ---------------------------------------------------------------------------
# storage
# ---------------------------------------------------------------------------
class PackStore(Protocol):
    def put(self, digest: str, data: bytes) -> str:
        """Store the pack; return its URI."""

    def get(self, uri: str) -> bytes:
        """Return the bytes stored at ``uri``."""


class DirPackStore:
    """A checkpoint store the launcher sees as a directory (local path, a shared
    file system mounted on the launcher too, or a test double)."""

    def __init__(self, root: str | os.PathLike[str], uri_base: str | None = None) -> None:
        self.root = Path(root).expanduser()
        self.uri_base = (uri_base or str(self.root)).rstrip("/")

    def _path(self, uri: str) -> Path:
        if not uri.startswith(self.uri_base + "/"):
            raise CodePackError(f"{uri!r} is not in store {self.uri_base!r}")
        return self.root / uri[len(self.uri_base) + 1:]

    def put(self, digest: str, data: bytes) -> str:
        uri = f"{self.uri_base}/{PACK_DIR}/{digest}.tar"
        path = self._path(uri)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tar.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)
        return uri

    def get(self, uri: str) -> bytes:
        try:
            return self._path(uri).read_bytes()
        except OSError as e:
            raise CodePackError(f"code pack {uri} not readable: {e}") from e


_PACK_STORES: dict[str, Callable[[str], PackStore]] = {}


def register_pack_store(scheme: str, factory: Callable[[str], PackStore]) -> None:
    """Register the pack store for checkpoint store URIs ``<scheme>://...``. The
    factory receives the whole store URI."""

    _PACK_STORES[scheme] = factory


def pack_store_for(store_uri: str) -> PackStore:
    """The pack store for ``--rl-checkpoint-store``. A path must be visible on the
    launcher (a share mounted there too); a ``scheme://`` URI needs a registered
    backend."""

    value = str(store_uri)
    if "://" in value:
        scheme = value.split("://", 1)[0]
        if scheme not in _PACK_STORES:
            _register_builtin_stores()
        if scheme not in _PACK_STORES:
            raise CodePackError(f"no code pack store for {scheme}:// (store {value!r})")
        return _PACK_STORES[scheme](value)
    root = Path(value).expanduser()
    if not root.is_dir():
        raise CodePackError(f"checkpoint store path {value!r} is not visible on the launcher; "
                            "the code pack needs a bucket, a modal-volume:// store, or the "
                            "shared file system mounted on the launcher too")
    return DirPackStore(root, uri_base=value.rstrip("/"))


class WekaCodePackStore:
    """Publish a run's code packs atomically through its mounted WekaFS store."""

    def __init__(self, store_uri: str) -> None:
        from .cloud.weka_store import head_objects

        self.base = store_uri.rstrip("/")
        self.objects = head_objects(store_uri)

    def put(self, digest: str, data: bytes) -> str:
        key = f"{PACK_DIR}/{digest}.tar"
        self.objects.write(key, data)
        return f"{self.base}/{key}"

    def get(self, uri: str) -> bytes:
        prefix = f"{self.base}/{PACK_DIR}/"
        name = uri[len(prefix):]
        if not uri.startswith(prefix) or name in ("", ".", "..") or "/" in name:
            raise CodePackError(f"{uri!r} is not a code pack in {self.base!r}")
        data = self.objects.read(uri[len(self.base) + 1:])
        if data is None:
            raise CodePackError(f"code pack {uri} is missing from the store")
        return data


class _S3PackStore:
    """``s3://bucket[/prefix]``: the run's object store client
    (:mod:`yeto.cloud.s3_store`: its endpoint, credentials or profile, timeouts and
    retries; the plain AWS environment when none of those is set)."""

    def __init__(self, store_uri: str) -> None:
        self.base = store_uri.rstrip("/")

    @staticmethod
    def _split(uri: str) -> tuple[str, str]:
        bucket, _, key = uri.split("://", 1)[1].partition("/")
        return bucket, key

    @staticmethod
    def _objects(bucket: str) -> Any:
        from .cloud import s3_store

        client = s3_store._client(os.environ, require_credentials=False)
        return s3_store.S3ObjectStore(f"s3://{bucket}", client=client)

    def put(self, digest: str, data: bytes) -> str:
        uri = f"{self.base}/{PACK_DIR}/{digest}.tar"
        bucket, key = self._split(uri)
        self._objects(bucket).write(key, data)
        return uri

    def get(self, uri: str) -> bytes:
        bucket, key = self._split(uri)
        data = self._objects(bucket).read(key)
        if data is None:
            raise CodePackError(f"code pack {uri} is missing from the store")
        return data


class _ModalVolumePackStore:
    """``modal-volume://NAME[/PREFIX]`` (Modal SDK)."""

    def __init__(self, store_uri: str) -> None:
        from .cloud.modal_ckpt_store import parse_modal_volume_uri

        self.base = store_uri.rstrip("/")
        self.name, self.prefix = parse_modal_volume_uri(store_uri)

    def _volume(self, *, create: bool = False):
        import modal

        return modal.Volume.from_name(self.name, create_if_missing=create)

    def put(self, digest: str, data: bytes) -> str:
        # The first start stores the pack before the island creates the run's
        # checkpoint volume (modal_runner, create_if_missing), so create it here too.
        rel = "/".join(p for p in (self.prefix, PACK_DIR, f"{digest}.tar") if p)
        with self._volume(create=True).batch_upload(force=True) as batch:
            batch.put_file(io.BytesIO(data), "/" + rel)
        return f"{self.base}/{PACK_DIR}/{digest}.tar"

    def get(self, uri: str) -> bytes:
        rel = uri[len(self.base):].lstrip("/")
        rel = "/".join(p for p in (self.prefix, rel) if p)
        return b"".join(self._volume().read_file("/" + rel))


def _register_builtin_stores() -> None:
    _PACK_STORES.setdefault("weka", WekaCodePackStore)
    _PACK_STORES.setdefault("s3", _S3PackStore)
    _PACK_STORES.setdefault("modal-volume", _ModalVolumePackStore)


# ---------------------------------------------------------------------------
# run level
# ---------------------------------------------------------------------------
def make_and_store(repo: str | os.PathLike[str], store: PackStore) -> tuple[CodePack, bytes]:
    pack, data = build_pack(repo)
    uri = store.put(pack.digest, data)
    return CodePack(commit=pack.commit, dirty=pack.dirty, patch_sha=pack.patch_sha,
                    digest=pack.digest, pack_uri=uri), data


def fetch_tree(pack: CodePack, store: PackStore, cache_root: str | os.PathLike[str]) -> Path:
    """Download the manifest's pack and unpack it (checked) into the cache."""

    if not pack.pack_uri:
        raise CodePackError("code pack record has no pack_uri")
    return unpack(store.get(pack.pack_uri), pack.digest, cache_root)


# How every refusal names the switch (the flag takes a reason, recorded in the manifest).
UPGRADE_HINT = ('--rl-code-pack-upgrade "<reason>" (accepted when the algorithm semantic hash '
                "is unchanged; the run manifest records old -> new pack and the reason)")


def upgrade_record(old: CodePack, new: CodePack, *, old_semantic: str | None,
                   new_semantic: str | None, reason: str,
                   now: float | None = None) -> CodePack:
    """Explicit upgrade: allowed only when both semantic hashes are known and
    equal. Returns ``new`` carrying the old history plus "old → new"."""

    if not reason.strip():
        raise CodePackError("a code pack upgrade needs a reason")
    if not old_semantic or not new_semantic:
        raise CodePackError("code pack upgrade refused: the semantic hash of the old or the "
                            "new algorithm spec is unknown")
    if old_semantic != new_semantic:
        raise CodePackError(f"code pack upgrade refused: semantic hash changes "
                            f"({old_semantic} -> {new_semantic}): the algorithm spec this launch "
                            "resolves differs from the run's; start a new run instead (another "
                            "--cluster-prefix)")
    step = {"from": old.digest, "to": new.digest, "from_commit": old.commit,
            "to_commit": new.commit, "semantic_sha256": new_semantic, "reason": reason,
            "unix": time.time() if now is None else now}
    if old.mode != new.mode:
        step["from_mode"], step["to_mode"] = old.mode, new.mode
    return CodePack(commit=new.commit, dirty=new.dirty, patch_sha=new.patch_sha,
                    digest=new.digest, pack_uri=new.pack_uri, mode=new.mode,
                    upgrades=(*old.upgrades, step))


# ---------------------------------------------------------------------------
# release mode
# ---------------------------------------------------------------------------
def release_image_digest(image_ref: str) -> str:
    """The sha256 hex of ``<repo>@sha256:<hex>`` (a release image is pinned by digest)."""

    repo, sep, digest = image_ref.removeprefix("docker:").partition("@sha256:")
    if not repo or not sep or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest.lower()):
        raise CodePackError(f"release image must be pinned by digest (<repo>@sha256:<64 hex>), "
                            f"got {image_ref!r}")
    return digest.lower()


def release_pack(image_ref: str) -> CodePack:
    """The pack record of a release image: its digest is the pack digest."""

    ref = image_ref.removeprefix("docker:")
    return CodePack(commit=None, dirty=False, patch_sha="", digest=release_image_digest(ref),
                    pack_uri=ref, mode=CODE_PACK_MODE_RELEASE)


def verify_release_tree(tree: str | os.PathLike[str],
                        manifest_path: str | os.PathLike[str] = RELEASE_MANIFEST) -> dict[str, Any]:
    """Island check in release mode: ``tree`` is the image's source root and its
    ``yeto`` package hashes to the value the image build recorded. Returns the
    release manifest (``yeto_commit``, ``source_tree_sha256``, ...)."""

    from .provenance import source_tree_sha256

    try:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise CodePackError(f"release mode: no readable release manifest at {manifest_path} "
                            f"({e}); the island image is not a yeto release image") from e
    if manifest.get("schema") != RELEASE_SCHEMA:
        raise CodePackError(f"release manifest schema {manifest.get('schema')!r} is not {RELEASE_SCHEMA!r}")
    root = Path(tree).resolve()
    if root != Path(str(manifest.get("source_root"))).resolve():
        raise CodePackError(f"release mode: island code runs from {root}, not the image source "
                            f"root {manifest.get('source_root')} (a local tree was shipped?)")
    actual = source_tree_sha256(root / "yeto")
    if actual != manifest.get("source_tree_sha256"):
        raise CodePackError(f"release mode: {root}/yeto hashes to {actual}, the image build "
                            f"recorded {manifest.get('source_tree_sha256')}")
    return manifest


@dataclass(frozen=True)
class RunPack:
    pack: CodePack
    tree: Path | None  # None for a release pack: the code is in the image
    reused: bool


def resolve_run_pack(*, previous: Mapping[str, Any] | None, repo: str | os.PathLike[str],
                     store: PackStore, cache_root: str | os.PathLike[str],
                     semantic_sha256: str | None, upgrade_reason: str | None = None,
                     release_image: str | None = None, keep_pinned: bool = False,
                     strict: bool = True, log: Callable[[str], None] = print) -> RunPack:
    """The pack this start of the run uses.

    * no pack in ``previous`` (the old run manifest): make, store and unpack one;
    * a pack in ``previous``: take that same pack (resume / replacement), even when
      the local tree changed since;
    * with ``upgrade_reason``: make a pack from the local tree and switch to it
      only under :func:`upgrade_record`'s rule.

    With ``release_image`` the candidate pack is that image (:func:`release_pack`)
    instead of the local tree, and nothing is stored. A run started on one pack
    moves to another (another image, or between modes) only by an explicit upgrade.

    Drift guard: when the local tree (commit + dirty patch, i.e. the pack digest)
    differs from the pinned pack, a plain relaunch is refused instead of silently
    running the old code. ``keep_pinned`` (a deliberate resume on the run's pack)
    reuses it anyway; ``upgrade_reason`` moves to the local tree.

    ``strict=False`` (opt-in light hashing, ``--rl-light-hash``): a drifted local tree moves the run to it as an automatic
    upgrade (recorded in the pack history with a warning) when the semantic hash is
    known and unchanged; a semantic change is still refused."""

    old_record = (previous or {}).get("code_pack")
    if release_image is not None:
        return _resolve_release_pack(old_record, previous, release_image,
                                     semantic_sha256=semantic_sha256,
                                     upgrade_reason=upgrade_reason, strict=strict, log=log)
    base = getattr(store, "base", None) or getattr(store, "uri_base", None)
    old_uri = (old_record or {}).get("pack_uri")
    if (old_uri and base and (old_record or {}).get("mode") != CODE_PACK_MODE_RELEASE and not str(old_uri).startswith(base.rstrip("/") + "/")):
        # The manifest is keyed by cluster prefix: a previous run of the same prefix
        # on another checkpoint store is a different run, not this run's resume.
        log(f"[codepack] run manifest pack {old_uri} is not in store {base}: new run")
        old_record = None
    if not old_record:
        pack, data = make_and_store(repo, store)
        log(f"[codepack] new run pack {pack.digest[:16]} (commit {pack.commit[:12]}"
            f"{', dirty' if pack.dirty else ''}) -> {pack.pack_uri}")
        return RunPack(pack, unpack(data, pack.digest, cache_root), reused=False)
    old = CodePack.from_record(old_record)
    if old.mode == CODE_PACK_MODE_RELEASE and upgrade_reason is None:
        raise CodePackError(f"this run uses the release image {old.pack_uri}; resume it with "
                            "--rl-code-pack release and that --rl-image, or switch with "
                            f"{UPGRADE_HINT}")
    if upgrade_reason is not None:
        candidate, data = make_and_store(repo, store)
        if candidate.digest == old.digest:
            log("[codepack] upgrade requested but the local tree equals the run pack")
            return RunPack(old, fetch_tree(old, store, cache_root), reused=True)
        new = upgrade_record(old, candidate, old_semantic=(previous or {}).get("semantic_sha256"),
                             new_semantic=semantic_sha256, reason=upgrade_reason)
        log(f"[codepack] upgrade {old.digest[:16]} -> {new.digest[:16]}: {upgrade_reason}")
        return RunPack(new, unpack(data, new.digest, cache_root), reused=False)
    if not keep_pinned:
        problem = _drift_problem(old, build_pack(repo)[0])
        if problem is not None and not strict and _auto_upgrade_ok(previous, semantic_sha256):
            candidate, data = make_and_store(repo, store)
            new = upgrade_record(old, candidate,
                                 old_semantic=(previous or {}).get("semantic_sha256"),
                                 new_semantic=semantic_sha256, reason=AUTO_UPGRADE_REASON)
            log(f"[codepack] WARNING: local tree changed; automatic upgrade "
                f"{old.digest[:16]} -> {new.digest[:16]} (semantic hash unchanged; "
                "without --rl-light-hash this is refused)")
            return RunPack(new, unpack(data, new.digest, cache_root), reused=False)
        if problem is not None:
            raise CodePackError(problem)
    log(f"[codepack] reusing run pack {old.digest[:16]} from the run manifest")
    return RunPack(old, fetch_tree(old, store, cache_root), reused=True)


AUTO_UPGRADE_REASON = "auto: local tree changed, semantic hash unchanged (light hash)"


def _auto_upgrade_ok(previous: Mapping[str, Any] | None, semantic_sha256: str | None) -> bool:
    """A non-strict drift may move to the local tree: both semantic hashes are known
    and equal (:func:`upgrade_record`'s own rule)."""
    old_semantic = (previous or {}).get("semantic_sha256")
    return bool(old_semantic) and bool(semantic_sha256) and old_semantic == semantic_sha256


def _drift_problem(old: CodePack, local: CodePack) -> str | None:
    if local.digest == old.digest:
        return None
    return (f"the run manifest pins code pack {old.digest[:16]} (commit {(old.commit or '?')[:12]}"
            f"{', dirty' if old.dirty else ''}), but the local tree is {local.digest[:16]} "
            f"(commit {local.commit[:12]}{', dirty' if local.dirty else ''}). Resume on the "
            "pinned code with --rl-code-pack-keep, move the run to the local tree with "
            f"{UPGRADE_HINT}, or start a new run (another --cluster-prefix)")


def run_pack_problem(*, previous: Mapping[str, Any] | None, repo: str | os.PathLike[str],
                     store_base: str | None, upgrade_reason: str | None = None,
                     release_image: str | None = None, keep_pinned: bool = False,
                     strict: bool = True, semantic_sha256: str | None = None) -> str | None:
    """What :func:`resolve_run_pack` would refuse, checked without storing, fetching
    or unpacking anything (``yeto launch --dry-run``, so ``yeto run up``'s preflight
    sees a pinned-pack drift before any machine is ordered). None: it would pass.
    Never loosens the refusal itself; the launch still runs :func:`resolve_run_pack`."""

    old_record = (previous or {}).get("code_pack")
    if not old_record or upgrade_reason is not None:
        return None  # a new run pack, or an upgrade (upgrade_record checks it at launch)
    old = CodePack.from_record(old_record)
    if release_image is not None:
        candidate = release_pack(release_image)
        if old.digest == candidate.digest and old.mode == candidate.mode:
            return None
        if not strict and _auto_upgrade_ok(previous, semantic_sha256):
            return None  # non-strict: the launch upgrades automatically
        return (f"this run's pack is {old.mode} {old.digest[:16]}, not the release image "
                f"{candidate.pack_uri}; switch only with {UPGRADE_HINT}")
    old_uri = old_record.get("pack_uri")
    if (old_uri and store_base and old.mode != CODE_PACK_MODE_RELEASE
            and not str(old_uri).startswith(store_base.rstrip("/") + "/")):
        return None  # another store: a new run, not this run's resume
    if old.mode == CODE_PACK_MODE_RELEASE:
        return (f"this run uses the release image {old.pack_uri}; resume it with "
                "--rl-code-pack release and that --rl-image, or switch with "
                f"{UPGRADE_HINT}")
    if keep_pinned or (not strict and _auto_upgrade_ok(previous, semantic_sha256)):
        return None  # non-strict: the launch upgrades automatically (resolve_run_pack)
    return _drift_problem(old, build_pack(repo)[0])


def _resolve_release_pack(old_record, previous, release_image: str, *,
                          semantic_sha256: str | None, upgrade_reason: str | None,
                          strict: bool = True, log: Callable[[str], None] = print) -> RunPack:
    candidate = release_pack(release_image)
    if not old_record:
        log(f"[codepack] release run pack {candidate.digest[:16]} = image {candidate.pack_uri}")
        return RunPack(candidate, None, reused=False)
    old = CodePack.from_record(old_record)
    if old.digest == candidate.digest and old.mode == candidate.mode:
        log(f"[codepack] reusing release run pack {old.digest[:16]} from the run manifest")
        return RunPack(old, None, reused=True)
    if upgrade_reason is None and not strict and _auto_upgrade_ok(previous, semantic_sha256):
        # light hashing: a rebuilt release image (a patch bump, a test fix) moves the
        # run when the algorithm's semantic hash is unchanged
        upgrade_reason = AUTO_UPGRADE_REASON
        log(f"[codepack] WARNING: release image changed ({old.digest[:16]} -> "
            f"{candidate.digest[:16]}); automatic upgrade (--rl-light-hash)")
    if upgrade_reason is None:
        raise CodePackError(f"this run's pack is {old.mode} {old.digest[:16]}, not the release image "
                            f"{candidate.pack_uri}; switch only with {UPGRADE_HINT}")
    new = upgrade_record(old, candidate, old_semantic=(previous or {}).get("semantic_sha256"),
                         new_semantic=semantic_sha256, reason=upgrade_reason)
    log(f"[codepack] upgrade {old.digest[:16]} -> release {new.digest[:16]}: {upgrade_reason}")
    return RunPack(new, None, reused=False)


# ---------------------------------------------------------------------------
# CLI (island setup / operators)
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    # full option names only, the subcommands too; stdlib argparse: a node imports this module
    # alone from a partly unpacked pack (ssh_trainer_island.PACK_FETCH_PY), before the rest of yeto
    parser = argparse.ArgumentParser(prog="python -m yeto.codepack", allow_abbrev=False)
    sub = parser.add_subparsers(dest="cmd", required=True,
                                parser_class=functools.partial(argparse.ArgumentParser, allow_abbrev=False))
    verify = sub.add_parser("verify", help="check an unpacked tree against a digest")
    verify.add_argument("--dir", default=".")
    verify.add_argument("--digest", required=True)
    build = sub.add_parser("digest", help="print the pack digest of a git work tree")
    build.add_argument("--repo", default=".")
    args = parser.parse_args(argv)
    try:
        if args.cmd == "verify":
            print(verify_tree(args.dir, args.digest))
        else:
            print(build_pack(args.repo)[0].digest)
    except CodePackError as e:
        print(f"codepack: {e}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
