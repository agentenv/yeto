"""Resume a run from a checkpoint store across launches (rl-resume-from-checkpoint).

Framework-neutral core (design §7): the store abstraction, hash manifests, the
``LATEST`` switch, retention, the run fingerprint and the resume checks. The
backend adapter only writes/reads the trainer shards (Miles: ``cut_plugin``).

Store layout (one run per store path)::

    <store>/round-cuts/<cut_id>/...        trainer shards + cut manifest.json (adapter)
    <store>/state/<seq:08d>/...            copy of the state dir (ledger, pointer, ...)
    <store>/state/<seq:08d>/STATE-MANIFEST.json   every file with sha256 + bytes, written last
    <store>/LATEST                         {"seq", "manifest_sha256", "cut_id", ...}, written last

A snapshot is complete only when ``LATEST`` names it; a reader checks every file
of the snapshot against its manifest (and the manifest against ``LATEST``) before
it trusts anything. Writing never overwrites the snapshot ``LATEST`` names, so a
sync torn by a crash/preemption leaves the previous snapshot valid.

Without ``--rl-elastic`` the round cuts are driven by :class:`ResumeController`
(the subset of the island controller the round cut uses: state dir, store,
incarnation, journal-ish record). ``--rl-elastic`` keeps its reconfiguration
controller, which mirrors its state dir into the same :class:`CheckpointStore`
interface in the flat layout (:func:`sync_flat_mirror` / :func:`restore_flat_mirror`)::

    <store>/...                            flat copy of the state dir
    <store>/STORE-MANIFEST.json            every file with sha256 + bytes, written last

What a save describes and the one save path are in :mod:`yeto.rl.engine.recovery`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import sys
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LATEST = "LATEST"
STATE_DIR = "state"
STATE_MANIFEST = "STATE-MANIFEST.json"
ROUND_CUTS = "round-cuts"
FLAT_MANIFEST = "STORE-MANIFEST.json"  # flat layout (--rl-elastic): written last
INCARNATIONS = "incarnations.jsonl"  # under the state dir: one line per launch
RESUME_JOURNAL = "resume-journal.jsonl"  # under the state dir
SKIP_NAMES = frozenset({"journal.lock", STATE_MANIFEST, LATEST})
DEFAULT_CUT_KEEP = 2
# rounds between cuts where a fixed interval has no --rl-cut-every (verl; a direct
# RoundCutCheckpoint). The Miles flags default to a timed interval instead
# (cut_interval.cut_interval_for); the publication checks follow the
# interval in use (driver.verify_publication).
DEFAULT_CUT_EVERY = 1
# next to a store's first round cut while it is written and committed in the
# background (``round-cuts/<cut_id>`` + this suffix, a file); see discard_unfinished_first_cut
FIRST_CUT_MARK = ".first-cut-in-progress"


class StoreIntegrityError(RuntimeError):
    """A store copy does not match its manifest (fail closed, never resume from it)."""


class ResumeRefused(RuntimeError):
    """A resume check failed (config changed, version/lr/data do not continue)."""


# ---------------------------------------------------------------------------
# hashing
# ---------------------------------------------------------------------------
def sha256_file(path: str | os.PathLike[str], *, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _fsync(path: Path) -> None:
    with open(path, "rb") as fh:
        os.fsync(fh.fileno())


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> str:
    text = json.dumps(dict(payload), sort_keys=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    _fsync(tmp)
    os.replace(tmp, path)
    return hashlib.sha256(text.encode()).hexdigest()


def copy_verified(src: Path, dst: Path) -> tuple[str, int]:
    """Copy ``src`` to ``dst`` (tmp + fsync + rename) and check the copy's sha256 against
    the source's; returns (sha256, bytes). Raises :class:`StoreIntegrityError`."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    want = sha256_file(src)
    tmp = dst.with_name(f".{dst.name}.tmp")
    shutil.copyfile(src, tmp)
    _fsync(tmp)
    os.replace(tmp, dst)
    got = sha256_file(dst)
    if got != want:
        raise StoreIntegrityError(f"copy of {src} to {dst}: sha256 {got} != source {want}")
    return want, dst.stat().st_size


PUT_COPY_WORKERS = 8  # files CheckpointStore.put_directory copies at once


def _copy_renamed(src: Path, dst: Path, rename: bool = True, link: bool = False) -> int:
    """Copy ``src`` to ``dst`` through the hidden name ``.<name>.tmp`` in the
    directory of ``dst``, then rename it to ``dst`` (``rename=False``: straight
    to ``dst``). Returns the bytes copied. ``_tree_files`` and the release
    readers never take a ``.tmp`` file."""
    tmp = dst.with_name(f".{dst.name}.tmp") if rename else dst
    linked = False
    if link:  # same filesystem: a hard link, the bytes are not written a second time
        tmp.unlink(missing_ok=True)
        try:
            os.link(src, tmp)
            linked = True
        except OSError:
            pass
    if not linked:
        shutil.copyfile(src, tmp)
    if rename:
        os.replace(tmp, dst)
    return dst.stat().st_size


def _copy_files(pairs: list[tuple[Path, Path]], *, rename: bool = True, workers: int | None = None,
                link: bool = False) -> int:
    """:func:`_copy_renamed` for every ``(src, dst)``, up to ``workers``
    (:data:`PUT_COPY_WORKERS`) at once; the first error is raised after the
    copies in flight end. Returns the bytes copied."""
    workers = max(1, min(int(workers or PUT_COPY_WORKERS), len(pairs)))
    if workers == 1:
        return sum(_copy_renamed(src, dst, rename, link) for src, dst in pairs)
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="yeto-put") as pool:
        return sum(pool.map(lambda pair: _copy_renamed(*pair, rename, link), pairs))


def _tree_files(root: Path, *, skip: Iterable[str] = ()) -> list[Path]:
    skip = set(skip) | set(SKIP_NAMES)
    out = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if path.is_file() and not (set(rel.parts) & skip) and not path.name.endswith(".tmp"):
            out.append(rel)
    return out


# ---------------------------------------------------------------------------
# the store interface + backends: local directory (this class), bucket mount,
# Modal Volume (``yeto.cloud.modal_ckpt_store``), critic (``yeto.rl.critic_state``)
# ---------------------------------------------------------------------------
def commit_paths(store: Any, paths: Sequence[str]) -> float:
    """``store.commit(paths=paths)`` (commit only what was written under ``paths``),
    or ``store.commit()`` for a store whose commit takes no paths (it commits every
    write, which includes these)."""
    import inspect

    commit = store.commit
    try:
        takes = "paths" in inspect.signature(commit).parameters
    except (TypeError, ValueError):
        takes = False
    return commit(paths=list(paths)) if takes else commit()


class StoreWriterGuard:
    """A write in progress on a checkpoint store (``CheckpointStore.hold_writer``).
    ``release`` is idempotent; the base guard holds nothing."""

    def release(self) -> None:
        return None


class CheckpointStore:
    """The checkpoint store interface, and its local-directory backend.

    A store is a directory (``root``) the trainer, the state sync and a later launch
    all see. ``commit`` makes what was written durable/visible for the next reader
    (no-op locally) and returns the seconds it took; ``reload`` makes what another
    writer committed visible here. Backends override ``kind`` and, when the medium
    needs it, ``commit``/``reload``. Saving and restoring code takes a store and
    never branches on the backend.

    ``objects``: the same store addressed by object key
    (:class:`~yeto.rl.engine.object_store.ObjectStore`), or None. A backend whose
    mount cannot carry state that one host rewrites while another reads it (a
    bucket mount) sets it; the sample buffer, the trainer commands and the policy
    release pointer then use it instead of the files under ``root``."""

    kind = "local"
    objects: Any = None
    # put_directory writes each file under a temporary name, then renames it. A
    # bucket mount sets False: a rename there is a copy of the object, and the
    # object store shows an object only once its upload is whole anyway.
    put_renames = True
    # put_directory may hard-link the source files instead of copying them (a local
    # stage directory that is uploaded from, then dropped: the staged object store)
    put_links = False

    def __init__(self, root: str | os.PathLike[str]) -> None:
        self.root = Path(root).expanduser()

    def commit(self, paths: Sequence[str] | None = None) -> float:
        """Returns the seconds the commit took. ``paths`` (relative files or
        directories): commit only what was written there (a store that mirrors the
        root by object, e.g. a staged ``s3://`` store, then moves just those); None
        commits every write. A backend that commits everything at once ignores it."""
        return 0.0

    def reload(self) -> None:
        return None

    @property
    def cut_commits_beside_buffer_reads(self) -> bool:
        """Whether a round cut may commit this store in the background while the
        trainer reads the sample buffer of the same store. Not on a store whose
        reload the cut's writer guard holds off (a Modal Volume: the buffer reader
        would not see new groups until the cut committed); a staged object store
        reads the buffer by its object API and commits by path, so it may."""
        return False

    def hold_writer(self) -> "StoreWriterGuard":
        """Mark a write in progress until the returned guard is released. A
        backend whose ``reload`` can drop uncommitted files (a Modal Volume)
        skips reloads while any guard is held; locally it does nothing."""
        return StoreWriterGuard()

    def hold_reader(self) -> "StoreWriterGuard":
        """Mark an open read of a store file until the returned guard is released.
        A backend whose ``reload`` fails while a file is open (a Modal Volume:
        "there are open files preventing the operation") skips reloads while any
        guard is held, in any process of the container; locally it does nothing."""
        return StoreWriterGuard()

    def describe(self) -> dict[str, Any]:
        return {"kind": self.kind, "root": str(self.root)}

    def list(self, sub: str = "") -> list[str]:
        base = self.root / sub
        return sorted(p.name for p in base.iterdir()) if base.is_dir() else []

    # -- publishing whole local directories (policy releases staged on local disk)
    @property
    def puts_bypass_mount(self) -> bool:
        """True when :meth:`put_directory` and :meth:`put_files` write the store
        without this host's mount: the mount shows them only after a reload."""
        return False

    def put_directory(self, local: str | os.PathLike[str], relative: str) -> None:
        """Copy the local directory ``local`` to ``relative`` under the root (an
        existing directory there is replaced) and make it visible to readers: one
        commit, under the writer guard. The files in ``local`` stay.

        Each file is written under a hidden temporary name in its directory and
        then renamed (:func:`_copy_renamed`; :attr:`put_renames`), up to
        :data:`PUT_COPY_WORKERS` files at once: no reader sees a partial file
        under its final name, neither a process of this host nor, on a Modal
        Volume, another container after a background commit. The commit may take
        as long as the copied bytes need (:func:`commit_budget`)."""
        source, target = Path(local), self.root / relative
        if not source.is_dir():
            raise FileNotFoundError(f"put_directory: {source} is not a directory")
        entries = sorted(source.rglob("*"))
        files = [path.relative_to(source) for path in entries if path.is_file()]
        folders = [path.relative_to(source) for path in entries if path.is_dir()]
        guard = self.hold_writer()
        try:
            if target.exists():
                shutil.rmtree(target)
            target.mkdir(parents=True)
            for folder in folders:
                (target / folder).mkdir(parents=True, exist_ok=True)
            total = _copy_files([(source / rel, target / rel) for rel in files], rename=self.put_renames,
                                link=self.put_links)
            with commit_budget(self, total):
                commit_paths(self, [relative])
        finally:
            guard.release()

    def put_files(self, files: Mapping[str, bytes]) -> None:
        """Write each ``{relative path: data}`` (tmp + rename, in the given order),
        then commit once."""
        guard = self.hold_writer()
        try:
            for relative, data in files.items():
                target = self.root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_name(target.name + ".tmp")
                tmp.write_bytes(data)
                _fsync(tmp)
                os.replace(tmp, target)
            commit_paths(self, list(files))
        finally:
            guard.release()

    def evict_local(self, relative: str) -> None:
        """Free the local disk a committed directory takes when the store keeps the
        files elsewhere (a staged object store); a plain directory keeps them."""

    def remove_tree(self, relative: str) -> None:
        """Delete the directory ``relative`` (no error when it is missing) and commit."""
        target = self.root / relative
        if not target.exists():
            return
        guard = self.hold_writer()
        try:
            shutil.rmtree(target, ignore_errors=True)
            commit_paths(self, [relative])
        finally:
            guard.release()


class BucketMountStore(CheckpointStore):
    """sky Storage MOUNT of a bucket (s3://, gs://, r2://): files are uploaded by the
    mount; fsync on every write is the only commit we can issue."""

    kind = "bucket-mount"
    put_renames = False


STORE_IMPL_ENV = "YETO_RL_STORE_IMPL"  # "package.module:callable", exported by the launch layer
STORE_ENV_PREFIX = "YETO_RL_STORE_"  # the implementation's own settings (read from the environ)
_STORE_IMPLS: dict[str, Callable[..., CheckpointStore]] = {}


def register_store_impl(name: str, factory: Callable[..., CheckpointStore]) -> None:
    """Register a store implementation under ``name`` (what :data:`STORE_IMPL_ENV` may
    name instead of a dotted path). Cloud-specific stores (e.g. the Modal Volume one in
    ``yeto.cloud.modal_ckpt_store``) live outside the neutral core and are selected by
    the launch layer, which exports :data:`STORE_IMPL_ENV` on the island."""
    _STORE_IMPLS[name] = factory


def _store_impl(spec: str) -> Callable[..., CheckpointStore]:
    if spec in _STORE_IMPLS:
        return _STORE_IMPLS[spec]
    module, sep, attr = spec.partition(":")
    if not sep or not module or not attr:
        raise ValueError(f"{STORE_IMPL_ENV}={spec!r}: expected 'package.module:callable'")
    import importlib

    return getattr(importlib.import_module(module), attr)


def store_for(path: str | os.PathLike[str], *, environ: Mapping[str, str] | None = None,
              **impl_kwargs: Any) -> CheckpointStore:
    """The store implementation for a store path on the island. When the launch layer
    exported :data:`STORE_IMPL_ENV`, that implementation builds the store (it reads its
    own settings from ``environ``; ``impl_kwargs`` are passed through, e.g. a test
    double); otherwise a bucket mount or a plain shared directory."""
    env = os.environ if environ is None else environ
    if str(path).startswith("weka://"):
        from yeto.cloud.weka_store import store_from_uri

        return store_from_uri(str(path), environ=env, **impl_kwargs)
    if "://" in str(path):
        # a store URI here is a launch bug (a peer snapshot
        # store URI reached the Modal island and its Volume store took it for a
        # relative directory on the container's local disk). Every store
        # implementation takes the island's path of the store (the mount or the
        # object stage, yeto.launch.storage); refuse instead of writing somewhere no
        # other island reads.
        raise ValueError(f"store path {str(path)!r} is a URI: the island needs the path of the "
                         "store's mount (yeto.launch.storage), not the URI")
    spec = env.get(STORE_IMPL_ENV)
    if spec:
        return _store_impl(spec)(path, environ=env, **impl_kwargs)
    if str(path).startswith(("~/yeto-checkpoint-store", str(Path("~/yeto-checkpoint-store").expanduser()))):
        return BucketMountStore(path)
    return CheckpointStore(path)


#: The function of a store implementation's module that opens a store by URI
#: (:func:`store_at`), next to the factory :data:`STORE_IMPL_ENV` names.
STORE_URI_HOOK = "store_from_uri"


def _uri_hook(spec: str) -> Callable[..., CheckpointStore] | None:
    import importlib

    if spec in _STORE_IMPLS:
        module = importlib.import_module(_STORE_IMPLS[spec].__module__)
    else:
        module = importlib.import_module(spec.partition(":")[0])
    hook = getattr(module, STORE_URI_HOOK, None)
    return hook if callable(hook) else None


def store_at(location: str | os.PathLike[str], *, environ: Mapping[str, str] | None = None,
             **impl_kwargs: Any) -> CheckpointStore:
    """:func:`store_for` for a store path; a store URI is opened by the island's store
    implementation the way it opens the island's own store (its settings, credentials
    and stage), through the implementation module's :data:`STORE_URI_HOOK`. For a store
    the island reaches only by its URI, outside its own store (a fleet's shared task
    ledger ``<run store>/fleet/dispense``, ``store_dispense``: the island's own store is
    ``<run store>/trainer<k>``). Without such an implementation a URI is refused as
    :func:`store_for` refuses it."""
    if "://" not in str(location) or str(location).startswith("weka://"):
        return store_for(location, environ=environ, **impl_kwargs)
    env = os.environ if environ is None else environ
    spec = env.get(STORE_IMPL_ENV)
    hook = _uri_hook(spec) if spec else None
    if hook is None:
        raise ValueError(f"store {str(location)!r} is a URI and the island's store implementation "
                         f"({STORE_IMPL_ENV}={spec!r}) opens none: name the path of the store's mount "
                         "(yeto.launch.storage), or run the island with an object store implementation")
    return hook(str(location), environ=env, **impl_kwargs)


# ---------------------------------------------------------------------------
# snapshots + LATEST
# ---------------------------------------------------------------------------
def read_latest(store_root: Path) -> dict[str, Any] | None:
    path = Path(store_root) / LATEST
    if not path.is_file():
        return None
    return dict(json.loads(path.read_text(encoding="utf-8")))


def write_snapshot(store: CheckpointStore, state_dir: Path, info: Mapping[str, Any], *,
                   skip: Iterable[str] = (), commit: bool = True) -> dict[str, Any]:
    """Copy ``state_dir`` into a NEW snapshot dir (every file hash-checked after the
    copy), write its manifest, then ``LATEST``, then commit. Returns the LATEST record
    plus timings/bytes.

    ``commit=False`` leaves the commit to the caller (``commit_s`` is None): until it
    commits, a reader of a committing store still sees the previous LATEST."""
    root = store.root
    started = time.monotonic()
    latest = read_latest(root)
    seq = int(latest["seq"]) + 1 if latest else 0
    snap = root / STATE_DIR / f"{seq:08d}"
    if snap.exists():  # a torn earlier attempt at this seq (never named by LATEST)
        shutil.rmtree(snap)
    files: dict[str, dict[str, Any]] = {}
    total = 0
    for rel in _tree_files(Path(state_dir), skip=skip):
        digest, size = copy_verified(Path(state_dir) / rel, snap / rel)
        files[str(rel)] = {"sha256": digest, "bytes": size}
        total += size
    manifest = {"seq": seq, "files": files, **{k: v for k, v in info.items() if k != "files"}}
    manifest_sha = _write_json_atomic(snap / STATE_MANIFEST, manifest)
    copied_s = time.monotonic() - started
    record = {"seq": seq, "manifest_sha256": manifest_sha, "bytes": total,
              **{k: info[k] for k in ("cut_id", "next_rollout_id", "incarnation", "reason") if k in info}}
    _write_json_atomic(root / LATEST, record)
    commit_s = store.commit() if commit else None
    return {**record, "copy_s": copied_s, "commit_s": commit_s}


def verify_snapshot(store_root: Path, latest: Mapping[str, Any]) -> dict[str, Any]:
    """The manifest of the snapshot ``latest`` names, after checking the manifest hash
    and every file's sha256/bytes. Raises :class:`StoreIntegrityError`."""
    snap = Path(store_root) / STATE_DIR / f"{int(latest['seq']):08d}"
    mpath = snap / STATE_MANIFEST
    if not mpath.is_file():
        raise StoreIntegrityError(f"LATEST names snapshot {latest['seq']} but {mpath} is missing")
    text = mpath.read_text(encoding="utf-8")
    if hashlib.sha256(text.encode()).hexdigest() != latest.get("manifest_sha256"):
        raise StoreIntegrityError(f"snapshot {latest['seq']} manifest hash differs from LATEST")
    manifest = json.loads(text)
    problems = []
    for rel, meta in sorted(manifest["files"].items()):
        path = snap / rel
        if not path.is_file():
            problems.append(f"{rel}: missing")
        elif path.stat().st_size != int(meta["bytes"]):
            problems.append(f"{rel}: {path.stat().st_size} bytes != {meta['bytes']}")
        elif sha256_file(path) != meta["sha256"]:
            problems.append(f"{rel}: sha256 mismatch")
    if problems:
        raise StoreIntegrityError(f"snapshot {latest['seq']}: " + "; ".join(problems))
    return manifest


def restore_snapshot(store_root: Path, state_dir: Path, latest: Mapping[str, Any]) -> dict[str, Any]:
    """Verify the named snapshot and copy it into ``state_dir`` (each copy hash-checked).
    An existing state dir is moved aside (``<state_dir>.prev-<ts>``), never merged: the
    store's LATEST is the authority for a resume."""
    manifest = verify_snapshot(store_root, latest)
    state_dir = Path(state_dir)
    moved = None
    if state_dir.exists() and any(state_dir.iterdir()):
        moved = state_dir.with_name(f"{state_dir.name}.prev-{int(time.time())}")
        state_dir.rename(moved)
    state_dir.mkdir(parents=True, exist_ok=True)
    snap = Path(store_root) / STATE_DIR / f"{int(latest['seq']):08d}"
    total = 0
    for rel, meta in manifest["files"].items():
        digest, size = copy_verified(snap / rel, state_dir / rel)
        if digest != meta["sha256"]:
            raise StoreIntegrityError(f"restored {rel}: sha256 {digest} != manifest {meta['sha256']}")
        total += size
    return {"seq": int(latest["seq"]), "bytes": total, "files": len(manifest["files"]),
            "moved_aside": None if moved is None else str(moved)}


def sync_flat_mirror(store: CheckpointStore, state_dir: Path, info: Mapping[str, Any]) -> dict[str, Any]:
    """Flat layout (``--rl-elastic``): copy every file of ``state_dir`` into the store
    root (each copy hash-checked) and write :data:`FLAT_MANIFEST` last. Does NOT
    commit: the caller commits outside any lock it holds (a Modal commit may take
    minutes). Returns the manifest (``info`` plus ``files``)."""
    root = store.root
    root.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict[str, Any]] = {}
    for path in sorted(Path(state_dir).rglob("*")):
        rel = path.relative_to(state_dir)
        if (not path.is_file() or rel.parts[0] == FLAT_MANIFEST
                or path.name == "journal.lock" or path.name.endswith(".tmp")):
            continue
        digest, size = copy_verified(path, root / rel)
        files[str(rel)] = {"sha256": digest, "bytes": size}
    manifest = {**info, "files": files}
    tmp = root / (FLAT_MANIFEST + ".tmp")
    tmp.write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
    tmp.replace(root / FLAT_MANIFEST)
    return manifest


def restore_flat_mirror(store: CheckpointStore, state_dir: Path) -> dict[str, Any] | None:
    """Flat layout: copy a complete store copy (:data:`FLAT_MANIFEST` present) into
    ``state_dir``, every file checked against the manifest first (fail closed with
    :class:`StoreIntegrityError`). A manifest without ``files`` (written before the
    hashes) restores by plain copy. Round cuts stay in the store (read in place).
    Returns where the copy came from, or None when the store holds no copy."""
    store.reload()
    root = store.root
    manifest = root / FLAT_MANIFEST
    if not manifest.is_file():
        return None
    info = json.loads(manifest.read_text(encoding="utf-8"))
    origin = {"restored_from": {k: info.get(k) for k in ("incarnation", "reason", "config_epoch",
                                                         "wall_time", "seq")}}
    state_dir = Path(state_dir)
    files = info.get("files")
    if files is None:
        state_dir.mkdir(parents=True, exist_ok=True)
        _plain_copy(root, state_dir)
        return origin
    bad = [rel for rel, meta in sorted(files.items())
           if not (root / rel).is_file() or sha256_file(root / rel) != meta["sha256"]]
    if bad:
        raise StoreIntegrityError(f"checkpoint store {root}: {len(bad)} file(s) differ from "
                                  f"{FLAT_MANIFEST}: {bad[:8]}")
    state_dir.mkdir(parents=True, exist_ok=True)
    for rel in sorted(files):
        copy_verified(root / rel, state_dir / rel)
    return {**origin, "verified_files": len(files)}


def _plain_copy(root: Path, state_dir: Path) -> None:
    for child in root.iterdir():
        if child.name in (FLAT_MANIFEST, ROUND_CUTS):
            continue
        target = state_dir / child.name
        if child.is_dir():
            shutil.copytree(child, target, dirs_exist_ok=True)
        else:
            shutil.copy2(child, target)


def prune(store_root: Path, *, keep: int, cut_ids_of: Callable[[Path], str | None]) -> list[str]:
    """Keep the ``keep`` newest snapshots (by seq) and only the cuts they point at.
    Runs only after LATEST names the new snapshot; returns what was deleted."""
    if keep < 1:
        raise ValueError("keep must be >= 1")
    root = Path(store_root)
    snaps = sorted((p for p in (root / STATE_DIR).glob("*") if p.is_dir()), key=lambda p: p.name)
    latest = read_latest(root)
    if latest is None:
        return []
    current = f"{int(latest['seq']):08d}"
    kept = [p for p in snaps if p.name <= current][-keep:]
    deleted = []
    for p in snaps:
        if p not in kept and p.name < current:
            shutil.rmtree(p, ignore_errors=True)
            deleted.append(f"{STATE_DIR}/{p.name}")
    wanted = {cid for cid in (cut_ids_of(p) for p in kept) if cid}
    # a cut newer than every kept one may be being written right now (a periodic
    # cut is captured while the previous cut commits in the background): not pruned
    newest = max((r for r in map(_cut_rollout, wanted) if r is not None), default=None)
    cuts = root / ROUND_CUTS
    if cuts.is_dir():
        for p in sorted(cuts.iterdir()):
            rollout = _cut_rollout(p.name)
            if newest is not None and rollout is not None and rollout > newest:
                continue
            if p.is_dir() and p.name not in wanted:
                shutil.rmtree(p, ignore_errors=True)
                deleted.append(f"{ROUND_CUTS}/{p.name}")
    return deleted


def _cut_rollout(cut_id: str) -> int | None:
    """Rollout id of a round cut named ``r<rollout:06d>-<incarnation>`` (None: other name)."""
    head, sep, _ = cut_id.partition("-")
    if not sep or not head.startswith("r") or not head[1:].isdigit():
        return None
    return int(head[1:])


def first_cut_mark(store_root: Path, cut_id: str) -> Path:
    """The "first cut in progress" mark of round cut ``cut_id`` (a file in round-cuts/)."""
    return Path(store_root) / ROUND_CUTS / f"{cut_id}{FIRST_CUT_MARK}"


def mark_first_cut(store_root: Path, cut_id: str, store: Any = None) -> Path:
    """Written (fsynced) before the store's first round cut starts its shards, so a
    run that dies before that cut's LATEST is committed can tell its files from the
    cuts of an unfinished store (:func:`discard_unfinished_first_cut`).

    ``store``: the checkpoint store. One that stages its files on this node's disk
    (a staged ``s3://`` store, ``push_local_file``) uploads the mark now: the ranks
    upload their shards themselves while the cut is written, long before the
    commit that would carry the mark, and the next container starts with an empty
    stage. Without the mark in the object store it found shards and no LATEST and
    refused every start. A failed upload is logged; the cut goes on."""
    mark = first_cut_mark(store_root, cut_id)
    mark.parent.mkdir(parents=True, exist_ok=True)
    with open(mark, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"cut_id": cut_id}))
        fh.flush()
        os.fsync(fh.fileno())
    push = getattr(store, "push_local_file", None)
    if callable(push):
        try:
            push(mark.relative_to(Path(store_root)).as_posix())
        except Exception as exc:  # noqa: BLE001 - the cut itself does not depend on the mark
            logging.getLogger(__name__).warning("first-cut mark of %s not uploaded: %r", cut_id, exc)
    return mark


def clear_first_cut_marks(store_root: Path) -> list[str]:
    """Remove every first-cut mark (after a LATEST is committed they mean nothing)."""
    cuts = Path(store_root) / ROUND_CUTS
    removed = []
    if cuts.is_dir():
        for p in sorted(cuts.glob(f"*{FIRST_CUT_MARK}")):
            p.unlink(missing_ok=True)
            removed.append(p.name)
    return removed


def discard_unfinished_first_cut(store_root: Path) -> list[str] | None:
    """For a store without LATEST that holds round-cut entries: when every cut directory
    carries a first-cut mark (none was ever committed: the run died while writing its
    first cut), delete them and the marks and return what was deleted (the run starts
    at rollout 0). Any unmarked entry (a cut of an unfinished store, or an unknown
    file) returns None: the caller refuses to start."""
    root = Path(store_root)
    if read_latest(root) is not None:
        raise ValueError(f"{root} has {LATEST}: its first cut is committed")
    cuts = root / ROUND_CUTS
    entries = sorted(cuts.iterdir()) if cuts.is_dir() else []
    marks = {p.name for p in entries if p.is_file() and p.name.endswith(FIRST_CUT_MARK)}
    others = [p for p in entries if p.name not in marks]
    if any(not p.is_dir() or f"{p.name}{FIRST_CUT_MARK}" not in marks for p in others):
        return None
    deleted = []
    for p in others:
        shutil.rmtree(p)
        deleted.append(f"{ROUND_CUTS}/{p.name}")
    for name in sorted(marks):
        (cuts / name).unlink()
        deleted.append(f"{ROUND_CUTS}/{name}")
    return deleted


def stage_state_dir(state_dir: Path, staged: Path) -> Path:
    """Copy the snapshot files of ``state_dir`` (as :func:`write_snapshot` would take
    them) into a fresh ``staged`` directory; returns it."""
    state_dir, staged = Path(state_dir), Path(staged)
    if staged.exists():
        shutil.rmtree(staged)
    for rel in _tree_files(state_dir):
        (staged / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(state_dir / rel, staged / rel)
    staged.mkdir(parents=True, exist_ok=True)
    return staged


def directory_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())


def commit_budget(store: Any, pending_bytes: int | None) -> Any:
    """A context in which the commits of ``store`` on this thread may take as long as
    ``pending_bytes`` uncommitted bytes need (a store whose commit has a timeout, the
    Modal Volume, offers ``commit_budget``); a no-op for other stores."""
    from contextlib import nullcontext

    budget = getattr(store, "commit_budget", None)
    return budget(pending_bytes) if callable(budget) else nullcontext()


# ---------------------------------------------------------------------------
# run fingerprint (design §3): what must not change between the cut and the resume
# ---------------------------------------------------------------------------
def fingerprint_digest(fields: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(dict(fields), sort_keys=True, default=str).encode()).hexdigest()


# run-fingerprint keys added after cuts already existed, with the value every run had
# before the key was recorded: a cut without the key compares as that value.
# adam_eps: Megatron-LM's --adam-eps default (the Miles recipes inherited it or set the
# same value).
FINGERPRINT_KEYS_BEFORE_RECORDED: Mapping[str, Any] = {"adam_eps": 1e-08}


def fingerprint_diff(saved: Mapping[str, Any] | None, now: Mapping[str, Any]) -> dict[str, Any]:
    saved = dict(saved or {})
    for key, value in FINGERPRINT_KEYS_BEFORE_RECORDED.items():
        if key in now and now[key] is not None and key not in saved:
            saved[key] = value
    keys = sorted(set(saved) | set(now))
    return {k: {"cut": saved.get(k), "now": now.get(k)} for k in keys if saved.get(k) != now.get(k)}


# run-fingerprint keys --rl-resume-allow-config-change does not waive
UNWAIVABLE_FINGERPRINT_KEYS = frozenset({"expert_selection_sha256"})


def check_fingerprint(saved: Mapping[str, Any] | None, now: Mapping[str, Any], *,
                      allow_change: bool) -> dict[str, Any]:
    """Returns the differences (empty = identical). Raises :class:`ResumeRefused` on a
    difference unless ``allow_change`` (``--rl-resume-allow-config-change``)."""
    if saved is None:
        diff = {"run_fingerprint": {"cut": None, "now": "present"}}
    else:
        diff = fingerprint_diff(saved, now)
    pinned = sorted(set(diff) & UNWAIVABLE_FINGERPRINT_KEYS)
    if pinned:
        # the cut's trainable tensors are the slots of one expert selection: another
        # selection would load them onto other experts, so no flag lets that through
        raise ResumeRefused(f"the cut was taken with another {', '.join(pinned)}: "
                            + json.dumps({k: diff[k] for k in pinned}, sort_keys=True, default=str))
    if diff and not allow_change:
        raise ResumeRefused("the run configuration differs from the cut's "
                            f"({', '.join(sorted(diff))}); pass --rl-resume-allow-config-change "
                            "to resume anyway: " + json.dumps(diff, sort_keys=True, default=str)[:2000])
    return diff


def consumed_digest(group_ids: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(str(g) for g in group_ids)).encode()).hexdigest()


def check_lr_continues(expected: list[float] | None, applied: list[float] | None) -> str | None:
    """Design §4.5: the first resumed round trains with exactly the pointer's
    ``lr_at_next_round`` (bitwise; None = schedule cannot predict, not checked)."""
    if expected is None:
        return None
    if applied is None:
        return "the first resumed round reported no applied learning rate"
    if [float(x).hex() for x in applied] != [float(x).hex() for x in expected]:
        return f"first resumed round trained at lr {applied}, the cut expected {expected}"
    return None


def should_cut(rollout_id: int, *, every: int, final: bool = False, stop: bool = False) -> bool:
    """Cut at the safe point before ``rollout_id`` every ``every`` rounds, and always at
    the end (last round, our own stop)."""
    if every < 1:
        raise ValueError("--rl-cut-every must be >= 1")
    return rollout_id > 0 and (final or stop or rollout_id % every == 0)


# ---------------------------------------------------------------------------
# ResumeController: the round-cut controller of a run without --rl-elastic
# ---------------------------------------------------------------------------
@dataclass
class _Epochs:
    config_epoch: int = 0


class _JournalShim:
    def __init__(self) -> None:
        self.epochs = _Epochs()
        self.records: list[dict[str, Any]] = []


class ResumeController:
    """The recovery controller of a run (the ``--rl-elastic`` reconfiguration controller
    only mirrors its state dir through :func:`sync_flat_mirror` / :func:`restore_flat_mirror`).

    The surface :class:`~yeto.rl.adapters.miles.round_cut.RoundCutCheckpoint` needs,
    without the elastic controller: ``state_dir``, ``checkpoint_store`` (path),
    ``incarnation`` (``id`` + ``index``, 0 = first launch), ``recovery_required``,
    ``sync_checkpoint_store`` (snapshot + LATEST + commit + prune) and ``_record``.

    At construction, a store with ``LATEST`` is restored into the state dir (verified);
    a store that holds cuts but no ``LATEST`` is refused (never a silent restart at 0),
    except when they are all the marked, never committed first cut
    (:func:`discard_unfinished_first_cut`): those are deleted and the run starts at 0."""

    def __init__(self, *, state_dir: str | os.PathLike[str], store: CheckpointStore,
                 runtime_fingerprint: str = "", keep: int = DEFAULT_CUT_KEEP,
                 wall_clock: Callable[[], float] = time.time) -> None:
        if keep < 1:
            raise ValueError("--rl-cut-keep must be >= 1")
        self.state_dir = Path(state_dir).expanduser()
        self.store = store
        self.checkpoint_store = store.root
        self.runtime_fingerprint = runtime_fingerprint
        self.keep = int(keep)
        self.recovery_required: str | None = None
        self.journal = _JournalShim()
        self.last_store_sync: dict[str, Any] | None = None
        self._wall = wall_clock
        guard = store.hold_writer()  # no Volume remount by another process meanwhile (EPERM)
        try:
            store.root.mkdir(parents=True, exist_ok=True)
        finally:
            guard.release()
        store.reload()
        self.restored: dict[str, Any] | None = None
        # the files of a first round cut that never committed, deleted at start
        self.discarded_first_cut: list[str] | None = None
        latest = read_latest(store.root)
        started = time.monotonic()
        if latest is not None:
            self.restored = restore_snapshot(store.root, self.state_dir, latest)
            self.restored["latest"] = dict(latest)
            self.restored["seconds"] = time.monotonic() - started
        elif (store.root / ROUND_CUTS).is_dir() and any((store.root / ROUND_CUTS).iterdir()):
            discarded = discard_unfinished_first_cut(store.root)
            if discarded is None:
                raise StoreIntegrityError(f"{store.root} holds round cuts but no {LATEST}: refusing to "
                                          "start over at rollout 0 on top of an unfinished store")
            # a staged store: the cut's objects go first, its mark with the commit below.
            # A discard that dies in between leaves the mark, so the next start can
            # finish it (a push deletes in key order, which would take the mark first)
            remote = getattr(store, "delete_remote_tree", None)
            if callable(remote):
                for rel in discarded:
                    if not rel.endswith(FIRST_CUT_MARK):
                        remote(rel)
            store.commit()
            self.discarded_first_cut = discarded
            # the run starts at 0: a local state dir of the dead run (its pointer may
            # name the deleted cut) is moved aside, as a restore does
            if self.state_dir.exists() and any(self.state_dir.iterdir()):
                self.state_dir.rename(self.state_dir.with_name(
                    f"{self.state_dir.name}.prev-{int(time.time())}"))
        self.state_dir.mkdir(parents=True, exist_ok=True)
        previous = self._incarnations()
        self.incarnation = {"id": uuid.uuid4().hex[:12], "index": len(previous), "pid": os.getpid(),
                            "wall_time": self._wall()}
        with open(self.state_dir / INCARNATIONS, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(self.incarnation, sort_keys=True) + "\n")
        self.previous_incarnations = previous
        if self.discarded_first_cut is not None:
            self._record("checkpoint_store", tx_id=None, action="discard_unfinished_first_cut",
                         deleted=self.discarded_first_cut, store=str(store.root))
        if self.restored is not None:
            self._record("checkpoint_store", tx_id=None, action="restore", **{
                k: v for k, v in self.restored.items() if k != "latest"},
                latest_seq=int(latest["seq"]), store=str(store.root))

    def _incarnations(self) -> list[dict[str, Any]]:
        path = self.state_dir / INCARNATIONS
        if not path.is_file():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _record(self, kind: str, **fields: Any) -> dict[str, Any]:
        record = {"kind": kind, "seq": len(self.journal.records), "wall_time": self._wall(), **fields}
        self.journal.records.append(record)
        with open(self.state_dir / RESUME_JOURNAL, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True, default=str) + "\n")
        return record

    def sync_checkpoint_store(self, reason: str, *, skip_if_recovery: bool = False,
                              extra: Mapping[str, Any] | None = None,
                              defer_commit: bool = False, source_dir: Path | None = None) -> bool:
        """Snapshot the state dir into the store, then ``LATEST``, commit, prune. A
        failure is remembered (``last_store_sync``) and returned False: the previous
        LATEST stays valid.

        ``defer_commit``: stop after ``LATEST``; :meth:`commit_checkpoint_store` commits
        and prunes later (the round cut runs it off the round's critical path). Until
        then the store's committed LATEST is the previous one, so a crash in between
        resumes from the previous cut.

        ``source_dir``: snapshot this copy of the state dir instead (a round cut whose
        store sync runs later stages the state dir as it was at the cut)."""
        if skip_if_recovery and self.recovery_required:
            return False
        source = Path(source_dir) if source_dir is not None else self.state_dir
        info = {"incarnation": self.incarnation["id"], "incarnation_index": self.incarnation["index"],
                "reason": reason, "wall_time": self._wall(), **dict(extra or {})}
        pointer = source / "round-cut.json"
        if pointer.is_file():  # LATEST names the cut the snapshot's pointer names
            try:
                p = json.loads(pointer.read_text(encoding="utf-8"))
                info.setdefault("cut_id", p.get("cut_id"))
                info.setdefault("next_rollout_id", p.get("next_rollout_id"))
            except ValueError:
                pass
        try:
            result = write_snapshot(self.store, source, info, commit=not defer_commit)
            if defer_commit:
                self.last_store_sync = {**info, **result, "ok": True, "committed": False, "pruned": None}
                return True
            deleted = self._prune()
        except Exception as exc:  # noqa: BLE001
            self.last_store_sync = {**info, "ok": False, "error": repr(exc)}
            logging.getLogger(__name__).warning("checkpoint store sync (%s) failed: %r", reason, exc)
            return False
        self.last_store_sync = {**info, **result, "ok": True, "committed": True, "pruned": deleted}
        return True

    def commit_checkpoint_store(self) -> dict[str, Any]:
        """Commit a ``defer_commit`` sync, then prune (pruning only after the new LATEST
        is committed, so a failed commit never loses the previous cut). Thread-safe
        against the caller as long as nothing else writes to the store meanwhile.
        Returns (and remembers in ``last_store_sync``) the outcome; never raises."""
        sync = dict(self.last_store_sync or {})
        try:
            sync["commit_s"] = self.store.commit()
            sync["committed"] = True
            sync["pruned"] = self._prune()
        except Exception as exc:  # noqa: BLE001
            sync.update(ok=False, error=repr(exc))
            logging.getLogger(__name__).warning("checkpoint store commit (%s) failed: %r",
                                                sync.get("reason"), exc)
        self.last_store_sync = sync
        return sync

    def _prune(self) -> list[str]:
        """Housekeeping once a new LATEST is committed: old snapshots and cuts, and the
        first-cut marks (the first cut is committed now; the next commit drops them)."""
        marks = clear_first_cut_marks(self.store.root)
        deleted = prune(self.store.root, keep=self.keep, cut_ids_of=_snapshot_cut_id)
        if deleted or marks:  # an uploaded mark (mark_first_cut) leaves the object store with this commit
            self.store.commit()
            # a staged store's push deletes what this node uploaded; the shards ranks on
            # other nodes uploaded themselves (cut.push_shard_from_rank) go by prefix
            remote = getattr(self.store, "delete_remote_tree", None)
            if callable(remote):
                for rel in deleted:
                    if rel.startswith(ROUND_CUTS + "/"):
                        remote(rel)
        return deleted

    def close(self) -> None:
        return None


def _snapshot_cut_id(snapshot_dir: Path) -> str | None:
    pointer = snapshot_dir / "round-cut.json"
    if not pointer.is_file():
        return None
    return json.loads(pointer.read_text(encoding="utf-8")).get("cut_id")


# ---------------------------------------------------------------------------
# preemption notice (design 2.5): write a marker, do not try to save in 30 s
# ---------------------------------------------------------------------------
PREEMPT_MARKER = "PREEMPT-NOTICE.json"


def write_preempt_marker(store_root: Path, *, signal_name: str, incarnation: Mapping[str, Any],
                         rollout_id: int | None, store: CheckpointStore | None = None) -> dict[str, Any]:
    record = {"signal": signal_name, "incarnation": dict(incarnation), "rollout_id": rollout_id,
              "wall_time": time.time(), "saved": False}
    path = Path(store_root) / "preempt-notices"
    path.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(path / f"{incarnation.get('index', 0):04d}-{incarnation.get('id', 'x')}.json", record)
    if store is not None:
        try:
            store.commit()
        except Exception:  # noqa: BLE001
            pass
    return record


PREEMPT_WATCH_THREAD = "preempt-marker-watcher"


def watch_preempt_marker(controller: "ResumeController", *, environ: Mapping[str, str] | None = None,
                         poll_s: float = 0.5, out: Any = None) -> Any:
    """The preemption marker for a driver that never gets the signal.

    Modal sends SIGINT/SIGTERM to the container's main process only. A driver in
    a Ray actor (verl: the task runner) is neither that process nor its main
    thread, so :func:`install_preempt_handler` cannot catch it. The Modal runner
    turns the signal into the reclaim marker file (``YETO_SPOT_RECLAIM_MARKER``,
    set by the launcher on a resumable island); this daemon thread polls that
    file in the actor's process and, once it appears, writes the same store
    preemption marker as the handler (the next launch resumes from LATEST).
    Returns the started :class:`~.sampler_resume.ReclaimWatcher`, or None when
    the marker path is not set."""
    from .sampler_resume import RECLAIM_MARKER_ENV, ReclaimWatcher, reclaim_marker, reclaim_requested

    env = os.environ if environ is None else environ
    if not env.get(RECLAIM_MARKER_ENV):
        return None
    marker = reclaim_marker(env)

    def on_reclaim() -> None:
        rank = 0
        try:
            doc = json.loads(marker.read_text(encoding="utf-8"))
            name = signal_name(int(doc.get("signal")))
            rank = int(doc.get("rank") or 0)
        except (OSError, ValueError, TypeError, AttributeError):
            name = "unknown"
        # a multi-node island: the Modal runner of rank>0 relays its signal to rank 0
        source = "reclaim marker" if rank == 0 else f"reclaim marker, rank {rank}"
        record = write_preempt_marker(controller.checkpoint_store, signal_name=f"{name} ({source})",
                                      incarnation=controller.incarnation, rollout_id=None,
                                      store=controller.store)
        print(f"[yeto] rl_preempt_notice {json.dumps(record, sort_keys=True)}", file=out or sys.stdout,
              flush=True)

    return ReclaimWatcher(lambda: reclaim_requested(env), on_reclaim, poll_s=poll_s,
                          name=PREEMPT_WATCH_THREAD).start()


def signal_name(signum: int) -> str:
    import signal as _signal

    try:
        return _signal.Signals(int(signum)).name
    except ValueError:
        return f"signal {int(signum)}"


def install_preempt_handler(controller: "ResumeController", *, emit: Callable[..., Any] | None = None,
                            signals: Iterable[str] = ("SIGTERM", "SIGINT")) -> list[str]:
    """Design 2.5: on the platform's stop signal (Modal: SIGINT/SIGTERM, then a short
    grace before the kill) write only a preemption marker into the store and hand the
    signal on to the previous handler. No cut is attempted in the grace window: the
    next launch resumes from the newest complete cut (LATEST)."""
    import signal as _signal
    import threading

    if threading.current_thread() is not threading.main_thread():
        return []
    del emit  # no tape write from a signal handler (the tape writer may hold its lock)
    installed = []
    for name in signals:
        signum = getattr(_signal, name, None)
        if signum is None:
            continue
        previous = _signal.getsignal(signum)

        def handler(num, frame, _prev=previous, _name=name):
            try:
                record = write_preempt_marker(controller.checkpoint_store, signal_name=_name,
                                              incarnation=controller.incarnation, rollout_id=None,
                                              store=controller.store)
                print(f"[yeto] rl_preempt_notice {json.dumps(record, sort_keys=True)}", flush=True)
            except Exception:  # noqa: BLE001 - never block the shutdown
                pass
            if callable(_prev):
                return _prev(num, frame)
            if _prev == _signal.SIG_IGN:
                return None
            _signal.signal(num, _signal.SIG_DFL)
            os.kill(os.getpid(), num)
            return None

        _signal.signal(signum, handler)
        installed.append(name)
    return installed
