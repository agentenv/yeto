"""Policy releases: trainer -> sampler weight hand-off through the store.

A trainer island whose samplers run elsewhere releases every published policy
version into the checkpoint store; a sampler island loads the newest release
into its inference engines. The store is the one both islands already mount for
the sample buffer (local directory, bucket mount or Modal Volume), so the
hand-off needs no new network path. Layout under ``policy-releases/``:

* ``r<seq>-v<version>/``: the weights in the engine's load format, written by
  the engine adapter, then ``RELEASE.json`` in it (the release record). ``seq``
  counts the releases of the store (1, 2, ...). ``weights`` names the format:
  ``full`` (a whole HF checkpoint) or ``lora`` (an HF/PEFT adapter directory the
  sampler hot-swaps over its base weights);
* ``LATEST.json``: a copy of the newest release record, written last. It is the
  commit point: a reader never sees a release whose weights are incomplete.

The record carries the policy version (the engine weight version the sampler
stamps), the version-independent policy hash, the trainer's buffer read
position when it released (``buffer_selected``; the sampler's backlog is the
buffer length minus this position), ``sha256`` (the digest of the weight files,
:func:`directory_digest`; the sampler checks it before it loads; LoRA releases
only: reading a whole checkpoint back is as slow as loading it) and, when the
trainer has one, ``engine_checksum`` (the digest of the trainer engines' weight
read-back after this publish; a sampler that reads its own engines back after
the load must get the same value). ``files`` lists every weight file with its
size; ``buffer_shards`` is the trainer's read position per sampler shard when
the buffer is sharded (``sample_buffer`` module doc).

Complete releases only (rl-cross-site-sample-store): a reader loads a release
only when every file in ``files`` exists with that size, in the mount or as an
object. Otherwise (an upload still running, a store whose overwrite is not yet
visible) :class:`PolicyFollower` keeps the release it serves and tries again on
the next refresh. The check does not depend on the store's consistency model.
Records without ``files`` (written before it existed) are not checked.

A store with an object API (``CheckpointStore.objects``: an S3 bucket whose
mount may serve a stale copy of a replaced object) is read through that API:
``LATEST.json`` by key, and a release's weight files downloaded into a local
cache directory before the load (streamed to disk: a release may be hundreds of
GB). The trainer still writes through the mount
(each file is new and written once).

Synced trainers (several islands merged by a syncer) release through one
publisher, with the merged version: :mod:`.merged_release`.

A trainer that publishes the same version and hash again (a restart) releases
nothing. A trainer restored from an older cut publishes an older version with
other weights (a new lineage): that is a new release with a higher ``seq``.

:class:`PolicyFollower` is the sampler side: it loads a release when its ``seq``
differs from the one its engines serve. When the trainer stops, no new release
appears and the sampler keeps the last version.

Latency phases: the trainer side (:meth:`PolicyReleaseStore.release`)
and the sampler side (:meth:`PolicyFollower.refresh`) time their phases with
:class:`PhaseTimer` (``last_timings``, seconds); the islands write them in their
release and load events. They only measure: no phase changes its order or work.
Writing with a known LATEST (``cached_latest``, default on): the store has one
writer per release directory (one trainer, or the publisher of synced trainers,
:mod:`.merged_release`; a re-quantizer writes its own directory), so the writer
remembers the release it wrote last and does not reload the store (a Modal
Volume reload takes seconds) to read LATEST again. It still reloads and reads
LATEST for its first release in a process (a resumed trainer continues the
store's ``seq``), after a failed release, and when the LATEST it sees without a
reload is not the one it wrote (another writer). The weights, the record and
LATEST then go to the store in one commit: a reader never loads a release
whose files are not all there with their recorded sizes (``check_complete``),
so LATEST becoming visible with or before the weights only delays the load.
``cached_latest=False`` is the earlier behavior (reload before every release,
one commit for the weights and record, a second one for LATEST).

A load hook that checks the weight files itself while it copies them
(``verifies_files``, :func:`copy_with_digest`) reads a LoRA release once instead
of twice; the follower then skips its own check.

Staged releases: the trainer exports a full checkpoint into a
directory on its local disk, and :meth:`PolicyReleaseStore.release_staged`
publishes that directory: the weight files in one store put
(``CheckpointStore.put_directory``: through the trainer's mount and one commit;
a Modal Volume store that is not mounted, or that is asked to, takes it in one
``batch_upload`` instead, ``ModalVolumeStore.put_path``), then the record and
LATEST in one more (``put_files``). A reader still sees a release only once LATEST names
it and its files are complete. The upload runs
on a :class:`BackgroundReleaser` thread, so the trainer trains its next step
while the samplers' release is written; releases stay in version order (the next
one waits for the upload of the previous one). A trainer on several nodes may
leave the files on each node's disk instead; each node then uploads its own
share and the record is written only once every object is checked
(``release_staged(uploader=...)``, :mod:`.release_nodes`).

The exporter's completion marker (``.complete``, :data:`.hf_export.COMPLETE_MARKER`:
Miles' ``write_checkpoint_dir`` leaves it once every rank finished writing) is
taken out of a release directory before it is listed and put: no reader of a
release looks for it (``LATEST`` and the record's ``files`` are the commit
point), and put with the weights it became visible first (a store push moves a
directory's data files in name order, and an empty file lands at once), so the
store showed a "complete" release whose weights were still uploading.

Orphans: a trainer stopped between the weight upload and the record leaves a
release directory without ``RELEASE.json``. A release prunes every such
directory at or below the ``seq`` it just committed (the store's seq continues
from ``LATEST``, so no writer is still uploading there) that no kept release
needs as a delta base; one above that ``seq`` is left alone (it may be another
writer's upload in flight). A directory without a record never takes a kept
place. :attr:`PolicyReleaseStore.last_orphans_removed` names what a release
pruned this way.

Delta releases (``--rl-release-delta-full-every N``): a staged full
release may be uploaded as the bf16 delta against the trainer's previous release
(:class:`DeltaBase`, its files kept on the trainer's local disk;
:mod:`.release_delta`). The record's ``delta`` names the base and the digest of
every rebuilt file; ``files`` lists the delta files in the store. Each file is a
delta or whole on its own (a file whose delta is above half its size goes whole).
A release uploaded by node is encoded on the nodes, each against its own copy of
the base (:func:`node_encoding`, :mod:`.release_nodes`), into a record of the same
form. A reader with a
:class:`~.release_delta.DeltaMirror` rebuilds the release on its local disk
(:meth:`PolicyReleaseStore.resolve`) and loads that copy. Pruning keeps every
base a kept release needs. A restarted trainer continues the chain from
``LATEST`` (:meth:`DeltaChain.adopt`, :func:`delta_base_blocker`) when the
copies its nodes kept may hold it; each copy is checked against the digests of
``LATEST``'s files first, and a file whose copy differs goes whole.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
import shutil
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from yeto.rl.quant.schemes import BF16, RELEASE_DIR, W4A8_INT4_CHANNEL, release_dir_for

from . import file_verify
from .hf_export import COMPLETE_MARKER
from .object_store import DOWNLOAD_SUFFIX, ObjectStore, download_file, is_fatal_store_error, object_size
from .release_delta import DELTA, DeltaMirror, FileEntry, ReleaseDeltaError, delta_format, encode_directory
from .resume import CheckpointStore, _write_json_atomic, commit_paths

SCHEMA = "yeto.rl.policy-release/v1"
# Releases re-quantized from the BF16 ones (yeto.rl.quant.release) live in
# release_dir_for(scheme); a sampler follows the directory of the scheme it serves.
W4A8_RELEASE_DIR = release_dir_for(W4A8_INT4_CHANNEL)
LATEST = "LATEST.json"
RECORD = "RELEASE.json"
_RELEASE_NAME = re.compile(r"r(\d+)-v\d+")
_SHA256 = re.compile(r"[0-9a-f]{64}")
FULL = "full"
LORA = "lora"
MERGED_SUFFIX = ".merged"  # a LoRA release merged into the engine's base (sampler_checks._merged_lora writes it)
WEIGHT_FORMATS = (FULL, LORA)
_DIGEST_CHUNK = 1 << 20
DEFAULT_CACHE_DIR = "~/.cache/yeto/policy-releases"
DEFAULT_KEEP = 2  # releases a store keeps when nothing asks for more (one served, one loading)


def release_keep(max_policy_age: int | None, release_every: int | None = 1) -> int:
    """How many releases a trainer's store keeps: ``ceil(max_policy_age / release_every) + 1``,
    at least :data:`DEFAULT_KEEP`. A buffered group of a behavior version within the
    policy age then still has its release record after a restart (the restarted
    trainer names versions by the records it finds; a group whose version was pruned
    is passed over untrained as unidentified), and a sampler still downloading a
    version inside the age does not lose it to the prune. ``max_policy_age`` 0/None
    (no age gate): :data:`DEFAULT_KEEP`."""
    age = int(max_policy_age or 0)
    every = max(1, int(release_every or 1))
    if age <= 0:
        return DEFAULT_KEEP
    return max(DEFAULT_KEEP, -(-age // every) + 1)


# the yeto cache root that replaces ``~/.cache/yeto`` in the default (e.g. a process
# whose HOME points elsewhere shares the node's cache); unset: the default as is
CACHE_DIR_ENV = "YETO_CACHE_DIR"


def default_cache_dir(environ: Mapping[str, str] | None = None) -> Path:
    """:data:`DEFAULT_CACHE_DIR`, or ``$YETO_CACHE_DIR/policy-releases`` when that is set."""
    root = (os.environ if environ is None else environ).get(CACHE_DIR_ENV, "").strip()
    return Path(root).expanduser() / "policy-releases" if root else Path(DEFAULT_CACHE_DIR).expanduser()
# a delta larger than this share of the full release is not worth it: release in full
MAX_DELTA_RATIO = 0.5
# a sampler stops after this many releases in a row fail their digest checks
# (PolicyFollower: a delta rebuilt from its mirror, then rebuilt again from the full
# release in the store, downloaded again; a full release's file_sha256)
MAX_REBUILD_FAILURES = 3
DIGEST_WORKERS = 8  # files hashed at a time (file_digests)
_log = logging.getLogger(__name__)


def _release_seq(name: str) -> int:
    """The ``seq`` of a release directory name ``r<seq>-v<version>``."""
    return int(_RELEASE_NAME.fullmatch(name).group(1))


class PolicyReleaseError(RuntimeError):
    pass


def drop_writer_marker(directory: Path) -> bool:
    """Remove the exporter's completion marker (:data:`.hf_export.COMPLETE_MARKER`)
    from a release directory before it is listed and put (module doc); True when
    there was one."""
    marker = Path(directory) / COMPLETE_MARKER
    if not marker.is_file():
        return False
    marker.unlink()
    return True


@dataclass(frozen=True)
class PolicyRelease:
    seq: int
    version: int
    policy_hash: str
    path: str  # relative to the release root: "r<seq>-v<version>"
    buffer_selected: int | None = None
    # The buffer position these weights are trained up to: every group before it was
    # selected by a round the weights include (or passed over), none at or after it.
    # Read on the trainer's thread at the publication, not when the record is written:
    # ``buffer_selected`` of a staged release is the read position when its upload
    # ended, rounds later. A relaunch without a round cut reads the buffer on from
    # here. None: not recorded (an earlier yeto, or nothing was read yet).
    buffer_trained: int | None = None
    released_at: float = 0.0
    weights: str = FULL
    sha256: str | None = None  # None: not digested (a full checkpoint)
    engine_checksum: str | None = None
    files: dict[str, int] | None = None  # weight file (relative path) -> size in bytes
    buffer_shards: dict[str, int] | None = None  # sampler shard -> trainer read position
    # A release made from another one (a W4A8 re-quantization of a BF16 release):
    # {"release_dir", "seq", "version", "policy_hash", "scheme", ...}; None: trained weights.
    derived_from: dict[str, Any] | None = None
    # Who released it when the trainers sync (yeto.rl.engine.merged_release):
    # {"kind": "merged", "learner_id", "num_learners", "local_version"}; None: one trainer.
    origin: dict[str, Any] | None = None
    # A bf16 delta release (yeto.rl.engine.release_delta): {"base_seq", "base_path",
    # "base_version", "ratio", "files": {name: {"mode", "size", "sha256"}}}; the
    # directory holds the deltas, ``files`` above lists them. None: the weights themselves.
    delta: dict[str, Any] | None = None
    # sha256 of each weight file of a full release (``file_digests``: the full
    # releases of a delta chain); None: not digested file by file
    file_sha256: dict[str, str] | None = None
    # What the trainer declares about the weights beyond their bytes, e.g. the
    # partial-experts selection a Kimi-K3.1 release was trained with
    # (``{"expert_selection_sha256": ..., "partial_experts": {...}}``, INTERFACES 2.3);
    # a sampler bound to a selection refuses a release of another one. None: nothing declared.
    manifest: dict[str, Any] | None = None
    schema: str = SCHEMA

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "PolicyRelease":
        if record.get("schema") != SCHEMA:
            raise PolicyReleaseError(f"release schema {record.get('schema')!r} != {SCHEMA}")
        return cls(**{k: record[k] for k in record if k in cls.__dataclass_fields__})


def release_scheme(release: PolicyRelease) -> str:
    """The weight scheme of a release: ``derived_from.scheme`` of a derived
    release, else :data:`~yeto.rl.quant.schemes.BF16` (trained weights)."""
    return str((release.derived_from or {}).get("scheme") or BF16)


def _parsed_records(raws: Any) -> list[PolicyRelease]:
    found: dict[int, PolicyRelease] = {}
    for raw in raws:
        try:
            record = PolicyRelease.from_record(json.loads(raw))
        except (ValueError, TypeError, PolicyReleaseError):
            continue  # a torn or foreign record: not a release this trainer made
        found[record.seq] = record
    return [found[seq] for seq in sorted(found)]


def records_in_objects(objects: Any, release_dir: str = RELEASE_DIR) -> list[PolicyRelease]:
    """The release records (every ``RELEASE.json`` and ``LATEST``) in an object store, in
    ``seq`` order (:meth:`PolicyReleaseStore.records`; also the launcher's view)."""
    keys = [k for k in objects.list(f"{release_dir}/")
            if k.endswith(f"/{RECORD}") or k == f"{release_dir}/{LATEST}"]
    return _parsed_records(raw for raw in (objects.read(k) for k in keys) if raw is not None)


def trained_releases(records: Any) -> list[PolicyRelease]:
    """The policy versions a trainer published (not derived, with a policy hash): what
    ``merged_release.resumed_releases`` continues the numbering at and what
    ``--rl-init-from-release latest`` selects from."""
    return [r for r in records if r.derived_from is None and r.policy_hash]


class SchemeMismatch(PolicyReleaseError):
    """A release whose weight scheme is not the one the reader serves."""


def check_release_scheme(release: PolicyRelease, expected: str) -> None:
    """Raise :class:`SchemeMismatch` when ``release`` is not of scheme ``expected``."""
    actual = release_scheme(release)
    if actual != expected:
        raise SchemeMismatch(f"release r{release.seq}-v{release.version} has weight scheme {actual!r}; "
                             f"this reader serves {expected!r} (it follows the wrong release directory?)")


class PhaseTimer:
    """Wall seconds per named phase (``phase(name)`` adds to the name's total).
    ``as_dict()``: the totals in milliseconds precision, in first-use order."""

    def __init__(self, clock: Callable[[], float] = time.perf_counter) -> None:
        self.clock = clock
        self._totals: dict[str, float] = {}

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        started = self.clock()
        try:
            yield
        finally:
            self._totals[name] = self._totals.get(name, 0.0) + (self.clock() - started)

    def add(self, name: str, seconds: float) -> None:
        self._totals[name] = self._totals.get(name, 0.0) + float(seconds)

    def as_dict(self) -> dict[str, float]:
        return {name: round(value, 3) for name, value in self._totals.items()}


def _digested_files(root: Path) -> list[Path]:
    """The files :func:`directory_digest` covers, in its order (all but the record)."""
    return sorted(p for p in root.rglob("*") if p.is_file() and p.relative_to(root) != Path(RECORD))


def _digest_header(digest: Any, root: Path, path: Path) -> None:
    relative = path.relative_to(root).as_posix().encode("utf-8")
    digest.update(len(relative).to_bytes(8, "big") + relative)
    digest.update(os.path.getsize(path).to_bytes(8, "big"))


def directory_digest(directory: Path) -> str:
    """sha256 over every file under ``directory`` except the release record:
    relative path, size and bytes, in sorted path order."""
    digest = hashlib.sha256()
    root = Path(directory)
    for path in _digested_files(root):
        _digest_header(digest, root, path)
        with path.open("rb") as handle:
            while chunk := handle.read(_DIGEST_CHUNK):
                digest.update(chunk)
    return digest.hexdigest()


def copy_with_digest(source: Path, target: Path) -> str:
    """Copy every file under ``source`` into ``target`` (created; existing files are
    overwritten) and return :func:`directory_digest` of ``source``, reading each
    file once. The release record is copied but not digested, as there."""
    root, out = Path(source), Path(target)
    out.mkdir(parents=True, exist_ok=True)
    digested = set(_digested_files(root))
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        destination = out / path.relative_to(root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        hashed = path in digested
        if hashed:
            _digest_header(digest, root, path)
        with path.open("rb") as reader, destination.open("wb") as writer:
            while chunk := reader.read(_DIGEST_CHUNK):
                if hashed:
                    digest.update(chunk)
                writer.write(chunk)
    return digest.hexdigest()


class ReleaseIncomplete(PolicyReleaseError):
    """A release whose files are not all present with their recorded sizes yet."""


class ReleaseDigestMismatch(ReleaseDeltaError):
    """A full release whose weight files are not the released ones (``file_sha256``);
    the follower treats it like a failed delta rebuild (``PolicyFollower``)."""


LATEST_UNREAD = "latest_unread"  # ReleaseNotLoaded.reason: the poll of LATEST failed (no release judged)
# LATEST was read, but it is no release record
_DAMAGED_RECORD = (ValueError, TypeError, AttributeError, KeyError, PolicyReleaseError)


class ReleaseNotLoaded(PolicyReleaseError):
    """The load hook did not take this release, and the sampler may go on: the
    release scheme is not the one the engine serves, or a post-load check
    failed (``yeto.rl.engine.sampler_checks``). The follower keeps its served
    release and tries the newest one again on the next refresh. ``reason`` is
    a short machine-readable cause; ``fields``: more event fields (hashable values)."""

    def __init__(self, message: str, *, reason: str, fields: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.reason = reason
        self.fields = dict(fields or {})


def file_sizes(directory: Path) -> dict[str, int]:
    """{relative path: size} of every file under ``directory`` but the record."""
    root = Path(directory)
    return {p.relative_to(root).as_posix(): p.stat().st_size for p in sorted(root.rglob("*"))
            if p.is_file() and p.relative_to(root) != Path(RECORD)}


def _incomplete(release: PolicyRelease, sizes: dict[str, int | None]) -> ReleaseIncomplete | None:
    """The error for files of ``release.files`` that ``sizes`` lacks or sizes differently."""
    bad = sorted(name for name, size in (release.files or {}).items() if sizes.get(name) != size)
    if not bad:
        return None
    return ReleaseIncomplete(f"release r{release.seq}-v{release.version}: {len(bad)} of "
                             f"{len(release.files or {})} files missing or of another size (first: {bad[0]})")


def part_of(release: PolicyRelease, names: Iterable[str]) -> PolicyRelease:
    """``release`` as a record of just the files ``names`` (its ``files`` and
    ``file_sha256`` cut to them), for the checks of a partial download."""
    from dataclasses import replace

    keep = set(names)
    files = None if release.files is None else {n: s for n, s in release.files.items() if n in keep}
    digests = None if release.file_sha256 is None else {
        n: d for n, d in release.file_sha256.items() if n in keep}
    return replace(release, files=files, file_sha256=digests)


def check_complete(release: PolicyRelease, directory: Path) -> None:
    """Raise :class:`ReleaseIncomplete` unless every recorded file is in ``directory``
    with its recorded size (no check for a record without ``files``)."""
    if release.files is None:
        return
    root = Path(directory)
    sizes = {name: (root / name).stat().st_size if (root / name).is_file() else None for name in release.files}
    if (error := _incomplete(release, sizes)) is not None:
        raise error


def file_digests(directory: Path, names: Iterable[str] | None = None, *,
                 workers: int = DIGEST_WORKERS, mode: str = file_verify.FULL) -> dict[str, str | None]:
    """{relative path: sha256} of ``names`` (default: every file but the record)
    under ``directory``, ``workers`` files at a time. ``mode`` (:mod:`.file_verify`):
    ``full`` (the default here, the writer's digest) hashes every file; under
    ``YETO_VERIFY=fast`` it records each digest so a later check of the same
    unchanged file on this disk reuses it."""
    root = Path(directory)
    names = sorted(file_sizes(root)) if names is None else sorted(names)
    got = file_verify.digests([root / name for name in names], mode=mode, workers=workers)
    return {name: got[os.fspath(root / name)] for name in names}


def check_release_files(release: PolicyRelease, directory: Path, *, mode: str | None = None) -> None:
    """Raise when the weight files differ from the ones the trainer released:
    the release digest (``sha256``) or each file's (``file_sha256``).

    ``mode`` (``YETO_VERIFY``, :mod:`.file_verify`): ``full`` (default) hashes
    every file, ``fast`` reuses the digest of a file unchanged since this disk
    hashed it (a spot placement, an earlier load of the same download), ``off``
    checks the recorded sizes only."""
    mode = file_verify.verify_mode() if mode is None else mode
    if mode == file_verify.OFF:  # sizes were checked when the release was resolved (check_complete)
        return
    if release.sha256 is not None:
        check_release_digest(release, directory_digest(directory))
    if release.file_sha256:
        actual = file_digests(directory, release.file_sha256, mode=mode,
                              workers=file_verify.hash_workers(default=DIGEST_WORKERS))
        bad = sorted(name for name, digest in release.file_sha256.items() if actual[name] != digest)
        if bad:
            raise ReleaseDigestMismatch(f"release r{release.seq}-v{release.version}: {len(bad)} of "
                                        f"{len(actual)} weight files differ from the released sha256 "
                                        f"(first: {bad[0]})", file=bad[0])


def check_release_digest(release: PolicyRelease, actual: str) -> None:
    """Raise when ``actual`` (a :func:`directory_digest`) is not the released one
    (no check for a release without ``sha256``)."""
    if release.sha256 is not None and actual != release.sha256:
        raise PolicyReleaseError(f"release r{release.seq}-v{release.version}: weight files "
                                 f"sha256 {actual} != released {release.sha256}")


@dataclass(frozen=True)
class DeltaBase:
    """The previous release of this trainer and its full weight files on local
    disk: the base of the next delta release (``release_delta`` module doc). A
    release uploaded by node encodes on each node against its own copy of the
    release (``release_nodes``); ``directory`` is then the head node's copy.
    ``digests``: {file: sha256} each file in ``directory`` must have to be a
    delta's base (a copy an earlier process left, :meth:`DeltaChain.adopt`); a
    file whose copy differs goes whole. None: not checked (the files this
    process staged itself)."""

    release: PolicyRelease
    directory: Path
    digests: Mapping[str, str] | None = None


def delta_field(base: PolicyRelease, entries: Mapping[str, FileEntry], ratio: float) -> dict[str, Any]:
    """The record's ``delta`` of a release whose files ``entries`` are deltas against
    ``base`` or whole (``PolicyRelease.delta``)."""
    return {"base_seq": base.seq, "base_path": base.path, "base_version": base.version,
            "ratio": round(float(ratio), 6), "files": {n: e.to_dict() for n, e in sorted(entries.items())}}


def release_file_digests(release: PolicyRelease) -> dict[str, str] | None:
    """{file: sha256} of the files a release holds (rebuilt, for a delta release),
    None when the record has no digest of each file."""
    if release.delta is not None:
        return {name: str(entry["sha256"]) for name, entry in release.delta["files"].items()}
    return None if not release.file_sha256 else dict(release.file_sha256)


# why a restarted trainer's delta chain does not continue from the store's LATEST
NO_RELEASE = "no_release"  # the store holds no release
NOT_TRAINED_FULL = "not_a_trained_full_release"  # a LoRA adapter, or derived from another release
NO_FILE_DIGESTS = "no_file_digests"  # no sha256 of each file (an earlier yeto, or no delta chain)


def delta_base_blocker(release: PolicyRelease | None) -> str | None:
    """Why a restarted trainer cannot continue its delta chain from ``release`` (the
    store's ``LATEST``; :meth:`DeltaChain.adopt`): :data:`NO_RELEASE`,
    :data:`NOT_TRAINED_FULL`, or :data:`NO_FILE_DIGESTS` (a copy of it on a node
    could not be checked against the release). None: it can."""
    if release is None:
        return NO_RELEASE
    if release.weights != FULL or release.derived_from is not None:
        return NOT_TRAINED_FULL
    try:
        digests = release_file_digests(release)
    except (KeyError, TypeError, AttributeError):  # a malformed record names no usable digests
        digests = None
    if not digests or not all(isinstance(v, str) and _SHA256.fullmatch(v) for v in digests.values()):
        return NO_FILE_DIGESTS
    return None


def node_encoding(base: DeltaBase | None, *, fmt: int | None = None) -> dict[str, Any]:
    """What each node does with its files before it uploads them, for a release of a
    delta chain uploaded by node (``release_nodes.upload_node_share(encode=...)``;
    JSON, it travels to the nodes): ``base`` (the stamp ``{"seq", "path"}`` of the
    release the deltas go against, None: a full release, every file whole),
    ``base_sha256`` (each file's digest in that release, None: unknown, not checked)
    and ``fmt`` (the delta format, :func:`.release_delta.delta_format` of this process).
    Every node reports each file's sha256 either way."""
    fmt = delta_format() if fmt is None else int(fmt)
    if base is None:
        return {"base": None, "base_sha256": None, "fmt": fmt}
    return {"base": {"seq": int(base.release.seq), "path": str(base.release.path)},
            "base_sha256": release_file_digests(base.release), "fmt": fmt}


@dataclass(frozen=True)
class NodeUpload:
    """What the nodes put into the store for one release
    (``release_nodes.publish_node_shares``; ``release_staged(uploader=...)``):
    ``files`` = {object name: size} (the record's ``files``); ``entries`` =
    {release file: its :class:`~.release_delta.FileEntry`} when the nodes encoded or
    digested their files (a release of a delta chain), else None; ``nodes`` =
    {host: what that node did} (files, deltas, reasons, seconds), for the event."""

    files: dict[str, int]
    entries: dict[str, FileEntry] | None = None
    nodes: dict[str, dict[str, Any]] | None = None


class DeltaChain:
    """Trainer side of delta releases: which earlier release the next one is a
    delta of. Every ``full_every``-th release is full (a sampler that starts or
    falls behind rebuilds at most ``full_every - 1`` deltas); the others are
    deltas against the release before them. After each upload the staged
    directory becomes the next base (:meth:`advance`) and the older base's files
    are deleted, so the trainer's disk holds at most two staged releases."""

    def __init__(self, full_every: int) -> None:
        if int(full_every) < 2:
            raise ValueError("a delta chain needs full_every >= 2")
        self.full_every = int(full_every)
        self._base: DeltaBase | None = None
        self._adopted: Path | None = None  # an adopted base: not this chain's to delete
        self._since_full = 0  # deltas since the last full release

    def base(self) -> DeltaBase | None:
        """The base of the next release; None: the next release is full."""
        if self._base is None or self._since_full + 1 >= self.full_every:
            return None
        return self._base

    def adopt(self, release: PolicyRelease, directory: str | os.PathLike[str], *,
              since_full: int = 0, digests: Mapping[str, str] | None = None) -> None:
        """Start the chain from a release that is already in the store and whose
        files are readable at ``directory``: the trainer's first
        release of the process is then a delta against it instead of a full
        upload. The usual cases are the base policy (version 0) that both sides
        hold -- the sampler's own copy of the base checkpoint -- so the first
        cross-cloud update sends only the words the first optimizer step moved,
        and a relaunched trainer's node baselines of the store's ``LATEST``
        (``release_baseline``), so its first release is a delta as before the
        relaunch. ``advance`` deletes a base this chain staged itself, never an
        adopted directory. ``since_full``: the deltas from the last full release
        up to and including ``release`` (``PolicyReleaseStore.delta_depth``), so a
        restarted trainer keeps the ``full_every`` bound of the chain it continues.
        ``digests``: the sha256 each file in ``directory`` must have
        (:class:`DeltaBase`; a copy an earlier process left): a file whose copy
        differs goes whole."""
        if self._base is not None:
            raise ValueError("the delta chain already has a base")
        self._base = DeltaBase(release, Path(directory), None if digests is None else dict(digests))
        self._adopted = Path(directory)
        self._since_full = max(0, int(since_full))

    @property
    def since_full(self) -> int:
        """The deltas since the last full release, up to and including the base."""
        return self._since_full

    def advance(self, release: PolicyRelease | None, staged: Path) -> bool:
        """Record the upload of ``staged`` (``release``: what the store now holds;
        None when nothing was released). True: ``staged`` is kept as the next base."""
        if release is None:
            return False
        previous, self._base = self._base, DeltaBase(release, Path(staged))
        self._since_full = 0 if release.delta is None else self._since_full + 1
        if (previous is not None and previous.directory != Path(staged)
                and previous.directory != self._adopted):
            shutil.rmtree(previous.directory, ignore_errors=True)
        return True


def store_cache_key(store: Any) -> str:
    """The sub-directory of :data:`DEFAULT_CACHE_DIR` a store's downloads live in:
    a short digest of the store's identity (its URI for an object store, else its
    resolved root). Release names (``r<seq>-v<version>``) repeat from run to run, so a
    node that serves several runs must never reuse another run's download."""
    identity = getattr(store, "uri", None) or str(Path(getattr(store, "root", ".")).expanduser().resolve())
    return hashlib.sha256(str(identity).encode("utf-8")).hexdigest()[:16]


# Releases a reader of this process holds (``PolicyReleaseStore.pinned``): a writer of
# the same store and release directory in this process does not prune them. The
# scoped re-quantizer runs beside the trainer and reads a BF16 release for longer
# than the trainer's release interval can be; unpinned, every source it reads would
# be pruned mid-conversion and the quantized side never publish. In memory only.
_PINS: dict[tuple[str, str], dict[str, int]] = {}
_PINS_LOCK = threading.Lock()


class PolicyReleaseStore:
    """Writes (trainer) and reads (sampler) the releases in one store.
    ``cache_dir``: where a store with an object API downloads a release to; the
    default is :func:`default_cache_dir` (``$YETO_CACHE_DIR``) keyed by the store (:func:`store_cache_key`).
    ``release_dir``: the release directory in the store
    (:func:`~yeto.rl.quant.schemes.release_dir_for` of the scheme)."""

    def __init__(self, store: CheckpointStore, *, keep: int = DEFAULT_KEEP,
                 clock: Callable[[], float] = time.time,
                 cache_dir: str | os.PathLike[str] = DEFAULT_CACHE_DIR,
                 release_dir: str = RELEASE_DIR,
                 timer: Callable[[], float] = time.perf_counter,
                 cached_latest: bool = True, mirror: DeltaMirror | None = None) -> None:
        if int(keep) < 1:
            raise ValueError("keep must be >= 1")
        self.store = store
        self.mirror = mirror  # sampler side: where delta releases are rebuilt
        self._bases: dict[str, str] = {}  # delta release name -> its base (this writer)
        self.keep = int(keep)
        self.clock = clock
        self.release_dir = str(release_dir)
        self.root = Path(store.root) / self.release_dir
        self.timer = timer
        self.cached_latest = bool(cached_latest)
        self._written: PolicyRelease | None = None  # the release this process wrote last
        # release directory names in the store, oldest first (staged releases prune by it:
        # the mount of a store that bypasses it does not list them); None: not read yet
        self._names: list[str] | None = None
        # of ``_names``: the directories that held no RELEASE.json when listed (orphans,
        # module doc); a release this process put always has its record
        self._recordless: set[str] = set()
        # the directories without a record the last release removed (module doc, orphans)
        self.last_orphans_removed: list[str] = []
        # how the last release() found LATEST: "cached", "reloaded" (first release,
        # after a failure, or cached_latest off) or "other_writer"
        self.last_latest_source: str | None = None
        # seconds per phase of the last release() that wrote a release (module doc)
        self.last_timings: dict[str, float] = {}
        self.last_visible_at: float | None = None  # wall time LATEST named the last staged release
        # {host: what that node did} of the last release uploaded by node (NodeUpload.nodes)
        self.last_node_upload: dict[str, dict[str, Any]] | None = None
        # direct-stream metadata of the last release published via direct_stream (None when off)
        self.last_direct_stream: dict[str, Any] | None = None
        # the release the engines serve (``mark_served``): a download never drops it,
        # its files are what a restart or a whole reload reads
        self.serving: str | None = None
        self.resumed_files = 0  # files the last download found whole from an earlier, failed one
        self.cache_dir = Path(cache_dir).expanduser()
        if str(cache_dir) == DEFAULT_CACHE_DIR:  # the shared default: one sub-directory per store
            self.cache_dir = default_cache_dir() / store_cache_key(store)
        if self.release_dir != RELEASE_DIR:  # its own cache: the prune below drops other directories
            self.cache_dir /= self.release_dir

    def resolve(self, release: PolicyRelease, *, from_store: bool = False,
                only: Iterable[str] | None = None) -> Path:
        """The release's weight directory on this island: in the store mount, or
        downloaded from the store's object API; a delta release is rebuilt in the
        mirror (``release_delta.DeltaMirror``). Raises :class:`ReleaseIncomplete`
        when a recorded file (or a base record) is missing or of another size, and
        ``ReleaseDeltaError`` when a rebuilt file is not the released one.
        ``from_store``: download again (not from an earlier download), and rebuild a
        delta release from the full release in the store (not from a rebuilt copy).
        ``only``: download just these files of a full release (a trainer node's
        pipeline stage, ``init_from_release``), into a directory of their own; a
        mount (all files are there) and a delta release (rebuilt whole) ignore it."""
        downloads = self.store.objects is not None and not callable(getattr(self.store.objects, "local_path_for", None))
        if from_store and downloads:
            self._prune_cache(keep=())
        if release.delta is None:
            return self._stored(release, only=only)
        if self.mirror is None:
            raise PolicyReleaseError(f"release r{release.seq}-v{release.version} is a delta "
                                     "release: this reader has no mirror to rebuild it in")
        directory = self.mirror.materialize(release, record_of=self._record_at, from_store=from_store,
                                            weights_dir=lambda r: self._stored(r, prune_cache=False))
        if downloads:
            self._prune_cache(keep=())
        return directory

    def _stored(self, release: PolicyRelease, *, prune_cache: bool = True,
                only: Iterable[str] | None = None) -> Path:
        """The release directory as stored (for a delta release: the deltas)."""
        objects = self.store.objects
        local_path = getattr(objects, "local_path_for", None)
        if objects is None or callable(local_path):
            directory = (self.root / release.path if objects is None else
                         Path(local_path(f"{self.release_dir}/{release.path}")))
            if not directory.is_dir():
                raise ReleaseIncomplete(f"release {release.path}: missing directory {directory}")
            check_complete(release, directory)
            return directory
        return self._download(objects, release, prune_cache=prune_cache, only=only)

    def read_release_file(self, release: PolicyRelease, name: str) -> bytes | None:
        """One file of ``release`` from the store (None when it has none), e.g. its index
        before a download of part of it (``resolve(only=...)``)."""
        objects = self.store.objects
        if objects is not None:
            return objects.read(f"{self.release_dir}/{release.path}/{name}")
        path = self.root / release.path / name
        return path.read_bytes() if path.is_file() else None

    def delta_depth(self, release: PolicyRelease, *, limit: int) -> int:
        """The deltas from the last full release up to and including ``release``
        (0 for a full release), following the records' bases; ``limit`` when the
        chain is at least that long or a base record cannot be read."""
        depth, link = 0, release
        while link.delta is not None and depth < limit:
            depth += 1
            try:
                link = self._record_at(str(link.delta["base_path"]))
            except Exception:  # noqa: BLE001 -- unknown depth: the caller's bound applies
                return limit
        return min(depth, limit)

    def _record_at(self, path: str) -> PolicyRelease:
        """The record in release directory ``path`` (a delta's base)."""
        objects = self.store.objects
        if objects is not None:
            raw = objects.read(f"{self.release_dir}/{path}/{RECORD}")
        else:
            record = self.root / path / RECORD
            raw = record.read_bytes() if record.is_file() else None
        if raw is None:
            raise ReleaseIncomplete(f"release {path}: no record (pruned, or not yet visible)")
        return PolicyRelease.from_record(json.loads(raw))

    def _download(self, objects: ObjectStore, release: PolicyRelease, *,
                  prune_cache: bool = True, only: Iterable[str] | None = None) -> Path:
        """Download every object of the release into ``cache_dir/<path>`` (once:
        a complete download is renamed into place) after dropping older downloads
        (unless ``prune_cache`` is false: a delta chain needs its bases).
        The recorded files are checked against the object sizes first.
        ``only``: just these files, into ``cache_dir/<path>.part-<digest of the names>``
        (a complete copy is never mistaken for a part, nor a part for another)."""
        if only is not None:
            wanted = sorted(set(only))
            release = part_of(release, wanted)
            tag = hashlib.sha256("\n".join(wanted).encode("utf-8")).hexdigest()[:12]
            target = self.cache_dir / f"{release.path}.part-{tag}"
        else:
            target = self.cache_dir / release.path
        if not target.is_dir():
            prefix = f"{self.release_dir}/{release.path}/"
            keys = objects.list(prefix)
            if only is not None:
                keys = [key for key in keys if key[len(prefix):] in set(wanted)]
            if not keys:
                raise ReleaseIncomplete(f"release r{release.seq}-v{release.version}: no objects under {prefix}")
            if release.files is not None:
                listed = {key[len(prefix):] for key in keys}
                sizes = {name: object_size(objects, prefix + name) if name in listed else None
                         for name in release.files}
                if (error := _incomplete(release, sizes)) is not None:
                    raise error
            staging = self.cache_dir / f".{target.name}.partial"
            if prune_cache:  # free older downloads first (two 207 GB Kimi-K3.1 releases fill a
                self._prune_cache(keep=(staging.name,))  # sampler's disk); never the served one
            # a download that failed part way is resumed: a file at its final name was
            # renamed there whole (object_store.DOWNLOAD_SUFFIX), and with the record's
            # sizes it is kept only at its recorded size; a 207 GB release whose last
            # file failed is not fetched again from the start (16 samplers would pull
            # 16 x 207 GB again from the store)
            keys = self._still_needed(release, prefix, keys, staging)
            if release.files is not None:  # before the first byte: no ENOSPC half way (disk_space)
                from . import disk_space

                disk_space.check_free(self.cache_dir, sum(int(release.files.get(key[len(prefix):], 0))
                                                          for key in keys),
                                      f"download of release r{release.seq}-v{release.version}")

            def fetch(key: str) -> None:
                path = staging / key[len(prefix):]
                path.parent.mkdir(parents=True, exist_ok=True)
                part = Path(f"{path}{DOWNLOAD_SUFFIX}")
                if not download_file(objects, key, part):
                    raise ReleaseIncomplete(f"release object {key} disappeared during the download")
                part.replace(path)

            # several files at once: one file tops out near 100 MB/s on R2
            # (TransferSettings), a 207 GB Kimi-K3.1 release took 28 minutes file by file;
            # an object API with read_files (s3_store) also spreads them over processes
            transfer = getattr(objects, "transfer", None)
            workers = max(1, min(int(getattr(transfer, "file_concurrency", 1) or 1), len(keys)))
            read_files = getattr(objects, "read_files", None)
            if read_files is not None:
                items = []
                for key in keys:
                    path = staging / key[len(prefix):]
                    path.parent.mkdir(parents=True, exist_ok=True)
                    items.append((key, path))
                missing = read_files(items)
                if missing:
                    raise ReleaseIncomplete(f"release object {missing[0]} disappeared during the download")
            elif workers <= 1:
                for key in keys:
                    fetch(key)
            else:
                from concurrent.futures import ThreadPoolExecutor

                with ThreadPoolExecutor(workers, thread_name_prefix="yeto-release-get") as pool:
                    for future in [pool.submit(fetch, key) for key in keys]:
                        future.result()
            check_complete(release, staging)
            staging.replace(target)
        if prune_cache:
            self._prune_cache(keep=(target.name,))
        return target

    def _still_needed(self, release: PolicyRelease, prefix: str, keys: list[str], staging: Path) -> list[str]:
        """The keys of ``release`` whose file is not in ``staging`` already (an earlier,
        failed download); leftovers of interrupted files are removed."""
        if not staging.is_dir():
            return keys
        for leftover in staging.rglob(f"*{DOWNLOAD_SUFFIX}"):
            leftover.unlink(missing_ok=True)
        sizes = release.files or {}
        need = []
        for key in keys:
            path = staging / key[len(prefix):]
            name = key[len(prefix):]
            if path.is_file() and (name not in sizes or path.stat().st_size == sizes[name]) and name != RECORD:
                continue
            need.append(key)
        self.resumed_files = len(keys) - len(need)
        return need

    def mark_served(self, release: PolicyRelease) -> None:
        """The engines serve ``release`` now (a load succeeded): drop the other
        downloads and the overlays of releases no longer served."""
        self.serving = release.path
        if self.store.objects is None or not self.cache_dir.is_dir():
            return
        self._prune_cache(keep=(release.path,))
        for old in self.cache_dir.iterdir():
            if (old.is_dir() and old.name.endswith(".overlay")
                    and old.name[:-len(".overlay")] != release.path):
                shutil.rmtree(old, ignore_errors=True)

    def _prune_cache(self, keep: tuple[str, ...]) -> None:
        """Drop the cached downloads except ``keep``, the served release
        (``serving``: until a new release is loaded, a restart or a whole reload
        of the engines reads the served one's files) and the releases a reader of
        this process pinned (:meth:`pinned`: e.g. one an engine is loading), each
        with the merged checkpoint of a LoRA release (``<name>.merged``, what the
        engine loads of it)."""
        keep = (*keep, self.serving) if self.serving else keep
        keep = (*keep, *self._pinned_names())
        keep = (*keep, *(f"{name}{MERGED_SUFFIX}" for name in keep))
        for old in self.cache_dir.iterdir() if self.cache_dir.is_dir() else ():
            # The cache of another release directory (e.g. W4A8_RELEASE_DIR under the
            # default one) belongs to another store: never drop it here.
            # An overlay (``release_overlay``: symlinks and an index) stays: the engine
            # compares the next release with the overlay it serves.
            if (old.is_dir() and old.name not in keep and not old.name.startswith(RELEASE_DIR)
                    and not old.name.endswith(".overlay")):
                shutil.rmtree(old, ignore_errors=True)

    def _pin_key(self) -> tuple[str, str]:
        return store_cache_key(self.store), self.release_dir

    @contextmanager
    def pinned(self, release: PolicyRelease) -> Iterator[None]:
        """Keep ``release`` from this process's prunes of the store while the block runs."""
        key = self._pin_key()
        with _PINS_LOCK:
            names = _PINS.setdefault(key, {})
            names[release.path] = names.get(release.path, 0) + 1
        try:
            yield
        finally:
            with _PINS_LOCK:
                names = _PINS.get(key, {})
                names[release.path] -= 1
                if names[release.path] <= 0:
                    del names[release.path]
                if not names:
                    _PINS.pop(key, None)

    def _pinned_names(self) -> set[str]:
        with _PINS_LOCK:
            return set(_PINS.get(self._pin_key(), ()))

    def latest(self) -> PolicyRelease | None:
        objects = self.store.objects
        if objects is not None:
            raw = objects.read(f"{self.release_dir}/{LATEST}")
            return None if raw is None else PolicyRelease.from_record(json.loads(raw))
        self.store.reload()
        path = self.root / LATEST
        if not path.is_file():
            return None
        return PolicyRelease.from_record(json.loads(path.read_text(encoding="utf-8")))

    def records(self) -> list[PolicyRelease]:
        """The release records still in the store (pruning keeps the newest
        ``keep``) and LATEST, in ``seq`` order. A restarted trainer restores its
        published versions from them."""
        objects = self.store.objects
        if objects is not None:
            return records_in_objects(objects, self.release_dir)
        raws: list[bytes | str] = []
        self.store.reload()
        if self.root.is_dir():
            paths = [p / RECORD for p in self.root.iterdir()
                     if p.is_dir() and _RELEASE_NAME.fullmatch(p.name)] + [self.root / LATEST]
            raws = [p.read_bytes() for p in paths if p.is_file()]
        return _parsed_records(raws)

    def release(self, version: int, policy_hash: str, write: Callable[[Path], None], *,
                buffer_selected: int | None = None, buffer_trained: int | None = None,
                weights: str = FULL,
                engine_checksum: str | None = None,
                buffer_shards: dict[str, int] | None = None,
                derived_from: dict[str, Any] | None = None,
                origin: dict[str, Any] | None = None,
                manifest: dict[str, Any] | None = None) -> PolicyRelease | None:
        """Write the weights with ``write(directory)``, then the record (it lists the
        weight files and their sizes), then LATEST. ``manifest``: the record's
        ``manifest`` (class doc).

        Returns None (writes nothing) when the latest release is this version and hash."""
        version = int(version)
        if not policy_hash:
            raise ValueError("policy_hash must be non-empty")
        if weights not in WEIGHT_FORMATS:
            raise ValueError(f"weights must be one of {WEIGHT_FORMATS}, not {weights!r}")
        timer = PhaseTimer(self.timer)
        with timer.phase("read_latest_s"):
            latest = self._latest_for_release()
        if latest is not None and (latest.version, latest.policy_hash) == (version, policy_hash):
            self._written = latest  # LATEST is known: the next release need not read it again
            return None
        self._written = None  # until this release is committed
        guard = self.store.hold_writer()  # no Volume reload drops the files before the commit
        try:
            record = self._write_release(timer, latest, version, policy_hash, write, weights=weights,
                                         buffer_selected=buffer_selected,
                                         buffer_trained=buffer_trained,
                                         engine_checksum=engine_checksum,
                                         buffer_shards=buffer_shards, derived_from=derived_from,
                                         origin=origin, manifest=manifest)
        finally:
            guard.release()
        self._written = record
        self.last_timings = timer.as_dict()
        return record

    def plan_next_release(self, version: int, policy_hash: str) -> tuple[int, str] | None:
        """Predict the ``(seq, path)`` of the next staged release without mutating the store.

        Returns None when the effective latest release already has ``(version, policy_hash)``.
        Considers ``self._written`` alongside the store's ``LATEST`` so consecutive
        direct-stream releases without synchronous store archiving still advance ``seq``.
        """
        version = int(version)
        latest = self._latest_for_release()
        if self._written is not None and (latest is None or self._written.seq > latest.seq):
            latest = self._written
        if latest is not None and (latest.version, latest.policy_hash) == (version, str(policy_hash)):
            return None
        seq = 1 if latest is None else latest.seq + 1
        return seq, f"r{seq}-v{version}"

    def release_staged(self, version: int, policy_hash: str, staged: Path, *,
                       position: Callable[[], tuple[int | None, dict[str, int] | None]],
                       buffer_trained: int | None = None,
                       weights: str = FULL, engine_checksum: str | None = None,
                       origin: dict[str, Any] | None = None,
                       delta_base: DeltaBase | None = None,
                       digest_full: bool = False,
                       manifest: dict[str, Any] | None = None,
                       uploader: Callable[[str], dict[str, int]] | None = None,
                       direct_stream: Any = None,
                       archive_mode: str = "sync",
                       archive_queue: Any = None) -> PolicyRelease | None:
        """Publish the weights already written into the local directory ``staged``
        (module doc, staged releases): the weight files go into the store first;
        then the record, in the release directory and as LATEST, in one put.
        ``position()`` is called between the two: ``(buffer_selected,
        buffer_shards)`` then include the rounds the trainer took while the weights
        uploaded, so a sampler's backlog cap lifts with this release. It must not
        wait for the trainer's next round: that round may wait for groups the
        samplers write only after this record lifts their cap (a Miles trainer reads
        the position its driver kept after the last finished round). ``staged``
        keeps its files.

        ``delta_base``: upload the bf16 delta of ``staged`` against this earlier
        release instead of the weights (``release_delta``); a file whose delta is
        above :data:`MAX_DELTA_RATIO` of it goes whole, and a release where no file
        took a delta is a full release. The record's ``delta`` names the base. The
        base stays in the store while a kept release needs it.

        ``digest_full``: a full release records the sha256 of each weight file
        (``file_sha256``), which the follower checks before it loads the release.

        ``uploader(prefix)``: the weight files are on several nodes
        (:mod:`.release_nodes`); it puts every node's share under the store key
        ``prefix`` (the release directory), checks the objects and returns
        ``{name: size}`` or a :class:`NodeUpload` for the record, instead of one put
        of ``staged``. It raises when a node's share did not arrive whole: nothing
        more is written. With ``delta_base`` or ``digest_full`` it is called as
        ``uploader(prefix, encode=node_encoding(delta_base))``: each node encodes
        its files against its own copy of ``delta_base`` (a file without a good
        copy goes whole) and returns a :class:`NodeUpload` with every file's entry.

        ``direct_stream``: opt-in direct weight streaming publisher (None by
        default; existing object-store behavior is completely unchanged when None).
        ``archive_mode``: ``"sync"``, ``"async"``, or ``"off"`` when
        ``direct_stream`` is active.

        Returns None (puts nothing) when the latest release is this version and hash."""
        if direct_stream is not None:
            return self._release_staged_direct(
                version, policy_hash, staged, position=position, buffer_trained=buffer_trained,
                weights=weights, engine_checksum=engine_checksum, origin=origin,
                delta_base=delta_base, digest_full=digest_full, manifest=manifest,
                uploader=uploader, direct_stream=direct_stream, archive_mode=archive_mode,
                archive_queue=archive_queue,
            )
        self.last_direct_stream = None
        version = int(version)
        if not policy_hash:
            raise ValueError("policy_hash must be non-empty")
        if weights not in WEIGHT_FORMATS:
            raise ValueError(f"weights must be one of {WEIGHT_FORMATS}, not {weights!r}")
        if uploader is not None and weights != FULL:
            raise ValueError("a release uploaded by node is a full-weight release")
        self.last_node_upload = None
        staged = Path(staged)
        timer = PhaseTimer(self.timer)
        with timer.phase("read_latest_s"):
            latest = self._latest_for_release()
        if latest is not None and (latest.version, latest.policy_hash) == (version, policy_hash):
            self._written = latest
            return None
        self._written = None  # until this release is in the store
        # the mount was just reloaded (first release of this process, or after a failed one)
        if self._names is None:
            names = self._listed_names()  # and self._recordless
            # LATEST again after the listing (one read per process): a release another
            # writer published between the first read and the listing is in the listing
            # but above that read's seq; taken for a partial upload, it would be removed
            # while LATEST names it
            with timer.phase("read_latest_s"):
                latest = self._latest_for_release()
            if latest is not None and (latest.version, latest.policy_hash) == (version, policy_hash):
                self._written = latest
                return None
        else:
            names = self._names
        self._names = None  # until this release is in the store: a failed one lists again
        self.last_orphans_removed = []
        seq = 1 if latest is None else latest.seq + 1
        name = f"r{seq}-v{version}"
        if name in names:  # a partial upload of a killed or failed attempt (no LATEST names it):
            # its files are not all replaced by this upload (a staged store's push deletes
            # only what its own stage uploaded), and a reader downloads every object under it
            self.store.remove_tree(f"{self.release_dir}/{name}")
        drop_writer_marker(staged)  # never put: module doc
        upload, delta = staged, None
        if delta_base is not None and weights == FULL and uploader is None:
            with timer.phase("delta_s"):
                upload, delta = self._stage_delta(staged, delta_base)
        try:
            if uploader is not None:
                sha256 = None
                encode = node_encoding(delta_base) if delta_base is not None or digest_full else None
                with timer.phase("upload_s"):
                    result = (uploader(f"{self.release_dir}/{name}") if encode is None
                              else uploader(f"{self.release_dir}/{name}", encode=encode))
                files, delta, digests = self._node_upload(result, delta_base, encoded=encode is not None,
                                                          digest_full=digest_full, timer=timer)
            else:
                with timer.phase("digest_s"):
                    sha256 = directory_digest(staged) if weights == LORA else None
                    files = file_sizes(upload)
                    digests = file_digests(staged, files) if digest_full and weights == FULL and delta is None else None
                with timer.phase("upload_s"):
                    self.store.put_directory(upload, f"{self.release_dir}/{name}")
                    self.store.evict_local(f"{self.release_dir}/{name}")
        finally:
            if upload != staged:
                shutil.rmtree(upload, ignore_errors=True)
        buffer_selected, buffer_shards = position()
        record = PolicyRelease(seq=seq, version=version, policy_hash=str(policy_hash), path=name,
                               buffer_selected=None if buffer_selected is None else int(buffer_selected),
                               buffer_trained=None if buffer_trained is None else int(buffer_trained),
                               released_at=round(self.clock(), 3), weights=weights, sha256=sha256,
                               engine_checksum=engine_checksum or None, files=files,
                               buffer_shards=None if buffer_shards is None else
                               {str(k): int(v) for k, v in sorted(buffer_shards.items())},
                               origin=None if origin is None else dict(origin), delta=delta,
                               file_sha256=digests, manifest=None if manifest is None else dict(manifest))
        text = json.dumps(asdict(record), sort_keys=True).encode("utf-8")
        with timer.phase("latest_s"):
            self.store.put_files({f"{self.release_dir}/{name}/{RECORD}": text,
                                  f"{self.release_dir}/{LATEST}": text})
        if delta is not None:
            self._bases[name] = str(delta["base_path"])
        recordless = {n for n in self._recordless if n != name}
        released = [n for n in names if n != name and n not in recordless] + [name]
        with timer.phase("prune_s"):
            kept = self._kept_names(released)
            for old in released:
                if old not in kept:
                    self.store.remove_tree(f"{self.release_dir}/{old}")
                    self._bases.pop(old, None)
            orphans = self._orphans(sorted(recordless, key=_release_seq), seq, kept)
            for old in orphans:
                self.store.remove_tree(f"{self.release_dir}/{old}")
            self._report_orphans(orphans, seq)
            self._recordless = recordless - set(orphans)
            self._names = [n for n in released if n in kept] + sorted(self._recordless, key=_release_seq)
        self._written = record
        self.last_timings = timer.as_dict()
        self.last_visible_at = round(self.clock(), 3)  # LATEST names it
        return record

    def _release_staged_direct(self, version: int, policy_hash: str, staged: Path, *,
                               position: Callable[[], tuple[int | None, dict[str, int] | None]],
                               buffer_trained: int | None, weights: str,
                               engine_checksum: str | None, origin: dict[str, Any] | None,
                               delta_base: DeltaBase | None, digest_full: bool,
                               manifest: dict[str, Any] | None,
                               uploader: Callable[..., Any] | None,
                               direct_stream: Any, archive_mode: str,
                               archive_queue: Any = None) -> PolicyRelease | None:
        """Direct-stream path for :meth:`release_staged` (opt-in only)."""
        version = int(version)
        if not policy_hash:
            raise ValueError("policy_hash must be non-empty")
        if weights not in WEIGHT_FORMATS:
            raise ValueError(f"weights must be one of {WEIGHT_FORMATS}, not {weights!r}")
        if archive_mode not in ("async", "sync", "off"):
            raise ValueError(f"archive_mode must be one of ('async', 'sync', 'off'), not {archive_mode!r}")
        if uploader is not None and weights != FULL:
            raise ValueError("a release uploaded by node is a full-weight release")
        self.last_node_upload = None
        self.last_direct_stream = None
        staged = Path(staged)
        timer = PhaseTimer(self.timer)
        with timer.phase("read_latest_s"):
            latest = self._latest_for_release()
        if self._written is not None and (latest is None or self._written.seq > latest.seq):
            latest = self._written
        if latest is not None and (latest.version, latest.policy_hash) == (version, policy_hash):
            self._written = latest
            return None

        names: list[str] = []
        if archive_mode == "sync":
            if self._names is None:
                names = self._listed_names()
                with timer.phase("read_latest_s"):
                    rechecked = self._latest_for_release()
                if rechecked is not None and (latest is None or rechecked.seq > latest.seq):
                    latest = rechecked
                if latest is not None and (latest.version, latest.policy_hash) == (version, policy_hash):
                    self._written = latest
                    return None
            else:
                names = self._names
            self._names = None
        self.last_orphans_removed = []
        seq = 1 if latest is None else latest.seq + 1
        name = f"r{seq}-v{version}"
        if archive_mode == "sync" and name in names:
            self.store.remove_tree(f"{self.release_dir}/{name}")

        drop_writer_marker(staged)
        encode = node_encoding(delta_base) if weights == FULL and (delta_base is not None or digest_full) else None
        with timer.phase("direct_stream_s"):
            stream_result = direct_stream.push(
                seq, name, staged, encode=encode, delta_base=delta_base, digest_full=digest_full
            )
        sha256 = directory_digest(staged) if weights == LORA else None
        files, delta, digests = self._node_upload(
            stream_result, delta_base, encoded=encode is not None, digest_full=digest_full, timer=timer
        )

        if archive_mode == "sync":
            upload = staged
            try:
                if uploader is not None:
                    with timer.phase("upload_s"):
                        if encode is None:
                            uploader(f"{self.release_dir}/{name}")
                        else:
                            uploader(f"{self.release_dir}/{name}", encode=encode)
                else:
                    if delta_base is not None and weights == FULL:
                        with timer.phase("delta_s"):
                            upload, _sync_delta = self._stage_delta(staged, delta_base)
                    with timer.phase("upload_s"):
                        self.store.put_directory(upload, f"{self.release_dir}/{name}")
                        self.store.evict_local(f"{self.release_dir}/{name}")
            finally:
                if upload != staged:
                    shutil.rmtree(upload, ignore_errors=True)

        buffer_selected, buffer_shards = position()
        record = PolicyRelease(
            seq=seq, version=version, policy_hash=str(policy_hash), path=name,
            buffer_selected=None if buffer_selected is None else int(buffer_selected),
            buffer_trained=None if buffer_trained is None else int(buffer_trained),
            released_at=round(self.clock(), 3), weights=weights, sha256=sha256,
            engine_checksum=engine_checksum or None, files=files,
            buffer_shards=None if buffer_shards is None else
            {str(k): int(v) for k, v in sorted(buffer_shards.items())},
            origin=None if origin is None else dict(origin), delta=delta,
            file_sha256=digests, manifest=None if manifest is None else dict(manifest),
        )

        with timer.phase("direct_manifest_s"):
            stream_meta = direct_stream.commit_manifest(record)

        queue = archive_queue if archive_queue is not None else getattr(direct_stream, "archive_queue", None)
        archive_state = "off"
        store_bytes = 0
        if archive_mode == "sync":
            text = json.dumps(asdict(record), sort_keys=True).encode("utf-8")
            with timer.phase("latest_s"):
                self.store.put_files({f"{self.release_dir}/{name}/{RECORD}": text,
                                      f"{self.release_dir}/{LATEST}": text})
            if delta is not None:
                self._bases[name] = str(delta["base_path"])
            recordless = {n for n in self._recordless if n != name}
            released = [n for n in names if n != name and n not in recordless] + [name]
            with timer.phase("prune_s"):
                kept = self._kept_names(released)
                for old in released:
                    if old not in kept:
                        self.store.remove_tree(f"{self.release_dir}/{old}")
                        self._bases.pop(old, None)
                orphans = self._orphans(sorted(recordless, key=_release_seq), seq, kept)
                for old in orphans:
                    self.store.remove_tree(f"{self.release_dir}/{old}")
                self._report_orphans(orphans, seq)
                self._recordless = recordless - set(orphans)
                self._names = [n for n in released if n in kept] + sorted(self._recordless, key=_release_seq)
            archive_state = "archived"
            store_bytes = sum(int(v) for v in (files or {}).values())
        elif archive_mode == "async":
            archive_async = getattr(direct_stream, "archive_async", None)
            if callable(archive_async):
                result_job = archive_async(record, staged)
                state_attr = getattr(result_job, "state", None)
                if state_attr is not None:
                    archive_state = str(getattr(state_attr, "value", state_attr))
                elif isinstance(result_job, str) and result_job:
                    archive_state = result_job
                else:
                    archive_state = "pending"
            elif queue is not None:
                archive_src = staged
                temp_delta: Path | None = None
                if (delta is not None and delta_base is not None and weights == FULL
                        and any(not (staged / rel_name).is_file() for rel_name in (files or {}))):
                    temp_delta, _ = self._stage_delta(staged, delta_base)
                    archive_src = temp_delta
                try:
                    is_base = bool(delta is None and digest_full)
                    job = queue.enqueue(record, archive_src, is_delta_base=is_base)
                finally:
                    if temp_delta is not None and temp_delta != staged:
                        shutil.rmtree(temp_delta, ignore_errors=True)
                state_attr = getattr(job, "state", None)
                archive_state = str(getattr(state_attr, "value", state_attr)) if state_attr is not None else "pending"
                if archive_state == "archived":
                    store_bytes = int(getattr(job, "store_bytes", 0) or 0)
            else:
                archive_state = "pending"
        elif archive_mode == "off":
            if queue is not None and str(getattr(getattr(queue, "mode", None), "value", "")) == "off":
                queue.enqueue(record, None)
            archive_state = "off"

        self._written = record
        self.last_timings = timer.as_dict()
        self.last_visible_at = round(self.clock(), 3)
        base_bytes = sum(int(v) for v in (files or {}).values())
        meta = dict(stream_meta) if isinstance(stream_meta, Mapping) else {}
        meta.setdefault("delivery_mode", "direct_stream")
        meta.setdefault("direct_stream_bytes", base_bytes)
        meta.setdefault("direct_stream_s", round(float(self.last_timings.get("direct_stream_s", 0.0)), 3))
        meta.setdefault("direct_ready_nodes", int(meta.get("direct_ready_nodes", 0)))
        meta.setdefault("wan_bytes", int(meta.get("direct_stream_bytes", base_bytes)))
        meta.setdefault("p2p_bytes", int(meta.get("p2p_bytes", 0)))
        meta.setdefault("store_bytes", int(store_bytes))
        meta["archive_mode"] = archive_mode
        meta.setdefault("archive_state", archive_state)
        self.last_direct_stream = meta
        return record

    def _node_upload(self, result: Any, delta_base: DeltaBase | None, *, encoded: bool, digest_full: bool,
                     timer: PhaseTimer) -> tuple[dict[str, int], dict[str, Any] | None, dict[str, str] | None]:
        """(record ``files``, ``delta``, ``file_sha256``) of a release the nodes uploaded
        (``release_staged(uploader=...)``): a delta release when a node sent any file as
        a delta, else a full release (with each file's digest under ``digest_full``)."""
        if not isinstance(result, NodeUpload):
            result = NodeUpload(files={str(name): int(size) for name, size in dict(result).items()})
        self.last_node_upload = None if result.nodes is None else dict(result.nodes)
        files = dict(result.files)
        if not encoded:
            return files, None, None
        if result.entries is None:
            raise PolicyReleaseError("the nodes uploaded a release of a delta chain without its file entries")
        if result.nodes:
            timer.add("node_encode_s", max(float(node.get("encode_s") or 0.0) for node in result.nodes.values()))
        entries = dict(result.entries)
        if any(entry.mode == DELTA for entry in entries.values()):
            if delta_base is None:
                raise PolicyReleaseError("the nodes uploaded deltas of a release without a delta base")
            ratio = sum(files.values()) / max(1, sum(entry.size for entry in entries.values()))
            return files, delta_field(delta_base.release, entries, ratio), None
        digests = {name: entry.sha256 for name, entry in sorted(entries.items())} if digest_full else None
        return files, None, digests

    def _stage_delta(self, staged: Path, base: DeltaBase) -> tuple[Path, dict[str, Any] | None]:
        """(directory to upload, the record's ``delta`` field): the delta of
        ``staged`` against ``base`` when its files are still there, a file whose
        delta is above :data:`MAX_DELTA_RATIO` of it whole (and, for an adopted
        base, one whose copy is not the base release's file); ``staged`` (a full
        release) when no file took a delta."""
        if not Path(base.directory).is_dir():
            return staged, None
        out = staged.parent / f".{staged.name}.delta"
        shutil.rmtree(out, ignore_errors=True)
        try:
            result = encode_directory(base.directory, staged, out, skip=lambda name: name == RECORD,
                                      max_ratio=MAX_DELTA_RATIO, base_sha256=base.digests)
        except BaseException:
            shutil.rmtree(out, ignore_errors=True)
            raise
        if not any(entry.mode == DELTA for entry in result.entries.values()):
            shutil.rmtree(out, ignore_errors=True)
            return staged, None
        return out, delta_field(base.release, result.entries, result.ratio)

    def _kept_names(self, names: list[str]) -> set[str]:
        """The newest ``keep`` releases and every base their deltas need.

        A base is read from this writer's own deltas (``_bases``) and, for a
        release this process did not write, from the release's record in the
        store: a restarted trainer starts with an empty ``_bases``,
        and without the record it deleted the base its kept delta needs -- after
        which no sampler could rebuild that delta (measured on npu1: a restarted
        island pruned ``r1-v0`` while keeping the delta ``r2-v1``). An unreadable
        record keeps the release rather than dropping a base that may be needed.
        """
        kept = set(names[-self.keep:]) | (self._pinned_names() & set(names))
        pending = list(kept)
        while pending:
            name = pending.pop()
            base = self._bases.get(name)
            if base is None:
                base = self._recorded_base(name)
            if base is not None and base not in kept:
                kept.add(base)
                pending.append(base)
        return kept

    def _recorded_base(self, name: str) -> str | None:
        """The base a stored release's record names (None: a full release, or no
        readable record). Remembered, so a prune reads each record once."""
        if name in self._bases:
            return self._bases[name]
        try:
            # the name under the release directory (``_record_at`` adds that directory;
            # with it twice no record was ever found and a restarted writer dropped bases)
            record = self._record_at(name)
        except Exception:  # noqa: BLE001 -- unreadable: treat as "may have a base"
            return None
        base = None if record.delta is None else str(record.delta.get("base_path") or "") or None
        if base is not None:
            self._bases[name] = base
        return base

    def _listed_names(self) -> list[str]:
        """The release directories under the root and, for a store with an object
        API, in the store, in ``seq`` order. A staged store's root does not hold
        the releases of an earlier process (each upload is evicted from the stage,
        and a restarted trainer may run on another node): listed from the stage
        alone, a restarted trainer never pruned them, nor knew a partial upload
        of a killed one under the name it writes next. Keeps those without a record
        in ``_recordless`` (module doc, orphans)."""
        names, self._recordless = self._scan_names()
        return names

    def _scan_names(self) -> tuple[list[str], set[str]]:
        """(:meth:`_listed_names`, those of them that hold no ``RELEASE.json``
        under the root nor as an object): the second are the orphans (module doc)."""
        found, recorded = set(), set()
        if self.root.is_dir():
            for p in self.root.iterdir():
                if p.is_dir() and _RELEASE_NAME.fullmatch(p.name):
                    found.add(p.name)
                    if (p / RECORD).is_file():
                        recorded.add(p.name)
        objects = self.store.objects
        if objects is not None:
            prefix = f"{self.release_dir}/"
            for key in objects.list(prefix):
                head = key[len(prefix):].split("/", 1)
                if len(head) == 2 and _RELEASE_NAME.fullmatch(head[0]):
                    found.add(head[0])
                    if head[1] == RECORD:
                        recorded.add(head[0])
        names = sorted(found, key=lambda n: (_release_seq(n), n))
        return names, found - recorded

    def _orphans(self, recordless: Iterable[str], seq: int, kept: set[str]) -> list[str]:
        """The directories of ``recordless`` a release at ``seq`` removes (module
        doc): at or below ``seq``, no kept release's delta base, not pinned."""
        pinned = self._pinned_names()
        return [n for n in recordless if _release_seq(n) <= int(seq) and n not in kept and n not in pinned]

    def _report_orphans(self, orphans: list[str], seq: int) -> None:
        self.last_orphans_removed = list(orphans)
        if orphans:
            _log.warning("policy releases: removed %d director%s without %s at or below seq %d "
                         "(a release whose writer stopped before its record): %s",
                         len(orphans), "y" if len(orphans) == 1 else "ies", RECORD, int(seq),
                         ", ".join(orphans))

    def _latest_without_reload(self) -> PolicyRelease | None:
        path = self.root / LATEST
        if not path.is_file():
            return None
        return PolicyRelease.from_record(json.loads(path.read_text(encoding="utf-8")))

    def _latest_for_release(self) -> PolicyRelease | None:
        """LATEST as the writer needs it (module doc, ``cached_latest``)."""
        known = self._written
        if not self.cached_latest or known is None or self.store.objects is not None:
            self.last_latest_source = "reloaded"
            return self.latest()
        if self.store.puts_bypass_mount:  # the mount does not show what this process put
            self.last_latest_source = "cached"
            return known
        seen = self._latest_without_reload()
        if seen is None or (seen.seq, seen.path, seen.policy_hash) != (known.seq, known.path, known.policy_hash):
            self.last_latest_source = "other_writer"
            return self.latest()
        self.last_latest_source = "cached"
        return known

    def _write_release(self, timer: PhaseTimer, latest: PolicyRelease | None, version: int,
                       policy_hash: str, write: Callable[[Path], None], *, weights: str,
                       buffer_selected: int | None, engine_checksum: str | None,
                       buffer_shards: dict[str, int] | None, derived_from: dict[str, Any] | None,
                       origin: dict[str, Any] | None,
                       manifest: dict[str, Any] | None = None,
                       buffer_trained: int | None = None) -> PolicyRelease:
        seq = 1 if latest is None else latest.seq + 1
        name = f"r{seq}-v{version}"
        directory = self.root / name
        self.last_orphans_removed = []
        with timer.phase("export_s"):
            if directory.exists():  # a partial release of an earlier attempt (no LATEST names it)
                shutil.rmtree(directory)
            directory.mkdir(parents=True)
            write(directory)
            drop_writer_marker(directory)  # never put: module doc
        with timer.phase("digest_s"):
            sha256 = directory_digest(directory) if weights == LORA else None
            files = file_sizes(directory)
        record = PolicyRelease(seq=seq, version=version, policy_hash=str(policy_hash), path=name,
                               buffer_selected=None if buffer_selected is None else int(buffer_selected),
                               buffer_trained=None if buffer_trained is None else int(buffer_trained),
                               released_at=round(self.clock(), 3), weights=weights, sha256=sha256,
                               engine_checksum=engine_checksum or None, files=files,
                               buffer_shards=None if buffer_shards is None else
                               {str(k): int(v) for k, v in sorted(buffer_shards.items())},
                               derived_from=None if derived_from is None else dict(derived_from),
                               origin=None if origin is None else dict(origin),
                               manifest=None if manifest is None else dict(manifest))
        if self.cached_latest:  # one commit (module doc)
            with timer.phase("commit_s"):
                _write_json_atomic(directory / RECORD, asdict(record))
                _write_json_atomic(self.root / LATEST, asdict(record))
                commit_paths(self.store, [f"{self.release_dir}/{name}", f"{self.release_dir}/{LATEST}"])
        else:
            with timer.phase("commit_weights_s"):
                _write_json_atomic(directory / RECORD, asdict(record))
                # the weights and the record are durable before LATEST names them
                commit_paths(self.store, [f"{self.release_dir}/{name}"])
            with timer.phase("commit_latest_s"):
                _write_json_atomic(self.root / LATEST, asdict(record))
                commit_paths(self.store, [f"{self.release_dir}/{LATEST}"])
        with timer.phase("prune_s"):
            self._prune()
        return record

    def _prune(self, seq: int | None = None) -> list[str]:
        """Delete all but the newest ``keep`` releases (a sampler that is loading
        one of them fails the load and retries with the next LATEST), and the
        directories without a record at or below ``seq`` (module doc, orphans;
        None: the highest seq with a record, the release just committed). A store
        with an object API is listed too: the releases of an earlier process on
        another node are not under this host's root."""
        names, recordless = self._scan_names()
        released = [n for n in names if n not in recordless]
        pinned = self._pinned_names()
        removed = [name for name in released[:-self.keep] if name not in pinned]
        if seq is None:
            seq = max((_release_seq(n) for n in released), default=0)
        # a kept release's delta base is never an orphan (a base without its record)
        orphans = self._orphans(sorted(recordless, key=_release_seq), seq,
                                self._kept_names(released) if recordless else set())
        gone = removed + orphans
        if self.store.objects is not None:
            for name in gone:  # also the objects this host never put
                self.store.remove_tree(f"{self.release_dir}/{name}")
        else:
            for name in gone:
                shutil.rmtree(self.root / name, ignore_errors=True)
            if gone:
                commit_paths(self.store, [f"{self.release_dir}/{name}" for name in gone])
        self._report_orphans(orphans, seq)
        return gone


class BackgroundReleaser:
    """Runs release uploads on one background thread, one at a time and in order.

    :meth:`submit` waits for the previous upload first (at most one in flight),
    so releases reach the store in submission order and the caller's local
    staging holds at most two releases (the one uploading and the next one).
    An upload's error is raised by the next :meth:`wait`, :meth:`submit` or
    :meth:`drain` on the caller's thread: a failed release stops the trainer as
    an inline one does."""

    def __init__(self, name: str = "policy-release-upload",
                 timer: Callable[[], float] = time.perf_counter) -> None:
        self.name = name
        self.timer = timer
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def wait(self) -> float:
        """Wait for the upload in flight; returns the seconds waited. Raises its error."""
        started = self.timer()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        waited = self.timer() - started
        error, self._error = self._error, None
        if error is not None:
            raise PolicyReleaseError(f"background policy release failed: {type(error).__name__}: "
                                     f"{error}") from error
        return waited

    def submit(self, job: Callable[[], None], *, label: str | None = None) -> float:
        """Start ``job`` once the previous one ended; returns the seconds waited for it.
        ``label``: what the job uploads (e.g. ``v12``), for the failure line.

        A failure is printed at once, on the upload thread, with this node, the label and
        the error (which names the file that failed): the caller raises it only at its
        next :meth:`wait`, and a trainer that fails first on something else (a buffer
        read on the same broken network) would otherwise never show it."""
        waited = self.wait()

        def run() -> None:
            try:
                job()
            except BaseException as error:  # noqa: BLE001 - re-raised on the caller's thread
                self._error = error
                import socket
                import traceback

                what = f" of {label}" if label else ""
                print(f"[yeto-release] background policy release upload{what} failed on node "
                      f"{socket.gethostname()}: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
                traceback.print_exception(error, file=sys.stderr)

        self._thread = threading.Thread(target=run, name=self.name, daemon=True)
        self._thread.start()
        return waited

    def drain(self) -> float:
        """Wait for the last upload (the end of a run); raises its error."""
        return self.wait()


@dataclass
class FollowerCounters:
    """What a sampler's follower did with the releases it read (staleness accounting).

    ``loaded``: releases loaded into the engines; ``superseded``: releases the
    engines never served because a newer one was already committed when the
    follower read the store (seq gap); ``stale_reads``: reads of a ``LATEST.json``
    older than one already seen (a store mount that serves an old copy; nothing
    is loaded); ``lineage_resets``: loaded releases whose version is below the
    served one (a trainer restored from an older cut); ``deferred_in_flight``:
    refreshes refused because a round was generating on engines that cannot
    update their weights mid-generation; ``rebuild_failures``: tries whose
    rebuilt (delta) or downloaded (full, ``file_sha256``) files were not the
    released ones (nothing is loaded); ``forced_loads``: loads made while
    ``hold()`` was True because the newest release had been deferred for
    ``max_defer_s`` (the in-flight rule's bound, :class:`PolicyFollower`);
    ``adopted``: releases taken as served without a load because they hold the
    weights the engines already serve (:meth:`PolicyFollower.same_weights`; only
    in :meth:`to_dict` once one was adopted, so the fields of a run without one
    stay as they were)."""

    loaded: int = 0
    superseded: int = 0
    stale_reads: int = 0
    lineage_resets: int = 0
    deferred_in_flight: int = 0
    rebuild_failures: int = 0
    forced_loads: int = 0
    adopted: int = 0

    def to_dict(self) -> dict[str, int]:
        fields = asdict(self)
        if not fields["adopted"]:
            del fields["adopted"]
        return fields


BASE_CHECKPOINT_KEY = "base_checkpoint"  # PolicyRelease.origin: the v0 weights are the base checkpoint
BASE_FINGERPRINT_KEY = "base_fingerprint"  # PolicyRelease.origin: checkpoint_fingerprint of that checkpoint
_FINGERPRINT_FILES = ("config.json", "model.safetensors.index.json")


def checkpoint_fingerprint(directory: str | Path | None) -> str | None:
    """A cheap identity of an HF checkpoint directory: sha256 over its ``config.json``,
    its safetensors index and the name and size of every ``*.safetensors`` file (no
    weight bytes are read). Two copies of one checkpoint revision agree; None when
    ``directory`` is no readable checkpoint (no config.json or no weight file)."""
    if directory is None:
        return None
    root = Path(directory)
    try:
        if not (root / "config.json").is_file():
            return None
        weights = sorted((p.name, p.stat().st_size) for p in root.glob("*.safetensors"))
        if not weights:
            return None
        digest = hashlib.sha256()
        for name in _FINGERPRINT_FILES:
            path = root / name
            if path.is_file():
                digest.update(name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
        digest.update(json.dumps(weights).encode())
    except OSError:
        return None
    return digest.hexdigest()


def is_base_checkpoint_release(release: "PolicyRelease") -> bool:
    """``release`` is v0 and its trainer declares the weights are the base
    checkpoint the samplers start on (``origin[BASE_CHECKPOINT_KEY]`` with that
    checkpoint's ``origin[BASE_FINGERPRINT_KEY]``: a synced trainer that loaded the
    base checkpoint, no release, no warm start and no LoRA; a single trainer
    releases nothing for v0)."""
    origin = release.origin or {}
    return (int(release.version) == 0 and release.derived_from is None and release.delta is None
            and release.weights == FULL and origin.get(BASE_CHECKPOINT_KEY) is True
            and bool(origin.get(BASE_FINGERPRINT_KEY)))


DOWNLOAD_RETRY_S = 60.0  # a failed background download is tried again after this
# A background download starts after a delay of 0..DOWNLOAD_SPREAD_S: samplers that see
# the same LATEST together do not open their range reads on the store in the same second.
# The delay is fixed per sampler (:func:`download_delay_s`), so two samplers keep their
# distance at every release. It postpones the release on that sampler by at most the
# spread: keep the spread well below the trainer's release interval, or a sampler stays
# one more version behind (the number of versions behind stays bounded either way: the
# delay is the same constant for every release, and only the newest release is fetched).
DOWNLOAD_SPREAD_S = 5.0
DOWNLOAD_SPREAD_ENV = "YETO_RL_RELEASE_SPREAD_S"  # the spread in seconds (0: no delay)
DOWNLOAD_SPREAD_KEY_ENV = "YETO_RL_RELEASE_SPREAD_KEY"  # what tells this sampler apart (default: the host name)
DOWNLOAD_WAIT_S = 5.0  # refresh waits this long for a download it starts before going on


def download_delay_s(environ: Mapping[str, str] | None = None) -> float:
    """This sampler's delay before a background download: a fixed point of
    ``0..spread`` taken from its key (:data:`DOWNLOAD_SPREAD_KEY_ENV`, else the
    host name), ``spread`` from :data:`DOWNLOAD_SPREAD_ENV`, else
    :data:`DOWNLOAD_SPREAD_S`."""
    import socket  # noqa: PLC0415

    env = os.environ if environ is None else environ
    raw = env.get(DOWNLOAD_SPREAD_ENV)
    spread = max(0.0, float(raw)) if raw not in (None, "") else float(DOWNLOAD_SPREAD_S)
    if spread <= 0:
        return 0.0
    key = env.get(DOWNLOAD_SPREAD_KEY_ENV) or socket.gethostname()
    point = int.from_bytes(hashlib.sha256(str(key).encode("utf-8", "replace")).digest()[:8], "big") / 2 ** 64
    return spread * point


def _download_failed(release: PolicyRelease, error: BaseException, served: int) -> ReleaseNotLoaded:
    return ReleaseNotLoaded(
        f"r{release.seq}-v{release.version}: download failed ({type(error).__name__}: {error}); "
        f"the engines keep v{served} and the download is tried again",
        reason="download_failed",
        fields={"release_version": release.version, "error": f"{type(error).__name__}: {str(error)[:200]}"})


class _Fetch:
    """One background download of a release (``PolicyFollower(background_download=True)``)."""

    def __init__(self, release: PolicyRelease) -> None:
        self.release = release
        self.done = threading.Event()
        self.directory: Path | None = None
        self.error: BaseException | None = None
        self.seconds = 0.0
        self.reported = False
        self.retry_at: float | None = None

    def start(self, releases: "PolicyReleaseStore", *, from_store: bool, timer: Callable[[], float]) -> None:
        def run() -> None:
            time.sleep(download_delay_s())
            began = timer()
            try:
                self.directory = releases.resolve(self.release, from_store=from_store)
            except BaseException as error:  # noqa: BLE001 - reported by PolicyFollower.refresh
                self.error = error
            finally:
                self.seconds = round(timer() - began, 3)
                self.done.set()

        threading.Thread(target=run, name=f"release-download-r{self.release.seq}", daemon=True).start()


class PolicyFollower:
    """Sampler side: load each new release into the engines.

    ``load(release, directory)`` loads the weights and stamps ``release.version``
    on every engine (raises on any failure; the served release is then unchanged).
    The weight files are checked against the record's ``sha256`` first, unless
    the hook has a true ``verifies_files`` attribute: it then checks them itself
    (with :func:`check_release_digest`) before any engine sees them.
    ``version`` is the version the engines serve before any release (the base
    policy, 0). ``scheme``: the weight scheme the engines serve; a release of
    another scheme raises :class:`SchemeMismatch` before any file is read
    (None: no check, for callers that check in ``load``).

    Order: releases are loaded in increasing ``seq`` only. A read that returns a
    release at or below the newest seq already seen loads nothing and keeps
    ``last_seen`` (the backlog reference) at the newest one. The version may go
    down with a higher seq (a new lineage); that release is loaded and counted.

    In-flight rule: while the caller marks a round as generating
    (:meth:`generating`), :meth:`refresh` loads nothing unless ``live_update``
    (the engines take new weights during a generation and stamp each sample with
    the version that produced it). A refused refresh is counted and the release
    is loaded at the next refresh outside the round. ``hold()`` extends the rule
    past the round (a streaming agentic round keeps trials running between
    the loop's rounds; while it returns True and ``live_update`` is off, a
    refresh loads nothing either). ``switch`` (``turn`` mode,
    :class:`~.turn_switch.TurnSwitch`): every load runs inside it, so the engine
    loads between two model calls of each trajectory, never inside one.

    Deferral bound (``max_defer_s``): a streaming agentic round may always hold
    a group whose trials run for tens of minutes, so ``hold()`` alone can defer
    a release forever. Once a ready release has been deferred by ``hold()`` for
    ``max_defer_s`` seconds (``timer``), :meth:`refresh` loads it anyway
    (``last_forced`` True, ``last_deferred_s`` the wait; ``counters.forced_loads``).
    The trials still running are then served by two versions; the round keeps
    the one-version rule of its groups (``drain``: such a trial is lost as
    ``served_by_other_version``, a turn a reload fell inside is ABORTED by the
    records proxy). A round marked by :meth:`generating` is never forced.
    None: no bound.

    Rebuild failures: a delta release whose rebuilt files fail their digest
    check (``ReleaseDeltaError``), or a full release whose files fail their
    ``file_sha256`` (:class:`ReleaseDigestMismatch`), is not loaded; the engines
    keep the release they serve and :meth:`refresh` raises :class:`ReleaseNotLoaded`
    (reason ``delta_rebuild_failed`` or ``release_digest_mismatch``). Each later
    try downloads again and rebuilds from the full release in the store
    (``resolve(from_store=True)``) until one release passes its checks.
    The ``max_rebuild_failures``-th failure in a row raises the error (the
    island stops).

    Background download (``background_download``): :meth:`refresh` starts a
    thread that fetches the newest release and returns None until its files are
    on disk, so the engines go on generating on the served weights (also during
    a round: the download is not an engine load). One download runs at a time;
    a newer release is fetched when it ends. A failed download (any error but
    :class:`ReleaseIncomplete`) raises :class:`ReleaseNotLoaded` (reason
    ``download_failed``) once and is tried again ``download_retry_s`` later.
    :meth:`prefetch` starts and polls the same download outside a refresh; the
    release it reports on disk is the one the next refresh loads.
    Without it, a failed download raises the same :class:`ReleaseNotLoaded`
    on the refresh that tried it.
    A download the store refuses (credentials, no such bucket:
    ``object_store.is_fatal_store_error``) is raised as it is, in both modes: it
    would fail the same way at every retry.

    ``last_timings``: seconds per phase of the last refresh that loaded a
    release; ``seen_at``: the wall time this follower first read the newest
    release (``last_seen``) in ``LATEST``; ``loaded_seen_at``: the wall time it
    first read the release the last refresh loaded. Each release keeps its own
    first time: a release loaded after a newer one appeared (the follower loads
    the release it downloaded, or drained for, then the newer one) reports when
    it was itself first read, not when the newer one was.

    Same weights (:meth:`same_weights`): a newer release that holds the weights
    the engines already serve -- the same version and policy hash as the served
    release, or, while the engines still serve the base checkpoint they started
    on, a v0 release its trainer declares is that checkpoint
    (:func:`is_base_checkpoint_release`) whose fingerprint is the one of the
    checkpoint the engines started from (``base_fingerprint``,
    :func:`checkpoint_fingerprint`; None: never adopted) -- is adopted as served without a
    download or a load (``counters.adopted``, ``last_adopted``), so a drain-mode
    sampler never drains its trials for weights it serves. A version alone never
    makes two releases the same: synced trainers' lanes may number two sets of
    weights alike, the policy hash tells them apart."""

    def __init__(self, releases: PolicyReleaseStore,
                 load: Callable[[PolicyRelease, Path], None], *, version: int = 0,
                 scheme: str | None = None, live_update: bool = False,
                 timer: Callable[[], float] = time.perf_counter,
                 wall: Callable[[], float] = time.time,
                 max_rebuild_failures: int = MAX_REBUILD_FAILURES,
                 background_download: bool = False,
                 download_retry_s: float = DOWNLOAD_RETRY_S,
                 max_defer_s: float | None = None, base_fingerprint: str | None = None) -> None:
        if int(max_rebuild_failures) < 1:
            raise ValueError("max_rebuild_failures must be >= 1")
        self.max_rebuild_failures = int(max_rebuild_failures)
        self.rebuild_failures = 0  # in a row, since a release was last resolved
        self.releases = releases
        self.scheme = scheme
        self._load = load
        self.version = int(version)
        self.live_update = bool(live_update)
        self.release: PolicyRelease | None = None  # the release the engines serve
        self.last_seen: PolicyRelease | None = None  # the newest release read
        self.incomplete: str | None = None  # why the newest release is not loaded yet
        self.counters = FollowerCounters()
        self._in_flight = False
        self.hold: Callable[[], bool] = lambda: False  # generation in flight outside a round
        # switch(load, seq=...): runs the engine load (turn mode: closes the gate, waits for the
        # running calls, loads, opens it); None: the load runs as it is
        self.switch: Callable[..., Any] | None = None
        self.timer = timer
        self.wall = wall
        self.seen_at: float | None = None
        self.loaded_seen_at: float | None = None
        self._first_seen: dict[int, float] = {}  # seq -> first wall read, releases above the served one
        self.last_timings: dict[str, float] = {}
        # Background download (class doc): the files of the newest release are fetched
        # by a thread while the engines keep generating on the served weights.
        self.background_download = bool(background_download)
        self.download_retry_s = float(download_retry_s)
        self._fetch: _Fetch | None = None
        self._ready: _Fetch | None = None  # the download prefetch() reported on disk
        if max_defer_s is not None and float(max_defer_s) <= 0:
            raise ValueError("max_defer_s must be > 0 (None: no bound)")
        self.max_defer_s = None if max_defer_s is None else float(max_defer_s)
        self._deferred_since: float | None = None  # first hold() deferral of the pending release
        self.last_forced = False  # the last load ignored hold() (deferral bound)
        self.latest_read_failures = 0  # polls of LATEST the store did not answer
        self.last_deferred_s: float | None = None  # how long the last load was deferred
        self.last_adopted: PolicyRelease | None = None  # the last release adopted without a load
        self.base_fingerprint = base_fingerprint  # checkpoint_fingerprint of the engines' start checkpoint

    @contextmanager
    def generating(self) -> Iterator[None]:
        """Mark a round as generating on the engines (the in-flight rule, class doc)."""
        if self._in_flight:
            raise RuntimeError("a round is already generating")
        self._in_flight = True
        try:
            yield
        finally:
            self._in_flight = False

    def version_lag(self) -> int:
        """Trainer versions between the newest release seen and the served version
        (0 before any release, and when a new lineage is below the served one)."""
        if self.last_seen is None:
            return 0
        return max(0, int(self.last_seen.version) - int(self.version))

    def _served_seq(self) -> int:
        return -1 if self.release is None else int(self.release.seq)

    def same_weights(self, release: PolicyRelease) -> bool:
        """``release`` holds the weights the engines serve now (class doc)."""
        if int(release.version) != int(self.version):
            return False
        # The last accepted record survives a failed hotload. A later rollback
        # to that same hash still needs a real restart if the engine is unchecked.
        can_adopt = getattr(self._load, "can_adopt", None)
        if callable(can_adopt) and not can_adopt(self.version):
            return False
        served = self.release
        if served is None:  # the base checkpoint the engines started on: the trainer's claim, checked
            return (self.base_fingerprint is not None and is_base_checkpoint_release(release)
                    and (release.origin or {}).get(BASE_FINGERPRINT_KEY) == self.base_fingerprint)
        return (bool(release.policy_hash) and release.policy_hash == served.policy_hash
                and release.weights == served.weights and release.manifest == served.manifest)

    def _adopt(self, release: PolicyRelease) -> bool:
        """Take ``release`` as served without loading it when it holds the served
        weights (class doc); False: it must be loaded."""
        if self.scheme is not None:
            try:
                check_release_scheme(release, self.scheme)
            except SchemeMismatch:
                return False  # the load path raises it
        if not self.same_weights(release):
            return False
        fetch = self._fetch
        if fetch is not None and fetch.release.seq <= int(release.seq):
            self._fetch = self._ready = None  # an older or this download: never loaded now
        mark = getattr(self.releases, "mark_served", None)
        if callable(mark):
            mark(release)
        self.counters.adopted += 1
        self.release = self.last_adopted = release
        self._deferred_since = None
        self.incomplete = None
        self._first_seen = {seq: at for seq, at in self._first_seen.items() if seq > int(release.seq)}
        return True

    def _newest(self, latest: PolicyRelease | None) -> PolicyRelease | None:
        """``latest`` unless it is a stale read (below the newest release seen): then
        the newest one seen."""
        if latest is not None and self.last_seen is not None and latest.seq < self.last_seen.seq:
            return self.last_seen
        return latest

    def _ready_fetch(self) -> "_Fetch | None":
        """The download :meth:`prefetch` reported on disk, while it is still newer
        than the served release."""
        fetch = self._ready
        if fetch is None or fetch is not self._fetch or fetch.release.seq <= self._served_seq():
            self._ready = None
            return None
        return fetch

    def pending_seq(self) -> int | None:
        """The seq of a release newer than the served one in the store (one read
        of ``LATEST``; nothing is loaded), else None. Once :meth:`prefetch` has
        reported a release on disk it is that release's seq (the one the next
        :meth:`refresh` loads), also when the store has a newer one by then. A
        newer release that holds the served weights is adopted here instead
        (:meth:`same_weights`) and None is returned: no drain starts for it."""
        ready = self._ready_fetch()
        if ready is not None:
            return int(ready.release.seq)
        try:
            latest = self._newest(self.releases.latest())
        except Exception as error:  # noqa: BLE001 - LATEST not read: unknown now, read again at the next poll
            if is_fatal_store_error(error):
                raise
            self.latest_read_failures += 1
            return None
        if latest is None or latest.seq <= self._served_seq():
            return None
        if self.same_weights(latest):  # adopted, not pending (class doc)
            self._note_seen(latest)
            if self._adopt(latest):
                return None
        return int(latest.seq)

    def prefetch(self) -> int | bool:
        """Start (or poll) the background download of the newest release, when it is
        newer than the served one. Returns the seq of the release that is on local
        disk and that the next :meth:`refresh` loads; True when there is nothing to
        fetch (no newer release, no background download); False while it downloads
        or cannot be fetched. Nothing is loaded.

        A release reported here stays the one to load until it is loaded: a newer
        release published meanwhile is fetched after that load. (A caller that
        drains its trials for the reported release then always gets a load for the
        drain; without this a release published during the drain made the refresh
        drop the downloaded one and load nothing.)

        The same checks as :meth:`refresh` apply before any byte is fetched: a stale
        read of ``LATEST`` does not replace a newer release already seen, and a
        release of another scheme is not downloaded. A failed download, a failed
        rebuild and a scheme mismatch read False and stay unreported here: the next
        :meth:`refresh` raises them (``rl_sampler_release_not_loaded``)."""
        if not self.background_download:
            return True
        ready = self._ready_fetch()
        if ready is not None:
            return int(ready.release.seq)
        try:
            latest = self._newest(self.releases.latest())
        except Exception as error:  # noqa: BLE001 - LATEST not read: nothing on disk to report; read again at the next poll
            if is_fatal_store_error(error):
                raise
            self.latest_read_failures += 1
            return False
        if latest is None or latest.seq <= self._served_seq():
            return True
        self._note_seen(latest)
        if self._adopt(latest):
            return True
        if self.scheme is not None:
            try:
                check_release_scheme(latest, self.scheme)
            except SchemeMismatch:
                return False  # raised by refresh; never downloaded
        fetch = self._fetched(latest, report=False)
        if fetch is None:
            return False
        self._ready = fetch
        return int(fetch.release.seq)

    def refresh(self) -> PolicyRelease | None:
        """The release loaded by this call, or None when there is no new one, when
        the newest one is not complete yet (``incomplete`` says why; the engines
        keep the release they serve), or when the in-flight rule defers it."""
        timer = PhaseTimer(self.timer)
        try:
            with timer.phase("read_latest_s"):
                latest = self.releases.latest()
        except Exception as error:  # noqa: BLE001 - a poll that failed, not a release that failed
            # the engines keep the release they serve and the next refresh reads again;
            # "damaged": the record is there and does not parse (the caller bounds those);
            # refused credentials / no such bucket are no outage: raised as they are
            if is_fatal_store_error(error):
                raise
            self.latest_read_failures += 1
            damaged = isinstance(error, _DAMAGED_RECORD) and not isinstance(error, OSError)
            raise ReleaseNotLoaded(f"the newest release could not be read: {type(error).__name__}: {error}",
                                   reason=LATEST_UNREAD, fields={"damaged": damaged}) from error
        if latest is None:
            return None
        if self.last_seen is not None and latest.seq < self.last_seen.seq:
            self.counters.stale_reads += 1
            latest = self.last_seen
        self._note_seen(latest)
        if self.release is not None and latest.seq <= self.release.seq:
            return None
        if self._ready_fetch() is None and self._adopt(latest):
            return None  # the served weights: nothing to load (class doc)
        if self.scheme is not None:
            check_release_scheme(latest, self.scheme)
        fetched = None
        if self.background_download:
            fetched = self._ready_fetch()  # reported on disk by prefetch: this one is loaded
            if fetched is None:
                fetched = self._fetched(latest)
            if fetched is None:  # still downloading, or waiting to retry: keep generating
                return None
            latest = fetched.release  # may be older than ``last_seen``: the newest is fetched next
        forced = False
        if (self._in_flight or self.hold()) and not self.live_update:
            now = self.timer()
            if self._deferred_since is None:
                self._deferred_since = now
            if (self._in_flight or self.max_defer_s is None
                    or now - self._deferred_since < self.max_defer_s):
                self.counters.deferred_in_flight += 1
                return None
            forced = True  # deferral bound reached (class doc)
        if fetched is not None:
            directory = fetched.directory
            self._fetch = self._ready = None
            timer.add("resolve_s", fetched.seconds)
        else:
            try:
                with timer.phase("resolve_s"):
                    directory = self.releases.resolve(latest, from_store=self.rebuild_failures > 0)
            except ReleaseIncomplete as error:
                self.incomplete = str(error)
                return None
            except ReleaseDeltaError as error:
                self._rebuild_failed(latest, error)
            except Exception as error:  # noqa: BLE001 - a failed transfer: keep the served weights
                if is_fatal_store_error(error):  # refused credentials, no such bucket: no outage
                    raise
                raise _download_failed(latest, error, self.version) from error
        self.incomplete = None
        if not getattr(self._load, "verifies_files", False):
            try:
                with timer.phase("verify_s"):
                    check_release_files(latest, directory)
            except ReleaseDigestMismatch as error:
                self._rebuild_failed(latest, error)
        self.rebuild_failures = 0
        with timer.phase("load_s"):
            if self.switch is None:
                self._load(latest, directory)
            else:  # turn mode: the gate's wait is part of load_s (the switch event splits it)
                self.switch(lambda: self._load(latest, directory), seq=int(latest.seq))
        mark = getattr(self.releases, "mark_served", None)
        if callable(mark):  # loaded: the older downloads may go now
            mark(latest)
        previous = self.release
        self.counters.loaded += 1
        self.last_forced = forced
        self.last_deferred_s = (None if self._deferred_since is None
                                else round(self.timer() - self._deferred_since, 3))
        self._deferred_since = None
        if forced:
            self.counters.forced_loads += 1
        if previous is not None:
            self.counters.superseded += latest.seq - previous.seq - 1
            if latest.version < self.version:
                self.counters.lineage_resets += 1
        self.version = latest.version
        self.release = latest
        self.loaded_seen_at = self._first_seen.get(int(latest.seq), self.seen_at)
        self._first_seen = {seq: at for seq, at in self._first_seen.items() if seq > int(latest.seq)}
        self.last_timings = timer.as_dict()
        return latest

    def _note_seen(self, latest: PolicyRelease) -> None:
        """``latest`` was read in ``LATEST`` (or is the newest seen): ``seen_at`` and
        ``last_seen`` follow it, and its first read time is kept per release (class doc)."""
        if self.last_seen is None or latest.seq != self.last_seen.seq:
            self.seen_at = round(self.wall(), 3)
        self._first_seen.setdefault(int(latest.seq), self.seen_at)
        self.last_seen = latest

    def _fetched(self, latest: PolicyRelease, *, report: bool = True) -> "_Fetch | None":
        """The finished background download of ``latest``, else None after starting
        or polling it. A failed download raises :class:`ReleaseNotLoaded` once
        (reason ``download_failed``) and is tried again ``download_retry_s`` later;
        the engines keep the release they serve meanwhile. ``report`` False
        (:meth:`prefetch`): a failure not raised yet is left for the next call with
        ``report`` True, which raises it and starts the retry delay."""
        fetch = self._fetch
        if fetch is not None and fetch.release.seq != latest.seq and not fetch.done.is_set():
            self.incomplete = f"downloading r{fetch.release.seq}-v{fetch.release.version}"
            return None  # one download at a time: the newer release follows this one
        if (fetch is not None and fetch.release.seq != latest.seq and fetch.error is None
                and fetch.release.seq > self._served_seq()):
            # finished while a newer release appeared: load it, the newer one is
            # fetched next. Dropped, a sampler whose download is slower than the
            # release interval restarted it at every release and never loaded one.
            return fetch
        if fetch is None or fetch.release.seq != latest.seq:
            self._fetch = fetch = _Fetch(latest)
            fetch.start(self.releases, from_store=self.rebuild_failures > 0, timer=self.timer)
            fetch.done.wait(DOWNLOAD_WAIT_S)  # a small release is there at once
        if not fetch.done.is_set():
            self.incomplete = f"downloading r{latest.seq}-v{latest.version}"
            return None
        if fetch.error is None:
            return fetch
        error = fetch.error
        if isinstance(error, ReleaseIncomplete):  # not visible yet: read it again next time
            self._fetch = None
            self.incomplete = str(error)
            return None
        if is_fatal_store_error(error):  # refused credentials, no such bucket: fails the same way for ever
            if not report:
                return None
            self._fetch = None
            raise error
        if not fetch.reported:
            if not report:
                return None
            fetch.reported = True
            # jittered: samplers that failed together (a store refusal) do not retry together
            fetch.retry_at = self.timer() + self.download_retry_s * random.uniform(0.75, 1.0)
            if isinstance(error, ReleaseDeltaError):
                self._fetch = None
                self._rebuild_failed(latest, error)
            raise _download_failed(latest, error, self.version) from error
        if self.timer() >= (fetch.retry_at or 0.0):
            self._fetch = None  # the next refresh starts a new download
        return None

    def _rebuild_failed(self, release: PolicyRelease, error: ReleaseDeltaError) -> None:
        """Count a failed rebuild of ``release`` and raise (class doc)."""
        self.rebuild_failures += 1
        self.counters.rebuild_failures += 1
        failures = self.rebuild_failures
        if failures >= self.max_rebuild_failures:
            raise type(error)(f"r{release.seq}-v{release.version}: {failures} delta rebuilds or "
                              f"digest checks in a row failed (last: {error})", file=error.file) from error
        full = isinstance(error, ReleaseDigestMismatch)
        raise ReleaseNotLoaded(
            f"r{release.seq}-v{release.version}: {'digest check' if full else 'delta rebuild'} failed "
            f"({error}); the engines keep v{self.version}, the next try rebuilds from the full "
            "release in the store",
            reason="release_digest_mismatch" if full else "delta_rebuild_failed",
            fields={"release_version": release.version, "file": error.file,
                    "rebuild_failures": failures, "max_rebuild_failures": self.max_rebuild_failures},
        ) from error
