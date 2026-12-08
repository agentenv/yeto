"""Node baselines of staged releases: each node keeps its files of the last published release.

A staged release is exported into ``<root>/v<version>-<suffix>/`` on each node that writes
a share of it (``root``: the release staging directory, ``YETO_RL_RELEASE_STAGING``; one
node when one rank writes, every node with :mod:`.release_nodes`). That directory is the
node's *pending* copy; a node that uploads it by object key marks it with the release it
went to (``PENDING.json``: ``seq`` and store ``path``). Once the release is settled the
head decides what each node does with its pending copy (:func:`settle`):

* published (record and ``LATEST`` written) and kept (:meth:`ReleaseBaselines.keeps`):
  *promote* it to ``<root>/current/`` with a stamp (``BASELINE.json``: the release's
  ``seq`` and ``path``); the previous ``current`` goes;
* failed, or nothing published (the same version and hash as ``LATEST``): *discard* it;
  ``current`` stays the last published release.

So ``current`` only ever holds a published release, and its stamp says which. A writer
checks its ``current`` against the release the head expects before it compares anything
(:func:`check_current` with :meth:`ReleaseBaselines.expected`: the last release this head
published, or the store's ``LATEST`` at its start) and drops a copy of any other release:
a node that missed a promotion never compares against the wrong release. At the start of
a process the head's node removes every pending copy and keeps ``current`` only when its
stamp is the store's ``LATEST`` (:func:`clean_start`); another node drops its stale pending
copies when its next export starts (``release_nodes``).

The copy serves the MXFP4 flips of the next release (:mod:`.release_flips`) and, with
a delta chain, its base (a single writer's delta base is this ``current``). The head keeps
it with a delta chain, or when the release has MXFP4 tensors and ``measure`` is on
(``--rl-release-no-flip-baseline`` turns that off: no flips, no disk); otherwise every
node discards its pending copy, as before.

Node-side interface (also the base of per-node deltas): :func:`current` (directory and
stamp), :func:`check_current`, :func:`mark_pending`, :func:`promote`, :func:`discard`,
:func:`settle`, :func:`clean_start`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import release_flips

CURRENT = "current"
STAMP_FILE = "BASELINE.json"  # in current/: the published release it holds
PENDING_STAMP_FILE = "PENDING.json"  # in a pending copy: the release its upload went to
# a pending copy: the staging directory of an export (tempfile.mkdtemp(prefix=f"v{version}-"))
PENDING_NAME = re.compile(r"v\d+-\w+")
_RELEASE_PATH = re.compile(r"r(?P<seq>\d+)-v\d+")


class BaselineError(RuntimeError):
    """A pending copy cannot become the node's baseline."""


@dataclass(frozen=True)
class BaselineStamp:
    """Which published release a node baseline holds: its ``seq`` and its directory in
    the store (``path``, ``r<seq>-v<version>``)."""

    seq: int
    path: str

    @classmethod
    def of(cls, release: Any) -> BaselineStamp:
        """The stamp of a ``PolicyRelease``."""
        return cls(int(release.seq), str(release.path))

    @classmethod
    def from_key(cls, key_prefix: str) -> BaselineStamp | None:
        """The stamp of the release a store key prefix names (``.../r<seq>-v<version>``)."""
        name = str(key_prefix).rstrip("/").rsplit("/", 1)[-1]
        match = _RELEASE_PATH.fullmatch(name)
        return None if match is None else cls(int(match["seq"]), name)

    @classmethod
    def coerce(cls, value: BaselineStamp | Mapping[str, Any] | None) -> BaselineStamp | None:
        """A stamp from itself or its JSON form (None, or a malformed one: None)."""
        if value is None or isinstance(value, BaselineStamp):
            return value
        try:
            return cls(int(value["seq"]), str(value["path"]))
        except (KeyError, TypeError, ValueError):
            return None

    def to_json(self) -> dict[str, Any]:
        return {"seq": self.seq, "path": self.path}


def _write_stamp(directory: Path, name: str, stamp: BaselineStamp) -> None:
    tmp = directory / f".{name}.tmp"
    tmp.write_text(json.dumps(stamp.to_json(), sort_keys=True), encoding="utf-8")
    os.replace(tmp, directory / name)


def read_stamp(directory: str | os.PathLike[str], name: str = STAMP_FILE) -> BaselineStamp | None:
    """The stamp ``name`` in ``directory`` (None: none, or unreadable)."""
    try:
        return BaselineStamp.coerce(json.loads((Path(directory) / name).read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return None


def current(root: str | os.PathLike[str]) -> tuple[Path, BaselineStamp] | None:
    """The node's baseline under ``root``: ``(directory, stamp)``, None without one (or
    without a readable stamp)."""
    directory = Path(root) / CURRENT
    stamp = read_stamp(directory) if directory.is_dir() else None
    return None if stamp is None else (directory, stamp)


def drop_current(root: str | os.PathLike[str]) -> None:
    """Remove the node's baseline (its stamp first: a removal cut short leaves no stamp)."""
    directory = Path(root) / CURRENT
    try:
        (directory / STAMP_FILE).unlink()
    except OSError:
        pass
    shutil.rmtree(directory, ignore_errors=True)


def check_current(root: str | os.PathLike[str],
                  expected: BaselineStamp | Mapping[str, Any] | None) -> tuple[Path, BaselineStamp] | None:
    """The node's baseline when it holds the ``expected`` release; any other copy (and
    one without a stamp) is removed, and None returned."""
    found = current(root)
    wanted = BaselineStamp.coerce(expected)
    if found is not None and wanted is not None and found[1] == wanted:
        return found
    if found is not None or (Path(root) / CURRENT).exists():
        drop_current(root)
    return None


def mark_pending(pending: str | os.PathLike[str], stamp: BaselineStamp | Mapping[str, Any] | None) -> None:
    """Record in the pending copy which release its upload went to (nothing for None)."""
    stamp = BaselineStamp.coerce(stamp)
    if stamp is not None and Path(pending).is_dir():
        _write_stamp(Path(pending), PENDING_STAMP_FILE, stamp)


def promote(pending: str | os.PathLike[str], stamp: BaselineStamp | Mapping[str, Any]) -> Path:
    """Make the pending copy (a directory under the staging root) the node's baseline of
    the published release ``stamp``; returns ``<root>/current``. Raises
    :class:`BaselineError` (and leaves no baseline) when the copy is missing or was
    uploaded into another release."""
    pending, wanted = Path(pending), BaselineStamp.coerce(stamp)
    if wanted is None:
        raise BaselineError(f"no release stamp to promote {pending} with")
    root = pending.parent
    if not pending.is_dir():
        found = current(root)
        if found is not None and found[1] == wanted:
            return found[0]  # promoted already (a staging directory two writers share)
        drop_current(root)
        raise BaselineError(f"{pending}: no pending copy on this node")
    marked = read_stamp(pending, PENDING_STAMP_FILE)
    if marked is not None and marked != wanted:
        drop_current(root)
        raise BaselineError(f"{pending} was uploaded into {marked.path}, not {wanted.path}")
    _write_stamp(pending, STAMP_FILE, wanted)  # before the rename: the rename is the commit
    (pending / PENDING_STAMP_FILE).unlink(missing_ok=True)
    drop_current(root)
    os.replace(pending, root / CURRENT)
    return root / CURRENT


def discard(pending: str | os.PathLike[str]) -> None:
    """Remove a pending copy (no-op when it is gone, e.g. promoted)."""
    shutil.rmtree(Path(pending), ignore_errors=True)


PROMOTED, DISCARDED, DROPPED = "promoted", "discarded", "dropped"


def settle(pending: str | os.PathLike[str], stamp: BaselineStamp | Mapping[str, Any] | None, *,
           keep: bool) -> str:
    """On a node, once its release is settled (module doc): ``stamp`` is the published
    release (None: nothing published). Kept: promote; published but not kept: discard
    and drop the old baseline (it no longer holds the last published release); not
    published: discard. Returns :data:`PROMOTED`, :data:`DROPPED` or :data:`DISCARDED`."""
    stamp = BaselineStamp.coerce(stamp)
    if stamp is not None and keep:
        promote(pending, stamp)
        return PROMOTED
    discard(pending)
    if stamp is not None:
        drop_current(Path(pending).parent)
        return DROPPED
    return DISCARDED


def stamp_of(release: Any) -> BaselineStamp | None:
    """The stamp of a ``PolicyRelease``, a stamp or its JSON form (None: None)."""
    if release is None or isinstance(release, BaselineStamp | Mapping):
        return BaselineStamp.coerce(release)
    return BaselineStamp.of(release)


def clean_start(root: str | os.PathLike[str], latest: Any = None) -> BaselineStamp | None:
    """Process start on the head's node: remove everything under ``root`` but a baseline
    that holds ``latest`` (the store's ``LATEST`` record, a stamp, or None); returns the
    kept baseline's stamp."""
    root = Path(root)
    kept = check_current(root, stamp_of(latest)) if root.is_dir() else None
    if root.is_dir():
        for entry in root.iterdir():
            if kept is not None and entry == kept[0]:
                continue
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry, ignore_errors=True)
            else:
                entry.unlink(missing_ok=True)
    return None if kept is None else kept[1]


# ---------------------------------------------------------------- the head
class _Measure:
    """A flip measurement running beside the upload (``result()`` joins it)."""

    def __init__(self, run: Callable[[], dict[str, Any] | None] | None = None,
                 value: dict[str, Any] | None = None, log: Callable[[str], None] | None = None) -> None:
        self._value, self._log, self._thread = value, log, None
        if run is not None:
            def target() -> None:
                try:
                    self._value = run()
                except Exception as error:  # noqa: BLE001 - a measurement never fails a release
                    if self._log is not None:
                        self._log(f"[yeto-release] MXFP4 flip measurement failed: {type(error).__name__}: {error}")
            self._thread = threading.Thread(target=target, name="yeto-release-flips", daemon=True)
            self._thread.start()

    def result(self) -> dict[str, Any] | None:
        if self._thread is not None:
            self._thread.join()
        return self._value


class ReleaseBaselines:
    """The head's side (module doc): which published release the node baselines hold
    (:attr:`stamp`), whether a release's copies are kept, and each staged export's flips
    and settlement. ``root``: the staging directory on the head's node. ``delta``: the
    trainer releases along a delta chain (the copy is its base: always kept).
    ``measure``: keep the copy of an MXFP4 release for its flips."""

    def __init__(self, root: str | os.PathLike[str], *, delta: bool = False, measure: bool = True,
                 log: Callable[[str], None] | None = None) -> None:
        self.root = Path(root)
        self.delta = bool(delta)
        self.measure = bool(measure)
        self.stamp: BaselineStamp | None = None
        self.log = log or (lambda line: print(line, flush=True))
        self._nodes: dict[Path, tuple[dict[str, Any] | None, Callable[[BaselineStamp | None, bool], Any]]] = {}

    def start(self, latest: Any = None) -> BaselineStamp | None:
        """Process start (:func:`clean_start` on the head's node); the store's ``latest``
        release is then what every node's baseline must hold."""
        kept = clean_start(self.root, latest)
        self.stamp = stamp_of(latest)
        if kept is not None:
            self.log(f"[yeto-release] kept this node's baseline of {kept.path} (the store's LATEST)")
        return kept

    def expected(self) -> dict[str, Any] | None:
        """The release a writer's baseline must hold to be compared against (JSON form);
        None when no copy is ever kept (no delta chain, ``measure`` off): every writer
        drops its baseline."""
        if self.stamp is None or not (self.delta or self.measure):
            return None
        return self.stamp.to_json()

    def keeps(self, report: Mapping[str, Any] | None) -> bool:
        """Whether the nodes keep their copies of a release whose flip report is ``report``."""
        return self.delta or (self.measure and release_flips.has_mxfp4(report))

    def note_nodes(self, staged: str | os.PathLike[str], reports: Sequence[Mapping[str, Any] | None],
                   settle_nodes: Callable[[BaselineStamp | None, bool], Any]) -> None:
        """An export written by node (:mod:`.release_nodes`): the ranks' reports (each
        writer's ``flips``) and ``settle_nodes(stamp, keep)``, which runs :func:`settle`
        on every writing node."""
        flips = release_flips.merge_reports((row or {}).get("flips") for row in reports)
        self._nodes[Path(staged)] = (flips, settle_nodes)

    def keeps_export(self, staged: str | os.PathLike[str]) -> bool:
        """Whether the nodes of the by-node export in ``staged`` keep their copies once
        it is published (so they hold them after their upload)."""
        noted = self._nodes.get(Path(staged))
        return noted is not None and self.keeps(noted[0])

    def measure_flips(self, staged: str | os.PathLike[str]) -> _Measure:
        """The flip report of the export in ``staged`` against the baseline: what the
        writers counted (by node), else counted from the files here, on a thread."""
        staged = Path(staged)
        if staged in self._nodes:
            return _Measure(value=self._nodes[staged][0])

        def run() -> dict[str, Any] | None:
            found = check_current(self.root, self.expected())
            return release_flips.merge_reports([release_flips.directory_flips(staged, None if found is None
                                                                              else found[0])])

        return _Measure(run, log=self.log)

    def finish(self, staged: str | os.PathLike[str], release: Any,
               report: Mapping[str, Any] | None) -> Path | None:
        """Settle the export in ``staged`` (``release``: what the store now holds, None
        when nothing was published); returns this node's new baseline directory when the
        copy here was promoted (a single writer), else None. A by-node export whose
        copies are not kept settles nothing on the nodes: each dropped its copy after its
        upload."""
        staged = Path(staged)
        stamp = None if release is None else BaselineStamp.of(release)
        keep = stamp is not None and self.keeps(report)
        kept = None
        nodes = self._nodes.pop(staged, None)
        try:
            if nodes is not None:
                if self.keeps(nodes[0]):
                    nodes[1](stamp, keep)
            elif settle(staged, stamp, keep=keep) == PROMOTED:
                kept = self.root / CURRENT
        except Exception as error:  # noqa: BLE001 - the release is settled; a lost baseline is a full copy later
            self.log(f"[yeto-release] node baseline of {staged.name} not kept: {type(error).__name__}: {error}")
            if nodes is None:
                drop_current(self.root)
        finally:
            discard(staged)  # what is left of it here (a promoted copy is gone from here)
        if stamp is not None:
            self.stamp = stamp
        return kept

    def flip_fields(self, report: Mapping[str, Any] | None, baseline: BaselineStamp | None) -> dict[str, Any]:
        """The ``rl_policy_released`` fields of ``report`` (:func:`.release_flips.event_fields`)."""
        return release_flips.event_fields(report, baseline_seq=None if baseline is None else baseline.seq)


__all__ = ["CURRENT", "PENDING_STAMP_FILE", "STAMP_FILE", "BaselineError", "BaselineStamp", "ReleaseBaselines",
           "check_current", "clean_start", "current", "discard", "drop_current", "mark_pending", "promote",
           "read_stamp", "settle", "stamp_of"]
