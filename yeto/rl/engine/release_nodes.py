"""Staged full releases of a trainer on several nodes: each node writes and uploads its share.

A staged release (``policy_release`` module doc) is exported into a staging
directory on each node's local disk. With one writer (rank 0) every file lands on
node 0 and node 0 uploads all of it: a 128-expert Kimi-K3.1 release is about 207 GB
and one node tops out near 270 MB/s, so the upload alone takes 12-15 minutes and
grows with the trained experts. Here the files are spread over the nodes:

* :func:`write_hf_shards_by_node` (collective, every trainer rank): the HF weight
  buckets come from the exporter's iterator, which hands every rank the same full
  tensors in the same order (Miles' ``SnapshotPublisher`` iterator gathers PP, TP
  and EP before it yields). Bucket ``k`` (1-based) is written by
  ``writers[(k - 1) % len(writers)]`` as ``model-{k:05d}.safetensors``, where the
  writers are each node's first rank (the ranks' host names, gathered once). Rank 0
  then writes ``model.safetensors.index.json`` from every writer's tensor map, plus
  the base checkpoint's metadata files. File names, the index and every tensor's
  bytes are those of a single writer (Miles' ``SnapshotPublisher.write_model``):
  only the node that holds each file differs.
* :func:`publish_node_shares` (the driver, on its upload thread): each node uploads
  the files on its own disk (``run_on_node``, a Ray task pinned to the node in the
  Miles adapter) and reports every object key with its size; the driver then
  checks each key in the object store (a HEAD: present, of the reported size) and
  that the uploaded index names no file nobody uploaded. Only then does
  ``PolicyReleaseStore.release_staged`` write the record and ``LATEST``. A node
  that fails, or a size that differs, raises :class:`NodeUploadError` naming the
  node and the file: no record, ``LATEST`` stays on the previous release.

Each node's staging directory is its pending copy of the release
(:mod:`.release_baseline`). It is removed once its upload ended, unless the head keeps
the copies of this release: then the node marks it with the release it went to and
the head has every node promote it to the node's baseline once the release is
published, or discard it when it is not (:func:`.release_baseline.settle`). A writer
drops a baseline of any release but the one the head expects (``baseline``) and
reports the census of the MXFP4 tensors it wrote (names and dtypes, no extra pass over
the data: :mod:`.release_flips`). Each node then measures the flips of its files against
its baseline beside its own upload and reports them with it. A measurement still
running when the upload ends is never waited for there: it goes on, held in the node's
pending copy (pending), and the node's settlement waits for it before it promotes the
copy (``release_baseline.settle_measured``, after the release is published) and brings
its result back (:func:`settle_node_shares`).

A release of a delta chain (``--rl-release-delta-full-every``) is encoded on the
nodes too: before its upload each node writes the delta of each of its files
against its baseline's copy of the same file (``release_delta.encode_one``) and
uploads that instead (``upload_node_share(encode=...)``,
``policy_release.node_encoding``). A file goes whole when the node's baseline is not
the delta's base release (or the base release carries no sha256 to check the copy
against), holds no file of that name and size, holds one whose sha256 is not the
base release's, or when its delta is above half its size; the other files stay
deltas. Every node reports each file's entry (mode, size, sha256,
changed words) and the driver puts them into the record (``NodeUpload``), so a
sampler rebuilds the release as from one writer's delta. A full release of the chain
carries each file's sha256 the same way. ``--rl-release-no-node-delta`` (or
``YETO_RL_RELEASE_EXPORT=miles``) keeps the chain on one writer: rank 0 writes the
release and the driver encodes it on node 0.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import release_baseline, release_delta
from .hf_export import COMPLETE_MARKER
from .object_store import object_size, upload_file
from .policy_release import MAX_DELTA_RATIO, NodeUpload, PolicyReleaseError
from . import release_flips

INDEX_FILE = "model.safetensors.index.json"
HF_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf")
# the staging directories ReleasingPublisher creates (tempfile.mkdtemp(prefix=f"v{version}-"))
_STAGE_NAME = release_baseline.PENDING_NAME
# the deltas a node encodes before its upload, beside its staging directory (gone after it)
_DELTA_NAME = re.compile(r"\.v\d+-\w+\.[\w-]+\.delta")
NO_BASELINE = "no_baseline"  # a whole file: the node holds no copy of the delta's base release


class NodeUploadError(PolicyReleaseError):
    """A node's share of a release did not reach the object store whole."""


def shard_name(index: int) -> str:
    """The file of bucket ``index`` (1-based), as a single writer names it."""
    return f"model-{int(index):05d}.safetensors"


def node_writers(hosts: Sequence[str]) -> list[int]:
    """The writing rank of each node: the first rank of each host, in rank order."""
    seen: dict[str, int] = {}
    for rank, host in enumerate(hosts):
        seen.setdefault(str(host), rank)
    return sorted(seen.values())


def shard_owner(index: int, writers: Sequence[int]) -> int:
    """The rank that writes bucket ``index`` (1-based)."""
    return int(writers[(int(index) - 1) % len(writers)])


def is_hf_metadata_file(path: Path) -> bool:
    """A base checkpoint file a release carries as it is (config, tokenizer, ...):
    no weights, and not the base's index (it would replace the export's)."""
    return path.is_file() and path.suffix not in HF_WEIGHT_SUFFIXES and not path.name.endswith(".index.json")


def _prepare(path: Path) -> None:
    """A new, empty ``path``; earlier staging directories beside it are removed (the
    pending copies of releases that are settled, or of an export that was stopped part
    way, and the deltas of an upload that was). The node's baseline
    (``release_baseline.CURRENT``) stays."""
    if path.parent.is_dir():
        for old in path.parent.iterdir():
            if old != path and old.is_dir() and (_STAGE_NAME.fullmatch(old.name) or _DELTA_NAME.fullmatch(old.name)
                                                 or old.name.startswith(release_baseline.RETIRED_PREFIX)):
                shutil.rmtree(old, ignore_errors=True)
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)


def local_files(path: Path) -> dict[str, int]:
    """{name: size} of the files a node holds of a release (not the completion marker)."""
    if not path.is_dir():
        return {}
    return {p.name: p.stat().st_size for p in sorted(path.iterdir())
            if p.is_file() and p.name != COMPLETE_MARKER}


def write_hf_shards_by_node(path: str | os.PathLike[str], buckets: Iterable[Sequence[tuple[str, Any]]], *,
                            base_checkpoint: str | os.PathLike[str] | None = None,
                            host: str | None = None, group: Any = None,
                            save_file: Callable[[dict[str, Any], str], None] | None = None,
                            finish: Callable[[Path], None] | None = None,
                            completion_marker: str | None = COMPLETE_MARKER,
                            baseline: Mapping[str, Any] | None = None,
                            on_shard_written: Callable[[str, Path, int], None] | None = None) -> dict[str, Any]:
    """Write a release into ``path`` on every node (collective; module doc).

    ``buckets``: the exporter's HF weight buckets (``[(name, tensor), ...]`` each,
    the same on every rank). ``base_checkpoint``: rank 0 copies its metadata files;
    ``finish(path)`` then runs on rank 0, before any writer lists its files.
    ``host``: this rank's node (default: the host name). ``group``: the CPU (gloo)
    process group of the collectives (default: the world). ``baseline``: the stamp
    (``{"seq", "path"}``) of the published release a writer's baseline under
    ``path.parent`` must hold to stay (``release_baseline.check_current``; None: a writer
    drops any baseline). ``on_shard_written(name, shard_path, size)``: optional
    per-shard callback invoked on the owning writer immediately after each shard
    file is saved (default None: no extra work). Returns this rank's
    ``{"rank", "host", "writer", "files", "census"}``: ``files`` is ``{name: size}`` of
    what the writer holds on its node (``{}`` for any other rank), ``census`` the
    ``release_flips`` census of the tensors it wrote (None for any other rank). Raises on every rank
    when any rank failed; the writers then remove their directory."""
    import torch.distributed as dist

    if save_file is None:
        from safetensors.torch import save_file
    path = Path(path)
    rank = dist.get_rank(group)
    world = dist.get_world_size(group)
    host = str(host or socket.gethostname())

    def gather(obj: Any) -> list[Any]:
        out: list[Any] = [None] * world
        dist.all_gather_object(out, obj, group=group)
        return out

    hosts = gather(host)
    writers = node_writers(hosts)
    writer = rank in writers
    error = None
    if writer:
        try:
            _prepare(path)
        except Exception as exc:  # noqa: BLE001 - every rank raises it below
            error = exc
        try:
            release_baseline.check_current(path.parent, baseline)
        except Exception:  # noqa: BLE001 - a baseline that cannot be checked is compared against nothing
            pass
    failed = [(r, e) for r, e in enumerate(gather(None if error is None else repr(error))) if e]
    if failed:
        raise PolicyReleaseError("release staging failed: " + "; ".join(
            f"rank {r} ({hosts[r]}): {e}" for r, e in failed))

    weight_map: dict[str, tuple[int, str]] = {}  # tensor -> (bucket, file)
    total_size = 0
    index = 0
    census = release_flips.FlipTally() if writer else None
    for bucket in buckets:
        index += 1
        if rank != shard_owner(index, writers) or error is not None:
            continue  # every rank still runs the bucket's gather (the iterator is collective)
        name = shard_name(index)
        tensors = {}
        for tensor_name, tensor in bucket:
            tensors[tensor_name] = tensor.detach().to("cpu").contiguous()
            weight_map[tensor_name] = (index, name)
            total_size += tensors[tensor_name].numel() * tensors[tensor_name].element_size()
            census.census(tensor_name, tensors[tensor_name].dtype)
        shard_path = path / name
        try:
            save_file(tensors, str(shard_path))
        except Exception as exc:  # noqa: BLE001 - the peers finish their gathers first
            error = exc
        del tensors
        if error is None and on_shard_written is not None:
            try:
                on_shard_written(name, shard_path, shard_path.stat().st_size)
            except Exception as exc:  # noqa: BLE001 - the peers finish their gathers first
                error = exc

    reports = gather({"error": None if error is None else repr(error), "weight_map": weight_map,
                      "total_size": total_size, "buckets": index})
    problems = [f"rank {r} ({hosts[r]}): {row['error']}" for r, row in enumerate(reports) if row["error"]]
    counts = {row["buckets"] for row in reports}
    if len(counts) > 1:
        problems.append(f"the ranks saw different bucket counts {sorted(counts)}")
    if rank == 0 and not problems:
        try:
            _write_index(path, reports, base_checkpoint)
            if finish is not None:
                finish(path)
        except Exception as exc:  # noqa: BLE001 - reported to every rank below
            problems.append(f"rank 0 ({hosts[0]}): index: {exc!r}")
    finals = gather(problems if rank == 0 else None)[0] or []
    if finals or problems:
        if writer:
            shutil.rmtree(path, ignore_errors=True)
        raise PolicyReleaseError("release export by node failed: " + "; ".join(finals or problems))
    if rank == 0 and completion_marker:
        (path / completion_marker).touch()
    return {"rank": rank, "host": host, "writer": writer, "files": local_files(path) if writer else {},
            "census": None if census is None else census.report()}


def _write_index(path: Path, reports: Sequence[Mapping[str, Any]],
                 base_checkpoint: str | os.PathLike[str] | None) -> None:
    """Rank 0: the index of every writer's tensors in bucket order (a single writer's
    insertion order), and the base checkpoint's metadata files."""
    entries = sorted(((bucket, order, tensor, name)
                      for row in reports
                      for order, (tensor, (bucket, name)) in enumerate(row["weight_map"].items())),
                     key=lambda e: (e[0], e[1]))
    if not entries:
        raise PolicyReleaseError(f"release export to {path} produced no weights")
    weight_map = {tensor: name for _bucket, _order, tensor, name in entries}
    total_size = sum(int(row["total_size"]) for row in reports)
    if base_checkpoint is not None and Path(base_checkpoint).is_dir():
        for meta in Path(base_checkpoint).iterdir():
            if is_hf_metadata_file(meta):
                shutil.copy2(meta, path / meta.name)
    index = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
    (path / INDEX_FILE).write_text(json.dumps(index, indent=2))


# ---------------------------------------------------------------- driver: upload and check
@dataclass(frozen=True)
class NodeShare:
    """The files of one release a node holds. ``node``: what ``run_on_node`` pins
    the upload to (the Ray node id); ``host``: for the messages."""

    node: str
    host: str
    files: Mapping[str, int] = field(default_factory=dict)


def node_shares(results: Iterable[Mapping[str, Any] | None]) -> list[NodeShare]:
    """The shares of the writers among the ranks' :func:`write_hf_shards_by_node`
    results (``node`` added by the caller). A file two writers report (a staging
    directory both nodes see) belongs to the first."""
    shares, taken = [], set()
    for row in results:
        if not row or not row.get("writer"):
            continue
        node = str(row.get("node") or "")
        if not node:
            raise NodeUploadError(f"rank {row.get('rank')} ({row.get('host')}) wrote release files "
                                  "but reported no node to upload them from")
        files = {name: int(size) for name, size in sorted((row.get("files") or {}).items())
                 if name not in taken}
        taken.update(files)
        shares.append(NodeShare(node=node, host=str(row.get("host") or node), files=files))
    if not shares:
        raise NodeUploadError("no rank reported release files to upload")
    return shares


def _delta_scratch(staged: Path) -> Path:
    """Where a node writes the deltas of its files of ``staged``: beside it, named for
    this host and process (two nodes can share a staging directory)."""
    tag = re.sub(r"[^\w-]", "_", f"{socket.gethostname()}-{os.getpid()}")
    return staged.parent / f".{staged.name}.{tag}.delta"


def encode_share(staged: Path, names: Sequence[str], encode: Mapping[str, Any], *,
                 workers: int = release_delta.DEFAULT_WORKERS
                 ) -> tuple[dict[str, release_delta.FileEntry], dict[str, Path], dict[str, int], Path]:
    """On the node, before its upload (module doc): each file of ``names`` in
    ``staged`` as a delta against the node's baseline copy of ``encode["base"]``, or
    whole (``policy_release.node_encoding``). Returns ``(entries, {object name: path to
    upload}, {why a file went whole: files}, delta directory)``; the deltas are in the
    delta directory beside ``staged``, which the caller removes. Without the base
    release's sha256 (``base_sha256``) to check the copy against, every file goes
    whole as without a baseline."""
    base = release_baseline.BaselineStamp.coerce(encode.get("base"))
    found = None if base is None else release_baseline.current(staged.parent)
    base_dir = found[0] if found is not None and found[1] == base else None
    digests = encode.get("base_sha256")
    if digests is None:
        base_dir = None
    fmt = int(encode.get("fmt") or 1)
    out = _delta_scratch(staged)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)

    def one(name: str) -> tuple[str, release_delta.FileEntry, Path, str | None]:
        if base_dir is None:
            entry, path, why = release_delta.encode_one(name, staged / name, None, out, fmt=fmt, copy=False)
            return name, entry, path, NO_BASELINE if base is not None else None
        expected = digests.get(name)
        if expected is None:  # the base release holds no such file
            entry, path, _why = release_delta.encode_one(name, staged / name, None, out, fmt=fmt, copy=False)
            return name, entry, path, release_delta.NO_BASE
        entry, path, why = release_delta.encode_one(name, staged / name, base_dir / name, out, fmt=fmt,
                                                    max_ratio=MAX_DELTA_RATIO, base_sha256=expected, copy=False)
        return name, entry, path, why

    with ThreadPoolExecutor(max_workers=max(1, int(workers)), thread_name_prefix="yeto-release-delta") as pool:
        results = list(pool.map(one, sorted(names)))
    entries = {name: entry for name, entry, _path, _why in results}
    items = {(name + release_delta.DELTA_SUFFIX if entry.mode == release_delta.DELTA else name): path
             for name, entry, path, _why in results}
    reasons: dict[str, int] = {}
    for _name, _entry, _path, why in results:
        if why is not None:
            reasons[why] = reasons.get(why, 0) + 1
    return entries, items, dict(sorted(reasons.items())), out


def upload_node_share(staged: str | os.PathLike[str], files: Mapping[str, int], key_prefix: str,
                      objects: Any, *, remove: bool = True, measure: Mapping[str, Any] | None = None,
                      encode: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """On the node: upload ``files`` of ``staged`` as ``<key_prefix>/<name>`` and
    report ``{"sizes": {object name: bytes on this disk}, "errors": {object name:
    error}, "flips", "upload_s"}``. Uses the object store's many-file upload when it has
    one (``write_files``: parallel processes on an ``s3://`` store). ``remove``: drop
    ``staged`` after; else it stays the node's pending copy, marked with the release
    ``key_prefix`` names (``release_baseline.mark_pending``), until the head settles it.
    An empty share (a staging directory another node's share covers) encodes nothing
    and leaves ``staged`` in place. ``measure`` (``{"baseline": stamp}``, with ``remove``
    off): measure the MXFP4 flips of these files against the node's baseline of that
    release beside the upload; ``flips`` is ``{"status", "report"}``, None without
    ``measure``. Still running when the upload ended, the measurement goes on held in
    ``staged`` and ``flips`` is pending (``release_flips.Measurement.hold``): the node's
    settlement reports it (:func:`settle_node_shares`).

    ``encode`` (a release of a delta chain, ``policy_release.node_encoding``): each file
    goes as its delta (``<name>.ydelta``) or whole (:func:`encode_share`, module doc);
    the report adds ``entries`` ({name: ``FileEntry`` dict}), ``reasons`` ({why a file
    went whole: files}) and ``encode_s``."""
    staged = Path(staged)
    sizes: dict[str, int] = {}
    errors: dict[str, str] = {}
    report: dict[str, Any] = {}
    out = None
    running, flips = None, None
    if measure is not None and not remove:
        try:
            found = release_baseline.check_current(staged.parent, measure.get("baseline"))
            running = release_flips.start_measure(staged, None if found is None else found[0], list(files),
                                                  holder=staged)
            flips = {"status": release_flips.NO_BASELINE, "report": None}
        except Exception as exc:  # noqa: BLE001 - a measurement never fails an upload
            flips = {"status": release_flips.ERROR, "report": None, "error": f"{type(exc).__name__}: {exc}"}
    try:
        sources: dict[str, Path] = {}
        for name, expected in sorted(files.items()):
            source = staged / name
            if not source.is_file():
                errors[name] = f"not on this node's disk ({source})"
                continue
            size = source.stat().st_size
            if size != int(expected):
                errors[name] = f"{size} bytes on this node's disk, the export reported {int(expected)}"
                continue
            sources[name] = source
        if encode is not None and not errors and sources:
            started = time.perf_counter()
            entries, sources, reasons, out = encode_share(staged, list(sources), encode)
            report.update(entries={name: entry.to_dict() for name, entry in entries.items()}, reasons=reasons,
                          encode_s=round(time.perf_counter() - started, 3))
        items = [(f"{key_prefix}/{name}", source) for name, source in sorted(sources.items())]
        sizes = {name: source.stat().st_size for name, source in sorted(sources.items())}
        started = time.perf_counter()
        write_files = getattr(objects, "write_files", None)
        if callable(write_files) and items:
            _written, failed = write_files(items)
            for key, message in dict(failed).items():
                errors[key.rsplit("/", 1)[-1]] = str(message)
        else:
            for key, source in items:
                try:
                    upload_file(objects, key, source)
                except Exception as exc:  # noqa: BLE001 - reported per file
                    errors[key.rsplit("/", 1)[-1]] = f"{type(exc).__name__}: {exc}"
        report["upload_s"] = round(time.perf_counter() - started, 3)
    finally:
        if running is not None:
            outcome = running.poll(release_flips.UPLOAD_WAIT_S)  # never waits for it
            if outcome is None:
                # The measurement thread outlives this task in the worker process. Ray (2.56 and
                # 2.58, num_workers_soft_limit -1) ends idle workers only while a node has more
                # workers idle past 1 s than free CPU slots, the oldest idle first. A trainer node
                # keeps most of its slots free (one per GPU, three controllers), so the worker
                # stays. On a node with every slot taken the worker ends about 1 s after the task
                # returns. The settlement then reports error at once (join_held: process gone).
                try:
                    running.hold()  # the settlement waits for it before the copy is renamed
                    flips = {"status": release_flips.PENDING, "report": None}
                except Exception as exc:  # noqa: BLE001 - a measurement never fails an upload
                    running.stop()
                    flips = {"status": release_flips.ERROR, "report": None, "error": f"{type(exc).__name__}: {exc}"}
            else:
                status, measured, error = outcome
                flips = {"status": status, "report": measured, **({"error": error} if error else {})}
        if out is not None:
            shutil.rmtree(out, ignore_errors=True)
        if not remove:
            release_baseline.mark_pending(staged, release_baseline.BaselineStamp.from_key(key_prefix))
        elif files:
            shutil.rmtree(staged, ignore_errors=True)
    for name in errors:
        sizes.pop(name, None)
    return {"sizes": sizes, "errors": errors, "flips": flips, **report}


def settle_node_shares(shares: Sequence[NodeShare], staged: str | os.PathLike[str],
                       stamp: release_baseline.BaselineStamp | None, keep: bool,
                       run_on_node: Callable[..., list[Any]],
                       log: Callable[[str], None] | None = None, *, wait_s: float = 0.0) -> dict[str, Any]:
    """Have every node settle its pending copy of a release
    (``release_baseline.settle_measured``; ``run_on_node(shares, staged, stamp, keep,
    wait_s=...)``: each share's result, or the exception its node raised, in order): a
    published release's measurements still running on the nodes end first, waited for up
    to ``wait_s``. Returns ``{"settled": {host: what it did}, "flips": the outcomes of
    those measurements}``; a node that failed is logged (its baseline is then gone: the
    next release compares nothing there) and brings back no outcome."""
    say = log or (lambda line: print(line, flush=True))
    results = run_on_node(shares, str(staged), stamp, bool(keep), wait_s=float(wait_s))
    out: dict[str, str] = {}
    flips: list[dict[str, Any]] = []
    for share, result in zip(shares, results, strict=True):
        if isinstance(result, BaseException):
            out[share.host] = f"failed: {type(result).__name__}: {result}"
            say(f"[yeto-release] node {share.host}: baseline of {Path(staged).name} not settled: {out[share.host]}")
        elif isinstance(result, Mapping):
            out[share.host] = str(result.get("settled"))
            flips.extend(dict(f) for f in result.get("flips") or () if isinstance(f, Mapping))
        else:
            out[share.host] = str(result)
    return {"settled": out, "flips": flips}


def _share_entries(share: NodeShare, result: Mapping[str, Any],
                   problems: list[str]) -> dict[str, release_delta.FileEntry]:
    """The file entries a node reported for its share (an encoded upload); a file of
    the share without one, or of another size, is a problem."""
    entries = {}
    for name, value in (result.get("entries") or {}).items():
        try:
            entries[str(name)] = release_delta.FileEntry.from_dict(value)
        except (KeyError, TypeError, ValueError) as error:
            problems.append(f"node {share.host}: file {name}: unreadable entry: {error!r}")
    for name, size in sorted(share.files.items()):
        entry = entries.get(name)
        if entry is None:
            problems.append(f"node {share.host}: file {name}: no entry (delta or whole) reported")
        elif entry.size != int(size):
            problems.append(f"node {share.host}: file {name}: the entry is of {entry.size} bytes, "
                            f"the export wrote {int(size)}")
    return {name: entry for name, entry in entries.items() if name in share.files}


def publish_node_shares(shares: Sequence[NodeShare], key_prefix: str, objects: Any,
                        run_on_node: Callable[[Sequence[NodeShare]], list[Any]],
                        log: Callable[[str], None] | None = None,
                        on_results: Callable[[list[Any]], None] | None = None, *,
                        encoded: bool = False) -> NodeUpload:
    """Upload every node's share (``run_on_node(shares)``: each share's
    :func:`upload_node_share` result, or the exception its node raised, in order) and
    check the objects (module doc). ``on_results(results)``: sees those results first
    (the nodes' flips). ``encoded``: the nodes encoded their files
    (``upload_node_share(encode=...)``): each file is in the store as its delta or
    whole, as its entry says. Returns the :class:`~.policy_release.NodeUpload` of the
    record (``entries`` with ``encoded``); raises :class:`NodeUploadError` naming each
    failed node and file."""
    say = log or (lambda line: print(line, flush=True))
    results = run_on_node(shares)
    if on_results is not None:
        try:
            on_results(list(results))
        except Exception as exc:  # noqa: BLE001 - the flips never fail a release
            say(f"[yeto-release] node upload of {key_prefix}: flips not read: {type(exc).__name__}: {exc}")
    problems: list[str] = []
    files: dict[str, int] = {}
    entries: dict[str, release_delta.FileEntry] = {}
    nodes: dict[str, dict[str, Any]] = {}
    for share, result in zip(shares, results, strict=True):
        if isinstance(result, BaseException):
            problems.append(f"node {share.host}: upload failed: {type(result).__name__}: {result}")
            continue
        for name, message in sorted((result.get("errors") or {}).items()):
            problems.append(f"node {share.host}: file {name}: {message}")
        for name, size in (result.get("sizes") or {}).items():
            files[name] = int(size)
        mine = _share_entries(share, result, problems) if encoded else {}
        entries.update(mine)
        node = nodes[share.host] = {"files": len(share.files), "upload_s": result.get("upload_s"),
                                    "bytes": sum(int(v) for v in (result.get("sizes") or {}).values())}
        if encoded:
            modes = release_delta.delta_files(mine)
            node.update(delta=modes[release_delta.DELTA], full=modes[release_delta.FULL_COPY],
                        reasons=dict(result.get("reasons") or {}), encode_s=result.get("encode_s"))
    if not problems:
        for share in shares:
            for name, size in sorted(share.files.items()):
                entry = entries.get(name)
                stored_name = name + release_delta.DELTA_SUFFIX if entry is not None and \
                    entry.mode == release_delta.DELTA else name
                # a whole file is the exported one; a delta is what its node encoded
                want = int(size) if stored_name == name else files.get(stored_name)
                stored = object_size(objects, f"{key_prefix}/{stored_name}")
                if stored is None:
                    problems.append(f"node {share.host}: file {stored_name}: not in the object store after its upload")
                elif want is None or int(stored) != want or files.get(stored_name) != want:
                    problems.append(f"node {share.host}: file {stored_name}: the object store holds {stored} bytes, "
                                    f"the node uploaded {files.get(stored_name)} of {want}")
    released = set(entries) if encoded else set(files)  # the release's files (a delta stands for its file)
    if not problems and INDEX_FILE in files:
        raw = objects.read(f"{key_prefix}/{INDEX_FILE}")
        named = set(json.loads(raw)["weight_map"].values()) if raw is not None else set()
        missing = sorted(named - released)
        if raw is None:
            problems.append(f"{INDEX_FILE}: not readable from the object store")
        elif missing:
            problems.append(f"{INDEX_FILE} names {len(missing)} file(s) no node uploaded (first: {missing[0]})")
    if problems:
        for line in problems:
            say(f"[yeto-release] node upload of {key_prefix}: {line}")
        raise NodeUploadError(f"release {key_prefix} not published: " + "; ".join(problems))
    modes = release_delta.delta_files(entries)
    say(f"[yeto-release] {key_prefix}: {len(files)} files from {len(shares)} node(s) checked in the store "
        f"({', '.join(f'{s.host}: {len(s.files)}' for s in shares)})"
        + (f"; {modes[release_delta.DELTA]} deltas, {modes[release_delta.FULL_COPY]} whole" if encoded else ""))
    return NodeUpload(files=dict(sorted(files.items())), entries=dict(sorted(entries.items())) if encoded else None,
                      nodes=nodes)


# ---------------------------------------------------------------- per-node direct streaming


def create_node_stream_pusher(
    transport: Any,
    *,
    peer_id: str,
    service: str,
    run_id: str,
    release_key: Any,
    staged_dir: str | os.PathLike[str],
    sender_node_id: str,
    sender_role: str = "trainer",
    total_senders: int = 1,
    chunk_bytes: int | None = None,
    hash_alg: str = "sha256",
    ack_window: int | None = None,
    max_buffer_bytes: int | None = None,
    encode: Mapping[str, Any] | None = None,
    encode_workers: int | None = None,
    timeout_s: float = 30.0,
    blake3_hasher: Callable[[bytes | bytearray | memoryview], str] | None = None,
    on_chunk_sent: Callable[[str, int], None] | None = None,
) -> Any:
    """Create a per-node :class:`~.weight_stream.NodeStreamPusher` bound to ``staged_dir``."""
    from .weight_stream import (
        DEFAULT_ACK_WINDOW,
        DEFAULT_CHUNK_BYTES,
        DEFAULT_NODE_PUSHER_ENCODE_WORKERS,
        DEFAULT_NODE_PUSHER_MAX_BUFFER_BYTES,
        NodeStreamPusher,
    )

    return NodeStreamPusher(
        transport,
        peer_id=peer_id,
        service=service,
        run_id=run_id,
        release_key=release_key,
        staged_dir=staged_dir,
        sender_node_id=sender_node_id,
        sender_role=sender_role,
        total_senders=total_senders,
        chunk_bytes=DEFAULT_CHUNK_BYTES if chunk_bytes is None else int(chunk_bytes),
        hash_alg=hash_alg,
        ack_window=DEFAULT_ACK_WINDOW if ack_window is None else int(ack_window),
        max_buffer_bytes=DEFAULT_NODE_PUSHER_MAX_BUFFER_BYTES if max_buffer_bytes is None else int(max_buffer_bytes),
        encode=encode,
        encode_workers=DEFAULT_NODE_PUSHER_ENCODE_WORKERS if encode_workers is None else int(encode_workers),
        timeout_s=timeout_s,
        blake3_hasher=blake3_hasher,
        on_chunk_sent=on_chunk_sent,
    )


def push_node_share(
    staged: str | os.PathLike[str],
    files: Mapping[str, int],
    release_key: Any,
    pusher: Any,
    *,
    remove: bool = True,
    measure: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """On a trainer node: finish streaming ``files`` of ``staged`` via ``pusher``.

    Mirrors :func:`upload_node_share` for the direct-stream path:
    * submits any remaining files not already enqueued by ``on_shard_written``
      (such as rank 0 metadata and ``model.safetensors.index.json``),
    * runs :func:`release_flips.start_measure` beside the stream without waiting
      for it to finish (holding an unfinished measurement in ``staged`` for
      ``settle_node_shares``),
    * marks ``staged`` as pending (``release_baseline.mark_pending``) when
      ``remove`` is False so two-phase ``pending -> current`` promotion stays
      intact, or removes ``staged`` when ``remove`` is True.
    """
    staged_path = Path(staged)
    errors: dict[str, str] = {}
    running, flips = None, None
    if measure is not None and not remove:
        try:
            found = release_baseline.check_current(staged_path.parent, measure.get("baseline"))
            running = release_flips.start_measure(
                staged_path,
                None if found is None else found[0],
                list(files),
                holder=staged_path,
            )
            flips = {"status": release_flips.NO_BASELINE, "report": None}
        except Exception as exc:  # noqa: BLE001 - a measurement never fails a push
            flips = {"status": release_flips.ERROR, "report": None, "error": f"{type(exc).__name__}: {exc}"}

    push_report = None
    try:
        for name, expected in sorted(files.items()):
            source = staged_path / name
            if not source.is_file():
                errors[name] = f"not on this node's disk ({source})"
                continue
            size = source.stat().st_size
            if size != int(expected):
                errors[name] = f"{size} bytes on this node's disk, the export reported {int(expected)}"
                continue
            pusher.submit_file(name, source)
        if errors:
            pusher.abort(reason="missing_or_mismatched_local_file")
        else:
            push_report = pusher.finish(raise_on_error=False)
    except BaseException:
        pusher.abort(reason="push_node_share_error")
        raise
    finally:
        if running is not None:
            outcome = running.poll(release_flips.UPLOAD_WAIT_S)
            if outcome is None:
                try:
                    running.hold()
                    flips = {"status": release_flips.PENDING, "report": None}
                except Exception as exc:  # noqa: BLE001 - a measurement never fails a push
                    running.stop()
                    flips = {"status": release_flips.ERROR, "report": None, "error": f"{type(exc).__name__}: {exc}"}
            else:
                status, measured, error = outcome
                flips = {"status": status, "report": measured, **({"error": error} if error else {})}
        if not remove:
            release_baseline.mark_pending(
                staged_path,
                release_baseline.BaselineStamp(int(release_key.seq), str(release_key.path)),
            )
        elif files:
            shutil.rmtree(staged_path, ignore_errors=True)

    if push_report is None:
        return {"sizes": {}, "errors": errors, "flips": flips, "upload_s": 0.0, "push_s": 0.0}
    result = push_report.to_node_result(flips=flips)
    if errors:
        result["errors"] = {**result.get("errors", {}), **errors}
        for name in errors:
            result["sizes"].pop(name, None)
    return result


def publish_direct_node_shares(
    shares: Sequence[NodeShare],
    release_key: Any,
    run_on_node: Callable[[Sequence[NodeShare]], list[Any]],
    *,
    index_path: str | os.PathLike[str] | None = None,
    log: Callable[[str], None] | None = None,
    on_results: Callable[[list[Any]], None] | None = None,
    encoded: bool = False,
) -> NodeUpload:
    """Aggregate per-node direct-stream push results into a :class:`NodeUpload`.

    Mirrors :func:`publish_node_shares` without requiring an object-store HEAD
    pass: each node has already verified chunk ACKs and whole-file SHA-256 on
    the receiver via :class:`~.weight_stream.NodeStreamPusher`. Raises
    :class:`NodeUploadError` if any node failed, missed an entry, or left an
    index-referenced shard unpushed.
    """
    say = log or (lambda line: print(line, flush=True))
    results = run_on_node(shares)
    if on_results is not None:
        try:
            on_results(list(results))
        except Exception as exc:  # noqa: BLE001 - flips never fail a release
            say(f"[yeto-release] direct stream {release_key.path}: flips not read: {type(exc).__name__}: {exc}")

    problems: list[str] = []
    files: dict[str, int] = {}
    entries: dict[str, release_delta.FileEntry] = {}
    nodes: dict[str, dict[str, Any]] = {}
    for share, result in zip(shares, results, strict=True):
        if isinstance(result, BaseException):
            problems.append(f"node {share.host}: direct stream failed: {type(result).__name__}: {result}")
            continue
        for name, message in sorted((result.get("errors") or {}).items()):
            problems.append(f"node {share.host}: file {name}: {message}")
        for name, size in (result.get("sizes") or {}).items():
            files[name] = int(size)
        mine = _share_entries(share, result, problems) if encoded else {}
        entries.update(mine)
        node: dict[str, Any] = {
            "files": len(share.files),
            "upload_s": result.get("upload_s"),
            "push_s": result.get("push_s", result.get("upload_s")),
            "bytes": sum(int(v) for v in (result.get("sizes") or {}).values()),
        }
        if result.get("stream_stats") is not None:
            node["stream_stats"] = dict(result["stream_stats"])
        if encoded:
            modes = release_delta.delta_files(mine)
            node.update(
                delta=modes[release_delta.DELTA],
                full=modes[release_delta.FULL_COPY],
                reasons=dict(result.get("reasons") or {}),
                encode_s=result.get("encode_s"),
            )
        nodes[share.host] = node

    if not problems:
        for share in shares:
            for name, size in sorted(share.files.items()):
                entry = entries.get(name)
                wire_name = (
                    name + release_delta.DELTA_SUFFIX
                    if entry is not None and entry.mode == release_delta.DELTA
                    else name
                )
                if wire_name not in files:
                    problems.append(f"node {share.host}: file {wire_name}: not streamed")
                elif wire_name == name and files[wire_name] != int(size):
                    problems.append(
                        f"node {share.host}: file {wire_name}: streamed {files[wire_name]} bytes of {int(size)}"
                    )

    released = set(entries) if encoded else set(files)
    if not problems and index_path is not None:
        idx_file = Path(index_path)
        if idx_file.is_file():
            named = set(json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"].values())
            missing = sorted(named - released)
            if missing:
                problems.append(f"{INDEX_FILE} names {len(missing)} file(s) no node streamed (first: {missing[0]})")

    if problems:
        for line in problems:
            say(f"[yeto-release] direct stream {release_key.path}: {line}")
        raise NodeUploadError(f"direct stream release {release_key.path} failed: " + "; ".join(problems))

    modes = release_delta.delta_files(entries)
    say(
        f"[yeto-release] {release_key.path}: {len(files)} files streamed directly from {len(shares)} node(s) "
        f"({', '.join(f'{s.host}: {len(s.files)}' for s in shares)})"
        + (f"; {modes[release_delta.DELTA]} deltas, {modes[release_delta.FULL_COPY]} whole" if encoded else "")
    )
    return NodeUpload(
        files=dict(sorted(files.items())),
        entries=dict(sorted(entries.items())) if encoded else None,
        nodes=nodes,
    )
