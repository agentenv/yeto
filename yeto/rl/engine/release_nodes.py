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

Each node's staging directory is removed once its upload ended (also after a
failure: the next release is written into a new directory). A release with a delta
chain (``--rl-release-delta-full-every``) stays with one writer: its encoder needs
the whole release on the driver's disk.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .hf_export import COMPLETE_MARKER
from .object_store import object_size, upload_file
from .policy_release import PolicyReleaseError

INDEX_FILE = "model.safetensors.index.json"
HF_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf")
# the staging directories ReleasingPublisher creates (tempfile.mkdtemp(prefix=f"v{version}-"))
_STAGE_NAME = re.compile(r"v\d+-\w+")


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
    """A new, empty ``path``; earlier staging directories beside it are removed (a
    node other than the driver's keeps no copy of a release once it uploaded it,
    and none of an export that was stopped part way)."""
    if path.parent.is_dir():
        for old in path.parent.iterdir():
            if old != path and old.is_dir() and _STAGE_NAME.fullmatch(old.name):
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
                            completion_marker: str | None = COMPLETE_MARKER) -> dict[str, Any]:
    """Write a release into ``path`` on every node (collective; module doc).

    ``buckets``: the exporter's HF weight buckets (``[(name, tensor), ...]`` each,
    the same on every rank). ``base_checkpoint``: rank 0 copies its metadata files;
    ``finish(path)`` then runs on rank 0, before any writer lists its files.
    ``host``: this rank's node (default: the host name). ``group``: the CPU (gloo)
    process group of the collectives (default: the world). Returns this rank's
    ``{"rank", "host", "writer", "files"}``: ``files`` is ``{name: size}`` of what
    the writer holds on its node (``{}`` for any other rank). Raises on every rank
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
    failed = [(r, e) for r, e in enumerate(gather(None if error is None else repr(error))) if e]
    if failed:
        raise PolicyReleaseError("release staging failed: " + "; ".join(
            f"rank {r} ({hosts[r]}): {e}" for r, e in failed))

    weight_map: dict[str, tuple[int, str]] = {}  # tensor -> (bucket, file)
    total_size = 0
    index = 0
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
        try:
            save_file(tensors, str(path / name))
        except Exception as exc:  # noqa: BLE001 - the peers finish their gathers first
            error = exc
        del tensors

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
    return {"rank": rank, "host": host, "writer": writer, "files": local_files(path) if writer else {}}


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


def upload_node_share(staged: str | os.PathLike[str], files: Mapping[str, int], key_prefix: str,
                      objects: Any, *, remove: bool = True) -> dict[str, Any]:
    """On the node: upload ``files`` of ``staged`` as ``<key_prefix>/<name>`` and
    report ``{"sizes": {name: bytes on this disk}, "errors": {name: error}}``.
    Uses the object store's many-file upload when it has one (``write_files``:
    parallel processes on an ``s3://`` store). ``remove``: drop ``staged`` after."""
    staged = Path(staged)
    sizes: dict[str, int] = {}
    errors: dict[str, str] = {}
    try:
        items = []
        for name, expected in sorted(files.items()):
            source = staged / name
            if not source.is_file():
                errors[name] = f"not on this node's disk ({source})"
                continue
            size = source.stat().st_size
            if size != int(expected):
                errors[name] = f"{size} bytes on this node's disk, the export reported {int(expected)}"
                continue
            sizes[name] = size
            items.append((f"{key_prefix}/{name}", source))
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
    finally:
        if remove:
            shutil.rmtree(staged, ignore_errors=True)
    for name in errors:
        sizes.pop(name, None)
    return {"sizes": sizes, "errors": errors}


def publish_node_shares(shares: Sequence[NodeShare], key_prefix: str, objects: Any,
                        run_on_node: Callable[[Sequence[NodeShare]], list[Any]],
                        log: Callable[[str], None] | None = None) -> dict[str, int]:
    """Upload every node's share (``run_on_node(shares)``: each share's
    :func:`upload_node_share` result, or the exception its node raised, in order) and
    check the objects (module doc). Returns ``{name: size}`` of the release's files
    for its record; raises :class:`NodeUploadError` naming each failed node and file."""
    say = log or (lambda line: print(line, flush=True))
    results = run_on_node(shares)
    problems: list[str] = []
    files: dict[str, int] = {}
    for share, result in zip(shares, results, strict=True):
        if isinstance(result, BaseException):
            problems.append(f"node {share.host}: upload failed: {type(result).__name__}: {result}")
            continue
        for name, message in sorted((result.get("errors") or {}).items()):
            problems.append(f"node {share.host}: file {name}: {message}")
        for name, size in (result.get("sizes") or {}).items():
            files[name] = int(size)
    if not problems:
        for share in shares:
            for name, size in sorted(share.files.items()):
                stored = object_size(objects, f"{key_prefix}/{name}")
                if stored is None:
                    problems.append(f"node {share.host}: file {name}: not in the object store after its upload")
                elif int(stored) != int(size) or files.get(name) != int(size):
                    problems.append(f"node {share.host}: file {name}: the object store holds {stored} bytes, "
                                    f"the node uploaded {files.get(name)} of {int(size)}")
    if not problems and INDEX_FILE in files:
        raw = objects.read(f"{key_prefix}/{INDEX_FILE}")
        named = set(json.loads(raw)["weight_map"].values()) if raw is not None else set()
        missing = sorted(named - set(files))
        if raw is None:
            problems.append(f"{INDEX_FILE}: not readable from the object store")
        elif missing:
            problems.append(f"{INDEX_FILE} names {len(missing)} file(s) no node uploaded (first: {missing[0]})")
    if problems:
        for line in problems:
            say(f"[yeto-release] node upload of {key_prefix}: {line}")
        raise NodeUploadError(f"release {key_prefix} not published: " + "; ".join(problems))
    say(f"[yeto-release] {key_prefix}: {len(files)} files from {len(shares)} node(s) checked in the store "
        f"({', '.join(f'{s.host}: {len(s.files)}' for s in shares)})")
    return dict(sorted(files.items()))
