"""Staged releases written and uploaded by node (``yeto.rl.engine.release_nodes``).

The writer runs on 4 CPU gloo ranks standing for 2 nodes x 2 ranks: each "node" has
its own staging directory, and the HF buckets come from an iterator that gathers
every tensor from the ranks' slices (as Miles' publisher iterator gathers TP/EP), so
the writes interleave with real collectives. The result must be the single writer's
release: Miles' ``SnapshotPublisher.write_model`` (rank 0 writes every file; copied
below as the reference) gives the same file names, the same index and the same bytes
for every tensor. The upload half runs against a directory object store and a fake
``run_on_node``: all nodes succeed, a node fails, a size differs."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import load_file, save_file

from yeto.rl.engine import release_nodes as rn
from yeto.rl.engine.object_store import DirectoryObjectStore
from yeto.rl.engine.policy_release import LATEST, RECORD, PolicyFollower, PolicyReleaseError, PolicyReleaseStore
from yeto.rl.engine.resume import CheckpointStore

WORLD, PER_NODE = 4, 2
BUCKETS = 7  # uneven over 2 writers: node 0 writes 4, node 1 writes 3


def _full_buckets() -> list[list[tuple[str, torch.Tensor]]]:
    """The full HF tensors of the release (the same on every rank), several dtypes."""
    g = torch.Generator().manual_seed(7)
    out = []
    for b in range(BUCKETS):
        bucket = []
        for e in range(3 if b % 2 else 2):
            layer = 1 + b
            name = f"language_model.model.layers.{layer}.block_sparse_moe.experts.{e}.w1.weight"
            bucket.append((name, torch.randint(0, 255, (8, 16), generator=g, dtype=torch.uint8)))
            bucket.append((name.replace(".weight", ".weight_scale"),
                           torch.randn(8, 4, generator=g).to(torch.bfloat16)))
        bucket.append((f"language_model.model.layers.{1 + b}.self_attn.o_proj.weight",
                       torch.randn(4, 8, generator=g, dtype=torch.float32)))
        out.append(bucket)
    return out


def _gathered_buckets(rank: int, world: int):
    """Yield each bucket after an all_gather of every tensor's row slices (a TP gather)."""
    for bucket in _full_buckets():
        out = []
        for name, full in bucket:
            rows = full.shape[0] // world
            local = full[rank * rows:(rank + 1) * rows].contiguous()
            # gloo gathers neither bf16 nor uint8: move each byte as an int32
            raw = local.view(torch.uint8).to(torch.int32)
            parts = [torch.empty_like(raw) for _ in range(world)]
            dist.all_gather(parts, raw)
            out.append((name, torch.cat(parts).to(torch.uint8).view(full.dtype)))
        yield out


def _worker(rank: int, init: str, root: str, base: str, fail_rank: int) -> None:
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=WORLD)
    node = rank // PER_NODE
    path = Path(root) / f"node{node}" / "v7-abc123"
    out = Path(root) / f"report-{rank}.json"

    def save(tensors, filename):
        if rank == fail_rank:
            raise OSError("disk full")
        save_file(tensors, filename)

    try:
        report = rn.write_hf_shards_by_node(path, _gathered_buckets(rank, WORLD), base_checkpoint=base,
                                            host=f"node{node}", save_file=save)
        out.write_text(json.dumps({"ok": report}))
    except Exception as error:  # noqa: BLE001 - the test reads it
        out.write_text(json.dumps({"error": str(error)}))
    finally:
        dist.destroy_process_group()


def _reference_write_model(path: Path, buckets, hf_checkpoint: Path) -> None:
    """Miles f61eb35d ``SnapshotPublisher.write_model`` with rank 0 as the only writer
    (snapshot_publisher.py:29-67), kept verbatim apart from the collectives."""
    weight_map, total_size, shard_index = {}, 0, 0
    for hf_named_tensors in buckets:
        shard_index += 1
        shard_name = f"model-{shard_index:05d}.safetensors"
        shard_tensors = {}
        for name, tensor in hf_named_tensors:
            shard_tensors[name] = tensor.detach().to("cpu").contiguous()
            weight_map[name] = shard_name
            total_size += shard_tensors[name].numel() * shard_tensors[name].element_size()
        save_file(shard_tensors, path / shard_name)
    for meta_file in hf_checkpoint.iterdir():
        if rn.is_hf_metadata_file(meta_file):
            shutil.copy2(meta_file, path / meta_file.name)
    index = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
    (path / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))


def _base(tmp_path: Path) -> Path:
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text(json.dumps({"num_hidden_layers": 9}))
    (base / "tokenizer.json").write_text("{}")
    (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": "model-1.safetensors"}}))
    (base / "model-1.safetensors").write_bytes(b"base weights: never copied")
    return base


def _run(tmp_path: Path, fail_rank: int = -1) -> tuple[Path, list[dict]]:
    root = tmp_path / "nodes"
    root.mkdir()
    stale = root / "node1" / "v6-old"  # an earlier export left on node 1: dropped by the writer
    stale.mkdir(parents=True)
    (stale / "model-00001.safetensors").write_bytes(b"old")
    mp.start_processes(_worker, args=(f"file://{tmp_path / 'rendezvous'}", str(root), str(_base(tmp_path)),
                                      fail_rank), nprocs=WORLD, join=True, start_method="spawn")
    return root, [json.loads((root / f"report-{r}.json").read_text()) for r in range(WORLD)]


@pytest.mark.skipif(not dist.is_gloo_available(), reason="gloo is not available")
def test_two_nodes_write_the_single_writer_release(tmp_path):
    root, reports = _run(tmp_path)
    assert all("ok" in r for r in reports), reports
    node0, node1 = root / "node0" / "v7-abc123", root / "node1" / "v7-abc123"
    assert not (root / "node1" / "v6-old").exists()
    # writers: rank 0 (node 0) and rank 2 (node 1); buckets alternate between them
    assert [r["ok"]["writer"] for r in reports] == [True, False, True, False]
    assert sorted(p.name for p in node1.glob("*.safetensors")) == [rn.shard_name(k) for k in (2, 4, 6)]
    assert sorted(p.name for p in node0.glob("*.safetensors")) == [rn.shard_name(k) for k in (1, 3, 5, 7)]
    assert reports[2]["ok"]["files"] == rn.local_files(node1)
    assert {"config.json", "tokenizer.json", rn.INDEX_FILE} <= set(reports[0]["ok"]["files"])
    assert not (node0 / "model-1.safetensors").exists()  # base weights are not metadata

    reference = tmp_path / "reference"
    reference.mkdir()
    _reference_write_model(reference, _full_buckets(), tmp_path / "base")
    merged = {**{p.name: p for p in node0.iterdir() if p.name != ".complete"},
              **{p.name: p for p in node1.iterdir()}}
    assert sorted(merged) == sorted(p.name for p in reference.iterdir())
    index = json.loads((node0 / rn.INDEX_FILE).read_text())
    want = json.loads((reference / rn.INDEX_FILE).read_text())
    assert index == want and list(index["weight_map"]) == list(want["weight_map"])
    assert (node0 / rn.INDEX_FILE).read_bytes() == (reference / rn.INDEX_FILE).read_bytes()
    every_tensor = {name for bucket in _full_buckets() for name, _ in bucket}
    assert set(index["weight_map"]) == every_tensor
    for name, filename in index["weight_map"].items():
        got, ref = load_file(str(merged[filename]))[name], load_file(str(reference / filename))[name]
        assert got.dtype == ref.dtype and got.shape == ref.shape
        assert got.view(torch.uint8).flatten().tolist() == ref.view(torch.uint8).flatten().tolist(), name
    for name in merged:  # whole files too: same tensors, same order, same bytes
        assert merged[name].read_bytes() == (reference / name).read_bytes(), name


@pytest.mark.skipif(not dist.is_gloo_available(), reason="gloo is not available")
def test_a_failed_write_on_one_node_fails_every_rank_and_clears_the_staging(tmp_path):
    root, reports = _run(tmp_path, fail_rank=2)
    assert all("error" in r for r in reports), reports
    assert all("rank 2 (node1)" in r["error"] and "disk full" in r["error"] for r in reports)
    assert not (root / "node0" / "v7-abc123").exists() and not (root / "node1" / "v7-abc123").exists()


def test_writers_are_the_first_rank_of_each_node():
    assert rn.node_writers(["a", "a", "b", "b"]) == [0, 2]
    assert rn.node_writers(["b", "a", "b", "a"]) == [0, 1]
    assert [rn.shard_owner(k, [0, 8, 16]) for k in range(1, 7)] == [0, 8, 16, 0, 8, 16]


# ---------------------------------------------------------------- upload and publish
def _object_store(root: Path) -> CheckpointStore:
    store = CheckpointStore(root)
    store.objects = DirectoryObjectStore(root)
    return store


def _staged_nodes(tmp_path: Path) -> tuple[list[rn.NodeShare], dict[str, Path]]:
    """Two nodes' staging directories of one release, as the writer leaves them."""
    dirs = {"n0": tmp_path / "n0" / "v7-x", "n1": tmp_path / "n1" / "v7-x"}
    for d in dirs.values():
        d.mkdir(parents=True)
    (dirs["n0"] / "model-00001.safetensors").write_bytes(b"a" * 100)
    (dirs["n0"] / "config.json").write_text("{}")
    (dirs["n1"] / "model-00002.safetensors").write_bytes(b"b" * 50)
    (dirs["n0"] / rn.INDEX_FILE).write_text(json.dumps({"weight_map": {
        "t1": "model-00001.safetensors", "t2": "model-00002.safetensors"}}))
    reports = [{"rank": 0, "host": "host-a", "writer": True, "node": "n0", "files": rn.local_files(dirs["n0"])},
               {"rank": 1, "host": "host-a", "writer": False, "node": "n0", "files": {}},
               {"rank": 2, "host": "host-b", "writer": True, "node": "n1", "files": rn.local_files(dirs["n1"])}]
    return rn.node_shares(reports), dirs


def _runner(objects, dirs, *, fail: str | None = None, tamper: str | None = None):
    def run(shares):
        out = []
        for share in shares:
            if share.node == fail:
                out.append(ConnectionError("store unreachable"))
                continue
            result = rn.upload_node_share(dirs[share.node], share.files, run.prefix, objects)
            if tamper in share.files:
                objects.write(f"{run.prefix}/{tamper}", b"short")
            out.append(result)
        return out
    return run


def _release(tmp_path, *, fail=None, tamper=None):
    store = _object_store(tmp_path / "store")
    releases = PolicyReleaseStore(store, keep=3)
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "model.safetensors").write_bytes(b"v6")
    releases.release_staged(6, "h6", seed, position=lambda: (0, None))
    shares, dirs = _staged_nodes(tmp_path)
    run = _runner(store.objects, dirs, fail=fail, tamper=tamper)

    def uploader(prefix):
        run.prefix = prefix
        return rn.publish_node_shares(shares, prefix, store.objects, run, log=lines.append)

    lines: list[str] = []
    driver_staged = dirs["n0"]
    try:
        record = releases.release_staged(7, "h7", driver_staged, position=lambda: (42, None), uploader=uploader)
    except rn.NodeUploadError as error:
        return releases, None, str(error), lines, dirs
    return releases, record, None, lines, dirs


def test_every_node_uploads_its_share_and_the_record_lists_all(tmp_path):
    releases, record, error, lines, dirs = _release(tmp_path)
    assert error is None and record.version == 7 and record.buffer_selected == 42
    assert record.files == {"config.json": 2, rn.INDEX_FILE: len((tmp_path / "store" / "policy-releases" /
                                                                 record.path / rn.INDEX_FILE).read_bytes()),
                            "model-00001.safetensors": 100, "model-00002.safetensors": 50}
    assert releases.latest().path == record.path
    objects = releases.store.objects
    assert objects.read(f"policy-releases/{record.path}/model-00002.safetensors") == b"b" * 50
    assert not dirs["n1"].exists() and not dirs["n0"].exists()  # each node dropped its staging
    assert any("2 node(s)" in line for line in lines)
    reader = PolicyReleaseStore(_object_store(tmp_path / "store"), cache_dir=tmp_path / "cache")
    follower = PolicyFollower(reader, lambda release, directory: None)
    assert follower.refresh().version == 7  # complete: every recorded file is in the store


def test_a_failed_node_publishes_nothing_and_names_the_node(tmp_path):
    releases, record, error, lines, dirs = _release(tmp_path, fail="n1")
    assert record is None and "node host-b: upload failed" in error and "store unreachable" in error
    assert releases.latest().version == 6  # LATEST stays on the previous release
    root = tmp_path / "store" / "policy-releases"
    assert json.loads((root / LATEST).read_text())["version"] == 6
    assert not any((d / RECORD).exists() for d in root.glob("r2-v7*"))
    assert any("host-b" in line for line in lines)


def test_a_size_mismatch_in_the_store_publishes_nothing(tmp_path):
    releases, record, error, lines, _dirs = _release(tmp_path, tamper="model-00002.safetensors")
    assert record is None and "node host-b: file model-00002.safetensors" in error and "holds 5 bytes" in error
    assert releases.latest().version == 6


def test_a_file_missing_on_its_node_is_reported_with_its_name(tmp_path):
    shares, dirs = _staged_nodes(tmp_path)
    (dirs["n1"] / "model-00002.safetensors").unlink()
    objects = DirectoryObjectStore(tmp_path / "objects")
    result = rn.upload_node_share(dirs["n1"], shares[1].files, "policy-releases/r1-v1", objects, remove=False)
    assert result["sizes"] == {} and "not on this node's disk" in result["errors"]["model-00002.safetensors"]


def test_an_index_naming_a_file_nobody_uploaded_is_refused(tmp_path):
    shares, dirs = _staged_nodes(tmp_path)
    shares = [shares[0]]  # node 1's share went missing from the reports
    objects = DirectoryObjectStore(tmp_path / "objects")
    run = _runner(objects, dirs)
    run.prefix = "policy-releases/r1-v7"
    with pytest.raises(rn.NodeUploadError, match="names 1 file"):
        rn.publish_node_shares(shares, run.prefix, objects, run, log=lambda line: None)


def test_a_by_node_upload_of_a_delta_chain_needs_the_nodes_entries(tmp_path):
    """A release of a delta chain asks the nodes to encode (``encode``) and needs every
    file's entry back (``tests/test_release_node_delta.py``); a LoRA release never goes by node."""
    releases = PolicyReleaseStore(_object_store(tmp_path / "store"))
    staged = tmp_path / "s"
    staged.mkdir()
    asked = []

    def uploader(prefix, encode=None):
        asked.append(encode)
        return {}

    with pytest.raises(PolicyReleaseError, match="without its file entries"):
        releases.release_staged(1, "h", staged, position=lambda: (0, None), digest_full=True, uploader=uploader)
    assert asked[0]["base"] is None and asked[0]["fmt"] in (1, 2)
    with pytest.raises(ValueError, match="full-weight release"):
        releases.release_staged(1, "h", staged, position=lambda: (0, None), weights="lora",
                                uploader=lambda prefix: {})
