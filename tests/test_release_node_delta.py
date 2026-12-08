"""Delta releases encoded on each node (``release_nodes`` with ``encode``).

A trainer on several nodes with a delta chain (``--rl-release-delta-full-every``): each
node encodes its own files against its baseline copy of the delta's base release
(``release_baseline``) and uploads the deltas; a file without a good copy goes whole.
The driver puts every node's file entries into the record, and a sampler rebuilds the
release with the unchanged ``DeltaMirror``.

* the node's encoding (``upload_node_share(encode=...)``): every file a delta; a file
  missing from the baseline; a baseline copy whose sha256 is not the base release's;
  no baseline of the base release, or no sha256 to check it against; a delta above
  half its file; a full release; a staging directory two nodes share;
* the driver: the record of two nodes' entries rebuilds with ``DeltaMirror``, a file
  above half goes whole on its own, a missing entry fails the release;
* the switches: delta no longer stops the per-node upload, ``--rl-release-no-node-delta``
  and ``YETO_RL_RELEASE_EXPORT=miles`` go back to one writer;
* end to end on CPU: 2 nodes x 2 gloo ranks write v1 (full), v2 (deltas, one file
  whole), v3 (after node 1 lost its baseline), v4 (full, every 3rd) and v5 through the
  ``sampler_island`` wiring; a sampler loads each one, and every release it rebuilds
  (from its mirror, and from the store's full release) is byte for byte the release one
  writer writes."""

from __future__ import annotations

import hashlib
import json
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from test_release_nodes import _reference_write_model
from yeto.rl.adapters.miles import buffer_rollout as br
from yeto.rl.adapters.miles import sampler_island as si
from yeto.rl.engine import release_baseline as rb
from yeto.rl.engine import release_delta as rd
from yeto.rl.engine import release_nodes as rn
from yeto.rl.engine import sample_roles
from yeto.rl.engine.object_store import DirectoryObjectStore
from yeto.rl.engine.policy_release import (
    DeltaChain,
    NodeUpload,
    PolicyFollower,
    PolicyReleaseStore,
    node_encoding,
)
from yeto.rl.engine.resume import STORE_IMPL_ENV, CheckpointStore, register_store_impl

IMPL = "test-release-node-delta-objects"


def _object_store(path, *, environ=None, **_):
    store = CheckpointStore(path)
    store.objects = DirectoryObjectStore(path)
    return store


register_store_impl(IMPL, _object_store)


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _words(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 1 << 16, size=n, dtype=np.uint16)


def _changed(words: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    out = words.copy()
    index = np.random.default_rng(seed).choice(words.size, size=int(words.size * fraction), replace=False)
    out[index] ^= 1
    return out


def _write(path: Path, words: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(words.astype("<u2").tobytes())
    return path


@pytest.fixture(autouse=True)
def _small_deltas(monkeypatch):
    monkeypatch.setattr(rd, "MIN_DELTA_BYTES", 1024)


# ---------------------------------------------------------------- one node's encoding
BASE = rb.BaselineStamp(3, "r3-v3")
FILES = ("model-00001.safetensors", "model-00003.safetensors")


def _node(tmp_path: Path, *, heavy: bool = False) -> tuple[Path, dict[str, int], dict]:
    """A node's staging root: ``current/`` holds its files of r3-v3 (promoted), and the
    export ``v4-x`` the next release (1 % of the words changed; ``heavy``: file 3 rewritten)."""
    root = tmp_path / "node"
    pending = root / "v3-a"
    old = {name: _words(20_000, seed) for seed, name in enumerate(FILES)}
    for name, words in old.items():
        _write(pending / name, words)
    (pending / "config.json").write_text("{}")
    rb.promote(pending, BASE)
    staged = root / "v4-x"
    for seed, (name, words) in enumerate(old.items()):
        new = _words(20_000, 99) if heavy and name == FILES[1] else _changed(words, 0.01, 10 + seed)
        _write(staged / name, new)
    (staged / "config.json").write_text('{"v": 4}')
    encode = {"base": BASE.to_json(), "fmt": 1,
              "base_sha256": {name: _sha(root / rb.CURRENT / name) for name in (*FILES, "config.json")}}
    return staged, rn.local_files(staged), encode


def _upload(tmp_path, staged, files, encode, **kw):
    objects = DirectoryObjectStore(tmp_path / "objects")
    return rn.upload_node_share(staged, files, "policy-releases/r4-v4", objects, encode=encode, **kw), objects


def test_every_weight_file_of_the_node_goes_as_its_delta(tmp_path):
    staged, files, encode = _node(tmp_path)
    targets = {name: (staged / name).read_bytes() for name in files}
    result, objects = _upload(tmp_path, staged, files, encode, remove=False)
    assert not result["errors"] and result["encode_s"] >= 0 and result["upload_s"] >= 0
    entries = {name: rd.FileEntry.from_dict(value) for name, value in result["entries"].items()}
    assert {name: e.mode for name, e in entries.items()} == {**dict.fromkeys(FILES, rd.DELTA),
                                                            "config.json": rd.FULL_COPY}
    for name in FILES:
        assert entries[name].sha256 == hashlib.sha256(targets[name]).hexdigest()
        assert entries[name].changed_words == 200 and entries[name].size == 40_000
        delta = objects.read(f"policy-releases/r4-v4/{name}{rd.DELTA_SUFFIX}")
        assert len(delta) == result["sizes"][name + rd.DELTA_SUFFIX] < 0.1 * 40_000
        assert objects.read(f"policy-releases/r4-v4/{name}") is None  # the delta stands for it
    assert result["reasons"] == {rd.WHOLE_KIND: 1}  # config.json: not a weight file
    assert objects.read("policy-releases/r4-v4/config.json") == b'{"v": 4}'
    # the export stays the pending copy (marked); the encoded deltas are gone
    assert rb.read_stamp(staged, rb.PENDING_STAMP_FILE) == rb.BaselineStamp(4, "r4-v4")
    assert sorted(p.name for p in staged.parent.iterdir()) == [rb.CURRENT, staged.name]
    rebuilt = tmp_path / "rebuilt"
    for name in FILES:
        (tmp_path / "d.ydelta").write_bytes(objects.read(f"policy-releases/r4-v4/{name}{rd.DELTA_SUFFIX}"))
        assert rd.apply_file(staged.parent / rb.CURRENT / name, tmp_path / "d.ydelta", rebuilt) == entries[name].sha256
        assert rebuilt.read_bytes() == targets[name]


def test_a_file_the_baseline_does_not_hold_goes_whole(tmp_path):
    staged, files, encode = _node(tmp_path)
    (staged.parent / rb.CURRENT / FILES[1]).unlink()
    result, objects = _upload(tmp_path, staged, files, encode)
    modes = {name: value["mode"] for name, value in result["entries"].items()}
    assert modes[FILES[0]] == rd.DELTA and modes[FILES[1]] == rd.FULL_COPY
    assert result["reasons"] == {rd.NO_BASE: 1, rd.WHOLE_KIND: 1}
    assert result["entries"][FILES[1]]["sha256"] == hashlib.sha256(
        objects.read(f"policy-releases/r4-v4/{FILES[1]}")).hexdigest()
    assert "changed_words" not in result["entries"][FILES[1]]
    assert not staged.exists()  # remove=True: the node drops its export after the upload


def test_a_baseline_copy_with_another_sha256_goes_whole(tmp_path):
    staged, files, encode = _node(tmp_path)
    copy = staged.parent / rb.CURRENT / FILES[1]
    raw = bytearray(copy.read_bytes())
    raw[123] ^= 0xFF  # the local copy is not the base release's file any more
    copy.write_bytes(bytes(raw))
    target = (staged / FILES[1]).read_bytes()
    result, objects = _upload(tmp_path, staged, files, encode)
    entries = result["entries"]
    assert entries[FILES[0]]["mode"] == rd.DELTA
    assert entries[FILES[1]] == {"mode": rd.FULL_COPY, "size": len(target),
                                 "sha256": hashlib.sha256(target).hexdigest()}
    assert result["reasons"][rd.BASE_DIGEST] == 1
    assert objects.read(f"policy-releases/r4-v4/{FILES[1]}") == target
    assert objects.read(f"policy-releases/r4-v4/{FILES[1]}{rd.DELTA_SUFFIX}") is None


def test_a_node_without_a_baseline_of_the_base_release_sends_everything_whole(tmp_path):
    staged, files, encode = _node(tmp_path)
    result, _objects = _upload(tmp_path, staged, files, {**encode, "base": {"seq": 2, "path": "r2-v2"}})
    assert {value["mode"] for value in result["entries"].values()} == {rd.FULL_COPY}
    assert result["reasons"] == {rn.NO_BASELINE: 3}


def test_a_delta_above_half_its_file_goes_whole_and_only_that_file(tmp_path):
    staged, files, encode = _node(tmp_path, heavy=True)
    result, _objects = _upload(tmp_path, staged, files, encode)
    modes = {name: value["mode"] for name, value in result["entries"].items()}
    assert modes == {FILES[0]: rd.DELTA, FILES[1]: rd.FULL_COPY, "config.json": rd.FULL_COPY}
    assert result["reasons"][rd.OVER_RATIO] == 1


def test_a_base_release_without_digests_counts_as_no_baseline(tmp_path):
    staged, files, encode = _node(tmp_path)
    result, objects = _upload(tmp_path, staged, files, {**encode, "base_sha256": None})
    assert {value["mode"] for value in result["entries"].values()} == {rd.FULL_COPY}
    assert result["reasons"] == {rn.NO_BASELINE: 3}
    assert all(objects.read(f"policy-releases/r4-v4/{name}{rd.DELTA_SUFFIX}") is None for name in files)


def test_a_full_release_of_the_chain_sends_every_file_whole_with_its_digest(tmp_path):
    staged, files, encode = _node(tmp_path)
    digests = {name: _sha(staged / name) for name in files}
    result, _objects = _upload(tmp_path, staged, files, {"base": None, "base_sha256": None, "fmt": 1})
    assert result["entries"] == {name: {"mode": rd.FULL_COPY, "size": files[name], "sha256": digests[name]}
                                 for name in files}
    assert result["reasons"] == {} and set(result["sizes"]) == set(files)


def test_an_interrupted_upload_s_deltas_go_with_the_next_export(tmp_path, monkeypatch):
    root = tmp_path / "node"
    monkeypatch.setattr(rn.socket, "gethostname", lambda: "node-a.example")
    scratch = rn._delta_scratch(root / "v4-x")  # noqa: SLF001
    assert scratch.name.startswith(".v4-x.node-a_example-") and rn._DELTA_NAME.fullmatch(scratch.name)  # noqa: SLF001
    for stale in (scratch, root / ".v4-x.node-b-7.delta"):  # this node's and another's (shared staging)
        stale.mkdir(parents=True)
        (stale / "model-00001.safetensors.ydelta").write_bytes(b"stale")
    (root / "keep.txt").write_text("not a staging directory")
    rn._prepare(root / "v5-y")  # noqa: SLF001 - what a writer does first on its node
    assert sorted(p.name for p in root.iterdir()) == ["keep.txt", "v5-y"]


@pytest.mark.parametrize("remove", [False, True])
def test_a_staging_directory_two_nodes_share_publishes_while_one_encodes(tmp_path, monkeypatch, remove):
    # YETO_RL_RELEASE_STAGING on a shared file system: both writers report every file,
    # the first node's share holds them all, the second's is empty; the second must
    # neither touch the first's delta directory nor remove the export it still reads
    staged, files, encode = _node(tmp_path)
    targets = {name: _sha(staged / name) for name in files}
    shares = rn.node_shares([{"rank": rank, "host": f"h{rank}", "writer": True, "node": f"n{rank}", "files": files}
                             for rank in (0, 2)])
    assert shares[0].files == files and shares[1].files == {}
    started, go = threading.Event(), threading.Event()
    real = rd.encode_file

    def slow(*args, **kwargs):  # node 0 stops in the middle of its encoding
        out = real(*args, **kwargs)
        started.set()
        go.wait(10)
        return out

    monkeypatch.setattr(rd, "encode_file", slow)
    objects = DirectoryObjectStore(tmp_path / "objects")
    prefix = "policy-releases/r4-v4"

    def run(ordered):
        out: list = [None, None]

        def first():
            try:
                out[0] = rn.upload_node_share(staged, ordered[0].files, prefix, objects, remove=remove, encode=encode)
            except BaseException as error:  # noqa: BLE001 - the release check reports it
                out[0] = error

        thread = threading.Thread(target=first)
        thread.start()
        assert started.wait(10)
        out[1] = rn.upload_node_share(staged, ordered[1].files, prefix, objects, remove=remove, encode=encode)
        go.set()
        thread.join(30)
        return out

    upload = rn.publish_node_shares(shares, prefix, objects, run, log=lambda line: None, encoded=True)
    assert {name: entry.mode for name, entry in upload.entries.items()} == {
        **dict.fromkeys(FILES, rd.DELTA), "config.json": rd.FULL_COPY}
    assert {name: entry.sha256 for name, entry in upload.entries.items()} == targets
    assert upload.nodes["h2"] == {"files": 0, "upload_s": upload.nodes["h2"]["upload_s"], "bytes": 0,
                                  "delta": 0, "full": 0, "reasons": {}, "encode_s": None}
    assert staged.exists() is not remove  # kept as the pending copy, or dropped by node 0 alone
    assert not any(rn._DELTA_NAME.fullmatch(p.name) for p in staged.parent.iterdir())  # noqa: SLF001


# ---------------------------------------------------------------- the driver's record
class _TwoNodes:
    """Two nodes' staging roots: node 0 holds model file 1, the index and the metadata,
    node 1 model file 2; ``run`` is ``ray_upload_shares`` on them (in this process)."""

    def __init__(self, tmp_path: Path) -> None:
        self.roots = {"n0": tmp_path / "n0", "n1": tmp_path / "n1"}
        self.store = _object_store(tmp_path / "store")

    def export(self, version: int, words: dict[str, np.ndarray]) -> tuple[list[rn.NodeShare], Path]:
        name = f"v{version}-x"
        dirs = {node: root / name for node, root in self.roots.items()}
        for directory in dirs.values():
            rn._prepare(directory)  # noqa: SLF001 - what each writer does first
        _write(dirs["n0"] / "model-00001.safetensors", words["model-00001.safetensors"])
        _write(dirs["n1"] / "model-00002.safetensors", words["model-00002.safetensors"])
        (dirs["n0"] / "config.json").write_text(json.dumps({"version": version}))
        (dirs["n0"] / rn.INDEX_FILE).write_text(json.dumps({"weight_map": {
            "a": "model-00001.safetensors", "b": "model-00002.safetensors"}}))
        reports = [{"rank": 0, "host": "h0", "writer": True, "node": "n0", "files": rn.local_files(dirs["n0"])},
                   {"rank": 1, "host": "h1", "writer": True, "node": "n1", "files": rn.local_files(dirs["n1"])}]
        return rn.node_shares(reports), dirs["n0"]

    def run(self, shares, staged, prefix, store_path, remove=True, measure=None, encode=None):
        return [rn.upload_node_share(self.roots[s.node] / Path(staged).name, s.files, prefix,
                                     _object_store(store_path).objects, remove=remove, measure=measure, encode=encode)
                for s in shares]

    def release(self, releases, chain, version, words):
        shares, staged = self.export(version, words)
        upload = si.node_share_uploader(shares, staged, self.store, str(self.store.root), run_on_node=self.run,
                                        remove=False)
        record = releases.release_staged(version, f"h{version}", staged, position=lambda: (0, None),
                                         delta_base=chain.base(), digest_full=True, uploader=upload)
        for root in self.roots.values():
            rb.settle(root / staged.name, rb.BaselineStamp.of(record), keep=True)
        chain.advance(record, self.roots["n0"] / rb.CURRENT)
        return record


def _versions(heavy_at: int | None = None) -> list[dict[str, np.ndarray]]:
    words = [{"model-00001.safetensors": _words(30_000, 1), "model-00002.safetensors": _words(30_000, 2)}]
    for v in (1, 2, 3):
        words.append({name: (_words(30_000, 50 + v) if v == heavy_at and name.endswith("2.safetensors")
                             else _changed(w, 0.02, 10 * v + i)) for i, (name, w) in enumerate(words[-1].items())})
    return words


def test_two_nodes_entries_make_a_record_the_mirror_rebuilds(tmp_path):
    nodes, words = _TwoNodes(tmp_path), _versions()
    releases, chain = PolicyReleaseStore(nodes.store, keep=4), DeltaChain(full_every=8)
    first = nodes.release(releases, chain, 1, words[0])
    assert first.delta is None and set(first.files) == {"model-00001.safetensors", "model-00002.safetensors",
                                                        "config.json", rn.INDEX_FILE}
    assert first.file_sha256["model-00002.safetensors"] == hashlib.sha256(
        words[0]["model-00002.safetensors"].astype("<u2").tobytes()).hexdigest()  # node 1's digest
    second = nodes.release(releases, chain, 2, words[1])
    assert second.delta["base_path"] == first.path and second.file_sha256 is None
    modes = {name: entry["mode"] for name, entry in second.delta["files"].items()}
    assert modes == {"model-00001.safetensors": "delta", "model-00002.safetensors": "delta",
                     "config.json": "full", rn.INDEX_FILE: "full"}
    assert set(second.files) == {"model-00001.safetensors.ydelta", "model-00002.safetensors.ydelta",
                                 "config.json", rn.INDEX_FILE}
    assert second.delta["ratio"] < 0.2
    assert second.delta["files"]["model-00002.safetensors"]["changed_words"] == 600
    assert releases.last_node_upload["h1"]["delta"] == 1 and releases.last_node_upload["h0"]["full"] == 2
    assert "node_encode_s" in releases.last_timings
    sampler = PolicyReleaseStore(_object_store(tmp_path / "store"), cache_dir=tmp_path / "cache",
                                 mirror=rd.DeltaMirror(tmp_path / "mirror"))
    rebuilt = sampler.resolve(sampler.latest())  # the unchanged sampler side
    assert rebuilt.parent == tmp_path / "mirror"
    for name, expected in words[1].items():
        assert (rebuilt / name).read_bytes() == expected.astype("<u2").tobytes()
        assert _sha(rebuilt / name) == second.delta["files"][name]["sha256"]
    assert json.loads((rebuilt / "config.json").read_text()) == {"version": 2}
    assert (rebuilt / rn.INDEX_FILE).read_bytes() == (nodes.roots["n0"] / rb.CURRENT / rn.INDEX_FILE).read_bytes()


def test_a_file_above_half_goes_whole_on_its_own(tmp_path):
    nodes, words = _TwoNodes(tmp_path), _versions(heavy_at=2)
    releases, chain = PolicyReleaseStore(nodes.store, keep=4), DeltaChain(full_every=8)
    nodes.release(releases, chain, 1, words[0])
    nodes.release(releases, chain, 2, words[1])
    third = nodes.release(releases, chain, 3, words[2])  # file 2 rewritten
    modes = {name: entry["mode"] for name, entry in third.delta["files"].items()}
    assert modes["model-00001.safetensors"] == "delta" and modes["model-00002.safetensors"] == "full"
    assert releases.last_node_upload["h1"]["reasons"] == {rd.OVER_RATIO: 1}
    fourth = nodes.release(releases, chain, 4, words[3])  # the next one deltas against the whole file
    assert {e["mode"] for n, e in fourth.delta["files"].items() if n.endswith(".safetensors")} == {"delta"}
    sampler = PolicyReleaseStore(_object_store(tmp_path / "store"), cache_dir=tmp_path / "cache",
                                 mirror=rd.DeltaMirror(tmp_path / "mirror"))
    rebuilt = sampler.resolve(sampler.latest(), from_store=True)  # v4 <- v3 (file 2 whole) <- v2 <- v1
    for name, expected in words[3].items():
        assert (rebuilt / name).read_bytes() == expected.astype("<u2").tobytes()


def test_a_node_that_reports_no_entry_fails_the_release(tmp_path):
    nodes, words = _TwoNodes(tmp_path), _versions()
    releases, chain = PolicyReleaseStore(nodes.store, keep=4), DeltaChain(full_every=8)
    nodes.release(releases, chain, 1, words[0])
    shares, staged = nodes.export(2, words[1])

    def lossy(items, staged_dir, prefix, store_path, remove=True, measure=None, encode=None):
        out = nodes.run(items, staged_dir, prefix, store_path, remove=remove, measure=measure, encode=encode)
        out[1]["entries"].pop("model-00002.safetensors")
        return out

    upload = si.node_share_uploader(shares, staged, nodes.store, str(nodes.store.root), run_on_node=lossy)
    with pytest.raises(rn.NodeUploadError, match="node h1: file model-00002.safetensors: no entry"):
        releases.release_staged(2, "h2", staged, position=lambda: (0, None), delta_base=chain.base(),
                                digest_full=True, uploader=upload)
    assert releases.latest().version == 1


def test_a_plain_by_node_upload_is_unchanged_and_a_lora_one_is_refused(tmp_path):
    nodes, words = _TwoNodes(tmp_path), _versions()
    releases = PolicyReleaseStore(nodes.store)
    shares, staged = nodes.export(1, words[0])
    calls = []

    def run(items, staged_dir, prefix, store_path, remove=True, **extra):
        calls.append(extra)
        return nodes.run(items, staged_dir, prefix, store_path, remove=remove)

    upload = si.node_share_uploader(shares, staged, nodes.store, str(nodes.store.root), run_on_node=run)
    record = releases.release_staged(1, "h1", staged, position=lambda: (0, None), uploader=upload)
    assert calls == [{"measure": None}] and record.delta is None and record.file_sha256 is None
    assert releases.last_node_upload["h1"] == {"files": 1, "upload_s": pytest.approx(0, abs=60),
                                               "bytes": 60_000}
    with pytest.raises(ValueError, match="full-weight release"):
        releases.release_staged(2, "h2", staged, position=lambda: (0, None), weights="lora",
                                uploader=lambda prefix: {})


def test_the_node_encoding_names_the_base_and_its_digests(tmp_path):
    nodes, words = _TwoNodes(tmp_path), _versions()
    releases, chain = PolicyReleaseStore(nodes.store, keep=4), DeltaChain(full_every=8)
    first = nodes.release(releases, chain, 1, words[0])
    assert node_encoding(None, fmt=2) == {"base": None, "base_sha256": None, "fmt": 2}
    encode = node_encoding(chain.base(), fmt=1)
    assert encode == {"base": {"seq": first.seq, "path": first.path}, "base_sha256": first.file_sha256, "fmt": 1}
    second = nodes.release(releases, chain, 2, words[1])
    assert node_encoding(chain.base(), fmt=1)["base_sha256"] == {
        name: entry["sha256"] for name, entry in second.delta["files"].items()}
    assert isinstance(NodeUpload(files={}), NodeUpload)


# ---------------------------------------------------------------- the switches
def _args(tmp_path, *, delta=0, node_delta=True, mode="raw"):
    return SimpleNamespace(actor_num_nodes=2, megatron_to_hf_mode=mode, lora_rank=0, yeto_rl_sample_lane=None,
                           yeto_rl_sample_buffer=sample_roles.SampleBufferConfig(
                               role="trainer", store=str(tmp_path / "store"), release_delta_full_every=delta,
                               release_node_delta=node_delta))


def test_delta_no_longer_stops_the_per_node_upload_and_the_switch_does(tmp_path):
    objects = _object_store(tmp_path / "s")
    two = _args(tmp_path)
    assert si.release_by_node_blocker(two, {}, objects, delta_every=2) is None
    assert si.release_by_node_blocker(two, {}, objects, delta_every=2, node_delta=False) == \
        sample_roles.NO_NODE_DELTA_REASON
    assert si.release_by_node_blocker(two, {}, objects, delta_every=0, node_delta=False) is None
    assert "miles" in si.release_by_node_blocker(two, {si.STAGED_EXPORT_ENV: "miles"}, objects, delta_every=2)


@pytest.mark.parametrize("case", ["by_node", "switch", "miles"])
def test_a_multi_node_delta_trainer_picks_its_writers(tmp_path, case):
    events, exported = [], []
    env = {si.STAGING_ENV: str(tmp_path / "staging"), STORE_IMPL_ENV: IMPL,
           **({si.STAGED_EXPORT_ENV: "miles"} if case == "miles" else {})}
    driver = SimpleNamespace(publisher=SimpleNamespace(publish=lambda s: None),
                             emit=lambda event, **fields: events.append((event, fields)),
                             rollout=SimpleNamespace(_in_executor=lambda fn, *a: fn(None, *a)))
    wired = si.wire_policy_releases(
        driver, miles_args=_args(tmp_path, delta=2, node_delta=case != "switch"),
        runner=SimpleNamespace(run=lambda value: value),
        actor_model=SimpleNamespace(export_hf=lambda rollout_id, path: exported.append(rollout_id),
                                    run_plugin=lambda *a: []), environ=env)
    br._ACTIVE.pop(br.TRAINER, None)
    (writers,) = [f for e, f in events if e == "rl_policy_release_writers"]
    assert wired.delta is not None and wired.delta.full_every == 2
    if case == "by_node":
        assert writers == {"nodes": 2, "by_node": True, "reason": None} and wired.uploader is not None
        return
    assert writers["by_node"] is False and wired.uploader is None
    assert writers["reason"] == (sample_roles.NO_NODE_DELTA_REASON if case == "switch"
                                 else f"{si.STAGED_EXPORT_ENV}=miles")
    wired.export(3, tmp_path / "x")
    assert exported == [3]  # rank 0 writes the whole release


def test_the_switch_reaches_the_trainer_config_and_command():
    from yeto import cli
    from yeto.rl.adapters.miles import island_entry

    args = SimpleNamespace(rl_sample_role="trainer", rl_single_island_no_sync=True, tuning="full",
                           rl_checkpoint_store="/store", rl_max_policy_age=2, rl_release_delta_full_every=2,
                           rl_release_no_node_delta=True)
    sample_roles.check_launch(args)
    assert " --rl-release-no-node-delta" in sample_roles.island_flags(args)
    resolved = sample_roles.resolve(SimpleNamespace(**{**vars(args), "rl_resume_store": "/s"}), groups_per_round=4)
    assert resolved.release_node_delta is False
    assert sample_roles.resolve(SimpleNamespace(**{**vars(args), "rl_resume_store": "/s",
                                                   "rl_release_no_node_delta": False}),
                                groups_per_round=4).release_node_delta is True
    with pytest.raises(ValueError, match="--rl-release-no-node-delta needs --rl-sample-role trainer"):
        sample_roles.check_launch(SimpleNamespace(**{**vars(args), "rl_sample_role": None,
                                                     "rl_release_delta_full_every": 0}))
    launch = cli.build_parser()._subparsers._group_actions[0].choices["launch"]  # noqa: SLF001
    for parser in (launch, island_entry.build_parser()):
        action = next(a for a in parser._actions if "--rl-release-no-node-delta" in a.option_strings)  # noqa: SLF001
        assert action.help.isascii() and "--rl-release-delta-full-every" in action.help
        assert "YETO_RL_RELEASE_EXPORT" in action.help and action.default is False
    ratio = next(a for a in launch._actions if "--rl-release-delta-ratio" in a.option_strings)  # noqa: SLF001
    assert ratio.help.isascii() and "measured 2026-12 on K3.1 releases, 1-2 steps apart" in ratio.help


# ---------------------------------------------------------------- end to end: 2 nodes x 2 gloo ranks
WORLD, PER_NODE = 4, 2
EXPERTS, ROWS, COLS, BUCKETS = 2, 32, 256, 5
REWRITTEN = (2, 2)  # (version, bucket index): every tensor of that bucket is new in that version


def _arrays(version: int) -> list[list[list]]:
    """The HF buckets of release ``version`` as numpy arrays: MXFP4 experts (packed codes,
    E8M0 scales) and an fp32 norm per bucket; every version flips a few codes of every
    expert, and version 2 rewrites bucket 3 whole."""
    rng = np.random.default_rng(11)
    buckets = []
    for b in range(BUCKETS):
        bucket = []
        for e in range(EXPERTS):
            name = f"model.layers.{b + 1}.mlp.experts.{e}.down_proj"
            bucket.append([f"{name}.weight_packed", rng.integers(0, 256, (ROWS, COLS // 2), dtype=np.uint8)])
            bucket.append([f"{name}.weight_scale", rng.integers(118, 126, (ROWS, COLS // 32), dtype=np.uint8)])
        bucket.append([f"model.layers.{b + 1}.post_attention_layernorm.weight",
                       rng.standard_normal(64).astype(np.float32)])
        buckets.append(bucket)
    for v in range(2, version + 1):
        step = np.random.default_rng(100 + v)
        for b, bucket in enumerate(buckets):
            for item in bucket:
                if (v, b) == REWRITTEN:
                    item[1] = (step.integers(0, 256, item[1].shape, dtype=np.uint8) if item[1].dtype == np.uint8
                               else step.standard_normal(item[1].shape).astype(item[1].dtype))
                elif item[0].endswith(".weight_packed"):
                    flat = item[1].copy().reshape(-1)
                    flat[step.choice(flat.size, 24, replace=False)] ^= 0x11
                    item[1] = flat.reshape(item[1].shape)
    return buckets


def _buckets(version: int) -> list[list[tuple[str, torch.Tensor]]]:
    return [[(name, torch.from_numpy(array.copy())) for name, array in bucket] for bucket in _arrays(version)]


def _gathered(rank: int, version: int):
    """Each bucket after an all_gather of every tensor's row slices (as Miles' iterator
    gathers TP/EP before it yields)."""
    for bucket in _buckets(version):
        out = []
        for name, full in bucket:
            rows = full.shape[0] // WORLD
            local = full[rank * rows:(rank + 1) * rows].contiguous()
            raw = local.view(torch.uint8).to(torch.int32)  # gloo gathers no uint8
            parts = [torch.empty_like(raw) for _ in range(WORLD)]
            dist.all_gather(parts, raw)
            out.append((name, torch.cat(parts).to(torch.uint8).view(full.dtype)))
        yield out


def _writer(rank: int, init: str, paths: list[str], version: int, baseline: dict | None, base: str,
            out: str) -> None:
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=WORLD)
    node = rank // PER_NODE
    try:
        report = rn.write_hf_shards_by_node(paths[node], _gathered(rank, version), base_checkpoint=base,
                                            host=f"host{node}", baseline=baseline)
        result = {"ok": {**report, "node": f"n{node}"}}
    except Exception as error:  # noqa: BLE001 - the test reads it
        result = {"error": repr(error)}
    finally:
        dist.destroy_process_group()
    (Path(out) / f"report-{rank}.json").write_text(json.dumps(result))


class _GlooNodes:
    """The release plugin on 2 nodes x 2 gloo ranks: node 0 writes into the driver's
    staging directory, node 1 into the same name under its own root. The Ray tasks of
    the upload and the settlement run here, each on its node's directory."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp = tmp_path
        self.remote = tmp_path / "node1-disk"
        self.base = tmp_path / "base"
        self.base.mkdir()
        (self.base / "config.json").write_text(json.dumps({"num_hidden_layers": BUCKETS}))
        (self.base / "tokenizer.json").write_text("{}")
        self.calls = 0
        self.encodes: list[dict | None] = []

    def node_dir(self, node: str, staged) -> Path:
        return Path(staged) if node == "n0" else self.remote / Path(staged).name

    def run_plugin(self, fn_path, kwargs):
        assert kwargs["by_node"] is True
        self.calls += 1
        path = Path(kwargs["path"])
        out = self.tmp / f"reports-{self.calls}"
        out.mkdir()
        mp.start_processes(_writer, args=(f"file://{self.tmp / f'rendezvous-{self.calls}'}",
                                          [str(path), str(self.node_dir('n1', path))], kwargs["rollout_id"],
                                          kwargs.get("baseline"), str(self.base), str(out)),
                           nprocs=WORLD, join=True, start_method="spawn")
        rows = [json.loads((out / f"report-{r}.json").read_text()) for r in range(WORLD)]
        assert all("ok" in row for row in rows), rows
        return [row["ok"] for row in rows]

    def ray_upload(self, shares, staged, prefix, store_path, remove=True, measure=None, encode=None):
        self.encodes.append(encode)
        objects = _object_store(store_path).objects
        return [rn.upload_node_share(self.node_dir(share.node, staged), share.files, prefix, objects,
                                     remove=remove, measure=measure, encode=encode) for share in shares]

    def ray_settle(self, shares, staged, stamp, keep, wait_s=0.0):
        return [rb.settle_measured(self.node_dir(share.node, staged), None if stamp is None else stamp.to_json(),
                                   keep=keep, wait_s=wait_s)
                for share in shares]


class _State:
    def __init__(self, version: int) -> None:
        self.policy_version = version

    def policy_tensor_hash(self) -> str:
        return f"h{self.policy_version}"


def _reference(tmp_path: Path, version: int, base: Path) -> Path:
    """The release one writer writes (Miles' ``SnapshotPublisher.write_model``)."""
    out = tmp_path / f"reference-v{version}"
    out.mkdir()
    _reference_write_model(out, _buckets(version), base)
    return out


def _same_files(directory: Path, reference: Path) -> None:
    names = sorted(p.name for p in reference.iterdir())
    assert sorted(p.name for p in directory.iterdir() if not p.name.startswith(".") and p.name != "RELEASE.json") \
        == names
    for name in names:
        assert (directory / name).read_bytes() == (reference / name).read_bytes(), name


@pytest.mark.skipif(not dist.is_gloo_available(), reason="gloo is not available")
def test_two_gloo_nodes_release_deltas_the_sampler_rebuilds_byte_for_byte(tmp_path, monkeypatch):
    nodes, events = _GlooNodes(tmp_path), []
    monkeypatch.setattr(si, "ray_upload_shares", nodes.ray_upload)
    monkeypatch.setattr(si, "ray_settle_shares", nodes.ray_settle)
    args = SimpleNamespace(actor_num_nodes=2, megatron_to_hf_mode="raw", lora_rank=0, yeto_rl_sample_lane=None,
                           yeto_rl_sample_buffer=sample_roles.SampleBufferConfig(
                               role="trainer", store=str(tmp_path / "store"), release_delta_full_every=3))
    driver = SimpleNamespace(publisher=SimpleNamespace(publish=lambda s: None),
                             emit=lambda event, **fields: events.append((event, fields)),
                             rollout=SimpleNamespace(_in_executor=lambda fn, *a: fn(None, *a)))
    staging = tmp_path / "staging"
    publisher = si.wire_policy_releases(driver, miles_args=args,
                                        actor_model=SimpleNamespace(run_plugin=nodes.run_plugin),
                                        runner=SimpleNamespace(run=lambda value: value),
                                        environ={si.STAGING_ENV: str(staging), STORE_IMPL_ENV: IMPL})
    br._ACTIVE.pop(br.TRAINER, None)
    assert ("rl_policy_release_writers", {"nodes": 2, "by_node": True, "reason": None}) in events

    reader = PolicyReleaseStore(_object_store(tmp_path / "store"), cache_dir=tmp_path / "cache",
                                mirror=rd.DeltaMirror(tmp_path / "mirror", keep=2))
    loaded: list[int] = []

    def load(release, directory):  # the sampler's engines load what the mirror rebuilt
        _same_files(Path(directory), _reference(tmp_path / "loaded", release.version, nodes.base))
        loaded.append(release.version)

    (tmp_path / "loaded").mkdir()
    follower = PolicyFollower(reader, load)
    node1_files = [rn.shard_name(k) for k in (2, 4)]  # buckets alternate: node 1 writes 2 and 4
    records = {}
    for version in (1, 2, 3, 4, 5):
        if version == 3:  # node 1 restarts with an empty disk: its baseline of v2 is gone
            rb.drop_current(nodes.remote)
        publisher.publish(_State(version))
        publisher.drain_releases()
        record = records[version] = reader.latest()
        assert record.version == version
        assert follower.refresh() is not None and loaded[-1] == version
        # the store's full release, not the mirror's copy, rebuilds the same bytes
        _same_files(reader.resolve(record, from_store=True), _reference(tmp_path, version, nodes.base))
        for root in (staging, nodes.remote):  # each node's baseline is now this release
            assert rb.current(root)[1] == rb.BaselineStamp.of(record)
        assert not any(p.name.endswith(".delta") for root in (staging, nodes.remote) for p in root.iterdir())

    released = {f["policy_version"]: f for e, f in events if e == "rl_policy_released"}
    modes = {v: {name: entry["mode"] for name, entry in records[v].delta["files"].items()}
             for v in (2, 3, 5)}
    weights = [rn.shard_name(k) for k in range(1, BUCKETS + 1)]
    # v1 and v4 are full releases (the first, then every 3rd) with each file's digest
    for version in (1, 4):
        assert records[version].delta is None and released[version]["delta_files"] is None
        reference = tmp_path / f"reference-v{version}"
        assert records[version].file_sha256 == {p.name: _sha(p) for p in reference.iterdir()}
    # v2: deltas against v1, but bucket 3 (rewritten) whole
    assert records[2].delta["base_path"] == records[1].path
    assert {n: modes[2][n] for n in weights} == {**dict.fromkeys(weights, "delta"), rn.shard_name(3): "full"}
    assert released[2]["node_uploads"]["host0"]["reasons"][rd.OVER_RATIO] == 1
    # v3: node 1 lost its baseline, so its files go whole; node 0's are deltas against v2
    assert records[3].delta["base_path"] == records[2].path
    assert {n: modes[3][n] for n in weights} == {n: "full" if n in node1_files else "delta" for n in weights}
    assert released[3]["node_uploads"]["host1"]["reasons"] == {rn.NO_BASELINE: len(node1_files)}
    assert released[3]["delta_files"] == {"delta": 3, "full": len(records[3].delta["files"]) - 3}
    # v5: every weight file a delta against the full v4
    assert records[5].delta["base_path"] == records[4].path
    assert {n: modes[5][n] for n in weights} == dict.fromkeys(weights, "delta")
    assert all(released[v]["delta_ratio"] < 0.5 for v in (2, 3, 5)) and released[5]["delta_ratio"] < 0.2
    # the nodes encoded against the release before (v1, v4: full, digests only)
    bases = [None if e["base"] is None else e["base"]["path"] for e in nodes.encodes]
    assert bases == [None, records[1].path, records[2].path, None, records[4].path]
    assert loaded == [1, 2, 3, 4, 5]
    shutil.rmtree(tmp_path / "loaded", ignore_errors=True)
