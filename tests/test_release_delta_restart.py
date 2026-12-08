"""A relaunched trainer continues its delta chain from the store's LATEST.

The node baselines (``release_baseline``) outlive a trainer process: at a start the head
keeps its ``current/`` when its stamp is ``LATEST``, and every other node keeps one of
``LATEST`` too. ``sampler_island.start_delta_chain`` then starts the chain from
``LATEST`` (``DeltaChain.adopt``), so the first release of the new process is a delta
and the every-N-th full release keeps its count (``PolicyReleaseStore.delta_depth``):

* the decision: ``delta_base_blocker`` (no release, not a trained full release, no
  digest of each file), and a single writer needs its own copy of ``LATEST``;
* a single writer's adopted copy is checked file by file against ``LATEST``'s digests
  (``encode_directory(base_sha256=...)``): a file whose copy differs goes whole;
* end to end through the ``sampler_island`` wiring, one writer (one node): v1 full, v2
  delta, relaunch, v3 delta, relaunch at the chain's bound, v4 full, v5 delta; a copy
  of another release or with another file, and a record without digests, fall back;
* end to end on CPU, 2 nodes x 2 gloo ranks by node: v1 full, v2 delta, relaunch, v3
  delta, v4 full, v5 delta; a relaunch after a release whose settlement never ran
  (every node still holds the release before ``LATEST``) sends v3 whole.

Every release a sampler loads (rebuilt from its mirror) and every release rebuilt from
the store's full release is byte for byte the release one writer writes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch.distributed as dist

from test_release_node_delta import _buckets, _GlooNodes, _object_store, _State
from test_release_node_delta import IMPL as NODE_IMPL
from test_release_nodes import _reference_write_model
from yeto.rl.adapters.miles import buffer_rollout as br
from yeto.rl.adapters.miles import sampler_island as si
from yeto.rl.engine import release_baseline as rb
from yeto.rl.engine import release_delta as rd
from yeto.rl.engine import release_nodes as rn
from yeto.rl.engine import sample_roles
from yeto.rl.engine.policy_release import (
    NO_FILE_DIGESTS,
    NO_RELEASE,
    NOT_TRAINED_FULL,
    LORA,
    LATEST,
    RECORD,
    PolicyFollower,
    PolicyRelease,
    PolicyReleaseStore,
    delta_base_blocker,
)
from yeto.rl.engine.resume import STORE_IMPL_ENV


@pytest.fixture(autouse=True)
def _small_deltas(monkeypatch):
    monkeypatch.setattr(rd, "MIN_DELTA_BYTES", 1024)


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- the decision
SHA = "ab" * 32


def _record(**kw) -> PolicyRelease:
    return PolicyRelease(**{"seq": 4, "version": 4, "policy_hash": "h4", "path": "r4-v4", **kw})


@pytest.mark.parametrize("record, reason", [
    (None, NO_RELEASE),
    (_record(weights=LORA, file_sha256={"a.safetensors": SHA}), NOT_TRAINED_FULL),
    (_record(derived_from={"scheme": "w4a8"}, file_sha256={"a.safetensors": SHA}), NOT_TRAINED_FULL),
    (_record(), NO_FILE_DIGESTS),  # a full release an earlier yeto (or no delta chain) wrote
    (_record(file_sha256={"a.safetensors": "not-a-digest"}), NO_FILE_DIGESTS),
    (_record(delta={"base_seq": 3, "base_path": "r3-v3", "files": {"a.safetensors": {"mode": "delta"}}}),
     NO_FILE_DIGESTS),
    (_record(delta={"base_seq": 3, "base_path": "r3-v3", "files": {"a.safetensors": {"sha256": None}}}),
     NO_FILE_DIGESTS),
    (_record(file_sha256={"a.safetensors": SHA}), None),
    (_record(delta={"base_seq": 3, "base_path": "r3-v3", "files": {"a.safetensors": {"sha256": SHA}}}), None),
])
def test_a_chain_continues_only_from_a_trained_full_release_with_every_file_s_digest(record, reason):
    assert delta_base_blocker(record) == reason


def _words(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 1 << 16, size=n, dtype=np.uint16)


def test_a_base_copy_checked_against_digests_sends_a_differing_or_unknown_file_whole(tmp_path):
    base, target = tmp_path / "base", tmp_path / "target"
    base.mkdir(), target.mkdir()
    names = ("model-00001.safetensors", "model-00002.safetensors", "model-00003.safetensors")
    for seed, name in enumerate(names):
        words = _words(20_000, seed)
        (base / name).write_bytes(words.tobytes())
        changed = words.copy()
        changed[::97] ^= 1
        (target / name).write_bytes(changed.tobytes())
    digests = {name: _sha(base / name) for name in names[:2]}  # file 3: not in the base release
    (base / names[1]).write_bytes(b"\0" + (base / names[1]).read_bytes()[1:])  # another copy than the release's
    result = rd.encode_directory(base, target, tmp_path / "out", base_sha256=digests)
    assert {n: e.mode for n, e in result.entries.items()} == {names[0]: rd.DELTA, names[1]: rd.FULL_COPY,
                                                              names[2]: rd.FULL_COPY}
    assert all(e.sha256 == _sha(target / n) for n, e in result.entries.items())
    unchecked = rd.encode_directory(base, target, tmp_path / "plain")  # this process's own copy: not checked
    assert {e.mode for e in unchecked.entries.values()} == {rd.DELTA}


# ---------------------------------------------------------------- the wiring: one writer
FULL_EVERY = 3


def _args(store: Path, nodes: int) -> SimpleNamespace:
    return SimpleNamespace(actor_num_nodes=nodes, megatron_to_hf_mode="raw", lora_rank=0, yeto_rl_sample_lane=None,
                           yeto_rl_sample_buffer=sample_roles.SampleBufferConfig(
                               role="trainer", store=str(store), release_delta_full_every=FULL_EVERY))


class _Run:
    """A trainer island wired by ``sampler_island.wire_policy_releases`` over one store
    and staging directory, relaunched with :meth:`launch`; a sampler (one follower, it
    never restarts) loads every release."""

    def __init__(self, tmp_path: Path, *, nodes: int, plugin=None, base: Path | None = None,
                 impl: str = NODE_IMPL) -> None:
        self.tmp, self.nodes, self.impl = tmp_path, nodes, impl
        self.store, self.staging = tmp_path / "store", tmp_path / "staging"
        self.base = base
        if base is None:  # the base checkpoint's metadata files every release carries
            self.base = tmp_path / "base"
            self.base.mkdir()
            (self.base / "config.json").write_text(json.dumps({"num_hidden_layers": 5}))
            (self.base / "tokenizer.json").write_text("{}")
        self.plugin = plugin or self._write_one
        self.launches: list[list[tuple[str, dict]]] = []
        self.reader = PolicyReleaseStore(_object_store(self.store), cache_dir=tmp_path / "cache",
                                         mirror=rd.DeltaMirror(tmp_path / "mirror", keep=2))
        self.loaded: list[int] = []
        self.follower = PolicyFollower(self.reader, self._load)
        self.records: dict[int, PolicyRelease] = {}
        self.publisher = None

    def _write_one(self, fn_path, kwargs):  # every rank of one node writes its share: the files of one writer
        assert "by_node" not in kwargs
        _reference_write_model(Path(kwargs["path"]), _buckets(kwargs["rollout_id"]), self.base)

    def reference(self, version: int) -> Path:
        out = self.tmp / "reference" / f"v{version}"
        if not out.is_dir():
            out.mkdir(parents=True)
            _reference_write_model(out, _buckets(version), self.base)
        return out

    def same_files(self, directory: Path, version: int) -> None:
        reference = self.reference(version)
        names = sorted(p.name for p in reference.iterdir())
        assert sorted(p.name for p in Path(directory).iterdir()
                      if not p.name.startswith(".") and p.name != RECORD) == names
        for name in names:
            assert (Path(directory) / name).read_bytes() == (reference / name).read_bytes(), name

    def _load(self, release, directory):  # the sampler's engines load what the mirror rebuilt
        self.same_files(Path(directory), release.version)
        self.loaded.append(release.version)

    def launch(self) -> list[tuple[str, dict]]:
        """A new trainer process (``wire_policy_releases`` again): its events."""
        events: list[tuple[str, dict]] = []
        driver = SimpleNamespace(publisher=SimpleNamespace(publish=lambda s: None),
                                 emit=lambda event, **fields: events.append((event, fields)),
                                 rollout=SimpleNamespace(_in_executor=lambda fn, *a: fn(None, *a)))
        self.publisher = si.wire_policy_releases(driver, miles_args=_args(self.store, self.nodes),
                                                 actor_model=SimpleNamespace(run_plugin=self.plugin),
                                                 runner=SimpleNamespace(run=lambda value: value),
                                                 environ={si.STAGING_ENV: str(self.staging),
                                                          STORE_IMPL_ENV: self.impl})
        br._ACTIVE.pop(br.TRAINER, None)
        self.launches.append(events)
        return events

    def release(self, version: int) -> PolicyRelease:
        self.publisher.publish(_State(version))
        self.publisher.drain_releases()
        record = self.records[version] = self.reader.latest()
        assert record.version == version
        assert self.follower.refresh() is not None and self.loaded[-1] == version
        # the store's full release, not the mirror's copy, rebuilds the same bytes
        self.same_files(self.reader.resolve(record, from_store=True), version)
        return record

    def released(self) -> dict[int, dict]:
        return {f["policy_version"]: f for events in self.launches for e, f in events if e == "rl_policy_released"}

    def modes(self, version: int) -> dict[str, str]:
        files = self.records[version].delta["files"]
        return {name: entry["mode"] for name, entry in files.items() if name.endswith(".safetensors")}


def _delta_base(events: list[tuple[str, dict]]) -> dict:
    found = [f for e, f in events if e == si.DELTA_BASE_EVENT]
    assert len(found) == 1, events
    return found[0]


WEIGHTS = [rn.shard_name(k) for k in range(1, 6)]
ALL_DELTA = dict.fromkeys(WEIGHTS, rd.DELTA)


def test_a_relaunched_single_writer_continues_its_chain_from_latest(tmp_path):
    run = _Run(tmp_path, nodes=1)
    first = _delta_base(run.launch())
    assert first == {"adopted": False, "reason": NO_RELEASE, "full_every": FULL_EVERY, "by_node": False,
                     "kept_here": False}
    run.release(1)
    run.release(2)
    assert run.records[1].delta is None and run.records[2].delta["base_path"] == run.records[1].path

    adopted = _delta_base(run.launch())  # a new process: its baseline of v2 is LATEST
    assert adopted == {"adopted": True, "reason": None, "since_full": 1, "next_full": False,
                       "full_every": FULL_EVERY, "by_node": False, "kept_here": True,
                       "base_seq": run.records[2].seq, "base_version": 2, "base_path": run.records[2].path}
    assert run.publisher.delta.base().digests == {n: e["sha256"] for n, e in run.records[2].delta["files"].items()}
    run.release(3)
    assert run.records[3].delta["base_path"] == run.records[2].path and run.modes(3) == ALL_DELTA
    assert run.released()[3]["delta_base_seq"] == run.records[2].seq

    bound = _delta_base(run.launch())  # LATEST is the 2nd delta since v1: the chain is at its bound
    assert bound["adopted"] is True and bound["since_full"] == 2 and bound["next_full"] is True
    run.release(4)
    assert run.records[4].delta is None and set(run.records[4].file_sha256) >= set(WEIGHTS)
    run.release(5)
    assert run.records[5].delta["base_path"] == run.records[4].path and run.modes(5) == ALL_DELTA
    assert run.loaded == [1, 2, 3, 4, 5]


def _stamp_of_v1(run: _Run) -> None:
    """The copy kept on the node says it holds v1 (a promotion of v2 that never happened)."""
    (run.staging / rb.CURRENT / rb.STAMP_FILE).write_text(json.dumps(rb.BaselineStamp.of(run.records[1]).to_json()))


def _other_file(run: _Run) -> None:
    """The copy holds v2's stamp, but one of its files is v3's: a delta against it would
    leave out v3's changes of that file, and the sampler's rebuild would fail."""
    name = rn.shard_name(4)
    (run.staging / rb.CURRENT / name).write_bytes((run.reference(3) / name).read_bytes())


@pytest.mark.parametrize("damage", [_stamp_of_v1, _other_file])
def test_a_single_writer_s_copy_that_is_not_latest_s_files_falls_back_to_whole_files(tmp_path, damage):
    run = _Run(tmp_path, nodes=1)
    run.launch()
    run.release(1)
    run.release(2)
    damage(run)
    started = _delta_base(run.launch())
    run.release(3)
    if damage is _stamp_of_v1:  # the start drops the copy: nothing to continue from
        assert started["adopted"] is False and started["reason"] == si.NO_BASELINE_OF_LATEST
        assert started["kept_here"] is False and rb.current(run.staging)[1].seq == run.records[3].seq
        assert run.records[3].delta is None and run.records[3].file_sha256 is not None
        run.release(4)  # a full v3 restarts the count: v4 is a delta against it
        assert run.records[4].delta["base_path"] == run.records[3].path and run.modes(4) == ALL_DELTA
    else:  # the file whose copy differs goes whole; every other one stays a delta
        assert started["adopted"] is True
        assert run.modes(3) == {**ALL_DELTA, rn.shard_name(4): rd.FULL_COPY}
        run.release(4)  # v1 full, v2 and v3 deltas: the count went on
        assert run.records[4].delta is None
    assert run.loaded == [1, 2, 3, 4]


def test_a_record_an_earlier_yeto_wrote_without_file_digests_starts_with_a_full_release(tmp_path):
    run = _Run(tmp_path, nodes=1)
    run.launch()
    record = run.release(1)
    raw = {**json.loads((run.store / "policy-releases" / LATEST).read_text()), "file_sha256": None}
    for path in (run.store / "policy-releases" / LATEST, run.store / "policy-releases" / record.path / RECORD):
        path.write_text(json.dumps(raw, sort_keys=True))
    started = _delta_base(run.launch())
    assert started["adopted"] is False and started["reason"] == NO_FILE_DIGESTS and started["kept_here"] is True
    run.release(2)
    assert run.records[2].delta is None  # whole, as before this change
    run.release(3)
    assert run.records[3].delta["base_path"] == run.records[2].path and run.modes(3) == ALL_DELTA
    assert run.loaded == [1, 2, 3]


# ---------------------------------------------------------------- end to end: 2 nodes x 2 gloo ranks
def _gloo_run(tmp_path: Path, monkeypatch) -> tuple[_Run, _GlooNodes]:
    nodes = _GlooNodes(tmp_path)
    monkeypatch.setattr(si, "ray_upload_shares", nodes.ray_upload)
    monkeypatch.setattr(si, "ray_settle_shares", nodes.ray_settle)
    return _Run(tmp_path, nodes=2, plugin=nodes.run_plugin, base=nodes.base), nodes


NODE1_FILES = [rn.shard_name(k) for k in (2, 4)]  # buckets alternate: node 1 writes 2 and 4


@pytest.mark.skipif(not dist.is_gloo_available(), reason="gloo is not available")
def test_two_gloo_nodes_relaunched_continue_the_delta_chain_from_their_baselines(tmp_path, monkeypatch):
    run, nodes = _gloo_run(tmp_path, monkeypatch)
    assert _delta_base(run.launch())["reason"] == NO_RELEASE
    run.release(1)
    run.release(2)

    adopted = _delta_base(run.launch())  # every node kept its files of v2
    assert adopted == {"adopted": True, "reason": None, "since_full": 1, "next_full": False,
                       "full_every": FULL_EVERY, "by_node": True, "kept_here": True,
                       "base_seq": run.records[2].seq, "base_version": 2, "base_path": run.records[2].path}
    run.release(3)
    assert run.records[3].delta["base_path"] == run.records[2].path and run.modes(3) == ALL_DELTA
    released = run.released()
    for node in released[3]["node_uploads"].values():  # every copy was v2's (metadata files go whole)
        assert set(node["reasons"]) <= {rd.WHOLE_KIND}, node
    run.release(4)  # v2 and v3 deltas since the full v1: v4 is full, as without the relaunch
    run.release(5)
    assert run.records[4].delta is None and released[1]["delta_files"] is None
    assert run.records[5].delta["base_path"] == run.records[4].path and run.modes(5) == ALL_DELTA
    # the nodes encoded against the release before (v1, v4: full, digests only)
    bases = [None if e["base"] is None else e["base"]["path"] for e in nodes.encodes]
    assert bases == [None, run.records[1].path, run.records[2].path, None, run.records[4].path]
    for root in (run.staging, nodes.remote):
        assert rb.current(root)[1] == rb.BaselineStamp.of(run.records[5])
    assert run.loaded == [1, 2, 3, 4, 5]


@pytest.mark.skipif(not dist.is_gloo_available(), reason="gloo is not available")
def test_two_gloo_nodes_whose_baselines_are_not_latest_send_the_first_release_whole(tmp_path, monkeypatch):
    run, nodes = _gloo_run(tmp_path, monkeypatch)
    run.launch()
    run.release(1)
    settle = nodes.ray_settle

    def killed(shares, staged, stamp, keep, wait_s=0.0):  # the process ends between LATEST and the settlement
        return [RuntimeError("trainer stopped") for _ in shares]

    monkeypatch.setattr(si, "ray_settle_shares", killed)
    run.release(2)
    assert rb.current(nodes.remote)[1] == rb.BaselineStamp.of(run.records[1])  # still v1: LATEST is v2
    monkeypatch.setattr(si, "ray_settle_shares", settle)

    started = _delta_base(run.launch())
    assert started["adopted"] is True and started["kept_here"] is False  # each node checks its own copy
    assert rb.current(run.staging) is None  # the head dropped its copy of v1
    run.release(3)
    record, released = run.records[3], run.released()[3]
    assert record.delta is None and set(record.file_sha256) >= set(WEIGHTS)  # every file whole: a full release
    uploads = released["node_uploads"]
    assert uploads["host1"]["files"] == len(NODE1_FILES)
    assert {host: node["reasons"] for host, node in uploads.items()} == {
        host: {rn.NO_BASELINE: node["files"]} for host, node in uploads.items()}
    run.release(4)  # the full v3 restarts the count
    assert run.records[4].delta["base_path"] == record.path and run.modes(4) == ALL_DELTA
    assert run.loaded == [1, 2, 3, 4]
