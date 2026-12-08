"""A Miles trainer on several nodes releases by node (``sampler_island`` wiring).

``wire_policy_releases`` picks the writer: one node, every rank; several nodes with
a raw export and an object store (with a delta chain too, unless
``--rl-release-no-node-delta``), each node's first rank on its own disk, then each
node uploads its share (``release_nodes``); otherwise rank 0 (``export_hf``), also
with ``YETO_RL_RELEASE_EXPORT=miles``. The release plugin and
the per-node Ray upload are faked: the plugin writes two "nodes'" staging
directories, ``ray_upload_shares`` uploads each from its own directory. The synced
lane's publisher island (learner 0) goes through the same wiring."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from yeto.rl.adapters.miles import buffer_rollout as br
from yeto.rl.adapters.miles import sampler_island as si
from yeto.rl.engine import release_nodes as rn
from yeto.rl.engine import sample_roles
from yeto.rl.engine.merged_release import BufferLane
from yeto.rl.engine.object_store import DirectoryObjectStore
from yeto.rl.engine.policy_release import PolicyReleaseStore
from yeto.rl.engine.resume import STORE_IMPL_ENV, CheckpointStore, register_store_impl

IMPL = "test-release-nodes-objects"


def _object_store(path, *, environ=None, **_):
    store = CheckpointStore(path)
    store.objects = DirectoryObjectStore(path)
    return store


register_store_impl(IMPL, _object_store)


class _State:
    def __init__(self, version, digest):
        self.policy_version, self._digest = version, digest

    def policy_tensor_hash(self):
        return self._digest


def _env(tmp_path, **extra):
    return {si.STAGING_ENV: str(tmp_path / "staging"), STORE_IMPL_ENV: IMPL, **extra}


def _args(tmp_path, *, nodes=2, mode="raw", delta=0, lane=None, node_delta=True):
    return SimpleNamespace(actor_num_nodes=nodes, megatron_to_hf_mode=mode, lora_rank=0,
                           yeto_rl_sample_lane=lane,
                           yeto_rl_sample_buffer=sample_roles.SampleBufferConfig(
                               role="trainer", store=str(tmp_path / "store"), release_delta_full_every=delta,
                               release_node_delta=node_delta))


def _driver(events):
    return SimpleNamespace(publisher=SimpleNamespace(publish=lambda s: None),
                           emit=lambda event, **fields: events.append((event, fields)),
                           rollout=SimpleNamespace(_in_executor=lambda fn, *a: fn(None, *a)))


class _TwoNodes:
    """The release plugin on 2 nodes: node 0's share lands in the driver's staging
    directory, node 1's in the same path under another root (its own disk)."""

    def __init__(self, tmp_path):
        self.remote = tmp_path / "node1-disk"
        self.calls = []

    def node_dir(self, node, staged):
        return Path(staged) if node == "n0" else self.remote / Path(staged).name

    def run_plugin(self, fn_path, kwargs):
        self.calls.append(kwargs)
        assert kwargs.get("by_node") is True
        path = Path(kwargs["path"])
        other = self.node_dir("n1", path)
        other.mkdir(parents=True, exist_ok=True)
        payload = bytes([kwargs["rollout_id"]]) * 64
        (path / "model-00001.safetensors").write_bytes(payload)
        (other / "model-00002.safetensors").write_bytes(payload * 2)
        (path / "config.json").write_text("{}")
        (path / rn.INDEX_FILE).write_text(json.dumps({"weight_map": {
            "a": "model-00001.safetensors", "b": "model-00002.safetensors"}}))
        return [{"rank": 0, "host": "h0", "writer": True, "node": "n0", "files": rn.local_files(path)},
                {"rank": 1, "host": "h0", "writer": False, "node": "n0", "files": {}},
                {"rank": 2, "host": "h1", "writer": True, "node": "n1", "files": rn.local_files(other)},
                {"rank": 3, "host": "h1", "writer": False, "node": "n1", "files": {}}]

    def ray_upload(self, shares, staged, prefix, store_path, remove=True, measure=None):
        objects = _object_store(store_path).objects
        return [rn.upload_node_share(self.node_dir(share.node, staged), share.files, prefix, objects, remove=remove,
                                     measure=measure)
                for share in shares]

    def ray_settle(self, shares, staged, stamp, keep, wait_s=0.0):
        from yeto.rl.engine.release_baseline import settle_measured

        return [settle_measured(self.node_dir(share.node, staged), None if stamp is None else stamp.to_json(),
                                keep=keep, wait_s=wait_s)
                for share in shares]


def test_writer_choice_single_multi_and_fallback(tmp_path):
    one, two = _args(tmp_path, nodes=1), _args(tmp_path, nodes=2)
    miles = {si.STAGED_EXPORT_ENV: "miles"}
    assert si.staged_export_by_all_ranks(one, {}, staged=True)
    assert si.staged_export_by_all_ranks(two, {}, staged=True, node_uploads=True)
    assert not si.staged_export_by_all_ranks(two, {}, staged=True)  # nothing to upload by node
    assert not si.staged_export_by_all_ranks(two, miles, staged=True, node_uploads=True)
    assert not si.staged_export_by_all_ranks(one, miles, staged=True)
    assert not si.staged_export_by_all_ranks(two, {}, staged=False, node_uploads=True)
    objects = _object_store(tmp_path / "s")
    assert si.release_by_node_blocker(two, {}, objects, delta_every=0) is None
    assert "miles" in si.release_by_node_blocker(two, miles, objects, delta_every=0)
    assert "raw" in si.release_by_node_blocker(_args(tmp_path, mode="bridge"), {}, objects, delta_every=0)
    assert si.release_by_node_blocker(two, {}, objects, delta_every=2) is None  # each node encodes its own files
    assert "--rl-release-no-node-delta" in si.release_by_node_blocker(two, {}, objects, delta_every=2,
                                                                      node_delta=False)
    assert "object API" in si.release_by_node_blocker(two, {}, CheckpointStore(tmp_path / "s"), delta_every=0)


def test_a_two_node_trainer_releases_every_node_s_share(tmp_path, monkeypatch):
    nodes, events = _TwoNodes(tmp_path), []
    monkeypatch.setattr(si, "ray_upload_shares", nodes.ray_upload)
    wired = si.wire_policy_releases(_driver(events), miles_args=_args(tmp_path),
                                    actor_model=SimpleNamespace(run_plugin=nodes.run_plugin),
                                    runner=SimpleNamespace(run=lambda value: value), environ=_env(tmp_path))
    br._ACTIVE.pop(br.TRAINER, None)
    assert ("rl_policy_release_writers", {"nodes": 2, "by_node": True, "reason": None}) in events
    wired.publish(_State(1, "h1"))
    wired.publish(_State(2, "h2"))
    wired.drain_releases()
    latest = PolicyReleaseStore(_object_store(tmp_path / "store")).latest()
    assert latest.version == 2 and set(latest.files) == {"model-00001.safetensors", "model-00002.safetensors",
                                                          "config.json", rn.INDEX_FILE}
    assert latest.files["model-00002.safetensors"] == 128
    objects = DirectoryObjectStore(tmp_path / "store")
    assert objects.read(f"policy-releases/{latest.path}/model-00002.safetensors") == bytes([2]) * 128
    assert not any(nodes.remote.iterdir())  # node 1 dropped its staging after each upload
    assert [c["rollout_id"] for c in nodes.calls] == [1, 2]
    released = [f for e, f in events if e == "rl_policy_released"]
    assert [f["policy_version"] for f in released] == [1, 2]


def test_a_failed_node_upload_stops_the_trainer_and_keeps_latest(tmp_path, monkeypatch):
    nodes, events = _TwoNodes(tmp_path), []

    def flaky(shares, staged, prefix, store_path, remove=True, measure=None):
        results = nodes.ray_upload(shares, staged, prefix, store_path, remove=remove, measure=measure)
        if "r2-" in prefix:  # the second release: node 1 cannot reach the store
            results[1] = ConnectionError("store unreachable")
        return results

    monkeypatch.setattr(si, "ray_upload_shares", flaky)
    wired = si.wire_policy_releases(_driver(events), miles_args=_args(tmp_path),
                                    actor_model=SimpleNamespace(run_plugin=nodes.run_plugin),
                                    runner=SimpleNamespace(run=lambda value: value), environ=_env(tmp_path))
    br._ACTIVE.pop(br.TRAINER, None)
    wired.publish(_State(1, "h1"))
    wired.publish(_State(2, "h2"))
    with pytest.raises(Exception, match="node h1: upload failed.*store unreachable"):
        wired.drain_releases()
    assert PolicyReleaseStore(_object_store(tmp_path / "store")).latest().version == 1


@pytest.mark.parametrize("case", ["no_node_delta", "miles", "bridge"])
def test_a_multi_node_trainer_falls_back_to_rank_0(tmp_path, case):
    events, exported = [], []
    args = _args(tmp_path, delta=2 if case == "no_node_delta" else 0, mode="bridge" if case == "bridge" else "raw",
                 node_delta=case != "no_node_delta")
    env = _env(tmp_path, **({si.STAGED_EXPORT_ENV: "miles"} if case == "miles" else {}))
    wired = si.wire_policy_releases(
        _driver(events), miles_args=args, runner=SimpleNamespace(run=lambda value: value),
        actor_model=SimpleNamespace(export_hf=lambda rollout_id, path: exported.append(rollout_id),
                                    run_plugin=lambda *a: pytest.fail("rank 0 writes")), environ=env)
    br._ACTIVE.pop(br.TRAINER, None)
    (writers,) = [f for e, f in events if e == "rl_policy_release_writers"]
    assert writers["by_node"] is False and writers["reason"]
    assert wired.uploader is None
    wired.export(3, tmp_path / "x")
    assert exported == [3]


def test_the_synced_lane_publisher_releases_by_node_the_single_writer_files(tmp_path, monkeypatch):
    """Learner 0 of a synced group (decoupled DiLoCo, merged lane) is the publisher: the
    same wiring writes and uploads by node; the other learner releases nothing."""
    nodes = _TwoNodes(tmp_path)
    monkeypatch.setattr(si, "ray_upload_shares", nodes.ray_upload)
    events = []
    other = si.wire_policy_releases(_driver(events), miles_args=_args(tmp_path, lane=BufferLane(1, 2)),
                                    actor_model=SimpleNamespace(run_plugin=nodes.run_plugin),
                                    runner=SimpleNamespace(run=lambda value: value), environ=_env(tmp_path))
    br._ACTIVE.pop(br.TRAINER, None)
    assert other is None
    wired = si.wire_policy_releases(_driver(events), miles_args=_args(tmp_path, lane=BufferLane(0, 2)),
                                    actor_model=SimpleNamespace(run_plugin=nodes.run_plugin),
                                    runner=SimpleNamespace(run=lambda value: value), environ=_env(tmp_path))
    br._ACTIVE.pop(br.TRAINER, None)
    assert wired is not None and wired.uploader is not None and wired.guard is not None
    staged = wired._stage(4)  # noqa: SLF001 - one release by hand: the lane's version account is the driver's
    wired.export(4, staged)
    upload = wired.uploader(staged)
    record = wired.releases.release_staged(4, "merged-h4", staged, position=lambda: (0, None), uploader=upload)
    # the content a single writer would have put: every file, same bytes
    reader = PolicyReleaseStore(_object_store(tmp_path / "store"), cache_dir=tmp_path / "cache")
    directory = reader.resolve(reader.latest())
    assert record.version == 4 and sorted(p.name for p in directory.iterdir() if p.name != "RELEASE.json") == sorted(record.files)
    assert (directory / "model-00001.safetensors").read_bytes() == bytes([4]) * 64
    assert (directory / "model-00002.safetensors").read_bytes() == bytes([4]) * 128
