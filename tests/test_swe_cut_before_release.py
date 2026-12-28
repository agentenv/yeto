"""Exercise the real Yeto trainer loop, checkpoint store and release writer across a restart."""
import pytest

import test_rl_trainer_resume_behind_releases as rig
from yeto.rl.engine import policy_release as pr


def _native(root, name, samplers, rounds=3):
    job = rig._launch(root, name, samplers, age=4, every=1, rounds=rounds, keep=6, native=True)
    job.driver.publisher.skip_base = False
    job.driver.publisher.weights = pr.LORA
    return job


def test_every_swe_release_has_a_durable_cut(tmp_path):
    samplers = rig._Samplers(rig.CheckpointStore(tmp_path / "store"))
    first = _native(tmp_path, "one", samplers)
    versions = []
    release = first.driver.publisher._release
    def observed(state, elapsed):
        version = state.policy_version
        if version:
            latest = rig._latest_cut(tmp_path)
            info = first.checkpoint.pointer()
            assert latest["cut_id"] == info["cut_id"]
            assert info["release_after_cut"] and info["policy_version"] == version
            assert info["policy_hash"] == state.policy_tensor_hash()
        versions.append(version)
        return release(state, elapsed)
    first.driver.publisher._release = observed
    result = rig._run(first)
    assert result == "finished", repr(result)
    assert versions == [0, 1, 2, 3]
    assert rig._release_versions(tmp_path) == versions
    other = _native(tmp_path, "two", samplers, 1)
    result = rig._run(other)
    assert result == "finished", repr(result)
    assert sorted(rig._trained(other)) == [3]
    assert rig._release_versions(tmp_path) == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("point", ["before_cut", "failed_sync", "before_export", "before_latest", "after_latest"])
def test_interrupted_native_cut(tmp_path, monkeypatch, point):
    samplers = rig._Samplers(rig.CheckpointStore(tmp_path / "store"))
    first = _native(tmp_path, "one", samplers)
    save = first.checkpoint.save
    sync = first.controller.sync_checkpoint_store
    publish = first.driver.publisher._release
    write = pr._write_json_atomic
    def checkpoint(driver, *, rollout_id, **kwargs):
        if point == "before_cut" and rollout_id == 2:
            raise OSError("injected write failure")
        return save(driver, rollout_id=rollout_id, **kwargs)
    def sync_snapshot(*args, **kwargs):
        info = first.checkpoint.pointer()
        if point == "failed_sync" and info and info["policy_version"] == 2:
            return False
        return sync(*args, **kwargs)
    def release(state, elapsed):
        if point == "before_export" and state.policy_version == 2:
            raise rig._Killed("before exporting a release")
        return publish(state, elapsed)
    def write_file(path, doc):
        current = path == first.releases.root / pr.LATEST and doc.get("version") == 2
        if current and point == "before_latest":
            raise rig._Killed("release files written, pointer still old")
        write(path, doc)
        if current and point == "after_latest":
            raise rig._Killed("published")
    with monkeypatch.context() as m:
        m.setattr(first.checkpoint, "save", checkpoint)
        m.setattr(first.controller, "sync_checkpoint_store", sync_snapshot)
        m.setattr(first.driver.publisher, "_release", release)
        m.setattr(pr, "_write_json_atomic", write_file)
        outcome = rig._run(first)
    if point == "failed_sync":
        assert "withholding release" in str(outcome)
    else:
        assert (isinstance(outcome, OSError) if point == "before_cut" else outcome == "killed"), repr(outcome)
    assert first.releases.latest().version == (2 if point == "after_latest" else 1)
    resumed = _native(tmp_path, "two", samplers, 3)
    outcome = rig._run(resumed)
    assert outcome == "finished", repr(outcome)
    start = 1 if point in ("before_cut", "failed_sync") else 2
    assert min(rig._trained(resumed)) == start
    versions = rig._release_versions(tmp_path)
    assert versions == list(range(versions[-1]+1))
    assert rig._trained(resumed)[start] == [start] * rig.GROUPS
