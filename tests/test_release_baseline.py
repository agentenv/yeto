"""Node baselines of staged releases (``yeto.rl.engine.release_baseline``).

A node's pending copy of a release becomes its baseline (``current/`` with a stamp of
the release's seq and path) only once the release is published; a failed release
discards it and leaves the baseline on the last published one. At start only the
baseline that holds the store's LATEST stays. Then the head side: a single writer's
staged releases (``sampler_island.ReleasingPublisher``) and a two-node trainer
(``wire_policy_releases`` with the per-node upload faked), each with a release whose
upload fails: the next published release counts its MXFP4 flips against the last
published one, and ``rl_policy_released`` carries them (missing for the first). The
measurement runs beside the upload and the release never waits for it: still running, the
release goes out with it pending and ``rl_policy_flips`` reports it once the settlement
(after the release, before the copies are promoted) ended it; past the settlement's wait
it is late, a failed release stops it at once, and the next export waits for that
settlement. Late or failed, the fractions are missing with the reason, and the copies
stay. Two nodes promoting the same copy of a shared staging directory at once both
succeed."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from yeto.rl.adapters.miles import buffer_rollout as br
from yeto.rl.adapters.miles import sampler_island as si
from yeto.rl.engine import release_baseline as rb
from yeto.rl.engine import release_flips as rf
from yeto.rl.engine import release_delta
from yeto.rl.engine import release_nodes as rn
from yeto.rl.engine import sample_roles
from yeto.rl.engine.object_store import DirectoryObjectStore
from yeto.rl.engine.policy_release import BackgroundReleaser, DeltaChain, PolicyReleaseStore
from yeto.rl.engine.resume import STORE_IMPL_ENV, CheckpointStore, register_store_impl

from tests.test_release_flips import reference

S7, S8 = rb.BaselineStamp(7, "r7-v7"), rb.BaselineStamp(8, "r8-v8")


@pytest.fixture(autouse=True)
def _read_every_measurement(monkeypatch):
    """The tests read each measurement's counts in rl_policy_released: the end of an upload
    waits for it here (in a run it never does: still running, it is pending and reported in
    rl_policy_flips once the settlement ended it)."""
    monkeypatch.setattr(rf, "UPLOAD_WAIT_S", 30.0)
    monkeypatch.setattr(rf, "SETTLE_WAIT_S", 30.0)  # a test that holds a measurement never hangs for long


def _pending(root: Path, name: str, payload: bytes = b"w") -> Path:
    path = root / name
    path.mkdir(parents=True)
    (path / "model-00001.safetensors").write_bytes(payload)
    return path


# ---------------------------------------------------------------- one node
def test_first_start_has_no_baseline(tmp_path):
    root = tmp_path / "staging"
    assert rb.clean_start(root, None) is None and not root.exists()
    root.mkdir()
    _pending(root, "v1-abc")
    (root / "stray.tmp").write_text("x")
    assert rb.clean_start(root, S7) is None
    assert list(root.iterdir()) == [] and rb.current(root) is None
    assert rb.check_current(root, S7) is None


def test_a_published_release_becomes_the_baseline(tmp_path):
    root = tmp_path / "staging"
    rb.mark_pending(_pending(root, "v7-a", b"seven"), S7)
    assert rb.settle(root / "v7-a", S7, keep=True) == rb.PROMOTED
    directory, stamp = rb.current(root)
    assert stamp == S7 and (directory / "model-00001.safetensors").read_bytes() == b"seven"
    assert not (root / "v7-a").exists() and not (directory / rb.PENDING_STAMP_FILE).exists()
    assert json.loads((directory / rb.STAMP_FILE).read_text()) == {"path": "r7-v7", "seq": 7}
    rb.settle(_pending(root, "v8-b", b"eight"), S8, keep=True)  # the next one replaces it
    directory, stamp = rb.current(root)
    assert stamp == S8 and (directory / "model-00001.safetensors").read_bytes() == b"eight"
    assert sorted(p.name for p in root.iterdir()) == [rb.CURRENT]


def test_a_failed_release_discards_its_copy_and_keeps_the_baseline(tmp_path):
    root = tmp_path / "staging"
    rb.promote(_pending(root, "v7-a", b"seven"), S7)
    rb.mark_pending(_pending(root, "v8-b", b"eight"), S8)
    assert rb.settle(root / "v8-b", None, keep=True) == rb.DISCARDED
    assert rb.current(root)[1] == S7 and not (root / "v8-b").exists()
    assert (root / rb.CURRENT / "model-00001.safetensors").read_bytes() == b"seven"
    # published without a copy: the old baseline no longer holds the last release
    assert rb.settle(_pending(root, "v9-c"), rb.BaselineStamp(9, "r9-v9"), keep=False) == rb.DROPPED
    assert rb.current(root) is None and list(root.iterdir()) == []


def test_a_stamp_other_than_latest_is_cleaned(tmp_path):
    root = tmp_path / "staging"
    rb.promote(_pending(root, "v7-a"), S7)
    _pending(root, "v8-b")  # an export the process stopped part way
    assert rb.clean_start(root, SimpleNamespace(seq=7, path="r7-v7")) == S7  # a PolicyRelease
    assert sorted(p.name for p in root.iterdir()) == [rb.CURRENT]
    assert rb.check_current(root, S8) is None and not (root / rb.CURRENT).exists()
    rb.promote(_pending(root, "v7-a"), S7)
    assert rb.clean_start(root, S8) is None and list(root.iterdir()) == []
    (root / rb.CURRENT).mkdir()  # a copy without a stamp (a promotion cut short)
    assert rb.check_current(root, S7) is None and not (root / rb.CURRENT).exists()


def test_a_copy_uploaded_into_another_release_is_not_promoted(tmp_path):
    root = tmp_path / "staging"
    rb.promote(_pending(root, "v6-a"), rb.BaselineStamp(6, "r6-v6"))
    rb.mark_pending(_pending(root, "v7-b"), rb.BaselineStamp.from_key("policy-releases/r7-v7"))
    with pytest.raises(rb.BaselineError, match="uploaded into r7-v7, not r8-v8"):
        rb.promote(root / "v7-b", S8)
    assert rb.current(root)[1] == rb.BaselineStamp(6, "r6-v6")  # untouched ...
    assert rb.check_current(root, S8) is None  # ... and never compared against
    rb.promote(_pending(root, "v8-c"), S8)
    assert rb.promote(root / "v8-c", S8) == root / rb.CURRENT  # promoted already (a shared directory)
    with pytest.raises(rb.BaselineError, match="no pending copy"):
        rb.promote(root / "v9-d", rb.BaselineStamp(9, "r9-v9"))


@pytest.mark.parametrize("order", ["one_after_the_other", "both_aside_first"])
def test_two_nodes_promote_a_shared_copy_at_once(tmp_path, monkeypatch, order):
    """Two nodes of a shared staging directory settle the same pending copy: both found
    it before either renamed it, then they rename it at the same time."""
    root = tmp_path / "staging"
    rb.promote(_pending(root, "v7-a", b"seven"), S7)
    rb.mark_pending(_pending(root, "v8-b", b"eight"), S8)
    found, aside, first_done = threading.Barrier(2, timeout=10), threading.Barrier(2, timeout=10), threading.Event()
    real_retire = rb._retire  # noqa: SLF001

    def retire(directory, keep=None):
        found.wait()  # both saw the pending copy and stamped it
        if threading.current_thread().name == "second" and order == "one_after_the_other":
            assert first_done.wait(10)  # the first one renamed the copy into place
        real_retire(directory, keep)
        if order == "both_aside_first":
            aside.wait()
            if threading.current_thread().name == "second":
                assert first_done.wait(10)

    monkeypatch.setattr(rb, "_retire", retire)
    results = {}

    def node(name):
        try:
            results[name] = rb.promote(root / "v8-b", S8)
        except Exception as error:  # noqa: BLE001 - the test reads it
            results[name] = error
        finally:
            if name == "first":
                first_done.set()

    threads = [threading.Thread(target=node, args=(name,), name=name) for name in ("first", "second")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(20)
    assert results == {"first": root / rb.CURRENT, "second": root / rb.CURRENT}
    directory, stamp = rb.current(root)
    assert stamp == S8 and (directory / "model-00001.safetensors").read_bytes() == b"eight"
    assert sorted(p.name for p in root.iterdir()) == [rb.CURRENT]
    rb.discard(root / "v8-b")  # gone already: nothing to do
    assert rb.settle(root / "v8-b", None, keep=False) == rb.DISCARDED


def test_a_failed_rename_into_another_release_still_raises(tmp_path, monkeypatch):
    root = tmp_path / "staging"
    rb.promote(_pending(root, "v7-a"), S7)
    _pending(root, "v8-b")

    def refuse(src, dst):
        raise PermissionError("read-only")

    monkeypatch.setattr(rb.os, "replace", refuse)
    with pytest.raises(rb.BaselineError, match="not promoted: PermissionError"):
        rb.promote(root / "v8-b", S8)


def test_stamps_from_keys_and_json():
    assert rb.BaselineStamp.from_key("policy-releases/r12-v40") == rb.BaselineStamp(12, "r12-v40")
    assert rb.BaselineStamp.from_key("policy-releases/LATEST.json") is None
    assert rb.BaselineStamp.coerce({"seq": "3", "path": "r3-v3"}) == rb.BaselineStamp(3, "r3-v3")
    assert rb.BaselineStamp.coerce({"seq": 3}) is None and rb.BaselineStamp.coerce(None) is None


def test_the_head_drops_baselines_it_never_keeps(tmp_path):
    mxfp4 = rf.census_tensors({"x.w1.weight_packed": torch.zeros(1, dtype=torch.uint8)})
    heads = rb.ReleaseBaselines(tmp_path, measure=False)
    heads.stamp = S7
    assert heads.expected() is None and not heads.keeps(mxfp4)
    assert rb.ReleaseBaselines(tmp_path, measure=False, delta=True).keeps(None)
    on = rb.ReleaseBaselines(tmp_path)
    on.stamp = S7
    assert on.expected() == {"seq": 7, "path": "r7-v7"} and not on.keeps(None) and on.keeps(mxfp4)


# ---------------------------------------------------------------- MXFP4 releases
ROWS, COLS = 8, 64


def _expert(file: int, version: int) -> dict[str, torch.Tensor]:
    """The MXFP4 expert of file ``file`` at ``version``: each version toggles the low bit
    of 3 more low nibbles and grows one more block's scale than the one before."""
    g = torch.Generator().manual_seed(file)
    packed = torch.randint(0, 256, (ROWS, COLS // 2), generator=g, dtype=torch.uint8)
    scale = torch.randint(100, 130, (ROWS, COLS // 32), generator=g, dtype=torch.uint8)
    flat_p, flat_s = packed.view(-1), scale.view(-1)
    for k in range(3 * (version - 1)):
        flat_p[k] ^= 0x01
    flat_s[flat_s.numel() - (version - 1):] += 1
    name = f"language_model.model.layers.{file}.block_sparse_moe.experts.0.w2"
    return {f"{name}.weight_packed": packed, f"{name}.weight_scale": scale}


def _flips(version_a: int, version_b: int) -> dict[str, int]:
    """The changed values, codes and grown scales of both files between two versions of
    :func:`_expert` (the counts ``mxfp4_flips`` carries)."""
    out = {"fp4_values_changed": 0, "fp4_codes_changed": 0, "e8m0_scales_up": 0}
    for file in (1, 2):
        (pn, sn), (po, so) = _expert(file, version_b).values(), _expert(file, version_a).values()
        counts = reference(pn.numpy(), po.numpy(), sn.numpy(), so.numpy())
        out["fp4_values_changed"] += counts["values_changed"]
        out["fp4_codes_changed"] += counts["codes_changed"]
        out["e8m0_scales_up"] += counts["up"]
    return out


def _counts(event: dict) -> dict[str, int]:
    return {key: event["mxfp4_flips"][key] for key in ("fp4_values_changed", "fp4_codes_changed", "e8m0_scales_up")}


def _write_release(directory: Path, version: int, files=(1, 2)) -> None:
    weight_map = {}
    for f in files:
        name = rn.shard_name(f)
        tensors = _expert(f, version)
        save_file(tensors, str(directory / name))
        weight_map.update({t: name for t in tensors})
    (directory / rn.INDEX_FILE).write_text(json.dumps({"weight_map": weight_map}))


class _State:
    def __init__(self, version):
        self.policy_version = version

    def policy_tensor_hash(self):
        return f"h{self.policy_version}"


def _released(events):
    return {f["policy_version"]: f for e, f in events if e == "rl_policy_released"}


def test_a_single_writer_counts_flips_against_the_last_published_release(tmp_path, monkeypatch):
    events, store = [], PolicyReleaseStore(CheckpointStore(tmp_path / "store"))
    staging = tmp_path / "staging"
    real = store.release_staged

    def flaky(version, *args, **kwargs):
        if version == 8:
            raise OSError("store unreachable")
        return real(version, *args, **kwargs)

    monkeypatch.setattr(store, "release_staged", flaky)

    def publisher():
        return si.ReleasingPublisher(SimpleNamespace(publish=lambda state: None), store,
                                     lambda version, directory: _write_release(directory, version),
                                     read_position=lambda: 0, emit=lambda e, **f: events.append((e, f)),
                                     staging=staging, releaser=BackgroundReleaser())

    first = publisher()
    first.publish(_State(6))
    first.publish(_State(7))
    first.publish(_State(8))
    with pytest.raises(Exception, match="store unreachable"):
        first.drain_releases()
    assert rb.current(staging)[1] == rb.BaselineStamp.of(store.latest())  # still v7
    assert sorted(p.name for p in staging.iterdir()) == [rb.CURRENT]  # v8's copy went
    # a new process (the trainer stopped on the failed upload): LATEST is v7
    second = publisher()
    assert second.baselines is not None
    si.start_baselines(second.baselines, store)
    second.publish(_State(9))
    second.drain_releases()
    released = _released(events)
    assert all(released[6][field] is None for field in rf.FLIP_FIELDS)
    assert released[6]["mxfp4_flips"]["fp4_tensors"] == 2
    assert _counts(released[7]) == _flips(6, 7)
    nine = released[9]
    assert _counts(nine) == _flips(7, 9) != _flips(8, 9)  # against v7: v8 never became the baseline
    assert nine["mxfp4_flips"]["baseline_seq"] == released[7]["seq"]
    assert nine["fp4_value_changed_frac"] == pytest.approx(_flips(7, 9)["fp4_values_changed"] / (2 * ROWS * COLS),
                                                           rel=1e-5)
    assert nine["e8m0_scale_up_frac"] == pytest.approx(4 / (2 * ROWS * COLS // 32), rel=1e-5)
    assert nine["e8m0_scale_down_frac"] == 0.0 and set(rf.FLIP_FIELDS) <= set(nine)
    assert rb.current(staging)[1] == rb.BaselineStamp(released[9]["seq"], store.latest().path)


def test_a_single_writer_delta_chain_bases_on_the_baseline(tmp_path, monkeypatch):
    monkeypatch.setattr(release_delta, "MIN_DELTA_BYTES", 64)
    events, store = [], PolicyReleaseStore(CheckpointStore(tmp_path / "store"))
    publisher = si.ReleasingPublisher(SimpleNamespace(publish=lambda state: None), store,
                                      lambda version, directory: _write_release(directory, version),
                                      read_position=lambda: 0, emit=lambda e, **f: events.append((e, f)),
                                      staging=tmp_path / "staging", releaser=BackgroundReleaser(),
                                      delta=DeltaChain(full_every=4))
    for version in (1, 2, 3):
        publisher.publish(_State(version))
    publisher.drain_releases()
    released = _released(events)
    assert [released[v]["delta_base_seq"] for v in (1, 2, 3)] == [None, 1, 2]
    assert publisher.delta.base().directory == tmp_path / "staging" / rb.CURRENT
    assert rb.current(tmp_path / "staging")[1].seq == released[3]["seq"]
    assert released[3]["mxfp4_flips"]["fp4_tensors_compared"] == 2 and _counts(released[3]) == _flips(2, 3)


def test_a_release_without_mxfp4_weights_keeps_no_copy(tmp_path):
    events, store = [], PolicyReleaseStore(CheckpointStore(tmp_path / "store"))

    def export(version, directory):
        save_file({"model.norm.weight": torch.full((4,), float(version))}, str(directory / "model.safetensors"))

    publisher = si.ReleasingPublisher(SimpleNamespace(publish=lambda state: None), store, export,
                                      read_position=lambda: 0, emit=lambda e, **f: events.append((e, f)),
                                      staging=tmp_path / "staging", releaser=BackgroundReleaser())
    publisher.publish(_State(1))
    publisher.publish(_State(2))
    publisher.drain_releases()
    assert list((tmp_path / "staging").iterdir()) == []
    assert not any(field in f for f in _released(events).values() for field in (*rf.FLIP_FIELDS, rf.COUNTS_FIELD))


def test_the_switch_keeps_no_copy_and_measures_nothing(tmp_path):
    events, store = [], PolicyReleaseStore(CheckpointStore(tmp_path / "store"))
    publisher = si.ReleasingPublisher(SimpleNamespace(publish=lambda state: None), store,
                                      lambda version, directory: _write_release(directory, version),
                                      read_position=lambda: 0, emit=lambda e, **f: events.append((e, f)),
                                      staging=tmp_path / "staging", releaser=BackgroundReleaser(),
                                      baselines=rb.ReleaseBaselines(tmp_path / "staging", measure=False))
    publisher.publish(_State(1))
    publisher.publish(_State(2))
    publisher.drain_releases()
    assert list((tmp_path / "staging").iterdir()) == []
    assert all(_released(events)[2][field] is None for field in rf.FLIP_FIELDS)
    assert _released(events)[2][rf.MEASURE_FIELD] == rf.OFF


def test_the_switch_with_a_delta_chain_keeps_the_copy_and_measures_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(release_delta, "MIN_DELTA_BYTES", 64)
    monkeypatch.setattr(rf, "start_measure", lambda *a, **k: pytest.fail("measured with the switch on"))
    events, store = [], PolicyReleaseStore(CheckpointStore(tmp_path / "store"))
    publisher = si.ReleasingPublisher(SimpleNamespace(publish=lambda state: None), store,
                                      lambda version, directory: _write_release(directory, version),
                                      read_position=lambda: 0, emit=lambda e, **f: events.append((e, f)),
                                      staging=tmp_path / "staging", releaser=BackgroundReleaser(),
                                      delta=DeltaChain(full_every=4),
                                      baselines=rb.ReleaseBaselines(tmp_path / "staging", delta=True, measure=False))
    for version in (1, 2):
        publisher.publish(_State(version))
    publisher.drain_releases()
    released = _released(events)
    assert released[2]["delta_base_seq"] == 1 and rb.current(tmp_path / "staging")[1].seq == released[2]["seq"]
    assert all(released[2][field] is None for field in rf.FLIP_FIELDS) and released[2][rf.MEASURE_FIELD] == rf.OFF


def _single_writer(tmp_path, events, store):
    return si.ReleasingPublisher(SimpleNamespace(publish=lambda state: None), store,
                                 lambda version, directory: _write_release(directory, version),
                                 read_position=lambda: 0, emit=lambda e, **f: events.append((e, f)),
                                 staging=tmp_path / "staging", releaser=BackgroundReleaser())


def _flips_events(events):
    return {f["seq"]: f for e, f in events if e == rf.FLIPS_EVENT}


def _gated(monkeypatch, gate, when=lambda new: True, seen=None):
    """measure_files waits for ``gate`` (or its stop) where ``when(new)``; ``seen``: each gated
    measurement's directory and whether it was stopped."""
    real = rf.measure_files

    def gated(new, old, names=None, *, cancel=None, workers=None):
        if when(Path(new)):
            while not gate.is_set() and not (cancel is not None and cancel.is_set()):
                gate.wait(0.01)
            if seen is not None:
                seen.append((Path(new).name, cancel is not None and cancel.is_set()))
        return real(new, old, names, cancel=cancel, workers=workers)

    monkeypatch.setattr(rf, "measure_files", gated)
    return real


def test_a_slow_measurement_never_holds_the_release_back_and_reports_after_it(tmp_path, monkeypatch):
    events, store = [], PolicyReleaseStore(CheckpointStore(tmp_path / "store"))
    gate = threading.Event()

    def emit(event, **fields):
        events.append((event, fields))
        if event == "rl_policy_released":
            gate.set()  # the measurement ends only once the release is out

    publisher = si.ReleasingPublisher(SimpleNamespace(publish=lambda state: None), store,
                                      lambda version, directory: _write_release(directory, version),
                                      read_position=lambda: 0, emit=emit, staging=tmp_path / "staging",
                                      releaser=BackgroundReleaser())
    publisher.publish(_State(1))
    publisher.drain_releases()
    monkeypatch.setattr(rf, "UPLOAD_WAIT_S", 0.0)  # as in a run
    gate.clear()
    _gated(monkeypatch, gate)
    publisher.publish(_State(2))
    publisher.drain_releases()
    two = _released(events)[2]
    assert two[rf.MEASURE_FIELD] == rf.PENDING and all(two[field] is None for field in rf.FLIP_FIELDS)
    assert two["mxfp4_flips"]["fp4_tensors"] == 2 and two["mxfp4_flips"]["baseline_seq"] is None
    followed = _flips_events(events)[two["seq"]]
    names = [e for e, _ in events]
    assert names.index(rf.FLIPS_EVENT) > len(names) - 1 - names[::-1].index("rl_policy_released")  # after it
    assert followed["path"] == store.latest().path and followed["policy_version"] == 2
    assert followed[rf.MEASURE_FIELD] == rf.MEASURED and _counts(followed) == _flips(1, 2)
    assert followed["mxfp4_flips"]["baseline_seq"] == _released(events)[1]["seq"]
    assert followed["fp4_value_changed_frac"] == pytest.approx(_flips(1, 2)["fp4_values_changed"] / (2 * ROWS * COLS),
                                                               rel=1e-5)
    assert set(rf.FLIP_FIELDS) <= set(followed) and followed["flips_wait_s"] is not None
    assert store.latest().version == 2 and rb.current(tmp_path / "staging")[1].seq == two["seq"]
    assert sorted(p.name for p in (tmp_path / "staging").iterdir()) == [rb.CURRENT]
    publisher.publish(_State(3))  # the next one counts against v2 (with its upload or after it)
    publisher.drain_releases()
    three = _flips_events(events).get(_released(events)[3]["seq"]) or _released(events)[3]
    assert three[rf.MEASURE_FIELD] == rf.MEASURED and _counts(three) == _flips(2, 3)
    assert three["mxfp4_flips"]["baseline_seq"] == two["seq"]


def test_a_measurement_past_the_settle_wait_is_late_and_the_copy_stays(tmp_path, monkeypatch):
    events, store = [], PolicyReleaseStore(CheckpointStore(tmp_path / "store"))
    publisher = _single_writer(tmp_path, events, store)
    publisher.publish(_State(1))
    publisher.drain_releases()
    monkeypatch.setattr(rf, "UPLOAD_WAIT_S", 0.0)
    monkeypatch.setattr(rf, "SETTLE_WAIT_S", 0.3)
    gate, seen = threading.Event(), []
    real = _gated(monkeypatch, gate, seen=seen)
    started = time.monotonic()
    publisher.publish(_State(2))
    publisher.drain_releases()
    assert time.monotonic() - started < 30
    two = _released(events)[2]
    late = _flips_events(events)[two["seq"]]
    assert two[rf.MEASURE_FIELD] == rf.PENDING and late[rf.MEASURE_FIELD] == rf.LATE
    assert all(late[field] is None for field in rf.FLIP_FIELDS) and late["mxfp4_flips"]["baseline_seq"] is None
    assert late["flips_wait_s"] >= 0.3
    assert rb.current(tmp_path / "staging")[1].seq == two["seq"]  # promoted all the same
    for _ in range(500):
        if seen:
            break
        time.sleep(0.01)
    assert seen == [(seen[0][0], True)]  # stopped
    monkeypatch.setattr(rf, "measure_files", real)
    monkeypatch.setattr(rf, "UPLOAD_WAIT_S", 30.0)
    publisher.publish(_State(3))
    publisher.drain_releases()
    three = _released(events)[3]
    assert three[rf.MEASURE_FIELD] == rf.MEASURED and _counts(three) == _flips(2, 3)


def test_a_failed_release_stops_its_measurement_at_once(tmp_path, monkeypatch):
    events, store = [], PolicyReleaseStore(CheckpointStore(tmp_path / "store"))
    publisher = _single_writer(tmp_path, events, store)
    publisher.publish(_State(1))
    publisher.drain_releases()
    gate, seen = threading.Event(), []
    _gated(monkeypatch, gate, seen=seen)
    real = store.release_staged

    def failing(version, *args, **kwargs):
        if version == 2:
            raise OSError("store unreachable")
        return real(version, *args, **kwargs)

    monkeypatch.setattr(store, "release_staged", failing)
    started = time.monotonic()
    publisher.publish(_State(2))
    with pytest.raises(Exception, match="store unreachable"):
        publisher.drain_releases()
    assert time.monotonic() - started < 5  # no wait (SETTLE_WAIT_S is 30 here): stopped
    for _ in range(500):
        if seen:
            break
        time.sleep(0.01)
    assert seen and seen[0][1] is True
    assert 2 not in _released(events) and not _flips_events(events)
    assert rb.current(tmp_path / "staging")[1] == rb.BaselineStamp.of(store.latest())  # still v1


def test_a_failed_measurement_keeps_the_copy(tmp_path, monkeypatch):
    events, store = [], PolicyReleaseStore(CheckpointStore(tmp_path / "store"))
    publisher = _single_writer(tmp_path, events, store)
    publisher.publish(_State(1))
    publisher.drain_releases()
    real = rf.measure_files

    def broken(*args, **kwargs):
        raise OSError("baseline unreadable")

    monkeypatch.setattr(rf, "measure_files", broken)
    publisher.publish(_State(2))
    publisher.drain_releases()
    two = _released(events)[2]
    assert two[rf.MEASURE_FIELD] == rf.ERROR and all(two[field] is None for field in rf.FLIP_FIELDS)
    assert rb.current(tmp_path / "staging")[1].seq == two["seq"]  # the copy stayed: the next release compares
    monkeypatch.setattr(rf, "measure_files", real)
    publisher.publish(_State(3))
    publisher.drain_releases()
    three = _released(events)[3]
    assert three[rf.MEASURE_FIELD] == rf.MEASURED and three["mxfp4_flips"]["baseline_seq"] == two["seq"]
    assert _counts(three) == _flips(2, 3)


def test_the_switch_reaches_the_trainer_config_and_command():
    from yeto import cli
    from yeto.rl.adapters.miles import island_entry

    args = SimpleNamespace(rl_sample_role="trainer", rl_single_island_no_sync=True, tuning="full",
                           rl_checkpoint_store="/store", rl_max_policy_age=2, rl_release_no_flip_baseline=True)
    sample_roles.check_launch(args)
    assert " --rl-release-no-flip-baseline" in sample_roles.island_flags(args)
    assert not sample_roles.resolve(SimpleNamespace(**{**vars(args), "rl_resume_store": "/s"}),
                                    groups_per_round=4).release_flip_baseline
    assert sample_roles.resolve(SimpleNamespace(**{**vars(args), "rl_resume_store": "/s",
                                                   "rl_release_no_flip_baseline": False}),
                                groups_per_round=4).release_flip_baseline
    with pytest.raises(ValueError, match="--rl-release-no-flip-baseline needs --rl-sample-role trainer"):
        sample_roles.check_launch(SimpleNamespace(**{**vars(args), "rl_sample_role": None}))
    launch = cli.build_parser()._subparsers._group_actions[0].choices["launch"]  # noqa: SLF001
    for parser in (launch, island_entry.build_parser()):
        action = next(a for a in parser._actions if "--rl-release-no-flip-baseline" in a.option_strings)  # noqa: SLF001
        assert action.help.isascii() and "--rl-release-delta-full-every" in action.help
        assert "fp4_code_changed_frac" in action.help and action.default is False


# ---------------------------------------------------------------- two nodes
IMPL = "test-release-baseline-objects"


def _object_store(path, *, environ=None, **_):
    store = CheckpointStore(path)
    store.objects = DirectoryObjectStore(path)
    return store


register_store_impl(IMPL, _object_store)


class _TwoNodes:
    """The release plugin on 2 nodes: node 0 writes file 1 into the driver's staging
    directory, node 1 file 2 into the same path on its own disk; each checks its baseline
    and takes the census of what it wrote as ``write_hf_shards_by_node`` does, and
    measures its flips beside its own upload (``upload_node_share``)."""

    def __init__(self, tmp_path, fail_version=None):
        self.remote = tmp_path / "node1-disk"
        self.fail_version = fail_version
        self.baselines = []

    def node_dir(self, node, staged):
        return Path(staged) if node == "n0" else self.remote / Path(staged).name

    def run_plugin(self, fn_path, kwargs):
        version, path = kwargs["rollout_id"], Path(kwargs["path"])
        self.baselines.append(kwargs.get("baseline"))
        reports = []
        for rank, (node, file) in enumerate((("n0", 1), ("n1", 2))):
            directory = self.node_dir(node, path)
            if node == "n1":
                rn._prepare(directory)  # noqa: SLF001 - what the writer does first on its node
            rb.check_current(directory.parent, kwargs.get("baseline"))
            tensors = _expert(file, version)
            save_file(tensors, str(directory / rn.shard_name(file)))
            if node == "n0":
                (directory / rn.INDEX_FILE).write_text(json.dumps({"weight_map": {
                    **{t: rn.shard_name(1) for t in _expert(1, version)},
                    **{t: rn.shard_name(2) for t in _expert(2, version)}}}))
            reports.append({"rank": rank, "host": f"h{rank}", "writer": True, "node": node,
                            "files": rn.local_files(directory), "census": rf.census_tensors(tensors)})
        return reports

    def ray_upload(self, shares, staged, prefix, store_path, remove=True, measure=None):
        objects = _object_store(store_path).objects
        out = []
        for share in shares:
            if share.node == "n1" and f"-v{self.fail_version}" in prefix:
                rn.upload_node_share(self.node_dir(share.node, staged), {}, prefix, objects, remove=remove,
                                     measure=measure)
                out.append(ConnectionError("store unreachable"))
                continue
            out.append(rn.upload_node_share(self.node_dir(share.node, staged), share.files, prefix, objects,
                                            remove=remove, measure=measure))
        return out

    def ray_settle(self, shares, staged, stamp, keep, wait_s=0.0):
        return [rb.settle_measured(self.node_dir(share.node, staged), None if stamp is None else stamp.to_json(),
                                   keep=keep, wait_s=wait_s)
                for share in shares]


def _wire(tmp_path, nodes, events, monkeypatch):
    monkeypatch.setattr(si, "ray_upload_shares", nodes.ray_upload)
    monkeypatch.setattr(si, "ray_settle_shares", nodes.ray_settle)
    args = SimpleNamespace(actor_num_nodes=2, megatron_to_hf_mode="raw", lora_rank=0, yeto_rl_sample_lane=None,
                           yeto_rl_sample_buffer=sample_roles.SampleBufferConfig(role="trainer",
                                                                                 store=str(tmp_path / "store")))
    driver = SimpleNamespace(publisher=SimpleNamespace(publish=lambda s: None),
                             emit=lambda event, **fields: events.append((event, fields)),
                             rollout=SimpleNamespace(_in_executor=lambda fn, *a: fn(None, *a)))
    wired = si.wire_policy_releases(driver, miles_args=args, actor_model=SimpleNamespace(run_plugin=nodes.run_plugin),
                                    runner=SimpleNamespace(run=lambda value: value),
                                    environ={si.STAGING_ENV: str(tmp_path / "staging"), STORE_IMPL_ENV: IMPL})
    br._ACTIVE.pop(br.TRAINER, None)
    return wired


def test_two_nodes_v8_fails_and_v9_counts_against_v7(tmp_path, monkeypatch):
    nodes, events = _TwoNodes(tmp_path, fail_version=8), []
    first = _wire(tmp_path, nodes, events, monkeypatch)
    first.publish(_State(6))
    first.publish(_State(7))
    first.publish(_State(8))
    with pytest.raises(Exception, match="node h1: upload failed.*store unreachable"):
        first.drain_releases()
    reader = PolicyReleaseStore(_object_store(tmp_path / "store"))
    seven = reader.latest()
    assert seven.version == 7
    for root in (tmp_path / "staging", nodes.remote):  # each node: v7's copy, v8's gone
        assert rb.current(root)[1] == rb.BaselineStamp.of(seven)
        assert sorted(p.name for p in root.iterdir()) == [rb.CURRENT]
    second = _wire(tmp_path, nodes, events, monkeypatch)  # a new process: LATEST is v7
    assert rb.current(tmp_path / "staging") is not None  # its start kept the baseline of LATEST
    second.publish(_State(9))
    second.drain_releases()
    assert nodes.baselines[-1] == {"seq": seven.seq, "path": seven.path}  # what the writers checked against
    released = _released(events)
    assert all(released[6][field] is None for field in rf.FLIP_FIELDS) and released[6]["mxfp4_flips"]["nodes"] == 2
    nine = released[9]
    assert _counts(nine) == _flips(7, 9) != _flips(8, 9)
    assert nine["mxfp4_flips"]["baseline_seq"] == seven.seq and nine["mxfp4_flips"]["nodes_compared"] == 2
    latest = reader.latest()
    assert latest.version == 9 and set(latest.files) >= {rn.shard_name(1), rn.shard_name(2), rn.INDEX_FILE}
    for root in (tmp_path / "staging", nodes.remote):
        assert rb.current(root)[1] == rb.BaselineStamp.of(latest)
    assert (nodes.remote / rb.CURRENT / rn.shard_name(2)).is_file()  # node 1 holds its own file only
    assert not (nodes.remote / rb.CURRENT / rn.shard_name(1)).exists()


@pytest.mark.parametrize("trouble", [rf.LATE, rf.ERROR])
def test_two_nodes_a_late_or_failed_measurement_on_one_node(tmp_path, monkeypatch, trouble):
    nodes, events = _TwoNodes(tmp_path), []
    wired = _wire(tmp_path, nodes, events, monkeypatch)
    wired.publish(_State(1))
    wired.drain_releases()
    real = rf.start_measure
    gate = threading.Event()
    if trouble == rf.LATE:  # node 1's is still running when its upload ends and past the settlement's wait
        monkeypatch.setattr(rf, "UPLOAD_WAIT_S", 0.0)
        monkeypatch.setattr(rf, "SETTLE_WAIT_S", 0.3)
        restore = _gated(monkeypatch, gate, when=lambda new: nodes.remote in new.parents)
    else:
        def troubled(new, old, names=None, **kwargs):
            if nodes.remote in Path(new).parents:  # node 1
                raise OSError("baseline unreadable")
            return real(new, old, names, **kwargs)

        monkeypatch.setattr(rf, "start_measure", troubled)
    wired.publish(_State(2))
    wired.drain_releases()
    two = _released(events)[2]
    if trouble == rf.LATE:
        assert two[rf.MEASURE_FIELD] == rf.PENDING and all(two[field] is None for field in rf.FLIP_FIELDS)
        two = _flips_events(events)[two["seq"]]
    else:
        assert not _flips_events(events)  # failed with the upload: nothing follows
    assert two[rf.MEASURE_FIELD] == trouble and all(two[field] is None for field in rf.FLIP_FIELDS)
    assert two["mxfp4_flips"]["nodes"] == 2 and two["mxfp4_flips"]["baseline_seq"] is None
    for root in (tmp_path / "staging", nodes.remote):  # both copies stayed
        assert rb.current(root)[1].seq == two["seq"]
        assert not list((root / rb.CURRENT).glob(".flips-*"))  # nothing of the measurement went with the copy
    gate.set()
    if trouble == rf.LATE:
        monkeypatch.setattr(rf, "measure_files", restore)
    monkeypatch.setattr(rf, "start_measure", real)
    monkeypatch.setattr(rf, "UPLOAD_WAIT_S", 30.0)
    wired.publish(_State(3))
    wired.drain_releases()
    three = _released(events)[3]
    assert three[rf.MEASURE_FIELD] == rf.MEASURED and three["mxfp4_flips"]["nodes_compared"] == 2
    assert _counts(three) == _flips(2, 3) and three["mxfp4_flips"]["baseline_seq"] == two["seq"]


def test_two_nodes_slow_measurements_report_after_the_release(tmp_path, monkeypatch):
    """Delta-sized uploads: every node's measurement outlasts its upload; the nodes hold them
    and their settlement brings them back after the release (here node 1's only once the
    release is out); rl_policy_flips carries both nodes' counts."""
    nodes, events = _TwoNodes(tmp_path), []
    wired = _wire(tmp_path, nodes, events, monkeypatch)
    wired.publish(_State(1))
    wired.drain_releases()
    monkeypatch.setattr(rf, "UPLOAD_WAIT_S", 0.0)
    gate = threading.Event()
    wired.emit = lambda event, **fields: (events.append((event, fields)),
                                          gate.set() if event == "rl_policy_released" else None)
    _gated(monkeypatch, gate, when=lambda new: nodes.remote in new.parents)
    wired.publish(_State(2))
    wired.drain_releases()
    two = _released(events)[2]
    assert two[rf.MEASURE_FIELD] == rf.PENDING and two["mxfp4_flips"]["nodes"] == 2
    followed = _flips_events(events)[two["seq"]]
    assert followed[rf.MEASURE_FIELD] == rf.MEASURED and _counts(followed) == _flips(1, 2)
    assert followed["mxfp4_flips"]["nodes_compared"] == 2 and followed["mxfp4_flips"]["nodes"] == 2
    assert followed["mxfp4_flips"]["baseline_seq"] == _released(events)[1]["seq"]
    for root in (tmp_path / "staging", nodes.remote):
        assert rb.current(root)[1].seq == two["seq"] and not list((root / rb.CURRENT).glob(".flips-*"))


def test_the_next_export_waits_for_the_settlement_of_a_pending_measurement(tmp_path, monkeypatch):
    """The settlement waits on the background releaser after LATEST; the trainer's next
    release starts its export only once that job ended (``_release`` waits for the
    releaser), so the export never removes the pending copy being measured
    (``release_nodes._prepare``) and writes against the baseline of the settled release."""
    nodes, events, order = _TwoNodes(tmp_path), [], []
    plugin = nodes.run_plugin

    def run_plugin(fn_path, kwargs):
        order.append(("export", kwargs["rollout_id"]))
        return plugin(fn_path, kwargs)

    nodes.run_plugin = run_plugin
    wired = _wire(tmp_path, nodes, events, monkeypatch)
    wired.emit = lambda event, **fields: (events.append((event, fields)), order.append((event, fields.get("seq"))))
    wired.publish(_State(1))
    wired.drain_releases()
    monkeypatch.setattr(rf, "UPLOAD_WAIT_S", 0.0)
    gate = threading.Event()
    _gated(monkeypatch, gate, when=lambda new: nodes.remote in new.parents)
    wired.publish(_State(2))
    for _ in range(3000):  # v2 is out, its node-1 measurement held
        if 2 in _released(events):
            break
        time.sleep(0.01)
    pending_copy = next(p for p in nodes.remote.iterdir() if p.name.startswith("v2-"))
    assert list(pending_copy.glob(".flips-*"))  # node 1 holds its measurement there (claimed by the settlement)
    nxt = threading.Thread(target=wired.publish, args=(_State(3),), daemon=True)
    nxt.start()
    try:
        nxt.join(0.5)
        assert nxt.is_alive() and ("export", 3) not in order  # the trainer's next release waits
        assert pending_copy.is_dir()  # not removed by a next export
    finally:
        gate.set()
    nxt.join(60)
    wired.drain_releases()
    two = _released(events)[2]
    followed = _flips_events(events)[two["seq"]]
    assert order.index((rf.FLIPS_EVENT, two["seq"])) < order.index(("export", 3))
    assert followed[rf.MEASURE_FIELD] == rf.MEASURED and _counts(followed) == _flips(1, 2)
    assert nodes.baselines[-1] == {"seq": two["seq"], "path": followed["path"]}  # v3 checked against v2
    three = _flips_events(events).get(_released(events)[3]["seq"]) or _released(events)[3]
    assert _counts(three) == _flips(2, 3) and three["mxfp4_flips"]["baseline_seq"] == two["seq"]


def test_a_failed_two_node_release_stops_the_held_measurements(tmp_path, monkeypatch):
    nodes, events = _TwoNodes(tmp_path, fail_version=2), []
    wired = _wire(tmp_path, nodes, events, monkeypatch)
    wired.publish(_State(1))
    wired.drain_releases()
    monkeypatch.setattr(rf, "UPLOAD_WAIT_S", 0.0)
    gate, seen = threading.Event(), []
    _gated(monkeypatch, gate, when=lambda new: nodes.remote not in new.parents, seen=seen)  # node 0 measures
    started = time.monotonic()
    wired.publish(_State(2))
    with pytest.raises(Exception, match="node h1: upload failed"):
        wired.drain_releases()
    assert time.monotonic() - started < 5  # no wait (SETTLE_WAIT_S is 30 here)
    for _ in range(500):
        if seen:
            break
        time.sleep(0.01)
    assert seen and all(stopped for _name, stopped in seen)
    assert not _flips_events(events) and 2 not in _released(events)
    assert rb.current(tmp_path / "staging")[1].seq == _released(events)[1]["seq"]
