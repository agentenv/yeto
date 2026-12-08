"""MXFP4 flips of a release against the previous one (``yeto.rl.engine.release_flips``).

Hand-made MXFP4 weights with a known number of changed FP4 codes, +0/-0 sign flips of
zeros and grown or shrunk E8M0 scales: the counts must be exact, a sign flip of a zero
changes neither the value nor the code count, a doubled scale changes the values of its
block, a tensor without a previous copy is counted but not compared, and nothing compared
reads as missing (None), never as 0. The by-node writer
(``release_nodes.write_hf_shards_by_node``) counts the same on 2 CPU gloo ranks standing
for 2 nodes, against each node's baseline (``release_baseline``)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file

from yeto.rl.engine import release_baseline as rb
from yeto.rl.engine import release_flips as rf
from yeto.rl.engine import release_nodes as rn

ROWS, COLS = 8, 64  # packed [8, 32] (512 FP4 codes), scale [8, 2] (16 blocks of 32)
CODES, SCALES = ROWS * COLS, ROWS * COLS // 32
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def expert(layer: int, e: int, proj: str = "w1") -> str:
    return f"language_model.model.layers.{layer}.block_sparse_moe.experts.{e}.{proj}"


def unpack(packed) -> np.ndarray:
    p = np.asarray(packed)
    codes = np.empty((*p.shape[:-1], 2 * p.shape[-1]), dtype=np.uint8)
    codes[..., 0::2], codes[..., 1::2] = p & 0x0F, p >> 4  # the even column in the low nibble
    return codes


def pack(codes: np.ndarray) -> np.ndarray:
    return (codes[..., 0::2] | (codes[..., 1::2] << 4)).astype(np.uint8)


def decode(packed, scale) -> np.ndarray:
    """The float values of an MXFP4 weight (-0.0 == 0.0 under ``!=``)."""
    codes = unpack(packed)
    s = np.repeat(np.asarray(scale).astype(np.int64), 32, axis=-1)
    return np.where(codes >> 3, -1.0, 1.0) * E2M1[codes & 7] * np.exp2(s - 127.0)


def weight(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return pack(rng.integers(0, 16, (ROWS, COLS), dtype=np.uint8)), rng.integers(118, 128, (ROWS, COLS // 32),
                                                                                   dtype=np.uint8)


def change(packed, scale, *, codes: int = 0, zero_signs: int = 0, ups: int = 0, downs: int = 0):
    """A next release of the weight: ``codes`` nonzero codes move to another nonzero
    magnitude, ``zero_signs`` zeros flip between +0 and -0, the last ``ups`` blocks'
    scales grow by one (the block's values double) and the ``downs`` blocks before them
    shrink by one; the code changes stay out of those blocks. Returns the new pair and
    the values that changed."""
    flat, s = unpack(packed).reshape(-1).copy(), np.asarray(scale).reshape(-1).copy()
    blocks = s.size
    scaled = set(range(blocks - ups - downs, blocks))
    s[blocks - ups:] += 1
    s[blocks - ups - downs:blocks - ups] -= 1
    left = {"codes": codes, "zero_signs": zero_signs}
    for i, code in enumerate(flat.copy()):
        if i // 32 in scaled:
            continue
        if code & 7 >= 2 and left["codes"]:
            flat[i] ^= 0x01  # 1.0 <-> 1.5, 2 <-> 3, 4 <-> 6: still nonzero, another value
            left["codes"] -= 1
        elif code & 7 == 0 and left["zero_signs"]:
            flat[i] ^= 0x08
            left["zero_signs"] -= 1
    assert not any(left.values())
    nonzero_scaled = sum(int(np.count_nonzero(flat[b * 32:(b + 1) * 32] & 7)) for b in scaled)
    new_p, new_s = pack(flat.reshape(np.shape(unpack(packed)))), s.reshape(np.shape(scale))
    return new_p, new_s, codes + nonzero_scaled


def test_codes_values_and_scales_are_counted_exactly():
    packed, scale = weight(1)
    new_p, new_s, values = change(packed, scale, codes=5, zero_signs=4, ups=2, downs=1)
    assert rf.code_changes(new_p, packed) == (5, 4, CODES)
    assert rf.scale_changes(new_s, scale) == (2, 1, SCALES)
    assert rf.value_changes(new_p, new_s, packed, scale) == (values, CODES)
    assert values == int(np.count_nonzero(decode(new_p, new_s) != decode(packed, scale)))
    assert rf.code_changes(torch.from_numpy(packed), torch.from_numpy(packed.copy())) == (0, 0, CODES)


def test_a_zero_sign_flip_changes_neither_value_nor_code():
    packed, scale = weight(2)
    new_p, new_s, _ = change(packed, scale, zero_signs=20)
    tally = rf.FlipTally()
    name = expert(1, 0)
    old = {f"{name}.weight_packed": packed, f"{name}.weight_scale": scale}
    tally.add_file({f"{name}.weight_packed": new_p, f"{name}.weight_scale": new_s}, old.get)
    fields = rf.event_fields(rf.merge_reports([tally.report()]), baseline_seq=3)
    assert fields["fp4_value_changed_frac"] == 0.0 and fields["fp4_code_changed_frac"] == 0.0
    assert fields["e8m0_scale_up_frac"] == 0.0 and fields["e8m0_scale_down_frac"] == 0.0
    assert fields["mxfp4_flips"]["fp4_zero_sign_flips"] == 20 and fields["mxfp4_flips"]["fp4_codes_changed"] == 0


def test_a_doubled_scale_changes_the_values_of_its_block():
    packed, scale = weight(3)
    new_p, new_s, values = change(packed, scale, ups=1)
    assert 0 < values <= 32 and rf.code_changes(new_p, packed)[:2] == (0, 0)
    tally = rf.FlipTally()
    name = expert(1, 0)
    old = {f"{name}.weight_packed": packed, f"{name}.weight_scale": scale}
    tally.add_file({f"{name}.weight_packed": new_p, f"{name}.weight_scale": new_s}, old.get)
    fields = rf.event_fields(rf.merge_reports([tally.report()]))
    assert fields["fp4_value_changed_frac"] == pytest.approx(values / CODES, rel=1e-5)
    assert fields["e8m0_scale_up_frac"] == pytest.approx(1 / SCALES, rel=1e-5)
    assert fields["fp4_code_changed_frac"] == 0.0 and fields["e8m0_scale_down_frac"] == 0.0


def test_a_block_encoded_on_a_coarser_scale_keeps_its_values():
    """4 at scale s is 2 at scale s + 1: the codes and the scale change, the values do not."""
    codes = np.full((ROWS, COLS), 0x06, dtype=np.uint8)  # 4.0
    codes[0, :32] = np.array([0x2, 0x4, 0x5, 0x6, 0x7, 0xA, 0xC, 0xF] * 4, dtype=np.uint8)  # signs too
    scale = np.full((ROWS, COLS // 32), 120, dtype=np.uint8)
    halved = {0x2: 0x1, 0x4: 0x2, 0x5: 0x3, 0x6: 0x4, 0x7: 0x5}
    coarse = codes.copy()
    coarse[0, :32] = [halved[c & 7] | (c & 8) for c in codes[0, :32]]
    coarse_scale = scale.copy()
    coarse_scale[0, 0] += 1
    assert rf.value_changes(pack(coarse), coarse_scale, pack(codes), scale) == (0, CODES)
    assert rf.code_changes(pack(coarse), pack(codes))[0] == 32
    assert rf.scale_changes(coarse_scale, scale) == (1, 0, SCALES)
    assert rf.value_changes(pack(coarse), scale, pack(codes), scale)[0] == 32  # without the scale: all differ


def test_the_value_comparison_matches_decoding():
    for seed in range(4):
        (p1, s1), (p2, s2) = weight(10 + seed), weight(20 + seed)
        s2 = np.where(np.arange(s2.size).reshape(s2.shape) % 3 == 0, s1, s2).astype(np.uint8)
        expected = int(np.count_nonzero(decode(p2, s2) != decode(p1, s1)))
        assert rf.value_changes(p2, s2, p1, s1) == (expected, CODES)
    assert rf.value_changes(p1, s1[:, :1], p1, s1) is None  # not one scale a block of 32


def test_kinds_are_the_uint8_packed_codes_and_scales_only():
    assert rf.mxfp4_kind("x.w1.weight_packed", torch.uint8) == rf.FP4
    assert rf.mxfp4_kind("x.w1.weight_scale", np.dtype("uint8")) == rf.E8M0
    assert rf.mxfp4_kind("x.w1.weight_scale", "U8") == rf.E8M0
    assert rf.mxfp4_kind("x.w1.weight_scale", torch.bfloat16) is None  # an fp8/bf16 scale
    assert rf.mxfp4_kind("x.w1.weight", torch.uint8) is None
    assert rf.mxfp4_kind("x.self_attn.o_proj.weight", torch.bfloat16) is None


def test_tally_report_and_event_fields():
    (p1, s1), (p2, s2), (p3, s3) = weight(1), weight(2), weight(3)
    n1p, n1s, v1 = change(p1, s1, codes=8, ups=1)
    n2p, n2s, v2 = change(p2, s2, codes=128, downs=2)
    old = {f"{expert(1, 0)}.weight_packed": p1, f"{expert(1, 0)}.weight_scale": s1,
           f"{expert(1, 1)}.weight_packed": p2, f"{expert(1, 1)}.weight_scale": s2}
    tally = rf.FlipTally()
    tally.add_file({f"{expert(1, 0)}.weight_packed": n1p, f"{expert(1, 0)}.weight_scale": n1s,
                    f"{expert(1, 1)}.weight_packed": n2p, f"{expert(1, 1)}.weight_scale": n2s,
                    f"{expert(2, 0)}.weight_packed": p3, f"{expert(2, 0)}.weight_scale": s3,  # no copy
                    "language_model.model.norm.weight": torch.ones(4)}, old.get)
    fields = rf.event_fields(rf.merge_reports([tally.report(), None]), baseline_seq=7)
    assert set(rf.FLIP_FIELDS) <= set(fields) and len(rf.FLIP_FIELDS) == 12
    assert fields["fp4_value_changed_frac"] == pytest.approx((v1 + v2) / (2 * CODES), rel=1e-5)
    assert fields["fp4_value_changed_frac_p50"] == pytest.approx((v1 + v2) / 2 / CODES, rel=1e-5)
    assert fields["fp4_value_changed_frac_p99"] == pytest.approx((v1 + 0.99 * (v2 - v1)) / CODES, rel=1e-5)
    assert fields["fp4_code_changed_frac"] == pytest.approx(136 / (2 * CODES), rel=1e-5)
    assert fields["fp4_code_changed_frac_p50"] == pytest.approx(68 / CODES, rel=1e-5)
    assert fields["e8m0_scale_up_frac"] == pytest.approx(1 / (2 * SCALES), rel=1e-5)
    assert fields["e8m0_scale_down_frac"] == pytest.approx(2 / (2 * SCALES), rel=1e-5)
    assert fields["e8m0_scale_down_frac_p99"] == pytest.approx(0.99 * 2 / SCALES, rel=1e-5)
    counts = fields["mxfp4_flips"]
    assert (counts["fp4_tensors"], counts["fp4_tensors_compared"], counts["fp4_value_tensors_compared"]) == (3, 2, 2)
    assert (counts["e8m0_tensors"], counts["e8m0_scales_up"], counts["e8m0_scales_down"]) == (3, 1, 2)
    assert (counts["nodes"], counts["nodes_compared"], counts["baseline_seq"]) == (1, 1, 7)


def test_nothing_compared_is_missing_not_zero():
    packed, scale = weight(4)
    tally = rf.FlipTally()
    tally.add_file({f"{expert(1, 0)}.weight_packed": packed, f"{expert(1, 0)}.weight_scale": scale})
    fields = rf.event_fields(rf.merge_reports([tally.report()]), baseline_seq=4)
    assert all(fields[name] is None for name in rf.FLIP_FIELDS)
    assert fields["mxfp4_flips"]["fp4_tensors"] == 1 and fields["mxfp4_flips"]["baseline_seq"] is None
    # an unchanged release is a real 0
    same = rf.FlipTally()
    tensors = {f"{expert(1, 0)}.weight_packed": packed, f"{expert(1, 0)}.weight_scale": scale}
    same.add_file(tensors, {k: v.copy() for k, v in tensors.items()}.get)
    fields = rf.event_fields(rf.merge_reports([same.report()]))
    assert all(fields[name] == 0.0 for name in rf.FLIP_FIELDS)


def test_a_release_without_mxfp4_tensors_carries_no_field():
    tally = rf.FlipTally()
    tally.add_file({"language_model.model.norm.weight": torch.ones(4)}, lambda name: None)
    assert rf.merge_reports([tally.report(), None]) is None
    assert rf.event_fields(None) == {}


def test_quantile_is_numpy_linear():
    xs = [0.3, 0.01, 0.2, 0.05, 0.9]
    for q in (0.0, 0.5, 0.99, 1.0):
        assert rf.quantile(xs, q) == pytest.approx(float(np.quantile(xs, q)))
    assert rf.quantile([], 0.5) is None


def _release_files(directory: Path, tensors: dict[str, dict[str, torch.Tensor]]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    weight_map = {}
    for file_name, part in tensors.items():
        save_file(part, str(directory / file_name))
        weight_map.update({name: file_name for name in part})
    (directory / rf.INDEX_FILE).write_text(json.dumps({"weight_map": weight_map}))


def _t(array: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(array))


def test_directory_flips_reads_the_files_of_a_single_writer(tmp_path):
    (p1, s1), (p2, s2) = weight(1), weight(2)
    old = {"model-00001.safetensors": {f"{expert(1, 0)}.weight_packed": _t(p1), f"{expert(1, 0)}.weight_scale": _t(s1),
                                       "language_model.model.norm.weight": torch.ones(4, dtype=torch.bfloat16)},
           "model-00002.safetensors": {f"{expert(1, 1)}.weight_packed": _t(p2), f"{expert(1, 1)}.weight_scale": _t(s2)}}
    n1p, n1s, v1 = change(p1, s1, codes=5, ups=2)
    n2p, _s, _v = change(p2, s2, codes=1)
    # the new release moved expert 1's codes into the first file: tensors are found by name
    # (the index); its value needs its scale beside it, so only its codes are compared
    new = {"model-00001.safetensors": {f"{expert(1, 0)}.weight_packed": _t(n1p),
                                       f"{expert(1, 0)}.weight_scale": _t(n1s),
                                       f"{expert(1, 1)}.weight_packed": _t(n2p)},
           "model-00002.safetensors": {f"{expert(1, 1)}.weight_scale": _t(s2),
                                       f"{expert(2, 0)}.weight_packed": _t(p1)}}  # new tensor: no copy
    _release_files(tmp_path / "old", old)
    _release_files(tmp_path / "new", new)
    counts = rf.merge_reports([rf.directory_flips(tmp_path / "new", tmp_path / "old")])["counts"]
    assert (counts["fp4_tensors"], counts["fp4_tensors_compared"], counts["fp4_value_tensors_compared"]) == (3, 2, 1)
    assert (counts["fp4_codes_changed"], counts["fp4_values_changed"], counts["e8m0_scales_up"]) == (6, v1, 2)
    first = rf.merge_reports([rf.directory_flips(tmp_path / "new", None)])["counts"]
    assert (first["fp4_tensors"], first["e8m0_tensors"]) == (3, 2) and not first["fp4_tensors_compared"]


# ---------------------------------------------------------------- the by-node writer
WORLD = 2  # 2 nodes x 1 rank
BUCKETS = 4  # node 0 writes buckets 1 and 3, node 1 buckets 2 and 4
# bucket -> what v2 changes (change()): codes, zero signs, scale ups, scale downs
FLIPS = {1: (3, 2, 1, 0), 2: (0, 0, 0, 0), 3: (7, 5, 0, 2), 4: (1, 9, 0, 0)}


def _weights(index: int, version: int) -> tuple[np.ndarray, np.ndarray, int]:
    packed, scale = weight(index)
    if version == 1:
        return packed, scale, 0
    codes, zero_signs, ups, downs = FLIPS[index]
    return change(packed, scale, codes=codes, zero_signs=zero_signs, ups=ups, downs=downs)


def _bucket(index: int, version: int) -> list[tuple[str, torch.Tensor]]:
    packed, scale, _values = _weights(index, version)
    name = expert(index, 0)
    return [(f"{name}.weight_packed", _t(packed)), (f"{name}.weight_scale", _t(scale)),
            (f"language_model.model.layers.{index}.self_attn.o_proj.weight", torch.full((4, 4), float(version)))]


def _buckets(version: int):
    for index in range(1, BUCKETS + 1):
        dist.barrier()  # the exporter's iterator is collective
        yield _bucket(index, version)


def _writer(rank: int, init: str, root: str) -> None:
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=WORLD)
    node_root = Path(root) / f"node{rank}"
    out = {}
    try:
        stamp1 = rb.BaselineStamp(1, "r1-v1")
        out["v1"] = rn.write_hf_shards_by_node(node_root / "v1-a", _buckets(1), host=f"node{rank}", baseline=None)
        rb.promote(node_root / "v1-a", stamp1)  # the head settled v1 as published
        dist.barrier()
        out["v2"] = rn.write_hf_shards_by_node(node_root / "v2-b", _buckets(2), host=f"node{rank}",
                                               baseline=stamp1.to_json())
        # an expected release this node does not hold: its baseline goes, nothing compared
        rb.promote(node_root / "v2-b", rb.BaselineStamp(2, "r2-v2"))
        dist.barrier()
        out["v3"] = rn.write_hf_shards_by_node(node_root / "v3-c", _buckets(2), host=f"node{rank}",
                                               baseline={"seq": 9, "path": "r9-v9"})
        out["current_after_v3"] = rb.current(node_root) is not None
    except Exception as error:  # noqa: BLE001 - the test reads it
        out = {"error": repr(error)}
    finally:
        dist.destroy_process_group()
    (Path(root) / f"report-{rank}.json").write_text(json.dumps(out))


@pytest.mark.skipif(not dist.is_gloo_available(), reason="gloo is not available")
def test_each_node_counts_its_files_against_its_baseline(tmp_path):
    root = tmp_path / "nodes"
    root.mkdir()
    mp.start_processes(_writer, args=(f"file://{tmp_path / 'rendezvous'}", str(root)), nprocs=WORLD,
                       join=True, start_method="spawn")
    reports = [json.loads((root / f"report-{r}.json").read_text()) for r in range(WORLD)]
    assert all("error" not in r for r in reports), reports
    first = rf.event_fields(rf.merge_reports(r["v1"]["flips"] for r in reports))
    assert all(first[name] is None for name in rf.FLIP_FIELDS)
    assert first["mxfp4_flips"]["fp4_tensors"] == BUCKETS and first["mxfp4_flips"]["nodes"] == 2
    values = {b: _weights(b, 2)[2] for b in FLIPS}
    for rank, owned in ((0, (1, 3)), (1, (2, 4))):
        counts = reports[rank]["v2"]["flips"]["counts"]
        assert counts["fp4_codes_changed"] == sum(FLIPS[b][0] for b in owned)
        assert counts["fp4_zero_sign_flips"] == sum(FLIPS[b][1] for b in owned)
        assert counts["fp4_values_changed"] == sum(values[b] for b in owned)
        assert (counts["e8m0_scales_up"], counts["e8m0_scales_down"]) == (
            sum(FLIPS[b][2] for b in owned), sum(FLIPS[b][3] for b in owned))
        assert counts["fp4_tensors_compared"] == counts["fp4_value_tensors_compared"] == 2
    merged = rf.event_fields(rf.merge_reports(r["v2"]["flips"] for r in reports), baseline_seq=1)
    assert merged["fp4_value_changed_frac"] == pytest.approx(sum(values.values()) / (BUCKETS * CODES), rel=1e-5)
    assert merged["fp4_code_changed_frac"] == pytest.approx(sum(f[0] for f in FLIPS.values()) / (BUCKETS * CODES),
                                                            rel=1e-5)
    assert merged["e8m0_scale_down_frac"] == pytest.approx(2 / (BUCKETS * SCALES), rel=1e-5)
    assert merged["mxfp4_flips"]["nodes_compared"] == 2 and merged["mxfp4_flips"]["baseline_seq"] == 1
    third = rf.merge_reports(r["v3"]["flips"] for r in reports)
    assert not third["counts"]["fp4_tensors_compared"] and not any(r["current_after_v3"] for r in reports)
