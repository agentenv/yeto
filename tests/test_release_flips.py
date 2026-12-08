"""MXFP4 flips of a release against the previous one (``yeto.rl.engine.release_flips``).

Hand-made MXFP4 weights with a known number of changed FP4 codes, +0/-0 sign flips of
zeros and grown or shrunk E8M0 scales: the counts must be exact, a sign flip of a zero
changes neither the value nor the code count, a doubled scale changes the values of its
block, a tensor without a previous copy is counted but not compared, and nothing compared
reads as missing (None), never as 0. The fast comparison (:func:`compare_weight`) must
match a plain one (every nibble unpacked, every value decoded) field by field on random
weights, dense and sparse. A measurement runs beside the upload and the upload never
waits for it: still running when the upload ends, it goes on (pending); a bounded wait
stops it (late). On a node it is held in its pending copy and the settlement, in any
process of the node, waits on its outcome there, once per measurement. The by-node writer
(``release_nodes.write_hf_shards_by_node``) takes the census of what it wrote on 2 CPU
gloo ranks standing for 2 nodes, and each node measures its files against its baseline
(``release_baseline``) beside its upload (``release_nodes.upload_node_share``)."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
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
from yeto.rl.engine.object_store import DirectoryObjectStore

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


def reference(new_p, old_p, new_s=None, old_s=None) -> dict[str, int]:
    """:func:`rf.compare_weight` the plain way: every nibble unpacked, every value decoded."""
    a, b = unpack(new_p).reshape(-1), unpack(old_p).reshape(-1)
    differs = a != b
    zero_sign = differs & ((a & 7) == 0) & ((b & 7) == 0)
    out = {"codes": int(a.size), "codes_changed": int(np.count_nonzero(differs & ~zero_sign)),
           "zero_sign": int(np.count_nonzero(zero_sign))}
    if new_s is None or old_s is None:
        return out
    new_p, new_s, old_s = np.asarray(new_p), np.asarray(new_s), np.asarray(old_s)
    if new_s.size != old_s.size or new_p.shape[:-1] != new_s.shape[:-1] or new_p.shape[-1] != 16 * new_s.shape[-1]:
        return out
    sa, sb = new_s.reshape(-1), old_s.reshape(-1)
    out.update(scales=int(sa.size), up=int(np.count_nonzero(sa > sb)), down=int(np.count_nonzero(sa < sb)),
               values=int(a.size),
               values_changed=int(np.count_nonzero(decode(new_p, new_s) != decode(old_p, old_s.reshape(new_s.shape)))))
    return out


def weight(seed: int, rows: int = ROWS, cols: int = COLS) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return pack(rng.integers(0, 16, (rows, cols), dtype=np.uint8)), rng.integers(118, 128, (rows, cols // 32),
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


def tally(weights: dict, old: dict | None = None) -> dict:
    """The census and measurement report of ``{expert: (packed, scale)}`` against
    ``old`` (the same form; experts missing there are counted, not compared)."""
    out = rf.FlipTally()
    for name, (packed, scale) in weights.items():
        out.census(f"{name}.weight_packed", np.asarray(packed).dtype)
        out.census(f"{name}.weight_scale", np.asarray(scale).dtype)
        prev = (old or {}).get(name)
        if prev is not None:
            codes = rf.compare_weight(packed, prev[0], scale, prev[1])
            out.add_weight(codes, {k: codes[k] for k in ("scales", "up", "down")})
    return out.report()


def test_codes_values_and_scales_are_counted_exactly():
    packed, scale = weight(1)
    new_p, new_s, values = change(packed, scale, codes=5, zero_signs=4, ups=2, downs=1)
    assert rf.compare_weight(new_p, packed, new_s, scale) == {
        "codes": CODES, "codes_changed": 5, "zero_sign": 4, "scales": SCALES, "up": 2, "down": 1,
        "values": CODES, "values_changed": values} == reference(new_p, packed, new_s, scale)
    assert values == int(np.count_nonzero(decode(new_p, new_s) != decode(packed, scale)))
    assert rf.compare_weight(torch.from_numpy(packed), torch.from_numpy(packed.copy())) == {
        "codes": CODES, "codes_changed": 0, "zero_sign": 0}
    assert rf.compare_scales(new_s, scale) == {"scales": SCALES, "up": 2, "down": 1}


def test_a_zero_sign_flip_changes_neither_value_nor_code():
    packed, scale = weight(2)
    new_p, new_s, _ = change(packed, scale, zero_signs=20)
    name = expert(1, 0)
    fields = rf.event_fields(rf.merge_reports([tally({name: (new_p, new_s)}, {name: (packed, scale)})]),
                             baseline_seq=3)
    assert fields["fp4_value_changed_frac"] == 0.0 and fields["fp4_code_changed_frac"] == 0.0
    assert fields["e8m0_scale_up_frac"] == 0.0 and fields["e8m0_scale_down_frac"] == 0.0
    assert fields["mxfp4_flips"]["fp4_zero_sign_flips"] == 20 and fields["mxfp4_flips"]["fp4_codes_changed"] == 0
    assert fields["fp4_measure"] == rf.MEASURED


def test_a_doubled_scale_changes_the_values_of_its_block():
    packed, scale = weight(3)
    new_p, new_s, values = change(packed, scale, ups=1)
    codes = rf.compare_weight(new_p, packed, new_s, scale)
    assert 0 < values <= 32 and (codes["codes_changed"], codes["zero_sign"]) == (0, 0)
    name = expert(1, 0)
    fields = rf.event_fields(rf.merge_reports([tally({name: (new_p, new_s)}, {name: (packed, scale)})]))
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
    out = rf.compare_weight(pack(coarse), pack(codes), coarse_scale, scale)
    assert (out["values_changed"], out["codes_changed"], out["up"], out["down"]) == (0, 32, 1, 0)
    assert rf.compare_weight(pack(coarse), pack(codes), scale, scale)["values_changed"] == 32  # all differ


def _noisy(rng: np.random.Generator, rows: int, cols: int, regime: str):
    """(new packed, old packed, new scale, old scale) of one expert projection between
    two releases: ``dense`` (unrelated codes, a third of the scales shared), ``lr1e-6``
    (about 3% of the zeros flip their sign, a few codes move) or ``lr3e-4`` (about 0.6%
    of the values move, a few blocks re-encode on a doubled or halved scale)."""
    old = rng.integers(0, 16, (rows, cols), dtype=np.uint8)
    old[rng.random((rows, cols)) < 0.2] &= 0x08  # zeros, both signs, as a real weight has
    old_s = rng.integers(110, 130, (rows, cols // 32), dtype=np.uint8)
    if regime == "dense":
        new = rng.integers(0, 16, (rows, cols), dtype=np.uint8)
        new_s = np.where(rng.random(old_s.shape) < 1 / 3, old_s, rng.integers(110, 130, old_s.shape)).astype(np.uint8)
        return pack(new), pack(old), new_s, old_s
    new, new_s = old.copy(), old_s.copy()
    zeros = (new & 7) == 0
    new[zeros & (rng.random(new.shape) < 0.03)] ^= 0x08
    moved = (rng.random(new.shape) < (1e-4 if regime == "lr1e-6" else 6e-3)) & ~zeros
    new[moved] = (new[moved] & 0x08) | np.clip((new[moved] & 7).astype(np.int16) + rng.choice([-1, 1], moved.sum()),
                                                1, 7).astype(np.uint8)
    if regime == "lr3e-4":
        blocks = new_s.reshape(-1)
        view = new.reshape(-1, 32)
        coarser = {0: 0, 1: 0, 2: 1, 3: 2, 4: 2, 5: 3, 6: 4, 7: 5}
        finer = {0: 0, 1: 2, 2: 4, 3: 5, 4: 6, 5: 7, 6: 7, 7: 7}
        for b in rng.choice(blocks.size, max(1, blocks.size // 200), replace=False):
            up = bool(rng.integers(0, 2))
            blocks[b] = blocks[b] + 1 if up else blocks[b] - 1
            table = coarser if up else finer
            view[b] = [(c & 8) | table[c & 7] for c in view[b]]
    return pack(new), pack(old), new_s, old_s


@pytest.mark.parametrize("regime", ["dense", "lr1e-6", "lr3e-4"])
def test_the_fast_comparison_matches_the_plain_one(regime):
    rng = np.random.default_rng(len(regime))
    for rows, cols in ((1, 32), (3, 64), (7, 256), (64, 2048)):
        for _ in range(3):
            new_p, old_p, new_s, old_s = _noisy(rng, rows, cols, regime)
            assert rf.compare_weight(new_p, old_p, new_s, old_s) == reference(new_p, old_p, new_s, old_s)
            assert rf.compare_weight(new_p, old_p) == reference(new_p, old_p)
            assert rf.compare_weight(torch.from_numpy(new_p), torch.from_numpy(old_p), torch.from_numpy(new_s),
                                     torch.from_numpy(old_s)) == reference(new_p, old_p, new_s, old_s)


def test_the_fast_comparison_of_any_byte_count_and_of_scales_of_another_layout():
    rng = np.random.default_rng(5)
    for shape in ((35,), (5, 7), (3, 9), (1, 1), (2, 16)):
        a, b = rng.integers(0, 256, shape, dtype=np.uint8), rng.integers(0, 256, shape, dtype=np.uint8)
        b.reshape(-1)[::3] = a.reshape(-1)[::3]
        assert rf.compare_weight(a, b) == reference(a, b)
    a, b = rng.integers(0, 256, 1 + 16 * 64, dtype=np.uint8), rng.integers(0, 256, 1 + 16 * 64, dtype=np.uint8)
    b[::2] = a[::2]
    assert rf.compare_weight(a[1:], b[1:]) == reference(a[1:], b[1:])  # not 8-byte aligned
    p1, s1 = weight(10)
    p2, s2 = weight(11)
    assert rf.compare_weight(p2, p1, s2[:, :1], s1[:, :1]) == reference(p2, p1)  # not one scale a block of 32
    assert rf.compare_weight(p2, p1, s2, s1[:, :1]) == reference(p2, p1)
    assert "values_changed" not in rf.compare_weight(p2, p1, s2.reshape(-1), s1.reshape(-1))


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
    report = tally({expert(1, 0): (n1p, n1s), expert(1, 1): (n2p, n2s), expert(2, 0): (p3, s3)},  # 2,0: no copy
                   {expert(1, 0): (p1, s1), expert(1, 1): (p2, s2)})
    fields = rf.event_fields(rf.merge_reports([report, None]), baseline_seq=7)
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
    assert fields["fp4_measure"] == rf.MEASURED


def test_nothing_compared_is_missing_not_zero():
    packed, scale = weight(4)
    fields = rf.event_fields(rf.merge_reports([tally({expert(1, 0): (packed, scale)})]), baseline_seq=4)
    assert all(fields[name] is None for name in rf.FLIP_FIELDS) and fields["fp4_measure"] == rf.NO_BASELINE
    assert fields["mxfp4_flips"]["fp4_tensors"] == 1 and fields["mxfp4_flips"]["baseline_seq"] is None
    # an unchanged release is a real 0
    same = rf.merge_reports([tally({expert(1, 0): (packed, scale)}, {expert(1, 0): (packed.copy(), scale.copy())})])
    assert all(rf.event_fields(same)[name] == 0.0 for name in rf.FLIP_FIELDS)
    # late, failed or off: missing too, whatever was counted, and the reason says why
    for status in (rf.LATE, rf.ERROR, rf.OFF):
        fields = rf.event_fields(same, baseline_seq=4, status=status)
        assert all(fields[name] is None for name in rf.FLIP_FIELDS) and fields["fp4_measure"] == status
        assert fields["mxfp4_flips"]["baseline_seq"] is None


def test_a_release_without_mxfp4_tensors_carries_no_field():
    assert rf.census_tensors({"language_model.model.norm.weight": torch.ones(4)})["counts"]["fp4_tensors"] == 0
    assert rf.merge_reports([rf.census_tensors({"language_model.model.norm.weight": torch.ones(4)}), None]) is None
    assert rf.event_fields(None) == {}


def test_quantile_is_numpy_linear():
    xs = [0.3, 0.01, 0.2, 0.05, 0.9]
    for q in (0.0, 0.5, 0.99, 1.0):
        assert rf.quantile(xs, q) == pytest.approx(float(np.quantile(xs, q)))
    assert rf.quantile([], 0.5) is None


# ---------------------------------------------------------------- files
def _release_files(directory: Path, tensors: dict[str, dict[str, torch.Tensor]]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    weight_map = {}
    for file_name, part in tensors.items():
        save_file(part, str(directory / file_name))
        weight_map.update({name: file_name for name in part})
    (directory / rf.INDEX_FILE).write_text(json.dumps({"weight_map": weight_map}))


def _t(array: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(array))


def test_the_files_of_a_single_writer_are_counted_by_name(tmp_path):
    (p1, s1), (p2, s2) = weight(1), weight(2)
    old = {"model-00001.safetensors": {f"{expert(1, 0)}.weight_packed": _t(p1), f"{expert(1, 0)}.weight_scale": _t(s1),
                                       "language_model.model.norm.weight": torch.ones(4, dtype=torch.bfloat16)},
           "model-00002.safetensors": {f"{expert(1, 1)}.weight_packed": _t(p2), f"{expert(1, 1)}.weight_scale": _t(s2)}}
    n1p, n1s, v1 = change(p1, s1, codes=5, ups=2)
    n2p, n2s, _v = change(p2, s2, codes=1, downs=1)
    # the new release moved expert 1's codes into the first file: tensors are found by name
    # (the index); its value needs its scale beside it, so its codes and its scale are
    # compared apart
    new = {"model-00001.safetensors": {f"{expert(1, 0)}.weight_packed": _t(n1p),
                                       f"{expert(1, 0)}.weight_scale": _t(n1s),
                                       f"{expert(1, 1)}.weight_packed": _t(n2p)},
           "model-00002.safetensors": {f"{expert(1, 1)}.weight_scale": _t(n2s),
                                       f"{expert(2, 0)}.weight_packed": _t(p1)}}  # new tensor: no copy
    _release_files(tmp_path / "old", old)
    _release_files(tmp_path / "new", new)
    census = rf.census_files(tmp_path / "new")
    assert (census["counts"]["fp4_tensors"], census["counts"]["e8m0_tensors"]) == (3, 2)
    assert census == rf.census_tensors({k: v for part in new.values() for k, v in part.items()})
    measured = rf.measure_files(tmp_path / "new", tmp_path / "old")
    counts = rf.merge_reports([census, measured])["counts"]
    assert (counts["fp4_tensors"], counts["fp4_tensors_compared"], counts["fp4_value_tensors_compared"]) == (3, 2, 1)
    assert (counts["fp4_codes_changed"], counts["fp4_values_changed"]) == (6, v1)
    assert (counts["e8m0_tensors_compared"], counts["e8m0_scales_up"], counts["e8m0_scales_down"]) == (2, 2, 1)
    only = rf.merge_reports([rf.measure_files(tmp_path / "new", tmp_path / "old", ["model-00002.safetensors"])])
    assert only is None  # a measurement alone counts no tensor: the census does
    assert rf.start_measure(tmp_path / "new", None) is None
    assert rf.start_measure(tmp_path / "new", tmp_path / "missing") is None


def test_a_measurement_of_many_files_matches_the_plain_comparison(tmp_path):
    rng = np.random.default_rng(7)
    old, new, expected = {}, {}, rf.FlipTally()
    for f in range(3):
        old_part, new_part = {}, {}
        for e in range(4):
            regime = ("dense", "lr1e-6", "lr3e-4")[(f + e) % 3]
            new_p, old_p, new_s, old_s = _noisy(rng, 16, 256, regime)
            name = expert(f, e)
            old_part.update({f"{name}.weight_packed": _t(old_p), f"{name}.weight_scale": _t(old_s)})
            new_part.update({f"{name}.weight_packed": _t(new_p), f"{name}.weight_scale": _t(new_s)})
            codes = reference(new_p, old_p, new_s, old_s)
            expected.add_weight(codes, {k: codes[k] for k in ("scales", "up", "down")})
        old[rn.shard_name(f + 1)], new[rn.shard_name(f + 1)] = old_part, new_part
    _release_files(tmp_path / "old", old)
    _release_files(tmp_path / "new", new)
    want = expected.report()
    for workers in (1, 4):
        got = rf.measure_files(tmp_path / "new", tmp_path / "old", workers=workers)
        assert got["counts"] == want["counts"] and got["errors"] == 0
        assert {k: sorted(v) for k, v in got["fracs"].items()} == {k: sorted(v) for k, v in want["fracs"].items()}
    stopped = threading.Event()
    stopped.set()
    assert not rf.measure_files(tmp_path / "new", tmp_path / "old", cancel=stopped)["counts"]["fp4_tensors_compared"]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="a thread's own priority is Linux only")
def test_the_comparison_threads_yield_the_cpu(tmp_path, monkeypatch):
    (p1, s1), (p2, s2) = weight(1), weight(2)
    for name, (p, s) in (("old", (p1, s1)), ("new", (p2, s2))):
        _release_files(tmp_path / name, {rn.shard_name(1): {f"{expert(1, 0)}.weight_packed": _t(p),
                                                            f"{expert(1, 0)}.weight_scale": _t(s)}})
    mine, seen, real = os.getpriority(os.PRIO_PROCESS, threading.get_native_id()), [], rf.compare_weight

    def spy(*args):
        seen.append(os.getpriority(os.PRIO_PROCESS, threading.get_native_id()))
        return real(*args)

    monkeypatch.setattr(rf, "compare_weight", spy)
    rf.measure_files(tmp_path / "new", tmp_path / "old")
    assert seen == [19] and os.getpriority(os.PRIO_PROCESS, threading.get_native_id()) == mine


def test_a_measurement_still_running_when_the_upload_ends_goes_on_and_a_wait_bounds_it(tmp_path, monkeypatch):
    release, seen = threading.Event(), {}

    def slow(new, old, names=None, *, cancel=None, workers=None):
        release.wait(30)
        seen["cancelled"] = cancel.is_set()
        return {"counts": {"fp4_tensors_compared": 1}, "fracs": {}, "seconds": 0.0, "errors": 0}

    monkeypatch.setattr(rf, "measure_files", slow)
    running = rf.start_measure(tmp_path, tmp_path)
    assert running.poll() is None and not running.cancel.is_set()  # no wait, and it goes on
    release.set()
    assert running.poll(5) == (rf.MEASURED, {"counts": {"fp4_tensors_compared": 1}, "fracs": {}, "seconds": 0.0,
                                             "errors": 0}, None)
    assert seen["cancelled"] is False
    release.clear()
    late = rf.start_measure(tmp_path, tmp_path)
    assert late.wait(0.05) == (rf.LATE, None, None) and late.cancel.is_set()  # past its wait: stopped
    release.set()
    late._thread.join(5)  # noqa: SLF001 - the stopped measurement ends on its own
    assert seen["cancelled"]

    def broken(new, old, names=None, *, cancel=None, workers=None):
        raise OSError("baseline unreadable")

    monkeypatch.setattr(rf, "measure_files", broken)
    assert rf.start_measure(tmp_path, tmp_path).wait(5) == (rf.ERROR, None, "OSError: baseline unreadable")


def _held(tmp_path, monkeypatch, gate):
    """A node's measurement of ``tmp_path / "v2-x"`` held in it, ending once ``gate`` is set
    (unless stopped first): (copy, measurement, what it saw)."""
    copy = tmp_path / "v2-x"
    copy.mkdir(exist_ok=True)
    seen = {}

    def slow(new, old, names=None, *, cancel=None, workers=None):
        while not gate.is_set() and not cancel.is_set():
            gate.wait(0.01)
        seen["stopped"] = cancel.is_set()
        return {"counts": {"fp4_tensors": 1, "fp4_tensors_compared": 1, "fp4_codes": 4, "fp4_codes_changed": 1},
                "fracs": {"code": [0.25]}, "seconds": 1.5, "errors": 0}

    monkeypatch.setattr(rf, "measure_files", slow)
    running = rf.start_measure(copy, tmp_path, holder=copy)
    assert running.poll() is None
    running.hold()
    return copy, running, seen


def test_a_held_measurement_reports_to_the_settlement_through_its_copy(tmp_path, monkeypatch):
    gate = threading.Event()
    copy, running, seen = _held(tmp_path, monkeypatch, gate)
    assert [p.suffix for p in copy.glob(".flips-*")] == [".held"]
    threading.Timer(0.3, gate.set).start()  # it ends while the settlement waits
    (outcome,) = rf.join_held(copy, 30, poll_s=0.02)
    assert outcome["status"] == rf.MEASURED and outcome["report"]["counts"]["fp4_codes_changed"] == 1
    assert seen["stopped"] is False and not list(copy.glob(".flips-*"))  # claimed and cleaned
    assert rf.join_held(copy, 30) == []  # once only


def test_a_held_measurement_past_the_wait_stops_and_is_late(tmp_path, monkeypatch):
    gate = threading.Event()
    copy, running, seen = _held(tmp_path, monkeypatch, gate)
    assert rf.join_held(copy, 0.2, poll_s=0.02) == [{"status": rf.LATE, "report": None}]
    running._thread.join(5)  # noqa: SLF001 - it stops on the stop file another process could have written
    assert seen["stopped"] is True and not list(copy.glob(".flips-*.done"))


def test_a_held_measurement_of_a_release_not_published_stops_and_reports_nothing(tmp_path, monkeypatch):
    gate = threading.Event()
    copy, running, seen = _held(tmp_path, monkeypatch, gate)
    started = time.monotonic()
    assert rf.join_held(copy, None) == [] and time.monotonic() - started < 5
    running._thread.join(5)  # noqa: SLF001
    assert seen["stopped"] is True


def test_a_held_measurement_stops_when_its_copy_goes(tmp_path, monkeypatch):
    gate = threading.Event()
    copy, running, seen = _held(tmp_path, monkeypatch, gate)
    copy.rename(tmp_path / "current")  # promoted without waiting for it
    running._thread.join(5)  # noqa: SLF001
    assert seen["stopped"] is True and not list((tmp_path / "current").glob(".flips-*.done"))


def test_a_measurement_that_ends_before_its_hold_still_reports(tmp_path, monkeypatch):
    copy = tmp_path / "v2-x"
    copy.mkdir()
    monkeypatch.setattr(rf, "measure_files", lambda *a, **k: {"counts": {"fp4_tensors_compared": 1}})
    running = rf.start_measure(copy, tmp_path, holder=copy)
    running._thread.join(5)  # noqa: SLF001 - it ended between the end of the upload and the hold
    running.hold()
    assert rf.join_held(copy, 0) == [{"status": rf.MEASURED, "report": {"counts": {"fp4_tensors_compared": 1}}}]


def test_a_held_measurement_whose_process_is_gone_fails_at_once(tmp_path):
    copy = tmp_path / "v2-x"
    copy.mkdir()
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    (copy / ".flips-other.held").write_text(json.dumps({"host": socket.gethostname(), "pid": gone.pid}))
    (copy / ".flips-elsewhere.held").write_text(json.dumps({"host": "another-node", "pid": gone.pid}))
    started = time.monotonic()
    out = rf.join_held(copy, 0.5, poll_s=0.02)
    assert time.monotonic() - started < 5
    assert [o["status"] for o in out] == [rf.LATE, rf.ERROR]  # another node's: waited for (sorted by name)
    assert "ended without a result" in out[1]["error"]


def test_two_settlements_of_a_shared_copy_claim_each_measurement_once(tmp_path, monkeypatch):
    gate = threading.Event()
    copy, running, seen = _held(tmp_path, monkeypatch, gate)
    results = []
    threads = [threading.Thread(target=lambda: results.append(rf.join_held(copy, 30, poll_s=0.02))) for _ in range(2)]
    for t in threads:
        t.start()
    threading.Timer(0.2, gate.set).start()
    for t in threads:
        t.join(30)
    assert sorted(len(r) for r in results) == [0, 1]
    assert next(r for r in results if r)[0]["status"] == rf.MEASURED


def test_pending_is_missing_and_says_so():
    report = rf.merge_reports([{"counts": {"fp4_tensors": 2, "fp4_tensors_compared": 2, "fp4_values": 8,
                                           "fp4_values_changed": 1}, "fracs": {"value": [0.1, 0.2]}}])
    fields = rf.event_fields(report, baseline_seq=3, status=rf.PENDING, nodes=2)
    assert fields[rf.MEASURE_FIELD] == rf.PENDING and all(fields[name] is None for name in rf.FLIP_FIELDS)
    assert fields["mxfp4_flips"]["baseline_seq"] is None and fields["mxfp4_flips"]["nodes"] == 2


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


def _write_and_upload(node_root: Path, name: str, version: int, rank: int, objects, baseline) -> dict:
    """Export a release by node, then upload this node's share measuring its flips."""
    wrote = rn.write_hf_shards_by_node(node_root / name, _buckets(version), host=f"node{rank}", baseline=baseline)
    uploaded = rn.upload_node_share(node_root / name, wrote["files"], f"policy-releases/{name}", objects,
                                    remove=False, measure={"baseline": baseline})
    return {"census": wrote["census"], "flips": uploaded["flips"], "errors": uploaded["errors"]}


def _writer(rank: int, init: str, root: str) -> None:
    rf.UPLOAD_WAIT_S = 60.0  # the test reads every measurement with its upload
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=WORLD)
    node_root = Path(root) / f"node{rank}"
    objects = DirectoryObjectStore(Path(root) / "store")
    out = {}
    try:
        out["v1"] = _write_and_upload(node_root, "r1-v1", 1, rank, objects, None)
        stamp1 = rb.BaselineStamp(1, "r1-v1")
        rb.promote(node_root / "r1-v1", stamp1)  # the head settled v1 as published
        dist.barrier()
        out["v2"] = _write_and_upload(node_root, "r2-v2", 2, rank, objects, stamp1.to_json())
        # an expected release this node does not hold: its baseline goes, nothing compared
        rb.promote(node_root / "r2-v2", rb.BaselineStamp(2, "r2-v2"))
        dist.barrier()
        out["v3"] = _write_and_upload(node_root, "r3-v3", 2, rank, objects, {"seq": 9, "path": "r9-v9"})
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
    assert all(not r[v]["errors"] for r in reports for v in ("v1", "v2", "v3"))
    assert all(r["v1"]["flips"] == {"status": rf.NO_BASELINE, "report": None} for r in reports)
    first = rf.event_fields(rf.merge_reports(r["v1"]["census"] for r in reports), nodes=2)
    assert all(first[name] is None for name in rf.FLIP_FIELDS)
    assert first["mxfp4_flips"]["fp4_tensors"] == BUCKETS and first["mxfp4_flips"]["nodes"] == 2
    values = {b: _weights(b, 2)[2] for b in FLIPS}
    for rank, owned in ((0, (1, 3)), (1, (2, 4))):
        census = reports[rank]["v2"]["census"]["counts"]
        assert (census["fp4_tensors"], census["e8m0_tensors"], census["fp4_tensors_compared"]) == (2, 2, 0)
        assert reports[rank]["v2"]["flips"]["status"] == rf.MEASURED
        counts = reports[rank]["v2"]["flips"]["report"]["counts"]
        assert counts["fp4_codes_changed"] == sum(FLIPS[b][0] for b in owned)
        assert counts["fp4_zero_sign_flips"] == sum(FLIPS[b][1] for b in owned)
        assert counts["fp4_values_changed"] == sum(values[b] for b in owned)
        assert (counts["e8m0_scales_up"], counts["e8m0_scales_down"]) == (
            sum(FLIPS[b][2] for b in owned), sum(FLIPS[b][3] for b in owned))
        assert counts["fp4_tensors_compared"] == counts["fp4_value_tensors_compared"] == 2
    merged = rf.event_fields(rf.merge_reports([*(r["v2"]["census"] for r in reports),
                                               *(r["v2"]["flips"]["report"] for r in reports)]), baseline_seq=1)
    assert merged["fp4_value_changed_frac"] == pytest.approx(sum(values.values()) / (BUCKETS * CODES), rel=1e-5)
    assert merged["fp4_code_changed_frac"] == pytest.approx(sum(f[0] for f in FLIPS.values()) / (BUCKETS * CODES),
                                                            rel=1e-5)
    assert merged["e8m0_scale_down_frac"] == pytest.approx(2 / (BUCKETS * SCALES), rel=1e-5)
    assert merged["mxfp4_flips"]["nodes_compared"] == 2 and merged["mxfp4_flips"]["baseline_seq"] == 1
    assert merged["mxfp4_flips"]["fp4_tensors"] == BUCKETS
    assert all(r["v3"]["flips"] == {"status": rf.NO_BASELINE, "report": None} for r in reports)
    assert not any(r["current_after_v3"] for r in reports)
