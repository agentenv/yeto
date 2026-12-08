"""How much of an MXFP4 release changed since the previous one: FP4 values, codes and E8M0 scales.

A Kimi-K3.1 release carries its trainable experts in MXFP4 (``yeto.rl.quant.mxfp4``):
``<expert>.weight_packed`` (uint8 ``[out, in/2]``, two FP4 E2M1 codes a byte, the even
column in the low nibble) and ``<expert>.weight_scale`` (uint8 ``[out, in/32]``, one E8M0
scale a block of 32 elements of a row, bias 127). The trainer keeps an fp32 master and the
release rounds it to the nearest code, so an update below half a quantization step stays
in the master: the released policy may not move at all while the trainer trains. These
counts make that visible for every release, against the previous release (the node's
baseline copy, ``release_baseline``):

* ``fp4_value_changed_frac`` (the measure of a policy change): elements whose decoded
  value (code and its block's scale) differs; +0 and -0 are equal. A small update flips
  zeros between +0 (0x0) and -0 (0x8): the bytes change, the value does not.
* ``fp4_code_changed_frac``: FP4 codes (nibbles) that differ, a 0x0 <-> 0x8 sign flip of
  a zero not counted. A block whose scale doubles re-encodes its codes, so codes change
  more than values.
* ``e8m0_scale_up_frac`` / ``e8m0_scale_down_frac``: scales that grew / shrank (a grown
  scale halves the block's resolution).

Each comes as the fraction over every compared element (code, scale) and as the p50 and
p99 of the per-tensor fractions (one packed or one scale tensor of one expert
projection).

Two passes, never on a release's critical path:

* the *census* counts a release's MXFP4 tensors from names and dtypes only
  (:func:`census_tensors` on a writer's tensors, :func:`census_files` from safetensors
  headers); it decides whether the nodes keep their copies (``release_baseline``);
* the *measurement* (:func:`start_measure`) compares the written files with the
  baseline's beside the upload, on a thread pool at the lowest CPU priority. The upload
  and the release never wait for it: one still running when the upload ends is
  :data:`PENDING`, the release goes out and the measurement goes on. The copies are
  settled after the release (``release_baseline``), and a pending measurement ends
  first, since it reads both copies by path: waited for up to :data:`SETTLE_WAIT_S`
  (then stopped: :data:`LATE`), stopped at once when nothing was published. Its result
  follows the release in :data:`FLIPS_EVENT`. On a node the measurement runs in the
  upload's process and the settlement may run in another one: once the upload ended it
  is *held* in the pending copy (:meth:`Measurement.hold`, files ``.flips-*``) and the
  settlement waits on its outcome file (:func:`join_held`). A comparison looks closer
  only at what differs: packed codes are compared 8 bytes at a time, the differing
  words through a table of each byte's canonical codes, and only blocks whose scale
  changed are decoded (:func:`compare_weight`).

:func:`merge_reports` joins the census and the nodes' measurements; :func:`event_fields`
names what ``rl_policy_released`` (and :data:`FLIPS_EVENT`) carries: :data:`FLIP_FIELDS`,
:data:`MEASURE_FIELD` (why the fractions are missing when they are) and the counts in
``mxfp4_flips``. Nothing compared (the first release, or no node held a previous copy), a
measurement that is pending, was late, failed or is off: every fraction is None, never 0.
A release without MXFP4 tensors gets no field at all.
"""

from __future__ import annotations

import json
import math
import os
import re
import socket
import sys
import threading
import time
import uuid
from collections.abc import Iterable, Mapping
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

import numpy as np

FP4 = "fp4"
E8M0 = "e8m0"
FP4_SUFFIX = ".weight_packed"
E8M0_SUFFIX = ".weight_scale"
BLOCK = 32  # elements a scale
BLOCK_BYTES = BLOCK // 2  # packed bytes a scale
# the event fields (rl_policy_released); readers: the dashboard, the flips breaker
FP4_VALUE_FRAC = "fp4_value_changed_frac"
FP4_CODE_FRAC = "fp4_code_changed_frac"
E8M0_UP_FRAC = "e8m0_scale_up_frac"
E8M0_DOWN_FRAC = "e8m0_scale_down_frac"
# (event field, per-tensor fraction list, changed count, compared count)
_MEASURES = ((FP4_VALUE_FRAC, "value", "fp4_values_changed", "fp4_values"),
             (FP4_CODE_FRAC, "code", "fp4_codes_changed", "fp4_codes"),
             (E8M0_UP_FRAC, "up", "e8m0_scales_up", "e8m0_scales"),
             (E8M0_DOWN_FRAC, "down", "e8m0_scales_down", "e8m0_scales"))
FLIP_FIELDS = tuple(f"{field}{tail}" for field, *_ in _MEASURES for tail in ("", "_p50", "_p99"))
COUNTS_FIELD = "mxfp4_flips"
MEASURE_FIELD = "fp4_measure"
# MEASURE_FIELD: compared / nothing to compare against / not over within SETTLE_WAIT_S of the
# release / it raised / --rl-release-no-flip-baseline / still running at the release (FLIPS_EVENT
# reports it once it ended)
MEASURED, NO_BASELINE, LATE, ERROR, OFF, PENDING = "measured", "no_baseline", "late", "error", "off", "pending"
_MISSING = (LATE, ERROR, OFF, PENDING)  # statuses that leave every fraction None
FLIPS_EVENT = "rl_policy_flips"  # the flips of a release whose measurement was pending (by seq)
# the counts of a report (and of ``mxfp4_flips``); fp4_zero_sign_flips: the 0x0 <-> 0x8
# flips fp4_codes_changed leaves out (they explain the size of a delta, not a policy change)
COUNT_KEYS = ("fp4_tensors", "fp4_tensors_compared", "fp4_codes", "fp4_codes_changed", "fp4_zero_sign_flips",
              "fp4_value_tensors_compared", "fp4_values", "fp4_values_changed",
              "e8m0_tensors", "e8m0_tensors_compared", "e8m0_scales", "e8m0_scales_up", "e8m0_scales_down")
FRAC_KEYS = tuple(key for _field, key, *_ in _MEASURES)
INDEX_FILE = "model.safetensors.index.json"
MAX_WORKERS = 8  # comparison threads of one measurement (numpy releases the GIL)
# how long the end of an upload waits for a measurement still running before the release goes
# out with it pending: never (tests raise it)
UPLOAD_WAIT_S = 0.0
# how long the settlement of a published release's copies waits for its pending measurement
# (after LATEST, on the background releaser): then it is stopped and reports LATE
SETTLE_WAIT_S = 600.0
# a measurement held in a pending copy (Measurement.hold): .flips-<tag>.held names its host and
# process, .done is its outcome, .stop asks it to stop, .claimed-<id> is a settlement waiting on it
HELD_PREFIX = ".flips-"
_HELD, _DONE, _STOP = ".held", ".done", ".stop"
HELD_POLL_S = 0.25  # how often a settlement looks for the outcome of a held measurement

# A byte with each zero nibble's sign dropped (0x8 -> 0x0): two codes are the same value on
# the same scale exactly when their canonical nibbles are equal.
_CANON = np.array([(lo if lo != 8 else 0) | ((hi if hi != 8 else 0) << 4)
                   for hi in range(16) for lo in range(16)], dtype=np.uint8)
_NIBBLES = np.array([int(bool(b & 0x0F)) + int(bool(b & 0xF0)) for b in range(256)], dtype=np.uint8)
# An E2M1 code's value is sign x magnitude, magnitude 0, .5, 1, 1.5, 2, 3, 4, 6 (code & 7),
# so 2 x magnitude = odd x 2^k with odd in (1, 3): the element's value with scale byte s is
# sign x odd x 2^(k + s - 128). _VALUE_KEY[code] packs (k, sign, odd) so that adding s << 3
# gives one integer a value (k + s, sign and odd each have their own bits); -1 marks a zero.
_ODD = (0, 1, 1, 3, 1, 3, 1, 3)
_POW = (0, 0, 1, 0, 2, 1, 3, 2)
_VALUE_KEY = np.array([((_POW[c & 7] << 3) | ((c >> 3) << 2) | _ODD[c & 7]) if c & 7 else -1 for c in range(16)],
                      dtype=np.int16)


def mxfp4_kind(name: str, dtype: Any) -> str | None:
    """:data:`FP4` for packed FP4 codes, :data:`E8M0` for E8M0 scales, None for any other
    tensor. Both are uint8 (``dtype``: a torch or numpy dtype, or a safetensors dtype name)."""
    if str(dtype).rsplit(".", 1)[-1].lower() not in ("uint8", "u8"):
        return None
    if name.endswith(FP4_SUFFIX):
        return FP4
    if name.endswith(E8M0_SUFFIX):
        return E8M0
    return None


def scale_name(packed_name: str) -> str:
    """The E8M0 scale tensor of a packed FP4 tensor."""
    return packed_name[: -len(FP4_SUFFIX)] + E8M0_SUFFIX


def _flat(value: Any) -> np.ndarray:
    array = value if isinstance(value, np.ndarray) else value.detach().cpu().numpy()
    return np.ascontiguousarray(array).reshape(-1)


def _differing(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The parts of ``a`` and ``b`` that differ, as rows of their bytes (``a``'s, ``b``'s)
    and each row's block: the 8-byte words that differ (a word lies in one block of 16
    bytes) or, for a size that is no multiple of 8, the bytes that differ. A byte equal
    on both sides adds no change to a row."""
    if a.size % 8 == 0 and a.size:
        av, bv = a.view(np.uint64), b.view(np.uint64)
        words = np.flatnonzero(av != bv)
        return (av[words].view(np.uint8).reshape(-1, 8), bv[words].view(np.uint8).reshape(-1, 8),
                words // (BLOCK_BYTES // 8))
    idx = np.flatnonzero(a != b)
    return a[idx].reshape(-1, 1), b[idx].reshape(-1, 1), idx // BLOCK_BYTES


def _decoded_changes(a: np.ndarray, b: np.ndarray, sa: np.ndarray, sb: np.ndarray, blocks: np.ndarray) -> int:
    """The elements of ``blocks`` whose decoded value differs (+0 equals -0)."""
    pa, pb = a.reshape(-1, BLOCK_BYTES)[blocks], b.reshape(-1, BLOCK_BYTES)[blocks]
    ka, kb = (sa[blocks].astype(np.int16) << 3)[:, None], (sb[blocks].astype(np.int16) << 3)[:, None]
    changed = 0
    for high in (False, True):
        na, nb = _VALUE_KEY[pa >> 4 if high else pa & 0x0F], _VALUE_KEY[pb >> 4 if high else pb & 0x0F]
        changed += int(np.count_nonzero(np.where(na < 0, np.int16(-1), na + ka)
                                        != np.where(nb < 0, np.int16(-1), nb + kb)))
    return changed


def compare_weight(new_packed: Any, old_packed: Any, new_scale: Any = None, old_scale: Any = None) -> dict[str, int]:
    """The changes of one packed FP4 tensor against its previous copy (same shape):
    ``codes`` / ``codes_changed`` / ``zero_sign`` (module doc) and, given both scales of
    one scale a block of 32 elements of a row, ``values`` / ``values_changed`` and the
    scales' ``scales`` / ``up`` / ``down``. Only the differing words are looked at; in a
    block whose scale did not change a value changed exactly when its canonical code did,
    the blocks whose scale changed are decoded."""
    a, b = _flat(new_packed), _flat(old_packed)
    na, nb, rows = _differing(a, b)
    raw = int(_NIBBLES[na ^ nb].sum(dtype=np.int64))
    canon = _NIBBLES[_CANON[na] ^ _CANON[nb]].sum(axis=1, dtype=np.int64)  # a row's canonical code changes
    codes_changed = int(canon.sum())
    out = {"codes": 2 * int(a.size), "codes_changed": codes_changed, "zero_sign": raw - codes_changed}
    if new_scale is None or old_scale is None:
        return out
    sa, sb = _flat(new_scale), _flat(old_scale)
    if sa.size != sb.size or a.size != sa.size * BLOCK_BYTES or np.shape(new_packed)[:-1] != np.shape(new_scale)[:-1]:
        return out  # not one scale a block of a row: the codes only
    moved = sa != sb
    out.update(scales=int(sa.size), up=int(np.count_nonzero(sa > sb)), down=int(np.count_nonzero(sa < sb)),
               values=2 * int(a.size))
    if not moved.any():
        out["values_changed"] = codes_changed
        return out
    out["values_changed"] = (int(canon[~moved[rows]].sum())
                             + _decoded_changes(a, b, sa, sb, np.flatnonzero(moved)))
    return out


def compare_scales(new_scale: Any, old_scale: Any) -> dict[str, int]:
    """``scales`` / ``up`` / ``down`` of an E8M0 scale tensor against its previous copy."""
    sa, sb = _flat(new_scale), _flat(old_scale)
    return {"scales": int(sa.size), "up": int(np.count_nonzero(sa > sb)), "down": int(np.count_nonzero(sa < sb))}


class FlipTally:
    """One node's counts (module doc): a census of its MXFP4 tensors or a measurement."""

    def __init__(self) -> None:
        self.counts = {key: 0 for key in COUNT_KEYS}
        self.fracs: dict[str, list[float]] = {key: [] for key in FRAC_KEYS}
        self.seconds = 0.0
        self.errors = 0

    def census(self, name: str, dtype: Any) -> None:
        kind = mxfp4_kind(name, dtype)
        if kind is not None:
            self.counts[f"{kind}_tensors"] += 1

    def add_weight(self, codes: Mapping[str, int] | None, scales: Mapping[str, int] | None) -> None:
        """One compared packed tensor (:func:`compare_weight`) and / or scale tensor
        (its ``scales`` / ``up`` / ``down``)."""
        c = self.counts
        if codes is not None:
            c["fp4_tensors_compared"] += 1
            c["fp4_codes"] += codes["codes"]
            c["fp4_codes_changed"] += codes["codes_changed"]
            c["fp4_zero_sign_flips"] += codes["zero_sign"]
            if codes["codes"]:
                self.fracs["code"].append(codes["codes_changed"] / codes["codes"])
            if "values_changed" in codes:
                c["fp4_value_tensors_compared"] += 1
                c["fp4_values"] += codes["values"]
                c["fp4_values_changed"] += codes["values_changed"]
                if codes["values"]:
                    self.fracs["value"].append(codes["values_changed"] / codes["values"])
        if scales is not None:
            c["e8m0_tensors_compared"] += 1
            c["e8m0_scales"] += scales["scales"]
            c["e8m0_scales_up"] += scales["up"]
            c["e8m0_scales_down"] += scales["down"]
            if scales["scales"]:
                self.fracs["up"].append(scales["up"] / scales["scales"])
                self.fracs["down"].append(scales["down"] / scales["scales"])

    def report(self) -> dict[str, Any]:
        """The node's counts, JSON-friendly (:func:`merge_reports` reads them)."""
        return {"counts": dict(self.counts), "fracs": {k: list(v) for k, v in self.fracs.items()},
                "seconds": round(self.seconds, 3), "errors": self.errors}


def census_tensors(tensors: Mapping[str, Any]) -> dict[str, Any]:
    """The census report of tensors in memory (names and dtypes only)."""
    tally = FlipTally()
    for name, tensor in tensors.items():
        tally.census(name, getattr(tensor, "dtype", None))
    return tally.report()


def census_files(directory: str | os.PathLike[str], names: Iterable[str] | None = None) -> dict[str, Any]:
    """The census report of safetensors files in ``directory`` (``names``, default every
    ``*.safetensors``), read from their headers only."""
    from safetensors import safe_open

    tally, directory = FlipTally(), Path(directory)
    paths = sorted(directory.glob("*.safetensors")) if names is None else \
        [directory / n for n in sorted(names) if n.endswith(".safetensors")]
    for path in paths:
        with safe_open(str(path), framework="np") as f:
            for name in f.keys():
                tally.census(name, f.get_slice(name).get_dtype())
    return tally.report()


def _compared(counts: Mapping[str, Any]) -> bool:
    return bool(counts.get("fp4_tensors_compared") or counts.get("e8m0_tensors_compared"))


def merge_reports(reports: Iterable[Mapping[str, Any] | None]) -> dict[str, Any] | None:
    """One report of censuses and measurements (None rows: ranks that wrote nothing);
    None when no row counted an MXFP4 tensor. ``nodes_compared``: rows that compared
    something (one a node's measurement)."""
    rows = [r for r in reports if r]
    out: dict[str, Any] = {"counts": {key: 0 for key in COUNT_KEYS}, "fracs": {key: [] for key in FRAC_KEYS},
                           "seconds": 0.0, "errors": 0, "nodes_compared": 0}
    for row in rows:
        counts = row.get("counts") or {}
        for key in COUNT_KEYS:
            out["counts"][key] += int(counts.get(key) or 0)
        for key in FRAC_KEYS:
            out["fracs"][key].extend(float(x) for x in (row.get("fracs") or {}).get(key, ()))
        out["seconds"] = max(out["seconds"], float(row.get("seconds") or 0.0))  # the nodes run side by side
        out["errors"] += int(row.get("errors") or 0)
        out["nodes_compared"] += int(_compared(counts))
    if not has_mxfp4(out):
        return None
    return out


def quantile(values: Iterable[float], q: float) -> float | None:
    """The ``q`` quantile (0..1) of ``values``, linear between the closest ranks (numpy's
    default); None for no value."""
    xs = sorted(values)
    if not xs:
        return None
    pos = (len(xs) - 1) * float(q)
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _num(value: float | None) -> float | None:
    return None if value is None else float(f"{value:.6g}")


def event_fields(report: Mapping[str, Any] | None, *, baseline_seq: int | None = None,
                 status: str | None = None, nodes: int = 1) -> dict[str, Any]:
    """The ``rl_policy_released`` (and :data:`FLIPS_EVENT`) fields of a merged report
    (module doc); {} without MXFP4. ``status``: :data:`PENDING`, :data:`LATE`,
    :data:`ERROR` or :data:`OFF` leave every fraction None; otherwise :data:`MEASURED` or
    :data:`NO_BASELINE` from what was compared. ``nodes``: the writing nodes."""
    if not has_mxfp4(report):
        return {}
    counts, out = report["counts"], {}
    measured = status not in _MISSING and _compared(counts)
    for field, key, changed, total in _MEASURES:
        out[field] = _num(counts[changed] / counts[total]) if measured and counts[total] else None
        out[f"{field}_p50"] = _num(quantile(report["fracs"][key], 0.5)) if measured else None
        out[f"{field}_p99"] = _num(quantile(report["fracs"][key], 0.99)) if measured else None
    out[MEASURE_FIELD] = status if status in _MISSING else (MEASURED if measured else NO_BASELINE)
    out[COUNTS_FIELD] = {**{key: int(counts[key]) for key in COUNT_KEYS},
                         "nodes": int(nodes), "nodes_compared": report.get("nodes_compared", 0),
                         "baseline_seq": baseline_seq if measured else None,
                         "measure_s": report.get("seconds"), "errors": report.get("errors", 0)}
    return out


def has_mxfp4(report: Mapping[str, Any] | None) -> bool:
    counts = (report or {}).get("counts") or {}
    return bool(counts.get("fp4_tensors") or counts.get("e8m0_tensors"))


def tensor_files(directory: str | os.PathLike[str]) -> dict[str, Path]:
    """{tensor: file} of the safetensors files of ``directory`` (its index when it has
    one, else every file's header)."""
    from safetensors import safe_open

    directory = Path(directory)
    index = directory / INDEX_FILE
    if index.is_file():
        try:
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            out = {str(name): directory / str(file) for name, file in weight_map.items()}
            if all(p.is_file() for p in set(out.values())):
                return out
        except (OSError, ValueError, KeyError, TypeError):
            pass
    out = {}
    for path in sorted(directory.glob("*.safetensors")):
        with safe_open(str(path), framework="np") as f:
            out.update({name: path for name in f.keys()})
    return out


def _read(files: Mapping[str, Path], name: str | None) -> np.ndarray | None:
    """Tensor ``name`` of the safetensors file ``files`` names for it (None: none). Each
    read opens the file for itself: no file stays mapped while the measurement runs."""
    from safetensors import safe_open

    path = None if name is None else files.get(name)
    if path is None:
        return None
    with safe_open(str(path), framework="np") as f:
        return f.get_tensor(name)


def _yield_cpu() -> None:
    """A comparison thread runs at the lowest priority (nice 19), so the trainer and the
    upload on the node always come first. Linux only: there a thread id names that
    thread alone."""
    if sys.platform.startswith("linux"):
        try:
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 19)
        except OSError:
            pass


def measure_files(new: str | os.PathLike[str], old: str | os.PathLike[str], names: Iterable[str] | None = None,
                  *, cancel: threading.Event | None = None, workers: int | None = None) -> dict[str, Any]:
    """The measurement report (module doc) of the MXFP4 tensors of the safetensors files
    ``names`` in ``new`` (default every one) against the same tensors in ``old``: one
    task per packed tensor (with its scale when the scale is in the same file) or lone
    scale tensor, on up to ``workers`` threads (at the lowest CPU priority), at most two
    tasks a thread in flight. ``cancel``: stop between tasks (the report then counts what
    finished)."""
    from safetensors import safe_open

    new, started, tally = Path(new), time.perf_counter(), FlipTally()
    olds = tensor_files(old)
    paths = sorted(new.glob("*.safetensors")) if names is None else \
        [new / n for n in sorted(names) if n.endswith(".safetensors")]
    jobs: list[tuple[str, str | None]] = []  # (packed or lone scale, its scale)
    news: dict[str, Path] = {}
    for path in paths:
        with safe_open(str(path), framework="np") as f:
            kinds = {n: mxfp4_kind(n, f.get_slice(n).get_dtype()) for n in f.keys()}
        packed = [n for n, k in kinds.items() if k == FP4]
        paired = {scale_name(n) for n in packed if kinds.get(scale_name(n)) == E8M0}
        jobs += [(n, scale_name(n) if scale_name(n) in paired else None) for n in packed]
        jobs += [(n, None) for n, k in kinds.items() if k == E8M0 and n not in paired]
        news.update({n: path for n, k in kinds.items() if k is not None})

    def same(name: str | None) -> tuple[Any, Any]:
        """(new, previous) of a tensor; (None, None) without a previous copy of its shape."""
        prev = _read(olds, name)
        if prev is None:
            return None, None
        cur = _read(news, name)
        return (cur, prev) if tuple(cur.shape) == tuple(prev.shape) else (None, None)

    def task(name: str, scale: str | None) -> tuple[Any, Any]:
        if name.endswith(E8M0_SUFFIX):  # a lone scale
            cur_s, prev_s = same(name)
            return None, (None if prev_s is None else compare_scales(cur_s, prev_s))
        (cur, prev), (cur_s, prev_s) = same(name), same(scale)
        if prev is None:
            return None, (None if prev_s is None else compare_scales(cur_s, prev_s))
        codes = compare_weight(cur, prev, cur_s, prev_s)
        if "scales" in codes:
            return codes, {k: codes[k] for k in ("scales", "up", "down")}
        return codes, (None if prev_s is None else compare_scales(cur_s, prev_s))

    workers = max(1, min(int(workers or MAX_WORKERS), MAX_WORKERS, os.cpu_count() or 1))
    with ThreadPoolExecutor(workers, thread_name_prefix="yeto-release-flips", initializer=_yield_cpu) as pool:
        pending, todo = set(), iter(jobs)
        while True:
            while len(pending) < 2 * workers and not (cancel is not None and cancel.is_set()):
                job = next(todo, None)
                if job is None:
                    break
                pending.add(pool.submit(task, *job))
            if not pending:
                break
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                try:
                    tally.add_weight(*future.result())
                except Exception:  # noqa: BLE001 - a copy that cannot be read is not compared
                    tally.errors += 1
    tally.seconds = time.perf_counter() - started
    return tally.report()


def _write_json(path: Path, value: Any) -> None:
    """``value`` as ``path``, whole or not at all (another process may be reading it)."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(value), encoding="utf-8")
    os.replace(tmp, path)


class _Stop:
    """A measurement's stop flag: set in this process, or, once the measurement is held in
    its pending copy, by a stop file another process writes there or by that copy going
    away (promoted or removed)."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._watched: tuple[Path, Path] | None = None  # (pending copy, stop file), set at once

    def watch(self, copy: Path, stop_file: Path) -> None:
        self._watched = (copy, stop_file)

    def set(self) -> None:
        self._event.set()

    def is_set(self) -> bool:
        if self._event.is_set():
            return True
        watched = self._watched
        return watched is not None and (not watched[0].is_dir() or watched[1].exists())


class Measurement:
    """:func:`measure_files` on a thread beside an upload (module doc). :meth:`poll` waits at
    most as long as it is asked, :meth:`wait` stops the measurement past its limit
    (:data:`LATE`), :meth:`stop` at once. ``holder``: the pending copy the measurement can
    be held in once its upload ended (:meth:`hold`, a node's measurement)."""

    def __init__(self, new: str | os.PathLike[str], old: str | os.PathLike[str],
                 names: Iterable[str] | None = None, *, holder: str | os.PathLike[str] | None = None) -> None:
        self.cancel = _Stop()
        self._report: dict[str, Any] | None = None
        self._error: BaseException | None = None
        self._holder = None if holder is None else Path(holder)
        self._lock = threading.Lock()
        self._ended = False
        self._outcome_file: Path | None = None
        names = None if names is None else list(names)

        def run() -> None:
            try:
                self._report = measure_files(new, old, names, cancel=self.cancel)
            except BaseException as error:  # noqa: BLE001 - reported as ERROR, never raised
                self._error = error
            with self._lock:
                self._ended, outcome_file = True, self._outcome_file
            if outcome_file is not None:
                self._write_outcome(outcome_file)

        self._thread = threading.Thread(target=run, name="yeto-release-measure", daemon=True)
        self._thread.start()

    def outcome(self) -> tuple[str, dict[str, Any] | None, str | None]:
        """``(status, report, error)`` of a measurement that ended: :data:`MEASURED` and the
        report, or :data:`ERROR` and why."""
        if self._error is not None:
            return ERROR, None, f"{type(self._error).__name__}: {self._error}"
        return MEASURED, self._report, None

    def poll(self, timeout: float = 0.0) -> tuple[str, dict[str, Any] | None, str | None] | None:
        """:meth:`outcome` once the measurement ended, waiting at most ``timeout`` seconds for
        it; None while it runs (it goes on)."""
        self._thread.join(max(0.0, float(timeout)))
        return None if self._thread.is_alive() else self.outcome()

    def wait(self, timeout: float) -> tuple[str, dict[str, Any] | None, str | None]:
        """:meth:`poll` for up to ``timeout`` seconds; still running then, it is stopped and
        :data:`LATE`."""
        got = self.poll(timeout)
        if got is None:
            self.stop()
            return LATE, None, None
        return got

    def stop(self) -> None:
        """Stop between two tensors (the report counts what finished; nobody reads it)."""
        self.cancel.set()

    def hold(self) -> None:
        """The upload ended first: mark the measurement in its pending copy (``holder``), with
        this host and process, for whichever process settles that copy (:func:`join_held`).
        Its outcome goes to a file there once it ends; it stops when that process asks or the
        copy goes."""
        holder = self._holder
        if holder is None:
            raise ValueError("a measurement without a pending copy cannot be held")
        tag = re.sub(r"[^\w-]", "_", f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:8]}")
        self.cancel.watch(holder, holder / f"{HELD_PREFIX}{tag}{_STOP}")
        _write_json(holder / f"{HELD_PREFIX}{tag}{_HELD}", {"host": socket.gethostname(), "pid": os.getpid()})
        with self._lock:
            self._outcome_file = outcome_file = holder / f"{HELD_PREFIX}{tag}{_DONE}"
            ended = self._ended
        if ended:  # ended between the end of the upload and here
            self._write_outcome(outcome_file)

    def _write_outcome(self, path: Path) -> None:
        if self.cancel.is_set():
            return  # stopped (or its copy is gone): nobody waits for it
        status, report, error = self.outcome()
        try:
            _write_json(path, {"status": status, "report": report, **({"error": error} if error else {})})
        except OSError:
            pass  # the copy went meanwhile


def start_measure(new: str | os.PathLike[str], old: str | os.PathLike[str] | None,
                  names: Iterable[str] | None = None, *,
                  holder: str | os.PathLike[str] | None = None) -> Measurement | None:
    """A :class:`Measurement` of ``new`` against the baseline directory ``old``; None
    without one (nothing to compare against). ``holder``: :class:`Measurement`."""
    if old is None or not Path(old).is_dir():
        return None
    return Measurement(new, old, names, holder=holder)


def _alive(pid: Any) -> bool:
    """Whether process ``pid`` of this host still runs (unknown: yes)."""
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except (OSError, TypeError, ValueError):
        return True
    return True


def _read_outcome(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) and value.get("status") else None


def join_held(copy: str | os.PathLike[str], wait_s: float | None, *,
              poll_s: float | None = None) -> list[dict[str, Any]]:
    """Before a node's pending copy ``copy`` is promoted or removed: the outcome
    (``{"status", "report"[, "error"]}``) of each measurement held in it
    (:meth:`Measurement.hold`, by any process of this node or of another node that shares
    the directory), each claimed by one caller only. ``wait_s``: how long to wait for
    those still running, all together; past it each is stopped and reports :data:`LATE`.
    None (nothing was published): each is stopped at once and nothing is reported. One
    whose process on this host is gone without an outcome reports :data:`ERROR`."""
    copy = Path(copy)
    if not copy.is_dir():
        return []
    deadline = None if wait_s is None else time.monotonic() + max(0.0, float(wait_s))
    poll_s = HELD_POLL_S if poll_s is None else float(poll_s)
    host, out = socket.gethostname(), []
    for marker in sorted(copy.glob(f"{HELD_PREFIX}*{_HELD}")):
        tag = marker.name[len(HELD_PREFIX):-len(_HELD)]
        claim = copy / f"{HELD_PREFIX}{tag}.claimed-{uuid.uuid4().hex[:8]}"
        try:
            os.rename(marker, claim)
        except OSError:
            continue  # another settlement has it
        try:
            info = json.loads(claim.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            info = {}
        done, outcome = copy / f"{HELD_PREFIX}{tag}{_DONE}", None
        while deadline is not None:
            outcome = _read_outcome(done)
            if outcome is not None:
                break
            if isinstance(info, dict) and info.get("host") == host and not _alive(info.get("pid")):
                outcome = _read_outcome(done) or {
                    "status": ERROR, "report": None,
                    "error": f"the process measuring it (pid {info.get('pid')}) ended without a result"}
                break
            left = deadline - time.monotonic()
            if left <= 0:
                break
            time.sleep(min(poll_s, left))
        if outcome is None:
            try:
                (copy / f"{HELD_PREFIX}{tag}{_STOP}").touch()  # stays: the measurement stops on it
            except OSError:
                pass
            if deadline is not None:
                outcome = {"status": LATE, "report": None}
        claim.unlink(missing_ok=True)
        done.unlink(missing_ok=True)
        if outcome is not None:
            out.append(outcome)
    return out


def clear_held(directory: str | os.PathLike[str]) -> None:
    """Remove what held measurements left in ``directory`` (a promoted copy)."""
    directory = Path(directory)
    if directory.is_dir():
        for path in directory.glob(f"{HELD_PREFIX}*"):
            if path.is_file():
                path.unlink(missing_ok=True)


__all__ = ["COUNTS_FIELD", "COUNT_KEYS", "E8M0", "E8M0_DOWN_FRAC", "E8M0_UP_FRAC", "ERROR", "FLIPS_EVENT",
           "FLIP_FIELDS", "FP4", "FP4_CODE_FRAC", "FP4_VALUE_FRAC", "LATE", "MEASURED", "MEASURE_FIELD", "NO_BASELINE",
           "OFF", "PENDING", "FlipTally", "Measurement", "census_files", "census_tensors", "clear_held",
           "compare_scales", "compare_weight", "event_fields", "has_mxfp4", "join_held", "measure_files",
           "merge_reports", "mxfp4_kind", "quantile", "scale_name", "start_measure", "tensor_files"]
