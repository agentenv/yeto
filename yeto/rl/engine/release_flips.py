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
projection). :class:`FlipTally` counts on one node (a writer of ``release_nodes``, or the
driver of a single-writer release with :func:`directory_flips`); :func:`merge_reports`
joins the nodes' reports and :func:`event_fields` names what ``rl_policy_released``
carries: :data:`FLIP_FIELDS` and the counts in ``mxfp4_flips``. Nothing compared (the
first release, or no node held a previous copy): every fraction is None, never 0. A
release without MXFP4 tensors gets no field at all.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

FP4 = "fp4"
E8M0 = "e8m0"
KINDS = (FP4, E8M0)
FP4_SUFFIX = ".weight_packed"
E8M0_SUFFIX = ".weight_scale"
BLOCK = 32  # elements a scale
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
# the counts of a report (and of ``mxfp4_flips``); fp4_zero_sign_flips: the 0x0 <-> 0x8
# flips fp4_codes_changed leaves out (they explain the size of a delta, not a policy change)
COUNT_KEYS = ("fp4_tensors", "fp4_tensors_compared", "fp4_codes", "fp4_codes_changed", "fp4_zero_sign_flips",
              "fp4_value_tensors_compared", "fp4_values", "fp4_values_changed",
              "e8m0_tensors", "e8m0_tensors_compared", "e8m0_scales", "e8m0_scales_up", "e8m0_scales_down")
FRAC_KEYS = tuple(key for _field, key, *_ in _MEASURES)
INDEX_FILE = "model.safetensors.index.json"

# An E2M1 code's value is sign x magnitude, magnitude 0, .5, 1, 1.5, 2, 3, 4, 6 (code & 7),
# so 2 x magnitude = odd x 2^k with odd in (1, 3): the element's value with scale byte s is
# sign x odd x 2^(k + s - 128). _VALUE_KEY[code] packs (k, sign, odd) so that adding s << 3
# gives one integer a value (k + s, sign and odd each have their own bits); -1 marks a zero.
_ODD = (0, 1, 1, 3, 1, 3, 1, 3)
_POW = (0, 0, 1, 0, 2, 1, 3, 2)
_VALUE_KEY = np.array([((_POW[c & 7] << 3) | ((c >> 3) << 2) | _ODD[c & 7]) if c & 7 else -1 for c in range(16)],
                      dtype=np.int16)
_CHUNK_BLOCKS = 1 << 16  # blocks a step of the value comparison (bounded temporaries)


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


def _array(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    return value.detach().cpu().numpy()  # a torch tensor (uint8: numpy holds it as is)


def _flat(value: Any) -> np.ndarray:
    return np.ascontiguousarray(_array(value)).reshape(-1)


def code_changes(new: Any, old: Any) -> tuple[int, int, int]:
    """``(changed, zero sign flips, total)`` FP4 codes of packed ``new`` against ``old``
    (same shape): a changed code differs and is not a 0x0 <-> 0x8 flip of a zero, which
    the second count holds."""
    a, b = _flat(new), _flat(old)
    x = np.bitwise_xor(a, b)
    changed = zero_sign = 0
    for na, nb, nx in ((a & 0x0F, b & 0x0F, x & 0x0F), (a >> 4, b >> 4, x >> 4)):
        differs = nx != 0
        zero = differs & ((na & 7) == 0) & ((nb & 7) == 0)  # both zeros: only the sign differs
        changed += int(np.count_nonzero(differs)) - int(np.count_nonzero(zero))
        zero_sign += int(np.count_nonzero(zero))
    return changed, zero_sign, 2 * int(a.size)


def scale_changes(new: Any, old: Any) -> tuple[int, int, int]:
    """``(up, down, total)`` E8M0 scales of ``new`` against ``old`` (same shape)."""
    a, b = _flat(new), _flat(old)
    return int(np.count_nonzero(a > b)), int(np.count_nonzero(a < b)), int(a.size)


def _blocks(packed: Any, scale: Any) -> tuple[np.ndarray, np.ndarray] | None:
    """``packed`` as ``[blocks, 16]`` bytes and ``scale`` as ``[blocks, 1]``; None when
    their shapes are not one scale a block of 32 elements of a row."""
    p, s = np.ascontiguousarray(_array(packed)), np.ascontiguousarray(_array(scale))
    if p.ndim < 1 or p.shape[:-1] != s.shape[:-1] or p.shape[-1] != s.shape[-1] * (BLOCK // 2):
        return None
    return p.reshape(-1, BLOCK // 2), s.reshape(-1, 1)


def value_changes(new_packed: Any, new_scale: Any, old_packed: Any, old_scale: Any) -> tuple[int, int] | None:
    """``(changed, total)`` elements whose decoded value differs (+0 equals -0); None when
    the four tensors are not one MXFP4 weight and its previous copy."""
    new, old = _blocks(new_packed, new_scale), _blocks(old_packed, old_scale)
    if new is None or old is None or new[0].shape != old[0].shape:
        return None
    def keys(packed: np.ndarray, scale: np.ndarray, high: bool) -> np.ndarray:
        key = _VALUE_KEY[packed >> 4 if high else packed & 0x0F]
        return np.where(key < 0, np.int16(-1), key + (scale.astype(np.int16) << 3))

    changed = 0
    for start in range(0, new[0].shape[0], _CHUNK_BLOCKS):
        part = slice(start, start + _CHUNK_BLOCKS)
        for high in (False, True):
            changed += int(np.count_nonzero(keys(new[0][part], new[1][part], high)
                                            != keys(old[0][part], old[1][part], high)))
    return changed, 2 * int(new[0].size)


class FlipTally:
    """The flips of the MXFP4 tensors one node wrote (module doc)."""

    def __init__(self) -> None:
        self.counts = {key: 0 for key in COUNT_KEYS}
        self.fracs: dict[str, list[float]] = {key: [] for key in FRAC_KEYS}
        self.seconds = 0.0
        self.errors = 0

    def add_file(self, tensors: Mapping[str, Any], previous: Callable[[str], Any | None] | None = None) -> None:
        """The tensors of one written file (any; its MXFP4 tensors are counted).
        ``previous(name)``: the previous release's copy of a tensor, or None (None
        ``previous``: nothing to compare against). A copy that cannot be read, or of
        another shape, is not compared; a packed tensor's value needs its scale in the
        same file."""
        found = {name: kind for name, tensor in tensors.items()
                 if (kind := mxfp4_kind(name, getattr(tensor, "dtype", None))) is not None}
        if not found:
            return
        started, olds = time.perf_counter(), {}

        def old(name: str) -> Any | None:
            if previous is None:
                return None
            if name not in olds:
                try:
                    olds[name] = previous(name)
                except Exception:  # noqa: BLE001 - a copy that cannot be read is not compared
                    self.errors += 1
                    olds[name] = None
                if olds[name] is not None and tuple(olds[name].shape) != tuple(tensors[name].shape):
                    olds[name] = None
            return olds[name]

        for name, kind in found.items():
            try:
                if kind == FP4:
                    self._packed(name, tensors, old)
                else:
                    self._scale(name, tensors[name], old(name))
            except Exception:  # noqa: BLE001 - a measurement never fails an export
                self.errors += 1
        self.seconds += time.perf_counter() - started

    def _packed(self, name: str, tensors: Mapping[str, Any], old: Callable[[str], Any | None]) -> None:
        c = self.counts
        c["fp4_tensors"] += 1
        previous = old(name)
        if previous is None:
            return
        changed, zero_sign, total = code_changes(tensors[name], previous)
        c["fp4_tensors_compared"] += 1
        c["fp4_codes"] += total
        c["fp4_codes_changed"] += changed
        c["fp4_zero_sign_flips"] += zero_sign
        if total:
            self.fracs["code"].append(changed / total)
        scale = scale_name(name)
        if scale not in tensors or old(scale) is None:
            return
        values = value_changes(tensors[name], tensors[scale], previous, old(scale))
        if values is None:
            return
        changed, total = values
        c["fp4_value_tensors_compared"] += 1
        c["fp4_values"] += total
        c["fp4_values_changed"] += changed
        if total:
            self.fracs["value"].append(changed / total)

    def _scale(self, name: str, new: Any, previous: Any | None) -> None:
        c = self.counts
        c["e8m0_tensors"] += 1
        if previous is None:
            return
        up, down, total = scale_changes(new, previous)
        c["e8m0_tensors_compared"] += 1
        c["e8m0_scales"] += total
        c["e8m0_scales_up"] += up
        c["e8m0_scales_down"] += down
        if total:
            self.fracs["up"].append(up / total)
            self.fracs["down"].append(down / total)

    def report(self) -> dict[str, Any]:
        """The node's counts, JSON-friendly (:func:`merge_reports` reads them)."""
        return {"counts": dict(self.counts), "fracs": {k: list(v) for k, v in self.fracs.items()},
                "seconds": round(self.seconds, 3), "errors": self.errors}


def _compared(counts: Mapping[str, Any]) -> bool:
    return bool(counts.get("fp4_tensors_compared") or counts.get("e8m0_tensors_compared"))


def merge_reports(reports: Iterable[Mapping[str, Any] | None]) -> dict[str, Any] | None:
    """One report of every node's :meth:`FlipTally.report` (None rows: ranks that wrote
    nothing); None when no node wrote an MXFP4 tensor."""
    rows = [r for r in reports if r]
    out: dict[str, Any] = {"counts": {key: 0 for key in COUNT_KEYS}, "fracs": {key: [] for key in FRAC_KEYS},
                           "seconds": 0.0, "errors": 0, "nodes": len(rows), "nodes_compared": 0}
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


def event_fields(report: Mapping[str, Any] | None, *, baseline_seq: int | None = None) -> dict[str, Any]:
    """The ``rl_policy_released`` fields of a merged report (module doc); {} without MXFP4."""
    if not has_mxfp4(report):
        return {}
    counts, out = report["counts"], {}
    for field, key, changed, total in _MEASURES:
        out[field] = _num(counts[changed] / counts[total]) if counts[total] else None
        out[f"{field}_p50"] = _num(quantile(report["fracs"][key], 0.5))
        out[f"{field}_p99"] = _num(quantile(report["fracs"][key], 0.99))
    out[COUNTS_FIELD] = {**{key: int(counts[key]) for key in COUNT_KEYS},
                         "nodes": report.get("nodes", 1), "nodes_compared": report.get("nodes_compared", 0),
                         "baseline_seq": baseline_seq if _compared(counts) else None,
                         "measure_s": report.get("seconds"), "errors": report.get("errors", 0)}
    return out


def has_mxfp4(report: Mapping[str, Any] | None) -> bool:
    counts = (report or {}).get("counts") or {}
    return bool(counts.get("fp4_tensors") or counts.get("e8m0_tensors"))


def _tensor_files(directory: Path) -> dict[str, Path]:
    """{tensor: file} of the safetensors files of ``directory`` (the index when it has one)."""
    index = directory / INDEX_FILE
    if index.is_file():
        try:
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            return {str(name): directory / str(file) for name, file in weight_map.items()}
        except (OSError, ValueError, KeyError, TypeError):
            pass
    from safetensors import safe_open

    out: dict[str, Path] = {}
    for path in sorted(directory.glob("*.safetensors")):
        with safe_open(str(path), framework="np") as f:
            out.update({name: path for name in f.keys()})
    return out


def directory_flips(new: str | Path, old: str | Path | None) -> dict[str, Any]:
    """The :meth:`FlipTally.report` of the MXFP4 tensors of the release in ``new`` against
    the same tensors in ``old`` (None: count only), read from their safetensors files: a
    release written by one node (``release_baseline``)."""
    from contextlib import ExitStack

    from safetensors import safe_open

    new, tally, started = Path(new), FlipTally(), time.perf_counter()
    old_files = _tensor_files(Path(old)) if old is not None and Path(old).is_dir() else {}
    with ExitStack() as stack:
        opened: dict[Path, Any] = {}

        def previous(name: str) -> Any | None:
            source = old_files.get(name)
            if source is None or not source.is_file():
                return None
            if source not in opened:
                opened[source] = stack.enter_context(safe_open(str(source), framework="np"))
            return opened[source].get_tensor(name)

        for path in sorted(new.glob("*.safetensors")):
            with safe_open(str(path), framework="np") as f:
                names = [n for n in f.keys() if mxfp4_kind(n, f.get_slice(n).get_dtype()) is not None]
                if names:
                    tally.add_file({n: f.get_tensor(n) for n in names}, previous if old_files else None)
    tally.seconds = time.perf_counter() - started
    return tally.report()


__all__ = ["COUNTS_FIELD", "COUNT_KEYS", "E8M0", "E8M0_DOWN_FRAC", "E8M0_UP_FRAC", "FLIP_FIELDS", "FP4",
           "FP4_CODE_FRAC", "FP4_VALUE_FRAC", "FlipTally", "code_changes", "directory_flips", "event_fields",
           "has_mxfp4", "merge_reports", "mxfp4_kind", "quantile", "scale_changes", "scale_name", "value_changes"]
