"""The MXFP4 flips of each release on the dashboard (``rl_policy_released`` fp4_value_changed_frac, ...).

The fold keeps a release's flip fractions with its row (None: a release without them);
the async panel draws them per version under the releases table: the FP4 values line
(the policy change) with its per-tensor p50-p99 band, the codes and E8M0 scale lines
beside it, a 0 row under the log axis, and a version without a measurement as a break
with a dashed column whose hover text says why (``fp4_measure``). A release whose
measurement was still running when it went out takes its fractions from its follow-up
``rl_policy_flips`` (by seq, whatever order the tapes are read in), and shows as pending
until it comes. A run whose releases carry no flip field, or whose measurement is off,
shows no chart."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.test_dashboard_async_grpo import fleet_records, sampler_records, trainer_records
from yeto.dashboard.async_rl import flip_row
from yeto.dashboard.export import export_html, export_view
from yeto.dashboard.reducer import Reducer

T0 = 1_790_000_000.0
SMOKE = Path(__file__).parent / "js" / "dashboard_smoke.js"
FIELDS = ("fp4_value_changed_frac", "fp4_code_changed_frac", "e8m0_scale_up_frac", "e8m0_scale_down_frac")
# version -> (value, code, up, down); None: not measured (v1: no previous release, v4: late)
FLIPS = {1: None, 2: (0.004, 0.03, 0.02, 0.001), 3: (0.006, 0.05, 0.03, 0.002), 4: None,
         5: (0.0, 0.0, 0.0, 0.0), 6: (0.0, 0.0, 0.0, 0.0)}
STATUS = {1: "no_baseline", 4: "late"}


def _fields(version: int, status: str | None = None) -> dict:
    measured = None if status == "off" else FLIPS[version]
    out = {"fp4_measure": status or STATUS.get(version, "measured")}
    for i, field in enumerate(FIELDS):
        v = None if measured is None else measured[i]
        out.update({field: v, f"{field}_p50": None if v is None else v * 0.9,
                    f"{field}_p99": None if v is None else v * 1.6})
    out["mxfp4_flips"] = {"fp4_tensors": 128, "fp4_tensors_compared": 0 if measured is None else 128,
                          "baseline_seq": None if measured is None else version - 1}
    return out


def _reducer(flips: bool, status: str | None = None) -> Reducer:
    recs = trainer_records(0) + trainer_records(1) + sampler_records("nc-a1") + fleet_records()
    if flips:
        for rec in recs:
            if rec["event"] == "rl_policy_released":
                rec.update(_fields(rec["policy_version"], status))
    r = Reducer(run="flips")
    for rec in sorted(recs, key=lambda x: x.get("time_unix", 0)):
        r.feed(rec)
    return r


def _smoke(reducer, tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    out = export_html(reducer, tmp_path / "p.html", generated_at=T0 + 1000)
    res = subprocess.run([node, str(SMOKE), str(out)], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout)["flip"]


def test_flip_row_keeps_the_fractions_and_none_for_unmeasured():
    assert flip_row({"policy_version": 3}) is None
    row = flip_row({"policy_version": 2, **_fields(2)})
    assert (row["value"], row["code"], row["up"], row["down"]) == (0.004, 0.03, 0.02, 0.001)
    assert row["value_p99"] == pytest.approx(0.0064) and row["baseline_seq"] == 1 and row["compared"] == 128
    assert row["status"] == "measured"
    first = flip_row({"policy_version": 1, **_fields(1)})
    assert first["value"] is None and first["value_p50"] is None and first["compared"] == 0
    assert first["status"] == "no_baseline" and flip_row({"policy_version": 4, **_fields(4)})["status"] == "late"


def test_release_rows_carry_the_flips():
    rel = {r["policy_version"]: r for r in export_view(_reducer(True), generated_at=T0 + 1000)["page"]["async"]
           ["releases"]}
    assert rel[1]["flips"]["value"] is None and rel[4]["flips"]["value"] is None
    assert rel[3]["flips"]["value"] == 0.006 and rel[5]["flips"]["value"] == 0.0
    plain = export_view(_reducer(False), generated_at=T0 + 1000)["page"]["async"]["releases"]
    assert plain and not any("flips" in r for r in plain)


def test_the_panel_draws_the_flips_with_breaks(tmp_path):
    flip = _smoke(_reducer(True), tmp_path)
    assert flip["hidden"] is False
    legend = flip["legend"]
    for label in ("FP4 values", "per tensor p50–p99", "FP4 codes (±0 flips not counted)", "E8M0 scales up",
                  "E8M0 scales down", "not measured"):
        assert label in legend
    marks = flip["marks"]
    lines = [m for m in marks if "d" in m and m.get("fill") == "none"]
    values = [m for m in lines if m.get("stroke") == "var(--T)"]
    assert len(values) == 2  # v2-v3 and v5-v6: v4 breaks the line
    assert len([m for m in marks if m.get("fill") == "var(--band)"]) == 2
    missing = [m for m in marks if m.get("stroke-dasharray") == "2 3"]
    assert len(missing) == 2  # v1 and v4
    assert any(m["text"] == "0" for m in marks)  # the 0 row under the log axis
    tips = [m["tip"] for m in marks if m["tip"]]
    assert len(tips) == len(FLIPS)  # one hover column a version
    assert any(t.startswith("v4: not measured (the measurement did not end within its wait after the release (late)")
               for t in tips)
    assert any(t.startswith("v1: not measured (no previous release on the nodes") for t in tips)
    assert any(t.startswith("v3: FP4 values 0.60%") and "against release r2" in t for t in tips)


def _followed_reducer(order: str = "time") -> Reducer:
    """v4 and v6 went out with their measurement still running (pending); v4's rl_policy_flips
    came after it with the counts, v6's has not come yet. ``order``: the records by time, or
    every follow-up first (tapes are not read in time order)."""
    recs = trainer_records(0) + trainer_records(1) + sampler_records("nc-a1") + fleet_records()
    for rec in recs:
        if rec["event"] == "rl_policy_released":
            version = rec["policy_version"]
            rec.update(_fields(version), seq=version)
            if version in (4, 6):
                rec.update({f"{field}{tail}": None for field in FIELDS for tail in ("", "_p50", "_p99")},
                           fp4_measure="pending")
    follow = {"event": "rl_policy_flips", "island_id": 0, "seq": 4, "path": "r4-v4", "policy_version": 4,
              "time_unix": next(r["time_unix"] for r in recs if r["event"] == "rl_policy_released"
                                and r["policy_version"] == 4) + 30, **_fields(4, "measured")}
    follow.update({field: v for field, v in zip(FIELDS, (0.005, 0.04, 0.025, 0.0015))},
                  **{f"{field}_p50": 0.004 for field in FIELDS}, **{f"{field}_p99": 0.008 for field in FIELDS})
    follow["mxfp4_flips"] = {"fp4_tensors": 128, "fp4_tensors_compared": 128, "baseline_seq": 3}
    r = Reducer(run="flips")
    rows = sorted(recs, key=lambda x: x.get("time_unix", 0))
    for rec in ([follow, *rows] if order == "follow_first" else sorted([*rows, follow],
                                                                         key=lambda x: x.get("time_unix", 0))):
        r.feed(rec)
    return r


@pytest.mark.parametrize("order", ["time", "follow_first"])
def test_a_pending_release_reads_its_follow_up(order):
    rel = {r["policy_version"]: r for r in export_view(_followed_reducer(order), generated_at=T0 + 1000)["page"]
           ["async"]["releases"]}
    four = rel[4]["flips"]
    assert (four["value"], four["code"], four["status"], four["baseline_seq"]) == (0.005, 0.04, "measured", 3)
    assert rel[6]["flips"]["value"] is None and rel[6]["flips"]["status"] == "pending"
    assert rel[3]["flips"]["value"] == 0.006  # measured with its upload: its own fields


def test_the_panel_says_why_a_pending_release_has_no_point(tmp_path):
    flip = _smoke(_followed_reducer(), tmp_path)
    tips = [m["tip"] for m in flip["marks"] if m["tip"]]
    assert any(t.startswith("v4: FP4 values 0.50%") and "against release r3" in t for t in tips)
    assert any(t.startswith("v6: not measured (the measurement was still running when the release went out")
               for t in tips)


def test_a_run_without_flip_fields_shows_no_chart(tmp_path):
    flip = _smoke(_reducer(False), tmp_path)
    assert flip["hidden"] is True and flip["legend"] == "" and flip["marks"] is None


def test_a_run_with_the_measurement_off_shows_no_chart(tmp_path):
    flip = _smoke(_reducer(True, status="off"), tmp_path)
    assert flip["hidden"] is True and flip["legend"] == "" and flip["marks"] is None
