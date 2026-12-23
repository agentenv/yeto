"""A run with a syncer (trainer islands) where one island ended before its first round: the
drawing, the Fragments table, the Islands table and the island details show a dash with the
reason (or one line saying how it ended) and the KPI cards a sentence, never a bare "n/a".
A run with one trainer keeps its "n/a" (``test_dashboard_fleet_na`` checks those pages)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import test_dashboard_diloco as diloco_t
import test_dashboard_fleet_na as fleet_na
from test_dashboard_diloco import D, lines, load

from yeto.dashboard import sources
from yeto.dashboard.export import export_html
from yeto.dashboard.reducer import Reducer
from yeto.dashboard.sources import load_all

L1 = "dlrl-qwen4b-1123-b-l1-modal.jsonl"


def _text(html: str) -> str:
    return re.sub(r"<[^>]*>", " ", html)


@pytest.fixture
def never_trained(tmp_path: Path) -> Reducer:
    """Run B with island 1's trainer tape cut after its start (hardware, engine, driver start):
    the island launched, then ended (fleet.jsonl's island_stop) before its first round."""
    dst = tmp_path / "run-b"
    shutil.copytree(D / "run-b", dst)
    tape = dst / "events" / L1
    tape.write_text("".join(json.dumps(x) + "\n" for x in lines(tape)[:4] if x.get("event") != "rl_driver_phase"))
    r = Reducer(run="run-b")
    load_all(r, [str(p) for p in sources.discover([str(dst), str(dst / "events")])])
    return r


def _page(tmp_path: Path, r: Reducer) -> dict:
    """The fleet n/a smoke page, with the island details (``islands``) as well."""
    smoke = fleet_na.SMOKE.replace('"evs","rNodes"]', '"evs","rNodes","islands"]')
    assert smoke != fleet_na.SMOKE
    orig, fleet_na.SMOKE = fleet_na.SMOKE, smoke
    try:
        return fleet_na._page(tmp_path, r)
    finally:
        fleet_na.SMOKE = orig


def _smoke_tips(tmp_path: Path, r: Reducer, trn_ids: tuple[str, ...] = ("0", "1")) -> dict:
    """Topology smoke render plus hovered ``#topoTip`` HTML per trainer id and ``#hsStats``."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    page = export_html(r, tmp_path / "p.html", generated_at=r.max_ts)
    hover_js = (
        f"const tips={{}};for(const id of {json.dumps(list(trn_ids))})"
        "{(els.topo.listeners.mousemove||[])[0]({target:{closest:()=>({getAttribute:()=>'trn:'+id})},clientX:0,clientY:0});"
        "tips[id]=mk('topoTip').innerHTML}"
        "console.log(JSON.stringify({ tips, hs: mk('hsStats').innerHTML, "
    )
    smoke = diloco_t.SMOKE.replace("console.log(JSON.stringify({ ", hover_js)
    assert smoke != diloco_t.SMOKE
    script = tmp_path / "smoke_tips.js"
    script.write_text(smoke)
    res = subprocess.run([node, str(script), str(page), "1200"], capture_output=True, text=True, timeout=60, check=False)
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout)


def test_a_trainer_that_never_stepped_is_drawn_with_dashes(tmp_path, never_trained):
    out = _smoke_tips(tmp_path, never_trained, ("0", "1"))
    texts = out["texts"]
    for want in ("step —", "round —", "step 29"):
        assert want in texts, want
    # Snapshot hash and applied lr moved off the compact 3-line card into the island tooltip
    assert "no snapshot yet" not in texts and "snapshot e5fd32df · lr 1e-5" not in texts
    assert "<span>policy hash</span><span>no snapshot yet</span>" in out["tips"]["1"]
    assert "<span>policy hash</span><span>e5fd32df</span>" in out["tips"]["0"]
    assert "<span>applied lr</span><span>1e-5</span>" in out["tips"]["0"]
    assert not any(re.search(r"\bn/a\b", t) for t in texts)
    matrix = _text(out["matrix"])
    assert re.search(r"Trainer 1\s+H100 · step —", matrix) and "n/a" not in matrix


def test_an_island_that_never_trained_is_one_line_in_the_islands_table(tmp_path, never_trained):
    out = _page(tmp_path, never_trained)
    nodes = out["rNodes"]
    row = next(tr for tr in re.findall(r"<tr[^>]*>.*?</tr>", nodes) if "trainer 1" in tr)
    assert "done · ended before its first round" in row and 'colspan="' in row
    assert row.count("<td") == 2  # the island, and the one line
    assert "n/a" not in _text(nodes)
    # the island that trained keeps its full row
    assert any("trainer 0" in tr and tr.count("<td") > 5 for tr in re.findall(r"<tr[^>]*>.*?</tr>", nodes))


def test_island_details_dash_what_the_island_did_not_report(tmp_path, never_trained):
    details = _page(tmp_path, never_trained)["islands"]
    assert "phase / policy" in details and "n/a" not in _text(details)
    assert 'title="not reported by this island yet">—</span>' in details


def test_syncer_run_kpi_cards_say_what_is_missing(tmp_path):
    out = _page(tmp_path, load("run-a"))
    for key in ("rKpis", "hsStats", "rCostK", "rCostNone"):
        assert not re.search(r"\bn/a\b", _text(out[key])), key
    # Placeholder MFU / Projected finish cards are cut; reasons survive in #rCostNone ⓘ
    assert '<div class="kt">MFU</div>' not in out["rCostK"]
    assert '<div class="kt">Projected finish</div>' not in out["rCostK"]
    assert 'class="info-btn"' in out["rCostNone"] and "MFU: the RL tapes carry no FLOP counts" in out["rCostNone"]


def test_a_syncer_run_where_no_island_trained_says_so_in_its_run_kpis(tmp_path):
    """Both islands' trainer tapes cut after their start: the 5-stat health strip / rKpis and
    Trainers table clearly say no island trained, never "n/a"."""
    dst = tmp_path / "run-b"
    shutil.copytree(D / "run-b", dst)
    for tape in (dst / "events").glob("*.jsonl"):
        tape.write_text("".join(json.dumps(x) + "\n" for x in lines(tape)[:4] if x.get("event") != "rl_driver_phase"))
    r = Reducer(run="run-b")
    load_all(r, [str(p) for p in sources.discover([str(dst), str(dst / "events")])])
    out = _page(tmp_path, r)
    kp, hs, nodes = out["rKpis"], out["hsStats"], out["rNodes"]
    assert "step p50" not in kp
    assert '<div class="kt">Reward</div><div class="kv" title="not trained">not trained</div><div class="ks">not trained yet</div>' in kp
    assert '<span class="hs-lbl">Reward</span><span class="hs-val">not trained</span>' in hs
    assert 'title="not trained yet"' in hs
    assert nodes.count("done · ended before its first round") == 2
    for key in ("rKpis", "hsStats", "rNodes"):
        assert not re.search(r"\bn/a\b", _text(out[key])), key
