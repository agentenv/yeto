"""Comprehensive UI redesign verification for Decoupled DiLoCo topology, lag-heatcell
Fragment Matrix, P-d proportion/collision invariants, YetoShell integration, and Direction 2
low-noise hooks (`yeto/dashboard/static/topology_diloco.js`).
"""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from test_dashboard_diloco import D as DILOCO_FX
from test_dashboard_diloco import _parse_poly, _seg_intersects_aabb, load
from test_dashboard_fleet_islands import fleet_reducer

from yeto.dashboard.export import export_html

HARNESS = r"""
const fs = require("fs");
const html = fs.readFileSync(process.argv[2], "utf8");
const opts = JSON.parse(process.argv[3] || "{}");
const rawData = JSON.parse(html.match(/<script type="application\/json" id="yeto-data">([\s\S]*?)<\/script>/)[1]);
if (opts.patch && rawData.page && rawData.page.topology && rawData.page.topology.diloco) {
  const dl = rawData.page.topology.diloco;
  if (opts.patch.diloco) Object.assign(dl, opts.patch.diloco);
  if (opts.patch.extraTrainer) {
    dl.trainers.push(opts.patch.extraTrainer);
    dl.M = dl.trainers.length;
    dl.roster = dl.trainers.filter((t) => t.live).length;
    if (dl.fleet && Array.isArray(dl.fleet.islands) && opts.patch.extraFleetIsland) {
      dl.fleet.islands.push(opts.patch.extraFleetIsland);
    }
  }
  if (opts.patch.trainers) {
    opts.patch.trainers.forEach((tp, idx) => { if (dl.trainers[idx]) Object.assign(dl.trainers[idx], tp); });
  }
  if (opts.patch.asyncIslands) {
    rawData.page.async = rawData.page.async || {};
    rawData.page.async.islands = rawData.page.async.islands || [];
    opts.patch.asyncIslands.forEach((ai) => {
      const hit = rawData.page.async.islands.find((x) => String(x.island) === String(ai.island));
      if (hit) Object.assign(hit, ai);
      else rawData.page.async.islands.push(Object.assign({ pools: [], releases: [], rounds: [] }, ai));
    });
  }
}
const app = html.match(/<script>\n([\s\S]*?)\n<\/script>/)[1];
const els = {}, svg = [], made = [];
const width = Number(opts.width || 1200);
function node(id, tag) {
  const n = { id, tag: tag || "", innerHTML: "", textContent: "", hidden: false, style: {}, dataset: {},
    children: [], attrs: {}, listeners: {}, parentNode: null,
    offsetWidth: 200, offsetHeight: 120, clientWidth: width,
    classList: {
      _s: new Set(),
      add(c) { this._s.add(c); },
      remove(c) { this._s.delete(c); },
      toggle(c, f) { const on = f === undefined ? !this._s.has(c) : !!f; if (on) this._s.add(c); else this._s.delete(c); },
      contains(c) { return this._s.has(c); }
    },
    setAttribute(k, v) { this.attrs[k] = String(v); },
    removeAttribute(k) { delete this.attrs[k]; },
    getAttribute(k) { return this.attrs[k] != null ? this.attrs[k] : null; },
    appendChild(c) { c.parentNode = this; this.children.push(c); return c; },
    contains(c) { let p = c; while (p) { if (p === this) return true; p = p.parentNode; } return false; },
    addEventListener(t, fn) { (this.listeners[t] = this.listeners[t] || []).push(fn); },
    getBoundingClientRect() { return { left: 0, top: 0, width, height: 344 }; },
    querySelectorAll() { return []; } };
  return n;
}
function mk(id) {
  if (opts.noSyncHero && id === "syncHero") return null;
  if (!els[id]) {
    els[id] = node(id, "div");
    if (id === "yeto-data") els[id].textContent = JSON.stringify(rawData);
  }
  return els[id];
}
global.document = { documentElement: node("html", "html"), body: node("body", "body"),
  getElementById: mk, querySelectorAll: () => [], title: "", hidden: false,
  addEventListener() {},
  createElementNS: (ns, tag) => { const n = node(null, tag); svg.push(n); return n; },
  createElement: (tag) => { const n = node(null, tag); made.push(n); return n; } };
global.navigator = {}; global.localStorage = { getItem() { return null; }, setItem() {} };
global.setInterval = () => 0; global.setTimeout = () => 0;

// Track YetoShell.goView and YetoShell.registerRedraw invocations
const shellCalls = { goView: [], redrawRegistered: 0 };
eval(app);
if (typeof YetoShell !== "undefined" && YetoShell) {
  const origGo = YetoShell.goView;
  YetoShell.goView = function (v, o) { shellCalls.goView.push([v, o]); return origGo(v, o); };
}

// Simulate clicking Island 1 node
const topoEl = els.topo;
if (topoEl && topoEl.listeners.click && topoEl.listeners.click.length) {
  topoEl.listeners.click[0]({
    target: { closest: (sel) => sel === "[data-island-id]" ? { getAttribute: () => "1" } : null }
  });
}

// Simulate legend toggle click
const legendBefore = els.topoLg ? els.topoLg.innerHTML : "";
if (els.topoLg && els.topoLg.listeners.click && els.topoLg.listeners.click.length) {
  els.topoLg.listeners.click[0]({
    target: { closest: () => ({ id: "topoLgBtn" }) }
  });
}
const legendAfter = els.topoLg ? els.topoLg.innerHTML : "";

// Simulate hover tooltip on island 0, pair 0, bottom-right Syncer edge, and top-left island
let tipTrn0 = "", tipPair0 = "", tipBottomRight = null, tipTopLeft = null;
if (topoEl && topoEl.listeners.mousemove && topoEl.listeners.mousemove.length) {
  topoEl.listeners.mousemove[0]({ target: { closest: () => ({ getAttribute: () => "trn:0" }) }, clientX: 0, clientY: 0 });
  tipTrn0 = mk("topoTip").innerHTML;
  topoEl.listeners.mousemove[0]({ target: { closest: () => ({ getAttribute: () => "pair:0:0" }) }, clientX: 0, clientY: 0 });
  tipPair0 = mk("topoTip").innerHTML;
  const tp = mk("topoTip");
  tp.offsetWidth = 300;
  tp.offsetHeight = 220;
  globalThis.window = Object.assign(globalThis.window || {}, { innerWidth: 1440, innerHeight: 900 });
  topoEl.listeners.mousemove[0]({ target: { closest: () => ({ getAttribute: () => "syn:0" }) }, clientX: 1320, clientY: 820 });
  tipBottomRight = { pos: tp.style.position, z: tp.style.zIndex, display: tp.style.display,
    left: parseFloat(tp.style.left), top: parseFloat(tp.style.top), html: tp.innerHTML };
  topoEl.listeners.mousemove[0]({ target: { closest: () => ({ getAttribute: () => "trn:0" }) }, clientX: 120, clientY: 200 });
  tipTopLeft = { pos: tp.style.position, left: parseFloat(tp.style.left), top: parseFloat(tp.style.top) };
}

// Walk topology SVG geometry
const topoSvg = svg.find((n) => n.tag === "svg" && /to syncer|to trainers/.test(n.attrs["aria-label"] || ""));
function walk(n, tx, ty, hidden, out) {
  if (!n) return;
  const isHidden = hidden || n.attrs.display === "none" || n.attrs.visibility === "hidden";
  let dx = tx, dy = ty;
  const m = /^translate\(([-0-9.]+)[,\s]+([-0-9.]+)\)/.exec(n.attrs.transform || "");
  if (m) { dx += Number(m[1]); dy += Number(m[2]); }
  if (!isHidden && n.tag === "text" && String(n.textContent || "").trim()) {
    const x = dx + Number(n.attrs.x || 0), y = dy + Number(n.attrs.y || 0);
    const txt = String(n.textContent || "");
    const w = txt.length * 6.2;
    const anchor = n.attrs["text-anchor"] || "start";
    const x0 = anchor === "end" ? x - w : anchor === "middle" ? x - w / 2 : x;
    out.texts.push({ txt, x0, y0: y - 10, x1: x0 + w, y1: y + 2, y });
  }
  if (!isHidden && n.tag === "path" && n.attrs["data-lane"]) {
    out.lanes.push({ lane: n.attrs["data-lane"], island: n.attrs["data-island"], shard: n.attrs["data-shard"],
      transport: n.attrs["data-transport"] || null, d: n.attrs.d || "", dash: n.style.strokeDasharray || "" });
  }
  if (!isHidden && n.attrs["data-freshness-strip"] != null) {
    out.strips.push({ island: n.attrs["data-freshness-strip"], cells: (n.children || []).length });
  }
  if (!isHidden && n.attrs["data-island-id"] != null) {
    const lineYs = new Set();
    function collectCardLines(c, h2) {
      if (!c) return;
      const ih = h2 || c.attrs.display === "none";
      if (!ih && c.tag === "text" && String(c.textContent || "").trim()) lineYs.add(Math.round(Number(c.attrs.y || 0) / 12));
      (c.children || []).forEach((k) => collectCardLines(k, ih));
    }
    collectCardLines(n, false);
    out.islandLineCounts.push({ id: n.attrs["data-island-id"], lines: lineYs.size });
  }
  (n.children || []).forEach((c) => walk(c, dx, dy, isHidden, out));
}
const geom = { texts: [], lanes: [], strips: [], islandLineCounts: [] };
walk(topoSvg, 0, 0, false, geom);

const matrixLag = made.map((n) => n.innerHTML).filter((h) => /class="fm"/.test(h)).join("");
// Simulate clicking #fmVerBtn to reveal versions
const fmEl = made.find((n) => n.id === "syncMatrix");
if (fmEl && fmEl.listeners.click && fmEl.listeners.click.length) {
  fmEl.listeners.click[0]({ target: { closest: () => ({ id: "fmVerBtn" }) } });
}
const matrixVer = made.map((n) => n.innerHTML).filter((h) => /class="fm"/.test(h)).join("");
// Toggle back off
if (fmEl && fmEl.listeners.click && fmEl.listeners.click.length) {
  fmEl.listeners.click[0]({ target: { closest: () => ({ id: "fmVerBtn" }) } });
}
const matrixLagAgain = made.map((n) => n.innerHTML).filter((h) => /class="fm"/.test(h)).join("");

const layoutBeforeRedraw = YetoTopoD._layout();
// Test redraw callback on width change (simulates switching back to Overview or window resize)
if (els.topo) els.topo.clientWidth = 1440;
if (typeof YetoShell !== "undefined" && YetoShell) {
  YetoShell.markDirty();
  YetoShell.goView("sync", { silent: true });
  YetoShell.goView("overview", { silent: true });
}
const layoutAfterRedraw = YetoTopoD._layout();

console.log(JSON.stringify({
  viewBox: topoSvg ? topoSvg.attrs.viewBox : null,
  layout: layoutBeforeRedraw,
  layoutAfterRedraw,
  geom,
  note: els.topoNote ? els.topoNote.textContent : "",
  diag: els.topoNote ? els.topoNote.attrs["data-diag"] : "",
  noteHtml: els.topoNote ? els.topoNote.innerHTML : "",
  legendBefore,
  legendAfter,
  matrixHost: YetoTopoD._matrixHost(),
  matrixLag,
  matrixVer,
  matrixLagAgain,
  tipTrn0,
  tipPair0,
  tipBottomRight,
  tipTopLeft,
  shellCalls,
  elastic: els.elasticSwimlane ? els.elasticSwimlane.innerHTML : "",
}));
"""


def _run(tmp_path: Path, reducer, **opts) -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    tmp_path.mkdir(parents=True, exist_ok=True)
    page = export_html(reducer, tmp_path / "p.html", generated_at=reducer.max_ts)
    script = tmp_path / "harness.js"
    script.write_text(HARNESS)
    res = subprocess.run([node, str(script), str(page), json.dumps(opts)], capture_output=True, text=True,
                         timeout=60, check=False)
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout)


def _three_island_patch() -> dict:
    """Extend the 2-island fleet fixture into a 3-island 8-fragment Decoupled DiLoCo fleet."""
    extra_tr = {
        "id": "2", "name": "south-b300", "gpu": "B300", "gpus": 8, "backend": None, "unreported": {},
        "arch": "Blackwell", "status": "ok", "live": True, "reason": None, "finalized": False,
        "island_now": None, "straggler": None, "last_event_ts": 1_790_000_990.0, "step": 19, "outer": 2,
        "versions": [17, 18, 19, 20, 21, 22, 23, 24], "since": None, "pushed": {"0": 29},
        "pending": {"0": 1, "1": 2}, "pending_oldest_ts": 1_790_000_600.0, "pending_n": 3,
        "hash": "deadbeef", "lr": 3e-6, "lr_zero": False, "phase": "training", "phase_raw": "train",
        "phase_since": 1_790_000_950.0, "last_push": None, "last_bcast": None, "bcast_overwrites": 0,
        "bcast_catch_ups": 0, "island": None, "nodes": [], "gpu_util": 94.0, "mem_pct": 81.0,
    }
    extra_fl = {
        "island": 2, "index": 2, "trainer": "2", "name": "south-b300", "gpu": "B300", "substore": "trainer2",
        "pools": [{"name": "i2-vllm-b300", "provider": "modal", "engine": "vLLM", "precision": "MXFP4",
                   "card": "MI355X", "arch": "CDNA4", "samplers": []}],
    }
    return {
        "diloco": {
            "P": 8,
            "versions": [25, 26, 27, 28, 21, 22, 23, 24],
            "last_merge_ts": [1_790_000_900.0 - i * 40 for i in range(8)],
            "shards": [{"index": 0, "lo": 0, "hi": 8, "step": 28, "merges": 28, "state": "gathering", "attempt_max": 1,
                        "last": {"step": 28, "frag": 3, "ts": 1_790_000_920.0, "quorum_s": 4.2, "merge_s": 0.9,
                                 "checkpoint_s": 0.3, "responded": ["0", "1", "2"], "expected": ["0", "1", "2"],
                                 "missed": [], "quorum": 2}}],
        },
        "trainers": [
            {"versions": [25, 26, 27, 28, 21, 22, 23, 24], "pending": {}, "pending_n": 0, "pushed": {"2": 29}},
            {"versions": [24, 26, 27, 28, 21, 22, 23, 24], "pending": {"0": 1}, "pending_n": 1, "pushed": {}},
        ],
        "extraTrainer": extra_tr,
        "extraFleetIsland": extra_fl,
    }


def test_three_island_compact_fleet_map_meets_pd_proportion_and_collision_invariants(tmp_path):
    """Task 3.1 / P-d: 3-island fleet at 1200px renders ~1200x344 (58/17/25 columns),
    96px island cards with 16px gaps, <=3 text lines/card, P=8 freshness strips,
    Syncer vertically matched with <24px void, zero lane crossings, zero lane-text collisions."""
    out = _run(tmp_path, fleet_reducer(), width=1200, patch=_three_island_patch())
    assert out["viewBox"] == "0 0 1200 344"  # target ~1200x340 for 3 islands
    lay = out["layout"]
    # 58% / 17% / 25% proportional split
    usable = 1200 - 24
    assert abs(lay["cols"]["islands"]["w"] / usable - 0.58) < 0.02
    assert abs(lay["cols"]["gutter"]["w"] / usable - 0.17) < 0.02
    assert abs(lay["cols"]["syncer"]["w"] / usable - 0.25) < 0.02
    # Fixed 96px card height, 16px gap, Syncer matches stack height with 0px (<24px) void
    assert len(lay["boxes"]) == 3
    assert all(b["h"] == 96 for b in lay["boxes"])
    assert lay["boxes"][1]["y"] - (lay["boxes"][0]["y"] + 96) == 16
    assert lay["boxes"][2]["y"] - (lay["boxes"][1]["y"] + 96) == 16
    assert abs(lay["synTop"] - lay["stackTop"]) == 0
    assert abs(lay["synBot"] - lay["stackBot"]) == 0
    # <= 3 lines of text per island card and P=8 freshness strip on each card
    assert len(out["geom"]["islandLineCounts"]) == 3
    assert all(x["lines"] <= 3 for x in out["geom"]["islandLineCounts"]), out["geom"]["islandLineCounts"]
    assert [(s["island"], s["cells"]) for s in out["geom"]["strips"]] == [("0", 8), ("1", 8), ("2", 8)]
    # Ordered monotone lanes with zero crossings across all 3 islands
    push_lanes = [_parse_poly(ln["d"]) for ln in out["geom"]["lanes"] if ln["lane"] == "push"]
    bcast_lanes = [_parse_poly(ln["d"]) for ln in out["geom"]["lanes"] if ln["lane"] == "bcast"]
    assert len(push_lanes) == 3 and len(bcast_lanes) == 3
    for i in range(2):
        assert all(a[1] < b[1] for a, b in zip(push_lanes[i], push_lanes[i + 1]))
        assert all(a[1] < b[1] for a, b in zip(bcast_lanes[i], bcast_lanes[i + 1]))
    # Zero lane-text bounding-box collisions
    for ln in out["geom"]["lanes"]:
        pts = _parse_poly(ln["d"])
        for a, b in zip(pts, pts[1:]):
            assert b[0] >= a[0] - 0.5
            for tb in out["geom"]["texts"]:
                assert not _seg_intersects_aabb(a, b, tb), (ln, tb)


def test_legend_toggle_info_popover_shell_click_and_redraw(tmp_path):
    """Task 3.1: <=4 toggleable legend items (no T/R/arch), diagnostic note demoted to ⓘ,
    clicking island calls YetoShell.goView('islands', {island}), and redraw updates viewBox."""
    out = _run(tmp_path, fleet_reducer(), width=1200)
    # Legend starts collapsed behind Legend button, opens on click, <=4 items, no arch/T/R swatches
    assert 'aria-expanded="false"' in out["legendBefore"] and " hidden>" in out["legendBefore"]
    assert 'aria-expanded="true"' in out["legendAfter"] and " hidden>" not in out["legendAfter"]
    assert out["legendAfter"].count('class="tp-lg-item"') == 4
    for removed in ("Ampere", "Hopper", "Blackwell", "CDNA", "T trainer card", "R rollout card"):
        assert removed not in out["legendAfter"]
    # 240-char layout diagnostic demoted to ⓘ popover
    assert len(out["note"]) < 100
    assert "layout: synced group" in out["diag"] and 'class="info-btn"' in out["noteHtml"]
    assert 'data-info="layout: synced group' in out["noteHtml"]
    # Clicking island node navigates via YetoShell.goView("islands", {island: "1"})
    assert ["islands", {"island": "1"}] in out["shellCalls"]["goView"]
    # Redraw callback registered with YetoShell rebuilds to new container width (1440px)
    assert out["layoutAfterRedraw"]["VW"] == 1440
    # Snapshot hash & fragment vector details moved off cards into tooltips
    assert "policy hash" in out["tipTrn0"] and "fragment versions" in out["tipTrn0"]
    assert "last PUSH" in out["tipPair0"] and "last BCAST" in out["tipPair0"]


def test_lag_heatcell_fragment_matrix_and_sync_hero_fallback(tmp_path):
    """Task 3.2: Lag-heatcell Fragment Matrix mounts in #syncHero (or falls back cleanly to #topo),
    renders lag0/lag1/lag2 heatcells + corner ↑ PUSH glyph + column merge-age bars + 1-line legend,
    and toggles exact versions via #fmVerBtn."""
    out = _run(tmp_path / "hero", fleet_reducer(), width=1200, patch=_three_island_patch())
    assert out["matrixHost"] == "syncHero"
    lag_html = out["matrixLag"]
    assert 'data-show-versions="0"' in lag_html and 'id="fmVerBtn"' in lag_html
    assert 'class="hc lag0"' in lag_html and 'class="hc lag1"' in lag_html and 'class="hc lag2"' in lag_html
    assert '<div class="v wn">1</div>' in lag_html and '<div class="v bd">2</div>' in lag_html
    assert '<span class="mk dl" title="PUSH in flight">↑</span>' in lag_html
    assert 'class="fm-agebar"' in lag_html
    assert ">v17<" not in lag_html  # versions hidden by default in heatcell mode
    # Clicking #fmVerBtn reveals exact versions, clicking again restores lag heatcells
    assert 'data-show-versions="1"' in out["matrixVer"] and ">v17" in out["matrixVer"]
    assert 'data-show-versions="0"' in out["matrixLagAgain"] and ">v17<" not in out["matrixLagAgain"]
    # Fallback cleanly to #topo when #syncHero is absent
    fb = _run(tmp_path / "fallback", fleet_reducer(), width=1200, noSyncHero=True, patch=_three_island_patch())
    assert fb["matrixHost"] == "topo" and 'class="fm"' in fb["matrixLag"]


def test_direction2_fabric_shapefree_and_elastic_hooks_full_matrix(tmp_path):
    """Task 4.1: Optional Direction 2 fields render low-noise chips/bars/swimlane without
    polluting absent runs or V1 golden views."""
    # 1. Absent -> strict no-op
    plain = _run(tmp_path / "plain", fleet_reducer(), width=1200)
    assert "R2 fallback" not in json.dumps(plain["geom"])
    assert 'data-d2-transport="1"' not in plain["matrixLag"]
    assert 'data-hetero-shapes="1"' not in plain["noteHtml"]
    assert 'data-role-switch="1"' not in json.dumps(plain["geom"])
    assert plain["elastic"] == ""

    # 2. Populated -> healthy fabric silent, degraded island R2 fallback badge + dashed lane + Sync transport bar,
    # shape-free chips on island cards & matrix rows + hetero shapes badge, SSH elastic pill + swimlane
    patch = _three_island_patch()
    patch["trainers"][0].update({
        "shape": {"tp": 2, "pp": 2, "ep": 4},
        "transport": {"path": "yeto-fabric", "fabric_bytes": 1_200_000_000, "r2_bytes": 0, "push_p50_s": 0.14},
    })
    patch["trainers"][1].update({
        "shape": "TP4/PP1/EP2",
        "transport": {"path": "yeto-fabric", "fabric_bytes": 950_000_000, "r2_bytes": 0, "push_p50_s": 0.16},
    })
    patch["extraTrainer"].update({
        "shape": {"tp": 8, "pp": 1, "ep": 1},
        "transport": {
            "path": "r2_fallback", "fallback": True, "fallback_reason": "RDMA link timeout",
            "fabric_bytes": 150_000_000, "r2_bytes": 850_000_000, "push_p50_s": 1.85, "bcast_p50_s": 1.2,
            "events": [{"from": "yeto-fabric", "to": "R2 fallback", "reason": "RDMA link timeout", "ts": 1_790_000_700.0}],
        },
        "role_switch": {"from": "sampler", "to": "trainer", "node": "ssh-gpu-4", "active": True},
    })
    patch["asyncIslands"] = [{
        "island": 2, "trainer": "2",
        "elastic_membership": [
            {"node": "ssh-gpu-4", "segments": [
                {"role": "sampler", "t0": 1_790_000_100.0, "t1": 1_790_000_600.0},
                {"role": "draining", "t0": 1_790_000_600.0, "t1": 1_790_000_640.0},
                {"role": "trainer", "t0": 1_790_000_640.0, "t1": 1_790_000_990.0},
            ]},
        ],
    }]
    d2 = _run(tmp_path / "d2", fleet_reducer(), width=1200, patch=patch)
    txts = [t["txt"] for t in d2["geom"]["texts"]]
    # Healthy islands (0, 1) stay silent; only degraded island 2 gets R2 fallback badge & dashed lane
    assert txts.count("R2 fallback") == 1
    by_isl = {ln["island"]: ln for ln in d2["geom"]["lanes"] if ln["lane"] == "push"}
    assert by_isl["0"]["transport"] is None and by_isl["1"]["transport"] is None
    assert by_isl["2"]["transport"] == "r2_fallback" and by_isl["2"]["dash"] == "6 4"
    # Shape chips on island cards & matrix rows + hetero shapes indicator
    for sh in ("TP2·PP2·EP4", "TP4·PP1·EP2", "TP8·PP1·EP1"):
        assert sh in txts and sh in d2["matrixLag"], sh
    assert "hetero shapes" in d2["noteHtml"] and "hetero shapes" in d2["matrixLag"]
    # Sync transport path bar + fallback timeline
    assert 'data-d2-transport="1"' in d2["matrixLag"]
    assert "100% yeto-fabric" in d2["matrixLag"] and "85% R2" in d2["matrixLag"]
    assert "RDMA link timeout" in d2["matrixLag"]
    # Transient SSH elastic role-switch pill + swimlane
    assert any("sampler → trainer" in t for t in txts)
    assert 'data-d2-elastic="1"' in d2["elastic"] and "ssh-gpu-4" in d2["elastic"]
    assert "Elastic pool role membership swimlane" in d2["elastic"]
    # Zero lane-text collisions even with all Direction 2 badges rendered
    for ln in d2["geom"]["lanes"]:
        pts = _parse_poly(ln["d"])
        for a, b in zip(pts, pts[1:]):
            for tb in d2["geom"]["texts"]:
                assert not _seg_intersects_aabb(a, b, tb), (ln, tb)


@pytest.mark.parametrize("name", ["async-e2e", "async-compaction"])
def test_v1_golden_async_runs_keep_v1_topology_untouched(name):
    """Direction 2 & topology redesign never alter non-syncer V1 topology or golden alerts."""
    golden = json.loads((DILOCO_FX / f"{name}.v1-golden.json").read_text())
    r = load(name)
    for when, want in golden.items():
        view = json.loads(json.dumps(r.page_view(now=want["now"]), default=str))
        assert view.get("topology") == want["topology"], when
        got = [{k: a[k] for k in ("sev", "rule", "title", "detail", "island")} for a in view["overview"]["alerts"]]
        assert got == want["alerts"], when


def test_topology_tooltip_uses_viewport_fixed_flip_and_never_clips_in_topobox(tmp_path):
    """Hovering near bottom/right edges floats #topoTip fixed above/left of cursor without #topoBox clipping."""
    css = (Path(__file__).resolve().parents[1] / "yeto" / "dashboard" / "static" / "ui.css").read_text()
    assert "#topoBox { position: relative; min-width: 0; overflow: visible; }" in css

    res = _run(tmp_path / "tip", fleet_reducer(), width=1200)
    br = res["tipBottomRight"]
    tl = res["tipTopLeft"]
    assert br["pos"] == "fixed" and br["z"] == "60" and br["display"] == "block"
    assert "Syncer" in br["html"]
    # Flipped left of 1320 and above 820, staying completely within 1440x900
    assert br["left"] < 1320 and br["left"] + 300 <= 1440 - 8
    assert br["top"] < 820 and br["top"] + 220 <= 900 - 8 and br["top"] >= 8
    # Normal top-left hover stays below/right of cursor
    assert tl["pos"] == "fixed" and tl["left"] == 134 and tl["top"] == 214
