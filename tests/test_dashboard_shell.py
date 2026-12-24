"""Unit & integration tests for YetoShell + YetoUI (yeto/dashboard/static/shell.js)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from yeto.dashboard.export import export_html, render_page
from yeto.dashboard.reducer import Reducer

STATIC = Path(__file__).parent.parent / "yeto" / "dashboard" / "static"


def _node() -> str:
    node = shutil.which("node") or ("/opt/homebrew/bin/node" if Path("/opt/homebrew/bin/node").exists() else None)
    if node is None:
        pytest.skip("node not installed")
    return node


def _run_node(script: str, *args: str) -> dict:
    res = subprocess.run([_node(), "-e", script, *args], capture_output=True, text=True, timeout=60, check=False)
    assert res.returncode == 0, f"node failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    return json.loads(res.stdout)


def test_single_script_runs_under_minimal_node_stub_without_window_or_location(tmp_path):
    """Minimal Node DOM stub lacking window, location, document.body, querySelector, closest."""
    # 1. shell.js standalone with ultra-minimal stub (not even querySelectorAll)
    standalone = r"""
const fs = require("fs");
global.document = { getElementById: () => null };
eval(fs.readFileSync(process.argv[1], "utf8") + "; global.__UI = YetoUI; global.__SH = YetoShell;");
console.log(JSON.stringify({
  hasUI: typeof global.__UI === "object",
  hasShell: typeof global.__SH === "object",
  curView: global.__SH.currentView(),
  balanced: global.__SH.balanceGrid(null, 3).total,
}));
"""
    s_out = _run_node(standalone, str(STATIC / "shell.js"))
    assert s_out == {"hasUI": True, "hasShell": True, "curView": "overview", "balanced": 0}

    # 2. Full exported single <script> block under dashboard_smoke.js-style stub
    r = Reducer(run="stub-check")
    page = export_html(r, tmp_path / "p.html", generated_at=1_790_000_000.0)
    script = r"""
const fs = require("fs");
const html = fs.readFileSync(process.argv[1], "utf8");
const dataM = html.match(/<script type="application\/json" id="yeto-data">([\s\S]*?)<\/script>/);
const appM = html.match(/<script>\n([\s\S]*?)\n<\/script>/);
const els = {};
function mk(id) {
  if (!els[id]) {
    els[id] = { id, innerHTML: "", textContent: "", hidden: false, style: {}, dataset: {},
      children: [], attrs: {}, setAttribute(k, v) { this.attrs[k] = String(v); },
      removeAttribute(k) { delete this.attrs[k]; }, appendChild(c) { this.children.push(c); return c; },
      addEventListener() {}, querySelectorAll() { return []; },
      getBoundingClientRect() { return { left: 0, top: 0, width: 600, height: 300 }; } };
    if (id === "yeto-data" && dataM) els[id].textContent = dataM[1];
  }
  return els[id];
}
global.document = { documentElement: mk("html"), getElementById: mk, createElementNS: () => mk("svg"),
  createElement: () => mk("div"), querySelectorAll: () => [], title: "" };
global.navigator = {};
global.localStorage = { getItem() { return null; }, setItem() {} };
global.setInterval = () => 0;
global.setTimeout = () => 0;
eval(appM[1] + "; global.__UI = YetoUI; global.__SH = YetoShell;");
console.log(JSON.stringify({
  hasUI: typeof global.__UI === "object",
  hasShell: typeof global.__SH === "object",
  okStatus: global.__UI.status("ok").key,
  curView: global.__SH.currentView(),
}));
"""
    out = _run_node(script, str(page))
    assert out == {"hasUI": True, "hasShell": True, "okStatus": "healthy", "curView": "overview"}


def test_yeto_ui_status_vocabulary_and_color_helpers():
    script = r"""
const fs = require("fs");
eval(fs.readFileSync(process.argv[1], "utf8") + "; global.UI = YetoUI;");
const cases = ["ok", "healthy", "running", "starting", "reloading", "waiting", "draining",
  "degraded", "r2_fallback", "stale", "overdue", "lost", "failed", "recovery",
  "stopped", "left", "finished", "done", "", null];
const mapped = {};
cases.forEach(c => {
  const s = UI.status(c);
  mapped[String(c)] = { key: s.key, label: s.label, cls: s.cls, tone: s.tone, dot: s.dot, str: String(s) };
});
const seq18 = [];
for (let i = 0; i < 18; i++) seq18.push(UI.seqColor(i, 18));
const isl10 = [];
for (let i = 0; i < 10; i++) isl10.push(UI.islandColor(i));
console.log(JSON.stringify({
  vocab: UI.VOCAB,
  mapped,
  badge: UI.statusBadge("ok", null, "trainer 0"),
  info: UI.infoBtn('mean over "active" rounds', "Info"),
  seq18,
  isl10,
}));
"""
    out = _run_node(script, str(STATIC / "shell.js"))
    assert out["vocab"] == ["healthy", "starting", "waiting", "degraded", "stale", "lost", "stopped", "finished"]
    m = out["mapped"]
    assert m["ok"]["key"] == "healthy" and m["ok"]["cls"] == "ok" and m["ok"]["str"] == "healthy"
    assert m["healthy"]["key"] == "healthy" and m["running"]["key"] == "healthy"
    assert m["starting"]["key"] == "starting" and m["reloading"]["key"] == "starting" and m["starting"]["cls"] == "wn"
    assert m["waiting"]["key"] == "waiting" and m["draining"]["key"] == "waiting"
    assert m["degraded"]["key"] == "degraded" and m["r2_fallback"]["key"] == "degraded"
    assert m["stale"]["key"] == "stale" and m["overdue"]["key"] == "stale" and m["stale"]["cls"] == "bd"
    assert m["lost"]["key"] == "lost" and m["failed"]["key"] == "lost" and m["recovery"]["key"] == "lost"
    assert m["stopped"]["key"] == "stopped" and m["left"]["key"] == "stopped" and m["stopped"]["cls"] == "mu"
    assert m["finished"]["key"] == "finished" and m["done"]["key"] == "finished"
    assert m["null"]["label"] == "no data" and m[""]["label"] == "no data"
    assert 'class="st ok healthy"' in out["badge"] and ">healthy<" in out["badge"]
    assert 'data-info="mean over &quot;active&quot; rounds"' in out["info"]
    # 18 ordinal policy versions get 18 unique colors from the continuous ramp
    assert len(set(out["seq18"])) == 18
    # 8-hue island cycle repeats at index 8
    assert out["isl10"][0] == "var(--i0)" and out["isl10"][7] == "var(--i7)" and out["isl10"][8] == "var(--i0)"


HARNESS = r"""
const fs = require("fs");
function makeClassList(el) {
  const s = new Set();
  return {
    add(...xs) { xs.forEach(x => s.add(x)); el.className = Array.from(s).join(" "); },
    remove(...xs) { xs.forEach(x => s.delete(x)); el.className = Array.from(s).join(" "); },
    toggle(x, force) {
      const on = force === undefined ? !s.has(x) : !!force;
      if (on) s.add(x); else s.delete(x);
      el.className = Array.from(s).join(" ");
      return on;
    },
    contains(x) { return s.has(x); },
  };
}
function makeEl(tag, id, attrs) {
  const el = {
    tagName: tag.toUpperCase(),
    id: id || "",
    innerHTML: "",
    textContent: "",
    hidden: false,
    open: false,
    style: {},
    dataset: {},
    attrs: Object.assign({}, attrs || {}),
    children: [],
    parentNode: null,
    listeners: {},
    clientWidth: 1440,
    scrolled: 0,
    setAttribute(k, v) {
      this.attrs[k] = String(v);
      if (k.startsWith("data-")) {
        const dk = k.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
        this.dataset[dk] = String(v);
      }
    },
    getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; },
    removeAttribute(k) { delete this.attrs[k]; },
    appendChild(c) { c.parentNode = this; this.children.push(c); return c; },
    addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); },
    dispatch(ev, e) { (this.listeners[ev] || []).forEach(fn => fn(e || { target: this, preventDefault() {}, stopPropagation() {} })); },
    scrollIntoView() { this.scrolled += 1; },
    getBoundingClientRect() { return { left: 100, top: 80, right: 120, bottom: 98, width: 20, height: 18 }; },
    querySelectorAll(sel) {
      const out = [];
      function walk(n) {
        for (const c of n.children) {
          if (sel === "[data-view]" && c.getAttribute("data-view")) out.push(c);
          else if (sel === ".view[data-view]" && c.classList.contains("view") && c.getAttribute("data-view")) out.push(c);
          else if (sel === "button" && c.tagName === "BUTTON") out.push(c);
          else if (sel === "a[data-target]" && c.tagName === "A" && c.getAttribute("data-target")) out.push(c);
          walk(c);
        }
      }
      walk(this);
      return out;
    },
  };
  el.classList = makeClassList(el);
  if (attrs && attrs["class"]) attrs["class"].split(/\s+/).filter(Boolean).forEach(c => el.classList.add(c));
  Object.keys(attrs || {}).forEach(k => { if (k.startsWith("data-")) el.setAttribute(k, attrs[k]); });
  return el;
}

const byId = {};
const root = makeEl("div", "root");
function reg(el) { if (el.id) byId[el.id] = el; return el; }
const body = reg(makeEl("body", "body"));
const viewTabs = reg(makeEl("div", "viewTabs"));
const VIEWS = ["overview", "islands", "sync", "training", "cost", "ops"];
VIEWS.forEach(v => {
  const b = makeEl("button", "", { "class": "ws-tab", "data-view": v });
  viewTabs.appendChild(b);
  const vw = reg(makeEl("div", "view_" + v, { "class": "view", "data-view": v }));
  if (v !== "overview") vw.hidden = true;
  root.appendChild(vw);
});
["sftRoot", "rlRoot", "hsStats", "issueBtn", "navSub", "alertDrawer", "alertDrawerCount", "alertDrawerBody",
 "alertDrawerClose", "alertBackdrop", "gearBtn", "gearMenu", "showAllBtn", "printBtn", "infoPop",
 "navBrk", "brkBox", "brkDet", "islSw", "islandAnchors", "async", "rounds", "util"].forEach(id => {
  const el = reg(makeEl("div", id));
  if (["sftRoot", "alertDrawer", "alertBackdrop", "gearMenu", "infoPop", "brkBox", "util"].includes(id)) el.hidden = true;
  root.appendChild(el);
});
["async", "rounds", "util"].forEach(t => {
  byId.islandAnchors.appendChild(makeEl("a", "anc_" + t, { "data-target": t }));
});
let pickedKey = null;
["i0", "i1", "fleet"].forEach((k, idx) => {
  const b = makeEl("button", "sw_" + k, { "data-k": k, "aria-selected": idx === 0 ? "true" : "false" });
  b.onclick = () => {
    pickedKey = k;
    byId.islSw.children.forEach(x => x.setAttribute("aria-selected", x === b ? "true" : "false"));
  };
  byId.islSw.appendChild(b);
});

const docListeners = {}, winListeners = {}, timers = [];
global.location = { hash: process.argv[2] || "" };
global.document = {
  body,
  documentElement: makeEl("html", "html"),
  getElementById: (id) => byId[id] || null,
  querySelectorAll: (sel) => root.querySelectorAll(sel),
  addEventListener(ev, fn) { (docListeners[ev] = docListeners[ev] || []).push(fn); },
};
global.window = {
  innerWidth: 1440,
  innerHeight: 900,
  addEventListener(ev, fn) { (winListeners[ev] = winListeners[ev] || []).push(fn); },
  print() { global.__printed = (global.__printed || 0) + 1; },
};
global.setTimeout = (fn) => { timers.push(fn); return timers.length; };
global.clearTimeout = () => {};
let brkOpened = 0;
global.YetoBrk = { open() { brkOpened += 1; } };
eval(fs.readFileSync(process.argv[1], "utf8") + "; global.SH = YetoShell; global.UI = YetoUI;");
"""


def test_hash_routing_tab_visibility_focus_breakers_and_redraw():
    script = HARNESS + r"""
const redraws = [];
SH.registerRedraw((v, reason) => redraws.push([v, reason]));
const scopeCalls = [];
SH.onScopeSelect((id) => scopeCalls.push(id));

// Switch to sync -> fires redraw once; no-op repeat does not refire
SH.goView("sync");
const afterSync = { view: SH.currentView(), hash: location.hash, syncHidden: byId.view_sync.hidden, ovHidden: byId.view_overview.hidden, redraws: redraws.slice() };
SH.goView("sync");
const afterRepeat = redraws.length;

// Hide sync tab -> automatically redirects back to overview
SH.setTabsVisible({ sync: false });
const syncTab = viewTabs.children.find(b => b.getAttribute("data-view") === "sync");
const afterHideSync = { view: SH.currentView(), syncTabHidden: syncTab.hidden, ovHidden: byId.view_overview.hidden };

// Go to island i1 -> updates hash, clicks #islSw button, hides anchor for hidden #util
SH.goView("islands", { island: "i1" });
const afterIsland = {
  view: SH.currentView(), hash: location.hash, pickedKey, scopeCalls: scopeCalls.slice(),
  ancAsyncHidden: byId.islandAnchors.children[0].hidden,
  ancUtilHidden: byId.islandAnchors.children[2].hidden,
};

// Go to ops with focus: breakers -> unhides #brkBox, opens #brkDet, invokes YetoBrk.open()
SH.goView("ops", { focus: "breakers" });
const afterBrk = {
  view: SH.currentView(), hash: location.hash, brkHidden: byId.brkBox.hidden,
  brkDetOpen: byId.brkDet.open, brkOpened, brkScrolled: byId.brkBox.scrolled,
};

// Debounced resize -> marks dirty and fires redraw when timer flushes
const beforeResize = redraws.length;
(winListeners.resize || []).forEach(fn => fn());
timers.forEach(fn => fn());
const afterResize = redraws.slice(beforeResize);

// parseHash edge cases
const parsed = {
  ov: SH.parseHash("#/overview"),
  isl: SH.parseHash("#/island/2"),
  brk: SH.parseHash("#/ops?focus=breakers"),
  legacyBrk: SH.parseHash("#brkBox"),
  legacyRange: SH.parseHash("#range=6"),
};

console.log(JSON.stringify({ afterSync, afterRepeat, afterHideSync, afterIsland, afterBrk, afterResize, parsed }));
"""
    out = _run_node(script, str(STATIC / "shell.js"), "")
    assert out["afterSync"] == {
        "view": "sync",
        "hash": "#/sync",
        "syncHidden": False,
        "ovHidden": True,
        "redraws": [["sync", "tab"]],
    }
    assert out["afterRepeat"] == 1
    assert out["afterHideSync"] == {"view": "overview", "syncTabHidden": True, "ovHidden": False}
    assert out["afterIsland"]["view"] == "islands"
    assert out["afterIsland"]["hash"] == "#/island/i1"
    assert out["afterIsland"]["pickedKey"] == "i1"
    assert out["afterIsland"]["scopeCalls"] == ["i1"]
    assert out["afterIsland"]["ancAsyncHidden"] is False
    assert out["afterIsland"]["ancUtilHidden"] is True
    assert out["afterBrk"] == {
        "view": "ops",
        "hash": "#/ops?focus=breakers",
        "brkHidden": False,
        "brkDetOpen": True,
        "brkOpened": 1,
        "brkScrolled": 1,
    }
    assert out["afterResize"] == [["ops", "resize"]]
    assert out["parsed"]["ov"]["view"] == "overview"
    assert out["parsed"]["isl"] == {"view": "islands", "island": "2", "focus": None}
    assert out["parsed"]["brk"] == {"view": "ops", "island": None, "focus": "breakers"}
    assert out["parsed"]["legacyBrk"] == {"view": "ops", "island": None, "focus": "breakers"}
    assert out["parsed"]["legacyRange"]["legacyRange"] is True


def test_health_strip_drawer_gear_info_and_show_all():
    script = HARNESS + r"""
SH.setTabsVisible({ sync: false });
SH.setHealth([
  { label: "Nodes", value: "6/7 up", tone: "warn" },
  { label: "Syncer", value: "step 28 · 3/3", sub: "1m35s", view: "sync" },
  { label: "Throughput", value: "5,524 tok/s", tone: "ok" },
  { label: "Reward", value: "0.703", spark: [0.4, 0.55, 0.62, 0.703] },
  { label: "Cost", value: "$346 / $450", sub: "77%", view: "cost" },
  { label: "Overflow", value: "ignored" },
], [
  { sev: 0, title: "3 trainers · BCAST pending", detail: "lagging 2 frags", rule: "bcast" },
  { sev: 1, title: "Breaker check D8", detail: "budget threshold", rule: "breaker" },
]);

const hsHtml = byId.hsStats.innerHTML;
const btnText = byId.issueBtn.innerHTML;
const btnCls = byId.issueBtn.className;
const drawerHtml = byId.alertDrawerBody.innerHTML;

SH.openDrawer();
const drawerOpened = !byId.alertDrawer.hidden && !byId.alertBackdrop.hidden && SH.isDrawerOpen();

// Clicking breaker link in drawer closes drawer and routes to ops?focus=breakers
const brkLink = makeEl("a", "", { "data-go-breakers": "1" });
byId.alertDrawerBody.dispatch("click", { target: brkLink, preventDefault() {} });
const afterDrawerBrk = { open: SH.isDrawerOpen(), view: SH.currentView(), brkDetOpen: byId.brkDet.open };

// Show-all mode unhides enabled views, keeps disabled sync hidden, toggles body.show-all
SH.setShowAll(true);
const showAllState = {
  on: SH.isShowAll(),
  bodyCls: body.className,
  ovHidden: byId.view_overview.hidden,
  trainingHidden: byId.view_training.hidden,
  syncHidden: byId.view_sync.hidden,
  syncEmpty: byId.view_sync.classList.contains("view-empty"),
};

// Info popover opens on [data-info] click and closes on Escape
const infoTrigger = makeEl("button", "", { "data-info": "train_metrics.reward_mean" });
(docListeners.click || []).forEach(fn => fn({ target: infoTrigger, preventDefault() {}, stopPropagation() {} }));
const popOpen = { hidden: byId.infoPop.hidden, text: byId.infoPop.textContent };
(docListeners.keydown || []).forEach(fn => fn({ key: "Escape" }));
const popClosed = byId.infoPop.hidden;

console.log(JSON.stringify({ hsHtml, btnText, btnCls, drawerHtml, drawerOpened, afterDrawerBrk, showAllState, popOpen, popClosed }));
"""
    out = _run_node(script, str(STATIC / "shell.js"), "")
    # Capped to 5 stats (Overflow ignored) and renders inline sparkline SVG
    assert out["hsHtml"].count('class="hs-item') == 5
    assert "Overflow" not in out["hsHtml"]
    assert 'class="hs-spark"' in out["hsHtml"]
    assert "2 issues" in out["btnText"] and "bd" in out["btnCls"]
    assert "3 trainers · BCAST pending" in out["drawerHtml"] and "Open Breakers" in out["drawerHtml"]
    assert out["drawerOpened"] is True
    assert out["afterDrawerBrk"] == {"open": False, "view": "ops", "brkDetOpen": True}
    assert out["showAllState"] == {
        "on": True,
        "bodyCls": "show-all",
        "ovHidden": False,
        "trainingHidden": False,
        "syncHidden": True,
        "syncEmpty": True,
    }
    assert out["popOpen"] == {"hidden": False, "text": "train_metrics.reward_mean"}
    assert out["popClosed"] is True


def test_balance_grid_no_orphan_rule():
    script = HARNESS + r"""
function runCase(n, cols, hiddenTail) {
  const g = makeEl("div", "g");
  for (let i = 0; i < n; i++) g.appendChild(makeEl("div", "c" + i));
  for (let j = 0; j < (hiddenTail || 0); j++) {
    const h = makeEl("div", "h" + j);
    h.hidden = true;
    g.appendChild(h);
  }
  const res = SH.balanceGrid(g, cols);
  const vis = g.children.filter(c => !c.hidden);
  const spannedIdx = vis.map((c, i) => (c.classList.contains("orphan-full") && c.style.gridColumn === "1 / -1" ? i : -1)).filter(i => i >= 0);
  return { res, spannedIdx };
}
const results = {
  c3_n1: runCase(1, 3),
  c3_n2: runCase(2, 3),
  c3_n3: runCase(3, 3),
  c3_n4: runCase(4, 3),
  c3_n5: runCase(5, 3),
  c3_n6: runCase(6, 3),
  c3_n7: runCase(7, 3),
  c3_n13: runCase(13, 3),
  c3_n4_with_hidden: runCase(4, 3, 2),
  c5_n5: runCase(5, 5),
  c5_n6: runCase(6, 5),
};
console.log(JSON.stringify(results));
"""
    out = _run_node(script, str(STATIC / "shell.js"), "")
    for key, last_idx in [("c3_n1", 0), ("c3_n4", 3), ("c3_n7", 6), ("c3_n13", 12), ("c3_n4_with_hidden", 3), ("c5_n6", 5)]:
        assert out[key]["res"]["spanned"] is True, key
        assert out[key]["spannedIdx"] == [last_idx], key
    for key in ("c3_n2", "c3_n3", "c3_n5", "c3_n6", "c5_n5"):
        assert out[key]["res"]["spanned"] is False, key
        assert out[key]["spannedIdx"] == [], key


def test_balance_grid_prefers_live_computed_tracks_and_ignores_zero_px_autofit():
    """Real browser computed CSS grid tracks override stale col hints and ignore 0px auto-fit tracks."""
    script = HARNESS + r"""
global.getComputedStyle = (el) => ({ gridTemplateColumns: el._gtc || "" });
const g3 = makeEl("div", "rlDist");
g3.nodeType = 1;
g3._gtc = "578.6px 578.6px 578.6px 0px";
for (let i = 0; i < 3; i++) g3.appendChild(makeEl("div", "dc" + i));
// Even if caller passes 2 or 0, 3 non-zero tracks -> 3 cards fill 1 row without spanning Island 2
const r3 = SH.balanceGrid(g3, 2);
const spanned3 = g3.children.filter(c => c.classList.contains("orphan-full")).length;

const g2 = makeEl("div", "rlDist2");
g2.nodeType = 1;
g2._gtc = "460px 460px";
for (let i = 0; i < 3; i++) g2.appendChild(makeEl("div", "dc2_" + i));
const r2 = SH.balanceGrid(g2, 0);
const spanned2 = g2.children.map(c => c.classList.contains("orphan-full"));
console.log(JSON.stringify({ r3, spanned3, r2, spanned2 }));
"""
    out = _run_node(script, str(STATIC / "shell.js"), "")
    assert out["r3"] == {"total": 3, "cols": 3, "spanned": False}
    assert out["spanned3"] == 0
    assert out["r2"] == {"total": 3, "cols": 2, "spanned": True}
    assert out["spanned2"] == [False, False, True]
