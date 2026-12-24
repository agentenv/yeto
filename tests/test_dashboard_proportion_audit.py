"""Proportion, offline-export, and Node execution audit for the redesigned RL dashboard.

Exports the multi-island Decoupled DiLoCo mock dataset via ``yeto.dashboard.cli``
to a temporary single-file HTML and verifies:
  1. Single ``<script>`` block, zero ``https?://`` / ``<link`` / ``@import``,
     ``<!--YETO-CSS-->`` replaced, and ``YETO_BUILD`` present.
  2. ``ui.css`` enforces centered ``max-width: 1760px``, ``40px`` chart header /
     ``200px`` plot rules, ``44px`` table row rule, and ``@media print``.
  3. Node execution of the exported single ``<script>`` renders the 6-tab shell
     cleanly with 0 JS exceptions, ``#islSw`` intact, grouped alerts (``<= 3``
     rows on overview), role-split Trainers/Pools tables (no ``not on its tape``
     spam), compact topology SVG with zero lane-text labels, and formatted syncer
     durations (no raw ``87834`` ms).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest

from yeto.dashboard import cli as dashboard_cli
from yeto.dashboard import export as export_mod

REPO_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = REPO_ROOT / "yeto" / "dashboard" / "static"
UI_CSS_PATH = STATIC_DIR / "ui.css"
MOCK_DILOCO_RUN_ENV = "YETO_MOCK_DILOCO_RUN"

_VOID_TAGS = frozenset({
    "area", "base", "br", "col", "embed", "hr", "img", "input",
    "link", "meta", "param", "source", "track", "wbr",
})


def _node_bin() -> str:
    node = shutil.which("node") or (
        "/opt/homebrew/bin/node" if Path("/opt/homebrew/bin/node").exists() else None
    )
    if node is None:
        pytest.skip("node not installed")
    return node


def _write_synthetic_diloco_run(root: Path) -> Path:
    """Self-contained 3-trainer / 4-pool Decoupled DiLoCo fixture used by default
    (set ``YETO_MOCK_DILOCO_RUN`` to audit an external tape directory instead)."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "fleet").mkdir(exist_ok=True)
    (root / "events").mkdir(exist_ok=True)

    t0 = 1_798_031_200.0
    plan = {
        "run": "synthetic-diloco-3x",
        "islands": [
            {
                "index": 0, "learner": 0, "name": "us-west-b200", "substore": "trainer0",
                "gpu": "B200x8", "usd_per_h": 44.8, "trainer_usd_per_h": 44.8,
                "release_every": 2, "max_policy_age": 3,
                "buffer_shards": ["b200-us-0", "mi355x-us-0"],
                "pools": [
                    {"name": "b200-us-sglang", "source_name": "b200-us", "provider": "ssh",
                     "shard_base": "b200-us", "engine": "sglang", "rollout_quant": "fp8", "usd_per_h": 32.0},
                    {"name": "mi355x-us-vllm", "source_name": "mi355x-us", "provider": "nc",
                     "shard_base": "mi355x-us", "engine": "vllm", "rollout_quant": "w4a8", "usd_per_h": 19.6},
                ],
                "miles_samplers": [],
            },
            {
                "index": 1, "learner": 1, "name": "eu-north-h200", "substore": "trainer1",
                "gpu": "H200x8", "usd_per_h": 31.2, "trainer_usd_per_h": 31.2,
                "release_every": 2, "max_policy_age": 3,
                "buffer_shards": ["h200-eu-0"],
                "pools": [
                    {"name": "h200-eu-sglang", "source_name": "h200-eu", "provider": "modal",
                     "shard_base": "h200-eu", "engine": "sglang", "rollout_quant": "bf16", "usd_per_h": 24.5},
                ],
                "miles_samplers": [],
            },
            {
                "index": 2, "learner": 2, "name": "ap-east-b300", "substore": "trainer2",
                "gpu": "B300x8", "usd_per_h": 52.0, "trainer_usd_per_h": 52.0,
                "release_every": 2, "max_policy_age": 3,
                "buffer_shards": ["mi355x-ap-0"],
                "pools": [
                    {"name": "mi355x-ap-spot", "source_name": "mi355x-ap", "provider": "nc",
                     "shard_base": "mi355x-ap", "engine": "vllm", "rollout_quant": "w4a8", "usd_per_h": 19.6},
                ],
                "miles_samplers": [],
            },
        ],
    }
    (root / "fleet" / "plan.json").write_text(json.dumps(plan), encoding="utf-8")

    # Syncer tape (protocol_version 4 merge records, 8 fragments, step 22 quorum_ms = 87834)
    syncer_lines: list[dict] = []
    for r in range(1, 29):
        frag = (r - 1) % 8
        q_ms = 87834 if r == 22 else 12000 + r * 300
        m_ms = 3139 if r == 22 else 2800 + r * 40
        responded = [0, 1] if r in (15, 16) else [0, 1, 2]
        missed = [2] if r in (15, 16) else []
        ts = t0 + r * 180.0
        syncer_lines.append({
            "protocol_version": 4,
            "delta_semantics": "local_minus_raw_anchor",
            "sync/responders": len(responded),
            "sync/quorum": 2,
            "sync/merge_seconds": round(m_ms / 1000.0, 3),
            "sync/global_delta_norm": 0.034,
            "step": r, "fragment": frag, "attempt": 1, "gnorm": 0.034,
            "ms": q_ms + m_ms + 2500, "quorum": 2,
            "expected": [0, 1, 2], "responded": responded, "missed_grace": missed,
            "quorum_ms": q_ms, "grace_ms": 2500, "sync_ms": m_ms, "checkpoint_ms": 1500,
            "time_unix": ts,
        })
    (root / "yeto-tape.jsonl").write_text(
        "\n".join(json.dumps(x) for x in syncer_lines) + "\n", encoding="utf-8"
    )

    fleet_lines = [
        {"event": "island_ready", "time_unix": t0 - 10.0, "island": "syn-l0", "island_id": 0,
         "cloud": "ssh", "region": "us-west", "gpu": "B200", "gpus": 8, "initial": True},
        {"event": "island_ready", "time_unix": t0 - 9.0, "island": "syn-l1", "island_id": 1,
         "cloud": "modal", "region": "eu-north", "gpu": "H200", "gpus": 8, "initial": True},
        {"event": "island_ready", "time_unix": t0 - 8.0, "island": "syn-l2", "island_id": 2,
         "cloud": "ssh", "region": "ap-east", "gpu": "B300", "gpus": 8, "initial": True},
        {"event": "cost_tick", "time_unix": t0 + 5040.0, "total_usd": 360.0, "budget_usd": 450.0,
         "islands": [
             {"island": "syn-l0", "island_id": 0, "rate_usd_h": 44.8, "wall_h": 1.4, "cost_usd": 120.0, "running": True},
             {"island": "syn-l1", "island_id": 1, "rate_usd_h": 31.2, "wall_h": 1.4, "cost_usd": 110.0, "running": True},
             {"island": "syn-l2", "island_id": 2, "rate_usd_h": 52.0, "wall_h": 1.4, "cost_usd": 130.0, "running": True},
         ]},
    ]
    (root / "fleet.jsonl").write_text(
        "\n".join(json.dumps(x) for x in fleet_lines) + "\n", encoding="utf-8"
    )

    for tid in (0, 1, 2):
        ev: list[dict] = [
            {"event": "rl_engine_selected", "island_id": tid, "rl_backend": "miles",
             "rl/outer_sync": True, "time_unix": t0},
            {"event": "rl_policy_release_role", "island_id": tid, "learner_id": tid,
             "num_learners": 3, "own_lane": True, "publisher": True, "time_unix": t0 + 1.0},
            {"event": "rl_driver_start", "island_id": tid,
             "execution_mode": "async-grpo-decoupled", "placement": "external-samplers",
             "time_unix": t0 + 2.0},
        ]
        max_step = 19 if tid == 2 else 22
        for st in range(1, max_step + 1):
            ts = t0 + st * 225.0
            ev.append({
                "event": "rl_round_trained", "island_id": tid, "rollout_id": st - 1,
                "train_step": st, "trained_groups": 16, "trained_samples": 128,
                "policy_age_groups": {"0": 12, "1": 4},
                "reward_mean": 0.3 + st * 0.015, "grad_norm": 2.0, "mean_kl": 0.001,
                "clip_fraction": 0.05, "applied_lrs": [3e-6], "step_seconds": 25.0,
                "tok_per_s": 1800.0, "resp_len_mean": 5000.0, "truncated_frac": 0.02,
                "time_unix": ts,
            })
        ev.append({
            "event": "rl_full_parameter_round", "island_id": tid, "policy_version": max_step,
            "sync/outer_version": 20 if tid == 2 else 25,
            "sync/fragment_versions": [20, 20, 20, 20, 21, 22, 23, 23] if tid == 2 else [25, 25, 26, 27, 21, 22, 23, 24],
            "sync/global_policy_hash": f"0000009f4c2e18b7a630d55e1f4d987c201a5be61a2409f4c2e18b7a630d55e{tid}",
            "time_unix": t0 + max_step * 225.0 + 5.0,
        })
        (root / "events" / f"syn-l{tid}.jsonl").write_text(
            "\n".join(json.dumps(x) for x in ev) + "\n", encoding="utf-8"
        )

    for sid, isl_idx, card, eng in (
        ("b200-us-0", 0, "B200", "sglang"),
        ("mi355x-us-0", 0, "MI355X", "vllm"),
        ("h200-eu-0", 1, "H200", "sglang"),
        ("mi355x-ap-0", 2, "MI355X", "vllm"),
    ):
        s_ev = [
            {"event": "rl_sampler_start", "sampler_id": sid, "island": isl_idx,
             "max_backlog_groups": 32, "provenance": {"card_model": card, "engine": eng, "precision": "fp8"},
             "time_unix": t0 + 5.0},
        ]
        for sr in range(1, 7):
            s_ev.append({
                "event": "rl_sampler_round", "sampler_id": sid, "island": isl_idx,
                "rollout_id": sr - 1, "policy_version": sr, "version_lag": 0,
                "groups": 12, "buffer_end": sr * 12, "generate_s": 90.0,
                "time_unix": t0 + sr * 800.0,
            })
        (root / f"sampler-{sid}.jsonl").write_text(
            "\n".join(json.dumps(x) for x in s_ev) + "\n", encoding="utf-8"
        )
    return root


def _export_via_cli(tapes_dir: Path, out_html: Path) -> str:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")
    dashboard_cli.add_parser(sub)
    args = parser.parse_args([
        "dashboard", "export",
        "--tapes", str(tapes_dir),
        "-o", str(out_html),
    ])
    rc = dashboard_cli.main(args)
    assert rc == 0, f"yeto.dashboard.cli export failed with exit code {rc}"
    assert out_html.is_file() and out_html.stat().st_size > 0
    return out_html.read_text(encoding="utf-8")


class _ScriptTagCounter(HTMLParser):
    """Count real HTML <script> elements (ignoring <script> inside JS comments)."""

    def __init__(self) -> None:
        super().__init__()
        self.data_scripts: int = 0
        self.exec_scripts: int = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "script":
            return
        amap = {k.lower(): (v or "") for k, v in attrs}
        if amap.get("type") == "application/json" and amap.get("id") == "yeto-data":
            self.data_scripts += 1
        else:
            self.exec_scripts += 1


class _BodyTreeParser(HTMLParser):
    """Parse ``<body>...</body>`` into a JSON-serializable element tree for Node."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.in_body = False
        self.in_script = False
        self.body_node: dict = {"tag": "body", "attrs": {}, "children": [], "text": ""}
        self.stack: list[dict] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        amap = {k: ("" if v is None else v) for k, v in attrs}
        if t == "body":
            self.in_body = True
            self.body_node["attrs"] = amap
            self.stack = [self.body_node]
            return
        if not self.in_body:
            return
        if t == "script":
            self.in_script = True
            if amap.get("id") == "yeto-data":
                node = {"tag": t, "attrs": amap, "children": [], "text": ""}
                self.stack[-1]["children"].append(node)
                self.stack.append(node)
            return
        if t in ("noscript", "style"):
            return
        node = {"tag": t, "attrs": amap, "children": [], "text": ""}
        self.stack[-1]["children"].append(node)
        if t not in _VOID_TAGS:
            self.stack.append(node)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "body":
            self.in_body = False
            self.stack.clear()
            return
        if not self.in_body:
            return
        if t == "script":
            self.in_script = False
            if self.stack and self.stack[-1]["tag"] == "script":
                self.stack.pop()
            return
        if t in ("noscript", "style"):
            return
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i]["tag"] == t:
                del self.stack[i:]
                break

    def handle_data(self, data: str) -> None:
        if not self.in_body or not self.stack:
            return
        if self.in_script and self.stack[-1]["tag"] != "script":
            return
        self.stack[-1]["text"] += data


class _HtmlFragmentParser(HTMLParser):
    """Lightweight HTML fragment parser to inspect rendered tables and rows."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[dict] = []
        self.headings: list[str] = []
        self.al_rows: int = 0
        self.drawer_rows: int = 0
        self.hs_items: int = 0
        self._in_tbl: dict | None = None
        self._in_row: list[str] | None = None
        self._in_cell: bool = False
        self._cell_buf: list[str] = []
        self._in_subhdr: bool = False
        self._subhdr_buf: list[str] = []
        self._in_tbody: bool = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        amap = {k: ("" if v is None else v) for k, v in attrs}
        cls = set(amap.get("class", "").split())
        if t == "div" and "al-row" in cls:
            self.al_rows += 1
        if t == "div" and "drawer-row" in cls:
            self.drawer_rows += 1
        if t == "div" and "hs-item" in cls:
            self.hs_items += 1
        if "subtbl-hdr" in cls or t in ("h3", "h4"):
            self._in_subhdr = True
            self._subhdr_buf = []
        if t == "table":
            self._in_tbl = {"cls": amap.get("class", ""), "headers": [], "rows": []}
            self.tables.append(self._in_tbl)
        elif t == "tbody":
            self._in_tbody = True
        elif t == "tr" and self._in_tbl is not None:
            self._in_row = []
        elif t in ("th", "td") and self._in_row is not None:
            self._in_cell = True
            self._cell_buf = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if self._in_subhdr and t in ("div", "h3", "h4"):
            txt = " ".join("".join(self._subhdr_buf).split())
            if txt:
                self.headings.append(txt)
            self._in_subhdr = False
        if t in ("th", "td") and self._in_cell:
            assert self._in_row is not None
            self._in_row.append(" ".join("".join(self._cell_buf).split()))
            self._in_cell = False
        elif t == "tr" and self._in_tbl is not None and self._in_row is not None:
            if not self._in_tbody and not self._in_tbl["headers"]:
                self._in_tbl["headers"] = self._in_row
            else:
                self._in_tbl["rows"].append(self._in_row)
            self._in_row = None
        elif t == "tbody":
            self._in_tbody = False
        elif t == "table":
            self._in_tbl = None

    def handle_data(self, data: str) -> None:
        if self._in_subhdr:
            self._subhdr_buf.append(data)
        if self._in_cell:
            self._cell_buf.append(data)


def _parse_fragment(html: str) -> _HtmlFragmentParser:
    p = _HtmlFragmentParser()
    p.feed(html)
    return p


def _parse_svg_path_points(d: str) -> list[tuple[float, float]]:
    """Sample M/L/C/Q SVG path commands into a dense polyline for collision checks."""
    tokens = re.findall(r"[MLCQ]|[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", d or "")
    pts: list[tuple[float, float]] = []
    cmd = ""
    i = 0
    cur = (0.0, 0.0)
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("M", "L", "C", "Q"):
            cmd = tok
            i += 1
            continue
        if cmd in ("M", "L"):
            p = (float(tokens[i]), float(tokens[i + 1]))
            pts.append(p)
            cur = p
            i += 2
        elif cmd == "Q":
            c1 = (float(tokens[i]), float(tokens[i + 1]))
            p2 = (float(tokens[i + 2]), float(tokens[i + 3]))
            for s in range(1, 17):
                t = s / 16.0
                mt = 1.0 - t
                x = mt * mt * cur[0] + 2 * mt * t * c1[0] + t * t * p2[0]
                y = mt * mt * cur[1] + 2 * mt * t * c1[1] + t * t * p2[1]
                pts.append((x, y))
            cur = p2
            i += 4
        elif cmd == "C":
            c1 = (float(tokens[i]), float(tokens[i + 1]))
            c2 = (float(tokens[i + 2]), float(tokens[i + 3]))
            p3 = (float(tokens[i + 4]), float(tokens[i + 5]))
            for s in range(1, 17):
                t = s / 16.0
                mt = 1.0 - t
                x = (mt ** 3) * cur[0] + 3 * (mt ** 2) * t * c1[0] + 3 * mt * (t ** 2) * c2[0] + (t ** 3) * p3[0]
                y = (mt ** 3) * cur[1] + 3 * (mt ** 2) * t * c1[1] + 3 * mt * (t ** 2) * c2[1] + (t ** 3) * p3[1]
                pts.append((x, y))
            cur = p3
            i += 6
        else:
            i += 1
    return pts


def _seg_intersects_aabb(
    a: tuple[float, float], b: tuple[float, float], box: dict[str, float]
) -> bool:
    """Liang-Barsky segment-vs-AABB intersection check."""
    x0, y0, x1, y1 = box["x0"], box["y0"], box["x1"], box["y1"]
    dx, dy = b[0] - a[0], b[1] - a[1]
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, a[0] - x0),
        (dx, x1 - a[0]),
        (-dy, a[1] - y0),
        (dy, y1 - a[1]),
    ):
        if p == 0.0:
            if q < 0.0:
                return False
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 <= t1


NODE_AUDIT_HARNESS = r"""
const fs = require("fs");
const htmlPath = process.argv[2];
const treePath = process.argv[3];
const html = fs.readFileSync(htmlPath, "utf8");
const bodyTree = JSON.parse(fs.readFileSync(treePath, "utf8"));

const appM = html.match(/<script>\n([\s\S]*?)\n<\/script>/);
if (!appM) throw new Error("Missing inline executable <script> block");
const appCode = appM[1];

const byId = {};
const svgCreated = [];
const domCreated = [];
const jsErrors = [];
const consoleErrors = [];
const timers = [];

function makeClassList(el) {
  const s = new Set();
  return {
    _s: s,
    add(...xs) { xs.forEach(x => { if (x) s.add(x); }); el.className = Array.from(s).join(" "); },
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

function isEffectivelyHidden(el) {
  let cur = el;
  while (cur) {
    if (cur.hidden) return true;
    if (cur.style && cur.style.display === "none") return true;
    cur = cur.parentNode;
  }
  return false;
}

function matchesSimple(el, sel) {
  if (!el || !el.tagName) return false;
  sel = sel.trim();
  if (!sel) return false;
  if (sel.includes(",")) return sel.split(",").some(part => matchesSimple(el, part));
  // Handle single compound selector like tag.cls[attr="val"] or [attr] or #id
  const idM = sel.match(/#([A-Za-z0-9_-]+)/);
  if (idM && el.id !== idM[1]) return false;
  const tagM = sel.match(/^([A-Za-z0-9_-]+)/);
  if (tagM && el.tagName.toLowerCase() !== tagM[1].toLowerCase()) return false;
  const clsMs = sel.match(/\.[A-Za-z0-9_-]+/g) || [];
  for (const c of clsMs) {
    if (!el.classList.contains(c.slice(1))) return false;
  }
  const attrRe = /\[([A-Za-z0-9_-]+)(?:=(?:"([^"]*)"|'([^']*)'|([^\]]*)))?\]/g;
  let am;
  while ((am = attrRe.exec(sel)) !== null) {
    const val = el.getAttribute(am[1]);
    if (val === null) return false;
    const want = am[2] !== undefined ? am[2] : am[3] !== undefined ? am[3] : am[4];
    if (want !== undefined && val !== want) return false;
  }
  return true;
}

function makeEl(tag, attrs, text) {
  const el = {
    tagName: String(tag || "div").toUpperCase(),
    tag: String(tag || "div").toLowerCase(),
    id: "",
    className: "",
    _innerHTML: "",
    textContent: text || "",
    hidden: false,
    open: false,
    style: {},
    dataset: {},
    attrs: {},
    children: [],
    parentNode: null,
    listeners: {},
    _customWidth: null,
    get innerHTML() { return this._innerHTML; },
    set innerHTML(v) {
      this._innerHTML = String(v == null ? "" : v);
      this.children = [];
      // Register dynamic child nodes with id="..." (e.g. #rcG, #rcCh, #rcW, #rcPv, #rf*, #brkDet)
      // and <button> children inside #islSw so chartTs/YetoShell/breakers can query them faithfully.
      if (this.id === "islSw") {
        const btnRe = /<button\b([^>]*)>([\s\S]*?)<\/button>/gi;
        let bm;
        while ((bm = btnRe.exec(this._innerHTML)) !== null) {
          const bAttrs = {};
          const aRe = /([A-Za-z0-9_-]+)(?:="([^"]*)")?/g;
          let am;
          while ((am = aRe.exec(bm[1])) !== null) bAttrs[am[1]] = am[2] == null ? "" : am[2];
          const btn = makeEl("button", bAttrs, bm[2].replace(/<[^>]+>/g, ""));
          btn.parentNode = this;
          this.children.push(btn);
        }
      } else if (/\bid="[^"]+"/.test(this._innerHTML)) {
        const idTagRe = /<([A-Za-z0-9_-]+)\b([^>]*\bid="([^"]+)"[^>]*)>/g;
        let im;
        while ((im = idTagRe.exec(this._innerHTML)) !== null) {
          const ctag = im[1].toLowerCase();
          const attrStr = im[2];
          const cid = im[3];
          if (cid === this.id) continue;
          const cAttrs = {};
          const aRe = /([A-Za-z0-9_-]+)(?:="([^"]*)")?/g;
          let am;
          while ((am = aRe.exec(attrStr)) !== null) cAttrs[am[1]] = am[2] == null ? "" : am[2];
          const child = makeEl(ctag, cAttrs, "");
          if (ctag === "details") child.open = /\bopen\b/.test(attrStr);
          child.parentNode = this;
          this.children.push(child);
          byId[cid] = child;
        }
      }
    },
    get clientWidth() {
      if (isEffectivelyHidden(this)) return 0;
      if (this._customWidth != null) return this._customWidth;
      if (this.classList.contains("cw") || this.classList.contains("cc")) return 420;
      if (this.id === "topo" || this.id === "rFleet" || this.id === "rCost") return 1200;
      return 1200;
    },
    get offsetWidth() { return this.clientWidth; },
    get offsetHeight() { return isEffectivelyHidden(this) ? 0 : 200; },
    setAttribute(k, v) {
      const sv = String(v);
      this.attrs[k] = sv;
      if (k === "id") { this.id = sv; if (sv) byId[sv] = this; }
      else if (k === "class") {
        this.classList._s.clear();
        sv.split(/\s+/).filter(Boolean).forEach(c => this.classList.add(c));
      } else if (k === "hidden") {
        this.hidden = true;
      } else if (k.startsWith("data-")) {
        const dk = k.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
        this.dataset[dk] = sv;
      }
    },
    getAttribute(k) {
      if (k === "id") return this.id || null;
      if (k === "class") return this.className || null;
      return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null;
    },
    removeAttribute(k) {
      delete this.attrs[k];
      if (k === "hidden") this.hidden = false;
    },
    appendChild(c) {
      if (c.parentNode && c.parentNode.children) {
        const idx = c.parentNode.children.indexOf(c);
        if (idx >= 0) c.parentNode.children.splice(idx, 1);
      }
      c.parentNode = this;
      this.children.push(c);
      if (c.id) byId[c.id] = c;
      return c;
    },
    removeChild(c) {
      const idx = this.children.indexOf(c);
      if (idx >= 0) this.children.splice(idx, 1);
      c.parentNode = null;
      return c;
    },
    insertBefore(c, ref) {
      c.parentNode = this;
      const idx = ref ? this.children.indexOf(ref) : -1;
      if (idx >= 0) this.children.splice(idx, 0, c);
      else this.children.push(c);
      if (c.id) byId[c.id] = c;
      return c;
    },
    contains(other) {
      let cur = other;
      while (cur) { if (cur === this) return true; cur = cur.parentNode; }
      return false;
    },
    closest(sel) {
      let cur = this;
      while (cur) { if (matchesSimple(cur, sel)) return cur; cur = cur.parentNode; }
      return null;
    },
    addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); },
    removeEventListener(ev, fn) {
      if (!this.listeners[ev]) return;
      this.listeners[ev] = this.listeners[ev].filter(f => f !== fn);
    },
    dispatchEvent(ev) {
      const list = this.listeners[ev.type] || [];
      list.forEach(fn => fn(ev));
    },
    click() {
      if (typeof this.onclick === "function") this.onclick({ target: this, currentTarget: this, preventDefault() {}, stopPropagation() {} });
      let cur = this;
      while (cur) {
        (cur.listeners.click || []).forEach(fn => fn({ target: this, currentTarget: cur, preventDefault() {}, stopPropagation() {} }));
        cur = cur.parentNode;
      }
    },
    scrollIntoView() {},
    focus() {},
    getBoundingClientRect() {
      const w = this.clientWidth;
      return { left: 0, top: 0, right: w, bottom: w ? 344 : 0, width: w, height: w ? 344 : 0 };
    },
    querySelectorAll(sel) {
      const out = [];
      function walk(node) {
        for (const c of node.children) {
          if (matchesSimple(c, sel)) out.push(c);
          walk(c);
        }
      }
      walk(this);
      return out;
    },
    querySelector(sel) {
      return this.querySelectorAll(sel)[0] || null;
    },
  };
  el.classList = makeClassList(el);
  if (attrs) {
    Object.keys(attrs).forEach(k => el.setAttribute(k, attrs[k]));
  }
  return el;
}

function hydrate(spec) {
  const el = makeEl(spec.tag, spec.attrs, spec.text);
  (spec.children || []).forEach(c => el.appendChild(hydrate(c)));
  return el;
}

const htmlEl = makeEl("html", { lang: "en", "data-theme": "dark" }, "");
const bodyEl = hydrate(bodyTree);
htmlEl.appendChild(bodyEl);

const docListeners = {};
const winListeners = {};
const store = {};

global.location = { hash: "", href: "file:///mock-diloco-export.html", protocol: "file:" };
global.navigator = { userAgent: "node-audit" };
global.localStorage = {
  getItem(k) { return Object.prototype.hasOwnProperty.call(store, k) ? store[k] : null; },
  setItem(k, v) { store[k] = String(v); },
  removeItem(k) { delete store[k]; },
};
global.document = {
  documentElement: htmlEl,
  body: bodyEl,
  title: "yeto dashboard",
  hidden: false,
  getElementById(id) { return byId[id] || null; },
  querySelectorAll(sel) { return bodyEl.querySelectorAll(sel); },
  querySelector(sel) { return bodyEl.querySelector(sel); },
  addEventListener(ev, fn) { (docListeners[ev] = docListeners[ev] || []).push(fn); },
  createElementNS(ns, tag) { const n = makeEl(tag, {}, ""); svgCreated.push(n); return n; },
  createElement(tag) { const n = makeEl(tag, {}, ""); domCreated.push(n); return n; },
};
global.window = {
  innerWidth: 1440,
  innerHeight: 900,
  location: global.location,
  document: global.document,
  localStorage: global.localStorage,
  matchMedia() { return { matches: false, addEventListener() {} }; },
  getComputedStyle() { return { getPropertyValue() { return ""; } }; },
  addEventListener(ev, fn) { (winListeners[ev] = winListeners[ev] || []).push(fn); },
  print() {},
};
global.setInterval = () => 0;
global.clearInterval = () => {};
global.setTimeout = (fn) => { timers.push(fn); return timers.length; };
global.clearTimeout = () => {};
global.requestAnimationFrame = (fn) => { fn(); return 0; };

const origConsoleError = console.error;
console.error = (...args) => { consoleErrors.push(args.map(String).join(" ")); };

try {
  eval(appCode);
} catch (err) {
  jsErrors.push("BOOT: " + (err && err.stack ? err.stack : String(err)));
}

const shell = typeof YetoShell !== "undefined" ? YetoShell : global.window.YetoShell;
const ui = typeof YetoUI !== "undefined" ? YetoUI : global.window.YetoUI;
const topoD = typeof YetoTopoD !== "undefined" ? YetoTopoD : global.window.YetoTopoD;

// Capture initial Overview state
const initialView = shell ? shell.currentView() : null;
const viewTabNodes = byId.viewTabs ? byId.viewTabs.querySelectorAll("[data-view]") : [];
const tabSummary = viewTabNodes.map(b => ({
  view: b.getAttribute("data-view"),
  label: b.textContent.trim(),
  hidden: !!b.hidden,
  selected: b.getAttribute("aria-selected"),
}));

const viewPanelNodes = bodyEl.querySelectorAll(".view[data-view]");
const viewPanelNames = viewPanelNodes.map(v => v.getAttribute("data-view"));

// Cycle through every workspace tab cleanly, recording state & errors
const tabWalk = {};
const viewsToVisit = ["overview", "islands", "sync", "training", "cost", "ops"];
for (const v of viewsToVisit) {
  try {
    shell.goView(v);
    const panel = viewPanelNodes.find(n => n.getAttribute("data-view") === v);
    const hiddenOthers = viewPanelNodes
      .filter(n => n.getAttribute("data-view") !== v)
      .every(n => n.hidden === true);
    tabWalk[v] = {
      current: shell.currentView(),
      hash: global.location.hash,
      panelVisible: !!(panel && !panel.hidden),
      hiddenOthers,
    };
  } catch (err) {
    jsErrors.push("TAB(" + v + "): " + (err && err.stack ? err.stack : String(err)));
  }
}

// Verify #/ops?focus=breakers expands #brkBox & #brkDet
let breakersFocus = null;
try {
  shell.goView("ops", { focus: "breakers" });
  breakersFocus = {
    view: shell.currentView(),
    hash: global.location.hash,
    brkBoxHidden: byId.brkBox ? !!byId.brkBox.hidden : null,
    brkDetOpen: byId.brkDet ? !!byId.brkDet.open : null,
  };
} catch (err) {
  jsErrors.push("BREAKERS_FOCUS: " + (err && err.stack ? err.stack : String(err)));
}

// Verify #islSw scope bar switching (click Island 0, Island 1, Fleet)
let islSwAudit = null;
try {
  shell.goView("islands");
  const sw = byId.islSw;
  const swHtml = sw ? sw.innerHTML : "";
  const swKeys = [];
  const kRe = /data-k="([^"]+)"/g;
  let km;
  while ((km = kRe.exec(swHtml)) !== null) swKeys.push(km[1]);
  // Click first non-fleet island via goView("islands", {island: "0"})
  shell.goView("islands", { island: "0" });
  islSwAudit = {
    exists: !!sw,
    hidden: sw ? !!sw.hidden : true,
    keys: swKeys,
    html: swHtml,
    afterIslandHash: global.location.hash,
  };
} catch (err) {
  jsErrors.push("ISLSW: " + (err && err.stack ? err.stack : String(err)));
}

// Return to Sync and exercise Fragment Matrix "Show versions" toggle
let syncAudit = null;
try {
  shell.goView("sync");
  const fmHost = domCreated.find(n => n.id === "syncMatrix") || byId.syncMatrix || byId.syncHero;
  const matrixLag = domCreated.map(n => n.innerHTML).filter(h => /class="fm"/.test(h)).join("") || (byId.syncHero ? byId.syncHero.innerHTML : "");
  if (fmHost && fmHost.listeners && fmHost.listeners.click && fmHost.listeners.click.length) {
    fmHost.listeners.click[0]({ target: { closest: () => ({ id: "fmVerBtn" }) } });
  }
  const matrixVer = domCreated.map(n => n.innerHTML).filter(h => /class="fm"/.test(h)).join("") || (byId.syncHero ? byId.syncHero.innerHTML : "");
  if (fmHost && fmHost.listeners && fmHost.listeners.click && fmHost.listeners.click.length) {
    fmHost.listeners.click[0]({ target: { closest: () => ({ id: "fmVerBtn" }) } });
  }
  const matrixRestored = domCreated.map(n => n.innerHTML).filter(h => /class="fm"/.test(h)).join("") || (byId.syncHero ? byId.syncHero.innerHTML : "");
  syncAudit = {
    matrixHost: topoD && topoD._matrixHost ? topoD._matrixHost() : null,
    syncBoxHidden: byId.syncerBox ? !!byId.syncerBox.hidden : null,
    syncerHtml: byId.syncer ? byId.syncer.innerHTML : "",
    matrixLag,
    matrixVer,
    matrixRestored,
  };
} catch (err) {
  jsErrors.push("SYNC: " + (err && err.stack ? err.stack : String(err)));
}

// Return to Overview, test Alert Drawer + resize + Show All
let drawerAudit = null;
try {
  shell.goView("overview");
  shell.openDrawer();
  const opened = shell.isDrawerOpen() && !byId.alertDrawer.hidden;
  const drawerHtml = byId.alertDrawerBody ? byId.alertDrawerBody.innerHTML : "";
  const drawerCount = byId.alertDrawerCount ? byId.alertDrawerCount.textContent : "";
  shell.closeDrawer();
  const closed = !shell.isDrawerOpen() && byId.alertDrawer.hidden;
  drawerAudit = { opened, closed, drawerCount, drawerHtml };
} catch (err) {
  jsErrors.push("DRAWER: " + (err && err.stack ? err.stack : String(err)));
}

try {
  shell.setShowAll(true);
  shell.setShowAll(false);
  (winListeners.resize || []).forEach(fn => fn());
  timers.forEach(fn => { try { fn(); } catch (e) { jsErrors.push("TIMER: " + e); } });
} catch (err) {
  jsErrors.push("RESIZE_SHOWALL: " + (err && err.stack ? err.stack : String(err)));
}

// Re-walk the latest rendered topology SVG geometry
const topoSvgs = svgCreated.filter(n => n.tag === "svg" && /to syncer|to trainers/.test(n.attrs["aria-label"] || ""));
const topoSvg = topoSvgs[topoSvgs.length - 1] || null;
function walkSvg(n, tx, ty, hidden, out) {
  if (!n) return;
  const isHidden = hidden || n.attrs.display === "none" || n.attrs.visibility === "hidden";
  let dx = tx, dy = ty;
  const m = /^translate\(([-0-9.]+)[,\s]+([-0-9.]+)\)/.exec(n.attrs.transform || "");
  if (m) { dx += Number(m[1]); dy += Number(m[2]); }
  if (!isHidden && n.tag === "text" && String(n.textContent || "").trim()) {
    const x = dx + Number(n.attrs.x || 0);
    const y = dy + Number(n.attrs.y || 0);
    const txt = String(n.textContent || "");
    const w = txt.length * 6.2;
    const anchor = n.attrs["text-anchor"] || "start";
    const x0 = anchor === "end" ? x - w : anchor === "middle" ? x - w / 2 : x;
    out.texts.push({ txt, x0, y0: y - 10, x1: x0 + w, y1: y + 2, x, y });
  }
  if (!isHidden && n.tag === "path" && n.attrs["data-lane"]) {
    out.lanes.push({
      lane: n.attrs["data-lane"],
      island: n.attrs["data-island"],
      d: n.attrs.d || "",
    });
  }
  if (!isHidden && n.attrs["data-freshness-strip"] != null) {
    out.strips.push({ island: n.attrs["data-freshness-strip"], cells: (n.children || []).length });
  }
  if (!isHidden && n.attrs["data-island-id"] != null) {
    const lineYs = new Set();
    function collectLines(c, h2) {
      if (!c) return;
      const ih = h2 || c.attrs.display === "none";
      if (!ih && c.tag === "text" && String(c.textContent || "").trim()) {
        lineYs.add(Math.round(Number(c.attrs.y || 0) / 12));
      }
      (c.children || []).forEach(k => collectLines(k, ih));
    }
    collectLines(n, false);
    out.islandLineCounts.push({ id: n.attrs["data-island-id"], lines: lineYs.size });
  }
  (n.children || []).forEach(c => walkSvg(c, dx, dy, isHidden, out));
}
const topoGeom = { texts: [], lanes: [], strips: [], islandLineCounts: [] };
walkSvg(topoSvg, 0, 0, false, topoGeom);

// Verify no SVG carries a 1.4x maxWidth cap
const cappedSvgs = svgCreated.filter(n => n.tag === "svg" && n.style && n.style.maxWidth).length;

// Verify YetoShell.balanceGrid no-orphan span
const gridTest = makeEl("div", { id: "__orphanTest" }, "");
for (let i = 0; i < 4; i++) gridTest.appendChild(makeEl("div", { class: "cc" }, ""));
const balRes = shell.balanceGrid(gridTest, 3);
const orphanSpanned = gridTest.children[3].classList.contains("orphan-full") &&
  gridTest.children[3].style.gridColumn === "1 / -1";

console.error = origConsoleError;

process.stdout.write(JSON.stringify({
  jsErrors,
  consoleErrors,
  initialView,
  tabSummary,
  viewPanelNames,
  tabWalk,
  breakersFocus,
  islSwAudit,
  healthStrip: {
    statsHtml: byId.hsStats ? byId.hsStats.innerHTML : "",
    issueBtnText: byId.issueBtn ? byId.issueBtn.innerHTML : "",
    issueBtnClass: byId.issueBtn ? byId.issueBtn.className : "",
    navSub: byId.navSub ? byId.navSub.textContent : "",
  },
  alerts: {
    hidden: byId.alertBox ? !!byId.alertBox.hidden : true,
    html: byId.alertBox ? byId.alertBox.innerHTML : "",
  },
  drawerAudit,
  rNodes: {
    html: byId.rNodes ? byId.rNodes.innerHTML : "",
    note: byId.rNodesNote ? byId.rNodesNote.textContent : "",
  },
  topology: {
    boxHidden: byId.topoBox ? !!byId.topoBox.hidden : true,
    viewBox: topoSvg ? topoSvg.attrs.viewBox : null,
    layout: topoD && topoD._layout ? topoD._layout() : null,
    legendHtml: byId.topoLg ? byId.topoLg.innerHTML : "",
    noteText: byId.topoNote ? byId.topoNote.textContent : "",
    noteHtml: byId.topoNote ? byId.topoNote.innerHTML : "",
    geom: topoGeom,
  },
  syncAudit,
  training: {
    chipsHidden: byId.rFleetChips ? !!byId.rFleetChips.hidden : true,
    chipsHtml: byId.rFleetChips ? byId.rFleetChips.innerHTML : "",
    fleetHtml: byId.rFleet ? byId.rFleet.innerHTML : "",
  },
  cost: {
    kpisHtml: byId.rCostK ? byId.rCostK.innerHTML : "",
    chartsHtml: byId.rCost ? byId.rCost.innerHTML : "",
    rcPvHtml: byId.rcPv ? byId.rcPv.innerHTML : "",
    rcChHtml: byId.rcCh ? byId.rcCh.innerHTML : "",
    noneHtml: byId.rCostNone ? byId.rCostNone.innerHTML : "",
  },
  cappedSvgs,
  orphanCheck: { balRes, orphanSpanned },
}));
"""


@pytest.fixture(scope="module")
def exported_diloco(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Export the synthetic Decoupled DiLoCo fixture (or ``YETO_MOCK_DILOCO_RUN``
    when explicitly set) via ``yeto.dashboard.cli`` once per module."""
    work = tmp_path_factory.mktemp("proportion_audit")
    env_dir = os.environ.get(MOCK_DILOCO_RUN_ENV)
    if env_dir:
        tapes_dir = Path(env_dir)
        assert tapes_dir.is_dir(), f"{MOCK_DILOCO_RUN_ENV} does not exist: {tapes_dir}"
        used_external = True
    else:
        tapes_dir = _write_synthetic_diloco_run(work / "synthetic-diloco-run")
        used_external = False
    out_html = work / "mock-diloco-export.html"
    html = _export_via_cli(tapes_dir, out_html)

    data_m = re.search(
        r'<script type="application/json" id="yeto-data">([\s\S]*?)</script>', html
    )
    assert data_m is not None, "Exported HTML missing #yeto-data script block"
    data = json.loads(data_m.group(1))
    return {
        "work": work,
        "html_path": out_html,
        "html": html,
        "data": data,
        "used_external": used_external,
    }


def test_cli_export_offline_single_script_and_markers(exported_diloco: dict) -> None:
    """Verify #1: single <script> block, zero https?:// / <link / @import,
    <!--YETO-CSS--> replaced, and YETO_BUILD present."""
    html = exported_diloco["html"]

    # Unresolved placeholders must all be replaced
    assert "<!--YETO-CSS-->" not in html
    assert "<!--YETO-APP-->" not in html
    assert "<!--YETO-DATA-->" not in html

    # Strict offline zero-network guarantees
    assert not re.search(r"https?://", html), "Exported HTML contains literal http(s):// URL"
    assert "<link" not in html.lower(), "Exported HTML contains external <link> tag"
    assert "@import" not in html.lower(), "Exported HTML contains CSS @import"

    # Exactly one inline executable <script> block (plus one application/json data block)
    exec_scripts = re.findall(r"<script>\n([\s\S]*?)\n</script>", html)
    assert len(exec_scripts) == 1, f"Expected 1 executable <script> block, got {len(exec_scripts)}"
    sc = _ScriptTagCounter()
    sc.feed(html)
    assert sc.exec_scripts == 1, f"Expected 1 executable <script> element, got {sc.exec_scripts}"
    assert sc.data_scripts == 1, f"Expected 1 #yeto-data <script> element, got {sc.data_scripts}"

    bundle = exec_scripts[0]
    expected_build = export_mod.build_id()
    assert f'var YETO_BUILD="{expected_build}";' in bundle

    # Verify load order inside the single <script> block
    markers = [
        "var YetoUI=",
        "var YetoShell=",
        "var YetoTbl=",
        "var YetoExt=",
        "var YetoTopo=",
        "var YetoTopoD=",
        "var YetoBrk=",
    ]
    positions = [bundle.index(m) for m in markers]
    assert positions == sorted(positions), f"Script bundle load order broken: {dict(zip(markers, positions))}"


def test_ui_css_proportion_and_print_rules(exported_diloco: dict) -> None:
    """Verify #2: ui.css (and inlined export style) contains centered max-width: 1760px,
    40px chart header / 200px plot rules, 44px table row rule, and @media print."""
    css = UI_CSS_PATH.read_text(encoding="utf-8")
    html = exported_diloco["html"]

    # Must be inlined verbatim inside the exported HTML
    assert css in html, "yeto/dashboard/static/ui.css is not inlined into exported HTML"

    # Centered max-width: 1760px container (P-a)
    assert re.search(r"--shell-max\s*:\s*1760px\s*;", css)
    container_m = re.search(r"\.container\s*\{([^}]*)\}", css, re.S)
    assert container_m is not None, "Missing .container rule in ui.css"
    container_body = container_m.group(1)
    assert re.search(r"max-width\s*:\s*(?:var\(--shell-max\)|1760px)", container_body)
    assert re.search(r"margin-inline\s*:\s*auto|margin\s*:\s*0\s+auto", container_body)

    # 40px fixed ChartCard header & 200px plot height (P-e / P-f)
    assert re.search(r"--chart-hdr-h\s*:\s*40px\s*;", css)
    assert re.search(r"--chart-plot-h\s*:\s*200px\s*;", css)
    hdr_m = re.search(r"\.cc-hdr\s*\{([^}]*)\}", css, re.S)
    assert hdr_m is not None and re.search(r"height\s*:\s*(?:var\(--chart-hdr-h\)|40px)", hdr_m.group(1))
    cw_m = re.search(r"\.cw\s*\{([^}]*)\}", css, re.S)
    assert cw_m is not None and re.search(r"(?:min-)?height\s*:\s*(?:var\(--chart-plot-h\)|200px)", cw_m.group(1))

    # 44px compact table row height (P-h)
    assert re.search(r"--row-h\s*:\s*44px\s*;", css)
    assert re.search(
        r"table\.c\s+tbody\s+tr\s*,\s*table\.nt\s+tbody\s+tr\s*\{[^}]*height\s*:\s*(?:var\(--row-h\)|44px)",
        css,
        re.S,
    )

    # Print / show-all stacking rules
    print_m = re.search(r"@media\s+print\s*\{([\s\S]*)\}\s*$", css)
    assert print_m is not None, "Missing @media print block in ui.css"
    assert ".view[hidden]" in print_m.group(1)

    # Companion proportion invariants: 48px health strip, orphan span, 7fr:5fr pair, seq ramp
    assert re.search(r"--health-h\s*:\s*48px\s*;", css)
    assert re.search(r"\.orphan-full\s*\{[^}]*grid-column\s*:\s*1\s*/\s*-1", css, re.S)
    assert re.search(r"\.trrel\s*\{[^}]*7fr[^}]*5fr", css, re.S)
    assert "--seq-0:" in css and "--seq-5:" in css and ".seq-bar" in css


def test_node_execution_six_tab_shell_and_proportion_audit(exported_diloco: dict) -> None:
    """Verify #3: Node execution of the exported single <script> renders the 6-tab
    shell cleanly with 0 JS exceptions, #islSw intact, grouped alerts (<= 3 rows),
    role-split Trainers/Pools tables (no 'not on its tape' spam), compact topology
    SVG with zero lane-text labels, and formatted syncer durations (no raw 87834 ms)."""
    node = _node_bin()
    work: Path = exported_diloco["work"]
    html: str = exported_diloco["html"]
    html_path: Path = exported_diloco["html_path"]
    data: dict = exported_diloco["data"]

    # Build faithful DOM tree from the actual exported HTML
    parser = _BodyTreeParser()
    parser.feed(html)
    tree_path = work / "body_tree.json"
    tree_path.write_text(json.dumps(parser.body_node), encoding="utf-8")

    harness_path = work / "audit_harness.js"
    harness_path.write_text(NODE_AUDIT_HARNESS, encoding="utf-8")

    res = subprocess.run(
        [node, str(harness_path), str(html_path), str(tree_path)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert res.returncode == 0, f"Node audit failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    out = json.loads(res.stdout)

    # 1. Zero JS exceptions across boot, all 6 tabs, drawer, scope switch, toggle, resize
    assert out["jsErrors"] == [], f"Uncaught JS exceptions during audit: {out['jsErrors']}"
    assert out["consoleErrors"] == [], f"Unexpected console.error calls: {out['consoleErrors']}"

    # 2. 6-tab shell cleanly rendered & hash-routed
    expected_views = ["overview", "islands", "sync", "training", "cost", "ops"]
    assert out["initialView"] == "overview"
    assert [t["view"] for t in out["tabSummary"]] == expected_views
    assert out["viewPanelNames"] == expected_views
    # Sync tab MUST be visible because the run has syncer merges
    sync_tab = next(t for t in out["tabSummary"] if t["view"] == "sync")
    assert sync_tab["hidden"] is False, "Sync tab unexpectedly hidden on Decoupled DiLoCo run"
    for v in expected_views:
        step = out["tabWalk"][v]
        assert step["current"] == v, f"goView({v}) landed on {step}"
        assert step["panelVisible"] is True, f"View panel {v!r} stayed hidden"
        assert step["hiddenOthers"] is True, f"Other views stayed visible on {v!r}"
        assert step["hash"] == f"#/{v}", f"Unexpected hash for {v!r}: {step['hash']}"

    # Breakers focus routes cleanly to Ops and expands #brkBox / #brkDet
    assert out["breakersFocus"]["view"] == "ops"
    assert out["breakersFocus"]["hash"] == "#/ops?focus=breakers"
    if data.get("page", {}).get("breakers"):
        assert out["breakersFocus"]["brkBoxHidden"] is False
        assert out["breakersFocus"]["brkDetOpen"] is True

    # 3. #islSw persistent global scope bar intact
    isl_sw = out["islSwAudit"]
    assert isl_sw["exists"] is True and isl_sw["hidden"] is False, isl_sw
    assert len(isl_sw["keys"]) >= 3, f"Expected Fleet + islands in #islSw, got {isl_sw['keys']}"
    assert isl_sw["afterIslandHash"] == "#/island/0"

    # 4. Sticky Health Strip (<= 5 stats) & grouped alerts (<= 3 rows on Overview, full in Drawer)
    hs_parsed = _parse_fragment(out["healthStrip"]["statsHtml"])
    assert 1 <= hs_parsed.hs_items <= 5, f"Expected 1..5 health strip stats, got {hs_parsed.hs_items}"

    raw_alerts = data.get("overview", {}).get("alerts", [])
    assert len(raw_alerts) >= 4, f"Expected multi-alert dataset, got {len(raw_alerts)} raw alerts"
    assert out["alerts"]["hidden"] is False
    al_parsed = _parse_fragment(out["alerts"]["html"])
    assert 1 <= al_parsed.al_rows <= 3, (
        f"Overview #alertBox must group alerts to <= 3 rows (got {al_parsed.al_rows}): "
        f"{out['alerts']['html']}"
    )
    assert out["drawerAudit"]["opened"] is True and out["drawerAudit"]["closed"] is True
    drawer_parsed = _parse_fragment(out["drawerAudit"]["drawerHtml"])
    assert drawer_parsed.drawer_rows >= len(raw_alerts), (
        f"Alert Drawer must retain all {len(raw_alerts)} verbatim alerts, got {drawer_parsed.drawer_rows}"
    )

    # 5. Role-split Trainers / Pools tables in #rNodes (zero visible 'not on its tape' spam)
    rnodes_html = out["rNodes"]["html"]
    rn_parsed = _parse_fragment(rnodes_html)
    assert len(rn_parsed.tables) >= 2, (
        f"Expected role-split Trainers & Pools tables (>=2 tables in #rNodes), got {len(rn_parsed.tables)}"
    )
    joined_headings = " | ".join(rn_parsed.headings).lower()
    assert "trainer" in joined_headings and "pool" in joined_headings, (
        f"Expected Trainers & Pools sub-table headings in #rNodes, got {rn_parsed.headings}"
    )
    trainers_tbl, pools_tbl = rn_parsed.tables[0], rn_parsed.tables[1]
    assert len(trainers_tbl["rows"]) == 3, f"Expected 3 trainers, got {len(trainers_tbl['rows'])}"
    assert len(pools_tbl["rows"]) == 4, f"Expected 4 sampler pools, got {len(pools_tbl['rows'])}"
    trainers_text = " ".join(" ".join(r) for r in trainers_tbl["rows"])
    pools_text = " ".join(" ".join(r) for r in pools_tbl["rows"])
    visible_rnodes_lower = (
        " ".join(trainers_tbl["headers"]) + " " + trainers_text + " "
        + " ".join(pools_tbl["headers"]) + " " + pools_text
    ).lower()
    assert "not on its tape" not in visible_rnodes_lower, (
        f"#rNodes visible cells still contain 'not on its tape' spam: {visible_rnodes_lower[:600]}"
    )
    assert "enable --rl-resource-sample-interval" not in visible_rnodes_lower, (
        "#rNodes visible cells still contain '--rl-resource-sample-interval' apology spam"
    )
    for pool_id in ("b200-us-0", "h200-eu-0", "mi355x-ap-0", "mi355x-us-0"):
        assert pool_id in pools_text, f"Pool {pool_id!r} missing from Pools table"
        assert pool_id not in trainers_text, f"Pool {pool_id!r} leaked into Trainers table"
    assert "healthy" in visible_rnodes_lower, "Expected unified status vocabulary ('healthy') in #rNodes"

    # 6. Compact topology SVG with zero lane-text labels and zero lane-text collisions
    topo = out["topology"]
    assert topo["boxHidden"] is False
    assert topo["viewBox"] is not None
    vb_parts = [float(x) for x in topo["viewBox"].split()]
    assert len(vb_parts) == 4
    vb_w, vb_h = vb_parts[2], vb_parts[3]
    assert 900 <= vb_w <= 1440 and vb_h <= 420, f"Topology SVG not compact: viewBox={topo['viewBox']}"

    lay = topo["layout"]
    assert lay is not None
    assert abs(lay["synTop"] - lay["stackTop"]) < 24, f"Syncer top void >= 24px: {lay}"
    assert abs(lay["synBot"] - lay["stackBot"]) < 24, f"Syncer bottom void >= 24px: {lay}"

    geom = topo["geom"]
    assert len(geom["islandLineCounts"]) == 3
    assert all(x["lines"] <= 3 for x in geom["islandLineCounts"]), geom["islandLineCounts"]
    assert len(geom["strips"]) == 3 and all(s["cells"] == 8 for s in geom["strips"]), geom["strips"]

    push_lanes = [ln for ln in geom["lanes"] if ln["lane"] == "push"]
    bcast_lanes = [ln for ln in geom["lanes"] if ln["lane"] == "bcast"]
    assert len(push_lanes) == 3 and len(bcast_lanes) == 3

    # Zero text elements inside the lane gutter & zero path-vs-text bounding-box collisions
    gx0 = lay["cols"]["gutter"]["x"]
    gx1 = gx0 + lay["cols"]["gutter"]["w"]
    gutter_texts = [t for t in geom["texts"] if t["x1"] > gx0 + 2 and t["x0"] < gx1 - 2]
    assert gutter_texts == [], f"Topology SVG has lane-text labels in gutter: {gutter_texts}"
    for ln in geom["lanes"]:
        pts = _parse_svg_path_points(ln["d"])
        assert len(pts) >= 2
        for a, b in zip(pts, pts[1:]):
            assert b[0] >= a[0] - 0.5, f"Non-monotone lane path: {ln}"
            for tb in geom["texts"]:
                assert not _seg_intersects_aabb(a, b, tb), (
                    f"Topology lane {ln['lane']}:{ln['island']} collides with text {tb}"
                )
    assert topo["legendHtml"].count('class="tp-lg-item"') <= 4

    # Fragment Matrix mounts in #syncHero and toggles exact versions cleanly
    sync = out["syncAudit"]
    assert sync["matrixHost"] == "syncHero"
    assert 'class="fm"' in sync["matrixLag"] and 'data-show-versions="0"' in sync["matrixLag"]
    assert 'data-show-versions="1"' in sync["matrixVer"]
    assert 'data-show-versions="0"' in sync["matrixRestored"]

    # 7. Formatted syncer durations (no raw 87834 ms in visible #syncer text/cells)
    assert sync["syncBoxHidden"] is False
    syncer_html = sync["syncerHtml"]
    assert len(syncer_html) > 100, "Expected populated #syncer merge table"
    syncer_parsed = _parse_fragment(syncer_html)
    assert len(syncer_parsed.tables) >= 1, "Expected syncer merges <table> in #syncer"
    syncer_rows = syncer_parsed.tables[0]["rows"]
    assert len(syncer_rows) >= 10, f"Expected >= 10 syncer merge rows (paginated), got {len(syncer_rows)}"
    visible_syncer_text = " ".join(" ".join(r) for r in syncer_rows)
    assert "87834" not in visible_syncer_text, (
        f"Raw millisecond value '87834' leaked into visible #syncer cells: {visible_syncer_text[:400]}"
    )
    round22 = next((r for r in syncer_rows if r and r[0] == "22"), None)
    assert round22 is not None, f"Round 22 missing from visible #syncer rows: {syncer_rows}"
    assert any(re.search(r"87\.8\s*s|1m\s*2[78]s", cell) for cell in round22), (
        f"Expected formatted ~87.8 s duration for round 22 quorum_ms, got {round22}"
    )

    # 8. Zero-signal pruning, Cost KPI debloat, sequential legend, no 1.4x SVG cap, no-orphan grid
    assert out["training"]["chipsHidden"] is False
    assert "3.0e-6" in out["training"]["chipsHtml"] or "3e-6" in out["training"]["chipsHtml"], (
        f"Expected constant LR stat chip in #rFleetChips, got {out['training']['chipsHtml']}"
    )
    cost_kpis = out["cost"]["kpisHtml"]
    assert cost_kpis.count('class="kc"') <= 5, f"Expected <= 5 Cost KPI cards, got {cost_kpis}"
    assert "MFU" not in cost_kpis and "Projected finish" not in cost_kpis
    assert 'class="seq-lg"' in out["cost"]["rcPvHtml"] and 'class="seq-bar"' in out["cost"]["rcPvHtml"], (
        f"Expected 1-line sequential gradient legend in #rcPv, got {out['cost']['rcPvHtml'][:400]}"
    )
    async_islands = data.get("page", {}).get("async", {}).get("islands", [])
    assert any((isl.get("policy_age") or {}).get("mean_last") is not None for isl in async_islands)
    assert out["cappedSvgs"] == 0, f"Found {out['cappedSvgs']} SVGs still carrying 1.4x maxWidth cap"
    assert out["orphanCheck"]["balRes"]["spanned"] is True
    assert out["orphanCheck"]["orphanSpanned"] is True
