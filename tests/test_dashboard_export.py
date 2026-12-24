"""Single-file export contract for ui.css, shell.js, index.html, and build_id()."""

from __future__ import annotations

import json
import re
from html.parser import HTMLParser

from yeto.dashboard import export as export_mod
from yeto.dashboard.export import build_id, export_html, export_view, render_page
from yeto.dashboard.reducer import Reducer


class _DomTree(HTMLParser):
    """Lightweight HTML tree collector mapping element IDs to their ancestor data-view."""

    def __init__(self) -> None:
        super().__init__()
        self.stack: list[tuple[str, dict[str, str]]] = []
        self.id_to_view: dict[str, str | None] = {}
        self.id_counts: dict[str, int] = {}
        self.views: list[str] = []
        self.view_tabs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        amap = {k: (v or "") for k, v in attrs}
        cls = set(amap.get("class", "").split())
        if tag == "div" and "view" in cls and "data-view" in amap:
            self.views.append(amap["data-view"])
        if tag == "button" and "ws-tab" in cls and "data-view" in amap:
            self.view_tabs.append(amap["data-view"])
        el_id = amap.get("id")
        if el_id:
            self.id_counts[el_id] = self.id_counts.get(el_id, 0) + 1
            cur_view = None
            for stag, sattrs in reversed(self.stack):
                if stag == "div" and "view" in sattrs.get("class", "").split() and "data-view" in sattrs:
                    cur_view = sattrs["data-view"]
                    break
            self.id_to_view[el_id] = cur_view
        if tag not in ("meta", "br", "hr", "img", "input", "link"):
            self.stack.append((tag, amap))

    def handle_endtag(self, tag: str) -> None:
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                break


def test_render_page_inlines_ui_css_with_zero_external_refs(tmp_path):
    r = Reducer(run="export-check")
    out = export_html(r, tmp_path / "run.html", generated_at=1_790_000_000.0)
    html = out.read_text(encoding="utf-8")

    # Zero unresolved markers
    assert "<!--YETO-CSS-->" not in html
    assert "<!--YETO-APP-->" not in html
    assert "<!--YETO-DATA-->" not in html

    # Zero external network URLs, stylesheets, or imports
    assert not re.search(r"https?://", html)
    assert "<link" not in html.lower()
    assert "@import" not in html.lower()
    assert 'src="http' not in html.lower()

    # Unified design system tokens from ui.css are inlined
    for token in (
        "--surface-1:",
        "--shell-max: 1760px;",
        "--health-h: 48px;",
        "--chart-hdr-h: 40px;",
        "--row-h: 44px;",
        "--i0:",
        "--i7:",
        "--seq-0:",
        "--seq-5:",
        ".orphan-full",
        "@media print",
    ):
        assert token in html, f"missing expected ui.css token/rule: {token}"

    # Specificity & scroll guards: .lg i.seq-bar beats .lg i (8px dot) and .trrel > div scrolls wide tables
    assert re.search(
        r"\.lg\s+i\.seq-bar[\s\S]{0,120}?width:\s*120px;\s*height:\s*8px;",
        html,
    ), "expected .lg i.seq-bar rule overriding .lg i width to 120px"
    assert re.search(
        r"\.trrel\s*>\s*div\s*\{\s*min-width:\s*0;\s*overflow-x:\s*auto;\s*\}",
        html,
    ), "expected .trrel > div horizontal scroll rule"


def test_render_page_concatenates_shell_js_in_single_script_block():
    html = render_page(None)
    scripts = re.findall(r"<script>\n([\s\S]*?)\n</script>", html)
    assert len(scripts) == 1, f"expected 1 inline executable <script> block, got {len(scripts)}"

    bundle = scripts[0]
    bid = build_id()
    assert len(bid) == 12 and re.fullmatch(r"[0-9a-f]{12}", bid)
    assert bundle.startswith(f'var YETO_BUILD="{bid}";\n')

    # Ordering: shell.js (YetoUI + YetoShell) MUST load before tables/sft/topology/breakers/app
    idx_ui = bundle.index("var YetoUI=")
    idx_shell = bundle.index("var YetoShell=")
    idx_tbl = bundle.index("var YetoTbl=")
    idx_ext = bundle.index("var YetoExt=")
    idx_topo = bundle.index("var YetoTopo=")
    idx_topod = bundle.index("var YetoTopoD=")
    idx_brk = bundle.index("var YetoBrk=")
    assert idx_ui < idx_shell < idx_tbl < idx_ext < idx_topo < idx_topod < idx_brk


def test_build_id_hashes_ui_css_and_shell_js(tmp_path, monkeypatch):
    base = build_id()

    css_mod = tmp_path / "ui.css"
    css_mod.write_text(export_mod.CSS.read_text(encoding="utf-8") + "\n/* change */\n", encoding="utf-8")
    monkeypatch.setattr(export_mod, "CSS", css_mod)
    after_css = build_id()
    assert after_css != base

    shell_mod = tmp_path / "shell.js"
    shell_mod.write_text(export_mod.SHELL.read_text(encoding="utf-8") + "\n// change\n", encoding="utf-8")
    monkeypatch.setattr(export_mod, "SHELL", shell_mod)
    after_shell = build_id()
    assert after_shell not in (base, after_css)


def test_index_html_static_six_workspaces_and_compat_ids():
    html = export_mod.PAGE.read_text(encoding="utf-8")
    assert "Quick Look" in html and 'id="nojs"' in html

    tree = _DomTree()
    tree.feed(html)

    expected_views = ["overview", "islands", "sync", "training", "cost", "ops"]
    assert tree.views == expected_views
    assert tree.view_tabs == expected_views

    # Exact static workspace placement (no runtime DOM re-parenting required)
    expected_placement = {
        # overview
        "alertBox": "overview",
        "topoBox": "overview",
        "rNodes": "overview",
        # islands
        "islandAnchors": "islands",
        "detailsH": "islands",
        "async": "islands",
        "rounds": "islands",
        "util": "islands",
        "rlDist": "islands",
        "nodes": "islands",
        "spotBox": "islands",
        # sync
        "syncHero": "sync",
        "syncerBox": "sync",
        # training
        "rFleetH": "training",
        "rFleetChips": "training",
        "rFleet": "training",
        "rFleetNone": "training",
        # cost
        "rCostH": "cost",
        "rCostK": "cost",
        "rCost": "cost",
        "rCostNone": "cost",
        "cost": "cost",
        # ops
        "events": "ops",
        "brkBox": "ops",
        "aDispBox": "ops",
        "aPoolBox": "ops",
        "cmds": "ops",
        "unused": "ops",
        # top chrome (outside .view)
        "healthStrip": None,
        "hsStats": None,
        "navSub": None,
        "issueBtn": None,
        "viewTabs": None,
        "islSw": None,
        "gearBtn": None,
        "gearMenu": None,
        "themeBtn": None,
        "layoutBtn": None,
        "showAllBtn": None,
        "navBrk": None,
        # overlays & compat
        "alertDrawer": None,
        "infoPop": None,
        "kpis": None,
        "rlmRoot": None,
        "rKpis": None,
        "sftRoot": None,
    }
    for el_id, view_name in expected_placement.items():
        assert el_id in tree.id_to_view, f"missing element id={el_id!r}"
        assert tree.id_to_view[el_id] == view_name, (
            f"id={el_id!r} placed in view={tree.id_to_view[el_id]!r}, expected {view_name!r}"
        )
        assert tree.id_counts[el_id] == 1, f"duplicate element id={el_id!r} ({tree.id_counts[el_id]} occurrences)"


def test_offline_export_escapes_script_and_urls_in_yeto_data():
    r = Reducer(run="escape-test")
    r.feed({
        "event": "rl_reconfiguration",
        "island_id": 0,
        "time_unix": 1_790_000_000.0,
        "result": "FAILED",
        "error": "</script> https://bad.example <!-- comment",
    })
    html = render_page(export_view(r, generated_at=1_790_000_000.0))
    assert not re.search(r"https?://", html)
    m = re.search(r'<script type="application/json" id="yeto-data">(.*?)</script>', html, re.S)
    assert m is not None
    parsed = json.loads(m.group(1))
    assert parsed["events"]["events"][0]["record"]["error"] == "</script> https://bad.example <!-- comment"
