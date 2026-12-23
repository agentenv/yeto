"""Static single-file export.

The page is ``static/index.html`` with the full reducer view inlined as
JSON; it makes no network request when opened (no fonts, no CDN, the Ray
iframe is a placeholder). ``://`` inside the data is JSON-escaped so the
file carries no literal http(s) URL.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

STATIC = Path(__file__).with_name("static")
PAGE = STATIC / "index.html"
CSS = STATIC / "ui.css"
SHELL = STATIC / "shell.js"  # loaded first inside the single <script>: YetoUI + YetoShell
APP = STATIC / "app.js"
TBL = STATIC / "tables.js"  # long tables (YetoTbl), used by sft.js and app.js
EXT = STATIC / "sft.js"  # loaded before app.js: app.js calls YetoExt.render
TOPO = STATIC / "topology.js"  # loaded before app.js too: app.js calls YetoTopo.render
TOPO_D = STATIC / "topology_diloco.js"  # after topology.js: a run with a syncer (YetoTopoD)
BRK = STATIC / "breakers.js"  # and this one: app.js calls YetoBrk.render
MARKER = "<!--YETO-DATA-->"
CSS_MARKER = "<!--YETO-CSS-->"
APP_MARKER = "<!--YETO-APP-->"


def inline_json(data: dict) -> str:
    text = json.dumps(data, ensure_ascii=False, default=str, separators=(",", ":"))
    # JSON escapes that keep the parsed value identical but stop the HTML
    # parser (</script>, <!--) and keep URL schemes out of the raw file.
    return text.replace("</", "<\\/").replace("<!--", "<\\u0021--").replace("://", ":\\/\\/")


def build_id() -> str:
    """Short hash of the page code (index.html + ui.css + shell.js + tables.js + sft.js + topology*.js + breakers.js + app.js).
    The live server sends it with every /api/view so an open tab notices a redeploy and reloads instead of drawing new data
    with old code."""
    h = hashlib.sha256()
    for f in (PAGE, CSS, SHELL, TBL, EXT, TOPO, TOPO_D, BRK, APP):
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def render_page(data: dict | None) -> str:
    html = PAGE.read_text(encoding="utf-8").replace(
        CSS_MARKER, "<style>\n" + CSS.read_text(encoding="utf-8") + "\n</style>"
    ).replace(
        APP_MARKER, "<script>\nvar YETO_BUILD=" + json.dumps(build_id()) + ";\n"
        + SHELL.read_text(encoding="utf-8")
        + "\n" + TBL.read_text(encoding="utf-8")
        + "\n" + EXT.read_text(encoding="utf-8")
        + "\n" + TOPO.read_text(encoding="utf-8") + "\n" + TOPO_D.read_text(encoding="utf-8")
        + "\n" + BRK.read_text(encoding="utf-8")
        + "\n" + APP.read_text(encoding="utf-8") + "\n</script>")
    if data is None:
        return html.replace(MARKER, "")
    block = f'<script type="application/json" id="yeto-data">{inline_json(data)}</script>'
    return html.replace(MARKER, block)


def export_view(reducer, *, generated_at: float | None = None) -> dict:
    view = reducer.full_view(live=False)
    view["generated_at"] = generated_at if generated_at is not None else time.time()
    return view


def export_html(reducer, out: str | Path, *, generated_at: float | None = None) -> Path:
    out = Path(out)
    out.write_text(render_page(export_view(reducer, generated_at=generated_at)), encoding="utf-8")
    return out
