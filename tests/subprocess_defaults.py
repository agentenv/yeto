"""Bind ``subprocess`` defaults before any test can stub them (tests/conftest.py).

A default is evaluated when its module is imported: ``def f(*, run=subprocess.run)`` keeps
whatever ``subprocess.run`` was at that moment. Many fixtures stub ``subprocess.run`` for a whole
test (``no_subprocess``). A yeto module imported for the first time inside such a test kept the
stub as its default for the rest of the session, and a later test that relied on the default ran
the stub (``agentenv_compose.planner_version_problem`` raised "no subprocess in these tests").
:func:`import_modules` imports every yeto module with such a default first. They are found by a
scan of the source, so a new one needs no entry here.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _is_subprocess_attribute(node: ast.expr | None) -> bool:
    return isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "subprocess"


def modules_with_subprocess_defaults(root: Path = ROOT) -> list[str]:
    """Dotted names of the yeto modules with a function default ``subprocess.<name>``."""
    names = []
    for path in sorted((root / "yeto").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "subprocess." not in text:
            continue
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)) and any(
                    _is_subprocess_attribute(d) for d in (*node.args.defaults, *node.args.kw_defaults)):
                parts = path.relative_to(root).with_suffix("").parts
                names.append(".".join(parts[:-1] if parts[-1] == "__init__" else parts))
                break
    return names


def import_modules(root: Path = ROOT) -> None:
    """Import them. One that cannot be imported here (a missing optional dependency) is left to
    the test that imports it."""
    for name in modules_with_subprocess_defaults(root):
        try:
            importlib.import_module(name)
        except Exception:  # noqa: BLE001 - that test reports it
            pass
