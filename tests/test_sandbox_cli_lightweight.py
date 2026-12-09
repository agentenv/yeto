"""Lightweight sandbox CLI commands must run without ``numpy`` or ``torch``.

CPU-only sandbox control hosts install only the minimal runtime needed to check
and manage task environments. Importing ``yeto.cli`` (and building its parser)
must not eagerly import ``numpy`` or ``torch`` through trainer/release helpers.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

_BLOCK_NUMPY_AND_TORCH = """
import sys

class _BlockHeavy:
    def find_spec(self, name, path=None, target=None):
        top = name.split(".")[0]
        if top in ("numpy", "torch"):
            raise ModuleNotFoundError(
                f"No module named {name!r} (blocked by lightweight sandbox test)",
                name=top,
            )
        return None

sys.meta_path.insert(0, _BlockHeavy())
"""

_RUN_CLI_MAIN = _BLOCK_NUMPY_AND_TORCH + """
import yeto.cli
rc = yeto.cli.main(sys.argv[1:])
raise SystemExit(rc)
"""

_RUN_CLI_MODULE = _BLOCK_NUMPY_AND_TORCH + """
import runpy
sys.argv = ["yeto", *sys.argv[1:]]
runpy.run_module("yeto.cli", run_name="__main__")
"""


def _run_child(tmp_path: Path, code: str, *args: str) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("YETO_", "AGENTENV_", "E2B_"))}
    env.update(
        PYTHONPATH=str(REPO),
        YETO_SANDBOX_DIR=str(tmp_path / "state"),
        HOME=str(tmp_path),
    )
    return subprocess.run(
        [sys.executable, "-c", code, *args],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def _make_valid_task(task_dir: Path) -> Path:
    (task_dir / "tests").mkdir(parents=True, exist_ok=True)
    (task_dir / "solution").mkdir(parents=True, exist_ok=True)
    (task_dir / "task.toml").write_text(
        '[agent]\ntimeout_sec = 60\n'
        '[verifier]\ntimeout_sec = 60\n'
        '[environment]\ndocker_image = "ubuntu:22.04"\n',
        encoding="utf-8",
    )
    (task_dir / "instruction.md").write_text("Verify task setup.\n", encoding="utf-8")
    (task_dir / "tests" / "test.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (task_dir / "solution" / "solve.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    return task_dir


@pytest.mark.parametrize(
    "args",
    [
        ("sandbox", "--help"),
        ("sandbox", "check", "--help"),
        ("sandbox", "prepare", "--help"),
        ("sandbox", "validate", "--help"),
        ("sandbox", "status", "--help"),
    ],
)
def test_sandbox_help_without_numpy_and_torch(tmp_path: Path, args: tuple[str, ...]) -> None:
    proc = _run_child(tmp_path, _RUN_CLI_MODULE, *args)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "usage: yeto sandbox" in proc.stdout


def test_sandbox_check_json_via_cli_main_without_numpy_and_torch(tmp_path: Path) -> None:
    task_dir = _make_valid_task(tmp_path / "task-ok")
    proc = _run_child(tmp_path, _RUN_CLI_MAIN, "sandbox", "check", "--json", str(task_dir))
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stderr == ""
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
    assert len(payload["tasks"]) == 1
    assert payload["tasks"][0]["ok"] is True
    assert payload["tasks"][0]["findings"] == []


def test_sandbox_check_json_via_module_without_numpy_and_torch(tmp_path: Path) -> None:
    task_dir = _make_valid_task(tmp_path / "task-ok-mod")
    proc = _run_child(tmp_path, _RUN_CLI_MODULE, "sandbox", "check", "--json", str(task_dir))
    assert proc.returncode == 0, proc.stderr[-2000:]
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True


def test_sandbox_check_reports_invalid_task_without_numpy_and_torch(tmp_path: Path) -> None:
    bad_dir = tmp_path / "task-missing"
    bad_dir.mkdir()
    proc = _run_child(tmp_path, _RUN_CLI_MAIN, "sandbox", "check", "--json", str(bad_dir))
    assert proc.returncode == 1, proc.stderr[-2000:]
    payload = json.loads(proc.stdout)
    assert payload["ok"] is False
    assert any(f["item"] == "A1" and f["level"] == "error" for f in payload["tasks"][0]["findings"])


def test_release_delta_and_policy_release_import_without_numpy_and_torch(tmp_path: Path) -> None:
    probe = _BLOCK_NUMPY_AND_TORCH + """
from yeto.rl.engine import policy_release, release_delta
assert release_delta.DELTA == "delta"
assert release_delta.delta_format({}) == 1
entry = release_delta.FileEntry(mode=release_delta.DELTA, size=10, sha256="0" * 64, changed_words=2)
assert release_delta.FileEntry.from_dict(entry.to_dict()) == entry
assert policy_release.LATEST == "LATEST.json"
"""
    proc = _run_child(tmp_path, probe)
    assert proc.returncode == 0, proc.stderr[-2000:]
