"""``yeto sandbox`` runs on a control machine without torch (12.5).

A machine that only prepares and validates AgentENV tasks has no reason to install
torch; the CLI used to import it at the top (``yeto.losses``) and through the launch
arguments' imports (``LeaveReason`` from ``yeto.rl.pool_client``). Each command runs in
a child interpreter whose import of torch fails.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

_NO_TORCH = """
import runpy, sys
class _NoTorch:
    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            raise ModuleNotFoundError(f"No module named {name!r} (blocked by the test)")
sys.meta_path.insert(0, _NoTorch())
sys.argv = ["yeto", *sys.argv[1:]]
runpy.run_module("yeto.cli", run_name="__main__")
"""


def _yeto(tmp_path: Path, *args: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("YETO_", "AGENTENV_", "E2B_"))}
    env.update(PYTHONPATH=str(REPO), YETO_SANDBOX_DIR=str(tmp_path / "state"), GW1_KEY="unused",
               HOME=str(tmp_path))
    return subprocess.run([sys.executable, "-c", _NO_TORCH, *args], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=120)


@pytest.mark.parametrize("args", [("sandbox", "--help"), ("sandbox", "prepare", "--help"),
                                  ("sandbox", "validate", "--help"), ("sandbox", "status", "--help")])
def test_sandbox_help_needs_no_torch(tmp_path, args):
    proc = _yeto(tmp_path, *args)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "usage: yeto sandbox" in proc.stdout


def test_prepare_validate_and_status_need_no_torch(tmp_path):
    (tmp_path / "catalog.yaml").write_text("schema: yeto-task-catalog/1\ntasks: []\n")
    (tmp_path / "envs.json").write_text(json.dumps({
        "run": "r1", "catalog": "./catalog.yaml",
        "agentenv_gateways": [{"name": "gw1", "api_url": "http://127.0.0.1:9", "api_key_env": "GW1_KEY",
                               "min_free_gb": 0}]}))
    common = ("--envs", "envs.json", "--store", str(tmp_path / "store"), "--gateway", "gw1")
    for command, expected in (("prepare", "agentenv:gw1: prepared 0 skipped 0"),
                              ("validate", "ready in the manifest: 0 task(s)"),
                              ("status", "agentenv:gw1: ready 0")):
        proc = _yeto(tmp_path, "sandbox", command, *common)
        assert proc.returncode == 0 and "torch" not in proc.stderr, (command, proc.stderr[-2000:])
        assert expected in proc.stdout, (command, proc.stdout)


def test_the_loss_names_are_the_losses():
    """The torch-free tuple the CLI reads is the one ``yeto.losses`` exports."""
    pytest.importorskip("torch")
    from yeto import loss_names, losses

    assert losses.LOSS_FUNCTIONS is loss_names.LOSS_FUNCTIONS
    assert all(callable(getattr(losses, name, None)) for name in loss_names.LOSS_FUNCTIONS
               if name != "flow_matching")  # flow_matching_loss
