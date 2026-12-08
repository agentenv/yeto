"""The session host's start check (yeto.rl.engine.session_host_launch) and its launcher
script (scripts/session_host/run_session_host.sh): the full spec's refusals on the host,
the sshd GatewayPorts guard of the engine forwards, the spec the host process runs, and
the script's exit codes. Fakes only: no sshd, no engine, no sandbox."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.test_session_host_spec import POOL, _section, _spec
from yeto.rl.engine import session_host as sh
from yeto.rl.engine import session_host_launch as launch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "session_host" / "run_session_host.sh"


def _host_files(tmp_path):
    socket, tokenizer, secret = tmp_path / "docker.sock", tmp_path / "tokenizer", tmp_path / "agent.secret"
    socket.write_text("")
    tokenizer.mkdir(exist_ok=True)
    secret.write_text("k\n")
    secret.chmod(0o600)
    return socket, tokenizer, secret


def _full_spec(tmp_path, *, engines=None, **over):
    socket, tokenizer, secret = _host_files(tmp_path)
    section = _section(docker_host=f"unix://{socket}", tokenizer=str(tokenizer),
                       engines={**copy.deepcopy(engines or POOL), "agent_secret": {"path": str(secret)}})
    return _spec(section, **over)


def test_the_host_runs_the_checked_spec_without_setup_and_with_its_run_prefix(tmp_path):
    spec = _full_spec(tmp_path)
    assert "__RUN_PREFIX__" in json.dumps(spec)
    out, notes = launch.prepare(spec, environ={}, run_prefix="runs-a/", sshd_gateway_ports=lambda: "no")
    assert "setup" not in out["agentic"] and "__RUN_PREFIX__" not in json.dumps(out)
    assert out["store"].endswith("/runs/runs-a") and out["session_host"] == spec["session_host"]
    assert notes == [f"session host 'setup': records proxy 192.0.2.1:18080, docker "
                     f"{spec['session_host']['docker_host']}, engines pool: vllm ports 31000-31015, "
                     "agent ports 32000-32015"]


def test_an_sshd_that_forces_forwards_onto_every_interface_is_refused(tmp_path):
    spec = _full_spec(tmp_path)
    with pytest.raises(sh.SessionHostError, match="GatewayPorts yes"):
        launch.prepare(spec, environ={}, run_prefix="r", sshd_gateway_ports=lambda: "yes")
    _out, notes = launch.prepare(spec, environ={}, run_prefix="r", sshd_gateway_ports=lambda: None)
    assert "sshd -T could not be read" in notes[0]
    assert launch.prepare(spec, environ={}, run_prefix="r", sshd_gateway_ports=lambda: "clientspecified")


@pytest.mark.parametrize("change, match", [
    (lambda s: s.pop("session_host"), "declares no session_host"),
    (lambda s: s["agentic"]["setup"].update(tunnel={"listen": "192.0.2.1:18081"}), "exclude each other"),
    (lambda s: s["session_host"].update(tokenizer="/nonexistent/tok"), "does not exist on this machine"),
])
def test_the_full_spec_is_checked_on_the_host(tmp_path, change, match):
    spec = _full_spec(tmp_path)
    change(spec)
    with pytest.raises(sh.SessionHostError, match=match):
        launch.prepare(spec, environ={}, run_prefix="r", sshd_gateway_ports=lambda: "no")


def test_a_reclaim_marker_or_a_missing_run_prefix_is_refused(tmp_path):
    spec = _full_spec(tmp_path)
    with pytest.raises(sh.SessionHostError, match="spot reclaim marker"):
        launch.prepare(spec, environ={"YETO_SPOT_RECLAIM_MARKER": "/tmp/m"}, run_prefix="r",
                       sshd_gateway_ports=lambda: "no")
    with pytest.raises(sh.SessionHostError, match="pass --run-prefix"):
        launch.prepare(spec, environ={}, sshd_gateway_ports=lambda: "no")


def test_gateway_ports_reads_sshd_t_and_gives_up_quietly():
    def run(argv, **kw):
        return SimpleNamespace(returncode=0, stdout="port 22\ngatewayports clientspecified\n")

    assert launch.gateway_ports(run=run, which=lambda name: "/usr/sbin/sshd") == "clientspecified"
    denied = lambda argv, **kw: SimpleNamespace(returncode=1, stdout="")  # noqa: E731 - no permission
    assert launch.gateway_ports(run=denied, which=lambda name: "/usr/sbin/sshd") is None
    assert launch.gateway_ports(run=run, which=lambda name: None) in (None, "clientspecified")


def test_main_writes_the_run_spec_or_exits_two(tmp_path, monkeypatch):
    monkeypatch.setattr(launch, "gateway_ports", lambda: "no")
    monkeypatch.delenv("YETO_SPOT_RECLAIM_MARKER", raising=False)
    full = tmp_path / "full.json"
    full.write_text(json.dumps(_full_spec(tmp_path)))
    out = tmp_path / "run" / "host.json"
    assert launch.main(["check", "--spec", str(full), "--out", str(out), "--run-prefix", "r1"]) == 0
    assert "setup" not in json.loads(out.read_text())["agentic"]
    full.write_text(json.dumps(_spec()))
    assert launch.main(["check", "--spec", str(full), "--out", str(out)]) == launch.REFUSED_EXIT_CODE
    assert launch.main(["check", "--spec", str(full)]) == launch.USAGE_EXIT_CODE


def _script_env(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "YETO_SPOT_RECLAIM_MARKER"}
    env["YETO_SESSION_HOST_START_CHECK_S"] = "1"
    return env


def _wrapper_python(tmp_path):
    """The real interpreter, except that the host process itself dies at once."""
    python = tmp_path / "python"
    python.write_text('#!/usr/bin/env bash\nif [ "$1" = "-m" ] && [ "$2" = "yeto.rl.engine.engine_sampler" ]; then '
                      f'echo "host boom" >&2; exit 3; fi\nexec "{sys.executable}" "$@"\n')
    python.chmod(0o755)
    return python


def test_the_script_refuses_a_spec_its_start_check_refuses_and_reports_a_host_that_dies(tmp_path):
    import importlib.util

    if any(importlib.util.find_spec(m) is None for m in ("safetensors", "boto3", "httpx")):
        pytest.skip("the launcher's module check needs safetensors, boto3 and httpx")
    python = _wrapper_python(tmp_path)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(_spec()))  # no session_host
    out = subprocess.run(["bash", str(SCRIPT), "--spec", str(bad), "--python", str(python)], capture_output=True,
                         text=True, timeout=120, env=_script_env(tmp_path))
    assert out.returncode == 2, out
    assert "declares no session_host" in out.stderr and not (tmp_path / "session-host.log.pid").exists()
    good = tmp_path / "good.json"
    good.write_text(json.dumps(_full_spec(tmp_path)))
    out = subprocess.run(["bash", str(SCRIPT), "--spec", str(good), "--python", str(python), "--run-prefix", "r1",
                          "--run-dir", str(tmp_path / "run")], capture_output=True, text=True, timeout=120,
                         env=_script_env(tmp_path))
    if "GatewayPorts yes" in out.stderr:
        pytest.skip("this machine's sshd runs with GatewayPorts yes")
    assert out.returncode == 3, out
    assert "host boom" in out.stderr and "started session host" not in out.stdout
    run_spec = json.loads((tmp_path / "run" / "session-host.spec.json").read_text())
    assert "setup" not in run_spec["agentic"] and run_spec["store"].endswith("/runs/r1")


def test_the_script_checks_its_credentials_files(tmp_path):
    env_file = tmp_path / "host.env"
    env_file.write_text("SECRET=x\n")
    env_file.chmod(0o644)
    spec = tmp_path / "spec.json"
    spec.write_text("{}")
    out = subprocess.run(["bash", str(SCRIPT), "--spec", str(spec), "--env-file", str(env_file)],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 77 and "must be mode 600" in out.stderr and "SECRET=x" not in out.stderr + out.stdout
    out = subprocess.run(["bash", str(SCRIPT), "--bogus"], capture_output=True, text=True, timeout=60)
    assert out.returncode == 64
    out = subprocess.run(["bash", str(SCRIPT), "--spec", str(tmp_path / "missing.json")], capture_output=True,
                         text=True, timeout=60)
    assert out.returncode == 66
