"""CPU tests for PR-3 (reattachable sandbox handles & multi-provider SessionHost).

Covers:
  * Task 3.1: SandboxHandle JSON/dict round-trip, validation, ReattachableSandbox
    protocol, and DetachedAgentSentinel (opt-in durable wrapper, PID & atomic exit
    sentinel lifecycle, non-durable verbatim pass-through);
  * Task 3.2: remote-docker, agentenv (single-image & compose), and boat probe,
    ownership mismatch rejection, reattach (including _TRACKER.add_live and Boat
    never-return-to-pool), idempotent 404 teardown, and whitelist sweep_stale;
  * Task 3.3: SessionHost static/runtime/launch/gate validation matrix across
    remote-docker, agentenv, and boat (no local docker socket for agentenv/boat,
    preemptible/spot/reclaim refusals preserved, external public_base path_secret
    guardrail enforced).

No Harbor package import, no Docker daemon, no network calls.
"""

from __future__ import annotations

import asyncio
import copy
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

from tests.test_session_host_spec import ENVS, POOL, STATIC, _section, _spec
from yeto.rl.engine import engine_sampler_entry as entry
from yeto.rl.engine import session_host as sh
from yeto.rl.engine import session_host_launch as launch
from yeto.rl.harness.harbor import agentenv_labels, boat_labels
from yeto.rl.harness.harbor.agentenv_client import AgentenvError, AgentenvQuota
from yeto.rl.harness.harbor.agentenv_client import CommandStatus as AgentenvCommandStatus
from yeto.rl.harness.harbor.agentenv_sandbox import _TRACKER, AgentenvSandbox, held_count
from yeto.rl.harness.harbor.boat_client import BoatError, BoatQuota
from yeto.rl.harness.harbor.boat_client import CommandStatus as BoatCommandStatus
from yeto.rl.harness.harbor.boat_pool import BoatSandboxPool
from yeto.rl.harness.harbor.boat_sandbox import BoatSandbox
from yeto.sandbox import gate as gate_mod
from yeto.sandbox import trial_labels
from yeto.sandbox.handle import (
    DetachedAgentSentinel,
    ProbeResult,
    ReattachableSandbox,
    SandboxHandle,
    SentinelStatus,
    capture_docker_handle,
    maybe_wrap_agent_command,
    probe_docker_handle,
    teardown_docker_handle,
)


# =============================================================================
# Task 3.1: SandboxHandle & DetachedAgentSentinel
# =============================================================================


@pytest.mark.parametrize("provider, compose_project, extra", [
    ("remote-docker", "trial-123", {"service": "main"}),
    ("agentenv", None, {"mode": "single", "template": "ubuntu:24.04", "name": "t1"}),
    ("agentenv", "aenv-proj-1", {"mode": "compose", "command_shell": ["/bin/sh", "-c"]}),
    ("boat", None, {"machine_type": "small", "container_name": "main", "pooled": True}),
])
def test_sandbox_handle_json_round_trip_is_lossless(provider, compose_project, extra):
    handle = SandboxHandle(
        provider=provider,
        sandbox_id="sbx-abc-123",
        run_label="run-42",
        shard="sampler-0",
        incarnation="inc-1",
        trajectory_id="traj-99",
        endpoint="https://gateway.example.com" if provider != "remote-docker" else "unix:///var/run/docker.sock",
        compose_project=compose_project,
        workdir="/workspace",
        extra=extra,
        created_at=1700000123.5,
    )
    raw = handle.to_json()
    restored = SandboxHandle.from_json(raw)
    assert restored == handle
    assert restored.to_dict() == handle.to_dict()
    assert restored.matches_owner("run-42", "sampler-0")
    assert not restored.matches_owner("run-other", "sampler-0")
    assert not restored.matches_owner("run-42", "sampler-1")


def test_sandbox_handle_rejects_malformed_inputs():
    with pytest.raises(ValueError, match="unsupported sandbox handle provider"):
        SandboxHandle(provider="modal", sandbox_id="id", run_label="r", shard="s", incarnation="i", trajectory_id="t")
    with pytest.raises(ValueError, match="non-empty sandbox_id"):
        SandboxHandle(provider="boat", sandbox_id="   ", run_label="r", shard="s", incarnation="i", trajectory_id="t")
    with pytest.raises(ValueError, match="missing required"):
        SandboxHandle.from_dict({"provider": "boat"})
    with pytest.raises(ValueError, match="must decode to an object"):
        SandboxHandle.from_json("[]")
    with pytest.raises(ValueError, match="created_at"):
        SandboxHandle.from_dict({"provider": "boat", "sandbox_id": "b1", "created_at": True})


def test_reattachable_protocol_matches_sandbox_implementations():
    assert isinstance(AgentenvSandbox, type)
    assert isinstance(BoatSandbox, type)
    for method in ("capture_handle", "probe", "reattach", "teardown_handle"):
        assert hasattr(AgentenvSandbox, method)
        assert hasattr(BoatSandbox, method)
    # Runtime-checkable protocol check on instances
    ae_box = AgentenvSandbox(object(), AgentenvQuota(2, 10), name="n")
    boat_box = BoatSandbox(object(), BoatQuota(2, 10), name="n")
    assert isinstance(ae_box, ReattachableSandbox)
    assert isinstance(boat_box, ReattachableSandbox)


def test_maybe_wrap_agent_command_is_noop_when_non_durable():
    cmd = "pi --model kimi --prompt hi"
    assert maybe_wrap_agent_command(cmd, durable=False) == cmd
    wrapped = maybe_wrap_agent_command(cmd, durable=True)
    assert wrapped != cmd
    assert ".yeto_agent.pid" in wrapped and ".yeto_agent.exit" in wrapped


def test_detached_agent_sentinel_lifecycle_and_atomic_exit(tmp_path: Path):
    sentinel = DetachedAgentSentinel(log_dir=str(tmp_path / "agent-logs"))
    # Before launch -> MISSING
    out = subprocess.run(["sh", "-c", sentinel.probe_command()], capture_output=True, text=True, check=True)
    assert DetachedAgentSentinel.parse_probe_output(out.stdout) == SentinelStatus(state="missing")

    # Launch a short-lived detached process that exits with a non-zero code (42)
    wrapped = sentinel.wrap_command("echo hello-sentinel; sleep 0.3; exit 42")
    launch_res = subprocess.run(["sh", "-c", wrapped], capture_output=True, text=True, check=True)
    launched_pid = int(launch_res.stdout.strip().splitlines()[-1])
    assert Path(sentinel.pid_path).read_text().strip() == str(launched_pid)

    # Immediately after launch it should be running (or already exited on slow CI)
    probe_out = subprocess.run(["sh", "-c", sentinel.probe_command()], capture_output=True, text=True, check=True)
    first_status = DetachedAgentSentinel.parse_probe_output(probe_out.stdout)
    assert first_status.state in ("running", "exited")

    # Wait until it exits and verify atomic exit code 42
    deadline = time.monotonic() + 10.0
    final_status = first_status
    while time.monotonic() < deadline and final_status.state == "running":
        time.sleep(0.05)
        probe_out = subprocess.run(["sh", "-c", sentinel.probe_command()], capture_output=True, text=True, check=True)
        final_status = DetachedAgentSentinel.parse_probe_output(probe_out.stdout)

    assert final_status.state == "exited"
    assert final_status.exit_code == 42
    assert final_status.pid == launched_pid
    assert final_status.is_finished and not final_status.is_running
    assert not Path(sentinel.exit_tmp_path).exists()
    assert "hello-sentinel" in Path(sentinel.stdout_path).read_text()


def test_detached_agent_sentinel_terminate_stops_long_process(tmp_path: Path):
    sentinel = DetachedAgentSentinel(log_dir=str(tmp_path / "agent-term"))
    wrapped = sentinel.wrap_command("sleep 30")
    subprocess.run(["sh", "-c", wrapped], capture_output=True, text=True, check=True)
    probe = subprocess.run(["sh", "-c", sentinel.probe_command()], capture_output=True, text=True, check=True)
    status = DetachedAgentSentinel.parse_probe_output(probe.stdout)
    assert status.state == "running" and status.pid is not None

    subprocess.run(["sh", "-c", sentinel.terminate_command("KILL")], capture_output=True, text=True, check=True)
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        probe = subprocess.run(["sh", "-c", sentinel.probe_command()], capture_output=True, text=True, check=True)
        status = DetachedAgentSentinel.parse_probe_output(probe.stdout)
        if not status.is_running:
            break
        time.sleep(0.05)
    assert status.is_finished


# =============================================================================
# Task 3.2: RemoteDocker, AgentENV (single + compose), and Boat providers
# =============================================================================


class _FakeDocker:
    def __init__(self, containers: dict[str, dict[str, Any]] | None = None) -> None:
        self.docker_host = "unix:///var/run/docker.sock"
        self.containers: dict[str, dict[str, Any]] = dict(containers or {})
        self.removed_ids: list[str] = []
        self.removed_networks: list[str] = []

    def inspect(self, cid: str) -> dict[str, Any] | None:
        return self.containers.get(cid)

    def labelled_containers(self, keys, *filters, all_=False):
        want: dict[str, str] = {}
        for f in filters:
            if f.startswith("label="):
                k, _, v = f[len("label="):].partition("=")
                want[k] = v
        out = []
        for cid, info in self.containers.items():
            labels = (info.get("Config") or {}).get("Labels") or {}
            if not all_ and not (info.get("State") or {}).get("Running"):
                continue
            if all(labels.get(k) == v for k, v in want.items()):
                out.append({"id": cid, "labels": {k: labels[k] for k in keys if k in labels}})
        return out

    def remove(self, ids):
        for cid in ids:
            self.removed_ids.append(cid)
            self.containers.pop(cid, None)

    def docker(self, *args, check=True):
        if args[:2] == ("rm", "-f"):
            for cid in args[2:]:
                self.removed_ids.append(cid)
                self.containers.pop(cid, None)
            return 0, "", ""
        return 0, "", ""

    def remove_networks(self, *filters):
        self.removed_networks.extend(filters)


def _docker_container(run: str, shard: str, inc: str, project: str, *, running: bool = True, service: str = "main"):
    return {
        "Config": {
            "Labels": {
                trial_labels.RUN_KEY: run,
                trial_labels.SHARD_KEY: shard,
                trial_labels.INC_KEY: inc,
                trial_labels.PROJECT_KEY: project,
                "com.docker.compose.service": service,
            }
        },
        "State": {"Running": running, "Status": "running" if running else "exited"},
    }


def test_remote_docker_handle_capture_probe_ownership_and_idempotent_teardown():
    docker = _FakeDocker({
        "cid_main_111111111111": _docker_container("r1", "s0", "inc1", "proj-a", running=True),
        "cid_side_222222222222": _docker_container("r1", "s0", "inc1", "proj-a", running=True, service="db"),
        "cid_other_33333333333": _docker_container("r2", "s0", "inc1", "proj-b", running=True),
        "cid_stop_444444444444": _docker_container("r1", "s0", "inc1", "proj-c", running=False),
    })
    env = {trial_labels.RUN_LABEL_ENV: "r1", trial_labels.SHARD_ENV: "s0", trial_labels.INCARNATION_ENV: "inc1"}
    handle = capture_docker_handle(docker, compose_project="proj-a", trajectory_id="traj-1",
                                   workdir="/app", environ=env)
    assert handle is not None
    assert handle.provider == "remote-docker"
    assert handle.sandbox_id == "cid_main_111111111111"
    assert handle.compose_project == "proj-a"
    assert handle.run_label == "r1" and handle.shard == "s0" and handle.incarnation == "inc1"

    async def go():
        # Alive & owner matches
        ok = await probe_docker_handle(handle, docker=docker)
        assert ok.alive and ok.owner_matched and ok.reason == "running"

        # Wrong run_label -> owner_mismatch
        wrong_run = SandboxHandle.from_dict({**handle.to_dict(), "run_label": "r-other"})
        bad = await probe_docker_handle(wrong_run, docker=docker)
        assert not bad.alive and not bad.owner_matched and bad.reason == "owner_mismatch"

        # Wrong shard -> owner_mismatch
        wrong_shard = SandboxHandle.from_dict({**handle.to_dict(), "shard": "s9"})
        bad_s = await probe_docker_handle(wrong_shard, docker=docker)
        assert not bad_s.alive and not bad_s.owner_matched and bad_s.reason == "owner_mismatch"

        # Stopped container -> not alive, owner matched
        stopped_h = SandboxHandle.from_dict({**handle.to_dict(), "sandbox_id": "cid_stop_444444444444",
                                             "compose_project": "proj-c"})
        stopped = await probe_docker_handle(stopped_h, docker=docker)
        assert not stopped.alive and stopped.owner_matched and stopped.reason == "stopped"

        # Missing container -> not_found
        missing_h = SandboxHandle.from_dict({**handle.to_dict(), "sandbox_id": "cid_missing"})
        missing = await probe_docker_handle(missing_h, docker=docker)
        assert not missing.alive and missing.reason == "not_found"

        # Teardown with wrong run does NOT delete foreign container
        foreign_h = SandboxHandle(provider="remote-docker", sandbox_id="cid_other_33333333333",
                                  run_label="r1", shard="s0", incarnation="inc1", trajectory_id="t",
                                  endpoint="unix:///var/run/docker.sock", compose_project="proj-b")
        await teardown_docker_handle(foreign_h, docker=docker)
        assert "cid_other_33333333333" in docker.containers

        # Teardown removes matching main + sidecar containers and compose network
        await teardown_docker_handle(handle, docker=docker)
        assert "cid_main_111111111111" not in docker.containers
        assert "cid_side_222222222222" not in docker.containers
        assert "label=com.docker.compose.project=proj-a" in docker.removed_networks

        # Second teardown is idempotent (already gone)
        await teardown_docker_handle(handle, docker=docker)

    asyncio.run(go())


def test_trial_labels_sweep_stale_honors_exclude_ids_and_exclude_projects():
    docker = _FakeDocker({
        "cid_keep_id_111111111": _docker_container("r1", "s0", "inc-old", "proj-keep-id"),
        "cid_keep_pj_222222222": _docker_container("r1", "s0", "inc-old", "proj-keep-pj"),
        "cid_orphan_3333333333": _docker_container("r1", "s0", "inc-old", "proj-orphan"),
        "cid_curr_444444444444": _docker_container("r1", "s0", "inc-new", "proj-curr"),
    })
    owner = trial_labels.Owner(run="r1", shard="s0", inc="inc-new")
    removed = trial_labels.sweep_stale(
        docker, owner,
        exclude_ids=["cid_keep_id_111111111"],
        exclude_projects=["proj-keep-pj"],
    )
    assert removed == 1
    assert docker.removed_ids == ["cid_orphan_3333333333"]
    assert "cid_keep_id_111111111" in docker.containers
    assert "cid_keep_pj_222222222" in docker.containers
    assert "cid_curr_444444444444" in docker.containers


class _FakeAgentenvReattachClient:
    def __init__(self, boxes: dict[str, agentenv_labels.Listed] | None = None, *,
                 use_get_sandbox: bool = True, delete_404: bool = False) -> None:
        self._api_url = "https://gw.example.com"
        self.boxes: dict[str, agentenv_labels.Listed] = dict(boxes or {})
        self.use_get_sandbox = use_get_sandbox
        self.delete_404 = delete_404
        self.commands: list[tuple[str, str, Any]] = []
        self.deleted: list[str] = []
        self.files: dict[tuple[str, str], bytes] = {}

    def __getattr__(self, name: str):
        if name == "get_sandbox" and self.use_get_sandbox:
            return self._get_sandbox
        raise AttributeError(name)

    def _get_sandbox(self, sandbox_id: str):
        return self.boxes.get(sandbox_id)

    def list_sandboxes(self, metadata: dict[str, str]):
        return list(self.boxes.values())

    def start_command(self, sandbox_id: str, command: str, *, cwd=None, env=None, user=None, shell=None) -> int:
        assert sandbox_id in self.boxes
        self.commands.append((sandbox_id, command, shell))
        return len(self.commands)

    def command_status(self, sandbox_id: str, process_id: int) -> AgentenvCommandStatus:
        return AgentenvCommandStatus(running=False, exit_code=0, stdout="reattached-ok\n", stderr="")

    def stop_command(self, sandbox_id: str, process_id: int) -> None:
        pass

    def put_file(self, sandbox_id: str, path: str, data: bytes, *, user=None) -> None:
        self.files[(sandbox_id, path)] = data

    def get_file(self, sandbox_id: str, path: str, *, user=None) -> bytes:
        return self.files[(sandbox_id, path)]

    def usage_seconds(self, sandbox_id: str) -> float:
        return 12.5

    def delete(self, sandbox_id: str) -> None:
        if self.delete_404 or sandbox_id not in self.boxes:
            raise AgentenvError("agentenv delete failed: HTTP 404 Not Found", status=404)
        self.boxes.pop(sandbox_id, None)
        self.deleted.append(sandbox_id)


def test_agentenv_single_and_compose_probe_reattach_tracker_and_idempotent_teardown(monkeypatch):
    monkeypatch.setenv("YETO_SANDBOX_RUN_LABEL", "run-ae")
    monkeypatch.setenv("YETO_SANDBOX_SHARD", "host-0")
    monkeypatch.setenv("YETO_SAMPLER_INCARNATION", "inc-1")

    client = _FakeAgentenvReattachClient({
        "ae-single-1": agentenv_labels.Listed("ae-single-1", {"yeto_run": "run-ae", "yeto_shard": "host-0", "yeto_inc": "inc-1"}, "running"),
        "ae-compose-1": agentenv_labels.Listed("ae-compose-1", {"yeto_run": "run-ae", "yeto_shard": "host-0", "yeto_inc": "inc-1"}, "running"),
        "ae-paused-1": agentenv_labels.Listed("ae-paused-1", {"yeto_run": "run-ae", "yeto_shard": "host-0", "yeto_inc": "inc-1"}, "paused"),
        "ae-foreign-1": agentenv_labels.Listed("ae-foreign-1", {"yeto_run": "other-run", "yeto_shard": "host-0", "yeto_inc": "inc-1"}, "running"),
    })
    quota = AgentenvQuota(4, 10)

    async def go():
        base_held = held_count()

        # Single-image capture + round-trip + probe + reattach
        h_single = SandboxHandle(
            provider="agentenv", sandbox_id="ae-single-1",
            run_label="run-ae", shard="host-0", incarnation="inc-1",
            trajectory_id="traj-ae-1", endpoint="https://gw.example.com",
            workdir="/work", extra={"mode": "single", "template": "img:v1", "name": "t1"},
        )
        probe_ok = await AgentenvSandbox.probe(h_single, client=client)
        assert probe_ok.alive and probe_ok.owner_matched and probe_ok.state == "running"

        reattached = await AgentenvSandbox.reattach(h_single, client=client, quota=quota, poll_interval_s=0.0)
        assert reattached.sandbox_id == "ae-single-1"
        assert reattached._reattached is True and reattached.forked is True
        assert held_count() == base_held + 1
        assert "ae-single-1" in _TRACKER.snapshot()[0]
        captured = reattached.capture_handle(trajectory_id="traj-ae-1")
        assert captured is not None and captured.sandbox_id == "ae-single-1" and captured.extra["mode"] == "single"

        out = await reattached.exec("echo hi")
        assert out.return_code == 0 and "reattached-ok" in out.stdout
        assert client.commands[-1][2] is None  # single-image uses default shell

        # Compose reattach restores _compose_project and /bin/sh shell
        h_compose = SandboxHandle(
            provider="agentenv", sandbox_id="ae-compose-1",
            run_label="run-ae", shard="host-0", incarnation="inc-1",
            trajectory_id="traj-ae-2", endpoint="https://gw.example.com",
            compose_project="proj-compose-1", workdir="/app",
            extra={"mode": "compose", "template": "aenv/aenv-compose:fp", "name": "t2"},
        )
        comp_box = await AgentenvSandbox.reattach(h_compose, client=client, quota=quota, poll_interval_s=0.0)
        assert comp_box._compose_project == "proj-compose-1"
        assert comp_box._command_shell == ["/bin/sh", "-c"]
        assert held_count() == base_held + 2
        await comp_box.vm_exec("docker compose ps", timeout_s=10)
        assert client.commands[-1][2] == ["/bin/sh", "-c"]
        comp_handle = comp_box.capture_handle(trajectory_id="traj-ae-2")
        assert comp_handle is not None and comp_handle.compose_project == "proj-compose-1"
        assert comp_handle.extra["mode"] == "compose"

        # Ownership mismatch & stopped state are refused on probe and reattach
        h_foreign = SandboxHandle(provider="agentenv", sandbox_id="ae-foreign-1",
                                  run_label="run-ae", shard="host-0", incarnation="inc-1", trajectory_id="t3")
        p_foreign = await AgentenvSandbox.probe(h_foreign, client=client)
        assert not p_foreign.alive and not p_foreign.owner_matched and p_foreign.reason == "owner_mismatch"
        with pytest.raises(AgentenvError, match="owner_mismatch"):
            await AgentenvSandbox.reattach(h_foreign, client=client, quota=quota)

        h_paused = SandboxHandle(provider="agentenv", sandbox_id="ae-paused-1",
                                 run_label="run-ae", shard="host-0", incarnation="inc-1", trajectory_id="t4")
        p_paused = await AgentenvSandbox.probe(h_paused, client=client)
        assert not p_paused.alive and p_paused.owner_matched and p_paused.reason == "stopped"

        # Fallback to list_sandboxes when client has no get_sandbox
        list_only_client = _FakeAgentenvReattachClient(client.boxes, use_get_sandbox=False)
        assert (await AgentenvSandbox.probe(h_single, client=list_only_client)).alive
        assert (await AgentenvSandbox.probe(h_foreign, client=list_only_client)).reason == "owner_mismatch"

        # Close releases tracker & deletes microVMs
        await reattached.close()
        await comp_box.close()
        assert held_count() == base_held

        # Idempotent 404 teardown
        await AgentenvSandbox.teardown_handle(h_single, client=client)

    asyncio.run(go())


def test_agentenv_sweep_stale_honors_exclude_ids():
    client = _FakeAgentenvReattachClient({
        "ae-keep": agentenv_labels.Listed("ae-keep", {"yeto_run": "r1", "yeto_shard": "s0", "yeto_inc": "inc-old"}, "running"),
        "ae-drop": agentenv_labels.Listed("ae-drop", {"yeto_run": "r1", "yeto_shard": "s0", "yeto_inc": "inc-old"}, "running"),
        "ae-curr": agentenv_labels.Listed("ae-curr", {"yeto_run": "r1", "yeto_shard": "s0", "yeto_inc": "inc-new"}, "running"),
    })
    owner = agentenv_labels.Owner(run="r1", shard="s0", inc="inc-new")
    deleted = agentenv_labels.sweep_stale(client, owner, exclude_ids=["ae-keep"])
    assert deleted == ["ae-drop"]
    assert "ae-keep" in client.boxes and "ae-curr" in client.boxes


class _FakeBoatReattachClient:
    def __init__(self, boxes: dict[str, boat_labels.SandboxInfo] | None = None, *,
                 container_running: dict[str, bool] | None = None) -> None:
        self.boxes: dict[str, boat_labels.SandboxInfo] = dict(boxes or {})
        self.container_running: dict[str, bool] = dict(container_running or {})
        self.commands: list[tuple[str, str]] = []
        self.deleted: list[str] = []

    def list_sandboxes(self):
        return list(self.boxes.values())

    def state(self, sandbox_id: str) -> str:
        if sandbox_id not in self.boxes:
            raise BoatError("404 not found")
        return self.boxes[sandbox_id].state

    def start_command(self, sandbox_id: str, command: str) -> int:
        if sandbox_id not in self.boxes:
            raise BoatError("404 not found")
        self.commands.append((sandbox_id, command))
        return len(self.commands)

    def command_status(self, sandbox_id: str, process_id: int) -> BoatCommandStatus:
        sid, cmd = self.commands[process_id - 1]
        if "docker inspect" in cmd:
            ok = self.container_running.get(sid, True)
            return BoatCommandStatus(running=False, exit_code=0, stdout="true\n" if ok else "false\n", stderr="")
        return BoatCommandStatus(running=False, exit_code=0, stdout="boat-ok\n", stderr="")

    def stop_command(self, sandbox_id: str, process_id: int) -> None:
        pass

    def usage_seconds(self, sandbox_id: str) -> float:
        return 19.0

    def delete(self, sandbox_id: str) -> None:
        if sandbox_id not in self.boxes:
            raise BoatError("HTTP 404 sandbox not found")
        self.boxes.pop(sandbox_id, None)
        self.deleted.append(sandbox_id)


def test_boat_probe_ownership_reattach_never_recycles_and_idempotent_teardown(monkeypatch):
    monkeypatch.setenv("YETO_BOAT_RUN_ID", "run-b")
    monkeypatch.setenv("YETO_BOAT_ISLAND", "host-b")
    monkeypatch.setenv("YETO_BOAT_INCARNATION", "inc-1")

    client = _FakeBoatReattachClient(
        boxes={
            "bx-live": boat_labels.SandboxInfo("bx-live", "ytl1.run-b.host-b.inc-1.t1", "ready"),
            "bx-cstop": boat_labels.SandboxInfo("bx-cstop", "ytl1.run-b.host-b.inc-1.t2", "ready"),
            "bx-vstop": boat_labels.SandboxInfo("bx-vstop", "ytl1.run-b.host-b.inc-1.t3", "stopped"),
            "bx-other": boat_labels.SandboxInfo("bx-other", "ytl1.other-run.host-b.inc-1.t4", "ready"),
        },
        container_running={"bx-live": True, "bx-cstop": False},
    )
    quota = BoatQuota(4, 12)

    async def go():
        h_live = SandboxHandle(
            provider="boat", sandbox_id="bx-live", run_label="run-b", shard="host-b",
            incarnation="inc-1", trajectory_id="traj-b-1",
            extra={"machine_type": "small", "container_name": "main", "pooled": True},
        )
        p_ok = await BoatSandbox.probe(h_live, client=client)
        assert p_ok.alive and p_ok.owner_matched and p_ok.state == "ready"

        # Container stopped inside live VM -> container_stopped
        h_cstop = SandboxHandle.from_dict({**h_live.to_dict(), "sandbox_id": "bx-cstop"})
        p_cstop = await BoatSandbox.probe(h_cstop, client=client)
        assert not p_cstop.alive and p_cstop.reason == "container_stopped"

        # VM stopped -> stopped
        h_vstop = SandboxHandle.from_dict({**h_live.to_dict(), "sandbox_id": "bx-vstop"})
        p_vstop = await BoatSandbox.probe(h_vstop, client=client)
        assert not p_vstop.alive and p_vstop.reason == "stopped"

        # Cross-run VM -> owner_mismatch
        h_other = SandboxHandle.from_dict({**h_live.to_dict(), "sandbox_id": "bx-other"})
        p_other = await BoatSandbox.probe(h_other, client=client)
        assert not p_other.alive and not p_other.owner_matched and p_other.reason == "owner_mismatch"
        with pytest.raises(BoatError, match="owner_mismatch"):
            await BoatSandbox.reattach(h_other, client=client, quota=quota)

        # Reattach succeeds, captures handle, runs exec, and NEVER returns to BoatSandboxPool
        box = await BoatSandbox.reattach(h_live, client=client, quota=quota, poll_interval_s=0.0)
        assert box._reattached is True and box.sandbox_id == "bx-live"
        captured = box.capture_handle(trajectory_id="traj-b-1", pooled=False)
        assert captured is not None and captured.provider == "boat" and captured.sandbox_id == "bx-live"
        out = await box.exec("echo hi")
        assert out.return_code == 0 and "boat-ok" in out.stdout

        pool = BoatSandboxPool(client, quota, max_idle=4)
        await pool.release(box, reusable=True)
        assert len(pool._idle) == 0, "reattached Boat VM must be destroyed, never returned to reuse pool"
        assert "bx-live" in client.deleted

        # Idempotent 404 teardown
        await BoatSandbox.teardown_handle(h_live, client=client)

    asyncio.run(go())


def test_boat_labels_sweep_honors_exclude_ids():
    client = _FakeBoatReattachClient(boxes={
        "bx-keep": boat_labels.SandboxInfo("bx-keep", "ytl1.r1.s0.inc-old.t1", "ready"),
        "bx-drop": boat_labels.SandboxInfo("bx-drop", "ytl1.r1.s0.inc-old.t2", "ready"),
        "bx-curr": boat_labels.SandboxInfo("bx-curr", "ytl1.r1.s0.inc-new.t3", "ready"),
    })
    deleted = boat_labels.sweep_stale_incarnations(
        {"YETO_BOAT_RUN_ID": "r1", "YETO_BOAT_ISLAND": "s0", "YETO_BOAT_INCARNATION": "inc-new"},
        client_factory=lambda: client,
        exclude_ids=["bx-keep"],
    )
    assert deleted == ["bx-drop"]
    assert "bx-keep" in client.boxes and "bx-curr" in client.boxes


# =============================================================================
# Task 3.3: Multi-provider SessionHost validation matrix
# =============================================================================


def _present(*paths: str):
    return lambda p: p in paths


def _provider_spec(provider: str, *, host: str = "local", proxy_listen: str = "0.0.0.0:18080",
                   proxy_public_base: str | None = "https://proxy.example.com",
                   proxy_secret: Any = None, docker_host: Any = None,
                   envs: Any = None, engines: Any = None, **extra):
    spec = _spec(envs=envs)
    spec["agentic"]["setup"].pop("sandbox", None)
    spec["agentic"]["setup"]["provider"] = provider
    spec["agentic"]["task_defaults"]["provider"] = provider
    sec: dict[str, Any] = {
        "host": host,
        "proxy_listen": proxy_listen,
        "tokenizer": "/srv/tokenizers/kimi-k3.1-pro",
        "engines": copy.deepcopy(engines or STATIC),
    }
    if docker_host is not None:
        sec["docker_host"] = docker_host
    if proxy_public_base is not None:
        sec["proxy_public_base"] = proxy_public_base
    if proxy_secret is not None:
        sec["proxy_secret"] = proxy_secret
    sec.update(extra)
    spec["session_host"] = sec
    return spec


@pytest.mark.parametrize("provider", ["agentenv", "boat"])
def test_agentenv_and_boat_session_host_pass_static_runtime_and_launch_without_docker_socket(provider, tmp_path):
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    agent_sec = tmp_path / "agent.secret"
    agent_sec.write_text("agent-k\n")
    proxy_sec = tmp_path / "proxy.secret"
    proxy_sec.write_text("proxy-k\n")

    spec = _provider_spec(
        provider,
        host="local",
        proxy_listen="0.0.0.0:18080",
        proxy_public_base="https://proxy.example.com",
        proxy_secret={"path": str(proxy_sec)},
        engines={**copy.deepcopy(POOL), "agent_secret": {"path": str(agent_sec)}},
        tokenizer=str(tokenizer),
    )
    spec["sampler_id"] = f"{provider}-host-0"

    # Static check passes with no local docker socket and with engine pool role
    parsed = sh.check_session_host_static(spec)
    assert parsed is not None
    assert parsed.provider == provider
    assert parsed.docker_host is None
    assert parsed.proxy_public_base == "https://proxy.example.com"
    assert parsed.proxy_secret == ("path", str(proxy_sec))
    assert sh.check_session_host_static(spec, pool_config={"role": "engine"}) is not None
    assert entry.check_spec_static(spec) is not None

    # Runtime check passes WITHOUT /var/run/docker.sock existing!
    ok = _present(str(tokenizer), str(agent_sec), str(proxy_sec))
    rt = sh.refuse_session_host_start(spec, {}, exists=ok)
    assert rt is not None and rt.docker_host is None

    # host_docker_host leaves DOCKER_HOST untouched when docker_host is None
    env: dict[str, str] = {}
    assert entry.host_docker_host(rt, env) is None
    assert "DOCKER_HOST" not in env

    # Launch prepare succeeds without docker socket
    out, notes = launch.prepare(
        spec, environ={}, run_prefix="r-multi",
        exists=ok,
        sshd=lambda u: {"gatewayports": "no", "clientaliveinterval": "15", "clientalivecountmax": "4"},
    )
    assert "setup" not in out["agentic"]
    assert any(f"provider {provider}" in n and "public_base https://proxy.example.com" in n for n in notes)


@pytest.mark.parametrize("provider", ["agentenv", "boat"])
def test_agentenv_and_boat_refuse_preemptible_hosts_pools_and_reclaim_markers(provider):
    envs = copy.deepcopy(ENVS)
    envs["hosts"][0]["preemptible"] = True
    spec_preempt = _provider_spec(
        provider, host="sbx-a", envs=envs,
        proxy_secret={"env": "PROXY_KEY"},
    )
    with pytest.raises(sh.SessionHostError, match="marked preemptible: true"):
        sh.check_session_host_static(spec_preempt)

    # Even host="local" is refused if agentic.envs.hosts defines "local" as preemptible
    local_envs = {"run": "r1", "hosts": [{"name": "local", "docker_host": "unix:///var/run/docker.sock",
                                          "preemptible": True}]}
    spec_local_preempt = _provider_spec(provider, host="local", envs=local_envs, proxy_secret={"env": "PROXY_KEY"})
    with pytest.raises(sh.SessionHostError, match="marked preemptible: true"):
        sh.check_session_host_static(spec_local_preempt)

    # Spot & non-spot sampler pools are still refused
    spec_ok = _provider_spec(provider, host="local", proxy_secret={"env": "PROXY_KEY"})
    for pool_cfg, needle in (
        ({"provider": {"kind": "daytona", "spot": True}}, "daytona, spot"),
        ({"provider": {"kind": "modal"}}, "modal, spot"),
        ({"provider": {"kind": "nc"}}, "provider nc"),
    ):
        with pytest.raises(sh.SessionHostError, match=needle):
            sh.check_session_host_static(spec_ok, pool_config=pool_cfg)

    # Spot reclaim marker is refused at runtime
    ok = _present("/srv/tokenizers/kimi-k3.1-pro", "/etc/yeto/agent.secret")
    with pytest.raises(sh.SessionHostError, match="spot reclaim marker"):
        sh.check_session_host_runtime(
            spec_ok, {"YETO_SPOT_RECLAIM_MARKER": "/tmp/reclaim", "PROXY_KEY": "secret"}, exists=ok)


@pytest.mark.parametrize("provider", ["agentenv", "boat"])
def test_agentenv_and_boat_require_path_secret_for_external_public_base(provider):
    ok = _present("/srv/tokenizers/kimi-k3.1-pro", "/etc/yeto/agent.secret")

    # 1. External proxy_public_base without proxy_secret -> refused at static check
    spec_no_secret = _provider_spec(provider, proxy_public_base="https://proxy.example.com", proxy_secret=None)
    with pytest.raises(sh.SessionHostError, match="external proxy_public_base .* requires a path_secret"):
        sh.check_session_host_static(spec_no_secret)

    # 2. Non-loopback proxy_listen without proxy_public_base or any secret -> refused at runtime
    spec_exposed_listen = _provider_spec(provider, proxy_listen="0.0.0.0:18080", proxy_public_base=None,
                                         proxy_secret=None)
    assert sh.check_session_host_static(spec_exposed_listen) is not None
    with pytest.raises(sh.SessionHostError, match="external public_base .* requires a path_secret"):
        sh.check_session_host_runtime(spec_exposed_listen, {}, exists=ok)

    # 3. Runtime YETO_RECORDS_PROXY_PUBLIC_BASE without YETO_RECORDS_PROXY_SECRET_FILE -> refused at runtime
    spec_loopback = _provider_spec(provider, proxy_listen="127.0.0.1:18080", proxy_public_base=None,
                                   proxy_secret=None)
    assert sh.check_session_host_static(spec_loopback) is not None
    # Pure loopback without public_base passes runtime check
    assert sh.check_session_host_runtime(spec_loopback, {}, exists=ok) is not None
    with pytest.raises(sh.SessionHostError, match="external public_base .* requires a path_secret"):
        sh.check_session_host_runtime(
            spec_loopback, {"YETO_RECORDS_PROXY_PUBLIC_BASE": "https://public.example.com"}, exists=ok)
    # Missing secret file at runtime -> refused
    with pytest.raises(sh.SessionHostError, match="does not exist on this machine"):
        sh.check_session_host_runtime(
            spec_loopback,
            {"YETO_RECORDS_PROXY_PUBLIC_BASE": "https://public.example.com",
             "YETO_RECORDS_PROXY_SECRET_FILE": "/etc/yeto/missing.secret"},
            exists=ok,
        )
    # Existing YETO_RECORDS_PROXY_SECRET_FILE satisfies runtime guardrail
    ok_with_sec = _present("/srv/tokenizers/kimi-k3.1-pro", "/etc/yeto/agent.secret", "/etc/yeto/proxy.secret")
    assert sh.check_session_host_runtime(
        spec_loopback,
        {"YETO_RECORDS_PROXY_PUBLIC_BASE": "https://public.example.com",
         "YETO_RECORDS_PROXY_SECRET_FILE": "/etc/yeto/proxy.secret"},
        exists=ok_with_sec,
    ) is not None

    # 4. Loopback proxy_public_base does not require proxy_secret
    spec_loopback_pub = _provider_spec(provider, proxy_listen="127.0.0.1:18080",
                                       proxy_public_base="http://127.0.0.1:18080", proxy_secret=None)
    assert sh.check_session_host_static(spec_loopback_pub) is not None
    assert sh.check_session_host_runtime(spec_loopback_pub, {}, exists=ok) is not None


def test_resolve_proxy_secret_prefers_env_file_then_spec_secret(tmp_path: Path):
    spec_file = tmp_path / "spec.secret"
    spec_file.write_text("from-spec-file\n")
    env_file = tmp_path / "env.secret"
    env_file.write_text("from-env-file\n")

    spec = _provider_spec("agentenv", proxy_secret={"path": str(spec_file)})
    parsed = sh.parse_session_host(spec)
    assert sh.resolve_proxy_secret(parsed, {}) == "from-spec-file"
    assert sh.resolve_proxy_secret(parsed, {"YETO_RECORDS_PROXY_SECRET_FILE": str(env_file)}) == "from-env-file"

    spec_env = _provider_spec("boat", proxy_secret={"env": "MY_PROXY_SECRET"})
    parsed_env = sh.parse_session_host(spec_env)
    assert sh.resolve_proxy_secret(parsed_env, {"MY_PROXY_SECRET": "from-env-var"}) == "from-env-var"
    assert sh.resolve_proxy_secret(parsed_env, {}) is None


def test_gate_from_spec_skips_docker_for_agentenv_and_boat_session_hosts(tmp_path: Path):
    from yeto.rl.engine import store_dispense as sd

    def no_docker(_host):
        raise AssertionError("agentenv/boat session host must never construct DockerHost")

    # AgentENV with gateway entry
    ae_spec = _provider_spec(
        "agentenv", host="local", proxy_secret={"env": "PROXY_KEY"},
        envs={"run": "r1", "agentenv_gateways": [{"name": "gw-0", "api_url": "https://gw.example.com",
                                                  "max_sandboxes": 16}]},
    )
    gate_ae = gate_mod.gate_from_spec(ae_spec, None, environ={}, docker_factory=no_docker)
    assert gate_ae is not None and gate_ae.gateway is not None and gate_ae.docker is None

    # Boat with envs host metadata -> no DockerHost created, check_docker is safe no-op
    boat_spec = _provider_spec(
        "boat", host="sbx-a", proxy_secret={"env": "PROXY_KEY"},
        envs=ENVS,
    )
    gate_boat = gate_mod.gate_from_spec(boat_spec, sd.DirObjects(tmp_path), environ={}, docker_factory=no_docker)
    assert gate_boat is not None and gate_boat.docker is None
    gate_boat.check_docker()  # no-op, no DockerError


def test_sandbox_gate_sweep_stale_forwards_whitelist(tmp_path: Path):
    from yeto.rl.engine import store_dispense as sd
    from yeto.sandbox.envs import parse_envs

    docker = _FakeDocker({
        "cid_keep_111111111111": _docker_container("r1", "s0", "inc-old", "proj-keep"),
        "cid_drop_222222222222": _docker_container("r1", "s0", "inc-old", "proj-drop"),
    })
    cfg = parse_envs(ENVS, run="r1")
    owner = trial_labels.Owner(run="r1", shard="s0", inc="inc-new")
    gate = gate_mod.SandboxGate(sd.DirObjects(tmp_path), cfg, host=cfg.hosts[0], group_size=1,
                                provider="remote-docker", docker=docker, owner=owner)
    removed = gate.sweep_stale(exclude_ids=["cid_keep_111111111111"])
    assert removed == 1
    assert "cid_keep_111111111111" in docker.containers
    assert "cid_drop_222222222222" not in docker.containers
