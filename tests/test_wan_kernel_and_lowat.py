"""Tests for WAN kernel tuning (tcp_slow_start_after_idle=0, node coverage)
and mixed-stream TCP_NOTSENT_LOWAT socket configuration."""

from __future__ import annotations

import os
import socket
import struct
import subprocess
import sys
from types import SimpleNamespace

import pytest

from yeto.launch import remote_setup


# --------------------------------------------------------------------------- 1.1 WAN_TUNING

def test_wan_tuning_includes_slow_start_after_idle_and_is_best_effort():
    assert "net.ipv4.tcp_slow_start_after_idle=0" in remote_setup.WAN_TUNING
    assert "net.ipv4.tcp_slow_start_after_idle=0" in remote_setup.WAN_TUNING_NONINTERACTIVE

    for snippet in (remote_setup.WAN_TUNING, remote_setup.WAN_TUNING_NONINTERACTIVE):
        clauses = [c.strip() for c in snippet.split(";") if c.strip()]
        assert len(clauses) == 5
        for clause in clauses:
            assert clause.endswith("2>/dev/null || true"), f"clause not best-effort: {clause!r}"
        subprocess.run(["bash", "-n"], input=snippet + "\n", text=True, check=True)

    for clause in [c.strip() for c in remote_setup.WAN_TUNING_NONINTERACTIVE.split(";") if c.strip()]:
        assert clause.startswith("sudo -n "), f"clause must use non-interactive sudo: {clause!r}"


def test_wan_tuning_noninteractive_degrades_silently_without_passwordless_sudo(tmp_path):
    """When sudo fails (no passwordless sudo / restricted kernel), exit 0 with no output."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_sudo = fake_bin / "sudo"
    fake_sudo.write_text("#!/bin/sh\necho 'sudo: a password is required' >&2\nexit 1\n")
    fake_sudo.chmod(0o755)
    env = dict(os.environ, PATH=f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}")
    res = subprocess.run(
        ["bash", "-eu", "-c", remote_setup.WAN_TUNING_NONINTERACTIVE],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    assert res.stdout == "" and res.stderr == ""


def test_skypilot_and_syncer_setups_carry_slow_start_after_idle(monkeypatch, tmp_path):
    """Syncer and SkyPilot setup builders inherit the updated WAN_TUNING."""
    from yeto.launch import syncer as syncer_launch

    captured = {}

    class _FakeTask:
        def __init__(self, **kw):
            captured.update(kw)
            self.setup = kw.get("setup")

        def set_resources(self, res):
            self.resources = res

    fake_sky = SimpleNamespace(Task=_FakeTask, Resources=lambda **kw: kw)
    monkeypatch.setitem(sys.modules, "sky", fake_sky)
    monkeypatch.setattr(syncer_launch, "syncer_store_upload_sidecar", lambda args: ("", "", {}))
    monkeypatch.setattr(syncer_launch, "syncer_tape_sidecar", lambda args, n: ("", "", {}))
    monkeypatch.setattr(syncer_launch, "_syncer_envs_and_secrets", lambda args, base: (base, None))
    monkeypatch.setattr(syncer_launch, "syncer_command", lambda args, n: "syncer-run")
    monkeypatch.setattr(syncer_launch, "syncer_ports", lambda args: [50051])
    monkeypatch.setattr(syncer_launch, "syncer_disk_resources", lambda args: {"disk_size": 50})
    fake_bin = tmp_path / "yeto-syncer"
    fake_bin.write_bytes(b"bin")
    monkeypatch.setattr(syncer_launch, "build_syncer_binary", lambda: fake_bin)

    args = SimpleNamespace(syncer_region="us-east-1", syncer_memory=16, wandb=False)
    task = syncer_launch.make_syncer_task(args, 2)
    assert "net.ipv4.tcp_slow_start_after_idle=0" in task.setup

    # Also verify SkyPilot learner/RL island task modules share the same WAN_TUNING object
    from yeto.launch import diffusion_sample, learner_task, rl_island_task

    assert learner_task.WAN_TUNING is remote_setup.WAN_TUNING
    assert rl_island_task.WAN_TUNING is remote_setup.WAN_TUNING
    assert diffusion_sample.WAN_TUNING is remote_setup.WAN_TUNING


# --------------------------------------------------------------------------- 1.2 Node coverage

def test_nc_docker_host_script_includes_noninteractive_wan_tuning():
    from yeto.launch.nc import ssh_sampler

    script = ssh_sampler.docker_host_script()
    assert remote_setup.WAN_TUNING_NONINTERACTIVE in script
    assert "net.ipv4.tcp_slow_start_after_idle=0" in script
    assert "sudo -n sysctl" in script
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)


def test_ssh_trainer_preflight_applies_wan_tuning_and_ignores_sudo_failure(tmp_path, monkeypatch):
    from yeto.hw import card_tools
    from yeto.launch.node_inventory import parse_node
    from yeto.launch.ssh_trainer_island import SshOps, SshTrainerIslands, SshTrainerSpec

    monkeypatch.setattr(card_tools, "check_cards", lambda family, text, **kw: [])
    node = parse_node(
        {
            "name": "n0",
            "host": "10.0.0.1",
            "device_family": "cuda",
            "cpu_arch": "x86_64",
            "card": "H200",
            "cards_per_node": 8,
            "hbm_gib": 141,
            "host_memory_gib": 1024,
            "fabric": "tcp",
            "runtime": "rootfs",
        },
        index=0,
    )
    spec = SshTrainerSpec(nodes=(node,), run_id="r1", workdir="/srv/yeto", command=("-m", "train"))

    class _NoSudoOps(SshOps):
        def __init__(self):
            self.runs = []

        def run(self, n, script, *, timeout=300.0):
            self.runs.append((n.name, script))
            if script == "uname -m":
                return subprocess.CompletedProcess([], 0, stdout="x86_64\n", stderr="")
            if "tcp_slow_start_after_idle" in script:
                # Even if an SSH transport error or non-zero return occurred, preflight must continue.
                raise RuntimeError("sudo denied")
            return subprocess.CompletedProcess([], 0, stdout="cards", stderr="")

    ops = _NoSudoOps()
    islands = SshTrainerIslands(spec, name="t", jobs_path=tmp_path / "jobs.json", ops=ops)
    islands.preflight()
    assert islands.checked
    tuning_calls = [s for _, s in ops.runs if "tcp_slow_start_after_idle=0" in s]
    assert tuning_calls == [remote_setup.WAN_TUNING_NONINTERACTIVE]


def test_ssh_sampler_pool_start_applies_wan_tuning_and_degrades_on_failure(tmp_path, monkeypatch):
    from yeto.launch import ssh_sampler_pool as sp
    from yeto.launch.nc import cli
    from yeto.launch.node_inventory import parse_node

    node = parse_node(
        {
            "name": "node-a",
            "host": "node-a",
            "device_family": "cuda",
            "cpu_arch": "x86_64",
            "card": "H200",
            "cards_per_node": 8,
            "hbm_gib": 141,
            "host_memory_gib": 1024,
        },
        index=0,
    )
    conf = sp.parse_config(
        {
            "provider": {
                "kind": "ssh",
                "workdir": "/srv/yeto/run0",
                "runtime": "container",
                "container": {"engine": "docker", "image": "img"},
                "store": "/srv/yeto/run0/store",
                "node_runtime": False,
            }
        },
        inventory=[node],
    )
    spec_template = tmp_path / "spec.json"
    spec_template.write_text('{"sampler_id": "s0"}\n')
    cfg = {
        "run": "r1",
        "shard_base": "s",
        "pool": "p0",
        "run_prefix": "r1",
        "provider": {"kind": "ssh"},
        "accounts": [0],
        "spec": str(spec_template),
    }

    class _FakeRun:
        def __init__(self):
            self.cmds = []

        def __call__(self, argv, **kw):
            if argv[0] == "git":
                return SimpleNamespace(returncode=0, stdout="abc123\n", stderr="")
            cmd = argv[-1]
            self.cmds.append(cmd)
            if "tcp_slow_start_after_idle" in cmd:
                return SimpleNamespace(returncode=1, stdout="", stderr="sudo: a password is required")
            if "YETO_SSH_CARDS_BEGIN" in cmd:
                cards = "\n".join(f"{i}, NVIDIA H200, 143771 MiB" for i in range(8))
                out = f"YETO_SSH_ARCH x86_64\nYETO_SSH_FREE_GIB 300\nYETO_SSH_CARDS_BEGIN\n{cards}\nYETO_SSH_CARDS_END rc=0\n"
                return SimpleNamespace(returncode=0, stdout=out, stderr="")
            if "run -d" in cmd:
                return SimpleNamespace(returncode=0, stdout="YETO_SSH_STARTED container=yeto-sampler-s0\n", stderr="")
            return SimpleNamespace(returncode=0, stdout="stopped\n", stderr="")

    class _Pop:
        stdout = None

        def __init__(self, *a, **k):
            pass

        def wait(self):
            return 0

    monkeypatch.setattr(sp.subprocess, "Popen", _Pop)
    monkeypatch.setattr(cli.tasks, "sampler_spec", lambda spec, sampler_id, shards: dict(spec, sampler_id=sampler_id))
    monkeypatch.setattr(cli.tasks, "apply_sampler_overrides", lambda spec, **kw: spec)
    run = _FakeRun()
    ops = sp.SshSamplerPoolOps(cfg, conf=conf, run=run, state_dir=tmp_path)
    ticket = ops.order(0)
    member = SimpleNamespace(
        account=0,
        ticket=ticket,
        shard="s0",
        data_slot=None,
        replaces_shard=None,
        predecessor_lost=False,
    )
    ops.start(member, ["s0"])

    tuning_calls = [c for c in run.cmds if "tcp_slow_start_after_idle=0" in c]
    assert tuning_calls == [remote_setup.WAN_TUNING_NONINTERACTIVE]
    # preflight_script stays untouched (no WAN_TUNING embedded there)
    assert "tcp_slow_start_after_idle" not in sp.preflight_script(node, conf)


# --------------------------------------------------------------------------- 1.3 TCP_NOTSENT_LOWAT

class _FakeSocket:
    def __init__(self, *, raise_oserror: bool = False):
        self.opts: list[tuple[int, int, int]] = []
        self.raise_oserror = raise_oserror

    def setsockopt(self, level: int, optname: int, value: int) -> None:
        if self.raise_oserror:
            raise OSError("ENOPROTOOPT")
        self.opts.append((level, optname, value))


def test_set_tcp_notsent_lowat_linux_default_and_overrides(monkeypatch):
    from yeto import protocol

    assert protocol.TCP_NOTSENT_LOWAT_BYTES == 131072
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(socket, "TCP_NOTSENT_LOWAT", 25, raising=False)
    monkeypatch.delenv(protocol.TCP_NOTSENT_LOWAT_ENV, raising=False)

    sock = _FakeSocket()
    assert protocol.set_tcp_notsent_lowat(sock) is True
    assert sock.opts == [(socket.IPPROTO_TCP, 25, 131072)]

    # Env override
    monkeypatch.setenv(protocol.TCP_NOTSENT_LOWAT_ENV, "65536")
    sock2 = _FakeSocket()
    assert protocol.set_tcp_notsent_lowat(sock2) is True
    assert sock2.opts == [(socket.IPPROTO_TCP, 25, 65536)]

    # Explicit argument overrides env
    sock3 = _FakeSocket()
    assert protocol.set_tcp_notsent_lowat(sock3, 262144) is True
    assert sock3.opts == [(socket.IPPROTO_TCP, 25, 262144)]

    # Invalid env falls back to default
    monkeypatch.setenv(protocol.TCP_NOTSENT_LOWAT_ENV, "not-a-number")
    assert protocol.tcp_notsent_lowat_bytes() == 131072


def test_set_tcp_notsent_lowat_disabled_non_linux_and_oserror(monkeypatch):
    from yeto import protocol

    monkeypatch.setattr(socket, "TCP_NOTSENT_LOWAT", 25, raising=False)

    # Disabled via env=0 on Linux
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv(protocol.TCP_NOTSENT_LOWAT_ENV, "0")
    sock = _FakeSocket()
    assert protocol.set_tcp_notsent_lowat(sock) is False
    assert sock.opts == []
    assert protocol.tcp_notsent_lowat_socket_options() == []

    # Disabled via explicit 0
    monkeypatch.delenv(protocol.TCP_NOTSENT_LOWAT_ENV, raising=False)
    assert protocol.set_tcp_notsent_lowat(sock, 0) is False
    assert sock.opts == []

    # OSError degrades silently on Linux
    bad_sock = _FakeSocket(raise_oserror=True)
    assert protocol.set_tcp_notsent_lowat(bad_sock) is False

    # Missing socket constant degrades silently on Linux
    monkeypatch.delattr(socket, "TCP_NOTSENT_LOWAT", raising=False)
    sock_no_opt = _FakeSocket()
    assert protocol.set_tcp_notsent_lowat(sock_no_opt) is False
    assert protocol.tcp_notsent_lowat_socket_options() == []

    # Non-Linux (macOS) silently skips even if socket.TCP_NOTSENT_LOWAT exists
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(socket, "TCP_NOTSENT_LOWAT", 513, raising=False)
    mac_sock = _FakeSocket()
    assert protocol.set_tcp_notsent_lowat(mac_sock) is False
    assert mac_sock.opts == []
    assert protocol.tcp_notsent_lowat_socket_options() == []


def test_syncer_client_dial_applies_tcp_notsent_lowat(monkeypatch):
    from yeto import protocol

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(socket, "TCP_NOTSENT_LOWAT", 25, raising=False)
    monkeypatch.delenv(protocol.TCP_NOTSENT_LOWAT_ENV, raising=False)

    class _DialSock(_FakeSocket):
        def settimeout(self, _t):
            pass

    fake = _DialSock()
    monkeypatch.setattr(socket, "create_connection", lambda addr, timeout=None: fake)

    client = object.__new__(protocol.SyncerClient)
    client.addr = ("127.0.0.1", 50051)
    client.stream_stall_timeout = None
    client._initial_cut_received = SimpleNamespace(is_set=lambda: False)

    got = client._dial(5.0)
    assert got is fake
    assert (socket.IPPROTO_TCP, 25, 131072) in fake.opts
    assert (socket.IPPROTO_TCP, socket.TCP_NODELAY, 1) in fake.opts


def test_task_dispense_and_relay_apply_tcp_notsent_lowat(monkeypatch):
    from yeto import protocol
    from yeto.rl.engine import task_dispense
    from yeto.rl.spot_rollout import relay

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(socket, "TCP_NOTSENT_LOWAT", 25, raising=False)
    monkeypatch.delenv(protocol.TCP_NOTSENT_LOWAT_ENV, raising=False)

    # DispenseConnection
    welcome_body = struct.pack("<HQQIBBQQQ", task_dispense.TASK_PROTOCOL_VERSION, 30000, 1, 16, 0, 0, 0, 0, 0)
    welcome_frame = task_dispense._HEADER.pack(
        task_dispense.MAGIC, task_dispense.MSG_TASK_WELCOME, len(welcome_body)
    ) + welcome_body

    class _StreamSock(_FakeSocket):
        def __init__(self, reply: bytes):
            super().__init__()
            self._buf = bytearray(reply)
            self.closed = False

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.close()
            return False

        def sendall(self, _data: bytes) -> None:
            pass

        def recv(self, n: int) -> bytes:
            out = bytes(self._buf[:n])
            del self._buf[:n]
            return out

        def recv_into(self, view, nbytes=0) -> int:
            n = nbytes or len(view)
            chunk = self.recv(n)
            view[: len(chunk)] = chunk
            return len(chunk)

        def close(self) -> None:
            self.closed = True

    disp_sock = _StreamSock(welcome_frame)
    monkeypatch.setattr(task_dispense.socket, "create_connection", lambda addr, timeout=None: disp_sock)
    conn = task_dispense.DispenseConnection(
        ("127.0.0.1", 50051), learner_id=0, incarnation=1, rows=10, fingerprint=b"\x00" * 32, key=None
    )
    assert (socket.IPPROTO_TCP, 25, 131072) in disp_sock.opts
    conn.close()

    # retire_member
    retired_body = task_dispense._MEMBER_RETIRED.pack(0, 1, 0, 0)
    retired_frame = task_dispense._HEADER.pack(
        task_dispense.MAGIC, task_dispense.MSG_MEMBER_RETIRED, len(retired_body)
    ) + retired_body
    retire_sock = _StreamSock(retired_frame)
    monkeypatch.setattr(task_dispense.socket, "create_connection", lambda addr, timeout=None: retire_sock)
    res = task_dispense.retire_member(("127.0.0.1", 50051), learner_id=0, incarnation=1)
    assert res["incarnation"] == 1
    assert (socket.IPPROTO_TCP, 25, 131072) in retire_sock.opts

    # RelayConnection
    relay_body = relay._WELCOME.pack(relay.RELAY_VERSION, 1, 1024, 16, 4096) + relay._DEPTH.pack(0, 0, 0, 1)
    relay_frame = protocol._HEADER.pack(protocol.MAGIC, relay.MSG_RELAY_WELCOME, len(relay_body)) + relay_body
    relay_sock = _StreamSock(relay_frame)
    monkeypatch.setattr(relay.socket, "create_connection", lambda addr, timeout=None: relay_sock)
    rc = relay.RelayConnection(("127.0.0.1", 50051), role=relay.ROLE_PRODUCER, channel=0, client=1, key=b"")
    rc.connect()
    assert (socket.IPPROTO_TCP, 25, 131072) in relay_sock.opts
    rc.close()


def test_server_httpx_transport_injects_lowat_only_on_linux(monkeypatch):
    httpx = pytest.importorskip("httpx")
    from yeto import protocol
    from yeto.rl.adapters.sampler_engines import server

    created_transports = []
    client_requests = []

    class _FakeResp:
        status_code = 200
        content = b'{"ok": true}'
        text = "ok-text"

        def json(self):
            return {"ok": True}

    class _FakeTransport:
        def __init__(self, **kw):
            created_transports.append(kw)

    class _FakeClient:
        def __init__(self, **kw):
            self.kw = kw

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def request(self, method, url, **kw):
            client_requests.append((method, url, kw, self.kw))
            return _FakeResp()

        def get(self, url, **kw):
            client_requests.append(("GET", url, kw, self.kw))
            return _FakeResp()

    monkeypatch.setattr(httpx, "HTTPTransport", _FakeTransport)
    monkeypatch.setattr(httpx, "Client", _FakeClient)

    # Linux + TCP_NOTSENT_LOWAT present -> injects socket_options
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(socket, "TCP_NOTSENT_LOWAT", 25, raising=False)
    monkeypatch.delenv(protocol.TCP_NOTSENT_LOWAT_ENV, raising=False)

    assert server.httpx_call("POST", "http://127.0.0.1:30000/v1/completions", {"a": 1}, 5.0) == (200, {"ok": True})
    assert server.httpx_get_text("http://127.0.0.1:30000/metrics", 5.0) == (200, "ok-text")
    assert len(created_transports) == 2
    assert created_transports[0] == {
        "socket_options": [(socket.IPPROTO_TCP, 25, 131072)],
        "trust_env": False,
    }
    assert all(req[3]["trust_env"] is False for req in client_requests)

    # Disabled via YETO_TCP_NOTSENT_LOWAT=0 -> transport is None
    monkeypatch.setenv(protocol.TCP_NOTSENT_LOWAT_ENV, "0")
    assert server._httpx_transport(httpx) is None

    # Non-Linux (darwin) -> transport is None even with TCP_NOTSENT_LOWAT
    monkeypatch.delenv(protocol.TCP_NOTSENT_LOWAT_ENV, raising=False)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(socket, "TCP_NOTSENT_LOWAT", 513, raising=False)
    assert server._httpx_transport(httpx) is None
