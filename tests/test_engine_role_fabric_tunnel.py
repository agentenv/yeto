"""Tests for ``engine_tunnel.backend: "ssh" | "fabric"`` in ``yeto.launch.nc.engine_role``.

Verifies:
- Default ``"ssh"`` backend preserves dual OpenSSH containers, static port-slot
  limits, 600 s cooldown, and dry-run output with zero regressions.
- Opt-in ``"fabric"`` backend launches a single ``yeto-fabric agent`` container
  with physically isolated ``bulk`` (vLLM) and ``control`` (``engine-agent``)
  outbound mTLS pools, dynamic ``engine_id`` routing (lifting the static
  ``2 * target`` cap and 600 s cooldown), graceful drain on rotation/stop, and
  structured events without leaking private key material.
- Setting ``YETO_FABRIC_BACKEND=legacy`` immediately forces fallback to ``"ssh"``
  with an explicit mode log line.
"""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import pytest

from tests.test_nc_pool_run import _env  # noqa: F401 - autouse NC env fixture
from tests.test_pool_engine_role import _engine_cfg, _engine_spec
from yeto.fabric_backend import FABRIC_BACKEND_ENV
from yeto.launch.nc import cli, engine_role
from yeto.launch.pool.island_pool import Member


def _tls_files(tmp_path):
    ca = tmp_path / "ca.pem"
    cert = tmp_path / "node.crt"
    key = tmp_path / "node.key"
    ca.write_text("FAKE-CA-CERT\n")
    cert.write_text("FAKE-NODE-CERT\n")
    key.write_text("TOP-SECRET-FABRIC-KEY-MATERIAL\n")
    ca.chmod(0o644)
    cert.chmod(0o644)
    key.chmod(0o600)
    return {
        "tls_ca": {"path": str(ca)},
        "tls_cert": {"path": str(cert)},
        "tls_key": {"path": str(key)},
    }


def _pc(cfg, *, allowed=None):
    return cli.pool_config(cfg, allowed=cli.allowed_accounts() if allowed is None else allowed)


def _fabric_cfg(tmp_path, *, include_ssh_fallback: bool = False, target: int = 2, accounts=None, **tunnel_extra):
    cfg, _path = _engine_cfg(tmp_path, target=target, accounts=accounts or [1, 4])
    tls = _tls_files(tmp_path)
    tunnel = {
        "backend": "fabric",
        "gateway": "gateway.example.org:8443",
        "server_name": "yeto-fabric.internal",
        "control_conns": 2,
        "bulk_conns": 4,
        "drain_timeout_s": 180,
        **tls,
        **tunnel_extra,
    }
    if include_ssh_fallback:
        tunnel["key"] = cfg["engine_tunnel"]["key"]
        tunnel["user"] = cfg["engine_tunnel"]["user"]
    cfg["engine_tunnel"] = tunnel
    return cfg


def test_default_ssh_backend_is_unchanged(tmp_path):
    cfg, _path = _engine_cfg(tmp_path, target=1, accounts=[1, 4])
    pc = _pc(cfg)
    assert engine_role.tunnel_backend(cfg, environ={}) == "ssh"
    assert engine_role.slot_cooldown_s(cfg, environ={}) == engine_role.DEFAULT_SLOT_COOLDOWN_S
    assert engine_role.scale_refusal(cfg, target=5, environ={}) is not None

    lines, problems, notes = engine_role.dry_run_report(cfg, pc, environ={})
    text = "\n".join(lines)
    assert problems == []
    assert engine_role.VLLM_TUNNEL_CONTAINER in text
    assert engine_role.AGENT_TUNNEL_CONTAINER in text
    assert engine_role.FABRIC_TUNNEL_CONTAINER not in text
    assert "engine ports:" in text
    assert any("authorized_keys" in n for n in notes)


def test_fabric_backend_single_agent_isolated_channels_and_dry_run(tmp_path):
    cfg = _fabric_cfg(tmp_path, target=2)
    pc = _pc(cfg)
    assert engine_role.tunnel_backend(cfg, environ={}) == "fabric"

    lines, problems, notes = engine_role.dry_run_report(cfg, pc, environ={})
    text = "\n".join(lines)
    assert problems == []
    assert engine_role.FABRIC_TUNNEL_CONTAINER in text
    assert "backend: fabric" in text
    assert "vllm=127.0.0.1:30000:bulk" in text
    assert "engine-agent=127.0.0.1:18200:control" in text
    assert "--control-conns 2" in text
    assert "--bulk-conns 4" in text
    assert "--drain-timeout-s 180" in text
    assert engine_role.VLLM_TUNNEL_CONTAINER not in text
    assert engine_role.AGENT_TUNNEL_CONTAINER not in text
    # Private key contents must never leak into dry-run output or notes.
    assert "TOP-SECRET-FABRIC-KEY-MATERIAL" not in text
    assert "TOP-SECRET-FABRIC-KEY-MATERIAL" not in "\n".join(notes)
    assert any("YETO_FABRIC_BACKEND=legacy" in n for n in notes)


def test_fabric_backend_lifts_static_port_slots_and_600s_cooldown(tmp_path):
    # Static session_host.engines.pool has only 4 ports (31000-31003), which refuses
    # target=5 in SSH mode (needs 2*5=10 slots) but succeeds with dynamic fabric routing.
    cfg = _fabric_cfg(tmp_path, target=5, accounts=[1, 2, 3, 4, 5])
    pc = cli.pool_config(cfg, allowed=None)

    assert engine_role.slot_cooldown_s(cfg, environ={}) == 0.0
    assert engine_role.scale_refusal(cfg, target=20, environ={}) is None

    lines, problems, _notes = engine_role.dry_run_report(cfg, pc, environ={})
    assert problems == []
    assert sum(1 for ln in lines if "[fabric]:" in ln) == 5

    # Dynamic EngineSlots expands seamlessly and reuses released slots immediately (0 s cooldown).
    now = [1000.0]
    slots = engine_role.EngineSlots(2, cooldown_s=0.0, wall=lambda: now[0], dynamic=True)
    s0 = slots.assign("eng-0", ["eng-0"])
    s1 = slots.assign("eng-1", ["eng-0", "eng-1"])
    s2 = slots.assign("eng-2", ["eng-0", "eng-1", "eng-2"])
    assert (s0, s1, s2) == (0, 1, 2)
    slots.release("eng-1")
    # Reused immediately without waiting 600 s.
    assert slots.assign("eng-3", ["eng-0", "eng-2", "eng-3"]) == 1


def test_fabric_tunnel_spec_and_start_drain_lifecycle(tmp_path):
    cfg = _fabric_cfg(tmp_path, target=1)
    pc = _pc(cfg)
    spec = engine_role.check_engine_pool_spec(cfg, pc, environ={})
    host = engine_role.session_host_of(spec)
    agent = engine_role.agent_config(cfg)
    tunnel = engine_role.tunnel_config(cfg, spec, host, environ={})
    shard = engine_role.engine_shard(spec, host, "eng-0", agent, 0, backend="fabric")

    fspec = engine_role.fabric_tunnel_spec(tunnel, shard, nvme="/mnt/nvme", image="vllm:latest")
    assert fspec.container == engine_role.FABRIC_TUNNEL_CONTAINER
    assert fspec.vllm_service == "vllm=127.0.0.1:30000:bulk"
    assert fspec.agent_service == "engine-agent=127.0.0.1:18200:control"
    assert fspec.vllm_route == "eng-0/vllm:bulk:http"
    assert fspec.agent_route == "eng-0/engine-agent:control:http"
    assert "--stop-timeout" in fspec.run_argv
    assert f"{engine_role.TUNNEL_BACKEND_LABEL}=fabric" in fspec.run_argv

    # Simulate _start_tunnel on a fake node: uploads TLS files (0600 key), cleans legacy SSH
    # containers, drains prior fabric container, starts single fabric container, checks /healthz,
    # and writes structured rl_agentic_tunnel event.
    class FakeNode:
        nvme = "/mnt/nvme"
        yeto_dir = "/tmp/yeto"

        def __init__(self):
            self.puts: list[tuple[str, str, str]] = []
            self.cmds: list[str] = []

        def put(self, text: str, remote: str, *, mode: str = "600") -> bool:
            self.puts.append((remote, mode, text))
            return True

        def sh(self, command: str, *, timeout: float = 600):
            self.cmds.append(command)
            if "docker inspect" in command:
                return SimpleNamespace(returncode=1, stdout="", stderr="")
            if "/healthz" in command:
                return SimpleNamespace(returncode=0, stdout=json.dumps({"status": "ok", "draining": False}), stderr="")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

    node = FakeNode()
    now = [0.0]
    engine_role._start_tunnel(
        node,
        tunnel,
        shard,
        image="vllm:latest",
        python="/usr/bin/python3",
        clock=lambda: now[0],
        sleep=lambda s: now.__setitem__(0, now[0] + s),
    )

    put_modes = {path: mode for path, mode, _ in node.puts}
    assert put_modes["/mnt/nvme/engine-tunnel/tls/ca.pem"] == "644"
    assert put_modes["/mnt/nvme/engine-tunnel/tls/node.crt"] == "644"
    assert put_modes["/mnt/nvme/engine-tunnel/tls/node.key"] == "600"
    assert any(engine_role.VLLM_TUNNEL_CONTAINER in c and "docker rm -f" in c for c in node.cmds)
    assert any("/drain" in c and "docker stop -t 180" in c for c in node.cmds)
    assert any(engine_role.FABRIC_TUNNEL_CONTAINER in c and "docker run -d" in c for c in node.cmds)
    assert any("rl_agentic_tunnel" in c and "tunnel-fabric.jsonl" in c for c in node.cmds)


def test_stop_engine_node_gracefully_drains_in_fabric_mode_and_stays_unchanged_in_ssh(tmp_path):
    member = Member(account=1, ticket="t-1", shard="eng-0")

    ssh_cfg, _path = _engine_cfg(tmp_path, target=1, accounts=[1, 4])
    ssh_cmds: list[list[str]] = []
    engine_role.stop_engine_node(
        ssh_cfg,
        member,
        run=lambda argv, **kw: (ssh_cmds.append(list(argv)), SimpleNamespace(returncode=0, stdout="", stderr=""))[1],
        environ={},
    )
    assert len(ssh_cmds) == 1
    assert "/drain" not in ssh_cmds[0][-1]
    assert engine_role.VLLM_TUNNEL_CONTAINER in ssh_cmds[0][-1]
    assert engine_role.FABRIC_TUNNEL_CONTAINER not in ssh_cmds[0][-1]

    fab_cfg = _fabric_cfg(tmp_path, target=1)
    fab_cmds: list[list[str]] = []
    engine_role.stop_engine_node(
        fab_cfg,
        member,
        run=lambda argv, **kw: (fab_cmds.append(list(argv)), SimpleNamespace(returncode=0, stdout="", stderr=""))[1],
        environ={},
    )
    assert len(fab_cmds) == 1
    assert "/drain" in fab_cmds[0][-1]
    assert f"docker stop -t 180 {engine_role.FABRIC_TUNNEL_CONTAINER}" in fab_cmds[0][-1]


def test_global_fallback_env_forces_fabric_engine_tunnel_back_to_ssh_with_mode_log(tmp_path, caplog):
    cfg = _fabric_cfg(tmp_path, include_ssh_fallback=True, target=1)
    pc = _pc(cfg)
    env = {FABRIC_BACKEND_ENV: "legacy"}

    with caplog.at_level(logging.WARNING, logger="yeto.fabric_backend"):
        lines, problems, notes = engine_role.dry_run_report(cfg, pc, environ=env)

    assert problems == []
    text = "\n".join(lines)
    assert engine_role.VLLM_TUNNEL_CONTAINER in text
    assert engine_role.AGENT_TUNNEL_CONTAINER in text
    assert engine_role.FABRIC_TUNNEL_CONTAINER not in text
    assert any("forced fallback by YETO_FABRIC_BACKEND=legacy" in r.message for r in caplog.records)
    assert any("forced fallback by YETO_FABRIC_BACKEND=legacy" in n for n in notes)


def test_fabric_tunnel_rejects_bad_backend_or_missing_tls(tmp_path):
    cfg = _fabric_cfg(tmp_path, target=1)
    cfg["engine_tunnel"]["backend"] = "wireguard"
    with pytest.raises(engine_role.EngineRoleError, match="backend must be one of"):
        engine_role.tunnel_backend(cfg, environ={})

    cfg2 = _fabric_cfg(tmp_path, target=1)
    del cfg2["engine_tunnel"]["tls_key"]
    pc = _pc(cfg2)
    with pytest.raises(engine_role.EngineRoleError, match="tls_key is required"):
        engine_role.check_engine_pool_spec(cfg2, pc, environ={})

    # Insecure private key permissions are flagged as a local problem.
    cfg3 = _fabric_cfg(tmp_path, target=1)
    (tmp_path / "node.key").chmod(0o644)
    pc3 = _pc(cfg3)
    _lines, problems, _notes = engine_role.dry_run_report(cfg3, pc3, environ={})
    assert any("engine_tunnel.tls_key" in p and "0600" in p for p in problems)
