"""The engine role of a pool (yeto.launch.nc.engine_role): an engine node is replaced
or lost without a shard fence, a handoff record, a ``continues_shard`` or a sandbox
sweep; the dry run plans the engine tunnel's two reverse forwards (bound to the
session host's loopback) and the engine agent per shard; every config the role cannot
run is refused; a pool without the role is untouched.

Fakes only: an in-memory store and cloud, a fake ssh runner, no machine."""

from __future__ import annotations

import copy
import json
import re
import shlex

import pytest

from tests.test_nc_elastic import H, Clock, Cloud, _names, _pool, _ready_member, _run
from tests.test_nc_pool_run import _cfg
from tests.test_nc_pool_run import _env  # noqa: F401 - autouse: the National Compute env of the dry runs
from tests.test_session_host_spec import POOL, _section, _spec
from yeto.launch.nc import cli, engine_role, pool_run
from yeto.launch.pool import status as el
from yeto.launch.pool.island_pool import GONE, READY
from yeto.rl.engine import session_host as sh

ENGINES = {"pool": {"vllm_ports": "31000-31003", "agent_ports": "32000-32003"}, "agent_secret": {"env": "AGENT_KEY"}}


def _keys(tmp_path):
    key, secret = tmp_path / "tunnel.key", tmp_path / "agent.secret"
    key.write_text("fake-tunnel-key-material\n")
    secret.write_text("the-agent-secret-value\n")
    key.chmod(0o600)
    secret.chmod(0o600)
    return {"engine_tunnel": {"key": {"path": str(key)}},
            "engine_agent": {"secret": {"path": str(secret)}, "settings": {"watchdog_interval_s": 0}}}


def _engine_spec(**engines):
    return _spec(_section(engines={**copy.deepcopy(ENGINES), **engines}))


def _engine_cfg(tmp_path, spec_doc=None, **extra):
    extra = {"role": "engine", **_keys(tmp_path), **extra}
    return _cfg(tmp_path, spec_doc=_engine_spec() if spec_doc is None else spec_doc, **extra)


# ------------------------------------------------------------------ no fence, no handoff, no sweep
def _engine_pool(clock, cloud, **kw):
    pool = _pool(clock, cloud, **kw)
    pool.ops = engine_role.EngineRoleOps(cloud)
    return pool


def test_replacing_an_engine_node_at_its_lease_end_fences_nothing_and_writes_nothing():
    clock = Clock()
    cloud = Cloud(clock)
    pool = _engine_pool(clock, cloud, accounts=(1, 4))
    m = _ready_member(pool, clock, cloud)
    _run(pool, clock, m.lease_until + 600)
    assert m.state == GONE and m.replaced_by is not None
    new = next(x for x in pool.members if x.ticket == m.replaced_by)
    assert new.state == READY and new.shard != m.shard
    assert cloud.kinds("fence") == [] and "shard_fenced" not in _names(pool)
    assert cloud.store.objects.data == {}  # no pool-fence lease, no handoff record in the run store
    assert cloud.tickets[new.ticket]["continues"] is None and not cloud.tickets[new.ticket]["lost_pred"]


def test_a_lost_engine_node_is_replaced_without_a_fence_or_a_continued_shard():
    clock = Clock()
    cloud = Cloud(clock)
    pool = _engine_pool(clock, cloud, target=2, accounts=(1, 4, 5), data_slots=2)
    _run(pool, clock, 1800)
    victim = pool.members[0]
    cloud.tickets[victim.ticket]["reachable"] = False  # the node is gone without a word
    _run(pool, clock, clock.t + 3 * 1800)
    assert victim.state == GONE and "node_lost" in _names(pool)
    new = pool.members[-1]
    assert new.ticket != victim.ticket and new.state == READY
    assert cloud.kinds("fence") == [] and cloud.store.objects.data == {}
    assert cloud.tickets[new.ticket]["continues"] is None


def test_the_same_scenario_without_the_role_fences_and_continues_the_shard():
    """The control: the pool's own path does fence and hand the shard on, so the two
    tests above exercise the paths the role turns off."""
    clock = Clock()
    cloud = Cloud(clock)
    pool = _pool(clock, cloud, target=2, accounts=(1, 4, 5), data_slots=2)
    _run(pool, clock, 1800)
    victim = pool.members[0]
    cloud.tickets[victim.ticket].update(state="ended", reason="preempted")
    pool.tick()
    assert cloud.kinds("fence") and cloud.store.objects.data
    assert pool.members[-1].replaces_shard == victim.shard


def test_the_role_hides_every_work_contract_op():
    class Ops:
        def __getattr__(self, name):
            return lambda *a, **k: name

    ops = engine_role.EngineRoleOps(Ops())
    for name in engine_role.HIDDEN_OPS:
        assert getattr(ops, name, None) is None
    assert ops.order(1) == "order" and ops.probe(None) == "probe"
    assert {"fence", "fence_incarnation", "clear_stale_handoff", "write_leave", "pool_ended"} <= engine_role.HIDDEN_OPS


def test_an_agent_that_exited_zero_is_restarted_not_taken_for_the_end_of_the_data():
    probe = el.Probe(node="ok", sampler="exited", exit_code=0, joined=True)
    verdict = el.classify(el.LeaseStatus("active", 10 * H), engine_role.engine_probe(probe), now=0,
                          unreachable_since=None, cfg=el.ElasticConfig(), joined=True)
    assert verdict.kind == el.CRASHED
    refused = el.Probe(node="ok", sampler="exited", exit_code=2)  # spec refused: a config error, as a sampler's
    assert engine_role.engine_probe(refused) is refused


# ------------------------------------------------------------------ the dry run
def test_the_dry_run_plans_two_loopback_reverse_forwards_per_engine_shard(tmp_path, capsys):
    cfg, path = _engine_cfg(tmp_path, target=2, accounts=[1, 4])
    code = pool_run.dry_run(cfg, path)
    out = capsys.readouterr().out
    tunnels = [line for line in out.splitlines() if line.startswith("engine-tunnel ")]
    assert len(tunnels) == 2, out
    for k, line in enumerate(tunnels):
        argv = shlex.split(line.split(": ", 1)[1].rpartition("): ")[2])
        assert argv.count("-R") == 2, line
        assert argv[argv.index("-R") + 1] == f"127.0.0.1:{31000 + k}:127.0.0.1:30000"  # vLLM: the data plane
        assert argv[len(argv) - 2] == f"127.0.0.1:{32000 + k}:127.0.0.1:18200"  # the agent: the control plane
        assert f"to sbx@192.0.2.11:22" in line and engine_role.TUNNEL_CONTAINER in line
    assert "engine role: replacing an engine node fences no shard" in out
    assert "engine agent nc-1: yeto-engine-nc-1" in out and "registers http://127.0.0.1:31001" in out
    assert "the-agent-secret-value" not in out and "fake-tunnel-key-material" not in out
    assert not [line for line in out.splitlines() if line.startswith("problem:")], out
    assert code == 0 and out.rstrip().endswith("pool --dry-run: ok, nothing ordered")


def test_a_sampler_pool_with_role_sampler_plans_exactly_as_without_the_key(tmp_path, capsys):
    cfg, path = _cfg(tmp_path)
    assert pool_run.dry_run(cfg, path) == 0
    before = capsys.readouterr().out
    cfg2, path2 = _cfg(tmp_path, role="sampler")
    assert pool_run.dry_run(cfg2, path2) == 0
    assert capsys.readouterr().out == before.replace(path, path2) and "engine" not in before
    assert cli.pool_shard_limit(cfg2) == cli.pool_shard_limit(cfg) is None
    assert type(cli.pool_ops(cfg2)) is cli.NcSshOps


def test_a_session_host_spec_on_a_sampler_pool_is_still_refused(tmp_path):
    cfg, _ = _cfg(tmp_path, spec_doc=_engine_spec())
    with pytest.raises(pool_run.ConfigError, match="would start the sampler spec, and with it the session host"):
        pool_run.check_sampler_spec(cfg)


# ------------------------------------------------------------------ refusals
@pytest.mark.parametrize("spec_over, cfg_over, match", [
    ({"engines": {"static": [{"id": "e0", "vllm": "http://127.0.0.1:31000", "agent": "http://127.0.0.1:32000"}],
                  "agent_secret": {"env": "K"}}}, {}, "engines.static lists engines no pool supplies"),
    (None, {"target": 3, "accounts": [1, 4, 5]}, None),  # 4 ports: fine
    ({"engines": {"pool": {"vllm_ports": "31000-31001", "agent_ports": "32000-32001"},
                  "agent_secret": {"env": "K"}}}, {"target": 3, "accounts": [1, 4, 5]}, "has no port"),
    (None, {"provider": {"kind": "daytona"}}, "National Compute SSH \\+ docker route only"),
    (None, {"sampler_route": "process"}, "National Compute SSH \\+ docker route only"),
    (None, {"engine_tunnel": {"key": {"path": "/k"}, "listen": "x"}}, "unknown keys"),
    (None, {"engine_agent": {"secret": {"path": "/s"}, "settings": {"engine_id": "x"}}}, "may not set"),
    (None, {"engine_agent": {"port": 18200}}, "needs engine_agent.secret"),
    (None, {"engine_tunnel": {}}, "needs engine_tunnel.key"),
])
def test_an_engine_pool_it_cannot_run_is_refused(tmp_path, spec_over, cfg_over, match):
    doc = _spec(_section(**(spec_over or {"engines": copy.deepcopy(ENGINES)})))
    cfg, _ = _engine_cfg(tmp_path, spec_doc=doc, **cfg_over)
    if match is None:
        assert pool_run.check_sampler_spec(cfg)["session_host"]["engines"]["pool"]
        return
    with pytest.raises((pool_run.ConfigError, ValueError), match=match):
        pc = cli.pool_config(cfg, allowed=None)
        pool_run.check_sampler_spec(cfg, pc)


def test_a_spec_without_session_host_or_with_a_public_vllm_is_refused(tmp_path):
    cfg, _ = _engine_cfg(tmp_path, spec_doc=_spec())
    with pytest.raises(pool_run.ConfigError, match="must declare session_host"):
        pool_run.check_sampler_spec(cfg)
    doc = _engine_spec()
    doc["engine"]["server"]["host"] = "0.0.0.0"
    cfg, _ = _engine_cfg(tmp_path, spec_doc=doc)
    with pytest.raises(pool_run.ConfigError, match="engine.server.host must be 127.0.0.1"):
        pool_run.check_sampler_spec(cfg)


def test_the_role_and_its_sections_are_checked_by_the_pool_config(tmp_path):
    cfg, _ = _cfg(tmp_path, role="trainer")
    with pytest.raises(ValueError, match="role must be one of"):
        cli.pool_config(cfg, allowed=None)
    cfg, _ = _cfg(tmp_path, engine_tunnel={"key": {"path": "/k"}})
    with pytest.raises(ValueError, match="belong to an engine pool"):
        cli.pool_config(cfg, allowed=None)


def test_the_engine_port_ranges_bound_the_shards_the_pool_orders(tmp_path):
    cfg, _ = _engine_cfg(tmp_path)
    assert cli.pool_shard_limit(cfg) == 4
    cfg, _ = _engine_cfg(tmp_path, spec_doc=_engine_spec() | {"shard_offset": 1}, shard_limit=9)
    assert cli.pool_shard_limit(cfg) == 3


# ------------------------------------------------------------------ the node
def test_the_agent_spec_carries_no_shard_continuity_and_registers_the_host_ends(tmp_path):
    spec = _engine_spec() | {"sampler_id": "nc-2", "continues_shard": "nc-0", "handoff_wait_s": 60.0,
                             "predecessor_retired": True}
    host = sh.parse_session_host(spec)
    agent = engine_role.agent_config(_keys(tmp_path))
    shard = engine_role.engine_shard(spec, host, "nc-2", agent)
    node = engine_role.agent_spec(spec, shard, agent)
    assert "session_host" not in node and "setup" not in node["agentic"]
    assert not {"continues_shard", "handoff_wait_s", "predecessor_retired"} & set(node)
    assert node["event_tape"] == "/work/engine/events-nc-2.jsonl"
    assert node["engine_agent"] == {"watchdog_interval_s": 0, "engine_id": "nc-2", "port": 18200,
                                    "secret": {"path": "/work/engine/nc-2.secret"},
                                    "register": {"vllm": "http://127.0.0.1:31002", "agent": "http://127.0.0.1:32002",
                                                 "heartbeat_s": 30.0}}
    from yeto.rl.engine.engine_agent_entry import check_agent_spec

    assert check_agent_spec(node).engine_id == "nc-2"


class FakeNode:
    """The ssh runner of one engine node: answers the setup's commands, records them."""

    def __init__(self):
        self.calls: list[tuple[list[str], str | None]] = []
        self.files: dict[str, str] = {}
        self.events = ""

    def __call__(self, argv, **kw):
        from types import SimpleNamespace

        argv = list(argv)
        self.calls.append((argv, kw.get("input")))
        command = argv[-1] if argv and argv[0] == "ssh" else ""
        out = ""
        if "cat > " in command and kw.get("input") is not None:
            self.files[re.search(r"cat > (\S+)\.tmp", command).group(1).strip("'")] = kw["input"]
        elif "docker run -d --name yeto-engine-tunnel" in command:
            self.events = json.dumps({"event": "rl_agentic_tunnel", "state": "up"}) + "\n"
        elif command.startswith("sudo cat ") and "tunnel.jsonl" in command:
            out = self.events
        elif "wc -l" in command:
            out = "0\n"
        return SimpleNamespace(returncode=0, stdout=out, stderr="")


def test_an_engine_node_starts_its_tunnel_then_its_agent_and_no_secret_rides_an_argv(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from yeto.launch.nc import ssh_sampler
    from yeto.launch.pool.island_pool import Member

    cfg, _ = _engine_cfg(tmp_path)
    node = FakeNode()
    monkeypatch.setattr(ssh_sampler, "upload_code", lambda alias, run: "/mnt/nvme/yeto/abc")
    lease = SimpleNamespace(ticket="t9", user="ubuntu", ip="192.0.2.50", gpus=8)
    member = Member(1, "t9", "nc-1", replaces_shard="nc-0", predecessor_lost=True)
    name = engine_role.start_engine_node(cfg, lease, member, ["nc-0", "nc-1"], run=node, sleep=lambda s: None)
    assert name == "yeto-engine-nc-1"
    commands = [argv[-1] for argv, _ in node.calls if argv[0] == "ssh"]
    tunnel = next(c for c in commands if "docker run -d --name yeto-engine-tunnel" in c)
    run_tunnel = shlex.split(tunnel.split("; ", 1)[1])
    ssh_argv = run_tunnel[run_tunnel.index("--") + 1:]
    assert ssh_argv == ["ssh", "-N", "-F", "/tunnel/config", "-R", "127.0.0.1:31001:127.0.0.1:30000",
                        "-R", "127.0.0.1:32001:127.0.0.1:18200", "yeto-session-host"]
    assert "yeto.launch.agentic_node_agent" in run_tunnel and "--restart" in run_tunnel
    agent = next(c for c in commands if "docker run -d --name yeto-engine-nc-1" in c)
    assert commands.index(tunnel) < commands.index(agent) and "engine_agent_entry" in agent
    spec = json.loads(node.files["/mnt/nvme/work/engine/nc-1.json"])
    assert "continues_shard" not in spec and spec["engine_agent"]["register"]["vllm"] == "http://127.0.0.1:31001"
    assert node.files["/mnt/nvme/work/engine/nc-1.secret"] == "the-agent-secret-value\n"
    assert "User sbx" in node.files["/mnt/nvme/engine-tunnel/config"]
    every_argv = " ".join(" ".join(argv) for argv, _ in node.calls)
    assert "the-agent-secret-value" not in every_argv and "fake-tunnel-key-material" not in every_argv  # stdin only
    # a second start with nothing changed keeps the running tunnel
    node.calls.clear()
    node.events = ""

    def running(argv, **kw):
        if argv[0] == "ssh" and "docker inspect" in argv[-1] and engine_role.TUNNEL_CONTAINER in argv[-1]:
            return SimpleNamespace(returncode=0, stdout="true nc-1\n", stderr="")
        if argv[0] == "ssh" and "sha256sum" in argv[-1]:
            path = shlex.split(argv[-1])[2]
            import hashlib

            text = node.files.get(path, "")
            mode = "644" if path.endswith((".json", "known_hosts")) else "600"
            return SimpleNamespace(returncode=0, stdout=f"{hashlib.sha256(text.encode()).hexdigest()}\n{mode}\n",
                                   stderr="")
        return node(argv, **kw)

    engine_role.start_engine_node(cfg, lease, member, ["nc-0", "nc-1"], run=running, sleep=lambda s: None)
    assert not [argv for argv, _ in node.calls if argv[0] == "ssh" and "yeto-engine-tunnel" in argv[-1]
                and "docker run" in argv[-1]]


def test_pool_ops_of_an_engine_pool_hide_the_fence(tmp_path):
    cfg, _ = _engine_cfg(tmp_path)
    ops = cli.pool_ops(cfg)
    assert isinstance(ops, engine_role.EngineRoleOps)
    assert getattr(ops, "fence", None) is None and getattr(ops, "clear_stale_handoff", None) is None
    assert callable(ops.probe) and callable(ops.drain) and ops.start_in_background
    cfg, _ = _engine_cfg(tmp_path, provider={"kind": "modal"})
    with pytest.raises(engine_role.EngineRoleError, match="National Compute"):
        cli.pool_ops(cfg)
