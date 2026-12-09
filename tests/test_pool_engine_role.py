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
from pathlib import Path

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
    return {"engine_tunnel": {"key": {"path": str(key)}, "user": "yeto-tunnel"},
            "engine_agent": {"secret": {"path": str(secret)}, "settings": {"watchdog_interval_s": 0}}}


def _engine_spec(**engines):
    return _spec(_section(engines={**copy.deepcopy(ENGINES), **engines}), sampler_id="host-a")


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


def test_the_lease_end_without_the_role_hands_the_shard_on():
    """The control of the lease-end test above: the same scenario on a pool without the
    role starts the replacement as the shard's continuation (continues_shard: its
    sampler asks the predecessor to hand the shard over), so that test exercises a
    path the role turns off."""
    clock = Clock()
    cloud = Cloud(clock)
    pool = _pool(clock, cloud, accounts=(1, 4))
    m = _ready_member(pool, clock, cloud)
    _run(pool, clock, m.lease_until + 600)
    assert m.state == GONE and m.replaced_by is not None
    new = next(x for x in pool.members if x.ticket == m.replaced_by)
    assert new.state == READY and new.replaces_shard == m.shard
    assert cloud.tickets[new.ticket]["continues"] == m.shard


def test_the_lost_node_without_the_role_fences_and_continues_the_shard():
    """The control of the lost-node test above: the same scenario (a node that is gone
    without a word) on a pool without the role fences the shard and starts the
    replacement as its continuation."""
    clock = Clock()
    cloud = Cloud(clock)
    pool = _pool(clock, cloud, target=2, accounts=(1, 4, 5), data_slots=2)
    _run(pool, clock, 1800)
    victim = pool.members[0]
    cloud.tickets[victim.ticket]["reachable"] = False
    _run(pool, clock, clock.t + 3 * 1800)
    assert victim.state == GONE and "node_lost" in _names(pool)
    assert cloud.kinds("fence") and cloud.store.objects.data
    new = pool.members[-1]
    assert new.ticket != victim.ticket and cloud.tickets[new.ticket]["continues"] == victim.shard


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
    assert len(tunnels) == 4, out
    for k in range(2):
        vllm_line, agent_line = tunnels[2 * k], tunnels[2 * k + 1]
        assert f"engine-tunnel nc-{k} [vllm]:" in vllm_line
        assert "(vLLM data plane)" in vllm_line
        assert "to yeto-tunnel@192.0.2.11:22" in vllm_line and engine_role.VLLM_TUNNEL_CONTAINER in vllm_line
        vllm_argv = shlex.split(vllm_line.split(": ", 1)[1].rpartition("): ")[2])
        assert vllm_argv.count("-R") == 1, vllm_line
        assert vllm_argv[vllm_argv.index("-R") + 1] == f"127.0.0.1:{31000 + k}:127.0.0.1:30000"

        assert f"engine-tunnel nc-{k} [agent]:" in agent_line
        assert "(engine agent control plane)" in agent_line
        assert "to yeto-tunnel@192.0.2.11:22" in agent_line and engine_role.AGENT_TUNNEL_CONTAINER in agent_line
        agent_argv = shlex.split(agent_line.split(": ", 1)[1].rpartition("): ")[2])
        assert agent_argv.count("-R") == 1, agent_line
        assert agent_argv[agent_argv.index("-R") + 1] == f"127.0.0.1:{32000 + k}:127.0.0.1:18200"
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
    (None, {"target": 2, "accounts": [1, 4, 5]}, None),  # 4 ports, 2 x target slots: fine
    ({"engines": {"pool": {"vllm_ports": "31000-31001", "agent_ports": "32000-32001"},
                  "agent_secret": {"env": "K"}}}, {"target": 2, "accounts": [1, 4, 5]}, "4 port slots"),
    (None, {"provider": {"kind": "daytona"}}, "National Compute SSH \\+ docker route or the own SSH container route only"),
    (None, {"sampler_route": "process"}, "National Compute SSH \\+ docker route or the own SSH container route only"),
    (None, {"engine_tunnel": {"key": {"path": "/k"}, "listen": "x"}}, "unknown keys"),
    (None, {"engine_agent": {"secret": {"path": "/s"}, "settings": {"engine_id": "x"}}}, "may not set"),
    (None, {"engine_agent": {"port": 18200}}, "needs engine_agent.secret"),
    (None, {"engine_tunnel": {}}, "needs engine_tunnel.key"),
])
def test_an_engine_pool_it_cannot_run_is_refused(tmp_path, spec_over, cfg_over, match):
    doc = _spec(_section(**(spec_over or {"engines": copy.deepcopy(ENGINES)})), sampler_id="host-a")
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


def test_the_port_slots_must_fit_the_engine_port_ranges(tmp_path):
    """2 x target slots by default (a lease-end replacement overlaps its predecessor),
    after the spec's shard_offset; an explicit engine_tunnel.port_slots between target
    and the ranges; the explicit shard_limit of a config still applies."""
    cfg, _ = _engine_cfg(tmp_path, target=2, accounts=[1, 4, 5])
    assert engine_role.port_slots(cfg, 2) == 4 and cli.pool_shard_limit(cfg) is None
    pool_run.check_sampler_spec(cfg)
    cfg, _ = _engine_cfg(tmp_path, target=3, accounts=[1, 4, 5])
    with pytest.raises(pool_run.ConfigError, match="6 port slots"):
        pool_run.check_sampler_spec(cfg)
    keys = _keys(tmp_path)
    keys["engine_tunnel"]["port_slots"] = 4
    cfg, _ = _engine_cfg(tmp_path, target=3, accounts=[1, 4, 5], **keys)
    pool_run.check_sampler_spec(cfg)
    keys["engine_tunnel"]["port_slots"] = 2
    cfg, _ = _engine_cfg(tmp_path, target=3, accounts=[1, 4, 5], **keys)
    with pytest.raises(pool_run.ConfigError, match="at least target"):
        pool_run.check_sampler_spec(cfg)
    cfg, _ = _engine_cfg(tmp_path, spec_doc=_engine_spec() | {"shard_offset": 1}, target=2, accounts=[1, 4, 5])
    with pytest.raises(pool_run.ConfigError, match="shard_offset"):
        pool_run.check_sampler_spec(cfg)
    cfg, _ = _engine_cfg(tmp_path, shard_limit=9)
    assert cli.pool_shard_limit(cfg) == 9


# ------------------------------------------------------------------ the node
def test_the_agent_spec_carries_no_shard_continuity_and_registers_the_host_ends(tmp_path):
    spec = _engine_spec() | {"sampler_id": "nc-2", "continues_shard": "nc-0", "handoff_wait_s": 60.0,
                             "predecessor_retired": True}
    host = sh.parse_session_host(spec)
    agent = engine_role.agent_config(_keys(tmp_path))
    shard = engine_role.engine_shard(spec, host, "nc-2", agent, slot=2)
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
        self.events: dict[str, str] = {"vllm": "", "agent": ""}

    def __call__(self, argv, **kw):
        from types import SimpleNamespace

        argv = list(argv)
        self.calls.append((argv, kw.get("input")))
        command = argv[-1] if argv and argv[0] == "ssh" else ""
        out = ""
        if "cat > " in command and kw.get("input") is not None:
            self.files[re.search(r"cat > (\S+)\.tmp", command).group(1).strip("'")] = kw["input"]
        elif f"docker run -d --name {engine_role.VLLM_TUNNEL_CONTAINER}" in command:
            self.events["vllm"] += json.dumps({"event": "rl_agentic_tunnel", "state": "up"}) + "\n"
        elif f"docker run -d --name {engine_role.AGENT_TUNNEL_CONTAINER}" in command:
            self.events["agent"] += json.dumps({"event": "rl_agentic_tunnel", "state": "up"}) + "\n"
        elif command.startswith("sudo cat ") and "tunnel-vllm.jsonl" in command:
            out = self.events["vllm"]
        elif command.startswith("sudo cat ") and "tunnel-agent.jsonl" in command:
            out = self.events["agent"]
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
    name = engine_role.start_engine_node(cfg, lease, member, ["nc-0", "nc-1"], run=node, sleep=lambda s: None,
                                          slot=1)
    assert name == "yeto-engine-nc-1"
    commands = [argv[-1] for argv, _ in node.calls if argv[0] == "ssh"]
    legacy_rm = next(c for c in commands if f"docker rm -f {engine_role.TUNNEL_CONTAINER} " in c)
    vllm_tunnel = next(c for c in commands if f"docker run -d --name {engine_role.VLLM_TUNNEL_CONTAINER}" in c)
    agent_tunnel = next(c for c in commands if f"docker run -d --name {engine_role.AGENT_TUNNEL_CONTAINER}" in c)
    assert commands.index(legacy_rm) < commands.index(vllm_tunnel)
    assert commands.index(legacy_rm) < commands.index(agent_tunnel)

    run_vllm = shlex.split(vllm_tunnel.split("; ", 1)[1])
    vllm_ssh = run_vllm[run_vllm.index("--") + 1:]
    assert vllm_ssh == ["ssh", "-N", "-F", "/tunnel/config", "-R", "127.0.0.1:31001:127.0.0.1:30000",
                        "yeto-session-host"]
    assert engine_role.tunnel_role(run_vllm) == "vllm"
    assert engine_role.VLLM_TUNNEL_EVENTS in run_vllm
    assert "yeto.launch.agentic_node_agent" in run_vllm and "--restart" in run_vllm

    run_agent = shlex.split(agent_tunnel.split("; ", 1)[1])
    agent_ssh = run_agent[run_agent.index("--") + 1:]
    assert agent_ssh == ["ssh", "-N", "-F", "/tunnel/config", "-R", "127.0.0.1:32001:127.0.0.1:18200",
                         "yeto-session-host"]
    assert engine_role.tunnel_role(run_agent) == "agent"
    assert engine_role.AGENT_TUNNEL_EVENTS in run_agent
    assert "yeto.launch.agentic_node_agent" in run_agent and "--restart" in run_agent

    agent = next(c for c in commands if "docker run -d --name yeto-engine-nc-1" in c)
    assert commands.index(vllm_tunnel) < commands.index(agent)
    assert commands.index(agent_tunnel) < commands.index(agent) and "engine_agent_entry" in agent
    spec = json.loads(node.files["/mnt/nvme/work/engine/nc-1.json"])
    assert "continues_shard" not in spec and spec["engine_agent"]["register"]["vllm"] == "http://127.0.0.1:31001"
    assert node.files["/mnt/nvme/work/engine/nc-1.secret"] == "the-agent-secret-value\n"
    assert "User yeto-tunnel" in node.files["/mnt/nvme/engine-tunnel/config"]
    every_argv = " ".join(" ".join(argv) for argv, _ in node.calls)
    assert "the-agent-secret-value" not in every_argv and "fake-tunnel-key-material" not in every_argv  # stdin only
    # a second start with nothing changed keeps both running tunnels (digest + role labels match, both forwards up)
    node.calls.clear()
    vllm_digest = engine_role.tunnel_digest(run_vllm)
    agent_digest = engine_role.tunnel_digest(run_agent)

    def running(argv, **kw):
        if argv[0] == "ssh" and "docker inspect" in argv[-1]:
            if engine_role.VLLM_TUNNEL_CONTAINER in argv[-1]:
                return SimpleNamespace(returncode=0, stdout=f"true nc-1 vllm {vllm_digest}\n", stderr="")
            if engine_role.AGENT_TUNNEL_CONTAINER in argv[-1]:
                return SimpleNamespace(returncode=0, stdout=f"true nc-1 agent {agent_digest}\n", stderr="")
        if argv[0] == "ssh" and "sha256sum" in argv[-1]:
            path = shlex.split(argv[-1])[2]
            import hashlib

            text = node.files.get(path, "")
            mode = "644" if path.endswith((".json", "known_hosts")) else "600"
            return SimpleNamespace(returncode=0, stdout=f"{hashlib.sha256(text.encode()).hexdigest()}\n{mode}\n",
                                   stderr="")
        return node(argv, **kw)

    engine_role.start_engine_node(cfg, lease, member, ["nc-0", "nc-1"], run=running, sleep=lambda s: None,
                                  slot=1)
    assert not [argv for argv, _ in node.calls if argv[0] == "ssh" and "yeto-engine-tunnel" in argv[-1]
                and "docker run" in argv[-1]]


def test_pool_ops_of_an_engine_pool_hide_the_fence(tmp_path):
    cfg, _ = _engine_cfg(tmp_path)
    ops = cli.pool_ops(cfg)
    assert isinstance(ops, engine_role.EngineRoleOps)
    assert getattr(ops, "fence", None) is None and getattr(ops, "clear_stale_handoff", None) is None
    assert callable(ops.probe) and callable(ops.drain) and ops.start_in_background
    assert ops.slots.count == 2 and ops.slots.cooldown_s == engine_role.DEFAULT_SLOT_COOLDOWN_S  # 2 x target
    watch = ops.__dict__["_run_end"]
    assert ops.__dict__["_ops"].engine_slots is ops.slots and isinstance(watch, engine_role.RunEndWatch)
    assert watch.background and watch.host_sampler == "host-a" and watch.emit is not None
    cfg, _ = _engine_cfg(tmp_path, provider={"kind": "modal"})
    with pytest.raises(engine_role.EngineRoleError, match="National Compute"):
        cli.pool_ops(cfg)


# ------------------------------------------------------------------ review regressions
class SlotCloud(Cloud):
    """The cloud, plus the port slot each start got and the slots the other live
    members held at that moment (a slot two live engines share is a port clash)."""

    def __init__(self, clock, ops_ref):
        super().__init__(clock)
        self.ops_ref, self.slot_log = ops_ref, []

    def start(self, m, shards):
        slots = self.ops_ref[0].slots
        mine = slots.slot_of(m.shard)
        others = {slots.slot_of(s) for s in shards if s != m.shard}
        self.slot_log.append((m.shard, mine, others))
        super().start(m, shards)


def test_an_engine_pool_runs_a_day_of_lease_replacements_without_running_out_of_ports(tmp_path):
    """Regression (review of #1065): shard numbers only grow, so ports taken by shard
    number ran out after a few NC leases (target 2 on four port pairs: nothing live
    after 13 h, every order refused). Ports now come from slots no live member holds."""
    from yeto.launch.pool.island_pool import IslandPool, PoolConfig

    cfg, _ = _engine_cfg(tmp_path, target=2, accounts=[1, 4, 5, 6])
    assert cli.pool_shard_limit(cfg) is None  # the ports no longer cap the orders of an engine pool
    clock = Clock()
    ref: list = []
    cloud = SlotCloud(clock, ref)
    ops = engine_role.EngineRoleOps(cloud, slots=engine_role.EngineSlots(4))
    ref.append(ops)
    pc = PoolConfig(target=2, accounts=[1, 4, 5, 6], shard_base="nc", shard_limit=cli.pool_shard_limit(cfg),
                    elastic=el.ElasticConfig())
    events = el.EventLog(log=lambda m: None, clock=clock, run="run-a")
    pool = IslandPool(pc, ops, clock=clock, log=lambda m: None, events=events)
    live_at = []
    while clock.t < 26 * H:
        pool.tick()
        clock.t += 60.0
        if clock.t > 2 * H and int(clock.t) % 1800 == 0:
            live_at.append(sum(1 for m in pool.members if m.state == READY))
    assert "order_refused" not in _names(pool) and "pool_shard_budget_exhausted" not in _names(pool)
    assert len(cloud.kinds("start")) >= 12  # six lease ends per slot of the target, and more
    assert min(live_at) >= 1 and sum(1 for m in pool.members if m.state == READY) == 2, live_at
    for shard, mine, others in cloud.slot_log:
        assert mine is not None and 0 <= mine < 4 and mine not in others, (shard, mine, others)
    assert len({m.shard for m in pool.members}) > 4  # far more shard numbers than port pairs


def test_port_slots_are_taken_from_the_free_ones_kept_per_shard_and_survive_a_restart():
    slots = engine_role.EngineSlots(3)
    assert slots.assign("nc-0", ["nc-0"]) == 0
    assert slots.assign("nc-1", ["nc-0", "nc-1"]) == 1
    assert slots.assign("nc-0", ["nc-0", "nc-1"]) == 0  # a restart keeps its slot
    assert slots.assign("nc-2", ["nc-0", "nc-1", "nc-2"]) == 2
    with pytest.raises(engine_role.EngineRoleError, match="no free port slot"):
        slots.assign("nc-3", ["nc-0", "nc-1", "nc-2", "nc-3"])
    assert slots.assign("nc-3", ["nc-1", "nc-2", "nc-3"]) == 0  # nc-0 is gone: its slot is free again
    again = engine_role.EngineSlots(3)  # the pool process restarted: the map comes from the pool's state
    assert again.load(slots.doc()) == []
    assert again.slot_of("nc-3") == 0 and again.slot_of("nc-1") == 1 and again.slot_of("nc-0") is None


def test_the_dry_run_names_the_port_slots_and_how_the_pool_ends(tmp_path, capsys):
    cfg, path = _engine_cfg(tmp_path, target=2, accounts=[1, 4])
    assert pool_run.dry_run(cfg, path) == 0
    out = capsys.readouterr().out
    assert "4 port slots" in out and "a lease-end replacement takes a free slot" in out
    ends = next(line for line in out.splitlines() if line.startswith("engine pool ends:"))
    assert "FINISHED" in ends and "trainer end records alone end nothing" in ends
    cfg, path = _engine_cfg(tmp_path, spec_doc=_engine_spec() | {"until_trainers_end": 3}, target=2, accounts=[1, 4])
    assert pool_run.dry_run(cfg, path) == 0
    ends = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("engine pool ends:"))
    assert "FINISHED" in ends and "when 3 trainer(s) wrote their end record" in ends


def test_a_tunnel_user_is_required_and_may_not_be_the_sandbox_hosts_docker_user(tmp_path, capsys):
    keys = _keys(tmp_path)
    keys["engine_tunnel"].pop("user")
    cfg, _ = _engine_cfg(tmp_path, **keys)
    with pytest.raises(pool_run.ConfigError, match="engine_tunnel.user is required"):
        pool_run.check_sampler_spec(cfg)
    keys["engine_tunnel"]["user"] = "sbx"  # the docker host's user (ssh://sbx@...): root of the sandbox host
    cfg, path = _engine_cfg(tmp_path, **keys)
    assert pool_run.dry_run(cfg, path) != 0
    out = capsys.readouterr().out
    assert "problem:" in out and "a dedicated tunnel user" in out


def test_the_dry_run_prints_the_restricted_authorized_keys_line(tmp_path, capsys):
    cfg, path = _engine_cfg(tmp_path, target=1, accounts=[1, 4])
    assert pool_run.dry_run(cfg, path) == 0
    out = capsys.readouterr().out
    assert ('restrict,port-forwarding,permitlisten="127.0.0.1:31000",permitlisten="127.0.0.1:31001",'
            'permitlisten="127.0.0.1:32000",permitlisten="127.0.0.1:32001",command="/bin/false"') in out


def test_the_engine_tunnel_probes_no_remote_shell():
    t = engine_role.EngineTunnel(user="yeto-tunnel", host="192.0.2.11", port=22, key=None, known_hosts=None,
                                 settle_s=5, retry_s=2, max_backoff_s=60, ready_timeout_s=90)
    shard = engine_role.EngineShard("nc-0", 0, 31000, 32000, 30000, 18200)
    for kind in ("vllm", "agent"):
        argv = engine_role.tunnel_run_argv(t, shard, kind=kind, nvme="/mnt/nvme", yeto_dir="/y", image="img",
                                           python="python3")
        assert argv[argv.index("--remote-port-probe") + 1] == "off"
    from yeto.launch import agentic_node_agent as node_agent

    calls = []
    held = node_agent.forward_port_holders(["ssh", "-N", "-R", "127.0.0.1:31000:127.0.0.1:30000", "h"],
                                           run=lambda *a, **k: calls.append(a), remote=False)
    assert held == [] and calls == []


def test_data_path_is_hidden_from_an_engine_pool():
    class Ops:
        def data_path(self):
            return "store"

    assert getattr(engine_role.EngineRoleOps(Ops()), "data_path", None) is None
    assert "data_path" in engine_role.HIDDEN_OPS


def test_run_up_refuses_an_engine_pool(tmp_path):
    from yeto.launch.rollout.pools import resolve

    cfg, path = _engine_cfg(tmp_path)
    with pytest.raises(ValueError, match="use the pool CLI for engine pools until run up supports them"):
        resolve({"run": "run-a", "pool": {"config": path}}, tmp_path / "state")
    with pytest.raises(ValueError, match="use the pool CLI for engine pools until run up supports them"):
        resolve({"run": "run-a", "samplers": [{"name": "eng", "config": path}]}, tmp_path / "state")


class EndStore:
    def __init__(self):
        from tests.test_nc_elastic import Objects

        self.objects = Objects()

    def put(self, key, doc):
        self.objects.write(key, json.dumps(doc).encode())


@pytest.mark.parametrize("record, why", [
    (("sample-buffer/members/host-a/i1.json", {"sampler": "host-a", "incarnation": "i1", "joined_at": 1.0,
                                               "resume": {}, "left_at": 2.0, "leave_reason": "FINISHED"}),
     "session host host-a finished"),
    (("sample-buffer/trainers-ended/0.json", {"trainer": "0", "ended_at": 2.0}), "1 trainer(s) ended"),
])
def test_an_engine_pool_stops_when_the_run_ended(record, why):
    clock = Clock()
    cloud = Cloud(clock)
    store = EndStore()
    watch = engine_role.RunEndWatch(lambda: store, host_sampler="host-a", trainers=1, poll_s=300, clock=clock,
                                    started_at=1.0)
    pool = _pool(clock, cloud, target=2, accounts=(1, 4, 5))
    pool.ops = engine_role.EngineRoleOps(cloud, run_end=watch)
    _run(pool, clock, 2 * H)
    assert not pool.stopped and len([m for m in pool.members if m.state == READY]) == 2
    store.put(*record)
    _run(pool, clock, 3 * H)
    assert pool.stopped and why in pool.stopped and all(m.state == GONE for m in pool.members)
    assert len(cloud.kinds("drain")) == 2  # nothing stays billed
    # a session host that left any other way (stopped, preempted: it comes back) ends nothing
    store2 = EndStore()
    store2.put("sample-buffer/members/host-a/i2.json", {"sampler": "host-a", "incarnation": "i2", "joined_at": 1.0,
                                                         "resume": {}, "left_at": 2.0, "leave_reason": "STOPPED"})
    assert engine_role.RunEndWatch(lambda: store2, host_sampler="host-a", trainers=2, poll_s=0, clock=clock,
                                   started_at=1.0)() is None


def test_the_run_end_watch_reads_the_store_at_most_every_poll_s_and_survives_a_failed_read():
    clock = Clock()
    reads = []

    def store():
        reads.append(clock.t)
        if len(reads) == 1:
            raise OSError("store down")
        return EndStore()

    watch = engine_role.RunEndWatch(store, host_sampler="host-a", trainers=1, poll_s=60, clock=clock)
    assert watch() is None and watch() is None and len(reads) == 1
    clock.t += 61
    assert watch() is None and len(reads) == 2


def test_start_engine_node_refuses_a_protected_run_prefix(tmp_path):
    from types import SimpleNamespace

    from yeto.launch.pool.island_pool import Member

    cfg, _ = _engine_cfg(tmp_path, protected_prefixes=["run-a"])
    node = FakeNode()
    with pytest.raises(ValueError, match="protected"):
        engine_role.start_engine_node(cfg, SimpleNamespace(ticket="t9", user="ubuntu", ip="192.0.2.50", gpus=8),
                                      Member(1, "t9", "nc-1"), ["nc-1"], run=node, sleep=lambda s: None, slot=0)
    assert node.calls == []


def test_dry_run_report_turns_an_unreadable_file_into_a_problem(tmp_path):
    cfg, _ = _engine_cfg(tmp_path)
    pc = cli.pool_config(cfg, allowed=None)
    Path(cfg["spec"]).unlink()
    lines, problems, _notes = engine_role.dry_run_report(cfg, pc)
    assert problems and "engine pool:" in problems[0]


def test_nc_engine_ops_probe_reads_the_agent_container_and_maps_a_stop_to_a_restart(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from yeto.launch.pool.island_pool import Member

    cfg, _ = _engine_cfg(tmp_path)
    ops = cli.pool_ops(cfg)
    inner = ops.__dict__["_ops"]
    seen = []

    def run(argv, **kw):
        seen.append(argv)
        return SimpleNamespace(returncode=0, stdout="YETO_NC_PROBE status=exited exit=0 joined=1\n", stderr="")

    monkeypatch.setattr(inner, "_run", run)
    probe = ops.probe(Member(1, "t9", "nc-1"))
    script = seen[-1][-1]
    assert "yeto-engine-nc-1" in script and "events-nc-1" in script and engine_role.JOIN_EVENT in script
    assert probe.sampler == "exited" and probe.exit_code == engine_role.STOPPED_EXIT

    def slow(argv, **kw):
        import subprocess as sp

        raise sp.TimeoutExpired(argv, 1)

    monkeypatch.setattr(inner, "_run", slow)
    assert ops.probe(Member(1, "t9", "nc-1")).node == el.PROBE_UNREACHABLE


def test_nc_engine_ops_drain_stops_the_agent_and_the_tunnel_before_the_release(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from yeto.launch.nc import cli as nc_cli
    from yeto.launch.pool.island_pool import Member

    cfg, _ = _engine_cfg(tmp_path)
    ops = cli.pool_ops(cfg)
    inner = ops.__dict__["_ops"]
    order = []
    monkeypatch.setattr(inner, "_run", lambda argv, **kw: order.append(("ssh", argv[-1])) or SimpleNamespace(
        returncode=0, stdout="stopped\n", stderr=""))
    monkeypatch.setattr(nc_cli.NcSshOps, "drain", lambda self, m: order.append(("release", m.ticket)))
    ops.drain(Member(1, "t9", "nc-1"))
    assert [kind for kind, _ in order] == ["ssh", "release"]
    command = order[0][1]
    assert "docker stop -t 30 yeto-engine-nc-1" in command
    assert engine_role.VLLM_TUNNEL_CONTAINER in command
    assert engine_role.AGENT_TUNNEL_CONTAINER in command
    assert engine_role.TUNNEL_CONTAINER in command


def test_stop_engine_node_is_best_effort_and_skips_a_member_without_a_shard():
    from yeto.launch.pool.island_pool import Member

    calls = []

    def timeout(argv, **kw):
        import subprocess as sp

        calls.append(argv)
        raise sp.TimeoutExpired(argv, 120)

    engine_role.stop_engine_node({}, Member(1, "t9", "nc-1"), run=timeout)  # no raise
    assert len(calls) == 1 and "yeto-engine-nc-1" in calls[0][-1]
    engine_role.stop_engine_node({}, Member(1, "t9", ""), run=timeout)
    assert len(calls) == 1


def test_a_run_end_read_that_raises_is_an_event_and_the_pool_goes_on():
    clock = Clock()
    cloud = Cloud(clock)

    def broken():
        raise RuntimeError("store down")

    pool = _pool(clock, cloud, target=1, accounts=(1, 4))
    pool.ops = engine_role.EngineRoleOps(cloud, run_end=broken)
    _run(pool, clock, 1800)
    assert not pool.stopped and "run_end_unread" in _names(pool)
    assert [m for m in pool.members if m.state == READY]


def test_without_until_trainers_end_only_the_session_hosts_finished_ends_the_run():
    """A fleet's first trainer to end must not stop the engines of the others: trainer
    end records count only when the spec sets until_trainers_end."""
    clock = Clock()
    store = EndStore()
    for t in range(3):
        store.put(f"sample-buffer/trainers-ended/{t}.json", {"trainer": str(t), "ended_at": 2.0})
    assert engine_role.run_end_trainers({}) is None and engine_role.run_end_trainers({"until_trainers_end": 4}) == 4
    kw = {"host_sampler": "host-a", "poll_s": 0, "clock": clock, "started_at": 1.0}
    watch = engine_role.RunEndWatch(lambda: store, trainers=engine_role.run_end_trainers({}), **kw)
    assert watch() is None
    assert engine_role.RunEndWatch(lambda: store, trainers=4, **kw)() is None
    assert "3 trainer(s) ended" in engine_role.RunEndWatch(lambda: store, trainers=3, **kw)()
    store.put("sample-buffer/members/host-a/i1.json", {"sampler": "host-a", "incarnation": "i1", "joined_at": 1.0,
                                                       "resume": {}, "left_at": 2.0, "leave_reason": "FINISHED"})
    assert "session host host-a finished" in watch()


# ------------------------------------------------------------------ second review (59314fe0d)
def _member_record(sampler, inc, *, reason="FINISHED", left_at=100.0, **detail):
    return (f"sample-buffer/members/{sampler}/{inc}.json",
            {"sampler": sampler, "incarnation": inc, "joined_at": 1.0, "resume": {}, "left_at": left_at,
             "leave_reason": reason, "detail": detail})


@pytest.mark.parametrize("record", [
    _member_record("nc-7", "i1"),  # another sampler of a store the fleet shares
    _member_record("host-a", "i2", not_run="shard_handed_off", successor="host-b"),  # did not run
    _member_record("host-a", "i3", not_run="shard_ended"),
    _member_record("host-a", "i4", left_at=10.0),  # an earlier run under the same prefix
])
def test_only_the_session_hosts_own_finish_after_the_pool_started_ends_the_run(record):
    clock = Clock()
    store = EndStore()
    store.put(*record)
    watch = engine_role.RunEndWatch(lambda: store, host_sampler="host-a", poll_s=0, clock=clock, started_at=50.0)
    assert watch() is None
    store.put(*_member_record("host-a", "i9", left_at=60.0))
    assert "session host host-a finished" in watch()


def test_a_handed_off_session_host_ends_nothing():
    from yeto.rl.engine.sampler_resume import request_handoff

    store = EndStore()
    store.put(*_member_record("host-a", "i1", left_at=60.0))
    request_handoff(store, "host-a", "host-b", clock=lambda: 55.0)  # asked while i1 ran (joined 1, left 60)
    watch = engine_role.RunEndWatch(lambda: store, host_sampler="host-a", poll_s=0, clock=Clock(), started_at=50.0)
    assert watch() is None


def test_a_stale_handoff_request_does_not_hide_the_hosts_finish():
    """A handoff request older than the incarnation's join (left over: the host took it
    over at its join) did not stop it: its FINISHED ends the run."""
    from yeto.rl.engine.sampler_resume import request_handoff

    store = EndStore()
    request_handoff(store, "host-a", "host-b", clock=lambda: 0.5)
    store.put(*_member_record("host-a", "i1", left_at=60.0))  # joined_at 1.0
    watch = engine_role.RunEndWatch(lambda: store, host_sampler="host-a", poll_s=0, clock=Clock(), started_at=50.0)
    assert "session host host-a finished" in watch()


def test_a_stale_request_that_came_while_the_host_waited_for_engines_is_named_by_its_leave():
    """The host's member record is made before it waits (no limit) for its first engine;
    a request that came during that wait and that it took over as stale at its join is
    named in its leave detail (``stale_handoff``) and hides nothing. The same request
    unnamed (one that stopped it) still ends nothing."""
    from yeto.rl.engine.engine_sampler_entry import STALE_HANDOFF_DETAIL
    from yeto.rl.engine.sampler_resume import handoff_identity, read_handoff, request_handoff

    store = EndStore()
    request_handoff(store, "host-a", "host-b", clock=lambda: 20.0)  # joined_at 1.0: during the wait
    identity = list(handoff_identity(read_handoff(store, "host-a")))
    key, doc = _member_record("host-a", "i1", left_at=60.0)
    store.put(key, doc)
    watch = engine_role.RunEndWatch(lambda: store, host_sampler="host-a", poll_s=0, clock=Clock(), started_at=10.0)
    assert watch() is None
    doc["detail"] = {STALE_HANDOFF_DETAIL: identity}
    store.put(key, doc)
    assert "session host host-a finished" in watch()
    request_handoff(store, "host-a", "host-c", clock=lambda: 30.0)  # another request, asked while it ran
    later = engine_role.RunEndWatch(lambda: store, host_sampler="host-a", poll_s=0, clock=Clock(), started_at=10.0)
    assert later() is None


def test_a_pool_restored_without_ops_keeps_its_ops_state_and_a_sampler_pool_state_is_unchanged(tmp_path):
    """``yeto run up`` restarting a stopped pool restores its state with no ops and saves
    it again: the ``ops_state`` (port slots, run start) stays as it was; a pool state
    without one is byte for byte the same; a read-only view's ops (every attribute
    raises) restore too."""
    from yeto.launch.pool.island_pool import IslandPool

    clock = Clock()
    cloud = Cloud(clock)
    pool = _pool(clock, cloud, target=2, accounts=(1, 4, 5))
    watch = engine_role.RunEndWatch(lambda: None, host_sampler="host-a", started_at=100.0)
    pool.ops = engine_role.EngineRoleOps(cloud, slots=engine_role.EngineSlots(4), run_end=watch)
    _run(pool, clock, 1800)
    state = tmp_path / "pool-nc.json"
    pool.save(state)
    saved = json.loads(state.read_text())["ops_state"]
    again = IslandPool.restore(state, pool.config, None)  # type: ignore[arg-type]
    again.save(state)
    assert json.loads(state.read_text())["ops_state"] == saved and saved["run_started_at"] == 100.0

    class ReadOnly:
        def __getattr__(self, name):
            raise RuntimeError(f"read-only pool view: {name} is not available")

    IslandPool.restore(state, pool.config, ReadOnly()).save(state)
    assert json.loads(state.read_text())["ops_state"] == saved
    plain = _pool(clock, Cloud(clock), target=2, accounts=(1, 4, 5))
    _run(plain, clock, 1800)
    plain_state = tmp_path / "plain.json"
    plain.save(plain_state)
    before = plain_state.read_bytes()
    IslandPool.restore(plain_state, plain.config, None).save(plain_state)  # type: ignore[arg-type]
    assert plain_state.read_bytes() == before and b"ops_state" not in before


@pytest.mark.parametrize("record", [
    _member_record("host-a", "i1", left_at=150.0),
    ("sample-buffer/trainers-ended/0.json", {"trainer": "0", "ended_at": 150.0}),
])
def test_a_finish_before_a_pool_process_restart_still_ends_the_run(tmp_path, record):
    """The pool started at 100, the host finished at 150, the pool process restarted at
    200: the new process's watch takes the first start from the pool's state."""
    from yeto.launch.pool.island_pool import IslandPool

    clock = Clock()
    cloud = Cloud(clock)
    store = EndStore()
    first = engine_role.RunEndWatch(lambda: store, host_sampler="host-a", trainers=1, poll_s=0, clock=clock,
                                    wall=lambda: 100.0)
    pool = _pool(clock, cloud, target=1, accounts=(1, 4, 5))
    pool.ops = engine_role.EngineRoleOps(cloud, slots=engine_role.EngineSlots(2), run_end=first)
    _run(pool, clock, 1800)
    state = tmp_path / "pool-nc.json"
    pool.save(state)
    assert json.loads(state.read_text())["ops_state"]["run_started_at"] == 100.0
    store.put(*record)
    again = engine_role.RunEndWatch(lambda: store, host_sampler="host-a", trainers=1, poll_s=0, clock=clock,
                                    wall=lambda: 200.0)
    assert again() is None  # this process alone would take the record for an earlier run's
    again.ended, again._next = None, None
    IslandPool.restore(state, pool.config, engine_role.EngineRoleOps(cloud, slots=engine_role.EngineSlots(2),
                                                                     run_end=again))
    assert again.started_at == 100.0 and again() is not None


def test_the_run_start_rides_in_ops_state_without_slots_and_a_bad_value_is_ignored():
    watch = engine_role.RunEndWatch(lambda: None, host_sampler="h", started_at=5.0)
    ops = engine_role.EngineRoleOps(object(), run_end=watch)
    assert ops.ops_state() == {"run_started_at": 5.0}
    later = engine_role.RunEndWatch(lambda: None, host_sampler="h", started_at=9.0)
    again = engine_role.EngineRoleOps(object(), run_end=later)
    again.restore_ops_state({"run_started_at": "soon"})
    assert later.started_at == 9.0
    again.restore_ops_state(ops.ops_state())
    assert later.started_at == 5.0
    assert engine_role.EngineRoleOps(object()).ops_state() is None


def test_pool_ops_of_an_engine_pool_whose_spec_is_gone_still_build_to_release_nodes(tmp_path):
    """pool-stop builds the ops of a dead pool from its config: a spec moved or broken
    since the start leaves the run end off (an event) instead of failing the release."""
    from pathlib import Path

    cfg, _ = _engine_cfg(tmp_path)
    Path(cfg["spec"]).unlink()
    ops = cli.pool_ops(cfg)
    assert ops.run_ended() is None and callable(ops.drain)
    assert "engine_run_end_off" in cli.pool_events_path(cfg).read_text()
    Path(cfg["spec"]).write_text("{torn")
    assert cli.pool_ops(cfg).run_ended() is None


def test_a_torn_record_is_skipped_and_reported_once():
    store = EndStore()
    store.objects.write("sample-buffer/members/host-a/aaa.json", b"{torn")
    store.put(*_member_record("host-a", "zzz", left_at=60.0))
    events = []
    watch = engine_role.RunEndWatch(lambda: store, host_sampler="host-a", poll_s=0, clock=Clock(), started_at=50.0,
                                    emit=lambda event, **kw: events.append((event, kw)))
    assert "finished" in watch()
    assert [e for e, _ in events] == ["engine_run_end_record_unread"]


def test_the_run_end_read_runs_off_the_pools_tick():
    import threading as th

    gate = th.Event()
    store = EndStore()
    store.put(*_member_record("host-a", "i1", left_at=60.0))

    def slow():
        gate.wait(5)
        return store

    watch = engine_role.RunEndWatch(slow, host_sampler="host-a", poll_s=0, clock=Clock(), started_at=50.0,
                                    background=True)
    assert watch() is None  # the tick goes on while the store answers
    gate.set()
    for _ in range(200):
        if watch():
            break
        th.Event().wait(0.01)
    assert "finished" in watch()


def test_nc_engine_ops_reports_an_unread_run_end_in_the_pools_event_file(tmp_path):
    cfg, _ = _engine_cfg(tmp_path)
    ops = cli.pool_ops(cfg)
    watch = ops.__dict__["_run_end"]
    watch.store = lambda: (_ for _ in ()).throw(OSError("store down"))
    watch.background = False
    assert ops.run_ended() is None
    text = cli.pool_events_path(cfg).read_text()
    assert "engine_run_end_unread" in text and "store down" in text


def test_the_dry_run_refuses_a_session_host_spec_without_its_own_sampler_id(tmp_path, capsys):
    doc = _engine_spec()
    doc["sampler_id"] = "<nc-node-id>"
    cfg, path = _engine_cfg(tmp_path, spec_doc=doc)
    assert pool_run.dry_run(cfg, path) != 0
    assert "must name its own sampler_id" in capsys.readouterr().out


class TunnelNode(FakeNode):
    """FakeNode whose dual tunnel containers run with given labels and whose event
    files hold given tunnel states per role (``vllm`` / ``agent``)."""

    def __init__(self, inspect, states):
        super().__init__()
        if isinstance(inspect, str):
            self.inspect = {"vllm": inspect, "agent": inspect}
        else:
            self.inspect = {"vllm": inspect.get("vllm", ""), "agent": inspect.get("agent", "")}
        if isinstance(states, dict):
            self.events = {
                role: "".join(json.dumps({"event": "rl_agentic_tunnel", "state": st}) + "\n"
                              for st in states.get(role, ()))
                for role in ("vllm", "agent")
            }
        else:
            rendered = "".join(json.dumps({"event": "rl_agentic_tunnel", "state": st}) + "\n" for st in states)
            self.events = {"vllm": rendered, "agent": rendered}

    def __call__(self, argv, **kw):
        from types import SimpleNamespace

        if argv[0] == "ssh" and "docker inspect" in argv[-1]:
            if engine_role.VLLM_TUNNEL_CONTAINER in argv[-1]:
                self.calls.append((list(argv), None))
                return SimpleNamespace(returncode=0, stdout=self.inspect["vllm"], stderr="")
            if engine_role.AGENT_TUNNEL_CONTAINER in argv[-1]:
                self.calls.append((list(argv), None))
                return SimpleNamespace(returncode=0, stdout=self.inspect["agent"], stderr="")
        return super().__call__(argv, **kw)


def _start(tmp_path, monkeypatch, node, *, slot=1, clock=None):
    from types import SimpleNamespace

    from yeto.launch.nc import ssh_sampler
    from yeto.launch.pool.island_pool import Member

    cfg, _ = _engine_cfg(tmp_path)
    monkeypatch.setattr(ssh_sampler, "upload_code", lambda alias, run: "/mnt/nvme/yeto/abc")
    lease = SimpleNamespace(ticket="t9", user="ubuntu", ip="192.0.2.50", gpus=8)
    kw = {} if clock is None else {"clock": clock}
    return engine_role.start_engine_node(cfg, lease, Member(1, "t9", "nc-1"), ["nc-1"], run=node,
                                         sleep=lambda s: None, slot=slot, **kw)


def _tunnel_runs(node):
    return [argv[-1] for argv, _ in node.calls if argv[0] == "ssh" and "docker run -d --name yeto-engine-tunnel-"
            in argv[-1]]


def test_a_running_tunnel_with_other_forwards_is_replaced(tmp_path, monkeypatch):
    """Regression: the tunnels of slot 0 kept running when the member restarted on slot 1
    (its agent registered the slot-1 ports while the forwards stayed on slot 0)."""
    first = TunnelNode("", ["up"])
    _start(tmp_path, monkeypatch, first, slot=0)
    first_runs = _tunnel_runs(first)
    assert len(first_runs) == 2
    old_vllm = engine_role.tunnel_digest(shlex.split(first_runs[0].split("; ", 1)[1]))
    old_agent = engine_role.tunnel_digest(shlex.split(first_runs[1].split("; ", 1)[1]))
    node = TunnelNode({"vllm": f"true nc-1 vllm {old_vllm}\n", "agent": f"true nc-1 agent {old_agent}\n"}, ["up"])
    node.files = dict(first.files)  # nothing else changed on the node

    def same_files(argv, **kw):
        from types import SimpleNamespace
        import hashlib

        if argv[0] == "ssh" and "sha256sum" in argv[-1]:
            path = shlex.split(argv[-1])[2]
            text = node.files.get(path, "")
            mode = "644" if path.endswith((".json", "known_hosts")) else "600"
            return SimpleNamespace(returncode=0, stdout=f"{hashlib.sha256(text.encode()).hexdigest()}\n{mode}\n",
                                   stderr="")
        return node(argv, **kw)

    from types import SimpleNamespace

    from yeto.launch.nc import ssh_sampler
    from yeto.launch.pool.island_pool import Member

    cfg, _ = _engine_cfg(tmp_path)
    monkeypatch.setattr(ssh_sampler, "upload_code", lambda alias, run: "/mnt/nvme/yeto/abc")
    engine_role.start_engine_node(cfg, SimpleNamespace(ticket="t9", user="ubuntu", ip="192.0.2.50", gpus=8),
                                  Member(1, "t9", "nc-1"), ["nc-1"], run=same_files, sleep=lambda s: None, slot=1)
    runs = _tunnel_runs(node)
    assert len(runs) == 2
    assert "127.0.0.1:31001:127.0.0.1:30000" in runs[0]
    assert "127.0.0.1:32001:127.0.0.1:18200" in runs[1]


def test_a_kept_tunnel_must_have_its_forward_up(tmp_path, monkeypatch):
    from yeto.launch.nc import engine_role as er

    shard = er.EngineShard("nc-1", 1, 31001, 32001, 30000, 18200)
    tunnel = er.EngineTunnel(user="yeto-tunnel", host="192.0.2.11", port=22, key=None, known_hosts=None, settle_s=5,
                             retry_s=2, max_backoff_s=60, ready_timeout_s=90)
    vllm_spec, agent_spec = er.tunnel_specs(tunnel, shard, nvme="/mnt/nvme", yeto_dir="/mnt/nvme/yeto/abc",
                                            image="img", python="python3")
    # both running with matching labels, but vllm's last event says its forward is down
    node = TunnelNode(
        {"vllm": f"true nc-1 vllm {vllm_spec.digest}\n", "agent": f"true nc-1 agent {agent_spec.digest}\n"},
        {"vllm": ["up", "down", "port_busy", "down"], "agent": ["up"]},
    )
    t = [0.0]

    def clock():
        t[0] += 10.0
        return t[0]

    class Node:
        nvme, yeto_dir = "/mnt/nvme", "/mnt/nvme/yeto/abc"

        def put(self, text, path, mode="600"):
            return False

        def sh(self, command, timeout=None):
            return node(["ssh", "-T", "alias", command])

    class Ref:
        def read(self, env):
            return "k"

    tunnel = dataclasses_replace(tunnel, key=Ref())
    with pytest.raises(RuntimeError, match="did not come up"):
        er._start_tunnel(Node(), tunnel, shard, image="img", python="python3", clock=clock, sleep=lambda s: None)
    assert not _tunnel_runs(node)  # kept (same digests), but not taken for ready
    node.events["vllm"] += json.dumps({"event": "rl_agentic_tunnel", "state": "up"}) + "\n"
    er._start_tunnel(Node(), tunnel, shard, image="img", python="python3", clock=clock, sleep=lambda s: None)


def test_dual_tunnel_argv_single_forward_and_independent_digests():
    from yeto.launch.nc import engine_role as er

    t = er.EngineTunnel(user="yeto-tunnel", host="192.0.2.11", port=22, key=None, known_hosts=None, settle_s=5,
                        retry_s=2, max_backoff_s=60, ready_timeout_s=90)
    base = er.EngineShard("nc-0", 0, 31000, 32000, 30000, 18200)
    vllm_ssh = er.vllm_tunnel_ssh_argv(base)
    agent_ssh = er.agent_tunnel_ssh_argv(base)
    assert vllm_ssh.count("-R") == 1 and agent_ssh.count("-R") == 1
    assert vllm_ssh == ["ssh", "-N", "-F", "/tunnel/config", "-R", "127.0.0.1:31000:127.0.0.1:30000",
                        er.TUNNEL_ALIAS]
    assert agent_ssh == ["ssh", "-N", "-F", "/tunnel/config", "-R", "127.0.0.1:32000:127.0.0.1:18200",
                         er.TUNNEL_ALIAS]
    assert er.tunnel_ssh_argv(base, "vllm") == vllm_ssh
    assert er.tunnel_ssh_argv(base, "agent") == agent_ssh
    with pytest.raises(ValueError, match="unknown engine tunnel kind"):
        er.tunnel_ssh_argv(base, "other")  # type: ignore[arg-type]

    kw = {"nvme": "/mnt/nvme", "yeto_dir": "/y", "image": "img", "python": "python3"}
    v0, a0 = er.tunnel_specs(t, base, **kw)
    assert v0.container == er.VLLM_TUNNEL_CONTAINER == "yeto-engine-tunnel-vllm"
    assert a0.container == er.AGENT_TUNNEL_CONTAINER == "yeto-engine-tunnel-agent"
    assert v0.events == er.VLLM_TUNNEL_EVENTS == "/events/tunnel-vllm.jsonl"
    assert a0.events == er.AGENT_TUNNEL_EVENTS == "/events/tunnel-agent.jsonl"
    assert er.tunnel_role(v0.run_argv) == "vllm" and er.tunnel_role(a0.run_argv) == "agent"
    assert v0.digest != a0.digest

    # changing only vLLM port changes only the vLLM digest
    vllm_changed = er.EngineShard("nc-0", 0, 31005, 32000, 30001, 18200)
    v1, a1 = er.tunnel_specs(t, vllm_changed, **kw)
    assert v1.digest != v0.digest and a1.digest == a0.digest

    # changing only agent port changes only the agent digest
    agent_changed = er.EngineShard("nc-0", 0, 31000, 32005, 30000, 18201)
    v2, a2 = er.tunnel_specs(t, agent_changed, **kw)
    assert v2.digest == v0.digest and a2.digest != a0.digest


def test_single_tunnel_change_rebuilds_only_that_container():
    from yeto.launch.nc import engine_role as er

    class Ref:
        def read(self, env):
            return "k"

    t = er.EngineTunnel(user="yeto-tunnel", host="192.0.2.11", port=22, key=Ref(), known_hosts=None, settle_s=5,
                        retry_s=2, max_backoff_s=60, ready_timeout_s=90)
    shard = er.EngineShard("nc-1", 1, 31001, 32001, 30000, 18200)
    v_spec, a_spec = er.tunnel_specs(t, shard, nvme="/mnt/nvme", yeto_dir="/mnt/nvme/yeto/abc", image="img",
                                     python="python3")

    def run_with_inspect(inspect_map):
        fake = TunnelNode(inspect_map, {"vllm": ["up"], "agent": ["up"]})

        class Node:
            nvme, yeto_dir = "/mnt/nvme", "/mnt/nvme/yeto/abc"

            def put(self, text, path, mode="600"):
                return False

            def sh(self, command, timeout=None):
                return fake(["ssh", "-T", "alias", command])

        er._start_tunnel(Node(), t, shard, image="img", python="python3", clock=lambda: 0.0, sleep=lambda s: None)
        return _tunnel_runs(fake)

    # only vllm digest drifted -> rebuilds only yeto-engine-tunnel-vllm
    runs_vllm = run_with_inspect({"vllm": "true nc-1 vllm stale00000000000\n",
                                  "agent": f"true nc-1 agent {a_spec.digest}\n"})
    assert len(runs_vllm) == 1
    assert f"--name {er.VLLM_TUNNEL_CONTAINER}" in runs_vllm[0]
    assert er.AGENT_TUNNEL_CONTAINER not in runs_vllm[0]

    # only agent digest drifted -> rebuilds only yeto-engine-tunnel-agent
    runs_agent = run_with_inspect({"vllm": f"true nc-1 vllm {v_spec.digest}\n",
                                   "agent": "true nc-1 agent stale00000000000\n"})
    assert len(runs_agent) == 1
    assert f"--name {er.AGENT_TUNNEL_CONTAINER}" in runs_agent[0]
    assert er.VLLM_TUNNEL_CONTAINER not in runs_agent[0]


def test_only_data_plane_failure_names_vllm_and_never_blames_control_plane():
    from yeto.launch.nc import engine_role as er

    class Ref:
        def read(self, env):
            return "k"

    t = er.EngineTunnel(user="yeto-tunnel", host="192.0.2.11", port=22, key=Ref(), known_hosts=None, settle_s=5,
                        retry_s=2, max_backoff_s=60, ready_timeout_s=30)
    shard = er.EngineShard("nc-1", 1, 31001, 32001, 30000, 18200)

    class VllmDownNode(FakeNode):
        def __init__(self, vllm_states):
            super().__init__()
            self._vllm_states = vllm_states

        def __call__(self, argv, **kw):
            from types import SimpleNamespace

            argv = list(argv)
            self.calls.append((argv, kw.get("input")))
            command = argv[-1] if argv and argv[0] == "ssh" else ""
            out = ""
            if f"docker run -d --name {er.VLLM_TUNNEL_CONTAINER}" in command:
                self.events["vllm"] += "".join(
                    json.dumps({"event": "rl_agentic_tunnel", "state": st, "stderr": "bind failed"}) + "\n"
                    for st in self._vllm_states
                )
            elif f"docker run -d --name {er.AGENT_TUNNEL_CONTAINER}" in command:
                self.events["agent"] += json.dumps({"event": "rl_agentic_tunnel", "state": "up"}) + "\n"
            elif command.startswith("sudo cat ") and "tunnel-vllm.jsonl" in command:
                out = self.events["vllm"]
            elif command.startswith("sudo cat ") and "tunnel-agent.jsonl" in command:
                out = self.events["agent"]
            return SimpleNamespace(returncode=0, stdout=out, stderr="")

    def wrap(fake):
        class Node:
            nvme, yeto_dir = "/mnt/nvme", "/mnt/nvme/yeto/abc"

            def put(self, text, path, mode="600"):
                return False

            def sh(self, command, timeout=None):
                return fake(["ssh", "-T", "alias", command])

        return Node()

    # Case 1: vLLM hits 3 down/port_busy events while agent is up
    fake_downs = VllmDownNode(["down", "port_busy", "down"])
    with pytest.raises(RuntimeError) as exc1:
        er._start_tunnel(wrap(fake_downs), t, shard, image="img", python="python3",
                         clock=lambda: 0.0, sleep=lambda s: None)
    msg1 = str(exc1.value)
    assert "vllm" in msg1 and er.VLLM_TUNNEL_CONTAINER in msg1 and "127.0.0.1:31001" in msg1
    assert er.AGENT_TUNNEL_CONTAINER not in msg1 and "32001" not in msg1

    # Case 2: vLLM never emits up before shared ready_timeout_s while agent came up cleanly
    fake_timeout = VllmDownNode([])
    now = [0.0]

    def clock():
        now[0] += 20.0
        return now[0]

    with pytest.raises(RuntimeError) as exc2:
        er._start_tunnel(wrap(fake_timeout), t, shard, image="img", python="python3",
                         clock=clock, sleep=lambda s: None)
    msg2 = str(exc2.value)
    assert "vllm" in msg2 and er.VLLM_TUNNEL_CONTAINER in msg2 and "127.0.0.1:31001" in msg2
    assert er.AGENT_TUNNEL_CONTAINER not in msg2 and "32001" not in msg2


def test_legacy_single_container_is_removed_on_start_and_stop():
    from yeto.launch.nc import engine_role as er
    from yeto.launch.pool.island_pool import Member

    class Ref:
        def read(self, env):
            return "k"

    t = er.EngineTunnel(user="yeto-tunnel", host="192.0.2.11", port=22, key=Ref(), known_hosts=None, settle_s=5,
                        retry_s=2, max_backoff_s=60, ready_timeout_s=90)
    shard = er.EngineShard("nc-1", 1, 31001, 32001, 30000, 18200)
    fake = FakeNode()

    class Node:
        nvme, yeto_dir = "/mnt/nvme", "/mnt/nvme/yeto/abc"

        def put(self, text, path, mode="600"):
            return False

        def sh(self, command, timeout=None):
            return fake(["ssh", "-T", "alias", command])

    er._start_tunnel(Node(), t, shard, image="img", python="python3", clock=lambda: 0.0, sleep=lambda s: None)
    cmds = [argv[-1] for argv, _ in fake.calls if argv[0] == "ssh"]
    rm_legacy_idx = next(i for i, c in enumerate(cmds) if f"docker rm -f {er.TUNNEL_CONTAINER} " in c)
    run_vllm_idx = next(i for i, c in enumerate(cmds) if f"docker run -d --name {er.VLLM_TUNNEL_CONTAINER}" in c)
    run_agent_idx = next(i for i, c in enumerate(cmds) if f"docker run -d --name {er.AGENT_TUNNEL_CONTAINER}" in c)
    assert rm_legacy_idx < run_vllm_idx and rm_legacy_idx < run_agent_idx

    stop_cmds = []
    er.stop_engine_node({}, Member(1, "t9", "nc-1"),
                        run=lambda argv, **kw: stop_cmds.append(argv[-1]))
    assert len(stop_cmds) == 1
    expected_rm = (f"docker rm -f yeto-engine-nc-1 {er.VLLM_TUNNEL_CONTAINER} "
                   f"{er.AGENT_TUNNEL_CONTAINER} {er.TUNNEL_CONTAINER}")
    assert expected_rm in stop_cmds[0]


def test_non_engine_sampler_pool_tunnel_path_is_untouched(tmp_path, capsys):
    from yeto.launch import agentic_setup

    assert agentic_setup.TUNNEL_CONTAINER == "yeto-agentic-tunnel"
    cfg, path = _cfg(tmp_path)
    assert pool_run.dry_run(cfg, path) == 0
    out = capsys.readouterr().out
    assert engine_role.VLLM_TUNNEL_CONTAINER not in out
    assert engine_role.AGENT_TUNNEL_CONTAINER not in out
    assert "engine-tunnel" not in out
    assert type(cli.pool_ops(cfg)) is cli.NcSshOps


def dataclasses_replace(obj, **kw):
    import dataclasses

    return dataclasses.replace(obj, **kw)


def test_a_freed_slot_cools_down_and_the_one_freed_longest_ago_goes_first():
    wall = [1000.0]
    slots = engine_role.EngineSlots(4, cooldown_s=600, wall=lambda: wall[0])
    for i in range(4):
        slots.assign(f"nc-{i}", [f"nc-{j}" for j in range(i + 1)])
    slots.release("nc-2")  # slot 2 freed at 1000
    wall[0] = 1300.0
    slots.release("nc-0")  # slot 0 freed at 1300
    live = ["nc-1", "nc-3", "nc-4"]
    with pytest.raises(engine_role.SlotUnavailable) as raised:
        slots.assign("nc-4", live)  # both still cooling
    assert raised.value.wait_s == pytest.approx(300.0)
    wall[0] = 2000.0
    assert slots.assign("nc-4", live) == 2  # freed longest ago, not the lowest index
    assert slots.assign("nc-5", live + ["nc-5"]) == 0


def test_a_start_waits_for_a_slot_instead_of_failing():
    wall = [0.0]
    slots = engine_role.EngineSlots(2, cooldown_s=60, wall=lambda: wall[0])
    started = []

    class Inner:
        def start(self, m, shards):
            started.append(m.shard)

    from types import SimpleNamespace

    slots.assign("nc-0", ["nc-0"])
    slots.assign("nc-1", ["nc-0", "nc-1"])
    slots.release("nc-0")
    t = [0.0]

    def sleep(seconds):
        t[0] += seconds
        wall[0] += seconds

    ops = engine_role.EngineRoleOps(Inner(), slots=slots, slot_wait_s=300, sleep=sleep, clock=lambda: t[0])
    ops.start(SimpleNamespace(shard="nc-2", replaces_shard=None), ["nc-1", "nc-2"])
    assert started == ["nc-2"] and slots.slot_of("nc-2") == 0 and t[0] >= 60
    quick = engine_role.EngineRoleOps(Inner(), slots=engine_role.EngineSlots(1), slot_wait_s=0)
    quick.slots.assign("nc-0", ["nc-0"])
    with pytest.raises(engine_role.SlotUnavailable):
        quick.start(SimpleNamespace(shard="nc-1"), ["nc-0", "nc-1"])


def test_the_slot_map_rides_in_the_pool_state_and_a_doubled_slot_is_repaired(tmp_path):
    from yeto.launch.pool.island_pool import IslandPool

    clock = Clock()
    cloud = Cloud(clock)
    pool = _pool(clock, cloud, target=2, accounts=(1, 4, 5))
    pool.ops = engine_role.EngineRoleOps(cloud, slots=engine_role.EngineSlots(4))
    _run(pool, clock, 1800)
    state = tmp_path / "pool-nc.json"
    pool.save(state)
    doc = json.loads(state.read_text())
    held = doc["ops_state"]["engine_slots"]["slots"]
    assert sorted(held.values()) == [0, 1] and set(held) == {m.shard for m in pool.members}
    events = []
    again = engine_role.EngineRoleOps(cloud, slots=engine_role.EngineSlots(
        4, emit=lambda event, **kw: events.append((event, kw))))
    restored = IslandPool.restore(state, pool.config, again)
    assert again.slots.held() == held and restored.members
    doc["ops_state"]["engine_slots"]["slots"] = {"nc-0": 1, "nc-1": 1}  # torn by hand: one slot twice
    state.write_text(json.dumps(doc))
    third = engine_role.EngineRoleOps(cloud, slots=engine_role.EngineSlots(
        4, emit=lambda event, **kw: events.append((event, kw))))
    IslandPool.restore(state, pool.config, third)
    assert third.slots.held() == {"nc-0": 1} and events and events[-1][0] == "engine_slot_state_repaired"
    plain = _pool(clock, Cloud(clock))  # a pool without the hook keeps its state file as it was
    plain.save(tmp_path / "plain.json")
    assert "ops_state" not in json.loads((tmp_path / "plain.json").read_text())


def test_port_slots_must_leave_one_for_a_replacement_and_a_scale_past_them_is_refused(tmp_path):
    keys = _keys(tmp_path)
    keys["engine_tunnel"]["port_slots"] = 2
    cfg, _ = _engine_cfg(tmp_path, target=2, accounts=[1, 4, 5], **keys)
    with pytest.raises(pool_run.ConfigError, match="at least target \\+ 1"):
        pool_run.check_sampler_spec(cfg)
    cfg, _ = _engine_cfg(tmp_path, target=1, accounts=[1, 4, 5, 6])  # 2 slots: at most 1 engine
    assert engine_role.scale_refusal(cfg, 1) is None
    assert "runs at most 1 engines" in engine_role.scale_refusal(cfg, 2)
    assert "runs at most 1 engines" in pool_run.scale_refusal(cfg, {}, 2, [])


def test_the_dry_run_explains_an_explicit_shard_limit_and_the_sshd_keepalive(tmp_path, capsys):
    cfg, path = _engine_cfg(tmp_path, shard_limit=50)
    assert pool_run.dry_run(cfg, path) == 0
    out = capsys.readouterr().out
    assert "shard_limit 50 caps the shard numbers this engine pool ever orders" in out
    assert "ClientAliveInterval 15 and ClientAliveCountMax 4" in out and "slot_cooldown_s" in out


def test_a_shard_base_too_long_for_an_engine_id_is_refused(tmp_path):
    cfg, _ = _engine_cfg(tmp_path, shard_base="e" * 60)
    with pytest.raises(pool_run.ConfigError, match="at most 63 characters"):
        pool_run.check_sampler_spec(cfg)


# ------------------------------------------------------------------ own SSH engine pool
def _ssh_inventory(tmp_path, nodes=None, *, lease_store=None):
    inv = tmp_path / "own-ssh-inv.yaml"
    rows = nodes if nodes is not None else [
        {"name": f"own-{i}", "host": f"ops@192.0.2.{40 + i}", "device_family": "cuda", "cpu_arch": "x86_64",
         "card": "B300", "cards_per_node": 8, "hbm_gib": 288, "host_memory_gib": 2048, "roles": ["sampler"]}
        for i in range(2)
    ]
    doc = {"nodes": rows}
    if lease_store is not None:
        doc["lease_store"] = lease_store
    inv.write_text(json.dumps(doc))
    return inv


def _ssh_engine_spec(**engines):
    doc = _engine_spec(**engines)
    doc["platform"] = "cuda"
    doc["engine"]["server"]["device_family"] = "cuda"
    doc["engine"]["server"]["card_model"] = "B300"
    opts = doc["engine"].setdefault("options", {})
    opts["platform"] = "cuda"
    opts.pop("k31_preset", None)
    return doc


def _ssh_engine_cfg(tmp_path, *, inv=None, spec_doc=None, provider_extra=None, **extra):
    inv = inv if inv is not None else _ssh_inventory(tmp_path)
    r2 = tmp_path / "r2.env"
    r2.write_text("R2_BUCKET=test-bucket\nAWS_ACCESS_KEY_ID=k\nAWS_SECRET_ACCESS_KEY=s\n")
    r2.chmod(0o600)
    spec_path = tmp_path / "ssh-engine-spec.json"
    doc = _ssh_engine_spec() if spec_doc is None else spec_doc
    spec_path.write_text(json.dumps(doc))
    provider = {
        "kind": "ssh",
        "inventory": str(inv),
        "workdir": "/srv/yeto/eng-run",
        "runtime": "container",
        "container": {"engine": "docker", "image": "vllm-b300:test", "sudo": False},
        **(provider_extra or {}),
    }
    cfg = {
        "role": "engine",
        "provider": provider,
        "target": 1,
        "slots": [0, 1],
        "shard_base": "ssheng",
        "run_prefix": "run-ssh-eng",
        "spec": str(spec_path),
        "r2_env_file": str(r2),
        **_keys(tmp_path),
        **extra,
    }
    path = tmp_path / "ssh-engine-pool.json"
    path.write_text(json.dumps(cfg))
    return cfg, str(path)


def test_ssh_engine_pool_dry_run_plans_isolated_tunnels_and_redacts_secrets(tmp_path, capsys):
    cfg, path = _ssh_engine_cfg(tmp_path, target=2)
    code = pool_run.dry_run(cfg, path)
    out = capsys.readouterr().out
    assert code == 0, out
    tunnels = [line for line in out.splitlines() if line.startswith("engine-tunnel ")]
    assert len(tunnels) == 4, out
    for k in range(2):
        vllm_line, agent_line = tunnels[2 * k], tunnels[2 * k + 1]
        assert f"engine-tunnel ssheng-{k} [vllm]:" in vllm_line
        assert engine_role.VLLM_TUNNEL_CONTAINER in vllm_line
        assert f"127.0.0.1:{31000 + k}:127.0.0.1:30000" in vllm_line
        assert f"engine-tunnel ssheng-{k} [agent]:" in agent_line
        assert engine_role.AGENT_TUNNEL_CONTAINER in agent_line
        assert f"127.0.0.1:{32000 + k}:127.0.0.1:18200" in agent_line
    assert "engine agent ssheng-1: yeto-engine-ssheng-1" in out
    assert "the-agent-secret-value" not in out and "fake-tunnel-key-material" not in out
    assert out.rstrip().endswith("pool --dry-run: ok, nothing ordered")


def test_ssh_engine_pool_refuses_venv_local_store_syncer_and_explicit_node_runtime(tmp_path):
    cfg, _ = _ssh_engine_cfg(tmp_path, provider_extra={"runtime": "venv", "container": None,
                                                       "venv": {"python": "/opt/venv/bin/python"}})
    with pytest.raises(engine_role.EngineRoleError, match="provider.runtime 'container'"):
        engine_role.check_route(cfg)

    cfg, _ = _ssh_engine_cfg(tmp_path, provider_extra={"store": "/srv/yeto/eng-run/store"})
    with pytest.raises(engine_role.EngineRoleError, match="node-local provider.store"):
        engine_role.check_route(cfg)

    cfg, _ = _ssh_engine_cfg(tmp_path, data_path="syncer", syncer={"address": "192.0.2.5:9000"})
    with pytest.raises(engine_role.EngineRoleError, match="requires data_path 'r2'"):
        engine_role.check_route(cfg)

    cfg, _ = _ssh_engine_cfg(tmp_path, node_runtime=True)
    with pytest.raises(engine_role.EngineRoleError, match="National Compute SSH \\+ docker route or the own SSH"):
        engine_role.check_route(cfg)

    cfg, _ = _ssh_engine_cfg(tmp_path, provider_extra={"node_runtime": True})
    with pytest.raises(engine_role.EngineRoleError, match="National Compute SSH \\+ docker route or the own SSH"):
        engine_role.check_route(cfg)


def test_pool_ops_dispatches_ssh_engine_ops_and_keeps_sampler_pool_unchanged(tmp_path, capsys):
    from yeto.launch import ssh_sampler_pool as sp

    cfg, _ = _ssh_engine_cfg(tmp_path)
    ops = cli.pool_ops(cfg)
    assert isinstance(ops, engine_role.EngineRoleOps)
    assert isinstance(ops.__dict__["_ops"], sp.SshEngineOps)
    assert ops.__dict__["_ops"].engine_slots is ops.slots
    assert ops.slots.count == 2
    for name in engine_role.HIDDEN_OPS:
        assert getattr(ops, name, None) is None
    assert isinstance(sp.pool_ops(cfg), engine_role.EngineRoleOps)

    # ordinary SSH sampler pool (default role or explicit role: sampler) stays SshSamplerPoolOps
    inv = _ssh_inventory(tmp_path)
    plain_doc = _ssh_engine_spec()
    plain_doc.pop("session_host", None)
    plain_doc["agentic"].pop("setup", None)
    spec_path = tmp_path / "plain-spec.json"
    spec_path.write_text(json.dumps(plain_doc))
    r2 = tmp_path / "r2.env"
    r2.write_text("R2_BUCKET=test-bucket\n")
    r2.chmod(0o600)
    base_sampler = {
        "provider": {"kind": "ssh", "inventory": str(inv), "workdir": "/srv/yeto/s-run", "runtime": "container",
                     "container": {"engine": "docker", "image": "vllm-b300:test", "sudo": False}},
        "target": 1, "slots": [0], "shard_base": "sshsamp", "run_prefix": "run-ssh-samp",
        "spec": str(spec_path), "r2_env_file": str(r2),
    }
    p1 = tmp_path / "s1.json"
    p1.write_text(json.dumps(base_sampler))
    assert type(cli.pool_ops(base_sampler)) is sp.SshSamplerPoolOps
    assert type(sp.pool_ops(base_sampler)) is sp.SshSamplerPoolOps
    assert pool_run.dry_run(base_sampler, str(p1)) == 0
    before = capsys.readouterr().out

    explicit_sampler = {**base_sampler, "role": "sampler"}
    p2 = tmp_path / "s2.json"
    p2.write_text(json.dumps(explicit_sampler))
    assert type(cli.pool_ops(explicit_sampler)) is sp.SshSamplerPoolOps
    assert pool_run.dry_run(explicit_sampler, str(p2)) == 0
    after = capsys.readouterr().out
    assert after == before.replace(str(p1), str(p2))
    assert "engine-tunnel" not in before and engine_role.VLLM_TUNNEL_CONTAINER not in before


def test_ssh_dual_tunnel_argv_supports_engine_sudo_security_opt_labels_and_workdir():
    t = engine_role.EngineTunnel(user="yeto-tunnel", host="192.0.2.11", port=22, key=None, known_hosts=None,
                                 settle_s=5, retry_s=2, max_backoff_s=60, ready_timeout_s=90)
    shard = engine_role.EngineShard("ssheng-0", 0, 31000, 32000, 30000, 18200)
    v_spec, a_spec = engine_role.tunnel_specs(
        t, shard, nvme="/srv/yeto/eng-run", yeto_dir="/srv/yeto/eng-run/yeto/abc", image="img:1",
        python="python3", engine="podman", sudo=True, sudo_noninteractive=True,
        security_opt=("seccomp=unconfined",), labels={"yeto.run": "run-ssh-eng"},
        tunnel_dir="/srv/yeto/eng-run/engine-tunnel", events_dir="/srv/yeto/eng-run/engine/events",
    )
    assert v_spec.run_argv[:3] == ["sudo", "-n", "podman"]
    assert a_spec.run_argv[:3] == ["sudo", "-n", "podman"]
    assert "--security-opt" in v_spec.run_argv and "seccomp=unconfined" in v_spec.run_argv
    assert "yeto.run=run-ssh-eng" in v_spec.run_argv and "yeto.run=run-ssh-eng" in a_spec.run_argv
    assert "/srv/yeto/eng-run/engine-tunnel:/tunnel" in v_spec.run_argv
    assert "/srv/yeto/eng-run/engine/events:/events" in a_spec.run_argv
    assert v_spec.host_events == "/srv/yeto/eng-run/engine/events/tunnel-vllm.jsonl"
    assert a_spec.host_events == "/srv/yeto/eng-run/engine/events/tunnel-agent.jsonl"
    assert v_spec.digest != a_spec.digest

    # non-sudo docker omits sudo prefix
    plain_vllm = engine_role.tunnel_run_argv(
        t, shard, kind="vllm", nvme="/srv/yeto/eng-run", yeto_dir="/y", image="img:1",
        python="python3", engine="docker", sudo=False,
    )
    assert plain_vllm[0] == "docker" and "sudo" not in plain_vllm


def test_ssh_engine_ops_start_probe_drain_and_slot_lifecycle(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from yeto.launch import ssh_sampler_pool as sp
    from yeto.launch.pool.island_pool import Member

    lease_dir = tmp_path / "leases"
    lease_dir.mkdir()
    inv = _ssh_inventory(tmp_path, lease_store=str(lease_dir))
    cfg, _ = _ssh_engine_cfg(tmp_path, inv=inv)

    class FakeSshEngineNode:
        def __init__(self):
            self.calls: list[tuple[list[str], str | None]] = []
            self.files: dict[str, str] = {}
            self.events = {"vllm": "", "agent": ""}

        def __call__(self, argv, **kw):
            argv = list(argv)
            self.calls.append((argv, kw.get("input")))
            cmd = argv[-1] if argv and argv[0] == "ssh" else ""
            out = ""
            if "YETO_SSH_CARDS_BEGIN" in cmd:
                cards = "\n".join(f"{i}, NVIDIA B300, 294912" for i in range(8))
                out = (f"YETO_SSH_ARCH x86_64\nYETO_SSH_FREE_GIB 500\n"
                       f"YETO_SSH_CARDS_BEGIN\n{cards}\nYETO_SSH_CARDS_END rc=0\n")
            elif "cat > " in cmd and kw.get("input") is not None:
                path = re.search(r"cat > (\S+)\.tmp", cmd).group(1).strip("'")
                self.files[path] = kw["input"]
            elif f"docker run -d --name {engine_role.VLLM_TUNNEL_CONTAINER}" in cmd:
                self.events["vllm"] += json.dumps({"event": "rl_agentic_tunnel", "state": "up"}) + "\n"
            elif f"docker run -d --name {engine_role.AGENT_TUNNEL_CONTAINER}" in cmd:
                self.events["agent"] += json.dumps({"event": "rl_agentic_tunnel", "state": "up"}) + "\n"
            elif cmd.startswith("cat ") and "tunnel-vllm.jsonl" in cmd:
                out = self.events["vllm"]
            elif cmd.startswith("cat ") and "tunnel-agent.jsonl" in cmd:
                out = self.events["agent"]
            elif "YETO_SSH_STARTED" in cmd:
                out = "YETO_SSH_STARTED container=yeto-engine-ssheng-0\n"
            elif "echo stopped" in cmd:
                out = "stopped\n"
            elif "YETO_NC_PROBE" in cmd:
                out = "YETO_NC_PROBE status=exited exit=0 joined=1\n"
            return SimpleNamespace(returncode=0, stdout=out, stderr="")

    fake = FakeSshEngineNode()
    wall = [1000.0]
    ops = sp.ssh_engine_ops(cfg, run=fake, state_dir=tmp_path, clock=lambda: wall[0],
                            monotonic=lambda: wall[0], sleep=lambda s: None)
    inner = ops.__dict__["_ops"]
    monkeypatch.setattr(inner, "upload_code", lambda node: "/srv/yeto/eng-run/yeto/deadbeef")

    ticket = ops.order(0)
    member = Member(0, ticket, "ssheng-0", replaces_shard="old-0", predecessor_lost=True)
    ops.start(member, ["ssheng-0"])

    # slot assigned and kept on the member
    assert ops.slots.slot_of("ssheng-0") == 0
    cmds = [argv[-1] for argv, _ in fake.calls if argv[0] == "ssh"]
    vllm_cmd = next(c for c in cmds if f"docker run -d --name {engine_role.VLLM_TUNNEL_CONTAINER}" in c)
    agent_tunnel_cmd = next(c for c in cmds if f"docker run -d --name {engine_role.AGENT_TUNNEL_CONTAINER}" in c)
    agent_cmd = next(c for c in cmds if "docker run -d --name yeto-engine-ssheng-0" in c)
    assert cmds.index(vllm_cmd) < cmds.index(agent_cmd)
    assert cmds.index(agent_tunnel_cmd) < cmds.index(agent_cmd)
    assert "yeto.run=ssheng" in vllm_cmd and "yeto.run=ssheng" in agent_tunnel_cmd and "yeto.run=ssheng" in agent_cmd
    assert "engine_agent_entry" in agent_cmd
    # secrets only via stdin, never in argv
    every_argv = " ".join(" ".join(argv) for argv, _ in fake.calls)
    assert "the-agent-secret-value" not in every_argv and "fake-tunnel-key-material" not in every_argv
    # rendered agent spec carries no shard continuity and uses <workdir>/engine
    node_spec = json.loads(fake.files["/srv/yeto/eng-run/engine/ssheng-0.json"])
    assert "continues_shard" not in node_spec
    assert node_spec["event_tape"] == "/srv/yeto/eng-run/engine/events-ssheng-0.jsonl"
    assert node_spec["engine_agent"]["secret"] == {"path": "/srv/yeto/eng-run/engine/ssheng-0.secret"}
    assert node_spec["engine_agent"]["register"]["vllm"] == "http://127.0.0.1:31000"
    assert node_spec["engine_agent"]["register"]["agent"] == "http://127.0.0.1:32000"

    # probe reads engine container and maps exit 0 -> STOPPED_EXIT
    probe = ops.probe(member)
    probe_cmd = fake.calls[-1][0][-1]
    assert "yeto-engine-ssheng-0" in probe_cmd and engine_role.JOIN_EVENT in probe_cmd
    assert probe.sampler == "exited" and probe.exit_code == engine_role.STOPPED_EXIT

    # drain stops engine + both tunnel containers deterministically, releases lease & port slot
    ops.drain(member)
    stop_cmds = [c for c in [argv[-1] for argv, _ in fake.calls if argv[0] == "ssh"] if "echo stopped" in c]
    last_stop = stop_cmds[-1]
    assert "docker stop -t 30 yeto-engine-ssheng-0" in last_stop
    assert (f"docker rm -f yeto-engine-ssheng-0 {engine_role.VLLM_TUNNEL_CONTAINER} "
            f"{engine_role.AGENT_TUNNEL_CONTAINER} {engine_role.TUNNEL_CONTAINER}") in last_stop
    assert "pkill" not in last_stop
    assert ops.slots.slot_of("ssheng-0") is None
    assert inner.provider.leases.holder("own-0") is None

