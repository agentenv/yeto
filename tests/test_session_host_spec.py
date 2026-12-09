"""The ``session_host`` spec section (yeto.rl.engine.session_host): its shape, the
refusals of a host on preemptible or pool-managed machines and of the engine and
sandbox settings a host cannot run, the start (engines.static runs, engines.pool is
refused until engines register with the pool), the host's engine adapters, and that a
spec without the section (every spec so far) is untouched.

Fakes only: no machine, no socket, no engine."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tests.test_nc_pool_run import SPEC, _cfg
from tests.test_nc_pool_run import _env  # noqa: F401 - autouse: the National Compute env of the dry runs
from yeto.launch.nc import pool_run
from yeto.rl.engine import engine_sampler_entry as entry
from yeto.rl.engine import session_host as sh
from yeto.sandbox.envs import HostConfig, parse_envs

ROOT = Path(__file__).resolve().parents[1]
K31_AGENTIC = json.loads((ROOT / "examples/k31/sampler-spec.nc-mi355x-vllm-agentic-262k.json").read_text())

STATIC = {"static": [{"id": "e0", "vllm": "http://127.0.0.1:31000", "agent": "http://127.0.0.1:32000"},
                     {"id": "e1", "vllm": "http://127.0.0.1:31001", "agent": "http://127.0.0.1:32001"}],
          "agent_secret": {"path": "/etc/yeto/agent.secret"}}
POOL = {"pool": {"vllm_ports": "31000-31015", "agent_ports": "32000-32015"}, "agent_secret": {"env": "AGENT_KEY"},
        "wait_limit_s": 1200, "health_failures": 5, "prefetch_quorum_s": 300}
ENVS = {"run": "r1", "hosts": [{"name": "sbx-a", "docker_host": "ssh://sbx@192.0.2.11", "max_sandboxes": 96},
                               {"name": "sbx-b", "docker_host": "ssh://sbx@192.0.2.12", "max_sandboxes": 96}]}


def _section(**over):
    doc = {"host": "setup", "docker_host": "unix:///var/run/docker.sock", "proxy_listen": "192.0.2.1:18080",
           "tokenizer": "/srv/tokenizers/kimi-k3.1-pro", "engines": copy.deepcopy(STATIC)}
    doc.update(over)
    return doc


def _spec(section=None, *, tunnel=False, envs=None, **over):
    """The K3.1 agentic customer spec, as a session host would carry it: no tunnel."""
    spec = copy.deepcopy(K31_AGENTIC)
    if not tunnel:
        spec["agentic"]["setup"].pop("tunnel")
    if envs is not None:
        spec["agentic"]["envs"] = copy.deepcopy(envs)
    if section is not None:
        spec["session_host"] = section
    spec.update(over)
    return spec


# -- legal topologies ---------------------------------------------------------------------

def test_a_static_topology_on_the_setup_host_passes():
    spec = _spec(_section())
    parsed = sh.check_session_host_static(spec)
    assert parsed is not None and parsed.host == "setup"
    assert [e.id for e in parsed.static] == ["e0", "e1"] and parsed.pool is None
    assert parsed.proxy_listen == "192.0.2.1:18080" and parsed.agent_secret == ("path", "/etc/yeto/agent.secret")
    assert (parsed.wait_limit_s, parsed.health_failures, parsed.prefetch_quorum_s) == (900.0, 3, 600.0)
    entry_host = sh.resolve_host(spec, parsed)
    assert entry_host == HostConfig(name="setup", docker_host="ssh://sbx@192.0.2.11") and not entry_host.preemptible
    assert entry.check_spec_static(spec) == entry.check_spec_static(_spec())  # the island config is unchanged


def test_a_pool_topology_on_a_named_host_passes():
    spec = _spec(_section(host="sbx-a", engines=copy.deepcopy(POOL)), envs=ENVS)
    parsed = entry.check_spec_static(spec) and sh.check_session_host_static(spec)
    assert parsed.static == () and parsed.pool == sh.EnginePorts((31000, 31015), (32000, 32015))
    assert parsed.pool.size == 16 and parsed.agent_secret == ("env", "AGENT_KEY")
    assert (parsed.wait_limit_s, parsed.health_failures, parsed.prefetch_quorum_s) == (1200.0, 5, 300.0)
    assert sh.resolve_host(spec, parsed).name == "sbx-a"


def test_setup_with_an_envs_entry_takes_that_entry_and_envs_docker_host_the_assigned_one():
    spec = _spec(_section(), envs=ENVS)
    assert sh.resolve_host(spec, sh.parse_session_host(spec)).name == "sbx-a"  # ssh://sbx@192.0.2.11
    spec["agentic"]["setup"]["sandbox"]["docker_host"] = "envs"
    spec["agentic"]["envs"]["assign"] = {spec["sampler_id"]: "sbx-b"}
    assert sh.resolve_host(spec, sh.parse_session_host(spec)).name == "sbx-b"


def test_the_sampler_copy_without_agentic_setup_leaves_setup_to_the_launcher():
    from yeto.launch.agentic_setup import strip

    spec = strip(_spec(_section()))
    assert sh.check_session_host_static(spec).host == "setup"
    assert sh.resolve_host(spec, sh.parse_session_host(spec)) is None


# -- refusals -----------------------------------------------------------------------------

def test_static_and_pool_together_are_refused():
    engines = {**copy.deepcopy(STATIC), "pool": POOL["pool"]}
    with pytest.raises(entry.SamplerSpecError, match="exactly one of static .* and pool .*got both"):
        entry.check_spec_static(_spec(_section(engines=engines)))
    with pytest.raises(sh.SessionHostError, match="got neither"):
        sh.parse_session_host(_spec(_section(engines={"agent_secret": {"env": "K"}})))


def test_a_preemptible_host_entry_is_refused():
    envs = copy.deepcopy(ENVS)
    envs["hosts"][0]["preemptible"] = True
    with pytest.raises(entry.SamplerSpecError) as info:
        entry.check_spec_static(_spec(_section(host="sbx-a"), envs=envs))
    text = str(info.value)
    assert "sandbox host 'sbx-a', marked preemptible: true" in text
    assert "put it on a host that is not preemptible" in text
    # "setup" on that host is the same entry
    with pytest.raises(sh.SessionHostError, match="marked preemptible: true"):
        sh.check_session_host_static(_spec(_section(), envs=envs))
    spec = _spec(_section(host="sbx-b"), envs=envs)
    spec["agentic"]["setup"]["sandbox"]["docker_host"] = "ssh://sbx@192.0.2.12"
    assert sh.check_session_host_static(spec).host == "sbx-b"  # the other host (the setup's) is fine


def test_a_pool_that_would_start_the_host_is_refused_naming_spot():
    spec = _spec(_section())
    with pytest.raises(sh.SessionHostError) as info:
        sh.check_session_host_static(spec, pool_config={"provider": {"kind": "daytona", "spot": True}})
    assert "provider daytona, spot" in str(info.value) and "the cloud reclaims" in str(info.value)
    with pytest.raises(sh.SessionHostError) as info:
        sh.check_session_host_static(spec, pool_config={"run": "r"})
    assert "provider nc)" in str(info.value) and "spot" not in str(info.value).split("would start")[0]
    assert sh.pool_preemption({"provider": {"kind": "sky", "candidates": {"spot_only": True}}}) == ("sky", True)
    assert sh.pool_preemption({"provider": {"kind": "modal"}}) == ("modal", True)
    assert sh.pool_preemption({"provider": {"kind": "ssh"}}) == ("ssh", False)


def test_pool_dry_run_refuses_a_session_host_spec(tmp_path):
    cfg, _path = _cfg(tmp_path, spec_doc=_spec(_section()))
    with pytest.raises(pool_run.ConfigError, match="member 0 .*session_host: this pool \\(provider nc\\) would start"):
        pool_run.check_sampler_spec(cfg)


def test_a_tunnel_is_refused():
    with pytest.raises(entry.SamplerSpecError, match="session_host and agentic.setup.tunnel exclude each other"):
        entry.check_spec_static(_spec(_section(), tunnel=True))


def test_an_unsupported_provider_is_refused():
    for bad in ("daytona", "modal", "docker"):
        spec = _spec(_section())
        spec["agentic"]["task_defaults"]["provider"] = bad
        with pytest.raises(entry.SamplerSpecError,
                           match=f"sandbox provider is {bad!r}.*Use provider remote-docker, agentenv or boat"):
            entry.check_spec_static(spec)


def test_in_place_reload_off_is_refused():
    spec = _spec(_section())
    spec["engine"]["server"]["in_place_reload"] = False
    with pytest.raises(entry.SamplerSpecError, match="needs engine.server.in_place_reload true.*got False"):
        entry.check_spec_static(spec)
    del spec["engine"]["server"]["in_place_reload"]
    with pytest.raises(entry.SamplerSpecError, match="got None"):
        entry.check_spec_static(spec)


def test_an_adapter_other_than_vllm_server_is_refused():
    spec = _spec(_section())
    spec["engine"]["adapter"] = "sglang-server"
    with pytest.raises(entry.SamplerSpecError, match="needs engine.adapter 'vllm-server'.*got 'sglang-server'"):
        entry.check_spec_static(spec)


@pytest.mark.parametrize("host, envs, match", [
    ("sbx-z", ENVS, r"'sbx-z' is no entry of agentic.envs.hosts \(sbx-a, sbx-b\)"),
    ("sbx-a", None, "the spec has no agentic.envs.hosts"),
    ("sbx-b", ENVS, "is not the sandbox host of agentic.setup.sandbox.docker_host"),
])
def test_a_host_entry_that_does_not_resolve_is_refused(host, envs, match):
    with pytest.raises(sh.SessionHostError, match=match):
        sh.check_session_host_static(_spec(_section(host=host), envs=envs))


def test_setup_outside_a_declared_envs_is_refused():
    envs = {"run": "r1", "hosts": [ENVS["hosts"][1]]}
    with pytest.raises(sh.SessionHostError, match='"setup": agentic.setup.sandbox.docker_host .* is no entry'):
        sh.check_session_host_static(_spec(_section(), envs=envs))


@pytest.mark.parametrize("over, match", [
    ({"docker_host": "ssh://sbx@192.0.2.11"}, "must be the host's own docker socket"),
    ({"proxy_listen": None}, "proxy_listen is required"),
    ({"tokenizer": "tok"}, "tokenizer must be an absolute directory"),
    ({"extra": 1}, r"unknown keys \['extra'\]"),
    ({"host": ""}, "session_host.host is required"),
    ({"engines": {**STATIC, "agent_secret": None}}, "agent_secret is required"),
    ({"engines": {**STATIC, "wait_limit_s": 0}}, "wait_limit_s must be a positive number"),
    ({"engines": {**STATIC, "health_failures": 1.5}}, "health_failures must be a positive integer"),
    ({"engines": {**STATIC, "static": [STATIC["static"][0], STATIC["static"][0]]}}, "duplicate engine ids"),
    ({"engines": {**STATIC, "static": [{"id": "e0", "vllm": "127.0.0.1:1", "agent": "http://127.0.0.1:2"}]}},
     "vllm must be an http"),
    ({"engines": {"pool": {"vllm_ports": "31000-31015", "agent_ports": "32000-32007"}, "agent_secret": {"env": "K"}}},
     "ranges of one size"),
    ({"engines": {"pool": {"vllm_ports": "31000-31015", "agent_ports": "31010-31025"}, "agent_secret": {"env": "K"}}},
     "overlap"),
    ({"proxy_listen": "192.0.2.1:31000"}, "also an engine port"),
])
def test_a_malformed_section_is_refused(over, match):
    with pytest.raises(sh.SessionHostError, match=match):
        sh.parse_session_host(_spec(_section(**over)))


def test_an_empty_section_is_refused_not_ignored():
    with pytest.raises(entry.SamplerSpecError, match="session_host must be an object"):
        entry.check_spec_static(_spec({}))


# -- the start: runtime refusals, then what this host runtime cannot run -------------------

def _present(*paths):
    return lambda p: p in paths


def test_a_spot_reclaim_marker_at_start_is_refused(tmp_path):
    spec = _spec(_section())
    ok = _present("/var/run/docker.sock", "/srv/tokenizers/kimi-k3.1-pro", "/etc/yeto/agent.secret")
    with pytest.raises(sh.SessionHostError, match="spot reclaim marker .*YETO_SPOT_RECLAIM_MARKER="):
        sh.check_session_host_runtime(spec, {"YETO_SPOT_RECLAIM_MARKER": str(tmp_path / "s.reclaim")}, exists=ok)
    assert sh.check_session_host_runtime(spec, {}, exists=ok).host == "setup"


def test_host_local_paths_are_checked_at_start():
    spec = _spec(_section())
    with pytest.raises(sh.SessionHostError, match="no socket at /var/run/docker.sock"):
        sh.check_session_host_runtime(spec, {}, exists=_present())
    with pytest.raises(sh.SessionHostError, match="tokenizer .* does not exist"):
        sh.check_session_host_runtime(spec, {}, exists=_present("/var/run/docker.sock"))
    with pytest.raises(sh.SessionHostError, match="agent_secret: file /etc/yeto/agent.secret does not exist"):
        sh.check_session_host_runtime(spec, {}, exists=_present("/var/run/docker.sock",
                                                                "/srv/tokenizers/kimi-k3.1-pro"))


def test_a_static_or_pool_session_host_passes_the_start_and_an_https_engine_is_refused(tmp_path):
    ok = _present("/var/run/docker.sock", "/srv/tokenizers/kimi-k3.1-pro", "/etc/yeto/agent.secret")
    parsed = sh.refuse_session_host_start(_spec(_section()), {}, exists=ok)
    assert parsed is not None and [e.id for e in parsed.static] == ["e0", "e1"]
    pooled = sh.refuse_session_host_start(_spec(_section(engines=copy.deepcopy(POOL))), {"AGENT_KEY": "k" * 32},
                                          exists=ok)
    assert pooled is not None and pooled.static == () and pooled.pool.vllm_ports == (31000, 31015)
    https = copy.deepcopy(STATIC)
    https["static"][1]["vllm"] = "https://127.0.0.1:31001"
    with pytest.raises(sh.SessionHostError, match="e1: vllm https://127.0.0.1:31001 must be http://"):
        sh.refuse_session_host_start(_spec(_section(engines=https)), {}, exists=ok)
    (tmp_path / "docker.sock").touch()
    (tmp_path / "tokenizer").mkdir()
    engines = {**copy.deepcopy(STATIC), "agent_secret": {"env": "AGENT_KEY"}}
    spec = _spec(_section(docker_host=f"unix://{tmp_path}/docker.sock", tokenizer=str(tmp_path / "tokenizer"),
                          engines=engines))
    with pytest.raises(entry.SamplerSpecError, match="variable AGENT_KEY is unset"):
        entry.run(spec, environ={})


def test_the_engines_of_a_static_host_are_vllm_agent_adapters_of_the_specs_engine_section(monkeypatch):
    spec = _spec(_section(engines={**copy.deepcopy(STATIC), "agent_secret": {"env": "AGENT_KEY"}}))
    parsed = sh.parse_session_host(spec)
    one = sh.agent_engine_spec(spec, parsed, parsed.static[1])
    engine = one["engine"]
    assert engine["adapter"] == sh.AGENT_ADAPTER and engine["factory"] == spec["engine"]["factory"]
    assert (engine["server"]["host"], engine["server"]["port"]) == ("127.0.0.1", 31001)
    assert engine["options"]["agent_url"] == "http://127.0.0.1:32001"
    assert engine["options"]["agent_secret_env"] == "AGENT_KEY" and "agent_secret_file" not in engine["options"]
    assert {k: v for k, v in engine["server"].items() if k not in ("host", "port")} == \
        {k: v for k, v in spec["engine"]["server"].items() if k not in ("host", "port")}
    assert spec["engine"]["adapter"] == "vllm-server"  # the spec itself is not changed
    by_file = sh.agent_engine_spec(_spec(_section()), sh.parse_session_host(_spec(_section())), parsed.static[0])
    assert by_file["engine"]["options"]["agent_secret_file"] == "/etc/yeto/agent.secret"
    monkeypatch.setenv("AGENT_KEY", "k" * 32)
    pool = entry.session_host_pool(spec, parsed)
    try:
        assert sorted(pool.members()) == ["e0", "e1"]
        assert {type(m.engine).__name__ for m in pool.members().values()} == {"AgentEngine"}
        assert pool.wait_limit_s == parsed.wait_limit_s and pool.health_failures == parsed.health_failures
    finally:
        pool.stop()


# -- undeclared: nothing changes ------------------------------------------------------------

def test_without_session_host_nothing_is_parsed_or_checked(tmp_path, monkeypatch):
    spec = _spec(tunnel=True)
    assert sh.parse_session_host(spec) is None and not sh.declared(spec)
    assert sh.check_session_host_static(spec, pool_config={"provider": {"kind": "daytona"}}) is None
    assert sh.check_session_host_runtime(spec, {"YETO_SPOT_RECLAIM_MARKER": "/x"}, exists=_present()) is None
    sh.refuse_session_host_start(spec, {"YETO_SPOT_RECLAIM_MARKER": "/x"}, exists=_present())

    def boom(*a, **k):
        raise AssertionError("the session host check runs only with session_host")

    monkeypatch.setattr(sh, "check_session_host_static", boom)
    monkeypatch.setattr(sh, "refuse_session_host_start", boom)
    assert entry.check_spec_static(spec) == entry.check_spec_static(copy.deepcopy(K31_AGENTIC))
    cfg, _path = _cfg(tmp_path, spec_doc=SPEC)
    assert pool_run.check_sampler_spec(cfg)["sampling"] == SPEC["sampling"]  # the pool's dry run, as before


def test_host_config_preemptible_defaults_false_and_old_envs_parse_the_same():
    assert HostConfig(name="h", docker_host="ssh://u@h").preemptible is False
    old = parse_envs(ENVS)
    assert old.hosts == [HostConfig(name="sbx-a", docker_host="ssh://sbx@192.0.2.11", max_sandboxes=96),
                         HostConfig(name="sbx-b", docker_host="ssh://sbx@192.0.2.12", max_sandboxes=96)]
    assert all(h.preemptible is False for h in old.hosts)
    marked = copy.deepcopy(ENVS)
    marked["hosts"][1]["preemptible"] = True
    assert [h.preemptible for h in parse_envs(marked).hosts] == [False, True]
    marked["hosts"][1]["preemptible"] = "yes"
    with pytest.raises(ValueError, match="preemptible must be true or false"):
        parse_envs(marked)


# -- optional session_host.durable section ------------------------------------------------

def test_durable_section_defaults_off_and_parses_when_enabled():
    assert sh.parse_session_host(_spec(_section())).durable is None
    assert sh.parse_session_host(_spec(_section(durable={"enabled": False}))).durable is None
    assert sh.parse_session_host(_spec(_section(durable={"enabled": False, "wal_dir": "/nvme/wal"}))).durable is None

    enabled = sh.check_session_host_static(_spec(_section(durable={"enabled": True, "wal_dir": "/nvme/yeto/wal/"})))
    assert enabled is not None and enabled.durable == sh.DurableConfig(
        enabled=True,
        wal_dir="/nvme/yeto/wal",
        reattach_timeout_s=30.0,
        max_recovery_age_s=900.0,
        checkpoint_interval_s=60.0,
    )

    custom = sh.parse_session_host(_spec(_section(durable={
        "enabled": True,
        "wal_dir": "/nvme/custom",
        "reattach_timeout_s": 12.5,
        "max_recovery_age_s": 300,
        "checkpoint_interval_s": 15,
    })))
    assert custom is not None and custom.durable == sh.DurableConfig(
        enabled=True,
        wal_dir="/nvme/custom",
        reattach_timeout_s=12.5,
        max_recovery_age_s=300.0,
        checkpoint_interval_s=15.0,
    )

    # Runtime check does not require wal_dir to exist before first boot.
    ok = _present("/var/run/docker.sock", "/srv/tokenizers/kimi-k3.1-pro", "/etc/yeto/agent.secret")
    rt = sh.check_session_host_runtime(
        _spec(_section(durable={"enabled": True, "wal_dir": "/nvme/not-yet-created"})),
        {},
        exists=ok,
    )
    assert rt is not None and rt.durable is not None and rt.durable.wal_dir == "/nvme/not-yet-created"


@pytest.mark.parametrize("durable, match", [
    ("yes", "session_host.durable must be an object"),
    ({"enabled": True, "wal_dir": "/nvme/wal", "bogus": 1}, r"unknown keys \['bogus'\]"),
    ({"enabled": "true", "wal_dir": "/nvme/wal"}, "durable.enabled must be true or false"),
    ({"enabled": True}, "wal_dir is required"),
    ({"enabled": True, "wal_dir": "relative/wal"}, "wal_dir must be an absolute directory path"),
    ({"enabled": True, "wal_dir": "/"}, "must not be the filesystem root"),
    ({"enabled": False, "wal_dir": "relative/wal"}, "wal_dir must be an absolute directory path"),
    ({"enabled": True, "wal_dir": "/nvme/wal", "reattach_timeout_s": 0}, "reattach_timeout_s must be a positive number"),
    ({"enabled": True, "wal_dir": "/nvme/wal", "max_recovery_age_s": -5}, "max_recovery_age_s must be a positive number"),
    ({"enabled": True, "wal_dir": "/nvme/wal", "checkpoint_interval_s": True}, "checkpoint_interval_s must be a positive number"),
    ({"enabled": False, "reattach_timeout_s": float("inf")}, "reattach_timeout_s must be a positive number"),
    ({"enabled": False, "max_recovery_age_s": float("nan")}, "max_recovery_age_s must be a positive number"),
])
def test_malformed_durable_section_is_refused(durable, match):
    with pytest.raises(sh.SessionHostError, match=match):
        sh.parse_session_host(_spec(_section(durable=durable)))

