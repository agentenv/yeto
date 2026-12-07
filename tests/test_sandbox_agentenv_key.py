"""The AgentENV key of ``yeto sandbox ... --gateway``: one rule (env, else the stored aenv login
for the gateway's url), checked before ``validate`` / ``prepare`` judge any task, and
validate's summary counts."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from yeto.sandbox import agentenv_disk as ad
from yeto.sandbox import agentenv_ops as ao
from yeto.sandbox import cli as sandbox_cli
from yeto.sandbox import ready as ready_mod
from yeto.sandbox.envs import EnvsConfig

KEY = "sandbox/ready.json"
HK = "agentenv:gw1"
URL = "https://gw.example/api"


def _gw(**kw) -> SimpleNamespace:
    base = dict(name="gw1", api_url=URL, api_key_env="GW1_KEY", sandbox_url=None, import_parallel=1,
                build_parallel=1, validate_parallel=1, staging_registry=None, max_sandboxes=4)
    base.update(kw)
    return SimpleNamespace(**base)


def _cfg() -> EnvsConfig:
    cfg = EnvsConfig(run="r1", hosts=[], tasksets=[])
    cfg.gateways = [_gw()]
    cfg.catalog = None
    return cfg


def _entries():
    from yeto.sandbox.agentenv_types import CatalogEntry

    return [CatalogEntry(task_id="t0", repo="https://git.example/t0.git", commit="a" * 40)]


def _login(xdg: Path, url: str, key: str = "stored-key") -> None:
    from yeto.rl.harness.harbor.agentenv_compose import write_aenv_credentials

    write_aenv_credentials(xdg, url, key)


@pytest.fixture
def no_key(tmp_path, monkeypatch):
    """No key in the environment, an empty aenv config directory (never the real one)."""
    for name in ("GW1_KEY", "AGENTENV_API_KEY", "AGENTENV_API_URL", "AGENTENV_SANDBOX_URL"):
        monkeypatch.delenv(name, raising=False)
    xdg = tmp_path / "xdg"
    xdg.mkdir()
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    return xdg


def _parser():
    parser = argparse.ArgumentParser()
    sandbox_cli.add_parser(parser.add_subparsers(dest="command"))
    return parser


def _seed(objects, tid):
    entry = {"prepared": True, "error": None, "infra_error": None, "digest": f"sha256:{tid}",
             "staged": f"/stage/{tid}", "validation": None}
    ready_mod.merge_write(objects, KEY, "r1", tasks={tid: {"hosts": {HK: entry}}})


# ------------------------------------------------------------------ the rule


def test_the_env_key_comes_first(no_key, monkeypatch):
    _login(no_key, URL, "stored-key")
    monkeypatch.setenv("GW1_KEY", "env-key")
    assert ad.gateway_key(_gw()) == "env-key"
    assert ao.gateway_environ(_gw())["AGENTENV_API_KEY"] == "env-key"
    assert ad.prepare_key_check(_gw()) == (None, None)


def test_without_the_env_key_the_aenv_login_for_the_url_is_used(no_key):
    _login(no_key, URL + "/", "stored-key")  # a trailing slash is the same url
    assert ad.gateway_key(_gw()) == "stored-key"
    env = ao.gateway_environ(_gw())
    assert env["AGENTENV_API_KEY"] == "stored-key" and env["AGENTENV_API_URL"] == URL
    # the disk guard reads /nodes with the same key
    seen = {}

    def http(url, headers, timeout):
        seen.update(headers)
        return 200, b"[]"

    ad.read_nodes(_gw(), dict(os.environ), http)
    assert seen["X-API-Key"] == "stored-key"


def test_a_login_for_another_url_is_no_key(no_key):
    _login(no_key, "https://other.example/api")
    assert ad.gateway_key(_gw()) is None
    assert "AGENTENV_API_KEY" not in ao.gateway_environ(_gw())
    message = ad.missing_key_message(_gw())
    assert "GW1_KEY is not set" in message and "https://other.example/api" in message
    assert "aenv auth login" in message and URL in message
    # prepare: aenv build would use that login as it is (as before): a warning, not an error
    error, warning = ad.prepare_key_check(_gw())
    assert error is None and "stored login" in warning


def test_no_key_and_no_login_stops_prepare(no_key):
    error, warning = ad.prepare_key_check(_gw())
    assert warning is None and "no aenv login stored" in error and "GW1_KEY" in error
    with pytest.raises(ao.GatewayKeyMissing):
        ao.prepare_gateway(_cfg(), _gw(), SimpleNamespace(), stage_root="/nonexistent",
                           catalog=_entries())


def test_agentenv_trial_takes_the_stored_login(no_key, tmp_path):
    _login(no_key, URL, "stored-key")
    task = tmp_path / "stage" / "t0"
    task.mkdir(parents=True)

    class H:
        async def run(self, item, endpoint):
            assert os.environ["AGENTENV_API_KEY"] == "stored-key"
            return SimpleNamespace(rewards={"reward": 1.0}, exception_type=None, exception_message="")

    try:
        assert ao.agentenv_trial(task, _gw(), tmp_path / "t", "oracle", harness=lambda s: H()) == (1.0, None, False)
    finally:
        for name in ("AGENTENV_API_KEY", "AGENTENV_API_URL"):
            os.environ.pop(name, None)


# ------------------------------------------------------------------ the CLI


def test_validate_without_a_key_fails_fast_and_writes_nothing(no_key, tmp_path, monkeypatch, capsys):
    import yeto.sandbox.envs as envs_mod

    _login(no_key, "https://other.example/api")
    monkeypatch.setattr(envs_mod, "load_envs", lambda path, run=None: _cfg())

    def no_trial(*a, **k):
        raise AssertionError("no trial may run without a key")

    monkeypatch.setattr(ao, "agentenv_trial", no_trial)
    store = tmp_path / "store"
    objects = sandbox_cli._gateway_objects(str(store))
    for t in ("t0", "t1"):
        _seed(objects, t)
    before = ready_mod.read_manifest(objects, KEY)
    args = _parser().parse_args(["sandbox", "validate", "--envs", "e.json", "--store", str(store),
                                 "--gateway", "gw1", "--all-manifest"])
    assert sandbox_cli.main(args) == 2
    err = capsys.readouterr().err
    assert "GW1_KEY is not set" in err and "aenv auth login" in err
    assert ready_mod.read_manifest(objects, KEY) == before
    assert not list(store.rglob("*.lock")), "the store lock was not even taken"


def test_validate_with_the_stored_login_runs(no_key, tmp_path, monkeypatch, capsys):
    import yeto.sandbox.envs as envs_mod

    _login(no_key, URL)
    monkeypatch.setattr(envs_mod, "load_envs", lambda path, run=None: _cfg())
    monkeypatch.setattr(ao, "agentenv_trial", lambda d, g, t, agent: (1.0 if agent == "oracle" else 0.0, None, False))
    monkeypatch.setattr(ao, "release_validate_sandboxes", lambda *a: None)
    store = tmp_path / "store"
    _seed(sandbox_cli._gateway_objects(str(store)), "t0")
    args = _parser().parse_args(["sandbox", "validate", "--envs", "e.json", "--store", str(store),
                                 "--gateway", "gw1", "--all-manifest"])
    assert sandbox_cli.main(args) == 0
    assert "passed 1, failed 0 (unqualified), infra 0, skipped_cached 0" in capsys.readouterr().out


def test_prepare_without_any_key_exits_2(no_key, tmp_path, monkeypatch, capsys):
    import yeto.sandbox.envs as envs_mod

    monkeypatch.setattr(envs_mod, "load_envs", lambda path, run=None: _cfg())
    monkeypatch.setenv("YETO_SANDBOX_DIR", str(tmp_path / "state"))
    store = tmp_path / "store"
    cat = tmp_path / "cat.yaml"
    cat.write_text("schema: yeto-task-catalog/1\ntasks:\n  - task_id: t0\n    repo: https://git.example/t0.git\n"
                   f"    commit: {'a' * 40}\n")
    args = _parser().parse_args(["sandbox", "prepare", "--envs", "e.json", "--store", str(store),
                                 "--gateway", "gw1", "--catalog", str(cat)])
    assert sandbox_cli.main(args) == 2
    assert "aenv auth login" in capsys.readouterr().err
    assert ready_mod.read_manifest(sandbox_cli._gateway_objects(str(store)), KEY) is None


def test_validate_summary_counts_and_infra(capsys):
    infra = [{"task_id": f"i{n:02d}", "passed": None, "reason": "infra: no route"} for n in range(24)]
    infra.append({"task_id": "other", "passed": None, "reason": "infra: AgentenvError: 503"})
    report = {"host": HK, "passed": ["ok", "cached"], "scope": {},
              "results": [{"task_id": "ok", "passed": True}, {"task_id": "bad", "passed": False,
                                                              "reason": "[C2] oracle_reward=0.0"}, *infra],
              "skipped_cached": [{"task_id": "cached", "passed": True, "reason": None, "item": None}]}
    brief = sandbox_cli._brief_gateway("validate", report)
    assert "passed 1, failed 1 (unqualified), infra 25, skipped_cached 1" in brief
    line = next(x for x in brief.splitlines() if x.startswith("  INFRA 25"))
    assert line.split(": ", 1)[1] == " ".join(f"i{n:02d}" for n in range(20)) + " ..."
    assert "most common infra reason (24/25): infra: no route" in brief
    clean = sandbox_cli._brief_gateway("validate", {**report, "results": report["results"][:2]})
    assert "infra 0" in clean and "INFRA" not in clean
