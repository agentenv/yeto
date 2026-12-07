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


def _one_task_report() -> dict:
    """A one-task run on a gateway whose manifest already holds 39 passing tasks (12-07)."""
    return {"host": HK, "scope": {"kind": "task", "tasks": 1},
            "passed": [f"r{n:02d}" for n in range(39)],
            "results": [],
            "skipped_cached": [{"task_id": "r00", "passed": True, "reason": None, "item": None}],
            "skipped_cached_failed": 0}


def test_the_run_count_and_the_ready_list_never_share_a_label(capsys):
    """Task 12.25: the summary's two counts mean different things, so neither may be called
    plain "passed": this run's verdicts are labelled `this run` and the manifest's standing
    ready list `ready in the manifest`. A run that checked one task printed "passed: 39"
    above "passed 0, ...", which read as 39 of this run's tasks passing."""
    lines = sandbox_cli._brief_gateway("validate", _one_task_report()).splitlines()
    assert [x for x in lines if x.startswith("passed")] == []  # the ambiguous label is gone
    run = [x for x in lines if x.startswith("this run: ")]
    ready = [x for x in lines if x.startswith("ready in the manifest: ")]
    assert run == ["this run: passed 0, failed 0 (unqualified), infra 0, skipped_cached 1"]  # from results
    assert ready == ["ready in the manifest: 39 task(s) with a passing verdict (the whole list, not this run)"]
    assert lines.index(run[0]) < lines.index(ready[0])  # this run first, the standing list closes
    assert lines[lines.index(run[0]) + 1] == "  skipped_cached: 1, of them failed 0"  # grouped under it


def test_both_counts_come_from_their_own_source(capsys):
    """The run line counts ``results`` (and the cached verdicts apart), the ready line
    ``report['passed']``; neither number moves with the other."""
    report = _one_task_report()
    report["results"] = [{"task_id": "r39", "passed": True}, {"task_id": "bad", "passed": False},
                         {"task_id": "i0", "passed": None, "reason": "infra: no route"}]
    brief = sandbox_cli._brief_gateway("validate", report)
    assert "this run: passed 1, failed 1 (unqualified), infra 1, skipped_cached 1" in brief
    assert "ready in the manifest: 39 task(s)" in brief  # unchanged by this run's 3 verdicts
    fewer = sandbox_cli._brief_gateway("validate", {**report, "passed": ["r00"]})
    assert "this run: passed 1, failed 1 (unqualified), infra 1, skipped_cached 1" in fewer
    assert "ready in the manifest: 1 task(s)" in fewer


def test_the_docker_host_summary_carries_the_same_two_labels(capsys):
    """``validate`` without --gateway prints the same pair (one place builds both)."""
    report = {"checked": 1, "passed": ["t0", "t1"],
              "results": [{"task_id": "t0", "host": "h1", "passed": True, "oracle": 1.0, "nop": 0.0}]}
    lines = sandbox_cli._brief("validate", report).splitlines()
    assert [x for x in lines if x.startswith("passed")] == []
    assert lines[-2:] == ["this run: passed 1, failed 0 (unqualified), infra 0, skipped_cached 0",
                          "ready in the manifest: 2 task(s) with a passing verdict (the whole list, not this run)"]
