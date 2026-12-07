"""The gateway disk guard of ``yeto sandbox prepare --gateway`` (``min_free_gb``; fakes only)."""

from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace

import pytest
from test_sandbox_agentenv_ops import HK, KEY, Calls, _cfg, _entries, _gw, _parser, _seed

from yeto.rl.engine.store_dispense import DirObjects
from yeto.sandbox import agentenv_disk as ad
from yeto.sandbox import agentenv_ops as ao
from yeto.sandbox import cli as sandbox_cli
from yeto.sandbox import ready as ready_mod
from yeto.sandbox.agentenv_types import CatalogEntry
from yeto.sandbox.envs import DEFAULT_MIN_FREE_GB, AgentenvGateway, EnvsError, parse_envs

GIB = 1 << 30


def _node(*disks, node_id="n1"):
    return {"id": node_id, "metrics": {"disks": [
        {"mountPoint": m, "device": "/dev/vda1", "filesystemType": fs, "usedBytes": int(used * GIB),
         "totalBytes": int(total * GIB)} for m, fs, used, total in disks]}}


def _reading(free):
    return ad.DiskReading(free_gb=free, total_gb=149.0, mount="/", source="nodes_api", at=1.0)


def _unknown(error="GET /nodes failed: ConnectError"):
    return ad.DiskReading(None, error=error, at=1.0)


def _disk_gw(**kw):
    return _gw(**{"min_free_gb": 50.0, "disk_path": "/var/lib/aenv", "disk_check_command": None,
                  "disk_unknown": "continue", "import_parallel": 1, **kw})


def _prepare(tmp_path, objects, calls, ids, gw, readings):
    seq = list(readings)

    def read(_gw):
        return seq.pop(0) if len(seq) > 1 else seq[0]

    return ao.prepare_gateway(_cfg(), gw, objects, stage_root=tmp_path / "stage", catalog=_entries(*ids),
                              disk=read, **calls.kw())


# ----------------------------------------------------------------- envs file


def _envs(**gw):
    return parse_envs({"run": "r1", "agentenv_gateways": [{"name": "g1", "api_url": "https://gw", **gw}]})


def test_envs_disk_keys_default_and_parse():
    g = _envs().gateways[0]
    assert g.min_free_gb == DEFAULT_MIN_FREE_GB == 50.0
    assert g.disk_path == "/var/lib/aenv" and g.disk_check_command is None and g.disk_unknown == "continue"
    g = _envs(min_free_gb=0, disk_path="/data/aenv", disk_check_command="ssh gw df -BG", disk_unknown="stop").gateways[0]
    assert g.min_free_gb == 0.0 and g.disk_path == "/data/aenv"
    assert g.disk_check_command == "ssh gw df -BG" and g.disk_unknown == "stop"
    assert _envs(min_free_gb=12.5).gateways[0].min_free_gb == 12.5
    assert _envs().gateways[0].disk_reserved_pct == 5.0
    assert _envs(disk_reserved_pct=0).gateways[0].disk_reserved_pct == 0.0


@pytest.mark.parametrize("bad", [-1, "50", True, None, float("nan"), float("inf")])
def test_envs_min_free_gb_must_be_a_number_ge_0(bad):
    with pytest.raises(EnvsError, match="min_free_gb must be a number"):
        _envs(min_free_gb=bad)


@pytest.mark.parametrize("key,bad,match", [("disk_path", "var/lib/aenv", "absolute path"),
                                           ("disk_path", 3, "absolute path"),
                                           ("disk_check_command", " ", "non-empty shell command"),
                                           ("disk_unknown", "ignore", "disk_unknown must be one of"),
                                           ("disk_reserved_pct", -1, "disk_reserved_pct must be a percentage"),
                                           ("disk_reserved_pct", 50, "disk_reserved_pct must be a percentage"),
                                           ("disk_reserved_pct", "5", "disk_reserved_pct must be a percentage")])
def test_envs_disk_keys_refuse_bad_values(key, bad, match):
    with pytest.raises(EnvsError, match=match):
        _envs(**{key: bad})


# ------------------------------------------------------------ reading the disk


def test_free_from_nodes_takes_the_mount_holding_the_path_and_the_least_node():
    nodes = [_node(("/", "ext4", 100, 149), ("/var/lib/aenv", "xfs", 10, 500), ("/run", "tmpfs", 0, 8)),
             _node(("/", "overlay", 120, 149), node_id="n2")]
    r = ad.free_from_nodes(nodes, "/var/lib/aenv", reserved_pct=0)
    assert (r.node, r.mount, round(r.free_gb)) == ("n2", "/", 29)
    r = ad.free_from_nodes(nodes[:1], "/var/lib/aenv/images", reserved_pct=0)
    assert (r.mount, round(r.free_gb), round(r.total_gb)) == ("/var/lib/aenv", 490, 500)
    r = ad.free_from_nodes(nodes, "/var/lib/aenv")  # default: 5 % of the disk is root's
    assert (r.node, round(r.free_gb, 2), round(r.reserved_gb, 2)) == ("n2", 21.55, 7.45)
    assert ad.free_from_nodes([], "/").free_gb is None  # observability off: no node
    assert "no disk holding" in ad.free_from_nodes([_node(("/run", "tmpfs", 0, 8))], "/var/lib/aenv").error
    assert ad.free_from_nodes({"x": 1}, "/").free_gb is None


def test_read_gateway_disk_from_nodes_api_sends_the_key():
    seen = {}

    def http(url, headers, timeout):
        seen.update(url=url, key=headers["X-API-Key"])
        return 200, json.dumps([_node(("/", "ext4", 99, 149))]).encode()

    gw = AgentenvGateway(name="g1", api_url="https://gw/", api_key_env="GW_KEY")
    r = ad.read_gateway_disk(gw, environ={"GW_KEY": "k"}, http=http, clock=lambda: 7.0)
    assert seen == {"url": "https://gw/nodes", "key": "k"}
    assert (r.source, round(r.free_gb, 2), r.at) == ("nodes_api", 42.55, 7.0)


def test_nodes_api_free_space_is_read_as_df_avail_less_the_root_reserve():
    """12-07: the nodes API said 30 GiB free (total - used) while ``df`` Avail said 20 GB.
    The 5 % root reserve of a 200 GiB ext4 disk is taken off, so min_free_gb 20 holds at
    20 of Avail, not at ~10."""
    nodes = [_node(("/", "ext4", 170, 200))]
    r = ad.free_from_nodes(nodes, "/var/lib/aenv")
    assert round(r.free_gb) == 20 and round(r.reserved_gb) == 10
    assert "less 10.0 GiB root reserve estimate" in r.describe()
    gw = AgentenvGateway(name="g1", api_url="https://gw", api_key_env="GW_KEY")
    r = ad.read_gateway_disk(gw, environ={"GW_KEY": "k"}, http=lambda u, h, t: (200, json.dumps(nodes).encode()))
    assert round(r.free_gb) == 20
    xfs = AgentenvGateway(name="g1", api_url="https://gw", api_key_env="GW_KEY", disk_reserved_pct=0.0)
    r = ad.read_gateway_disk(xfs, environ={"GW_KEY": "k"}, http=lambda u, h, t: (200, json.dumps(nodes).encode()))
    assert round(r.free_gb) == 30 and not r.reserved_gb and "reserve" not in r.describe()
    assert ad.free_from_nodes([_node(("/", "ext4", 199, 200))], "/").free_gb == 0.0  # never negative
    guard = ad.DiskGuard(SimpleNamespace(name="g1", min_free_gb=20.0, disk_unknown="continue"),
                         read=lambda _gw: ad.free_from_nodes([_node(("/", "ext4", 171, 200))], "/var/lib/aenv"))
    assert guard.allow("t1") is False and guard.reason == ad.REASON_LOW  # 19 GiB of Avail: below 20


def test_read_gateway_disk_uses_the_stored_aenv_login_for_this_gateway(tmp_path):
    (tmp_path / "aenv").mkdir()
    (tmp_path / "aenv" / "credentials").write_text('url = "https://gw"\napi_key = "stored"\n')
    seen = []
    gw = AgentenvGateway(name="g1", api_url="https://gw", api_key_env="GW_KEY")
    ad.read_gateway_disk(gw, environ={"XDG_CONFIG_HOME": str(tmp_path)},
                         http=lambda u, h, t: (seen.append(h["X-API-Key"]), (200, b"[]"))[1])
    assert seen == ["stored"]
    other = AgentenvGateway(name="g2", api_url="https://other", api_key_env="GW_KEY")
    r = ad.read_gateway_disk(other, environ={"XDG_CONFIG_HOME": str(tmp_path)}, http=lambda u, h, t: (200, b"[]"))
    assert r.free_gb is None and "no gateway key" in r.error


@pytest.mark.parametrize("http,error", [
    (lambda u, h, t: (401, b""), "HTTP 401"),
    (lambda u, h, t: (200, b"not json"), "no JSON"),
    (lambda u, h, t: (200, b"[]"), "no node"),
])
def test_read_gateway_disk_unknown_when_the_api_gives_no_disk(http, error):
    gw = AgentenvGateway(name="g1", api_url="https://gw", api_key_env="GW_KEY")
    r = ad.read_gateway_disk(gw, environ={"GW_KEY": "k"}, http=http)
    assert r.free_gb is None and error in r.error


def test_read_gateway_disk_transport_failure_is_unknown():
    def http(u, h, t):
        raise OSError("connection refused")

    gw = AgentenvGateway(name="g1", api_url="https://gw", api_key_env="GW_KEY")
    r = ad.read_gateway_disk(gw, environ={"GW_KEY": "k"}, http=http)
    assert r.free_gb is None and "OSError" in r.error


def test_read_gateway_disk_falls_back_to_the_check_command():
    calls = []

    def run(argv, **kw):
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout=" Avail\n  61G\n")

    gw = AgentenvGateway(name="g1", api_url="https://gw", api_key_env="GW_KEY", disk_check_command="df x")
    r = ad.read_gateway_disk(gw, environ={"GW_KEY": "k"}, http=lambda u, h, t: (200, b"[]"), run=run)
    assert calls == [["/bin/sh", "-c", "df x"]] and (r.source, r.free_gb) == ("command", 61.0)
    bad = ad.read_gateway_disk(gw, environ={"GW_KEY": "k"}, http=lambda u, h, t: (200, b"[]"),
                               run=lambda argv, **kw: SimpleNamespace(returncode=0, stdout="lots\n"))
    assert bad.free_gb is None and "no node" in bad.error and "no free GiB number" in bad.error

    def timeout(argv, **kw):
        raise subprocess.TimeoutExpired(argv, 60)

    r = ad.read_gateway_disk(gw, environ={"GW_KEY": "k"}, http=lambda u, h, t: (200, b"[]"), run=timeout)
    assert r.free_gb is None and "TimeoutExpired" in r.error


# -------------------------------------------------------------------- prepare


def test_prepare_with_room_prepares_everything_and_checks_before_each_task(tmp_path):
    objects, calls = DirObjects(tmp_path / "store"), Calls(tmp_path)
    looks = []

    def read(gw):
        looks.append(gw.name)
        return _reading(80.0)

    out = ao.prepare_gateway(_cfg(), _disk_gw(), objects, stage_root=tmp_path / "stage",
                             catalog=_entries("t0", "t1"), disk=read, **calls.kw())
    assert out["ok"] and out["prepared"] == ["t0", "t1"] and out["disk_low"] == []
    assert looks == ["gw1", "gw1"] and out["disk"]["stopped"] is False and out["disk"]["checks"] == 2
    assert "disk_stop" not in (ready_mod.read_manifest(objects, KEY).get("hosts") or {}).get(HK, {})


def test_prepare_stops_starting_tasks_below_min_free_gb(tmp_path):
    objects, calls = DirObjects(tmp_path / "store"), Calls(tmp_path)
    _seed(objects, "t2", validation={"passed": True, "digest": "sha256:t2"})  # an older commit, ready there
    before = ready_mod.read_manifest(objects, KEY)["tasks"]["t2"]
    out = _prepare(tmp_path, objects, calls, ("t0", "t1", "t2", "t3"), _disk_gw(), [_reading(60.0), _reading(49.0)])
    assert out["prepared"] == ["t0"] and out["disk_low"] == ["t1", "t2", "t3"]
    assert out["ok"] is False and out["infra"] == [] and out["unqualified"] == []
    assert calls.of("t1") == ["fetch", "check"] and calls.of("t3") == ["fetch", "check"], \
        "an unstarted task is fetched and checked, never discovered or published"
    assert not (tmp_path / "stage" / "t1").exists(), "checked in a scratch copy, removed after"
    assert not any((tmp_path / "work" / ao.DISK_PRECHECK_DIR).glob("*"))
    assert out["disk"]["stopped"] and out["disk"]["reason"] == "disk_low" and out["disk"]["checks"] == 2
    assert "49.0 of 149.0 GiB free" in out["disk"]["message"] and "min_free_gb 50" in out["disk"]["message"]
    doc = ready_mod.read_manifest(objects, KEY)
    assert doc["tasks"]["t2"] == before, "the unstarted task's entry stays as it was"
    assert "t1" not in doc["tasks"] and "t3" not in doc["tasks"], "no infra_error to retry forever"
    stop = doc["hosts"][HK]["disk_stop"]
    assert stop["tasks"] == ["t1", "t2", "t3"] and stop["free_gb"] == 49.0 and stop["min_free_gb"] == 50.0


def test_below_min_free_gb_a_task_its_static_checks_reject_is_still_unqualified(tmp_path):
    """12.19: the disk guard stops publishing, not checking: a task an A* error stops
    before publishing takes no gateway disk, so it is recorded unqualified (and so listed
    by ``problems``) even below min_free_gb; one that passes is left unstarted, its staged
    copy and entry untouched."""
    objects, calls = DirObjects(tmp_path / "store"), Calls(tmp_path, bad={"t1"})
    staged = tmp_path / "stage" / "t2"
    staged.mkdir(parents=True)
    (staged / "task.toml").write_text("# the copy prepared at an older commit\n")
    _seed(objects, "t2", staged=str(staged), validation={"passed": True, "digest": "sha256:t2"})
    before = ready_mod.read_manifest(objects, KEY)["tasks"]["t2"]
    lines = []
    out = ao.prepare_gateway(_cfg(), _disk_gw(), objects, stage_root=tmp_path / "stage",
                             catalog=_entries("t1", "t2"), disk=lambda gw: _reading(10.0), progress=lines.append,
                             **calls.kw())
    assert [r["task_id"] for r in out["unqualified"]] == ["t1"] and "[A8]" in out["unqualified"][0]["error"]
    assert out["disk_low"] == ["t2"] and out["prepared"] == []
    assert calls.of("t1") == ["fetch", "check"] and calls.of("t2") == ["fetch", "check"]
    doc = ready_mod.read_manifest(objects, KEY)
    t1 = doc["tasks"]["t1"]["hosts"][HK]
    assert t1["error"].startswith("[A8]") and t1["prepared"] is False and t1["staged"] is None
    assert doc["tasks"]["t2"] == before
    assert staged.joinpath("task.toml").read_text() == "# the copy prepared at an older commit\n"
    assert doc["hosts"][HK]["disk_stop"]["tasks"] == ["t2"], "only the task left unstarted"
    assert any("t1: checking only (gateway disk below min_free_gb)" in line for line in lines)
    assert any("t2: not started (gateway disk below min_free_gb; its static checks passed)" in line for line in lines)
    # the next run skips t1 at its commit like any unqualified task
    again = ao.prepare_gateway(_cfg(), _disk_gw(), objects, stage_root=tmp_path / "stage",
                               catalog=_entries("t1"), disk=lambda gw: _reading(10.0), **calls.kw())
    assert [r["task_id"] for r in again["skipped_unqualified"]] == ["t1"]


def test_below_min_free_gb_a_check_that_cannot_run_leaves_the_task_unstarted(tmp_path):
    objects, calls = DirObjects(tmp_path / "store"), Calls(tmp_path)
    kw = calls.kw()

    def fetch(entry, stage_root, *, cache_root):
        raise ao.WarmupInfraError("git: could not connect")

    kw["fetch"] = fetch
    out = ao.prepare_gateway(_cfg(), _disk_gw(), objects, stage_root=tmp_path / "stage",
                             catalog=_entries("t0"), disk=lambda gw: _reading(10.0), **kw)
    assert out["disk_low"] == ["t0"] and out["infra"] == []
    assert "t0" not in (ready_mod.read_manifest(objects, KEY).get("tasks") or {})


def test_prepare_does_not_check_for_tasks_already_prepared(tmp_path):
    objects, calls = DirObjects(tmp_path / "store"), Calls(tmp_path)
    _prepare(tmp_path, objects, calls, ("t0",), _disk_gw(), [_reading(60.0)])
    out = _prepare(tmp_path, objects, calls, ("t0", "t1"), _disk_gw(), [_reading(10.0)])
    assert out["skipped"] == ["t0"] and out["disk_low"] == ["t1"]


def test_prepare_tasks_already_running_finish_when_the_disk_runs_low(tmp_path):
    """import_parallel tasks in flight: the one that passed its check publishes and is
    recorded; only tasks not started yet are left (nothing killed, no orphan aenv build)."""
    import threading

    objects, calls = DirObjects(tmp_path / "store"), Calls(tmp_path)
    started, release = threading.Event(), threading.Event()
    publish = calls.publish

    def slow_publish(task_id, *a, **kw):
        if task_id == "t0":
            started.set()
            assert release.wait(10)
        return publish(task_id, *a, **kw)

    looks = iter([_reading(60.0)] + [_reading(10.0)] * 10)

    def read(gw):
        r = next(looks)
        if r.free_gb == 10.0:
            assert started.wait(10)
            release.set()
        return r

    kw = calls.kw()
    kw["publisher"] = SimpleNamespace(publish=slow_publish)
    out = ao.prepare_gateway(_cfg(), _disk_gw(import_parallel=2), objects, stage_root=tmp_path / "stage",
                             catalog=_entries("t0", "t1", "t2"), disk=read, **kw)
    assert out["prepared"] == ["t0"] and out["disk_low"] == ["t1", "t2"]
    assert calls.of("t0") == ["fetch", "check", "discover", "publish", "rewrite"]


def test_prepare_unknown_disk_continues_and_says_so(tmp_path, caplog):
    objects, calls = DirObjects(tmp_path / "store"), Calls(tmp_path)
    out = _prepare(tmp_path, objects, calls, ("t0", "t1"), _disk_gw(), [_unknown()])
    assert out["ok"] and out["prepared"] == ["t0", "t1"] and out["disk_low"] == []
    warning = out["disk"]["unknown_warning"]
    assert "free space unknown (GET /nodes failed: ConnectError)" in warning and "NOT enforced" in warning
    assert sum("NOT enforced" in r.getMessage() for r in caplog.records) == 1, "said once, not per task"


def test_prepare_unknown_disk_stops_with_disk_unknown_stop(tmp_path):
    objects, calls = DirObjects(tmp_path / "store"), Calls(tmp_path)
    out = _prepare(tmp_path, objects, calls, ("t0", "t1"), _disk_gw(disk_unknown="stop"), [_unknown()])
    assert out["prepared"] == [] and out["disk_low"] == ["t0", "t1"] and out["disk"]["reason"] == "disk_unknown"
    assert "disk_unknown: stop" in out["disk"]["message"]


def test_prepare_min_free_gb_0_never_reads_the_disk(tmp_path):
    objects, calls = DirObjects(tmp_path / "store"), Calls(tmp_path)

    def read(gw):
        raise AssertionError("no disk check with min_free_gb 0")

    out = ao.prepare_gateway(_cfg(), _disk_gw(min_free_gb=0.0), objects, stage_root=tmp_path / "stage",
                             catalog=_entries("t0"), disk=read, **calls.kw())
    assert out["ok"] and out["prepared"] == ["t0"] and out["disk"] == {
        "min_free_gb": 0.0, "enabled": False, "stopped": False, "reason": None, "checks": 0, "last": None,
        "unknown_warning": None}


def test_a_prepare_with_room_clears_the_last_disk_stop(tmp_path):
    objects, calls = DirObjects(tmp_path / "store"), Calls(tmp_path)
    _prepare(tmp_path, objects, calls, ("t0",), _disk_gw(), [_reading(1.0)])
    assert ready_mod.read_manifest(objects, KEY)["hosts"][HK]["disk_stop"]["tasks"] == ["t0"]
    out = _prepare(tmp_path, objects, calls, ("t0",), _disk_gw(), [_reading(90.0)])
    assert out["prepared"] == ["t0"]
    assert ready_mod.read_manifest(objects, KEY)["hosts"][HK]["disk_stop"] is None


# --------------------------------------------------------------- status / CLI


def test_status_reports_the_tasks_a_disk_stop_left(tmp_path):
    objects, calls = DirObjects(tmp_path / "store"), Calls(tmp_path)
    _prepare(tmp_path, objects, calls, ("t0", "t1", "t2"), _disk_gw(), [_reading(60.0), _reading(40.0)])
    catalog = [CatalogEntry(t, "r", "a" * 40) for t in ("t0", "t1", "t2")]
    out = ao.status_gateway(_cfg(), _gw(), objects, catalog=catalog)
    assert out["unprocessed"] == ["t1", "t2"] and out["disk_low"]["tasks"] == ["t1", "t2"]
    assert out["disk_low"]["reason"] == "disk_low" and out["disk_low"]["free_gb"] == 40.0
    text = sandbox_cli._brief_gateway("status", out)
    assert "disk_low 2 (left unstarted by the last prepare: gateway 40.0 GiB free < min_free_gb 50): t1 t2" in text


def test_cli_prepare_exit_3_and_a_first_line_that_says_disk(tmp_path, monkeypatch, capsys):
    import yeto.sandbox.envs as envs_mod

    monkeypatch.setattr(envs_mod, "load_envs", lambda path, run=None: _cfg())
    monkeypatch.setenv("YETO_SANDBOX_DIR", str(tmp_path / "state"))
    guard = ad.DiskGuard(_disk_gw(), read=lambda gw: _reading(42.0))
    assert guard.allow("t1") is False and guard.allow("t2") is False
    report = {"host": HK, "total": 3, "prepared": ["t0"], "skipped": [], "infra": [], "unqualified": [],
              "disk_low": ["t1", "t2"], "disk": guard.report(), "ok": False}
    monkeypatch.setattr(ao, "prepare_gateway", lambda cfg, gw, objects, **kw: report)
    args = _parser().parse_args(["sandbox", "prepare", "--envs", "e.json", "--store", str(tmp_path / "store"),
                                 "--gateway", "gw1"])
    assert sandbox_cli.main(args) == ad.DISK_STOP_EXIT == 3
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("STOPPED ON GATEWAY DISK (exit 3): gateway disk low: 42.0 of 149.0 GiB free")
    assert "  DISK_LOW not started 2: t1 t2" in lines
