"""``yeto sandbox`` on an AgentENV gateway: prepare / validate / status / check (fakes only)."""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from yeto.rl.engine.store_dispense import DirObjects
from yeto.sandbox import agentenv_ops as ao
from yeto.sandbox import cli as sandbox_cli
from yeto.sandbox import ready as ready_mod
from yeto.sandbox.agentenv_types import (
    CatalogEntry,
    Finding,
    ImageNeed,
    Published,
    TaskDefinitionError,
    WarmupInfraError,
)
from yeto.sandbox.envs import EnvsConfig, EnvsError

KEY = "sandbox/ready.json"
HK = "agentenv:gw1"
SHA = {t: (str(i) * 40)[:40] for i, t in enumerate(("t0", "t1", "t2", "t3"), start=1)}


def _gw(**kw) -> SimpleNamespace:
    base = dict(name="gw1", api_url="https://gw.example/api", api_key_env="GW1_KEY", sandbox_url=None,
                import_parallel=3, build_parallel=2, validate_parallel=2, staging_registry=None, max_sandboxes=40)
    base.update(kw)
    return SimpleNamespace(**base)


def _cfg(catalog=None) -> EnvsConfig:
    cfg = EnvsConfig(run="r1", hosts=[], tasksets=[])
    cfg.gateways = [_gw()]
    cfg.catalog = catalog
    return cfg


def _entries(*ids: str) -> list[CatalogEntry]:
    return [CatalogEntry(task_id=t, repo=f"https://git.example/{t}.git", commit=SHA[t]) for t in ids]


class FakeLock:
    """StoreLock's interface over the object store's exclusive create."""

    def __init__(self, objects, key, holder):
        self.objects, self.key, self.holder = objects, key, holder
        self.lease_s = 600.0

    def acquire(self) -> bool:
        return self.objects.create(self.key, json.dumps({"holder": self.holder}).encode())

    def renew(self) -> None:
        pass

    def current(self):
        raw = self.objects.read(self.key)
        return json.loads(raw) if raw else None

    def release(self) -> None:
        (self.objects.root / self.key).unlink(missing_ok=True)


class Calls:
    """Fake check / fetch / discover / publisher / rewrite recording every call."""

    def __init__(self, tmp: Path, *, bad=(), infra=(), crash=(), discover_bad=()):
        self.tmp, self.bad, self.infra, self.crash, self.discover_bad = tmp, set(bad), set(infra), set(crash), set(discover_bad)
        self.log: list[tuple[str, str]] = []
        self.lock = threading.Lock()

    def _rec(self, what, tid):
        with self.lock:
            self.log.append((what, tid))

    def fetch(self, entry, stage_root, *, cache_root):
        self._rec("fetch", entry.task_id)
        d = stage_root / entry.task_id
        d.mkdir(parents=True, exist_ok=True)
        (d / "task.toml").write_text("[environment]\ndocker_image = 'x:1'\n")
        return d

    def check(self, task_dir, **_):
        self._rec("check", task_dir.name)
        if task_dir.name in self.bad:
            return [Finding("A8", "error", "main is privileged", "drop privileged"),
                    Finding("A12", "warning", "run.sh not declared")]
        return [Finding("A12", "warning", "run.sh not declared")]

    def discover(self, task_dir):
        self._rec("discover", task_dir.name)
        if task_dir.name in self.discover_bad:
            return [], [Finding("A5", "error", "service web has no image source")]
        return [ImageNeed(scope="environment", service="main", kind="registry", ref="x:1")], []

    def publish(self, task_id, task_dir, needs, workdir, expected_digests=None):
        self._rec("publish", task_id)
        if task_id in self.infra:
            raise WarmupInfraError("gateway 502")
        if task_id in self.crash:
            raise RuntimeError("boom")
        return {"environment/main": Published(aenv_ref=f"aenv/{task_id}-main:abc", source_digest=f"sha256:{task_id}",
                                              kind="registry")}

    def rewrite(self, task_dir, published):
        self._rec("rewrite", task_dir.name)

    def kw(self):
        return dict(check=self.check, fetch=self.fetch, discover=self.discover,
                    publisher=SimpleNamespace(publish=self.publish), rewrite=self.rewrite,
                    lock=FakeLock)

    def of(self, tid):
        return [w for w, t in self.log if t == tid]


def _prepare(tmp_path, objects, calls, ids, **kw):
    return ao.prepare_gateway(_cfg(), _gw(), objects, stage_root=tmp_path / "stage", catalog=_entries(*ids),
                              **calls.kw(), **kw)


def _host(objects, tid):
    return ready_mod.read_manifest(objects, KEY)["tasks"][tid]["hosts"][HK]


# ------------------------------------------------------------------ prepare


def test_an_unqualified_task_is_never_discovered_published_or_rewritten(tmp_path):
    objects, calls = DirObjects(tmp_path / "store"), Calls(tmp_path, bad={"t1"})
    out = _prepare(tmp_path, objects, calls, ("t0", "t1"))
    assert calls.of("t1") == ["fetch", "check"], "no image discovery, no aenv/docker/registry call"
    assert calls.of("t0") == ["fetch", "check", "discover", "publish", "rewrite"]
    assert out["prepared"] == ["t0"] and not out["ok"]
    assert out["unqualified"][0]["task_id"] == "t1" and out["unqualified"][0]["error"].startswith("[A8] ")
    e = _host(objects, "t1")
    assert e["prepared"] is False and e["error"].startswith("[A8] main is privileged (fix: drop privileged)")
    assert e["commit"] == SHA["t1"]
    good = _host(objects, "t0")
    assert good["prepared"] is True and good["aenv_images"] == {"environment/main": "aenv/t0-main:abc"}
    assert good["digest"] and good["staged"].endswith("/stage/t0") and good["validation"] is None
    assert good["warnings"] == ["[A12] run.sh not declared"]


def test_a_compose_verifier_beside_a_single_image_agent_is_never_published(tmp_path):
    """A15 (the real standard check): a separate verifier's tests/docker-compose.yaml
    with no environment/docker-compose.yaml is unqualified before any image work."""
    from tests.test_sandbox_agentenv_standard import COMPOSE, make_task, separate_toml
    from yeto.sandbox import agentenv_standard as st

    objects, calls = DirObjects(tmp_path / "store"), Calls(tmp_path)

    def fetch(entry, stage_root, *, cache_root):
        calls._rec("fetch", entry.task_id)
        compose_env = None if entry.task_id == "t1" else COMPOSE
        task = make_task(stage_root / f"src-{entry.task_id}", toml=separate_toml(), compose=compose_env,
                         files={"tests/docker-compose.yaml": COMPOSE})
        return task.rename(stage_root / entry.task_id)

    def check(task_dir, **kw):
        calls._rec("check", task_dir.name)
        return st.check_task(task_dir, **kw)

    out = ao.prepare_gateway(_cfg(), _gw(), objects, stage_root=tmp_path / "stage", catalog=_entries("t0", "t1"),
                             **{**calls.kw(), "fetch": fetch, "check": check})
    assert calls.of("t1") == ["fetch", "check"], "no image discovery, no publish"
    assert out["prepared"] == ["t0"]
    assert out["unqualified"][0]["task_id"] == "t1" and out["unqualified"][0]["error"].startswith("[A15] ")


def test_a_discovery_error_stops_before_publish(tmp_path):
    objects, calls = DirObjects(tmp_path / "store"), Calls(tmp_path, discover_bad={"t0"})
    out = _prepare(tmp_path, objects, calls, ("t0",))
    assert calls.of("t0") == ["fetch", "check", "discover"]
    assert out["unqualified"][0]["error"].startswith("[A5] ")


def test_a_rerun_skips_the_tasks_prepared_at_their_commit(tmp_path):
    objects = DirObjects(tmp_path / "store")
    first = Calls(tmp_path, infra={"t2"})
    _prepare(tmp_path, objects, first, ("t0", "t1", "t2"))
    again = Calls(tmp_path)
    out = _prepare(tmp_path, objects, again, ("t0", "t1", "t2"))
    assert out["skipped"] == ["t0", "t1"] and out["prepared"] == ["t2"], "the infra failure is retried"
    assert again.of("t0") == [] and again.of("t1") == []
    # a new commit is prepared again, and the old verdict is dropped with the old digest
    ready_mod.merge_write(objects, KEY, "r1", tasks={"t0": {"hosts": {HK: {"validation": {"passed": True}}}}})
    moved = [CatalogEntry(task_id="t0", repo="https://git.example/t0.git", commit="f" * 40)]
    third = Calls(tmp_path)
    third.publish = lambda tid, d, n, w, **kw: {"environment/main": Published("aenv/t0-main:new", "sha256:new", "registry")}
    out = ao.prepare_gateway(_cfg(), _gw(), objects, stage_root=tmp_path / "stage", catalog=moved, **third.kw())
    assert out["prepared"] == ["t0"]
    e = _host(objects, "t0")
    assert e["commit"] == "f" * 40 and e["validation"] is None


def test_one_tasks_crash_does_not_stop_the_others(tmp_path):
    objects, calls = DirObjects(tmp_path / "store"), Calls(tmp_path, infra={"t1"}, crash={"t2"})
    out = _prepare(tmp_path, objects, calls, ("t0", "t1", "t2", "t3"))
    assert out["prepared"] == ["t0", "t3"]
    assert {r["task_id"]: r["error"] for r in out["infra"]} == {"t1": "gateway 502", "t2": "RuntimeError: boom"}
    assert _host(objects, "t2")["infra_error"] == "RuntimeError: boom"
    assert _host(objects, "t2")["error"] is None


def test_a_task_definition_error_from_publish_is_unqualified(tmp_path):
    objects, calls = DirObjects(tmp_path / "store"), Calls(tmp_path)

    def publish(tid, d, needs, w, expected_digests=None):
        raise TaskDefinitionError("B3", "no staging registry for archive images")

    calls.publish = publish
    out = _prepare(tmp_path, objects, calls, ("t0",))
    assert out["unqualified"] == [{"task_id": "t0", "error": "[B3] no staging registry for archive images"}]


def test_prepare_reports_each_task_and_its_time(tmp_path):
    """12.4: each task prepared says when it starts and ends (verdict, time, [k/n] of the
    catalog, skipped ones counted but not printed); the tasks still running are listed
    every progress_every_s; the summary is unchanged."""
    objects = DirObjects(tmp_path / "store")
    _prepare(tmp_path, objects, Calls(tmp_path), ("t0",))  # t0 is skipped by the next run
    calls = Calls(tmp_path, bad={"t2"}, infra={"t3"})
    inner = calls.publish

    def slow(tid, d, needs, w, expected_digests=None):
        if tid == "t1":
            time.sleep(0.3)
        return inner(tid, d, needs, w, expected_digests)

    calls.publish = slow
    lines: list[str] = []
    out = _prepare(tmp_path, objects, calls, ("t0", "t1", "t2", "t3"), progress=lines.append,
                   progress_every_s=0.1)
    assert out["skipped"] == ["t0"] and out["prepared"] == ["t1"]
    assert not any("/t0:" in ln for ln in lines)
    assert f"sandbox prepare {HK}/t1: started" in lines
    (done,) = [ln for ln in lines if ln.startswith(f"sandbox prepare {HK}/t1: prepared in ")]
    assert re.fullmatch(rf"sandbox prepare {HK}/t1: prepared in \d+ s \(1 image\) "
                        rf"\[fetch \d+\.\d s, publish \d+\.\d s\] \[\d/4\]", done)
    (bad,) = [ln for ln in lines if ln.startswith(f"sandbox prepare {HK}/t2: unqualified in ")]
    assert "[A8] main is privileged" in bad
    (infra,) = [ln for ln in lines if ln.startswith(f"sandbox prepare {HK}/t3: infra in ")]
    assert infra.endswith("gateway 502")
    # the skipped t0 is counted but not printed; tasks run in parallel, so the printed k's are
    # three distinct values of 1..4 in whatever order the tasks finish
    ks = [int(re.search(r"\[(\d)/4\]", ln).group(1)) for ln in lines if "/4]" in ln]
    assert len(ks) == 3 and len(set(ks)) == 3 and set(ks) <= {1, 2, 3, 4}
    assert any(ln.startswith(f"sandbox prepare {HK}: ") and "done; running: t1 0 min" in ln for ln in lines)


def test_prepare_times_fetch_publish_and_the_publishers_own_steps(tmp_path):
    """12.28: each task's line and the summary's ``timings`` split its seconds into fetch,
    publish and (from the publisher) the unpack, the import and what they queued for, so
    a slow prepare says which step and which limit it was. Only new JSON fields."""
    objects, calls = DirObjects(tmp_path / "store"), Calls(tmp_path, bad={"t1"})
    inner = calls.publish

    def slow(tid, d, needs, w, expected_digests=None):
        time.sleep(0.2)
        return inner(tid, d, needs, w, expected_digests)

    calls.publish = slow
    steps = {"t0": {"unpack_s": 7.0, "unpack_wait_s": 19.0, "import_s": 3.0, "import_wait_s": 0.01}}
    publisher = SimpleNamespace(publish=calls.publish, took=lambda tid: steps.pop(tid, {}))
    lines: list[str] = []
    out = ao.prepare_gateway(_cfg(), _gw(), objects, stage_root=tmp_path / "stage", catalog=_entries("t0", "t1"),
                             **{**calls.kw(), "publisher": publisher}, progress=lines.append)
    (done,) = [ln for ln in lines if "/t0: prepared" in ln]
    assert re.search(r"\[fetch \d+\.\d s, publish \d+\.\d s, unpack 7\.0 s, unpack wait 19\.0 s, "
                     r"import 3\.0 s\] \[\d/2\]", done), done  # the 0.01 s wait is left out
    t0 = out["timings"]["t0"]
    assert t0["publish_s"] >= 0.2 and t0["unpack_wait_s"] == 19.0 and t0["import_wait_s"] == 0.0
    assert t0["fetch_s"] >= 0.0 and set(out["timings"]) == {"t0", "t1"}
    (bad,) = [ln for ln in lines if "/t1: unqualified" in ln]
    assert re.search(r"\[fetch \d+\.\d s\] \[\d/2\]", bad), bad
    assert "publish_s" not in out["timings"]["t1"], "an unqualified task is never published"
    assert out["prepared"] == ["t0"] and out["unqualified"][0]["task_id"] == "t1"


def test_prepare_hands_the_publisher_the_gateways_archive_parallel(tmp_path, monkeypatch):
    """12.28: ``archive_parallel`` is a gateway key (default 1, raising it is the
    operator's call) and prepare's real publisher is built with it."""
    from yeto.sandbox import agentenv_publish
    from yeto.sandbox.envs import parse_envs

    cfg = parse_envs({"run": "r1", "agentenv_gateways": [
        {"name": "gw1", "api_url": "https://gw.example/api", "api_key_env": "GW1_KEY",
         "import_parallel": 2, "archive_parallel": 3}]})
    built: list[dict] = []

    class FakePublisher:
        def __init__(self, gateway, **kw):
            built.append(kw)

        def publish(self, task_id, task_dir, needs, workdir, expected_digests=None):
            return {}

    monkeypatch.setattr(agentenv_publish, "Publisher", FakePublisher)
    monkeypatch.setenv("GW1_KEY", "k")  # the real-publisher path checks the gateway key first
    calls = Calls(tmp_path)
    kw = {k: v for k, v in calls.kw().items() if k != "publisher"}
    out = ao.prepare_gateway(cfg, cfg.gateway("gw1"), DirObjects(tmp_path / "store"),
                             stage_root=tmp_path / "stage", catalog=_entries("t0"), **kw)
    assert built == [{"archive_parallel": 3}]
    assert out["prepared"] == ["t0"]


def test_prepare_refuses_while_another_holds_the_store_lock(tmp_path):
    objects, calls = DirObjects(tmp_path / "store"), Calls(tmp_path)
    objects.create(KEY + ".lock", json.dumps({"holder": "ctl-7:4242"}).encode())
    with pytest.raises(ao.GatewayLockedError, match="held by ctl-7:4242"):
        _prepare(tmp_path, objects, calls, ("t0",))
    assert calls.log == []
    with pytest.raises(ao.GatewayLockedError):
        ao.validate_gateway(_cfg(), _gw(), objects, trial=lambda *a: (1.0, None, False), lock=FakeLock)


def test_the_lock_is_released_after_prepare(tmp_path):
    objects, calls = DirObjects(tmp_path / "store"), Calls(tmp_path)
    _prepare(tmp_path, objects, calls, ("t0",))
    assert objects.read(KEY + ".lock") is None


def test_prepare_without_a_catalog_says_so(tmp_path):
    with pytest.raises(EnvsError, match="no task catalog"):
        ao.prepare_gateway(_cfg(), _gw(), DirObjects(tmp_path), stage_root=tmp_path / "s", lock=FakeLock)


def test_prepare_import_parallel_bounds_the_workers(tmp_path):
    objects, calls = DirObjects(tmp_path / "store"), Calls(tmp_path)
    live, peak, lk = [0], [0], threading.Lock()
    inner = calls.publish

    def publish(*a, **kw):
        with lk:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        import time
        time.sleep(0.05)
        with lk:
            live[0] -= 1
        return inner(*a)

    calls.publish = publish
    ao.prepare_gateway(_cfg(), _gw(import_parallel=2), objects, stage_root=tmp_path / "stage",
                       catalog=_entries("t0", "t1", "t2", "t3"), **calls.kw())
    assert peak[0] <= 2


# ----------------------------------------------------------------- validate


def _seed(objects, tid, **fields):
    entry = {"prepared": True, "error": None, "infra_error": None, "digest": f"sha256:{tid}",
             "staged": f"/stage/{tid}", "validation": None}
    entry.update(fields)
    ready_mod.merge_write(objects, KEY, "r1", tasks={tid: {"hosts": {HK: entry}}})


def test_validate_four_outcomes_written_back(tmp_path):
    objects = DirObjects(tmp_path)
    for t in ("ok", "orc", "nop", "infra", "defn"):
        _seed(objects, t)
    plan = {"ok": {"oracle": (1.0, None, False), "nop": (0.0, None, False)},
            "orc": {"oracle": (0.0, None, False), "nop": (0.0, None, False)},
            "nop": {"oracle": (1.0, None, False), "nop": (1.0, None, False)},
            "infra": {"oracle": (None, "AgentenvError: 503", False), "nop": (0.0, None, False)},
            "defn": {"oracle": (None, "ComposeDefinitionError: bind mount", True)}}
    seen = []

    def trial(task_dir, gateway, trials_dir, agent):
        seen.append((task_dir.name, agent))
        assert gateway.name == "gw1"
        return plan[task_dir.name][agent]

    out = ao.validate_gateway(_cfg(), _gw(), objects, trial=trial, lock=FakeLock)
    got = {r["task_id"]: (r["passed"], r["reason"]) for r in out["results"]}
    assert got == {"ok": (True, None), "orc": (False, "[C2] oracle_reward=0.0"),
                   "nop": (False, "[C3] nop_reward=1.0"), "infra": (None, "infra: AgentenvError: 503"),
                   "defn": (False, "[C1] ComposeDefinitionError: bind mount")}
    assert ("defn", "nop") not in seen, "a definition error does not run nop"
    assert out["passed"] == ["ok"]
    v = _host(objects, "ok")["validation"]
    assert v["passed"] is True and v["digest"] == "sha256:ok"
    # rerun: only the infra one (passed None) is checked again
    seen.clear()
    plan["infra"] = {"oracle": (1.0, None, False), "nop": (0.0, None, False)}
    out = ao.validate_gateway(_cfg(), _gw(), objects, trial=trial, lock=FakeLock)
    assert [r["task_id"] for r in out["results"]] == ["infra"]
    assert sorted(out["passed"]) == ["infra", "ok"]


def test_validate_skips_unprepared_and_rechecks_a_changed_digest(tmp_path):
    objects = DirObjects(tmp_path)
    _seed(objects, "a", prepared=False, error="[A8] privileged")
    _seed(objects, "b", infra_error="502", prepared=False)
    _seed(objects, "c", validation={"passed": True, "digest": "sha256:old"})
    _seed(objects, "d", validation={"passed": True, "digest": "sha256:d"})
    out = ao.validate_gateway(_cfg(), _gw(), objects, trial=lambda *a: (1.0 if a[3] == "oracle" else 0.0, None, False),
                              lock=FakeLock)
    assert [r["task_id"] for r in out["results"]] == ["c"]
    out = ao.validate_gateway(_cfg(), _gw(), objects, trial=lambda *a: (1.0 if a[3] == "oracle" else 0.0, None, False),
                              lock=FakeLock, force=True)
    assert [r["task_id"] for r in out["results"]] == ["c", "d"]


def test_agentenv_trial_classifies_with_a_fake_harness_and_no_model(tmp_path, monkeypatch):
    from yeto.rl.harness.harbor.agentenv_compose import ComposeDefinitionError

    monkeypatch.setenv("GW1_KEY", "k-secret")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))  # no stored aenv login
    for name in ("AGENTENV_API_URL", "AGENTENV_API_KEY", "AGENTENV_SANDBOX_URL"):
        monkeypatch.delenv(name, raising=False)
    task = tmp_path / "stage" / "t0"
    task.mkdir(parents=True)
    calls = []

    def harness_of(result):
        class H:
            async def run(self, item, endpoint):
                calls.append((item.task_id, item.agent, item.provider, endpoint))
                if isinstance(result, Exception):
                    raise result
                return result
        return lambda settings: (calls.append(settings.tasks_dir) or H())

    ok = SimpleNamespace(rewards={"reward": 1.0}, exception_type=None, exception_message="")
    assert ao.agentenv_trial(task, _gw(), tmp_path / "trials", "oracle", harness=harness_of(ok)) == (1.0, None, False)
    assert calls[0] == tmp_path / "stage"
    assert calls[1] == ("t0", "oracle", "agentenv", ao.NO_MODEL_ENDPOINT)
    import os
    assert os.environ["AGENTENV_API_URL"] == "https://gw.example/api" and os.environ["AGENTENV_API_KEY"] == "k-secret"
    failed = SimpleNamespace(rewards=None, exception_type="ComposeDefinitionError", exception_message="bad")
    r = ao.agentenv_trial(task, _gw(), tmp_path, "nop", harness=harness_of(failed))
    assert r[0] is None and r[2] is True
    r = ao.agentenv_trial(task, _gw(), tmp_path, "nop", harness=harness_of(ComposeDefinitionError("port clash")))
    assert r == (None, "ComposeDefinitionError: port clash", True)
    infra = SimpleNamespace(rewards=None, exception_type="AgentenvError", exception_message="503")
    assert ao.agentenv_trial(task, _gw(), tmp_path, "nop", harness=harness_of(infra))[2] is False
    monkeypatch.delenv("GW1_KEY")
    r = ao.agentenv_trial(task, _gw(), tmp_path, "nop", harness=harness_of(ok))
    assert r[0] is None and r[2] is False and "GW1_KEY is not set" in r[1] and "aenv auth login" in r[1]


# ------------------------------------------------------------------- status


def test_status_groups_by_item(tmp_path):
    objects = DirObjects(tmp_path)
    _seed(objects, "t0", validation={"passed": True, "digest": "sha256:t0"})
    _seed(objects, "t1", prepared=False, error="[A8] privileged", warnings=["[A12] run.sh"])
    _seed(objects, "t2", validation={"passed": False, "reason": "[C2] oracle_reward=0.0", "digest": "sha256:t2"})
    _seed(objects, "t3", validation={"passed": None, "reason": "infra: 503"})
    ready_mod.merge_write(objects, KEY, "r1", tasks={"t4": {"hosts": {HK: {"prepared": False, "infra_error": "x"}}},
                                                     "t5": {"hosts": {"agentenv:other": {"prepared": True}}}})
    catalog = [CatalogEntry(t, "r", "a" * 40) for t in ("t0", "t1", "t2", "t3", "t4", "t5", "t6")]
    out = ao.status_gateway(_cfg(), _gw(), objects, catalog=catalog)
    assert out["ready"] == ["t0"]
    assert out["unqualified"] == {"A8": ["t1"], "C2": ["t2"]}
    assert out["undetermined"] == ["t3", "t4"] and out["unprocessed"] == ["t5", "t6"]
    assert out["warnings"] == {"A12": ["t1"]}
    assert out["counts"] == {"ready": 1, "unqualified": 2, "undetermined": 2, "unprocessed": 2}
    no_catalog = ao.status_gateway(_cfg(), _gw(), objects)
    assert no_catalog["total"] == 5 and no_catalog["unprocessed"] == []


def test_item_of():
    assert ao.item_of("[A7] bind mount") == "A7" and ao.item_of("infra: x") is None and ao.item_of(None) is None


# ---------------------------------------------------------------------- CLI


def _parser():
    parser = argparse.ArgumentParser()
    sandbox_cli.add_parser(parser.add_subparsers(dest="command"))
    return parser


def test_cli_gateway_and_host_are_exclusive(tmp_path, monkeypatch, capsys):
    import yeto.sandbox.envs as envs_mod

    monkeypatch.setattr(envs_mod, "load_envs", lambda path, run=None: _cfg())
    args = _parser().parse_args(["sandbox", "status", "--envs", "e.json", "--store", str(tmp_path),
                                 "--gateway", "gw1", "--host", "h1"])
    assert sandbox_cli.main(args) == 2
    assert "exclusive" in capsys.readouterr().err
    args = _parser().parse_args(["sandbox", "status", "--envs", "e.json", "--store", str(tmp_path),
                                 "--gateway", "nope"])
    assert sandbox_cli.main(args) == 2
    assert "no agentenv gateway 'nope'" in capsys.readouterr().err
    args = _parser().parse_args(["sandbox", "status", "--envs", "e.json", "--store", str(tmp_path),
                                 "--catalog", "c.json"])
    assert sandbox_cli.main(args) == 2


def test_cli_status_and_validate_with_gateway(tmp_path, monkeypatch, capsys):
    import yeto.sandbox.envs as envs_mod

    monkeypatch.setattr(envs_mod, "load_envs", lambda path, run=None: _cfg())
    objects = DirObjects(tmp_path / "store")
    _seed(objects, "t0", validation={"passed": True, "digest": "sha256:t0"})
    _seed(objects, "t1", prepared=False, error="[A8] privileged")
    args = _parser().parse_args(["sandbox", "status", "--envs", "e.json", "--store", str(tmp_path / "store"),
                                 "--gateway", "gw1", "--json"])
    assert sandbox_cli.main(args) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["counts"]["ready"] == 1 and doc["unqualified"] == {"A8": ["t1"]}
    seen = {}

    def validate(cfg, gw, objects, **kw):
        seen.update(kw, gw=gw.name)
        return {"host": HK, "results": [{"task_id": "t0", "passed": True}], "passed": ["t0"]}

    monkeypatch.setattr(ao, "validate_gateway", validate)
    out = tmp_path / "passed.txt"
    args = _parser().parse_args(["sandbox", "validate", "--envs", "e.json", "--store", str(tmp_path / "store"),
                                 "--gateway", "gw1", "--task", "t0", "--out", str(out)])
    assert sandbox_cli.main(args) == 0
    assert seen["gw"] == "gw1" and seen["only"] == ["t0"] and out.read_text() == "t0\n"


def test_cli_prepare_with_gateway_passes_the_catalog(tmp_path, monkeypatch, capsys):
    import yeto.sandbox.envs as envs_mod

    monkeypatch.setattr(envs_mod, "load_envs", lambda path, run=None: _cfg())
    monkeypatch.setenv("YETO_SANDBOX_DIR", str(tmp_path / "state"))
    seen = {}

    def prepare(cfg, gw, objects, **kw):
        seen.update(kw)
        return {"host": HK, "total": 1, "prepared": [], "skipped": [], "infra": [],
                "unqualified": [{"task_id": "t1", "error": "[A8] privileged"}], "ok": False}

    monkeypatch.setattr(ao, "prepare_gateway", prepare)
    args = _parser().parse_args(["sandbox", "prepare", "--envs", "e.json", "--store", str(tmp_path / "store"),
                                 "--gateway", "gw1", "--catalog", str(tmp_path / "cat.json")])
    assert sandbox_cli.main(args) == 1
    assert seen["catalog"] == tmp_path / "cat.json"
    assert seen["stage_root"] == tmp_path / "state" / "r1" / "agentenv" / "gw1" / "stage"
    assert "UNQUALIFIED t1: [A8] privileged" in capsys.readouterr().out


def test_cli_check_json_and_exit_code(tmp_path, monkeypatch, capsys):
    good, bad = tmp_path / "good", tmp_path / "bad"

    def check(task_dir, **_):
        return [Finding("A8", "error", "main is privileged", "drop it")] if task_dir.name == "bad" else []

    monkeypatch.setattr(sandbox_cli, "_check_task", lambda: check)
    args = _parser().parse_args(["sandbox", "check", str(good), "--json"])
    assert sandbox_cli.main(args) == 0
    assert json.loads(capsys.readouterr().out) == {"ok": True, "tasks": [{"dir": str(good), "findings": [],
                                                                          "ok": True}]}
    args = _parser().parse_args(["sandbox", "check", str(good), str(bad)])
    assert sandbox_cli.main(args) == 1
    text = capsys.readouterr().out
    assert f"{bad}: NOT QUALIFIED (1 errors, 0 warnings)" in text and "ERROR [A8] main is privileged" in text
    assert "fix: drop it" in text


def test_cli_check_help_lists_the_items_or_degrades(monkeypatch, capsys):
    import sys
    import types

    fake = types.ModuleType("yeto.sandbox.agentenv_standard")
    fake.format_items_help = lambda: "  A1  task files exist\n  C4  no microVM left behind"
    monkeypatch.setitem(sys.modules, "yeto.sandbox.agentenv_standard", fake)
    with pytest.raises(SystemExit):
        _parser().parse_args(["sandbox", "check", "--help"])
    out = capsys.readouterr().out
    assert "A1  task files exist" in out and "C4  no microVM left behind" in out
    broken = types.ModuleType("yeto.sandbox.agentenv_standard")
    monkeypatch.setitem(sys.modules, "yeto.sandbox.agentenv_standard", broken)
    parser = _parser()  # no format_items_help: the CLI still builds
    assert parser.parse_args(["sandbox", "check", "x"]).task_dirs == ["x"]


def test_the_cli_store_of_a_gateway_holds_the_store_lock(tmp_path):
    # The dispenser's DirObjects has no list(); the gateway path must open the full store.
    from yeto.sandbox.store_lock import StoreLock

    objects = sandbox_cli._gateway_objects(str(tmp_path / "store"))
    first = StoreLock(objects, "sandbox/ready.json.lock", holder="a", lease_s=60)
    second = StoreLock(objects, "sandbox/ready.json.lock", holder="b", lease_s=60)
    assert first.acquire() and not second.acquire()
    first.release()
    assert second.acquire()


def test_a_warning_both_the_check_and_discovery_raise_is_recorded_once(tmp_path):
    objects, calls = DirObjects(tmp_path / "store"), Calls(tmp_path)

    def discover(task_dir):
        return ([ImageNeed(scope="environment", service="main", kind="registry", ref="x:1")],
                [Finding("A12", "warning", "same thing, other words")])

    calls.discover = discover
    _prepare(tmp_path, objects, calls, ("t0",))
    assert [w for w in _host(objects, "t0")["warnings"] if w.startswith("[A12]")] == ["[A12] run.sh not declared"]


def test_holder_dead_only_for_a_gone_process_of_this_host(monkeypatch):
    import os
    import socket

    host = socket.gethostname()
    assert not ao.holder_dead({"holder": f"{host}:{os.getpid()}"})
    assert not ao.holder_dead({"holder": "another-host:1"})
    assert not ao.holder_dead({"holder": "garbage"})

    def gone(pid, sig):
        raise ProcessLookupError

    monkeypatch.setattr(os, "kill", gone)
    assert ao.holder_dead({"holder": f"{host}:4242"})


def test_prepare_marks_the_staged_copy_with_its_digest(tmp_path):
    from yeto.sandbox.agentenv_types import STAGED_MARKER

    objects, calls = DirObjects(tmp_path / "store"), Calls(tmp_path, bad={"t1"})
    _prepare(tmp_path, objects, calls, ("t0", "t1"))
    marker = json.loads((tmp_path / "stage" / "t0" / STAGED_MARKER).read_text())
    assert marker == {"task_id": "t0", "host": HK, "digest": _host(objects, "t0")["digest"],
                      "commit": _host(objects, "t0")["commit"]}
    assert not (tmp_path / "stage" / "t1" / STAGED_MARKER).exists()  # unqualified: no marker


def test_a_rerun_marks_a_copy_staged_before_markers(tmp_path):
    from yeto.sandbox.agentenv_types import STAGED_MARKER

    objects, calls = DirObjects(tmp_path / "store"), Calls(tmp_path)
    _prepare(tmp_path, objects, calls, ("t0",))
    marker = tmp_path / "stage" / "t0" / STAGED_MARKER
    before = marker.read_text()
    marker.unlink()
    out = _prepare(tmp_path, objects, calls, ("t0",))
    assert out["skipped"] == ["t0"] and marker.read_text() == before


# ------------------------------------------------- task commit changes at the same image digest


def _validate_ok(objects, outcome):
    """validate_gateway with oracle / nop per task id from ``outcome`` (True: passes)."""
    def trial(task_dir, gateway, trials_dir, agent):
        good = outcome[task_dir.name]
        return (1.0 if good else 0.0) if agent == "oracle" else 0.0, None, False

    return ao.validate_gateway(_cfg(), _gw(), objects, trial=trial, lock=FakeLock)


def _prepare_at(tmp_path, objects, calls, commit):
    entries = [CatalogEntry(task_id="t0", repo="https://git.example/t0.git", commit=commit)]
    return ao.prepare_gateway(_cfg(), _gw(), objects, stage_root=tmp_path / "stage", catalog=entries, **calls.kw())


@pytest.mark.parametrize("before,after", [(True, False), (False, True)], ids=["good-to-bad", "bad-to-good"])
def test_a_new_task_commit_on_the_same_images_voids_the_verdict_and_is_checked_again(tmp_path, before, after):
    """The task files change at a new commit while every image stays (same digest): the
    verdict of the old commit no longer holds, in either direction. prepare voids it,
    validate checks the task again, and only the new verdict decides readiness."""
    from yeto.sandbox.gate import GatewayView

    objects, calls = DirObjects(tmp_path / "store"), Calls(tmp_path)
    old, new = "a" * 40, "b" * 40
    _prepare_at(tmp_path, objects, calls, old)
    _validate_ok(objects, {"t0": before})
    digest = _host(objects, "t0")["digest"]
    assert _host(objects, "t0")["validation"]["commit"] == old
    doc = ready_mod.read_manifest(objects, KEY)
    assert ready_mod.ready_for_dispatch(doc, HK, "t0") is before
    out = _prepare_at(tmp_path, objects, calls, new)
    entry = _host(objects, "t0")
    assert out["prepared"] == ["t0"] and entry["digest"] == digest and entry["commit"] == new
    assert entry["validation"] is None  # the old commit's verdict is gone
    view = GatewayView(ready_mod.read_manifest(objects, KEY), HK, tasks_dir=tmp_path / "stage")
    assert view.classify("t0")[0] == "pending" and view.pending_reason("t0") == "not_validated"
    checked = _validate_ok(objects, {"t0": after})
    assert [r["task_id"] for r in checked["results"]] == ["t0"]  # not skipped as already judged
    doc = ready_mod.read_manifest(objects, KEY)
    assert doc["tasks"]["t0"]["hosts"][HK]["validation"]["commit"] == new
    assert ready_mod.ready_for_dispatch(doc, HK, "t0") is after
    view = GatewayView(doc, HK, tasks_dir=tmp_path / "stage")
    assert view.classify("t0")[0] == ("ready" if after else "failed")


@pytest.mark.parametrize("before", [True, False], ids=["passed", "failed"])
def test_a_verdict_of_another_commit_left_in_the_manifest_does_not_decide(tmp_path, before):
    """A manifest written by older code kept the verdict of the previous commit: the gate
    neither dispenses a task that passed there nor drops one that failed there."""
    from yeto.sandbox.gate import GatewayView

    objects = DirObjects(tmp_path)
    _seed(objects, "t0", commit="b" * 40,
          validation={"passed": before, "digest": "sha256:t0", "commit": "a" * 40, "reason": "[C2] oracle_reward=0.0"})
    _seed(objects, "t1", commit="b" * 40, validation={"passed": True, "digest": "sha256:t1"})  # no commit kept
    doc = ready_mod.read_manifest(objects, KEY)
    view = GatewayView(doc, HK)
    for tid in ("t0", "t1"):
        assert not ready_mod.ready_for_dispatch(doc, HK, tid)
        assert view.classify(tid)[0] == "pending" and view.pending_reason(tid) == "validation_stale"
    assert ao.status_gateway(_cfg(), _gw(), objects)["counts"] == {
        "ready": 0, "unqualified": 0, "undetermined": 2, "unprocessed": 0}
    out = ao.validate_gateway(_cfg(), _gw(), objects, trial=lambda *a: (1.0 if a[3] == "oracle" else 0.0, None, False),
                              lock=FakeLock)
    assert [r["task_id"] for r in out["results"]] == ["t0", "t1"] and out["skipped_cached"] == []


def test_the_staged_copy_of_another_commit_is_not_dispensed(tmp_path):
    """The sampler's staged copy carries the commit prepare staged; a copy of another
    commit than the manifest's is held back (commit_mismatch), a legacy marker without a
    commit is judged on its digest as before."""
    from yeto.sandbox.agentenv_types import STAGED_MARKER
    from yeto.sandbox.gate import GatewayView

    objects = DirObjects(tmp_path / "store")
    _seed(objects, "t0", commit="b" * 40, validation={"passed": True, "digest": "sha256:t0", "commit": "b" * 40})
    doc = ready_mod.read_manifest(objects, KEY)
    copy = tmp_path / "tasks" / "t0"
    copy.mkdir(parents=True)
    marker = copy / STAGED_MARKER
    marker.write_text(json.dumps({"task_id": "t0", "host": HK, "digest": "sha256:t0", "commit": "a" * 40}))
    view = GatewayView(doc, HK, tasks_dir=tmp_path / "tasks")
    assert view.classify("t0")[0] == "pending" and view.pending_reason("t0") == "commit_mismatch"
    marker.write_text(json.dumps({"task_id": "t0", "host": HK, "digest": "sha256:t0", "commit": "b" * 40}))
    assert GatewayView(doc, HK, tasks_dir=tmp_path / "tasks").classify("t0")[0] == "ready"
    marker.write_text(json.dumps({"task_id": "t0", "host": HK, "digest": "sha256:t0"}))  # before commits were kept
    assert GatewayView(doc, HK, tasks_dir=tmp_path / "tasks").classify("t0")[0] == "ready"


def test_validate_names_every_task_it_skips_with_the_verdict_it_keeps(tmp_path, caplog, capsys, monkeypatch):
    """Without --force a task whose verdict is current is skipped: each one is logged with
    that verdict (and the failure's item code) and counted, so a task still unqualified is
    never skipped silently (validate printed only the ready-list count before)."""
    objects = DirObjects(tmp_path)
    _seed(objects, "ok", validation={"passed": True, "digest": "sha256:ok"})
    _seed(objects, "bad", validation={"passed": False, "digest": "sha256:bad", "reason": "[C1] web is unhealthy"})
    _seed(objects, "new")
    with caplog.at_level("WARNING", logger=ao.logger.name):
        out = ao.validate_gateway(_cfg(), _gw(), objects, trial=lambda *a: (1.0 if a[3] == "oracle" else 0.0, None, False),
                                  lock=FakeLock)
    assert [r["task_id"] for r in out["results"]] == ["new"]
    assert out["skipped_cached"] == [
        {"task_id": "bad", "passed": False, "reason": "[C1] web is unhealthy", "item": "C1"},
        {"task_id": "ok", "passed": True, "reason": None, "item": None}]
    assert out["skipped_cached_failed"] == 1
    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert f"{HK}/bad: skipped" in logged and "passed=False [C1] [C1] web is unhealthy" in logged
    assert f"{HK}/ok: skipped" in logged and "passed=True" in logged
    brief = sandbox_cli._brief_gateway("validate", out)
    assert f"{HK}/bad: skipped (verdict current; --force checks again) passed=False [C1]" in brief
    assert "  skipped_cached: 2, of them failed 1" in brief.splitlines()


def test_a_holder_with_another_boot_id_is_never_judged_dead_from_here(monkeypatch):
    """Task 11.13: two containers or VMs with one host name: the holder names its boot id and
    PID namespace; only the same machine and namespace may judge its pid gone."""
    import os
    import socket

    host = socket.gethostname()
    monkeypatch.setattr(ao, "_boot_id", lambda: "boot-a")
    assert ao._holder() == f"{host}:{os.getpid()}:boot-a"
    monkeypatch.setattr(ao.os, "kill", lambda pid, sig: (_ for _ in ()).throw(ProcessLookupError()))
    assert ao.holder_dead({"holder": f"{host}:4242:boot-a"})  # this machine, the pid is gone
    assert not ao.holder_dead({"holder": f"{host}:4242:boot-b"})  # another machine of the same name
    assert ao.holder_dead({"holder": f"{host}:4242"})  # a holder of earlier code: judged as before


def test_a_lock_lost_to_another_holder_stops_the_manifest_writes(monkeypatch):
    """renew() False (a taker created a later generation): the next manifest write is refused."""
    import threading

    class Lost:
        lease_s = 3.0
        renewed = threading.Event()

        def acquire(self):
            return True

        def renew(self):
            Lost.renewed.set()
            return False

        def release(self):
            pass

        def current(self):
            return {"holder": "other-host:7:boot-x"}

    cfg = SimpleNamespace(ready_key="sandbox/ready.json")
    with ao._Held(cfg, object(), lambda objects, key, holder: Lost(), "prepare") as held:
        held.check()  # still held
        assert Lost.renewed.wait(5)
        held._thread.join(5)
        assert held.lost.is_set()
        with pytest.raises(ao.GatewayLockedError, match="taken over by other-host:7:boot-x"):
            held.check()


# ------------------------------------------------- 11.20: status commits, validate scope, timeout, owner


def test_status_shows_each_task_commit_in_the_brief_and_the_json(tmp_path):
    objects = DirObjects(tmp_path)
    _seed(objects, "t0", commit="a" * 40, validation={"passed": True, "digest": "sha256:t0", "commit": "a" * 40})
    _seed(objects, "t1", commit="b" * 40, validation={"passed": True, "digest": "sha256:t1", "commit": "c" * 40})
    report = ao.status_gateway(_cfg(), _gw(), objects)
    assert report["tasks"]["t0"] == {"commit": "a" * 40, "digest": "sha256:t0", "validated_commit": "a" * 40}
    assert report["tasks"]["t1"]["validated_commit"] == "c" * 40
    brief = sandbox_cli._brief_gateway("status", report)
    assert f"commits 2: t0@{'a' * 12} t1@{'b' * 12}" in brief
    assert "verdict of another commit 1: t1" in brief


def _catalog_entries(*ids):
    return [CatalogEntry(task_id=t, repo=f"https://git.example/{t}.git", commit="a" * 40) for t in ids]


def test_validate_checks_only_the_catalog_unless_asked_for_the_whole_manifest(tmp_path):
    objects = DirObjects(tmp_path)
    for tid in ("in1", "in2", "old1", "old2"):
        _seed(objects, tid)
    ok = lambda *a: (1.0 if a[3] == "oracle" else 0.0, None, False)  # noqa: E731
    out = ao.validate_gateway(_cfg(), _gw(), objects, trial=ok, lock=FakeLock, catalog=_catalog_entries("in1", "in2"))
    assert [r["task_id"] for r in out["results"]] == ["in1", "in2"]
    assert out["scope"] == {"kind": "catalog", "all_manifest": False, "outside_catalog": ["old1", "old2"],
                            "tasks": 2}
    brief = sandbox_cli._brief_gateway("validate", out)
    assert "scope: catalog (2 task(s)); 2 manifest task(s) outside the catalog not checked (--all-manifest" in brief
    out = ao.validate_gateway(_cfg(), _gw(), objects, trial=ok, lock=FakeLock, catalog=_catalog_entries("in1"),
                              all_manifest=True)
    assert [r["task_id"] for r in out["results"]] == ["old1", "old2"]  # in1/in2 are current now
    assert out["scope"]["kind"] == "manifest" and out["scope"]["tasks"] == 4
    out = ao.validate_gateway(_cfg(), _gw(), objects, trial=ok, lock=FakeLock, catalog=_catalog_entries("in1"),
                              only=["old1"], force=True)
    assert [r["task_id"] for r in out["results"]] == ["old1"] and out["scope"]["kind"] == "task"


def test_a_task_past_its_time_limit_is_infra_and_the_others_go_on(tmp_path):
    import threading as th

    objects = DirObjects(tmp_path)
    _seed(objects, "stuck")
    _seed(objects, "fine")
    gate = th.Event()

    def trial(task_dir, gateway, trials_dir, agent):
        if task_dir.name == "stuck":
            gate.wait(10)  # rembg-like: never returns within the limit
        return (1.0 if agent == "oracle" else 0.0), None, False

    try:
        began = time.monotonic()
        out = ao.validate_gateway(_cfg(), _gw(), objects, trial=trial, lock=FakeLock, task_timeout_s=0.3)
        assert time.monotonic() - began < 5
    finally:
        gate.set()
    got = {r["task_id"]: r for r in out["results"]}
    assert got["fine"]["passed"] is True
    assert got["stuck"]["passed"] is None and got["stuck"]["timed_out"] is True
    assert got["stuck"]["reason"].startswith("infra: task_timeout")
    assert out["timed_out"] == ["stuck"]
    assert "timed out (infra, task_timeout): stuck" in sandbox_cli._brief_gateway("validate", out)
    assert "(--task-timeout-s 0.3 s)" in got["stuck"]["reason"]
    assert got["stuck"]["elapsed_s"] < 5 and set(got["stuck"]["trial_s"]) == {"oracle"}


HC = "HealthcheckError: Healthcheck failed after 120 consecutive retries: test -f /workspace/.target-ready"


def test_the_same_healthcheck_failure_in_oracle_and_nop_is_the_tasks(tmp_path):
    """12-07 (907): the oracle and the nop trial, each a fresh microVM, failed the same
    healthcheck. That is the task's (C1, not retried), not infra; a healthcheck error
    that is not Harbor's ran-out-of-retries (so the nop still runs) failing differently,
    or only once, stays infra."""
    objects = DirObjects(tmp_path)
    for tid in ("hc", "hc_once", "hc_other"):
        _seed(objects, tid)
    other = "HealthcheckError: probe exec failed: test -f /workspace/.target-ready"

    def trial(task_dir, gateway, trials_dir, agent):
        tid = task_dir.name
        if tid == "hc" or (tid == "hc_once" and agent == "oracle"):
            return None, other, False
        if tid == "hc_other":
            return None, other if agent == "oracle" else other.replace(".target-ready", ".other"), False
        return 0.0, None, False

    out = ao.validate_gateway(_cfg(), _gw(), objects, trial=trial, lock=FakeLock)
    got = {r["task_id"]: r for r in out["results"]}
    assert got["hc"]["passed"] is False and ao.item_of(got["hc"]["reason"]) == "C1"
    assert "failed the same healthcheck (a task problem, not retried)" in got["hc"]["reason"]
    assert "test -f /workspace/.target-ready" in got["hc"]["reason"] and "Hint:" in got["hc"]["reason"]
    assert got["hc_once"]["passed"] is None and got["hc_other"]["passed"] is None
    status = ao.status_gateway(_cfg(), _gw(), objects)
    assert status["unqualified"] == {"C1": ["hc"]}
    assert ao.deterministic_healthcheck({"oracle": HC, "nop": "  " + HC}) == HC
    assert ao.deterministic_healthcheck({"oracle": HC, "nop": None}) is None


def test_validate_reports_each_task_and_its_time(tmp_path):
    """Each task says when it starts and ends (with its time, and each trial's); the
    tasks still running are listed every progress_every_s; the brief shows the times."""
    objects = DirObjects(tmp_path)
    _seed(objects, "slow")
    _seed(objects, "quick")

    def trial(task_dir, gateway, trials_dir, agent):
        if task_dir.name == "slow":
            time.sleep(0.3)
        return (1.0 if agent == "oracle" else 0.0), None, False

    lines: list[str] = []
    out = ao.validate_gateway(_cfg(), _gw(validate_parallel=2), objects, trial=trial, lock=FakeLock,
                              progress=lines.append, progress_every_s=0.2)
    got = {r["task_id"]: r for r in out["results"]}
    assert got["slow"]["elapsed_s"] >= 0.6 and got["slow"]["trial_s"]["oracle"] >= 0.3
    assert set(got["quick"]["trial_s"]) == {"oracle", "nop"}
    assert f"sandbox validate {HK}/slow: started" in lines
    done = [ln for ln in lines if ln.startswith(f"sandbox validate {HK}/slow: passed=True in ")]
    assert len(done) == 1 and "(oracle 0 s, nop 0 s) [2/2]" in done[0]
    assert any(ln.startswith(f"sandbox validate {HK}: 1/2 done; running: slow ") for ln in lines)
    brief = sandbox_cli._brief_gateway("validate", out)
    assert f"{HK}/slow: passed=True oracle=1.0 nop=0.0 1s" in brief or f"{HK}/slow: passed=True oracle=1.0 nop=0.0 0s" in brief


def test_validate_labels_its_microvms_and_releases_them_on_sigterm(tmp_path):
    """Every microVM a validate run creates names its owner (run, validate-<gateway>, an
    id of the run); SIGTERM releases exactly those at once and stops the run."""
    import os as _os
    import signal as _signal

    from yeto.rl.harness.harbor.agentenv_labels import owner_metadata

    objects = DirObjects(tmp_path)
    _seed(objects, "t0")
    seen, released = [], []
    released_now = threading.Event()

    def trial(task_dir, gateway, trials_dir, agent):
        seen.append((agent, owner_metadata()))  # what a create would carry
        _os.kill(_os.getpid(), _signal.SIGTERM)
        released_now.wait(10)  # the oracle trial is still running when the run is interrupted
        return 1.0, None, False

    def release(*owner):
        released.append(owner)
        released_now.set()
        return ["sb_9"], 1

    before = _signal.getsignal(_signal.SIGTERM)
    with pytest.raises(ao.ValidateInterrupted) as stop:
        ao.validate_gateway(_cfg(), _gw(), objects, trial=trial, lock=FakeLock,
                            release=release)
    assert stop.value.signum == _signal.SIGTERM and stop.value.released == (["sb_9"], 1)
    time.sleep(0.3)  # the running oracle trial returns; its nop trial must never start
    ((agent, meta),) = seen
    assert agent == "oracle"
    assert meta["yeto_run"] == "r1" and meta["yeto_shard"] == "validate-gw1" and meta["yeto_inc"].startswith("v")
    assert released == [(meta["yeto_run"], meta["yeto_shard"], meta["yeto_inc"])]
    assert _signal.getsignal(_signal.SIGTERM) is before  # the handler is restored
    assert "YETO_SANDBOX_SHARD" not in _os.environ or _os.environ["YETO_SANDBOX_SHARD"] != "validate-gw1"


def test_validate_releases_what_a_timed_out_trial_left_when_it_ends(tmp_path):
    objects = DirObjects(tmp_path)
    _seed(objects, "t0")
    released = []
    out = ao.validate_gateway(_cfg(), _gw(), objects, lock=FakeLock,
                              trial=lambda *a: ((1.0 if a[3] == "oracle" else 0.0), None, False),
                              release=lambda *owner: released.append(owner) or ([], 0))
    assert len(released) == 1 and released[0][1] == "validate-gw1"
    assert out["released"] == {"deleted": [], "found": 0} and out["owner"]["shard"] == "validate-gw1"


# 12.16 ------------------------------------------------------------------------------


def test_an_oracle_healthcheck_that_ran_out_of_retries_is_judged_without_a_nop(tmp_path):
    """12-07 (907): the oracle's and the nop's healthcheck each took ~11 minutes to run out
    of retries. Harbor's ran-out-of-retries is the task's: C1 at once, no nop trial."""
    objects = DirObjects(tmp_path)
    _seed(objects, "hc")
    _seed(objects, "fine")
    runs = []

    def trial(task_dir, gateway, trials_dir, agent):
        runs.append((task_dir.name, agent))
        if task_dir.name == "hc":
            return None, HC, False
        return (1.0 if agent == "oracle" else 0.0), None, False

    out = ao.validate_gateway(_cfg(), _gw(), objects, trial=trial, lock=FakeLock)
    got = {r["task_id"]: r for r in out["results"]}
    assert ("hc", "nop") not in runs and ("hc", "oracle") in runs
    assert got["hc"]["passed"] is False and ao.item_of(got["hc"]["reason"]) == "C1"
    assert "healthcheck never passed" in got["hc"]["reason"] and "nop trial was not run" in got["hc"]["reason"]
    assert "Hint:" in got["hc"]["reason"] and set(got["hc"]["trial_s"]) == {"oracle"}
    assert got["fine"]["passed"] is True
    assert ao.status_gateway(_cfg(), _gw(), objects)["unqualified"] == {"C1": ["hc"]}


@pytest.mark.parametrize("error,definite", [
    (("ComposeInfraError: x: `aenv compose build` failed (1) for services web; ... "
      "process \"/bin/sh -c make\" did not complete successfully: exit code: 2"), True),
    (("ComposeInfraError: x: `aenv compose build` failed (1) for services web; Created image build b1 "
      "Preparing image builder... Building image... Error: HTTP error: 409 Conflict"), False),
    ("ComposeInfraError: x: `aenv compose build` failed (1) for services web; something new", False),
    ("AgentenvError: sandbox create failed: HTTP 503", False),
    (None, False),
])
def test_an_oracle_build_failure_is_judged_at_once_only_when_it_is_the_tasks(error, definite):
    assert (ao.definite_trial_failure(error) is not None) is definite


def test_a_definite_oracle_build_failure_skips_the_nop(tmp_path):
    objects = DirObjects(tmp_path)
    _seed(objects, "b")
    runs = []
    err = ("ComposeInfraError: x: `aenv compose build` failed (1) for services web; "
           "ERROR: failed to solve: dockerfile parse error on line 3: unknown instruction: RUNN")

    def trial(task_dir, gateway, trials_dir, agent):
        runs.append(agent)
        return None, err, False

    got = ao.validate_gateway(_cfg(), _gw(), objects, trial=trial, lock=FakeLock)["results"][0]
    assert runs == ["oracle"] and got["passed"] is False and got["reason"].startswith("[C1] the oracle trial's compose")


# 12.15 ------------------------------------------------------------------------------


def test_the_default_task_limit_is_600_s_or_the_tasks_healthcheck_plus_a_margin(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "task.toml").write_text("[environment]\ndocker_image = 'x:1'\n")
    assert ao.DEFAULT_VALIDATE_TASK_TIMEOUT_S == 600.0
    assert ao.task_limit_s(plain, None) == 600.0
    assert ao.task_limit_s(tmp_path / "missing", None) == 600.0
    slow = tmp_path / "slow"  # 907-like: 120 retries 5 s apart
    slow.mkdir()
    (slow / "task.toml").write_text("[environment.healthcheck]\ncommand = 'test -f /x'\ninterval_sec = 5\n"
                                    "retries = 120\nstart_period_sec = 30\n")
    assert ao.healthcheck_budget_s(slow) == 30 + 120 * 6
    assert ao.task_limit_s(slow, None) == 30 + 120 * 6 + ao.HEALTHCHECK_MARGIN_S
    quick = tmp_path / "quick"
    quick.mkdir()
    (quick / "task.toml").write_text("[environment.healthcheck]\ncommand = 'true'\n")  # Harbor defaults
    assert ao.healthcheck_budget_s(quick) == 3 * 6 and ao.task_limit_s(quick, None) == 600.0
    assert ao.task_limit_s(slow, 120.0) == 120.0, "an explicit --task-timeout-s is the limit as given"


def test_validate_without_a_limit_uses_each_tasks_own(tmp_path, monkeypatch):
    objects = DirObjects(tmp_path)
    _seed(objects, "t0")
    seen = []
    real = ao._bounded
    monkeypatch.setattr(ao, "_bounded", lambda call, timeout_s, agent, limit_s=0.0, abandoned=None:
                        seen.append(limit_s) or real(call, timeout_s, agent, limit_s, abandoned))
    ao.validate_gateway(_cfg(), _gw(), objects, lock=FakeLock,
                        trial=lambda *a: ((1.0 if a[3] == "oracle" else 0.0), None, False))
    assert seen == [600.0, 600.0]


def test_the_cli_validate_passes_no_limit_unless_given(tmp_path, monkeypatch, capsys):
    import yeto.sandbox.envs as envs_mod

    monkeypatch.setattr(envs_mod, "load_envs", lambda path, run=None: _cfg())
    monkeypatch.setenv("YETO_SANDBOX_DIR", str(tmp_path / "state"))
    got = []
    report = {"gateway": "gw1", "host": HK, "checked": 0, "results": [], "passed": [], "skipped_cached": [],
              "skipped_cached_failed": 0, "scope": {"kind": "manifest", "tasks": 0, "outside_catalog": []},
              "timed_out": [], "released": None}
    monkeypatch.setattr(ao, "validate_gateway", lambda cfg, gw, objects, **kw: got.append(kw["task_timeout_s"])
                        or report)
    base = ["sandbox", "validate", "--envs", "e.json", "--store", str(tmp_path / "store"), "--gateway", "gw1"]
    for extra in ([], ["--task-timeout-s", "900"]):
        args = _parser().parse_args(base + extra)
        sandbox_cli.main(args)
    assert got == [None, 900.0]


# 12.13 ------------------------------------------------------------------------------


def test_a_timed_out_trial_is_cancelled_and_cleaned_up_before_validate_returns(tmp_path):
    """12-07: a timed-out trial's teardown ran in the interpreter's shutdown ("cannot schedule
    new futures after interpreter shutdown", a misleading "delete failed"). It is cancelled at
    the limit and its teardown (the microVM delete) is done before validate returns."""
    import asyncio

    objects = DirObjects(tmp_path)
    _seed(objects, "stuck")
    cleaned = []

    async def stuck_trial():
        try:
            await asyncio.sleep(30)
        finally:
            await asyncio.to_thread(cleaned.append, "deleted")  # needs a live executor

    def trial(task_dir, gateway, trials_dir, agent):
        return asyncio.run(ao._cancellable(stuck_trial()))

    began = time.monotonic()
    out = ao.validate_gateway(_cfg(), _gw(), objects, trial=trial, lock=FakeLock, task_timeout_s=0.3)
    assert time.monotonic() - began < 10
    assert cleaned == ["deleted"], "the trial's teardown ran before validate returned"
    assert out["timed_out"] == ["stuck"]
    assert not ao._TRIALS


def test_join_abandoned_is_bounded():
    import threading as th

    gate = th.Event()
    t = th.Thread(target=gate.wait, args=(5,), daemon=True)
    t.start()
    began = time.monotonic()
    assert ao._join_abandoned([t], 0.2) == 1 and time.monotonic() - began < 2
    gate.set()
    t.join(2)
    assert ao._join_abandoned([t], 0.2) == 0
