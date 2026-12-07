"""A12 stops a separate verifier's task before publishing, unqualified tasks are skipped at the
same commit, and ``yeto sandbox problems`` lists the task-definition problems (fakes only)."""

from __future__ import annotations

import json

from tests.test_sandbox_agentenv_ops import (
    HK,
    SHA,
    Calls,
    FakeLock,
    _cfg,
    _entries,
    _gw,
    _host,
    _parser,
    _prepare,
    _seed,
)
from tests.test_sandbox_agentenv_standard import READS_RUN_SH, TOML, make_task, separate_toml
from yeto.rl.engine.store_dispense import DirObjects
from yeto.sandbox import agentenv_ops as ao
from yeto.sandbox import agentenv_problems as ap
from yeto.sandbox import agentenv_standard as st
from yeto.sandbox import cli as sandbox_cli
from yeto.sandbox.agentenv_types import CatalogEntry

ONLY_FLAG = 'artifacts = ["/flag"]\n'
WITH_RUN_SH = 'artifacts = ["/flag", "/workspace/run.sh"]\n'


def _real_check(calls, tomls):
    """fetch writes the task of ``tomls[task_id]`` (test.sh reads /workspace/run.sh); check is the real one."""

    def fetch(entry, stage_root, *, cache_root):
        calls._rec("fetch", entry.task_id)
        task = make_task(stage_root / f"src-{entry.task_id}", toml=tomls[entry.task_id],
                         files={"tests/test.sh": READS_RUN_SH})
        target = stage_root / entry.task_id
        if target.exists():
            import shutil

            shutil.rmtree(target)
        return task.rename(target)

    def check(task_dir, **kw):
        calls._rec("check", task_dir.name)
        return st.check_task(task_dir, **kw)

    return {**calls.kw(), "fetch": fetch, "check": check}


# ------------------------------------------------------------------ 12.10: A12 blocks


def test_a12_of_a_separate_verifier_is_unqualified_before_publishing(tmp_path):
    objects, calls = DirObjects(tmp_path / "store"), Calls(tmp_path)
    tomls = {"t0": ONLY_FLAG + separate_toml(),   # separate, run.sh undeclared: stopped
             "t1": TOML,                          # same container: the files are there
             "t2": WITH_RUN_SH + separate_toml()}  # separate, run.sh declared
    out = ao.prepare_gateway(_cfg(), _gw(), objects, stage_root=tmp_path / "stage",
                             catalog=_entries("t0", "t1", "t2"), **_real_check(calls, tomls))
    assert calls.of("t0") == ["fetch", "check"], "nothing discovered, built or published"
    assert calls.of("t1")[-2:] == ["publish", "rewrite"] and calls.of("t2")[-2:] == ["publish", "rewrite"]
    assert out["prepared"] == ["t1", "t2"]
    [bad] = out["unqualified"]
    assert bad["task_id"] == "t0" and bad["error"].startswith("[A12] tests/test.sh reads /workspace/run.sh")
    assert '(fix: declare each file' in bad["error"] and 'source = "/workspace/run.sh"' in bad["error"]
    e = _host(objects, "t0")
    assert e["prepared"] is False and e["aenv_images"] == {} and e["commit"] == SHA["t0"]
    assert not [w for w in _host(objects, "t1")["warnings"] if w.startswith("[A12]")]


def test_allow_undeclared_artifacts_publishes_with_the_warning_kept(tmp_path):
    objects, calls = DirObjects(tmp_path / "store"), Calls(tmp_path)
    out = ao.prepare_gateway(_cfg(), _gw(), objects, stage_root=tmp_path / "stage", catalog=_entries("t0"),
                             allow_undeclared_artifacts=True,
                             **_real_check(calls, {"t0": ONLY_FLAG + separate_toml()}))
    assert out["prepared"] == ["t0"] and calls.of("t0")[-2:] == ["publish", "rewrite"]
    [warning] = [w for w in _host(objects, "t0")["warnings"] if w.startswith("[A12]")]
    assert warning.endswith(ao.ALLOWED_NOTE)


# ------------------------------------------------------- 12.14: skipped at the same commit


def test_an_unqualified_task_is_skipped_at_the_same_commit_and_checked_again_on_a_new_one(tmp_path):
    objects, calls = DirObjects(tmp_path / "store"), Calls(tmp_path, bad={"t1"})
    _prepare(tmp_path, objects, calls, ("t0", "t1"))
    calls.log.clear()
    out = _prepare(tmp_path, objects, calls, ("t0", "t1"))
    assert calls.log == [], "neither the prepared nor the unqualified task is fetched again"
    assert out["skipped"] == ["t0", "t1"] and out["unqualified"] == []
    assert out["skipped_unqualified"] == [{"task_id": "t1", "item": "A8", "error": _host(objects, "t1")["error"]}]
    assert out["ok"] is True, "a known verdict is not a new failure"

    out = _prepare(tmp_path, objects, calls, ("t1",), recheck=True)
    assert calls.of("t1") == ["fetch", "check"] and out["unqualified"][0]["task_id"] == "t1"

    calls.log.clear()
    moved = [CatalogEntry("t1", "https://git.example/t1.git", "f" * 40)]
    calls.bad.clear()  # the author fixed it at the new commit
    out = ao.prepare_gateway(_cfg(), _gw(), objects, stage_root=tmp_path / "stage", catalog=moved, **calls.kw())
    assert calls.of("t1") == ["fetch", "check", "discover", "publish", "rewrite"]
    assert out["prepared"] == ["t1"] and _host(objects, "t1")["error"] is None


def test_an_a12_unqualified_task_is_checked_again_when_allowed(tmp_path):
    objects, calls = DirObjects(tmp_path / "store"), Calls(tmp_path)
    kw = _real_check(calls, {"t0": ONLY_FLAG + separate_toml()})
    ao.prepare_gateway(_cfg(), _gw(), objects, stage_root=tmp_path / "stage", catalog=_entries("t0"), **kw)
    calls.log.clear()
    out = ao.prepare_gateway(_cfg(), _gw(), objects, stage_root=tmp_path / "stage", catalog=_entries("t0"), **kw)
    assert calls.log == [] and out["skipped_unqualified"][0]["item"] == "A12"
    out = ao.prepare_gateway(_cfg(), _gw(), objects, stage_root=tmp_path / "stage", catalog=_entries("t0"),
                             allow_undeclared_artifacts=True, **kw)
    assert out["prepared"] == ["t0"]


def test_an_earlier_a12_warning_with_an_undetermined_verdict_is_checked_again(tmp_path):
    """907 on 12-07: published by an earlier yeto (A12 a warning), its validate never reaches
    a verdict; the next prepare checks it again and records it unqualified."""
    objects, calls = DirObjects(tmp_path / "store"), Calls(tmp_path)
    old = "[A12] tests/test.sh reads /workspace/run.sh, which no [[artifacts]] entry declares; a separate verifier"
    _seed(objects, "t0", commit=SHA["t0"], warnings=[old],
          validation={"passed": None, "reason": "infra: task_timeout", "digest": "sha256:t0", "commit": SHA["t0"]})
    _seed(objects, "t1", commit=SHA["t1"], warnings=[old],
          validation={"passed": False, "reason": "[C2] oracle_reward=0.25", "digest": "sha256:t1",
                      "commit": SHA["t1"]})
    _seed(objects, "t2", commit=SHA["t2"], warnings=[old + ao.ALLOWED_NOTE],
          validation={"passed": None, "reason": "infra: x", "digest": "sha256:t2", "commit": SHA["t2"]})
    tomls = {t: ONLY_FLAG + separate_toml() for t in ("t0", "t1", "t2")}
    out = ao.prepare_gateway(_cfg(), _gw(), objects, stage_root=tmp_path / "stage",
                             catalog=_entries("t0", "t1", "t2"), **_real_check(calls, tomls))
    assert calls.of("t0") == ["fetch", "check"] and out["unqualified"][0]["task_id"] == "t0"
    assert calls.of("t1") == [] and calls.of("t2") == [], "a final verdict, or an opted-in task, stays"
    assert _host(objects, "t0")["error"].startswith("[A12] ")
    assert _host(objects, "t1")["validation"]["passed"] is False


def test_validate_never_runs_an_unqualified_task_and_keeps_a_failed_verdict(tmp_path):
    objects = DirObjects(tmp_path)
    _seed(objects, "bad", prepared=False, error="[A12] tests/test.sh reads /workspace/run.sh, ...")
    _seed(objects, "c2", commit="a" * 40, validation={"passed": False, "reason": "[C2] oracle_reward=0.25",
                                                       "digest": "sha256:c2", "commit": "a" * 40})
    seen = []

    def trial(task_dir, gateway, trials_dir, agent):
        seen.append(task_dir.name)
        return 1.0, None, False

    out = ao.validate_gateway(_cfg(), _gw(), objects, trial=trial, lock=FakeLock)
    assert seen == [] and out["results"] == []
    assert [c["task_id"] for c in out["skipped_cached"]] == ["c2"]


# ------------------------------------------------------------------- problems


def _manifest(objects):
    a12 = ("[A12] tests/test.sh reads /workspace/run.sh, which no [[artifacts]] entry declares; a separate "
           "verifier cannot see the agent's files")
    c = {t: (str(i) * 40)[:40] for i, t in enumerate(("a12", "c2", "c3", "ok", "infra", "old", "a8", "stale",
                                                     "pend", "timeout"), start=1)}
    _seed(objects, "a12", commit=c["a12"], prepared=False, digest=None,
          error="[A12] tests/test.sh reads /workspace/run.sh, /workspace/stage_*.txt, which no [[artifacts]] "
                "entry declares; ... (fix: declare each file the agent writes)")
    _seed(objects, "c2", commit=c["c2"], warnings=["[A3] stray compose", a12],
          validation={"passed": False, "oracle": 0.25, "nop": 0.0, "reason": "[C2] oracle_reward=0.25",
                      "digest": "sha256:c2", "commit": c["c2"]})
    _seed(objects, "c3", commit=c["c3"], validation={"passed": False, "oracle": 1.0, "nop": 0.2,
                                                     "reason": "[C3] nop_reward=0.2", "digest": "sha256:c3",
                                                     "commit": c["c3"]})
    _seed(objects, "ok", commit=c["ok"], validation={"passed": True, "oracle": 1.0, "nop": 0.0,
                                                     "digest": "sha256:ok", "commit": c["ok"]})
    _seed(objects, "infra", commit=c["infra"], prepared=False, infra_error="private registry auth: 401")
    _seed(objects, "old", commit=c["old"], warnings=[a12],
          validation={"passed": None, "reason": "infra: task_timeout: ...", "digest": "sha256:old",
                      "commit": c["old"]})
    _seed(objects, "a8", commit=c["a8"], prepared=False, error="[A8] main is privileged (fix: drop privileged)")
    _seed(objects, "stale", commit="e" * 40, prepared=False, error="[A8] x")
    _seed(objects, "pend", commit=c["pend"])
    _seed(objects, "timeout", commit=c["timeout"], validation={"passed": None, "reason": "infra: task_timeout",
                                                               "digest": "sha256:timeout", "commit": c["timeout"]})
    return [CatalogEntry(t, f"https://github.com/org/{t}.git", c.get(t, "f" * 40), f"tasks/{t}")
            for t in (*c, "new")]


def test_problems_classify_task_definition_problems_apart_from_infra(tmp_path):
    objects = DirObjects(tmp_path)
    catalog = _manifest(objects)
    out = ap.problems_gateway(_cfg(), _gw(), objects, catalog=catalog)
    probs = {p["task_id"]: p for p in out["problems"]}
    assert set(probs) == {"a12", "c2", "c3", "a8"}
    assert out["counts"]["by_item"] == {"A8": 1, "A12": 1, "C2": 1, "C3": 1}
    assert {r["task_id"] for r in out["infra"]} == {"infra", "old", "timeout"}
    assert out["ready"] == ["ok"] and out["pending"] == ["pend"] and out["unprocessed"] == ["new"]
    assert [s["task_id"] for s in out["stale"]] == ["stale"]
    assert out["counts"]["related"] == {"with_undeclared_artifacts_A12": 2}
    a12 = probs["a12"]
    assert a12["stage"] == "static" and a12["repo"] == "https://github.com/org/a12.git"
    assert a12["path"] == "tasks/a12" and a12["commit"] == catalog[0].commit
    assert a12["data"]["undeclared_files"] == ["/workspace/run.sh", "/workspace/stage_*.txt"]
    assert a12["fix"] == "declare each file the agent writes" and "(fix:" not in a12["reason"]
    c2 = probs["c2"]
    assert c2["stage"] == "validate" and c2["data"]["oracle"] == 0.25 and c2["data"]["nop"] == 0.0
    assert "likely cause" in c2["fix"] and "/workspace/run.sh" in c2["fix"]
    assert probs["c3"]["fix"].startswith("the empty solution") and probs["c3"]["data"]["nop"] == 0.2
    # an earlier yeto's A12 warning alone is no verdict (its check may have read the files otherwise):
    # infra, the warning kept; the next prepare checks it again
    old = {r["task_id"]: r for r in out["infra"]}["old"]
    assert old["stage"] == "validate" and old["data"]["undeclared_files"] == ["/workspace/run.sh"]
    assert probs["a8"]["fix"] == "drop privileged"
    infra = {r["task_id"]: r for r in out["infra"]}
    assert infra["infra"]["stage"] == "prepare" and "401" in infra["infra"]["reason"]


def test_problems_markdown_and_json_files(tmp_path):
    objects = DirObjects(tmp_path / "store")
    catalog = _manifest(objects)
    out = ap.problems_gateway(_cfg(), _gw(), objects, catalog=catalog)
    md, js = ap.write_report(out, tmp_path / "out" / "problems-x")
    assert md.name == "problems-x.md" and js.name == "problems-x.json"
    doc = json.loads(js.read_text())
    assert doc["schema"] == ap.SCHEMA and doc["counts"]["task_problems"] == 4
    text = md.read_text()
    assert "## [A12] " in text and "## [C2] " in text and "## Infrastructure failures (not task problems)" in text
    assert "| `c2` | org/c2 | `" in text and "oracle 0.25, nop 0.0" in text
    assert "undeclared: `/workspace/run.sh`, `/workspace/stage_*.txt`" in text


def test_problems_without_a_catalog_take_the_manifest(tmp_path):
    objects = DirObjects(tmp_path)
    _manifest(objects)
    out = ap.problems_gateway(_cfg(), _gw(), objects)
    assert out["catalog"] is False and out["unprocessed"] == [] and out["stale"] == []
    assert {p["task_id"] for p in out["problems"]} == {"a12", "c2", "c3", "a8", "stale"}


def test_cli_problems_writes_both_files(tmp_path, monkeypatch, capsys):
    import yeto.sandbox.envs as envs_mod

    objects = DirObjects(tmp_path / "store")
    catalog = _manifest(objects)
    monkeypatch.setattr(envs_mod, "load_envs", lambda path, run=None: _cfg(catalog=catalog))
    monkeypatch.setattr(ao, "_catalog", lambda cfg, catalog, load: list(cfg.catalog) if catalog is None else catalog)
    args = _parser().parse_args(["sandbox", "problems", "--envs", "e.json", "--store", str(tmp_path / "store"),
                                 "--gateway", "gw1", "--out", str(tmp_path / "p")])
    assert sandbox_cli.main(args) == 0
    text = capsys.readouterr().out
    assert text.startswith(f"{HK}: 4 task(s) with definition problems, 3 infra, 1 ready")
    assert "  [A12] 1" in text and (tmp_path / "p.md").is_file() and (tmp_path / "p.json").is_file()
    args = _parser().parse_args(["sandbox", "problems", "--envs", "e.json", "--store", str(tmp_path / "store"),
                                 "--out", str(tmp_path / "p")])
    assert sandbox_cli.main(args) == 2 and "needs --gateway" in capsys.readouterr().err


def test_cli_prepare_passes_recheck_and_allow(tmp_path, monkeypatch, capsys):
    import yeto.sandbox.envs as envs_mod

    monkeypatch.setattr(envs_mod, "load_envs", lambda path, run=None: _cfg())
    monkeypatch.setenv("YETO_SANDBOX_DIR", str(tmp_path / "state"))
    seen = {}

    def prepare(cfg, gw, objects, **kw):
        seen.update(kw)
        return {"host": HK, "total": 2, "prepared": [], "skipped": ["t1", "t2"], "infra": [], "unqualified": [],
                "skipped_unqualified": [{"task_id": "t1", "item": "A12", "error": "[A12] x"},
                                        {"task_id": "t2", "item": "A8", "error": "[A8] y"}], "ok": True}

    monkeypatch.setattr(ao, "prepare_gateway", prepare)
    base = ["sandbox", "prepare", "--envs", "e.json", "--store", str(tmp_path / "store"), "--gateway", "gw1"]
    assert sandbox_cli.main(_parser().parse_args(base)) == 0
    assert seen["recheck"] is False and seen["allow_undeclared_artifacts"] is False
    assert ("skipped 2 unqualified at the same commit (--recheck checks them again): [A12] 1: t1; [A8] 1: t2"
            in capsys.readouterr().out)
    assert sandbox_cli.main(_parser().parse_args(base + ["--recheck", "--allow-undeclared-artifacts"])) == 0
    assert seen["recheck"] is True and seen["allow_undeclared_artifacts"] is True



# ------------------------------------------- 12.22: a recorded gateway failure is not skipped

B2_409 = ("[B2] import python:3.12@sha256:1 as aenv/t1-environment-main:1: `aenv build --image` failed (1): "
          "Created image build 7b1f Preparing image builder... Building image... Error: HTTP error: 409 Conflict")


def test_a_b2_an_earlier_yeto_recorded_for_a_gateway_409_is_prepared_again_and_listed_as_infra(tmp_path):
    objects, calls = DirObjects(tmp_path / "store"), Calls(tmp_path)
    _seed(objects, "t1", prepared=False, error=B2_409, commit=SHA["t1"], staged=None)
    _seed(objects, "t2", prepared=False, commit=SHA["t2"], staged=None,
          error="[B3] build x: `aenv build --image` failed (1): process \"/bin/sh -c make\" did not complete "
                "successfully: exit code: 2")
    report = ap.problems_gateway(_cfg(), _gw(), objects, catalog=_entries("t1", "t2"))
    assert [p["task_id"] for p in report["problems"]] == ["t2"]
    infra = {r["task_id"]: r for r in report["infra"]}
    assert "409 Conflict" in infra["t1"]["reason"] and infra["t1"]["stage"] == "prepare"
    status = ao.status_gateway(_cfg(), _gw(), objects, catalog=_entries("t1", "t2"))
    assert status["unqualified"] == {"B3": ["t2"]} and "t1" in status["undetermined"]
    out = _prepare(tmp_path, objects, calls, ("t1", "t2"))
    assert calls.of("t1") == ["fetch", "check", "discover", "publish", "rewrite"], "not skipped as unqualified"
    assert calls.of("t2") == [] and [r["task_id"] for r in out["skipped_unqualified"]] == ["t2"]
    assert out["prepared"] == ["t1"] and _host(objects, "t1")["error"] is None
