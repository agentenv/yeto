"""AgentENV gateway entries of the readiness manifest (``yeto.sandbox.ready``)."""

from __future__ import annotations

import json
from pathlib import Path

from yeto.rl.engine.object_store import DirectoryObjectStore
from yeto.sandbox import ready
from yeto.sandbox.agentenv_types import (
    BUILD,
    REGISTRY,
    Finding,
    ImageNeed,
    Published,
    TaskWarmup,
    gateway_host_key,
)

KEY = "sandbox/ready.json"
HOST = gateway_host_key("cherry")


def _warmup(task_id: str = "t785", digest: str = "sha256:" + "a" * 64, **kw) -> TaskWarmup:
    staged = Path("/stage") / task_id
    return TaskWarmup(
        task_id=task_id, staged=staged,
        needs=[ImageNeed("environment", "main", REGISTRY, ref="registry.example/acme/t:1"),
               ImageNeed("environment", "target", BUILD, context=staged / "environment" / "target")],
        published={"environment/main": Published("aenv/t-main-1111111111111111", digest, REGISTRY),
                   "environment/target": Published("aenv/t-target-2222222222222222", "c" * 16, BUILD)},
        findings=[Finding("A12", "warning", "tests/test.sh reads /flag, not in [[artifacts]]"),
                  Finding("A3", "error", "ignored here")],
        **kw)


def test_warmup_entry_fields():
    entry = ready.warmup_entry(_warmup())
    assert entry["prepared"] is True and entry["error"] is None and entry["infra_error"] is None
    assert entry["sources"] == {
        "environment/main": {"kind": "registry", "ref": "registry.example/acme/t:1", "source_digest": "sha256:" + "a" * 64},
        "environment/target": {"kind": "build", "ref": "environment/target", "source_digest": "c" * 16},
    }
    assert entry["aenv_images"] == {"environment/main": "aenv/t-main-1111111111111111",
                                    "environment/target": "aenv/t-target-2222222222222222"}
    assert len(entry["digest"]) == 16 and entry["digest"] == ready.sources_digest(entry["sources"])
    assert entry["warnings"] == ["[A12] tests/test.sh reads /flag, not in [[artifacts]]"]
    assert isinstance(entry["prepared_at"], float)
    json.dumps(entry)  # JSON-serializable as is


def test_digest_follows_every_source():
    a = ready.warmup_entry(_warmup())["digest"]
    assert ready.warmup_entry(_warmup())["digest"] == a
    assert ready.warmup_entry(_warmup(digest="sha256:" + "b" * 64))["digest"] != a


def test_failed_warmup_is_not_prepared():
    entry = ready.warmup_entry(TaskWarmup(task_id="bad", error="[A6] archive checksum mismatch"))
    assert entry["prepared"] is False and entry["error"].startswith("[A6]")
    assert entry["sources"] == {} and entry["digest"] is None
    infra = ready.warmup_entry(TaskWarmup(task_id="x", infra_error="gateway 502"))
    assert infra["prepared"] is False and infra["infra_error"] == "gateway 502"


def test_merge_task_writes_each_task_and_keeps_other_fields(tmp_path):
    objects = DirectoryObjectStore(tmp_path)
    ready.merge_write(objects, KEY, "run", hosts={"h1": {"docker_host": "ssh://h1"}},
                      tasks={"t785": {"portable": True, "hosts": {"h1": {"prepared": True, "image": "x"}}}})
    ready.merge_task(objects, KEY, "run", HOST, "t785", ready.warmup_entry(_warmup()))
    doc = ready.read_manifest(objects, KEY)
    assert doc["hosts"] == {"h1": {"docker_host": "ssh://h1"}}
    assert doc["tasks"]["t785"]["portable"] is True
    assert doc["tasks"]["t785"]["hosts"]["h1"] == {"prepared": True, "image": "x"}
    assert doc["tasks"]["t785"]["hosts"][HOST]["prepared"] is True
    # a second task lands without touching the first (one write per task)
    ready.merge_task(objects, KEY, "run", HOST, "arvo", ready.warmup_entry(_warmup("arvo")))
    doc = ready.read_manifest(objects, KEY)
    assert set(doc["tasks"]) == {"t785", "arvo"}


def test_resume_sees_finished_tasks_only(tmp_path):
    """A prepare killed after the first task leaves that task prepared with its digest;
    the second is absent, so the next run knows what remains."""
    objects = DirectoryObjectStore(tmp_path)
    first = ready.warmup_entry(_warmup("t1"))
    ready.merge_task(objects, KEY, "run", HOST, "t1", first)
    doc = ready.read_manifest(objects, KEY)
    entry = doc["tasks"]["t1"]["hosts"][HOST]
    assert entry["prepared"] and entry["digest"] == first["digest"]
    assert "t2" not in doc["tasks"]


def test_same_digest_keeps_validation_new_digest_voids_it(tmp_path):
    objects = DirectoryObjectStore(tmp_path)
    verdict = {"passed": True, "oracle": 1.0, "nop": 0.0, "reason": None, "at": 1.0}
    ready.merge_task(objects, KEY, "run", HOST, "t", ready.warmup_entry(_warmup("t")))
    ready.merge_task(objects, KEY, "run", HOST, "t", {"validation": verdict})
    # rerun on the same sources: the verdict stands
    ready.merge_task(objects, KEY, "run", HOST, "t", ready.warmup_entry(_warmup("t")))
    doc = ready.read_manifest(objects, KEY)
    assert doc["tasks"]["t"]["hosts"][HOST]["validation"] == verdict
    assert ready.ready_for_dispatch(doc, HOST, "t")
    # an image changed upstream: the old verdict no longer speaks for this task
    ready.merge_task(objects, KEY, "run", HOST, "t",
                     ready.warmup_entry(_warmup("t", digest="sha256:" + "f" * 64)))
    doc = ready.read_manifest(objects, KEY)
    assert doc["tasks"]["t"]["hosts"][HOST]["validation"] is None
    assert not ready.ready_for_dispatch(doc, HOST, "t")


def test_ready_for_dispatch():
    good = ready.warmup_entry(_warmup())
    good["validation"] = {"passed": True}
    doc = {"tasks": {"t": {"hosts": {HOST: good}}}}
    assert ready.ready_for_dispatch(doc, HOST, "t")
    assert ready.ready_for_dispatch(doc, HOST, "t", staged_digest=good["digest"])
    assert not ready.ready_for_dispatch(doc, HOST, "t", staged_digest="0" * 16)
    assert not ready.ready_for_dispatch(doc, gateway_host_key("other"), "t")
    assert not ready.ready_for_dispatch(doc, HOST, "missing")
    assert not ready.ready_for_dispatch(None, HOST, "t")
    for change in ({"validation": {"passed": None}}, {"validation": {"passed": False}}, {"validation": None},
                   {"prepared": False}, {"error": "[B4] x"}, {"infra_error": "502"}):
        assert not ready.ready_for_dispatch({"tasks": {"t": {"hosts": {HOST: {**good, **change}}}}}, HOST, "t")
