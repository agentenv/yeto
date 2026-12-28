"""The SWE extension shares the base ledger and never rewrites a prior slot."""
import hashlib
import json

import pytest

from test_store_dispense import FakeObjects, _open, _slots, _write
from yeto.rl.engine import store_dispense as sd
from yeto.rl.engine import swe_additions as sa
from yeto.rl.engine.task_dispense import DispenseError, DispenseMismatch


def row(key):
    return {"text": key, "metadata": {"instance_id": key, "task_id": key}}


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    monkeypatch.setattr(sa, "catalog", lambda: {k: row(k) for k in ("c", "d", "e")})
    monkeypatch.setattr(sa, "_catalog_spec", lambda: {"approved": {"sha256": "f" * 64}})
    store = FakeObjects()
    path = _write(tmp_path, [row("a"), row("b")])
    plan = tmp_path / "plan.json"
    config = {"swe_additions": str(plan), "passes": 4, "holdout_ids": ["e"]}

    def worker(name):
        return _open(path, store, holder=name, inc="inc" + name, config=config, groups=1)

    def publish(*ids, prefix=("a", "b"), digest=None, slots=8):
        mapping = {str(i): key for i, key in enumerate((*prefix, *ids))}
        doc = {"tasks": mapping}
        if ids:
            fingerprint = digest or sd.file_fingerprint(path)[1].hex()
            doc["swe_append"] = sa.identity(list(ids), fingerprint, slots)
        temp = plan.with_suffix(".new")
        temp.write_text(json.dumps(doc))
        temp.replace(plan)

    publish()
    return worker, publish


def test_hot_append_retry_and_restart(scenario):
    worker, publish = scenario
    p, q = worker("p"), worker("q")
    original = p.ledger.plan()
    plan_id = p.plan_id
    assert _slots(p(0)) == [0]
    p._task_of(0)
    assert "c" not in p._slots_of_tasks()
    publish("c", "d")
    assert _slots(q(0)) == [8]
    item, = p(1)
    assert item.metadata["agent_task"]["instance_id"] == "d"
    assert item.prompt_id == "row3" and p.hold_verdict(0)
    assert p._task_of(8) == "c" and p._slots_of_tasks()["c"] == [8]
    assert p.ledger.limit == 10 and p.plan_id == plan_id
    q.close()
    r = worker("r")
    retry, = r(0)
    assert retry.metadata["dispense_attempt"] == 1
    assert _slots([retry]) == [8] and retry.prompt_id == "row2"
    r.written(0, [8])
    assert r.ledger.plan() == original and r.plan_id == plan_id
    assert _slots(r(1))[0] in range(1, 8)


def test_append_before_last_settlement_prevents_early_end(scenario):
    worker, publish = scenario
    p, q = worker("one"), worker("two")
    for i in range(8):
        slots = _slots(p(i))
        if i == 7:
            publish("c")
        p.written(i, slots)
    assert q.poll(1) == ("items", [8])
    assert p.poll(1) == ("wait", [])
    q.written(0, [8])
    assert p.poll(1) == ("end", [])


@pytest.mark.parametrize("ids,changes", [
    (["e"], {}), (["unknown"], {}), (["a"], {}), (["c", "c"], {}),
    (["c"], {"slots": 7}), (["c"], {"digest": "bad"}), ([], {"prefix": ["b", "a"]}),
])
def test_refuse_unapproved_holdout_repeat_or_wrong_plan(scenario, ids, changes):
    worker, publish = scenario
    p = worker("one")
    publish(*ids, **changes)
    with pytest.raises(DispenseMismatch):
        p.poll(1)
    assert len(p.rows) == 2
    with pytest.raises(DispenseMismatch):
        worker("two")


@pytest.mark.parametrize("replacement", [(), ("d",), ("d", "c")])
def test_worker_rejects_truncation_and_rewrites(scenario, replacement):
    worker, publish = scenario
    publish("c")
    p = worker("one")
    assert _slots(p(0)) == [8]
    publish(*replacement)
    with pytest.raises(DispenseMismatch):
        p.poll(1)
    assert p.hold_verdict(8)


def test_bad_config():
    for config in ({"swe_additions": "local.json"}, {"swe_additions": "/abs", "by_label": True}):
        with pytest.raises(DispenseError):
            sd.check_store_config(config)


@pytest.mark.parametrize("settled", [True, False])
def test_status_counts_published_additions_before_worker_refresh(scenario, tmp_path, settled):
    worker, publish = scenario
    p = worker("one")
    for i in range(8):
        slots = _slots(p(i))
        if i == 7:
            publish("c", "d")
        p.written(i, slots)

    def status():
        report = sd.status(p.ledger.objects, p.ledger.ns, settled=settled, swe_additions=tmp_path / "plan.json")
        assert report["plan"]["slots"] == 8
        return report["totals"]

    counts = status()
    assert counts["slots"] == 10 and counts["unclaimed"] == 2 and not counts["ended"]
    for i in (8, 9):
        p.written(i, _slots(p(i)))
    assert status()["ended"]
    publish("c", "d", digest="wrong")
    with pytest.raises(DispenseMismatch):
        status()
    p.close()

def test_catalog_is_pinned_independently_of_task_map(tmp_path, monkeypatch):
    spec = dict(dataset="test-code")
    for key, ids in (("base", ["a"]), ("approved", ["a", "b"])):
        rows = [row(value) for value in ids]
        for item in rows:
            item["metadata"].update(dataset_name=spec["dataset"], split="train", backend="agentenv")
        path = tmp_path / key
        path.write_text("".join(json.dumps(item) + "\n" for item in rows))
        spec[key] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    manifest = tmp_path / "catalog.json"
    manifest.write_text(json.dumps(spec))
    monkeypatch.setenv("YETO_SWE_CATALOG", str(manifest))
    sa._catalog_spec.cache_clear()
    try:
        assert set(sa.catalog()) == {"b"}
        assert sa.identity(["b"], "base", 1)["catalog_sha256"] == spec["approved"]["sha256"]
        (tmp_path / "approved").write_text("changed")
        with pytest.raises(DispenseMismatch):
            sa.catalog()
    finally:
        sa._catalog_spec.cache_clear()
