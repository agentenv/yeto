"""The ``monitor.health_flips_floor`` alert on the dashboard.

The page judges the floor as ``yeto breaker check`` does: the run breaker's own merge of
``rl_policy_released`` and its follow-up ``rl_policy_flips`` by seq (the follow-up wins, a
seq counts once), its judgment (each of the last ``releases_n`` judged releases changed
fewer than ``min_ratio`` of its decoded MXFP4 values; a release with nothing compared is
skipped, neither counting nor breaking the run) and its learning rate, with the registry
entry's params. One warning per trainer, whose detail is the breaker's own line."""

from __future__ import annotations

import dataclasses
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from yeto.breakers.spec import Param
from yeto.dashboard import alerts
from yeto.dashboard.export import export_html
from yeto.dashboard.reducer import Reducer
from yeto.rl import breaker as health

T0 = 1_790_000_000.0
SMOKE = Path(__file__).parent / "js" / "dashboard_smoke.js"
FIELD = "fp4_value_changed_frac"
UNMEASURED = ("no_baseline", "late", "error", "pending")


def _records(values, *, iid=0, lr=1e-6, follow=None, t0=T0):
    """A trainer's tape: one trained round and one release per entry of ``values`` (seq = version
    = position from 1). A number is a measured release; a string is an unmeasured one with that
    ``fp4_measure``. ``follow``: {seq: value} of follow-up ``rl_policy_flips`` written after the last
    release."""
    out, t = [{"event": "rl_driver_start", "island_id": iid, "time_unix": t0}], t0
    for seq, v in enumerate(values, 1):
        t += 60
        trained = {"event": "rl_round_trained", "island_id": iid, "rollout_id": seq - 1, "time_unix": t,
                   "trained_groups": 8}
        if lr is not None:
            trained["applied_lrs"] = [lr]
        out.append(trained)
        measured = not isinstance(v, str)
        out.append({"event": "rl_policy_released", "island_id": iid, "seq": seq, "policy_version": seq,
                    "released_at": t + 4, "time_unix": t + 5, FIELD: v if measured else None,
                    "fp4_measure": "measured" if measured else v})
    for seq, v in (follow or {}).items():
        t += 10
        out.append({"event": "rl_policy_flips", "island_id": iid, "seq": seq, "policy_version": seq,
                    "time_unix": t, FIELD: v, "fp4_measure": "measured"})
    return out


def _reducer(*tapes) -> Reducer:
    r = Reducer(run="flips-floor")
    for i, tape in enumerate(tapes):
        for rec in tape:
            r.feed(rec, source=f"tape{i}")
    return r


def _floor_alerts(r: Reducer) -> list[dict]:
    return [a for a in r.overview(now=T0 + 7200)["alerts"] if a["rule"] == "flips_floor"]


def _breaker_floor(records) -> health.Check:
    return next(c for c in health.flip_checks(records) if c.name == "flips_floor")


def test_three_releases_below_the_floor_raise_the_alert():
    tape = _records(["no_baseline", 0.0, 0.0, 0.0])
    (alert,) = _floor_alerts(_reducer(tape))
    assert alert["sev"] == 1 and alert["island"] == "0"
    assert alert["breaker"] == "monitor.health_flips_floor"
    assert alert["title"] == "trainer 0: released MXFP4 experts not changing"
    detail = alert["detail"]
    assert detail.startswith(health.FLIPS_FLOOR_CAUSE + " (lr=1e-06)")
    assert "MXFP4 grid holds the released experts" in detail and "rounding boundary" in detail
    assert "v2-v4: 3 releases in a row below 1e-05" in detail
    # the breaker's own line over the same tape: one judgment for the page and `yeto breaker check`
    assert detail == _breaker_floor(tape).note


def test_fewer_judged_releases_than_releases_n_raise_nothing():
    assert _floor_alerts(_reducer(_records(["no_baseline", 0.0, 0.0]))) == []


@pytest.mark.parametrize("values", [
    [0.0, 0.002, 0.0, 0.0],        # the release before the last two changed values
    [0.0, 0.0, 0.002, 0.0],        # one in the middle
    [0.0, 0.0, 0.0, 0.002],        # the last one
    [0.0, 0.0, 1e-5, 0.0],         # at the floor is not below it
])
def test_a_release_above_the_floor_breaks_the_run(values):
    assert _floor_alerts(_reducer(_records(values))) == []
    assert _breaker_floor(_records(values)).level == "ok"


def test_the_run_starts_again_after_a_release_above_the_floor():
    (alert,) = _floor_alerts(_reducer(_records([0.0, 0.002, 0.0, 0.0, 0.0])))
    assert "v3-v5: 3 releases in a row" in alert["detail"]


@pytest.mark.parametrize("missing", UNMEASURED)
def test_an_unmeasured_release_is_skipped(missing):
    # neither counted: two measured zeros around it are not three
    assert _floor_alerts(_reducer(_records([0.0, missing, 0.0]))) == []
    # nor a break: the three measured zeros around two unmeasured ones are three in a row
    (alert,) = _floor_alerts(_reducer(_records([0.0, missing, 0.0, missing, 0.0])))
    assert "v1-v5: 3 releases in a row" in alert["detail"]
    # an unmeasured release does not hide a measured one above the floor either
    assert _floor_alerts(_reducer(_records([0.002, missing, 0.0, 0.0]))) == []
    assert _floor_alerts(_reducer(_records([0.0, 0.002, 0.0, missing, 0.0, missing]))) == []


@pytest.mark.parametrize("first", [False, True])
def test_a_follow_up_value_wins(first):
    """v3 went out pending; its rl_policy_flips came later (or is read first: tapes are not read in time order)."""
    def tape(follow):
        recs = _records([0.0, 0.0, "pending", 0.0], follow=follow)
        if first:
            recs = [recs[-1], *recs[:-1]]
        return recs

    # changed values reported afterwards: the run is broken
    assert _floor_alerts(_reducer(tape({3: 0.003}))) == []
    # reported 0 afterwards: v1-v4 are four releases in a row
    (alert,) = _floor_alerts(_reducer(tape({3: 0.0})))
    assert "v1-v4: 4 releases in a row" in alert["detail"] and alert["detail"] == _breaker_floor(tape({3: 0.0})).note
    # a follow-up of an above-floor value over a measured zero (a re-report) wins as well
    assert _floor_alerts(_reducer(_records([0.0, 0.0, 0.0], follow={3: 0.003}))) == []


def test_a_release_read_twice_counts_once():
    tape = _records([0.0, 0.0])
    # the same two releases from two tapes (a launcher log and its echo file): still two releases
    r = _reducer(tape, [rec for rec in tape if rec["event"] == "rl_policy_released"])
    assert _floor_alerts(r) == []


def test_the_lr_is_the_breakers():
    assert "(lr=3e-07)" in _floor_alerts(_reducer(_records([0.0] * 3, lr=3e-7)))[0]["detail"]
    # no applied_lrs: the logged lr-pg_0 of the last trained round
    tape = _records([0.0] * 3, lr=None)
    for rec in tape:
        if rec["event"] == "rl_round_trained":
            rec["train_metrics"] = {"lr-pg_0": 2e-6}
    assert "(lr=2e-06)" in _floor_alerts(_reducer(tape))[0]["detail"]
    assert "(lr=unknown)" in _floor_alerts(_reducer(_records([0.0] * 3, lr=None)))[0]["detail"]
    # applied_lrs of a round: its last optimizer step's
    tape = _records([0.0] * 3)
    tape[-2]["applied_lrs"] = [1e-6, 4e-6]
    detail = _floor_alerts(_reducer(tape))[0]["detail"]
    assert "(lr=4e-06)" in detail and detail == _breaker_floor(tape).note


def test_each_trainer_is_judged_on_its_own_releases():
    frozen = _records([0.0] * 4, iid=0)
    moving = _records([0.004, 0.005, 0.006, 0.004], iid=1)
    alerts_ = _floor_alerts(_reducer(frozen, moving))
    assert [a["island"] for a in alerts_] == ["0"]


def test_a_run_without_flip_fields_raises_nothing():
    tape = [{k: v for k, v in rec.items() if k not in (FIELD, "fp4_measure")} for rec in _records([0.0] * 4)]
    assert _floor_alerts(_reducer(tape)) == []


def test_the_params_are_the_registry_entrys(monkeypatch):
    entry = alerts.FLIPS_FLOOR_ENTRY
    assert entry.name == "monitor.health_flips_floor"
    assert (entry.param("min_ratio").default, entry.param("releases_n").default) == health.FLIPS_FLOOR
    looser = dataclasses.replace(entry, params=(Param("min_ratio", float, 0.01, unit="ratio", lo=0),
                                                Param("releases_n", int, 2, unit="n", lo=1)))
    monkeypatch.setattr(alerts, "FLIPS_FLOOR_ENTRY", looser)
    (alert,) = _floor_alerts(_reducer(_records([0.004, 0.003])))
    assert "v1-v2: 2 releases in a row below 0.01" in alert["detail"]


def test_the_run_config_can_switch_the_alert_off():
    r = _reducer(_records([0.0] * 3))
    assert _floor_alerts(r)
    doc = {"entries": [{"name": "monitor.health_flips_floor", "enabled": False, "params": {}, "sources": {}}]}
    assert r.load_resolved(doc, "breakers.resolved.json")
    assert _floor_alerts(r) == []


def test_the_page_lists_the_alert_with_a_link_to_the_flips_chart(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    tape = _records(["no_baseline", 0.0, 0.0, 0.0])
    for rec in tape:
        if rec["event"] == "rl_policy_released":
            rec["mxfp4_flips"] = {"fp4_tensors": 8, "fp4_tensors_compared": 8, "baseline_seq": rec["seq"] - 1}
    out = export_html(_reducer(tape), tmp_path / "p.html", generated_at=T0 + 1000)
    res = subprocess.run([node, str(SMOKE), str(out)], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    page = json.loads(res.stdout)
    assert "trainer 0: released MXFP4 experts not changing" in page["alerts"]
    assert 'data-flip="0"' in page["alerts"] and 'href="#/island/0?focus=aFlipBox"' in page["alerts"]
    assert "MXFP4 flips &rarr;" in page["alerts"]
    assert page["flip"]["hidden"] is False
    assert page["flip_jump"] == {"scrolled": 1, "prevented": True}
    # Clicking the alert link routes via YetoShell to the islands workspace for island 0 and focuses #aFlipBox
    route_script = tmp_path / "route.js"
    route_script.write_text(
        'const fs=require("fs");const html=fs.readFileSync(process.argv[2],"utf8");'
        'const data=html.match(/<script type="application\\/json" id="yeto-data">([\\s\\S]*?)<\\/script>/)[1];'
        'const app=html.match(/<script>\\n([\\s\\S]*?)\\n<\\/script>/)[1];'
        'const els={};function nd(id){return {id,innerHTML:"",textContent:"",hidden:false,style:{},dataset:{},children:[],attrs:{},'
        'listeners:{},classList:{add(){},remove(){},toggle(){},contains(){return false}},setAttribute(k,v){this.attrs[k]=String(v)},'
        'removeAttribute(){},appendChild(c){this.children.push(c);return c},addEventListener(t,f){(this.listeners[t]=this.listeners[t]||[]).push(f)},'
        'getBoundingClientRect(){return {left:0,top:0,width:560,height:400}},querySelectorAll(){return []}}}'
        'function mk(id){if(!els[id]){els[id]=nd(id);if(id==="yeto-data")els[id].textContent=data}return els[id]}'
        'global.document={documentElement:nd("html"),body:nd("body"),getElementById:mk,createElementNS:()=>nd(null),createElement:()=>nd(null),querySelectorAll:()=>[],title:""};'
        'global.navigator={};global.localStorage={getItem(){return null},setItem(){}};global.location={hash:"",search:""};'
        'global.setInterval=()=>0;global.setTimeout=()=>0;eval(app);'
        'const before=YetoShell.currentView();let scrolled=0,prevented=false;'
        'mk("aFlipBox").scrollIntoView=()=>{scrolled+=1};'
        'els.alertBox.listeners.click[0]({target:{getAttribute:(k)=>k==="data-flip"?"0":null},preventDefault(){prevented=true}});'
        'console.log(JSON.stringify({before,after:YetoShell.currentView(),hash:global.location.hash,flipHidden:mk("aFlipBox").hidden,scrolled,prevented}));'
    )
    route_res = subprocess.run([node, str(route_script), str(out)], capture_output=True, text=True, timeout=60)
    assert route_res.returncode == 0, route_res.stderr
    routed = json.loads(route_res.stdout)
    assert routed == {"before": "overview", "after": "islands", "hash": "#/island/0", "flipHidden": False, "scrolled": 1, "prevented": True}
