"""Turn weight switches (``agentic.weight_switch: turn``) on the dashboard.

A turn-mode sampler writes ``rl_agentic_turn_switch`` per switch (the gate's
total pause, its wait for the running calls, the load, the calls aborted) and
``rl_agentic_turn_first_calls`` after it. The reducer lists each sampler's
switches and ties each one to the policy load it ran in; the Releases panel
shows a sparkline per turn sampler and the pause on each load tag. A run
without turn events keeps its old view keys and page."""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from yeto.dashboard.export import render_page
from yeto.dashboard.reducer import Reducer

T0 = 1_790_000_000.0


def _switch(sampler: str, seq: int, closed: float, *, pause: float | None, wait: float, load: float,
            aborted: int = 0, loaded: bool = True) -> dict:
    rec = {"event": "rl_agentic_turn_switch", "sampler_id": sampler, "time_unix": closed + wait + load + 0.01,
           "seq": seq, "from_version": seq - 1, "to_version": seq if loaded else seq - 1, "loaded": loaded,
           "closed_at": closed, "opened_at": round(closed + wait + load, 3),
           "in_flight_at_close": 6, "wait_s": wait, "wait_limit_s": 410.0, "aborted_calls": aborted,
           "resent_calls": aborted, "resent_prompt_tokens": 9000 * aborted, "load_s": load, "blocked_calls": 3}
    if pause is not None:
        rec["pause_s"] = pause
    return rec


def _records(*, turn: bool) -> list[dict]:
    recs = [{"event": "rl_driver_start", "island_id": 0, "time_unix": T0}]
    for s in ("nc-a1", "nc-a2"):
        recs.append({"event": "rl_sampler_start", "sampler_id": s, "max_backlog_groups": 24, "time_unix": T0 + 1})
    for i, v in enumerate((3, 4, 5)):
        rel = T0 + 100 + 600 * i
        recs.append({"event": "rl_policy_released", "island_id": 0, "policy_version": v, "released_at": rel,
                     "time_unix": rel, "release_timings": {"upload_s": 2.0}})
        recs.append({"event": "rl_sampler_round", "sampler_id": "nc-a1", "rollout_id": i, "groups": 2,
                     "policy_version": v - 1, "time_unix": rel - 20})
        recs.append({"event": "rl_sampler_round", "sampler_id": "nc-a2", "rollout_id": i, "groups": 2,
                     "policy_version": v - 1, "time_unix": rel - 20})
        # drain sampler: drain then load
        recs.append({"event": "rl_agentic_drain", "sampler_id": "nc-a2", "time_unix": rel + 50, "waited_s": 30.0,
                     "in_flight": 4, "abandoned_trials": 0, "detached_trials": 0})
        recs.append({"event": "rl_sampler_policy_loaded", "sampler_id": "nc-a2", "policy_version": v, "seq": v,
                     "released_at": rel, "seen_at": rel + 10, "pause_s": 1.0,
                     "follower_timings": {"resolve_s": 5.0, "load_s": 34.0}, "time_unix": rel + 60})
        # turn sampler: the switch runs inside the load (load_s covers the gate's wait)
        closed = rel + 12
        if turn:
            pause = (12.5, None, 4.0)[i]  # the second omits pause_s: derived from closed / opened
            recs.append(_switch("nc-a1", v, closed, pause=pause, wait=9.0 if i != 2 else 1.5,
                                load=3.5 if i != 2 else 2.5, aborted=2 if i == 0 else 0))
            if i == 0:
                recs.append({"event": "rl_agentic_turn_first_calls", "sampler_id": "nc-a1", "time_unix": closed + 40,
                             "seq": v, "policy_version": v, "calls": 9, "first_call_s_p50": 6.2,
                             "first_call_s_max": 21.0, "prompt_tokens_max": 120000})
        recs.append({"event": "rl_sampler_policy_loaded", "sampler_id": "nc-a1", "policy_version": v, "seq": v,
                     "released_at": rel, "seen_at": rel + 10, "pause_s": 3.4,
                     "follower_timings": {"resolve_s": 2.0, "load_s": 13.0}, "time_unix": rel + 30})
    return recs


def _reducer(recs: list[dict]) -> Reducer:
    r = Reducer(run="turn")
    for i, rec in enumerate(sorted(recs, key=lambda x: x["time_unix"])):
        r.feed(rec, source="t", offset=i)
    return r


def test_turn_switch_pauses_per_sampler():
    recs = _records(turn=True)
    recs.append(dict(next(x for x in recs if x["event"] == "rl_agentic_turn_switch")))  # read twice: one switch
    a = _reducer(recs).page_view()["async"]
    t = a["samplers"]["nc-a1"]["turn_switches"]
    assert [x["pause_s"] for x in t["recent"]] == [12.5, 12.5, 4.0]
    assert [x["to_version"] for x in t["recent"]] == [3, 4, 5]
    assert [x["aborted_calls"] for x in t["recent"]] == [2, 0, 0]
    assert [(x["wait_s"], x["load_s"]) for x in t["recent"]] == [(9.0, 3.5), (9.0, 3.5), (1.5, 2.5)]
    assert t["recent"][0]["first_calls"] == {"calls": 9, "first_call_s_p50": 6.2, "first_call_s_max": 21.0,
                                             "prompt_tokens_max": 120000}
    assert "first_calls" not in t["recent"][1]
    assert (t["switches"], t["failed"], t["aborted_calls"]) == (3, 0, 2)
    assert (t["pause_p50_s"], t["pause_max_s"], t["pause_total_s"]) == (12.5, 12.5, 29.0)
    assert (t["wait_p50_s"], t["load_p50_s"]) == (9.0, 3.5)
    assert "turn_switches" not in a["samplers"]["nc-a2"]
    # each load names the switch it ran in; the drain sampler's loads keep their drain only
    by_v = {r["policy_version"]: r["loads"] for r in a["releases"]}
    assert [by_v[v]["nc-a1"]["turn"]["pause_s"] for v in (3, 4, 5)] == [12.5, 12.5, 4.0]
    assert by_v[3]["nc-a1"]["turn"]["aborted_calls"] == 2 and by_v[3]["nc-a1"]["drain_s"] is None
    assert all("turn" not in by_v[v]["nc-a2"] and by_v[v]["nc-a2"]["drain_s"] == 30.0 for v in (3, 4, 5))


def test_failed_turn_switch_is_counted_not_tied_to_a_load():
    recs = _records(turn=True)
    recs.append(_switch("nc-a1", 6, T0 + 2000, pause=7.0, wait=5.0, load=2.0, loaded=False))
    t = _reducer(recs).page_view()["async"]["samplers"]["nc-a1"]["turn_switches"]
    assert (t["switches"], t["failed"]) == (4, 1) and t["recent"][-1]["loaded"] is False


def test_without_turn_events_the_view_keeps_its_keys():
    a = _reducer(_records(turn=False)).page_view()["async"]
    assert all("turn_switches" not in s for s in a["samplers"].values())
    assert all("turn" not in ld for r in a["releases"] for ld in r["loads"].values())


RELEASES_SMOKE = r"""
const fs=require('fs');const html=fs.readFileSync(process.argv[1],'utf8');
const dataM=html.match(/<script type="application\/json" id="yeto-data">([\s\S]*?)<\/script>/);
const appM=html.match(/<script>\n([\s\S]*?)\n<\/script>/);
const els={};
function node(id){return {id,innerHTML:"",textContent:"",hidden:false,style:{},dataset:{},children:[],attrs:{},
  classList:{add(){},remove(){},toggle(){},contains(){return false}},setAttribute(k,v){this.attrs[k]=String(v)},
  removeAttribute(){},appendChild(c){this.children.push(c);return c},addEventListener(){},clientWidth:1200,
  getBoundingClientRect(){return {left:0,top:0,width:1200,height:400}},querySelectorAll(){return []},querySelector(){return null}}}
function mk(id){if(!els[id]){els[id]=node(id);if(id==="yeto-data"&&dataM)els[id].textContent=dataM[1]}return els[id]}
global.document={documentElement:node("html"),getElementById:(id)=>mk(id),createElementNS:()=>node(null),
  createElement:()=>node(null),querySelectorAll:()=>[],title:""};
global.navigator={};global.localStorage={getItem(){return null},setItem(){}};global.setInterval=()=>0;global.setTimeout=()=>0;
global.location={hash:"",search:""};
eval(appM[1]);
process.stdout.write(JSON.stringify({rel:mk("aRelTable").innerHTML}));
"""


def _releases_html(tmp_path, recs: list[dict]) -> str:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    page = tmp_path / "page.html"
    page.write_text(render_page(_reducer(recs).full_view(now=T0 + 2400)))
    res = subprocess.run([node, "-e", RELEASES_SMOKE, str(page)], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout)["rel"]


def test_releases_panel_shows_turn_pauses(tmp_path):
    html = _releases_html(tmp_path, _records(turn=True))
    assert "turn pause" in html and "p50 13s · max 13s" in html
    assert " · pause 13s" in html and " · pause 4.0s" in html
    assert "2 calls aborted and sent again (18000 prompt tokens)" in html
    assert " · drain 30s" in html  # the drain sampler's tags as before


def test_releases_panel_without_turn_events_is_unchanged(tmp_path):
    html = _releases_html(tmp_path, _records(turn=False))
    assert "turn" not in html and 'class="spk"' not in html
