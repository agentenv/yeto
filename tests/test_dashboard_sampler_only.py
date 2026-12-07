"""A rollout-only run (samplers, no trainer): agentic group counts, the trainer-missing
alert under --sampler-only, and --label as the page's run name."""

import argparse

from yeto.dashboard import cli
from yeto.dashboard.reducer import Reducer

T0 = 1_796_635_000.0


def _group(sid, rid, t, prompt, written=True, version=0):
    return {"event": "rl_agentic_group", "sampler_id": sid, "rollout_id": rid, "prompt_id": prompt,
            "written": written, "trials": 2, "kept": 2 if written else 0, "behavior_version": version,
            "dropped_reason": None if written else "below_min_samples", "time_unix": t}


def _round(sid, rid, t, groups):
    return {"event": "rl_sampler_round", "sampler_id": sid, "rollout_id": rid, "groups": groups,
            "policy_version": 0, "version_lag": 0, "generate_s": 30.0, "time_unix": t}


def _flush_tape(sid="sbx-b", inc="6e78aaf0"):
    """The shape of sbx-b/6e78aaf0: the round after each group write counts it, but the
    last group lands after the last round (groups=0), right before data_end / leave."""
    return [
        {"event": "rl_sampler_start", "sampler_id": sid, "max_backlog_groups": 256, "time_unix": T0},
        {"event": "rl_sampler_join", "sampler_id": sid, "sampler": sid, "incarnation": inc, "time_unix": T0 + 1},
        _group(sid, 0, T0 + 100, "row24"),
        _round(sid, 0, T0 + 101, 1),
        _group(sid, 2, T0 + 200, "row2"),
        _group(sid, 3, T0 + 250, "row3", written=False),  # dropped: never in the buffer
        _round(sid, 1, T0 + 201, 1),
        _round(sid, 2, T0 + 300, 0),
        _group(sid, 1, T0 + 400, "row1"),  # written after the last round: the shutdown flush
        {"event": "rl_sampler_data_end", "sampler_id": sid, "time_unix": T0 + 402},
        {"event": "rl_sampler_leave", "sampler_id": sid, "incarnation": inc, "reason": "FINISHED",
         "time_unix": T0 + 403},
    ]


def _reducer(recs, source="store:sbx-b/6e78aaf0", **kw):
    r = Reducer(run="r", **kw)
    for i, rec in enumerate(recs):
        r.feed(rec, source=source, offset=i)
    return r


def test_groups_written_after_the_last_round_are_counted():
    r = _reducer(_flush_tape())
    asy = r.async_.view()
    s = asy["samplers"]["sbx-b"]
    # the rounds count 2 (the flushed group is in no round); the store holds 3
    assert s["groups"] == 3 and s["groups_source"] == "rl_agentic_group"
    assert asy["backlog"]["written"] == 3
    assert r.async_.last_write_ts("sbx-b") == T0 + 400
    assert sum(n for _t, n, _v in s["writes"]) == 3 and {v for *_x, v in s["writes"]} == {0}
    assert {w["incarnation"] for w in r.async_.agentic_writes("sbx-b")} == {"6e78aaf0"}


def test_a_group_record_read_twice_counts_once():
    recs = _flush_tape()
    r = _reducer(recs + [recs[-3]], source="store:sbx-b/6e78aaf0")
    assert r.async_.view()["samplers"]["sbx-b"]["groups"] == 3


def test_samplers_without_agentic_groups_keep_the_round_counts():
    recs = [{"event": "rl_sampler_start", "sampler_id": "s1", "time_unix": T0},
            _round("s1", 0, T0 + 10, 4), _round("s1", 1, T0 + 20, 2)]
    asy = _reducer(recs, source="t").async_.view()
    s = asy["samplers"]["s1"]
    assert s["groups"] == 6 and s["groups_source"] == "rl_sampler_round" and "writes" not in s
    assert asy["backlog"]["written"] == 6


def test_a_trainers_in_island_agentic_groups_are_not_sampler_writes():
    recs = [{"event": "rl_driver_start", "island_id": "t0", "time_unix": T0},
            {**_group(None, 0, T0 + 5, "p0"), "island_id": "t0"}]
    r = _reducer(recs, source="t")
    assert r.async_.agentic_writes("t0") is None


def _live_samplers(until_s=2400.0):
    recs = [{"event": "rl_sampler_start", "sampler_id": "s1", "incarnation": "a1", "time_unix": T0}]
    t, rid = T0 + 30, 0
    while t <= T0 + until_s:
        recs.append(_round("s1", rid, t, 0))
        recs.append({"event": "rl_resource_sample", "sampler_id": "s1", "time_unix": t, "available": True})
        t, rid = t + 30, rid + 1
    return recs


def _missing(r, now):
    return [a for a in r.overview(now=now)["alerts"] if a["rule"] == "trainer_missing"]


def test_sampler_only_turns_the_trainer_missing_alert_into_info():
    recs = _live_samplers()
    crit = _missing(_reducer(recs, source="t"), T0 + 2410)
    assert len(crit) == 1 and crit[0]["sev"] == 0 and "--sampler-only" in crit[0]["detail"]
    r = _reducer(recs, source="t")
    r.sampler_only = True
    info = _missing(r, T0 + 2410)
    assert len(info) == 1 and info[0]["sev"] == 2 and "by design" in info[0]["title"]


def _args(**kw):
    p = argparse.ArgumentParser()
    cli.add_parser(p.add_subparsers(dest="cmd"))
    return p.parse_args(["dashboard", "export", "-o", "x.html", *kw.pop("argv")])


def test_label_names_a_run_the_store_path_does_not():
    args = _args(argv=["--store", "s3://bucket/sbx/run1", "--label", "sbx-boat-1207", "--sampler-only"])
    r = cli._reducer(args)
    ov = r.overview(now=T0)
    assert ov["run"] == "sbx-boat-1207" and ov["run_from_label"] and not ov["run_inferred"]
    assert r.sampler_only and "--sampler-only" in r.commands["export"]
    # a runs/<run> store path (or --run) still names the run
    ov = cli._reducer(_args(argv=["--store", "s3://bucket/runs/r7", "--label", "X"])).overview(now=T0)
    assert ov["run"] == "r7" and not ov["run_from_label"]
    assert cli._reducer(_args(argv=["--store", "s3://bucket/sbx/run1"])).overview(now=T0)["run"] is None
