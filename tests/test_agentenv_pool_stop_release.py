"""A stopped Modal pool leaves no AgentENV microVMs, and an infrastructure retry
says why it failed. Fakes only: no gateway, no Modal, no GPU."""

from __future__ import annotations

import contextlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import httpx

from yeto.launch.pool import modal_provider as mp
from yeto.rl.harness.harbor import agentenv_labels as al


def _spec(tmp_path: Path, provider: str = "agentenv") -> dict:
    return {"event_tape": str(tmp_path / "tape" / "events.jsonl"),
            "agentic": {"max_in_flight": 4, "proxy": {"host": "127.0.0.1", "port": 18080},
                        "task_defaults": {"provider": provider}}}


def _payload(tmp_path: Path, provider: str = "agentenv", env: dict | None = None) -> dict:
    return {"spec": _spec(tmp_path, provider), "shard": "p5gs3-0", "run_prefix": "fleet-g3/", "bucket": "b",
            "env": dict(env or {})}


# -- the pool labels its microVMs with its run ---------------------------------------------

def test_an_agentenv_pool_without_a_run_label_labels_its_microvms_with_its_run_prefix(tmp_path):
    env = mp.agentic_payload(_payload(tmp_path), {"tasks_dir": "/t"})["env"]
    assert env["YETO_SANDBOX_RUN_LABEL"] == "fleet-g3" and env["HARBOR_ENV_TYPE"] == "agentenv"
    # the sampler's owner then exists (the shard and incarnation come from the sampler itself)
    owner = al.owner_from_env({**env, "YETO_SANDBOX_SHARD": "p5gs3-0", "YETO_SAMPLER_INCARNATION": "i1"})
    assert owner == al.Owner("fleet-g3", "p5gs3-0", "i1")


def test_a_label_the_operator_set_wins_and_other_providers_are_unchanged(tmp_path):
    own = mp.agentic_payload(_payload(tmp_path, env={"YETO_SANDBOX_RUN_LABEL": "mine"}), {})["env"]
    assert own["YETO_SANDBOX_RUN_LABEL"] == "mine"
    nc = mp.agentic_payload(_payload(tmp_path, env={"YETO_NC_RUN_PREFIX": "runs/x"}), {})["env"]
    assert "YETO_SANDBOX_RUN_LABEL" not in nc
    for provider in ("boat", "remote-docker"):
        env = mp.agentic_payload(_payload(tmp_path, provider), {})["env"]
        assert "YETO_SANDBOX_RUN_LABEL" not in env, provider


# -- the sweeps select only what they own ---------------------------------------------------

ROWS = [
    al.Listed("call-a", {"yeto_run": "fleet-g3", "yeto_shard": "p5gs3-0", "yeto_inc": "i1"}),
    al.Listed("call-b", {"yeto_run": "fleet-g3", "yeto_shard": "p5gs3-0", "yeto_inc": "i2"}),
    al.Listed("successor", {"yeto_run": "fleet-g3", "yeto_shard": "p5gs3-0", "yeto_inc": "i9"}),
    al.Listed("pool-shard-1", {"yeto_run": "fleet-g3", "yeto_shard": "p5gs3-1", "yeto_inc": "i5"}),
    al.Listed("other-pool", {"yeto_run": "fleet-g3", "yeto_shard": "p5gv3-0", "yeto_inc": "i1"}),
    al.Listed("prefix-pool", {"yeto_run": "fleet-g3", "yeto_shard": "p5gs3x-0", "yeto_inc": "i1"}),
    al.Listed("other-run", {"yeto_run": "fleet-g4", "yeto_shard": "p5gs3-0", "yeto_inc": "i1"}),
    al.Listed("colleague", {"owner": "someone"}),
]


class Gateway:
    def __init__(self, rows=ROWS):
        self.rows, self.deleted, self.queries = list(rows), [], []

    def list_sandboxes(self, metadata):
        self.queries.append(metadata)
        return self.rows  # a gateway that ignores the filter: every row is checked again

    def delete(self, sandbox_id):
        self.deleted.append(sandbox_id)
        self.rows = [r for r in self.rows if r.sandbox_id != sandbox_id]


def test_a_call_releases_only_its_shards_microvms_of_its_own_incarnations():
    gw = Gateway()
    assert al.release_incarnations(gw, "fleet-g3", "p5gs3-0", ["i1", "i2"]) == (["call-a", "call-b"], 2)
    assert gw.queries == [{"yeto_run": "fleet-g3", "yeto_shard": "p5gs3-0"}]
    assert al.release_incarnations(Gateway(), "fleet-g3", "p5gs3-0", []) == ([], 0)  # no incarnation: nothing


def test_a_stopped_pool_releases_every_microvm_of_its_own_shards_only():
    gw = Gateway()
    deleted, found = al.release_pool(gw, "fleet-g3", "p5gs3")
    assert deleted == ["call-a", "call-b", "successor", "pool-shard-1"] and found == 4
    assert gw.queries == [{"yeto_run": "fleet-g3"}]
    assert al.release_pool(Gateway(), "", "p5gs3") == ([], 0)


def test_a_failed_list_is_reported_never_raised():
    class Down:
        def list_sandboxes(self, metadata):
            raise RuntimeError("gateway down")

    assert al.release_pool(Down(), "fleet-g3", "p5gs3") is None
    assert al.release_incarnations(Down(), "fleet-g3", "p5gs3-0", ["i1"]) is None


def test_the_release_command_uses_the_process_client_and_the_env_run(monkeypatch, capsys):
    from yeto.rl.harness.harbor import agentenv_client as ac

    gw = Gateway()
    monkeypatch.setattr(ac, "process_client", lambda: gw)
    monkeypatch.setenv("YETO_SANDBOX_RUN_LABEL", "fleet-g3")
    assert al.main(["release", "--shard", "p5gs3-0", "--inc", "i2"]) == 0
    assert gw.deleted == ["call-b"]
    assert json.loads(capsys.readouterr().out)["released"] == 1


# -- the Modal call releases its microVMs as it ends -----------------------------------------

def test_the_call_knows_the_incarnations_whose_tape_it_wrote(tmp_path):
    spec = _spec(tmp_path)
    tape = Path(spec["event_tape"]).parent
    tape.mkdir()
    (tape / "events.old.jsonl").write_text("")
    before = mp.tape_files(spec)
    (tape / "events.i1.jsonl").write_text("")
    (tape / "events.i2.jsonl").write_text("")
    assert mp.call_incarnations(spec, before) == ["i1", "i2"]


class _Running:
    """A sampler still running when the call ends (Modal cancelled the call)."""

    returncode = None
    stderr = None

    def __init__(self, spec, tape_name="events.i1.jsonl", stop_after=None):
        self.spec, self.tape_name, self.signals, self.polls, self.stop_after = spec, tape_name, [], 0, stop_after
        Path(spec["event_tape"]).parent.mkdir(parents=True, exist_ok=True)

    def poll(self):
        self.polls += 1
        if self.polls == 1:  # the sampler starts and writes its tape
            (Path(self.spec["event_tape"]).parent / self.tape_name).write_text("")
        if self.polls == self.stop_after:
            raise KeyboardInterrupt  # the call's cancel lands in the function body
        return self.returncode

    def terminate(self):
        self.signals.append("TERM")
        self.returncode = -15

    def wait(self, timeout=None):
        return self.returncode

    def kill(self):
        self.signals.append("KILL")


@contextlib.contextmanager
def _forward(port):
    yield SimpleNamespace(url="https://tunnel.test")


def test_a_cancelled_call_stops_its_sampler_then_releases_its_microvms(tmp_path, monkeypatch):
    payload = mp.agentic_payload(_payload(tmp_path), {})
    proc = _Running(payload["spec"], stop_after=3)
    calls = []

    def run(cmd, **kw):
        calls.append((cmd, kw["env"]))
        return SimpleNamespace(returncode=0, stdout='{"released": 2}\n')

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setenv("AWS_ENDPOINT_URL", "https://e")
    try:
        mp.rollout_sampler_body(payload, popen=lambda *a, **k: proc, objects=SimpleNamespace(write=lambda k, v: None),
                                sleep=lambda s: None, root=str(tmp_path / "rollout"), forward=_forward)
    except KeyboardInterrupt:
        pass
    else:
        raise AssertionError("the cancel propagates")
    assert proc.signals == ["TERM"]  # no new trial starts behind the release
    [(cmd, env)] = calls
    assert cmd[1:] == ["-m", "yeto.rl.harness.harbor.agentenv_labels", "release", "--shard", "p5gs3-0",
                       "--inc", "i1"]
    assert env["YETO_SANDBOX_RUN_LABEL"] == "fleet-g3"  # the sampler's environment: its run, key and URLs


def test_a_call_of_another_provider_releases_nothing(tmp_path, monkeypatch):
    payload = mp.agentic_payload(_payload(tmp_path, "boat"), {})
    proc = _Running(payload["spec"], stop_after=3)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no release")))
    assert mp.release_call_sandboxes(payload, payload["env"], proc, set()) is None
    assert proc.signals == []


# -- the stopped pool releases what is left ---------------------------------------------------

class _Provider:
    harbor = "agentenv"

    def __init__(self, env=None):
        self.config = {"env": {"E2B_API_URL": "http://gw.test", **(env or {})}}

    def stop_app(self, why):
        return {"app": "a", "result": "stopped"}


def _ops(provider):
    ops = mp.ModalPoolOps.__new__(mp.ModalPoolOps)
    ops.cfg, ops.provider = {"run_prefix": "fleet-g3", "shard_base": "p5gs3"}, provider
    return ops


_real = mp.release_pool_sandboxes


def test_the_pool_end_releases_its_shards_microvms(monkeypatch):
    gw = Gateway()
    monkeypatch.setattr(mp, "release_pool_sandboxes",
                        lambda cfg, section, harbor: _real(cfg, section, harbor, client=gw))
    out = _ops(_Provider()).pool_ended("pool-stop")
    assert out["result"] == "stopped" and out["sandboxes"]["removed"] == 4
    assert gw.deleted == ["call-a", "call-b", "successor", "pool-shard-1"]


def test_without_a_key_here_the_pool_end_fails_loudly(monkeypatch, capsys):
    for name in ("AGENTENV_API_KEY", "E2B_API_KEY", "AGENTENV_API_KEY_FILE"):
        monkeypatch.delenv(name, raising=False)
    out = _ops(_Provider()).pool_ended("pool-stop")
    assert out["sandboxes"]["result"] == "failed" and out["sandboxes"]["why"].startswith("no AgentENV key here")
    assert "CRITICAL: pool p5gs3: AgentENV microVMs of run fleet-g3 not swept" in capsys.readouterr().err
    boat = _Provider()
    boat.harbor = "boat"
    assert _ops(boat).pool_ended("pool-stop") == {"app": "a", "result": "stopped"}  # unchanged


def test_without_a_gateway_url_the_pool_end_fails_loudly(monkeypatch):
    for name in ("AGENTENV_API_URL", "E2B_API_URL"):
        monkeypatch.delenv(name, raising=False)
    out = _real({"run_prefix": "fleet-g3", "shard_base": "p5gs3"}, {"env": {}}, "agentenv",
                environ={"AGENTENV_API_KEY": "fake-gateway-key"})
    assert out["result"] == "failed" and "gateway URL" in out["why"]


def test_the_pool_end_sweeps_over_rest_without_the_e2b_sdk(monkeypatch):
    """The controller needs no ``e2b`` (the control host's venv has no agentenv extra)."""
    import builtins

    real_import = builtins.__import__

    def no_e2b(name, *a, **k):
        if name == "e2b" or name.startswith("e2b."):
            raise ModuleNotFoundError(name)
        return real_import(name, *a, **k)

    gw = Gateway()
    made = {}

    class Rest:
        def __init__(self, *, api_url, request_timeout_s, environ):
            made.update(url=api_url, key=environ["AGENTENV_API_KEY"])

        list_sandboxes, delete = gw.list_sandboxes, gw.delete

    from yeto.rl.harness.harbor import agentenv_client as ac
    monkeypatch.setattr(builtins, "__import__", no_e2b)
    monkeypatch.setattr(ac, "RestSweepClient", Rest)
    out = _real({"run_prefix": "fleet-g3", "shard_base": "p5gs3"}, _Provider().config, "agentenv",
                environ={"AGENTENV_API_KEY": "fake-gateway-key"})
    assert out == {"run": "fleet-g3", "shard_base": "p5gs3", "removed": 4, "found": 4, "result": "released"}
    assert made == {"url": "http://gw.test", "key": "fake-gateway-key"}


def test_microvms_still_listed_after_the_sweep_are_named(capsys):
    class Stuck(Gateway):
        def delete(self, sandbox_id):
            if sandbox_id == "successor":
                raise RuntimeError("gateway refused")
            super().delete(sandbox_id)

    gw = Stuck()
    out = _real({"run_prefix": "fleet-g3", "shard_base": "p5gs3"}, {"env": {}}, "agentenv", client=gw)
    assert out["result"] == "left" and out["left"] == ["successor"] and out["removed"] == 3
    assert "CRITICAL: pool p5gs3: 1 AgentENV microVM(s) of run fleet-g3 left" in capsys.readouterr().err


# -- the REST sweep client (no e2b) ------------------------------------------------------

class _Opener:
    def __init__(self, listing, missing=()):
        self.listing, self.missing, self.requests = listing, set(missing), []

    def open(self, req, timeout=None):
        import io
        import urllib.error

        self.requests.append((req.get_method(), req.full_url, req.get_header("X-api-key")))
        if req.get_method() == "DELETE":
            if req.full_url.rsplit("/", 1)[1] in self.missing:
                raise urllib.error.HTTPError(req.full_url, 404, "gone", {}, io.BytesIO(b""))
            return contextlib.nullcontext(io.BytesIO(b""))
        return contextlib.nullcontext(io.BytesIO(json.dumps(self.listing).encode()))


def test_the_rest_sweep_client_lists_by_metadata_and_deletes_by_id():
    from yeto.rl.harness.harbor.agentenv_client import RestSweepClient

    opener = _Opener([{"sandboxID": "sb1", "metadata": {"yeto_run": "fleet-g3", "yeto_shard": "p5gs3-0"}},
                      {"sandboxID": "nometa"}], missing={"sb2"})
    client = RestSweepClient(api_url="http://gw.test/", environ={"AGENTENV_API_KEY": "fake-gateway-key"},
                             opener=opener)
    rows = client.list_sandboxes({"yeto_run": "fleet-g3"})
    assert [r.sandbox_id for r in rows] == ["sb1"]
    client.delete("sb1")
    client.delete("sb2")  # already gone: not an error
    assert opener.requests == [
        ("GET", "http://gw.test/v2/sandboxes?state=running&state=paused&limit=100&metadata=yeto_run%3Dfleet-g3",
         "fake-gateway-key"),
        ("DELETE", "http://gw.test/sandboxes/sb1", "fake-gateway-key"),
        ("DELETE", "http://gw.test/sandboxes/sb2", "fake-gateway-key")]


class _StatefulGateway:
    """An E2B-style gateway after an aenv restart: ``GET /sandboxes`` lists running
    sandboxes only; ``GET /v2/sandboxes`` honours ``state`` and pages by ``x-next-token``.
    ``forms`` are the ``state`` forms it takes (the AgentENV gateway: repeated only; a
    comma form is a 400); "none" is a query without ``state`` (running only, as E2B)."""

    def __init__(self, rows, *, v2=True, page=1, forms=("repeated", "none")):
        self.rows, self.v2, self.page, self.requests = {r["sandboxID"]: r for r in rows}, v2, page, []
        self.forms = set(forms)

    def open(self, req, timeout=None):
        import io
        import urllib.error
        from urllib.parse import parse_qs, urlsplit

        url = urlsplit(req.full_url)
        multi = parse_qs(url.query)
        q = {k: ",".join(v) if k == "state" else v[0] for k, v in multi.items()}
        given = multi.get("state", [])
        q["_form"] = "none" if not given else "comma" if any("," in v for v in given) else "repeated"
        self.requests.append((req.get_method(), url.path, q))
        if req.get_method() == "DELETE":
            sid = url.path.rsplit("/", 1)[1]
            if self.rows.pop(sid, None) is None:
                raise urllib.error.HTTPError(req.full_url, 404, "gone", {}, io.BytesIO(b""))
            return contextlib.nullcontext(io.BytesIO(b""))
        if url.path == "/sandboxes":
            states = {"running"}
        elif url.path == "/v2/sandboxes" and self.v2:
            form = q["_form"]
            if form not in self.forms:
                raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {}, io.BytesIO(b"Bad Request"))
            states = {"running", "paused"} if form == "none" and "all" in self.forms else (
                {"running"} if form == "none" else {s for v in given for s in v.split(",")})
        else:
            raise urllib.error.HTTPError(req.full_url, 404, "no route", {}, io.BytesIO(b""))
        rows = [r for r in self.rows.values() if r["state"] in states]
        start = int(q.get("nextToken") or 0)
        chunk = rows[start:start + self.page] if url.path == "/v2/sandboxes" else rows
        resp = io.BytesIO(json.dumps(chunk).encode())
        more = url.path == "/v2/sandboxes" and start + self.page < len(rows)
        resp.headers = {"x-next-token": str(start + self.page)} if more else {}
        return contextlib.nullcontext(resp)


def _paused_rows():
    meta = {"yeto_run": "ocl/trainer1", "yeto_shard": "ocls-i1-0", "yeto_inc": "1c1e6b81", "yeto_name": "t"}
    return [{"sandboxID": "paused-a", "state": "paused", "metadata": dict(meta)},
            {"sandboxID": "paused-b", "state": "paused", "metadata": dict(meta)},
            {"sandboxID": "running-c", "state": "running", "metadata": dict(meta)},
            {"sandboxID": "other-run", "state": "paused", "metadata": {**meta, "yeto_run": "someone-else"}},
            {"sandboxID": "other-pool", "state": "paused", "metadata": {**meta, "yeto_shard": "zzz-0"}}]


def _rest(gw):
    from yeto.rl.harness.harbor.agentenv_client import RestSweepClient

    return RestSweepClient(api_url="http://gw.test", environ={"AGENTENV_API_KEY": "fake-gateway-key"}, opener=gw)


def test_the_pool_end_deletes_paused_microvms_and_checks_every_state():
    gw = _StatefulGateway(_paused_rows())
    out = _real({"run_prefix": "ocl/trainer1", "shard_base": "ocls-i1"}, {"env": {}}, "agentenv", client=_rest(gw))
    assert out["result"] == "released" and out["removed"] == 3 and out["found"] == 3
    assert sorted(gw.rows) == ["other-pool", "other-run"]  # never another run's or pool's
    lists = [q for m, p, q in gw.requests if m == "GET"]
    assert lists and all(q["state"] == "running,paused" and q["_form"] == "repeated" for q in lists)


def test_a_paused_microvm_the_delete_misses_is_reported_left(capsys):
    class Sticky(_StatefulGateway):
        def open(self, req, timeout=None):
            if req.get_method() == "DELETE" and req.full_url.endswith("/paused-a"):
                import io
                self.requests.append(("DELETE", "/sandboxes/paused-a", {}))
                return contextlib.nullcontext(io.BytesIO(b""))  # 2xx but the sandbox stays
            return super().open(req, timeout)

    gw = Sticky(_paused_rows())
    out = _real({"run_prefix": "ocl/trainer1", "shard_base": "ocls-i1"}, {"env": {}}, "agentenv", client=_rest(gw))
    assert out["result"] == "left" and out["left"] == ["paused-a"]
    assert "CRITICAL: pool ocls-i1: 1 AgentENV microVM(s)" in capsys.readouterr().err


def test_the_legacy_list_misses_paused_microvms_the_v2_list_pages_through_them():
    rows = _paused_rows()
    legacy = _rest(_StatefulGateway(rows, v2=False))
    assert [r.sandbox_id for r in legacy.list_sandboxes({"yeto_run": "ocl/trainer1"})] == ["running-c"]
    gw = _StatefulGateway(rows, page=2)
    got = _rest(gw).list_sandboxes({"yeto_run": "ocl/trainer1"})
    assert {r.sandbox_id: r.state for r in got} == {r["sandboxID"]: r["state"] for r in rows}
    assert [q.get("nextToken") for m, p, q in gw.requests] == [None, "2", "4"]


def test_the_incarnation_release_deletes_paused_microvms_of_its_incarnation_only():
    rows = _paused_rows() + [{"sandboxID": "successor", "state": "paused",
                              "metadata": {"yeto_run": "ocl/trainer1", "yeto_shard": "ocls-i1-0", "yeto_inc": "new"}}]
    gw = _StatefulGateway(rows)
    deleted, found = al.release_incarnations(_rest(gw), "ocl/trainer1", "ocls-i1-0", ["1c1e6b81"])
    assert sorted(deleted) == ["paused-a", "paused-b", "running-c"] and found == 3
    assert sorted(gw.rows) == ["other-pool", "other-run", "successor"]


_OCL = ("ocl/trainer1", "ocls-i1")


def test_the_agentenv_gateway_rejects_the_comma_state_form_the_list_repeats_state():
    gw = _StatefulGateway(_paused_rows())  # AgentENV v0.2.5: comma 400, repeated 200
    got = _rest(gw).list_sandboxes({"yeto_run": "ocl/trainer1"})
    assert {r.sandbox_id for r in got} == {r["sandboxID"] for r in _paused_rows()}
    assert {q["_form"] for m, p, q in gw.requests} == {"repeated"} and len(gw.requests) == 5  # 5 pages
    # metadata is itself a query string (as the E2B SDK sends it): "/" stays encoded after
    # the query's own decode, and one more decode gives the label back
    assert gw.requests[0][2]["limit"] == "100" and gw.requests[0][2]["metadata"] == "yeto_run=ocl%2Ftrainer1"
    from urllib.parse import parse_qs
    assert parse_qs(gw.requests[0][2]["metadata"]) == {"yeto_run": ["ocl/trainer1"]}


def test_a_gateway_taking_the_comma_form_only_is_listed_after_one_400():
    gw = _StatefulGateway(_paused_rows(), forms=("comma",), page=2)
    out = _real({"run_prefix": _OCL[0], "shard_base": _OCL[1]}, {"env": {}}, "agentenv", client=_rest(gw))
    assert out["result"] == "released" and out["removed"] == 3
    assert sorted(gw.rows) == ["other-pool", "other-run"]
    assert [q["_form"] for m, p, q in gw.requests if m == "GET"][:2] == ["repeated", "comma"]


def test_a_gateway_rejecting_every_state_form_is_listed_without_state_and_filtered_here():
    rows = _paused_rows() + [{"sandboxID": "dead", "state": "killed",
                              "metadata": {"yeto_run": "ocl/trainer1", "yeto_shard": "ocls-i1-0", "yeto_inc": "1c1e6b81"}}]
    gw = _StatefulGateway(rows, forms=("none", "all"))
    got = _rest(gw).list_sandboxes({"yeto_run": "ocl/trainer1"})
    assert sorted(r.sandbox_id for r in got) == sorted(r["sandboxID"] for r in _paused_rows())  # never "dead"
    assert [q["_form"] for m, p, q in gw.requests][:3] == ["repeated", "comma", "none"]
    assert {q["_form"] for m, p, q in gw.requests[2:]} == {"none"}


def test_a_gateway_rejecting_every_list_query_fails_the_pool_end_critical(caplog):
    gw = _StatefulGateway(_paused_rows(), forms=())
    with caplog.at_level("CRITICAL"):
        out = _real({"run_prefix": _OCL[0], "shard_base": _OCL[1]}, {"env": {}}, "agentenv", client=_rest(gw))
    assert out["result"] == "failed" and out["why"] == "list failed"
    assert any(r.levelname == "CRITICAL" and "every /v2/sandboxes state form" in r.getMessage() for r in caplog.records)
    assert len(gw.rows) == 5 and not [m for m, p, q in gw.requests if m == "DELETE"]


def test_the_incarnation_release_and_untracked_sweep_list_through_the_agentenv_gateway():
    rows = _paused_rows() + [{"sandboxID": "successor", "state": "paused",
                              "metadata": {"yeto_run": "ocl/trainer1", "yeto_shard": "ocls-i1-0", "yeto_inc": "new"}}]
    gw = _StatefulGateway(rows)
    deleted, found = al.release_incarnations(_rest(gw), "ocl/trainer1", "ocls-i1-0", ["1c1e6b81"])
    assert sorted(deleted) == ["paused-a", "paused-b", "running-c"] and found == 3
    assert sorted(gw.rows) == ["other-pool", "other-run", "successor"]
    # the periodic sweep (#984): this incarnation's old untracked microVMs, running and paused
    meta = {"yeto_run": "ocl/trainer1", "yeto_shard": "ocls-i1-0", "yeto_inc": "cur", "yeto_name": "t"}
    old = "2026-11-30T00:00:00Z"
    gw2 = _StatefulGateway([{"sandboxID": "p", "state": "paused", "metadata": dict(meta), "startedAt": old},
                            {"sandboxID": "r", "state": "running", "metadata": dict(meta), "startedAt": old},
                            {"sandboxID": "x", "state": "paused", "metadata": {**meta, "yeto_run": "someone-else"},
                             "startedAt": old}])
    swept = al.sweep_untracked(_rest(gw2), al.Owner("ocl/trainer1", "ocls-i1-0", "cur"), tracked_ids=(),
                               creating_names=(), grace_s=900, now=1_900_000_000.0)
    assert sorted(swept) == ["p", "r"] and sorted(gw2.rows) == ["x"]
    assert all(q["_form"] == "repeated" for m, p, q in gw2.requests if m == "GET")


def test_the_sdk_client_list_falls_back_on_a_400(monkeypatch):
    from yeto.rl.harness.harbor import agentenv_client as ac

    seen = []

    def fake_get(url, params=None, **kw):
        seen.append(list(params))
        code = 400 if any("," in v for k, v in params if k == "state") else 200
        return httpx.Response(code, json=[{"sandboxID": "p", "state": "paused", "metadata": {}}] if code == 200 else None,
                              request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", fake_get)
    client = ac.SdkAgentenvClient.__new__(ac.SdkAgentenvClient)
    client._api_url, client._api_key, client._request_timeout_s = "http://gw.test", "k", 5.0
    assert [r.sandbox_id for r in client.list_sandboxes({"yeto_run": "r"})] == ["p"]
    assert seen[0][:2] == [("state", "running"), ("state", "paused")]


# -- the dry run refuses a controller that could not sweep -------------------------------

def test_the_dry_run_asks_for_the_sweep_key_and_url_on_the_controller(tmp_path):
    def cfg_of(provider):
        path = tmp_path / f"spec-{provider}.json"
        path.write_text(json.dumps(_spec(tmp_path, provider)))
        return {"spec": str(path)}

    cfg = cfg_of("agentenv")
    with_url = {"env": {"E2B_API_URL": "http://gw.test"}}
    assert any("AGENTENV_API_KEY" in p for p in mp.sweep_problems(cfg, with_url, environ={}))
    assert any("gateway URL" in p for p in mp.sweep_problems(cfg, {"env": {}}, environ={"AGENTENV_API_KEY": "k"}))
    assert mp.sweep_problems(cfg, with_url, environ={"AGENTENV_API_KEY": "k"}) == []
    assert mp.sweep_problems(cfg_of("boat"), {"env": {}}, environ={}) == []


# -- SIGTERM on the container still releases the call's microVMs -------------------------

def test_a_sigterm_on_the_container_runs_the_release(tmp_path, monkeypatch):
    import os
    import signal

    payload = mp.agentic_payload(_payload(tmp_path), {})
    proc = _Running(payload["spec"], stop_after=99)
    polls = {"n": 0}
    real_poll = proc.poll

    def poll():
        polls["n"] += 1
        if polls["n"] == 3:
            os.kill(os.getpid(), signal.SIGTERM)  # the app's stop
        return real_poll()

    proc.poll = poll
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: calls.append(cmd) or
                        SimpleNamespace(returncode=0, stdout='{"released": 1}\n'))
    monkeypatch.setenv("AWS_ENDPOINT_URL", "https://e")
    before = signal.getsignal(signal.SIGTERM)
    try:
        mp.rollout_sampler_body(payload, popen=lambda *a, **k: proc, objects=SimpleNamespace(write=lambda k, v: None),
                                sleep=lambda s: None, root=str(tmp_path / "rollout"), forward=_forward)
    except mp.ContainerStopped:
        pass
    else:
        raise AssertionError("the stop propagates")
    assert proc.signals == ["TERM"] and len(calls) == 1 and "release" in calls[0]
    assert signal.getsignal(signal.SIGTERM) is before  # restored


def test_the_pool_label_follows_the_operators_run_label():
    gw = Gateway([al.Listed("x", {"yeto_run": "mine", "yeto_shard": "p5gs3-0", "yeto_inc": "i"})])
    out = _real({"run_prefix": "fleet-g3", "shard_base": "p5gs3"}, {"env": {"YETO_SANDBOX_RUN_LABEL": "mine"}},
                "agentenv", client=gw)
    assert out["removed"] == 1 and gw.deleted == ["x"]


# -- a retry says why the trial failed -------------------------------------------------

def _finished(*, exc_type=None, message="", error_detail=""):
    from yeto.rl.agentic import Outcome
    from yeto.rl.agentic.types import TrialVerdict

    verdict = None if exc_type is None else TrialVerdict(rewards=None, exception_type=exc_type, exception_message=message)
    trajectory = SimpleNamespace(outcome=Outcome.ABORTED, reason=exc_type or "AgentenvError", verdict=verdict,
                                 error_detail=error_detail)
    return SimpleNamespace(trajectory=trajectory, turns=())


def test_the_retry_detail_is_short_and_carries_no_secret_or_url_token(monkeypatch):
    from yeto.rl.engine.agentic_round import retry_error

    monkeypatch.setenv("AGENTENV_API_KEY", "fake-gateway-key-0123456789abcdef")
    message = ("agentenv create failed: ConnectError: [Errno -3] Temporary failure in name resolution "
               "https://user:pw@gw.example.dev/sandboxes/abc/t0ken-in-path?sig=s3cr3t "
               "api_key=fake-gateway-key-0123456789abcdef " + "x" * 400)
    error_type, detail = retry_error(_finished(exc_type="AgentenvError", message=message), "AgentenvError")
    assert error_type == "AgentenvError"
    assert detail.startswith("agentenv create failed: ConnectError: [Errno -3] Temporary failure in name resolution")
    assert "https://gw.example.dev " in detail
    for secret in ("t0ken-in-path", "s3cr3t", "fake-gateway-key", "pw@", "user:"):
        assert secret not in detail, secret
    assert len(detail) <= 200 and "\n" not in detail


def test_a_harness_exception_without_a_verdict_still_gives_its_message():
    from yeto.rl.engine.agentic_round import retry_error

    assert retry_error(_finished(error_detail="Server disconnected\nwithout a response"), "AgentenvError") == (
        "AgentenvError", "Server disconnected without a response")
    assert retry_error(_finished(), "AgentenvError") == ("AgentenvError", "")


def test_the_runner_keeps_the_harness_exception_message():
    import asyncio

    from yeto.rl.agentic import runner

    class Harness:
        async def run(self, task, endpoint):
            raise RuntimeError("sandbox lost: Server disconnected")

    task = SimpleNamespace(task_id="t", budget=SimpleNamespace(wall_clock_s=30.0))
    verdict, reason, detail = asyncio.run(runner._run_capped(task, Harness(), "http://x"))
    assert (verdict, reason, detail) == (None, "RuntimeError", "sandbox lost: Server disconnected")
    trajectory = runner._aborted(task, reason, policy_version=None, detail=detail)
    assert trajectory.error_detail == detail and "error_detail" not in str(trajectory.to_metadata())


def test_a_transport_error_keeps_its_message_in_the_client_error(monkeypatch):
    import sys
    import types

    import pytest

    from yeto.rl.harness.harbor.agentenv_client import AgentenvError, SdkAgentenvClient

    monkeypatch.setitem(sys.modules, "e2b", types.SimpleNamespace(Sandbox=object))

    def post(url, **kw):
        raise httpx.ConnectError("[Errno 8] nodename nor servname provided, or not known")

    monkeypatch.setattr(httpx, "post", post)
    client = SdkAgentenvClient(api_key="k" * 20, api_url="http://gw.test", sandbox_url="http://gw.test",
                               request_timeout_s=1.0, cold_start=False, secure=True)
    with pytest.raises(AgentenvError) as raised:
        client.create(template="t", ttl_seconds=60, metadata=None, env=None, idempotency_key="i")
    assert str(raised.value) == ("agentenv create failed: ConnectError: [Errno 8] nodename nor servname provided, "
                                 "or not known")
