"""AgentENV gateways with several worker nodes: a create refused as image not found when the
nodes share no snapshot repository (``AgentenvImageNotOnNode``), and ``yeto sandbox doctor``
(fakes only; no gateway)."""

from __future__ import annotations

import sys
import threading
import time
import types
from types import SimpleNamespace

import httpx
import pytest
from test_sandbox_agentenv_ops import HK, KEY, _cfg, _gw, _parser, _seed

from yeto.rl.engine.store_dispense import DirObjects
from yeto.rl.harness.harbor import agentenv_client
from yeto.rl.harness.harbor.agentenv_client import (
    AgentenvError,
    AgentenvImageNotOnNode,
    SdkAgentenvClient,
)
from yeto.sandbox import agentenv_doctor as doc
from yeto.sandbox import agentenv_ops as ao
from yeto.sandbox import cli as sandbox_cli
from yeto.sandbox import ops as sandbox_ops

IMAGE = "aenv/eprint-2026-2154:3f9a1c0d"
BY_TAG = "image tag 'eprint-2026-2154:3f9a1c0d' was not found"
BY_DIGEST = "published OverlayBD image 'sha256:" + "ab" * 32 + "' was not found"


# ------------------------------------------------------------- the refusal texts


@pytest.mark.parametrize("text,expected", [
    (BY_TAG, True),
    (BY_DIGEST, True),
    ('{"code":400,"message":"' + BY_TAG + '"}', True),
    (f"HTTP 400: Image {IMAGE} Was Not Found", True),
    ("the node is out of space", False),
    ("smaller than base virtual size; shrinking is disabled", False),
    ("template 'x' was not found", False),
    ("", False),
])
def test_any_missing_image_text(text, expected):
    assert agentenv_client.text_names_any_missing_image(text) is expected


# ------------------------------------------------------- the client's classification


@pytest.fixture
def no_e2b(monkeypatch):
    module = types.ModuleType("e2b")
    module.Sandbox = object
    monkeypatch.setitem(sys.modules, "e2b", module)
    monkeypatch.delenv(agentenv_client.INSECURE_ENV, raising=False)


class _Gateway:
    """``httpx.post`` refuses every create with ``status`` / ``text``; ``httpx.get /nodes``
    answers ``nodes`` (a list, an HTTP status, or an exception to raise)."""

    def __init__(self, status, text, nodes):
        self.status, self.text, self.nodes, self.node_calls = status, text, nodes, 0

    def post(self, url, *, json, headers, timeout, trust_env):
        return httpx.Response(self.status, text=self.text, request=httpx.Request("POST", url))

    def get(self, url, *, headers, timeout, trust_env):
        assert url.endswith("/nodes") and headers["X-API-Key"] == "secret-key-1" and trust_env is False
        self.node_calls += 1
        if isinstance(self.nodes, Exception):
            raise self.nodes
        if isinstance(self.nodes, int):
            return httpx.Response(self.nodes, text="no", request=httpx.Request("GET", url))
        return httpx.Response(200, json=self.nodes, request=httpx.Request("GET", url))


def _create(monkeypatch, gateway, image=IMAGE):
    monkeypatch.setattr(httpx, "post", gateway.post)
    monkeypatch.setattr(httpx, "get", gateway.get)
    client = SdkAgentenvClient(api_key="secret-key-1", api_url="http://gw.test", cold_start=True)
    with pytest.raises(AgentenvError) as err:
        client.create(template=image, ttl_seconds=60, metadata=None, env=None, idempotency_key="i")
    return client, err.value


TWO = [{"id": "n1", "status": "ready"}, {"id": "n2", "status": "ready"}]


@pytest.mark.parametrize("text", [BY_TAG, BY_DIGEST])
def test_multi_node_missing_image_names_the_shared_repository(no_e2b, monkeypatch, text):
    _, error = _create(monkeypatch, _Gateway(400, text, TWO))
    assert type(error) is AgentenvImageNotOnNode and error.status == 400
    message = str(error)
    assert message.startswith("agentenv cold start failed: HTTP 400: ")
    assert "2 worker nodes" in message and 'repository_backend = "oss"' in message
    assert "[backend.posix_fs] snapshot_store" in message and "static-multi-node.md" in message
    assert "starting.md" in message and "yeto sandbox doctor" in message
    assert "secret-key-1" not in message


def test_multi_node_tag_refusal_still_matches_the_image(no_e2b, monkeypatch):
    _, error = _create(monkeypatch, _Gateway(400, BY_TAG, TWO))
    assert error.missing_image(IMAGE) and agentenv_client.is_missing_image(error, IMAGE)


@pytest.mark.parametrize("nodes", [[{"id": "n1"}], 500, httpx.ConnectError("down"), {"not": "a list"}])
def test_single_or_unknown_node_count_keeps_the_old_error(no_e2b, monkeypatch, nodes):
    _, error = _create(monkeypatch, _Gateway(400, BY_TAG, nodes))
    assert type(error) is AgentenvError
    assert "aenv build --image" in str(error) and "repository_backend" not in str(error)


@pytest.mark.parametrize("status,text", [(500, BY_TAG), (400, "the node is out of space"), (429, BY_TAG)])
def test_other_refusals_never_ask_for_nodes(no_e2b, monkeypatch, status, text):
    gateway = _Gateway(status, text, TWO)
    _, error = _create(monkeypatch, gateway)
    assert not isinstance(error, AgentenvImageNotOnNode) and gateway.node_calls == 0


def test_node_count_is_kept_a_while(no_e2b, monkeypatch):
    gateway = _Gateway(400, BY_TAG, TWO)
    client, _ = _create(monkeypatch, gateway)
    with pytest.raises(AgentenvImageNotOnNode):
        client.create(template=IMAGE, ttl_seconds=60, metadata=None, env=None, idempotency_key="j")
    assert gateway.node_calls == 1


# ------------------------------------------------ infra in validate and in a sampler


def test_validate_records_it_as_infra_not_a_task_problem():
    assert "AgentenvImageNotOnNode" not in ao.DEFINITION_EXCEPTIONS
    message = "AgentenvImageNotOnNode: agentenv cold start failed: HTTP 400: " + BY_TAG
    res = sandbox_ops.judge(lambda agent: (None, message, False) if agent == "oracle" else (0.0, None, False),
                            items=True)
    assert res["passed"] is None and res["reason"].startswith("infra: AgentenvImageNotOnNode")
    assert ao.item_of(res["reason"]) is None  # no [Cn] item: not in the task problems list


def test_a_sampler_retries_it_as_infra_and_not_as_unreachable():
    from yeto.rl.agentic import AgentTask, AgentTrajectory, Outcome, TrialVerdict
    from yeto.rl.engine import agentic_round as ar

    task = AgentTask(task_id="t", agent="codex", provider="agentenv")
    verdict = TrialVerdict(rewards=None, exception_type="AgentenvImageNotOnNode",
                           exception_message="agentenv cold start failed: HTTP 400: " + BY_TAG)
    finished = type("Finished", (), {"turns": (), "trajectory": AgentTrajectory(
        task=task, outcome=Outcome.ABORTED, reward=0.0, reason="AgentenvImageNotOnNode", verdict=verdict)})()
    assert ar.infra_failure(finished) == "AgentenvImageNotOnNode"
    assert not ar.definition_error(finished) and not ar.gateway_unreachable(finished)


# --------------------------------------------------------------------- the doctor


class _FakeClient:
    """Creates ids ``sb<n>`` unless ``refuse(n)`` returns an exception; records deletes;
    lists what is live (for the labelled sweep)."""

    def __init__(self, refuse=None, delay=None):
        self.refuse, self.delay = refuse or (lambda n: None), delay or (lambda n: 0.0)
        self.lock = threading.Lock()
        self.n = 0
        self.live: dict[str, dict] = {}
        self.deleted: list[str] = []
        self.metadata: list[dict] = []

    def create(self, *, template, ttl_seconds, metadata, env, idempotency_key, **_):
        with self.lock:
            n, self.n = self.n, self.n + 1
            self.metadata.append(dict(metadata))
        time.sleep(self.delay(n))
        exc = self.refuse(n)
        if exc is not None:
            raise exc
        assert template == IMAGE and ttl_seconds == doc.DOCTOR_TTL_S
        sid = f"sb{n}"
        with self.lock:
            self.live[sid] = dict(metadata)
        return sid

    def delete(self, sid):
        with self.lock:
            self.live.pop(sid, None)
            self.deleted.append(sid)

    def list_sandboxes(self, metadata):
        with self.lock:
            return [{"sandboxID": sid, "metadata": md, "state": "running"} for sid, md in self.live.items()]


def _nodes(*counts):
    return [{"id": f"n{i}", "status": "ready", "sandboxCount": c} for i, c in enumerate(counts, start=1)]


def _reader(*reads):
    seq = list(reads)
    return lambda _gw: seq.pop(0) if len(seq) > 1 else seq[0]


def test_doctor_passes_and_deletes_everything():
    client = _FakeClient()
    report = doc.run_doctor(_gw(), image=IMAGE, run="r1", client_factory=lambda gw: client,
                            nodes_reader=_reader((_nodes(0, 1), None), (_nodes(2, 3), None)))
    assert report["ok"] is True and report["status"] == "passed"
    assert report["count"] == 4 and report["created"] == 4 and report["deleted"] == 4
    assert client.live == {} and sorted(client.deleted) == ["sb0", "sb1", "sb2", "sb3"]
    assert report["spread"] == {"n1": 2, "n2": 2} and "warning" not in report
    # an even spread the counts fully account for: read once, trusted, nothing to qualify
    assert report["spread_trusted"] is True and report["spread_total"] == 4 and report["spread_reads"] == 1
    assert "spread_note" not in report and "advisory" not in doc.brief(report)
    owner = report["owner"]
    assert owner["shard"] == "doctor-gw1" and all(m == {"yeto_run": "r1", "yeto_shard": "doctor-gw1",
                                                        "yeto_inc": owner["inc"]} for m in client.metadata)
    assert "PASSED" in doc.brief(report)


def test_doctor_warns_when_every_microvm_landed_on_one_node():
    report = doc.run_doctor(_gw(), image=IMAGE, run="r1", client_factory=lambda gw: _FakeClient(),
                            nodes_reader=_reader((_nodes(0, 0), None), (_nodes(4, 0), None)))
    assert report["ok"] is True and "one node only" in report["warning"]
    assert report["spread_trusted"] is True and report["spread"] == {"n1": 4, "n2": 0}


def test_doctor_waits_for_the_node_counts_to_catch_up_before_reading_them_as_one_node():
    """A node reports its sandbox count to the gateway every few seconds, so the first read
    after the creates can miss some: the doctor reads again until they add up, and the real
    one-node pile-up is still reported."""
    sleeps: list[float] = []
    report = doc.run_doctor(_gw(), image=IMAGE, run="r1", client_factory=lambda gw: _FakeClient(), sleep=sleeps.append,
                            nodes_reader=_reader((_nodes(0, 0), None), (_nodes(1, 0), None), (_nodes(4, 0), None)))
    assert report["ok"] is True and "one node only" in report["warning"]
    assert report["spread"] == {"n1": 4, "n2": 0} and report["spread_trusted"] is True
    assert report["spread_reads"] == 2 and sleeps == [doc.SPREAD_SETTLE_SLEEP_S]


def test_doctor_does_not_claim_one_node_while_other_load_moves_the_counts():
    """Measured 12-07 on two nodes: a concurrent e2e run was creating and deleting sandboxes,
    so the increment covered 2 of the doctor's 4 microVMs and the report claimed w2:2 / w3:0.
    The increment no longer accounts for the creates, so it is advisory and raises no warning."""
    sleeps: list[float] = []
    report = doc.run_doctor(_gw(), image=IMAGE, run="r1", client_factory=lambda gw: _FakeClient(), sleep=sleeps.append,
                            nodes_reader=_reader((_nodes(0, 2), None), (_nodes(2, 2), None)))
    assert report["ok"] is True and report["status"] == "passed" and report["created"] == 4
    assert "warning" not in report  # the false "sandboxes on one node only" is gone
    assert report["spread"] == {"n1": 2, "n2": 0} and report["spread_total"] == 2
    assert report["spread_trusted"] is False and "advisory" in report["spread_note"]
    assert report["spread_reads"] == doc.SPREAD_SETTLE_READS  # gave up after the cap, held no longer
    assert sleeps == [doc.SPREAD_SETTLE_SLEEP_S] * (doc.SPREAD_SETTLE_READS - 1)
    lines = doc.brief(report)
    assert "WARNING" not in lines and "added per node: n1 +2, n2 +0 (advisory)" in lines and "note: " in lines


def test_doctor_spread_is_advisory_when_a_node_lost_sandboxes_even_if_the_total_adds_up():
    """Other load deleting microVMs can leave the sum right and the attribution wrong: a node
    whose count went down was not touched by this check, so nothing is read out of the numbers."""
    report = doc.run_doctor(_gw(), image=IMAGE, run="r1", client_factory=lambda gw: _FakeClient(),
                            sleep=lambda _s: None,
                            nodes_reader=_reader((_nodes(0, 2), None), (_nodes(6, 0), None)))
    assert report["ok"] is True and report["spread"] == {"n1": 6, "n2": -2} and report["spread_total"] == 4
    assert report["spread_trusted"] is False and "warning" not in report and report["spread_note"]
    assert "n2 -2 (advisory)" in doc.brief(report)


def test_doctor_spread_is_advisory_when_the_node_set_changed_between_the_reads():
    report = doc.run_doctor(_gw(), image=IMAGE, run="r1", client_factory=lambda gw: _FakeClient(),
                            sleep=lambda _s: None,
                            nodes_reader=_reader((_nodes(0, 0), None), (_nodes(2, 0, 2), None)))
    assert report["ok"] is True and report["spread_total"] == 4  # the sum alone would look right
    assert report["spread_trusted"] is False and "warning" not in report and report["spread_note"]


def test_doctor_spread_is_unknown_when_no_read_answered_while_they_were_held():
    client = _FakeClient()
    reads = [(_nodes(0, 0), None), (None, "GET /nodes answered HTTP 503")]
    report = doc.run_doctor(_gw(), image=IMAGE, run="r1", client_factory=lambda gw: client,
                            sleep=lambda _s: None, nodes_reader=_reader(*reads))
    assert report["ok"] is True and report["created"] == 4 and client.live == {}
    assert report["spread"] is None and report["spread_total"] is None and report["spread_trusted"] is None
    assert "warning" not in report and "spread_note" not in report


def test_doctor_fails_on_missing_image_with_the_configuration_and_cleans_up():
    def refuse(n):
        if n % 2:
            return AgentenvImageNotOnNode("agentenv cold start failed: HTTP 400: " + BY_DIGEST,
                                          status=400, gateway_text=BY_DIGEST)
        return None

    client = _FakeClient(refuse)
    report = doc.run_doctor(_gw(), image=IMAGE, run="r1", client_factory=lambda gw: client,
                            nodes_reader=_reader((_nodes(0, 0), None)))
    assert report["ok"] is False and report["status"] == "failed"
    assert report["missing_image"] == 2 and report["created"] == 2 and report["deleted"] == 2
    assert client.live == {}
    assert 'repository_backend = "oss"' in report["message"] and "2 of 4 creates" in report["message"]


def test_doctor_reads_plain_errors_naming_a_missing_image_too():
    client = _FakeClient(lambda n: RuntimeError(BY_TAG) if n == 0 else None)
    report = doc.run_doctor(_gw(), image=IMAGE, run="r1", client_factory=lambda gw: client,
                            nodes_reader=_reader((_nodes(0, 0), None)))
    assert report["missing_image"] == 1 and "snapshot_store" in report["message"]


def test_doctor_other_failures_are_reported_without_the_repository_hint():
    client = _FakeClient(lambda n: AgentenvError("agentenv cold start failed: HTTP 500: boom") if n == 3 else None)
    report = doc.run_doctor(_gw(), image=IMAGE, run="r1", client_factory=lambda gw: client,
                            nodes_reader=_reader((_nodes(0, 0), None)))
    assert report["ok"] is False and report["missing_image"] == 0
    assert "HTTP 500: boom" in report["message"] and "repository_backend" not in report["message"]
    assert client.live == {}


def test_doctor_timeout_deletes_a_late_create_and_sweeps():
    client = _FakeClient(delay=lambda n: 0.6 if n == 0 else 0.0)
    swept = []

    def release(c, run, shard, incs):
        swept.append((run, shard, list(incs), sorted(c.live)))
        return [], 0

    report = doc.run_doctor(_gw(), image=IMAGE, run="r1", timeout_s=0.2, client_factory=lambda gw: client,
                            nodes_reader=_reader((_nodes(0, 0), None)), release=release)
    assert report["ok"] is False and any(f.get("timed_out") for f in report["failures"])
    assert report["late"] == ["sb0"] and client.live == {}
    assert swept == [("r1", "doctor-gw1", [report["owner"]["inc"]], [])]


def test_doctor_single_node_and_unknown_start_nothing():
    def factory(gw):
        raise AssertionError("no client for a single node")

    one = doc.run_doctor(_gw(), image=IMAGE, run="r1", client_factory=factory,
                         nodes_reader=_reader((_nodes(0), None)))
    assert one["ok"] is True and one["status"] == "single_node"
    unknown = doc.run_doctor(_gw(), image=IMAGE, run="r1", client_factory=factory,
                             nodes_reader=_reader((None, "GET /nodes answered HTTP 404")))
    assert unknown["ok"] is None and "HTTP 404" in unknown["message"]
    no_image = doc.run_doctor(_gw(), image=None, run="r1", client_factory=factory,
                              nodes_reader=_reader((_nodes(0, 0), None)))
    assert no_image["ok"] is None and "--image" in no_image["message"]


def test_pick_image_prefers_a_validated_single_image_task(tmp_path):
    objects = DirObjects(tmp_path)
    _seed(objects, "t0", aenv_images={"main/a": "aenv/compose-a:1", "main/b": "aenv/compose-b:1"},
          validation={"passed": True})
    _seed(objects, "t1", aenv_images={"main/main": "aenv/one:1"})
    _seed(objects, "t2", aenv_images={"main/main": "aenv/two:1"}, validation={"passed": True})
    _seed(objects, "t3", aenv_images={"main/main": "aenv/bad:1"}, error="[A12] x", prepared=False)
    from yeto.sandbox import ready as ready_mod

    manifest = ready_mod.read_manifest(objects, KEY)
    assert doc.pick_image(manifest, HK) == ("aenv/two:1", "t2")
    assert doc.pick_image(manifest, "agentenv:other") == (None, None)


# ------------------------------------------------------------------ the preflight


def _say():
    lines: list[str] = []
    return lines, lines.append


def test_preflight_single_node_reads_no_manifest():
    lines, say = _say()
    objects = SimpleNamespace(get=lambda key: (_ for _ in ()).throw(AssertionError("read")))
    assert doc.preflight(_cfg(), _gw(), objects, say=say, nodes_reader=_reader((_nodes(0), None))) is None
    assert doc.preflight(_cfg(), _gw(), objects, say=say, nodes_reader=_reader((None, "no key"))) is None
    assert lines == []


def test_preflight_multi_node_without_an_image_says_so(tmp_path):
    lines, say = _say()
    assert doc.preflight(_cfg(), _gw(), DirObjects(tmp_path), say=say,
                         nodes_reader=_reader((_nodes(0, 0), None))) is None
    assert "2 worker nodes" in lines[0] and "yeto sandbox doctor --gateway gw1" in lines[0]


def test_preflight_runs_the_doctor_and_returns_a_failure(tmp_path):
    objects = DirObjects(tmp_path)
    _seed(objects, "t1", aenv_images={"main/main": IMAGE})
    lines, say = _say()
    client = _FakeClient(lambda n: AgentenvImageNotOnNode("x " + BY_TAG, status=400, gateway_text=BY_TAG)
                         if n == 1 else None)
    failed = doc.preflight(_cfg(), _gw(), objects, say=say, nodes_reader=_reader((_nodes(0, 0), None)),
                           client_factory=lambda gw: client)
    assert failed is not None and failed["status"] == "failed" and failed["image_task"] == "t1"
    assert client.live == {} and any("FAILED" in line for line in lines)
    # preflight's own node count, then the doctor's own before / held reads (the counts add up,
    # so it reads them once and waits for nothing)
    ok = doc.preflight(_cfg(), _gw(), objects, say=say,
                       nodes_reader=_reader((_nodes(0, 0), None), (_nodes(0, 0), None), (_nodes(2, 2), None)),
                       client_factory=lambda gw: _FakeClient())
    assert ok is None


def test_preflight_goes_on_when_the_doctor_cannot_run(tmp_path):
    objects = DirObjects(tmp_path)
    _seed(objects, "t1", aenv_images={"main/main": IMAGE})
    lines, say = _say()

    def factory(gw):
        raise ValueError("gateway gw1: no key")

    assert doc.preflight(_cfg(), _gw(), objects, say=say, nodes_reader=_reader((_nodes(0, 0), None)),
                         client_factory=factory) is None
    assert "could not run" in lines[-1]


# ------------------------------------------------------------------------- the CLI


@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    import yeto.sandbox.envs as envs_mod

    monkeypatch.setattr(envs_mod, "load_envs", lambda path, run=None: _cfg())
    monkeypatch.setenv("YETO_SANDBOX_DIR", str(tmp_path / "state"))
    return tmp_path


@pytest.mark.parametrize("ok,code", [(True, 0), (False, doc.DOCTOR_FAIL_EXIT), (None, 2)])
def test_cli_doctor_exit_codes(cli_env, monkeypatch, capsys, ok, code):
    seen = {}

    def run(gw, **kw):
        seen.update(kw)
        return {"gateway": gw.name, "ok": ok, "status": "x", "message": "m"}

    monkeypatch.setattr(doc, "run_doctor", run)
    args = _parser().parse_args(["sandbox", "doctor", "--envs", "e.json", "--gateway", "gw1", "--image", IMAGE,
                                 "--per-node", "3", "--timeout-s", "60"])
    assert sandbox_cli.main(args) == code
    assert seen["image"] == IMAGE and seen["per_node"] == 3 and seen["timeout_s"] == 60.0 and seen["run"] == "r1"
    assert "gateway gw1: X: m" in capsys.readouterr().out


def test_cli_doctor_takes_the_image_from_the_store(cli_env, monkeypatch, capsys):
    objects = DirObjects(cli_env / "store")
    _seed(objects, "t1", aenv_images={"main/main": IMAGE})
    seen = {}
    monkeypatch.setattr(doc, "run_doctor", lambda gw, **kw: seen.update(kw) or {"gateway": "gw1", "ok": True,
                                                                                 "status": "passed", "message": "m"})
    args = _parser().parse_args(["sandbox", "doctor", "--envs", "e.json", "--gateway", "gw1",
                                 "--store", str(cli_env / "store")])
    assert sandbox_cli.main(args) == 0 and seen["image"] == IMAGE and seen["image_task"] == "t1"


FAILED = {"gateway": "gw1", "ok": False, "status": "failed", "message": "set repository_backend"}


def test_cli_validate_stops_on_a_failed_multi_node_check(cli_env, monkeypatch, capsys):
    monkeypatch.setattr(doc, "preflight", lambda cfg, gw, objects, say: FAILED)
    monkeypatch.setattr(ao, "validate_gateway", lambda *a, **k: pytest.fail("validate must not start"))
    args = _parser().parse_args(["sandbox", "validate", "--envs", "e.json", "--store", str(cli_env / "store"),
                                 "--gateway", "gw1"])
    assert sandbox_cli.main(args) == doc.DOCTOR_FAIL_EXIT
    assert capsys.readouterr().out.startswith("STOPPED BY THE MULTI-NODE CHECK (exit 4")


def test_cli_validate_no_doctor_skips_it(cli_env, monkeypatch):
    monkeypatch.setattr(doc, "preflight", lambda *a, **k: pytest.fail("--no-doctor"))
    report = {"host": HK, "results": [], "passed": [], "skipped_cached": [], "scope": {}}
    monkeypatch.setattr(ao, "validate_gateway", lambda *a, **k: report)
    args = _parser().parse_args(["sandbox", "validate", "--envs", "e.json", "--store", str(cli_env / "store"),
                                 "--gateway", "gw1", "--no-doctor"])
    assert sandbox_cli.main(args) == 0


def test_cli_prepare_warns_and_goes_on(cli_env, monkeypatch, capsys):
    monkeypatch.setattr(doc, "preflight", lambda cfg, gw, objects, say: FAILED)
    report = {"host": HK, "total": 0, "prepared": [], "skipped": [], "infra": [], "unqualified": [],
              "disk_low": [], "disk": {}, "ok": True}
    monkeypatch.setattr(ao, "prepare_gateway", lambda cfg, gw, objects, **kw: report)
    args = _parser().parse_args(["sandbox", "prepare", "--envs", "e.json", "--store", str(cli_env / "store"),
                                 "--gateway", "gw1"])
    assert sandbox_cli.main(args) == 0
    assert "WARNING multi-node check failed; prepare goes on" in capsys.readouterr().err


def test_cli_single_node_gateway_runs_as_before(cli_env, monkeypatch):
    """No key in the environment: GET /nodes is not asked, nothing changes."""
    report = {"host": HK, "results": [], "passed": [], "skipped_cached": [], "scope": {}}
    monkeypatch.setattr(ao, "validate_gateway", lambda *a, **k: report)
    monkeypatch.delenv("GW1_KEY", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cli_env / "noconfig"))
    args = _parser().parse_args(["sandbox", "validate", "--envs", "e.json", "--store", str(cli_env / "store"),
                                 "--gateway", "gw1"])
    assert sandbox_cli.main(args) == 0
