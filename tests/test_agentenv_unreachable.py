"""An AgentENV gateway that does not answer, on every control-plane call (12.9).

The client raises :class:`AgentenvUnreachable` (a subclass of AgentenvError) for a
transport failure or a 502 / 503 / 504 on create, connect, set_network, set_ttl, fork,
delete, list and the sweep's REST calls; the round reads that class name as
``gateway_unreachable`` even when the call failed after the policy ran (Harbor puts the
baseline network policy back after the agent phase), so the store dispenser releases
the task without counting it toward max_redo.
"""

from __future__ import annotations

import sys
import types
import urllib.error
from types import SimpleNamespace

import httpx
import pytest

from tests.test_e2e_sampler_health import _aborted, _Failing, _Recording, _settle
from tests.test_store_dispense import FakeObjects, _open, _rows, _slots, _status, _write
from yeto.rl.agentic import Outcome, TrialVerdict
from yeto.rl.engine import agentic_round as ar
from yeto.rl.engine.agentic_round import GROUP_EVENT
from yeto.rl.harness.harbor import agentenv_client
from yeto.rl.harness.harbor.agentenv_client import (AgentenvError, AgentenvQuotaError, AgentenvUnreachable,
                                                    RestSweepClient, SdkAgentenvClient, unreachable_error)

SET_NETWORK_DOWN = "agentenv set_network failed: ConnectError: [Errno 101] Network is unreachable"


class SandboxException(Exception):
    """The e2b SDK's base error (its 4xx/5xx answers read "<status>: <text>")."""


class _Sandbox:
    """Stand-in for ``e2b.Sandbox``: every by-id call raises ``error``."""

    error: BaseException = RuntimeError("unset")

    @classmethod
    def _raise(cls, **_):
        raise cls.error

    kill = set_timeout = connect = _raise


@pytest.fixture
def client(monkeypatch):
    e2b = types.ModuleType("e2b")
    e2b.Sandbox = _Sandbox
    exceptions = types.ModuleType("e2b.exceptions")
    exceptions.SandboxException = SandboxException
    e2b.exceptions = exceptions
    monkeypatch.setitem(sys.modules, "e2b", e2b)
    monkeypatch.setitem(sys.modules, "e2b.exceptions", exceptions)
    monkeypatch.delenv(agentenv_client.INSECURE_ENV, raising=False)
    return SdkAgentenvClient(api_key="k", api_url="http://gw.test")


def _response(status: int, method: str = "PUT") -> httpx.Response:
    return httpx.Response(status, text="nope", request=httpx.Request(method, "http://gw.test/x"))


def _raising(error: BaseException):
    def call(*_a, **_k):
        raise error
    return call


def _answering(status: int, method: str):
    def call(*_a, **_k):
        return _response(status, method)
    return call


# ------------------------------------------------------------------ the client


@pytest.mark.parametrize("error", [httpx.ConnectError("[Errno 101] Network is unreachable"),
                                   httpx.ConnectTimeout("timed out"), httpx.ReadTimeout("timed out"),
                                   httpx.ConnectError("[Errno -2] Name or service not known"),
                                   httpx.RemoteProtocolError("Server disconnected")])
def test_set_network_transport_errors_are_unreachable(client, monkeypatch, error):
    monkeypatch.setattr(httpx, "put", _raising(error))
    with pytest.raises(AgentenvUnreachable) as err:
        client.set_network("sb_1", allow_internet_access=True)
    assert isinstance(err.value, AgentenvError)  # every existing ``except AgentenvError`` still holds
    assert str(err.value).startswith(f"agentenv set_network failed: {type(error).__name__}")


@pytest.mark.parametrize("status, unreachable", [(502, True), (503, True), (504, True),
                                                 (500, False), (401, False), (404, False)])
def test_set_network_proxy_statuses_are_unreachable_and_answers_are_not(client, monkeypatch, status, unreachable):
    monkeypatch.setattr(httpx, "put", _answering(status, "PUT"))
    with pytest.raises(AgentenvError, match=f"HTTP {status}") as err:
        client.set_network("sb_1", allow_internet_access=True)
    assert isinstance(err.value, AgentenvUnreachable) is unreachable and err.value.status == status


def test_create_and_list_classify_the_same_way(client, monkeypatch):
    monkeypatch.setattr(httpx, "post", _raising(httpx.ConnectError("[Errno 111] Connection refused")))
    with pytest.raises(AgentenvUnreachable, match="agentenv cold start failed: ConnectError"):
        client.create(template="img:1", ttl_seconds=60, metadata=None, env=None, idempotency_key="i")
    for status, cls in ((503, AgentenvUnreachable), (429, AgentenvQuotaError), (500, AgentenvError)):
        monkeypatch.setattr(httpx, "post", _answering(status, "POST"))
        with pytest.raises(AgentenvError) as err:
            client.create(template="img:1", ttl_seconds=60, metadata=None, env=None, idempotency_key="i")
        assert type(err.value) is cls
    monkeypatch.setattr(httpx, "get", _raising(httpx.ConnectError("[Errno 101] Network is unreachable")))
    with pytest.raises(AgentenvUnreachable, match="agentenv list failed"):
        client.list_sandboxes({"yeto": "1"})
    monkeypatch.setattr(httpx, "get", _answering(504, "GET"))
    with pytest.raises(AgentenvUnreachable, match="HTTP 504"):
        client.list_sandboxes({"yeto": "1"})


@pytest.mark.parametrize("op, call", [("delete", lambda c: c.delete("sb_1")),
                                      ("connect", lambda c: c.put_file("sb_1", "/x", b"", user=None)),
                                      ("set_ttl", lambda c: c.set_ttl("sb_1", 60))])
def test_sdk_control_calls_wrap_transport_errors(client, op, call):
    _Sandbox.error = httpx.ConnectError("[Errno 101] Network is unreachable")
    with pytest.raises(AgentenvUnreachable, match=f"agentenv {op} failed: ConnectError"):
        call(client)
    _Sandbox.error = SandboxException("502: bad gateway")  # the SDK's spelling of a proxy answer
    with pytest.raises(AgentenvUnreachable):
        call(client)
    _Sandbox.error = SandboxException("500: internal")
    if op == "set_ttl":  # set_ttl wrapped nothing before: only a transport error changes
        with pytest.raises(SandboxException):
            call(client)
    else:
        with pytest.raises(AgentenvError) as err:
            call(client)
        assert not isinstance(err.value, AgentenvUnreachable)
    _Sandbox.error = ValueError("a bug")  # anything else is raised as it was
    with pytest.raises(ValueError):
        call(client)


def test_the_sweep_client_classifies_the_same_way():
    def opener(error):
        return SimpleNamespace(open=_raising(error))

    refused = urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))
    for error, cls in ((refused, AgentenvUnreachable), (TimeoutError("timed out"), AgentenvUnreachable),
                       (urllib.error.HTTPError("http://gw.test/x", 503, "down", {}, None), AgentenvUnreachable),
                       (urllib.error.HTTPError("http://gw.test/x", 500, "boom", {}, None), AgentenvError)):
        sweep = RestSweepClient(api_url="http://gw.test", api_key="k", opener=opener(error))
        with pytest.raises(AgentenvError) as err:
            sweep.delete("sb_1")
        assert type(err.value) is cls


def test_unreachable_error_reads_causes_and_never_an_answer():
    assert not unreachable_error(urllib.error.HTTPError("http://x", 404, "gone", {}, None))
    assert not unreachable_error(ValueError("x")) and not unreachable_error(None)
    assert not unreachable_error(httpx.HTTPStatusError("x", request=httpx.Request("GET", "http://x"),
                                                       response=_response(500, "GET")))
    try:
        try:
            raise ConnectionResetError(104, "Connection reset by peer")
        except OSError as inner:
            raise RuntimeError("wrapped") from inner
    except RuntimeError as outer:
        assert unreachable_error(outer)


# ------------------------------------------------------------------ the round


def _ran(exc_type: str, message: str, reason: str | None = None):
    """A finished trial ABORTED after the policy ran (it recorded model calls)."""
    verdict = TrialVerdict(rewards=None, exception_type=exc_type, exception_message=message)
    trajectory = SimpleNamespace(outcome=Outcome.ABORTED, reason=reason or exc_type, verdict=verdict,
                                 error_detail="", reward=0.0)
    return SimpleNamespace(trajectory=trajectory, turns=(object(),), segments=None)


def test_a_control_plane_call_the_gateway_did_not_answer_is_unreachable_before_and_after_the_policy():
    # before the policy ran: the class name or the transport text, as since #1004
    assert ar.gateway_unreachable(_aborted("AgentenvUnreachable", SET_NETWORK_DOWN))
    assert ar.gateway_unreachable(_aborted("AgentenvError", SET_NETWORK_DOWN))
    assert ar.gateway_unreachable(_aborted("AgentenvError", "agentenv delete failed: HTTP 503"))
    # after it (the baseline network policy put back after the agent phase): the class only
    assert ar.infra_failure(_ran("AgentenvUnreachable", SET_NETWORK_DOWN)) is None  # never retried in place
    assert ar.gateway_unreachable(_ran("AgentenvUnreachable", SET_NETWORK_DOWN))
    # a data-plane transport error after the policy ran may be the agent's doing: counted as before
    assert not ar.gateway_unreachable(_ran("ConnectError", "envd: [Errno 111] Connection refused"))
    assert not ar.gateway_unreachable(_ran("AgentenvError", "agentenv exec failed: ConnectError: refused"))
    # a cut trial stays a cut trial, and an answering gateway is no outage
    assert not ar.gateway_unreachable(_ran("AgentenvUnreachable", SET_NETWORK_DOWN, reason="wall_clock_cap"))
    assert not ar.gateway_unreachable(_ran("AgentenvError", "agentenv set_network failed: HTTP 500: boom"))


def test_a_group_lost_to_set_network_on_a_dark_gateway_is_released_uncounted(tmp_path):
    """12-07 fault injection: both trials of a group called the model, then the
    set_network that puts the baseline back found no gateway. The group goes to the
    dispenser as ``unreachable``; the store dispenser releases the task with reason
    ``gateway_unreachable`` and it never counts toward max_redo."""
    harness = _Failing({"dark": ("AgentenvUnreachable", SET_NETWORK_DOWN),
                        "data": ("ConnectError", "envd: [Errno 111] Connection refused")})
    prompts = _Recording({0: ["dark", "data"]})
    events = _settle(tmp_path, harness, prompts, infra_retries=1)  # trials record model calls
    groups = {f["prompt_id"]: f for n, f in events if n == GROUP_EVENT}
    assert groups["dark"]["dropped_reason"] == "below_min_samples"
    assert groups["dark"]["gateway_unreachable_trials"] == 2 and groups["dark"]["lost"] == {"AgentenvUnreachable": 2}
    assert groups["dark"]["infra_retries"] == [0, 0]  # the policy ran: no in-place retry
    assert "gateway_unreachable_trials" not in groups["data"]
    pos = prompts.positions
    calls = {tuple(c.get("requeue", ())): c for c in prompts.kwargs}
    dark, data = calls[(pos["dark"],)], calls[(pos["data"],)]
    assert dark["unreachable"] == [pos["dark"]] and "unreachable" not in data

    # the same reports into the store dispenser: the dark one never uses up max_redo
    store = FakeObjects()
    s = _open(_write(tmp_path, _rows(1)), store, groups=1, config={"max_redo": 1})
    for _ in range(4):  # more attempts than max_redo + 1
        (spot,) = _slots(s(0))
        s._unreachable.clear()  # past the backoff
        out = s.written(0, [], requeue=[spot], unreachable=[spot], outcome={spot: dark["outcome"][pos["dark"]]})
        assert out["requeued"] == 0 and out["unreachable"] == 1
    task = _status(store)["tasks"][0]
    assert task["failure_reasons"] and all(r.endswith("release:gateway_unreachable")
                                           for r in task["failure_reasons"])
    assert _status(store)["totals"]["exhausted"] == 0
