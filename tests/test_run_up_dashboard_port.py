"""The port of the dashboard ``yeto run up`` starts: ``dashboard.port`` as given, else a
free loopback port (no fixed default that another dashboard on the host may hold), kept
across ups of the run while it is free."""

from __future__ import annotations

import os
import socket

import pytest

from yeto.rl import up


def _run(cfg=None, state=None):
    run = up.Run.__new__(up.Run)
    run.cfg, run.state = dict(cfg or {}), dict(state or {})
    run.spawned, run.marks = [], []
    run.dashboard_argv = lambda port: ["dash", "--port", port]
    run._spawn = lambda name, argv: run.spawned.append((name, argv)) or 1
    run.mark = lambda step, **fields: run.marks.append((step, fields)) or \
        run.state.setdefault("steps", {}).__setitem__(step, fields)
    return run


@pytest.fixture
def logs(monkeypatch):
    seen = []
    monkeypatch.setattr(up, "_log", seen.append)
    return seen


def _listening():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    return sock, sock.getsockname()[1]


def test_a_given_port_is_used_as_ever(logs):
    run = _run({"dashboard": {"port": 8795}})
    run.dashboard()
    assert run.spawned == [("dashboard", ["dash", "--port", "8795"])]
    assert run.marks == [("dashboard", {"url": "http://127.0.0.1:8795/"})]  # no auto_port key: state as before
    assert logs == []


def test_a_given_port_wins_over_an_earlier_auto_port(logs):
    run = _run({"dashboard": {"port": 9001}},
               {"steps": {"dashboard": {"url": "http://127.0.0.1:40123/", "auto_port": True}}})
    assert run.dashboard_port() == ("9001", False)


def test_without_a_port_a_free_loopback_port_is_picked_and_named(logs):
    run = _run({"dashboard": {"prices": "p.json"}})
    run.dashboard()
    ((_, argv),) = run.spawned
    port = int(argv[-1])
    assert 0 < port < 65536 and up._loopback_port_free(port)
    assert run.marks == [("dashboard", {"url": f"http://127.0.0.1:{port}/", "auto_port": True})]
    assert logs == [f"dashboard: port {port} (dashboard.port is not set: a free loopback port; set it to pin one)"]


def test_the_picked_port_is_not_one_in_use(logs):
    sock, busy = _listening()
    try:
        assert int(_run().dashboard_port()[0]) != busy
        assert not up._loopback_port_free(busy)
    finally:
        sock.close()


def test_an_earlier_auto_port_is_kept_while_it_is_free(logs):
    sock, port = _listening()
    sock.close()  # free again
    run = _run(state={"steps": {"dashboard": {"url": f"http://127.0.0.1:{port}/", "auto_port": True}}})
    assert run.dashboard_port() == (str(port), True)


def test_an_earlier_auto_port_taken_by_another_process_is_not_kept(logs):
    sock, port = _listening()
    try:
        run = _run(state={"steps": {"dashboard": {"url": f"http://127.0.0.1:{port}/", "auto_port": True}},
                          "procs": {"dashboard": {"pid": 2 ** 22 + 12345}}})  # gone
        got, auto = run.dashboard_port()
        assert auto and int(got) != port
        run.state["procs"]["dashboard"] = {"pid": None}  # a record without its pid: not taken as running
        assert int(run.dashboard_port()[0]) != port
    finally:
        sock.close()


def test_the_running_dashboard_keeps_its_port(logs):
    sock, port = _listening()  # held by the dashboard itself
    try:
        run = _run(state={"steps": {"dashboard": {"url": f"http://127.0.0.1:{port}/", "auto_port": True}},
                          "procs": {"dashboard": {"pid": os.getpid()}}})
        run.dashboard()
        assert run.marks[-1] == ("dashboard", {"url": f"http://127.0.0.1:{port}/", "auto_port": True})
    finally:
        sock.close()


def test_an_earlier_given_port_is_not_taken_as_an_auto_one(logs, monkeypatch):
    sock, port = _listening()
    sock.close()
    monkeypatch.setattr(up, "_free_loopback_port", lambda: 1234)
    run = _run(state={"steps": {"dashboard": {"url": f"http://127.0.0.1:{port}/"}}})  # dashboard.port then
    assert run.dashboard_port() == ("1234", True)
    run.state["steps"]["dashboard"]["auto_port"] = True
    assert run.dashboard_port() == (str(port), True)


@pytest.mark.parametrize("url, port", [("http://127.0.0.1:8795/", 8795), ("http://127.0.0.1:1/", 1),
                                       ("http://127.0.0.1/", None), ("http://127.0.0.1:0/", None),
                                       ("http://127.0.0.1:70000/", None), (None, None), ("x", None)])
def test_url_port(url, port):
    assert up._url_port(url) == port
