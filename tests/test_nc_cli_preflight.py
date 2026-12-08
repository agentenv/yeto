"""``python -m yeto.launch.nc preflight``: an unset controller tool directory is a
failed check with its reason, not a traceback."""
from __future__ import annotations

from yeto.launch.nc import cli
from yeto.launch.nc import client as nc_client


class _Client:
    def status(self):
        return {"tickets": [], "balance": {"balance_ucredits": 5}}


def _offline(monkeypatch):
    monkeypatch.setattr(cli, "client", lambda account, **kw: _Client())
    monkeypatch.setattr(cli.NcClient, "own_ticket", staticmethod(lambda st: None))
    monkeypatch.setattr(cli, "hourly_cost_ucr", lambda: 0)
    monkeypatch.setattr(cli, "allowed_accounts", lambda: {1})
    monkeypatch.setattr(nc_client, "_TOOLS", None)


def test_preflight_reports_an_unset_tool_dir_as_a_failed_check_with_its_reason(monkeypatch):
    _offline(monkeypatch)
    monkeypatch.delenv("NC_TOOL_DIR", raising=False)
    checks = cli.preflight(1)
    assert checks["nc_tool_dir"] is False
    assert "NC_TOOL_DIR" in checks["nc_tool_dir_reason"]
    assert checks["account_free"] is True and checks["account_allowed"] is True  # the other checks still run


def test_preflight_checks_a_set_tool_dir_as_before(monkeypatch, tmp_path):
    _offline(monkeypatch)
    (tmp_path / "tool").mkdir()
    (tmp_path / "tool" / "core.mjs").write_text("")
    monkeypatch.setenv("NC_TOOL_DIR", str(tmp_path))
    checks = cli.preflight(1)
    assert checks["nc_tool_dir"] is True and "nc_tool_dir_reason" not in checks
