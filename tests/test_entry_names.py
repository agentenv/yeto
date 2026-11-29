"""Names checked where they enter (``yeto.names``): a run name, a ``--cluster-prefix``, a fleet
island name and a desired-state member name reach shell scripts, the run directory and cluster
names, so a backquote, ``$()``, a double quote or a space is refused at every entry (exit 2 for a
CLI option), and a template's ``<run>`` placeholder passes a dry run but stops a real run before
it orders or creates anything."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from yeto import cli, modal_runner, names
from yeto.cost import report as cost_report
from yeto.launch import node_lease
from yeto.launch.nc import cli as nc_cli
from yeto.launch.nc import pool_run
from yeto.launch.pool import desired
from yeto.rl import fleet, up
from yeto.rl.harness.harbor import boat_labels
from yeto.rl.spot import patrol, watchdog

ROOT = Path(__file__).resolve().parents[1]
KIT_RUN = ROOT / "tests" / "fixtures" / "k31_customer_kit" / "run.json"
K31_TEMPLATE = ROOT / "examples" / "k31" / "run.agentic-262k.json"
CHARS = "[A-Za-z0-9_.:+-]"

# one backquote, one $(), one double quote, one space; the character each must name
BAD = [("isl`id`", "'`'"), ("rev$(id)", "'$', '('"), ('rev"k', "'\"'"), ("a b", "' '")]
GOOD = ["k31-agentic-262k-run1", "yeto", "yeto-sample", "run_1.2", "a:b+c", "x" * names.NAME_MAX]
LAUNCH = ["launch", "--model", "m", "--data", "d", "--training-mode", "rl"]

# every CLI entry of a name: (id, parse(argv), argv before the value, the option)
ENTRIES = [
    ("launch", cli.build_parser().parse_args, LAUNCH, "--cluster-prefix"),
    ("sample-diffusion", cli.build_parser().parse_args, ["sample-diffusion"], "--cluster-prefix"),
    ("engine-sampler-modal", cli.build_parser().parse_args, ["engine-sampler-modal"], "--run"),
    ("cost", cli.build_parser().parse_args, ["cost"], "--run"),
    ("cleanup", cli.build_parser().parse_args, ["cleanup"], "--run"),
    ("dashboard", cli.build_parser().parse_args, ["dashboard", "serve"], "--run"),
    ("preflight", cli.build_parser().parse_args, ["preflight", "--gpu", "ssh:2x8xb300"], "--cluster-prefix"),
    ("modal_runner", modal_runner._parse_args, ["--learner-id", "0", "--num-learners", "1"], "--cluster-prefix"),
    ("watchdog", watchdog.main, [], "--cluster-prefix"),
    ("patrol", patrol.parser().parse_args, [], "--run"),
    ("boat_labels", boat_labels.main, ["sweep"], "--run"),
]
ISLAND = [(f"fleet island {cmd}", cli.build_parser().parse_args, ["fleet", "island", cmd], "--name")
          for cmd in ("add", "remove", "move")]


def _refused(capsys, parse, argv) -> str:
    with pytest.raises(SystemExit) as exc:
        parse(argv)
    assert exc.value.code == 2
    return capsys.readouterr().err


@pytest.mark.parametrize("bad,char", BAD, ids=["backquote", "dollar-paren", "double-quote", "space"])
@pytest.mark.parametrize("entry", ENTRIES, ids=[e[0] for e in ENTRIES])
def test_every_cli_entry_refuses_a_shell_character(capsys, entry, bad, char):
    _, parse, before, option = entry
    err = _refused(capsys, parse, [*before, option, bad])
    assert f"{option} {bad!r}: character(s) {char}" in err and CHARS in err, err


@pytest.mark.parametrize("bad,char", BAD, ids=["backquote", "dollar-paren", "double-quote", "space"])
@pytest.mark.parametrize("entry", ISLAND, ids=[e[0] for e in ISLAND])
def test_fleet_island_name_options_refuse_a_shell_character(capsys, entry, bad, char):
    _, parse, before, option = entry
    err = _refused(capsys, parse, [*before, option, bad])
    assert f"--name {bad!r}: character(s) {char}" in err and fleet.NAME_RULE in err, err


@pytest.mark.parametrize("good", GOOD)
def test_a_legal_name_parses_at_every_entry(capsys, good):
    for _, parse, before, option in ENTRIES + ISLAND:
        if option == "--name" and not fleet.NAME.fullmatch(good):
            continue  # an island name's rule is narrower (test_the_fleet_rule_is_narrower)
        # an unknown option ends each parse after the name was read (nothing runs)
        err = _refused(capsys, parse, [*before, option, good, "--no-such-option"])
        assert f"argument {option}" not in err and "not allowed" not in err, err
    assert node_lease.still_runs_script(good)
    assert nc_cli.run_id({"run": good}) == good


def test_the_customer_k31_names_pass():
    kit = json.loads(KIT_RUN.read_text())
    argv = kit["trainer"]["argv"]
    prefix = argv[argv.index("--cluster-prefix") + 1]
    assert (kit["run"], prefix) == ("k31-agentic-262k-run1", "k31-agentic-262k-run1")
    assert up.load_config(str(KIT_RUN))["run"] == kit["run"]
    assert up.placeholder_refusal(up.load_config(str(KIT_RUN)), "run up") is None
    assert cli.build_parser().parse_args([*LAUNCH, "--cluster-prefix", prefix]).cluster_prefix == prefix
    assert names.name_problem(prefix, "x") is None and node_lease.still_runs_script(kit["run"])


# -- the rule ---------------------------------------------------------------------------

@pytest.mark.parametrize("value,expect", [
    ("", "non-empty"), (None, "non-empty"), (".", "not a name"), ("..", "not a name"), ("-rf", "not a name"),
    ("a/b", "'/'"), ("a;b", "';'"), ("x" * (names.NAME_MAX + 1), f"{names.NAME_MAX + 1} characters"),
    ("a\nb", "'\\n'"), ("é", "'é'"),
])
def test_the_rule(value, expect):
    problem = names.name_problem(value, "run")
    assert problem is not None and expect in problem


def test_the_fleet_rule_is_narrower():
    assert names.name_problem("a:b+c", "x") is None
    for value in ("a:b", "a+b", "_a", ".a"):
        problem = fleet.name_problem(value, "island name")
        assert problem is not None and fleet.NAME_RULE in problem
    assert fleet.name_problem("east-1.b_2", "island name") is None


@pytest.mark.parametrize("value", ["<run>", "<run>-smp", "k31-<run>", "<run>-<shard_1>"])
def test_a_placeholder_is_a_name_of_a_template_only(value):
    assert names.name_problem(value, "run", template=True) is None
    assert "'<'" in names.name_problem(value, "run")
    assert names.placeholders(value)


@pytest.mark.parametrize("value", ["<run>`x`", "<r un>", "<run>$(x)", '<run>"', "<Run>", "<1run>", "<run/x>",
                                   "<>", "<run", "run>", "<run>;x"])
def test_a_variant_of_a_placeholder_is_refused(value):
    assert names.name_problem(value, "run", template=True) is not None


# -- the non-CLI entries ----------------------------------------------------------------

@pytest.mark.parametrize("bad,char", BAD, ids=["backquote", "dollar-paren", "double-quote", "space"])
def test_the_run_configs_run_name(tmp_path, bad, char):
    cfg = json.loads(KIT_RUN.read_text())
    cfg["run"] = bad
    path = tmp_path / "run.json"
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="run config: run") as exc:
        up.load_config(str(path))
    assert char in str(exc.value) and CHARS in str(exc.value)
    args = SimpleNamespace(config=str(path), rl_command="up", dry_run=True)
    assert up.main(args) == 2  # the CLI's exit, a dry run too


@pytest.mark.parametrize("bad,char", BAD, ids=["backquote", "dollar-paren", "double-quote", "space"])
def test_the_desired_states_member_name_and_prefix(bad, char):
    for member in ({"kind": "sampler_pool", "name": bad, "pool": {}},
                   {"kind": "trainer", "name": bad, "learner_id": 0},
                   {"kind": "trainer", "name": "east", "learner_id": 0, "prefix": bad}):
        with pytest.raises(desired.DesiredError) as exc:
            desired.validate({"members": [member]})
        assert char in str(exc.value) and CHARS in str(exc.value)
    assert desired.validate({"members": [{"kind": "trainer", "name": "east", "learner_id": 0,
                                          "prefix": "k31-agentic-262k-run1"}]})


@pytest.mark.parametrize("bad,char", BAD, ids=["backquote", "dollar-paren", "double-quote", "space"])
def test_the_fleet_configs_island_name(bad, char):
    problem = fleet.name_problem(bad, "islands[0]: name")
    assert problem is not None and char in problem and fleet.NAME_RULE in problem
    with pytest.raises(ValueError) as exc:
        fleet.compile_fleet({"run": "r", "store": "s3://b/r", "islands": [{"name": bad}],
                             "fleet": {"trainer_argv": ["--rl-checkpoint-store", "s3://b/r"]}})
    assert f"name {bad!r}: character(s) {char}" in str(exc.value)


@pytest.mark.parametrize("bad,char", BAD, ids=["backquote", "dollar-paren", "double-quote", "space"])
def test_node_lease_and_the_pool_run_tag(bad, char):
    with pytest.raises(node_lease.NodeLeaseError) as exc:
        node_lease.still_runs_script(bad)
    assert char in str(exc.value) and CHARS in str(exc.value)
    with pytest.raises(ValueError) as exc:
        nc_cli.run_id({"run": bad, "shard_base": "s"})
    assert char in str(exc.value) and CHARS in str(exc.value)


def test_node_lease_takes_no_placeholder():
    with pytest.raises(node_lease.NodeLeaseError):
        node_lease.still_runs_script("<run>")


# -- a template: the dry run passes, the real run stops first ----------------------------

def _template(tmp_path: Path, **change) -> Path:
    cfg = json.loads(KIT_RUN.read_text())
    argv = cfg["trainer"]["argv"]
    argv[argv.index("--cluster-prefix") + 1] = change.pop("prefix", "<run>")
    cfg.update({"run": "<run>"} | change)
    path = tmp_path / "run.json"
    path.write_text(json.dumps(cfg))
    return path


def test_a_template_loads_and_its_dry_run_is_not_refused(tmp_path, monkeypatch):
    path = _template(tmp_path)
    assert up.load_config(str(path))["run"] == "<run>"
    assert up.load_config(str(K31_TEMPLATE))["run"] == "<run>"  # the customer template as it is
    seen = {}

    def fake_open_run(config, **kw):
        seen.update(kw)
        raise up.RunConfigError("stop here")

    monkeypatch.setattr(up, "open_run", fake_open_run)
    assert up.main(SimpleNamespace(config=str(path), rl_command="up", dry_run=True)) == 2
    assert seen["real"] is None
    assert up.main(SimpleNamespace(config=str(path), rl_command="status")) == 2
    assert seen["real"] is None


@pytest.mark.parametrize("command", ["up", "down", "scale", "pause", "resume", "detach"])
@pytest.mark.parametrize("change,what", [
    ({}, "run name '<run>'"),
    ({"run": "k31-run1"}, "--cluster-prefix '<run>'"),
])
def test_a_real_run_up_refuses_a_placeholder_before_anything(tmp_path, monkeypatch, capsys, command, change, what):
    path = _template(tmp_path, **change)
    state = tmp_path / "state"
    monkeypatch.setattr(up, "STATE_ROOT", state)
    monkeypatch.setattr(up, "Run", lambda *a, **k: pytest.fail("a Run was made"))
    monkeypatch.setattr(up.tempfile, "mkdtemp", lambda *a, **k: pytest.fail("a temp state was made"))
    assert up.main(SimpleNamespace(config=str(path), rl_command=command, dry_run=False)) == 2
    err = capsys.readouterr().err
    assert f"{what} still holds the template placeholder <run>; fill it in before run {command}" in err, err
    assert not state.exists()


def test_the_placeholder_refusal_reads_every_name_of_a_run_config():
    assert up.placeholder_refusal(up.load_config(str(KIT_RUN)), "run up") is None
    base = {"run": "k31-run1", "trainer": {"argv": ["--cluster-prefix", "k31-run1"]}}
    assert up.placeholder_refusal(base, "run up") is None
    for change, what in (({"run": "<run>"}, "run name '<run>'"),
                         ({"trainer": {"argv": ["--cluster-prefix=<run>"]}}, "--cluster-prefix '<run>'"),
                         ({"islands": [{"trainer": {"argv": ["--cluster-prefix", "<run>-1"]}}]},
                          "--cluster-prefix '<run>-1'"),
                         ({"samplers": [{"sky": {"cluster_prefix": "<run>-smp"}}]}, "cluster_prefix '<run>-smp'")):
        refusal = up.placeholder_refusal(base | change, "run up")
        assert refusal == f"{what} still holds the template placeholder <run>; fill it in before run up"
    assert "placeholders <run>, <shard>" in up.placeholder_refusal({"run": "<run>-<shard>-<run>"}, "run up")


def test_a_real_launch_refuses_a_placeholder_its_dry_run_takes_it(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(cli, "_fleet_args_error", lambda args: calls.append(args) or "stop here")
    args = cli.build_parser().parse_args([*LAUNCH, "--cluster-prefix", "<run>-x"])
    assert cli.cmd_launch(args) == 2 and calls == []
    assert "--cluster-prefix '<run>-x' still holds the template placeholder <run>; fill it in before launch" \
        in capsys.readouterr().err
    args = cli.build_parser().parse_args([*LAUNCH, "--cluster-prefix", "<run>-x", "--dry-run"])
    assert cli.cmd_launch(args) == 1 and len(calls) == 1  # past the check, to the next one
    assert "placeholder" not in capsys.readouterr().err
    for variant in ("<run>`x`", "<r un>"):
        with pytest.raises(SystemExit):
            cli.build_parser().parse_args([*LAUNCH, "--cluster-prefix", variant, "--dry-run"])


@pytest.mark.parametrize("cmd", ["pool", "pool-stop", "pool-scale", "pool-retry", "pool-pause"])
def test_a_real_pool_command_refuses_a_placeholder_before_its_state(tmp_path, monkeypatch, capsys, cmd):
    path = tmp_path / "pool.json"
    path.write_text(json.dumps({"run": "<run>", "shard_base": "<run>", "accounts": [1]}))
    monkeypatch.setattr(pool_run, "check_state_file", lambda cfg: pytest.fail("the state file was read"))
    extra = {"pool-scale": ["--target", "1"], "pool-pause": ["--ticket", "t-1"]}.get(cmd, [])
    assert nc_cli.main([cmd, "--config", str(path), *extra]) == 2
    err = capsys.readouterr().err
    assert f"{cmd}: refused, nothing changed: pool run tag '<run>' still holds the template placeholder <run>" in err


@pytest.mark.parametrize("argv", [["pool", "--dry-run"], ["pool-status"]])
def test_a_pool_dry_run_and_status_take_a_placeholder(tmp_path, monkeypatch, argv):
    path = tmp_path / "pool.json"
    path.write_text(json.dumps({"run": "<run>", "shard_base": "<run>", "accounts": [1]}))
    reached = []

    def stop(cfg):
        reached.append(cfg["run"])
        raise SystemExit(7)

    monkeypatch.setattr(pool_run, "check_state_file", stop)
    with pytest.raises(SystemExit) as exc:
        nc_cli.main([argv[0], "--config", str(path), *argv[1:]])
    assert exc.value.code == 7 and reached == ["<run>"]
    assert nc_cli.run_id({"run": "<run>"}) == "<run>"
    for variant in ("<run>`x`", "<r un>"):
        with pytest.raises(ValueError):
            nc_cli.run_id({"run": variant})


def test_the_argparse_type_is_argparse_error():
    with pytest.raises(argparse.ArgumentTypeError):
        names.name_arg("--run")("a b")
    assert names.name_arg("--run", template=True)("<run>") == "<run>"
    with pytest.raises(argparse.ArgumentTypeError):
        names.name_arg("--run")("<run>")
    assert cost_report  # the cost parsers are reached through the yeto CLI above


# -- the CLI entries with a --dry-run: a placeholder passes the dry run, the real command stops

def test_cleanup_dry_run_takes_a_placeholder_and_the_real_cleanup_refuses_it(monkeypatch, capsys):
    from yeto.cost import cleanup

    seen = []
    monkeypatch.setattr(cleanup, "cleanup_run", lambda run, **kw: seen.append((run, kw["dry_run"])) or True)
    assert cost_report.cmd_cleanup(SimpleNamespace(run="<run>", dry_run=True)) == 0
    assert seen == [("<run>", True)]
    assert cost_report.cmd_cleanup(SimpleNamespace(run="<run>", dry_run=False)) == 2
    assert seen == [("<run>", True)]  # nothing released
    assert "--run '<run>' still holds the template placeholder <run>; fill it in before cleanup" in \
        capsys.readouterr().err
    assert cli.build_parser().parse_args(["cleanup", "--run", "<run>", "--dry-run"]).run == "<run>"


def test_engine_sampler_modal_dry_run_takes_a_placeholder_and_the_launch_refuses_it(monkeypatch, capsys):
    from yeto.cloud import modal_engine_sampler as mes

    launched = []
    monkeypatch.setattr(mes.SamplerConfig, "from_env", classmethod(lambda cls, **kw: SimpleNamespace(**kw)))
    monkeypatch.setattr(mes, "dry_run", lambda config: {"problems": []})
    monkeypatch.setattr(mes, "launch", lambda config, wait: launched.append(config.run) or {"rc": 0})
    args = cli.build_parser().parse_args(["engine-sampler-modal", "--run", "<run>", "--dry-run"])
    assert cli.cmd_engine_sampler_modal(args) == 0
    args.dry_run = False
    assert cli.cmd_engine_sampler_modal(args) == 2 and launched == []
    assert "--run '<run>' still holds the template placeholder <run>; fill it in before engine-sampler-modal" in \
        capsys.readouterr().err
    args.run = "k31-agentic-262k-run1"
    assert cli.cmd_engine_sampler_modal(args) == 0 and launched == ["k31-agentic-262k-run1"]


def test_the_spot_watchdog_dry_run_takes_a_placeholder_and_the_watchdog_refuses_it(capsys):
    base = ["--cluster-prefix", "<run>-isl", "--run-id", "r", "--budget-usd", "1"]
    assert watchdog.main([*base, "--dry-run"]) == 0
    capsys.readouterr()
    assert watchdog.main(base) == 2
    assert "--cluster-prefix '<run>-isl' still holds the template placeholder <run>" in capsys.readouterr().err


def test_a_boat_sweep_dry_run_takes_a_placeholder_and_the_sweep_refuses_it(monkeypatch, capsys):
    swept = []
    monkeypatch.setattr(boat_labels, "_default_client", lambda: SimpleNamespace(list_sandboxes=lambda: []))
    monkeypatch.setattr(boat_labels, "sweep", lambda client, **kw: swept.append(kw["run"]) or [])
    assert boat_labels.main(["sweep", "--run", "<run>", "--dry-run"]) == 0
    capsys.readouterr()
    assert boat_labels.main(["sweep", "--run", "<run>"]) == 2 and swept == []
    assert "--run '<run>' still holds the template placeholder <run>; fill it in before sweep" in \
        capsys.readouterr().err
