"""CPU tests of Compose planning: the planner is a fake script, the rest is real.

``plan_compose`` only shells out to ``aenv-compose-plan``, so a ``#!/bin/sh``
script that prints a plan (or exits like the planner does) exercises every path
here without a node.  The two delivery tasks' own compose files are read in
place: they are the ground truth the image check, the FLAG check and the
loopback rewrite must hold against.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from yeto.rl.harness.harbor import agentenv_compose as ac
from yeto.rl.harness.harbor.agentenv_compose import (
    ComposeDefinitionError,
    ComposeInfraError,
    plan_compose,
    rewrite_loopback,
    sanitize_stderr,
    substitution_env,
)

TASKS = Path.home() / "work/cyber_rl_env/yeto-cyber-rl-infra-test"
TASK_785 = TASKS / "785-main/tasks/785"
TASK_EPRINT = TASKS / "papers-eprint-2026-2156/tasks/eprint-2026-2156"
DIGEST = "sha256:" + "a" * 64


def _planner(tmp_path: Path, body: str, *, exit_code: int = 0) -> str:
    """Write a fake planner; ``body`` is the shell run before the exit."""
    script = tmp_path / ac.PLANNER_NAME
    script.write_text("#!/bin/sh\n" + body + f"\nexit {exit_code}\n")
    script.chmod(0o755)
    return str(script)


def _print(document: dict) -> str:
    return "cat <<'JSON'\n" + json.dumps(document) + "\nJSON\n"


def _document(*services: dict, compose_services: dict | None = None) -> dict:
    return {
        "projectName": "p", "projectDirectory": "/t/environment",
        "compose": {"name": "p", "services": compose_services or
                    {s["name"]: {} for s in services}},
        "services": list(services),
    }


def _target_then_main() -> dict:
    """The shape both delivery tasks produce: an image-less main and a target."""
    return _document(
        {"name": "main"},
        {"name": "target", "image": "aenv/target:1"},
        compose_services={
            "main": {"depends_on": {"target": {"condition": "service_healthy"}}},
            "target": {"image": "aenv/target:1", "environment": {"FLAG": "x"}},
        },
    )


def _task(tmp_path: Path, compose: str | None = None, *,
          docker_image: str = "aenv/task:1") -> Path:
    """A task directory; ``task.toml`` carries main's image, as a delivery task does."""
    task = tmp_path / "task-1"
    environment = task / "environment"
    environment.mkdir(parents=True, exist_ok=True)
    (task / "task.toml").write_text(f'[environment]\ndocker_image = "{docker_image}"\n')
    if compose is not None:
        (environment / ac.COMPOSE_FILE_NAME).write_text(compose)
    return task


@pytest.fixture
def good_planner(tmp_path: Path) -> str:
    return _planner(tmp_path, _print(_target_then_main()))


def test_no_compose_file_returns_none(tmp_path: Path) -> None:
    assert plan_compose(_task(tmp_path), flag="f") is None


def test_environment_directory_locates_the_compose_file_and_the_parent_toml(tmp_path: Path) -> None:
    """Harbor's ``environment_dir`` is the environment folder, not the task root."""
    task = _task(tmp_path, "services: {}\n", docker_image="rlfactory-delivery:topic-1")
    (task / "task.toml").write_text(
        '[environment]\ndocker_image = "rlfactory-delivery:topic-1"\nimage_digest = "' + DIGEST + '"\n')
    plan = plan_compose(task / "environment", flag="f",
                        planner=_planner(tmp_path, _print(_target_then_main())))
    assert plan.services[0].image == DIGEST


def test_tests_directory_uses_the_verifier_image(tmp_path: Path) -> None:
    """A separate verifier's compose lives in ``tests/`` and boots the verifier image."""
    task = _task(tmp_path, "services: {}\n")
    (task / "task.toml").write_text(
        '[environment]\ndocker_image = "aenv/agent:1"\n'
        '[verifier.environment]\ndocker_image = "aenv/verifier:1"\n')
    tests = task / "tests"
    tests.mkdir()
    (tests / ac.COMPOSE_FILE_NAME).write_text("services: {}\n")
    plan = plan_compose(tests, flag="f", planner=_planner(tmp_path, _print(_target_then_main())))
    assert plan.services[0].image == "aenv/verifier:1"


def test_image_less_main_is_filled_before_the_planner_runs(tmp_path: Path) -> None:
    """The real planner rejects an image-less main, so the task image goes into the file it loads."""
    task = _task(tmp_path, "services:\n  main:\n    depends_on: {}\n  target:\n    image: aenv/target:1\n")
    seen = tmp_path / "seen-compose"
    planner = _planner(tmp_path, f'cp "$2" {seen}\n' + _print(_target_then_main()))
    plan_compose(task, flag="f", planner=planner)
    text = seen.read_text()
    assert "aenv/task:1" in text
    assert "aenv/task:1" not in (task / "environment" / ac.COMPOSE_FILE_NAME).read_text()


def test_explicit_main_image_wins_over_task_toml(tmp_path: Path) -> None:
    task = _task(tmp_path, "services: {}\n")
    plan = plan_compose(task, flag="f", planner=_planner(tmp_path, _print(_target_then_main())),
                        main_image="aenv/live:1")
    assert plan.services[0].image == "aenv/live:1"


def test_plans_both_services_with_drive_mapping(tmp_path: Path, good_planner: str) -> None:
    task = _task(tmp_path, "services: {}\n")
    plan = plan_compose(task, flag="f", planner=good_planner)

    assert re.fullmatch(r"yeto-task-1-[0-9a-f]{8}", plan.project_name)
    # Both services, in the planner's order; main gets its own drive too.
    assert [s.name for s in plan.services] == ["main", "target"]
    assert [s.drive_id for s in plan.services] == ["compose_0", "compose_1"]
    assert [s.mount_path for s in plan.services] == ["/mnt/compose_0", "/mnt/compose_1"]
    assert [s.local_image for s in plan.services] == [
        "aenv-compose/service-0:local", "aenv-compose/service-1:local"]
    assert plan.services[1].image == "aenv/target:1"     # the drive's source
    assert plan.compose["services"]["target"]["image"] == "aenv-compose/service-1:local"
    # main's image came from task.toml and is replaced like every other one.
    assert plan.services[0].image == "aenv/task:1"
    assert plan.compose["services"]["main"]["image"] == "aenv-compose/service-0:local"
    assert plan.published_ports == ()
    assert plan.warnings == ()


def test_compose_is_a_deep_copy(tmp_path: Path, good_planner: str) -> None:
    task = _task(tmp_path, "services: {}\n")
    first = plan_compose(task, flag="f", planner=good_planner)
    first.compose["services"]["target"]["environment"]["FLAG"] = "mutated"
    second = plan_compose(task, flag="f", planner=good_planner)

    assert second.compose["services"]["target"]["environment"]["FLAG"] == "x"
    assert first.compose["services"] is not second.compose["services"]


def test_project_name_is_normalised_and_valid(tmp_path: Path, good_planner: str) -> None:
    task = tmp_path / "Weird Dir.Name_2"
    (task / "environment").mkdir(parents=True)
    (task / "environment" / ac.COMPOSE_FILE_NAME).write_text("services: {}\n")
    (task / "task.toml").write_text('[environment]\ndocker_image = "aenv/t:1"\n')
    plan = plan_compose(task, flag="f", planner=good_planner)
    assert re.fullmatch(r"[a-z0-9][a-z0-9_-]*", plan.project_name)
    assert plan.project_name.startswith("yeto-weird-dir-name_2-")


def test_main_falls_back_to_the_task_digest_when_the_name_is_unresolvable(tmp_path: Path) -> None:
    task = _task(tmp_path, "services: {}\n", docker_image="rlfactory-delivery:topic-1")
    (task / "task.toml").write_text(
        '[environment]\ndocker_image = "rlfactory-delivery:topic-1"\nimage_digest = "' + DIGEST + '"\n')
    plan = plan_compose(task, flag="f", planner=_planner(tmp_path, _print(_target_then_main())))
    assert plan.services[0].image == DIGEST


def test_flag_may_be_absent(tmp_path: Path) -> None:
    task = _task(tmp_path, "services: {}\n")
    seen = tmp_path / "flag"
    planner = _planner(tmp_path, f'printf "%s" "${{FLAG-unset}}" > {seen}\n'
                       + _print(_target_then_main()))
    plan_compose(task, flag=None, planner=planner)
    assert seen.read_text() == "unset"


def test_planner_receives_flag_and_project_flags(tmp_path: Path) -> None:
    task = _task(tmp_path, "services: {}\n")
    args = tmp_path / "args"
    planner = _planner(tmp_path, _print(_target_then_main())
                       + f'printf "%s\\n" "$@" > {args}; printf "%s\\n" "$FLAG" >> {args}')
    plan_compose(task, flag="the-flag", planner=planner)

    recorded = args.read_text().splitlines()
    compose_path = task / "environment" / ac.COMPOSE_FILE_NAME
    assert recorded[:3] == ["-f", str(compose_path), "--project-directory"]
    assert recorded[3] == str(compose_path.parent)
    assert recorded[4] == "-p"
    assert recorded[5].startswith("yeto-task-1-")
    assert recorded[6] == "the-flag"


def test_explicit_env_overrides_the_process_environment(tmp_path: Path) -> None:
    task = _task(tmp_path, "services: {}\n")
    echo = tmp_path / "env-value"
    planner = _planner(tmp_path, f'printf "%s" "$RLF_TARGET_HOST" > {echo}\n'
                       + _print(_target_then_main()))
    old = os.environ.get("RLF_TARGET_HOST")
    os.environ["RLF_TARGET_HOST"] = "from-os"
    try:
        plan_compose(task, flag="f", planner=planner, env={"RLF_TARGET_HOST": "from-arg"})
    finally:
        if old is None:
            del os.environ["RLF_TARGET_HOST"]
        else:
            os.environ["RLF_TARGET_HOST"] = old
    assert echo.read_text() == "from-arg"


def test_warnings_are_collected_from_stderr(tmp_path: Path) -> None:
    task = _task(tmp_path, "services: {}\n")
    planner = _planner(tmp_path, "echo 'warning: services.web.build.labels is ignored' >&2\n"
                       + _print(_target_then_main()))
    plan = plan_compose(task, flag="f", planner=planner)
    # sanitize_stderr drops the "warning: " prefix, as it does in the CLI.
    assert plan.warnings == ("services.web.build.labels is ignored",)


@pytest.mark.skipif(not (TASK_785 / "environment/docker-compose.yaml").is_file(),
                    reason="delivery task 785 not present")
def test_missing_flag_surfaces_the_planner_message(tmp_path: Path) -> None:
    planner = _planner(
        tmp_path,
        "printf '\\033[31mtime=2026-12-01T00:00:00Z level=error msg=\"required variable FLAG is "
        "missing a value\"\\033[0m\\n' >&2",
        exit_code=ac.EXIT_INVALID)
    with pytest.raises(ComposeDefinitionError) as caught:
        plan_compose(TASK_785, flag="", planner=planner)
    assert "required variable FLAG is missing a value" in str(caught.value)
    assert "\033[" not in str(caught.value)


@pytest.mark.skipif(not (TASK_785 / "environment/docker-compose.yaml").is_file(),
                    reason="delivery task 785 not present")
def test_unresolvable_image_names_the_build_command(tmp_path: Path) -> None:
    planner = _planner(tmp_path, _print(_document(
        {"name": "main"}, {"name": "target", "image": "yetalabs/785:20261129"},
        compose_services={"main": {}, "target": {"image": "yetalabs/785:20261129"}})))
    with pytest.raises(ComposeDefinitionError) as caught:
        plan_compose(TASK_785, flag="f", planner=planner)
    message = str(caught.value)
    assert "yetalabs/785" in message
    assert "aenv build --image" in message


@pytest.mark.parametrize("image", ["aenv/785:20261129", "aenv/x", DIGEST, "aenv/a.b-c_d:e.f"])
def test_resolvable_images_pass(tmp_path: Path, image: str) -> None:
    task = _task(tmp_path, "services: {}\n")
    planner = _planner(tmp_path, _print(_document({"name": "main", "image": image})))
    assert plan_compose(task, flag="f", planner=planner).services[0].image == image


@pytest.mark.parametrize("image", ["yetalabs/785:20261129", "registry:5000/x:y", "sha256:abc", "Aenv/x"])
def test_unresolvable_images_are_rejected(tmp_path: Path, image: str) -> None:
    task = _task(tmp_path, "services: {}\n")
    planner = _planner(tmp_path, _print(_document({"name": "main", "image": image})))
    with pytest.raises(ComposeDefinitionError):
        plan_compose(task, flag="f", planner=planner)


def test_service_needs_image_or_build(tmp_path: Path) -> None:
    # No task.toml image to fall back to, and the compose declares nothing: rejected.
    task = _task(tmp_path, "services: {}\n", docker_image="")
    planner = _planner(tmp_path, _print(_document({"name": "main"})))
    with pytest.raises(ComposeDefinitionError, match="image or a build"):
        plan_compose(task, flag="f", planner=planner)


def test_built_service_is_accepted(tmp_path: Path) -> None:
    task = _task(tmp_path, "services: {}\n")
    document = _document({"name": "main"},
                         {"name": "target", "build": {"context": "/t", "dockerfile": ""}})
    plan = plan_compose(task, flag="f", planner=_planner(tmp_path, _print(document)))
    assert plan.services[1].image == ""
    assert plan.compose["services"]["target"]["image"] == "aenv-compose/service-1:local"


def test_builtby_must_name_a_service(tmp_path: Path) -> None:
    task = _task(tmp_path, "services: {}\n")
    bad = _planner(tmp_path, _print(_document(
        {"name": "main", "image": "aenv/x:1", "builtBy": "ghost"})))
    with pytest.raises(ComposeDefinitionError, match="builtBy"):
        plan_compose(task, flag="f", planner=bad)

    good = _planner(tmp_path, _print(_document(
        {"name": "main", "image": "aenv/x:1", "builtBy": "builder"},
        {"name": "builder", "image": "aenv/x:1", "build": {"context": "/t", "dockerfile": ""}})))
    assert plan_compose(task, flag="f", planner=good).services[0].image == "aenv/x:1"


@pytest.mark.parametrize("count", [0, 25])
def test_service_count_bounds(tmp_path: Path, count: int) -> None:
    task = _task(tmp_path, "services: {}\n")
    services = [{"name": "main" if i == 0 else f"s{i}", "image": "aenv/x:1"} for i in range(count)]
    if count == 0:
        services = []
    planner = _planner(tmp_path, _print(_document(*services)))
    with pytest.raises(ComposeDefinitionError, match="1..24"):
        plan_compose(task, flag="f", planner=planner)


def test_main_is_required(tmp_path: Path) -> None:
    task = _task(tmp_path, "services: {}\n")
    planner = _planner(tmp_path, _print(_document({"name": "web", "image": "aenv/x:1"})))
    with pytest.raises(ComposeDefinitionError, match="'main'"):
        plan_compose(task, flag="f", planner=planner)


def _with_ports(*services_ports: list) -> dict:
    services = [{"name": "main"}] + [
        {"name": f"s{i}", "image": "aenv/x:1"} for i in range(1, len(services_ports))]
    compose = {s["name"]: {"image": s.get("image", "")} for s in services}
    for service, ports in zip(services, services_ports):
        compose[service["name"]]["ports"] = ports
    return _document(*services, compose_services=compose)


def test_published_ports_are_collected_sorted_unique(tmp_path: Path) -> None:
    task = _task(tmp_path, "services: {}\n")
    planner = _planner(tmp_path, _print(_with_ports(
        ["0.0.0.0:8080:80", "9090:90"],
        [{"target": 91, "published": "7070", "host_ip": "::", "protocol": "tcp"}])))
    plan = plan_compose(task, flag="f", planner=planner)
    assert plan.published_ports == (7070, 8080, 9090)


def test_conflicting_port_is_rejected(tmp_path: Path) -> None:
    task = _task(tmp_path, "services: {}\n")
    planner = _planner(tmp_path, _print(_with_ports(["8080:80"], ["8080:80"])))
    with pytest.raises(ComposeDefinitionError, match="already published by service main"):
        plan_compose(task, flag="f", planner=planner)


def test_envd_port_is_rejected(tmp_path: Path) -> None:
    task = _task(tmp_path, "services: {}\n")
    planner = _planner(tmp_path, _print(_with_ports([], [f"{ac.ENVD_PORT}:80"])))
    with pytest.raises(ComposeDefinitionError, match="reserved for envd"):
        plan_compose(task, flag="f", planner=planner)


@pytest.mark.parametrize("ports", [["80"], [{"target": 80}], [{"target": 80, "published": ""}]])
def test_dynamic_port_is_rejected(tmp_path: Path, ports: list) -> None:
    task = _task(tmp_path, "services: {}\n")
    planner = _planner(tmp_path, _print(_with_ports(ports)))
    with pytest.raises(ComposeDefinitionError, match="fixed published ports"):
        plan_compose(task, flag="f", planner=planner)


def test_non_tcp_port_is_rejected(tmp_path: Path) -> None:
    task = _task(tmp_path, "services: {}\n")
    planner = _planner(tmp_path, _print(_with_ports(["8080:80/udp"])))
    with pytest.raises(ComposeDefinitionError, match="only TCP"):
        plan_compose(task, flag="f", planner=planner)


def test_loopback_host_ip_is_rejected(tmp_path: Path) -> None:
    task = _task(tmp_path, "services: {}\n")
    planner = _planner(tmp_path, _print(_with_ports(["127.0.0.1:8080:80"])))
    with pytest.raises(ComposeDefinitionError, match="host_ip must be"):
        plan_compose(task, flag="f", planner=planner)


def test_exit_65_is_a_definition_error_other_codes_are_infra(tmp_path: Path) -> None:
    task = _task(tmp_path, "services: {}\n")
    invalid = _planner(tmp_path, "echo 'services.a.volumes: unsupported' >&2",
                       exit_code=ac.EXIT_INVALID)
    with pytest.raises(ComposeDefinitionError, match="unsupported"):
        plan_compose(task, flag="f", planner=invalid)

    crashed = _planner(tmp_path, "echo boom >&2", exit_code=2)
    with pytest.raises(ComposeInfraError, match="boom"):
        plan_compose(task, flag="f", planner=crashed)


def test_non_object_stdout_is_infra(tmp_path: Path) -> None:
    task = _task(tmp_path, "services: {}\n")
    planner = _planner(tmp_path, "echo '[1, 2]'")
    with pytest.raises(ComposeInfraError, match="not an object"):
        plan_compose(task, flag="f", planner=planner)


def test_bad_stdout_is_infra(tmp_path: Path) -> None:
    task = _task(tmp_path, "services: {}\n")
    planner = _planner(tmp_path, "echo not-json")
    with pytest.raises(ComposeInfraError, match="invalid Compose planner output"):
        plan_compose(task, flag="f", planner=planner)


def test_missing_planner_is_infra(tmp_path: Path) -> None:
    task = _task(tmp_path, "services: {}\n")
    with pytest.raises(ComposeInfraError, match="not found"):
        plan_compose(task, flag="f", planner=str(tmp_path / "absent"))


def test_timeout_is_infra(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    task = _task(tmp_path, "services: {}\n")
    planner = _planner(tmp_path, "sleep 5")
    monkeypatch.setattr(ac, "PLAN_TIMEOUT_S", 0.2)
    with pytest.raises(ComposeInfraError, match="timed out"):
        plan_compose(task, flag="f", planner=planner)


def test_sanitize_stderr_keeps_the_tail() -> None:
    text = "\n".join(f"time=2026-01-01T00:00:00Z level=info msg=\"step {i}\"" for i in range(30))
    text += "\n\033[31mtime=t level=error msg=\"the real reason\"\033[0m\n"
    survivors = sanitize_stderr(text).splitlines()
    assert survivors[-1] == "the real reason"
    assert survivors == [f"step {i}" for i in range(16, 30)] + ["the real reason"]
    assert len(sanitize_stderr("x" * 5000)) == 2000
    assert sanitize_stderr("a\nb") == "a\nb"


def test_substitution_env_keeps_the_target_variable_spelling() -> None:
    compose = {"services": {"main": {"environment": {
        "URL": "http://${RLF_TARGET_HOST}:${RLF_TARGET_PORT}/", "OTHER": "x"}}}}
    plan = ac.ComposePlan("p", compose, (), (), ())
    # Host unknown: the reference itself is handed to the planner so the variable survives.
    env = substitution_env(plan, flag="the-flag", target_host=None, target_port="31337",
                           extra={"EXTRA": "1"})
    assert env["FLAG"] == "the-flag"
    assert env["RLF_TARGET_HOST"] == "${RLF_TARGET_HOST}"
    assert env["RLF_TARGET_PORT"] == "31337"
    assert env["EXTRA"] == "1"
    # Known host: it is rendered in.
    assert substitution_env(plan, flag="f", target_host="target", target_port=None,
                            extra={})["RLF_TARGET_HOST"] == "target"


def test_substitution_env_leaves_unreferenced_variables_out() -> None:
    plan = ac.ComposePlan("p", {"services": {"main": {"environment": {"A": "1"}}}}, (), (), ())
    assert substitution_env(plan, flag="f", target_host="t", target_port="1",
                            extra={}) == {"FLAG": "f"}


def _eprint_rendered_compose() -> dict:
    """What the planner renders for the eprint task: main's env stays interpolated."""
    return {
        "name": "p",
        "services": {
            "main": {
                "depends_on": {"target": {"condition": "service_healthy"}},
                "environment": {
                    # The port came through --env, the host was left as a reference.
                    "RLF_TARGET_HOST": "$${RLF_TARGET_HOST}",
                    "RLF_TARGET_PORT": "31337",
                    "KEEP_LOCAL": "http://127.0.0.1:31337/health",
                    "BY_NAME": "target:31337",
                },
            },
            "target": {
                "image": "aenv-compose/service-1:local",
                "environment": {"FLAG": "f", "RLF_TARGET_HOST": "127.0.0.1"},
                "ports": ["31337:31337"],
                "healthcheck": {"test": ["CMD-SHELL",
                                         "python3 -c \"import urllib.request; "
                                         "urllib.request.urlopen('http://127.0.0.1:31337/health')\""]},
            },
            "harbor-docker-egress-control-sidecar": {"extra_hosts": ["target:127.0.0.1"]},
        },
    }


def test_rewrite_loopback_only_touches_the_target_entries() -> None:
    compose = _eprint_rendered_compose()
    out = rewrite_loopback(compose, host_var="RLF_TARGET_HOST", port_var="RLF_TARGET_PORT",
                           proxy_host="31337-sb_1.example")
    main_env = out["services"]["main"]["environment"]
    # The escaped variable pair and the literal loopback pair both point at the proxy.
    assert main_env["RLF_TARGET_HOST"] == "31337-sb_1.example"
    assert main_env["RLF_TARGET_PORT"] == "31337"
    # Unrelated values stay.
    assert main_env["KEEP_LOCAL"] == "http://127.0.0.1:31337/health"   # a URL, untouched
    assert main_env["BY_NAME"] == "target:31337"                        # the service name stays
    # Other services and the dependency name are untouched.
    assert out["services"]["target"]["environment"]["RLF_TARGET_HOST"] == "127.0.0.1"
    assert out["services"]["target"]["ports"] == ["31337:31337"]
    assert out["services"]["main"]["depends_on"] == {"target": {"condition": "service_healthy"}}
    assert out["services"]["harbor-docker-egress-control-sidecar"]["extra_hosts"] == [
        "target:127.0.0.1"]
    # The input compose is not mutated.
    assert compose["services"]["main"]["environment"]["RLF_TARGET_HOST"] == "$${RLF_TARGET_HOST}"


def test_rewrite_loopback_unrendered_pair_is_rewritten() -> None:
    """A planner-escaping ``$${V}:$${W}`` pair (and its half-concrete form) is a target value."""
    compose = {"services": {"main": {"environment": {
        "RLF_TARGET_PORT": "31337",
        "PAIR": "$${RLF_TARGET_HOST}:$${RLF_TARGET_PORT}",
        "HALF": "$${RLF_TARGET_HOST}:31337",
        "OUTSIDE": "http://$${RLF_TARGET_HOST}:$${RLF_TARGET_PORT}/instance",
    }}}}
    out = rewrite_loopback(compose, host_var="RLF_TARGET_HOST", port_var="RLF_TARGET_PORT",
                           proxy_host="p.example")
    env = out["services"]["main"]["environment"]
    assert env["PAIR"] == "p.example:31337"
    assert env["HALF"] == "p.example:31337"
    assert env["RLF_TARGET_PORT"] == "31337"
    # A whole-URL value is not a bare address.
    assert env["OUTSIDE"] == "http://$${RLF_TARGET_HOST}:$${RLF_TARGET_PORT}/instance"


def test_rewrite_loopback_plain_literal_form() -> None:
    compose = {"services": {"main": {"environment": {
        "TARGET_URL": "http://127.0.0.1:31337/instance",   # not a bare host:port -> unchanged
        "TARGET": "127.0.0.1:31337",                        # a bare target address -> rewritten
        "SELF": "127.0.0.1:8000",                           # another loopback port -> rewritten
        "NUM": 7,
    }}}}
    out = rewrite_loopback(compose, host_var="RLF_TARGET_HOST", port_var="RLF_TARGET_PORT",
                           proxy_host="p.example")
    env = out["services"]["main"]["environment"]
    assert env["TARGET"] == "p.example:31337"
    assert env["SELF"] == "p.example:8000"
    assert env["TARGET_URL"] == "http://127.0.0.1:31337/instance"
    assert env["NUM"] == 7


def test_rewrite_loopback_list_environment_form() -> None:
    compose = {"services": {"main": {"environment": [
        "RLF_TARGET_HOST=127.0.0.1", "RLF_TARGET_PORT=31337",
        "ATTACH=127.0.0.1:31337", "PLAIN=keep",
        # A bare IPv6 loopback only counts under the host variable's own name.
        "V6=[::1]:31337", "RLF_TARGET_HOST=::1"]}}}
    out = rewrite_loopback(compose, host_var="RLF_TARGET_HOST", port_var="RLF_TARGET_PORT",
                           proxy_host="p.example")
    assert out["services"]["main"]["environment"] == [
        "RLF_TARGET_HOST=p.example", "RLF_TARGET_PORT=31337",
        "ATTACH=p.example:31337", "PLAIN=keep",
        "V6=p.example:31337", "RLF_TARGET_HOST=p.example"]


@pytest.mark.skipif(not (TASK_785 / "environment/docker-compose.yaml").is_file(),
                    reason="delivery task 785 not present")
def test_rewrite_loopback_leaves_the_785_service_name_form_alone() -> None:
    """785 addresses the target as ``target:8080``: the service name resolves in the guest."""
    compose = {"services": {
        "main": {"environment": {"RLF_TARGET_HOST": "target", "RLF_TARGET_PORT": "8080",
                                 "SELF": "http://127.0.0.1:8080/"}},
        "target": {"image": "aenv-compose/service-1:local",
                   "environment": {"FLAG": "f", "PORT": "8080"},
                   "healthcheck": {"test": ["CMD-SHELL", "python3 -c \"import socket; "
                                            "socket.create_connection(('127.0.0.1',8080),2)\""]}},
    }}
    out = rewrite_loopback(compose, host_var="RLF_TARGET_HOST", port_var="RLF_TARGET_PORT",
                           proxy_host="8080-sb.example")
    assert out["services"]["main"]["environment"] == {
        "RLF_TARGET_HOST": "target", "RLF_TARGET_PORT": "8080",
        "SELF": "http://127.0.0.1:8080/"}
    assert out["services"]["target"]["healthcheck"]["test"][1].count("127.0.0.1") == 1


def test_rewrite_loopback_without_main_is_a_no_op() -> None:
    compose = {"services": {"web": {"environment": {"A": "127.0.0.1:31337"}}}}
    assert rewrite_loopback(compose, host_var="RLF_TARGET_HOST", port_var="RLF_TARGET_PORT",
                            proxy_host="p") == compose


@pytest.mark.skipif(not (TASK_EPRINT / "environment/docker-compose.yaml").is_file(),
                    reason="delivery task eprint not present")
def test_eprint_task_planner_receives_flag_and_keeps_the_host_reference() -> None:
    """The real eprint compose through the real planner arguments, planner faked out.

    ``substitution_env`` is what ``trial`` hands ``plan_compose``: FLAG gets its
    literal and the unknown target host stays a reference, which then lands in
    main's rendered environment for :func:`rewrite_loopback` to rewrite.
    """
    import yaml

    from yeto.rl.harness.harbor.agentenv_compose import MAIN_SERVICE, _main_variables

    compose = yaml.safe_load((TASK_EPRINT / "environment/docker-compose.yaml").read_text())
    compose["services"]["main"].setdefault("environment", {})
    # What Harbor merged from [environment.env]; the loopback host, an unrendered main.
    compose["services"]["main"]["environment"].update({
        "RLF_TARGET_HOST": "127.0.0.1", "RLF_TARGET_PORT": "31337",
        "TARGET_URL": "http://${RLF_TARGET_HOST}:${RLF_TARGET_PORT}/instance"})
    plan = ac.ComposePlan("p", compose, (), (), ())
    env = substitution_env(plan, flag="the-flag", target_host=None, target_port="31337",
                           extra={})
    assert env == {"FLAG": "the-flag", "RLF_TARGET_HOST": "${RLF_TARGET_HOST}",
                   "RLF_TARGET_PORT": "31337"}
    assert MAIN_SERVICE in plan.compose["services"]
    assert {"RLF_TARGET_HOST", "RLF_TARGET_PORT"} <= _main_variables(plan.compose)
    # Only main's references matter; the target's own env does not drive the substitution.
    assert "RLF_TARGET_HOST" not in plan.compose["services"]["target"]["environment"]


@pytest.mark.skipif(not (TASK_EPRINT / "environment/docker-compose.yaml").is_file(),
                    reason="delivery task eprint not present")
def test_eprint_task_end_to_end_with_fake_planner(tmp_path: Path) -> None:
    """The real eprint compose, planner faked: rewrite leaves the target service alone."""
    import yaml

    compose = yaml.safe_load((TASK_EPRINT / "environment/docker-compose.yaml").read_text())
    compose["services"]["main"].setdefault("environment", {})
    compose["services"]["main"]["environment"].update({
        "RLF_TARGET_HOST": "$${RLF_TARGET_HOST}",
        "RLF_TARGET_PORT": "31337",
    })
    compose["services"]["target"]["image"] = "aenv-compose/service-1:local"
    # The delivery topology publishes the target's port; Harbor derives main's env.
    compose["services"]["target"]["ports"] = ["31337:31337"]
    document = _document(
        {"name": "main", "image": "aenv/workspace:1"},
        {"name": "target", "image": "aenv/rlfactory-target:papers-eprint-2026-2156-1b9d88be0580"},
        # Harbor gives the sidecar its image when it merges its own compose in.
        {"name": "harbor-docker-egress-control-sidecar", "image": "aenv/harbor-egress:1"},
        compose_services=compose["services"])
    plan = plan_compose(TASK_EPRINT, flag="the-flag",
                        planner=_planner(tmp_path, _print(document)))

    assert [s.name for s in plan.services] == [
        "main", "target", "harbor-docker-egress-control-sidecar"]
    rewritten = rewrite_loopback(plan.compose, host_var="RLF_TARGET_HOST",
                                 port_var="RLF_TARGET_PORT", proxy_host="31337-sb.example")
    main = rewritten["services"]["main"]
    assert main["environment"] == {
        "RLF_TARGET_HOST": "31337-sb.example", "RLF_TARGET_PORT": "31337"}
    assert main["depends_on"]["target"]["condition"] == "service_healthy"
    # The service name "target" everywhere is not the loopback address and stays.
    assert "target" in rewritten["services"]
    # The fake planner passes the raw file through, so this still carries ${FLAG:?...}.
    assert "FLAG must be set by the harness" in (
        rewritten["services"]["target"]["environment"]["FLAG"])
    # The target's published port is collected and the list is not reordered.
    assert plan.published_ports == (31337,)
    assert rewritten["services"]["target"]["ports"] == ["31337:31337"]
    assert rewritten["services"]["harbor-docker-egress-control-sidecar"]["extra_hosts"] == [
        "target:127.0.0.1"]
