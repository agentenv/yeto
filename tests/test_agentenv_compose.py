"""CPU tests of Compose planning.

``plan_compose`` only shells out to ``aenv-compose-plan``, so a ``#!/bin/sh``
script that prints a plan (or exits like the planner does) exercises the error
paths without a node.  Everything that depends on how a project is *loaded* --
the delivery tasks' own compose files, Harbor's sidecar, builds, two trials'
flags -- runs the real planner (skipped when it is not installed), because a
fake one would only echo back what the test assumed.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from yeto.rl.harness.harbor import agentenv_compose as ac
from yeto.rl.harness.harbor.agentenv_compose import (
    ComposeDefinitionError,
    ComposeInfraError,
    plan_compose,
    pulled_reference,
    rewrite_loopback,
    sanitize_stderr,
)

TASKS = Path.home() / "work/cyber_rl_env/yeto-cyber-rl-infra-test"
TASK_785 = TASKS / "785-main/tasks/785"
TASK_EPRINT = TASKS / "papers-eprint-2026-2156/tasks/eprint-2026-2156"
DIGEST = "sha256:" + "a" * 64
REAL_PLANNER = shutil.which(ac.PLANNER_NAME) or shutil.which(
    str(Path.home() / ".local/bin" / ac.PLANNER_NAME))
needs_planner = pytest.mark.skipif(REAL_PLANNER is None, reason="aenv-compose-plan not installed")
needs_785 = pytest.mark.skipif(not (TASK_785 / "environment/docker-compose.yaml").is_file(),
                               reason="delivery task 785 not present")
needs_eprint = pytest.mark.skipif(not (TASK_EPRINT / "environment/docker-compose.yaml").is_file(),
                                  reason="delivery task eprint not present")
MAP_785 = {"yetalabs/785-agent:20261129": "aenv/docker.io/yetalabs/785-agent:20261129",
           "yetalabs/785-verifier:20261129": "aenv/docker.io/yetalabs/785-verifier:20261129",
           "yetalabs/785:20261129": "aenv/docker.io/yetalabs/785:20261129"}
MAP_EPRINT = {
    "rlfactory-delivery:papers-eprint-2026-2156-workspace-f84186039695": "aenv/eprint-workspace:f8418603",
    "rlfactory-target:papers-eprint-2026-2156-1b9d88be0580": "aenv/eprint-target:1b9d88be",
}


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    """No ambient image map, and no build cached by another test."""
    monkeypatch.delenv(ac.IMAGE_MAP_ENV, raising=False)
    monkeypatch.setattr(ac, "_BUILT", {})
    monkeypatch.setattr(ac, "_BUILD_LOCKS", {})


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
    task = _task(tmp_path, "services: {}\n", docker_image="aenv/topic:1")
    plan = plan_compose(task / "environment", flag="f",
                        planner=_planner(tmp_path, _print(_target_then_main())))
    assert plan.services[0].image == "aenv/topic:1"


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


def test_docker_image_digest_is_never_an_aenv_digest(tmp_path: Path) -> None:
    """``image_digest`` is Docker's manifest digest; AgentENV's ``sha256:`` is another namespace."""
    task = _task(tmp_path, "services: {}\n", docker_image="rlfactory-delivery:topic-1")
    (task / "task.toml").write_text(
        '[environment]\ndocker_image = "rlfactory-delivery:topic-1"\nimage_digest = "' + DIGEST + '"\n')
    planner = _planner(tmp_path, _print(_target_then_main()))
    with pytest.raises(ComposeDefinitionError, match="rlfactory-delivery:topic-1") as caught:
        plan_compose(task, flag="f", planner=planner)
    assert DIGEST not in str(caught.value)
    plan = plan_compose(task, flag="f", planner=planner,
                        image_map={"rlfactory-delivery:topic-1": "aenv/topic:1"})
    assert plan.services[0].image == "aenv/topic:1"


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
        plan_compose(TASK_785, flag="f", planner=planner, main_image="aenv/agent:1")
    message = str(caught.value)
    assert "yetalabs/785" in message
    assert "aenv pull --image yetalabs/785:20261129" in message
    assert "aenv_images" in message


@pytest.mark.parametrize("image", [
    "aenv/785:20261129", "aenv/x", DIGEST, "aenv/a.b-c_d:e.f",
    # What ``aenv pull --image`` / auto-publication names a pulled image's copy.
    "aenv/docker.io/library/python:3.12", "aenv/docker.io/yetalabs/785:20261129",
    "aenv/registry.example.com/team/web:v1", "aenv/ghcr.io/org/app__x/svc"])
def test_resolvable_images_pass(tmp_path: Path, image: str) -> None:
    task = _task(tmp_path, "services: {}\n")
    planner = _planner(tmp_path, _print(_document({"name": "main", "image": image})))
    assert plan_compose(task, flag="f", planner=planner).services[0].image == image


@pytest.mark.parametrize("image", [
    "yetalabs/785:20261129", "registry:5000/x:y", "sha256:abc", "Aenv/x",
    # The gateway's own rejects: a path without a dotted host, upper case, two tags.
    "aenv/team/web:v1", "aenv/Web:v1", "aenv/web:v1:extra", "aenv/", "aenv/a..b"])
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


def test_a_build_the_task_file_does_not_declare_is_rejected(tmp_path: Path) -> None:
    """A drive needs an image: a service still declaring build never yields an empty one."""
    task = _task(tmp_path, "services: {}\n")
    document = _document({"name": "main"},
                         {"name": "target", "build": {"context": "/t", "dockerfile": ""}})
    with pytest.raises(ComposeDefinitionError, match="declares build outside"):
        plan_compose(task, flag="f", planner=_planner(tmp_path, _print(document)))


def test_builtby_must_name_a_service(tmp_path: Path) -> None:
    task = _task(tmp_path, "services: {}\n")
    bad = _planner(tmp_path, _print(_document(
        {"name": "main", "image": "aenv/x:1", "builtBy": "ghost"})))
    with pytest.raises(ComposeDefinitionError, match="builtBy"):
        plan_compose(task, flag="f", planner=bad)

    good = _planner(tmp_path, _print(_document(
        {"name": "main", "image": "aenv/x:1", "builtBy": "builder"},
        {"name": "builder", "image": "aenv/x:1"})))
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


def test_a_stdin_protocol_planner_is_named_as_too_old(tmp_path: Path) -> None:
    # AgentENV 0.2.5's release planner reads a JSON request on stdin and fails on EOF.
    task = _task(tmp_path, "services: {}\n")
    old = _planner(tmp_path, "echo 'decode planner request: EOF' >&2", exit_code=1)
    with pytest.raises(ComposeInfraError, match=">= 0.2.6"):
        plan_compose(task, flag="f", planner=old)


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


# -- image map ---------------------------------------------------------------------


@pytest.mark.parametrize(("docker", "aenv"), [
    ("yetalabs/785:20261129", "aenv/docker.io/yetalabs/785:20261129"),
    ("python:3.12", "aenv/docker.io/library/python:3.12"),
    ("ubuntu", "aenv/docker.io/library/ubuntu:latest"),
    ("ghcr.io/org/app:v1", "aenv/ghcr.io/org/app:v1"),
    ("Docker.IO/library/python:3", "aenv/docker.io/library/python:3"),
])
def test_pulled_reference_follows_aenv_pull(docker: str, aenv: str) -> None:
    assert pulled_reference(docker) == aenv


@pytest.mark.parametrize("docker", [
    "python:3.12@sha256:" + "b" * 64,   # only tag references are published
    "registry:5000/x:y", "localhost/x:1",
])
def test_pulled_reference_has_no_copy_for_digests_and_ported_hosts(docker: str) -> None:
    assert pulled_reference(docker) is None


def test_image_map_translates_every_service(tmp_path: Path) -> None:
    task = _task(tmp_path, "services: {}\n", docker_image="yetalabs/785-agent:20261129")
    planner = _planner(tmp_path, _print(_document(
        {"name": "main"}, {"name": "target", "image": "yetalabs/785:20261129"})))
    plan = plan_compose(task, flag="f", planner=planner, image_map=MAP_785)
    assert [s.image for s in plan.services] == [
        "aenv/docker.io/yetalabs/785-agent:20261129", "aenv/docker.io/yetalabs/785:20261129"]
    # The rendered project runs the local tags; only the drives carry the mapped refs.
    assert plan.compose["services"]["target"]["image"] == "aenv-compose/service-1:local"


def test_image_map_from_the_environment_json_and_file(tmp_path: Path,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    task = _task(tmp_path, "services: {}\n", docker_image="aenv/task:1")
    planner = _planner(tmp_path, _print(_document(
        {"name": "main"}, {"name": "target", "image": "yetalabs/785:20261129"})))
    monkeypatch.setenv(ac.IMAGE_MAP_ENV, json.dumps({"yetalabs/785:20261129": "aenv/t:env"}))
    assert plan_compose(task, flag="f", planner=planner).services[1].image == "aenv/t:env"
    # The explicit kwarg wins over the shared map.
    assert plan_compose(task, flag="f", planner=planner,
                        image_map={"yetalabs/785:20261129": "aenv/t:kw"}).services[1].image == "aenv/t:kw"
    path = tmp_path / "images.json"
    path.write_text(json.dumps({"yetalabs/785:20261129": "aenv/t:file"}))
    monkeypatch.setenv(ac.IMAGE_MAP_ENV, str(path))
    assert plan_compose(task, flag="f", planner=planner).services[1].image == "aenv/t:file"


def test_pulled_convention_is_opt_in(tmp_path: Path) -> None:
    task = _task(tmp_path, "services: {}\n", docker_image="aenv/task:1")
    planner = _planner(tmp_path, _print(_document(
        {"name": "main"}, {"name": "target", "image": "yetalabs/785:20261129"})))
    with pytest.raises(ComposeDefinitionError, match="'\\*': 'pulled'"):
        plan_compose(task, flag="f", planner=planner)
    plan = plan_compose(task, flag="f", planner=planner, image_map={"*": "pulled"})
    assert plan.services[1].image == "aenv/docker.io/yetalabs/785:20261129"


def test_pulled_convention_does_not_guess_a_digest_reference(tmp_path: Path) -> None:
    pinned = "python:3.12@sha256:" + "b" * 64
    task = _task(tmp_path, "services: {}\n", docker_image="aenv/task:1")
    planner = _planner(tmp_path, _print(_document({"name": "main"}, {"name": "t", "image": pinned})))
    with pytest.raises(ComposeDefinitionError, match="not a resolvable reference"):
        plan_compose(task, flag="f", planner=planner, image_map={"*": "pulled"})


@pytest.mark.parametrize("bad", [{"x:1": "yetalabs/x:1"}, {"*": "docker"}])
def test_a_malformed_image_map_is_rejected(tmp_path: Path, bad: dict) -> None:
    task = _task(tmp_path, "services: {}\n")
    with pytest.raises(ComposeDefinitionError, match="image map"):
        plan_compose(task, flag="f", planner=_planner(tmp_path, _print(_target_then_main())),
                     image_map=bad)


# -- what Harbor adds to the project -----------------------------------------------


def test_harbor_sidecar_and_its_references_are_dropped_before_planning(tmp_path: Path) -> None:
    task = _task(tmp_path, (
        "services:\n"
        "  main:\n"
        "    network_mode: service:harbor-docker-egress-control-sidecar\n"
        "    depends_on: [harbor-docker-egress-control-sidecar, target]\n"
        "  target:\n"
        "    image: aenv/target:1\n"
        "    depends_on:\n"
        "      harbor-docker-egress-control-sidecar: {condition: service_healthy}\n"
        "  harbor-docker-egress-control-sidecar:\n"
        "    extra_hosts: ['target:127.0.0.1']\n"))
    seen = tmp_path / "seen-compose"
    plan_compose(task, flag="f", planner=_planner(tmp_path, f'cp "$2" {seen}\n'
                                                  + _print(_target_then_main())))
    import yaml

    services = yaml.safe_load(seen.read_text())["services"]
    assert set(services) == {"main", "target"}
    assert services["main"] == {"depends_on": ["target"], "image": "aenv/task:1"}
    assert "depends_on" not in services["target"]


def test_main_gets_harbors_keepalive_unless_it_declares_a_command(tmp_path: Path) -> None:
    task = _task(tmp_path, "services: {}\n")
    bare = _document({"name": "main"}, compose_services={"main": {"command": None}})
    plan = plan_compose(task, flag="f", planner=_planner(tmp_path, _print(bare)))
    assert plan.compose["services"]["main"]["command"] == ["sh", "-c", "sleep infinity"]
    # Harbor merges the task file over its keepalive: a declared command replaces it ...
    own = _document({"name": "main"}, compose_services={"main": {"command": ["serve"]}})
    plan = plan_compose(task, flag="f", planner=_planner(tmp_path, _print(own)))
    assert plan.compose["services"]["main"]["command"] == ["serve"]
    # ... and an entrypoint alone keeps it, as the entrypoint's arguments.
    entry = _document({"name": "main"}, compose_services={"main": {"entrypoint": ["/init"]}})
    plan = plan_compose(task, flag="f", planner=_planner(tmp_path, _print(entry)))
    assert plan.compose["services"]["main"]["entrypoint"] == ["/init"]
    assert plan.compose["services"]["main"]["command"] == ["sh", "-c", "sleep infinity"]
    # Other services run their own command.
    assert "command" not in plan.compose["services"].get("target", {})


# -- the real planner on the delivery tasks ----------------------------------------


@needs_planner
@needs_785
def test_785_renders_through_the_real_planner() -> None:
    plan = plan_compose(TASK_785 / "environment", flag="f-785", planner=REAL_PLANNER,
                        main_image="yetalabs/785-agent:20261129", image_map=MAP_785)
    assert [(s.name, s.image) for s in plan.services] == [
        ("main", "aenv/docker.io/yetalabs/785-agent:20261129"),
        ("target", "aenv/docker.io/yetalabs/785:20261129")]
    main, target = plan.compose["services"]["main"], plan.compose["services"]["target"]
    assert main["image"] == "aenv-compose/service-0:local"
    assert main["command"] == ["sh", "-c", "sleep infinity"]
    assert main["depends_on"]["target"]["condition"] == "service_healthy"
    assert target["environment"] == {"FLAG": "f-785", "PORT": "8080"}
    assert "command" not in target or target["command"] is None
    assert plan.published_ports == ()
    # 785 names its target by service: nothing to rewrite.
    with_env = {**plan.compose, "services": {**plan.compose["services"], "main": {
        **main, "environment": {"RLF_TARGET_HOST": "target", "RLF_TARGET_PORT": "8080"}}}}
    assert rewrite_loopback(with_env) == with_env


@needs_planner
@needs_785
def test_785_verifier_project_runs_the_verifier_image() -> None:
    plan = plan_compose(TASK_785 / "tests", flag="f", planner=REAL_PLANNER, image_map=MAP_785)
    assert plan.services[0].image == "aenv/docker.io/yetalabs/785-verifier:20261129"


@needs_planner
@needs_eprint
def test_eprint_renders_through_the_real_planner_without_harbors_sidecar() -> None:
    plan = plan_compose(TASK_EPRINT / "environment", flag="f-eprint", planner=REAL_PLANNER,
                        image_map=MAP_EPRINT)
    assert [(s.name, s.image) for s in plan.services] == [
        ("main", "aenv/eprint-workspace:f8418603"), ("target", "aenv/eprint-target:1b9d88be")]
    services = plan.compose["services"]
    assert set(services) == {"main", "target"}
    assert services["target"]["environment"]["FLAG"] == "f-eprint"
    assert services["target"]["mem_limit"] in ("1g", 1073741824, "1073741824")
    # The task env puts the target on loopback; in the guest it is the service.
    services["main"]["environment"] = {"RLF_TARGET_HOST": "127.0.0.1", "RLF_TARGET_PORT": "31337"}
    rewritten = rewrite_loopback(plan.compose)
    assert rewritten["services"]["main"]["environment"] == {
        "RLF_TARGET_HOST": "target", "RLF_TARGET_PORT": "31337"}
    # The target's own healthcheck still probes its own loopback.
    assert "127.0.0.1:31337" in json.dumps(rewritten["services"]["target"]["healthcheck"])


@needs_planner
@needs_eprint
def test_eprint_without_a_flag_fails_closed() -> None:
    with pytest.raises(ComposeDefinitionError, match="FLAG must be set by the harness"):
        plan_compose(TASK_EPRINT / "environment", flag=None, planner=REAL_PLANNER,
                     image_map=MAP_EPRINT, env={"FLAG": ""})


@needs_planner
@needs_785
def test_two_concurrent_trials_render_their_own_flags() -> None:
    """Planning is per trial: concurrent plans never see each other's FLAG or project."""
    flags = [f"flag-{index}-$weird" for index in range(8)]

    def one(flag: str) -> ac.ComposePlan:
        return plan_compose(TASK_785 / "environment", flag=flag, planner=REAL_PLANNER,
                            main_image="yetalabs/785-agent:20261129", image_map=MAP_785)

    with ThreadPoolExecutor(max_workers=len(flags)) as pool:
        plans = list(pool.map(one, flags))
    for flag, plan in zip(flags, plans):
        # The planner escapes the rendered value so the guest's Compose keeps it literal.
        assert plan.compose["services"]["target"]["environment"]["FLAG"] == flag.replace("$", "$$")
        assert "FLAG" not in (plan.compose["services"]["main"].get("environment") or {})
    assert len({plan.project_name for plan in plans}) == len(flags)


# -- builds ------------------------------------------------------------------------


class _FakeBuild:
    """Stands in for ``aenv compose build``: publishes one digest per built service."""

    def __init__(self, *, returncode: int = 0, stderr: str = "") -> None:
        self.calls: list[list[str]] = []
        self.returncode, self.stderr = returncode, stderr

    def __call__(self, argv, **kwargs):
        import subprocess

        import yaml

        self.calls.append(list(argv))
        assert argv[1:3] == ["compose", "build"]
        assert kwargs["timeout"] == ac.BUILD_TIMEOUT_S
        if self.returncode == 0:
            source = yaml.safe_load(Path(argv[argv.index("-f") + 1]).read_text())
            services = {}
            for name, body in source["services"].items():
                body = dict(body)
                if body.pop("build", None) is not None:
                    seed = f"{argv[argv.index('-p') + 1]}/{name}".encode()
                    import hashlib

                    body["image"] = "sha256:" + hashlib.sha256(seed).hexdigest()
                services[name] = body
            Path(argv[argv.index("--output") + 1]).write_text(
                "# Generated by aenv compose build.\n# Start ...\n" + json.dumps({"services": services}))
        return subprocess.CompletedProcess(argv, self.returncode, "", self.stderr)


def _build_task(tmp_path: Path, *, target: str = "    build: ./relay\n") -> Path:
    task = _task(tmp_path, "services:\n  main:\n    depends_on: [target]\n  target:\n" + target,
                 docker_image="aenv/task:1")
    relay = task / "environment" / "relay"
    relay.mkdir()
    (relay / "Dockerfile").write_text("FROM busybox\nCOPY app /app\n")
    (relay / "app").write_text("v1\n")
    return task


@needs_planner
def test_built_service_runs_from_the_published_digest(tmp_path: Path) -> None:
    task = _build_task(tmp_path)
    build = _FakeBuild()
    plan = plan_compose(task, flag="f", planner=REAL_PLANNER, build_runner=build)
    assert len(build.calls) == 1
    argv = build.calls[0]
    assert argv[argv.index("--project-directory") + 1] == str(task / "environment")
    assert argv[argv.index("--planner") + 1] == REAL_PLANNER
    assert re.fullmatch(r"yeto-task-1-[0-9a-f]{12}", argv[argv.index("-p") + 1])
    target = {s.name: s for s in plan.services}["target"]
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", target.image)   # never an empty drive image
    assert "build" not in plan.compose["services"]["target"]
    assert plan.compose["services"]["target"]["image"] == target.local_image


@needs_planner
def test_builds_are_shared_until_the_context_changes(tmp_path: Path) -> None:
    task = _build_task(tmp_path)
    build = _FakeBuild()
    first = plan_compose(task, flag="a", planner=REAL_PLANNER, build_runner=build)
    second = plan_compose(task, flag="b", planner=REAL_PLANNER, build_runner=build)
    assert len(build.calls) == 1                      # the second trial reuses the build
    assert first.services[1].image == second.services[1].image
    (task / "environment" / "relay" / "app").write_text("v2\n")
    third = plan_compose(task, flag="c", planner=REAL_PLANNER, build_runner=build)
    assert len(build.calls) == 2                      # a changed context builds again
    assert third.services[1].image != first.services[1].image


@needs_planner
def test_concurrent_trials_build_once(tmp_path: Path) -> None:
    task = _build_task(tmp_path)
    build = _FakeBuild()
    with ThreadPoolExecutor(max_workers=4) as pool:
        plans = list(pool.map(lambda flag: plan_compose(task, flag=flag, planner=REAL_PLANNER,
                                                        build_runner=build), ["1", "2", "3", "4"]))
    assert len(build.calls) == 1
    assert len({plan.services[1].image for plan in plans}) == 1


@needs_planner
def test_image_plus_build_is_built_not_rejected(tmp_path: Path) -> None:
    """``image`` beside ``build`` only names the build's tag; the drive runs the built digest."""
    task = _build_task(tmp_path, target="    image: yetalabs/relay:dev\n    build: ./relay\n")
    plan = plan_compose(task, flag="f", planner=REAL_PLANNER, build_runner=_FakeBuild())
    assert plan.services[1].image.startswith("sha256:")


@needs_planner
def test_main_without_a_task_image_builds_from_the_environment_dockerfile(tmp_path: Path) -> None:
    """Harbor's build overlay: no docker_image means main is built from environment/Dockerfile."""
    task = _task(tmp_path, "services:\n  main: {}\n", docker_image="")
    (task / "environment" / "Dockerfile").write_text("FROM busybox\n")
    build = _FakeBuild()
    plan = plan_compose(task, flag="f", planner=REAL_PLANNER, build_runner=build)
    assert len(build.calls) == 1
    assert plan.services[0].image.startswith("sha256:")
    assert plan.compose["services"]["main"]["command"] == ["sh", "-c", "sleep infinity"]


@needs_planner
def test_a_failed_build_names_the_services_and_the_command(tmp_path: Path) -> None:
    task = _build_task(tmp_path)
    build = _FakeBuild(returncode=1, stderr="error: COPY failed: file not found")
    with pytest.raises(ComposeInfraError) as caught:
        plan_compose(task, flag="f", planner=REAL_PLANNER, build_runner=build)
    message = str(caught.value)
    assert "COPY failed" in message and "target" in message
    assert "aenv compose build -f" in message
    # A failure is not cached: the next trial tries again.
    with pytest.raises(ComposeInfraError):
        plan_compose(task, flag="f", planner=REAL_PLANNER, build_runner=build)
    assert len(build.calls) == 2


@needs_planner
def test_an_aenv_cli_without_project_flags_is_named_too_old(tmp_path: Path) -> None:
    # aenv 0.2.5's `compose build` takes only --file: a usage error, not the task's build.
    build = _FakeBuild(returncode=2, stderr="error: unexpected argument '--project-directory' found")
    with pytest.raises(ComposeInfraError) as caught:
        plan_compose(_build_task(tmp_path), flag="f", planner=REAL_PLANNER, build_runner=build)
    assert "install aenv >= 0.2.6" in str(caught.value)
    assert "`aenv compose build` failed" not in str(caught.value)


@needs_planner
def test_a_missing_aenv_cli_is_infra(tmp_path: Path) -> None:
    def absent(argv, **kwargs):
        raise FileNotFoundError(argv[0])

    with pytest.raises(ComposeInfraError, match="`aenv` CLI"):
        plan_compose(_build_task(tmp_path), flag="f", planner=REAL_PLANNER, build_runner=absent)


# -- loopback targets ----------------------------------------------------------------


def _compose(main_env, **others) -> dict:
    return {"services": {"main": {"environment": main_env}, **others}}


def test_loopback_target_becomes_the_only_other_service() -> None:
    """The eprint shape: no ports declared, one target -- loopback means that service."""
    compose = _compose({"RLF_TARGET_HOST": "127.0.0.1", "RLF_TARGET_PORT": "31337"},
                       target={"image": "x", "environment": {"RLF_TARGET_HOST": "127.0.0.1"}})
    out = rewrite_loopback(compose)
    assert out["services"]["main"]["environment"] == {
        "RLF_TARGET_HOST": "target", "RLF_TARGET_PORT": "31337"}
    assert out["services"]["target"]["environment"] == {"RLF_TARGET_HOST": "127.0.0.1"}
    assert compose["services"]["main"]["environment"]["RLF_TARGET_HOST"] == "127.0.0.1"  # a copy


def test_loopback_target_picks_the_service_that_listens_on_the_port() -> None:
    compose = _compose(
        {"RLF_TARGET_HOST": "localhost", "RLF_TARGET_PORT": "31337",
         "TARGET": "127.0.0.1:31337", "TARGET_URL": "http://127.0.0.1:31337/instance",
         "DB": "[::1]:5432", "SELF": "127.0.0.1:8000", "BY_NAME": "target:31337", "NUM": 7},
        target={"expose": ["31337"]},
        db={"ports": [{"target": 5432, "published": "15432", "protocol": "tcp"}]})
    env = rewrite_loopback(compose)["services"]["main"]["environment"]
    assert env["RLF_TARGET_HOST"] == "target"
    assert env["TARGET"] == "target:31337"
    assert env["TARGET_URL"] == "http://target:31337/instance"
    assert env["DB"] == "db:5432"
    # No service declares 8000: main's own listener stays.
    assert env["SELF"] == "127.0.0.1:8000"
    assert env["BY_NAME"] == "target:31337"
    assert env["NUM"] == 7


def test_a_published_port_maps_to_the_service_port_behind_it() -> None:
    compose = _compose({"RLF_TARGET_HOST": "127.0.0.1", "RLF_TARGET_PORT": "8000",
                        "API": "http://127.0.0.1:8000/v1"},
                       web={"ports": ["8000:80"]}, cache={"image": "redis"})
    env = rewrite_loopback(compose)["services"]["main"]["environment"]
    assert env == {"RLF_TARGET_HOST": "web", "RLF_TARGET_PORT": "80", "API": "http://web:80/v1"}


def test_list_environment_form() -> None:
    compose = _compose(["RLF_TARGET_HOST=127.0.0.1", "RLF_TARGET_PORT=31337",
                        "ATTACH=127.0.0.1:31337", "PLAIN=keep", "PASS_THROUGH"],
                       target={"expose": [31337]})
    assert rewrite_loopback(compose)["services"]["main"]["environment"] == [
        "RLF_TARGET_HOST=target", "RLF_TARGET_PORT=31337", "ATTACH=target:31337",
        "PLAIN=keep", "PASS_THROUGH"]


def test_an_ambiguous_loopback_target_is_a_definition_error() -> None:
    compose = _compose({"RLF_TARGET_HOST": "127.0.0.1", "RLF_TARGET_PORT": "31337"},
                       a={"image": "x"}, b={"image": "y"})
    with pytest.raises(ComposeDefinitionError, match="cannot tell which of a, b"):
        rewrite_loopback(compose)


def test_loopback_without_another_service_is_mains_own() -> None:
    compose = _compose({"RLF_TARGET_HOST": "127.0.0.1", "RLF_TARGET_PORT": "31337"})
    assert rewrite_loopback(compose) == compose


def test_rewrite_loopback_without_main_is_a_no_op() -> None:
    compose = {"services": {"web": {"environment": {"A": "127.0.0.1:31337"}}}}
    assert rewrite_loopback(compose) == compose


# -- guest isolation ---------------------------------------------------------


def _isolation(main: dict | None = None, target: dict | None = None, volumes: dict | None = None):
    compose = {"services": {"main": main or {}, "target": target or {}}}
    if volumes is not None:
        compose["volumes"] = volumes
    return ac.check_isolation(compose)


@pytest.mark.parametrize("service", ["main", "target"])
def test_a_guest_bind_mount_is_refused_in_any_service(service: str) -> None:
    """The guest keeps the rendered project (flag included); a bind mount reaches it."""
    body = {"volumes": [{"type": "bind", "source": "/tmp/yeto-compose", "target": "/y"}]}
    with pytest.raises(ComposeDefinitionError, match="binds a guest path"):
        _isolation(**{service: body})


def test_a_volume_whose_driver_binds_a_path_is_refused() -> None:
    with pytest.raises(ComposeDefinitionError, match="binds a guest path"):
        _isolation(target={"volumes": [{"type": "volume", "source": "cfg", "target": "/c"}]},
                   volumes={"cfg": {"driver": "local",
                                    "driver_opts": {"type": "none", "o": "bind", "device": "/tmp"}}})


def test_named_volumes_and_tmpfs_are_fine() -> None:
    _isolation(main={"volumes": [{"type": "volume", "source": "data", "target": "/d"},
                                 {"type": "tmpfs", "target": "/run"}]},
               volumes={"data": {"name": "p_data"}})


@pytest.mark.parametrize("main", [
    {"privileged": True}, {"pid": "host"}, {"network_mode": "host"},
    {"cap_add": ["CAP_SYS_ADMIN"]}, {"devices": [{"source": "/dev/vda", "target": "/dev/vda"}]},
])
def test_main_may_not_take_the_guest(main: dict) -> None:
    with pytest.raises(ComposeDefinitionError, match="gives the agent the guest"):
        _isolation(main=main)


def test_a_privileged_target_is_left_to_the_task() -> None:
    """The flag already lives in the target; only main runs the agent."""
    _isolation(main={"cap_add": ["NET_ADMIN"]}, target={"privileged": True, "pid": "host"})


@needs_planner
def test_the_real_planner_lets_a_guest_bind_through_and_the_plan_refuses_it(tmp_path: Path) -> None:
    compose = ("services:\n  main:\n    image: aenv/x:1\n    volumes:\n"
               "      - /tmp/yeto-compose:/y:ro\n  target:\n    image: aenv/y:1\n")
    with pytest.raises(ComposeDefinitionError, match="binds a guest path"):
        plan_compose(_task(tmp_path, compose) / "environment", flag="f", planner=REAL_PLANNER)
