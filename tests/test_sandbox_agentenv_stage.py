"""Rewriting a staged task copy to its published images (``yeto.sandbox.agentenv_stage``)."""

from __future__ import annotations

import shutil
import tomllib
from pathlib import Path

import pytest
import yaml

from yeto.rl.harness.harbor.agentenv_compose import PLANNER_NAME, plan_compose
from yeto.sandbox.agentenv_stage import rewrite_stage
from yeto.sandbox.agentenv_types import (
    ARCHIVE,
    BUILD,
    REGISTRY,
    Published,
    TaskDefinitionError,
)

TOML_785 = """\
# a task with a comment on top
version = "1.0"

[metadata]
difficulty = "hard"  # stays

[environment]
build_timeout_sec = 600.0
docker_image = "registry.example/acme/t785:latest"  # main image
cpus = 4

[verifier]
timeout_sec = 120.0
"""


def _pub(ref: str, kind: str = REGISTRY, digest: str = "sha256:" + "a" * 64) -> Published:
    return Published(aenv_ref=ref, source_digest=digest, kind=kind)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _compose(path: Path, services: dict) -> None:
    _write(path, yaml.safe_dump({"services": services}, sort_keys=False))


def _services(path: Path) -> dict:
    return yaml.safe_load(path.read_text())["services"]


def task_785(root: Path) -> tuple[Path, dict[str, Published]]:
    """task.toml main image + a registry sidecar + a build service (3 images)."""
    task = root / "t785"
    _write(task / "task.toml", TOML_785)
    _compose(task / "environment" / "docker-compose.yaml", {
        "main": {"environment": {"FLAG": "${FLAG:?}"}, "depends_on": ["db", "target"]},
        "db": {"image": "postgres:16"},
        "target": {"build": {"context": "./target"}, "image": "local/target"},
    })
    _write(task / "environment" / "target" / "Dockerfile", "FROM scratch\n")
    return task, {
        "environment/main": _pub("aenv/t785-main-1111111111111111", ARCHIVE),
        "environment/db": _pub("aenv/t785-db-2222222222222222"),
        "environment/target": _pub("aenv/t785-target-3333333333333333", BUILD),
    }


def task_paper(root: Path) -> tuple[Path, dict[str, Published]]:
    """main's image in the agent's Compose file + a separate verifier project (2 images)."""
    task = root / "paper"
    _write(task / "task.toml", '[environment]\ncpus = 2\n\n[verifier.environment]\ncpus = 1\n')
    _compose(task / "environment" / "docker-compose.yaml",
             {"main": {"image": "registry.example/acme/paper:1", "command": ["sleep", "infinity"]}})
    _compose(task / "tests" / "docker-compose.yaml", {"main": {"image": "registry.example/acme/paper-verifier:1"}})
    return task, {
        "environment/main": _pub("aenv/paper-main-4444444444444444"),
        "tests/main": _pub("aenv/paper-verifier-5555555555555555"),
    }


def task_arvo(root: Path) -> tuple[Path, dict[str, Published]]:
    """Only task.toml's image (1 image), no Compose file."""
    task = root / "arvo"
    _write(task / "task.toml", '[environment]\ndocker_image = "n132/arvo:1234-vul"\n')
    return task, {"environment/main": _pub("aenv/arvo-main-6666666666666666")}


FIXTURES = {"785": task_785, "paper": task_paper, "arvo": task_arvo}


def _snapshot(task: Path) -> dict[str, str]:
    return {p.relative_to(task).as_posix(): p.read_text() for p in sorted(task.rglob("*")) if p.is_file()}


def test_785_rewrite(tmp_path):
    task, published = task_785(tmp_path)
    rewrite_stage(task, published)
    text = (task / "task.toml").read_text()
    # one line changed, the rest (comments included) kept
    assert text == TOML_785.replace('"registry.example/acme/t785:latest"', '"aenv/t785-main-1111111111111111"')
    services = _services(task / "environment" / "docker-compose.yaml")
    assert "image" not in services["main"]  # main runs task.toml's image
    assert services["main"]["environment"]["FLAG"] == "${FLAG:?}"
    assert services["db"]["image"] == "aenv/t785-db-2222222222222222"
    assert services["target"] == {"image": "aenv/t785-target-3333333333333333"}


def test_paper_rewrite(tmp_path):
    task, published = task_paper(tmp_path)
    before = (task / "task.toml").read_text()
    rewrite_stage(task, published)
    assert (task / "task.toml").read_text() == before  # main is declared in Compose: wins over task.toml
    assert _services(task / "environment" / "docker-compose.yaml")["main"] == {
        "image": "aenv/paper-main-4444444444444444", "command": ["sleep", "infinity"]}
    assert _services(task / "tests" / "docker-compose.yaml")["main"]["image"] == \
        "aenv/paper-verifier-5555555555555555"


def test_arvo_rewrite(tmp_path):
    task, published = task_arvo(tmp_path)
    rewrite_stage(task, published)
    doc = tomllib.loads((task / "task.toml").read_text())
    assert doc["environment"]["docker_image"] == "aenv/arvo-main-6666666666666666"


def test_dockerfile_main_gets_a_docker_image_line(tmp_path):
    task = tmp_path / "df"
    _write(task / "task.toml", '[metadata]\nname = "df"\n\n[environment]\ncpus = 2\n\n[verifier]\nx = 1\n')
    _write(task / "environment" / "Dockerfile", "FROM scratch\n")
    rewrite_stage(task, {"environment/main": _pub("aenv/df-main-7777777777777777")})
    text = (task / "task.toml").read_text()
    assert '[environment]\ndocker_image = "aenv/df-main-7777777777777777"\ncpus = 2\n' in text
    assert tomllib.loads(text)["verifier"] == {"x": 1}


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_rewrite_is_idempotent(tmp_path, name):
    task, published = FIXTURES[name](tmp_path)
    rewrite_stage(task, published)
    once = _snapshot(task)
    rewrite_stage(task, published)
    assert _snapshot(task) == once


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_rewritten_copy_plans(tmp_path, name):
    if shutil.which(PLANNER_NAME) is None:
        pytest.skip(f"{PLANNER_NAME} not installed")
    task, published = FIXTURES[name](tmp_path)
    rewrite_stage(task, published)
    refs = {p.aenv_ref for p in published.values()}
    seen: set[str] = set()
    for scope_dir in (task, task / "tests"):
        if scope_dir == task / "tests" and not (scope_dir / "docker-compose.yaml").is_file():
            continue
        plan = plan_compose(scope_dir, flag="flag{x}", image_map={})
        if plan is None:
            continue
        seen |= {service.image for service in plan.services}
    if name == "arvo":
        assert seen == set()  # no Compose project: the provider runs task.toml's image
    else:
        assert seen == refs


def test_published_key_without_a_service_is_b4(tmp_path):
    task, published = task_785(tmp_path)
    published["environment/cache"] = _pub("aenv/t785-cache-8888888888888888")
    with pytest.raises(TaskDefinitionError) as info:
        rewrite_stage(task, published)
    assert info.value.item == "B4" and "environment/cache" in str(info.value)


def test_published_tests_key_without_a_verifier_is_b4(tmp_path):
    task, published = task_arvo(tmp_path)
    published["tests/main"] = _pub("aenv/arvo-verifier-9999999999999999")
    with pytest.raises(TaskDefinitionError, match="tests/main") as info:
        rewrite_stage(task, published)
    assert info.value.item == "B4"


@pytest.mark.parametrize("missing", ["environment/db", "environment/target", "environment/main"])
def test_unpublished_needed_image_is_b4(tmp_path, missing):
    task, published = task_785(tmp_path)
    del published[missing]
    with pytest.raises(TaskDefinitionError, match=missing) as info:
        rewrite_stage(task, published)
    assert info.value.item == "B4"


def test_already_resolvable_image_needs_no_publication(tmp_path):
    task = tmp_path / "pre"
    _write(task / "task.toml", '[environment]\ndocker_image = "aenv/pre-main"\n')
    _compose(task / "environment" / "docker-compose.yaml",
             {"main": {}, "db": {"image": "aenv/registry.example/acme/db:1"}})
    before = _snapshot(task)
    rewrite_stage(task, {})
    assert _snapshot(task) == before
