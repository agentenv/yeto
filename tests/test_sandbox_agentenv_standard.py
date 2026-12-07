"""Static checks of the AgentENV task readiness standard (A items).

Every item has at least one task that passes it and one that fails it, built
as a minimal task directory under ``tmp_path``.  Nothing here needs a gateway,
credentials or docker; the planner-backed cases run the real
``aenv-compose-plan`` and are skipped when it is not installed.
"""

from __future__ import annotations

import hashlib
import shutil
import textwrap
from pathlib import Path

import pytest

from yeto.rl.harness.harbor import agentenv_compose as ac
from yeto.sandbox import agentenv_standard as st
from yeto.sandbox.agentenv_types import Finding

TASK_785 = Path.home() / "work/cyber_rl_env/785-main/tasks/785"
TASK_EPRINT = Path.home() / "work/cyber_rl_env/papers-tasks-main/papers-eprint-2026-2156/tasks/eprint-2026-2156"
REAL_PLANNER = shutil.which(ac.PLANNER_NAME) or shutil.which(str(Path.home() / ".local/bin" / ac.PLANNER_NAME))
needs_planner = pytest.mark.skipif(REAL_PLANNER is None, reason="aenv-compose-plan not installed")

STANDARD_A_ITEMS = {f"A{i}" for i in range(1, 16)}  # the A rows of standard.md

TOML = """\
[environment]
docker_image = "python:3.12-slim"

[environment.env]
RLF_TARGET_HOST = "target"
RLF_TARGET_PORT = "8080"

[agent]
timeout_sec = 900.0

[verifier]
timeout_sec = 300.0
"""

COMPOSE = """\
services:
  main:
    depends_on:
      target:
        condition: service_healthy
  target:
    image: registry.example.com/team/target:1
    environment:
      FLAG: ${FLAG:?FLAG must be set}
    expose: ["8080"]
"""

SEPARATE = """\
[verifier]
timeout_sec = 300.0
environment_mode = "separate"

[verifier.env]
FLAG = "${FLAG}"

[verifier.environment]
docker_image = "python:3.12-slim"
"""


def make_task(root: Path, *, toml: str = TOML, compose: str | None = COMPOSE,
              files: dict[str, str] | None = None, drop: tuple[str, ...] = ()) -> Path:
    task = root / "task"
    for name, body in {"task.toml": toml, "instruction.md": "Solve it.\n",
                       "tests/test.sh": "#!/bin/sh\necho ok > /logs/verifier/reward.txt\n",
                       "solution/solve.sh": "#!/bin/sh\ntrue\n", **(files or {})}.items():
        if name in drop:
            continue
        path = task / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(body))
    if compose is not None:
        (task / "environment").mkdir(parents=True, exist_ok=True)
        (task / "environment/docker-compose.yaml").write_text(textwrap.dedent(compose))
    return task


def separate_toml(extra: str = "") -> str:
    head = TOML.split("[verifier]")[0]
    return head + SEPARATE + extra


def items(findings: list[Finding], level: str | None = None) -> set[str]:
    return {f.item for f in findings if level is None or f.level == level}


def errors(task: Path, **kw) -> set[str]:
    return items(st.check_task(task, **kw), st.ERROR)


# -- the catalogue -----------------------------------------------------------------


def test_items_match_the_standard() -> None:
    a_items = {item for item, (layer, _) in st.ITEMS.items() if layer == "A"}
    assert a_items == STANDARD_A_ITEMS
    assert {item for item, (layer, _) in st.ITEMS.items() if layer == "B"} == {f"B{i}" for i in range(1, 6)}
    assert {item for item, (layer, _) in st.ITEMS.items() if layer == "C"} == {f"C{i}" for i in range(1, 5)}
    assert all(item[0] == layer and text.isascii() for item, (layer, text) in st.ITEMS.items())


def test_items_help_lists_every_item_on_its_own_line() -> None:
    lines = st.format_items_help().splitlines()
    assert [line.split()[0] for line in lines] == list(st.ITEMS)
    assert lines[0].startswith("A1  ") and st.ITEMS["A1"][1] in lines[0]


def test_blocking_is_the_first_error() -> None:
    warning = Finding("A12", st.WARNING, "w")
    first, second = Finding("A2", st.ERROR, "a"), Finding("A9", st.ERROR, "b")
    assert st.blocking([warning]) is None
    assert st.blocking([warning, first, second]) is first


def test_clean_task_has_no_findings(tmp_path: Path) -> None:
    assert st.check_task(make_task(tmp_path)) == []


# -- A1 / A2 -------------------------------------------------------------------------


def test_a1_missing_files(tmp_path: Path) -> None:
    task = make_task(tmp_path, drop=("solution/solve.sh", "instruction.md"))
    [finding] = [f for f in st.check_task(task) if f.item == "A1"]
    assert "solution/solve.sh" in finding.message and "instruction.md" in finding.message
    assert finding.fix


def test_a1_not_a_directory(tmp_path: Path) -> None:
    assert errors(tmp_path / "nope") == {"A1"}


def test_a2_unparsable_toml(tmp_path: Path) -> None:
    assert errors(make_task(tmp_path, toml="[agent\n")) == {"A2"}


def test_a2_timeouts_must_be_positive(tmp_path: Path) -> None:
    toml = TOML.replace("timeout_sec = 300.0", "timeout_sec = 0").replace("timeout_sec = 900.0", 'timeout_sec = "x"')
    findings = [f for f in st.check_task(make_task(tmp_path, toml=toml)) if f.item == "A2"]
    assert {"[agent].timeout_sec" in f.message for f in findings} == {True, False}
    assert len(findings) == 2


# -- A3 ------------------------------------------------------------------------------


def test_a3_no_main_image(tmp_path: Path) -> None:
    toml = TOML.replace('docker_image = "python:3.12-slim"\n', "")
    assert "A3" in errors(make_task(tmp_path, toml=toml, compose=None))
    # main with only depends_on and no task image: still no main image
    assert "A3" in errors(make_task(tmp_path / "c", toml=toml))


def test_a3_dockerfile_or_docker_image(tmp_path: Path) -> None:
    toml = TOML.replace('docker_image = "python:3.12-slim"\n', "")
    task = make_task(tmp_path, toml=toml, files={"environment/Dockerfile": "FROM python:3.12\n"})
    assert "A3" not in items(st.check_task(task))
    # both present is fine
    both = make_task(tmp_path / "b", files={"environment/Dockerfile": "FROM python:3.12\n"})
    assert st.check_task(both) == []


def test_a3_stray_compose_at_the_root_warns(tmp_path: Path) -> None:
    task = make_task(tmp_path, files={"docker-compose.yml": "services: {}\n"})
    [finding] = st.check_task(task)
    assert (finding.item, finding.level) == ("A3", st.WARNING)
    assert st.blocking(st.check_task(task)) is None


def test_a3_misnamed_compose_in_environment(tmp_path: Path) -> None:
    task = make_task(tmp_path, compose=None, files={"environment/docker-compose.yml": COMPOSE})
    assert "A3" in errors(task)


# -- A4 ------------------------------------------------------------------------------


def test_a4_too_many_services(tmp_path: Path) -> None:
    extra = "".join(f"  s{i}:\n    image: nginx:1\n" for i in range(24))
    assert "A4" in errors(make_task(tmp_path, compose=COMPOSE + extra))


def test_a4_no_services_and_bad_yaml(tmp_path: Path) -> None:
    assert errors(make_task(tmp_path, compose="services: {}\n")) == {"A4"}
    assert errors(make_task(tmp_path / "y", compose="services: [\n")) == {"A4"}


def test_a4_harbor_sidecar_is_ignored(tmp_path: Path) -> None:
    compose = COMPOSE + "  harbor-docker-egress-control-sidecar:\n    extra_hosts: [\"target:127.0.0.1\"]\n"
    assert st.check_task(make_task(tmp_path, compose=compose)) == []


# -- A5 ------------------------------------------------------------------------------


def test_a5_invalid_and_interpolated_references(tmp_path: Path) -> None:
    bad = make_task(tmp_path, compose=COMPOSE.replace("registry.example.com/team/target:1", "Not An Image"))
    [finding] = st.check_task(bad)
    assert finding.item == "A5" and "services.target.image" in finding.message
    interp = make_task(tmp_path / "i", compose=COMPOSE.replace("registry.example.com/team/target:1", "${IMG}"))
    assert errors(interp) == {"A5"}


def test_a5_build_context_inside_the_task(tmp_path: Path) -> None:
    ok = COMPOSE.replace("image: registry.example.com/team/target:1", "build: ./target")
    task = make_task(tmp_path, compose=ok, files={"environment/target/Dockerfile": "FROM nginx:1\n"})
    assert st.check_task(task) == []
    outside = COMPOSE.replace("image: registry.example.com/team/target:1", "build: ../../elsewhere")
    assert errors(make_task(tmp_path / "o", compose=outside)) == {"A5"}
    missing = make_task(tmp_path / "m", compose=ok)
    assert errors(missing) == {"A5"}


def test_a5_aenv_reference_is_a_source(tmp_path: Path) -> None:
    compose = COMPOSE.replace("registry.example.com/team/target:1", "aenv/harbor-785:target")
    assert st.check_task(make_task(tmp_path, compose=compose)) == []


def _write_archive(directory: Path, images: list[str], *, parts: int = 2, registry_none: bool = True,
                   checksum: bool = True, manifest: bool = True, load: bool = True) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    blob = b"archive-bytes" * 100
    size = len(blob) // max(parts, 1) + 1
    for index in range(parts):
        (directory / f"images.tar.gz.part-{index:02d}").write_bytes(blob[index * size:(index + 1) * size])
    digest = hashlib.sha256(blob).hexdigest()
    if checksum:
        (directory / "images.tar.gz.sha256").write_text(f"{digest}  images.tar.gz\n")
    if manifest:
        lines = ["image:tag list:", *(f"  {image}  digest sha256:{'b' * 64}" for image in images)]
        if registry_none:
            lines.append("registry: none")
        lines += [f"stream sha256: {digest}", f"parts: {parts}"]
        if load:
            lines.append("load: cat images.tar.gz.part-* > images.tar.gz && sha256sum -c images.tar.gz.sha256 "
                         "&& gzip -dc images.tar.gz | docker load")
        (directory / "manifest.md").write_text("\n".join(lines) + "\n")


def test_a5_registry_none_needs_its_archive(tmp_path: Path) -> None:
    task = make_task(tmp_path)
    repo_env = task / st.REPO_ENVIRONMENT
    _write_archive(repo_env, ["registry.example.com/team/target:1"], parts=0)
    findings = st.check_task(task)
    assert items(findings, st.ERROR) >= {"A5"}
    assert any("registry: none" in f.message and "services.target.image" in f.message for f in findings)


def test_a5_archive_in_the_staged_repo_environment(tmp_path: Path) -> None:
    task = make_task(tmp_path)
    _write_archive(task / st.REPO_ENVIRONMENT, ["registry.example.com/team/target:1", "python:3.12-slim"])
    assert st.check_task(task) == []


def test_repo_root_argument_and_discovery(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    task = make_task(repo / "tasks")
    (repo / ".git").mkdir()
    _write_archive(repo / "environment", ["registry.example.com/team/target:1"], checksum=False)
    assert st.repo_environment(task) == repo / "environment"
    assert errors(task) == {"A6"}  # found by walking up to .git
    assert st.check_task(task, repo_root=tmp_path / "elsewhere") == []  # explicit root wins
    assert errors(task, repo_root=repo) == {"A6"}


# -- A6 ------------------------------------------------------------------------------


def test_a6_complete_archive(tmp_path: Path) -> None:
    task = make_task(tmp_path)
    _write_archive(task / "environment", ["registry.example.com/team/target:1"])
    assert st.check_task(task) == []


@pytest.mark.parametrize("broken, words", [
    ({"checksum": False}, "sha256 of the whole archive"),
    ({"manifest": False}, "no manifest.md"),
    ({"load": False}, "no load command"),
])
def test_a6_incomplete_archive(tmp_path: Path, broken: dict, words: str) -> None:
    task = make_task(tmp_path)
    _write_archive(task / "environment", ["registry.example.com/team/target:1"], **broken)
    findings = [f for f in st.check_task(task) if f.item == "A6"]
    assert findings and any(words in f.message for f in findings)


def test_a6_split_image_tar_checked_by_a_bank_wide_list(tmp_path: Path) -> None:
    # Papers banks: <image dir>/image.tar.part-NN, a field-table manifest.md, and one
    # environment/image-archives.sha256 naming "<image dir>/image.tar" for every image.
    task = make_task(tmp_path)
    env = task / st.REPO_ENVIRONMENT
    image = env / "target_1"
    image.mkdir(parents=True)
    blob = b"tar-bytes" * 100
    (image / "image.tar.part-00").write_bytes(blob[:500])
    (image / "image.tar.part-01").write_bytes(blob[500:])
    (image / "manifest.md").write_text(
        "| field | value |\n| --- | --- |\n| name:tag | `registry.example.com/team/target:1` |\n"
        f"| digest | `sha256:{'7' * 64}` |\n| registry | `none (private image, shipped here)` |\n"
        "\n```sh\ndocker load --input image.tar\n```\n")
    listed = f"{hashlib.sha256(blob).hexdigest()}  target_1/image.tar\n"
    (env / "image-archives.sha256").write_text(listed)
    assert st.check_task(task) == []
    with (image / "manifest.md").open("a") as manifest:  # a recipe digest is not the archive's
        manifest.write(f"Built from the recipe (label `recipe=sha256:{'8' * 64}`).\n")
    assert st.check_task(task) == []
    with (image / "manifest.md").open("a") as manifest:
        manifest.write(f"stream sha256: {'9' * 64}\n")
    assert any("differs from ../image-archives.sha256" in f.message for f in st.check_task(task))
    (image / "manifest.md").write_text((image / "manifest.md").read_text().replace(f"stream sha256: {'9' * 64}\n", ""))
    (env / "image-archives.sha256").write_text(listed.replace("target_1/", "other/"))
    assert any("sha256 of the whole archive" in f.message for f in st.check_task(task) if f.item == "A6")


def test_a6_missing_part_and_lfs_pointer(tmp_path: Path) -> None:
    task = make_task(tmp_path)
    env = task / "environment"
    _write_archive(env, ["registry.example.com/team/target:1"], parts=3)
    (env / "images.tar.gz.part-01").unlink()
    (env / "images.tar.gz.part-02").write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:x\n")
    messages = " ".join(f.message for f in st.check_task(task) if f.item == "A6")
    assert "without gaps" in messages and "Git LFS pointers" in messages and "parts: 3" in messages


# -- A7 ------------------------------------------------------------------------------


def test_a7_named_volume_passes(tmp_path: Path) -> None:
    compose = COMPOSE + "    volumes: [\"data:/data\"]\nvolumes:\n  data: {}\n"
    assert st.check_task(make_task(tmp_path, compose=compose)) == []


@pytest.mark.parametrize("extra", [
    '    volumes: ["./files:/srv"]\n',
    '    volumes: ["/etc:/host-etc"]\n',
    '    volumes: ["data:/data"]\nvolumes:\n  data: {external: true}\n',
    'configs:\n  c1: {file: ./c.txt}\n',
    'secrets:\n  s1: {file: ./s.txt}\n',
])
def test_a7_host_state_is_refused(tmp_path: Path, extra: str) -> None:
    findings = st.check_task(make_task(tmp_path, compose=COMPOSE + extra))
    assert items(findings, st.ERROR) == {"A7"}
    assert all(f.fix for f in findings)


def test_a7_bind_through_a_local_volume_driver(tmp_path: Path) -> None:
    compose = COMPOSE + ('    volumes: ["data:/data"]\nvolumes:\n  data:\n'
                         '    driver_opts: {type: none, o: bind, device: /etc}\n')
    assert errors(make_task(tmp_path, compose=compose)) == {"A7"}


# -- A8 ------------------------------------------------------------------------------


@pytest.mark.parametrize("key", ["privileged: true", "pid: host", "network_mode: host",
                                 "cap_add: [SYS_ADMIN]", 'devices: ["/dev/kvm:/dev/kvm"]'])
def test_a8_main_escalation_is_refused(tmp_path: Path, key: str) -> None:
    compose = COMPOSE.replace("  main:\n", f"  main:\n    {key}\n")
    [finding] = st.check_task(make_task(tmp_path, compose=compose))
    assert finding.item == "A8" and "services.main" in finding.message


def test_a8_a_target_may_be_privileged(tmp_path: Path) -> None:
    compose = COMPOSE + "    privileged: true\n    cap_add: [NET_ADMIN]\n"
    assert st.check_task(make_task(tmp_path, compose=compose)) == []


# -- A9 ------------------------------------------------------------------------------


def test_a9_fixed_tcp_port_passes(tmp_path: Path) -> None:
    assert st.check_task(make_task(tmp_path, compose=COMPOSE + '    ports: ["8080:8080"]\n')) == []


@pytest.mark.parametrize("ports", ['["8080"]', '["49983:80"]', '["53:53/udp"]', '["127.0.0.2:80:80"]'])
def test_a9_bad_ports(tmp_path: Path, ports: str) -> None:
    findings = st.check_task(make_task(tmp_path, compose=COMPOSE + f"    ports: {ports}\n"))
    assert items(findings) == {"A9"} and "services.target.ports" in findings[0].message


def test_a9_port_clash(tmp_path: Path) -> None:
    compose = COMPOSE + '    ports: ["80:80"]\n  other:\n    image: nginx:1\n    ports: ["80:8080"]\n'
    [finding] = st.check_task(make_task(tmp_path, compose=compose))
    assert finding.item == "A9" and "already published by service target" in finding.message


# -- A10 -----------------------------------------------------------------------------


def test_a10_flag_in_main_or_agent_env(tmp_path: Path) -> None:
    main_env = COMPOSE.replace("  main:\n", "  main:\n    environment: {SECRET: \"${FLAG}\"}\n")
    assert errors(make_task(tmp_path, compose=main_env)) == {"A10"}
    toml = TOML.replace('RLF_TARGET_PORT = "8080"', 'RLF_TARGET_PORT = "8080"\nFLAG = "${FLAG}"')
    assert errors(make_task(tmp_path / "t", toml=toml)) == {"A10"}


def test_a10_hard_coded_flag_in_a_target(tmp_path: Path) -> None:
    compose = COMPOSE.replace("${FLAG:?FLAG must be set}", "flag{static}")
    [finding] = st.check_task(make_task(tmp_path, compose=compose))
    assert finding.item == "A10" and "services.target.environment.FLAG" in finding.message


def test_a10_verifier_may_receive_flag(tmp_path: Path) -> None:
    toml = separate_toml('\n[verifier.environment.env]\nFLAG = "${FLAG:-}"\n')
    assert st.check_task(make_task(tmp_path, toml=toml)) == []


# -- A11 -----------------------------------------------------------------------------


def test_a11_loopback_target_owned_by_one_service(tmp_path: Path) -> None:
    toml = TOML.replace('RLF_TARGET_HOST = "target"', 'RLF_TARGET_HOST = "127.0.0.1"')
    assert st.check_task(make_task(tmp_path, toml=toml)) == []


def test_a11_ambiguous_loopback_target(tmp_path: Path) -> None:
    toml = TOML.replace('RLF_TARGET_HOST = "target"', 'RLF_TARGET_HOST = "127.0.0.1"').replace(
        '"8080"', '"9999"')
    compose = COMPOSE + "  db:\n    image: postgres:16\n"
    [finding] = st.check_task(make_task(tmp_path, toml=toml, compose=compose))
    assert finding.item == "A11" and "RLF_TARGET_HOST" in finding.message


def test_a11_unknown_target_name(tmp_path: Path) -> None:
    toml = TOML.replace('RLF_TARGET_HOST = "target"', 'RLF_TARGET_HOST = "web"')
    [finding] = st.check_task(make_task(tmp_path, toml=toml))
    assert finding.item == "A11" and "'web'" in finding.message and "target" in finding.fix


# -- A12 -----------------------------------------------------------------------------

READS_RUN_SH = "#!/bin/sh\n[ -s /workspace/run.sh ] && sh /workspace/run.sh\ncat /flag > /tmp/x\n"


def test_a12_undeclared_artifact_of_a_separate_verifier_is_an_error(tmp_path: Path) -> None:
    task = make_task(tmp_path, toml='artifacts = ["/flag"]\n' + separate_toml(),
                     files={"tests/test.sh": READS_RUN_SH})
    findings = st.check_task(task)
    assert [(f.item, f.level) for f in findings] == [("A12", st.ERROR)]
    assert st.blocking(findings) is findings[0]
    assert "/workspace/run.sh" in findings[0].message and 'environment_mode = "separate"' in findings[0].message
    assert '[[artifacts]] source = "/workspace/run.sh" destination = "run.sh"' in findings[0].fix
    assert st.undeclared_paths(findings[0].message) == ["/workspace/run.sh"]


def test_a12_lists_every_undeclared_path_once_globs_included(tmp_path: Path) -> None:
    script = ("#!/bin/sh\n[ -s /workspace/run.sh ] && sh /workspace/run.sh\n"
              "for f in /workspace/stage_*.txt; do cat \"$f\"; done\ncat /workspace/run.sh /flag\n")
    task = make_task(tmp_path, toml='artifacts = ["/flag"]\n' + separate_toml(), files={"tests/test.sh": script})
    [finding] = st.check_task(task)
    assert finding.item == "A12" and finding.level == st.ERROR
    assert st.undeclared_paths(finding.message) == ["/workspace/run.sh", "/workspace/stage_*.txt"]


def test_a12_a_declared_file_matching_the_glob_counts(tmp_path: Path) -> None:
    script = "#!/bin/sh\nfor f in /workspace/stage_*.txt; do cat \"$f\"; done\n"
    task = make_task(tmp_path, toml='artifacts = ["/flag", "/workspace/stage_1.txt"]\n' + separate_toml(),
                     files={"tests/test.sh": script})
    assert st.check_task(task) == []


def test_a12_same_container_verifier_reads_the_agent_files_freely(tmp_path: Path) -> None:
    """Without a separate verifier the files are there: no A12 at all."""
    task = make_task(tmp_path, files={"tests/test.sh": READS_RUN_SH})
    assert "A12" not in items(st.check_task(task))


def test_undeclared_paths_reads_the_earlier_message_too() -> None:
    old = ("[A12] tests/test.sh reads /workspace/run.sh, which no [[artifacts]] entry declares; a separate "
           "verifier cannot see the agent's files")
    assert st.undeclared_paths(old) == ["/workspace/run.sh"]
    assert st.undeclared_paths("[C2] oracle_reward=0.25") == []


@pytest.mark.parametrize("declared", [
    'artifacts = ["/flag", "/workspace/run.sh"]\n',
    "",  # [[artifacts]] tables, appended below
])
def test_a12_declared_artifacts_in_either_spelling(tmp_path: Path, declared: str) -> None:
    tables = "" if declared else ('\n[[artifacts]]\nsource = "/flag"\n'
                                  '\n[[artifacts]]\nsource = "/workspace/run.sh"\ndestination = "run.sh"\n')
    task = make_task(tmp_path, toml=declared + separate_toml(tables), files={"tests/test.sh": READS_RUN_SH})
    assert st.check_task(task) == []


def test_a12_only_for_a_separate_verifier(tmp_path: Path) -> None:
    assert st.check_task(make_task(tmp_path, files={"tests/test.sh": READS_RUN_SH})) == []


# -- A13 -----------------------------------------------------------------------------


def test_a13_verifier_project_meets_the_same_rules(tmp_path: Path) -> None:
    verifier = COMPOSE.replace("  main:\n", "  main:\n    privileged: true\n")
    task = make_task(tmp_path, toml=separate_toml(), files={"tests/docker-compose.yaml": verifier})
    [finding] = st.check_task(task)
    assert finding.item == "A13" and "separate verifier (A8)" in finding.message


def test_a13_verifier_needs_a_main_image(tmp_path: Path) -> None:
    toml = separate_toml().replace('[verifier.environment]\ndocker_image = "python:3.12-slim"\n', "")
    [finding] = st.check_task(make_task(tmp_path, toml=toml))
    assert finding.item == "A13" and "(A3)" in finding.message


def test_a13_clean_verifier_project(tmp_path: Path) -> None:
    task = make_task(tmp_path, toml=separate_toml(), files={"tests/docker-compose.yaml": COMPOSE})
    assert st.check_task(task) == []


# -- A14 -----------------------------------------------------------------------------


def test_a14_platform(tmp_path: Path) -> None:
    assert st.check_task(make_task(tmp_path, compose=COMPOSE + "    platform: linux/amd64\n")) == []
    [finding] = st.check_task(make_task(tmp_path / "a", compose=COMPOSE + "    platform: linux/arm64\n"))
    assert finding.item == "A14" and "services.target.platform" in finding.message


def test_a14_dockerfile_from_platform(tmp_path: Path) -> None:
    toml = TOML.replace('docker_image = "python:3.12-slim"\n', "")
    arm = make_task(tmp_path, toml=toml, compose=None,
                    files={"environment/Dockerfile": "FROM --platform=linux/arm64 python:3.12\n"})
    assert errors(arm) == {"A14"}


# -- A15 -----------------------------------------------------------------------------


def test_a15_compose_verifier_beside_a_single_image_agent_fails(tmp_path: Path) -> None:
    task = make_task(tmp_path, toml=separate_toml(), compose=None,
                     files={"tests/docker-compose.yaml": COMPOSE})
    [finding] = st.check_task(task)
    assert finding.item == "A15" and finding.level == st.ERROR
    assert "tests/docker-compose.yaml" in finding.message and "no FLAG" in finding.message
    assert "environment/docker-compose.yaml" in finding.fix and "[verifier.environment].docker_image" in finding.fix
    assert finding.message.isascii() and finding.fix.isascii()


def test_a15_passes_beside_an_agent_project_or_with_a_single_image_verifier(tmp_path: Path) -> None:
    both = make_task(tmp_path / "both", toml=separate_toml(), files={"tests/docker-compose.yaml": COMPOSE})
    assert "A15" not in items(st.check_task(both))
    single = make_task(tmp_path / "single", toml=separate_toml(), compose=None)
    assert "A15" not in items(st.check_task(single))
    # not a separate verifier: tests/ is not a project Harbor reads, so A15 does not apply
    shared = make_task(tmp_path / "shared", compose=None, files={"tests/docker-compose.yaml": COMPOSE})
    assert "A15" not in items(st.check_task(shared))


# -- planner -------------------------------------------------------------------------


def test_missing_planner_falls_back_to_yaml(tmp_path: Path) -> None:
    task = make_task(tmp_path, compose=COMPOSE + '    volumes: ["./x:/x"]\n')
    assert errors(task, planner=str(tmp_path / "no-such-planner")) == {"A7"}


@needs_planner
def test_planner_clean_task(tmp_path: Path) -> None:
    assert st.check_task(make_task(tmp_path), planner=REAL_PLANNER) == []


@needs_planner
@pytest.mark.parametrize("extra, item", [
    ('    volumes: ["./x:/x"]\n', "A7"),
    ('    volumes: ["/etc:/x"]\n', "A7"),
    ('    ports: ["9000"]\n', "A9"),
    ("    platform: linux/arm64\n", "A14"),
])
def test_planner_refusals_map_to_items(tmp_path: Path, extra: str, item: str) -> None:
    assert errors(make_task(tmp_path, compose=COMPOSE + extra), planner=REAL_PLANNER) == {item}


# -- delivered tasks -------------------------------------------------------------------


@pytest.mark.skipif(not (TASK_785 / "task.toml").is_file(), reason="delivery task 785 not present")
@pytest.mark.parametrize("planner", [None, REAL_PLANNER])
def test_task_785_fails_only_a12(planner: str | None) -> None:
    findings = st.check_task(TASK_785, planner=planner)
    assert st.blocking(findings).item == "A12"
    assert {(f.item, f.level) for f in findings} == {("A3", st.WARNING), ("A12", st.ERROR)}
    assert any("/workspace/run.sh" in f.message for f in findings)


@pytest.mark.skipif(not (TASK_EPRINT / "task.toml").is_file(), reason="paper task eprint-2026-2156 not present")
@pytest.mark.parametrize("planner", [None, REAL_PLANNER])
def test_paper_task_passes(planner: str | None) -> None:
    findings = st.check_task(TASK_EPRINT, planner=planner)
    assert st.blocking(findings) is None
    assert all(f.level == st.WARNING for f in findings)
