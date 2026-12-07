"""Dockerfiles that build FROM an image the task ships itself (AgentENV warm-up).

Task 907's shape: the repository root ships ``environment/images.tar.gz.part-*`` with a
``manifest.md`` listing ``yetalabs/907:20261205`` (and the agent/verifier images); the
task's compose ``main`` is a ``build:`` service whose Dockerfile says ``FROM
yetalabs/907:20261205``.  No registry has that name, so ``prepare`` hands the archived
image to the build as a named build context instead of letting BuildKit pull it, and a
build that still pulls a shipped image is the task's fault (B3), not registry auth.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from yeto.rl.harness.harbor import agentenv_compose as ac
from yeto.sandbox import agentenv_images as ai
from yeto.sandbox import agentenv_publish as pub
from yeto.sandbox.agentenv_images import OciArchive, _canonical, dockerfile_bases, familiar_name
from yeto.sandbox.agentenv_types import (
    ARCHIVE,
    BUILD,
    DOCKERFILE,
    ArchiveSpec,
    BaseImage,
    ImageNeed,
    TaskDefinitionError,
    WarmupInfraError,
)

D1 = "sha256:" + "1" * 64
IMG = "sha256:" + "a" * 64
BASE = "yetalabs/907:20261205"
IMAGES_907 = (BASE, "yetalabs/907-agent:20261205", "yetalabs/907-verifier:20261205")
PULL_DENIED = (
    "x: `aenv compose build` failed (1) for services main; ... #3 [internal] load metadata for "
    "docker.io/yetalabs/907:20261205\n#3 ERROR: pull access denied, repository does not exist or may "
    "require authorization: server message: insufficient_scope: authorization failed")


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


# -- parsing ---------------------------------------------------------------------------


def test_from_lines_flags_aliases_and_stages():
    text = """\
# syntax=docker/dockerfile:1
FROM --platform=linux/amd64 yetalabs/907:20261205 AS base
RUN true
FROM base AS app
FROM node:20 as Build
FROM BUILD
FROM scratch
COPY --from=base /a /a
COPY --from=0 /b /b
COPY --chown=1:1 --from=yetalabs/907-agent:20261205 /c /c
COPY --from=build /d /d
"""
    assert dockerfile_bases(text) == [
        ("yetalabs/907:20261205", "yetalabs/907:20261205"),
        ("node:20", "node:20"),
        ("yetalabs/907-agent:20261205", "yetalabs/907-agent:20261205"),
    ]


def test_global_args_defaults_overrides_and_unresolved():
    text = """\
ARG REPO=yetalabs
ARG TAG="20261205"
ARG NOVALUE
FROM ${REPO}/907:$TAG
FROM ${NOVALUE:-python:3.12}
FROM $NOVALUE
FROM ${REPO:+x}/y
ARG LATE=ignored
FROM ${LATE}
"""
    assert dockerfile_bases(text) == [
        ("${REPO}/907:$TAG", "yetalabs/907:20261205"),
        ("${NOVALUE:-python:3.12}", "python:3.12"),
        ("$NOVALUE", None),
        ("${REPO:+x}/y", None),
        ("${LATE}", None),  # an ARG inside a stage never reaches a FROM
    ]
    # build args override declared ARGs only; an unknown value keeps the default
    assert dockerfile_bases("ARG B=a:1\nFROM $B\nFROM ${UNDECLARED:-c:3}\n",
                            {"B": "b:2", "UNDECLARED": "d:4"}) == [("$B", "b:2"), ("${UNDECLARED:-c:3}", "c:3")]
    assert dockerfile_bases("ARG B=a:1\nFROM $B\n", {"B": None}) == [("$B", "a:1")]


def test_continuations_comments_heredocs_and_escape():
    text = """\
FROM \\
  # a comment inside the continuation
  yetalabs/907:20261205
RUN <<EOF
FROM not-an-instruction:1
EOF
COPY <<-END /x
\tFROM neither:1
\tEND
FROM alpine:3
"""
    assert [r for _raw, r in dockerfile_bases(text)] == ["yetalabs/907:20261205", "alpine:3"]
    windows = "# escape=`\nFROM `\n  yetalabs/907:20261205\n"
    assert dockerfile_bases(windows) == [("yetalabs/907:20261205", "yetalabs/907:20261205")]


@pytest.mark.parametrize("ref, name", [
    ("yetalabs/907:20261205", "yetalabs/907:20261205"),
    ("docker.io/yetalabs/907:20261205", "yetalabs/907:20261205"),
    ("python", "python"),
    ("docker.io/library/python:latest", "python"),
    ("python:3.12", "python:3.12"),
    ("ghcr.io/o/i:1", "ghcr.io/o/i:1"),
    ("library/a/b:1", "library/a/b:1"),
])
def test_familiar_name_is_the_named_context_key(ref, name):
    assert familiar_name(ref) == name


# -- discovery -------------------------------------------------------------------------

COMPOSE_907 = """\
services:
  main:
    build:
      context: .
      dockerfile: Dockerfile
    depends_on:
      target:
        condition: service_healthy
  target:
    build:
      context: ..
      dockerfile: Dockerfile
    environment:
      FLAG: ${FLAG}
"""


def task_907(root: Path, *, verifier_image: bool = True) -> Path:
    """``<repo>/tasks/907`` as delivered: archive + manifest.md at ``<repo>/environment``."""
    repo = root / "repo"
    task = repo / "tasks" / "907"
    verifier = 'docker_image = "yetalabs/907-verifier:20261205"\n' if verifier_image else ""
    _write(task / "task.toml", f"""\
[environment]
docker_image = "yetalabs/907-agent:20261205"
[agent]
timeout_sec = 4500.0
[verifier]
environment_mode = "separate"
timeout_sec = 1200.0
[verifier.environment]
{verifier}workdir = "/workspace"
""")
    _write(task / "environment" / "docker-compose.yaml", COMPOSE_907)
    _write(task / "environment" / "Dockerfile", f"FROM {BASE}\nUSER root\nRUN true\n")
    _write(task / "tests" / "Dockerfile", f"FROM {BASE}\nWORKDIR /tests\n")
    _write(task / "Dockerfile", "FROM node:20.18.1-bookworm-slim\n")
    env = repo / "environment"
    _write(env / "images.tar.gz.part-00", "x")
    _write(env / "images.tar.gz.sha256", f"{'7' * 64}  images.tar.gz\n")
    lines = "".join(f"  {image}  digest sha256:{'4' * 64}  (x)\n" for image in IMAGES_907)
    _write(env / "manifest.md", f"image:tag list:\n{lines}registry: none\nparts: 1\n")
    return task


def _by_key(needs):
    return {f"{n.scope}/{n.service}": n for n in needs}


def test_907_build_service_carries_its_archived_base(tmp_path):
    task = task_907(tmp_path)
    needs, findings = ai.discover(task, repo_root=tmp_path / "repo")
    assert findings == []
    by = _by_key(needs)
    main, target, verifier = by["environment/main"], by["environment/target"], by["tests/main"]
    assert main.kind == BUILD and [b.name for b in main.bases] == [BASE]
    assert main.bases[0].archive is verifier.archive and set(main.bases[0].archive.images) == set(IMAGES_907)
    assert set(main.shipped) == {_canonical(i) for i in IMAGES_907}
    assert target.kind == BUILD and target.bases == ()  # node: a public base, pulled by the build
    assert verifier.kind == ARCHIVE and verifier.bases == ()  # a declared image wins over tests/Dockerfile


def test_907_verifier_dockerfile_carries_the_base_too(tmp_path):
    task = task_907(tmp_path, verifier_image=False)
    needs, findings = ai.discover(task, repo_root=tmp_path / "repo")
    assert findings == []
    verifier = _by_key(needs)["tests/main"]
    assert verifier.kind == DOCKERFILE and [b.name for b in verifier.bases] == [BASE]


def test_compose_args_and_inline_dockerfiles_resolve(tmp_path):
    task = task_907(tmp_path)
    _write(task / "environment" / "docker-compose.yaml", """\
services:
  main:
    build:
      context: .
      args:
        BASE: ${BASE_IMAGE:-yetalabs/907-agent:20261205}
  side:
    build:
      context: .
      dockerfile_inline: "FROM docker.io/yetalabs/907:20261205\\n"
""")
    _write(task / "environment" / "Dockerfile", "ARG BASE=python:3.12\nFROM $BASE\n")
    needs, findings = ai.discover(task, repo_root=tmp_path / "repo")
    assert findings == []
    by = _by_key(needs)
    assert [b.name for b in by["environment/main"].bases] == ["yetalabs/907-agent:20261205"]
    assert [b.name for b in by["environment/side"].bases] == ["docker.io/yetalabs/907:20261205"]


def test_unresolved_from_is_left_alone_with_a_warning(tmp_path):
    task = task_907(tmp_path)
    _write(task / "environment" / "Dockerfile", "ARG BASE\nFROM ${BASE}\n")
    needs, findings = ai.discover(task, repo_root=tmp_path / "repo")
    main = _by_key(needs)["environment/main"]
    assert main.bases == () and main.shipped  # the publisher can still name the base it missed
    (finding,) = findings
    assert (finding.item, finding.level) == ("A5", "warning")
    assert "'${BASE}'" in finding.message and BASE in finding.message and "ARG" in finding.fix


def test_a_task_shipping_nothing_is_untouched(tmp_path):
    task = tmp_path / "t"
    _write(task / "task.toml", "[agent]\ntimeout_sec = 1.0\n")
    _write(task / "environment" / "Dockerfile", "ARG B\nFROM $B\n")
    (need,), findings = ai.discover(task)
    assert findings == [] and need.kind == DOCKERFILE and need.bases == () and need.shipped == ()


def test_paper_alias_base_maps_to_its_registry_reference(tmp_path):
    task = tmp_path / "papers" / "tasks" / "p"
    _write(task / "task.toml", "[agent]\ntimeout_sec = 1.0\n")
    _write(task / "environment" / "Dockerfile", "FROM rlfactory-target:papers-1\n")
    _write(tmp_path / "papers" / "environment" / "t" / "manifest.md",
           "| name:tag | `rlfactory-target:papers-1` |\n| registry | `yetalab/p:t1` |\n"
           f"| registry digest | `sha256:{'2' * 64}` |\n")
    (need,), _ = ai.discover(task, repo_root=tmp_path / "papers")
    assert need.bases == (BaseImage("rlfactory-target:papers-1", ref=f"yetalab/p:t1@sha256:{'2' * 64}"),)


# -- publishing ------------------------------------------------------------------------


class Runner:
    def __init__(self, answer=(0, "", "")):
        self.calls, self.wrappers, self.answer = [], [], answer

    def __call__(self, argv, **kwargs):
        self.calls.append(list(argv))
        if "--buildctl" in argv:
            self.wrappers.append(Path(argv[argv.index("--buildctl") + 1]).read_text())
        code, out, err = self.answer
        return subprocess.CompletedProcess(argv, code, out, err)


def fake_name(task_id, scope, service, digest):
    return f"aenv/{task_id}-{scope}-{service}:{digest.split(':')[1][:12]}"


def make(*, aenv=None, build=None, restores=None, digest=None):
    def restore(spec, workdir):
        if restores is not None:
            restores.append(spec)
        layout = Path(workdir) / "layout.oci"
        layout.mkdir(parents=True, exist_ok=True)
        return OciArchive(layout=layout, digests={_canonical(ref): IMG for ref in spec.images})

    gateway = type("G", (), {"name": "g1", "api_url": "https://gw", "api_key_env": "K",
                             "import_parallel": 2, "build_parallel": 2})()
    return pub.Publisher(gateway, aenv=aenv or Runner(), registry_digest=digest or (lambda ref: D1),
                         exists=lambda ref: False, build_services=build or (lambda *a, **k: {}),
                         name=fake_name, restore=restore, layout_digests=lambda layout, d: {d},
                         buildctl="/opt/aenv/aenv-buildctl", planner="aenv-compose-plan", env={})


SPEC = ArchiveSpec(parts=(Path("/r/images.tar.gz.part-00"),), sha256="7" * 64, images=IMAGES_907)


def _dockerfile_need(tmp_path, bases=(BaseImage(BASE, archive=SPEC),)):
    env = _write(tmp_path / "task" / "environment" / "Dockerfile", f"FROM {BASE}\n").parent
    return env, ImageNeed("environment", "main", DOCKERFILE, context=env, bases=tuple(bases),
                          shipped=tuple(_canonical(i) for i in IMAGES_907))


def test_dockerfile_build_gets_the_archived_base_as_a_named_context(tmp_path):
    env, need = _dockerfile_need(tmp_path)
    verifier = ImageNeed("tests", "main", ARCHIVE, ref=IMAGES_907[2], archive=SPEC)
    aenv, restores = Runner(), []
    out = make(aenv=aenv, restores=restores).publish("907", tmp_path / "task", [verifier, need], tmp_path / "w")
    assert len(restores) == 1  # one unpack serves the archive import and the build's base
    plain = pub.context_digest(env, env / "Dockerfile")
    digest = pub.with_bases(plain, {BASE: IMG})
    assert digest != plain and out["environment/main"].source_digest == digest
    target = fake_name("907", "environment", "main", digest)
    build = next(c for c in aenv.calls if "-f" in c)
    assert build[:6] == ["aenv", "build", "--image", "--name", target.removeprefix("aenv/"), "-f"]
    assert build[-3:] == ["--progress", "plain", str(env)]
    layout = tmp_path / "w" / "layout.oci"
    assert aenv.wrappers[-1] == pub.buildctl_contexts_wrapper(
        "/opt/aenv/aenv-buildctl", {"yeto0": layout}, {BASE: f"oci-layout://yeto0@{IMG}"})
    assert not list((tmp_path / "w").glob("buildctl-*.sh"))
    assert (env / "Dockerfile").read_text() == f"FROM {BASE}\n"  # the staged Dockerfile stays as authored


def test_dockerfile_without_shipped_bases_builds_as_before(tmp_path):
    env, need = _dockerfile_need(tmp_path, bases=())
    aenv = Runner()
    out = make(aenv=aenv).publish("t", tmp_path / "task", [need], tmp_path / "w")
    digest = pub.context_digest(env, env / "Dockerfile")
    assert out["environment/main"].source_digest == digest
    assert aenv.calls == [["aenv", "build", "--image", "--name", fake_name("t", "environment", "main", digest)
                           .removeprefix("aenv/"), "-f", str(env / "Dockerfile"), "--progress", "plain", str(env)]]


def test_alias_base_is_a_pinned_registry_context(tmp_path):
    _env, need = _dockerfile_need(tmp_path, bases=(BaseImage("rlfactory-target:p1", ref="yetalab/p:t1"),))
    aenv = Runner()
    make(aenv=aenv).publish("t", tmp_path / "task", [need], tmp_path / "w")
    assert f"--opt context:rlfactory-target:p1=docker-image://yetalab/p:t1@{D1}\n" in aenv.wrappers[0]
    assert "--oci-layout" not in aenv.wrappers[0]


def test_base_missing_from_its_archive_is_b3(tmp_path):
    _env, need = _dockerfile_need(tmp_path, bases=(BaseImage("yetalabs/907:other", archive=SPEC),))
    aenv = Runner()
    with pytest.raises(TaskDefinitionError) as info:
        make(aenv=aenv).publish("t", tmp_path / "task", [need], tmp_path / "w")
    assert info.value.item == "B3" and "yetalabs/907:other" in str(info.value) and aenv.calls == []


def test_compose_build_gets_the_bases_of_its_services(tmp_path):
    compose = _write(tmp_path / "task" / "environment" / "docker-compose.yaml", COMPOSE_907)
    env = compose.parent
    _write(env / "Dockerfile", f"FROM {BASE}\n")
    shipped = tuple(_canonical(i) for i in IMAGES_907)
    main = ImageNeed("environment", "main", BUILD, context=env, compose_file=compose,
                     bases=(BaseImage(BASE, archive=SPEC),), shipped=shipped)
    target = ImageNeed("environment", "target", BUILD, context=env.parent, compose_file=compose,
                       bases=(), shipped=shipped)
    seen = {}

    def build(planner, planner_file, compose_path, stem, child_env, *, runner, aenv, buildctl, contexts):
        seen.update(wrapper=Path(buildctl).read_text(), contexts=contexts)
        return {"main": "sha256:" + "b" * 64, "target": "sha256:" + "c" * 64}

    out = make(build=build).publish("907", tmp_path / "task", [main, target], tmp_path / "w")
    layout = tmp_path / "w" / "layout.oci"
    assert seen["wrapper"] == pub.buildctl_contexts_wrapper(
        "/opt/aenv/aenv-buildctl", {"yeto0": layout}, {BASE: f"oci-layout://yeto0@{IMG}"})
    assert seen["contexts"] == f"{BASE}@{IMG}"
    assert out["environment/main"].source_digest == pub.with_bases(pub.context_digest(env), {BASE: IMG})
    assert out["environment/target"].source_digest == pub.context_digest(env.parent)  # its own base is public
    assert not list((tmp_path / "w").glob("buildctl-*.sh"))


def test_compose_build_without_bases_passes_no_wrapper(tmp_path):
    compose = _write(tmp_path / "task" / "environment" / "docker-compose.yaml", COMPOSE_907)
    need = ImageNeed("environment", "target", BUILD, context=compose.parent.parent, compose_file=compose)
    calls = []

    def build(planner, planner_file, compose_path, stem, child_env, *, runner, aenv):  # the old signature
        calls.append(stem)
        return {"target": D1}

    make(build=build).publish("t", tmp_path / "task", [need], tmp_path / "w")
    assert calls == ["task"]


def test_a_build_pulling_a_shipped_image_is_b3_not_registry_auth(tmp_path):
    compose = _write(tmp_path / "task" / "environment" / "docker-compose.yaml", COMPOSE_907)
    need = ImageNeed("environment", "main", BUILD, context=compose.parent, compose_file=compose,
                     shipped=tuple(_canonical(i) for i in IMAGES_907))

    def failing(*a, **k):
        raise ac.ComposeInfraError(PULL_DENIED)

    with pytest.raises(TaskDefinitionError) as info:
        make(build=failing).publish("907", tmp_path / "task", [need], tmp_path / "w")
    assert info.value.item == "B3"
    assert "pulled yetalabs/907:20261205" in str(info.value)
    assert "Fix: write `FROM yetalabs/907:20261205`" in str(info.value)
    # an image the task does not ship is still the deployer's registry credentials: retried
    other = PULL_DENIED.replace("yetalabs/907:20261205", "acme/private:1")
    with pytest.raises(WarmupInfraError, match="private registry auth"):
        make(build=lambda *a, **k: (_ for _ in ()).throw(ac.ComposeInfraError(other))).publish(
            "907", tmp_path / "task", [need], tmp_path / "w")
    # the name must match whole: 907-agent is not 907
    agent = PULL_DENIED.replace("yetalabs/907:20261205", "yetalabs/907:20261205x")
    assert pub.shipped_pull(agent, [need]) is None


def test_a_dockerfile_pulling_a_shipped_image_is_b3(tmp_path):
    _env, need = _dockerfile_need(tmp_path, bases=())
    aenv = Runner((1, "", PULL_DENIED.split("; ", 1)[1]))
    with pytest.raises(TaskDefinitionError) as info:
        make(aenv=aenv).publish("907", tmp_path / "task", [need], tmp_path / "w")
    assert info.value.item == "B3" and "ships with the task" in str(info.value)


def test_wrapper_adds_every_layout_and_context_only_to_the_build(tmp_path):
    fake = _write(tmp_path / "buildctl", '#!/bin/sh\nprintf "%s\\n" "$@"\n')
    fake.chmod(0o755)
    script = _write(tmp_path / "wrap.sh", pub.buildctl_contexts_wrapper(
        str(fake), {"yeto0": Path("/l a"), "yeto1": Path("/l2")},
        {BASE: "oci-layout://yeto0@sha256:ab", "x:1": "docker-image://r/x@sha256:cd"}))
    script.chmod(0o755)
    argv = subprocess.run([str(script), "--addr", "tcp://a", "build"], capture_output=True, text=True,
                          check=True).stdout.splitlines()
    assert argv == ["--addr", "tcp://a", "build", "--oci-layout", "yeto0=/l a", "--oci-layout", "yeto1=/l2",
                    "--opt", f"context:{BASE}=oci-layout://yeto0@sha256:ab",
                    "--opt", "context:x:1=docker-image://r/x@sha256:cd"]
    assert subprocess.run([str(script), "--version"], capture_output=True, text=True,
                          check=True).stdout.splitlines() == ["--version"]


# -- aenv compose build ------------------------------------------------------------------


def test_compose_build_passes_the_wrapper_and_fingerprints_the_contexts(tmp_path):
    seen = []

    def runner(argv, **kwargs):
        seen.append(list(argv))
        Path(argv[argv.index("--output") + 1]).write_text('{"services": {"main": {"image": "%s"}}}' % D1)
        return subprocess.CompletedProcess(argv, 0, "", "")

    compose = _write(tmp_path / "docker-compose.yaml", "services: {}\n")
    ac._run_compose_build("plan", compose, compose, "p", {}, {"main"}, runner=runner, aenv="aenv",
                          buildctl="/w/buildctl.sh")
    ac._run_compose_build("plan", compose, compose, "p", {}, {"main"}, runner=runner, aenv="aenv")
    assert seen[0][-4:] == ["--buildctl", "/w/buildctl.sh", "--progress", "plain"]
    assert "--buildctl" not in seen[1] and seen[1][-2:] == ["--progress", "plain"]
    builds = [{"name": "main", "build": {"context": str(tmp_path), "dockerfile": "Dockerfile"}}]
    assert ac._build_fingerprint("s", builds) == ac._build_fingerprint("s", builds, "")
    assert ac._build_fingerprint("s", builds) != ac._build_fingerprint("s", builds, f"{BASE}@{IMG}")
