"""The task readiness standard of the AgentENV warm-up, and its static checks.

A task is dispensable on a gateway once every item below holds.  Items are
grouped in three layers with stable ids that every report names:

* ``A*`` -- the task as authored (the task author fixes these); checked here,
  statically: no gateway, credentials or docker needed, so an author can run
  ``yeto sandbox check <task dir>`` on a laptop.
* ``B*`` -- what ``prepare`` publishes (fetch, image publication, staged copy).
* ``C*`` -- what ``validate`` runs (cold start, oracle 1, nop 0, no leftovers).

The Compose rules reuse :mod:`yeto.rl.harness.harbor.agentenv_compose`, the
module that renders a project for a trial, so a task that passes here is not
refused later for a rule spelled differently: Harbor's own sidecar is dropped
and ``main`` filled the same way, isolation is :func:`check_isolation`, ports
are :func:`_published_port`, loopback targets are :func:`rewrite_loopback`.
When the planner (``aenv-compose-plan``) is given, the project is normalised
by it (profiles, ``include``, ``.env``, anchors) and its own refusals are
mapped to items; otherwise the file is read with PyYAML and short-form volumes
and ports are normalised here.
"""

from __future__ import annotations

import fnmatch
import os
import re
import tempfile
import tomllib
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from yeto.rl.harness.harbor import agentenv_compose as ac
from yeto.rl.harness.harbor.agentenv_compose import (
    COMPOSE_FILE_NAME,
    MAIN_SERVICE,
    MAX_SERVICES,
    TARGET_HOST_VAR,
    TARGET_PORT_VAR,
    ComposeDefinitionError,
    ComposeInfraError,
)

from .agentenv_types import REPO_ENVIRONMENT, Finding

ERROR, WARNING = "error", "warning"

#: Item id -> (layer, one-line requirement).  The Chinese human-readable copy is
#: the change's ``standard.md``; ids never change meaning once published.
ITEMS: dict[str, tuple[str, str]] = {
    "A1": ("A", "The task directory has task.toml, instruction.md, tests/test.sh and solution/solve.sh."),
    "A2": ("A", "task.toml parses and sets positive [agent].timeout_sec and [verifier].timeout_sec."),
    "A3": ("A", ("The main image is [environment].docker_image (preferred) or environment/Dockerfile; "
                "environment/docker-compose.yaml only adds sidecars.")),
    "A4": ("A", ("A compose project parses and has 1-24 services, the implicit 'main' included "
                "(Harbor's egress sidecar is ignored).")),
    "A5": ("A", ("Every service image has a traceable source: a registry or aenv/ reference, an image "
                "manifest in the repository's environment/, checksummed archive parts, environment/Dockerfile, "
                "or a build context inside the task.")),
    "A6": ("A", ("Image archive parts ship with a manifest: every image's name:tag, the parts, the sha256 "
                "of the whole archive and the load command.")),
    "A7": ("A", "No bind mounts, host-path or external volumes, or file-backed configs/secrets."),
    "A8": ("A", ("Service 'main' is not privileged, shares no host namespace, adds no SYS_ADMIN-class "
                "capability and maps no devices.")),
    "A9": ("A", "Published ports are fixed TCP ports, unique across services, never 49983."),
    "A10": ("A", ("FLAG reaches target services only through compose interpolation ${FLAG} / ${FLAG:?}; "
                 "'main' and [environment.env] never reference it.")),
    "A11": ("A", ("The agent addresses targets by service name or RLF_TARGET_HOST/RLF_TARGET_PORT; "
                 "a loopback target maps to exactly one service.")),
    "A12": ("A", ("Files a separate verifier reads from the agent side (e.g. /flag, run.sh) are declared "
                 "in [[artifacts]].")),
    "A13": ("A", "A separate verifier's environment under tests/ meets A3-A11 as well."),
    "A14": ("A", "Every image is linux/amd64."),
    "A15": ("A", ("A separate verifier's tests/docker-compose.yaml comes with the agent's "
                 "environment/docker-compose.yaml (a compose verifier beside a single-image agent "
                 "gets no trial FLAG).")),
    "B1": ("B", "The task is fetched at the catalog's full commit SHA, reproducibly."),
    "B2": ("B", ("Every service image is published to AgentENV under a name derived from the task id, "
                "the service and the source digest.")),
    "B3": ("B", "Archives are verified before publishing; Dockerfiles and build: services build on AgentENV."),
    "B4": ("B", ("The staged copy's task.toml and compose files name the published images and render "
                "through the planner.")),
    "B5": ("B", ("The readiness manifest records each image's source, digest and published name "
                "on the gateway.")),
    "C1": ("C", ("A cold start through the agentenv provider brings every service up healthy within "
                "the task's startup timeout.")),
    "C2": ("C", "The oracle (reference solution) scores reward 1."),
    "C3": ("C", "The nop (empty solution) scores reward 0."),
    "C4": ("C", "No microVM is left behind after the trial."),
}

REQUIRED_FILES = ("task.toml", "instruction.md", "tests/test.sh", "solution/solve.sh")
# Compose files Harbor never reads (only environment/ and tests/ are projects).
STRAY_COMPOSE_NAMES = ("docker-compose.yaml", "docker-compose.yml", "compose.yaml", "compose.yml")
AMD64 = "linux/amd64"
# A stand-in so a ``${FLAG:?}`` project renders; the value never leaves this process.
PLACEHOLDER_FLAG = "yeto-standard-check"

# Docker reference grammar: [domain[:port]/]path[:tag][@sha256:digest].
_DOMAIN = r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)*(?::[0-9]+)?/)?"
IMAGE_REF_RE = re.compile(
    rf"^{_DOMAIN}{ac._OCI_COMPONENT}(?:/{ac._OCI_COMPONENT})*(?::{ac._TAG})?(?:@sha256:[0-9a-f]{{64}})?$")
# ``$FLAG`` / ``${FLAG...}`` anywhere in a value.
_FLAG_REF_RE = re.compile(r"\$(?:FLAG\b|\{FLAG(?:[:?\-}]))")
# A value that is only FLAG passed through: ``${FLAG}``, ``${FLAG?msg}``, ``${FLAG:?msg}``, ``${FLAG:-}``.
_FLAG_PASS_RE = re.compile(r"^\$(?:FLAG|\{FLAG(?::?\?[^}]*|:?-)?\})$")
_PART_RE = re.compile(r"^(?P<base>.+)\.part-(?P<index>[0-9]+)$")
# The joined archive's sha256 as a manifest labels it ("stream sha256: <hex>"); image,
# recipe and build-context digests elsewhere in the manifest are not it.
_ARCHIVE_SHA_RE = re.compile(r"^\s*(?:stream|archive)\s+sha256:?\s*`?([0-9a-f]{64})\b", re.MULTILINE | re.IGNORECASE)
_SHA256_LINE_RE = re.compile(r"^(?P<hex>[0-9a-f]{64})\s+\*?(?P<name>\S+)\s*$")
_MANIFEST_IMAGE_RE = re.compile(rf"^{_DOMAIN}{ac._OCI_COMPONENT}(?:/{ac._OCI_COMPONENT})*:{ac._TAG}$")
_FROM_PLATFORM_RE = re.compile(r"^\s*FROM\s+--platform=(\S+)", re.IGNORECASE | re.MULTILINE)
# Absolute paths a test script names (not preceded by a path or variable character); a
# component after the first may be a glob (``/workspace/stage_*.txt``).
_SCRIPT_PATH_RE = re.compile(r"(?<![\w$.}/~-])(/[A-Za-z0-9_.@-]+(?:/[A-Za-z0-9_.@*?-]+)*)")
# Paths a verifier owns itself; a reference to them needs no artifact.
_VERIFIER_PREFIXES = ("/logs", "/tests", "/tmp", "/dev", "/proc", "/sys", "/usr", "/bin", "/sbin",
                      "/lib", "/lib64", "/etc", "/var", "/run", "/solution")
_LFS_POINTER = b"version https://git-lfs"
_UNPUBLISHED_RE = re.compile(r"^\W*registry\W+none\b", re.IGNORECASE | re.MULTILINE)
# How far above the task directory its repository root may sit (``<repo>/tasks/<id>``).
_MAX_REPO_DEPTH = 4

# Planner refusals name the field (``services.web.platform: only linux/amd64 ...``).
_PLANNER_FIELD_ITEMS = {
    "volumes": "A7", "tmpfs": "A7", "configs": "A7", "secrets": "A7", "volumes_from": "A7",
    "privileged": "A8", "cap_add": "A8", "devices": "A8", "pid": "A8", "ipc": "A8", "uts": "A8",
    "userns_mode": "A8", "cgroup": "A8", "network_mode": "A8",
    "ports": "A9", "expose": "A9", "platform": "A14", "image": "A5", "build": "A5",
}
_PLANNER_FIELD_RE = re.compile(r"\b(?:services\.[^.\s:]+\.)?(?P<field>[a-z_]+)[.:\s]")


def blocking(findings: Iterable[Finding]) -> Finding | None:
    """The first finding that disqualifies the task (``level == "error"``), if any."""
    return next((f for f in findings if f.level == ERROR), None)


def format_items_help() -> str:
    """Every item, one per line (``A1  ...``), for ``yeto sandbox check --help``."""
    return "\n".join(f"{item.ljust(4)}{text}" for item, (_layer, text) in ITEMS.items())


class _Report:
    """Collects findings; inside a separate verifier's scope every item reports as A13."""

    def __init__(self) -> None:
        self.findings: list[Finding] = []

    def add(self, item: str, message: str, fix: str = "", *, level: str = ERROR,
            scope: str = "environment") -> None:
        if scope == "tests" and item not in ("A12", "A13"):
            message, item = f"separate verifier ({item}): {message}", "A13"
        self.findings.append(Finding(item=item, level=level, message=message, fix=fix))

    def sorted(self) -> list[Finding]:
        order = {item: index for index, item in enumerate(ITEMS)}
        return sorted(self.findings, key=lambda f: order.get(f.item, len(order)))


def find_repo_root(task_dir: str | Path) -> Path | None:
    """The delivery repository holding ``task_dir``: the nearest directory at or above
    it with ``.git`` or an image manifest under ``environment/`` (``<repo>/tasks/<id>``)."""
    current = Path(task_dir).resolve()
    for _ in range(_MAX_REPO_DEPTH + 1):
        if (current / ".git").exists() or (current / "environment" / "manifest.md").is_file() \
                or any((current / "environment").glob("*/manifest.md")):
            return current
        if current.parent == current:
            break
        current = current.parent
    return None


def repo_environment(task_dir: str | Path, repo_root: str | Path | None = None) -> Path | None:
    """The repository-level ``environment/`` that may hold the task's image manifests and archives.

    An explicit ``repo_root`` gives ``<repo_root>/environment``; otherwise the
    copy the warm-up stages beside the task (``<task_dir>/.repo-environment``);
    otherwise ``environment/`` of :func:`find_repo_root`.
    """
    task_dir = Path(task_dir)
    if repo_root is not None:
        return Path(repo_root) / "environment"
    staged = task_dir / REPO_ENVIRONMENT
    if staged.is_dir():
        return staged
    root = find_repo_root(task_dir)
    return root / "environment" if root is not None else None


def check_task(task_dir: str | Path, *, planner: str | None = None,
               repo_root: str | Path | None = None) -> list[Finding]:
    """Every A-item finding for the task at ``task_dir`` (empty: the task side is clean).

    ``planner`` is the path of ``aenv-compose-plan``; when given it normalises
    each compose project (a planner that fails to run falls back to the PyYAML
    reading, since its absence is not the task's fault).  ``None`` reads the
    files with PyYAML only.  ``repo_root`` is the delivery repository whose
    ``environment/`` may hold image archives and manifests for the task
    (default: see :func:`repo_environment`).  Never raises for anything in the task.
    """
    task_dir = Path(task_dir)
    report = _Report()
    if not task_dir.is_dir():
        report.add("A1", f"{task_dir} is not a directory",
                   "point the check at the task directory (the one holding task.toml)")
        return report.sorted()

    missing = [name for name in REQUIRED_FILES if not (task_dir / name).is_file()]
    if missing:
        report.add("A1", f"missing {', '.join(missing)}",
                   "add the files; a task needs task.toml, instruction.md, tests/test.sh and solution/solve.sh")

    stray = [name for name in STRAY_COMPOSE_NAMES if (task_dir / name).is_file()]
    if stray:
        report.add("A3", f"{', '.join(stray)} at the task root is not read by Harbor",
                   f"delete it, or move the services into environment/{COMPOSE_FILE_NAME}", level=WARNING)

    document = _check_toml(task_dir, report)
    if document is None:
        return report.sorted()

    archive_dirs = _archive_dirs(task_dir, repo_environment(task_dir, repo_root))
    manifests = _manifests(archive_dirs)
    _check_scope(task_dir, document, "environment", planner, manifests, report)
    verifier = document.get("verifier") if isinstance(document.get("verifier"), dict) else {}
    separate = verifier.get("environment_mode") == "separate"
    if separate:
        _check_scope(task_dir, document, "tests", planner, manifests, report)
        if (task_dir / "tests" / COMPOSE_FILE_NAME).is_file() \
                and not (task_dir / "environment" / COMPOSE_FILE_NAME).is_file():
            # The trial treats only environment/ as a compose task
            # (yeto.rl.harness.harbor.trial.compose_shape_error): the verifier's project
            # would be planned with no FLAG, and the sampler refuses such a task at start.
            report.add("A15", f"tests/{COMPOSE_FILE_NAME} (a separate verifier's compose project) without "
                       f"environment/{COMPOSE_FILE_NAME}: the agentenv provider runs a compose verifier only "
                       "beside the task's own compose project, so its targets would get no FLAG",
                       f"move the services into environment/{COMPOSE_FILE_NAME} (the verifier may keep its "
                       f"own tests/{COMPOSE_FILE_NAME}), or make the verifier single-image: delete "
                       f"tests/{COMPOSE_FILE_NAME} and set [verifier.environment].docker_image")
    _check_archives(archive_dirs, report)
    if separate:
        _check_artifacts(task_dir, document, report)
    return report.sorted()


# -- A2 ------------------------------------------------------------------------


def _check_toml(task_dir: Path, report: _Report) -> dict[str, Any] | None:
    path = task_dir / "task.toml"
    if not path.is_file():
        return None
    try:
        document = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        report.add("A2", f"task.toml does not parse: {exc}", "fix the TOML syntax")
        return None
    for section in ("agent", "verifier"):
        table = document.get(section)
        value = table.get("timeout_sec") if isinstance(table, dict) else None
        if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
            report.add("A2", f"[{section}].timeout_sec is {value!r}, not a positive number",
                       f"set [{section}].timeout_sec to the {section}'s time budget in seconds, e.g. 1800.0")
    return document


# -- one environment: the agent's (environment/) or a separate verifier's (tests/) --


def _scope_section(document: Mapping[str, Any], scope: str) -> tuple[dict[str, Any], str]:
    """``([environment] table, its TOML name)`` of a scope."""
    if scope == "tests":
        verifier = document.get("verifier") if isinstance(document.get("verifier"), dict) else {}
        table = verifier.get("environment")
        return (table if isinstance(table, dict) else {}), "[verifier.environment]"
    table = document.get("environment")
    return (table if isinstance(table, dict) else {}), "[environment]"


def _check_scope(task_dir: Path, document: Mapping[str, Any], scope: str, planner: str | None,
                 manifests: list[_Manifest], report: _Report) -> None:
    def add(item: str, message: str, fix: str = "", **kw: Any) -> None:
        report.add(item, message, fix, scope=scope, **kw)

    section, section_name = _scope_section(document, scope)
    toml_env = section.get("env") if isinstance(section.get("env"), dict) else {}
    image = section.get("docker_image")
    image = str(image) if image else None
    directory = task_dir / scope
    compose_path = directory / COMPOSE_FILE_NAME
    dockerfile = directory / "Dockerfile"

    if scope == "environment":
        flag_keys = [key for key, value in toml_env.items()
                     if key == "FLAG" or (isinstance(value, str) and _FLAG_REF_RE.search(value))]
        if flag_keys:
            add("A10", f"[environment.env] {', '.join(flag_keys)} hands FLAG to the agent's container",
                "remove FLAG from [environment.env]; only target services (compose ${FLAG}) and the "
                "verifier ([verifier.env]) may see it")

    if image is not None:
        _check_ref(image, f"{section_name}.docker_image", manifests, add)
    elif dockerfile.is_file():
        _check_dockerfile_platform(dockerfile, f"{scope}/Dockerfile", add)

    if not compose_path.is_file():
        if (directory / "docker-compose.yml").is_file():
            add("A3", f"{scope}/docker-compose.yml is not read; the compose file must be named "
                f"{scope}/{COMPOSE_FILE_NAME}", f"rename it to {scope}/{COMPOSE_FILE_NAME}")
        if image is None and not dockerfile.is_file():
            add("A3", f"no main image: {section_name}.docker_image and {scope}/Dockerfile are both absent",
                f"set {section_name}.docker_image (preferred) or add {scope}/Dockerfile")
        return

    try:
        raw, _changed = ac._prepare_document(compose_path, image)
    except ComposeDefinitionError as exc:
        add("A4", str(exc), f"fix the YAML syntax of {scope}/{COMPOSE_FILE_NAME}")
        return
    services = raw.get("services") if isinstance(raw, dict) else None
    if not isinstance(services, dict) or not services:
        add("A4", f"{scope}/{COMPOSE_FILE_NAME} defines no services",
            f"declare the target services under 'services:' (the agent runs in '{MAIN_SERVICE}')")
        return
    bad = [name for name, body in services.items() if not isinstance(body, dict)]
    if bad:
        add("A4", f"services {', '.join(map(str, bad))} are not mappings",
            "give every service a mapping body (image, environment, ...)")
        return

    _check_sources(task_dir, compose_path, services, scope, image, manifests, add)
    _check_flag(services, scope, add)
    _check_platforms(task_dir, compose_path, raw, add)
    _check_file_sources(raw, add)

    normalised = _normalise(compose_path, raw, planner, task_dir, add)
    if normalised is None:
        return
    rendered, count = normalised
    if count == 0 or count > MAX_SERVICES:
        add("A4", f"the project selects {count} services; 1..{MAX_SERVICES} are supported",
            f"keep at most {MAX_SERVICES} services (including '{MAIN_SERVICE}'), or drop profiles that "
            "disable all of them")
    _check_isolation(rendered, add)
    _check_ports(rendered, add)
    _check_targets(rendered, toml_env, section_name, add)


def _valid_ref(image: str) -> bool:
    return bool(IMAGE_REF_RE.match(image) or ac.RESOLVABLE_IMAGE_RE.match(image))


# -- A5 -------------------------------------------------------------------------


def _check_sources(task_dir: Path, compose_path: Path, services: Mapping[str, Any], scope: str,
                   main_image: str | None, manifests: list[_Manifest], add: Any) -> None:
    """Every service runs an image it can name, or builds one from inside the task."""
    root = task_dir.resolve()
    for name, body in services.items():
        image, build = body.get("image"), body.get("build")
        if build:
            context, dockerfile, inline = _build_section(build)
            if re.match(r"^[a-z][a-z0-9+.-]*://|^git@|^github\.com/", context):
                add("A5", f"services.{name}.build.context {context!r} is remote",
                    "vendor the build context into the task directory")
                continue
            path = (compose_path.parent / context).resolve()
            if not path.is_relative_to(root):
                add("A5", f"services.{name}.build.context {context!r} is outside the task directory",
                    "move the build context inside the task directory; only the task path is staged")
            elif not path.is_dir():
                add("A5", f"services.{name}.build.context {context!r} does not exist",
                    "add the build context directory or point build.context at it")
            elif not inline and not (path / dockerfile).is_file():
                add("A5", f"services.{name}.build: {dockerfile!r} not found in {context!r}",
                    "add the Dockerfile or set build.dockerfile to its path inside the context")
            continue
        if not image:
            if name == MAIN_SERVICE:
                section = "[verifier.environment]" if scope == "tests" else "[environment]"
                add("A3", f"no main image: {section}.docker_image, {scope}/Dockerfile and "
                    f"services.{MAIN_SERVICE}.image are all absent",
                    f"set {section}.docker_image (preferred) or add {scope}/Dockerfile")
            else:
                add("A5", f"services.{name} has no image source", f"give services.{name} an image: or a build:")
            continue
        image = str(image)
        if name == MAIN_SERVICE and image == main_image:
            continue  # task.toml's own image, already checked
        if "$" in image:
            add("A5", f"services.{name}.image {image!r} is interpolated",
                "write the literal reference; the warm-up publishes and rewrites each literal image")
        else:
            _check_ref(image, f"services.{name}.image", manifests, add)


def _check_ref(image: str, label: str, manifests: list[_Manifest], add: Any) -> None:
    """A reference is a registry reference unless a repository manifest says it was never
    pushed (``registry: none``); such an image needs its archive parts beside that manifest."""
    if not _valid_ref(image):
        add("A5", f"{label} {image!r} is not a valid image reference",
            "use a reference such as registry.example.com/team/image:tag or name:tag@sha256:<digest>")
        return
    listed = [manifest for manifest in manifests if image in manifest.images]
    if listed and all(manifest.unpublished and not manifest.has_parts for manifest in listed):
        add("A5", f"{label} {image!r} is marked 'registry: none' in "
            f"{', '.join(str(m.path) for m in listed)} but no archive parts ship with it",
            "ship the image archive parts next to that manifest, or push the image and record its registry")


def _build_section(build: Any) -> tuple[str, str, bool]:
    """``(context, dockerfile, inline)`` of a ``build:`` value (string or mapping)."""
    if isinstance(build, str):
        return build, "Dockerfile", False
    if isinstance(build, dict):
        return (str(build.get("context") or "."), str(build.get("dockerfile") or "Dockerfile"),
                bool(build.get("dockerfile_inline")))
    return ".", "Dockerfile", False


# -- A10 ------------------------------------------------------------------------


def _strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _environment(body: Mapping[str, Any]) -> dict[str, Any]:
    """A service's ``environment`` as a mapping (list items ``K=V``; a bare ``K`` passes the host's value)."""
    env = body.get("environment")
    if isinstance(env, dict):
        return {str(key): value for key, value in env.items()}
    if isinstance(env, list):
        out: dict[str, Any] = {}
        for item in env:
            key, sep, value = str(item).partition("=")
            out[key] = value if sep else None
        return out
    return {}


def _check_flag(services: Mapping[str, Any], scope: str, add: Any) -> None:
    """FLAG only reaches targets as ``${FLAG}``; the agent's ``main`` never sees it.

    A separate verifier's ``main`` is trusted (it compares the flag), so there
    only the hard-coded-flag rule applies.
    """
    for name, body in services.items():
        env = _environment(body)
        if name == MAIN_SERVICE:
            if scope == "environment" and ("FLAG" in env or any(
                    _FLAG_REF_RE.search(text) for text in _strings(body))):
                add("A10", f"services.{MAIN_SERVICE} references FLAG, which hands it to the agent",
                    f"remove FLAG from services.{MAIN_SERVICE}; pass it only to the target service")
            continue
        if "FLAG" in env:
            value = env["FLAG"]
            if value is not None and not _FLAG_PASS_RE.match(str(value)):
                add("A10", f"services.{name}.environment.FLAG is {value!r}, not an interpolation of FLAG",
                    f"set services.{name}.environment.FLAG to ${{FLAG:?FLAG must be set}} so every trial "
                    "gets its own flag")


# -- A14 ------------------------------------------------------------------------


def _check_platforms(task_dir: Path, compose_path: Path, raw: Mapping[str, Any], add: Any) -> None:
    """Declared platforms only: ``platform:`` and ``FROM --platform=`` (image metadata needs a registry)."""
    root = task_dir.resolve()
    for name, body in raw["services"].items():
        platform = body.get("platform")
        if platform and str(platform).lower() != AMD64:
            add("A14", f"services.{name}.platform is {platform!r}; AgentENV runs {AMD64} only",
                f"build and publish a {AMD64} image and set services.{name}.platform to {AMD64} or drop it")
        if body.get("build"):
            context, dockerfile, inline = _build_section(body["build"])
            path = (compose_path.parent / context / dockerfile).resolve()
            if not inline and path.is_relative_to(root) and path.is_file():
                _check_dockerfile_platform(path, f"services.{name} {dockerfile}", add)


def _check_dockerfile_platform(path: Path, label: str, add: Any) -> None:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return
    for platform in _FROM_PLATFORM_RE.findall(text):
        if "$" not in platform and platform.lower() != AMD64:
            add("A14", f"{label}: FROM --platform={platform}; AgentENV runs {AMD64} only",
                f"use FROM --platform={AMD64} (or drop --platform)")


# -- A7 ---------------------------------------------------------------------------


def _check_file_sources(raw: Mapping[str, Any], add: Any) -> None:
    """External volumes and file-backed configs/secrets: host state the guest does not have."""
    for name, body in _mapping(raw.get("volumes")).items():
        if isinstance(body, dict) and body.get("external"):
            add("A7", f"volumes.{name} is external",
                f"drop external from volumes.{name}; the project's named volumes are created in the guest")
    for kind in ("configs", "secrets"):
        for name, body in _mapping(raw.get(kind)).items():
            if isinstance(body, dict) and (body.get("file") or body.get("external")):
                source = "file" if body.get("file") else "external"
                add("A7", f"{kind}.{name} has a {source} source, which is host state",
                    f"use {kind}.{name}.content or {kind}.{name}.environment, or bake the file into the image")


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _check_isolation(rendered: Mapping[str, Any], add: Any) -> None:
    """:func:`check_isolation` service by service, so every refusal is reported, under its own item."""
    volumes = _mapping(rendered.get("volumes"))
    for name, body in rendered["services"].items():
        mounts = {"volumes": volumes, "services": {name: {"volumes": body.get("volumes") or []}}}
        try:
            ac.check_isolation(mounts)
        except ComposeDefinitionError as exc:
            add("A7", str(exc), f"replace the bind mount in services.{name}.volumes with a named volume, "
                "or COPY the files into the image")
        if name != MAIN_SERVICE:
            continue
        escalation = {key: value for key, value in body.items() if key != "volumes"}
        try:
            ac.check_isolation({"services": {MAIN_SERVICE: escalation}})
        except ComposeDefinitionError as exc:
            add("A8", str(exc), f"remove these keys from services.{MAIN_SERVICE}; run what needs them "
                "in a separate service")


# -- A9 ---------------------------------------------------------------------------


def _check_ports(rendered: Mapping[str, Any], add: Any) -> None:
    owners: dict[int, str] = {}
    for name, body in rendered["services"].items():
        for item in body.get("ports") or ():
            try:
                number = ac._published_port(name, str(item) if isinstance(item, int) else item)
            except ComposeDefinitionError as exc:
                add("A9", str(exc), f"publish fixed TCP ports in services.{name}.ports as HOST:CONTAINER "
                    f"(e.g. \"8080:8080\"), never {ac.ENVD_PORT}; use expose for ports only the project uses")
                continue
            if number in owners:
                add("A9", f"services.{name}.ports: port {number} is already published by service "
                    f"{owners[number]}", f"publish a different host port in services.{name}.ports")
            owners.setdefault(number, name)


# -- A11 --------------------------------------------------------------------------


def _check_targets(rendered: Mapping[str, Any], toml_env: Mapping[str, Any], section_name: str,
                   add: Any) -> None:
    """``main``'s target address: a project service by name, or a loopback one service owns."""
    services = rendered["services"]
    main = dict(services.get(MAIN_SERVICE) or {})
    env = _environment(main)
    env.update({str(key): value for key, value in toml_env.items()})  # as the provider publishes it
    host, port = env.get(TARGET_HOST_VAR), env.get(TARGET_PORT_VAR)
    if port is not None and not str(port).strip().isdigit() and "$" not in str(port):
        add("A11", f"{TARGET_PORT_VAR}={port!r} is not a port number",
            f"set {TARGET_PORT_VAR} in {section_name}.env to the target's TCP port")
    if host is None or "$" in str(host):
        return
    host = str(host).strip()
    others = sorted(name for name in services if name != MAIN_SERVICE)
    if host in ac._LOOPBACK_HOSTS:
        project = {"services": {**services, MAIN_SERVICE: {**main, "environment": env}}}
        try:
            ac.rewrite_loopback(project)
        except ComposeDefinitionError as exc:
            add("A11", str(exc), f"declare {TARGET_PORT_VAR}'s port with expose on exactly one target "
                f"service, or set {TARGET_HOST_VAR} to that service's name")
    elif others and host not in services:
        add("A11", f"{TARGET_HOST_VAR}={host!r} names no service of the project ({', '.join(others)})",
            f"set {TARGET_HOST_VAR} to the target's service name, e.g. {others[0]}")
    elif host == MAIN_SERVICE and others:
        add("A11", f"{TARGET_HOST_VAR}={MAIN_SERVICE!r} points the agent at itself",
            f"set {TARGET_HOST_VAR} to the target's service name, e.g. {others[0]}")


# -- normalisation (planner or PyYAML) ---------------------------------------------


def _normalise(compose_path: Path, raw: dict[str, Any], planner: str | None, task_dir: Path,
               add: Any) -> tuple[dict[str, Any], int] | None:
    """``(compose with long-form mounts and ports, selected service count)``, or ``None``
    when the planner refused the project (its refusal is already reported)."""
    if planner:
        try:
            return _planned(compose_path, raw, planner, task_dir)
        except ComposeDefinitionError as exc:
            item = _planner_item(str(exc))
            add(item, str(exc), "fix the field the planner names; "
                f"reproduce with `{ac.PLANNER_NAME} -f {compose_path}`")
            return None
        except ComposeInfraError:
            pass  # the planner, not the task: read the file ourselves
    return _local(raw), len(raw["services"])


def _planned(compose_path: Path, raw: dict[str, Any], planner: str,
             task_dir: Path) -> tuple[dict[str, Any], int]:
    import yaml

    env = {**os.environ, "FLAG": PLACEHOLDER_FLAG}
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", prefix="yeto-check-", delete=False,
                                     encoding="utf-8") as handle:
        yaml.safe_dump(raw, handle, sort_keys=False)
    try:
        document, _stderr = ac._run_planner(ac._locate_planner(planner), Path(handle.name), compose_path,
                                            f"yeto-check-{ac._stem(task_dir)}", env)
    finally:
        Path(handle.name).unlink(missing_ok=True)
    compose, services = document.get("compose"), document.get("services")
    if not isinstance(compose, dict) or not isinstance(compose.get("services"), dict) \
            or not isinstance(services, list):
        raise ComposeInfraError("invalid Compose planner output")
    return compose, len(services)


def _planner_item(message: str) -> str:
    reason = message.split("Compose project:", 1)[-1]
    for match in _PLANNER_FIELD_RE.finditer(reason):
        item = _PLANNER_FIELD_ITEMS.get(match["field"])
        if item:
            return item
    return "A4"


def _local(raw: Mapping[str, Any]) -> dict[str, Any]:
    """The YAML project with short-form volumes in the planner's long form."""
    services = {}
    for name, body in raw["services"].items():
        body = dict(body)
        if body.get("volumes"):
            body["volumes"] = [_long_volume(item) for item in body["volumes"]]
        services[name] = body
    return {**raw, "services": services}


def _long_volume(item: Any) -> Any:
    """``SRC:DST[:MODE]`` -> ``{type, source, target}``: a path source is a bind, a name a volume."""
    if not isinstance(item, str):
        return item
    parts = item.split(":")
    if len(parts) == 1:
        return {"type": "volume", "target": parts[0]}
    source = parts[0]
    kind = "bind" if source.startswith(("/", ".", "~", "$")) else "volume"
    return {"type": kind, "source": source, "target": parts[1]}


# -- A6 ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Manifest:
    """An image manifest (``manifest.md``) in the task or its repository's ``environment/``."""

    path: Path
    images: tuple[str, ...]
    unpublished: bool  # ``registry: none``
    has_parts: bool


def _archive_dirs(task_dir: Path, repo_env: Path | None) -> list[Path]:
    """Where archives and manifests may sit: the task's ``environment/`` and ``tests/``,
    and the repository's ``environment/`` with its per-image subdirectories."""
    dirs = [task_dir / "environment", task_dir / "tests"]
    if repo_env is not None and repo_env.is_dir():
        dirs += [repo_env, *sorted(p for p in repo_env.iterdir() if p.is_dir())]
    out: list[Path] = []
    for directory in dirs:
        if directory.is_dir() and directory.resolve() not in {d.resolve() for d in out}:
            out.append(directory)
    return out


def _manifests(dirs: Iterable[Path]) -> list[_Manifest]:
    found = []
    for directory in dirs:
        path = directory / "manifest.md"
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        found.append(_Manifest(
            path=path, images=tuple(_manifest_images(text)),
            unpublished=bool(_UNPUBLISHED_RE.search(text)),
            has_parts=any(_PART_RE.match(p.name) for p in directory.iterdir())))
    return found


def _check_archives(dirs: Iterable[Path], report: _Report) -> None:
    for directory in dirs:
        groups: dict[str, dict[int, Path]] = {}
        for path in sorted(directory.iterdir()):
            match = _PART_RE.match(path.name)
            if match and path.is_file():
                groups.setdefault(match["base"], {})[int(match["index"])] = path
        for base, parts in sorted(groups.items()):
            _check_archive(directory, base, parts, report)


def _check_archive(directory: Path, base: str, parts: Mapping[int, Path], report: _Report) -> None:
    def add(message: str, fix: str) -> None:
        report.add("A6", f"{directory / base}: {message}", fix)

    indexes = sorted(parts)
    if indexes != list(range(len(indexes))):
        add(f"parts {', '.join(parts[i].name for i in indexes)} are not numbered 00..{len(indexes) - 1:02d} "
            "without gaps", "ship every part of the archive")
    pointers = [parts[i].name for i in indexes if _is_lfs_pointer(parts[i])]
    if pointers:
        add(f"{', '.join(pointers)} are Git LFS pointers, not the archive bytes",
            "run `git lfs pull` (the warm-up fetches LFS objects; check .gitattributes tracks the parts)")

    checksum = directory / f"{base}.sha256"
    digest = _listed_sha256(checksum, lambda name: Path(name).name == base)
    listed_in = checksum.name
    if digest is None:  # a bank-wide list beside the image directories: "<hex>  <dir>/<base>"
        digest = _listed_sha256(directory.parent / "image-archives.sha256",
                                lambda name: name == f"{directory.name}/{base}")
        listed_in = "../image-archives.sha256"
    if digest is None:
        add(f"no sha256 of the whole archive: {checksum.name} is missing or names no {base}",
            f"add {checksum.name} with `sha256sum {base} > {checksum.name}` (computed before splitting)")

    manifest = directory / "manifest.md"
    try:
        text = manifest.read_text(encoding="utf-8")
    except OSError:
        add("no manifest.md next to the parts",
            "add manifest.md listing each image's name:tag, the part count, the archive sha256 and the "
            "load command (cat parts | sha256sum -c | docker load)")
        return
    images = _manifest_images(text)
    if not images:
        add("manifest.md lists no image name:tag", "list every image inside the archive as name:tag")
    declared = re.search(r"^\s*parts:\s*([0-9]+)\s*$", text, re.MULTILINE)
    if declared and int(declared[1]) != len(indexes):
        add(f"manifest.md says parts: {declared[1]} but {len(indexes)} parts are present",
            "ship every part, or correct the part count")
    stream = _ARCHIVE_SHA_RE.search(text)
    if digest and stream and stream[1] != digest:
        add(f"manifest.md archive sha256 {stream[1][:12]}... differs from {listed_in} {digest[:12]}...",
            "regenerate the checksum and the manifest from the same archive")
    if "docker load" not in text:
        add("manifest.md has no load command",
            f"add the restore command, e.g. `cat {base}.part-* > {base} && sha256sum -c {checksum.name} "
            f"&& gzip -dc {base} | docker load`")


def _listed_sha256(path: Path, wanted: Callable[[str], bool]) -> str | None:
    """The sha256 a ``sha256sum`` file lists for the first name ``wanted`` accepts."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        match = _SHA256_LINE_RE.match(line.strip())
        if match and wanted(match["name"]):
            return match["hex"]
    return None


def _manifest_images(text: str) -> list[str]:
    images = []
    for token in text.split():
        token = token.strip("`|,;()")
        if token in ("image:tag", "name:tag") or token.startswith("sha256:"):
            continue
        if _MANIFEST_IMAGE_RE.match(token) and token not in images:
            images.append(token)
    return images


def _is_lfs_pointer(path: Path) -> bool:
    try:
        with open(path, "rb") as handle:
            return handle.read(len(_LFS_POINTER)) == _LFS_POINTER
    except OSError:
        return False


# -- A12 --------------------------------------------------------------------------


def _artifact_sources(document: Mapping[str, Any]) -> list[str]:
    sources = []
    for item in document.get("artifacts") or ():
        source = item.get("source") if isinstance(item, dict) else item
        if isinstance(source, str) and source:
            sources.append(source.rstrip("/") or "/")
    return sources


def _check_artifacts(task_dir: Path, document: Mapping[str, Any], report: _Report) -> None:
    """Paths ``tests/test.sh`` names that the separate verifier can only get from the agent.

    A separate verifier runs in its own container and receives only the files
    ``[[artifacts]]`` declares; a file the script reads that is not declared is never
    there, so the reference solution cannot score full marks. One error lists every
    such path. A heuristic all the same (a path it names may come from the verifier's
    own image): ``yeto sandbox prepare --allow-undeclared-artifacts`` takes it as a
    warning instead.
    """
    try:
        script = (task_dir / "tests" / "test.sh").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return
    declared = _artifact_sources(document)
    own = {str(table.get("workdir")).rstrip("/") for table in (
        _scope_section(document, "environment")[0], _scope_section(document, "tests")[0])
        if table.get("workdir")}
    named: list[str] = []
    for line in script.splitlines():
        if line.lstrip().startswith("#"):
            continue
        for path in _SCRIPT_PATH_RE.findall(line):
            path = path.rstrip(".")
            if path not in named:
                named.append(path)
    missing: list[str] = []
    for path in named:
        pure = PurePosixPath(path)
        if path in own or any(path == prefix or path.startswith(prefix + "/")
                              for prefix in _VERIFIER_PREFIXES):
            continue
        if any(path == source or pure.is_relative_to(source) or PurePosixPath(source).is_relative_to(path)
               or fnmatch.fnmatchcase(source, path) for source in declared):
            continue
        missing.append(path)
    if missing:
        report.add("A12", undeclared_artifacts_message(missing), undeclared_artifacts_fix(missing))


def undeclared_artifacts_message(paths: Iterable[str]) -> str:
    """A12's message; :func:`undeclared_paths` reads the paths back."""
    return (f"tests/test.sh reads {', '.join(paths)}, which no [[artifacts]] entry declares; a separate "
            "verifier ([verifier].environment_mode = \"separate\") gets only the declared artifacts from the "
            "agent's container, so the reference solution cannot score full marks")


def undeclared_artifacts_fix(paths: Iterable[str]) -> str:
    tables = " ".join(f"[[artifacts]] source = \"{p}\" destination = \"{PurePosixPath(p).name}\";"
                      for p in paths)
    return (f"declare each file the agent writes in task.toml ({tables} a glob stands for one entry per "
            "file, or declare its directory) and have tests/ read it where the verifier receives it, or grade "
            "without the agent's files")


_UNDECLARED_RE = re.compile(r"reads (?P<paths>/.+?), which no \[\[artifacts\]\] entry declares")


def undeclared_paths(message: str | None) -> list[str]:
    """The paths of an A12 message (this version's or an earlier one's), else []."""
    match = _UNDECLARED_RE.search(message or "")
    return [p.strip() for p in match["paths"].split(", ")] if match else []
