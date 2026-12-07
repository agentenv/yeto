"""Validate a task's Compose project and rewrite it for an AgentENV guest.

The guest runs the project on its own inner Docker daemon, one writable image
drive per service.  Before any microVM exists the project has to be rendered
exactly as the guest will load it, with every image resolved to a reference
the control plane can attach, and with the rules the sandbox cannot honour
already reported.

Rendering is delegated to the upstream planner (``aenv-compose-plan``, the Go
service in ``services/compose``) instead of parsing the YAML here.  The planner
is the single authority on the sandbox support matrix: it loads the project
the way Docker Compose does -- profiles, ``include``, ``.env``, overrides,
``x-`` anchors, interpolation semantics -- and it owns the list of rejected
features (external volumes, bind mounts of host paths, ``network_mode:
container:``, replicas, ...).  A Python re-parser would drift from that list
on the first upstream change, so this module only shells out to it, maps its
exit status to the right error class, and applies the checks the planner
leaves to the caller (image resolvability, ``main`` presence, service count).

Before the planner runs, the file gets the pieces Harbor itself adds to a task
project (main's image, Harbor's own sidecar removed); services that declare
``build`` are built once with ``aenv compose build`` and run from the digests
it publishes.  After it, main gets Harbor's keepalive command.

Nothing here imports Harbor: the module is pure CPU (plus the ``aenv`` CLI for
builds) and runs under the plain ``python`` that drives the harness.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import tomllib
import uuid
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAIN_SERVICE = "main"
GUEST_IMAGE_RE = re.compile(r"^aenv/aenv-compose:[0-9a-f]{16}$")

# What the gateway's image resolver accepts (``src/types/image_tag.rs``): a
# published name (lowercase alphanumerics joined by single ``.``/``_``/``-``),
# or a pulled image's copy ``aenv/<host>/<path>`` whose host has a dot and
# whose segments follow the OCI path grammar -- the form ``aenv pull --image``
# and auto-publication produce -- each with an optional tag; or a bare digest.
_NAME = r"[a-z0-9]+(?:[._-][a-z0-9]+)*"
_OCI_COMPONENT = r"[a-z0-9]+(?:(?:\.|_|__|-+)[a-z0-9]+)*"
_TAG = r"[A-Za-z0-9_][A-Za-z0-9._-]{0,127}"
RESOLVABLE_IMAGE_RE = re.compile(
    rf"^(?:aenv/(?:{_NAME}|(?=[^/]*\.){_OCI_COMPONENT}(?:/{_OCI_COMPONENT})+)(?::{_TAG})?"
    r"|sha256:[0-9a-f]{64})$")

ENVD_PORT = 49983
MAX_SERVICES = 24
MIN_COMPOSE_CPUS = 4
MIN_COMPOSE_MEMORY_MB = 8192
CPUS_PER_SERVICE = 1
MEMORY_MB_PER_SERVICE = 2048
PLAN_TIMEOUT_S = 30.0
EXIT_INVALID = 65
COMPOSE_FILE_NAME = "docker-compose.yaml"
GUEST_COMPOSE_PATH = "/tmp/yeto-compose/compose.json"
GUEST_PROJECT_DIR = "/tmp/yeto-compose"

# The planner ships beside ``aenv``; a caller may name another one.
PLANNER_NAME = "aenv-compose-plan"
AENV_NAME = "aenv"
# ``aenv compose build``'s own default deadline plus its 10 provisioning minutes.
BUILD_TIMEOUT_S = 3600.0 + 600.0

# Services Harbor's docker provider merges into a project and that delivery
# exporters copy into the task file.  They only work with Harbor's own overlay
# (the egress sidecar has neither image nor build there) and AgentENV does the
# same job with its egress fields, so they are dropped before planning.
HARBOR_SERVICES = frozenset({"harbor-docker-egress-control-sidecar"})

# Harbor's docker-compose-prebuilt.yaml / -build.yaml: main idles so the agent
# and verifier can exec into it.  Harbor merges that file *before* the task's,
# so a task-declared command replaces it and an entrypoint alone keeps it.
KEEPALIVE_COMMAND = ("sh", "-c", "sleep infinity")

# ``{docker_ref: aenv_ref}`` as JSON, or a path to such a JSON file; the
# ``aenv_images`` environment kwarg is merged over it.
IMAGE_MAP_ENV = "YETO_AGENTENV_IMAGES"
# ``{"*": "pulled"}``: an unmapped tag reference runs from the copy
# ``aenv pull --image`` publishes (``aenv/docker.io/library/python:3.12``).
IMAGE_MAP_DEFAULT_KEY = "*"
PULLED_CONVENTION = "pulled"

MAX_WARNING_LINES = 15
MAX_WARNING_CHARS = 2000

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
# logrus text output, e.g. ``time=... level=warning msg="..."``.
_LOG_PREFIX_RE = re.compile(r"^\s*(?:(?:time=\S+\s+)?(?:level=[a-z]+\s+)?(?:msg=)?|warning:\s*)")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})
# ``[scheme://]<loopback>:<port>[/path]`` -- a whole value that addresses a port.
_LOOPBACK_ADDRESS_RE = re.compile(
    r"^(?P<scheme>[A-Za-z][A-Za-z0-9+.-]*://)?(?P<host>127\.0\.0\.1|localhost|\[::1\]|::1)"
    r":(?P<port>[0-9]{1,5})(?P<rest>/.*)?$")

# The host/port pairs the delivery format uses for an externalised target.
TARGET_HOST_VAR = "RLF_TARGET_HOST"
TARGET_PORT_VAR = "RLF_TARGET_PORT"

Runner = Callable[..., Any]


class ComposeDefinitionError(ValueError):
    """A task-level failure (bad project, unresolvable image, port clash): retrying will not help."""


class ComposeInfraError(RuntimeError):
    """A guest-side failure (planner missing/crashed, dockerd down): worth a retry."""


@dataclass(frozen=True)
class ComposeService:
    name: str
    image: str            # the resolved reference the drive is created from
    drive_id: str         # f"compose_{i}"
    mount_path: str       # f"/mnt/compose_{i}"
    local_image: str      # f"aenv-compose/service-{i}:local"


@dataclass(frozen=True)
class ComposePlan:
    project_name: str
    compose: dict[str, Any]      # rendered; every image already replaced by local_image
    services: tuple[ComposeService, ...]
    published_ports: tuple[int, ...]
    warnings: tuple[str, ...]


def sanitize_stderr(text: str) -> str:
    """Strip noise the planner's log formatter adds; keep the tail that explains the failure.

    The planner shares logrus output with everything else in the process, so a
    rejection arrives as ANSI-coloured ``time=... level=error msg=...`` lines.
    Only the last :data:`MAX_WARNING_LINES` lines and
    :data:`MAX_WARNING_CHARS` characters survive; the head is either progress
    spam or already repeated in the exit status.
    """
    text = _ANSI_RE.sub("", text or "")
    lines: list[str] = []
    for raw in text.splitlines():
        line = _LOG_PREFIX_RE.sub("", raw).strip()
        if len(line) >= 2 and line[0] == '"' and line[-1] == '"':
            line = line[1:-1]
        if line:
            lines.append(line)
    return "\n".join(lines[-MAX_WARNING_LINES:])[-MAX_WARNING_CHARS:]


def _stem(task_dir: Path) -> str:
    stem = re.sub(r"[^a-z0-9_-]+", "-", task_dir.name.lower()).strip("-_")
    return stem or "task"


def _project_name(task_dir: Path) -> str:
    """``yeto-<normalised dir name>-<8 hex>``: unique per trial, valid for Compose."""
    return f"yeto-{_stem(task_dir)}-{uuid.uuid4().hex[:8]}"


def _locate_compose(task_dir: Path) -> tuple[Path, Path, bool] | None:
    """``(compose_path, toml_dir, verifier)`` for a task root or an environment directory.

    Callers pass either the task root (``<task>/environment/docker-compose.yaml``,
    the contract shape) or the directory Harbor actually hands the environment
    (``environment/`` for the agent, ``tests/`` for a separate verifier).  The
    verifier's project is its own file, not a second read of the agent's.
    """
    nested = task_dir / "environment" / COMPOSE_FILE_NAME
    if nested.is_file():
        return nested, task_dir, False
    direct = task_dir / COMPOSE_FILE_NAME
    if direct.is_file():
        return direct, task_dir.parent, task_dir.name == "tests"
    return None


def _declared_main_image(task_dir: Path, *, verifier: bool = False) -> str | None:
    """Main's image from ``task.toml``: the task's ``docker_image``.

    A separate verifier's main is ``[verifier.environment]``, not the agent's
    ``[environment]`` image.  ``image_digest`` is never used: it is the Docker
    manifest digest, while a bare ``sha256:`` on AgentENV names an OverlayBD
    image descriptor -- the same spelling in two namespaces, so it could only
    ever fail to resolve (or, worse, resolve to something else).
    """
    try:
        with open(task_dir / "task.toml", "rb") as handle:
            document = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError):
        return None
    if verifier:
        environment = (document.get("verifier") or {}).get("environment")
    else:
        environment = document.get("environment")
    if not isinstance(environment, dict):
        return None
    return str(environment["docker_image"]) if environment.get("docker_image") else None


# -- image references ----------------------------------------------------------


def load_image_map(explicit: Mapping[str, str] | None = None) -> dict[str, str]:
    """``{docker_ref: aenv_ref}`` from :data:`IMAGE_MAP_ENV`, with ``explicit`` on top.

    The variable holds JSON or the path of a JSON file, so a fleet can share one
    map without touching any task.  A malformed map is a definition error: a
    silently ignored map would surface much later as "image not found".
    """
    merged: dict[str, str] = {}
    raw = os.environ.get(IMAGE_MAP_ENV, "").strip()
    if raw:
        try:
            text = raw if raw.startswith("{") else Path(raw).read_text(encoding="utf-8")
            loaded = json.loads(text)
        except (OSError, ValueError) as exc:
            raise ComposeDefinitionError(f"{IMAGE_MAP_ENV}: cannot read the image map: {exc}") from None
        if not isinstance(loaded, dict):
            raise ComposeDefinitionError(f"{IMAGE_MAP_ENV} must be a JSON object")
        merged.update({str(key): str(value) for key, value in loaded.items()})
    if explicit:
        merged.update({str(key): str(value) for key, value in explicit.items()})
    for key, value in merged.items():
        if key == IMAGE_MAP_DEFAULT_KEY:
            if value != PULLED_CONVENTION:
                raise ComposeDefinitionError(
                    f"image map: {IMAGE_MAP_DEFAULT_KEY!r} only accepts {PULLED_CONVENTION!r}")
        elif not RESOLVABLE_IMAGE_RE.match(value):
            raise ComposeDefinitionError(
                f"image map: {key!r} maps to {value!r}, which is not an aenv/... or sha256:... reference")
    return merged


def pulled_reference(image: str) -> str | None:
    """The ``aenv/<host>/<path>:<tag>`` copy ``aenv pull --image <image>`` publishes.

    Docker Hub short names are normalised the way Docker does
    (``python:3`` -> ``docker.io/library/python:3``).  Only a tag reference from
    a host without a port can be published that way, so a digest-pinned or
    ported reference has no conventional copy (``None``).
    """
    if "@" in image:
        return None
    first, sep, rest = image.partition("/")
    if sep and ("." in first or ":" in first or first == "localhost"):
        host, path = first, rest
    else:
        host, path = "docker.io", image if sep else f"library/{image}"
    if ":" in host or host == "localhost":
        return None
    name, _, tag = path.partition(":")
    reference = f"aenv/{host.lower()}/{name}:{tag or 'latest'}"
    return reference if RESOLVABLE_IMAGE_RE.match(reference) else None


def resolve_image(service: str, image: str, image_map: Mapping[str, str]) -> str:
    """The AgentENV reference ``service``'s ``image`` runs from, or a definition error."""
    if RESOLVABLE_IMAGE_RE.match(image):
        return image
    mapped = image_map.get(image)
    if mapped:
        return mapped
    if image_map.get(IMAGE_MAP_DEFAULT_KEY) == PULLED_CONVENTION:
        pulled = pulled_reference(image)
        if pulled:
            return pulled
    raise ComposeDefinitionError(
        f"services.{service}.image {image!r} is not a resolvable reference: publish it "
        f"(`aenv pull --image {image}` or `aenv build --image`) and map it with the environment "
        f"kwarg aenv_images={{{image!r}: 'aenv/...'}} or {IMAGE_MAP_ENV}, or set "
        f"aenv_images={{'{IMAGE_MAP_DEFAULT_KEY}': '{PULLED_CONVENTION}'}} to use the "
        f"`aenv pull --image` copies")


# -- the file the planner loads ------------------------------------------------


def _prepare_document(compose_path: Path, main_image: str | None) -> tuple[dict[str, Any], bool]:
    """``(document, changed)``: the task file as Harbor's own overlays would leave it.

    * Harbor-only services (:data:`HARBOR_SERVICES`) go, with every reference to
      them; the planner rejects the image-less sidecar outright.
    * ``main`` gets the task image when it declares none.  Delivery files leave
      it out on purpose (Harbor's prebuilt overlay supplies it) and the planner
      rejects an image-less service.  Without a task image, Harbor builds main
      from the environment's Dockerfile, so that becomes main's ``build``.
    """
    import yaml

    try:
        document = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ComposeDefinitionError(f"{compose_path}: cannot read the Compose file: {exc}") from None
    if not isinstance(document, dict):
        return {}, False
    services = document.get("services")
    if not isinstance(services, dict):
        return document, False
    changed = _strip_harbor_services(services)
    main = services.get(MAIN_SERVICE)
    if main is None and services:
        # Harbor's prebuilt overlay defines main for every project.
        main = services[MAIN_SERVICE] = {}
        changed = True
    if isinstance(main, dict) and not main.get("image") and not main.get("build"):
        if main_image:
            main["image"] = main_image
            changed = True
        elif (compose_path.parent / "Dockerfile").is_file():
            main["build"] = {"context": "."}
            changed = True
    return document, changed


def _strip_harbor_services(services: dict[str, Any]) -> bool:
    removed = HARBOR_SERVICES & set(services)
    if not removed:
        return False
    for name in removed:
        del services[name]
    for body in services.values():
        if not isinstance(body, dict):
            continue
        depends = body.get("depends_on")
        if isinstance(depends, dict):
            for name in removed:
                depends.pop(name, None)
        elif isinstance(depends, list):
            body["depends_on"] = [item for item in depends if item not in removed]
        if not body.get("depends_on") and "depends_on" in body:
            del body["depends_on"]
        mode = body.get("network_mode")
        if isinstance(mode, str) and mode.partition(":")[2] in removed:
            del body["network_mode"]  # back on the project network, like any other service
        for key in ("links", "volumes_from"):
            items = body.get(key)
            if isinstance(items, list):
                kept = [item for item in items
                        if not (isinstance(item, str) and item.split(":")[0] in removed)]
                if kept:
                    body[key] = kept
                else:
                    del body[key]
    return True


def _write_document(document: dict[str, Any]) -> Path:
    """The prepared project as a temporary file; the task's own file is never modified."""
    import yaml

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", prefix="yeto-compose-",
                                     delete=False, encoding="utf-8") as handle:
        yaml.safe_dump(document, handle, sort_keys=False)
    return Path(handle.name)


def _locate_planner(planner: str | None) -> str:
    name = planner or PLANNER_NAME
    found = shutil.which(name)
    if found is None:
        raise ComposeInfraError(
            f"Compose planner {name!r} not found: rerun the aenv installer to install "
            f"{PLANNER_NAME}, or name one with planner=")
    return found


PLANNER_PROBE_TIMEOUT_S = 10.0


def _release_tuple(text: str) -> tuple[int, ...] | None:
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", text or "")
    return None if match is None else tuple(int(x) for x in match.groups())


def planner_version_problem(planner: str, *, runner: Callable[..., Any] = subprocess.run) -> str | None:
    """Why the planner at ``planner`` is older than the AgentENV release the compose
    provider runs (:data:`yeto.rl.harness.harbor.pins.AENV_RELEASE`, 0.2.6), or None.

    The planner has no ``--version``: 0.2.6 introduced its flag interface (``-f``,
    ``-p``, ``-project-directory``) while 0.2.5's reads a JSON request on stdin, and
    with it every compose trial fails as infrastructure. ``planner -h`` names the flags
    (0.2.6 on) or fails decoding the request (0.2.5); when it says neither, the
    ``aenv`` CLI installed beside it decides (``aenv --version``). Unconfirmed is a problem."""
    from .pins import AENV_RELEASE  # noqa: PLC0415

    need = _release_tuple(AENV_RELEASE) or (0, 2, 6)
    shown = ".".join(str(x) for x in need)
    try:
        done = runner([planner, "-h"], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                      timeout=PLANNER_PROBE_TIMEOUT_S, check=False)
        text = f"{done.stdout or ''}\n{done.stderr or ''}"
    except (OSError, subprocess.SubprocessError) as exc:
        return f"{planner} -h did not run ({type(exc).__name__}: {exc}); install {PLANNER_NAME} >= {shown}"
    if "project-directory" in text:
        return None
    if "decode planner request" in text:
        return (f"{planner} is AgentENV 0.2.5 or older (it reads a JSON request on stdin): every compose "
                f"trial would fail as infrastructure; install {PLANNER_NAME} >= {shown}")
    aenv = str(Path(planner).with_name("aenv"))
    try:
        done = runner([aenv, "--version"], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                      timeout=PLANNER_PROBE_TIMEOUT_S, check=False)
        have = _release_tuple(f"{done.stdout or ''} {done.stderr or ''}")
    except (OSError, subprocess.SubprocessError):
        have = None
    if have is not None and have >= need:
        return None
    return (f"cannot confirm that {planner} is AgentENV >= {shown} (its -h names no -project-directory flag"
            + (f"; {aenv} --version says {'.'.join(map(str, have))}" if have else "") + f"); install "
            f"{PLANNER_NAME} >= {shown}")


def _run_planner(planner: str, planner_file: Path, compose_path: Path, project_name: str,
                 child_env: Mapping[str, str], *, build: bool = False) -> tuple[dict[str, Any], str]:
    """``(plan document, stderr)``; exit 65 is the task's fault, anything else the planner's."""
    command = [planner, "-f", str(planner_file), "--project-directory", str(compose_path.parent),
               "-p", project_name]
    if build:
        command.append("--build")
    try:
        completed = subprocess.run(
            command, env=dict(child_env), stdin=subprocess.DEVNULL, capture_output=True,
            text=True, encoding="utf-8", errors="replace", timeout=PLAN_TIMEOUT_S, check=False)
    except subprocess.TimeoutExpired:
        raise ComposeInfraError(
            f"Compose planning timed out after {PLAN_TIMEOUT_S:g}s: {compose_path}") from None
    except OSError as exc:
        raise ComposeInfraError(f"cannot run Compose planner: {exc}") from None

    if completed.returncode == EXIT_INVALID:
        reason = sanitize_stderr(completed.stderr)
        raise ComposeDefinitionError(
            f"{compose_path} is not a runnable sandbox Compose project: {reason}" if reason
            else f"{compose_path} is not a runnable sandbox Compose project")
    if completed.returncode != 0:
        reason = sanitize_stderr(completed.stderr)
        if "decode planner request" in reason:
            # AgentENV <= 0.2.5 shipped a planner that reads a JSON request on stdin.
            reason += f"; {planner} predates the flag interface (-f/-p), install aenv-compose-plan >= 0.2.6"
        raise ComposeInfraError(f"Compose planner failed ({completed.returncode}): {reason}")
    try:
        document = json.loads(completed.stdout or "")
    except ValueError as exc:
        raise ComposeInfraError(f"invalid Compose planner output: {exc}") from None
    if not isinstance(document, dict):
        raise ComposeInfraError("invalid Compose planner output: not an object")
    return document, completed.stderr or ""


# -- service builds --------------------------------------------------------------

# Built images per build fingerprint, for the life of the process: every trial
# of a task (and its separate verifier) shares one build.  Each fingerprint has
# its own lock so two tasks build concurrently while two trials of one task wait
# for the first instead of building twice.
_BUILT: dict[str, dict[str, str]] = {}
_BUILD_LOCKS: dict[str, threading.Lock] = {}
_BUILD_LOCKS_GUARD = threading.Lock()


def _hash_tree(digest: Any, root: Path) -> None:
    """Every file under ``root`` by relative path and content (symlinks by target)."""
    if not root.is_dir():
        digest.update(b"missing\0" + str(root).encode())
        return
    for directory, dirs, files in os.walk(root):
        dirs.sort()
        for name in sorted(files):
            path = Path(directory) / name
            relative = path.relative_to(root).as_posix().encode()
            digest.update(relative + b"\0")
            if path.is_symlink():
                digest.update(b"link\0" + os.readlink(path).encode() + b"\0")
                continue
            try:
                digest.update(path.read_bytes())
            except OSError:
                digest.update(b"unreadable")
            digest.update(b"\0")


def _build_fingerprint(stem: str, builds: list[dict[str, Any]], contexts: str = "") -> str:
    """What decides the built images: each service's build section and its context's files
    (and the named build contexts handed to the builds, when there are any)."""
    digest = hashlib.sha256(stem.encode() + b"\0")
    if contexts:
        digest.update(b"contexts\0" + contexts.encode() + b"\0")
    for entry in sorted(builds, key=lambda item: item["name"]):
        build = entry["build"]
        section = {key: build.get(key) for key in
                   ("dockerfile", "dockerfileInline", "args", "target", "noCache")}
        digest.update(json.dumps({"name": entry["name"], "image": entry.get("image"), **section},
                                 sort_keys=True).encode())
        context = Path(str(build.get("context") or "."))
        _hash_tree(digest, context)
        dockerfile = build.get("dockerfile")
        if dockerfile and not build.get("dockerfileInline"):
            path = context / str(dockerfile)
            if not path.resolve().is_relative_to(context.resolve()):
                _hash_tree(digest, path.parent)  # a Dockerfile outside its context
    return digest.hexdigest()


def _built_images(output: str, wanted: set[str]) -> dict[str, str]:
    """``{service: image}`` from the Compose file ``aenv compose build`` wrote.

    The file is a ``#`` header followed by JSON; every built service (and every
    service running a built image) names the published digest there.
    """
    body = "\n".join(line for line in output.splitlines() if not line.startswith("#"))
    try:
        document = json.loads(body)
    except ValueError as exc:
        raise ComposeInfraError(f"unreadable `aenv compose build` output: {exc}") from None
    services = document.get("services") if isinstance(document, dict) else None
    images: dict[str, str] = {}
    for name in sorted(wanted):
        service = services.get(name) if isinstance(services, dict) else None
        image = service.get("image") if isinstance(service, dict) else None
        if not isinstance(image, str) or not RESOLVABLE_IMAGE_RE.match(image):
            raise ComposeInfraError(
                f"`aenv compose build` did not publish an image for service {name}: {image!r}")
        images[name] = image
    return images


def build_services(planner: str, planner_file: Path, compose_path: Path, stem: str,
                   child_env: Mapping[str, str], *, runner: Runner | None = None,
                   aenv: str | None = None, buildctl: str | None = None,
                   contexts: str = "") -> dict[str, str]:
    """Build every service that declares ``build``; ``{service: published digest}``.

    The planner's ``--build`` mode says which services build and from what; the
    build itself is ``aenv compose build`` (the server's builder, the image
    names Docker Compose would use under ``aenv/<project>-<service>``), whose
    output file names each image by digest.  The project name carries the build
    fingerprint, so the published names of two different builds never collide.
    ``buildctl`` replaces the BuildKit client ``aenv`` runs (a wrapper that adds named
    build contexts); ``contexts`` describes what it adds, for the fingerprint.
    """
    plan, _stderr = _run_planner(planner, planner_file, compose_path, f"yeto-{stem}-build",
                                 child_env, build=True)
    entries = [entry for entry in plan.get("services") or () if isinstance(entry, dict)]
    builds = [entry for entry in entries if isinstance(entry.get("build"), dict)]
    if not builds:
        return {}
    builders = {entry["name"] for entry in builds}
    wanted = builders | {entry["name"] for entry in entries if entry.get("builtBy") in builders}
    fingerprint = _build_fingerprint(stem, builds, contexts)
    with _BUILD_LOCKS_GUARD:
        lock = _BUILD_LOCKS.setdefault(fingerprint, threading.Lock())
    with lock:
        cached = _BUILT.get(fingerprint)
        if cached is not None and wanted <= set(cached):
            return {name: cached[name] for name in wanted}
        images = _run_compose_build(planner, planner_file, compose_path,
                                    f"yeto-{stem[:40]}-{fingerprint[:12]}", child_env, wanted,
                                    runner=runner, aenv=aenv, buildctl=buildctl)
        _BUILT[fingerprint] = images
        return dict(images)


def write_aenv_credentials(config_home: str | Path, api_url: str, api_key: str) -> Path:
    """Write the file ``aenv`` reads its gateway URL and key from (``aenv auth``'s
    ``$XDG_CONFIG_HOME/aenv/credentials``, TOML ``url`` / ``api_key``; aenv 0.2.6
    ``crates/aenv/src/auth.rs``) under ``config_home``, mode 0600; returns its path."""
    credentials = Path(config_home) / "aenv" / "credentials"
    credentials.parent.mkdir(parents=True, exist_ok=True)
    credentials.touch(mode=0o600)
    credentials.write_text(f"url = {json.dumps(str(api_url))}\napi_key = {json.dumps(str(api_key))}\n",
                           encoding="utf-8")
    return credentials


@contextlib.contextmanager
def aenv_login_env(env: Mapping[str, str]) -> Iterator[dict[str, str]]:
    """``env`` for an ``aenv`` command, pointed at the gateway the AgentENV client uses.

    ``aenv`` takes its gateway only from the credentials ``aenv auth`` stored (no
    environment variable); a fresh control machine or a sampler container has none,
    while the trial's client has the gateway in ``AGENTENV_API_URL`` (or
    ``E2B_API_URL``) and the key in ``AGENTENV_API_KEY`` (``E2B_API_KEY``,
    ``AGENTENV_API_KEY_FILE``). With both, the command runs with a private
    ``XDG_CONFIG_HOME`` holding them (as ``yeto sandbox prepare`` runs ``aenv build``),
    removed afterwards; without them the stored login is used, as before."""
    out = dict(env)
    url = (out.get("AGENTENV_API_URL") or out.get("E2B_API_URL") or "").strip()
    key = None
    if url:
        from .agentenv_client import AgentenvError, load_token  # noqa: PLC0415

        try:
            key = load_token(out)
        except AgentenvError:
            key = None
    if not key:
        yield out
        return
    with tempfile.TemporaryDirectory(prefix="yeto-aenv-") as home:
        write_aenv_credentials(home, url, key)
        out["XDG_CONFIG_HOME"] = home
        yield out


def _run_compose_build(planner: str, planner_file: Path, compose_path: Path, project: str,
                       child_env: Mapping[str, str], wanted: set[str], *,
                       runner: Runner | None, aenv: str | None, buildctl: str | None = None) -> dict[str, str]:
    run = subprocess.run if runner is None else runner
    binary = aenv or shutil.which(AENV_NAME) or AENV_NAME
    with tempfile.TemporaryDirectory(prefix="yeto-compose-build-") as scratch:
        output = Path(scratch) / "compose.aenv.yaml"
        argv = [binary, "compose", "build", "-f", str(planner_file),
                "--project-directory", str(compose_path.parent), "-p", project,
                "--planner", planner, "--output", str(output)]
        if buildctl:
            argv += ["--buildctl", buildctl]
        argv += ["--progress", "plain"]
        try:
            result = run(argv, env=dict(child_env), stdin=subprocess.DEVNULL, capture_output=True,
                         text=True, timeout=BUILD_TIMEOUT_S)
        except FileNotFoundError:
            raise ComposeInfraError(
                f"{compose_path}: building its services needs the `aenv` CLI on PATH "
                f"(or prebuild them with `aenv compose build` and point the images at the digests)"
            ) from None
        except subprocess.TimeoutExpired:
            raise ComposeInfraError(
                f"{compose_path}: `aenv compose build` timed out after {BUILD_TIMEOUT_S:.0f} s") from None
        if result.returncode != 0:
            tail = sanitize_stderr((result.stderr or "") + "\n" + (result.stdout or ""))
            if "unexpected argument" in tail:  # usage error: the CLI, not the task
                raise ComposeInfraError(
                    f"{binary} predates `compose build --project-directory/-p`, install aenv >= 0.2.6: {tail}")
            raise ComposeInfraError(
                f"{compose_path}: `aenv compose build` failed ({result.returncode}) for services "
                f"{', '.join(sorted(wanted))}; reproduce with `aenv compose build -f {compose_path}`: "
                f"{tail}")
        try:
            text = output.read_text(encoding="utf-8")
        except OSError as exc:
            raise ComposeInfraError(f"`aenv compose build` wrote no Compose file: {exc}") from None
    return _built_images(text, wanted)


def _use_built_images(document: dict[str, Any], images: Mapping[str, str]) -> None:
    """Run each built service from its digest; nothing is built again in the guest."""
    services = document["services"]
    for name, image in images.items():
        body = services.get(name)
        if isinstance(body, dict):
            body["image"] = image
            body.pop("build", None)
            body.pop("pull_policy", None)


# -- planning --------------------------------------------------------------------


def plan_compose(task_dir: str | Path, *, flag: str | None, env: Mapping[str, str] | None = None,
                 planner: str | None = None, main_image: str | None = None,
                 image_map: Mapping[str, str] | None = None,
                 build_runner: Runner | None = None) -> ComposePlan | None:
    """Render and validate ``<task_dir>/environment/docker-compose.yaml``.

    ``task_dir`` may also be the environment directory itself (the path Harbor
    stores on the environment): the compose file then sits directly in it, and
    ``task.toml`` is its parent.  A ``tests/`` directory is the separate
    verifier's project.  ``main_image`` is that environment's own
    ``docker_image`` and wins over ``task.toml`` when the caller has one; a
    main image the compose file declares wins over both, as in Harbor.

    ``image_map`` (merged over :data:`IMAGE_MAP_ENV`) translates Docker
    references to AgentENV ones, so a task keeps its Docker spelling.

    Returns ``None`` when the task has no Compose file.  Raises
    :class:`ComposeDefinitionError` for a project the sandbox cannot run and
    :class:`ComposeInfraError` when the planner or a build fails.  The returned
    ``compose`` is a deep copy: the planner's object stays untouched and every
    service image is replaced by its ``local_image``.
    """
    task_dir = Path(task_dir)
    located = _locate_compose(task_dir)
    if located is None:
        return None
    compose_path, toml_dir, verifier = located
    images_by_ref = load_image_map(image_map)
    fallback = main_image or _declared_main_image(toml_dir, verifier=verifier)

    # Named after the task root, not the ``environment``/``tests`` folder every task has.
    project_name = _project_name(toml_dir)
    child_env = dict(os.environ)
    if flag is not None:
        child_env["FLAG"] = flag          # absent: a ${FLAG:?} project fails closed
    if env:
        child_env.update({str(key): str(value) for key, value in env.items()})
    planner_path = _locate_planner(planner)

    document, changed = _prepare_document(compose_path, fallback)
    planner_file = _write_document(document) if changed else compose_path
    try:
        services_doc = document.get("services") if isinstance(document, dict) else None
        if isinstance(services_doc, dict) and any(
                isinstance(body, dict) and body.get("build") for body in services_doc.values()):
            # the build talks to the trial's gateway with its key, whatever ``aenv auth`` stored
            with aenv_login_env(child_env) as build_env:
                built = build_services(planner_path, planner_file, compose_path, _stem(toml_dir),
                                       build_env, runner=build_runner)
            if built:
                _use_built_images(document, built)
                if planner_file != compose_path:
                    planner_file.unlink(missing_ok=True)
                planner_file = _write_document(document)
        document_out, stderr = _run_planner(planner_path, planner_file, compose_path,
                                            project_name, child_env)
    finally:
        if planner_file != compose_path:
            planner_file.unlink(missing_ok=True)

    compose = document_out.get("compose")
    services = document_out.get("services")
    if not isinstance(compose, dict) or not isinstance(compose.get("services"), dict):
        raise ComposeInfraError("invalid Compose planner output: compose.services is missing")
    if not isinstance(services, list):
        raise ComposeInfraError("invalid Compose planner output: services is missing")

    service_names = {service.get("name") for service in services if isinstance(service, dict)}
    if len(services) == 0 or len(services) > MAX_SERVICES:
        raise ComposeDefinitionError(f"compose must select 1..{MAX_SERVICES} services")
    if MAIN_SERVICE not in service_names:
        raise ComposeDefinitionError(f"compose must define a {MAIN_SERVICE!r} service")

    rendered = copy.deepcopy(compose)
    published: dict[int, str] = {}
    for entry in services:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            raise ComposeInfraError(f"invalid Compose planner service entry: {entry!r}")
        name = entry["name"]
        body = rendered["services"].get(name)
        if not isinstance(body, dict):
            raise ComposeInfraError(f"planner lists service {name} but the rendered project has none")
        for item in body.get("ports") or ():
            number = _published_port(name, item)
            other = published.get(number)
            if other is not None:
                raise ComposeDefinitionError(
                    f"services.{name}.ports: port {number} is already published by service {other}")
            published[number] = name

    check_isolation(rendered)

    resolved: dict[str, str] = {}
    for entry in services:
        name = entry["name"]
        image = entry.get("image") or ""
        if not image and name == MAIN_SERVICE:
            image = fallback or ""
        built_by = entry.get("builtBy") or ""
        if entry.get("build"):
            # Builds in the task file were run above and replaced by digests.  One
            # left came from a file this module does not rewrite (include,
            # extends, an override); a drive cannot run a build, so say how to fix it.
            raise ComposeDefinitionError(
                f"services.{name} declares build outside {compose_path.name} (include/extends): "
                f"prebuild it with `aenv compose build` and run the image it publishes")
        if not image:
            raise ComposeDefinitionError(f"services.{name}: needs an image or a build")
        if built_by and built_by not in service_names:
            raise ComposeDefinitionError(
                f"services.{name}.builtBy names unknown service {built_by!r}")
        resolved[name] = resolve_image(name, image, images_by_ref)

    planned: list[ComposeService] = []
    for index, entry in enumerate(services):
        local_image = f"aenv-compose/service-{index}:local"
        service = ComposeService(
            name=entry["name"], image=resolved[entry["name"]],
            drive_id=f"compose_{index}", mount_path=f"/mnt/compose_{index}",
            local_image=local_image)
        rendered["services"][entry["name"]]["image"] = local_image
        planned.append(service)

    main = rendered["services"][MAIN_SERVICE]
    if main.get("command") is None:
        main["command"] = list(KEEPALIVE_COMMAND)

    warnings = tuple(sanitize_stderr(stderr).splitlines())
    return ComposePlan(
        project_name=project_name, compose=rendered, services=tuple(planned),
        published_ports=tuple(sorted(published)), warnings=warnings)


# Escalations that hand ``main`` (where the agent runs) the guest itself: from
# there it can read the rendered project, which carries the trial's flag.
_MAIN_HOST_MODES = ("pid", "ipc", "uts", "userns_mode", "cgroup", "network_mode")
_MAIN_GUEST_CAPS = frozenset({"ALL", "SYS_ADMIN", "SYS_MODULE", "SYS_RAWIO", "SYS_PTRACE", "DAC_READ_SEARCH"})


def check_isolation(compose: dict[str, Any]) -> None:
    """Reject what lets a service see the guest that holds the rendered project.

    The planner accepts bind mounts of guest paths (it only refuses local ones),
    and the guest keeps the rendered project, flag included, under
    :data:`GUEST_PROJECT_DIR` for the per-service operations.  So any bind mount,
    a local volume whose driver binds a guest path, and a privileged or
    host-namespace ``main`` would let the agent read the flag without solving.
    """
    bound = {name for name, body in (compose.get("volumes") or {}).items()
             if isinstance(body, dict) and _binds_a_path(body)}
    for name, body in compose["services"].items():
        for mount in body.get("volumes") or ():
            kind = mount.get("type") if isinstance(mount, dict) else None
            source = mount.get("source") if isinstance(mount, dict) else None
            if kind == "bind" or (kind == "volume" and source in bound):
                raise ComposeDefinitionError(
                    f"services.{name}.volumes: {source!r} binds a guest path, which can reach the "
                    "trial's rendered project and its flag; use a named volume or bake the files "
                    "into the image")
        if name != MAIN_SERVICE:
            continue
        refused = []
        if body.get("privileged"):
            refused.append("privileged")
        refused += [f"{key}: host" for key in _MAIN_HOST_MODES if body.get(key) == "host"]
        caps = {str(c).upper().removeprefix("CAP_") for c in body.get("cap_add") or ()}
        refused += [f"cap_add {c}" for c in sorted(caps & _MAIN_GUEST_CAPS)]
        if body.get("devices"):
            refused.append("devices")
        if refused:
            raise ComposeDefinitionError(
                f"services.{MAIN_SERVICE}: {', '.join(refused)} gives the agent the guest, which "
                "holds the trial's flag; move what needs it into another service")


def _binds_a_path(volume: dict[str, Any]) -> bool:
    options = volume.get("driver_opts") or {}
    text = " ".join(f"{k}={v}" for k, v in options.items()).lower()
    return "bind" in text or "device=" in text


def _published_port(service: str, item: Any) -> int:
    """Host-side port of one ``ports`` item, rejecting what the sandbox cannot publish.

    Both planner output shapes are accepted: the short string (``[host_ip:]port[:container][/proto]``)
    and the long mapping.  A short form without a host port is Compose's dynamic
    publishing, which the planner renders with an empty ``published``.
    """
    if isinstance(item, dict):
        published, protocol = item.get("published"), item.get("protocol") or "tcp"
        host_ip = item.get("host_ip") or ""
    elif isinstance(item, str):
        spec, _, protocol = item.strip().partition("/")
        parts = spec.split(":")
        protocol = protocol or "tcp"
        if len(parts) == 1:
            host_ip, published = "", ""
        elif len(parts) == 2:
            host_ip, published = "", parts[0]
        else:
            host_ip, published = parts[0], parts[-2]
    else:
        raise ComposeDefinitionError(f"services.{service}.ports: unsupported item {item!r}")

    text = "" if published is None else str(published).strip()
    if not text.isdigit() or int(text) == 0:
        raise ComposeDefinitionError(f"services.{service}.ports requires fixed published ports")
    number = int(text)
    if protocol != "tcp":
        raise ComposeDefinitionError(f"services.{service}.ports: only TCP publishing is supported")
    if number == ENVD_PORT:
        raise ComposeDefinitionError(f"services.{service}.ports: port {number} is reserved for envd")
    if host_ip and host_ip not in ("0.0.0.0", "::"):
        raise ComposeDefinitionError(
            f"services.{service}.ports: host_ip must be empty, 0.0.0.0 or :: to be reachable "
            f"through the sandbox proxy")
    return number


# -- loopback targets --------------------------------------------------------------


def _listeners(services: Mapping[str, Any]) -> tuple[dict[str, set[str]], dict[str, set[tuple[str, str]]]]:
    """``(container port -> services, published port -> {(service, container port)})``.

    Container ports come from ``ports`` targets and ``expose``; ``main`` is not
    a target of its own loopback.
    """
    container: dict[str, set[str]] = {}
    published: dict[str, set[tuple[str, str]]] = {}
    for name, body in services.items():
        if name == MAIN_SERVICE or not isinstance(body, dict):
            continue
        for item in body.get("ports") or ():
            if isinstance(item, dict):
                target = str(item.get("target") or "").strip()
                host = str(item.get("published") or "").strip()
            elif isinstance(item, str | int):
                parts = str(item).partition("/")[0].split(":")
                target, host = parts[-1], (parts[-2] if len(parts) >= 2 else "")
            else:
                continue
            if target.isdigit():
                container.setdefault(target, set()).add(name)
                if host.isdigit():
                    published.setdefault(host, set()).add((name, target))
        for item in body.get("expose") or ():
            port = str(item).partition("/")[0].strip()
            if port.isdigit():
                container.setdefault(port, set()).add(name)
    return container, published


def rewrite_loopback(compose: dict[str, Any], *, host_var: str = TARGET_HOST_VAR,
                     port_var: str = TARGET_PORT_VAR) -> dict[str, Any]:
    """Point ``main``'s loopback target at the service that listens there.

    Under Harbor's docker provider every service shares the egress sidecar's
    network namespace, so a delivery task may address its target as
    ``127.0.0.1:<port>``.  In the guest each service is its own container on
    the project network, where the target is reachable by service name -- and
    only by it: the sandbox proxy is not reachable from a no-network phase.

    Only ``main``'s environment changes, and only values that name a target:

    * ``host_var`` with a loopback value becomes the service listening on
      ``port_var``'s port (its ``ports`` target or ``expose``), or the project's
      only other service when no service declares the port;
    * any other whole value ``[scheme://]<loopback>:<port>[/path]`` whose port a
      service declares gets that service's name.

    A loopback port no service declares is main's own listener and stays.
    ``target:<port>`` already names a service and stays.  Returns a deep copy.
    """
    out = copy.deepcopy(compose)
    services = out.get("services")
    main = services.get(MAIN_SERVICE) if isinstance(services, dict) else None
    if not isinstance(main, dict) or not main.get("environment"):
        return out
    environment = main["environment"]
    if isinstance(environment, dict):
        pairs = [(str(key), value) for key, value in environment.items()]
    elif isinstance(environment, list):
        pairs = [tuple(item.partition("=")[::2]) if isinstance(item, str) and "=" in item
                 else (None, item) for item in environment]
    else:
        return out
    container, published = _listeners(services)
    others = [name for name in services if name != MAIN_SERVICE]

    def owner(port: str) -> tuple[str, str] | None:
        names = container.get(port, set())
        if len(names) == 1:
            return next(iter(names)), port
        hits = published.get(port, set())
        if not names and len(hits) == 1:
            return next(iter(hits))  # a published port: the service's own port behind it
        return None

    values = {key: value for key, value in pairs if key is not None}
    updates: dict[str, str] = {}
    host = values.get(host_var)
    if isinstance(host, str) and host.strip() in _LOOPBACK_HOSTS:
        port = str(values.get(port_var) or "").strip()
        hit = owner(port) if port.isdigit() else None
        if hit is None and len(others) == 1:
            hit = others[0], port
        if hit is None and others:
            raise ComposeDefinitionError(
                f"services.{MAIN_SERVICE}.environment.{host_var}={host!r}: cannot tell which of "
                f"{', '.join(sorted(others))} listens on {port_var}={port or '(unset)'}; declare "
                f"the port with `expose` or `ports` on the target service, or name it in {host_var}")
        if hit is not None:
            updates[host_var] = hit[0]
            if port.isdigit() and hit[1] != port:
                updates[port_var] = hit[1]
    for key, value in pairs:
        if key is None or key in (host_var, port_var) or not isinstance(value, str):
            continue
        match = _LOOPBACK_ADDRESS_RE.match(value.strip())
        hit = owner(match["port"]) if match else None
        if hit is not None:
            updates[key] = f"{match['scheme'] or ''}{hit[0]}:{hit[1]}{match['rest'] or ''}"
    if not updates:
        return out
    if isinstance(environment, dict):
        environment.update(updates)
    else:
        main["environment"] = [f"{key}={updates[key]}" if key in updates else item
                               for (key, _value), item in zip(pairs, environment)]
    return out
