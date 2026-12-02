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

Nothing here imports Harbor: the module is pure CPU and runs under the plain
``python`` that drives the harness.
"""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import subprocess
import tempfile
import tomllib
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAIN_SERVICE = "main"
GUEST_IMAGE_RE = re.compile(r"^aenv/aenv-compose:[0-9a-f]{16}$")
RESOLVABLE_IMAGE_RE = re.compile(
    r"^(aenv/[A-Za-z0-9][A-Za-z0-9._-]*(:[A-Za-z0-9._-]+)?|sha256:[0-9a-f]{64})$")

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

MAX_WARNING_LINES = 15
MAX_WARNING_CHARS = 2000

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
# logrus text output, e.g. ``time=... level=warning msg="..."``.
_LOG_PREFIX_RE = re.compile(r"^\s*(?:(?:time=\S+\s+)?(?:level=[a-z]+\s+)?(?:msg=)?|warning:\s*)")
# ``${NAME}`` / ``$NAME`` references, for finding the variables main interpolates.
_VAR_REF_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)|(?<!\$)\$([A-Za-z_][A-Za-z0-9_]*)")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})

# The host/port pairs the delivery format uses for an externalised target.
TARGET_HOST_VAR = "RLF_TARGET_HOST"
TARGET_PORT_VAR = "RLF_TARGET_PORT"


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


def _project_name(task_dir: Path) -> str:
    """``yeto-<normalised dir name>-<8 hex>``: unique per trial, valid for Compose."""
    stem = re.sub(r"[^a-z0-9_-]+", "-", task_dir.name.lower()).strip("-_")
    return f"yeto-{stem or 'task'}-{uuid.uuid4().hex[:8]}"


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
    """Main's image from ``task.toml``: the task's ``docker_image``, else its digest.

    A separate verifier's main is ``[verifier.environment]``, not the agent's
    ``[environment]`` image.  A resolvable reference wins; otherwise the digest.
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
    for key in ("docker_image", "image_digest"):
        value = environment.get(key)
        if value and RESOLVABLE_IMAGE_RE.match(str(value)):
            return str(value)
    return str(environment["docker_image"]) if environment.get("docker_image") else None


def _file_with_main_image(compose_path: Path, main_image: str | None) -> Path:
    """Give ``main`` its task image before the planner sees the file.

    Delivery compose files leave ``main`` image-less on purpose: Harbor fills it
    from ``task.toml``. The real planner rejects that shape (``EXIT_INVALID``)
    before this module can fill the image into the planner's JSON, so the image
    has to be in the file the planner loads. The original file is not modified.
    """
    if not main_image:
        return compose_path
    import yaml

    document = yaml.safe_load(compose_path.read_text())
    services = document.get("services") if isinstance(document, dict) else None
    main = services.get(MAIN_SERVICE) if isinstance(services, dict) else None
    if not isinstance(main, dict) or main.get("image") or main.get("build"):
        return compose_path
    main["image"] = main_image
    handle = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8")
    try:
        yaml.safe_dump(document, handle, sort_keys=False)
    finally:
        handle.close()
    return Path(handle.name)


def _locate_planner(planner: str | None) -> str:
    name = planner or PLANNER_NAME
    found = shutil.which(name)
    if found is None:
        raise ComposeInfraError(
            f"Compose planner {name!r} not found: rerun the aenv installer to install "
            f"{PLANNER_NAME}, or name one with planner=")
    return found


def plan_compose(task_dir: str | Path, *, flag: str | None, env: Mapping[str, str] | None = None,
                 planner: str | None = None, main_image: str | None = None) -> ComposePlan | None:
    """Render and validate ``<task_dir>/environment/docker-compose.yaml``.

    ``task_dir`` may also be the environment directory itself (the path Harbor
    stores on the environment): the compose file then sits directly in it, and
    ``task.toml`` is its parent.  A ``tests/`` directory is the separate
    verifier's project.  ``main_image`` is that environment's own image and
    wins over ``task.toml`` when the caller has one.

    Returns ``None`` when the task has no Compose file.  Raises
    :class:`ComposeDefinitionError` for a project the sandbox cannot run and
    :class:`ComposeInfraError` when the planner itself fails.  The returned
    ``compose`` is a deep copy: the planner's object stays untouched and every
    service image is replaced by its ``local_image``.
    """
    task_dir = Path(task_dir)
    located = _locate_compose(task_dir)
    if located is None:
        return None
    compose_path, toml_dir, verifier = located
    fallback = main_image or _declared_main_image(toml_dir, verifier=verifier)
    planner_file = _file_with_main_image(compose_path, fallback)

    project_name = _project_name(task_dir)
    child_env = dict(os.environ)
    if flag is not None:
        child_env["FLAG"] = flag          # absent: a ${FLAG:?} project fails closed
    if env:
        child_env.update({str(key): str(value) for key, value in env.items()})
    command = [_locate_planner(planner),
               "-f", str(planner_file),
               "--project-directory", str(compose_path.parent),
               "-p", project_name]
    try:
        try:
            completed = subprocess.run(
                command, env=child_env, stdin=subprocess.DEVNULL, capture_output=True,
                text=True, encoding="utf-8", errors="replace", timeout=PLAN_TIMEOUT_S, check=False)
        except subprocess.TimeoutExpired:
            raise ComposeInfraError(
                f"Compose planning timed out after {PLAN_TIMEOUT_S:g}s: {compose_path}") from None
        except OSError as exc:
            raise ComposeInfraError(f"cannot run Compose planner: {exc}") from None
    finally:
        if planner_file != compose_path:
            planner_file.unlink(missing_ok=True)

    if completed.returncode == EXIT_INVALID:
        reason = sanitize_stderr(completed.stderr)
        raise ComposeDefinitionError(
            f"{compose_path} is not a runnable sandbox Compose project: {reason}" if reason
            else f"{compose_path} is not a runnable sandbox Compose project")
    if completed.returncode != 0:
        raise ComposeInfraError(
            f"Compose planner failed ({completed.returncode}): {sanitize_stderr(completed.stderr)}")

    try:
        document = json.loads(completed.stdout or "")
    except ValueError as exc:
        raise ComposeInfraError(f"invalid Compose planner output: {exc}") from None
    if not isinstance(document, dict):
        raise ComposeInfraError("invalid Compose planner output: not an object")

    compose = document.get("compose")
    services = document.get("services")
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

    # A delivery compose leaves ``main`` image-less on purpose: Harbor runs the
    # task's ``[environment] docker_image`` there.  The planner cannot see
    # task.toml, so main's image is taken from it before the resolvability check.
    fallback = main_image or _declared_main_image(toml_dir, verifier=verifier)
    for entry in services:
        name = entry["name"]
        if not entry.get("image") and not entry.get("build") and name == MAIN_SERVICE and fallback:
            entry["image"] = fallback
    for entry in services:
        name = entry["name"]
        image = entry.get("image") or ""
        built_by = entry.get("builtBy") or ""
        if not image and not entry.get("build"):
            raise ComposeDefinitionError(
                f"services.{name}: needs an image or a build")
        if image and not RESOLVABLE_IMAGE_RE.match(image):
            raise ComposeDefinitionError(
                f"services.{name}.image {image!r} is not a resolvable reference: run "
                f"`aenv build --image` (or pull and tag it as aenv/... or sha256:...) first")
        if built_by and built_by not in service_names:
            raise ComposeDefinitionError(
                f"services.{name}.builtBy names unknown service {built_by!r}")

    planned: list[ComposeService] = []
    for index, entry in enumerate(services):
        local_image = f"aenv-compose/service-{index}:local"
        service = ComposeService(
            name=entry["name"], image=entry.get("image") or "",
            drive_id=f"compose_{index}", mount_path=f"/mnt/compose_{index}",
            local_image=local_image)
        rendered["services"][entry["name"]]["image"] = local_image
        planned.append(service)

    warnings = tuple(sanitize_stderr(completed.stderr).splitlines())
    return ComposePlan(
        project_name=project_name, compose=rendered, services=tuple(planned),
        published_ports=tuple(sorted(published)), warnings=warnings)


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


def substitution_env(plan: ComposePlan, *, flag: str, target_host: str | None,
                     target_port: str | None, extra: Mapping[str, str]) -> dict[str, str]:
    """Planner environment that keeps the target address a variable in ``main``.

    ``FLAG`` gets its literal (the target must receive the trial's flag).
    A host or port the task's ``[environment.env]`` names is passed through
    when its value is known; otherwise the ``${...}`` reference itself is
    handed to the planner, so the rendered ``main`` still spells a variable
    that :func:`rewrite_loopback` can replace with the proxy host name.
    """
    env = {str(key): str(value) for key, value in extra.items()}
    if flag:
        env["FLAG"] = flag
    referenced = _main_variables(plan.compose)
    for variable, value in ((TARGET_HOST_VAR, target_host), (TARGET_PORT_VAR, target_port)):
        if variable in referenced:
            env[variable] = value or f"${{{variable}}}"
    return env


def _main_variables(compose: Mapping[str, Any]) -> set[str]:
    main = compose.get("services", {}).get(MAIN_SERVICE)
    if not isinstance(main, dict):
        return set()
    env = main.get("environment")
    texts: list[str] = []
    if isinstance(env, dict):
        texts.extend(f"{key}={value}" for key, value in env.items() if isinstance(value, str))
    elif isinstance(env, list):
        texts.extend(item for item in env if isinstance(item, str))
    return {one or two for text in texts for one, two in _VAR_REF_RE.findall(text)}


def rewrite_loopback(compose: dict[str, Any], *, host_var: str, port_var: str,
                     proxy_host: str) -> dict[str, Any]:
    """Point ``main``'s target variables at the sandbox proxy instead of loopback.

    Only ``main`` is touched, and only the entries that address the externalised
    target: the ``host_var`` entry with a loopback value, and any entry whose
    whole value is ``<loopback|${host_var}>:<port|${port_var}>``.  A value that
    merely *contains* a loopback address (a URL path, a service's own listener
    on ``127.0.0.1:8000``) and the plain service name stay as they are.
    """
    out = copy.deepcopy(compose)
    services = out.get("services")
    main = services.get(MAIN_SERVICE) if isinstance(services, dict) else None
    if not isinstance(main, dict):
        return out
    environment = main.get("environment")
    if isinstance(environment, dict):
        for key, value in list(environment.items()):
            if not isinstance(value, str):
                continue
            combined = _combined_port(value, host_var, port_var)
            if key == host_var and _is_target_host(value, host_var):
                environment[key] = proxy_host
            elif key not in (host_var, port_var) and combined is not None:
                environment[key] = f"{proxy_host}:{_fill_port(combined, environment, port_var)}"
    elif isinstance(environment, list):
        for index, item in enumerate(environment):
            key, sep, value = item.partition("=") if isinstance(item, str) else ("", "", "")
            if not sep:
                continue
            combined = _combined_port(value, host_var, port_var)
            if key == host_var and _is_target_host(value, host_var):
                environment[index] = f"{key}={proxy_host}"
            elif key not in (host_var, port_var) and combined is not None:
                environment[index] = f"{key}={proxy_host}:{_fill_port(combined, {}, port_var)}"
    return out


def _is_target_host(value: str, host_var: str) -> bool:
    """A loopback address, or the un-rendered ``${host_var}`` reference itself."""
    return value.strip() in _LOOPBACK_HOSTS or value.replace("$", "").strip() == f"{{{host_var}}}"


def _combined_port(value: str, host_var: str, port_var: str) -> str | None:
    """The port of a ``host:port`` value addressing the target, else ``None``.

    ``$$`` escaping from the planner is dropped before the comparison, so both
    a planner-rendered ``$${V}`` and a raw ``${V}`` match.  The last colon is
    the split point, so ``::1:31337`` works as well as ``127.0.0.1:31337``.
    """
    head, sep, tail = value.replace("$", "").rpartition(":")
    if not sep or not head or "/" in tail:
        return None
    if head not in (f"{{{host_var}}}", "127.0.0.1", "localhost", "::1", "[::1]"):
        return None
    if tail == f"{{{port_var}}}" or tail.isdigit():
        return tail
    return None


def _known_port(environment: Mapping[str, Any], port_var: str) -> str | None:
    value = environment.get(port_var)
    if isinstance(value, str) and value.strip().isdigit():
        return value.strip()
    return None


def _fill_port(port: str, environment: Mapping[str, Any], port_var: str) -> str:
    """The concrete port, or the port variable's value, or the reference itself."""
    if port.isdigit():
        return port
    return _known_port(environment, port_var) or f"${{{port_var}}}"
