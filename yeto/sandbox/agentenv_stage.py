"""Rewrite a staged task copy to run from the images ``prepare`` published (design D6).

``prepare`` works on its own copy of each task (``<stage>/<task_id>``); once every
image is published to the gateway the copy is rewritten in place so the AgentENV
provider runs it as is, with no runtime image map:

* ``task.toml``: ``[environment].docker_image`` (key ``environment/main``) and, for
  a separate verifier, ``[verifier.environment].docker_image`` (``tests/main``).
  Only that one line changes (or is added), so the rest of the file and its
  comments stay; the result is parsed back with ``tomllib``.
* the Compose files of ``environment/`` and ``tests/``: each service's ``image:``
  (key ``<scope>/<service>``); a ``build:`` service gets the published image and
  loses its ``build``. Compose files are read and written with PyYAML (the copy
  keeps no comments; ``${VAR}`` strings elsewhere stay as they are).

``main`` follows Harbor's precedence: an image (or build) main declares in the
Compose file wins over ``task.toml``, so that is where its published name goes;
otherwise ``task.toml`` carries it. A published key that names nothing in the
task, or an image the task needs that was not published, is item ``B4``.
Rewriting twice with the same names leaves the copy unchanged.
"""

from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from yeto.rl.harness.harbor.agentenv_compose import (
    COMPOSE_FILE_NAME,
    HARBOR_SERVICES,
    MAIN_SERVICE,
    RESOLVABLE_IMAGE_RE,
)

from .agentenv_types import Published, TaskDefinitionError, need_key

ITEM = "B4"
SCOPES = ("environment", "tests")
# scope -> the task.toml table that holds that scope's main image
_TOML_TABLES = {"environment": ("environment",), "tests": ("verifier", "environment")}

_HEADER_RE = re.compile(r"^\s*\[(?!\[)\s*([^\]]+?)\s*\]\s*(?:#.*)?$")
_ARRAY_HEADER_RE = re.compile(r"^\s*\[\[")
_IMAGE_LINE_RE = re.compile(
    r"^(?P<lead>\s*docker_image\s*=\s*)(?P<value>\"(?:[^\"\\]|\\.)*\"|'[^']*')(?P<tail>\s*(?:#.*)?)$")
_IMAGE_KEY_RE = re.compile(r"^\s*docker_image\s*=")


def rewrite_stage(task_dir: Path, published: Mapping[str, Published]) -> None:
    """Point the staged copy at ``task_dir`` to ``published`` (keys ``<scope>/<service>``)."""
    task_dir = Path(task_dir)
    refs = {key: p.aenv_ref for key, p in published.items()}
    placed: set[str] = set()
    toml_mains: dict[str, str] = {}  # scope -> key whose image task.toml carries

    for scope in SCOPES:
        compose = task_dir / scope / COMPOSE_FILE_NAME
        main_in_compose = False
        if compose.is_file():
            main_in_compose = _rewrite_compose(compose, scope, refs, placed)
        key = need_key(scope, MAIN_SERVICE)
        if not main_in_compose and (key in refs or _toml_image(task_dir, scope) is not None):
            toml_mains[scope] = key

    for scope, key in toml_mains.items():
        if key not in refs:
            current = _toml_image(task_dir, scope)
            if current is not None and not RESOLVABLE_IMAGE_RE.match(current):
                raise TaskDefinitionError(
                    ITEM, f"task.toml {'.'.join(_TOML_TABLES[scope])}.docker_image {current!r} "
                          f"was not published (no {key!r})")
            continue
        if scope == "tests" and not _has_scope(task_dir, scope):
            continue  # left for the unplaced-key check below
        _rewrite_toml(task_dir / "task.toml", _TOML_TABLES[scope], refs[key])
        placed.add(key)

    unplaced = sorted(set(refs) - placed)
    if unplaced:
        raise TaskDefinitionError(
            ITEM, f"published image(s) {', '.join(unplaced)} name no service of the task "
                  f"(task.toml or {'/'.join(SCOPES)}/{COMPOSE_FILE_NAME})")


def _has_scope(task_dir: Path, scope: str) -> bool:
    """Whether the task has a place for ``scope``'s main image."""
    if (task_dir / scope / COMPOSE_FILE_NAME).is_file() or (task_dir / scope / "Dockerfile").is_file():
        return True
    return _toml_table(task_dir, scope) is not None


# -- compose -------------------------------------------------------------------


def _rewrite_compose(path: Path, scope: str, refs: Mapping[str, str], placed: set[str]) -> bool:
    """Rewrite one Compose file's service images; returns whether ``main`` declares its
    own image (or build) there, which then wins over ``task.toml``."""
    import yaml

    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise TaskDefinitionError(ITEM, f"{path}: cannot read the Compose file: {exc}") from None
    services = document.get("services") if isinstance(document, dict) else None
    if not isinstance(services, dict):
        return False
    changed = False
    main_declares = False
    for name, body in services.items():
        if name in HARBOR_SERVICES:
            continue  # Harbor's own sidecar: the planner input drops it
        key = need_key(scope, str(name))
        body = body if isinstance(body, dict) else {}
        declares = bool(body.get("image") or body.get("build"))
        if name == MAIN_SERVICE:
            main_declares = declares
            if not declares:
                continue  # main's image comes from task.toml
        if key not in refs:
            image = body.get("image")
            if body.get("build") or not (isinstance(image, str) and RESOLVABLE_IMAGE_RE.match(image)):
                raise TaskDefinitionError(
                    ITEM, f"{path.relative_to(path.parent.parent)}: services.{name} needs an image "
                          f"but none was published (no {key!r})")
            continue
        if not isinstance(services[name], dict):
            services[name] = body
        if body.get("image") != refs[key] or "build" in body:
            body["image"] = refs[key]
            body.pop("build", None)
            changed = True
        placed.add(key)
    if changed:
        path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    return main_declares


# -- task.toml -----------------------------------------------------------------


def _toml_table(task_dir: Path, scope: str) -> dict[str, Any] | None:
    try:
        with open(task_dir / "task.toml", "rb") as handle:
            table: Any = tomllib.load(handle)
    except FileNotFoundError:
        return None
    except tomllib.TOMLDecodeError as exc:
        raise TaskDefinitionError(ITEM, f"task.toml does not parse: {exc}") from None
    for part in _TOML_TABLES[scope]:
        table = table.get(part) if isinstance(table, dict) else None
    return table if isinstance(table, dict) else None


def _toml_image(task_dir: Path, scope: str) -> str | None:
    table = _toml_table(task_dir, scope)
    value = (table or {}).get("docker_image")
    return str(value) if value else None


def _rewrite_toml(path: Path, table: tuple[str, ...], ref: str) -> None:
    """Set ``[<table>].docker_image = ref`` touching one line: the existing line is
    replaced (a trailing comment kept), else one is added under the table's header,
    else the table is appended."""
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    lines = text.splitlines(keepends=True)
    name = ".".join(table)
    value = json.dumps(ref)  # a TOML basic string (references are plain ASCII)

    header, end = None, len(lines)
    for index, line in enumerate(lines):
        if _ARRAY_HEADER_RE.match(line):
            if header is not None:
                end = index
                break
            continue
        match = _HEADER_RE.match(line)
        if match is None:
            continue
        if header is not None:
            end = index
            break
        if _norm_header(match.group(1)) == name:
            header = index

    if header is None:
        prefix = "" if not text or text.endswith("\n") else "\n"
        lines.append(f"{prefix}\n[{name}]\ndocker_image = {value}\n")
    else:
        for index in range(header + 1, end):
            line = lines[index]
            if not _IMAGE_KEY_RE.match(line):
                continue
            newline = "\n" if line.endswith("\n") else ""
            match = _IMAGE_LINE_RE.match(line.rstrip("\r\n"))
            if match is not None:
                lines[index] = f"{match['lead']}{value}{match['tail']}{newline}"
            else:
                lead = line[:len(line) - len(line.lstrip())]
                lines[index] = f"{lead}docker_image = {value}{newline}"
            break
        else:
            lines.insert(header + 1, f"docker_image = {value}\n")

    rewritten = "".join(lines)
    try:
        document: Any = tomllib.loads(rewritten)
    except tomllib.TOMLDecodeError as exc:
        raise TaskDefinitionError(ITEM, f"task.toml no longer parses after setting [{name}].docker_image: "
                                        f"{exc}") from None
    for part in table:
        document = document.get(part) if isinstance(document, dict) else None
    if not isinstance(document, dict) or document.get("docker_image") != ref:
        raise TaskDefinitionError(ITEM, f"task.toml: could not set [{name}].docker_image in place "
                                        f"(declared as a dotted key or inline table?)")
    if rewritten != text:
        path.write_text(rewritten, encoding="utf-8")


def _norm_header(raw: str) -> str:
    return ".".join(part.strip().strip("\"'") for part in raw.split("."))
