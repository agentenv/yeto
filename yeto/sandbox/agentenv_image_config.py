"""What ``prepare`` learns of a published image's OCI config (ENTRYPOINT, USER, WORKDIR).

An AgentENV microVM booted from an image does not run the image's ENTRYPOINT: the
gateway keeps the config (``CommandContext`` in AgentENV 0.2.5, which gives envd the
image's ENV, WORKDIR and USER as defaults) but deliberately does not start it
(``src/template/runner.rs``: "Deriving start_cmd from ENTRYPOINT/CMD ... temporarily
disabled"), and it has no API that reads an image's config back. Harbor's Docker
provider keeps the ENTRYPOINT and only replaces CMD with ``sleep infinity``
(``docker-compose-prebuilt.yaml``), and tasks are written against that: a separate
verifier image whose ``ENTRYPOINT`` starts its own copy of the target, say. So the
config is read here, where the image's source is at hand, and recorded with the
published name (:data:`.agentenv_types.IMAGE_CONFIGS_KEY`); the single-image provider
starts the ENTRYPOINT from that record.

One config per source kind, each best effort (``None``: unknown, and the provider
then starts nothing, as before):

* image archive: the image's config blob in the unpacked OCI layout
  (:func:`layout_image_config`);
* registry reference: the config blob through the registry's HTTP API, at the
  manifest digest ``prepare`` resolved (:func:`registry_image_config`);
* Dockerfile: the final stage's own ``ENTRYPOINT`` / ``USER`` / ``WORKDIR``, and
  what it does not set from the stage or image it builds ``FROM``
  (:func:`dockerfile_image_config`; a ``FROM`` image is looked up as one of the
  two above).

A config is ``{"entrypoint": [...] | None, "user": "...", "workdir": "..."}`` with a
field present only when it is known; ``entrypoint`` ``None`` is "the image has none".
"""

from __future__ import annotations

import json
import logging
import posixpath
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .agentenv_images import _ARG_NAME_RE, _expand, _logical_lines, _unquote

logger = logging.getLogger(__name__)

ImageConfig = dict[str, Any]
#: The platform a gateway runs (an index names one manifest per platform).
PLATFORM = ("linux", "amd64")
DEFAULT_SHELL = ("/bin/sh", "-c")
_SCRATCH: ImageConfig = {"entrypoint": None, "user": "", "workdir": ""}
_UNKNOWN = object()


def config_of(document: Mapping[str, Any]) -> ImageConfig:
    """The fields of an OCI / Docker image config document (``{"config": {...}}``)."""
    body = document.get("config") if isinstance(document.get("config"), Mapping) else {}
    entrypoint = body.get("Entrypoint")
    entry = [str(part) for part in entrypoint] if isinstance(entrypoint, list) and entrypoint else None
    return {"entrypoint": entry, "user": str(body.get("User") or ""),
            "workdir": str(body.get("WorkingDir") or "")}


def select_manifest(manifests: Sequence[Any]) -> str | None:
    """The digest of the :data:`PLATFORM` manifest of an index (else the first image's);
    attestation entries (platform ``unknown``) are never chosen."""
    images = [m for m in manifests if isinstance(m, Mapping) and isinstance(m.get("digest"), str)
              and (m.get("platform") or {}).get("os") != "unknown"]
    for m in images:
        platform = m.get("platform") or {}
        if (platform.get("os"), platform.get("architecture")) == PLATFORM:
            return str(m["digest"])
    return str(images[0]["digest"]) if images else None


def _walk_to_config(read_manifest: Callable[[str], bytes], read_blob: Callable[[str], bytes],
                    digest: str) -> ImageConfig | None:
    """Follow ``digest`` (an index or a manifest) to the image config."""
    current = digest
    for _ in range(2):  # index -> manifest
        document = json.loads(read_manifest(current))
        if not isinstance(document, Mapping):
            return None
        if isinstance(document.get("manifests"), list):
            chosen = select_manifest(document["manifests"])
            if chosen is None:
                return None
            current = chosen
            continue
        config = document.get("config")
        if isinstance(config, Mapping) and isinstance(config.get("digest"), str):
            body = json.loads(read_blob(str(config["digest"])))
            return config_of(body) if isinstance(body, Mapping) else None
        return None
    return None


def layout_image_config(layout: Path, digest: str) -> ImageConfig | None:
    """The config of image ``digest`` in the OCI ``layout``; ``None`` when unreadable."""
    def read(blob: str) -> bytes:
        return (Path(layout) / "blobs" / "sha256" / blob.removeprefix("sha256:")).read_bytes()

    try:
        return _walk_to_config(read, read, digest)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        logger.info("image config of %s in %s unreadable: %r", digest, layout, exc)
        return None


def registry_image_config(ref: str, digest: str, *, get: Callable[[str, str], bytes] | None = None,
                          ) -> ImageConfig | None:
    """The config of ``ref`` at manifest ``digest`` from its registry; ``None`` on any failure.

    ``get(path, accept)`` reads ``/v2/<repository>/<path>`` (default:
    :func:`.agentenv_publish.registry_get`, with the registry credentials ``prepare`` uses)."""
    from .agentenv_publish import MANIFEST_ACCEPT, registry_get  # noqa: PLC0415

    fetch = get or (lambda path, accept: registry_get(ref, path, accept))
    try:
        return _walk_to_config(lambda d: fetch(f"manifests/{d}", MANIFEST_ACCEPT),
                               lambda d: fetch(f"blobs/{d}", "*/*"), digest)
    except Exception as exc:  # noqa: BLE001 - best effort: the image still runs, its ENTRYPOINT unknown
        logger.warning("image config of %s@%s not read from its registry: %r", ref, digest, exc)
        return None


# -- Dockerfile ------------------------------------------------------------------


class _Stage:
    """One build stage: what it sets itself, the rest from its parent (lazily)."""

    def __init__(self, parent: Callable[[str], Any]) -> None:
        self._parent = parent
        self.sets: dict[str, Any] = {}
        self.shell: list[str] | None = None

    def get(self, name: str) -> Any:
        return self.sets[name] if name in self.sets else self._parent(name)


def _external(base: Callable[[str], ImageConfig | None], ref: str | None) -> Callable[[str], Any]:
    """A parent getter for an image ``FROM`` names (looked up once, on first need)."""
    memo: list[ImageConfig | None] = []

    def get(name: str) -> Any:
        if ref is None:
            return _UNKNOWN
        if not memo:
            try:
                memo.append(base(ref))
            except Exception as exc:  # noqa: BLE001 - best effort
                logger.info("base image config of %s not read: %r", ref, exc)
                memo.append(None)
        found = memo[0]
        return found.get(name, _UNKNOWN) if found is not None else _UNKNOWN
    return get


def _exec_form(text: str) -> list[str] | None:
    """A JSON exec-form argument list, else ``None`` (shell form)."""
    text = text.strip()
    if not text.startswith("["):
        return None
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return [str(v) for v in value] if isinstance(value, list) and all(isinstance(v, str) for v in value) else None


def dockerfile_image_config(text: str, *, base: Callable[[str], ImageConfig | None],
                            build_args: Mapping[str, str | None] | None = None) -> ImageConfig:
    """The config the final stage of Dockerfile ``text`` builds, as far as it is known.

    ``base(ref)`` is the config of an image a ``FROM`` names (``None``: unknown); it is
    called only for a field the stages do not set themselves. ``ENTRYPOINT`` in exec
    form is taken as written, in shell form as ``SHELL`` (default ``/bin/sh -c``) plus
    the text; ``USER`` / ``WORKDIR`` with a variable in them are unknown."""
    given = dict(build_args or {})
    values: dict[str, str | None] = {}
    stages: dict[str, _Stage] = {}
    ordered: list[_Stage] = []
    stage: _Stage | None = None
    for line in _logical_lines(text):
        keyword, _, rest = line.partition(" ")
        keyword = keyword.upper()
        if keyword == "ARG" and stage is None:
            for token in rest.split():
                name, eq, default = token.partition("=")
                if _ARG_NAME_RE.match(name):
                    values[name] = given[name] if given.get(name) is not None else (
                        _expand(_unquote(default), values) if eq else None)
            continue
        if keyword == "FROM":
            words = [w for w in rest.split() if not w.startswith("--")]
            if not words:
                stage = _Stage(lambda name: _UNKNOWN)
            else:
                raw = words[0]
                resolved = _expand(raw, values)
                key = (resolved or raw).lower()
                if key in stages:
                    stage = _Stage(stages[key].get)
                elif raw.isdigit() and int(raw) < len(ordered):
                    stage = _Stage(ordered[int(raw)].get)
                elif key == "scratch":
                    stage = _Stage(lambda name: _SCRATCH.get(name, _UNKNOWN))
                else:
                    stage = _Stage(_external(base, resolved))
                if len(words) >= 3 and words[1].lower() == "as":
                    stages[words[2].lower()] = stage
            ordered.append(stage)
            continue
        if stage is None:
            continue
        if keyword == "SHELL":
            stage.shell = _exec_form(rest) or stage.shell
        elif keyword == "ENTRYPOINT":
            form = _exec_form(rest)
            if form is None:
                form = [*(stage.shell or DEFAULT_SHELL), rest.strip()]
            stage.sets["entrypoint"] = form or None
        elif keyword == "USER":
            user = _unquote(rest.strip())
            stage.sets["user"] = _UNKNOWN if "$" in user else user
        elif keyword == "WORKDIR":
            workdir = _unquote(rest.strip())
            if "$" in workdir:
                stage.sets["workdir"] = _UNKNOWN
            elif workdir.startswith("/"):
                stage.sets["workdir"] = posixpath.normpath(workdir)
            else:
                current = stage.get("workdir")
                stage.sets["workdir"] = (_UNKNOWN if current is _UNKNOWN
                                         else posixpath.normpath(posixpath.join(current or "/", workdir)))
    if stage is None:
        return {}
    out: ImageConfig = {}
    for name in ("entrypoint", "user", "workdir"):
        value = stage.get(name)
        if value is not _UNKNOWN:
            out[name] = list(value) if isinstance(value, list) else value
    return out
