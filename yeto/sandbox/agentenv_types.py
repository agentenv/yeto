"""Shared types of the AgentENV task warm-up (``yeto sandbox`` with an AgentENV gateway).

A task is made dispensable on a gateway in three layers, each item with a stable
id that every report names (``A*`` the task as authored, ``B*`` what ``prepare``
publishes, ``C*`` what ``validate`` runs): see :mod:`.agentenv_standard`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: Source kinds of a service image.
REGISTRY, ARCHIVE, DOCKERFILE, BUILD = "registry", "archive", "dockerfile", "build"
SOURCE_KINDS = (REGISTRY, ARCHIVE, DOCKERFILE, BUILD)

#: Readiness host key of a gateway in the readiness manifest.
GATEWAY_HOST_PREFIX = "agentenv:"


#: Where a staged task keeps its repository root's ``environment/`` (image archives and
#: manifests shared by a task bank), when the task is not the repository root.
REPO_ENVIRONMENT = ".repo-environment"


#: Written into a staged copy by ``prepare``: the gateway and the image digest the copy
#: runs, so a sampler dispenses a task only when its copy matches the manifest.
STAGED_MARKER = ".yeto-warmup.json"

#: Key, in the staged marker (``{aenv_ref: config}``) and in a gateway's manifest entry
#: (``{"<scope>/<service>": config}``), of what ``prepare`` learned of each image's OCI
#: config: ``{"entrypoint": [...] | None, "user": "...", "workdir": "..."}``, a field
#: present only when it is known (:mod:`.agentenv_image_config`). The AgentENV
#: single-image provider reads ``entrypoint`` from the marker to start the image's
#: ENTRYPOINT as Docker does (``agentenv_env.AgentenvEnvironment``).
IMAGE_CONFIGS_KEY = "image_configs"


def gateway_host_key(name: str) -> str:
    return GATEWAY_HOST_PREFIX + name


class TaskDefinitionError(ValueError):
    """The task itself is wrong; retrying cannot help. ``item`` is a standard id."""

    def __init__(self, item: str, message: str) -> None:
        super().__init__(f"[{item}] {message}")
        self.item = item
        self.detail = message


class WarmupInfraError(RuntimeError):
    """Infrastructure failed (gateway, registry, network); the next run retries."""


@dataclass(frozen=True)
class Finding:
    """One standard item's verdict on a task. ``level``: ``error`` or ``warning``."""

    item: str
    level: str
    message: str
    fix: str = ""


@dataclass(frozen=True)
class CatalogEntry:
    task_id: str
    repo: str
    commit: str  # full 40-hex SHA
    path: str = ""  # task directory inside the repository ("" = repository root)


@dataclass(frozen=True)
class ArchiveSpec:
    """Image archive parts shipped in a task repository, with their checksum list."""

    parts: tuple[Path, ...]
    sha256: str  # of the concatenated archive
    images: tuple[str, ...]  # name:tag of every image inside


@dataclass(frozen=True)
class BaseImage:
    """An image a Dockerfile builds ``FROM`` (or copies ``--from``) that the task ships
    itself: inside one of its image archives, or mapped to a registry reference by an
    image manifest. A registry has it under that name only by accident, so the build is
    handed it as a named build context instead of pulling it."""

    name: str  # the reference as the build resolves it (build arguments expanded)
    archive: ArchiveSpec | None = None
    ref: str | None = None  # the registry reference an image manifest maps ``name`` to


@dataclass(frozen=True)
class ImageNeed:
    """One image a task runs. ``service`` is the compose service (``main`` for task.toml's
    image); ``scope`` is ``environment`` or ``tests`` (the separate verifier's project)."""

    scope: str
    service: str
    kind: str  # one of SOURCE_KINDS
    ref: str | None = None  # declared reference (registry / archive image name)
    context: Path | None = None  # Dockerfile or build context directory
    archive: ArchiveSpec | None = None
    compose_file: Path | None = None  # None: task.toml's [environment].docker_image
    # ``build`` / ``dockerfile`` sources: the shipped images the Dockerfile builds from, and
    # the canonical name of every image the task ships (to name a base the build missed).
    bases: tuple[BaseImage, ...] = ()
    shipped: tuple[str, ...] = ()


@dataclass(frozen=True)
class Published:
    """Where one image now lives on the gateway."""

    aenv_ref: str  # aenv/... or sha256:...
    source_digest: str  # what the name was derived from (registry/image/context digest)
    kind: str
    # What is known of the image's OCI config (see IMAGE_CONFIGS_KEY); None: nothing.
    config: Mapping[str, Any] | None = field(default=None, compare=False)


@dataclass
class TaskWarmup:
    """Everything ``prepare`` learned about one task on one gateway."""

    task_id: str
    staged: Path | None = None
    needs: list[ImageNeed] = field(default_factory=list)
    published: dict[str, Published] = field(default_factory=dict)  # key "<scope>/<service>"
    findings: list[Finding] = field(default_factory=list)
    error: str | None = None  # "[item] message" when the task is not qualified
    infra_error: str | None = None  # retried next run

    @property
    def ok(self) -> bool:
        return self.error is None and self.infra_error is None


def need_key(scope: str, service: str) -> str:
    return f"{scope}/{service}"
