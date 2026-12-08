"""Publishing a task's images to an AgentENV gateway (``prepare`` with an agentenv gateway).

Every image a task runs (:class:`.agentenv_types.ImageNeed`, found by
:mod:`.agentenv_images`) ends up under a name the gateway resolves, derived from
the task, the service and the source's content digest, so two tasks that
both say ``web:latest`` never share an image and an unchanged source is never
published twice:

* registry reference: the manifest digest comes from the registry's HTTP API
  (Docker Hub's anonymous or credentialed token flow, Basic auth elsewhere); the
  image is imported with ``aenv build --image --name <name:tag>`` from a
  ``FROM <ref>@<digest>`` context with one no-op ``RUN`` (:data:`IMPORT_DOCKERFILE`).  ``aenv pull --name`` makes a
  *template*, not an image, and ``aenv pull --image`` can only publish under the
  source's own mutable ``aenv/<host>/<path>:<tag>`` (``crates/aenv/src/commands/pull.rs``),
  so neither can carry a per-task name.  A reference that already is
  ``aenv/...`` is taken as published (the gateway has no image lookup; the
  first validation trial is where a missing one shows).
* image archive in the repository: joined, checked and unpacked here (once per
  task) into its OCI layout; the image's index digest is the digest.  ``aenv
  build --image`` imports it from a ``FROM`` of a named context that the gateway
  builder loads from this machine (``aenv-buildctl --oci-layout``, through a
  ``--buildctl`` wrapper: :data:`BUILDCTL_WRAPPER`), so no registry and no docker
  daemon is involved.
* Dockerfile: the build context's content hash (``.dockerignore`` honoured) is
  the digest; ``aenv build --image`` builds it on the gateway.
* ``build:`` services: :func:`..agentenv_compose.build_services` (``aenv compose
  build``), which names the result by digest itself.

A Dockerfile (of either kind) may build ``FROM`` an image the task ships itself
(:attr:`.agentenv_types.ImageNeed.bases`: in its archive, e.g. ``FROM
yetalabs/907:20261205``, or mapped to a registry reference by its image
manifest).  No registry has that name, and the gateway builder cannot pull an
``aenv/...`` image either, so the build is handed each such image as a BuildKit
named build context under the name the Dockerfile uses -- the archive's local
OCI layout (``oci-layout://``), or the mapped reference pinned to its digest
(``docker-image://``) -- through the same ``--buildctl`` wrapper as an archive
import (:func:`buildctl_contexts_wrapper`).  The staged Dockerfile is left as
authored; the base images' digests are folded into the build's source digest.
A build that still pulls a shipped image (a ``FROM`` behind a build argument
with no value) is the task's fault (``B3``, with the fix), not a registry
credential problem to retry.

Imports, builds and local archive work are throttled separately, across every thread
calling :meth:`Publisher.publish`: the gateway's ``import_parallel`` (which is also how
many tasks ``prepare`` has in flight), ``build_parallel`` and ``archive_parallel``
(default 1: unpacking an archive is CPU and disk IO on this machine).
:meth:`Publisher.took` says where one task's publish went -- the work of each step and
the time it queued for its limit -- which is what ``prepare`` prints per task.  A task's own definition faults
raise :class:`TaskDefinitionError` (standard items ``B2``/``B3``); registry,
network and gateway failures raise :class:`WarmupInfraError` (retried next run).
"""

from __future__ import annotations

import base64
import contextlib
import fnmatch
import hashlib
import json
import logging
import os
import re
import shlex
import shutil
import stat
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .agentenv_types import (
    ARCHIVE,
    BUILD,
    DOCKERFILE,
    REGISTRY,
    ArchiveSpec,
    BaseImage,
    ImageNeed,
    Published,
    TaskDefinitionError,
    WarmupInfraError,
    need_key,
)

if TYPE_CHECKING:
    from .agentenv_images import OciArchive
    from .envs import AgentenvGateway

logger = logging.getLogger(__name__)

Runner = Callable[..., Any]
# ``http(request, timeout) -> (status, headers, body)``; a non-2xx answer is a
# status, not an exception; only transport failures raise.
Http = Callable[[urllib.request.Request, float], tuple[int, Mapping[str, str], bytes]]

AENV_PREFIX = "aenv/"
DIGEST_RE = re.compile(r"sha256:[0-9a-f]{64}")
HTTP_TIMEOUT_S = 30.0
IMPORT_TIMEOUT_S = 3600.0 + 600.0  # ``aenv build``'s deadline plus its 10 provisioning minutes
BUILDCTL_NAME = "aenv-buildctl"

MANIFEST_ACCEPT = (
    "application/vnd.oci.image.index.v1+json, "
    "application/vnd.docker.distribution.manifest.list.v2+json, "
    "application/vnd.oci.image.manifest.v1+json, "
    "application/vnd.docker.distribution.manifest.v2+json")
DOCKER_HUB = "docker.io"
DOCKER_HUB_API = "registry-1.docker.io"
# Docker Hub credentials (a personal access token works as the password).
DOCKERHUB_USER_ENV = "DOCKERHUB_USERNAME"
DOCKERHUB_TOKEN_ENV = "DOCKERHUB_TOKEN"
# Other registries: ``{"<host>": "<user>:<password>"}`` as JSON, or a path to such a file.
REGISTRY_AUTH_ENV = "YETO_REGISTRY_AUTH"

# Failure text that says the gateway, a registry or the network failed rather
# than the task: worth a retry on the next run.
_INFRA_RE = re.compile(
    # The gateway builder lost a layer it never fetched (see IMPORT_DOCKERFILE): its fault.
    r"wait for copied layer|content digest sha256:[0-9a-f]+: not found|"
    r"timed? ?out|timeout|connection (?:refused|reset|closed|aborted)|could not connect|"
    r"error sending request|transport error|name resolution|no such host|temporary failure|"
    r"network is unreachable|no route to host|broken pipe|unexpected eof|tls handshake|"
    r"service unavailable|bad gateway|gateway time|too many requests|rate limit|"
    r"(?:http|status|code)[ :]*(?:408|409|423|425|429|5\d\d)\b|"
    # a build step killed (out of memory on the builder): the builder's room, not the task
    r"exit code:? ?137\b|signal: killed|"
    # The gateway or its storage backend failed mid-build: ``aenv build``'s BuildKit tunnel
    # handshake refused (tungstenite's ``HTTP error: 409 Conflict`` once the build session went
    # to error, e.g. a layer upload to object storage hit ``write part timeout``), the build
    # session lost, or BuildKit's gRPC saying the service, not the Dockerfile, failed.
    r"http error[: ]+\d{3}|\b409 conflict\b|backend error|internal server error|write part|"
    r"multipart|upload part|deadline exceeded|context canceled|buildkit tunnel closed|"
    r"build interrupted|unexpected build status|response id mismatch|start buildctl|"
    r"connection error|dial tcp|stream error|goaway|"
    r"rpc error: code = (?:Unavailable|DeadlineExceeded|ResourceExhausted|Aborted|Internal|Canceled)\b",
    re.IGNORECASE)
# What only the task's own definition makes a build fail with: the same input fails the
# same way every time. A build failure that says neither this nor :data:`_INFRA_RE` is
# taken as infra (retried by the next run) rather than as the task's fault: an unqualified
# task is skipped at its commit for good (``prepare``'s ``skipped_unqualified``), so only a
# failure known to be the task's may make it one.
_DEFINITE_BUILD_RE = re.compile(
    # a Dockerfile step exited non-zero (BuildKit, the classic builder, compose)
    r"did not complete successfully|exit code:? ?[1-9]\d*|executor failed running|returned a non-zero code|"
    # the Dockerfile itself
    r"dockerfile parse error|failed to parse|parse error|unknown instruction|unknown flag|"
    r"failed to read dockerfile|failed to compute cache key|failed to calculate checksum|"
    r"no such file or directory|invalid reference format|could not be found|"
    # a FROM image that does not exist (a refused pull is credentials: _AUTH_RE, infra)
    r"failed to resolve source metadata|manifest unknown|repository does not exist|"
    r"(?:http|status)[ :]*(?:400|404|422)\b",
    re.IGNORECASE)
# The text of a build that failed (``Publisher._run`` / ``aenv compose build``): a recorded
# ``B2``/``B3`` with it may be one an earlier yeto took as the task's (:func:`build_infra_error`).
_BUILD_FAILED_RE = re.compile(r"`aenv (?:compose )?build[^`]*` failed \(")
# The gateway refused this machine's ``aenv`` key (``crates/aenv/src/client/mod.rs``).
_GATEWAY_AUTH_RE = re.compile(r"HTTP 401 Unauthorized|run `aenv auth`|not authenticated")
# A registry refused the credentials the gateway (or this machine) has: the
# deployer's configuration, not the task, so infra -- named as such.
_AUTH_RE = re.compile(
    r"unauthorized|authentication required|access denied|pull access denied|denied:|"
    r"insufficient_scope|requested access to the resource is denied|forbidden|HTTP 403",
    re.IGNORECASE)


# -- source digests ----------------------------------------------------------------


def parse_reference(ref: str) -> tuple[str, str, str]:
    """``(registry host, repository, tag or digest)`` the way Docker reads ``ref``."""
    name, at, digest = ref.partition("@")
    first, sep, rest = name.partition("/")
    if sep and ("." in first or ":" in first or first == "localhost"):
        host, path = first, rest
    else:
        host, path = DOCKER_HUB, name if sep else f"library/{name}"
    if host in ("index.docker.io", "registry-1.docker.io"):
        host = DOCKER_HUB
    if host == DOCKER_HUB and "/" not in path:
        path = f"library/{path}"
    if ":" in path.rsplit("/", 1)[-1]:
        repository, _, tag = path.rpartition(":")
    else:
        repository, tag = path, "latest"
    return host, repository, digest if at else tag


class _NoAuthElsewhere(urllib.request.HTTPRedirectHandler):
    """A redirect to another host (a registry's blob storage, e.g. a CDN with a signed
    URL) does not carry the registry's ``Authorization``: the storage refuses a second
    credential, and the token is the registry's."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).netloc != urllib.parse.urlsplit(req.full_url).netloc:
            new.remove_header("Authorization")
        return new


_OPENER = urllib.request.build_opener(_NoAuthElsewhere)


def _urllib_http(request: urllib.request.Request, timeout: float) -> tuple[int, Mapping[str, str], bytes]:
    try:
        with _OPENER.open(request, timeout=timeout) as response:
            return response.status, dict(response.headers.items()), response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers.items()) if exc.headers else {}, exc.read() or b""


def _registry_credentials(host: str, env: Mapping[str, str], user_env: str,
                          token_env: str) -> tuple[str, str] | None:
    if host == DOCKER_HUB and env.get(user_env) and env.get(token_env):
        return env[user_env], env[token_env]
    raw = env.get(REGISTRY_AUTH_ENV)
    if not raw:
        return None
    try:
        text = Path(raw).read_text(encoding="utf-8") if not raw.lstrip().startswith("{") else raw
        table = json.loads(text)
    except (OSError, ValueError) as exc:
        raise WarmupInfraError(f"{REGISTRY_AUTH_ENV}: not a JSON object or a path to one: {exc}") from None
    value = table.get(host) if isinstance(table, dict) else None
    if not isinstance(value, str) or ":" not in value:
        return None
    user, _, password = value.partition(":")
    return user, password


def _challenge(header: str) -> tuple[str, dict[str, str]]:
    """``(scheme, params)`` of a ``WWW-Authenticate`` header."""
    scheme, _, rest = header.strip().partition(" ")
    params = dict(re.findall(r'(\w+)="([^"]*)"', rest))
    return scheme.lower(), params


def _header(headers: Mapping[str, str], name: str) -> str | None:
    for key, value in headers.items():
        if key.lower() == name.lower():
            return value
    return None


def _authorization(ref: str, repository: str, headers: Mapping[str, str], credentials: tuple[str, str] | None,
                   fetch: Callable[[urllib.request.Request], tuple[int, Mapping[str, str], bytes]],
                   user_env: str, token_env: str) -> str | None:
    """The ``Authorization`` a registry's 401 challenge (``headers``) asks for: a bearer
    token from its realm (anonymous, or with ``credentials``), or Basic with
    ``credentials``; ``None`` when no answer can be made."""
    scheme_name, params = _challenge(_header(headers, "WWW-Authenticate") or "")
    if scheme_name == "bearer" and params.get("realm"):
        query = {key: params[key] for key in ("service", "scope") if params.get(key)}
        query.setdefault("scope", f"repository:{repository}:pull")
        token_headers = {}
        if credentials:
            token_headers["Authorization"] = "Basic " + base64.b64encode(
                f"{credentials[0]}:{credentials[1]}".encode()).decode()
        token_url = params["realm"] + "?" + urllib.parse.urlencode(query)
        t_status, _t_headers, t_body = fetch(urllib.request.Request(token_url, headers=token_headers))
        if t_status != 200:
            raise WarmupInfraError(
                f"image {ref}: registry token request failed (HTTP {t_status}); "
                f"private registry auth: check {user_env}/{token_env} or {REGISTRY_AUTH_ENV}")
        try:
            answer = json.loads(t_body or b"{}")
            token = answer.get("token") or answer.get("access_token")
        except (ValueError, AttributeError):
            token = None
        if not token:
            raise WarmupInfraError(f"image {ref}: registry token response carries no token")
        return f"Bearer {token}"
    if scheme_name == "basic" and credentials:
        return "Basic " + base64.b64encode(f"{credentials[0]}:{credentials[1]}".encode()).decode()
    return None


def _registry_api(ref: str) -> tuple[str, str, str]:
    """``(registry host, API base URL, repository)`` of ``ref``."""
    host, repository, _tag = parse_reference(ref)
    api = DOCKER_HUB_API if host == DOCKER_HUB else host
    scheme = "http" if host.split(":")[0] in ("localhost", "127.0.0.1") else "https"
    return host, f"{scheme}://{api}/v2/{repository}", repository


def registry_get(ref: str, path: str, accept: str, *, http: Http = _urllib_http,
                 env: Mapping[str, str] | None = None, user_env: str = DOCKERHUB_USER_ENV,
                 token_env: str = DOCKERHUB_TOKEN_ENV) -> bytes:
    """The body of ``GET /v2/<repository of ref>/<path>`` (a manifest or a blob), with the
    credentials :func:`registry_digest` uses; anything but HTTP 200 raises
    :class:`WarmupInfraError`."""
    env = os.environ if env is None else env
    host, base, repository = _registry_api(ref)
    url = f"{base}/{path}"
    credentials = _registry_credentials(host, env, user_env, token_env)

    def fetch(request: urllib.request.Request) -> tuple[int, Mapping[str, str], bytes]:
        try:
            return http(request, HTTP_TIMEOUT_S)
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            raise WarmupInfraError(f"image {ref}: registry unreachable: {exc}") from None

    def get(authorization: str | None) -> tuple[int, Mapping[str, str], bytes]:
        headers = {"Accept": accept}
        if authorization:
            headers["Authorization"] = authorization
        return fetch(urllib.request.Request(url, headers=headers))

    status, headers, body = get(None)
    if status == 401:
        authorization = _authorization(ref, repository, headers, credentials, fetch, user_env, token_env)
        if authorization is not None:
            status, headers, body = get(authorization)
    if status != 200:
        raise WarmupInfraError(f"image {ref}: registry answered HTTP {status} for {path}")
    return body


def registry_digest(ref: str, *, http: Http = _urllib_http, env: Mapping[str, str] | None = None,
                    user_env: str = DOCKERHUB_USER_ENV, token_env: str = DOCKERHUB_TOKEN_ENV) -> str:
    """The manifest digest ``ref`` names now (``sha256:...``); an ``@sha256:`` pin is used as is.

    A manifest the registry says does not exist is the task's fault
    (``TaskDefinitionError("B2")``); anything else that stops the lookup --
    network, 5xx, rate limit, refused credentials -- is :class:`WarmupInfraError`.
    """
    pinned = ref.partition("@")[2]
    if pinned:
        if not DIGEST_RE.fullmatch(pinned):
            raise TaskDefinitionError("B2", f"image {ref}: unsupported digest {pinned!r}")
        return pinned
    env = os.environ if env is None else env
    host, repository, tag = parse_reference(ref)
    api = DOCKER_HUB_API if host == DOCKER_HUB else host
    scheme = "http" if host.split(":")[0] in ("localhost", "127.0.0.1") else "https"
    url = f"{scheme}://{api}/v2/{repository}/manifests/{tag}"
    credentials = _registry_credentials(host, env, user_env, token_env)

    def fetch(request: urllib.request.Request) -> tuple[int, Mapping[str, str], bytes]:
        try:
            return http(request, HTTP_TIMEOUT_S)
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            raise WarmupInfraError(f"image {ref}: registry {api} unreachable: {exc}") from None

    def manifest(authorization: str | None) -> tuple[int, Mapping[str, str], bytes]:
        headers = {"Accept": MANIFEST_ACCEPT}
        if authorization:
            headers["Authorization"] = authorization
        return fetch(urllib.request.Request(url, headers=headers, method="HEAD"))

    authorization: str | None = None
    status, headers, body = manifest(None)
    if status == 401:
        authorization = _authorization(ref, repository, headers, credentials, fetch, user_env, token_env)
        if authorization is not None:
            status, headers, body = manifest(authorization)
    if status == 404:
        raise TaskDefinitionError("B2", f"image {ref}: the registry has no such manifest (HTTP 404)")
    if status in (401, 403):
        raise WarmupInfraError(
            f"image {ref}: registry refused access (HTTP {status}); private registry auth: "
            f"set {user_env}/{token_env} (Docker Hub) or {REGISTRY_AUTH_ENV}, or the image does not exist")
    if status != 200:
        raise WarmupInfraError(f"image {ref}: registry answered HTTP {status} for the manifest")
    digest = _header(headers, "Docker-Content-Digest")
    if digest and DIGEST_RE.fullmatch(digest):
        return digest
    # A HEAD without the header: read the manifest and hash it.
    get_headers = {"Accept": MANIFEST_ACCEPT}
    if authorization:
        get_headers["Authorization"] = authorization
    status, headers, body = fetch(urllib.request.Request(url, headers=get_headers))
    if status != 200 or not body:
        raise WarmupInfraError(f"image {ref}: registry returned no manifest digest")
    return "sha256:" + hashlib.sha256(body).hexdigest()


def _dockerignore(context: Path) -> list[tuple[bool, str]]:
    """``[(negated, pattern)]`` of ``<context>/.dockerignore`` (Docker's simple subset)."""
    try:
        lines = (context / ".dockerignore").read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    rules: list[tuple[bool, str]] = []
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        pattern = line[1:].strip() if negated else line
        pattern = pattern.strip("/")
        pattern = pattern.removeprefix("./")
        if pattern:
            rules.append((negated, pattern))
    return rules


def _ignored(relative: str, rules: Sequence[tuple[bool, str]]) -> bool:
    """The last matching rule wins; a pattern also covers everything under a matched directory."""
    parts = relative.split("/")
    prefixes = ["/".join(parts[:i]) for i in range(1, len(parts) + 1)]
    ignored = False
    for negated, pattern in rules:
        globbed = pattern.replace("**/", "*").replace("/**", "/*") if "**" in pattern else pattern
        if any(fnmatch.fnmatchcase(prefix, globbed) or fnmatch.fnmatchcase(prefix, pattern)
               for prefix in prefixes):
            ignored = not negated
    return ignored


def context_digest(context: Path, dockerfile: Path | None = None) -> str:
    """``sha256:`` of a build context: every kept file's path, permission bits and content, sorted.

    ``.dockerignore`` is honoured; the Dockerfile always counts, ignored or not
    (and wherever it lives), since it decides the build.
    """
    rules = _dockerignore(context)
    digest = hashlib.sha256()
    for directory, dirs, files in os.walk(context):
        dirs.sort()
        for name in sorted(files):
            path = Path(directory) / name
            relative = path.relative_to(context).as_posix()
            if _ignored(relative, rules) and (dockerfile is None or path != dockerfile):
                continue
            _hash_file(digest, relative, path)
    if dockerfile is not None and (not dockerfile.resolve().is_relative_to(context.resolve())
                                   or _ignored(dockerfile.relative_to(context).as_posix(), rules)):
        _hash_file(digest, "\0dockerfile", dockerfile)
    return "sha256:" + digest.hexdigest()


def _hash_file(digest: Any, relative: str, path: Path) -> None:
    digest.update(relative.encode() + b"\0")
    try:
        info = path.lstat()
    except OSError:
        digest.update(b"missing\0")
        return
    if stat.S_ISLNK(info.st_mode):
        digest.update(b"link\0" + os.readlink(path).encode() + b"\0")
        return
    digest.update(f"{stat.S_IMODE(info.st_mode):o}\0".encode())
    try:
        digest.update(path.read_bytes())
    except OSError:
        digest.update(b"unreadable")
    digest.update(b"\0")


# -- the publisher -------------------------------------------------------------------


def _default_publish_name(task_id: str, scope: str, service: str, digest: str) -> str:
    from .agentenv_images import publish_name

    return publish_name(task_id, scope, service, digest)


def _default_restore(spec: ArchiveSpec, workdir: Path) -> OciArchive:
    from .agentenv_images import unpack_archive

    return unpack_archive(spec, workdir)


def _canonical_ref(ref: str) -> str:
    from .agentenv_images import _canonical

    return _canonical(ref)


def _default_layout_digests(layout: Path, digest: str) -> set[str]:
    from .agentenv_images import layout_digests

    return layout_digests(layout, digest)


def _default_build_services(*args: Any, **kwargs: Any) -> dict[str, str]:
    from yeto.rl.harness.harbor.agentenv_compose import build_services

    return build_services(*args, **kwargs)


#: The import context of a registry image. A ``FROM``-only build exports the base
#: layers without ever fetching them, and the gateway's publish step then fails with
#: "wait for copied layer N ... content digest ... not found" (seen on agentenv 0.2.5);
#: one exec-form no-op ``RUN`` makes the builder unpack, so fetch, every base layer.
#: Exec form needs ``true`` in the image, not a shell.
IMPORT_DOCKERFILE = 'FROM {source}\nRUN ["true"]\n'

#: The ``FROM`` of an archive import; the wrapper below binds it to the local layout.
ARCHIVE_CONTEXT = "yeto-archive"
#: ``aenv build --buildctl`` wrapper: ``aenv`` provisions the gateway builder and runs
#: ``<buildctl> --addr ... build ...``; for that build the wrapper lets BuildKit read
#: unpacked layouts from this machine as named build contexts (``FROM`` images).
#: ``aenv`` has no flag for it (0.2.6); ``aenv-buildctl`` (BuildKit) has ``--oci-layout``.
BUILDCTL_WRAPPER = """#!/bin/sh
for arg in "$@"; do
  if [ "$arg" = build ]; then
    exec {buildctl} "$@" {extra}
  fi
done
exec {buildctl} "$@"
"""


def buildctl_contexts_wrapper(buildctl: str, layouts: Mapping[str, Path], contexts: Mapping[str, str]) -> str:
    """:data:`BUILDCTL_WRAPPER` adding the OCI ``layouts`` (``{store: directory}``) and the
    named build ``contexts`` (``{name: source}``, e.g. ``oci-layout://<store>@<digest>``)."""
    extra = [arg for store, layout in layouts.items() for arg in ("--oci-layout", f"{store}={layout}")]
    extra += [arg for name, source in contexts.items() for arg in ("--opt", f"context:{name}={source}")]
    return BUILDCTL_WRAPPER.format(buildctl=shlex.quote(buildctl), extra=" ".join(shlex.quote(a) for a in extra))


def buildctl_wrapper(buildctl: str, layout: Path, digest: str) -> str:
    """The wrapper of an archive import: the image ``digest`` of the OCI ``layout`` as
    :data:`ARCHIVE_CONTEXT`."""
    return buildctl_contexts_wrapper(buildctl, {"yeto": layout},
                                     {ARCHIVE_CONTEXT: f"oci-layout://yeto@{digest}"})


def with_bases(digest: str, bases: Mapping[str, str]) -> str:
    """A build's source digest with the digests of the shipped images it builds from."""
    if not bases:
        return digest
    text = "\n".join([digest] + [f"FROM {name}@{bases[name]}" for name in sorted(bases)])
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


#: What a build's failure says when it went to a registry for an image.
_PULL_RE = re.compile(r"load metadata for|failed to resolve|pull access denied|not found|manifest unknown",
                      re.IGNORECASE)


def shipped_pull(message: str, needs: Sequence[ImageNeed]) -> str | None:
    """The image the task ships that a failed build of ``needs`` tried to pull, if any."""
    if not (_AUTH_RE.search(message) or _PULL_RE.search(message)):
        return None
    from .agentenv_images import familiar_name

    for name in sorted({name for need in needs for name in need.shipped}):
        for spelling in dict.fromkeys((name, familiar_name(name))):
            if re.search(rf"(?<![\w./-]){re.escape(spelling)}(?![\w.-])", message):
                return familiar_name(name)
    return None


def shipped_pull_error(message: str, image: str) -> TaskDefinitionError:
    return TaskDefinitionError(
        "B3", f"{message}\n-> the build pulled {image} from a registry, but that image ships with the task "
              "(its image archive or manifest); prepare hands such a base image to the build only when the "
              f"Dockerfile names it literally or through an ARG with a default. Fix: write `FROM {image}` "
              "(or `ARG BASE=" + image + "` before the first FROM) so it is resolved from the archive.")


def _aenv_ref(name: str) -> str:
    return name if name.startswith(AENV_PREFIX) else AENV_PREFIX + name


def _best_effort(what: str, read: Callable[[], Mapping[str, Any] | None]) -> dict[str, Any] | None:
    """``read()`` as a plain dict; ``None`` (unknown, logged) when it fails: an image whose
    config is unknown is published all the same, its ENTRYPOINT is just not started."""
    try:
        found = read()
    except Exception as exc:  # noqa: BLE001 - best effort
        logger.warning("%s not read: %r", what, exc)
        return None
    return dict(found) if found is not None else None


def classify(message: str, item: str) -> Exception:
    """A failed command's text as infra (retry) or the task's own fault (standard ``item``)."""
    if _GATEWAY_AUTH_RE.search(message):
        return WarmupInfraError(f"gateway credentials: {message}")
    if _AUTH_RE.search(message):
        return WarmupInfraError(f"private registry auth: {message}")
    if _INFRA_RE.search(message):
        return WarmupInfraError(message)
    if _DEFINITE_BUILD_RE.search(message):
        return TaskDefinitionError(item, message)
    return WarmupInfraError(f"build failure not known to be the task's (retried by the next run): {message}")


def build_infra_error(recorded: str | None) -> bool:
    """A recorded ``[B2]``/``[B3]`` error that is a failed build :func:`classify` now takes
    as infra (an earlier yeto took every build failure it could not place as the task's,
    e.g. the gateway's ``HTTP error: 409 Conflict`` when its storage backend timed out):
    ``prepare`` tries such a task again instead of skipping it, and ``problems`` lists it
    as infra. A build that pulled an image the task ships (:func:`shipped_pull_error`)
    stays the task's."""
    text = str(recorded or "")
    m = re.match(r"\[(B2|B3)\] ", text)
    if not m or not _BUILD_FAILED_RE.search(text) or "ships with the task" in text:
        return False
    return isinstance(classify(text[m.end():], m.group(1)), WarmupInfraError)


class Publisher:
    """Publishes tasks' images to one gateway; :meth:`publish` is safe to call from many threads.

    ``aenv`` runs commands (``subprocess.run``'s signature); ``buildctl`` is the
    ``aenv-buildctl`` an archive import hands BuildKit its layout through (default:
    beside ``aenv``, else on ``PATH``);
    ``registry_digest(ref)`` resolves a manifest digest; ``exists(aenv_ref)``
    says whether the gateway already has a name (the gateway has no lookup API:
    without it every image is published, and ``aenv/...`` references are taken
    on trust); ``name`` / ``restore`` / ``layout_digests`` / ``build_services`` are
    :func:`.agentenv_images.publish_name`, :func:`.agentenv_images.unpack_archive`,
    :func:`.agentenv_images.layout_digests` and :func:`..agentenv_compose.build_services`.

    Each published image also carries what is known of its OCI config
    (:attr:`.agentenv_types.Published.config`, :mod:`.agentenv_image_config`): read from
    an archive's layout, a Dockerfile, or ``registry_config(ref, digest)`` for a
    registry image -- by default :func:`.agentenv_image_config.registry_image_config`
    when ``registry_digest`` is the real lookup, and nothing when it is a stand-in (a
    caller that fakes the registry fakes its configs too).
    """

    def __init__(self, gateway: AgentenvGateway, *, aenv: Runner = subprocess.run,
                 registry_digest: Callable[[str], str] = registry_digest,
                 exists: Callable[[str], bool] | None = None,
                 build_services: Callable[..., dict[str, str]] = _default_build_services,
                 name: Callable[[str, str, str, str], str] = _default_publish_name,
                 restore: Callable[[ArchiveSpec, Path], OciArchive] = _default_restore,
                 layout_digests: Callable[[Path, str], set[str]] = _default_layout_digests,
                 registry_config: Callable[[str, str], Mapping[str, Any] | None] | None = None,
                 archive_parallel: int = 1, aenv_binary: str = "aenv", buildctl: str | None = None,
                 planner: str | None = None, env: Mapping[str, str] | None = None) -> None:
        self.gateway = gateway
        self._aenv = aenv
        self._registry_digest = registry_digest
        self._exists = exists
        self._build_services = build_services
        self._name = name
        self._restore = restore
        self._layout_digests = layout_digests
        if registry_config is None:
            from .agentenv_image_config import registry_image_config  # noqa: PLC0415

            real = registry_digest is globals()["registry_digest"]
            registry_config = registry_image_config if real else (lambda ref, digest: None)
        self._registry_config = registry_config
        self._aenv_binary = aenv_binary
        self._buildctl = buildctl
        self._planner = planner
        self._env = dict(os.environ if env is None else env)
        self._imports = threading.BoundedSemaphore(max(1, int(gateway.import_parallel)))
        self._builds = threading.BoundedSemaphore(max(1, int(gateway.build_parallel)))
        self._archives = threading.BoundedSemaphore(max(1, int(archive_parallel)))
        self._config_lock = threading.Lock()
        self._aenv_env: dict[str, str] | None = None
        self._timings: dict[str, dict[str, float]] = {}  # task_id -> seconds by step, until took()
        self._timings_lock = threading.Lock()
        self._step = threading.local()  # the steps dict publish() of this thread adds to

    # -- where a task's publish spent its time --

    def took(self, task_id: str) -> dict[str, float]:
        """The seconds :meth:`publish` of ``task_id`` spent per step, and forgets them.

        ``unpack_s`` / ``import_s`` / ``build_s`` are the work; ``unpack_wait_s`` /
        ``import_wait_s`` / ``build_wait_s`` are the time queueing for
        ``archive_parallel`` / ``import_parallel`` / ``build_parallel``, so a task slow
        only in a ``*_wait_s`` is held back by a limit, not by its own work.  Steps a
        task never reached are absent, a failed publish is timed as far as it got, and
        the dict is handed out once (``prepare`` prints it per task:
        :func:`.agentenv_ops.prepare_gateway`).
        """
        with self._timings_lock:
            return self._timings.pop(task_id, {})

    def _add(self, step: str, seconds: float) -> None:
        steps = getattr(self._step, "steps", None)
        if steps is not None:  # outside publish() (a direct call in a test): not timed
            steps[step] = steps.get(step, 0.0) + seconds

    @contextlib.contextmanager
    def _timed(self, step: str) -> Iterator[None]:
        """Charge the block to ``step`` of this thread's :meth:`publish`."""
        start = time.monotonic()
        try:
            yield
        finally:
            self._add(step, time.monotonic() - start)

    @contextlib.contextmanager
    def _gated(self, gate: threading.BoundedSemaphore, step: str) -> Iterator[None]:
        """Hold ``gate``, charging the wait for it (the queue, not the work) to ``step``."""
        start = time.monotonic()
        with gate:
            self._add(step, time.monotonic() - start)
            yield

    # -- environment of the aenv CLI --

    def aenv_env(self) -> dict[str, str]:
        """The ``aenv`` CLI's environment, pointed at this gateway.

        ``aenv`` reads its URL and key from ``$XDG_CONFIG_HOME/aenv/credentials``
        (``crates/aenv/src/auth.rs``); with the gateway's key in the environment
        a private config directory makes every command talk to this gateway,
        whatever ``aenv auth`` last stored.  Without the key the stored login is used.
        """
        with self._config_lock:
            if self._aenv_env is not None:
                return self._aenv_env
            env = dict(self._env)
            key = env.get(self.gateway.api_key_env)
            if key:
                home = tempfile.mkdtemp(prefix="yeto-aenv-")
                weakref.finalize(self, shutil.rmtree, home, True)
                from yeto.rl.harness.harbor.agentenv_compose import write_aenv_credentials  # noqa: PLC0415

                write_aenv_credentials(home, self.gateway.api_url, key)
                env["XDG_CONFIG_HOME"] = home
            self._aenv_env = env
            return env

    def _run(self, runner: Runner, argv: list[str], *, env: Mapping[str, str] | None,
             timeout: float, what: str, item: str) -> str:
        """``stdout`` of a command; a failure becomes infra or ``item`` by its text."""
        try:
            result = runner(argv, env=None if env is None else dict(env), stdin=subprocess.DEVNULL,
                            capture_output=True, text=True, timeout=timeout, check=False)
        except FileNotFoundError:
            raise WarmupInfraError(f"{what}: `{argv[0]}` is not installed on this machine") from None
        except subprocess.TimeoutExpired:
            raise WarmupInfraError(f"{what}: `{' '.join(argv[:3])}` timed out after {timeout:.0f} s") from None
        if result.returncode != 0:
            tail = ((result.stderr or "") + "\n" + (result.stdout or "")).strip()[-2000:]
            raise classify(f"{what}: `{' '.join(argv[:3])}` failed ({result.returncode}): {tail}", item)
        return result.stdout or ""

    # -- publishing --

    def publish(self, task_id: str, task_dir: Path, needs: list[ImageNeed], workdir: Path, *,
                expected_digests: Mapping[str, str] | None = None) -> dict[str, Published]:
        """``{need_key: Published}`` for every image of one task; the first failure raises.

        ``expected_digests`` (``need_key`` -> ``sha256:``, task.toml's
        ``image_digest``) pins archive images: an archived image none of whose
        index, manifest or config digests is the pin is the task's fault (``B3``).
        """
        task_dir, workdir = Path(task_dir), Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        expected = dict(expected_digests or {})
        published: dict[str, Published] = {}
        restored: dict[ArchiveSpec, OciArchive] = {}  # unpacked layouts, removed at the end
        self._step.steps = steps = {}  # this task's seconds per step, for took()
        try:
            same: dict[tuple[str, str], Published] = {}  # one image used by several services
            for need in needs:
                key = need_key(need.scope, need.service)
                twin = same.get((need.kind, need.ref or "")) if need.kind in (REGISTRY, ARCHIVE) else None
                if twin is not None and expected.get(key) in (None, twin.source_digest):
                    published[key] = twin  # e.g. a target the agent and the separate verifier both run
                    continue
                if need.kind == REGISTRY:
                    published[key] = self._publish_registry(task_id, need, workdir)
                elif need.kind == ARCHIVE:
                    published[key] = self._publish_archive(task_id, need, workdir, restored,
                                                           expected.get(key))
                elif need.kind == DOCKERFILE:
                    published[key] = self._publish_dockerfile(task_id, need, workdir, restored)
                if need.kind in (REGISTRY, ARCHIVE):
                    same[(need.kind, need.ref or "")] = published[key]
            builds = [need for need in needs if need.kind == BUILD]
            if builds:
                published.update(self._publish_builds(task_dir, builds, workdir, restored))
            unknown = [need for need in needs if need.kind not in (REGISTRY, ARCHIVE, DOCKERFILE, BUILD)]
            if unknown:
                raise TaskDefinitionError(
                    "B2", f"services {', '.join(need_key(n.scope, n.service) for n in unknown)}: "
                          f"unknown image source {unknown[0].kind!r}")
        finally:
            for archive in restored.values():
                shutil.rmtree(archive.layout, ignore_errors=True)
            self._step.steps = None
            with self._timings_lock:
                self._timings[task_id] = steps
        return published

    def _publish_registry(self, task_id: str, need: ImageNeed, workdir: Path) -> Published:
        ref = need.ref or ""
        if not ref:
            raise TaskDefinitionError("B2", f"service {need.service}: registry source without a reference")
        if ref.startswith(AENV_PREFIX):
            # Already a gateway image: nothing to publish, but it must be there.
            if self._exists is not None and not self._exists(ref):
                raise TaskDefinitionError(
                    "B2", f"service {need.service}: {ref} is not published on gateway {self.gateway.name}")
            return Published(aenv_ref=ref, source_digest=ref, kind=REGISTRY)
        digest = self._registry_digest(ref)
        target = _aenv_ref(self._name(task_id, need.scope, need.service, digest))
        if not self._known(target):
            source = f"{ref.partition('@')[0]}@{digest}"
            self._import(target, source, workdir, need, item="B2")
        config = _best_effort(f"image config of {ref}", lambda: self._registry_config(ref, digest))
        return Published(aenv_ref=target, source_digest=digest, kind=REGISTRY, config=config)

    def _known(self, aenv_ref: str) -> bool:
        return self._exists is not None and self._exists(aenv_ref)

    def _import(self, target: str, source: str, workdir: Path, need: ImageNeed, *, item: str) -> None:
        """``target`` on the gateway from the registry image ``source`` (one ``FROM`` line)."""
        context = workdir / f"import-{need.scope}-{need.service}"
        context.mkdir(parents=True, exist_ok=True)
        (context / "Dockerfile").write_text(IMPORT_DOCKERFILE.format(source=source), encoding="utf-8")
        argv = [self._aenv_binary, "build", "--image", "--name", target[len(AENV_PREFIX):],
                "--progress", "plain", str(context)]
        with self._gated(self._imports, "import_wait_s"), self._timed("import_s"):
            self._run(self._aenv, argv, env=self.aenv_env(), timeout=IMPORT_TIMEOUT_S,
                      what=f"import {source} as {target}", item=item)

    def _publish_archive(self, task_id: str, need: ImageNeed, workdir: Path,
                         restored: dict[ArchiveSpec, OciArchive], expected: str | None) -> Published:
        if need.archive is None or not need.ref:
            raise TaskDefinitionError("B3", f"service {need.service}: archive source without its image")
        archive = self._restored(need.archive, workdir, restored)
        digest = archive.digests.get(_canonical_ref(need.ref))
        if not digest:
            raise TaskDefinitionError(
                "B3", f"service {need.service}: the archive holds {', '.join(sorted(archive.digests)) or 'no image'}, "
                      f"not {need.ref}")
        if expected and expected not in self._layout_digests(archive.layout, digest):
            raise TaskDefinitionError(
                "B3", f"service {need.service}: archive image {need.ref} is {digest}, but task.toml "
                      f"pins image_digest {expected}")
        target = _aenv_ref(self._name(task_id, need.scope, need.service, digest))
        if not self._known(target):
            self._import_layout(target, archive.layout, digest, workdir, need)
        from .agentenv_image_config import layout_image_config  # noqa: PLC0415

        config = _best_effort(f"image config of {need.ref}", lambda: layout_image_config(Path(archive.layout), digest))
        return Published(aenv_ref=target, source_digest=digest, kind=ARCHIVE, config=config)

    def _restored(self, spec: ArchiveSpec, workdir: Path, restored: dict[ArchiveSpec, OciArchive]) -> OciArchive:
        with self._gated(self._archives, "unpack_wait_s"):
            archive = restored.get(spec)
            if archive is None:
                with self._timed("unpack_s"):  # joining the parts, sha256, untarring the layout
                    archive = self._restore(spec, workdir)
                restored[spec] = archive
        return archive

    def _base_contexts(self, bases: Sequence[BaseImage], workdir: Path,
                       restored: dict[ArchiveSpec, OciArchive]
                       ) -> tuple[dict[str, Path], dict[str, str], dict[str, str]]:
        """``(layouts, contexts, digests)`` handing ``bases`` to a build: ``{store: OCI layout}``,
        ``{name in the Dockerfile: named-context source}`` and ``{name: image digest}``."""
        from .agentenv_images import familiar_name

        layouts: dict[str, Path] = {}
        stores: dict[Path, str] = {}
        contexts: dict[str, str] = {}
        digests: dict[str, str] = {}
        for base in bases:
            name = familiar_name(base.name)
            if name in contexts:
                continue
            if base.archive is not None:
                archive = self._restored(base.archive, workdir, restored)
                digest = archive.digests.get(_canonical_ref(base.name))
                if not digest:
                    raise TaskDefinitionError(
                        "B3", f"base image {base.name}: the archive holds "
                              f"{', '.join(sorted(archive.digests)) or 'no image'}, not it")
                store = stores.setdefault(Path(archive.layout), f"yeto{len(stores)}")
                layouts[store] = Path(archive.layout)
                contexts[name] = f"oci-layout://{store}@{digest}"
            elif base.ref:
                digest = self._registry_digest(base.ref)
                contexts[name] = f"docker-image://{base.ref.partition('@')[0]}@{digest}"
            else:
                continue
            digests[name] = digest
        return layouts, contexts, digests

    def _write_wrapper(self, path: Path, layouts: Mapping[str, Path], contexts: Mapping[str, str]) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(buildctl_contexts_wrapper(self._buildctl_path(), layouts, contexts), encoding="utf-8")
        path.chmod(0o700)
        return path

    def _import_layout(self, target: str, layout: Path, digest: str, workdir: Path, need: ImageNeed) -> None:
        """``target`` on the gateway from the image ``digest`` of the local OCI ``layout``."""
        context = workdir / f"import-{need.scope}-{need.service}"
        context.mkdir(parents=True, exist_ok=True)
        (context / "Dockerfile").write_text(IMPORT_DOCKERFILE.format(source=ARCHIVE_CONTEXT), encoding="utf-8")
        wrapper = workdir / f"buildctl-{need.scope}-{need.service}.sh"
        wrapper.write_text(buildctl_wrapper(self._buildctl_path(), layout, digest), encoding="utf-8")
        wrapper.chmod(0o700)
        argv = [self._aenv_binary, "build", "--image", "--name", target[len(AENV_PREFIX):],
                "--buildctl", str(wrapper), "--progress", "plain", str(context)]
        try:
            with self._gated(self._imports, "import_wait_s"), self._timed("import_s"):
                self._run(self._aenv, argv, env=self.aenv_env(), timeout=IMPORT_TIMEOUT_S,
                          what=f"import {need.ref} from its archive as {target}", item="B3")
        finally:
            wrapper.unlink(missing_ok=True)

    def _buildctl_path(self) -> str:
        """``aenv-buildctl``: the one given, else beside ``aenv``, else on ``PATH``."""
        if self._buildctl:
            return self._buildctl
        path = self.aenv_env().get("PATH")
        aenv = shutil.which(self._aenv_binary, path=path)
        beside = Path(aenv).resolve().parent / BUILDCTL_NAME if aenv else None
        found = str(beside) if beside is not None and beside.is_file() else shutil.which(BUILDCTL_NAME, path=path)
        if not found:
            raise WarmupInfraError(
                f"importing an image archive needs `{BUILDCTL_NAME}` (AgentENV >= 0.2.6) beside "
                f"`{self._aenv_binary}` or on PATH")
        return found

    def _publish_dockerfile(self, task_id: str, need: ImageNeed, workdir: Path,
                            restored: dict[ArchiveSpec, OciArchive]) -> Published:
        if need.context is None:
            raise TaskDefinitionError("B3", f"service {need.service}: Dockerfile source without a path")
        path = Path(need.context)
        context, dockerfile = (path.parent, path) if path.is_file() else (path, path / "Dockerfile")
        if not dockerfile.is_file():
            raise TaskDefinitionError("B3", f"service {need.service}: no Dockerfile at {dockerfile}")
        layouts, contexts, bases = self._base_contexts(need.bases, workdir, restored)
        digest = with_bases(context_digest(context, dockerfile), bases)
        target = _aenv_ref(self._name(task_id, need.scope, need.service, digest))
        if not self._known(target):
            wrapper = workdir / f"buildctl-{need.scope}-{need.service}.sh"
            argv = [self._aenv_binary, "build", "--image", "--name", target[len(AENV_PREFIX):],
                    "-f", str(dockerfile)]
            if contexts:
                argv += ["--buildctl", str(self._write_wrapper(wrapper, layouts, contexts))]
            argv += ["--progress", "plain", str(context)]
            try:
                with self._gated(self._builds, "build_wait_s"), self._timed("build_s"):
                    self._run(self._aenv, argv, env=self.aenv_env(), timeout=IMPORT_TIMEOUT_S,
                              what=f"build {dockerfile} as {target}", item="B3")
            except WarmupInfraError as exc:
                image = shipped_pull(str(exc), [need])
                if image is not None:
                    raise shipped_pull_error(str(exc), image) from None
                raise
            finally:
                wrapper.unlink(missing_ok=True)
        from .agentenv_image_config import dockerfile_image_config  # noqa: PLC0415

        config = _best_effort(f"image config of {dockerfile}", lambda: dockerfile_image_config(
            dockerfile.read_text(encoding="utf-8", errors="replace"),
            base=lambda ref: self._base_config(ref, need.bases, workdir, restored)))
        return Published(aenv_ref=target, source_digest=digest, kind=DOCKERFILE, config=config)

    def _base_config(self, ref: str, bases: Sequence[BaseImage], workdir: Path,
                     restored: dict[ArchiveSpec, OciArchive]) -> Mapping[str, Any] | None:
        """The config of the image a Dockerfile builds ``FROM``: one the task ships (its
        archive's layout, or the registry reference its manifest maps it to), else the
        registry's."""
        from .agentenv_image_config import layout_image_config  # noqa: PLC0415
        from .agentenv_images import familiar_name  # noqa: PLC0415

        name = familiar_name(ref)
        shipped = next((b for b in bases if familiar_name(b.name) == name), None)
        if shipped is not None and shipped.archive is not None:
            archive = self._restored(shipped.archive, workdir, restored)
            digest = archive.digests.get(_canonical_ref(shipped.name))
            return layout_image_config(Path(archive.layout), digest) if digest else None
        source = shipped.ref if shipped is not None and shipped.ref else ref
        return self._registry_config(source, self._registry_digest(source))

    def _publish_builds(self, task_dir: Path, needs: list[ImageNeed], workdir: Path,
                        restored: dict[ArchiveSpec, OciArchive]) -> dict[str, Published]:
        """``build:`` services, one ``aenv compose build`` per Compose file (it builds them all);
        the shipped base images of every service of the file go to each of its builds."""
        from yeto.rl.harness.harbor import agentenv_compose as compose

        from .agentenv_images import familiar_name

        by_file: dict[Path, list[ImageNeed]] = {}
        for need in needs:
            if need.compose_file is None:
                raise TaskDefinitionError("B3", f"service {need.service}: build source without its Compose file")
            by_file.setdefault(Path(need.compose_file), []).append(need)
        published: dict[str, Published] = {}
        for compose_path, group in by_file.items():
            verifier = compose_path.parent.name == "tests"
            toml_dir = compose_path.parent.parent
            layouts, contexts, bases = self._base_contexts(
                [base for need in group for base in need.bases], workdir, restored)
            extra: dict[str, Any] = {}
            wrapper = workdir / f"buildctl-{compose_path.parent.name}-compose.sh"
            if contexts:
                extra = {"buildctl": str(self._write_wrapper(wrapper, layouts, contexts)),
                         "contexts": "\n".join(f"{name}@{bases[name]}" for name in sorted(bases))}
            try:
                # As plan_compose does: Harbor-only services dropped, main given its image.
                document, changed = compose._prepare_document(
                    compose_path, compose._declared_main_image(toml_dir, verifier=verifier))
                planner = self._planner or compose._locate_planner(None)
                planner_file = compose._write_document(document) if changed else compose_path
                try:
                    with self._gated(self._builds, "build_wait_s"), self._timed("build_s"):
                        images = self._build_services(
                            planner, planner_file, compose_path, compose._stem(task_dir),
                            self.aenv_env(), runner=self._aenv, aenv=self._aenv_binary, **extra)
                finally:
                    if planner_file != compose_path:
                        planner_file.unlink(missing_ok=True)
            except compose.ComposeDefinitionError as exc:
                raise TaskDefinitionError("B3", str(exc)) from None
            except compose.ComposeInfraError as exc:
                text = str(exc)
                if "`aenv compose build` failed" in text:
                    image = shipped_pull(text, group)
                    if image is not None:
                        raise shipped_pull_error(text, image) from None
                    raise classify(text, "B3") from None
                raise WarmupInfraError(text) from None
            finally:
                wrapper.unlink(missing_ok=True)
            for need in group:
                image = images.get(need.service)
                if not image:
                    raise TaskDefinitionError(
                        "B3", f"service {need.service}: `aenv compose build` published no image for it")
                own = {name: bases[name] for name in (familiar_name(b.name) for b in need.bases) if name in bases}
                digest = (with_bases(context_digest(Path(need.context)), own)
                          if need.context and Path(need.context).is_dir() else image)
                published[need_key(need.scope, need.service)] = Published(
                    aenv_ref=image, source_digest=digest, kind=BUILD)
        return published
