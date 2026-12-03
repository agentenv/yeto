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

Imports, builds and local archive work are throttled separately (the gateway's
``import_parallel`` and ``build_parallel``, ``archive_parallel`` here), across
every thread calling :meth:`Publisher.publish`.  A task's own definition faults
raise :class:`TaskDefinitionError` (standard items ``B2``/``B3``); registry,
network and gateway failures raise :class:`WarmupInfraError` (retried next run).
"""

from __future__ import annotations

import base64
import fnmatch
import hashlib
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
import weakref
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .agentenv_types import (
    ARCHIVE,
    BUILD,
    DOCKERFILE,
    REGISTRY,
    ArchiveSpec,
    ImageNeed,
    Published,
    TaskDefinitionError,
    WarmupInfraError,
    need_key,
)

if TYPE_CHECKING:
    from .agentenv_images import OciArchive
    from .envs import AgentenvGateway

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
    r"(?:http|status|code)[ :]*(?:429|5\d\d)\b",
    re.IGNORECASE)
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


def _urllib_http(request: urllib.request.Request, timeout: float) -> tuple[int, Mapping[str, str], bytes]:
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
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
            authorization = f"Bearer {token}"
            status, headers, body = manifest(authorization)
        elif scheme_name == "basic" and credentials:
            authorization = "Basic " + base64.b64encode(
                f"{credentials[0]}:{credentials[1]}".encode()).decode()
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
#: the unpacked layout from this machine as the ``FROM`` image.  ``aenv`` has no flag
#: for it (0.2.6); ``aenv-buildctl`` (BuildKit) has ``--oci-layout``.
BUILDCTL_WRAPPER = """#!/bin/sh
for arg in "$@"; do
  if [ "$arg" = build ]; then
    exec {buildctl} "$@" --oci-layout {store}={layout} --opt {context}
  fi
done
exec {buildctl} "$@"
"""


def buildctl_wrapper(buildctl: str, layout: Path, digest: str) -> str:
    """:data:`BUILDCTL_WRAPPER` for the image ``digest`` of the OCI ``layout``."""
    return BUILDCTL_WRAPPER.format(
        buildctl=shlex.quote(buildctl), store="yeto", layout=shlex.quote(str(layout)),
        context=shlex.quote(f"context:{ARCHIVE_CONTEXT}=oci-layout://yeto@{digest}"))


def _aenv_ref(name: str) -> str:
    return name if name.startswith(AENV_PREFIX) else AENV_PREFIX + name


def classify(message: str, item: str) -> Exception:
    """A failed command's text as infra (retry) or the task's own fault (standard ``item``)."""
    if _GATEWAY_AUTH_RE.search(message):
        return WarmupInfraError(f"gateway credentials: {message}")
    if _AUTH_RE.search(message):
        return WarmupInfraError(f"private registry auth: {message}")
    if _INFRA_RE.search(message):
        return WarmupInfraError(message)
    return TaskDefinitionError(item, message)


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
    """

    def __init__(self, gateway: AgentenvGateway, *, aenv: Runner = subprocess.run,
                 registry_digest: Callable[[str], str] = registry_digest,
                 exists: Callable[[str], bool] | None = None,
                 build_services: Callable[..., dict[str, str]] = _default_build_services,
                 name: Callable[[str, str, str, str], str] = _default_publish_name,
                 restore: Callable[[ArchiveSpec, Path], OciArchive] = _default_restore,
                 layout_digests: Callable[[Path, str], set[str]] = _default_layout_digests,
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
        self._aenv_binary = aenv_binary
        self._buildctl = buildctl
        self._planner = planner
        self._env = dict(os.environ if env is None else env)
        self._imports = threading.BoundedSemaphore(max(1, int(gateway.import_parallel)))
        self._builds = threading.BoundedSemaphore(max(1, int(gateway.build_parallel)))
        self._archives = threading.BoundedSemaphore(max(1, int(archive_parallel)))
        self._config_lock = threading.Lock()
        self._aenv_env: dict[str, str] | None = None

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
                credentials = Path(home) / "aenv" / "credentials"
                credentials.parent.mkdir(parents=True)
                credentials.touch(mode=0o600)
                credentials.write_text(
                    f"url = {json.dumps(self.gateway.api_url)}\napi_key = {json.dumps(key)}\n",
                    encoding="utf-8")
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
                    published[key] = self._publish_dockerfile(task_id, need)
                if need.kind in (REGISTRY, ARCHIVE):
                    same[(need.kind, need.ref or "")] = published[key]
            builds = [need for need in needs if need.kind == BUILD]
            if builds:
                published.update(self._publish_builds(task_dir, builds))
            unknown = [need for need in needs if need.kind not in (REGISTRY, ARCHIVE, DOCKERFILE, BUILD)]
            if unknown:
                raise TaskDefinitionError(
                    "B2", f"services {', '.join(need_key(n.scope, n.service) for n in unknown)}: "
                          f"unknown image source {unknown[0].kind!r}")
        finally:
            for archive in restored.values():
                shutil.rmtree(archive.layout, ignore_errors=True)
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
        return Published(aenv_ref=target, source_digest=digest, kind=REGISTRY)

    def _known(self, aenv_ref: str) -> bool:
        return self._exists is not None and self._exists(aenv_ref)

    def _import(self, target: str, source: str, workdir: Path, need: ImageNeed, *, item: str) -> None:
        """``target`` on the gateway from the registry image ``source`` (one ``FROM`` line)."""
        context = workdir / f"import-{need.scope}-{need.service}"
        context.mkdir(parents=True, exist_ok=True)
        (context / "Dockerfile").write_text(IMPORT_DOCKERFILE.format(source=source), encoding="utf-8")
        argv = [self._aenv_binary, "build", "--image", "--name", target[len(AENV_PREFIX):],
                "--progress", "plain", str(context)]
        with self._imports:
            self._run(self._aenv, argv, env=self.aenv_env(), timeout=IMPORT_TIMEOUT_S,
                      what=f"import {source} as {target}", item=item)

    def _publish_archive(self, task_id: str, need: ImageNeed, workdir: Path,
                         restored: dict[ArchiveSpec, OciArchive], expected: str | None) -> Published:
        if need.archive is None or not need.ref:
            raise TaskDefinitionError("B3", f"service {need.service}: archive source without its image")
        with self._archives:
            archive = restored.get(need.archive)
            if archive is None:
                archive = self._restore(need.archive, workdir)
                restored[need.archive] = archive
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
        return Published(aenv_ref=target, source_digest=digest, kind=ARCHIVE)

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
            with self._imports:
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

    def _publish_dockerfile(self, task_id: str, need: ImageNeed) -> Published:
        if need.context is None:
            raise TaskDefinitionError("B3", f"service {need.service}: Dockerfile source without a path")
        path = Path(need.context)
        context, dockerfile = (path.parent, path) if path.is_file() else (path, path / "Dockerfile")
        if not dockerfile.is_file():
            raise TaskDefinitionError("B3", f"service {need.service}: no Dockerfile at {dockerfile}")
        digest = context_digest(context, dockerfile)
        target = _aenv_ref(self._name(task_id, need.scope, need.service, digest))
        if not self._known(target):
            argv = [self._aenv_binary, "build", "--image", "--name", target[len(AENV_PREFIX):],
                    "-f", str(dockerfile), "--progress", "plain", str(context)]
            with self._builds:
                self._run(self._aenv, argv, env=self.aenv_env(), timeout=IMPORT_TIMEOUT_S,
                          what=f"build {dockerfile} as {target}", item="B3")
        return Published(aenv_ref=target, source_digest=digest, kind=DOCKERFILE)

    def _publish_builds(self, task_dir: Path, needs: list[ImageNeed]) -> dict[str, Published]:
        """``build:`` services, one ``aenv compose build`` per Compose file (it builds them all)."""
        from yeto.rl.harness.harbor import agentenv_compose as compose

        by_file: dict[Path, list[ImageNeed]] = {}
        for need in needs:
            if need.compose_file is None:
                raise TaskDefinitionError("B3", f"service {need.service}: build source without its Compose file")
            by_file.setdefault(Path(need.compose_file), []).append(need)
        published: dict[str, Published] = {}
        for compose_path, group in by_file.items():
            verifier = compose_path.parent.name == "tests"
            toml_dir = compose_path.parent.parent
            try:
                # As plan_compose does: Harbor-only services dropped, main given its image.
                document, changed = compose._prepare_document(
                    compose_path, compose._declared_main_image(toml_dir, verifier=verifier))
                planner = self._planner or compose._locate_planner(None)
                planner_file = compose._write_document(document) if changed else compose_path
                try:
                    with self._builds:
                        images = self._build_services(
                            planner, planner_file, compose_path, compose._stem(task_dir),
                            self.aenv_env(), runner=self._aenv, aenv=self._aenv_binary)
                finally:
                    if planner_file != compose_path:
                        planner_file.unlink(missing_ok=True)
            except compose.ComposeDefinitionError as exc:
                raise TaskDefinitionError("B3", str(exc)) from None
            except compose.ComposeInfraError as exc:
                text = str(exc)
                if "`aenv compose build` failed" in text:
                    raise classify(text, "B3") from None
                raise WarmupInfraError(text) from None
            for need in group:
                image = images.get(need.service)
                if not image:
                    raise TaskDefinitionError(
                        "B3", f"service {need.service}: `aenv compose build` published no image for it")
                digest = (context_digest(Path(need.context)) if need.context and Path(need.context).is_dir()
                          else image)
                published[need_key(need.scope, need.service)] = Published(
                    aenv_ref=image, source_digest=digest, kind=BUILD)
        return published
