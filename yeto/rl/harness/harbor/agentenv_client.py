"""Thin client for AgentENV (E2B-compatible) microVM sandboxes, plus the
account-quota guard.

AgentENV is a self-hosted sandbox platform (firecracker microVMs) whose
control plane speaks the E2B REST API, so the official E2B Python SDK (``e2b``,
pinned ``>=2.12``; developed against 2.64.0) drives it unchanged once the
gateway endpoint and API key are set.  Unlike boat (a VM that then runs
Docker), an AgentENV microVM *is* the task environment: exec and file transfer
land directly in the guest, with no ``docker exec`` / ``docker cp`` layer.

``AgentenvClient`` is the narrow, synchronous surface the provider needs.
:class:`SdkAgentenvClient` implements it on the SDK (calls run in a worker
thread); CPU tests pass a fake.  The SDK is imported lazily so the yeto core
never depends on it.

Endpoints are converged onto the client constructor (``api_url`` /
``sandbox_url`` / ``api_key`` / ``request_timeout``) rather than process-global
``E2B_*`` env vars, because ``E2B_API_URL`` / ``E2B_SANDBOX_URL`` are deprecated
in the SDK and this keeps the future migration to one place.  Credentials come
from ``AGENTENV_API_KEY`` (or ``E2B_API_KEY``); the key is never logged.

Dependency note: ``e2b>=2.12`` needs ``python>=3.10`` (``>=2.56`` needs 3.11);
a ``python3.9`` env only gets ``e2b<=2.10.2``, below the miles floor.  Pin
``e2b>=2.12`` in the agentenv deploy env (yeto runs on 3.13).
"""

from __future__ import annotations

import asyncio
import collections
import json
import logging
import os
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from yeto.rl.agentic.loop_local import LoopLocal

from . import breaker_settings

# ``command_status`` waits at most this long for a background command (the SDK's
# ``CommandHandle.wait`` runs in a daemon thread of its own), then answers
# ``running=True``: no caller thread is ever held by a stream that never ends.
COMMAND_WAIT_SLICE_S = 30.0
# while a command runs, whether its microVM still exists is asked at most this often
# (``Sandbox.get_info``); gone: the status call raises instead of waiting for ever
SANDBOX_PROBE_INTERVAL_S = 120.0

API_KEY_ENV = "AGENTENV_API_KEY"
SDK_API_KEY_ENV = "E2B_API_KEY"  # the SDK's own name; accepted as a fallback
API_URL_ENV = "AGENTENV_API_URL"
SDK_API_URL_ENV = "E2B_API_URL"
SANDBOX_URL_ENV = "AGENTENV_SANDBOX_URL"
SDK_SANDBOX_URL_ENV = "E2B_SANDBOX_URL"
# "1": build microVMs from raw OCI images via the control plane /sandboxes-cold
# REST (the SDK has no cold-start method); default is prebuilt templates.
COLD_START_ENV = "YETO_AGENTENV_COLD_START"
#: What ``/sandboxes`` takes as ``templateID`` (AgentENV: "snapshot alias only supports
#: ASCII letters, digits, hyphens, and underscores"); anything else is an image.
TEMPLATE_ALIAS_RE = re.compile(r"[A-Za-z0-9_-]+")
REQUEST_TIMEOUT_ENV = "YETO_AGENTENV_REQUEST_TIMEOUT_S"
# Cold-start root disk (sparse). Task images converted to overlaybd can report a
# base virtual size of 64 GiB; the gateway's default diskSizeMB (8 GiB) is then
# refused ("smaller than base virtual size; shrinking is disabled"). 64 GiB is the
# smallest size those images take, and the size a single-node AgentENV accepts:
# 131072 (128 GiB) was refused there while 65536 cold-started (root disk 63G).
# The control plane reports no maximum, so a larger value is the operator's choice
# (YETO_AGENTENV_DISK_SIZE_MB) and a refused create says so (cold_start_hint).
DISK_SIZE_MB_ENV = "YETO_AGENTENV_DISK_SIZE_MB"
DEFAULT_DISK_SIZE_MB = 65536
# Secure sandboxes (the default): AgentENV returns an ``envdAccessToken`` and envd
# (exec/files) refuses requests without it in ``X-Access-Token``.  Without
# secure mode anyone who can reach the gateway can run commands in the microVM.
# "1" opts out explicitly (e.g. a gateway too old to issue tokens).
INSECURE_ENV = "YETO_AGENTENV_INSECURE"
ENVD_TOKEN_HEADER = "X-Access-Token"

# Account caps.  AgentENV has no published fixed cap (TODO(verify on hardware):
# confirm the cluster's real concurrency/rate limits and tune these defaults;
# miles ran 16 concurrent creates on one 64-microVM node).
MAX_ACTIVE_SANDBOXES = 64
MAX_STARTS_PER_MINUTE = 60
# The defaults of harness.sandbox_caps.agentenv_* (.breaker_settings); the env names are its aliases.
MAX_ACTIVE_ENV = "YETO_AGENTENV_MAX_ACTIVE"
MAX_STARTS_ENV = "YETO_AGENTENV_STARTS_PER_MINUTE"
MAX_STARTS_HOUR_ENV = "YETO_AGENTENV_STARTS_PER_HOUR"  # unset = not held here

DEFAULT_TTL_S = 3 * 3600
DEFAULT_REQUEST_TIMEOUT_S = 120.0  # cold creates take tens of seconds
# AgentENV REST allows a fork fan-out of 1-100; the SDK caps it at 20.  Take
# the stricter bound.  TODO(verify on hardware): the real per-call limit.
MAX_FORK_COUNT = 20
# ``GET /nodes`` (the worker count a missing-image refusal is read against): its timeout
# and how long one answer is kept
NODES_TIMEOUT_S = 10.0
NODES_CACHE_S = 60.0
# AgentENV ``/sandboxes-cold`` accepts at most this many ``attachedDrives``.
MAX_EXTRA_DRIVES = 24


# How much of a refused call's gateway text goes into the error (after redaction).
GATEWAY_TEXT_MAX = 300


def _body_text(response) -> str:
    """The response text for keyword matching (:func:`cold_start_hint`, :func:`is_missing_image`)."""
    try:
        return str(response.text or "")[:4000]
    except Exception:  # noqa: BLE001  the hint is best effort
        return ""


def mask_secrets(text: str, secrets: Sequence[str]) -> str:
    """``text`` with every value of ``secrets`` (4+ characters) replaced by ``***``."""
    for secret in sorted({s for s in secrets if isinstance(s, str) and len(s) >= 4}, key=len, reverse=True):
        text = text.replace(secret, "***")
    return text


def gateway_message(text: str, *, secrets: Sequence[str] = ()) -> str:
    """The gateway's own error text, fit for an exception message: the ``message`` of a
    JSON error body (else the raw text), with every value in ``secrets`` (the request's
    env values, the key) masked, then redacted and cut to :data:`GATEWAY_TEXT_MAX`
    (:func:`yeto.rl.engine.init_from_release.redact_detail`: no URL path or query).
    A gateway may echo request fields, so nothing unmasked from the request goes out."""
    message = text
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if isinstance(data, dict) and isinstance(data.get("message"), str):
        message = data["message"]
    message = mask_secrets(message, secrets)
    try:
        from yeto.rl.engine.init_from_release import redact_detail  # noqa: PLC0415

        return redact_detail(message, limit=GATEWAY_TEXT_MAX)
    except Exception:  # noqa: BLE001 - fall back to a plain cut
        message = " ".join(message.split())
        return message if len(message) <= GATEWAY_TEXT_MAX else message[:GATEWAY_TEXT_MAX - 3] + "..."


def _bare_tag(image: str) -> str:
    """``aenv/<name>:<tag>`` -> ``<name>:<tag>``: the gateway names an AgentENV
    published image by its tag (``image tag 'aenv-compose:<fp>' was not found``,
    agentenv ``src/image/resolver.rs``) while a create sends the ``aenv/`` reference."""
    return image.removeprefix("aenv/")


def text_names_missing_image(text: str, image: str) -> bool:
    """Whether ``text`` says ``image`` (with or without the ``aenv/`` prefix) was not
    found. The tag must stand alone: ``aenv-compose:ab`` does not match a message
    about ``aenv-compose:abc``."""
    bare = _bare_tag(image)
    if not bare or "was not found" not in text.lower():
        return False
    pattern = rf"(?<![\w./:@-])(?:aenv/)?{re.escape(bare)}(?![\w/:@-]|\.\w)"
    return re.search(pattern, text) is not None


# AgentENV's refusal of a create whose image the node that took it has not got, whichever
# image it names (src/image/resolver.rs): by tag ``image tag '<name:tag>' was not found``,
# by digest ``published OverlayBD image 'sha256:...' was not found``.
_ANY_MISSING_IMAGE_RE = re.compile(r"\bimage (?:tag )?\S+ was not found", re.IGNORECASE)
# Where AgentENV documents the shared repository of a multi-node deployment (v0.2.5).
SHARED_REPOSITORY_DOCS = ("AgentENV docs/src/deployment/static-multi-node.md and "
                          "docs/src/concepts/sandboxes/starting.md")
SHARED_REPOSITORY_FIX = (
    "every AgentENV worker node behind one scheduler must use the same snapshot repository: on each node "
    "set [snapshot] repository_backend = \"oss\" with [backend.oss] pointing at the same S3-compatible bucket, "
    "or repository_backend = \"posix_fs\" with [backend.posix_fs] snapshot_store on a file system all nodes "
    f"mount ({SHARED_REPOSITORY_DOCS}); without it an image published on one node is not found on the "
    "others and the scheduler places creates without looking where images are. "
    "`yeto sandbox doctor --gateway NAME` checks it")


def text_names_any_missing_image(text: str) -> bool:
    """Whether ``text`` is AgentENV saying some image was not found (by tag or by digest)."""
    return _ANY_MISSING_IMAGE_RE.search(text or "") is not None


def multi_node_missing_image_hint(nodes: int) -> str:
    """The hint of a create refused for a missing image by a gateway with ``nodes`` (> 1) workers."""
    return (f" (the gateway has {nodes} worker nodes and the node that took this create has not got the image; "
            f"if `yeto sandbox prepare` published it, {SHARED_REPOSITORY_FIX})")


def cold_start_hint(status: int, text: str, body: dict[str, object]) -> str:
    """What to change after a refused cold start, unless the refusal is about the key
    or the quota: build a missing image, or the disk size the create asked for and the
    variable that sets it. The gateway's text picks the hint; the error carries a
    redacted copy of it (:func:`gateway_message`)."""
    if status in (401, 403, 402, 429):
        return ""
    # A drive's image is built lazily on the node, so "not found" there means the
    # image was never published, not that the node is broken.
    low = text.lower()
    image = body.get("image")
    if isinstance(image, str) and text_names_missing_image(text, image):
        return (f" (image {image} was not found: build it with `aenv build --image`)")
    for drive in body.get("attachedDrives") or ():
        image = (drive.get("source") or {}).get("image") if isinstance(drive, dict) else None
        if isinstance(image, str) and text_names_missing_image(text, image):
            return (f" (drive image {image} is not on the node: build it with `aenv build --image` "
                    "or pin it by digest)")
    disk = body.get("diskSizeMB")
    if "base virtual size" in low or "shrink" in low:
        return (f" (the gateway says diskSizeMB {disk} is below the image's base size: raise {DISK_SIZE_MB_ENV}, "
                "e.g. 65536 for an overlaybd image that reports 64 GiB)")
    return (f" (the create asked for diskSizeMB {disk}: a node with less free block space refuses it; set "
            f"{DISK_SIZE_MB_ENV} lower, no lower than the task image's base size, 65536 for overlaybd images "
            "of 64 GiB)")


class AgentenvError(RuntimeError):
    """An AgentENV API call failed; Harbor reports it as the trial exception (ABORTED).

    A refused REST call keeps its HTTP ``status`` and the gateway's error text
    (``gateway_text``: up to 4000 characters with the key and the request's env
    values masked, for matching only) so callers can judge the refusal
    structurally (:meth:`missing_image`).
    """

    def __init__(self, *args: object, status: int | None = None, gateway_text: str = "") -> None:
        super().__init__(*args)
        self.status = status
        self.gateway_text = gateway_text

    def missing_image(self, image: str) -> bool:
        """Whether the gateway refused because ``image`` (``aenv/<name>:<tag>`` or
        ``<name>:<tag>``) is not published."""
        return text_names_missing_image(self.gateway_text or str(self), image)


class AgentenvQuotaError(AgentenvError):
    """The account limit refused a create / fork (rate limited) after the retries."""


class AgentenvUnreachable(AgentenvError):
    """A control-plane call (create, connect, set_network, set_ttl, fork, delete, list)
    got no answer from the gateway: a transport failure (refused or reset connection,
    unreachable network or host, DNS, a timeout) or 502 / 503 / 504 from a proxy in
    front of it (:func:`unreachable_error`). It says nothing about the task or the
    trial, and Harbor records its class name, so a sampler tells it apart by name
    (``agentic_round.gateway_unreachable``) even after the policy ran."""


class AgentenvImageNotOnNode(AgentenvError):
    """A create refused because its image was not found (:func:`text_names_any_missing_image`)
    by a gateway with more than one worker node: the nodes do not share one snapshot
    repository (:data:`SHARED_REPOSITORY_FIX`), so the image is on some nodes and not on the
    one the scheduler picked. An infrastructure failure, never the task's: another create
    may land on a node that has the image. A single-node gateway raises :class:`AgentenvError`
    for the same text (the image was never published there)."""


# a proxy in front of the gateway answering that the gateway is down (a 500 is the gateway answering)
UNREACHABLE_STATUSES = frozenset({502, 503, 504})
# transport failures by class name (any class in the MRO): httpx, urllib, socket and the
# builtin OSError family, so a stand-in SDK or a wrapped error is judged the same way
_TRANSPORT_NAMES = frozenset({
    "TransportError", "TimeoutException", "ConnectError", "ConnectTimeout", "ReadTimeout", "WriteTimeout",
    "PoolTimeout", "NetworkError", "ReadError", "WriteError", "CloseError", "ProxyError",
    "RemoteProtocolError", "URLError", "gaierror", "herror", "ConnectionError", "ConnectionRefusedError",
    "ConnectionResetError", "ConnectionAbortedError", "BrokenPipeError", "TimeoutError", "timeout"})


_SDK_STATUS_RE = re.compile(r"\s*(\d{3})\b")


def unreachable_error(exc: BaseException | None) -> bool:
    """``exc`` (or an error it was raised from) is the gateway not answering: an
    :class:`AgentenvUnreachable`, a refused REST call with status 502 / 503 / 504, or a
    transport failure (:data:`_TRANSPORT_NAMES`). An HTTP answer of any other status is
    the gateway answering, not this."""
    seen = 0
    while exc is not None and seen < 8:
        seen += 1
        if isinstance(exc, AgentenvUnreachable):
            return True
        status = getattr(exc, "status", None)
        if status is None:
            status = getattr(getattr(exc, "response", None), "status_code", None)
        names = {cls.__name__ for cls in type(exc).__mro__}
        if "HTTPError" in names and isinstance(getattr(exc, "code", None), int):
            status = exc.code  # urllib's HTTPError is an URLError (an OSError) with an answer
            names.discard("URLError")
        if status is None and "SandboxException" in names:  # the e2b SDK: "<status>: <text>"
            head = _SDK_STATUS_RE.match(str(exc))
            status = int(head.group(1)) if head else None
        if isinstance(status, int):
            if status in UNREACHABLE_STATUSES:
                return True
        elif names & _TRANSPORT_NAMES:
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def call_error(op: str, exc: BaseException) -> AgentenvError:
    """The :class:`AgentenvError` for control-plane call ``op`` that raised ``exc``:
    :class:`AgentenvUnreachable` when the gateway did not answer (:func:`unreachable_error`),
    :class:`AgentenvQuotaError` for a rate limit, else :class:`AgentenvError`. The
    message is the same in every case (``agentenv <op> failed: <class>: <detail>``)."""
    if unreachable_error(exc):
        cls: type[AgentenvError] = AgentenvUnreachable
    elif "RateLimit" in type(exc).__name__:
        cls = AgentenvQuotaError
    else:
        cls = AgentenvError
    return cls(f"agentenv {op} failed: {_error_text(exc)}")


def _status_error(status: int) -> type[AgentenvError]:
    """The error class of a control-plane call refused with HTTP ``status``."""
    if status in (402, 429):
        return AgentenvQuotaError
    return AgentenvUnreachable if status in UNREACHABLE_STATUSES else AgentenvError


def is_missing_image(error: BaseException, image: str) -> bool:
    """Whether ``error`` says ``image`` was not found (``aenv/`` prefix optional on
    either side). An :class:`AgentenvError` is judged on the gateway's own text; any
    other exception on its message."""
    if isinstance(error, AgentenvError):
        return error.missing_image(image)
    return text_names_missing_image(str(error), image)


@dataclass(frozen=True)
class CommandStatus:
    running: bool
    exit_code: int | None
    stdout: str
    stderr: str


class AgentenvClient(Protocol):
    """Synchronous AgentENV operations used by :class:`~.agentenv_sandbox.AgentenvSandbox`.

    Commands run in the background (the guest keeps a handle) so a cancelled or
    timed-out exec is stopped remotely with ``handle.kill()`` -- cancelling the
    coroutine alone does not stop the guest process (E2B semantics).
    """

    def create(self, *, template: str, ttl_seconds: int, metadata: dict[str, str] | None,
               env: dict[str, str] | None, idempotency_key: str,
               cpus: int | None = None, memory_mb: int | None = None,
               disk_size_mb: int | None = None,
               drives: Sequence[dict[str, Any]] | None = None, prebaked: bool | None = None) -> str: ...
    def set_network(self, sandbox_id: str, *, allow_internet_access: bool,
                    allow_out: Sequence[str] = (), deny_out: Sequence[str] = ()) -> None: ...
    def fork(self, sandbox_id: str, count: int, *, ttl_seconds: int) -> list[str]: ...
    def start_command(self, sandbox_id: str, command: str, *, cwd: str | None,
                      env: dict[str, str] | None, user: str | int | None,
                      shell: Sequence[str] | None = None) -> int: ...
    def command_status(self, sandbox_id: str, process_id: int) -> CommandStatus: ...
    def stop_command(self, sandbox_id: str, process_id: int) -> None: ...
    def put_file(self, sandbox_id: str, path: str, data: bytes, *, user: str | int | None) -> None: ...
    def get_file(self, sandbox_id: str, path: str, *, user: str | int | None) -> bytes: ...
    def usage_seconds(self, sandbox_id: str) -> float | None: ...
    def set_ttl(self, sandbox_id: str, ttl_seconds: int) -> None: ...
    def delete(self, sandbox_id: str) -> None: ...
    # Optional on fakes: metadata-based orphan cleanup (there is no create name=)
    # def list_sandboxes(self, metadata: dict[str, str]) -> list[agentenv_labels.Listed]


API_KEY_FILE_ENV = "AGENTENV_API_KEY_FILE"  # a 0600 file: AGENTENV_API_KEY=... (env-file) or the bare key


def key_from_text(text: str) -> str | None:
    """The key in an env-file (``AGENTENV_API_KEY=`` / ``E2B_API_KEY=``, ``export`` and quotes
    allowed) or a file holding only the key; None when there is none. Never logged."""
    bare: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        name, sep, value = line.partition("=")
        if sep:
            if name.strip() in (API_KEY_ENV, SDK_API_KEY_ENV):
                value = value.strip().strip("'\"")
                if value:
                    return value
            continue
        bare.append(line)
    return bare[0] if len(bare) == 1 and " " not in bare[0] else None


def load_token(environ: dict[str, str] | None = None) -> str:
    env = os.environ if environ is None else environ
    token = env.get(API_KEY_ENV) or env.get(SDK_API_KEY_ENV)
    if not token and (path := env.get(API_KEY_FILE_ENV, "").strip()):
        try:
            token = key_from_text(open(path).read())
        except OSError as error:
            raise AgentenvError(f"{API_KEY_FILE_ENV}={path}: {type(error).__name__}") from None
        if not token:
            raise AgentenvError(f"{API_KEY_FILE_ENV}={path} holds no {API_KEY_ENV}= line or bare key")
    if not token:
        raise AgentenvError(f"no {API_KEY_ENV} (or {SDK_API_KEY_ENV}, {API_KEY_FILE_ENV}) in the environment")
    return token


def _env_url(primary: str, fallback: str) -> str | None:
    return (os.environ.get(primary) or os.environ.get(fallback) or "").strip() or None


def _check_sizes(cpus: int | None, memory_mb: int | None) -> None:
    if cpus is not None and cpus <= 0:
        raise AgentenvError(f"agentenv create needs cpus > 0, got {cpus}")
    if memory_mb is not None and memory_mb <= 0:
        raise AgentenvError(f"agentenv create needs memory_mb > 0, got {memory_mb}")


def _sdk_user(user: str | int | None) -> str | None:
    """Map a resolved user onto the E2B ``user`` argument (``None`` = image default).

    E2B 2.64 takes ``user`` as an optional string; ``None`` lets envd pick the
    image's default user.  Treat ``root``/``0`` as ``"root"`` and any other
    explicit value as ``"user"``.  TODO(verify on hardware): a numeric uid or a
    non-root/user name cannot be passed through to E2B.
    """
    if user is None:
        return None
    if isinstance(user, int):
        return "root" if user == 0 else "user"
    return "root" if user == "root" else "user"


class SdkAgentenvClient:
    """:class:`AgentenvClient` on the ``e2b`` SDK, pointed at an AgentENV gateway.

    One instance keeps the connected :class:`e2b.Sandbox` objects (one envd
    data-plane connection each, for exec/files) keyed by id, plus the background
    command handles keyed by (id, pid).  Lifecycle calls (create/fork/kill/
    set_timeout/get_info) use the SDK's by-id static variants, so they need no
    cached connection.

    Creates (template and cold) go through the control-plane REST with
    ``secure: true``: the E2B SDK (2.x) treats ``secure`` as deprecated and never
    sends it, and AgentENV creates an *insecure* sandbox when the field is
    absent.  The create response's ``envdAccessToken`` is kept per sandbox and
    every data-plane connection is checked to carry it as ``X-Access-Token``
    (fail closed).  The token is never logged or put in an exception.

    Verified against a real AgentENV gateway (envd behind a guard that rejects
    requests without ``X-Access-Token``): secure cold create from an OCI image,
    exec, file upload/download and delete.  Still unverified: ``kill`` stopping
    the whole guest process tree, usage, and the fork fan-out limit.
    """

    def __init__(self, *, api_key: str | None = None, api_url: str | None = None,
                 sandbox_url: str | None = None, request_timeout_s: float | None = None,
                 cold_start: bool | None = None, secure: bool | None = None) -> None:
        from e2b import Sandbox  # noqa: F401  (import check; lazy so core has no e2b dep)

        self._api_key = api_key or load_token()
        self._api_url = api_url if api_url is not None else _env_url(API_URL_ENV, SDK_API_URL_ENV)
        self._sandbox_url = (sandbox_url if sandbox_url is not None
                             else _env_url(SANDBOX_URL_ENV, SDK_SANDBOX_URL_ENV))
        # AgentENV serves the envd data plane on the same gateway as the API.
        # Leaving this unset sends process and file calls to the public E2B
        # cloud, which answers "Invalid sandbox ID" for an AgentENV id.
        if self._sandbox_url is None and self._api_url:
            self._sandbox_url = self._api_url
        if request_timeout_s is None:
            request_timeout_s = float(_cap("create_timeout_s"))
        self._request_timeout_s = request_timeout_s
        self._cold = (os.environ.get(COLD_START_ENV, "").strip() == "1"
                      if cold_start is None else cold_start)
        self._secure = (os.environ.get(INSECURE_ENV, "").strip() != "1"
                        if secure is None else secure)
        self._tokens: dict[str, str] = {}  # sandbox_id -> envdAccessToken (never logged)
        self._boxes: dict[str, object] = {}  # sandbox_id -> e2b.Sandbox (data plane)
        self._handles: dict[tuple[str, int], object] = {}  # (sandbox_id, pid) -> CommandHandle
        self._done: dict[tuple[str, int], CommandStatus] = {}
        self._waiters: dict[tuple[str, int], _CommandWaiter] = {}
        self._wait_slice_s = COMMAND_WAIT_SLICE_S
        self._probe_interval_s = SANDBOX_PROBE_INTERVAL_S
        self._nodes_seen: tuple[float, int | None] | None = None  # (monotonic, node_count())

    # -- connection opts ------------------------------------------------------

    def _opts(self) -> dict[str, object]:
        opts: dict[str, object] = {"api_key": self._api_key, "request_timeout": self._request_timeout_s}
        if self._api_url:
            opts["api_url"] = self._api_url
        if self._sandbox_url:
            opts["sandbox_url"] = self._sandbox_url
        return opts

    def _box(self, sandbox_id: str):
        box = self._boxes.get(sandbox_id)
        if box is None:
            from e2b import Sandbox
            from e2b.exceptions import SandboxException
            try:
                box = Sandbox.connect(sandbox_id=sandbox_id, **self._opts())  # resumes a paused microVM
            except Exception as exc:
                if isinstance(exc, SandboxException) or unreachable_error(exc):
                    raise self._wrap("connect", exc) from None
                raise
            self._check_secure(sandbox_id, box)
            self._boxes[sandbox_id] = box
        return box

    def _check_secure(self, sandbox_id: str, box) -> None:
        """Fail closed: in secure mode the envd connection must carry the access token.

        ``Sandbox.connect`` fetches the token from the authenticated control
        plane and sends it as ``X-Access-Token``; a sandbox that comes back
        without one was created insecure and is refused.
        """
        if not self._secure:
            return
        token = getattr(box, "_envd_access_token", None)
        if not isinstance(token, str) or not token:
            raise AgentenvError(f"agentenv sandbox {sandbox_id} has no envd access token "
                                f"(not a secure sandbox; set {INSECURE_ENV}=1 to allow)")
        self._tokens.setdefault(sandbox_id, token)

    def _adopt(self, box) -> str:
        self._check_secure(box.sandbox_id, box)
        self._boxes[box.sandbox_id] = box
        return box.sandbox_id

    # -- lifecycle ------------------------------------------------------------

    def create(self, *, template: str, ttl_seconds: int, metadata: dict[str, str] | None,
               env: dict[str, str] | None, idempotency_key: str,
               cpus: int | None = None, memory_mb: int | None = None,
               disk_size_mb: int | None = None,
               drives: Sequence[dict[str, Any]] | None = None, prebaked: bool | None = None) -> str:
        _check_sizes(cpus, memory_mb)
        if drives and len(drives) > MAX_EXTRA_DRIVES:
            raise AgentenvError(f"agentenv create takes at most {MAX_EXTRA_DRIVES} drives, got {len(drives)}")
        # Drives exist only on ``/sandboxes-cold`` (a compose guest is an OCI image
        # booted with its service drives), so a create with drives always goes cold;
        # so does an image reference (``aenv/name:tag``, ``sha256:...``), which
        # ``/sandboxes`` refuses as a template alias.
        if not drives and metadata and metadata.get("agent_template"):
            template, prebaked = metadata["agent_template"], True
        if drives or prebaked is False or (prebaked is None and (self._cold or not TEMPLATE_ALIAS_RE.fullmatch(template))):
            return self._create_cold(template, ttl_seconds, metadata, env,
                                     cpus=cpus, memory_mb=memory_mb, disk_size_mb=disk_size_mb, drives=drives)
        body: dict[str, object] = {"templateID": template, "timeout": ttl_seconds}
        if metadata:
            body["metadata"] = metadata
        if env:
            body["envVars"] = env
        return self._rest_create("/sandboxes", body, "create",
                                 headers={"Idempotency-Key": idempotency_key} if idempotency_key else None)

    def _create_cold(self, image: str, ttl_seconds: int, metadata: dict[str, str] | None,
                     env: dict[str, str] | None, *, cpus: int | None = None,
                     memory_mb: int | None = None, disk_size_mb: int | None = None,
                     drives: Sequence[dict[str, Any]] | None = None) -> str:
        """Build a microVM from a raw OCI image via the control plane ``/sandboxes-cold``.

        The SDK exposes no cold-start method; the body is AgentENV's
        ``NewColdSandbox`` (verified on a real gateway).  The returned id is
        handed to ``Sandbox.connect`` for the data plane on the first exec/file call.

        Sizes and drives default to the pre-compose shape so a caller that passes
        none sends the exact body it always did.
        """
        body: dict[str, object] = {
            "image": image, "timeout": ttl_seconds,
            "cpuCount": cpus if cpus is not None else int(os.environ.get("YETO_AGENTENV_CPU_COUNT", "2")),
            "memoryMB": memory_mb if memory_mb is not None else int(os.environ.get("YETO_AGENTENV_MEMORY_MB", "4096")),
            "diskSizeMB": disk_size_mb if disk_size_mb is not None
            else int(os.environ.get(DISK_SIZE_MB_ENV, DEFAULT_DISK_SIZE_MB))}
        if metadata:
            body["metadata"] = metadata
        if env:
            body["envVars"] = env
        if drives:
            body["attachedDrives"] = list(drives)
        return self._rest_create("/sandboxes-cold", body, "cold start")

    def _rest_create(self, path: str, body: dict[str, object], op: str, *,
                     headers: dict[str, str] | None = None) -> str:
        """POST a create to the control plane with ``secure`` set; returns the sandbox id.

        In secure mode the response must carry ``envdAccessToken`` (kept per
        sandbox, never logged); a gateway that ignores ``secure`` is refused.
        """
        import httpx

        base = self._api_url
        if not base:
            raise AgentenvError(f"agentenv {op} needs {API_URL_ENV} (the control-plane base URL)")
        body = {**body, "secure": self._secure}
        try:
            # trust_env=False: the control plane is a cluster endpoint, not a web
            # service to reach through the user's proxy.  Default httpx honours
            # ALL_PROXY/HTTPS_PROXY, so on a host with a Clash SOCKS proxy set this
            # call tries to go through SOCKS and crashes with an ImportError when
            # the 'socksio' extra is absent.
            resp = httpx.post(f"{base.rstrip('/')}{path}", json=body,
                              headers={**(headers or {}), "X-API-Key": self._api_key},
                              timeout=self._request_timeout_s, trust_env=False)
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            cls = _status_error(status)
            # The gateway's own words say what was wrong (e.g. ``image tag '...' was
            # not found``); request env values and the key are masked out of them,
            # in the message and in the text kept for matching alike.
            env = body.get("envVars")
            secrets = [*(env.values() if isinstance(env, dict) else ()), self._api_key]
            text = mask_secrets(_body_text(exc.response), secrets)
            hint = cold_start_hint(status, text, body) if path == "/sandboxes-cold" else ""
            if 400 <= status < 500 and status not in (401, 402, 403, 429) and text_names_any_missing_image(text):
                nodes = self.node_count()
                if nodes is not None and nodes > 1:
                    cls, hint = AgentenvImageNotOnNode, multi_node_missing_image_hint(nodes)
            said = gateway_message(text)
            raise cls(f"agentenv {op} failed: HTTP {status}" + (f": {said}" if said else "") + hint,
                      status=status, gateway_text=text) from None
        except (httpx.HTTPError, json.JSONDecodeError) as exc:
            raise call_error(op, exc) from None
        sandbox_id = data.get("sandboxID") or data.get("sandbox_id") if isinstance(data, dict) else None
        if not sandbox_id:
            raise AgentenvError(f"agentenv {op} returned no sandbox id")
        sandbox_id = str(sandbox_id)
        token = data.get("envdAccessToken")
        if self._secure:
            if not isinstance(token, str) or not token:
                self._kill_quietly(sandbox_id)
                raise AgentenvError(f"agentenv {op} returned no envd access token for {sandbox_id} "
                                    f"(gateway ignored secure; set {INSECURE_ENV}=1 to allow)")
            self._tokens[sandbox_id] = token
        return sandbox_id

    def node_count(self) -> int | None:
        """How many worker nodes the gateway lists (``GET /nodes`` with the key), kept for
        :data:`NODES_CACHE_S`; None when the gateway does not say (no URL, a failed call, an
        answer that is not a list). Only asked when a create was refused for a missing image."""
        import httpx

        now = time.monotonic()
        cached = getattr(self, "_nodes_seen", None)
        if cached is not None and now - cached[0] < NODES_CACHE_S:
            return cached[1]
        count: int | None = None
        base = self._api_url
        if base:
            try:
                resp = httpx.get(f"{base.rstrip('/')}/nodes", headers={"X-API-Key": self._api_key},
                                 timeout=min(NODES_TIMEOUT_S, self._request_timeout_s), trust_env=False)
                data = resp.json() if resp.status_code == 200 else None
                count = len(data) if isinstance(data, list) else None
            except Exception:  # noqa: BLE001 - unknown: the refusal keeps its single-node reading
                count = None
        self._nodes_seen = (now, count)
        return count

    def list_sandboxes(self, metadata: dict[str, str]) -> list:
        """The live sandboxes of this API key (every listed state: running and paused)
        with their metadata (:func:`list_live`; ``metadata`` is a filter hint: the caller
        checks every row's metadata again, :func:`.agentenv_labels.sweep_stale`)."""
        import httpx

        base = self._api_url
        if not base:
            raise AgentenvError(f"agentenv list needs {API_URL_ENV} (the control-plane base URL)")

        def get(path: str, params: list[tuple[str, str]]) -> tuple[int, Any, str]:
            try:
                resp = httpx.get(f"{base.rstrip('/')}{path}", params=params, headers={"X-API-Key": self._api_key},
                                 timeout=self._request_timeout_s, trust_env=False)
                if resp.status_code in LIST_FALLBACK_STATUSES:
                    return resp.status_code, None, ""
                resp.raise_for_status()
                return resp.status_code, resp.json(), str(resp.headers.get(NEXT_TOKEN_HEADER) or "")
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                raise _status_error(status)(f"agentenv list failed: HTTP {status}", status=status) from None
            except (httpx.HTTPError, json.JSONDecodeError) as exc:
                raise call_error("list", exc) from None

        return list_live(get, metadata)

    def get_sandbox(self, sandbox_id: str) -> Any:
        """Look up one microVM by ``sandbox_id`` as :class:`agentenv_labels.Listed`, or
        ``None`` when the gateway returns HTTP 404."""
        import httpx

        from .agentenv_labels import Listed, _unix_seconds

        base = self._api_url
        if not base:
            raise AgentenvError(f"agentenv get_sandbox needs {API_URL_ENV} (the control-plane base URL)")
        try:
            resp = httpx.get(f"{base.rstrip('/')}/sandboxes/{sandbox_id}",
                             headers={"X-API-Key": self._api_key},
                             timeout=self._request_timeout_s, trust_env=False)
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            row = resp.json()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status == 404:
                return None
            raise _status_error(status)(f"agentenv get_sandbox failed: HTTP {status}", status=status) from None
        except (httpx.HTTPError, json.JSONDecodeError) as exc:
            raise call_error("get_sandbox", exc) from None
        if not isinstance(row, Mapping):
            return None
        sid = row.get("sandboxID") or row.get("sandbox_id") or row.get("id") or sandbox_id
        meta = row.get("metadata") if isinstance(row.get("metadata"), Mapping) else {}
        return Listed(str(sid), dict(meta), str(row.get("state") or ""),
                      _unix_seconds(row.get("startedAt") or row.get("started_at")))

    def set_network(self, sandbox_id: str, *, allow_internet_access: bool,
                    allow_out: Sequence[str] = (), deny_out: Sequence[str] = ()) -> None:
        """Replace a sandbox's egress policy (AgentENV ``PUT /sandboxes/{id}/network``).

        The body is AgentENV's ``SandboxNetworkUpdateConfig``: ``allowOut`` /
        ``denyOut`` (camelCase) and ``allow_internet_access`` (snake_case; the
        gateway ignores an unknown ``allowInternetAccess``).  The update *replaces*
        the whole policy (``replace_sandbox_network_policy``; an omitted field is
        cleared).  All three fields always go, empty lists included, so every call
        states the full policy: going back to public after an allowlist phase
        visibly clears its ``allowOut`` and ``0.0.0.0/0`` deny.
        ``allow_internet_access`` false denies all egress (as ``denyOut:
        ["0.0.0.0/0"]``); an ``allowOut`` entry beats a ``denyOut`` one; a domain
        entry needs an explicit ``0.0.0.0/0`` deny.  401/403 are not retried (the
        credential, not a transient).
        """
        import httpx

        base = self._api_url
        if not base:
            raise AgentenvError(f"agentenv set_network needs {API_URL_ENV} (the control-plane base URL)")
        body: dict[str, object] = {"allow_internet_access": bool(allow_internet_access),
                                   "allowOut": list(allow_out), "denyOut": list(deny_out)}
        try:
            resp = httpx.put(f"{base.rstrip('/')}/sandboxes/{sandbox_id}/network", json=body,
                             headers={"X-API-Key": self._api_key},
                             timeout=self._request_timeout_s, trust_env=False)
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            text = mask_secrets(_body_text(exc.response), [self._api_key])
            said = gateway_message(text)
            cls = AgentenvUnreachable if status in UNREACHABLE_STATUSES else AgentenvError
            raise cls(f"agentenv set_network failed: HTTP {status}" + (f": {said}" if said else ""),
                      status=status, gateway_text=text) from None
        except httpx.HTTPError as exc:
            raise call_error("set_network", exc) from None

    def _kill_quietly(self, sandbox_id: str) -> None:
        try:
            from e2b import Sandbox
            Sandbox.kill(sandbox_id=sandbox_id, **self._opts())
        except Exception:  # noqa: BLE001  best effort; the create already failed
            pass

    def fork(self, sandbox_id: str, count: int, *, ttl_seconds: int) -> list[str]:
        """Snapshot-fork ``count`` new microVMs off ``sandbox_id`` (AgentENV ``/fork``).

        The source's id/TTL are unchanged; each fork is a pristine clone.  The
        SDK returns a list whose items are a :class:`e2b.Sandbox` on success or
        an ``Exception`` on failure (e.g. a rate limit), so they are judged one
        by one.  A fork that is all failures raises.
        """
        if count < 1:
            return []
        count = min(count, MAX_FORK_COUNT)
        from e2b.exceptions import SandboxException

        try:
            seed = self._box(sandbox_id)
            results = seed.fork(count=count, timeout=ttl_seconds)
        except AgentenvError:
            raise
        except Exception as exc:
            if isinstance(exc, SandboxException) or unreachable_error(exc):
                raise self._wrap("fork", exc) from None
            raise
        ids, last_exc = [], None
        for item in results:
            if isinstance(item, BaseException):
                last_exc = item
                continue
            ids.append(self._adopt(item))
        if not ids:
            raise AgentenvQuotaError(f"agentenv fork produced no sandboxes "
                                     f"({type(last_exc).__name__ if last_exc else 'unknown'})")
        return ids

    def set_ttl(self, sandbox_id: str, ttl_seconds: int) -> None:
        from e2b import Sandbox
        try:
            Sandbox.set_timeout(sandbox_id=sandbox_id, timeout=int(ttl_seconds), **self._opts())
        except Exception as exc:
            if unreachable_error(exc):  # any other error is raised as the SDK raised it
                raise self._wrap("set_ttl", exc) from None
            raise

    def usage_seconds(self, sandbox_id: str) -> float | None:
        """Approximate billable seconds from ``SandboxInfo.started_at`` / ``end_at``.

        TODO(verify on hardware): AgentENV may expose a more precise figure via
        ``/sandboxes/{id}/metrics``; ``started_at..end_at`` is the SDK's best.
        """
        from e2b import Sandbox
        try:
            info = Sandbox.get_info(sandbox_id=sandbox_id, **self._opts())
            started, end = getattr(info, "started_at", None), getattr(info, "end_at", None)
            if started is None:
                return None
            finish = end if end is not None else _now_like(started)
            return max(0.0, (finish - started).total_seconds())
        except Exception:  # noqa: BLE001  usage is a metric; never fail the caller
            return None

    def delete(self, sandbox_id: str) -> None:
        self._boxes.pop(sandbox_id, None)
        self._tokens.pop(sandbox_id, None)
        for key in [k for k in self._handles if k[0] == sandbox_id]:
            self._handles.pop(key, None)
            self._done.pop(key, None)
        for key in [k for k in self._waiters if k[0] == sandbox_id]:
            self._waiters.pop(key).disconnect()
        from e2b import Sandbox
        from e2b.exceptions import SandboxException

        try:
            Sandbox.kill(sandbox_id=sandbox_id, **self._opts())
        except Exception as exc:
            if isinstance(exc, SandboxException) or unreachable_error(exc):
                raise self._wrap("delete", exc) from None
            raise

    # -- exec (background + poll, so cancel/timeout can kill the command) -----

    def start_command(self, sandbox_id: str, command: str, *, cwd: str | None,
                      env: dict[str, str] | None, user: str | int | None,
                      shell: Sequence[str] | None = None) -> int:
        # timeout=0: the e2b background stream defaults to 60s total; the sandbox
        # layer enforces timeouts/cancel itself (it kills the command), so the
        # stream must not cap long agent (2400s) / verifier (300s) runs.
        # The SDK default shell is ``/bin/bash -l -c``; the compose guest image has
        # only ``sh``, so its commands pass ``shell``.  It is sent only when given:
        # ``shell=`` exists only in newer SDKs, and a single-image exec must call
        # ``run`` exactly as before.
        extra: dict[str, Any] = {"shell": list(shell)} if shell else {}
        handle = self._box(sandbox_id).commands.run(
            command, background=True, cwd=cwd, envs=env or None, user=_sdk_user(user),
            timeout=0, **extra)
        pid = int(handle.pid)
        self._handles[(sandbox_id, pid)] = handle
        return pid

    def command_status(self, sandbox_id: str, process_id: int) -> CommandStatus:
        """The command's status, waiting at most :data:`COMMAND_WAIT_SLICE_S` for it to end.

        The SDK's ``CommandHandle.wait`` reads a bidi stream with no timeout of its own
        (a background command must outlive any stream cap), and when the microVM is
        deleted under it the stream may never end. So the wait runs in a daemon
        thread (:class:`_CommandWaiter`) and this call answers ``running=True`` once
        the slice is up: the caller (``vm_exec``) polls again, its own timeout holds,
        and no executor thread stays blocked (nothing holds the interpreter's exit).
        While the command runs, at most every :data:`SANDBOX_PROBE_INTERVAL_S` the
        microVM is looked up; gone, the call raises :class:`AgentenvError`."""
        key = (sandbox_id, process_id)
        if key in self._done:
            return self._done[key]
        waiter = self._waiters.get(key)
        if waiter is None:
            handle = self._handles.get(key)
            if handle is None:
                raise AgentenvError(f"agentenv has no command {process_id} on {sandbox_id}")
            waiter = self._waiters[key] = _CommandWaiter(handle, f"agentenv-wait-{sandbox_id}-{process_id}",
                                                         next_probe=time.monotonic() + self._probe_interval_s)
        if waiter.finished.wait(self._wait_slice_s):
            self._waiters.pop(key, None)
            if waiter.error is not None:
                raise waiter.error
            assert waiter.status is not None
            self._done[key] = waiter.status
            self._handles.pop(key, None)
            return waiter.status
        now = time.monotonic()
        if now >= waiter.next_probe:
            waiter.next_probe = now + self._probe_interval_s
            gone = self._sandbox_gone(sandbox_id)
            if gone:
                self._waiters.pop(key, None)
                self._handles.pop(key, None)
                waiter.disconnect()
                raise AgentenvError(f"agentenv sandbox {sandbox_id} is gone while command {process_id} ran "
                                    f"({gone}); its output stream was abandoned")
        return CommandStatus(running=True, exit_code=None, stdout="", stderr="")

    def _sandbox_gone(self, sandbox_id: str) -> str | None:
        """Why the microVM ``sandbox_id`` no longer exists, or None: it does, or the
        lookup failed for another reason (a gateway hiccup is not a deletion)."""
        from e2b import Sandbox

        try:
            info = Sandbox.get_info(sandbox_id=sandbox_id, **self._opts())
        except Exception as exc:  # noqa: BLE001 - judged by what it says
            name, text = type(exc).__name__, str(exc).lower()
            if "notfound" in name.lower() or "not found" in text or "already deleted" in text:
                return f"{name}: the gateway does not know it"
            return None
        state = str(getattr(info, "state", "") or "").lower()
        return f"state {state}" if state in ("killed", "deleted", "terminated") else None

    def stop_command(self, sandbox_id: str, process_id: int) -> None:
        handle = self._handles.pop((sandbox_id, process_id), None)
        # a waiter left behind ends with the killed command (or stays parked: a daemon)
        self._waiters.pop((sandbox_id, process_id), None)
        if handle is not None:
            handle.kill()  # cancelling the coroutine does not stop the guest process
        else:
            # No live handle (e.g. after a restart): kill by pid directly.
            try:
                self._box(sandbox_id).commands.kill(process_id)
            except Exception:  # noqa: BLE001
                pass

    # -- files ----------------------------------------------------------------

    def put_file(self, sandbox_id: str, path: str, data: bytes, *, user: str | int | None) -> None:
        self._box(sandbox_id).files.write(path, data, user=_sdk_user(user))

    def get_file(self, sandbox_id: str, path: str, *, user: str | int | None) -> bytes:
        data = self._box(sandbox_id).files.read(path, format="bytes", user=_sdk_user(user))
        return bytes(data)  # read returns a bytearray for format="bytes"

    def _wrap(self, op: str, exc: Exception) -> AgentenvError:
        return call_error(op, exc)


class _CommandWaiter:
    """``handle.wait()`` of one background command in a daemon thread: a stream that
    never ends (its microVM deleted under it) parks only this thread, and a daemon
    thread never holds the interpreter's exit (no executor joins it)."""

    def __init__(self, handle: Any, name: str, *, next_probe: float) -> None:
        self.handle = handle
        self.finished = threading.Event()
        self.status: CommandStatus | None = None
        self.error: BaseException | None = None
        self.next_probe = next_probe
        threading.Thread(target=self._run, name=name, daemon=True).start()

    def _run(self) -> None:
        try:
            from e2b import CommandExitException
        except ImportError:  # a stand-in SDK without it: any raise is an error
            CommandExitException = ()  # type: ignore[assignment]  # noqa: N806
        try:
            result = self.handle.wait()
            self.status = CommandStatus(running=False, exit_code=result.exit_code,
                                        stdout=result.stdout, stderr=result.stderr)
        except CommandExitException as exc:  # type: ignore[misc]
            self.status = CommandStatus(running=False, exit_code=exc.exit_code,
                                        stdout=exc.stdout, stderr=exc.stderr)
        except BaseException as exc:  # noqa: BLE001 - re-raised by command_status
            self.error = exc
        finally:
            self.finished.set()

    def disconnect(self) -> None:
        """Close the command's stream, best effort (the SDK's ``disconnect``; the guest
        command is not killed by it)."""
        close = getattr(self.handle, "disconnect", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001 - the daemon thread is the backstop
                pass


def _error_text(exc: BaseException) -> str:
    """The class of a transport / SDK error and its short redacted message (no secret,
    URL path or query: :func:`yeto.rl.engine.init_from_release.redact_detail`): a fast
    failure that never reached the gateway (DNS, refused or reset connection, TLS) is
    told apart only by it. The envd access token is never in it (no request header is)."""
    name = type(exc).__name__
    try:
        from yeto.rl.engine.init_from_release import redact_detail  # noqa: PLC0415

        detail = redact_detail(str(exc), limit=160)
    except Exception:  # noqa: BLE001 - the class name alone is still a diagnosis
        detail = ""
    return f"{name}: {detail}" if detail else name


def _now_like(reference):
    """``datetime.now`` in ``reference``'s timezone (started_at may be tz-aware)."""
    import datetime as _dt

    return _dt.datetime.now(tz=getattr(reference, "tzinfo", None))


def _cap(param: str) -> float | None:
    """``harness.sandbox_caps.agentenv_<param>`` (:mod:`.breaker_settings`)."""
    if param == "max_active_n" and (value := os.environ.get("AGENTENV_MAX_ACTIVE_SANDBOXES", "").strip()):
        active = int(value)
        if active <= 0:
            raise ValueError("AGENTENV_MAX_ACTIVE_SANDBOXES must be positive")
        return active
    return breaker_settings.setting(f"harness.sandbox_caps.agentenv_{param}")


def check_in_flight_cap(max_in_flight: int) -> int:
    """Refuse an admission gate that would hold more sandboxes than AgentENV allows."""
    cap = int(_cap("max_active_n"))
    if max_in_flight > cap:
        raise ValueError(f"max_in_flight={max_in_flight} exceeds the agentenv active-sandbox cap "
                         f"{cap} (harness.sandbox_caps.agentenv_max_active_n, env {MAX_ACTIVE_ENV})")
    return max_in_flight


class AgentenvQuota:
    """Per-process guard: at most ``max_active`` live sandboxes, ``starts_per_minute``
    creates (and ``starts_per_hour`` when given).

    The active cap is a semaphore held from create to delete; the start rates
    are sliding 60 s / 3600 s windows.  Several processes may share one account,
    so set the per-process caps so their sum stays within the cluster's budget.
    """

    def __init__(self, max_active: int, starts_per_minute: int, *, starts_per_hour: int | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        if max_active <= 0 or starts_per_minute <= 0 or (starts_per_hour is not None and starts_per_hour <= 0):
            raise ValueError("agentenv quota limits must be positive")
        self.max_active = max_active
        self.starts_per_minute = starts_per_minute
        self.starts_per_hour = starts_per_hour
        self._active = asyncio.Semaphore(max_active)
        self._starts: collections.deque[float] = collections.deque()
        self._lock = asyncio.Lock()
        self._clock = clock

    @classmethod
    def from_env(cls) -> AgentenvQuota:
        hourly = _cap("starts_per_hour_n")
        return cls(int(_cap("max_active_n")), int(_cap("starts_per_minute_n")),
                   starts_per_hour=None if hourly is None else int(hourly))

    def _wait_s(self, now: float) -> float:
        horizon = 3600.0 if self.starts_per_hour is not None else 60.0
        while self._starts and now - self._starts[0] >= horizon:
            self._starts.popleft()
        wait = 0.0
        last_minute = [t for t in self._starts if now - t < 60.0]
        if len(last_minute) >= self.starts_per_minute:
            wait = max(wait, 60.0 - (now - last_minute[-self.starts_per_minute]))
        if self.starts_per_hour is not None and len(self._starts) >= self.starts_per_hour:
            wait = max(wait, 3600.0 - (now - self._starts[-self.starts_per_hour]))
        return wait

    async def acquire(self) -> None:
        await self._active.acquire()
        try:
            async with self._lock:
                while True:
                    now = self._clock()
                    wait = self._wait_s(now)
                    if wait <= 0.0:
                        self._starts.append(now)
                        return
                    await asyncio.sleep(wait)
        except BaseException:
            self._active.release()
            raise

    def release(self) -> None:
        self._active.release()


_process_client: SdkAgentenvClient | None = None


def has_key(environ: dict[str, str] | None = None) -> bool:
    """Whether ``environ`` (default: this process's) names an AgentENV key (the key
    itself, the SDK's name for it, or a key file); the key is not read here."""
    env = os.environ if environ is None else environ
    return any((env.get(k) or "").strip() for k in (API_KEY_ENV, SDK_API_KEY_ENV, API_KEY_FILE_ENV))



# Listing for the sweeps. The legacy ``GET /sandboxes`` lists running sandboxes only:
# a paused one (e.g. left by a gateway restart) was never seen, neither by the sweep
# nor by its check after the delete. ``GET /v2/sandboxes`` takes ``state`` and pages
# with the ``x-next-token`` header. The AgentENV gateway takes ``state`` repeated
# (``state=running&state=paused``) and answers 400 to the E2B SDK's comma form;
# other E2B-style gateways may take only the comma form. The list tries the repeated
# form, then the comma form, then no ``state`` (filtered here by each row's state),
# each on a 400; a gateway without ``/v2/sandboxes`` (404) falls back to the legacy list.
logger = logging.getLogger(__name__)
LIVE_STATES = ("running", "paused")
NEXT_TOKEN_HEADER = "x-next-token"
LIST_PAGE_LIMIT = 100
LIST_MAX_PAGES = 100
LIST_FALLBACK_STATUSES = (400, 404)  # a list ``get`` returns these as a status, not an error


def _state_params(form: str) -> list[tuple[str, str]]:
    if form == "repeated":
        return [("state", s) for s in LIVE_STATES]
    if form == "comma":
        return [("state", ",".join(LIVE_STATES))]
    return []


def list_live(get: Any, metadata: dict[str, str]) -> list:
    """Every sandbox in a :data:`LIVE_STATES` state whose metadata the gateway matches
    to ``metadata`` (a hint only: the sweeps check each row again). ``get(path, params)``
    takes the query as ``(name, value)`` pairs (a name may repeat) and returns
    ``(status, body, next token)``, status 400 or 404 (body None) for a rejected query
    or an unknown path."""
    for form in ("repeated", "comma", "none"):
        rows = _list_v2(get, metadata, form)
        if rows is not None:
            return rows
    logger.critical("agentenv list: the gateway rejected every /v2/sandboxes state form (HTTP 400); "
                    "this run's sandboxes cannot be listed or swept")
    raise AgentenvError("agentenv list failed: HTTP 400 for every state form")


def _list_v2(get: Any, metadata: dict[str, str], form: str) -> list | None:
    """The pages of ``/v2/sandboxes`` with ``state`` in ``form``; None when the gateway
    rejects the first page's query (400) so the caller tries the next form."""
    from urllib.parse import urlencode  # noqa: PLC0415

    from .agentenv_labels import parse_listing  # noqa: PLC0415

    hint = urlencode(metadata) if metadata else ""
    rows: list = []
    seen: set[str] = set()
    token = ""
    for page in range(LIST_MAX_PAGES):
        params = _state_params(form) + [("limit", str(LIST_PAGE_LIMIT))]
        if hint:
            params.append(("metadata", hint))
        if token:
            params.append(("nextToken", token))
        status, body, token = get("/v2/sandboxes", params)
        if status in LIST_FALLBACK_STATUSES and page:
            raise AgentenvError(f"agentenv list failed: HTTP {status} on a later page")
        if status == 400:
            logger.warning("agentenv list: the gateway rejected the %s state form (HTTP 400)", form)
            return None
        if status == 404:
            logger.warning("agentenv list: the gateway has no /v2/sandboxes; the legacy list may miss paused sandboxes")
            status, body, _ = get("/sandboxes", [("metadata", hint)] if hint else [])
            if status in LIST_FALLBACK_STATUSES:
                raise AgentenvError(f"agentenv list failed: HTTP {status}")
            return parse_listing(body)
        for row in parse_listing(body):
            if form == "none" and row.state and row.state not in LIVE_STATES:
                continue
            if row.sandbox_id not in seen:
                seen.add(row.sandbox_id)
                rows.append(row)
        if not token:
            return rows
    raise AgentenvError(f"agentenv list failed: more than {LIST_MAX_PAGES} pages")


_MISSING = object()


class _Status:
    def __init__(self, code: int) -> None:
        self.code = code


class RestSweepClient:
    """The control-plane calls a sweep needs (``GET /sandboxes``, ``DELETE
    /sandboxes/<id>``) over the standard library only: a pool controller sweeps the
    microVMs of a stopped pool without the ``agentenv`` extra (``e2b``). No proxy from
    the environment (as :meth:`SdkAgentenvClient.list_sandboxes`); the key is sent in
    ``X-API-Key`` and never logged or put in an error."""

    def __init__(self, *, api_url: str, api_key: str | None = None, request_timeout_s: float = 20.0,
                 environ: dict[str, str] | None = None, opener: Any = None) -> None:
        import urllib.request  # noqa: PLC0415

        if not api_url:
            raise AgentenvError(f"agentenv sweep needs {API_URL_ENV} or {SDK_API_URL_ENV} (the control-plane URL)")
        self._base = api_url.rstrip("/")
        self._api_key = api_key or load_token(environ)
        self._timeout = float(request_timeout_s)
        self._opener = opener or urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _call(self, method: str, path: str, *, missing_ok: bool = False, list_ok: bool = False) -> tuple[Any, str]:
        """``(body, next page token)``; ``(_MISSING, "")`` for a 404 when ``missing_ok``;
        ``(_Status(code), "")`` for a 400 or 404 when ``list_ok``."""
        import urllib.error  # noqa: PLC0415
        import urllib.request  # noqa: PLC0415

        req = urllib.request.Request(f"{self._base}{path}", method=method,
                                     headers={"X-API-Key": self._api_key, "Accept": "application/json"})
        try:
            with self._opener.open(req, timeout=self._timeout) as resp:
                body = resp.read()
                headers = getattr(resp, "headers", None)
                token = str((headers.get(NEXT_TOKEN_HEADER) if headers is not None else "") or "")
        except urllib.error.HTTPError as exc:
            if missing_ok and exc.code == 404:
                return _MISSING, ""
            if list_ok and exc.code in LIST_FALLBACK_STATUSES:
                return _Status(exc.code), ""
            raise _status_error(exc.code)(f"agentenv {method} failed: HTTP {exc.code}", status=exc.code) from None
        except (urllib.error.URLError, OSError) as exc:
            raise call_error(method, exc) from None
        if not body:
            return None, token
        try:
            return json.loads(body), token
        except ValueError:
            raise AgentenvError(f"agentenv {method} failed: not JSON") from None

    def list_sandboxes(self, metadata: dict[str, str]) -> list:
        """Every live sandbox (running and paused) matching the hint (:func:`list_live`)."""
        from urllib.parse import urlencode  # noqa: PLC0415

        def get(path: str, params: list[tuple[str, str]]) -> tuple[int, Any, str]:
            query = f"?{urlencode(params)}" if params else ""
            body, token = self._call("GET", f"{path}{query}", list_ok=True)
            if isinstance(body, _Status):
                return body.code, None, ""
            return 200, body, token

        return list_live(get, metadata)

    def delete(self, sandbox_id: str) -> None:
        from urllib.parse import quote  # noqa: PLC0415

        self._call("DELETE", f"/sandboxes/{quote(str(sandbox_id), safe='')}", missing_ok=True)  # 404: already gone


def process_client() -> SdkAgentenvClient:
    """One SDK client (one connection pool) for every AgentENV sandbox of this process."""
    global _process_client
    if _process_client is None:
        _process_client = SdkAgentenvClient()
    return _process_client


_process_quota: LoopLocal[AgentenvQuota] = LoopLocal(AgentenvQuota.from_env)


def process_quota() -> AgentenvQuota:
    """The quota shared by every AgentENV sandbox of this process's event loop.

    It holds asyncio primitives, so it is kept per running loop
    (:class:`~yeto.rl.agentic.loop_local.LoopLocal`).  Call it inside a running loop.
    """
    return _process_quota.get()
