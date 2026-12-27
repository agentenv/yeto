"""Harbor environment provider for AgentENV (E2B-compatible firecracker microVMs).

Load it without changing Harbor::

    EnvironmentConfig(import_path="yeto.rl.harness.harbor.agentenv_env:AgentenvEnvironment")

(``build_trial_config`` does this for ``AgentTask.provider == "agentenv"``.)
Written against the pinned Harbor (``harbor-miles-v0.20.0@8f88560c``,
``harbor/environments/base.py``).  The work is in
:class:`~.agentenv_sandbox.AgentenvSandbox`; this class maps Harbor's interface
onto it, mirroring :class:`~.boat_env.BoatEnvironment`.

Two task shapes:

* single image: an AgentENV microVM *is* the task environment -- there is no
  Docker layer, so exec and file transfer land directly in the guest, and the
  task's ``[environment].docker_image`` names the OCI image/template the
  microVM boots from (AgentENV converts an OCI image to a rootfs).
* compose: the task carries ``environment/docker-compose.yaml``.  The microVM
  then boots a *compose guest image* (an inner dockerd + plain snapshotter),
  one writable image drive is attached per service, and the project is started
  inside with ``docker compose up --wait`` (:meth:`start_compose`,
  :mod:`.agentenv_compose`).  Harbor then drives the services through
  :class:`~.agentenv_guest.ComposeGuest`.  The guest image is named by a
  fingerprint of its sources (:func:`compose_guest_image`); when the gateway
  does not have it yet it is built once with ``aenv build --image``
  (:func:`build_compose_guest_image`) and the start retried.

Refused before any microVM starts: tasks with neither an image nor compose, and
-- via the base capabilities -- GPUs/TPUs, Windows, IPv6 and wildcard allowlist
entries.

Network policy: public / allowlist / no-network map onto AgentENV's ``/network``
egress fields (:meth:`AgentenvEnvironment._apply_network_policy`).  A task whose
policies are all public never touches ``/network`` (the pre-compose behaviour);
any non-public baseline or phase makes the environment own its microVM, so the
policy is applied on start and on each Harbor phase switch.

``stop`` always deletes the microVM, also for ``delete=False`` (a stopped
microVM keeps nothing worth paying for without a snapshot).  With ``pool`` on
(:mod:`.agentenv_pool`), ``stop`` instead recycles the microVM for the next
task, unless an exec or file transfer failed on it; then it is deleted.  A
compose microVM is never pooled (``_pool`` stays ``None``): a cold create is
the only path whose correctness does not depend on forking the inner docker.
Nor is a microVM with a non-public policy: its egress would carry over to the
next task, and the pool has no reset for it.

Image ENTRYPOINT (single image): AgentENV boots the image's rootfs with its ENV,
WORKDIR and USER as envd's defaults but does not run its ENTRYPOINT.  Harbor's
Docker provider keeps the ENTRYPOINT and replaces only CMD with ``sleep infinity``
(``docker-compose-prebuilt.yaml``), and tasks rely on it (a separate verifier
image whose ENTRYPOINT starts its own target, e.g.).  So once the microVM is up
(directories made, environment dir copied, baseline egress set) ``start`` runs
``ENTRYPOINT + ["sh", "-c", "sleep infinity"]`` detached in the guest, with the
image's ENV and WORKDIR (envd's defaults, or the recorded WORKDIR) and its USER
(``root`` when the image sets none, as Docker; another user is envd's default,
which the gateway sets to the image's USER), its output in
:data:`ENTRYPOINT_LOG`.  It does not wait for it: a failing ENTRYPOINT is only
logged, the task's own health checks and verifier show it.  The ENTRYPOINT is the
one ``yeto sandbox prepare`` recorded for the image in the staged copy's marker
(:data:`yeto.sandbox.agentenv_types.IMAGE_CONFIGS_KEY`); an image with none, or a
task not staged by prepare, runs as before.  Off with ``image_entrypoint=False`` or
``YETO_AGENTENV_IMAGE_ENTRYPOINT=0``.  A microVM that runs an ENTRYPOINT is never
pooled: its processes would outlive the recycle.
"""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import fnmatch
import ipaddress
import json
import logging
import os
import shlex
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import tomllib
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TypeVar

from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.environments.capabilities import EnvironmentCapabilities
from harbor.environments.compose_service_ops import ComposeServiceOpsMixin
from harbor.models.task.config import NetworkMode, NetworkPolicy

from . import agentenv_sizing, breaker_settings
from .agentenv_client import (
    AgentenvError,
    AgentenvQuota,
    is_missing_image,
    process_client,
    process_quota,
)
from .agentenv_compose import (
    KEEPALIVE_COMMAND,
    MAIN_SERVICE,
    ComposeDefinitionError,
    ComposeInfraError,
    plan_compose,
    rewrite_loopback,
)
from .agentenv_pool import POOL_ENV, AgentenvSandboxPool, process_pool
from .agentenv_sandbox import AgentenvSandbox, SandboxSpec

T = TypeVar("T")

logger = logging.getLogger(__name__)

AGENTENV_IMPORT_PATH = "yeto.rl.harness.harbor.agentenv_env:AgentenvEnvironment"

MAX_DRIVES = 24  # agentenv ``/sandboxes-cold`` drive cap; one per compose service

# Env-var names whose values are service URLs an AgentENV microVM must be able to
# reach before a trial can score, mapped to the logical sidecar name the
# reachability self-check reports under.  A microVM is a Firecracker guest, not a
# container on a docker bridge, so it reaches these only by egress to a routable
# address (:mod:`.agentenv_network`); a misconfigured or unreachable records /
# judge endpoint is the silent-zero (sbx-3) failure the self-check guards against.
#
#   TASK_SERVER_URL                 judge task-server, if the task declares one
#                                   (read from the task's ``[environment].env``)
#   YETO_RECORDS_PROXY_PUBLIC_BASE  the rollout records-proxy the microVM posts
#                                   trajectories to (set in the sampler process
#                                   env by the agentic launch, see agentic.env)
#
# NOTE: the per-trial sampler endpoint (``OPENAI_BASE_URL``) is injected into the
# *agent process* env by :func:`...trial.agent_env` from the session URL and is
# not visible to the environment object here, so it is not probed by this hook.
RECORDS_REACH_NAME = "records-proxy"
REACH_URL_ENV_VARS: tuple[tuple[str, str], ...] = (
    ("TASK_SERVER_URL", "task-server"),
    ("YETO_RECORDS_PROXY_PUBLIC_BASE", RECORDS_REACH_NAME),
)
# The self-check is the ``harness.reach_check`` breaker (:mod:`.breaker_settings`); these
# env vars are its aliases.  Skipping it (escape hatch only) re-exposes the
# silent-zero-burn failure mode.
SKIP_REACH_ENV = "YETO_AGENTENV_SKIP_REACH_CHECK"  # "1": enabled false

# Image ENTRYPOINT of a single-image microVM (module doc).  "0" turns it off where
# the ``image_entrypoint`` environment kwarg is not given.
IMAGE_ENTRYPOINT_ENV = "YETO_AGENTENV_IMAGE_ENTRYPOINT"
ENTRYPOINT_LOG = "/tmp/yeto-entrypoint.log"
ENTRYPOINT_START_TIMEOUT_S = 60.0
# How far above the environment dir (``environment/``, ``tests/``, a step's tests
# dir) the staged task's marker is looked for.
_MARKER_LEVELS = 3


def image_config_for(environment_dir: Path, image: str | None) -> dict[str, Any] | None:
    """What ``prepare`` recorded of ``image``'s OCI config in the staged task's marker
    (the first ``.yeto-warmup.json`` at or above ``environment_dir``); ``None``
    without a marker or a record for ``image``."""
    from yeto.sandbox.agentenv_types import IMAGE_CONFIGS_KEY, STAGED_MARKER  # noqa: PLC0415

    if not image:
        return None
    directory = Path(environment_dir)
    for _ in range(_MARKER_LEVELS):
        marker = directory / STAGED_MARKER
        if marker.is_file():
            try:
                configs = json.loads(marker.read_text()).get(IMAGE_CONFIGS_KEY) or {}
            except (OSError, ValueError, AttributeError):
                logger.warning("agentenv: staged marker %s unreadable; no image ENTRYPOINT", marker)
                return None
            config = configs.get(image) if isinstance(configs, dict) else None
            return dict(config) if isinstance(config, dict) else None
        directory = directory.parent
    return None


def entrypoint_command(entrypoint: list[str], log: str = ENTRYPOINT_LOG) -> str:
    """The guest command that starts ``entrypoint`` + the keep-alive CMD detached (its
    own session, so it outlives this exec), appends its output to ``log`` and returns."""
    script = ('exec >>"$0" 2>&1 </dev/null; echo "[yeto] $(date -u +%FT%TZ) image ENTRYPOINT + CMD: $*"; '
              'exec "$@"')
    run = shlex.join(["sh", "-c", script, log, *entrypoint, *KEEPALIVE_COMMAND])
    return (f"if command -v setsid >/dev/null 2>&1; then setsid {run} >/dev/null 2>&1 </dev/null & "
            f"else nohup {run} >/dev/null 2>&1 </dev/null & fi; echo $!")


def _entrypoint_user(config: Mapping[str, Any]) -> str | None:
    """``root`` when the image sets no USER (or root), as Docker runs it; otherwise
    envd's default user (the gateway sets it to the image's USER) -- also when unknown."""
    if "user" not in config:
        return None
    name = str(config.get("user") or "").partition(":")[0]
    return "root" if name in ("", "root", "0") else None

# -- compose guest image ------------------------------------------------------
#
# The guest image carries dockerd, containerd with the plain snapshotter, curl
# and iptables-legacy: everything :meth:`start_compose` needs to run the project
# inside the microVM.  Its name is a fingerprint of exactly these source files,
# so a changed guest gets a new image instead of a stale one.

_DOCKERIGNORE_ONLY = ("Dockerfile",)  # always kept even under an exclude rule


def _fingerprint(sources: tuple[tuple[str, bytes], ...]) -> str:
    """FNV-1a 64 over ``path\0<u64-LE length>content`` per file, as 16 hex digits.

    A byte-for-byte port of ``fingerprint()`` in upstream
    ``crates/aenv/src/commands/compose/image.rs``; keep the two in step.
    """
    digest = 0xCBF29CE484222325
    for path, data in sources:
        length = struct.pack("<Q", len(data))
        for byte in path.encode() + b"\x00" + length + data:
            digest = ((digest ^ byte) * 0x0100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{digest:016x}"


COMPOSE_IMAGE_SOURCE: tuple[tuple[str, str], ...] = (
    ('.dockerignore',
     'KgohaW5pdAohY29udGFpbmVyZC50b21sCiFkYWVtb24uanNvbgohcGxhaW4tc25hcHNob3R0ZXIvZ28ubW9kCiFwbGFpbi1z'
     'bmFwc2hvdHRlci9nby5zdW0KIXBsYWluLXNuYXBzaG90dGVyLyouZ28K'
     ),
    ('Dockerfile',
     'IyBzeW50YXg9ZG9ja2VyL2RvY2tlcmZpbGU6MQojIEd1ZXN0IGJhc2UgaW1hZ2UgZm9yIENvbXBvc2Ugc2FuZGJveGVzLiBC'
     'dWlsZCBmcm9tIHRoZSByZXBvc2l0b3J5IHJvb3Q6CiMgICBkb2NrZXIgYnVpbGQgaW1hZ2VzL2NvbXBvc2UKIyBgYWVudiBj'
     'b21wb3NlIHVwYCBydW5zIC91c3IvYmluL2VudiwgY3VybCwgL3Vzci9sb2NhbC9iaW4vZG9ja2VyIGFuZAojIC91c3IvbG9j'
     'YWwvYmluL3BsYWluLXNuYXBzaG90dGVyIHRocm91Z2ggZW52ZCBhbmQgcmVxdWlyZXMgdGhlIHBsYWluIHN0b3JhZ2UKIyBk'
     'cml2ZXI7IGtlZXAgdGhlc2UgaW4gc3luYyB3aXRoIGNyYXRlcy9hZW52L3NyYy9jb21tYW5kcy9jb21wb3NlL2d1ZXN0LnJz'
     'LgpGUk9NIGdvbGFuZzoxLjI1LjAtYm9va3dvcm0gQVMgc25hcHNob3R0ZXIKV09SS0RJUiAvc3JjCkNPUFkgcGxhaW4tc25h'
     'cHNob3R0ZXIvZ28ubW9kIHBsYWluLXNuYXBzaG90dGVyL2dvLnN1bSAuLwpSVU4gZ28gbW9kIGRvd25sb2FkCkNPUFkgcGxh'
     'aW4tc25hcHNob3R0ZXIvIC4vClJVTiBDR09fRU5BQkxFRD0wIGdvIGJ1aWxkIC10cmltcGF0aCAtbyAvcGxhaW4tc25hcHNo'
     'b3R0ZXIgLgoKRlJPTSBkb2NrZXI6bGF0ZXN0CkFSRyBUQVJHRVRBUkNIClJVTiB0ZXN0ICIkVEFSR0VUQVJDSCIgPSBhbWQ2'
     'NCB8fCB7IGVjaG8gJ0NvbXBvc2UgcnVudGltZSByZXF1aXJlcyBsaW51eC9hbWQ2NCcgPiYyOyBleGl0IDE7IH0KIyBSZWFk'
     'cyBzZXJ2aWNlIGltYWdlIGNvbmZpZ3VyYXRpb25zIGZyb20gaW5zdGFuY2UgbWV0YWRhdGEgKE1NRFMgdjIgbmVlZHMgUFVU'
     'KS4KUlVOIGFwayBhZGQgLS1uby1jYWNoZSBjdXJsCiMgZG9ja2VyOmxhdGVzdCBvbWl0cyBjb250YWluZXJkOyAvaW5pdCBy'
     'dW5zIGl0IHdpdGggdGhlIHBsYWluIHNuYXBzaG90dGVyIHByb3h5IHBsdWdpbi4KUlVOIHdnZXQgLU8gL3RtcC9kb2NrZXIu'
     'dGd6ICJodHRwczovL2Rvd25sb2FkLmRvY2tlci5jb20vbGludXgvc3RhdGljL3N0YWJsZS94ODZfNjQvZG9ja2VyLSR7RE9D'
     'S0VSX1ZFUlNJT059LnRneiIgXAogICAgJiYgdGFyIC14emYgL3RtcC9kb2NrZXIudGd6IC1DIC91c3IvbG9jYWwvYmluIC0t'
     'c3RyaXAtY29tcG9uZW50cz0xIC0tbm8tc2FtZS1vd25lciBkb2NrZXIvY29udGFpbmVyZCBcCiAgICAmJiBybSAvdG1wL2Rv'
     'Y2tlci50Z3ogXAogICAgJiYgY29udGFpbmVyZCAtLXZlcnNpb24KIyBEb2NrZXIncyBpcHRhYmxlcyBydWxlcyBhcmUgdmFs'
     'aWRhdGVkIHdpdGggdGhlIGxlZ2FjeSBiYWNrZW5kIG9uIHRoZSBBZ2VudEVOViBndWVzdCBrZXJuZWwuClJVTiBmb3IgdCBp'
     'biBpcHRhYmxlcyBpcDZ0YWJsZXM7IGRvIGZvciBzIGluICcnIC1zYXZlIC1yZXN0b3JlOyBkbyBcCiAgICAgIGxuIC1zZiAi'
     'JChjb21tYW5kIC12ICIkdC1sZWdhY3kkcyIpIiAiJChjb21tYW5kIC12ICIkdCRzIikiOyBcCiAgICBkb25lOyBkb25lIFwK'
     'ICAgICYmIGlwdGFibGVzIC0tdmVyc2lvbiB8IGdyZXAgLXEgbGVnYWN5CkNPUFkgLS1mcm9tPXNuYXBzaG90dGVyIC9wbGFp'
     'bi1zbmFwc2hvdHRlciAvdXNyL2xvY2FsL2Jpbi9wbGFpbi1zbmFwc2hvdHRlcgpDT1BZIGNvbnRhaW5lcmQudG9tbCAvZXRj'
     'L2NvbnRhaW5lcmQvY29uZmlnLnRvbWwKIyBTYW5kYm94IGluZ3Jlc3MgdGFyZ2V0cyB0aGUgZ3Vlc3QgYWRkcmVzcywgc28g'
     'RG9ja2VyJ3MgcmF3LXRhYmxlIGRpcmVjdC1hY2Nlc3MKIyBmaWx0ZXIgYWRkcyBubyBpc29sYXRpb24gaGVyZSBhbmQgd291'
     'bGQgcmVxdWlyZSBDT05GSUdfSVBfTkZfUkFXIGluIHRoZSBndWVzdCBrZXJuZWwuCkNPUFkgZGFlbW9uLmpzb24gL2V0Yy9k'
     'b2NrZXIvZGFlbW9uLmpzb24KIyBBZ2VudEVOVidzIHRvb2xzIGRyaXZlIG1vdW50cyBjZ3JvdXAyLCBzdGFydHMgZW52ZCBh'
     'bmQgdGhlbiBleGVjdXRlcyAvaW5pdCBhcyBQSUQgMS4KQ09QWSAtLWNobW9kPTc1NSBpbml0IC9pbml0CkVOVFJZUE9JTlQg'
     'W10KQ01EIFsiL2luaXQiXQo='
     ),
    ('containerd.toml',
     'dmVyc2lvbiA9IDIKcm9vdCA9ICIvdmFyL2xpYi9jb250YWluZXJkIgpzdGF0ZSA9ICIvcnVuL2NvbnRhaW5lcmQiCmRpc2Fi'
     'bGVkX3BsdWdpbnMgPSBbImlvLmNvbnRhaW5lcmQuZ3JwYy52MS5jcmkiXQoKW2dycGNdCiAgYWRkcmVzcyA9ICIvcnVuL2Nv'
     'bnRhaW5lcmQvY29udGFpbmVyZC5zb2NrIgoKW3Byb3h5X3BsdWdpbnMucGxhaW5dCiAgdHlwZSA9ICJzbmFwc2hvdCIKICBh'
     'ZGRyZXNzID0gIi9ydW4vY29udGFpbmVyZC1wbGFpbi1zbmFwc2hvdHRlci9zbmFwc2hvdHRlci5zb2NrIgo='
     ),
    ('daemon.json',
     'ewogICJmZWF0dXJlcyI6IHsiY29udGFpbmVyZC1zbmFwc2hvdHRlciI6IHRydWV9LAogICJzdG9yYWdlLWRyaXZlciI6ICJw'
     'bGFpbiIsCiAgImFsbG93LWRpcmVjdC1yb3V0aW5nIjogdHJ1ZSwKICAiY29udGFpbmVyZCI6ICIvcnVuL2NvbnRhaW5lcmQv'
     'Y29udGFpbmVyZC5zb2NrIiwKICAiZXhlYy1vcHRzIjogWyJuYXRpdmUuY2dyb3VwZHJpdmVyPWNncm91cGZzIl0sCiAgImxv'
     'Zy1kcml2ZXIiOiAianNvbi1maWxlIiwKICAibG9nLW9wdHMiOiB7Im1heC1zaXplIjogIjEwbSIsICJtYXgtZmlsZSI6ICIy'
     'In0sCiAgImRlZmF1bHQtYWRkcmVzcy1wb29scyI6IFt7ImJhc2UiOiAiMTcyLjI4LjAuMC8xNiIsICJzaXplIjogMjR9XQp9'
     'Cg=='
     ),
    ('init',
     'IyEvYmluL3NoCiMgUmUtZXhlY3V0ZSB1bmRlciB0aW5pIHNvIG9ycGhhbmVkIGNvbnRhaW5lciBwcm9jZXNzZXMgYXJlIHJl'
     'YXBlZC4KWyAiJCQiIC1lcSAxIF0gJiYgZXhlYyAvdXNyL2xvY2FsL2Jpbi9kb2NrZXItaW5pdCAtLSAiJDAiCiMgU3RhcnQg'
     'dGhlIGRhZW1vbnMgb25seSBvbmNlLCBhcyB0aW5pJ3MgY2hpbGQ6IGEgc2Vjb25kIHJ1biB3b3VsZCByZXBsYWNlIHRoZQoj'
     'IGxpdmUgc25hcHNob3R0ZXIgc29ja2V0LgpbICIkUFBJRCIgLWVxIDEgXSB8fCB7IGVjaG8gJ2FnZW50ZW52LWNvbXBvc2U6'
     'IC9pbml0IG11c3QgcnVuIGFzIHRoZSBndWVzdCBpbml0JyA+JjI7IGV4aXQgMTsgfQojIFByb2Nlc3NlcyBzdGFydGVkIGJ5'
     'IGRvY2tlciBleGVjIGluaGVyaXQgdGhlIGRhZW1vbnMnIHVtYXNrLgp1bWFzayAwMjIKbG9nPS92YXIvbG9nL2FnZW50ZW52'
     'LWNvbXBvc2UKbWtkaXIgLXAgIiRsb2ciICYmIGNobW9kIDcwMCAiJGxvZyIKc3RhcnQoKSB7CiAgICBuYW1lPSQxIHNvY2tl'
     'dD0kMgogICAgc2hpZnQgMgogICAgIiRAIiA+PiIkbG9nLyRuYW1lLmxvZyIgMj4mMSA8L2Rldi9udWxsICYKICAgIHRyaWVz'
     'PTYwMAogICAgdW50aWwgWyAtUyAiJHNvY2tldCIgXTsgZG8KICAgICAgICBpZiBbICIkdHJpZXMiIC1lcSAwIF07IHRoZW4K'
     'ICAgICAgICAgICAgZWNobyAiYWdlbnRlbnYtY29tcG9zZTogJG5hbWUgZGlkIG5vdCBjcmVhdGUgJHNvY2tldDsgc2VlICRs'
     'b2cvJG5hbWUubG9nIiA+JjIKICAgICAgICAgICAgcmV0dXJuIDEKICAgICAgICBmaQogICAgICAgIHRyaWVzPSQoKHRyaWVz'
     'IC0gMSkpCiAgICAgICAgc2xlZXAgMC4xCiAgICBkb25lCn0KIyBOZXZlciByZXN0YXJ0IHRoZSBkYWVtb25zOiB0aGUgc25h'
     'cHNob3R0ZXIga2VlcHMgYWN0aXZlIHNuYXBzaG90cyBpbiBtZW1vcnksCiMgYW5kIFZNIHNuYXBzaG90cyBwcmVzZXJ2ZSB0'
     'aGUgcnVubmluZyBwcm9jZXNzZXMuCnN0YXJ0IHNuYXBzaG90dGVyIC9ydW4vY29udGFpbmVyZC1wbGFpbi1zbmFwc2hvdHRl'
     'ci9zbmFwc2hvdHRlci5zb2NrIC91c3IvbG9jYWwvYmluL3BsYWluLXNuYXBzaG90dGVyICYmCiAgICBzdGFydCBjb250YWlu'
     'ZXJkIC9ydW4vY29udGFpbmVyZC9jb250YWluZXJkLnNvY2sgL3Vzci9sb2NhbC9iaW4vY29udGFpbmVyZCAtLWNvbmZpZyAv'
     'ZXRjL2NvbnRhaW5lcmQvY29uZmlnLnRvbWwgJiYKICAgIHN0YXJ0IGRvY2tlciAvdmFyL3J1bi9kb2NrZXIuc29jayAvdXNy'
     'L2xvY2FsL2Jpbi9kb2NrZXJkIC0tY29uZmlnLWZpbGUgL2V0Yy9kb2NrZXIvZGFlbW9uLmpzb24KIyBTdGF5IGFsaXZlIGV2'
     'ZW4gaWYgYSBkYWVtb24gZmFpbHM6IFBJRCAxIGV4aXRpbmcgd291bGQgcGFuaWMgdGhlIGd1ZXN0IGFuZCB0YWtlCiMgZW52'
     'ZCBhbmQgdGhlc2UgbG9ncyB3aXRoIGl0LiBgYWVudiBjb21wb3NlIHVwYCByZXBvcnRzIERvY2tlciByZWFkaW5lc3MgZmFp'
     'bHVyZXMuCndoaWxlIDo7IGRvIHdhaXQ7IHNsZWVwIDM2MDA7IGRvbmUK'
     ),
    ('plain-snapshotter/go.mod',
     'bW9kdWxlIGdpdGh1Yi5jb20vYW50aHJvcGljL2NvbnRhaW5lcmQtcGxhaW4tc25hcHNob3R0ZXIKCmdvIDEuMjUuMAoKcmVx'
     'dWlyZSAoCglnaXRodWIuY29tL2NvbnRhaW5lcmQvY29udGFpbmVyZCB2MS43LjM2CglnaXRodWIuY29tL2NvbnRhaW5lcmQv'
     'Y29udGFpbmVyZC9hcGkgdjEuOC4wCglnaXRodWIuY29tL2dvb2dsZS91dWlkIHYxLjYuMAoJZ29vZ2xlLmdvbGFuZy5vcmcv'
     'Z3JwYyB2MS44My4yCikKCnJlcXVpcmUgKAoJZ2l0aHViLmNvbS9NaWNyb3NvZnQvZ28td2luaW8gdjAuNi4yIC8vIGluZGly'
     'ZWN0CglnaXRodWIuY29tL01pY3Jvc29mdC9oY3NzaGltIHYwLjExLjcgLy8gaW5kaXJlY3QKCWdpdGh1Yi5jb20vY29udGFp'
     'bmVyZC9jZ3JvdXBzIHYxLjEuMCAvLyBpbmRpcmVjdAoJZ2l0aHViLmNvbS9jb250YWluZXJkL2NvbnRpbnVpdHkgdjAuNC40'
     'IC8vIGluZGlyZWN0CglnaXRodWIuY29tL2NvbnRhaW5lcmQvZXJyZGVmcyB2MC4zLjAgLy8gaW5kaXJlY3QKCWdpdGh1Yi5j'
     'b20vY29udGFpbmVyZC9sb2cgdjAuMS4wIC8vIGluZGlyZWN0CglnaXRodWIuY29tL2NvbnRhaW5lcmQvdHRycGMgdjEuMi43'
     'IC8vIGluZGlyZWN0CglnaXRodWIuY29tL2NvbnRhaW5lcmQvdHlwZXVybC92MiB2Mi4xLjEgLy8gaW5kaXJlY3QKCWdpdGh1'
     'Yi5jb20vZ29nby9wcm90b2J1ZiB2MS4zLjIgLy8gaW5kaXJlY3QKCWdpdGh1Yi5jb20vZ29sYW5nL2dyb3VwY2FjaGUgdjAu'
     'MC4wLTIwMjEwMzMxMjI0NzU1LTQxYmIxOGJmZTlkYSAvLyBpbmRpcmVjdAoJZ2l0aHViLmNvbS9nb29nbGUvZ28tY21wIHYw'
     'LjcuMCAvLyBpbmRpcmVjdAoJZ2l0aHViLmNvbS9tb2J5L3N5cy9tb3VudGluZm8gdjAuNi4yIC8vIGluZGlyZWN0CglnaXRo'
     'dWIuY29tL21vYnkvc3lzL3VzZXJucyB2MC4xLjAgLy8gaW5kaXJlY3QKCWdpdGh1Yi5jb20vb3BlbmNvbnRhaW5lcnMvZ28t'
     'ZGlnZXN0IHYxLjAuMCAvLyBpbmRpcmVjdAoJZ2l0aHViLmNvbS9vcGVuY29udGFpbmVycy9pbWFnZS1zcGVjIHYxLjEuMCAv'
     'LyBpbmRpcmVjdAoJZ2l0aHViLmNvbS9wa2cvZXJyb3JzIHYwLjkuMSAvLyBpbmRpcmVjdAoJZ2l0aHViLmNvbS9zaXJ1cHNl'
     'bi9sb2dydXMgdjEuOS4zIC8vIGluZGlyZWN0CglnaXRodWIuY29tL3N0cmV0Y2hyL3Rlc3RpZnkgdjEuMTEuMSAvLyBpbmRp'
     'cmVjdAoJZ28ub3BlbmNlbnN1cy5pbyB2MC4yNC4wIC8vIGluZGlyZWN0Cglnb2xhbmcub3JnL3gvbmV0IHYwLjU4LjAgLy8g'
     'aW5kaXJlY3QKCWdvbGFuZy5vcmcveC9zeW5jIHYwLjIyLjAgLy8gaW5kaXJlY3QKCWdvbGFuZy5vcmcveC9zeXMgdjAuNDcu'
     'MCAvLyBpbmRpcmVjdAoJZ29sYW5nLm9yZy94L3RleHQgdjAuNDEuMCAvLyBpbmRpcmVjdAoJZ29vZ2xlLmdvbGFuZy5vcmcv'
     'Z2VucHJvdG8gdjAuMC4wLTIwMjMxMjExMjIyOTA4LTk4OWRmMmJmNzBmMyAvLyBpbmRpcmVjdAoJZ29vZ2xlLmdvbGFuZy5v'
     'cmcvZ2VucHJvdG8vZ29vZ2xlYXBpcy9ycGMgdjAuMC4wLTIwMjYwNTI2MTYzNTM4LTNkYzg0YTRhNWFhYSAvLyBpbmRpcmVj'
     'dAoJZ29vZ2xlLmdvbGFuZy5vcmcvcHJvdG9idWYgdjEuMzYuMTEgLy8gaW5kaXJlY3QKKQo='
     ),
    ('plain-snapshotter/go.sum',
     'Y2xvdWQuZ29vZ2xlLmNvbS9nbyB2MC4yNi4wL2dvLm1vZCBoMTphUVVZa1h6VnN1Zk0rRHdGMWFFKzB4ZmNVKzU2SndDYUxp'
     'Y2swQ2xtTVR3PQpnaXRodWIuY29tL0J1cm50U3VzaGkvdG9tbCB2MC4zLjEvZ28ubW9kIGgxOnhIV0NOR2pCNW9xaURyOHpm'
     'bm8zTUh1ZTJIdDVzSUJrc3AwM3FjeWZXTVU9CmdpdGh1Yi5jb20vTWljcm9zb2Z0L2dvLXdpbmlvIHYwLjYuMiBoMTpGMlZR'
     'Z3RhN2VjeEdZTzhrM1paejNSUzhmVklYVnhPTlZVUGxORVJveWZZPQpnaXRodWIuY29tL01pY3Jvc29mdC9nby13aW5pbyB2'
     'MC42LjIvZ28ubW9kIGgxOnlkOE9vRk1MekpibzlnWnE4ajVxYXBzOGJKOWFTaHRFQThJcHQxb0dDdlU9CmdpdGh1Yi5jb20v'
     'TWljcm9zb2Z0L2hjc3NoaW0gdjAuMTEuNyBoMTp2bC9uajNCYXIvQ3ZKU1lvN2dJUVB5UldjOWYzYzZJZVNOYXZCVFNaTlpR'
     'PQpnaXRodWIuY29tL01pY3Jvc29mdC9oY3NzaGltIHYwLjExLjcvZ28ubW9kIGgxOk1WOHhNZm1FQ2psNUhkTzdVLzMvaEZW'
     'bmttU0JqQWptQTA5ZDRiRXhLY1U9CmdpdGh1Yi5jb20vY2Vuc3VzLWluc3RydW1lbnRhdGlvbi9vcGVuY2Vuc3VzLXByb3Rv'
     'IHYwLjIuMS9nby5tb2QgaDE6ZjZLUG1pcm9qeEtBMTJybnlxT0E1QkJMNE85ODNPZmVHUHFqSFdTVG5lVT0KZ2l0aHViLmNv'
     'bS9jZXNwYXJlL3h4aGFzaC92MiB2Mi4zLjAgaDE6VUw4MTV4VTlTcXNGbGlienVnZ3pqWGhvZzdiTDZvWDlCYk5abkwyVUZ2'
     'cz0KZ2l0aHViLmNvbS9jZXNwYXJlL3h4aGFzaC92MiB2Mi4zLjAvZ28ubW9kIGgxOlZHWDBEUTNRNmtXaTdBb0FlWkR0aDMv'
     'ajNCRnRPWlI1WExGR2djcmpDT3M9CmdpdGh1Yi5jb20vY2xpZW50OS9taXNzcGVsbCB2MC4zLjQvZ28ubW9kIGgxOnFqNmpJ'
     'Q0MzUTd6Rlp2VldvN0tMQXpDM3l4NUc3a3l2U0RrYzkwcHBQeXc9CmdpdGh1Yi5jb20vY25jZi91ZHBhL2dvIHYwLjAuMC0y'
     'MDE5MTIwOTA0Mjg0MC0yNjlkNGQ0NjhmNmYvZ28ubW9kIGgxOk04TTYrdFpxYUdYWkpqZlg1M2U2NDkxMXhaUVY1Sll3bVRl'
     'WFBXK2s4U2M9CmdpdGh1Yi5jb20vY29udGFpbmVyZC9jZ3JvdXBzIHYxLjEuMCBoMTp2OHJFV0ZsNkVvcUhCK3N3Vk5qVm9D'
     'SkU4bzNqWDdlOG5xQkdQTGFERkJNPQpnaXRodWIuY29tL2NvbnRhaW5lcmQvY2dyb3VwcyB2MS4xLjAvZ28ubW9kIGgxOjZw'
     'cEJjYmgvTk9PVVUrZE1LcnlrZ2FCbks5bENJQnhIcUpER3dzYTFtSXc9CmdpdGh1Yi5jb20vY29udGFpbmVyZC9jb250YWlu'
     'ZXJkIHYxLjcuMzYgaDE6SHlNc09HNWttcDFMUXNHenF3STZUczA2VDRWcFlaYnN6ZkRaWUIwYlc1dz0KZ2l0aHViLmNvbS9j'
     'b250YWluZXJkL2NvbnRhaW5lcmQgdjEuNy4zNi9nby5tb2QgaDE6b3pJLy8wVG9tVENMUGhRUkVueDBJWERJUU1nK0ZrN3lU'
     'dGc5Zk52VThFUT0KZ2l0aHViLmNvbS9jb250YWluZXJkL2NvbnRhaW5lcmQvYXBpIHYxLjguMCBoMTpoVlROSktSOGZNYy8y'
     'VGl3NjBaUmlqbnROTWQxVStKVk15VFJkc0QyYlMwPQpnaXRodWIuY29tL2NvbnRhaW5lcmQvY29udGFpbmVyZC9hcGkgdjEu'
     'OC4wL2dvLm1vZCBoMTpkRnY0bHQ2UzIwd1R1L2hNY1A0MzUwUkw4N3FQV0xWYS9PSE93bW1kblljPQpnaXRodWIuY29tL2Nv'
     'bnRhaW5lcmQvY29udGludWl0eSB2MC40LjQgaDE6L2ZOVmZUSjd3SWwvWVBNSGpmKzVIMzJ1RmhsNjNKdWNCMzRQbENwTUtJ'
     'ST0KZ2l0aHViLmNvbS9jb250YWluZXJkL2NvbnRpbnVpdHkgdjAuNC40L2dvLm1vZCBoMTovbE5KdnRKS1VRU3RCenBWUTEr'
     'cmFzWE8xTEFXdFVRc3NrMjhFWnZKM25FPQpnaXRodWIuY29tL2NvbnRhaW5lcmQvZXJyZGVmcyB2MC4zLjAgaDE6RlNaZ0dP'
     'ZUs0eXVULytEbkYwNy9PbGRlL3E0S0JvTXNhYW1oWHhJTURwND0KZ2l0aHViLmNvbS9jb250YWluZXJkL2VycmRlZnMgdjAu'
     'My4wL2dvLm1vZCBoMTorWUJZSWR0c25GNEl3Nm5XWmhKY3FHU2cvZHd2Vjd0eUova0NreUoyaytNPQpnaXRodWIuY29tL2Nv'
     'bnRhaW5lcmQvbG9nIHYwLjEuMCBoMTpUQ0p0N2lvTTJjci90ZlI4R1BiR2Y5L1ZSQVg4RDJCNFBqekNwZlg1NDBJPQpnaXRo'
     'dWIuY29tL2NvbnRhaW5lcmQvbG9nIHYwLjEuMC9nby5tb2QgaDE6VlJSZjA5YTdtSERJUmV6VktUUkNyT3E3OHY1NzdHWHEz'
     'YlNhM0VocnpWbz0KZ2l0aHViLmNvbS9jb250YWluZXJkL3R0cnBjIHYxLjIuNyBoMTpxSXJyb1F2dU9MOUhRMVg2S0hlMm9o'
     'YzdwK0hQLzBWRTZYUFU3ZWxKUnFRPQpnaXRodWIuY29tL2NvbnRhaW5lcmQvdHRycGMgdjEuMi43L2dvLm1vZCBoMTpZQ1hI'
     'c2IzMmYrU3E1LzcyeEh1YmRpSlJRWTlpbkw0YTRaUXJBYk4xcTlvPQpnaXRodWIuY29tL2NvbnRhaW5lcmQvdHlwZXVybC92'
     'MiB2Mi4xLjEgaDE6M1E0UHQ3aThuWXd5MkttUVdJdzIrMWhUdndURS82dzlGcWN0dEFUUE8vND0KZ2l0aHViLmNvbS9jb250'
     'YWluZXJkL3R5cGV1cmwvdjIgdjIuMS4xL2dvLm1vZCBoMTpJRHAySkZ2YndaMzFIOGRRYkVJWTdzRGwyTDNvM0haajFoc1NR'
     'bHl3a1EwPQpnaXRodWIuY29tL2RhdmVjZ2gvZ28tc3BldyB2MS4xLjAvZ28ubW9kIGgxOko3WThZY1cyTmloc2dtVm8vbXYz'
     'bEF3bC9za09ONGlMSGpTc0krYzVIMzg9CmdpdGh1Yi5jb20vZGF2ZWNnaC9nby1zcGV3IHYxLjEuMSBoMTp2ajlqL3UxYnFu'
     'dkNFZkpPd1VodGxPQVJxczMrcmtIWVkxM2pZV1RVOTdjPQpnaXRodWIuY29tL2RhdmVjZ2gvZ28tc3BldyB2MS4xLjEvZ28u'
     'bW9kIGgxOko3WThZY1cyTmloc2dtVm8vbXYzbEF3bC9za09ONGlMSGpTc0krYzVIMzg9CmdpdGh1Yi5jb20vZW52b3lwcm94'
     'eS9nby1jb250cm9sLXBsYW5lIHYwLjkuMC9nby5tb2QgaDE6WVRsLzltTmFDd2tSdm02ZDFhMkMzeW1GY2VZL0RDQlZ2c0to'
     'UkYwaUVBND0KZ2l0aHViLmNvbS9lbnZveXByb3h5L2dvLWNvbnRyb2wtcGxhbmUgdjAuOS4xLTAuMjAxOTEwMjYyMDU4MDUt'
     'NWY4YmEyOGQ0NDczL2dvLm1vZCBoMTpZVGwvOW1OYUN3a1J2bTZkMWEyQzN5bUZjZVkvRENCVnZzS2hSRjBpRUE0PQpnaXRo'
     'dWIuY29tL2Vudm95cHJveHkvZ28tY29udHJvbC1wbGFuZSB2MC45LjQvZ28ubW9kIGgxOjZycHVBZENaTDM5N3MzcFlvWWNM'
     'Z3UxbUlsUlU4QW01RnVKUDA1Y0NNOTg9CmdpdGh1Yi5jb20vZW52b3lwcm94eS9wcm90b2MtZ2VuLXZhbGlkYXRlIHYwLjEu'
     'MC9nby5tb2QgaDE6aVNteGN5anFUc0pwSTJSNE5hRE43K2tOMlZFVW5LL3BjQmxtZXNBckY3Yz0KZ2l0aHViLmNvbS9nby1s'
     'b2dyL2xvZ3IgdjEuNC4zIGgxOkNqbkRsSHE4aWtmNkU0OTJxNmVLYm9HT0MwVDhDRGFPdmtIQ0lnOGlkRUk9CmdpdGh1Yi5j'
     'b20vZ28tbG9nci9sb2dyIHYxLjQuMy9nby5tb2QgaDE6OVQxMDRHenlyVGlnRklyOHd0NW1CcmN0SE1pbTBOYjJITEdybVE0'
     'MEt2WT0KZ2l0aHViLmNvbS9nby1sb2dyL3N0ZHIgdjEuMi4yIGgxOmhTV3hIb3FUZ1cyUzJxR2MwTFRBSTU2M0taNVlLWVJo'
     'VDNNRktaTWJqYWc9CmdpdGh1Yi5jb20vZ28tbG9nci9zdGRyIHYxLjIuMi9nby5tb2QgaDE6bU1vL3Z0Qk81ZFliZWhSRW9l'
     'eTZYVUt5L2VTdW1qQ0N2ZURwUnJlNFZLRT0KZ2l0aHViLmNvbS9nb2dvL3Byb3RvYnVmIHYxLjMuMiBoMTpPdjFjdmM1OFVG'
     'M2I1WGpCblp2NytvcGNUY1FGWmViWWpXemkzNHZkbTRRPQpnaXRodWIuY29tL2dvZ28vcHJvdG9idWYgdjEuMy4yL2dvLm1v'
     'ZCBoMTpQMVhpT0QzZEN3SUtVRFFZUHk3MkQ4TFl5SEwyWVBZcnBTMnM2OU5aVjhRPQpnaXRodWIuY29tL2dvbGFuZy9nbG9n'
     'IHYwLjAuMC0yMDE2MDEyNjIzNTMwOC0yM2RlZjRlNmMxNGIvZ28ubW9kIGgxOlNCSDd5Z3hpOHBmVWxhT2tNTXVBUXRQSVVG'
     'OGVjV1A1SUVsL0NSN1ZQMlE9CmdpdGh1Yi5jb20vZ29sYW5nL2dyb3VwY2FjaGUgdjAuMC4wLTIwMjAwMTIxMDQ1MTM2LThj'
     'OWYwM2E4ZTU3ZS9nby5tb2QgaDE6Y0lnNGVydVRyWDFEK2c4OGZ6UlhVNU9kTmZhTSs5SWN4c1UxNEZ6WTdIYz0KZ2l0aHVi'
     'LmNvbS9nb2xhbmcvZ3JvdXBjYWNoZSB2MC4wLjAtMjAyMTAzMzEyMjQ3NTUtNDFiYjE4YmZlOWRhIGgxOm9JNXhDcXNDbzU2'
     'NGw4aU5VK0R3QjVlcHhtc2FxQityaEdMMG01anRZcUU9CmdpdGh1Yi5jb20vZ29sYW5nL2dyb3VwY2FjaGUgdjAuMC4wLTIw'
     'MjEwMzMxMjI0NzU1LTQxYmIxOGJmZTlkYS9nby5tb2QgaDE6Y0lnNGVydVRyWDFEK2c4OGZ6UlhVNU9kTmZhTSs5SWN4c1Ux'
     'NEZ6WTdIYz0KZ2l0aHViLmNvbS9nb2xhbmcvbW9jayB2MS4xLjEvZ28ubW9kIGgxOm9UWXVJeE9yWnd0UGllQytIMXVBSHBj'
     'TEZuRXlBR1ZETC9rNDdKZmJtMEE9CmdpdGh1Yi5jb20vZ29sYW5nL3Byb3RvYnVmIHYxLjIuMC9nby5tb2QgaDE6NmxRbTc5'
     'YitsWGlNZnZnL2NabTBTR29maklDcVZCVXRyUDV5Sk1tSUMxVT0KZ2l0aHViLmNvbS9nb2xhbmcvcHJvdG9idWYgdjEuMy4y'
     'L2dvLm1vZCBoMTo2bFFtNzliK2xYaU1mdmcvY1ptMFNHb2ZqSUNxVkJVdHJQNXlKTW1JQzFVPQpnaXRodWIuY29tL2dvbGFu'
     'Zy9wcm90b2J1ZiB2MS40LjAtcmMuMS9nby5tb2QgaDE6Y2VheFVmZUhkQzQwd1dzd2QvUDZJR2dNYUszWXBLaTVqODNXcGUz'
     'RUh3OD0KZ2l0aHViLmNvbS9nb2xhbmcvcHJvdG9idWYgdjEuNC4wLXJjLjEuMC4yMDIwMDIyMTIzNDYyNC02N2Q0MWQzOGMy'
     'MDgvZ28ubW9kIGgxOnhLQVdIZTBGNWVuZVdYRlYzRXVYVkRUQ21oK0p1QktZMGxpMGFNeVhBVEE9CmdpdGh1Yi5jb20vZ29s'
     'YW5nL3Byb3RvYnVmIHYxLjQuMC1yYy4yL2dvLm1vZCBoMTpMbEV6TWo0QWhBN3JDQUdlNEtNQkR2SkkrQXdzdHJVcFZOekVB'
     'MDNQcHJzPQpnaXRodWIuY29tL2dvbGFuZy9wcm90b2J1ZiB2MS40LjAtcmMuNC4wLjIwMjAwMzEzMjMxOTQ1LWI4NjAzMjNm'
     'MDlkMC9nby5tb2QgaDE6V1UzYzhLY2tROUFGZSt5Rnd0OXNXVlJLQ1ZJeU45Y1BIQkpTTm5iTDY3dz0KZ2l0aHViLmNvbS9n'
     'b2xhbmcvcHJvdG9idWYgdjEuNC4wL2dvLm1vZCBoMTpqb2RVdkt3V2JZYUVzYWREazVGd2U1Yzc3TGlOS1ZPOUlEdnFHMkt1'
     'RFgwPQpnaXRodWIuY29tL2dvbGFuZy9wcm90b2J1ZiB2MS40LjEvZ28ubW9kIGgxOlU4ZnB2TXJjbXk1cFpyTksxbHQ0eENz'
     'R3ZweVdRL1ZWdjZRRHM4VWpvWDg9CmdpdGh1Yi5jb20vZ29sYW5nL3Byb3RvYnVmIHYxLjQuMy9nby5tb2QgaDE6b0RvdXBN'
     'QU84T3ZDSldBY2tvMEdHR0lnUjZSNm9jSVlic1N3NzM1clJ3ST0KZ2l0aHViLmNvbS9nb2xhbmcvcHJvdG9idWYgdjEuNS4w'
     'L2dvLm1vZCBoMTpGc09OVlJBUzlUN3NJK0xJVW1XVGZjWWtITzRhSVd3emhjYVNBb0pPZklrPQpnaXRodWIuY29tL2dvbGFu'
     'Zy9wcm90b2J1ZiB2MS41LjQgaDE6aTdlSkw4cVpUcFNFWE9QVHhOS2hBU1lwTW4rOGU1UTZBZG5kVmExZFdlaz0KZ2l0aHVi'
     'LmNvbS9nb2xhbmcvcHJvdG9idWYgdjEuNS40L2dvLm1vZCBoMTpsblRpTEE4V2E0UldSY0lVa3J0U1ZhNW5SaHNFR0JnNDhm'
     'RDZyU3M3eHBzPQpnaXRodWIuY29tL2dvb2dsZS9nby1jbXAgdjAuMi4wL2dvLm1vZCBoMTpvWHpmTW9wSzhKQWpsWTl4RjR2'
     'SFNWQVNhMHlMeVg3U250TE81YXFSSzBNPQpnaXRodWIuY29tL2dvb2dsZS9nby1jbXAgdjAuMy4wL2dvLm1vZCBoMTo4UXFj'
     'RGd6clVxbFViL0cyUFFUV2l1ZUdvenVSMTg4NGdkZE15d2s2aUxVPQpnaXRodWIuY29tL2dvb2dsZS9nby1jbXAgdjAuMy4x'
     'L2dvLm1vZCBoMTo4UXFjRGd6clVxbFViL0cyUFFUV2l1ZUdvenVSMTg4NGdkZE15d2s2aUxVPQpnaXRodWIuY29tL2dvb2ds'
     'ZS9nby1jbXAgdjAuNC4wL2dvLm1vZCBoMTp2OGRUZExiTUcya0ljL3ZKdmwrZjY1VjIyZGJrWGJvd0U2amdUL2dOQnhFPQpn'
     'aXRodWIuY29tL2dvb2dsZS9nby1jbXAgdjAuNS4wL2dvLm1vZCBoMTp2OGRUZExiTUcya0ljL3ZKdmwrZjY1VjIyZGJrWGJv'
     'd0U2amdUL2dOQnhFPQpnaXRodWIuY29tL2dvb2dsZS9nby1jbXAgdjAuNS4zL2dvLm1vZCBoMTp2OGRUZExiTUcya0ljL3ZK'
     'dmwrZjY1VjIyZGJrWGJvd0U2amdUL2dOQnhFPQpnaXRodWIuY29tL2dvb2dsZS9nby1jbXAgdjAuNS41L2dvLm1vZCBoMTp2'
     'OGRUZExiTUcya0ljL3ZKdmwrZjY1VjIyZGJrWGJvd0U2amdUL2dOQnhFPQpnaXRodWIuY29tL2dvb2dsZS9nby1jbXAgdjAu'
     'Ny4wIGgxOndrODM4MkVUc3Y0SllVWndJc242WXBZaVdpQnNZTFNKaVRzeUJ5YlZ1Tjg9CmdpdGh1Yi5jb20vZ29vZ2xlL2dv'
     'LWNtcCB2MC43LjAvZ28ubW9kIGgxOnBYaXFtblNBOTJPSEVFYTlIWEwyVzRFN2xmOUp6Q21HVlVkZ2pYM04vaVU9CmdpdGh1'
     'Yi5jb20vZ29vZ2xlL3V1aWQgdjEuMS4yL2dvLm1vZCBoMTpUSXlQWmU0TWdxdmZlWURCRmVkTW9HR3BFdy9McU9lYU9UK25o'
     'eFUreUhvPQpnaXRodWIuY29tL2dvb2dsZS91dWlkIHYxLjYuMCBoMTpOSXZhSkRNT3NqSEE4bjFqQWhMU2d6ckF6eTFIZ3Ir'
     'aE5yYjU3ZSs5NEYwPQpnaXRodWIuY29tL2dvb2dsZS91dWlkIHYxLjYuMC9nby5tb2QgaDE6VEl5UFplNE1ncXZmZVlEQkZl'
     'ZE1vR0dwRXcvTHFPZWFPVCtuaHhVK3lIbz0KZ2l0aHViLmNvbS9raXNpZWxrL2VycmNoZWNrIHYxLjUuMC9nby5tb2QgaDE6'
     'cEZ4Z3lvQkM3YlNhQndQZ2ZLZGtMZDVYMjVxckRsNExXVUkyYm5wQkNyOD0KZ2l0aHViLmNvbS9raXNpZWxrL2dvdG9vbCB2'
     'MS4wLjAvZ28ubW9kIGgxOlhoS2FPK01GRldjdmtJUy90UWNSazAxbTFGNUlSRnN3TGVRK29RSE5jY2s9CmdpdGh1Yi5jb20v'
     'bW9ieS9zeXMvbW91bnRpbmZvIHYwLjYuMiBoMTpCekpqb3JlRDVCTUZObUQ5UnVzNmdkZDFwTHVlY09GUHQ4d0MrVnlnbDc4'
     'PQpnaXRodWIuY29tL21vYnkvc3lzL21vdW50aW5mbyB2MC42LjIvZ28ubW9kIGgxOklKYjZKUWVPa2xjZE1VOUY1eFE4WkFM'
     'RCtDVXI1VmxHcHd0WCtWRTBycEk9CmdpdGh1Yi5jb20vbW9ieS9zeXMvdXNlcm5zIHYwLjEuMCBoMTp0VkxYa0ZPeFZ1OUE2'
     'NC95aDU5c2xIVnY5YWhPOVVJZXY0Slp1c09MRy9nPQpnaXRodWIuY29tL21vYnkvc3lzL3VzZXJucyB2MC4xLjAvZ28ubW9k'
     'IGgxOklIVVlndS9rYW82TjhZWmxwOUNmNDQ0eVNTdkNtRGxtelVjWWZESE9sMjg9CmdpdGh1Yi5jb20vb3BlbmNvbnRhaW5l'
     'cnMvZ28tZGlnZXN0IHYxLjAuMCBoMTphcE9VV3M1MVc1UGxodXlHeXo5RkNlZUJJT1VEQS82blc4T2kveU9oaDVVPQpnaXRo'
     'dWIuY29tL29wZW5jb250YWluZXJzL2dvLWRpZ2VzdCB2MS4wLjAvZ28ubW9kIGgxOjBKemxNa2owVFJ6UVpmSmtWdnpiUDBI'
     'QlIzSUt6RXJudjJCTkc0VzRNQU09CmdpdGh1Yi5jb20vb3BlbmNvbnRhaW5lcnMvaW1hZ2Utc3BlYyB2MS4xLjAgaDE6OFNH'
     'Ny92d0FMbjU0bFZCLzB5Wi9NTXdoRnJQWXRwRUhRYjJJcFdzQ3p1Zz0KZ2l0aHViLmNvbS9vcGVuY29udGFpbmVycy9pbWFn'
     'ZS1zcGVjIHYxLjEuMC9nby5tb2QgaDE6VzRzNHNGVE1hQmVLMUJRTFhiRzRBZE0yc3pkbjg1UFk3NVJJODNOclRyTT0KZ2l0'
     'aHViLmNvbS9wa2cvZXJyb3JzIHYwLjkuMSBoMTpGRUJMeDF6UzIxNG93cGp5N3FzQmVpeGJVUmt1aFFBd3JLNVV3TEdUd3Q0'
     'PQpnaXRodWIuY29tL3BrZy9lcnJvcnMgdjAuOS4xL2dvLm1vZCBoMTpid2F3eGZIQkZOVitMMmhVcDFySEFEdWZWM0lNdG5E'
     'UmRmMXI1TklORWwwPQpnaXRodWIuY29tL3BtZXphcmQvZ28tZGlmZmxpYiB2MS4wLjAgaDE6NERCd0RFME5HeVFvQkhiTFFZ'
     'UHdTVVBvQ01XUjVCRXpJay9mMWxaYkFRTT0KZ2l0aHViLmNvbS9wbWV6YXJkL2dvLWRpZmZsaWIgdjEuMC4wL2dvLm1vZCBo'
     'MTppS0g3N2tvRmhZeFRLMXBjUm5rS2txZlRvZ3NiZzdnWk5WWTRzUkRZWi80PQpnaXRodWIuY29tL3Byb21ldGhldXMvY2xp'
     'ZW50X21vZGVsIHYwLjAuMC0yMDE5MDgxMjE1NDI0MS0xNGZlMGQxYjAxZDQvZ28ubW9kIGgxOnhNSTE1QTBVUHNEc0VLc01O'
     'OXl4ZW1Jb1lrNlRtMkMxR3RZR2RmR3R0cUE9CmdpdGh1Yi5jb20vcHJvbWV0aGV1cy9wcm9jZnMgdjAuMTAuMSBoMTprWUsx'
     'VmEvWU1sdXR6Q0dhenN3b0hLby8vdFpWbEZwS1loK1B5bXppVUFnPQpnaXRodWIuY29tL3Byb21ldGhldXMvcHJvY2ZzIHYw'
     'LjEwLjEvZ28ubW9kIGgxOm53Tm0yYU9DQVl3OHVUUi85YldSUkVrWkZ4QVVjV3pQSFdKcStYQkIvRk09CmdpdGh1Yi5jb20v'
     'c2lydXBzZW4vbG9ncnVzIHYxLjkuMyBoMTpkdWVVUUoxQzJxOW9FM0Y3d3ZtU0dBYVZ0VG1VaXpSZXU2ZmpOOHVxemJRPQpn'
     'aXRodWIuY29tL3NpcnVwc2VuL2xvZ3J1cyB2MS45LjMvZ28ubW9kIGgxOm5hSEx1TG9EaVA0akhObzlSMHNDQk10V0dlSXBy'
     'b2I3NG1Wc0lUNHFZRVE9CmdpdGh1Yi5jb20vc3RyZXRjaHIvb2JqeCB2MC4xLjAvZ28ubW9kIGgxOkhGa1k5MTZJRityd2RE'
     'Zk1Ba1Y3T3R3dXFCVnpyRThHUjZHRngrd0V4TUU9CmdpdGh1Yi5jb20vc3RyZXRjaHIvb2JqeCB2MC40LjAvZ28ubW9kIGgx'
     'Oll2SEkwankyaG9NakIrVVd3djcxVkpROWlzU2NLVC9UcUp6VlNTdDg5WXc9CmdpdGh1Yi5jb20vc3RyZXRjaHIvb2JqeCB2'
     'MC41LjAvZ28ubW9kIGgxOlloK3RvNDhFc0dFZll1YUhEelhQY0UzeGhUa3g3M0VobUNHVXBFT2dsS289CmdpdGh1Yi5jb20v'
     'c3RyZXRjaHIvdGVzdGlmeSB2MS43LjAvZ28ubW9kIGgxOjZGcThvUmNSNTNycnk5MDB6TXFKalJSaXhyd1gzS1g5NjIvaC9X'
     'd2p0ZWc9CmdpdGh1Yi5jb20vc3RyZXRjaHIvdGVzdGlmeSB2MS43LjEvZ28ubW9kIGgxOjZGcThvUmNSNTNycnk5MDB6TXFK'
     'alJSaXhyd1gzS1g5NjIvaC9Xd2p0ZWc9CmdpdGh1Yi5jb20vc3RyZXRjaHIvdGVzdGlmeSB2MS44LjAvZ28ubW9kIGgxOnlO'
     'akhnNFVvbmlsc3NXWjhpYVNqMU9Dci92SG5la1BSa29PK2tkTVUrTVU9CmdpdGh1Yi5jb20vc3RyZXRjaHIvdGVzdGlmeSB2'
     'MS44LjEvZ28ubW9kIGgxOncyTFBDSUt3V3dTZlkyemVkdTAra2VoSm9xR2N0aVZJMjlvNmZ6cnk3dTQ9CmdpdGh1Yi5jb20v'
     'c3RyZXRjaHIvdGVzdGlmeSB2MS4xMS4xIGgxOjdzMmlHQnpwNUV3UjcvYUlacjhhbzUrZHJhM3dpUXlLampGdXZnVkt1N1U9'
     'CmdpdGh1Yi5jb20vc3RyZXRjaHIvdGVzdGlmeSB2MS4xMS4xL2dvLm1vZCBoMTp3WndmVzNzY0xnUksrMjNnTzY1UVplZktw'
     'S1FSbmZ6NnNEOTgxTm00QjZVPQpnaXRodWIuY29tL3l1aW4vZ29sZG1hcmsgdjEuMS4yNy9nby5tb2QgaDE6M2hYOGd6WXV5'
     'VkFac3hsME1SZ0dUSkVtUUJGY05UcGhZaDlkZWNZU2I3ND0KZ2l0aHViLmNvbS95dWluL2dvbGRtYXJrIHYxLjIuMS9nby5t'
     'b2QgaDE6M2hYOGd6WXV5VkFac3hsME1SZ0dUSkVtUUJGY05UcGhZaDlkZWNZU2I3ND0KZ28ub3BlbmNlbnN1cy5pbyB2MC4y'
     'NC4wIGgxOnk3M3VTVTZKMTU3UU1QMmtuMnIzMHZ3VzFBMlcyV0Z3U0NHbkFWeGVhRDA9CmdvLm9wZW5jZW5zdXMuaW8gdjAu'
     'MjQuMC9nby5tb2QgaDE6dk5LOEc5cDdhQWl2a2Jtb3JmNHYrN0hneCtaczB5WSswZk90Z0JmalFLbz0KZ28ub3BlbnRlbGVt'
     'ZXRyeS5pby9hdXRvL3NkayB2MS4yLjEgaDE6alhzbko0TG1ucWQxMWt3a0JWMkxnTG9GTVpLaXpiQ2k1Zk5aL2lwYVo2ND0K'
     'Z28ub3BlbnRlbGVtZXRyeS5pby9hdXRvL3NkayB2MS4yLjEvZ28ubW9kIGgxOktSVGorYU9hRWxhTGkrd1cxa08vRFpSWHdr'
     'RjRDNXhQYkVlM1ppSWhON1k9CmdvLm9wZW50ZWxlbWV0cnkuaW8vb3RlbCB2MS40NC4wIGgxOkpqd0htSHBBNGlaM3dCeGx1'
     'dTJmYmJFN2o0a3FsRThqWHlBeVBYSDdIcVU9CmdvLm9wZW50ZWxlbWV0cnkuaW8vb3RlbCB2MS40NC4wL2dvLm1vZCBoMTpC'
     'TWdqVEhMOVdQUmxSakwyb1pDQlRMNHdoQ0d0WGNoMkg0QmhPUElBeVljPQpnby5vcGVudGVsZW1ldHJ5LmlvL290ZWwvbWV0'
     'cmljIHYxLjQ0LjAgaDE6MXcwZ0lMVGNIZHIzWUkraXhMeWplbXdyVm5zTVVSYlRaRnJTWUNkRGRtYz0KZ28ub3BlbnRlbGVt'
     'ZXRyeS5pby9vdGVsL21ldHJpYyB2MS40NC4wL2dvLm1vZCBoMTo4TzdoYW5FUEJOZ0VNbXliRDNzMlZCS2NnV09Dc0E2dHpI'
     'QlBPREFpcXVvPQpnby5vcGVudGVsZW1ldHJ5LmlvL290ZWwvc2RrIHYxLjQ0LjAgaDE6bkhZd2I5bEsrZkpQVS9kblQ2czdX'
     'N1o4aXRNV3lxcm5WZmJoZVZZclo1OD0KZ28ub3BlbnRlbGVtZXRyeS5pby9vdGVsL3NkayB2MS40NC4wL2dvLm1vZCBoMTpP'
     'c3V5ZGQzU2U3NG5xakFLeGlkNzRONWVDK2pmRXFmVGVnSFJucTU4b0swPQpnby5vcGVudGVsZW1ldHJ5LmlvL290ZWwvc2Rr'
     'L21ldHJpYyB2MS40NC4wIGgxOjNMbEtnSStWamJWc2pOUkZaSlpBSjMwV2pYQzVWa05Sa3M2c2kwOWlFZkk9CmdvLm9wZW50'
     'ZWxlbWV0cnkuaW8vb3RlbC9zZGsvbWV0cmljIHYxLjQ0LjAvZ28ubW9kIGgxOjVCNXBNQVJuWHhLaGx0b29PNHhVdUNCb3Js'
     'NjVhNEVwblRhbE9icU9pZ0E9CmdvLm9wZW50ZWxlbWV0cnkuaW8vb3RlbC90cmFjZSB2MS40NC4wIGgxOmp4RjVDc0dZQ2U3'
     'NE1DUngyWDRnN1dzWS9WQktScXFwTnZYbFgvNmd0SWs9CmdvLm9wZW50ZWxlbWV0cnkuaW8vb3RlbC90cmFjZSB2MS40NC4w'
     'L2dvLm1vZCBoMTpvTGwxanJNUUFWbzZ2M0dBZ2dOKzFWSDlWSXo5aVVTdlc1M3NXMVE4UElFPQpnb2xhbmcub3JnL3gvY3J5'
     'cHRvIHYwLjAuMC0yMDE5MDMwODIyMTcxOC1jMjg0M2UwMWQ5YTIvZ28ubW9kIGgxOmRqTmdjRXIxL0MwNUFDa2cxaUxmaUpV'
     'NUVwNjFRVWtHVzhxcGRzc0kwK3c9CmdvbGFuZy5vcmcveC9jcnlwdG8gdjAuMC4wLTIwMTkxMDExMTkxNTM1LTg3ZGM4OWYw'
     'MTU1MC9nby5tb2QgaDE6eWlnRlU5dnFIellpRThVbXZLZWNha0VKamRuV2ozamo0OTlsbkZja2ZDST0KZ29sYW5nLm9yZy94'
     'L2NyeXB0byB2MC4wLjAtMjAyMDA2MjIyMTM2MjMtNzViMjg4MDE1YWM5L2dvLm1vZCBoMTpMeklQTVFmeU1OaGhHUGhVa1lP'
     'czVLcEw0VThyTEtlbVgxeUdMaERnVXRvPQpnb2xhbmcub3JnL3gvZXhwIHYwLjAuMC0yMDE5MDEyMTE3MjkxNS01MDlmZWJl'
     'Zjg4YTQvZ28ubW9kIGgxOkNKMGFXU00wNTcyMDNMZjZJTCtmOVQxaVQ5R0J5RHhmWktBUVRDUjNrUUE9CmdvbGFuZy5vcmcv'
     'eC9saW50IHYwLjAuMC0yMDE4MTAyNjE5MzAwNS1jNjcwMDJjYjMxYzMvZ28ubW9kIGgxOlVWZG5EMUdtNnhIUk5DWVRrUlUy'
     'L2pFdWxmSDM4S2NJV3lwL0dBTWd2b0U9CmdvbGFuZy5vcmcveC9saW50IHYwLjAuMC0yMDE5MDIyNzE3NDMwNS01YjNlNmE1'
     'NWM5NjEvZ28ubW9kIGgxOndlaG91TmEzbE53YVdYY3Z4c001WXhRNXlRbFZDNGEwS0FNQ3VzWHBQb1U9CmdvbGFuZy5vcmcv'
     'eC9saW50IHYwLjAuMC0yMDE5MDMxMzE1MzcyOC1kMDEwMGI2YmQ4YjMvZ28ubW9kIGgxOjZTVzBIQ2ovZzExRmdZdEhsZ1VZ'
     'VXdDa0lmZU9GODlvY0lSekdPLzh2a2M9CmdvbGFuZy5vcmcveC9tb2QgdjAuMi4wL2dvLm1vZCBoMTpzMFFzajFBQ3Q5ZVBw'
     'L2hNeXBNM2ZsNGZacVJFV0p3ZFlERXFoUmlaWlVBPQpnb2xhbmcub3JnL3gvbW9kIHYwLjMuMC9nby5tb2QgaDE6czBRc2ox'
     'QUN0OWVQcC9oTXlwTTNmbDRmWnFSRVdKd2RZREVxaFJpWlpVQT0KZ29sYW5nLm9yZy94L25ldCB2MC4wLjAtMjAxODA3MjQy'
     'MzQ4MDMtMzY3M2U0MGJhMjI1L2dvLm1vZCBoMTptTDFOL1QzdGFRSGtEWHM3M3JaSnd0VWhGM3czZnRtd3dzcTBCVW1BUnM0'
     'PQpnb2xhbmcub3JnL3gvbmV0IHYwLjAuMC0yMDE4MDgyNjAxMjM1MS04YTQxMGU3YjYzOGQvZ28ubW9kIGgxOm1MMU4vVDN0'
     'YVFIa0RYczczclpKd3RVaEYzdzNmdG13d3NxMEJVbUFSczQ9CmdvbGFuZy5vcmcveC9uZXQgdjAuMC4wLTIwMTkwMjEzMDYx'
     'MTQwLTNhMjI2NTBjNjZiZC9nby5tb2QgaDE6bUwxTi9UM3RhUUhrRFhzNzNyWkp3dFVoRjN3M2Z0bXd3c3EwQlVtQVJzND0K'
     'Z29sYW5nLm9yZy94L25ldCB2MC4wLjAtMjAxOTAzMTExODMzNTMtZDg4ODc3MTc2MTVhL2dvLm1vZCBoMTp0OUhHdGY4SE9O'
     'eDVlVDJydG43cTZlVHFJQ1lxVVZuS3MzdGhKbzNRcGxnPQpnb2xhbmcub3JnL3gvbmV0IHYwLjAuMC0yMDE5MDQwNDIzMjMx'
     'NS1lYjViY2I1MWYyYTMvZ28ubW9kIGgxOnQ5SEd0ZjhIT054NWVUMnJ0bjdxNmVUcUlDWXFVVm5LczN0aEpvM1FwbGc9Cmdv'
     'bGFuZy5vcmcveC9uZXQgdjAuMC4wLTIwMTkwNjIwMjAwMjA3LTNiMDQ2MWVlYzg1OS9nby5tb2QgaDE6ejVDUlZUVFRtQUo2'
     'NzdUekxMR1UrMGJqUE8wTGt1T0xpNC81R3RKV3Mvcz0KZ29sYW5nLm9yZy94L25ldCB2MC4wLjAtMjAyMDAyMjYxMjEwMjgt'
     'MGRlMGNjZTAxNjliL2dvLm1vZCBoMTp6NUNSVlRUVG1BSjY3N1R6TExHVSswYmpQTzBMa3VPTGk0LzVHdEpXcy9zPQpnb2xh'
     'bmcub3JnL3gvbmV0IHYwLjAuMC0yMDIwMTAyMTAzNTQyOS1mNTg1NDQwM2E5NzQvZ28ubW9kIGgxOnNwOG0wSEgrbzhxSDB3'
     'd1h3WVpyOFRTM09pNm8wcjZHY2UxU1N4bERxdVU9CmdvbGFuZy5vcmcveC9uZXQgdjAuMC4wLTIwMjAxMTEwMDMxMTI0LTY5'
     'YTc4ODA3YmIyYi9nby5tb2QgaDE6c3A4bTBISCtvOHFIMHd3WHdZWnI4VFMzT2k2bzByNkdjZTFTU3hsRHF1VT0KZ29sYW5n'
     'Lm9yZy94L25ldCB2MC41OC4wIGgxOnluV0c3cnFZaTRjY3BURXVQWjJRR1dIa3RWRU05RE1Dajl5ekRFMFE3VG89CmdvbGFu'
     'Zy5vcmcveC9uZXQgdjAuNTguMC9nby5tb2QgaDE6WXdDZGRIbkZsVDdlTFFxVnByVjE5T25oTEd0YzV4T0tnRTBSeXFnZldB'
     'VT0KZ29sYW5nLm9yZy94L29hdXRoMiB2MC4wLjAtMjAxODA4MjEyMTIzMzMtZDJlNjIwMjQzOGJlL2dvLm1vZCBoMTpOLzBl'
     'NlhsbXVlcUtqQUd4b091ZlZzOFFIR1JydVVRbjZ5V1kzYSsrVDBVPQpnb2xhbmcub3JnL3gvc3luYyB2MC4wLjAtMjAxODAz'
     'MTQxODAxNDYtMWQ2MGU0NjAxYzZmL2dvLm1vZCBoMTpSeE1nZXc1Vkp4enVlNS9qSlRFNXVlanBqVmxPZS9penJCNzBKb2Y3'
     'MmFNPQpnb2xhbmcub3JnL3gvc3luYyB2MC4wLjAtMjAxODExMDgwMTA0MzEtNDJiMzE3ODc1ZDBmL2dvLm1vZCBoMTpSeE1n'
     'ZXc1Vkp4enVlNS9qSlRFNXVlanBqVmxPZS9penJCNzBKb2Y3MmFNPQpnb2xhbmcub3JnL3gvc3luYyB2MC4wLjAtMjAxOTA0'
     'MjMwMjQ4MTAtMTEyMjMwMTkyYzU4L2dvLm1vZCBoMTpSeE1nZXc1Vkp4enVlNS9qSlRFNXVlanBqVmxPZS9penJCNzBKb2Y3'
     'MmFNPQpnb2xhbmcub3JnL3gvc3luYyB2MC4wLjAtMjAxOTA5MTExODUxMDAtY2Q1ZDk1YTQzYTZlL2dvLm1vZCBoMTpSeE1n'
     'ZXc1Vkp4enVlNS9qSlRFNXVlanBqVmxPZS9penJCNzBKb2Y3MmFNPQpnb2xhbmcub3JnL3gvc3luYyB2MC4wLjAtMjAyMDEw'
     'MjAxNjAzMzItNjdmMDZhZjE1YmM5L2dvLm1vZCBoMTpSeE1nZXc1Vkp4enVlNS9qSlRFNXVlanBqVmxPZS9penJCNzBKb2Y3'
     'MmFNPQpnb2xhbmcub3JnL3gvc3luYyB2MC4yMi4wIGgxOlNaanBiZUxtckNrNHhoUlNaRk5aVzVnRlVlQ2VGZ2pla3ZJLytn'
     'ZlNjZWs9CmdvbGFuZy5vcmcveC9zeW5jIHYwLjIyLjAvZ28ubW9kIGgxOjl4ck53ZExmeDRqa0tiTnZhOUZwTDZ2RU43ZXZu'
     'RTQzTk5OSlEyTEYzKzA9CmdvbGFuZy5vcmcveC9zeXMgdjAuMC4wLTIwMTgwODMwMTUxNTMwLTQ5Mzg1ZTZlMTUyMi9nby5t'
     'b2QgaDE6U1RQOER2RHljL2RJNWI4VDVoc2h0a2pTK0U0MlRueXNOQ1VQZGpjaUdoWT0KZ29sYW5nLm9yZy94L3N5cyB2MC4w'
     'LjAtMjAxOTAyMTUxNDI5NDktZDBiMTFiZGFhYzhhL2dvLm1vZCBoMTpTVFA4RHZEeWMvZEk1YjhUNWhzaHRralMrRTQyVG55'
     'c05DVVBkamNpR2hZPQpnb2xhbmcub3JnL3gvc3lzIHYwLjAuMC0yMDE5MDQxMjIxMzEwMy05NzczMjczMzA5OWQvZ28ubW9k'
     'IGgxOmgxTmpXY2U5WFJMR1FFc1c3d3BLTkNqRzlEdE5sQ2xWdUZMRVpkRE5iRXM9CmdvbGFuZy5vcmcveC9zeXMgdjAuMC4w'
     'LTIwMjAwOTMwMTg1NzI2LWZkZWRjNzBiNDY4Zi9nby5tb2QgaDE6aDFOaldjZTlYUkxHUUVzVzd3cEtOQ2pHOUR0TmxDbFZ1'
     'RkxFWmRETmJFcz0KZ29sYW5nLm9yZy94L3N5cyB2MC4wLjAtMjAyMjA1MjAxNTEzMDItYmMyYzg1YWRhMTBhL2dvLm1vZCBo'
     'MTpvUGtocDFNSnJoN25VZXBDQmNrNSttQXpmTzlKcmJBcE5OZ2FUZEdESVRnPQpnb2xhbmcub3JnL3gvc3lzIHYwLjAuMC0y'
     'MDIyMDcxNTE1MTQwMC1jMGJiYTk0YWY1ZjgvZ28ubW9kIGgxOm9Qa2hwMU1Kcmg3blVlcENCY2s1K21BemZPOUpyYkFwTk5n'
     'YVRkR0RJVGc9CmdvbGFuZy5vcmcveC9zeXMgdjAuNDcuMCBoMTpvN1hHT3ZaUUNBREJRUTRZN1ZOcTJkUldRUjdKbU9VVzhL'
     'eHg0WnNOZ1dzPQpnb2xhbmcub3JnL3gvc3lzIHYwLjQ3LjAvZ28ubW9kIGgxOjRHTDFFNUlVaCtodEtPVUVPYWlmZmhyQWVx'
     'eXNmVkdpcERZekFCcW5DbXc9CmdvbGFuZy5vcmcveC90ZXh0IHYwLjMuMC9nby5tb2QgaDE6TnFNOEVVT1UxNG5qa0ozZnFN'
     'VytwYzZMZG53aGkvSWpwd0h0N3l5dXdPUT0KZ29sYW5nLm9yZy94L3RleHQgdjAuMy4zL2dvLm1vZCBoMTo1Wm9jL1FSdEtW'
     'V3pRaE90Qk12cUh6RHBGNmlyTzl6OTh4RGNlb3N1R2lRPQpnb2xhbmcub3JnL3gvdGV4dCB2MC40MS4wIGgxOnZ6L3NlQTBs'
     'blg4N090aHUyZi8wTDI0UmNnclhEOS9ZRlRTdUdqajNySDg9CmdvbGFuZy5vcmcveC90ZXh0IHYwLjQxLjAvZ28ubW9kIGgx'
     'Omp2ZjFPOGFqTnpacWhTclFCUGJ1dFIvRUI4M0NjMENGcmV6TlFJd2JiNU09CmdvbGFuZy5vcmcveC90b29scyB2MC4wLjAt'
     'MjAxODA5MTcyMjE5MTItOTBmYTY4MmMyYTZlL2dvLm1vZCBoMTpuN05DdWRjQi9uRXp4VkdtTGJEV1k1cGZXVExxQmNDMkta'
     'Nmp5WXZNNG1RPQpnb2xhbmcub3JnL3gvdG9vbHMgdjAuMC4wLTIwMTkwMTE0MjIyMzQ1LWJmMDkwNDE3ZGE4Yi9nby5tb2Qg'
     'aDE6bjdOQ3VkY0IvbkV6eFZHbUxiRFdZNXBmV1RMcUJjQzJLWjZqeVl2TTRtUT0KZ29sYW5nLm9yZy94L3Rvb2xzIHYwLjAu'
     'MC0yMDE5MDIyNjIwNTE1Mi1mNzI3YmVmZTc1OGMvZ28ubW9kIGgxOjlZbDd4amEwWm5xM2lGaDNIb0lyb2RYOW9OTVh2ZGNl'
     'TnpsVVI4empNdlk9CmdvbGFuZy5vcmcveC90b29scyB2MC4wLjAtMjAxOTAzMTEyMTI5NDYtMTE5NTUxNzNiZGRkL2dvLm1v'
     'ZCBoMTpMQ3pWR09hUjZ4WE9qa1Ezb251MUZKRUZyMFNXMWdDN2NLazF1RjhrR1JzPQpnb2xhbmcub3JnL3gvdG9vbHMgdjAu'
     'MC4wLTIwMTkwNTI0MTQwMzEyLTJjMGFlNzAwNjEzNS9nby5tb2QgaDE6UmdqVTltZ0JYWmlxWUhCbnhYYXVaMUd2MUVISEF6'
     'OUtqVmlRNzh4QlgwUT0KZ29sYW5nLm9yZy94L3Rvb2xzIHYwLjAuMC0yMDE5MTExOTIyNDg1NS0yOThmMGNiMTg4MWUvZ28u'
     'bW9kIGgxOmIrMkU1ZEFZaFh3WFp3dG5aNlVBcUJJMjgrZTJjbTlvdGswZFdkWEhBRW89CmdvbGFuZy5vcmcveC90b29scyB2'
     'MC4wLjAtMjAyMDA2MTkxODAwNTUtN2M0NzYyNGRmOThmL2dvLm1vZCBoMTpFa1ZZUVpvQXNZNDUrcm9Za3ZnWWtJaDR4aC9x'
     'amdVSzlUZFkyWFQ5NEdFPQpnb2xhbmcub3JnL3gvdG9vbHMgdjAuMC4wLTIwMjEwMTA2MjE0ODQ3LTExMzk3OWUzNTI5YS9n'
     'by5tb2QgaDE6ZW1aQ1FvcmJDVTR2c1Q0Zk9Xdk9QWHo0ZVcxd1pXNFBtRGs5dUxlbFlwQT0KZ29sYW5nLm9yZy94L3hlcnJv'
     'cnMgdjAuMC4wLTIwMTkwNzE3MTg1MTIyLWE5ODVkMzQwN2FhNy9nby5tb2QgaDE6SS81ejY5OHNuOUthOFRlSmM5TUtyb1VV'
     'ZnFCQmF1V2pRcUxKMk9QZm1ZMD0KZ29sYW5nLm9yZy94L3hlcnJvcnMgdjAuMC4wLTIwMTkxMDExMTQxNDEwLTFiNTE0NmFk'
     'ZDg5OC9nby5tb2QgaDE6SS81ejY5OHNuOUthOFRlSmM5TUtyb1VVZnFCQmF1V2pRcUxKMk9QZm1ZMD0KZ29sYW5nLm9yZy94'
     'L3hlcnJvcnMgdjAuMC4wLTIwMTkxMjA0MTkwNTM2LTliZGZhYmU2ODU0My9nby5tb2QgaDE6SS81ejY5OHNuOUthOFRlSmM5'
     'TUtyb1VVZnFCQmF1V2pRcUxKMk9QZm1ZMD0KZ29sYW5nLm9yZy94L3hlcnJvcnMgdjAuMC4wLTIwMjAwODA0MTg0MTAxLTVl'
     'Yzk5ZjgzYWZmMS9nby5tb2QgaDE6SS81ejY5OHNuOUthOFRlSmM5TUtyb1VVZnFCQmF1V2pRcUxKMk9QZm1ZMD0KZ29udW0u'
     'b3JnL3YxL2dvbnVtIHYwLjE3LjAgaDE6VmJwT2VtUWxzU01yWW1uN1QyT1V2UTRkcXhRWFUrb3VaRlFzWk94NTB6ND0KZ29u'
     'dW0ub3JnL3YxL2dvbnVtIHYwLjE3LjAvZ28ubW9kIGgxOkVsM3RPckV1TXB2MlVkTXJiTmxLRWg5dmQ4NmJtUTZ2cUljRHd4'
     'RU9jMUU9Cmdvb2dsZS5nb2xhbmcub3JnL2FwcGVuZ2luZSB2MS4xLjAvZ28ubW9kIGgxOkViRXMwQVZ2ODJoeDJ3TlFkR1Bn'
     'VUk1bGh6QS9HMEQ5WXdsSlhMNTJKa009Cmdvb2dsZS5nb2xhbmcub3JnL2FwcGVuZ2luZSB2MS40LjAvZ28ubW9kIGgxOnhw'
     'Y0pSTGIwci9ybkVuczBESUtZWXYrV2pZQ2R1SHNya1Q3L0VCNVhFdjQ9Cmdvb2dsZS5nb2xhbmcub3JnL2dlbnByb3RvIHYw'
     'LjAuMC0yMDE4MDgxNzE1MTYyNy1jNjY4NzBjMDJjZjgvZ28ubW9kIGgxOkppTjdOeG9BTEdtaVpmdTdDQUg0clhoZ3RSVExU'
     'eGZ0ZW1sSTBzV214bWM9Cmdvb2dsZS5nb2xhbmcub3JnL2dlbnByb3RvIHYwLjAuMC0yMDE5MDgxOTIwMTk0MS0yNGZhNGIy'
     'NjFjNTUvZ28ubW9kIGgxOkRNQkhPbDk4QWd6NEJERXVLa2V6Z3Nhb3NDUlJlc1ZuczFhM0oyWnNNTmM9Cmdvb2dsZS5nb2xh'
     'bmcub3JnL2dlbnByb3RvIHYwLjAuMC0yMDIwMDUyNjIxMTg1NS1jYjI3ZTNhYTIwMTMvZ28ubW9kIGgxOk5iU2hlRUVZSEo3'
     'aTNpeHpLM3NqYnFTR0RKV254eUZYWmJsRjNlVXNOdm89Cmdvb2dsZS5nb2xhbmcub3JnL2dlbnByb3RvIHYwLjAuMC0yMDIz'
     'MTIxMTIyMjkwOC05ODlkZjJiZjcwZjMgaDE6MWhmYmRBZkZia21wZzQxMDAwd0RWcXI3alVwSy9ZbytMUG5JeHhHem1rZz0K'
     'Z29vZ2xlLmdvbGFuZy5vcmcvZ2VucHJvdG8gdjAuMC4wLTIwMjMxMjExMjIyOTA4LTk4OWRmMmJmNzBmMy9nby5tb2QgaDE6'
     'NVJCY3BHUnhyMjVSYkR6WTV3K2RtYXFwU0V2bDhHd2wxeDJDSUNmNjBpYz0KZ29vZ2xlLmdvbGFuZy5vcmcvZ2VucHJvdG8v'
     'Z29vZ2xlYXBpcy9ycGMgdjAuMC4wLTIwMjYwNTI2MTYzNTM4LTNkYzg0YTRhNWFhYSBoMTptWkhIZFBabDBkYkdIQ2ZsWmdB'
     'cS9RNDY4RFdWRmNVMndoaEIyS0FvOGZrPQpnb29nbGUuZ29sYW5nLm9yZy9nZW5wcm90by9nb29nbGVhcGlzL3JwYyB2MC4w'
     'LjAtMjAyNjA1MjYxNjM1MzgtM2RjODRhNGE1YWFhL2dvLm1vZCBoMTo0SHFraDh5Y2Z3MDVsZC8zQldMN3JKT1NmZWJMMlEr'
     'RFZEZVJnWWd4VVU4PQpnb29nbGUuZ29sYW5nLm9yZy9ncnBjIHYxLjE5LjAvZ28ubW9kIGgxOm1xdTRMYkRUdTRYR0tocjRt'
     'UnpVc21NNFJ0Vm9lbVRTWTgxQXhaaURyOGM9Cmdvb2dsZS5nb2xhbmcub3JnL2dycGMgdjEuMjMuMC9nby5tb2QgaDE6WTV5'
     'UUFPdGlmTDF5eGJvNXdxeTZCeFp2OHZBVUdRd1hCT0FMeWFjRWJ4Zz0KZ29vZ2xlLmdvbGFuZy5vcmcvZ3JwYyB2MS4yNS4x'
     'L2dvLm1vZCBoMTpjM2krVVFXbWg3TGlFcHg0c0ZabmtVMzZxakVZWjBpbWhZZlhWeVFjaUFZPQpnb29nbGUuZ29sYW5nLm9y'
     'Zy9ncnBjIHYxLjI3LjAvZ28ubW9kIGgxOnFibnh5T21PeHJRYTdGaXpTZ0grUmVCZnpKckNZMXBTTjdLWEJTOGFiVGs9Cmdv'
     'b2dsZS5nb2xhbmcub3JnL2dycGMgdjEuMzMuMi9nby5tb2QgaDE6Sk1ITVdIUVdhVGNjcVFRbG1rM01KWlMrR1dYT2RBZXNu'
     'ZURtRW52MmZiYz0KZ29vZ2xlLmdvbGFuZy5vcmcvZ3JwYyB2MS44My4yIGgxOkVNYW5lUm9tVE9iQTBCVTdJOHZYZ2cvNzh1'
     'RTVNSjlNOEIzOUVYMldzY1U9Cmdvb2dsZS5nb2xhbmcub3JnL2dycGMgdjEuODMuMi9nby5tb2QgaDE6WVBJMWhLM2tEa2Vk'
     'NmlIdmdYM3RSMHkrblgvcXBNRktoUGdGc29rdzFTOD0KZ29vZ2xlLmdvbGFuZy5vcmcvcHJvdG9idWYgdjAuMC4wLTIwMjAw'
     'MTA5MTgwNjMwLWVjMDBlMzJhOGRmZC9nby5tb2QgaDE6REZjaTVnTFlCY2lFN1Z0ZXZoc3JmNDZDUlRxdXhEdVdzUXVyUVFl'
     'NG96OD0KZ29vZ2xlLmdvbGFuZy5vcmcvcHJvdG9idWYgdjAuMC4wLTIwMjAwMjIxMTkxNjM1LTRkODkzNmQwZGI2NC9nby5t'
     'b2QgaDE6a3dZSk1iTUowMVdvaTZENitLYWg2ODg2eE1aY3R5Nk4wOGFoNytlQ1hhMD0KZ29vZ2xlLmdvbGFuZy5vcmcvcHJv'
     'dG9idWYgdjAuMC4wLTIwMjAwMjI4MjMwMzEwLWFiMGNhNGZmOGE2MC9nby5tb2QgaDE6Y2ZUbDdkd1FKK2ZtYXA1c2FQZ3dD'
     'TGdIWFRVRDdqa2pScVdjYWlYNVZ5TT0KZ29vZ2xlLmdvbGFuZy5vcmcvcHJvdG9idWYgdjEuMjAuMS0wLjIwMjAwMzA5MjAw'
     'MjE3LWUwNWY3ODljMDk2Ny9nby5tb2QgaDE6QSttaUVGWlRLcWZDVU02Szd4U01RTDlPS0wvYjZoUXYrZTE5UEsrSlpORT0K'
     'Z29vZ2xlLmdvbGFuZy5vcmcvcHJvdG9idWYgdjEuMjEuMC9nby5tb2QgaDE6NDdOYnE0blZhRkh5bjdpbE1hbHpmTzNxQ1Zp'
     'Tm1xWjJremlrUEljclRBbz0KZ29vZ2xlLmdvbGFuZy5vcmcvcHJvdG9idWYgdjEuMjIuMC9nby5tb2QgaDE6RUdwQURjeWto'
     'M05jVW5EVUpjbDErWmtzWk5HODZPbFlvZzJsL3NHUXF1VT0KZ29vZ2xlLmdvbGFuZy5vcmcvcHJvdG9idWYgdjEuMjMuMC9n'
     'by5tb2QgaDE6RUdwQURjeWtoM05jVW5EVUpjbDErWmtzWk5HODZPbFlvZzJsL3NHUXF1VT0KZ29vZ2xlLmdvbGFuZy5vcmcv'
     'cHJvdG9idWYgdjEuMjMuMS0wLjIwMjAwNTI2MTk1MTU1LTgxZGI0OGFkMDljYy9nby5tb2QgaDE6RUdwQURjeWtoM05jVW5E'
     'VUpjbDErWmtzWk5HODZPbFlvZzJsL3NHUXF1VT0KZ29vZ2xlLmdvbGFuZy5vcmcvcHJvdG9idWYgdjEuMjUuMC9nby5tb2Qg'
     'aDE6OUpOWDc0RE1lSW15QTNoNGJkaTF5bXdqVXpmMjEveElsYmFqdHpnc043Yz0KZ29vZ2xlLmdvbGFuZy5vcmcvcHJvdG9i'
     'dWYgdjEuMjYuMC1yYy4xL2dvLm1vZCBoMTpqbGhoT1N2VGRLRWhiVUxUanZkNEFSSzlnckZCcDA5eVcrV2JZL1R5UWJ3PQpn'
     'b29nbGUuZ29sYW5nLm9yZy9wcm90b2J1ZiB2MS4yNy4xL2dvLm1vZCBoMTo5cTBRbVRJNGVSUHR6NmJvT1FtTFl3dCtxQ2dx'
     'MGpzWXdBUW5tRTBnaXZjPQpnb29nbGUuZ29sYW5nLm9yZy9wcm90b2J1ZiB2MS4zNi4xMSBoMTpmVjZad2hOb2NEeUJMSzBk'
     'aitmZzhla3RjVmVnQkJ1RW9scGJUUXlCTlZFPQpnb29nbGUuZ29sYW5nLm9yZy9wcm90b2J1ZiB2MS4zNi4xMS9nby5tb2Qg'
     'aDE6SFRmK0NyS24yQzNnNVM4VklteTZ0ZGNVdkNza2Eya0I3ajIzWGZ6RHBjbz0KZ29wa2cuaW4vY2hlY2sudjEgdjAuMC4w'
     'LTIwMTYxMjA4MTgxMzI1LTIwZDI1ZTI4MDQwNS9nby5tb2QgaDE6Q282aWJWSkF6bkFhSWtxcDhodVR3bEpRQ1owMTZqb2Yv'
     'Y2JONFZXNVl6MD0KZ29wa2cuaW4veWFtbC52MyB2My4wLjAtMjAyMDAzMTMxMDIwNTEtOWYyNjZlYTllNzdjL2dvLm1vZCBo'
     'MTpLNHV5azd6N0JDRVBxdTZFK0M2NFlmdjFjUTdrejdySVp2aVVtTitFZ0VNPQpnb3BrZy5pbi95YW1sLnYzIHYzLjAuMSBo'
     'MTpmeFZtL0d6QXpFV3FMSHV2Y3RJOTFLUzloaE5tbVdPb1d1MFhUWUpTN0NBPQpnb3BrZy5pbi95YW1sLnYzIHYzLjAuMS9n'
     'by5tb2QgaDE6SzR1eWs3ejdCQ0VQcXU2RStDNjRZZnYxY1E3a3o3ckladmlVbU4rRWdFTT0KaG9ubmVmLmNvL2dvL3Rvb2xz'
     'IHYwLjAuMC0yMDE5MDEwMjA1NDMyMy1jMmY5M2E5NmIwOTkvZ28ubW9kIGgxOnJmM2xHNEJSSWJOYWZKV2hBZkFkYi9lUFp4'
     'c1IvNFJ0TkhRb2N4d2s5cjQ9Cmhvbm5lZi5jby9nby90b29scyB2MC4wLjAtMjAxOTA1MjMwODMwNTAtZWE5NWJkZmQ1OWZj'
     'L2dvLm1vZCBoMTpyZjNsRzRCUkliTmFmSldoQWZBZGIvZVBaeHNSLzRSdE5IUW9jeHdrOXI0PQo='
     ),
    ('plain-snapshotter/main.go',
     'cGFja2FnZSBtYWluCgppbXBvcnQgKAoJImFyY2hpdmUvdGFyIgoJImJ5dGVzIgoJImNyeXB0by9zaGEyNTYiCgkiZW5jb2Rp'
     'bmcvaGV4IgoJImVuY29kaW5nL2pzb24iCgkiZmxhZyIKCSJmbXQiCgkibG9nIgoJIm5ldCIKCSJvcyIKCSJvcy9leGVjIgoJ'
     'Im9zL3NpZ25hbCIKCSJwYXRoL2ZpbGVwYXRoIgoJInN0cmluZ3MiCgkic3lzY2FsbCIKCSJ0aW1lIgoKCXNuYXBzaG90c2Fw'
     'aSAiZ2l0aHViLmNvbS9jb250YWluZXJkL2NvbnRhaW5lcmQvYXBpL3NlcnZpY2VzL3NuYXBzaG90cy92MSIKCSJnaXRodWIu'
     'Y29tL2NvbnRhaW5lcmQvY29udGFpbmVyZC9jb250cmliL3NuYXBzaG90c2VydmljZSIKCSJnaXRodWIuY29tL2dvb2dsZS91'
     'dWlkIgoJImdvb2dsZS5nb2xhbmcub3JnL2dycGMiCikKCmZ1bmMgbWFpbigpIHsKCWlmIGxlbihvcy5BcmdzKSA+IDEgJiYg'
     'b3MuQXJnc1swXSAhPSAiLSIgJiYgb3MuQXJnc1sxXSA9PSAicmVnaXN0ZXIiIHsKCQlydW5SZWdpc3RlcigpCgkJcmV0dXJu'
     'Cgl9CgoJYWRkcmVzcyA6PSBmbGFnLlN0cmluZygiYWRkcmVzcyIsICIvcnVuL2NvbnRhaW5lcmQtcGxhaW4tc25hcHNob3R0'
     'ZXIvc25hcHNob3R0ZXIuc29jayIsICJnUlBDIHNvY2tldCBwYXRoIikKCXJvb3QgOj0gZmxhZy5TdHJpbmcoInJvb3QiLCAi'
     'L3Zhci9saWIvY29udGFpbmVyZC1wbGFpbi1zbmFwc2hvdHRlciIsICJyb290IGRpcmVjdG9yeSBmb3Igc25hcHNob3R0ZXIg'
     'c3RhdGUiKQoJZmxhZy5QYXJzZSgpCgoJc24sIGVyciA6PSBOZXdTbmFwc2hvdHRlcigqcm9vdCkKCWlmIGVyciAhPSBuaWwg'
     'ewoJCWxvZy5GYXRhbGYoImZhaWxlZCB0byBjcmVhdGUgc25hcHNob3R0ZXI6ICV2IiwgZXJyKQoJfQoKCXJwYyA6PSBncnBj'
     'Lk5ld1NlcnZlcigpCglzbmFwc2hvdHNhcGkuUmVnaXN0ZXJTbmFwc2hvdHNTZXJ2ZXIocnBjLCBzbmFwc2hvdHNlcnZpY2Uu'
     'RnJvbVNuYXBzaG90dGVyKHNuKSkKCgkvLyBQcmVwYXJlIHNvY2tldAoJaWYgZXJyIDo9IG9zLk1rZGlyQWxsKGZpbGVwYXRo'
     'LkRpcigqYWRkcmVzcyksIDA3MDApOyBlcnIgIT0gbmlsIHsKCQlsb2cuRmF0YWxmKCJmYWlsZWQgdG8gY3JlYXRlIHNvY2tl'
     'dCBkaXJlY3Rvcnk6ICV2IiwgZXJyKQoJfQoJb3MuUmVtb3ZlKCphZGRyZXNzKQoKCWwsIGVyciA6PSBuZXQuTGlzdGVuKCJ1'
     'bml4IiwgKmFkZHJlc3MpCglpZiBlcnIgIT0gbmlsIHsKCQlsb2cuRmF0YWxmKCJmYWlsZWQgdG8gbGlzdGVuOiAldiIsIGVy'
     'cikKCX0KCglnbyBmdW5jKCkgewoJCWMgOj0gbWFrZShjaGFuIG9zLlNpZ25hbCwgMSkKCQlzaWduYWwuTm90aWZ5KGMsIHN5'
     'c2NhbGwuU0lHSU5ULCBzeXNjYWxsLlNJR1RFUk0pCgkJPC1jCgkJbG9nLlByaW50bG4oInNodXR0aW5nIGRvd24uLi4iKQoJ'
     'CXJwYy5HcmFjZWZ1bFN0b3AoKQoJfSgpCgoJbG9nLlByaW50ZigicGxhaW4gc25hcHNob3R0ZXIgbGlzdGVuaW5nIG9uICVz'
     'IiwgKmFkZHJlc3MpCglpZiBlcnIgOj0gcnBjLlNlcnZlKGwpOyBlcnIgIT0gbmlsIHsKCQlsb2cuRmF0YWxmKCJnUlBDIHNl'
     'cnZlciBmYWlsZWQ6ICV2IiwgZXJyKQoJfQp9CgpmdW5jIHJ1blJlZ2lzdGVyKCkgewoJZnMgOj0gZmxhZy5OZXdGbGFnU2V0'
     'KCJyZWdpc3RlciIsIGZsYWcuRXhpdE9uRXJyb3IpCglyb290IDo9IGZzLlN0cmluZygicm9vdCIsICIvdmFyL2xpYi9jb250'
     'YWluZXJkLXBsYWluLXNuYXBzaG90dGVyIiwgInJvb3QgZGlyZWN0b3J5IChtdXN0IG1hdGNoIHNlcnZlcikiKQoJaW1hZ2VN'
     'ZXRhZGF0YSA6PSBmcy5TdHJpbmcoImltYWdlLW1ldGFkYXRhIiwgIiIsICJpbWFnZSBtZXRhZGF0YSBKU09OIGZpbGUgY29u'
     'dGFpbmluZyBFTlYvRU5UUllQT0lOVC9DTUQgZXRjLiIpCglmcy5Vc2FnZSA9IGZ1bmMoKSB7CgkJZm10LkZwcmludGYob3Mu'
     'U3RkZXJyLCAiVXNhZ2U6ICVzIHJlZ2lzdGVyIFtmbGFnc10gPGltYWdlLW5hbWU+IDxyb290ZnMtcGF0aD5cbiIsIG9zLkFy'
     'Z3NbMF0pCgkJZnMuUHJpbnREZWZhdWx0cygpCgl9Cglmcy5QYXJzZShvcy5BcmdzWzI6XSkKCglhcmdzIDo9IGZzLkFyZ3Mo'
     'KQoJaWYgbGVuKGFyZ3MpICE9IDIgewoJCWZzLlVzYWdlKCkKCQlvcy5FeGl0KDEpCgl9CglpbWFnZU5hbWUgOj0gYXJnc1sw'
     'XQoJcm9vdGZzUGF0aCA6PSBhcmdzWzFdCgoJLy8gVmFsaWRhdGUgcm9vdGZzCglhYnNQYXRoLCBlcnIgOj0gZmlsZXBhdGgu'
     'QWJzKHJvb3Rmc1BhdGgpCglpZiBlcnIgIT0gbmlsIHsKCQlsb2cuRmF0YWxmKCJpbnZhbGlkIHJvb3RmcyBwYXRoOiAldiIs'
     'IGVycikKCX0KCWluZm8sIGVyciA6PSBvcy5TdGF0KGFic1BhdGgpCglpZiBlcnIgIT0gbmlsIHx8ICFpbmZvLklzRGlyKCkg'
     'ewoJCWxvZy5GYXRhbGYoInJvb3RmcyBwYXRoICVxIGlzIG5vdCBhIHZhbGlkIGRpcmVjdG9yeSIsIGFic1BhdGgpCgl9CgoJ'
     'bG9nLlByaW50ZigicmVnaXN0ZXJpbmcgZG9ja2VyIGltYWdlICVzIC0+ICVzIC4uLiIsIGltYWdlTmFtZSwgYWJzUGF0aCkK'
     'CgljaGFpbklELCBlcnIgOj0gcmVnaXN0ZXJJbWFnZSgqaW1hZ2VNZXRhZGF0YSwgaW1hZ2VOYW1lKQoJaWYgZXJyICE9IG5p'
     'bCB7CgkJbG9nLkZhdGFsZigicmVnaXN0ZXI6ICV2IiwgZXJyKQoJfQoKCWxvZy5QcmludGYoImNoYWluIElEOiAlcyIsIGNo'
     'YWluSUQpCgoJLy8gU2F2ZSBjaGFpbiBJRCAtPiByb290ZnMgbWFwcGluZwoJc24sIGVyciA6PSBOZXdTbmFwc2hvdHRlcigq'
     'cm9vdCkKCWlmIGVyciAhPSBuaWwgewoJCWxvZy5GYXRhbGYoImNyZWF0ZSBzbmFwc2hvdHRlcjogJXYiLCBlcnIpCgl9Cglp'
     'ZiBlcnIgOj0gc24uUmVnaXN0ZXJSb290ZnMoY2hhaW5JRCwgYWJzUGF0aCk7IGVyciAhPSBuaWwgewoJCWxvZy5GYXRhbGYo'
     'InJlZ2lzdGVyIHJvb3RmczogJXYiLCBlcnIpCgl9CgoJbG9nLlByaW50ZigicmVnaXN0ZXJlZDogJXMgLT4gJXMgKGNoYWlu'
     'IElEOiAlcykiLCBpbWFnZU5hbWUsIGFic1BhdGgsIGNoYWluSUQpCglsb2cuUHJpbnRmKCJjb25maWcgc2F2ZWQgdG8gJXMi'
     'LCBmaWxlcGF0aC5Kb2luKCpyb290LCAiY29uZmlnLmpzb24iKSkKfQoKLy8gcmVnaXN0ZXJJbWFnZSBidWlsZHMgYSBEb2Nr'
     'ZXIgaW1hZ2UgdGFyIChvbGQgZm9ybWF0KSB3aXRoIGEgcGxhY2Vob2xkZXIgbGF5ZXIKLy8gYW5kIGxvYWRzIGl0IHZpYSBg'
     'ZG9ja2VyIGxvYWRgLiBJZiBpbWFnZU1ldGFkYXRhIGlzIHByb3ZpZGVkLCB0aGUgaW1hZ2UgbWV0YWRhdGEKLy8gaXMgcmVh'
     'ZCBmcm9tIHRoYXQgZmlsZTsgb3RoZXJ3aXNlIGFuIGVtcHR5IGNvbmZpZyBpcyB1c2VkLgpmdW5jIHJlZ2lzdGVySW1hZ2Uo'
     'aW1hZ2VNZXRhZGF0YSwgaW1hZ2VOYW1lIHN0cmluZykgKHN0cmluZywgZXJyb3IpIHsKCS8vIFJlYWQgb3IgY3JlYXRlIGVt'
     'cHR5IGNvbnRhaW5lciBjb25maWcKCXZhciBwYXJzZWQgbWFwW3N0cmluZ11pbnRlcmZhY2V7fQoJaWYgaW1hZ2VNZXRhZGF0'
     'YSAhPSAiIiB7CgkJZGF0YSwgZXJyIDo9IG9zLlJlYWRGaWxlKGltYWdlTWV0YWRhdGEpCgkJaWYgZXJyICE9IG5pbCB7CgkJ'
     'CXJldHVybiAiIiwgZm10LkVycm9yZigicmVhZCBpbWFnZSBtZXRhZGF0YSBmaWxlOiAldyIsIGVycikKCQl9CgkJaWYgZXJy'
     'IDo9IGpzb24uVW5tYXJzaGFsKGRhdGEsICZwYXJzZWQpOyBlcnIgIT0gbmlsIHsKCQkJcmV0dXJuICIiLCBmbXQuRXJyb3Jm'
     'KCJwYXJzZSBjb25maWcgSlNPTjogJXciLCBlcnIpCgkJfQoJfSBlbHNlIHsKCQlwYXJzZWQgPSBtYXBbc3RyaW5nXWludGVy'
     'ZmFjZXt9e30KCX0KCgkvLyBCdWlsZCB0aGUgcGxhY2Vob2xkZXIgbGF5ZXIgdGFyCglsYXllclRhciwgZXJyIDo9IGJ1aWxk'
     'VVVJRFRhckJ5dGVzKCkKCWlmIGVyciAhPSBuaWwgewoJCXJldHVybiAiIiwgZm10LkVycm9yZigiYnVpbGQgbGF5ZXIgdGFy'
     'OiAldyIsIGVycikKCX0KCgkvLyBDb21wdXRlIGRpZmYgSUQgKHNoYTI1NiBvZiB1bmNvbXByZXNzZWQgbGF5ZXIgdGFyKQoJ'
     'ZGlmZklESGFzaCA6PSBzaGEyNTYuU3VtMjU2KGxheWVyVGFyKQoJZGlmZklEIDo9ICJzaGEyNTY6IiArIGhleC5FbmNvZGVU'
     'b1N0cmluZyhkaWZmSURIYXNoWzpdKQoKCS8vIEJ1aWxkIHRoZSBmdWxsIGltYWdlIGNvbmZpZyBKU09OCglpbWFnZUNvbmZp'
     'ZyA6PSBidWlsZEltYWdlQ29uZmlnKHBhcnNlZCwgZGlmZklEKQoJaW1hZ2VDb25maWdKU09OLCBlcnIgOj0ganNvbi5NYXJz'
     'aGFsKGltYWdlQ29uZmlnKQoJaWYgZXJyICE9IG5pbCB7CgkJcmV0dXJuICIiLCBmbXQuRXJyb3JmKCJtYXJzaGFsIGltYWdl'
     'IGNvbmZpZzogJXciLCBlcnIpCgl9CgoJLy8gQ29uZmlnIGhhc2ggaXMgdXNlZCBhcyBmaWxlbmFtZQoJY29uZmlnSGFzaCA6'
     'PSBzaGEyNTYuU3VtMjU2KGltYWdlQ29uZmlnSlNPTikKCWNvbmZpZ0hhc2hTdHIgOj0gaGV4LkVuY29kZVRvU3RyaW5nKGNv'
     'bmZpZ0hhc2hbOl0pCgoJLy8gTGF5ZXIgZGlyZWN0b3J5IG5hbWUgKHVzZSBkaWZmSUQgaGV4KQoJbGF5ZXJEaXJOYW1lIDo9'
     'IGhleC5FbmNvZGVUb1N0cmluZyhkaWZmSURIYXNoWzpdKQoKCS8vIEJ1aWxkIG1hbmlmZXN0Lmpzb24KCWlmIHN0cmluZ3Mu'
     'SW5kZXgoaW1hZ2VOYW1lLCAiOiIpIDwgMCB7CgkJaW1hZ2VOYW1lID0gaW1hZ2VOYW1lICsgIjpsYXRlc3QiCgl9CgltYW5p'
     'ZmVzdCA6PSBbXW1hcFtzdHJpbmddaW50ZXJmYWNle317CgkJewoJCQkiQ29uZmlnIjogICBjb25maWdIYXNoU3RyICsgIi5q'
     'c29uIiwKCQkJIlJlcG9UYWdzIjogW11zdHJpbmd7aW1hZ2VOYW1lfSwKCQkJIkxheWVycyI6ICAgW11zdHJpbmd7bGF5ZXJE'
     'aXJOYW1lICsgIi9sYXllci50YXIifSwKCQl9LAoJfQoJbWFuaWZlc3RKU09OLCBlcnIgOj0ganNvbi5NYXJzaGFsKG1hbmlm'
     'ZXN0KQoJaWYgZXJyICE9IG5pbCB7CgkJcmV0dXJuICIiLCBmbXQuRXJyb3JmKCJtYXJzaGFsIG1hbmlmZXN0OiAldyIsIGVy'
     'cikKCX0KCgkvLyBCdWlsZCB0aGUgZG9ja2VyIGxvYWQgdGFyIChvbGQgZm9ybWF0KToKCS8vICAgbWFuaWZlc3QuanNvbgoJ'
     'Ly8gICA8Y29uZmlnLWhhc2g+Lmpzb24KCS8vICAgPGxheWVyLWhhc2g+L2xheWVyLnRhcgoJdmFyIGJ1ZiBieXRlcy5CdWZm'
     'ZXIKCXR3IDo9IHRhci5OZXdXcml0ZXIoJmJ1ZikKCglpZiBlcnIgOj0gdGFyV3JpdGVGaWxlKHR3LCAibWFuaWZlc3QuanNv'
     'biIsIG1hbmlmZXN0SlNPTik7IGVyciAhPSBuaWwgewoJCXJldHVybiAiIiwgZXJyCgl9CglpZiBlcnIgOj0gdGFyV3JpdGVG'
     'aWxlKHR3LCBjb25maWdIYXNoU3RyKyIuanNvbiIsIGltYWdlQ29uZmlnSlNPTik7IGVyciAhPSBuaWwgewoJCXJldHVybiAi'
     'IiwgZXJyCgl9CglpZiBlcnIgOj0gdGFyV3JpdGVGaWxlKHR3LCBsYXllckRpck5hbWUrIi9sYXllci50YXIiLCBsYXllclRh'
     'cik7IGVyciAhPSBuaWwgewoJCXJldHVybiAiIiwgZXJyCgl9CglpZiBlcnIgOj0gdHcuQ2xvc2UoKTsgZXJyICE9IG5pbCB7'
     'CgkJcmV0dXJuICIiLCBlcnIKCX0KCgkvLyBkb2NrZXIgbG9hZAoJbG9hZENtZCA6PSBleGVjLkNvbW1hbmQoImRvY2tlciIs'
     'ICJsb2FkIikKCWxvYWRDbWQuU3RkaW4gPSAmYnVmCglsb2FkQ21kLlN0ZG91dCA9IG9zLlN0ZGVycgoJbG9hZENtZC5TdGRl'
     'cnIgPSBvcy5TdGRlcnIKCWlmIGVyciA6PSBsb2FkQ21kLlJ1bigpOyBlcnIgIT0gbmlsIHsKCQlyZXR1cm4gIiIsIGZtdC5F'
     'cnJvcmYoImRvY2tlciBsb2FkOiAldyIsIGVycikKCX0KCglyZXR1cm4gaW5zcGVjdENoYWluSUQoaW1hZ2VOYW1lKQp9Cgov'
     'LyBidWlsZEltYWdlQ29uZmlnIHdyYXBzIGEgdXNlci1wcm92aWRlZCBjb25maWcgb2JqZWN0IGludG8gYSBmdWxsIERvY2tl'
     'cgovLyBpbWFnZSBjb25maWcgd2l0aCB0aGUgY29ycmVjdCByb290ZnMuZGlmZl9pZHMuCi8vIFRoZSBpbnB1dCBjYW4gYmUg'
     'ZWl0aGVyIGEgYmFyZSBjb250YWluZXIgY29uZmlnICguQ29uZmlnIGZyb20gZG9ja2VyIGluc3BlY3QpCi8vIG9yIGEgZnVs'
     'bCBpbWFnZSBjb25maWcuIFdlIGRldGVjdCBieSBjaGVja2luZyBmb3Iga25vd24gdG9wLWxldmVsIGtleXMuCmZ1bmMgYnVp'
     'bGRJbWFnZUNvbmZpZyhwYXJzZWQgbWFwW3N0cmluZ11pbnRlcmZhY2V7fSwgZGlmZklEIHN0cmluZykgbWFwW3N0cmluZ11p'
     'bnRlcmZhY2V7fSB7CgkvLyBJZiBpdCBhbHJlYWR5IGxvb2tzIGxpa2UgYSBmdWxsIGltYWdlIGNvbmZpZyAoaGFzICJyb290'
     'ZnMiIG9yICJhcmNoaXRlY3R1cmUiKSwKCS8vIGp1c3Qgb3ZlcnJpZGUgdGhlIHJvb3RmcyBzZWN0aW9uLgoJaWYgXywgaGFz'
     'Um9vdGZzIDo9IHBhcnNlZFsicm9vdGZzIl07IGhhc1Jvb3RmcyB7CgkJcGFyc2VkWyJyb290ZnMiXSA9IG1hcFtzdHJpbmdd'
     'aW50ZXJmYWNle317CgkJCSJ0eXBlIjogICAgICJsYXllcnMiLAoJCQkiZGlmZl9pZHMiOiBbXXN0cmluZ3tkaWZmSUR9LAoJ'
     'CX0KCQkvLyBDbGVhciBoaXN0b3J5IHNpbmNlIHdlJ3JlIHJlcGxhY2luZyBsYXllcnMKCQlwYXJzZWRbImhpc3RvcnkiXSA9'
     'IFtdbWFwW3N0cmluZ11pbnRlcmZhY2V7fXsKCQkJewoJCQkJImNyZWF0ZWQiOiAgICAgdGltZS5Ob3coKS5VVEMoKS5Gb3Jt'
     'YXQodGltZS5SRkMzMzM5KSwKCQkJCSJjb21tZW50IjogICAgICJwbGFpbi1zbmFwc2hvdHRlciBwbGFjZWhvbGRlciBsYXll'
     'ciIsCgkJCQkiZW1wdHlfbGF5ZXIiOiBmYWxzZSwKCQkJfSwKCQl9CgkJcmV0dXJuIHBhcnNlZAoJfQoKCS8vIE90aGVyd2lz'
     'ZSB0cmVhdCBpdCBhcyBhIGJhcmUgY29udGFpbmVyIGNvbmZpZyBhbmQgd3JhcCBpdC4KCXJldHVybiBtYXBbc3RyaW5nXWlu'
     'dGVyZmFjZXt9ewoJCSJhcmNoaXRlY3R1cmUiOiAiYW1kNjQiLAoJCSJvcyI6ICAgICAgICAgICAibGludXgiLAoJCSJjb25m'
     'aWciOiAgICAgICBwYXJzZWQsCgkJInJvb3RmcyI6IG1hcFtzdHJpbmddaW50ZXJmYWNle317CgkJCSJ0eXBlIjogICAgICJs'
     'YXllcnMiLAoJCQkiZGlmZl9pZHMiOiBbXXN0cmluZ3tkaWZmSUR9LAoJCX0sCgkJImhpc3RvcnkiOiBbXW1hcFtzdHJpbmdd'
     'aW50ZXJmYWNle317CgkJCXsKCQkJCSJjcmVhdGVkIjogICAgIHRpbWUuTm93KCkuVVRDKCkuRm9ybWF0KHRpbWUuUkZDMzMz'
     'OSksCgkJCQkiY29tbWVudCI6ICAgICAicGxhaW4tc25hcHNob3R0ZXIgcGxhY2Vob2xkZXIgbGF5ZXIiLAoJCQkJImVtcHR5'
     'X2xheWVyIjogZmFsc2UsCgkJCX0sCgkJfSwKCX0KfQoKLy8gaW5zcGVjdENoYWluSUQgZXh0cmFjdHMgdGhlIGNoYWluIElE'
     'IG9mIGFuIGltYWdlIHZpYSBkb2NrZXIgaW5zcGVjdC4KZnVuYyBpbnNwZWN0Q2hhaW5JRChpbWFnZU5hbWUgc3RyaW5nKSAo'
     'c3RyaW5nLCBlcnJvcikgewoJb3V0LCBlcnIgOj0gZXhlYy5Db21tYW5kKCJkb2NrZXIiLCAiaW1hZ2UiLCAiaW5zcGVjdCIs'
     'ICItLWZvcm1hdCIsICJ7e2pzb24gLlJvb3RGU319IiwgaW1hZ2VOYW1lKS5PdXRwdXQoKQoJaWYgZXJyICE9IG5pbCB7CgkJ'
     'cmV0dXJuICIiLCBmbXQuRXJyb3JmKCJkb2NrZXIgaW5zcGVjdDogJXciLCBlcnIpCgl9CgoJdmFyIHJvb3RGUyBzdHJ1Y3Qg'
     'ewoJCUxheWVycyBbXXN0cmluZyBganNvbjoiTGF5ZXJzImAKCX0KCWlmIGVyciA6PSBqc29uLlVubWFyc2hhbChvdXQsICZy'
     'b290RlMpOyBlcnIgIT0gbmlsIHsKCQlyZXR1cm4gIiIsIGZtdC5FcnJvcmYoInBhcnNlIFJvb3RGUzogJXciLCBlcnIpCgl9'
     'CglpZiBsZW4ocm9vdEZTLkxheWVycykgPT0gMCB7CgkJcmV0dXJuICIiLCBmbXQuRXJyb3JmKCJpbWFnZSBoYXMgbm8gbGF5'
     'ZXJzIikKCX0KCgljaGFpbklEIDo9IHN0cmluZ3MuVHJpbVNwYWNlKHJvb3RGUy5MYXllcnNbbGVuKHJvb3RGUy5MYXllcnMp'
     'LTFdKQoJcmV0dXJuIGNoYWluSUQsIG5pbAp9CgovLyB0YXJXcml0ZUZpbGUgYWRkcyBhIHNpbmdsZSBmaWxlIHRvIGEgdGFy'
     'IHdyaXRlci4KZnVuYyB0YXJXcml0ZUZpbGUodHcgKnRhci5Xcml0ZXIsIG5hbWUgc3RyaW5nLCBkYXRhIFtdYnl0ZSkgZXJy'
     'b3IgewoJaWYgZXJyIDo9IHR3LldyaXRlSGVhZGVyKCZ0YXIuSGVhZGVyewoJCU5hbWU6ICAgIG5hbWUsCgkJU2l6ZTogICAg'
     'aW50NjQobGVuKGRhdGEpKSwKCQlNb2RlOiAgICAwNjQ0LAoJCU1vZFRpbWU6IHRpbWUuTm93KCksCgl9KTsgZXJyICE9IG5p'
     'bCB7CgkJcmV0dXJuIGZtdC5FcnJvcmYoInRhciB3cml0ZSBoZWFkZXIgJXM6ICV3IiwgbmFtZSwgZXJyKQoJfQoJaWYgXywg'
     'ZXJyIDo9IHR3LldyaXRlKGRhdGEpOyBlcnIgIT0gbmlsIHsKCQlyZXR1cm4gZm10LkVycm9yZigidGFyIHdyaXRlICVzOiAl'
     'dyIsIG5hbWUsIGVycikKCX0KCXJldHVybiBuaWwKfQoKLy8gYnVpbGRVVUlEVGFyQnl0ZXMgcmV0dXJucyBhIGNvbXBsZXRl'
     'IHRhciBhcmNoaXZlIGFzIGEgYnl0ZSBzbGljZS4KZnVuYyBidWlsZFVVSURUYXJCeXRlcygpIChbXWJ5dGUsIGVycm9yKSB7'
     'Cgl2YXIgYnVmIGJ5dGVzLkJ1ZmZlcgoJdHcgOj0gdGFyLk5ld1dyaXRlcigmYnVmKQoKCWNvbnRlbnQgOj0gW11ieXRlKHV1'
     'aWQuTmV3U3RyaW5nKCkpCglpZiBlcnIgOj0gdHcuV3JpdGVIZWFkZXIoJnRhci5IZWFkZXJ7CgkJTmFtZTogICAgIi5wbGFp'
     'bi1pZCIsCgkJU2l6ZTogICAgaW50NjQobGVuKGNvbnRlbnQpKSwKCQlNb2RlOiAgICAwNDQ0LAoJCU1vZFRpbWU6IHRpbWUu'
     'Tm93KCksCgl9KTsgZXJyICE9IG5pbCB7CgkJcmV0dXJuIG5pbCwgZXJyCgl9CglpZiBfLCBlcnIgOj0gdHcuV3JpdGUoY29u'
     'dGVudCk7IGVyciAhPSBuaWwgewoJCXJldHVybiBuaWwsIGVycgoJfQoJaWYgZXJyIDo9IHR3LkNsb3NlKCk7IGVyciAhPSBu'
     'aWwgewoJCXJldHVybiBuaWwsIGVycgoJfQoJcmV0dXJuIGJ1Zi5CeXRlcygpLCBuaWwKfQo='
     ),
    ('plain-snapshotter/snapshotter.go',
     'cGFja2FnZSBtYWluCgppbXBvcnQgKAoJImNvbnRleHQiCgkiZW5jb2RpbmcvanNvbiIKCSJmbXQiCgkibG9nIgoJIm9zIgoJ'
     'InBhdGgvZmlsZXBhdGgiCgkic3RyaW5ncyIKCSJzeW5jIgoJInRpbWUiCgoJImdpdGh1Yi5jb20vY29udGFpbmVyZC9jb250'
     'YWluZXJkL2VycmRlZnMiCgkiZ2l0aHViLmNvbS9jb250YWluZXJkL2NvbnRhaW5lcmQvbW91bnQiCgkiZ2l0aHViLmNvbS9j'
     'b250YWluZXJkL2NvbnRhaW5lcmQvc25hcHNob3RzIgopCgp0eXBlIHNuYXBzaG90IHN0cnVjdCB7CglpbmZvICAgc25hcHNo'
     'b3RzLkluZm8KCXJvb3RmcyBzdHJpbmcKfQoKLy8gU25hcHNob3R0ZXIgaXMgYSBtaW5pbWFsIGNvbnRhaW5lcmQgc25hcHNo'
     'b3R0ZXIgdGhhdCBiaW5kLW1vdW50cyBleGlzdGluZwovLyBkaXJlY3RvcmllcyBhcyBjb250YWluZXIgcm9vdGZzLgp0eXBl'
     'IFNuYXBzaG90dGVyIHN0cnVjdCB7Cglyb290ICBzdHJpbmcKCW11ICAgIHN5bmMuUldNdXRleAoJc25hcHMgbWFwW3N0cmlu'
     'Z10qc25hcHNob3QKfQoKZnVuYyBOZXdTbmFwc2hvdHRlcihyb290IHN0cmluZykgKCpTbmFwc2hvdHRlciwgZXJyb3IpIHsK'
     'CWlmIGVyciA6PSBvcy5Na2RpckFsbChyb290LCAwNzAwKTsgZXJyICE9IG5pbCB7CgkJcmV0dXJuIG5pbCwgZm10LkVycm9y'
     'ZigiY3JlYXRlIHJvb3QgZGlyOiAldyIsIGVycikKCX0KCXMgOj0gJlNuYXBzaG90dGVyewoJCXJvb3Q6ICByb290LAoJCXNu'
     'YXBzOiBtYWtlKG1hcFtzdHJpbmddKnNuYXBzaG90KSwKCX0KCWNvbmZpZyA6PSBzLmdldENvbmZpZygpCglsb2cuUHJpbnRm'
     'KCJbREVCVUddIGxvYWRlZCBjb25maWcgd2l0aCAlZCBlbnRyaWVzIiwgbGVuKGNvbmZpZykpCglmb3IgaywgdiA6PSByYW5n'
     'ZSBjb25maWcgewoJCWxvZy5QcmludGYoIltERUJVR10gICAlcyAtPiAlcyIsIGssIHYpCgl9CglyZXR1cm4gcywgbmlsCn0K'
     'CmZ1bmMgKHMgKlNuYXBzaG90dGVyKSBjb25maWdQYXRoKCkgc3RyaW5nIHsKCXJldHVybiBmaWxlcGF0aC5Kb2luKHMucm9v'
     'dCwgImNvbmZpZy5qc29uIikKfQoKLy8gZ2V0Q29uZmlnIHJlYWRzIHRoZSBjb25maWcgZmlsZSBmcm9tIGRpc2sgZXZlcnkg'
     'dGltZSAobm8gY2FjaGluZykuCmZ1bmMgKHMgKlNuYXBzaG90dGVyKSBnZXRDb25maWcoKSBtYXBbc3RyaW5nXXN0cmluZyB7'
     'Cgljb25maWcgOj0gbWFrZShtYXBbc3RyaW5nXXN0cmluZykKCWRhdGEsIGVyciA6PSBvcy5SZWFkRmlsZShzLmNvbmZpZ1Bh'
     'dGgoKSkKCWlmIGVyciAhPSBuaWwgewoJCXJldHVybiBjb25maWcKCX0KCWpzb24uVW5tYXJzaGFsKGRhdGEsICZjb25maWcp'
     'CglyZXR1cm4gY29uZmlnCn0KCi8vIFJlZ2lzdGVyUm9vdGZzIGFkZHMgYSBjaGFpbiBJRCDihpIgcm9vdGZzIG1hcHBpbmcg'
     'YW5kIHBlcnNpc3RzIGl0IGF0b21pY2FsbHkuCmZ1bmMgKHMgKlNuYXBzaG90dGVyKSBSZWdpc3RlclJvb3RmcyhjaGFpbklE'
     'LCByb290ZnNQYXRoIHN0cmluZykgZXJyb3IgewoJcy5tdS5Mb2NrKCkKCWRlZmVyIHMubXUuVW5sb2NrKCkKCWNvbmZpZyA6'
     'PSBzLmdldENvbmZpZygpCgljb25maWdbY2hhaW5JRF0gPSByb290ZnNQYXRoCglkYXRhLCBlcnIgOj0ganNvbi5NYXJzaGFs'
     'SW5kZW50KGNvbmZpZywgIiIsICIgICIpCglpZiBlcnIgIT0gbmlsIHsKCQlyZXR1cm4gZXJyCgl9Cgl0bXAsIGVyciA6PSBv'
     'cy5DcmVhdGVUZW1wKHMucm9vdCwgImNvbmZpZy0qLnRtcCIpCglpZiBlcnIgIT0gbmlsIHsKCQlyZXR1cm4gZm10LkVycm9y'
     'ZigiY3JlYXRlIHRlbXAgZmlsZTogJXciLCBlcnIpCgl9Cgl0bXBQYXRoIDo9IHRtcC5OYW1lKCkKCWlmIF8sIGVyciA6PSB0'
     'bXAuV3JpdGUoZGF0YSk7IGVyciAhPSBuaWwgewoJCXRtcC5DbG9zZSgpCgkJb3MuUmVtb3ZlKHRtcFBhdGgpCgkJcmV0dXJu'
     'IGVycgoJfQoJaWYgZXJyIDo9IHRtcC5DbG9zZSgpOyBlcnIgIT0gbmlsIHsKCQlvcy5SZW1vdmUodG1wUGF0aCkKCQlyZXR1'
     'cm4gZXJyCgl9CglyZXR1cm4gb3MuUmVuYW1lKHRtcFBhdGgsIHMuY29uZmlnUGF0aCgpKQp9CgovLyBjb25maWd1cmVkUm9v'
     'dGZzIHJldHVybnMgdGhlIHJvb3RmcyBwYXRoIGlmIHRoZSBrZXkgaXMgcmVnaXN0ZXJlZCBpbiBjb25maWcuCi8vIEhhbmRs'
     'ZXMgbmFtZXNwYWNlZCBrZXlzIGxpa2UgIm1vYnkvMi9zaGEyNTY6YWJjLi4uIiBieSBhbHNvIGNoZWNraW5nIHRoZQovLyBi'
     'YXJlIGNoYWluIElEICgic2hhMjU2OmFiYy4uLiIpLgpmdW5jIChzICpTbmFwc2hvdHRlcikgY29uZmlndXJlZFJvb3Rmcyhr'
     'ZXkgc3RyaW5nKSAoc3RyaW5nLCBib29sKSB7Cgljb25maWcgOj0gcy5nZXRDb25maWcoKQoJaWYgcCwgb2sgOj0gY29uZmln'
     'W2tleV07IG9rIHsKCQlyZXR1cm4gcCwgdHJ1ZQoJfQoJLy8gU3RyaXAgbmFtZXNwYWNlIHByZWZpeCAoZS5nLiAibW9ieS8y'
     'LyIpIGFuZCByZXRyeQoJaWYgaSA6PSBzdHJpbmdzLkxhc3RJbmRleChrZXksICIvc2hhMjU2OiIpOyBpID49IDAgewoJCWJh'
     'cmUgOj0ga2V5W2krMTpdCgkJaWYgcCwgb2sgOj0gY29uZmlnW2JhcmVdOyBvayB7CgkJCXJldHVybiBwLCB0cnVlCgkJfQoJ'
     'fQoJcmV0dXJuICIiLCBmYWxzZQp9CgpmdW5jIChzICpTbmFwc2hvdHRlcikgU3RhdChjdHggY29udGV4dC5Db250ZXh0LCBr'
     'ZXkgc3RyaW5nKSAoc25hcHNob3RzLkluZm8sIGVycm9yKSB7CglzLm11LlJMb2NrKCkKCWRlZmVyIHMubXUuUlVubG9jaygp'
     'CgoJaWYgc24sIG9rIDo9IHMuc25hcHNba2V5XTsgb2sgewoJCWxvZy5QcmludGYoIltERUJVR10gU3RhdCglcSkgLT4gZm91'
     'bmQgaW4gbWVtb3J5LCBraW5kPSV2Iiwga2V5LCBzbi5pbmZvLktpbmQpCgkJcmV0dXJuIHNuLmluZm8sIG5pbAoJfQoKCS8v'
     'IENoZWNrIHBlcnNpc3RlbnQgY29uZmlnIChmb3Igc3Vydml2aW5nIHJlc3RhcnRzKQoJaWYgXywgb2sgOj0gcy5jb25maWd1'
     'cmVkUm9vdGZzKGtleSk7IG9rIHsKCQlsb2cuUHJpbnRmKCJbREVCVUddIFN0YXQoJXEpIC0+IGZvdW5kIGluIGNvbmZpZyIs'
     'IGtleSkKCQlyZXR1cm4gc25hcHNob3RzLkluZm97CgkJCU5hbWU6ICAgIGtleSwKCQkJS2luZDogICAgc25hcHNob3RzLktp'
     'bmRDb21taXR0ZWQsCgkJCUNyZWF0ZWQ6IHRpbWUuTm93KCksCgkJCVVwZGF0ZWQ6IHRpbWUuTm93KCksCgkJfSwgbmlsCgl9'
     'CgoJbG9nLlByaW50ZigiW0RFQlVHXSBTdGF0KCVxKSAtPiBub3QgZm91bmQiLCBrZXkpCglyZXR1cm4gc25hcHNob3RzLklu'
     'Zm97fSwgZm10LkVycm9yZigic25hcHNob3QgJXE6ICV3Iiwga2V5LCBlcnJkZWZzLkVyck5vdEZvdW5kKQp9CgpmdW5jIChz'
     'ICpTbmFwc2hvdHRlcikgVXBkYXRlKGN0eCBjb250ZXh0LkNvbnRleHQsIGluZm8gc25hcHNob3RzLkluZm8sIGZpZWxkcGF0'
     'aHMgLi4uc3RyaW5nKSAoc25hcHNob3RzLkluZm8sIGVycm9yKSB7CglzLm11LkxvY2soKQoJZGVmZXIgcy5tdS5VbmxvY2so'
     'KQoKCWxvZy5QcmludGYoIltERUJVR10gVXBkYXRlKCVxLCBmaWVsZHBhdGhzPSV2KSIsIGluZm8uTmFtZSwgZmllbGRwYXRo'
     'cykKCglzbiwgb2sgOj0gcy5zbmFwc1tpbmZvLk5hbWVdCglpZiAhb2sgewoJCXJldHVybiBzbmFwc2hvdHMuSW5mb3t9LCBm'
     'bXQuRXJyb3JmKCJzbmFwc2hvdCAlcTogJXciLCBpbmZvLk5hbWUsIGVycmRlZnMuRXJyTm90Rm91bmQpCgl9CgoJaWYgbGVu'
     'KGZpZWxkcGF0aHMpID09IDAgewoJCXNuLmluZm8uTGFiZWxzID0gaW5mby5MYWJlbHMKCX0gZWxzZSB7CgkJZm9yIF8sIGZw'
     'IDo9IHJhbmdlIGZpZWxkcGF0aHMgewoJCQlpZiBmcCA9PSAibGFiZWxzIiB7CgkJCQlzbi5pbmZvLkxhYmVscyA9IGluZm8u'
     'TGFiZWxzCgkJCX0KCQl9Cgl9Cglzbi5pbmZvLlVwZGF0ZWQgPSB0aW1lLk5vdygpCglyZXR1cm4gc24uaW5mbywgbmlsCn0K'
     'CmZ1bmMgKHMgKlNuYXBzaG90dGVyKSBVc2FnZShjdHggY29udGV4dC5Db250ZXh0LCBrZXkgc3RyaW5nKSAoc25hcHNob3Rz'
     'LlVzYWdlLCBlcnJvcikgewoJbG9nLlByaW50ZigiW0RFQlVHXSBVc2FnZSglcSkiLCBrZXkpCglyZXR1cm4gc25hcHNob3Rz'
     'LlVzYWdle30sIG5pbAp9CgpmdW5jIChzICpTbmFwc2hvdHRlcikgTW91bnRzKGN0eCBjb250ZXh0LkNvbnRleHQsIGtleSBz'
     'dHJpbmcpIChbXW1vdW50Lk1vdW50LCBlcnJvcikgewoJcy5tdS5STG9jaygpCglkZWZlciBzLm11LlJVbmxvY2soKQoKCWlm'
     'IHNuLCBvayA6PSBzLnNuYXBzW2tleV07IG9rIHsKCQlsb2cuUHJpbnRmKCJbREVCVUddIE1vdW50cyglcSkgLT4gbWVtb3J5'
     'IHJvb3Rmcz0lcyIsIGtleSwgc24ucm9vdGZzKQoJCXJldHVybiBiaW5kTW91bnQoc24ucm9vdGZzKSwgbmlsCgl9CglpZiBy'
     'b290ZnMsIG9rIDo9IHMuY29uZmlndXJlZFJvb3RmcyhrZXkpOyBvayB7CgkJbG9nLlByaW50ZigiW0RFQlVHXSBNb3VudHMo'
     'JXEpIC0+IGNvbmZpZyByb290ZnM9JXMiLCBrZXksIHJvb3RmcykKCQlyZXR1cm4gYmluZE1vdW50KHJvb3RmcyksIG5pbAoJ'
     'fQoJbG9nLlByaW50ZigiW0RFQlVHXSBNb3VudHMoJXEpIC0+IG5vdCBmb3VuZCIsIGtleSkKCXJldHVybiBuaWwsIGZtdC5F'
     'cnJvcmYoInNuYXBzaG90ICVxOiAldyIsIGtleSwgZXJyZGVmcy5FcnJOb3RGb3VuZCkKfQoKZnVuYyAocyAqU25hcHNob3R0'
     'ZXIpIFByZXBhcmUoY3R4IGNvbnRleHQuQ29udGV4dCwga2V5LCBwYXJlbnQgc3RyaW5nLCBvcHRzIC4uLnNuYXBzaG90cy5P'
     'cHQpIChbXW1vdW50Lk1vdW50LCBlcnJvcikgewoJbG9nLlByaW50ZigiW0RFQlVHXSBQcmVwYXJlKGtleT0lcSwgcGFyZW50'
     'PSVxKSIsIGtleSwgcGFyZW50KQoJcmV0dXJuIHMuY3JlYXRlU25hcHNob3QoY3R4LCBzbmFwc2hvdHMuS2luZEFjdGl2ZSwg'
     'a2V5LCBwYXJlbnQsIG9wdHMuLi4pCn0KCmZ1bmMgKHMgKlNuYXBzaG90dGVyKSBWaWV3KGN0eCBjb250ZXh0LkNvbnRleHQs'
     'IGtleSwgcGFyZW50IHN0cmluZywgb3B0cyAuLi5zbmFwc2hvdHMuT3B0KSAoW11tb3VudC5Nb3VudCwgZXJyb3IpIHsKCWxv'
     'Zy5QcmludGYoIltERUJVR10gVmlldyhrZXk9JXEsIHBhcmVudD0lcSkiLCBrZXksIHBhcmVudCkKCXJldHVybiBzLmNyZWF0'
     'ZVNuYXBzaG90KGN0eCwgc25hcHNob3RzLktpbmRWaWV3LCBrZXksIHBhcmVudCwgb3B0cy4uLikKfQoKZnVuYyAocyAqU25h'
     'cHNob3R0ZXIpIGNyZWF0ZVNuYXBzaG90KGN0eCBjb250ZXh0LkNvbnRleHQsIGtpbmQgc25hcHNob3RzLktpbmQsIGtleSwg'
     'cGFyZW50IHN0cmluZywgb3B0cyAuLi5zbmFwc2hvdHMuT3B0KSAoW11tb3VudC5Nb3VudCwgZXJyb3IpIHsKCXMubXUuTG9j'
     'aygpCglkZWZlciBzLm11LlVubG9jaygpCgoJaWYgXywgb2sgOj0gcy5zbmFwc1trZXldOyBvayB7CgkJbG9nLlByaW50Zigi'
     'W0RFQlVHXSBjcmVhdGVTbmFwc2hvdCglcSkgLT4gYWxyZWFkeSBleGlzdHMiLCBrZXkpCgkJcmV0dXJuIG5pbCwgZm10LkVy'
     'cm9yZigic25hcHNob3QgJXE6ICV3Iiwga2V5LCBlcnJkZWZzLkVyckFscmVhZHlFeGlzdHMpCgl9CgoJdmFyIGJhc2Ugc25h'
     'cHNob3RzLkluZm8KCWZvciBfLCBvcHQgOj0gcmFuZ2Ugb3B0cyB7CgkJb3B0KCZiYXNlKQoJfQoJLy8gRGV0ZXJtaW5lIHJv'
     'b3RmczogY29uZmlnKHBhcmVudCkgPiBwYXJlbnQncyBzdG9yZWQgcm9vdGZzID4gdGVtcCBkaXIKCXJvb3RmcyA6PSAiIgoJ'
     'c291cmNlIDo9ICJub25lIgoJaWYgcGFyZW50ICE9ICIiIHsKCQlpZiByLCBvayA6PSBzLmNvbmZpZ3VyZWRSb290ZnMocGFy'
     'ZW50KTsgb2sgewoJCQlyb290ZnMgPSByCgkJCXNvdXJjZSA9ICJjb25maWciCgkJfQoJfQoJaWYgcm9vdGZzID09ICIiICYm'
     'IHBhcmVudCAhPSAiIiB7CgkJaWYgcCwgb2sgOj0gcy5zbmFwc1twYXJlbnRdOyBvayB7CgkJCXJvb3RmcyA9IHAucm9vdGZz'
     'CgkJCXNvdXJjZSA9ICJwYXJlbnQiCgkJfQoJfQoJaWYgcm9vdGZzID09ICIiIHsKCQlkaXIsIGVyciA6PSBvcy5Na2RpclRl'
     'bXAocy5yb290LCAic25hcC0iKQoJCWlmIGVyciAhPSBuaWwgewoJCQlyZXR1cm4gbmlsLCBmbXQuRXJyb3JmKCJjcmVhdGUg'
     'dGVtcCBkaXI6ICV3IiwgZXJyKQoJCX0KCQlyb290ZnMgPSBkaXIKCQlzb3VyY2UgPSAidGVtcGRpciIKCX0KCglsb2cuUHJp'
     'bnRmKCJbREVCVUddIGNyZWF0ZVNuYXBzaG90KCVxKSAtPiByb290ZnM9JXMgKHNvdXJjZT0lcykiLCBrZXksIHJvb3Rmcywg'
     'c291cmNlKQoKCW5vdyA6PSB0aW1lLk5vdygpCglzLnNuYXBzW2tleV0gPSAmc25hcHNob3R7CgkJaW5mbzogc25hcHNob3Rz'
     'LkluZm97CgkJCU5hbWU6ICAgIGtleSwKCQkJUGFyZW50OiAgcGFyZW50LAoJCQlLaW5kOiAgICBraW5kLAoJCQlMYWJlbHM6'
     'ICBiYXNlLkxhYmVscywKCQkJQ3JlYXRlZDogbm93LAoJCQlVcGRhdGVkOiBub3csCgkJfSwKCQlyb290ZnM6IHJvb3RmcywK'
     'CX0KCXJldHVybiBiaW5kTW91bnQocm9vdGZzKSwgbmlsCn0KCmZ1bmMgKHMgKlNuYXBzaG90dGVyKSBDb21taXQoY3R4IGNv'
     'bnRleHQuQ29udGV4dCwgbmFtZSwga2V5IHN0cmluZywgb3B0cyAuLi5zbmFwc2hvdHMuT3B0KSBlcnJvciB7CglzLm11Lkxv'
     'Y2soKQoJZGVmZXIgcy5tdS5VbmxvY2soKQoKCXNuLCBvayA6PSBzLnNuYXBzW2tleV0KCWlmICFvayB7CgkJbG9nLlByaW50'
     'ZigiW0RFQlVHXSBDb21taXQoJXEsICVxKSAtPiBrZXkgbm90IGZvdW5kIiwgbmFtZSwga2V5KQoJCXJldHVybiBmbXQuRXJy'
     'b3JmKCJzbmFwc2hvdCAlcTogJXciLCBrZXksIGVycmRlZnMuRXJyTm90Rm91bmQpCgl9CgoJdmFyIGJhc2Ugc25hcHNob3Rz'
     'LkluZm8KCWZvciBfLCBvcHQgOj0gcmFuZ2Ugb3B0cyB7CgkJb3B0KCZiYXNlKQoJfQoKCWxvZy5QcmludGYoIltERUJVR10g'
     'Q29tbWl0KCVxLCAlcSkgcm9vdGZzPSVzIGxhYmVscz0ldiIsIG5hbWUsIGtleSwgc24ucm9vdGZzLCBiYXNlLkxhYmVscykK'
     'CglkZWxldGUocy5zbmFwcywga2V5KQoJc24uaW5mby5OYW1lID0gbmFtZQoJc24uaW5mby5LaW5kID0gc25hcHNob3RzLktp'
     'bmRDb21taXR0ZWQKCXNuLmluZm8uVXBkYXRlZCA9IHRpbWUuTm93KCkKCWlmIGJhc2UuTGFiZWxzICE9IG5pbCB7CgkJc24u'
     'aW5mby5MYWJlbHMgPSBiYXNlLkxhYmVscwoJfQoJcy5zbmFwc1tuYW1lXSA9IHNuCglyZXR1cm4gbmlsCn0KCmZ1bmMgKHMg'
     'KlNuYXBzaG90dGVyKSBSZW1vdmUoY3R4IGNvbnRleHQuQ29udGV4dCwga2V5IHN0cmluZykgZXJyb3IgewoJcy5tdS5Mb2Nr'
     'KCkKCWRlZmVyIHMubXUuVW5sb2NrKCkKCWxvZy5QcmludGYoIltERUJVR10gUmVtb3ZlKCVxKSIsIGtleSkKCWRlbGV0ZShz'
     'LnNuYXBzLCBrZXkpCglyZXR1cm4gbmlsCn0KCmZ1bmMgKHMgKlNuYXBzaG90dGVyKSBXYWxrKGN0eCBjb250ZXh0LkNvbnRl'
     'eHQsIGZuIHNuYXBzaG90cy5XYWxrRnVuYywgZmlsdGVycyAuLi5zdHJpbmcpIGVycm9yIHsKCXMubXUuUkxvY2soKQoJZGVm'
     'ZXIgcy5tdS5SVW5sb2NrKCkKCgljb25maWcgOj0gcy5nZXRDb25maWcoKQoJbG9nLlByaW50ZigiW0RFQlVHXSBXYWxrKGZp'
     'bHRlcnM9JXYpIHNuYXBzPSVkIGNvbmZpZz0lZCIsIGZpbHRlcnMsIGxlbihzLnNuYXBzKSwgbGVuKGNvbmZpZykpCgoJZm9y'
     'IF8sIHNuIDo9IHJhbmdlIHMuc25hcHMgewoJCWlmIGVyciA6PSBmbihjdHgsIHNuLmluZm8pOyBlcnIgIT0gbmlsIHsKCQkJ'
     'cmV0dXJuIGVycgoJCX0KCX0KCS8vIEFsc28gd2FsayBjb25maWcgZW50cmllcwoJZm9yIGtleSA6PSByYW5nZSBjb25maWcg'
     'ewoJCWluZm8gOj0gc25hcHNob3RzLkluZm97CgkJCU5hbWU6ICAgIGtleSwKCQkJS2luZDogICAgc25hcHNob3RzLktpbmRD'
     'b21taXR0ZWQsCgkJCUNyZWF0ZWQ6IHRpbWUuTm93KCksCgkJCVVwZGF0ZWQ6IHRpbWUuTm93KCksCgkJfQoJCWlmIGVyciA6'
     'PSBmbihjdHgsIGluZm8pOyBlcnIgIT0gbmlsIHsKCQkJcmV0dXJuIGVycgoJCX0KCX0KCXJldHVybiBuaWwKfQoKZnVuYyAo'
     'cyAqU25hcHNob3R0ZXIpIENsb3NlKCkgZXJyb3IgewoJbG9nLlByaW50ZigiW0RFQlVHXSBDbG9zZSgpIikKCXJldHVybiBu'
     'aWwKfQoKZnVuYyBiaW5kTW91bnQocGF0aCBzdHJpbmcpIFtdbW91bnQuTW91bnQgewoJcmV0dXJuIFtdbW91bnQuTW91bnR7'
     'CgkJewoJCQlUeXBlOiAgICAiYmluZCIsCgkJCVNvdXJjZTogIHBhdGgsCgkJCU9wdGlvbnM6IFtdc3RyaW5neyJyYmluZCIs'
     'ICJydyJ9LAoJCX0sCgl9Cn0K'
     ),
)

_AENV_COMPOSE_PREFIX = "aenv/aenv-compose:"
# The compose start's budget ends this long before Harbor's bound on start() (the task's
# build_timeout_sec): room for the failed up's diagnostics (ps + logs, 20 s each), the
# down (_COMPOSE_DOWN_TIMEOUT_S) and the delete, and for the steps after up. At most
# COMPOSE_START_MARGIN_FRACTION of a short build timeout; never below COMPOSE_MIN_STARTUP_S.
COMPOSE_START_MARGIN_S = 120.0
COMPOSE_START_MARGIN_FRACTION = 0.4
COMPOSE_MIN_STARTUP_S = 30.0


def compose_start_margin_s(build_timeout_s: float) -> float:
    """How long before Harbor's start() bound the compose budget ends (constants above)."""
    return min(COMPOSE_START_MARGIN_S, COMPOSE_START_MARGIN_FRACTION * max(0.0, float(build_timeout_s)))


COMPOSE_BUILD_TIMEOUT_S = 1800.0  # `aenv build --image` (golang + docker layers) on a cold builder


def _compose_image_sources() -> tuple[tuple[str, bytes], ...]:
    return tuple((path, base64.b64decode(data)) for path, data in COMPOSE_IMAGE_SOURCE)


def _build_context(target: Path) -> None:
    """Expand the embedded sources under ``target`` honouring the shipped .dockerignore.

    Mirrors what ``docker build images/compose`` sends: the ignore rules exclude
    ``plain-snapshotter/README.md`` and ``.gitignore``, so they are not part of
    the build either.  The fingerprint still covers the whole upstream set.
    """
    sources = _compose_image_sources()
    ignore = dict(sources).get(".dockerignore", b"").decode().splitlines()
    rules = [line.strip() for line in ignore if line.strip() and not line.startswith("#")]

    def excluded(path: str) -> bool:
        # Docker's semantics: the last matching rule wins, a leading "!" re-includes.
        keep = False
        for rule in rules:
            negated = rule.startswith("!")
            pattern = rule[1:] if negated else rule
            if fnmatch.fnmatch(path, pattern):
                keep = negated
        return not keep

    for path, data in sources:
        if excluded(path) and path not in _DOCKERIGNORE_ONLY:
            continue
        target_path = target / path
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_bytes(data)


def compose_guest_image() -> str:
    """The pinned compose guest image reference ``aenv/aenv-compose:<fingerprint>``."""
    return f"{_AENV_COMPOSE_PREFIX}{_fingerprint(_compose_image_sources())}"


def build_compose_guest_image(context: Path, *, runner: Callable[..., Any] | None = None) -> None:
    """``aenv build --image --name aenv-compose:<fp> <context>``; raise on failure.

    Called only when the gateway reports the image missing: the reference is
    derived from the same fingerprint, so a successful build is what a retried
    create resolves.  Output goes to the log, not stdout.
    """
    run = subprocess.run if runner is None else runner
    name = compose_guest_image().removeprefix("aenv/")
    argv = ["aenv", "build", "--image", "--name", name, str(context)]
    try:
        result = run(argv, capture_output=True, text=True, timeout=COMPOSE_BUILD_TIMEOUT_S)
    except FileNotFoundError as exc:
        raise AgentenvError("building the compose guest image needs the `aenv` CLI on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise AgentenvError(
            f"compose guest image build timed out after {COMPOSE_BUILD_TIMEOUT_S:.0f} s") from exc
    if result.returncode != 0:
        tail = ((result.stderr or "") + (result.stdout or "")).strip()[-2000:]
        raise AgentenvError(f"compose guest image build failed ({result.returncode}): {tail}")
    logger.info("built compose guest image %s", compose_guest_image())


# One build per guest image per process: concurrent trials that all miss the
# image wait on the first one's build instead of each running ``aenv build``.
# A ``concurrent.futures.Future`` rather than an ``asyncio.Lock``: trials run on
# several event loops (one per worker thread) and an asyncio lock binds to one.
_GUEST_BUILDS: dict[str, concurrent.futures.Future[None]] = {}
_GUEST_BUILDS_LOCK = threading.Lock()


def _build_guest_image_now() -> None:
    context = Path(tempfile.mkdtemp(prefix="yeto-compose-image-"))
    try:
        _build_context(context)
        build_compose_guest_image(context)
    finally:
        shutil.rmtree(context, ignore_errors=True)


async def ensure_compose_guest_image(image: str) -> None:
    """Build ``image`` once for the process; later callers await that build.

    A finished build is cached, so a miss after it does not build again; a
    failed one is forgotten and the next miss retries.  The build runs in its
    own thread and is marked running before anyone awaits it: a cancelled
    trial stops waiting, never the build the other trials share.
    """
    with _GUEST_BUILDS_LOCK:
        build = _GUEST_BUILDS.get(image)
        if build is None or (build.done() and build.exception() is not None):
            build = concurrent.futures.Future()
            build.set_running_or_notify_cancel()
            _GUEST_BUILDS[image] = build
            logger.info("compose guest image %s is not published; building it once", image)

            def run(build: concurrent.futures.Future[None] = build) -> None:
                try:
                    _build_guest_image_now()
                except BaseException as exc:  # noqa: BLE001  handed to every waiter
                    build.set_exception(exc)
                else:
                    build.set_result(None)

            threading.Thread(target=run, name="yeto-compose-guest-build", daemon=True).start()
    await asyncio.wrap_future(build)


def _with_service_targets(plan: Any) -> Any:
    """Point ``main``'s loopback target at the service that listens there.

    Harbor's docker provider puts every service in one network namespace, so a
    delivery task may say ``RLF_TARGET_HOST=127.0.0.1``.  In the guest, main and
    the services share the project network instead, where the target answers
    to its service name (:func:`.agentenv_compose.rewrite_loopback`).  This
    runs after :func:`_with_main_env` so the task env's own target entries are
    rewritten too.
    """
    from dataclasses import is_dataclass, replace

    compose = rewrite_loopback(plan.compose)
    if compose == plan.compose:
        return plan
    if is_dataclass(plan) and not isinstance(plan, type):
        return replace(plan, compose=compose)
    return SimpleNamespace(**{**vars(plan), "compose": compose})


def _with_main_env(plan: Any, env: Mapping[str, str]) -> Any:
    """Publish the task's ``[environment].env`` into ``main``'s container env.

    A single-image microVM is created with that env; a compose guest has no such
    channel, so the values go onto the rendered main service instead (main-only,
    like Harbor's persistent env).  The guest's Compose interpolates the file
    once more, and the planner escapes what it rendered (``$`` -> ``$$``); the
    values added here are escaped the same way, or a ``$`` in one would be
    expanded (to empty) inside the guest.  Unset keys are skipped.
    """
    from dataclasses import is_dataclass, replace

    if not env:
        return plan
    compose = json.loads(json.dumps(plan.compose))
    main = compose.setdefault("services", {}).setdefault(MAIN_SERVICE, {})
    current = main.get("environment") or {}
    escaped = {str(k): str(v).replace("$", "$$") for k, v in env.items()}
    if isinstance(current, dict):
        current = {**escaped, **current}  # the project wins
    else:  # list form ("KEY=VALUE")
        present = {item.partition("=")[0] for item in current}
        current = [f"{k}={v}" for k, v in escaped.items() if k not in present] + list(current)
    main["environment"] = current
    if is_dataclass(plan) and not isinstance(plan, type):
        return replace(plan, compose=compose)
    return SimpleNamespace(**{**vars(plan), "compose": compose})


def egress_rules(policy: NetworkPolicy) -> tuple[list[str], list[str]]:
    """``(allowOut, denyOut)`` for a Harbor policy, in AgentENV's own shapes.

    Only an allowlist has entries; every IPv4 literal is pinned to ``/32`` and a
    DNS name passes through.  ``denyOut`` is always ``["0.0.0.0/0"]`` for an
    allowlist so the listed exceptions are the only reachable destinations (a
    name rule needs a deny-all base).  ``disable_internet`` already rejects
    everything else for the no-network mode, so it sends no lists.
    """
    if policy.network_mode != NetworkMode.ALLOWLIST:
        return [], []
    allow: list[str] = []
    for entry in policy.allowed_hosts:
        try:
            address = ipaddress.ip_address(entry)
        except ValueError:
            allow.append(entry)  # a name (CIDRs are already strings with "/")
        else:
            allow.append(f"{address}/32")
    return allow, ["0.0.0.0/0"]


REACH_TRIES_ENV = "YETO_AGENTENV_REACH_TRIES"  # attempts_n
REACH_TIMEOUT_ENV = "YETO_AGENTENV_REACH_TIMEOUT_S"  # timeout_s


class AgentenvEnvironment(ComposeServiceOpsMixin, BaseEnvironment):
    """One AgentENV microVM booted from the task image/template.

    Extra kwargs (``EnvironmentConfig.kwargs``): ``ttl_s`` (microVM auto-stop, a
    backstop for a lost delete), ``client`` (an
    :class:`~.agentenv_client.AgentenvClient`) and ``quota`` (an
    :class:`~.agentenv_client.AgentenvQuota`), both for tests.  Without ``quota``
    the environment takes the process quota, so it must be built inside the
    running loop (Harbor builds it in ``Trial.create``).

    ``pool``: ``True`` takes the process
    :class:`~.agentenv_pool.AgentenvSandboxPool`, a pool object takes that one,
    ``None`` (default) follows ``YETO_AGENTENV_POOL=1``, ``False`` never pools.

    ``image_entrypoint``: start the image's ENTRYPOINT on a single-image microVM
    (module doc); ``None`` (default) follows ``YETO_AGENTENV_IMAGE_ENTRYPOINT``
    (on unless ``0``).
    """

    def __init__(self, *args: Any, ttl_s: int | None = None, client: Any = None,
                 quota: AgentenvQuota | None = None,
                 pool: bool | AgentenvSandboxPool | None = None,
                 reach_endpoints: Mapping[str, str] | None = None,
                 compose_interpolation_env: Mapping[str, str] | None = None,
                 aenv_images: Mapping[str, str] | None = None,
                 image_entrypoint: bool | None = None, agent_template: str | None = None,
                 metadata: Mapping[str, Any] | None = None, **kwargs: Any) -> None:
        # BaseEnvironment invokes _validate_definition during its constructor.
        self._agent_template = agent_template if agent_template is not None else (metadata or {}).get("agent_template")
        super().__init__(*args, **kwargs)
        # ``{docker_ref: aenv_ref}`` for compose images (see agentenv_compose.load_image_map).
        if aenv_images is not None and not isinstance(aenv_images, Mapping):
            raise ValueError("aenv_images must be a mapping")
        self._aenv_images = {str(k): str(v) for k, v in (aenv_images or {}).items()}
        # Compose-file interpolation only (``${FLAG}``); not folded into the
        # persistent env, which is copied into the main container.
        if compose_interpolation_env is not None and not isinstance(compose_interpolation_env, Mapping):
            raise ValueError("compose_interpolation_env must be a mapping")
        self._compose_interpolation_env = {str(k): str(v) for k, v in (compose_interpolation_env or {}).items()}
        self._client = client  # built lazily (needs e2b); only a no-pool, non-compose env starts now
        self._quota = quota
        # Explicit ``{name: url}`` reachability targets (tests / advanced callers);
        # ``None`` discovers them from the trial + process env (:meth:`_reach_endpoints`).
        self._reach_override = dict(reach_endpoints) if reach_endpoints is not None else None
        self._sandbox_kwargs: dict[str, Any] = {}
        if ttl_s is not None:
            self._sandbox_kwargs["ttl_s"] = ttl_s
        if pool is None:
            pool = os.environ.get(POOL_ENV, "").strip() == "1"
        self._pool: AgentenvSandboxPool | None = process_pool() if pool is True else (pool or None)
        if self._pool is not None and self._restricted_network:
            # A pooled microVM is recycled for the next task with whatever egress
            # it was left on, and the pool cannot set one: own the microVM instead.
            logger.info("agentenv %s: non-public network policy, not pooled", self.session_id)
            self._pool = None
        # The image ENTRYPOINT this single-image microVM starts (None: none).
        self._entrypoint_config: dict[str, Any] | None = None
        self._entrypoint_pid: str | None = None
        if image_entrypoint is None:
            image_entrypoint = os.environ.get(IMAGE_ENTRYPOINT_ENV, "").strip() != "0"
        if image_entrypoint and not self._uses_compose and not self._agent_template:
            config = image_config_for(self.environment_dir, self.task_env_config.docker_image)
            if config and config.get("entrypoint"):
                self._entrypoint_config = config
                if self._pool is not None:
                    # Its processes would outlive the recycle into the next task.
                    logger.info("agentenv %s: image ENTRYPOINT, not pooled", self.session_id)
                    self._pool = None
        self._sandbox: AgentenvSandbox | None = None
        self._failed_io = False
        self._reattached = False
        self._compose_guest: Any = None  # a ComposeGuest while a compose project runs
        self._raw_plan: Any = None  # the planner's rendering (compose tasks)
        self._compose_plan: Any = None  # the plan the running project was started from
        # A compose microVM holds inner docker state a recycle cannot clear, and its
        # spec carries drives; correctness rests on a cold create.
        self._pool = None if self._uses_compose else self._pool
        if self._pool is not None or self._uses_compose:
            return
        self._client = self._client if self._client is not None else process_client()
        self._quota = self._quota if self._quota is not None else process_quota()
        self._sandbox = AgentenvSandbox(
            self._client, self._quota, name=self.session_id, template=self._template(),
            **self._sandbox_kwargs,
        )

    @staticmethod
    def type() -> str:
        return "agentenv"

    @property
    def capabilities(self) -> EnvironmentCapabilities:
        # Egress is AgentENV's ``/network`` egress fields (:meth:`_apply_network_policy`):
        # public / allowlist / no-network, switchable at runtime.  Every restricted
        # policy is enforceable because a restricted environment is never pooled
        # (``__init__``), so it always holds a client.  IPv6 and wildcard hostnames
        # stay off -- the gateway rejects IPv6 CIDRs and its domain rules are exact,
        # so advertising them would pass validation the gateway then refuses.
        return EnvironmentCapabilities(
            docker_compose=True, dynamic_network_policy=True, disable_internet=True,
            network_allowlist=True, network_allowlist_hostnames=True,
            network_allowlist_ipv4_addresses=True, network_allowlist_ipv4_cidrs=True)

    @property
    def _restricted_network(self) -> bool:
        """The baseline or any planned phase is allowlist / no-network."""
        policies = [self._network_policy, *self._phase_network_policies]
        return any(policy.network_mode != NetworkMode.PUBLIC for policy in policies)

    def _template(self) -> str:
        """A task's explicit snapshot takes precedence over its OCI image."""
        return self._agent_template or self.task_env_config.docker_image

    @property
    def _compose_file(self) -> Path:
        return self.environment_dir / "docker-compose.yaml"

    @property
    def _uses_compose(self) -> bool:
        """The task carries a compose project (or overlays one): a compose sandbox.

        Dockerfile-only tasks are not compose here (AgentENV has no Dockerfile
        build of the microVM itself, only an image or a compose project).
        """
        return self._compose_file.is_file() or bool(self.extra_docker_compose_paths)

    def _validate_definition(self) -> None:
        if self.extra_docker_compose_paths and not self._compose_file.is_file():
            # A pure overlay has nothing to absorb it.  Reject at construction:
            # starting one would only fail later, after a sandbox was paid for.
            raise ComposeDefinitionError(
                "a pure extra_docker_compose overlay without a base project is not supported yet")
        if self._uses_compose:
            return
        # Harbor passes only [environment] to this constructor, not the task's metadata.
        if self._agent_template is None:
            metadata = getattr(self.task_env_config, "metadata", None) or {}
            self._agent_template = metadata.get("agent_template")
        task = self.environment_dir.parent / "task.toml"
        if self._agent_template is None and task.is_file():
            self._agent_template = tomllib.loads(task.read_text()).get("metadata", {}).get("agent_template")
        if self._agent_template is not None:
            if not isinstance(self._agent_template, str) or not self._agent_template.strip():
                raise ValueError("metadata.agent_template must be a non-empty string")
            self._agent_template = self._agent_template.strip()
        if not self._template():
            raise ValueError("agentenv provider needs [environment].docker_image, "
                             "[metadata].agent_template or environment/docker-compose.yaml; "
                             "a Dockerfile alone is not enough")

    @property
    def sandbox_id(self) -> str | None:
        return None if self._sandbox is None else self._sandbox.sandbox_id

    @property
    def usage_seconds(self) -> float | None:
        """Billable seconds of this microVM, read just before the delete (``None`` while pooled)."""
        return None if self._sandbox is None else self._sandbox.usage_seconds

    @property
    def start_timings(self) -> dict[str, float]:
        """Seconds per start phase (``create_s``, ...)."""
        return {} if self._sandbox is None else dict(self._sandbox.timings)

    async def _stop_compose(self) -> None:
        """Bring the project down, then delete the microVM.

        A failed ``down`` only logs: the delete still runs and the TTL backstops
        a lost one, or the sandbox keeps billing for nothing.
        """
        self._compose_guest = None
        plan, self._compose_plan = self._compose_plan, None
        if self._sandbox is None:
            return
        if plan is not None:
            await self._sandbox.stop_compose(plan)
        else:
            await self._sandbox.close()

    def _box(self) -> AgentenvSandbox:
        if self._sandbox is None:
            raise RuntimeError("agentenv environment is not started")
        return self._sandbox

    async def start(self, force_build: bool) -> None:
        if self._reattached:
            return
        if self._uses_compose:
            return await self._start_compose(force_build)
        spec = SandboxSpec(
            template=self._template(),
            prebaked=bool(self._agent_template),
            workdir=self.task_env_config.workdir,
            cpus=self._effective_cpus,
            memory_mb=self._effective_memory_mb,
            env=self._startup_env(),
        )
        if self._pool is not None:
            self._sandbox = await self._pool.acquire(spec, name=self.session_id, **self._sandbox_kwargs)
        else:
            await self._box().start(spec)
        try:
            await self.ensure_dirs(self._mount_targets(writable_only=True))
            # Harbor's separate verifier skips the tests upload and expects
            # start() to have copied the environment dir (tests/ there) into
            # the workdir for a prebuilt image, as its own providers do.
            await self._upload_environment_dir_after_start()
            await self._install_baseline_network()
            await self._start_image_entrypoint()
            await self._network_check()
        except BaseException as exc:
            self._failed_io = not isinstance(exc, asyncio.CancelledError)
            await self.stop(delete=True)
            raise

    async def _start_image_entrypoint(self) -> None:
        """Start the image's ENTRYPOINT with the keep-alive CMD, detached (module doc).

        Returns once the guest has forked it; a failure to start it is logged, not
        raised (the trial goes on: the task's health checks and verifier show it)."""
        config = self._entrypoint_config
        if not config:
            return
        entrypoint = [str(part) for part in config["entrypoint"]]
        try:
            out = await self._box().vm_exec(
                entrypoint_command(entrypoint), timeout_s=ENTRYPOINT_START_TIMEOUT_S,
                cwd=str(config.get("workdir") or "") or None, user=_entrypoint_user(config))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - logged; the task's own checks show it
            logger.warning("agentenv %s: image ENTRYPOINT %s not started: %r", self.session_id, entrypoint, exc)
            return
        if out.return_code != 0:
            logger.warning("agentenv %s: image ENTRYPOINT %s not started (exit %s): %s", self.session_id,
                           entrypoint, out.return_code, (out.stderr or out.stdout).strip()[-500:])
            return
        self._entrypoint_pid = (out.stdout or "").strip() or None
        logger.info("agentenv %s: image ENTRYPOINT %s started (pid %s, log %s)", self.session_id,
                    entrypoint, self._entrypoint_pid, ENTRYPOINT_LOG)

    async def _install_baseline_network(self) -> None:
        """Put the task's baseline egress on the sandbox. Harbor only calls
        ``set_network_policy`` when a later phase differs, so an allowlist or
        no-network baseline would otherwise stay at the gateway default (open).

        A public baseline is the gateway default and sends nothing: a public
        single-image task makes exactly the calls it made before compose.
        """
        if self._network_policy.network_mode == NetworkMode.PUBLIC:
            return
        await self._apply_network_policy(self._network_policy)

    # -- compose -------------------------------------------------------------

    def _startup_timeout_s(self, started: float | None = None) -> float:
        """How long the compose start (create, registration, ``up --wait``) may take.

        Harbor bounds the whole ``start()`` by the task's ``build_timeout_sec`` (times its
        multiplier) and reports a timeout there as ``EnvironmentStartTimeoutError``, an
        infrastructure failure. The inner budget is counted from ``started`` (when
        ``start()`` began: planning, which may build images, included) and ends
        :func:`compose_start_margin_s` before that outer bound, so a service stuck in
        ``health: starting`` is reported by Compose's own wait as the task's definition
        error, with its diagnostics and the ``down``, instead of being cut by Harbor."""
        build = float(self.task_env_config.build_timeout_sec)
        spent = 0.0 if started is None else max(0.0, time.monotonic() - started)
        return max(COMPOSE_MIN_STARTUP_S, build - spent - compose_start_margin_s(build))

    def _plan(self) -> Any:
        """Render the task's project (once); a missing plan is a definition error."""
        if self._raw_plan is not None:
            return self._raw_plan
        # The trial flag is an input of this environment (the same mapping Harbor
        # copies onto the separate verifier).  It is not read back from the agent.
        # A task env of ``FLAG=${FLAG:-}`` resolves to empty and must not replace it.
        startup = self._startup_env()
        flag = self._compose_interpolation_env.get("FLAG") or startup.get("FLAG") or None
        planner_env = {key: value for key, value in startup.items() if key != "FLAG"}
        # Main runs this environment's own ``docker_image`` (Harbor's prebuilt
        # overlay); plan_compose maps it, like every service image, to its
        # AgentENV reference through ``aenv_images``.
        plan = plan_compose(self.environment_dir, flag=flag, env=planner_env,
                            main_image=self.task_env_config.docker_image or None,
                            image_map=self._aenv_images)
        if plan is None:
            raise ComposeDefinitionError(
                "the agentenv provider runs compose only, and there is no environment/docker-compose.yaml; "
                "a pure extra_docker_compose overlay without a base project is not supported yet")
        if len(plan.services) > MAX_DRIVES:
            raise ComposeDefinitionError(f"{len(plan.services)} compose services exceed the {MAX_DRIVES} "
                                         "image drives a microVM can attach")
        # FLAG stays out of main.  The target service receives it from the planner;
        # the verifier process receives it from Harbor's verifier env.  Publishing
        # it here would hand the agent the trial flag.
        plan = _with_service_targets(_with_main_env(plan, planner_env))
        self._raw_plan = plan
        return plan

    async def _start_compose(self, force_build: bool) -> None:
        started = time.monotonic()  # the compose budget counts from here (_startup_timeout_s)
        # Planning may build service images (minutes): keep it off the event loop.
        plan = await asyncio.to_thread(self._plan)
        cpus, memory_mb = agentenv_sizing.compose_sizes(
            declared_cpus=self._effective_cpus, declared_memory_mb=self._effective_memory_mb,
            service_count=len(plan.services))
        disk_size_mb = agentenv_sizing.compose_disk_size_mb(declared_storage_mb=self._effective_storage_mb)
        spec = SandboxSpec(
            template=compose_guest_image(), workdir=self.task_env_config.workdir,
            cpus=cpus, memory_mb=memory_mb, disk_size_mb=disk_size_mb, env=self._startup_env(),
            drives=tuple({"driveID": service.drive_id, "readOnly": False,
                          "mountPath": service.mount_path, "source": {"image": service.image}}
                         for service in plan.services))
        if self._client is None:  # a compose env built the client lazily; build it now
            self._client = process_client()
            self._quota = self._quota if self._quota is not None else process_quota()
        self._sandbox = AgentenvSandbox(
            self._client, self._quota, name=self.session_id, template=spec.template,
            **self._sandbox_kwargs)

        async def run() -> None:
            from .agentenv_guest import ComposeGuest

            await self._box().start_compose(plan, spec, compose_guest_image(),
                                            startup_timeout_s=self._startup_timeout_s(started))
            guest = ComposeGuest(self, self._box(), project_name=plan.project_name)
            self._compose_plan = plan
            self._compose_guest = guest

        try:
            await self._with_guest_image(run)
            if workdir := self.task_env_config.workdir:
                # The guest host has the workdir; main needs its own (sbx does the same).
                result = await self.exec(f"mkdir -p -- {shlex.quote(workdir)}", cwd="/", user=0)
                if result.return_code != 0:
                    raise ComposeInfraError(f"cannot create the task workdir in main: {result.stderr}")
            # Services start inside the microVM, so the reachability check runs after.
            await self.ensure_dirs(self._mount_targets(writable_only=True))
            await self._upload_environment_dir_after_start()
            await self._install_baseline_network()
            await self._network_check()
        except BaseException as exc:
            self._failed_io = not isinstance(exc, asyncio.CancelledError)
            await self.stop(delete=True)
            raise

    async def _with_guest_image(self, attempt: Callable[..., Awaitable[Any]]) -> Any:
        """Run ``attempt`` with the guest image; build it once and retry if it is missing.

        A guest-image miss is the one failure retried: the reference is the fingerprint of what was built.  The build
        is shared by the process (:func:`ensure_compose_guest_image`).
        """
        image = compose_guest_image()
        try:
            return await attempt()
        except Exception as exc:
            if not is_missing_image(exc, image):
                raise
        await ensure_compose_guest_image(image)
        return await attempt()

    def _compose_service_transport(self, service: str | None) -> Any:
        if self._compose_guest is None:
            raise self._compose_unsupported(service)
        return self._compose_guest

    def _reach_endpoints(self) -> dict[str, str]:
        """``{name: url}`` the microVM must reach, from the trial + process env.

        Explicit ``reach_endpoints`` (constructor) win; otherwise every
        :data:`REACH_URL_ENV_VARS` name that is **set and non-empty** -- in the
        task's ``[environment].env`` (:meth:`_startup_env`) or the sampler
        process env -- is collected.  A value that is set but malformed (e.g. a
        ``__TODO__`` placeholder) is kept on purpose: :func:`agentenv_network.
        self_check` validates the URL and fails loud rather than silently
        skipping a path the microVM needs.  An unset name is simply omitted (a
        self-contained task with a local verifier has nothing to reach).
        """
        if self._reach_override is not None:
            return dict(self._reach_override)
        from .verifier_workspace import in_separate_verifier

        # A separate verifier never calls the policy model: its microVM (often no-network,
        # e.g. a ``[verifier.environment]`` with ``network_mode = "no-network"``) need not
        # reach the records proxy, and probing it failed every such trial as infrastructure.
        verifier = in_separate_verifier()
        startup = self._startup_env()
        out: dict[str, str] = {}
        for env_name, logical in REACH_URL_ENV_VARS:
            if verifier and logical == RECORDS_REACH_NAME:
                continue
            value = startup.get(env_name) or os.environ.get(env_name)
            if value:
                out[logical] = value
        return out

    async def _network_check(self) -> None:
        """Fail loud if the microVM cannot reach its judge / records endpoints.

        A microVM is not a container on a docker bridge, so it reaches the judge
        task-server and the rollout records-proxy only by egress to a routable
        address.  A misconfigured or unreachable endpoint makes every rollout
        score a silent zero while burning GPU time (the sbx-3 failure); this hook
        probes each endpoint with ``curl`` from *inside* the microVM via
        :mod:`.agentenv_network` and raises :class:`NetworkError` before any
        trial runs if a required one is unreachable.

        The probe uses ``curl``, else python, else a bash TCP connect, so task
        images without curl (several TB2 images) are probed too.
        """
        if not breaker_settings.enabled("harness.reach_check"):
            logger.warning("agentenv reachability self-check skipped (harness.reach_check off, %s): a "
                           "misconfigured judge/records endpoint will silently zero-score",
                           breaker_settings.source("harness.reach_check.enabled"))
            return
        try:
            from . import agentenv_network
        except ImportError:
            return
        mapping = self._reach_endpoints()
        if not mapping:
            logger.info("agentenv reachability self-check: no judge/records endpoint configured "
                        "(%s); nothing to probe", ", ".join(n for n, _ in REACH_URL_ENV_VARS))
            return

        timeout_s = float(breaker_settings.setting("harness.reach_check.timeout_s"))
        kwargs: dict[str, Any] = {"timeout_s": timeout_s,
                                  "tries": int(breaker_settings.setting("harness.reach_check.attempts_n")),
                                  "sleep_s": float(breaker_settings.setting("harness.reach_check.interval_s"))}

        box = self._box()

        async def probe(command: str) -> Any:
            # Raw guest exec (the SDK already wraps it in /bin/bash -c); allow the
            # curl its own --max-time plus margin for process start/stop overhead.
            return await box.vm_exec(command, timeout_s=timeout_s + 10.0)

        endpoints = agentenv_network.endpoints_from_mapping(mapping)
        await agentenv_network.self_check(probe, endpoints, **kwargs)
        logger.info("agentenv reachability self-check passed: %s", ", ".join(sorted(mapping)))

    async def stop(self, delete: bool) -> None:
        if self._sandbox is None:
            return
        if self._compose_guest is not None:
            await self._stop_compose()
            return
        if self._pool is not None and not self._reattached:
            await self._pool.release(self._sandbox, reusable=not self._failed_io)
        else:
            await self._sandbox.close()

    def capture_handle(self, *, trajectory_id: str = "") -> Any:
        """Export a serializable :class:`~yeto.sandbox.handle.SandboxHandle` for this microVM."""
        if self._sandbox is None:
            return None
        handle = self._sandbox.capture_handle(trajectory_id=trajectory_id or self.session_id)
        if handle is not None and self._compose_guest is not None and not handle.compose_project:
            from yeto.sandbox.handle import SandboxHandle

            project = getattr(self._compose_guest, "_project", None)
            extra = {**dict(handle.extra), "mode": "compose"}
            return SandboxHandle(
                provider=handle.provider,
                sandbox_id=handle.sandbox_id,
                run_label=handle.run_label,
                shard=handle.shard,
                incarnation=handle.incarnation,
                trajectory_id=handle.trajectory_id,
                endpoint=handle.endpoint,
                compose_project=project,
                workdir=handle.workdir,
                extra=extra,
                created_at=handle.created_at,
            )
        return handle

    @classmethod
    async def probe(cls, handle: Any, *, timeout_s: float = 15.0, client: Any = None) -> Any:
        """Probe an AgentENV sandbox handle for liveness and run/shard ownership."""
        return await AgentenvSandbox.probe_handle(handle, timeout_s=timeout_s, client=client)

    @classmethod
    async def reattach(cls, handle: Any, *, client: Any = None, quota: AgentenvQuota | None = None,
                       verify: bool = True, timeout_s: float = 15.0, **kwargs: Any) -> AgentenvEnvironment:
        """Reattach to a live AgentENV microVM (single-image or compose) without recreating it."""
        box = await AgentenvSandbox.reattach_handle(
            handle, client=client, quota=quota, verify=verify, timeout_s=timeout_s)
        kwargs.setdefault("pool", False)
        kwargs["pool"] = False  # reattached microVMs are never returned to a reuse pool
        kwargs["client"] = box._client
        kwargs["quota"] = box._quota
        env = cls(**kwargs)
        env._sandbox = box
        env._reattached = True
        if handle.compose_project or handle.extra.get("mode") == "compose":
            from .agentenv_guest import ComposeGuest

            project = handle.compose_project or str(handle.extra.get("compose_project") or env.session_id)
            env._compose_guest = ComposeGuest(env, box, project_name=project)
        return env

    @classmethod
    async def teardown_handle(cls, handle: Any, *, client: Any = None) -> None:
        """Idempotently delete an AgentENV microVM by handle."""
        await AgentenvSandbox.teardown_handle(handle, client=client)

    async def _apply_network_policy(self, network_policy: NetworkPolicy) -> None:
        """Map a Harbor policy onto the AgentENV egress fields (``PUT /network``).

        public / no-network toggle internet access alone; an allowlist becomes
        allowed destinations (IPv4 literals as ``/32``, names as-is) plus a
        catch-all deny -- a domain rule only takes effect over a deny-all base
        (``docs/src/concepts/sandboxes/networking.md``).  Only the meaning is
        passed; the client owns the wire field names.  Harbor's
        ``set_network_policy`` calls this per agent / verifier phase; the
        baseline is installed at start (:meth:`_install_baseline_network`).
        """
        if self._client is None or self._pool is not None:
            # Pooled: only an all-public task is pooled, so a restricted policy
            # here was never planned.  Refuse rather than leave egress open.
            raise RuntimeError(
                f"agentenv {self.session_id}: cannot apply network_mode="
                f"{network_policy.network_mode.value!r} to a pooled microVM (no phase planned it)")
        allow_out, deny_out = egress_rules(network_policy)
        await asyncio.to_thread(
            self._client.set_network, self._box().sandbox_id,
            allow_internet_access=network_policy.network_mode != NetworkMode.NO_NETWORK,
            allow_out=allow_out, deny_out=deny_out)

    async def _io(self, work: Awaitable[T]) -> T:
        # A failed exec/transfer may leave the microVM in an unknown state: never
        # reuse it.  A cancelled one (the trial was aborted) goes back through
        # the recycle check.
        try:
            return await work
        except asyncio.CancelledError:
            raise
        except BaseException:
            self._failed_io = True
            raise

    # In compose mode every environment call lands in ``main`` through the
    # per-service transport (the guest host is only the DinD host); a single-image
    # microVM is the environment and its exec goes straight to the guest.

    async def exec(self, command: str, cwd: str | None = None, env: dict[str, str] | None = None,
                   timeout_sec: int | None = None, user: str | int | None = None) -> ExecResult:
        if self._compose_guest is not None:
            return await self._io(self._compose_guest.exec(
                command, cwd=cwd, env=env, timeout_sec=timeout_sec, user=user))
        out = await self._io(self._box().exec(command, cwd=cwd, env=self._merge_env(env),
                                              timeout_s=timeout_sec, user=self._resolve_user(user)))
        return ExecResult(stdout=out.stdout, stderr=out.stderr, return_code=out.return_code)

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        if self._compose_guest is not None:
            return await self._io(self._compose_guest.upload_file(source_path, target_path))
        await self._io(self._box().upload_bytes(Path(source_path).read_bytes(), target_path))

    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        if self._compose_guest is not None:
            return await self._io(self._compose_guest.upload_dir(source_dir, target_dir))
        await self._io(self._box().upload_dir(Path(source_dir), target_dir))

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        if self._compose_guest is not None:
            return await self._io(self._compose_guest.download_file(source_path, target_path))
        target = Path(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(await self._io(self._box().download_bytes(source_path)))

    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        if self._compose_guest is not None:
            return await self._io(self._compose_guest.download_dir(source_dir, target_dir))
        await self._io(self._box().download_dir(source_dir, Path(target_dir)))
