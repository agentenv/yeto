"""The session host of an agentic engine sampler: the ``session_host`` spec section.

A session host is the long-lived process that owns the agentic sessions (the
records gateway, the Harbor trials, the sandbox labels, leases and buffer writes)
while the engines it generates on (vLLM, each behind an engine agent) may be
replaced underneath it. It runs on a long-lived, non-preemptible machine and
supports three sandbox providers:

* ``remote-docker``: runs on the sandbox host itself, starts trial containers on
  its own local Docker socket (``docker_host``), and serves the records proxy on
  the host's docker bridge address (no reverse tunnel from a GPU node);
* ``agentenv`` / ``boat``: runs on a dedicated non-preemptible CPU host
  (``host: "local"`` or an entry of ``agentic.envs.hosts``) driving remote
  AgentENV or Boat microVMs without requiring a local Docker socket. When the
  records proxy is exposed on a non-loopback ``proxy_public_base`` or
  ``proxy_listen``, a path secret (``proxy_secret`` or
  ``YETO_RECORDS_PROXY_SECRET_FILE``) is required.

This module holds the section's shape, every refusal that can be decided
before the host runs, and the engine section of each engine the host drives
(:func:`agent_engine_spec`). The host runtime is the engine sampler itself in its
host mode (:mod:`.engine_sampler_entry`, :mod:`.host_loader`); the engines of a
host whose engines an engine pool registers (``engines.pool``) come and go through
the engine registry (:mod:`.engine_registry`). A spec without ``session_host`` is
untouched by every function here.

Spec section (top level of the sampler spec)::

    "session_host": {
      "host": "<agentic.envs.hosts[].name>" | "setup",   # required
      "docker_host": "unix:///var/run/docker.sock",       # the host's own docker daemon
      "proxy_listen": "<docker bridge address>:18080",    # required: the records proxy
      "tokenizer": "<tokenizer directory on the host>",   # required
      "engines": {                                         # required
        "static": [{"id": "e0", "vllm": "http://127.0.0.1:31000",
                    "agent": "http://127.0.0.1:32000"}],
        # or, engines registered by an engine pool, one port pair per engine shard:
        # "pool": {"vllm_ports": "31000-31015", "agent_ports": "32000-32015"},
        "agent_secret": {"path": "<file>"} | {"env": "<VAR>"},  # required
        "wait_limit_s": 900, "health_failures": 3, "prefetch_quorum_s": 600,
        "group_affinity": true, "group_overflow_slack": 8
      }
    }

``host`` names the sandbox host entry the session host runs on: an entry of
``agentic.envs.hosts`` by name, or ``"setup"`` for the host of
``agentic.setup.sandbox.docker_host`` (its ``agentic.envs.hosts`` entry when the
spec has that section; ``docker_host: "envs"`` takes the sampler's assigned
entry). ``engines.static`` and ``engines.pool`` exclude each other. The ``engine``
section keeps its meaning of how vLLM runs, now on the engine nodes.

Refused (:func:`check_session_host_static`, run by the sampler's start check and
by ``pool --dry-run``):

* a host entry that does not resolve, or one marked ``preemptible: true``;
* a pool that would start the host on its own nodes (every pool provider; the
  message names a spot pool as such);
* ``agentic.setup.tunnel`` (on ``remote-docker``: the sandboxes reach the proxy
  on the host itself);
* an engine adapter other than ``vllm-server``, or ``engine.server.in_place_reload``
  not true;
* a sandbox provider outside ``remote-docker``, ``agentenv`` and ``boat``;
* an externally exposed ``proxy_public_base`` without a path secret on
  ``agentenv`` or ``boat``;
* an invalid ``agentic.turn_rolling`` section (or one set without
  ``agentic.weight_switch: "turn"``).

``agentic.setup`` stays on the launcher (:func:`yeto.launch.agentic_setup.strip`):
on a spec without it, the checks that read it (the tunnel, ``host: "setup"``) are
the launcher's. A spot reclaim marker in the host's environment, and the host-local
paths (docker socket, tokenizer, agent secret), are checked at start
(:func:`check_session_host_runtime`).
"""

from __future__ import annotations

import copy
import ipaddress
import math
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

SESSION_HOST_KEY = "session_host"
SETUP_HOST = "setup"  # host: the host of agentic.setup.sandbox.docker_host
LOCAL_HOST = "local"  # host: a dedicated non-preemptible CPU host (agentenv / boat)
ENVS_DOCKER_HOST = "envs"  # yeto.launch.agentic_setup.ENVS_DOCKER_HOST
REMOTE_DOCKER = "remote-docker"  # yeto.launch.agentic_setup.REMOTE_DOCKER
AGENTENV = "agentenv"
BOAT = "boat"
SUPPORTED_PROVIDERS = frozenset({REMOTE_DOCKER, AGENTENV, BOAT})
ENGINE_ADAPTER = "vllm-server"
DEFAULT_DOCKER_HOST = "unix:///var/run/docker.sock"
DEFAULT_WAIT_LIMIT_S = 900.0  # one engine node replacement (9-12 min measured) and margin
DEFAULT_HEALTH_FAILURES = 3
DEFAULT_PREFETCH_QUORUM_S = 600.0
DEFAULT_GROUP_AFFINITY = True
DEFAULT_GROUP_OVERFLOW_SLACK = 8
DEFAULT_REATTACH_TIMEOUT_S = 30.0
DEFAULT_MAX_RECOVERY_AGE_S = 900.0
DEFAULT_CHECKPOINT_INTERVAL_S = 60.0
DEFAULT_WAN_LATE_JOINER_GRACE_S = 15.0
RECLAIM_MARKER_ENV = "YETO_SPOT_RECLAIM_MARKER"  # yeto.rl.engine.sampler_resume.RECLAIM_MARKER_ENV
PROXY_PUBLIC_BASE_ENV = "YETO_RECORDS_PROXY_PUBLIC_BASE"
PROXY_SECRET_FILE_ENV = "YETO_RECORDS_PROXY_SECRET_FILE"
AGENT_ADAPTER = "vllm-agent"  # the adapter of each engine the host drives (an engine node's agent)

SECTION_KEYS = frozenset({"host", "docker_host", "proxy_listen", "proxy_public_base", "proxy_secret",
                          "tokenizer", "engines", "durable"})
ENGINES_KEYS = frozenset({"static", "pool", "agent_secret", "wait_limit_s", "health_failures",
                          "prefetch_quorum_s", "group_affinity", "group_overflow_inflight",
                          "group_overflow_slack", "group_overflow_tokens", "direct_stream", "fast_lane"})
DURABLE_KEYS = frozenset({"enabled", "wal_dir", "reattach_timeout_s", "max_recovery_age_s", "checkpoint_interval_s"})
STATIC_KEYS = frozenset({"id", "vllm", "agent", "pool_zone", "fanout_endpoint"})
POOL_KEYS = frozenset({"vllm_ports", "agent_ports"})
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,62}")
_RANGE = re.compile(r"(\d+)-(\d+)")


class SessionHostError(ValueError):
    """The ``session_host`` section is malformed, or the host it names may not run sessions."""


@dataclass(frozen=True)
class EngineEntry:
    """One engine of ``engines.static``: its vLLM endpoint (data plane) and its
    engine agent (control plane), both as the host reaches them."""

    id: str
    vllm: str
    agent: str
    pool_zone: str | None = None
    fanout_endpoint: str | None = None


@dataclass(frozen=True)
class EnginePorts:
    """``engines.pool``: the host-side port ranges engine shards forward to, one
    vLLM port and one agent port per shard (the n-th of each range)."""

    vllm_ports: tuple[int, int]
    agent_ports: tuple[int, int]

    @property
    def size(self) -> int:
        return self.vllm_ports[1] - self.vllm_ports[0] + 1


@dataclass(frozen=True)
class DurableConfig:
    """Optional ``session_host.durable`` section: local NVMe WAL persistence and crash recovery."""

    enabled: bool
    wal_dir: str
    reattach_timeout_s: float = DEFAULT_REATTACH_TIMEOUT_S
    max_recovery_age_s: float = DEFAULT_MAX_RECOVERY_AGE_S
    checkpoint_interval_s: float = DEFAULT_CHECKPOINT_INTERVAL_S


@dataclass(frozen=True)
class SessionHostSpec:
    host: str
    docker_host: str | None
    proxy_host: str
    proxy_port: int
    tokenizer: str
    static: tuple[EngineEntry, ...]
    pool: EnginePorts | None
    agent_secret: tuple[str, str]  # ("path" | "env", value)
    wait_limit_s: float
    health_failures: int
    prefetch_quorum_s: float
    group_affinity: bool = DEFAULT_GROUP_AFFINITY
    group_overflow_inflight: int | None = None
    group_overflow_slack: int = DEFAULT_GROUP_OVERFLOW_SLACK
    group_overflow_tokens: int | None = None
    durable: DurableConfig | None = None
    direct_stream: Any = None  # engine_agent_entry.DirectStreamSettings | None
    provider: str = REMOTE_DOCKER
    proxy_public_base: str | None = None
    proxy_secret: tuple[str, str] | None = None
    fast_lane: Any = None

    @property
    def proxy_listen(self) -> str:
        return f"{self.proxy_host}:{self.proxy_port}"


def spec_provider(spec: Mapping[str, Any]) -> str:
    """The sandbox provider declared by ``spec`` (default ``remote-docker``)."""
    agentic = spec.get("agentic") if isinstance(spec.get("agentic"), Mapping) else {}
    setup = agentic.get("setup") if isinstance(agentic.get("setup"), Mapping) else None
    return _provider(agentic, setup)


def declared(spec: Mapping[str, Any]) -> bool:
    """Whether ``spec`` declares a session host (the gate of every other function here)."""
    return isinstance(spec, Mapping) and spec.get(SESSION_HOST_KEY) is not None


def parse_session_host(spec: Mapping[str, Any]) -> SessionHostSpec | None:
    """The ``session_host`` section of ``spec`` (None without one). Checks the
    section's own shape only; :func:`check_session_host_static` checks it against
    the rest of the spec."""
    if not declared(spec):
        return None
    doc = spec[SESSION_HOST_KEY]
    if not isinstance(doc, Mapping) or not doc:
        raise SessionHostError("session_host must be an object (host, tokenizer, engines); drop the key to run "
                               "without a session host")
    _unknown(doc, SECTION_KEYS, "session_host")
    provider = spec_provider(spec)
    host = doc.get("host")
    if not isinstance(host, str) or not host.strip():
        raise SessionHostError('session_host.host is required: the name of an agentic.envs.hosts entry, "setup" '
                               'for the host of agentic.setup.sandbox.docker_host, or "local" for agentenv/boat')
    raw_docker_host = doc.get("docker_host")
    if raw_docker_host is not None:
        if not isinstance(raw_docker_host, str) or not raw_docker_host.startswith("unix:///"):
            raise SessionHostError(f"session_host.docker_host must be the host's own docker socket, unix:///<path> "
                                   f"(default {DEFAULT_DOCKER_HOST}), got {raw_docker_host!r}: the session host runs "
                                   "on the sandbox host and starts the trial containers locally")
        docker_host: str | None = raw_docker_host.rstrip("/")
    elif provider == REMOTE_DOCKER:
        docker_host = DEFAULT_DOCKER_HOST
    else:
        docker_host = None
    proxy_host, proxy_port = _listen(doc.get("proxy_listen"))
    raw_public_base = doc.get("proxy_public_base")
    proxy_public_base = _public_base_url(raw_public_base) if raw_public_base is not None else None
    raw_proxy_secret = doc.get("proxy_secret")
    proxy_secret = _secret_ref(raw_proxy_secret, "session_host.proxy_secret") if raw_proxy_secret is not None else None
    tokenizer = doc.get("tokenizer")
    if not isinstance(tokenizer, str) or not tokenizer.startswith("/"):
        raise SessionHostError(f"session_host.tokenizer must be an absolute directory on the host, got {tokenizer!r}: "
                               "the host renders and counts tokens without the model weights")
    engines = doc.get("engines")
    if not isinstance(engines, Mapping):
        raise SessionHostError('session_host.engines is required: {"static": [...]} or {"pool": {...}}, with '
                               "agent_secret")
    _unknown(engines, ENGINES_KEYS, "session_host.engines")
    has_static, has_pool = engines.get("static") is not None, engines.get("pool") is not None
    if has_static == has_pool:
        raise SessionHostError("session_host.engines needs exactly one of static (a fixed engine list) and pool "
                               "(port ranges the engine pool registers its engines on), got "
                               + ("both" if has_static else "neither"))
    static = _static(engines["static"]) if has_static else ()
    pool = _pool(engines["pool"], proxy_port) if has_pool else None
    if static and proxy_port in {urlsplit(u).port for e in static for u in (e.vllm, e.agent)
                                 if _loopback(urlsplit(u).hostname)}:
        raise SessionHostError(f"session_host.proxy_listen port {proxy_port} is also an engine port of "
                               "engines.static; give the records proxy its own port")
    direct_stream = _direct_stream(engines.get("direct_stream"), "session_host.engines.direct_stream")
    fast_lane = None
    if engines.get("fast_lane") is not None:
        from .group_progress import parse_fast_lane_config  # noqa: PLC0415

        try:
            parsed_fl = parse_fast_lane_config(engines.get("fast_lane"), where="session_host.engines.fast_lane")
        except ValueError as error:
            raise SessionHostError(str(error)) from None
        fast_lane = parsed_fl if parsed_fl.enabled else None
    return SessionHostSpec(
        host=host.strip(), docker_host=docker_host, proxy_host=proxy_host, proxy_port=proxy_port,
        tokenizer=tokenizer.rstrip("/") or "/", static=static, pool=pool,
        agent_secret=_secret(engines.get("agent_secret")),
        wait_limit_s=_positive(engines, "wait_limit_s", DEFAULT_WAIT_LIMIT_S),
        health_failures=int(_positive(engines, "health_failures", DEFAULT_HEALTH_FAILURES, integer=True)),
        prefetch_quorum_s=_positive(engines, "prefetch_quorum_s", DEFAULT_PREFETCH_QUORUM_S),
        group_affinity=_boolean(engines, "group_affinity", DEFAULT_GROUP_AFFINITY),
        group_overflow_inflight=_optional_positive_int(engines, "group_overflow_inflight"),
        group_overflow_slack=int(_positive(engines, "group_overflow_slack", DEFAULT_GROUP_OVERFLOW_SLACK,
                                           integer=True)),
        group_overflow_tokens=_optional_positive_int(engines, "group_overflow_tokens"),
        durable=_durable(doc.get("durable")),
        direct_stream=direct_stream,
        provider=provider, proxy_public_base=proxy_public_base, proxy_secret=proxy_secret,
        fast_lane=fast_lane)


def check_session_host_static(spec: Mapping[str, Any], *, pool_config: Mapping[str, Any] | None = None,
                              ) -> SessionHostSpec | None:
    """Every refusal of a session host that the spec (and, from ``pool --dry-run``,
    the pool config ``pool_config`` that would start it) decides; None without
    ``session_host``. Raises :class:`SessionHostError` with the reason and the fix.
    A pool of role ``engine`` (:mod:`yeto.launch.nc.engine_role`) starts only the
    engines, never the host: it is refused only when the spec lists its engines
    (``engines.static``) instead of taking them from a pool (``engines.pool``)."""
    parsed = parse_session_host(spec)
    if parsed is None:
        return None
    agent_section = spec.get("engine_agent")
    if isinstance(agent_section, Mapping) and agent_section.get("direct_stream") is not None:
        _direct_stream(agent_section.get("direct_stream"), "engine_agent.direct_stream")
    agentic = spec.get("agentic")
    if not isinstance(agentic, Mapping) or not agentic:
        raise SessionHostError("session_host hosts agentic sessions: the spec has no agentic section "
                               "(drop session_host, or make the spec agentic)")
    if agentic.get("turn_rolling") is not None:
        from yeto.rl.agentic import HarnessConfigError  # noqa: PLC0415

        from .agentic_round import turn_rolling_settings  # noqa: PLC0415

        try:
            turn_rolling_settings(spec)
        except HarnessConfigError as error:
            raise SessionHostError(str(error)) from None
    if agentic.get("fast_lane") is not None or parsed.fast_lane is not None:
        from yeto.rl.agentic import HarnessConfigError  # noqa: PLC0415

        from .agentic_round import fast_lane_settings  # noqa: PLC0415

        try:
            fast_lane_settings(spec)
        except HarnessConfigError as error:
            raise SessionHostError(str(error)) from None
    setup = agentic.get("setup") if isinstance(agentic.get("setup"), Mapping) else None
    provider = _provider(agentic, setup)
    if provider not in SUPPORTED_PROVIDERS:
        raise SessionHostError(
            f"session_host supports sandbox providers {sorted(SUPPORTED_PROVIDERS)}; this spec's sandbox provider "
            f"is {provider!r}. Use provider remote-docker, agentenv or boat "
            "(agentic.setup.provider / agentic.task_defaults.provider), or drop session_host")
    if provider == REMOTE_DOCKER and setup is not None and setup.get("tunnel"):
        raise SessionHostError("session_host and agentic.setup.tunnel exclude each other: on a session host the "
                               "sandboxes reach the records proxy on the host itself (session_host.proxy_listen, the "
                               "docker bridge address); drop agentic.setup.tunnel")
    engine = spec.get("engine") if isinstance(spec.get("engine"), Mapping) else {}
    adapter = engine.get("adapter")
    if adapter != ENGINE_ADAPTER:
        raise SessionHostError(f"session_host needs engine.adapter {ENGINE_ADAPTER!r} (the host drives the engines "
                               f"over vLLM's HTTP server and reloads them in place), got {adapter!r}")
    server = engine.get("server") if isinstance(engine.get("server"), Mapping) else {}
    if server.get("in_place_reload") is not True:
        raise SessionHostError("session_host needs engine.server.in_place_reload true: the host switches an engine's "
                               "weights between turns of live sessions, which a restart of vLLM would end; set it "
                               f"(got {server.get('in_place_reload')!r})")
    entry = resolve_host(spec, parsed)
    if entry is not None and getattr(entry, "preemptible", False):
        raise SessionHostError(f"session_host.host {parsed.host!r} resolves to sandbox host {entry.name!r}, marked "
                               "preemptible: true in agentic.envs.hosts. A session host owns every live session and "
                               "its sandboxes, and a reclaim ends them all; put it on a host that is not preemptible "
                               "(an on-demand or own machine), or drop session_host")
    if provider in (AGENTENV, BOAT) and parsed.proxy_public_base is not None:
        if not _loopback(urlsplit(parsed.proxy_public_base).hostname) and parsed.proxy_secret is None:
            raise SessionHostError(
                f"session_host ({provider}): external proxy_public_base {parsed.proxy_public_base!r} requires a "
                'path_secret; configure session_host.proxy_secret ({"path": "<file>"} or {"env": "<VAR>"}) '
                "to authenticate remote sandbox traffic")
    if pool_config is not None and pool_config.get("role") == ENGINE_POOL_ROLE:
        if parsed.pool is None:
            raise SessionHostError("session_host.engines.static lists engines no pool supplies: an engine pool "
                                   "(role engine) registers its engines on session_host.engines.pool port ranges; "
                                   "use engines.pool, or run the static engines without this pool")
        return parsed
    if pool_config is not None:
        kind, spot = pool_preemption(pool_config)
        raise SessionHostError(
            f"session_host: this pool (provider {kind}{', spot' if spot else ''}) would start the sampler spec, and "
            "with it the session host, on its own nodes, which the pool replaces at lease end"
            + (" and the cloud reclaims" if spot else "")
            + ". Run the session host on its sandbox host instead; a pool supplies only the engines (a pool config "
              "with \"role\": \"engine\"), or drop session_host from the pool's spec")
    return parsed


ENGINE_POOL_ROLE = "engine"  # yeto.launch.nc.engine_role.ENGINE_ROLE


def resolve_host(spec: Mapping[str, Any], parsed: SessionHostSpec) -> Any:
    """The sandbox host entry (:class:`yeto.sandbox.envs.HostConfig`) of
    ``session_host.host``. ``"setup"`` on a spec without ``agentic.setup`` (the
    sampler's own copy, :func:`yeto.launch.agentic_setup.strip`) returns None: the
    launcher resolved it. Raises :class:`SessionHostError` when the entry does not resolve."""
    from yeto.sandbox.envs import EnvsError, HostConfig, assign_host, parse_envs  # noqa: PLC0415

    agentic = spec.get("agentic") if isinstance(spec.get("agentic"), Mapping) else {}
    section = agentic.get("envs")
    cfg = None
    if section:
        try:
            cfg = parse_envs(section, run=str(section.get("run") or spec.get("run_prefix") or "run"))
        except EnvsError as error:
            raise SessionHostError(f"session_host.host: agentic.envs does not parse ({error})") from None
    setup = agentic.get("setup") if isinstance(agentic.get("setup"), Mapping) else None
    sandbox = (setup or {}).get("sandbox") if isinstance((setup or {}).get("sandbox"), Mapping) else {}
    setup_docker = str(sandbox.get("docker_host") or "").strip()

    setup_entry = None  # the entry of agentic.setup.sandbox.docker_host, when it has one
    if setup_docker == ENVS_DOCKER_HOST:
        if cfg is None or not cfg.hosts:
            raise SessionHostError('session_host.host: agentic.setup.sandbox.docker_host "envs" needs '
                                   "agentic.envs.hosts")
        try:
            setup_entry = assign_host(cfg, spec.get("sampler_id"))
        except EnvsError as error:
            raise SessionHostError(f'session_host.host: agentic.setup.sandbox.docker_host "envs": {error}') from None
    elif setup_docker and cfg is not None:
        setup_entry = _entry_of_docker(cfg, setup_docker)

    if parsed.provider in (AGENTENV, BOAT) and parsed.host == LOCAL_HOST:
        if cfg is not None and any(h.name == LOCAL_HOST for h in cfg.hosts):
            return cfg.host(LOCAL_HOST)
        return None
    if parsed.host == SETUP_HOST:
        if setup is None:
            return None
        if not setup_docker:
            if parsed.provider in (AGENTENV, BOAT):
                raise SessionHostError(
                    f'session_host.host "setup" requires agentic.setup.sandbox.docker_host; for {parsed.provider}, '
                    'set session_host.host to "local" or an agentic.envs.hosts entry')
            raise SessionHostError('session_host.host "setup" names the host of agentic.setup.sandbox.docker_host, '
                                   "which is unset; set it, or name an agentic.envs.hosts entry")
        if setup_entry is not None:
            return setup_entry
        if cfg is not None and cfg.hosts:
            known = ", ".join(h.name for h in cfg.hosts)
            raise SessionHostError(f'session_host.host "setup": agentic.setup.sandbox.docker_host {setup_docker!r} '
                                   f"is no entry of agentic.envs.hosts ({known}); add an entry for it (with its "
                                   "preemptible flag) or name one")
        # no agentic.envs: the setup's host is the only one, with the entry defaults (not preemptible)
        return HostConfig(name=SETUP_HOST, docker_host=setup_docker)
    if cfg is None or not cfg.hosts:
        raise SessionHostError(f"session_host.host {parsed.host!r} names an agentic.envs.hosts entry, but the spec "
                               'has no agentic.envs.hosts; add the host there, or use "setup" for the host of '
                               "agentic.setup.sandbox.docker_host"
                               + (' (or "local" for agentenv/boat)' if parsed.provider in (AGENTENV, BOAT) else ""))
    try:
        entry = cfg.host(parsed.host)
    except EnvsError:
        known = ", ".join(h.name for h in cfg.hosts)
        raise SessionHostError(f"session_host.host {parsed.host!r} is no entry of agentic.envs.hosts ({known})"
                               ) from None
    if parsed.provider == REMOTE_DOCKER and setup_docker and (setup_entry is None or setup_entry.name != entry.name) \
            and not _same_host(entry.docker_host, setup_entry.docker_host if setup_entry else setup_docker):
        raise SessionHostError(f"session_host.host {entry.name!r} is not the sandbox host of "
                               f"agentic.setup.sandbox.docker_host ({setup_docker!r}): the session host starts "
                               "the trial containers on its own docker daemon; make the two the same host")
    return entry


def pool_preemption(cfg: Mapping[str, Any]) -> tuple[str, bool]:
    """``(provider kind, spot)`` of a pool config, for the refusal's text: Daytona
    (``spot``, default true), a sky pool with a ``use_spot`` offer or ``spot_only``
    candidates, and Modal (GPU calls are preempted) count as spot."""
    section = cfg.get("provider") if isinstance(cfg.get("provider"), Mapping) else {"kind": "nc"}
    if section.get("factory"):
        return str(section["factory"]), False
    kind = str(section.get("kind") or "nc")
    if kind == "daytona":
        return kind, bool(section.get("spot", True))
    if kind == "modal":
        return kind, True
    if kind == "sky":
        candidates = section.get("candidates")
        if isinstance(candidates, Mapping) and candidates.get("spot_only"):
            return kind, True
        try:
            from yeto.launch.rollout.offers import offers_from_config  # noqa: PLC0415

            return kind, any(o.resources.get("use_spot") for o in offers_from_config(dict(section)))
        except Exception:  # noqa: BLE001 - the pool's own checks name a bad offer list
            return kind, False
    return kind, False


def check_session_host_runtime(spec: Mapping[str, Any], environ: Mapping[str, str], *,
                               exists: Callable[[str], bool] = os.path.exists) -> SessionHostSpec | None:
    """The refusals a session host can only decide where it runs: a spot reclaim
    marker in its environment (a pool or spot route started it: they arm
    ``YETO_SPOT_RECLAIM_MARKER``; a marker file that exists is a reclaim signal
    already received), and the host-local paths of the section. None without
    ``session_host``."""
    parsed = parse_session_host(spec)
    if parsed is None:
        return None
    from .sampler_resume import reclaim_requested  # noqa: PLC0415

    if environ.get(RECLAIM_MARKER_ENV) or reclaim_requested(environ):
        raise SessionHostError(
            f"session_host: this process runs with a spot reclaim marker ({RECLAIM_MARKER_ENV}="
            f"{environ.get(RECLAIM_MARKER_ENV) or '<default>'}): it was started by a pool or spot route, or its "
            "machine was told it is reclaimed. A session host must run on a sandbox host that is not preemptible; "
            "start it there without the marker, or drop session_host")
    if parsed.provider == REMOTE_DOCKER or parsed.docker_host is not None:
        assert parsed.docker_host is not None
        socket = parsed.docker_host[len("unix://"):]
        if not exists(socket):
            raise SessionHostError(f"session_host.docker_host {parsed.docker_host}: no socket at {socket} on this "
                                   "machine; run the session host on its sandbox host, or point docker_host at its "
                                   "daemon's socket")
    if not exists(parsed.tokenizer):
        raise SessionHostError(f"session_host.tokenizer {parsed.tokenizer} does not exist on this machine; copy the "
                               "model's tokenizer files there")
    how, value = parsed.agent_secret
    if (how == "path" and not exists(os.path.expanduser(value))) or (how == "env" and not environ.get(value)):
        missing = f"file {value} does not exist" if how == "path" else f"variable {value} is unset"
        raise SessionHostError(f"session_host.engines.agent_secret: {missing} on this machine; the host signs its "
                               "engine agent calls with it")
    if parsed.proxy_secret is not None:
        p_how, p_val = parsed.proxy_secret
        if (p_how == "path" and not exists(os.path.expanduser(p_val))) or (p_how == "env" and not environ.get(p_val)):
            missing = f"file {p_val} does not exist" if p_how == "path" else f"variable {p_val} is unset"
            raise SessionHostError(f"session_host.proxy_secret: {missing} on this machine; the records proxy "
                                   "authenticates sandbox traffic with it")
    if parsed.provider in (AGENTENV, BOAT):
        public_base = effective_proxy_public_base(parsed, environ)
        if public_base is not None and not _loopback(urlsplit(public_base).hostname):
            env_secret_file = str(environ.get(PROXY_SECRET_FILE_ENV) or "").strip()
            if parsed.proxy_secret is None:
                if not env_secret_file:
                    raise SessionHostError(
                        f"session_host ({parsed.provider}): external public_base {public_base!r} requires a "
                        f"path_secret; configure session_host.proxy_secret or set {PROXY_SECRET_FILE_ENV}")
                if not exists(os.path.expanduser(env_secret_file)):
                    raise SessionHostError(
                        f"session_host ({parsed.provider}): {PROXY_SECRET_FILE_ENV} file {env_secret_file} does not "
                        f"exist on this machine; external public_base {public_base!r} requires a valid path_secret")
    return parsed


def effective_proxy_public_base(parsed: SessionHostSpec, environ: Mapping[str, str]) -> str | None:
    """The records proxy public base URL for a session host, considering ``YETO_RECORDS_PROXY_PUBLIC_BASE``,
    ``session_host.proxy_public_base``, and a non-loopback ``proxy_listen``."""
    env_public = str(environ.get(PROXY_PUBLIC_BASE_ENV) or "").strip() or None
    if env_public:
        return env_public
    if parsed.proxy_public_base:
        return parsed.proxy_public_base
    if not _loopback(parsed.proxy_host):
        bridge = f"[{parsed.proxy_host}]" if ":" in parsed.proxy_host else parsed.proxy_host
        return f"http://{bridge}:{parsed.proxy_port}"
    return None


def resolve_proxy_secret(parsed: SessionHostSpec | None, environ: Mapping[str, str]) -> str | None:
    """Read the records proxy path secret from ``YETO_RECORDS_PROXY_SECRET_FILE`` or
    ``session_host.proxy_secret`` (None when neither is configured)."""
    secret_file = str(environ.get(PROXY_SECRET_FILE_ENV, "") or "").strip()
    if secret_file:
        return Path(os.path.expanduser(secret_file)).read_text(encoding="utf-8").strip()
    if parsed is None or parsed.proxy_secret is None:
        return None
    how, ref = parsed.proxy_secret
    if how == "path":
        return Path(os.path.expanduser(ref)).read_text(encoding="utf-8").strip()
    value = str(environ.get(ref) or "").strip()
    return value or None


def refuse_session_host_start(spec: Mapping[str, Any], environ: Mapping[str, str], *,
                              exists: Callable[[str], bool] = os.path.exists) -> SessionHostSpec | None:
    """The sampler's start with ``session_host``: the runtime refusals
    (:func:`check_session_host_runtime`), then what this host runtime cannot run:
    an engine whose vLLM server is reached over https (the adapter speaks http).
    Returns the section; None (and nothing checked) without ``session_host``."""
    parsed = check_session_host_runtime(spec, environ, exists=exists)
    if parsed is None:
        return None
    for entry in parsed.static:
        if urlsplit(entry.vllm).scheme != "http":
            raise SessionHostError(f"session_host.engines.static {entry.id}: vllm {entry.vllm} must be http:// (the "
                                   "vLLM server's end of the engine node's reverse tunnel on this host)")
    return parsed


def agent_engine_spec(spec: Mapping[str, Any], parsed: SessionHostSpec, entry: EngineEntry) -> dict[str, Any]:
    """``spec`` with the engine section of one engine of ``engines.static``: the
    spec's ``engine`` section (how the engine nodes run vLLM) with adapter
    :data:`AGENT_ADAPTER`, the server at ``entry.vllm`` and the agent at
    ``entry.agent`` with the section's shared secret (``agent_secret``: a file, or
    the variable that holds it)."""
    engine = copy.deepcopy(dict(spec.get("engine") or {}))
    url = urlsplit(entry.vllm)
    server = dict(engine.get("server") or {})
    server.update(host=url.hostname, port=url.port)
    options = dict(engine.get("options") or {})
    options.pop("agent_secret_file", None)
    options.pop("agent_secret_env", None)
    how, ref = parsed.agent_secret
    if how == "path":
        options["agent_secret_file"] = os.path.expanduser(ref)
    else:
        options["agent_secret_env"] = ref
    options["agent_url"] = entry.agent
    fast_lane = parsed.fast_lane
    if fast_lane is None and isinstance(spec.get("agentic"), Mapping) and spec["agentic"].get("fast_lane") is not None:
        from .agentic_round import fast_lane_settings  # noqa: PLC0415

        fast_lane = fast_lane_settings(spec)
    if fast_lane is not None and getattr(fast_lane, "pass_vllm_priority", False):
        options.setdefault("pass_vllm_priority", True)
    engine.update(adapter=AGENT_ADAPTER, server=server, options=options)
    return {**dict(spec), "engine": engine}


# -- the section's pieces -----------------------------------------------------------------

def _unknown(doc: Mapping[str, Any], known: frozenset[str], where: str) -> None:
    extra = sorted(set(doc) - known)
    if extra:
        raise SessionHostError(f"{where}: unknown keys {extra} (known: {sorted(known)})")


def _listen(value: Any) -> tuple[str, int]:
    text = str(value or "")
    host, _, port = text.rpartition(":")
    if not host or not port.isdigit() or not 0 < int(port) < 65536:
        raise SessionHostError("session_host.proxy_listen is required as <address>:<port>: where the records proxy "
                               "listens, the host's docker bridge address (the gateway of the trial containers' "
                               f"network), got {value!r}")
    return host.strip("[]"), int(port)


def _url(value: Any, where: str) -> str:
    text = str(value or "").strip().rstrip("/")
    try:
        url = urlsplit(text)
        port = url.port
    except ValueError:
        url, port = None, None
    if url is None or url.scheme not in ("http", "https") or not url.hostname or port is None:
        raise SessionHostError(f"{where} must be an http(s)://<host>:<port> URL, got {value!r}")
    return text


def _public_base_url(value: Any) -> str:
    text = str(value or "").strip().rstrip("/")
    try:
        url = urlsplit(text)
        _ = url.port
    except ValueError:
        url = None
    if url is None or url.scheme not in ("http", "https") or not url.hostname:
        raise SessionHostError(
            f"session_host.proxy_public_base must be an http(s)://<host>[:<port>][/<path>] URL, got {value!r}")
    return text


def _loopback(host: str | None) -> bool:
    if not host:
        return False
    h = host.strip().strip("[]").lower()
    if h in ("127.0.0.1", "localhost", "::1"):
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def _direct_stream(raw: Any, where: str) -> Any:
    if raw is None:
        return None
    from .engine_agent_entry import AgentSpecError, parse_direct_stream  # noqa: PLC0415

    try:
        return parse_direct_stream(raw, where=where)
    except AgentSpecError as error:
        raise SessionHostError(str(error)) from None


def _static(rows: Any) -> tuple[EngineEntry, ...]:
    if not isinstance(rows, list) or not rows:
        raise SessionHostError("session_host.engines.static must be a non-empty list of "
                               '{"id", "vllm", "agent"}')
    from .engine_agent_entry import AgentSpecError, validate_fanout_endpoint, validate_pool_zone  # noqa: PLC0415

    out: list[EngineEntry] = []
    for i, row in enumerate(rows):
        where = f"session_host.engines.static[{i}]"
        if not isinstance(row, Mapping):
            raise SessionHostError(f"{where} must be an object with id, vllm and agent")
        _unknown(row, STATIC_KEYS, where)
        eid = row.get("id")
        if not isinstance(eid, str) or not _ID.fullmatch(eid):
            raise SessionHostError(f"{where}.id must be a label of [A-Za-z0-9_.-], got {eid!r}")
        pool_zone = None
        if row.get("pool_zone") is not None:
            try:
                pool_zone = validate_pool_zone(row["pool_zone"], where=f"{where}.pool_zone")
            except AgentSpecError as error:
                raise SessionHostError(str(error)) from None
        fanout_endpoint = None
        if row.get("fanout_endpoint") is not None:
            try:
                fanout_endpoint = validate_fanout_endpoint(row["fanout_endpoint"], where=f"{where}.fanout_endpoint")
            except AgentSpecError as error:
                raise SessionHostError(str(error)) from None
        entry = EngineEntry(id=eid, vllm=_url(row.get("vllm"), f"{where}.vllm"),
                            agent=_url(row.get("agent"), f"{where}.agent"),
                            pool_zone=pool_zone, fanout_endpoint=fanout_endpoint)
        if entry.vllm == entry.agent:
            raise SessionHostError(f"{where}: vllm and agent are the same endpoint {entry.vllm}")
        out.append(entry)
    ids = [e.id for e in out]
    if len(set(ids)) != len(ids):
        twice = sorted({i for i in ids if ids.count(i) > 1})
        raise SessionHostError(f"session_host.engines.static: duplicate engine ids {twice}")
    endpoints = [u for e in out for u in (e.vllm, e.agent)]
    if len(set(endpoints)) != len(endpoints):
        raise SessionHostError("session_host.engines.static: two engines share an endpoint "
                               f"{sorted({u for u in endpoints if endpoints.count(u) > 1})}")
    fanout_eps = [e.fanout_endpoint for e in out if e.fanout_endpoint is not None]
    if len(set(fanout_eps)) != len(fanout_eps):
        raise SessionHostError("session_host.engines.static: two engines share a fanout_endpoint "
                               f"{sorted({u for u in fanout_eps if fanout_eps.count(u) > 1})}")
    return tuple(out)


def _range(value: Any, where: str) -> tuple[int, int]:
    match = _RANGE.fullmatch(str(value or "").strip())
    lo, hi = (int(match.group(1)), int(match.group(2))) if match else (0, -1)
    if not match or not 1024 <= lo <= hi <= 65535:
        raise SessionHostError(f"{where} must be a port range <lo>-<hi> within 1024-65535, got {value!r}")
    return lo, hi


def _pool(doc: Any, proxy_port: int) -> EnginePorts:
    if not isinstance(doc, Mapping):
        raise SessionHostError('session_host.engines.pool must be {"vllm_ports": "<lo>-<hi>", '
                               '"agent_ports": "<lo>-<hi>"}')
    _unknown(doc, POOL_KEYS, "session_host.engines.pool")
    vllm = _range(doc.get("vllm_ports"), "session_host.engines.pool.vllm_ports")
    agent = _range(doc.get("agent_ports"), "session_host.engines.pool.agent_ports")
    if vllm[1] - vllm[0] != agent[1] - agent[0]:
        raise SessionHostError("session_host.engines.pool: vllm_ports and agent_ports must be ranges of one size "
                               f"(one pair per engine shard), got {vllm[1] - vllm[0] + 1} and "
                               f"{agent[1] - agent[0] + 1}")
    if vllm[0] <= agent[1] and agent[0] <= vllm[1]:
        raise SessionHostError("session_host.engines.pool: vllm_ports and agent_ports overlap")
    if any(lo <= proxy_port <= hi for lo, hi in (vllm, agent)):
        raise SessionHostError(f"session_host.proxy_listen port {proxy_port} lies in an engines.pool port range")
    return EnginePorts(vllm_ports=vllm, agent_ports=agent)


def _secret_ref(value: Any, where: str) -> tuple[str, str]:
    if not isinstance(value, Mapping) or len(value) != 1 or next(iter(value)) not in ("path", "env") \
            or not isinstance(next(iter(value.values())), str) or not next(iter(value.values())).strip():
        raise SessionHostError(f'{where} must be {{"path": "<file>"}} or {{"env": "<VAR>"}}')
    how, ref = next(iter(value.items()))
    return str(how), str(ref).strip()


def _secret(value: Any) -> tuple[str, str]:
    if not isinstance(value, Mapping) or len(value) != 1 or next(iter(value)) not in ("path", "env") \
            or not isinstance(next(iter(value.values())), str) or not next(iter(value.values())).strip():
        raise SessionHostError('session_host.engines.agent_secret is required: {"path": "<file>"} or '
                               '{"env": "<VAR>"} (the shared key of the engine agents)')
    how, ref = next(iter(value.items()))
    return str(how), str(ref).strip()


def _durable(doc: Any) -> DurableConfig | None:
    if doc is None:
        return None
    if not isinstance(doc, Mapping):
        raise SessionHostError("session_host.durable must be an object (enabled, wal_dir, reattach_timeout_s, "
                               "max_recovery_age_s, checkpoint_interval_s)")
    _unknown(doc, DURABLE_KEYS, "session_host.durable")
    enabled = doc.get("enabled", False)
    if not isinstance(enabled, bool):
        raise SessionHostError(f"session_host.durable.enabled must be true or false, got {enabled!r}")
    reattach_timeout_s = _positive(doc, "reattach_timeout_s", DEFAULT_REATTACH_TIMEOUT_S, where="session_host.durable")
    max_recovery_age_s = _positive(doc, "max_recovery_age_s", DEFAULT_MAX_RECOVERY_AGE_S, where="session_host.durable")
    checkpoint_interval_s = _positive(
        doc, "checkpoint_interval_s", DEFAULT_CHECKPOINT_INTERVAL_S, where="session_host.durable"
    )
    wal_dir = doc.get("wal_dir")
    if wal_dir is not None:
        if not isinstance(wal_dir, str) or not wal_dir.strip().startswith("/"):
            raise SessionHostError(f"session_host.durable.wal_dir must be an absolute directory path, got {wal_dir!r}")
        norm_wal_dir = os.path.normpath(wal_dir.strip())
        if norm_wal_dir == "/":
            raise SessionHostError("session_host.durable.wal_dir must not be the filesystem root '/'")
    elif enabled:
        raise SessionHostError("session_host.durable.wal_dir is required when session_host.durable.enabled is true")
    else:
        norm_wal_dir = ""
    if not enabled:
        return None
    return DurableConfig(
        enabled=True,
        wal_dir=norm_wal_dir,
        reattach_timeout_s=reattach_timeout_s,
        max_recovery_age_s=max_recovery_age_s,
        checkpoint_interval_s=checkpoint_interval_s,
    )


def _positive(doc: Mapping[str, Any], key: str, default: float, *, integer: bool = False,
              where: str = "session_host.engines") -> float:
    value = doc.get(key, default)
    ok = isinstance(value, int) if integer else isinstance(value, (int, float))
    if isinstance(value, bool) or not ok or not math.isfinite(value) or value <= 0:
        raise SessionHostError(f"{where}.{key} must be a positive {'integer' if integer else 'number'} "
                               f"(default {default:g}), got {value!r}")
    return float(value)


def _optional_positive_int(doc: Mapping[str, Any], key: str) -> int | None:
    value = doc.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise SessionHostError(f"session_host.engines.{key} must be a positive integer or null, got {value!r}")
    return int(value)


def _boolean(doc: Mapping[str, Any], key: str, default: bool) -> bool:
    value = doc.get(key, default)
    if not isinstance(value, bool):
        raise SessionHostError(f"session_host.engines.{key} must be a boolean (default {default}), got {value!r}")
    return value


def _provider(agentic: Mapping[str, Any], setup: Mapping[str, Any] | None) -> str:
    """``agentic.setup.provider``, else ``task_defaults.provider``, else remote-docker
    (:func:`yeto.launch.agentic_setup._provider`, whose disagreement refusal stands)."""
    defaults = agentic.get("task_defaults") if isinstance(agentic.get("task_defaults"), Mapping) else {}
    return str((setup or {}).get("provider") or defaults.get("provider") or REMOTE_DOCKER)


def _entry_of_docker(cfg: Any, docker_host: str) -> Any:
    for h in cfg.hosts:
        if _same_host(h.docker_host, docker_host):
            return h
    return None


def _same_host(a: str, b: str) -> bool:
    """Two ``ssh://`` docker endpoints of one machine (host name and port), else the same text."""
    try:
        ua, ub = urlsplit(str(a)), urlsplit(str(b))
        if ua.scheme == ub.scheme == "ssh" and ua.hostname and ub.hostname:
            return ua.hostname == ub.hostname and (ua.port or 22) == (ub.port or 22)
    except ValueError:
        pass
    return str(a).strip().rstrip("/") == str(b).strip().rstrip("/")


# -- direct-stream pool_zone topology, Seed election & re-election -------------------------


def collect_pool_fanout_members(
    pool: Any,
    *,
    static_entries: Sequence[EngineEntry] = (),
    up_ids: Iterable[str] | None = None,
    default_pool_zone: str | None = None,
    excluded_ids: Iterable[str] = (),
) -> list[Any]:
    """Collect eligible :class:`~yeto.rl.engine.weight_fanout.FanoutMember` descriptors
    for direct-stream Seed election and in-pool fanout topology building.

    Sources each engine's ``pool_zone`` and ``fanout_endpoint`` (in priority order) from:
      1. ``pool.registry.admitted_records()`` (dynamic ``engines.pool``),
      2. ``static_entries`` (``session_host.engines.static``), and
      3. ``member.agent_state()["direct_stream"]`` (live node agent metadata).
    """
    from .engine_registry import UP, mtls_fanout_endpoint, validate_pool_zone  # noqa: PLC0415
    from .weight_fanout import FanoutMember  # noqa: PLC0415

    excluded = set(excluded_ids)
    members_map = pool.members() if hasattr(pool, "members") else {}
    target_ids = list(pool.up_ids() if up_ids is None else up_ids)

    reg_records: dict[str, Any] = {}
    registry = getattr(pool, "registry", None)
    if registry is not None:
        admitted_fn = getattr(registry, "admitted_records", None)
        if callable(admitted_fn):
            try:
                raw = admitted_fn()
                if isinstance(raw, Mapping):
                    reg_records = dict(raw)
            except Exception:  # noqa: BLE001
                reg_records = {}

    static_by_id = {e.id: e for e in static_entries}
    out: list[Any] = []
    for eid in target_ids:
        if eid in excluded:
            continue
        rec = reg_records.get(eid)
        static = static_by_id.get(eid)
        member = members_map.get(eid)

        zone = (
            (getattr(rec, "pool_zone", None) if rec is not None else None)
            or (static.pool_zone if static is not None else None)
        )
        endpoint = (
            (getattr(rec, "fanout_endpoint", None) if rec is not None else None)
            or (static.fanout_endpoint if static is not None else None)
        )
        capable = bool(getattr(rec, "direct_stream_capable", False)) if rec is not None else False
        state = getattr(rec, "state", UP) if rec is not None else UP

        if (not zone or not endpoint or not capable) and member is not None:
            agent_state_fn = getattr(member, "agent_state", None)
            st = None
            if callable(agent_state_fn):
                try:
                    st = agent_state_fn()
                except Exception:  # noqa: BLE001
                    st = None
            ds_info = st.get("direct_stream") if isinstance(st, Mapping) else None
            if isinstance(ds_info, Mapping) and ds_info.get("enabled"):
                capable = True
                zone = zone or ds_info.get("pool_zone")
                endpoint = endpoint or ds_info.get("fanout_endpoint")

        if not zone and default_pool_zone:
            zone = default_pool_zone
        if not zone or not endpoint:
            continue
        try:
            clean_zone = validate_pool_zone(zone, "pool_zone")
            clean_ep = mtls_fanout_endpoint(endpoint, "fanout_endpoint")
        except ValueError:
            continue
        if not clean_zone or not clean_ep:
            continue
        out.append(
            FanoutMember(
                engine_id=str(eid),
                pool_zone=clean_zone,
                fanout_endpoint=clean_ep,
                direct_stream_capable=True,
                state=state,
                healthy=True,
            )
        )
    return out


def build_direct_stream_hint(
    topology: Any,
    engine_id: str,
    *,
    late_joiner_grace_s: float | None = None,
    chunk_timeout_s: float | None = None,
    stream_timeout_s: float | None = None,
    reelection_attempt: int = 0,
    failed_seeds: Sequence[str] = (),
    fallback_reason: str | None = None,
) -> dict[str, Any]:
    """Serialize ``pool_zone`` Seed election & fanout tree metadata into a
    ``direct_stream_hint`` payload for ``POST /agent/prefetch``."""
    ztopo = topology.zone_for(engine_id) if hasattr(topology, "zone_for") else topology
    if ztopo is None:
        return {}
    hint: dict[str, Any] = {
        "pool_zone": ztopo.pool_zone,
        "role": ztopo.roles.get(engine_id, "leaf"),
        "primary_seed": ztopo.primary_seed if ztopo.seeds else None,
        "seeds": list(ztopo.seeds),
        "seed_endpoints": {
            sid: ztopo.members[sid].fanout_endpoint
            for sid in ztopo.seeds
            if sid in ztopo.members
        },
        "parent": ztopo.parent_for(engine_id),
        "children": list(ztopo.children_for(engine_id)),
        "fanout": int(ztopo.fanout),
        "seeds_per_zone": int(ztopo.seeds_per_zone),
        "member_count": len(ztopo.members),
        "tree_depth": int(ztopo.depth),
        "members": {
            mid: {
                "pool_zone": m.pool_zone,
                "fanout_endpoint": m.fanout_endpoint,
                "role": ztopo.roles.get(mid, "leaf"),
            }
            for mid, m in sorted(ztopo.members.items())
        },
        "reelection_attempt": int(reelection_attempt),
        "failed_seeds": list(failed_seeds),
    }
    if late_joiner_grace_s is not None:
        hint["late_joiner_grace_s"] = float(late_joiner_grace_s)
    if chunk_timeout_s is not None:
        hint["chunk_timeout_s"] = float(chunk_timeout_s)
    if stream_timeout_s is not None:
        hint["stream_timeout_s"] = float(stream_timeout_s)
    if fallback_reason is not None:
        hint["fallback_reason"] = str(fallback_reason)
    return hint


def topology_from_hint(hint: Mapping[str, Any]) -> Any:
    """Reconstruct a :class:`~yeto.rl.engine.weight_fanout.ZoneTopology` from a
    ``direct_stream_hint`` mapping (returns ``None`` when hint lacks topology members)."""
    from .weight_fanout import FanoutMember, build_zone_topology  # noqa: PLC0415

    pool_zone = hint.get("pool_zone")
    raw_members = hint.get("members")
    if not isinstance(pool_zone, str) or not pool_zone or not isinstance(raw_members, Mapping) or not raw_members:
        return None
    members: list[FanoutMember] = []
    for eid, info in raw_members.items():
        if not isinstance(info, Mapping):
            continue
        ep = info.get("fanout_endpoint")
        if not isinstance(ep, str) or not ep:
            continue
        members.append(
            FanoutMember(
                engine_id=str(eid),
                pool_zone=str(info.get("pool_zone") or pool_zone),
                fanout_endpoint=ep,
                direct_stream_capable=True,
            )
        )
    if not members:
        return None
    seeds = hint.get("seeds")
    primary_seed = hint.get("primary_seed")
    if not primary_seed and isinstance(seeds, Sequence) and not isinstance(seeds, (str, bytes)) and seeds:
        primary_seed = str(seeds[0])
    fanout = int(hint.get("fanout") or 2)
    seeds_per_zone = int(hint.get("seeds_per_zone") or (len(seeds) if isinstance(seeds, Sequence) and seeds else 1))
    seeds_per_zone = max(1, min(2, seeds_per_zone))
    return build_zone_topology(
        pool_zone,
        members,
        fanout=fanout,
        seeds_per_zone=seeds_per_zone,
        preferred_seed=None if primary_seed is None else str(primary_seed),
    )


def reelect_zone_seed(
    pool_zone: str,
    members: Iterable[Any],
    statuses: Mapping[str, Mapping[str, Any]],
    *,
    failed_seed_id: str,
    excluded_ids: Iterable[str] = (),
    fanout: int = 2,
    required_disk_bytes: int = 0,
) -> tuple[Any, dict[str, Any]]:
    """Bitmap-ranked Seed re-election within ``pool_zone`` on Seed loss or stall.

    Ranks eligible surviving members by ``(-completion_ratio, -verified_chunks,
    -health_score, engine_id)`` so the node with the most verified chunks takes
    over as the new Seed and triggers Trainer ``RESUME`` with minimal re-transfer.
    Returns ``(new_zone_topology | None, reelection_detail)``.
    """
    from .weight_fanout import build_zone_topology, check_member_eligibility  # noqa: PLC0415

    excluded = set(excluded_ids) | {str(failed_seed_id)}
    zone_members = [m for m in members if getattr(m, "pool_zone", None) == pool_zone]
    candidates: list[tuple[float, int, int, str, Any]] = []
    ratios: dict[str, float] = {}

    for m in zone_members:
        eid = str(m.engine_id)
        if eid in excluded:
            continue
        ok, _why = check_member_eligibility(m, required_disk_bytes=required_disk_bytes)
        if not ok:
            continue
        st = statuses.get(eid) or {}
        state = str(st.get("state") or "idle")
        if state in ("failed", "fallback_store", "aborted"):
            continue
        ratio = float(st.get("completion_ratio") or 0.0)
        verified_chunks = int(st.get("verified_chunks") or 0)
        ratios[eid] = round(ratio, 6)
        candidates.append((-ratio, -verified_chunks, -int(getattr(m, "health_score", 100)), eid, m))

    detail: dict[str, Any] = {
        "pool_zone": pool_zone,
        "old_seed_id": str(failed_seed_id),
        "new_seed_id": None,
        "candidate_ratios": ratios,
        "excluded_ids": sorted(excluded),
    }
    if not candidates:
        return None, detail

    candidates.sort()
    new_seed_id = candidates[0][3]
    new_topo = build_zone_topology(
        pool_zone,
        zone_members,
        fanout=int(fanout),
        seeds_per_zone=1,
        required_disk_bytes=required_disk_bytes,
        excluded_ids=excluded,
        preferred_seed=new_seed_id,
    )
    if not new_topo.seeds:
        return None, detail
    detail["new_seed_id"] = new_topo.primary_seed
    return new_topo, detail
