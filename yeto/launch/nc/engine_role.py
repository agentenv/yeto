"""The ``engine`` role of a pool: the engine nodes of a session host.

A sampler spec with ``session_host.engines.pool`` (:mod:`yeto.rl.engine.session_host`)
runs its agentic sessions on a long-lived session host and generates on engines that
an engine pool supplies. That pool is an ordinary pool config with ``"role":
"engine"`` (default ``"sampler"``: every pool so far, unchanged). Its members keep the
pool's whole machine lifecycle (orders, lease-end replacement, probes, restarts,
budget), but a member is an engine, not a buffer shard:

* replacing or losing an engine node fences no shard, writes no handoff record and no
  ``continues_shard``, and sweeps no sandbox (the session host owns all of
  them): :class:`EngineRoleOps` hides the pool's work-contract ops (fence, incarnation
  fence, handoff, leave, drain requests, exit evidence, shard ends, the pool-end
  hook), so the pool never calls them, and starts every member without the
  continuity fields of the shard it replaces;
* a node runs the engine agent (``python -m yeto.rl.engine.engine_agent_entry``, in
  the sampler image, container ``yeto-engine-<shard>``) instead of the engine
  sampler, and two physically isolated engine tunnel helper containers
  (``yeto-engine-tunnel-vllm`` for the vLLM data plane and
  ``yeto-engine-tunnel-agent`` for the engine agent control plane, both
  ``--restart unless-stopped``) each running :mod:`yeto.launch.agentic_node_agent`
  ``tunnel`` with a single reverse forward to the session host, bound to the host's
  ``127.0.0.1`` only::

      ssh -N -R 127.0.0.1:<vllm port>:127.0.0.1:<engine.server.port>    (vLLM: the data plane)
      ssh -N -R 127.0.0.1:<agent port>:127.0.0.1:<engine_agent.port>    (engine agent: the control plane)

  Keeping the two reverse forwards on separate SSH/TCP connections prevents large
  vLLM prompts or R3 responses from head-of-line blocking control-plane heartbeats,
  ``/agent/state`` checks, or round-boundary ``/pause?mode=abort`` calls.

  An engine takes a port slot ``k`` (:class:`EngineSlots`): the k-th port (after the
  spec's ``shard_offset``) of ``session_host.engines.pool.vllm_ports`` and of
  ``agent_ports``. Slots are not shard numbers (those only grow, one per order): a
  member takes the lowest slot no live (non-GONE) member holds, keeps it across
  restarts (the map is kept in the pool's state directory), and frees it when it is
  gone. ``engine_tunnel.port_slots`` slots (default 2 x target: a lease-end
  replacement starts while its predecessor still holds its slot) must fit the ranges;
  the ports never cap the pool's orders. vLLM's dev-mode routes
  and the agent's port must never be reachable from the sandboxes: the forwards bind
  the loopback address, the tunnel logs in as a dedicated user whose key may do
  nothing but these forwards, and the session host's sshd must not force them onto
  every interface (``GatewayPorts yes``; ``scripts/session_host/run_session_host.sh``
  refuses that host, and the host's registry takes out an engine whose port listens
  off the loopback);
* the agent registers its engine in the run store (:mod:`yeto.rl.engine.engine_registry`)
  with the host ends of its two forwards; the session host polls the records and
  adds / takes out engines. Nothing else of the run store is written for a member;
* the pool ends with the run (:class:`RunEndWatch`, read every ``poll_s``): when the
  session host left ``FINISHED`` (its member record under ``sample-buffer/members/``;
  the host ends after all its trainers ended, so it is the authority), and, only when
  the spec sets ``until_trainers_end``, also when that many trainers wrote their end
  record (``sample-buffer/trainers-ended/``, written at ``rl_run_end``); the pool then
  stops and drains every node (also on ``pool-stop``).

Pool config keys of the role (only with ``"role": "engine"``)::

    "role": "engine",
    "engine_tunnel": {"key": {"path": "<local key>"} | {"env": "<VAR>"},   # required
                      "user": "<tunnel user>",                 # required: a dedicated user, not the docker host's
                      "known_hosts": {"path": ...} | {"env": ...},
                      "host": ..., "port": 22,   # default: the session host's ssh:// docker_host
                      "port_slots": 2 * target,           # at least target + 1
                      "slot_cooldown_s": 600,             # a freed slot waits this long before reuse
                      "settle_s": 5, "retry_s": 2, "max_backoff_s": 60, "ready_timeout_s": 90},
    "engine_agent": {"secret": {"path": ...} | {"env": ...},               # required: the agents' shared key
                     "port": 18200,          # the agent's port on the node (127.0.0.1)
                     "heartbeat_s": 30,      # its registration beat
                     "settings": {...}}      # further engine_agent settings (poll_s, watchdog_*, ...)

``engine_agent.secret`` must hold the same key as the session host's
``session_host.engines.agent_secret``. ``engine_tunnel.user`` is a dedicated user of
the session host (the docker host's user is refused: its key is root of the sandbox
host); its ``authorized_keys`` line restricts the key to the forwards
(:func:`authorized_keys_options`)::

    restrict,port-forwarding,permitlisten="127.0.0.1:<port>",...,command="/bin/false" <key>

The tunnel probes no port on the session host (no shell there): a port still held
fails the forward (``ExitOnForwardFailure``) and the helper retries.

Supported on the National Compute SSH + docker route (:class:`NcEngineOps`) and own
SSH container node pools (:class:`yeto.launch.ssh_sampler_pool.SshEngineOps`); other
providers and routes are refused for now.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import shlex
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

SUPPORTED_PROVIDERS = ("nc", "ssh")
ROLE_KEY = "role"
SAMPLER_ROLE = "sampler"
ENGINE_ROLE = "engine"
ROLES = (SAMPLER_ROLE, ENGINE_ROLE)
TUNNEL_SECTION = "engine_tunnel"
AGENT_SECTION = "engine_agent"
ROLE_KEYS = frozenset({ROLE_KEY, TUNNEL_SECTION, AGENT_SECTION})  # pool config keys this module adds
TUNNEL_KEYS = frozenset({"backend", "key", "known_hosts", "user", "host", "port", "port_slots", "slot_cooldown_s",
                         "settle_s", "retry_s", "max_backoff_s", "ready_timeout_s", "gateway", "server_name",
                         "tls_ca", "tls_cert", "tls_key", "run_id", "control_conns", "bulk_conns", "drain_timeout_s",
                         "admin_port", "binary"})
AGENT_KEYS = frozenset({"secret", "port", "heartbeat_s", "settings", "fast_cache"})
# settings the launcher writes itself (engine_agent_entry.agent_settings)
AGENT_OWN_SETTINGS = frozenset({"engine_id", "port", "secret", "host", "register"})
DEFAULT_NODE_AGENT_PORT = 18200
DEFAULT_VLLM_PORT = 30000  # yeto.rl.adapters.sampler_engines.server.ServerConfig.port
LOOPBACK = "127.0.0.1"
TUNNEL_ALIAS = "yeto-session-host"
TUNNEL_BACKEND_SSH = "ssh"
TUNNEL_BACKEND_FABRIC = "fabric"
TUNNEL_BACKENDS = (TUNNEL_BACKEND_SSH, TUNNEL_BACKEND_FABRIC)
TUNNEL_CONTAINER = "yeto-engine-tunnel"  # legacy single-tunnel container name, kept for upgrade cleanup
VLLM_TUNNEL_CONTAINER = "yeto-engine-tunnel-vllm"
AGENT_TUNNEL_CONTAINER = "yeto-engine-tunnel-agent"
FABRIC_TUNNEL_CONTAINER = "yeto-engine-fabric-agent"
TUNNEL_CONTAINERS = (VLLM_TUNNEL_CONTAINER, AGENT_TUNNEL_CONTAINER)
ENGINE_CONTAINER_PREFIX = "yeto-engine-"
NODE_DIR = "/work/engine"  # container path (the node's <nvme>/work/engine)
VLLM_TUNNEL_EVENTS = "/events/tunnel-vllm.jsonl"
AGENT_TUNNEL_EVENTS = "/events/tunnel-agent.jsonl"
FABRIC_TUNNEL_EVENTS = "/events/tunnel-fabric.jsonl"
FABRIC_VLLM_SERVICE = "vllm"
FABRIC_AGENT_SERVICE = "engine-agent"
DEFAULT_FABRIC_GATEWAY_PORT = 8443
DEFAULT_FABRIC_ADMIN_PORT = 18290
DEFAULT_FABRIC_CONTROL_CONNS = 2
DEFAULT_FABRIC_BULK_CONNS = 4
DEFAULT_FABRIC_DRAIN_TIMEOUT_S = 300
DEFAULT_FABRIC_BINARY = "/usr/local/bin/yeto-fabric"
JOIN_EVENT = "rl_engine_agent_start"  # yeto.rl.engine.engine_agent.START_EVENT: the engine started checked
# hidden from the pool (module doc): the work contract of a buffer shard
HIDDEN_OPS = frozenset({"fence", "fence_incarnation", "clear_stale_handoff", "write_leave", "exit_evidence",
                        "shard_ended", "request_drain", "drained", "cancel_drain", "reassert_drain", "pool_ended",
                        "data_path"})
STOPPED_EXIT = 143  # an agent that exited 0 (stopped) is restarted, never "the data ended"
RUN_END_POLL_S = 60.0
DEFAULT_SLOT_COOLDOWN_S = 600.0  # a freed slot waits this long: an sshd may hold a lost node's forwards a while
SLOT_WAIT_S = 1800.0  # a start waits this long for a free port slot before it counts as failed
TUNNEL_LABEL = "yeto.engine-tunnel"  # per-tunnel container label: a digest of its command
TUNNEL_ROLE_LABEL = "yeto.engine-tunnel-role"  # "vllm" (data plane) or "agent" (control plane)
TUNNEL_BACKEND_LABEL = "yeto.engine-tunnel-backend"  # "ssh" or "fabric"
TUNNEL_ROLE_VLLM: Literal["vllm"] = "vllm"
TUNNEL_ROLE_AGENT: Literal["agent"] = "agent"
TunnelKind = Literal["vllm", "agent"]
RECOMMENDED_CLIENT_ALIVE = (15, 4)  # sshd ClientAliveInterval / ClientAliveCountMax of the tunnel user
FINISHED = "FINISHED"  # yeto.rl.leave_code.LeaveReason.FINISHED.name: the session host ended its run
STALE_HANDOFF_DETAIL = "stale_handoff"  # yeto.rl.engine.engine_sampler_entry.STALE_HANDOFF_DETAIL


class EngineRoleError(ValueError):
    """An engine pool's config or spec that cannot run."""


# -- the pool config ------------------------------------------------------------------------

def pool_role(cfg: Mapping[str, Any]) -> str:
    """The pool's role (``sampler`` without the key); EngineRoleError for another value,
    or for the role's sections on a sampler pool."""
    role = cfg.get(ROLE_KEY, SAMPLER_ROLE)
    if role not in ROLES:
        raise EngineRoleError(f"pool config: role must be one of {list(ROLES)}, got {role!r}")
    if role != ENGINE_ROLE:
        extra = sorted(k for k in (TUNNEL_SECTION, AGENT_SECTION) if k in cfg)
        if extra:
            raise EngineRoleError(f"pool config: {extra} belong to an engine pool (role {ENGINE_ROLE!r})")
    return str(role)


def is_engine_pool(cfg: Mapping[str, Any]) -> bool:
    return isinstance(cfg, Mapping) and cfg.get(ROLE_KEY) == ENGINE_ROLE


def _secret(value: Any, what: str) -> Any:
    from yeto.launch.agentic_setup import SecretRef  # noqa: PLC0415

    return SecretRef.parse(value, what)


def _number(doc: Mapping[str, Any], key: str, default: float, where: str, *, minimum: float = 0.0) -> float:
    value = doc.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < minimum:
        raise EngineRoleError(f"pool config: {where}.{key} must be a number >= {minimum:g}, got {value!r}")
    return float(value)


def _port(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 < value < 65536:
        raise EngineRoleError(f"{what} must be a port number in 1..65535, got {value!r}")
    return int(value)


def _pos_int(doc: Mapping[str, Any], key: str, default: int, where: str, *, minimum: int = 1) -> int:
    value = doc.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise EngineRoleError(f"pool config: {where}.{key} must be an integer >= {minimum}, got {value!r}")
    return int(value)


def tunnel_backend_resolution(
    cfg: Mapping[str, Any],
    *,
    environ: Mapping[str, str] | None = None,
    emit_log: bool = True,
) -> Any:
    """Resolve ``engine_tunnel.backend`` (``"ssh"`` or ``"fabric"``) under ``YETO_FABRIC_BACKEND``."""
    from yeto.fabric_backend import resolve_component_backend  # noqa: PLC0415

    section = cfg.get(TUNNEL_SECTION)
    configured = section.get("backend") if isinstance(section, Mapping) else None
    try:
        return resolve_component_backend(
            TUNNEL_SECTION,
            configured,
            legacy_name=TUNNEL_BACKEND_SSH,
            fabric_name=TUNNEL_BACKEND_FABRIC,
            environ=environ,
            emit_log=emit_log,
        )
    except ValueError as error:
        raise EngineRoleError(f"pool config: {error}") from None


def tunnel_backend(cfg: Mapping[str, Any], *, environ: Mapping[str, str] | None = None) -> str:
    """Return the effective ``engine_tunnel`` backend (``"ssh"`` or ``"fabric"``)."""
    return str(tunnel_backend_resolution(cfg, environ=environ, emit_log=False).effective)


@dataclass(frozen=True)
class EngineTunnel:
    """``engine_tunnel``: where the engine nodes' reverse forwards go (the session host)."""

    user: str
    host: str
    port: int
    key: Any  # agentic_setup.SecretRef | None (None allowed when backend == "fabric")
    known_hosts: Any  # agentic_setup.SecretRef | None
    settle_s: float
    retry_s: float
    max_backoff_s: float
    ready_timeout_s: float
    backend: str = TUNNEL_BACKEND_SSH
    gateway: str | None = None
    server_name: str = "localhost"
    tls_ca: Any = None
    tls_cert: Any = None
    tls_key: Any = None
    run_id: str | None = None
    control_conns: int = DEFAULT_FABRIC_CONTROL_CONNS
    bulk_conns: int = DEFAULT_FABRIC_BULK_CONNS
    drain_timeout_s: int = DEFAULT_FABRIC_DRAIN_TIMEOUT_S
    admin_port: int = DEFAULT_FABRIC_ADMIN_PORT
    binary: str = DEFAULT_FABRIC_BINARY

    @property
    def is_fabric(self) -> bool:
        return self.backend == TUNNEL_BACKEND_FABRIC

    @property
    def target(self) -> str:
        if self.is_fabric:
            return self.gateway or f"{self.host}:{self.port}"
        return f"{self.user}@{self.host}:{self.port}"

    def tls_cert_of(self, engine_id: str) -> Any:
        return _expand_shard_secret(self.tls_cert, engine_id)

    def tls_key_of(self, engine_id: str) -> Any:
        return _expand_shard_secret(self.tls_key, engine_id)


def _expand_shard_secret(ref: Any, engine_id: str) -> Any:
    if ref is None or not getattr(ref, "path", None):
        return ref
    path = str(ref.path)
    if "{shard}" not in path and "{engine_id}" not in path:
        return ref
    from yeto.launch.agentic_setup import SecretRef  # noqa: PLC0415

    return SecretRef(path=path.replace("{engine_id}", engine_id).replace("{shard}", engine_id))


@dataclass(frozen=True)
class EngineAgentConfig:
    """``engine_agent``: the agent every engine node runs."""

    secret: Any  # agentic_setup.SecretRef
    port: int
    heartbeat_s: float
    settings: Mapping[str, Any]
    fast_cache: Mapping[str, Any] | None = None


def agent_config(cfg: Mapping[str, Any]) -> EngineAgentConfig:
    section = cfg.get(AGENT_SECTION)
    if not isinstance(section, Mapping) or not section.get("secret"):
        raise EngineRoleError(f'pool config: an engine pool needs {AGENT_SECTION}.secret ({{"path": <local file>}} '
                              'or {"env": <VAR>}): the shared key of the engine agents, the same key as '
                              "session_host.engines.agent_secret on the host")
    unknown = sorted(set(section) - AGENT_KEYS)
    if unknown:
        raise EngineRoleError(f"pool config: {AGENT_SECTION}: unknown keys {unknown} (known: {sorted(AGENT_KEYS)})")
    settings = section.get("settings") or {}
    if not isinstance(settings, Mapping):
        raise EngineRoleError(f"pool config: {AGENT_SECTION}.settings must be an object")
    own = sorted(set(settings) & AGENT_OWN_SETTINGS)
    if own:
        raise EngineRoleError(f"pool config: {AGENT_SECTION}.settings may not set {own}: the pool writes them")
    settings_copy = dict(settings)
    has_top_fc = section.get("fast_cache") is not None
    has_nested_fc = settings_copy.get("fast_cache") is not None
    if has_top_fc and has_nested_fc:
        raise EngineRoleError(
            f"pool config: set fast_cache under either {AGENT_SECTION}.fast_cache or "
            f"{AGENT_SECTION}.settings.fast_cache, not both"
        )
    raw_fast_cache = section.get("fast_cache") if has_top_fc else settings_copy.pop("fast_cache", None)
    fast_cache: dict[str, Any] | None = None
    if raw_fast_cache is not None:
        from yeto.rl.engine.weight_fast_cache import parse_fast_cache_config  # noqa: PLC0415

        where = f"pool config: {AGENT_SECTION}.fast_cache" if has_top_fc else f"pool config: {AGENT_SECTION}.settings.fast_cache"
        try:
            parse_fast_cache_config(raw_fast_cache, where=where)
        except ValueError as error:
            raise EngineRoleError(str(error)) from None
        fast_cache = dict(raw_fast_cache)
    try:
        secret = _secret(section["secret"], f"pool config: {AGENT_SECTION}.secret")
    except ValueError as error:
        raise EngineRoleError(str(error)) from None
    from yeto.rl.engine.engine_registry import DEFAULT_STALE_S, MAX_HEARTBEAT_S  # noqa: PLC0415

    beat = _number(section, "heartbeat_s", 30.0, AGENT_SECTION, minimum=1.0)
    if beat > MAX_HEARTBEAT_S:
        raise EngineRoleError(f"pool config: {AGENT_SECTION}.heartbeat_s {beat:g} is more than a third of the session "
                              f"host's stale_s {DEFAULT_STALE_S:g} (at most {MAX_HEARTBEAT_S:g})")
    return EngineAgentConfig(secret=secret,
                             port=_port(section.get("port", DEFAULT_NODE_AGENT_PORT), f"{AGENT_SECTION}.port"),
                             heartbeat_s=beat, settings=settings_copy, fast_cache=fast_cache)


def tunnel_config(
    cfg: Mapping[str, Any],
    spec: Mapping[str, Any],
    host: Any,
    *,
    environ: Mapping[str, str] | None = None,
) -> EngineTunnel:
    """``engine_tunnel`` of ``cfg``.

    In default ``"ssh"`` mode, ``user`` is required and must not be the user of
    the session host's ``ssh://`` docker host (that key is root of the sandbox
    host); host and port default to that docker host.

    In opt-in ``"fabric"`` mode (unless forced back to ``"ssh"`` by
    ``YETO_FABRIC_BACKEND=legacy``), each engine node runs a single outbound-only
    ``yeto-fabric agent`` with physically isolated ``bulk`` (vLLM) and
    ``control`` (``engine_agent``) mTLS connection pools.
    """
    section = cfg.get(TUNNEL_SECTION)
    if not isinstance(section, Mapping):
        raise EngineRoleError(f'pool config: an engine pool needs {TUNNEL_SECTION}.key ({{"path": <local file>}} or '
                              '{"env": <VAR>}): the key each engine node logs in to the session host with, '
                              "for its two reverse forwards")
    unknown = sorted(set(section) - TUNNEL_KEYS)
    if unknown:
        raise EngineRoleError(f"pool config: {TUNNEL_SECTION}: unknown keys {unknown} (known: {sorted(TUNNEL_KEYS)})")
    resolution = tunnel_backend_resolution(cfg, environ=environ, emit_log=True)
    backend = str(resolution.effective)
    docker_user, address, port = None, None, 22
    entry = None
    try:
        from yeto.rl.engine.session_host import resolve_host  # noqa: PLC0415

        entry = resolve_host(spec, host)
    except ValueError:
        entry = None  # the spec check names it
    docker = str(getattr(entry, "docker_host", "") or "")
    if docker.startswith("ssh://"):
        url = urlsplit(docker)
        docker_user, address, port = url.username, url.hostname, url.port or 22

    if backend == TUNNEL_BACKEND_FABRIC:
        raw_gateway = section.get("gateway")
        if raw_gateway is not None:
            gateway = str(raw_gateway).strip()
            gw_host, sep, gw_port_s = gateway.rpartition(":")
            if not sep or not gw_host or not gw_port_s.isdigit():
                raise EngineRoleError(
                    f"pool config: {TUNNEL_SECTION}.gateway must be <host>:<port>, got {raw_gateway!r}"
                )
            gw_host = gw_host.strip("[]")
            gw_port = _port(int(gw_port_s), f"{TUNNEL_SECTION}.gateway port")
        else:
            gw_host = str(section.get("host", address) or "").strip()
            if not gw_host:
                raise EngineRoleError(
                    f"pool config: {TUNNEL_SECTION}.gateway or {TUNNEL_SECTION}.host is required in fabric mode"
                )
            gw_port = _port(section.get("port", DEFAULT_FABRIC_GATEWAY_PORT), f"{TUNNEL_SECTION}.port")
            gateway = f"[{gw_host}]:{gw_port}" if ":" in gw_host else f"{gw_host}:{gw_port}"
        for field_name in ("tls_ca", "tls_cert", "tls_key"):
            if not section.get(field_name):
                raise EngineRoleError(
                    f'pool config: {TUNNEL_SECTION}.{field_name} is required when backend is "fabric" '
                    '({"path": <local file>} or {"env": <VAR>})'
                )
        try:
            tls_ca = _secret(section["tls_ca"], f"pool config: {TUNNEL_SECTION}.tls_ca")
            tls_cert = _secret(section["tls_cert"], f"pool config: {TUNNEL_SECTION}.tls_cert")
            tls_key = _secret(section["tls_key"], f"pool config: {TUNNEL_SECTION}.tls_key")
            key = _secret(section["key"], f"pool config: {TUNNEL_SECTION}.key") if section.get("key") else None
            known = _secret(section["known_hosts"], f"pool config: {TUNNEL_SECTION}.known_hosts") \
                if section.get("known_hosts") else None
        except ValueError as error:
            raise EngineRoleError(str(error)) from None
        server_name = str(section.get("server_name") or "localhost").strip()
        if not server_name:
            raise EngineRoleError(f"pool config: {TUNNEL_SECTION}.server_name must be a non-empty string")
        run_id = str(section.get("run_id") or spec.get("run_prefix") or "default").strip()
        binary = str(section.get("binary") or DEFAULT_FABRIC_BINARY).strip()
        if not binary:
            raise EngineRoleError(f"pool config: {TUNNEL_SECTION}.binary must be a non-empty path")
        return EngineTunnel(
            user=str(section.get("user") or "yeto-fabric"),
            host=gw_host,
            port=gw_port,
            key=key,
            known_hosts=known,
            settle_s=_number(section, "settle_s", 5.0, TUNNEL_SECTION),
            retry_s=_number(section, "retry_s", 2.0, TUNNEL_SECTION, minimum=0.1),
            max_backoff_s=_number(section, "max_backoff_s", 60.0, TUNNEL_SECTION, minimum=0.1),
            ready_timeout_s=_number(section, "ready_timeout_s", 90.0, TUNNEL_SECTION, minimum=1.0),
            backend=TUNNEL_BACKEND_FABRIC,
            gateway=gateway,
            server_name=server_name,
            tls_ca=tls_ca,
            tls_cert=tls_cert,
            tls_key=tls_key,
            run_id=run_id,
            control_conns=_pos_int(section, "control_conns", DEFAULT_FABRIC_CONTROL_CONNS, TUNNEL_SECTION),
            bulk_conns=_pos_int(section, "bulk_conns", DEFAULT_FABRIC_BULK_CONNS, TUNNEL_SECTION),
            drain_timeout_s=_pos_int(section, "drain_timeout_s", DEFAULT_FABRIC_DRAIN_TIMEOUT_S, TUNNEL_SECTION),
            admin_port=_port(section.get("admin_port", DEFAULT_FABRIC_ADMIN_PORT), f"{TUNNEL_SECTION}.admin_port"),
            binary=binary,
        )

    if not section.get("key"):
        raise EngineRoleError(f'pool config: an engine pool needs {TUNNEL_SECTION}.key ({{"path": <local file>}} or '
                              '{"env": <VAR>}): the key each engine node logs in to the session host with, '
                              "for its two reverse forwards")
    user = section.get("user")
    if not user or not isinstance(user, str):
        raise EngineRoleError(f"pool config: {TUNNEL_SECTION}.user is required: a dedicated user of the session host "
                              "whose authorized_keys line allows the engine forwards only (restrict,port-forwarding,"
                              'permitlisten="127.0.0.1:<port>",...,command="/bin/false")')
    if docker_user and user == docker_user:
        raise EngineRoleError(f"pool config: {TUNNEL_SECTION}.user {user!r} is the user of the session host's docker "
                              f"host {docker!r}: that login runs docker, root of the sandbox host. Use a dedicated "
                              "tunnel user whose key allows the engine forwards only")
    address = section.get("host", address)
    if not address:
        raise EngineRoleError(f"pool config: {TUNNEL_SECTION}.host is required: the session host {host.host!r} has no "
                              "ssh:// docker_host to take it from")
    try:
        key = _secret(section["key"], f"pool config: {TUNNEL_SECTION}.key")
        known = _secret(section["known_hosts"], f"pool config: {TUNNEL_SECTION}.known_hosts") \
            if section.get("known_hosts") else None
    except ValueError as error:
        raise EngineRoleError(str(error)) from None
    return EngineTunnel(user=str(user), host=str(address),
                        port=_port(section.get("port", port), f"{TUNNEL_SECTION}.port"), key=key, known_hosts=known,
                        settle_s=_number(section, "settle_s", 5.0, TUNNEL_SECTION),
                        retry_s=_number(section, "retry_s", 2.0, TUNNEL_SECTION, minimum=0.1),
                        max_backoff_s=_number(section, "max_backoff_s", 60.0, TUNNEL_SECTION, minimum=0.1),
                        ready_timeout_s=_number(section, "ready_timeout_s", 90.0, TUNNEL_SECTION, minimum=1.0),
                        backend=TUNNEL_BACKEND_SSH)


def port_slots(cfg: Mapping[str, Any], target: int) -> int:
    """``engine_tunnel.port_slots`` (default 2 x ``target``: a lease-end replacement
    overlaps its predecessor)."""
    section = cfg.get(TUNNEL_SECTION) or {}
    value = section.get("port_slots", 2 * max(1, int(target))) if isinstance(section, Mapping) else 2 * int(target)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise EngineRoleError(f"pool config: {TUNNEL_SECTION}.port_slots must be a whole number >= 1, got {value!r}")
    return int(value)


def _offset(spec: Mapping[str, Any]) -> int:
    offset = spec.get("shard_offset") or 0
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise EngineRoleError(f"shard_offset must be a whole number >= 0, got {offset!r}")
    return int(offset)


def check_port_slots(
    spec: Mapping[str, Any],
    host: Any,
    slots: int,
    target: int,
    *,
    backend: str = TUNNEL_BACKEND_SSH,
) -> None:
    """``slots`` port slots for ``target`` engines fit ``session_host.engines.pool``
    after the spec's ``shard_offset``.

    In ``"fabric"`` mode, routing is dynamic by ``engine_id`` over ``yeto-fabric``,
    lifting the static ``2 * target`` SSH port-slot cap.
    """
    if backend == TUNNEL_BACKEND_FABRIC:
        _offset(spec)
        return
    if slots < target + 1:
        raise EngineRoleError(f"{TUNNEL_SECTION}.port_slots {slots} must be at least target + 1 = {target + 1} (one "
                              "slot per engine and one for a lease-end replacement that starts before its "
                              "predecessor goes; default 2 x target)")
    offset = _offset(spec)
    if host is None or host.pool is None:
        return
    if offset + slots > host.pool.size:
        lo, hi = host.pool.vllm_ports
        raise EngineRoleError(f"{slots} port slots ({TUNNEL_SECTION}.port_slots, default 2 x target: a lease-end "
                              f"replacement overlaps its predecessor) after shard_offset {offset} need {offset + slots} "
                              f"ports, but session_host.engines.pool has {host.pool.size} (vllm_ports {lo}-{hi}): widen "
                              f"both ranges, or set {TUNNEL_SECTION}.port_slots (at least target + 1 = {target + 1})")


def slot_cooldown_s(cfg: Mapping[str, Any], *, environ: Mapping[str, str] | None = None) -> float:
    section = cfg.get(TUNNEL_SECTION) or {}
    backend = tunnel_backend(cfg, environ=environ)
    default = 0.0 if backend == TUNNEL_BACKEND_FABRIC else DEFAULT_SLOT_COOLDOWN_S
    return _number(section if isinstance(section, Mapping) else {}, "slot_cooldown_s", default, TUNNEL_SECTION)


def host_sampler_id(spec: Mapping[str, Any]) -> str:
    """The session host's own ``sampler_id`` (its member records are the run end the
    engine pool reads); EngineRoleError for a placeholder or a missing one."""
    from yeto.rl.engine.engine_registry import _ID  # noqa: PLC0415

    value = spec.get("sampler_id")
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise EngineRoleError(f"the session host's spec must name its own sampler_id (a label of [A-Za-z0-9_.-], got "
                              f"{value!r}): the engine pool ends when that sampler leaves {FINISHED}")
    return value


def check_engine_ids(shard_base: str) -> None:
    """Every engine id the pool can give (``<shard_base>-<n>``) is a registry label."""
    from yeto.rl.engine.engine_registry import _ID  # noqa: PLC0415

    sample = f"{shard_base}-999999"
    if not _ID.fullmatch(sample):
        raise EngineRoleError(f"shard_base {shard_base!r} makes engine ids like {sample!r} that the session host's "
                              "registry refuses (a label of [A-Za-z0-9_.-], at most 63 characters)")


def scale_refusal(
    cfg: Mapping[str, Any],
    target: int,
    *,
    environ: Mapping[str, str] | None = None,
) -> str | None:
    """Why ``pool-scale`` to ``target`` is refused for an engine pool (None: allowed):
    in SSH mode the port slots the running pool has (``engine_tunnel.port_slots``,
    default 2 x the config's target) must keep one free slot for a lease-end
    replacement; in ``fabric`` mode routing is dynamic by ``engine_id`` and has no
    static port-slot ceiling."""
    if tunnel_backend(cfg, environ=environ) == TUNNEL_BACKEND_FABRIC:
        return None
    base = cfg.get("target", 1)
    slots = port_slots(cfg, base if isinstance(base, int) and not isinstance(base, bool) else 1)
    if target + 1 > slots:
        return (f"an engine pool with {slots} port slots runs at most {slots - 1} engines (one slot stays free for "
                f"a lease-end replacement): set {TUNNEL_SECTION}.port_slots >= {target + 1} (and widen "
                "session_host.engines.pool's ranges if needed), then restart the pool")
    return None


def slot_ports(spec: Mapping[str, Any], host: Any, slots: int) -> tuple[list[int], list[int]]:
    """The host ports of slots ``0..slots-1``: ``(vllm ports, agent ports)``."""
    offset = _offset(spec)
    return ([host.pool.vllm_ports[0] + offset + k for k in range(slots)],
            [host.pool.agent_ports[0] + offset + k for k in range(slots)])


def authorized_keys_options(ports: list[int]) -> str:
    """The options of the tunnel key's ``authorized_keys`` line on the session host:
    nothing but reverse forwards onto these loopback ports, no shell."""
    listen = ",".join(f'permitlisten="{LOOPBACK}:{port}"' for port in ports)
    return f'restrict,port-forwarding,{listen},command="/bin/false"'


# -- one engine shard ------------------------------------------------------------------------

@dataclass(frozen=True)
class EngineShard:
    """One engine of the pool: its id (the member's shard), and both forwards (the
    port on the session host, the port on the node)."""

    engine_id: str
    index: int
    host_vllm_port: int
    host_agent_port: int
    node_vllm_port: int
    node_agent_port: int
    backend: str = TUNNEL_BACKEND_SSH

    @property
    def vllm_url(self) -> str:
        return f"http://{LOOPBACK}:{self.host_vllm_port}"

    @property
    def agent_url(self) -> str:
        return f"http://{LOOPBACK}:{self.host_agent_port}"

    @property
    def forwards(self) -> list[str]:
        """The two ``-R`` specs (vLLM first), bound to the session host's loopback."""
        return [f"{LOOPBACK}:{self.host_vllm_port}:{LOOPBACK}:{self.node_vllm_port}",
                f"{LOOPBACK}:{self.host_agent_port}:{LOOPBACK}:{self.node_agent_port}"]

    @property
    def fabric_services(self) -> tuple[str, str]:
        """Allowlisted ``yeto-fabric agent --service`` entries: ``bulk`` vLLM and ``control`` engine-agent."""
        return (
            f"{FABRIC_VLLM_SERVICE}={LOOPBACK}:{self.node_vllm_port}:bulk",
            f"{FABRIC_AGENT_SERVICE}={LOOPBACK}:{self.node_agent_port}:control",
        )

    @property
    def fabric_routes(self) -> tuple[str, str]:
        """Dynamic ``yeto-fabric`` route targets addressed by ``engine_id``."""
        return (
            f"{self.engine_id}/{FABRIC_VLLM_SERVICE}:bulk:http",
            f"{self.engine_id}/{FABRIC_AGENT_SERVICE}:control:http",
        )

    @property
    def fabric_gateway_forwards(self) -> tuple[str, str]:
        """Loopback ``yeto-fabric gateway --forward`` specs for this engine shard."""
        vllm_route, agent_route = self.fabric_routes
        return (
            f"{LOOPBACK}:{self.host_vllm_port}={vllm_route}",
            f"{LOOPBACK}:{self.host_agent_port}={agent_route}",
        )


def node_vllm_port(spec: Mapping[str, Any]) -> int:
    """``engine.server.port`` of the spec (the vLLM server on the node), which must
    listen on the node's loopback (its dev-mode routes have no authentication)."""
    server = ((spec.get("engine") or {}).get("server") or {})
    bind = server.get("host", LOOPBACK)
    if bind != LOOPBACK:
        raise EngineRoleError(f"engine.server.host must be {LOOPBACK} on an engine node (got {bind!r}): vLLM's "
                              "dev-mode routes (/collective_rpc, /pause, /resume) have no authentication, and the "
                              "session host reaches the server through the node's reverse tunnel")
    return _port(server.get("port", DEFAULT_VLLM_PORT), "engine.server.port")


def engine_shard(
    spec: Mapping[str, Any],
    host: Any,
    shard: str,
    agent: EngineAgentConfig,
    slot: int,
    *,
    backend: str = TUNNEL_BACKEND_SSH,
) -> EngineShard:
    """The ports of member shard ``shard`` on port slot ``slot`` (:class:`EngineSlots`):
    the slot-th (after ``shard_offset``) of ``session_host.engines.pool``'s two ranges.

    In ``"fabric"`` mode, routing is keyed dynamically by ``engine_id`` rather than
    static ``sshd`` port slots, so ``slot`` may expand beyond ``host.pool.size``
    while keeping valid loopback gateway ports.
    """
    if host is None or host.pool is None:
        raise EngineRoleError("an engine pool's spec needs session_host.engines.pool (the host ports its engines "
                              "forward to); engines.static lists engines no pool supplies")
    if isinstance(slot, bool) or not isinstance(slot, int) or slot < 0:
        raise EngineRoleError(f"engine shard {shard!r}: port slot must be a whole number >= 0, got {slot!r}")
    index = slot + _offset(spec)
    if backend != TUNNEL_BACKEND_FABRIC and index >= host.pool.size:
        lo, hi = host.pool.vllm_ports
        raise EngineRoleError(f"engine shard {shard!r} (port slot {slot}, index {index}) has no port in "
                              f"session_host.engines.pool vllm_ports {lo}-{hi}")
    node_vllm = node_vllm_port(spec)
    if node_vllm == agent.port:
        raise EngineRoleError(f"{AGENT_SECTION}.port {agent.port} is the node's vLLM port (engine.server.port)")
    host_vllm = _port(host.pool.vllm_ports[0] + index, f"engine shard {shard!r} host vllm port")
    host_agent = _port(host.pool.agent_ports[0] + index, f"engine shard {shard!r} host agent port")
    return EngineShard(
        engine_id=str(shard),
        index=index,
        host_vllm_port=host_vllm,
        host_agent_port=host_agent,
        node_vllm_port=node_vllm,
        node_agent_port=agent.port,
        backend=backend,
    )


def tunnel_ssh_config(t: EngineTunnel) -> str:
    return "\n".join([
        f"Host {TUNNEL_ALIAS}", f"  HostName {t.host}", f"  User {t.user}", f"  Port {t.port}",
        "  IdentityFile /tunnel/key", "  IdentitiesOnly yes", "  BatchMode yes",
        f"  StrictHostKeyChecking {'yes' if t.known_hosts else 'accept-new'}",
        "  UserKnownHostsFile /tunnel/known_hosts", "  ExitOnForwardFailure yes",
        "  ServerAliveInterval 15", "  ServerAliveCountMax 3", ""])


@dataclass(frozen=True)
class TunnelSpec:
    """One isolated reverse-tunnel container of an engine node (data or control plane)."""

    role: TunnelKind
    plane: str
    container: str
    events: str
    host_events: str
    forward: str
    host_port: int
    node_port: int
    ssh_argv: list[str]
    run_argv: list[str]
    digest: str


def vllm_tunnel_ssh_argv(shard: EngineShard) -> list[str]:
    """The data-plane tunnel's ssh command: vLLM reverse forward only."""
    vllm, _agent = shard.forwards
    return ["ssh", "-N", "-F", "/tunnel/config", "-R", vllm, TUNNEL_ALIAS]


def agent_tunnel_ssh_argv(shard: EngineShard) -> list[str]:
    """The control-plane tunnel's ssh command: engine_agent reverse forward only."""
    _vllm, agent = shard.forwards
    return ["ssh", "-N", "-F", "/tunnel/config", "-R", agent, TUNNEL_ALIAS]


def _tunnel_meta(shard: EngineShard, kind: TunnelKind) -> tuple[str, str, str, str, int, int, list[str]]:
    vllm, agent = shard.forwards
    if kind == TUNNEL_ROLE_VLLM:
        return (VLLM_TUNNEL_CONTAINER, VLLM_TUNNEL_EVENTS, "vLLM data plane", vllm,
                shard.host_vllm_port, shard.node_vllm_port, vllm_tunnel_ssh_argv(shard))
    if kind == TUNNEL_ROLE_AGENT:
        return (AGENT_TUNNEL_CONTAINER, AGENT_TUNNEL_EVENTS, "engine agent control plane", agent,
                shard.host_agent_port, shard.node_agent_port, agent_tunnel_ssh_argv(shard))
    raise ValueError(f"unknown engine tunnel kind {kind!r} (expected {TUNNEL_ROLE_VLLM!r} or {TUNNEL_ROLE_AGENT!r})")


def tunnel_ssh_argv(shard: EngineShard, kind: TunnelKind) -> list[str]:
    """The ssh command for one engine tunnel plane (``"vllm"`` or ``"agent"``)."""
    return _tunnel_meta(shard, kind)[6]


def tunnel_run_argv(t: EngineTunnel, shard: EngineShard, *, kind: TunnelKind, nvme: str, yeto_dir: str,
                    image: str, python: str, engine: str = "docker", sudo: bool = True,
                    sudo_noninteractive: bool = False, security_opt: Sequence[str] = (),
                    labels: Mapping[str, str] | None = None,
                    tunnel_dir: str | None = None, events_dir: str | None = None) -> list[str]:
    """``<engine> run`` of one tunnel helper container (:mod:`yeto.launch.agentic_node_agent`
    ``tunnel``) for either the vLLM data plane (``kind="vllm"``) or the engine agent
    control plane (``kind="agent"``): host network, the tunnel key directory and the
    events directory only; no remote port probe (the tunnel key runs no command on the
    session host). :data:`TUNNEL_ROLE_LABEL` identifies the plane and
    :data:`TUNNEL_LABEL` holds an independent digest of this tunnel's command: a
    container with another digest is replaced without touching its sibling."""
    container, events, _plane, _fwd, _hp, _np, ssh_argv = _tunnel_meta(shard, kind)
    tdir = tunnel_dir if tunnel_dir is not None else f"{nvme}/engine-tunnel"
    edir = events_dir if events_dir is not None else f"{nvme}{NODE_DIR}/events"
    rest = ["-v", f"{yeto_dir}:/yeto:ro", "-v", f"{tdir}:/tunnel",
            "-v", f"{edir}:/events", "-e", "PYTHONPATH=/yeto", "--entrypoint", python, image,
            "-m", "yeto.launch.agentic_node_agent", "tunnel", "--events", events,
            "--settle-s", f"{t.settle_s:g}", "--retry-s", f"{t.retry_s:g}", "--max-backoff-s",
            f"{t.max_backoff_s:g}", "--remote-port-probe", "off", "--", *ssh_argv]
    digest = hashlib.sha256(shlex.join([shard.engine_id, kind, *rest]).encode()).hexdigest()[:16]
    prefix = (["sudo", "-n", engine] if sudo_noninteractive else ["sudo", engine]) if sudo else [engine]
    extra: list[str] = []
    for opt in security_opt:
        extra += ["--security-opt", opt]
    for key, value in sorted((labels or {}).items()):
        extra += ["--label", f"{key}={value}"]
    return [*prefix, "run", "-d", "--name", container, "--restart", "unless-stopped",
            "--network", "host", "--label", f"yeto.engine={shard.engine_id}",
            "--label", f"{TUNNEL_ROLE_LABEL}={kind}", "--label", f"{TUNNEL_LABEL}={digest}",
            *extra, *rest]


def tunnel_digest(argv: list[str]) -> str:
    """The :data:`TUNNEL_LABEL` value of a :func:`tunnel_run_argv`."""
    return next(a.partition("=")[2] for a in argv if a.startswith(f"{TUNNEL_LABEL}="))


def tunnel_role(argv: list[str]) -> str:
    """The :data:`TUNNEL_ROLE_LABEL` value of a :func:`tunnel_run_argv`."""
    return next(a.partition("=")[2] for a in argv if a.startswith(f"{TUNNEL_ROLE_LABEL}="))


def tunnel_specs(t: EngineTunnel, shard: EngineShard, *, nvme: str, yeto_dir: str, image: str,
                 python: str, engine: str = "docker", sudo: bool = True,
                 sudo_noninteractive: bool = False, security_opt: Sequence[str] = (),
                 labels: Mapping[str, str] | None = None,
                 tunnel_dir: str | None = None, events_dir: str | None = None) -> tuple[TunnelSpec, TunnelSpec]:
    """Both isolated tunnel specs for ``shard``: ``(vllm_spec, agent_spec)``."""
    edir = events_dir if events_dir is not None else f"{nvme}{NODE_DIR}/events"
    out: list[TunnelSpec] = []
    for kind in (TUNNEL_ROLE_VLLM, TUNNEL_ROLE_AGENT):
        container, events, plane, forward, host_port, node_port, ssh_argv = _tunnel_meta(shard, kind)
        run_argv = tunnel_run_argv(t, shard, kind=kind, nvme=nvme, yeto_dir=yeto_dir, image=image, python=python,
                                   engine=engine, sudo=sudo, sudo_noninteractive=sudo_noninteractive,
                                   security_opt=security_opt, labels=labels, tunnel_dir=tunnel_dir,
                                   events_dir=events_dir)
        rel_events = events.removeprefix("/events/")
        out.append(TunnelSpec(
            role=kind, plane=plane, container=container, events=events,
            host_events=f"{edir}/{rel_events}", forward=forward,
            host_port=host_port, node_port=node_port, ssh_argv=ssh_argv, run_argv=run_argv,
            digest=tunnel_digest(run_argv),
        ))
    return out[0], out[1]


@dataclass(frozen=True)
class FabricTunnelSpec:
    """Single ``yeto-fabric agent`` container plan with isolated ``bulk`` + ``control`` pools."""

    container: str
    events: str
    host_events: str
    gateway: str
    node_id: str
    vllm_service: str
    agent_service: str
    vllm_route: str
    agent_route: str
    control_conns: int
    bulk_conns: int
    admin_port: int
    drain_timeout_s: int
    agent_argv: list[str]
    run_argv: list[str]
    digest: str


def fabric_agent_argv(t: EngineTunnel, shard: EngineShard, *, run_id: str | None = None) -> list[str]:
    """Construct ``yeto-fabric agent`` argv with isolated ``bulk`` (vLLM) and ``control`` (engine-agent) pools."""
    from yeto.fabric_client import build_agent_cmd  # noqa: PLC0415

    return build_agent_cmd(
        t.binary,
        gateway=t.target,
        tls_ca="/fabric-tls/ca.pem",
        tls_cert="/fabric-tls/node.crt",
        tls_key="/fabric-tls/node.key",
        run_id=run_id or t.run_id or "default",
        node_id=shard.engine_id,
        services=shard.fabric_services,
        server_name=t.server_name,
        control_conns=t.control_conns,
        bulk_conns=t.bulk_conns,
        admin_listen=f"{LOOPBACK}:{t.admin_port}",
        drain_timeout_s=t.drain_timeout_s,
    )


def fabric_tunnel_run_argv(
    t: EngineTunnel,
    shard: EngineShard,
    *,
    nvme: str,
    image: str,
    run_id: str | None = None,
) -> list[str]:
    """``docker run`` for the single ``yeto-fabric agent`` container replacing dual OpenSSH tunnels."""
    agent_argv = fabric_agent_argv(t, shard, run_id=run_id)
    rest = [
        "-v", f"{nvme}/engine-tunnel/tls:/fabric-tls:ro",
        "-v", f"{nvme}{NODE_DIR}/events:/events",
        "--entrypoint", agent_argv[0],
        image,
        *agent_argv[1:],
    ]
    digest = hashlib.sha256(shlex.join([shard.engine_id, TUNNEL_BACKEND_FABRIC, *rest]).encode()).hexdigest()[:16]
    return [
        "sudo", "docker", "run", "-d",
        "--name", FABRIC_TUNNEL_CONTAINER,
        "--restart", "unless-stopped",
        "--network", "host",
        "--stop-timeout", str(t.drain_timeout_s),
        "--label", f"yeto.engine={shard.engine_id}",
        "--label", f"{TUNNEL_BACKEND_LABEL}={TUNNEL_BACKEND_FABRIC}",
        "--label", f"{TUNNEL_LABEL}={digest}",
        *rest,
    ]


def fabric_tunnel_spec(
    t: EngineTunnel,
    shard: EngineShard,
    *,
    nvme: str,
    image: str,
    run_id: str | None = None,
) -> FabricTunnelSpec:
    """Build the full ``yeto-fabric`` tunnel specification for one engine shard."""
    vllm_svc, agent_svc = shard.fabric_services
    vllm_route, agent_route = shard.fabric_routes
    agent_argv = fabric_agent_argv(t, shard, run_id=run_id)
    run_argv = fabric_tunnel_run_argv(t, shard, nvme=nvme, image=image, run_id=run_id)
    rel_events = FABRIC_TUNNEL_EVENTS.removeprefix("/events/")
    return FabricTunnelSpec(
        container=FABRIC_TUNNEL_CONTAINER,
        events=FABRIC_TUNNEL_EVENTS,
        host_events=f"{nvme}{NODE_DIR}/events/{rel_events}",
        gateway=t.target,
        node_id=shard.engine_id,
        vllm_service=vllm_svc,
        agent_service=agent_svc,
        vllm_route=vllm_route,
        agent_route=agent_route,
        control_conns=t.control_conns,
        bulk_conns=t.bulk_conns,
        admin_port=t.admin_port,
        drain_timeout_s=t.drain_timeout_s,
        agent_argv=agent_argv,
        run_argv=run_argv,
        digest=tunnel_digest(run_argv),
    )


def container_name(shard: str) -> str:
    return f"{ENGINE_CONTAINER_PREFIX}{shard}"


def tape_path(shard: str, *, node_dir: str = NODE_DIR) -> str:
    return f"{node_dir.rstrip('/')}/events-{shard}.jsonl"


def agent_exec_line(python: str, spec_path: str, *, store_uri: bool = True) -> str:
    """The container shell command that runs :mod:`yeto.rl.engine.engine_agent_entry`
    as PID 1 (cloud-agnostic; ``store_uri`` prepends ``STORE_URI_SHELL``)."""
    line = f"exec {shlex.quote(python)} -m yeto.rl.engine.engine_agent_entry --spec {shlex.quote(spec_path)}"
    if not store_uri:
        return line
    from yeto.node.store import STORE_URI_SHELL  # noqa: PLC0415

    return f"{STORE_URI_SHELL}; {line}"


def stop_engine_command(shard: str, *, container_cmd: str = "sudo docker", logs_dir: str,
                        grace_s: int = 30) -> str:
    """Deterministic shell command stopping ``yeto-engine-<shard>`` and both isolated
    tunnel containers (plus any legacy single-tunnel container). Never uses fuzzy
    process matching."""
    name = container_name(shard)
    tunnels = " ".join((*TUNNEL_CONTAINERS, TUNNEL_CONTAINER))
    q_logs = shlex.quote(logs_dir.rstrip("/"))
    return (f"mkdir -p {q_logs} >/dev/null 2>&1; "
            f"{container_cmd} stop -t {int(grace_s)} {name} >/dev/null 2>&1; "
            f"{container_cmd} logs --tail 500 {name} > {q_logs}/{name}.last.log 2>&1; "
            f"{container_cmd} rm -f {name} {tunnels} >/dev/null 2>&1; echo stopped")


def agent_spec(spec: Mapping[str, Any], shard: EngineShard, agent: EngineAgentConfig,
               *, node_dir: str = NODE_DIR) -> dict[str, Any]:
    """The engine agent's spec on the node: the member's sampler spec without
    ``session_host`` and ``agentic.setup`` (local paths stay on the launcher), its
    own tape, and ``engine_agent`` (id, port, the secret file on the node, the
    registration with the host ends of its forwards)."""
    from yeto.launch.agentic_setup import strip  # noqa: PLC0415

    base = node_dir.rstrip("/")
    out = strip(spec)
    out.pop("session_host", None)
    out.pop("continues_shard", None)  # an engine continues no shard (module doc)
    out.pop("handoff_wait_s", None)
    out.pop("predecessor_retired", None)
    out["event_tape"] = tape_path(shard.engine_id, node_dir=base)
    agent_section: dict[str, Any] = {
        **dict(agent.settings),
        "engine_id": shard.engine_id,
        "port": shard.node_agent_port,
        "secret": {"path": f"{base}/{shard.engine_id}.secret"},
        "register": {"vllm": shard.vllm_url, "agent": shard.agent_url,
                     "heartbeat_s": agent.heartbeat_s},
    }
    if agent.fast_cache is not None:
        agent_section["fast_cache"] = dict(agent.fast_cache)
    out["engine_agent"] = agent_section
    return out


def session_host_of(spec: Mapping[str, Any]) -> Any:
    from yeto.rl.engine.session_host import parse_session_host  # noqa: PLC0415

    host = parse_session_host(spec)
    if host is None:
        raise EngineRoleError("an engine pool's sampler spec must declare session_host (with engines.pool): the "
                              "engines it supplies serve that session host")
    return host


# -- checks and the dry run -------------------------------------------------------------------

def _member(cfg: Mapping[str, Any], pc: Any, i: int) -> Any:
    from yeto.launch.pool.island_pool import Member  # noqa: PLC0415

    return Member(pc.accounts[i % len(pc.accounts)], "<ticket>", f"{pc.shard_base}-{i}")


def check_route(cfg: Mapping[str, Any]) -> None:
    from yeto.launch.nc.provider import provider_kind  # noqa: PLC0415

    kind = provider_kind(cfg)
    provider = cfg.get("provider") if isinstance(cfg.get("provider"), Mapping) else {}
    explicit_node_runtime = cfg.get("node_runtime") is True or provider.get("node_runtime") is True
    if kind not in SUPPORTED_PROVIDERS or cfg.get("route", "ssh") != "ssh" \
            or cfg.get("sampler_route") not in (None, "docker") or explicit_node_runtime:
        raise EngineRoleError(f"an engine pool runs on the National Compute SSH + docker route or the own SSH "
                              f"container route only (provider {kind!r}, route {cfg.get('route', 'ssh')!r}, "
                              f"sampler_route {cfg.get('sampler_route')!r}); other providers are not supported yet")
    if kind == "ssh":
        runtime = str(provider.get("runtime") or "")
        if runtime != "container":
            raise EngineRoleError(f"an SSH engine pool requires provider.runtime 'container' (for the engine and "
                                  f"dual tunnel containers), got {runtime!r}")
        if provider.get("store"):
            raise EngineRoleError("an SSH engine pool cannot use a node-local provider.store: engine registrations "
                                  "must go to the shared run store (data_path 'r2' with r2_env_file)")
        if cfg.get("data_path", "r2") != "r2":
            raise EngineRoleError(f"an SSH engine pool requires data_path 'r2' (got {cfg.get('data_path')!r}): "
                                  "engine registrations and run end records live in the run store")


def check_engine_pool_spec(
    cfg: Mapping[str, Any],
    pc: Any,
    *,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Every member's spec as the engine pool renders it, checked: a session host with
    ``engines.pool`` this pool may supply (``check_session_host_static`` with the pool
    config), the port slots in its ranges, a port pair per start shard, the agent spec
    (the agent's own static check) and the engine it builds (no process). Returns
    member 0's spec."""
    from yeto.launch.nc import cli  # noqa: PLC0415
    from yeto.launch.nc.provider import provider_kind  # noqa: PLC0415
    from yeto.rl.engine.engine_agent_entry import check_agent_spec  # noqa: PLC0415
    from yeto.rl.engine.engine_sampler_entry import apply_rollout_quant, build_engine  # noqa: PLC0415
    from yeto.rl.engine.session_host import check_session_host_static  # noqa: PLC0415

    check_route(cfg)
    agent = agent_config(cfg)
    backend = tunnel_backend(cfg, environ=environ)
    slots = port_slots(cfg, pc.target)
    slot_cooldown_s(cfg, environ=environ)
    check_engine_ids(pc.shard_base)
    node_dir = NODE_DIR
    if provider_kind(cfg) == "ssh":
        from yeto.launch.ssh_sampler_pool import parse_config  # noqa: PLC0415

        try:
            conf = parse_config(dict(cfg))
        except ValueError as error:
            raise EngineRoleError(str(error)) from None
        node_dir = f"{conf.workdir}/engine"
    shards = [f"{pc.shard_base}-{i}" for i in range(pc.target)]
    first = None
    for i in range(max(1, pc.target)):
        member = _member(cfg, pc, i)
        spec = cli.render_spec(dict(cfg), member, shards)
        try:
            host = check_session_host_static(spec, pool_config=cfg)
            if host is None:
                session_host_of(spec)
            tunnel_config(cfg, spec, host, environ=environ)
            check_port_slots(spec, host, slots, pc.target, backend=backend)
            shard = engine_shard(spec, host, member.shard, agent, i, backend=backend)
            node = apply_rollout_quant(agent_spec(spec, shard, agent, node_dir=node_dir))
            check_agent_spec(node)
            if first is None:
                build_engine(node)  # engine section, server + options (no process)
                first = spec
        except (ValueError, RuntimeError) as error:
            raise EngineRoleError(f"member {i} (shard {member.shard}): {error}") from None
    host_sampler_id(json.loads(Path(str(cfg["spec"])).expanduser().read_text()))
    return first


def run_end_trainers(spec: Mapping[str, Any]) -> int | None:
    """How many trainer end records end the run: the spec's ``until_trainers_end``;
    None when it is not set (only the session host's FINISHED ends it: a fleet's
    first trainer to end must not stop the engines of the others)."""
    value = spec.get("until_trainers_end")
    return int(value) if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def dry_run_report(
    cfg: Mapping[str, Any],
    pc: Any,
    *,
    environ: Mapping[str, str] | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """``(lines, problems, notes)`` of an engine pool's ``pool --dry-run``: the session
    host, the role's rules, the port slots (or dynamic ``yeto-fabric`` routing by
    ``engine_id``), per start shard the engine tunnel and the engine agent, and how the
    pool ends."""
    lines: list[str] = []
    problems: list[str] = []
    notes: list[str] = []
    try:
        resolution = tunnel_backend_resolution(cfg, environ=environ, emit_log=False)
        spec = check_engine_pool_spec(cfg, pc, environ=environ)
        host = session_host_of(spec)
        agent = agent_config(cfg)
        tunnel = tunnel_config(cfg, spec, host, environ=environ)
        slots = port_slots(cfg, pc.target)
        raw = json.loads(Path(str(cfg["spec"])).expanduser().read_text())
    except (ValueError, TypeError, OSError, KeyError) as error:
        return lines, [f"engine pool: {type(error).__name__}: {error}"[:1500]], notes
    (vlo, vhi), (alo, ahi) = host.pool.vllm_ports, host.pool.agent_ports
    lines.append(f"engine pool: sampler spec {cfg['spec']} declares session_host (host {host.host!r}); this pool "
                 f"supplies its engines on host ports vllm {vlo}-{vhi} / agent {alo}-{ahi}")
    lines.append("engine role: replacing an engine node fences no shard, writes no handoff and no continues_shard, "
                 "and sweeps no sandbox; each engine agent registers in the run store "
                 "(sample-buffer/engine-members/) and the session host adds and takes out engines from there")
    if tunnel.is_fabric:
        lines.append(
            f"engine-tunnel backend: fabric ({FABRIC_TUNNEL_CONTAINER}, outbound mTLS + Yamux to {tunnel.target}, "
            f"isolated bulk={tunnel.bulk_conns} + control={tunnel.control_conns} pools, dynamic routing by "
            f"engine_id, slot_cooldown_s={slot_cooldown_s(cfg, environ=environ):g}, "
            f"graceful drain_timeout_s={tunnel.drain_timeout_s})"
        )
        for i, name in enumerate(f"{pc.shard_base}-{i}" for i in range(pc.target)):
            shard = engine_shard(spec, host, name, agent, i, backend=TUNNEL_BACKEND_FABRIC)
            vllm_svc, agent_svc = shard.fabric_services
            vllm_fwd, agent_fwd = shard.fabric_gateway_forwards
            lines.append(
                f"engine-tunnel {name} [fabric]: {FABRIC_TUNNEL_CONTAINER} -> gateway {tunnel.target} "
                f"(bulk {vllm_svc} [{vllm_fwd}], control {agent_svc} [{agent_fwd}], "
                f"admin {LOOPBACK}:{tunnel.admin_port}, drain {tunnel.drain_timeout_s}s): "
                f"{shlex.join(fabric_agent_argv(tunnel, shard))}"
            )
            lines.append(f"engine agent {name}: {container_name(name)} (engine_agent_entry, {LOOPBACK}:"
                         f"{shard.node_agent_port} on the node, vLLM {LOOPBACK}:{shard.node_vllm_port}), registers "
                         f"{shard.vllm_url} / {shard.agent_url}, beat {agent.heartbeat_s:g} s")
    else:
        vports, aports = slot_ports(spec, host, slots)
        lines.append(f"engine ports: {slots} port slots (vllm {vports[0]}-{vports[-1]} / agent {aports[0]}-{aports[-1]}"
                     f"): an engine takes the lowest slot no live member holds and keeps it across restarts; a lease-end "
                     "replacement takes a free slot while its predecessor still holds its own; shard numbers are not "
                     "ports (the ports never cap the orders)")
        for i, name in enumerate(f"{pc.shard_base}-{i}" for i in range(pc.target)):
            shard = engine_shard(spec, host, name, agent, i)
            vllm, ctrl = shard.forwards
            lines.append(f"engine-tunnel {name} [vllm]: -R {vllm} (vLLM data plane) "
                         f"to {tunnel.target}, {VLLM_TUNNEL_CONTAINER} (agentic_node_agent tunnel, key "
                         f"{tunnel.key.describe()}): {shlex.join(vllm_tunnel_ssh_argv(shard))}")
            lines.append(f"engine-tunnel {name} [agent]: -R {ctrl} (engine agent control plane) "
                         f"to {tunnel.target}, {AGENT_TUNNEL_CONTAINER} (agentic_node_agent tunnel, key "
                         f"{tunnel.key.describe()}): {shlex.join(agent_tunnel_ssh_argv(shard))}")
            lines.append(f"engine agent {name}: {container_name(name)} (engine_agent_entry, {LOOPBACK}:"
                         f"{shard.node_agent_port} on the node, vLLM {LOOPBACK}:{shard.node_vllm_port}), registers "
                         f"{shard.vllm_url} / {shard.agent_url}, beat {agent.heartbeat_s:g} s")
    if agent.fast_cache is not None:
        from yeto.rl.engine.weight_fast_cache import parse_fast_cache_config  # noqa: PLC0415

        fc = parse_fast_cache_config(agent.fast_cache)
        if fc is not None and fc.enabled:
            lines.append(
                f"engine fast-cache: mode={fc.mode}, shm_dir={fc.shm_dir}, max_shm_gib={fc.max_shm_gib:g}, "
                f"min_shm_free_gib={fc.min_shm_free_gib:g}, min_host_available_gib={fc.min_host_available_gib:g} "
                "(auto-falls back to local NVMe when guardrails are exceeded)"
            )
            notes.append(
                f"engine_agent.fast_cache is enabled (shm_dir {fc.shm_dir}, max_shm_gib {fc.max_shm_gib:g}, "
                f"min_shm_free_gib {fc.min_shm_free_gib:g}, min_host_available_gib {fc.min_host_available_gib:g}): "
                "default ROCm sampler containers mount /dev/shm at 64 GiB, so full 207 GB releases automatically "
                "fall back to local NVMe while partial-overlay slices or smaller releases stage in /dev/shm"
            )
    host_id = host_sampler_id(raw)
    trainers = run_end_trainers(raw)
    by_trainers = (f" or when {trainers} trainer(s) wrote their end record (sample-buffer/trainers-ended/, at "
                   "rl_run_end; the spec's until_trainers_end)") if trainers else \
        " (trainer end records alone end nothing: the spec sets no until_trainers_end)"
    lines.append(f"engine pool ends: when the session host {host_id} leaves {FINISHED} after the pool started (its "
                 f"member records under sample-buffer/members/{host_id}/; a not-run or handed-off leave ends "
                 f"nothing){by_trainers}, read every {RUN_END_POLL_S:g} s; then every node is drained (also on "
                 "pool-stop)")
    from os import environ as os_environ  # noqa: PLC0415

    env_map = os_environ if environ is None else environ
    if tunnel.is_fabric:
        checks: list[tuple[str, Any, bool]] = [
            ("engine_tunnel.tls_ca", tunnel.tls_ca, False),
            ("engine_agent.secret", agent.secret, True),
        ]
        first_id = f"{pc.shard_base}-0"
        checks.append(("engine_tunnel.tls_cert", tunnel.tls_cert_of(first_id), False))
        checks.append(("engine_tunnel.tls_key", tunnel.tls_key_of(first_id), True))
        for what, ref, private in checks:
            problem = None if ref is None else ref.problem(env_map, private=private)
            if problem is not None:
                problems.append(f"engine pool: {what}: {problem}")
        notes.append(
            f"engine_tunnel.backend=fabric: single {FABRIC_TUNNEL_CONTAINER} container per node replaces dual "
            "OpenSSH reverse tunnels; dynamic engine_id routing lifts the static 2*target port-slot cap and "
            "600 s sshd cooldown; set YETO_FABRIC_BACKEND=legacy to roll back immediately to ssh"
        )
    else:
        for what, ref, private in (("engine_tunnel.key", tunnel.key, True),
                                   ("engine_tunnel.known_hosts", tunnel.known_hosts, False),
                                   ("engine_agent.secret", agent.secret, True)):
            problem = None if ref is None else ref.problem(env_map, private=private)
            if problem is not None:
                problems.append(f"engine pool: {what}: {problem}")
        if resolution.forced_legacy:
            notes.append(resolution.log_line())
        if tunnel.known_hosts is None:
            notes.append("engine_tunnel.known_hosts is unset: the engine nodes accept the session host's key on first "
                         "use (StrictHostKeyChecking accept-new)")
        notes.append(f"the session host's authorized_keys line of the tunnel key (user {tunnel.user}, a dedicated user): "
                     f"{authorized_keys_options(vports + aports)} <tunnel public key>; its sshd GatewayPorts must not be "
                     f"yes (run_session_host.sh --tunnel-user {tunnel.user} checks it)")
        interval, count = RECOMMENDED_CLIENT_ALIVE
        notes.append(f"a freed port slot waits {slot_cooldown_s(cfg, environ=environ):g} s before reuse ({TUNNEL_SECTION}.slot_cooldown_s): "
                     "the session host's sshd keeps a lost node's reverse forwards until it sees the client gone; set "
                     f"ClientAliveInterval {interval} and ClientAliveCountMax {count} for user {tunnel.user} (Match User "
                     "block) so that takes about a minute, not TCP keepalive's two hours")
    if cfg.get("shard_limit") is not None:
        notes.append(f"shard_limit {cfg['shard_limit']} caps the shard numbers this engine pool ever orders (every "
                     "order, including each lease-end replacement, takes a new one): the pool stops ordering once "
                     "they are used; leave it unset unless that lifetime cap is meant")
    return lines, problems, notes


# -- the pool's ops ----------------------------------------------------------------------------

class SlotUnavailable(EngineRoleError):
    """No port slot is free now (all held, or the free ones still cooling down)."""

    def __init__(self, message: str, wait_s: float | None) -> None:
        super().__init__(message)
        self.wait_s = wait_s  # when a cooling slot frees (None: only when a member goes)


class EngineSlots:
    """The port slot of each engine shard (module doc). ``assign(shard, live)`` gives
    the shard the slot it holds, else the free slot released longest ago (never used
    first), forgetting the shards not in ``live`` (gone members); a slot released less
    than ``cooldown_s`` ago is not given out (the session host's sshd may still hold
    the reverse forwards of a node lost without a word). :class:`SlotUnavailable` when
    none is free. ``release(shard)`` frees a drained member's slot. The map lives in
    the pool's state (:meth:`doc` / :meth:`load`, the pool's ``ops_state``)."""

    def __init__(self, count: int, *, cooldown_s: float = 0.0, wall: Callable[[], float] = time.time,
                 emit: Callable[..., None] | None = None, dynamic: bool = False) -> None:
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise EngineRoleError(f"port slots must be a whole number >= 1, got {count!r}")
        self.count, self.cooldown_s, self.wall, self.emit = int(count), float(cooldown_s), wall, emit
        self.dynamic = bool(dynamic)
        self._lock = threading.Lock()
        self._slots: dict[str, int] = {}
        self._released: dict[int, float] = {}  # slot -> wall time it was freed

    def slot_of(self, shard: str) -> int | None:
        with self._lock:
            return self._slots.get(str(shard))

    def held(self) -> dict[str, int]:
        with self._lock:
            return dict(self._slots)

    def doc(self) -> dict[str, Any]:
        with self._lock:
            return {"count": self.count, "slots": dict(sorted(self._slots.items())),
                    "released": {str(k): v for k, v in sorted(self._released.items())}}

    def load(self, doc: Any) -> list[str]:
        """Take the map of a saved pool state; returns what was wrong with it (a slot held
        twice keeps its first shard by name, a slot out of range is dropped; an event each)."""
        problems: list[str] = []
        slots: dict[str, int] = {}
        released: dict[int, float] = {}
        if isinstance(doc, Mapping):
            for shard, slot in sorted((doc.get("slots") or {}).items()):
                if isinstance(slot, bool) or not isinstance(slot, int) or not 0 <= slot < self.count:
                    problems.append(f"engine shard {shard}: port slot {slot!r} is outside 0..{self.count - 1}")
                    continue
                holder = next((s for s, k in slots.items() if k == slot), None)
                if holder is not None:
                    problems.append(f"port slot {slot} is held by both {holder} and {shard}: {shard} gets a new "
                                    "slot at its next start")
                    continue
                slots[str(shard)] = slot
            for slot, at in (doc.get("released") or {}).items():
                try:
                    released[int(slot)] = float(at)
                except (TypeError, ValueError):
                    continue
        with self._lock:
            self._slots, self._released = slots, released
        for problem in problems:
            if self.emit is not None:
                self.emit("engine_slot_state_repaired", problem=problem[:300])
        return problems

    def release(self, shard: str) -> None:
        with self._lock:
            slot = self._slots.pop(str(shard), None)
            if slot is not None:
                self._released[slot] = self.wall()

    def assign(self, shard: str, live: list[str]) -> int:
        shard = str(shard)
        with self._lock:
            now = self.wall()
            keep = {str(s) for s in live} | {shard}
            for name in set(self._slots) - keep:
                self._released[self._slots.pop(name)] = now
            slot = self._slots.get(shard)
            if slot is not None:
                return slot
            held = set(self._slots.values())
            free = [k for k in range(self.count) if k not in held]
            ready = [k for k in free if now - self._released.get(k, float("-inf")) >= self.cooldown_s]
            if not ready:
                if self.dynamic:
                    slot = self.count
                    self.count += 1
                    self._slots[shard] = slot
                    return slot
                wait = min((self._released[k] + self.cooldown_s - now for k in free), default=None)
                raise SlotUnavailable(
                    f"no free port slot for engine shard {shard}: {len(held)} of {self.count} held by live members "
                    f"{sorted(self._slots)}" + (f", {len(free)} cooling down (engine_tunnel.slot_cooldown_s "
                                                f"{self.cooldown_s:g})" if free else ""), wait)
            slot = min(ready, key=lambda k: (self._released.get(k, float("-inf")), k))
            self._slots[shard] = slot
            self._released.pop(slot, None)
            return slot


class RunEndWatch:
    """``() -> why | None``: whether the run of an engine pool ended (module doc), from
    the run store (``store()``) at most every ``poll_s``. The session host's own
    records only (``sample-buffer/members/<host_sampler>/``): one that left
    ``FINISHED`` after ``started_at`` (wall clock of the pool's first start, kept in
    its state: an earlier run under the same prefix ends nothing), that is no
    ``not_run`` leave and was not stopped by a handoff request asked while it ran.
    With ``trainers`` (the spec's ``until_trainers_end``), also that many trainer end
    records written after ``started_at``. Each record is read on its
    own (a torn one is skipped, an event); a read that fails ends nothing.
    ``background``: the reads run on their own thread (the pool's tick never waits for
    the store; the answer comes at a later call). Once ended, always ended."""

    def __init__(self, store: Callable[[], Any], *, host_sampler: str, trainers: int | None = None,
                 started_at: float | None = None, poll_s: float = RUN_END_POLL_S,
                 clock: Callable[[], float] = time.monotonic, wall: Callable[[], float] = time.time,
                 emit: Callable[..., None] | None = None, background: bool = False) -> None:
        self.store, self.host_sampler, self.poll_s, self.clock = store, str(host_sampler), float(poll_s), clock
        self.trainers = None if not trainers else max(1, int(trainers))  # None: the host's FINISHED only
        self.started_at = wall() if started_at is None else float(started_at)
        self.emit, self.background = emit, background
        self.ended: str | None = None
        self._next: float | None = None
        self._busy = threading.Lock()
        self.failed_reads = 0
        self._torn: set[str] = set()

    def __call__(self) -> str | None:
        if self.ended is not None:
            return self.ended
        now = self.clock()
        if self._next is not None and now < self._next:
            return None
        if not self._busy.acquire(blocking=False):
            return None  # a background read still runs
        self._next = now + self.poll_s
        if self.background:
            threading.Thread(target=self._look, name="engine-run-end", daemon=True).start()
            return None
        self._look()
        return self.ended

    def _look(self) -> None:
        try:
            ended = self._read(self.store())
        except Exception as error:  # noqa: BLE001 - nothing known: nothing ends
            self.failed_reads += 1
            self._event("engine_run_end_unread", failures=self.failed_reads,
                        error=f"{type(error).__name__}: {error}"[:300], once=self.failed_reads % 10 != 1)
        else:
            self.failed_reads = 0
            if ended is not None:
                self.ended = ended
        finally:
            self._busy.release()

    def _event(self, name: str, *, once: bool = False, **fields: Any) -> None:
        if self.emit is not None and not once:
            try:
                self.emit(name, **fields)
            except Exception:  # noqa: BLE001 - an event never ends the watch
                pass

    def _records(self, store: Any, prefix: str) -> list[tuple[str, Any]]:
        from yeto.rl.engine.sampler_resume import _read_record  # noqa: PLC0415

        objects = getattr(store, "objects", None)
        if objects is not None:
            keys = sorted(k for k in objects.list(f"{prefix}/") if k.endswith(".json"))
        else:
            root = Path(store.root) / prefix
            keys = sorted(f"{prefix}/{p.name}" for p in root.glob("*.json")) if root.is_dir() else []
        out = []
        for key in keys:
            try:
                out.append((key, _read_record(store, key)))
            except ValueError as error:  # a torn record (JSON): skipped, the others count
                if key not in self._torn:
                    self._torn.add(key)
                    self._event("engine_run_end_record_unread", key=key, error=str(error)[:300])
        return out

    @staticmethod
    def _handed_off(handoff: Any, record: Mapping[str, Any], left_at: float) -> bool:
        """Whether the handoff request ``handoff`` stopped the incarnation of ``record``:
        not the stale request the incarnation took over at its join (its leave detail
        names it: ``stale_handoff``), and asked while it ran (after its join, before
        its leave). A stale request does not stop it: its FINISHED counts."""
        from yeto.rl.engine.sampler_resume import handoff_identity  # noqa: PLC0415

        if not isinstance(handoff, Mapping):
            return False
        detail = record.get("detail") if isinstance(record.get("detail"), Mapping) else {}
        stale = detail.get(STALE_HANDOFF_DETAIL)
        if isinstance(stale, (list, tuple)) and list(stale) == list(handoff_identity(handoff) or ()):
            return False
        try:
            asked = float(handoff.get("requested_at"))
        except (TypeError, ValueError):
            return True  # no time to judge it by: a successor may continue
        try:
            joined = float(record.get("joined_at"))
        except (TypeError, ValueError):
            joined = float("-inf")
        return joined <= asked <= left_at

    def _read(self, store: Any) -> str | None:
        from yeto.rl.engine.sampler_resume import MEMBERS_DIR, TRAINERS_ENDED_DIR, read_handoff  # noqa: PLC0415

        for key, record in self._records(store, f"{MEMBERS_DIR}/{self.host_sampler}"):
            if not isinstance(record, Mapping) or record.get("leave_reason") != FINISHED:
                continue
            try:
                left_at = float(record.get("left_at"))
            except (TypeError, ValueError):
                continue
            detail = record.get("detail") if isinstance(record.get("detail"), Mapping) else {}
            if left_at < self.started_at or detail.get("not_run"):
                continue  # an earlier run's record; an incarnation that did not run (handed off, ended shard)
            if self._handed_off(read_handoff(store, self.host_sampler), record, left_at):
                continue  # its shard was handed on: a successor continues
            return f"session host {self.host_sampler} finished ({key})"
        if self.trainers is None:
            return None
        ended = 0
        for _key, record in self._records(store, TRAINERS_ENDED_DIR):
            try:
                ended += isinstance(record, Mapping) and float(record.get("ended_at")) >= self.started_at
            except (TypeError, ValueError):
                continue
        if ended >= self.trainers:
            return f"{ended} trainer(s) ended (sample-buffer/trainers-ended/)"
        return None


class EngineRoleOps:
    """The ops of an engine pool over any pool ops (module doc): the work-contract ops
    are hidden (``getattr`` finds none, so the pool skips them), members start without
    the continuity fields of the shard they replace, each start takes the member's
    port slot (``slots``: :class:`EngineSlots`, also handed to the inner ops as
    ``engine_slots``; with ``slot_wait_s`` a start waits that long for a slot instead
    of failing), a drain frees the slot, the slot map rides in the pool's state
    (``ops_state`` / ``restore_ops_state``) with the run end's ``started_at`` (the
    pool's first start: a pool process restarted after the host finished still sees
    it), and ``run_ended()`` asks ``run_end`` (:class:`RunEndWatch`)."""

    def __init__(self, ops: Any, *, slots: EngineSlots | None = None,
                 run_end: Callable[[], str | None] | None = None, slot_wait_s: float = 0.0,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> None:
        self.__dict__.update(_ops=ops, slots=slots, _run_end=run_end, _slot_wait_s=float(slot_wait_s),
                             _sleep=sleep, _clock=clock)
        if slots is not None and hasattr(ops, "__dict__"):
            ops.engine_slots = slots

    def __getattr__(self, name: str) -> Any:
        if name in HIDDEN_OPS:
            raise AttributeError(f"an engine pool has no {name} (no buffer shard)")
        return getattr(self.__dict__["_ops"], name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self.__dict__["_ops"], name, value)

    @staticmethod
    def engine_member(member: Any) -> Any:
        """``member`` without what it would continue (a copy; the pool keeps its own)."""
        if dataclasses.is_dataclass(member) and not isinstance(member, type):
            return dataclasses.replace(member, replaces_shard=None, predecessor_lost=False,
                                       predecessor_retired=False)
        return member

    def _slot(self, member: Any, shards: list[str]) -> None:
        slots = self.__dict__["slots"]
        if slots is None:
            return
        clock, sleep = self.__dict__["_clock"], self.__dict__["_sleep"]
        deadline = clock() + self.__dict__["_slot_wait_s"]
        while True:
            try:
                slots.assign(member.shard, shards)
                return
            except SlotUnavailable as error:
                left = deadline - clock()
                if left <= 0:
                    raise
                sleep(min(left, 30.0, error.wait_s if error.wait_s is not None and error.wait_s > 0 else 30.0))

    def start(self, member: Any, shards: list[str]) -> None:
        self._slot(member, shards)
        return self.__dict__["_ops"].start(self.engine_member(member), shards)

    def restart(self, member: Any, shards: list[str]) -> None:
        self._slot(member, shards)
        return self.__dict__["_ops"].restart(self.engine_member(member), shards)

    def drain(self, member: Any) -> None:
        self.__dict__["_ops"].drain(member)
        slots = self.__dict__["slots"]
        if slots is not None and getattr(member, "shard", None):
            slots.release(member.shard)

    def run_ended(self) -> str | None:
        watch = self.__dict__["_run_end"]
        return None if watch is None else watch()

    def ops_state(self) -> dict[str, Any] | None:
        slots, watch = self.__dict__["slots"], self.__dict__["_run_end"]
        state: dict[str, Any] = {}
        if slots is not None:
            state["engine_slots"] = slots.doc()
        if isinstance(getattr(watch, "started_at", None), (int, float)):
            state["run_started_at"] = float(watch.started_at)  # kept across pool process restarts
        return state or None

    def restore_ops_state(self, doc: Any) -> None:
        if not isinstance(doc, Mapping):
            return
        slots, watch = self.__dict__["slots"], self.__dict__["_run_end"]
        if slots is not None and "engine_slots" in doc:
            slots.load(doc["engine_slots"])
        started = doc.get("run_started_at")
        if watch is not None and hasattr(watch, "started_at") and isinstance(started, (int, float)) \
                and not isinstance(started, bool):
            watch.started_at = float(started)  # the pool's first start, not this process's


def engine_probe(probe: Any) -> Any:
    """An engine agent that exited 0 was stopped: a crash to the pool (restarted in
    place), never a sampler that finished its data (which would stop the pool)."""
    if getattr(probe, "sampler", None) == "exited" and getattr(probe, "exit_code", None) == 0:
        return dataclasses.replace(probe, exit_code=STOPPED_EXIT)
    return probe


def _nc_ops_class() -> type:
    from yeto.launch.nc import cli  # noqa: PLC0415

    class NcEngineOps(cli.NcSshOps):
        """The National Compute SSH + docker route of an engine node: the engine tunnel
        and the engine agent instead of the engine sampler (module doc)."""

        engine_slots: EngineSlots | None = None

        def _start_sampler(self, lease: Any, m: Any, shards: list[str]) -> None:
            slots = self.engine_slots
            if slots is None:
                raise EngineRoleError("an engine pool's ops start without port slots (nc_engine_ops builds them)")
            slot = slots.slot_of(m.shard)
            start_engine_node(self.cfg, lease, m, shards, run=self._run,
                              slot=slots.assign(m.shard, shards) if slot is None else slot)

        def probe(self, m: Any) -> Any:
            from yeto.launch.nc import elastic, node_pool, ssh_sampler  # noqa: PLC0415
            from yeto.launch.pool import status as island_status  # noqa: PLC0415

            script = elastic.probe_script(container_name(m.shard), f"{ssh_sampler.NVME}{NODE_DIR}/events-{m.shard}*.jsonl",
                                          join_pattern=JOIN_EVENT, metrics_port=self.metrics_port)
            try:
                out = self._run(["ssh", "-n", "-T", "-o", "BatchMode=yes", "-o",
                                 f"ConnectTimeout={int(self.cfg.get('probe_connect_timeout_s', 20))}",
                                 node_pool.host_alias(m.ticket), script],
                                capture_output=True, text=True, timeout=float(self.cfg.get("probe_timeout_s", 90)),
                                check=False)
            except subprocess.TimeoutExpired:
                return island_status.Probe(node=island_status.PROBE_UNREACHABLE)
            return engine_probe(island_status.Probe.parse(out.stdout or "", out.returncode))

        def drain(self, m: Any) -> None:
            stop_engine_node(self.cfg, m, run=self._run)
            super().drain(m)

    return NcEngineOps


def wrap_engine_ops(cfg: Mapping[str, Any], inner: Any, *,
                    store: Callable[[], Any] | None = None) -> EngineRoleOps:
    """Wrap any provider's engine ops (:class:`NcEngineOps`, :class:`SshEngineOps`) in
    :class:`EngineRoleOps` with shared port slots (:class:`EngineSlots`) and run-end
    watching (:class:`RunEndWatch`), emitting events to the pool's event log."""
    from yeto.launch.nc import cli  # noqa: PLC0415
    from yeto.launch.pool import status as island_status  # noqa: PLC0415

    events = island_status.EventLog(path=cli.pool_events_path(dict(cfg)), run=cli.run_id(dict(cfg)),
                                    log=lambda line: None)

    def emit(event: str, **fields: Any) -> None:
        events(event, **fields)

    target = cfg.get("target", 1)
    target = target if isinstance(target, int) and not isinstance(target, bool) else 1
    backend = tunnel_backend(cfg)
    slots = EngineSlots(
        port_slots(cfg, target),
        cooldown_s=slot_cooldown_s(cfg),
        emit=emit,
        dynamic=(backend == TUNNEL_BACKEND_FABRIC),
    )
    run_end = None
    store_fn = store if store is not None else inner._fence_store  # noqa: SLF001
    try:
        raw = json.loads(Path(str(cfg["spec"])).expanduser().read_text())
        run_end = RunEndWatch(store_fn, host_sampler=host_sampler_id(raw),
                              trainers=run_end_trainers(raw), emit=emit, background=True)
    except (OSError, ValueError, TypeError, KeyError) as error:
        # the start checked the spec (check_sampler_spec); pool-stop of a pool whose spec moved
        # or broke since must still release its nodes: no run end, said in the event file
        emit("engine_run_end_off", spec=str(cfg.get("spec")),
             error=f"{type(error).__name__}: {error}"[:300])
    return EngineRoleOps(inner, slots=slots, run_end=run_end, slot_wait_s=SLOT_WAIT_S)


def nc_engine_ops(cfg: Mapping[str, Any], **kw: Any) -> EngineRoleOps:
    """The pool ops of an engine pool on the National Compute route: the port slots
    (kept in the pool's state), the run end read from the run store on its own thread,
    both with events in the pool's event file. A spec that cannot be read (moved or
    broken after the start) leaves the run end off (``engine_run_end_off``): the ops
    still drain and release the pool's nodes."""
    check_route(cfg)
    inner = _nc_ops_class()(dict(cfg), **kw)
    return wrap_engine_ops(cfg, inner)


# -- the node ----------------------------------------------------------------------------------

def start_engine_node(cfg: Mapping[str, Any], lease: Any, member: Any, shards: list[str], *, slot: int,
                      run: Callable[..., Any] = subprocess.run, clock: Callable[[], float] = time.monotonic,
                      sleep: Callable[[float], None] = time.sleep) -> str:
    """Start (or restart) one engine node on port slot ``slot``: code, agent spec and
    secret, the engine tunnel (replaced when its settings changed; waits for its ``up``
    event), then the agent container. Returns the agent container's name. A run prefix
    in ``protected_prefixes`` is refused, as for a sampler."""
    import os  # noqa: PLC0415

    from yeto.launch import agentic_setup  # noqa: PLC0415
    from yeto.launch.nc import cli, ssh_sampler  # noqa: PLC0415
    from yeto.node.store import RELEASE_SPREAD_KEY_ENV  # noqa: PLC0415

    prefix = str(cfg["run_prefix"]).strip("/")
    if prefix in frozenset(cfg.get("protected_prefixes", ())):
        raise ValueError(f"run prefix {prefix!r} is protected (a buffer in use)")
    agent = agent_config(cfg)
    spec = cli.render_spec(dict(cfg), EngineRoleOps.engine_member(member), shards)
    host = session_host_of(spec)
    tunnel = tunnel_config(cfg, spec, host)
    shard = engine_shard(spec, host, member.shard, agent, slot, backend=tunnel.backend)
    node_spec = agent_spec(spec, shard, agent)
    image = cli.pool_sampler_image(dict(cfg)) or cfg.get("image", ssh_sampler.IMAGE)
    python = ssh_sampler.python_for(image)
    alias = ssh_sampler.host_alias(lease.ticket)
    yeto_dir = ssh_sampler.upload_code(alias, run=run)
    node = agentic_setup.SshNode(alias, image, ssh_sampler.NVME, yeto_dir, python, lease.user, run=run)
    nvme_dir = f"{ssh_sampler.NVME}{NODE_DIR}"
    node.put(agent.secret.read(os.environ), f"{nvme_dir}/{shard.engine_id}.secret")
    node.put(json.dumps(node_spec, indent=1, sort_keys=True), f"{nvme_dir}/{shard.engine_id}.json", mode="644")
    start_engine_tunnels(node, tunnel, shard, image=image, python=python, clock=clock, sleep=sleep)
    env_on_node = f"/home/{lease.user}/.yeto-nc-r2.env"
    ssh_sampler.upload_file(alias, cfg["r2_env_file"], env_on_node, run=run)
    env = ssh_sampler.sampler_env(prefix)
    env[RELEASE_SPREAD_KEY_ENV] = f"{prefix}/{shard.engine_id}"
    name = container_name(shard.engine_id)
    command = ["bash", "-c", agent_exec_line(python, f"{NODE_DIR}/{shard.engine_id}.json")]
    argv = ssh_sampler.docker_run_argv(ssh_sampler.node_of(lease, image=image), name=name, command=command, env=env,
                                       yeto_dir=yeto_dir, env_file=env_on_node, detach=True)
    out = ssh_sampler.ssh(alias, f"sudo docker rm -f {name} >/dev/null 2>&1; {shlex.join(argv)}", run=run,
                          timeout=900)
    if out.returncode != 0:
        raise RuntimeError(f"docker run {name}: {(out.stderr or '')[-400:]}")
    return name


def _fabric_health_ok(node: Any, admin_port: int) -> tuple[bool, str]:
    """Query the local ``yeto-fabric agent`` ``/healthz`` endpoint on the node."""
    url = f"http://{LOOPBACK}:{admin_port}/healthz"
    out = node.sh(f"curl -fsS -m 5 {shlex.quote(url)} 2>&1", timeout=30)
    text = (out.stdout or "").strip()
    if out.returncode != 0:
        return False, text[-300:] or f"curl exit {out.returncode}"
    try:
        doc = json.loads(text) if text.startswith("{") else {}
    except ValueError:
        return True, text[-120:]
    if isinstance(doc, dict) and doc.get("draining"):
        return False, "draining"
    if isinstance(doc, dict) and doc.get("status") in ("ok", "ready", "healthy"):
        return True, "ok"
    return (not isinstance(doc, dict) or doc.get("ok", True) is not False), text[-120:]


def _append_fabric_tunnel_event(
    node: Any,
    host_events: str,
    *,
    engine_id: str,
    state: str,
    spec: FabricTunnelSpec,
    detail: str = "",
) -> None:
    record: dict[str, Any] = {
        "event": "rl_agentic_tunnel",
        "backend": TUNNEL_BACKEND_FABRIC,
        "engine_id": engine_id,
        "state": state,
        "gateway": spec.gateway,
        "channels": [
            {"plane": "vllm", "class": "bulk", "service": spec.vllm_service, "route": spec.vllm_route},
            {"plane": "agent", "class": "control", "service": spec.agent_service, "route": spec.agent_route},
        ],
    }
    if detail:
        record["detail"] = detail[:300]
    line = json.dumps(record, sort_keys=True)
    append_cmd = "printf '%s\\n' " + shlex.quote(line) + " >> " + shlex.quote(host_events)
    node.sh(f"sudo sh -c {shlex.quote(append_cmd)}", timeout=60)


def _start_fabric_tunnel(
    node: Any,
    t: EngineTunnel,
    shard: EngineShard,
    *,
    image: str,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
    environ: Mapping[str, str] | None = None,
) -> None:
    """Start or gracefully rotate the single ``yeto-fabric agent`` container for ``shard``."""
    import os  # noqa: PLC0415

    env_map = os.environ if environ is None else environ
    tls_dir = f"{node.nvme}/engine-tunnel/tls"
    node.sh(f"sudo mkdir -p {shlex.quote(tls_dir)} && sudo chmod 700 {shlex.quote(tls_dir)}", timeout=60)
    changed = node.put(t.tls_ca.read(env_map), f"{tls_dir}/ca.pem", mode="644")
    changed |= node.put(t.tls_cert_of(shard.engine_id).read(env_map), f"{tls_dir}/node.crt", mode="644")
    changed |= node.put(t.tls_key_of(shard.engine_id).read(env_map), f"{tls_dir}/node.key", mode="600")
    # Remove any legacy SSH tunnel containers so only the fabric agent serves this node.
    legacy = " ".join((*TUNNEL_CONTAINERS, TUNNEL_CONTAINER))
    node.sh(f"sudo docker rm -f {legacy} >/dev/null 2>&1 || true", timeout=120)
    events_dir = f"{node.nvme}{NODE_DIR}/events"
    node.sh(f"sudo mkdir -p {shlex.quote(events_dir)}", timeout=120)
    spec = fabric_tunnel_spec(t, shard, nvme=node.nvme, image=image)
    out = node.sh(
        f"sudo docker inspect -f '{{{{.State.Running}}}} {{{{index .Config.Labels \"yeto.engine\"}}}} "
        f"{{{{index .Config.Labels \"{TUNNEL_BACKEND_LABEL}\"}}}} "
        f"{{{{index .Config.Labels \"{TUNNEL_LABEL}\"}}}}' {spec.container} 2>/dev/null",
        timeout=120,
    )
    running = (out.stdout or "").split() == ["true", shard.engine_id, TUNNEL_BACKEND_FABRIC, spec.digest]
    if running and not changed:
        healthy, _ = _fabric_health_ok(node, spec.admin_port)
        if healthy:
            return
    else:
        drain_url = f"http://{LOOPBACK}:{spec.admin_port}/drain"
        # Graceful drain before replacing an existing fabric agent container (0 dropped in-flight streams).
        node.sh(
            f"curl -fsS -m 5 -X POST {shlex.quote(drain_url)} >/dev/null 2>&1 || true; "
            f"sudo docker stop -t {spec.drain_timeout_s} {spec.container} >/dev/null 2>&1 || true; "
            f"sudo docker rm -f {spec.container} >/dev/null 2>&1 || true",
            timeout=max(120, spec.drain_timeout_s + 60),
        )
        start_out = node.sh(shlex.join(spec.run_argv), timeout=300)
        if start_out.returncode != 0:
            raise RuntimeError(
                f"starting {spec.container} (fabric agent for {shard.engine_id}): "
                f"{(start_out.stderr or '').strip()[-300:]}"
            )
    deadline = clock() + t.ready_timeout_s
    last_detail = "no healthz response"
    while True:
        healthy, detail = _fabric_health_ok(node, spec.admin_port)
        if healthy:
            _append_fabric_tunnel_event(node, spec.host_events, engine_id=shard.engine_id, state="up", spec=spec)
            return
        last_detail = detail
        if clock() >= deadline:
            _append_fabric_tunnel_event(
                node, spec.host_events, engine_id=shard.engine_id, state="down", spec=spec, detail=last_detail
            )
            raise RuntimeError(
                f"engine fabric tunnel ({spec.container}) of {shard.engine_id} to gateway {spec.gateway} "
                f"did not become healthy: {last_detail}"
            )
        sleep(2.0)


def start_engine_tunnels(node: Any, t: EngineTunnel, shard: EngineShard, *, image: str, python: str,
                         clock: Callable[[], float], sleep: Callable[[float], None],
                         container_cmd: str = "sudo docker", mkdir_cmd: str = "sudo mkdir -p",
                         read_cmd: str = "sudo cat", engine: str = "docker", sudo: bool = True,
                         sudo_noninteractive: bool = False, security_opt: Sequence[str] = (),
                         labels: Mapping[str, str] | None = None,
                         tunnel_dir: str | None = None, events_dir: str | None = None) -> None:
    """Cloud-agnostic startup and readiness check for an engine node's reverse tunnel(s)
    (single ``yeto-fabric agent`` in fabric mode, or two isolated SSH reverse-tunnel containers)."""
    if t.is_fabric:
        _start_fabric_tunnel(node, t, shard, image=image, clock=clock, sleep=sleep)
        return
    import os  # noqa: PLC0415

    tdir = tunnel_dir if tunnel_dir is not None else f"{node.nvme}/engine-tunnel"
    edir = events_dir if events_dir is not None else f"{node.nvme}{NODE_DIR}/events"
    changed = node.put(t.key.read(os.environ), f"{tdir}/key")
    changed |= node.put(tunnel_ssh_config(t), f"{tdir}/config")
    if t.known_hosts is not None:
        changed |= node.put(t.known_hosts.read(os.environ), f"{tdir}/known_hosts", mode="644")
    # remove any legacy single-tunnel container from before the data/control plane split so it cannot hold
    # the reverse-forward ports on the session host
    node.sh(f"{container_cmd} rm -f {TUNNEL_CONTAINER} >/dev/null 2>&1 || true", timeout=120)
    node.sh(f"{mkdir_cmd} {shlex.quote(edir)}", timeout=120)
    specs = tunnel_specs(t, shard, nvme=node.nvme, yeto_dir=node.yeto_dir, image=image, python=python,
                         engine=engine, sudo=sudo, sudo_noninteractive=sudo_noninteractive,
                         security_opt=security_opt, labels=labels, tunnel_dir=tdir, events_dir=edir)
    pending: dict[str, tuple[TunnelSpec, int]] = {}
    for spec in specs:
        # each tunnel's forward and settings ride in its own digest label: a change to one plane replaces
        # only that plane's container without disturbing its sibling
        out = node.sh(
            f"{container_cmd} inspect -f '{{{{.State.Running}}}} {{{{index .Config.Labels \"yeto.engine\"}}}} "
            f"{{{{index .Config.Labels \"{TUNNEL_ROLE_LABEL}\"}}}} "
            f"{{{{index .Config.Labels \"{TUNNEL_LABEL}\"}}}}' {spec.container} 2>/dev/null",
            timeout=120,
        )
        running = (out.stdout or "").split() == ["true", shard.engine_id, spec.role, spec.digest]
        known = _tunnel_events(node, spec.host_events, read_cmd=read_cmd)
        seen = len(known)
        if running and not changed:
            # kept: ready only while its forward is up (the helper's last event), else wait for the next up
            if [e.get("state") for e in known][-1:] == ["up"]:
                continue
        else:
            out = node.sh(f"{container_cmd} rm -f {spec.container} >/dev/null 2>&1; {shlex.join(spec.run_argv)}",
                          timeout=300)
            if out.returncode != 0:
                raise RuntimeError(f"starting {spec.container} ({spec.plane}): {(out.stderr or '').strip()[-300:]}")
        pending[spec.role] = (spec, seen)
    if not pending:
        return
    deadline = clock() + t.ready_timeout_s
    last_downs: dict[str, list[dict[str, Any]]] = {}
    while pending:
        for role in list(pending):
            spec, seen = pending[role]
            fresh = _tunnel_events(node, spec.host_events, read_cmd=read_cmd)[seen:]
            states = [e.get("state") for e in fresh]
            if states and states[-1] == "up":
                del pending[role]
                last_downs.pop(role, None)
                continue
            downs = [e for e in fresh if e.get("state") in ("down", "port_busy")]
            last_downs[role] = downs
            if len(downs) >= 3:
                detail = str(downs[-1].get("stderr") or downs[-1].get("holder") or downs[-1].get("state") or "")[-300:]
                raise RuntimeError(
                    f"engine {spec.role} tunnel ({spec.plane}, {spec.container}) of {shard.engine_id} to {t.target} "
                    f"did not come up: {detail} (the tunnel key needs permitlisten {LOOPBACK}:{spec.host_port} on "
                    f"the session host, and that port free there)"
                )
        if not pending:
            return
        if clock() >= deadline:
            parts = []
            for role, (spec, _seen) in pending.items():
                downs = last_downs.get(role) or []
                detail = str(downs[-1].get("stderr") or downs[-1].get("holder")
                             or downs[-1].get("state") or "")[-300:] if downs else "no up event"
                parts.append(f"{spec.role} ({spec.plane}, {spec.container}, {LOOPBACK}:{spec.host_port}): {detail}")
            raise RuntimeError(
                f"engine tunnel of {shard.engine_id} to {t.target} did not come up: {'; '.join(parts)} "
                f"(the tunnel key needs permitlisten on the session host for the listed port(s), "
                f"and those port(s) free there)"
            )
        sleep(2.0)


def _start_tunnel(node: Any, t: EngineTunnel, shard: EngineShard, *, image: str, python: str,
                  clock: Callable[[], float], sleep: Callable[[float], None]) -> None:
    start_engine_tunnels(node, t, shard, image=image, python=python, clock=clock, sleep=sleep)


def _tunnel_events(node: Any, events: str, *, read_cmd: str = "sudo cat") -> list[dict[str, Any]]:
    """The tunnel helper's ``rl_agentic_tunnel`` events (a torn line is skipped)."""
    text = node.sh(f"{read_cmd} {shlex.quote(events)} 2>/dev/null", timeout=120).stdout or ""
    out = []
    for line in text.splitlines():
        if not line.startswith("{"):
            continue
        try:
            doc = json.loads(line)
        except ValueError:
            continue
        if isinstance(doc, dict) and doc.get("event") == "rl_agentic_tunnel":
            out.append(doc)
    return out


def stop_engine_node(
    cfg: Mapping[str, Any],
    member: Any,
    *,
    run: Callable[..., Any] = subprocess.run,
    environ: Mapping[str, str] | None = None,
) -> None:
    """Best effort before the node is released: stop the agent (SIGTERM: it writes its
    leave, the session host takes the engine out at once) and stop/drain the tunnel
    container(s). In ``fabric`` mode, triggers graceful ``/drain`` + ``docker stop``
    before removal so in-flight streams complete cleanly."""
    from yeto.launch.nc import node_pool, ssh_sampler  # noqa: PLC0415

    if not member.shard:
        return
    name = container_name(member.shard)
    if tunnel_backend(cfg, environ=environ) == TUNNEL_BACKEND_FABRIC:
        section = cfg.get(TUNNEL_SECTION) if isinstance(cfg.get(TUNNEL_SECTION), Mapping) else {}
        admin_port = int(section.get("admin_port", DEFAULT_FABRIC_ADMIN_PORT))
        drain_timeout = int(section.get("drain_timeout_s", DEFAULT_FABRIC_DRAIN_TIMEOUT_S))
        drain_url = f"http://{LOOPBACK}:{admin_port}/drain"
        tunnels = " ".join((FABRIC_TUNNEL_CONTAINER, *TUNNEL_CONTAINERS, TUNNEL_CONTAINER))
        command = (
            f"sudo docker stop -t 30 {name} >/dev/null 2>&1; sudo docker logs --tail 500 {name} "
            f"> {ssh_sampler.NVME}/logs/{name}.last.log 2>&1; "
            f"curl -fsS -m 5 -X POST {shlex.quote(drain_url)} >/dev/null 2>&1 || true; "
            f"sudo docker stop -t {drain_timeout} {FABRIC_TUNNEL_CONTAINER} >/dev/null 2>&1 || true; "
            f"sudo docker rm -f {name} {tunnels} >/dev/null 2>&1; echo stopped"
        )
        timeout = max(120, drain_timeout + 60)
    else:
        command = stop_engine_command(member.shard, container_cmd="sudo docker",
                                      logs_dir=f"{ssh_sampler.NVME}/logs", grace_s=30)
        timeout = 120
    try:
        run(["ssh", "-n", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", node_pool.host_alias(member.ticket),
             command], capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        pass
