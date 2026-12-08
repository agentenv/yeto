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
  sampler, and the engine tunnel: one helper container (``yeto-engine-tunnel``,
  ``--restart unless-stopped``) running :mod:`yeto.launch.agentic_node_agent`
  ``tunnel`` with two reverse forwards to the session host, both bound to the host's
  ``127.0.0.1`` only::

      ssh -N -R 127.0.0.1:<vllm port>:127.0.0.1:<engine.server.port>    (vLLM: the data plane)
             -R 127.0.0.1:<agent port>:127.0.0.1:<engine_agent.port>    (engine agent: the control plane)

  Shard ``<shard_base>-<k>`` takes the k-th port (plus the spec's ``shard_offset``) of
  ``session_host.engines.pool.vllm_ports`` and of ``agent_ports``, the rule of the
  records tunnel's port range (:func:`yeto.launch.agentic_setup._shard_port`); the
  pool orders no shard past the ranges (:func:`shard_limit`). vLLM's dev-mode routes
  and the agent's port must never be reachable from the sandboxes: the forwards bind
  the loopback address, and the session host's sshd must not force them onto every
  interface (``GatewayPorts yes``; ``scripts/session_host/run_session_host.sh``
  refuses that host);
* the agent registers its engine in the run store (:mod:`yeto.rl.engine.engine_registry`)
  with the host ends of its two forwards; the session host polls the records and
  adds / takes out engines. Nothing else of the run store is written for a member.

Pool config keys of the role (only with ``"role": "engine"``)::

    "role": "engine",
    "engine_tunnel": {"key": {"path": "<local key>"} | {"env": "<VAR>"},   # required
                      "known_hosts": {"path": ...} | {"env": ...},
                      "user": ..., "host": ..., "port": 22,   # default: the session host's ssh:// docker_host
                      "settle_s": 5, "retry_s": 2, "max_backoff_s": 60, "ready_timeout_s": 90},
    "engine_agent": {"secret": {"path": ...} | {"env": ...},               # required: the agents' shared key
                     "port": 18200,          # the agent's port on the node (127.0.0.1)
                     "heartbeat_s": 30,      # its registration beat
                     "settings": {...}}      # further engine_agent settings (poll_s, watchdog_*, ...)

``engine_agent.secret`` must hold the same key as the session host's
``session_host.engines.agent_secret``. The tunnel key needs a ``permitlisten`` for
every ``127.0.0.1:<port>`` of both ranges (one option per port) in the host's
``authorized_keys``.

Supported on the National Compute SSH + docker route (:class:`NcEngineOps`); other
providers and routes are refused for now.
"""

from __future__ import annotations

import dataclasses
import json
import shlex
import subprocess
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ROLE_KEY = "role"
SAMPLER_ROLE = "sampler"
ENGINE_ROLE = "engine"
ROLES = (SAMPLER_ROLE, ENGINE_ROLE)
TUNNEL_SECTION = "engine_tunnel"
AGENT_SECTION = "engine_agent"
ROLE_KEYS = frozenset({ROLE_KEY, TUNNEL_SECTION, AGENT_SECTION})  # pool config keys this module adds
TUNNEL_KEYS = frozenset({"key", "known_hosts", "user", "host", "port", "settle_s", "retry_s", "max_backoff_s",
                         "ready_timeout_s"})
AGENT_KEYS = frozenset({"secret", "port", "heartbeat_s", "settings"})
# settings the launcher writes itself (engine_agent_entry.agent_settings)
AGENT_OWN_SETTINGS = frozenset({"engine_id", "port", "secret", "host", "register"})
DEFAULT_NODE_AGENT_PORT = 18200
DEFAULT_VLLM_PORT = 30000  # yeto.rl.adapters.sampler_engines.server.ServerConfig.port
LOOPBACK = "127.0.0.1"
TUNNEL_ALIAS = "yeto-session-host"
TUNNEL_CONTAINER = "yeto-engine-tunnel"
ENGINE_CONTAINER_PREFIX = "yeto-engine-"
NODE_DIR = "/work/engine"  # container path (the node's <nvme>/work/engine)
TUNNEL_EVENTS = "/events/tunnel.jsonl"
JOIN_EVENT = "rl_engine_agent_start"  # yeto.rl.engine.engine_agent.START_EVENT: the engine started checked
# hidden from the pool (module doc): the work contract of a buffer shard
HIDDEN_OPS = frozenset({"fence", "fence_incarnation", "clear_stale_handoff", "write_leave", "exit_evidence",
                        "shard_ended", "request_drain", "drained", "cancel_drain", "reassert_drain", "pool_ended"})
STOPPED_EXIT = 143  # an agent that exited 0 (stopped) is restarted, never "the data ended"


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


@dataclass(frozen=True)
class EngineTunnel:
    """``engine_tunnel``: where the engine nodes' reverse forwards go (the session host)."""

    user: str
    host: str
    port: int
    key: Any  # agentic_setup.SecretRef
    known_hosts: Any  # agentic_setup.SecretRef | None
    settle_s: float
    retry_s: float
    max_backoff_s: float
    ready_timeout_s: float

    @property
    def target(self) -> str:
        return f"{self.user}@{self.host}:{self.port}"


@dataclass(frozen=True)
class EngineAgentConfig:
    """``engine_agent``: the agent every engine node runs."""

    secret: Any  # agentic_setup.SecretRef
    port: int
    heartbeat_s: float
    settings: Mapping[str, Any]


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
    try:
        secret = _secret(section["secret"], f"pool config: {AGENT_SECTION}.secret")
    except ValueError as error:
        raise EngineRoleError(str(error)) from None
    return EngineAgentConfig(secret=secret,
                             port=_port(section.get("port", DEFAULT_NODE_AGENT_PORT), f"{AGENT_SECTION}.port"),
                             heartbeat_s=_number(section, "heartbeat_s", 30.0, AGENT_SECTION, minimum=1.0),
                             settings=dict(settings))


def tunnel_config(cfg: Mapping[str, Any], spec: Mapping[str, Any], host: Any) -> EngineTunnel:
    """``engine_tunnel`` of ``cfg``; user, host and port default to the ``ssh://``
    docker host of the session host's sandbox host entry."""
    section = cfg.get(TUNNEL_SECTION)
    if not isinstance(section, Mapping) or not section.get("key"):
        raise EngineRoleError(f'pool config: an engine pool needs {TUNNEL_SECTION}.key ({{"path": <local file>}} or '
                              '{"env": <VAR>}): the key each engine node logs in to the session host with, '
                              "for its two reverse forwards")
    unknown = sorted(set(section) - TUNNEL_KEYS)
    if unknown:
        raise EngineRoleError(f"pool config: {TUNNEL_SECTION}: unknown keys {unknown} (known: {sorted(TUNNEL_KEYS)})")
    user, address, port = None, None, 22
    entry = None
    try:
        from yeto.rl.engine.session_host import resolve_host  # noqa: PLC0415

        entry = resolve_host(spec, host)
    except ValueError:
        entry = None  # the spec check names it
    docker = str(getattr(entry, "docker_host", "") or "")
    if docker.startswith("ssh://"):
        url = urlsplit(docker)
        user, address, port = url.username, url.hostname, url.port or 22
    user = section.get("user", user)
    address = section.get("host", address)
    if not user or not address:
        raise EngineRoleError(f"pool config: {TUNNEL_SECTION}.user and .host are required: the session host "
                              f"{host.host!r} has no ssh:// docker_host to take them from")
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
                        ready_timeout_s=_number(section, "ready_timeout_s", 90.0, TUNNEL_SECTION, minimum=1.0))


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


def engine_shard(spec: Mapping[str, Any], host: Any, shard: str, agent: EngineAgentConfig) -> EngineShard:
    """The ports of member shard ``shard`` (``<shard_base>-<k>``): the k-th (plus
    ``shard_offset``) of ``session_host.engines.pool``'s two ranges."""
    if host is None or host.pool is None:
        raise EngineRoleError("an engine pool's spec needs session_host.engines.pool (the host ports its engines "
                              "forward to); engines.static lists engines no pool supplies")
    tail = str(shard).rpartition("-")[2]
    if not tail.isdigit():
        raise EngineRoleError(f"engine shard {shard!r} does not end in -<index>")
    offset = spec.get("shard_offset") or 0
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise EngineRoleError(f"shard_offset must be a whole number >= 0, got {offset!r}")
    index = int(tail) + offset
    if index >= host.pool.size:
        lo, hi = host.pool.vllm_ports
        raise EngineRoleError(f"engine shard {shard!r} (index {index}) has no port in session_host.engines.pool "
                              f"vllm_ports {lo}-{hi}: widen both ranges to one port per engine shard")
    node_vllm = node_vllm_port(spec)
    if node_vllm == agent.port:
        raise EngineRoleError(f"{AGENT_SECTION}.port {agent.port} is the node's vLLM port (engine.server.port)")
    return EngineShard(engine_id=str(shard), index=index, host_vllm_port=host.pool.vllm_ports[0] + index,
                       host_agent_port=host.pool.agent_ports[0] + index, node_vllm_port=node_vllm,
                       node_agent_port=agent.port)


def tunnel_ssh_config(t: EngineTunnel) -> str:
    return "\n".join([
        f"Host {TUNNEL_ALIAS}", f"  HostName {t.host}", f"  User {t.user}", f"  Port {t.port}",
        "  IdentityFile /tunnel/key", "  IdentitiesOnly yes", "  BatchMode yes",
        f"  StrictHostKeyChecking {'yes' if t.known_hosts else 'accept-new'}",
        "  UserKnownHostsFile /tunnel/known_hosts", "  ExitOnForwardFailure yes",
        "  ServerAliveInterval 15", "  ServerAliveCountMax 3", ""])


def tunnel_ssh_argv(shard: EngineShard) -> list[str]:
    """The engine tunnel's ssh command: two reverse forwards (module doc)."""
    vllm, agent = shard.forwards
    return ["ssh", "-N", "-F", "/tunnel/config", "-R", vllm, "-R", agent, TUNNEL_ALIAS]


def tunnel_run_argv(t: EngineTunnel, shard: EngineShard, *, nvme: str, yeto_dir: str, image: str,
                    python: str) -> list[str]:
    """``docker run`` of the tunnel helper (:mod:`yeto.launch.agentic_node_agent` ``tunnel``):
    host network, the tunnel key directory and the events directory only."""
    return ["sudo", "docker", "run", "-d", "--name", TUNNEL_CONTAINER, "--restart", "unless-stopped",
            "--network", "host", "--label", f"yeto.engine={shard.engine_id}",
            "-v", f"{yeto_dir}:/yeto:ro", "-v", f"{nvme}/engine-tunnel:/tunnel",
            "-v", f"{nvme}{NODE_DIR}/events:/events", "-e", "PYTHONPATH=/yeto", "--entrypoint", python, image,
            "-m", "yeto.launch.agentic_node_agent", "tunnel", "--events", TUNNEL_EVENTS,
            "--settle-s", f"{t.settle_s:g}", "--retry-s", f"{t.retry_s:g}", "--max-backoff-s",
            f"{t.max_backoff_s:g}", "--", *tunnel_ssh_argv(shard)]


def container_name(shard: str) -> str:
    return f"{ENGINE_CONTAINER_PREFIX}{shard}"


def tape_path(shard: str) -> str:
    return f"{NODE_DIR}/events-{shard}.jsonl"


def agent_spec(spec: Mapping[str, Any], shard: EngineShard, agent: EngineAgentConfig) -> dict[str, Any]:
    """The engine agent's spec on the node: the member's sampler spec without
    ``session_host`` and ``agentic.setup`` (local paths stay on the launcher), its
    own tape, and ``engine_agent`` (id, port, the secret file on the node, the
    registration with the host ends of its forwards)."""
    from yeto.launch.agentic_setup import strip  # noqa: PLC0415

    out = strip(spec)
    out.pop("session_host", None)
    out.pop("continues_shard", None)  # an engine continues no shard (module doc)
    out.pop("handoff_wait_s", None)
    out.pop("predecessor_retired", None)
    out["event_tape"] = tape_path(shard.engine_id)
    out["engine_agent"] = {**dict(agent.settings), "engine_id": shard.engine_id, "port": shard.node_agent_port,
                           "secret": {"path": f"{NODE_DIR}/{shard.engine_id}.secret"},
                           "register": {"vllm": shard.vllm_url, "agent": shard.agent_url,
                                        "heartbeat_s": agent.heartbeat_s}}
    return out


def session_host_of(spec: Mapping[str, Any]) -> Any:
    from yeto.rl.engine.session_host import parse_session_host  # noqa: PLC0415

    host = parse_session_host(spec)
    if host is None:
        raise EngineRoleError("an engine pool's sampler spec must declare session_host (with engines.pool): the "
                              "engines it supplies serve that session host")
    return host


def shard_limit(cfg: Mapping[str, Any]) -> int | None:
    """How many shard indexes an engine pool can take: the ports of
    ``session_host.engines.pool`` less the spec's ``shard_offset`` (None: not an
    engine pool, or a spec that does not read; its own check names that)."""
    if not is_engine_pool(cfg):
        return None
    try:
        spec = json.loads(Path(str(cfg["spec"])).expanduser().read_text())
        host = session_host_of(spec)
    except (KeyError, OSError, ValueError):
        return None
    if host.pool is None:
        return None
    offset = spec.get("shard_offset") or 0
    return max(0, host.pool.size - (offset if isinstance(offset, int) and not isinstance(offset, bool) else 0))


# -- checks and the dry run -------------------------------------------------------------------

def _member(cfg: Mapping[str, Any], pc: Any, i: int) -> Any:
    from yeto.launch.pool.island_pool import Member  # noqa: PLC0415

    return Member(pc.accounts[i % len(pc.accounts)], "<ticket>", f"{pc.shard_base}-{i}")


def check_route(cfg: Mapping[str, Any]) -> None:
    from yeto.launch.nc.provider import provider_kind  # noqa: PLC0415

    kind = provider_kind(cfg)
    if kind != "nc" or cfg.get("route", "ssh") != "ssh" or cfg.get("sampler_route") not in (None, "docker") \
            or cfg.get("node_runtime"):
        raise EngineRoleError(f"an engine pool runs on the National Compute SSH + docker route only (provider "
                              f"{kind!r}, route {cfg.get('route', 'ssh')!r}, sampler_route "
                              f"{cfg.get('sampler_route')!r}); other providers are not supported yet")


def check_engine_pool_spec(cfg: Mapping[str, Any], pc: Any) -> dict[str, Any]:
    """Every member's spec as the engine pool renders it, checked: a session host with
    ``engines.pool`` this pool may supply (``check_session_host_static`` with the pool
    config), a port pair per start shard, the agent spec (the agent's own static
    check) and the engine it builds (no process). Returns member 0's spec."""
    from yeto.launch.nc import cli  # noqa: PLC0415
    from yeto.rl.engine.engine_agent_entry import check_agent_spec  # noqa: PLC0415
    from yeto.rl.engine.engine_sampler_entry import apply_rollout_quant, build_engine  # noqa: PLC0415
    from yeto.rl.engine.session_host import check_session_host_static  # noqa: PLC0415

    check_route(cfg)
    agent = agent_config(cfg)
    shards = [f"{pc.shard_base}-{i}" for i in range(pc.target)]
    first = None
    for i in range(max(1, pc.target)):
        member = _member(cfg, pc, i)
        spec = cli.render_spec(dict(cfg), member, shards)
        try:
            host = check_session_host_static(spec, pool_config=cfg)
            if host is None:
                session_host_of(spec)
            tunnel_config(cfg, spec, host)
            shard = engine_shard(spec, host, member.shard, agent)
            node = apply_rollout_quant(agent_spec(spec, shard, agent))
            check_agent_spec(node)
            if first is None:
                build_engine(node)  # engine section, server + options (no process)
                first = spec
        except ValueError as error:
            raise EngineRoleError(f"member {i} (shard {member.shard}): {error}") from None
    return first


def dry_run_report(cfg: Mapping[str, Any], pc: Any) -> tuple[list[str], list[str], list[str]]:
    """``(lines, problems, notes)`` of an engine pool's ``pool --dry-run``: the session
    host, the role's rules, and per start shard the engine tunnel (both ``-R``) and
    the engine agent."""
    lines: list[str] = []
    problems: list[str] = []
    notes: list[str] = []
    try:
        spec = check_engine_pool_spec(cfg, pc)
    except (ValueError, TypeError) as error:
        return lines, [f"engine pool: {error}"[:1500]], notes
    host = session_host_of(spec)
    agent = agent_config(cfg)
    tunnel = tunnel_config(cfg, spec, host)
    (vlo, vhi), (alo, ahi) = host.pool.vllm_ports, host.pool.agent_ports
    lines.append(f"engine pool: sampler spec {cfg['spec']} declares session_host (host {host.host!r}); this pool "
                 f"supplies its engines on host ports vllm {vlo}-{vhi} / agent {alo}-{ahi}")
    lines.append("engine role: replacing an engine node fences no shard, writes no handoff and no continues_shard, "
                 "and sweeps no sandbox; each engine agent registers in the run store "
                 "(sample-buffer/engine-members/) and the session host adds and takes out engines from there")
    shards = [f"{pc.shard_base}-{i}" for i in range(pc.target)]
    for name in shards:
        try:
            shard = engine_shard(spec, host, name, agent)
        except ValueError as error:
            problems.append(f"engine pool: {error}")
            continue
        vllm, ctrl = shard.forwards
        lines.append(f"engine-tunnel {name}: -R {vllm} (vLLM data plane) -R {ctrl} (engine agent control plane) "
                     f"to {tunnel.target}, {TUNNEL_CONTAINER} (agentic_node_agent tunnel, key "
                     f"{tunnel.key.describe()}): {shlex.join(tunnel_ssh_argv(shard))}")
        lines.append(f"engine agent {name}: {container_name(name)} (engine_agent_entry, {LOOPBACK}:"
                     f"{shard.node_agent_port} on the node, vLLM {LOOPBACK}:{shard.node_vllm_port}), registers "
                     f"{shard.vllm_url} / {shard.agent_url}, beat {agent.heartbeat_s:g} s")
    from os import environ  # noqa: PLC0415

    for what, ref, private in (("engine_tunnel.key", tunnel.key, True),
                               ("engine_tunnel.known_hosts", tunnel.known_hosts, False),
                               ("engine_agent.secret", agent.secret, True)):
        problem = None if ref is None else ref.problem(environ, private=private)
        if problem is not None:
            problems.append(f"engine pool: {what}: {problem}")
    if tunnel.known_hosts is None:
        notes.append("engine_tunnel.known_hosts is unset: the engine nodes accept the session host's key on first "
                     "use (StrictHostKeyChecking accept-new)")
    notes.append(f"the session host's authorized_keys line of the tunnel key needs a permitlisten option for every "
                 f"port of {LOOPBACK}:{vlo}-{vhi} and {LOOPBACK}:{alo}-{ahi}, and its sshd GatewayPorts must not "
                 "be yes")
    return lines, problems, notes


# -- the pool's ops ----------------------------------------------------------------------------

class EngineRoleOps:
    """The ops of an engine pool over any pool ops (module doc): the work-contract ops
    are hidden (``getattr`` finds none, so the pool skips them) and members start
    without the continuity fields of the shard they replace."""

    def __init__(self, ops: Any) -> None:
        self.__dict__["_ops"] = ops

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

    def start(self, member: Any, shards: list[str]) -> None:
        return self.__dict__["_ops"].start(self.engine_member(member), shards)

    def restart(self, member: Any, shards: list[str]) -> None:
        return self.__dict__["_ops"].restart(self.engine_member(member), shards)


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

        def _start_sampler(self, lease: Any, m: Any, shards: list[str]) -> None:
            start_engine_node(self.cfg, lease, m, shards, run=self._run)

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


def nc_engine_ops(cfg: Mapping[str, Any], **kw: Any) -> EngineRoleOps:
    """The pool ops of an engine pool on the National Compute route."""
    check_route(cfg)
    return EngineRoleOps(_nc_ops_class()(dict(cfg), **kw))


# -- the node ----------------------------------------------------------------------------------

def start_engine_node(cfg: Mapping[str, Any], lease: Any, member: Any, shards: list[str], *,
                      run: Callable[..., Any] = subprocess.run, clock: Callable[[], float] = time.monotonic,
                      sleep: Callable[[float], None] = time.sleep) -> str:
    """Start (or restart) one engine node: code, agent spec and secret, the engine
    tunnel (replaced when its settings changed; waits for its ``up`` event), then the
    agent container. Returns the agent container's name."""
    import os  # noqa: PLC0415

    from yeto.launch import agentic_setup  # noqa: PLC0415
    from yeto.launch.nc import cli, ssh_sampler  # noqa: PLC0415
    from yeto.node.store import RELEASE_SPREAD_KEY_ENV, STORE_URI_SHELL  # noqa: PLC0415

    prefix = str(cfg["run_prefix"]).strip("/")
    agent = agent_config(cfg)
    spec = cli.render_spec(dict(cfg), EngineRoleOps.engine_member(member), shards)
    host = session_host_of(spec)
    tunnel = tunnel_config(cfg, spec, host)
    shard = engine_shard(spec, host, member.shard, agent)
    node_spec = agent_spec(spec, shard, agent)
    image = cli.pool_sampler_image(dict(cfg)) or cfg.get("image", ssh_sampler.IMAGE)
    python = ssh_sampler.python_for(image)
    alias = ssh_sampler.host_alias(lease.ticket)
    yeto_dir = ssh_sampler.upload_code(alias, run=run)
    node = agentic_setup.SshNode(alias, image, ssh_sampler.NVME, yeto_dir, python, lease.user, run=run)
    nvme_dir = f"{ssh_sampler.NVME}{NODE_DIR}"
    node.put(agent.secret.read(os.environ), f"{nvme_dir}/{shard.engine_id}.secret")
    node.put(json.dumps(node_spec, indent=1, sort_keys=True), f"{nvme_dir}/{shard.engine_id}.json", mode="644")
    _start_tunnel(node, tunnel, shard, image=image, python=python, clock=clock, sleep=sleep)
    env_on_node = f"/home/{lease.user}/.yeto-nc-r2.env"
    ssh_sampler.upload_file(alias, cfg["r2_env_file"], env_on_node, run=run)
    env = ssh_sampler.sampler_env(prefix)
    env[RELEASE_SPREAD_KEY_ENV] = f"{prefix}/{shard.engine_id}"
    name = container_name(shard.engine_id)
    command = ["bash", "-c", f"{STORE_URI_SHELL}; exec {python} -m yeto.rl.engine.engine_agent_entry --spec "
                             f"{shlex.quote(f'{NODE_DIR}/{shard.engine_id}.json')}"]
    argv = ssh_sampler.docker_run_argv(ssh_sampler.node_of(lease, image=image), name=name, command=command, env=env,
                                       yeto_dir=yeto_dir, env_file=env_on_node, detach=True)
    out = ssh_sampler.ssh(alias, f"sudo docker rm -f {name} >/dev/null 2>&1; {shlex.join(argv)}", run=run,
                          timeout=900)
    if out.returncode != 0:
        raise RuntimeError(f"docker run {name}: {(out.stderr or '')[-400:]}")
    return name


def _start_tunnel(node: Any, t: EngineTunnel, shard: EngineShard, *, image: str, python: str,
                  clock: Callable[[], float], sleep: Callable[[float], None]) -> None:
    import os  # noqa: PLC0415

    tdir = f"{node.nvme}/engine-tunnel"
    changed = node.put(t.key.read(os.environ), f"{tdir}/key")
    changed |= node.put(tunnel_ssh_config(t), f"{tdir}/config")
    if t.known_hosts is not None:
        changed |= node.put(t.known_hosts.read(os.environ), f"{tdir}/known_hosts", mode="644")
    argv = tunnel_run_argv(t, shard, nvme=node.nvme, yeto_dir=node.yeto_dir, image=image, python=python)
    # the forwards are part of the container's command: another shard's (a reused node) replaces it
    want = shlex.join(argv)
    events = f"{node.nvme}{NODE_DIR}/events/tunnel.jsonl"
    out = node.sh(f"sudo docker inspect -f '{{{{.State.Running}}}} {{{{index .Config.Labels \"yeto.engine\"}}}}' "
                  f"{TUNNEL_CONTAINER} 2>/dev/null", timeout=120)
    running = (out.stdout or "").split() == ["true", shard.engine_id]
    if running and not changed:
        return
    before = node.sh(f"sudo mkdir -p {shlex.quote(os.path.dirname(events))}; sudo cat {shlex.quote(events)} "
                     "2>/dev/null | wc -l", timeout=120)
    try:
        seen = int((before.stdout or "0").split()[-1])
    except (ValueError, IndexError):
        seen = 0
    out = node.sh(f"sudo docker rm -f {TUNNEL_CONTAINER} >/dev/null 2>&1; {want}", timeout=300)
    if out.returncode != 0:
        raise RuntimeError(f"starting {TUNNEL_CONTAINER}: {(out.stderr or '').strip()[-300:]}")
    deadline = clock() + t.ready_timeout_s
    while True:
        text = node.sh(f"sudo cat {shlex.quote(events)} 2>/dev/null", timeout=120).stdout or ""
        fresh = [json.loads(line) for line in text.splitlines()[seen:] if line.startswith("{")]
        states = [e.get("state") for e in fresh if e.get("event") == "rl_agentic_tunnel"]
        if states and states[-1] == "up":
            return
        downs = [e for e in fresh if e.get("state") == "down"]
        if len(downs) >= 3 or clock() >= deadline:
            detail = str(downs[-1].get("stderr") or "")[-300:] if downs else "no up event"
            raise RuntimeError(f"engine tunnel of {shard.engine_id} to {t.target} did not come up: {detail} (the "
                               f"tunnel key needs permitlisten {LOOPBACK}:{shard.host_vllm_port} and "
                               f"{LOOPBACK}:{shard.host_agent_port} on the session host, and both ports free there)")
        sleep(2.0)


def stop_engine_node(cfg: Mapping[str, Any], member: Any, *, run: Callable[..., Any] = subprocess.run) -> None:
    """Best effort before the node is released: stop the agent (SIGTERM: it writes its
    leave, the session host takes the engine out at once) and the tunnel."""
    from yeto.launch.nc import node_pool, ssh_sampler  # noqa: PLC0415

    if not member.shard:
        return
    name = container_name(member.shard)
    command = (f"sudo docker stop -t 30 {name} >/dev/null 2>&1; sudo docker logs --tail 500 {name} "
               f"> {ssh_sampler.NVME}/logs/{name}.last.log 2>&1; sudo docker rm -f {name} {TUNNEL_CONTAINER} "
               ">/dev/null 2>&1; echo stopped")
    try:
        run(["ssh", "-n", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", node_pool.host_alias(member.ticket),
             command], capture_output=True, text=True, timeout=120, check=False)
    except subprocess.TimeoutExpired:
        pass
