"""The dispenser's sandbox gate: readiness filter and capacity-aware claims.

:class:`SandboxGate` is what :class:`yeto.rl.engine.store_dispense.StoreDispensedPrompts`
asks before a claim pass:

* ``view()``: the readiness manifest read once per scan (:class:`.ready.ReadyView`
  for this sampler's host). Not-ready tasks are not claimed; tasks whose
  validation failed are settled ``dropped`` with the reason; a task that
  becomes ready later is claimed at the next scan. The manifest is not in the
  dispenser plan, so every sampler keeps the same plan.
* ``free_groups()``: how many groups may start now, so a sampler claims only
  what it can run at once instead of holding leases while trials queue for a
  sandbox. The smaller of the process cap (``HARBOR_MAX_SANDBOXES`` through
  :mod:`yeto.rl.harness.harbor.capacity`, minus slots held) and the host's
  free room (``max_sandboxes`` of the host minus its running containers,
  every owner counted, probed at most every ``ttl_s``, minus the sandboxes
  claimed whose containers no probe has seen yet, for at most
  ``start_grace_s``), divided by the group size. ``None``: no limit known.

  With an owner (:mod:`.trial_labels`: run label, shard, incarnation) the
  probe classifies the running containers as ``ours`` (this run), ``stale``
  (this run and shard, an earlier incarnation: orphans of a killed sampler)
  and ``foreign``; stale ones are removed (:func:`.trial_labels.sweep_stale`)
  and not counted, and the breakdown is kept in :attr:`SandboxGate.last_probe`
  (logged when the host has no room, and on the ``rl_dispense_wait_capacity``
  event).
* ``sweep_stale()``: the same removal at sampler start (dispenser recover).
* ``sweep_shard(shard)``: remove every container of a predecessor shard this
  sampler continues (:func:`.trial_labels.sweep_shard`).

AgentENV gateway (``agentic.envs.agentenv_gateways``, :mod:`.agentenv_ops`): the
sampler names it in ``YETO_SANDBOX_HOST`` (``agentenv:<name>`` or the bare name),
or it is the only gateway and the provider is ``agentenv``. The view then reads
the manifest under host key ``agentenv:<name>`` and passes only the tasks
``ready_for_dispatch`` there (prepared, validated passed at the current digest and commit);
a task whose validation failed there is settled ``dropped``, and a task whose
staged copy under ``HARBOR_TASKS_DIR`` carries no ``prepare`` marker for these
images is held back. The room is the gateway entry's ``max_sandboxes`` (or unknown)
per sampler: that cap minus the microVMs this sampler's process holds on AgentENV
(live, being created, failed deletes still running:
:func:`yeto.rl.harness.harbor.agentenv_sandbox.held_count`) minus the sandboxes it
claimed that have not appeared yet (for at most ``start_grace_s``), so one sampler
never has more than ``max_sandboxes`` microVMs at once. It is not shared: the gateway
has no count across samplers, so two samplers on a gateway with ``max_sandboxes: 8``
may hold 16 together (give each its share). No docker probe. The manifest must be
readable when the gate is built (the sampler start fails otherwise). Docker hosts
are unchanged.

The manifest is read from the sampler's own store, or from the store the spec
names in ``sandbox_store`` (:func:`spec_sandbox_store`): the pools of an island
fleet write ``<run store>/trainer<k>`` while ``yeto sandbox prepare`` writes the
manifest once in the run store, so the fleet compile names the run store there
(:mod:`yeto.rl.fleet`). Without it nothing changes.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import time
from collections.abc import Callable, Collection, Mapping
from pathlib import Path
from typing import Any

from .agentenv_types import GATEWAY_HOST_PREFIX, STAGED_MARKER, gateway_host_key
from .docker import DockerError, DockerHost
from .envs import EnvsConfig, EnvsError, HostConfig, parse_envs
from .ready import ReadyView, read_manifest, validation_current
from .trial_labels import OWNER_KEYS, RUN_KEY, Owner, owner_from_env, sweep_shard, sweep_stale

logger = logging.getLogger(__name__)

HOST_ENV = "YETO_SANDBOX_HOST"
DEFAULT_TTL_S = 15.0
# how long a claimed sandbox counts as in flight while its container has not appeared
DEFAULT_START_GRACE_S = 300.0
# check_docker on an AgentENV gateway: control-plane reads before the start fails
GATEWAY_PROBE_ATTEMPTS = 3
GATEWAY_PROBE_PAUSE_S = 2.0
#: Sampler spec key: the store holding the readiness manifest when it is not the
#: sampler's own (a store path or URI; module doc). Only the manifest read moves there.
SANDBOX_STORE_KEY = "sandbox_store"


def spec_sandbox_store(spec: Mapping[str, Any]) -> str | None:
    """The spec's ``sandbox_store`` (None: the manifest is in the sampler's own store).
    Raises ValueError when it is set but not a non-empty string."""
    value = spec.get(SANDBOX_STORE_KEY)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{SANDBOX_STORE_KEY} must be a store path or URI (got {value!r})")
    return value.strip()


def ready_rule() -> Callable[..., bool]:
    """The dispatch rule of a gateway's tasks (:func:`.ready.ready_for_dispatch`)."""
    from .ready import ready_for_dispatch  # noqa: PLC0415

    return ready_for_dispatch


class GatewayView:
    """:class:`.ready.ReadyView`'s interface for a sampler on an AgentENV gateway: a task is
    ``ready`` when ``ready_for_dispatch`` passes it under ``host`` (``agentenv:<name>``),
    ``failed`` when its validation there failed (for its current images and commit), else
    ``pending`` (:meth:`pending_reason` says why). Other hosts of the manifest do not count."""

    def __init__(self, doc: Mapping[str, Any] | None, host: str,
                 ready: Callable[..., bool] | None = None, tasks_dir: str | os.PathLike[str] | None = None) -> None:
        self.doc, self.host = doc, host
        self._ready = ready or ready_rule()
        # the sampler's staged copies (HARBOR_TASKS_DIR): a task whose copy prepare did not
        # write for these images and this commit (no marker, other digest or commit) is not dispensed
        self.tasks_dir = None if tasks_dir is None else Path(tasks_dir)
        self._cache: dict[str, tuple[str, str | None, bool]] = {}

    def _entry(self, task_id: str) -> Mapping[str, Any]:
        return ((((self.doc or {}).get("tasks") or {}).get(task_id) or {}).get("hosts") or {}).get(self.host) or {}

    def classify(self, task_id: str | None) -> tuple[str, str | None, bool]:
        if task_id is None or self.doc is None:
            return "pending", None, False
        hit = self._cache.get(task_id)
        if hit is not None:
            return hit
        entry = self._entry(task_id)
        v = entry.get("validation") or {}
        result: tuple[str, str | None, bool]
        if v.get("passed") is False and validation_current(entry):
            result = ("failed", f"validate_failed: {self.host}:{v.get('reason') or 'failed'}", False)
        elif self._passes(task_id):
            result = ("ready", None, True)
        else:
            result = ("pending", None, False)
        self._cache[task_id] = result
        return result

    def _passes(self, task_id: str) -> bool:
        staged = self._staged(task_id)
        if staged is None:
            return self._ready(self.doc, self.host, task_id)
        digest, commit = staged
        if commit is None:  # a marker written before markers kept the commit: its digest only
            return self._ready(self.doc, self.host, task_id, staged_digest=digest)
        return self._ready(self.doc, self.host, task_id, staged_digest=digest, staged_commit=commit)

    def _marker(self, task_id: str) -> Mapping[str, Any] | None:
        try:
            marker = json.loads((self.tasks_dir / task_id / STAGED_MARKER).read_text())  # type: ignore[operator]
        except (OSError, ValueError):
            return None
        return marker if isinstance(marker, Mapping) else None

    def _staged(self, task_id: str) -> tuple[str, str | None] | None:
        """``(digest, commit)`` of the staged copy's marker for this gateway (None without
        a tasks dir; digest "" matches nothing when the copy was never prepared here)."""
        if self.tasks_dir is None:
            return None
        marker = self._marker(task_id)
        if marker is None or marker.get("host") != self.host:
            return "", None
        commit = marker.get("commit")
        return str(marker.get("digest") or ""), (None if commit is None and "commit" not in marker
                                                  else str(commit or ""))

    def manifest_hosts(self) -> list[str]:
        """Every host key the manifest names (another gateway name shows up here)."""
        hosts: set[str] = set()
        for task in ((self.doc or {}).get("tasks") or {}).values():
            hosts.update((task or {}).get("hosts") or {})
        return sorted(hosts)

    def pending_reason(self, task_id: str | None) -> str:
        """Why a task is not ``ready`` here, as ``code: detail`` (the dispenser's
        no-ready-task alert): ``manifest_unreadable``, ``not_in_manifest``,
        ``gateway_not_in_manifest`` (prepared under another host key: a gateway renamed in
        the envs config), ``prepare_error``, ``not_prepared``, ``not_validated``,
        ``validation_stale`` (judged other images or another commit), ``marker_missing``
        (the staged copy has no ``.yeto-warmup.json``), ``marker_other_gateway``,
        ``digest_mismatch``, ``commit_mismatch``, or ``failed`` / ``ready``."""
        state = self.classify(task_id)[0]
        if state != "pending":
            return state
        if self.doc is None:
            return "manifest_unreadable"
        task = ((self.doc.get("tasks") or {}).get(task_id) or {}) if task_id is not None else {}
        if not task:
            return "not_in_manifest"
        entry = self._entry(str(task_id))
        if not entry:
            return f"gateway_not_in_manifest: {self.host} not among {sorted((task.get('hosts') or {}))}"
        if entry.get("error") or entry.get("infra_error"):
            return f"prepare_error: {str(entry.get('error') or entry.get('infra_error'))[:200]}"
        if not entry.get("prepared"):
            return "not_prepared"
        v = entry.get("validation") or {}
        if v and not validation_current(entry):
            return "validation_stale"
        if v.get("passed") is not True:
            return "not_validated"
        if self.tasks_dir is not None:
            marker = self._marker(str(task_id))
            if marker is None:
                return f"marker_missing: {self.tasks_dir / str(task_id) / STAGED_MARKER}"
            if marker.get("host") != self.host:
                return f"marker_other_gateway: {marker.get('host')} (this sampler: {self.host})"
            if str(marker.get("digest") or "") != str(entry.get("digest") or ""):
                return "digest_mismatch"
            if "commit" in marker and marker.get("commit") != entry.get("commit"):
                return "commit_mismatch"
        return "not_ready"


class SandboxGate:
    def __init__(self, objects: Any, cfg: EnvsConfig, *, host: HostConfig | None, group_size: int,
                 provider: str | None = None, docker: DockerHost | None = None,
                 limits: Any = None, ttl_s: float = DEFAULT_TTL_S,
                 clock: Callable[[], float] = time.monotonic, owner: Owner | None = None,
                 start_grace_s: float = DEFAULT_START_GRACE_S, gateway: Any = None,
                 gateway_probe: Callable[[], Any] | None = None,
                 environ: Mapping[str, str] | None = None) -> None:
        self.objects, self.cfg, self.host = objects, cfg, host
        self.gateway = gateway  # an AgentENV gateway entry: host is None, no docker
        self.gateway_probe = gateway_probe  # check_docker's gateway call (None: the process client)
        self.environ = environ  # the sampler's environment (None: os.environ)
        self.group_size = max(1, int(group_size))
        self.provider = provider
        self.docker = docker
        self._limits = limits
        self.ttl_s = float(ttl_s)
        self.clock = clock
        self._probe: tuple[float, int | None] | None = None
        self.owner = owner
        self.last_probe: dict[str, Any] = {}
        # claimed sandboxes whose containers no probe has seen yet: [claimed_at, count], oldest first
        self.start_grace_s = float(start_grace_s)
        self._in_flight: list[list[float]] = []
        self._seen: int | None = None

    @property
    def host_name(self) -> str | None:
        if self.gateway is not None:
            return gateway_host_key(self.gateway.name)
        return None if self.host is None else self.host.name

    def view(self) -> ReadyView | GatewayView:
        try:
            doc = read_manifest(self.objects, self.cfg.ready_key)
        except Exception as error:  # noqa: BLE001 - an unreadable manifest dispenses nothing this scan
            logger.warning("sandbox gate: manifest read failed: %r", error)
            doc = None
        if self.gateway is not None:
            env = os.environ if self.environ is None else self.environ
            return GatewayView(doc, gateway_host_key(self.gateway.name), tasks_dir=env.get("HARBOR_TASKS_DIR"))
        return ReadyView(doc, host=self.host_name, require_validation=self.cfg.require_validation,
                         affinity=self.cfg.affinity)

    def _process_free(self) -> int | None:
        if not self.provider:
            return None
        limits = self._limits
        if limits is None:
            from yeto.rl.harness.harbor.capacity import process_limits  # noqa: PLC0415

            limits = process_limits()
        slots = limits.slots(self.provider)
        return None if slots is None else max(0, slots.limit - slots.held)

    def _gateway_held(self) -> int:
        """MicroVMs this sampler's process holds on AgentENV (module doc)."""
        from yeto.rl.harness.harbor.agentenv_sandbox import held_count  # noqa: PLC0415

        return held_count()

    def _host_free(self) -> int | None:
        if self.gateway is not None:  # per sampler: its cap minus what this process holds and claimed
            cap = getattr(self.gateway, "max_sandboxes", None)
            if cap is None:
                return None
            held = self._gateway_held()
            pending = self._settle_in_flight(self.clock(), seen=held)
            free = max(0, int(cap) - held - pending)
            self.last_probe = {"gateway_held": held, "in_flight": pending, "free": free}
            return free
        if self.host is None or self.host.max_sandboxes is None or self.docker is None:
            return None
        now = self.clock()
        if self._probe is not None and now - self._probe[0] < self.ttl_s:
            return self._probe[1]
        try:
            running = self._count()
            pending = self._settle_in_flight(now)
            free: int | None = max(0, int(self.host.max_sandboxes) - running - pending)
            if pending:
                self.last_probe["in_flight"] = pending
        except Exception as error:  # noqa: BLE001 - unknown room: claim nothing until the probe answers
            logger.warning("sandbox gate: container count on %s failed: %r", self.host.name, error)
            free = 0
        self.last_probe["free"] = free
        if free == 0:
            logger.warning("sandbox gate: no room on %s (max_sandboxes=%s): %s", self.host.name,
                           self.host.max_sandboxes, self.last_probe)
        self._probe = (now, free)
        return free

    def _settle_in_flight(self, now: float, seen: int | None = None) -> int:
        """Sandboxes claimed but not running yet. Containers that appeared since the
        last probe (this shard's, or the host's without an owner; on a gateway, the
        microVMs this process holds) retire the oldest claims first; a claim older than
        ``start_grace_s`` stops counting (its trial never started or already ended), so
        nothing holds room forever."""
        if seen is None:
            seen = int(self.last_probe.get("shard", self.last_probe.get("host_running", 0)))
        started = 0 if self._seen is None else max(0, seen - self._seen)
        self._seen = seen
        kept: list[list[float]] = []
        for at, n in self._in_flight:
            if now - at >= self.start_grace_s:
                continue
            used = min(started, int(n))
            started -= used
            if n - used > 0:
                kept.append([at, n - used])
        self._in_flight = kept
        return int(sum(n for _, n in kept))

    def _count(self) -> int:
        """Running containers on the host, this shard's stale incarnations removed first."""
        owner = self.owner
        if owner is None or not hasattr(self.docker, "labelled_containers"):
            n = int(self.docker.count_running())
            self.last_probe = {"host_running": n}
            return n
        rows = self.docker.labelled_containers(OWNER_KEYS)
        stale = sum(1 for r in rows if owner.is_stale(r["labels"]))
        removed = 0
        if stale:
            try:
                removed = sweep_stale(self.docker, owner)
            except Exception as error:  # noqa: BLE001 - counted as running; retried at the next probe
                logger.warning("sandbox gate: stale sweep on %s failed: %r", self.host.name, error)
        ours = sum(1 for r in rows if r["labels"].get(RUN_KEY) == owner.run)
        shard = sum(1 for r in rows if r["labels"].get(RUN_KEY) == owner.run
                    and r["labels"].get("ai.yeto.shard") == owner.shard and not owner.is_stale(r["labels"]))
        running = len(rows) - min(removed, stale)
        self.last_probe = {"host_running": len(rows), "ours": ours, "shard": shard, "stale": stale,
                           "removed": removed, "foreign": len(rows) - ours}
        return running

    def sweep_stale(self, *, exclude_ids: Collection[str] = (),
                    exclude_projects: Collection[str] = ()) -> int:
        """Remove this shard's trial containers of earlier incarnations (sampler start)."""
        if self.docker is None or self.owner is None or not hasattr(self.docker, "labelled_containers"):
            return 0
        try:
            if exclude_ids or exclude_projects:
                n = sweep_stale(self.docker, self.owner, exclude_ids=exclude_ids, exclude_projects=exclude_projects)
            else:
                n = sweep_stale(self.docker, self.owner)
        except Exception as error:  # noqa: BLE001 - the probe retries it
            logger.warning("sandbox gate: stale sweep failed: %r", error)
            return 0
        self._probe = None
        return n

    def check_docker(self) -> None:
        """``docker info`` on the sampler's host once, at sampler start; raise :class:`DockerError`
        with what to fix when it fails. Later probes only warn and count the room as 0, so an
        unreachable daemon would otherwise leave the pool waiting for capacity forever."""
        if self.gateway is not None:
            self._check_gateway()
            return
        if self.docker is None or self.host is None:
            return
        try:
            self.docker.info()
        except Exception as error:  # noqa: BLE001 - re-raised with the fix
            raise DockerError(
                f"sandbox host {self.host.name}: docker at {self.host.docker_host} is unreachable from this "
                f"sampler ({error}); check that `DOCKER_HOST={self.host.docker_host} docker info` works here "
                "(for ssh://: the key, known_hosts and user of agentic.setup.sandbox, ssh BatchMode), "
                "or fix agentic.envs.hosts[].docker_host") from error

    def _check_gateway(self) -> None:
        """The AgentENV gateway's control plane once, at sampler start (``GET /sandboxes`` with
        the key): with the gateway down every trial fails as infrastructure within seconds and
        the dispenser settles each task ``exhausted`` (measured: three tasks in 18 s), so an
        unreachable gateway fails the start instead. Only when ``AGENTENV_API_URL`` (or
        ``E2B_API_URL``) names the gateway in this process; ``gateway_probe`` replaces the call."""
        env = os.environ if self.environ is None else self.environ
        url = str(env.get("AGENTENV_API_URL") or env.get("E2B_API_URL") or "").strip()
        if not url and self.gateway_probe is None:
            return
        probe = self.gateway_probe
        if probe is None:
            from yeto.rl.harness.harbor.agentenv_client import process_client  # noqa: PLC0415
            from yeto.rl.harness.harbor.agentenv_labels import RUN_KEY as AGENTENV_RUN_KEY  # noqa: PLC0415

            def probe() -> Any:
                return process_client().list_sandboxes({AGENTENV_RUN_KEY: "yeto-gate-probe"})

        error: BaseException | None = None
        for attempt in range(GATEWAY_PROBE_ATTEMPTS):
            try:
                probe()
                if self.gateway_probe is None:
                    self._warn_multi_node()
                return
            except Exception as exc:  # noqa: BLE001 - re-raised with the fix
                error = exc
                if attempt + 1 < GATEWAY_PROBE_ATTEMPTS:
                    time.sleep(GATEWAY_PROBE_PAUSE_S * (2 ** attempt))
        raise GateUnreachable(
            f"AgentENV gateway {self.gateway.name}: the control plane at {url or '(probe)'} does not answer "
            f"this sampler ({type(error).__name__}: {str(error)[:200]}); check AGENTENV_API_URL and "
            "AGENTENV_API_KEY here, or wait for the gateway before starting the sampler") from error

    def _warn_multi_node(self) -> None:
        """A warning (never a failure) at sampler start when the gateway lists more than one
        worker node: they must share one snapshot repository, or creates landing on a node
        without the image fail (``AgentenvImageNotOnNode``); ``yeto sandbox doctor`` checks it."""
        try:
            from yeto.rl.harness.harbor.agentenv_client import process_client  # noqa: PLC0415

            nodes = process_client().node_count()
        except Exception:  # noqa: BLE001 - a hint only
            return
        if nodes is not None and nodes > 1:
            logger.warning("AgentENV gateway %s has %d worker nodes: they must share one snapshot repository "
                           "or creates on a node without the image fail; `yeto sandbox doctor --gateway %s` "
                           "checks it", self.gateway.name, nodes, self.gateway.name)

    def check_room(self) -> None:
        """Raise :class:`EnvsError` when a cap on this sampler's sandboxes is below the
        group size ``n`` (sampling.n): a group starts only with room for all its trials
        (:meth:`free_groups`), so the sampler would wait for capacity forever
        (``rl_dispense_wait_capacity`` once, then nothing). The caps: the gateway's or
        the docker host's ``max_sandboxes`` and the process cap (HARBOR_MAX_SANDBOXES)."""
        caps: list[tuple[int, str]] = []
        if self.gateway is not None and getattr(self.gateway, "max_sandboxes", None) is not None:
            caps.append((int(self.gateway.max_sandboxes),
                         f"agentic.envs.agentenv_gateways[{self.gateway.name}].max_sandboxes"))
        elif self.host is not None and self.host.max_sandboxes is not None:
            caps.append((int(self.host.max_sandboxes), f"agentic.envs.hosts[{self.host.name}].max_sandboxes"))
        if self.provider:
            limits = self._limits
            if limits is None:
                from yeto.rl.harness.harbor.capacity import process_limits  # noqa: PLC0415

                limits = process_limits()
            slots = limits.slots(self.provider)
            if slots is not None:
                caps.append((int(slots.limit), f"the {self.provider} sandbox cap of this sampler "
                                               "(harness.sandbox_caps.max_sandboxes, env HARBOR_MAX_SANDBOXES)"))
        for cap, what in caps:
            if cap < self.group_size:
                raise EnvsError(f"{what} is {cap}, below the group size sampling.n {self.group_size}: a group "
                                "starts only with room for all its trials, so this sampler would wait for "
                                f"capacity forever; raise it to at least {self.group_size} or lower sampling.n")

    def free_groups(self) -> int | None:
        rooms = [r for r in (self._process_free(), self._host_free()) if r is not None]
        return None if not rooms else min(rooms) // self.group_size

    def claimed(self, groups: int) -> None:
        """``groups`` were just claimed: spend their sandboxes from the cached host
        probe. Their containers start later, so until the next probe the cached
        room would otherwise be handed out again by every claim inside ``ttl_s``."""
        n = max(0, int(groups)) * self.group_size
        if n and self.gateway is not None and getattr(self.gateway, "max_sandboxes", None) is not None:
            if self._seen is None:  # baseline before the first claim, so its microVMs count as started
                self._seen = self._gateway_held()
            self._in_flight.append([self.clock(), float(n)])
        elif n and self.host is not None and self.host.max_sandboxes is not None and self.docker is not None:
            if self._seen is None:  # baseline before the first claim, so its containers count as started
                self._seen = int(self.last_probe.get("shard", self.last_probe.get("host_running", 0)))
            self._in_flight.append([self.clock(), float(n)])
        if self._probe is not None and self._probe[1] is not None:
            at, free = self._probe
            self._probe = (at, max(0, free - n))

    def sweep_shard(self, shard: str) -> int:
        """Remove the trial containers of ``shard`` of this run (a predecessor this
        sampler continues, after it left or was fenced); 0 without an owner."""
        if self.docker is None or self.owner is None or not hasattr(self.docker, "labelled_containers"):
            return 0
        if str(shard) == self.owner.shard:
            raise ValueError("sweep_shard names this sampler's own shard")
        try:
            n = sweep_shard(self.docker, self.owner.run, shard)
        except Exception as error:  # noqa: BLE001 - orphans only cost room; the gate counts them
            logger.warning("sandbox gate: predecessor sweep of %s failed: %r", shard, error)
            return 0
        self._probe = None
        return n


class GateUnreachable(EnvsError):
    """The gate could not reach what it reads at start (the AgentENV gateway's control plane,
    the readiness manifest's store): a store, network or gateway outage, not the spec. The
    sampler exits with its start-error code (``engine_sampler_entry.SamplerStartError``),
    which a pool treats as an infra failure, never as a refused spec."""


def gate_from_spec(spec: Mapping[str, Any], objects: Any, *, environ: Mapping[str, str] | None = None,
                   docker_factory: Callable[[HostConfig], DockerHost] | None = None,
                   limits: Any = None) -> SandboxGate | None:
    """The gate of a sampler spec with ``agentic.envs`` (None without it). The
    sampler's host: ``YETO_SANDBOX_HOST`` (a host name), else the host whose
    ``docker_host`` equals ``HARBOR_ENV_KWARGS.docker_host`` or ``DOCKER_HOST``.
    A session host (``session_host``) is its own sandbox host: the entry of
    ``session_host.host`` (``YETO_SANDBOX_HOST`` still wins), whose containers it
    counts and sweeps through its own daemon (``session_host.docker_host``, a local
    socket) instead of the entry's remote ``docker_host``."""
    import json  # noqa: PLC0415

    agentic = spec.get("agentic") or {}
    section = agentic.get("envs") if isinstance(agentic, Mapping) else None
    if not section:
        return None
    env = os.environ if environ is None else environ
    cfg = parse_envs(section, run=str(section.get("run") or spec.get("run_prefix") or "run"))
    provider = ((agentic.get("setup") or {}).get("provider")
                or (agentic.get("task_defaults") or {}).get("provider")
                or str(env.get("HARBOR_ENV_TYPE", "") or "").strip().lower() or None)
    n = int((spec.get("sampling") or {}).get("n") or 1)
    gateway = _gateway_of(cfg, env, provider)
    if gateway is not None:
        if objects is not None:  # the sweep-only gate reads no manifest
            try:
                doc = read_manifest(objects, cfg.ready_key)
            except Exception as error:  # noqa: BLE001 - re-raised with the fix
                raise GateUnreachable(f"sandbox gate: the readiness manifest {cfg.ready_key} of AgentENV gateway "
                                      f"{gateway.name} is unreadable ({error!r})") from error
            if doc is None:
                raise EnvsError(
                    f"sandbox gate: no readable readiness manifest at {cfg.ready_key} for AgentENV gateway "
                    f"{gateway.name}: run `yeto sandbox prepare --gateway {gateway.name}` and `yeto sandbox "
                    "validate` on this store first (the sampler dispenses only tasks ready there)")
        return SandboxGate(objects, cfg, host=None, group_size=n, provider=provider, limits=limits,
                           gateway=gateway, environ=env)
    host = None
    local_docker = None  # a session host: its own daemon's socket (the entry's docker_host is how others reach it)
    if spec.get("session_host") is not None:
        from yeto.rl.engine.session_host import parse_session_host, resolve_host  # noqa: PLC0415

        parsed = parse_session_host(spec)
        local_docker = parsed.docker_host
        if not env.get(HOST_ENV):
            entry = resolve_host(spec, parsed)  # None: "setup" on a sampler spec or "local" for agentenv/boat
            if entry is not None:
                host = next((h for h in cfg.hosts if h.name == entry.name), None) or cfg.host_of_docker(
                    entry.docker_host)
    if host is None and env.get(HOST_ENV):
        host = cfg.host(str(env[HOST_ENV]))
    elif host is None:
        try:
            kwargs = json.loads(env.get("HARBOR_ENV_KWARGS") or "{}")
        except ValueError:
            kwargs = {}
        dh = (kwargs.get("docker_host") if isinstance(kwargs, Mapping) else None) or env.get("DOCKER_HOST")
        host = cfg.host_of_docker(dh)
        if host is None and len(cfg.hosts) == 1:
            host = cfg.hosts[0]
    owner = owner_from_env(env)
    docker = None
    if host is not None and provider not in ("agentenv", "boat") and (host.max_sandboxes is not None or owner is not None):
        reach = host if local_docker is None else dataclasses.replace(host, docker_host=local_docker)
        docker = (docker_factory or (lambda h: DockerHost(h.docker_host)))(reach)
    return SandboxGate(objects, cfg, host=host, group_size=n, provider=provider, docker=docker,
                       limits=limits, owner=owner)


def _gateway_of(cfg: EnvsConfig, env: Mapping[str, str], provider: str | None) -> Any:
    """The AgentENV gateway entry this sampler runs on (None: a docker host, as before):
    ``YETO_SANDBOX_HOST`` = ``agentenv:<name>`` (or a gateway's bare name that is no
    docker host's), else the only gateway when the provider is ``agentenv``."""
    gateways = list(getattr(cfg, "gateways", None) or [])
    if not gateways:
        return None
    named = str(env.get(HOST_ENV) or "").strip()
    if named:
        name = named.removeprefix(GATEWAY_HOST_PREFIX)
        hit = next((g for g in gateways if g.name == name), None)
        if hit is None and named.startswith(GATEWAY_HOST_PREFIX):
            raise EnvsError(f"{HOST_ENV}={named}: no such gateway in agentic.envs.agentenv_gateways")
        if hit is not None and (named.startswith(GATEWAY_HOST_PREFIX) or name not in {h.name for h in cfg.hosts}):
            return hit
        return None
    if provider == "agentenv" and len(gateways) == 1:
        return gateways[0]
    return None
