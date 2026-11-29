"""Watch the Miles island's start for Ray actors that cannot be placed.

Miles builds its actors inside ``RayWorkerManager.launch`` (``ray.get`` of the manager's
``init``). An actor whose resources the island Ray cannot give stays ``PENDING_CREATION``
and that ``ray.get`` waits with no error: a one-card LoRA buffer trainer on a 4-vCPU node
waited for the 1800 s stall timeout (own-cluster rehearsal phase F, F2;
``yeto.launch.ray_cpu_check`` refuses that launch up front now; this watch covers the slots
something else holds).

:class:`PendingWatch` runs beside the island's init. Every ``poll_s`` it reads Ray's state
API for actors ``PENDING_CREATION`` whose ``required_resources`` exceed what the island Ray
has free. One that stays so for ``limit_s`` (:data:`PENDING_ENV`, default
:data:`PENDING_S`; 0 turns the watch off) is reported: an ``rl_ray_actor_unplaceable``
tape event and a ``[yeto-miles]`` line naming the actors, what they ask and what Ray has,
then the island's main thread is interrupted (:data:`WAKE_SIGNAL`, whose handler the
watch holds while it runs: not SIGINT, which a preemption handler would take for a
reclaim) and the init ends with :class:`RayActorsUnplaceable` (a LEAVE
``CONFIG_MISMATCH``: not relaunched). Ray's ``ray.get`` checks signals while it waits,
so the error comes out of the very call that waits. An actor
that is placed (its resources fit) is never a fault, however long its ``__init__`` takes:
Ray reports a constructing actor ``PENDING_CREATION`` too. A state read that fails stops
nothing.
"""

from __future__ import annotations

import os
import signal
import sys
import threading
import time
from collections.abc import Callable, Mapping
from typing import Any

from yeto.rl.engine.multinode import TopologyError

PENDING_ENV = "YETO_RL_RAY_PENDING_S"
PENDING_S = 60.0
POLL_S = 5.0
# after the interrupt, the island exits by itself when its main thread does not end the init
EXIT_GRACE_S = 30.0
EVENT = "rl_ray_actor_unplaceable"
WAKE_SIGNAL = signal.SIGUSR2
FIX = ("give the node more vCPUs (the island Ray has one CPU slot per vCPU), free the slots "
       "something else holds on it, or use the trainer-only form (--tuning full, or a LoRA buffer "
       "trainer on more than one GPU: no engine, no router)")


class RayActorsUnplaceable(TopologyError):
    """Ray actors of the island stayed unplaceable (module doc)."""


def limit_s(environ: Mapping[str, str] | None = None) -> float:
    """:data:`PENDING_ENV` seconds (default :data:`PENDING_S`; 0 or less: off)."""
    raw = (os.environ if environ is None else environ).get(PENDING_ENV, "")
    try:
        return float(raw) if str(raw).strip() else PENDING_S
    except ValueError:
        return PENDING_S


def _fmt(resources: Mapping[str, Any] | None) -> str:
    keep = {k: float(v) for k, v in dict(resources or {}).items()
            if k in ("CPU", "GPU", "NPU")}
    return "{" + ", ".join(f"'{k}': {v:g}" for k, v in sorted(keep.items())) + "}"


def short_of(required: Mapping[str, Any] | None, available: Mapping[str, Any]) -> dict[str, tuple[float, float]]:
    """``{resource: (asked, free)}`` of the CPU / GPU / NPU ``required`` asks more of than is free."""
    out = {}
    for key, value in dict(required or {}).items():
        if key not in ("CPU", "GPU", "NPU"):
            continue
        if float(value) > float(available.get(key) or 0) + 1e-9:
            out[key] = (float(value), float(available.get(key) or 0))
    return out


def _state_pending() -> list[dict[str, Any]]:
    from ray.util.state import list_actors  # noqa: PLC0415 - the island process

    rows = list_actors(filters=[("state", "=", "PENDING_CREATION")], detail=True, limit=1000,
                       raise_on_missing_output=False)
    return [{"actor_id": getattr(r, "actor_id", None), "class_name": getattr(r, "class_name", None),
             "name": getattr(r, "name", None), "required_resources": getattr(r, "required_resources", None)}
            for r in rows]


def _ray_free() -> tuple[dict[str, float], dict[str, float]]:
    import ray  # noqa: PLC0415 - the island process

    return dict(ray.available_resources()), dict(ray.cluster_resources())


class PendingWatch:
    """The watch of the module doc. ``emit``: writes one tape event (a dict);
    ``interrupt``: ends the main thread's wait (default: :data:`WAKE_SIGNAL` to this
    process, whose handler :meth:`start` installs on the main thread);
    ``exit``: the last resort when the init does not end after :data:`EXIT_GRACE_S`."""

    def __init__(self, *, emit: Callable[[dict[str, Any]], None], limit: float | None = None,
                 poll_s: float = POLL_S, pending: Callable[[], list[dict[str, Any]]] = _state_pending,
                 resources: Callable[[], tuple[dict[str, float], dict[str, float]]] = _ray_free,
                 clock: Callable[[], float] = time.monotonic,
                 interrupt: Callable[[], None] | None = None,
                 exit: Callable[[int], None] = os._exit, exit_grace_s: float = EXIT_GRACE_S,
                 stream: Any = None) -> None:
        self.emit = emit
        self.limit = limit_s() if limit is None else float(limit)
        self.poll_s = float(poll_s)
        self.pending = pending
        self.resources = resources
        self.clock = clock
        self.interrupt = interrupt or (lambda: os.kill(os.getpid(), WAKE_SIGNAL))
        self._own_signal = interrupt is None
        self._previous: Any = None
        self.exit = exit
        self.exit_grace_s = float(exit_grace_s)
        self.stream = stream
        self.error: RayActorsUnplaceable | None = None
        self._since: dict[str, float] = {}
        self._done = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def enabled(self) -> bool:
        return self.limit > 0

    def start(self) -> PendingWatch:
        if self.enabled:
            if self._own_signal and threading.current_thread() is threading.main_thread():
                self._previous = signal.signal(WAKE_SIGNAL, self._raise)
            elif self._own_signal:  # no handler off the main thread: the exit after the grace ends it
                self.interrupt = lambda: None
            self._thread = threading.Thread(target=self._loop, name="yeto-ray-pending", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._done.set()
        if self._previous is not None and threading.current_thread() is threading.main_thread():
            signal.signal(WAKE_SIGNAL, self._previous)
            self._previous = None

    def _raise(self, _signum: int, _frame: Any) -> None:
        if self.error is not None and not self._done.is_set():
            raise self.error

    def __enter__(self) -> PendingWatch:
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()

    def _loop(self) -> None:
        while not self._done.wait(self.poll_s):
            if self.poll() is not None:
                self.interrupt()
                if not self._done.wait(self.exit_grace_s):
                    from yeto.config_errors import CONFIG_ERROR_EXIT  # noqa: PLC0415

                    self.exit(CONFIG_ERROR_EXIT)
                return

    def poll(self) -> RayActorsUnplaceable | None:
        """One look (the thread calls it every ``poll_s``): the error once an actor has
        stayed unplaceable for ``limit`` (then reported), else None."""
        try:
            rows = self.pending()
            free, total = self.resources() if rows else ({}, {})
        except Exception:  # noqa: BLE001 - a state read never stops the island
            return None
        now = self.clock()
        stuck = {}
        for row in rows:
            key = str(row.get("actor_id") or row.get("name") or row.get("class_name"))
            if short_of(row.get("required_resources"), free):
                stuck[key] = row
        self._since = {key: self._since.get(key, now) for key in stuck}
        late = [stuck[key] for key, since in self._since.items() if now - since >= self.limit]
        if not late:
            return None
        names = [str(r.get("class_name") or r.get("name") or "?") for r in late]
        asked = {n: _fmt(r.get("required_resources")) for n, r in zip(names, late)}
        detail = (f"{len(late)} Ray actor(s) of the island stayed PENDING_CREATION for more than {self.limit:g} s "
                  f"with resources the island Ray cannot give: {', '.join(f'{n} asks {a}' for n, a in asked.items())}; "
                  f"the island Ray has {_fmt(total)} in all, {_fmt(free)} free")
        self.error = RayActorsUnplaceable(f"{detail}. Fix: {FIX} ({PENDING_ENV}=0 turns this watch off)")
        try:
            self.emit({"event": EVENT, "actors": names, "required": asked, "ray_total": _fmt(total),
                       "ray_free": _fmt(free), "pending_s": self.limit, "fix": FIX})
        except Exception:  # noqa: BLE001 - the line below still says it
            pass
        print(f"[yeto-miles] {self.error}", file=self.stream or sys.stderr, flush=True)
        return self.error
