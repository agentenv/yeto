"""The gateway disk guard of ``yeto sandbox prepare --gateway`` (``min_free_gb``).

An AgentENV gateway has no API to delete a published image: every task
prepared onto it keeps its images (about 2.2-2.4 GiB a task measured), so a
gateway disk only fills up. ``prepare`` therefore reads the gateway's free space
before it starts each task (:class:`DiskGuard`) and starts none once it is below
the gateway's ``min_free_gb`` (:mod:`.envs`). The check comes before the task is
fetched: a task not started leaves its staged copy and its manifest entry as
they were. Tasks already started run to their end (nothing is killed, so no
``aenv build`` is left behind); with ``import_parallel`` tasks in flight the disk
can thus go below the line by about that many tasks' images.

Where the free space comes from (:func:`read_gateway_disk`):

1. ``GET <api_url>/nodes`` with ``X-API-Key``. AgentENV 0.2.5 returns each node's
   ``metrics.disks`` (``mountPoint``, ``usedBytes``, ``totalBytes``: statvfs of the
   node's real mounts, ``src/observability/host.rs``); the disk is the mount that
   holds ``disk_path`` (longest prefix; default ``/var/lib/aenv``), the least over
   nodes. ``totalBytes - usedBytes`` is statvfs ``f_bfree``: it includes the blocks
   ext4 reserves for root (5 % of the disk by default), which no image import can
   use, so it reads more than ``df``'s Avail (12-07: 30 GiB read while ``df`` said
   20 GB). Free is therefore ``totalBytes - usedBytes - totalBytes * disk_reserved_pct
   / 100`` (gateway key, default 5; 0 for a file system without a root reserve, e.g.
   XFS, or a disk tuned with ``tune2fs -m``), an estimate of Avail.
   With observability off the list is empty.
2. ``disk_check_command`` when set: a shell command run on this machine whose last
   output line is the free GiB (e.g. ``ssh gw df -BG --output=avail /var/lib/aenv |
   tail -1``; a trailing ``G`` is allowed).
3. Neither: ``disk_unknown`` decides; ``continue`` (default) goes on and says so in
   prepare's output, ``stop`` stops as a low disk does.

GiB throughout (2**30 bytes, as ``df -h``).
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import threading
import time
import tomllib
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

GIB = float(1 << 30)
#: ext4's default root reserve (``mke2fs -m 5``): the share of the disk the nodes API
#: counts as free that no import can use
DEFAULT_RESERVED_PCT = 5.0
NODES_TIMEOUT_S = 15.0
COMMAND_TIMEOUT_S = 60.0
#: ``yeto sandbox prepare --gateway`` exit status when it stopped on the disk guard
DISK_STOP_EXIT = 3
REASON_LOW = "disk_low"
REASON_UNKNOWN = "disk_unknown"

# ``http(url, headers, timeout) -> (status, body)``; only transport failures raise
Http = Callable[[str, Mapping[str, str], float], "tuple[int, bytes]"]


@dataclass(frozen=True)
class DiskReading:
    """One look at the gateway's free space; ``free_gb`` None: unknown (``error`` says why)."""

    free_gb: float | None
    total_gb: float | None = None
    mount: str | None = None
    node: str | None = None
    source: str = "none"  # nodes_api | command | none
    error: str | None = None
    at: float = 0.0
    reserved_gb: float | None = None  # nodes_api: the root reserve estimate taken off (disk_reserved_pct)

    def describe(self) -> str:
        if self.free_gb is None:
            return f"free space unknown ({self.error})"
        where = f" on {self.mount}" if self.mount else ""
        node = f" node {self.node}" if self.node else ""
        total = f" of {self.total_gb:.1f}" if self.total_gb is not None else ""
        reserve = (f", less {self.reserved_gb:.1f} GiB root reserve estimate" if self.reserved_gb else "")
        return f"{self.free_gb:.1f}{total} GiB free{where}{node} ({self.source}{reserve})"


def _no_proxy_http(url: str, headers: Mapping[str, str], timeout: float) -> tuple[int, bytes]:
    # as the AgentENV client (trust_env=False): the gateway is reached directly
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, headers=dict(headers), method="GET")
    try:
        with opener.open(req, timeout=timeout) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), b""


def _stored_login(environ: Mapping[str, str]) -> dict[str, Any] | None:
    """The login ``aenv auth`` stored (``$XDG_CONFIG_HOME/aenv/credentials``, TOML ``url`` /
    ``api_key``), or None without a readable file."""
    base = environ.get("XDG_CONFIG_HOME") or str(Path(environ.get("HOME") or Path.home()) / ".config")
    try:
        doc = tomllib.loads((Path(base) / "aenv" / "credentials").read_text())
    except (OSError, tomllib.TOMLDecodeError):
        return None
    return doc if isinstance(doc.get("api_key"), str) and doc.get("api_key") else None


def _stored_key(api_url: str, environ: Mapping[str, str]) -> str | None:
    """The key ``aenv auth`` stored for ``api_url`` (``$XDG_CONFIG_HOME/aenv/credentials``),
    the login ``aenv build`` falls back to without the key in the environment."""
    doc = _stored_login(environ)
    if doc is None or str(doc.get("url") or "").rstrip("/") != api_url.rstrip("/"):
        return None
    return str(doc["api_key"])


def gateway_key_env(gateway: Any) -> str:
    """The environment variable that holds ``gateway``'s key (``api_key_env``)."""
    return str(getattr(gateway, "api_key_env", None) or "AGENTENV_API_KEY")


def gateway_key(gateway: Any, environ: Mapping[str, str] | None = None) -> str | None:
    """``gateway``'s AgentENV key: its ``api_key_env`` variable, else the key ``aenv auth``
    stored for its ``api_url`` (:func:`_stored_key`), else None. The one rule of the
    yeto sandbox CLI (the disk guard, ``validate``, ``prepare``'s check), the same login
    ``aenv build`` falls back to."""
    env = os.environ if environ is None else environ
    return env.get(gateway_key_env(gateway)) or _stored_key(str(gateway.api_url), env)


def missing_key_message(gateway: Any, environ: Mapping[str, str] | None = None) -> str:
    """Why :func:`gateway_key` found no key for ``gateway``, and the two ways to give one."""
    env = os.environ if environ is None else environ
    stored = _stored_login(env)
    login = ("no aenv login stored" if stored is None
             else f"the aenv login stored is for {stored.get('url') or '?'}, not {gateway.api_url}")
    return (f"no AgentENV key for gateway {getattr(gateway, 'name', '?')}: {gateway_key_env(gateway)} is not set "
            f"and {login}. Export {gateway_key_env(gateway)}=<key>, or run `aenv auth login` with the url "
            f"{gateway.api_url}")


def prepare_key_check(gateway: Any, environ: Mapping[str, str] | None = None) -> tuple[str | None, str | None]:
    """``(error, warning)`` of ``prepare --gateway``'s key check. ``aenv build`` uses the key
    of :func:`gateway_key`, else whatever login ``aenv auth`` stored: no key and no stored
    login at all is an error (every build would fail); a login stored for another url is
    only a warning (prepare went on with it before this check, e.g. the same gateway under
    another url)."""
    env = os.environ if environ is None else environ
    if gateway_key(gateway, env):
        return None, None
    if _stored_login(env) is None:
        return missing_key_message(gateway, env), None
    return None, missing_key_message(gateway, env) + "; aenv build uses the stored login as it is"


def _holds(mount: str, path: str) -> bool:
    mount = mount.rstrip("/") or "/"
    return mount == "/" or path == mount or path.startswith(mount + "/")


def free_from_nodes(nodes: Any, path: str, reserved_pct: float = DEFAULT_RESERVED_PCT) -> DiskReading:
    """The least free space over ``nodes`` (``GET /nodes``) of the mount holding ``path``:
    ``total - used`` less ``reserved_pct`` % of ``total`` (the root reserve, module doc)."""
    if not isinstance(nodes, list):
        return DiskReading(None, error="GET /nodes did not return a list")
    if not nodes:
        return DiskReading(None, error="GET /nodes returned no node (gateway observability off?)")
    best: DiskReading | None = None
    for node in nodes:
        name = str((node or {}).get("id") or "?") if isinstance(node, Mapping) else "?"
        disks = ((node.get("metrics") or {}).get("disks") if isinstance(node, Mapping) else None) or []
        hits = [d for d in disks if isinstance(d, Mapping) and isinstance(d.get("mountPoint"), str)
                and _holds(d["mountPoint"], path) and str(d.get("filesystemType") or "") != "tmpfs"]
        if not hits:
            return DiskReading(None, node=name, error=f"node {name} reports no disk holding {path}")
        disk = max(hits, key=lambda d: len(d["mountPoint"].rstrip("/")))
        try:
            total, used = int(disk["totalBytes"]), int(disk["usedBytes"])
        except (KeyError, TypeError, ValueError):
            return DiskReading(None, node=name, error=f"node {name}: disk {disk.get('mountPoint')} has no byte counts")
        if total <= 0:
            return DiskReading(None, node=name, error=f"node {name}: disk {disk['mountPoint']} reports 0 bytes")
        reserved = total * max(0.0, float(reserved_pct)) / 100.0
        here = DiskReading(free_gb=max(0.0, total - used - reserved) / GIB, total_gb=total / GIB,
                           mount=disk["mountPoint"], node=name, source="nodes_api", reserved_gb=reserved / GIB)
        if best is None or (here.free_gb or 0.0) < (best.free_gb or 0.0):
            best = here
    assert best is not None
    return best


def fetch_nodes(gateway: Any, environ: Mapping[str, str], http: Http) -> tuple[list[Any] | None, str | None]:
    """``GET <api_url>/nodes`` of ``gateway`` with its key: ``(nodes, None)``, or ``(None, why)``
    when there is no key, the call fails or the answer is not a JSON list."""
    key_env = gateway_key_env(gateway)
    key = gateway_key(gateway, environ)
    if not key:
        return None, f"no gateway key ({key_env} unset, no aenv login for {gateway.api_url})"
    try:
        status, body = http(f"{str(gateway.api_url).rstrip('/')}/nodes", {"X-API-Key": key,
                                                                            "Accept": "application/json"},
                            NODES_TIMEOUT_S)
    except Exception as exc:  # noqa: BLE001 - any transport failure: unknown
        return None, f"GET /nodes failed: {type(exc).__name__}: {str(exc)[:200]}"
    if status != 200:
        return None, f"GET /nodes answered HTTP {status}"
    try:
        nodes = json.loads(body)
    except ValueError:
        return None, "GET /nodes answered no JSON"
    if not isinstance(nodes, list):
        return None, "GET /nodes did not return a list"
    return nodes, None


def read_nodes(gateway: Any, environ: Mapping[str, str], http: Http) -> DiskReading:
    nodes, error = fetch_nodes(gateway, environ, http)
    if nodes is None:
        return DiskReading(None, error=error)
    pct = getattr(gateway, "disk_reserved_pct", None)
    return free_from_nodes(nodes, str(getattr(gateway, "disk_path", None) or "/var/lib/aenv"),
                           DEFAULT_RESERVED_PCT if pct is None else float(pct))


_NUMBER = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(?:G|GB|GiB)?\s*$", re.IGNORECASE)


def read_command(command: str, run: Callable[..., Any]) -> DiskReading:
    """``disk_check_command``'s free GiB (its last non-empty output line)."""
    try:
        proc = run(["/bin/sh", "-c", command], capture_output=True, text=True, timeout=COMMAND_TIMEOUT_S)
    except Exception as exc:  # noqa: BLE001 - a timeout or a missing shell: unknown
        return DiskReading(None, source="command", error=f"disk_check_command failed: {type(exc).__name__}")
    if proc.returncode != 0:
        return DiskReading(None, source="command", error=f"disk_check_command exited {proc.returncode}")
    lines = [ln for ln in str(proc.stdout or "").splitlines() if ln.strip()]
    m = _NUMBER.match(lines[-1]) if lines else None
    if m is None:
        shown = lines[-1][:80] if lines else ""
        return DiskReading(None, source="command",
                           error=f"disk_check_command printed no free GiB number (last line {shown!r})")
    return DiskReading(free_gb=float(m.group(1)), source="command")


def read_gateway_disk(gateway: Any, *, environ: Mapping[str, str] | None = None, http: Http | None = None,
                      run: Callable[..., Any] = subprocess.run, clock: Callable[[], float] = time.time
                      ) -> DiskReading:
    """The gateway's free space: ``GET /nodes``, else ``disk_check_command`` (module doc)."""
    env = os.environ if environ is None else environ
    reading = read_nodes(gateway, env, http or _no_proxy_http)
    command = getattr(gateway, "disk_check_command", None)
    if reading.free_gb is None and command:
        fallback = read_command(str(command), run)
        reading = fallback if fallback.free_gb is not None else DiskReading(
            None, source="none", error=f"{reading.error}; {fallback.error}")
    return DiskReading(**{**asdict(reading), "at": clock()})


class DiskGuard:
    """Before each task ``prepare`` starts: is there room on the gateway? Once a
    look says no, :attr:`stopped` holds and every later task is left unstarted."""

    def __init__(self, gateway: Any, *, read: Callable[[Any], DiskReading] | None = None) -> None:
        self.gateway = gateway
        self.min_free_gb = float(getattr(gateway, "min_free_gb", 0.0) or 0.0)
        self.on_unknown = str(getattr(gateway, "disk_unknown", "continue") or "continue")
        self._read = read or read_gateway_disk
        self._lock = threading.Lock()
        self.stopped = threading.Event()
        self.reason: str | None = None
        self.stop_reading: DiskReading | None = None
        self.last: DiskReading | None = None
        self.checks = 0
        self.unknown_warning: str | None = None
        self.not_started: list[str] = []

    @property
    def enabled(self) -> bool:
        return self.min_free_gb > 0

    def allow(self, task_id: str, *, record: bool = True) -> bool:
        """Whether task ``task_id`` may publish; False records it as not started (unless
        ``record`` is False: :meth:`not_started_task` records it later, once its static
        checks found nothing that makes it unqualified anyway)."""
        if not self.enabled:
            return True
        with self._lock:
            if not self.stopped.is_set():
                reading = self._read(self.gateway)
                self.last, self.checks = reading, self.checks + 1
                if reading.free_gb is None:
                    if self.on_unknown == "stop":
                        self._stop(REASON_UNKNOWN, reading)
                    elif self.unknown_warning is None:
                        self.unknown_warning = (
                            f"gateway {self.gateway.name}: {reading.describe()}; min_free_gb "
                            f"{self.min_free_gb:g} NOT enforced (disk_unknown: continue; set disk_check_command, "
                            "or disk_unknown: stop)")
                        logger.warning("sandbox prepare: %s", self.unknown_warning)
                elif reading.free_gb < self.min_free_gb:
                    self._stop(REASON_LOW, reading)
            if self.stopped.is_set():
                if record:
                    self.not_started.append(task_id)
                return False
            return True

    def not_started_task(self, task_id: str) -> None:
        """Record ``task_id`` as not started (after ``allow(task_id, record=False)`` said no)."""
        with self._lock:
            self.not_started.append(task_id)

    def _stop(self, reason: str, reading: DiskReading) -> None:
        self.reason, self.stop_reading = reason, reading
        self.stopped.set()
        logger.error("sandbox prepare: %s", self.message())

    def message(self) -> str:
        """The one line that says why prepare stopped (empty while it has not)."""
        if not self.stopped.is_set() or self.stop_reading is None:
            return ""
        r = self.stop_reading
        if self.reason == REASON_LOW:
            why = f"gateway disk low: {r.describe()} < min_free_gb {self.min_free_gb:g}"
        else:
            why = f"gateway disk unknown (disk_unknown: stop): {r.error}"
        return (f"{why}; no new task started (tasks already running finished). Published images cannot be "
                "deleted through the AgentENV API: grow the gateway disk or use another gateway (or lower "
                "min_free_gb knowingly), then run prepare again")

    def report(self) -> dict[str, Any]:
        out: dict[str, Any] = {"min_free_gb": self.min_free_gb, "enabled": self.enabled,
                               "stopped": self.stopped.is_set(), "reason": self.reason, "checks": self.checks,
                               "last": asdict(self.last) if self.last else None,
                               "unknown_warning": self.unknown_warning}
        if self.stopped.is_set():
            out["message"] = self.message()
            out["stop_reading"] = asdict(self.stop_reading) if self.stop_reading else None
        return out

    def manifest_record(self) -> dict[str, Any] | None:
        """``hosts["agentenv:<gateway>"]["disk_stop"]`` of the readiness manifest: what
        ``yeto sandbox status`` reports; None (cleared) when this run did not stop."""
        if not self.stopped.is_set():
            return None
        r = self.stop_reading
        return {"reason": self.reason, "message": self.message(), "min_free_gb": self.min_free_gb,
                "free_gb": r.free_gb if r else None, "mount": r.mount if r else None,
                "source": r.source if r else None, "at": r.at if r else time.time(),
                "tasks": sorted(self.not_started)}
