"""The ``ssh`` transport of the launcher's SSH nodes (trainer islands, sampler pools).

Two things make a flaky route to a node's public address survivable:

* connection reuse: every ``ssh`` the launcher runs to a node rides one master
  connection (``ControlMaster=auto``, ``ControlPersist``), so the many short
  status, kill and preflight calls of a run do not each open a new TCP + key
  exchange. The control sockets live under the launcher's own state directory
  (:func:`control_dir`), never in the user's SSH configuration; a host whose
  SSH configuration already sets ``ControlMaster`` / ``ControlPath`` keeps its
  own settings (:func:`mux_options` adds nothing there). ``YETO_SSH_MUX=off``
  turns reuse off;
* a short retry of a connection the far end dropped before the remote command
  ran (:func:`transient_failure`: ``ssh`` exit 255 with ``Connection closed by
  <host> port <n>``, ``Connection reset by <host> port <n>`` or
  ``kex_exchange_identification`` on stderr: the messages of a connection that
  never got a session). A session that drops mid-command reports otherwise
  (``Connection to <host> closed by remote host``, ``client_loop: ...``) and is not
  retried, so a retried command never ran. A streamed input (a pipe) is sent once.
"""

from __future__ import annotations

import hashlib
import os
import re
import shlex
import subprocess
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

MUX_ENV = "YETO_SSH_MUX"  # "off": no connection reuse
CONTROL_DIR_ENV = "YETO_SSH_CONTROL_DIR"  # where the control sockets go
DEFAULT_CONTROL_DIR = "~/.yeto/ssh"
CONTROL_PERSIST = "10m"
# A unix socket path is at most 104 bytes on macOS (108 on Linux); ssh appends a
# 17-character temporary suffix to ControlPath while it sets the master up, and
# %C expands to 40 hex characters.
_SOCKET_PATH_MAX = 100
_CONTROL_NAME_LEN = 40 + 17 + 1

# ssh exit 255 with one of these on stderr: the far end dropped the connection before
# a session existed (key exchange, authentication); a new connection usually gets through
TRANSIENT_PATTERNS = (re.compile(r"Connection closed by \S+ port \d+"),
                      re.compile(r"Connection reset by \S+ port \d+"),
                      re.compile(r"kex_exchange_identification"))
RETRY_DELAYS_S = (1.0, 3.0)  # sleeps before the 2nd and 3rd attempt
SSH_FAILURE_RC = 255

_user_controls: dict[tuple[str, ...], bool] = {}


def control_dir() -> Path:
    """The directory of the control sockets (created owner-only). A configured or
    home directory too long for a socket path falls back to the system temp dir."""
    configured = os.environ.get(CONTROL_DIR_ENV) or DEFAULT_CONTROL_DIR
    path = Path(configured).expanduser()
    if len(str(path)) + _CONTROL_NAME_LEN > _SOCKET_PATH_MAX:
        path = Path(tempfile.gettempdir()) / f"yeto-ssh-{os.getuid()}"
        if len(str(path)) + _CONTROL_NAME_LEN > _SOCKET_PATH_MAX:
            path = Path("/tmp") / f"yeto-ssh-{os.getuid()}"
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path


def _probe_user_controls(target: Sequence[str]) -> bool:
    """Whether the user's SSH configuration sets connection reuse for ``target``
    (``ssh -G``: the effective configuration, nothing is dialled)."""
    try:
        out = subprocess.run(["ssh", "-G", *target], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    for line in out.splitlines():
        key, _, value = line.strip().partition(" ")
        key, value = key.lower(), value.strip().lower()
        if key == "controlmaster" and value not in ("", "false", "no"):
            return True
        if key == "controlpath" and value not in ("", "none"):
            return True
    return False


def user_controls(target: Sequence[str]) -> bool:
    """:func:`_probe_user_controls`, once per target."""
    key = tuple(target)
    if key not in _user_controls:
        _user_controls[key] = _probe_user_controls(key)
    return _user_controls[key]


def logical_route_hash(
    via: str,
    node_id: str = "",
    *,
    host: str = "",
    proxy_command: str = "",
) -> str:
    """Return a 32-hex-char SHA-256 hash of a logical relayed SSH route.

    Including ``via`` (relay URL or NC account/port), ``node_id``, destination
    ``host``, and the full ``proxy_command`` ensures two distinct nodes sharing
    an inner IP (e.g. two clusters' ``192.0.2.7``) never share a ControlMaster
    socket and never skip ``StrictHostKeyChecking=yes``.
    """
    payload = f"v1\0{via}\0{node_id}\0{host}\0{proxy_command}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:32]


def _is_fabric_proxy_command(proxy_cmd: str) -> bool:
    """True when ``proxy_cmd`` runs through the opt-in ``yeto-fabric`` backend."""
    if os.environ.get("YETO_FABRIC_BACKEND", "").strip().lower() == "legacy":
        return False
    try:
        tokens = shlex.split(proxy_cmd)
    except ValueError:
        tokens = proxy_cmd.split()
    for idx, tok in enumerate(tokens):
        if tok in ("YETO_FABRIC_BACKEND=rust", "YETO_FABRIC_BACKEND=fabric"):
            return True
        if tok == "--backend" and idx + 1 < len(tokens) and tokens[idx + 1] in ("fabric", "rust"):
            return True
        if tok in ("--backend=fabric", "--backend=rust"):
            return True
        if Path(tok).name == "yeto-fabric":
            return True
    return False


def _extract_route_identity(proxy_cmd: str, target: Sequence[str]) -> tuple[str, str, str]:
    """Extract ``(via, node_id, host)`` from a relayed ``ProxyCommand`` and SSH target."""
    try:
        tokens = shlex.split(proxy_cmd)
    except ValueError:
        tokens = proxy_cmd.split()

    via = ""
    node_id = ""
    account: str | None = None
    relay_port = "8791"

    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        nxt = tokens[idx + 1] if idx + 1 < len(tokens) else ""
        if tok in ("--url", "--ws-url") and nxt:
            via = nxt.replace("%%", "%")
            idx += 2
            continue
        if tok.startswith("--url="):
            via = tok.split("=", 1)[1].replace("%%", "%")
        elif tok.startswith("--ws-url="):
            via = tok.split("=", 1)[1].replace("%%", "%")
        elif tok == "--account" and nxt:
            account = nxt
            idx += 2
            continue
        elif tok == "--relay-port" and nxt:
            relay_port = nxt
            idx += 2
            continue
        elif tok == "--node-id" and nxt:
            node_id = nxt
            idx += 2
            continue
        elif tok.startswith("--node-id="):
            node_id = tok.split("=", 1)[1]
        elif tok.startswith("YETO_FABRIC_NODE_ID="):
            node_id = tok.split("=", 1)[1]
        idx += 1

    if not via and account is not None:
        via = f"nc:{account}:{relay_port}"
    if not via:
        via = proxy_cmd

    host = ""
    skip_next = False
    for item in target:
        s = str(item)
        if skip_next:
            skip_next = False
            continue
        if s in ("-o", "-i", "-p", "-l", "-F", "-J", "-W", "-c", "-b", "-L", "-R"):
            skip_next = True
            continue
        if s.startswith("-"):
            continue
        host = s
    return via, node_id, host


def mux_options(
    target: Sequence[str],
    *,
    route_via: str | None = None,
    node_id: str | None = None,
    fabric_mux: bool | None = None,
) -> list[str]:
    """``-o`` options that make ``ssh ... <target>`` reuse one master connection
    (module doc); ``target``: the options and host the call dials (``ProxyJump`` and
    the host), so the user's configuration is read for exactly that route.

    Legacy relayed routes (``ProxyCommand=`` without the ``yeto-fabric`` backend)
    disable ControlMaster because OpenSSH's ``%C`` does not hash ``ProxyCommand``.
    Opt-in ``yeto-fabric`` relayed routes safely restore ControlMaster reuse using
    a logical-route-hashed ``ControlPath`` incorporating ``via`` + ``node_id`` +
    destination host.
    """
    proxy_opt = next((str(o) for o in target if str(o).startswith("ProxyCommand=")), None)
    if proxy_opt is not None:
        proxy_cmd = proxy_opt[len("ProxyCommand="):]
        use_fabric_mux = (
            fabric_mux
            if fabric_mux is not None
            else _is_fabric_proxy_command(proxy_cmd)
        )
        if not use_fabric_mux or os.environ.get("YETO_FABRIC_BACKEND", "").strip().lower() == "legacy":
            # ControlPath's %C does not hash the ProxyCommand: two relay nodes with one inner
            # address (two sites' 192.0.2.7) would share a master, and the second would skip its
            # host key check. A legacy relayed route never shares a connection.
            return ["-o", "ControlMaster=no", "-o", "ControlPath=none"]
        if os.environ.get(MUX_ENV, "").strip().lower() in ("off", "0", "false", "no"):
            return ["-o", "ControlMaster=no", "-o", "ControlPath=none"]
        parsed_via, parsed_node_id, parsed_host = _extract_route_identity(proxy_cmd, target)
        via = route_via if route_via is not None else parsed_via
        nid = node_id if node_id is not None else parsed_node_id
        route_hash = logical_route_hash(via, nid, host=parsed_host, proxy_command=proxy_cmd)
        return [
            "-o", "ControlMaster=auto",
            "-o", f"ControlPath={control_dir()}/f-{route_hash}",
            "-o", f"ControlPersist={CONTROL_PERSIST}",
        ]
    if os.environ.get(MUX_ENV, "").strip().lower() in ("off", "0", "false", "no"):
        return []
    if user_controls(target):
        return []
    return ["-o", "ControlMaster=auto", "-o", f"ControlPath={control_dir()}/%C",
            "-o", f"ControlPersist={CONTROL_PERSIST}"]


def transient_failure(returncode: int, stderr: Any) -> bool:
    """An ``ssh`` exit that a new connection is likely to get past (module doc)."""
    if returncode != SSH_FAILURE_RC:
        return False
    text = stderr.decode(errors="replace") if isinstance(stderr, bytes) else str(stderr or "")
    return any(pattern.search(text) for pattern in TRANSIENT_PATTERNS)


def run_with_retry(run: Callable[..., Any], argv: Sequence[str], *,
                   delays: Sequence[float] = RETRY_DELAYS_S,
                   sleep: Callable[[float], None] = time.sleep,
                   log: Callable[[str], None] | None = None, label: str = "", **kwargs: Any) -> Any:
    """``run(argv, **kwargs)`` (a ``subprocess.run``), again after each of ``delays``
    while it ends in a :func:`transient_failure`; the last result. The input must be
    re-sendable (``input=``, not a stream). ``label``: the node, for the retry line."""
    done = run(list(argv), **kwargs)
    for delay in delays:
        if not transient_failure(getattr(done, "returncode", 0), getattr(done, "stderr", "")):
            break
        if log is not None:
            err = getattr(done, "stderr", "")
            err = err.decode(errors="replace") if isinstance(err, bytes) else str(err or "")
            log(f"[launcher] ssh{' to ' + label if label else ''}: {err.strip()[-200:]}; "
                f"retrying in {delay:g} s")
        sleep(delay)
        done = run(list(argv), **kwargs)
    return done
