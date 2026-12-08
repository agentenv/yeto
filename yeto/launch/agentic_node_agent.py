"""Node-side loops of the agentic node setup (:mod:`yeto.launch.agentic_setup`).

Standard library only: these run in a helper container of the sampler image on
the sampler node, with the launcher's yeto tree mounted at ``/yeto``.

* ``tunnel``: keeps one ``ssh -N -R`` reverse forward up (the records proxy of
  the sampler, reachable from the sandboxes on the sandbox host). Every connect
  and every drop is a JSON line on the events file (``rl_agentic_tunnel``,
  ``state`` ``up`` / ``down``); a drop is followed by a reconnect after a
  backoff that doubles while connections keep failing fast and resets after a
  connection that stayed up. ssh runs in its own process group; when the loop
  ends (SIGTERM, SIGINT, SIGHUP, an error) that group -- ssh and anything it
  started -- is stopped, by its recorded PID only, so no orphaned ssh keeps the
  forwarded port held (an sshd session on the far side kept a killed forward's
  port, and every later forward failed). Before each start the forwarded ports
  are checked (``-L``: a local bind; ``-R``: ``ss`` on the far side over the same
  ssh options); a held port is a ``port_busy`` event naming the holder, and the
  loop waits instead of starting a forward that cannot bind.

Image pre-pulls and the pi build of the sandbox images belong to the sandbox
host side (``agentic.envs``), not to this node setup.

Usage: ``python -m yeto.launch.agentic_node_agent tunnel --events F -- ssh ...``.
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from yeto.exact_argparse import ExactArgumentParser

TUNNEL_EVENT = "rl_agentic_tunnel"


def append_event(path: str | Path, record: dict[str, Any], *, clock: Callable[[], float] = time.time) -> None:
    """Best effort: the events file is bookkeeping. A failed write (full disk,
    unmounted volume) goes to stderr instead of ending the loop, which would
    drop a working forward and restart the container over and over."""
    line = json.dumps({"ts": round(clock(), 3), **record}, sort_keys=True)
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError as exc:
        print(f"agentic_node_agent: events file {path} not written ({exc}): {line}", file=sys.stderr, flush=True)


# -- tunnel --------------------------------------------------------------------

CHILD_STOP_GRACE_S = 5.0  # SIGTERM to the ssh process group, then SIGKILL after this
PORT_PROBE_TIMEOUT_S = 20.0


def forward_specs(ssh_argv: Sequence[str]) -> list[tuple[str, str | None, int]]:
    """``(side, bind, port)`` of every forward of an ssh command: ``-L`` (``local``) and
    ``-R`` (``remote``) specs ``[bind:]port:host:hostport`` (``-R spec`` or ``-Rspec``)."""
    out: list[tuple[str, str | None, int]] = []
    args = list(ssh_argv)
    for i, arg in enumerate(args):
        for flag, side in (("-L", "local"), ("-R", "remote")):
            if arg == flag and i + 1 < len(args):
                spec = args[i + 1]
            elif arg.startswith(flag) and len(arg) > 2:
                spec = arg[2:]
            else:
                continue
            parts = spec.rsplit(":", 3) if spec.count(":") >= 3 else spec.split(":")
            if len(parts) == 4 and parts[1].isdigit():
                out.append((side, parts[0] or None, int(parts[1])))
            elif len(parts) == 3 and parts[0].isdigit():
                out.append((side, None, int(parts[0])))
    return out


def _probe_argv(ssh_argv: Sequence[str], command: str) -> list[str]:
    """The ssh command without ``-N`` and its forwards, running ``command`` on the far side
    (same config, key and destination: the destination is the last argument)."""
    out: list[str] = []
    args = list(ssh_argv)
    skip = False
    for i, arg in enumerate(args):
        if skip:
            skip = False
            continue
        if arg in ("-L", "-R") and i + 1 < len(args) - 1:
            skip = True
            continue
        if arg == "-N" or (arg[:2] in ("-L", "-R") and len(arg) > 2):
            continue
        out.append(arg)
    return [*out, command]


def _local_holder(port: int, run: Callable[..., Any]) -> str:
    """Who listens on local TCP ``port`` (``lsof``, else ``ss``), best effort."""
    for argv in (["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN"], ["ss", "-Hltnp", f"sport = :{port}"]):
        try:
            done = run(argv, capture_output=True, text=True, timeout=PORT_PROBE_TIMEOUT_S, check=False)
        except (OSError, subprocess.SubprocessError):
            continue
        text = (done.stdout or "").strip()
        if text:
            return " | ".join(line.strip() for line in text.splitlines()[-3:])
    return "unknown (lsof / ss show no listener)"


def forward_port_holders(ssh_argv: Sequence[str], *, run: Callable[..., Any] = subprocess.run,
                         can_bind: Callable[[str | None, int], bool] | None = None,
                         remote: bool = True) -> list[dict[str, Any]]:
    """The forwarded ports of ``ssh_argv`` that are held already, each ``{"side", "port",
    "holder"}``: a ``-L`` port this host cannot bind (holder from ``lsof`` / ``ss``), a
    ``-R`` port the far side lists as listening (``ss`` there, through the same ssh
    options; an sshd session of an earlier forward that was killed holds it). A probe
    that cannot run says nothing (the forward's own ExitOnForwardFailure still refuses).
    ``remote`` False: no ``-R`` probe (a key that runs no command on the far side)."""
    held: list[dict[str, Any]] = []
    for side, bind, port in forward_specs(ssh_argv):
        if side == "local":
            if not (can_bind or _can_bind)(bind, port):
                held.append({"side": side, "port": port, "holder": _local_holder(port, run)})
            continue
        if not remote:
            continue
        command = (f"ss -Hltnp 'sport = :{port}' 2>/dev/null || netstat -ltnp 2>/dev/null | "
                   f"grep -E '[:.]{port}[[:space:]]'")
        try:
            done = run(_probe_argv(ssh_argv, command), capture_output=True, text=True,
                       timeout=PORT_PROBE_TIMEOUT_S, check=False)
        except (OSError, subprocess.SubprocessError):
            continue
        text = (done.stdout or "").strip()
        if done.returncode == 0 and text:
            held.append({"side": side, "port": port,
                         "holder": " | ".join(line.strip() for line in text.splitlines()[-3:])})
    return held


def _can_bind(bind: str | None, port: int) -> bool:
    host = "127.0.0.1" if bind in (None, "", "localhost") else ("" if bind == "*" else bind)
    try:
        with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((host, int(port)))
        return True
    except OSError as exc:
        return exc.errno != errno.EADDRINUSE


def stop_child(proc: Any, *, killpg: Callable[[int, int], None] = os.killpg,
               grace_s: float = CHILD_STOP_GRACE_S) -> None:
    """Stop ``proc`` (started with ``start_new_session``: its own process group) and
    everything in its group: SIGTERM, SIGKILL after ``grace_s``. Only that recorded
    PID's group is signalled; a group that is gone already is fine."""
    pid = getattr(proc, "pid", None)
    if not isinstance(pid, int) or pid <= 0:
        return
    for sig, wait_s in ((signal.SIGTERM, grace_s), (signal.SIGKILL, grace_s)):
        try:
            killpg(pid, sig)
        except (ProcessLookupError, PermissionError):
            return
        try:
            proc.wait(timeout=wait_s)
            if sig == signal.SIGTERM:
                try:  # the leader ended: one more SIGTERM reaches what it left in the group
                    killpg(pid, signal.SIGTERM)
                except (ProcessLookupError, PermissionError):
                    pass
            return
        except subprocess.TimeoutExpired:
            continue


def _die_with_parent() -> None:
    """Child side (Linux): SIGTERM when the agent dies, even by SIGKILL (best effort)."""
    try:
        import ctypes  # noqa: PLC0415

        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
    except Exception:  # noqa: BLE001 - not Linux, or no libc: the loop's own stop covers the rest
        pass


def _terminate(signum: int, _frame: Any) -> None:
    raise SystemExit(128 + int(signum))  # the loop's finally stops ssh's process group


def tunnel_loop(ssh_argv: Sequence[str], events: str | Path, *, settle_s: float = 5.0, retry_s: float = 2.0,
                max_backoff_s: float = 60.0, stable_s: float = 60.0, max_attempts: int | None = None,
                popen: Callable[..., Any] = subprocess.Popen, sleep: Callable[[float], None] = time.sleep,
                clock: Callable[[], float] = time.monotonic,
                holders: Callable[[Sequence[str]], list[dict[str, Any]]] | None = forward_port_holders,
                killpg: Callable[[int, int], None] = os.killpg) -> int:
    """Run ``ssh_argv`` (an ``ssh -N -o ExitOnForwardFailure=yes -R ...``) forever.

    The forward counts as up once ssh is still running ``settle_s`` after the
    start (``ExitOnForwardFailure`` makes a refused forward exit at once). On
    exit: a ``down`` event with the exit code and the tail of ssh's stderr, a
    backoff sleep, the next attempt. ``max_attempts`` bounds the loop (tests).
    Before a start, ``holders`` (:func:`forward_port_holders`; None: no check)
    names forwarded ports held already: a ``port_busy`` event per port and the
    backoff instead of the start. ssh runs in its own process group, stopped
    with everything in it when the loop ends (:func:`stop_child`)."""
    attempt, backoff = 0, retry_s
    while max_attempts is None or attempt < max_attempts:
        attempt += 1
        started = clock()
        busy = holders(ssh_argv) if holders is not None else []
        if busy:
            for entry in busy:
                append_event(events, {"event": TUNNEL_EVENT, "state": "port_busy", "attempt": attempt, **entry})
                print(f"agentic_node_agent: {entry['side']} port {entry['port']} of the forward is held by "
                      f"{entry['holder']}; not starting ssh (retry in {backoff:g} s)", file=sys.stderr, flush=True)
            sleep(backoff)
            backoff = min(max_backoff_s, backoff * 2)
            continue
        # stderr goes to an unlinked temp file, not a pipe: ssh that runs for
        # days (keepalive warnings, verbose logs) would fill a pipe nobody reads
        # until exit and block, wedging the forward without ever exiting.
        with tempfile.TemporaryFile() as errf:
            extra: dict[str, Any] = {"start_new_session": True}
            if sys.platform.startswith("linux"):
                extra["preexec_fn"] = _die_with_parent
            proc = popen(list(ssh_argv), stdout=subprocess.DEVNULL, stderr=errf, **extra)
            up = False
            try:
                try:
                    proc.wait(timeout=settle_s)
                except subprocess.TimeoutExpired:
                    up = True
                    append_event(events, {"event": TUNNEL_EVENT, "state": "up", "attempt": attempt})
                    proc.wait()
            finally:  # ended, or the loop is leaving (a signal, an error): nothing of it stays
                stop_child(proc, killpg=killpg)
            err = ""
            try:
                errf.seek(max(0, errf.seek(0, os.SEEK_END) - 4096))
                err = errf.read().decode("utf-8", "replace")
            except (OSError, ValueError):
                pass
        lived = clock() - started
        append_event(events, {"event": TUNNEL_EVENT, "state": "down", "attempt": attempt, "was_up": up,
                              "exit": proc.returncode, "lived_s": round(lived, 1),
                              "stderr": err.strip()[-300:]})
        backoff = retry_s if lived >= stable_s else min(max_backoff_s, backoff * 2 if attempt > 1 else retry_s)
        sleep(backoff)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = ExactArgumentParser(prog="python -m yeto.launch.agentic_node_agent")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tunnel")
    t.add_argument("--events", required=True)
    t.add_argument("--settle-s", type=float, default=5.0)
    t.add_argument("--retry-s", type=float, default=2.0)
    t.add_argument("--max-backoff-s", type=float, default=60.0)
    t.add_argument("--remote-port-probe", choices=("ssh", "off"), default="ssh",
                   help="probe the -R ports on the far side with ss over ssh (default), or not (off: a key "
                        "restricted to forwards runs no command there; ExitOnForwardFailure still refuses)")
    t.add_argument("ssh", nargs=argparse.REMAINDER)
    args = p.parse_args(argv)
    argv_ssh = args.ssh[1:] if args.ssh[:1] == ["--"] else args.ssh
    if not argv_ssh:
        p.error("tunnel needs the ssh command after --")
    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, _terminate)
    holders = forward_port_holders if args.remote_port_probe == "ssh" else (
        lambda argv: forward_port_holders(argv, remote=False))
    return tunnel_loop(argv_ssh, args.events, settle_s=args.settle_s, retry_s=args.retry_s,
                       max_backoff_s=args.max_backoff_s, holders=holders)


if __name__ == "__main__":
    sys.exit(main())
