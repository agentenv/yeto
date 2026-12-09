"""The start check of a session host (``scripts/session_host/run_session_host.sh``).

The script takes the full sampler spec, the one the launcher holds (with
``agentic.setup``), and runs here, on the session host:

* every refusal of :func:`~.session_host.check_session_host_static` on that full spec
  (the tunnel and ``host: "setup"`` checks need ``agentic.setup``, which the sampler's
  own copy does not carry), then :func:`~.session_host.check_session_host_runtime`
  (no spot reclaim marker, the host-local docker socket, tokenizer and agent secret);
* the host's sshd must not force reverse forwards onto every interface
  (``GatewayPorts yes``): the engine nodes forward vLLM (whose dev-mode routes have no
  authentication) and the engine agent to ``127.0.0.1`` of this host, which only the
  host's own process may reach, never a sandbox. The tunnel user's effective setting
  is read with ``sudo -n sshd -T -C user=<tunnel user>,host=,addr=`` (a ``Match``
  block may set it for that user alone; ``yes`` refuses, ``no`` and
  ``clientspecified`` keep the loopback bind); when it cannot be read (no
  ``--tunnel-user``, no passwordless sudo), a note says so and the host's engine
  registry checks at run time instead (``ss -ltn``: an engine whose port listens off
  ``127.0.0.1`` is taken out, ``rl_session_host_engine_port_exposed``); a
  ``ClientAliveInterval`` of 0 for that user is a note (a lost node's forwards stay
  bound for TCP keepalive's two hours; 15 / 4 is recommended);
* a spec with ``engines.pool`` must name its own ``sampler_id`` (the engine pool ends
  when that sampler leaves ``FINISHED``);
* the spec the host process runs: ``__RUN_PREFIX__`` replaced (``--run-prefix``, as a
  pool renders it) and ``agentic.setup`` removed (local paths of the launcher).

``python -m yeto.rl.engine.session_host_launch check --spec FULL --out RUN_SPEC
[--run-prefix P] [--tunnel-user U]``: exit 0 (``RUN_SPEC`` written), 2 refused (the reason on stderr),
64 unknown arguments. Nothing secret is printed.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from yeto.exact_argparse import ExactArgumentParser

REFUSED_EXIT_CODE = 2
USAGE_EXIT_CODE = 64
RUN_PREFIX_PLACEHOLDER = "__RUN_PREFIX__"
SSHD_CANDIDATES = ("sshd", "/usr/sbin/sshd")


def sshd_settings(user: str | None, *, run: Callable[..., Any] = subprocess.run,
                  which: Callable[[str], str | None] = shutil.which) -> dict[str, str] | None:
    """sshd's effective settings for a login of ``user`` (``sudo -n sshd -T -C
    user=<user>,host=,addr=``: a ``Match`` block for that user counts), keys and values
    lower case; None when they cannot be read here (no user, no sshd, no passwordless
    sudo)."""
    if not user:
        return None
    for name in SSHD_CANDIDATES:
        path = which(name) if "/" not in name else (name if os.path.exists(name) else None)
        if not path:
            continue
        try:
            out = run(["sudo", "-n", path, "-T", "-C", f"user={user},host=,addr="], capture_output=True, text=True,
                      timeout=30, check=False)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if out.returncode != 0:
            continue
        settings: dict[str, str] = {}
        for line in (out.stdout or "").splitlines():
            key, _, value = line.strip().partition(" ")
            if key:
                settings.setdefault(key.lower(), value.strip().lower())
        return settings or None
    return None


def gateway_ports(user: str | None, **kw: Any) -> str | None:
    """sshd's effective ``GatewayPorts`` for ``user`` (:func:`sshd_settings`)."""
    settings = sshd_settings(user, **kw)
    return None if settings is None else settings.get("gatewayports")


def prepare(spec: Mapping[str, Any], *, environ: Mapping[str, str], run_prefix: str | None = None,
            tunnel_user: str | None = None, exists: Callable[[str], bool] = os.path.exists,
            sshd: Callable[[str | None], Mapping[str, str] | None] = sshd_settings) -> tuple[dict[str, Any], list[str]]:
    """``(the spec the host runs, notes)`` of the full spec ``spec``; raises
    :class:`~.session_host.SessionHostError` with the reason (module doc)."""
    from yeto.launch.agentic_setup import strip  # noqa: PLC0415

    from .session_host import (  # noqa: PLC0415
        SessionHostError,
        check_session_host_runtime,
        check_session_host_static,
        declared,
    )

    if not declared(spec):
        raise SessionHostError("the spec declares no session_host: run it with the engine sampler on a sampler "
                               "node (scripts/sampler_node/run_engine_sampler.sh), not as a session host")
    text = json.dumps(spec)
    if RUN_PREFIX_PLACEHOLDER in text:
        if not run_prefix or not run_prefix.strip("/"):
            raise SessionHostError(f"the spec holds {RUN_PREFIX_PLACEHOLDER}: pass --run-prefix (the run's store "
                                   "prefix, as the pool config's run_prefix)")
        spec = json.loads(text.replace(RUN_PREFIX_PLACEHOLDER, run_prefix.strip("/")))
    parsed = check_session_host_static(spec)
    check_session_host_runtime(spec, environ, exists=exists)
    notes: list[str] = []
    if parsed.pool is not None:
        from .engine_registry import _ID  # noqa: PLC0415

        own = spec.get("sampler_id")
        if not isinstance(own, str) or not _ID.fullmatch(own):
            raise SessionHostError(f"the spec's sampler_id {own!r} is no label of [A-Za-z0-9_.-]: a session host "
                                   "with engines.pool needs its own sampler_id (the engine pool ends when that "
                                   "sampler leaves FINISHED)")
    settings = sshd(tunnel_user)
    gateway = None if settings is None else settings.get("gatewayports")
    if gateway == "yes":
        raise SessionHostError(f"this host's sshd runs with GatewayPorts yes for the tunnel user {tunnel_user!r}: the "
                               "engine nodes' reverse forwards (vLLM, whose dev-mode routes have no authentication, "
                               "and the engine agent) would listen on every interface, reachable from the sandboxes. "
                               "Set GatewayPorts no (or clientspecified) in sshd_config (and in any Match block of "
                               "that user) and reload sshd")
    if gateway is None:
        why = "no --tunnel-user given" if not tunnel_user else "sudo -n sshd -T -C did not answer"
        notes.append(f"sshd -T could not be read for the tunnel user ({why}): make sure sshd's GatewayPorts is not "
                     "yes; the session host checks at run time with ss -ltn that the engine port ranges listen on "
                     "127.0.0.1 only (an engine whose port listens elsewhere is taken out: "
                     "rl_session_host_engine_port_exposed)")
    elif str(settings.get("clientaliveinterval", "0")) in ("0", ""):
        notes.append(f"sshd's ClientAliveInterval is 0 for the tunnel user {tunnel_user!r}: the reverse forwards of "
                     "an engine node lost without a word stay bound here until TCP keepalive gives up (about two "
                     "hours); set ClientAliveInterval 15 and ClientAliveCountMax 4 (a Match User block) and reload "
                     "sshd")
    engines = ([f"{e.id} {e.vllm} / {e.agent}" for e in parsed.static] if parsed.static else
               [f"pool: vllm ports {parsed.pool.vllm_ports[0]}-{parsed.pool.vllm_ports[1]}, agent ports "
                f"{parsed.pool.agent_ports[0]}-{parsed.pool.agent_ports[1]}"])
    docker_note = f", docker {parsed.docker_host}" if parsed.docker_host else f", provider {parsed.provider}"
    public_note = f", public_base {parsed.proxy_public_base}" if parsed.proxy_public_base else ""
    notes.append(f"session host {parsed.host!r}: records proxy {parsed.proxy_listen}{public_note}{docker_note}, "
                 f"engines {'; '.join(engines)}")
    return strip(spec), notes


def main(argv: list[str] | None = None) -> int:
    parser = ExactArgumentParser(prog="python -m yeto.rl.engine.session_host_launch",
                                 description="check a session host's full spec here and write the spec it runs")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check")
    check.add_argument("--spec", required=True, help="the full sampler spec (with agentic.setup)")
    check.add_argument("--out", required=True, help="where to write the spec the host process runs")
    check.add_argument("--run-prefix", default=None, help="replaces __RUN_PREFIX__ in the spec")
    check.add_argument("--tunnel-user", default=None,
                       help="the engine pool's engine_tunnel.user: its sshd GatewayPorts is read (sudo -n sshd -T -C)")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_:
        return 0 if exit_.code in (0, None) else USAGE_EXIT_CODE
    from .session_host import SessionHostError  # noqa: PLC0415

    try:
        spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
        if not isinstance(spec, dict):
            raise SessionHostError(f"{args.spec}: the spec must be a JSON object")
        out, notes = prepare(spec, environ=os.environ, run_prefix=args.run_prefix, tunnel_user=args.tunnel_user,
                             sshd=lambda user: sshd_settings(user))
    except (OSError, ValueError) as error:  # SessionHostError is a ValueError, as a bad JSON
        print(f"[session-host] refused: {error}", file=sys.stderr, flush=True)
        return REFUSED_EXIT_CODE
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(target)
    for note in notes:
        print(f"[session-host] {note}", flush=True)
    print(f"[session-host] spec checked, written to {target}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
