"""Process entry of the engine agent (``python -m yeto.rl.engine.engine_agent_entry
--spec SPEC.json``): the HTTP surface of :class:`~.engine_agent.EngineAgent` on an
engine node of a session host.

The spec is an engine sampler spec's node half (:mod:`.engine_sampler_entry`):

* ``engine`` (with the optional ``platform`` / ``rollout_fields``): how the agent
  runs the node's engine (``build_engine``; the ROCm card check and the adapter's
  other start checks apply as on a sampler); ``rollout_quant`` is applied first;
* ``sampling`` (optional): only for the score_centering check of a top-K engine
  (the spec's sampling and the environment the engine server inherits);
* ``store`` / ``release_dir``: the release store the agent downloads from (the
  delta mirror of a sampler, ``release_delta.default_mirror``);
* ``base_dir``, ``base_version``, ``start_on_latest``, ``checks``,
  ``expert_selection_sha256``, ``expert_trainable_sha256``: as on a sampler;
  ``max_consecutive_load_failures`` and the ``vram_guard`` limits are the sampler
  breakers (``breakers`` section or the spec keys);
* ``event_tape``: the agent's tape (one file per incarnation, as a sampler's);
* ``engine_agent``: ``{"engine_id", "port", "secret": {"path"}, "poll_s"}``. The
  server binds 127.0.0.1 only (the host reaches it through the node's reverse
  tunnel); every request must carry the secret (the file's content, stripped) in
  the ``X-Yeto-Agent-Secret`` header: none answers 401, another 403.

RPC (JSON bodies and answers; an error answer is ``{"error_kind", "message", ...}``):

* ``GET /agent/state``: :meth:`~.engine_agent.EngineAgent.state`;
* ``POST /agent/prefetch {"record", "from_store"?}``: start the background
  download (202) and answer what ``ready`` answers;
* ``GET /agent/ready?seq=N``: ``on_disk``, ``downloading``, ``error_kind``
  (``incomplete`` / ``delta`` / ``digest`` / ``download`` / ``fatal``);
* ``POST /agent/load {"record"}``: load and check a release on disk (409
  ``not_on_disk`` when its files are not; 422 ``not_loaded`` with the loader's
  ``reason`` when it refused it or a check failed; 503 ``fatal`` when the agent
  goes down);
* ``POST /agent/attach {"record" | null, "version"?}``: serve the release (null:
  the start weights), checked; 202 while it downloads (call again);
* ``POST /agent/mark_served {"seq"}``: drop the other downloads;
* ``POST /agent/debug/kill-engine``: kill the engine process as a crash would;
  served only when ``YETO_ENGINE_AGENT_DEBUG=1`` (404 otherwise).

The process exits 0 on SIGTERM / SIGINT (the engine is stopped), 1 when the agent
went fatal or the engine did not start checked, 2 on a refused spec.
"""

from __future__ import annotations

import hmac
import json
import os
import signal
import sys
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from yeto.exact_argparse import ExactArgumentParser

from .engine_agent import (
    DEBUG_ENV,
    DEFAULT_POLL_S,
    ERROR,
    SECRET_HEADER,
    AgentError,
    AgentStartError,
    EngineAgent,
)

AGENT_SECTION = "engine_agent"
LISTEN_HOST = "127.0.0.1"
FATAL_EXIT_CODE = 1
SPEC_EXIT_CODE = 2
FATAL_GRACE_S = 1.0  # the answer that made the agent fatal goes out before the server stops
MAX_BODY_BYTES = 16 << 20
SPEC_REJECTED_MARKER = "[engine-agent] spec rejected:"


class AgentSpecError(ValueError):
    """The agent spec is incomplete or contradicts itself."""


@dataclass(frozen=True)
class AgentSettings:
    engine_id: str
    port: int
    secret_path: Path
    poll_s: float = DEFAULT_POLL_S


def agent_settings(spec: Mapping[str, Any]) -> AgentSettings:
    """The ``engine_agent`` section (module doc)."""
    section = spec.get(AGENT_SECTION)
    if not isinstance(section, Mapping):
        raise AgentSpecError(f"spec.{AGENT_SECTION} is required (engine_id, port, secret.path)")
    unknown = set(section) - {"engine_id", "port", "secret", "poll_s", "host"}
    if unknown:
        raise AgentSpecError(f"spec.{AGENT_SECTION}: unknown keys {sorted(unknown)}")
    if section.get("host", LISTEN_HOST) != LISTEN_HOST:
        raise AgentSpecError(f"spec.{AGENT_SECTION}.host: the agent binds {LISTEN_HOST} only (the host reaches it "
                             f"through the node's reverse tunnel), got {section.get('host')!r}")
    engine_id = section.get("engine_id")
    if not isinstance(engine_id, str) or not engine_id:
        raise AgentSpecError(f"spec.{AGENT_SECTION}.engine_id must be a non-empty string")
    port = section.get("port")
    if isinstance(port, bool) or not isinstance(port, int) or not 0 <= port <= 65535:
        raise AgentSpecError(f"spec.{AGENT_SECTION}.port must be a TCP port, got {port!r}")
    secret = section.get("secret")
    if not isinstance(secret, Mapping) or not secret.get("path"):
        raise AgentSpecError(f"spec.{AGENT_SECTION}.secret must be {{\"path\": <file>}}")
    poll_s = section.get("poll_s", DEFAULT_POLL_S)
    if isinstance(poll_s, bool) or not isinstance(poll_s, (int, float)) or poll_s <= 0:
        raise AgentSpecError(f"spec.{AGENT_SECTION}.poll_s must be > 0, got {poll_s!r}")
    return AgentSettings(engine_id=engine_id, port=int(port), secret_path=Path(str(secret["path"])).expanduser(),
                         poll_s=float(poll_s))


def read_secret(path: str | os.PathLike[str]) -> str:
    """The shared secret: the file's content, stripped (never printed)."""
    try:
        value = Path(path).expanduser().read_text(encoding="utf-8").strip()
    except OSError as error:
        raise AgentSpecError(f"cannot read the agent secret file {path}: {error.strerror or error}") from None
    if not value:
        raise AgentSpecError(f"the agent secret file {path} is empty")
    return value


def check_agent_spec(spec: Mapping[str, Any]) -> AgentSettings:
    """What the spec alone decides (no file, no store, no engine)."""
    settings = agent_settings(spec)
    if not isinstance(spec.get("engine"), Mapping):
        raise AgentSpecError("spec.engine is required (how the agent runs the node's engine)")
    if not spec.get("store"):
        raise AgentSpecError("spec.store is required (the release store the agent downloads from)")
    if not spec.get("event_tape"):
        raise AgentSpecError("spec.event_tape is required")
    return settings


def agent_releases(spec: Mapping[str, Any], environ: Mapping[str, str] | None = None) -> Any:
    """The release store of ``spec`` (as a sampler's r2 data path opens it)."""
    from .policy_release import RELEASE_DIR, PolicyReleaseStore  # noqa: PLC0415
    from .release_delta import default_mirror  # noqa: PLC0415
    from .resume import store_for  # noqa: PLC0415

    store = str(spec["store"])
    return PolicyReleaseStore(store_for(store, environ=environ), release_dir=str(spec.get("release_dir") or RELEASE_DIR),
                              mirror=default_mirror(environ, store=store))


def tape_writer(path: str | os.PathLike[str], engine_id: str) -> Callable[..., None]:
    from yeto.rl.event_echo import append_record  # noqa: PLC0415

    tape = Path(path).expanduser()
    tape.parent.mkdir(parents=True, exist_ok=True)

    def emit(event: str, **fields: Any) -> None:
        append_record(tape, {"engine_id": engine_id, "time_unix": time.time(), "event": event, **fields})

    return emit


# ---------------------------------------------------------------------- http

def _handler(agent: EngineAgent, secret: str, debug: bool) -> type[BaseHTTPRequestHandler]:
    expected = secret.encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        server_version = "yeto-engine-agent"
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - BaseHTTPRequestHandler's name
            return

        def _answer(self, status: int, body: Any) -> None:
            data = json.dumps(body, sort_keys=True, default=str).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authorized(self) -> bool:
            given = self.headers.get(SECRET_HEADER)
            if given is None:
                self._answer(401, {"error_kind": "unauthorized", "message": f"{SECRET_HEADER} header missing"})
                return False
            if not hmac.compare_digest(given.encode("utf-8"), expected):
                self._answer(403, {"error_kind": "forbidden", "message": f"{SECRET_HEADER} does not match"})
                return False
            return True

        def _body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY_BYTES:
                raise AgentError(413, ERROR, f"body of {length} bytes is too large")
            raw = self.rfile.read(length) if length else b""
            if not raw:
                return {}
            try:
                doc = json.loads(raw)
            except ValueError as error:
                raise AgentError(400, ERROR, f"body is not JSON: {error}") from None
            if not isinstance(doc, dict):
                raise AgentError(400, ERROR, "body must be a JSON object")
            return doc

        def _route(self, method: str) -> None:
            if not self._authorized():
                if method == "POST":  # the unread body would be taken for the next request
                    self.close_connection = True
                return
            url = urlsplit(self.path)
            try:
                body = self._body() if method == "POST" else {}
                status, answer = route(agent, method, url.path, parse_qs(url.query), body, debug=debug)
            except AgentError as error:
                status, answer = error.status, error.body
            except Exception as error:  # noqa: BLE001 - a 500 answer, never a dead handler
                status, answer = 500, {"error_kind": ERROR, "message": f"{type(error).__name__}: {error}"[:600]}
            self._answer(status, answer)

        def do_GET(self) -> None:  # noqa: N802 - http.server's name
            self._route("GET")

        def do_POST(self) -> None:  # noqa: N802 - http.server's name
            self._route("POST")

    return Handler


def _seq(value: Any) -> int:
    if isinstance(value, list):
        value = value[0] if value else None
    try:
        return int(value)
    except (TypeError, ValueError):
        raise AgentError(400, ERROR, f"seq must be an integer, got {value!r}") from None


def route(agent: EngineAgent, method: str, path: str, query: Mapping[str, Any], body: Mapping[str, Any], *,
          debug: bool) -> tuple[int, Any]:
    """One authorized request -> ``(status, answer)``; raises :class:`AgentError`."""
    if method == "GET" and path == "/agent/state":
        return 200, agent.state()
    if method == "GET" and path == "/agent/ready":
        return 200, agent.ready(_seq(query.get("seq")))
    if method == "POST" and path == "/agent/prefetch":
        return 202, agent.prefetch(body.get("record"), from_store=bool(body.get("from_store", False)))
    if method == "POST" and path == "/agent/load":
        return 200, agent.load(body.get("record"))
    if method == "POST" and path == "/agent/attach":
        version = body.get("version")
        return agent.attach(body.get("record"), None if version is None else _seq(version))
    if method == "POST" and path == "/agent/mark_served":
        return 200, agent.mark_served(_seq(body.get("seq")))
    if method == "POST" and path == "/agent/debug/kill-engine" and debug:
        return 200, agent.kill_engine()
    raise AgentError(404, "not_found", f"no {method} {path}")


def make_server(agent: EngineAgent, *, port: int, secret: str, debug: bool = False,
                host: str = LISTEN_HOST) -> ThreadingHTTPServer:
    """The agent's HTTP server on ``host:port`` (127.0.0.1 only; port 0: any free one)."""
    if host != LISTEN_HOST:
        raise AgentSpecError(f"the engine agent binds {LISTEN_HOST} only, not {host!r}")
    if not secret:
        raise AgentSpecError("the engine agent needs a non-empty secret")
    server = ThreadingHTTPServer((host, int(port)), _handler(agent, secret, debug))
    server.daemon_threads = True
    return server


def debug_enabled(environ: Mapping[str, str]) -> bool:
    return str(environ.get(DEBUG_ENV) or "").strip() == "1"


# ---------------------------------------------------------------------- run

def build_agent(spec: Mapping[str, Any], *, environ: Mapping[str, str], incarnation: str,
                emit: Callable[..., None], engine: Any = None, releases: Any = None,
                on_fatal: Callable[[str], None] | None = None) -> EngineAgent:
    """The agent of ``spec``: its engine (``build_engine``, then the score_centering
    check against the environment the engine server inherits), store and loader."""
    from .engine_sampler_entry import SamplerSpecError, build_engine, check_score_centering  # noqa: PLC0415
    from .sampler_breakers import spec_breakers  # noqa: PLC0415

    settings = agent_settings(spec)
    try:
        if engine is None:
            engine = build_engine(spec)
        check_score_centering(spec, engine, environ)
    except SamplerSpecError as error:
        raise AgentSpecError(str(error)) from None
    limits = spec_breakers(spec)
    from .sampler_checks import PostLoadChecks  # noqa: PLC0415

    return EngineAgent(
        engine, agent_releases(spec, environ) if releases is None else releases,
        engine_id=settings.engine_id, incarnation=incarnation, emit=emit,
        checks=PostLoadChecks(**dict(spec.get("checks") or {})),
        base_dir=spec.get("base_dir"), base_version=int(spec.get("base_version", 0)),
        start_on_latest=bool(spec.get("start_on_latest", False)),
        max_consecutive_load_failures=limits.get("sampler.load_failures.max_consecutive_n"),
        expected_selection_sha256=None if spec.get("expert_selection_sha256") is None
        else str(spec["expert_selection_sha256"]),
        expected_trainable_sha256=None if spec.get("expert_trainable_sha256") is None
        else str(spec["expert_trainable_sha256"]),
        poll_s=settings.poll_s, on_fatal=on_fatal)


def default_resource_sampler(spec: Mapping[str, Any]) -> Callable[[Callable[..., None]], Any]:
    """The card telemetry with the high-VRAM alert of an engine sampler
    (``vram_guard.VramWatch``; the ``sampler.vram_guard`` breakers)."""
    from .sampler_breakers import spec_breakers  # noqa: PLC0415
    from .telemetry import ResourceSampler  # noqa: PLC0415
    from .vram_guard import VramWatch  # noqa: PLC0415

    limits = spec_breakers(spec)

    def start(sink: Callable[..., None]) -> Any:
        emit_ = lambda event, **fields: sink(event, **fields)  # noqa: E731
        watch = VramWatch(emit_, high_frac=limits.get("sampler.vram_guard.high_frac_ratio"),
                          realert_s=limits.get("sampler.vram_guard.realert_s"))
        interval_s = limits.get("sampler.vram_guard.interval_s")
        kw = {"interval_s": interval_s} if interval_s else {}
        return ResourceSampler(emit_, vram_watch=watch, **kw).start()

    return start


def run(spec: Mapping[str, Any], *, environ: Mapping[str, str] | None = None, incarnation: str | None = None,
        engine: Any = None, releases: Any = None, stop: threading.Event | None = None,
        resource_sampler: Callable[[Callable[..., None]], Any] | None = None,
        on_server: Callable[[ThreadingHTTPServer, EngineAgent], None] | None = None) -> int:
    """Serve the agent until ``stop`` is set (0) or the agent goes fatal (1). The
    server is up before the engine starts (``state`` answers during a long start);
    an engine that does not start checked ends the process (1). ``engine`` /
    ``releases`` / ``resource_sampler``: injected parts (tests); ``on_server(server,
    agent)`` sees the bound server."""
    from .engine_sampler_entry import apply_rollout_quant, incarnation_tape  # noqa: PLC0415
    from .sampler_resume import new_incarnation  # noqa: PLC0415

    env = os.environ if environ is None else environ
    try:
        spec = apply_rollout_quant(spec)
    except ValueError as error:
        raise AgentSpecError(str(error)) from None
    settings = check_agent_spec(spec)
    secret = read_secret(settings.secret_path)
    incarnation = incarnation or new_incarnation()
    emit = tape_writer(incarnation_tape(spec["event_tape"], incarnation), settings.engine_id)
    stop = stop or threading.Event()
    agent = build_agent(spec, environ=env, incarnation=incarnation, emit=emit, engine=engine, releases=releases,
                        on_fatal=lambda reason: stop.set())
    server = make_server(agent, port=settings.port, secret=secret, debug=debug_enabled(env))
    serving = threading.Thread(target=server.serve_forever, name="engine-agent-http", daemon=True)
    serving.start()
    print(f"[engine-agent] {settings.engine_id} (incarnation {incarnation}) listening on "
          f"{LISTEN_HOST}:{server.server_address[1]}", flush=True)
    if on_server is not None:
        on_server(server, agent)
    telemetry = (default_resource_sampler(spec) if resource_sampler is None else resource_sampler)(emit)
    code = 0
    try:
        try:
            agent.boot()
        except AgentStartError as error:
            print(f"[engine-agent] {error}", file=sys.stderr, flush=True)
            emit("rl_engine_agent_start_failed", engine_id=settings.engine_id, error=str(error)[:600])
            return FATAL_EXIT_CODE
        agent.start_monitor()
        stop.wait()
        if agent.fatal is not None:
            from .sampler_breakers import stop_reason_of  # noqa: PLC0415

            print(f"[engine-agent] fatal: {agent.fatal}", file=sys.stderr, flush=True)
            tripped = None if agent.fatal_error is None else stop_reason_of(agent.fatal_error)
            if tripped is not None:
                print(f"[engine-agent] stopped: stop_reason={tripped}", file=sys.stderr, flush=True)
            time.sleep(FATAL_GRACE_S)
            code = FATAL_EXIT_CODE
    finally:
        server.shutdown()
        server.server_close()
        agent.stop()
        if telemetry is not None:
            try:
                telemetry.stop()
            except Exception:  # noqa: BLE001 - stopping
                pass
    return code


def main(argv: list[str] | None = None) -> int:
    parser = ExactArgumentParser(prog="python -m yeto.rl.engine.engine_agent_entry",
                                 description="run the engine agent of a session host's engine node")
    parser.add_argument("--spec", required=True, help="the agent spec JSON (module doc)")
    args = parser.parse_args(argv)
    from .engine_sampler_entry import SamplerSpecError, load_spec  # noqa: PLC0415

    stop = threading.Event()

    def on_signal(signum: int, frame: Any) -> None:
        stop.set()

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    try:
        return run(load_spec(args.spec), stop=stop)
    except (AgentSpecError, SamplerSpecError) as error:
        print(f"{SPEC_REJECTED_MARKER} {error}", file=sys.stderr, flush=True)
        return SPEC_EXIT_CODE


if __name__ == "__main__":
    raise SystemExit(main())
