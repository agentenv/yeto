"""Shared part of the HTTP-server engine adapters: one engine server process per
sampler instance, started on a release directory, checked for readiness with
a timeout, and stopped with a known exit-code rule.

Guards that apply to every server engine (A-INF §3):

* start timeout (item 15): a server that is not ready in ``start_timeout_s``
  is killed and reported with the adapter's ``hang_hint`` (910B: HCCL hang
  without error when the CANN libprofapi stub is missing);
* host memory (item 17): before a start, the host must have at least
  ``min_host_free_gib`` available (910B W4A8 stages int8 weights in host
  memory, peak about 610 GiB per the report);
* exit codes (item 13): an exit after :meth:`ServerEngine.stop` asked the
  server to stop is normal when the code is in ``exit_codes_after_stop`` (PPU
  SGLang TP8 exits 134 from ``pcclCommAbort``); any exit while serving is a
  failure;
* request timeouts on every HTTP call.

The process and HTTP layers are injected (``spawn``, ``http``) so CPU tests
drive the adapters without a server. Defaults: ``subprocess.Popen`` and httpx.

:class:`AttachedServer` is the other lifecycle: the adapter connects to a server
that runs elsewhere (started and replaced by the node's own lifecycle manager)
and never starts, signals or kills a process.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from yeto.rl.engine.sampler_checks import release_quant_format
from yeto.rl.engine.sampler_engine import (
    RELOAD_IN_PLACE,
    RELOAD_RESTART,
    EngineIdentity,
    EngineUnavailable,
    LoadReport,
    SamplerEngineError,
)

GIB = 1024 ** 3


class ServerHTTPError(SamplerEngineError):
    """Server response with a status code that callers can use for retry decisions."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class Process(Protocol):
    pid: int

    def poll(self) -> int | None: ...

    def send_signal(self, sig: int) -> None: ...

    def kill(self) -> None: ...

    def wait(self, timeout: float | None = None) -> int: ...


Spawn = Callable[[Sequence[str], Mapping[str, str]], Process]
# (method, url, json body or None, timeout seconds) -> (HTTP status, decoded JSON or None);
# an Http given request headers takes them as the keyword ``headers`` (httpx_call does)
Http = Callable[..., tuple[int, Any]]
# (method, url, json body or None, timeout seconds, on_event[, headers=]) -> (HTTP status, error data or None);
# invokes ``on_event(decoded_json_dict)`` for every SSE event while streaming HTTP 200.
HttpStream = Callable[..., tuple[int, Any]]


def _ignore_sigint() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def popen_spawn(argv: Sequence[str], env: Mapping[str, str]) -> Process:
    """Start the server with SIGINT ignored (inherited by its workers). A cloud
    reclaim (Modal ``container stop``) sends SIGINT to every process of the
    container: the island turns it into the reclaim marker and leaves after
    the round in progress, so the server must not die under that round
    (T-E2V eval-e2-verl-e2v-a). ``stop()`` still ends it with SIGTERM.

    The server runs in its own process group (its pid is the group id), so the
    island can end the server's workers with it and a later island process on
    the same machine can end a server an island killed with SIGKILL left behind
    (:func:`reap_stale_server`). The group's leader is :mod:`.parent_guard`
    (the returned process): it runs the server, forwards SIGTERM, exits with
    the server's status, and ends the whole group once this process is gone, so
    a SIGKILLed sampler no longer leaves its engine on the GPUs."""
    guard = [sys.executable, "-I", str(PARENT_GUARD), "--parent", str(os.getpid()), "--"]
    return subprocess.Popen([*guard, *argv], env={**os.environ, **env},  # noqa: S603
                            preexec_fn=_ignore_sigint,  # noqa: PLW1509 - only resets one signal
                            start_new_session=True)


PARENT_GUARD = Path(__file__).with_name("parent_guard.py")


def server_group_file(engine: str, port: int) -> Path:
    import tempfile  # noqa: PLC0415

    return Path(tempfile.gettempdir()) / f"yeto-{engine}-server-{int(port)}.pgid"


def process_cmdline(pid: int) -> list[str] | None:
    """The argv of a live process (None when it is gone or unreadable)."""
    try:
        raw = Path(f"/proc/{int(pid)}/cmdline").read_bytes()
    except FileNotFoundError:
        if Path("/proc/self/cmdline").exists():
            return None  # procfs present: the process is gone
        raw = None
    except OSError:
        return None
    if raw is not None:
        args = [a.decode(errors="replace") for a in raw.split(b"\0") if a]
        return args or None
    try:  # no procfs (macOS): ask ps
        out = subprocess.run(["ps", "-o", "command=", "-p", str(int(pid))],  # noqa: S603, S607
                             capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    text = out.stdout.strip()
    return text.split() if out.returncode == 0 and text else None


def is_engine_server(argv: Sequence[str] | None, engine: str, port: int) -> bool:
    """``argv`` is an ``engine`` server started with ``--port <port>``."""
    if not argv:
        return False
    args = list(argv)
    if not any(engine.lower() in arg.lower() for arg in args):
        return False
    want = str(int(port))
    for i, arg in enumerate(args):
        if arg == f"--port={want}" or (arg == "--port" and i + 1 < len(args) and args[i + 1] == want):
            return True
    return False


def reap_stale_server(engine: str, port: int, *, kill: Callable[[int, int], None] | None = None) -> int | None:
    """End the process group a SIGKILLed island left on this port.

    ``kill -9`` of a spot sampler process leaves its SGLang scheduler running
    (58.7 GiB of the H100's memory), so the next sampler process on the same VM
    cannot start its own server. The group id comes from the file the earlier
    island wrote at start; returns it when a group was signalled. The group is
    signalled only when its leader is alive and its command line names ``engine``
    and ``--port <port>``; otherwise (a reused pid) the file is removed and
    nothing is killed."""
    path = server_group_file(engine, port)
    try:
        pgid = int(path.read_text().strip())
    except (OSError, ValueError):
        return None
    path.unlink(missing_ok=True)
    if pgid <= 1 or not is_engine_server(process_cmdline(pgid), engine, port):
        # the leader is gone or the pid was reused by an unrelated process: only drop the file
        return None
    try:
        (kill or os.killpg)(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        return None
    return pgid


NON_DELIVERY_HEADER = "x-yeto-non-delivery"


def _is_non_delivery_header(headers: Any) -> bool:
    """True when a reverse proxy / gateway explicitly marked a 502/503 as
    rejected before forwarding to the inference engine."""
    if headers is None or not hasattr(headers, "get"):
        return False
    value = headers.get(NON_DELIVERY_HEADER)
    if value is None and hasattr(headers, "items"):
        for key, candidate in headers.items():
            if str(key).lower() == NON_DELIVERY_HEADER:
                value = candidate
                break
    return value is not None and str(value).strip().lower() in ("1", "true")


def is_non_delivery_data(data: Any) -> bool:
    """Whether an ``Http`` response payload carries the explicit Pre-Dispatch
    ``non_delivery`` marker (False when absent or not True)."""
    return isinstance(data, Mapping) and data.get("non_delivery") is True


def _httpx_transport(httpx_mod: Any) -> Any:
    """Linux HTTPTransport with TCP_NOTSENT_LOWAT socket_options, or None."""
    from yeto.protocol import tcp_notsent_lowat_socket_options  # noqa: PLC0415

    opts = tcp_notsent_lowat_socket_options()
    if not opts:
        return None
    return httpx_mod.HTTPTransport(socket_options=opts, trust_env=False)


def _httpx_api_unpatched(httpx_mod: Any, name: str) -> bool:
    """True when ``httpx.<name>`` is still the stock function (not monkeypatched by a test)."""
    api = getattr(httpx_mod, "_api", None)
    return api is not None and getattr(httpx_mod, name, None) is getattr(api, name, None)


def httpx_call(method: str, url: str, body: Any, timeout_s: float,
               headers: Mapping[str, str] | None = None) -> tuple[int, Any]:
    import httpx  # noqa: PLC0415 - optional on hosts that only run tests

    req_headers = dict(headers) if headers else None
    try:
        # engine control traffic is direct: an env proxy (e.g. all_proxy=socks5://) must not reroute or break it
        transport = _httpx_transport(httpx) if _httpx_api_unpatched(httpx, "request") else None
        if transport is not None:
            with httpx.Client(transport=transport, timeout=timeout_s, trust_env=False) as client:
                response = client.request(method, url, json=body, headers=req_headers)
        else:
            response = httpx.request(method, url, json=body, timeout=timeout_s, trust_env=False,
                                     headers=req_headers)
    except httpx.HTTPError as exc:
        non_delivery = isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout,
                                        httpx.PoolTimeout, httpx.ProxyError))
        return 0, {"error": f"{type(exc).__name__}: {exc}", "non_delivery": non_delivery}
    try:
        data: Any = response.json() if response.content else None
    except ValueError:
        data = {"error": response.text[:300]}
    if response.status_code >= 500:
        header_non_delivery = (response.status_code in (502, 503)
                               and _is_non_delivery_header(getattr(response, "headers", None)))
        if header_non_delivery:
            if isinstance(data, Mapping):
                data = {**data, "non_delivery": True}
            elif data is None:
                data = {"non_delivery": True}
            else:
                data = {"error": str(data)[:300], "non_delivery": True}
        elif isinstance(data, Mapping) and data.get("non_delivery"):
            data = {**data, "non_delivery": False}
    return response.status_code, data


def parse_sse_lines(lines: Iterable[str]) -> Iterator[dict[str, Any]]:
    """Parse an HTTP Server-Sent Events line stream into decoded JSON objects.

    Stops at ``data: [DONE]``, ignores SSE comments (``: ...``) and non-data
    fields, and raises :class:`SamplerEngineError` on malformed JSON payloads."""
    data_lines: list[str] = []

    def _flush() -> dict[str, Any] | None:
        if not data_lines:
            return None
        payload = "\n".join(data_lines).strip()
        data_lines.clear()
        if not payload or payload == "[DONE]":
            return None
        try:
            parsed = json.loads(payload)
        except ValueError as exc:
            raise SamplerEngineError(f"malformed SSE JSON payload: {payload[:200]!r}: {exc}") from None
        if not isinstance(parsed, dict):
            raise SamplerEngineError(f"SSE payload is not a JSON object: {type(parsed).__name__}")
        return parsed

    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line:
            event = _flush()
            if event is not None:
                yield event
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            value = line[5:]
            if value.startswith(" "):
                value = value[1:]
            if value.strip() == "[DONE]":
                data_lines.clear()
                return
            data_lines.append(value)
    event = _flush()
    if event is not None:
        yield event


def httpx_stream_sse(method: str, url: str, body: Any, timeout_s: float,
                     on_event: Callable[[dict[str, Any]], None],
                     headers: Mapping[str, str] | None = None) -> tuple[int, Any]:
    """Stream an SSE response via httpx, invoking ``on_event`` per JSON event.

    Returns ``(200, None)`` once the stream ends cleanly, ``(status, data)`` on
    non-200 HTTP responses, or ``(0, {"error": ..., "non_delivery": bool})`` on
    transport errors (``non_delivery`` is always False after HTTP 200 headers
    were received)."""
    import httpx  # noqa: PLC0415 - optional on hosts that only run tests

    req_headers = dict(headers) if headers else None
    transport = _httpx_transport(httpx)
    client_kw: dict[str, Any] = {"timeout": timeout_s, "trust_env": False}
    if transport is not None:
        client_kw["transport"] = transport
    started = False
    try:
        with httpx.Client(**client_kw) as client:
            with client.stream(method, url, json=body, headers=req_headers) as response:
                if response.status_code != 200:
                    raw = response.read()
                    try:
                        data: Any = json.loads(raw.decode("utf-8")) if raw else None
                    except ValueError:
                        data = {"error": raw.decode("utf-8", errors="replace")[:300]}
                    if response.status_code >= 500:
                        header_non_delivery = (
                            response.status_code in (502, 503)
                            and _is_non_delivery_header(getattr(response, "headers", None))
                        )
                        if header_non_delivery:
                            if isinstance(data, Mapping):
                                data = {**data, "non_delivery": True}
                            elif data is None:
                                data = {"non_delivery": True}
                            else:
                                data = {"error": str(data)[:300], "non_delivery": True}
                        elif isinstance(data, Mapping) and data.get("non_delivery"):
                            data = {**data, "non_delivery": False}
                    return response.status_code, data
                started = True
                for event in parse_sse_lines(response.iter_lines()):
                    on_event(event)
                return 200, None
    except httpx.HTTPError as exc:
        non_delivery = (not started) and isinstance(
            exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout, httpx.ProxyError))
        return 0, {"error": f"{type(exc).__name__}: {exc}", "non_delivery": non_delivery}


def httpx_get_text(url: str, timeout_s: float, headers: Mapping[str, str] | None = None) -> tuple[int, str]:
    """``GET url`` as text (0 and the error when nothing answered)."""
    import httpx  # noqa: PLC0415 - optional on hosts that only run tests

    req_headers = dict(headers) if headers else None
    try:
        transport = _httpx_transport(httpx) if _httpx_api_unpatched(httpx, "get") else None
        if transport is not None:
            with httpx.Client(transport=transport, timeout=timeout_s, trust_env=False) as client:
                response = client.get(url, headers=req_headers)
        else:
            response = httpx.get(url, timeout=timeout_s, trust_env=False, headers=req_headers)
    except httpx.HTTPError as exc:
        return 0, f"{type(exc).__name__}: {exc}"
    return response.status_code, response.text


HttpText = Callable[..., tuple[int, str]]  # (url, timeout seconds[, headers=]) -> (status, text)


def host_available_gib(meminfo: str = "/proc/meminfo") -> float | None:
    try:
        with open(meminfo, encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024 / GIB
    except (OSError, ValueError, IndexError):
        return None
    return None


@dataclass
class ServerConfig:
    """Settings every server adapter takes (run config / inventory, not code)."""

    base_dir: Path  # the weights the engine starts on before any release
    card_model: str
    device_family: str
    engine_version: str
    precision: str  # bf16 / w4a8 / mxfp4 ...
    quant_scheme: str  # the release scheme served (derived_from.scheme; bf16 for trained weights)
    topology: str
    max_model_len: int
    host: str = "127.0.0.1"
    port: int = 30000
    python: str = "python"
    extra_args: tuple[str, ...] = ()
    extra_env: Mapping[str, str] = field(default_factory=dict)
    start_timeout_s: float = 3600.0
    request_timeout_s: float = 3600.0
    stop_grace_s: float = 120.0
    min_host_free_gib: float | None = None
    expected_format: str | None = None  # quantization_config.format the release must carry
    in_place_reload: bool = False  # only after an on-card test passed

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"


class ServerEngine:
    """Base of the server adapters. Subclasses set ``ENGINE``, ``HANG_HINT``,
    ``EXIT_CODES_AFTER_STOP`` and implement ``argv``, ``env``, ``generate``,
    ``score``; optionally ``preflight`` and ``reload_in_place``."""

    ENGINE = "server"
    HANG_HINT = ""
    EXIT_CODES_AFTER_STOP: frozenset[int] = frozenset()
    REFUSED_FORMATS: frozenset[str] = frozenset()

    def __init__(self, config: ServerConfig, *, spawn: Spawn = popen_spawn, http: Http = httpx_call,
                 http_stream: HttpStream = httpx_stream_sse,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep,
                 host_free_gib: Callable[[], float | None] = host_available_gib) -> None:
        self.config = config
        self._spawn = spawn
        self._http = http
        self._http_stream = http_stream
        self._clock = clock
        self._sleep = sleep
        self._host_free_gib = host_free_gib
        self._process: Process | None = None
        self._stopping = False
        self._version: int | None = None
        self.last_exit: dict[str, Any] | None = None

    # ------------------------------------------------------------------ identity
    @property
    def identity(self) -> EngineIdentity:
        c = self.config
        return EngineIdentity(engine=self.ENGINE, engine_version=c.engine_version,
                              device_family=c.device_family, card_model=c.card_model,
                              precision=c.precision, quant_scheme=c.quant_scheme, topology=c.topology)

    @property
    def max_model_len(self) -> int:
        return int(self.config.max_model_len)

    # ------------------------------------------------------------------ subclass hooks
    def argv(self, model_dir: Path) -> list[str]:
        raise NotImplementedError

    def env(self) -> dict[str, str]:
        return dict(self.config.extra_env)

    def preflight(self, model_dir: Path) -> None:
        """Refuse a release or configuration the engine would serve wrongly."""
        self.check_format(model_dir)

    def reload_in_place(self, model_dir: Path, version: int) -> Mapping[str, Any] | None:
        """Load ``model_dir`` into the running server; may return LoadReport detail."""
        raise SamplerEngineError(f"{self.ENGINE}: in-place reload is not implemented")

    def after_ready(self) -> dict[str, Any]:
        """Work after the server is ready and before it is checked (warm-up)."""
        return {}

    # ------------------------------------------------------------------ guards
    def check_format(self, model_dir: Path) -> None:
        method, fmt = release_quant_format(model_dir)
        want = self.config.expected_format
        if fmt in self.REFUSED_FORMATS:
            raise SamplerEngineError(f"{model_dir}: quantization_config.format {fmt!r} is refused "
                                     f"by {self.ENGINE} (known to load wrong weights without error)")
        if want is not None and fmt != want:
            raise SamplerEngineError(f"{model_dir}: quantization_config.format is {fmt!r} "
                                     f"(quant_method {method!r}); this engine is configured for {want!r}")
        if want is None and self.config.quant_scheme == "bf16" and method is not None:
            raise SamplerEngineError(f"{model_dir}: a bf16 engine got a quantized checkpoint "
                                     f"({method}/{fmt})")

    def _check_host_memory(self) -> None:
        need = self.config.min_host_free_gib
        if need is None:
            return
        free = self._host_free_gib()
        if free is None or free < need:
            raise SamplerEngineError(f"{self.ENGINE}: host has {free} GiB available, the load needs "
                                     f">= {need} GiB (weight staging in host memory)")

    # ------------------------------------------------------------------ http
    def call(self, method: str, path: str, body: Any = None, timeout_s: float | None = None) -> Any:
        self._check_alive()
        status, data = self._http(method, f"{self.config.url}{path}", body,
                                  float(timeout_s or self.config.request_timeout_s))
        if status != 200:
            raise ServerHTTPError(status, f"{self.ENGINE} {method} {path}: HTTP {status}: {str(data)[:300]}")
        return data

    def call_stream(self, method: str, path: str, body: Any,
                    on_event: Callable[[dict[str, Any]], None],
                    timeout_s: float | None = None) -> None:
        self._check_alive()
        status, data = self._http_stream(method, f"{self.config.url}{path}", body,
                                         float(timeout_s or self.config.request_timeout_s), on_event)
        if status != 200:
            raise SamplerEngineError(f"{self.ENGINE} {method} {path} (stream): HTTP {status}: {str(data)[:300]}")

    def _check_alive(self) -> None:
        if self._process is None:
            raise SamplerEngineError(f"{self.ENGINE} is not running")
        code = self._process.poll()
        if code is not None and not self._stopping:
            self._end_group(self._process)  # the dead leader's TP workers still hold the GPUs
            self._process = None
            self._version = None
            self.last_exit = {"code": code, "during": "service", "normal": False}
            raise SamplerEngineError(f"{self.ENGINE} exited with code {code} while serving")

    # ------------------------------------------------------------------ lifecycle
    def start(self, release_dir: Path | None, version: int) -> LoadReport:
        model_dir = Path(release_dir) if release_dir is not None else Path(self.config.base_dir)
        began = self._clock()
        self._start_process(model_dir)
        self._wait_ready()
        detail = self.after_ready()
        self._version = int(version)
        return LoadReport(reload_mode=RELOAD_RESTART, pause_s=self._clock() - began,
                          detail={"model_dir": str(model_dir), **detail})

    def _start_process(self, model_dir: Path) -> None:
        self.preflight(model_dir)
        self.stop()
        if self._spawn is popen_spawn:
            # before the host memory check: a server an earlier island left holds host memory too
            stale = reap_stale_server(self.ENGINE, self.config.port)
            if stale is not None:
                print(f"[{self.ENGINE}-server] ended the process group {stale} an earlier island left "
                      f"on port {self.config.port}", flush=True)
        self._check_host_memory()
        self._stopping = False
        self._version = None
        self._process = self._spawn(self.argv(model_dir), self.env())
        if self._spawn is popen_spawn:
            server_group_file(self.ENGINE, self.config.port).write_text(str(self._process.pid))

    def run_worker(self, model_dir: Path | None = None, *, stop: Callable[[], bool] | None = None) -> None:
        """Non-head ranks have no HTTP server. Forward termination to the whole process group."""
        def terminate(signum: int, frame: Any) -> None:
            raise SystemExit(128 + signum)

        import threading

        handle_term = threading.current_thread() is threading.main_thread()
        if handle_term:
            old = signal.signal(signal.SIGTERM, terminate)
        try:
            self._start_process(model_dir or self.config.base_dir)
            assert self._process is not None
            while stop is None or not stop():
                try:
                    code = self._process.wait(timeout=None if stop is None else 1.0)
                except subprocess.TimeoutExpired:
                    continue
                if code:
                    raise SamplerEngineError(f"{self.ENGINE} distributed worker exited with code {code}")
                return
        finally:
            if handle_term:
                signal.signal(signal.SIGTERM, old)
            self.stop()

    def load(self, release_dir: Path, version: int) -> LoadReport:
        if not self.config.in_place_reload or self._process is None:
            return self.start(release_dir, version)
        self.preflight(Path(release_dir))
        began = self._clock()
        detail = self.reload_in_place(Path(release_dir), int(version)) or {}
        self._version = int(version)
        return LoadReport(reload_mode=RELOAD_IN_PLACE, pause_s=self._clock() - began,
                          detail={"model_dir": str(release_dir), **detail})

    def _wait_ready(self) -> None:
        deadline = self._clock() + float(self.config.start_timeout_s)
        while True:
            code = None if self._process is None else self._process.poll()
            if code is not None:
                # a leader that died while starting leaves its forked TP workers in its
                # group; once it is reaped reap_stale_server cannot find them any more
                self._end_group(self._process)
                self._process = None
                self.last_exit = {"code": code, "during": "start", "normal": False}
                raise SamplerEngineError(f"{self.ENGINE} exited with code {code} during start")
            status, _ = self._http("GET", f"{self.config.url}/health", None, 10.0)
            if status == 200:
                return
            if self._clock() >= deadline:
                self._kill()
                raise SamplerEngineError(f"{self.ENGINE} not ready after {self.config.start_timeout_s:g} s; "
                                         f"killed. {self.HANG_HINT}".strip())
            self._sleep(5.0)

    def _end_group(self, process: Process) -> None:
        """SIGKILL what is left of the server's process group (its pid is the group
        id under :func:`popen_spawn`): workers / schedulers the leader forked
        survive a SIGKILL of the leader alone and keep their GPU memory, and once
        the leader is gone :func:`reap_stale_server` can no longer find them."""
        if self._spawn is not popen_spawn:
            return
        try:
            os.killpg(int(process.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass

    def _kill(self) -> None:
        if self._process is not None:
            self._stopping = True
            self._end_group(self._process)
            self._process.kill()
            self._process.wait(timeout=30)
            self._process = None
            self._version = None

    def stop(self) -> None:
        """Ask the server to stop; an exit code in ``EXIT_CODES_AFTER_STOP`` is normal."""
        process, self._process = self._process, None
        self._version = None
        if process is None:
            return
        self._stopping = True
        code = process.poll()
        if code is None:
            process.send_signal(signal.SIGTERM)
            try:
                code = process.wait(timeout=self.config.stop_grace_s)
            except subprocess.TimeoutExpired:
                self._end_group(process)
                process.kill()
                code = process.wait(timeout=30)
        self._end_group(process)  # workers the leader's own shutdown left behind
        if self._spawn is popen_spawn:
            server_group_file(self.ENGINE, self.config.port).unlink(missing_ok=True)
        known = code in self.EXIT_CODES_AFTER_STOP
        self.last_exit = {"code": code, "during": "stop",
                          "normal": code in (0, -signal.SIGTERM) or known,
                          **({"note": "known exit code after stop"} if known else {})}

    def served_version(self) -> int | None:
        return self._version if self._process is not None else None

    # The servers report neither count; the post-load check then uses the
    # configured weight memory or fails (sampler_checks.PostLoadChecks).
    def loaded_expert_matrices(self) -> int | None:
        return None

    def weight_gib_per_card(self) -> float | None:
        return None


class _AttachedHandle:
    """The ``_process`` of an attached server: it stands for the remote server while
    the adapter is attached, so the shared code that asks ``_process is not None``
    reads "attached". It has no pid and no signal reaches anything through it."""

    def __init__(self, url: str) -> None:
        self.url = url

    def poll(self) -> int | None:
        return None

    def send_signal(self, sig: int) -> None:  # pragma: no cover - AttachedServer never signals
        raise SamplerEngineError(f"an attached server ({self.url}) is not signalled")

    def kill(self) -> None:  # pragma: no cover - AttachedServer never kills
        raise SamplerEngineError(f"an attached server ({self.url}) is not killed")

    def wait(self, timeout: float | None = None) -> int:  # pragma: no cover
        return 0


def _no_spawn(argv: Sequence[str], env: Mapping[str, str]) -> Process:
    raise SamplerEngineError("an attached server adapter starts no process")


class AttachedServer:
    """Mixin ahead of a :class:`ServerEngine` subclass: attach to a server that runs
    elsewhere at ``ServerConfig.url`` instead of spawning one.

    * ``start(release_dir, version)``: wait (up to ``start_timeout_s``) for ``GET
      /health``, run the adapter's ``after_ready`` and :meth:`verify_attached`, then
      serve ``release_dir`` as ``version``: the server is taken to serve
      ``base_dir`` when attached, so another directory is loaded with the in-place
      reload. Nothing is spawned; a server that never gets ready is reported, not
      killed;
    * ``load(release_dir, version)``: the in-place reload only (an attached adapter
      cannot restart the server; ``in_place_reload`` must be on). A reload path that
      asks for a restart fails the load instead;
    * ``stop()``: detach. The remote process keeps running and gets no signal;
    * the adapter is "alive" while attached: every HTTP call that gets no answer or
      an HTTP 5xx raises :class:`EngineUnavailable` (the router may send the same
      call elsewhere), a 4xx raises :class:`SamplerEngineError`. Where the spawning
      adapter kills a server it must not keep serving (a ``/resume`` that keeps
      failing, a failed check after a reload), the attached one detaches instead:
      every later call fails until ``start`` attaches again (after the lifecycle
      manager restarted the server);
    * :meth:`healthy` / :meth:`check_health`: one ``GET /health`` for the router.
      While attached it also compares :meth:`server_identity` with the one read at
      attach: a server that was restarted behind the adapter's back serves its start
      weights, not the version the adapter reports, so the adapter detaches
      (``served_version()`` becomes None) and the check fails until ``start``
      attaches again on the release. An identity that could not be read at attach is
      read again at every health check (the first reading is the baseline);
    * the abort and resume control calls (``/pause?mode=abort``, ``/resume``) time
      out after ``CONTROL_TIMEOUT_S`` (30 s), not ``request_timeout_s``; ``/resume``
      is sent also when the adapter detached during the reload (e.g. a stop), so the
      server is not left paused;
    * :meth:`rejoin`: back on a release after the router took the engine out without
      a detach, without attaching again (it keeps what it knows the server serves).

    ``release_dir`` / ``base_dir`` are paths on the machine the server runs on: the
    reload RPC passes them to the server as they are."""

    HEALTH_TIMEOUT_S = 10.0
    READY_POLL_S = 5.0
    # the abort and resume control calls: the turn switch's abort must not wait an hour
    # (request_timeout_s) on a server that does not answer
    CONTROL_TIMEOUT_S = 30.0
    CONTROL_PATHS = ("/pause?mode=abort", "/resume")
    # sent whenever the address is known, attached or not: a reload the adapter detached
    # from in the middle (e.g. a stop) must not leave its server paused
    UNGUARDED_PATHS = ("/resume",)
    WEIGHT_PATHS = ("/collective_rpc",)  # the requests of a reload that may write weights

    def __init__(self, *args: Any, **kw: Any) -> None:
        if "spawn" in kw:
            raise SamplerEngineError("an attached server adapter takes no spawn: it starts no process")
        http_text = kw.pop("http_text", httpx_get_text)
        super().__init__(*args, spawn=_no_spawn, **kw)  # type: ignore[call-arg]
        self._http_text: HttpText = http_text
        self._server_identity: dict[str, float | None] | None = None
        self._loading = False
        self._weights_touched = False  # a reload sent a weight-writing request
        self._model_dir: Path | None = None  # what the last start / load left the server serving
        self.detached: dict[str, Any] | None = None  # why the adapter detached itself (None: it did not)
        self.attached_info: dict[str, Any] = {}

    # ------------------------------------------------------------------ http
    def request_headers(self) -> Mapping[str, str] | None:
        """Headers sent with every request to the server (adapter hook, e.g. a key)."""
        return None

    def send(self, method: str, url: str, body: Any, timeout_s: float,
             headers: Mapping[str, str] | None = None) -> tuple[int, Any]:
        """One request through the adapter's ``http`` with ``headers`` (default
        :meth:`request_headers`); ``(status, data)``, status 0 when nothing answered."""
        headers = self.request_headers() if headers is None else headers
        if headers:
            return self._http(method, url, body, timeout_s, headers=headers)
        return self._http(method, url, body, timeout_s)

    def send_stream(self, method: str, url: str, body: Any, timeout_s: float,
                    on_event: Callable[[dict[str, Any]], None],
                    headers: Mapping[str, str] | None = None) -> tuple[int, Any]:
        """One streaming SSE request through ``http_stream`` with ``headers``."""
        headers = self.request_headers() if headers is None else headers
        if headers:
            return self._http_stream(method, url, body, timeout_s, on_event, headers=headers)
        return self._http_stream(method, url, body, timeout_s, on_event)

    def call_stream(self, method: str, path: str, body: Any,
                    on_event: Callable[[dict[str, Any]], None],
                    timeout_s: float | None = None,
                    headers: Mapping[str, str] | None = None) -> None:
        if path not in self.UNGUARDED_PATHS:
            self._check_alive()
        timeout = float(timeout_s or self.config.request_timeout_s)
        status, data = self.send_stream(method, f"{self.config.url}{path}", body, timeout, on_event, headers)
        if status == 0 or status >= 500:
            non_delivery = is_non_delivery_data(data) and (status == 0 or status in (502, 503))
            raise EngineUnavailable(
                f"{self.ENGINE} at {self.config.url} {method} {path} (stream): "
                f"{'no answer' if status == 0 else f'HTTP {status}'}: {str(data)[:300]}",
                status=status, non_delivery=non_delivery)
        if status != 200:
            raise SamplerEngineError(f"{self.ENGINE} {method} {path} (stream): HTTP {status}: {str(data)[:300]}")

    def call(self, method: str, path: str, body: Any = None, timeout_s: float | None = None,
             headers: Mapping[str, str] | None = None) -> Any:
        if path not in self.UNGUARDED_PATHS:
            self._check_alive()
        timeout = float(timeout_s or self.config.request_timeout_s)
        if path in self.CONTROL_PATHS:
            timeout = min(timeout, float(self.CONTROL_TIMEOUT_S))
        if self._loading and self.writes_weights(path, body):
            self._weights_touched = True  # set before sending: an unanswered write may have landed
        status, data = self.send(method, f"{self.config.url}{path}", body, timeout, headers)
        if status == 0 or status >= 500:
            non_delivery = is_non_delivery_data(data) and (status == 0 or status in (502, 503))
            raise EngineUnavailable(f"{self.ENGINE} at {self.config.url} {method} {path}: "
                                    f"{'no answer' if status == 0 else f'HTTP {status}'}: {str(data)[:300]}",
                                    status=status, non_delivery=non_delivery)
        if status != 200:
            raise SamplerEngineError(f"{self.ENGINE} {method} {path}: HTTP {status}: {str(data)[:300]}")
        return data

    def writes_weights(self, path: str, body: Any) -> bool:
        """Whether a request of a reload may write weights (adapter hook; default:
        every ``WEIGHT_PATHS`` request): a reload that fails after one leaves the
        served weights unknown (:meth:`reload_failed`)."""
        return path in self.WEIGHT_PATHS

    def _check_alive(self) -> None:
        if self._process is None:
            why = f" ({self.detached['reason']})" if self.detached else ""
            raise EngineUnavailable(f"{self.ENGINE} at {self.config.url} is not attached{why}",
                                    non_delivery=True)

    def check_health(self, timeout_s: float | None = None) -> None:
        """One ``GET /health``; raises :class:`EngineUnavailable` unless it answers 200.
        While attached, a server whose identity changed (it restarted) detaches the
        adapter and fails the check."""
        status, data = self.send("GET", f"{self.config.url}/health", None, float(timeout_s or self.HEALTH_TIMEOUT_S))
        if status != 200:
            non_delivery = is_non_delivery_data(data) and (status == 0 or status in (502, 503))
            raise EngineUnavailable(f"{self.ENGINE} at {self.config.url} /health: "
                                    f"{'no answer' if status == 0 else f'HTTP {status}'}: {str(data)[:200]}",
                                    status=status, non_delivery=non_delivery)
        if self._process is None:
            return
        known = self._server_identity
        now = self.server_identity()
        if now is None:
            return  # no reading this time: nothing to compare
        if known is None:
            self._server_identity = now  # unreadable at attach: the baseline from the first reading
            return
        why = self.restarted(known, now)
        if why:
            self._process, self._version = None, None
            self.detached = {"reason": f"the server restarted ({why}); it serves its start weights"}
            print(f"[{self.ENGINE}-attached] detached from {self.config.url}: {self.detached['reason']}", flush=True)
            raise EngineUnavailable(f"{self.ENGINE} at {self.config.url}: {self.detached['reason']}", status=200)
        self._server_identity = now

    def server_identity(self) -> dict[str, float | None] | None:
        """What tells one server process from the next (adapter hook): ``start_time``
        (the process start time) and ``counter`` (a counter that only grows while the
        process lives); None: the server tells neither."""
        return None

    @staticmethod
    def restarted(known: Mapping[str, float | None], now: Mapping[str, float | None]) -> str | None:
        """Why ``now`` is another server process than ``known`` (None: the same one):
        another start time, or a counter that went down."""
        if known.get("start_time") is not None and now.get("start_time") is not None \
                and known["start_time"] != now["start_time"]:
            return f"process start time {known['start_time']} -> {now['start_time']}"
        if known.get("counter") is not None and now.get("counter") is not None \
                and float(now["counter"]) < float(known["counter"]):  # type: ignore[arg-type]
            return f"counter went down {known['counter']} -> {now['counter']}"
        return None

    def after_attach(self) -> dict[str, Any]:
        """Work once attached and checked, before a release is reloaded (adapter hook)."""
        return {}

    def attached_serves(self) -> Path | None:
        """What the server serves once attached (adapter hook): ``base_dir`` unless
        the adapter knows better; None: unknown (any release is reloaded)."""
        return Path(self.config.base_dir)

    def reload_failed(self) -> None:
        """A reload failed after it sent a weight-writing request: what the server
        serves is unknown (adapter hook). A reload refused or failed before that
        leaves the served weights as they were."""

    def currently_serves(self) -> Path | None:
        """What the attached server serves now as far as the adapter knows (adapter
        hook; None: unknown): the directory of the last start / load."""
        return self._model_dir

    def restart_detection(self) -> str:
        """How a restart behind the adapter's back is told (the start report):
        ``process_start_time``, ``counter-weak`` (only a counter that grows within one
        process: a restart is missed when the new process passed the old count before
        the next check), or ``unavailable`` (read again at every health check)."""
        known = self._server_identity or {}
        if known.get("start_time") is not None:
            return "process_start_time"
        if known.get("counter") is not None:
            return "counter-weak"
        return "unavailable"

    def healthy(self) -> bool:
        """Attached and ``/health`` answers 200 (never raises)."""
        if self._process is None:
            return False
        try:
            self.check_health()
        except EngineUnavailable:
            return False
        return True

    def verify_attached(self) -> dict[str, Any]:
        """Check that the attached server is the one configured (adapter hook; may
        refuse with :class:`SamplerEngineError`); returns load-report detail."""
        return {}

    # ------------------------------------------------------------------ lifecycle
    def start(self, release_dir: Path | None, version: int) -> LoadReport:
        if self._loading:
            raise SamplerEngineError(f"{self.ENGINE} at {self.config.url} is attached, not started by this adapter: "
                                     f"the reload asked for a restart onto {release_dir}, which only the server's "
                                     "lifecycle manager can do")
        began = self._clock()
        model_dir = Path(release_dir) if release_dir is not None else Path(self.config.base_dir)
        self._process, self._version, self._server_identity = None, None, None
        self.preflight(model_dir)
        try:
            detail = self.attach_checked()
            reload_mode = RELOAD_RESTART  # nothing reloaded: the server serves what it started on
            if model_dir != self.attached_serves():
                detail.update(self._reload(model_dir, int(version), checked=True))
                reload_mode = RELOAD_IN_PLACE
        except BaseException:
            self._version = None
            raise
        self._model_dir = model_dir
        self._version = int(version) if self._process is not None else None  # detached meanwhile (a stop)
        return LoadReport(reload_mode=reload_mode, pause_s=self._clock() - began,
                          detail={"model_dir": str(model_dir), **detail})

    def rejoin(self, release_dir: Path | None, version: int) -> LoadReport:
        """Serve ``release_dir`` again after the router took the engine out on its own
        (a failed call or health check) without the adapter detaching: the adapter has
        kept watching the same server, so it does not attach again (that would forget
        what the server serves): one health check (which also compares the server
        identity), then nothing when the server already serves ``release_dir``, else
        the in-place reload from what it serves. A detached adapter, or a server that
        restarted, attaches again (:meth:`start`)."""
        if self._process is None:
            return self.start(release_dir, version)
        try:
            self.check_health()
        except EngineUnavailable:
            if self._process is None:  # it restarted behind the adapter's back
                return self.start(release_dir, version)
            raise
        model_dir = Path(release_dir) if release_dir is not None else Path(self.config.base_dir)
        if model_dir == self.currently_serves():
            self._version = int(version)
            return LoadReport(reload_mode=RELOAD_IN_PLACE, pause_s=0.0,
                              detail={"model_dir": str(model_dir), "rejoined": "serves it already"})
        report = self.load(model_dir, version)
        return LoadReport(reload_mode=report.reload_mode, pause_s=report.pause_s,
                          detail={**report.detail, "rejoined": "reloaded in place"})

    def attach_checked(self) -> dict[str, Any]:
        """Attach to the configured server and check it, without reloading: wait for
        ``/health`` (up to ``start_timeout_s``), attach, then :meth:`after_ready`,
        :meth:`verify_attached`, read the server identity (restart detection) and
        :meth:`after_attach`. Returns the load-report detail; an adapter that first
        brings up its own side (e.g. an agent) calls it from its ``start``. The served
        version is unset until the caller sets it."""
        self._process, self._version, self._server_identity = None, None, None
        self._wait_attached()
        self._process = _AttachedHandle(self.config.url)
        self.detached = None
        detail = {"attached": self.config.url, **self.after_ready(), **self.verify_attached()}
        self._server_identity = self.server_identity()
        detail["restart_detection"] = self.restart_detection()
        detail.update(self.after_attach())
        return detail

    def load(self, release_dir: Path, version: int) -> LoadReport:
        if not self.config.in_place_reload:
            raise SamplerEngineError(f"{self.ENGINE} at {self.config.url} is attached: it reloads in place only "
                                     "(set server.in_place_reload)")
        if self._process is None:
            return self.start(release_dir, version)
        began = self._clock()
        detail = self._reload(Path(release_dir), int(version))
        self._model_dir = Path(release_dir)
        self._version = int(version) if self._process is not None else None  # detached meanwhile (a stop)
        return LoadReport(reload_mode=RELOAD_IN_PLACE, pause_s=self._clock() - began,
                          detail={"model_dir": str(release_dir), **detail})

    def _reload(self, model_dir: Path, version: int, *, checked: bool = False) -> dict[str, Any]:
        if not self.config.in_place_reload:
            raise SamplerEngineError(f"{self.ENGINE} at {self.config.url} is attached and serves "
                                     f"{self.config.base_dir}; serving {model_dir} needs server.in_place_reload")
        if not checked:
            self.preflight(model_dir)
        self._loading, self._weights_touched = True, False
        try:
            return dict(self.reload_in_place(model_dir, version) or {})
        except BaseException:
            if self._weights_touched:
                self._model_dir = None
                self.reload_failed()
            raise
        finally:
            self._loading = False

    def _wait_attached(self) -> None:
        deadline = self._clock() + float(self.config.start_timeout_s)
        while True:
            try:
                self.check_health()
                return
            except EngineUnavailable as error:
                if self._clock() >= deadline:
                    raise EngineUnavailable(f"{self.ENGINE} at {self.config.url} not ready after "
                                            f"{self.config.start_timeout_s:g} s: {error}",
                                            status=error.status, non_delivery=error.non_delivery) from None
            self._sleep(self.READY_POLL_S)

    def _end_group(self, process: Process) -> None:
        return  # no process group of ours

    def _kill(self) -> None:
        """Detach where a spawning adapter kills the server: the remote server is not
        ours to kill, so every later call fails until ``start`` attaches again."""
        if self._process is not None:
            self._process, self._version = None, None
            self.detached = {"reason": "the server must not keep serving (see the log); restart it and attach again"}
            print(f"[{self.ENGINE}-attached] detached from {self.config.url}: {self.detached['reason']}", flush=True)

    def stop(self) -> None:
        """Detach; the remote server keeps running and gets no signal."""
        if self._process is None:
            return
        self._process, self._version = None, None
        self.last_exit = {"code": None, "during": "stop", "normal": True, "note": "detached, server left running"}
