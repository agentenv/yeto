"""SSH reach to National Compute nodes through the workspace gateway.

A leased node's port 22 answers only inside National Compute (the workspace
reaches it, the launcher host does not). The workspace gateway forwards HTTP
upgrades on an opened port (``port.open`` + the ``gardengate_port`` cookie), so
``relay.mjs`` runs in the workspace as a WebSocket -> TCP relay and this module
is the ``ProxyCommand`` on the launcher host: ``ssh`` (and every sky SSH node
pool step, which reads the OpenSSH config of the host) speaks to the node over
one WebSocket per connection. No dependency beyond the standard library.

    ProxyCommand python -m yeto.launch.nc proxy --account 1 %h %p

The cookie comes from ``port_open.mjs`` (the NC controller tool) and is cached
0600 in ``state_dir``; a refused handshake (gateway 401/403) refreshes it once.
"""

from __future__ import annotations

import base64
import contextlib
import json
import logging
import os
import re
import shlex
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

LOGGER = logging.getLogger(__name__)
_WS_REFUSED_RE = re.compile(r"ws handshake refused:\s*HTTP\s+(\d{3})")

RELAY_PORT = 8791
HERE = Path(__file__).resolve().parent
RELAY_JS = HERE / "relay.mjs"
PORT_OPEN_JS = HERE / "port_open.mjs"


class TunnelError(RuntimeError):
    pass


class HandshakeRefused(TunnelError):
    def __init__(self, status: int, text: str):
        super().__init__(f"relay handshake refused: HTTP {status} {text[:120]!r}")
        self.status = status


@dataclass(frozen=True)
class Endpoint:
    base_url: str
    cookie: str
    # a site relay's bearer token (yeto.node.relay_proxy); the NC gateway uses the cookie only
    authorization: str = ""


def state_dir() -> Path:
    path = Path(os.environ.get("YETO_NC_STATE_DIR", "~/.yeto/nc")).expanduser()
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    return path


def cookie_path(account: int, port: int = RELAY_PORT) -> Path:
    return state_dir() / f"relay-{account}-{port}.json"


def tool_dir() -> str:
    """The controller tool directory (``NC_TOOL_DIR`` or the pool's ``provider.tool_dir``)."""
    from .client import tools  # noqa: PLC0415

    path = tools().tool_dir
    if not path:
        raise TunnelError("the National Compute controller tool directory is not set: "
                          "set NC_TOOL_DIR or provider.tool_dir in the pool config")
    return path


def node_bin() -> str:
    from .client import tools  # noqa: PLC0415

    return tools().node_bin


def fetch_endpoint(account: int, port: int = RELAY_PORT, *, run=subprocess.run) -> Endpoint:
    """``port.open`` through the controller tool; store the cookie 0600 and return it."""
    out = run([node_bin(), str(PORT_OPEN_JS), "--tool-dir", tool_dir(), "--account", str(account),
               "--port", str(port)], capture_output=True, text=True, timeout=120, check=False)
    if out.returncode != 0:
        raise TunnelError(f"port_open.mjs failed (exit {out.returncode}): {out.stderr.strip()[-300:]}")
    doc = json.loads(out.stdout.strip().splitlines()[-1])
    path = cookie_path(account, port)
    # Every ssh ProxyCommand that finds the cookie stale refetches it, so several write
    # at once: each writes a 0600 temporary of its own (a shared name was renamed away
    # under the other writer), synced, renamed, and removed again when the write fails.
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump({"base_url": doc["base_url"], "cookie": doc["cookie"]}, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    with contextlib.suppress(OSError):
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    return Endpoint(doc["base_url"], doc["cookie"])


def cached_endpoint(account: int, port: int = RELAY_PORT) -> Endpoint | None:
    try:
        doc = json.loads(cookie_path(account, port).read_text())
        return Endpoint(doc["base_url"], doc["cookie"])
    except (OSError, ValueError, KeyError):
        return None


# --- WebSocket client framing (RFC 6455, client side masks) -----------------

# relay.mjs sends one frame per TCP read (at most 64 KiB) and a gateway's handshake
# header is a few hundred bytes; a peer declaring more is refused, not buffered
MAX_FRAME = 16 << 20
MAX_HANDSHAKE_HEADER = 64 << 10

def encode_frame(payload: bytes, opcode: int = 2, mask: bytes | None = None) -> bytes:
    mask = os.urandom(4) if mask is None else mask
    n = len(payload)
    if n < 126:
        head = bytes([0x80 | opcode, 0x80 | n])
    elif n < 65536:
        head = bytes([0x80 | opcode, 0x80 | 126]) + n.to_bytes(2, "big")
    else:
        head = bytes([0x80 | opcode, 0x80 | 127]) + n.to_bytes(8, "big")
    masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
    return head + mask + masked


class FrameReader:
    """Incremental decoder of server frames: ``feed`` bytes, get ``(opcode, payload)``."""

    def __init__(self):
        self.buf = b""

    def feed(self, data: bytes) -> list[tuple[int, bytes]]:
        self.buf += data
        out = []
        while len(self.buf) >= 2:
            op, ln, off = self.buf[0] & 15, self.buf[1] & 127, 2
            masked = self.buf[1] & 128
            if ln == 126:
                if len(self.buf) < 4:
                    break
                ln, off = int.from_bytes(self.buf[2:4], "big"), 4
            elif ln == 127:
                if len(self.buf) < 10:
                    break
                ln, off = int.from_bytes(self.buf[2:10], "big"), 10
            if ln > MAX_FRAME:
                raise TunnelError(f"relay frame of {ln} bytes exceeds the {MAX_FRAME}-byte limit")
            mask = b""
            if masked:
                mask, off = self.buf[off:off + 4], off + 4
            if len(self.buf) < off + ln:
                break
            payload = self.buf[off:off + ln]
            if masked:
                payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
            self.buf = self.buf[off + ln:]
            out.append((op, payload))
        return out


def handshake_request(endpoint: Endpoint, target: str, key: str) -> tuple[str, int, bytes]:
    url = urlsplit(endpoint.base_url)
    path = (url.path.rstrip("/") or "") + f"/?target={target}"
    host = url.hostname or ""
    port = url.port or (443 if url.scheme == "https" else 80)
    extra = "" if not endpoint.authorization else f"Authorization: Bearer {endpoint.authorization}\r\n"
    req = (f"GET {path} HTTP/1.1\r\nHost: {host}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
           f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\nCookie: {endpoint.cookie}\r\n{extra}\r\n")
    return host, port, req.encode()


def open_ws(endpoint: Endpoint, target: str, *, timeout: float = 30.0) -> tuple[socket.socket, bytes]:
    """Connect and upgrade; return the socket and any bytes read past the 101 header."""
    key = base64.b64encode(os.urandom(16)).decode()
    host, port, req = handshake_request(endpoint, target, key)
    raw = socket.create_connection((host, port), timeout=timeout)
    sock = ssl.create_default_context().wrap_socket(raw, server_hostname=host) \
        if endpoint.base_url.startswith("https") else raw
    sock.sendall(req)
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = sock.recv(4096)
        if not chunk:
            break
        data += chunk
        if b"\r\n\r\n" not in data and len(data) > MAX_HANDSHAKE_HEADER:
            sock.close()
            raise TunnelError(f"relay handshake header exceeds {MAX_HANDSHAKE_HEADER} bytes")
    head, _, rest = data.partition(b"\r\n\r\n")
    status_line = head.split(b"\r\n", 1)[0].decode(errors="replace")
    parts = status_line.split()
    status = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
    if status != 101:
        sock.close()
        raise HandshakeRefused(status, head.decode(errors="replace") + rest.decode(errors="replace"))
    sock.settimeout(None)
    return sock, rest


def pipe(sock: socket.socket, rest: bytes, stdin=None, stdout=None) -> None:
    """Copy stdin -> binary frames and frames -> stdout until either side closes."""
    stdin = stdin or sys.stdin.buffer
    stdout = stdout or sys.stdout.buffer
    lock = threading.Lock()
    done = threading.Event()

    def up():
        try:
            while True:
                data = os.read(stdin.fileno(), 65536) if hasattr(stdin, "fileno") else stdin.read(65536)
                if not data:
                    break
                with lock:
                    sock.sendall(encode_frame(data))
        except OSError:
            pass
        finally:
            try:
                with lock:
                    sock.sendall(encode_frame(b"", opcode=8))
            except OSError:
                pass
            done.set()

    threading.Thread(target=up, daemon=True).start()
    reader = FrameReader()
    try:
        frames = reader.feed(rest)
        while True:
            for op, payload in frames:
                if op == 8:
                    return
                if op == 9:
                    with lock:
                        sock.sendall(encode_frame(payload, opcode=10))
                elif op in (0, 1, 2) and payload:
                    stdout.write(payload)
                    stdout.flush()
            chunk = sock.recv(65536)
            if not chunk:
                return
            frames = reader.feed(chunk)
    finally:
        sock.close()


def resolve_backend(backend: str | None = None, *, env: Mapping[str, str] | None = None) -> str:
    """Resolve effective NC/relay tunnel backend (``"legacy"`` or ``"fabric"``)."""
    from yeto.fabric_client import resolve_fabric_backend  # noqa: PLC0415

    return resolve_fabric_backend(backend, env=env)


def _resolve_fabric_bin(explicit: str | Path | None = None) -> Path:
    from yeto.fabric_client import FabricError, resolve_fabric_binary  # noqa: PLC0415

    try:
        res = resolve_fabric_binary(explicit_bin=explicit, allow_local_build=False)
    except FabricError as exc:
        raise TunnelError(f"yeto-fabric binary unavailable: {exc}") from None
    if res.path is None or not res.path.is_file():
        raise TunnelError(
            "yeto-fabric binary is not installed or built locally; set YETO_FABRIC_BIN "
            "or build with `cargo build --release --manifest-path syncer/Cargo.toml -p yeto-fabric`"
        )
    return res.path


def run_fabric_ws_proxy(
    endpoint: Endpoint,
    target: str,
    *,
    fabric_bin: str | Path | None = None,
    cookie_file: Path | None = None,
    token_file: Path | None = None,
    stdin=None,
    stdout=None,
    ca_path: Path | None = None,
    ping_interval_s: int = 15,
    max_frame_bytes: int = 65536,
    connect_timeout_s: int = 30,
    run=subprocess.run,
) -> int:
    """Run ``yeto-fabric proxy --outer-transport ws --stdio`` for ``target``.

    Credentials are passed via ``0600`` files or child environment variables,
    never on process argv. HTTP upgrade rejections are raised as
    :class:`HandshakeRefused` so callers can refresh stale cookies once.
    """
    bin_path = _resolve_fabric_bin(fabric_bin)
    argv = [
        str(bin_path),
        "proxy",
        "--outer-transport",
        "ws",
        "--stdio",
        "--ws-url",
        endpoint.base_url,
        "--ws-target",
        target,
        "--ws-max-frame-bytes",
        str(max_frame_bytes),
        "--ws-ping-interval-s",
        str(ping_interval_s),
        "--connect-timeout-s",
        str(connect_timeout_s),
    ]
    child_env = dict(os.environ)
    child_env.pop("YETO_WS_COOKIE", None)
    child_env.pop("YETO_WS_AUTH_TOKEN", None)

    if cookie_file is not None:
        argv.extend(["--ws-cookie-file", str(cookie_file)])
    elif endpoint.cookie:
        child_env["YETO_WS_COOKIE"] = endpoint.cookie

    if token_file is not None:
        argv.extend(["--ws-auth-token-file", str(token_file)])
    elif endpoint.authorization:
        child_env["YETO_WS_AUTH_TOKEN"] = endpoint.authorization

    resolved_ca = ca_path
    if resolved_ca is None:
        env_ca = os.environ.get("YETO_WS_CA", "").strip()
        if env_ca:
            resolved_ca = Path(env_ca)
    if resolved_ca is not None:
        argv.extend(["--ws-ca", str(resolved_ca)])

    out = run(
        argv,
        stdin=stdin,
        stdout=stdout,
        stderr=subprocess.PIPE,
        env=child_env,
        check=False,
    )
    if out.returncode == 0:
        return 0
    raw_err = out.stderr
    err_text = raw_err.decode(errors="replace") if isinstance(raw_err, bytes) else str(raw_err or "")
    match = _WS_REFUSED_RE.search(err_text)
    if match:
        raise HandshakeRefused(int(match.group(1)), err_text.strip()[-300:])
    raise TunnelError(
        f"yeto-fabric ws proxy failed (exit {out.returncode}): {err_text.strip()[-300:]}"
    )


def _matching_cookie_file(account: int, relay_port: int, endpoint: Endpoint) -> Path | None:
    """Return ``cookie_path`` when it exists on disk and matches ``endpoint.cookie``."""
    path = cookie_path(account, relay_port)
    try:
        doc = json.loads(path.read_text())
        if doc.get("cookie") == endpoint.cookie and doc.get("base_url") == endpoint.base_url:
            return path
    except (OSError, ValueError, KeyError):
        pass
    return None


def proxy(
    account: int,
    host: str,
    port: int,
    *,
    relay_port: int = RELAY_PORT,
    backend: str | None = None,
    fabric_bin: str | Path | None = None,
    stdin=None,
    stdout=None,
) -> int:
    """``ProxyCommand`` entry: dial ``host:port`` through the workspace relay."""
    target = f"{host}:{port}"
    effective = resolve_backend(backend)
    if effective == "fabric":
        LOGGER.info("nc tunnel proxy using native yeto-fabric ws outer transport")
        endpoint = cached_endpoint(account, relay_port) or fetch_endpoint(account, relay_port)
        try:
            return run_fabric_ws_proxy(
                endpoint,
                target,
                fabric_bin=fabric_bin,
                cookie_file=_matching_cookie_file(account, relay_port, endpoint),
                stdin=stdin,
                stdout=stdout,
            )
        except HandshakeRefused as exc:
            if exc.status not in (401, 403, 302, 502):
                raise
            endpoint = fetch_endpoint(account, relay_port)  # stale cookie, or the port was closed
            return run_fabric_ws_proxy(
                endpoint,
                target,
                fabric_bin=fabric_bin,
                cookie_file=_matching_cookie_file(account, relay_port, endpoint),
                stdin=stdin,
                stdout=stdout,
            )

    endpoint = cached_endpoint(account, relay_port) or fetch_endpoint(account, relay_port)
    try:
        sock, rest = open_ws(endpoint, target)
    except HandshakeRefused as exc:
        if exc.status not in (401, 403, 302, 502):
            raise
        endpoint = fetch_endpoint(account, relay_port)  # stale cookie, or the port was closed
        sock, rest = open_ws(endpoint, target)
    pipe(sock, rest, stdin=stdin, stdout=stdout)
    return 0


DEFAULT_RELAY_DIR = "/data/home/.yeto-nc"  # the National Compute workspace's persistent home


def relay_dir() -> str:
    """Directory of the relay in the account's workspace (``YETO_NC_RELAY_DIR``;
    default: the workspace's persistent home). One relay per directory."""
    value = os.environ.get("YETO_NC_RELAY_DIR") or DEFAULT_RELAY_DIR
    if not value.startswith("/") or any(c.isspace() or c in "'\"$`;&|" for c in value):
        raise ValueError(f"YETO_NC_RELAY_DIR {value!r} must be an absolute path without spaces or shell characters")
    return value.rstrip("/")


def relay_start_command(
    allow: list[str],
    *,
    port: int = RELAY_PORT,
    directory: str | None = None,
    backend: str | None = None,
    fabric_bin: str | Path | None = None,
) -> str:
    """Shell (run in the workspace) that installs the relay, writes the allow list and
    starts the relay once (an already running relay is reused; the allow file is
    re-read per connection).

    Default ``backend="legacy"`` installs and runs ``relay.mjs`` byte-for-byte as
    before; opting into ``backend="fabric"`` (or ``YETO_FABRIC_BACKEND=rust``) starts
    native ``yeto-fabric ws-relay`` with dynamic allow-file hot-reload.
    """
    d = directory or relay_dir()
    effective = resolve_backend(backend)
    allow_b64 = base64.b64encode(("\n".join(allow) + "\n").encode()).decode()
    if effective == "fabric":
        alive = _fabric_relay_alive(d)
        bin_expr = (
            shlex.quote(str(fabric_bin))
            if fabric_bin is not None
            else f'${{YETO_FABRIC_BIN:-$(command -v yeto-fabric 2>/dev/null || echo {d}/yeto-fabric)}}'
        )
        return (
            f"mkdir -p {d} && chmod 700 {d} && "
            f"echo {allow_b64} | base64 -d > {d}/relay-allow && chmod 600 {d}/relay-allow && "
            f"{alive} || (FABRIC_BIN={bin_expr}; "
            f"nohup \"$FABRIC_BIN\" ws-relay --listen 127.0.0.1:{port} "
            f"--allow-file {d}/relay-allow "
            f">{d}/relay.log 2>&1 </dev/null & echo $! > {d}/relay.pid); sleep 1; "
            f"{alive} && echo __RELAY_UP__ || echo __RELAY_DOWN__"
        )

    src = base64.b64encode(RELAY_JS.read_bytes()).decode()
    alive = _relay_alive(d)
    return (
        f"mkdir -p {d} && chmod 700 {d} && "
        f"echo {src} | base64 -d > {d}/relay.mjs && "
        f"echo {allow_b64} | base64 -d > {d}/relay-allow && "
        f"{alive} || (RELAY_PORT={port} "
        f"RELAY_ALLOW={d}/relay-allow nohup node {d}/relay.mjs "
        f">{d}/relay.log 2>&1 </dev/null & echo $! > {d}/relay.pid); sleep 1; "
        f"{alive} && echo __RELAY_UP__ || echo __RELAY_DOWN__"
    )


# the relay by its PID file (no process-name matching: it would match this very shell);
# the cmdline check guards against a reused PID
def _relay_alive(d: str) -> str:
    return (f"{{ p=$(cat {d}/relay.pid 2>/dev/null); [ -n \"$p\" ] && kill -0 \"$p\" 2>/dev/null "
            f"&& tr '\\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q '{d}/relay.mjs'; }}")


def _fabric_relay_alive(d: str) -> str:
    return (f"{{ p=$(cat {d}/relay.pid 2>/dev/null); [ -n \"$p\" ] && kill -0 \"$p\" 2>/dev/null "
            f"&& tr '\\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q 'ws-relay' "
            f"&& tr '\\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q '{d}/relay-allow'; }}")


_RELAY_ALIVE = _relay_alive(DEFAULT_RELAY_DIR)
