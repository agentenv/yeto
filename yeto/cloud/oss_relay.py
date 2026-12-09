"""Cloud layer: the head's object API of an ``oss://`` store through a relay node
(a head outside the cloud's intranet reads and writes OSS through a relay node).

Such a bucket accepts only Alibaba intranet endpoints
(``PublicEndpointForbidden`` from outside). The islands on the PPU nodes
reach it directly (:mod:`yeto.cloud.oss_store`). The head instead runs
``ossutil`` on a relay node over SSH: every :class:`RelayOssObjectStore` call is
one ``ssh RELAY bash -c SCRIPT`` with one ``ossutil`` command; object bodies
travel on the SSH stdin and stdout. ``ossutil`` on the relay uses the relay's own
configuration (``~/.ossutilconfig`` with the intranet endpoint); no
credential passes through the head.

Switch: :data:`RELAY_ENV` names the relay's SSH target. Unset, the head talks
to OSS directly (``oss_store.head_objects``), so a public endpoint or CNAME,
once it exists, needs no code change.

Limits (first implementation):

* ``create`` is a stat followed by a copy, not an atomic conditional write;
  the head is the only writer of the keys it creates (trainer commands), and
  the sample buffer keeps one shard per sampler (``buffer_shards``), so no
  record depends on it;
* one SSH round trip per call (the head reads small objects: cuts, commands,
  index records); bulk weights never go through the head;
* the ``ossutil`` output formats parsed here (``ls -s`` lines, ``NoSuchKey`` /
  ``404`` on a missing key) follow ossutil 1.7 documentation only; not run
  against OSS.
"""

from __future__ import annotations

import os
import shlex
import socket
import subprocess
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from yeto.cloud.oss_store import ENDPOINT_ENV, REGION_ENV, SCHEME, OssObjectStore, credentials, parse_oss_uri
from yeto.cloud.s3_store import TransferSettings
from yeto.fabric_backend import BackendResolution, resolve_component_backend
from yeto.rl.engine.object_store import ObjectStoreError, check_key

RELAY_ENV = "YETO_RL_STORE_OSS_RELAY"  # SSH target of the relay node; unset = direct
OSSUTIL_ENV = "YETO_RL_STORE_OSS_RELAY_OSSUTIL"  # ossutil command on the relay (default "ossutil")
RELAY_MODE_ENV = "YETO_RL_STORE_OSS_RELAY_MODE"  # "ossutil" (default) | "fabric"
RELAY_MODE_OSSUTIL = "ossutil"
RELAY_MODE_FABRIC = "fabric"
RELAY_MODES = (RELAY_MODE_OSSUTIL, RELAY_MODE_FABRIC)
FABRIC_ENDPOINT_ENV = "YETO_RL_STORE_OSS_FABRIC_ENDPOINT_URL"
FABRIC_INTRANET_ENDPOINT_ENV = "YETO_RL_STORE_OSS_INTRANET_ENDPOINT_URL"
FABRIC_BRIDGE_UNIX_ENV = "YETO_RL_STORE_OSS_FABRIC_BRIDGE_UNIX"
FABRIC_BRIDGE_TCP_ENV = "YETO_RL_STORE_OSS_FABRIC_BRIDGE_TCP"
FABRIC_NODE_ENV = "YETO_RL_STORE_OSS_FABRIC_NODE"
FABRIC_SERVICE_ENV = "YETO_RL_STORE_OSS_FABRIC_SERVICE"
FABRIC_VERIFY_TLS_ENV = "YETO_RL_STORE_OSS_FABRIC_VERIFY_TLS"
DEFAULT_FABRIC_OSS_NODE = "oss-relay"
DEFAULT_FABRIC_OSS_SERVICE = "oss-intranet"
SSH_OPTIONS = ("-o", "BatchMode=yes", "-o", "ConnectTimeout=20")
_MISSING_MARKERS = ("NoSuchKey", "StatusCode=404", "404 Not Found")

# (argv, stdin bytes) -> (exit code, stdout bytes, stderr bytes)
Runner = Callable[[Sequence[str], bytes], tuple[int, bytes, bytes]]


def subprocess_runner(timeout_s: float = 600.0) -> Runner:
    def run(argv: Sequence[str], data: bytes) -> tuple[int, bytes, bytes]:
        done = subprocess.run(list(argv), input=data, capture_output=True, timeout=timeout_s)  # noqa: S603
        return done.returncode, done.stdout, done.stderr

    return run


@dataclass(frozen=True)
class Relay:
    """The relay node: its SSH target and the ``ossutil`` command there."""

    host: str
    ossutil: str = "ossutil"

    def argv(self, script: str) -> list[str]:
        """``ssh`` that runs ``script`` on the relay (ssh joins its arguments into
        one remote shell line, hence the quoting)."""
        return ["ssh", *SSH_OPTIONS, self.host, f"bash -c {shlex.quote(script)}"]


class RelayOssObjectStore:
    """:class:`~yeto.rl.engine.object_store.ObjectStore` over ``oss://BUCKET[/PREFIX]``
    through ``ossutil`` on a relay node (module doc)."""

    scheme = SCHEME
    buffer_shards = True  # as OssObjectStore: no record depends on create
    atomic_create = False  # create is exists-then-write (object_store.atomic_create)

    def __init__(self, uri: str, relay: Relay, *, runner: Runner | None = None) -> None:
        self.bucket, self.prefix = parse_oss_uri(uri)
        self.uri = f"{SCHEME}://{self.bucket}" + (f"/{self.prefix}" if self.prefix else "")
        self.relay = relay
        self.runner = runner or subprocess_runner()

    # ---------------------------------------------------------------- helpers
    def _url(self, key: str) -> str:
        key = check_key(key)
        return f"{SCHEME}://{self.bucket}/" + (f"{self.prefix}/{key}" if self.prefix else key)

    def _run(self, script: str, data: bytes = b"") -> tuple[int, bytes, str]:
        """(exit code, stdout, error text); ``data`` is the script's stdin."""
        rc, out, err = self.runner(self.relay.argv(script), data)
        detail = "" if rc == 0 else err.decode(errors="replace") + out.decode(errors="replace")[-2000:]
        return rc, out, detail

    def _fail(self, what: str, key: str, detail: str) -> ObjectStoreError:
        return ObjectStoreError(f"oss relay {self.relay.host}: {what} {self._url(key)} failed: {detail.strip()[-500:]}")

    @staticmethod
    def _missing(detail: str) -> bool:
        return any(marker in detail for marker in _MISSING_MARKERS)

    # ------------------------------------------------------------ ObjectStore
    def read(self, key: str) -> bytes | None:
        rc, out, detail = self._run(f"exec {self.relay.ossutil} cat {shlex.quote(self._url(key))}")
        if rc == 0:
            return out
        if self._missing(detail):
            return None
        raise self._fail("read", key, detail)

    def write(self, key: str, data: bytes) -> None:
        script = ('t=$(mktemp) && trap \'rm -f "$t"\' EXIT\n'
                  'cat > "$t"\n'
                  f'{self.relay.ossutil} cp -f "$t" {shlex.quote(self._url(key))} >/dev/null')
        rc, _, detail = self._run(script, data)
        if rc:
            raise self._fail("write", key, detail)

    def exists(self, key: str) -> bool:
        rc, _, detail = self._run(f"exec {self.relay.ossutil} stat {shlex.quote(self._url(key))} >/dev/null")
        if rc == 0:
            return True
        if self._missing(detail):
            return False
        raise self._fail("stat", key, detail)

    def create(self, key: str, data: bytes) -> bool:
        """Write ``key`` unless it exists; not atomic (module doc)."""
        if self.exists(key):
            return False
        self.write(key, data)
        return True

    def list(self, prefix: str, *, start_after: str = "") -> list[str]:
        full = f"{SCHEME}://{self.bucket}/" + (f"{self.prefix}/{prefix}" if self.prefix else prefix)
        rc, out, detail = self._run(f"exec {self.relay.ossutil} ls -s {shlex.quote(full)}")
        if rc:
            raise ObjectStoreError(f"oss relay {self.relay.host}: list {full} failed: {detail.strip()[-500:]}")
        root = f"{SCHEME}://{self.bucket}/" + (f"{self.prefix}/" if self.prefix else "")
        keys = sorted(line[len(root):] for line in out.decode().splitlines()
                      if line.startswith(root) and not line.endswith("/"))
        return [k for k in keys if k > start_after] if start_after else keys

    def delete(self, key: str) -> None:
        rc, _, detail = self._run(f"exec {self.relay.ossutil} rm {shlex.quote(self._url(key))} >/dev/null")
        if rc and not self._missing(detail):
            raise self._fail("delete", key, detail)


def relay_from_env(environ: Mapping[str, str]) -> Relay | None:
    host = environ.get(RELAY_ENV)
    return Relay(host, environ.get(OSSUTIL_ENV) or "ossutil") if host else None


def relay_shell(relay: Relay, command: str) -> str:
    """``command`` as one shell line that runs on the relay (for plan steps the
    head runs, e.g. a listing of the run directory)."""
    return shlex.join(["ssh", *SSH_OPTIONS, relay.host, command])


# ---------------------------------------------------------------------------
# Phase 3: persistent encrypted yeto-fabric tunnel for intranet OSS endpoints
# ---------------------------------------------------------------------------


def relay_mode_from_env(
    environ: Mapping[str, str] | None = None,
    *,
    emit_log: bool = True,
) -> BackendResolution:
    """Resolve ``YETO_RL_STORE_OSS_RELAY_MODE`` (``ossutil`` | ``fabric``) under ``YETO_FABRIC_BACKEND``.

    Defaults to ``ossutil``. Setting ``YETO_FABRIC_BACKEND=legacy`` immediately
    forces fallback to ``ossutil`` even when ``YETO_RL_STORE_OSS_RELAY_MODE=fabric``.
    """
    env = os.environ if environ is None else environ
    raw = env.get(RELAY_MODE_ENV)
    configured = str(raw).strip().lower() if raw is not None and str(raw).strip() else None
    return resolve_component_backend(
        "oss_relay",
        configured,
        legacy_name=RELAY_MODE_OSSUTIL,
        fabric_name=RELAY_MODE_FABRIC,
        environ=env,
        emit_log=emit_log,
    )


def _parse_bridge_tcp(raw: str | None) -> tuple[str, int] | None:
    if raw is None or not str(raw).strip():
        return None
    text = str(raw).strip()
    host, sep, port_s = text.rpartition(":")
    if not sep or not host or not port_s.isdigit():
        raise ObjectStoreError(f"{FABRIC_BRIDGE_TCP_ENV} must be <host>:<port>, got {raw!r}")
    port = int(port_s)
    if not 0 < port < 65536:
        raise ObjectStoreError(f"{FABRIC_BRIDGE_TCP_ENV} port out of range: {port}")
    return host.strip("[]"), port


def _parse_verify_tls(raw: str | None) -> bool | str:
    if raw is None or not str(raw).strip():
        return True
    text = str(raw).strip()
    low = text.lower()
    if low in ("1", "true", "yes"):
        return True
    if low in ("0", "false", "no"):
        return False
    return text  # CA bundle file path


@dataclass(frozen=True)
class FabricOssConfig:
    """Configuration for tunneling intranet OSS HTTPS traffic through ``yeto-fabric``."""

    node_id: str = DEFAULT_FABRIC_OSS_NODE
    service: str = DEFAULT_FABRIC_OSS_SERVICE
    endpoint_url: str | None = None
    intranet_endpoint_url: str | None = None
    bridge_unix: str | None = None
    bridge_tcp: tuple[str, int] | None = None
    verify_tls: bool | str = True
    conditional_mode: str = "if-none-match"


def fabric_config_from_env(environ: Mapping[str, str] | None = None) -> FabricOssConfig:
    """Parse persistent ``yeto-fabric`` OSS tunnel settings from ``environ``."""
    env = os.environ if environ is None else environ
    endpoint = (env.get(FABRIC_ENDPOINT_ENV) or "").strip() or None
    intranet = (env.get(FABRIC_INTRANET_ENDPOINT_ENV) or env.get(ENDPOINT_ENV) or "").strip() or None
    bridge_unix = (env.get(FABRIC_BRIDGE_UNIX_ENV) or "").strip() or None
    bridge_tcp = _parse_bridge_tcp(env.get(FABRIC_BRIDGE_TCP_ENV))
    node_id = (env.get(FABRIC_NODE_ENV) or env.get(RELAY_ENV) or DEFAULT_FABRIC_OSS_NODE).strip()
    service = (env.get(FABRIC_SERVICE_ENV) or DEFAULT_FABRIC_OSS_SERVICE).strip()
    verify_tls = _parse_verify_tls(env.get(FABRIC_VERIFY_TLS_ENV))
    return FabricOssConfig(
        node_id=node_id,
        service=service,
        endpoint_url=endpoint,
        intranet_endpoint_url=intranet,
        bridge_unix=bridge_unix,
        bridge_tcp=bridge_tcp,
        verify_tls=verify_tls,
    )


def oss_fabric_agent_service(
    intranet_endpoint_url: str,
    *,
    service: str = DEFAULT_FABRIC_OSS_SERVICE,
) -> str:
    """Build the ``yeto-fabric agent --service`` entry targeting an intranet OSS HTTPS endpoint."""
    parsed = urlsplit(intranet_endpoint_url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"intranet OSS endpoint must be an http(s) URL, got {intranet_endpoint_url!r}")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
    return f"{service}={host}:{port}:bulk"


def build_oss_fabric_proxy_cmd(
    binary: str,
    *,
    listen: str,
    node_id: str = DEFAULT_FABRIC_OSS_NODE,
    service: str = DEFAULT_FABRIC_OSS_SERVICE,
    bridge_unix: str | None = None,
    bridge_tcp: str | None = None,
    connect_timeout_s: int = 15,
) -> list[str]:
    """Construct ``yeto-fabric proxy`` argv exposing a local loopback endpoint for intranet OSS."""
    if not bridge_unix and not bridge_tcp:
        raise ValueError("either bridge_unix or bridge_tcp is required for yeto-fabric proxy")
    cmd = [binary, "proxy", "--node-id", node_id, "--service", service, "--class", "bulk", "--listen", listen,
           "--connect-timeout-s", str(int(connect_timeout_s))]
    if bridge_unix:
        cmd.extend(["--bridge-unix", bridge_unix])
    if bridge_tcp:
        cmd.extend(["--bridge-tcp", bridge_tcp])
    return cmd


class FabricOssTunnel:
    """Persistent local loopback TCP forwarder backed by ``yeto-fabric`` streams.

    Accepts local connections from a native HTTP/S3-OSS client on ``127.0.0.1``
    and streams each connection over ``fabric_client.open_stream(..., class='bulk')``
    to the intranet OSS endpoint without spawning ``ssh`` or ``ossutil`` processes.
    """

    def __init__(
        self,
        fabric_client: Any,
        *,
        node_id: str = DEFAULT_FABRIC_OSS_NODE,
        service: str = DEFAULT_FABRIC_OSS_SERVICE,
        intranet_endpoint_url: str | None = None,
        bind_host: str = "127.0.0.1",
        bind_port: int = 0,
        stream_timeout_s: float = 30.0,
    ) -> None:
        self.fabric_client = fabric_client
        self.node_id = node_id
        self.service = service
        self.intranet_endpoint_url = intranet_endpoint_url
        self.stream_timeout_s = float(stream_timeout_s)
        self.connections_opened = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._listener.bind((bind_host, int(bind_port)))
        self._listener.listen(64)
        self._listener.settimeout(0.1)
        host, port = self._listener.getsockname()[:2]
        self.local_host = str(host)
        self.local_port = int(port)
        self._thread = threading.Thread(
            target=self._accept_loop,
            name=f"fabric-oss-tunnel-{node_id}",
            daemon=True,
        )
        self._thread.start()

    def endpoint_url(self, *, scheme: str | None = None) -> str:
        if scheme is None:
            parsed = urlsplit(self.intranet_endpoint_url or "")
            scheme = parsed.scheme if parsed.scheme in ("http", "https") else "https"
        return f"{scheme}://{self.local_host}:{self.local_port}"

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                client_sock, _ = self._listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            client_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            t = threading.Thread(target=self._pipe_connection, args=(client_sock,), daemon=True)
            t.start()

    def _pipe_connection(self, client_sock: socket.socket) -> None:
        meta = {"protocol": "oss-https"}
        if self.intranet_endpoint_url:
            meta["intranet_endpoint"] = self.intranet_endpoint_url
        try:
            stream = self.fabric_client.open_stream(
                self.node_id,
                self.service,
                channel_class="bulk",
                metadata=meta,
                timeout_s=self.stream_timeout_s,
            )
        except Exception:  # noqa: BLE001
            try:
                client_sock.close()
            except OSError:
                pass
            return
        with self._lock:
            self.connections_opened += 1

        def sock_to_stream() -> None:
            try:
                while not self._stop.is_set():
                    chunk = client_sock.recv(65536)
                    if not chunk:
                        break
                    stream.write_all(chunk)
            except Exception:  # noqa: BLE001
                pass
            finally:
                try:
                    stream.shutdown_write()
                except Exception:  # noqa: BLE001
                    pass

        def stream_to_sock() -> None:
            try:
                while not self._stop.is_set():
                    chunk = stream.read(65536)
                    if not chunk:
                        break
                    client_sock.sendall(chunk)
            except Exception:  # noqa: BLE001
                pass
            finally:
                try:
                    client_sock.shutdown(socket.SHUT_WR)
                except OSError:
                    pass

        up = threading.Thread(target=sock_to_stream, daemon=True)
        down = threading.Thread(target=stream_to_sock, daemon=True)
        up.start()
        down.start()
        up.join()
        down.join()
        try:
            stream.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            client_sock.close()
        except OSError:
            pass

    def close(self) -> None:
        self._stop.set()
        try:
            self._listener.close()
        except OSError:
            pass
        self._thread.join(timeout=5.0)

    def __enter__(self) -> "FabricOssTunnel":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def build_fabric_oss_client(
    environ: Mapping[str, str],
    *,
    endpoint_url: str,
    verify_tls: bool | str = True,
) -> Any:
    """Build a native boto3 S3/OSS client talking over a persistent ``yeto-fabric`` tunnel."""
    import boto3  # noqa: PLC0415
    from botocore.config import Config  # noqa: PLC0415

    key_id, secret, token = credentials(environ)
    session = boto3.session.Session(
        aws_access_key_id=key_id,
        aws_secret_access_key=secret,
        aws_session_token=token,
    )
    config = Config(
        signature_version="s3v4",
        s3={"addressing_style": "path"},
        request_checksum_calculation="when_required",
        response_checksum_validation="when_required",
    )
    return session.client(
        "s3",
        endpoint_url=endpoint_url,
        region_name=environ.get(REGION_ENV) or None,
        verify=verify_tls,
        config=config,
    )


class FabricOssObjectStore(OssObjectStore):
    """:class:`~yeto.cloud.oss_store.OssObjectStore` over a persistent ``yeto-fabric`` tunnel.

    Replaces per-call ``ssh RELAY ossutil`` subprocesses with a native HTTP/S3-OSS
    client over a persistent encrypted tunnel and restores ``atomic_create = True``
    using atomic conditional writes (``If-None-Match: *`` by default).
    """

    scheme = SCHEME
    buffer_shards = True
    atomic_create = True

    def __init__(
        self,
        uri: str,
        *,
        client: Any,
        transfer: TransferSettings | None = None,
        tunnel: FabricOssTunnel | None = None,
        conditional_mode: str = "if-none-match",
    ) -> None:
        if conditional_mode not in ("if-none-match", "forbid-overwrite"):
            raise ValueError(
                f"conditional_mode must be 'if-none-match' or 'forbid-overwrite', got {conditional_mode!r}"
            )
        super().__init__(uri, client=client, transfer=transfer)
        self.tunnel = tunnel
        self.conditional_mode = conditional_mode
        self.conditional_writes = True

    def _create_condition(self) -> dict[str, Any]:
        if self.conditional_mode == "forbid-overwrite" and getattr(self.client, "accepts_forbid_overwrite", False):
            return {"ForbidOverwrite": True}
        return {"IfNoneMatch": "*"}

    def create(self, key: str, data: bytes) -> bool:
        """Atomically create ``key`` if absent using ``If-None-Match: *`` (no exists-then-write race)."""
        if len(data) > self.transfer.multipart_bytes:
            return super().create(key, data)
        condition = self._create_condition()
        try:
            self.client.put_object(Bucket=self.bucket, Key=self._key(key), Body=data, **condition)
            return True
        except Exception as error:  # noqa: BLE001 - botocore ClientError, by code
            if self._code(error) in ("FileAlreadyExists", "PreconditionFailed"):
                return self._created_by_retry(error, key, data)
            raise

    def _absent_condition(self) -> dict[str, Any]:
        return self._create_condition()

    def close(self) -> None:
        if self.tunnel is not None:
            self.tunnel.close()
            self.tunnel = None

    def __enter__(self) -> "FabricOssObjectStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def relay_store_from_env(
    uri: str,
    environ: Mapping[str, str] | None = None,
    *,
    client: Any = None,
    fabric_client: Any = None,
    runner: Runner | None = None,
) -> RelayOssObjectStore | FabricOssObjectStore | None:
    """Construct the OSS relay object store according to ``YETO_RL_STORE_OSS_RELAY_MODE``.

    - ``ossutil`` (default, or forced via ``YETO_FABRIC_BACKEND=legacy``): returns
      :class:`RelayOssObjectStore` (``atomic_create=False``) when
      :data:`RELAY_ENV` is set, else ``None``.
    - ``fabric``: returns :class:`FabricOssObjectStore` (``atomic_create=True``)
      backed by a persistent encrypted ``yeto-fabric`` tunnel to the intranet OSS
      HTTPS endpoint.
    """
    env = os.environ if environ is None else environ
    resolution = relay_mode_from_env(env, emit_log=True)
    if resolution.effective == RELAY_MODE_FABRIC:
        cfg = fabric_config_from_env(env)
        tunnel: FabricOssTunnel | None = None
        endpoint_url = cfg.endpoint_url
        if client is None:
            if endpoint_url is None:
                fc = fabric_client
                if fc is None and (cfg.bridge_unix is not None or cfg.bridge_tcp is not None):
                    from yeto.fabric_client import FabricClient  # noqa: PLC0415

                    fc = FabricClient(bridge_unix_path=cfg.bridge_unix, bridge_tcp_addr=cfg.bridge_tcp)
                if fc is None:
                    raise ObjectStoreError(
                        f"oss relay fabric mode requires {FABRIC_ENDPOINT_ENV}, "
                        f"{FABRIC_BRIDGE_UNIX_ENV}, {FABRIC_BRIDGE_TCP_ENV}, or an explicit fabric_client"
                    )
                tunnel = FabricOssTunnel(
                    fc,
                    node_id=cfg.node_id,
                    service=cfg.service,
                    intranet_endpoint_url=cfg.intranet_endpoint_url,
                )
                endpoint_url = tunnel.endpoint_url()
            client = build_fabric_oss_client(env, endpoint_url=endpoint_url, verify_tls=cfg.verify_tls)
        return FabricOssObjectStore(
            uri,
            client=client,
            transfer=TransferSettings.from_env(env),
            tunnel=tunnel,
            conditional_mode=cfg.conditional_mode,
        )

    relay = relay_from_env(env)
    return RelayOssObjectStore(uri, relay, runner=runner) if relay is not None else None
