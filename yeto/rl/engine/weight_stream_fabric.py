"""Production ``WeightStreamTransport`` adapter backed by ``yeto-fabric``.

Bridges the direct weight streaming protocol (``yeto.rl.weight-stream/v1`` in
:mod:`yeto.rl.engine.weight_stream`) onto the C5a outbound mTLS multiplexed
fabric (:mod:`yeto.fabric_client` and the Rust ``yeto-fabric`` binary).

Key responsibilities:
  * **Zero inbound compute ports**: outbound callers dial through the local
    ``yeto-fabric gateway`` Unix/loopback bridge via :class:`FabricClient`;
    receivers bind strictly to loopback (``127.0.0.1``) or a ``0600`` Unix
    Domain Socket so ``yeto-fabric agent`` forwards authenticated streams
    without opening external inbound ports.
  * **Dual-tier channel isolation & ``TCP_NOTSENT_LOWAT``**: routes control /
    metadata streams onto the ``control`` pool (64 KiB ``TCP_NOTSENT_LOWAT``)
    and large tensor weight transfers onto the ``bulk`` pool (128 KiB
    ``TCP_NOTSENT_LOWAT``).
  * **Identity mapping & strict authorization**: maps C5a X.509 URI SAN
    identities (``urn:yeto:run:<run_id>:role:<role>:id:<member_id>``) and
    SPIFFE URIs into :class:`weight_stream.PeerIdentity`, enforcing ``run_id``
    and role constraints on both outbound dials and inbound streams.
  * **Typed error semantics**: maps ``FabricUnauthorizedError`` to fatal
    :class:`AuthenticationError`, ``FabricNonDeliveryError`` to recoverable
    pre-dispatch :class:`FabricStreamNonDeliveryError`, and
    ``FabricTransportError`` / timeouts to recoverable disconnect errors
    suitable for ``RESUME`` or ``PolicyReleaseStore`` fallback.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
import ipaddress
import logging
import os
from pathlib import Path
import re
import select
import socket
import ssl
import threading
import time
from typing import Any

from yeto.fabric_client import (
    DEFAULT_BULK_NOTSENT_LOWAT,
    DEFAULT_CONTROL_NOTSENT_LOWAT,
    FabricClient,
    FabricError,
    FabricNonDeliveryError,
    FabricStream,
    FabricTransportError,
    FabricUnauthorizedError,
    NodePoolStatus,
)
from yeto.protocol import set_tcp_notsent_lowat
from yeto.tls_pki import (
    PeerIdentity as TlsPeerIdentity,
    TlsIdentityError,
    parse_identity_uri,
)

from .weight_stream import (
    AuthenticationError,
    ByteStream,
    DEFAULT_ALLOWED_SENDER_ROLES,
    PROTOCOL_VERSION,
    PeerIdentity,
    SERVICE_PREFIX,
    SPIFFE_TRUST_DOMAIN,
    StreamListener,
    WeightStreamError,
    WeightStreamTransport,
    extract_peer_identity,
)

_log = logging.getLogger(__name__)

# ------------------------------------------------------------------ constants

CHANNEL_CLASS_CONTROL = "control"
CHANNEL_CLASS_BULK = "bulk"

CONTROL_TCP_NOTSENT_LOWAT = DEFAULT_CONTROL_NOTSENT_LOWAT  # 64 KiB
BULK_TCP_NOTSENT_LOWAT = DEFAULT_BULK_NOTSENT_LOWAT        # 128 KiB

DEFAULT_MAX_PARALLEL_STREAMS = 4
MIN_MAX_PARALLEL_STREAMS = 1
MAX_PARALLEL_STREAMS_CAP = 16

DEFAULT_BULK_SERVICE_NAME = SERVICE_PREFIX
DEFAULT_CONTROL_SERVICE_NAME = f"{SERVICE_PREFIX}.control"

DEFAULT_ALLOWED_TARGET_ROLES = frozenset({"sampler", "seed", "relay", "engine"})
DEFAULT_TLS_TO_STREAM_ROLE_MAP: Mapping[str, str] = {
    "learner": "trainer",
    "fabric-node": "seed",
    "fabric-gateway": "relay",
    "subscriber": "sampler",
    "controller": "controller",
    "syncer": "syncer",
}

_FABRIC_SERVICE_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_CONTROL_SERVICE_TOKENS = frozenset({"control", "ctrl", "meta", "metadata", "manifest"})
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


# ------------------------------------------------------------------ exceptions


class FabricStreamNonDeliveryError(ConnectionError, WeightStreamError):
    """Pre-Dispatch fabric non-delivery mapped into weight-stream retry/fallback semantics.

    Raised when ``FabricClient.open_stream`` fails before any weight-stream
    bytes reached the target node (e.g. target node offline, gateway/agent
    draining, or local receiver port unavailable). Callers may safely retry,
    fail over to another healthy Seed, or fall back to ``PolicyReleaseStore``.
    """

    recoverable: bool = True
    non_delivery: bool = True
    fallback_reason: str = "channel_down"

    def __init__(
        self,
        message: str,
        *,
        peer_id: str | None = None,
        service: str | None = None,
    ) -> None:
        super().__init__(message)
        self.peer_id = peer_id
        self.service = service


class FabricStreamTransportError(ConnectionResetError, WeightStreamError):
    """Post-Dispatch fabric disconnect mapped to recoverable ``RESUME``/fallback semantics."""

    recoverable: bool = True
    non_delivery: bool = False
    fallback_reason: str = "channel_down"

    def __init__(
        self,
        message: str,
        *,
        peer_id: str | None = None,
        service: str | None = None,
    ) -> None:
        super().__init__(message)
        self.peer_id = peer_id
        self.service = service


class FabricStreamTimeoutError(TimeoutError, WeightStreamError):
    """Stream I/O timeout mapped to recoverable ``timeout`` fallback semantics."""

    recoverable: bool = True
    non_delivery: bool = False
    fallback_reason: str = "timeout"

    def __init__(
        self,
        message: str,
        *,
        peer_id: str | None = None,
        service: str | None = None,
    ) -> None:
        super().__init__(message)
        self.peer_id = peer_id
        self.service = service


# ------------------------------------------------------------------ tuning & routing helpers


def normalize_channel_class(value: str) -> str:
    """Normalize a channel class label to ``'control'`` or ``'bulk'``."""
    norm = str(value).strip().lower()
    if norm in ("control", "ctrl"):
        return CHANNEL_CLASS_CONTROL
    if norm in ("bulk", "data"):
        return CHANNEL_CLASS_BULK
    raise ValueError(
        f"invalid fabric channel_class {value!r}: expected 'control' or 'bulk'"
    )


def validate_max_parallel_streams(value: int) -> int:
    """Validate bounded bulk stream concurrency in ``[1, 16]``."""
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not MIN_MAX_PARALLEL_STREAMS <= value <= MAX_PARALLEL_STREAMS_CAP
    ):
        raise ValueError(
            f"max_parallel_streams must be an integer in "
            f"[{MIN_MAX_PARALLEL_STREAMS}, {MAX_PARALLEL_STREAMS_CAP}], got {value!r}"
        )
    return int(value)


@dataclass(frozen=True)
class FabricStreamTuning:
    """Dual-tier channel classification and ``TCP_NOTSENT_LOWAT`` tuning.

    Control and metadata streams default to ``control`` (64 KiB
    ``TCP_NOTSENT_LOWAT``) while weight tensor streams default to ``bulk``
    (128 KiB ``TCP_NOTSENT_LOWAT``), mirroring the Rust ``yeto-fabric``
    isolated Yamux pools.
    """

    control_notsent_lowat: int = CONTROL_TCP_NOTSENT_LOWAT
    bulk_notsent_lowat: int = BULK_TCP_NOTSENT_LOWAT
    default_channel_class: str = CHANNEL_CLASS_BULK
    service_channel_classes: Mapping[str, str] = field(default_factory=dict)
    max_parallel_streams: int = DEFAULT_MAX_PARALLEL_STREAMS

    def __post_init__(self) -> None:
        if int(self.control_notsent_lowat) < 0:
            raise ValueError(
                f"control_notsent_lowat must be >= 0, got {self.control_notsent_lowat!r}"
            )
        if int(self.bulk_notsent_lowat) < 0:
            raise ValueError(
                f"bulk_notsent_lowat must be >= 0, got {self.bulk_notsent_lowat!r}"
            )
        validate_max_parallel_streams(self.max_parallel_streams)
        norm_default = normalize_channel_class(self.default_channel_class)
        object.__setattr__(self, "default_channel_class", norm_default)
        normalized_map = {
            str(svc): normalize_channel_class(cls)
            for svc, cls in self.service_channel_classes.items()
        }
        object.__setattr__(self, "service_channel_classes", normalized_map)

    def select_channel_class(
        self,
        service: str,
        *,
        explicit_class: str | None = None,
        fabric_service: str | None = None,
    ) -> str:
        """Select ``'control'`` or ``'bulk'`` for a stream open or listener."""
        if explicit_class is not None:
            return normalize_channel_class(explicit_class)
        for key in (service, fabric_service):
            if key and key in self.service_channel_classes:
                return self.service_channel_classes[key]
        probe = fabric_service or service
        tokens = {
            tok for tok in re.split(r"[^a-z0-9]+", probe.lower()) if tok
        }
        if tokens & _CONTROL_SERVICE_TOKENS:
            return CHANNEL_CLASS_CONTROL
        return self.default_channel_class

    def notsent_lowat_for(self, channel_class: str) -> int:
        """Return configured ``TCP_NOTSENT_LOWAT`` bytes for ``channel_class``."""
        norm = normalize_channel_class(channel_class)
        if norm == CHANNEL_CLASS_CONTROL:
            return int(self.control_notsent_lowat)
        return int(self.bulk_notsent_lowat)


def resolve_fabric_service(
    service: str,
    *,
    expected_run_id: str,
    expected_peer_id: str | None = None,
    service_map: Mapping[str, str] | None = None,
) -> str:
    """Translate a weight-stream service route into a valid ``yeto-fabric`` service name.

    Accepts either:
      * a canonical route ``<prefix>/<run_id>/<target_node_id>`` produced by
        :func:`weight_stream.service_route`, enforcing that the embedded
        ``run_id`` (and ``target_node_id``, when ``expected_peer_id`` is given)
        match the authenticated session parameters; or
      * a plain ``yeto-fabric`` service name matching ``[A-Za-z0-9._-]{1,128}``.
    """
    if not isinstance(service, str) or not service:
        raise ValueError(f"service name must be a non-empty string, got {service!r}")

    mapping = service_map or {}
    if "/" in service:
        parts = service.split("/")
        if len(parts) != 3 or not all(parts):
            raise ValueError(
                f"malformed weight-stream service route {service!r}: "
                "expected '<prefix>/<run_id>/<node_id>'"
            )
        prefix, route_run_id, route_node_id = parts
        if route_run_id != expected_run_id:
            raise AuthenticationError(
                f"service route run_id {route_run_id!r} != expected {expected_run_id!r}"
            )
        if expected_peer_id is not None and route_node_id != expected_peer_id:
            raise AuthenticationError(
                f"service route target node_id {route_node_id!r} != expected {expected_peer_id!r}"
            )
        resolved = mapping.get(service) or mapping.get(prefix) or prefix
    else:
        resolved = mapping.get(service, service)

    if not _FABRIC_SERVICE_RE.fullmatch(resolved):
        raise ValueError(
            f"resolved fabric service {resolved!r} (from {service!r}) contains invalid characters; "
            "expected [A-Za-z0-9._-]{1,128}"
        )
    return resolved


def _tune_tcp_socket(sock: socket.socket, *, lowat_bytes: int) -> bool:
    """Apply ``TCP_NODELAY`` and ``TCP_NOTSENT_LOWAT`` to IPv4/IPv6 TCP sockets only."""
    if sock.family not in (socket.AF_INET, socket.AF_INET6):
        return False
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass
    return set_tcp_notsent_lowat(sock, lowat_bytes)


def _validate_loopback_host(host: str) -> str:
    """Enforce that local receiver listeners bind strictly to loopback (0 inbound ports)."""
    clean = host.strip()
    if clean in _LOOPBACK_HOSTS:
        return clean
    try:
        addr = ipaddress.ip_address(clean)
    except ValueError as exc:
        raise ValueError(
            f"refusing non-loopback receiver bind host {host!r}: "
            "use 127.0.0.1, ::1, or localhost to preserve zero inbound ports"
        ) from exc
    if not addr.is_loopback:
        raise ValueError(
            f"refusing non-loopback receiver bind host {host!r}: "
            "use 127.0.0.1, ::1, or localhost to preserve zero inbound ports"
        )
    return clean


# ------------------------------------------------------------------ identity mapping & validation


def map_tls_peer_identity(
    identity: PeerIdentity | TlsPeerIdentity | str,
    *,
    cluster_id: str = "fabric",
    role_override: str | None = None,
    role_map: Mapping[str, str] | None = None,
    subject: str = "",
) -> PeerIdentity:
    """Map a C5a ``tls_pki.PeerIdentity`` or URI SAN into a ``weight_stream.PeerIdentity``.

    Supports:
      * :class:`weight_stream.PeerIdentity` (returned directly, with optional ``role_override``)
      * :class:`yeto.tls_pki.PeerIdentity`
      * C5a URN strings ``urn:yeto:run:<run_id>:role:<role>:id:<member_id>``
      * SPIFFE URI strings ``spiffe://yeto.local/cluster/.../run/.../role/.../node/...``
    """
    if isinstance(identity, PeerIdentity):
        if role_override is None:
            return identity
        return PeerIdentity(
            cluster_id=identity.cluster_id,
            node_id=identity.node_id,
            run_id=identity.run_id,
            role=role_override,
            subject=subject or identity.subject,
        )

    if isinstance(identity, str):
        if identity.startswith(f"spiffe://{SPIFFE_TRUST_DOMAIN}/"):
            parsed_spiffe = PeerIdentity.from_spiffe_uri(identity, subject=subject or identity)
            return map_tls_peer_identity(
                parsed_spiffe,
                cluster_id=cluster_id,
                role_override=role_override,
                role_map=role_map,
                subject=subject or identity,
            )
        if identity.startswith("urn:yeto:run:"):
            try:
                tls_ident = parse_identity_uri(identity)
            except TlsIdentityError as exc:
                raise AuthenticationError(f"malformed yeto mTLS URI SAN: {exc}") from exc
            return map_tls_peer_identity(
                tls_ident,
                cluster_id=cluster_id,
                role_override=role_override,
                role_map=role_map,
                subject=subject or identity,
            )
        raise AuthenticationError(f"unsupported peer identity URI: {identity!r}")

    if isinstance(identity, TlsPeerIdentity):
        effective_map = DEFAULT_TLS_TO_STREAM_ROLE_MAP if role_map is None else role_map
        mapped_role = (
            role_override
            if role_override is not None
            else effective_map.get(identity.role, identity.role)
        )
        return PeerIdentity(
            cluster_id=cluster_id,
            node_id=identity.member_id,
            run_id=identity.run_id,
            role=mapped_role,
            subject=subject or identity.uri,
        )

    raise AuthenticationError(
        f"unsupported peer identity object of type {type(identity).__name__}"
    )


def validate_peer_identity(
    peer: PeerIdentity,
    *,
    expected_run_id: str,
    allowed_roles: frozenset[str],
    expected_node_id: str | None = None,
) -> PeerIdentity:
    """Enforce ``run_id``, role, and optional ``node_id`` bindings on ``peer``."""
    if not peer.run_id or peer.run_id != expected_run_id:
        raise AuthenticationError(
            f"peer run_id {peer.run_id!r} != expected {expected_run_id!r} (node={peer.node_id!r})"
        )
    if not peer.role or peer.role not in allowed_roles:
        raise AuthenticationError(
            f"peer role {peer.role!r} is not authorized (allowed={sorted(allowed_roles)}, "
            f"node={peer.node_id!r})"
        )
    if expected_node_id is not None and peer.node_id != expected_node_id:
        raise AuthenticationError(
            f"peer node_id {peer.node_id!r} != expected {expected_node_id!r}"
        )
    return peer


def extract_fabric_peer_identity(
    ssl_sock: ssl.SSLSocket,
    *,
    cluster_id: str = "fabric",
    role_map: Mapping[str, str] | None = None,
) -> PeerIdentity:
    """Extract a :class:`PeerIdentity` from either a SPIFFE or C5a URN certificate SAN."""
    cert = ssl_sock.getpeercert()
    if not cert:
        raise AuthenticationError("peer presented no verified certificate")
    sans = cert.get("subjectAltName") or ()
    subject = str(cert.get("subject") or "")
    for kind, value in sans:
        if kind != "URI" or not isinstance(value, str):
            continue
        if value.startswith(f"spiffe://{SPIFFE_TRUST_DOMAIN}/"):
            return extract_peer_identity(ssl_sock)
        if value.startswith("urn:yeto:run:"):
            return map_tls_peer_identity(
                value,
                cluster_id=cluster_id,
                role_map=role_map,
                subject=subject or value,
            )
    raise AuthenticationError("peer certificate missing yeto URN or SPIFFE identity SAN URI")


# ------------------------------------------------------------------ error mapping


def _map_fabric_exception(
    exc: BaseException,
    *,
    peer_id: str | None = None,
    service: str | None = None,
    allow_eof: bool = False,
) -> BaseException:
    if isinstance(exc, AuthenticationError):
        return exc
    if isinstance(exc, FabricUnauthorizedError):
        return AuthenticationError(
            f"fabric authorization rejected (peer={peer_id!r}, service={service!r}): {exc}"
        )
    if isinstance(exc, FabricNonDeliveryError):
        return FabricStreamNonDeliveryError(
            f"fabric non-delivery (peer={peer_id!r}, service={service!r}): {exc}",
            peer_id=peer_id,
            service=service,
        )
    if isinstance(exc, FabricTransportError):
        cause = exc.__cause__
        if allow_eof and isinstance(cause, EOFError):
            return EOFError(str(cause))
        if isinstance(cause, (TimeoutError, socket.timeout)):
            return FabricStreamTimeoutError(
                f"fabric stream timed out (peer={peer_id!r}, service={service!r}): {exc}",
                peer_id=peer_id,
                service=service,
            )
        return FabricStreamTransportError(
            f"fabric stream transport error (peer={peer_id!r}, service={service!r}): {exc}",
            peer_id=peer_id,
            service=service,
        )
    if isinstance(exc, FabricError):
        return FabricStreamTransportError(
            f"fabric error (peer={peer_id!r}, service={service!r}): {exc}",
            peer_id=peer_id,
            service=service,
        )
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return FabricStreamTimeoutError(
            f"stream timed out (peer={peer_id!r}, service={service!r}): {exc}",
            peer_id=peer_id,
            service=service,
        )
    if isinstance(exc, OSError):
        return FabricStreamTransportError(
            f"stream I/O failed (peer={peer_id!r}, service={service!r}): {exc}",
            peer_id=peer_id,
            service=service,
        )
    return exc


# ------------------------------------------------------------------ ByteStream adapters


class FabricByteStream(ByteStream):
    """``weight_stream.ByteStream`` adapter wrapping a C5a :class:`FabricStream`.

    Uses direct ``sock.recv_into`` when backed by a real OS socket so large
    ``CHUNK_DATA`` frames land straight into the caller's preallocated buffer
    without extra intermediate copies, while remaining compatible with
    duck-typed or mocked :class:`FabricStream` objects in unit tests.
    """

    def __init__(
        self,
        stream: FabricStream,
        peer: PeerIdentity,
        *,
        channel_class: str = CHANNEL_CLASS_BULK,
        notsent_lowat: int = BULK_TCP_NOTSENT_LOWAT,
        tls_sock: ssl.SSLSocket | None = None,
    ) -> None:
        self._stream = stream
        self._peer = peer
        self.channel_class = normalize_channel_class(channel_class)
        self.notsent_lowat = int(notsent_lowat)
        self._tls_sock = tls_sock
        self._closed = False
        self._write_closed = False
        self._pool_key: tuple[str, str] | None = None
        self.reused_from_pool: bool = False

    @property
    def is_closed(self) -> bool:
        return self._closed or bool(getattr(self._stream, "_closed", False))

    @property
    def is_write_closed(self) -> bool:
        return self._write_closed

    def is_idle_healthy(self) -> bool:
        """Return True if this stream is open, not half-closed, and has no pending EOF/error."""
        if self.is_closed or self._write_closed:
            return False
        raw = self._tls_sock if self._tls_sock is not None else getattr(self._stream, "_sock", None)
        if isinstance(raw, socket.socket):
            if raw.fileno() < 0:
                return False
            try:
                readable, _, errored = select.select([raw], [], [raw], 0.0)
                if readable or errored:
                    return False
            except (OSError, ValueError):
                return False
        return True

    @property
    def fabric_stream(self) -> FabricStream:
        return self._stream

    @property
    def bytes_sent(self) -> int:
        return int(getattr(self._stream, "bytes_sent", 0))

    @property
    def bytes_received(self) -> int:
        return int(getattr(self._stream, "bytes_received", 0))

    def _active_raw_socket(self) -> socket.socket | None:
        if self._closed:
            raise FabricStreamTransportError(
                "fabric byte stream is already closed",
                peer_id=self._peer.node_id,
                service=getattr(self._stream, "service", None),
            )
        if self._tls_sock is not None:
            return self._tls_sock
        raw = getattr(self._stream, "_sock", None)
        if isinstance(raw, socket.socket):
            if getattr(self._stream, "_closed", False):
                raise FabricStreamTransportError(
                    "fabric stream is already closed",
                    peer_id=self._peer.node_id,
                    service=getattr(self._stream, "service", None),
                )
            return raw
        return None

    def read_exact(self, n: int) -> bytes:
        if n == 0:
            return b""
        buf = bytearray(n)
        self.readinto_exact(buf)
        return bytes(buf)

    def readinto_exact(self, buf: bytearray | memoryview) -> int:
        mv = memoryview(buf)
        total = len(mv)
        if total == 0:
            return 0
        peer_id = self._peer.node_id
        service = getattr(self._stream, "service", None)

        raw_sock = self._active_raw_socket()
        if raw_sock is not None:
            got = 0
            try:
                while got < total:
                    chunk = raw_sock.recv_into(mv[got:])
                    if chunk == 0:
                        raise EOFError(f"fabric stream closed after {got}/{total} bytes")
                    got += chunk
            except EOFError:
                raise
            except (TimeoutError, socket.timeout, OSError) as exc:
                raise _map_fabric_exception(exc, peer_id=peer_id, service=service) from exc
            if hasattr(self._stream, "bytes_received"):
                self._stream.bytes_received = int(self._stream.bytes_received) + got
            return total

        # Fallback path for mocked / duck-typed FabricStream implementations.
        try:
            data = self._stream.read_exact(total)
        except BaseException as exc:
            mapped = _map_fabric_exception(
                exc, peer_id=peer_id, service=service, allow_eof=True
            )
            if mapped is exc:
                raise
            raise mapped from exc
        if len(data) != total:
            raise EOFError(f"fabric stream short read {len(data)}/{total} bytes")
        mv[:] = data
        return total

    def write_all(self, data: bytes | bytearray | memoryview) -> None:
        if not data:
            return
        peer_id = self._peer.node_id
        service = getattr(self._stream, "service", None)
        if self._tls_sock is not None:
            if self._closed:
                raise FabricStreamTransportError(
                    "fabric byte stream is already closed",
                    peer_id=peer_id,
                    service=service,
                )
            try:
                self._tls_sock.sendall(data)
            except (TimeoutError, socket.timeout, OSError) as exc:
                raise _map_fabric_exception(exc, peer_id=peer_id, service=service) from exc
            if hasattr(self._stream, "bytes_sent"):
                self._stream.bytes_sent = int(self._stream.bytes_sent) + len(data)
            return

        try:
            self._stream.write_all(data)
        except BaseException as exc:
            mapped = _map_fabric_exception(exc, peer_id=peer_id, service=service)
            if mapped is exc:
                raise
            raise mapped from exc

    def flush(self) -> None:
        if self._tls_sock is not None:
            if self._closed:
                raise FabricStreamTransportError(
                    "fabric byte stream is already closed",
                    peer_id=self._peer.node_id,
                    service=getattr(self._stream, "service", None),
                )
            return
        try:
            self._stream.flush()
        except BaseException as exc:
            mapped = _map_fabric_exception(
                exc,
                peer_id=self._peer.node_id,
                service=getattr(self._stream, "service", None),
            )
            if mapped is exc:
                raise
            raise mapped from exc

    def close_write(self) -> None:
        if self._closed or self._write_closed:
            return
        self._write_closed = True
        if self._tls_sock is not None:
            try:
                self._tls_sock.shutdown(socket.SHUT_WR)
            except OSError:
                pass
            return
        try:
            self._stream.shutdown_write()
        except (FabricTransportError, OSError):
            pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._tls_sock is not None:
            try:
                self._tls_sock.close()
            except OSError:
                pass
        try:
            self._stream.close()
        except (FabricError, OSError):
            pass

    def peer_identity(self) -> PeerIdentity:
        return self._peer

    def set_timeout(self, timeout_s: float | None) -> None:
        peer_id = self._peer.node_id
        service = getattr(self._stream, "service", None)
        if self._tls_sock is not None:
            try:
                self._tls_sock.settimeout(timeout_s)
            except OSError as exc:
                raise _map_fabric_exception(exc, peer_id=peer_id, service=service) from exc
            return
        try:
            self._stream.settimeout(timeout_s)
        except BaseException as exc:
            mapped = _map_fabric_exception(exc, peer_id=peer_id, service=service)
            if mapped is exc:
                raise
            raise mapped from exc


class _LocalAcceptedByteStream(ByteStream):
    """``ByteStream`` backing an inbound connection accepted behind ``yeto-fabric agent``."""

    def __init__(
        self,
        sock: socket.socket,
        peer: PeerIdentity,
        *,
        channel_class: str,
        notsent_lowat: int,
    ) -> None:
        self._sock = sock
        self._peer = peer
        self.channel_class = channel_class
        self.notsent_lowat = notsent_lowat
        self._closed = False

    def read_exact(self, n: int) -> bytes:
        if n == 0:
            return b""
        buf = bytearray(n)
        self.readinto_exact(buf)
        return bytes(buf)

    def readinto_exact(self, buf: bytearray | memoryview) -> int:
        mv = memoryview(buf)
        total = len(mv)
        if total == 0:
            return 0
        got = 0
        try:
            while got < total:
                chunk = self._sock.recv_into(mv[got:])
                if chunk == 0:
                    raise EOFError(f"local fabric stream closed after {got}/{total} bytes")
                got += chunk
        except EOFError:
            raise
        except (TimeoutError, socket.timeout, OSError) as exc:
            raise _map_fabric_exception(exc, peer_id=self._peer.node_id) from exc
        return total

    def write_all(self, data: bytes | bytearray | memoryview) -> None:
        if not data:
            return
        try:
            self._sock.sendall(data)
        except (TimeoutError, socket.timeout, OSError) as exc:
            raise _map_fabric_exception(exc, peer_id=self._peer.node_id) from exc

    def close_write(self) -> None:
        if not self._closed:
            try:
                self._sock.shutdown(socket.SHUT_WR)
            except OSError:
                pass

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._sock.close()
            except OSError:
                pass

    def peer_identity(self) -> PeerIdentity:
        return self._peer

    def set_timeout(self, timeout_s: float | None) -> None:
        self._sock.settimeout(timeout_s)


# ------------------------------------------------------------------ receiver listener adapter


class FabricStreamListener(StreamListener):
    """Local-only listener exposing a receiver service to ``yeto-fabric agent``.

    Binds strictly to a loopback TCP address (``127.0.0.1`` / ``::1``) or a
    ``0600`` Unix Domain Socket so compute nodes maintain zero external inbound
    ports while ``yeto-fabric agent`` dials out to ``yeto-fabric gateway`` over
    TLS 1.3 mTLS.
    """

    def __init__(
        self,
        sock: socket.socket,
        *,
        service: str,
        fabric_service: str,
        channel_class: str,
        notsent_lowat: int,
        handler: Callable[[ByteStream], None],
        expected_run_id: str,
        allowed_sender_roles: frozenset[str],
        default_peer_identity: PeerIdentity,
        peer_resolver: Callable[[socket.socket, str], PeerIdentity] | None = None,
        server_ssl_context: ssl.SSLContext | None = None,
        cluster_id: str = "fabric",
        role_map: Mapping[str, str] | None = None,
        stream_timeout_s: float | None = 30.0,
        unix_path: Path | None = None,
    ) -> None:
        self._sock = sock
        self.service = service
        self.fabric_service = fabric_service
        self.channel_class = normalize_channel_class(channel_class)
        self.notsent_lowat = int(notsent_lowat)
        self._handler = handler
        self._expected_run_id = expected_run_id
        self._allowed_sender_roles = allowed_sender_roles
        self._default_peer_identity = default_peer_identity
        self._peer_resolver = peer_resolver
        self._server_ssl_context = server_ssl_context
        self._cluster_id = cluster_id
        self._role_map = role_map
        self._stream_timeout_s = stream_timeout_s
        self._unix_path = unix_path

        if unix_path is not None:
            self._address = f"unix://{unix_path}"
            self._host = ""
            self._port = 0
        else:
            host, port = sock.getsockname()[:2]
            self._host = str(host)
            self._port = int(port)
            self._address = f"{self._host}:{self._port}"

        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        self.auth_errors: list[str] = []
        self._accept_thread = threading.Thread(
            target=self._accept_loop,
            name=f"yeto-fabric-ws-accept-{self._port or 'unix'}",
            daemon=True,
        )
        self._accept_thread.start()

    @property
    def address(self) -> str:
        return self._address

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        return self._port

    @property
    def unix_path(self) -> Path | None:
        return self._unix_path

    def agent_service_spec(self) -> str:
        """Return ``<fabric_service>=<host>:<port>:<channel_class>`` for ``yeto-fabric agent``."""
        if self._unix_path is not None:
            raise ValueError(
                "agent_service_spec() requires a loopback TCP listener; "
                f"listener is bound to Unix socket {self._unix_path}"
            )
        return f"{self.fabric_service}={self._host}:{self._port}:{self.channel_class}"

    def _record_auth_error(self, exc: Exception) -> None:
        with self._lock:
            self.auth_errors.append(str(exc))

    def _accept_loop(self) -> None:
        self._sock.settimeout(0.2)
        while not self._stop.is_set():
            try:
                conn, _addr = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            t = threading.Thread(
                target=self._serve_conn,
                args=(conn,),
                name=f"yeto-fabric-ws-conn-{self._port or 'unix'}",
                daemon=True,
            )
            with self._lock:
                self._threads = [x for x in self._threads if x.is_alive()]
                self._threads.append(t)
            t.start()

    def _serve_conn(self, raw_conn: socket.socket) -> None:
        active_conn: socket.socket = raw_conn
        try:
            _tune_tcp_socket(raw_conn, lowat_bytes=self.notsent_lowat)
            if self._stream_timeout_s is not None:
                raw_conn.settimeout(self._stream_timeout_s)

            if self._server_ssl_context is not None:
                tls_conn = self._server_ssl_context.wrap_socket(raw_conn, server_side=True)
                active_conn = tls_conn
                peer = extract_fabric_peer_identity(
                    tls_conn,
                    cluster_id=self._cluster_id,
                    role_map=self._role_map,
                )
            elif self._peer_resolver is not None:
                peer = self._peer_resolver(raw_conn, self.service)
            else:
                peer = self._default_peer_identity

            validate_peer_identity(
                peer,
                expected_run_id=self._expected_run_id,
                allowed_roles=self._allowed_sender_roles,
            )
        except Exception as exc:
            self._record_auth_error(exc)
            _log.warning("fabric weight stream inbound peer rejected: %s", exc)
            try:
                active_conn.close()
            except OSError:
                pass
            return

        stream = _LocalAcceptedByteStream(
            active_conn,
            peer,
            channel_class=self.channel_class,
            notsent_lowat=self.notsent_lowat,
        )
        try:
            self._handler(stream)
        finally:
            stream.close()

    def close(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._accept_thread.join(timeout=2.0)
        with self._lock:
            threads = list(self._threads)
        for t in threads:
            t.join(timeout=2.0)
        if self._unix_path is not None:
            try:
                self._unix_path.unlink(missing_ok=True)
            except OSError:
                pass


# ------------------------------------------------------------------ bounded concurrent bulk stream pool


@dataclass(frozen=True)
class BulkStreamPoolStats:
    """Telemetry snapshot of :class:`FabricBulkStreamPool`."""

    max_parallel_streams: int
    active_streams: int
    idle_streams: int
    peak_active_streams: int
    streams_opened: int
    streams_reused: int
    streams_discarded: int


class FabricBulkStreamPool:
    """Bounded concurrent ``bulk`` stream pool with warm connection reuse.

    Caps concurrent outbound ``bulk`` streams per ``(peer_id, fabric_service)``
    at ``max_parallel_streams`` (default 4, max 16), keeps ``control`` streams
    strictly isolated from the pool, and re-enforces ``run_id`` / role identity
    checks on every checkout (including warm pool hits).
    """

    def __init__(
        self,
        transport: "FabricWeightStreamTransport",
        *,
        max_parallel_streams: int = DEFAULT_MAX_PARALLEL_STREAMS,
    ) -> None:
        self._transport = transport
        self.max_parallel_streams = validate_max_parallel_streams(max_parallel_streams)
        self._lock = threading.Lock()
        self._semaphores: dict[tuple[str, str], threading.BoundedSemaphore] = {}
        self._idle: dict[tuple[str, str], deque[FabricByteStream]] = {}
        self._checked_out: dict[int, tuple[str, str]] = {}
        self._active = 0
        self._peak_active = 0
        self._opened = 0
        self._reused = 0
        self._discarded = 0
        self._closed = False

    def _slot_semaphore(self, key: tuple[str, str]) -> threading.BoundedSemaphore:
        with self._lock:
            sem = self._semaphores.get(key)
            if sem is None:
                sem = threading.BoundedSemaphore(self.max_parallel_streams)
                self._semaphores[key] = sem
            return sem

    def acquire(
        self,
        peer_id: str,
        service: str,
        *,
        run_id: str,
        timeout_s: float = 30.0,
        metadata: Mapping[str, str] | None = None,
    ) -> FabricByteStream:
        """Check out a warm or freshly dialed ``bulk`` stream with strict identity checks."""
        # Always enforce run_id, sender role, route binding, and target peer role
        # before consulting the warm idle pool.
        fabric_service = self._transport._validate_outbound_access(
            peer_id,
            service,
            run_id=run_id,
        )
        key = (str(peer_id), fabric_service)
        sem = self._slot_semaphore(key)
        acquired = sem.acquire(timeout=max(0.0, float(timeout_s)))
        if not acquired:
            raise FabricStreamTimeoutError(
                f"bulk stream pool exhausted for peer={peer_id!r}, service={fabric_service!r} "
                f"(max_parallel_streams={self.max_parallel_streams})",
                peer_id=peer_id,
                service=fabric_service,
            )

        reusable_stream: FabricByteStream | None = None
        try:
            with self._lock:
                if self._closed:
                    raise FabricStreamTransportError(
                        "bulk stream pool is closed",
                        peer_id=peer_id,
                        service=fabric_service,
                    )
                q = self._idle.get(key)
                while q:
                    candidate = q.popleft()
                    if candidate.is_idle_healthy():
                        reusable_stream = candidate
                        break
                    self._discarded += 1
                    try:
                        candidate.close()
                    except OSError:
                        pass

            if reusable_stream is not None:
                try:
                    reusable_stream.set_timeout(timeout_s)
                    reusable_stream.reused_from_pool = True
                except BaseException:
                    with self._lock:
                        self._discarded += 1
                    reusable_stream.close()
                    reusable_stream = None

            if reusable_stream is not None:
                with self._lock:
                    self._active += 1
                    if self._active > self._peak_active:
                        self._peak_active = self._active
                    self._reused += 1
                    self._checked_out[id(reusable_stream)] = key
                return reusable_stream

            fresh = self._transport.open_bulk_stream(
                peer_id,
                service,
                run_id=run_id,
                timeout_s=timeout_s,
                metadata=metadata,
            )
            if isinstance(fresh, FabricByteStream):
                fresh._pool_key = key
                fresh.reused_from_pool = False
            with self._lock:
                self._active += 1
                if self._active > self._peak_active:
                    self._peak_active = self._active
                self._opened += 1
                self._checked_out[id(fresh)] = key
            return fresh
        except BaseException:
            sem.release()
            raise

    def release(self, stream: FabricByteStream, *, reusable: bool = True) -> None:
        """Return a checked-out ``bulk`` stream to the warm pool or discard/close it."""
        sem: threading.BoundedSemaphore | None = None
        should_close = False
        with self._lock:
            key = self._checked_out.pop(id(stream), None)
            if key is None:
                if not reusable:
                    should_close = True
            else:
                self._active = max(0, self._active - 1)
                sem = self._semaphores.get(key)
                if (
                    reusable
                    and not self._closed
                    and isinstance(stream, FabricByteStream)
                    and stream.channel_class == CHANNEL_CLASS_BULK
                    and stream.is_idle_healthy()
                ):
                    q = self._idle.setdefault(key, deque())
                    if len(q) < self.max_parallel_streams:
                        q.append(stream)
                    else:
                        self._discarded += 1
                        should_close = True
                else:
                    self._discarded += 1
                    should_close = True
        if should_close:
            stream.close()
        if sem is not None:
            sem.release()

    @contextmanager
    def lease(
        self,
        peer_id: str,
        service: str,
        *,
        run_id: str,
        timeout_s: float = 30.0,
        metadata: Mapping[str, str] | None = None,
        reusable_on_ok: bool = True,
    ) -> Iterator[FabricByteStream]:
        """Context manager checking out a ``bulk`` stream and returning/discarding on exit."""
        stream = self.acquire(
            peer_id,
            service,
            run_id=run_id,
            timeout_s=timeout_s,
            metadata=metadata,
        )
        ok = False
        try:
            yield stream
            ok = True
        finally:
            self.release(stream, reusable=ok and reusable_on_ok)

    def warm(
        self,
        peer_id: str,
        service: str,
        *,
        run_id: str,
        count: int | None = None,
        timeout_s: float = 30.0,
        metadata: Mapping[str, str] | None = None,
    ) -> int:
        """Pre-open up to ``count`` (default ``max_parallel_streams``) warm ``bulk`` streams."""
        target = self.max_parallel_streams if count is None else min(
            self.max_parallel_streams, max(0, int(count))
        )
        if target == 0:
            return 0
        opened: list[FabricByteStream] = []
        try:
            for _ in range(target):
                opened.append(
                    self.acquire(
                        peer_id,
                        service,
                        run_id=run_id,
                        timeout_s=timeout_s,
                        metadata=metadata,
                    )
                )
        finally:
            for s in opened:
                self.release(s, reusable=True)
        return len(opened)

    def stats(self) -> BulkStreamPoolStats:
        with self._lock:
            idle_count = sum(len(q) for q in self._idle.values())
            return BulkStreamPoolStats(
                max_parallel_streams=self.max_parallel_streams,
                active_streams=self._active,
                idle_streams=idle_count,
                peak_active_streams=self._peak_active,
                streams_opened=self._opened,
                streams_reused=self._reused,
                streams_discarded=self._discarded,
            )

    def close(self) -> None:
        to_close: list[FabricByteStream] = []
        with self._lock:
            self._closed = True
            for q in self._idle.values():
                while q:
                    to_close.append(q.popleft())
            self._idle.clear()
        for stream in to_close:
            stream.close()


# ------------------------------------------------------------------ main transport adapter


class FabricWeightStreamTransport(WeightStreamTransport):
    """Production :class:`WeightStreamTransport` backed by C5a ``yeto-fabric``.

    Outbound streams are dialed through :meth:`FabricClient.open_stream` with
    explicit ``channel_class`` isolation (``control`` = 64 KiB, ``bulk`` =
    128 KiB ``TCP_NOTSENT_LOWAT``), a bounded concurrent ``bulk`` stream pool
    (``max_parallel_streams``, default 4, max 16, with warm connection reuse),
    and strict ``run_id`` / role checks.
    Inbound receiver endpoints bind locally on ``127.0.0.1`` (or a ``0600``
    Unix Domain Socket) behind a node's outbound-only ``yeto-fabric agent``.
    """

    def __init__(
        self,
        *,
        run_id: str,
        local_identity: PeerIdentity | TlsPeerIdentity | str,
        client: FabricClient | None = None,
        cluster_id: str = "fabric",
        tuning: FabricStreamTuning | None = None,
        max_parallel_streams: int | None = None,
        control_service: str | None = None,
        service_map: Mapping[str, str] | None = None,
        peer_identities: Mapping[str, PeerIdentity | TlsPeerIdentity | str] | None = None,
        default_target_role: str = "seed",
        allowed_sender_roles: frozenset[str] = DEFAULT_ALLOWED_SENDER_ROLES,
        allowed_target_roles: frozenset[str] = DEFAULT_ALLOWED_TARGET_ROLES,
        role_map: Mapping[str, str] | None = None,
        listen_host: str = "127.0.0.1",
        listen_port: int = 0,
        listen_unix_path: Path | str | None = None,
        listen_timeout_s: float | None = 30.0,
        inbound_peer_identity: PeerIdentity | TlsPeerIdentity | str | None = None,
        inbound_peer_role: str = "trainer",
        inbound_peer_node_id: str = "fabric-gateway",
        inbound_peer_resolver: Callable[[socket.socket, str], PeerIdentity] | None = None,
        server_ssl_context: ssl.SSLContext | None = None,
        client_ssl_context: ssl.SSLContext | None = None,
        client_server_hostname: str = "localhost",
        verify_node_online: bool = False,
    ) -> None:
        if not isinstance(run_id, str) or not run_id:
            raise ValueError(f"run_id must be a non-empty string, got {run_id!r}")
        self.run_id = run_id
        self.cluster_id = cluster_id
        self.role_map = dict(DEFAULT_TLS_TO_STREAM_ROLE_MAP if role_map is None else role_map)
        self.local_identity = map_tls_peer_identity(
            local_identity,
            cluster_id=cluster_id,
            role_map=self.role_map,
        )
        if self.local_identity.run_id != self.run_id:
            raise AuthenticationError(
                f"local identity run_id {self.local_identity.run_id!r} != transport run_id {self.run_id!r}"
            )

        self.client = client
        self.tuning = tuning or FabricStreamTuning()
        eff_parallel = (
            self.tuning.max_parallel_streams
            if max_parallel_streams is None
            else validate_max_parallel_streams(max_parallel_streams)
        )
        self.max_parallel_streams: int = eff_parallel
        self.control_service: str | None = control_service
        self.service_map: dict[str, str] = dict(service_map or {})
        self.default_target_role = default_target_role
        self.allowed_sender_roles = frozenset(allowed_sender_roles)
        self.allowed_target_roles = frozenset(allowed_target_roles)
        self.verify_node_online = bool(verify_node_online)

        self._peer_identities: dict[str, PeerIdentity] = {}
        for peer_key, raw_ident in (peer_identities or {}).items():
            self._peer_identities[str(peer_key)] = map_tls_peer_identity(
                raw_ident,
                cluster_id=cluster_id,
                role_map=self.role_map,
            )

        self._listen_host = _validate_loopback_host(listen_host)
        self._listen_port = int(listen_port)
        self._listen_unix_path = Path(listen_unix_path) if listen_unix_path is not None else None
        self._listen_timeout_s = listen_timeout_s

        if inbound_peer_identity is not None:
            self._inbound_peer_identity = map_tls_peer_identity(
                inbound_peer_identity,
                cluster_id=cluster_id,
                role_map=self.role_map,
            )
        else:
            self._inbound_peer_identity = PeerIdentity(
                cluster_id=cluster_id,
                node_id=inbound_peer_node_id,
                run_id=self.run_id,
                role=inbound_peer_role,
                subject=f"urn:yeto:run:{self.run_id}:role:fabric-gateway:id:{inbound_peer_node_id}",
            )
        self._inbound_peer_resolver = inbound_peer_resolver
        self._server_ssl_context = server_ssl_context
        self._client_ssl_context = client_ssl_context
        self._client_server_hostname = client_server_hostname

        self._lock = threading.Lock()
        self._listeners: list[FabricStreamListener] = []
        self.bulk_stream_pool = FabricBulkStreamPool(
            self,
            max_parallel_streams=self.max_parallel_streams,
        )

    def register_peer_identity(
        self,
        peer_id: str,
        identity: PeerIdentity | TlsPeerIdentity | str,
        *,
        role_override: str | None = None,
    ) -> PeerIdentity:
        """Register or update the expected attested :class:`PeerIdentity` for ``peer_id``."""
        mapped = map_tls_peer_identity(
            identity,
            cluster_id=self.cluster_id,
            role_override=role_override,
            role_map=self.role_map,
        )
        with self._lock:
            self._peer_identities[str(peer_id)] = mapped
        return mapped

    def _resolve_target_peer_identity(self, peer_id: str) -> PeerIdentity:
        with self._lock:
            known = self._peer_identities.get(peer_id)
        if known is not None:
            return validate_peer_identity(
                known,
                expected_run_id=self.run_id,
                allowed_roles=self.allowed_target_roles,
                expected_node_id=peer_id,
            )
        synthesized = PeerIdentity(
            cluster_id=self.cluster_id,
            node_id=peer_id,
            run_id=self.run_id,
            role=self.default_target_role,
            subject=f"urn:yeto:run:{self.run_id}:role:fabric-node:id:{peer_id}",
        )
        return validate_peer_identity(
            synthesized,
            expected_run_id=self.run_id,
            allowed_roles=self.allowed_target_roles,
            expected_node_id=peer_id,
        )

    def _check_node_online(
        self,
        peer_id: str,
        channel_class: str,
        *,
        timeout_s: float,
    ) -> None:
        if self.client is None:
            return
        try:
            nodes = self.client.list_nodes(timeout_s=min(5.0, max(0.5, timeout_s)))
        except FabricError as exc:
            raise FabricStreamNonDeliveryError(
                f"unable to query gateway pool health for {peer_id!r}: {exc}",
                peer_id=peer_id,
            ) from exc
        match = next((n for n in nodes if n.node_id == peer_id), None)
        if match is None:
            raise FabricStreamNonDeliveryError(
                f"node {peer_id!r} is not registered on fabric gateway",
                peer_id=peer_id,
            )
        healthy = (
            match.control_healthy_conns
            if channel_class == CHANNEL_CLASS_CONTROL
            else match.bulk_healthy_conns
        )
        if healthy <= 0:
            raise FabricStreamNonDeliveryError(
                f"node {peer_id!r} has no healthy {channel_class} reverse connections on gateway",
                peer_id=peer_id,
            )

    def _validate_outbound_access(
        self,
        peer_id: str,
        service: str,
        *,
        run_id: str,
    ) -> str:
        """Enforce run_id, local sender role, service route binding, and target peer identity."""
        if self.client is None:
            raise FabricStreamNonDeliveryError(
                "FabricClient is not configured on this transport (receiver-only instance)",
                peer_id=peer_id,
                service=service,
            )
        if run_id != self.run_id:
            raise AuthenticationError(
                f"requested run_id {run_id!r} != authenticated transport run_id {self.run_id!r}"
            )
        validate_peer_identity(
            self.local_identity,
            expected_run_id=self.run_id,
            allowed_roles=self.allowed_sender_roles,
        )
        fabric_service = resolve_fabric_service(
            service,
            expected_run_id=self.run_id,
            expected_peer_id=peer_id,
            service_map=self.service_map,
        )
        self._resolve_target_peer_identity(peer_id)
        return fabric_service

    def open_stream(
        self,
        peer_id: str,
        service: str,
        *,
        run_id: str,
        timeout_s: float = 30.0,
        channel_class: str | None = None,
        metadata: Mapping[str, str] | None = None,
    ) -> FabricByteStream:
        """Open an authenticated multiplexed stream to ``peer_id`` over ``yeto-fabric``."""
        fabric_service = self._validate_outbound_access(peer_id, service, run_id=run_id)
        assert self.client is not None
        selected_class = self.tuning.select_channel_class(
            service,
            explicit_class=channel_class,
            fabric_service=fabric_service,
        )
        lowat_bytes = self.tuning.notsent_lowat_for(selected_class)
        remote_peer = self._resolve_target_peer_identity(peer_id)

        if self.verify_node_online:
            self._check_node_online(peer_id, selected_class, timeout_s=timeout_s)

        stream_meta: dict[str, str] = {
            "protocol": PROTOCOL_VERSION,
            "run_id": self.run_id,
            "sender_cluster_id": self.local_identity.cluster_id,
            "sender_node_id": self.local_identity.node_id,
            "sender_role": self.local_identity.role,
            "channel_class": selected_class,
            "tcp_notsent_lowat": str(lowat_bytes),
            "weight_stream_service": service,
        }
        if metadata:
            for k, v in metadata.items():
                stream_meta[str(k)] = str(v)

        try:
            raw_stream = self.client.open_stream(
                peer_id,
                fabric_service,
                channel_class=selected_class,
                metadata=stream_meta,
                timeout_s=timeout_s,
            )
        except BaseException as exc:
            mapped = _map_fabric_exception(exc, peer_id=peer_id, service=fabric_service)
            if mapped is exc:
                raise
            raise mapped from exc

        raw_sock = getattr(raw_stream, "_sock", None)
        if isinstance(raw_sock, socket.socket):
            _tune_tcp_socket(raw_sock, lowat_bytes=lowat_bytes)

        tls_sock: ssl.SSLSocket | None = None
        if self._client_ssl_context is not None:
            if not isinstance(raw_sock, socket.socket):
                raw_stream.close()
                raise AuthenticationError(
                    "inner mTLS client_ssl_context requires a socket-backed FabricStream"
                )
            try:
                tls_sock = self._client_ssl_context.wrap_socket(
                    raw_sock,
                    server_hostname=self._client_server_hostname,
                )
                tls_sock.settimeout(timeout_s)
                cert_peer = extract_fabric_peer_identity(
                    tls_sock,
                    cluster_id=self.cluster_id,
                    role_map=self.role_map,
                )
                remote_peer = validate_peer_identity(
                    cert_peer,
                    expected_run_id=self.run_id,
                    allowed_roles=self.allowed_target_roles,
                    expected_node_id=peer_id,
                )
            except Exception as exc:
                try:
                    if tls_sock is not None:
                        tls_sock.close()
                except OSError:
                    pass
                raw_stream.close()
                if isinstance(exc, AuthenticationError):
                    raise
                raise AuthenticationError(f"inner mTLS verification failed: {exc}") from exc

        return FabricByteStream(
            raw_stream,
            remote_peer,
            channel_class=selected_class,
            notsent_lowat=lowat_bytes,
            tls_sock=tls_sock,
        )

    def open_control_stream(
        self,
        peer_id: str,
        service: str,
        *,
        run_id: str,
        timeout_s: float = 30.0,
        metadata: Mapping[str, str] | None = None,
    ) -> FabricByteStream:
        """Open a latency-sensitive control/metadata stream (64 KiB ``TCP_NOTSENT_LOWAT``)."""
        return self.open_stream(
            peer_id,
            service,
            run_id=run_id,
            timeout_s=timeout_s,
            channel_class=CHANNEL_CLASS_CONTROL,
            metadata=metadata,
        )

    def open_bulk_stream(
        self,
        peer_id: str,
        service: str,
        *,
        run_id: str,
        timeout_s: float = 30.0,
        metadata: Mapping[str, str] | None = None,
    ) -> FabricByteStream:
        """Open a high-throughput bulk weight stream (128 KiB ``TCP_NOTSENT_LOWAT``)."""
        return self.open_stream(
            peer_id,
            service,
            run_id=run_id,
            timeout_s=timeout_s,
            channel_class=CHANNEL_CLASS_BULK,
            metadata=metadata,
        )

    def acquire_bulk_stream(
        self,
        peer_id: str,
        service: str,
        *,
        run_id: str,
        timeout_s: float = 30.0,
        metadata: Mapping[str, str] | None = None,
    ) -> FabricByteStream:
        """Check out a bounded warm/fresh ``bulk`` stream (128 KiB ``TCP_NOTSENT_LOWAT``)."""
        return self.bulk_stream_pool.acquire(
            peer_id,
            service,
            run_id=run_id,
            timeout_s=timeout_s,
            metadata=metadata,
        )

    def release_bulk_stream(self, stream: FabricByteStream, *, reusable: bool = True) -> None:
        """Return a ``bulk`` stream to the warm pool or discard/close it."""
        self.bulk_stream_pool.release(stream, reusable=reusable)

    def bulk_stream_lease(
        self,
        peer_id: str,
        service: str,
        *,
        run_id: str,
        timeout_s: float = 30.0,
        metadata: Mapping[str, str] | None = None,
        reusable_on_ok: bool = True,
    ):
        """Context manager leasing a pooled ``bulk`` stream with warm reuse on clean exit."""
        return self.bulk_stream_pool.lease(
            peer_id,
            service,
            run_id=run_id,
            timeout_s=timeout_s,
            metadata=metadata,
            reusable_on_ok=reusable_on_ok,
        )

    def warm_bulk_streams(
        self,
        peer_id: str,
        service: str,
        *,
        run_id: str,
        count: int | None = None,
        timeout_s: float = 30.0,
        metadata: Mapping[str, str] | None = None,
    ) -> int:
        """Pre-warm up to ``count`` (default ``max_parallel_streams``) ``bulk`` streams."""
        return self.bulk_stream_pool.warm(
            peer_id,
            service,
            run_id=run_id,
            count=count,
            timeout_s=timeout_s,
            metadata=metadata,
        )

    def bulk_pool_stats(self) -> BulkStreamPoolStats:
        """Return telemetry counters for the bounded concurrent ``bulk`` stream pool."""
        return self.bulk_stream_pool.stats()

    def listen(
        self,
        service: str,
        handler: Callable[[ByteStream], None],
        *,
        channel_class: str | None = None,
        listen_port: int | None = None,
        listen_unix_path: Path | str | None = None,
    ) -> FabricStreamListener:
        """Bind a local-only endpoint for ``yeto-fabric agent`` to forward ``service``."""
        fabric_service = resolve_fabric_service(
            service,
            expected_run_id=self.run_id,
            expected_peer_id=self.local_identity.node_id,
            service_map=self.service_map,
        )
        selected_class = self.tuning.select_channel_class(
            service,
            explicit_class=channel_class,
            fabric_service=fabric_service,
        )
        lowat_bytes = self.tuning.notsent_lowat_for(selected_class)

        unix_target = (
            Path(listen_unix_path)
            if listen_unix_path is not None
            else self._listen_unix_path
        )
        if unix_target is not None:
            if not hasattr(socket, "AF_UNIX"):
                raise OSError("Unix Domain Sockets are unavailable on this platform")
            unix_target.parent.mkdir(parents=True, exist_ok=True)
            unix_target.unlink(missing_ok=True)
            srv_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                srv_sock.bind(str(unix_target))
                os.chmod(unix_target, 0o600)
                srv_sock.listen(64)
            except BaseException:
                srv_sock.close()
                unix_target.unlink(missing_ok=True)
                raise
        else:
            port = self._listen_port if listen_port is None else int(listen_port)
            family = socket.AF_INET6 if ":" in self._listen_host else socket.AF_INET
            srv_sock = socket.socket(family, socket.SOCK_STREAM)
            try:
                srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                srv_sock.bind((self._listen_host, port))
                srv_sock.listen(64)
            except BaseException:
                srv_sock.close()
                raise

        listener = FabricStreamListener(
            srv_sock,
            service=service,
            fabric_service=fabric_service,
            channel_class=selected_class,
            notsent_lowat=lowat_bytes,
            handler=handler,
            expected_run_id=self.run_id,
            allowed_sender_roles=self.allowed_sender_roles,
            default_peer_identity=self._inbound_peer_identity,
            peer_resolver=self._inbound_peer_resolver,
            server_ssl_context=self._server_ssl_context,
            cluster_id=self.cluster_id,
            role_map=self.role_map,
            stream_timeout_s=self._listen_timeout_s,
            unix_path=unix_target,
        )
        with self._lock:
            self._listeners.append(listener)
        return listener

    def node_status(self, node_id: str, *, timeout_s: float = 5.0) -> NodePoolStatus | None:
        """Query live reverse-pool health for ``node_id`` from the gateway admin endpoint."""
        if self.client is None:
            return None
        for status in self.client.list_nodes(timeout_s=timeout_s):
            if status.node_id == node_id:
                return status
        return None

    def fabric_metrics(self, *, timeout_s: float = 5.0) -> dict[str, Any]:
        """Return structured gateway metrics JSON (or empty dict on receiver-only instances)."""
        if self.client is None:
            return {}
        return self.client.metrics(timeout_s=timeout_s)

    def close(self) -> None:
        self.bulk_stream_pool.close()
        with self._lock:
            listeners = list(self._listeners)
            self._listeners.clear()
        for listener in listeners:
            listener.close()


__all__ = [
    "BULK_TCP_NOTSENT_LOWAT",
    "BulkStreamPoolStats",
    "CHANNEL_CLASS_BULK",
    "CHANNEL_CLASS_CONTROL",
    "CONTROL_TCP_NOTSENT_LOWAT",
    "DEFAULT_ALLOWED_TARGET_ROLES",
    "DEFAULT_BULK_SERVICE_NAME",
    "DEFAULT_CONTROL_SERVICE_NAME",
    "DEFAULT_MAX_PARALLEL_STREAMS",
    "DEFAULT_TLS_TO_STREAM_ROLE_MAP",
    "FabricBulkStreamPool",
    "FabricByteStream",
    "FabricStreamListener",
    "FabricStreamNonDeliveryError",
    "FabricStreamTimeoutError",
    "FabricStreamTransportError",
    "FabricStreamTuning",
    "FabricWeightStreamTransport",
    "MAX_PARALLEL_STREAMS_CAP",
    "MIN_MAX_PARALLEL_STREAMS",
    "extract_fabric_peer_identity",
    "map_tls_peer_identity",
    "normalize_channel_class",
    "resolve_fabric_service",
    "validate_max_parallel_streams",
    "validate_peer_identity",
]
