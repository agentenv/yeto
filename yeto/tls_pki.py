"""Per-run ephemeral PKI and mTLS identity helpers for yeto.

Each run generates an isolated ephemeral root CA whose private key remains on
the controller (never distributed to compute nodes). Leaf certificates bind the
run identifier, peer role, and member identifier in an X.509 URI Subject
Alternative Name:

    urn:yeto:run:<run_id>:role:<role>:id:<member_id>

Keys prefer Ed25519 and fall back to ECDSA P-256 when Ed25519 is unavailable.
Private key files are written atomically with mode 0600, and object
representations never expose private key material.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import ipaddress
import os
from pathlib import Path
import re
import secrets
import ssl
import tempfile
from typing import Iterable, Mapping

from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

VALID_ROLES = frozenset({
    "syncer",
    "learner",
    "subscriber",
    "controller",
    "fabric-gateway",
    "fabric-node",
})

SERVER_ROLES = frozenset({"syncer", "fabric-gateway"})

DEFAULT_CA_TTL_SECONDS = 7 * 24 * 3600
DEFAULT_LEAF_TTL_SECONDS = 24 * 3600
DEFAULT_CLOCK_SKEW_SECONDS = 60
DEFAULT_SYNCER_SNI_FALLBACK = "yeto-syncer.internal"

_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_URI_RE = re.compile(
    r"^urn:yeto:run:(?P<run_id>[A-Za-z0-9._-]{1,128})"
    r":role:(?P<role>[A-Za-z0-9._-]{1,64})"
    r":id:(?P<member_id>[A-Za-z0-9._-]{1,128})$"
)
# Built without embedding a literal PEM private-key marker in source text.
_PEM_BEGIN = "-----BEGIN "
_PEM_END = "-----END "
_PEM_PRIV_SUFFIX = "PRIVATE KEY-----"
_PEM_PRIVATE_KEY_RE = re.compile(
    re.escape(_PEM_BEGIN)
    + r"[A-Z0-9 ]*"
    + re.escape(_PEM_PRIV_SUFFIX)
    + r"[\s\S]*?"
    + re.escape(_PEM_END)
    + r"[A-Z0-9 ]*"
    + re.escape(_PEM_PRIV_SUFFIX)
)


class TlsPkiError(RuntimeError):
    """Base error for per-run PKI generation, loading, and verification."""


class TlsIdentityError(TlsPkiError):
    """Raised when a run/role/member identity or URI SAN is malformed."""


class TlsVerificationError(TlsPkiError):
    """Raised when certificate chain, key match, validity, or SAN checks fail."""


def _validate_segment(name: str, value: str) -> str:
    if not isinstance(value, str) or not _SEGMENT_RE.fullmatch(value):
        raise TlsIdentityError(
            f"invalid {name} {value!r}: must match {_SEGMENT_RE.pattern}"
        )
    return value


def _validate_role(role: str) -> str:
    if role not in VALID_ROLES:
        raise TlsIdentityError(
            f"unknown mTLS role {role!r}: expected one of {sorted(VALID_ROLES)}"
        )
    return role


def _normalize_member_id(role: str, member_id: str | int) -> str:
    raw = str(member_id)
    _validate_segment("member_id", raw)
    if role in ("learner", "subscriber"):
        if not raw.isdigit():
            raise TlsIdentityError(
                f"role {role!r} requires a non-negative integer member_id, got {raw!r}"
            )
        parsed = int(raw)
        if parsed < 0 or parsed > 0xFFFF_FFFF:
            raise TlsIdentityError(f"integer member_id out of u32 range: {raw!r}")
        if role == "learner" and (parsed & 0x8000_0000) != 0:
            raise TlsIdentityError(
                f"learner member_id must not set subscriber high bit: {raw!r}"
            )
    return raw


def format_identity_uri(run_id: str, role: str, member_id: str | int) -> str:
    """Format the canonical X.509 URI SAN for a yeto mTLS peer."""
    clean_run = _validate_segment("run_id", run_id)
    clean_role = _validate_role(role)
    clean_id = _normalize_member_id(clean_role, member_id)
    return f"urn:yeto:run:{clean_run}:role:{clean_role}:id:{clean_id}"


def parse_identity_uri(uri: str) -> "PeerIdentity":
    """Parse and validate a canonical yeto mTLS URI SAN."""
    if not isinstance(uri, str):
        raise TlsIdentityError(f"URI SAN must be a string, got {type(uri).__name__}")
    match = _URI_RE.fullmatch(uri)
    if match is None:
        raise TlsIdentityError(f"invalid yeto mTLS URI SAN: {uri!r}")
    run_id = match.group("run_id")
    role = _validate_role(match.group("role"))
    member_id = _normalize_member_id(role, match.group("member_id"))
    return PeerIdentity(run_id=run_id, role=role, member_id=member_id)


def default_syncer_server_name(run_id: str) -> str:
    """Return the per-run DNS SNI name bound into syncer server certificates."""
    clean_run = _validate_segment("run_id", run_id)
    dns_label = re.sub(r"[^a-z0-9-]", "-", clean_run.lower()).strip("-") or "run"
    dns_label = dns_label[:63].rstrip("-") or "run"
    return f"yeto-syncer.{dns_label}.internal"


def redact_pem_secrets(text: str) -> str:
    """Replace any PEM private-key block in text with a safe redaction marker."""
    return _PEM_PRIVATE_KEY_RE.sub("<REDACTED_PRIVATE_KEY>", text)


def _utc_now(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _generate_private_key(algorithm: str = "auto"):
    """Generate an Ed25519 key by default, falling back to ECDSA P-256."""
    alg = algorithm.lower()
    if alg not in ("auto", "ed25519", "ecdsa-p256"):
        raise TlsPkiError(
            f"unsupported algorithm {algorithm!r}: expected 'auto', 'ed25519', or 'ecdsa-p256'"
        )
    if alg in ("auto", "ed25519"):
        try:
            return ed25519.Ed25519PrivateKey.generate(), "ed25519"
        except Exception:
            if alg == "ed25519":
                raise
    return ec.generate_private_key(ec.SECP256R1()), "ecdsa-p256"


def _key_algorithm_name(key) -> str:
    if isinstance(key, (ed25519.Ed25519PrivateKey, ed25519.Ed25519PublicKey)):
        return "ed25519"
    if isinstance(key, (ec.EllipticCurvePrivateKey, ec.EllipticCurvePublicKey)):
        return "ecdsa-p256"
    return type(key).__name__


def _sign_certificate(builder: x509.CertificateBuilder, ca_key) -> x509.Certificate:
    if isinstance(ca_key, ed25519.Ed25519PrivateKey):
        return builder.sign(private_key=ca_key, algorithm=None)
    return builder.sign(private_key=ca_key, algorithm=hashes.SHA256())


def _serialize_private_key(key) -> bytes:
    return key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )


def _cert_sha256_hex(cert: x509.Certificate) -> str:
    return hashlib.sha256(cert.public_bytes(serialization.Encoding.DER)).hexdigest()


def _ensure_private_dir(directory: Path) -> None:
    if directory.exists():
        if not directory.is_dir():
            raise TlsPkiError(f"expected directory path, got non-directory: {directory}")
        return
    directory.mkdir(parents=True, mode=0o700, exist_ok=True)
    os.chmod(directory, 0o700)


def write_secret_file(path: Path | str, data: bytes, mode: int = 0o600) -> Path:
    """Atomically write a secret or certificate file with restricted permissions.

    The temporary file is created with ``O_EXCL`` and ``mode`` directly so the
    file never exists on disk with broader permissions than requested.
    """
    target = Path(path)
    _ensure_private_dir(target.parent)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    tmp_path: Path | None = None
    for _ in range(16):
        candidate = target.parent / f".{target.name}.{secrets.token_hex(8)}.tmp"
        try:
            fd = os.open(candidate, flags, mode)
            tmp_path = candidate
            break
        except FileExistsError:
            continue
    if tmp_path is None:
        raise TlsPkiError(f"failed to allocate temporary file beside {target}")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


@dataclass(frozen=True)
class PeerIdentity:
    """Authenticated peer identity encoded in a yeto leaf certificate URI SAN."""

    run_id: str
    role: str
    member_id: str

    def __post_init__(self) -> None:
        _validate_segment("run_id", self.run_id)
        _validate_role(self.role)
        _normalize_member_id(self.role, self.member_id)

    @property
    def uri(self) -> str:
        return format_identity_uri(self.run_id, self.role, self.member_id)


@dataclass(frozen=True)
class WrittenTlsFiles:
    """On-disk paths of materialized CA, leaf certificate, and 0600 private key."""

    ca_path: Path
    cert_path: Path
    key_path: Path
    identity: PeerIdentity

    def to_redacted_dict(self) -> dict[str, object]:
        return {
            "ca_path": str(self.ca_path),
            "cert_path": str(self.cert_path),
            "key_path": str(self.key_path),
            "identity_uri": self.identity.uri,
            "key_redacted": True,
        }


@dataclass(frozen=True)
class TlsMaterial:
    """Leaf certificate bundle issued by a per-run CA (never holds the CA key)."""

    identity: PeerIdentity
    ca_cert_pem: bytes
    cert_pem: bytes
    key_pem: bytes
    algorithm: str
    not_before: datetime
    not_after: datetime
    cert_sha256: str
    dns_names: tuple[str, ...] = ()
    ip_addresses: tuple[str, ...] = ()

    def __repr__(self) -> str:
        return (
            f"TlsMaterial(uri={self.identity.uri!r}, algorithm={self.algorithm!r}, "
            f"cert_sha256={self.cert_sha256[:16]!r}, "
            f"not_after={self.not_after.isoformat()!r}, key_redacted=True)"
        )

    def to_redacted_dict(self) -> dict[str, object]:
        return {
            "run_id": self.identity.run_id,
            "role": self.identity.role,
            "member_id": self.identity.member_id,
            "identity_uri": self.identity.uri,
            "algorithm": self.algorithm,
            "cert_sha256": self.cert_sha256,
            "not_before": self.not_before.isoformat(),
            "not_after": self.not_after.isoformat(),
            "dns_names": list(self.dns_names),
            "ip_addresses": list(self.ip_addresses),
            "key_redacted": True,
        }

    def write_files(
        self,
        directory: Path | str,
        *,
        prefix: str | None = None,
        ca_filename: str = "ca.crt",
        cert_filename: str | None = None,
        key_filename: str | None = None,
    ) -> WrittenTlsFiles:
        """Write CA cert, leaf cert, and 0600 private key atomically to disk."""
        root = Path(directory)
        _ensure_private_dir(root)
        stem = prefix or f"{self.identity.role}-{self.identity.member_id}"
        ca_path = write_secret_file(root / ca_filename, self.ca_cert_pem, mode=0o600)
        cert_path = write_secret_file(
            root / (cert_filename or f"{stem}.crt"), self.cert_pem, mode=0o600
        )
        key_path = write_secret_file(
            root / (key_filename or f"{stem}.key"), self.key_pem, mode=0o600
        )
        return WrittenTlsFiles(
            ca_path=ca_path,
            cert_path=cert_path,
            key_path=key_path,
            identity=self.identity,
        )


class RunCa:
    """Ephemeral per-run root Certificate Authority."""

    def __init__(
        self,
        *,
        run_id: str,
        ca_cert: x509.Certificate,
        ca_key,
        ca_cert_pem: bytes,
        ca_key_pem: bytes,
        algorithm: str,
    ) -> None:
        self.run_id = _validate_segment("run_id", run_id)
        self._ca_cert = ca_cert
        self._ca_key = ca_key
        self.ca_cert_pem = ca_cert_pem
        self._ca_key_pem = ca_key_pem
        self.algorithm = algorithm
        self.not_before = ca_cert.not_valid_before_utc
        self.not_after = ca_cert.not_valid_after_utc
        self.ca_sha256 = _cert_sha256_hex(ca_cert)

    def __repr__(self) -> str:
        return (
            f"RunCa(run_id={self.run_id!r}, algorithm={self.algorithm!r}, "
            f"ca_sha256={self.ca_sha256[:16]!r}, "
            f"not_after={self.not_after.isoformat()!r}, key_redacted=True)"
        )

    def to_redacted_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "algorithm": self.algorithm,
            "ca_sha256": self.ca_sha256,
            "not_before": self.not_before.isoformat(),
            "not_after": self.not_after.isoformat(),
            "key_redacted": True,
        }

    @classmethod
    def create(
        cls,
        run_id: str,
        *,
        ttl_seconds: int = DEFAULT_CA_TTL_SECONDS,
        algorithm: str = "auto",
        now: datetime | None = None,
    ) -> "RunCa":
        """Create a fresh ephemeral root CA bound to ``run_id``."""
        clean_run = _validate_segment("run_id", run_id)
        if ttl_seconds <= 0:
            raise TlsPkiError("CA ttl_seconds must be positive")
        key, alg_name = _generate_private_key(algorithm)
        ts = _utc_now(now)
        not_before = ts - timedelta(seconds=DEFAULT_CLOCK_SKEW_SECONDS)
        not_after = ts + timedelta(seconds=ttl_seconds)
        subject = x509.Name([
            x509.NameAttribute(NameOID.COMMON_NAME, f"yeto-run-ca-{clean_run}"),
        ])
        ski = x509.SubjectKeyIdentifier.from_public_key(key.public_key())
        builder = (
            x509.CertificateBuilder()
            .subject_name(subject)
            .issuer_name(subject)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(not_before)
            .not_valid_after(not_after)
            .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
            .add_extension(
                x509.KeyUsage(
                    digital_signature=True,
                    content_commitment=False,
                    key_encipherment=False,
                    data_encipherment=False,
                    key_agreement=False,
                    key_cert_sign=True,
                    crl_sign=True,
                    encipher_only=False,
                    decipher_only=False,
                ),
                critical=True,
            )
            .add_extension(ski, critical=False)
            .add_extension(
                x509.AuthorityKeyIdentifier.from_issuer_subject_key_identifier(ski),
                critical=False,
            )
        )
        cert = _sign_certificate(builder, key)
        cert_pem = cert.public_bytes(serialization.Encoding.PEM)
        key_pem = _serialize_private_key(key)
        return cls(
            run_id=clean_run,
            ca_cert=cert,
            ca_key=key,
            ca_cert_pem=cert_pem,
            ca_key_pem=key_pem,
            algorithm=alg_name,
        )

    @classmethod
    def from_pem(cls, run_id: str, ca_cert_pem: bytes, ca_key_pem: bytes) -> "RunCa":
        """Reload a persisted per-run CA from PEM bytes after checking key match."""
        clean_run = _validate_segment("run_id", run_id)
        try:
            cert = x509.load_pem_x509_certificate(ca_cert_pem)
            key = serialization.load_pem_private_key(ca_key_pem, password=None)
        except Exception as exc:
            raise TlsVerificationError(f"failed to load CA PEM: {exc}") from exc
        verify_cert_matches_key(ca_cert_pem, ca_key_pem)
        return cls(
            run_id=clean_run,
            ca_cert=cert,
            ca_key=key,
            ca_cert_pem=ca_cert_pem,
            ca_key_pem=ca_key_pem,
            algorithm=_key_algorithm_name(key),
        )

    def write_ca_files(
        self,
        directory: Path | str,
        *,
        ca_cert_filename: str = "ca.crt",
        ca_key_filename: str = "ca.key",
        write_key: bool = True,
    ) -> tuple[Path, Path | None]:
        """Write CA cert (and optionally the controller-only 0600 CA key)."""
        root = Path(directory)
        _ensure_private_dir(root)
        cert_path = write_secret_file(root / ca_cert_filename, self.ca_cert_pem, mode=0o600)
        key_path = None
        if write_key:
            key_path = write_secret_file(root / ca_key_filename, self._ca_key_pem, mode=0o600)
        return cert_path, key_path

    def issue_leaf(
        self,
        role: str,
        member_id: str | int,
        *,
        ttl_seconds: int = DEFAULT_LEAF_TTL_SECONDS,
        dns_names: Iterable[str] = (),
        ip_addresses: Iterable[str] = (),
        server_auth: bool | None = None,
        client_auth: bool = True,
        algorithm: str = "auto",
        now: datetime | None = None,
    ) -> TlsMaterial:
        """Issue a short-lived leaf certificate bound to this run and role."""
        clean_role = _validate_role(role)
        clean_id = _normalize_member_id(clean_role, member_id)
        if ttl_seconds <= 0:
            raise TlsPkiError("leaf ttl_seconds must be positive")
        identity = PeerIdentity(run_id=self.run_id, role=clean_role, member_id=clean_id)

        leaf_key, alg_name = _generate_private_key(algorithm)
        ts = _utc_now(now)
        not_before = ts - timedelta(seconds=DEFAULT_CLOCK_SKEW_SECONDS)
        not_after = min(ts + timedelta(seconds=ttl_seconds), self.not_after)
        if not_after <= not_before:
            raise TlsPkiError("CA validity window cannot accommodate requested leaf certificate")

        want_server_auth = (clean_role in SERVER_ROLES) if server_auth is None else bool(server_auth)
        ekus = []
        if want_server_auth:
            ekus.append(ExtendedKeyUsageOID.SERVER_AUTH)
        if client_auth:
            ekus.append(ExtendedKeyUsageOID.CLIENT_AUTH)
        if not ekus:
            raise TlsPkiError("leaf certificate must enable server_auth or client_auth")

        san_entries: list[x509.GeneralName] = [x509.UniformResourceIdentifier(identity.uri)]
        dns_list: list[str] = []
        seen_dns: set[str] = set()
        default_dns: tuple[str, ...] = ()
        if clean_role == "syncer":
            default_dns = (
                default_syncer_server_name(self.run_id),
                DEFAULT_SYNCER_SNI_FALLBACK,
                "localhost",
            )
        elif want_server_auth:
            default_dns = ("localhost",)
        for name in (*default_dns, *dns_names):
            clean_dns = name.strip()
            if clean_dns and clean_dns not in seen_dns:
                seen_dns.add(clean_dns)
                dns_list.append(clean_dns)
                san_entries.append(x509.DNSName(clean_dns))

        ip_list: list[str] = []
        seen_ips: set[str] = set()
        default_ips: tuple[str, ...] = ("127.0.0.1", "::1") if want_server_auth else ()
        for raw_ip in (*default_ips, *ip_addresses):
            addr = ipaddress.ip_address(raw_ip.strip())
            norm_ip = str(addr)
            if norm_ip not in seen_ips:
                seen_ips.add(norm_ip)
                ip_list.append(norm_ip)
                san_entries.append(x509.IPAddress(addr))

        ca_ski = self._ca_cert.extensions.get_extension_for_class(x509.SubjectKeyIdentifier).value
        subject = x509.Name([
            x509.NameAttribute(NameOID.COMMON_NAME, f"yeto-{clean_role}-{clean_id}"),
        ])
        builder = (
            x509.CertificateBuilder()
            .subject_name(subject)
            .issuer_name(self._ca_cert.subject)
            .public_key(leaf_key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(not_before)
            .not_valid_after(not_after)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(
                x509.KeyUsage(
                    digital_signature=True,
                    content_commitment=False,
                    key_encipherment=False,
                    data_encipherment=False,
                    key_agreement=False,
                    key_cert_sign=False,
                    crl_sign=False,
                    encipher_only=False,
                    decipher_only=False,
                ),
                critical=True,
            )
            .add_extension(x509.ExtendedKeyUsage(ekus), critical=False)
            .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
            .add_extension(
                x509.SubjectKeyIdentifier.from_public_key(leaf_key.public_key()),
                critical=False,
            )
            .add_extension(
                x509.AuthorityKeyIdentifier.from_issuer_subject_key_identifier(ca_ski),
                critical=False,
            )
        )
        cert = _sign_certificate(builder, self._ca_key)
        cert_pem = cert.public_bytes(serialization.Encoding.PEM)
        key_pem = _serialize_private_key(leaf_key)
        return TlsMaterial(
            identity=identity,
            ca_cert_pem=self.ca_cert_pem,
            cert_pem=cert_pem,
            key_pem=key_pem,
            algorithm=alg_name,
            not_before=cert.not_valid_before_utc,
            not_after=cert.not_valid_after_utc,
            cert_sha256=_cert_sha256_hex(cert),
            dns_names=tuple(dns_list),
            ip_addresses=tuple(ip_list),
        )


def _public_key_der(pub) -> bytes:
    return pub.public_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )


def verify_cert_matches_key(cert_pem: bytes, key_pem: bytes) -> None:
    """Ensure the PEM private key matches the certificate public key."""
    try:
        cert = x509.load_pem_x509_certificate(cert_pem)
        key = serialization.load_pem_private_key(key_pem, password=None)
    except Exception as exc:
        raise TlsVerificationError(f"failed to parse certificate or private key: {exc}") from exc
    if _public_key_der(cert.public_key()) != _public_key_der(key.public_key()):
        raise TlsVerificationError("certificate public key does not match private key")


def extract_identity_from_cert(cert: x509.Certificate) -> PeerIdentity:
    """Extract and validate the unique yeto URI SAN from a parsed X.509 cert."""
    try:
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    except x509.ExtensionNotFound as exc:
        raise TlsVerificationError("leaf certificate has no SubjectAlternativeName extension") from exc
    uris = [
        value for value in san.get_values_for_type(x509.UniformResourceIdentifier)
        if value.startswith("urn:yeto:run:")
    ]
    if len(uris) != 1:
        raise TlsVerificationError(
            f"leaf certificate must carry exactly one yeto URI SAN, found {len(uris)}"
        )
    try:
        return parse_identity_uri(uris[0])
    except TlsIdentityError as exc:
        raise TlsVerificationError(str(exc)) from exc


def verify_leaf_certificate(
    cert_pem: bytes,
    ca_cert_pem: bytes,
    *,
    expected_run_id: str | None = None,
    expected_role: str | None = None,
    expected_member_id: str | int | None = None,
    now: datetime | None = None,
) -> PeerIdentity:
    """Verify leaf signature against CA, validity window, and URI SAN claims."""
    try:
        leaf = x509.load_pem_x509_certificate(cert_pem)
        ca = x509.load_pem_x509_certificate(ca_cert_pem)
    except Exception as exc:
        raise TlsVerificationError(f"failed to parse X.509 PEM: {exc}") from exc

    try:
        ca_bc = ca.extensions.get_extension_for_class(x509.BasicConstraints).value
    except x509.ExtensionNotFound as exc:
        raise TlsVerificationError("CA certificate is missing BasicConstraints") from exc
    if not ca_bc.ca:
        raise TlsVerificationError("CA certificate does not have CA=true")

    if leaf.issuer != ca.subject:
        raise TlsVerificationError("leaf certificate issuer does not match CA subject")

    try:
        leaf.verify_directly_issued_by(ca)
    except (InvalidSignature, ValueError, TypeError) as exc:
        raise TlsVerificationError(f"leaf certificate signature check failed: {exc}") from exc

    ts = _utc_now(now)
    if ts < ca.not_valid_before_utc or ts > ca.not_valid_after_utc:
        raise TlsVerificationError("CA certificate is outside its validity window")
    if ts < leaf.not_valid_before_utc or ts > leaf.not_valid_after_utc:
        raise TlsVerificationError("leaf certificate is outside its validity window")

    identity = extract_identity_from_cert(leaf)
    if expected_run_id is not None and identity.run_id != expected_run_id:
        raise TlsVerificationError(
            f"certificate run_id {identity.run_id!r} does not match expected {expected_run_id!r}"
        )
    if expected_role is not None and identity.role != expected_role:
        raise TlsVerificationError(
            f"certificate role {identity.role!r} does not match expected {expected_role!r}"
        )
    if expected_member_id is not None and identity.member_id != str(expected_member_id):
        raise TlsVerificationError(
            f"certificate member_id {identity.member_id!r} does not match expected {str(expected_member_id)!r}"
        )
    return identity


def build_ssl_context(
    *,
    ca_path: Path | str | None = None,
    cert_path: Path | str | None = None,
    key_path: Path | str | None = None,
    ca_cert_pem: bytes | None = None,
    cert_pem: bytes | None = None,
    key_pem: bytes | None = None,
    server_side: bool = False,
    check_hostname: bool = True,
) -> ssl.SSLContext:
    """Build a TLS 1.3 mutual-TLS ``ssl.SSLContext`` from files or PEM bytes."""
    protocol = ssl.PROTOCOL_TLS_SERVER if server_side else ssl.PROTOCOL_TLS_CLIENT
    ctx = ssl.SSLContext(protocol)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.verify_mode = ssl.CERT_REQUIRED
    if not server_side:
        ctx.check_hostname = bool(check_hostname)

    if ca_path is not None:
        ctx.load_verify_locations(cafile=str(ca_path))
    elif ca_cert_pem is not None:
        ctx.load_verify_locations(cadata=ca_cert_pem.decode("ascii"))
    else:
        raise TlsPkiError("either ca_path or ca_cert_pem is required")

    if cert_path is not None and key_path is not None:
        ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
    elif cert_pem is not None and key_pem is not None:
        with tempfile.TemporaryDirectory(prefix="yeto-tls-ctx-") as tmp_dir:
            os.chmod(tmp_dir, 0o700)
            c_path = write_secret_file(Path(tmp_dir) / "leaf.crt", cert_pem, mode=0o600)
            k_path = write_secret_file(Path(tmp_dir) / "leaf.key", key_pem, mode=0o600)
            ctx.load_cert_chain(certfile=str(c_path), keyfile=str(k_path))
    else:
        raise TlsPkiError("certificate and private key must be provided as paths or PEM bytes")
    return ctx


class ReloadableTlsFiles:
    """Hot-reloadable in-memory validator and SSLContext holder for TLS files.

    Tracks ``(mtime_ns, size, inode)`` for CA, cert, and key files. A reload
    validates the new bundle (signature chain, key match, validity window, and
    URI SAN constraints) before atomically swapping the active snapshot; any
    validation failure leaves the previously active snapshot intact.
    """

    def __init__(
        self,
        *,
        ca_path: Path | str,
        cert_path: Path | str,
        key_path: Path | str,
        expected_run_id: str | None = None,
        expected_role: str | None = None,
        expected_member_id: str | int | None = None,
        server_side: bool = False,
        check_hostname: bool = True,
    ) -> None:
        self.ca_path = Path(ca_path)
        self.cert_path = Path(cert_path)
        self.key_path = Path(key_path)
        self.expected_run_id = expected_run_id
        self.expected_role = expected_role
        self.expected_member_id = None if expected_member_id is None else str(expected_member_id)
        self.server_side = server_side
        self.check_hostname = check_hostname
        self._fingerprint: tuple[tuple[int, int, int], ...] | None = None
        self._identity: PeerIdentity | None = None
        self._cert_sha256: str = ""
        self._ssl_context: ssl.SSLContext | None = None
        self._generation: int = 0
        self.reload()

    def _stat_fingerprint(self) -> tuple[tuple[int, int, int], ...]:
        stats = []
        for path in (self.ca_path, self.cert_path, self.key_path):
            st = path.stat()
            stats.append((st.st_mtime_ns, st.st_size, st.st_ino))
        return tuple(stats)

    def reload(self, *, now: datetime | None = None) -> PeerIdentity:
        """Read, verify, and atomically activate the on-disk TLS bundle."""
        fingerprint = self._stat_fingerprint()
        ca_pem = self.ca_path.read_bytes()
        cert_pem = self.cert_path.read_bytes()
        key_pem = self.key_path.read_bytes()
        verify_cert_matches_key(cert_pem, key_pem)
        identity = verify_leaf_certificate(
            cert_pem,
            ca_pem,
            expected_run_id=self.expected_run_id,
            expected_role=self.expected_role,
            expected_member_id=self.expected_member_id,
            now=now,
        )
        cert_obj = x509.load_pem_x509_certificate(cert_pem)
        ctx = build_ssl_context(
            ca_cert_pem=ca_pem,
            cert_pem=cert_pem,
            key_pem=key_pem,
            server_side=self.server_side,
            check_hostname=self.check_hostname,
        )
        self._fingerprint = fingerprint
        self._identity = identity
        self._cert_sha256 = _cert_sha256_hex(cert_obj)
        self._ssl_context = ctx
        self._generation += 1
        return identity

    def reload_if_changed(self, *, now: datetime | None = None) -> bool:
        """Reload if any tracked file changed; returns True when swapped."""
        if self._stat_fingerprint() == self._fingerprint:
            return False
        self.reload(now=now)
        return True

    @property
    def identity(self) -> PeerIdentity:
        assert self._identity is not None
        return self._identity

    @property
    def cert_sha256(self) -> str:
        return self._cert_sha256

    @property
    def ssl_context(self) -> ssl.SSLContext:
        assert self._ssl_context is not None
        return self._ssl_context

    @property
    def generation(self) -> int:
        return self._generation

    def to_redacted_dict(self) -> Mapping[str, object]:
        return {
            "ca_path": str(self.ca_path),
            "cert_path": str(self.cert_path),
            "key_path": str(self.key_path),
            "identity_uri": self.identity.uri,
            "cert_sha256": self.cert_sha256,
            "generation": self._generation,
            "key_redacted": True,
        }
