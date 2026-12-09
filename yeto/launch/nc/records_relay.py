"""The relay host side of ``agentic.setup.records_relay`` (one idempotent command).

AgentENV microVMs post their model calls to the sampler's records proxy. A sampler
node that passes port 22 only (a National Compute node: a private address behind
a 1:1 NAT whose cloud firewall passes 22 alone) cannot serve it directly, so each
node holds a reverse forward (``ssh -N -R <bind>:<port>:127.0.0.1:<proxy port>``,
:meth:`yeto.launch.agentic_setup.Provisioner.records_relay`) to a relay host the
microVMs reach. This module prepares that relay host once per run, from the same
sampler spec::

    python -m yeto.launch.nc records-relay --spec <spec> [--shards N] [--dry-run]

Three parts, each changed only when it differs from what is there (a second run
changes nothing; nothing here restarts sshd or drops a connection):

``sshd``      a drop-in ``/etc/ssh/sshd_config.d/60-yeto-records-relay.conf`` with
              ``GatewayPorts clientspecified`` (a forward may bind the public
              address) and ``ClientAliveInterval``, checked by ``sshd -t`` and
              ``sshd -T``, then a reload of the ssh service
``keys``      one restricted ``authorized_keys`` line per node key in a managed
              block of the relay user: ``restrict,port-forwarding,permitlisten=
              "<bind>:<port>"`` (a key can forward its shard's port and nothing
              else: no shell, no other port)
``firewall``  an iptables chain ``YETO-RECORDS-RELAY`` on the listen ports: accept
              from ``allow_cidrs`` (the sandbox workers' egress addresses), drop
              the rest; skipped with no ``allow_cidrs`` (the ports then answer
              anyone, the records secret still gates each request)

The relay host's own cloud firewall must pass the listen ports; that is set where
the host is ordered, not here. Only public keys leave the launcher.
"""

from __future__ import annotations

import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import os
import shlex
import subprocess
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .. import agentic_setup as su

SSHD_DROPIN = "/etc/ssh/sshd_config.d/60-yeto-records-relay.conf"
CHAIN = "YETO-RECORDS-RELAY"
SSHD_CONF = "GatewayPorts clientspecified\nClientAliveInterval 15\nClientAliveCountMax 4\n"
RESULT = "YETO_RELAY"
FABRIC_STATE_ROOT = "$HOME/.yeto/records-relay"
FABRIC_GATEWAY_ADMIN_PORT = 18490


class RelayError(RuntimeError):
    pass


@dataclass(frozen=True)
class Grant:
    """One ``authorized_keys`` line: a node key and the listen addresses it may bind."""

    shards: tuple[int, ...]
    public_key: str  # "<type> <base64>"
    listens: tuple[str, ...]

    def line(self, label: str) -> str:
        opts = ",".join(["restrict", "port-forwarding"] + [f'permitlisten="{a}"' for a in self.listens])
        shards = ",".join(map(str, self.shards))
        return f"{opts} {self.public_key} {su.RELAY_TAG}:{label}:{shards}"


@dataclass(frozen=True)
class FabricRouteGrant:
    """One unprivileged ``yeto-fabric gateway`` route grant for a sampler shard."""

    shard: int
    node_id: str
    listen: str
    forward: str


@dataclass(frozen=True)
class Plan:
    relay: su.RelaySection
    label: str
    grants: tuple[Grant, ...]
    fabric_routes: tuple[FabricRouteGrant, ...] = ()

    @property
    def backend(self) -> str:
        return self.relay.backend

    @property
    def is_fabric(self) -> bool:
        return self.relay.is_fabric

    @property
    def ports(self) -> tuple[int, ...]:
        if self.fabric_routes:
            return tuple(sorted({int(r.listen.rpartition(":")[2]) for r in self.fabric_routes}))
        return tuple(sorted({int(a.rpartition(":")[2]) for g in self.grants for a in g.listens}))


@dataclass(frozen=True)
class RecordsCallbackPolicy:
    """Ingress access policy for ``yeto-fabric`` records relay callbacks.

    Enforces optional source-IP CIDR filtering and constant-time URL path
    secret gating without modifying host ``iptables`` or ``sshd_config.d``.
    """

    allow_cidrs: tuple[str, ...] = ()
    path_secret: str | None = None

    def _networks(self) -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
        return tuple(ipaddress.ip_network(c, strict=False) for c in self.allow_cidrs)

    def ip_allowed(self, source_ip: str) -> bool:
        """Return True iff ``source_ip`` matches ``allow_cidrs`` (or no CIDRs are configured)."""
        nets = self._networks()
        if not nets:
            return True
        try:
            addr = ipaddress.ip_address(source_ip.strip())
        except ValueError:
            return False
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
            addr = addr.ipv4_mapped
        return any(addr.version == net.version and addr in net for net in nets)

    def secret_allowed(self, path: str) -> bool:
        """Validate the first URL path segment against ``path_secret`` in constant time."""
        if not self.path_secret:
            return True
        raw_path = urlsplit(path).path.lstrip("/")
        first_segment, _, _ = raw_path.partition("/")
        if not first_segment:
            return False
        return hmac.compare_digest(first_segment.encode("utf-8"), self.path_secret.encode("utf-8"))

    def authorize(self, source_ip: str, path: str) -> tuple[bool, int, str]:
        """Evaluate CIDR + path-secret checks; returns ``(allowed, status_code, reason)``."""
        if not self.ip_allowed(source_ip):
            return False, 403, "source IP rejected by allow_cidrs"
        if not self.secret_allowed(path):
            return False, 403, "invalid records path secret"
        return True, 200, "ok"


class FabricRecordsIngressProxy:
    """Unprivileged HTTP ingress guard routing sandbox callbacks over ``yeto-fabric``.

    Applies :class:`RecordsCallbackPolicy` (CIDR allowlist + constant-time path
    secret verification) before opening a ``yeto-fabric`` stream to the sampler
    node's ``RecordsProxy``. Never touches ``sshd_config.d`` or ``iptables``.
    """

    def __init__(
        self,
        *,
        policy: RecordsCallbackPolicy,
        node_id: str,
        service: str = su.DEFAULT_FABRIC_RECORDS_SERVICE,
        stream_opener: Callable[..., Any],
        bind_host: str = "127.0.0.1",
        bind_port: int = 0,
        timeout_s: float = 30.0,
    ) -> None:
        self.policy = policy
        self.node_id = node_id
        self.service = service
        self.stream_opener = stream_opener
        self.timeout_s = float(timeout_s)
        self.rejected_cidr = 0
        self.rejected_secret = 0
        self.forwarded = 0
        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer((bind_host, int(bind_port)), self._make_handler())
        self._server.daemon_threads = True
        self._thread: threading.Thread | None = None

    @property
    def address(self) -> tuple[str, int]:
        host, port = self._server.server_address[:2]
        return str(host), int(port)

    @property
    def base_url(self) -> str:
        host, port = self.address
        return f"http://{host}:{port}"

    def start(self) -> "FabricRecordsIngressProxy":
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.05},
            name=f"fabric-records-ingress-{self.node_id}",
            daemon=True,
        )
        self._thread.start()
        return self

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def __enter__(self) -> "FabricRecordsIngressProxy":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        proxy = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _forward(self) -> None:
                from yeto.fabric_client import FabricNonDeliveryError, FabricUnauthorizedError  # noqa: PLC0415

                client_ip = str(self.client_address[0])
                allowed, code, reason = proxy.policy.authorize(client_ip, self.path)
                if not allowed:
                    with proxy._lock:
                        if "allow_cidrs" in reason:
                            proxy.rejected_cidr += 1
                        else:
                            proxy.rejected_secret += 1
                    body = json.dumps({"error": reason}).encode("utf-8")
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(body)
                    return

                content_len = int(self.headers.get("Content-Length") or 0)
                req_body = self.rfile.read(content_len) if content_len > 0 else b""
                header_lines = [f"{self.command} {self.path} HTTP/1.1\r\n"]
                has_conn = False
                for k, v in self.headers.items():
                    if k.lower() == "connection":
                        has_conn = True
                        header_lines.append("Connection: close\r\n")
                    else:
                        header_lines.append(f"{k}: {v}\r\n")
                if not has_conn:
                    header_lines.append("Connection: close\r\n")
                header_lines.append("\r\n")
                raw_request = "".join(header_lines).encode("latin-1") + req_body

                try:
                    stream = proxy.stream_opener(
                        proxy.node_id,
                        proxy.service,
                        channel_class="bulk",
                        metadata={"client_ip": client_ip, "method": self.command},
                        timeout_s=proxy.timeout_s,
                    )
                except FabricNonDeliveryError as exc:
                    body = json.dumps({"error": f"non_delivery: {exc}"}).encode("utf-8")
                    self.send_response(503)
                    self.send_header("X-Yeto-Non-Delivery", "1")
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                except FabricUnauthorizedError as exc:
                    body = json.dumps({"error": f"unauthorized: {exc}"}).encode("utf-8")
                    self.send_response(403)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(body)
                    return

                with stream:
                    stream.write_all(raw_request)
                    if hasattr(stream, "shutdown_write"):
                        try:
                            stream.shutdown_write()
                        except Exception:  # noqa: BLE001
                            pass
                    resp_chunks: list[bytes] = []
                    while True:
                        chunk = stream.read(65536)
                        if not chunk:
                            break
                        resp_chunks.append(chunk)
                raw_resp = b"".join(resp_chunks)
                with proxy._lock:
                    proxy.forwarded += 1
                self.wfile.write(raw_resp)
                self.wfile.flush()
                self.close_connection = True

            def do_GET(self) -> None:  # noqa: N802
                self._forward()

            def do_POST(self) -> None:  # noqa: N802
                self._forward()

            def do_PUT(self) -> None:  # noqa: N802
                self._forward()

            def do_DELETE(self) -> None:  # noqa: N802
                self._forward()

        return _Handler


def load_section(
    spec: Mapping[str, Any],
    *,
    base_dir: str | Path | None,
    environ: Mapping[str, str] | None = None,
) -> su.RelaySection:
    """``agentic.setup.records_relay`` of a sampler spec; relative key paths resolve
    against ``base_dir`` (``{shard}`` is kept for :meth:`RelaySection.key_of`)."""
    doc = ((spec.get("agentic") or {}).get("setup") or {}) if isinstance(spec.get("agentic"), Mapping) else {}
    if not isinstance(doc, Mapping) or not doc.get("records_relay"):
        raise RelayError("the spec has no agentic.setup.records_relay section")

    def ref(value: Any, what: str) -> su.SecretRef:
        r = su.SecretRef.parse(value, what)
        if r.path:
            p = Path(r.path).expanduser()
            return su.SecretRef(path=str(p if p.is_absolute() or base_dir is None else Path(base_dir) / p))
        return r

    try:
        return su.parse_relay(
            doc,
            ref=ref,
            environ=environ,
            default_run_id=str(spec.get("run_prefix") or "default"),
        )
    except ValueError as error:
        raise RelayError(str(error)) from None


def public_key(ref: su.SecretRef, *, environ: Mapping[str, str] | None = None,
               run: Callable[..., Any] = subprocess.run) -> str:
    """``<type> <base64>`` of a private key (``ssh-keygen -y`` on the launcher; the
    private key is written to a 0600 temp file only)."""
    problem = ref.problem(os.environ if environ is None else environ, private=True)
    if problem:
        raise RelayError(f"records_relay key {ref.describe()}: {problem}")
    _, pub = su.key_identity(ref, environ=environ, run=run)
    parts = pub.split()
    if len(parts) < 2 or not parts[0].startswith(("ssh-", "ecdsa-", "sk-")):
        raise RelayError(f"records_relay key {ref.describe()}: ssh-keygen gave no public key (value not shown)")
    return f"{parts[0]} {parts[1]}"


def plan(section: su.RelaySection, *, shards: int | None = None, label: str = "default",
         environ: Mapping[str, str] | None = None, run: Callable[..., Any] = subprocess.run) -> Plan:
    """The grants for ``shards`` shards (default: one per listen port)."""
    if not su._NAME.match(label):  # the same plain-name rule as the spec
        raise RelayError(f"--label {label!r} must be a plain name")
    n = len(section.ports) if shards is None else shards
    if n < 1 or n > len(section.ports):
        raise RelayError(f"--shards {n}: records_relay.listen_port {section.port_lo}-{section.port_hi} has "
                         f"{len(section.ports)} port(s), one per shard")
    listen = [f"{section.bind}:{section.port_lo + k}" for k in range(n)]
    if section.is_fabric:
        routes = tuple(
            FabricRouteGrant(
                shard=k,
                node_id=f"{label}-{k}",
                listen=listen[k],
                forward=f"{listen[k]}={label}-{k}/{section.service}:bulk:http",
            )
            for k in range(n)
        )
        return Plan(relay=section, label=label, grants=(), fabric_routes=routes)
    if section.per_shard_key:
        grants = tuple(Grant((k,), public_key(section.key_of(k), environ=environ, run=run), (listen[k],))
                       for k in range(n))
        if len({g.public_key for g in grants}) != len(grants):
            raise RelayError("records_relay: two shards share one key file content; give each shard its own key "
                             "(sshd uses the first authorized_keys line of a key)")
    else:
        grants = (Grant(tuple(range(n)), public_key(section.key, environ=environ, run=run), tuple(listen)),)
    return Plan(relay=section, label=label, grants=grants)


def _fabric_gateway_script(p: Plan) -> str:
    """Unprivileged user-space script configuring ``yeto-fabric gateway`` on the relay host.

    Never modifies ``/etc/ssh/sshd_config.d``, ``authorized_keys``, or ``iptables``.
    """
    from yeto.fabric_client import build_gateway_cmd  # noqa: PLC0415

    r = p.relay
    state_dir = f"{FABRIC_STATE_ROOT}/{p.label}"
    policy_doc = {
        "backend": su.BACKEND_FABRIC,
        "label": p.label,
        "run_id": r.run_id,
        "gateway_listen": r.fabric_target,
        "allow_cidrs": list(r.allow_cidrs),
        "path_secret_required": True,
        "forwards": [
            {"shard": rt.shard, "node_id": rt.node_id, "listen": rt.listen, "forward": rt.forward}
            for rt in p.fabric_routes
        ],
    }
    policy_json = json.dumps(policy_doc, indent=2, sort_keys=True) + "\n"
    gw_port = r.fabric_target.rpartition(":")[2]
    gw_cmd = build_gateway_cmd(
        r.binary,
        listen=f"{r.bind}:{gw_port}",
        tls_ca=f"{state_dir}/tls/ca.pem",
        tls_cert=f"{state_dir}/tls/gateway.crt",
        tls_key=f"{state_dir}/tls/gateway.key",
        run_id=r.run_id,
        admin_listen=f"127.0.0.1:{FABRIC_GATEWAY_ADMIN_PORT}",
        forwards=[rt.forward for rt in p.fabric_routes],
        drain_timeout_s=r.drain_timeout_s,
    )
    cmd_line = shlex.join(gw_cmd) + "\n"
    q = shlex.quote
    return f"""set -eu
say() {{ echo "{RESULT} $*"; }}

state_dir="{state_dir}"
mkdir -p "$state_dir/tls"
chmod 700 "$state_dir" "$state_dir/tls"

# -- policy: CIDR allowlist and path-secret gating (unprivileged user-space)
want_policy={q(policy_json)}
policy_file="$state_dir/policy.json"
if [ "$(cat "$policy_file" 2>/dev/null || true)" != "$(printf %s "$want_policy")" ]; then
  umask 077
  printf %s "$want_policy" > "$policy_file.tmp"
  chmod 600 "$policy_file.tmp"
  mv -f "$policy_file.tmp" "$policy_file"
  policy_state=changed
else
  policy_state=ok
fi
say policy $policy_state

# -- gateway: unprivileged yeto-fabric gateway command manifest
want_cmd={q(cmd_line)}
cmd_file="$state_dir/gateway.argv"
if [ "$(cat "$cmd_file" 2>/dev/null || true)" != "$(printf %s "$want_cmd")" ]; then
  printf %s "$want_cmd" > "$cmd_file.tmp"
  chmod 600 "$cmd_file.tmp"
  mv -f "$cmd_file.tmp" "$cmd_file"
  gw_state=changed
else
  gw_state=ok
fi
say gateway $gw_state
"""


def script(p: Plan, *, persist_firewall: bool = False, sshd_dropin: str = SSHD_DROPIN) -> str:
    """The bash script run on the relay host.

    In default ``ssh`` mode, configures ``sshd_config.d``, restricted
    ``authorized_keys``, and ``iptables`` chain ``YETO-RECORDS-RELAY``.
    In ``fabric`` mode, runs unprivileged ``yeto-fabric gateway`` setup without
    modifying ``sshd_config.d``, ``authorized_keys``, or ``iptables``.
    """
    if p.is_fabric:
        return _fabric_gateway_script(p)
    r = p.relay
    begin, end = f"# {su.RELAY_TAG} {p.label} begin", f"# {su.RELAY_TAG} {p.label} end"
    block = "\n".join([begin, *(g.line(p.label) for g in p.grants), end]) + "\n"
    lo, hi = min(p.ports), max(p.ports)
    dport = f"{lo}:{hi}" if hi != lo else str(lo)
    rules = [f"-A {CHAIN} -s {c} -p tcp -m tcp --dport {dport} -j ACCEPT" for c in r.allow_cidrs]
    rules.append(f"-A {CHAIN} -p tcp -m tcp --dport {dport} -j DROP")
    keys = " ".join(shlex.quote(g.public_key.split()[1]) for g in p.grants)
    q = shlex.quote
    dropin = q(sshd_dropin)
    return f"""set -eu
if [ "$(id -u)" = 0 ]; then S=; else S=sudo; fi
say() {{ echo "{RESULT} $*"; }}

# -- sshd: GatewayPorts clientspecified (a reload keeps every open session)
want={q(SSHD_CONF)}
if [ "$($S cat {dropin} 2>/dev/null || true)" != "$(printf %s "$want")" ]; then
  $S mkdir -p {q(str(Path(sshd_dropin).parent))}
  printf %s "$want" | $S tee {dropin}.tmp >/dev/null
  $S mv -f {dropin}.tmp {dropin}
  $S sshd -t || {{ $S rm -f {dropin}; say sshd failed "sshd -t rejects the config (drop-in removed)"; exit 3; }}
  $S systemctl reload ssh 2>/dev/null || $S systemctl reload sshd
  sshd_state=changed
else
  sshd_state=ok
fi
if ! $S sshd -T 2>/dev/null | grep -qi '^gatewayports clientspecified'; then
  say sshd failed "sshd -T has no gatewayports clientspecified (no Include of /etc/ssh/sshd_config.d? set it in sshd_config)"
  exit 3
fi
say sshd $sshd_state

# -- keys: a managed block of restricted lines in {r.user}'s authorized_keys
home=$(getent passwd {q(r.user)} | cut -d: -f6)
[ -n "$home" ] || {{ say keys failed "no user {r.user} on the relay"; exit 3; }}
ak="$home/.ssh/authorized_keys"
$S mkdir -p "$home/.ssh"
$S touch "$ak"
tmp=$(mktemp)
$S cat "$ak" | awk -v b={q(begin)} -v e={q(end)} '$0==b{{skip=1;next}} $0==e{{skip=0;next}} !skip' > "$tmp"
for k in {keys}; do
  if grep -v '{su.RELAY_TAG}:' "$tmp" | grep -qF "$k"; then
    say warn "a node key also has an authorized_keys line outside the managed block; sshd uses the first line of a key, so remove the other line"
  fi
done
printf %s {q(block)} >> "$tmp"
if $S cmp -s "$tmp" "$ak"; then keys_state=ok; else
  $S cp "$tmp" "$ak.yeto-tmp" && $S chmod 600 "$ak.yeto-tmp" && $S chown {q(r.user)}: "$ak.yeto-tmp" && $S mv -f "$ak.yeto-tmp" "$ak"
  keys_state=changed
fi
rm -f "$tmp"
say keys $keys_state

# -- firewall: the listen ports {dport} from the sandbox egress addresses only
if [ {len(r.allow_cidrs)} = 0 ]; then
  say firewall skipped "no allow_cidrs: the ports {dport} answer any source"
else
  want_rules={q(chr(10).join([f"-N {CHAIN}", *rules]))}
  $S iptables -N {CHAIN} 2>/dev/null || true
  if [ "$($S iptables -S {CHAIN})" = "$want_rules" ]; then fw=ok; else
    $S iptables -F {CHAIN}
{chr(10).join(f"    $S iptables {rule}" for rule in rules)}
    fw=changed
  fi
  if ! $S iptables -C INPUT -p tcp -m tcp --dport {dport} -j {CHAIN} 2>/dev/null; then
    $S iptables -I INPUT 1 -p tcp -m tcp --dport {dport} -j {CHAIN}
    fw=changed
  fi
  {"command -v netfilter-persistent >/dev/null && $S netfilter-persistent save >/dev/null 2>&1 || true" if persist_firewall else ":"}
  say firewall $fw
fi
"""


def describe(p: Plan, *, ssh_target: str) -> list[str]:
    r = p.relay
    if p.is_fabric:
        lines = [
            f"records relay {ssh_target} (label {p.label}, backend=fabric): unprivileged yeto-fabric gateway "
            f"{r.fabric_target}, public base {r.public_scheme}://{r.public_host}:<{min(p.ports)}..{max(p.ports)}>"
        ]
        lines.append("  host changes: none to sshd_config.d, authorized_keys, or iptables (unprivileged user-space gateway)")
        for rt in p.fabric_routes:
            lines.append(f"  route: shard {rt.shard} ({rt.node_id}) -> {rt.forward}")
        lines.append(
            f"  policy: path-secret gated, allow_cidrs {list(r.allow_cidrs)}"
            if r.allow_cidrs
            else "  policy: path-secret gated, allow_cidrs unrestricted"
        )
        return lines
    lines = [(f"records relay {ssh_target} (label {p.label}): forwards bind {r.bind}, public base "
              f"http://{r.public_host}:<{min(p.ports)}..{max(p.ports)}>")]
    lines.append(f"  sshd: {SSHD_DROPIN} (GatewayPorts clientspecified, ClientAliveInterval 15), reload if changed")
    for g in p.grants:
        lines.append(f"  keys: shard(s) {','.join(map(str, g.shards))} -> permitlisten {', '.join(g.listens)} "
                     f"({g.public_key.split()[0]} ...{g.public_key.split()[1][-12:]})")
    lines.append(f"  firewall: chain {CHAIN}, accept {list(r.allow_cidrs)} on ports {min(p.ports)}-{max(p.ports)}"
                 if r.allow_cidrs else "  firewall: skipped (no allow_cidrs)")
    if r.forced_legacy_note:
        lines.append(f"  note: {r.forced_legacy_note}")
    return lines


def apply(p: Plan, *, ssh_target: str, identity_file: str | None = None, persist_firewall: bool = False,
          run: Callable[..., Any] = subprocess.run) -> dict[str, str]:
    """Run :func:`script` on the relay; returns ``{part: ok|changed|skipped}``."""
    argv = ["ssh", "-T", "-o", "BatchMode=yes", "-p", str(p.relay.port)]
    if identity_file:
        argv += ["-i", identity_file, "-o", "IdentitiesOnly=yes"]
    out = run([*argv, ssh_target, "bash -s"], input=script(p, persist_firewall=persist_firewall),
              capture_output=True, text=True, timeout=300, check=False)
    report: dict[str, str] = {}
    warnings: list[str] = []
    for ln in (out.stdout or "").splitlines():
        if not ln.startswith(RESULT + " "):
            continue
        part, _, rest = ln[len(RESULT) + 1:].partition(" ")
        if part == "warn":
            warnings.append(rest)
            continue
        report[part] = rest.split()[0] if rest else ""
        if report[part] == "failed":
            raise RelayError(f"records relay [{part}]: {rest.partition(' ')[2]}")
    required = {"policy", "gateway"} if p.is_fabric else {"sshd", "keys", "firewall"}
    if out.returncode != 0 or not required <= set(report):
        raise RelayError(f"records relay on {ssh_target}: exit {out.returncode}: "
                         f"{(out.stderr or out.stdout or '').strip()[-300:]}")
    for w in warnings:
        report.setdefault("warnings", "")
        report["warnings"] = (report["warnings"] + "; " if report["warnings"] else "") + w
    return report


def main_cmd(spec_path: str, *, shards: int | None, label: str, ssh_target: str | None,
             identity_file: str | None, dry_run: bool, persist_firewall: bool,
             run: Callable[..., Any] = subprocess.run, out: Callable[[str], None] = print,
             environ: Mapping[str, str] | None = None) -> int:
    path = Path(spec_path).resolve()
    spec = json.loads(path.read_text().replace("__RUN_PREFIX__", "run"))
    try:
        section = load_section(spec, base_dir=path.parent, environ=environ)
        p = plan(section, shards=shards, label=label, environ=environ, run=run)
    except RelayError as error:
        out(f"records-relay: {error}")
        return 2
    target = ssh_target or f"{section.user}@{section.host}"
    for line in describe(p, ssh_target=target):
        out(line)
    if not section.allow_cidrs:
        out("note: no records_relay.allow_cidrs: the listen ports answer any source (the records secret in the "
            "URL path still gates each request); list the sandbox workers' egress addresses")
    if dry_run:
        out("records-relay --dry-run: ok (no SSH)")
        return 0
    try:
        report = apply(p, ssh_target=target, identity_file=identity_file, persist_firewall=persist_firewall,
                       run=run)
    except RelayError as error:
        out(f"records-relay: {error}")
        return 1
    out(json.dumps(report, sort_keys=True))
    return 0


__all__: Sequence[str] = (
    "FabricRecordsIngressProxy",
    "FabricRouteGrant",
    "Grant",
    "Plan",
    "RecordsCallbackPolicy",
    "RelayError",
    "apply",
    "describe",
    "load_section",
    "main_cmd",
    "plan",
    "public_key",
    "script",
)
