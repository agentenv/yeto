//! Transport abstraction (`SyncStream`), TLS 1.3 mTLS server runtime with
//! `SIGHUP` certificate hot-reload, and per-protocol certificate authorization.

use std::io;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context as TaskContext, Poll};
use std::time::Duration;

use anyhow::{bail, ensure, Context, Result};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::TcpStream;
use tokio_util::compat::{Compat, FuturesAsyncReadCompatExt};
use tracing::{info, warn};

pub use yeto_net_common::identity::{
    subscriber_cert_matches_wire_id, PeerIdentity, PeerRole,
};
pub use yeto_net_common::socket::{configure_tcp_socket, TcpSocketConfig, DEFAULT_TCP_NOTSENT_LOWAT};
use yeto_net_common::tls::{
    verify_peer_certificate_identity, ReloadableTlsAcceptor, TlsMaterialPaths,
};

/// Static-dispatch transport stream replacing hardcoded `TcpStream` halves.
///
/// Boxing the TLS variants keeps the enum footprint small while avoiding
/// dynamic trait-object dispatch on hot tensor read/write loops.
pub enum SyncStream {
    Plain(TcpStream),
    TlsServer(Box<tokio_rustls::server::TlsStream<TcpStream>>),
    #[allow(dead_code)]
    TlsClient(Box<tokio_rustls::client::TlsStream<TcpStream>>),
    /// Authenticated logical stream accepted over an outbound `yeto-fabric`
    /// TLS 1.3 mTLS + Yamux reverse tunnel.
    Mux(Box<Compat<yamux::Stream>>),
}

impl SyncStream {
    pub fn from_plain(stream: TcpStream) -> Self {
        Self::Plain(stream)
    }

    pub fn from_tls_server(stream: tokio_rustls::server::TlsStream<TcpStream>) -> Self {
        Self::TlsServer(Box::new(stream))
    }

    #[allow(dead_code)]
    pub fn from_tls_client(stream: tokio_rustls::client::TlsStream<TcpStream>) -> Self {
        Self::TlsClient(Box::new(stream))
    }

    #[allow(dead_code)]
    pub fn from_mux(stream: yamux::Stream) -> Self {
        Self::from_mux_compat(stream.compat())
    }

    pub fn from_mux_compat(stream: Compat<yamux::Stream>) -> Self {
        Self::Mux(Box::new(stream))
    }

    pub fn ensure_nodelay(&self) {
        let tcp = match self {
            Self::Plain(s) => s,
            Self::TlsServer(s) => s.get_ref().0,
            Self::TlsClient(s) => s.get_ref().0,
            // Underlying outbound TCP socket already has TCP_NODELAY and
            // TCP_NOTSENT_LOWAT configured prior to the TLS handshake.
            Self::Mux(_) => return,
        };
        let _ = tcp.set_nodelay(true);
    }
}

impl AsyncRead for SyncStream {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Plain(s) => Pin::new(s).poll_read(cx, buf),
            Self::TlsServer(s) => Pin::new(s.as_mut()).poll_read(cx, buf),
            Self::TlsClient(s) => Pin::new(s.as_mut()).poll_read(cx, buf),
            Self::Mux(s) => Pin::new(s.as_mut()).poll_read(cx, buf),
        }
    }
}

impl AsyncWrite for SyncStream {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        match self.get_mut() {
            Self::Plain(s) => Pin::new(s).poll_write(cx, buf),
            Self::TlsServer(s) => Pin::new(s.as_mut()).poll_write(cx, buf),
            Self::TlsClient(s) => Pin::new(s.as_mut()).poll_write(cx, buf),
            Self::Mux(s) => Pin::new(s.as_mut()).poll_write(cx, buf),
        }
    }

    fn poll_write_vectored(
        self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        match self.get_mut() {
            Self::Plain(s) => Pin::new(s).poll_write_vectored(cx, bufs),
            Self::TlsServer(s) => Pin::new(s.as_mut()).poll_write_vectored(cx, bufs),
            Self::TlsClient(s) => Pin::new(s.as_mut()).poll_write_vectored(cx, bufs),
            Self::Mux(s) => Pin::new(s.as_mut()).poll_write_vectored(cx, bufs),
        }
    }

    fn is_write_vectored(&self) -> bool {
        match self {
            Self::Plain(s) => s.is_write_vectored(),
            Self::TlsServer(s) => s.is_write_vectored(),
            Self::TlsClient(s) => s.is_write_vectored(),
            Self::Mux(s) => s.is_write_vectored(),
        }
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Plain(s) => Pin::new(s).poll_flush(cx),
            Self::TlsServer(s) => Pin::new(s.as_mut()).poll_flush(cx),
            Self::TlsClient(s) => Pin::new(s.as_mut()).poll_flush(cx),
            Self::Mux(s) => Pin::new(s.as_mut()).poll_flush(cx),
        }
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Plain(s) => Pin::new(s).poll_shutdown(cx),
            Self::TlsServer(s) => Pin::new(s.as_mut()).poll_shutdown(cx),
            Self::TlsClient(s) => Pin::new(s.as_mut()).poll_shutdown(cx),
            Self::Mux(s) => Pin::new(s.as_mut()).poll_shutdown(cx),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum TlsMode {
    #[default]
    Plain,
    Mtls,
}

impl std::str::FromStr for TlsMode {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "plain" => Ok(Self::Plain),
            "mtls" => Ok(Self::Mtls),
            other => bail!("--tls-mode must be 'plain' or 'mtls', got {other:?}"),
        }
    }
}

/// Server-side TLS configuration attached to `server::Config` (transport-only;
/// deliberately excluded from the semantic profile hash).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ServerTlsConfig {
    pub mode: TlsMode,
    pub ca_path: Option<PathBuf>,
    pub cert_path: Option<PathBuf>,
    pub key_path: Option<PathBuf>,
    pub expected_run_id: Option<String>,
    /// Allow running in mTLS mode without an island HMAC key.
    pub auth_only: bool,
}

impl ServerTlsConfig {
    pub fn validate(&self) -> Result<Option<TlsMaterialPaths>> {
        match self.mode {
            TlsMode::Plain => {
                if self.ca_path.is_some()
                    || self.cert_path.is_some()
                    || self.key_path.is_some()
                    || self.expected_run_id.is_some()
                    || self.auth_only
                {
                    bail!(
                        "--tls-ca / --tls-cert / --tls-key / --tls-run-id / --tls-auth-only \
                         require --tls-mode mtls"
                    );
                }
                Ok(None)
            }
            TlsMode::Mtls => {
                let ca_path = self
                    .ca_path
                    .clone()
                    .ok_or_else(|| anyhow::anyhow!("--tls-mode mtls requires --tls-ca"))?;
                let cert_path = self
                    .cert_path
                    .clone()
                    .ok_or_else(|| anyhow::anyhow!("--tls-mode mtls requires --tls-cert"))?;
                let key_path = self
                    .key_path
                    .clone()
                    .ok_or_else(|| anyhow::anyhow!("--tls-mode mtls requires --tls-key"))?;
                Ok(Some(TlsMaterialPaths {
                    ca_path,
                    cert_path,
                    key_path,
                    expected_run_id: self.expected_run_id.clone(),
                }))
            }
        }
    }
}

/// Live mTLS acceptor wrapper supporting atomic `SIGHUP` certificate hot-reload.
pub struct ServerTlsRuntime {
    acceptor: Arc<ReloadableTlsAcceptor>,
}

impl ServerTlsRuntime {
    pub fn from_paths(paths: TlsMaterialPaths) -> Result<Self> {
        Ok(Self {
            acceptor: Arc::new(ReloadableTlsAcceptor::new(paths)?),
        })
    }

    #[cfg(test)]
    pub fn generation(&self) -> u64 {
        self.acceptor.generation()
    }

    #[cfg(test)]
    pub fn reload(&self) -> Result<u64> {
        self.acceptor.reload()
    }

    /// Perform TLS 1.3 mutual authentication and extract the client URI SAN
    /// identity before any application frame buffer is allocated.
    pub async fn accept(
        &self,
        stream: TcpStream,
        peer: Option<SocketAddr>,
        handshake_timeout: Duration,
    ) -> Result<(SyncStream, PeerIdentity)> {
        let (acceptor, expected_run_id) = self.acceptor.current();
        let tls = tokio::time::timeout(handshake_timeout, acceptor.accept(stream))
            .await
            .map_err(|_| anyhow::anyhow!("mTLS handshake timed out after {handshake_timeout:?}"))?
            .context("mTLS handshake failed")?;
        let identity = verify_peer_certificate_identity(
            tls.get_ref().1.peer_certificates(),
            expected_run_id.as_deref(),
            peer,
        )?;
        Ok((SyncStream::from_tls_server(tls), identity))
    }

    /// Reload CA/cert/key atomically on `SIGHUP` without interrupting active streams.
    #[cfg(unix)]
    pub fn install_sighup_handler(&self) -> Result<()> {
        use tokio::signal::unix::{signal, SignalKind};

        let mut sighup = signal(SignalKind::hangup())?;
        let acceptor = self.acceptor.clone();
        tokio::spawn(async move {
            while sighup.recv().await.is_some() {
                match acceptor.reload() {
                    Ok(generation) => {
                        info!(generation, "reloaded syncer mTLS certificates on SIGHUP");
                    }
                    Err(error) => {
                        warn!(
                            "SIGHUP mTLS certificate reload failed; keeping active certificates: {error:#}"
                        );
                    }
                }
            }
        });
        Ok(())
    }

    #[cfg(not(unix))]
    pub fn install_sighup_handler(&self) -> Result<()> {
        Ok(())
    }
}

fn require_role<'a>(identity: &'a PeerIdentity, protocol: &str) -> Result<&'a PeerRole> {
    identity.role.as_ref().ok_or_else(|| {
        anyhow::anyhow!("mTLS authorization failed for {protocol}: missing verified client role")
    })
}

/// Verify client certificate role and member id for `MSG_HELLO`.
pub fn authorize_hello(identity: &PeerIdentity, learner_id: u32) -> Result<()> {
    if !identity.mtls_verified {
        return Ok(());
    }
    match require_role(identity, "HELLO")? {
        PeerRole::Learner(cert_id) if *cert_id == learner_id => Ok(()),
        PeerRole::Learner(cert_id) => bail!(
            "mTLS authorization failed for HELLO: certificate learner id {cert_id} does not match claimed learner_id {learner_id}"
        ),
        other => bail!(
            "mTLS authorization failed for HELLO: role {:?} is not allowed to register a learner",
            other.role_name()
        ),
    }
}

/// Verify client certificate role and member id for `MSG_DATA_HELLO`.
///
/// Binds every parallel data stream to the authenticated client certificate so
/// a valid `connection_generation` cannot be hijacked by another island.
pub fn authorize_data_hello(identity: &PeerIdentity, wire_learner_id: u32) -> Result<()> {
    if !identity.mtls_verified {
        return Ok(());
    }
    let role = require_role(identity, "DATA_HELLO")?;
    if crate::subscriber::is_subscriber_id(wire_learner_id) {
        match role {
            PeerRole::Subscriber(cert_id)
                if subscriber_cert_matches_wire_id(*cert_id, wire_learner_id) =>
            {
                Ok(())
            }
            PeerRole::Subscriber(cert_id) => bail!(
                "mTLS authorization failed for DATA_HELLO: certificate subscriber id {cert_id} does not match claimed subscriber wire id {wire_learner_id}"
            ),
            other => bail!(
                "mTLS authorization failed for DATA_HELLO: role {:?} cannot attach a subscriber data stream",
                other.role_name()
            ),
        }
    } else {
        match role {
            PeerRole::Learner(cert_id) if *cert_id == wire_learner_id => Ok(()),
            PeerRole::Learner(cert_id) => bail!(
                "mTLS authorization failed for DATA_HELLO: certificate learner id {cert_id} does not match claimed learner_id {wire_learner_id}"
            ),
            other => bail!(
                "mTLS authorization failed for DATA_HELLO: role {:?} cannot attach a learner data stream",
                other.role_name()
            ),
        }
    }
}

/// Verify client certificate role and member id for `MSG_SUBSCRIBE`.
pub fn authorize_subscribe(identity: &PeerIdentity, wire_learner_id: u32) -> Result<()> {
    if !identity.mtls_verified {
        return Ok(());
    }
    match require_role(identity, "SUBSCRIBE")? {
        PeerRole::Subscriber(cert_id)
            if subscriber_cert_matches_wire_id(*cert_id, wire_learner_id) =>
        {
            Ok(())
        }
        PeerRole::Subscriber(cert_id) => bail!(
            "mTLS authorization failed for SUBSCRIBE: certificate subscriber id {cert_id} does not match claimed wire id {wire_learner_id}"
        ),
        other => bail!(
            "mTLS authorization failed for SUBSCRIBE: role {:?} is not allowed to subscribe",
            other.role_name()
        ),
    }
}

/// Verify client certificate role and holder id for `MSG_TASK_HELLO`.
pub fn authorize_task_hello(identity: &PeerIdentity, holder_learner_id: u32) -> Result<()> {
    if !identity.mtls_verified {
        return Ok(());
    }
    let role = require_role(identity, "TASK_HELLO")?;
    if crate::subscriber::is_subscriber_id(holder_learner_id) {
        match role {
            PeerRole::Subscriber(cert_id)
                if subscriber_cert_matches_wire_id(*cert_id, holder_learner_id) =>
            {
                Ok(())
            }
            PeerRole::Subscriber(cert_id) => bail!(
                "mTLS authorization failed for TASK_HELLO: certificate subscriber id {cert_id} does not match claimed holder {holder_learner_id}"
            ),
            other => bail!(
                "mTLS authorization failed for TASK_HELLO: role {:?} cannot claim sampler tasks",
                other.role_name()
            ),
        }
    } else {
        match role {
            PeerRole::Learner(cert_id) if *cert_id == holder_learner_id => Ok(()),
            PeerRole::Learner(cert_id) => bail!(
                "mTLS authorization failed for TASK_HELLO: certificate learner id {cert_id} does not match claimed holder {holder_learner_id}"
            ),
            other => bail!(
                "mTLS authorization failed for TASK_HELLO: role {:?} cannot claim learner tasks",
                other.role_name()
            ),
        }
    }
}

/// Verify client certificate role and client id for `MSG_RELAY_HELLO`.
pub fn authorize_relay_hello(
    identity: &PeerIdentity,
    relay_role: u8,
    client_id: u32,
) -> Result<()> {
    if !identity.mtls_verified {
        return Ok(());
    }
    let role = require_role(identity, "RELAY_HELLO")?;
    match relay_role {
        crate::sample_relay::ROLE_PRODUCER => match role {
            PeerRole::Subscriber(cert_id)
                if subscriber_cert_matches_wire_id(*cert_id, client_id) =>
            {
                Ok(())
            }
            PeerRole::Learner(cert_id) if *cert_id == client_id => Ok(()),
            other => bail!(
                "mTLS authorization failed for RELAY_HELLO producer: role {:?} ({}) does not match client {client_id}",
                other.role_name(),
                other.member_id_string()
            ),
        },
        crate::sample_relay::ROLE_CONSUMER => match role {
            PeerRole::Learner(cert_id) if *cert_id == client_id => Ok(()),
            PeerRole::Controller(_) => Ok(()),
            other => bail!(
                "mTLS authorization failed for RELAY_HELLO consumer: role {:?} ({}) does not match client {client_id}",
                other.role_name(),
                other.member_id_string()
            ),
        },
        crate::sample_relay::ROLE_BOARD => match role {
            PeerRole::Learner(_) | PeerRole::Subscriber(_) | PeerRole::Controller(_) => Ok(()),
            other => bail!(
                "mTLS authorization failed for RELAY_HELLO board: role {:?} is not allowed",
                other.role_name()
            ),
        },
        unknown => bail!("unknown relay role {unknown}"),
    }
}

/// Verify client certificate for `MSG_BW_PROBE` (any authenticated run peer).
pub fn authorize_bw_probe(identity: &PeerIdentity) -> Result<()> {
    if !identity.mtls_verified {
        return Ok(());
    }
    ensure!(
        identity.role.is_some(),
        "mTLS authorization failed for BW_PROBE: missing verified client role"
    );
    Ok(())
}

/// Verify client certificate for `MSG_MEMBER_RETIRE` (controller role only).
pub fn authorize_member_retire(identity: &PeerIdentity) -> Result<()> {
    if !identity.mtls_verified {
        return Ok(());
    }
    match require_role(identity, "MEMBER_RETIRE")? {
        PeerRole::Controller(_) => Ok(()),
        other => bail!(
            "mTLS authorization failed for MEMBER_RETIRE: role {:?} is not allowed (controller required)",
            other.role_name()
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ident(role: PeerRole) -> PeerIdentity {
        PeerIdentity::mtls(None, "run-1".into(), role)
    }

    #[test]
    fn authorization_matrix_enforces_roles_and_member_ids() {
        let plain = PeerIdentity::plain(None);
        assert!(authorize_hello(&plain, 2).is_ok());
        assert!(authorize_data_hello(&plain, 2).is_ok());
        assert!(authorize_member_retire(&plain).is_ok());

        let learner1 = ident(PeerRole::Learner(1));
        let learner2 = ident(PeerRole::Learner(2));
        let sub7 = ident(PeerRole::Subscriber(7));
        let ctrl = ident(PeerRole::Controller("head".into()));
        let sub7_wire = crate::subscriber::SUBSCRIBER_ID_BIT | 7;
        let sub8_wire = crate::subscriber::SUBSCRIBER_ID_BIT | 8;

        // HELLO
        assert!(authorize_hello(&learner2, 2).is_ok());
        assert!(authorize_hello(&learner1, 2).is_err());
        assert!(authorize_hello(&sub7, 2).is_err());
        assert!(authorize_hello(&ctrl, 0).is_err());

        // DATA_HELLO (learner & subscriber isolation)
        assert!(authorize_data_hello(&learner2, 2).is_ok());
        assert!(authorize_data_hello(&learner1, 2).is_err());
        assert!(authorize_data_hello(&sub7, 2).is_err());
        assert!(authorize_data_hello(&sub7, sub7_wire).is_ok());
        assert!(authorize_data_hello(&sub7, sub8_wire).is_err());
        assert!(authorize_data_hello(&learner1, sub7_wire).is_err());

        // SUBSCRIBE
        assert!(authorize_subscribe(&sub7, sub7_wire).is_ok());
        assert!(authorize_subscribe(&sub7, sub8_wire).is_err());
        assert!(authorize_subscribe(&learner1, sub7_wire).is_err());

        // TASK_HELLO
        assert!(authorize_task_hello(&learner2, 2).is_ok());
        assert!(authorize_task_hello(&learner1, 2).is_err());
        assert!(authorize_task_hello(&sub7, sub7_wire).is_ok());
        assert!(authorize_task_hello(&sub7, sub8_wire).is_err());
        assert!(authorize_task_hello(&ctrl, 0).is_err());

        // RELAY_HELLO
        assert!(authorize_relay_hello(&sub7, crate::sample_relay::ROLE_PRODUCER, sub7_wire).is_ok());
        assert!(authorize_relay_hello(&sub7, crate::sample_relay::ROLE_PRODUCER, sub8_wire).is_err());
        assert!(authorize_relay_hello(&learner2, crate::sample_relay::ROLE_CONSUMER, 2).is_ok());
        assert!(authorize_relay_hello(&sub7, crate::sample_relay::ROLE_CONSUMER, 2).is_err());
        assert!(authorize_relay_hello(&sub7, crate::sample_relay::ROLE_BOARD, 0).is_ok());

        // MEMBER_RETIRE (controller only)
        assert!(authorize_member_retire(&ctrl).is_ok());
        assert!(authorize_member_retire(&sub7).is_err());
        assert!(authorize_member_retire(&learner1).is_err());

        // BW_PROBE
        assert!(authorize_bw_probe(&learner1).is_ok());
        assert!(authorize_bw_probe(&sub7).is_ok());
        assert!(authorize_bw_probe(&ctrl).is_ok());
    }

    #[test]
    fn tls_config_validation_rejects_incomplete_or_mismatched_flags() {
        assert!(ServerTlsConfig::default().validate().unwrap().is_none());
        assert!(ServerTlsConfig {
            mode: TlsMode::Plain,
            ca_path: Some(PathBuf::from("/tmp/ca.crt")),
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(ServerTlsConfig {
            mode: TlsMode::Plain,
            auth_only: true,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(ServerTlsConfig {
            mode: TlsMode::Mtls,
            ca_path: Some(PathBuf::from("/tmp/ca.crt")),
            ..Default::default()
        }
        .validate()
        .is_err());
        let ok = ServerTlsConfig {
            mode: TlsMode::Mtls,
            ca_path: Some(PathBuf::from("/tmp/ca.crt")),
            cert_path: Some(PathBuf::from("/tmp/srv.crt")),
            key_path: Some(PathBuf::from("/tmp/srv.key")),
            expected_run_id: Some("run-1".into()),
            auth_only: true,
        }
        .validate()
        .unwrap()
        .unwrap();
        assert_eq!(ok.expected_run_id.as_deref(), Some("run-1"));
    }

    #[tokio::test]
    async fn runtime_reload_updates_new_connections_without_dropping_existing_stream() {
        use rustls::pki_types::ServerName;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;
        use tokio_rustls::TlsConnector;

        let root = std::env::temp_dir().join(format!(
            "yeto-syncer-tls-rt-reload-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let mut ca_params = rcgen::CertificateParams::default();
        ca_params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Constrained(0));
        ca_params.key_usages = vec![
            rcgen::KeyUsagePurpose::KeyCertSign,
            rcgen::KeyUsagePurpose::CrlSign,
        ];
        let ca_key = rcgen::KeyPair::generate_for(&rcgen::PKCS_ED25519).unwrap();
        let ca_cert = ca_params.self_signed(&ca_key).unwrap();
        let ca_pem = ca_cert.pem().into_bytes();

        let issue = |uri: &str, dns: &[&str]| {
            let mut params = rcgen::CertificateParams::default();
            params.is_ca = rcgen::IsCa::NoCa;
            params.extended_key_usages = vec![
                rcgen::ExtendedKeyUsagePurpose::ServerAuth,
                rcgen::ExtendedKeyUsagePurpose::ClientAuth,
            ];
            params.subject_alt_names = vec![rcgen::SanType::URI(uri.try_into().unwrap())];
            for name in dns {
                params
                    .subject_alt_names
                    .push(rcgen::SanType::DnsName((*name).try_into().unwrap()));
            }
            let key = rcgen::KeyPair::generate_for(&rcgen::PKCS_ED25519).unwrap();
            let cert = params.signed_by(&key, &ca_cert, &ca_key).unwrap();
            (cert.pem().into_bytes(), cert.der().to_vec(), key.serialize_pem().into_bytes())
        };

        let (srv_cert1, srv_der1, srv_key1) =
            issue("urn:yeto:run:r-rot:role:syncer:id:actor", &["localhost"]);
        let (srv_cert2, srv_der2, srv_key2) =
            issue("urn:yeto:run:r-rot:role:syncer:id:actor", &["localhost"]);
        let (cli_cert, _cli_der, cli_key) =
            issue("urn:yeto:run:r-rot:role:learner:id:0", &[]);

        let ca_path = root.join("ca.crt");
        let cert_path = root.join("syncer.crt");
        let key_path = root.join("syncer.key");
        std::fs::write(&ca_path, &ca_pem).unwrap();
        std::fs::write(&cert_path, &srv_cert1).unwrap();
        std::fs::write(&key_path, &srv_key1).unwrap();

        let runtime = Arc::new(
            ServerTlsRuntime::from_paths(TlsMaterialPaths {
                ca_path,
                cert_path: cert_path.clone(),
                key_path: key_path.clone(),
                expected_run_id: Some("r-rot".into()),
            })
            .unwrap(),
        );
        assert_eq!(runtime.generation(), 1);

        let connector = TlsConnector::from(
            yeto_net_common::tls::build_mtls_client_config(&ca_pem, &cli_cert, &cli_key).unwrap(),
        );
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let addr = listener.local_addr().unwrap();

        // First connection uses cert1 and stays open across reload.
        let rt1 = runtime.clone();
        let srv1 = tokio::spawn(async move {
            let (raw, peer) = listener.accept().await.unwrap();
            let (mut stream, ident) = rt1.accept(raw, Some(peer), Duration::from_secs(5)).await.unwrap();
            assert_eq!(ident.role, Some(PeerRole::Learner(0)));
            let mut buf = [0u8; 5];
            stream.read_exact(&mut buf).await.unwrap();
            stream.write_all(&buf).await.unwrap();
            (listener, stream)
        });
        let raw1 = TcpStream::connect(addr).await.unwrap();
        let mut cli1 = connector
            .connect(ServerName::try_from("localhost").unwrap(), raw1)
            .await
            .unwrap();
        assert_eq!(cli1.get_ref().1.peer_certificates().unwrap()[0].as_ref(), srv_der1.as_slice());

        // Rotate server cert on disk and reload runtime while cli1 is still open.
        std::fs::write(&cert_path, &srv_cert2).unwrap();
        std::fs::write(&key_path, &srv_key2).unwrap();
        assert_eq!(runtime.reload().unwrap(), 2);
        assert_eq!(runtime.generation(), 2);

        // Existing stream continues uninterrupted after reload.
        cli1.write_all(b"alive").await.unwrap();
        let mut echo = [0u8; 5];
        cli1.read_exact(&mut echo).await.unwrap();
        assert_eq!(&echo, b"alive");
        let (listener, _srv_stream1) = srv1.await.unwrap();

        // New connection immediately presents cert2.
        let rt2 = runtime.clone();
        let srv2 = tokio::spawn(async move {
            let (raw, peer) = listener.accept().await.unwrap();
            let (_stream, ident) = rt2.accept(raw, Some(peer), Duration::from_secs(5)).await.unwrap();
            assert_eq!(ident.role, Some(PeerRole::Learner(0)));
        });
        let raw2 = TcpStream::connect(addr).await.unwrap();
        let cli2 = connector
            .connect(ServerName::try_from("localhost").unwrap(), raw2)
            .await
            .unwrap();
        assert_eq!(cli2.get_ref().1.peer_certificates().unwrap()[0].as_ref(), srv_der2.as_slice());
        srv2.await.unwrap();

        std::fs::remove_dir_all(&root).unwrap();
    }
}
