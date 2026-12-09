//! Shared TLS 1.3 mTLS configuration loading, peer verification, and atomic
//! hot-reload helpers backed by `rustls` (`ring` crypto provider).

use std::io::BufReader;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use anyhow::{bail, ensure, Context, Result};
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use rustls::server::WebPkiClientVerifier;
use rustls::{ClientConfig, RootCertStore, ServerConfig};
use tokio_rustls::TlsAcceptor;

use crate::identity::{extract_identity_from_der, PeerIdentity};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TlsMaterialPaths {
    pub ca_path: PathBuf,
    pub cert_path: PathBuf,
    pub key_path: PathBuf,
    /// Optional run identifier enforced against both server and client URI SANs.
    pub expected_run_id: Option<String>,
}

pub fn load_certs_from_pem(pem: &[u8]) -> Result<Vec<CertificateDer<'static>>> {
    let mut reader = BufReader::new(pem);
    let certs: Vec<CertificateDer<'static>> = rustls_pemfile::certs(&mut reader)
        .collect::<std::io::Result<Vec<_>>>()
        .context("parse PEM certificates")?;
    ensure!(!certs.is_empty(), "PEM file contained no X.509 certificates");
    Ok(certs)
}

pub fn load_certs_from_file(path: &Path) -> Result<Vec<CertificateDer<'static>>> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("read certificate file {}", path.display()))?;
    load_certs_from_pem(&bytes)
        .with_context(|| format!("parse certificates from {}", path.display()))
}

pub fn load_private_key_from_pem(pem: &[u8]) -> Result<PrivateKeyDer<'static>> {
    let mut reader = BufReader::new(pem);
    rustls_pemfile::private_key(&mut reader)
        .context("parse PEM private key")?
        .ok_or_else(|| anyhow::anyhow!("PEM file contained no private key"))
}

pub fn load_private_key_from_file(path: &Path) -> Result<PrivateKeyDer<'static>> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("read private key file {}", path.display()))?;
    load_private_key_from_pem(&bytes)
        .with_context(|| format!("parse private key from {}", path.display()))
}

pub fn load_root_store_from_pem(pem: &[u8]) -> Result<RootCertStore> {
    let certs = load_certs_from_pem(pem)?;
    let mut store = RootCertStore::empty();
    let (added, ignored) = store.add_parsable_certificates(certs);
    ensure!(
        added > 0,
        "CA bundle contained no valid root certificates (ignored={ignored})"
    );
    Ok(store)
}

pub fn load_root_store_from_file(path: &Path) -> Result<RootCertStore> {
    let bytes =
        std::fs::read(path).with_context(|| format!("read CA file {}", path.display()))?;
    load_root_store_from_pem(&bytes).with_context(|| format!("parse CA from {}", path.display()))
}

/// Return the `ring` crypto provider (chosen for zero-CMake musl static cross-compilation).
#[allow(deprecated)]
fn ring_provider() -> Arc<rustls::crypto::CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

/// Build a TLS 1.3-only `rustls::ServerConfig` that requires client certificates
/// signed by `ca_pem`.
pub fn build_mtls_server_config(
    ca_pem: &[u8],
    cert_pem: &[u8],
    key_pem: &[u8],
) -> Result<Arc<ServerConfig>> {
    let provider = ring_provider();
    let roots = Arc::new(load_root_store_from_pem(ca_pem)?);
    let verifier = WebPkiClientVerifier::builder_with_provider(roots, provider.clone())
        .build()
        .context("build mTLS client certificate verifier")?;
    let certs = load_certs_from_pem(cert_pem)?;
    let key = load_private_key_from_pem(key_pem)?;
    let cfg = ServerConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .context("configure TLS 1.3 server protocol versions")?
        .with_client_cert_verifier(verifier)
        .with_single_cert(certs, key)
        .context("configure server certificate and private key")?;
    Ok(Arc::new(cfg))
}

/// Build a TLS 1.3-only `rustls::ClientConfig` presenting a client certificate
/// and validating the server against `ca_pem`.
pub fn build_mtls_client_config(
    ca_pem: &[u8],
    cert_pem: &[u8],
    key_pem: &[u8],
) -> Result<Arc<ClientConfig>> {
    let provider = ring_provider();
    let roots = load_root_store_from_pem(ca_pem)?;
    let certs = load_certs_from_pem(cert_pem)?;
    let key = load_private_key_from_pem(key_pem)?;
    let cfg = ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .context("configure TLS 1.3 client protocol versions")?
        .with_root_certificates(roots)
        .with_client_auth_cert(certs, key)
        .context("configure client certificate and private key")?;
    Ok(Arc::new(cfg))
}

/// Load a TLS 1.3 mTLS server config from disk paths and resolve the expected
/// `run_id` (enforcing consistency with the server certificate's URI SAN if present).
pub fn load_server_config_from_paths(
    paths: &TlsMaterialPaths,
) -> Result<(Arc<ServerConfig>, Option<String>)> {
    let ca_pem = std::fs::read(&paths.ca_path)
        .with_context(|| format!("read CA file {}", paths.ca_path.display()))?;
    let cert_pem = std::fs::read(&paths.cert_path)
        .with_context(|| format!("read server cert file {}", paths.cert_path.display()))?;
    let key_pem = std::fs::read(&paths.key_path)
        .with_context(|| format!("read server key file {}", paths.key_path.display()))?;

    let certs = load_certs_from_pem(&cert_pem)?;
    let server_ident = extract_identity_from_der(certs[0].as_ref()).ok();
    let resolved_run_id = match (&paths.expected_run_id, &server_ident) {
        (Some(expected), Some(ident)) => {
            ensure!(
                ident.run_id == *expected,
                "server certificate run_id {:?} does not match --tls-run-id {:?}",
                ident.run_id,
                expected
            );
            Some(expected.clone())
        }
        (Some(expected), None) => Some(expected.clone()),
        (None, Some(ident)) => Some(ident.run_id.clone()),
        (None, None) => None,
    };

    let cfg = build_mtls_server_config(&ca_pem, &cert_pem, &key_pem)?;
    Ok((cfg, resolved_run_id))
}

/// Load a TLS 1.3 mTLS client config from disk paths and extract the client
/// certificate's parsed identity URI (validating `expected_run_id` when set).
pub fn load_client_config_from_paths(
    paths: &TlsMaterialPaths,
) -> Result<(Arc<ClientConfig>, Option<crate::identity::ParsedIdentityUri>)> {
    let ca_pem = std::fs::read(&paths.ca_path)
        .with_context(|| format!("read CA file {}", paths.ca_path.display()))?;
    let cert_pem = std::fs::read(&paths.cert_path)
        .with_context(|| format!("read client cert file {}", paths.cert_path.display()))?;
    let key_pem = std::fs::read(&paths.key_path)
        .with_context(|| format!("read client key file {}", paths.key_path.display()))?;

    let certs = load_certs_from_pem(&cert_pem)?;
    let client_ident = extract_identity_from_der(certs[0].as_ref()).ok();
    if let (Some(expected), Some(ident)) = (&paths.expected_run_id, &client_ident) {
        ensure!(
            ident.run_id == *expected,
            "client certificate run_id {:?} does not match expected run_id {:?}",
            ident.run_id,
            expected
        );
    }

    let cfg = build_mtls_client_config(&ca_pem, &cert_pem, &key_pem)?;
    Ok((cfg, client_ident))
}

/// Extract and verify the client's `PeerIdentity` from a completed mTLS handshake.
pub fn verify_peer_certificate_identity(
    peer_certs: Option<&[CertificateDer<'_>]>,
    expected_run_id: Option<&str>,
    peer_addr: Option<SocketAddr>,
) -> Result<PeerIdentity> {
    let certs = peer_certs.filter(|c| !c.is_empty()).ok_or_else(|| {
        anyhow::anyhow!("mTLS handshake succeeded without a client certificate")
    })?;
    let parsed = extract_identity_from_der(certs[0].as_ref())?;
    if let Some(expected) = expected_run_id {
        if parsed.run_id != expected {
            bail!(
                "client certificate run_id {:?} does not match expected run_id {:?}",
                parsed.run_id,
                expected
            );
        }
    }
    Ok(PeerIdentity::mtls(peer_addr, parsed.run_id, parsed.role))
}

struct AcceptorSnapshot {
    acceptor: TlsAcceptor,
    expected_run_id: Option<String>,
    generation: u64,
}

/// Hot-reloadable mTLS `TlsAcceptor`.
///
/// Calling [`reload`](Self::reload) parses and validates the replacement files
/// before atomically swapping the active `TlsAcceptor`; on failure the previous
/// acceptor remains active and in-flight streams are unaffected.
pub struct ReloadableTlsAcceptor {
    paths: TlsMaterialPaths,
    state: RwLock<AcceptorSnapshot>,
}

impl ReloadableTlsAcceptor {
    pub fn new(paths: TlsMaterialPaths) -> Result<Self> {
        let (cfg, resolved_run_id) = load_server_config_from_paths(&paths)?;
        Ok(Self {
            paths,
            state: RwLock::new(AcceptorSnapshot {
                acceptor: TlsAcceptor::from(cfg),
                expected_run_id: resolved_run_id,
                generation: 1,
            }),
        })
    }

    pub fn current(&self) -> (TlsAcceptor, Option<String>) {
        let guard = self.state.read().unwrap();
        (guard.acceptor.clone(), guard.expected_run_id.clone())
    }

    pub fn generation(&self) -> u64 {
        self.state.read().unwrap().generation
    }

    pub fn reload(&self) -> Result<u64> {
        let (cfg, resolved_run_id) = load_server_config_from_paths(&self.paths)?;
        let mut guard = self.state.write().unwrap();
        guard.acceptor = TlsAcceptor::from(cfg);
        guard.expected_run_id = resolved_run_id;
        guard.generation += 1;
        Ok(guard.generation)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::identity::PeerRole;
    use rustls::pki_types::ServerName;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};
    use tokio_rustls::TlsConnector;

    struct TestPki {
        ca_cert: rcgen::Certificate,
        ca_key: rcgen::KeyPair,
        ca_pem: Vec<u8>,
    }

    impl TestPki {
        fn new(run_id: &str) -> Self {
            let mut params = rcgen::CertificateParams::default();
            params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Constrained(0));
            params.key_usages = vec![
                rcgen::KeyUsagePurpose::KeyCertSign,
                rcgen::KeyUsagePurpose::CrlSign,
            ];
            params
                .distinguished_name
                .push(rcgen::DnType::CommonName, format!("yeto-run-ca-{run_id}"));
            let ca_key = rcgen::KeyPair::generate_for(&rcgen::PKCS_ED25519).unwrap();
            let ca_cert = params.self_signed(&ca_key).unwrap();
            let ca_pem = ca_cert.pem().into_bytes();
            Self {
                ca_cert,
                ca_key,
                ca_pem,
            }
        }

        fn issue(&self, run_id: &str, role: &PeerRole, dns: &[&str]) -> (Vec<u8>, Vec<u8>) {
            let uri = crate::identity::format_identity_uri(run_id, role).unwrap();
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
            let cert = params
                .signed_by(&key, &self.ca_cert, &self.ca_key)
                .unwrap();
            (cert.pem().into_bytes(), key.serialize_pem().into_bytes())
        }
    }

    #[tokio::test]
    async fn mtls_handshake_accepts_same_run_and_rejects_other_ca_and_plain() {
        let pki_a = TestPki::new("run-a");
        let pki_b = TestPki::new("run-b");
        let (srv_cert, srv_key) =
            pki_a.issue("run-a", &PeerRole::Syncer("actor".into()), &["localhost"]);
        let (cli_ok_cert, cli_ok_key) = pki_a.issue("run-a", &PeerRole::Learner(2), &[]);
        let (cli_bad_cert, cli_bad_key) = pki_b.issue("run-b", &PeerRole::Learner(2), &[]);

        let srv_cfg = build_mtls_server_config(&pki_a.ca_pem, &srv_cert, &srv_key).unwrap();
        let acceptor = TlsAcceptor::from(srv_cfg);
        let ok_connector = TlsConnector::from(
            build_mtls_client_config(&pki_a.ca_pem, &cli_ok_cert, &cli_ok_key).unwrap(),
        );
        let bad_connector = TlsConnector::from(
            build_mtls_client_config(&pki_a.ca_pem, &cli_bad_cert, &cli_bad_key).unwrap(),
        );

        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let addr = listener.local_addr().unwrap();

        // 1. Valid mTLS client succeeds and yields verified PeerIdentity.
        let acc = acceptor.clone();
        let server_task = tokio::spawn(async move {
            let (raw, peer) = listener.accept().await.unwrap();
            let mut tls = acc.accept(raw).await.unwrap();
            let ident = verify_peer_certificate_identity(
                tls.get_ref().1.peer_certificates(),
                Some("run-a"),
                Some(peer),
            )
            .unwrap();
            assert_eq!(ident.role, Some(PeerRole::Learner(2)));
            let mut buf = [0u8; 4];
            tls.read_exact(&mut buf).await.unwrap();
            tls.write_all(&buf).await.unwrap();
            listener
        });
        let raw = TcpStream::connect(addr).await.unwrap();
        let mut tls_cli = ok_connector
            .connect(ServerName::try_from("localhost").unwrap(), raw)
            .await
            .unwrap();
        tls_cli.write_all(b"ping").await.unwrap();
        let mut reply = [0u8; 4];
        tls_cli.read_exact(&mut reply).await.unwrap();
        assert_eq!(&reply, b"ping");
        let listener = server_task.await.unwrap();

        // 2. Client signed by another run's CA is rejected at TLS handshake.
        let acc = acceptor.clone();
        let server_task = tokio::spawn(async move {
            let (raw, _) = listener.accept().await.unwrap();
            let res = acc.accept(raw).await;
            assert!(res.is_err(), "cross-CA client must fail TLS handshake");
            listener
        });
        let raw = TcpStream::connect(addr).await.unwrap();
        let cli_res = bad_connector
            .connect(ServerName::try_from("localhost").unwrap(), raw)
            .await;
        if let Ok(mut stream) = cli_res {
            let mut b = [0u8; 1];
            assert!(stream.read(&mut b).await.is_err() || stream.read(&mut b).await.unwrap() == 0);
        }
        let listener = server_task.await.unwrap();

        // 3. Plaintext client is rejected at TLS handshake.
        let acc = acceptor.clone();
        let server_task = tokio::spawn(async move {
            let (raw, _) = listener.accept().await.unwrap();
            assert!(acc.accept(raw).await.is_err(), "plaintext must fail TLS handshake");
        });
        let mut raw = TcpStream::connect(addr).await.unwrap();
        let _ = raw.write_all(b"YETO\x01\x00\x00\x00\x00\x00\x00\x00\x00").await;
        server_task.await.unwrap();
    }

    #[test]
    fn reloadable_acceptor_swaps_atomically_and_preserves_old_on_error() {
        let root = std::env::temp_dir().join(format!(
            "yeto-net-common-reload-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let pki = TestPki::new("run-rot");
        let (cert1, key1) = pki.issue("run-rot", &PeerRole::Syncer("actor".into()), &["localhost"]);
        let ca_path = root.join("ca.crt");
        let cert_path = root.join("syncer.crt");
        let key_path = root.join("syncer.key");
        std::fs::write(&ca_path, &pki.ca_pem).unwrap();
        std::fs::write(&cert_path, &cert1).unwrap();
        std::fs::write(&key_path, &key1).unwrap();

        let reloadable = ReloadableTlsAcceptor::new(TlsMaterialPaths {
            ca_path: ca_path.clone(),
            cert_path: cert_path.clone(),
            key_path: key_path.clone(),
            expected_run_id: Some("run-rot".into()),
        })
        .unwrap();
        assert_eq!(reloadable.generation(), 1);

        // Rotate to a new cert/key pair.
        let (cert2, key2) = pki.issue("run-rot", &PeerRole::Syncer("actor".into()), &["localhost"]);
        std::fs::write(&cert_path, &cert2).unwrap();
        std::fs::write(&key_path, &key2).unwrap();
        assert_eq!(reloadable.reload().unwrap(), 2);
        assert_eq!(reloadable.generation(), 2);

        // Write mismatched key: reload fails, generation stays at 2.
        std::fs::write(&key_path, &key1).unwrap();
        assert!(reloadable.reload().is_err());
        assert_eq!(reloadable.generation(), 2);

        std::fs::remove_dir_all(&root).unwrap();
    }
}
