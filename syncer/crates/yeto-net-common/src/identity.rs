//! Canonical yeto mTLS peer identity encoding and X.509 URI SAN parsing.
//!
//! Leaf certificates carry exactly one yeto URI Subject Alternative Name:
//!
//! `urn:yeto:run:<run_id>:role:<role>:id:<member_id>`

use std::net::SocketAddr;

use anyhow::{bail, ensure, Context, Result};
use x509_parser::extensions::{GeneralName, ParsedExtension};
use x509_parser::prelude::FromDer;

/// High bit of the syncer wire learner id reserved for receive-only subscribers.
pub const SUBSCRIBER_ID_BIT: u32 = 0x8000_0000;

/// Prefix shared by every canonical yeto mTLS URI SAN.
pub const IDENTITY_URI_PREFIX: &str = "urn:yeto:run:";

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PeerRole {
    Syncer(String),
    Learner(u32),
    Subscriber(u32),
    Controller(String),
    FabricGateway(String),
    FabricNode(String),
}

impl PeerRole {
    pub fn role_name(&self) -> &'static str {
        match self {
            Self::Syncer(_) => "syncer",
            Self::Learner(_) => "learner",
            Self::Subscriber(_) => "subscriber",
            Self::Controller(_) => "controller",
            Self::FabricGateway(_) => "fabric-gateway",
            Self::FabricNode(_) => "fabric-node",
        }
    }

    pub fn member_id_string(&self) -> String {
        match self {
            Self::Syncer(id)
            | Self::Controller(id)
            | Self::FabricGateway(id)
            | Self::FabricNode(id) => id.clone(),
            Self::Learner(id) | Self::Subscriber(id) => id.to_string(),
        }
    }
}

/// Identity extracted from a leaf certificate's URI SAN.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParsedIdentityUri {
    pub run_id: String,
    pub role: PeerRole,
}

impl ParsedIdentityUri {
    pub fn to_uri(&self) -> Result<String> {
        format_identity_uri(&self.run_id, &self.role)
    }
}

/// Transport-level identity attached to an accepted syncer or fabric connection.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PeerIdentity {
    pub peer_addr: Option<SocketAddr>,
    pub mtls_verified: bool,
    pub run_id: Option<String>,
    pub role: Option<PeerRole>,
}

impl PeerIdentity {
    pub fn plain(peer_addr: Option<SocketAddr>) -> Self {
        Self {
            peer_addr,
            mtls_verified: false,
            run_id: None,
            role: None,
        }
    }

    pub fn mtls(peer_addr: Option<SocketAddr>, run_id: String, role: PeerRole) -> Self {
        Self {
            peer_addr,
            mtls_verified: true,
            run_id: Some(run_id),
            role: Some(role),
        }
    }
}

/// Whether a subscriber certificate id matches a wire subscriber id (with or
/// without the high subscriber bit set in the certificate).
pub fn subscriber_cert_matches_wire_id(cert_id: u32, wire_id: u32) -> bool {
    if wire_id & SUBSCRIBER_ID_BIT == 0 {
        return false;
    }
    if cert_id & SUBSCRIBER_ID_BIT != 0 {
        cert_id == wire_id
    } else {
        (SUBSCRIBER_ID_BIT | cert_id) == wire_id
    }
}

fn validate_segment(label: &str, value: &str) -> Result<()> {
    ensure!(
        !value.is_empty() && value.len() <= 128,
        "invalid {label} {value:?}: must be 1..=128 ASCII characters"
    );
    ensure!(
        value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-')),
        "invalid {label} {value:?}: only [A-Za-z0-9._-] are permitted"
    );
    Ok(())
}

fn parse_u32_id(role: &str, raw: &str, forbid_subscriber_bit: bool) -> Result<u32> {
    ensure!(
        !raw.is_empty() && raw.bytes().all(|b| b.is_ascii_digit()),
        "role {role:?} requires a non-negative integer id, got {raw:?}"
    );
    let parsed: u32 = raw
        .parse()
        .with_context(|| format!("role {role:?} id {raw:?} out of u32 range"))?;
    if forbid_subscriber_bit && (parsed & SUBSCRIBER_ID_BIT != 0) {
        bail!("learner id {raw:?} must not set the subscriber high bit");
    }
    Ok(parsed)
}

/// Format the canonical URI SAN string for a yeto mTLS peer.
pub fn format_identity_uri(run_id: &str, role: &PeerRole) -> Result<String> {
    validate_segment("run_id", run_id)?;
    let id = role.member_id_string();
    validate_segment("member_id", &id)?;
    if let PeerRole::Learner(n) = role {
        ensure!(
            n & SUBSCRIBER_ID_BIT == 0,
            "learner id {n} must not set the subscriber high bit"
        );
    }
    Ok(format!(
        "urn:yeto:run:{run_id}:role:{}:id:{id}",
        role.role_name()
    ))
}

/// Parse and validate a canonical URI SAN `urn:yeto:run:<run_id>:role:<role>:id:<id>`.
pub fn parse_identity_uri(uri: &str) -> Result<ParsedIdentityUri> {
    let parts: Vec<&str> = uri.split(':').collect();
    ensure!(
        parts.len() == 8
            && parts[0] == "urn"
            && parts[1] == "yeto"
            && parts[2] == "run"
            && parts[4] == "role"
            && parts[6] == "id",
        "invalid yeto mTLS URI SAN: {uri:?}"
    );
    let run_id = parts[3];
    let role_str = parts[5];
    let id_str = parts[7];
    validate_segment("run_id", run_id)?;
    validate_segment("member_id", id_str)?;
    let role = match role_str {
        "syncer" => PeerRole::Syncer(id_str.to_string()),
        "learner" => PeerRole::Learner(parse_u32_id("learner", id_str, true)?),
        "subscriber" => PeerRole::Subscriber(parse_u32_id("subscriber", id_str, false)?),
        "controller" => PeerRole::Controller(id_str.to_string()),
        "fabric-gateway" => PeerRole::FabricGateway(id_str.to_string()),
        "fabric-node" => PeerRole::FabricNode(id_str.to_string()),
        other => bail!("unknown yeto mTLS role {other:?}"),
    };
    Ok(ParsedIdentityUri {
        run_id: run_id.to_string(),
        role,
    })
}

/// Extract and parse the unique `urn:yeto:run:...` URI SAN from a DER-encoded X.509 certificate.
pub fn extract_identity_from_der(cert_der: &[u8]) -> Result<ParsedIdentityUri> {
    let (_, cert) = x509_parser::certificate::X509Certificate::from_der(cert_der)
        .map_err(|e| anyhow::anyhow!("failed to parse peer X.509 certificate: {e}"))?;
    let mut found = Vec::new();
    for ext in cert.extensions() {
        if let ParsedExtension::SubjectAlternativeName(san) = ext.parsed_extension() {
            for name in &san.general_names {
                if let GeneralName::URI(uri) = name {
                    if uri.starts_with(IDENTITY_URI_PREFIX) {
                        found.push(*uri);
                    }
                }
            }
        }
    }
    ensure!(
        found.len() == 1,
        "peer certificate must contain exactly one yeto URI SAN, found {}",
        found.len()
    );
    parse_identity_uri(found[0])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uri_roundtrip_and_rejection() {
        let cases = [
            ("run-1", PeerRole::Syncer("actor".into())),
            ("run_2", PeerRole::Learner(0)),
            ("run.3", PeerRole::Subscriber(7)),
            ("run-4", PeerRole::Controller("head".into())),
            ("run-5", PeerRole::FabricGateway("gw-1".into())),
            ("run-6", PeerRole::FabricNode("node-a".into())),
        ];
        for (run_id, role) in cases {
            let uri = format_identity_uri(run_id, &role).unwrap();
            let parsed = parse_identity_uri(&uri).unwrap();
            assert_eq!(parsed.run_id, run_id);
            assert_eq!(parsed.role, role);
            assert_eq!(parsed.to_uri().unwrap(), uri);
        }

        assert!(parse_identity_uri("urn:yeto:run:r1:role:unknown:id:0").is_err());
        assert!(parse_identity_uri("urn:yeto:run:r1:role:learner:id:abc").is_err());
        assert!(parse_identity_uri("urn:yeto:run:r1:role:learner:id:2147483649").is_err());
        assert!(parse_identity_uri("urn:yeto:run:r1:role:learner:id:0:extra").is_err());
        assert!(parse_identity_uri("https://example.com").is_err());
    }

    #[test]
    fn subscriber_id_matching_handles_both_31bit_and_wire_form() {
        let wire = SUBSCRIBER_ID_BIT | 42;
        assert!(subscriber_cert_matches_wire_id(42, wire));
        assert!(subscriber_cert_matches_wire_id(wire, wire));
        assert!(!subscriber_cert_matches_wire_id(43, wire));
        assert!(!subscriber_cert_matches_wire_id(42, 42));
    }

    #[test]
    fn extract_identity_from_rcgen_certificate() {
        let mut params = rcgen::CertificateParams::default();
        params.subject_alt_names = vec![
            rcgen::SanType::URI("urn:yeto:run:r42:role:learner:id:3".try_into().unwrap()),
            rcgen::SanType::DnsName("localhost".try_into().unwrap()),
        ];
        let key = rcgen::KeyPair::generate_for(&rcgen::PKCS_ED25519).unwrap();
        let cert = params.self_signed(&key).unwrap();
        let ident = extract_identity_from_der(cert.der().as_ref()).unwrap();
        assert_eq!(ident.run_id, "r42");
        assert_eq!(ident.role, PeerRole::Learner(3));
    }
}
