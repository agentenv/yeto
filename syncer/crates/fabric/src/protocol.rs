//! Wire contract for `yeto-fabric` registration handshakes, stream headers,
//! graceful drain notices, and the local Unix/loopback bridge protocol.

use std::collections::BTreeMap;

use anyhow::{bail, ensure, Context, Result};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

use crate::channel::ChannelClass;

/// Current fabric wire protocol version.
pub const FABRIC_PROTO_VERSION: u32 = 1;
/// Hard upper bound on registration handshake frames (4 KiB).
pub const MAX_REGISTER_FRAME_BYTES: usize = 4 * 1024;
/// Hard upper bound on stream open/ack and local bridge frames (64 KiB).
pub const MAX_CONTROL_FRAME_BYTES: usize = 64 * 1024;

/// A local service exposed by a `yeto-fabric agent`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ServiceSpec {
    pub name: String,
    pub local_addr: String,
    pub class: ChannelClass,
}

impl ServiceSpec {
    /// Parse CLI form `name=host:port` or `name=host:port:control|bulk`.
    pub fn parse_cli(raw: &str) -> Result<Self> {
        let (name, rest) = raw
            .split_once('=')
            .ok_or_else(|| anyhow::anyhow!("invalid service spec {raw:?}: expected name=host:port[:class]"))?;
        let name = name.trim();
        ensure!(
            !name.is_empty() && name.len() <= 128,
            "service name must be 1..=128 characters, got {name:?}"
        );
        ensure!(
            name.bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.')),
            "service name {name:?} contains invalid characters"
        );
        let rest = rest.trim();
        let (local_addr, class) = if let Some(prefix) = rest.strip_suffix(":control") {
            (prefix.to_string(), ChannelClass::Control)
        } else if let Some(prefix) = rest.strip_suffix(":ctrl") {
            (prefix.to_string(), ChannelClass::Control)
        } else if let Some(prefix) = rest.strip_suffix(":bulk") {
            (prefix.to_string(), ChannelClass::Bulk)
        } else if let Some(prefix) = rest.strip_suffix(":data") {
            (prefix.to_string(), ChannelClass::Bulk)
        } else {
            (rest.to_string(), ChannelClass::Bulk)
        };
        ensure!(
            !local_addr.is_empty() && local_addr.contains(':'),
            "service {name:?} target address must be host:port, got {local_addr:?}"
        );
        Ok(Self {
            name: name.to_string(),
            local_addr,
            class,
        })
    }
}

/// First frame sent by `agent` to `gateway` immediately after mTLS handshake.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RegisterRequest {
    pub proto: u32,
    pub run_id: String,
    pub node_id: String,
    pub pool_class: ChannelClass,
    pub conn_id: String,
    pub services: Vec<ServiceSpec>,
    #[serde(default)]
    pub drain_capable: bool,
}

/// Response sent by `gateway` before switching the mTLS stream into Yamux mode.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RegisterAck {
    pub ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Header written by `gateway` at the beginning of each outbound Yamux stream.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct StreamOpenHeader {
    pub service: String,
    pub class: ChannelClass,
    pub request_id: String,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

/// Pre-Dispatch acknowledgement written by `agent` before forwarding any bytes.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamAckStatus {
    Ok,
    Refused,
    Unauthorized,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct StreamAck {
    pub status: StreamAckStatus,
    #[serde(default)]
    pub non_delivery: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl StreamAck {
    pub fn ok() -> Self {
        Self {
            status: StreamAckStatus::Ok,
            non_delivery: false,
            reason: None,
        }
    }

    pub fn refused(reason: impl Into<String>) -> Self {
        Self {
            status: StreamAckStatus::Refused,
            non_delivery: true,
            reason: Some(reason.into()),
        }
    }

    pub fn unauthorized(reason: impl Into<String>) -> Self {
        Self {
            status: StreamAckStatus::Unauthorized,
            non_delivery: false,
            reason: Some(reason.into()),
        }
    }
}

/// Control notice sent by `agent` to `gateway` on an agent-initiated Yamux stream.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum ControlNotice {
    Drain { conn_id: String, reason: String },
}

/// Request sent by local clients (`yeto/fabric_client.py`, `yeto-fabric proxy`)
/// over the `0600` Unix Domain Socket or loopback bridge listener.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct BridgeOpenRequest {
    pub node_id: String,
    pub service: String,
    #[serde(default = "default_bulk_class")]
    pub channel_class: ChannelClass,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

fn default_bulk_class() -> ChannelClass {
    ChannelClass::Bulk
}

/// Response returned by the gateway local bridge before raw full-duplex payload.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct BridgeOpenResponse {
    pub ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl BridgeOpenResponse {
    pub fn ok() -> Self {
        Self {
            ok: true,
            error_kind: None,
            reason: None,
        }
    }

    pub fn err(error_kind: impl Into<String>, reason: impl Into<String>) -> Self {
        Self {
            ok: false,
            error_kind: Some(error_kind.into()),
            reason: Some(reason.into()),
        }
    }
}

/// Write a `u32` big-endian length-prefixed JSON frame and flush.
pub async fn write_json_frame<W, T>(writer: &mut W, value: &T, max_bytes: usize) -> Result<()>
where
    W: AsyncWrite + Unpin,
    T: Serialize,
{
    let payload = serde_json::to_vec(value).context("serialize JSON wire frame")?;
    ensure!(
        payload.len() <= max_bytes,
        "wire frame length {} exceeds limit {}",
        payload.len(),
        max_bytes
    );
    let len = u32::try_from(payload.len()).context("frame length exceeds u32")?;
    writer
        .write_all(&len.to_be_bytes())
        .await
        .context("write frame length")?;
    writer
        .write_all(&payload)
        .await
        .context("write frame payload")?;
    writer.flush().await.context("flush frame")?;
    Ok(())
}

/// Read a `u32` big-endian length-prefixed JSON frame bounded by `max_bytes`.
pub async fn read_json_frame<R, T>(reader: &mut R, max_bytes: usize) -> Result<T>
where
    R: AsyncRead + Unpin,
    T: DeserializeOwned,
{
    let mut len_buf = [0u8; 4];
    reader
        .read_exact(&mut len_buf)
        .await
        .context("read frame length")?;
    let len = u32::from_be_bytes(len_buf) as usize;
    if len == 0 || len > max_bytes {
        bail!("invalid wire frame length {len} (must be 1..={max_bytes})");
    }
    let mut buf = vec![0u8; len];
    reader
        .read_exact(&mut buf)
        .await
        .context("read frame payload")?;
    serde_json::from_slice(&buf).context("deserialize JSON wire frame")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn service_spec_cli_parsing() {
        let a = ServiceSpec::parse_cli("vllm=127.0.0.1:30000:bulk").unwrap();
        assert_eq!(a.name, "vllm");
        assert_eq!(a.local_addr, "127.0.0.1:30000");
        assert_eq!(a.class, ChannelClass::Bulk);

        let b = ServiceSpec::parse_cli("engine-agent=127.0.0.1:18200:control").unwrap();
        assert_eq!(b.class, ChannelClass::Control);

        let c = ServiceSpec::parse_cli("echo=127.0.0.1:9000").unwrap();
        assert_eq!(c.class, ChannelClass::Bulk);

        assert!(ServiceSpec::parse_cli("missing-equals").is_err());
        assert!(ServiceSpec::parse_cli("bad name=127.0.0.1:9000").is_err());
        assert!(ServiceSpec::parse_cli("svc=noport").is_err());
    }

    #[tokio::test]
    async fn json_frame_roundtrip_and_size_limit() {
        let (mut tx, mut rx) = tokio::io::duplex(4096);
        let req = BridgeOpenRequest {
            node_id: "node-1".into(),
            service: "weight-stream".into(),
            channel_class: ChannelClass::Bulk,
            metadata: BTreeMap::from([("release_id".into(), "r1".into())]),
        };
        write_json_frame(&mut tx, &req, MAX_CONTROL_FRAME_BYTES)
            .await
            .unwrap();
        let decoded: BridgeOpenRequest =
            read_json_frame(&mut rx, MAX_CONTROL_FRAME_BYTES).await.unwrap();
        assert_eq!(decoded, req);

        assert!(write_json_frame(&mut tx, &req, 8).await.is_err());
    }
}
