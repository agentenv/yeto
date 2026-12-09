//! WebSocket-over-HTTPS (`--outer-transport ws`) framing, auth, dynamic allow-file
//! hot-reload, RFC 6455 Ping/Pong keepalive, and high-throughput WS->TCP relay
//! (`yeto-fabric ws-relay`).

use std::fmt;
use std::io::{self, Cursor};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::task::{Context as TaskContext, Poll};
use std::time::Duration;

use anyhow::{bail, ensure, Context, Result};
use bytes::{Bytes, BytesMut};
use futures::{SinkExt, StreamExt};
use rustls::{ClientConfig, RootCertStore};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, ReadBuf};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, watch};
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::handshake::server::{ErrorResponse, Request, Response};
use tokio_tungstenite::tungstenite::http::{HeaderValue, StatusCode};
use tokio_tungstenite::tungstenite::protocol::WebSocketConfig;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{Connector, WebSocketStream};
use tokio_util::sync::PollSender;
use tracing::{debug, info, warn};

use yeto_net_common::socket::{configure_tcp_socket, TcpSocketConfig, BULK_TCP_NOTSENT_LOWAT};
use yeto_net_common::tls::load_root_store_from_file;

use crate::transport::DEFAULT_COPY_BUF_BYTES;

/// Default maximum binary frame payload size (64 KiB), matching NC workspace gateway limits.
pub const DEFAULT_WS_FRAME_BYTES: usize = 64 * 1024;
/// Maximum accepted inbound WebSocket frame / message size (16 MiB).
pub const DEFAULT_WS_MAX_MESSAGE_BYTES: usize = 16 * 1024 * 1024;
/// Maximum HTTP Upgrade header buffer size (64 KiB) to bound untrusted peers.
pub const MAX_WS_HANDSHAKE_HEADER_BYTES: usize = 64 * 1024;
/// Default RFC 6455 Ping keepalive interval.
pub const DEFAULT_WS_PING_INTERVAL: Duration = Duration::from_secs(15);
/// Bounded channel depth (chunks) for backpressure between `WsByteStream` and pump tasks.
const WS_CHANNEL_CAPACITY: usize = 64;

/// Outer transport wrapper selected via `--outer-transport tcp|ws`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum OuterTransport {
    #[default]
    Tcp,
    Ws,
}

impl OuterTransport {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "tcp" => Ok(Self::Tcp),
            "ws" | "wss" | "websocket" => Ok(Self::Ws),
            other => bail!("invalid --outer-transport {other:?}: expected 'tcp' or 'ws'"),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Tcp => "tcp",
            Self::Ws => "ws",
        }
    }
}

impl fmt::Display for OuterTransport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Typed error returned when an upstream WebSocket gateway rejects the HTTP Upgrade
/// handshake with a non-101 HTTP status code (e.g. 401, 403, 302, 502).
#[derive(Clone, Debug)]
pub struct WsHandshakeRefusedError {
    pub status: u16,
    pub message: String,
}

impl fmt::Display for WsHandshakeRefusedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ws handshake refused: HTTP {} {}",
            self.status, self.message
        )
    }
}

impl std::error::Error for WsHandshakeRefusedError {}

/// Live observability counters for a [`WsByteStream`] (frame sizes & RFC 6455 Ping/Pong).
#[derive(Debug, Default)]
pub struct WsStreamStats {
    pub frames_tx: AtomicU64,
    pub frames_rx: AtomicU64,
    pub max_frame_tx_seen: AtomicUsize,
    pub pings_sent: AtomicU64,
    pub pings_received: AtomicU64,
    pub pongs_received: AtomicU64,
}

impl WsStreamStats {
    fn record_tx_frame(&self, len: usize) {
        self.frames_tx.fetch_add(1, Ordering::Relaxed);
        let mut prev = self.max_frame_tx_seen.load(Ordering::Relaxed);
        while len > prev {
            match self.max_frame_tx_seen.compare_exchange_weak(
                prev,
                len,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(cur) => prev = cur,
            }
        }
    }
}

/// Server-side authentication and dynamic allow-file configuration for WS outer transport.
#[derive(Clone, Debug, Default)]
pub struct WsServerAuthConfig {
    /// Optional allow-file (one target per line) hot-reloaded on every connection.
    pub allow_file: Option<PathBuf>,
    /// Optional static Bearer token (validated via `Authorization: Bearer <token>`).
    pub auth_token: Option<String>,
    /// Optional Bearer token file (hot-reloaded per connection).
    pub auth_token_file: Option<PathBuf>,
    /// Optional required cookie pair/value (e.g. `gardengate_port=secret`).
    pub required_cookie: Option<String>,
    /// Require `?target=HOST:PORT` syntax (always true for `ws-relay`).
    pub require_host_port_target: bool,
}

impl WsServerAuthConfig {
    fn resolve_expected_token(&self) -> Result<Option<String>, StatusCode> {
        if let Some(ref path) = self.auth_token_file {
            match std::fs::read_to_string(path) {
                Ok(raw) => {
                    let trimmed = raw.trim();
                    if trimmed.is_empty() {
                        return Err(StatusCode::UNAUTHORIZED);
                    }
                    return Ok(Some(trimmed.to_string()));
                }
                Err(_) => return Err(StatusCode::UNAUTHORIZED),
            }
        }
        Ok(self.auth_token.clone())
    }

    /// Validate auth headers (401) and allow-file target (403) against a parsed upgrade request.
    /// Returns the extracted `?target=` value (if present) on success.
    pub fn validate_upgrade(
        &self,
        uri: &str,
        authorization_header: Option<&str>,
        cookie_header: Option<&str>,
    ) -> Result<Option<String>, (StatusCode, &'static str)> {
        // 1. Bearer token authentication -> 401 Unauthorized.
        let expected_token = self
            .resolve_expected_token()
            .map_err(|s| (s, "auth token unavailable"))?;
        if let Some(ref expected) = expected_token {
            let provided = authorization_header
                .and_then(|h| h.strip_prefix("Bearer ").or_else(|| h.strip_prefix("bearer ")))
                .map(str::trim);
            match provided {
                Some(tok) if constant_time_eq(tok.as_bytes(), expected.as_bytes()) => {}
                _ => return Err((StatusCode::UNAUTHORIZED, "missing or invalid bearer token")),
            }
        }

        // 2. Cookie authentication -> 401 Unauthorized.
        if let Some(ref expected_cookie) = self.required_cookie {
            let expected = expected_cookie.trim();
            let matched = cookie_header.is_some_and(|hdr| {
                hdr.split(';')
                    .map(str::trim)
                    .any(|part| constant_time_eq(part.as_bytes(), expected.as_bytes()))
            });
            if !matched {
                return Err((StatusCode::UNAUTHORIZED, "missing or invalid cookie"));
            }
        }

        // 3. Target extraction & dynamic allow-file hot-reload -> 403 Forbidden.
        let target = extract_query_param(uri, "target");
        if self.require_host_port_target {
            let Some(ref t) = target else {
                return Err((StatusCode::FORBIDDEN, "missing target query parameter"));
            };
            if !is_valid_host_port_target(t) {
                return Err((StatusCode::FORBIDDEN, "invalid target host:port"));
            }
        }
        if let Some(ref allow_path) = self.allow_file {
            let Some(ref t) = target else {
                return Err((StatusCode::FORBIDDEN, "target required by allow-file"));
            };
            if t.is_empty() || !target_allowed_in_file(allow_path, t) {
                return Err((StatusCode::FORBIDDEN, "target not in allow-file"));
            }
        }

        Ok(target)
    }
}

/// Client-side WebSocket dial configuration (`agent --outer-transport ws` and `proxy --outer-transport ws`).
#[derive(Clone, Debug)]
pub struct WsClientConfig {
    pub url: String,
    pub target: Option<String>,
    pub cookie: Option<String>,
    pub cookie_file: Option<PathBuf>,
    pub auth_token: Option<String>,
    pub auth_token_file: Option<PathBuf>,
    pub ca_path: Option<PathBuf>,
    pub max_frame_bytes: usize,
    pub ping_interval: Option<Duration>,
    pub connect_timeout: Duration,
    pub notsent_lowat: u32,
}

impl WsClientConfig {
    pub fn new(url: String) -> Self {
        Self {
            url,
            target: None,
            cookie: None,
            cookie_file: None,
            auth_token: None,
            auth_token_file: None,
            ca_path: None,
            max_frame_bytes: DEFAULT_WS_FRAME_BYTES,
            ping_interval: Some(DEFAULT_WS_PING_INTERVAL),
            connect_timeout: Duration::from_secs(30),
            notsent_lowat: BULK_TCP_NOTSENT_LOWAT,
        }
    }
}

/// Constant-time byte slice equality for bearer tokens and cookies.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    let min_len = a.len().min(b.len());
    for i in 0..min_len {
        diff |= (a[i] ^ b[i]) as usize;
    }
    diff == 0
}

/// Validate a `HOST:PORT` target string matching `relay.mjs` (`^([0-9A-Za-z.\-]+):(\d+)$`).
pub fn is_valid_host_port_target(target: &str) -> bool {
    let Some((host, port_str)) = target.rsplit_once(':') else {
        return false;
    };
    if host.is_empty() || port_str.is_empty() {
        return false;
    }
    if !host
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-')
    {
        return false;
    }
    if !port_str.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    matches!(port_str.parse::<u16>(), Ok(p) if p > 0)
}

/// Hot-reload an allow-file on every connection; fail closed on read error.
pub fn target_allowed_in_file(path: &Path, target: &str) -> bool {
    let Ok(text) = std::fs::read_to_string(path) else {
        return false;
    };
    text.lines().any(|line| {
        let trimmed = line.trim();
        !trimmed.is_empty() && !trimmed.starts_with('#') && trimmed == target
    })
}

/// Extract a query parameter value from an HTTP request URI (e.g. `/?target=192.0.2.7:22`).
pub fn extract_query_param(uri: &str, key: &str) -> Option<String> {
    let query = uri.split_once('?')?.1;
    let query = query.split('#').next().unwrap_or(query);
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key {
                return Some(percent_decode(v));
            }
        }
    }
    None
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn validate_header_token(value: &str, source: &str) -> Result<String> {
    let trimmed = value.trim();
    ensure!(!trimmed.is_empty(), "{source}: token is empty");
    ensure!(
        trimmed.bytes().all(|b| (33..=126).contains(&b)),
        "{source}: token must be printable ASCII without spaces or control characters"
    );
    Ok(trimmed.to_string())
}

fn read_token_file(path: &Path) -> Result<String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let meta = std::fs::metadata(path)
            .with_context(|| format!("stat auth token file {}", path.display()))?;
        let mode = meta.permissions().mode() & 0o777;
        ensure!(
            mode & 0o077 == 0,
            "auth token file {} must be owner-only (chmod 600), got mode {:03o}",
            path.display(),
            mode
        );
    }
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("read auth token file {}", path.display()))?;
    validate_header_token(&raw, &path.display().to_string())
}

fn read_cookie_file(path: &Path) -> Result<(Option<String>, String)> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("read cookie file {}", path.display()))?;
    let trimmed = raw.trim();
    if trimmed.starts_with('{') {
        let doc: serde_json::Value = serde_json::from_str(trimmed)
            .with_context(|| format!("parse JSON cookie file {}", path.display()))?;
        let cookie = doc
            .get("cookie")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow::anyhow!("cookie JSON {} missing 'cookie' key", path.display()))?
            .trim()
            .to_string();
        let base_url = doc
            .get("base_url")
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        ensure!(
            !cookie.contains('\r') && !cookie.contains('\n'),
            "cookie in {} contains CR/LF",
            path.display()
        );
        return Ok((base_url, cookie));
    }
    ensure!(
        !trimmed.contains('\r') && !trimmed.contains('\n'),
        "cookie file {} contains CR/LF",
        path.display()
    );
    Ok((None, trimmed.to_string()))
}

/// Normalize `http(s)://`, `ws(s)://`, or bare `host:port` into a WebSocket URL and
/// append `/?target=<target>` (or `&target=<target>`) matching `nc/tunnel.py` conventions.
pub fn build_ws_url(raw_url: &str, target: Option<&str>) -> Result<String> {
    let trimmed = raw_url.trim();
    ensure!(!trimmed.is_empty(), "WebSocket URL must not be empty");
    let normalized = if let Some(rest) = trimmed.strip_prefix("https://") {
        format!("wss://{rest}")
    } else if let Some(rest) = trimmed.strip_prefix("http://") {
        format!("ws://{rest}")
    } else if trimmed.starts_with("wss://") || trimmed.starts_with("ws://") {
        trimmed.to_string()
    } else {
        format!("ws://{trimmed}")
    };

    let Some(t) = target.filter(|s| !s.is_empty()) else {
        return Ok(normalized);
    };
    if normalized.contains('?') {
        Ok(format!("{normalized}&target={t}"))
    } else {
        let stripped = normalized.trim_end_matches('/');
        Ok(format!("{stripped}/?target={t}"))
    }
}

#[allow(deprecated)]
fn build_ws_rustls_client_config(ca_path: Option<&Path>) -> Result<Arc<ClientConfig>> {
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let roots = if let Some(path) = ca_path {
        load_root_store_from_file(path)?
    } else {
        let mut store = RootCertStore::empty();
        store.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        store
    };
    let cfg = ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .context("configure rustls protocol versions for WS-over-HTTPS")?
        .with_root_certificates(roots)
        .with_no_client_auth();
    Ok(Arc::new(cfg))
}

fn ws_protocol_config() -> WebSocketConfig {
    let mut cfg = WebSocketConfig::default();
    cfg.max_frame_size = Some(DEFAULT_WS_MAX_MESSAGE_BYTES);
    cfg.max_message_size = Some(DEFAULT_WS_MAX_MESSAGE_BYTES);
    cfg.write_buffer_size = DEFAULT_COPY_BUF_BYTES;
    cfg.max_write_buffer_size = DEFAULT_COPY_BUF_BYTES * 4;
    cfg
}

enum WsCtrl {
    Pong(Bytes),
    Close,
}

/// Full-duplex `AsyncRead + AsyncWrite` byte stream over a `tokio-tungstenite`
/// `WebSocketStream`, enforcing bounded binary frame chunking (default 64 KiB)
/// and automatic RFC 6455 Ping/Pong keepalive.
pub struct WsByteStream {
    read_rx: mpsc::Receiver<Bytes>,
    read_buf: Bytes,
    write_tx: PollSender<Bytes>,
    max_frame_bytes: usize,
    stats: Arc<WsStreamStats>,
    shutdown_sent: bool,
}

impl WsByteStream {
    pub fn from_ws<S>(
        ws: WebSocketStream<S>,
        max_frame_bytes: usize,
        ping_interval: Option<Duration>,
    ) -> Self
    where
        S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
    {
        let max_frame = max_frame_bytes.max(1);
        let (mut ws_sink, mut ws_stream) = ws.split();
        let (read_tx, read_rx) = mpsc::channel::<Bytes>(WS_CHANNEL_CAPACITY);
        let (write_tx, mut write_rx) = mpsc::channel::<Bytes>(WS_CHANNEL_CAPACITY);
        let (ctrl_tx, mut ctrl_rx) = mpsc::channel::<WsCtrl>(32);
        let stats = Arc::new(WsStreamStats::default());

        // Reader task: decodes WebSocket frames, forwards binary/text payloads,
        // and routes RFC 6455 Pings to the writer task with high priority.
        let stats_r = Arc::clone(&stats);
        let ctrl_tx_r = ctrl_tx.clone();
        tokio::spawn(async move {
            while let Some(item) = ws_stream.next().await {
                match item {
                    Ok(Message::Binary(data)) => {
                        stats_r.frames_rx.fetch_add(1, Ordering::Relaxed);
                        if !data.is_empty() && read_tx.send(data).await.is_err() {
                            break;
                        }
                    }
                    Ok(Message::Text(text)) => {
                        stats_r.frames_rx.fetch_add(1, Ordering::Relaxed);
                        let data = Bytes::from(text);
                        if !data.is_empty() && read_tx.send(data).await.is_err() {
                            break;
                        }
                    }
                    Ok(Message::Ping(payload)) => {
                        stats_r.pings_received.fetch_add(1, Ordering::Relaxed);
                        let _ = ctrl_tx_r.send(WsCtrl::Pong(payload)).await;
                    }
                    Ok(Message::Pong(_)) => {
                        stats_r.pongs_received.fetch_add(1, Ordering::Relaxed);
                    }
                    Ok(Message::Close(_)) => {
                        let _ = ctrl_tx_r.try_send(WsCtrl::Close);
                        break;
                    }
                    Ok(Message::Frame(_)) => {}
                    Err(e) => {
                        debug!("ws reader terminated: {e}");
                        break;
                    }
                }
            }
        });

        // Writer task: chunks payloads into <= max_frame_bytes binary frames,
        // prioritizes Pong replies, batches feed() before flush(), and emits
        // periodic RFC 6455 Ping keepalives.
        let stats_w = Arc::clone(&stats);
        tokio::spawn(async move {
            let mut ping_seq: u64 = 0;
            let mut ticker = ping_interval
                .filter(|d| !d.is_zero())
                .map(tokio::time::interval);
            if let Some(ref mut t) = ticker {
                t.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                // Consume immediate first tick so first ping waits one full interval.
                t.tick().await;
            }

            loop {
                tokio::select! {
                    biased;
                    ctrl = ctrl_rx.recv() => {
                        match ctrl {
                            Some(WsCtrl::Pong(payload)) => {
                                if ws_sink.send(Message::Pong(payload)).await.is_err() {
                                    break;
                                }
                            }
                            Some(WsCtrl::Close) => {
                                let _ = ws_sink.send(Message::Close(None)).await;
                                break;
                            }
                            None => {}
                        }
                    }
                    _ = async {
                        if let Some(ref mut t) = ticker {
                            t.tick().await;
                        } else {
                            std::future::pending::<()>().await;
                        }
                    } => {
                        ping_seq = ping_seq.wrapping_add(1);
                        stats_w.pings_sent.fetch_add(1, Ordering::Relaxed);
                        if ws_sink
                            .send(Message::Ping(Bytes::copy_from_slice(&ping_seq.to_be_bytes())))
                            .await
                            .is_err()
                        {
                            break;
                        }
                    }
                    maybe_chunk = write_rx.recv() => {
                        let Some(first) = maybe_chunk else {
                            let _ = ws_sink.send(Message::Close(None)).await;
                            break;
                        };
                        if !feed_chunked(&mut ws_sink, first, max_frame, &stats_w).await {
                            break;
                        }
                        // Coalesce up to 4 already-queued chunks before flushing to amortize syscalls.
                        for _ in 0..4 {
                            match write_rx.try_recv() {
                                Ok(next_chunk) => {
                                    if !feed_chunked(&mut ws_sink, next_chunk, max_frame, &stats_w).await {
                                        return;
                                    }
                                }
                                Err(_) => break,
                            }
                        }
                        if ws_sink.flush().await.is_err() {
                            break;
                        }
                    }
                }
            }
        });

        Self {
            read_rx,
            read_buf: Bytes::new(),
            write_tx: PollSender::new(write_tx),
            max_frame_bytes: max_frame,
            stats,
            shutdown_sent: false,
        }
    }

    pub fn stats(&self) -> Arc<WsStreamStats> {
        Arc::clone(&self.stats)
    }
}

async fn feed_chunked<S>(
    ws_sink: &mut futures::stream::SplitSink<WebSocketStream<S>, Message>,
    mut chunk: Bytes,
    max_frame: usize,
    stats: &WsStreamStats,
) -> bool
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    while !chunk.is_empty() {
        let take = chunk.len().min(max_frame);
        let piece = chunk.split_to(take);
        stats.record_tx_frame(piece.len());
        if ws_sink.feed(Message::Binary(piece)).await.is_err() {
            return false;
        }
    }
    true
}

impl AsyncRead for WsByteStream {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        if self.read_buf.is_empty() {
            match self.read_rx.poll_recv(cx) {
                Poll::Ready(Some(chunk)) => self.read_buf = chunk,
                Poll::Ready(None) => return Poll::Ready(Ok(())),
                Poll::Pending => return Poll::Pending,
            }
        }
        let n = buf.remaining().min(self.read_buf.len());
        let slice = self.read_buf.split_to(n);
        buf.put_slice(&slice);
        Poll::Ready(Ok(()))
    }
}

impl AsyncWrite for WsByteStream {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        if buf.is_empty() {
            return Poll::Ready(Ok(0));
        }
        if self.shutdown_sent {
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "ws stream already shut down",
            )));
        }
        match self.write_tx.poll_reserve(cx) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(Err(_)) => Poll::Ready(Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "ws writer closed",
            ))),
            Poll::Ready(Ok(())) => {
                let take = buf.len().min(self.max_frame_bytes);
                let chunk = Bytes::copy_from_slice(&buf[..take]);
                match self.write_tx.send_item(chunk) {
                    Ok(()) => Poll::Ready(Ok(take)),
                    Err(_) => Poll::Ready(Err(io::Error::new(
                        io::ErrorKind::BrokenPipe,
                        "ws writer closed",
                    ))),
                }
            }
        }
    }

    fn poll_flush(self: Pin<&mut Self>, _cx: &mut TaskContext<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, _cx: &mut TaskContext<'_>) -> Poll<io::Result<()>> {
        if !self.shutdown_sent {
            self.shutdown_sent = true;
            self.write_tx.close();
        }
        Poll::Ready(Ok(()))
    }
}

/// Dial an upstream WebSocket / WS-over-HTTPS endpoint and return a [`WsByteStream`].
pub async fn connect_ws_stream(cfg: &WsClientConfig) -> Result<WsByteStream> {
    let mut url_str = cfg.url.clone();
    let mut cookie_val = cfg.cookie.clone();
    if let Some(ref cookie_path) = cfg.cookie_file {
        let (file_base_url, file_cookie) = read_cookie_file(cookie_path)?;
        if cookie_val.is_none() {
            cookie_val = Some(file_cookie);
        }
        if url_str.trim().is_empty() {
            if let Some(base) = file_base_url {
                url_str = base;
            }
        }
    }

    let full_url = build_ws_url(&url_str, cfg.target.as_deref())?;
    let mut req = full_url
        .as_str()
        .into_client_request()
        .with_context(|| format!("build WebSocket upgrade request for {full_url:?}"))?;

    if let Some(ref cookie) = cookie_val {
        let trimmed = cookie.trim();
        if !trimmed.is_empty() {
            let hv = HeaderValue::from_str(trimmed)
                .context("invalid Cookie header value")?;
            req.headers_mut().insert("Cookie", hv);
        }
    }

    let token_val = if let Some(ref path) = cfg.auth_token_file {
        Some(read_token_file(path)?)
    } else if let Some(ref raw) = cfg.auth_token {
        if raw.trim().is_empty() {
            None
        } else {
            Some(validate_header_token(raw, "ws_auth_token")?)
        }
    } else {
        None
    };

    if let Some(tok) = token_val {
        let hv = HeaderValue::from_str(&format!("Bearer {tok}"))
            .context("invalid Authorization header value")?;
        req.headers_mut().insert("Authorization", hv);
    }

    let is_wss = full_url.starts_with("wss://");
    let connector = if is_wss {
        let tls_cfg = build_ws_rustls_client_config(cfg.ca_path.as_deref())?;
        Some(Connector::Rustls(tls_cfg))
    } else {
        Some(Connector::Plain)
    };

    let connect_fut = tokio_tungstenite::connect_async_tls_with_config(
        req,
        Some(ws_protocol_config()),
        true, // disable_nagle (TCP_NODELAY)
        connector,
    );

    let (ws_stream, _resp) = match tokio::time::timeout(cfg.connect_timeout, connect_fut).await {
        Ok(Ok(pair)) => pair,
        Ok(Err(tokio_tungstenite::tungstenite::Error::Http(resp))) => {
            let status = resp.status().as_u16();
            let reason = resp
                .status()
                .canonical_reason()
                .unwrap_or("Rejected")
                .to_string();
            return Err(anyhow::Error::new(WsHandshakeRefusedError {
                status,
                message: reason,
            }));
        }
        Ok(Err(err)) => {
            return Err(err).with_context(|| format!("WebSocket connect to {full_url} failed"));
        }
        Err(_) => {
            bail!("WebSocket connect timeout dialing {full_url}");
        }
    };

    Ok(WsByteStream::from_ws(
        ws_stream,
        cfg.max_frame_bytes,
        cfg.ping_interval,
    ))
}

/// Accept an incoming WebSocket connection on an already-accepted `TcpStream`,
/// enforcing Bearer/Cookie authentication (401) and hot-reloaded allow-file (403).
pub async fn accept_ws_stream(
    tcp: TcpStream,
    auth: &WsServerAuthConfig,
    max_frame_bytes: usize,
    ping_interval: Option<Duration>,
) -> Result<(WsByteStream, Option<String>)> {
    let auth_c = auth.clone();
    let mut extracted_target: Option<String> = None;

    let callback = |req: &Request, resp: Response| -> std::result::Result<Response, ErrorResponse> {
        let uri_str = req.uri().to_string();
        let auth_hdr = req
            .headers()
            .get("authorization")
            .and_then(|v| v.to_str().ok());
        let cookie_hdr = req.headers().get("cookie").and_then(|v| v.to_str().ok());

        match auth_c.validate_upgrade(&uri_str, auth_hdr, cookie_hdr) {
            Ok(target) => {
                extracted_target = target;
                Ok(resp)
            }
            Err((status, msg)) => {
                let mut err_resp = ErrorResponse::new(Some(format!("{msg}\n")));
                *err_resp.status_mut() = status;
                Err(err_resp)
            }
        }
    };

    let ws = tokio_tungstenite::accept_hdr_async_with_config(
        tcp,
        callback,
        Some(ws_protocol_config()),
    )
    .await
    .context("accept WebSocket upgrade")?;

    Ok((
        WsByteStream::from_ws(ws, max_frame_bytes, ping_interval),
        extracted_target,
    ))
}

// ---------------------------------------------------------------------------
// High-throughput Rust WS -> TCP Relay (`yeto-fabric ws-relay`), wire-compatible
// with legacy `relay.mjs` + dynamic allow-file hot-reload + 401/403/502 errors.
// ---------------------------------------------------------------------------

/// Configuration for `yeto-fabric ws-relay`.
#[derive(Clone, Debug)]
pub struct WsRelayConfig {
    pub listen_addr: SocketAddr,
    pub allow_file: PathBuf,
    pub auth_token: Option<String>,
    pub auth_token_file: Option<PathBuf>,
    pub required_cookie: Option<String>,
    pub max_frame_bytes: usize,
    pub ping_interval: Option<Duration>,
    pub connect_timeout: Duration,
    pub tcp_notsent_lowat: u32,
}

impl WsRelayConfig {
    pub fn with_defaults(listen_addr: SocketAddr, allow_file: PathBuf) -> Self {
        Self {
            listen_addr,
            allow_file,
            auth_token: None,
            auth_token_file: None,
            required_cookie: None,
            max_frame_bytes: DEFAULT_WS_FRAME_BYTES,
            ping_interval: Some(DEFAULT_WS_PING_INTERVAL),
            connect_timeout: Duration::from_secs(15),
            tcp_notsent_lowat: BULK_TCP_NOTSENT_LOWAT,
        }
    }
}

/// Running handle for `yeto-fabric ws-relay`.
pub struct RunningWsRelay {
    pub listen_addr: SocketAddr,
    shutdown_tx: watch::Sender<bool>,
    task: tokio::task::JoinHandle<()>,
}

impl RunningWsRelay {
    pub async fn start(cfg: WsRelayConfig) -> Result<Self> {
        let listener = TcpListener::bind(cfg.listen_addr)
            .await
            .with_context(|| format!("bind ws-relay on {}", cfg.listen_addr))?;
        let listen_addr = listener.local_addr()?;
        info!(
            listen = %listen_addr,
            allow_file = %cfg.allow_file.display(),
            "yeto-fabric ws-relay listening"
        );

        let (shutdown_tx, mut shutdown_rx) = watch::channel(false);
        let cfg = Arc::new(cfg);

        let task = tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = shutdown_rx.changed() => {
                        if *shutdown_rx.borrow() {
                            break;
                        }
                    }
                    accepted = listener.accept() => {
                        let (tcp, peer) = match accepted {
                            Ok(pair) => pair,
                            Err(e) => {
                                warn!("ws-relay accept error: {e}");
                                continue;
                            }
                        };
                        let cfg_c = Arc::clone(&cfg);
                        tokio::spawn(async move {
                            if let Err(e) = handle_ws_relay_conn(tcp, cfg_c).await {
                                debug!(peer = %peer, "ws-relay connection closed: {e:#}");
                            }
                        });
                    }
                }
            }
        });

        Ok(Self {
            listen_addr,
            shutdown_tx,
            task,
        })
    }

    pub async fn shutdown(self) {
        let _ = self.shutdown_tx.send(true);
        let _ = tokio::time::timeout(Duration::from_secs(2), self.task).await;
    }
}

struct PrefixedStream {
    prefix: Cursor<Vec<u8>>,
    inner: TcpStream,
}

impl AsyncRead for PrefixedStream {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let pos = self.prefix.position() as usize;
        let data = self.prefix.get_ref();
        if pos < data.len() {
            let take = (data.len() - pos).min(buf.remaining());
            buf.put_slice(&data[pos..pos + take]);
            self.prefix.set_position((pos + take) as u64);
            return Poll::Ready(Ok(()));
        }
        Pin::new(&mut self.inner).poll_read(cx, buf)
    }
}

impl AsyncWrite for PrefixedStream {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write(cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
}

async fn write_http_error(tcp: &mut TcpStream, status: StatusCode, body: &str) {
    let reason = status.canonical_reason().unwrap_or("Error");
    let resp = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        status.as_u16(),
        reason,
        body.len(),
        body
    );
    let _ = tcp.write_all(resp.as_bytes()).await;
    let _ = tcp.shutdown().await;
}

async fn handle_ws_relay_conn(mut tcp: TcpStream, cfg: Arc<WsRelayConfig>) -> Result<()> {
    configure_tcp_socket(
        &tcp,
        &TcpSocketConfig {
            notsent_lowat: cfg.tcp_notsent_lowat,
            ..TcpSocketConfig::default()
        },
    );

    // Read HTTP request header (bounded to MAX_WS_HANDSHAKE_HEADER_BYTES).
    let mut raw = BytesMut::with_capacity(2048);
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
        if raw.len() >= MAX_WS_HANDSHAKE_HEADER_BYTES {
            write_http_error(&mut tcp, StatusCode::REQUEST_HEADER_FIELDS_TOO_LARGE, "header too large\n").await;
            return Ok(());
        }
        let n = tokio::time::timeout(Duration::from_secs(15), tcp.read(&mut tmp))
            .await
            .context("ws-relay header read timeout")?
            .context("ws-relay header read failed")?;
        if n == 0 {
            return Ok(());
        }
        raw.extend_from_slice(&tmp[..n]);
    };

    let head_str = std::str::from_utf8(&raw[..header_end]).unwrap_or("");
    let mut lines = head_str.split("\r\n");
    let req_line = lines.next().unwrap_or("");
    let uri = req_line.split_whitespace().nth(1).unwrap_or("");

    let mut is_upgrade = false;
    let mut auth_hdr: Option<String> = None;
    let mut cookie_hdr: Option<String> = None;
    for line in lines {
        if line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let val = v.trim();
            if kl == "upgrade" && val.eq_ignore_ascii_case("websocket") {
                is_upgrade = true;
            } else if kl == "authorization" {
                auth_hdr = Some(val.to_string());
            } else if kl == "cookie" {
                cookie_hdr = Some(val.to_string());
            }
        }
    }

    if !is_upgrade {
        let body = "yeto-fabric-ws-relay\n";
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let _ = tcp.write_all(resp.as_bytes()).await;
        let _ = tcp.shutdown().await;
        return Ok(());
    }

    let auth = WsServerAuthConfig {
        allow_file: Some(cfg.allow_file.clone()),
        auth_token: cfg.auth_token.clone(),
        auth_token_file: cfg.auth_token_file.clone(),
        required_cookie: cfg.required_cookie.clone(),
        require_host_port_target: true,
    };

    let target = match auth.validate_upgrade(uri, auth_hdr.as_deref(), cookie_hdr.as_deref()) {
        Ok(Some(t)) => t,
        Ok(None) => {
            write_http_error(&mut tcp, StatusCode::FORBIDDEN, "missing target\n").await;
            return Ok(());
        }
        Err((status, msg)) => {
            write_http_error(&mut tcp, status, &format!("{msg}\n")).await;
            return Ok(());
        }
    };

    // Dial target TCP BEFORE sending HTTP 101 so unreachable targets receive 502 Bad Gateway.
    let mut target_tcp = match tokio::time::timeout(cfg.connect_timeout, TcpStream::connect(&target)).await {
        Ok(Ok(s)) => s,
        Ok(Err(e)) => {
            debug!(target = %target, "ws-relay target TCP dial failed: {e}");
            write_http_error(&mut tcp, StatusCode::BAD_GATEWAY, "target dial failed\n").await;
            return Ok(());
        }
        Err(_) => {
            write_http_error(&mut tcp, StatusCode::BAD_GATEWAY, "target dial timeout\n").await;
            return Ok(());
        }
    };
    configure_tcp_socket(
        &target_tcp,
        &TcpSocketConfig {
            notsent_lowat: cfg.tcp_notsent_lowat,
            ..TcpSocketConfig::default()
        },
    );

    let prefixed = PrefixedStream {
        prefix: Cursor::new(raw.to_vec()),
        inner: tcp,
    };
    let ws = tokio_tungstenite::accept_async_with_config(prefixed, Some(ws_protocol_config()))
        .await
        .context("complete ws-relay RFC 6455 handshake")?;
    let mut ws_stream = WsByteStream::from_ws(ws, cfg.max_frame_bytes, cfg.ping_interval);

    let _ = tokio::io::copy_bidirectional_with_sizes(
        &mut ws_stream,
        &mut target_tcp,
        DEFAULT_COPY_BUF_BYTES,
        DEFAULT_COPY_BUF_BYTES,
    )
    .await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn url_normalization_and_target_query() {
        assert_eq!(
            build_ws_url("https://gw.example/user/x/port/8791", Some("192.0.2.7:22")).unwrap(),
            "wss://gw.example/user/x/port/8791/?target=192.0.2.7:22"
        );
        assert_eq!(
            build_ws_url("wss://relay.example/yeto/", Some("192.0.2.7:22")).unwrap(),
            "wss://relay.example/yeto/?target=192.0.2.7:22"
        );
        assert_eq!(
            build_ws_url("http://127.0.0.1:8791", Some("127.0.0.1:22")).unwrap(),
            "ws://127.0.0.1:8791/?target=127.0.0.1:22"
        );
        assert_eq!(
            build_ws_url("127.0.0.1:8443", None).unwrap(),
            "ws://127.0.0.1:8443"
        );
    }

    #[test]
    fn target_validation_and_query_parsing() {
        assert!(is_valid_host_port_target("192.0.2.7:22"));
        assert!(is_valid_host_port_target("node-1.internal:8791"));
        assert!(!is_valid_host_port_target("192.0.2.7:0"));
        assert!(!is_valid_host_port_target("192.0.2.7:99999"));
        assert!(!is_valid_host_port_target("bad host:22"));
        assert!(!is_valid_host_port_target("192.0.2.7"));
        assert_eq!(
            extract_query_param("/relay/?target=192.0.2.7%3A22&foo=bar", "target").as_deref(),
            Some("192.0.2.7:22")
        );
    }

    #[test]
    fn outer_transport_parse() {
        assert_eq!(OuterTransport::parse("tcp").unwrap(), OuterTransport::Tcp);
        assert_eq!(OuterTransport::parse("ws").unwrap(), OuterTransport::Ws);
        assert!(OuterTransport::parse("quic").is_err());
    }
}
