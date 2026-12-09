//! CLI entry point for the single-binary `yeto-fabric` multiplexed reverse
//! tunnel (`gateway`, `agent`, `proxy`, `bench`).

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use tracing::info;

use yeto_net_common::socket::{BULK_TCP_NOTSENT_LOWAT, CONTROL_TCP_NOTSENT_LOWAT};
use yeto_net_common::tls::TlsMaterialPaths;

use yeto_fabric::agent::{AgentConfig, RunningAgent};
use yeto_fabric::bench::{run_bench, BenchConfig};
use yeto_fabric::channel::ChannelClass;
use yeto_fabric::gateway::{GatewayConfig, RunningGateway, StaticForward};
use yeto_fabric::protocol::ServiceSpec;
use yeto_fabric::proxy::{run_proxy, BridgeEndpoint, ProxyConfig};
use yeto_fabric::transport::{DEFAULT_MAX_CONN_RECEIVE_WINDOW, DEFAULT_MAX_STREAMS_PER_CONN};

#[derive(Parser, Debug)]
#[command(
    name = "yeto-fabric",
    about = "Outbound-only TLS 1.3 mTLS multiplexed reverse tunnel and stream fabric"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Run the stateless rendezvous gateway accepting outbound mTLS agents.
    Gateway {
        #[arg(long, default_value = "127.0.0.1:8443")]
        listen: SocketAddr,
        #[arg(long)]
        tls_ca: PathBuf,
        #[arg(long)]
        tls_cert: PathBuf,
        #[arg(long)]
        tls_key: PathBuf,
        #[arg(long)]
        run_id: Option<String>,
        #[arg(long)]
        bridge_unix: Option<PathBuf>,
        #[arg(long)]
        bridge_tcp: Option<SocketAddr>,
        #[arg(long)]
        http_forward: Option<SocketAddr>,
        /// Static local port forward: 127.0.0.1:PORT=node_id/service[:control|bulk][:http]
        #[arg(long = "forward")]
        forwards: Vec<String>,
        #[arg(long)]
        admin_listen: Option<SocketAddr>,
        #[arg(long, default_value_t = CONTROL_TCP_NOTSENT_LOWAT)]
        control_notsent_lowat: u32,
        #[arg(long, default_value_t = BULK_TCP_NOTSENT_LOWAT)]
        bulk_notsent_lowat: u32,
        #[arg(long, default_value_t = 300)]
        drain_timeout_s: u64,
        #[arg(long, default_value_t = DEFAULT_MAX_STREAMS_PER_CONN)]
        max_streams_per_conn: usize,
        #[arg(long, default_value_t = DEFAULT_MAX_CONN_RECEIVE_WINDOW)]
        max_conn_receive_window: usize,
    },

    /// Run the outbound-only compute node agent (0 inbound ports).
    Agent {
        #[arg(long)]
        gateway: String,
        #[arg(long, default_value = "localhost")]
        server_name: String,
        #[arg(long)]
        tls_ca: PathBuf,
        #[arg(long)]
        tls_cert: PathBuf,
        #[arg(long)]
        tls_key: PathBuf,
        #[arg(long)]
        run_id: String,
        #[arg(long)]
        node_id: String,
        /// Allowlisted local service: name=host:port[:control|bulk]
        #[arg(long = "service")]
        services: Vec<String>,
        #[arg(long, default_value_t = 2)]
        control_conns: usize,
        #[arg(long, default_value_t = 4)]
        bulk_conns: usize,
        #[arg(long, default_value_t = CONTROL_TCP_NOTSENT_LOWAT)]
        control_notsent_lowat: u32,
        #[arg(long, default_value_t = BULK_TCP_NOTSENT_LOWAT)]
        bulk_notsent_lowat: u32,
        #[arg(long)]
        admin_listen: Option<SocketAddr>,
        #[arg(long, default_value_t = 300)]
        drain_timeout_s: u64,
        #[arg(long, default_value_t = 200)]
        reconnect_base_ms: u64,
        #[arg(long, default_value_t = 15_000)]
        reconnect_max_ms: u64,
        #[arg(long, default_value_t = DEFAULT_MAX_STREAMS_PER_CONN)]
        max_streams_per_conn: usize,
        #[arg(long, default_value_t = DEFAULT_MAX_CONN_RECEIVE_WINDOW)]
        max_conn_receive_window: usize,
    },

    /// Local SSH ProxyCommand (--stdio) or local TCP/HTTP port forwarder (--listen).
    Proxy {
        #[arg(long)]
        bridge_unix: Option<PathBuf>,
        #[arg(long)]
        bridge_tcp: Option<SocketAddr>,
        #[arg(long)]
        node_id: String,
        #[arg(long)]
        service: String,
        #[arg(long, default_value = "bulk")]
        class: String,
        /// Optional metadata key=value pairs forwarded in StreamOpenHeader.
        #[arg(long = "meta")]
        metadata: Vec<String>,
        #[arg(long, default_value_t = false)]
        stdio: bool,
        #[arg(long)]
        listen: Option<SocketAddr>,
        #[arg(long, default_value_t = false)]
        http: bool,
        #[arg(long, default_value_t = 15)]
        connect_timeout_s: u64,
    },

    /// Self-contained mTLS + Yamux loopback throughput benchmark.
    Bench {
        #[arg(long, default_value_t = 256 * 1024 * 1024)]
        bytes: u64,
        #[arg(long, default_value_t = 4)]
        streams: usize,
        #[arg(long, default_value_t = 4)]
        bulk_conns: usize,
        #[arg(long, default_value_t = 2)]
        control_conns: usize,
        #[arg(long, default_value_t = 256 * 1024)]
        chunk_bytes: usize,
        #[arg(long, default_value_t = true)]
        check_control_rtt: bool,
        #[arg(long)]
        min_mb_s: Option<f64>,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

async fn wait_for_termination_or_drain(mut drain_rx: tokio::sync::watch::Receiver<bool>) {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let mut sigterm = signal(SignalKind::terminate()).ok();
        let mut sigint = signal(SignalKind::interrupt()).ok();
        tokio::select! {
            _ = async {
                if let Some(ref mut s) = sigterm {
                    s.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => {
                info!("received SIGTERM; starting graceful drain");
            }
            _ = async {
                if let Some(ref mut s) = sigint {
                    s.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => {
                info!("received SIGINT; starting graceful drain");
            }
            _ = async {
                while !*drain_rx.borrow() {
                    if drain_rx.changed().await.is_err() {
                        break;
                    }
                }
            } => {
                info!("received /drain request; starting graceful drain");
            }
        }
    }
    #[cfg(not(unix))]
    {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                info!("received Ctrl-C; starting graceful drain");
            }
            _ = async {
                while !*drain_rx.borrow() {
                    if drain_rx.changed().await.is_err() {
                        break;
                    }
                }
            } => {
                info!("received /drain request; starting graceful drain");
            }
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();
    match cli.command {
        Command::Gateway {
            listen,
            tls_ca,
            tls_cert,
            tls_key,
            run_id,
            bridge_unix,
            bridge_tcp,
            http_forward,
            forwards,
            admin_listen,
            control_notsent_lowat,
            bulk_notsent_lowat,
            drain_timeout_s,
            max_streams_per_conn,
            max_conn_receive_window,
        } => {
            let mut static_forwards = Vec::with_capacity(forwards.len());
            for raw in forwards {
                static_forwards.push(StaticForward::parse_cli(&raw)?);
            }
            let cfg = GatewayConfig {
                listen_addr: listen,
                tls: TlsMaterialPaths {
                    ca_path: tls_ca,
                    cert_path: tls_cert,
                    key_path: tls_key,
                    expected_run_id: run_id,
                },
                bridge_unix_path: bridge_unix,
                bridge_tcp_addr: bridge_tcp,
                http_forward_addr: http_forward,
                static_forwards,
                admin_addr: admin_listen,
                control_notsent_lowat,
                bulk_notsent_lowat,
                drain_timeout: Duration::from_secs(drain_timeout_s),
                max_streams_per_conn,
                max_conn_receive_window,
            };
            let gw = RunningGateway::start(cfg).await?;
            let drain_rx = gw.subscribe_drain();
            wait_for_termination_or_drain(drain_rx).await;
            let clean = gw.graceful_shutdown().await;
            if !clean {
                info!("gateway exited after drain timeout");
            }
            Ok(())
        }

        Command::Agent {
            gateway,
            server_name,
            tls_ca,
            tls_cert,
            tls_key,
            run_id,
            node_id,
            services,
            control_conns,
            bulk_conns,
            control_notsent_lowat,
            bulk_notsent_lowat,
            admin_listen,
            drain_timeout_s,
            reconnect_base_ms,
            reconnect_max_ms,
            max_streams_per_conn,
            max_conn_receive_window,
        } => {
            let mut parsed_services = Vec::with_capacity(services.len());
            for raw in services {
                parsed_services.push(ServiceSpec::parse_cli(&raw)?);
            }
            let cfg = AgentConfig {
                gateway_addr: gateway,
                server_name,
                tls: TlsMaterialPaths {
                    ca_path: tls_ca,
                    cert_path: tls_cert,
                    key_path: tls_key,
                    expected_run_id: Some(run_id.clone()),
                },
                node_id,
                run_id,
                services: parsed_services,
                control_conns,
                bulk_conns,
                control_notsent_lowat,
                bulk_notsent_lowat,
                admin_addr: admin_listen,
                drain_timeout: Duration::from_secs(drain_timeout_s),
                reconnect_base_delay: Duration::from_millis(reconnect_base_ms),
                reconnect_max_delay: Duration::from_millis(reconnect_max_ms),
                max_streams_per_conn,
                max_conn_receive_window,
            };
            let agent = RunningAgent::start(cfg).await?;
            let drain_rx = agent.subscribe_drain();
            wait_for_termination_or_drain(drain_rx).await;
            agent.graceful_shutdown().await;
            Ok(())
        }

        Command::Proxy {
            bridge_unix,
            bridge_tcp,
            node_id,
            service,
            class,
            metadata,
            stdio,
            listen,
            http,
            connect_timeout_s,
        } => {
            let bridge = match (bridge_unix, bridge_tcp) {
                (Some(p), None) => BridgeEndpoint::Unix(p),
                (None, Some(a)) => BridgeEndpoint::Tcp(a),
                _ => bail!("proxy requires exactly one of --bridge-unix or --bridge-tcp"),
            };
            let channel_class = ChannelClass::parse(&class)?;
            let mut meta_map = BTreeMap::new();
            for kv in metadata {
                let (k, v) = kv
                    .split_once('=')
                    .with_context(|| format!("invalid --meta {kv:?}: expected key=value"))?;
                meta_map.insert(k.to_string(), v.to_string());
            }
            let cfg = ProxyConfig {
                bridge,
                node_id,
                service,
                class: channel_class,
                metadata: meta_map,
                stdio,
                listen_addr: listen,
                http_mode: http,
                connect_timeout: Duration::from_secs(connect_timeout_s),
            };
            run_proxy(cfg).await
        }

        Command::Bench {
            bytes,
            streams,
            bulk_conns,
            control_conns,
            chunk_bytes,
            check_control_rtt,
            min_mb_s,
            json,
        } => {
            let report = run_bench(BenchConfig {
                total_bytes: bytes,
                streams,
                bulk_conns,
                control_conns,
                chunk_bytes,
                check_control_rtt,
                min_mb_s,
                json_output: json,
            })
            .await?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "yeto-fabric bench: {} bytes across {} streams ({} bulk conns) in {:.3}s => {:.2} MB/s ({:.2} MiB/s)",
                    report.total_bytes,
                    report.streams,
                    report.bulk_conns,
                    report.elapsed_s,
                    report.throughput_mb_s,
                    report.throughput_mib_s,
                );
                if let (Some(p50), Some(max)) = (report.control_rtt_p50_ms, report.control_rtt_max_ms) {
                    println!(
                        "control pool isolation: {} probes, p50={:.3} ms, max={:.3} ms",
                        report.control_probes, p50, max
                    );
                }
            }
            Ok(())
        }
    }
}
