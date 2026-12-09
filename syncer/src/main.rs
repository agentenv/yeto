mod contribution;
mod fold;
mod hmac;
mod shard;
#[cfg(test)]
mod head_memory;
mod local_init;
mod iso_worker;
mod membership;
mod recovery;
mod resend;
mod merge;
mod par;
mod dispense;
mod dispense_service;
mod member_retire;
mod members;
mod downlink;
mod eval_checkpoint;
mod outbound;
mod protocol;
mod sample_relay;
mod server;
mod sha256;
mod shutdown;
mod state;
mod subscriber;
mod tls;
mod work_contract;

use clap::Parser;

/// Yeto syncer: pull-driven fragment merging (weighted RDA/Avg)
/// with an SGD+Nesterov outer optimizer. See docs/PROTOCOL.md.
#[derive(Parser)]
#[command(version)]
struct Args {
    /// TCP port to listen on.
    #[arg(long, default_value_t = 29400)]
    port: u16,
    /// Number of learners (M). Training starts when all M are connected; with
    /// membership options it starts once the launch quorum is connected.
    #[arg(long)]
    learners: u32,
    /// Minimum quorum of learners per outer step (K).
    #[arg(long, default_value_t = 1)]
    quorum: u32,
    /// Upper bound on the post-quorum grace window, in milliseconds. The
    /// actual wait adapts per round to the learners' compute slack.
    #[arg(long, default_value_t = 1000)]
    grace_ms: u64,
    /// Safety margin on the computed grace slack (γ < 1).
    #[arg(long, default_value_t = 0.8)]
    grace_gamma: f64,
    /// Compute-overlap budget for the grace window, in learner inner steps (τ).
    #[arg(long, default_value_t = 2.0)]
    grace_tau: f64,
    /// Lower bound on the grace window, in milliseconds (still capped by
    /// --grace-ms). 0 = off.
    #[arg(long, default_value_t = 0)]
    grace_min_ms: u64,
    /// Grace floor from measured arrival gaps: the window is at least this
    /// quantile (0..1] of the recent gaps between a round's first push and
    /// each later push of it, late pushes included. Still capped by
    /// --grace-ms. 0 = off.
    #[arg(long, default_value_t = 0.0)]
    grace_arrival_quantile: f64,
    /// Terminal grace, in milliseconds: the last round of each fragment
    /// waits up to this long for every expected island (not capped by
    /// --grace-ms), so a late delta of a last round still reaches the final
    /// parameters. 0 = off.
    #[arg(long, default_value_t = 0)]
    terminal_grace_ms: u64,
    /// Fragment rounds in flight at once (two by default, matching the
    /// default --grace-tau 2); 1 = serial rounds. Clamped to the fragment count.
    #[arg(long, default_value_t = 2)]
    pipeline: u32,
    /// Lower bound on time between consecutive round launches, in ms. WAN
    /// latency spaces merges naturally; on LAN/localhost this emulates the
    /// sync interval H the outer optimizer is tuned for. 0 = unthrottled.
    #[arg(long, default_value_t = 0)]
    min_round_interval_ms: u64,
    /// Target sync interval H (inner steps per fragment between merges):
    /// the launch floor adapts to the measured learner step time
    /// (H·ξ_step/P). Never binds where WAN round latency already exceeds
    /// it. 0 disables. Default 24; measured to
    /// match synchronous training where H≈2 costs ~+9%.
    #[arg(long, default_value_t = 24.0)]
    sync_interval_steps: f64,
    /// Pre-merge learner-delta correction: "heloco" or "none".
    #[arg(long, default_value = "heloco")]
    delta_correction: String,
    /// Threads for the merge and outer optimizer step (results are
    /// bit-identical for any value). Unset: $YETO_SYNCER_MERGE_THREADS;
    /// 0 or neither: available cores, capped at 32.
    #[arg(long)]
    merge_threads: Option<usize>,
    /// Give up waiting for quorum after this long.
    #[arg(long, default_value_t = 900)]
    quorum_timeout_s: u64,
    /// Give up waiting for final learner ACKs after this long. When omitted,
    /// inherit --quorum-timeout-s for backward compatibility.
    #[arg(long)]
    final_ack_timeout_s: Option<u64>,
    /// Close an accepted connection that sends no complete first frame
    /// within this many seconds (half-open peers, scanners, stuck clients).
    #[arg(long, default_value_t = server::DEFAULT_FIRST_FRAME_TIMEOUT_S)]
    first_frame_timeout_s: u64,
    /// Total number of outer steps T (each syncs one fragment).
    #[arg(long)]
    total_steps: u64,
    /// Opt into strict dense-policy sweeps of exactly P fragments per logical
    /// local optimizer step.  The decoded layout must contain exactly P
    /// fragments; total_steps remains the number of fragment merges.
    #[arg(long)]
    policy_sweep_fragments: Option<u32>,
    /// Outer learning rate.
    #[arg(long, default_value_t = 0.7)]
    outer_lr: f32,
    /// Outer Nesterov momentum.
    #[arg(long, default_value_t = 0.9)]
    outer_momentum: f32,
    /// Delayed Nesterov outer optimizer: apply the outer gradient every
    /// step, but update the
    /// momentum only every N steps with the mean of the N gradients.
    /// Unset or 1 = plain Nesterov.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    outer_delayed_nesterov_period: Option<u32>,
    /// Iso spectrum-flattening implementation: the scalar reference kernel,
    /// or a persistent exact f32 Torch SVD worker.
    #[arg(long, default_value = "scalar")]
    iso_backend: String,
    /// Python executable used by --iso-backend=torch-svd.
    #[arg(long, default_value = "python3")]
    iso_worker_python: std::path::PathBuf,
    /// Torch device used by --iso-backend=torch-svd.
    #[arg(long, default_value = "cuda:0")]
    iso_worker_device: String,
    /// Explicit comma-separated Torch devices, one persistent worker per
    /// device. Overrides --iso-worker-device when non-empty.
    #[arg(long, value_delimiter = ',')]
    iso_worker_devices: Vec<String>,
    /// Maximum complete matrices waiting to enter the SVD workers.
    #[arg(long, default_value_t = 16)]
    iso_worker_queue_capacity: usize,
    /// Optional path to dump the final global parameters (flat f32 binary).
    #[arg(long)]
    final_state: Option<std::path::PathBuf>,
    /// Consistent-snapshot file (params, momentum, versions, ledger).
    #[arg(long)]
    checkpoint_path: Option<std::path::PathBuf>,
    /// Write the snapshot every N outer steps (0 disables).
    #[arg(long, default_value_t = 8)]
    checkpoint_every: u64,
    /// Also write the cut at these global steps (the `step=` of the "outer
    /// step" log; comma-separated, strictly increasing, below --total-steps)
    /// to `<checkpoint-path>.step-<t>`, on a background thread while rounds
    /// keep merging. --resume never reads these files.
    #[arg(long, value_delimiter = ',')]
    checkpoint_at_steps: Vec<u64>,
    /// Write the --checkpoint-every checkpoints on a background thread while
    /// rounds keep merging, instead of stopping the scheduler for the whole
    /// write (a 120B state is ~1 TB; minutes per checkpoint). A crash during
    /// the write resumes from the previous checkpoint. Per-round checkpoints
    /// (--checkpoint-every 1) and policy sweeps are unaffected. Memory: the
    /// writer holds the snapshot, so a fragment committed before the writer
    /// reached it is copied once; in the worst case (every fragment commits
    /// during the write) host memory peaks at about twice params + momentum.
    #[arg(long)]
    background_checkpoint: bool,
    /// Write --checkpoint-path once before the first round (after INIT or
    /// --resume), so the rounds before the first --checkpoint-every one are
    /// covered too. Skipped when --resume found that checkpoint (it is the
    /// state just loaded). On a background thread with
    /// --background-checkpoint.
    #[arg(long)]
    checkpoint_on_start: bool,
    /// Policy sweep: write per-round checkpoints off the scheduler; each
    /// round is broadcast only after its checkpoint is durable.
    #[arg(long, default_value_t = false)]
    async_checkpoint: bool,
    /// Learners whose session asks for bf16 downlink deltas get a full f32
    /// BCAST every N-th version of a fragment (N >= 2). Unset: such
    /// sessions are refused.
    #[arg(long)]
    bcast_delta_full_every: Option<u64>,
    /// On SIGTERM / SIGINT: stop launching rounds, give the rounds still
    /// gathering this many seconds to close (then drop them; they have not
    /// touched the state), commit every computed round, write
    /// --checkpoint-path synchronously and exit 0. A second signal exits at
    /// once without a checkpoint.
    #[arg(long, default_value_t = 600)]
    shutdown_timeout_s: u64,
    /// Resume from --checkpoint-path if it exists.
    #[arg(long, default_value_t = false)]
    resume: bool,
    /// Mark the terminal checkpoint as publishable after all merges finish.
    #[arg(long, default_value_t = false)]
    mark_final_checkpoint: bool,
    /// Resume only a checkpoint whose recorded semantic profile (the
    /// `<checkpoint>.profile` file written at every start) matches this
    /// syncer's; a checkpoint without the record is refused too.
    #[arg(long, default_value_t = false)]
    require_profile_record: bool,
    /// Local init (`--rl-sync-init-mode local`): an island whose fragment
    /// digests disagree with learner 0's INIT gets the initial broadcast of
    /// that INIT and the syncer warns, instead of stopping (the default).
    #[arg(long, default_value_t = false, conflicts_with = "strict_local_init")]
    local_init_fallback: bool,
    /// Explicitly keep the default fatal local-init digest check.
    #[arg(long, default_value_t = false)]
    strict_local_init: bool,
    /// Exact local optimizer-step budget per learner (benchmark-only).
    #[arg(long)]
    learner_budget_steps: Option<u64>,
    /// JSONL event tape (merge records plus sweep ledger reconciliation cuts).
    #[arg(long)]
    event_tape: Option<std::path::PathBuf>,
    /// Maximum admitted lag between a round and a learner's base version.
    /// Omitted means unbounded (the existing SFT behavior).
    #[arg(long)]
    max_base_lag: Option<u64>,
    /// Learner contribution weighting used by AVG/RDA merges.
    #[arg(long, default_value = "tokens2-over-steps")]
    learner_weight: String,
    /// Require every HELLO to carry the canonical hash of this server's
    /// semantic launch profile. Generic clients remain compatible unless
    /// this is explicitly enabled.
    #[arg(long, default_value_t = false)]
    require_profile_binding: bool,
    /// Capacity fraction that must arrive before a merge (θ). Fragment
    /// rounds: unset keeps the count quorum K (--quorum); set replaces it.
    #[arg(long)]
    quorum_theta: Option<f64>,
    /// Weight discount γ^lag of a late delta. Fragment rounds: lag in
    /// fragment versions, unset = 1 (no discount).
    #[arg(long)]
    carry_gamma: Option<f64>,
    /// Soft deadline in seconds: merge what arrived even below quorum.
    /// Unset = off (also caps the grace window).
    #[arg(long)]
    soft_deadline_s: Option<u64>,
    /// Soft lag window ceiling (fragment versions, > --max-base-lag): a push
    /// lagging past --max-base-lag up to this is admitted with an extra
    /// 0.5^((lag - max_base_lag) / --stale-lag-half-life) weight instead of
    /// refused. Unset = refuse past --max-base-lag (the existing behavior).
    #[arg(long, requires = "stale_lag_half_life")]
    stale_lag_ceiling: Option<u64>,
    /// Half-life (fragment versions) of the soft lag window's discount.
    #[arg(long, requires = "stale_lag_ceiling")]
    stale_lag_half_life: Option<f64>,
    /// Minimum arrived islands for a capacity-quorum or soft-deadline merge.
    #[arg(long, default_value_t = 1)]
    q_min: u32,
    /// Fragment rounds: relative island capacity for --quorum-theta, as
    /// comma-separated id=capacity (unlisted islands have capacity 1).
    #[arg(long, value_delimiter = ',')]
    island_capacity: Vec<String>,
    /// Fragment rounds: admit island ids 0..N (islands may join after the
    /// first --learners). Unset = 0..--learners.
    #[arg(long)]
    max_learners: Option<u32>,
    /// HMAC-SHA256 island key; falls back to the YETO_ISLAND_HMAC_KEY
    /// environment variable. Every HELLO must carry an HMAC under this key.
    #[arg(long)]
    island_hmac_key: Option<String>,
    /// Run without island authentication (no HMAC key). Only
    /// for local tests and benchmarks; also enabled by
    /// YETO_SYNCER_ALLOW_UNAUTHENTICATED=1. Never set by the launcher's RL path.
    #[arg(long, default_value_t = false)]
    allow_unauthenticated_islands: bool,
    /// Island contract (64 lowercase hex chars) pinned by the head's config:
    /// HELLO session contracts must match it, so the first island to
    /// connect no longer decides the contract.
    #[arg(long)]
    expected_island_contract: Option<String>,
    /// hetero-1114 (opt-in): compat_group is provenance only; a HELLO from
    /// another card group with the same contract is admitted and logged.
    /// Default: refused (unchanged behaviour).
    #[arg(long, default_value_t = false)]
    relaxed_identity: bool,
    /// Membership lease in seconds (no heartbeat -> removed; the island
    /// must re-JOIN). Unset = no lease.
    #[arg(long)]
    island_lease_s: Option<f64>,
    /// Fencing token of this syncer incarnation; bump on every restart.
    /// A HELLO with a lower epoch is refused (a HELLO
    /// without one is admitted); persisted next to the checkpoint.
    #[arg(long, default_value_t = 0)]
    syncer_epoch: u64,
    /// Fragment rounds: bound H on one peer recovery, in syncer steps. Unset:
    /// recovery steps are measured and recorded but not checked.
    #[arg(long)]
    recovery_bound_steps: Option<u64>,
    /// Fragment rounds: donors asked before the degraded recovery path.
    #[arg(long, default_value_t = 3)]
    recovery_max_donor_tries: u32,
    /// Fragment rounds: wait for one donor snapshot before asking the next.
    #[arg(long, default_value_t = 600)]
    recovery_donor_timeout_s: u64,
    /// DEPRECATED (kept for comparison runs; prints a warning when set).
    /// Send a rejoin catch-up and a recovery replay from the scheduler
    /// itself, waiting for each fragment on the learner's link (the old
    /// behavior; bf16-downlink sessions used to always do this).
    /// Default: a forwarder task per learner sends them while rounds,
    /// heartbeats and leases are served.
    #[arg(long, default_value_t = false)]
    inline_resend: bool,
    /// DEPRECATED (kept for comparison runs; prints a warning when set).
    /// Send every broadcast (the initial cut, each merged fragment, the
    /// final cut) to each learner from the scheduler itself, in turn,
    /// waiting on a slow learner's link (the old behavior).
    /// Default: a learner whose send queues cannot take a broadcast
    /// now gets it, and later versions, from a forwarder task, and each
    /// learner's final cut goes out on its own task, while the other
    /// learners' rounds, PULLs and acknowledgements go on.
    #[arg(long, default_value_t = false)]
    inline_broadcast: bool,
    /// Dynamic membership: after total_steps wait this many seconds for the
    /// islands still connected to acknowledge the final cut, then finish
    /// without the missing ones. Unset = every island at the final cut must
    /// acknowledge within --final-ack-timeout-s.
    #[arg(long)]
    final_grace_s: Option<u64>,
    /// Rounds the exact fold cannot reproduce (quorum below the roster or
    /// token weights): buffered keeps every push until the round closes
    /// (historical bits); streaming folds each push on arrival.
    #[arg(long, default_value = "buffered")]
    weighted_fold: String,
    /// MoE: weight each expert tensor of a push by the tokens the island
    /// routed to that expert during the outer interval, relative to an even
    /// split over the layer's experts (an expert the island never routed to
    /// gets weight 0). Islands must send the counts. Off by default.
    #[arg(long)]
    expert_token_weights: bool,
    /// What the final cut carries to every island: `full` (every f32
    /// fragment, then the version manifest) or `manifest` (the version
    /// manifest only; islands acknowledge without downloading the final
    /// parameters, which stay in --checkpoint-path / --final-state).
    #[arg(long, default_value = "full", value_parser = ["full", "manifest"])]
    final_cut_payload: String,
    /// A late delta carried into a later round counts as that island's
    /// answer to the round (quorum and the all-answered check). Off keeps
    /// carries outside quorum, the historical RL async rule.
    #[arg(long)]
    carry_answers_round: bool,
    /// Task dispenser: islands claim the rows of --data they train
    /// from this syncer (TASK_* connections, docs/PROTOCOL.md "Task
    /// dispenser"). Off by default.
    #[arg(long)]
    dispense: bool,
    /// Lease of the island member table (dispenser, spot subscribers, sample
    /// relay producers): an island process silent this long on all of them
    /// is retired and loses its unreported rows to the other islands.
    #[arg(long, default_value_t = 300.0)]
    dispense_lease_s: f64,
    /// Passes over the rows before the data ends; unset = unlimited (every
    /// pass after the first is reshuffled on the islands).
    #[arg(long)]
    dispense_passes: Option<u64>,
    /// How often one row may be requeued after its group was too stale to train.
    /// Lease expiries count too (a holder that dies twice must not exhaust a row);
    /// the default matches the store ledger's (`store_dispense.DEFAULT_MAX_REDO`).
    #[arg(long, default_value_t = dispense::DEFAULT_MAX_REDO)]
    dispense_max_redo: u32,
    /// Largest block one claim may ask for.
    #[arg(long, default_value_t = 65536)]
    dispense_max_block: u32,
    /// JSONL log of every dispenser event.
    #[arg(long)]
    dispense_log: Option<std::path::PathBuf>,
    /// Fragment-sharded head: this process owns the fragment
    /// range of shard --shard-index out of --shard-count and runs only the
    /// global steps t ≡ shard-index+1 (mod shard-count).  Default unsharded.
    #[arg(long, default_value_t = 0)]
    shard_index: u32,
    #[arg(long, default_value_t = 1)]
    shard_count: u32,
    /// Admit up to N receive-only subscribers at once (sampler
    /// islands on any cloud that follow the global weights as bf16
    /// broadcasts; never in quorum, roster or final cut; their ids are
    /// 2^31 + 31 bits of their sampler id's SHA-256, as the task dispenser's
    /// sampler holders). 0 = off: SUBSCRIBE is refused.
    #[arg(long, default_value_t = 0)]
    max_subscribers: u32,
    /// Serve the sample relay (sampler islands PUT rollout
    /// samples, a training island TAKEs them) on this port. Off by default.
    #[arg(long)]
    sample_relay: bool,
    /// Sample relay: most items held per channel.
    #[arg(long, default_value_t = 4096)]
    sample_relay_max_items: usize,
    /// Sample relay: most bytes held per channel, in MiB.
    #[arg(long, default_value_t = 2048)]
    sample_relay_max_mib: u64,
    /// Sample relay: largest item, in MiB.
    #[arg(long, default_value_t = 64)]
    sample_relay_max_item_mib: u64,
    /// Transport security mode: `plain` (default, legacy TCP + HMAC) or `mtls`
    /// (TLS 1.3 mutual authentication with per-run CA and URI SAN identity).
    #[arg(long, default_value = "plain", value_parser = ["plain", "mtls"])]
    tls_mode: String,
    /// Path to the per-run root CA certificate PEM (required with --tls-mode mtls).
    #[arg(long)]
    tls_ca: Option<std::path::PathBuf>,
    /// Path to the syncer leaf certificate PEM (required with --tls-mode mtls).
    #[arg(long)]
    tls_cert: Option<std::path::PathBuf>,
    /// Path to the syncer leaf private key PEM (required with --tls-mode mtls).
    #[arg(long)]
    tls_key: Option<std::path::PathBuf>,
    /// Expected run identifier enforced against server and client URI SANs
    /// (defaults to the run_id embedded in --tls-cert when omitted).
    #[arg(long)]
    tls_run_id: Option<String>,
    /// When --tls-mode mtls is active, allow running without an island HMAC key
    /// (relying on mTLS client certificates alone).
    #[arg(long, default_value_t = false)]
    tls_auth_only: bool,
    /// Linux TCP_NOTSENT_LOWAT socket option in bytes (0 disables).
    #[arg(long, default_value_t = tls::DEFAULT_TCP_NOTSENT_LOWAT)]
    tcp_notsent_lowat: u32,
    /// Optional bind IP for the inbound TCP listener (unset keeps 0.0.0.0;
    /// set to 127.0.0.1 to accept local direct connections alongside an
    /// outbound `yeto-fabric` reverse pool).
    #[arg(long)]
    inbound_bind: Option<std::net::IpAddr>,
    /// Disable the inbound TCP listener completely (0 inbound ports);
    /// requires --outbound-gateway.
    #[arg(long, default_value_t = false)]
    no_inbound_listener: bool,
    /// Outbound `yeto-fabric gateway` mTLS address (`host:port`). When set, the
    /// syncer proactively dials the gateway over TLS 1.3 mTLS + Yamux and
    /// accepts logical streams into `handle_connection(SyncStream::Mux(...))`.
    #[arg(long)]
    outbound_gateway: Option<String>,
    /// Allowlisted service name registered on the `yeto-fabric` gateway when
    /// --outbound-gateway is set.
    #[arg(long, default_value = outbound::DEFAULT_OUTBOUND_SERVICE)]
    outbound_service: String,
    /// Node identifier registered on the `yeto-fabric` gateway (defaults to the
    /// URI SAN id of the syncer/fabric-node client certificate when omitted).
    #[arg(long)]
    outbound_node_id: Option<String>,
    /// TLS SNI server name verified against the `yeto-fabric` gateway certificate.
    #[arg(long, default_value = outbound::DEFAULT_OUTBOUND_SERVER_NAME)]
    outbound_server_name: String,
    /// Number of outbound `bulk` reverse-pool TCP connections to the gateway.
    #[arg(long, default_value_t = outbound::DEFAULT_OUTBOUND_POOL_SIZE)]
    outbound_pool_size: usize,
    /// Number of outbound `control` reverse-pool TCP connections to the gateway.
    #[arg(long, default_value_t = outbound::DEFAULT_OUTBOUND_CONTROL_POOL_SIZE)]
    outbound_control_pool_size: usize,
    /// Initial jittered exponential backoff delay in milliseconds when
    /// reconnecting to --outbound-gateway.
    #[arg(long, default_value_t = outbound::DEFAULT_OUTBOUND_RECONNECT_BASE_MS)]
    outbound_reconnect_base_ms: u64,
    /// Maximum jittered exponential backoff delay in milliseconds when
    /// reconnecting to --outbound-gateway.
    #[arg(long, default_value_t = outbound::DEFAULT_OUTBOUND_RECONNECT_MAX_MS)]
    outbound_reconnect_max_ms: u64,
    /// Override CA certificate PEM for the outbound `yeto-fabric` mTLS dialer
    /// (falls back to --tls-ca when omitted).
    #[arg(long)]
    outbound_tls_ca: Option<std::path::PathBuf>,
    /// Override client certificate PEM for the outbound `yeto-fabric` mTLS
    /// dialer (falls back to --tls-cert when omitted).
    #[arg(long)]
    outbound_tls_cert: Option<std::path::PathBuf>,
    /// Override client private key PEM for the outbound `yeto-fabric` mTLS
    /// dialer (falls back to --tls-key when omitted).
    #[arg(long)]
    outbound_tls_key: Option<std::path::PathBuf>,
    /// Override expected run identifier for the outbound `yeto-fabric` mTLS
    /// dialer (falls back to --tls-run-id or the client certificate URI SAN).
    #[arg(long)]
    outbound_tls_run_id: Option<String>,
}

/// Membership options of the fragment-round server; every unset flag keeps
/// the fixed-membership behavior.
fn parse_membership(args: &Args) -> anyhow::Result<membership::MembershipConfig> {
    let mut capacities = std::collections::BTreeMap::new();
    for entry in &args.island_capacity {
        let (id, cap) = entry
            .split_once('=')
            .ok_or_else(|| anyhow::anyhow!("--island-capacity entry {entry:?} is not id=capacity"))?;
        let id: u32 = id.trim().parse()?;
        let cap: f64 = cap.trim().parse()?;
        if capacities.insert(id, cap).is_some() {
            anyhow::bail!("--island-capacity lists island {id} twice");
        }
    }
    let seconds = |s: f64, flag: &str| {
        std::time::Duration::try_from_secs_f64(s)
            .map_err(|e| anyhow::anyhow!("{flag} must be a non-negative number of seconds: {e}"))
    };
    Ok(membership::MembershipConfig {
        quorum_rule: match args.quorum_theta {
            None => membership::QuorumRule::Count,
            Some(theta) => membership::QuorumRule::Capacity { theta, q_min: args.q_min },
        },
        lease: args.island_lease_s.map(|s| seconds(s, "--island-lease-s")).transpose()?,
        soft_deadline: args.soft_deadline_s.map(std::time::Duration::from_secs),
        carry_gamma: args.carry_gamma.unwrap_or(1.0),
        capacities,
        max_learners: args.max_learners,
        final_grace: args.final_grace_s.map(std::time::Duration::from_secs),
        stale_lag: match (args.stale_lag_ceiling, args.stale_lag_half_life) {
            (Some(ceiling), Some(half_life)) => Some(membership::StaleLag {
                from: args.max_base_lag.unwrap_or(0),
                ceiling,
                half_life,
            }),
            _ => None,
        },
    })
}

impl Args {
    fn shard_plan(&self) -> anyhow::Result<shard::ShardPlan> {
        shard::ShardPlan::new(self.shard_index, self.shard_count)
    }

    fn resolved_final_ack_timeout_s(&self) -> u64 {
        self.final_ack_timeout_s.unwrap_or(self.quorum_timeout_s)
    }
}

/// Create the parent directory of every file the syncer writes, so a fresh
/// host (no ~/yeto-output yet) does not lose its tape or exit at start.
fn create_output_dirs(args: &Args) -> anyhow::Result<()> {
    use anyhow::Context;
    let paths = [&args.final_state, &args.checkpoint_path, &args.event_tape, &args.dispense_log];
    for path in paths.into_iter().flatten() {
        if let Some(dir) = path.parent().filter(|dir| !dir.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
        }
    }
    Ok(())
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        // Logs are consumed by launchers, tests, and event collectors. Keep
        // their field syntax stable even when CI advertises a color-capable
        // terminal through environment variables.
        .with_ansi(false)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();
    let args = Args::parse();
    create_output_dirs(&args)?;
    for warning in deprecation_warnings(&args) {
        tracing::warn!("{warning}");
    }
    let dispense = dispense_config(&args)?;
    let member_lease = member_lease(&args)?;
    let shard = args.shard_plan()?;
    let merge_threads = par::resolve_threads(
        args.merge_threads,
        std::env::var(par::THREADS_ENV).ok().as_deref(),
    )?;
    par::set_default_threads(merge_threads);
    tracing::info!(merge_threads, "merge thread count");
    let delta_correction = match args.delta_correction.as_str() {
        "heloco" => true,
        "none" => false,
        other => anyhow::bail!("--delta-correction must be 'heloco' or 'none', got {other:?}"),
    };
    let learner_weight = match args.learner_weight.as_str() {
        "tokens2-over-steps" => server::LearnerWeight::Tokens2OverSteps,
        "equal" => server::LearnerWeight::Equal,
        other => {
            anyhow::bail!("--learner-weight must be 'tokens2-over-steps' or 'equal', got {other:?}")
        }
    };
    let final_ack_timeout_s = args.resolved_final_ack_timeout_s();
    let membership = parse_membership(&args)?;
    // Not part of the profile hash: a resume that drops or adds these
    // flags changes the merge silently, so always say what is in effect.
    tracing::info!(stale_lag = %membership.stale_lag_summary(), "soft lag window (--stale-lag-ceiling / --stale-lag-half-life)");
    let recovery = recovery::RecoveryConfig {
        bound_steps: args.recovery_bound_steps,
        max_donor_tries: args.recovery_max_donor_tries,
        donor_timeout: std::time::Duration::from_secs(args.recovery_donor_timeout_s),
    };
    recovery.validate()?;
    let tls_cfg = tls::ServerTlsConfig {
        mode: args.tls_mode.parse()?,
        ca_path: args.tls_ca.clone(),
        cert_path: args.tls_cert.clone(),
        key_path: args.tls_key.clone(),
        expected_run_id: args.tls_run_id.clone(),
        auth_only: args.tls_auth_only,
    };
    tls_cfg.validate()?;
    let outbound_cfg = build_outbound_config(&args, &tls_cfg)?;
    let devices = if args.iso_worker_devices.is_empty() {
        vec![args.iso_worker_device.clone()]
    } else {
        args.iso_worker_devices
    };
    if devices.iter().any(String::is_empty) {
        anyhow::bail!("--iso-worker-devices cannot contain an empty device");
    }
    let unique: std::collections::HashSet<_> = devices.iter().collect();
    if unique.len() != devices.len() {
        anyhow::bail!("--iso-worker-devices cannot contain duplicates");
    }
    let iso_backend = iso_worker::IsoBackendConfig {
        kind: args.iso_backend.parse()?,
        python: args.iso_worker_python,
        device: args.iso_worker_device,
    }
    .with_pool(devices, args.iso_worker_queue_capacity)?;
    let island_hmac_key = args
        .island_hmac_key
        .clone()
        .or_else(|| std::env::var("YETO_ISLAND_HMAC_KEY").ok())
        .filter(|k| !k.is_empty())
        .map(String::into_bytes);
    if island_hmac_key.is_none() {
        let allowed = args.allow_unauthenticated_islands
            || (tls_cfg.mode == tls::TlsMode::Mtls && tls_cfg.auth_only)
            || std::env::var("YETO_SYNCER_ALLOW_UNAUTHENTICATED").as_deref() == Ok("1");
        if !allowed {
            anyhow::bail!(
                "the syncer requires an island HMAC key (--island-hmac-key or \
                 YETO_ISLAND_HMAC_KEY); pass --allow-unauthenticated-islands only for local tests"
            );
        }
    }
    if !(0.0..=1.0).contains(&args.grace_arrival_quantile) {
        anyhow::bail!("--grace-arrival-quantile must be in [0, 1] (0 = off)");
    }
    let expected_island_contract = args
        .expected_island_contract
        .as_deref()
        .map(parse_hex32)
        .transpose()?;
    let cfg = server::Config {
        port: args.port,
        learners: args.learners,
        quorum: args.quorum,
        grace_ms: args.grace_ms,
        grace_gamma: args.grace_gamma,
        grace_tau: args.grace_tau,
        grace_min_ms: args.grace_min_ms,
        grace_arrival_quantile: args.grace_arrival_quantile,
        terminal_grace_ms: args.terminal_grace_ms,
        pipeline: args.pipeline,
        min_round_interval_ms: args.min_round_interval_ms,
        sync_interval_steps: args.sync_interval_steps,
        delta_correction,
        quorum_timeout_s: args.quorum_timeout_s,
        final_ack_timeout_s,
        first_frame_timeout_s: args.first_frame_timeout_s,
        total_steps: args.total_steps,
        policy_sweep_fragments: args.policy_sweep_fragments,
        outer_lr: args.outer_lr,
        outer_momentum: args.outer_momentum,
        // N = 1 is exactly plain Nesterov; keep its code path and hashes.
        outer_delayed_nesterov_period: args.outer_delayed_nesterov_period.filter(|&n| n > 1),
        iso_backend,
        final_state: args.final_state,
        checkpoint_path: args.checkpoint_path,
        checkpoint_every: args.checkpoint_every,
        checkpoint_at_steps: args.checkpoint_at_steps,
        background_checkpoint: args.background_checkpoint,
        checkpoint_on_start: args.checkpoint_on_start,
        async_checkpoint: args.async_checkpoint,
        bcast_delta_full_every: args.bcast_delta_full_every,
        resume: args.resume,
        mark_final_checkpoint: args.mark_final_checkpoint,
        require_profile_record: args.require_profile_record,
        local_init_fallback: args.local_init_fallback && !args.strict_local_init,
        learner_budget_steps: args.learner_budget_steps,
        event_tape: args.event_tape,
        max_base_lag: args.max_base_lag,
        learner_weight,
        require_profile_binding: args.require_profile_binding,
        island_hmac_key,
        expected_island_contract,
        strict_identity: !args.relaxed_identity,
        syncer_epoch: args.syncer_epoch,
        shutdown: Some(std::sync::Arc::new(shutdown::Shutdown::new(std::time::Duration::from_secs(
            args.shutdown_timeout_s,
        )))),
        membership,
        recovery,
        inline_resend: args.inline_resend,
        inline_broadcast: args.inline_broadcast,
        weighted_fold: args.weighted_fold.parse()?,
        shard,
        expert_token_weights: args.expert_token_weights,
        final_cut_manifest_only: args.final_cut_payload == "manifest",
        carry_answers_round: args.carry_answers_round,
        dispense,
        dispense_log: args.dispense_log.clone(),
        member_lease,
        max_subscribers: args.max_subscribers,
        sample_relay: args.sample_relay.then_some(sample_relay::RelayConfig {
            max_items: args.sample_relay_max_items,
            max_bytes: args.sample_relay_max_mib << 20,
            max_item_bytes: args.sample_relay_max_item_mib << 20,
        }),
        tls: tls_cfg,
        tcp_notsent_lowat: args.tcp_notsent_lowat,
        inbound_bind: args.inbound_bind,
        no_inbound_listener: args.no_inbound_listener,
        outbound: outbound_cfg,
    };
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?
        .block_on(server::run(cfg))
}

/// One warning per deprecated flag that is set. Each flag keeps the old
/// scheduler-inline send path; the forwarder-task default replaced it.
fn deprecation_warnings(args: &Args) -> Vec<String> {
    let mut out = Vec::new();
    if args.inline_resend {
        out.push(
            "--inline-resend is deprecated: catch-ups and recovery replays are sent by a \
             per-learner forwarder task by default; the flag will be removed in a future release"
                .to_string(),
        );
    }
    if args.inline_broadcast {
        out.push(
            "--inline-broadcast is deprecated: broadcasts that do not fit a learner's send \
             queues go to its forwarder task by default; the flag will be removed in a future \
             release"
                .to_string(),
        );
    }
    out
}

/// The island member table's lease (`--dispense-lease-s`), checked when a
/// service that uses the table is on.
fn member_lease(args: &Args) -> anyhow::Result<std::time::Duration> {
    if args.dispense_lease_s.is_finite() && args.dispense_lease_s > 0.0 {
        return Ok(std::time::Duration::from_secs_f64(args.dispense_lease_s));
    }
    if args.dispense || args.max_subscribers > 0 || args.sample_relay {
        anyhow::bail!("--dispense-lease-s must be positive");
    }
    Ok(std::time::Duration::from_secs(300))
}

fn dispense_config(args: &Args) -> anyhow::Result<Option<dispense::DispenseConfig>> {
    let named = args.dispense_passes.is_some() || args.dispense_log.is_some();
    if !args.dispense {
        if named {
            anyhow::bail!("--dispense-passes / --dispense-log need --dispense");
        }
        return Ok(None);
    }
    if !(args.dispense_lease_s.is_finite() && args.dispense_lease_s > 0.0) {
        anyhow::bail!("--dispense-lease-s must be positive");
    }
    let cfg = dispense::DispenseConfig {
        lease: std::time::Duration::from_secs_f64(args.dispense_lease_s),
        passes: args.dispense_passes,
        max_redo: args.dispense_max_redo,
        max_block: args.dispense_max_block,
    };
    cfg.validate()?;
    Ok(Some(cfg))
}

fn build_outbound_config(
    args: &Args,
    tls_cfg: &tls::ServerTlsConfig,
) -> anyhow::Result<Option<outbound::OutboundConfig>> {
    let Some(gateway_addr) = args.outbound_gateway.clone() else {
        if args.no_inbound_listener {
            anyhow::bail!("--no-inbound-listener requires --outbound-gateway");
        }
        if args.outbound_node_id.is_some()
            || args.outbound_tls_ca.is_some()
            || args.outbound_tls_cert.is_some()
            || args.outbound_tls_key.is_some()
            || args.outbound_tls_run_id.is_some()
        {
            anyhow::bail!(
                "--outbound-node-id / --outbound-tls-ca / --outbound-tls-cert / \
                 --outbound-tls-key / --outbound-tls-run-id require --outbound-gateway"
            );
        }
        return Ok(None);
    };

    if args.no_inbound_listener && args.inbound_bind.is_some() {
        anyhow::bail!("--no-inbound-listener cannot be combined with --inbound-bind");
    }

    let ca_path = args
        .outbound_tls_ca
        .clone()
        .or_else(|| tls_cfg.ca_path.clone())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "--outbound-gateway requires --outbound-tls-ca (or --tls-mode mtls --tls-ca)"
            )
        })?;
    let cert_path = args
        .outbound_tls_cert
        .clone()
        .or_else(|| tls_cfg.cert_path.clone())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "--outbound-gateway requires --outbound-tls-cert (or --tls-mode mtls --tls-cert)"
            )
        })?;
    let key_path = args
        .outbound_tls_key
        .clone()
        .or_else(|| tls_cfg.key_path.clone())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "--outbound-gateway requires --outbound-tls-key (or --tls-mode mtls --tls-key)"
            )
        })?;
    let expected_run_id = args
        .outbound_tls_run_id
        .clone()
        .or_else(|| tls_cfg.expected_run_id.clone());

    let mut cfg = outbound::OutboundConfig::with_defaults(
        gateway_addr,
        args.outbound_service.clone(),
        yeto_net_common::tls::TlsMaterialPaths {
            ca_path,
            cert_path,
            key_path,
            expected_run_id,
        },
    );
    cfg.node_id = args.outbound_node_id.clone();
    cfg.server_name = args.outbound_server_name.clone();
    cfg.bulk_pool_size = args.outbound_pool_size;
    cfg.control_pool_size = args.outbound_control_pool_size;
    cfg.bulk_notsent_lowat = args.tcp_notsent_lowat;
    cfg.control_notsent_lowat = if args.tcp_notsent_lowat == 0 {
        0
    } else {
        yeto_net_common::socket::CONTROL_TCP_NOTSENT_LOWAT.min(args.tcp_notsent_lowat)
    };
    cfg.reconnect_base_delay = std::time::Duration::from_millis(args.outbound_reconnect_base_ms);
    cfg.reconnect_max_delay = std::time::Duration::from_millis(args.outbound_reconnect_max_ms);
    cfg.validate_fields()?;
    Ok(Some(cfg))
}

fn parse_hex32(text: &str) -> anyhow::Result<[u8; 32]> {
    let ok = text.len() == 64 && text.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    if !ok {
        anyhow::bail!("--expected-island-contract must be 64 lowercase hex chars");
    }
    let mut out = [0u8; 32];
    for (i, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&text[2 * i..2 * i + 2], 16)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_parent_directories_of_every_output_path_are_created() {
        let root = std::env::temp_dir().join(format!("yeto-syncer-output-dirs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let p = |name: &str| root.join(name).join("file").display().to_string();
        let args = Args::try_parse_from([
            "yeto-syncer", "--learners", "1", "--total-steps", "1",
            "--final-state", &p("final"), "--checkpoint-path", &p("ckpt"),
            "--event-tape", &p("tape"), "--dispense-log", &p("dispense"),
        ])
        .unwrap();
        create_output_dirs(&args).unwrap();
        for name in ["final", "ckpt", "tape", "dispense"] {
            assert!(root.join(name).is_dir(), "{name}");
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn inline_flags_still_parse_and_warn_once_each() {
        let base = ["yeto-syncer", "--learners", "1", "--total-steps", "1"];
        let plain = Args::try_parse_from(base).unwrap();
        assert!(deprecation_warnings(&plain).is_empty());
        let both = Args::try_parse_from(
            base.iter().copied().chain(["--inline-resend", "--inline-broadcast"]),
        )
        .unwrap();
        assert!(both.inline_resend && both.inline_broadcast);
        let warnings = deprecation_warnings(&both);
        assert_eq!(warnings.len(), 2);
        assert!(warnings[0].starts_with("--inline-resend is deprecated"));
        assert!(warnings[1].starts_with("--inline-broadcast is deprecated"));
    }

    #[test]
    fn help_marks_inline_flags_deprecated() {
        use clap::CommandFactory;
        let help = Args::command().render_long_help().to_string();
        for flag in ["--inline-resend", "--inline-broadcast"] {
            let at = help.find(flag).unwrap();
            let rest = &help[at + flag.len()..];
            let next = rest.find("\n      --").map_or(help.len(), |n| at + flag.len() + n);
            assert!(help[at..next].contains("DEPRECATED"), "{flag} help: {}", &help[at..next]);
        }
    }

    #[test]
    fn final_ack_timeout_is_compatible_when_omitted_and_distinct_when_set() {
        let inherited = Args::try_parse_from([
            "yeto-syncer",
            "--learners",
            "1",
            "--quorum-timeout-s",
            "2",
            "--total-steps",
            "1",
        ])
        .unwrap();
        assert_eq!(inherited.resolved_final_ack_timeout_s(), 2);

        let explicit = Args::try_parse_from([
            "yeto-syncer",
            "--learners",
            "1",
            "--quorum-timeout-s",
            "900",
            "--final-ack-timeout-s",
            "3600",
            "--total-steps",
            "1",
        ])
        .unwrap();
        assert_eq!(explicit.resolved_final_ack_timeout_s(), 3600);
    }

    #[test]
    fn policy_sweep_fragments_is_optional_and_parsed_without_changing_total_steps() {
        let legacy =
            Args::try_parse_from(["yeto-syncer", "--learners", "2", "--total-steps", "8"]).unwrap();
        assert_eq!(legacy.policy_sweep_fragments, None);
        assert_eq!(legacy.total_steps, 8);

        let sweep = Args::try_parse_from([
            "yeto-syncer",
            "--learners",
            "2",
            "--total-steps",
            "8",
            "--policy-sweep-fragments",
            "4",
        ])
        .unwrap();
        assert_eq!(sweep.policy_sweep_fragments, Some(4));
        assert_eq!(sweep.total_steps, 8);
    }

    #[test]
    fn checkpoint_at_steps_is_a_comma_separated_step_list() {
        let base = ["yeto-syncer", "--learners", "1", "--total-steps", "200"];
        assert!(Args::try_parse_from(base).unwrap().checkpoint_at_steps.is_empty());
        let mut argv = base.to_vec();
        argv.extend(["--checkpoint-at-steps", "75,149,190"]);
        assert_eq!(Args::try_parse_from(argv).unwrap().checkpoint_at_steps, vec![75, 149, 190]);
        let mut argv = base.to_vec();
        argv.extend(["--checkpoint-at-steps", "75,x"]);
        assert!(Args::try_parse_from(argv).is_err());
    }

    #[test]
    fn membership_is_static_by_default_and_the_retired_mode_flag_is_refused() {
        let a = Args::try_parse_from(["yeto-syncer", "--learners", "2", "--total-steps", "8"])
            .unwrap();
        assert_eq!((a.quorum_theta, a.carry_gamma, a.q_min), (None, None, 1));
        assert!(parse_membership(&a).unwrap().is_static(), "fragment rounds stay fixed by default");
        assert_eq!((a.soft_deadline_s, a.final_grace_s), (None, None));
        for retired in [["--island-scheduling-mode", "elastic"], ["--max-carry-lag", "2"]] {
            let mut argv = vec!["yeto-syncer", "--learners", "2", "--total-steps", "8"];
            argv.extend(retired);
            assert!(Args::try_parse_from(argv).is_err(), "{retired:?} is no longer a flag");
        }
    }

    #[test]
    fn stale_lag_window_is_off_by_default_and_parses_as_a_pair() {
        let base = ["yeto-syncer", "--learners", "2", "--total-steps", "8", "--max-base-lag", "2"];
        let a = Args::try_parse_from(base).unwrap();
        assert_eq!(parse_membership(&a).unwrap().stale_lag, None);
        let mut argv = base.to_vec();
        argv.extend(["--stale-lag-ceiling", "8", "--stale-lag-half-life", "2"]);
        let m = parse_membership(&Args::try_parse_from(argv).unwrap()).unwrap();
        assert_eq!(m.stale_lag, Some(membership::StaleLag { from: 2, ceiling: 8, half_life: 2.0 }));
        assert!(!m.is_static());
        assert_eq!(m.admit_lag(Some(2)), Some(8));
        for half in [["--stale-lag-ceiling", "8"], ["--stale-lag-half-life", "2"]] {
            let mut argv = base.to_vec();
            argv.extend(half);
            assert!(Args::try_parse_from(argv).is_err(), "{half:?} alone is refused");
        }
    }

    #[test]
    fn fragment_round_membership_flags_parse() {
        let a = Args::try_parse_from([
            "yeto-syncer", "--learners", "2", "--total-steps", "8",
            "--quorum-theta", "0.5", "--q-min", "1", "--island-capacity", "0=8,1=4",
            "--island-lease-s", "30", "--soft-deadline-s", "120", "--carry-gamma", "0.5",
            "--max-learners", "4", "--final-grace-s", "45",
        ])
        .unwrap();
        let m = parse_membership(&a).unwrap();
        assert_eq!(m.quorum_rule, membership::QuorumRule::Capacity { theta: 0.5, q_min: 1 });
        assert_eq!(m.capacity(0), 8.0);
        assert_eq!(m.capacity(3), 1.0);
        assert_eq!(m.lease, Some(std::time::Duration::from_secs(30)));
        assert_eq!(m.soft_deadline, Some(std::time::Duration::from_secs(120)));
        assert_eq!(m.carry_gamma, 0.5);
        assert_eq!(m.id_limit(2), 4);
        assert_eq!(m.final_grace, Some(std::time::Duration::from_secs(45)));
        let dup = Args::try_parse_from([
            "yeto-syncer", "--learners", "2", "--total-steps", "8", "--island-capacity", "0=1,0=2",
        ])
        .unwrap();
        assert!(parse_membership(&dup).is_err());
    }

    #[test]
    fn tls_and_socket_flags_default_to_plain_and_parse_mtls() {
        let plain = Args::try_parse_from(["yeto-syncer", "--learners", "2", "--total-steps", "4"])
            .unwrap();
        assert_eq!(plain.tls_mode, "plain");
        assert!(plain.tls_ca.is_none());
        assert!(plain.tls_cert.is_none());
        assert!(plain.tls_key.is_none());
        assert!(plain.tls_run_id.is_none());
        assert!(!plain.tls_auth_only);
        assert_eq!(plain.tcp_notsent_lowat, tls::DEFAULT_TCP_NOTSENT_LOWAT);

        let mtls = Args::try_parse_from([
            "yeto-syncer",
            "--learners",
            "2",
            "--total-steps",
            "4",
            "--tls-mode",
            "mtls",
            "--tls-ca",
            "/tmp/ca.crt",
            "--tls-cert",
            "/tmp/syncer.crt",
            "--tls-key",
            "/tmp/syncer.key",
            "--tls-run-id",
            "run-42",
            "--tls-auth-only",
            "--tcp-notsent-lowat",
            "65536",
        ])
        .unwrap();
        assert_eq!(mtls.tls_mode, "mtls");
        assert_eq!(mtls.tls_run_id.as_deref(), Some("run-42"));
        assert!(mtls.tls_auth_only);
        assert_eq!(mtls.tcp_notsent_lowat, 65536);

        assert!(Args::try_parse_from([
            "yeto-syncer",
            "--learners",
            "2",
            "--total-steps",
            "4",
            "--tls-mode",
            "bogus",
        ])
        .is_err());
    }

    #[test]
    fn outbound_flags_default_off_and_validate_combinations() {
        let direct =
            Args::try_parse_from(["yeto-syncer", "--learners", "2", "--total-steps", "4"]).unwrap();
        assert!(direct.outbound_gateway.is_none());
        assert_eq!(direct.outbound_service, outbound::DEFAULT_OUTBOUND_SERVICE);
        assert!(!direct.no_inbound_listener);
        assert!(direct.inbound_bind.is_none());
        assert!(build_outbound_config(&direct, &tls::ServerTlsConfig::default())
            .unwrap()
            .is_none());

        // --no-inbound-listener without --outbound-gateway is refused.
        let orphan_no_inbound = Args::try_parse_from([
            "yeto-syncer",
            "--learners",
            "2",
            "--total-steps",
            "4",
            "--no-inbound-listener",
        ])
        .unwrap();
        assert!(build_outbound_config(&orphan_no_inbound, &tls::ServerTlsConfig::default()).is_err());

        // --outbound-gateway inheriting --tls-* from --tls-mode mtls works.
        let mtls_outbound = Args::try_parse_from([
            "yeto-syncer",
            "--learners",
            "2",
            "--total-steps",
            "4",
            "--tls-mode",
            "mtls",
            "--tls-ca",
            "/tmp/ca.crt",
            "--tls-cert",
            "/tmp/syncer.crt",
            "--tls-key",
            "/tmp/syncer.key",
            "--tls-run-id",
            "run-7",
            "--outbound-gateway",
            "127.0.0.1:8443",
            "--outbound-service",
            "syncer-actor",
            "--outbound-node-id",
            "actor",
            "--outbound-pool-size",
            "3",
            "--outbound-control-pool-size",
            "1",
            "--no-inbound-listener",
        ])
        .unwrap();
        let tls_cfg = tls::ServerTlsConfig {
            mode: mtls_outbound.tls_mode.parse().unwrap(),
            ca_path: mtls_outbound.tls_ca.clone(),
            cert_path: mtls_outbound.tls_cert.clone(),
            key_path: mtls_outbound.tls_key.clone(),
            expected_run_id: mtls_outbound.tls_run_id.clone(),
            auth_only: mtls_outbound.tls_auth_only,
        };
        let out = build_outbound_config(&mtls_outbound, &tls_cfg)
            .unwrap()
            .unwrap();
        assert_eq!(out.gateway_addr, "127.0.0.1:8443");
        assert_eq!(out.service_name, "syncer-actor");
        assert_eq!(out.node_id.as_deref(), Some("actor"));
        assert_eq!(out.bulk_pool_size, 3);
        assert_eq!(out.control_pool_size, 1);
        assert_eq!(out.tls.expected_run_id.as_deref(), Some("run-7"));

        // Plain inbound on 127.0.0.1 + outbound mTLS override coexists cleanly.
        let hybrid = Args::try_parse_from([
            "yeto-syncer",
            "--learners",
            "2",
            "--total-steps",
            "4",
            "--inbound-bind",
            "127.0.0.1",
            "--outbound-gateway",
            "127.0.0.1:8443",
            "--outbound-service",
            "syncer-hybrid",
            "--outbound-tls-ca",
            "/tmp/ca.crt",
            "--outbound-tls-cert",
            "/tmp/syncer.crt",
            "--outbound-tls-key",
            "/tmp/syncer.key",
        ])
        .unwrap();
        assert_eq!(
            hybrid.inbound_bind,
            Some(std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST))
        );
        assert!(build_outbound_config(&hybrid, &tls::ServerTlsConfig::default())
            .unwrap()
            .is_some());

        // Combining --no-inbound-listener and --inbound-bind is refused.
        let conflict = Args::try_parse_from([
            "yeto-syncer",
            "--learners",
            "2",
            "--total-steps",
            "4",
            "--no-inbound-listener",
            "--inbound-bind",
            "127.0.0.1",
            "--outbound-gateway",
            "127.0.0.1:8443",
            "--outbound-tls-ca",
            "/tmp/ca.crt",
            "--outbound-tls-cert",
            "/tmp/syncer.crt",
            "--outbound-tls-key",
            "/tmp/syncer.key",
        ])
        .unwrap();
        assert!(build_outbound_config(&conflict, &tls::ServerTlsConfig::default()).is_err());
    }
}
