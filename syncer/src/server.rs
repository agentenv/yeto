//! Async TCP server implementing the syncer side of docs/PROTOCOL.md:
//! per-learner connection groups (control stream + striped data streams),
//! chunk reassembly, and the pull-driven quorum/grace merge scheduler
//! at the core of the training loop. Rounds are pipelined: up to
//! `Config::pipeline` fragments are in flight at once (two by default), so
//! a slow quorum on one fragment never delays pulling the next.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::future::Future;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncRead, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpListener;
#[cfg(test)]
use tokio::net::TcpStream;
use tokio::sync::mpsc;
use tracing::{info, warn};

use crate::tls::{PeerIdentity, SyncStream};

use crate::local_init::{InitDigests, LocalInit};
use crate::recovery::{self, HelloExt, PeerRecovery};
use crate::membership::{Admission, AdmitError, CapacityQuorum, Member, Membership};
use crate::protocol::*;
use crate::fold::{FragmentFold, RoundFold, StreamingFold, WeightedFoldMode};
use crate::state::{
    remove_final_marker, write_final_marker, ComputedMerge, GlobalState, Layout, PreparedMerge,
};

const CHUNK_SIZE: usize = 4 * 1024 * 1024;
const CHUNK_HEADER_SIZE: u64 = 24;
const MAX_PARTIAL_MESSAGES: usize = 64;
const WRITE_TIMEOUT: Duration = Duration::from_secs(180);
const WRITER_QUEUE: usize = 128;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LearnerWeight {
    Tokens2OverSteps,
    Equal,
}

impl LearnerWeight {
    /// The merge weight as a function of a push's (c_tokens, c_steps).
    pub fn function(self) -> fn(u64, u64) -> f64 {
        match self {
            Self::Tokens2OverSteps => crate::merge::learner_weight,
            Self::Equal => |_, _| 1.0,
        }
    }
}

#[derive(Clone)]
pub struct Config {
    pub port: u16,
    pub learners: u32,
    pub quorum: u32,
    /// Upper bound on the grace window; the actual wait adapts per round
    /// (see `adaptive_grace`).
    pub grace_ms: u64,
    /// Safety margin γ < 1 on the computed slack.
    pub grace_gamma: f64,
    /// Compute-overlap budget τ, in learner inner steps.
    pub grace_tau: f64,
    /// Lower bound on the grace window of a round that reached quorum, in ms
    /// (still capped by `grace_ms`). 0 = off: the adaptive window alone.
    pub grace_min_ms: u64,
    /// Arrival-gap floor on the grace window: at least this quantile of the
    /// recent gaps between a round's first push and each later push of the
    /// same round, late pushes included (`ArrivalGaps`). Still capped by
    /// `grace_ms`. 0 = off.
    pub grace_arrival_quantile: f64,
    /// Terminal grace, in ms: the last round of each fragment waits up to
    /// this long for every expected member (not capped by `grace_ms`). No
    /// later round of that fragment exists to carry a late push, so without
    /// it a late delta of a last round never reaches the final parameters.
    /// 0 = off.
    pub terminal_grace_ms: u64,
    /// Fragment rounds in flight at once (two by default, matching the
    /// default overlap budget τ=2). While one round sits in its quorum/grace window,
    /// the next fragment's pull is already out — sync latency overlaps
    /// learner compute instead of serializing with it. 1 = serial rounds.
    /// Clamped to the fragment count so concurrent rounds always target
    /// distinct fragments.
    pub pipeline: u32,
    /// Lower bound on the time between consecutive round LAUNCHES (ms).
    /// On a WAN, round latency naturally spaces merges many inner steps
    /// apart (the sync interval H the algorithm is tuned for); on a LAN or
    /// localhost, rounds complete as fast as learners answer and H
    /// collapses to a step or two, over-driving the outer optimizer.
    /// 0 = unthrottled.
    pub min_round_interval_ms: u64,
    /// Target sync interval H, in inner steps per fragment. The launch
    /// floor adapts to the measured learner step time:
    /// interval = H·ξ_step/P, so each fragment re-merges after ~H steps of
    /// the slowest learner. Inactive until a step-time estimate exists and
    /// wherever natural round latency already exceeds it (any real WAN);
    /// measured on gemma4/Lean: H≈2 costs ~+9% eval loss vs synchronous,
    /// H≈24 (the default) matches it. 0 disables; the manual
    /// min_round_interval_ms floor applies on top.
    pub sync_interval_steps: f64,
    /// HeLoCo per-tensor delta correction before merging.
    pub delta_correction: bool,
    pub quorum_timeout_s: u64,
    /// Bounded wait for learners to apply and acknowledge the terminal cut.
    pub final_ack_timeout_s: u64,
    /// Close an accepted connection that has not delivered its complete
    /// first frame within this long (half-open peers, port scanners, stuck
    /// clients). Transport only: not part of the semantic profile.
    pub first_frame_timeout_s: u64,
    /// Graceful stop (`crate::shutdown`); None: signals keep their default action.
    pub shutdown: Option<Arc<crate::shutdown::Shutdown>>,
    pub total_steps: u64,
    /// Strict dense-policy mode: one logical local step contributes every
    /// fragment in a serial sweep.  None preserves the legacy independent
    /// fragment-round behavior.
    pub policy_sweep_fragments: Option<u32>,
    pub outer_lr: f32,
    pub outer_momentum: f32,
    /// Delayed Nesterov period N >= 2 (momentum applied every N outer
    /// steps); None keeps plain Nesterov and the old profile hash.
    pub outer_delayed_nesterov_period: Option<u32>,
    /// Spectrum-flattening backend for MERGE_ISO tensors.
    pub iso_backend: crate::iso_worker::IsoBackendConfig,
    pub final_state: Option<std::path::PathBuf>,
    /// Consistent-snapshot file; written every `checkpoint_every` rounds at
    /// the quiescent cut between rounds, resumed from when `resume` is set.
    pub checkpoint_path: Option<std::path::PathBuf>,
    pub checkpoint_every: u64,
    /// Write the `checkpoint_every` checkpoints on a background thread while
    /// rounds keep merging (`GlobalState::save_checkpoint_in_background`)
    /// instead of on the scheduler. Every other checkpoint waits for it.
    pub background_checkpoint: bool,
    /// Write the checkpoint once before the first round, unless `resume`
    /// loaded it (`--checkpoint-on-start`).
    pub checkpoint_on_start: bool,
    /// Global steps whose cut is also written to `<checkpoint_path>.step-<t>`
    /// off the scheduler (`crate::eval_checkpoint`); strictly increasing,
    /// below `total_steps`. Empty: none.
    pub checkpoint_at_steps: Vec<u64>,
    /// Policy-sweep only: persist each per-round checkpoint on a blocking
    /// writer instead of the scheduler, and broadcast that round only after
    /// the write is durable. Merge results, versions, and checkpoint bytes
    /// are unchanged, so this is deliberately not part of the semantic
    /// profile hash.
    pub async_checkpoint: bool,
    /// Full-f32 refresh period of bf16 downlink deltas (sessions
    /// with `DTYPE_FLAG_BCAST_DELTA`). Wire encoding only: merges, versions
    /// and checkpoints are unchanged, so it is not in the profile hash.
    pub bcast_delta_full_every: Option<u64>,
    pub resume: bool,
    /// Create the adjacent final marker only for a completed terminal cut.
    pub mark_final_checkpoint: bool,
    /// `--resume` refuses a checkpoint whose `.profile` record is missing or
    /// differs from this syncer's semantic profile. Not in the profile hash.
    pub require_profile_record: bool,
    /// `--local-init-fallback`: a local-init island whose digests disagree
    /// gets the initial broadcast instead of stopping the syncer (the
    /// default, crate::local_init). Startup only: not in the profile hash.
    pub local_init_fallback: bool,
    /// Benchmark-only exact local optimizer-step target for every learner.
    pub learner_budget_steps: Option<u64>,
    /// JSONL event tape: merge records plus sweep ledger reconciliation cuts.
    pub event_tape: Option<std::path::PathBuf>,
    /// Maximum admitted learner base-version lag; None preserves the
    /// existing unbounded behavior.
    pub max_base_lag: Option<u64>,
    pub learner_weight: LearnerWeight,
    /// Fail closed unless HELLO carries and matches this Config's canonical
    /// semantic profile hash. Disabled by default for legacy/non-SAO clients.
    pub require_profile_binding: bool,
    /// HMAC-SHA256 key (never hashed into the profile): every HELLO must
    /// carry a trailing HMAC under this key.
    pub island_hmac_key: Option<Vec<u8>>,
    /// secret-handling-hardening: island contract (backend identity bound to
    /// the LR schedule, 32 bytes) pinned by the head's launch config.
    /// A HELLO whose session_contract_hash is not
    /// sha256(domain || layout_fingerprint || pinned) is refused, so the first
    /// island to connect no longer decides the contract. None keeps first-wins.
    pub expected_island_contract: Option<[u8; 32]>,
    /// Compare compat_group at HELLO (refuse a different card group; default).
    /// false (`--relaxed-identity`, hetero-1114): provenance only, admitted with a warning.
    pub strict_identity: bool,
    /// Fencing token of this syncer incarnation: a HELLO that carries a
    /// lower epoch is refused; the epoch is persisted next to the checkpoint
    /// and never lowered on resume.
    pub syncer_epoch: u64,
    /// Dynamic membership of the fragment-round server (leases, re-JOIN,
    /// fencing, capacity quorum, soft deadline, carry discount). The default
    /// keeps the fixed-membership behavior.
    pub membership: crate::membership::MembershipConfig,
    /// Peer recovery of an island that lost its trainer state (HELLO with
    /// the recover flag). Bound, donor tries and donor timeout only: it never
    /// changes a merge, so it is not in the semantic profile hash.
    pub recovery: crate::recovery::RecoveryConfig,
    /// Send a rejoin catch-up and a recovery replay from the
    /// scheduler itself (the behavior before `resend.rs`): each fragment send
    /// waits for the learner's link, so a slow link stalls every round and
    /// lease. Off (default): a forwarder task per learner sends them while
    /// the scheduler serves rounds (bf16-downlink sessions too).
    /// Wire timing only, not in the profile hash.
    pub inline_resend: bool,
    /// Send each published fragment to every learner from the
    /// scheduler, waiting on each learner's link (the behavior before the
    /// slow-downlink spill): one slow downlink then stalls every round and
    /// PULL. Off (default): a broadcast that does not fit in a learner's send
    /// queues now goes to that learner's forwarder (`BulkResends::spill`).
    /// The same holds for the initial cut (`broadcast_initial_cut`)
    /// and the final cut (one send task per learner,
    /// `finalize_learners_after`); this flag restores the old in-turn sends
    /// of both. Wire timing only, not in the profile hash.
    pub inline_broadcast: bool,
    /// How rounds that the exact fold cannot reproduce (partial
    /// quorum, token weights) reduce pushes.  Numerics only (the result is
    /// within f32 rounding of the buffered merge), so not in the profile
    /// hash; Buffered keeps the historical bits.
    pub weighted_fold: crate::fold::WeightedFoldMode,
    /// This process's slice of a fragment-sharded head.  Default is
    /// unsharded and changes nothing.
    pub shard: crate::shard::ShardPlan,
    /// MoE: weight each expert tensor of a push by the tokens the island
    /// routed to that expert during the outer interval (see
    /// `protocol::decode_expert_tags`). Every HELLO must declare the matching
    /// session flag. Off keeps the wire bytes and the merge unchanged.
    pub expert_token_weights: bool,
    /// The final cut carries the version manifest only (no f32 fragments):
    /// an island acknowledges once it has the final versions, and the final
    /// parameters stay in this syncer's checkpoint / final state. Islands
    /// must expect it, so it is in the semantic profile hash (appended only
    /// when on). Off sends every final fragment to every island.
    pub final_cut_manifest_only: bool,
    /// A late delta carried into a round (async rounds, `LateCarry`) answers
    /// that round for its expected island: it counts towards quorum and the
    /// all-answered check. The carry spends the island's anchor, so without
    /// this a quorum-1 round holding only carried deltas waits for the
    /// slowest island. Off keeps carries outside quorum (the historical RL
    /// async rule). In the semantic profile hash (appended only when on).
    pub carry_answers_round: bool,
    /// Task dispenser (`dispense.rs`): islands claim the rows they
    /// train over TASK_* connections. Hands out data only, never changes a
    /// merge, so it is not in the semantic profile hash. None: off.
    pub dispense: Option<crate::dispense::DispenseConfig>,
    /// JSONL log of every dispenser event (`task-dispense.jsonl`).
    pub dispense_log: Option<std::path::PathBuf>,
    /// Most receive-only subscribers connected at once; 0 = off
    /// (SUBSCRIBE is refused). Subscribers never change a merge, so this is
    /// not in the semantic profile hash.
    pub max_subscribers: u32,
    /// Limits of the sample relay (`sample_relay.rs`); None = off
    /// (RELAY_HELLO is refused). Not in the semantic profile hash.
    pub sample_relay: Option<crate::sample_relay::RelayConfig>,
    /// Lease of the shared member table (`members.rs`) when the task
    /// dispenser is off (`--dispense-lease-s`; with the dispenser its lease
    /// is the table's). Used by the subscribers and the relay producers.
    pub member_lease: Duration,
    /// Transport-layer TLS configuration (`plain` by default; `mtls` opt-in).
    /// Transport-only, deliberately excluded from the semantic profile hash.
    pub tls: crate::tls::ServerTlsConfig,
    /// Linux `TCP_NOTSENT_LOWAT` in bytes applied to accepted sockets before
    /// any TLS handshake (0 = off). Transport-only, not in the profile hash.
    pub tcp_notsent_lowat: u32,
    /// Optional bind IP for the inbound TCP listener (`None` keeps `0.0.0.0`;
    /// e.g. `127.0.0.1` allows coexisting local direct connections with an
    /// outbound `yeto-fabric` reverse pool). Transport-only, not in the profile hash.
    pub inbound_bind: Option<std::net::IpAddr>,
    /// Disable the inbound TCP listener completely (0 inbound ports); requires
    /// `outbound` to be configured. Transport-only, not in the profile hash.
    pub no_inbound_listener: bool,
    /// Optional outbound `yeto-fabric` mTLS + Yamux reverse-registration pool.
    /// Transport-only, deliberately excluded from the semantic profile hash.
    pub outbound: Option<crate::outbound::OutboundConfig>,
}

// v2 drops `resume`: it is how a run (re)starts, not its semantics, so a
// restarted syncer keeps the hash every island already carries in HELLO.
const SEMANTIC_PROFILE_DOMAIN: &[u8] = b"yeto-syncer-semantic-profile-v2\0";
const DELAYED_NESTEROV_PROFILE_DOMAIN: &[u8] = b"yeto-syncer-delayed-nesterov-v1\0";
const EXPERT_TOKEN_WEIGHTS_PROFILE_DOMAIN: &[u8] = b"yeto-syncer-expert-token-weights-v1\0";
const FINAL_CUT_MANIFEST_ONLY_PROFILE_DOMAIN: &[u8] = b"yeto-syncer-final-cut-manifest-only-v1\0";
const CARRY_ANSWERS_ROUND_PROFILE_DOMAIN: &[u8] = b"yeto-syncer-carry-answers-round-v1\0";
const GRACE_FLOOR_PROFILE_DOMAIN: &[u8] = b"yeto-syncer-grace-floor-v1\0";
const TERMINAL_GRACE_PROFILE_DOMAIN: &[u8] = b"yeto-syncer-terminal-grace-v1\0";
const EVAL_CHECKPOINTS_PROFILE_DOMAIN: &[u8] = b"yeto-syncer-eval-checkpoints-v1\0";

impl Config {
    /// Canonical identity of every launch field that can affect merging,
    /// scheduling, or recovery. Listener ports and concrete output paths are
    /// deliberately excluded; checkpoint *enablement* remains included.
    pub fn semantic_profile_hash(&self) -> [u8; 32] {
        let mut encoded = Vec::with_capacity(160);
        encoded.extend_from_slice(SEMANTIC_PROFILE_DOMAIN);
        encoded.extend_from_slice(&self.learners.to_le_bytes());
        encoded.extend_from_slice(&self.quorum.to_le_bytes());
        encoded.extend_from_slice(&self.grace_ms.to_le_bytes());
        encoded.extend_from_slice(&self.grace_gamma.to_bits().to_le_bytes());
        encoded.extend_from_slice(&self.grace_tau.to_bits().to_le_bytes());
        encoded.extend_from_slice(&self.pipeline.to_le_bytes());
        encoded.extend_from_slice(&self.min_round_interval_ms.to_le_bytes());
        encoded.extend_from_slice(&self.sync_interval_steps.to_bits().to_le_bytes());
        encoded.push(u8::from(self.delta_correction));
        encoded.extend_from_slice(&self.quorum_timeout_s.to_le_bytes());
        encoded.extend_from_slice(&self.final_ack_timeout_s.to_le_bytes());
        encoded.extend_from_slice(&self.total_steps.to_le_bytes());
        encode_optional_u32(&mut encoded, self.policy_sweep_fragments);
        encoded.extend_from_slice(&self.outer_lr.to_bits().to_le_bytes());
        encoded.extend_from_slice(&self.outer_momentum.to_bits().to_le_bytes());
        encoded.push(u8::from(self.checkpoint_path.is_some()));
        encoded.extend_from_slice(&self.checkpoint_every.to_le_bytes());
        encoded.push(u8::from(self.mark_final_checkpoint));
        encode_optional_u64(&mut encoded, self.learner_budget_steps);
        encode_optional_u64(&mut encoded, self.max_base_lag);
        encoded.push(match self.learner_weight {
            LearnerWeight::Tokens2OverSteps => 0,
            LearnerWeight::Equal => 1,
        });
        encoded.push(u8::from(self.require_profile_binding));
        // Appended only when set, so plain-Nesterov hashes stay unchanged.
        if let Some(period) = self.outer_delayed_nesterov_period {
            encoded.extend_from_slice(DELAYED_NESTEROV_PROFILE_DOMAIN);
            encoded.extend_from_slice(&period.to_le_bytes());
        }
        // Appended only when on, so every existing hash stays unchanged.
        if self.expert_token_weights {
            encoded.extend_from_slice(EXPERT_TOKEN_WEIGHTS_PROFILE_DOMAIN);
        }
        // Appended only when on, so every existing hash stays unchanged.
        if self.final_cut_manifest_only {
            encoded.extend_from_slice(FINAL_CUT_MANIFEST_ONLY_PROFILE_DOMAIN);
        }
        // Appended only when a floor is on, so every existing hash stays unchanged.
        if self.grace_min_ms > 0 || self.grace_arrival_quantile > 0.0 {
            encoded.extend_from_slice(GRACE_FLOOR_PROFILE_DOMAIN);
            encoded.extend_from_slice(&self.grace_min_ms.to_le_bytes());
            encoded.extend_from_slice(&self.grace_arrival_quantile.to_bits().to_le_bytes());
        }
        // Appended only when on, so every existing hash stays unchanged.
        if self.terminal_grace_ms > 0 {
            encoded.extend_from_slice(TERMINAL_GRACE_PROFILE_DOMAIN);
            encoded.extend_from_slice(&self.terminal_grace_ms.to_le_bytes());
        }
        // Evaluation checkpoints change no merge, but a step that comes due
        // during the previous write stalls the scheduler, and the list sits
        // beside the checkpoint settings above. Appended only when set, so
        // every existing hash stays unchanged.
        if !self.checkpoint_at_steps.is_empty() {
            encoded.extend_from_slice(EVAL_CHECKPOINTS_PROFILE_DOMAIN);
            encoded.extend_from_slice(&(self.checkpoint_at_steps.len() as u64).to_le_bytes());
            for step in &self.checkpoint_at_steps {
                encoded.extend_from_slice(&step.to_le_bytes());
            }
        }
        // Appended only when on, so every existing hash stays unchanged.
        if self.carry_answers_round {
            encoded.extend_from_slice(CARRY_ANSWERS_ROUND_PROFILE_DOMAIN);
        }
        Sha256::digest(encoded).into()
    }
}

fn encode_optional_u32(encoded: &mut Vec<u8>, value: Option<u32>) {
    match value {
        None => encoded.push(0),
        Some(value) => {
            encoded.push(1);
            encoded.extend_from_slice(&value.to_le_bytes());
        }
    }
}

fn encode_optional_u64(encoded: &mut Vec<u8>, value: Option<u64>) {
    match value {
        None => encoded.push(0),
        Some(value) => {
            encoded.push(1);
            encoded.extend_from_slice(&value.to_le_bytes());
        }
    }
}

struct OutFrame {
    msg_type: u8,
    parts: Vec<bytes::Bytes>,
    /// Signalled once the writer task has written the frame to the socket.
    written: Option<tokio::sync::oneshot::Sender<()>>,
}

#[derive(Debug)]
struct OutboundStreamClosed {
    member: Member,
}

impl std::fmt::Display for OutboundStreamClosed {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "learner {} generation {} outbound stream closed",
            self.member.learner_id, self.member.generation
        )
    }
}

impl std::error::Error for OutboundStreamClosed {}

struct PartialMsg {
    /// First chunk of this message (upload start, for PushTransfer).
    started: Instant,
    buf: Vec<u8>,
    filled: usize,
    ranges: Vec<(usize, usize)>,
}


struct Group {
    member: Member,
    dtype: u8,
    /// PUSH_FRAGMENT carries the routed-token tag block (HELLO flag).
    expert_tokens: bool,
    layout: Layout,
    layout_fingerprint: [u8; 32],
    session_contract_hash: [u8; 32],
    num_streams: u16,
    max_init_payload: u64,
    max_push_payload: u64,
    max_chunked_inner: u64,
    control: mpsc::Sender<OutFrame>,
    data: Mutex<HashMap<u16, mpsc::Sender<OutFrame>>>,
    msg_id: AtomicU64,
    rr: AtomicUsize,
    reasm: Mutex<HashMap<u64, PartialMsg>>,
    /// Wire bytes of this learner (shared by every generation of the learner).
    wire: Arc<WireCounter>,
    /// Data-stream readers still running for this generation.
    readers: Arc<ReaderGate>,
}

/// Counts the data-stream read loops of one generation, so its
/// `Event::Disconnected` is sent only after the last of them has queued its
/// events (a PUSH split into chunks over the data streams).
#[derive(Debug)]
struct ReaderGate {
    /// Running readers and whether the control connection has closed (no
    /// reader may start after that).
    state: Mutex<(usize, bool)>,
    active: tokio::sync::watch::Sender<usize>,
    /// The control connection has queued this generation's `Event::Hello`.
    /// The group is in the registry a moment before that; a data stream
    /// that read an INIT_PARAMS in between would queue its `Event::Init`
    /// ahead of the HELLO, and the coordinator stops on "INIT before HELLO".
    hello_queued: std::sync::atomic::AtomicBool,
}

impl Default for ReaderGate {
    fn default() -> Self {
        Self {
            state: Mutex::new((0, false)),
            active: tokio::sync::watch::channel(0).0,
            hello_queued: std::sync::atomic::AtomicBool::new(false),
        }
    }
}

impl ReaderGate {
    fn hello_queued(&self) -> bool {
        self.hello_queued.load(std::sync::atomic::Ordering::Acquire)
    }

    fn mark_hello_queued(&self) {
        self.hello_queued.store(true, std::sync::atomic::Ordering::Release);
    }

    /// Admit one data-stream reader; None once the control connection closed.
    fn enter(self: &Arc<Self>) -> Option<ReaderGuard> {
        let mut state = self.state.lock().unwrap();
        if state.1 {
            return None;
        }
        state.0 += 1;
        self.active.send_replace(state.0);
        Some(ReaderGuard(self.clone()))
    }

    /// Refuse new readers and wait (bounded) until the running ones exit.
    /// False if some reader still runs at the deadline.
    async fn close_and_wait(&self, timeout: Duration) -> bool {
        let mut active = {
            let mut state = self.state.lock().unwrap();
            state.1 = true;
            self.active.subscribe()
        };
        tokio::time::timeout(timeout, active.wait_for(|count| *count == 0))
            .await
            .is_ok_and(|result| result.is_ok())
    }
}

/// Held by a running data-stream reader; dropping it leaves the gate.
struct ReaderGuard(Arc<ReaderGate>);

impl Drop for ReaderGuard {
    fn drop(&mut self) {
        let mut state = self.0.state.lock().unwrap();
        state.0 -= 1;
        self.0.active.send_replace(state.0);
    }
}

impl Group {
    async fn send_small(&self, msg_type: u8, payload: bytes::Bytes) -> Result<()> {
        self.control
            .send(OutFrame {
                msg_type,
                parts: vec![payload],
                written: None,
            })
            .await
            .map_err(|_| {
                anyhow::anyhow!(
                    "learner {} generation {} control stream closed",
                    self.member.learner_id,
                    self.member.generation
                )
            })
    }

    fn chunk_streams(&self) -> Vec<mpsc::Sender<OutFrame>> {
        let mut streams: Vec<(u16, mpsc::Sender<OutFrame>)> = self
            .data
            .lock()
            .unwrap()
            .iter()
            .map(|(index, sender)| (*index, sender.clone()))
            .collect();
        streams.sort_unstable_by_key(|(index, _)| *index);
        let mut streams: Vec<mpsc::Sender<OutFrame>> =
            streams.into_iter().map(|(_, sender)| sender).collect();
        if streams.is_empty() {
            streams.push(self.control.clone());
        }
        streams
    }

    /// Stream one model-sized tensor as CHUNK envelopes without ever
    /// materializing a complete encoded tensor or inner frame. The receiver
    /// observes exactly the same inner frame as `header + prefix + tensor`.
    async fn send_tensor_large(
        &self,
        msg_type: u8,
        prefix: &[u8],
        dtype: u8,
        values: &[f32],
    ) -> Result<()> {
        self.send_tensor_large_chunked(msg_type, prefix, dtype, values, CHUNK_SIZE)
            .await
    }

    async fn send_tensor_large_chunked(
        &self,
        msg_type: u8,
        prefix: &[u8],
        dtype: u8,
        values: &[f32],
        chunk_size: usize,
    ) -> Result<()> {
        let frame = TensorFrame::new(msg_type, prefix, dtype, values, chunk_size)?;
        let streams = self.chunk_streams();

        let msg_id = self.msg_id.fetch_add(1, Ordering::Relaxed);
        for index in 0..frame.chunks() {
            let chunk = frame.chunk(msg_id, index)?;
            let idx = self.rr.fetch_add(1, Ordering::Relaxed) % streams.len();
            streams[idx]
                .send(chunk)
                .await
                .map_err(|_| OutboundStreamClosed {
                    member: self.member,
                })?;
        }
        Ok(())
    }

    /// Queue one tensor frame like `send_tensor_large`, but only
    /// when every chunk fits in the writer queues now: the permits of all
    /// chunks are reserved first, so this never waits on the learner's link.
    /// `Ok(false)`: it does not fit and nothing was queued. A closed stream
    /// is `OutboundStreamClosed`, as for `send_tensor_large`.
    fn try_send_tensor_now(
        &self,
        msg_type: u8,
        prefix: &[u8],
        dtype: u8,
        values: &[f32],
    ) -> Result<bool> {
        self.try_send_tensor_now_chunked(msg_type, prefix, dtype, values, CHUNK_SIZE)
    }

    fn try_send_tensor_now_chunked(
        &self,
        msg_type: u8,
        prefix: &[u8],
        dtype: u8,
        values: &[f32],
        chunk_size: usize,
    ) -> Result<bool> {
        let frame = TensorFrame::new(msg_type, prefix, dtype, values, chunk_size)?;
        let streams = self.chunk_streams();
        let chunks = frame.chunks();
        // Chunk i goes to stream (first + i) % n, as in send_tensor_large.
        let first = self.rr.load(Ordering::Relaxed) % streams.len();
        let mut permits = Vec::with_capacity(streams.len());
        for (offset, stream) in streams.iter().enumerate() {
            let slot = (offset + streams.len() - first) % streams.len();
            let count = chunks / streams.len() + usize::from(slot < chunks % streams.len());
            match stream.try_reserve_many(count) {
                Ok(reserved) => permits.push(reserved),
                Err(mpsc::error::TrySendError::Full(())) => return Ok(false),
                Err(mpsc::error::TrySendError::Closed(())) => {
                    return Err(OutboundStreamClosed { member: self.member }.into())
                }
            }
        }
        self.rr.fetch_add(chunks, Ordering::Relaxed);
        let msg_id = self.msg_id.fetch_add(1, Ordering::Relaxed);
        for index in 0..chunks {
            let chunk = frame.chunk(msg_id, index)?;
            let idx = (first + index) % streams.len();
            let permit = permits[idx].next().context("reserved chunk permit missing")?;
            permit.send(chunk);
        }
        Ok(true)
    }

    /// Whether a tensor frame of `chunks` CHUNK envelopes fits in
    /// this learner's writer queues now, only after they drain, or never (a
    /// stream would get more chunks than its queue holds, so
    /// `try_send_tensor_now` can never take it).
    fn queue_room(&self, chunks: usize) -> QueueRoom {
        let streams = self.chunk_streams();
        let per_stream = chunks.div_ceil(streams.len());
        let mut room = QueueRoom::Now;
        for stream in &streams {
            if per_stream > stream.max_capacity() {
                return QueueRoom::Never;
            }
            if stream.capacity() < per_stream {
                room = QueueRoom::Later;
            }
        }
        room
    }

    /// The writer queues could take a frame of `chunks` CHUNK
    /// envelopes now, or are empty when such a frame never fits.
    fn queue_settled(&self, chunks: usize) -> bool {
        let streams = self.chunk_streams();
        let per_stream = chunks.div_ceil(streams.len());
        streams
            .iter()
            .all(|stream| stream.capacity() >= per_stream.min(stream.max_capacity()))
    }

    /// The number of data streams the chunks are spread over.
    fn chunk_stream_count(&self) -> usize {
        self.chunk_streams().len()
    }
}

/// Room in a learner's writer queues for one tensor frame
/// (`Group::queue_room`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QueueRoom {
    Now,
    Later,
    Never,
}

/// CHUNK envelopes of one BCAST/FINAL tensor frame (`TensorFrame`).
fn tensor_frame_chunks(prefix_len: usize, dtype: u8, values: usize) -> usize {
    (13 + prefix_len + tensor_nbytes(dtype, values).unwrap_or(0)).div_ceil(CHUNK_SIZE)
}

/// CHUNK envelopes of the largest broadcast frame of the owned
/// fragments (a FULL on a bf16-downlink session).
fn largest_bcast_chunks(st: &GlobalState) -> usize {
    let (prefix_len, dtype) = if st.downlink.is_some() {
        (crate::downlink::PREFIX_LEN, DTYPE_F32)
    } else {
        (12, bulk_dtype(st.wire_dtype))
    };
    st.owned_fragments()
        .map(|p| tensor_frame_chunks(prefix_len, dtype, st.params[p].len()))
        .max()
        .unwrap_or(0)
}

/// One model-sized tensor frame (`header + prefix + tensor`) cut into CHUNK
/// envelopes; a chunk is encoded only when it is taken.
struct TensorFrame<'a> {
    fixed: Vec<u8>,
    dtype: u8,
    values: &'a [f32],
    total: usize,
    chunk_size: usize,
}

impl<'a> TensorFrame<'a> {
    fn new(msg_type: u8, prefix: &[u8], dtype: u8, values: &'a [f32], chunk_size: usize) -> Result<Self> {
        if chunk_size == 0 {
            bail!("tensor chunk size must be positive");
        }
        let tensor_len = tensor_nbytes(dtype, values.len())?;
        let payload_len = prefix
            .len()
            .checked_add(tensor_len)
            .context("tensor frame payload length overflow")?;
        let total = 13usize
            .checked_add(payload_len)
            .context("tensor inner-frame length overflow")?;
        let payload_len_u64 = u64::try_from(payload_len).context("tensor payload is too large")?;
        u64::try_from(total).context("tensor inner frame is too large")?;

        let mut fixed = Vec::new();
        fixed
            .try_reserve_exact(13 + prefix.len())
            .context("cannot allocate tensor frame prefix")?;
        fixed.extend_from_slice(&MAGIC.to_le_bytes());
        fixed.push(msg_type);
        fixed.extend_from_slice(&payload_len_u64.to_le_bytes());
        fixed.extend_from_slice(prefix);
        Ok(Self { fixed, dtype, values, total, chunk_size })
    }

    fn chunks(&self) -> usize {
        self.total.div_ceil(self.chunk_size)
    }

    /// The CHUNK envelope `index` of message `msg_id`.
    fn chunk(&self, msg_id: u64, index: usize) -> Result<OutFrame> {
        let offset = index * self.chunk_size;
        let end = offset.saturating_add(self.chunk_size).min(self.total);
        let fixed = &self.fixed;
        let mut chunk = Vec::new();
        chunk
            .try_reserve_exact(end - offset)
            .context("cannot allocate tensor wire chunk")?;
        if offset < fixed.len() {
            chunk.extend_from_slice(&fixed[offset..end.min(fixed.len())]);
        }
        if end > fixed.len() {
            let tensor_start = offset.saturating_sub(fixed.len());
            let tensor_end = end - fixed.len();
            append_tensor_bytes(
                self.dtype,
                self.values,
                tensor_start,
                tensor_end - tensor_start,
                &mut chunk,
            )?;
        }
        debug_assert_eq!(chunk.len(), end - offset);

        let mut head = Vec::with_capacity(24);
        head.extend_from_slice(&msg_id.to_le_bytes());
        head.extend_from_slice(&(self.total as u64).to_le_bytes());
        head.extend_from_slice(&(offset as u64).to_le_bytes());
        Ok(OutFrame {
            msg_type: MSG_CHUNK,
            parts: vec![bytes::Bytes::from(head), bytes::Bytes::from(chunk)],
            written: None,
        })
    }
}

fn append_tensor_bytes(
    dtype: u8,
    values: &[f32],
    byte_offset: usize,
    byte_len: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    let width = match dtype {
        DTYPE_F32 => 4,
        DTYPE_BF16 => 2,
        _ => bail!("unknown dtype {dtype}"),
    };
    let tensor_len = tensor_nbytes(dtype, values.len())?;
    let byte_end = byte_offset
        .checked_add(byte_len)
        .context("tensor byte range overflow")?;
    if byte_end > tensor_len {
        bail!("tensor byte range exceeds encoded length");
    }
    out.try_reserve_exact(byte_len)
        .context("cannot allocate encoded tensor chunk")?;
    if byte_len == 0 {
        return Ok(());
    }
    let first = byte_offset / width;
    let last = byte_end.div_ceil(width);
    // Values cut by the range ends go byte by byte; the whole values between
    // them are encoded in one pass (a broadcast chunk is 4 MiB, and the
    // per-value slicing alone held a forwarder to ~0.4 GB/s).
    let first_whole = byte_offset.div_ceil(width).min(last);
    let last_whole = (byte_end / width).max(first_whole);
    append_value_bytes(dtype, width, values, first..first_whole, byte_offset, byte_end, out);
    let whole = &values[first_whole..last_whole];
    let start = out.len();
    out.resize(start + whole.len() * width, 0);
    let dst = &mut out[start..];
    match dtype {
        DTYPE_F32 => {
            for (d, value) in dst.chunks_exact_mut(4).zip(whole) {
                d.copy_from_slice(&value.to_le_bytes());
            }
        }
        DTYPE_BF16 => {
            for (d, value) in dst.chunks_exact_mut(2).zip(whole) {
                d.copy_from_slice(&half::bf16::from_f32(*value).to_bits().to_le_bytes());
            }
        }
        _ => unreachable!(),
    }
    append_value_bytes(dtype, width, values, last_whole..last, byte_offset, byte_end, out);
    Ok(())
}

/// The bytes of `values[range]` that fall in `byte_offset..byte_end`.
fn append_value_bytes(
    dtype: u8,
    width: usize,
    values: &[f32],
    range: std::ops::Range<usize>,
    byte_offset: usize,
    byte_end: usize,
    out: &mut Vec<u8>,
) {
    let first = range.start;
    for (index, value) in values[range].iter().enumerate() {
        let value_index = first + index;
        let value_start = value_index * width;
        let start = byte_offset.saturating_sub(value_start);
        let end = (byte_end - value_start).min(width);
        match dtype {
            DTYPE_F32 => out.extend_from_slice(&value.to_le_bytes()[start..end]),
            DTYPE_BF16 => {
                let bytes = half::bf16::from_f32(*value).to_bits().to_le_bytes();
                out.extend_from_slice(&bytes[start..end]);
            }
            _ => unreachable!(),
        }
    }
}

/// One receive-only subscriber connection (`subscriber.rs`).
struct SubscriberConn {
    group: Arc<Group>,
    subscriber_id: u32,
    /// The sampler process's member (`members.rs`): wire id and the
    /// incarnation of its SUBSCRIBE trailer.
    holder: crate::members::Holder,
    pending: Mutex<crate::subscriber::Pending>,
    notify: tokio::sync::Notify,
    /// Set at SUBSCRIBE: the next publish offers every fragment.
    needs_snapshot: std::sync::atomic::AtomicBool,
    closed: std::sync::atomic::AtomicBool,
    sent_fragments: AtomicU64,
}

impl SubscriberConn {
    fn close(&self) {
        self.closed.store(true, Ordering::Release);
        self.notify.notify_one();
    }

    fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }
}

/// Every subscriber connection of this syncer, by subscriber id.
struct SubscriberHub {
    max: u32,
    /// The syncer's shared member table (subscribers are members).
    members: crate::members::SharedMembers,
    conns: Mutex<HashMap<u32, Arc<SubscriberConn>>>,
    /// Groups of SUBSCRIBE connections still waiting for the session (their
    /// data streams may already attach).
    waiting: Mutex<HashMap<Member, Arc<Group>>>,
    /// The newest published version of every fragment (cheap `Arc` copies of
    /// the scheduler's masters), offered to a subscriber at SUBSCRIBE. Without
    /// it a new subscriber waited for the next merge, and a run whose merges
    /// wait on that subscriber's groups (a replacement sampler on a stale base
    /// under the trainer's policy-age gate) never merged again.
    latest: Mutex<Option<(Vec<u64>, Vec<Arc<Vec<f32>>>)>>,
}

impl SubscriberHub {
    fn new(max: u32, members: crate::members::SharedMembers) -> Self {
        SubscriberHub {
            max,
            members,
            conns: Mutex::new(HashMap::new()),
            waiting: Mutex::new(HashMap::new()),
            latest: Mutex::new(None),
        }
    }

    /// Keep the state's fragment versions for the next SUBSCRIBE.
    fn remember(&self, st: &GlobalState) {
        *self.latest.lock().unwrap() = Some((st.versions.clone(), st.params.clone()));
    }

    /// Offer the newest published version of every fragment to a just
    /// registered subscriber (the snapshot a publish would otherwise send).
    /// Nothing before the first publish or resume: the subscriber then serves
    /// its base and the next publish sends the snapshot.
    fn offer_latest(&self, conn: &Arc<SubscriberConn>) {
        let latest = self.latest.lock().unwrap();
        let Some((versions, params)) = latest.as_ref() else {
            return;
        };
        let mut queued = false;
        {
            let mut pending = conn.pending.lock().unwrap();
            for q in 0..params.len() {
                if conn.group.layout.fragments.get(q).and_then(|f| f.numel().ok()) == Some(params[q].len()) {
                    queued |= pending.offer(q, versions[q], params[q].clone());
                }
            }
            conn.needs_snapshot.store(false, Ordering::Release);
        }
        if queued {
            conn.notify.notify_one();
        }
    }

    /// The `fenced:` text when the member table retired `holder`.
    fn fenced(&self, holder: crate::members::Holder) -> Option<String> {
        let members = self.members.lock().unwrap();
        members
            .is_retired(holder)
            .then(|| format!("{} {}", crate::subscriber::FENCED_PREFIX, members.fenced_text(holder)))
    }

    /// Register a connection; a live older connection of the same id is
    /// closed (the newer generation wins, like a learner reconnect; an
    /// older incarnation was retired by the member join and is told so).
    fn register(&self, conn: Arc<SubscriberConn>) {
        let old = self.conns.lock().unwrap().insert(conn.subscriber_id, conn.clone());
        if let Some(old) = old {
            old.close();
        }
    }

    fn remove(&self, conn: &Arc<SubscriberConn>) {
        conn.close();
        let mut conns = self.conns.lock().unwrap();
        if conns.get(&conn.subscriber_id).is_some_and(|c| Arc::ptr_eq(c, conn)) {
            conns.remove(&conn.subscriber_id);
        }
    }

    fn group(&self, member: Member) -> Option<Arc<Group>> {
        if let Some(group) = self.waiting.lock().unwrap().get(&member) {
            return Some(group.clone());
        }
        let id = member.learner_id & !crate::subscriber::SUBSCRIBER_ID_BIT;
        self.conns
            .lock()
            .unwrap()
            .get(&id)
            .filter(|c| c.group.member == member)
            .map(|c| c.group.clone())
    }

    /// Connected subscribers other than `subscriber_id` (a reconnect of the
    /// same id replaces its old connection, so it does not count).
    fn live_others(&self, subscriber_id: u32) -> usize {
        self.conns.lock().unwrap().keys().filter(|id| **id != subscriber_id).count()
    }

    fn live(&self) -> Vec<Arc<SubscriberConn>> {
        self.conns.lock().unwrap().values().cloned().collect()
    }

    /// Offer a fragment version to every subscriber (no await: the
    /// scheduler never waits for a subscriber link). New subscribers also get
    /// every other fragment at its current version.
    fn publish(&self, st: &GlobalState, p: usize) {
        self.remember(st);
        for conn in self.live() {
            if conn.is_closed() {
                continue;
            }
            let mut queued = false;
            {
                let mut pending = conn.pending.lock().unwrap();
                if conn.needs_snapshot.swap(false, Ordering::AcqRel) {
                    for q in 0..st.params.len() {
                        if conn.group.layout.fragments.get(q).and_then(|f| f.numel().ok()) == Some(st.params[q].len()) {
                            queued |= pending.offer(q, st.versions[q], st.params[q].clone());
                        }
                    }
                }
                queued |= pending.offer(p, st.versions[p], st.params[p].clone());
            }
            if queued {
                conn.notify.notify_one();
            }
        }
    }

    /// End of the run: tell every subscriber, let the notices reach the
    /// sockets, then close the connections. Closing right after the
    /// send let a subscriber see its data streams end before the notice and
    /// redial a finished head.
    async fn finish(&self) {
        let conns = self.live();
        for conn in &conns {
            let _ = tokio::time::timeout(
                Duration::from_secs(5),
                conn.group.send_small(
                    MSG_ERROR,
                    bytes::Bytes::from_static(crate::subscriber::RUN_FINISHED.as_bytes()),
                ),
            )
            .await;
        }
        if !conns.is_empty() {
            // Let the writer tasks flush the ERROR before the connections close.
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
        for conn in &conns {
            conn.close();
        }
        if !conns.is_empty() {
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }
}

/// Send pending fragment versions to one subscriber at its link's pace.
async fn subscriber_forwarder(conn: Arc<SubscriberConn>) {
    loop {
        if conn.is_closed() {
            return;
        }
        let next = conn.pending.lock().unwrap().pop();
        let Some((p, version, values)) = next else {
            conn.notify.notified().await;
            continue;
        };
        let prefix = crate::subscriber::bcast_prefix(p, version);
        if let Err(error) = conn
            .group
            .send_tensor_large(MSG_BCAST_FRAGMENT, &prefix, DTYPE_BF16, &values)
            .await
        {
            warn!(
                subscriber = conn.subscriber_id,
                generation = conn.group.member.generation,
                fragment = p,
                "subscriber send failed: {error:#}"
            );
            conn.close();
            return;
        }
        drop(values);
        let sent = conn.sent_fragments.fetch_add(1, Ordering::Relaxed) + 1;
        if sent % 64 == 1 {
            let pending = conn.pending.lock().unwrap();
            info!(
                subscriber = conn.subscriber_id,
                fragment = p,
                version,
                sent,
                pending = pending.len(),
                coalesced = pending.coalesced,
                "subscriber fragment sent"
            );
        }
    }
}

/// A subscriber stream accepts only HEARTBEAT (renews the member's lease)
/// and LEAVE (ignored); the connection ends at EOF, on any other frame, when
/// the hub closes it, or when the member table retires its member (then it
/// is told `fenced: subscriber ...` first).
async fn subscriber_read_loop(
    rd: &mut (impl tokio::io::AsyncReadExt + Unpin),
    conn: &Arc<SubscriberConn>,
    hub: &SubscriberHub,
) -> Result<()> {
    loop {
        let read = read_frame_limited(rd, |msg_type| match msg_type {
            MSG_HEARTBEAT => Ok(12),
            MSG_LEAVE => Ok(5),
            other => bail!("a subscriber may not send message type {other}"),
        });
        let frame = tokio::select! {
            frame = read => frame,
            fenced = async {
                loop {
                    if let Some(message) = hub.fenced(conn.holder) {
                        break Some(message);
                    }
                    if conn.is_closed() {
                        break None;
                    }
                    tokio::time::sleep(Duration::from_millis(200)).await;
                }
            } => return subscriber_fenced(conn, fenced).await,
        };
        match frame {
            Ok(frame) => {
                if frame.msg_type == MSG_HEARTBEAT {
                    let renewed = {
                        let mut members = hub.members.lock().unwrap();
                        let now = Instant::now();
                        members.expire(now);
                        members.touch(conn.holder, now)
                    };
                    if !renewed {
                        return subscriber_fenced(conn, hub.fenced(conn.holder)).await;
                    }
                }
            }
            Err(error) if error.downcast_ref::<std::io::Error>().is_some() => return Ok(()),
            Err(error) => return Err(error),
        }
    }
}

/// Close a subscriber connection; with a `fenced:` text, send it first.
async fn subscriber_fenced(conn: &Arc<SubscriberConn>, fenced: Option<String>) -> Result<()> {
    let Some(message) = fenced else {
        conn.close();
        return Ok(());
    };
    info!(subscriber = conn.subscriber_id, incarnation = conn.holder.incarnation, "{message}");
    let _ = tokio::time::timeout(
        Duration::from_secs(5),
        conn.group.send_small(MSG_ERROR, bytes::Bytes::from(message.clone().into_bytes())),
    )
    .await;
    conn.close();
    // Let the writer task flush the ERROR before the socket is dropped.
    tokio::time::sleep(Duration::from_millis(100)).await;
    bail!(message)
}

enum Event {
    Fatal {
        metric: &'static str,
        message: String,
    },
    Hello {
        group: Arc<Group>,
    },
    Init {
        member: Member,
        fragment_id: u32,
        values: Vec<f32>,
        /// SHA-256 of the INIT_PARAMS tensor bytes as received.
        sha256: [u8; 32],
    },
    /// Local-init startup: the island's per-fragment INIT digests.
    InitDigest {
        member: Member,
        digests: InitDigests,
    },
    Push {
        member: Member,
        push: Push,
    },
    Heartbeat {
        member: Member,
        local_step: u64,
    },
    FinalAck {
        member: Member,
        global_step: u64,
    },
    BudgetDone {
        member: Member,
        local_steps: u64,
    },
    Disconnected {
        member: Member,
    },
    /// The island announced why it leaves; its disconnect follows.
    Leave {
        member: Member,
        reason: u8,
    },
    /// A peer-recovery control message (`recovery.rs`).
    Recovery {
        member: Member,
        msg: RecoveryMsg,
    },
}

enum RecoveryMsg {
    /// Donor -> syncer.
    SnapshotReady(recovery::SnapshotReady),
    /// Recovering island -> syncer: versions held after the restore.
    Restored(Option<Vec<u64>>),
    /// Recovering island -> syncer: the named source did not work.
    Failed(String),
}

struct Push {
    learner_id: u32,
    fragment_id: u32,
    global_step: u64,
    round_attempt: u32,
    base_version: u64,
    local_step: u64,
    c_steps: u32,
    c_tokens: u64,
    /// Signed outer gradient `raw_anchor - local`, converted exactly once
    /// from the learner's wire delta `local - raw_anchor`.
    outer_gradient: Vec<f32>,
    /// Expert token weights: the per-tensor merge scale of this push (see
    /// `protocol::decode_expert_tags`); `None` when the option is off.
    tensor_scales: Option<Vec<f64>>,
    /// The learner's wire payload, kept only while it is smaller than the
    /// decoded gradient, so a late push queued for its fragment's next
    /// round (`LateCarry`) can drop `outer_gradient` and wait as wire bytes.
    wire: Option<PushWire>,
    transfer: PushTransfer,
}

/// A PUSH_FRAGMENT delta payload as received (dtype, tensor segments, bytes).
struct PushWire {
    dtype: u8,
    segments: Vec<usize>,
    bytes: Vec<u8>,
}

impl Push {
    /// Keep only the wire bytes (a late push waiting ~F rounds: an int4
    /// payload is 1/7.5 of its f32 gradient). No-op without wire bytes.
    fn compress(&mut self) {
        if self.wire.is_some() {
            self.outer_gradient = Vec::new();
        }
    }

    /// A push that joins a round keeps its decoded gradient only: the wire
    /// copy exists for a push that waits in the late-carry queue.
    fn release_wire(&mut self) {
        self.wire = None;
    }

    /// Undo `compress`: decode the wire bytes exactly as on receipt, so the
    /// gradient is bit-identical to the one dropped.
    fn expand(&mut self) {
        if let Some(wire) = self.wire.take() {
            if self.outer_gradient.is_empty() {
                self.outer_gradient = decode_outer_gradient(&wire)
                    .expect("a push payload that decoded on receipt decodes again");
            }
        }
    }
}

/// `decode_outer_gradient` of `bytes` with `wire`'s dtype and segments.
fn decode_push_segments_to_gradient(wire: &PushWire, bytes: &[u8]) -> Result<Vec<f32>> {
    let mut outer_gradient = Vec::new();
    decode_push_segments(wire.dtype, bytes, &wire.segments, &mut outer_gradient)?;
    // Every wire dtype carries learner_delta = local - raw_anchor.
    // Merge math consumes the corresponding outer gradient with the
    // opposite sign and never reconstructs a full learner parameter.
    for value in &mut outer_gradient {
        *value = -*value;
    }
    Ok(outer_gradient)
}

/// The outer gradient `raw_anchor - local` of a push payload.
fn decode_outer_gradient(wire: &PushWire) -> Result<Vec<f32>> {
    decode_push_segments_to_gradient(wire, &wire.bytes)
}

/// When and how fast one PUSH_FRAGMENT reached the syncer (full-parameter
/// timing): `recv_seconds` runs from the first byte of the push (its first
/// chunk, or the frame header) to its last byte; `arrived_unix` is the wall
/// clock at the last byte. Written per responder on the event tape so a round
/// splits into upload, waiting for the slowest island, and merge.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PushTransfer {
    recv_seconds: f64,
    arrived_unix: f64,
}

#[derive(Clone, Debug, PartialEq)]
struct SessionSpec {
    dtype: u8,
    layout: Layout,
    layout_fingerprint: [u8; 32],
    session_contract_hash: [u8; 32],
    syncer_profile_hash: Option<[u8; 32]>,
    /// yeto-framework-decoupling 7.7c: "<vendor>-<card>" from the optional
    /// HELLO trailer; empty = not declared (older or generic clients).
    compat_group: String,
}

/// Magic of the optional HELLO compat_group trailer (after num_streams):
/// b"YCG1" | u32 length | utf-8. Older syncers refuse it (trailing bytes).
const HELLO_COMPAT_MAGIC: &[u8; 4] = b"YCG1";

struct ParsedHello {
    learner_id: u32,
    generation: u64,
    dtype: u8,
    layout: Layout,
    layout_fingerprint: [u8; 32],
    session_contract_hash: [u8; 32],
    syncer_profile_hash: Option<[u8; 32]>,
    num_streams: u16,
    max_init_payload: u64,
    max_push_payload: u64,
    compat_group: String,
    /// Optional trailer: syncer-epoch fence and the recover flag.
    ext: HelloExt,
}

#[derive(Default)]
struct RegistryState {
    /// The generation eligible for future rounds for each logical learner.
    current: HashMap<u32, Member>,
    /// Every still-connected generation, including one retained solely for
    /// a round that captured it before a reconnect or duplicate HELLO.
    groups: HashMap<Member, Arc<Group>>,
    /// Leases and fencing; admission runs under this registry lock.
    membership: Membership,
    /// Islands under peer recovery: registered (in `groups`) but kept out of
    /// `current`, so they get no pulls and no broadcasts until READY.
    recovering: HashMap<u32, Member>,
    /// Where the membership record (syncer epoch, retired generations) is
    /// persisted next to the checkpoint; None: not persisted.
    membership_record: Option<std::path::PathBuf>,
    /// The task dispenser; its record is a checkpoint sidecar.
    dispense: Option<Arc<crate::dispense_service::DispenseService>>,
    /// Receive-only subscribers (None: --max-subscribers 0). Kept
    /// apart from `current`/`groups`/`membership`, so no round, lease, final
    /// cut or status record ever sees them.
    subscribers: Option<Arc<SubscriberHub>>,
    /// Learners whose catch-up or recovery replay a forwarder
    /// task sends; publications offer them each version instead of sending.
    resends: HashMap<Member, Arc<ResendConn>>,
    /// Generations whose control connection closed but whose
    /// `Event::Disconnected` the scheduler has not handled yet, with how many
    /// such closes (one generation can reconnect and close again). Events it
    /// sent before closing (a PUSH) may still be queued, so a round that
    /// captured it must not be rebound to a replacement yet.
    closing: HashMap<Member, u32>,
}

#[derive(Debug, Eq, PartialEq)]
enum RegisterError {
    /// This exact generation is still connected.
    Duplicate,
    Fenced(AdmitError),
}

impl RegistryState {
    fn new(membership: Membership) -> Self {
        Self { membership, ..Self::default() }
    }

    /// Atomically register one control connection generation. Returning an
    /// error leaves every map untouched, so an identical concurrent HELLO
    /// cannot replace a live group and later remove it on disconnect, and a
    /// retired generation cannot come back.
    #[cfg(test)]
    fn register_group(
        &mut self,
        group: Arc<Group>,
        now: Instant,
    ) -> std::result::Result<(Option<Member>, Admission), RegisterError> {
        self.register_group_with(group, now, HelloExt::default())
    }

    /// `register_group` for a HELLO with its extension: the syncer-epoch
    /// fence runs first, and a recovering island is registered without
    /// joining `current` (the previous generation still leaves it).
    fn register_group_with(
        &mut self,
        group: Arc<Group>,
        now: Instant,
        ext: HelloExt,
    ) -> std::result::Result<(Option<Member>, Admission), RegisterError> {
        let member = group.member;
        if self.groups.contains_key(&member) {
            return Err(RegisterError::Duplicate);
        }
        self.membership.check_syncer_epoch(ext.syncer_epoch).map_err(RegisterError::Fenced)?;
        let admission = self.membership.admit(member, now).map_err(RegisterError::Fenced)?;
        self.groups.insert(member, group);
        let replaced = if ext.recover {
            self.recovering.insert(member.learner_id, member);
            self.current.remove(&member.learner_id)
        } else {
            self.recovering.remove(&member.learner_id);
            self.current.insert(member.learner_id, member)
        };
        self.persist_membership();
        Ok((replaced, admission))
    }

    /// The control connection of `member` closed.
    fn unregister(&mut self, member: Member) {
        self.groups.remove(&member);
        *self.closing.entry(member).or_insert(0) += 1;
        if self.current.get(&member.learner_id) == Some(&member) {
            self.current.remove(&member.learner_id);
        }
        if self.recovering.get(&member.learner_id) == Some(&member) {
            self.recovering.remove(&member.learner_id);
        }
        self.membership.depart(member);
        self.persist_membership();
    }

    /// The scheduler handled the `Event::Disconnected` of `member`: every
    /// event its connection sent before closing has been handled too.
    fn disconnect_handled(&mut self, member: Member) {
        if let Some(count) = self.closing.get_mut(&member) {
            *count -= 1;
            if *count == 0 {
                self.closing.remove(&member);
            }
        }
    }

    fn is_recovering(&self, member: Member) -> bool {
        self.recovering.get(&member.learner_id) == Some(&member)
    }

    /// Move a recovered island onto the roster. False if `member` is no
    /// longer the recovering generation.
    fn promote_recovered(&mut self, member: Member) -> bool {
        if !self.is_recovering(member) {
            return false;
        }
        self.recovering.remove(&member.learner_id);
        self.current.insert(member.learner_id, member);
        true
    }

    /// Write the membership record if its persisted part changed. A failed
    /// write only weakens fencing across a restart, so it is logged and the
    /// record stays pending: the next membership event writes it again.
    fn persist_membership(&mut self) {
        if !self.membership.take_dirty() {
            return;
        }
        if let Some(path) = &self.membership_record {
            if let Err(error) = write_membership_record(path, &self.membership.encode_persisted()) {
                warn!(path = %path.display(), "membership record write failed: {error:#}");
                self.membership.mark_dirty();
            }
        }
    }

    /// Remove members whose lease expired from future rounds. Their
    /// connections stay registered until they close, so rounds that already
    /// captured them keep a valid group, but they can no longer renew.
    fn expire_leases(&mut self, now: Instant) -> Vec<(Member, Option<Arc<Group>>)> {
        let expired = self.membership.expire(now);
        let expired = expired
            .into_iter()
            .map(|member| {
                if self.current.get(&member.learner_id) == Some(&member) {
                    self.current.remove(&member.learner_id);
                }
                if self.recovering.get(&member.learner_id) == Some(&member) {
                    self.recovering.remove(&member.learner_id);
                }
                (member, self.groups.get(&member).cloned())
            })
            .collect();
        self.persist_membership();
        expired
    }
}

/// The membership record lives next to the checkpoint.
fn membership_record_path(checkpoint: &std::path::Path) -> std::path::PathBuf {
    let mut name = checkpoint.as_os_str().to_owned();
    name.push(".membership");
    std::path::PathBuf::from(name)
}

fn write_membership_record(path: &std::path::Path, bytes: &[u8]) -> Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = std::path::PathBuf::from(tmp);
    // Durable before the rename: a power loss must not leave an empty
    // record that `--resume` then refuses to restore.
    let mut file = std::fs::File::create(&tmp)?;
    std::io::Write::write_all(&mut file, bytes)?;
    file.sync_all()?;
    drop(file);
    std::fs::rename(&tmp, path)?;
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(std::path::Path::new("."));
    std::fs::File::open(parent)?.sync_all()?;
    Ok(())
}

/// The task dispenser of `cfg`: restored from the record next to
/// the checkpoint on `--resume`, which retires every island process of the
/// record and puts their unreported positions back first.
fn initial_dispense(
    cfg: &Config,
    members: &crate::members::SharedMembers,
) -> Result<Option<Arc<crate::dispense_service::DispenseService>>> {
    let Some(dispense) = cfg.dispense.clone() else { return Ok(None) };
    if cfg.shard.index != 0 {
        bail!("--dispense runs on shard 0 of a sharded head only");
    }
    let record = cfg.checkpoint_path.as_deref().map(crate::dispense_service::record_path);
    let restore = record.as_deref().filter(|p| cfg.resume && p.exists());
    let service = crate::dispense_service::DispenseService::new(
        dispense,
        cfg.dispense_log.clone(),
        cfg.syncer_epoch,
        cfg.island_hmac_key.clone(),
        restore,
        members.clone(),
    )?;
    info!(restored = restore.is_some(), "task dispenser on");
    Ok(Some(Arc::new(service)))
}

/// Registry membership for `cfg`: on resume the persisted record restores
/// the syncer epoch and the retired generations; the configured epoch only
/// raises the restored one.
fn initial_membership(cfg: &Config, id_limit: u32) -> Result<(Membership, Option<std::path::PathBuf>)> {
    let mut membership = Membership::new(cfg.membership.clone(), id_limit);
    let record = cfg.checkpoint_path.as_deref().map(membership_record_path);
    if let Some(path) = record.as_deref().filter(|p| cfg.resume && p.exists()) {
        let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        membership
            .restore_persisted(&bytes)
            .with_context(|| format!("restore membership record {}", path.display()))?;
        info!(path = %path.display(), syncer_epoch = membership.syncer_epoch(), "membership record restored");
    }
    membership.raise_syncer_epoch(cfg.syncer_epoch);
    Ok((membership, record))
}

/// Adaptive grace window: after quorum, wait for stragglers only within the
/// slack the learners' compute
/// overlap leaves free — γ · (τ·ξ_step − ξ_quorum − ξ_sync), clamped to
/// [0, cap]. With no step-time estimate yet, fall back to the full cap.
fn adaptive_grace(
    tau: f64,
    gamma: f64,
    step_secs: Option<f64>,
    quorum_secs: f64,
    sync_secs: f64,
    cap: Duration,
) -> Duration {
    let Some(step) = step_secs else { return cap };
    let slack = tau * step - quorum_secs - sync_secs;
    Duration::from_secs_f64((gamma * slack).max(0.0)).min(cap)
}

/// Grace window of a round that just reached quorum and the floor in it:
/// the larger of the adaptive window and the floor, capped by `grace_ms`.
/// A `terminal` round (the last round of its fragment) waits at least
/// `terminal_grace_ms`, which the cap does not bound.
fn round_grace(
    cfg: &Config,
    terminal: bool,
    step_secs: Option<f64>,
    quorum_secs: f64,
    sync_secs: f64,
    gaps: &ArrivalGaps,
) -> (Duration, Duration) {
    let cap = Duration::from_millis(cfg.grace_ms);
    let adaptive =
        adaptive_grace(cfg.grace_tau, cfg.grace_gamma, step_secs, quorum_secs, sync_secs, cap);
    let mut floor = grace_floor(cfg.grace_min_ms, cfg.grace_arrival_quantile, gaps);
    let mut grace = adaptive.max(floor).min(cap);
    if terminal {
        let terminal_grace = Duration::from_millis(cfg.terminal_grace_ms);
        floor = floor.max(terminal_grace);
        grace = grace.max(terminal_grace);
    }
    (grace, floor)
}

/// Bound of the carry-only window without a step-time estimate, as a
/// fraction of the quorum timeout.
const CARRY_WINDOW_TIMEOUT_DIVISOR: u32 = 8;
/// With a step-time estimate, the window is bounded by this many steps (and
/// by half the quorum timeout).
const CARRY_WINDOW_STEPS: f64 = 2.0;

/// Window of a round whose quorum only the carried deltas of islands refused
/// for their spent anchor reach while other expected islands may still
/// answer (`Round::carry_only_quorum`). With an adaptive grace shrunk to zero,
/// committing at once would push the other islands' on-time deltas into the
/// fragment's next round on every round of a lasting slow downlink. An
/// on-time island answers a pull within about one of its steps, so the window
/// is the larger of the round's grace, the learners' step time and the
/// arrival-gap quantile.
///
/// Its bound follows the step time: two steps (or the grace, if larger), and
/// never more than half the quorum timeout, so a round no one else answers
/// still commits well before it would time out. A fixed fraction of the
/// timeout would not cover a step of several hundred seconds (K3.1). Without
/// a step-time estimate there is no telling how long an on-time island takes
/// (arrival gaps alone measure only the spread between pushes), so the window
/// is an eighth of the quorum timeout.
fn carry_only_window(
    cfg: &Config,
    grace: Duration,
    step_secs: Option<f64>,
    gaps: &ArrivalGaps,
) -> Duration {
    let timeout = Duration::from_secs(cfg.quorum_timeout_s);
    let Some(step) = step_secs else { return timeout / CARRY_WINDOW_TIMEOUT_DIVISOR };
    let step = step.max(0.0);
    let cap = Duration::from_secs_f64(step * CARRY_WINDOW_STEPS).max(grace).min(timeout / 2);
    let quantile = if cfg.grace_arrival_quantile > 0.0 { cfg.grace_arrival_quantile } else { 0.9 };
    [Some(step), gaps.quantile(quantile)]
        .into_iter()
        .flatten()
        .map(|secs| Duration::from_secs_f64(secs.max(0.0)))
        .fold(grace, Duration::max)
        .min(cap)
}

/// Write a checkpoint on the scheduler thread, then restart every live
/// lease. The write (tens of GB) blocks this loop, so heartbeats sent
/// meanwhile are still queued; without the renewal the first lease check
/// after the write would expire every online island.
fn save_checkpoint_renewing_leases(st: &GlobalState, path: &std::path::Path, registry: &Registry) -> Result<()> {
    let started = Instant::now();
    st.save_checkpoint(path)?;
    // Credit the write, not a full lease: an island silent before the write
    // must still expire, even when a write follows every round.
    registry.lock().unwrap().membership.credit_pause(started, Instant::now());
    Ok(())
}

/// `--checkpoint-on-start`: write the checkpoint before the first round.
/// Without it the first rounds (16 at ~860 s per write on the 120B run) have
/// no checkpoint, and a restart then loses the INIT and every merge so far.
/// A resume already has one (the state it loaded); a finished run needs none.
/// Returns whether a write was started.
fn save_start_checkpoint(cfg: &Config, st: &GlobalState, resumed: bool, last_step: u64) -> Result<bool> {
    let Some(path) = cfg.checkpoint_path.as_ref().filter(|_| cfg.checkpoint_on_start) else {
        return Ok(false);
    };
    if resumed || st.global_step >= last_step {
        return Ok(false);
    }
    if cfg.background_checkpoint {
        st.save_checkpoint_in_background(path)?;
        info!(step = st.global_step, path = %path.display(), "start checkpoint started in the background");
    } else {
        st.save_checkpoint(path)?;
        info!(step = st.global_step, path = %path.display(), "start checkpoint written");
    }
    Ok(true)
}

/// Whether step `t` is the last round of its fragment within `total_steps`.
fn is_terminal_round(schedule: &crate::shard::ShardSchedule, t: u64, total_steps: u64) -> bool {
    schedule.next_merge_of_fragment(t) > total_steps
}

/// Floor of the grace window (`--grace-min-ms`, `--grace-arrival-quantile`).
/// The adaptive window sizes the wait from the learners' step time minus the
/// time the round took to reach quorum; with a deep pipeline a round opens
/// long before any push, so that slack is near zero even when the islands
/// deliver the same fragment seconds apart. The floor waits for that gap.
fn grace_floor(min_ms: u64, quantile: f64, gaps: &ArrivalGaps) -> Duration {
    let measured = (quantile > 0.0)
        .then(|| gaps.quantile(quantile))
        .flatten()
        .map_or(Duration::ZERO, Duration::from_secs_f64);
    Duration::from_millis(min_ms).max(measured)
}

/// Gaps kept for the arrival quantile (about P/H rounds of history at P=64).
const ARRIVAL_GAP_WINDOW: usize = 64;
/// First arrivals remembered for late pushes, oldest dropped first.
const ARRIVAL_FIRSTS_KEPT: usize = 512;

/// Recent gaps between the first accepted push of a round `(step, fragment)`
/// and each later push of that round, whether it joined the round or came
/// after the round closed (a late push). Only the grace floor reads them.
#[derive(Default)]
struct ArrivalGaps {
    gaps: std::collections::VecDeque<f64>,
    firsts: BTreeMap<(u64, usize), Instant>,
}

impl ArrivalGaps {
    /// An accepted push of an open round: the first one starts the clock,
    /// each later one is a gap.
    fn note_accepted(&mut self, step: u64, fragment: usize, now: Instant) {
        match self.firsts.get(&(step, fragment)) {
            Some(first) => self.note(now.saturating_duration_since(*first)),
            None => {
                self.firsts.insert((step, fragment), now);
                while self.firsts.len() > ARRIVAL_FIRSTS_KEPT {
                    self.firsts.pop_first();
                }
            }
        }
    }

    /// A push for a round that is no longer open.
    fn note_late(&mut self, step: u64, fragment: usize, now: Instant) {
        if let Some(first) = self.firsts.get(&(step, fragment)) {
            self.note(now.saturating_duration_since(*first));
        }
    }

    /// A relaunched attempt starts its own clock.
    fn forget(&mut self, step: u64, fragment: usize) {
        self.firsts.remove(&(step, fragment));
    }

    fn note(&mut self, gap: Duration) {
        if self.gaps.len() == ARRIVAL_GAP_WINDOW {
            self.gaps.pop_front();
        }
        self.gaps.push_back(gap.as_secs_f64());
    }

    /// Nearest-rank quantile of the kept gaps; None before the first gap.
    fn quantile(&self, q: f64) -> Option<f64> {
        if self.gaps.is_empty() {
            return None;
        }
        let mut sorted: Vec<f64> = self.gaps.iter().copied().collect();
        sorted.sort_by(f64::total_cmp);
        let rank = (q.clamp(0.0, 1.0) * sorted.len() as f64).ceil() as usize;
        Some(sorted[rank.clamp(1, sorted.len()) - 1])
    }
}

/// Round-launch floor: the manual ms floor, raised to H·ξ_step/P once a
/// learner step-time estimate exists (each fragment then re-merges after
/// ~H inner steps of the slowest learner). Anywhere natural round latency
/// exceeds this — any real WAN — the floor never binds.
fn launch_interval(
    manual_floor: Duration,
    h_target: f64,
    num_fragments: usize,
    step_secs: Option<f64>,
) -> Duration {
    let adaptive = match step_secs {
        Some(step) if h_target > 0.0 => {
            Duration::from_secs_f64(h_target * step / num_fragments.max(1) as f64)
        }
        _ => Duration::ZERO,
    };
    manual_floor.max(adaptive)
}

/// Per-learner inner-step duration estimated from consecutive pushes
/// (each push carries the learner's local_step), smoothed with an EMA like
/// the other grace-window inputs (ξ_quorum, ξ_sync) — a single push
/// interval is too noisy to size the grace window on its own.
#[derive(Default)]
struct StepRates(HashMap<Member, (Option<Instant>, u64, Option<f64>)>);

/// EMA smoothing: new estimate = α·sample + (1−α)·previous.
const STEP_EMA_ALPHA: f64 = 0.5;

impl StepRates {
    fn note(&mut self, member: Member, local_step: u64, now: Instant) {
        let entry = self.0.entry(member).or_insert((None, 0, None));
        // One local step produces a push per fragment (and heartbeats): only
        // the first report of a new step marks its start. Re-stamping on
        // every report of the same step would measure only the gap between
        // the last report of one step and the first of the next.
        match entry.0 {
            Some(prev) if local_step > entry.1 => {
                let secs = now.duration_since(prev).as_secs_f64() / (local_step - entry.1) as f64;
                entry.2 = Some(match entry.2 {
                    Some(ema) => STEP_EMA_ALPHA * secs + (1.0 - STEP_EMA_ALPHA) * ema,
                    None => secs, // first sample seeds the EMA
                });
                *entry = (Some(now), local_step, entry.2);
            }
            // A step counter that went backwards (a restarted learner)
            // starts a new baseline; a repeat of the current step keeps it.
            Some(_) if local_step < entry.1 => *entry = (Some(now), local_step, entry.2),
            Some(_) => {}
            None => *entry = (Some(now), local_step, None),
        }
    }

    /// Slowest estimated step time among one frozen/current member set.
    /// Historical or superseded generations must not pace future rounds.
    fn max_step_secs_for(&self, members: &[Member]) -> Option<f64> {
        members
            .iter()
            .filter_map(|member| self.0.get(member).and_then(|(_, _, estimate)| *estimate))
            .fold(None, |acc, v| Some(acc.map_or(v, |a: f64| a.max(v))))
    }

    fn remove(&mut self, member: Member) {
        self.0.remove(&member);
    }
}

type Registry = Arc<Mutex<RegistryState>>;
type Session = Arc<Mutex<Option<SessionSpec>>>;

/// Orders every cutoff-sensitive scheduler action against BUDGET_DONE.
///
/// `request` closes the gate before the decoded report is queued.  A
/// successful `try_linearize_work` is the linearization point for exactly one
/// subsequent commit, pull/retry, or compute submission.  Both operations use
/// the same mutex, so work that linearizes after a queued report is impossible;
/// work that won the mutex first is part of the authoritative pre-cutoff cut
/// and is allowed to finish before the scheduler quiesces accepted compute.
struct BudgetCutoff {
    enabled: bool,
    timeout: Duration,
    deadline: Mutex<Option<tokio::time::Instant>>,
    notify: tokio::sync::Notify,
}

impl BudgetCutoff {
    fn new(enabled: bool, timeout: Duration) -> Self {
        Self {
            enabled,
            timeout,
            deadline: Mutex::new(None),
            notify: tokio::sync::Notify::new(),
        }
    }

    /// Close the gate exactly once and establish the one absolute deadline
    /// shared by report enqueue, report collection, and compute draining.
    fn request(&self) -> Option<tokio::time::Instant> {
        if !self.enabled {
            return None;
        }
        let (deadline, first) = {
            let mut deadline = self.deadline.lock().unwrap();
            let first = deadline.is_none();
            if first {
                *deadline = Some(tokio::time::Instant::now() + self.timeout);
            }
            (*deadline, first)
        };
        if first {
            self.notify.notify_waiters();
        }
        deadline
    }

    fn deadline(&self) -> Option<tokio::time::Instant> {
        *self.deadline.lock().unwrap()
    }

    fn timeout(&self) -> Duration {
        self.timeout
    }

    /// Claim one cutoff-sensitive action in the total order.  The scheduler
    /// is the sole action executor, so it may release the mutex after this
    /// decision; a report that closes the gate afterwards is ordered after
    /// this already-claimed action and before every later action.
    fn try_linearize_work(&self) -> bool {
        !self.enabled || self.deadline.lock().unwrap().is_none()
    }

    async fn wait_requested(&self) {
        if !self.enabled {
            std::future::pending::<()>().await;
        }
        loop {
            // Register before checking the state so a request between those
            // operations cannot be missed by Notify's edge-triggered wakeup.
            let notified = self.notify.notified();
            if self.deadline().is_some() {
                return;
            }
            notified.await;
        }
    }
}

fn validate_config(cfg: &Config) -> Result<()> {
    if cfg.learners == 0 {
        bail!("--learners must be positive");
    }
    if cfg.quorum == 0 {
        bail!("--quorum must be positive");
    }
    if cfg.quorum > cfg.learners {
        bail!("--quorum must not exceed --learners");
    }
    if cfg.quorum_timeout_s == 0 {
        bail!("--quorum-timeout-s must be positive");
    }
    if cfg.mark_final_checkpoint && cfg.checkpoint_path.is_none() {
        bail!("--mark-final-checkpoint requires --checkpoint-path");
    }
    if cfg.max_subscribers > 0 && cfg.shard.is_sharded() {
        bail!("--max-subscribers needs an unsharded syncer (--shard-count 1)");
    }
    if cfg.max_subscribers > crate::subscriber::SUBSCRIBER_ID_BIT {
        bail!("--max-subscribers is too large");
    }
    if let Some(relay) = &cfg.sample_relay {
        relay.validate()?;
    }
    cfg.tls.validate()?;
    if cfg.no_inbound_listener && cfg.outbound.is_none() {
        bail!("--no-inbound-listener requires --outbound-gateway");
    }
    if cfg.no_inbound_listener && cfg.inbound_bind.is_some() {
        bail!("--no-inbound-listener cannot be combined with --inbound-bind");
    }
    if let Some(outbound) = &cfg.outbound {
        outbound.validate_fields()?;
    }
    cfg.membership.validate(cfg.learners, cfg.quorum)?;
    if !cfg.membership.is_static() {
        // Dynamic membership needs rounds that may merge without some island.
        let fixed_roster =
            cfg.max_base_lag == Some(0) && cfg.quorum == cfg.learners && cfg.grace_ms == 0;
        if fixed_roster
            || cfg.policy_sweep_fragments.is_some()
            || cfg.learner_budget_steps.is_some()
        {
            bail!(
                "dynamic membership options (lease, soft deadline, capacity quorum, carry \
                 discount, max learners) need non-fixed rounds: not with a strict fixed roster, \
                 --policy-sweep-fragments, or --learner-budget-steps"
            );
        }
    }
    if let Some(fragments) = cfg.policy_sweep_fragments {
        if fragments == 0 {
            bail!("--policy-sweep-fragments must be positive");
        }
        if cfg.total_steps == 0 {
            bail!("--policy-sweep-fragments requires positive --total-steps");
        }
        // Fragment rounds of one sweep are independent (H=1, plain average,
        // no momentum), so up to P of them may gather concurrently; commits
        // stay in strict step order.
        if cfg.pipeline == 0 || cfg.pipeline > fragments {
            bail!("--policy-sweep-fragments requires --pipeline between 1 and the fragment count");
        }
        if !cfg.total_steps.is_multiple_of(u64::from(fragments)) {
            bail!("--total-steps must be divisible by --policy-sweep-fragments");
        }
        if cfg.max_base_lag != Some(0) || cfg.quorum != cfg.learners || cfg.grace_ms != 0 {
            bail!(
                "--policy-sweep-fragments requires a strict fixed roster: \
                 --max-base-lag 0, --quorum=--learners, and --grace-ms 0"
            );
        }
        if cfg.delta_correction {
            bail!("--policy-sweep-fragments requires --delta-correction none");
        }
        if cfg.outer_lr != 1.0 || cfg.outer_momentum != 0.0 {
            bail!("--policy-sweep-fragments requires --outer-lr 1 and --outer-momentum 0");
        }
        if cfg.outer_delayed_nesterov_period.is_some() {
            bail!("--policy-sweep-fragments does not support --outer-delayed-nesterov-period");
        }
        if cfg.learner_weight != LearnerWeight::Equal {
            bail!("--policy-sweep-fragments requires --learner-weight equal");
        }
        if cfg.expert_token_weights {
            bail!("--policy-sweep-fragments does not support --expert-token-weights");
        }
        // --resume is not required here: a fresh sweep has no checkpoint yet and
        // --resume refuses a missing file (see check_resume_checkpoint). The
        // launcher adds --resume only when the checkpoint exists.
        if cfg.checkpoint_path.is_none()
            || cfg.checkpoint_every == 0
            || (cfg.checkpoint_every != 1
                && !cfg.checkpoint_every.is_multiple_of(u64::from(fragments)))
        {
            bail!(
                "--policy-sweep-fragments requires --checkpoint-path and \
                 --checkpoint-every 1 or a multiple of the fragment count"
            );
        }
    }
    validate_shard_config(cfg)?;
    if matches!(cfg.bcast_delta_full_every, Some(n) if n < 2) {
        bail!("--bcast-delta-full-every must be at least 2");
    }
    if cfg.background_checkpoint
        && (cfg.checkpoint_path.is_none()
            || cfg.checkpoint_every < 2
            || cfg.policy_sweep_fragments.is_some())
    {
        bail!(
            "--background-checkpoint needs --checkpoint-path and --checkpoint-every of at least 2, \
             without --policy-sweep-fragments (per-round checkpoints persist before their broadcast)"
        );
    }
    if cfg.checkpoint_on_start && cfg.checkpoint_path.is_none() {
        bail!("--checkpoint-on-start needs --checkpoint-path");
    }
    if cfg.async_checkpoint {
        if cfg.policy_sweep_fragments.is_none() {
            bail!("--async-checkpoint requires --policy-sweep-fragments");
        }
        if cfg.learner_budget_steps.is_some() {
            bail!("--async-checkpoint does not support --learner-budget-steps");
        }
    }
    validate_eval_checkpoints(cfg)
}

/// `--checkpoint-at-steps` is for fragment rounds that write their
/// checkpoint at the quiescent cut after a round (`publish_round`).
fn validate_eval_checkpoints(cfg: &Config) -> Result<()> {
    if cfg.checkpoint_at_steps.is_empty() {
        return Ok(());
    }
    if cfg.checkpoint_path.is_none() {
        bail!("--checkpoint-at-steps requires --checkpoint-path (it writes <checkpoint-path>.step-<t>)");
    }
    crate::eval_checkpoint::validate_steps(&cfg.checkpoint_at_steps, cfg.total_steps)?;
    // A sweep checkpoint is the commit record of its broadcast; with
    // --async-checkpoint its own snapshot writer is already in flight.
    if cfg.policy_sweep_fragments.is_some() {
        bail!(
            "--checkpoint-at-steps does not support --policy-sweep-fragments: sweep checkpoints \
             are commit records written before their broadcast"
        );
    }
    if checkpoint_before_broadcast(cfg) {
        bail!(
            "--checkpoint-at-steps does not support --checkpoint-every 1: every step is already \
             written to --checkpoint-path before its broadcast, which stalls the scheduler anyway"
        );
    }
    if cfg.shard.is_sharded() {
        bail!(
            "--checkpoint-at-steps does not support --shard-count > 1: shards advance on their \
             own, so no shard holds the whole model at one step"
        );
    }
    Ok(())
}

/// A sharded head runs independent generic fragment rounds per shard.  Modes
/// whose semantics span all fragments (strict policy sweeps) or all shards (learner-budget cutoff) are refused.
fn validate_shard_config(cfg: &Config) -> Result<()> {
    if !cfg.shard.is_sharded() {
        return Ok(());
    }
    if cfg.policy_sweep_fragments.is_some() {
        bail!("--shard-count > 1 does not support --policy-sweep-fragments");
    }
    if cfg.learner_budget_steps.is_some() {
        bail!("--shard-count > 1 does not support --learner-budget-steps");
    }
    // Membership (leases, re-JOIN, capacity quorum, soft deadline, carry
    // discount) is per shard: every shard keeps its own view of the same
    // islands, each island holds one connection per shard and re-JOINs each
    // shard on its own.  No decision needs another shard's view, because a
    // round touches one fragment and that fragment has one owner.
    Ok(())
}

/// A per-round checkpoint is the commit record for an externally visible
/// fragment version. Persist it before BCAST regardless of the staleness
/// profile; otherwise a process crash can expose version t and resume at t-1.
fn checkpoint_before_broadcast(cfg: &Config) -> bool {
    cfg.checkpoint_path.is_some() && cfg.checkpoint_every == 1
}

/// Whether step `t` must be durable before its BCAST. Per-round checkpoints
/// always are; a policy sweep with `--checkpoint-every N` (N a multiple of
/// the fragment count) persists only every N-th step, at sweep boundaries,
/// and broadcasts the other steps without a durable record (a crash resumes
/// at the newest checkpoint; islands ahead of it fail closed on their next
/// push's local-step check).
fn persist_before_broadcast(cfg: &Config, t: u64) -> bool {
    checkpoint_before_broadcast(cfg)
        || (cfg.policy_sweep_fragments.is_some()
            && cfg.checkpoint_path.is_some()
            && cfg.checkpoint_every > 0
            && t.is_multiple_of(cfg.checkpoint_every))
}

fn validate_policy_sweep_push(push: &Push, fragments: u32) -> Result<()> {
    if fragments == 0 {
        bail!("policy sweep fragment count must be positive");
    }
    if push.global_step == 0 {
        bail!("policy-sweep push global_step must be positive");
    }
    let policy_round = push.global_step.div_ceil(u64::from(fragments));
    if push.local_step != policy_round {
        bail!(
            "policy-sweep push at global step {} requires local_step {}, got {}",
            push.global_step,
            policy_round,
            push.local_step
        );
    }
    if push.c_steps != 1 {
        bail!(
            "policy-sweep push at global step {} requires c_steps=1, got {}",
            push.global_step,
            push.c_steps
        );
    }
    Ok(())
}

fn expected_sweep_fragment_version(global_step: u64, fragment: u32, fragments: u32) -> u64 {
    let first = u64::from(fragment) + 1;
    if global_step < first {
        0
    } else {
        first + ((global_step - first) / u64::from(fragments)) * u64::from(fragments)
    }
}

fn validate_resumed_policy_sweep(cfg: &Config, st: &GlobalState) -> Result<()> {
    let Some(fragments) = cfg.policy_sweep_fragments else {
        return Ok(());
    };
    if st.policy_sweep_fragments != Some(fragments) {
        bail!(
            "policy-sweep checkpoint profile {:?} does not match configured profile {fragments}",
            st.policy_sweep_fragments
        );
    }
    if st.global_step > cfg.total_steps {
        bail!(
            "policy-sweep checkpoint step {} exceeds configured total {}",
            st.global_step,
            cfg.total_steps
        );
    }
    for (fragment, actual) in st.versions.iter().copied().enumerate() {
        let expected = expected_sweep_fragment_version(
            st.global_step,
            u32::try_from(fragment).context("fragment index does not fit u32")?,
            fragments,
        );
        if actual != expected {
            bail!(
                "policy-sweep checkpoint fragment {fragment} has version {actual}, expected {expected}"
            );
        }
    }
    let expected_steps = st.global_step / u64::from(fragments);
    if st.global_step == 0 {
        if !st.ledger.is_empty() {
            bail!("policy-sweep checkpoint at step zero has learner accounting");
        }
        return Ok(());
    }
    if st.ledger.len() != cfg.learners as usize {
        bail!(
            "policy-sweep checkpoint has accounting for {} learners, expected {}",
            st.ledger.len(),
            cfg.learners
        );
    }
    for learner_id in 0..cfg.learners {
        let ledger = st
            .ledger
            .get(&learner_id)
            .with_context(|| format!("policy-sweep checkpoint is missing learner {learner_id}"))?;
        if ledger.merges != st.global_step || ledger.steps != expected_steps {
            bail!(
                "policy-sweep checkpoint learner {learner_id} has merges={} steps={}, expected merges={} steps={expected_steps}",
                ledger.merges,
                ledger.steps,
                st.global_step
            );
        }
    }
    Ok(())
}

/// `--resume` must point at an existing checkpoint file.
fn check_resume_checkpoint(cfg: &Config) -> Result<()> {
    if cfg.resume {
        let path = cfg
            .checkpoint_path
            .as_ref()
            .context("--resume requires --checkpoint-path")?;
        if !path.is_file() {
            bail!(
                "--resume checkpoint does not exist or is not a file: {}",
                path.display()
            );
        }
    }
    Ok(())
}

fn profile_record_path(checkpoint: &std::path::Path) -> std::path::PathBuf {
    let mut name = checkpoint.as_os_str().to_owned();
    name.push(".profile");
    std::path::PathBuf::from(name)
}

/// Every start with a checkpoint path records this syncer's semantic profile
/// hash next to the checkpoint. With `--require-profile-record`, `--resume`
/// refuses a checkpoint whose record differs (the merge settings of a session
/// may not change under it) or is missing (written before the record
/// existed). Without the flag nothing is checked: some restarts change the
/// profile on purpose (the learner-budget consolidation restart).
fn check_and_record_profile(cfg: &Config, profile: &[u8; 32]) -> Result<()> {
    let Some(checkpoint) = cfg.checkpoint_path.as_ref() else {
        return Ok(());
    };
    let record = profile_record_path(checkpoint);
    let ours = hex32(profile);
    if cfg.resume {
        match std::fs::read_to_string(&record) {
            Ok(recorded) if recorded.trim() == ours || !cfg.require_profile_record => {}
            Ok(recorded) => bail!(
                "cannot resume {}: the session was started with other sync settings \
                 (semantic profile {}, this syncer {ours}); relaunch with the session's \
                 original sync options (a session started before the async defaults: \
                 --rl-sync-mode strict)",
                checkpoint.display(),
                recorded.trim()
            ),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                if cfg.require_profile_record {
                    bail!(
                        "cannot resume {}: the checkpoint has no semantic profile record, so it \
                         was written by an older syncer under the strict defaults; relaunch \
                         with --rl-sync-mode strict (or the session's original explicit sync \
                         options)",
                        checkpoint.display()
                    );
                }
            }
            Err(error) => {
                return Err(error).with_context(|| format!("read {}", record.display()));
            }
        }
    }
    let partial = profile_record_path(&checkpoint.with_extension("profile-tmp"));
    std::fs::write(&partial, format!("{ours}\n"))
        .with_context(|| format!("write {}", partial.display()))?;
    std::fs::rename(&partial, &record).with_context(|| format!("write {}", record.display()))?;
    Ok(())
}

pub async fn run(cfg: Config) -> Result<()> {
    validate_config(&cfg)?;
    if let Some(stop) = &cfg.shutdown {
        stop.install_signal_handlers()?;
    }
    check_resume_checkpoint(&cfg)?;
    let semantic_profile_hash = cfg.semantic_profile_hash();
    check_and_record_profile(&cfg, &semantic_profile_hash)?;
    if let Some(steps) = cfg.learner_budget_steps {
        if !(1..=u32::MAX as u64).contains(&steps) {
            bail!("--learner-budget-steps must fit a positive u32");
        }
        if cfg.checkpoint_path.is_none() || cfg.mark_final_checkpoint || cfg.resume {
            bail!("--learner-budget-steps requires a fresh unmarked checkpoint");
        }
        // Budget runs are always fresh. Remove an old publishable marker
        // before accepting any learner so every early failure stays recovery-only.
        remove_final_marker(cfg.checkpoint_path.as_ref().unwrap())?;
    }
    let tls_runtime = match cfg.tls.validate()? {
        Some(paths) => {
            let rt = Arc::new(crate::tls::ServerTlsRuntime::from_paths(paths)?);
            rt.install_sighup_handler()?;
            Some(rt)
        }
        None => None,
    };
    let listener = if cfg.no_inbound_listener {
        None
    } else {
        let bind_ip = cfg
            .inbound_bind
            .unwrap_or(std::net::IpAddr::V4(std::net::Ipv4Addr::UNSPECIFIED));
        Some(
            TcpListener::bind((bind_ip, cfg.port))
                .await
                .with_context(|| format!("bind port {} ({bind_ip})", cfg.port))?,
        )
    };
    let mut outbound_parts = match cfg.outbound.clone() {
        Some(outbound_cfg) => Some(crate::outbound::OutboundRuntime::start(outbound_cfg)?),
        None => None,
    };
    tokio::spawn(wire_bytes_logger());
    let semantic_profile_sha256: String = semantic_profile_hash
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    if let Some(listener) = &listener {
        // The port actually bound: `--port 0` takes a free one (a test reads it from this line).
        let port = listener
            .local_addr()
            .map_or(cfg.port, |address| address.port());
        info!(
            port,
            semantic_profile_sha256,
            require_profile_binding = cfg.require_profile_binding,
            "syncer listening"
        );
    } else if let Some((rt, _)) = &outbound_parts {
        info!(
            gateway = %rt.gateway_addr(),
            node_id = %rt.node_id(),
            service = %rt.service_name(),
            semantic_profile_sha256,
            require_profile_binding = cfg.require_profile_binding,
            "syncer outbound-only mode started (no inbound listener)"
        );
    }
    if tls_runtime.is_some() {
        info!(
            tls_mode = "mtls",
            tls_auth_only = cfg.tls.auth_only,
            "syncer mTLS enabled (TLS 1.3 client auth + SIGHUP hot-reload)"
        );
    }
    let (event_tx, event_rx) = mpsc::channel::<Event>(1024);
    let expected_learners = cfg.membership.id_limit(cfg.learners);
    let (membership, membership_record) = initial_membership(&cfg, expected_learners)?;
    // One member table for the dispenser, the subscribers and the relay
    // producers, so one sampler process is one member on all three channels.
    let members = crate::members::shared(cfg.dispense.as_ref().map_or(cfg.member_lease, |d| d.lease));
    let dispense = initial_dispense(&cfg, &members)?;
    let subscribers =
        (cfg.max_subscribers > 0).then(|| Arc::new(SubscriberHub::new(cfg.max_subscribers, members.clone())));
    if let Some(hub) = &subscribers {
        info!(max_subscribers = hub.max, "receive-only subscribers enabled");
    }
    let relay = cfg
        .sample_relay
        .map(|relay_cfg| crate::sample_relay::RelayHub::new(relay_cfg, cfg.island_hmac_key.clone(), members.clone()));
    if let Some(hub) = &relay {
        let relay_cfg = hub.state.lock().unwrap().config();
        info!(
            max_items = relay_cfg.max_items,
            max_bytes = relay_cfg.max_bytes,
            max_item_bytes = relay_cfg.max_item_bytes,
            "sample relay enabled"
        );
        hub.spawn_reporter(Duration::from_secs(60));
    }
    if let (Some(service), true) = (&dispense, subscribers.is_some() || relay.is_some()) {
        // A subscriber or relay connection of a newer incarnation retires the
        // old one in the shared table; reclaim its rows now, not at the next
        // dispense request (with the dispenser alone nothing changes).
        let service = service.clone();
        let members = members.clone();
        tokio::spawn(async move {
            let mut seen = members.lock().unwrap().retirements();
            loop {
                tokio::time::sleep(Duration::from_millis(250)).await;
                let now = members.lock().unwrap().retirements();
                if now != seen {
                    seen = now;
                    service.with(|_, _| ());
                }
            }
        });
    }
    let registry: Registry = Arc::new(Mutex::new(RegistryState {
        membership_record,
        dispense: dispense.clone(),
        subscribers: subscribers.clone(),
        ..RegistryState::new(membership)
    }));
    registry.lock().unwrap().persist_membership();
    let session: Session = Arc::new(Mutex::new(None));
    let budget_cutoff = Arc::new(BudgetCutoff::new(
        cfg.learner_budget_steps.is_some(),
        Duration::from_secs(cfg.quorum_timeout_s),
    ));

    let accept_registry = registry.clone();
    let accept_session = session.clone();
    let accept_budget_cutoff = budget_cutoff.clone();
    let require_profile_binding = cfg.require_profile_binding;
    let expert_token_weights = cfg.expert_token_weights;
    let hello_auth = Arc::new(HelloAuth {
        key: cfg.island_hmac_key.clone(),
        expected_contract: cfg.expected_island_contract,
        strict_identity: cfg.strict_identity,
        event_tape: cfg.event_tape.clone(),
    });
    if hello_auth.key.is_none() && tls_runtime.is_none() {
        warn!("syncer runs WITHOUT island authentication (HELLO is not HMAC-checked)");
    }
    let accept_relay = relay.clone();
    let accept_members = members.clone();
    let first_frame_timeout = Duration::from_secs(cfg.first_frame_timeout_s.max(1));
    let socket_cfg = crate::tls::TcpSocketConfig {
        keepalive_time: KEEPALIVE_TIME,
        keepalive_interval: KEEPALIVE_INTERVAL,
        keepalive_retries: KEEPALIVE_RETRIES,
        notsent_lowat: cfg.tcp_notsent_lowat,
        ..Default::default()
    };
    if let Some(listener) = listener {
        let accept_registry = accept_registry.clone();
        let accept_session = accept_session.clone();
        let accept_budget_cutoff = accept_budget_cutoff.clone();
        let event_tx = event_tx.clone();
        let hello_auth = hello_auth.clone();
        let dispense = dispense.clone();
        let accept_relay = accept_relay.clone();
        let accept_members = accept_members.clone();
        let tls_runtime = tls_runtime.clone();
        tokio::spawn(async move {
            loop {
                match listener.accept().await {
                    Ok((stream, peer)) => {
                        crate::tls::configure_tcp_socket(&stream, &socket_cfg);
                        let reg = accept_registry.clone();
                        let session = accept_session.clone();
                        let budget_cutoff = accept_budget_cutoff.clone();
                        let tx = event_tx.clone();
                        let hello_auth = hello_auth.clone();
                        let dispense = dispense.clone();
                        let relay = accept_relay.clone();
                        let members = accept_members.clone();
                        let tls_rt = tls_runtime.clone();
                        tokio::spawn(async move {
                            let (sync_stream, peer_identity) = match tls_rt {
                                Some(rt) => match rt.accept(stream, Some(peer), first_frame_timeout).await {
                                    Ok(pair) => pair,
                                    Err(e) => {
                                        warn!(%peer, "mTLS handshake rejected: {e:#}");
                                        return;
                                    }
                                },
                                None => (SyncStream::from_plain(stream), PeerIdentity::plain(Some(peer))),
                            };
                            if let Err(e) = handle_connection(
                                sync_stream,
                                peer_identity,
                                members,
                                reg,
                                session,
                                expected_learners,
                                semantic_profile_hash,
                                require_profile_binding,
                                expert_token_weights,
                                tx,
                                budget_cutoff,
                                hello_auth,
                                dispense,
                                relay,
                                first_frame_timeout,
                            )
                            .await
                            {
                                if e.downcast_ref::<FirstFrameTimeout>().is_some() {
                                    FIRST_FRAME_TIMEOUT_LOG.note(&peer, first_frame_timeout);
                                } else {
                                    warn!(%peer, "connection ended: {e:#}");
                                }
                            }
                        });
                    }
                    Err(e) => warn!("accept failed: {e}"),
                }
            }
        });
    }

    let outbound_runtime = if let Some((rt, mut outbound_rx)) = outbound_parts.take() {
        let accept_registry = accept_registry.clone();
        let accept_session = accept_session.clone();
        let accept_budget_cutoff = accept_budget_cutoff.clone();
        let event_tx = event_tx.clone();
        let hello_auth = hello_auth.clone();
        let dispense = dispense.clone();
        let accept_relay = accept_relay.clone();
        let accept_members = accept_members.clone();
        tokio::spawn(async move {
            while let Some(accepted) = outbound_rx.recv().await {
                let reg = accept_registry.clone();
                let session = accept_session.clone();
                let budget_cutoff = accept_budget_cutoff.clone();
                let tx = event_tx.clone();
                let hello_auth = hello_auth.clone();
                let dispense = dispense.clone();
                let relay = accept_relay.clone();
                let members = accept_members.clone();
                tokio::spawn(async move {
                    // Outer mTLS tunnel authentication (per-run CA + FabricGateway URI SAN)
                    // and service allowlist enforcement already ran in `outbound.rs`.
                    let peer_identity = PeerIdentity::plain(accepted.peer_addr);
                    let log_peer = accepted
                        .peer_addr
                        .unwrap_or_else(|| std::net::SocketAddr::from(([0, 0, 0, 0], 0)));
                    let request_id = accepted.request_id;
                    let service = accepted.service;
                    let class = accepted.class;
                    if let Err(e) = handle_connection(
                        accepted.stream,
                        peer_identity,
                        members,
                        reg,
                        session,
                        expected_learners,
                        semantic_profile_hash,
                        require_profile_binding,
                        expert_token_weights,
                        tx,
                        budget_cutoff,
                        hello_auth,
                        dispense,
                        relay,
                        first_frame_timeout,
                    )
                    .await
                    {
                        if e.downcast_ref::<FirstFrameTimeout>().is_some() {
                            FIRST_FRAME_TIMEOUT_LOG.note(&log_peer, first_frame_timeout);
                        } else {
                            warn!(
                                peer = %log_peer,
                                via = "outbound-fabric",
                                %request_id,
                                %service,
                                pool = %class,
                                "outbound mux connection ended: {e:#}"
                            );
                        }
                    }
                });
            }
        });
        Some(rt)
    } else {
        None
    };

    let result = scheduler(cfg, event_rx, registry, budget_cutoff).await;
    if let Some(hub) = subscribers {
        hub.finish().await;
    }
    if let Some(rt) = outbound_runtime {
        rt.shutdown().await;
    }
    result
}

fn negotiated_payload_limits(layout: &Layout, dtype: u8, expert_tags: bool) -> Result<(u64, u64)> {
    let mut max_init = 0u64;
    let mut max_push = 0u64;
    for fragment in &layout.fragments {
        let numel = fragment.numel()?;
        let init_bytes = tensor_nbytes(bulk_dtype(dtype), numel)? as u64;
        let segments = push_segments(dtype, numel, &fragment.tensor_numels)?;
        let mut delta_bytes = max_push_nbytes_segments(dtype, &segments)? as u64;
        if expert_tags {
            delta_bytes += expert_tags_nbytes(fragment.tensor_numels.len())? as u64;
        }
        max_init = max_init.max(
            4u64.checked_add(init_bytes)
                .context("INIT_PARAMS payload limit overflow")?,
        );
        max_push = max_push.max(
            48u64
                .checked_add(delta_bytes)
                .context("PUSH_FRAGMENT payload limit overflow")?,
        );
    }
    Ok((max_init, max_push))
}

fn group_label(g: &str) -> &str {
    if g.is_empty() { "undeclared" } else { g }
}

fn hex32(h: &[u8; 32]) -> String {
    h.iter().map(|b| format!("{b:02x}")).collect()
}

/// Legacy HELLO authentication and the head-pinned island contract
/// (secret-handling-hardening).
pub struct HelloAuth {
    pub key: Option<Vec<u8>>,
    pub expected_contract: Option<[u8; 32]>,
    pub strict_identity: bool,
    /// Event tape for the `--relaxed-identity` cross-hardware admission record.
    pub event_tape: Option<std::path::PathBuf>,
}

/// Domain of the HELLO MAC: HMAC-SHA256(key, domain || hello_body).
pub const HELLO_MAC_DOMAIN: &[u8] = b"yeto-hello-mac-v1\0";
/// Domain of the RL session contract (yeto.rl.engine.backend_identity).
pub const SESSION_CONTRACT_DOMAIN: &[u8] = b"yeto-rl-session-contract-v2\0";

/// With a key: verify and strip the trailing 32-byte HMAC of a HELLO.
/// Without a key: the payload is the HELLO body (unauthenticated mode).
fn open_hello<'a>(key: Option<&[u8]>, payload: &'a [u8]) -> Result<&'a [u8]> {
    let Some(key) = key else { return Ok(payload) };
    let mut framed = Vec::with_capacity(payload.len() + 1);
    if payload.len() < crate::hmac::HMAC_LEN {
        bail!("HELLO shorter than its HMAC (island has no YETO_ISLAND_HMAC_KEY?)");
    }
    let (body, mac) = payload.split_at(payload.len() - crate::hmac::HMAC_LEN);
    framed.extend_from_slice(HELLO_MAC_DOMAIN);
    framed.extend_from_slice(body);
    let expected = crate::hmac::hmac_sha256(key, &framed);
    let diff = expected.iter().zip(mac).fold(0u8, |acc, (x, y)| acc | (x ^ y));
    if diff != 0 {
        bail!("HELLO HMAC mismatch (wrong or missing island HMAC key)");
    }
    Ok(body)
}

/// The session contract an island with the pinned contract must offer.
fn pinned_session_contract(layout_fingerprint: &[u8; 32], pinned: &[u8; 32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(SESSION_CONTRACT_DOMAIN);
    h.update(layout_fingerprint);
    h.update(pinned);
    h.finalize().into()
}

fn check_pinned_contract(pinned: Option<[u8; 32]>, offered: &SessionSpec) -> Option<String> {
    let pinned = pinned?;
    let want = pinned_session_contract(&offered.layout_fingerprint, &pinned);
    (want != offered.session_contract_hash).then(|| {
        format!(
            "session mismatch (HELLO refused, session keeps running): the head pins \
             island contract {}, expected session_contract_hash={}, got {}",
            hex32(&pinned),
            hex32(&want),
            hex32(&offered.session_contract_hash),
        )
    })
}

/// Admit `offered` into the session: the first HELLO establishes the session
/// contract; later HELLOs must match it exactly. Returns the refusal message
/// (sent to that connection only) on mismatch. Never fatal for the session.
///
/// hetero-1114 `--relaxed-identity` (`strict_identity` false): compat_group is
/// provenance only and not compared; `Ok(Some(note))` names the other
/// island's hardware for the caller to log.
fn admit_session(
    session: &Session,
    offered: SessionSpec,
    strict_identity: bool,
) -> Result<Option<String>, String> {
    let mut guard = session.lock().unwrap();
    let Some(expected) = guard.as_ref() else {
        *guard = Some(offered);
        return Ok(None);
    };
    let same_group = expected.compat_group == offered.compat_group;
    let same_semantics = SessionSpec {
        compat_group: expected.compat_group.clone(),
        ..offered.clone()
    } == *expected;
    if same_semantics && same_group {
        return Ok(None);
    }
    if same_semantics && !strict_identity {
        return Ok(Some(format!(
            "cross-hardware island admitted (--relaxed-identity: compat_group is \
             provenance only): session {} vs this island {}, tolerance not calibrated",
            group_label(&expected.compat_group),
            group_label(&offered.compat_group),
        )));
    }
    Err(match () {
        _ if strict_identity && !same_group => format!(
            "session mismatch (HELLO refused, session keeps running): \
             compat_group differs: {} vs {}, tolerance not calibrated",
            group_label(&expected.compat_group),
            group_label(&offered.compat_group),
        ),
        _ => format!(
            "session mismatch (HELLO refused, session keeps running): \
             expected session_contract_hash={} layout_fingerprint={} dtype={} fragments={}, \
             got session_contract_hash={} layout_fingerprint={} dtype={} fragments={}",
            hex32(&expected.session_contract_hash),
            hex32(&expected.layout_fingerprint),
            expected.dtype,
            expected.layout.fragments.len(),
            hex32(&offered.session_contract_hash),
            hex32(&offered.layout_fingerprint),
            offered.dtype,
            offered.layout.fragments.len(),
        ),
    })
}

/// Length of the optional compat_group trailer at the end of `rest` (the
/// HELLO bytes after the session contract hash), 0 when there is none. The
/// part before the trailer must be 2 (num_streams) or 34 (profile +
/// num_streams) bytes; the trailer is b"YCG1" | u32 n | n bytes, 1 <= n <= 64.
fn hello_compat_trailer_len(rest: &[u8]) -> usize {
    for base in [2usize, 34] {
        if rest.len() < base + 8 || &rest[base..base + 4] != HELLO_COMPAT_MAGIC {
            continue;
        }
        let n = u32::from_le_bytes(rest[base + 4..base + 8].try_into().unwrap()) as usize;
        if (1..=64).contains(&n) && rest.len() == base + 8 + n {
            return 8 + n;
        }
    }
    0
}

/// Parse a HELLO with its optional extension trailer. A body that only
/// looks like it ends in a trailer is parsed whole as a legacy HELLO.
fn parse_hello(payload: &[u8], expected_learners: u32) -> Result<ParsedHello> {
    let (body, ext) = HelloExt::split(payload);
    let Some(ext) = ext else { return parse_hello_body(payload, expected_learners) };
    match parse_hello_body(body, expected_learners) {
        Ok(parsed) if ext.expert_tokens => {
            let (_, max_push_payload) = negotiated_payload_limits(&parsed.layout, parsed.dtype, true)?;
            Ok(ParsedHello { ext, max_push_payload, ..parsed })
        }
        Ok(parsed) => Ok(ParsedHello { ext, ..parsed }),
        Err(error) => parse_hello_body(payload, expected_learners).map_err(|_| error),
    }
}

fn parse_hello_body(payload: &[u8], expected_learners: u32) -> Result<ParsedHello> {
    let mut r = Reader(payload);
    let version = r.u16()?;
    if version != PROTOCOL_VERSION {
        bail!("wire protocol version mismatch: server={PROTOCOL_VERSION}, client={version}");
    }
    let learner_id = r.u32()?;
    if learner_id >= expected_learners {
        bail!("learner id {learner_id} is outside configured range 0..{expected_learners}");
    }
    let generation = r.u64()?;
    if generation == 0 {
        bail!("connection generation must be nonzero");
    }
    let dtype = r.u8()?;
    if !valid_session_dtype(dtype) {
        bail!("unsupported session dtype {dtype}");
    }
    let num_fragments = r.u32()?;
    let layout = Layout::decode(&mut r, num_fragments)?;
    let layout_fingerprint = r
        .take(32)?
        .try_into()
        .context("layout fingerprint must be 32 bytes")?;
    let session_contract_hash = r
        .take(32)?
        .try_into()
        .context("session contract hash must be 32 bytes")?;
    // Optional compat_group trailer (7.7c) after num_streams: find where the
    // trailer starts so the profile extension is still decided by length.
    let trailer_len = hello_compat_trailer_len(r.0);
    let ext_len = r.remaining() - trailer_len;
    let syncer_profile_hash = match ext_len {
        // Legacy/non-SAO HELLO.
        2 => None,
        // Profile-bound HELLO. Keeping the extension before num_streams lets
        // protocol-v4 generic clients retain their exact wire bytes.
        34 => Some(
            r.take(32)?
                .try_into()
                .context("syncer profile hash must be 32 bytes")?,
        ),
        remaining => bail!("invalid HELLO profile extension length {remaining}"),
    };
    let num_streams = r.u16()?;
    let compat_group = if trailer_len == 0 {
        String::new()
    } else {
        let _magic = r.take(4)?;
        let n = r.u32()? as usize;
        String::from_utf8(r.take(n)?.to_vec()).context("HELLO compat_group is not utf-8")?
    };
    if r.remaining() != 0 {
        bail!("trailing bytes in HELLO");
    }
    if num_streams > 256 {
        bail!("num_streams {num_streams} exceeds limit 256");
    }
    let (max_init_payload, max_push_payload) = negotiated_payload_limits(&layout, dtype, false)?;
    Ok(ParsedHello {
        learner_id,
        generation,
        dtype,
        layout,
        layout_fingerprint,
        session_contract_hash,
        syncer_profile_hash,
        num_streams,
        max_init_payload,
        max_push_payload,
        compat_group,
        ext: HelloExt::default(),
    })
}

fn parse_data_hello(payload: &[u8]) -> Result<(Member, u16)> {
    let mut r = Reader(payload);
    let version = r.u16()?;
    if version != PROTOCOL_VERSION {
        bail!("wire protocol version mismatch: server={PROTOCOL_VERSION}, client={version}");
    }
    let member = Member {
        learner_id: r.u32()?,
        generation: r.u64()?,
    };
    if member.generation == 0 {
        bail!("connection generation must be nonzero");
    }
    let stream_idx = r.u16()?;
    if r.remaining() != 0 {
        bail!("trailing bytes in DATA_HELLO");
    }
    Ok((member, stream_idx))
}

/// Default for [`Config::first_frame_timeout_s`]: far above any real
/// client's connect-to-first-frame time (a HELLO is sent right after connect).
pub const DEFAULT_FIRST_FRAME_TIMEOUT_S: u64 = 30;
/// Idle time before the kernel probes an accepted connection; a dead peer is
/// dropped after roughly `TIME + INTERVAL * RETRIES`.
const KEEPALIVE_TIME: Duration = Duration::from_secs(60);
const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(10);
const KEEPALIVE_RETRIES: u32 = 6;

/// The peer did not deliver its first frame in time.
#[derive(Debug)]
struct FirstFrameTimeout(Duration);

impl std::fmt::Display for FirstFrameTimeout {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "no first frame within {:?}", self.0)
    }
}

impl std::error::Error for FirstFrameTimeout {}

async fn read_first_frame<F: Future<Output = Result<Frame>>>(timeout: Duration, read: F) -> Result<Frame> {
    match tokio::time::timeout(timeout, read).await {
        Ok(read) => read,
        Err(_) => Err(FirstFrameTimeout(timeout).into()),
    }
}

/// Kernel TCP keepalive on an accepted socket so a peer that vanished
/// (half-open connection) is eventually reset instead of held forever.
#[cfg(test)]
fn enable_keepalive(stream: &TcpStream, peer: &std::net::SocketAddr) {
    let cfg = crate::tls::TcpSocketConfig {
        keepalive_time: KEEPALIVE_TIME,
        keepalive_interval: KEEPALIVE_INTERVAL,
        keepalive_retries: KEEPALIVE_RETRIES,
        ..Default::default()
    };
    if let Err(e) = yeto_net_common::socket::apply_keepalive(stream, &cfg) {
        warn!(%peer, "enabling TCP keepalive failed: {e}");
    }
}

/// Rate-limited log of first-frame timeouts: at most one line per window,
/// carrying the count suppressed since the last line.
struct RateLimitedLog {
    last_ms: AtomicU64,
    suppressed: AtomicU64,
}

const FIRST_FRAME_LOG_WINDOW_MS: u64 = 10_000;
static FIRST_FRAME_TIMEOUT_LOG: RateLimitedLog =
    RateLimitedLog { last_ms: AtomicU64::new(0), suppressed: AtomicU64::new(0) };

impl RateLimitedLog {
    /// Returns `Some(suppressed)` when a line should be written now.
    fn admit(&self, now_ms: u64) -> Option<u64> {
        let last = self.last_ms.load(Ordering::Relaxed);
        if (last == 0 || now_ms.saturating_sub(last) >= FIRST_FRAME_LOG_WINDOW_MS)
            && self.last_ms.compare_exchange(last, now_ms.max(1), Ordering::Relaxed, Ordering::Relaxed).is_ok()
        {
            return Some(self.suppressed.swap(0, Ordering::Relaxed));
        }
        self.suppressed.fetch_add(1, Ordering::Relaxed);
        None
    }

    fn note(&self, peer: &std::net::SocketAddr, timeout: Duration) {
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(1);
        if let Some(suppressed) = self.admit(now_ms) {
            warn!(%peer, suppressed, "closed connection: no first frame within {timeout:?}");
        }
    }
}

async fn handle_connection(
    stream: SyncStream,
    peer_identity: PeerIdentity,
    members: crate::members::SharedMembers,
    registry: Registry,
    session: Session,
    expected_learners: u32,
    semantic_profile_hash: [u8; 32],
    require_profile_binding: bool,
    expert_token_weights: bool,
    event_tx: mpsc::Sender<Event>,
    budget_cutoff: Arc<BudgetCutoff>,
    hello_auth: Arc<HelloAuth>,
    dispense: Option<Arc<crate::dispense_service::DispenseService>>,
    relay: Option<Arc<crate::sample_relay::RelayHub>>,
    first_frame_timeout: Duration,
) -> Result<()> {
    stream.ensure_nodelay();
    let (mut rd, mut wr) = tokio::io::split(stream);
    let first = match read_first_frame(first_frame_timeout, read_frame_limited(&mut rd, |msg_type| match msg_type {
        MSG_HELLO | MSG_DATA_HELLO | MSG_BW_PROBE | MSG_SUBSCRIBE => Ok(MAX_HELLO_FRAME),
        MSG_TASK_HELLO => Ok(crate::protocol::MAX_TASK_HELLO),
        crate::sample_relay::MSG_RELAY_HELLO => Ok(1024),
        crate::member_retire::MSG_MEMBER_RETIRE => Ok(crate::member_retire::MAX_MEMBER_RETIRE),
        other => bail!("first frame must be HELLO/DATA_HELLO/BW_PROBE/TASK_HELLO/SUBSCRIBE/RELAY_HELLO/MEMBER_RETIRE, got {other}"),
    }))
    .await
    {
        Ok(frame) => frame,
        Err(error) => {
            if error.downcast_ref::<std::io::Error>().is_none()
                && error.downcast_ref::<FirstFrameTimeout>().is_none()
            {
                let _ = send_direct(
                    &mut wr,
                    MSG_ERROR,
                    format!("invalid first frame: {error:#}").as_bytes(),
                )
                .await;
            }
            return Err(error);
        }
    };
    match first.msg_type {
        MSG_HELLO => {
            let body = match open_hello(hello_auth.key.as_deref(), &first.payload) {
                Ok(body) => body,
                Err(error) => {
                    let message = format!("HELLO authentication failed: {error:#}");
                    let _ = send_direct(&mut wr, MSG_ERROR, message.as_bytes()).await;
                    return Err(error);
                }
            };
            let parsed = match parse_hello(body, expected_learners) {
                Ok(parsed) => parsed,
                Err(error) => {
                    let message = format!("invalid HELLO: {error:#}");
                    let _ = send_direct(&mut wr, MSG_ERROR, message.as_bytes()).await;
                    return Err(error);
                }
            };
            if let Err(error) = crate::tls::authorize_hello(&peer_identity, parsed.learner_id) {
                let message = format!("HELLO authorization failed: {error:#}");
                let _ = send_direct(&mut wr, MSG_ERROR, message.as_bytes()).await;
                return Err(error);
            }
            let ParsedHello {
                learner_id,
                generation,
                dtype,
                layout,
                layout_fingerprint,
                session_contract_hash,
                syncer_profile_hash,
                num_streams,
                max_init_payload,
                max_push_payload,
                compat_group,
                ext,
            } = parsed;
            let profile_error = match syncer_profile_hash {
                Some(offered) if offered != semantic_profile_hash => {
                    Some("HELLO syncer semantic profile does not match the running server")
                }
                None if require_profile_binding => {
                    Some("HELLO is missing the required syncer semantic profile binding")
                }
                _ if ext.expert_tokens != expert_token_weights => Some(if expert_token_weights {
                    "the syncer weights experts by routed tokens; this HELLO does not send expert token counts"
                } else {
                    "this HELLO sends expert token counts; the syncer runs without expert token weights"
                }),
                _ => None,
            };
            if let Some(message) = profile_error {
                // Refuse this connection only; the running session is unaffected.
                send_direct(&mut wr, MSG_ERROR, message.as_bytes()).await?;
                warn!(learner_id, generation, "rejected HELLO, session keeps running: {message}");
                return Ok(());
            }
            let num_fragments = layout.fragments.len();
            let offered = SessionSpec {
                dtype,
                layout: layout.clone(),
                layout_fingerprint,
                session_contract_hash,
                syncer_profile_hash,
                compat_group,
            };
            // A HELLO whose contract differs from the
            // established session is refused on this connection only (MSG_ERROR
            // naming both hashes). The syncer and the islands already admitted
            // keep running; one mis-wired island (e.g. a Miles island in a verl
            // session) must not stop the whole run. The first HELLO still
            // establishes the session contract.
            if let Some(message) = check_pinned_contract(hello_auth.expected_contract, &offered) {
                send_direct(&mut wr, MSG_ERROR, message.as_bytes()).await?;
                warn!(learner_id, generation, "rejected HELLO, session keeps running: {message}");
                return Ok(());
            }
            match admit_session(&session, offered, hello_auth.strict_identity) {
                Ok(None) => {}
                Ok(Some(note)) => {
                    warn!(learner_id, generation, "{note}");
                    append_identity_admission(hello_auth.event_tape.as_deref(), learner_id, generation, &note);
                }
                Err(message) => {
                    send_direct(&mut wr, MSG_ERROR, message.as_bytes()).await?;
                    warn!(learner_id, generation, "rejected HELLO, session keeps running: {message}");
                    return Ok(());
                }
            }
            let member = Member {
                learner_id,
                generation,
            };
            let max_chunked_inner = 13u64
                .checked_add(max_init_payload.max(max_push_payload))
                .context("chunked inner-frame limit overflow")?;
            let (tx, rx) = mpsc::channel::<OutFrame>(WRITER_QUEUE);
            let group = Arc::new(Group {
                member,
                dtype,
                expert_tokens: ext.expert_tokens,
                layout,
                layout_fingerprint,
                session_contract_hash,
                num_streams,
                max_init_payload,
                max_push_payload,
                max_chunked_inner,
                control: tx,
                data: Mutex::new(HashMap::new()),
                msg_id: AtomicU64::new(0),
                rr: AtomicUsize::new(0),
                reasm: Mutex::new(HashMap::new()),
                wire: wire_counter(learner_id),
                readers: Arc::new(ReaderGate::default()),
            });
            let registration =
                { registry.lock().unwrap().register_group_with(group.clone(), Instant::now(), ext) };
            let replaced = match registration {
                Ok((replaced, admission)) => {
                    if admission == Admission::Rejoin {
                        info!(learner_id, generation, "island re-joined after lease expiry");
                    }
                    if ext.recover {
                        info!(learner_id, generation, "island asks for peer recovery");
                    }
                    replaced
                }
                Err(error) => {
                    let message = match error {
                        RegisterError::Duplicate => format!(
                            "duplicate connection generation {generation} for learner {learner_id}"
                        ),
                        // Starts with the fence prefix so the client stops
                        // instead of redialing the same stale epoch.
                        RegisterError::Fenced(reason @ AdmitError::StaleSyncerEpoch { .. }) => format!(
                            "{reason} (learner {learner_id} generation {generation}); relaunch the island for this syncer"
                        ),
                        RegisterError::Fenced(reason) => format!(
                            "refused generation {generation} for learner {learner_id}: {reason}"
                        ),
                    };
                    send_direct(&mut wr, MSG_ERROR, message.as_bytes()).await?;
                    bail!(message);
                }
            };
            tokio::spawn(writer_task(wr, rx, group.wire.clone()));
            info!(
                learner_id,
                generation, num_streams, "learner connected (layout: {} fragments)", num_fragments
            );
            if let Some(previous) = replaced {
                warn!(
                    learner_id,
                    old_generation = previous.generation,
                    generation,
                    "new connection generation supersedes learner for future rounds"
                );
            }
            event_tx
                .send(Event::Hello {
                    group: group.clone(),
                })
                .await
                .ok();
            // Only now may this generation's data streams queue events.
            group.readers.mark_hello_queued();
            let res = read_loop(&mut rd, &group, &event_tx, &budget_cutoff).await;
            registry.lock().unwrap().unregister(member);
            // A data stream may still be reading this generation's last PUSH
            // chunks; Disconnected must queue behind them.
            if !group.readers.close_and_wait(DATA_READER_DRAIN).await {
                warn!(learner_id, generation, "data streams still open after the control connection closed");
            }
            event_tx.send(Event::Disconnected { member }).await.ok();
            if let Some(line) = wire_bytes_line(&wire_bytes_snapshot()) {
                info!(learner_id, generation, "learner control connection closed; wire bytes per learner: {line}");
            }
            res
        }
        MSG_DATA_HELLO => {
            let (member, stream_idx) = match parse_data_hello(&first.payload) {
                Ok(parsed) => parsed,
                Err(error) => {
                    let message = format!("invalid DATA_HELLO: {error:#}");
                    let _ = send_direct(&mut wr, MSG_ERROR, message.as_bytes()).await;
                    return Err(error);
                }
            };
            if let Err(error) = crate::tls::authorize_data_hello(&peer_identity, member.learner_id) {
                let message = format!("DATA_HELLO authorization failed: {error:#}");
                let _ = send_direct(&mut wr, MSG_ERROR, message.as_bytes()).await;
                return Err(error);
            }
            let learner_id = member.learner_id;
            let generation = member.generation;
            let subscriber = crate::subscriber::is_subscriber_id(learner_id);
            // The control socket's HELLO may still be in flight; wait for it
            // (for a learner: until its Event::Hello is queued, so no event
            // of this stream can reach the coordinator before it).
            let mut group = None;
            for _ in 0..200 {
                group = if subscriber {
                    let hub = registry.lock().unwrap().subscribers.clone();
                    hub.and_then(|hub| hub.group(member))
                } else {
                    registry.lock().unwrap().groups.get(&member).cloned().filter(|g| g.readers.hello_queued())
                };
                if group.is_some() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            let Some(group) = group else {
                let message =
                    format!("DATA_HELLO for unknown learner {learner_id} generation {generation}");
                send_direct(&mut wr, MSG_ERROR, message.as_bytes()).await?;
                bail!(message);
            };
            if stream_idx >= group.num_streams {
                let message = format!(
                    "data stream index {stream_idx} out of bounds for {} streams",
                    group.num_streams
                );
                send_direct(&mut wr, MSG_ERROR, message.as_bytes()).await?;
                bail!(message);
            }
            let (tx, rx) = mpsc::channel::<OutFrame>(WRITER_QUEUE);
            let duplicate = {
                let mut data = group.data.lock().unwrap();
                if data.contains_key(&stream_idx) {
                    true
                } else {
                    data.insert(stream_idx, tx);
                    false
                }
            };
            if duplicate {
                let message = format!("duplicate data stream index {stream_idx}");
                send_direct(&mut wr, MSG_ERROR, message.as_bytes()).await?;
                bail!(message);
            }
            tokio::spawn(writer_task(wr, rx, group.wire.clone()));
            if subscriber {
                // Outbound only: a subscriber data stream must stay silent.
                let read = read_frame_limited(&mut rd, |msg_type| {
                    bail!("a subscriber data stream may not send message type {msg_type}")
                })
                .await;
                return match read {
                    Err(error) if error.downcast_ref::<std::io::Error>().is_some() => Ok(()),
                    Err(error) => Err(error),
                    Ok(_) => unreachable!(),
                };
            }
            let Some(_reader) = group.readers.enter() else {
                // The control connection already closed and its Disconnected
                // may be on its way: this stream sends nothing more.
                return Ok(());
            };
            read_loop(&mut rd, &group, &event_tx, &budget_cutoff).await
        }
        MSG_SUBSCRIBE => {
            serve_subscriber(
                rd,
                wr,
                &first.payload,
                &peer_identity,
                registry,
                session,
                semantic_profile_hash,
                hello_auth,
            )
            .await
        }
        crate::sample_relay::MSG_RELAY_HELLO => {
            crate::sample_relay::serve(&mut rd, &mut wr, &first.payload, &peer_identity, relay).await
        }
        MSG_BW_PROBE => {
            if let Err(error) = crate::tls::authorize_bw_probe(&peer_identity) {
                let message = format!("BW_PROBE authorization failed: {error:#}");
                let _ = send_direct(&mut wr, MSG_ERROR, message.as_bytes()).await;
                return Err(error);
            }
            let request = open_hello(hello_auth.key.as_deref(), &first.payload)
                .and_then(parse_bw_probe);
            let (upload, download) = match request {
                Ok(sizes) => sizes,
                Err(error) => {
                    let message = format!("invalid BW_PROBE: {error:#}");
                    let _ = send_direct(&mut wr, MSG_ERROR, message.as_bytes()).await;
                    return Err(error);
                }
            };
            let Some(_slot) = BwProbeSlot::acquire() else {
                let message = "too many concurrent BW_PROBE connections";
                send_direct(&mut wr, MSG_ERROR, message.as_bytes()).await?;
                bail!(message);
            };
            tokio::time::timeout(BW_PROBE_TIMEOUT, serve_bw_probe(&mut rd, &mut wr, upload, download))
                .await
                .context("BW_PROBE timed out")?
        }
        MSG_TASK_HELLO => match dispense {
            Some(service) => {
                crate::dispense_service::serve(rd, wr, &first.payload, &peer_identity, service).await
            }
            None => {
                let message = "dispense refused: this syncer has no task dispenser (--dispense)";
                let _ = send_direct(&mut wr, MSG_ERROR, message.as_bytes()).await;
                bail!(message)
            }
        },
        crate::member_retire::MSG_MEMBER_RETIRE => {
            crate::member_retire::serve(
                &mut wr,
                &first.payload,
                &peer_identity,
                hello_auth.key.as_deref(),
                &members,
                dispense,
            )
            .await
        }
        t => bail!("first frame must be HELLO/DATA_HELLO/BW_PROBE/TASK_HELLO/SUBSCRIBE/RELAY_HELLO/MEMBER_RETIRE, got {t}"),
    }
}

/// How long a closed control connection waits for its data streams' readers
/// before reporting the generation disconnected.
const DATA_READER_DRAIN: Duration = Duration::from_secs(10);

/// How long a SUBSCRIBE waits for the first learner to establish the session.
const SUBSCRIBE_SESSION_WAIT: Duration = Duration::from_secs(1800);

/// Admit one receive-only subscriber (`subscriber.rs`). Checks:
/// the MAC (subscribe domain), the HELLO body with a subscriber id below
/// `--max-subscribers`, dtype bf16, and the established session's layout
/// and fingerprint (and profile hash when offered). The session contract and
/// compat group are not compared: a subscriber never merges, so it may run
/// another card type. Nothing here touches the roster or the scheduler.
async fn serve_subscriber<R, W>(
    mut rd: R,
    mut wr: W,
    payload: &[u8],
    peer_identity: &PeerIdentity,
    registry: Registry,
    session: Session,
    semantic_profile_hash: [u8; 32],
    hello_auth: Arc<HelloAuth>,
) -> Result<()>
where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin + Send + 'static,
{
    let hub = registry.lock().unwrap().subscribers.clone();
    let Some(hub) = hub else {
        let message = "subscriber refused: this syncer runs without --max-subscribers";
        let _ = send_direct(&mut wr, MSG_ERROR, message.as_bytes()).await;
        bail!(message);
    };
    let parsed = open_subscribe(hello_auth.key.as_deref(), payload)
        .and_then(crate::subscriber::split_incarnation)
        .and_then(|(body, incarnation)| Ok((parse_hello_body(body, u32::MAX)?, incarnation)));
    let (parsed, incarnation) = match parsed {
        Ok(parsed) => parsed,
        Err(error) => {
            let message = format!("subscriber refused: invalid SUBSCRIBE: {error:#}");
            let _ = send_direct(&mut wr, MSG_ERROR, message.as_bytes()).await;
            return Err(error);
        }
    };
    if let Err(error) = crate::tls::authorize_subscribe(peer_identity, parsed.learner_id) {
        let message = format!("subscriber refused: {error:#}");
        let _ = send_direct(&mut wr, MSG_ERROR, message.as_bytes()).await;
        return Err(error);
    }
    let subscriber_id = parsed.learner_id & !crate::subscriber::SUBSCRIBER_ID_BIT;
    let holder = crate::members::Holder { learner_id: parsed.learner_id, incarnation };
    let refusal = if let Some(fenced) = hub.fenced(holder) {
        Some(fenced)
    } else if !crate::subscriber::is_subscriber_id(parsed.learner_id) {
        Some("subscriber refused: the SUBSCRIBE id lacks the subscriber bit".to_string())
    } else if hub.live_others(subscriber_id) >= hub.max as usize {
        Some(format!("subscriber refused: {} subscribers are connected (--max-subscribers {})", hub.max, hub.max))
    } else if parsed.dtype != DTYPE_BF16 {
        Some(format!("subscriber refused: SUBSCRIBE dtype {} (subscribers receive bf16, dtype 2)", parsed.dtype))
    } else if matches!(parsed.syncer_profile_hash, Some(offered) if offered != semantic_profile_hash) {
        Some("subscriber refused: SUBSCRIBE syncer semantic profile does not match the running server".to_string())
    } else {
        None
    };
    if let Some(message) = refusal {
        let _ = send_direct(&mut wr, MSG_ERROR, message.as_bytes()).await;
        bail!(message);
    }
    let member = Member { learner_id: parsed.learner_id, generation: parsed.generation };
    let num_fragments = parsed.layout.fragments.len();
    let (tx, rx) = mpsc::channel::<OutFrame>(WRITER_QUEUE);
    let group = Arc::new(Group {
        member,
        dtype: DTYPE_BF16,
        expert_tokens: false,
        layout: parsed.layout.clone(),
        layout_fingerprint: parsed.layout_fingerprint,
        session_contract_hash: parsed.session_contract_hash,
        num_streams: parsed.num_streams,
        max_init_payload: 0,
        max_push_payload: 0,
        max_chunked_inner: 0,
        control: tx,
        data: Mutex::new(HashMap::new()),
        msg_id: AtomicU64::new(0),
        rr: AtomicUsize::new(0),
        reasm: Mutex::new(HashMap::new()),
        // Its downlink bytes are counted under its subscriber id (head egress).
        wire: wire_counter(parsed.learner_id),
        readers: Arc::new(ReaderGate::default()),
    });
    // Its data streams may attach while it waits for the session.
    hub.waiting.lock().unwrap().insert(member, group.clone());
    let admitted = admit_subscriber(&mut wr, &parsed, &session).await;
    hub.waiting.lock().unwrap().remove(&member);
    admitted?;
    // Join the shared member table: a new incarnation of this sampler retires
    // its old one on every channel (its relay producer and its dispenser
    // holder too); the same incarnation (a reconnect) keeps everything.
    let joined = {
        let mut members = hub.members.lock().unwrap();
        let now = Instant::now();
        members.expire(now);
        match members.is_retired(holder) {
            true => Err(format!("{} {}", crate::subscriber::FENCED_PREFIX, members.fenced_text(holder))),
            false => Ok(members.join(holder, now)),
        }
    };
    match joined {
        Err(message) => {
            let _ = send_direct(&mut wr, MSG_ERROR, message.as_bytes()).await;
            bail!(message);
        }
        Ok(crate::members::Join::Joined { superseded: Some(old) }) => info!(
            subscriber = subscriber_id,
            incarnation,
            superseded = old.incarnation,
            "subscriber superseded an older incarnation of its sampler"
        ),
        Ok(_) => {}
    }
    let conn = Arc::new(SubscriberConn {
        group,
        subscriber_id,
        holder,
        pending: Mutex::new(crate::subscriber::Pending::new(num_fragments)),
        notify: tokio::sync::Notify::new(),
        needs_snapshot: std::sync::atomic::AtomicBool::new(true),
        closed: std::sync::atomic::AtomicBool::new(false),
        sent_fragments: AtomicU64::new(0),
    });
    tokio::spawn(writer_task(wr, rx, conn.group.wire.clone()));
    hub.register(conn.clone());
    hub.offer_latest(&conn);
    info!(
        subscriber = subscriber_id,
        generation = member.generation,
        incarnation,
        num_streams = parsed.num_streams,
        "subscriber connected (receive-only; not in the roster)"
    );
    tokio::spawn(subscriber_forwarder(conn.clone()));
    let result = subscriber_read_loop(&mut rd, &conn, &hub).await;
    hub.remove(&conn);
    info!(
        subscriber = subscriber_id,
        generation = member.generation,
        sent = conn.sent_fragments.load(Ordering::Relaxed),
        "subscriber disconnected"
    );
    result
}

/// Wait for the first learner HELLO to establish the session, then compare
/// the SUBSCRIBE layout with it; on a refusal the ERROR is already sent.
async fn admit_subscriber<W: AsyncWrite + Unpin>(
    wr: &mut W,
    parsed: &ParsedHello,
    session: &Session,
) -> Result<()> {
    let deadline = Instant::now() + SUBSCRIBE_SESSION_WAIT;
    let expected = loop {
        if let Some(spec) = session.lock().unwrap().as_ref() {
            break Some((spec.layout.clone(), spec.layout_fingerprint));
        }
        if Instant::now() >= deadline {
            break None;
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    };
    let Some((layout, fingerprint)) = expected else {
        let message = "subscriber refused: no learner session was established in time";
        let _ = send_direct(wr, MSG_ERROR, message.as_bytes()).await;
        bail!(message);
    };
    if layout != parsed.layout || fingerprint != parsed.layout_fingerprint {
        let message = format!(
            "subscriber refused: layout mismatch (session layout_fingerprint={} fragments={}, \
             SUBSCRIBE layout_fingerprint={} fragments={})",
            hex32(&fingerprint),
            layout.fragments.len(),
            hex32(&parsed.layout_fingerprint),
            parsed.layout.fragments.len(),
        );
        let _ = send_direct(wr, MSG_ERROR, message.as_bytes()).await;
        bail!(message);
    }
    Ok(())
}

/// With a key: verify and strip the trailing HMAC of a SUBSCRIBE (subscribe domain).
fn open_subscribe<'a>(key: Option<&[u8]>, payload: &'a [u8]) -> Result<&'a [u8]> {
    let Some(key) = key else { return Ok(payload) };
    if payload.len() < crate::hmac::HMAC_LEN {
        bail!("SUBSCRIBE shorter than its HMAC (island has no YETO_ISLAND_HMAC_KEY?)");
    }
    let (body, mac) = payload.split_at(payload.len() - crate::hmac::HMAC_LEN);
    let mut framed = Vec::with_capacity(crate::subscriber::SUBSCRIBE_MAC_DOMAIN.len() + body.len());
    framed.extend_from_slice(crate::subscriber::SUBSCRIBE_MAC_DOMAIN);
    framed.extend_from_slice(body);
    let expected = crate::hmac::hmac_sha256(key, &framed);
    let diff = expected.iter().zip(mac).fold(0u8, |acc, (x, y)| acc | (x ^ y));
    if diff != 0 {
        bail!("SUBSCRIBE HMAC mismatch (wrong or missing island HMAC key)");
    }
    Ok(body)
}

/// Largest upload or download one BW_PROBE connection may ask for.
const BW_PROBE_MAX_BYTES: u64 = 1 << 30;
const BW_PROBE_MAX_CONNECTIONS: usize = 64;
const BW_PROBE_TIMEOUT: Duration = Duration::from_secs(300);
static BW_PROBE_ACTIVE: AtomicUsize = AtomicUsize::new(0);

/// One of at most BW_PROBE_MAX_CONNECTIONS concurrent probe connections.
struct BwProbeSlot;

impl BwProbeSlot {
    fn acquire() -> Option<Self> {
        let previous = BW_PROBE_ACTIVE.fetch_add(1, Ordering::AcqRel);
        if previous >= BW_PROBE_MAX_CONNECTIONS {
            BW_PROBE_ACTIVE.fetch_sub(1, Ordering::AcqRel);
            return None;
        }
        Some(BwProbeSlot)
    }
}

impl Drop for BwProbeSlot {
    fn drop(&mut self) {
        BW_PROBE_ACTIVE.fetch_sub(1, Ordering::AcqRel);
    }
}

/// BW_PROBE body (after the HELLO-style HMAC trailer is removed):
/// u64 upload bytes, u64 download bytes, both at most BW_PROBE_MAX_BYTES.
fn parse_bw_probe(body: &[u8]) -> Result<(u64, u64)> {
    if body.len() != 16 {
        bail!("BW_PROBE body has {} bytes, expected 16", body.len());
    }
    let upload = u64::from_le_bytes(body[0..8].try_into().unwrap());
    let download = u64::from_le_bytes(body[8..16].try_into().unwrap());
    if upload > BW_PROBE_MAX_BYTES || download > BW_PROBE_MAX_BYTES {
        bail!("BW_PROBE asks for more than {BW_PROBE_MAX_BYTES} bytes per direction");
    }
    Ok((upload, download))
}

/// Read and discard `upload` raw bytes, acknowledge with their count, then
/// write `download` zero bytes and close. Nothing touches session state.
async fn serve_bw_probe<W: AsyncWrite + Unpin>(
    rd: &mut (impl tokio::io::AsyncReadExt + Unpin),
    wr: &mut W,
    upload: u64,
    download: u64,
) -> Result<()> {
    let mut buf = vec![0u8; 1 << 20];
    let mut remaining = upload;
    while remaining > 0 {
        let want = remaining.min(buf.len() as u64) as usize;
        let got = rd.read(&mut buf[..want]).await?;
        if got == 0 {
            bail!("BW_PROBE upload ended after {} of {upload} bytes", upload - remaining);
        }
        remaining -= got as u64;
    }
    wr.write_all(&upload.to_le_bytes()).await?;
    buf.fill(0);
    let mut remaining = download;
    while remaining > 0 {
        let take = remaining.min(buf.len() as u64) as usize;
        wr.write_all(&buf[..take]).await?;
        remaining -= take as u64;
    }
    wr.shutdown().await?;
    Ok(())
}

async fn send_direct<W: AsyncWrite + Unpin>(wr: &mut W, msg_type: u8, payload: &[u8]) -> Result<()> {
    let mut header = [0u8; 13];
    header[0..4].copy_from_slice(&MAGIC.to_le_bytes());
    header[4] = msg_type;
    header[5..13].copy_from_slice(&(payload.len() as u64).to_le_bytes());
    wr.write_all(&header).await?;
    wr.write_all(payload).await?;
    wr.flush().await?;
    Ok(())
}

/// Bytes on the wire per learner (every connection generation and stream):
/// frames this syncer wrote to an island (`sent`, the downlink a head pays
/// egress for) and frames it read from it (`recv`), 13-byte frame header
/// included. Bandwidth probes and refused connections are not counted.
/// Lock-free on the frame path: each connection holds its learner's counter.
#[derive(Debug, Default)]
struct WireCounter {
    sent: AtomicU64,
    recv: AtomicU64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct WireBytes {
    sent: u64,
    recv: u64,
}

/// Interval of the `wire bytes per learner` log line (only when a count changed).
const WIRE_BYTES_LOG_EVERY: Duration = Duration::from_secs(60);

fn wire_counters() -> &'static Mutex<BTreeMap<u32, Arc<WireCounter>>> {
    static WIRE: std::sync::OnceLock<Mutex<BTreeMap<u32, Arc<WireCounter>>>> = std::sync::OnceLock::new();
    WIRE.get_or_init(Default::default)
}

/// The counter of `learner_id`, created on first use (looked up once per connection).
fn wire_counter(learner_id: u32) -> Arc<WireCounter> {
    wire_counters().lock().unwrap().entry(learner_id).or_default().clone()
}

fn wire_bytes_snapshot() -> BTreeMap<u32, WireBytes> {
    wire_counters()
        .lock()
        .unwrap()
        .iter()
        .map(|(learner, c)| {
            (*learner, WireBytes { sent: c.sent.load(Ordering::Relaxed), recv: c.recv.load(Ordering::Relaxed) })
        })
        .collect()
}

/// `learner 0 sent=<B> recv=<B>; learner 1 ...`, None before any frame.
fn wire_bytes_line(counts: &BTreeMap<u32, WireBytes>) -> Option<String> {
    if counts.is_empty() {
        return None;
    }
    let total = counts.values().fold(WireBytes::default(), |acc, c| WireBytes {
        sent: acc.sent + c.sent,
        recv: acc.recv + c.recv,
    });
    let parts: Vec<String> = counts
        .iter()
        .map(|(learner, c)| format!("learner {learner} sent={} recv={}", c.sent, c.recv))
        .collect();
    Some(format!("{}; total sent={} recv={}", parts.join("; "), total.sent, total.recv))
}

/// Log the per-learner wire bytes every [`WIRE_BYTES_LOG_EVERY`] while they change.
async fn wire_bytes_logger() {
    let mut last: Option<BTreeMap<u32, WireBytes>> = None;
    loop {
        tokio::time::sleep(WIRE_BYTES_LOG_EVERY).await;
        let counts = wire_bytes_snapshot();
        if last.as_ref() == Some(&counts) {
            continue;
        }
        if let Some(line) = wire_bytes_line(&counts) {
            info!("wire bytes per learner: {line}");
        }
        last = Some(counts);
    }
}

async fn writer_task<W: AsyncWrite + Unpin + Send + 'static>(
    mut wr: W,
    mut rx: mpsc::Receiver<OutFrame>,
    wire: Arc<WireCounter>,
) {
    while let Some(frame) = rx.recv().await {
        let len: usize = frame.parts.iter().map(|p| p.len()).sum();
        let mut header = [0u8; 13];
        header[0..4].copy_from_slice(&MAGIC.to_le_bytes());
        header[4] = frame.msg_type;
        header[5..13].copy_from_slice(&(len as u64).to_le_bytes());
        let write = async {
            wr.write_all(&header).await?;
            for part in &frame.parts {
                wr.write_all(part).await?;
            }
            wr.flush().await?;
            std::io::Result::Ok(())
        };
        match tokio::time::timeout(WRITE_TIMEOUT, write).await {
            Ok(Ok(())) => {
                wire.sent.fetch_add(len as u64 + 13, Ordering::Relaxed);
                if let Some(written) = frame.written {
                    let _ = written.send(());
                }
            }
            Ok(Err(e)) => {
                warn!("write failed: {e}");
                return;
            }
            Err(_) => {
                warn!("write timed out; dropping connection");
                return;
            }
        }
    }
}

async fn read_loop(
    rd: &mut (impl tokio::io::AsyncReadExt + Unpin),
    group: &Arc<Group>,
    event_tx: &mpsc::Sender<Event>,
    budget_cutoff: &BudgetCutoff,
) -> Result<()> {
    let mut inits = std::collections::VecDeque::new();
    let result = read_frames(rd, group, event_tx, budget_cutoff, &mut inits).await;
    // A failed INIT decode is this connection's protocol error too.
    let decoded = reap_init_params(&mut inits, true).await;
    if let (Ok(()), Err(error)) = (&result, &decoded) {
        report_protocol_error(group, error).await;
    }
    result.and(decoded)
}

async fn read_frames(
    rd: &mut (impl tokio::io::AsyncReadExt + Unpin),
    group: &Arc<Group>,
    event_tx: &mpsc::Sender<Event>,
    budget_cutoff: &BudgetCutoff,
    inits: &mut std::collections::VecDeque<tokio::task::JoinHandle<Result<()>>>,
) -> Result<()> {
    loop {
        if let Err(error) = reap_init_params(inits, false).await {
            report_protocol_error(group, &error).await;
            return Err(error);
        }
        let mut header_at: Option<Instant> = None;
        let frame = match read_frame_limited(rd, |msg_type| {
            header_at = Some(Instant::now());
            match msg_type {
                MSG_INIT_PARAMS => Ok(group.max_init_payload),
                MSG_INIT_DIGEST => Ok(init_digest_payload_len(group.layout.fragments.len())),
                MSG_PUSH_FRAGMENT => Ok(group.max_push_payload),
                MSG_HEARTBEAT => Ok(12),
                MSG_LEAVE => Ok(5),
                MSG_FINAL_ACK => Ok(10),
                MSG_BUDGET_DONE => Ok(8),
                MSG_CHUNK => Ok(CHUNK_HEADER_SIZE + CHUNK_SIZE as u64),
                recovery::MSG_PEER_SNAPSHOT_READY
                | recovery::MSG_RECOVERY_RESTORED
                | recovery::MSG_RECOVERY_FAILED => Ok(recovery::MAX_RECOVERY_FRAME),
                other => bail!(
                    "unexpected direct message type {other} from learner {} generation {}",
                    group.member.learner_id,
                    group.member.generation
                ),
            }
        })
        .await
        {
            Ok(frame) => frame,
            Err(error) => {
                if error.downcast_ref::<std::io::Error>().is_none() {
                    report_protocol_error(group, &error).await;
                }
                return Err(error);
            }
        };
        group.wire.recv.fetch_add(frame.payload.len() as u64 + 13, Ordering::Relaxed);
        let dispatched = match frame.msg_type {
            MSG_CHUNK => match reassemble(group, &frame.payload) {
                Ok(Some((inner, _))) if inner.msg_type == MSG_INIT_PARAMS => {
                    inits.push_back(spawn_init_params(group, inner, event_tx));
                    Ok(())
                }
                Ok(Some((inner, recv_seconds))) => {
                    dispatch_inner(
                        group,
                        inner.msg_type,
                        inner.payload(),
                        recv_seconds,
                        event_tx,
                        budget_cutoff,
                    )
                    .await
                }
                Ok(None) => Ok(()),
                Err(error) => Err(error),
            },
            t => {
                let recv_seconds = header_at.map_or(0.0, |at| at.elapsed().as_secs_f64());
                dispatch_inner(group, t, &frame.payload, recv_seconds, event_tx, budget_cutoff).await
            }
        };
        if let Err(error) = dispatched {
            report_protocol_error(group, &error).await;
            return Err(error);
        }
    }
}

async fn report_protocol_error(group: &Arc<Group>, error: &anyhow::Error) {
    let _ = group
        .send_small(MSG_ERROR, bytes::Bytes::from(format!("{error:#}")))
        .await;
}

/// Adds one chunk; a completed message comes back with its receive time
/// (first chunk to last chunk).
fn reassemble(group: &Arc<Group>, payload: &[u8]) -> Result<Option<(Reassembled, f64)>> {
    let mut r = Reader(payload);
    let msg_id = r.u64()?;
    let total_u64 = r.u64()?;
    if total_u64 > group.max_chunked_inner {
        bail!(
            "chunked inner frame length {total_u64} exceeds negotiated limit {}",
            group.max_chunked_inner
        );
    }
    let total = usize::try_from(total_u64).context("chunk total does not fit usize")?;
    let offset = usize::try_from(r.u64()?).context("chunk offset does not fit usize")?;
    let data = r.rest();
    if data.is_empty() {
        bail!("empty chunk");
    }
    let end = offset
        .checked_add(data.len())
        .context("chunk offset overflow")?;
    if end > total {
        bail!("chunk overflow");
    }
    let mut reasm = group.reasm.lock().unwrap();
    if !reasm.contains_key(&msg_id) {
        if reasm.len() >= MAX_PARTIAL_MESSAGES {
            bail!("too many partial chunked messages");
        }
        let mut buf = Vec::new();
        buf.try_reserve_exact(total)
            .map_err(|error| anyhow::anyhow!("cannot allocate chunked frame: {error}"))?;
        buf.resize(total, 0);
        reasm.insert(
            msg_id,
            PartialMsg {
                started: Instant::now(),
                buf,
                filled: 0,
                ranges: Vec::new(),
            },
        );
    }
    let entry = reasm
        .get_mut(&msg_id)
        .context("chunk reassembly state disappeared")?;
    if entry.buf.len() != total {
        bail!("chunk total changed within one message");
    }
    if entry
        .ranges
        .iter()
        .any(|(old_start, old_end)| offset < *old_end && *old_start < end)
    {
        bail!("overlapping chunk");
    }
    entry.buf[offset..end].copy_from_slice(data);
    entry.filled += data.len();
    entry.ranges.push((offset, end));
    if entry.filled < total {
        return Ok(None);
    }
    if entry.filled != total {
        bail!("chunk byte count exceeds frame length");
    }
    let msg = reasm.remove(&msg_id).unwrap();
    drop(reasm);
    let recv_seconds = msg.started.elapsed().as_secs_f64();
    // The reassembled buffer is a complete inner frame.
    let buf = msg.buf;
    if buf.len() < 13 {
        bail!("inner frame too short");
    }
    let mut r = Reader(&buf);
    let magic = r.u32()?;
    if magic != MAGIC {
        bail!("bad inner magic");
    }
    let msg_type = r.u8()?;
    let len = r.u64()? as usize;
    if r.rest().len() != len {
        bail!("inner frame length mismatch");
    }
    // The payload stays in the buffer: copying a model-sized INIT out of it
    // was one more single-threaded pass on the read loop.
    Ok(Some((Reassembled { msg_type, buf }, recv_seconds)))
}

/// A reassembled inner frame: its 13-byte header, then the payload.
struct Reassembled {
    msg_type: u8,
    buf: Vec<u8>,
}

impl Reassembled {
    fn payload(&self) -> &[u8] {
        &self.buf[13..]
    }
}

/// INIT_PARAMS of one connection hashed and decoded at once, off its read
/// loop. Each holds a fragment (~30 GB transient for a 120B f32 fragment:
/// the payload and its decoded values), and the digest is one sequential
/// ~1.6 GB/s pass, so the read loop keeps receiving the next fragments
/// while earlier ones are checked instead of stalling its stream.
const INIT_PIPELINE: usize = 4;

/// Validate, hash and decode one INIT_PARAMS payload: (fragment, SHA-256 of
/// its tensor bytes, values).
fn decode_init_params(group: &Group, payload: &[u8]) -> Result<(u32, [u8; 32], Vec<f32>)> {
    if group.member.learner_id != 0 {
        bail!("only learner 0 may send INIT_PARAMS");
    }
    let mut r = Reader(payload);
    let fragment_id = r.u32()?;
    let fragment = group
        .layout
        .fragments
        .get(fragment_id as usize)
        .with_context(|| format!("INIT_PARAMS for unknown fragment {fragment_id}"))?;
    let numel = fragment.numel()?;
    let bytes = r.rest();
    let expected = tensor_nbytes(bulk_dtype(group.dtype), numel)?;
    if bytes.len() != expected {
        bail!(
            "INIT_PARAMS fragment {fragment_id} has {} tensor bytes, expected {expected}",
            bytes.len()
        );
    }
    // The digest is one sequential pass; decode the values meanwhile.
    let (sha256, values) = std::thread::scope(|scope| {
        let digest = scope.spawn(|| crate::sha256::digest(bytes));
        let mut values = Vec::new();
        let decoded = decode_tensor_with(crate::par::default_threads(), bulk_dtype(group.dtype), bytes, &mut values);
        (digest.join().expect("INIT digest thread panicked"), decoded.map(|()| values))
    });
    Ok((fragment_id, sha256, values?))
}

/// Hash and decode a reassembled INIT_PARAMS on the blocking pool, then
/// hand it to the coordinator. The coordinator applies INITs in any
/// order (each fragment once, from the current generation only).
fn spawn_init_params(
    group: &Arc<Group>,
    inner: Reassembled,
    event_tx: &mpsc::Sender<Event>,
) -> tokio::task::JoinHandle<Result<()>> {
    let (group, event_tx) = (Arc::clone(group), event_tx.clone());
    tokio::spawn(async move {
        let member = group.member;
        let (fragment_id, sha256, values) =
            tokio::task::spawn_blocking(move || decode_init_params(&group, inner.payload()))
                .await
                .context("INIT_PARAMS decoder panicked")??;
        event_tx
            .send(Event::Init {
                member,
                fragment_id,
                values,
                sha256,
            })
            .await
            .ok();
        Ok(())
    })
}

/// Wait for the finished (all, with `all`) INIT_PARAMS decoders of a read
/// loop, oldest first; the first failure is returned.
async fn reap_init_params(
    pending: &mut std::collections::VecDeque<tokio::task::JoinHandle<Result<()>>>,
    all: bool,
) -> Result<()> {
    while let Some(oldest) = pending.front() {
        if !all && !oldest.is_finished() && pending.len() < INIT_PIPELINE {
            break;
        }
        let oldest = pending.pop_front().expect("front exists");
        oldest.await.context("INIT_PARAMS task panicked")??;
    }
    Ok(())
}

async fn dispatch_inner(
    group: &Arc<Group>,
    msg_type: u8,
    payload: &[u8],
    recv_seconds: f64,
    event_tx: &mpsc::Sender<Event>,
    budget_cutoff: &BudgetCutoff,
) -> Result<()> {
    match msg_type {
        MSG_INIT_PARAMS => {
            let (fragment_id, sha256, values) = decode_init_params(group, payload)?;
            event_tx
                .send(Event::Init {
                    member: group.member,
                    fragment_id,
                    values,
                    sha256,
                })
                .await
                .ok();
        }
        MSG_INIT_DIGEST => {
            if bulk_dtype(group.dtype) != DTYPE_F32 {
                bail!("INIT_DIGEST needs an f32-bulk session (dtype {})", group.dtype);
            }
            let digests = InitDigests::decode(payload, group.member.learner_id)?;
            if digests.first as usize + digests.digests.len() > group.layout.fragments.len() {
                bail!(
                    "INIT_DIGEST covers fragments {}..{}, layout has {}",
                    digests.first,
                    digests.first as usize + digests.digests.len(),
                    group.layout.fragments.len()
                );
            }
            event_tx
                .send(Event::InitDigest {
                    member: group.member,
                    digests,
                })
                .await
                .ok();
        }
        MSG_PUSH_FRAGMENT => {
            let mut r = Reader(payload);
            let learner_id = r.u32()?;
            if learner_id != group.member.learner_id {
                bail!(
                    "PUSH_FRAGMENT learner id {learner_id} does not match connected group {}",
                    group.member.learner_id
                );
            }
            let fragment_id = r.u32()?;
            let global_step = r.u64()?;
            let round_attempt = r.u32()?;
            if round_attempt == 0 {
                bail!("PUSH_FRAGMENT round_attempt must be positive");
            }
            let base_version = r.u64()?;
            let local_step = r.u64()?;
            let c_steps = r.u32()?;
            let c_tokens = r.u64()?;
            if c_steps == 0 {
                bail!("PUSH_FRAGMENT c_steps must be positive");
            }
            let fragment = group
                .layout
                .fragments
                .get(fragment_id as usize)
                .with_context(|| format!("PUSH_FRAGMENT for unknown fragment {fragment_id}"))?;
            let numel = fragment.numel()?;
            let tensor_scales = if group.expert_tokens {
                Some(
                    decode_expert_tags(&mut r, fragment.tensor_numels.len())
                        .with_context(|| format!("PUSH_FRAGMENT fragment {fragment_id}"))?,
                )
            } else {
                None
            };
            let bytes = r.rest();
            let segments = push_segments(group.dtype, numel, &fragment.tensor_numels)?;
            let wire = PushWire { dtype: group.dtype, segments, bytes: Vec::new() };
            let outer_gradient = decode_push_segments_to_gradient(&wire, bytes)
                .with_context(|| format!("PUSH_FRAGMENT fragment {fragment_id}"))?;
            // Only a payload smaller than its gradient is worth keeping.
            let wire = (bytes.len() < 4 * numel).then(|| PushWire { bytes: bytes.to_vec(), ..wire });
            event_tx
                .send(Event::Push {
                    member: group.member,
                    push: Push {
                        learner_id,
                        fragment_id,
                        global_step,
                        round_attempt,
                        base_version,
                        local_step,
                        c_steps,
                        c_tokens,
                        outer_gradient,
                        tensor_scales,
                        wire,
                        transfer: PushTransfer {
                            recv_seconds,
                            arrived_unix: unix_now(),
                        },
                    },
                })
                .await
                .ok();
        }
        MSG_HEARTBEAT => {
            let mut r = Reader(payload);
            let learner_id = r.u32()?;
            let local_step = r.u64()?;
            if learner_id != group.member.learner_id {
                bail!(
                    "HEARTBEAT learner id {learner_id} does not match connected group {}",
                    group.member.learner_id
                );
            }
            if r.remaining() != 0 {
                bail!("trailing bytes in HEARTBEAT");
            }
            event_tx
                .send(Event::Heartbeat {
                    member: group.member,
                    local_step,
                })
                .await
                .ok();
        }
        MSG_LEAVE => {
            let mut r = Reader(payload);
            let learner_id = r.u32()?;
            let reason = r.u8()?;
            if learner_id != group.member.learner_id {
                bail!(
                    "LEAVE learner id {learner_id} does not match connected group {}",
                    group.member.learner_id
                );
            }
            if r.remaining() != 0 {
                bail!("trailing bytes in LEAVE");
            }
            event_tx
                .send(Event::Leave {
                    member: group.member,
                    reason,
                })
                .await
                .ok();
        }
        MSG_FINAL_ACK => {
            let global_step = decode_final_ack(payload)?;
            event_tx
                .send(Event::FinalAck {
                    member: group.member,
                    global_step,
                })
                .await
                .ok();
        }
        MSG_BUDGET_DONE => {
            let local_steps = decode_budget_done(payload)?;
            // This is the cutoff linearization point.  It must precede event
            // queueing so a report waiting behind ordinary traffic still
            // closes the scheduler gate immediately.
            budget_cutoff.request();
            // The first report closes the scheduler gate, but it must not
            // make a later learner's otherwise-valid report unsendable. Each
            // queue operation gets its own bounded timeout; report collection
            // separately enforces a progress lease per logical learner.
            tokio::time::timeout(
                budget_cutoff.timeout(),
                event_tx.send(Event::BudgetDone {
                    member: group.member,
                    local_steps,
                }),
            )
            .await
            .context("timed out queueing BUDGET_DONE")?
            .context("event channel closed while queueing BUDGET_DONE")?;
        }
        recovery::MSG_PEER_SNAPSHOT_READY | recovery::MSG_RECOVERY_RESTORED | recovery::MSG_RECOVERY_FAILED => {
            let fragments = group.layout.fragments.len();
            let msg = match msg_type {
                recovery::MSG_PEER_SNAPSHOT_READY => {
                    RecoveryMsg::SnapshotReady(recovery::SnapshotReady::decode(payload, fragments)?)
                }
                recovery::MSG_RECOVERY_RESTORED => {
                    RecoveryMsg::Restored(recovery::decode_restored(payload, fragments)?)
                }
                _ => RecoveryMsg::Failed(recovery::decode_failed(payload)?),
            };
            event_tx.send(Event::Recovery { member: group.member, msg }).await.ok();
        }
        t => bail!(
            "unexpected message type {t} from learner {} generation {}",
            group.member.learner_id,
            group.member.generation
        ),
    }
    Ok(())
}

// --- scheduler -------------------------------------------------------------

fn encode_pull(fragment_id: usize, global_step: u64, round_attempt: u32) -> bytes::Bytes {
    let mut payload = Vec::with_capacity(16);
    payload.extend_from_slice(&(fragment_id as u32).to_le_bytes());
    payload.extend_from_slice(&global_step.to_le_bytes());
    payload.extend_from_slice(&round_attempt.to_le_bytes());
    bytes::Bytes::from(payload)
}

async fn send_small_until_cutoff(
    group: &Arc<Group>,
    msg_type: u8,
    payload: bytes::Bytes,
    budget_cutoff: &BudgetCutoff,
) -> bool {
    if !budget_cutoff.enabled {
        let _ = group.send_small(msg_type, payload).await;
        return true;
    }
    tokio::select! {
        biased;
        _ = budget_cutoff.wait_requested() => false,
        _ = group.send_small(msg_type, payload) => true,
    }
}

async fn send_tensor_until_cutoff(
    group: &Arc<Group>,
    msg_type: u8,
    prefix: &[u8],
    dtype: u8,
    values: &[f32],
    budget_cutoff: &BudgetCutoff,
) -> Result<bool> {
    if !budget_cutoff.enabled {
        group
            .send_tensor_large(msg_type, prefix, dtype, values)
            .await?;
        return Ok(true);
    }
    tokio::select! {
        biased;
        _ = budget_cutoff.wait_requested() => Ok(false),
        result = group.send_tensor_large(msg_type, prefix, dtype, values) => result.map(|()| true),
    }
}

async fn send_fragment_until_cutoff(
    st: &GlobalState,
    group: &Arc<Group>,
    p: usize,
    msg_type: u8,
    dtype: u8,
    budget_cutoff: &BudgetCutoff,
) -> Result<bool> {
    if let Some(encoded) = recovery_bcast(st, p, msg_type) {
        return send_tensor_until_cutoff(
            group,
            msg_type,
            &encoded.prefix,
            encoded.dtype,
            &encoded.values,
            budget_cutoff,
        )
        .await;
    }
    let mut prefix = [0u8; 12];
    prefix[..4].copy_from_slice(&(p as u32).to_le_bytes());
    prefix[4..].copy_from_slice(&st.versions[p].to_le_bytes());
    send_tensor_until_cutoff(
        group,
        msg_type,
        &prefix,
        dtype,
        &st.params[p],
        budget_cutoff,
    )
    .await
}

/// A BCAST outside publication (initial cut, HELLO/reconnect recovery) on a
/// bf16-downlink session: always FULL, carrying the shared anchor.
fn recovery_bcast(st: &GlobalState, p: usize, msg_type: u8) -> Option<crate::downlink::EncodedBcast> {
    if msg_type != MSG_BCAST_FRAGMENT {
        return None;
    }
    st.downlink
        .as_ref()
        .map(|anchors| anchors.lock().unwrap().resend(p, st.versions[p], &st.params[p]))
}

async fn send_pull_until_cutoff(
    groups: &[Arc<Group>],
    pull: &bytes::Bytes,
    budget_cutoff: &BudgetCutoff,
) -> bool {
    for group in groups {
        if !send_small_until_cutoff(group, MSG_PULL_REQ, pull.clone(), budget_cutoff).await {
            return false;
        }
    }
    true
}

async fn recv_init_event(
    events: &mut mpsc::Receiver<Event>,
    budget_cutoff: &BudgetCutoff,
    reports_received: usize,
    learners: u32,
) -> Result<Event> {
    let event = match budget_cutoff.deadline() {
        Some(deadline) => tokio::time::timeout_at(deadline, events.recv())
            .await
            .map_err(|_| {
                anyhow::anyhow!(
                    "learner-budget cutoff timed out during initialization/report collection: \
                     received {reports_received}/{learners} BUDGET_DONE reports"
                )
            })?,
        None => events.recv().await,
    };
    event.context("event channel closed")
}

/// A lenient local-init disagreement (per fragment and report): logged at
/// debug only; each disagreeing island gets one summary warning and one
/// `init_digest_fallback_upload` tape event when the initial cut goes out.
fn warn_local_init(warning: Option<String>) {
    if let Some(message) = warning {
        tracing::debug!("local init: {message}");
    }
}

/// One `{"event": <event>, "value": 1, <fields>, "message": ...}` line on the event tape.
fn append_tape_event(path: Option<&std::path::Path>, event: &str, fields: &str, message: &str) {
    use std::io::Write;

    let Some(path) = path else {
        return;
    };
    let line = format!(
        "{{\"event\":{},\"value\":1{fields},\"message\":{}}}\n",
        crate::dispense::json_str(event),
        crate::dispense::json_str(message)
    );
    let result = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut file| file.write_all(line.as_bytes()));
    if let Err(error) = result {
        warn!("event tape write failed: {error}");
    }
}

/// One warning and one `init_digest_fallback_upload` tape event per
/// disagreeing island (`noted` keeps a redial's repeated report from
/// writing a second one).
fn note_local_init_fallback(
    cfg: &Config,
    init: &LocalInit,
    learner: u32,
    noted: &mut std::collections::BTreeSet<u32>,
) {
    if !noted.insert(learner) {
        return;
    }
    let mismatched = init.mismatched_fragments(learner);
    let message = format!(
        "learner {learner} reported local-init digests that differ from learner 0's \
         INIT on {mismatched} fragment(s); it gets the initial broadcast instead of \
         INIT_CONFIRM"
    );
    warn!("local init: {message}");
    append_tape_event(
        cfg.event_tape.as_deref(),
        "init_digest_fallback_upload",
        &format!(",\"learner_id\":{learner},\"mismatched_fragments\":{mismatched}"),
        &message,
    );
}

/// The islands did not start from the same weights: record the strict
/// failure, tell every connected island why, and stop the syncer.
async fn refuse_local_init(cfg: &Config, registry: &Registry, error: anyhow::Error) -> Result<()> {
    let message = format!("{error:#}");
    append_strict_failure(cfg.event_tape.as_deref(), "init_digest_mismatch", &message);
    // The syncer exits right after; wait until each writer task has written
    // the frame, or the islands would see a bare closed connection instead
    // of the reason.
    let mut written = Vec::new();
    for group in current_groups(registry) {
        let (done, wait) = tokio::sync::oneshot::channel();
        let frame = OutFrame { msg_type: MSG_ERROR, parts: vec![message.clone().into()], written: Some(done) };
        if group.control.send(frame).await.is_ok() {
            written.push(wait);
        }
    }
    let _ = tokio::time::timeout(Duration::from_secs(2), wait_all_written(written)).await;
    bail!("RL strict failure init_digest_mismatch: {message}");
}

/// Wait for every receiver (a dropped sender counts as done).
async fn wait_all_written(receivers: Vec<tokio::sync::oneshot::Receiver<()>>) {
    for receiver in receivers {
        let _ = receiver.await;
    }
}

/// Connected learners the scheduler waits for before the first round: every
/// learner with static membership, the launch quorum with dynamic membership.
fn startup_members(cfg: &Config) -> u32 {
    if cfg.membership.is_static() {
        cfg.learners
    } else {
        (cfg.membership.min_launch_members(cfg.quorum) as u32).clamp(1, cfg.learners)
    }
}

async fn scheduler(
    cfg: Config,
    mut events: mpsc::Receiver<Event>,
    registry: Registry,
    budget_cutoff: Arc<BudgetCutoff>,
) -> Result<()> {
    let mut state: Option<GlobalState> = None;
    let mut budget_reports: HashSet<u32> = HashSet::new();
    let strict_exact = cfg.max_base_lag == Some(0);
    let fixed_roster = strict_exact && cfg.quorum == cfg.learners && cfg.grace_ms == 0;
    // Dynamic membership writes island-pool records next to the merge records.
    let dynamic = !cfg.membership.is_static();
    let mut lease_expired: HashSet<Member> = HashSet::new();
    // Islands whose last generation disconnected without a LEAVE, since when;
    // after one lease with nothing connected their unanswered slots go.
    let absence_lease = if dynamic { cfg.membership.lease } else { None };
    let mut absent_since: HashMap<u32, Instant> = HashMap::new();
    // Rounds (step, fragment) each island was released from while it was
    // away; told to its next generation on HELLO (MSG_SLOTS_RELEASED).
    let mut released_slots: HashMap<u32, BTreeSet<(u64, u32)>> = HashMap::new();
    // LEAVE reasons of islands whose disconnect has not arrived yet.
    let mut leave_reasons: HashMap<Member, u8> = HashMap::new();
    let checkpoint_each_round = checkpoint_before_broadcast(&cfg);
    // Local-init digests (`local_init`); created with the state.
    let mut local_init: Option<LocalInit> = None;
    // Fallback islands already on the tape (--local-init-fallback).
    let mut fallback_noted = std::collections::BTreeSet::new();
    let mut resumed = false;

    // Phase 1: wait until every fragment is initialized (via INIT_PARAMS or
    // a resumed checkpoint) and the expected learners have connected (late
    // joiners are still served afterwards). Static membership waits for all
    // learners; dynamic membership starts once a round could launch.
    let start_members = startup_members(&cfg);
    info!(
        expected = cfg.learners,
        start_members, "waiting for learners and INIT_PARAMS"
    );
    loop {
        let connected = registry.lock().unwrap().current.len() as u32;
        if let Some(st) = &state {
            let budget_ready =
                budget_reports.is_empty() || budget_reports.len() == cfg.learners as usize;
            if st.all_initialized() && connected >= start_members && budget_ready {
                break;
            }
        }
        let init_event = recv_init_event(&mut events, &budget_cutoff, budget_reports.len(), cfg.learners);
        let event = match cfg.shutdown.as_deref() {
            Some(stop) => tokio::select! {
                biased;
                _ = stop.requested() => {
                    // Nothing merged yet: the checkpoint on disk (if any) is current.
                    info!("stop requested before training started; exiting");
                    return Ok(());
                }
                event = init_event => event?,
            },
            None => init_event.await?,
        };
        match event {
            Event::Fatal { metric, message } => {
                append_strict_failure(cfg.event_tape.as_deref(), metric, &message);
                bail!("RL strict failure {metric}: {message}");
            }
            Event::Hello { group } => {
                append_member_record(cfg.event_tape.as_deref(), "member_connected", group.member, "init");
                admit_recovering_outside_training(&registry, &group, "initialization").await;
                if dynamic {
                    append_pool_record(
                        cfg.event_tape.as_deref(),
                        "pool_join",
                        cfg.syncer_epoch,
                        &format!(
                            "\"island_id\":{},\"generation\":{},\"catch_up\":false,\"base_version\":0",
                            group.member.learner_id, group.member.generation
                        ),
                    );
                }
                if state.is_none() {
                    // Layout comes from the HELLO of the first learner.
                    // (All learners must build identical layouts.)
                    let mut st = new_state_for(&group, &cfg)?;
                    if let Some(service) = registry.lock().unwrap().dispense.clone() {
                        st.checkpoint_sidecars.push(service);
                    }
                    if cfg.resume {
                        if let Some(path) = cfg.checkpoint_path.as_ref().filter(|p| p.exists()) {
                            if let Err(error) = st.load_checkpoint(path) {
                                if strict_exact {
                                    let message = format!("cannot resume RL checkpoint: {error:#}");
                                    append_strict_failure(
                                        cfg.event_tape.as_deref(),
                                        "layout_hash_mismatch",
                                        &message,
                                    );
                                    bail!("RL strict failure layout_hash_mismatch: {message}");
                                }
                                return Err(error);
                            }
                            if strict_exact && !st.checkpoint_layout_verified {
                                let message = "RL checkpoint is missing its canonical layout hash";
                                append_strict_failure(
                                    cfg.event_tape.as_deref(),
                                    "layout_hash_mismatch",
                                    message,
                                );
                                bail!("RL strict failure layout_hash_mismatch: {message}");
                            }
                            if let Err(error) = validate_resumed_policy_sweep(&cfg, &st) {
                                let message =
                                    format!("cannot resume policy-sweep checkpoint: {error:#}");
                                append_strict_failure(
                                    cfg.event_tape.as_deref(),
                                    "policy_sweep_checkpoint_mismatch",
                                    &message,
                                );
                                bail!(
                                    "RL strict failure policy_sweep_checkpoint_mismatch: {message}"
                                );
                            }
                            if cfg.policy_sweep_fragments.is_some() {
                                if let Some(tape) = cfg.event_tape.as_deref() {
                                    append_policy_sweep_ledger_snapshot(tape, &st, "resume")?;
                                }
                            }
                            info!(step = st.global_step, "resumed from checkpoint");
                            resumed = true;
                            // Loading blocked this loop: heartbeats sent
                            // meanwhile are still queued, so restart the
                            // leases instead of expiring every island.
                            registry.lock().unwrap().membership.renew_all(Instant::now());
                            // A subscriber that joins before the next merge gets the resumed cut.
                            let hub = registry.lock().unwrap().subscribers.clone();
                            if let Some(hub) = hub {
                                hub.remember(&st);
                            }
                        }
                    }
                    local_init = Some(LocalInit::new(
                        st.owned_fragments(),
                        st.layout.fragments.len(),
                        !cfg.local_init_fallback,
                    ));
                    state = Some(st);
                }
            }
            Event::InitDigest { member, digests } => {
                if !is_current_member(&registry, member) {
                    continue;
                }
                let checked = local_init
                    .as_mut()
                    .context("INIT_DIGEST before HELLO")?
                    .on_digests(digests);
                match checked {
                    Ok(warning) => warn_local_init(warning),
                    Err(error) => refuse_local_init(&cfg, &registry, error).await?,
                }
            }
            Event::Init {
                member,
                fragment_id,
                values,
                sha256,
            } => {
                if !is_current_member(&registry, member) {
                    warn!(
                        learner_id = member.learner_id,
                        generation = member.generation,
                        "INIT_PARAMS from superseded connection dropped"
                    );
                    continue;
                }
                let st = state.as_mut().context("INIT before HELLO")?;
                if !st.initialized[fragment_id as usize] {
                    let checked = local_init.as_mut().unwrap().on_init(
                        fragment_id as usize,
                        member.learner_id,
                        sha256,
                    );
                    match checked {
                        Ok(warning) => warn_local_init(warning),
                        Err(error) => refuse_local_init(&cfg, &registry, error).await?,
                    }
                }
                st.init_fragment(fragment_id as usize, values)?;
                if st.all_initialized() {
                    info!("global parameters initialized");
                }
            }
            Event::Push { .. } => warn!("push before initialization; dropped"),
            // The lease runs from HELLO: an island that waits for the other
            // islands' INIT (or warms up its engine) keeps it by heartbeat.
            Event::Heartbeat { member, .. } => {
                registry.lock().unwrap().membership.renew(member, Instant::now());
            }
            Event::Leave { .. } => {}
            Event::FinalAck { member, .. } => warn!(
                learner_id = member.learner_id,
                generation = member.generation,
                "premature final acknowledgement dropped"
            ),
            Event::BudgetDone {
                member,
                local_steps,
            } => {
                let target = cfg
                    .learner_budget_steps
                    .context("received BUDGET_DONE outside learner-budget mode")?;
                if !is_current_member(&registry, member) {
                    bail!("BUDGET_DONE from a superseded learner");
                }
                record_budget_report(&mut budget_reports, target, member, local_steps)?;
            }
            Event::Disconnected { member } => {
                registry.lock().unwrap().disconnect_handled(member);
                append_member_record(cfg.event_tape.as_deref(), "member_disconnected", member, "init");
                warn!(
                    learner_id = member.learner_id,
                    generation = member.generation,
                    "disconnected during init"
                )
            }
            Event::Recovery { member, .. } => ignore_recovery_message(member, "initialization"),
        }
    }
    let mut st = state.unwrap();
    if budget_cutoff.deadline().is_some() || !budget_reports.is_empty() {
        let deadline = budget_cutoff
            .deadline()
            .context("learner-budget gate closed without a deadline")?;
        let target = cfg
            .learner_budget_steps
            .context("learner-budget gate closed outside learner-budget mode")?;
        let (drain_result, reports_result) = tokio::join!(
            drain_iso_before(&st, deadline),
            collect_budget_reports(
                target,
                cfg.learners,
                &mut budget_reports,
                &mut events,
                &registry,
                budget_cutoff.timeout(),
                cfg.event_tape.as_deref(),
                None,
            )
        );
        // Always finish the bounded backend drain even when a report is
        // malformed; a fatal report must not abandon accepted worker state.
        drain_result?;
        reports_result?;
        save_budget_checkpoint(&cfg, &st)?;
        return Ok(());
    }
    // A sharded head schedules only its own fragments and global steps
    // (crate::shard); unsharded, `owned` is every fragment and the steps
    // are 1..=total_steps.
    let schedule = st.schedule().clone();
    let num_fragments = schedule.owned().len() as u64;
    let last_step = schedule.last_step(cfg.total_steps);
    append_syncer_config(&cfg, &st, resumed, last_step);
    let mut step_rates = StepRates::default();
    // (step, attempt) whose quorum timeout is on the tape already.
    let mut timeouts_noted: HashSet<(u64, u32)> = HashSet::new();
    // Attempts whose expected islands all left (LEAVE, lease, absence) with
    // nothing pushed: relaunched at once with the members connected now,
    // not at the quorum timeout (dynamic membership only).
    let mut deserted_noted: HashSet<(u64, u32)> = HashSet::new();
    let mut arrival_gaps = ArrivalGaps::default();
    let mut last_sync_secs = 0.0f64; // previous round's merge+broadcast time

    // Once a marked run is actually going to make more progress, the old
    // marker must stop being publishable before any new round can commit.
    if cfg.mark_final_checkpoint && st.global_step < last_step {
        remove_final_marker(cfg.checkpoint_path.as_ref().unwrap())?;
    }

    // Persist a fresh version zero before its first BCAST. A resumed cut is
    // already committed and only needs to be rebroadcast.
    if checkpoint_each_round || cfg.policy_sweep_fragments.is_some() {
        if let Some(path) = cfg.checkpoint_path.as_ref() {
            if !cfg.resume || !path.exists() {
                save_checkpoint_renewing_leases(&st, path, &registry)?;
                info!(step = st.global_step, path = %path.display(), "checkpoint committed");
            }
        }
    } else {
        let started = Instant::now();
        if save_start_checkpoint(&cfg, &st, resumed, last_step)? && !cfg.background_checkpoint {
            // A synchronous start checkpoint blocked this loop as well.
            registry.lock().unwrap().membership.credit_pause(started, Instant::now());
        }
    }
    // Send everyone the initial (or resumed) global parameters so all
    // learners start bit-identical (also serves recovery for late joiners).
    // A checkpoint already at the terminal cut goes straight to lossless
    // FINAL delivery; a redundant full BCAST would only inflate receiver RSS.
    // Local init: islands whose digests agree with the applied INIT already
    // hold version 0 and only get INIT_CONFIRM. A resumed cut is not the
    // base checkpoint, so it is always broadcast.
    // Catch-ups and recovery replays go out on a
    // forwarder task per learner; so do the broadcasts (the
    // initial cut included) a learner's send queues cannot take now.
    let mut resends = BulkResends::new();
    if st.global_step < last_step {
        let confirm = local_init
            .as_ref()
            .filter(|_| !resumed)
            .and_then(|init| init.confirm().map(|digest| (init, digest)));
        let groups = current_groups(&registry);
        let (confirmed, rest): (Vec<_>, Vec<_>) = groups.into_iter().partition(|group| {
            confirm.is_some_and(|(init, _)| init.holds(group.member.learner_id))
        });
        if let Some((init, _)) = confirm {
            for learner in init.fallbacks() {
                note_local_init_fallback(&cfg, init, learner, &mut fallback_noted);
            }
        }
        if let Some((_, digest)) = confirm {
            for group in &confirmed {
                let payload = bytes::Bytes::copy_from_slice(&digest);
                if !send_small_until_cutoff(group, MSG_INIT_CONFIRM, payload, &budget_cutoff).await {
                    break;
                }
            }
            info!(
                confirmed = confirmed.len(),
                broadcast = rest.len(),
                "local init: islands kept their own version-0 weights"
            );
        }
        broadcast_initial_cut(&cfg, &st, &registry, &mut resends, &rest, &budget_cutoff).await;
    }

    // Phase 2: gather, compute, and commit are separate stages.  Torch SVD
    // matrices execute concurrently and may finish out of order, but only
    // this scheduler mutates coordinator state, strictly in fragment-step t
    // order.  A fragment remains busy across all three stages, preventing a
    // second round from observing an uncommitted version/momentum state. The
    // launch pipeline still overlaps learner compute and communication.
    let depth = (cfg.pipeline.max(1) as u64).min(num_fragments) as usize;
    let manual_floor = Duration::from_millis(cfg.min_round_interval_ms);
    let mut next_launch = Instant::now(); // earliest allowed next round launch
    let mut next_t = schedule.step_after(st.global_step);
    let mut next_commit_t = schedule.step_after(st.global_step);
    let mut inflight: Vec<Round> = Vec::new();
    let mut retry_defers = RetryDeferLog::default();
    let mut computing = tokio::task::JoinSet::<Result<ComputedRound>>::new();
    let mut ready: BTreeMap<u64, ComputedRound> = BTreeMap::new();
    let mut busy_fragments: HashSet<usize> = HashSet::new();
    let mut late_carry = LateCarry::new(cfg.membership.admit_lag(cfg.max_base_lag), fixed_roster);
    // Island pool: islands absent from a deadline merge and silent since.
    let mut silent = SilentMembers::default();
    // --async-checkpoint: the committed round whose checkpoint is in flight.
    let mut publishing: Option<PendingPublish> = None;
    // --checkpoint-at-steps: evaluation copies written off the scheduler.
    let mut eval_checkpoints = crate::eval_checkpoint::EvalCheckpoints::new(
        &cfg.checkpoint_at_steps,
        cfg.checkpoint_path.as_deref(),
        st.global_step,
    )?;
    let mut cutoff_established = false;
    let mut first_budget_report: Option<(Member, u64)> = None;
    let mut recovery = PeerRecovery::new(cfg.recovery.clone());
    let mut catch_ups: CatchUps<Arc<Group>> = CatchUps::new();
    // Bf16-downlink sessions too (background resends used to keep them inline): the
    // forwarder sends each fragment as a FULL with the shared anchor
    // (`ResendConn::owe`), as the inline catch-up did. Only
    // `--inline-resend` keeps the scheduler sending them itself.
    let background_resend = !cfg.inline_resend;
    if dynamic {
        write_pool_status(&cfg, &registry, st.global_step, "running");
    }
    // A stop signal (`crate::shutdown`): set once every round has drained.
    let mut stopped = false;
    let mut stop_logged = false;
    'outer: while next_t <= last_step
        || !inflight.is_empty()
        || !computing.is_empty()
        || !ready.is_empty()
        || publishing.is_some()
    {
        if budget_cutoff.deadline().is_some() {
            cutoff_established = true;
            break 'outer;
        }
        let stop_deadline = cfg.shutdown.as_ref().and_then(|stop| stop.deadline());
        if let Some(deadline) = stop_deadline {
            if !stop_logged {
                stop_logged = true;
                info!(
                    step = st.global_step,
                    gathering = inflight.len(),
                    computing = computing.len() + ready.len(),
                    "stopping: no new rounds; waiting for the rounds in flight"
                );
            }
            if Instant::now() >= deadline && !inflight.is_empty() {
                // A gathering round has not touched the state; after --resume
                // its step is launched again.
                let dropped: Vec<u64> = inflight.iter().map(|round| round.t).collect();
                warn!(steps = ?dropped, "stop timeout: abandoning the rounds still gathering");
                for round in inflight.drain(..) {
                    busy_fragments.remove(&round.p);
                }
            } else if !inflight.is_empty() {
                // A round that holds no delta and none of whose islands is
                // still connected cannot close: do not wait the timeout out.
                let orphaned: Vec<usize> = {
                    let registry = registry.lock().unwrap();
                    inflight
                        .iter()
                        .enumerate()
                        .filter(|(_, round)| {
                            round.pushes.is_empty()
                                && round.carried.is_empty()
                                && !round.expected_members.iter().any(|m| registry.groups.contains_key(m))
                        })
                        .map(|(i, _)| i)
                        .collect()
                };
                if !orphaned.is_empty() {
                    let steps: Vec<u64> = orphaned.iter().map(|&i| inflight[i].t).collect();
                    warn!(?steps, "stopping: abandoning gathering rounds whose islands are all gone");
                    for &i in orphaned.iter().rev() {
                        let round = inflight.remove(i);
                        busy_fragments.remove(&round.p);
                    }
                }
            }
            if inflight.is_empty() && computing.is_empty() && ready.is_empty() && publishing.is_none() {
                stopped = true;
                break 'outer;
            }
        }
        let expired = expire_member_leases(&registry, &mut inflight, &mut step_rates, &mut released_slots).await;
        if let Some(lease) = absence_lease {
            for (id, steps) in release_absent_islands(&registry, &mut inflight, &mut absent_since, lease, Instant::now()) {
                note_released_slots(&mut released_slots, &inflight, id, &steps);
                append_slots_released(cfg.event_tape.as_deref(), cfg.syncer_epoch, id, "lease", &steps);
            }
        }
        for member in &expired {
            lease_expired.insert(*member);
            append_pool_record(
                cfg.event_tape.as_deref(),
                "pool_leave",
                cfg.syncer_epoch,
                &format!(
                    "\"island_id\":{},\"generation\":{},\"reason\":\"lease_expired\"",
                    member.learner_id, member.generation
                ),
            );
        }
        if !recovery.is_empty() {
            let now = Instant::now();
            let candidates = recovery_candidates(&registry, &inflight);
            let mut out = Vec::new();
            for member in expired {
                out.extend(recovery.on_gone(member, &candidates, now));
            }
            out.extend(recovery.on_tick(&candidates, now));
            send_recovery(&registry, out).await;
        }
        // Commit only the contiguous prefix.  A faster cuda:N worker can put
        // t+1 in `ready` first, but it cannot update Nesterov/version/tape or
        // broadcast until t has committed.
        while ready.contains_key(&next_commit_t) {
            if !budget_cutoff.try_linearize_work() {
                cutoff_established = true;
                break 'outer;
            }
            let completed = take_next_commit(&mut ready, next_commit_t)
                .context("ready commit disappeared after linearization")?;
            let p = completed.round.p;
            if cfg.async_checkpoint {
                // At most one checkpoint write is outstanding: the snapshot
                // of t must be durable before t+1 is snapshotted, which also
                // bounds host memory to one extra copy of the state.
                if let Some(pending) = publishing.take() {
                    settle_pending_publish(
                        &cfg,
                        &st,
                        &registry,
                        &mut resends,
                        &mut last_sync_secs,
                        pending,
                        &budget_cutoff,
                        &mut busy_fragments,
                    )
                    .await?;
                }
                let committed = apply_round_commit(&cfg, &mut st, completed)?;
                if persist_before_broadcast(&cfg, committed.t) {
                    publishing = Some(start_async_checkpoint(&cfg, &st, committed)?);
                } else {
                    publish_round(
                        &cfg,
                        &st,
                        &registry,
                        &mut resends,
                        &mut last_sync_secs,
                        committed,
                        None,
                        &budget_cutoff,
                    )
                    .await?;
                    if !busy_fragments.remove(&p) {
                        bail!("fragment {p} lost its busy ownership at commit");
                    }
                }
            } else {
                commit_round(
                    &cfg,
                    &mut st,
                    &registry,
                    &mut resends,
                    &mut last_sync_secs,
                    completed,
                    &budget_cutoff,
                )
                .await?;
                if !busy_fragments.remove(&p) {
                    bail!("fragment {p} lost its busy ownership at commit");
                }
            }
            // The cut at the step just committed; later rounds keep merging
            // while an evaluation copy of it is written.
            eval_checkpoints.after_commit(&st).await?;
            next_commit_t = schedule.step_after(next_commit_t);
            if dynamic {
                write_pool_status(&cfg, &registry, st.global_step, "running");
            }
        }

        // Keep the pipeline full (throttled by min_round_interval_ms).
        while inflight.len() + computing.len() + ready.len() < depth
            && next_t <= last_step
            && stop_deadline.is_none()
            && Instant::now() >= next_launch
        {
            if !budget_cutoff.try_linearize_work() {
                cutoff_established = true;
                break 'outer;
            }
            let p = schedule.fragment_for_step(next_t);
            if busy_fragments.contains(&p) {
                break;
            }
            let groups = ready_groups(current_groups(&registry), |group| group.member, |member| {
                catch_ups.holds(member) || resends.holds(member)
            });
            if groups.is_empty() || (fixed_roster && groups.len() < cfg.quorum as usize) {
                next_launch = Instant::now() + Duration::from_millis(100);
                break;
            }
            let t = next_t;
            next_t = schedule.step_after(t);
            let pull = encode_pull(p, t, 1);
            let mut expected_members: Vec<Member> =
                groups.iter().map(|group| group.member).collect();
            expected_members.sort_unstable();
            next_launch = Instant::now()
                + launch_interval(
                    manual_floor,
                    cfg.sync_interval_steps,
                    num_fragments as usize,
                    step_rates.max_step_secs_for(&expected_members),
                );
            let launch_quorum = cfg.quorum as usize;
            if !send_pull_until_cutoff(&groups, &pull, &budget_cutoff).await {
                cutoff_established = true;
                break 'outer;
            }
            if !busy_fragments.insert(p) {
                bail!("fragment {p} acquired twice");
            }
            append_round_open(&cfg, t, p, 1, st.versions[p], &expected_members, launch_quorum);
            let fold = round_fold(&cfg, &st, p, &expected_members, launch_quorum);
            let excused = silent.excused(&expected_members);
            inflight.push(Round {
                t,
                p,
                base_version: st.versions[p],
                attempt: 1,
                pull,
                started: Instant::now(),
                expected_members,
                quorum_deadline: Instant::now() + Duration::from_secs(cfg.quorum_timeout_s),
                grace_deadline: None,
                quorum_size: launch_quorum,
                capacity_quorum: cfg.membership.round_quorum(),
                soft_deadline: cfg.membership.soft_deadline.map(|soft| Instant::now() + soft),
                soft_min: cfg.membership.soft_min_arrivals(),
                quorum_ms: None,
                grace_ms: None,
                fold,
                pushes: HashMap::new(),
                carried: Vec::new(),
                carry_answers: cfg.carry_answers_round,
                refused_ahead: Vec::new(),
                carry_refused: Vec::new(),
                refused_other: Vec::new(),
                carry_heirs: Vec::new(),
                carry_window: false,
                deadline_merge: dynamic && !fixed_roster,
                excused,
            });
            if let Some(carry) = late_carry.as_mut() {
                let round = inflight.last_mut().expect("round just launched");
                for (member, missed, outcome) in carry.attach_queued(round) {
                    log_carry(&cfg, dynamic, member, missed, t, outcome);
                }
            }
        }

        // Arm the grace window of any round that just reached quorum.
        for r in inflight.iter_mut() {
            if r.grace_to_arm() {
                let step_secs = step_rates.max_step_secs_for(&r.expected_members);
                let quorum_secs = r.started.elapsed().as_secs_f64();
                let terminal = is_terminal_round(&schedule, r.t, cfg.total_steps);
                let (mut grace, floor) =
                    round_grace(&cfg, terminal, step_secs, quorum_secs, last_sync_secs, &arrival_gaps);
                r.carry_window = r.carry_only_quorum();
                if r.carry_window {
                    grace = carry_only_window(&cfg, grace, step_secs, &arrival_gaps);
                    info!(
                        step = r.t,
                        fragment = r.p,
                        window_ms = grace.as_millis() as u64,
                        "quorum reached only by a refused island's carried delta; waiting for the others"
                    );
                }
                if r.pushes.len() < r.expected_members.len() {
                    info!(
                        step = r.t,
                        fragment = r.p,
                        step_secs = ?step_secs,
                        quorum_secs,
                        sync_secs = last_sync_secs,
                        grace_ms = grace.as_millis() as u64,
                        grace_floor_ms = floor.as_millis() as u64,
                        terminal,
                        "grace window armed"
                    );
                }
                // The soft deadline is an upper bound on the grace window too.
                let now = Instant::now();
                let grace = r
                    .soft_deadline
                    .map_or(grace, |soft| grace.min(soft.saturating_duration_since(now)));
                r.grace_deadline = Some(now + grace);
                r.quorum_ms = Some(r.started.elapsed().as_millis() as u64);
                r.grace_ms = Some(grace.as_millis() as u64);
            }
        }

        // A ready gather is reduced deterministically and its complete ISO
        // matrices are submitted to the bounded worker pool.  The scheduler
        // immediately continues serving learner traffic while they run.
        retry_defers.retain_inflight(&inflight);
        let now = Instant::now();
        if dynamic && !fixed_roster {
            for (step, attempt) in relaunch_deserted_rounds(&mut inflight, &mut deserted_noted, now) {
                info!(step, attempt, "every island of the round left; relaunching it now");
            }
        }
        let mut submitted_any = false;
        let mut i = 0;
        while i < inflight.len() {
            match round_action(&inflight[i], now) {
                RoundAction::Complete => {
                    let mut round = inflight.remove(i);
                    if round.merges_at_deadline(now) {
                        let absent = round.unanswered();
                        warn!(
                            step = round.t,
                            fragment = round.p,
                            attempt = round.attempt,
                            arrived = round.pushes.len(),
                            absent = ?absent.iter().map(|member| member.learner_id).collect::<Vec<_>>(),
                            "quorum deadline: merging the islands that delivered; the silent ones are \
                             absent and later rounds do not wait for them until they deliver again"
                        );
                        // The merged round keeps its own record (timed_out, absent).
                        silent.mark(&mut inflight, &absent);
                    }
                    let prepared = prepare_round_compute(&cfg, &st, &mut round)?;
                    if !budget_cutoff.try_linearize_work() {
                        cutoff_established = true;
                        break 'outer;
                    }
                    computing.spawn(async move {
                        let compute_start = Instant::now();
                        let merge = prepared.compute().await?;
                        Ok(ComputedRound {
                            round,
                            merge,
                            compute_secs: compute_start.elapsed().as_secs_f64(),
                        })
                    });
                    submitted_any = true;
                    continue;
                }
                RoundAction::Restart => {
                    if !budget_cutoff.try_linearize_work() {
                        cutoff_established = true;
                        break 'outer;
                    }
                    if stop_deadline.is_some() {
                        // Stopping: no new attempt; the round is launched again after --resume.
                        let reason = if deserted_noted.contains(&(inflight[i].t, inflight[i].attempt)) {
                            "members_left"
                        } else {
                            "quorum_timeout"
                        };
                        append_round_timeout(&cfg, &inflight[i], reason, "abandoned");
                        let round = inflight.remove(i);
                        busy_fragments.remove(&round.p);
                        warn!(step = round.t, "stop: quorum timeout, round abandoned");
                        continue;
                    }
                    let r = &mut inflight[i];
                    let groups = current_groups(&registry);
                    if fixed_roster {
                        if groups.len() < cfg.quorum as usize {
                            r.quorum_deadline =
                                Instant::now() + Duration::from_secs(cfg.quorum_timeout_s);
                            i += 1;
                            continue;
                        }
                        warn!(
                            step = r.t,
                            responses = r.pushes.len(),
                            roster = cfg.learners,
                            "fixed roster incomplete; waiting for missing logical learners"
                        );
                        append_round_timeout(&cfg, r, "quorum_timeout", "repull");
                        for g in groups {
                            if !r
                                .pushes
                                .keys()
                                .any(|member| member.learner_id == g.member.learner_id)
                            {
                                let _ = g.send_small(MSG_PULL_REQ, r.pull.clone()).await;
                            }
                        }
                        r.quorum_deadline =
                            Instant::now() + Duration::from_secs(cfg.quorum_timeout_s);
                        i += 1;
                        continue;
                    }
                    // Like a launch, a new attempt never pulls a learner whose
                    // catch-up is still in flight: it would answer from the
                    // anchor it held before the catch-up (a stale, future or
                    // fenced base) and then not push for this attempt again.
                    // Its catch-up tail joins it to the attempt instead.
                    let groups = ready_groups(groups, |group| group.member, |member| {
                        catch_ups.holds(member) || resends.holds(member)
                    });
                    let required = cfg.membership.min_launch_members(cfg.quorum);
                    let reason = if Instant::now() < r.quorum_deadline {
                        "refused_ahead"
                    } else if deserted_noted.contains(&(r.t, r.attempt)) {
                        "members_left"
                    } else {
                        "quorum_timeout"
                    };
                    if groups.len() < required {
                        // Retried every second: one record per timed-out attempt.
                        if timeouts_noted.insert((r.t, r.attempt)) {
                            append_round_timeout(&cfg, r, reason, "deferred");
                        }
                        // Retried every second while the islands catch up,
                        // which can last minutes: warn once, then at most
                        // every RETRY_DEFER_WARN_EVERY with a running count.
                        if let Some(deferrals) = retry_defers.defer(r.t, r.p, Instant::now()) {
                            warn!(
                                step = r.t,
                                attempt = r.attempt,
                                connected = groups.len(),
                                required,
                                deferrals,
                                "fixed quorum unavailable; deferring retry"
                            );
                        }
                        r.quorum_deadline = Instant::now() + Duration::from_secs(1);
                        i += 1;
                        continue;
                    }
                    let deferrals = retry_defers.launched(r.t, r.p);
                    if Instant::now() < r.quorum_deadline {
                        warn!(
                            step = r.t,
                            attempt = r.attempt,
                            deferrals,
                            refused = r.refused_ahead.len(),
                            "every expected island pushed from a base ahead of the resumed state; \
                             launching a new frozen-membership attempt"
                        );
                    } else if reason == "members_left" {
                        info!(
                            step = r.t,
                            attempt = r.attempt,
                            deferrals,
                            members = groups.len(),
                            "launching a new attempt with the islands connected now"
                        );
                    } else {
                        warn!(
                            step = r.t,
                            attempt = r.attempt,
                            deferrals,
                            responses = r.pushes.len(),
                            quorum = r.quorum_size,
                            "quorum timeout below K; launching a new frozen-membership attempt"
                        );
                    }
                    if timeouts_noted.insert((r.t, r.attempt)) {
                        append_round_timeout(&cfg, r, reason, "new_attempt");
                    }
                    r.recapture(groups.iter().map(|group| group.member).collect(), &silent);
                    r.quorum_size = cfg.quorum as usize;
                    r.base_version = st.versions[r.p];
                    r.attempt += 1;
                    r.pull = encode_pull(r.p, r.t, r.attempt);
                    if let Some(carry) = late_carry.as_mut() {
                        for (member, push) in &r.pushes {
                            carry.release_anchor(*member, push);
                        }
                    }
                    r.clear_attempt_answers();
                    arrival_gaps.forget(r.t, r.p);
                    r.fold = round_fold(&cfg, &st, r.p, &r.expected_members, r.quorum_size);
                    r.started = Instant::now();
                    r.soft_deadline = cfg.membership.soft_deadline.map(|soft| r.started + soft);
                    r.grace_deadline = None;
                    r.quorum_ms = None;
                    r.grace_ms = None;
                    if !send_pull_until_cutoff(&groups, &r.pull, &budget_cutoff).await {
                        cutoff_established = true;
                        break 'outer;
                    }
                    append_round_open(&cfg, r.t, r.p, r.attempt, r.base_version, &r.expected_members, r.quorum_size);
                    r.quorum_deadline = Instant::now() + Duration::from_secs(cfg.quorum_timeout_s);
                }
                RoundAction::Wait => {}
            }
            i += 1;
        }
        // Advance one rejoin catch-up by one fragment (or run its tail).
        // The round deadlines above were served first, so a long catch-up
        // never holds a grace window open.
        for member in catch_ups.drop_superseded(|member| is_current_member(&registry, member)) {
            warn!(
                learner_id = member.learner_id,
                generation = member.generation,
                "superseded learner catch-up dropped"
            );
        }
        match catch_ups.next_step() {
            None => {}
            Some(CatchUpStep::Send(member, group, p)) => {
                // Catch-up must never expose a round whose checkpoint is not
                // yet durable.
                if let Some(pending) = publishing.take() {
                    settle_pending_publish(
                        &cfg,
                        &st,
                        &registry,
                        &mut resends,
                        &mut last_sync_secs,
                        pending,
                        &budget_cutoff,
                        &mut busy_fragments,
                    )
                    .await?;
                }
                let dtype = bulk_dtype(st.wire_dtype);
                match send_fragment_until_cutoff(&st, &group, p, MSG_BCAST_FRAGMENT, dtype, &budget_cutoff)
                    .await
                {
                    Ok(true) => {}
                    Ok(false) => {
                        cutoff_established = true;
                        break 'outer;
                    }
                    Err(error) => {
                        warn!(
                            learner_id = member.learner_id,
                            generation = member.generation,
                            fragment = p,
                            %error,
                            "recovery fragment encode failed"
                        );
                        catch_ups.abandon(member);
                    }
                }
            }
            Some(CatchUpStep::Done(done)) => {
                if !finish_catch_up(&cfg, &st, &registry, &done.group, done.tail, &st.versions, dynamic, &mut inflight, fixed_roster, &budget_cutoff)
                    .await
                {
                    cutoff_established = true;
                    break 'outer;
                }
            }
        }
        // Background resends (catch-ups and recovery replays sent by
        // a forwarder task per learner). The scheduler only checks which ones
        // have handed over the versions they owed and runs their
        // tails here.
        for member in resends.drop_superseded(&registry) {
            warn!(
                learner_id = member.learner_id,
                generation = member.generation,
                "superseded learner resend dropped"
            );
        }
        for due in resends.take_due(&registry, &st) {
            let finished = match due {
                DueTail::CatchUp { group, tail, floor } => {
                    finish_catch_up(&cfg, &st, &registry, &group, tail, &floor, dynamic, &mut inflight, fixed_roster, &budget_cutoff)
                        .await
                }
                DueTail::Recovery { group, replayed } => {
                    finish_recovery_replay(
                        &cfg, &st, &registry, &mut recovery, &group, replayed, dynamic, &mut inflight, fixed_roster, &budget_cutoff,
                    )
                    .await
                }
            };
            if !finished {
                cutoff_established = true;
                break 'outer;
            }
        }
        if submitted_any {
            continue; // refill the pipeline before waiting again
        }
        // The commit above may have drained the last round. Re-check the loop
        // condition now: waiting here would sleep until the next lease expiry,
        // and the leases of idle learners then lapse before the final cut.
        if next_t > last_step
            && inflight.is_empty()
            && computing.is_empty()
            && ready.is_empty()
            && publishing.is_none()
        {
            continue;
        }
        // Wait for the next event, the earliest in-flight deadline, or the
        // launch throttle opening (whichever comes first). Without the
        // throttle term an empty pipeline would spin; without in-flight
        // deadlines a throttled launch would oversleep.
        let deadline_now = Instant::now();
        let mut earliest = inflight
            .iter()
            .filter_map(|r| {
                (round_action(r, deadline_now) != RoundAction::Complete).then_some(
                    r.soft_deadline.map_or(r.grace_deadline.unwrap_or(r.quorum_deadline), |soft| {
                        soft.min(r.grace_deadline.unwrap_or(r.quorum_deadline))
                    }),
                )
            })
            .chain(registry.lock().unwrap().membership.next_expiry())
            .chain(absence_lease.and_then(|lease| absent_since.values().min().map(|since| *since + lease)))
            .chain(recovery.next_deadline())
            .min();
        let next_fragment_available = inflight.len() + computing.len() + ready.len() < depth
            && next_t <= last_step
            && stop_deadline.is_none()
            && !busy_fragments.contains(&schedule.fragment_for_step(next_t));
        if next_fragment_available {
            earliest = Some(earliest.map_or(next_launch, |d| d.min(next_launch)));
        }
        if !catch_ups.is_empty() {
            // Poll events without sleeping, then send the next fragment.
            earliest = Some(deadline_now);
        }
        if !resends.is_empty() {
            // Check the background resends for drained ones a few times a second.
            let check = deadline_now + RESEND_CHECK_INTERVAL;
            earliest = Some(earliest.map_or(check, |d| d.min(check)));
        }
        if cfg.shutdown.is_some() {
            // Notice a stop signal (and its timeout) within a fraction of a second.
            let check = deadline_now + SHUTDOWN_CHECK_INTERVAL;
            earliest = Some(earliest.map_or(check, |d| d.min(check)));
        }
        let wake = if let Some(pending) = publishing.as_mut() {
            // Same event-first bias; a durable checkpoint outranks compute
            // so the oldest committed round is exposed first.
            let sleep_until = earliest.map(tokio::time::Instant::from_std);
            tokio::select! {
                biased;
                event = events.recv() => SchedulerWake::Event(event),
                written = &mut pending.write => SchedulerWake::Durable(written),
                result = computing.join_next(), if !computing.is_empty() => SchedulerWake::Computed(result),
                _ = sleep_until_opt(sleep_until) => SchedulerWake::Deadline,
            }
        } else {
            match earliest {
            Some(deadline) if !computing.is_empty() => tokio::select! {
                biased;
                wake = prefer_event_over_compute(events.recv(), computing.join_next()) => wake,
                _ = tokio::time::sleep_until(tokio::time::Instant::from_std(deadline)) => SchedulerWake::Deadline,
            },
            Some(deadline) => tokio::select! {
                biased;
                event = events.recv() => SchedulerWake::Event(event),
                _ = tokio::time::sleep_until(tokio::time::Instant::from_std(deadline)) => SchedulerWake::Deadline,
            },
            None if !computing.is_empty() => {
                prefer_event_over_compute(events.recv(), computing.join_next()).await
            }
            None => continue,
            }
        };
        match wake {
            SchedulerWake::Deadline => continue,
            SchedulerWake::Durable(written) => {
                let pending = publishing
                    .take()
                    .context("durable checkpoint without a pending publish")?;
                finish_pending_publish(
                    &cfg,
                    &st,
                    &registry,
                    &mut resends,
                    &mut last_sync_secs,
                    pending.committed,
                    pending.write_started,
                    written,
                    &budget_cutoff,
                    &mut busy_fragments,
                )
                .await?;
            }
            SchedulerWake::Computed(Some(result)) => {
                let completed = result.context("iso compute task panicked")??;
                let t = completed.round.t;
                if completed.merge.fid() != completed.round.p
                    || completed.merge.base_version() != completed.round.base_version
                {
                    bail!("computed merge metadata does not match round t={t}");
                }
                if st.versions.get(completed.round.p).copied() != Some(completed.round.base_version)
                {
                    bail!(
                        "computed result t={t} fragment {} base version {} no longer matches state",
                        completed.round.p,
                        completed.round.base_version
                    );
                }
                if ready.insert(t, completed).is_some() {
                    bail!("duplicate computed round t={t}");
                }
            }
            SchedulerWake::Computed(None) => bail!("iso compute task set ended unexpectedly"),
            SchedulerWake::Event(None) => bail!("event channel closed"),
            SchedulerWake::Event(Some(ev)) => match ev {
                Event::Fatal { metric, message } => {
                    append_strict_failure(cfg.event_tape.as_deref(), metric, &message);
                    bail!("RL strict failure {metric}: {message}");
                }
                Event::Push { member, push } => {
                    if let Some(fragments) = cfg.policy_sweep_fragments {
                        if let Err(error) = validate_policy_sweep_push(&push, fragments) {
                            let message = format!(
                                "learner {} generation {}: {error:#}",
                                member.learner_id, member.generation
                            );
                            append_strict_failure(
                                cfg.event_tape.as_deref(),
                                "policy_sweep_push_mismatch",
                                &message,
                            );
                            bail!("RL strict failure policy_sweep_push_mismatch: {message}");
                        }
                    }
                    let learner_id = member.learner_id;
                    let generation = member.generation;
                    let local_step = push.local_step;
                    let global_step = push.global_step;
                    let fragment_id = push.fragment_id;
                    let fenced = {
                        let mut registry = registry.lock().unwrap();
                        registry.membership.renew(member, Instant::now());
                        registry.membership.check_push_base(
                            member,
                            fragment_id as usize,
                            push.base_version,
                        )
                    };
                    let pool = |kind: &str, fields: String| {
                        if dynamic {
                            append_pool_record(cfg.event_tape.as_deref(), kind, cfg.syncer_epoch, &fields);
                        }
                    };
                    let rejected = |reason: &str| {
                        pool("delta_rejected", format!("\"island_id\":{learner_id},\"reason\":\"{reason}\""));
                        if dynamic {
                            note_contribution_rejected(&cfg, learner_id, reason);
                        }
                    };
                    if let Err(reason) = fenced {
                        warn!(
                            learner_id,
                            generation,
                            step = global_step,
                            fragment = fragment_id,
                            "push fenced: {reason:#}"
                        );
                        rejected("fenced");
                        release_fenced_slot(&mut inflight, member, &push, fixed_roster);
                        continue;
                    }
                    // Pace from every unfenced push, refused ones included: a
                    // peer whose pushes keep missing their round is exactly
                    // the one the grace window must be sized for.
                    step_rates.note(member, local_step, Instant::now());
                    if !inflight
                        .iter()
                        .any(|round| round.t == global_step && round.p == fragment_id as usize)
                    {
                        arrival_gaps.note_late(global_step, fragment_id as usize, Instant::now());
                    }
                    let base_version = push.base_version;
                    if let Some(carry) = late_carry.as_mut() {
                        if carry.reuses_anchor(member, &push) {
                            warn!(
                                learner_id,
                                generation,
                                step = global_step,
                                fragment = fragment_id,
                                base = base_version,
                                "push reuses an anchor whose delta was already taken"
                            );
                            rejected("anchor_reused");
                            // Its delta carried into this very round attempt is its answer to it.
                            if note_carry_refused(&mut inflight, member, &push) {
                                info!(
                                    learner_id,
                                    generation,
                                    step = global_step,
                                    fragment = fragment_id,
                                    "the delta carried into this round answers it for the refused island"
                                );
                            }
                            continue;
                        }
                        let open = inflight.iter().any(|round| {
                            round.t == global_step
                                && round.p == fragment_id as usize
                                && round.attempt == push.round_attempt
                        });
                        if !open {
                            let current = st.versions[fragment_id as usize];
                            let outcome = carry.carry(&mut inflight, member, push, next_t, current);
                            if matches!(outcome, CarryOutcome::Rejected(_)) {
                                silent.pushed_late(member);
                            } else {
                                carry.spend_anchor(member, fragment_id as usize, base_version);
                                silent.delivered(member);
                            }
                            match outcome {
                                CarryOutcome::Attached { step, lag } => {
                                    log_carry(&cfg, dynamic, member, global_step, step, Ok(lag))
                                }
                                CarryOutcome::Queued => info!(
                                    learner_id,
                                    generation,
                                    step = global_step,
                                    fragment = fragment_id,
                                    base = base_version,
                                    "late push queued for the fragment's next round"
                                ),
                                CarryOutcome::Rejected(disposition) => log_carry(
                                    &cfg,
                                    dynamic,
                                    member,
                                    global_step,
                                    global_step,
                                    Err(disposition),
                                ),
                            }
                            continue;
                        }
                    }
                    let round_base = inflight
                        .iter()
                        .find(|round| round.t == global_step && round.p == fragment_id as usize)
                        .map(|round| round.base_version);
                    let disposition =
                        route_push(
                            &mut inflight,
                            member,
                            push,
                            cfg.membership.admit_lag(cfg.max_base_lag),
                            fixed_roster,
                        );
                    match disposition {
                        PushDisposition::Accepted => {
                            silent.delivered(member);
                            arrival_gaps.note_accepted(global_step, fragment_id as usize, Instant::now());
                            if let Some(carry) = late_carry.as_mut() {
                                carry.note_gathered(member, fragment_id as usize, base_version);
                            }
                            let lag = round_base.map_or(0, |base| base.saturating_sub(base_version));
                            if lag == 0 {
                                pool("delta_accepted", format!("\"island_id\":{learner_id}"));
                            } else {
                                pool(
                                    "delta_carried_over",
                                    format!(
                                        "\"island_id\":{learner_id},\"base\":{base_version},\"lag\":{lag},\"discount\":{:?}",
                                        cfg.membership.carry_discount(lag)
                                    ),
                                );
                            }
                        }
                        PushDisposition::Duplicate => warn!(
                            learner_id,
                            generation,
                            step = global_step,
                            fragment = fragment_id,
                            "duplicate push rejected"
                        ),
                        // Fixed roster: a stale base is a strict failure. In an island
                        // pool a late island is only refused (delta_rejected record).
                        PushDisposition::StaleBase if strict_exact && !dynamic => {
                            let metric = "rejected_stale_updates";
                            let message = format!(
                                "learner {learner_id} generation {generation} step {global_step} fragment {fragment_id}: {disposition:?}"
                            );
                            append_strict_failure(cfg.event_tape.as_deref(), metric, &message);
                            bail!("RL strict failure {metric}: {message}");
                        }
                        disposition => {
                            silent.pushed_late(member);
                            warn!(
                                learner_id,
                                generation,
                                step = global_step,
                                fragment = fragment_id,
                                reason = ?disposition,
                                "push rejected"
                            );
                            rejected(match disposition {
                                PushDisposition::StaleBase => "carry_lag_exceeded",
                                PushDisposition::OutOfRound => "out_of_round",
                                PushDisposition::FutureBase => "future_base",
                                _ => "unexpected_member",
                            });
                        }
                    }
                }
                Event::Leave { member, reason } => {
                    info!(
                        learner_id = member.learner_id,
                        generation = member.generation,
                        reason = %leave_reason_name(reason),
                        "island leaves the pool"
                    );
                    leave_reasons.insert(member, reason);
                }
                Event::Heartbeat { member, local_step } => {
                    registry.lock().unwrap().membership.renew(member, Instant::now());
                    if is_current_member(&registry, member) {
                        step_rates.note(member, local_step, Instant::now());
                    }
                }
                Event::Hello { group } => {
                    append_member_record(cfg.event_tape.as_deref(), "member_connected", group.member, "training");
                    if registry.lock().unwrap().is_recovering(group.member) {
                        // A restarted island holds no open round to release.
                        released_slots.remove(&group.member.learner_id);
                        // Peer recovery reads the clock only from durable rounds.
                        if let Some(pending) = publishing.take() {
                            settle_pending_publish(
                                &cfg,
                                &st,
                                &registry,
                                &mut resends,
                                &mut last_sync_secs,
                                pending,
                                &budget_cutoff,
                                &mut busy_fragments,
                            )
                            .await?;
                        }
                        let candidates = recovery_candidates(&registry, &inflight);
                        let out = recovery.begin(group.member, st.global_step, &st.versions, &candidates, Instant::now());
                        info!(
                            learner_id = group.member.learner_id,
                            generation = group.member.generation,
                            t_s = st.global_step,
                            "peer recovery started"
                        );
                        send_recovery(&registry, out).await;
                        continue;
                    }
                    // A queued HELLO may already have been superseded by a
                    // newer connection generation. Never catch up or rebind
                    // rounds to anything except the registry's current
                    // generation for this logical learner.
                    if !is_current_member(&registry, group.member) {
                        warn!(
                            learner_id = group.member.learner_id,
                            generation = group.member.generation,
                            "superseded learner reconnect ignored"
                        );
                        continue;
                    }

                    // A reconnected island stops waiting for the rounds that
                    // closed (or will close) without it, instead of timing out.
                    if let Some(slots) = released_slots.remove(&group.member.learner_id) {
                        info!(
                            learner_id = group.member.learner_id,
                            generation = group.member.generation,
                            slots = ?slots,
                            "rejoined island told the rounds it was released from"
                        );
                        let payload = bytes::Bytes::from(crate::protocol::encode_slots_released(&slots));
                        let _ = group.send_small(MSG_SLOTS_RELEASED, payload).await;
                    }

                    // Rejoining learner: catch it up to the current
                    // parameters, then atomically rebind only its unanswered
                    // slots in existing rounds. The scheduler sends the
                    // catch-up one fragment per pass (see `CatchUps`) and
                    // revalidates the generation before each send, because a
                    // newer HELLO may supersede this one meanwhile.
                    let fragments = if st.global_step < last_step { st.owned_fragments() } else { 0..0 };
                    if background_resend {
                        // Offer the current values only once the
                        // pending round is durable (as the inline catch-up
                        // checks before each send); later versions come with
                        // their publication.
                        if let Some(pending) = publishing.take() {
                            settle_pending_publish(
                                &cfg,
                                &st,
                                &registry,
                                &mut resends,
                                &mut last_sync_secs,
                                pending,
                                &budget_cutoff,
                                &mut busy_fragments,
                            )
                            .await?;
                        }
                        resends.start(&registry, &st, group.member, group, fragments, ResendTail::CatchUp(CatchUpTail::REJOIN));
                    } else {
                        catch_ups.enqueue(group.member, group, fragments, CatchUpTail::REJOIN);
                    }
                }
                Event::Recovery { member, msg } => {
                    let restored = match msg {
                        RecoveryMsg::SnapshotReady(ready) => {
                            let candidates = recovery_candidates(&registry, &inflight);
                            let out = recovery.on_snapshot_ready(member, ready, &candidates, Instant::now());
                            send_recovery(&registry, out).await;
                            continue;
                        }
                        RecoveryMsg::Failed(reason) => {
                            warn!(learner_id = member.learner_id, generation = member.generation, %reason, "recovery source refused by island");
                            let candidates = recovery_candidates(&registry, &inflight);
                            let out = recovery.on_failed(member, reason, &candidates, Instant::now());
                            send_recovery(&registry, out).await;
                            continue;
                        }
                        RecoveryMsg::Restored(held) => held,
                    };
                    if !recovery.is_pending(member) {
                        // E.g. an island recovered on the degraded path during
                        // initialization reports its restore late.
                        ignore_recovery_message(member, "training");
                        continue;
                    }
                    // Replay against durable versions only.
                    if let Some(pending) = publishing.take() {
                        settle_pending_publish(
                            &cfg,
                            &st,
                            &registry,
                            &mut resends,
                            &mut last_sync_secs,
                            pending,
                            &budget_cutoff,
                            &mut busy_fragments,
                        )
                        .await?;
                    }
                    let group = registry.lock().unwrap().groups.get(&member).cloned();
                    let Some(group) = group else { continue };
                    let replay = match recovery.on_restored(member, restored.as_deref(), &st.versions) {
                        Ok(replay) => replay,
                        Err(error) => {
                            warn!(learner_id = member.learner_id, generation = member.generation, "recovery refused: {error:#}");
                            let _ = group.send_small(MSG_ERROR, format!("recovery refused: {error:#}").into()).await;
                            continue;
                        }
                    };
                    if background_resend {
                        // A forwarder task sends the replay while merges go
                        // on. Once the replayed versions are handed over, the tail
                        // promotes the island (`take_due`); the versions
                        // published meanwhile follow on the same forwarder.
                        resends.start(&registry, &st, member, group, replay.iter().copied(),
                                      ResendTail::Recovery { replayed: replay.len() });
                        continue;
                    }
                    // Resend the newest value of each newer fragment; no
                    // broadcast can interleave until the island is promoted.
                    for &p in &replay {
                        match send_fragment_until_cutoff(&st, &group, p, MSG_BCAST_FRAGMENT, bulk_dtype(st.wire_dtype), &budget_cutoff).await {
                            Ok(true) => {}
                            Ok(false) => {
                                cutoff_established = true;
                                break 'outer;
                            }
                            Err(error) => warn!(learner_id = member.learner_id, fragment = p, %error, "recovery replay encode failed"),
                        }
                    }
                    if !finish_recovery_replay(
                        &cfg, &st, &registry, &mut recovery, &group, replay.len(), dynamic, &mut inflight, fixed_roster, &budget_cutoff,
                    )
                    .await
                    {
                        cutoff_established = true;
                        break 'outer;
                    }
                }
                // --local-init-fallback: an island whose digests arrive after
                // the initial cut took the late joiner's broadcast; if its
                // digests differ from the applied INIT, record its fallback
                // like the islands that reported in time.
                Event::InitDigest { member, digests } if cfg.local_init_fallback && !resumed => {
                    if let Some(init) = local_init.as_mut() {
                        let learner = member.learner_id;
                        if matches!(init.on_digests(digests), Ok(Some(_))) {
                            note_local_init_fallback(&cfg, init, learner, &mut fallback_noted);
                        }
                    }
                }
                Event::Init { .. } | Event::InitDigest { .. } => {} // already initialized; ignore
                Event::FinalAck { member, .. } => {
                    warn!(
                        learner_id = member.learner_id,
                        generation = member.generation,
                        "premature final acknowledgement dropped"
                    )
                }
                Event::BudgetDone {
                    member,
                    local_steps,
                } => {
                    // Validation is deliberately deferred until after the
                    // bounded quiesce has started.  Even a malformed or
                    // superseded report closes the gate fail-closed and must
                    // not strand already-accepted worker jobs.
                    first_budget_report = Some((member, local_steps));
                    cutoff_established = true;
                    break 'outer;
                }
                Event::Disconnected { member } => {
                    // Every event this connection sent before closing has
                    // been handled now; only from here may its unanswered
                    // slots move to a replacement.
                    registry.lock().unwrap().disconnect_handled(member);
                    append_member_record(cfg.event_tape.as_deref(), "member_disconnected", member, "training");
                    // A disconnect never erases accepted work. An unanswered
                    // slot may move to the already-current replacement only
                    // after the captured generation is gone. This also covers
                    // the ordering where the replacement's HELLO was processed
                    // while the old generation was still alive and therefore
                    // could not alter the frozen round.
                    warn!(
                        learner_id = member.learner_id,
                        generation = member.generation,
                        "learner connection generation disconnected"
                    );
                    if dynamic && !lease_expired.contains(&member) {
                        // Only a departure without a newer generation leaves the
                        // pool; an expired lease already wrote its pool_leave.
                        let replaced = registry.lock().unwrap().current.contains_key(&member.learner_id);
                        if !replaced {
                            if leave_reasons.contains_key(&member) {
                                // It announced its departure (LEAVE): it answers no open
                                // round, so release its unanswered slots now, as a lease
                                // expiry would only later; the rounds close on the others.
                                // An earlier generation that is gone (a bare disconnect
                                // this one had not rebound yet) answers none either.
                                let steps = {
                                    let registry = registry.lock().unwrap();
                                    release_island_slots(&registry, &mut inflight, member.learner_id, Some(member))
                                };
                                note_released_slots(&mut released_slots, &inflight, member.learner_id, &steps);
                                append_slots_released(cfg.event_tape.as_deref(), cfg.syncer_epoch, member.learner_id, "left", &steps);
                            } else if absence_lease.is_some() {
                                // A bare disconnect may be a short outage: its slots go
                                // only after one lease without a new generation.
                                absent_since.insert(member.learner_id, Instant::now());
                            }
                            append_pool_record(
                                cfg.event_tape.as_deref(),
                                "pool_leave",
                                cfg.syncer_epoch,
                                &format!(
                                    "\"island_id\":{},\"generation\":{},\"reason\":\"{}\"",
                                    member.learner_id,
                                    member.generation,
                                    leave_reasons
                                        .get(&member)
                                        .map_or_else(|| "disconnected".to_string(), |r| leave_reason_name(*r))
                                ),
                            );
                        }
                    }
                    leave_reasons.remove(&member);
                    step_rates.remove(member);
                    let candidates = recovery_candidates(&registry, &inflight);
                    let out = recovery.on_gone(member, &candidates, Instant::now());
                    send_recovery(&registry, out).await;

                    let replacement = {
                        let registry = registry.lock().unwrap();
                        registry
                            .current
                            .get(&member.learner_id)
                            .copied()
                            .filter(|replacement| *replacement != member)
                    };
                    if !fixed_roster {
                        if let Some(replacement) = replacement {
                            let group = {
                                let registry = registry.lock().unwrap();
                                registry.groups.get(&replacement).cloned()
                            };
                            if let Some(group) = group {
                                // Catch-up must precede a replay even when the
                                // disconnect event wins the race with the queued
                                // replacement HELLO: the rebind runs only once
                                // the catch-up has finished.
                                let fragments =
                                    if st.global_step < last_step { st.owned_fragments() } else { 0..0 };
                                if background_resend {
                                    if let Some(pending) = publishing.take() {
                                        settle_pending_publish(
                                            &cfg,
                                            &st,
                                            &registry,
                                            &mut resends,
                                            &mut last_sync_secs,
                                            pending,
                                            &budget_cutoff,
                                            &mut busy_fragments,
                                        )
                                        .await?;
                                    }
                                    resends.start(&registry, &st, replacement, group, fragments,
                                                  ResendTail::CatchUp(CatchUpTail::REBIND));
                                } else {
                                    catch_ups.enqueue(replacement, group, fragments, CatchUpTail::REBIND);
                                }
                            }
                        }
                    }
                }
            },
        }
    }
    // The forwarders stop after the fragment each is sending; the
    // final cut of each learner waits for its forwarder on its own task, so
    // the scheduler does not wait here on a slow link.
    // `--inline-broadcast`: the old bounded wait (then abort).
    let mut forwarders = if cfg.inline_broadcast {
        resends.stop_all(&registry).await;
        HashMap::new()
    } else {
        resends.stop(&registry)
    };

    if stopped {
        drop(forwarders); // a catch-up in progress is resent after the restart
        st.drain_iso_backend().await?;
        eval_checkpoints.finish().await?;
        if let Some(path) = &cfg.checkpoint_path {
            // Waits for a background checkpoint first, then writes this cut.
            st.save_checkpoint(path)?;
            info!(step = st.global_step, path = %path.display(), "stop: checkpoint written");
        } else {
            warn!(step = st.global_step, "stop without --checkpoint-path: the merged state is not saved");
        }
        if dynamic {
            write_pool_status(&cfg, &registry, st.global_step, "stopped");
        }
        info!(step = st.global_step, "stopped; restart with --resume to continue");
        return Ok(());
    }

    if cfg.learner_budget_steps.is_some() {
        wait_forwarders(std::mem::take(&mut forwarders)).await;
        cutoff_established |= budget_cutoff.deadline().is_some();
        if !cutoff_established {
            bail!("learner-budget scheduler exited without a cutoff report");
        }
        let deadline = budget_cutoff
            .deadline()
            .context("learner-budget scheduler exited without a cutoff deadline")?;
        let cancelled_inflight = inflight.len();
        let cancelled_ready = ready.len();
        let cancelled_computing = computing.len();
        let target = cfg.learner_budget_steps.unwrap();
        inflight.clear();
        ready.clear();
        busy_fragments.clear();
        let (drain_result, reports_result) = tokio::join!(
            quiesce_accepted_compute(&mut computing, &st, deadline),
            collect_budget_reports(
                target,
                cfg.learners,
                &mut budget_reports,
                &mut events,
                &registry,
                budget_cutoff.timeout(),
                cfg.event_tape.as_deref(),
                first_budget_report,
            )
        );
        // Do not short-circuit either bounded cleanup branch: malformed
        // reports and poisoned workers both fail closed only after the other
        // branch has had its bounded opportunity to quiesce.
        drain_result?;
        reports_result?;
        eval_checkpoints.finish().await?;
        save_budget_checkpoint(&cfg, &st)?;
        info!(
            cancelled_inflight,
            cancelled_computing,
            cancelled_ready,
            target_steps = target,
            step = st.global_step,
            "learner-budget cutoff established"
        );
        return Ok(());
    }

    if next_commit_t != schedule.step_after(last_step)
        || st.global_step != last_step
        || !busy_fragments.is_empty()
        || publishing.is_some()
    {
        bail!(
            "non-quiescent terminal cut: next_commit_t={next_commit_t} global_step={} busy={:?}",
            st.global_step,
            busy_fragments
        );
    }
    // A late push queued for a fragment whose last round already merged has
    // no round left to join (`--terminal-grace-ms` keeps last rounds open).
    if let Some(carry) = late_carry.as_ref() {
        let dropped: usize = carry.queued.values().map(Vec::len).sum();
        if dropped > 0 {
            let mut fragments: Vec<usize> = carry.queued.keys().copied().collect();
            fragments.sort_unstable();
            warn!(dropped, fragments = ?fragments, "late pushes left out of the final cut: no later round");
        }
    }
    // Explicitly drain and health-check every SVD worker before a checkpoint
    // or marker can publish the terminal cut.
    st.drain_iso_backend().await?;
    // The final checkpoint never shares the disk with an evaluation copy.
    eval_checkpoints.finish().await?;

    // The outer loop is now quiescent: every launched round has completed
    // and every computed result has committed in strict t order.
    // Persist this authoritative cut regardless of the periodic checkpoint
    // interval so a non-divisible total_steps can never leave a stale final
    // checkpoint behind.
    if let Some(path) = &cfg.checkpoint_path {
        if !checkpoint_each_round {
            if cfg.mark_final_checkpoint {
                remove_final_marker(path)?;
            }
            st.save_checkpoint(path)?;
            info!(
                step = st.global_step,
                path = %path.display(),
                "final checkpoint written"
            );
        }
    }
    if cfg.policy_sweep_fragments.is_some() {
        if let Some(tape) = cfg.event_tape.as_deref() {
            append_policy_sweep_ledger_snapshot(tape, &st, "complete")?;
        }
    }
    if cfg.mark_final_checkpoint {
        write_final_marker(cfg.checkpoint_path.as_ref().unwrap(), st.global_step)?;
    }
    if let Some(path) = &cfg.final_state {
        dump_state(&st, path)?;
        info!(path = %path.display(), "final global state written");
    }
    // An island still under peer recovery takes the final cut like any
    // member: it is promoted with the degraded source first.
    let recovering: Vec<Arc<Group>> = {
        let registry = registry.lock().unwrap();
        registry.recovering.values().filter_map(|member| registry.groups.get(member).cloned()).collect()
    };
    for group in recovering {
        admit_recovering_outside_training(&registry, &group, "finalization").await;
    }
    // Freeze terminal membership to the live groups at the final cut.
    // Learners already abandoned by fleet recovery are not valid artifact
    // producers and must not prevent surviving learners from finalizing.
    let final_members: HashSet<u32> = if fixed_roster {
        (0..cfg.learners).collect()
    } else {
        current_groups(&registry)
            .into_iter()
            .map(|group| group.member.learner_id)
            .collect()
    };
    if dynamic {
        write_pool_status(&cfg, &registry, st.global_step, "finishing");
    }
    finalize_learners_after(&cfg, &st, &mut events, &registry, &final_members, forwarders).await?;
    if dynamic {
        write_pool_status(&cfg, &registry, st.global_step, "finished");
    }
    info!("training complete after {} outer steps", cfg.total_steps);
    // Give writer tasks a moment to flush the final control frames.
    tokio::time::sleep(Duration::from_secs(2)).await;
    return Ok(());
}

fn record_budget_report(
    reports: &mut HashSet<u32>,
    target_steps: u64,
    member: Member,
    local_steps: u64,
) -> Result<()> {
    if local_steps != target_steps {
        bail!("BUDGET_DONE reported {local_steps} steps, expected {target_steps}");
    }
    // Logical completion is idempotent across retries/reconnections. A
    // repeated report with the same required step cannot change the cut.
    reports.insert(member.learner_id);
    Ok(())
}

fn save_budget_checkpoint(cfg: &Config, st: &GlobalState) -> Result<()> {
    let path = cfg
        .checkpoint_path
        .as_ref()
        .context("learner budget cutoff requires --checkpoint-path")?;
    st.save_checkpoint(path)?;
    info!(
        step = st.global_step,
        path = %path.display(),
        "learner-budget cutoff checkpoint written"
    );
    Ok(())
}

async fn drain_iso_before(st: &GlobalState, deadline: tokio::time::Instant) -> Result<()> {
    tokio::time::timeout_at(deadline, st.drain_iso_backend())
        .await
        .context("timed out draining the ISO backend at learner-budget cutoff")??;
    Ok(())
}

/// Abort scheduler-owned compute futures and fence every job already accepted
/// by the backend.  Failure and timeout are both fail-closed: no cutoff
/// checkpoint is written unless this entire quiesce succeeds.
async fn quiesce_accepted_compute(
    computing: &mut tokio::task::JoinSet<Result<ComputedRound>>,
    st: &GlobalState,
    deadline: tokio::time::Instant,
) -> Result<()> {
    computing.abort_all();
    let mut task_error: Option<anyhow::Error> = None;
    loop {
        let joined = match tokio::time::timeout_at(deadline, computing.join_next()).await {
            Ok(joined) => joined,
            Err(_) => {
                task_error = Some(anyhow::anyhow!(
                    "timed out cancelling scheduler compute tasks at learner-budget cutoff"
                ));
                break;
            }
        };
        match joined {
            None => break,
            Some(Ok(Ok(_completed))) => {
                // The result linearized before cutoff but had not committed;
                // discard it as one whole round.
            }
            Some(Ok(Err(error))) => {
                if task_error.is_none() {
                    task_error =
                        Some(error.context(
                            "accepted compute failed while quiescing learner-budget cutoff",
                        ));
                }
            }
            Some(Err(error)) if error.is_cancelled() => {}
            Some(Err(error)) => {
                if task_error.is_none() {
                    task_error = Some(anyhow::anyhow!(
                        "scheduler compute task failed while quiescing cutoff: {error}"
                    ));
                }
            }
        }
    }

    // Run the backend fence even if a scheduler task failed.  This gives
    // accepted external jobs their bounded drain opportunity before failure.
    let backend_result = drain_iso_before(st, deadline).await;
    if let Some(error) = task_error {
        return match backend_result {
            Ok(()) => Err(error),
            Err(backend_error) => Err(error.context(format!(
                "ISO backend also failed while quiescing cutoff: {backend_error:#}"
            ))),
        };
    }
    backend_result
}

async fn collect_budget_reports(
    target: u64,
    expected_learners: u32,
    reports: &mut HashSet<u32>,
    events: &mut mpsc::Receiver<Event>,
    registry: &Registry,
    progress_timeout: Duration,
    event_tape: Option<&std::path::Path>,
    first_report: Option<(Member, u64)>,
) -> Result<()> {
    let mut first_report = first_report;
    let mut progress_deadlines: HashMap<u32, tokio::time::Instant> = (0..expected_learners)
        .filter(|learner_id| !reports.contains(learner_id))
        .map(|learner_id| (learner_id, tokio::time::Instant::now() + progress_timeout))
        .collect();
    while reports.len() < expected_learners as usize {
        let event = match first_report.take() {
            Some((member, local_steps)) => Event::BudgetDone {
                member,
                local_steps,
            },
            None => {
                let deadline = progress_deadlines
                    .values()
                    .copied()
                    .min()
                    .context("no progress lease for an unfinished learner")?;
                tokio::time::timeout_at(deadline, events.recv())
                    .await
                    .map_err(|_| {
                        let now = tokio::time::Instant::now();
                        let mut stalled: Vec<_> = progress_deadlines
                            .iter()
                            .filter_map(|(learner_id, deadline)| {
                                (*deadline <= now).then_some(*learner_id)
                            })
                            .collect();
                        stalled.sort_unstable();
                        anyhow::anyhow!(
                            "timed out collecting BUDGET_DONE after no progress for {:?}: received {}/{}",
                            stalled,
                            reports.len(),
                            expected_learners
                        )
                    })?
                    .context("event channel closed while collecting BUDGET_DONE reports")?
            }
        };
        match event {
            Event::Fatal { metric, message } => {
                append_strict_failure(event_tape, metric, &message);
                bail!("RL strict failure {metric}: {message}");
            }
            Event::BudgetDone {
                member,
                local_steps,
            } => {
                if !is_current_member(registry, member) {
                    bail!("BUDGET_DONE from a superseded learner");
                }
                record_budget_report(reports, target, member, local_steps)?;
                progress_deadlines.remove(&member.learner_id);
            }
            Event::Heartbeat { member, local_step } => {
                if is_current_member(registry, member)
                    && !reports.contains(&member.learner_id)
                    && local_step <= target
                {
                    progress_deadlines.insert(
                        member.learner_id,
                        tokio::time::Instant::now() + progress_timeout,
                    );
                }
            }
            Event::Push { member, push } => {
                if is_current_member(registry, member)
                    && !reports.contains(&member.learner_id)
                    && push.local_step <= target
                {
                    progress_deadlines.insert(
                        member.learner_id,
                        tokio::time::Instant::now() + progress_timeout,
                    );
                }
            }
            Event::Hello { group } => {
                append_member_record(event_tape, "member_connected", group.member, "budget");
                admit_recovering_outside_training(registry, &group, "the budget cutoff").await;
                let learner_id = group.member.learner_id;
                if is_current_member(registry, group.member) && !reports.contains(&learner_id) {
                    progress_deadlines
                        .insert(learner_id, tokio::time::Instant::now() + progress_timeout);
                }
            }
            Event::Disconnected { member } => {
                registry.lock().unwrap().disconnect_handled(member);
                append_member_record(event_tape, "member_disconnected", member, "budget");
                warn!(
                    learner_id = member.learner_id,
                    generation = member.generation,
                    "disconnected while waiting for learner-budget cutoff"
                );
            }
            Event::Init { .. } | Event::InitDigest { .. } | Event::FinalAck { .. } | Event::Leave { .. } => {}
            Event::Recovery { member, .. } => ignore_recovery_message(member, "the budget cutoff"),
        }
    }
    Ok(())
}

/// One in-flight sync round: the pull for fragment `p` at global step `t`
/// and the pushes gathered so far.
struct Round {
    t: u64,
    p: usize,
    base_version: u64,
    attempt: u32,
    pull: bytes::Bytes,
    started: Instant,
    expected_members: Vec<Member>,
    quorum_deadline: Instant,
    grace_deadline: Option<Instant>,
    quorum_size: usize,
    /// Capacity quorum θ frozen at launch; None = count quorum `quorum_size`.
    capacity_quorum: Option<CapacityQuorum>,
    /// Soft deadline: merge what arrived (at least `soft_min`) even below
    /// quorum once it passes. None = off.
    soft_deadline: Option<Instant>,
    soft_min: usize,
    quorum_ms: Option<u64>,
    grace_ms: Option<u64>,
    /// Streaming reduction of accepted pushes (see `round_fold`); `None`
    /// keeps every push's gradient until the buffered merge.
    fold: Option<RoundFold>,
    pushes: HashMap<Member, Push>,
    /// Late deltas of earlier rounds of this fragment (async rounds, see
    /// `LateCarry`): merged here against their own base, in arrival order.
    /// They never count toward quorum and stay buffered until the merge.
    carried: Vec<(Member, Push)>,
    /// `Config::carry_answers_round`, frozen at launch.
    carry_answers: bool,
    /// Expected islands whose own push for this round was refused because a
    /// delta of theirs carried into this round had spent its anchor
    /// (`anchor_reused`). Until this round commits they have no newer anchor
    /// to answer from, so the carried delta is their answer (with or without
    /// `carry_answers`): otherwise a round only they can answer would wait
    /// for the quorum timeout, and its new attempt would refuse them again.
    carry_refused: Vec<Member>,
    /// Expected islands whose own push for this attempt was refused for any
    /// other reason (a stale base, a spent anchor with no carry in this
    /// round). They answered this attempt's pull and will not push for it
    /// again, so a quorum reached only through `carry_refused` need not wait
    /// for them (see `Round::others_settled`).
    refused_other: Vec<Member>,
    /// Generations replaced in this round: (old generation, the generation
    /// this round expects instead). Set when a reconnect rebinds the round
    /// (`rebind_current_unanswered_rounds`) and when a delta of an older
    /// generation is carried into a round that already expects a newer one
    /// (`attach_carry`). A delta carried for the old generation counts for the
    /// newer one only once the newer one is refused for the spent anchor, with
    /// or without `carry_answers` (which makes a carry answer at once only for
    /// the generation that pushed it: a newer generation may still answer from
    /// a fresh anchor of its own).
    /// It is kept across attempts, like `carried`: the carried deltas stay in
    /// the round, and so does whom they answer for (a new attempt recaptures
    /// current members, which are the newer generations).
    carry_heirs: Vec<(Member, Member)>,
    /// The armed grace window is the carry-only window (see
    /// `carry_only_window`): once the round reaches its quorum with own
    /// pushes, the window is armed again as an ordinary grace window.
    carry_window: bool,
    /// Expected islands whose push for this attempt was refused as
    /// `FutureBase`: its base is ahead of this round's, which happens only
    /// after the syncer resumed from a checkpoint older than the islands'
    /// anchors. Such an island already answered this attempt's pull and will
    /// not push for it again (it rebases onto the catch-up instead), so a
    /// round refused by every expected island is relaunched at once rather
    /// than after `--quorum-timeout-s` (see `round_action`).
    refused_ahead: Vec<Member>,
    /// Island pool: at the quorum deadline the round merges what arrived (at
    /// least `soft_min` pushes) and records the islands still unanswered as
    /// absent, instead of a new attempt that captures the same connected but
    /// silent islands again (see `round_action`, `SilentMembers`).
    deadline_merge: bool,
    /// Expected islands absent from an earlier deadline merge that have not
    /// delivered since: still pulled, and their push counts if it arrives,
    /// but the quorum does not wait for them (see `Round::required_members`).
    excused: Vec<Member>,
}

impl Round {
    /// Islands that answered this round: its own pushes plus, with
    /// `carry_answers`, expected islands whose late delta of an earlier
    /// round was carried into it (see `Config::carry_answers_round`).
    fn responders(&self) -> Vec<&Member> {
        self.responders_with(true)
    }

    /// The island a delta carried for `member` answers for: `member`, or the
    /// generation that replaced it in this round.
    fn carry_heir<'a>(&'a self, member: &'a Member) -> &'a Member {
        self.carry_heirs
            .iter()
            .find(|(old, _new)| old == member)
            .map_or(member, |(_old, new)| new)
    }

    /// `responders()`, with or without the carried deltas that answer only
    /// because their island was refused for the spent anchor.
    fn responders_with(&self, refused_carries: bool) -> Vec<&Member> {
        let mut responders: Vec<&Member> = self.pushes.keys().collect();
        for (carried, _push) in &self.carried {
            let member = self.carry_heir(carried);
            // `carry_answers` lets a carry answer for the generation that pushed
            // it. For a newer generation it answers only once that generation is
            // refused for the spent anchor: the newer generation may still
            // answer from a fresh anchor of its own.
            let inherited = member != carried;
            let answers = (self.carry_answers && !inherited)
                || (refused_carries && self.carry_refused.contains(member));
            if answers && self.expected_members.contains(member) && !responders.contains(&member) {
                responders.push(member);
            }
        }
        responders
    }

    /// The quorum is reached, but only through deltas that answer for islands
    /// refused for their spent anchor (`carry_refused`).
    fn carry_only_quorum(&self) -> bool {
        self.quorum_reached() && !self.quorum_reached_by(self.responders_with(false))
    }

    /// Every other expected island has already settled this attempt: it
    /// pushed, was refused, or is excused. (An island that left is no longer
    /// expected.) Nobody else can still answer, so waiting is pointless.
    fn others_settled(&self) -> bool {
        self.expected_members.iter().all(|member| {
            self.carry_refused.contains(member)
                || self.pushes.contains_key(member)
                || self.refused_other.contains(member)
                || self.refused_ahead.contains(member)
                || self.excused.contains(member)
        })
    }

    /// The round reached its quorum and its grace window is to be armed: it
    /// has none yet, or it has the carry-only window and own pushes now reach
    /// the quorum (that window then gives way to an ordinary grace window).
    fn grace_to_arm(&self) -> bool {
        let rearm = self.carry_window && !self.carry_only_quorum();
        (self.grace_deadline.is_none() || rearm) && self.quorum_reached()
    }

    /// `member`'s own push for this attempt was refused (not for the spent
    /// anchor of a delta carried here).
    fn note_refused(&mut self, member: Member) {
        if self.expected_members.contains(&member) && !self.refused_other.contains(&member) {
            self.refused_other.push(member);
        }
    }

    /// A new attempt: the answers of the last one are dropped (own pushes, the
    /// islands refused as ahead, and the carried deltas that answered for refused
    /// islands; the carried deltas themselves stay).
    fn clear_attempt_answers(&mut self) {
        self.pushes.clear();
        self.refused_ahead.clear();
        self.carry_refused.clear();
        self.refused_other.clear();
        self.carry_window = false;
    }

    /// `member`'s push for this round was refused as `anchor_reused`: when a
    /// delta of this member (this generation) is carried into this round, it
    /// answers for them (`carry_refused`). Returns true when it does.
    fn answer_with_carry(&mut self, member: Member) -> bool {
        if !self.carried.iter().any(|(carried, _push)| *self.carry_heir(carried) == member) {
            return false;
        }
        if !self.carry_refused.contains(&member) {
            self.carry_refused.push(member);
        }
        true
    }

    fn quorum_reached(&self) -> bool {
        self.quorum_reached_by(self.responders())
    }

    fn quorum_reached_by(&self, responders: Vec<&Member>) -> bool {
        if self.excused.is_empty() {
            return match &self.capacity_quorum {
                Some(quorum) => quorum.reached(&self.expected_members, responders),
                None => responders.len() >= self.quorum_size,
            };
        }
        let required = self.required_members();
        match &self.capacity_quorum {
            Some(quorum) => quorum.reached(&required, responders),
            None => responders.len() >= self.quorum_size.min(required.len()).max(1),
        }
    }

    /// The expected islands the quorum waits for: all of them but the excused
    /// ones that have not answered (an excused island that answers counts).
    fn required_members(&self) -> Vec<Member> {
        let responders = self.responders();
        self.expected_members
            .iter()
            .filter(|member| !self.excused.contains(member) || responders.contains(member))
            .copied()
            .collect()
    }

    /// Every island the quorum waits for answered (excused islands aside).
    fn required_answered(&self) -> bool {
        let responders = self.responders();
        self.required_members().iter().all(|member| responders.contains(&member))
    }

    /// The quorum deadline passed below quorum and the island pool merges what
    /// arrived (`deadline_merge`): the unanswered islands are absent.
    fn merges_at_deadline(&self, now: Instant) -> bool {
        self.deadline_merge
            && now >= self.quorum_deadline
            && self.pushes.len() >= self.soft_min.max(1)
            && !self.quorum_reached()
    }

    /// A new attempt's expected islands (sorted), with the silent ones excused.
    fn recapture(&mut self, members: Vec<Member>, silent: &SilentMembers) {
        self.expected_members = members;
        self.expected_members.sort_unstable();
        self.excused = silent.excused(&self.expected_members);
    }

    /// Expected islands that did not answer this round.
    fn unanswered(&self) -> Vec<Member> {
        let responders = self.responders();
        self.expected_members
            .iter()
            .filter(|member| !responders.contains(member))
            .copied()
            .collect()
    }

    /// Every island this attempt expected is gone (its slots released) and
    /// none pushed: nobody can answer it any more.
    fn deserted(&self) -> bool {
        self.expected_members.is_empty() && self.pushes.is_empty()
    }

    /// Drop an expired member from the islands this round still waits for.
    /// An accepted push is permanent and keeps its slot.
    fn forget_unanswered(&mut self, member: Member) -> bool {
        if self.pushes.contains_key(&member) {
            return false;
        }
        let before = self.expected_members.len();
        self.expected_members.retain(|expected| *expected != member);
        before != self.expected_members.len()
    }
}

#[derive(Debug, Eq, PartialEq)]
struct ReboundPull {
    t: u64,
    p: usize,
    attempt: u32,
    base_version: u64,
    old_generation: u64,
    pull: bytes::Bytes,
}

struct ComputedRound {
    round: Round,
    merge: ComputedMerge,
    compute_secs: f64,
}

enum SchedulerWake {
    Deadline,
    Event(Option<Event>),
    Computed(Option<std::result::Result<Result<ComputedRound>, tokio::task::JoinError>>),
    Durable(std::result::Result<Result<()>, tokio::task::JoinError>),
}

async fn sleep_until_opt(deadline: Option<tokio::time::Instant>) {
    match deadline {
        Some(deadline) => tokio::time::sleep_until(deadline).await,
        None => std::future::pending().await,
    }
}

type ComputeJoin = Option<std::result::Result<Result<ComputedRound>, tokio::task::JoinError>>;

/// Event delivery is intentionally biased over compute completion.  The
/// cutoff gate is the correctness boundary even when an older ordinary event
/// precedes BUDGET_DONE in the FIFO, while this preference makes the direct
/// simultaneous-ready case deterministic and minimizes discarded work.
async fn prefer_event_over_compute<EventFuture, ComputeFuture>(
    event: EventFuture,
    compute: ComputeFuture,
) -> SchedulerWake
where
    EventFuture: Future<Output = Option<Event>>,
    ComputeFuture: Future<Output = ComputeJoin>,
{
    tokio::select! {
        biased;
        event = event => SchedulerWake::Event(event),
        result = compute => SchedulerWake::Computed(result),
    }
}

fn take_next_commit<T>(ready: &mut BTreeMap<u64, T>, next_t: u64) -> Option<T> {
    ready.remove(&next_t)
}

#[derive(Debug, Eq, PartialEq)]
enum PushDisposition {
    Accepted,
    Duplicate,
    UnexpectedMember,
    StaleBase,
    FutureBase,
    OutOfRound,
}

#[derive(Debug, Eq, PartialEq)]
enum RoundAction {
    Wait,
    Complete,
    Restart,
}

fn round_action(round: &Round, now: Instant) -> RoundAction {
    // A round never merges nothing: if lease expiry emptied its expected
    // set, it waits for the quorum timeout and relaunches.
    let responders = round.responders().len();
    if responders > 0 && responders >= round.expected_members.len() {
        return RoundAction::Complete;
    }
    // Every island the round waits for answered; only excused (silent) ones
    // are missing.
    if responders > 0 && !round.excused.is_empty() && round.required_answered() {
        return RoundAction::Complete;
    }
    // Every expected island pushed against a base the (rewound) syncer does
    // not have and none will push for this attempt again: relaunch it now
    // with a pull at the current base. Waiting the quorum timeout out would
    // stall this round and every later step queued behind it.
    if responders == 0
        && round.carried.is_empty()
        && !round.expected_members.is_empty()
        && round
            .expected_members
            .iter()
            .all(|member| round.refused_ahead.contains(member))
    {
        return RoundAction::Restart;
    }
    // A quorum only refused islands' carried deltas reach: when every other
    // expected island has settled this attempt, nobody else can answer, so
    // the round commits now (no grace, no carry window).
    if round.carry_only_quorum() && round.others_settled() {
        return RoundAction::Complete;
    }
    if round.quorum_reached() {
        return match round.grace_deadline {
            Some(deadline) if now >= deadline => RoundAction::Complete,
            _ => RoundAction::Wait,
        };
    }
    if round.soft_deadline.is_some_and(|deadline| now >= deadline)
        && round.pushes.len() >= round.soft_min.max(1)
    {
        return RoundAction::Complete;
    }
    // Island pool: a connected island that stops delivering would be captured
    // by every new attempt and hold the merge of all the others; past the
    // deadline the round merges what arrived and that island is absent.
    if round.merges_at_deadline(now) {
        return RoundAction::Complete;
    }
    if now >= round.quorum_deadline {
        RoundAction::Restart
    } else {
        RoundAction::Wait
    }
}

/// Move the quorum deadline of each deserted attempt (every expected island
/// left, nothing pushed) to `now`, once per (step, attempt): the relaunch path
/// then runs at once, and its own retry cadence (every second while no island
/// is ready) is left alone afterwards. Returns the attempts it moved.
fn relaunch_deserted_rounds(
    inflight: &mut [Round],
    noted: &mut HashSet<(u64, u32)>,
    now: Instant,
) -> Vec<(u64, u32)> {
    let mut moved = Vec::new();
    for r in inflight.iter_mut().filter(|r| r.deserted() && r.quorum_deadline > now) {
        if noted.insert((r.t, r.attempt)) {
            r.quorum_deadline = now;
            moved.push((r.t, r.attempt));
        }
    }
    moved
}

/// Islands of a pool that missed a deadline merge (connected, pulled, but
/// silent past the round's quorum deadline) and have not delivered since.
/// Later rounds still pull them and take their push, but excuse them from the
/// quorum, so one island that stops training cannot hold every other island's
/// merge for a quorum timeout per round. A push accepted into its round, or
/// carried into a later one, ends the excuse. A push refused (its base lags
/// too far, or a closed round without carry) ends it once: an island a little
/// slower than the others would otherwise always arrive after a round that no
/// longer waits for it, while an island whose pushes are always refused would
/// have every round wait for it until the deadline. So after one such second
/// chance it stays excused until a push of it is merged.
#[derive(Debug, Default)]
struct SilentMembers {
    members: HashSet<Member>,
    /// Excused islands given their second chance by a refused push, until one of
    /// their pushes is merged.
    second_chance: HashSet<Member>,
}

impl SilentMembers {
    /// The excused islands among a round's expected ones.
    fn excused(&self, expected: &[Member]) -> Vec<Member> {
        expected.iter().filter(|member| self.members.contains(member)).copied().collect()
    }

    /// `absent` missed a deadline merge: excuse them from this point on, in
    /// the rounds already open as well (where they have not answered).
    fn mark(&mut self, inflight: &mut [Round], absent: &[Member]) {
        for member in absent {
            self.members.insert(*member);
            for round in inflight.iter_mut() {
                if round.expected_members.contains(member)
                    && !round.excused.contains(member)
                    && !round.responders().contains(&member)
                {
                    round.excused.push(*member);
                }
            }
        }
    }

    /// `member` delivered a delta (accepted or carried): later rounds wait for it again.
    fn delivered(&mut self, member: Member) {
        self.members.remove(&member);
        self.second_chance.remove(&member);
    }

    /// A push of `member` was refused (late): later rounds wait for it again,
    /// once until a push of it is merged.
    fn pushed_late(&mut self, member: Member) {
        if self.members.contains(&member) && self.second_chance.insert(member) {
            self.members.remove(&member);
        }
    }
}

/// Return a ready round only when it is the oldest in-flight global step.
/// Later rounds may finish gathering first, but cannot become durable until
/// every earlier step has committed.
fn next_committable_round(rounds: &[Round], now: Instant) -> Option<usize> {
    let (index, oldest) = rounds
        .iter()
        .enumerate()
        .min_by_key(|(_index, round)| round.t)?;
    (round_action(oldest, now) == RoundAction::Complete).then_some(index)
}

fn fragment_available(rounds: &[Round], fragment_id: usize) -> bool {
    !rounds.iter().any(|round| round.p == fragment_id)
}

fn should_replay_pull(round: &Round, member: Member) -> bool {
    round
        .expected_members
        .iter()
        .any(|expected| expected.learner_id == member.learner_id && *expected != member)
        && !round
            .pushes
            .keys()
            .any(|accepted| accepted.learner_id == member.learner_id)
}

/// Fixed-roster strict runs freeze logical learner IDs rather than connection
/// generations. Preserve that contract by replaying an unanswered pull to the
/// current generation without rewriting the captured roster entry.
fn fixed_roster_repulls(rounds: &[Round], replacement: Member) -> Vec<ReboundPull> {
    rounds
        .iter()
        .filter(|round| should_replay_pull(round, replacement))
        .map(|round| {
            let old_generation = round
                .expected_members
                .iter()
                .find(|expected| expected.learner_id == replacement.learner_id)
                .expect("replay predicate requires a captured logical learner")
                .generation;
            ReboundPull {
                t: round.t,
                p: round.p,
                attempt: round.attempt,
                base_version: round.base_version,
                old_generation,
                pull: round.pull.clone(),
            }
        })
        .collect()
}

/// Rebind unanswered slots in existing rounds to a reconnect generation.
///
/// Accepted pushes are permanent: if any generation of this logical learner
/// has already answered a round, that round remains frozen. A still-connected
/// captured generation also remains frozen; a replacement can take over only
/// after that exact connection is gone. The registry check prevents a delayed
/// HELLO from rebinding rounds backwards after a still newer connection
/// superseded it while catch-up was in progress.
fn rebind_current_unanswered_rounds(
    registry: &Registry,
    rounds: &mut [Round],
    replacement: Member,
) -> Vec<ReboundPull> {
    // Keep the registry lock through the membership rewrites.  Otherwise a
    // newer HELLO could become current after the check but before this loop,
    // letting a delayed HELLO rebind rounds backwards.
    let registry = registry.lock().unwrap();
    if registry.current.get(&replacement.learner_id) != Some(&replacement) {
        return Vec::new();
    }

    let mut repulls = Vec::new();
    for round in rounds {
        if round
            .pushes
            .keys()
            .any(|member| member.learner_id == replacement.learner_id)
        {
            continue;
        }

        let Some(expected_index) = round.expected_members.iter().position(|member| {
            member.learner_id == replacement.learner_id && *member != replacement
        }) else {
            continue;
        };

        let expected = round.expected_members[expected_index];
        // Still connected, or closed with its last events (a PUSH for this
        // round) possibly still queued behind its Disconnected event.
        if registry.groups.contains_key(&expected) || registry.closing.contains_key(&expected) {
            continue;
        }

        let old_generation = expected.generation;
        round.expected_members[expected_index] = replacement;
        for (_old, heir) in round.carry_heirs.iter_mut().filter(|(_old, heir)| *heir == expected) {
            *heir = replacement;
        }
        if round.carried.iter().any(|(carried, _push)| *carried == expected) {
            round.carry_heirs.push((expected, replacement));
        }
        round.expected_members.sort_unstable();
        repulls.push(ReboundPull {
            t: round.t,
            p: round.p,
            attempt: round.attempt,
            base_version: round.base_version,
            old_generation,
            pull: round.pull.clone(),
        });
    }
    repulls
}

/// A PULL that a member gets on joining a round launched without it.
#[derive(Debug, Eq, PartialEq)]
struct JoinedPull {
    t: u64,
    p: usize,
    attempt: u32,
    base_version: u64,
    pull: bytes::Bytes,
}

/// Admit a member that just left its catch-up (or recovery replay) to the
/// rounds still gathering that were launched without any generation of it.
///
/// A round's expected set is frozen at launch to the members not held by a
/// catch-up then. Without this, a learner that finishes its catch-up after
/// the launch is pulled only when the quorum timeout relaunches the round,
/// so one expected learner that cannot answer yet (an H-gate far from
/// satisfied) stalls the round, and every later commit behind it, for the
/// whole timeout. Joining is what the launch would have done had the member
/// been ready then: the member becomes expected in the current attempt and
/// gets that attempt's pull; quorum size, attempt, base version and the
/// quorum, soft and grace deadlines stay as they are (a grace window already
/// armed is not extended, the joiner's push counts if it arrives before it).
///
/// Skipped: a round that already completed, one where this learner has a
/// slot, a push, or a carried delta (a reconnect is rebound, never pulled
/// twice), one whose base version the member was not caught up to
/// (`floor`), a round under a capacity quorum (its threshold assumes an
/// expected set that only shrinks), and an exact fold that already holds
/// pushes (its roster is fixed; an empty one is rebuilt for the new roster).
/// Fixed rosters never call this: every logical learner is expected from
/// launch.
fn join_gathering_rounds(
    cfg: &Config,
    st: &GlobalState,
    registry: &Registry,
    rounds: &mut [Round],
    member: Member,
    floor: &[u64],
    now: Instant,
) -> Vec<JoinedPull> {
    // Same lock discipline as the rebind: a newer generation cannot become
    // current between the check and the membership rewrites.
    let registry = registry.lock().unwrap();
    if registry.current.get(&member.learner_id) != Some(&member) {
        return Vec::new();
    }
    let mut joined = Vec::new();
    for round in rounds {
        let same_learner = |other: &Member| other.learner_id == member.learner_id;
        if round.expected_members.iter().any(same_learner)
            || round.pushes.keys().any(same_learner)
            || round.carried.iter().any(|(other, _)| same_learner(other))
            || floor.get(round.p).is_none_or(|version| *version < round.base_version)
            || round_action(round, now) == RoundAction::Complete
        {
            continue;
        }
        // A capacity quorum is a share of the expected capacity, which may
        // only shrink while a round gathers: a joiner would raise the bar of
        // a quorum already reached (and an armed grace) instead of helping.
        if round.capacity_quorum.is_some() {
            continue;
        }
        let rebuild_fold = matches!(round.fold, Some(RoundFold::Exact(_)));
        if rebuild_fold && !round.pushes.is_empty() {
            continue;
        }
        round.expected_members.push(member);
        round.expected_members.sort_unstable();
        if rebuild_fold {
            round.fold = round_fold(cfg, st, round.p, &round.expected_members, round.quorum_size);
        }
        joined.push(JoinedPull {
            t: round.t,
            p: round.p,
            attempt: round.attempt,
            base_version: round.base_version,
            pull: round.pull.clone(),
        });
    }
    joined
}

/// How often a round whose new attempt keeps being deferred (too few ready
/// learners, e.g. every leading island still catching up) re-logs it.
const RETRY_DEFER_WARN_EVERY: Duration = Duration::from_secs(30);

/// Rate limit for the "deferring retry" warning. A deferred attempt is
/// retried every second, so without it a minutes-long catch-up logs one
/// warning per second. Only logging changes; the retry cadence does not.
#[derive(Default)]
struct RetryDeferLog {
    /// (step, fragment) -> (deferrals so far, last warning).
    rounds: HashMap<(u64, usize), (u64, Instant)>,
}

impl RetryDeferLog {
    /// Records one deferral; returns the running count when it should be logged
    /// (the first deferral, then at most once per `RETRY_DEFER_WARN_EVERY`).
    fn defer(&mut self, t: u64, p: usize, now: Instant) -> Option<u64> {
        match self.rounds.get_mut(&(t, p)) {
            None => {
                self.rounds.insert((t, p), (1, now));
                Some(1)
            }
            Some((count, last)) => {
                *count += 1;
                if now.saturating_duration_since(*last) >= RETRY_DEFER_WARN_EVERY {
                    *last = now;
                    Some(*count)
                } else {
                    None
                }
            }
        }
    }

    /// The round launched its new attempt: returns how often it was deferred
    /// first and forgets it.
    fn launched(&mut self, t: u64, p: usize) -> u64 {
        self.rounds.remove(&(t, p)).map_or(0, |(count, _)| count)
    }

    /// Drops rounds no longer in flight (completed or abandoned while deferred).
    fn retain_inflight(&mut self, inflight: &[Round]) {
        if !self.rounds.is_empty() {
            self.rounds
                .retain(|(t, p), _| inflight.iter().any(|r| r.t == *t && r.p == *p));
        }
    }
}

/// The learners a round launch or a new round attempt may pull: those not
/// held by a rejoin catch-up or background resend. A held learner joins the
/// gathering rounds when its catch-up tail runs (`join_gathering_rounds`).
fn ready_groups<G>(groups: Vec<G>, member_of: impl Fn(&G) -> Member, held: impl Fn(Member) -> bool) -> Vec<G> {
    groups.into_iter().filter(|group| !held(member_of(group))).collect()
}

/// A push fenced by the re-JOIN catch-up floor (`check_push_base`) is that
/// island's answer to its round's pull: it will not push for that attempt
/// again. Release its slot exactly as `route_push` does for a stale base, so
/// the round closes with the remaining responders instead of waiting out the
/// quorum timeout; the catch-up tail (or the next attempt) pulls the island
/// again at a base it holds. A fixed roster and an exact fold keep the slot.
fn release_fenced_slot(
    rounds: &mut [Round],
    member: Member,
    push: &Push,
    fixed_roster: bool,
) -> bool {
    if fixed_roster {
        return false;
    }
    let Some(round) = rounds.iter_mut().find(|round| {
        round.t == push.global_step
            && round.p == push.fragment_id as usize
            && round.attempt == push.round_attempt
    }) else {
        return false;
    };
    if matches!(round.fold, Some(RoundFold::Exact(_))) {
        return false;
    }
    round.forget_unanswered(member)
}

fn route_push(
    rounds: &mut [Round],
    member: Member,
    push: Push,
    max_base_lag: Option<u64>,
    fixed_roster: bool,
) -> PushDisposition {
    let Some(round) = rounds.iter_mut().find(|round| {
        round.t == push.global_step
            && round.p == push.fragment_id as usize
            && round.attempt == push.round_attempt
    }) else {
        return PushDisposition::OutOfRound;
    };
    let expected = if fixed_roster {
        round
            .expected_members
            .iter()
            .any(|expected| expected.learner_id == member.learner_id)
    } else {
        round.expected_members.contains(&member)
    };
    if !expected {
        return PushDisposition::UnexpectedMember;
    }
    if push.base_version > round.base_version {
        if !fixed_roster && !round.refused_ahead.contains(&member) {
            round.refused_ahead.push(member);
        }
        return PushDisposition::FutureBase;
    }
    if max_base_lag.is_some_and(|limit| round.base_version - push.base_version > limit) {
        // The island answered this round's pull; it will not push again for
        // it. Waiting on its slot would stall the round until the quorum
        // timeout (and every later round behind it), so release the slot and
        // let the round close with the remaining responders. The refused work
        // is not lost: the island's next push is still relative to its raw
        // anchor. A fixed roster never merges a partial roster, so it keeps
        // the slot; so does a round with an exact fold, whose order and
        // weights were fixed for the full expected roster. A streaming fold
        // normalises over whatever it folded, so it may close without it.
        if !fixed_roster {
            round.note_refused(member);
            if !matches!(round.fold, Some(RoundFold::Exact(_))) {
                round.forget_unanswered(member);
            }
        }
        return PushDisposition::StaleBase;
    }
    let duplicate = if fixed_roster {
        round
            .pushes
            .keys()
            .any(|accepted| accepted.learner_id == member.learner_id)
    } else {
        round.pushes.contains_key(&member)
    };
    if duplicate {
        return PushDisposition::Duplicate;
    }
    let mut push = push;
    push.release_wire();
    round.pushes.insert(member, push);
    advance_fold(round, member);
    PushDisposition::Accepted
}

/// Late-push carry for asynchronous rounds.
///
/// A push that reaches the syncer after its round closed still holds the
/// island's work since its anchor (`local - raw anchor at base_version`).
/// Instead of dropping it, the syncer merges it into the next round of the
/// same fragment against its own base, weighted by its counters (and the
/// carry discount), as long as its base lag stays within `--max-base-lag`.
///
/// A delta counts once: after the syncer carries a delta from an anchor
/// (fragment version), a later push of that island from the same or an
/// older anchor of that fragment is refused (`anchor_reused`) on any of its
/// connections; after it gathers one, the same holds for the island's later
/// connections. An island that redials (a WAN drop, a syncer it lost
/// for a while) releases the anchors its lost pushes held, so it may answer
/// the next pull from an anchor whose delta did reach this syncer; that
/// second delta repeats the first one's local steps and must not be merged
/// again. A round restart frees the anchors of the pushes it dropped
/// (`release_anchor`). Pushes from newer anchors keep the stale-base rules.
struct LateCarry {
    limit: u64,
    /// Late pushes waiting for their fragment's next round.
    queued: HashMap<usize, Vec<(Member, Push)>>,
    /// Newest base version of a carried delta per island and fragment.
    anchors: HashMap<(u32, usize), u64>,
    /// Newest base version of a delta gathered by its own round, per island
    /// and fragment, with the connection generation that pushed it.
    gathered: HashMap<(u32, usize), (u64, u64)>,
}

#[derive(Debug, Eq, PartialEq)]
enum CarryOutcome {
    /// Added to the open round of this fragment launched at `step`.
    Attached { step: u64, lag: u64 },
    /// Held until the fragment's next round launches.
    Queued,
    Rejected(PushDisposition),
}

impl LateCarry {
    /// Carry is on for asynchronous rounds only: a positive base-lag bound
    /// and no fixed roster. Strict (`--max-base-lag 0`) and unbounded runs
    /// keep refusing late pushes.
    fn new(max_base_lag: Option<u64>, fixed_roster: bool) -> Option<Self> {
        match max_base_lag {
            Some(limit) if limit > 0 && !fixed_roster => Some(Self {
                limit,
                queued: HashMap::new(),
                anchors: HashMap::new(),
                gathered: HashMap::new(),
            }),
            _ => None,
        }
    }

    /// True when `push` reuses an anchor whose delta this island already had
    /// carried (on any connection) or gathered on an earlier connection. One
    /// connection may answer consecutive rounds from the same anchor (an
    /// asynchronous learner that has not installed the newer version yet);
    /// a redialed one repeating the anchor resends a delta already taken.
    fn reuses_anchor(&self, member: Member, push: &Push) -> bool {
        let key = (member.learner_id, push.fragment_id as usize);
        let carried = self.anchors.get(&key).is_some_and(|&taken| push.base_version <= taken);
        let gathered = self
            .gathered
            .get(&key)
            .is_some_and(|&(taken, generation)| push.base_version <= taken && member.generation != generation);
        carried || gathered
    }

    fn spend_anchor(&mut self, member: Member, fragment: usize, base_version: u64) {
        let spent = self.anchors.entry((member.learner_id, fragment)).or_insert(0);
        *spent = (*spent).max(base_version);
    }

    fn note_gathered(&mut self, member: Member, fragment: usize, base_version: u64) {
        let taken = self.gathered.entry((member.learner_id, fragment)).or_insert((0, member.generation));
        if base_version >= taken.0 {
            *taken = (base_version, member.generation);
        }
    }

    /// A restarted round drops its gathered pushes; their islands answer the
    /// new attempt from the same anchor, so the anchor is free again.
    fn release_anchor(&mut self, member: Member, push: &Push) {
        let key = (member.learner_id, push.fragment_id as usize);
        if let Some(taken) = self.gathered.get_mut(&key).filter(|taken| taken.0 == push.base_version) {
            if push.base_version == 0 {
                self.gathered.remove(&key);
            } else {
                taken.0 = push.base_version - 1;
            }
        }
    }

    /// Route a push that `route_push` found no open round for.
    /// `next_t` is the next step to launch; `current_version` the fragment's
    /// committed version.
    fn carry(
        &mut self,
        rounds: &mut [Round],
        member: Member,
        push: Push,
        next_t: u64,
        current_version: u64,
    ) -> CarryOutcome {
        let p = push.fragment_id as usize;
        // A push for a round still open under another attempt, or for a
        // round never launched, is not late.
        if push.global_step >= next_t
            || rounds.iter().any(|round| round.t == push.global_step && round.p == p)
        {
            return CarryOutcome::Rejected(PushDisposition::OutOfRound);
        }
        if push.base_version > current_version {
            return CarryOutcome::Rejected(PushDisposition::FutureBase);
        }
        if self
            .gathered
            .get(&(member.learner_id, p))
            .is_some_and(|&(taken, _)| push.base_version <= taken)
        {
            return CarryOutcome::Rejected(PushDisposition::Duplicate);
        }
        if current_version - push.base_version > self.limit {
            return CarryOutcome::Rejected(PushDisposition::StaleBase);
        }
        if let Some(round) = rounds
            .iter_mut()
            .find(|round| round.p == p && round.t > push.global_step)
        {
            return match attach_carry(round, member, push, self.limit) {
                Ok(lag) => CarryOutcome::Attached { step: round.t, lag },
                Err(disposition) => CarryOutcome::Rejected(disposition),
            };
        }
        let mut push = push;
        push.compress();
        self.queued.entry(p).or_default().push((member, push));
        CarryOutcome::Queued
    }

    /// Move the late pushes queued for `round`'s fragment into it.
    fn attach_queued(&mut self, round: &mut Round) -> Vec<(Member, u64, Result<u64, PushDisposition>)> {
        let Some(queued) = self.queued.remove(&round.p) else {
            return Vec::new();
        };
        queued
            .into_iter()
            .map(|(member, mut push)| {
                push.expand();
                let missed = push.global_step;
                (member, missed, attach_carry(round, member, push, self.limit))
            })
            .collect()
    }
}

/// `push` of `member` was refused as `anchor_reused`. When it answers an open
/// round attempt (same step, fragment and attempt) into which a delta of the
/// same member is carried, that carried delta becomes the member's answer
/// (`Round::answer_with_carry`). A refused push of an earlier attempt or step
/// marks nothing. Returns true when it did.
fn note_carry_refused(rounds: &mut [Round], member: Member, push: &Push) -> bool {
    rounds
        .iter_mut()
        .find(|round| {
            round.t == push.global_step && round.p == push.fragment_id as usize && round.attempt == push.round_attempt
        })
        .is_some_and(|round| {
            let answered = round.answer_with_carry(member);
            if !answered {
                round.note_refused(member);
            }
            answered
        })
}

/// Log (and with dynamic membership, tape) the outcome of a late push.
fn log_carry(
    cfg: &Config,
    dynamic: bool,
    member: Member,
    missed_step: u64,
    into_step: u64,
    outcome: Result<u64, PushDisposition>,
) {
    let island = member.learner_id;
    match outcome {
        Ok(lag) => {
            info!(island, missed_step, into_step, lag, "late push carried into a later round");
            if dynamic {
                append_pool_record(
                    cfg.event_tape.as_deref(),
                    "delta_carried_over",
                    cfg.syncer_epoch,
                    &format!(
                        "\"island_id\":{island},\"missed_step\":{missed_step},\"step\":{into_step},\"lag\":{lag},\"discount\":{:?}",
                        cfg.membership.carry_discount(lag)
                    ),
                );
            }
        }
        Err(disposition) => {
            warn!(island, missed_step, reason = ?disposition, "late push not carried");
            if dynamic {
                let reason = match disposition {
                    PushDisposition::StaleBase => "carry_lag_exceeded",
                    PushDisposition::FutureBase => "future_base",
                    PushDisposition::Duplicate => "anchor_reused",
                    _ => "out_of_round",
                };
                append_pool_record(
                    cfg.event_tape.as_deref(),
                    "delta_rejected",
                    cfg.syncer_epoch,
                    &format!("\"island_id\":{island},\"reason\":\"{reason}\""),
                );
            }
        }
    }
}

/// Add a late delta to an open round; returns its base lag.
fn attach_carry(
    round: &mut Round,
    member: Member,
    push: Push,
    limit: u64,
) -> Result<u64, PushDisposition> {
    // The exact fold reproduces a fixed responder set bit for bit.
    if matches!(round.fold, Some(RoundFold::Exact(_))) {
        return Err(PushDisposition::OutOfRound);
    }
    if push.base_version > round.base_version {
        return Err(PushDisposition::FutureBase);
    }
    let lag = round.base_version - push.base_version;
    if lag > limit {
        return Err(PushDisposition::StaleBase);
    }
    let mut push = push;
    push.release_wire();
    // A delta of an older generation carried into a round that expects a newer
    // one (it reconnected after the round's launch or rebind): the carry
    // answers for the newer generation, as a rebind would have arranged.
    let newer = round
        .expected_members
        .iter()
        .find(|expected| expected.learner_id == member.learner_id && expected.generation > member.generation)
        .copied();
    if let Some(newer) = newer {
        if !round.carry_heirs.iter().any(|(old, _new)| *old == member) {
            round.carry_heirs.push((member, newer));
        }
    }
    round.carried.push((member, push));
    Ok(lag)
}

/// The streaming reduction for a new round attempt, or `None` to keep every
/// push's gradient until the buffered merge.
///
/// * Exact (bit-identical, see `fold.rs`): every expected learner must
///   answer (quorum covers the roster) and weights are equal.
/// * Streaming (`--weighted-fold streaming`): any other quorum or weight;
///   pushes fold in arrival order and normalise at close.
///
/// HeLoCo corrects each push against momentum and always stays buffered;
/// so do expert token weights, which weight each tensor separately.
///
/// Dynamic membership stays buffered: a lease expiry or soft deadline can
/// drop a push that was already folded, and a carry discount changes
/// per-push weights.
fn round_fold(
    cfg: &Config,
    st: &GlobalState,
    p: usize,
    expected_members: &[Member],
    quorum_size: usize,
) -> Option<RoundFold> {
    if st.delta_correction.is_some() || !cfg.membership.is_static() || cfg.expert_token_weights {
        return None;
    }
    let fragment = st.layout.fragments.get(p)?;
    if quorum_size >= expected_members.len() && cfg.learner_weight == LearnerWeight::Equal {
        let roster: Vec<u32> = expected_members.iter().map(|m| m.learner_id).collect();
        if let Some(fold) = FragmentFold::for_equal_full_roster(fragment, &roster) {
            return Some(RoundFold::Exact(fold));
        }
    }
    match cfg.weighted_fold {
        WeightedFoldMode::Buffered => None,
        WeightedFoldMode::Streaming => {
            StreamingFold::new(fragment, cfg.learner_weight.function()).map(RoundFold::Streaming)
        }
    }
}

/// Fold what the round's fold can take now and release those gradient
/// buffers.  The exact fold takes pushes in canonical learner order (later
/// ones wait in `round.pushes`); the streaming fold takes `member`'s push.
fn advance_fold(round: &mut Round, member: Member) {
    match round.fold.as_mut() {
        None => {}
        Some(RoundFold::Exact(fold)) => {
            while let Some(next) = fold.next_learner() {
                let Some(push) = round
                    .pushes
                    .iter_mut()
                    .find_map(|(member, push)| (member.learner_id == next).then_some(push))
                else {
                    break;
                };
                let gradient = std::mem::take(&mut push.outer_gradient);
                if let Err(error) = fold.fold_next(next, gradient) {
                    fold.poison(error);
                    break;
                }
            }
        }
        Some(RoundFold::Streaming(fold)) => {
            if fold.is_poisoned() {
                return;
            }
            let Some(push) = round.pushes.get_mut(&member) else {
                return;
            };
            let weight = fold.weight_of(push.c_tokens, u64::from(push.c_steps));
            let gradient = std::mem::take(&mut push.outer_gradient);
            if let Err(error) = fold.fold(member.learner_id, gradient, weight) {
                fold.poison(error);
            }
        }
    }
}

/// Fix learner order and prepare owned matrix jobs without mutating global
/// optimizer state. This exact order is the reduction order on every run.
fn prepare_round_compute(
    cfg: &Config,
    st: &GlobalState,
    round: &mut Round,
) -> Result<PreparedMerge> {
    if st.versions.get(round.p).copied() != Some(round.base_version) {
        bail!(
            "round t={} fragment {} base version {} != current {:?}",
            round.t,
            round.p,
            round.base_version,
            st.versions.get(round.p)
        );
    }
    let mut ordered_pushes: Vec<_> = round.pushes.iter().collect();
    ordered_pushes.sort_unstable_by_key(|(member, _)| **member);
    let responders = ordered_pushes.len();
    // Carried late deltas follow this round's own pushes, in arrival order.
    ordered_pushes.extend(round.carried.iter().map(|(member, push)| (member, push)));
    let mut outer_gradients = Vec::with_capacity(ordered_pushes.len());
    let mut weights = Vec::with_capacity(ordered_pushes.len());
    let mut tensor_scales = Vec::with_capacity(ordered_pushes.len());
    for (member, push) in &ordered_pushes {
        if push.base_version < round.base_version {
            warn!(
                learner_id = member.learner_id,
                generation = member.generation,
                step = round.t,
                base = push.base_version,
                expected = round.base_version,
                "stale base-relative delta admitted"
            );
        }
        outer_gradients.push(push.outer_gradient.as_slice());
        let weight = cfg.learner_weight.function()(push.c_tokens, u64::from(push.c_steps));
        // Carry discount γ^lag per fragment version (1 when off: exact).
        weights.push(weight * cfg.membership.carry_discount(round.base_version - push.base_version));
        if cfg.expert_token_weights {
            let scales = push.tensor_scales.as_deref().with_context(|| {
                format!("round t={} fragment {}: push without expert token tags", round.t, round.p)
            })?;
            tensor_scales.push(scales);
        }
    }
    if !weights.is_empty() && weights.iter().all(|w| *w == 0.0) {
        // Every merge weight is zero (e.g. a carry/staleness discount
        // underflowed): the weighted merge degenerates to an all-zero delta.
        // Say so instead of dropping the round's contribution silently.
        tracing::error!(
            step = round.t,
            fragment = round.p,
            pushes = weights.len(),
            "every merge weight of this round is 0; the round merges as an all-zero delta \
             (check --carry-gamma / --stale-lag-half-life and the pushes' token counts)"
        );
    }
    if !cfg.membership.is_static() {
        append_outer_step_record(cfg, round, &ordered_pushes, &weights);
        note_contribution_round(cfg, round, &ordered_pushes, &weights);
    }
    let Some(mut fold) = round.fold.take() else {
        let tensor_scales = cfg.expert_token_weights.then_some(tensor_scales.as_slice());
        return st.prepare_merge_scaled(
            round.p,
            round.base_version,
            &outer_gradients,
            &weights,
            tensor_scales,
        );
    };
    // Every responder must have been folded exactly once.  The exact fold
    // reduced in learner-id order, which equals the buffered merge's Member
    // order when ids are unique; the streaming fold in arrival order.
    let responders: Vec<u32> =
        ordered_pushes[..responders].iter().map(|(m, _)| m.learner_id).collect();
    let mut folded = fold.folded_learners().to_vec();
    folded.sort_unstable();
    if folded != responders {
        bail!(
            "round t={} fragment {}: streaming fold covered learners {:?}, responders {:?}",
            round.t,
            round.p,
            fold.folded_learners(),
            responders
        );
    }
    // Carried deltas stay buffered until now (only a streaming fold admits
    // them, see `attach_carry`).
    if !round.carried.is_empty() {
        let RoundFold::Streaming(streaming) = &mut fold else {
            bail!("round t={} fragment {}: carried deltas need a streaming fold", round.t, round.p);
        };
        for (index, (member, push)) in round.carried.iter_mut().enumerate() {
            let weight = weights[responders.len() + index];
            streaming.fold(member.learner_id, std::mem::take(&mut push.outer_gradient), weight)?;
        }
    }
    let delta = fold
        .finish()
        .with_context(|| format!("round t={} fragment {}", round.t, round.p))?;
    st.prepare_reduced_merge(round.p, round.base_version, delta)
}

/// A round whose merge is applied to `GlobalState` but not yet externally
/// visible: no BCAST, no tape record, no log line.
struct CommittedRound {
    t: u64,
    p: usize,
    base_version: u64,
    attempt: u32,
    started: Instant,
    expected_members: Vec<Member>,
    quorum_size: usize,
    quorum_ms: Option<u64>,
    grace_ms: Option<u64>,
    pushes: HashMap<Member, Push>,
    carried: Vec<(Member, Push)>,
    gnorm: f64,
    compute_secs: f64,
    sync_start: Instant,
}

/// Commit an already-computed round. Called only for the contiguous t prefix,
/// so Nesterov, versions, ledger, event tape, checkpoint, and broadcast all
/// share one deterministic order even when SVD completion is out of order.
#[allow(clippy::too_many_arguments)]
async fn commit_round(
    cfg: &Config,
    st: &mut GlobalState,
    registry: &Registry,
    bulk: &mut BulkResends,
    last_sync_secs: &mut f64,
    completed: ComputedRound,
    budget_cutoff: &BudgetCutoff,
) -> Result<()> {
    let committed = apply_round_commit(cfg, st, completed)?;
    let mut checkpoint_ms = None;
    if persist_before_broadcast(cfg, committed.t) {
        if let Some(path) = cfg.checkpoint_path.as_ref() {
            let checkpoint_start = Instant::now();
            save_checkpoint_renewing_leases(st, path, registry)?;
            checkpoint_ms = Some(checkpoint_start.elapsed().as_millis() as u64);
            info!(step = committed.t, path = %path.display(), "checkpoint committed");
        }
    }
    publish_round(cfg, st, registry, bulk, last_sync_secs, committed, checkpoint_ms, budget_cutoff).await
}

/// Apply the merge, version, step, and ledger updates of the next contiguous
/// round. Nothing leaves the process here.
fn apply_round_commit(
    cfg: &Config,
    st: &mut GlobalState,
    completed: ComputedRound,
) -> Result<CommittedRound> {
    let ComputedRound {
        round,
        merge,
        compute_secs,
    } = completed;
    let Round {
        t,
        p,
        base_version,
        attempt,
        started,
        expected_members,
        quorum_size,
        quorum_ms,
        grace_ms,
        pushes,
        carried,
        ..
    } = round;
    let expected_t = st.schedule().step_after(st.global_step);
    if t != expected_t {
        bail!("refusing non-contiguous round commit: got step {t}, expected {expected_t}");
    }
    if st.versions.get(p).copied() != Some(base_version) {
        bail!(
            "commit t={t} fragment {p} base version {base_version} != current {:?}",
            st.versions.get(p)
        );
    }
    let sync_start = Instant::now();
    let gnorm = st.commit_merge(merge)?;
    st.versions[p] = t;
    st.global_step = t;
    let mut ordered_pushes: Vec<_> = pushes.iter().collect();
    ordered_pushes.sort_unstable_by_key(|(member, _)| **member);
    // A carried delta was never counted by the round it missed.
    let merged = ordered_pushes.into_iter().chain(carried.iter().map(|(member, push)| (member, push)));
    for (_, push) in merged {
        if let Some(fragments) = cfg.policy_sweep_fragments {
            st.record_fragment_merge(
                push.learner_id,
                push.c_steps,
                push.c_tokens,
                t.is_multiple_of(u64::from(fragments)),
            );
        } else {
            // Keep the legacy accounting path exactly as before opt-in sweep
            // mode existed.
            st.record_merge(push.learner_id, push.c_steps, push.c_tokens);
        }
    }
    Ok(CommittedRound {
        t,
        p,
        base_version,
        attempt,
        started,
        expected_members,
        quorum_size,
        quorum_ms,
        grace_ms,
        pushes,
        carried,
        gnorm,
        compute_secs,
        sync_start,
    })
}

/// Expose a committed round: BCAST its fragment, log it, append its tape
/// record, and write the periodic (non-per-round) checkpoint. A per-round
/// checkpoint must already be durable when this is called.
#[allow(clippy::too_many_arguments)]
async fn publish_round(
    cfg: &Config,
    st: &GlobalState,
    registry: &Registry,
    bulk: &mut BulkResends,
    last_sync_secs: &mut f64,
    committed: CommittedRound,
    checkpoint_ms: Option<u64>,
    budget_cutoff: &BudgetCutoff,
) -> Result<()> {
    let CommittedRound {
        t,
        p,
        base_version,
        attempt,
        started,
        expected_members,
        quorum_size,
        quorum_ms,
        grace_ms,
        pushes,
        carried,
        gnorm,
        compute_secs,
        sync_start,
    } = committed;
    let mut responders: Vec<Member> = pushes.keys().copied().collect();
    responders.sort_unstable();
    // A disconnected learner can catch up after reconnecting. Deterministic
    // local encoding/allocation failures must terminate the coordinator
    // instead of silently committing a cut that was never broadcastable.
    // The terminal round is the sole exception: finalize_learners publishes
    // its exact f32 cut immediately after the scheduler reaches quiescence.
    let bcast = if t < st.schedule().last_step(cfg.total_steps) {
        Some(broadcast_round(cfg, st, registry, bulk, p, budget_cutoff).await?)
    } else {
        None
    };
    *last_sync_secs = compute_secs + sync_start.elapsed().as_secs_f64();
    let sync_ms = (*last_sync_secs * 1000.0).round() as u64;
    let ms = started.elapsed().as_millis() as u64;
    info!(
        step = t,
        fragment = p,
        responders = ?responders,
        gnorm = format!("{gnorm:.4}"),
        ms,
        "outer step"
    );
    if let Some(tape) = &cfg.event_tape {
        // Records land in strict t order, matching optimizer/version commits.
        append_tape(
            tape,
            t,
            p,
            base_version,
            attempt,
            &expected_members,
            quorum_size,
            quorum_ms,
            grace_ms,
            sync_ms,
            checkpoint_ms,
            &pushes,
            &carried,
            gnorm,
            ms,
            &st.layout_fingerprint,
            cfg.policy_sweep_fragments,
            bcast,
        )?;
    }
    // Consistent cut: this round is fully applied and every other in-flight
    // round is still gathering (it has not touched state). Non-terminal cuts
    // have also been broadcast; the terminal cut is delivered by FINAL.
    // A crash-resume loses those gathers; their fragments simply merge on
    // a later cycle, which the quorum design already tolerates.
    // Policy sweeps persist only before broadcast (see persist_before_broadcast).
    if cfg.policy_sweep_fragments.is_none() && !checkpoint_before_broadcast(cfg) {
        if let Some(path) = &cfg.checkpoint_path {
            // The last step is persisted by the final checkpoint anyway; a
            // periodic one there wrote the same ~1 TB cut twice in a row.
            if cfg.checkpoint_every > 0
                && st.schedule().round_number(t) % cfg.checkpoint_every == 0
                && t < st.schedule().last_step(cfg.total_steps)
            {
                if cfg.background_checkpoint {
                    st.save_checkpoint_in_background(path)?;
                    info!(step = t, path = %path.display(), "background checkpoint started");
                } else {
                    save_checkpoint_renewing_leases(st, path, registry)?;
                    info!(step = t, path = %path.display(), "checkpoint written");
                }
            }
        }
    }
    Ok(())
}

/// BCAST the newly committed version of fragment `p` to every current
/// learner (`publish_round`). Without `--inline-broadcast`, a
/// learner gets it inline only if its writer queues take it now; otherwise
/// (and while its forwarder has anything pending) the learner's forwarder
/// sends it, so this never waits on a learner's link.
async fn broadcast_round(
    cfg: &Config,
    st: &GlobalState,
    registry: &Registry,
    bulk: &mut BulkResends,
    p: usize,
    budget_cutoff: &BudgetCutoff,
) -> Result<BcastStamp> {
    // The committed step is the fragment's new version.
    let t = st.versions[p];
    let dtype = bulk_dtype(st.wire_dtype);
    // bf16 downlink: encode this version once (advancing the shared
    // anchor) and send the same bytes to every learner.
    let published = match &st.downlink {
        Some(anchors) => {
            // The last version of each fragment is also its FINAL version.
            // Islands key stored fragments by (fragment, version) and
            // refuse a second copy with other bytes, so that broadcast
            // must carry the exact f32 masters (FULL), not a bf16 delta.
            let last_version = st.schedule().next_merge_of_fragment(t) > cfg.total_steps;
            let mut anchors = anchors.lock().unwrap();
            Some(if last_version {
                anchors.publish_full(p, st.versions[p], &st.params[p])
            } else {
                anchors.publish(p, st.versions[p], &st.params[p])?
            })
        }
        None => None,
    };
    // Offer this version to the subscribers first (no await);
    // their forwarders send it while the learners are served below.
    let subscribers = registry.lock().unwrap().subscribers.clone();
    if let Some(hub) = subscribers {
        hub.publish(st, p);
    }
    // On a bf16-downlink session a forwarder sends the FULL with
    // the shared anchor at this version (its learner may have skipped
    // deltas). Cheap: the anchor was just set to this version.
    let forwarded_full = st
        .downlink
        .as_ref()
        .map(|anchors| anchors.lock().unwrap().resend(p, st.versions[p], &st.params[p]));
    // The frames are encoded: from here they are queued to the learners.
    let stamp = BcastStamp {
        unix: unix_now(),
        bytes: match &published {
            Some(encoded) => bcast_frame_bytes(encoded.prefix.len(), encoded.dtype, encoded.values.len()),
            None => bcast_frame_bytes(12, dtype, st.params[p].len()),
        },
    };
    // Learners being resent in the background get this version
    // offered to their forwarder (no await) instead of sent inline.
    // So do learners whose downlink was too slow (`spill`).
    let resends: Vec<Arc<ResendConn>> = registry.lock().unwrap().resends.values().cloned().collect();
    for conn in &resends {
        conn.offer_published(p, st.versions[p], &st.params[p], forwarded_full.as_ref());
    }
    for group in current_groups(registry) {
        if resends.iter().any(|conn| conn.group.member == group.member) {
            continue;
        }
        if !cfg.inline_broadcast {
            // Send inline only what the learner's writer queues
            // take now; otherwise its forwarder sends it, so one slow
            // downlink cannot hold the merges and PULLs of the others.
            if budget_cutoff.enabled && budget_cutoff.deadline().is_some() {
                break;
            }
            let queued = match &published {
                Some(encoded) => group.try_send_tensor_now(
                    MSG_BCAST_FRAGMENT,
                    &encoded.prefix,
                    encoded.dtype,
                    &encoded.values,
                ),
                None => group.try_send_tensor_now(
                    MSG_BCAST_FRAGMENT,
                    &crate::resend::bcast_prefix(p, st.versions[p]),
                    dtype,
                    &st.params[p],
                ),
            };
            match queued {
                Ok(true) => {}
                Ok(false) => {
                    let chunks = match &published {
                        Some(encoded) => tensor_frame_chunks(encoded.prefix.len(), encoded.dtype, encoded.values.len()),
                        None => tensor_frame_chunks(12, dtype, st.params[p].len()),
                    };
                    bulk.note_unfit(&group, p, chunks);
                    bulk.spill(registry, st, group, p, forwarded_full.as_ref());
                }
                Err(error) if error.downcast_ref::<OutboundStreamClosed>().is_some() => warn!(
                    learner_id = group.member.learner_id,
                    generation = group.member.generation,
                    fragment = p,
                    %error,
                    "updated fragment broadcast skipped for closed learner stream"
                ),
                Err(error) => {
                    return Err(error.context(format!("cannot broadcast updated fragment {p}")));
                }
            }
            continue;
        }
        let sent = match &published {
            Some(encoded) => {
                send_tensor_until_cutoff(
                    &group,
                    MSG_BCAST_FRAGMENT,
                    &encoded.prefix,
                    encoded.dtype,
                    &encoded.values,
                    budget_cutoff,
                )
                .await
            }
            None => {
                send_fragment_until_cutoff(st, &group, p, MSG_BCAST_FRAGMENT, dtype, budget_cutoff)
                    .await
            }
        };
        match sent
        {
            Ok(true) => {}
            Ok(false) => break,
            Err(error) if error.downcast_ref::<OutboundStreamClosed>().is_some() => warn!(
                learner_id = group.member.learner_id,
                generation = group.member.generation,
                fragment = p,
                %error,
                "updated fragment broadcast skipped for closed learner stream"
            ),
            Err(error) => {
                return Err(error.context(format!("cannot broadcast updated fragment {p}")));
            }
        }
    }
    Ok(stamp)
}

/// When a committed round's BCAST frames were queued to the learners (wall
/// clock, after its checkpoint) and the size of one frame: merge record
/// `bcast_unix` / `bcast_bytes`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct BcastStamp {
    unix: f64,
    bytes: u64,
}

/// Bytes of one BCAST frame (header, prefix, tensor) as each learner gets it.
fn bcast_frame_bytes(prefix_len: usize, dtype: u8, values: usize) -> u64 {
    (13 + prefix_len + tensor_nbytes(dtype, values).unwrap_or(0)) as u64
}

/// A committed round whose per-round checkpoint is being written by a
/// blocking task (`--async-checkpoint`). Its fragment stays busy and its
/// BCAST is withheld until the write is durable, so no learner can observe
/// a version a crash could lose.
struct PendingPublish {
    committed: CommittedRound,
    write_started: Instant,
    write: tokio::task::JoinHandle<Result<()>>,
}

/// Snapshot the just-committed state and start persisting it off the
/// scheduler thread.
fn start_async_checkpoint(
    cfg: &Config,
    st: &GlobalState,
    committed: CommittedRound,
) -> Result<PendingPublish> {
    let path = cfg
        .checkpoint_path
        .clone()
        .context("--async-checkpoint requires --checkpoint-path")?;
    let write_started = Instant::now();
    // Shares fragment buffers with `st`; no model-sized copy is made here.
    let snapshot = st.checkpoint_snapshot()?;
    let write = tokio::task::spawn_blocking(move || snapshot.save(&path));
    Ok(PendingPublish {
        committed,
        write_started,
        write,
    })
}

/// Wait for a pending per-round checkpoint, then publish its round. A failed
/// write fails the coordinator before the round becomes visible; the
/// previous checkpoint stays the resume point.
#[allow(clippy::too_many_arguments)]
async fn settle_pending_publish(
    cfg: &Config,
    st: &GlobalState,
    registry: &Registry,
    bulk: &mut BulkResends,
    last_sync_secs: &mut f64,
    pending: PendingPublish,
    budget_cutoff: &BudgetCutoff,
    busy_fragments: &mut HashSet<usize>,
) -> Result<()> {
    let PendingPublish {
        committed,
        write_started,
        write,
    } = pending;
    finish_pending_publish(
        cfg,
        st,
        registry,
        bulk,
        last_sync_secs,
        committed,
        write_started,
        write.await,
        budget_cutoff,
        busy_fragments,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn finish_pending_publish(
    cfg: &Config,
    st: &GlobalState,
    registry: &Registry,
    bulk: &mut BulkResends,
    last_sync_secs: &mut f64,
    committed: CommittedRound,
    write_started: Instant,
    written: std::result::Result<Result<()>, tokio::task::JoinError>,
    budget_cutoff: &BudgetCutoff,
    busy_fragments: &mut HashSet<usize>,
) -> Result<()> {
    let (t, p) = (committed.t, committed.p);
    written
        .context("async checkpoint task panicked")?
        .with_context(|| format!("async checkpoint for step {t} failed; step {t} not broadcast"))?;
    let checkpoint_ms = Some(write_started.elapsed().as_millis() as u64);
    if let Some(path) = cfg.checkpoint_path.as_ref() {
        info!(step = t, path = %path.display(), "checkpoint committed");
    }
    publish_round(cfg, st, registry, bulk, last_sync_secs, committed, checkpoint_ms, budget_cutoff).await?;
    if !busy_fragments.remove(&p) {
        bail!("fragment {p} lost its busy ownership at publish");
    }
    Ok(())
}

#[cfg(test)]
async fn complete_round(
    cfg: &Config,
    st: &mut GlobalState,
    registry: &Registry,
    last_sync_secs: &mut f64,
    mut round: Round,
) -> Result<()> {
    let prepared = prepare_round_compute(cfg, st, &mut round)?;
    let compute_start = Instant::now();
    let merge = prepared.compute().await?;
    let completed = ComputedRound {
        round,
        merge,
        compute_secs: compute_start.elapsed().as_secs_f64(),
    };
    let cutoff = BudgetCutoff::new(false, Duration::ZERO);
    let mut bulk = BulkResends::new();
    commit_round(cfg, st, registry, &mut bulk, last_sync_secs, completed, &cutoff).await
}

/// Test twin of `complete_round` through the `--async-checkpoint` path.
#[cfg(test)]
async fn complete_round_async(
    cfg: &Config,
    st: &mut GlobalState,
    registry: &Registry,
    last_sync_secs: &mut f64,
    mut round: Round,
) -> Result<()> {
    let prepared = prepare_round_compute(cfg, st, &mut round)?;
    let compute_start = Instant::now();
    let merge = prepared.compute().await?;
    let completed = ComputedRound {
        round,
        merge,
        compute_secs: compute_start.elapsed().as_secs_f64(),
    };
    let cutoff = BudgetCutoff::new(false, Duration::ZERO);
    let mut busy = HashSet::from([completed.round.p]);
    let mut bulk = BulkResends::new();
    let committed = apply_round_commit(cfg, st, completed)?;
    if !persist_before_broadcast(cfg, committed.t) {
        return publish_round(cfg, st, registry, &mut bulk, last_sync_secs, committed, None, &cutoff).await;
    }
    let pending = start_async_checkpoint(cfg, st, committed)?;
    settle_pending_publish(cfg, st, registry, &mut bulk, last_sync_secs, pending, &cutoff, &mut busy).await
}

fn new_state_for(group: &Arc<Group>, cfg: &Config) -> Result<GlobalState> {
    if let Some(fragments) = cfg.policy_sweep_fragments {
        // Masters and every BCAST/FINAL stay f32; only push deltas may be bf16.
        if bulk_dtype(group.dtype) != DTYPE_F32 {
            bail!("--policy-sweep-fragments requires an FP32 HELLO session (optionally with bf16/int8 pushes)");
        }
        if group.layout.fragments.len() != fragments as usize {
            bail!(
                "--policy-sweep-fragments declares {fragments}, but decoded layout has {} fragments",
                group.layout.fragments.len()
            );
        }
    }
    let mut st = GlobalState::new_with_iso_backend(
        group.layout.clone(),
        cfg.outer_lr,
        cfg.outer_momentum,
        group.dtype,
        group.layout_fingerprint,
        &cfg.iso_backend,
    )?;
    st.policy_sweep_fragments = cfg.policy_sweep_fragments;
    st.session_contract_hash = Some(group.session_contract_hash);
    st.set_shard(cfg.shard)?;
    match (bcast_delta(group.dtype), cfg.bcast_delta_full_every) {
        (true, Some(full_every)) => {
            st.downlink = Some(Mutex::new(crate::downlink::DownlinkAnchors::new(
                group.layout.fragments.len(),
                full_every,
            )?));
        }
        (true, None) => bail!("session asks for bf16 downlink deltas, but --bcast-delta-full-every is unset"),
        (false, Some(_)) => bail!("--bcast-delta-full-every is set, but the session has no bf16 downlink deltas"),
        (false, None) => {}
    }
    if cfg.delta_correction {
        st.delta_correction = Some(crate::merge::Heloco::default());
    }
    st.set_delayed_nesterov_period(cfg.outer_delayed_nesterov_period)?;
    info!(
        iso_backend = %st.iso_backend_kind(),
        "initialized global state"
    );
    Ok(st)
}

/// Apply lease expiry: expired members leave the pool, stop counting toward
/// any round they have not answered, and are told to re-JOIN.
/// Returns the expired members.
async fn expire_member_leases(
    registry: &Registry,
    inflight: &mut [Round],
    step_rates: &mut StepRates,
    released_slots: &mut HashMap<u32, BTreeSet<(u64, u32)>>,
) -> Vec<Member> {
    let expired = registry.lock().unwrap().expire_leases(Instant::now());
    let members = expired.iter().map(|(member, _)| *member).collect();
    for (member, group) in expired {
        let mut rounds = 0;
        for round in inflight.iter_mut() {
            if round.forget_unanswered(member) {
                rounds += 1;
                released_slots.entry(member.learner_id).or_default().insert((round.t, round.p as u32));
            }
        }
        step_rates.remove(member);
        warn!(
            learner_id = member.learner_id,
            generation = member.generation,
            rounds,
            "island lease expired; removed from membership"
        );
        if let Some(group) = group {
            let message = bytes::Bytes::from_static(LEASE_EXPIRED_MESSAGE.as_bytes());
            let _ = group.send_small(MSG_ERROR, message).await;
        }
    }
    members
}

/// Release the unanswered slots of islands that stayed disconnected (no
/// LEAVE) for one lease with no generation connected or closing, as their
/// lease expiry would have: a disconnected generation can no longer renew, so
/// `expire_member_leases` never sees it. An island that connected again keeps
/// its slots (its push or a rebind answers them); accepted pushes always stay.
/// Returns each released island id (in id order) with the steps of the rounds
/// it was released from.
fn release_absent_islands(
    registry: &Registry,
    inflight: &mut [Round],
    absent_since: &mut HashMap<u32, Instant>,
    lease: Duration,
    now: Instant,
) -> Vec<(u32, Vec<u64>)> {
    let registry = registry.lock().unwrap();
    absent_since.retain(|id, _| {
        !registry.groups.keys().chain(registry.closing.keys()).any(|member| member.learner_id == *id)
    });
    let mut released: Vec<u32> = absent_since
        .iter()
        .filter(|(_, since)| now.saturating_duration_since(**since) >= lease)
        .map(|(id, _)| *id)
        .collect();
    released.sort_unstable();
    released
        .into_iter()
        .map(|id| {
            absent_since.remove(&id);
            (id, release_island_slots(&registry, inflight, id, None))
        })
        .collect()
}

/// Drop the unanswered slots of island `id` from the rounds in flight: those
/// of `leaving` and of every generation of it that is neither connected nor
/// closing (a closing one may still have a PUSH queued). Returns the steps of
/// the rounds that lost a slot.
fn release_island_slots(registry: &RegistryState, inflight: &mut [Round], id: u32, leaving: Option<Member>) -> Vec<u64> {
    let gone = |member: &Member| {
        member.learner_id == id
            && (Some(*member) == leaving
                || !(registry.groups.contains_key(member) || registry.closing.contains_key(member)))
    };
    let mut steps = Vec::new();
    for round in inflight.iter_mut() {
        let members: Vec<Member> = round.expected_members.iter().copied().filter(|m| gone(m)).collect();
        let mut forgot = false;
        for member in members {
            forgot |= round.forget_unanswered(member);
        }
        if forgot {
            steps.push(round.t);
        }
    }
    steps
}

/// Remember the rounds (`steps`, still in `inflight`) island `id` was just
/// released from, for MSG_SLOTS_RELEASED on its next HELLO.
fn note_released_slots(
    released_slots: &mut HashMap<u32, BTreeSet<(u64, u32)>>,
    inflight: &[Round],
    id: u32,
    steps: &[u64],
) {
    for round in inflight.iter().filter(|round| steps.contains(&round.t)) {
        released_slots.entry(id).or_default().insert((round.t, round.p as u32));
    }
}

/// `pool_slots_released` tape record (none when no round lost a slot): the
/// rounds in flight stopped waiting for island `id`, because it left
/// (`left`) or stayed away for one lease after a bare disconnect (`lease`).
fn append_slots_released(path: Option<&std::path::Path>, syncer_epoch: u64, id: u32, reason: &str, steps: &[u64]) {
    if steps.is_empty() {
        return;
    }
    warn!(learner_id = id, reason, ?steps, "rounds in flight stopped waiting for a departed island");
    let steps = steps.iter().map(u64::to_string).collect::<Vec<_>>().join(",");
    append_pool_record(
        path,
        "pool_slots_released",
        syncer_epoch,
        &format!("\"island_id\":{id},\"reason\":\"{reason}\",\"steps\":[{steps}]"),
    );
}

/// MSG_ERROR text of a lease expiry; the Python client redials with a new
/// generation on it (`yeto/protocol.py` LEASE_EXPIRED_PREFIX).
const LEASE_EXPIRED_MESSAGE: &str = "island lease expired: re-JOIN required";

// --- peer recovery wiring (state machine in recovery.rs) -------------------

/// Current members as donor candidates with their unanswered pull count.
fn recovery_candidates(registry: &Registry, inflight: &[Round]) -> Vec<recovery::Candidate> {
    let members: Vec<Member> = registry.lock().unwrap().current.values().copied().collect();
    members
        .into_iter()
        .map(|member| recovery::Candidate {
            member,
            outstanding: inflight
                .iter()
                .filter(|r| r.expected_members.contains(&member) && !r.pushes.contains_key(&member))
                .count(),
        })
        .collect()
}

/// Send recovery control messages. A target that is gone is skipped: its
/// Disconnected event moves the recovery on.
async fn send_recovery(registry: &Registry, out: Vec<recovery::Outbound>) {
    for msg in out {
        let group = registry.lock().unwrap().groups.get(&msg.to).cloned();
        let sent = match group {
            Some(group) => group.send_small(msg.msg_type, msg.payload.into()).await,
            None => Err(anyhow::anyhow!("connection is gone")),
        };
        if let Err(error) = sent {
            warn!(learner_id = msg.to.learner_id, generation = msg.to.generation, msg_type = msg.msg_type, "recovery message not sent: {error:#}");
        }
    }
}

/// Outside the training loop (init, budget cutoff, finalization) there is
/// no round clock to recover against: the island is put on the roster at
/// once with the degraded source, and the phase's own catch-up follows.
async fn admit_recovering_outside_training(registry: &Registry, group: &Arc<Group>, phase: &str) {
    if !registry.lock().unwrap().promote_recovered(group.member) {
        return;
    }
    warn!(
        learner_id = group.member.learner_id,
        generation = group.member.generation,
        "peer recovery is not available during {phase}; degraded path"
    );
    let reason = format!("syncer is in {phase}, not training");
    let out = recovery::degraded_outside_training(group.member, group.layout.fragments.len(), &reason);
    send_recovery(registry, out).await;
}

/// Pull a member that just left its catch-up or recovery replay into every
/// round still gathering: rebind the slots of its earlier generation, then
/// join the rounds launched without it (`join_gathering_rounds`). `floor` is
/// the per-fragment versions it was caught up to. False when the budget
/// cutoff was established.
#[allow(clippy::too_many_arguments)]
async fn repull_rounds_for(
    cfg: &Config,
    st: &GlobalState,
    group: &Arc<Group>,
    registry: &Registry,
    inflight: &mut [Round],
    floor: &[u64],
    fixed_roster: bool,
    budget_cutoff: &BudgetCutoff,
) -> bool {
    let repulls = if fixed_roster {
        fixed_roster_repulls(inflight, group.member)
    } else {
        rebind_current_unanswered_rounds(registry, inflight, group.member)
    };
    let joins = if fixed_roster {
        Vec::new()
    } else {
        join_gathering_rounds(cfg, st, registry, inflight, group.member, floor, Instant::now())
    };
    for repull in repulls {
        if !send_small_until_cutoff(group, MSG_PULL_REQ, repull.pull, budget_cutoff).await {
            return false;
        }
        info!(
            learner_id = group.member.learner_id,
            old_generation = repull.old_generation,
            generation = group.member.generation,
            step = repull.t,
            fragment = repull.p,
            attempt = repull.attempt,
            base_version = repull.base_version,
            "rebound outstanding pull to reconnected learner generation"
        );
    }
    for join in joins {
        if !send_small_until_cutoff(group, MSG_PULL_REQ, join.pull, budget_cutoff).await {
            return false;
        }
        info!(
            learner_id = group.member.learner_id,
            generation = group.member.generation,
            step = join.t,
            fragment = join.p,
            attempt = join.attempt,
            base_version = join.base_version,
            "caught-up learner joined a round launched without it"
        );
    }
    true
}

fn ignore_recovery_message(member: Member, phase: &str) {
    warn!(
        learner_id = member.learner_id,
        generation = member.generation,
        "recovery message during {phase} dropped (no recovery in progress)"
    );
}

fn append_recovery_record(path: Option<&std::path::Path>, record: &recovery::RecoveryRecord) {
    use std::io::Write;

    let Some(path) = path else { return };
    let line = format!("{}\n", record.to_json());
    let result = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut file| file.write_all(line.as_bytes()));
    if let Err(error) = result {
        warn!("event tape write failed: {error}");
    }
}

fn current_groups(registry: &Registry) -> Vec<Arc<Group>> {
    let registry = registry.lock().unwrap();
    let mut groups: Vec<_> = registry
        .current
        .values()
        .filter_map(|member| registry.groups.get(member).cloned())
        .collect();
    groups.sort_unstable_by_key(|group| group.member);
    groups
}

fn is_current_member(registry: &Registry, member: Member) -> bool {
    registry.lock().unwrap().current.get(&member.learner_id) == Some(&member)
}

async fn broadcast_all_fragments(
    st: &GlobalState,
    groups: &[Arc<Group>],
    budget_cutoff: &BudgetCutoff,
) {
    // Fan each fragment out to every learner before moving to the next one.
    // Each learner has independent socket-writer queues, so this keeps all
    // links busy concurrently.  Iterating learner-by-learner here serializes
    // one full model transfer per learner (tens of GiB for large models).
    // The current streaming encoder keeps peak host memory bounded while the
    // per-learner socket queues provide link concurrency.
    for p in st.owned_fragments() {
        for group in groups {
            match send_fragment_until_cutoff(
                st,
                group,
                p,
                MSG_BCAST_FRAGMENT,
                bulk_dtype(st.wire_dtype),
                budget_cutoff,
            )
            .await
            {
                Ok(true) => {}
                Ok(false) => return,
                Err(error) => warn!(
                    learner_id = group.member.learner_id,
                    generation = group.member.generation,
                    fragment = p,
                    %error,
                    "initial authoritative cut send failed"
                ),
            }
        }
    }
}

/// Send the initial (or resumed) cut to every learner in `groups`
/// without waiting on any learner's link. A learner
/// whose writer queues take a fragment now gets it inline; from the first
/// fragment that does not fit, its forwarder sends the rest of the cut in
/// order and exactly (version 0 stays version 0, never coalesced: a learner
/// outside a pool refuses any other initial version and any second copy),
/// then the versions merged after it, while the scheduler starts the rounds.
/// `--inline-broadcast`: the old loop (`broadcast_all_fragments`), which
/// waits on each learner's link in turn.
async fn broadcast_initial_cut(
    cfg: &Config,
    st: &GlobalState,
    registry: &Registry,
    bulk: &mut BulkResends,
    groups: &[Arc<Group>],
    budget_cutoff: &BudgetCutoff,
) {
    if cfg.inline_broadcast {
        return broadcast_all_fragments(st, groups, budget_cutoff).await;
    }
    let dtype = bulk_dtype(st.wire_dtype);
    for p in st.owned_fragments() {
        if budget_cutoff.enabled && budget_cutoff.deadline().is_some() {
            return;
        }
        let version = st.versions[p];
        // bf16 downlink: one FULL for every learner (the shared anchor, or
        // the exact params and their digest), hashed once per fragment.
        let full = st.downlink.as_ref().map(|anchors| {
            let anchored = anchors.lock().unwrap().anchored_full(p, version);
            anchored.unwrap_or_else(|| crate::downlink::EncodedBcast {
                prefix: crate::downlink::exact_full_prefix(p, version, &st.params[p]),
                dtype: DTYPE_F32,
                values: st.params[p].clone(),
            })
        });
        let plain = crate::resend::bcast_prefix(p, version);
        let (prefix, frame_dtype, values): (&[u8], u8, &Arc<Vec<f32>>) = match &full {
            Some(full) => (&full.prefix, full.dtype, &full.values),
            None => (&plain, dtype, &st.params[p]),
        };
        for group in groups {
            let frame = ExactFrame {
                p,
                version,
                values: values.clone(),
                header: full.as_ref().map(|full| FullHeader::Encoded(full.prefix.clone())),
            };
            let Err(frame) = bulk.queue_initial(group.member, frame) else {
                continue;
            };
            match group.try_send_tensor_now(MSG_BCAST_FRAGMENT, prefix, frame_dtype, values) {
                Ok(true) => {}
                Ok(false) => {
                    bulk.note_unfit(group, p, tensor_frame_chunks(prefix.len(), frame_dtype, values.len()));
                    bulk.spill_initial(registry, st, group.clone(), frame);
                }
                Err(error) => warn!(
                    learner_id = group.member.learner_id,
                    generation = group.member.generation,
                    fragment = p,
                    %error,
                    "initial authoritative cut send failed"
                ),
            }
        }
    }
}

/// Send every authoritative f32 fragment, then publish the version manifest
/// on the control stream. Data/control streams may reorder; learners cache
/// terminal fragments and use the manifest to decide when the complete cut
/// is locally available. `manifest_only`: the manifest alone (islands that
/// acknowledge without holding the final parameters).
#[cfg(test)]
async fn send_final_cut(st: &GlobalState, group: &Arc<Group>, manifest_only: bool) -> Result<()> {
    FinalCut::new(st, manifest_only).send(group).await
}

/// The frozen final cut (the exact f32 masters of every owned
/// fragment and the manifest), shared by every learner's send task. All
/// learners get the same bytes, so every one that acknowledges holds the
/// same cut.
struct FinalCut {
    fragments: Vec<(usize, u64, Arc<Vec<f32>>)>,
    manifest: bytes::Bytes,
}

impl FinalCut {
    fn new(st: &GlobalState, manifest_only: bool) -> Arc<Self> {
        let fragments = if manifest_only {
            Vec::new()
        } else {
            st.owned_fragments().map(|p| (p, st.versions[p], st.params[p].clone())).collect()
        };
        Arc::new(Self {
            fragments,
            manifest: bytes::Bytes::from(encode_final_manifest(st.global_step, &st.versions)),
        })
    }

    async fn send(&self, group: &Group) -> Result<()> {
        for (p, version, values) in &self.fragments {
            group
                .send_tensor_large(MSG_FINAL_FRAGMENT, &crate::resend::bcast_prefix(*p, *version), DTYPE_F32, values)
                .await?;
        }
        group.send_small(MSG_FINAL_MANIFEST, self.manifest.clone()).await
    }
}

type FinalSends = tokio::task::JoinSet<(Member, bool, Result<()>)>;

/// Send the final cut to `group` on its own task, after its
/// learner's stopped forwarder (`previous`) handed over its last fragment.
/// `first`: part of the live set at the final cut (the ACK wait starts once
/// all of those are in the writer queues).
fn spawn_final_send(
    sends: &mut FinalSends,
    send_members: &mut HashMap<tokio::task::Id, (Member, bool)>,
    cut: &Arc<FinalCut>,
    group: Arc<Group>,
    first: bool,
    previous: Option<tokio::task::JoinHandle<()>>,
) {
    let cut = cut.clone();
    let member = group.member;
    let handle = sends.spawn(async move {
        if let Some(previous) = previous {
            let _ = previous.await;
        }
        (member, first, cut.send(&group).await)
    });
    send_members.insert(handle.id(), (member, first));
}

/// What woke the finalization loop.
enum FinalWake {
    Sent(std::result::Result<(tokio::task::Id, (Member, bool, Result<()>)), tokio::task::JoinError>),
    Event(Option<Event>),
    Timer,
}

#[derive(Debug, Eq, PartialEq)]
enum FinalAckDisposition {
    Accepted,
    AlreadyAcknowledged,
    UnexpectedLearner,
    IneligibleGeneration,
    WrongStep,
}

fn record_final_ack(
    expected: &HashSet<u32>,
    eligible: &HashMap<u32, HashSet<Member>>,
    acknowledged: &mut HashMap<u32, Member>,
    member: Member,
    global_step: u64,
    expected_step: u64,
) -> FinalAckDisposition {
    let learner_id = member.learner_id;
    if !expected.contains(&learner_id) {
        return FinalAckDisposition::UnexpectedLearner;
    }
    if !eligible
        .get(&learner_id)
        .is_some_and(|members| members.contains(&member))
    {
        return FinalAckDisposition::IneligibleGeneration;
    }
    if global_step != expected_step {
        return FinalAckDisposition::WrongStep;
    }
    if acknowledged.contains_key(&learner_id) {
        return FinalAckDisposition::AlreadyAcknowledged;
    }
    acknowledged.insert(learner_id, member);
    FinalAckDisposition::Accepted
}

/// Hold the coordinator alive until every valid learner group that was live
/// at the final cut confirms it received and applied that exact cut. A target
/// that disconnects may reconnect within the bounded wait; learners already
/// abandoned before the cut are not members. SHUTDOWN is never sent as a
/// legacy escape hatch because that would let an old learner save a locally
/// blended artifact.
#[cfg(test)]
async fn finalize_learners(
    cfg: &Config,
    st: &GlobalState,
    events: &mut mpsc::Receiver<Event>,
    registry: &Registry,
    expected: &HashSet<u32>,
) -> Result<()> {
    finalize_learners_after(cfg, st, events, registry, expected, HashMap::new()).await
}

/// `finalize_learners` once the round loop stopped the forwarders
/// (`forwarders`: their tasks). Each learner's final cut goes out
/// on its own task, after that learner's forwarder handed over its last
/// fragment, so one slow downlink delays only its own learner: the others
/// get the cut at their link's pace and their ACKs, heartbeats and HELLOs
/// are served meanwhile. The ACK wait (`--final-ack-timeout-s` or the final
/// grace) starts once the cut is in the writer queues of every learner of
/// the live set, as it did when the scheduler sent them in turn.
/// `--inline-broadcast`: the scheduler sends each cut itself, in turn.
async fn finalize_learners_after(
    cfg: &Config,
    st: &GlobalState,
    events: &mut mpsc::Receiver<Event>,
    registry: &Registry,
    expected: &HashSet<u32>,
    mut forwarders: HashMap<Member, tokio::task::JoinHandle<()>>,
) -> Result<()> {
    if expected.is_empty() {
        bail!("cannot finalize: no live learner groups at the final cut");
    }
    // Dynamic membership: the final cut goes to every island that is (or
    // becomes) connected, the wait is bounded by the final grace window and
    // an island that left or never answered does not fail the run.
    let final_grace = cfg.membership.final_grace;
    let mut expected = expected.clone();
    let expected = &mut expected;
    let mut eligible: HashMap<u32, HashSet<Member>> = HashMap::new();
    let cut = FinalCut::new(st, cfg.final_cut_manifest_only);
    let inline = cfg.inline_broadcast;
    let mut sends = FinalSends::new();
    let mut send_members: HashMap<tokio::task::Id, (Member, bool)> = HashMap::new();
    let mut first_sends = 0usize;
    for group in current_groups(registry) {
        if expected.contains(&group.member.learner_id) {
            if !inline {
                // Eligible from the start: an ACK of this step needs the
                // manifest, the last frame its task queues.
                eligible.entry(group.member.learner_id).or_default().insert(group.member);
                let previous = forwarders.remove(&group.member);
                spawn_final_send(&mut sends, &mut send_members, &cut, group, true, previous);
                first_sends += 1;
                continue;
            }
            match cut.send(&group).await {
                Ok(()) => {
                    eligible
                        .entry(group.member.learner_id)
                        .or_default()
                        .insert(group.member);
                }
                Err(error) => {
                    warn!(
                        learner_id = group.member.learner_id,
                        generation = group.member.generation,
                        %error,
                        "final cut send failed; waiting for reconnect"
                    );
                }
            }
        }
    }
    if first_sends > 0 {
        info!(
            learners = first_sends,
            fragments = cut.fragments.len(),
            "final cut: each learner's send task started"
        );
    }

    let wait = final_grace.unwrap_or(Duration::from_secs(cfg.final_ack_timeout_s));
    let mut deadline = (first_sends == 0).then(|| Instant::now() + wait);
    let mut acknowledged: HashMap<u32, Member> = HashMap::new();
    // With dynamic membership, an island whose lease runs out during
    // finalization is absent: the final cut no longer waits for its ACK.
    let mut absence = FinalAbsence::new(cfg, expected, registry);
    while !absence.pending(expected, &acknowledged).is_empty() {
        let wake = [absence.next_deadline(registry), deadline].into_iter().flatten().min();
        let woke = tokio::select! {
            biased;
            joined = sends.join_next_with_id(), if !sends.is_empty() => FinalWake::Sent(joined.expect("join set is not empty")),
            event = events.recv() => FinalWake::Event(event),
            _ = sleep_until_opt(wake.map(tokio::time::Instant::from_std)) => FinalWake::Timer,
        };
        let event = match woke {
            FinalWake::Sent(joined) => {
                let (id, result) = match joined {
                    Ok((id, (_, _, result))) => (id, result),
                    Err(error) => (error.id(), Err(anyhow::anyhow!("final cut send task failed: {error}"))),
                };
                let Some((member, first)) = send_members.remove(&id) else { continue };
                if first {
                    first_sends -= 1;
                    if first_sends == 0 {
                        info!("final cut is in every learner's send queues; waiting for acknowledgements");
                        deadline = Some(Instant::now() + wait);
                    }
                }
                if let Err(error) = result {
                    if let Some(members) = eligible.get_mut(&member.learner_id) {
                        members.remove(&member);
                    }
                    warn!(
                        learner_id = member.learner_id,
                        generation = member.generation,
                        %error,
                        "final cut send failed; waiting for reconnect"
                    );
                }
                continue;
            }
            FinalWake::Event(event) => event.context("event channel closed during finalization")?,
            FinalWake::Timer if deadline.is_none_or(|deadline| Instant::now() < deadline) => {
                for learner_id in absence.drop_expired(registry, expected, Instant::now()) {
                    warn!(learner_id, "lease expired during finalization; final ACK no longer required");
                }
                if absence.pending(expected, &acknowledged).is_empty() && acknowledged.is_empty() {
                    bail!("cannot finalize: every learner's lease expired before it acknowledged the final cut");
                }
                continue;
            }
            FinalWake::Timer => {
                let mut missing: Vec<u32> = absence.pending(expected, &acknowledged).into_iter().collect();
                missing.sort_unstable();
                if final_grace.is_some() {
                    warn!(?missing, "final grace window ended; finishing without these islands");
                    let acked: Vec<u32> = acknowledged.keys().copied().collect();
                    append_pool_record(
                        cfg.event_tape.as_deref(),
                        "final_grace_expired",
                        cfg.syncer_epoch,
                        &format!(
                            "\"final_step\":{},\"acknowledged\":{},\"missing\":{}",
                            st.global_step,
                            json_ids(&acked),
                            json_ids(&missing)
                        ),
                    );
                    break;
                }
                bail!(
                    "finalization timed out after {}s waiting for learner acknowledgements: {:?}",
                    cfg.final_ack_timeout_s,
                    missing
                );
            }
        };
        absence.observe(registry, &event);
        match event {
            Event::Fatal { metric, message } => {
                append_strict_failure(cfg.event_tape.as_deref(), metric, &message);
                bail!("RL strict failure {metric}: {message}");
            }
            Event::FinalAck {
                member,
                global_step,
            } => {
                let learner_id = member.learner_id;
                match record_final_ack(
                    &*expected,
                    &eligible,
                    &mut acknowledged,
                    member,
                    global_step,
                    st.global_step,
                ) {
                    FinalAckDisposition::Accepted => info!(
                        learner_id,
                        generation = member.generation,
                        step = global_step,
                        remaining = expected.len() - acknowledged.len(),
                        "learner finalized authoritative parameters"
                    ),
                    FinalAckDisposition::AlreadyAcknowledged => {}
                    FinalAckDisposition::UnexpectedLearner => warn!(
                        learner_id,
                        generation = member.generation,
                        "final acknowledgement from unknown learner dropped"
                    ),
                    FinalAckDisposition::IneligibleGeneration => warn!(
                        learner_id,
                        generation = member.generation,
                        "final acknowledgement from generation not sent the frozen cut dropped"
                    ),
                    FinalAckDisposition::WrongStep => warn!(
                        learner_id,
                        generation = member.generation,
                        received = global_step,
                        expected = st.global_step,
                        "final acknowledgement for wrong manifest dropped"
                    ),
                }
            }
            Event::Hello { group } => {
                append_member_record(cfg.event_tape.as_deref(), "member_connected", group.member, "final");
                admit_recovering_outside_training(registry, &group, "finalization").await;
                let member = group.member;
                if final_grace.is_some() && is_current_member(registry, member) {
                    // A late (re-)JOIN still gets the final cut and may
                    // acknowledge it within the grace window.
                    expected.insert(member.learner_id);
                }
                if expected.contains(&member.learner_id)
                    && !acknowledged.contains_key(&member.learner_id)
                    && is_current_member(registry, member)
                {
                    if !inline {
                        eligible.entry(member.learner_id).or_default().insert(member);
                        spawn_final_send(&mut sends, &mut send_members, &cut, group, false, None);
                        continue;
                    }
                    match cut.send(&group).await {
                        Ok(()) => {
                            eligible
                                .entry(member.learner_id)
                                .or_default()
                                .insert(member);
                        }
                        Err(error) => {
                            warn!(
                                learner_id = member.learner_id,
                                generation = member.generation,
                                %error,
                                "final cut resend failed"
                            );
                        }
                    }
                } else {
                    warn!(
                        learner_id = member.learner_id,
                        generation = member.generation,
                        "unexpected or superseded learner during finalization"
                    );
                }
            }
            Event::Disconnected { member } => {
                registry.lock().unwrap().disconnect_handled(member);
                append_member_record(cfg.event_tape.as_deref(), "member_disconnected", member, "final");
                if final_grace.is_some()
                    && !acknowledged.contains_key(&member.learner_id)
                    && !current_groups(registry)
                        .iter()
                        .any(|group| group.member.learner_id == member.learner_id)
                {
                    // The island left: stop waiting for it unless it re-JOINs.
                    expected.remove(&member.learner_id);
                    info!(
                        learner_id = member.learner_id,
                        "island left during the final grace window"
                    );
                    continue;
                }
                warn!(
                    learner_id = member.learner_id,
                    generation = member.generation,
                    "learner disconnected during finalization; waiting for reconnect"
                );
            }
            Event::Push { .. }
            | Event::Heartbeat { .. }
            | Event::Leave { .. }
            | Event::Init { .. }
            | Event::InitDigest { .. }
            | Event::Recovery { .. }
            | Event::BudgetDone { .. } => {
                // The authoritative cut is frozen; late training traffic is
                // intentionally ignored while learners finalize.
            }
        }
    }

    let acknowledged_groups: Vec<Arc<Group>> = {
        let registry = registry.lock().unwrap();
        acknowledged
            .values()
            .filter_map(|member| registry.groups.get(member).cloned())
            .collect()
    };
    for group in acknowledged_groups {
        let _ = group.send_small(MSG_SHUTDOWN, bytes::Bytes::new()).await;
    }
    info!(
        learners = acknowledged.len(),
        absent = absence.dropped.len(),
        "all learners acknowledged final cut"
    );
    Ok(())
}

/// Which expected learners the final cut still waits for. With static
/// membership (or no lease) it waits for every expected learner until the
/// final ACK timeout, as before. With a membership lease, a learner is dropped
/// from the wait when its lease expires, or when it stays disconnected for one
/// lease without a new generation saying HELLO.
struct FinalAbsence {
    lease: Option<Duration>,
    disconnected_since: HashMap<u32, Instant>,
    dropped: HashSet<u32>,
}

impl FinalAbsence {
    fn new(cfg: &Config, expected: &HashSet<u32>, registry: &Registry) -> Self {
        let lease = if cfg.membership.is_static() { None } else { cfg.membership.lease };
        let mut disconnected_since = HashMap::new();
        if lease.is_some() {
            let now = Instant::now();
            let registry = registry.lock().unwrap();
            for id in expected.iter().filter(|id| !registry.current.contains_key(*id)) {
                disconnected_since.insert(*id, now);
            }
        }
        Self { lease, disconnected_since, dropped: HashSet::new() }
    }

    /// `expected` is the finalization's live set (a late JOIN adds to it).
    fn pending(&self, expected: &HashSet<u32>, acknowledged: &HashMap<u32, Member>) -> HashSet<u32> {
        expected
            .iter()
            .copied()
            .filter(|id| !acknowledged.contains_key(id) && !self.dropped.contains(id))
            .collect()
    }

    /// Renew leases on traffic and track disconnects of the current generation.
    fn observe(&mut self, registry: &Registry, event: &Event) {
        if self.lease.is_none() {
            return;
        }
        let now = Instant::now();
        match event {
            Event::Heartbeat { member, .. } | Event::Push { member, .. } | Event::FinalAck { member, .. } => {
                registry.lock().unwrap().membership.renew(*member, now);
            }
            Event::Hello { group } => {
                self.disconnected_since.remove(&group.member.learner_id);
            }
            Event::Disconnected { member } => {
                let current = registry.lock().unwrap().current.get(&member.learner_id).copied();
                if current.is_none() || current == Some(*member) {
                    self.disconnected_since.entry(member.learner_id).or_insert(now);
                }
            }
            _ => {}
        }
    }

    fn next_deadline(&self, registry: &Registry) -> Option<Instant> {
        let lease = self.lease?;
        let expiry = registry.lock().unwrap().membership.next_expiry();
        self.disconnected_since.values().map(|since| *since + lease).chain(expiry).min()
    }

    /// Drop every pending learner whose lease expired; returns them in id order.
    fn drop_expired(&mut self, registry: &Registry, expected: &HashSet<u32>, now: Instant) -> Vec<u32> {
        let Some(lease) = self.lease else { return Vec::new() };
        let mut gone: Vec<u32> = registry
            .lock()
            .unwrap()
            .expire_leases(now)
            .into_iter()
            .map(|(member, _)| member.learner_id)
            .collect();
        gone.extend(
            self.disconnected_since
                .iter()
                .filter(|(_, since)| now.saturating_duration_since(**since) >= lease)
                .map(|(id, _)| *id),
        );
        gone.retain(|id| expected.contains(id) && self.dropped.insert(*id));
        for id in &gone {
            self.disconnected_since.remove(id);
        }
        gone.sort_unstable();
        gone
    }
}

/// What a finished catch-up still owes its learner.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct CatchUpTail {
    /// HELLO path: record the catch-up and repull the learner's open rounds.
    rejoin: bool,
    /// Disconnect path: move the captured generation's unanswered slots to
    /// the already-current replacement.
    rebind: bool,
}

impl CatchUpTail {
    const REJOIN: Self = Self { rejoin: true, rebind: false };
    const REBIND: Self = Self { rejoin: false, rebind: true };
}

/// One rejoined learner's catch-up: the current value of every owned fragment.
struct CatchUp<G> {
    member: Member,
    group: G,
    remaining: std::collections::VecDeque<usize>,
    tail: CatchUpTail,
}

enum CatchUpStep<G> {
    /// Send this fragment's current value to the learner.
    Send(Member, G, usize),
    /// Every fragment went out (or the stream failed); run the tail.
    Done(CatchUp<G>),
}

/// Rejoin catch-ups owned by the scheduler.
///
/// A catch-up is the whole model (about 110 GB of f32 for a 27B model). The
/// scheduler sends one fragment per pass and then serves events and round
/// deadlines again, so a catch-up delays a grace or quorum deadline by at
/// most one fragment transfer instead of by the whole model (otherwise a
/// 300 s grace window could commit after 14 min). A learner does not join new
/// rounds before its catch-up is done: its pushes would be against stale
/// bases.
struct CatchUps<G> {
    queue: std::collections::VecDeque<CatchUp<G>>,
}

impl<G: Clone> CatchUps<G> {
    fn new() -> Self {
        Self { queue: std::collections::VecDeque::new() }
    }

    fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    fn holds(&self, member: Member) -> bool {
        self.queue.iter().any(|catch_up| catch_up.member == member)
    }

    /// Queue a catch-up; a second request for the same generation only adds
    /// its tail, because the fragments already sent are current.
    fn enqueue(
        &mut self,
        member: Member,
        group: G,
        fragments: impl IntoIterator<Item = usize>,
        tail: CatchUpTail,
    ) {
        if let Some(existing) = self.queue.iter_mut().find(|catch_up| catch_up.member == member) {
            existing.tail.rejoin |= tail.rejoin;
            existing.tail.rebind |= tail.rebind;
            return;
        }
        self.queue.push_back(CatchUp { member, group, remaining: fragments.into_iter().collect(), tail });
    }

    /// Remove catch-ups whose generation is no longer current.
    fn drop_superseded(&mut self, is_current: impl Fn(Member) -> bool) -> Vec<Member> {
        let mut dropped = Vec::new();
        self.queue.retain(|catch_up| {
            let keep = is_current(catch_up.member);
            if !keep {
                dropped.push(catch_up.member);
            }
            keep
        });
        dropped
    }

    /// Stop sending to `member` (its stream failed); the tail still runs.
    fn abandon(&mut self, member: Member) {
        if let Some(catch_up) = self.queue.iter_mut().find(|catch_up| catch_up.member == member) {
            catch_up.remaining.clear();
        }
    }

    /// The next step, round-robin over the queued learners.
    fn next_step(&mut self) -> Option<CatchUpStep<G>> {
        let mut catch_up = self.queue.pop_front()?;
        match catch_up.remaining.pop_front() {
            Some(p) => {
                let step = CatchUpStep::Send(catch_up.member, catch_up.group.clone(), p);
                self.queue.push_back(catch_up);
                Some(step)
            }
            None => Some(CatchUpStep::Done(catch_up)),
        }
    }
}

/// How often the scheduler checks background resends while any is active.
const RESEND_CHECK_INTERVAL: Duration = Duration::from_millis(100);
/// How often the scheduler looks for a stop signal while it waits.
const SHUTDOWN_CHECK_INTERVAL: Duration = Duration::from_millis(200);
/// At the end of the round loop, wait this long for a forwarder to hand
/// over the fragment it is sending before it is aborted.
const RESEND_STOP_WAIT: Duration = Duration::from_secs(30);

/// One learner connection whose catch-up or recovery replay a
/// forwarder task sends (`resend.rs`). Publications offer it every newer
/// version (no await) instead of sending to it inline. The
/// versions owed at the start are targets; the tail runs once they are
/// handed over, and the forwarder then keeps sending newer versions until
/// nothing is pending.
struct ResendConn {
    group: Arc<Group>,
    dtype: u8,
    /// A bf16-downlink session. The learner may have skipped
    /// deltas, so every version goes out as a FULL with the shared anchor
    /// (`ResendState::full_headers`), never as a delta.
    downlink: bool,
    state: Mutex<ResendState>,
    notify: tokio::sync::Notify,
    stop: tokio::sync::watch::Sender<bool>,
}

/// The FULL header of a version a forwarder sends on a
/// bf16-downlink session.
#[derive(Clone, Debug)]
enum FullHeader {
    /// `downlink::PREFIX_LEN` bytes, as `DownlinkAnchors::resend` (or
    /// `anchored_full`) encoded them.
    Encoded(Vec<u8>),
    /// No anchor at this version: the values are the exact params, and the
    /// forwarder hashes them for the header (`downlink::exact_full_prefix`)
    /// off the scheduler.
    Exact,
}

/// One frame a forwarder sends before its pending map, exactly as
/// queued: the initial cut must reach a learner at version 0 (a learner
/// outside a pool refuses any other version and any second copy).
struct ExactFrame {
    p: usize,
    version: u64,
    values: Arc<Vec<f32>>,
    header: Option<FullHeader>,
}

#[derive(Default)]
struct ResendState {
    pending: crate::resend::Pending,
    /// Frames sent first, in order, never coalesced.
    prelude: std::collections::VecDeque<ExactFrame>,
    /// A fragment was popped and is not yet in the writer queues.
    in_flight: bool,
    /// That fragment met a target when it was popped.
    target_in_flight: bool,
    /// bf16-downlink sessions: the FULL header of the pending version of
    /// each fragment, as encoded when it was offered.
    full_headers: HashMap<usize, (u64, FullHeader)>,
    /// The forwarder ended (stopped, or its stream failed: `error`).
    ended: bool,
    error: Option<String>,
    sent: u64,
    bytes: u64,
}

impl ResendConn {
    fn new(st: &GlobalState, group: Arc<Group>) -> (Arc<Self>, tokio::sync::watch::Receiver<bool>) {
        let (stop, stop_rx) = tokio::sync::watch::channel(false);
        let conn = Arc::new(ResendConn {
            group,
            dtype: bulk_dtype(st.wire_dtype),
            downlink: st.downlink.is_some(),
            state: Mutex::new(ResendState {
                pending: crate::resend::Pending::new(st.params.len()),
                ..ResendState::default()
            }),
            notify: tokio::sync::Notify::new(),
            stop,
        });
        (conn, stop_rx)
    }

    fn offer(&self, p: usize, version: u64, values: Arc<Vec<f32>>) {
        let queued = {
            let mut state = self.state.lock().unwrap();
            !state.ended && state.pending.offer(p, version, values)
        };
        if queued {
            self.notify.notify_one();
        }
    }

    /// Offer `values` of `version` under a downlink FULL header (also
    /// `FullHeader::Exact`). Returns true when queued.
    fn offer_full_locked(state: &mut ResendState, p: usize, version: u64, values: Arc<Vec<f32>>, header: FullHeader) -> bool {
        let queued = !state.ended && state.pending.offer(p, version, values);
        if queued {
            state.full_headers.insert(p, (version, header));
        }
        queued
    }

    /// Offer a newly published version: the f32 masters, or on a
    /// bf16-downlink session the FULL that carries the shared anchor (`full`, from `DownlinkAnchors::resend` at this version).
    fn offer_published(&self, p: usize, version: u64, params: &Arc<Vec<f32>>, full: Option<&crate::downlink::EncodedBcast>) {
        let Some(full) = full.filter(|_| self.downlink) else {
            return self.offer(p, version, params.clone());
        };
        let queued = {
            let mut state = self.state.lock().unwrap();
            Self::offer_full_locked(&mut state, p, version, full.values.clone(), FullHeader::Encoded(full.prefix.clone()))
        };
        if queued {
            self.notify.notify_one();
        }
    }

    /// Send this frame before anything pending, exactly as given
    /// (the initial cut; `header`: its downlink FULL header).
    fn queue_exact(&self, frame: ExactFrame) {
        {
            let mut state = self.state.lock().unwrap();
            if state.ended {
                return;
            }
            state.prelude.push_back(frame);
        }
        self.notify.notify_one();
    }

    /// Offer the current value of each fragment in `fragments` and make every
    /// pending entry a target. Returns (offered fragments, their bytes).
    /// On a bf16-downlink session each one is a FULL with the
    /// shared anchor (or the exact params, hashed by the forwarder), so a
    /// catch-up of such a session goes out on the forwarder too.
    fn owe(&self, st: &GlobalState, fragments: impl IntoIterator<Item = usize>) -> (usize, usize) {
        let fragments: Vec<usize> = fragments.into_iter().filter(|p| *p < st.params.len()).collect();
        let fulls: Vec<Option<crate::downlink::EncodedBcast>> = match st.downlink.as_ref().filter(|_| self.downlink) {
            Some(anchors) => {
                let anchors = anchors.lock().unwrap();
                fragments.iter().map(|p| anchors.anchored_full(*p, st.versions[*p])).collect()
            }
            None => fragments.iter().map(|_| None).collect(),
        };
        let (mut count, mut bytes) = (0usize, 0usize);
        {
            let mut state = self.state.lock().unwrap();
            for (p, full) in fragments.into_iter().zip(fulls) {
                let version = st.versions[p];
                let (queued, dtype) = if !self.downlink {
                    (state.pending.offer(p, version, st.params[p].clone()), self.dtype)
                } else {
                    let (values, header) = match full {
                        Some(full) => (full.values, FullHeader::Encoded(full.prefix)),
                        None => (st.params[p].clone(), FullHeader::Exact),
                    };
                    (Self::offer_full_locked(&mut state, p, version, values, header), DTYPE_F32)
                };
                if queued {
                    count += 1;
                    bytes += tensor_nbytes(dtype, st.params[p].len()).unwrap_or(0);
                }
            }
            state.pending.require_pending();
        }
        self.notify.notify_one();
        (count, bytes)
    }

    /// Make the versions still pending targets, so they go out before any
    /// later publication (the recovery tail names them in RECOVERY_DONE).
    fn owe_pending(&self) {
        self.state.lock().unwrap().pending.require_pending();
    }

    /// Every target is in the writer queues, or the forwarder ended.
    fn caught_up(&self) -> bool {
        let state = self.state.lock().unwrap();
        state.ended || (state.pending.unmet() == 0 && !state.target_in_flight)
    }

    /// Every offered version is in the writer queues, or the forwarder ended.
    fn drained(&self) -> bool {
        let state = self.state.lock().unwrap();
        state.ended || (state.prelude.is_empty() && state.pending.is_empty() && !state.in_flight)
    }

    fn ended(&self) -> bool {
        self.state.lock().unwrap().ended
    }

    /// `current` with each fragment that still has a newer version pending
    /// lowered to the version already handed over (0: none): what the
    /// learner is sure to receive before anything else this forwarder sends.
    fn handed_over(&self, current: &[u64]) -> Vec<u64> {
        let state = self.state.lock().unwrap();
        let mut versions = current.to_vec();
        for (p, version) in versions.iter_mut().enumerate() {
            if state.pending.is_pending(p) {
                *version = state.pending.sent(p).unwrap_or(0);
            }
        }
        versions
    }
}

/// Send the pending fragment versions of one learner at its link's pace.
/// A stop takes effect between fragments.
async fn resend_forwarder(conn: Arc<ResendConn>, mut stop: tokio::sync::watch::Receiver<bool>) {
    loop {
        if *stop.borrow_and_update() {
            break;
        }
        let next = {
            let mut state = conn.state.lock().unwrap();
            if let Some(frame) = state.prelude.pop_front() {
                // An exact frame (the initial cut) goes first.
                state.pending.mark_sent(frame.p, frame.version);
                state.in_flight = true;
                state.target_in_flight = false;
                let header = conn.downlink.then_some(frame.header);
                Some(((frame.p, frame.version, frame.values), header))
            } else {
                let unmet = state.pending.unmet();
                let next = state.pending.pop();
                state.in_flight = next.is_some();
                state.target_in_flight = state.pending.unmet() < unmet;
                // The FULL header offered with this version.
                let header = match &next {
                    Some((p, version, _)) if conn.downlink => {
                        Some(state.full_headers.remove(p).filter(|(offered, _)| offered == version).map(|(_, h)| h))
                    }
                    _ => None,
                };
                next.map(|next| (next, header))
            }
        };
        let Some(((p, version, values), header)) = next else {
            tokio::select! {
                _ = conn.notify.notified() => {}
                _ = stop.changed() => {}
            }
            continue;
        };
        let (prefix, dtype) = match header {
            None => (crate::resend::bcast_prefix(p, version).to_vec(), conn.dtype),
            Some(Some(FullHeader::Encoded(header))) => (header, DTYPE_F32),
            Some(Some(FullHeader::Exact)) => {
                // Hash the exact values here, not on the scheduler.
                let hashed = values.clone();
                match tokio::task::spawn_blocking(move || crate::downlink::exact_full_prefix(p, version, &hashed)).await {
                    Ok(header) => (header, DTYPE_F32),
                    Err(error) => {
                        let mut state = conn.state.lock().unwrap();
                        state.error = Some(format!("fragment {p} version {version}: FULL header task failed: {error}"));
                        break;
                    }
                }
            }
            Some(None) => {
                // A delta session needs the anchor's FULL; never send a
                // frame the learner cannot decode.
                let mut state = conn.state.lock().unwrap();
                state.error = Some(format!("fragment {p} version {version} has no downlink FULL header"));
                break;
            }
        };
        let result = conn
            .group
            .send_tensor_large(MSG_BCAST_FRAGMENT, &prefix, dtype, &values)
            .await;
        let bytes = tensor_nbytes(dtype, values.len()).unwrap_or(0) as u64;
        drop(values);
        let mut state = conn.state.lock().unwrap();
        state.in_flight = false;
        state.target_in_flight = false;
        match result {
            Ok(()) => {
                state.sent += 1;
                state.bytes += bytes;
            }
            Err(error) => {
                state.error = Some(format!("{error:#}"));
                break;
            }
        }
    }
    let mut state = conn.state.lock().unwrap();
    state.in_flight = false;
    state.target_in_flight = false;
    state.ended = true;
}

/// What a caught-up background resend still owes its learner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResendTail {
    /// Rejoin catch-up: the same tail as an inline `CatchUps` entry.
    CatchUp(CatchUpTail),
    /// Recovery replay: promote, record and RECOVERY_DONE.
    Recovery { replayed: usize },
}

struct BulkResend {
    member: Member,
    group: Arc<Group>,
    conn: Arc<ResendConn>,
    task: tokio::task::JoinHandle<()>,
    /// The tail still owed; None once it ran (the forwarder then sends the
    /// versions published meanwhile until nothing is pending).
    tail: Option<ResendTail>,
    started: Instant,
    fragments: usize,
    /// Started by `spill` (a slow downlink), not by a resend.
    spilled: bool,
}

/// The tail of a background resend whose targets are handed over.
enum DueTail {
    /// `floor`: the versions handed over, recorded as the learner's catch-up
    /// versions (`finish_catch_up`).
    CatchUp { group: Arc<Group>, tail: CatchUpTail, floor: Vec<u64> },
    Recovery { group: Arc<Group>, replayed: usize },
}

/// The background resends owned by the scheduler. Like `CatchUps`, a
/// learner being resent joins no new round until its tail ran.
struct BulkResends {
    entries: Vec<BulkResend>,
    /// (learner, fragment) pairs already warned about a fragment
    /// that never fits the learner's writer queues.
    never_fits_warned: HashSet<(u32, usize)>,
}

impl BulkResends {
    fn new() -> Self {
        Self { entries: Vec::new(), never_fits_warned: HashSet::new() }
    }

    /// A frame of `chunks` CHUNK envelopes that did not
    /// fit `group`'s writer queues. When it never can (a stream would get
    /// more chunks than its queue holds: fragment > streams x 512 MiB), say
    /// so once per learner and fragment; every broadcast of that fragment then
    /// goes through the learner's forwarder (correct, but on a bf16-downlink
    /// session as a FULL).
    fn note_unfit(&mut self, group: &Group, p: usize, chunks: usize) {
        if group.queue_room(chunks) != QueueRoom::Never
            || !self.never_fits_warned.insert((group.member.learner_id, p))
        {
            return;
        }
        let streams = group.chunk_stream_count();
        warn!(
            learner_id = group.member.learner_id,
            fragment = p,
            chunks,
            streams,
            queue_chunks = WRITER_QUEUE,
            "fragment never fits the learner's send queues (more chunks per stream than a queue holds); \
             its broadcasts always go through a forwarder (more data streams or smaller fragments avoid this)"
        );
    }

    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The learner still owes a tail (it joins no new round meanwhile).
    fn holds(&self, member: Member) -> bool {
        self.entries.iter().any(|entry| entry.member == member && entry.tail.is_some())
    }

    /// Offer the current value of every fragment in `fragments` to a new
    /// forwarder of `member` (the pending publication must be durable); those
    /// versions are its targets. A second catch-up for the same generation
    /// offers its fragments too, makes every version still pending a target
    /// and adds its tail (or owes that tail again when the first one ran).
    fn start(
        &mut self,
        registry: &Registry,
        st: &GlobalState,
        member: Member,
        group: Arc<Group>,
        fragments: impl IntoIterator<Item = usize>,
        tail: ResendTail,
    ) {
        if let Some(entry) = self.entries.iter_mut().find(|entry| entry.member == member) {
            let ResendTail::CatchUp(more) = tail else { return };
            match &mut entry.tail {
                Some(ResendTail::CatchUp(existing)) => {
                    existing.rejoin |= more.rejoin;
                    existing.rebind |= more.rebind;
                }
                Some(ResendTail::Recovery { .. }) => return,
                None => entry.tail = Some(tail),
            }
            entry.conn.owe(st, fragments);
            return;
        }
        let (conn, stop_rx) = ResendConn::new(st, group.clone());
        let (count, bytes) = conn.owe(st, fragments);
        registry.lock().unwrap().resends.insert(member, conn.clone());
        let task = tokio::spawn(resend_forwarder(conn.clone(), stop_rx));
        info!(
            learner_id = member.learner_id,
            generation = member.generation,
            fragments = count,
            bytes,
            kind = ?tail,
            "background resend started"
        );
        self.entries.push(BulkResend {
            member,
            group,
            conn,
            task,
            tail: Some(tail),
            started: Instant::now(),
            fragments: count,
            spilled: false,
        });
    }

    /// The writer queues of `group`'s learner cannot take the
    /// broadcast of fragment `p` now (a slow downlink). Hand the learner to a
    /// forwarder that sends this version, and the versions published after
    /// it, at the pace of its link (newest version per fragment wins), while
    /// the scheduler keeps merging and sending PULLs. The entry has no tail:
    /// the learner keeps joining rounds (it answers a PULL once it holds the
    /// round's base). Once nothing is pending, `take_due` removes it and
    /// publications go inline again, so the learner never has two senders.
    /// `full`: on a bf16-downlink session, the FULL with the shared anchor
    /// at this version (`DownlinkAnchors::resend`).
    fn spill(
        &mut self,
        registry: &Registry,
        st: &GlobalState,
        group: Arc<Group>,
        p: usize,
        full: Option<&crate::downlink::EncodedBcast>,
    ) {
        let member = group.member;
        if let Some(entry) = self.entries.iter().find(|entry| entry.member == member) {
            // publish_round offers to every forwarder before it sends inline,
            // so this is not reached; offering keeps the one-sender rule.
            entry.conn.offer_published(p, st.versions[p], &st.params[p], full);
            return;
        }
        let (conn, stop_rx) = ResendConn::new(st, group.clone());
        conn.offer_published(p, st.versions[p], &st.params[p], full);
        registry.lock().unwrap().resends.insert(member, conn.clone());
        let task = tokio::spawn(resend_forwarder(conn.clone(), stop_rx));
        info!(
            learner_id = member.learner_id,
            generation = member.generation,
            fragment = p,
            version = st.versions[p],
            downlink_full = full.is_some(),
            "slow downlink: the learner's send queues are full; its broadcasts go to a forwarder"
        );
        self.entries.push(BulkResend {
            member,
            group,
            conn,
            task,
            tail: None,
            started: Instant::now(),
            fragments: 1,
            spilled: true,
        });
    }

    /// The writer queues of `group`'s learner cannot take its
    /// initial cut now. Hand the learner to a forwarder that sends this frame
    /// and the rest of the initial cut (`queue_initial`) in order and
    /// exactly, then the versions published after them (newest wins), at
    /// the pace of its link, while the scheduler starts the rounds. No tail:
    /// as before, the learner takes part in rounds and answers PULLs once its
    /// initial cut is in.
    fn spill_initial(&mut self, registry: &Registry, st: &GlobalState, group: Arc<Group>, frame: ExactFrame) {
        let member = group.member;
        if let Some(entry) = self.entries.iter().find(|entry| entry.member == member) {
            entry.conn.queue_exact(frame);
            return;
        }
        let (p, version) = (frame.p, frame.version);
        let (conn, stop_rx) = ResendConn::new(st, group.clone());
        conn.queue_exact(frame);
        registry.lock().unwrap().resends.insert(member, conn.clone());
        let task = tokio::spawn(resend_forwarder(conn.clone(), stop_rx));
        info!(
            learner_id = member.learner_id,
            generation = member.generation,
            fragment = p,
            version,
            "initial cut: the learner's send queues are full; a forwarder sends the rest of it"
        );
        self.entries.push(BulkResend {
            member,
            group,
            conn,
            task,
            tail: None,
            started: Instant::now(),
            fragments: 1,
            spilled: true,
        });
    }

    /// Queue an initial-cut frame on the learner's forwarder (one
    /// sender per learner). `Err(frame)`: the learner has no forwarder.
    fn queue_initial(&mut self, member: Member, frame: ExactFrame) -> Result<(), ExactFrame> {
        match self.entries.iter_mut().find(|entry| entry.member == member) {
            Some(entry) => {
                entry.fragments += 1;
                entry.conn.queue_exact(frame);
                Ok(())
            }
            None => Err(frame),
        }
    }

    /// Stop and drop the resends whose learner is no longer the generation
    /// they were started for (no tail runs); returns those learners. Before
    /// its tail a recovery replay belongs to the recovering generation;
    /// otherwise a resend belongs to the current one.
    fn drop_superseded(&mut self, registry: &Registry) -> Vec<Member> {
        let mut dropped = Vec::new();
        {
            let mut registry = registry.lock().unwrap();
            self.entries.retain(|entry| {
                let keep = match entry.tail {
                    Some(ResendTail::Recovery { .. }) => registry.is_recovering(entry.member),
                    _ => registry.current.get(&entry.member.learner_id) == Some(&entry.member),
                };
                if !keep {
                    let _ = entry.conn.stop.send(true);
                    registry.resends.remove(&entry.member);
                    dropped.push(entry.member);
                }
                keep
            });
        }
        dropped
    }

    /// Take the tails whose targets are handed over (oldest resend first),
    /// and remove the resends with nothing pending after their tail (their
    /// learners get publications inline again).
    fn take_due(&mut self, registry: &Registry, st: &GlobalState) -> Vec<DueTail> {
        let mut due = Vec::new();
        let largest = if self.entries.is_empty() { 0 } else { largest_bcast_chunks(st) };
        let mut registry = registry.lock().unwrap();
        let mut i = 0;
        while i < self.entries.len() {
            let entry = &mut self.entries[i];
            if let Some(tail) = entry.tail {
                if !entry.conn.caught_up() {
                    i += 1;
                    continue;
                }
                entry.tail = None;
                let group = entry.group.clone();
                due.push(match tail {
                    ResendTail::CatchUp(tail) => {
                        DueTail::CatchUp { group, tail, floor: entry.conn.handed_over(&st.versions) }
                    }
                    ResendTail::Recovery { replayed } => {
                        // RECOVERY_DONE names the current versions: send the
                        // ones still pending before any later publication.
                        entry.conn.owe_pending();
                        DueTail::Recovery { group, replayed }
                    }
                });
                let state = entry.conn.state.lock().unwrap();
                match &state.error {
                    None => info!(
                        learner_id = entry.member.learner_id,
                        generation = entry.member.generation,
                        fragments = entry.fragments,
                        sent = state.sent,
                        bytes = state.bytes,
                        pending = state.pending.len(),
                        seconds = entry.started.elapsed().as_secs_f64(),
                        "background resend caught up; its tail runs"
                    ),
                    Some(error) => warn!(
                        learner_id = entry.member.learner_id,
                        generation = entry.member.generation,
                        sent = state.sent,
                        %error,
                        "background resend ended early; its tail still runs"
                    ),
                }
                drop(state);
            }
            // A forwarder that handed everything over
            // may still leave its learner's writer queues full; going inline
            // then would only spill the next broadcast again. It stays until
            // the queues could take the largest broadcast (or are empty, when
            // that never fits).
            if !entry.conn.drained() || (!entry.conn.ended() && !entry.group.queue_settled(largest)) {
                i += 1;
                continue;
            }
            let entry = self.entries.remove(i);
            registry.resends.remove(&entry.member);
            let _ = entry.conn.stop.send(true);
            let state = entry.conn.state.lock().unwrap();
            match (&state.error, entry.spilled) {
                (None, false) => info!(
                    learner_id = entry.member.learner_id,
                    generation = entry.member.generation,
                    fragments = entry.fragments,
                    sent = state.sent,
                    bytes = state.bytes,
                    coalesced = state.pending.coalesced,
                    seconds = entry.started.elapsed().as_secs_f64(),
                    "background resend drained"
                ),
                (None, true) => info!(
                    learner_id = entry.member.learner_id,
                    generation = entry.member.generation,
                    sent = state.sent,
                    bytes = state.bytes,
                    coalesced = state.pending.coalesced,
                    seconds = entry.started.elapsed().as_secs_f64(),
                    "slow downlink drained; broadcasts go inline again"
                ),
                (Some(error), true) => warn!(
                    learner_id = entry.member.learner_id,
                    generation = entry.member.generation,
                    sent = state.sent,
                    %error,
                    "slow downlink forwarder ended early"
                ),
                (Some(_), false) => {}
            }
        }
        due
    }

    /// End of the round loop: tell every forwarder to stop after
    /// the fragment it is sending, without waiting. The final cut of each
    /// learner waits for its forwarder's task first (one sender per learner,
    /// no half-sent message), on that learner's own send task.
    fn stop(&mut self, registry: &Registry) -> HashMap<Member, tokio::task::JoinHandle<()>> {
        let entries = std::mem::take(&mut self.entries);
        let mut registry = registry.lock().unwrap();
        entries
            .into_iter()
            .map(|entry| {
                registry.resends.remove(&entry.member);
                let _ = entry.conn.stop.send(true);
                (entry.member, entry.task)
            })
            .collect()
    }

    /// End of the round loop: every forwarder hands over the fragment it is
    /// sending (bounded by `RESEND_STOP_WAIT`, then aborted) and stops.
    async fn stop_all(&mut self, registry: &Registry) {
        let forwarders = self.stop(registry);
        wait_forwarders(forwarders).await;
    }
}

/// Wait for stopped forwarders to hand over the fragment each is sending
/// (bounded by `RESEND_STOP_WAIT`, then aborted).
async fn wait_forwarders(forwarders: HashMap<Member, tokio::task::JoinHandle<()>>) {
    let deadline = tokio::time::Instant::now() + RESEND_STOP_WAIT;
    let mut forwarders: Vec<_> = forwarders.into_iter().collect();
    forwarders.sort_unstable_by_key(|(member, _)| *member);
    for (member, mut task) in forwarders {
        if tokio::time::timeout_at(deadline, &mut task).await.is_err() {
            warn!(
                learner_id = member.learner_id,
                generation = member.generation,
                "background resend still sending at the end of training; aborted"
            );
            task.abort();
        }
    }
}

/// Tail of a finished rejoin catch-up (inline `CatchUps` or background
/// resend). `floor`: the fragment versions the learner was caught up to; a
/// re-JOINed learner's push on an older base is fenced. The inline path
/// passes the current versions (every one is in the writer queues); a
/// background resend passes the versions its forwarder has handed over,
/// which are older for fragments republished since. False when
/// the budget cutoff was established.
#[allow(clippy::too_many_arguments)]
async fn finish_catch_up(
    cfg: &Config,
    st: &GlobalState,
    registry: &Registry,
    group: &Arc<Group>,
    tail: CatchUpTail,
    floor: &[u64],
    dynamic: bool,
    inflight: &mut [Round],
    fixed_roster: bool,
    budget_cutoff: &BudgetCutoff,
) -> bool {
    if tail.rejoin {
        registry
            .lock()
            .unwrap()
            .membership
            .record_catch_up(group.member, floor);
        if dynamic {
            append_pool_record(
                cfg.event_tape.as_deref(),
                "pool_join",
                cfg.syncer_epoch,
                &format!(
                    "\"island_id\":{},\"generation\":{},\"catch_up\":true,\"base_version\":{}",
                    group.member.learner_id, group.member.generation, st.global_step
                ),
            );
            write_pool_status(cfg, registry, st.global_step, "running");
        }
        if !repull_rounds_for(cfg, st, group, registry, inflight, floor, fixed_roster, budget_cutoff).await {
            return false;
        }
    }
    if tail.rebind {
        let repulls = rebind_current_unanswered_rounds(registry, inflight, group.member);
        for repull in repulls {
            if !send_small_until_cutoff(group, MSG_PULL_REQ, repull.pull, budget_cutoff).await {
                return false;
            }
            info!(
                learner_id = group.member.learner_id,
                old_generation = repull.old_generation,
                generation = group.member.generation,
                step = repull.t,
                fragment = repull.p,
                attempt = repull.attempt,
                base_version = repull.base_version,
                "rebound outstanding pull after captured generation disconnected"
            );
        }
    }
    true
}

/// Tail of a recovery replay whose fragments went out (inline or in the
/// background): promote the island, record the recovery, send RECOVERY_DONE
/// with the current versions, write the pool record and repull its rounds.
/// False when the budget cutoff was established.
#[allow(clippy::too_many_arguments)]
async fn finish_recovery_replay(
    cfg: &Config,
    st: &GlobalState,
    registry: &Registry,
    recovery: &mut PeerRecovery,
    group: &Arc<Group>,
    replayed: usize,
    dynamic: bool,
    inflight: &mut [Round],
    fixed_roster: bool,
    budget_cutoff: &BudgetCutoff,
) -> bool {
    let member = group.member;
    let promoted = {
        let mut registry = registry.lock().unwrap();
        let promoted = registry.promote_recovered(member);
        if promoted {
            registry.membership.record_catch_up(member, &st.versions);
        }
        promoted
    };
    let Some((record, done)) = recovery.finish(member, st.global_step, &st.versions, replayed, Instant::now()) else {
        return true;
    };
    if !promoted {
        return true;
    }
    append_recovery_record(cfg.event_tape.as_deref(), &record);
    if record.missed {
        warn!(learner_id = member.learner_id, steps = record.steps, bound = ?record.bound_steps, "peer recovery missed its bound");
    } else {
        info!(learner_id = member.learner_id, steps = record.steps, path = ?record.source, "peer recovery done");
    }
    send_recovery(registry, vec![done]).await;
    if dynamic {
        // The pool took the island back with recovered state; its
        // pushes are fenced at the versions it now holds.
        append_pool_record(
            cfg.event_tape.as_deref(),
            "pool_join",
            cfg.syncer_epoch,
            &format!(
                "\"island_id\":{},\"generation\":{},\"catch_up\":true,\"recovered\":true,\"base_version\":{}",
                member.learner_id, member.generation, st.global_step
            ),
        );
        write_pool_status(cfg, registry, st.global_step, "running");
    }
    repull_rounds_for(cfg, st, group, registry, inflight, &st.versions, fixed_roster, budget_cutoff).await
}

async fn broadcast_updated_fragment(st: &GlobalState, registry: &Registry, p: usize) -> Result<()> {
    let dtype = bulk_dtype(st.wire_dtype);
    for group in current_groups(registry) {
        match send_fragment(st, &group, p, MSG_BCAST_FRAGMENT, dtype).await {
            Ok(()) => {}
            Err(error) if error.downcast_ref::<OutboundStreamClosed>().is_some() => warn!(
                learner_id = group.member.learner_id,
                generation = group.member.generation,
                fragment = p,
                %error,
                "updated fragment broadcast skipped for closed learner stream"
            ),
            Err(error) => {
                return Err(error.context(format!("cannot broadcast updated fragment {p}")));
            }
        }
    }
    Ok(())
}

// The final cut now sends through `FinalCut`; only the (dead
// outside tests) `broadcast_updated_fragment` still uses this.
#[cfg_attr(not(test), allow(dead_code))]
async fn send_fragment(
    st: &GlobalState,
    group: &Arc<Group>,
    p: usize,
    msg_type: u8,
    dtype: u8,
) -> Result<()> {
    if let Some(encoded) = recovery_bcast(st, p, msg_type) {
        return group
            .send_tensor_large(msg_type, &encoded.prefix, encoded.dtype, &encoded.values)
            .await;
    }
    let mut prefix = [0u8; 12];
    prefix[..4].copy_from_slice(&(p as u32).to_le_bytes());
    prefix[4..].copy_from_slice(&st.versions[p].to_le_bytes());
    group
        .send_tensor_large(msg_type, &prefix, dtype, &st.params[p])
        .await
}

/// The per-island contribution tracker of the pool whose event tape is
/// `tape` (warn only, `crate::contribution`). Keyed by the tape so the shards
/// of one process and parallel tests keep apart.
fn with_contribution<R>(tape: &std::path::Path, f: impl FnOnce(&mut crate::contribution::ContributionTracker) -> R) -> R {
    use std::sync::OnceLock;
    static TRACKERS: OnceLock<Mutex<HashMap<std::path::PathBuf, crate::contribution::ContributionTracker>>> =
        OnceLock::new();
    let mut trackers = TRACKERS.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap();
    let tracker = trackers.entry(tape.to_path_buf()).or_insert_with(|| {
        let (cfg, error) = crate::contribution::AlertConfig::from_env();
        if let Some(error) = error {
            warn!("{error}; using the defaults");
        }
        crate::contribution::ContributionTracker::new(cfg)
    });
    f(tracker)
}

/// A refused push of an island pool member, for its contribution figures.
fn note_contribution_rejected(cfg: &Config, learner_id: u32, reason: &str) {
    if let Some(tape) = cfg.event_tape.as_deref() {
        with_contribution(tape, |t| t.note_rejected(learner_id, reason));
    }
}

/// One merged pool round for the contribution figures; an island whose
/// window shows no contribution (or mostly refused pushes) gets a warning and
/// an `island_low_contribution` pool record. Never changes the merge.
fn note_contribution_round(cfg: &Config, round: &Round, ordered_pushes: &[(&Member, &Push)], weights: &[f64]) {
    let Some(tape) = cfg.event_tape.as_deref() else {
        return;
    };
    let expected: Vec<u32> = round.expected_members.iter().map(|m| m.learner_id).collect();
    let merged: Vec<(u32, f64)> =
        ordered_pushes.iter().zip(weights).map(|((member, _), w)| (member.learner_id, *w)).collect();
    let (alert_cfg, alerts) = with_contribution(tape, |t| (t.cfg, t.note_round(&expected, &merged)));
    for figures in alerts {
        warn!(
            learner_id = figures.island_id,
            window = figures.rounds,
            contributed_rounds = figures.contributed_rounds,
            rejected_pushes = figures.rejected_pushes,
            reject_share = figures.reject_share,
            "island contributes little or nothing to the merge (its pushes are refused or weightless) while it still holds its lease and capacity"
        );
        append_pool_record(Some(tape), "island_low_contribution", cfg.syncer_epoch, &figures.alert_fields(&alert_cfg));
    }
}

/// One JSONL record per merge: the event tape.
/// One island-pool record on the event tape: `{"kind":..,"syncer_epoch":..,
/// <fields>,"time_unix":..}`. Written only with dynamic membership; the
/// kinds (`pool_join`, `pool_leave`, `delta_carried_over`, `delta_rejected`,
/// `outer_step`, `final_grace_expired`) are what the merge-metrics folder
/// and the launcher's pool reader consume.
fn append_pool_record(path: Option<&std::path::Path>, kind: &str, syncer_epoch: u64, fields: &str) {
    use std::io::Write;

    let Some(path) = path else {
        return;
    };
    let sep = if fields.is_empty() { "" } else { "," };
    let line = format!(
        "{{\"kind\":\"{kind}\",\"syncer_epoch\":{syncer_epoch}{sep}{fields},\"time_unix\":{:?}}}\n",
        unix_now()
    );
    let result = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut file| file.write_all(line.as_bytes()));
    if let Err(error) = result {
        warn!("event tape write failed: {error}");
    }
}

/// One syncer record keyed by `kind` (`syncer_config`, `round_open`,
/// `round_attempt_timeout`, `member_connected`, `member_disconnected`):
/// `{"kind":..,<fields>,"time_unix":..}`. Written on every tape, static or
/// dynamic membership. Like the pool records it has no `step` key, so a
/// reader that takes every `step` record for a merge skips it.
fn append_syncer_record(path: Option<&std::path::Path>, kind: &str, fields: &str) {
    use std::io::Write;

    let Some(path) = path else {
        return;
    };
    let line = format!(
        "{{\"kind\":\"{kind}\",{fields},\"time_unix\":{:?}}}\n",
        unix_now()
    );
    let result = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut file| file.write_all(line.as_bytes()));
    if let Err(error) = result {
        warn!("event tape write failed: {error}");
    }
}

/// `member_connected` / `member_disconnected`: the coordinator handled the
/// HELLO or the closed control connection of one island generation, in
/// `phase` (`init`, `training`, `budget`, `final`).
fn append_member_record(path: Option<&std::path::Path>, kind: &str, member: Member, phase: &str) {
    append_syncer_record(
        path,
        kind,
        &format!(
            "\"learner_id\":{},\"generation\":{},\"phase\":\"{phase}\"",
            member.learner_id, member.generation
        ),
    );
}

/// `round_open`: PULL sent for one attempt of global step `t` (fragment
/// `p`) to `members`, merging from fragment version `base_version`.
#[allow(clippy::too_many_arguments)]
fn append_round_open(
    cfg: &Config,
    t: u64,
    p: usize,
    attempt: u32,
    base_version: u64,
    members: &[Member],
    quorum: usize,
) {
    append_syncer_record(
        cfg.event_tape.as_deref(),
        "round_open",
        &format!(
            "\"global_step\":{t},\"fragment\":{p},\"attempt\":{attempt},\"base_version\":{base_version},\"members\":{},\"quorum\":{quorum},\"quorum_timeout_s\":{}",
            json_members(members),
            cfg.quorum_timeout_s
        ),
    );
}

/// `round_attempt_timeout`: an attempt of round `r` stopped waiting for its
/// quorum (`reason`) and what the scheduler does next (`next`: `new_attempt`,
/// `repull`, `deferred`, `abandoned`).
fn append_round_timeout(cfg: &Config, r: &Round, reason: &str, next: &str) {
    let mut responded: Vec<Member> = r.pushes.keys().copied().collect();
    responded.sort_unstable();
    append_syncer_record(
        cfg.event_tape.as_deref(),
        "round_attempt_timeout",
        &format!(
            "\"global_step\":{},\"fragment\":{},\"attempt\":{},\"base_version\":{},\"expected_members\":{},\"responded_members\":{},\"quorum\":{},\"waited_ms\":{},\"reason\":\"{reason}\",\"next\":\"{next}\"",
            r.t,
            r.p,
            r.attempt,
            r.base_version,
            json_members(&r.expected_members),
            json_members(&responded),
            r.quorum_size,
            r.started.elapsed().as_millis()
        ),
    );
}

/// `syncer_config`: what this syncer process runs, once when training
/// starts (after a resume too). `fragments` is the whole layout; this
/// shard owns `owned_fragments` = `[lo, hi)`.
fn append_syncer_config(cfg: &Config, st: &GlobalState, resumed: bool, last_step: u64) {
    let owned = st.owned_fragments();
    let layout_hash: String = st.layout_fingerprint.iter().map(|byte| format!("{byte:02x}")).collect();
    append_syncer_record(
        cfg.event_tape.as_deref(),
        "syncer_config",
        &format!(
            "\"protocol_version\":{PROTOCOL_VERSION},\"syncer_epoch\":{},\"fragments\":{},\"owned_fragments\":[{},{}],\"shard_index\":{},\"shard_count\":{},\"learners\":{},\"quorum\":{},\"pipeline\":{},\"total_steps\":{},\"last_step\":{last_step},\"global_step\":{},\"resumed\":{resumed},\"outer_lr\":{},\"outer_momentum\":{},\"outer_delayed_nesterov_period\":{},\"sync_interval_steps\":{},\"quorum_timeout_s\":{},\"grace_ms\":{},\"terminal_grace_ms\":{},\"max_base_lag\":{},\"policy_sweep_fragments\":{},\"checkpoint_every\":{},\"dynamic_membership\":{},\"layout_hash\":\"{layout_hash}\"",
            cfg.syncer_epoch,
            st.versions.len(),
            owned.start,
            owned.end,
            cfg.shard.index,
            cfg.shard.count,
            cfg.learners,
            cfg.quorum,
            cfg.pipeline,
            cfg.total_steps,
            st.global_step,
            json_f64(f64::from(cfg.outer_lr)),
            json_f64(f64::from(cfg.outer_momentum)),
            json_opt_u64(cfg.outer_delayed_nesterov_period.map(u64::from)),
            json_f64(cfg.sync_interval_steps),
            cfg.quorum_timeout_s,
            cfg.grace_ms,
            cfg.terminal_grace_ms,
            json_opt_u64(cfg.max_base_lag),
            json_opt_u64(cfg.policy_sweep_fragments.map(u64::from)),
            cfg.checkpoint_every,
            !cfg.membership.is_static()
        ),
    );
}

/// A finite float as JSON (`null` otherwise, so the tape stays valid JSON).
fn json_f64(value: f64) -> String {
    if value.is_finite() {
        format!("{value:?}")
    } else {
        "null".to_string()
    }
}

/// The `outer_step` pool record of one merged round: who arrived, each
/// push's normalized merge weight (`[island, base_version, weight]`), and
/// which expected islands are absent. `timed_out` marks a soft-deadline
/// merge below quorum.
fn append_outer_step_record(
    cfg: &Config,
    round: &Round,
    ordered_pushes: &[(&Member, &Push)],
    weights: &[f64],
) {
    let capacity = |members: &mut dyn Iterator<Item = &Member>| -> f64 {
        members.map(|member| cfg.membership.capacity(member.learner_id)).sum()
    };
    let cap_arrived = capacity(&mut round.pushes.keys());
    let cap_total = capacity(&mut round.expected_members.iter());
    let total: f64 = weights.iter().sum();
    let entry = |(member, push): &(&Member, &Push), weight: f64| {
        format!("[{},{},{:?}]", member.learner_id, push.base_version, weight)
    };
    let raw: Vec<String> = ordered_pushes.iter().zip(weights).map(|(p, w)| entry(p, *w)).collect();
    let normalized: Vec<String> = ordered_pushes
        .iter()
        .zip(weights)
        .map(|(p, w)| entry(p, if total > 0.0 { w / total } else { 0.0 }))
        .collect();
    let absent: Vec<u32> = round
        .expected_members
        .iter()
        .filter(|member| !round.pushes.contains_key(member))
        .map(|member| member.learner_id)
        .collect();
    append_pool_record(
        cfg.event_tape.as_deref(),
        "outer_step",
        cfg.syncer_epoch,
        &format!(
            "\"step\":{},\"fragment\":{},\"base_version\":{},\"arrived\":{},\"cap_arrived\":{:?},\"cap_total\":{:?},\"timed_out\":{},\"raw_weights\":[{}],\"weights\":[{}],\"absent\":{},\"step_seconds\":{:?}",
            round.t,
            round.p,
            round.base_version,
            round.pushes.len(),
            cap_arrived,
            cap_total,
            !round.quorum_reached(),
            raw.join(","),
            normalized.join(","),
            json_ids(&absent),
            round.started.elapsed().as_secs_f64(),
        ),
    );
}

/// Schema of `status.json`, written next to the event tape with dynamic
/// membership (read by `yeto.rl.engine.island_status`).
const POOL_STATUS_SCHEMA: &str = "yeto.syncer.elastic-status/v1";

/// `status.json` and its temporary file beside the event tape. The shards of
/// a sharded head share one output directory, so shard `i > 0` writes
/// `status.shard{i}.json`: one temporary file per writer, or one shard's
/// rename would move the other's half-written file into place.
fn pool_status_paths(
    tape: &std::path::Path,
    shard: crate::shard::ShardPlan,
) -> (std::path::PathBuf, std::path::PathBuf) {
    let name = if shard.index == 0 { "status.json".to_string() } else { format!("status.shard{}.json", shard.index) };
    (tape.with_file_name(&name), tape.with_file_name(format!(".{name}.tmp")))
}

/// Atomically rewrite `status.json` beside the event tape: run state, syncer
/// epoch, committed step and the live islands. Best effort (a write failure
/// is logged, never fatal).
fn write_pool_status(cfg: &Config, registry: &Registry, outer_version: u64, state: &str) {
    let Some(tape) = cfg.event_tape.as_deref() else {
        return;
    };
    let (syncer_epoch, membership_epoch, live) = {
        let registry = registry.lock().unwrap();
        let membership = &registry.membership;
        (membership.syncer_epoch(), membership.epoch, membership.live_status(Instant::now()))
    };
    let cap_total: f64 = live.iter().map(|(_, capacity, _)| capacity).sum();
    let islands: Vec<String> = live
        .iter()
        .map(|(id, capacity, lease)| {
            let lease = lease.map_or_else(|| "null".to_string(), |d| format!("{:?}", d.as_secs_f64()));
            // per-island contribution over the alert window (crate::contribution)
            let contribution = with_contribution(tape, |t| t.figures(*id))
                .map_or_else(String::new, |f| format!(",{}", f.status_fields()));
            format!("\"{id}\":{{\"capacity\":{capacity:?},\"lease_remaining_s\":{lease}{contribution}}}")
        })
        .collect();
    let body = format!(
        "{{\"schema\":\"{POOL_STATUS_SCHEMA}\",\"state\":\"{state}\",\"syncer_epoch\":{syncer_epoch},\"membership_epoch\":{membership_epoch},\"outer_version\":{outer_version},\"cap_total\":{cap_total:?},\"islands\":{{{}}}}}",
        islands.join(",")
    );
    let (path, temporary) = pool_status_paths(tape, cfg.shard);
    if let Err(error) = std::fs::write(&temporary, body).and_then(|()| std::fs::rename(&temporary, &path)) {
        warn!(path = %path.display(), "status write failed: {error}");
    }
}

fn append_strict_failure(path: Option<&std::path::Path>, metric: &str, message: &str) {
    use std::io::Write;

    let Some(path) = path else {
        return;
    };
    let escaped = message.replace('\\', "\\\\").replace('"', "\\\"");
    let line = format!(
        "{{\"event\":\"rl_strict_failure\",\"metric\":\"{metric}\",\"value\":1,\"error\":\"{escaped}\"}}\n"
    );
    let result = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut file| file.write_all(line.as_bytes()));
    if let Err(error) = result {
        warn!("event tape write failed: {error}");
    }
}

/// `--relaxed-identity` only: record a cross-hardware HELLO admission on the
/// event tape so the mixed-hardware session is auditable afterwards.
fn append_identity_admission(path: Option<&std::path::Path>, learner_id: u32, generation: u64, note: &str) {
    use std::io::Write;

    let Some(path) = path else {
        return;
    };
    let line = format!(
        "{{\"event\":\"rl_identity_cross_hardware_admitted\",\"learner_id\":{learner_id},\"generation\":{generation},\"note\":{},\"time_unix\":{:?}}}\n",
        crate::dispense::json_str(note),
        unix_now()
    );
    let result = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut file| file.write_all(line.as_bytes()));
    if let Err(error) = result {
        warn!("event tape write failed: {error}");
    }
}

/// Append an idempotent, fsynced accounting cut after a sweep checkpoint has
/// become authoritative. A crash between the checkpoint rename and the
/// ordinary per-merge tape append can lose that diagnostic merge record; the
/// resume and terminal snapshots make the durable ledger reconcilable without
/// charging local steps or tokens again.
fn append_policy_sweep_ledger_snapshot(
    path: &std::path::Path,
    st: &GlobalState,
    phase: &str,
) -> Result<()> {
    use std::io::Write;

    let fragments = st
        .policy_sweep_fragments
        .context("policy-sweep ledger snapshot requires a sweep profile")?;
    let layout_hash: String = st
        .layout_fingerprint
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    let event_id = format!(
        "policy-sweep-ledger:{layout_hash}:{phase}:{}",
        st.global_step
    );
    let existing = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(error) => return Err(error).with_context(|| format!("read {}", path.display())),
    };
    let needle = format!("\"event_id\":\"{event_id}\"");
    let already_committed = existing.split_inclusive(|byte| *byte == b'\n').any(|line| {
        line.ends_with(b"\n")
            && line
                .windows(needle.len())
                .any(|window| window == needle.as_bytes())
    });
    if already_committed {
        return Ok(());
    }

    let versions = st
        .versions
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let ledger = st
        .ledger
        .iter()
        .map(|(learner_id, entry)| {
            format!(
                "{{\"id\":{learner_id},\"merges\":{},\"steps\":{},\"tokens\":{}}}",
                entry.merges, entry.steps, entry.tokens
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    let policy_round = if st.global_step == 0 {
        0
    } else {
        st.global_step.div_ceil(u64::from(fragments))
    };
    let sweep_complete = st.global_step.is_multiple_of(u64::from(fragments));
    let line = format!(
        "{{\"event\":\"policy_sweep_ledger\",\"event_id\":\"{event_id}\",\"phase\":\"{phase}\",\"protocol_version\":{PROTOCOL_VERSION},\"sync/layout_hash\":\"{layout_hash}\",\"global_step\":{},\"policy_round\":{policy_round},\"sweep_fragments\":{fragments},\"sweep_complete\":{sweep_complete},\"versions\":[{versions}],\"ledger\":[{ledger}]}}\n",
        st.global_step
    );
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .with_context(|| format!("open {}", path.display()))?;
    if existing.last().is_some_and(|byte| *byte != b'\n') {
        // Preserve a torn diagnostic tail as an independently skippable line.
        file.write_all(b"\n")?;
    }
    file.write_all(line.as_bytes())?;
    file.flush()?;
    file.sync_all()?;
    Ok(())
}

fn policy_sweep_event_fields(step: u64, fragments: Option<u32>) -> String {
    let Some(fragments) = fragments else {
        return String::new();
    };
    let fragments_u64 = u64::from(fragments);
    let policy_round = step.div_ceil(fragments_u64);
    let sweep_fragment = (step - 1) % fragments_u64;
    let sweep_complete = step.is_multiple_of(fragments_u64);
    format!(
        ",\"policy_round\":{policy_round},\"sweep_fragment\":{sweep_fragment},\"sweep_fragments\":{fragments},\"sweep_complete\":{sweep_complete}"
    )
}

fn append_tape(
    path: &std::path::Path,
    step: u64,
    fragment: usize,
    launch_base_version: u64,
    attempt: u32,
    expected_members: &[Member],
    quorum: usize,
    quorum_ms: Option<u64>,
    grace_ms: Option<u64>,
    sync_ms: u64,
    checkpoint_ms: Option<u64>,
    pushes: &HashMap<Member, Push>,
    carried: &[(Member, Push)],
    gnorm: f64,
    ms: u64,
    layout_fingerprint: &[u8; 32],
    policy_sweep_fragments: Option<u32>,
    bcast: Option<BcastStamp>,
) -> Result<()> {
    use std::io::Write;
    let mut responded_members: Vec<Member> = pushes.keys().copied().collect();
    responded_members.sort_unstable();
    let responded: Vec<u32> = responded_members
        .iter()
        .map(|member| member.learner_id)
        .collect();
    let missed_members: Vec<Member> = expected_members
        .iter()
        .copied()
        .filter(|member| !pushes.contains_key(member))
        .collect();
    let missed_grace: Vec<u32> = missed_members
        .iter()
        .map(|member| member.learner_id)
        .collect();
    let expected_learners: Vec<u32> = expected_members
        .iter()
        .map(|member| member.learner_id)
        .collect();
    let event_weight = |push: &Push| {
        if policy_sweep_fragments.is_some() {
            // The sweep profile is validated as equal-weighted; its event
            // tape must describe the merge that actually happened.
            1.0
        } else {
            crate::merge::learner_weight(push.c_tokens, u64::from(push.c_steps))
        }
    };
    let weight_sum: f64 = pushes
        .values()
        .chain(carried.iter().map(|(_, push)| push))
        .map(event_weight)
        .sum();
    // Late deltas of earlier rounds merged here (async rounds only; the field
    // is absent when there are none).
    let carried_field = if carried.is_empty() {
        String::new()
    } else {
        let entries: Vec<String> = carried
            .iter()
            .map(|(member, p)| {
                let weight = event_weight(p);
                let contribution = if weight_sum > 0.0 { weight / weight_sum } else { 0.0 };
                format!(
                    "{{\"id\":{},\"generation\":{},\"missed_step\":{},\"base_version\":{},\"lag\":{},\"c_steps\":{},\"c_tokens\":{},\"weight\":{},\"contribution\":{}}}",
                    p.learner_id,
                    member.generation,
                    p.global_step,
                    p.base_version,
                    launch_base_version.saturating_sub(p.base_version),
                    p.c_steps,
                    p.c_tokens,
                    weight,
                    contribution
                )
            })
            .collect();
        format!(",\"carried\":[{}]", entries.join(","))
    };
    let mut responders: Vec<String> = pushes
        .iter()
        .map(|(member, p)| {
            let weight = event_weight(p);
            let contribution = if weight_sum > 0.0 { weight / weight_sum } else { 0.0 };
            let staleness = launch_base_version.saturating_sub(p.base_version);
            let accounting_fields = policy_sweep_fragments.map_or_else(String::new, |fragments| {
                let (steps, tokens) = if step.is_multiple_of(u64::from(fragments)) {
                    (p.c_steps, p.c_tokens)
                } else {
                    (0, 0)
                };
                format!(
                    ",\"accounted_c_steps\":{steps},\"accounted_c_tokens\":{tokens}"
                )
            });
            format!(
                "{{\"id\":{},\"generation\":{},\"base_version\":{},\"staleness\":{},\"c_steps\":{},\"c_tokens\":{}{},\"weight\":{},\"contribution\":{},\"recv_seconds\":{},\"arrived_unix\":{:?}}}",
                p.learner_id,
                member.generation,
                p.base_version,
                staleness,
                p.c_steps,
                p.c_tokens,
                accounting_fields,
                weight,
                contribution,
                p.transfer.recv_seconds,
                p.transfer.arrived_unix
            )
        })
        .collect();
    responders.sort();
    let quorum_ms = json_opt_u64(quorum_ms);
    let grace_ms = json_opt_u64(grace_ms);
    let layout_hash: String = layout_fingerprint
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    let merge_seconds = sync_ms as f64 / 1000.0;
    let checkpoint_field = checkpoint_tape_field(checkpoint_ms);
    let sweep_fields = policy_sweep_event_fields(step, policy_sweep_fragments);
    let bcast_fields = bcast_tape_fields(bcast);
    let line = format!(
        "{{\"protocol_version\":{PROTOCOL_VERSION},\"delta_semantics\":\"local_minus_raw_anchor\",\"sync/layout_hash\":\"{layout_hash}\",\"sync/base_version\":{launch_base_version},\"sync/responders\":{},\"sync/quorum\":{quorum},\"sync/rejected_stale_updates\":0,\"sync/merge_seconds\":{merge_seconds},\"sync/global_delta_norm\":{gnorm},\"step\":{step},\"fragment\":{fragment}{sweep_fields},\"launch_base_version\":{launch_base_version},\"attempt\":{attempt},\"gnorm\":{gnorm},\"ms\":{ms},\"quorum\":{quorum},\"expected\":{},\"expected_members\":{},\"responded\":{},\"responded_members\":{},\"missed_grace\":{},\"missed_members\":{},\"quorum_ms\":{quorum_ms},\"grace_ms\":{grace_ms},\"sync_ms\":{sync_ms}{checkpoint_field}{bcast_fields}{carried_field},\"time_unix\":{:?},\"responders\":[{}]}}\n",
        responded.len(),
        json_ids(&expected_learners),
        json_members(expected_members),
        json_ids(&responded),
        json_members(&responded_members),
        json_ids(&missed_grace),
        json_members(&missed_members),
        unix_now(),
        responders.join(",")
    );
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut f| f.write_all(line.as_bytes()))
        .with_context(|| format!("append event tape {}", path.display()))?;
    Ok(())
}

/// Optional top-level tape fields: when the round's BCAST frames were queued
/// (wall clock) and the bytes of one frame. Absent on the terminal round:
/// its cut goes out as FINAL, not BCAST.
fn bcast_tape_fields(bcast: Option<BcastStamp>) -> String {
    bcast.map_or_else(String::new, |stamp| {
        format!(",\"bcast_unix\":{:?},\"bcast_bytes\":{}", stamp.unix, stamp.bytes)
    })
}

/// Optional top-level tape field: wall time of the per-round checkpoint
/// (synchronous save, or snapshot + async write until durable).
fn checkpoint_tape_field(checkpoint_ms: Option<u64>) -> String {
    checkpoint_ms.map_or_else(String::new, |ms| format!(",\"checkpoint_ms\":{ms}"))
}

fn json_ids(ids: &[u32]) -> String {
    let mut ids = ids.to_vec();
    ids.sort_unstable();
    let body = ids.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
    format!("[{body}]")
}

fn json_members(members: &[Member]) -> String {
    let mut members = members.to_vec();
    members.sort_unstable();
    let body = members
        .iter()
        .map(|member| {
            format!(
                "{{\"id\":{},\"generation\":{}}}",
                member.learner_id, member.generation
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    format!("[{body}]")
}

/// Wall clock in seconds since the epoch for the event tape (0.0 if the clock
/// is before 1970, so the tape stays valid JSON).
fn unix_now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

fn json_opt_u64(value: Option<u64>) -> String {
    value.map_or_else(|| "null".to_string(), |v| v.to_string())
}

fn dump_state(st: &GlobalState, path: &std::path::Path) -> Result<()> {
    use std::io::Write;
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(&(st.layout.fragments.len() as u32).to_le_bytes())?;
    for p in &st.params {
        f.write_all(&(p.len() as u64).to_le_bytes())?;
        for v in p.iter() {
            f.write_all(&v.to_le_bytes())?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod hello_auth_tests {
    use super::*;

    fn sealed(key: &[u8], body: &[u8]) -> Vec<u8> {
        let mut input = HELLO_MAC_DOMAIN.to_vec();
        input.extend_from_slice(body);
        let mut out = body.to_vec();
        out.extend_from_slice(&crate::hmac::hmac_sha256(key, &input));
        out
    }

    #[test]
    fn bw_probe_body_is_two_bounded_sizes() {
        let mut body = Vec::new();
        body.extend_from_slice(&5u64.to_le_bytes());
        body.extend_from_slice(&7u64.to_le_bytes());
        assert_eq!(parse_bw_probe(&body).unwrap(), (5, 7));
        assert!(parse_bw_probe(&body[..15]).is_err());
        let mut too_big = Vec::new();
        too_big.extend_from_slice(&(BW_PROBE_MAX_BYTES + 1).to_le_bytes());
        too_big.extend_from_slice(&0u64.to_le_bytes());
        assert!(parse_bw_probe(&too_big).is_err());
    }

    #[test]
    fn bw_probe_slots_are_bounded() {
        let slots: Vec<_> = (0..BW_PROBE_MAX_CONNECTIONS).map(|_| BwProbeSlot::acquire()).collect();
        assert!(slots.iter().all(Option::is_some));
        assert!(BwProbeSlot::acquire().is_none());
        drop(slots);
        assert!(BwProbeSlot::acquire().is_some());
    }

    #[test]
    fn open_hello_accepts_the_right_key_only() {
        let body = b"hello body bytes";
        assert_eq!(open_hello(Some(b"k"), &sealed(b"k", body)).unwrap(), body);
        assert!(open_hello(Some(b"k"), &sealed(b"other", body)).is_err());
        assert!(open_hello(Some(b"k"), body).is_err());
        assert!(open_hello(Some(b"k"), b"short").is_err());
        // Unauthenticated mode passes the payload through unchanged.
        assert_eq!(open_hello(None, body).unwrap(), body);
    }

    #[test]
    fn wire_bytes_line_lists_each_learner_and_the_total() {
        let mut counts = BTreeMap::new();
        assert_eq!(wire_bytes_line(&counts), None);
        counts.insert(1, WireBytes { sent: 30, recv: 4 });
        counts.insert(0, WireBytes { sent: 10, recv: 2 });
        assert_eq!(
            wire_bytes_line(&counts).unwrap(),
            "learner 0 sent=10 recv=2; learner 1 sent=30 recv=4; total sent=40 recv=6"
        );
        let counter = wire_counter(4_000_000_001);
        counter.sent.fetch_add(7, Ordering::Relaxed);
        wire_counter(4_000_000_001).sent.fetch_add(6, Ordering::Relaxed);
        counter.recv.fetch_add(5, Ordering::Relaxed);
        assert_eq!(wire_bytes_snapshot().get(&4_000_000_001), Some(&WireBytes { sent: 13, recv: 5 }));
    }

    #[test]
    fn mac_covers_the_compat_group_trailer_and_comes_last() {
        // body = ... num_streams:u16 | b"YCG1" | u32 n | n bytes ; then 32-byte MAC
        let mut rest = 0u16.to_le_bytes().to_vec();
        rest.extend_from_slice(HELLO_COMPAT_MAGIC);
        rest.extend_from_slice(&11u32.to_le_bytes());
        rest.extend_from_slice(b"nvidia-h100");
        let payload = sealed(b"k", &rest);
        assert_eq!(payload.len(), 2 + 8 + 11 + 32);
        let body = open_hello(Some(b"k"), &payload).unwrap();
        assert_eq!(hello_compat_trailer_len(body), 8 + 11);
        // A MAC-less parse of the sealed payload must not find the trailer.
        assert_eq!(hello_compat_trailer_len(&payload), 0);
        // Changing the clear-text group breaks the MAC.
        let mut forged = payload.clone();
        let at = 2 + 8;
        forged[at] = b'a';
        assert!(open_hello(Some(b"k"), &forged).is_err());
    }

    #[test]
    fn pinned_contract_matches_the_python_session_contract() {
        let layout_fp = [7u8; 32];
        let pinned = [9u8; 32];
        let good = pinned_session_contract(&layout_fp, &pinned);
        let spec = |contract| SessionSpec {
            dtype: DTYPE_F32,
            layout: Layout { fragments: Vec::new() },
            layout_fingerprint: layout_fp,
            session_contract_hash: contract,
            syncer_profile_hash: None,
            compat_group: String::new(),
        };
        assert!(check_pinned_contract(Some(pinned), &spec(good)).is_none());
        assert!(check_pinned_contract(Some(pinned), &spec([0u8; 32])).is_some());
        assert!(check_pinned_contract(None, &spec([0u8; 32])).is_none());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `append_tensor_bytes` as it was: every value sliced by the range.
    fn reference_tensor_bytes(dtype: u8, values: &[f32], offset: usize, len: usize) -> Vec<u8> {
        let mut all = Vec::new();
        for value in values {
            match dtype {
                DTYPE_F32 => all.extend_from_slice(&value.to_le_bytes()),
                _ => all.extend_from_slice(&half::bf16::from_f32(*value).to_bits().to_le_bytes()),
            }
        }
        all[offset..offset + len].to_vec()
    }

    #[test]
    fn tensor_byte_ranges_match_the_value_by_value_encoding() {
        let values: Vec<f32> = (0..97)
            .map(|i| match i % 11 {
                0 => f32::NAN,
                1 => -0.0,
                2 => f32::MAX,
                3 => 1e-40, // subnormal: bf16 rounding
                _ => (i as f32 * 0.731).sin() * 3.0e4,
            })
            .collect();
        for dtype in [DTYPE_F32, DTYPE_BF16] {
            let total = tensor_nbytes(dtype, values.len()).unwrap();
            for offset in 0..12.min(total) {
                for len in (0..14).chain([total - offset - 1, total - offset]) {
                    if offset + len > total {
                        continue;
                    }
                    let mut out = vec![0xAA];
                    append_tensor_bytes(dtype, &values, offset, len, &mut out).unwrap();
                    assert_eq!(out[0], 0xAA);
                    assert_eq!(out[1..], reference_tensor_bytes(dtype, &values, offset, len)[..], "{dtype} {offset}+{len}");
                }
            }
            // Ranges cut inside the tail, too.
            for offset in [total - 7, total - 3, total - 1] {
                let mut out = Vec::new();
                append_tensor_bytes(dtype, &values, offset, total - offset, &mut out).unwrap();
                assert_eq!(out, reference_tensor_bytes(dtype, &values, offset, total - offset));
            }
            assert!(append_tensor_bytes(dtype, &values, 1, total, &mut Vec::new()).is_err());
        }
    }
    use crate::eval_checkpoint::{eval_checkpoint_path, BeforeWrite, EvalCheckpoints};

    const CAP: Duration = Duration::from_millis(1000);

    #[test]
    fn shards_of_one_head_write_distinct_status_files() {
        let tape = std::path::Path::new("/out/yeto-tape.jsonl");
        let shard = |index| crate::shard::ShardPlan::new(index, 2).unwrap();
        let (first, first_tmp) = pool_status_paths(tape, shard(0));
        let (second, second_tmp) = pool_status_paths(tape, shard(1));
        assert_eq!(first, std::path::Path::new("/out/status.json"));
        assert_eq!(first_tmp, std::path::Path::new("/out/.status.json.tmp"));
        assert_eq!(second, std::path::Path::new("/out/status.shard1.json"));
        assert_ne!(first_tmp, second_tmp);
        assert_eq!(pool_status_paths(tape, Default::default()).0, first);
    }

    fn member(learner_id: u32, generation: u64) -> Member {
        Member {
            learner_id,
            generation,
        }
    }

    fn spec(dtype: u8, layout: &Layout, fingerprint: u8, contract: u8) -> SessionSpec {
        SessionSpec {
            dtype,
            layout: layout.clone(),
            layout_fingerprint: [fingerprint; 32],
            session_contract_hash: [contract; 32],
            syncer_profile_hash: None,
            compat_group: "nvidia-h100".to_string(),
        }
    }

    /// yeto-framework-decoupling 7.7c (default strict identity): a HELLO with
    /// another compat_group (H200 or Ascend island in an H100 session) is
    /// refused with both groups named, the session is untouched; same group
    /// H200/H200 is admitted.
    #[test]
    fn hello_with_other_compat_group_is_refused_naming_both_card_types() {
        let layout = Layout { fragments: Vec::new() };
        let session: Session = Arc::new(Mutex::new(None));
        let h100 = spec(DTYPE_F32, &layout, 0xaf, 0x4f);
        assert_eq!(admit_session(&session, h100.clone(), true), Ok(None));
        for group in ["nvidia-h200", "ascend-910b"] {
            for contract in [0x4f, 0x50] {
                let mut other = spec(DTYPE_F32, &layout, 0xaf, contract);
                other.compat_group = group.to_string();
                let message = admit_session(&session, other, true).expect_err("must refuse");
                assert!(message.starts_with("session mismatch"), "{message}");
                assert!(message.contains(&format!("compat_group differs: nvidia-h100 vs {group}, tolerance not calibrated")), "{message}");
            }
        }
        assert_eq!(session.lock().unwrap().as_ref(), Some(&h100));
        let session: Session = Arc::new(Mutex::new(None));
        let mut h200 = spec(DTYPE_F32, &layout, 0xaf, 0x4f);
        h200.compat_group = "nvidia-h200".to_string();
        assert_eq!(admit_session(&session, h200.clone(), true), Ok(None));
        assert_eq!(admit_session(&session, h200, true), Ok(None));
    }

    /// hetero-1114 `--relaxed-identity`: an island on another card family with
    /// the same contract joins the session; the note names both groups and the
    /// session keeps the first island's spec. A different contract is still
    /// refused whatever the card.
    #[test]
    fn relaxed_hello_from_other_device_family_is_admitted_with_a_note() {
        let layout = Layout { fragments: Vec::new() };
        let session: Session = Arc::new(Mutex::new(None));
        let h100 = spec(DTYPE_F32, &layout, 0xaf, 0x4f);
        assert_eq!(admit_session(&session, h100.clone(), false), Ok(None));
        let mut npu = spec(DTYPE_F32, &layout, 0xaf, 0x4f);
        npu.compat_group = "ascend-910b4-64g".to_string();
        let note = admit_session(&session, npu.clone(), false)
            .expect("admitted")
            .expect("cross-hardware note");
        assert!(note.contains("nvidia-h100 vs this island ascend-910b4-64g"), "{note}");
        assert_eq!(session.lock().unwrap().as_ref(), Some(&h100));
        let mut other_contract = npu;
        other_contract.session_contract_hash = [0x50; 32];
        let message = admit_session(&session, other_contract, false).expect_err("must refuse");
        assert!(message.contains("expected session_contract_hash="), "{message}");
    }

    #[test]
    fn relaxed_cross_hardware_admission_is_recorded_on_the_tape() {
        let dir = std::env::temp_dir().join(format!("yeto-identity-tape-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let tape = dir.join("events.jsonl");
        let _ = std::fs::remove_file(&tape);
        append_identity_admission(None, 1, 2, "ignored");
        append_identity_admission(Some(&tape), 3, 7, "session \"a\" vs b\n");
        let text = std::fs::read_to_string(&tape).unwrap();
        assert_eq!(text.lines().count(), 1, "{text}");
        assert!(text.starts_with(
            "{\"event\":\"rl_identity_cross_hardware_admitted\",\"learner_id\":3,\"generation\":7,\"note\":\"session \\\"a\\\" vs b\\u000a\","
        ), "{text}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn first_hello_establishes_session_and_mismatch_is_refused_without_reset() {
        for strict in [true, false] {
            let layout = Layout { fragments: Vec::new() };
            let session: Session = Arc::new(Mutex::new(None));
            let verl = spec(DTYPE_F32, &layout, 0xaf, 0x4f);
            // No session yet: the first HELLO defines the contract.
            assert_eq!(admit_session(&session, verl.clone(), strict), Ok(None));
            // Same contract: admitted.
            assert_eq!(admit_session(&session, verl.clone(), strict), Ok(None));
            // Same layout, other contract: refused, with both hashes in the message.
            let miles = spec(DTYPE_F32, &layout, 0xaf, 0x69);
            let message = admit_session(&session, miles, strict).expect_err("must refuse");
            assert!(message.starts_with("session mismatch"), "{message}");
            assert!(message.contains(&format!("expected session_contract_hash={}", "4f".repeat(32))));
            assert!(message.contains(&format!("got session_contract_hash={}", "69".repeat(32))));
            assert!(message.contains(&format!("layout_fingerprint={}", "af".repeat(32))));
            // The refusal does not touch the established session.
            assert_eq!(session.lock().unwrap().as_ref(), Some(&verl));
            assert_eq!(admit_session(&session, verl, strict), Ok(None));
        }
    }

    fn registry_with_current(current: Member) -> Registry {
        let registry = Arc::new(Mutex::new(RegistryState::default()));
        registry
            .lock()
            .unwrap()
            .current
            .insert(current.learner_id, current);
        registry
    }

    fn test_group(member: Member) -> Arc<Group> {
        test_group_with_layout(
            member,
            Layout {
                fragments: Vec::new(),
            },
        )
    }

    fn test_group_with_layout(member: Member, layout: Layout) -> Arc<Group> {
        test_group_with_session(member, layout, [0; 32], [0; 32])
    }

    fn test_group_with_session(
        member: Member,
        layout: Layout,
        layout_fingerprint: [u8; 32],
        session_contract_hash: [u8; 32],
    ) -> Arc<Group> {
        let (control, _receiver) = mpsc::channel(1);
        Arc::new(Group {
            member,
            dtype: DTYPE_F32,
            layout,
            layout_fingerprint,
            session_contract_hash,
            num_streams: 0,
            max_init_payload: 0,
            max_push_payload: 0,
            expert_tokens: false,
            max_chunked_inner: 13,
            control,
            data: Mutex::new(HashMap::new()),
            msg_id: AtomicU64::new(0),
            rr: AtomicUsize::new(0),
            reasm: Mutex::new(HashMap::new()),
            wire: Arc::new(WireCounter::default()),
            readers: Arc::new(ReaderGate::default()),
        })
    }

    fn test_group_with_control(member: Member, control: mpsc::Sender<OutFrame>) -> Arc<Group> {
        Arc::new(Group {
            member,
            dtype: DTYPE_F32,
            layout: Layout {
                fragments: Vec::new(),
            },
            layout_fingerprint: [0; 32],
            session_contract_hash: [0; 32],
            num_streams: 0,
            max_init_payload: 0,
            max_push_payload: 0,
            expert_tokens: false,
            max_chunked_inner: 13,
            control,
            data: Mutex::new(HashMap::new()),
            msg_id: AtomicU64::new(0),
            rr: AtomicUsize::new(0),
            reasm: Mutex::new(HashMap::new()),
            wire: Arc::new(WireCounter::default()),
            readers: Arc::new(ReaderGate::default()),
        })
    }

    fn streaming_test_group(
        dtype: u8,
        data_stream: bool,
    ) -> (Arc<Group>, mpsc::Receiver<OutFrame>) {
        let (control, control_rx) = mpsc::channel(64);
        let (data, data_rx) = mpsc::channel(64);
        let mut streams = HashMap::new();
        if data_stream {
            streams.insert(0, data);
        }
        let group = Arc::new(Group {
            member: member(0, 10),
            dtype,
            layout: Layout {
                fragments: Vec::new(),
            },
            layout_fingerprint: [0; 32],
            session_contract_hash: [0; 32],
            num_streams: u16::from(data_stream),
            max_init_payload: 0,
            max_push_payload: 0,
            expert_tokens: false,
            max_chunked_inner: u64::MAX,
            control,
            data: Mutex::new(streams),
            msg_id: AtomicU64::new(0),
            rr: AtomicUsize::new(0),
            reasm: Mutex::new(HashMap::new()),
            wire: Arc::new(WireCounter::default()),
            readers: Arc::new(ReaderGate::default()),
        });
        (group, if data_stream { data_rx } else { control_rx })
    }

    fn buffered_tensor_inner(msg_type: u8, prefix: &[u8], dtype: u8, values: &[f32]) -> Vec<u8> {
        let mut tensor = Vec::new();
        encode_tensor(dtype, values, &mut tensor).unwrap();
        let payload_len = prefix.len() + tensor.len();
        let mut inner = Vec::with_capacity(13 + payload_len);
        inner.extend_from_slice(&MAGIC.to_le_bytes());
        inner.push(msg_type);
        inner.extend_from_slice(&(payload_len as u64).to_le_bytes());
        inner.extend_from_slice(prefix);
        inner.extend_from_slice(&tensor);
        inner
    }

    async fn streamed_tensor_inner(
        msg_type: u8,
        prefix: &[u8],
        dtype: u8,
        values: &[f32],
        chunk_size: usize,
        data_stream: bool,
    ) -> Vec<u8> {
        let (group, mut receiver) = streaming_test_group(dtype, data_stream);
        group
            .send_tensor_large_chunked(msg_type, prefix, dtype, values, chunk_size)
            .await
            .unwrap();

        let total = 13 + prefix.len() + tensor_nbytes(dtype, values.len()).unwrap();
        let frame_count = total.div_ceil(chunk_size);
        let mut inner = Vec::with_capacity(total);
        let mut msg_id = None;
        for _ in 0..frame_count {
            let frame = receiver.recv().await.unwrap();
            assert_eq!(frame.msg_type, MSG_CHUNK);
            assert_eq!(frame.parts.len(), 2);
            assert_eq!(frame.parts[0].len(), CHUNK_HEADER_SIZE as usize);
            assert!(frame.parts[1].len() <= chunk_size);
            assert!(
                frame.parts.iter().map(bytes::Bytes::len).sum::<usize>()
                    <= CHUNK_HEADER_SIZE as usize + chunk_size
            );

            let head = &frame.parts[0];
            let frame_msg_id = u64::from_le_bytes(head[0..8].try_into().unwrap());
            let frame_total = u64::from_le_bytes(head[8..16].try_into().unwrap());
            let frame_offset = u64::from_le_bytes(head[16..24].try_into().unwrap());
            assert_eq!(*msg_id.get_or_insert(frame_msg_id), frame_msg_id);
            assert_eq!(frame_total as usize, total);
            assert_eq!(frame_offset as usize, inner.len());
            inner.extend_from_slice(&frame.parts[1]);
        }
        assert_eq!(inner.len(), total);
        assert!(matches!(
            receiver.try_recv(),
            Err(tokio::sync::mpsc::error::TryRecvError::Empty)
        ));
        inner
    }

    #[tokio::test]
    async fn streamed_tensor_frames_are_byte_identical_and_chunk_bounded() {
        let values: Vec<f32> = (0..47).map(|value| value as f32 / 8.0 - 2.5).collect();
        let mut prefix = [0u8; 12];
        prefix[..4].copy_from_slice(&3u32.to_le_bytes());
        prefix[4..].copy_from_slice(&9u64.to_le_bytes());
        let chunk_size = 17;

        for (msg_type, dtype, data_stream) in [
            (MSG_BCAST_FRAGMENT, DTYPE_BF16, true),
            (MSG_FINAL_FRAGMENT, DTYPE_F32, false),
        ] {
            let expected = buffered_tensor_inner(msg_type, &prefix, dtype, &values);
            let actual =
                streamed_tensor_inner(msg_type, &prefix, dtype, &values, chunk_size, data_stream)
                    .await;
            assert_eq!(actual, expected);
        }
    }

    fn broadcast_test_state(dtype: u8) -> GlobalState {
        let layout = Layout {
            fragments: vec![crate::state::FragmentInfo {
                merge_mode: crate::state::MERGE_AVG,
                tensor_numels: vec![4],
                tensor_shapes: None,
            }],
        };
        let mut state = GlobalState::new(layout, 1.0, 0.0, dtype).unwrap();
        state.init_fragment(0, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        state
    }

    fn registry_with_group(group: Arc<Group>) -> Registry {
        let registry = Arc::new(Mutex::new(RegistryState::default()));
        registry.lock().unwrap().register_group(group, Instant::now()).unwrap();
        registry
    }

    #[test]
    fn resume_refuses_a_changed_or_missing_profile_record() {
        let dir = std::env::temp_dir().join(format!("yeto-profile-record-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let checkpoint = dir.join("actor.ckpt");
        std::fs::write(&checkpoint, b"x").unwrap();
        let record = profile_record_path(&checkpoint);
        let _ = std::fs::remove_file(&record);
        let mut config = round_test_config(4);
        config.checkpoint_path = Some(checkpoint.clone());
        config.resume = true;
        // No requirement: nothing is checked, the record is (re)written.
        check_and_record_profile(&config, &[1; 32]).unwrap();
        assert_eq!(std::fs::read_to_string(&record).unwrap().trim(), hex32(&[1; 32]));
        check_and_record_profile(&config, &[2; 32]).unwrap();
        check_and_record_profile(&config, &[1; 32]).unwrap();
        // Required: the same profile resumes; another one is refused with the remedy.
        config.require_profile_record = true;
        check_and_record_profile(&config, &[1; 32]).unwrap();
        let error = check_and_record_profile(&config, &[2; 32]).unwrap_err().to_string();
        assert!(error.contains("other sync settings"), "{error}");
        assert!(error.contains("--rl-sync-mode strict"), "{error}");
        // A missing record is refused when the launcher requires one.
        std::fs::remove_file(&record).unwrap();
        let error = check_and_record_profile(&config, &[1; 32]).unwrap_err().to_string();
        assert!(error.contains("no semantic profile record"), "{error}");
        // A fresh start always (re)writes the record.
        config.resume = false;
        check_and_record_profile(&config, &[3; 32]).unwrap();
        assert_eq!(std::fs::read_to_string(&record).unwrap().trim(), hex32(&[3; 32]));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn round_test_config(total_steps: u64) -> Config {
        Config {
            port: 0,
            learners: 1,
            quorum: 1,
            grace_ms: 0,
            grace_gamma: 0.5,
            grace_tau: 0.0,
            grace_min_ms: 0,
            grace_arrival_quantile: 0.0,
            terminal_grace_ms: 0,
            pipeline: 1,
            min_round_interval_ms: 0,
            sync_interval_steps: 0.0,
            delta_correction: false,
            quorum_timeout_s: 1,
            final_ack_timeout_s: 1,
            first_frame_timeout_s: DEFAULT_FIRST_FRAME_TIMEOUT_S,
            shutdown: None,
            total_steps,
            policy_sweep_fragments: None,
            outer_lr: 1.0,
            outer_momentum: 0.0,
            outer_delayed_nesterov_period: None,
            iso_backend: crate::iso_worker::IsoBackendConfig::default(),
            final_state: None,
            checkpoint_path: None,
            checkpoint_every: 0,
            checkpoint_at_steps: Vec::new(),
            background_checkpoint: false,
            checkpoint_on_start: false,
            async_checkpoint: false,
            bcast_delta_full_every: None,
            resume: false,
            mark_final_checkpoint: false,
            require_profile_record: false,
            local_init_fallback: false,
            learner_budget_steps: None,
            event_tape: None,
            max_base_lag: Some(0),
            learner_weight: LearnerWeight::Equal,
            require_profile_binding: false,
            island_hmac_key: None,
            expected_island_contract: None,
            strict_identity: true,
            syncer_epoch: 0,
            membership: Default::default(),
            recovery: Default::default(),
            inline_resend: false,
            inline_broadcast: false,
            weighted_fold: Default::default(),
            expert_token_weights: false,
            final_cut_manifest_only: false,
            carry_answers_round: false,
            dispense: None,
            dispense_log: None,
            max_subscribers: 0,
            sample_relay: None,
            member_lease: Duration::from_secs(300),
            shard: Default::default(),
            tls: Default::default(),
            tcp_notsent_lowat: crate::tls::DEFAULT_TCP_NOTSENT_LOWAT,
            inbound_bind: None,
            no_inbound_listener: false,
            outbound: None,
        }
    }

    const FINAL_CUT_MANIFEST_ONLY_VECTOR: &str = "e605792438d8fc745769a6b4334707d749856a1cb0eef84b0b03c9eb5072560f";
    const CARRY_ANSWERS_ROUND_VECTOR: &str = "13a39546746435ebc1878d962f2fb52cf97a5ba66b45757855746adab4e666d7";
    const GRACE_FLOOR_VECTOR: &str = "6f9104e302f894575fe2203cfe91a93ff37d16e37b4e75c4367b060d13748d12";
    const TERMINAL_GRACE_VECTOR: &str = "6f40c5c1c02e6c63b99bf5aa77fab924fed928a42a9e0d88811583a19fc1aa39";

    #[test]
    fn semantic_profile_hash_matches_the_python_canonical_vector() {
        let mut config = round_test_config(8);
        config.learners = 2;
        config.quorum = 2;
        config.grace_gamma = 0.8;
        config.grace_tau = 2.0;
        config.pipeline = 2;
        config.sync_interval_steps = 24.0;
        config.quorum_timeout_s = 900;
        config.final_ack_timeout_s = 900;
        config.outer_lr = 0.7;
        config.outer_momentum = 0.9;
        config.checkpoint_path = Some(std::path::PathBuf::from("/ignored/actor.ckpt"));
        config.checkpoint_every = 1;
        config.resume = true;
        config.mark_final_checkpoint = true;
        config.require_profile_binding = true;
        let digest = config
            .semantic_profile_hash()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        assert_eq!(
            digest,
            "85a50d0e4fd5103b81a2295536fca0e5ad96cd50531fb1396208af8459be571e"
        );

        let original = config.semantic_profile_hash();
        config.port = 30123;
        config.checkpoint_path = Some(std::path::PathBuf::from("/another/critic.ckpt"));
        config.final_state = Some(std::path::PathBuf::from("/ignored/final.bin"));
        config.event_tape = Some(std::path::PathBuf::from("/ignored/events.jsonl"));
        config.resume = false; // how the syncer starts, not semantics
        config.tls = crate::tls::ServerTlsConfig {
            mode: crate::tls::TlsMode::Mtls,
            ca_path: Some(std::path::PathBuf::from("/ignored/ca.crt")),
            cert_path: Some(std::path::PathBuf::from("/ignored/srv.crt")),
            key_path: Some(std::path::PathBuf::from("/ignored/srv.key")),
            expected_run_id: Some("run-1".into()),
            auth_only: true,
        };
        config.tcp_notsent_lowat = 65536;
        config.inbound_bind = Some(std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST));
        config.no_inbound_listener = true;
        config.outbound = Some(crate::outbound::OutboundConfig::with_defaults(
            "127.0.0.1:8443".into(),
            "syncer-actor".into(),
            yeto_net_common::tls::TlsMaterialPaths {
                ca_path: std::path::PathBuf::from("/ignored/ca.crt"),
                cert_path: std::path::PathBuf::from("/ignored/srv.crt"),
                key_path: std::path::PathBuf::from("/ignored/srv.key"),
                expected_run_id: Some("run-1".into()),
            },
        ));
        assert_eq!(config.semantic_profile_hash(), original);
        config.pipeline = 3;
        assert_ne!(config.semantic_profile_hash(), original);
        // Expert token weights append a domain; Python vector in
        // tests/test_rl_moe_expert_token_weights.py.
        config.pipeline = 2;
        config.expert_token_weights = true;
        let digest: String =
            config.semantic_profile_hash().iter().map(|byte| format!("{byte:02x}")).collect();
        assert_eq!(digest, "f51de8a095c0fa428c5483c7921da805bb8b3cd2736fe19fdd03f47e4f733913");
        // A manifest-only final cut appends its own domain; Python vector in
        // tests/test_sync_fragment_boundary.py.
        config.expert_token_weights = false;
        config.final_cut_manifest_only = true;
        let digest: String =
            config.semantic_profile_hash().iter().map(|byte| format!("{byte:02x}")).collect();
        assert_ne!(config.semantic_profile_hash(), original);
        assert_eq!(digest, FINAL_CUT_MANIFEST_ONLY_VECTOR);
        // Carried deltas answering their round append their own domain;
        // Python vector in tests/test_sync_fragment_boundary.py.
        config.final_cut_manifest_only = false;
        config.carry_answers_round = true;
        let digest: String =
            config.semantic_profile_hash().iter().map(|byte| format!("{byte:02x}")).collect();
        assert_ne!(config.semantic_profile_hash(), original);
        assert_eq!(digest, CARRY_ANSWERS_ROUND_VECTOR);
        config.carry_answers_round = false;
        config.final_cut_manifest_only = true;
        // A grace floor appends its own block; off keeps the hash. Python
        // vector in tests/test_sync_grace_floor.py.
        config.final_cut_manifest_only = false;
        config.grace_arrival_quantile = 0.0;
        config.grace_min_ms = 0;
        assert_eq!(config.semantic_profile_hash(), original);
        config.grace_min_ms = 15_000;
        config.grace_arrival_quantile = 0.9;
        let digest: String =
            config.semantic_profile_hash().iter().map(|byte| format!("{byte:02x}")).collect();
        assert_eq!(digest, GRACE_FLOOR_VECTOR);
        config.grace_min_ms = 0;
        assert_ne!(config.semantic_profile_hash(), original);
        // So does a terminal grace (same Python test file).
        config.grace_arrival_quantile = 0.0;
        assert_eq!(config.semantic_profile_hash(), original);
        config.terminal_grace_ms = 120_000;
        let digest: String =
            config.semantic_profile_hash().iter().map(|byte| format!("{byte:02x}")).collect();
        assert_eq!(digest, TERMINAL_GRACE_VECTOR);
    }

    #[test]
    fn delayed_nesterov_profile_hash_matches_the_python_canonical_vector() {
        // Python: tests/test_rl_inter_island_contract.py (DELAYED_NESTEROV_4).
        let mut config = round_test_config(8);
        config.learners = 2;
        config.quorum = 2;
        config.grace_gamma = 0.8;
        config.grace_tau = 2.0;
        config.pipeline = 2;
        config.sync_interval_steps = 24.0;
        config.quorum_timeout_s = 900;
        config.final_ack_timeout_s = 900;
        config.outer_lr = 0.7;
        config.outer_momentum = 0.9;
        config.checkpoint_path = Some(std::path::PathBuf::from("/ignored/actor.ckpt"));
        config.checkpoint_every = 1;
        config.mark_final_checkpoint = true;
        config.require_profile_binding = true;
        config.outer_delayed_nesterov_period = Some(4);
        let digest = config
            .semantic_profile_hash()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        assert_eq!(
            digest,
            "2bf20f25b4d40d6d3db1d91e38d199e0347f9dace3fc481a2948fa7f1c99f126"
        );
    }

    #[test]
    fn fixed_roster_round_needs_every_learner_and_adds_no_extra_wait() {
        // Strict fixed roster: quorum == learners, grace 0.
        let first = member(0, 10);
        let second = member(1, 20);
        let mut round = test_round(vec![first, second]);
        round.quorum_size = 2;
        round.quorum_deadline = Instant::now() + Duration::from_secs(3600);
        round.pushes.insert(first, test_push(5));
        // One of two arrived: keep waiting (no capacity-fraction step).
        assert_eq!(round_action(&round, Instant::now()), RoundAction::Wait);
        round.pushes.insert(second, test_push(5));
        // Arrived == learners: complete at once, an hour before the deadline.
        assert_eq!(round_action(&round, Instant::now()), RoundAction::Complete);
    }

    #[test]
    fn fixed_roster_round_timeout_never_merges_a_partial_quorum() {
        let first = member(0, 10);
        let mut round = test_round(vec![first, member(1, 20)]);
        round.quorum_size = 2;
        round.pushes.insert(first, test_push(5));
        round.quorum_deadline = Instant::now() - Duration::from_millis(1);
        assert_eq!(round_action(&round, Instant::now()), RoundAction::Restart);
        assert!(next_committable_round(&[round], Instant::now()).is_none());
    }

    #[test]
    fn fixed_roster_round_rejects_a_late_delta_without_carrying_it() {
        let only = member(0, 10);
        let mut rounds = vec![test_round(vec![only])];
        assert_eq!(
            route_push(&mut rounds, only, test_exact_push(1, 4), Some(0), true),
            PushDisposition::StaleBase
        );
        assert!(rounds[0].pushes.is_empty());
    }

    fn sweep_test_config(fragments: u32, total_steps: u64) -> Config {
        let mut config = round_test_config(total_steps);
        config.policy_sweep_fragments = Some(fragments);
        config.checkpoint_path = Some(std::path::PathBuf::from("policy-sweep-test.ckpt"));
        config.checkpoint_every = 1;
        config.resume = true;
        config
    }

    #[test]
    fn sharded_head_takes_membership_and_delayed_nesterov_but_not_sweeps() {
        let mut sharded = round_test_config(8);
        sharded.shard = crate::shard::ShardPlan::new(1, 2).unwrap();
        assert!(validate_config(&sharded).is_ok());
        sharded.learners = 2;
        sharded.membership.lease = Some(Duration::from_secs(5));
        sharded.membership.soft_deadline = Some(Duration::from_secs(30));
        sharded.membership.quorum_rule =
            crate::membership::QuorumRule::Capacity { theta: 0.5, q_min: 1 };
        sharded.outer_delayed_nesterov_period = Some(4);
        assert!(validate_config(&sharded).is_ok());
        let mut sweep = sweep_test_config(2, 4);
        sweep.shard = sharded.shard;
        assert!(format!("{:#}", validate_config(&sweep).unwrap_err())
            .contains("does not support --policy-sweep-fragments"));
    }

    #[test]
    fn policy_sweep_static_profile_is_strict_and_legacy_profile_is_unchanged() {
        assert!(validate_config(&round_test_config(3)).is_ok());
        assert!(validate_config(&sweep_test_config(2, 4)).is_ok());

        let mut invalid = sweep_test_config(0, 4);
        assert!(
            format!("{:#}", validate_config(&invalid).unwrap_err()).contains("must be positive")
        );

        invalid = sweep_test_config(2, 0);
        assert!(format!("{:#}", validate_config(&invalid).unwrap_err())
            .contains("requires positive --total-steps"));

        let mut streamed = sweep_test_config(2, 4);
        streamed.pipeline = 2;
        streamed.async_checkpoint = true;
        assert!(validate_config(&streamed).is_ok());
        for pipeline in [0, 3] {
            invalid = sweep_test_config(2, 4);
            invalid.pipeline = pipeline;
            assert!(format!("{:#}", validate_config(&invalid).unwrap_err())
                .contains("requires --pipeline between 1 and the fragment count"));
        }
        let mut legacy_async = round_test_config(3);
        legacy_async.async_checkpoint = true;
        assert!(format!("{:#}", validate_config(&legacy_async).unwrap_err())
            .contains("--async-checkpoint requires --policy-sweep-fragments"));
        invalid = sweep_test_config(2, 4);
        invalid.async_checkpoint = true;
        invalid.learner_budget_steps = Some(1);
        assert!(format!("{:#}", validate_config(&invalid).unwrap_err())
            .contains("does not support --learner-budget-steps"));
        // Async persistence is not semantic: the profile hash ignores it.
        let mut hashed = sweep_test_config(2, 4);
        let before = hashed.semantic_profile_hash();
        hashed.async_checkpoint = true;
        assert_eq!(before, hashed.semantic_profile_hash());

        invalid = sweep_test_config(3, 4);
        assert!(
            format!("{:#}", validate_config(&invalid).unwrap_err()).contains("must be divisible")
        );

        for mutate in [
            |config: &mut Config| config.max_base_lag = None,
            |config: &mut Config| {
                config.learners = 2;
                config.quorum = 1;
            },
            |config: &mut Config| config.grace_ms = 1,
        ] {
            invalid = sweep_test_config(2, 4);
            mutate(&mut invalid);
            assert!(format!("{:#}", validate_config(&invalid).unwrap_err())
                .contains("strict fixed roster"));
        }

        invalid = sweep_test_config(2, 4);
        invalid.delta_correction = true;
        assert!(format!("{:#}", validate_config(&invalid).unwrap_err())
            .contains("requires --delta-correction none"));

        invalid = sweep_test_config(2, 4);
        invalid.learner_weight = LearnerWeight::Tokens2OverSteps;
        assert!(format!("{:#}", validate_config(&invalid).unwrap_err())
            .contains("requires --learner-weight equal"));

        for mutate in [
            |config: &mut Config| config.checkpoint_path = None,
            |config: &mut Config| config.checkpoint_every = 0,
            |config: &mut Config| config.checkpoint_every = 3,
        ] {
            invalid = sweep_test_config(2, 4);
            mutate(&mut invalid);
            assert!(format!("{:#}", validate_config(&invalid).unwrap_err())
                .contains("requires --checkpoint-path"));
        }
        // Sweep-aligned checkpoint intervals are accepted.
        let mut interval = sweep_test_config(2, 4);
        interval.checkpoint_every = 4;
        assert!(validate_config(&interval).is_ok());
        assert!(persist_before_broadcast(&interval, 4));
        assert!(!persist_before_broadcast(&interval, 2));
        assert!(persist_before_broadcast(&sweep_test_config(2, 4), 1));
    }

    #[test]
    fn policy_sweep_first_start_needs_no_resume_and_resume_needs_a_file() {
        // A fresh sweep starts without --resume (no checkpoint exists yet).
        let mut fresh = sweep_test_config(2, 4);
        fresh.resume = false;
        assert!(validate_config(&fresh).is_ok());
        assert!(check_resume_checkpoint(&fresh).is_ok());

        let directory = std::env::temp_dir().join(format!(
            "yeto-sweep-resume-file-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let checkpoint = directory.join("state.ckpt");

        // --resume with a missing file still fails (sweep and non-sweep).
        let mut sweep = sweep_test_config(2, 4);
        sweep.checkpoint_path = Some(checkpoint.clone());
        let mut legacy = round_test_config(3);
        legacy.checkpoint_path = Some(checkpoint.clone());
        legacy.resume = true;
        for config in [&sweep, &legacy] {
            assert!(format!("{:#}", check_resume_checkpoint(config).unwrap_err())
                .contains("does not exist or is not a file"));
        }

        // A restart with --resume and a checkpoint file is accepted.
        std::fs::write(&checkpoint, b"x").unwrap();
        assert!(check_resume_checkpoint(&sweep).is_ok());
        assert!(check_resume_checkpoint(&legacy).is_ok());
        std::fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn policy_sweep_must_equal_the_decoded_layout_fragment_count() {
        let layout = Layout {
            fragments: vec![
                crate::state::FragmentInfo {
                    merge_mode: crate::state::MERGE_AVG,
                    tensor_numels: vec![1],
                    tensor_shapes: None,
                },
                crate::state::FragmentInfo {
                    merge_mode: crate::state::MERGE_AVG,
                    tensor_numels: vec![1],
                    tensor_shapes: None,
                },
            ],
        };
        let group = test_group_with_layout(member(0, 1), layout);
        assert!(new_state_for(&group, &sweep_test_config(2, 4)).is_ok());
        let error = new_state_for(&group, &sweep_test_config(1, 4))
            .err()
            .unwrap();
        assert!(format!("{error:#}").contains("decoded layout has 2 fragments"));
    }

    #[test]
    fn generic_streaming_restart_requires_the_exact_session_contract() {
        let directory = std::env::temp_dir().join(format!(
            "yeto-generic-stream-resume-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let checkpoint = directory.join("state.ckpt");
        let layout = Layout {
            fragments: vec![crate::state::FragmentInfo {
                merge_mode: crate::state::MERGE_AVG,
                tensor_numels: vec![2],
                tensor_shapes: None,
            }],
        };
        let config = round_test_config(3);

        let first_group = test_group_with_session(member(0, 1), layout.clone(), [3; 32], [4; 32]);
        let mut before_restart = new_state_for(&first_group, &config).unwrap();
        assert_eq!(before_restart.policy_sweep_fragments, None);
        assert_eq!(before_restart.session_contract_hash, Some([4; 32]));
        before_restart.init_fragment(0, vec![1.0, -2.0]).unwrap();
        before_restart.global_step = 2;
        before_restart.versions[0] = 2;
        before_restart.record_merge(0, 5, 1234);
        before_restart.save_checkpoint(&checkpoint).unwrap();

        let matching_group =
            test_group_with_session(member(0, 2), layout.clone(), [3; 32], [4; 32]);
        let mut recovered = new_state_for(&matching_group, &config).unwrap();
        recovered.load_checkpoint(&checkpoint).unwrap();
        assert_eq!(recovered.global_step, 2);
        assert_eq!(recovered.versions, vec![2]);
        assert_eq!(recovered.params, before_restart.params);
        assert_eq!(recovered.ledger.get(&0).unwrap().tokens, 1234);

        let mismatched_group = test_group_with_session(member(0, 2), layout, [3; 32], [5; 32]);
        let mut mismatched = new_state_for(&mismatched_group, &config).unwrap();
        let error = mismatched.load_checkpoint(&checkpoint).unwrap_err();
        assert!(format!("{error:#}").contains("session contract hash does not match"));

        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn policy_sweep_pushes_bind_fragment_steps_to_one_logical_local_step() {
        for (global_step, local_step) in [(1, 1), (2, 1), (3, 1), (4, 2), (6, 2)] {
            let push = Push {
                learner_id: 0,
                fragment_id: ((global_step - 1) % 3) as u32,
                global_step,
                round_attempt: 1,
                base_version: 0,
                local_step,
                c_steps: 1,
                c_tokens: 99,
                outer_gradient: vec![1.0],
                tensor_scales: None,
                wire: None,
                transfer: PushTransfer::default(),
            };
            validate_policy_sweep_push(&push, 3).unwrap();
        }

        let mut bad_local_step = test_exact_push(0, 5);
        bad_local_step.global_step = 4;
        bad_local_step.local_step = 1;
        assert!(format!(
            "{:#}",
            validate_policy_sweep_push(&bad_local_step, 3).unwrap_err()
        )
        .contains("requires local_step 2"));

        let mut bad_c_steps = bad_local_step;
        bad_c_steps.local_step = 2;
        bad_c_steps.c_steps = 2;
        assert!(format!(
            "{:#}",
            validate_policy_sweep_push(&bad_c_steps, 3).unwrap_err()
        )
        .contains("requires c_steps=1"));
    }

    #[test]
    fn policy_sweep_resume_mapping_is_deterministic_mid_sweep() {
        let expected = [
            [0, 0, 0],
            [1, 0, 0],
            [1, 2, 0],
            [1, 2, 3],
            [4, 2, 3],
            [4, 5, 3],
            [4, 5, 6],
        ];
        for (global_step, versions) in expected.into_iter().enumerate() {
            let actual = [
                expected_sweep_fragment_version(global_step as u64, 0, 3),
                expected_sweep_fragment_version(global_step as u64, 1, 3),
                expected_sweep_fragment_version(global_step as u64, 2, 3),
            ];
            assert_eq!(actual, versions);
        }

        let layout = Layout {
            fragments: (0..3)
                .map(|_| crate::state::FragmentInfo {
                    merge_mode: crate::state::MERGE_AVG,
                    tensor_numels: vec![1],
                    tensor_shapes: None,
                })
                .collect(),
        };
        let mut state = GlobalState::new(layout, 1.0, 0.0, DTYPE_F32).unwrap();
        state.policy_sweep_fragments = Some(3);
        state.session_contract_hash = Some([2; 32]);
        for fragment in 0..3 {
            state.init_fragment(fragment, vec![0.0]).unwrap();
        }
        state.global_step = 2;
        state.versions = vec![1, 2, 0];
        for learner_id in 0..2 {
            state.record_fragment_merge(learner_id, 1, 50, false);
            state.record_fragment_merge(learner_id, 1, 50, false);
        }
        let mut config = sweep_test_config(3, 6);
        config.learners = 2;
        config.quorum = 2;
        validate_resumed_policy_sweep(&config, &state).unwrap();

        state.ledger.get_mut(&0).unwrap().steps = 1;
        assert!(format!(
            "{:#}",
            validate_resumed_policy_sweep(&config, &state).unwrap_err()
        )
        .contains("expected merges=2 steps=0"));
    }

    fn terminal_test_round(step: u64, member: Member) -> Round {
        Round {
            t: step,
            p: 0,
            base_version: 0,
            attempt: 1,
            pull: bytes::Bytes::new(),
            started: Instant::now(),
            expected_members: vec![member],
            quorum_deadline: Instant::now(),
            grace_deadline: None,
            quorum_size: 1,
            capacity_quorum: None,
            soft_deadline: None,
            soft_min: 1,
            quorum_ms: Some(0),
            grace_ms: Some(0),
            fold: None,
            carried: Vec::new(),
            carry_answers: false,
            refused_ahead: Vec::new(),
            carry_refused: Vec::new(),
            refused_other: Vec::new(),
            carry_heirs: Vec::new(),
            carry_window: false,
            deadline_merge: false,
            excused: Vec::new(),
            pushes: HashMap::from([(
                member,
                Push {
                    learner_id: member.learner_id,
                    fragment_id: 0,
                    global_step: step,
                    round_attempt: 1,
                    base_version: 0,
                    local_step: step,
                    c_steps: 1,
                    c_tokens: 1,
                    outer_gradient: vec![0.25; 4],
                    tensor_scales: None,
                    wire: None,
                    transfer: PushTransfer::default(),
                },
            )]),
        }
    }

    fn two_fragment_sweep_state() -> GlobalState {
        let layout = Layout {
            fragments: (0..2)
                .map(|_| crate::state::FragmentInfo {
                    merge_mode: crate::state::MERGE_AVG,
                    tensor_numels: vec![1],
                    tensor_shapes: None,
                })
                .collect(),
        };
        let mut state =
            GlobalState::new_with_layout_fingerprint(layout, 1.0, 0.0, DTYPE_F32, [3; 32]).unwrap();
        state.policy_sweep_fragments = Some(2);
        state.session_contract_hash = Some([3; 32]);
        state.init_fragment(0, vec![0.0]).unwrap();
        state.init_fragment(1, vec![0.0]).unwrap();
        state
    }

    fn three_fragment_sweep_state() -> GlobalState {
        let layout = Layout {
            fragments: (0..3)
                .map(|_| crate::state::FragmentInfo {
                    merge_mode: crate::state::MERGE_AVG,
                    tensor_numels: vec![1],
                    tensor_shapes: None,
                })
                .collect(),
        };
        let mut state =
            GlobalState::new_with_layout_fingerprint(layout, 1.0, 0.0, DTYPE_F32, [4; 32]).unwrap();
        state.policy_sweep_fragments = Some(3);
        state.session_contract_hash = Some([4; 32]);
        for fragment in 0..3 {
            state.init_fragment(fragment, vec![0.0]).unwrap();
        }
        state
    }

    fn sweep_test_round(
        step: u64,
        fragment: usize,
        policy_round: u64,
        c_tokens: u64,
        member: Member,
    ) -> Round {
        Round {
            t: step,
            p: fragment,
            base_version: 0,
            attempt: 1,
            pull: bytes::Bytes::new(),
            started: Instant::now(),
            expected_members: vec![member],
            quorum_deadline: Instant::now(),
            grace_deadline: None,
            quorum_size: 1,
            capacity_quorum: None,
            soft_deadline: None,
            soft_min: 1,
            quorum_ms: Some(0),
            grace_ms: Some(0),
            fold: None,
            carried: Vec::new(),
            carry_answers: false,
            refused_ahead: Vec::new(),
            carry_refused: Vec::new(),
            refused_other: Vec::new(),
            carry_heirs: Vec::new(),
            carry_window: false,
            deadline_merge: false,
            excused: Vec::new(),
            pushes: HashMap::from([(
                member,
                Push {
                    learner_id: member.learner_id,
                    fragment_id: fragment as u32,
                    global_step: step,
                    round_attempt: 1,
                    base_version: 0,
                    local_step: policy_round,
                    c_steps: 1,
                    c_tokens,
                    outer_gradient: vec![0.25],
                    tensor_scales: None,
                    wire: None,
                    transfer: PushTransfer::default(),
                },
            )]),
        }
    }

    fn two_learner_sweep_round(step: u64) -> Round {
        let policy_round = step.div_ceil(3);
        let fragment = ((step - 1) % 3) as usize;
        let base_version = step.saturating_sub(3);
        let members = [member(0, 30), member(1, 31)];
        let pushes = members
            .into_iter()
            .map(|member| {
                (
                    member,
                    Push {
                        learner_id: member.learner_id,
                        fragment_id: fragment as u32,
                        global_step: step,
                        round_attempt: 1,
                        base_version,
                        local_step: policy_round,
                        c_steps: 1,
                        c_tokens: u64::from(member.learner_id + 1) * policy_round * 100,
                        outer_gradient: vec![policy_round as f32 + 2.0 * member.learner_id as f32],
                        tensor_scales: None,
                        wire: None,
                        transfer: PushTransfer::default(),
                    },
                )
            })
            .collect();
        Round {
            t: step,
            p: fragment,
            base_version,
            attempt: 1,
            pull: bytes::Bytes::new(),
            started: Instant::now(),
            expected_members: members.to_vec(),
            quorum_deadline: Instant::now(),
            grace_deadline: None,
            quorum_size: 2,
            capacity_quorum: None,
            soft_deadline: None,
            soft_min: 1,
            quorum_ms: Some(0),
            grace_ms: Some(0),
            fold: None,
            carried: Vec::new(),
            carry_answers: false,
            refused_ahead: Vec::new(),
            carry_refused: Vec::new(),
            refused_other: Vec::new(),
            carry_heirs: Vec::new(),
            carry_window: false,
            deadline_merge: false,
            excused: Vec::new(),
            pushes,
        }
    }

    fn two_fragment_streaming_state() -> GlobalState {
        let layout = Layout {
            fragments: (0..2)
                .map(|_| crate::state::FragmentInfo {
                    merge_mode: crate::state::MERGE_AVG,
                    tensor_numels: vec![1],
                    tensor_shapes: None,
                })
                .collect(),
        };
        let mut state = GlobalState::new(layout, 1.0, 0.0, DTYPE_F32).unwrap();
        state.init_fragment(0, vec![0.0]).unwrap();
        state.init_fragment(1, vec![0.0]).unwrap();
        state
    }

    #[test]
    fn pipelined_scheduler_commits_only_the_oldest_ready_round() {
        let learner = member(0, 30);
        let mut oldest = sweep_test_round(1, 0, 1, 1, learner);
        oldest.pushes.clear();
        oldest.quorum_deadline = Instant::now() + CAP;
        let later = sweep_test_round(2, 1, 2, 1, learner);
        let mut rounds = vec![later, oldest];

        assert_eq!(next_committable_round(&rounds, Instant::now()), None);

        rounds[1] = sweep_test_round(1, 0, 1, 1, learner);
        assert_eq!(next_committable_round(&rounds, Instant::now()), Some(1));
        rounds.remove(1);
        assert_eq!(next_committable_round(&rounds, Instant::now()), Some(0));
    }

    fn chunked_inner_type(frame: &OutFrame) -> u8 {
        assert_eq!(frame.msg_type, MSG_CHUNK);
        assert_eq!(frame.parts.len(), 2);
        frame.parts[1][4]
    }

    fn resend_test_state(fragments: usize) -> GlobalState {
        let layout = Layout {
            fragments: (0..fragments)
                .map(|_| crate::state::FragmentInfo {
                    merge_mode: crate::state::MERGE_AVG,
                    tensor_numels: vec![4],
                    tensor_shapes: None,
                })
                .collect(),
        };
        let mut state = GlobalState::new(layout, 1.0, 0.0, DTYPE_F32).unwrap();
        for p in 0..fragments {
            state.init_fragment(p, vec![p as f32; 4]).unwrap();
        }
        state
    }

    /// (fragment, version, first value) of one BCAST_FRAGMENT chunk.
    fn resent_fragment(frame: &OutFrame) -> (u32, u64, f32) {
        assert_eq!(chunked_inner_type(frame), MSG_BCAST_FRAGMENT);
        let inner = &frame.parts[1];
        (
            u32::from_le_bytes(inner[13..17].try_into().unwrap()),
            u64::from_le_bytes(inner[17..25].try_into().unwrap()),
            f32::from_le_bytes(inner[25..29].try_into().unwrap()),
        )
    }

    /// Poll `take_due` (as the scheduler does) until it returns a tail or
    /// `ready` holds.
    async fn poll_due(
        resends: &mut BulkResends,
        registry: &Registry,
        st: &GlobalState,
        ready: impl Fn(&BulkResends) -> bool,
    ) -> Vec<DueTail> {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let due = resends.take_due(registry, st);
            if !due.is_empty() || ready(resends) || Instant::now() > deadline {
                return due;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    /// The scheduler only offers; a forwarder sends at the link's
    /// pace, and a version published while the link is full replaces the
    /// pending one. The tail runs once the versions owed at the
    /// start are handed over, although a later publication is still pending;
    /// the learner stays on its forwarder (publications are offered to it)
    /// until nothing is pending.
    #[tokio::test]
    async fn background_resend_tail_runs_at_the_start_versions_and_later_ones_follow() {
        let mut st = resend_test_state(3);
        let learner = member(1, 7);
        // Queue of one frame: each further fragment waits for the reader.
        let (control, mut frames) = mpsc::channel(1);
        let group = test_group_with_control(learner, control);
        let registry = registry_with_group(group.clone());
        let mut resends = BulkResends::new();
        resends.start(&registry, &st, learner, group.clone(), 0..3, ResendTail::Recovery { replayed: 3 });
        assert!(resends.holds(learner) && registry.lock().unwrap().resends.contains_key(&learner));
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(resends.take_due(&registry, &st).is_empty(), "the link has taken one fragment only");
        // Merges publish fragment 2 (still owed: its pending entry gets the
        // newer version) and fragment 0 (already handed over at version 0).
        let conn = registry.lock().unwrap().resends[&learner].clone();
        st.versions[2] = 5;
        st.params[2] = Arc::new(vec![9.0; 4]);
        conn.offer(2, st.versions[2], st.params[2].clone());
        st.versions[0] = 6;
        st.params[0] = Arc::new(vec![8.0; 4]);
        conn.offer(0, st.versions[0], st.params[0].clone());
        let mut got = Vec::new();
        for _ in 0..2 {
            got.push(resent_fragment(&frames.recv().await.unwrap()));
        }
        assert_eq!(got, vec![(0, 0, 0.0), (1, 0, 1.0)]);
        // Fragment 2's version 5 is in the queue and fragment 0's version 6
        // waits for the reader: every owed version is handed over.
        let due = poll_due(&mut resends, &registry, &st, |_| false).await;
        assert!(matches!(due.as_slice(), [DueTail::Recovery { replayed: 3, .. }]));
        assert!(!resends.holds(learner), "the learner joins rounds again after its tail");
        assert!(registry.lock().unwrap().resends.contains_key(&learner), "it keeps its forwarder");
        // After its tail the resend belongs to the current generation (the
        // promoted island), no longer to the recovering one.
        assert!(resends.drop_superseded(&registry).is_empty());
        // A later publication still goes to the forwarder.
        st.versions[1] = 8;
        st.params[1] = Arc::new(vec![7.0; 4]);
        conn.offer(1, st.versions[1], st.params[1].clone());
        for _ in 0..3 {
            got.push(resent_fragment(&frames.recv().await.unwrap()));
        }
        assert_eq!(got[2..], [(2, 5, 9.0), (0, 6, 8.0), (1, 8, 7.0)]);
        // Nothing pending: the resend is removed (publications go inline) and
        // no second tail runs.
        assert!(poll_due(&mut resends, &registry, &st, BulkResends::is_empty).await.is_empty());
        assert!(resends.is_empty() && !registry.lock().unwrap().resends.contains_key(&learner));
        let state = conn.state.lock().unwrap();
        assert_eq!((state.sent, state.pending.coalesced, state.error.is_none()), (5, 1, true));
        drop(state);
        // The stale version 0 of fragment 2 never went out.
        assert!(frames.try_recv().is_err());
    }

    /// A catch-up tail records, as the learner's catch-up floor,
    /// the versions handed over (older than the current ones where a newer
    /// version is still pending). A second catch-up after the tail ran owes
    /// its tail again; after its tail a resend belongs to the current
    /// generation.
    #[tokio::test]
    async fn background_catch_up_floor_second_tail_and_owner_after_the_tail() {
        let mut st = resend_test_state(3);
        let learner = member(3, 4);
        let (control, mut frames) = mpsc::channel(1);
        let group = test_group_with_control(learner, control);
        let registry = registry_with_group(group.clone());
        let mut resends = BulkResends::new();
        resends.start(&registry, &st, learner, group.clone(), 0..2, ResendTail::CatchUp(CatchUpTail::REJOIN));
        let conn = registry.lock().unwrap().resends[&learner].clone();
        let mut publish = |st: &mut GlobalState, p: usize, version: u64| {
            st.versions[p] = version;
            st.params[p] = Arc::new(vec![version as f32; 4]);
            conn.offer(p, version, st.params[p].clone());
        };
        // Fragment 0 is in the queue; fragment 1 waits for the reader.
        tokio::time::sleep(Duration::from_millis(50)).await;
        // Fragment 2 is not owed; fragment 0 was handed over at version 0.
        publish(&mut st, 2, 2);
        publish(&mut st, 0, 3);
        assert_eq!(resent_fragment(&frames.recv().await.unwrap()), (0, 0, 0.0));
        // Fragment 1 (owed) is in the queue; fragment 2 is sent next and
        // fragment 0's version 3 still waits.
        let due = poll_due(&mut resends, &registry, &st, |_| false).await;
        let [DueTail::CatchUp { tail, floor, .. }] = due.as_slice() else { panic!("one catch-up tail") };
        assert_eq!((*tail, &floor[..2]), (CatchUpTail::REJOIN, &[0, 0][..]));
        assert!(!resends.holds(learner) && resends.drop_superseded(&registry).is_empty());
        // The disconnect of an older generation asks for a rebind: the
        // versions still pending are owed again.
        resends.start(&registry, &st, learner, group.clone(), 0..2, ResendTail::CatchUp(CatchUpTail::REBIND));
        assert!(resends.holds(learner));
        assert_eq!(resent_fragment(&frames.recv().await.unwrap()), (1, 0, 1.0));
        publish(&mut st, 1, 4);
        assert_eq!(resent_fragment(&frames.recv().await.unwrap()), (2, 2, 2.0));
        // Fragment 0's version 3 is in the queue; fragment 1's version 4 is
        // not owed and waits for the reader.
        let due = poll_due(&mut resends, &registry, &st, |_| false).await;
        assert!(matches!(due.as_slice(), [DueTail::CatchUp { tail: CatchUpTail::REBIND, .. }]));
        assert!(!resends.is_empty() && !resends.holds(learner));
        // A newer generation now owns the learner: the resend is dropped.
        registry.lock().unwrap().register_group(test_group(member(3, 5)), Instant::now()).unwrap();
        assert_eq!(resends.drop_superseded(&registry), vec![learner]);
        assert!(resends.is_empty() && registry.lock().unwrap().resends.is_empty());
    }

    /// A catch-up for a generation that is no longer current is stopped
    /// without its tail; a second catch-up for the same generation only adds
    /// its tail; a failed stream ends the resend and its tail still runs.
    #[tokio::test]
    async fn background_resend_superseded_merged_and_failed() {
        let st = resend_test_state(2);
        let old = member(2, 1);
        let (control, frames) = mpsc::channel(1);
        let group = test_group_with_control(old, control);
        let registry = registry_with_group(group.clone());
        let mut resends = BulkResends::new();
        resends.start(&registry, &st, old, group.clone(), 0..2, ResendTail::CatchUp(CatchUpTail::REJOIN));
        resends.start(&registry, &st, old, group.clone(), 0..2, ResendTail::CatchUp(CatchUpTail::REBIND));
        assert_eq!(resends.entries.len(), 1);
        assert_eq!(resends.entries[0].tail, Some(ResendTail::CatchUp(CatchUpTail { rejoin: true, rebind: true })));
        assert!(resends.drop_superseded(&registry).is_empty());
        let newer = member(2, 2);
        registry.lock().unwrap().register_group(test_group(newer), Instant::now()).unwrap();
        assert_eq!(resends.drop_superseded(&registry), vec![old]);
        assert!(resends.is_empty() && registry.lock().unwrap().resends.is_empty());
        drop(frames);

        // Closed link: the forwarder ends with the error; the tail is due and
        // the resend is removed.
        let (control, frames) = mpsc::channel(1);
        drop(frames);
        let group = test_group_with_control(newer, control);
        resends.start(&registry, &st, newer, group, 0..2, ResendTail::CatchUp(CatchUpTail::REJOIN));
        let conn = registry.lock().unwrap().resends[&newer].clone();
        let due = poll_due(&mut resends, &registry, &st, |_| false).await;
        assert!(matches!(due.as_slice(), [DueTail::CatchUp { tail: CatchUpTail::REJOIN, .. }]));
        assert!(resends.is_empty() && registry.lock().unwrap().resends.is_empty());
        assert!(conn.state.lock().unwrap().error.is_some());
    }

    /// Two learners on one-frame queues (`test_group_with_control`): the
    /// fast one is read at once, the slow one is read by the test.
    fn slow_downlink_registry(fast_queue: usize) -> (Registry, mpsc::Receiver<OutFrame>, mpsc::Receiver<OutFrame>, Member) {
        let (fast_tx, fast_rx) = mpsc::channel(fast_queue);
        let (slow_tx, slow_rx) = mpsc::channel(1);
        let slow = member(1, 1);
        let registry = registry_with_group(test_group_with_control(member(0, 1), fast_tx));
        registry
            .lock()
            .unwrap()
            .register_group(test_group_with_control(slow, slow_tx), Instant::now())
            .unwrap();
        (registry, fast_rx, slow_rx, slow)
    }

    async fn broadcast_now(cfg: &Config, st: &GlobalState, registry: &Registry, bulk: &mut BulkResends, p: usize) {
        let cutoff = BudgetCutoff::new(false, Duration::ZERO);
        tokio::time::timeout(Duration::from_secs(2), broadcast_round(cfg, st, registry, bulk, p, &cutoff))
            .await
            .expect("a broadcast never waits on a learner's link")
            .unwrap();
    }

    /// A broadcast that does not fit in a
    /// learner's send queue goes to its forwarder instead of holding the
    /// scheduler. The learner keeps joining rounds; versions published while
    /// its link is full coalesce (the newest wins, none goes out of order);
    /// once nothing is pending it is served inline again.
    /// `--inline-broadcast` waits on the full queue (the old behavior).
    #[tokio::test]
    async fn slow_downlink_goes_to_its_forwarder_and_back_inline() {
        let cfg = round_test_config(1000);
        let mut st = resend_test_state(2);
        let (registry, mut fast_rx, mut slow_rx, slow) = slow_downlink_registry(64);
        let mut bulk = BulkResends::new();
        let publish = |st: &mut GlobalState, p: usize, version: u64| {
            st.versions[p] = version;
            st.params[p] = Arc::new(vec![version as f32; 4]);
        };
        // Version 1 of fragment 0 fits both queues: inline.
        publish(&mut st, 0, 1);
        broadcast_now(&cfg, &st, &registry, &mut bulk, 0).await;
        assert!(bulk.is_empty());
        // The slow queue is full: fragment 1's version 2 goes to the slow
        // learner's forwarder; the call does not wait.
        publish(&mut st, 1, 2);
        broadcast_now(&cfg, &st, &registry, &mut bulk, 1).await;
        assert!(registry.lock().unwrap().resends.contains_key(&slow));
        assert!(!bulk.holds(slow), "a slow learner still joins rounds");
        // Two more versions while its link is full: version 4 replaces 3.
        tokio::time::sleep(Duration::from_millis(20)).await;
        publish(&mut st, 1, 3);
        broadcast_now(&cfg, &st, &registry, &mut bulk, 1).await;
        publish(&mut st, 1, 4);
        broadcast_now(&cfg, &st, &registry, &mut bulk, 1).await;
        let mut fast = Vec::new();
        while let Ok(frame) = fast_rx.try_recv() {
            fast.push(resent_fragment(&frame));
        }
        assert_eq!(fast, vec![(0, 1, 1.0), (1, 2, 2.0), (1, 3, 3.0), (1, 4, 4.0)]);
        let mut slow_got = Vec::new();
        for _ in 0..3 {
            slow_got.push(resent_fragment(&slow_rx.recv().await.unwrap()));
        }
        assert_eq!(slow_got, vec![(0, 1, 1.0), (1, 2, 2.0), (1, 4, 4.0)]);
        // Nothing pending: the forwarder is removed, the next broadcast is
        // inline (no new forwarder).
        assert!(poll_due(&mut bulk, &registry, &st, BulkResends::is_empty).await.is_empty());
        assert!(bulk.is_empty() && registry.lock().unwrap().resends.is_empty());
        publish(&mut st, 0, 5);
        broadcast_now(&cfg, &st, &registry, &mut bulk, 0).await;
        assert!(bulk.is_empty());
        assert_eq!(resent_fragment(&slow_rx.recv().await.unwrap()), (0, 5, 5.0));
        assert!(slow_rx.try_recv().is_err(), "version 3 never went out");

        // Old behavior: the scheduler waits on the full queue.
        let mut inline = round_test_config(1000);
        inline.inline_broadcast = true;
        publish(&mut st, 1, 6);
        broadcast_now(&inline, &st, &registry, &mut bulk, 1).await;
        publish(&mut st, 0, 7);
        let cutoff = BudgetCutoff::new(false, Duration::ZERO);
        let waited = tokio::time::timeout(
            Duration::from_millis(200),
            broadcast_round(&inline, &st, &registry, &mut bulk, 0, &cutoff),
        )
        .await;
        assert!(waited.is_err(), "--inline-broadcast waits on the slow link");
    }

    /// `try_send_tensor_now` reserves every chunk's slot on the
    /// stream the round-robin puts it on, queues the same frames as
    /// `send_tensor_large`, and queues nothing when one stream is full.
    #[tokio::test]
    async fn try_send_tensor_now_reserves_each_stream_and_queues_the_same_frames() {
        let (control, _control_rx) = mpsc::channel(4);
        let mut receivers = Vec::new();
        let mut streams = HashMap::new();
        for index in 0..3u16 {
            let (sender, receiver) = mpsc::channel(3);
            streams.insert(index, sender);
            receivers.push(receiver);
        }
        let group = Group {
            member: member(0, 1),
            dtype: DTYPE_F32,
            layout: Layout { fragments: Vec::new() },
            layout_fingerprint: [0; 32],
            session_contract_hash: [0; 32],
            num_streams: 3,
            max_init_payload: 0,
            max_push_payload: 0,
            expert_tokens: false,
            max_chunked_inner: u64::MAX,
            control,
            data: Mutex::new(streams),
            msg_id: AtomicU64::new(0),
            rr: AtomicUsize::new(1),
            reasm: Mutex::new(HashMap::new()),
            wire: Arc::new(WireCounter::default()),
            readers: Arc::new(ReaderGate::default()),
        };
        let values: Vec<f32> = (0..11).map(|value| value as f32 - 3.0).collect();
        let prefix = crate::resend::bcast_prefix(2, 9);
        // 13 + 12 + 44 = 69 bytes in chunks of 16: 5 chunks from stream 1 on
        // (streams 1, 2, 0, 1, 2), so streams 1 and 2 take 2 and stream 0 one.
        assert!(group.try_send_tensor_now_chunked(MSG_BCAST_FRAGMENT, &prefix, DTYPE_F32, &values, 16).unwrap());
        let queued: Vec<usize> = receivers.iter().map(|receiver| receiver.len()).collect();
        assert_eq!(queued, vec![1, 2, 2]);
        // Streams 1 and 2 have one free slot each; this frame needs two on
        // stream 0 or 1 (rr is now 6): nothing is queued.
        assert!(!group.try_send_tensor_now_chunked(MSG_BCAST_FRAGMENT, &prefix, DTYPE_F32, &values, 16).unwrap());
        assert_eq!(receivers.iter().map(|receiver| receiver.len()).collect::<Vec<_>>(), queued);
        // The frames reassemble to the inner frame `send_tensor_large` sends.
        let mut chunks = Vec::new();
        for receiver in &mut receivers {
            while let Ok(frame) = receiver.try_recv() {
                let offset = u64::from_le_bytes(frame.parts[0][16..24].try_into().unwrap());
                chunks.push((offset, frame.parts[1].to_vec()));
            }
        }
        chunks.sort();
        let inner: Vec<u8> = chunks.into_iter().flat_map(|(_, bytes)| bytes).collect();
        assert_eq!(inner, buffered_tensor_inner(MSG_BCAST_FRAGMENT, &prefix, DTYPE_F32, &values));
        // A closed stream is the same error as on the awaiting path.
        drop(receivers);
        let error = group.try_send_tensor_now_chunked(MSG_BCAST_FRAGMENT, &prefix, DTYPE_F32, &values, 16).unwrap_err();
        assert!(error.downcast_ref::<OutboundStreamClosed>().is_some());
    }

    /// (version, kind, base, digest, values) of a bf16-downlink BCAST chunk.
    fn downlink_frame(frame: &OutFrame) -> (u64, u8, u64, [u8; 32], Vec<f32>) {
        assert_eq!(chunked_inner_type(frame), MSG_BCAST_FRAGMENT);
        let inner = &frame.parts[1];
        let prefix = &inner[13..13 + crate::downlink::PREFIX_LEN];
        let data = &inner[13 + crate::downlink::PREFIX_LEN..];
        let kind = prefix[12];
        let values = if kind == crate::downlink::KIND_FULL {
            data.chunks(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
        } else {
            data.chunks(2).map(|b| half::bf16::from_le_bytes(b.try_into().unwrap()).to_f32()).collect()
        };
        (
            u64::from_le_bytes(prefix[4..12].try_into().unwrap()),
            kind,
            u64::from_le_bytes(prefix[13..21].try_into().unwrap()),
            prefix[21..53].try_into().unwrap(),
            values,
        )
    }

    /// Apply one downlink BCAST to a learner's anchor as the island does
    /// (`yeto/downlink.py`): a delta needs its base, the digest must match.
    fn apply_downlink(anchor: &mut Option<(u64, Vec<f32>)>, frame: &OutFrame) -> (u64, u8) {
        let (version, kind, base, digest, values) = downlink_frame(frame);
        let next = if kind == crate::downlink::KIND_FULL {
            values
        } else {
            let (held, current) = anchor.as_ref().expect("a delta needs an anchor");
            assert_eq!(*held, base, "delta for version {version} needs anchor {base}");
            current.iter().zip(&values).map(|(a, d)| a + d).collect()
        };
        assert_eq!(crate::downlink::digest_f32(&next), digest, "anchor digest of version {version}");
        *anchor = Some((version, next));
        (version, kind)
    }

    /// On a bf16-downlink session a slow learner may skip deltas,
    /// so its forwarder sends each version as a FULL with the shared anchor
    /// (digest checked as the island does). After it is served inline again,
    /// the next delta applies on what it holds; both learners end with the
    /// same anchor bits.
    #[tokio::test]
    async fn slow_downlink_on_a_delta_session_gets_fulls_with_the_shared_anchor() {
        let cfg = round_test_config(1000);
        let mut st = resend_test_state(1);
        st.downlink = Some(Mutex::new(crate::downlink::DownlinkAnchors::new(1, 100).unwrap()));
        let (registry, mut fast_rx, mut slow_rx, slow) = slow_downlink_registry(64);
        let mut bulk = BulkResends::new();
        let publish = |st: &mut GlobalState, version: u64| {
            st.versions[0] = version;
            st.params[0] = Arc::new((0..4).map(|i| 1.0 + 0.0137 * (version * 7 + i) as f32).collect());
        };
        let (mut fast_anchor, mut slow_anchor) = (None, None);
        for version in 1..=4 {
            publish(&mut st, version);
            broadcast_now(&cfg, &st, &registry, &mut bulk, 0).await;
            if version == 2 {
                assert!(registry.lock().unwrap().resends.contains_key(&slow));
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let mut fast = Vec::new();
        while let Ok(frame) = fast_rx.try_recv() {
            fast.push(apply_downlink(&mut fast_anchor, &frame));
        }
        let (full, delta) = (crate::downlink::KIND_FULL, crate::downlink::KIND_DELTA);
        assert_eq!(fast, vec![(1, full), (2, delta), (3, delta), (4, delta)]);
        let mut slow_got = Vec::new();
        for _ in 0..3 {
            slow_got.push(apply_downlink(&mut slow_anchor, &slow_rx.recv().await.unwrap()));
        }
        // Version 1 inline; then FULLs from the forwarder; version 3 was
        // replaced by 4 while the link was full.
        assert_eq!(slow_got, vec![(1, full), (2, full), (4, full)]);
        assert_eq!(slow_anchor, fast_anchor);
        assert!(poll_due(&mut bulk, &registry, &st, BulkResends::is_empty).await.is_empty());
        assert!(bulk.is_empty());
        // Inline again: version 5 is a delta on the anchor of version 4.
        publish(&mut st, 5);
        broadcast_now(&cfg, &st, &registry, &mut bulk, 0).await;
        assert_eq!(apply_downlink(&mut fast_anchor, &fast_rx.recv().await.unwrap()), (5, delta));
        assert_eq!(apply_downlink(&mut slow_anchor, &slow_rx.recv().await.unwrap()), (5, delta));
        assert_eq!(slow_anchor, fast_anchor);
    }

    /// The initial cut never waits on a learner's link. A learner
    /// whose queue is full gets the rest of the cut from its forwarder, in
    /// order and exactly (version 0, never replaced: a learner outside a pool
    /// refuses anything else); versions merged meanwhile follow it (the
    /// newest wins among them). `--inline-broadcast` keeps the old loop,
    /// which waits on the slow queue.
    #[tokio::test]
    async fn initial_cut_reaches_a_slow_learner_exactly_and_in_order_without_waiting() {
        let cfg = round_test_config(1000);
        let mut st = resend_test_state(3);
        let (registry, mut fast_rx, mut slow_rx, slow) = slow_downlink_registry(64);
        let groups = current_groups(&registry);
        let mut bulk = BulkResends::new();
        let cutoff = BudgetCutoff::new(false, Duration::ZERO);
        tokio::time::timeout(
            Duration::from_secs(2),
            broadcast_initial_cut(&cfg, &st, &registry, &mut bulk, &groups, &cutoff),
        )
        .await
        .expect("the initial cut never waits on a learner's link");
        let mut fast = Vec::new();
        while let Ok(frame) = fast_rx.try_recv() {
            fast.push(resent_fragment(&frame));
        }
        assert_eq!(fast, vec![(0, 0, 0.0), (1, 0, 1.0), (2, 0, 2.0)]);
        assert!(registry.lock().unwrap().resends.contains_key(&slow));
        assert!(!bulk.holds(slow), "the learner takes part in rounds as before");
        // Merges publish before the slow learner took its cut.
        let publish = |st: &mut GlobalState, p: usize, version: u64| {
            st.versions[p] = version;
            st.params[p] = Arc::new(vec![version as f32; 4]);
        };
        for (p, version) in [(0, 4), (1, 5), (0, 6)] {
            publish(&mut st, p, version);
            broadcast_now(&cfg, &st, &registry, &mut bulk, p).await;
        }
        let mut slow_got = Vec::new();
        for _ in 0..5 {
            slow_got.push(resent_fragment(&slow_rx.recv().await.unwrap()));
        }
        assert_eq!(slow_got, vec![(0, 0, 0.0), (1, 0, 1.0), (2, 0, 2.0), (1, 5, 5.0), (0, 6, 6.0)]);
        assert!(poll_due(&mut bulk, &registry, &st, BulkResends::is_empty).await.is_empty());
        assert!(bulk.is_empty() && registry.lock().unwrap().resends.is_empty());
        assert!(slow_rx.try_recv().is_err(), "version 4 never went out");

        // Old behavior: the scheduler waits on the slow queue.
        let mut inline = round_test_config(1000);
        inline.inline_broadcast = true;
        let waited = tokio::time::timeout(
            Duration::from_millis(200),
            broadcast_initial_cut(&inline, &st, &registry, &mut bulk, &groups, &cutoff),
        )
        .await;
        assert!(waited.is_err(), "--inline-broadcast waits on the slow link");
    }

    /// On a bf16-downlink session a catch-up goes out on the
    /// forwarder too: each fragment as a FULL that carries the shared anchor
    /// (or the exact params, hashed by the forwarder, for a fragment never
    /// published); the island-side check passes and the anchors match.
    #[tokio::test]
    async fn delta_session_catch_up_goes_out_on_the_forwarder_as_fulls() {
        let mut st = resend_test_state(2);
        st.downlink = Some(Mutex::new(crate::downlink::DownlinkAnchors::new(2, 100).unwrap()));
        // Fragment 0: published twice, its anchor (version 5) is not the
        // exact params. Fragment 1: never published, no anchor.
        for version in [3u64, 5] {
            st.versions[0] = version;
            st.params[0] = Arc::new((0..4).map(|i| 1.0 + 0.0137 * (version * 7 + i) as f32).collect());
            let params = st.params[0].clone();
            st.downlink.as_ref().unwrap().lock().unwrap().publish(0, version, &params).unwrap();
        }
        let anchor0 = st.downlink.as_ref().unwrap().lock().unwrap().anchored_full(0, 5).unwrap().values;
        assert_ne!(*anchor0, *st.params[0], "a delta left the anchor off the exact params");
        let learner = member(1, 7);
        let (control, mut frames) = mpsc::channel(1);
        let group = test_group_with_control(learner, control);
        let registry = registry_with_group(group.clone());
        let mut resends = BulkResends::new();
        resends.start(&registry, &st, learner, group, 0..2, ResendTail::CatchUp(CatchUpTail::REJOIN));
        assert!(resends.holds(learner));
        let (mut held0, mut held1) = (None, None);
        // Oldest version first: fragment 1 (version 0), then fragment 0.
        assert_eq!(apply_downlink(&mut held1, &frames.recv().await.unwrap()), (0, crate::downlink::KIND_FULL));
        assert_eq!(apply_downlink(&mut held0, &frames.recv().await.unwrap()), (5, crate::downlink::KIND_FULL));
        assert_eq!(held1.unwrap().1, *st.params[1], "no anchor: the exact params");
        assert_eq!(held0.unwrap().1, *anchor0, "the shared anchor, bit for bit");
        let due = poll_due(&mut resends, &registry, &st, |_| false).await;
        assert!(matches!(&due[..], [DueTail::CatchUp { floor, .. }] if floor == &vec![5, 0]));
    }

    /// A forwarder that handed everything over while
    /// its learner's queue is still full is not removed; going inline then
    /// would only spill the next broadcast again. It goes once the queue has
    /// room.
    #[tokio::test]
    async fn drained_forwarder_stays_until_the_queue_has_room() {
        let cfg = round_test_config(1000);
        let mut st = resend_test_state(2);
        let (registry, _fast_rx, mut slow_rx, slow) = slow_downlink_registry(64);
        let mut bulk = BulkResends::new();
        for (p, version) in [(0, 1), (1, 2)] {
            st.versions[p] = version;
            st.params[p] = Arc::new(vec![version as f32; 4]);
            broadcast_now(&cfg, &st, &registry, &mut bulk, p).await;
        }
        let conn = registry.lock().unwrap().resends[&slow].clone();
        assert_eq!(resent_fragment(&slow_rx.recv().await.unwrap()), (0, 1, 1.0));
        let deadline = Instant::now() + Duration::from_secs(2);
        while !conn.drained() && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(conn.drained(), "version 2 is in the (full) queue");
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(bulk.take_due(&registry, &st).is_empty());
        assert!(!bulk.is_empty(), "the queue is still full: the forwarder stays");
        assert_eq!(resent_fragment(&slow_rx.recv().await.unwrap()), (1, 2, 2.0));
        assert!(poll_due(&mut bulk, &registry, &st, BulkResends::is_empty).await.is_empty());
        assert!(bulk.is_empty() && registry.lock().unwrap().resends.is_empty());
    }

    /// A frame with more chunks per stream than a
    /// queue holds never fits; `queue_room` says so (one warning per learner
    /// and fragment), and `queue_settled` then asks for empty queues.
    #[tokio::test]
    async fn a_frame_larger_than_the_queue_never_fits() {
        let (control, mut frames) = mpsc::channel(2);
        let group = test_group_with_control(member(0, 1), control);
        assert_eq!(group.queue_room(2), QueueRoom::Now);
        assert_eq!(group.queue_room(3), QueueRoom::Never);
        assert!(!group.try_send_tensor_now_chunked(MSG_BCAST_FRAGMENT, &[0; 12], DTYPE_F32, &[0.0; 4], 16).unwrap());
        assert!(group.try_send_tensor_now_chunked(MSG_BCAST_FRAGMENT, &[0; 12], DTYPE_F32, &[0.0; 1], 16).unwrap());
        assert_eq!(group.queue_room(2), QueueRoom::Later);
        assert!(!group.queue_settled(3));
        let mut bulk = BulkResends::new();
        bulk.note_unfit(&group, 0, 3);
        bulk.note_unfit(&group, 0, 3);
        bulk.note_unfit(&group, 1, 2);
        assert_eq!(bulk.never_fits_warned, HashSet::from([(0, 0)]));
        frames.recv().await.unwrap();
        frames.recv().await.unwrap();
        assert!(group.queue_settled(3) && group.queue_settled(2));
    }

    /// The final cut goes out on one task per learner. A slow
    /// learner (sorted first) whose forwarder is still sending holds only
    /// itself: the fast learner gets the whole cut and its ACK is taken at
    /// once. The ACK wait starts when the cut is in every learner's queue,
    /// so the slow learner may take longer than `--final-ack-timeout-s` to
    /// read it. Both get the same frames; `--inline-broadcast` sends in turn.
    #[tokio::test]
    async fn final_cut_goes_out_per_learner_and_a_slow_one_holds_only_itself() {
        let mut st = resend_test_state(3);
        st.global_step = 9;
        st.versions = vec![7, 8, 9];
        for inline in [false, true] {
            let (slow_tx, mut slow_rx) = mpsc::channel(1);
            let (fast_tx, mut fast_rx) = mpsc::channel(64);
            let (slow, fast) = (member(0, 1), member(1, 1));
            let registry = registry_with_group(test_group_with_control(slow, slow_tx));
            registry
                .lock()
                .unwrap()
                .register_group(test_group_with_control(fast, fast_tx), Instant::now())
                .unwrap();
            let mut cfg = round_test_config(0);
            cfg.final_ack_timeout_s = 1;
            cfg.inline_broadcast = inline;
            let expected = HashSet::from([0, 1]);
            let (event_tx, mut events) = mpsc::channel(8);
            let (release, released) = tokio::sync::oneshot::channel::<()>();
            let forwarder = tokio::spawn(async move {
                let _ = released.await;
            });
            let forwarders = if inline { HashMap::new() } else { HashMap::from([(slow, forwarder)]) };
            let final_frames = |rx: &mut mpsc::Receiver<OutFrame>| {
                let mut got = Vec::new();
                while let Ok(frame) = rx.try_recv() {
                    got.push(if frame.msg_type == MSG_FINAL_MANIFEST {
                        (u32::MAX, 0)
                    } else {
                        assert_eq!(chunked_inner_type(&frame), MSG_FINAL_FRAGMENT);
                        let inner = &frame.parts[1];
                        (
                            u32::from_le_bytes(inner[13..17].try_into().unwrap()),
                            u64::from_le_bytes(inner[17..25].try_into().unwrap()),
                        )
                    });
                }
                got
            };
            let cut = vec![(0, 7), (1, 8), (2, 9), (u32::MAX, 0)];
            let finalize = finalize_learners_after(&cfg, &st, &mut events, &registry, &expected, forwarders);
            let driver = async {
                tokio::time::sleep(Duration::from_millis(300)).await;
                if inline {
                    // The scheduler is stuck on the slow learner, first in turn.
                    assert!(fast_rx.try_recv().is_err(), "the old path waits on the slow learner");
                    drop(release);
                } else {
                    assert_eq!(final_frames(&mut fast_rx), cut);
                    event_tx.send(Event::FinalAck { member: fast, global_step: 9 }).await.unwrap();
                    // Longer than the ACK timeout: the wait has not started.
                    tokio::time::sleep(Duration::from_millis(1_300)).await;
                    assert!(slow_rx.try_recv().is_err(), "the slow learner's forwarder is still sending");
                    release.send(()).unwrap();
                }
                let mut slow_got = Vec::new();
                while slow_got.len() < 4 {
                    let frame = tokio::time::timeout(Duration::from_secs(2), slow_rx.recv()).await.unwrap().unwrap();
                    slow_got.push(frame);
                }
                event_tx.send(Event::FinalAck { member: slow, global_step: 9 }).await.unwrap();
                if inline {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    assert_eq!(final_frames(&mut fast_rx), cut);
                    event_tx.send(Event::FinalAck { member: fast, global_step: 9 }).await.unwrap();
                }
                slow_got
            };
            let (result, slow_got) = tokio::join!(finalize, driver);
            result.unwrap();
            let (slow_back_tx, mut slow_back) = mpsc::channel(8);
            for frame in slow_got {
                slow_back_tx.send(frame).await.unwrap();
            }
            assert_eq!(final_frames(&mut slow_back), cut, "the same cut for both learners");
            assert_eq!(fast_rx.try_recv().unwrap().msg_type, MSG_SHUTDOWN);
        }
    }

    #[tokio::test]
    async fn terminal_round_skips_redundant_broadcast_and_uses_final_cut_once() {
        let learner = member(0, 30);

        let mut nonterminal_state = broadcast_test_state(DTYPE_F32);
        let (nonterminal_group, mut nonterminal_rx) = streaming_test_group(DTYPE_F32, false);
        let nonterminal_registry = registry_with_group(nonterminal_group);
        let mut nonterminal_sync_secs = 0.0;
        complete_round(
            &round_test_config(2),
            &mut nonterminal_state,
            &nonterminal_registry,
            &mut nonterminal_sync_secs,
            terminal_test_round(1, learner),
        )
        .await
        .unwrap();
        let bcast = nonterminal_rx.try_recv().unwrap();
        assert_eq!(chunked_inner_type(&bcast), MSG_BCAST_FRAGMENT);
        assert!(matches!(
            nonterminal_rx.try_recv(),
            Err(tokio::sync::mpsc::error::TryRecvError::Empty)
        ));

        let mut terminal_state = broadcast_test_state(DTYPE_F32);
        let (terminal_group, mut terminal_rx) = streaming_test_group(DTYPE_F32, false);
        let terminal_registry = registry_with_group(terminal_group.clone());
        let mut terminal_sync_secs = 0.0;
        complete_round(
            &round_test_config(1),
            &mut terminal_state,
            &terminal_registry,
            &mut terminal_sync_secs,
            terminal_test_round(1, learner),
        )
        .await
        .unwrap();
        assert!(matches!(
            terminal_rx.try_recv(),
            Err(tokio::sync::mpsc::error::TryRecvError::Empty)
        ));

        send_final_cut(&terminal_state, &terminal_group, false)
            .await
            .unwrap();
        let final_fragment = terminal_rx.try_recv().unwrap();
        assert_eq!(chunked_inner_type(&final_fragment), MSG_FINAL_FRAGMENT);
        assert_eq!(terminal_rx.try_recv().unwrap().msg_type, MSG_FINAL_MANIFEST);
        assert!(matches!(
            terminal_rx.try_recv(),
            Err(tokio::sync::mpsc::error::TryRecvError::Empty)
        ));

        // A manifest-only final cut sends the version manifest alone.
        send_final_cut(&terminal_state, &terminal_group, true)
            .await
            .unwrap();
        assert_eq!(terminal_rx.try_recv().unwrap().msg_type, MSG_FINAL_MANIFEST);
        assert!(matches!(
            terminal_rx.try_recv(),
            Err(tokio::sync::mpsc::error::TryRecvError::Empty)
        ));
    }

    #[tokio::test]
    async fn generic_checkpoint_failure_happens_before_nonterminal_broadcast() {
        let directory = std::env::temp_dir().join(format!(
            "yeto-generic-pre-broadcast-checkpoint-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let checkpoint = directory.join("state.ckpt");
        let checkpoint_tmp = checkpoint.with_extension("tmp");

        let initial = broadcast_test_state(DTYPE_F32);
        initial.save_checkpoint(&checkpoint).unwrap();
        // Atomic checkpoint writes create this exact temporary path. Turning
        // it into a directory makes the next save fail deterministically.
        std::fs::create_dir(&checkpoint_tmp).unwrap();

        let learner = member(0, 30);
        let (group, mut frames) = streaming_test_group(DTYPE_F32, false);
        let registry = registry_with_group(group);
        let mut config = round_test_config(2);
        config.checkpoint_path = Some(checkpoint.clone());
        config.checkpoint_every = 1;
        // This is the generic streaming profile that previously saved only
        // after exposing the merged version.
        config.max_base_lag = Some(2);
        let mut state = broadcast_test_state(DTYPE_F32);
        let mut sync_seconds = 0.0;

        complete_round(
            &config,
            &mut state,
            &registry,
            &mut sync_seconds,
            terminal_test_round(1, learner),
        )
        .await
        .unwrap_err();

        assert!(matches!(
            frames.try_recv(),
            Err(tokio::sync::mpsc::error::TryRecvError::Empty)
        ));
        let mut recovered = broadcast_test_state(DTYPE_F32);
        recovered.load_checkpoint(&checkpoint).unwrap();
        assert_eq!(recovered.global_step, 0);
        assert_eq!(recovered.versions, vec![0]);

        std::fs::remove_dir_all(&directory).ok();
    }

    #[tokio::test]
    async fn pipelined_checkpoint_refuses_holes_and_resumes_contiguously() {
        let directory = std::env::temp_dir().join(format!(
            "yeto-pipelined-contiguous-checkpoint-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let checkpoint = directory.join("state.ckpt");
        let learner = member(0, 30);
        let (group, mut frames) = streaming_test_group(DTYPE_F32, false);
        let registry = registry_with_group(group);
        let mut config = round_test_config(2);
        config.pipeline = 2;
        config.checkpoint_path = Some(checkpoint.clone());
        config.checkpoint_every = 1;
        config.resume = true;
        let mut sync_seconds = 0.0;

        let mut before_crash = two_fragment_streaming_state();
        before_crash.save_checkpoint(&checkpoint).unwrap();
        let error = complete_round(
            &config,
            &mut before_crash,
            &registry,
            &mut sync_seconds,
            sweep_test_round(2, 1, 2, 1, learner),
        )
        .await
        .unwrap_err();
        assert!(format!("{error:#}").contains("refusing non-contiguous round commit"));
        assert_eq!(before_crash.global_step, 0);
        assert_eq!(before_crash.versions, vec![0, 0]);
        assert!(matches!(
            frames.try_recv(),
            Err(tokio::sync::mpsc::error::TryRecvError::Empty)
        ));

        let mut resumed = two_fragment_streaming_state();
        resumed.load_checkpoint(&checkpoint).unwrap();
        assert_eq!(resumed.global_step, 0);
        assert_eq!(resumed.versions, vec![0, 0]);

        complete_round(
            &config,
            &mut resumed,
            &registry,
            &mut sync_seconds,
            sweep_test_round(1, 0, 1, 1, learner),
        )
        .await
        .unwrap();
        assert_eq!(
            chunked_inner_type(&frames.try_recv().unwrap()),
            MSG_BCAST_FRAGMENT
        );
        let mut after_first_commit = two_fragment_streaming_state();
        after_first_commit.load_checkpoint(&checkpoint).unwrap();
        assert_eq!(after_first_commit.global_step, 1);
        assert_eq!(after_first_commit.versions, vec![1, 0]);

        complete_round(
            &config,
            &mut resumed,
            &registry,
            &mut sync_seconds,
            sweep_test_round(2, 1, 2, 1, learner),
        )
        .await
        .unwrap();
        let mut final_reload = two_fragment_streaming_state();
        final_reload.load_checkpoint(&checkpoint).unwrap();
        assert_eq!(final_reload.global_step, 2);
        assert_eq!(final_reload.versions, vec![1, 2]);
        assert_eq!(final_reload.ledger.get(&0).unwrap().merges, 2);
        assert_eq!(final_reload.params, resumed.params);

        std::fs::remove_dir_all(&directory).ok();
    }

    fn unique_test_directory(tag: &str) -> std::path::PathBuf {
        let directory = std::env::temp_dir().join(format!(
            "yeto-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        directory
    }

    #[test]
    fn bf16_push_session_rounds_only_the_delta_within_bf16_error() {
        // dtype 4 decodes pushes as bf16 and keeps every bulk payload f32.
        assert_eq!(bulk_dtype(DTYPE_F32_PUSH_BF16), DTYPE_F32);
        let delta: Vec<f32> = (0..4096)
            .map(|i| ((i as f32) * 0.37).sin() * 10f32.powi((i % 9) - 4))
            .collect();
        let mut wire = Vec::new();
        encode_tensor(push_dtype(DTYPE_F32_PUSH_BF16), &delta, &mut wire).unwrap();
        assert_eq!(wire.len(), delta.len() * 2);
        let mut decoded = Vec::new();
        decode_tensor(push_dtype(DTYPE_F32_PUSH_BF16), &wire, &mut decoded).unwrap();
        for (exact, rounded) in delta.iter().zip(&decoded) {
            // bf16 keeps 8 significant bits: round-to-nearest error <= 2^-8 relative.
            assert!((exact - rounded).abs() <= exact.abs() * (1.0 / 256.0));
        }
        // A merge of bf16 deltas into f32 masters stays within the same bound
        // per learner, so a two-learner average is off by at most that much.
        let master = 1.0f32;
        for (exact, rounded) in delta.iter().zip(&decoded) {
            let merged_exact = master + exact;
            let merged = master + rounded;
            assert!((merged_exact - merged).abs() <= exact.abs() / 256.0 + f32::EPSILON * 2.0);
        }
    }

    #[tokio::test]
    async fn sweep_checkpoint_interval_persists_only_sweep_aligned_steps() {
        let directory = unique_test_directory("sweep-checkpoint-interval");
        let learner = member(0, 30);
        for asynchronous in [false, true] {
            let checkpoint = directory.join(format!("state-{asynchronous}.ckpt"));
            let (group, mut frames) = streaming_test_group(DTYPE_F32, false);
            let registry = registry_with_group(group);
            let mut config = sweep_test_config(2, 8);
            config.checkpoint_path = Some(checkpoint.clone());
            config.checkpoint_every = 4;
            config.async_checkpoint = asynchronous;
            let mut state = two_fragment_sweep_state();
            state.save_checkpoint(&checkpoint).unwrap(); // version zero
            let mut sync_seconds = 0.0;
            for step in 1..=6u64 {
                let fragment = ((step - 1) % 2) as usize;
                let mut round = sweep_test_round(step, fragment, step.div_ceil(2), 1, learner);
                let base = state.versions[fragment];
                round.base_version = base;
                for push in round.pushes.values_mut() {
                    push.base_version = base;
                }
                if asynchronous {
                    complete_round_async(&config, &mut state, &registry, &mut sync_seconds, round)
                        .await
                        .unwrap();
                } else {
                    complete_round(&config, &mut state, &registry, &mut sync_seconds, round)
                        .await
                        .unwrap();
                }
                assert_eq!(
                    chunked_inner_type(&frames.try_recv().unwrap()),
                    MSG_BCAST_FRAGMENT
                );
                let mut on_disk = two_fragment_sweep_state();
                on_disk.load_checkpoint(&checkpoint).unwrap();
                // Only step 4 (a sweep boundary and a multiple of 4) is durable.
                let expected = if step >= 4 { 4 } else { 0 };
                assert_eq!(on_disk.global_step, expected, "step {step}");
            }
            // The newest checkpoint resumes exactly at its sweep boundary.
            let mut resumed = two_fragment_sweep_state();
            resumed.load_checkpoint(&checkpoint).unwrap();
            validate_resumed_policy_sweep(&config, &resumed).unwrap();
            assert_eq!(resumed.versions, vec![3, 4]);
        }
        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn checkpoint_on_start_covers_the_rounds_before_the_first_periodic_one() {
        let directory = unique_test_directory("start-checkpoint");
        for background in [false, true] {
            let checkpoint = directory.join(format!("start-{background}.ckpt"));
            let mut config = round_test_config(8);
            config.checkpoint_path = Some(checkpoint.clone());
            config.checkpoint_every = 4;
            config.background_checkpoint = background;
            let mut state = two_fragment_sweep_state();
            state.policy_sweep_fragments = None;
            // Off: nothing before the first periodic checkpoint.
            assert!(!save_start_checkpoint(&config, &state, false, 8).unwrap());
            assert!(!checkpoint.exists());
            config.checkpoint_on_start = true;
            validate_config(&config).unwrap();
            // A resume already holds the state on disk; a finished run needs none.
            assert!(!save_start_checkpoint(&config, &state, true, 8).unwrap());
            state.global_step = 8;
            assert!(!save_start_checkpoint(&config, &state, false, 8).unwrap());
            state.global_step = 0;
            assert!(!checkpoint.exists());
            assert!(save_start_checkpoint(&config, &state, false, 8).unwrap());
            state.wait_for_background_checkpoint().unwrap();
            let mut on_disk = two_fragment_sweep_state();
            on_disk.policy_sweep_fragments = None;
            on_disk.load_checkpoint(&checkpoint).unwrap();
            assert_eq!((on_disk.global_step, on_disk.versions.clone()), (0, state.versions.clone()));
        }
        let mut config = round_test_config(8);
        config.checkpoint_on_start = true;
        assert!(validate_config(&config).is_err(), "needs a checkpoint path");
        std::fs::remove_dir_all(&directory).ok();
    }

    #[tokio::test]
    async fn background_checkpoint_keeps_rounds_going_and_writes_the_same_cuts() {
        let directory = unique_test_directory("background-checkpoint");
        let learner = member(0, 30);
        let mut files = Vec::new();
        for background in [false, true] {
            let checkpoint = directory.join(format!("state-{background}.ckpt"));
            let (group, mut frames) = streaming_test_group(DTYPE_F32, false);
            let registry = registry_with_group(group);
            let mut config = round_test_config(8);
            config.checkpoint_path = Some(checkpoint.clone());
            config.checkpoint_every = 2;
            config.background_checkpoint = background;
            validate_config(&config).unwrap();
            let mut state = two_fragment_sweep_state();
            state.policy_sweep_fragments = None;
            state.save_checkpoint(&checkpoint).unwrap(); // version zero
            let mut sync_seconds = 0.0;
            for step in 1..=5u64 {
                let fragment = ((step - 1) % 2) as usize;
                let mut round = sweep_test_round(step, fragment, step, 1, learner);
                let base = state.versions[fragment];
                round.base_version = base;
                for push in round.pushes.values_mut() {
                    push.base_version = base;
                }
                complete_round(&config, &mut state, &registry, &mut sync_seconds, round)
                    .await
                    .unwrap();
                assert_eq!(chunked_inner_type(&frames.try_recv().unwrap()), MSG_BCAST_FRAGMENT);
                state.wait_for_background_checkpoint().unwrap();
                let mut on_disk = two_fragment_sweep_state();
                on_disk.policy_sweep_fragments = None;
                on_disk.load_checkpoint(&checkpoint).unwrap();
                assert_eq!(on_disk.global_step, step - step % 2, "step {step} background {background}");
            }
            files.push(std::fs::read(&checkpoint).unwrap());
        }
        assert_eq!(files[0], files[1]);
        // The last step is left to the final checkpoint: no periodic write there.
        {
            let checkpoint = directory.join("last-step.ckpt");
            let (group, mut frames) = streaming_test_group(DTYPE_F32, false);
            let registry = registry_with_group(group);
            let mut config = round_test_config(4);
            config.checkpoint_path = Some(checkpoint.clone());
            config.checkpoint_every = 2;
            let mut state = two_fragment_sweep_state();
            state.policy_sweep_fragments = None;
            state.save_checkpoint(&checkpoint).unwrap();
            let mut sync_seconds = 0.0;
            for step in 1..=4u64 {
                let fragment = ((step - 1) % 2) as usize;
                let mut round = sweep_test_round(step, fragment, step, 1, learner);
                let base = state.versions[fragment];
                round.base_version = base;
                for push in round.pushes.values_mut() {
                    push.base_version = base;
                }
                complete_round(&config, &mut state, &registry, &mut sync_seconds, round)
                    .await
                    .unwrap();
                while frames.try_recv().is_ok() {}
            }
            let mut on_disk = two_fragment_sweep_state();
            on_disk.policy_sweep_fragments = None;
            on_disk.load_checkpoint(&checkpoint).unwrap();
            assert_eq!(on_disk.global_step, 2);
        }
        // Only for periodic checkpoints with a path, never per round or in a sweep.
        for mutate in [
            |config: &mut Config| config.checkpoint_path = None,
            |config: &mut Config| config.checkpoint_every = 1,
            |config: &mut Config| config.policy_sweep_fragments = Some(2),
        ] {
            let mut config = round_test_config(8);
            config.checkpoint_path = Some(directory.join("unused.ckpt"));
            config.checkpoint_every = 2;
            config.background_checkpoint = true;
            mutate(&mut config);
            assert!(format!("{:#}", validate_config(&config).unwrap_err()).contains("--background-checkpoint"));
        }
        std::fs::remove_dir_all(&directory).ok();
    }

    #[tokio::test]
    async fn async_checkpoint_matches_the_synchronous_path_bit_for_bit() {
        let directory = unique_test_directory("async-checkpoint-equal");
        let learner = member(0, 30);
        let mut outputs = Vec::new();
        for asynchronous in [false, true] {
            let checkpoint = directory.join(format!("state-{asynchronous}.ckpt"));
            let tape = directory.join(format!("tape-{asynchronous}.jsonl"));
            let (group, mut frames) = streaming_test_group(DTYPE_F32, false);
            let registry = registry_with_group(group);
            let mut config = round_test_config(4);
            config.pipeline = 2;
            config.checkpoint_path = Some(checkpoint.clone());
            config.checkpoint_every = 1;
            config.async_checkpoint = asynchronous;
            config.event_tape = Some(tape.clone());
            let mut state = two_fragment_streaming_state();
            let mut sync_seconds = 0.0;
            for step in 1..=2u64 {
                let round = sweep_test_round(step, (step - 1) as usize, 1, step, learner);
                if asynchronous {
                    complete_round_async(&config, &mut state, &registry, &mut sync_seconds, round)
                        .await
                        .unwrap();
                } else {
                    complete_round(&config, &mut state, &registry, &mut sync_seconds, round)
                        .await
                        .unwrap();
                }
                // Every non-terminal round is broadcast exactly once.
                assert_eq!(
                    chunked_inner_type(&frames.try_recv().unwrap()),
                    MSG_BCAST_FRAGMENT
                );
            }
            let tape_text = std::fs::read_to_string(&tape).unwrap();
            assert_eq!(tape_text.lines().count(), 2);
            assert!(tape_text.lines().all(|line| line.contains("\"checkpoint_ms\":")));
            outputs.push((state.params.clone(), std::fs::read(&checkpoint).unwrap()));
            // The snapshot encoder writes exactly the streaming file format.
            let mut on_disk = two_fragment_streaming_state();
            on_disk.load_checkpoint(&checkpoint).unwrap();
            assert_eq!(on_disk.encode_checkpoint().unwrap(), std::fs::read(&checkpoint).unwrap());
        }
        assert_eq!(outputs[0].0, outputs[1].0);
        assert_eq!(outputs[0].1, outputs[1].1);
        std::fs::remove_dir_all(&directory).ok();
    }

    #[tokio::test]
    async fn async_checkpoint_failure_withholds_broadcast_and_keeps_previous_checkpoint() {
        let directory = unique_test_directory("async-checkpoint-failure");
        let checkpoint = directory.join("state.ckpt");
        let learner = member(0, 30);
        let (group, mut frames) = streaming_test_group(DTYPE_F32, false);
        let registry = registry_with_group(group);
        let mut config = round_test_config(4);
        config.pipeline = 2;
        config.checkpoint_path = Some(checkpoint.clone());
        config.checkpoint_every = 1;
        config.async_checkpoint = true;
        let mut state = two_fragment_streaming_state();
        let mut sync_seconds = 0.0;
        complete_round_async(
            &config,
            &mut state,
            &registry,
            &mut sync_seconds,
            sweep_test_round(1, 0, 1, 1, learner),
        )
        .await
        .unwrap();
        assert_eq!(
            chunked_inner_type(&frames.try_recv().unwrap()),
            MSG_BCAST_FRAGMENT
        );
        // The atomic writer creates this exact temporary path; a directory
        // there makes the next write fail deterministically.
        std::fs::create_dir(checkpoint.with_extension("tmp")).unwrap();
        let error = complete_round_async(
            &config,
            &mut state,
            &registry,
            &mut sync_seconds,
            sweep_test_round(2, 1, 1, 1, learner),
        )
        .await
        .unwrap_err();
        assert!(format!("{error:#}").contains("step 2 not broadcast"));
        assert!(matches!(
            frames.try_recv(),
            Err(tokio::sync::mpsc::error::TryRecvError::Empty)
        ));
        // The resume point is still the last durable, broadcast cut.
        let mut recovered = two_fragment_streaming_state();
        recovered.load_checkpoint(&checkpoint).unwrap();
        assert_eq!(recovered.global_step, 1);
        assert_eq!(recovered.versions, vec![1, 0]);
        std::fs::remove_dir_all(&directory).ok();
    }

    // --checkpoint-at-steps (crate::eval_checkpoint).

    /// A fragment round at `step` of a two-fragment state, on the fragment's
    /// current version.
    fn eval_test_round(state: &GlobalState, step: u64, learner: Member) -> Round {
        let fragment = ((step - 1) % 2) as usize;
        let mut round = sweep_test_round(step, fragment, 1, step, learner);
        round.base_version = state.versions[fragment];
        for push in round.pushes.values_mut() {
            push.base_version = round.base_version;
        }
        round
    }

    /// Holds every eval write before it starts: the writer reports its step
    /// on the returned receiver, and one message on the sender lets it go.
    fn eval_write_gate() -> (BeforeWrite, std::sync::mpsc::Receiver<u64>, std::sync::mpsc::Sender<()>) {
        let (entered, writes) = std::sync::mpsc::channel();
        let (release, released) = std::sync::mpsc::channel::<()>();
        let released = Mutex::new(released);
        let gate: BeforeWrite = Arc::new(move |step| {
            entered.send(step).unwrap();
            released.lock().unwrap().recv().unwrap();
        });
        (gate, writes, release)
    }

    fn eval_test_config(checkpoint: &std::path::Path, steps: &[u64]) -> Config {
        let mut config = round_test_config(6);
        config.checkpoint_path = Some(checkpoint.to_path_buf());
        config.checkpoint_every = 8;
        config.checkpoint_at_steps = steps.to_vec();
        validate_config(&config).unwrap();
        config
    }

    const WRITER_WAIT: Duration = Duration::from_secs(10);

    #[tokio::test]
    async fn eval_checkpoint_holds_its_step_while_later_rounds_merge_and_broadcast() {
        let directory = unique_test_directory("eval-checkpoint-cut");
        let checkpoint = directory.join("state.ckpt");
        let config = eval_test_config(&checkpoint, &[2]);
        let learner = member(0, 30);
        let (group, mut frames) = streaming_test_group(DTYPE_F32, false);
        let registry = registry_with_group(group);
        let mut state = two_fragment_streaming_state();
        let (gate, writes, release) = eval_write_gate();
        let mut evals = EvalCheckpoints::new(&config.checkpoint_at_steps, Some(&checkpoint), 0)
            .unwrap()
            .with_before_write(gate);
        let synchronous = directory.join("synchronous-at-2.ckpt");
        let mut sync_seconds = 0.0;
        for step in 1..=4u64 {
            let round = eval_test_round(&state, step, learner);
            complete_round(&config, &mut state, &registry, &mut sync_seconds, round).await.unwrap();
            if step == 2 {
                state.save_checkpoint(&synchronous).unwrap();
            }
            evals.after_commit(&state).await.unwrap();
            if step == 2 {
                assert_eq!(writes.recv_timeout(WRITER_WAIT).unwrap(), 2);
            }
            // Steps 3 and 4 merge and broadcast while the copy of step 2 is
            // still being written.
            assert_eq!(chunked_inner_type(&frames.try_recv().unwrap()), MSG_BCAST_FRAGMENT);
            assert_eq!(state.global_step, step);
            assert_eq!(evals.is_writing(), step >= 2);
        }
        let written = eval_checkpoint_path(&checkpoint, 2);
        assert_eq!(written, directory.join("state.ckpt.step-2"));
        assert!(!written.exists(), "the file appears only once it is complete");
        release.send(()).unwrap();
        evals.finish().await.unwrap();
        assert!(!evals.is_writing());
        assert_eq!(std::fs::read(&written).unwrap(), std::fs::read(&synchronous).unwrap());
        assert_ne!(state.encode_checkpoint().unwrap(), std::fs::read(&synchronous).unwrap());
        let mut restored = two_fragment_streaming_state();
        restored.load_checkpoint(&written).unwrap();
        assert_eq!((restored.global_step, restored.versions.clone()), (2, vec![1, 2]));
        assert!(!directory.join("state.ckpt.step-2.tmp").exists());
        assert!(!checkpoint.exists(), "an eval copy never writes --checkpoint-path");
        std::fs::remove_dir_all(&directory).ok();
    }

    #[tokio::test]
    async fn one_eval_write_at_a_time_and_the_terminal_waits_for_it() {
        let directory = unique_test_directory("eval-checkpoint-serial");
        let checkpoint = directory.join("state.ckpt");
        let config = eval_test_config(&checkpoint, &[1, 2]);
        let learner = member(0, 30);
        let (group, _frames) = streaming_test_group(DTYPE_F32, false);
        let registry = registry_with_group(group);
        let mut state = two_fragment_streaming_state();
        let (gate, writes, release) = eval_write_gate();
        let mut evals = EvalCheckpoints::new(&config.checkpoint_at_steps, Some(&checkpoint), 0)
            .unwrap()
            .with_before_write(gate);
        let mut sync_seconds = 0.0;
        let mut cuts = Vec::new();
        for step in 1..=2u64 {
            let round = eval_test_round(&state, step, learner);
            complete_round(&config, &mut state, &registry, &mut sync_seconds, round).await.unwrap();
            cuts.push(state.encode_checkpoint().unwrap());
            if step == 2 {
                // Step 2 is due while step 1 is still being written: it waits.
                assert!(evals.is_writing());
                let releaser = std::thread::spawn({
                    let release = release.clone();
                    move || {
                        std::thread::sleep(Duration::from_millis(200));
                        let at = Instant::now();
                        release.send(()).unwrap();
                        at
                    }
                });
                evals.after_commit(&state).await.unwrap();
                assert!(Instant::now() >= releaser.join().unwrap());
                assert!(eval_checkpoint_path(&checkpoint, 1).exists());
            } else {
                evals.after_commit(&state).await.unwrap();
            }
            assert_eq!(writes.recv_timeout(WRITER_WAIT).unwrap(), step);
        }
        // The terminal cut waits for the running write of step 2.
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(200));
            let at = Instant::now();
            release.send(()).unwrap();
            at
        });
        evals.finish().await.unwrap();
        assert!(Instant::now() >= releaser.join().unwrap());
        for (step, cut) in [1u64, 2].into_iter().zip(&cuts) {
            assert_eq!(&std::fs::read(eval_checkpoint_path(&checkpoint, step)).unwrap(), cut);
        }
        // Nothing is left to wait for.
        evals.finish().await.unwrap();
        std::fs::remove_dir_all(&directory).ok();
    }

    #[tokio::test]
    async fn resume_reads_only_the_checkpoint_path_and_rewrites_eval_steps_after_its_cut() {
        let directory = unique_test_directory("eval-checkpoint-resume");
        let checkpoint = directory.join("state.ckpt");
        let mut config = eval_test_config(&checkpoint, &[1, 3]);
        config.resume = true;
        let learner = member(0, 30);
        let (group, _frames) = streaming_test_group(DTYPE_F32, false);
        let registry = registry_with_group(group);
        let mut sync_seconds = 0.0;
        let mut before_crash = two_fragment_streaming_state();
        for step in 1..=2u64 {
            let round = eval_test_round(&before_crash, step, learner);
            complete_round(&config, &mut before_crash, &registry, &mut sync_seconds, round)
                .await
                .unwrap();
        }
        before_crash.save_checkpoint(&checkpoint).unwrap();
        // Stray eval files: an older step, the step the resumed run redoes,
        // and an unfinished temporary.
        let stale = b"not a checkpoint".as_slice();
        for path in [
            eval_checkpoint_path(&checkpoint, 1),
            eval_checkpoint_path(&checkpoint, 3),
            directory.join("state.ckpt.step-3.tmp"),
        ] {
            std::fs::write(path, stale).unwrap();
        }
        // None of the files the syncer reads next to the checkpoint is one.
        for sidecar in [
            checkpoint.with_extension("tmp"),
            profile_record_path(&checkpoint),
            membership_record_path(&checkpoint),
            crate::state::final_marker_path(&checkpoint),
        ] {
            assert!(!sidecar.to_string_lossy().contains(".step-"), "{}", sidecar.display());
        }
        check_resume_checkpoint(&config).unwrap();
        let mut resumed = two_fragment_streaming_state();
        resumed.load_checkpoint(config.checkpoint_path.as_ref().unwrap()).unwrap();
        assert_eq!(resumed.encode_checkpoint().unwrap(), before_crash.encode_checkpoint().unwrap());
        // Step 1 is behind the resumed cut (skipped, its file untouched);
        // step 3 is written again over the stale file.
        let mut evals =
            EvalCheckpoints::new(&config.checkpoint_at_steps, Some(&checkpoint), resumed.global_step)
                .unwrap();
        let round = eval_test_round(&resumed, 3, learner);
        complete_round(&config, &mut resumed, &registry, &mut sync_seconds, round).await.unwrap();
        evals.after_commit(&resumed).await.unwrap();
        evals.finish().await.unwrap();
        assert_eq!(std::fs::read(eval_checkpoint_path(&checkpoint, 1)).unwrap(), stale);
        assert_eq!(
            std::fs::read(eval_checkpoint_path(&checkpoint, 3)).unwrap(),
            resumed.encode_checkpoint().unwrap()
        );
        assert!(!directory.join("state.ckpt.step-3.tmp").exists());
        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn eval_checkpoint_steps_are_checked_and_unsupported_profiles_refused() {
        let error = |config: &Config| format!("{:#}", validate_config(config).unwrap_err());
        let eval = |steps: &[u64]| {
            let mut config = round_test_config(10);
            config.checkpoint_path = Some(std::path::PathBuf::from("state.ckpt"));
            config.checkpoint_at_steps = steps.to_vec();
            config
        };
        // Any periodic interval but 1, including none, takes eval steps.
        for every in [0, 2, 8, 1000] {
            let mut config = eval(&[1, 4, 9]);
            config.checkpoint_every = every;
            validate_config(&config).unwrap();
        }
        let mut config = eval(&[3]);
        config.checkpoint_path = None;
        assert!(error(&config).contains("requires --checkpoint-path"));
        for steps in [vec![0, 3], vec![3, 3], vec![7, 3]] {
            assert!(error(&eval(&steps)).contains("positive and strictly increasing"), "{steps:?}");
        }
        assert!(error(&eval(&[3, 10])).contains("below --total-steps 10"));
        let mut config = eval(&[3]);
        config.checkpoint_every = 1;
        assert!(error(&config).contains("does not support --checkpoint-every 1"));
        let mut config = sweep_test_config(2, 10);
        config.checkpoint_at_steps = vec![4];
        assert!(error(&config).contains("does not support --policy-sweep-fragments"));
        let mut config = eval(&[3]);
        config.shard = crate::shard::ShardPlan::new(0, 2).unwrap();
        assert!(error(&config).contains("does not support --shard-count > 1"));
        // Without steps nothing changes.
        validate_config(&eval(&[])).unwrap();
    }

    const EVAL_CHECKPOINTS_BASE_VECTOR: &str = "bcbef730a6bc46e6c1901e90b6ce5a5382b035292863ed5cfea0285da408cafe";
    const EVAL_CHECKPOINTS_VECTOR: &str = "2e395d5104892c355f6cd2609bcf3f5011a26407848fb805b5e262bf912584f3";

    #[test]
    fn eval_checkpoint_steps_append_to_the_profile_hash_like_python() {
        // Python: tests/test_sync_eval_checkpoints.py.
        let mut config = round_test_config(8);
        config.learners = 2;
        config.quorum = 2;
        config.grace_gamma = 0.8;
        config.grace_tau = 2.0;
        config.pipeline = 2;
        config.sync_interval_steps = 24.0;
        config.quorum_timeout_s = 900;
        config.final_ack_timeout_s = 900;
        config.outer_lr = 0.7;
        config.outer_momentum = 0.9;
        config.checkpoint_path = Some(std::path::PathBuf::from("/ignored/actor.ckpt"));
        config.checkpoint_every = 8;
        config.mark_final_checkpoint = true;
        config.require_profile_binding = true;
        let hex = |config: &Config| -> String {
            config.semantic_profile_hash().iter().map(|byte| format!("{byte:02x}")).collect()
        };
        assert_eq!(hex(&config), EVAL_CHECKPOINTS_BASE_VECTOR);
        config.checkpoint_at_steps = vec![3, 5];
        assert_eq!(hex(&config), EVAL_CHECKPOINTS_VECTOR);
        config.checkpoint_at_steps = vec![3, 6];
        assert_ne!(hex(&config), EVAL_CHECKPOINTS_VECTOR);
    }

    #[tokio::test]
    async fn policy_sweep_checkpoint_resume_mid_sweep_does_not_double_account() {
        let directory = std::env::temp_dir().join(format!(
            "yeto-policy-sweep-resume-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let checkpoint = directory.join("state.ckpt");
        let learner = member(0, 30);
        let (group, mut frames) = streaming_test_group(DTYPE_F32, false);
        let registry = registry_with_group(group);
        let mut config = sweep_test_config(2, 2);
        config.checkpoint_path = Some(checkpoint.clone());
        config.checkpoint_every = 1;
        let mut sync_seconds = 0.0;

        let mut before_crash = two_fragment_sweep_state();
        complete_round(
            &config,
            &mut before_crash,
            &registry,
            &mut sync_seconds,
            sweep_test_round(1, 0, 1, 321, learner),
        )
        .await
        .unwrap();
        assert_eq!(before_crash.global_step, 1);
        assert_eq!(before_crash.versions, vec![1, 0]);
        let partial = before_crash.ledger.get(&0).unwrap();
        assert_eq!((partial.merges, partial.steps, partial.tokens), (1, 0, 0));
        assert!(checkpoint.is_file());
        assert_eq!(
            chunked_inner_type(&frames.try_recv().unwrap()),
            MSG_BCAST_FRAGMENT
        );

        // Simulate a process crash after the first fragment's durable commit.
        let mut resumed = two_fragment_sweep_state();
        resumed.load_checkpoint(&checkpoint).unwrap();
        validate_resumed_policy_sweep(&config, &resumed).unwrap();
        assert_eq!(resumed.global_step, 1);
        assert_eq!(resumed.versions, vec![1, 0]);
        let partial = resumed.ledger.get(&0).unwrap();
        assert_eq!((partial.merges, partial.steps, partial.tokens), (1, 0, 0));

        complete_round(
            &config,
            &mut resumed,
            &registry,
            &mut sync_seconds,
            sweep_test_round(2, 1, 1, 321, learner),
        )
        .await
        .unwrap();
        let complete = resumed.ledger.get(&0).unwrap();
        assert_eq!(
            (complete.merges, complete.steps, complete.tokens),
            (2, 1, 321)
        );
        assert_eq!(resumed.global_step, 2);
        assert_eq!(resumed.versions, vec![1, 2]);

        let mut final_reload = two_fragment_sweep_state();
        final_reload.load_checkpoint(&checkpoint).unwrap();
        validate_resumed_policy_sweep(&config, &final_reload).unwrap();
        let complete = final_reload.ledger.get(&0).unwrap();
        assert_eq!(
            (complete.merges, complete.steps, complete.tokens),
            (2, 1, 321)
        );
        assert_eq!(final_reload.params, resumed.params);
        std::fs::remove_dir_all(&directory).ok();
    }

    #[tokio::test]
    async fn two_learner_three_fragment_sweeps_resume_at_every_mid_sweep_cut_exactly() {
        let directory = std::env::temp_dir().join(format!(
            "yeto-policy-sweep-matrix-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let registry = registry_with_group(test_group(member(0, 30)));
        let mut config = sweep_test_config(3, 6);
        config.learners = 2;
        config.quorum = 2;
        let mut sync_seconds = 0.0;

        let uninterrupted_path = directory.join("uninterrupted.ckpt");
        config.checkpoint_path = Some(uninterrupted_path.clone());
        let mut uninterrupted = three_fragment_sweep_state();
        for step in 1..=6 {
            complete_round(
                &config,
                &mut uninterrupted,
                &registry,
                &mut sync_seconds,
                two_learner_sweep_round(step),
            )
            .await
            .unwrap();
        }
        assert_eq!(uninterrupted.versions, vec![4, 5, 6]);
        assert!(uninterrupted.params.iter().all(|p| p.as_slice() == [-5.0]));
        for learner_id in 0..2 {
            let ledger = uninterrupted.ledger.get(&learner_id).unwrap();
            assert_eq!(ledger.merges, 6);
            assert_eq!(ledger.steps, 2);
            assert_eq!(ledger.tokens, u64::from(learner_id + 1) * (100 + 200));
        }
        let uninterrupted_bytes = std::fs::read(&uninterrupted_path).unwrap();

        for crash_step in [1, 2, 4, 5] {
            let checkpoint = directory.join(format!("resume-{crash_step}.ckpt"));
            config.checkpoint_path = Some(checkpoint.clone());
            let mut before_crash = three_fragment_sweep_state();
            for step in 1..=crash_step {
                complete_round(
                    &config,
                    &mut before_crash,
                    &registry,
                    &mut sync_seconds,
                    two_learner_sweep_round(step),
                )
                .await
                .unwrap();
            }
            for learner_id in 0..2 {
                let ledger = before_crash.ledger.get(&learner_id).unwrap();
                let completed_sweeps = crash_step / 3;
                let expected_tokens =
                    u64::from(learner_id + 1) * 100 * (1..=completed_sweeps).sum::<u64>();
                assert_eq!(ledger.merges, crash_step);
                assert_eq!(ledger.steps, completed_sweeps);
                assert_eq!(ledger.tokens, expected_tokens);
            }

            let mut resumed = three_fragment_sweep_state();
            resumed.load_checkpoint(&checkpoint).unwrap();
            validate_resumed_policy_sweep(&config, &resumed).unwrap();
            for step in crash_step + 1..=6 {
                complete_round(
                    &config,
                    &mut resumed,
                    &registry,
                    &mut sync_seconds,
                    two_learner_sweep_round(step),
                )
                .await
                .unwrap();
            }
            validate_resumed_policy_sweep(&config, &resumed).unwrap();
            assert_eq!(std::fs::read(&checkpoint).unwrap(), uninterrupted_bytes);
        }
        std::fs::remove_dir_all(&directory).ok();
    }

    #[tokio::test]
    async fn updated_broadcast_propagates_local_errors_but_tolerates_closed_streams() {
        let invalid_state = broadcast_test_state(9);
        let (connected, _receiver) = streaming_test_group(DTYPE_F32, false);
        let error = broadcast_updated_fragment(&invalid_state, &registry_with_group(connected), 0)
            .await
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("unknown tensor dtype 9"),
            "unexpected error: {error:#}"
        );

        let valid_state = broadcast_test_state(DTYPE_F32);
        let disconnected = test_group(member(0, 20));
        broadcast_updated_fragment(&valid_state, &registry_with_group(disconnected), 0)
            .await
            .unwrap();
    }

    #[test]
    fn duplicate_generation_registration_is_atomic_and_non_destructive() {
        let first = member(0, 10);
        let replacement = member(0, 11);
        let first_group = test_group(first);
        let mut registry = RegistryState::default();

        let now = Instant::now();
        assert_eq!(registry.register_group(first_group.clone(), now).map(|r| r.0), Ok(None));
        assert_eq!(
            registry.register_group(test_group(first), now).map(|r| r.0),
            Err(RegisterError::Duplicate)
        );
        assert!(Arc::ptr_eq(
            registry.groups.get(&first).unwrap(),
            &first_group
        ));
        assert_eq!(
            registry.register_group(test_group(replacement), now).map(|r| r.0),
            Ok(Some(first))
        );
        assert_eq!(registry.current.get(&0), Some(&replacement));
        assert!(registry.groups.contains_key(&first));
        assert!(registry.groups.contains_key(&replacement));
    }

    #[test]
    fn budget_reports_are_exact_idempotent_and_cover_logical_learners() {
        let mut reports = HashSet::new();
        record_budget_report(&mut reports, 8, member(0, 10), 8).unwrap();
        record_budget_report(&mut reports, 8, member(1, 20), 8).unwrap();
        assert_eq!(reports.len(), 2);
        record_budget_report(&mut reports, 8, member(1, 21), 8).unwrap();
        assert_eq!(reports.len(), 2);

        let mut wrong = HashSet::new();
        assert!(record_budget_report(&mut wrong, 8, member(0, 10), 7).is_err());
    }

    #[test]
    fn queued_budget_report_blocks_every_later_scheduler_action() {
        let cutoff = BudgetCutoff::new(true, Duration::from_secs(30));
        assert!(cutoff.try_linearize_work());

        // request() runs before dispatch queues Event::BudgetDone.  Repeating
        // it is idempotent and preserves the original absolute deadline.
        let deadline = cutoff.request().unwrap();
        assert_eq!(cutoff.request(), Some(deadline));

        // These three claims represent commit, pull/retry, and compute submit.
        // All use this same method in the scheduler and all must now fail.
        assert!(!cutoff.try_linearize_work());
        assert!(!cutoff.try_linearize_work());
        assert!(!cutoff.try_linearize_work());
    }

    #[tokio::test]
    async fn queued_budget_event_wins_simultaneous_compute_completion() {
        let cutoff = BudgetCutoff::new(true, Duration::from_secs(30));
        cutoff.request();
        let event = Some(Event::BudgetDone {
            member: member(0, 10),
            local_steps: 8,
        });
        // Both futures are Ready on their first poll.  An inner error is still
        // a completed scheduler compute task and avoids manufacturing private
        // ComputedMerge state solely for this arbitration test.
        let compute: ComputeJoin = Some(Ok(Err(anyhow::anyhow!(
            "synthetic ready compute completion"
        ))));

        let wake =
            prefer_event_over_compute(std::future::ready(event), std::future::ready(compute)).await;
        assert!(matches!(
            wake,
            SchedulerWake::Event(Some(Event::BudgetDone {
                member: Member {
                    learner_id: 0,
                    generation: 10
                },
                local_steps: 8
            }))
        ));
        assert!(!cutoff.try_linearize_work());
    }

    #[tokio::test]
    async fn cutoff_notification_interrupts_a_backpressured_pull_send() {
        let (control, _receiver) = mpsc::channel(1);
        assert!(control
            .try_send(OutFrame {
                msg_type: MSG_PULL_REQ,
                parts: vec![bytes::Bytes::new()],
                written: None,
            })
            .is_ok());
        let group = test_group_with_control(member(0, 10), control);
        let cutoff = Arc::new(BudgetCutoff::new(true, Duration::from_secs(30)));
        let task_group = group.clone();
        let task_cutoff = cutoff.clone();
        let send = tokio::spawn(async move {
            send_small_until_cutoff(&task_group, MSG_PULL_REQ, bytes::Bytes::new(), &task_cutoff)
                .await
        });
        tokio::task::yield_now().await;
        cutoff.request();
        let queued = tokio::time::timeout(Duration::from_secs(1), send)
            .await
            .expect("backpressured pull did not observe cutoff")
            .expect("pull send task panicked");
        assert!(!queued);
    }

    #[tokio::test]
    async fn budget_report_collection_times_out_on_missing_progress() {
        let (_sender, mut events) = mpsc::channel(1);
        let registry: Registry = Arc::new(Mutex::new(RegistryState::default()));
        let mut reports = HashSet::new();
        let result = collect_budget_reports(
            8,
            2,
            &mut reports,
            &mut events,
            &registry,
            Duration::from_millis(1),
            None,
            None,
        )
        .await;
        let error = match result {
            Ok(_) => panic!("pending report collection unexpectedly succeeded"),
            Err(error) => error,
        };
        let message = format!("{error:#}");
        assert!(message.contains("timed out"), "{message}");
        assert!(message.contains("no progress for [0, 1]"), "{message}");
        assert!(message.contains("received 0/2"), "{message}");
    }

    #[tokio::test]
    async fn heartbeat_renews_only_the_reporting_learners_progress_lease() {
        let (sender, mut events) = mpsc::channel(4);
        let completed = member(0, 10);
        let current = member(1, 20);
        let registry: Registry = Arc::new(Mutex::new(RegistryState::default()));
        {
            let mut registry = registry.lock().unwrap();
            registry.current.insert(0, completed);
            registry.current.insert(1, current);
        }
        let mut reports = HashSet::new();
        let collect = collect_budget_reports(
            8,
            2,
            &mut reports,
            &mut events,
            &registry,
            Duration::from_millis(40),
            None,
            Some((completed, 8)),
        );
        let produce = async move {
            tokio::time::sleep(Duration::from_millis(25)).await;
            sender
                .send(Event::Heartbeat {
                    member: current,
                    local_step: 7,
                })
                .await
                .unwrap();
            tokio::time::sleep(Duration::from_millis(25)).await;
            sender
                .send(Event::BudgetDone {
                    member: current,
                    local_steps: 8,
                })
                .await
                .unwrap();
        };
        let (result, ()) = tokio::join!(collect, produce);
        result.unwrap();
        assert_eq!(reports, HashSet::from([0, 1]));
    }

    #[test]
    fn final_ack_requires_an_eligible_generation_and_remains_permanent() {
        let first = member(0, 10);
        let ineligible = member(0, 11);
        let reconnected = member(1, 21);
        let expected = HashSet::from([0, 1]);
        let eligible = HashMap::from([
            (0, HashSet::from([first])),
            (1, HashSet::from([member(1, 20), reconnected])),
        ]);
        let mut acknowledged = HashMap::new();

        assert_eq!(
            record_final_ack(&expected, &eligible, &mut acknowledged, first, 7, 7),
            FinalAckDisposition::Accepted
        );
        assert_eq!(
            record_final_ack(&expected, &eligible, &mut acknowledged, ineligible, 7, 7,),
            FinalAckDisposition::IneligibleGeneration
        );
        // The first ACK stays accepted even if its socket later disconnects;
        // a reconnect generation explicitly sent the cut can satisfy ID 1.
        assert_eq!(acknowledged.get(&0), Some(&first));
        assert_eq!(
            record_final_ack(&expected, &eligible, &mut acknowledged, reconnected, 7, 7,),
            FinalAckDisposition::Accepted
        );
        assert_eq!(acknowledged, HashMap::from([(0, first), (1, reconnected)]));
    }

    #[tokio::test]
    async fn final_ack_after_quorum_timeout_but_before_final_timeout_succeeds() {
        let state = broadcast_test_state(DTYPE_F32);
        let (group, _frames) = streaming_test_group(DTYPE_F32, false);
        let registry = registry_with_group(group.clone());
        let expected = HashSet::from([group.member.learner_id]);
        let (event_sender, mut events) = mpsc::channel(1);
        let delayed_member = group.member;
        let delayed_step = state.global_step;
        let sender = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(1_100)).await;
            event_sender
                .send(Event::FinalAck {
                    member: delayed_member,
                    global_step: delayed_step,
                })
                .await
                .unwrap();
        });
        let mut cfg = round_test_config(0);
        cfg.quorum_timeout_s = 1;
        cfg.final_ack_timeout_s = 3;
        let started = Instant::now();

        finalize_learners(&cfg, &state, &mut events, &registry, &expected)
            .await
            .unwrap();
        sender.await.unwrap();

        assert!(started.elapsed() >= Duration::from_millis(1_000));
        assert!(started.elapsed() < Duration::from_secs(3));
    }

    #[tokio::test]
    async fn missing_final_ack_fails_at_final_timeout() {
        let state = broadcast_test_state(DTYPE_F32);
        let (group, _frames) = streaming_test_group(DTYPE_F32, false);
        let registry = registry_with_group(group.clone());
        let expected = HashSet::from([group.member.learner_id]);
        let (_event_sender, mut events) = mpsc::channel(1);
        let mut cfg = round_test_config(0);
        cfg.quorum_timeout_s = 3;
        cfg.final_ack_timeout_s = 1;
        let started = Instant::now();

        let error = finalize_learners(&cfg, &state, &mut events, &registry, &expected)
            .await
            .unwrap_err();

        assert!(
            format!("{error:#}").contains(
                "finalization timed out after 1s waiting for learner acknowledgements: [0]"
            ),
            "unexpected error: {error:#}"
        );
        assert!(started.elapsed() >= Duration::from_millis(900));
        assert!(started.elapsed() < Duration::from_secs(3));
    }

    #[tokio::test]
    async fn final_grace_finishes_without_a_silent_island_and_tapes_it() {
        let state = broadcast_test_state(DTYPE_F32);
        let (group, _frames) = streaming_test_group(DTYPE_F32, false);
        let registry = registry_with_group(group.clone());
        let expected = HashSet::from([group.member.learner_id]);
        let (_event_sender, mut events) = mpsc::channel(1);
        let dir = std::env::temp_dir().join(format!("yeto-final-grace-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let tape_path = dir.join("tape.jsonl");
        let _ = std::fs::remove_file(&tape_path);
        let mut cfg = round_test_config(0);
        cfg.final_ack_timeout_s = 30;
        cfg.membership.final_grace = Some(Duration::from_millis(300));
        cfg.event_tape = Some(tape_path.clone());
        let started = Instant::now();

        finalize_learners(&cfg, &state, &mut events, &registry, &expected)
            .await
            .expect("the grace window ends the run without the silent island");

        assert!(started.elapsed() >= Duration::from_millis(250));
        assert!(started.elapsed() < Duration::from_secs(5), "bounded by the grace, not the ack timeout");
        let tape = std::fs::read_to_string(&tape_path).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(tape.contains("\"kind\":\"final_grace_expired\""), "{tape}");
        assert!(tape.contains("\"missing\":[0]") && tape.contains("\"acknowledged\":[]"), "{tape}");
    }

    #[tokio::test]
    async fn final_grace_stops_waiting_for_an_island_that_left() {
        let state = broadcast_test_state(DTYPE_F32);
        let (group, _frames) = streaming_test_group(DTYPE_F32, false);
        let registry = registry_with_group(group.clone());
        let expected = HashSet::from([group.member.learner_id]);
        let (event_sender, mut events) = mpsc::channel(1);
        let member = group.member;
        registry.lock().unwrap().unregister(member);
        event_sender.send(Event::Disconnected { member }).await.unwrap();
        let mut cfg = round_test_config(0);
        cfg.membership.final_grace = Some(Duration::from_secs(30));
        let started = Instant::now();

        finalize_learners(&cfg, &state, &mut events, &registry, &expected).await.unwrap();

        assert!(started.elapsed() < Duration::from_secs(5), "a departed island is not waited for");
    }

    fn final_leased_registry(group: Arc<Group>, lease: Duration) -> (Registry, Config) {
        let mut cfg = round_test_config(0);
        cfg.learners = 2;
        cfg.membership.lease = Some(lease);
        let membership = Membership::new(cfg.membership.clone(), 2);
        let registry = Arc::new(Mutex::new(RegistryState::new(membership)));
        registry.lock().unwrap().register_group(group, Instant::now()).unwrap();
        (registry, cfg)
    }

    #[tokio::test]
    async fn final_cut_does_not_wait_for_an_absent_leased_learner() {
        let state = broadcast_test_state(DTYPE_F32);
        let (group, _frames) = streaming_test_group(DTYPE_F32, false);
        let (registry, mut cfg) = final_leased_registry(group.clone(), Duration::from_millis(300));
        cfg.final_ack_timeout_s = 5;
        // Learner 1 is expected but never connects; learner 0 acknowledges.
        let expected = HashSet::from([0, 1]);
        let (event_sender, mut events) = mpsc::channel(4);
        event_sender
            .send(Event::FinalAck { member: group.member, global_step: state.global_step })
            .await
            .unwrap();
        let started = Instant::now();

        finalize_learners(&cfg, &state, &mut events, &registry, &expected).await.unwrap();

        assert!(started.elapsed() >= Duration::from_millis(250));
        assert!(started.elapsed() < Duration::from_secs(3));
    }

    #[tokio::test]
    async fn final_cut_drops_a_learner_whose_lease_expires() {
        let state = broadcast_test_state(DTYPE_F32);
        let (group, _frames) = streaming_test_group(DTYPE_F32, false);
        let (registry, mut cfg) = final_leased_registry(group.clone(), Duration::from_millis(300));
        cfg.final_ack_timeout_s = 5;
        let expected = HashSet::from([0]);
        let (_event_sender, mut events) = mpsc::channel(1);

        let error = finalize_learners(&cfg, &state, &mut events, &registry, &expected)
            .await
            .unwrap_err();

        assert!(format!("{error:#}").contains("every learner's lease expired"), "{error:#}");
    }

    #[tokio::test]
    async fn final_cut_heartbeats_keep_a_slow_learner_expected() {
        let state = broadcast_test_state(DTYPE_F32);
        let (group, _frames) = streaming_test_group(DTYPE_F32, false);
        let (registry, mut cfg) = final_leased_registry(group.clone(), Duration::from_millis(300));
        cfg.final_ack_timeout_s = 5;
        let expected = HashSet::from([0]);
        let (event_sender, mut events) = mpsc::channel(4);
        let member = group.member;
        let step = state.global_step;
        let sender = tokio::spawn(async move {
            for _ in 0..4 {
                tokio::time::sleep(Duration::from_millis(150)).await;
                event_sender.send(Event::Heartbeat { member, local_step: 0 }).await.unwrap();
            }
            event_sender.send(Event::FinalAck { member, global_step: step }).await.unwrap();
        });

        finalize_learners(&cfg, &state, &mut events, &registry, &expected).await.unwrap();
        sender.await.unwrap();
    }

    #[test]
    fn startup_waits_for_all_learners_only_with_static_membership() {
        let mut cfg = round_test_config(0);
        cfg.learners = 4;
        cfg.quorum = 2;
        assert_eq!(startup_members(&cfg), 4);
        cfg.membership.lease = Some(Duration::from_secs(30));
        assert_eq!(startup_members(&cfg), 2);
        cfg.membership.quorum_rule = crate::membership::QuorumRule::Capacity { theta: 0.5, q_min: 3 };
        assert_eq!(startup_members(&cfg), 3);
    }

    #[test]
    fn grace_falls_back_to_cap_without_estimate() {
        assert_eq!(adaptive_grace(2.0, 0.8, None, 0.1, 0.1, CAP), CAP);
    }

    #[test]
    fn grace_uses_gamma_scaled_slack() {
        // slack = 2·1.0 − 0.5 − 0.5 = 1.0s; γ=0.8 → 800ms, under the 1s cap.
        let g = adaptive_grace(2.0, 0.8, Some(1.0), 0.5, 0.5, CAP);
        assert!((g.as_secs_f64() - 0.8).abs() < 1e-9, "got {g:?}");
    }

    #[test]
    fn grace_clamps_to_zero_and_cap() {
        // Negative slack → no grace.
        assert_eq!(
            adaptive_grace(2.0, 0.8, Some(0.1), 1.0, 1.0, CAP),
            Duration::ZERO
        );
        // Huge slack → capped.
        assert_eq!(adaptive_grace(2.0, 0.8, Some(60.0), 0.0, 0.0, CAP), CAP);
    }

    #[test]
    fn arrival_gaps_measure_joined_and_late_pushes() {
        let start = Instant::now();
        let mut gaps = ArrivalGaps::default();
        assert_eq!(gaps.quantile(0.9), None);
        gaps.note_accepted(9, 8, start); // first push starts the clock
        gaps.note_accepted(9, 8, start + Duration::from_secs(4)); // joined the round
        gaps.note_late(9, 8, start + Duration::from_secs(16)); // after the round closed
        gaps.note_late(10, 9, start + Duration::from_secs(30)); // round never seen: no gap
        assert_eq!(gaps.quantile(0.5), Some(4.0));
        assert_eq!(gaps.quantile(0.9), Some(16.0));
        assert_eq!(gaps.quantile(1.0), Some(16.0));
        // A relaunched attempt restarts its clock.
        gaps.forget(9, 8);
        gaps.note_accepted(9, 8, start + Duration::from_secs(40));
        gaps.note_accepted(9, 8, start + Duration::from_secs(41));
        assert_eq!(gaps.quantile(0.0), Some(1.0));
    }

    #[test]
    fn arrival_gaps_keep_a_bounded_window() {
        let start = Instant::now();
        let mut gaps = ArrivalGaps::default();
        for step in 0..(ARRIVAL_GAP_WINDOW as u64 + 10) {
            gaps.note_accepted(step, 0, start);
            gaps.note_accepted(step, 0, start + Duration::from_secs(step));
        }
        assert_eq!(gaps.gaps.len(), ARRIVAL_GAP_WINDOW);
        assert_eq!(gaps.quantile(0.0), Some(10.0)); // the 10 oldest gaps were dropped
        for step in 0..(ARRIVAL_FIRSTS_KEPT as u64 + 5) {
            gaps.note_accepted(1_000 + step, 1, start);
        }
        assert_eq!(gaps.firsts.len(), ARRIVAL_FIRSTS_KEPT);
        assert!(!gaps.firsts.contains_key(&(1_000, 1))); // oldest first arrival forgotten
    }

    #[test]
    fn terminal_rounds_are_the_last_round_of_each_fragment() {
        let unsharded = crate::shard::ShardPlan::default().schedule(4).unwrap();
        let terminal: Vec<u64> =
            (1..=12).filter(|&t| is_terminal_round(&unsharded, t, 12)).collect();
        assert_eq!(terminal, vec![9, 10, 11, 12]);
        // A total that is not a multiple of P: fragment 3 last merges at step 8.
        let terminal: Vec<u64> =
            (1..=10).filter(|&t| is_terminal_round(&unsharded, t, 10)).collect();
        assert_eq!(terminal, vec![7, 8, 9, 10]);
        // Shard 1 of 2 owns fragments 2..4 and runs steps 3, 4, 7, 8, 11, 12.
        let shard = crate::shard::ShardPlan::new(1, 2).unwrap().schedule(4).unwrap();
        let terminal: Vec<u64> = (1..=12)
            .filter(|&t| shard.owns_step(t) && is_terminal_round(&shard, t, 12))
            .collect();
        assert_eq!(terminal, vec![11, 12]);
    }

    #[test]
    fn terminal_grace_holds_a_last_round_past_the_cap_and_is_off_by_default() {
        let gaps = ArrivalGaps::default();
        let mut config = round_test_config(8);
        config.grace_ms = 30_000;
        config.grace_gamma = 0.8;
        config.grace_tau = 2.0;
        // No slack: the adaptive window is 0 s for a terminal round too when off.
        assert_eq!(round_grace(&config, true, Some(1.0), 5.0, 1.0, &gaps).0, Duration::ZERO);
        config.terminal_grace_ms = 120_000;
        assert_eq!(
            round_grace(&config, true, Some(1.0), 5.0, 1.0, &gaps),
            (Duration::from_secs(120), Duration::from_secs(120))
        );
        // Not a terminal round: unchanged.
        assert_eq!(round_grace(&config, false, Some(1.0), 5.0, 1.0, &gaps).0, Duration::ZERO);
    }

    #[test]
    fn grace_floor_takes_the_larger_bound_and_stays_off_by_default() {
        let start = Instant::now();
        let mut gaps = ArrivalGaps::default();
        assert_eq!(grace_floor(0, 0.9, &gaps), Duration::ZERO); // no gap measured yet
        assert_eq!(grace_floor(15_000, 0.9, &gaps), Duration::from_secs(15));
        for (step, secs) in [(1u64, 2u64), (2, 25), (3, 30)] {
            gaps.note_accepted(step, 0, start);
            gaps.note_late(step, 0, start + Duration::from_secs(secs));
        }
        assert_eq!(grace_floor(0, 0.0, &gaps), Duration::ZERO); // off
        assert_eq!(grace_floor(0, 0.5, &gaps), Duration::from_secs(25));
        assert_eq!(grace_floor(40_000, 0.5, &gaps), Duration::from_secs(40));
        // The arming site caps the larger of the adaptive window and the floor.
        // Inputs from a measured elastic run: τ·ξ_step − ξ_quorum − ξ_sync = 54 − 33.7 − 8.2 s,
        // so the adaptive window alone is under 10 s.
        let mut config = round_test_config(8);
        config.grace_ms = 300_000;
        config.grace_gamma = 0.8;
        config.grace_tau = 2.0;
        let (grace, floor) = round_grace(&config, false, Some(27.0), 33.7, 8.2, &gaps);
        assert!(grace < Duration::from_secs(10));
        assert_eq!(floor, Duration::ZERO);
        config.grace_arrival_quantile = 0.9;
        assert_eq!(round_grace(&config, false, Some(27.0), 33.7, 8.2, &gaps).0, Duration::from_secs(30));
        config.grace_ms = 20_000; // the cap still bounds the floor
        assert_eq!(round_grace(&config, false, Some(27.0), 33.7, 8.2, &gaps).0, Duration::from_secs(20));
        config.grace_ms = 300_000;
        config.grace_arrival_quantile = 0.0;
        config.grace_min_ms = 45_000;
        assert_eq!(
            round_grace(&config, false, Some(27.0), 33.7, 8.2, &gaps),
            (Duration::from_secs(45), Duration::from_secs(45))
        );
    }

    #[test]
    fn launch_interval_adapts_to_step_time() {
        let floor = Duration::from_millis(100);
        // No estimate yet: manual floor only.
        assert_eq!(launch_interval(floor, 24.0, 4, None), floor);
        // Estimate present: H*step/P = 24*1.0/4 = 6s dominates the floor.
        assert_eq!(
            launch_interval(floor, 24.0, 4, Some(1.0)),
            Duration::from_secs_f64(6.0)
        );
        // Fast steps: adaptive floor (24*0.005/4 = 30ms) below manual -> manual wins.
        assert_eq!(launch_interval(floor, 24.0, 4, Some(0.005)), floor);
        // H target disabled: manual floor only.
        assert_eq!(launch_interval(floor, 0.0, 4, Some(1.0)), floor);
    }

    #[test]
    fn step_rates_estimate_from_consecutive_pushes() {
        let mut rates = StepRates::default();
        let t0 = Instant::now();
        let first = member(1, 10);
        let second = member(2, 20);
        rates.note(first, 100, t0);
        assert_eq!(rates.max_step_secs_for(&[first]), None); // one sample: no estimate yet
        rates.note(first, 110, t0 + Duration::from_secs(5));
        let est = rates.max_step_secs_for(&[first]).unwrap();
        assert!(
            (est - 0.5).abs() < 1e-9,
            "10 steps over 5s = 0.5 s/step, got {est}"
        );
        // A slower learner dominates the estimate.
        rates.note(second, 10, t0);
        rates.note(second, 12, t0 + Duration::from_secs(4));
        assert!((rates.max_step_secs_for(&[first, second]).unwrap() - 2.0).abs() < 1e-9);
        assert!((rates.max_step_secs_for(&[first]).unwrap() - 0.5).abs() < 1e-9);
    }

    #[test]
    fn late_carry_is_off_for_strict_unbounded_and_fixed_roster_runs() {
        assert!(LateCarry::new(Some(0), false).is_none());
        assert!(LateCarry::new(None, false).is_none());
        assert!(LateCarry::new(Some(2), true).is_none());
        assert!(LateCarry::new(Some(2), false).is_some());
    }

    #[test]
    fn late_push_queues_then_joins_the_next_round_of_its_fragment() {
        let mut carry = LateCarry::new(Some(2), false).unwrap();
        let island = member(1, 10);
        // Round t=7 of fragment 1 (base 5) closed without island 1; the
        // fragment is now at version 7 and its next round is not open yet.
        let mut late = test_push_for(1, 5);
        late.global_step = 7;
        let mut rounds: Vec<Round> = Vec::new();
        assert_eq!(carry.carry(&mut rounds, island, late, 8, 7), CarryOutcome::Queued);
        let mut next = test_round(vec![member(0, 10), island]);
        next.t = 9;
        next.base_version = 7;
        let attached = carry.attach_queued(&mut next);
        assert_eq!(attached.len(), 1);
        assert_eq!(attached[0].2, Ok(2));
        assert_eq!(next.carried.len(), 1);
        assert!(next.pushes.is_empty(), "a carried delta takes no quorum slot");
        // The island still answers the new round from its new anchor.
        let mut fresh = test_push_for(1, 7);
        fresh.global_step = 9;
        assert_eq!(
            route_push(&mut [next], island, fresh, Some(2), false),
            PushDisposition::Accepted
        );
    }

    #[test]
    fn queued_late_push_holds_wire_bytes_and_decodes_bit_identically() {
        let vals: Vec<f32> = (0..1000).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013).collect();
        let bytes = crate::protocol::encode_i4(&vals, 64);
        let segments = push_segments(DTYPE_F32_PUSH_I4, vals.len(), &[600, 400]).unwrap();
        let wire = PushWire { dtype: DTYPE_F32_PUSH_I4, segments, bytes: Vec::new() };
        let eager = decode_push_segments_to_gradient(&wire, &bytes).unwrap();
        assert!(bytes.len() < 4 * vals.len());
        let mut late = test_push_for(1, 5);
        late.global_step = 7;
        late.outer_gradient = eager.clone();
        late.wire = Some(PushWire { bytes, ..wire });
        let mut carry = LateCarry::new(Some(2), false).unwrap();
        let island = member(1, 10);
        let mut rounds: Vec<Round> = Vec::new();
        assert_eq!(carry.carry(&mut rounds, island, late, 8, 7), CarryOutcome::Queued);
        for queued in carry.queued.values().flatten() {
            assert!(queued.1.outer_gradient.is_empty(), "queued push keeps only wire bytes");
            assert!(queued.1.wire.is_some());
        }
        let mut next = test_round(vec![member(0, 10), island]);
        next.t = 9;
        next.base_version = 7;
        assert_eq!(carry.attach_queued(&mut next).len(), 1);
        let got = &next.carried[0];
        let got_bits: Vec<u32> = got.1.outer_gradient.iter().map(|v| v.to_bits()).collect();
        let want_bits: Vec<u32> = eager.iter().map(|v| v.to_bits()).collect();
        assert_eq!(got_bits, want_bits);
    }

    #[test]
    fn late_push_joins_an_already_open_later_round() {
        let mut carry = LateCarry::new(Some(2), false).unwrap();
        let mut open = test_round(vec![member(0, 10)]);
        open.t = 9;
        open.base_version = 7;
        let mut late = test_push_for(1, 5);
        late.global_step = 7;
        let mut rounds = vec![open];
        assert_eq!(
            carry.carry(&mut rounds, member(1, 10), late, 10, 7),
            CarryOutcome::Attached { step: 9, lag: 2 }
        );
        assert_eq!(rounds[0].carried.len(), 1);
    }

    #[test]
    fn late_push_beyond_the_lag_bound_or_for_an_open_attempt_is_refused() {
        let mut carry = LateCarry::new(Some(1), false).unwrap();
        let mut late = test_push_for(1, 5);
        late.global_step = 7;
        assert_eq!(
            carry.carry(&mut Vec::new(), member(1, 10), late, 8, 7),
            CarryOutcome::Rejected(PushDisposition::StaleBase)
        );
        // Same step and fragment still open under attempt 2: not late.
        let mut retried = test_round(vec![member(1, 10)]);
        retried.attempt = 2;
        let mut stale_attempt = test_push_for(1, 5);
        stale_attempt.global_step = 7;
        assert_eq!(
            carry.carry(&mut vec![retried], member(1, 10), stale_attempt, 8, 5),
            CarryOutcome::Rejected(PushDisposition::OutOfRound)
        );
        // A never-launched step is not late either.
        let mut future = test_push_for(1, 5);
        future.global_step = 9;
        assert_eq!(
            carry.carry(&mut Vec::new(), member(1, 10), future, 8, 7),
            CarryOutcome::Rejected(PushDisposition::OutOfRound)
        );
        assert!(carry.queued.is_empty());
    }

    #[test]
    fn a_gathered_anchor_yields_one_delta_across_reconnects() {
        // Island 1 answered round t=7 of fragment 1 from anchor 5; the delta
        // is gathered. The link drops, the learner redials (generation 11),
        // releases its spent anchor and answers the next pull from the same
        // anchor 5 before the round's broadcast reached it: refused.
        let mut carry = LateCarry::new(Some(4), false).unwrap();
        let (old, new) = (member(1, 10), member(1, 11));
        carry.note_gathered(old, 1, 5);
        let again = test_push_for(1, 5);
        assert!(carry.reuses_anchor(new, &again));
        // The connection that pushed it may answer the next round from the
        // same anchor (it has not installed the newer version yet).
        assert!(!carry.reuses_anchor(old, &again));
        // From the broadcast it then gets (version 7) it pushes again.
        assert!(!carry.reuses_anchor(new, &test_push_for(1, 7)));
        // A restart of that round drops the gathered delta: the anchor is
        // free for the new attempt, from either connection.
        carry.release_anchor(old, &test_push_for(1, 5));
        assert!(!carry.reuses_anchor(new, &again));
        // A restarted syncer starts with nothing taken: the delta it lost is
        // merged once when the island answers from that anchor again.
        let fresh = LateCarry::new(Some(4), false).unwrap();
        assert!(!fresh.reuses_anchor(new, &again));
    }

    #[test]
    fn a_carried_anchor_yields_one_delta() {
        let mut carry = LateCarry::new(Some(2), false).unwrap();
        let island = member(1, 10);
        let push = test_push_for(1, 5);
        assert!(!carry.reuses_anchor(island, &push));
        carry.spend_anchor(island, 1, 5);
        assert!(carry.reuses_anchor(island, &push));
        assert!(carry.reuses_anchor(island, &test_push_for(1, 3)));
        assert!(!carry.reuses_anchor(island, &test_push_for(1, 7)));
        // The island's next connection may not spend it again (a redialed
        // learner answers from the same anchor); another island or
        // fragment is unaffected.
        assert!(carry.reuses_anchor(member(1, 11), &push));
        assert!(!carry.reuses_anchor(member(3, 10), &test_push_for(1, 5)));
        let mut elsewhere = test_push_for(1, 5);
        elsewhere.fragment_id += 1;
        assert!(!carry.reuses_anchor(island, &elsewhere));
        // A late push from an anchor already merged by its own round is not
        // carried; a restart clears the gathered push and frees the anchor.
        let other = member(2, 10);
        carry.note_gathered(other, 1, 5);
        let mut late = test_push_for(2, 5);
        late.global_step = 7;
        assert_eq!(
            carry.carry(&mut Vec::new(), other, late, 8, 7),
            CarryOutcome::Rejected(PushDisposition::Duplicate)
        );
        carry.release_anchor(other, &test_push_for(2, 5));
        let mut late = test_push_for(2, 5);
        late.global_step = 7;
        assert_eq!(carry.carry(&mut Vec::new(), other, late, 8, 7), CarryOutcome::Queued);
    }

    #[test]
    fn carried_delta_counts_towards_quorum_and_responders() {
        // Regression: at quorum 1 a round whose only delta from the fast
        // island arrived as a late carry (anchor spent) waited for the
        // stalled island instead of closing after grace.
        let fast = member(0, 1);
        let slow = member(1, 1);
        let mut round = test_round(vec![fast, slow]);
        round.carry_answers = true;
        round.quorum_size = 1;
        round.quorum_deadline = Instant::now() + Duration::from_secs(3600);
        assert!(!round.quorum_reached());
        assert_eq!(attach_carry(&mut round, fast, test_push_for(0, 4), 1), Ok(1));
        assert!(round.pushes.is_empty());
        assert!(round.quorum_reached());
        // Grace still applies, as for an own push.
        round.grace_deadline = Some(Instant::now() + Duration::from_secs(3600));
        assert_eq!(round_action(&round, Instant::now()), RoundAction::Wait);
        round.grace_deadline = Some(Instant::now() - Duration::from_millis(1));
        assert_eq!(round_action(&round, Instant::now()), RoundAction::Complete);
    }

    #[test]
    fn carried_delta_stays_outside_quorum_when_the_flag_is_off() {
        let fast = member(0, 1);
        let mut round = test_round(vec![fast, member(1, 1)]);
        round.quorum_size = 1;
        round.quorum_deadline = Instant::now() + Duration::from_secs(3600);
        assert_eq!(attach_carry(&mut round, fast, test_push_for(0, 4), 1), Ok(1));
        assert!(!round.quorum_reached());
        assert_eq!(round_action(&round, Instant::now()), RoundAction::Wait);
    }

    #[test]
    fn a_carried_delta_answers_for_its_island_only_once_that_island_was_refused_for_the_spent_anchor() {
        let fast = member(0, 1);
        let slow = member(1, 1);
        let mut round = test_round(vec![fast, slow]);
        round.quorum_size = 1;
        round.quorum_deadline = Instant::now() + Duration::from_secs(3600);
        assert_eq!(attach_carry(&mut round, slow, test_push_for(1, 4), 1), Ok(1));
        assert!(!round.quorum_reached()); // carries stay outside quorum (flag off)
        assert!(!round.answer_with_carry(fast)); // no delta of the fast island is carried here
        assert!(!round.quorum_reached());
        assert!(round.answer_with_carry(slow)); // its own push was refused: anchor_reused
        assert!(round.answer_with_carry(slow)); // once is enough; a second refusal changes nothing
        assert_eq!(round.carry_refused, vec![slow]);
        assert!(round.quorum_reached() && round.responders() == vec![&slow]);
    }

    /// A round of step 7, fragment 1, attempt 1 holding a delta of `slow`
    /// (generation 1) carried from an earlier round.
    fn round_with_a_carry(slow: Member) -> Round {
        let mut round = test_round(vec![member(0, 1), slow]);
        round.quorum_size = 1;
        round.quorum_deadline = Instant::now() + Duration::from_secs(3600);
        assert_eq!(attach_carry(&mut round, slow, test_push_for(slow.learner_id, 4), 1), Ok(1));
        round
    }

    #[test]
    fn a_refused_push_marks_its_carry_only_for_its_own_step_fragment_and_attempt() {
        let slow = member(1, 1);
        let refused = |step: u64, fragment: u32, attempt: u32| {
            let mut push = test_push_for(1, 4);
            push.global_step = step;
            push.fragment_id = fragment;
            push.round_attempt = attempt;
            push
        };
        // another attempt (a push of the attempt before, refused late), an earlier
        // step of the fragment, another fragment: nothing is marked
        for (step, fragment, attempt) in [(7, 1, 2), (7, 1, 0), (3, 1, 1), (7, 0, 1), (8, 1, 1)] {
            let mut rounds = vec![round_with_a_carry(slow)];
            assert!(!note_carry_refused(&mut rounds, slow, &refused(step, fragment, attempt)), "{step} {fragment} {attempt}");
            assert!(rounds[0].carry_refused.is_empty() && !rounds[0].quorum_reached());
        }
        // of two open rounds, only the one the push answers
        let mut other = round_with_a_carry(slow);
        other.p = 0;
        other.t = 8;
        let mut rounds = vec![other, round_with_a_carry(slow)];
        assert!(note_carry_refused(&mut rounds, slow, &refused(7, 1, 1)));
        assert!(rounds[0].carry_refused.is_empty() && rounds[1].carry_refused == vec![slow]);
        assert!(rounds[1].quorum_reached() && !rounds[0].quorum_reached());
    }

    #[test]
    fn a_new_incarnation_does_not_answer_with_the_carry_of_the_old_generation() {
        let old = member(1, 1);
        let new = member(1, 2);
        let mut rounds = vec![round_with_a_carry(old)];
        rounds[0].expected_members = vec![member(0, 1), new];
        let mut push = test_push_for(1, 4);
        push.global_step = 7;
        assert!(!note_carry_refused(&mut rounds, new, &push));
        assert!(rounds[0].carry_refused.is_empty() && !rounds[0].quorum_reached());
    }

    #[test]
    fn a_carry_answer_stops_counting_once_its_island_is_no_longer_expected() {
        // Forgotten (lease, LEAVE) after it was refused for the spent anchor.
        let slow = member(1, 1);
        let mut round = round_with_a_carry(slow);
        assert!(round.answer_with_carry(slow) && round.quorum_reached());
        assert!(round.forget_unanswered(slow));
        assert!(!round.quorum_reached() && round.responders().is_empty());
        // Rebound to a new generation: the old generation's answer does not
        // count for the new one, which has not been refused yet.
        let old = member(1, 1);
        let new = member(1, 2);
        let registry = Arc::new(Mutex::new(RegistryState::default()));
        registry.lock().unwrap().register_group(test_group(new), Instant::now()).unwrap();
        let mut rounds = vec![round_with_a_carry(old)];
        assert!(rounds[0].answer_with_carry(old) && rounds[0].quorum_reached());
        assert_eq!(rebind_current_unanswered_rounds(&registry, &mut rounds, new).len(), 1);
        assert!(!rounds[0].quorum_reached() && rounds[0].responders().is_empty());
    }

    #[test]
    fn a_rebound_generation_refused_for_the_spent_anchor_answers_with_the_old_generations_carry() {
        let old = member(1, 1);
        let new = member(1, 2);
        let newest = member(1, 3);
        let registry = Arc::new(Mutex::new(RegistryState::default()));
        registry.lock().unwrap().register_group(test_group(new), Instant::now()).unwrap();
        let mut rounds = vec![round_with_a_carry(old)];
        assert_eq!(rebind_current_unanswered_rounds(&registry, &mut rounds, new).len(), 1);
        assert_eq!(rounds[0].expected_members, vec![member(0, 1), new]);
        assert!(!rounds[0].quorum_reached()); // nothing answers before the refusal
        let mut push = test_push_for(1, 4);
        push.global_step = 7;
        assert!(note_carry_refused(&mut rounds, new, &push));
        assert!(rounds[0].quorum_reached() && rounds[0].responders() == vec![&new]);
        // A second reconnect hands the carry on again; the refusal of the
        // generation before does not answer for the newest one.
        {
            let mut registry = registry.lock().unwrap();
            registry.groups.remove(&new);
            registry.register_group(test_group(newest), Instant::now()).unwrap();
        }
        assert_eq!(rebind_current_unanswered_rounds(&registry, &mut rounds, newest).len(), 1);
        assert!(!rounds[0].quorum_reached());
        assert!(!note_carry_refused(&mut rounds, old, &push)); // not expected any more
        assert!(note_carry_refused(&mut rounds, newest, &push));
        assert!(rounds[0].quorum_reached() && rounds[0].responders() == vec![&newest]);
        // The carried delta itself keeps the generation that pushed it.
        assert_eq!(rounds[0].carried[0].0, old);
    }

    #[test]
    fn a_carry_of_an_older_generation_attached_after_a_reconnect_answers_for_the_expected_generation() {
        let (old, new) = (member(1, 1), member(1, 2));
        // The round was launched (or rebound) for the new generation before the
        // old generation's queued late delta was attached to it.
        let mut round = test_round(vec![member(0, 1), new]);
        round.quorum_size = 1;
        assert_eq!(attach_carry(&mut round, old, test_push_for(1, 4), 1), Ok(1));
        assert_eq!(round.carry_heirs, vec![(old, new)]);
        assert!(!round.quorum_reached()); // nothing answers before the refusal
        let mut push = test_push_for(1, 4);
        push.global_step = round.t;
        push.fragment_id = round.p as u32;
        push.round_attempt = round.attempt;
        let mut rounds = vec![round];
        assert!(note_carry_refused(&mut rounds, new, &push));
        assert!(rounds[0].quorum_reached() && rounds[0].responders() == vec![&new]);
        // A second delta of the old generation does not map it twice.
        assert_eq!(attach_carry(&mut rounds[0], old, test_push_for(1, 3), 2), Ok(2));
        assert_eq!(rounds[0].carry_heirs, vec![(old, new)]);
        // Its own expected generation, an unknown island, or a newer generation
        // than the expected one: no mapping.
        let mut round = test_round(vec![member(0, 1), old]);
        assert_eq!(attach_carry(&mut round, old, test_push_for(1, 4), 1), Ok(1));
        assert_eq!(attach_carry(&mut round, member(2, 1), test_push_for(2, 4), 1), Ok(1));
        assert_eq!(attach_carry(&mut round, new, test_push_for(1, 4), 1), Ok(1));
        assert!(round.carry_heirs.is_empty());
    }

    #[test]
    fn with_carry_answers_round_a_newer_generation_is_answered_by_the_old_carry_only_once_refused() {
        let (old, new) = (member(1, 1), member(1, 2));
        let registry = Arc::new(Mutex::new(RegistryState::default()));
        registry.lock().unwrap().register_group(test_group(new), Instant::now()).unwrap();
        let mut rounds = vec![round_with_a_carry(old)];
        rounds[0].carry_answers = true;
        assert!(rounds[0].quorum_reached() && rounds[0].responders() == vec![&old]);
        assert_eq!(rebind_current_unanswered_rounds(&registry, &mut rounds, new).len(), 1);
        // The new generation may still answer from a fresh anchor: the old
        // carry does not answer for it yet, flag or not ...
        assert!(!rounds[0].quorum_reached());
        // ... until it is refused for the spent anchor.
        let mut push = test_push_for(1, 4);
        push.global_step = 7;
        assert!(note_carry_refused(&mut rounds, new, &push));
        assert!(rounds[0].quorum_reached() && rounds[0].responders() == vec![&new]);
        // The same for a carry attached after the reconnect.
        let mut round = test_round(vec![member(0, 1), new]);
        round.carry_answers = true;
        round.quorum_size = 1;
        assert_eq!(attach_carry(&mut round, old, test_push_for(1, 4), 1), Ok(1));
        assert!(!round.quorum_reached());
        assert!(round.answer_with_carry(new));
        assert!(round.quorum_reached() && round.responders() == vec![&new]);
    }

    #[test]
    fn a_carry_only_quorum_commits_at_once_only_when_every_other_island_settled_the_attempt() {
        let (fast, slow, third) = (member(0, 1), member(1, 1), member(2, 1));
        let waiting = |members: Vec<Member>| {
            let mut round = test_round(members);
            round.quorum_size = 1;
            round.quorum_deadline = Instant::now() + Duration::from_secs(3600);
            round.grace_deadline = Some(Instant::now() + Duration::from_secs(3600)); // the carry window
            assert_eq!(attach_carry(&mut round, slow, test_push_for(1, 4), 1), Ok(1));
            assert!(round.answer_with_carry(slow));
            assert!(round.carry_only_quorum());
            round
        };
        // The fast island may still answer: wait (for the carry window).
        let round = waiting(vec![fast, slow]);
        assert!(!round.others_settled());
        assert_eq!(round_action(&round, Instant::now()), RoundAction::Wait);
        // It was refused, refused as ahead, or excused: commit now.
        let mut refused = waiting(vec![fast, slow]);
        refused.note_refused(fast);
        let mut ahead = waiting(vec![fast, slow]);
        ahead.refused_ahead.push(fast);
        let mut excused = waiting(vec![fast, slow]);
        excused.excused.push(fast);
        for round in [&refused, &ahead, &excused] {
            assert!(round.others_settled());
            assert_eq!(round_action(round, Instant::now()), RoundAction::Complete);
        }
        // A third island still unsettled keeps it waiting.
        let mut three = waiting(vec![fast, slow, third]);
        three.note_refused(fast);
        assert!(!three.others_settled());
        assert_eq!(round_action(&three, Instant::now()), RoundAction::Wait);
        // A refusal of an island the round does not expect settles nothing.
        let mut stranger = waiting(vec![fast, slow]);
        stranger.note_refused(third);
        assert!(stranger.refused_other.is_empty() && !stranger.others_settled());
        // An own push reaches the quorum: not carry-only, ordinary grace applies.
        let mut own = waiting(vec![fast, slow, third]);
        own.pushes.insert(fast, test_push_for(0, 5));
        assert!(!own.carry_only_quorum());
        assert_eq!(round_action(&own, Instant::now()), RoundAction::Wait);
        // A new attempt drops the refusals.
        refused.clear_attempt_answers();
        assert!(refused.refused_other.is_empty());
    }

    #[test]
    fn a_refused_push_without_a_carry_in_its_round_settles_its_island_for_that_attempt() {
        let (fast, slow) = (member(0, 1), member(1, 1));
        let mut rounds = vec![round_with_a_carry(slow)];
        let mut push = test_push_for(0, 4);
        push.global_step = 7;
        assert!(!note_carry_refused(&mut rounds, fast, &push));
        assert_eq!(rounds[0].refused_other, vec![fast]);
        assert!(rounds[0].carry_refused.is_empty() && !rounds[0].quorum_reached());
        // A stale base is a refusal too (its slot is released as well).
        let mut round = test_round(vec![fast, slow]);
        round.base_version = 9;
        let mut rounds = vec![round];
        let mut stale = test_push_for(0, 4);
        stale.global_step = rounds[0].t;
        stale.fragment_id = rounds[0].p as u32;
        stale.round_attempt = rounds[0].attempt;
        assert_eq!(route_push(&mut rounds, fast, stale, Some(2), false), PushDisposition::StaleBase);
        assert_eq!(rounds[0].refused_other, vec![fast]);
    }

    #[test]
    fn the_carry_window_gives_way_to_an_ordinary_grace_window_once_own_pushes_reach_the_quorum() {
        let (fast, slow, third) = (member(0, 1), member(1, 1), member(2, 1));
        let mut round = test_round(vec![fast, slow, third]);
        round.quorum_size = 1;
        assert_eq!(attach_carry(&mut round, slow, test_push_for(1, 4), 1), Ok(1));
        assert!(!round.grace_to_arm()); // no quorum yet
        assert!(round.answer_with_carry(slow));
        assert!(round.grace_to_arm());
        round.grace_deadline = Some(Instant::now() + Duration::from_secs(450));
        round.carry_window = true;
        assert!(!round.grace_to_arm()); // still carry-only: the window stands
        round.pushes.insert(fast, test_push_for(0, 5));
        assert!(round.grace_to_arm());
        // An ordinary grace window is not armed twice.
        round.carry_window = false;
        assert!(!round.grace_to_arm());
    }

    #[test]
    fn the_carry_window_is_the_others_expected_arrival_bounded_by_the_step_time_and_half_the_quorum_timeout() {
        let mut config = round_test_config(4);
        config.quorum_timeout_s = 80;
        let cap = Duration::from_secs(10);
        let mut gaps = ArrivalGaps::default();
        // No step-time estimate: the bound, whatever the gaps or the grace.
        assert_eq!(carry_only_window(&config, Duration::ZERO, None, &gaps), cap);
        gaps.note(Duration::from_secs(1));
        assert_eq!(carry_only_window(&config, Duration::ZERO, None, &gaps), cap);
        // The largest of the grace, the step time and the gap quantile.
        assert_eq!(carry_only_window(&config, Duration::ZERO, Some(2.0), &gaps), Duration::from_secs(2));
        gaps.note(Duration::from_secs(3));
        assert_eq!(carry_only_window(&config, Duration::ZERO, Some(2.0), &gaps), Duration::from_secs(3));
        assert_eq!(carry_only_window(&config, Duration::from_secs(4), Some(2.0), &gaps), Duration::from_secs(4));
        // Bounded by two steps (or the grace) ...
        assert_eq!(carry_only_window(&config, Duration::ZERO, Some(1.0), &gaps), Duration::from_secs(2));
        assert_eq!(carry_only_window(&config, Duration::from_secs(3), Some(1.0), &gaps), Duration::from_secs(3));
        // ... not by the no-estimate bound: a step longer than an eighth of the timeout is waited for ...
        assert_eq!(carry_only_window(&config, Duration::ZERO, Some(30.0), &gaps), Duration::from_secs(30));
        // ... up to half the quorum timeout.
        assert_eq!(carry_only_window(&config, Duration::ZERO, Some(50.0), &gaps), Duration::from_secs(40));
        assert_eq!(carry_only_window(&config, Duration::from_secs(70), Some(1.0), &gaps), Duration::from_secs(40));
        // A K3.1-like step of 300 s at the default 900 s timeout.
        config.quorum_timeout_s = 900;
        assert_eq!(carry_only_window(&config, Duration::ZERO, Some(300.0), &gaps), Duration::from_secs(300));
        config.quorum_timeout_s = 80;
        config.grace_arrival_quantile = 0.5;
        assert_eq!(carry_only_window(&config, Duration::ZERO, Some(0.5), &gaps), Duration::from_secs(1));
    }

    #[test]
    fn a_new_attempt_drops_the_carry_answers_of_the_last_one() {
        let slow = member(1, 1);
        let mut round = round_with_a_carry(slow);
        assert!(round.answer_with_carry(slow) && round.quorum_reached());
        round.clear_attempt_answers();
        assert!(round.carry_refused.is_empty() && !round.quorum_reached());
        assert_eq!(round.carried.len(), 1); // the carried delta itself stays in the round
    }

    #[test]
    fn carried_delta_completes_a_round_once_every_expected_island_answered() {
        let fast = member(0, 1);
        let slow = member(1, 1);
        let mut round = test_round(vec![fast, slow]);
        round.carry_answers = true;
        round.quorum_size = 2;
        round.quorum_deadline = Instant::now() + Duration::from_secs(3600);
        assert_eq!(attach_carry(&mut round, fast, test_push_for(0, 4), 1), Ok(1));
        assert_eq!(round_action(&round, Instant::now()), RoundAction::Wait);
        assert_eq!(
            route_push(std::slice::from_mut(&mut round), slow, test_push_for(1, 5), Some(1), false),
            PushDisposition::Accepted
        );
        assert_eq!(round_action(&round, Instant::now()), RoundAction::Complete);
    }

    #[test]
    fn carried_delta_of_an_unexpected_member_does_not_count() {
        let expected = member(0, 1);
        let replaced = member(0, 0);
        let mut round = test_round(vec![expected]);
        round.carry_answers = true;
        round.quorum_size = 1;
        assert_eq!(attach_carry(&mut round, replaced, test_push_for(0, 4), 1), Ok(1));
        assert!(!round.quorum_reached());
        // A carried push from the same island counts once.
        assert_eq!(attach_carry(&mut round, expected, test_push_for(0, 4), 1), Ok(1));
        assert_eq!(attach_carry(&mut round, expected, test_push_for(0, 5), 1), Ok(0));
        assert_eq!(round.responders().len(), 1);
    }

    fn carried_merge(cfg: &Config) -> f32 {
        let mut st = two_fragment_streaming_state();
        st.versions[0] = 4;
        let island = member(0, 1);
        let late = member(1, 1);
        let mut round = test_round(vec![island, late]);
        round.p = 0;
        round.t = 6;
        round.base_version = 4;
        round.fold = round_fold(cfg, &st, 0, &round.expected_members, 1);
        let mut own = test_push_for(0, 4);
        own.fragment_id = 0;
        own.global_step = 6;
        own.outer_gradient = vec![1.0];
        assert_eq!(
            route_push(std::slice::from_mut(&mut round), island, own, Some(2), false),
            PushDisposition::Accepted
        );
        let mut carried = test_push_for(1, 2);
        carried.fragment_id = 0;
        carried.c_tokens = 40; // tokens^2/steps: 4x the own push's weight
        carried.outer_gradient = vec![3.0];
        assert_eq!(attach_carry(&mut round, late, carried, 2), Ok(2));
        let merge = prepare_round_compute(cfg, &st, &mut round).unwrap().finish_inline().unwrap();
        st.commit_merge(merge).unwrap();
        st.params[0][0]
    }

    #[test]
    fn carried_delta_merges_against_its_own_base_with_its_token_weight() {
        // Outer lr 1, no momentum: the fragment moves by minus the weighted
        // mean outer gradient, (1·1 + 4·3) / 5 = 2.6.
        let mut cfg = round_test_config(1);
        cfg.max_base_lag = Some(2);
        cfg.learner_weight = LearnerWeight::Tokens2OverSteps;
        assert!((carried_merge(&cfg) + 2.6).abs() < 1e-6);
        let mut streaming = cfg.clone();
        streaming.weighted_fold = WeightedFoldMode::Streaming;
        assert!((carried_merge(&streaming) + 2.6).abs() < 1e-6);
        // Carry discount 0.5 per version, lag 2: weight 4 · 0.25 = 1.
        let mut discounted = cfg.clone();
        discounted.membership.carry_gamma = 0.5;
        assert!((carried_merge(&discounted) + 2.0).abs() < 1e-6);
    }

    #[test]
    fn stale_lag_window_admits_a_push_past_max_base_lag_with_a_decaying_weight() {
        // Round base 4, late push from base 0: lag 4 > --max-base-lag 2.
        let late_round = || {
            let mut round = test_round(vec![member(0, 1), member(1, 1)]);
            round.p = 0;
            round.t = 6;
            round.base_version = 4;
            round
        };
        let stale = || {
            let mut push = test_push_for(1, 0);
            push.fragment_id = 0;
            push.global_step = 6;
            push
        };
        let mut cfg = round_test_config(1);
        cfg.max_base_lag = Some(2);
        // Default: refused, in-round and as a carry.
        let limit = cfg.membership.admit_lag(cfg.max_base_lag);
        let mut round = late_round();
        assert_eq!(
            route_push(std::slice::from_mut(&mut round), member(1, 1), stale(), limit, false),
            PushDisposition::StaleBase
        );
        assert_eq!(attach_carry(&mut late_round(), member(1, 1), stale(), limit.unwrap()), Err(PushDisposition::StaleBase));
        // Soft window up to 8, half-life 2: admitted, weight x 0.5^((4-2)/2).
        cfg.membership.stale_lag = Some(crate::membership::StaleLag { from: 2, ceiling: 8, half_life: 2.0 });
        let limit = cfg.membership.admit_lag(cfg.max_base_lag);
        let mut round = late_round();
        assert_eq!(
            route_push(std::slice::from_mut(&mut round), member(1, 1), stale(), limit, false),
            PushDisposition::Accepted
        );
        assert_eq!(attach_carry(&mut late_round(), member(1, 1), stale(), limit.unwrap()), Ok(4));
        assert!((cfg.membership.carry_discount(4) - 0.5).abs() < 1e-12);
        // Past the ceiling it is refused again.
        let mut far = late_round();
        far.base_version = 11;
        let mut push = stale();
        push.base_version = 2;
        assert_eq!(attach_carry(&mut far, member(1, 1), push, limit.unwrap()), Err(PushDisposition::StaleBase));
    }

    #[test]
    fn step_rates_time_a_step_from_its_first_fragment_push() {
        // One local step pushes every fragment; the repeats must not move the
        // step start, or the estimate shrinks to the gap between steps.
        let mut rates = StepRates::default();
        let t0 = Instant::now();
        let island = member(1, 10);
        for (step, start) in [(1u64, 0u64), (2, 10)] {
            for fragment in 0..4 {
                rates.note(island, step, t0 + Duration::from_secs(start + 2 * fragment));
            }
        }
        let est = rates.max_step_secs_for(&[island]).unwrap();
        assert!((est - 10.0).abs() < 1e-9, "step start to step start is 10 s, got {est}");
    }

    #[test]
    fn step_rates_smooth_with_ema() {
        let mut rates = StepRates::default();
        let t0 = Instant::now();
        rates.note(member(1, 10), 0, t0);
        rates.note(member(1, 10), 10, t0 + Duration::from_secs(5)); // seeds EMA at 0.5 s/step
                                                                    // A one-off 10x-slower interval (2 steps over 10s = 5.0 s/step sample)
                                                                    // must not replace the estimate wholesale: EMA -> 0.5·5.0 + 0.5·0.5.
        rates.note(member(1, 10), 12, t0 + Duration::from_secs(15));
        let est = rates.max_step_secs_for(&[member(1, 10)]).unwrap();
        assert!(
            (est - 2.75).abs() < 1e-9,
            "EMA of 0.5 then 5.0 should be 2.75, got {est}"
        );
    }

    #[test]
    fn step_rates_survive_learner_restart() {
        let mut rates = StepRates::default();
        let t0 = Instant::now();
        rates.note(member(1, 10), 100, t0);
        rates.note(member(1, 11), 5, t0 + Duration::from_secs(1));
        assert_eq!(rates.max_step_secs_for(&[member(1, 11)]), None);
        rates.note(member(1, 11), 15, t0 + Duration::from_secs(6));
        assert!((rates.max_step_secs_for(&[member(1, 11)]).unwrap() - 0.5).abs() < 1e-9);
        rates.remove(member(1, 10));
        assert!(!rates.0.contains_key(&member(1, 10)));
    }

    fn test_round(expected_members: Vec<Member>) -> Round {
        Round {
            t: 7,
            p: 1,
            base_version: 5,
            attempt: 1,
            pull: bytes::Bytes::new(),
            started: Instant::now(),
            expected_members,
            quorum_deadline: Instant::now() + Duration::from_secs(1),
            grace_deadline: None,
            quorum_size: 1,
            capacity_quorum: None,
            soft_deadline: None,
            soft_min: 1,
            quorum_ms: None,
            grace_ms: None,
            fold: None,
            carried: Vec::new(),
            carry_answers: false,
            refused_ahead: Vec::new(),
            carry_refused: Vec::new(),
            refused_other: Vec::new(),
            carry_heirs: Vec::new(),
            carry_window: false,
            deadline_merge: false,
            excused: Vec::new(),
            pushes: HashMap::new(),
        }
    }

    fn test_push(base_version: u64) -> Push {
        Push {
            learner_id: 0,
            fragment_id: 1,
            global_step: 7,
            round_attempt: 1,
            base_version,
            local_step: 10,
            c_steps: 2,
            c_tokens: 20,
            outer_gradient: vec![1.0],
            tensor_scales: None,
            wire: None,
            transfer: PushTransfer::default(),
        }
    }

    fn test_push_for(learner_id: u32, base_version: u64) -> Push {
        let mut push = test_push(base_version);
        push.learner_id = learner_id;
        push
    }

    #[test]
    fn a_refused_slow_island_gets_a_low_contribution_record_and_status_fields() {
        // A08 D1: island 1 pushes every round, is refused (carry_lag_exceeded) and
        // never merged; island 0 alone carries every merge. Default window 8.
        let dir = std::env::temp_dir().join(format!("yeto-contribution-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let tape = dir.join("events.jsonl");
        let _ = std::fs::remove_file(&tape);
        let mut cfg = round_test_config(16);
        cfg.event_tape = Some(tape.clone());
        let (fast, slow) = (member(0, 1), member(1, 1));
        let round = test_round(vec![fast, slow]);
        let push = test_push_for(0, 5);
        for _ in 0..8 {
            note_contribution_rejected(&cfg, 1, "carry_lag_exceeded");
            note_contribution_round(&cfg, &round, &[(&fast, &push)], &[1.0]);
        }
        let text = std::fs::read_to_string(&tape).unwrap();
        let alerts: Vec<&str> = text.lines().filter(|l| l.contains("\"island_low_contribution\"")).collect();
        assert_eq!(alerts.len(), 1, "{text}");
        assert!(alerts[0].contains("\"island_id\":1") && alerts[0].contains("\"carry_lag_exceeded\":8"));
        let registry: Registry =
            Arc::new(Mutex::new(RegistryState::new(Membership::new(cfg.membership.clone(), 2))));
        for m in [fast, slow] {
            let _ = registry.lock().unwrap().membership.admit(m, Instant::now());
        }
        write_pool_status(&cfg, &registry, 8, "running");
        let status = std::fs::read_to_string(dir.join("status.json")).unwrap();
        assert!(status.contains("\"1\":{\"capacity\":1.0,") , "{status}");
        assert!(status.contains("\"contribution_share\":0.0,\"contribution_rounds\":8,\"reject_share\":1.0,\"rejected_pushes\":8"), "{status}");
        assert!(status.contains("\"contribution_share\":1.0,\"contribution_rounds\":8,\"reject_share\":0.0"), "{status}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unanswered_reconnect_rebinds_and_accepts_new_generation() {
        let old = member(0, 10);
        let replacement = member(0, 11);
        let other = member(1, 20);
        let registry = registry_with_current(replacement);
        let pull = bytes::Bytes::from_static(b"outstanding-pull");
        let mut round = test_round(vec![old, other]);
        round.pull = pull.clone();
        round.pushes.insert(other, test_push_for(1, 5));
        let mut rounds = vec![round];

        assert_eq!(
            rebind_current_unanswered_rounds(&registry, &mut rounds, replacement),
            vec![ReboundPull {
                t: 7,
                p: 1,
                attempt: 1,
                base_version: 5,
                old_generation: 10,
                pull,
            }]
        );
        assert_eq!(rounds[0].expected_members, vec![replacement, other]);
        assert_eq!(rounds[0].pushes.get(&other).unwrap().learner_id, 1);
        assert_eq!(
            route_push(&mut rounds, replacement, test_push(5), None, false),
            PushDisposition::Accepted
        );
        assert_eq!(
            route_push(&mut rounds, old, test_push(5), None, false),
            PushDisposition::UnexpectedMember
        );
        assert_eq!(rounds[0].pushes.len(), 2);
    }

    #[test]
    fn live_captured_generation_blocks_rebind_until_disconnect() {
        let old = member(0, 10);
        let replacement = member(0, 11);
        let registry = Arc::new(Mutex::new(RegistryState::default()));
        {
            let mut registry = registry.lock().unwrap();
            registry.register_group(test_group(old), Instant::now()).unwrap();
            registry.register_group(test_group(replacement), Instant::now()).unwrap();
        }
        let mut rounds = vec![test_round(vec![old])];

        assert!(rebind_current_unanswered_rounds(&registry, &mut rounds, replacement).is_empty());
        assert_eq!(rounds[0].expected_members, vec![old]);

        registry.lock().unwrap().groups.remove(&old);
        assert_eq!(
            rebind_current_unanswered_rounds(&registry, &mut rounds, replacement).len(),
            1
        );
        assert_eq!(rounds[0].expected_members, vec![replacement]);
    }

    #[test]
    fn answered_reconnect_does_not_rebind_or_repull() {
        let old = member(0, 10);
        let replacement = member(0, 11);
        let registry = registry_with_current(replacement);
        let mut round = test_round(vec![old]);
        round.pushes.insert(old, test_push(5));
        let mut rounds = vec![round];

        assert!(rebind_current_unanswered_rounds(&registry, &mut rounds, replacement).is_empty());
        assert_eq!(rounds[0].expected_members, vec![old]);
        assert!(rounds[0].pushes.contains_key(&old));
        assert_eq!(
            route_push(&mut rounds, replacement, test_push(5), None, false),
            PushDisposition::UnexpectedMember
        );
    }

    #[test]
    fn same_generation_rebind_is_idempotent_and_does_not_repull() {
        let old = member(0, 10);
        let replacement = member(0, 11);
        let registry = registry_with_current(replacement);
        let mut rounds = vec![test_round(vec![old])];

        assert_eq!(
            rebind_current_unanswered_rounds(&registry, &mut rounds, replacement).len(),
            1
        );
        assert!(rebind_current_unanswered_rounds(&registry, &mut rounds, replacement).is_empty());
        assert_eq!(rounds[0].expected_members, vec![replacement]);
    }

    #[test]
    fn superseded_hello_cannot_rebind_backwards() {
        let superseded = member(0, 11);
        let current = member(0, 12);
        let registry = registry_with_current(current);
        let mut rounds = vec![test_round(vec![current])];

        assert!(rebind_current_unanswered_rounds(&registry, &mut rounds, superseded).is_empty());
        assert_eq!(rounds[0].expected_members, vec![current]);
    }

    #[test]
    fn closed_generation_is_not_rebound_before_its_disconnect_is_handled() {
        // The old connection sent its PUSH and closed: it left `groups`, but
        // the PUSH may still be queued, so its slot must stay captured until
        // the scheduler handles its Disconnected event.
        let old = member(0, 10);
        let replacement = member(0, 11);
        let registry = registry_with_current(replacement);
        registry.lock().unwrap().unregister(old);
        let mut rounds = vec![test_round(vec![old])];

        assert!(rebind_current_unanswered_rounds(&registry, &mut rounds, replacement).is_empty());
        assert_eq!(rounds[0].expected_members, vec![old]);

        registry.lock().unwrap().disconnect_handled(old);
        assert_eq!(rebind_current_unanswered_rounds(&registry, &mut rounds, replacement).len(), 1);
        assert_eq!(rounds[0].expected_members, vec![replacement]);
    }

    #[test]
    fn same_generation_closing_twice_stays_closing_until_both_are_handled() {
        // One generation reconnects and closes again before the scheduler
        // handled its first Disconnected: the slot stays captured until both
        // are handled.
        let old = member(0, 10);
        let replacement = member(0, 11);
        let registry = registry_with_current(replacement);
        registry.lock().unwrap().unregister(old);
        registry.lock().unwrap().unregister(old);
        let mut rounds = vec![test_round(vec![old])];

        registry.lock().unwrap().disconnect_handled(old);
        assert!(rebind_current_unanswered_rounds(&registry, &mut rounds, replacement).is_empty());
        assert_eq!(rounds[0].expected_members, vec![old]);

        registry.lock().unwrap().disconnect_handled(old);
        assert!(!registry.lock().unwrap().closing.contains_key(&old));
        assert_eq!(rebind_current_unanswered_rounds(&registry, &mut rounds, replacement).len(), 1);
        // A stray extra Disconnected does not underflow.
        registry.lock().unwrap().disconnect_handled(old);
    }

    #[tokio::test]
    async fn control_close_waits_for_data_stream_readers() {
        // A data stream still reading the last PUSH chunks holds the
        // generation's Disconnected back until it exits.
        let gate = Arc::new(ReaderGate::default());
        let reader = gate.enter().expect("reader admitted before close");
        let (events, mut received) = mpsc::channel::<&'static str>(4);
        let data_events = events.clone();
        let data = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            data_events.send("push").await.unwrap();
            drop(reader);
        });
        let control_gate = gate.clone();
        let control = tokio::spawn(async move {
            assert!(control_gate.close_and_wait(Duration::from_secs(5)).await);
            events.send("disconnected").await.unwrap();
        });
        data.await.unwrap();
        control.await.unwrap();
        assert_eq!(received.recv().await, Some("push"));
        assert_eq!(received.recv().await, Some("disconnected"));
        // No data stream may start reading after the control connection closed.
        assert!(gate.enter().is_none());
    }

    #[tokio::test]
    async fn silent_peer_hits_first_frame_timeout_but_prompt_one_does_not() {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let address = listener.local_addr().unwrap();
        let _silent = TcpStream::connect(address).await.unwrap();
        let (server, peer) = listener.accept().await.unwrap();
        enable_keepalive(&server, &peer);
        assert!(socket2::SockRef::from(&server).keepalive().unwrap());
        let (mut rd, _wr) = server.into_split();
        let err = read_first_frame(Duration::from_millis(50), read_frame_limited(&mut rd, |_| Ok(1024)))
            .await
            .unwrap_err();
        assert!(err.downcast_ref::<FirstFrameTimeout>().is_some());

        let mut prompt = TcpStream::connect(address).await.unwrap();
        let (server, _) = listener.accept().await.unwrap();
        let (mut rd, _wr) = server.into_split();
        let mut frame = Vec::new();
        frame.extend_from_slice(&MAGIC.to_le_bytes());
        frame.push(MSG_ERROR);
        frame.extend_from_slice(&3u64.to_le_bytes());
        frame.extend_from_slice(b"why");
        tokio::io::AsyncWriteExt::write_all(&mut prompt, &frame).await.unwrap();
        let got = read_first_frame(Duration::from_secs(5), read_frame_limited(&mut rd, |_| Ok(1024)))
            .await
            .unwrap();
        assert_eq!(got.msg_type, MSG_ERROR);
        assert_eq!(&got.payload[..], b"why");
    }

    #[test]
    fn first_frame_timeout_log_is_rate_limited() {
        let log = RateLimitedLog { last_ms: AtomicU64::new(0), suppressed: AtomicU64::new(0) };
        assert_eq!(log.admit(1_000), Some(0));
        assert_eq!(log.admit(1_001), None);
        assert_eq!(log.admit(5_000), None);
        assert_eq!(log.admit(1_000 + FIRST_FRAME_LOG_WINDOW_MS), Some(2));
        assert_eq!(log.admit(1_000 + FIRST_FRAME_LOG_WINDOW_MS + 1), None);
    }

    #[tokio::test]
    async fn control_close_wait_is_bounded() {
        let gate = Arc::new(ReaderGate::default());
        let _stuck = gate.enter().unwrap();
        assert!(!gate.close_and_wait(Duration::from_millis(20)).await);
    }

    #[tokio::test]
    async fn writer_task_acknowledges_written_frames() {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let address = listener.local_addr().unwrap();
        let client = tokio::spawn(async move { TcpStream::connect(address).await.unwrap() });
        let (server, _) = listener.accept().await.unwrap();
        let mut client = client.await.unwrap();
        let (_rd, wr) = server.into_split();
        let (tx, rx) = mpsc::channel(4);
        tokio::spawn(writer_task(wr, rx, Arc::new(WireCounter::default())));
        let (done, written) = tokio::sync::oneshot::channel();
        tx.send(OutFrame { msg_type: MSG_ERROR, parts: vec![bytes::Bytes::from_static(b"why")], written: Some(done) })
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), written).await.unwrap().unwrap();
        let mut frame = [0u8; 16];
        tokio::io::AsyncReadExt::read_exact(&mut client, &mut frame).await.unwrap();
        assert_eq!(frame[4], MSG_ERROR);
        assert_eq!(&frame[13..], b"why");
    }

    #[test]
    fn multiple_inflight_rounds_rebind_selectively() {
        let old = member(0, 10);
        let replacement = member(0, 11);
        let other = member(1, 20);
        let unrelated = member(2, 30);
        let registry = registry_with_current(replacement);

        let mut first = test_round(vec![old, other]);
        first.pull = bytes::Bytes::from_static(b"first");
        first.pushes.insert(other, test_push_for(1, 5));

        let mut second = test_round(vec![old]);
        second.t = 8;
        second.p = 2;
        second.pull = bytes::Bytes::from_static(b"second");

        let mut answered = test_round(vec![old]);
        answered.t = 9;
        answered.p = 3;
        let mut answered_push = test_push(5);
        answered_push.global_step = 9;
        answered_push.fragment_id = 3;
        answered.pushes.insert(old, answered_push);

        let mut unrelated_round = test_round(vec![unrelated]);
        unrelated_round.t = 10;
        unrelated_round.p = 4;

        let mut rounds = vec![first, second, answered, unrelated_round];
        let repulls = rebind_current_unanswered_rounds(&registry, &mut rounds, replacement);

        assert_eq!(
            repulls
                .iter()
                .map(|repull| (repull.t, repull.p, repull.pull.as_ref()))
                .collect::<Vec<_>>(),
            vec![(7, 1, b"first".as_slice()), (8, 2, b"second".as_slice())]
        );
        assert_eq!(rounds[0].expected_members, vec![replacement, other]);
        assert_eq!(rounds[1].expected_members, vec![replacement]);
        assert_eq!(rounds[2].expected_members, vec![old]);
        assert_eq!(rounds[3].expected_members, vec![unrelated]);
        assert!(rounds[0].pushes.contains_key(&other));
        assert!(rounds[2].pushes.contains_key(&old));
    }

    #[test]
    fn rebind_preserves_round_metadata() {
        let old = member(0, 10);
        let replacement = member(0, 11);
        let other = member(1, 20);
        let registry = registry_with_current(replacement);
        let started = Instant::now() - Duration::from_secs(2);
        let quorum_deadline = Instant::now() + Duration::from_secs(17);
        let grace_deadline = Some(Instant::now() + Duration::from_secs(9));
        let pull = bytes::Bytes::from_static(b"exact-wire-pull");
        let mut round = test_round(vec![other, old]);
        round.t = 41;
        round.p = 3;
        round.base_version = 17;
        round.attempt = 9;
        round.pull = pull.clone();
        round.started = started;
        round.quorum_deadline = quorum_deadline;
        round.grace_deadline = grace_deadline;
        round.quorum_size = 2;
        round.quorum_ms = Some(123);
        round.grace_ms = Some(456);
        let mut other_push = test_push_for(1, 16);
        other_push.global_step = 41;
        other_push.fragment_id = 3;
        other_push.round_attempt = 9;
        other_push.local_step = 77;
        round.pushes.insert(other, other_push);
        let mut rounds = vec![round];

        assert_eq!(
            rebind_current_unanswered_rounds(&registry, &mut rounds, replacement),
            vec![ReboundPull {
                t: 41,
                p: 3,
                attempt: 9,
                base_version: 17,
                old_generation: 10,
                pull: pull.clone(),
            }]
        );
        let rebound = &rounds[0];
        assert_eq!(rebound.t, 41);
        assert_eq!(rebound.p, 3);
        assert_eq!(rebound.base_version, 17);
        assert_eq!(rebound.attempt, 9);
        assert_eq!(rebound.pull, pull);
        assert_eq!(rebound.started, started);
        assert_eq!(rebound.quorum_deadline, quorum_deadline);
        assert_eq!(rebound.grace_deadline, grace_deadline);
        assert_eq!(rebound.quorum_size, 2);
        assert_eq!(rebound.quorum_ms, Some(123));
        assert_eq!(rebound.grace_ms, Some(456));
        assert_eq!(rebound.expected_members, vec![replacement, other]);
        assert_eq!(rebound.pushes.len(), 1);
        let preserved_push = rebound.pushes.get(&other).unwrap();
        assert_eq!(preserved_push.learner_id, 1);
        assert_eq!(preserved_push.base_version, 16);
        assert_eq!(preserved_push.local_step, 77);
    }

    /// A round launched while a learner was still in its catch-up: the
    /// learner joins it once the catch-up is done, exactly once per round.
    #[test]
    fn caught_up_learner_joins_a_round_launched_without_it_once() {
        let first = member(0, 10);
        let late = member(1, 20);
        let registry = registry_with_current(late);
        let cfg = round_test_config(4);
        let st = resend_test_state(2);
        let mut round = test_round(vec![first]);
        round.base_version = 0;
        round.pull = encode_pull(1, 7, 1);
        let quorum_deadline = round.quorum_deadline;
        let mut rounds = vec![round];

        let joined = join_gathering_rounds(&cfg, &st, &registry, &mut rounds, late, &[0, 0], Instant::now());
        assert_eq!(
            joined,
            vec![JoinedPull { t: 7, p: 1, attempt: 1, base_version: 0, pull: encode_pull(1, 7, 1) }]
        );
        assert_eq!(rounds[0].expected_members, vec![first, late]);
        assert_eq!((rounds[0].attempt, rounds[0].quorum_size), (1, 1));
        assert_eq!(rounds[0].quorum_deadline, quorum_deadline);
        // The tail runs again (a second catch-up of the same generation, a
        // recovery replay): no second pull, no second slot.
        assert!(join_gathering_rounds(&cfg, &st, &registry, &mut rounds, late, &[0, 0], Instant::now()).is_empty());
        assert!(rebind_current_unanswered_rounds(&registry, &mut rounds, late).is_empty());
        assert_eq!(rounds[0].expected_members, vec![first, late]);
        // The joiner's push is now accepted for this attempt.
        let mut push = test_push_for(1, 0);
        push.base_version = 0;
        assert_eq!(route_push(&mut rounds, late, push, Some(64), false), PushDisposition::Accepted);
        // A generation that is not current never joins.
        let mut fresh = vec![test_round(vec![first])];
        fresh[0].base_version = 0;
        assert!(join_gathering_rounds(&cfg, &st, &registry, &mut fresh, member(2, 1), &[0, 0], Instant::now())
            .is_empty());
    }

    /// A capacity quorum's threshold is a share of the expected capacity:
    /// a joiner would raise it under a round that already reached it.
    #[test]
    fn caught_up_learner_does_not_join_a_capacity_quorum_round() {
        let first = member(0, 10);
        let late = member(1, 20);
        let registry = registry_with_current(late);
        let mut cfg = round_test_config(4);
        cfg.membership.quorum_rule = crate::membership::QuorumRule::Capacity { theta: 0.5, q_min: 1 };
        let st = resend_test_state(2);
        let mut round = test_round(vec![first]);
        round.base_version = 0;
        round.capacity_quorum = cfg.membership.round_quorum();
        assert!(round.capacity_quorum.is_some());
        let mut rounds = vec![round];
        assert!(join_gathering_rounds(&cfg, &st, &registry, &mut rounds, late, &[0, 0], Instant::now()).is_empty());
        assert_eq!(rounds[0].expected_members, vec![first]);
    }

    /// A reconnect of a learner the round already expects is the rebind's
    /// job: the new generation is pulled once, by the rebind, and only after
    /// the captured generation is gone.
    #[test]
    fn reconnected_generation_is_rebound_not_joined() {
        let captured = member(1, 20);
        let replacement = member(1, 21);
        let registry = registry_with_current(replacement);
        registry.lock().unwrap().groups.insert(captured, test_group(captured));
        let cfg = round_test_config(4);
        let st = resend_test_state(2);
        let mut round = test_round(vec![member(0, 10), captured]);
        round.base_version = 0;
        let mut rounds = vec![round];

        // The captured generation is still connected: neither path pulls.
        assert!(rebind_current_unanswered_rounds(&registry, &mut rounds, replacement).is_empty());
        assert!(join_gathering_rounds(&cfg, &st, &registry, &mut rounds, replacement, &[0, 0], Instant::now())
            .is_empty());
        assert_eq!(rounds[0].expected_members, vec![member(0, 10), captured]);
        // Once it is gone, the rebind moves the slot and pulls once; the
        // join then sees the learner expected and adds nothing.
        registry.lock().unwrap().groups.remove(&captured);
        assert_eq!(rebind_current_unanswered_rounds(&registry, &mut rounds, replacement).len(), 1);
        assert!(join_gathering_rounds(&cfg, &st, &registry, &mut rounds, replacement, &[0, 0], Instant::now())
            .is_empty());
        assert_eq!(rounds[0].expected_members, vec![member(0, 10), replacement]);
    }

    /// A round in its grace window takes a joiner's push until the grace
    /// deadline, which the join does not move; a completed round takes no
    /// joiner.
    #[test]
    fn joiner_counts_in_an_armed_grace_window_until_its_deadline() {
        let answered = member(0, 10);
        let silent = member(2, 30);
        let late = member(1, 20);
        let registry = registry_with_current(late);
        let cfg = round_test_config(4);
        let st = resend_test_state(2);
        let mut round = test_round(vec![answered, silent]);
        round.base_version = 0;
        let mut first_push = test_push_for(0, 0);
        first_push.base_version = 0;
        round.pushes.insert(answered, first_push);
        assert!(round.quorum_reached());
        let now = Instant::now();
        let grace_deadline = now + Duration::from_secs(60);
        round.grace_deadline = Some(grace_deadline);
        let mut rounds = vec![round];

        assert_eq!(join_gathering_rounds(&cfg, &st, &registry, &mut rounds, late, &[0, 0], now).len(), 1);
        assert_eq!(rounds[0].grace_deadline, Some(grace_deadline));
        assert_eq!(round_action(&rounds[0], now), RoundAction::Wait);
        let mut push = test_push_for(1, 0);
        push.base_version = 0;
        assert_eq!(route_push(&mut rounds, late, push, Some(64), false), PushDisposition::Accepted);
        assert_eq!(rounds[0].pushes.len(), 2);
        // Still waiting for the silent one until the unchanged deadline.
        assert_eq!(round_action(&rounds[0], now), RoundAction::Wait);
        assert_eq!(round_action(&rounds[0], grace_deadline), RoundAction::Complete);

        // Past its grace deadline the round is complete: no join.
        let mut closed = test_round(vec![answered, silent]);
        closed.base_version = 0;
        closed.pushes.insert(answered, test_push_for(0, 0));
        closed.grace_deadline = Some(now);
        let mut closed = vec![closed];
        assert!(join_gathering_rounds(&cfg, &st, &registry, &mut closed, late, &[0, 0], now).is_empty());
        assert_eq!(closed[0].expected_members, vec![answered, silent]);
    }

    /// No join where the learner already counts (a carried delta), where its
    /// catch-up did not reach the round's base, or where an exact fold has
    /// already taken pushes; an empty exact fold is rebuilt for the roster.
    #[test]
    fn join_skips_carried_stale_and_started_exact_rounds() {
        let first = member(0, 10);
        let late = member(1, 20);
        let registry = registry_with_current(late);
        let mut cfg = round_test_config(4);
        cfg.max_base_lag = Some(64);
        let st = resend_test_state(2);

        let mut carried = test_round(vec![first]);
        carried.base_version = 0;
        carried.carried.push((member(1, 19), test_push_for(1, 0)));
        let mut behind = test_round(vec![first]);
        behind.base_version = 3;
        let mut rounds = vec![carried, behind];
        assert!(join_gathering_rounds(&cfg, &st, &registry, &mut rounds, late, &[2, 2], Instant::now()).is_empty());
        assert!(rounds.iter().all(|round| round.expected_members == vec![first]));

        // Exact fold of the launch roster [0] with quorum 2: rebuilt for [0, 1].
        let exact = |expected: &[Member]| round_fold(&cfg, &st, 1, expected, 2);
        assert!(matches!(exact(&[first]), Some(RoundFold::Exact(_))));
        let mut empty = test_round(vec![first]);
        empty.base_version = 0;
        empty.quorum_size = 2;
        empty.fold = exact(&[first]);
        let mut rounds = vec![empty];
        assert_eq!(join_gathering_rounds(&cfg, &st, &registry, &mut rounds, late, &[0, 0], Instant::now()).len(), 1);
        let Some(RoundFold::Exact(fold)) = &rounds[0].fold else { panic!("exact fold expected") };
        assert_eq!(fold.next_learner(), Some(0));
        let mut push = test_push_for(0, 0);
        push.outer_gradient = vec![1.0; 4];
        assert_eq!(route_push(&mut rounds, first, push, Some(64), false), PushDisposition::Accepted);
        let Some(RoundFold::Exact(fold)) = &rounds[0].fold else { panic!("exact fold expected") };
        assert_eq!(fold.next_learner(), Some(1), "the rebuilt roster waits for the joiner");

        // An exact fold that already holds a push keeps its roster.
        let mut started = test_round(vec![first, member(2, 30)]);
        started.base_version = 0;
        started.quorum_size = 2;
        started.fold = exact(&[first, member(2, 30)]);
        let mut push = test_push_for(0, 0);
        push.outer_gradient = vec![1.0; 4];
        let mut rounds = vec![started];
        assert_eq!(route_push(&mut rounds, first, push, Some(64), false), PushDisposition::Accepted);
        assert!(join_gathering_rounds(&cfg, &st, &registry, &mut rounds, late, &[0, 0], Instant::now()).is_empty());
        assert_eq!(rounds[0].expected_members, vec![first, member(2, 30)]);
    }

    fn scheduler_test_group(member: Member, layout: &Layout, control: mpsc::Sender<OutFrame>) -> Arc<Group> {
        let group = Arc::try_unwrap(test_group_with_control(member, control)).ok().unwrap();
        Arc::new(Group { layout: layout.clone(), ..group })
    }

    /// (fragment, step, attempt) of the next PULL on a learner's control
    /// stream; other frames (the catch-up) are skipped.
    async fn next_pull(frames: &mut mpsc::Receiver<OutFrame>) -> (u32, u64, u32) {
        loop {
            let frame = frames.recv().await.expect("control stream closed");
            if frame.msg_type == MSG_PULL_REQ {
                let payload = &frame.parts[0];
                return (
                    u32::from_le_bytes(payload[0..4].try_into().unwrap()),
                    u64::from_le_bytes(payload[4..12].try_into().unwrap()),
                    u32::from_le_bytes(payload[12..16].try_into().unwrap()),
                );
            }
        }
    }

    /// The resumed-fleet stall: the first learner done with its catch-up is
    /// the only one a round is launched to, and its H-gate keeps it from
    /// answering. The learner that finishes its catch-up next is pulled into
    /// that round and its push commits it well before the quorum timeout
    /// (before the fix it was pulled only when the timeout relaunched it).
    #[tokio::test]
    async fn round_commits_from_a_learner_that_finished_its_catch_up_after_the_launch() {
        let layout = Layout {
            fragments: (0..2)
                .map(|_| crate::state::FragmentInfo {
                    merge_mode: crate::state::MERGE_AVG,
                    tensor_numels: vec![4],
                    tensor_shapes: None,
                })
                .collect(),
        };
        let directory = unique_test_directory("late-joiner-pull");
        let tape = directory.join("tape.jsonl");
        let mut cfg = round_test_config(4);
        cfg.learners = 1;
        cfg.quorum = 1;
        cfg.max_base_lag = Some(64);
        cfg.carry_answers_round = true;
        cfg.quorum_timeout_s = 3600;
        cfg.event_tape = Some(tape.clone());
        cfg.membership = crate::membership::MembershipConfig { max_learners: Some(2), ..Default::default() };
        let registry: Registry =
            Arc::new(Mutex::new(RegistryState::new(Membership::new(cfg.membership.clone(), 2))));
        let budget_cutoff = Arc::new(BudgetCutoff::new(false, Duration::from_secs(cfg.quorum_timeout_s)));
        let (events, events_rx) = mpsc::channel(64);
        let (first, late) = (member(0, 1), member(1, 1));
        let (first_control, mut first_frames) = mpsc::channel(1024);
        let (late_control, mut late_frames) = mpsc::channel(1024);
        let first_group = scheduler_test_group(first, &layout, first_control);
        let late_group = scheduler_test_group(late, &layout, late_control);

        registry.lock().unwrap().register_group(first_group.clone(), Instant::now()).unwrap();
        events.send(Event::Hello { group: first_group }).await.unwrap();
        for fragment_id in 0..2 {
            let init = Event::Init { member: first, fragment_id, values: vec![0.0; 4], sha256: [0; 32] };
            events.send(init).await.unwrap();
        }
        let driver = async {
            // Learner 0 alone gets the pull of step 1 and never answers it.
            let pull = next_pull(&mut first_frames).await;
            assert_eq!((pull.1, pull.2), (1, 1));
            registry.lock().unwrap().register_group(late_group.clone(), Instant::now()).unwrap();
            events.send(Event::Hello { group: late_group }).await.unwrap();
            let joined = tokio::time::timeout(Duration::from_secs(10), next_pull(&mut late_frames))
                .await
                .expect("the learner that caught up after the launch was not pulled into the round");
            assert_eq!(joined, pull);
            let mut push = test_push_for(1, 0);
            push.fragment_id = pull.0;
            push.global_step = 1;
            push.round_attempt = 1;
            push.outer_gradient = vec![0.5; 4];
            events.send(Event::Push { member: late, push }).await.unwrap();
            let committed = async {
                loop {
                    let text = std::fs::read_to_string(&tape).unwrap_or_default();
                    if let Some(line) = text.lines().find(|line| line.contains("\"sync/responders\"") && line.contains("\"step\":1,")) {
                        return line.to_string();
                    }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            };
            let record = tokio::time::timeout(Duration::from_secs(10), committed)
                .await
                .expect("step 1 did not commit before the quorum timeout");
            for field in [
                "\"attempt\":1,",
                "\"expected\":[0,1],",
                "\"responded\":[1],",
                "\"missed_members\":[{\"id\":0,\"generation\":1}],",
            ] {
                assert!(record.contains(field), "{field} missing from {record}");
            }
        };
        tokio::select! {
            result = scheduler(cfg, events_rx, registry.clone(), budget_cutoff) => panic!("scheduler ended: {result:?}"),
            () = driver => {}
        }
        std::fs::remove_dir_all(&directory).unwrap();
    }

    /// How the other island behaves in a round only the slow island's carried
    /// delta answers (see `carried_anchor_round`).
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum OtherIsland {
        /// It already settled the attempt: its push was refused (a base ahead
        /// of the round's). Nobody else can answer, so the round commits at once.
        Refused,
        /// It answers on time, after the slow island was refused, for several
        /// rounds of a lasting slow downlink with the grace adapted to zero.
        AnswersOnTime,
        /// It stays silent: the round commits with the carry alone once the
        /// carry-only window (an eighth of the quorum timeout) has passed.
        Silent,
        /// The islands take a step (4 s) longer than an eighth of the quorum
        /// timeout (1 s of 8 s). The fast island answers 2 s after the slow one
        /// was refused, within its step: the window waits for it.
        AnswersWithinALongStep,
    }

    /// A late delta carried into a round spends its island's anchor, so the
    /// island's own answer to that round, from the same anchor (it has not
    /// received the newer version yet), is refused as `anchor_reused`. The
    /// carried delta then answers for that island (the slow-downlink stall:
    /// before, such a round waited for the quorum timeout and its new attempt
    /// was refused the same way). Whether the round commits at once depends on
    /// the other island (`OtherIsland`). The grace window is zero throughout
    /// (`--grace-ms 0`, as an adaptive grace shrunk to zero), and no push
    /// advances its local step, so no step-time estimate exists.
    async fn carried_anchor_round(other: OtherIsland) {
        let layout = Layout {
            fragments: vec![crate::state::FragmentInfo {
                merge_mode: crate::state::MERGE_AVG,
                tensor_numels: vec![4],
                tensor_shapes: None,
            }],
        };
        let directory = unique_test_directory(&format!("carried-anchor-{other:?}"));
        let tape = directory.join("tape.jsonl");
        let mut cfg = round_test_config(8);
        cfg.learners = 1;
        cfg.quorum = 1;
        cfg.max_base_lag = Some(1);
        cfg.carry_answers_round = false; // the async default: carries stay outside quorum
        cfg.grace_ms = 0;
        cfg.grace_min_ms = 0;
        // The carry-only window is an eighth of it: 450 s, or 1 s when silent.
        let short_timeout = matches!(other, OtherIsland::Silent | OtherIsland::AnswersWithinALongStep);
        cfg.quorum_timeout_s = if short_timeout { 8 } else { 3600 };
        cfg.event_tape = Some(tape.clone());
        cfg.membership = crate::membership::MembershipConfig { max_learners: Some(2), ..Default::default() };
        let registry: Registry =
            Arc::new(Mutex::new(RegistryState::new(Membership::new(cfg.membership.clone(), 2))));
        let budget_cutoff = Arc::new(BudgetCutoff::new(false, Duration::from_secs(cfg.quorum_timeout_s)));
        let (events, events_rx) = mpsc::channel(64);
        let (fast, slow) = (member(0, 1), member(1, 1));
        let (fast_control, mut fast_frames) = mpsc::channel(1024);
        let (slow_control, _slow_frames) = mpsc::channel(1024);
        let fast_group = scheduler_test_group(fast, &layout, fast_control);
        let slow_group = scheduler_test_group(slow, &layout, slow_control);
        for group in [&fast_group, &slow_group] {
            registry.lock().unwrap().register_group(group.clone(), Instant::now()).unwrap();
            events.send(Event::Hello { group: group.clone() }).await.unwrap();
        }
        events.send(Event::Init { member: fast, fragment_id: 0, values: vec![0.0; 4], sha256: [0; 32] }).await.unwrap();
        let push_of = |learner_id: u32, step: u64, base: u64| {
            let mut push = test_push_for(learner_id, base);
            push.fragment_id = 0;
            push.global_step = step;
            push.round_attempt = 1;
            push.outer_gradient = vec![0.5; 4];
            push
        };
        let tape_text = || std::fs::read_to_string(&tape).unwrap_or_default();
        let find_record = |step: u64| {
            let needle = format!("\"step\":{step},");
            tape_text()
                .lines()
                .find(|line| line.contains("\"sync/responders\"") && line.contains(&needle))
                .map(str::to_string)
        };
        let record_of = |step: u64| async move {
            loop {
                if let Some(line) = find_record(step) {
                    return line;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        };
        let refusals = || tape_text().matches("\"reason\":\"anchor_reused\"").count();
        let refused = |count: usize| async move {
            while refusals() < count {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        };
        async fn pulled(frames: &mut mpsc::Receiver<OutFrame>, step: u64) {
            loop {
                let pull = next_pull(frames).await;
                if pull.1 == step {
                    assert_eq!(pull.2, 1, "step {step} was relaunched");
                    return;
                }
            }
        }
        let driver = async {
            if other == OtherIsland::AnswersWithinALongStep {
                // Both islands report one local step in 4 s (the step-time estimate). The
                // pushes below report local step 10 again, which leaves it as it is.
                for local_step in [9, 10] {
                    if local_step == 10 {
                        tokio::time::sleep(Duration::from_secs(4)).await;
                    }
                    for member in [fast, slow] {
                        events.send(Event::Heartbeat { member, local_step }).await.unwrap();
                    }
                }
            }
            // Step 1: the fast island answers and the round commits (version 1).
            tokio::time::timeout(Duration::from_secs(10), pulled(&mut fast_frames, 1)).await.unwrap();
            events.send(Event::Push { member: fast, push: push_of(0, 1, 0) }).await.unwrap();
            tokio::time::timeout(Duration::from_secs(10), record_of(1)).await.expect("step 1 did not commit");
            let last = if other == OtherIsland::AnswersOnTime { 4 } else { 2 };
            for step in 2..=last {
                tokio::time::timeout(Duration::from_secs(10), pulled(&mut fast_frames, step)).await.unwrap();
                // The slow island's delta of the step before arrives late: it is carried
                // into this step and spends its anchor.
                events.send(Event::Push { member: slow, push: push_of(1, step - 1, step - 2) }).await.unwrap();
                if other == OtherIsland::Refused {
                    // The fast island's push for this step is refused first.
                    events.send(Event::Push { member: fast, push: push_of(0, step, step) }).await.unwrap();
                }
                // Its own answer to this step comes from that anchor (the newer version
                // has not reached it): refused as anchor_reused.
                events.send(Event::Push { member: slow, push: push_of(1, step, step - 2) }).await.unwrap();
                tokio::time::timeout(Duration::from_secs(10), refused((step - 1) as usize)).await.unwrap();
                let record = match other {
                    OtherIsland::Refused | OtherIsland::Silent => {
                        let started = Instant::now();
                        let record = tokio::time::timeout(Duration::from_secs(10), record_of(step))
                            .await
                            .expect("the carried delta did not answer the round");
                        if other == OtherIsland::Silent {
                            // Not before the carry-only window (1 s) ran out.
                            assert!(started.elapsed() >= Duration::from_millis(500), "{:?}", started.elapsed());
                        }
                        record
                    }
                    OtherIsland::AnswersOnTime | OtherIsland::AnswersWithinALongStep => {
                        // The round waits for the fast island (grace is zero; the window is
                        // 450 s, or one 4 s step).
                        let answer_after = if other == OtherIsland::AnswersOnTime { 300 } else { 2000 };
                        tokio::time::sleep(Duration::from_millis(answer_after)).await;
                        assert_eq!(find_record(step), None, "step {step} did not wait for the fast island");
                        events.send(Event::Push { member: fast, push: push_of(0, step, step - 1) }).await.unwrap();
                        tokio::time::timeout(Duration::from_secs(10), record_of(step)).await.unwrap()
                    }
                };
                // The record lists own pushes as `responded` and the carried delta under
                // `carried`, as with --carry-answers-round.
                let answered = matches!(other, OtherIsland::AnswersOnTime | OtherIsland::AnswersWithinALongStep);
                let responded = if answered { "\"responded\":[0]," } else { "\"responded\":[]," };
                for field in ["\"attempt\":1,", "\"expected\":[0,1],", responded, "\"carried\":[{\"id\":1,"] {
                    assert!(record.contains(field), "step {step}: {field} missing from {record}");
                }
            }
            let text = tape_text();
            assert!(!text.contains("\"kind\":\"round_attempt_timeout\""), "{text}");
            // The fast island's on-time deltas were merged by their own rounds, never carried.
            assert!(!text.contains("\"carried\":[{\"id\":0,"), "{text}");
        };
        tokio::select! {
            result = scheduler(cfg, events_rx, registry.clone(), budget_cutoff) => panic!("scheduler ended: {result:?}"),
            () = driver => {}
        }
        std::fs::remove_dir_all(&directory).unwrap();
    }

    #[tokio::test]
    async fn a_round_only_a_refused_islands_carry_answers_commits_at_once_when_the_others_are_refused() {
        carried_anchor_round(OtherIsland::Refused).await;
    }

    #[tokio::test]
    async fn with_grace_at_zero_an_on_time_island_is_merged_by_its_own_round_on_every_round_of_a_slow_downlink() {
        carried_anchor_round(OtherIsland::AnswersOnTime).await;
    }

    #[tokio::test]
    async fn the_carry_window_waits_for_an_on_time_island_whose_step_is_longer_than_an_eighth_of_the_quorum_timeout() {
        carried_anchor_round(OtherIsland::AnswersWithinALongStep).await;
    }

    #[tokio::test]
    async fn a_round_only_a_refused_islands_carry_answers_commits_after_the_carry_window_when_the_others_are_silent() {
        carried_anchor_round(OtherIsland::Silent).await;
    }

    /// A moved island whose new machines come up at once: generation B of
    /// island 1 says HELLO while A, which holds the PULL of step 1, is still
    /// connected; then A sends LEAVE and drops. A counts as replaced (no
    /// `pool_leave`), and its slot is not stranded until a lease (30 s here)
    /// or the soft deadline: the disconnect rebinds it to B, which gets the
    /// re-PULL after its catch-up, and step 1 commits on both islands.
    #[tokio::test]
    async fn a_leave_after_the_next_generation_said_hello_rebinds_its_slot() {
        let layout = Layout {
            fragments: (0..2)
                .map(|_| crate::state::FragmentInfo {
                    merge_mode: crate::state::MERGE_AVG,
                    tensor_numels: vec![4],
                    tensor_shapes: None,
                })
                .collect(),
        };
        let directory = unique_test_directory("leave-after-next-generation-hello");
        let tape = directory.join("tape.jsonl");
        let mut cfg = round_test_config(4);
        cfg.learners = 2;
        cfg.quorum = 1;
        cfg.max_base_lag = Some(64);
        cfg.quorum_timeout_s = 3600;
        cfg.event_tape = Some(tape.clone());
        cfg.membership.quorum_rule = crate::membership::QuorumRule::Capacity { theta: 1.0, q_min: 1 };
        cfg.membership.lease = Some(Duration::from_secs(30));
        let registry: Registry =
            Arc::new(Mutex::new(RegistryState::new(Membership::new(cfg.membership.clone(), 2))));
        let budget_cutoff = Arc::new(BudgetCutoff::new(false, Duration::from_secs(cfg.quorum_timeout_s)));
        let (events, events_rx) = mpsc::channel(64);
        let (zero, a, b) = (member(0, 1), member(1, 1), member(1, 2));
        let (zero_control, mut zero_frames) = mpsc::channel(1024);
        let (a_control, mut a_frames) = mpsc::channel(1024);
        let (b_control, mut b_frames) = mpsc::channel(1024);
        let zero_group = scheduler_test_group(zero, &layout, zero_control);
        let a_group = scheduler_test_group(a, &layout, a_control);
        let b_group = scheduler_test_group(b, &layout, b_control);
        for group in [zero_group, a_group] {
            registry.lock().unwrap().register_group(group.clone(), Instant::now()).unwrap();
            events.send(Event::Hello { group }).await.unwrap();
        }
        for fragment_id in 0..2 {
            let init = Event::Init { member: zero, fragment_id, values: vec![0.0; 4], sha256: [0; 32] };
            events.send(init).await.unwrap();
        }
        let push_of = |learner: u32, pull: (u32, u64, u32)| {
            let mut push = test_push_for(learner, 0);
            push.fragment_id = pull.0;
            push.global_step = pull.1;
            push.round_attempt = pull.2;
            push.outer_gradient = vec![0.5; 4];
            push
        };
        let driver = async {
            let pull = next_pull(&mut zero_frames).await;
            assert_eq!((pull.1, pull.2), (1, 1));
            assert_eq!(next_pull(&mut a_frames).await, pull);
            events.send(Event::Push { member: zero, push: push_of(0, pull) }).await.unwrap();
            registry.lock().unwrap().register_group(b_group.clone(), Instant::now()).unwrap();
            events.send(Event::Hello { group: b_group }).await.unwrap();
            events.send(Event::Leave { member: a, reason: 2 }).await.unwrap();
            registry.lock().unwrap().unregister(a);
            events.send(Event::Disconnected { member: a }).await.unwrap();
            let repull = tokio::time::timeout(Duration::from_secs(10), next_pull(&mut b_frames))
                .await
                .expect("the slot of the generation that left was never rebound");
            assert_eq!(repull, pull);
            events.send(Event::Push { member: b, push: push_of(1, repull) }).await.unwrap();
            loop {
                let text = std::fs::read_to_string(&tape).unwrap_or_default();
                if text.contains("\"sync/responders\"") {
                    return text;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        };
        let text = tokio::select! {
            result = scheduler(cfg, events_rx, registry.clone(), budget_cutoff) => panic!("scheduler ended: {result:?}"),
            text = tokio::time::timeout(Duration::from_secs(10), driver) => text.expect("step 1 did not commit"),
        };
        let record = text.lines().find(|line| line.contains("\"sync/responders\"")).unwrap();
        assert!(record.contains("\"step\":1,") && record.contains("\"responded\":[0,1],"), "{record}");
        assert!(!text.contains("\"kind\":\"pool_leave\""), "a replaced generation is no departure: {text}");
        assert!(!text.contains("\"kind\":\"pool_slots_released\""), "{text}");
        std::fs::remove_dir_all(&directory).unwrap();
    }

    /// Generation A of island 1 holds the PULL of step 1 and drops without
    /// LEAVE; generation B registers, sends LEAVE and closes before its HELLO
    /// is handled (no catch-up, no rebind). B's departure releases A's slot:
    /// step 1 commits on island 0 under θ = 1.0 at once (no soft deadline, a
    /// 30 s lease), with a `pool_slots_released` record (reason `left`).
    #[tokio::test]
    async fn a_leave_releases_the_slot_of_a_dropped_generation_in_the_scheduler() {
        let layout = Layout {
            fragments: (0..2)
                .map(|_| crate::state::FragmentInfo {
                    merge_mode: crate::state::MERGE_AVG,
                    tensor_numels: vec![4],
                    tensor_shapes: None,
                })
                .collect(),
        };
        let directory = unique_test_directory("leave-releases-dropped-generation");
        let tape = directory.join("tape.jsonl");
        let mut cfg = round_test_config(4);
        cfg.learners = 2;
        cfg.quorum = 1;
        cfg.max_base_lag = Some(64);
        cfg.quorum_timeout_s = 3600;
        cfg.event_tape = Some(tape.clone());
        cfg.membership.quorum_rule = crate::membership::QuorumRule::Capacity { theta: 1.0, q_min: 1 };
        cfg.membership.lease = Some(Duration::from_secs(30));
        let registry: Registry =
            Arc::new(Mutex::new(RegistryState::new(Membership::new(cfg.membership.clone(), 2))));
        let budget_cutoff = Arc::new(BudgetCutoff::new(false, Duration::from_secs(cfg.quorum_timeout_s)));
        let (events, events_rx) = mpsc::channel(64);
        let (zero, a, b) = (member(0, 1), member(1, 1), member(1, 2));
        let (zero_control, mut zero_frames) = mpsc::channel(1024);
        let (a_control, mut a_frames) = mpsc::channel(1024);
        let (b_control, _b_frames) = mpsc::channel(1024);
        let zero_group = scheduler_test_group(zero, &layout, zero_control);
        let a_group = scheduler_test_group(a, &layout, a_control);
        let b_group = scheduler_test_group(b, &layout, b_control);
        for group in [zero_group, a_group] {
            registry.lock().unwrap().register_group(group.clone(), Instant::now()).unwrap();
            events.send(Event::Hello { group }).await.unwrap();
        }
        for fragment_id in 0..2 {
            let init = Event::Init { member: zero, fragment_id, values: vec![0.0; 4], sha256: [0; 32] };
            events.send(init).await.unwrap();
        }
        let wait_for = |needle: &'static str| {
            let tape = tape.clone();
            async move {
                loop {
                    let text = std::fs::read_to_string(&tape).unwrap_or_default();
                    if text.contains(needle) {
                        return text;
                    }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            }
        };
        let driver = async {
            let pull = next_pull(&mut zero_frames).await;
            assert_eq!((pull.1, pull.2), (1, 1));
            assert_eq!(next_pull(&mut a_frames).await, pull);
            let mut push = test_push_for(0, 0);
            push.fragment_id = pull.0;
            push.global_step = 1;
            push.round_attempt = 1;
            push.outer_gradient = vec![0.5; 4];
            events.send(Event::Push { member: zero, push }).await.unwrap();
            registry.lock().unwrap().unregister(a);
            events.send(Event::Disconnected { member: a }).await.unwrap();
            registry.lock().unwrap().register_group(b_group.clone(), Instant::now()).unwrap();
            registry.lock().unwrap().unregister(b);
            events.send(Event::Hello { group: b_group }).await.unwrap();
            events.send(Event::Leave { member: b, reason: 2 }).await.unwrap();
            events.send(Event::Disconnected { member: b }).await.unwrap();
            tokio::time::timeout(Duration::from_secs(10), wait_for("\"sync/responders\""))
                .await
                .expect("step 1 still waits for the dropped generation")
        };
        let text = tokio::select! {
            result = scheduler(cfg, events_rx, registry.clone(), budget_cutoff) => panic!("scheduler ended: {result:?}"),
            text = driver => text,
        };
        let record = text.lines().find(|line| line.contains("\"sync/responders\"")).unwrap();
        assert!(record.contains("\"step\":1,") && record.contains("\"responded\":[0],"), "{record}");
        let released = text.lines().find(|line| line.contains("\"kind\":\"pool_slots_released\"")).expect("no release record");
        assert!(released.contains("\"island_id\":1,\"reason\":\"left\",\"steps\":[1]"), "{released}");
        std::fs::remove_dir_all(&directory).unwrap();
    }

    /// Every island of an open round leaves (LEAVE) before answering it, under
    /// θ = 1.0 with a 3600 s quorum timeout. A new island joins afterwards: the
    /// round is relaunched for it as soon as it is ready (its catch-up done),
    /// not at the quorum timeout, and commits on its push.
    #[tokio::test]
    async fn a_round_whose_islands_all_left_is_relaunched_for_the_next_joiner() {
        let layout = Layout {
            fragments: (0..2)
                .map(|_| crate::state::FragmentInfo {
                    merge_mode: crate::state::MERGE_AVG,
                    tensor_numels: vec![4],
                    tensor_shapes: None,
                })
                .collect(),
        };
        let directory = unique_test_directory("deserted-round-relaunch");
        let tape = directory.join("tape.jsonl");
        let mut cfg = round_test_config(4);
        cfg.learners = 2;
        cfg.quorum = 1;
        cfg.max_base_lag = Some(64);
        cfg.quorum_timeout_s = 3600;
        cfg.event_tape = Some(tape.clone());
        cfg.membership.quorum_rule = crate::membership::QuorumRule::Capacity { theta: 1.0, q_min: 1 };
        cfg.membership.lease = Some(Duration::from_secs(30));
        cfg.membership.max_learners = Some(3);
        let registry: Registry =
            Arc::new(Mutex::new(RegistryState::new(Membership::new(cfg.membership.clone(), 3))));
        let budget_cutoff = Arc::new(BudgetCutoff::new(false, Duration::from_secs(cfg.quorum_timeout_s)));
        let (events, events_rx) = mpsc::channel(64);
        let (a, b, joiner) = (member(0, 1), member(1, 1), member(2, 1));
        let (a_control, mut a_frames) = mpsc::channel(1024);
        let (b_control, mut b_frames) = mpsc::channel(1024);
        let (joiner_control, mut joiner_frames) = mpsc::channel(1024);
        let a_group = scheduler_test_group(a, &layout, a_control);
        let b_group = scheduler_test_group(b, &layout, b_control);
        let joiner_group = scheduler_test_group(joiner, &layout, joiner_control);
        for group in [a_group, b_group] {
            registry.lock().unwrap().register_group(group.clone(), Instant::now()).unwrap();
            events.send(Event::Hello { group }).await.unwrap();
        }
        for fragment_id in 0..2 {
            let init = Event::Init { member: a, fragment_id, values: vec![0.0; 4], sha256: [0; 32] };
            events.send(init).await.unwrap();
        }
        let wait_for = |needle: &'static str| {
            let tape = tape.clone();
            async move {
                loop {
                    let text = std::fs::read_to_string(&tape).unwrap_or_default();
                    if text.contains(needle) {
                        return text;
                    }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            }
        };
        let driver = async {
            let pull = next_pull(&mut a_frames).await;
            assert_eq!((pull.1, pull.2), (1, 1));
            assert_eq!(next_pull(&mut b_frames).await, pull);
            for gone in [a, b] {
                events.send(Event::Leave { member: gone, reason: 2 }).await.unwrap();
                registry.lock().unwrap().unregister(gone);
                events.send(Event::Disconnected { member: gone }).await.unwrap();
            }
            registry.lock().unwrap().register_group(joiner_group.clone(), Instant::now()).unwrap();
            events.send(Event::Hello { group: joiner_group }).await.unwrap();
            let relaunched = tokio::time::timeout(Duration::from_secs(10), next_pull(&mut joiner_frames))
                .await
                .expect("the deserted round waits for its quorum timeout");
            assert_eq!((relaunched.0, relaunched.1), (pull.0, 1));
            assert!(relaunched.2 > 1, "a new attempt: {relaunched:?}");
            let mut push = test_push_for(2, 0);
            push.fragment_id = relaunched.0;
            push.global_step = 1;
            push.round_attempt = relaunched.2;
            push.outer_gradient = vec![0.5; 4];
            events.send(Event::Push { member: joiner, push }).await.unwrap();
            tokio::time::timeout(Duration::from_secs(10), wait_for("\"sync/responders\""))
                .await
                .expect("step 1 did not commit on the joiner's push")
        };
        let text = tokio::select! {
            result = scheduler(cfg, events_rx, registry.clone(), budget_cutoff) => panic!("scheduler ended: {result:?}"),
            text = driver => text,
        };
        let record = text.lines().find(|line| line.contains("\"sync/responders\"")).unwrap();
        assert!(record.contains("\"step\":1,") && record.contains("\"responded\":[2],"), "{record}");
        let relaunch = text
            .lines()
            .find(|line| line.contains("\"kind\":\"round_attempt_timeout\"") && line.contains("\"next\":\"new_attempt\""))
            .expect("no relaunch record");
        assert!(relaunch.contains("\"reason\":\"members_left\""), "{relaunch}");
        std::fs::remove_dir_all(&directory).unwrap();
    }

    /// A fixed roster never releases a slot, so it never sees a deserted
    /// round; a round whose expected set is empty (dynamic membership) still
    /// never completes on nothing.
    #[test]
    fn a_deserted_round_has_no_island_and_no_push() {
        let gone = member(0, 10);
        let mut round = test_round(vec![gone]);
        assert!(!round.deserted());
        assert!(round.forget_unanswered(gone));
        assert!(round.deserted());
        assert_eq!(round_action(&round, Instant::now()), RoundAction::Wait, "never merges nothing");
        let mut answered = test_round(vec![gone]);
        answered.pushes.insert(gone, test_push(5));
        assert!(!answered.forget_unanswered(gone));
        assert!(!answered.deserted(), "an accepted push keeps the round");
        // Even with its expected set empty, a round holding a push is not deserted.
        answered.expected_members.clear();
        assert!(!answered.deserted(), "a push is never relaunched away");
    }

    #[test]
    fn a_deserted_attempt_is_relaunched_once_then_keeps_its_retry_cadence() {
        let gone = member(0, 10);
        let now = Instant::now();
        let mut deserted = test_round(vec![gone]);
        deserted.forget_unanswered(gone);
        deserted.quorum_deadline = now + Duration::from_secs(900);
        let mut alive = test_round(vec![member(1, 20)]);
        alive.quorum_deadline = now + Duration::from_secs(900);
        let mut rounds = vec![deserted, alive];
        let mut noted = HashSet::new();
        assert_eq!(relaunch_deserted_rounds(&mut rounds, &mut noted, now), vec![(7, 1)]);
        assert_eq!(rounds[0].quorum_deadline, now, "relaunched at once");
        assert_eq!(rounds[1].quorum_deadline, now + Duration::from_secs(900), "a round with islands waits");
        // No island ready: the relaunch path defers by a second; later passes leave that alone.
        let retry = now + Duration::from_secs(1);
        rounds[0].quorum_deadline = retry;
        let later = now + Duration::from_millis(10);
        assert!(relaunch_deserted_rounds(&mut rounds, &mut noted, later).is_empty());
        assert_eq!(rounds[0].quorum_deadline, retry, "the retry cadence is kept");
        // A new attempt that loses every island again is relaunched again.
        rounds[0].attempt = 2;
        rounds[0].quorum_deadline = now + Duration::from_secs(900);
        assert_eq!(relaunch_deserted_rounds(&mut rounds, &mut noted, later), vec![(7, 2)]);
    }

    /// The syncer-side tape records the dashboard draws from: the syncer's
    /// config once training starts, each island's connect / disconnect, a
    /// `round_open` per PULLed attempt before its merge, a
    /// `round_attempt_timeout` before a reopen, and the merge's BCAST stamp.
    /// None of them has a `step` key (merge-record readers skip them).
    #[tokio::test]
    async fn tape_records_config_members_round_opens_timeouts_and_bcast() {
        let layout = Layout {
            fragments: (0..2)
                .map(|_| crate::state::FragmentInfo {
                    merge_mode: crate::state::MERGE_AVG,
                    tensor_numels: vec![4],
                    tensor_shapes: None,
                })
                .collect(),
        };
        let directory = unique_test_directory("p1-tape-records");
        let tape = directory.join("tape.jsonl");
        let mut cfg = round_test_config(4);
        cfg.learners = 2;
        cfg.quorum = 2;
        cfg.max_base_lag = Some(64);
        cfg.quorum_timeout_s = 1;
        cfg.event_tape = Some(tape.clone());
        let registry: Registry =
            Arc::new(Mutex::new(RegistryState::new(Membership::new(cfg.membership.clone(), 2))));
        let budget_cutoff = Arc::new(BudgetCutoff::new(false, Duration::from_secs(cfg.quorum_timeout_s)));
        let (events, events_rx) = mpsc::channel(64);
        let (a, b) = (member(0, 1), member(1, 1));
        let (a_control, mut a_frames) = mpsc::channel(1024);
        let (b_control, mut b_frames) = mpsc::channel(1024);
        let a_group = scheduler_test_group(a, &layout, a_control);
        let b_group = scheduler_test_group(b, &layout, b_control);
        for group in [a_group, b_group] {
            registry.lock().unwrap().register_group(group.clone(), Instant::now()).unwrap();
            events.send(Event::Hello { group }).await.unwrap();
        }
        for fragment_id in 0..2 {
            let init = Event::Init { member: a, fragment_id, values: vec![0.0; 4], sha256: [0; 32] };
            events.send(init).await.unwrap();
        }
        let push = |learner_id: u32, fragment_id: u32, round_attempt: u32| {
            let mut push = test_push_for(learner_id, 0);
            push.fragment_id = fragment_id;
            push.global_step = 1;
            push.round_attempt = round_attempt;
            push.outer_gradient = vec![0.5; 4];
            push
        };
        let wait_for = |needle: &'static str| {
            let tape = tape.clone();
            async move {
                loop {
                    let text = std::fs::read_to_string(&tape).unwrap_or_default();
                    if text.contains(needle) {
                        return text;
                    }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            }
        };
        let driver = async {
            let first = next_pull(&mut a_frames).await;
            assert_eq!((first.1, first.2), (1, 1));
            assert_eq!(next_pull(&mut b_frames).await, first);
            // Only island 0 answers attempt 1: the quorum timeout (1 s) reopens it.
            events.send(Event::Push { member: a, push: push(0, first.0, 1) }).await.unwrap();
            let reopened = tokio::time::timeout(Duration::from_secs(10), next_pull(&mut b_frames))
                .await
                .expect("the round was not reopened after its quorum timeout");
            assert_eq!(reopened, (first.0, 1, 2));
            assert_eq!(next_pull(&mut a_frames).await, reopened);
            events.send(Event::Push { member: a, push: push(0, first.0, 2) }).await.unwrap();
            events.send(Event::Push { member: b, push: push(1, first.0, 2) }).await.unwrap();
            tokio::time::timeout(Duration::from_secs(10), wait_for("\"step\":1,"))
                .await
                .expect("step 1 did not commit");
            registry.lock().unwrap().unregister(b);
            events.send(Event::Disconnected { member: b }).await.unwrap();
            tokio::time::timeout(Duration::from_secs(10), wait_for("\"kind\":\"member_disconnected\""))
                .await
                .expect("the disconnect is not on the tape")
        };
        let text = tokio::select! {
            result = scheduler(cfg, events_rx, registry.clone(), budget_cutoff) => panic!("scheduler ended: {result:?}"),
            text = driver => text,
        };
        let lines: Vec<&str> = text.lines().collect();
        let at = |needle: &str| {
            lines
                .iter()
                .position(|line| line.contains(needle))
                .unwrap_or_else(|| panic!("{needle} not on the tape:\n{text}"))
        };
        let fragment = first_fragment(&text);
        let config = lines[at("\"kind\":\"syncer_config\"")];
        for field in [
            "\"fragments\":2,",
            "\"owned_fragments\":[0,2],",
            "\"shard_index\":0,\"shard_count\":1,",
            "\"learners\":2,\"quorum\":2,\"pipeline\":1,\"total_steps\":4,\"last_step\":4,\"global_step\":0,\"resumed\":false,",
            "\"outer_lr\":1.0,\"outer_momentum\":0.0,\"outer_delayed_nesterov_period\":null,",
            "\"quorum_timeout_s\":1,",
            "\"max_base_lag\":64,",
            "\"dynamic_membership\":false,",
            "\"layout_hash\":\"",
        ] {
            assert!(config.contains(field), "{field} missing from {config}");
        }
        assert!(at("\"kind\":\"member_connected\",\"learner_id\":0,\"generation\":1,\"phase\":\"init\"") < at("syncer_config"));
        assert!(at("\"kind\":\"member_connected\",\"learner_id\":1,\"generation\":1,\"phase\":\"init\"") < at("syncer_config"));
        let open_1 = at(&format!(
            "\"kind\":\"round_open\",\"global_step\":1,\"fragment\":{fragment},\"attempt\":1,\"base_version\":0,\
             \"members\":[{{\"id\":0,\"generation\":1}},{{\"id\":1,\"generation\":1}}],\"quorum\":2,\"quorum_timeout_s\":1,"
        ));
        let timeout = at("\"kind\":\"round_attempt_timeout\"");
        for field in [
            "\"global_step\":1,",
            "\"attempt\":1,",
            "\"responded_members\":[{\"id\":0,\"generation\":1}],",
            "\"quorum\":2,",
            "\"reason\":\"quorum_timeout\",\"next\":\"new_attempt\"",
        ] {
            assert!(lines[timeout].contains(field), "{field} missing from {}", lines[timeout]);
        }
        let open_2 = at(&format!("\"kind\":\"round_open\",\"global_step\":1,\"fragment\":{fragment},\"attempt\":2,"));
        let merge = at("\"step\":1,");
        assert!(at("syncer_config") < open_1 && open_1 < timeout && timeout < open_2 && open_2 < merge);
        assert_eq!(lines.iter().filter(|line| line.contains("\"kind\":\"round_attempt_timeout\"")).count(), 1);
        assert!(lines[merge].contains("\"attempt\":2,"));
        let bcast_unix: f64 = field_after(lines[merge], "\"bcast_unix\":").parse().unwrap();
        assert!(bcast_unix > 1.7e9);
        // One f32 fragment of 4 values: 13-byte frame header, 12-byte prefix, 16 bytes.
        assert!(lines[merge].contains("\"bcast_bytes\":41,"), "{}", lines[merge]);
        assert!(merge < at("\"kind\":\"member_disconnected\",\"learner_id\":1,\"generation\":1,\"phase\":\"training\""));
        for line in &lines {
            if line.contains("\"kind\":") {
                assert!(!line.contains("\"step\":"), "a syncer record with a step key: {line}");
            }
        }
        std::fs::remove_dir_all(&directory).unwrap();
    }

    fn first_fragment(text: &str) -> u32 {
        let line = text.lines().find(|line| line.contains("\"kind\":\"round_open\"")).unwrap();
        field_after(line, "\"fragment\":").parse().unwrap()
    }

    fn field_after<'a>(line: &'a str, key: &str) -> &'a str {
        let rest = &line[line.find(key).unwrap_or_else(|| panic!("{key} not in {line}")) + key.len()..];
        &rest[..rest.find([',', '}']).unwrap()]
    }

    #[test]
    fn round_membership_rejects_mid_round_join_and_new_generation() {
        let captured = member(0, 10);
        let mut rounds = vec![test_round(vec![captured])];
        assert_eq!(
            route_push(&mut rounds, member(1, 20), test_push(5), None, false),
            PushDisposition::UnexpectedMember
        );
        assert_eq!(
            route_push(&mut rounds, member(0, 11), test_push(5), None, false),
            PushDisposition::UnexpectedMember
        );
        assert!(rounds[0].pushes.is_empty());
        assert_eq!(
            route_push(&mut rounds, captured, test_push(5), None, false),
            PushDisposition::Accepted
        );
    }

    #[test]
    fn pull_replay_only_targets_a_reconnected_generation() {
        let captured = member(0, 10);
        let round = test_round(vec![captured]);

        assert!(!should_replay_pull(&round, captured));
        assert!(should_replay_pull(&round, member(0, 11)));
        assert!(!should_replay_pull(&round, member(1, 20)));
    }

    #[test]
    fn fragment_cannot_relaunch_while_an_older_round_still_owns_it() {
        let mut fragment_zero = test_round(vec![member(0, 10)]);
        fragment_zero.p = 0;
        fragment_zero.t = 1;
        let mut fragment_one = test_round(vec![member(0, 10)]);
        fragment_one.p = 1;
        fragment_one.t = 2;

        let mut inflight = vec![fragment_zero, fragment_one];
        inflight.remove(1); // Fragment 1 completes before fragment 0.

        assert!(!fragment_available(&inflight, 0));
        assert!(fragment_available(&inflight, 1));
    }

    #[test]
    fn out_of_order_compute_results_wait_for_contiguous_t_commit() {
        let mut ready = BTreeMap::new();
        ready.insert(12, "twelve");

        // cuda:N may finish t+1 first; the coordinator must not pop it.
        assert_eq!(take_next_commit(&mut ready, 11), None);
        assert_eq!(ready.get(&12), Some(&"twelve"));

        ready.insert(11, "eleven");
        assert_eq!(take_next_commit(&mut ready, 11), Some("eleven"));
        assert_eq!(take_next_commit(&mut ready, 12), Some("twelve"));
        assert!(ready.is_empty());
    }

    #[test]
    fn round_rejects_duplicate_future_base_and_out_of_round_pushes() {
        let captured = member(0, 10);
        let mut rounds = vec![test_round(vec![captured])];
        assert_eq!(
            route_push(&mut rounds, captured, test_push(6), None, false),
            PushDisposition::FutureBase
        );
        assert_eq!(
            route_push(&mut rounds, captured, test_push(4), None, false),
            PushDisposition::Accepted
        );
        assert_eq!(
            route_push(&mut rounds, captured, test_push(4), None, false),
            PushDisposition::Duplicate
        );
        let mut wrong_round = test_push(4);
        wrong_round.global_step = 99;
        assert_eq!(
            route_push(&mut rounds, captured, wrong_round, None, false),
            PushDisposition::OutOfRound
        );
        assert_eq!(rounds[0].pushes.len(), 1);
    }

    fn test_exact_push(learner_id: u32, base_version: u64) -> Push {
        Push {
            learner_id,
            fragment_id: 1,
            global_step: 7,
            round_attempt: 1,
            base_version,
            local_step: 7,
            c_steps: 1,
            c_tokens: 1,
            outer_gradient: vec![1.0],
            tensor_scales: None,
            wire: None,
            transfer: PushTransfer::default(),
        }
    }

    #[test]
    fn max_base_lag_zero_is_exact_and_unique_per_logical_learner() {
        let original = member(0, 10);
        let replacement = member(0, 11);
        let second = member(1, 20);
        let mut rounds = vec![test_round(vec![original, second])];
        assert_eq!(
            route_push(
                &mut rounds,
                replacement,
                test_exact_push(0, 5),
                Some(0),
                true,
            ),
            PushDisposition::Accepted
        );
        assert_eq!(
            route_push(&mut rounds, original, test_exact_push(0, 5), Some(0), true,),
            PushDisposition::Duplicate
        );
        assert_eq!(
            route_push(&mut rounds, second, test_exact_push(1, 4), Some(0), true,),
            PushDisposition::StaleBase
        );
        assert_eq!(
            route_push(&mut rounds, second, test_exact_push(1, 6), Some(0), true,),
            PushDisposition::FutureBase
        );
        assert_eq!(rounds[0].pushes.len(), 1);
    }

    #[test]
    fn stale_base_rejection_releases_the_slot_so_the_round_completes() {
        // Regression: with --max-base-lag 8 and quorum == learners, a push
        // refused as StaleBase left its island in expected_members, so the
        // round (and every later step) waited for the full quorum timeout.
        let fast = member(0, 10);
        let slow = member(1, 20);
        let mut round = test_round(vec![fast, slow]);
        round.base_version = 15;
        round.quorum_size = 2;
        round.quorum_deadline = Instant::now() + Duration::from_secs(3600);
        let mut rounds = vec![round];
        assert_eq!(
            route_push(&mut rounds, fast, test_push_for(0, 15), Some(8), false),
            PushDisposition::Accepted
        );
        assert_eq!(round_action(&rounds[0], Instant::now()), RoundAction::Wait);
        assert_eq!(
            route_push(&mut rounds, slow, test_push_for(1, 6), Some(8), false),
            PushDisposition::StaleBase
        );
        assert_eq!(rounds[0].expected_members, vec![fast]);
        assert_eq!(round_action(&rounds[0], Instant::now()), RoundAction::Complete);
    }

    #[test]
    fn a_round_every_island_refused_as_future_base_relaunches_without_the_quorum_timeout() {
        // Regression: after a SIGKILL the syncer resumes from an older
        // checkpoint. Pushes the islands send before taking its catch-up hold
        // bases ahead of the rewound rounds; when every expected island of a
        // round was refused that way, the round (and every later step behind
        // it) waited the full --quorum-timeout-s.
        let first = member(0, 10);
        let second = member(1, 20);
        let mut round = test_round(vec![first, second]);
        round.quorum_size = 1;
        round.quorum_deadline = Instant::now() + Duration::from_secs(3600);
        let mut rounds = vec![round];
        assert_eq!(
            route_push(&mut rounds, first, test_push_for(0, 6), None, false),
            PushDisposition::FutureBase
        );
        assert_eq!(
            round_action(&rounds[0], Instant::now()),
            RoundAction::Wait,
            "the other island may still answer"
        );
        assert_eq!(
            route_push(&mut rounds, first, test_push_for(0, 6), None, false),
            PushDisposition::FutureBase
        );
        assert_eq!(rounds[0].refused_ahead, vec![first]);
        assert_eq!(
            route_push(&mut rounds, second, test_push_for(1, 6), None, false),
            PushDisposition::FutureBase
        );
        assert_eq!(
            round_action(&rounds[0], Instant::now()),
            RoundAction::Restart
        );

        // One accepted push: the round merges it as usual.
        let mut round = test_round(vec![first, second]);
        round.quorum_size = 1;
        round.quorum_deadline = Instant::now() + Duration::from_secs(3600);
        let mut rounds = vec![round];
        assert_eq!(
            route_push(&mut rounds, first, test_push_for(0, 6), None, false),
            PushDisposition::FutureBase
        );
        assert_eq!(
            route_push(&mut rounds, second, test_push_for(1, 5), None, false),
            PushDisposition::Accepted
        );
        assert_ne!(
            round_action(&rounds[0], Instant::now()),
            RoundAction::Restart
        );

        // A fixed roster keeps its strict slot semantics.
        let mut round = test_round(vec![first]);
        round.quorum_deadline = Instant::now() + Duration::from_secs(3600);
        let mut rounds = vec![round];
        assert_eq!(
            route_push(&mut rounds, first, test_push_for(0, 6), None, true),
            PushDisposition::FutureBase
        );
        assert_eq!(round_action(&rounds[0], Instant::now()), RoundAction::Wait);
    }

    #[test]
    fn fenced_slot_release_and_future_base_relaunch_compose() {
        let ahead = member(0, 10);
        let fenced = member(1, 20);
        let fenced_push = test_push_for(1, 3);

        // One island refused as FutureBase, the other fenced: the fenced one
        // leaves the expected set, so every island still expected was
        // refused ahead and the round relaunches at once.
        let mut round = test_round(vec![ahead, fenced]);
        round.quorum_size = 2;
        round.quorum_deadline = Instant::now() + Duration::from_secs(3600);
        let mut rounds = vec![round];
        assert_eq!(
            route_push(&mut rounds, ahead, test_push_for(0, 6), None, false),
            PushDisposition::FutureBase
        );
        assert_eq!(round_action(&rounds[0], Instant::now()), RoundAction::Wait);
        assert!(release_fenced_slot(&mut rounds, fenced, &fenced_push, false));
        assert_eq!(rounds[0].expected_members, vec![ahead]);
        assert_eq!(round_action(&rounds[0], Instant::now()), RoundAction::Restart);

        // Every island fenced: the expected set is empty, which is not "all
        // refused ahead"; the round waits (a catch-up tail joins the islands
        // back) instead of relaunching in a loop.
        let mut round = test_round(vec![fenced]);
        round.quorum_deadline = Instant::now() + Duration::from_secs(3600);
        let mut rounds = vec![round];
        assert!(release_fenced_slot(&mut rounds, fenced, &fenced_push, false));
        assert!(rounds[0].expected_members.is_empty());
        assert_eq!(round_action(&rounds[0], Instant::now()), RoundAction::Wait);

        // Refused ahead, then the other island accepted: no relaunch.
        let mut round = test_round(vec![ahead, fenced]);
        round.quorum_size = 2;
        round.quorum_deadline = Instant::now() + Duration::from_secs(3600);
        let mut rounds = vec![round];
        assert_eq!(
            route_push(&mut rounds, ahead, test_push_for(0, 6), None, false),
            PushDisposition::FutureBase
        );
        assert_eq!(
            route_push(&mut rounds, fenced, test_push_for(1, 5), None, false),
            PushDisposition::Accepted
        );
        assert_ne!(round_action(&rounds[0], Instant::now()), RoundAction::Restart);
    }

    #[test]
    fn a_fenced_push_releases_the_slot_its_island_will_not_answer_again() {
        // A re-joined island pulled before its catch-up landed answers from
        // its pre-catch-up anchor; once the catch-up is recorded that push
        // is fenced. The island will not push for this attempt again, so
        // keeping its slot stalled the round until --quorum-timeout-s.
        let fenced = member(0, 10);
        let other = member(1, 20);
        let mut round = test_round(vec![fenced, other]);
        round.quorum_size = 2;
        round.quorum_deadline = Instant::now() + Duration::from_secs(3600);
        let mut rounds = vec![round];
        let mut push = test_push(3);
        push.learner_id = 0;
        assert!(release_fenced_slot(&mut rounds, fenced, &push, false));
        assert_eq!(rounds[0].expected_members, vec![other]);
        let mut accepted = test_push(5);
        accepted.learner_id = 1;
        assert_eq!(route_push(&mut rounds, other, accepted, None, false), PushDisposition::Accepted);
        assert_eq!(round_action(&rounds[0], Instant::now()), RoundAction::Complete);

        // Another attempt's push and a fixed roster leave the round alone.
        let mut rounds = vec![test_round(vec![fenced, other])];
        let mut old_attempt = test_push(3);
        old_attempt.round_attempt = 2;
        assert!(!release_fenced_slot(&mut rounds, fenced, &old_attempt, false));
        assert!(!release_fenced_slot(&mut rounds, fenced, &push, true));
        assert_eq!(rounds[0].expected_members, vec![fenced, other]);
    }

    #[test]
    fn a_retry_deferred_by_catching_up_learners_warns_once_then_relaunches() {
        // Every expected island refused as FutureBase and all of them are
        // still catching up: the round wants a new attempt on every wake,
        // but no learner is ready, so the retry is deferred each second.
        let a = member(0, 10);
        let b = member(1, 20);
        let mut round = test_round(vec![a, b]);
        round.quorum_size = 2;
        round.quorum_deadline = Instant::now() + Duration::from_secs(3600);
        let mut rounds = vec![round];
        for (m, id) in [(a, 0), (b, 1)] {
            assert_eq!(
                route_push(&mut rounds, m, test_push_for(id, 6), None, false),
                PushDisposition::FutureBase
            );
        }
        let (t, p) = (rounds[0].t, rounds[0].p);
        let mut log = RetryDeferLog::default();
        let start = Instant::now();
        let mut warnings = Vec::new();
        // Five minutes of 1 s retries.
        for second in 0..300u64 {
            let now = start + Duration::from_secs(second);
            assert_eq!(round_action(&rounds[0], now), RoundAction::Restart);
            let ready = ready_groups(vec![a, b], |m| *m, |_| true);
            assert!(ready.is_empty());
            log.retain_inflight(&rounds);
            if let Some(count) = log.defer(t, p, now) {
                warnings.push(count);
            }
        }
        // One warning up front, then one per 30 s carrying the running count.
        assert_eq!(warnings, vec![1, 31, 61, 91, 121, 151, 181, 211, 241, 271]);

        // Catch-up done: the learners are ready, the round still relaunches
        // and pulls both of them; the counter is reported and reset.
        let now = start + Duration::from_secs(300);
        assert_eq!(round_action(&rounds[0], now), RoundAction::Restart);
        let ready = ready_groups(vec![a, b], |m| *m, |_| false);
        assert_eq!(ready, vec![a, b]);
        assert_eq!(log.launched(t, p), 300);
        assert_eq!(log.launched(t, p), 0);
        // A later deferral of the same round warns again at once.
        assert_eq!(log.defer(t, p, now), Some(1));
        // A round that leaves flight is forgotten.
        log.retain_inflight(&[]);
        assert_eq!(log.launched(t, p), 0);
    }

    #[test]
    fn a_round_attempt_never_pulls_a_learner_still_catching_up() {
        let ready = member(0, 10);
        let catching_up = member(1, 20);
        let resending = member(2, 30);
        let groups = ready_groups(vec![ready, catching_up, resending], |m| *m, |m| m == catching_up || m == resending);
        assert_eq!(groups, vec![ready]);
    }

    #[test]
    fn stale_base_rejection_first_still_waits_for_the_other_island() {
        let fast = member(0, 10);
        let slow = member(1, 20);
        let mut round = test_round(vec![fast, slow]);
        round.base_version = 15;
        round.quorum_size = 2;
        round.quorum_deadline = Instant::now() + Duration::from_secs(3600);
        let mut rounds = vec![round];
        assert_eq!(
            route_push(&mut rounds, slow, test_push_for(1, 6), Some(8), false),
            PushDisposition::StaleBase
        );
        assert_eq!(round_action(&rounds[0], Instant::now()), RoundAction::Wait);
        assert_eq!(
            route_push(&mut rounds, fast, test_push_for(0, 15), Some(8), false),
            PushDisposition::Accepted
        );
        assert_eq!(round_action(&rounds[0], Instant::now()), RoundAction::Complete);
    }

    #[test]
    fn quorum_timeout_with_one_of_two_responses_restarts_without_merging() {
        let first = member(0, 10);
        let second = member(1, 20);
        let mut round = test_round(vec![first, second]);
        round.quorum_size = 2;
        round.quorum_deadline = Instant::now() - Duration::from_millis(1);
        round.pushes.insert(first, test_push(5));
        assert_eq!(round_action(&round, Instant::now()), RoundAction::Restart);

        // A new attempt uses a distinct wire token, so a delayed response
        // from the discarded attempt cannot be accepted into it.
        round.attempt = 2;
        round.pushes.clear();
        let mut rounds = vec![round];
        assert_eq!(
            route_push(&mut rounds, second, test_push(5), None, false),
            PushDisposition::OutOfRound
        );
        assert!(rounds[0].pushes.is_empty());
    }

    #[test]
    fn event_tape_records_rendezvous_metrics() {
        let path = std::env::temp_dir().join(format!(
            "yeto-event-tape-{}-{}.jsonl",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut pushes = std::collections::HashMap::new();
        pushes.insert(
            member(0, 10),
            Push {
                learner_id: 0,
                fragment_id: 1,
                global_step: 7,
                round_attempt: 1,
                base_version: 3,
                local_step: 99,
                c_steps: 4,
                c_tokens: 40,
                outer_gradient: vec![1.0],
                tensor_scales: None,
                wire: None,
                transfer: PushTransfer {
                    recv_seconds: 1.5,
                    arrived_unix: 1792000000.25,
                },
            },
        );
        append_tape(
            &path,
            7,
            1,
            3,
            1,
            &[member(0, 10), member(1, 20)],
            2,
            Some(11),
            Some(22),
            33,
            None,
            &pushes,
            &[],
            0.5,
            44,
            &[7; 32],
            None,
            Some(BcastStamp { unix: 1792000001.75, bytes: 4109 }),
        )
        .unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(!text.contains("\"checkpoint_ms\""));
        assert!(text.contains("\"sync_ms\":33,\"bcast_unix\":1792000001.75,\"bcast_bytes\":4109,"));
        assert!(text.contains("\"expected\":[0,1]"));
        assert!(text.contains("\"expected_members\":[{\"id\":0,\"generation\":10}"));
        assert!(text.contains("\"responded\":[0]"));
        assert!(text.contains("\"missed_grace\":[1]"));
        assert!(text.contains("\"quorum_ms\":11"));
        assert!(text.contains("\"grace_ms\":22"));
        assert!(text.contains("\"recv_seconds\":1.5,\"arrived_unix\":1792000000.25}"));
        let time_unix: f64 = text
            .split("\"time_unix\":")
            .nth(1)
            .and_then(|rest| rest.split(',').next())
            .unwrap()
            .parse()
            .unwrap();
        assert!(time_unix > 1.7e9);
        assert!(text.contains("\"sync_ms\":33"));
        assert!(text.contains("\"contribution\":1"));
        assert!(text.contains("\"protocol_version\":4"));
        assert!(text.contains("\"delta_semantics\":\"local_minus_raw_anchor\""));
        assert!(text.contains(&format!("\"sync/layout_hash\":\"{}\"", "07".repeat(32))));
        assert!(!text.contains("\"layout_hash\":"));
        assert!(!text.contains("\"policy_round\":"));
        assert!(!text.contains("\"accounted_c_steps\":"));

        std::fs::remove_file(&path).unwrap();
        let push = pushes.values_mut().next().unwrap();
        push.global_step = 5;
        push.local_step = 2;
        push.c_steps = 1;
        append_tape(
            &path,
            5,
            1,
            0,
            1,
            &[member(0, 10)],
            1,
            Some(1),
            Some(0),
            2,
            None,
            &pushes,
            &[],
            0.5,
            3,
            &[7; 32],
            Some(3),
            None,
        )
        .unwrap();
        let partial = std::fs::read_to_string(&path).unwrap();
        assert!(!partial.contains("bcast_"), "the terminal round has no BCAST");
        assert!(partial.contains("\"policy_round\":2"));
        assert!(partial.contains("\"sweep_fragment\":1"));
        assert!(partial.contains("\"sweep_fragments\":3"));
        assert!(partial.contains("\"sweep_complete\":false"));
        assert!(partial.contains("\"accounted_c_steps\":0"));
        assert!(partial.contains("\"accounted_c_tokens\":0"));

        std::fs::remove_file(&path).unwrap();
        pushes.values_mut().next().unwrap().global_step = 6;
        append_tape(
            &path,
            6,
            2,
            0,
            1,
            &[member(0, 10)],
            1,
            Some(1),
            Some(0),
            2,
            None,
            &pushes,
            &[],
            0.5,
            3,
            &[7; 32],
            Some(3),
            None,
        )
        .unwrap();
        let complete = std::fs::read_to_string(&path).unwrap();
        assert!(complete.contains("\"policy_round\":2"));
        assert!(complete.contains("\"sweep_fragment\":2"));
        assert!(complete.contains("\"sweep_complete\":true"));
        assert!(complete.contains("\"accounted_c_steps\":1"));
        assert!(complete.contains("\"accounted_c_tokens\":40"));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn policy_sweep_ledger_snapshots_are_fsynced_idempotent_reconciliation_cuts() {
        let path = std::env::temp_dir().join(format!(
            "yeto-policy-sweep-ledger-{}-{}.jsonl",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        // A killed diagnostic append may leave an unterminated line. The
        // authoritative snapshot must remain independently parseable.
        std::fs::write(&path, b"{\"torn\":").unwrap();
        let mut state = two_fragment_sweep_state();
        state.global_step = 2;
        state.versions = vec![1, 2];
        state.record_fragment_merge(0, 1, 321, false);
        state.record_fragment_merge(0, 1, 321, true);

        append_policy_sweep_ledger_snapshot(&path, &state, "resume").unwrap();
        append_policy_sweep_ledger_snapshot(&path, &state, "resume").unwrap();
        append_policy_sweep_ledger_snapshot(&path, &state, "complete").unwrap();
        append_policy_sweep_ledger_snapshot(&path, &state, "complete").unwrap();

        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(text.matches("\"event\":\"policy_sweep_ledger\"").count(), 2);
        assert_eq!(text.matches(":resume:2\"").count(), 1);
        assert_eq!(text.matches(":complete:2\"").count(), 1);
        assert_eq!(
            text.matches("\"ledger\":[{\"id\":0,\"merges\":2,\"steps\":1,\"tokens\":321}]")
                .count(),
            2
        );
        assert!(text.contains("\"versions\":[1,2]"));
        assert!(text.contains("\"sweep_complete\":true"));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn policy_sweep_event_tape_reports_the_enforced_equal_weights() {
        let path = std::env::temp_dir().join(format!(
            "yeto-policy-sweep-weights-{}-{}.jsonl",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let pushes = HashMap::from([
            (
                member(0, 10),
                Push {
                    learner_id: 0,
                    fragment_id: 2,
                    global_step: 3,
                    round_attempt: 1,
                    base_version: 0,
                    local_step: 1,
                    c_steps: 1,
                    c_tokens: 10,
                    outer_gradient: vec![1.0],
                    tensor_scales: None,
                    wire: None,
                    transfer: PushTransfer::default(),
                },
            ),
            (
                member(1, 20),
                Push {
                    learner_id: 1,
                    fragment_id: 2,
                    global_step: 3,
                    round_attempt: 1,
                    base_version: 0,
                    local_step: 1,
                    c_steps: 1,
                    c_tokens: 1_000,
                    outer_gradient: vec![2.0],
                    tensor_scales: None,
                    wire: None,
                    transfer: PushTransfer::default(),
                },
            ),
        ]);
        append_tape(
            &path,
            3,
            2,
            0,
            1,
            &[member(0, 10), member(1, 20)],
            2,
            Some(1),
            Some(0),
            2,
            None,
            &pushes,
            &[],
            0.5,
            3,
            &[7; 32],
            Some(3),
            None,
        )
        .unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(text.matches("\"weight\":1").count(), 2);
        assert_eq!(text.matches("\"contribution\":0.5").count(), 2);
        assert_eq!(text.matches("\"accounted_c_steps\":1").count(), 2);
        std::fs::remove_file(&path).ok();
    }

    // ----- dynamic membership -----

    fn capacity_round(expected: Vec<Member>, theta: f64, caps: &[(u32, f64)]) -> Round {
        let cfg = crate::membership::MembershipConfig {
            quorum_rule: crate::membership::QuorumRule::Capacity { theta, q_min: 1 },
            capacities: caps.iter().copied().collect(),
            ..Default::default()
        };
        let mut round = test_round(expected);
        round.capacity_quorum = cfg.round_quorum();
        round.quorum_deadline = Instant::now() + Duration::from_secs(3600);
        round
    }

    #[test]
    fn capacity_quorum_round_waits_for_theta_then_for_grace() {
        let (big, small, other) = (member(0, 1), member(1, 1), member(2, 1));
        let mut round = capacity_round(vec![big, small, other], 0.75, &[(0, 8.0)]);
        round.pushes.insert(small, test_push(5));
        round.pushes.insert(other, test_push(5));
        assert!(!round.quorum_reached(), "2 of 10 capacity");
        assert_eq!(round_action(&round, Instant::now()), RoundAction::Wait);
        round.pushes.remove(&other);
        round.pushes.insert(big, test_push(5));
        assert!(round.quorum_reached(), "9 of 10 capacity");
        round.grace_deadline = Some(Instant::now() + Duration::from_secs(3600));
        assert_eq!(round_action(&round, Instant::now()), RoundAction::Wait, "grace still open");
        round.grace_deadline = Some(Instant::now() - Duration::from_millis(1));
        assert_eq!(round_action(&round, Instant::now()), RoundAction::Complete);
    }

    #[test]
    fn a_pool_round_merges_what_arrived_at_the_quorum_deadline() {
        // θ = 1.0: island 1 joined and stays connected but never pushes. A
        // new attempt would capture it again; the pool merges island 0's push
        // at the deadline and island 1 is absent.
        let (fast, silent) = (member(0, 1), member(1, 2));
        let mut round = capacity_round(vec![fast, silent], 1.0, &[]);
        round.deadline_merge = true;
        round.pushes.insert(fast, test_push_for(0, 5));
        assert_eq!(round_action(&round, Instant::now()), RoundAction::Wait, "before the deadline");
        round.quorum_deadline = Instant::now() - Duration::from_millis(1);
        assert!(round.merges_at_deadline(Instant::now()));
        assert_eq!(round_action(&round, Instant::now()), RoundAction::Complete);
        assert_eq!(round.unanswered(), vec![silent]);

        // A fixed roster (or no pool) keeps the new attempt.
        round.deadline_merge = false;
        assert_eq!(round_action(&round, Instant::now()), RoundAction::Restart);
        // Nothing arrived, or fewer than q_min: a new attempt as before.
        round.deadline_merge = true;
        round.soft_min = 2;
        assert_eq!(round_action(&round, Instant::now()), RoundAction::Restart, "q_min binds");
        round.soft_min = 1;
        round.pushes.clear();
        assert_eq!(round_action(&round, Instant::now()), RoundAction::Restart, "never merges nothing");
    }

    #[test]
    fn later_rounds_do_not_wait_for_a_silent_island_until_it_delivers() {
        let (fast, silent) = (member(0, 1), member(1, 2));
        let mut members = SilentMembers::default();
        // A round already open when the deadline merge marks island 1.
        let mut open = capacity_round(vec![fast, silent], 1.0, &[]);
        open.deadline_merge = true;
        let mut rounds = vec![open];
        members.mark(&mut rounds, &[silent]);
        assert_eq!(rounds[0].excused, vec![silent]);
        assert_eq!(rounds[0].required_members(), vec![fast]);
        assert_eq!(round_action(&rounds[0], Instant::now()), RoundAction::Wait, "island 0 not in yet");
        rounds[0].pushes.insert(fast, test_push_for(0, 5));
        assert!(rounds[0].quorum_reached(), "θ over the islands it waits for");
        assert_eq!(round_action(&rounds[0], Instant::now()), RoundAction::Complete);
        assert!(!rounds[0].merges_at_deadline(Instant::now()), "not a deadline merge");

        // A round launched later excuses it from the start; its push still counts.
        assert_eq!(members.excused(&[fast, silent]), vec![silent]);
        let mut next = capacity_round(vec![fast, silent], 1.0, &[]);
        next.excused = members.excused(&next.expected_members);
        next.pushes.insert(silent, test_push_for(1, 5));
        assert_eq!(next.required_members(), vec![fast, silent], "an excused island that answers counts");
        assert!(!next.quorum_reached());
        next.pushes.insert(fast, test_push_for(0, 5));
        assert_eq!(round_action(&next, Instant::now()), RoundAction::Complete);

        // A new attempt of a round recaptures its islands and excuses the silent ones.
        let mut retried = test_round(vec![fast]);
        retried.recapture(vec![silent, fast], &members);
        assert_eq!(retried.expected_members, vec![fast, silent]);
        assert_eq!(retried.excused, vec![silent]);

        // A refused (late) push gives it one second chance; refused again after
        // missing another deadline, it stays excused until a push is merged.
        members.pushed_late(silent);
        assert!(members.excused(&[fast, silent]).is_empty(), "second chance");
        members.mark(&mut [], &[silent]);
        members.pushed_late(silent);
        assert_eq!(members.excused(&[fast, silent]), vec![silent], "no second second chance");

        // Once it delivers, the rounds launched after wait for it again.
        members.delivered(silent);
        assert!(members.excused(&[fast, silent]).is_empty());
        members.mark(&mut [], &[silent]);
        members.pushed_late(silent);
        assert!(members.excused(&[fast, silent]).is_empty(), "a merged push renews the second chance");
        // A new connection generation of the island is not excused.
        members.mark(&mut [], &[silent]);
        assert!(members.excused(&[fast, member(1, 3)]).is_empty());
    }

    #[test]
    fn a_grace_merge_past_the_quorum_deadline_is_not_a_deadline_merge() {
        // θ = 0.5 reached by island 0 alone, the grace window closes after the
        // quorum deadline: an ordinary merge, island 1 is not marked silent.
        let (fast, slow) = (member(0, 1), member(1, 1));
        let mut round = capacity_round(vec![fast, slow], 0.5, &[]);
        round.deadline_merge = true;
        round.pushes.insert(fast, test_push_for(0, 5));
        round.quorum_deadline = Instant::now() - Duration::from_secs(1);
        round.grace_deadline = Some(Instant::now() - Duration::from_millis(1));
        assert!(round.quorum_reached());
        assert_eq!(round_action(&round, Instant::now()), RoundAction::Complete);
        assert!(!round.merges_at_deadline(Instant::now()));
    }

    #[test]
    fn an_excused_island_lowers_a_count_quorum_to_the_islands_waited_for() {
        let (first, second, silent) = (member(0, 1), member(1, 1), member(2, 1));
        let mut round = test_round(vec![first, second, silent]);
        round.quorum_size = 3;
        round.quorum_deadline = Instant::now() + Duration::from_secs(3600);
        round.pushes.insert(first, test_push_for(0, 5));
        round.pushes.insert(second, test_push_for(1, 5));
        assert!(!round.quorum_reached());
        assert_eq!(round_action(&round, Instant::now()), RoundAction::Wait);
        round.excused = vec![silent];
        assert!(round.quorum_reached());
        assert_eq!(round_action(&round, Instant::now()), RoundAction::Complete);
    }

    #[test]
    fn soft_deadline_merges_below_quorum_but_never_merges_nothing() {
        let (first, second) = (member(0, 10), member(1, 20));
        let mut round = test_round(vec![first, second]);
        round.quorum_size = 2;
        round.quorum_deadline = Instant::now() + Duration::from_secs(3600);
        round.soft_deadline = Some(Instant::now() - Duration::from_millis(1));
        assert_eq!(round_action(&round, Instant::now()), RoundAction::Wait, "nothing arrived");
        round.pushes.insert(first, test_push(5));
        assert_eq!(round_action(&round, Instant::now()), RoundAction::Complete, "1 of K=2 at the soft deadline");
        round.soft_min = 2;
        assert_eq!(round_action(&round, Instant::now()), RoundAction::Wait, "q_min binds the soft merge");
        round.soft_deadline = None;
        round.soft_min = 1;
        round.quorum_deadline = Instant::now() - Duration::from_millis(1);
        assert_eq!(round_action(&round, Instant::now()), RoundAction::Restart, "off: unchanged");
    }

    #[test]
    fn expired_member_leaves_an_empty_round_waiting() {
        let only = member(0, 10);
        let mut round = test_round(vec![only]);
        assert!(round.forget_unanswered(only));
        assert!(round.expected_members.is_empty());
        assert_eq!(round_action(&round, Instant::now()), RoundAction::Wait);
        let answered = member(1, 20);
        let mut round = test_round(vec![answered]);
        round.pushes.insert(answered, test_push(5));
        assert!(!round.forget_unanswered(answered), "an accepted push keeps its slot");
    }

    #[test]
    fn an_island_gone_for_a_lease_releases_only_its_unanswered_slots() {
        let lease = Duration::from_secs(5);
        let (gone, other) = (member(0, 10), member(1, 20));
        let registry = Arc::new(Mutex::new(RegistryState::default()));
        let mut open = test_round(vec![gone, other]);
        open.t = 3;
        let mut answered = test_round(vec![gone, other]);
        answered.pushes.insert(gone, test_push(5));
        let healthy = test_round(vec![other]);
        let mut rounds = vec![open, answered, healthy];
        let start = Instant::now();
        let mut absent = HashMap::from([(0, start)]);
        let early = start + Duration::from_secs(4);
        assert!(release_absent_islands(&registry, &mut rounds, &mut absent, lease, early).is_empty());
        assert_eq!(rounds[0].expected_members, vec![gone, other], "not before one lease");
        let released = release_absent_islands(&registry, &mut rounds, &mut absent, lease, start + lease);
        assert_eq!(released, vec![(0, vec![3])], "only the round it still owed");
        assert_eq!(rounds[0].expected_members, vec![other]);
        assert_eq!(rounds[1].expected_members, vec![gone, other], "an accepted push keeps its slot");
        assert_eq!(rounds[2].expected_members, vec![other], "a round without it is untouched");
        assert!(absent.is_empty());
    }

    #[test]
    fn released_slots_are_remembered_per_island_and_encoded_for_its_next_hello() {
        let (away, other) = (member(0, 10), member(1, 20));
        let registry = Arc::new(Mutex::new(RegistryState::default()));
        let start = Instant::now();
        let lease = Duration::from_secs(5);
        let mut rounds = vec![test_round(vec![away, other]), test_round(vec![away, other])];
        rounds[1].t = 8;
        rounds[1].p = 1;
        let mut absent = HashMap::from([(0, start)]);
        let mut released_slots = HashMap::new();
        for (id, steps) in release_absent_islands(&registry, &mut rounds, &mut absent, lease, start + lease) {
            note_released_slots(&mut released_slots, &rounds, id, &steps);
        }
        let slots = BTreeSet::from([(rounds[0].t, rounds[0].p as u32), (8, 1)]);
        assert_eq!(released_slots, HashMap::from([(0, slots.clone())]));

        let payload = encode_slots_released(&slots);
        assert_eq!(payload.len(), 4 + 2 * 12);
        assert_eq!(u32::from_le_bytes(payload[0..4].try_into().unwrap()), 2);
        let (first_step, first_fragment) = *slots.iter().next().unwrap();
        assert_eq!(u64::from_le_bytes(payload[4..12].try_into().unwrap()), first_step);
        assert_eq!(u32::from_le_bytes(payload[12..16].try_into().unwrap()), first_fragment);
        assert_eq!(u64::from_le_bytes(payload[16..24].try_into().unwrap()), 8);
        assert_eq!(u32::from_le_bytes(payload[24..28].try_into().unwrap()), 1);

        // Bounded: only the newest rounds go out.
        let many: BTreeSet<(u64, u32)> = (0..(MAX_SLOTS_RELEASED as u64 + 3)).map(|t| (t, 0)).collect();
        let payload = encode_slots_released(&many);
        assert_eq!(u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize, MAX_SLOTS_RELEASED);
        assert_eq!(u64::from_le_bytes(payload[4..12].try_into().unwrap()), 3);
    }

    #[test]
    fn an_island_back_before_its_lease_keeps_its_slots() {
        let lease = Duration::from_secs(5);
        let (old, other) = (member(0, 10), member(1, 20));
        let start = Instant::now();
        // Connected again, or a newer generation closing (its own disconnect re-arms the clock).
        let connected = registry_with_group(test_group(member(0, 11)));
        let closing = Arc::new(Mutex::new(RegistryState::default()));
        closing.lock().unwrap().closing.insert(member(0, 11), 1);
        for registry in [connected, closing] {
            let mut rounds = vec![test_round(vec![old, other])];
            let mut absent = HashMap::from([(0, start)]);
            assert!(release_absent_islands(&registry, &mut rounds, &mut absent, lease, start + lease).is_empty());
            assert_eq!(rounds[0].expected_members, vec![old, other]);
            assert!(absent.is_empty(), "its clock stops while a generation is around");
        }
    }

    #[test]
    fn a_leave_also_releases_an_earlier_generation_it_had_not_rebound() {
        // Generation 10 disconnected bare holding a slot; generation 11 reconnected and
        // sent LEAVE before its catch-up rebound that slot.
        let (old, leaving, other) = (member(0, 10), member(0, 11), member(1, 20));
        let mut registry = RegistryState::default();
        let mut rounds = vec![test_round(vec![old, other]), test_round(vec![leaving, other])];
        rounds[1].t = 8;
        assert_eq!(release_island_slots(&registry, &mut rounds, 0, Some(leaving)), vec![7, 8]);
        assert_eq!(rounds[0].expected_members, vec![other]);
        assert_eq!(rounds[1].expected_members, vec![other]);
        // A generation still closing may have a PUSH queued: it keeps its slot.
        registry.closing.insert(old, 1);
        let mut rounds = vec![test_round(vec![old, other])];
        assert!(release_island_slots(&registry, &mut rounds, 0, Some(leaving)).is_empty());
        assert_eq!(rounds[0].expected_members, vec![old, other]);
    }

    #[test]
    fn released_slots_are_on_the_tape_only_when_a_round_lost_one() {
        let dir = std::env::temp_dir().join(format!("yeto-slots-released-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let tape = dir.join("tape.jsonl");
        let _ = std::fs::remove_file(&tape);
        append_slots_released(Some(&tape), 2, 1, "lease", &[]);
        assert!(!tape.exists());
        append_slots_released(Some(&tape), 2, 1, "lease", &[4, 5]);
        let text = std::fs::read_to_string(&tape).unwrap();
        assert_eq!(text.lines().count(), 1);
        assert!(text.starts_with(
            "{\"kind\":\"pool_slots_released\",\"syncer_epoch\":2,\"island_id\":1,\"reason\":\"lease\",\"steps\":[4,5],\"time_unix\":"
        ), "{text}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn leased_registry(lease_s: u64) -> Registry {
        let cfg = crate::membership::MembershipConfig {
            lease: Some(Duration::from_secs(lease_s)),
            ..Default::default()
        };
        Arc::new(Mutex::new(RegistryState::new(Membership::new(cfg, 2))))
    }

    fn catch_up_sends(catch_ups: &mut CatchUps<()>) -> Vec<(u32, usize)> {
        let mut sent = Vec::new();
        while let Some(step) = catch_ups.next_step() {
            match step {
                CatchUpStep::Send(member, (), p) => sent.push((member.learner_id, p)),
                CatchUpStep::Done(_) => {}
            }
        }
        sent
    }

    #[test]
    fn catch_up_yields_one_fragment_per_step_then_its_tail() {
        let rejoined = member(1, 7);
        let mut catch_ups = CatchUps::new();
        catch_ups.enqueue(rejoined, (), 0..3, CatchUpTail::REJOIN);
        assert!(catch_ups.holds(rejoined));
        for expected in 0..3 {
            match catch_ups.next_step() {
                Some(CatchUpStep::Send(who, (), p)) => assert_eq!((who, p), (rejoined, expected)),
                _ => panic!("fragment {expected} was not the next step"),
            }
        }
        match catch_ups.next_step() {
            Some(CatchUpStep::Done(done)) => {
                assert_eq!(done.member, rejoined);
                assert_eq!(done.tail, CatchUpTail::REJOIN);
            }
            _ => panic!("finished catch-up did not yield its tail"),
        }
        assert!(catch_ups.is_empty() && !catch_ups.holds(rejoined));
    }

    #[test]
    fn catch_up_interleaves_learners_and_merges_duplicate_requests() {
        let (a, b) = (member(1, 7), member(2, 9));
        let mut catch_ups = CatchUps::new();
        catch_ups.enqueue(a, (), 0..2, CatchUpTail::REJOIN);
        catch_ups.enqueue(b, (), 0..2, CatchUpTail::REJOIN);
        // The disconnect of a's old generation asks again: no second copy.
        catch_ups.enqueue(a, (), 0..2, CatchUpTail::REBIND);
        assert_eq!(catch_up_sends(&mut catch_ups), vec![(1, 0), (2, 0), (1, 1), (2, 1)]);

        catch_ups.enqueue(a, (), 0..1, CatchUpTail::REJOIN);
        catch_ups.enqueue(a, (), 0..1, CatchUpTail::REBIND);
        let _ = catch_ups.next_step();
        match catch_ups.next_step() {
            Some(CatchUpStep::Done(done)) => {
                assert_eq!(done.tail, CatchUpTail { rejoin: true, rebind: true })
            }
            _ => panic!("merged catch-up lost its tail"),
        }
    }

    #[test]
    fn catch_up_drops_superseded_generations_and_abandons_failed_streams() {
        let (old, current) = (member(1, 7), member(2, 9));
        let mut catch_ups = CatchUps::new();
        catch_ups.enqueue(old, (), 0..4, CatchUpTail::REJOIN);
        catch_ups.enqueue(current, (), 0..4, CatchUpTail::REJOIN);
        assert_eq!(catch_ups.drop_superseded(|m| m == current), vec![old]);
        assert!(!catch_ups.holds(old));

        // A failed stream stops the sends; the tail still runs.
        catch_ups.abandon(current);
        assert!(matches!(catch_ups.next_step(), Some(CatchUpStep::Done(done)) if done.member == current));
        assert!(catch_ups.next_step().is_none());
    }

    #[test]
    fn a_blocking_checkpoint_write_does_not_expire_online_islands() {
        let directory = std::env::temp_dir().join(format!("yeto-ckpt-lease-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let checkpoint = directory.join("state.ckpt");
        let registry = leased_registry(10);
        let (online, gone) = (member(0, 10), member(1, 20));
        // `online` was heard from 5 s before the write; `gone` went silent a
        // lease and more ago, and the blocked scheduler had not expired it yet.
        let now = Instant::now();
        {
            let mut r = registry.lock().unwrap();
            r.register_group(test_group(online), now - Duration::from_secs(5)).unwrap();
            r.register_group(test_group(gone), now - Duration::from_secs(15)).unwrap();
        }
        save_checkpoint_renewing_leases(&broadcast_test_state(DTYPE_F32), &checkpoint, &registry).unwrap();
        assert!(checkpoint.exists());
        // The write is credited, not a full lease: the silent island expires
        // at once (a write every round must not keep it in the rounds) ...
        let expired = registry.lock().unwrap().expire_leases(Instant::now());
        assert_eq!(expired.into_iter().map(|(m, _)| m).collect::<Vec<_>>(), vec![gone]);
        // ... while the online one keeps the rest of its lease.
        assert!(registry.lock().unwrap().membership.is_live(online));
        let expired = registry.lock().unwrap().expire_leases(Instant::now() + Duration::from_secs(6));
        assert_eq!(expired.len(), 1);
        std::fs::remove_dir_all(&directory).unwrap();
    }

    #[tokio::test]
    async fn lease_drop_rejoin_and_stale_generation_fencing() {
        let registry = leased_registry(1);
        let (silent, alive) = (member(0, 10), member(1, 20));
        let (tx, mut rx) = mpsc::channel(4);
        let t0 = Instant::now() - Duration::from_secs(5);
        {
            let mut r = registry.lock().unwrap();
            r.register_group(test_group_with_control(silent, tx), t0).unwrap();
            r.register_group(test_group(alive), t0).unwrap();
            assert!(r.membership.renew(alive, Instant::now()));
        }
        let mut rounds = vec![test_round(vec![silent, alive])];
        let mut rates = StepRates::default();

        // Drop: the silent island's lease ran out.
        let mut released = HashMap::new();
        expire_member_leases(&registry, &mut rounds, &mut rates, &mut released).await;
        assert_eq!(rounds[0].expected_members, vec![alive]);
        // Its next generation is told the round it was released from.
        assert_eq!(released, HashMap::from([(0, BTreeSet::from([(rounds[0].t, rounds[0].p as u32)]))]));
        assert!(!is_current_member(&registry, silent));
        assert!(is_current_member(&registry, alive));
        let frame = rx.recv().await.expect("re-JOIN request");
        assert_eq!(frame.msg_type, MSG_ERROR);
        assert!(std::str::from_utf8(&frame.parts[0]).unwrap().contains("re-JOIN"));
        // Its later push no longer fits the round.
        assert_eq!(
            route_push(&mut rounds, silent, test_push(5), None, false),
            PushDisposition::UnexpectedMember
        );

        let mut r = registry.lock().unwrap();
        r.unregister(silent);
        // Stale id: the expired generation cannot come back.
        assert_eq!(
            r.register_group(test_group(silent), Instant::now()).map(|x| x.1),
            Err(RegisterError::Fenced(AdmitError::RetiredGeneration))
        );
        assert_eq!(
            r.register_group(test_group(member(2, 1)), Instant::now()).map(|x| x.1),
            Err(RegisterError::Fenced(AdmitError::OutOfRange { limit: 2 }))
        );
        // Reconnect: a new generation is a re-JOIN with a per-fragment fence.
        let back = member(0, 11);
        assert_eq!(
            r.register_group(test_group(back), Instant::now()).map(|x| x.1),
            Ok(Admission::Rejoin)
        );
        r.membership.record_catch_up(back, &[3, 5]);
        assert!(r.membership.check_push_base(back, 1, 4).is_err());
        r.membership.check_push_base(back, 1, 5).unwrap();
        assert!(r.current.get(&0) == Some(&back));
    }

    #[tokio::test]
    async fn pool_member_under_peer_recovery_has_weight_zero_until_promoted() {
        let registry = leased_registry(1);
        let recover = HelloExt { syncer_epoch: Some(0), recover: true, ..Default::default() };
        let (donor, lost) = (member(1, 20), member(0, 10));
        let t0 = Instant::now() - Duration::from_secs(5);
        {
            let mut r = registry.lock().unwrap();
            r.register_group(test_group(donor), Instant::now()).unwrap();
            // A pool slot filled by an island that asks for peer recovery:
            // admitted to the pool, kept off the round roster and donors.
            r.register_group_with(test_group(lost), t0, recover).unwrap();
            assert!(r.is_recovering(lost));
            assert!(r.membership.is_live(lost));
        }
        assert!(!is_current_member(&registry, lost));
        let candidates = recovery_candidates(&registry, &[]);
        assert_eq!(candidates.iter().map(|c| c.member).collect::<Vec<_>>(), vec![donor]);

        // Its lease runs out during the restore: it leaves the pool and the
        // recovery; the next generation asks again (re-JOIN).
        let mut rounds = vec![test_round(vec![donor])];
        let mut rates = StepRates::default();
        let mut released = HashMap::new();
        assert_eq!(expire_member_leases(&registry, &mut rounds, &mut rates, &mut released).await, vec![lost]);
        assert!(released.is_empty(), "it held no slot");
        assert_eq!(rounds[0].expected_members, vec![donor]);
        let mut r = registry.lock().unwrap();
        assert!(!r.is_recovering(lost));
        r.unregister(lost);
        let back = member(0, 11);
        assert_eq!(r.register_group_with(test_group(back), Instant::now(), recover).map(|x| x.1),
                   Ok(Admission::Rejoin));
        assert!(r.is_recovering(back) && !r.current.contains_key(&0));

        // Promoted with the versions it holds after the replay: pushes based
        // on older versions are fenced.
        assert!(r.promote_recovered(back));
        r.membership.record_catch_up(back, &[7, 8]);
        assert_eq!(r.current.get(&0), Some(&back));
        assert!(r.membership.check_push_base(back, 0, 6).is_err());
        r.membership.check_push_base(back, 0, 7).unwrap();
        assert!(!r.promote_recovered(back), "promotion happens once per generation");
    }

    #[test]
    fn membership_options_are_refused_with_a_fixed_roster() {
        let mut cfg = round_test_config(4);
        cfg.learners = 2;
        cfg.quorum = 2;
        cfg.membership.soft_deadline = Some(Duration::from_secs(5));
        assert!(validate_config(&cfg).unwrap_err().to_string().contains("non-fixed rounds"));
        cfg.max_base_lag = None;
        validate_config(&cfg).unwrap();
        cfg.membership.quorum_rule =
            crate::membership::QuorumRule::Capacity { theta: 0.5, q_min: 1 };
        assert!(validate_config(&cfg).is_err(), "θ with K=2");
        cfg.quorum = 1;
        validate_config(&cfg).unwrap();
    }

    fn fold_test_state(mode: u8) -> GlobalState {
        let layout = Layout {
            fragments: vec![crate::state::FragmentInfo {
                merge_mode: mode,
                tensor_numels: vec![5, 3, 8],
                tensor_shapes: (mode == crate::state::MERGE_ISO)
                    .then(|| vec![(5, 1), (1, 3), (2, 4)]),
            }],
        };
        let mut state = GlobalState::new(layout, 0.7, 0.9, DTYPE_F32).unwrap();
        state.init_fragment(0, (0..16).map(|i| i as f32 * 0.125).collect()).unwrap();
        state
    }

    fn fold_test_push(learner_id: u32) -> Push {
        let gradient = (0..16u32)
            .map(|i| {
                let x = (learner_id * 31 + i * 17) % 23;
                if i % 7 == 0 {
                    0.0
                } else {
                    (x as f32 - 11.0) * 0.37f32.powi((learner_id + i) as i32 % 5)
                }
            })
            .collect();
        Push {
            learner_id,
            fragment_id: 0,
            global_step: 1,
            round_attempt: 1,
            base_version: 0,
            local_step: 1,
            c_steps: 1,
            c_tokens: 1 + u64::from(learner_id),
            outer_gradient: gradient,
            tensor_scales: None,
            wire: None,
            transfer: PushTransfer::default(),
        }
    }

    fn fold_test_round(cfg: &Config, st: &GlobalState, members: &[Member], fold: bool) -> Round {
        let mut round = test_round(members.to_vec());
        round.t = 1;
        round.p = 0;
        round.base_version = 0;
        round.quorum_size = members.len();
        round.fold = if fold {
            round_fold(cfg, st, 0, members, members.len())
        } else {
            None
        };
        round
    }

    fn committed_bits(
        cfg: &Config,
        mode: u8,
        members: &[Member],
        order: &[usize],
        fold: bool,
    ) -> Vec<u32> {
        let mut st = fold_test_state(mode);
        let mut round = fold_test_round(cfg, &st, members, fold);
        assert_eq!(round.fold.is_some(), fold);
        for &index in order {
            let member = members[index];
            assert_eq!(
                route_one(&mut round, member, fold_test_push(member.learner_id)),
                PushDisposition::Accepted
            );
        }
        let merge = prepare_round_compute(cfg, &st, &mut round)
            .unwrap()
            .finish_inline()
            .unwrap();
        st.commit_merge(merge).unwrap();
        st.params[0].iter().map(|v| v.to_bits()).collect()
    }

    fn route_one(round: &mut Round, member: Member, push: Push) -> PushDisposition {
        super::route_push(std::slice::from_mut(round), member, push, None, false)
    }

    fn permutations(n: usize) -> Vec<Vec<usize>> {
        if n == 0 {
            return vec![Vec::new()];
        }
        let mut out = Vec::new();
        for rest in permutations(n - 1) {
            for at in 0..=rest.len() {
                let mut order = rest.clone();
                order.insert(at, n - 1);
                out.push(order);
            }
        }
        out
    }

    #[test]
    fn streaming_fold_commits_bit_identically_in_every_arrival_order() {
        let cfg = round_test_config(1);
        let members = [member(0, 3), member(2, 1), member(5, 9), member(7, 2)];
        for mode in [
            crate::state::MERGE_AVG,
            crate::state::MERGE_RDA,
            crate::state::MERGE_ISO,
        ] {
            let buffered = committed_bits(&cfg, mode, &members, &[3, 1, 0, 2], false);
            for order in permutations(members.len()) {
                assert_eq!(
                    committed_bits(&cfg, mode, &members, &order, true),
                    buffered,
                    "mode {mode} arrival order {order:?}"
                );
            }
        }
    }

    #[test]
    fn streaming_fold_releases_in_order_pushes_and_holds_early_ones() {
        let cfg = round_test_config(1);
        let st = fold_test_state(crate::state::MERGE_RDA);
        let members = [member(0, 1), member(1, 1), member(2, 1)];
        let mut round = fold_test_round(&cfg, &st, &members, true);
        let held = |round: &Round| -> Vec<u32> {
            let mut ids: Vec<u32> = round
                .pushes
                .iter()
                .filter(|(_, push)| !push.outer_gradient.is_empty())
                .map(|(member, _)| member.learner_id)
                .collect();
            ids.sort_unstable();
            ids
        };
        route_one(&mut round, members[2], fold_test_push(2));
        assert_eq!(held(&round), vec![2], "learner 2 waits for 0 and 1");
        route_one(&mut round, members[0], fold_test_push(0));
        assert_eq!(held(&round), vec![2], "learner 0 is folded at once");
        route_one(&mut round, members[1], fold_test_push(1));
        assert!(held(&round).is_empty(), "1 then the held 2 are folded");
        assert!(matches!(round.fold.as_ref(), Some(RoundFold::Exact(fold)) if fold.is_complete()));
    }

    #[test]
    fn streaming_fold_is_used_only_when_merge_inputs_are_fixed_at_launch() {
        let st = fold_test_state(crate::state::MERGE_AVG);
        let members = [member(0, 1), member(1, 1)];
        let cfg = round_test_config(1);
        assert!(round_fold(&cfg, &st, 0, &members, 2).is_some());
        assert!(round_fold(&cfg, &st, 0, &members, 1).is_none(), "partial quorum");
        let mut weighted = round_test_config(1);
        weighted.learner_weight = LearnerWeight::Tokens2OverSteps;
        assert!(round_fold(&weighted, &st, 0, &members, 2).is_none());
        let mut heloco = fold_test_state(crate::state::MERGE_AVG);
        heloco.delta_correction = Some(crate::merge::Heloco::default());
        assert!(round_fold(&cfg, &heloco, 0, &members, 2).is_none());
        let duplicate = [member(0, 1), member(0, 2)];
        assert!(round_fold(&cfg, &st, 0, &duplicate, 2).is_none());
        let mut leased = round_test_config(1);
        leased.membership.lease = Some(Duration::from_secs(5));
        assert!(round_fold(&leased, &st, 0, &members, 2).is_none(), "dynamic membership");
    }

    #[test]
    fn recovering_hello_stays_off_the_roster_until_promoted() {
        let mut r = RegistryState::new(Membership::default());
        let t0 = Instant::now();
        let old = Member { learner_id: 0, generation: 1 };
        let back = Member { learner_id: 0, generation: 2 };
        r.register_group(test_group(old), t0).unwrap();
        let recover = HelloExt { syncer_epoch: None, recover: true, expert_tokens: false };
        let (replaced, _) = r.register_group_with(test_group(back), t0, recover).unwrap();
        assert_eq!(replaced, Some(old), "the lost generation leaves the roster");
        assert!(r.current.is_empty() && r.is_recovering(back) && r.groups.contains_key(&back));
        assert!(!r.promote_recovered(old));
        assert!(r.promote_recovered(back));
        assert_eq!(r.current.get(&0), Some(&back));
        assert!(!r.is_recovering(back));
        // A recovering generation that disconnects is gone from both sets.
        let again = Member { learner_id: 0, generation: 3 };
        r.register_group_with(test_group(again), t0, recover).unwrap();
        r.unregister(again);
        assert!(r.current.is_empty() && !r.is_recovering(again));
    }

    #[test]
    fn hello_epoch_fence_and_membership_record_survive_restart() {
        let dir = std::env::temp_dir().join(format!("yeto-membership-record-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let checkpoint = dir.join("syncer.ckpt");
        let record = membership_record_path(&checkpoint);
        std::fs::remove_file(&record).ok();
        let mut cfg = Config { checkpoint_path: Some(checkpoint.clone()), syncer_epoch: 4, ..round_test_config(1) };
        let (membership, path) = initial_membership(&cfg, 2).unwrap();
        let mut r = RegistryState { membership_record: path, ..RegistryState::new(membership) };
        let t0 = Instant::now();
        let stale = HelloExt { syncer_epoch: Some(3), recover: false, expert_tokens: false };
        let gone = Member { learner_id: 1, generation: 9 };
        assert_eq!(
            r.register_group_with(test_group(gone), t0, stale).unwrap_err(),
            RegisterError::Fenced(AdmitError::StaleSyncerEpoch { offered: 3, current: 4 })
        );
        let current = HelloExt { syncer_epoch: Some(4), recover: false, expert_tokens: false };
        r.register_group_with(test_group(gone), t0, current).unwrap();
        r.unregister(gone);
        assert!(record.exists(), "a retirement is persisted at once");

        // Restart with a lower configured epoch: the persisted fence holds.
        cfg.syncer_epoch = 0;
        cfg.resume = true;
        let (membership, _) = initial_membership(&cfg, 2).unwrap();
        assert_eq!(membership.syncer_epoch(), 4);
        let mut r = RegistryState::new(membership);
        assert_eq!(
            r.register_group_with(test_group(gone), t0, HelloExt::default()).unwrap_err(),
            RegisterError::Fenced(AdmitError::RetiredGeneration)
        );
        // Without --resume the record is not read.
        cfg.resume = false;
        assert_eq!(initial_membership(&cfg, 2).unwrap().0.syncer_epoch(), 0);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn failed_membership_record_write_is_retried_on_the_next_event() {
        let dir = std::env::temp_dir().join(format!("yeto-membership-retry-{}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).unwrap();
        let checkpoint = dir.join("syncer.ckpt");
        let record = membership_record_path(&checkpoint);
        let mut tmp = record.as_os_str().to_owned();
        tmp.push(".tmp");
        let tmp = std::path::PathBuf::from(tmp);
        let mut cfg = Config { checkpoint_path: Some(checkpoint.clone()), syncer_epoch: 4, ..round_test_config(1) };
        let (membership, path) = initial_membership(&cfg, 2).unwrap();
        let mut r = RegistryState { membership_record: path, ..RegistryState::new(membership) };
        // Injected write failure (a full disk): the temporary cannot be created.
        std::fs::create_dir_all(&tmp).unwrap();
        let t0 = Instant::now();
        let gone = Member { learner_id: 1, generation: 9 };
        r.register_group(test_group(gone), t0).unwrap();
        r.unregister(gone);
        assert!(!record.exists(), "the injected failure blocks the write");
        // The disk recovers; the next membership event must write the
        // retirement that the failed write dropped.
        std::fs::remove_dir_all(&tmp).unwrap();
        let other = Member { learner_id: 0, generation: 1 };
        r.register_group(test_group(other), t0).unwrap();
        assert!(record.exists(), "the pending record is retried");
        cfg.resume = true;
        cfg.syncer_epoch = 0;
        let (membership, _) = initial_membership(&cfg, 2).unwrap();
        assert_eq!(membership.syncer_epoch(), 4);
        let mut back = RegistryState::new(membership);
        assert_eq!(
            back.register_group_with(test_group(gone), t0, HelloExt::default()).unwrap_err(),
            RegisterError::Fenced(AdmitError::RetiredGeneration)
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Legacy HELLO body: one AVG fragment of one 4-element tensor.
    fn test_hello_payload(member: Member) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&PROTOCOL_VERSION.to_le_bytes());
        out.extend_from_slice(&member.learner_id.to_le_bytes());
        out.extend_from_slice(&member.generation.to_le_bytes());
        out.push(crate::protocol::DTYPE_F32);
        out.extend_from_slice(&1u32.to_le_bytes());
        out.push(crate::state::MERGE_AVG);
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&4u64.to_le_bytes());
        out.extend_from_slice(&[1; 32]); // layout fingerprint
        out.extend_from_slice(&[2; 32]); // session contract
        out.extend_from_slice(&2u16.to_le_bytes()); // num_streams
        out
    }

    #[test]
    fn hello_extension_trailer_is_parsed_after_the_legacy_body() {
        let member = Member { learner_id: 0, generation: 5 };
        let legacy = test_hello_payload(member);
        let parsed = parse_hello(&legacy, 1).unwrap();
        assert_eq!(parsed.ext, HelloExt::default());
        let ext = HelloExt { syncer_epoch: Some(12), recover: true, expert_tokens: false };
        let mut extended = legacy.clone();
        extended.extend_from_slice(&ext.encode());
        let parsed = parse_hello(&extended, 1).unwrap();
        assert_eq!(parsed.ext, ext);
        assert_eq!(parsed.generation, 5);
    }

    fn streaming_cfg() -> Config {
        let mut cfg = round_test_config(1);
        cfg.weighted_fold = WeightedFoldMode::Streaming;
        cfg.learner_weight = LearnerWeight::Tokens2OverSteps;
        cfg.max_base_lag = None;
        cfg
    }

    #[test]
    fn weighted_fold_mode_selects_the_reduction_per_round() {
        let st = fold_test_state(crate::state::MERGE_RDA);
        let members = [member(0, 1), member(1, 1), member(2, 1)];
        let kind = |cfg: &Config, st: &GlobalState, members: &[Member], quorum| {
            match round_fold(cfg, st, 0, members, quorum) {
                None => "buffered",
                Some(RoundFold::Exact(_)) => "exact",
                Some(RoundFold::Streaming(_)) => "streaming",
            }
        };
        let mut cfg = round_test_config(1);
        cfg.weighted_fold = WeightedFoldMode::Streaming;
        assert_eq!(kind(&cfg, &st, &members, 3), "exact");
        assert_eq!(kind(&cfg, &st, &members, 1), "streaming");
        assert_eq!(kind(&cfg, &st, &[member(0, 1), member(0, 2)], 2), "streaming");
        let weighted = streaming_cfg();
        assert_eq!(kind(&weighted, &st, &members, 3), "streaming");
        let mut heloco = fold_test_state(crate::state::MERGE_RDA);
        heloco.delta_correction = Some(crate::merge::Heloco::default());
        assert_eq!(kind(&weighted, &heloco, &members, 1), "buffered");
        let mut control = streaming_cfg();
        control.weighted_fold = WeightedFoldMode::Buffered;
        assert_eq!(kind(&control, &st, &members, 1), "buffered");
    }

    fn committed_params(cfg: &Config, mode: u8, members: &[Member], arrivals: &[usize]) -> Vec<f32> {
        let mut st = fold_test_state(mode);
        let mut round = test_round(members.to_vec());
        round.t = 1;
        round.p = 0;
        round.base_version = 0;
        round.quorum_size = 1;
        round.fold = round_fold(cfg, &st, 0, members, 1);
        for &index in arrivals {
            let member = members[index];
            let mut push = fold_test_push(member.learner_id);
            push.c_steps = 1 + member.learner_id % 3;
            assert_eq!(
                super::route_push(std::slice::from_mut(&mut round), member, push, None, false),
                PushDisposition::Accepted
            );
            if matches!(round.fold, Some(RoundFold::Streaming(_))) {
                // The streaming fold releases every push on arrival.
                assert!(round.pushes.values().all(|push| push.outer_gradient.is_empty()));
            }
        }
        let merge = prepare_round_compute(cfg, &st, &mut round)
            .unwrap()
            .finish_inline()
            .unwrap();
        st.commit_merge(merge).unwrap();
        st.params[0].to_vec()
    }

    #[test]
    fn stale_base_rejection_releases_the_slot_of_a_streaming_fold_round() {
        // Async carry needs a streaming fold, and that is where stale bases
        // happen: the refused island must not hold the round until timeout.
        let cfg = streaming_cfg();
        let mut st = fold_test_state(crate::state::MERGE_AVG);
        st.versions[0] = 15;
        let (fast, slow) = (member(0, 10), member(1, 20));
        let mut round = test_round(vec![fast, slow]);
        round.t = 1;
        round.p = 0;
        round.base_version = 15;
        round.quorum_size = 2;
        round.quorum_deadline = Instant::now() + Duration::from_secs(3600);
        round.fold = round_fold(&cfg, &st, 0, &[fast, slow], 2);
        assert!(matches!(round.fold, Some(RoundFold::Streaming(_))));
        let mut rounds = vec![round];
        let push = |learner, base| Push { base_version: base, ..fold_test_push(learner) };
        assert_eq!(route_push(&mut rounds, fast, push(0, 15), Some(8), false), PushDisposition::Accepted);
        assert_eq!(route_push(&mut rounds, slow, push(1, 6), Some(8), false), PushDisposition::StaleBase);
        assert_eq!(rounds[0].expected_members, vec![fast]);
        assert_eq!(round_action(&rounds[0], Instant::now()), RoundAction::Complete);
        prepare_round_compute(&cfg, &st, &mut rounds[0]).unwrap().finish_inline().unwrap();
    }

    #[test]
    fn stale_base_rejection_keeps_the_slot_of_an_exact_fold_round() {
        let mut cfg = round_test_config(1);
        cfg.weighted_fold = WeightedFoldMode::Streaming;
        let st = fold_test_state(crate::state::MERGE_AVG);
        let (fast, slow) = (member(0, 10), member(1, 20));
        let mut round = test_round(vec![fast, slow]);
        round.t = 1;
        round.p = 0;
        round.base_version = 15;
        round.quorum_size = 2;
        round.fold = round_fold(&cfg, &st, 0, &[fast, slow], 2);
        assert!(matches!(round.fold, Some(RoundFold::Exact(_))));
        let mut rounds = vec![round];
        let push = |learner, base| Push { base_version: base, ..fold_test_push(learner) };
        assert_eq!(route_push(&mut rounds, slow, push(1, 6), Some(8), false), PushDisposition::StaleBase);
        assert_eq!(rounds[0].expected_members, vec![fast, slow]);
    }

    #[test]
    fn streaming_partial_quorum_round_commits_within_rounding_of_buffered() {
        let streaming = streaming_cfg();
        let mut buffered_cfg = streaming_cfg();
        buffered_cfg.weighted_fold = WeightedFoldMode::Buffered;
        let members = [member(0, 3), member(2, 1), member(5, 9), member(7, 2)];
        for mode in [
            crate::state::MERGE_AVG,
            crate::state::MERGE_RDA,
            crate::state::MERGE_ISO,
        ] {
            // Quorum 1 of 4: any subset may close the round.
            for subset in [vec![2], vec![0, 3], vec![3, 1, 2], vec![0, 1, 2, 3]] {
                let buffered = committed_params(&buffered_cfg, mode, &members, &subset);
                let scale = buffered.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let first = committed_params(&streaming, mode, &members, &subset);
                let mut sorted = subset.clone();
                sorted.sort_unstable();
                for order in permutations(subset.len()) {
                    let arrivals: Vec<usize> = order.iter().map(|&i| subset[i]).collect();
                    let out = committed_params(&streaming, mode, &members, &arrivals);
                    let err = out
                        .iter()
                        .zip(&buffered)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        err <= 32.0 * f32::EPSILON * scale,
                        "mode {mode} arrivals {arrivals:?}: error {err:e}, scale {scale:e}"
                    );
                    if arrivals == subset {
                        assert_eq!(out, first, "same arrival order must repeat exactly");
                    }
                }
            }
        }
    }
}
