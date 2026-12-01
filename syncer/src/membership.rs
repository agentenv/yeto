//! Dynamic island membership of the fragment-round server.
//!
//! Leases, heartbeats, re-JOIN with catch-up, fencing, capacity quorum θ,
//! soft deadline, carry discount and the final grace window live next to
//! the fragment-round server in `server.rs`, so one syncer has both the fragment-round data plane (fragments, K +
//! adaptive grace, tokens²/steps weights, RDA) and dynamic membership.
//!
//! The module is a pure state machine: it never touches sockets or tensors,
//! and every clock reading is passed in. The server keeps one [`Membership`]
//! inside its connection registry, so HELLO admission and fencing happen
//! under the same lock that registers a connection.
//!
//! Every option defaults to the existing behavior:
//! - quorum is the learner count K (`QuorumRule::Count`);
//! - no lease (a member leaves only when its connection closes);
//! - no soft deadline (a round below quorum restarts at the quorum timeout);
//! - no carry discount (γ = 1);
//! - no syncer-epoch fence (a HELLO without an epoch is always admitted).
//!
//! Concepts:
//! - A *member* is one logical island (`learner_id`) bound to one connection
//!   `generation`. A reconnect is a new generation of the same island.
//! - A *retired* generation can never be admitted again (fencing of stale
//!   connection ids, e.g. a delayed HELLO of a superseded process).
//! - A lease *expiry* removes the island from the pool. Its next HELLO is a
//!   re-JOIN: the island gets the current parameters (catch-up), and a push
//!   for fragment p whose base version predates that catch-up is fenced, per
//!   fragment, because it was computed against parameters from before the
//!   island was declared gone.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::time::{Duration, Instant};

use anyhow::{ensure, Result};

/// Most halvings the soft lag window may apply at its ceiling.
pub const MAX_STALE_LAG_HALVINGS: f64 = 1000.0;

/// One connection generation of one logical island.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Member {
    pub learner_id: u32,
    pub generation: u64,
}

/// Start of the refusal text for a stale syncer epoch; the Python client
/// maps it to a non-retried session rejection (`yeto/protocol.py`).
pub const SYNCER_EPOCH_FENCE_PREFIX: &str = "fenced: syncer_epoch";

/// Magic and version of the persisted membership record.
const PERSIST_MAGIC: &[u8; 4] = b"YMB1";

/// Retired generations remembered per island. Generations are random 64-bit
/// values, so this only has to cover realistic reconnect storms.
const RETIRED_PER_ISLAND: usize = 1024;

/// How a fragment round decides that enough islands have answered.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum QuorumRule {
    /// Count quorum: at least K answering islands (`--quorum`).
    #[default]
    Count,
    /// Elastic capacity quorum: the answering islands hold at least θ of the
    /// capacity of the islands the round expects, and at least `q_min`
    /// islands answered.
    Capacity { theta: f64, q_min: u32 },
}

#[derive(Clone, Debug, PartialEq)]
pub struct MembershipConfig {
    pub quorum_rule: QuorumRule,
    /// Remove an island that sent nothing (HEARTBEAT, PUSH, INIT) for this
    /// long. None: an island leaves only when its connection closes.
    pub lease: Option<Duration>,
    /// Upper bound on one round's wait: once it passes, the round merges
    /// whatever arrived (at least `soft_min_arrivals()`), even below quorum.
    /// The adaptive grace window is clamped to it. None: off.
    pub soft_deadline: Option<Duration>,
    /// Weight multiplier γ^lag for a push whose base version lags the
    /// round's fragment version by `lag`. 1 = no discount.
    pub carry_gamma: f64,
    /// Relative capacity per island id for `QuorumRule::Capacity`; islands
    /// not listed have capacity 1.
    pub capacities: BTreeMap<u32, f64>,
    /// Admit island ids in `0..max_learners` (scale-up past the initial
    /// roster). None: only `0..learners`.
    pub max_learners: Option<u32>,
    /// After the last step, wait at most this long for the islands still
    /// connected to acknowledge the final cut, then finish without the
    /// missing ones. None: every island at the final cut must acknowledge.
    pub final_grace: Option<Duration>,
    /// Continuous lag discount past `--max-base-lag` (A29, off by default).
    /// None: a push lagging more than `--max-base-lag` is refused
    /// (`carry_lag_exceeded`), the existing behavior.
    pub stale_lag: Option<StaleLag>,
}

/// Soft lag window: a push whose base lags by `from < lag <= ceiling`
/// fragment versions is admitted instead of refused, with its merge weight
/// further multiplied by `0.5^((lag - from) / half_life)`. `from` is the
/// syncer's `--max-base-lag`; past `ceiling` the push is refused as before.
/// A slow island in a pool then contributes a decaying share instead of
/// nothing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StaleLag {
    pub from: u64,
    pub ceiling: u64,
    pub half_life: f64,
}

impl Default for MembershipConfig {
    fn default() -> Self {
        Self {
            quorum_rule: QuorumRule::Count,
            lease: None,
            soft_deadline: None,
            carry_gamma: 1.0,
            capacities: BTreeMap::new(),
            max_learners: None,
            final_grace: None,
            stale_lag: None,
        }
    }
}

impl MembershipConfig {
    /// True when every option keeps the pre-membership server behavior.
    pub fn is_static(&self) -> bool {
        *self == Self::default()
    }

    /// Exclusive upper bound on admitted island ids.
    pub fn id_limit(&self, learners: u32) -> u32 {
        self.max_learners.unwrap_or(learners)
    }

    /// Fewest arrivals a soft-deadline merge accepts.
    pub fn soft_min_arrivals(&self) -> usize {
        match self.quorum_rule {
            QuorumRule::Count => 1,
            QuorumRule::Capacity { q_min, .. } => q_min.max(1) as usize,
        }
    }

    /// Fewest connected islands needed to (re)launch a round.
    pub fn min_launch_members(&self, quorum: u32) -> usize {
        match self.quorum_rule {
            QuorumRule::Count => quorum as usize,
            QuorumRule::Capacity { q_min, .. } => q_min.max(1) as usize,
        }
    }

    pub fn capacity(&self, learner_id: u32) -> f64 {
        self.capacities.get(&learner_id).copied().unwrap_or(1.0)
    }

    /// One-line description of the soft lag window for the startup log
    /// ("off" when unset), so a resume that drops or adds the flags shows.
    pub fn stale_lag_summary(&self) -> String {
        match self.stale_lag {
            Some(s) => format!("ceiling={} half_life={} from={}", s.ceiling, s.half_life, s.from),
            None => "off".to_string(),
        }
    }

    /// Merge-weight multiplier for a push `lag` fragment versions behind.
    /// Exactly 1.0 when γ = 1, so the default merge is bit-identical.
    pub fn carry_discount(&self, lag: u64) -> f64 {
        let soft = match self.stale_lag {
            Some(stale) if lag > stale.from => 0.5f64.powf((lag - stale.from) as f64 / stale.half_life),
            _ => 1.0,
        };
        if self.carry_gamma == 1.0 || lag == 0 {
            return soft;
        }
        self.carry_gamma.powi(lag.min(i32::MAX as u64) as i32) * soft
    }

    /// Largest admitted base lag: the soft window's ceiling when on,
    /// otherwise `max_base_lag` unchanged.
    pub fn admit_lag(&self, max_base_lag: Option<u64>) -> Option<u64> {
        match self.stale_lag {
            Some(stale) => Some(stale.ceiling),
            None => max_base_lag,
        }
    }

    pub fn validate(&self, learners: u32, quorum: u32) -> Result<()> {
        if let QuorumRule::Capacity { theta, q_min } = self.quorum_rule {
            ensure!(theta > 0.0 && theta <= 1.0, "--quorum-theta must be in (0, 1], got {theta}");
            ensure!(q_min >= 1, "--q-min must be >= 1");
            ensure!(quorum == 1, "--quorum-theta replaces --quorum; leave --quorum at 1");
        }
        if let Some(lease) = self.lease {
            ensure!(!lease.is_zero(), "--island-lease-s must be positive");
        }
        if let Some(soft) = self.soft_deadline {
            ensure!(!soft.is_zero(), "--soft-deadline-s must be positive");
        }
        ensure!(
            (0.0..=1.0).contains(&self.carry_gamma) && self.carry_gamma > 0.0,
            "--carry-gamma must be in (0, 1], got {}",
            self.carry_gamma
        );
        for (&id, &cap) in &self.capacities {
            ensure!(cap.is_finite() && cap > 0.0, "island {id} capacity must be > 0, got {cap}");
            ensure!(id < self.id_limit(learners), "island capacity id {id} is outside 0..{}", self.id_limit(learners));
        }
        if let Some(max) = self.max_learners {
            ensure!(max >= learners, "--max-learners must be >= --learners");
        }
        if let Some(stale) = self.stale_lag {
            ensure!(stale.from > 0, "--stale-lag-ceiling needs a positive --max-base-lag");
            ensure!(
                stale.ceiling > stale.from,
                "--stale-lag-ceiling {} must exceed --max-base-lag {}",
                stale.ceiling,
                stale.from
            );
            ensure!(
                stale.half_life.is_finite() && stale.half_life > 0.0,
                "--stale-lag-half-life must be > 0, got {}",
                stale.half_life
            );
            // 0.5^1000 is still a normal f64; past ~1074 halvings the weight
            // underflows to 0 and a round of only such pushes merges nothing.
            let halvings = (stale.ceiling - stale.from) as f64 / stale.half_life;
            ensure!(
                halvings <= MAX_STALE_LAG_HALVINGS,
                "--stale-lag-half-life {} is too short for --stale-lag-ceiling {} over --max-base-lag {}: \
                 {halvings} halvings would underflow the merge weight (at most {MAX_STALE_LAG_HALVINGS})",
                stale.half_life,
                stale.ceiling,
                stale.from
            );
        }
        Ok(())
    }

    /// Snapshot of the quorum rule for one round; None keeps the K count.
    pub fn round_quorum(&self) -> Option<CapacityQuorum> {
        match self.quorum_rule {
            QuorumRule::Count => None,
            QuorumRule::Capacity { theta, q_min } => Some(CapacityQuorum {
                theta,
                q_min: q_min.max(1) as usize,
                capacities: self.capacities.clone(),
            }),
        }
    }
}

/// Capacity quorum frozen into one round at launch. The expected set may
/// still shrink (lease expiry), so θ applies to the islands still expected.
#[derive(Clone, Debug, PartialEq)]
pub struct CapacityQuorum {
    pub theta: f64,
    pub q_min: usize,
    capacities: BTreeMap<u32, f64>,
}

impl CapacityQuorum {
    fn capacity(&self, learner_id: u32) -> f64 {
        self.capacities.get(&learner_id).copied().unwrap_or(1.0)
    }

    /// (arrived capacity, expected capacity).
    pub fn capacity_arrived<'a>(
        &self,
        expected: &[Member],
        arrived: impl IntoIterator<Item = &'a Member>,
    ) -> (f64, f64) {
        let total = expected.iter().map(|m| self.capacity(m.learner_id)).sum();
        let arrived = arrived.into_iter().map(|m| self.capacity(m.learner_id)).sum();
        (arrived, total)
    }

    pub fn reached<'a>(
        &self,
        expected: &[Member],
        arrived: impl IntoIterator<Item = &'a Member>,
    ) -> bool {
        let arrived: Vec<&Member> = arrived.into_iter().collect();
        if arrived.len() < self.q_min {
            return false;
        }
        let (cap_arrived, cap_total) = self.capacity_arrived(expected, arrived);
        cap_total > 0.0 && cap_arrived >= self.theta * cap_total
    }
}

/// Why a HELLO was refused before registration.
#[derive(Debug, Eq, PartialEq)]
pub enum AdmitError {
    /// This generation was superseded, disconnected, or expired before.
    RetiredGeneration,
    OutOfRange { limit: u32 },
    /// The HELLO names an older syncer incarnation than this one.
    StaleSyncerEpoch { offered: u64, current: u64 },
}

impl std::fmt::Display for AdmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AdmitError::RetiredGeneration => write!(f, "connection generation is retired (fenced)"),
            AdmitError::OutOfRange { limit } => write!(f, "learner id is outside 0..{limit}"),
            AdmitError::StaleSyncerEpoch { offered, current } => {
                write!(f, "{SYNCER_EPOCH_FENCE_PREFIX} {offered} < {current}")
            }
        }
    }
}

#[derive(Debug, Eq, PartialEq)]
pub enum Admission {
    /// First generation of this island, or a reconnect while it was a member.
    Join { replaced: Option<u64> },
    /// The island's previous generation expired: a re-JOIN with catch-up.
    Rejoin,
}

#[derive(Debug)]
struct LiveMember {
    generation: u64,
    last_seen: Instant,
    /// Re-JOIN after expiry and catch-up not yet recorded.
    awaiting_catch_up: bool,
    /// Per-fragment versions the island was caught up to on re-JOIN; a push
    /// whose base is older is fenced.
    catch_up_floor: Option<Vec<u64>>,
}

#[derive(Debug)]
pub struct Membership {
    cfg: MembershipConfig,
    id_limit: u32,
    live: BTreeMap<u32, LiveMember>,
    retired: HashMap<u32, (VecDeque<u64>, HashSet<u64>)>,
    /// Islands whose last generation expired (their next HELLO is a re-JOIN).
    expired: HashSet<u32>,
    /// Bumped on every join, leave, and expiry.
    pub epoch: u64,
    /// Fencing token of this syncer incarnation. A HELLO that carries a
    /// lower epoch is refused; a HELLO without one is admitted.
    syncer_epoch: u64,
    /// The persisted part (syncer epoch, retired generations) changed since
    /// the last `take_dirty`.
    dirty: bool,
}

impl Default for Membership {
    fn default() -> Self {
        Self::new(MembershipConfig::default(), u32::MAX)
    }
}

impl Membership {
    pub fn new(cfg: MembershipConfig, id_limit: u32) -> Self {
        Self {
            cfg,
            id_limit,
            live: BTreeMap::new(),
            retired: HashMap::new(),
            expired: HashSet::new(),
            epoch: 0,
            syncer_epoch: 0,
            dirty: false,
        }
    }

    pub fn syncer_epoch(&self) -> u64 {
        self.syncer_epoch
    }

    /// Raise the syncer epoch (never lowers it: a restart launched with an
    /// older epoch keeps the persisted fence).
    pub fn raise_syncer_epoch(&mut self, epoch: u64) {
        if epoch > self.syncer_epoch {
            self.syncer_epoch = epoch;
            self.dirty = true;
        }
    }

    /// Fence a HELLO against this syncer incarnation. `None` (a client that
    /// does not send an epoch) always passes.
    pub fn check_syncer_epoch(&self, offered: Option<u64>) -> std::result::Result<(), AdmitError> {
        match offered {
            Some(offered) if offered < self.syncer_epoch => {
                Err(AdmitError::StaleSyncerEpoch { offered, current: self.syncer_epoch })
            }
            _ => Ok(()),
        }
    }

    /// True once after the persisted part changed.
    pub fn take_dirty(&mut self) -> bool {
        std::mem::take(&mut self.dirty)
    }

    /// Keep the persisted part pending after a failed write, so the next
    /// `take_dirty` retries it.
    pub fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    /// Persisted record: magic | syncer_epoch u64 | islands u32 |
    /// per island (id u32 | count u32 | count x generation u64, oldest first).
    /// Islands are written in id order so equal state gives equal bytes.
    pub fn encode_persisted(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(PERSIST_MAGIC);
        out.extend_from_slice(&self.syncer_epoch.to_le_bytes());
        let ids: BTreeMap<u32, &VecDeque<u64>> = self.retired.iter().map(|(&id, (order, _))| (id, order)).collect();
        out.extend_from_slice(&(ids.len() as u32).to_le_bytes());
        for (id, order) in ids {
            out.extend_from_slice(&id.to_le_bytes());
            out.extend_from_slice(&(order.len() as u32).to_le_bytes());
            for generation in order {
                out.extend_from_slice(&generation.to_le_bytes());
            }
        }
        out
    }

    /// Restore a record written by `encode_persisted` into this (fresh)
    /// membership: the syncer epoch is raised to the persisted one and every
    /// persisted generation is retired again. Parsed fully before any state
    /// changes.
    pub fn restore_persisted(&mut self, bytes: &[u8]) -> Result<()> {
        fn take<'a>(bytes: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
            ensure!(bytes.len() >= n, "membership record is truncated");
            let (head, tail) = bytes.split_at(n);
            *bytes = tail;
            Ok(head)
        }
        let mut r = bytes;
        ensure!(take(&mut r, 4)? == PERSIST_MAGIC, "membership record has a bad magic");
        let epoch = u64::from_le_bytes(take(&mut r, 8)?.try_into()?);
        let islands = u32::from_le_bytes(take(&mut r, 4)?.try_into()?);
        let mut retired = Vec::new();
        for _ in 0..islands {
            let id = u32::from_le_bytes(take(&mut r, 4)?.try_into()?);
            let count = u32::from_le_bytes(take(&mut r, 4)?.try_into()?) as usize;
            ensure!(count <= RETIRED_PER_ISLAND, "membership record retires {count} generations of island {id}");
            for _ in 0..count {
                retired.push(Member { learner_id: id, generation: u64::from_le_bytes(take(&mut r, 8)?.try_into()?) });
            }
        }
        ensure!(r.is_empty(), "membership record has {} trailing bytes", r.len());
        self.raise_syncer_epoch(epoch);
        for member in retired {
            self.retire(member);
        }
        Ok(())
    }

    pub fn config(&self) -> &MembershipConfig {
        &self.cfg
    }

    pub fn is_live(&self, member: Member) -> bool {
        self.live.get(&member.learner_id).is_some_and(|m| m.generation == member.generation)
    }

    pub fn is_retired(&self, member: Member) -> bool {
        self.retired.get(&member.learner_id).is_some_and(|(_, set)| set.contains(&member.generation))
    }

    fn retire(&mut self, member: Member) {
        let (order, set) = self.retired.entry(member.learner_id).or_default();
        if set.insert(member.generation) {
            self.dirty = true;
            order.push_back(member.generation);
            while order.len() > RETIRED_PER_ISLAND {
                if let Some(old) = order.pop_front() {
                    set.remove(&old);
                }
            }
        }
    }

    /// Admit a HELLO. Fails without changing state when the id is out of
    /// range or the generation is retired. A live older generation of the
    /// same island is superseded (and retired).
    pub fn admit(&mut self, member: Member, now: Instant) -> std::result::Result<Admission, AdmitError> {
        if member.learner_id >= self.id_limit {
            return Err(AdmitError::OutOfRange { limit: self.id_limit });
        }
        if self.is_retired(member) || self.is_live(member) {
            return Err(AdmitError::RetiredGeneration);
        }
        let rejoin = self.expired.remove(&member.learner_id);
        let previous = self.live.insert(
            member.learner_id,
            LiveMember { generation: member.generation, last_seen: now, awaiting_catch_up: rejoin, catch_up_floor: None },
        );
        let replaced = previous.map(|p| p.generation);
        if let Some(generation) = replaced {
            self.retire(Member { learner_id: member.learner_id, generation });
        }
        self.epoch += 1;
        Ok(if rejoin { Admission::Rejoin } else { Admission::Join { replaced } })
    }

    /// Record the per-fragment versions a re-joined island was caught up to.
    /// No-op for ordinary joins and reconnects.
    pub fn record_catch_up(&mut self, member: Member, versions: &[u64]) {
        if let Some(m) = self.live.get_mut(&member.learner_id) {
            if m.generation == member.generation && m.awaiting_catch_up {
                m.awaiting_catch_up = false;
                m.catch_up_floor = Some(versions.to_vec());
            }
        }
    }

    /// Lease renewal on any traffic from the live generation.
    pub fn renew(&mut self, member: Member, now: Instant) -> bool {
        match self.live.get_mut(&member.learner_id) {
            Some(m) if m.generation == member.generation => {
                m.last_seen = now;
                true
            }
            _ => false,
        }
    }

    /// Restart every live member's lease at `now`. For a pause in which
    /// the syncer itself could not read traffic (e.g. a blocking checkpoint
    /// resume): heartbeats queued meanwhile must not count as silence.
    pub fn renew_all(&mut self, now: Instant) {
        for m in self.live.values_mut() {
            m.last_seen = now;
        }
    }

    /// Credit every live member's lease with a pause of the syncer itself
    /// (`paused_since` to `now`, e.g. a blocking checkpoint write): traffic
    /// queued meanwhile must not count as silence, but the silence a member
    /// had before the pause still counts. Unlike [`Membership::renew_all`],
    /// an island already gone before the pause still expires one lease after
    /// it was last heard from (plus the pause), even when the pauses recur
    /// faster than the lease (a checkpoint every round).
    pub fn credit_pause(&mut self, paused_since: Instant, now: Instant) {
        let pause = now.saturating_duration_since(paused_since);
        for m in self.live.values_mut() {
            m.last_seen = (m.last_seen + pause).min(now);
        }
    }

    /// Live islands as `(id, capacity, lease remaining)`, in id order; the
    /// lease is None without one.
    pub fn live_status(&self, now: Instant) -> Vec<(u32, f64, Option<Duration>)> {
        self.live
            .iter()
            .map(|(&id, m)| {
                let remaining = self.cfg.lease.map(|lease| lease.saturating_sub(now.saturating_duration_since(m.last_seen)));
                (id, self.cfg.capacity(id), remaining)
            })
            .collect()
    }

    /// The connection of `member` closed. Its generation is retired; the
    /// island stays eligible for a plain reconnect (not a re-JOIN).
    pub fn depart(&mut self, member: Member) {
        if self.is_live(member) {
            self.live.remove(&member.learner_id);
            self.epoch += 1;
        }
        self.retire(member);
    }

    /// Remove every member whose lease ran out (at `next_expiry` or later,
    /// so a scheduler woken at that instant makes progress); returns them
    /// in id order.
    pub fn expire(&mut self, now: Instant) -> Vec<Member> {
        let Some(lease) = self.cfg.lease else { return Vec::new() };
        let gone: Vec<Member> = self
            .live
            .iter()
            .filter(|(_, m)| now.saturating_duration_since(m.last_seen) >= lease)
            .map(|(&learner_id, m)| Member { learner_id, generation: m.generation })
            .collect();
        for member in &gone {
            self.live.remove(&member.learner_id);
            self.expired.insert(member.learner_id);
            self.retire(*member);
            self.epoch += 1;
        }
        gone
    }

    /// Earliest instant at which some lease can expire.
    pub fn next_expiry(&self) -> Option<Instant> {
        let lease = self.cfg.lease?;
        self.live.values().map(|m| m.last_seen + lease).min()
    }

    /// Per-fragment fence for a push from a re-joined island: its base must
    /// not predate the versions it was caught up to. Pushes from any other
    /// generation pass here; rounds check who they expect.
    pub fn check_push_base(&self, member: Member, fragment: usize, base_version: u64) -> Result<()> {
        let Some(m) = self.live.get(&member.learner_id).filter(|m| m.generation == member.generation) else {
            return Ok(());
        };
        if let Some(floor) = m.catch_up_floor.as_ref().and_then(|f| f.get(fragment)) {
            ensure!(
                base_version >= *floor,
                "fragment {fragment} base version {base_version} predates the re-JOIN catch-up version {floor}"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(learner_id: u32, generation: u64) -> Member {
        Member { learner_id, generation }
    }

    fn leased(secs: u64) -> Membership {
        Membership::new(MembershipConfig { lease: Some(Duration::from_secs(secs)), ..Default::default() }, 4)
    }

    #[test]
    fn default_config_is_static_and_neutral() {
        let cfg = MembershipConfig::default();
        assert!(cfg.is_static());
        assert_eq!(cfg.carry_discount(5), 1.0);
        assert_eq!(cfg.min_launch_members(3), 3);
        assert_eq!(cfg.soft_min_arrivals(), 1);
        assert!(cfg.round_quorum().is_none());
        assert!(Membership::default().expire(Instant::now() + Duration::from_secs(1 << 30)).is_empty());
    }

    #[test]
    fn drop_by_lease_expiry_removes_only_the_silent_member() {
        let t0 = Instant::now();
        let mut ms = leased(10);
        ms.admit(m(0, 11), t0).unwrap();
        ms.admit(m(1, 21), t0).unwrap();
        assert!(ms.renew(m(1, 21), t0 + Duration::from_secs(8)));
        assert_eq!(ms.next_expiry(), Some(t0 + Duration::from_secs(10)));
        assert!(ms.expire(t0 + Duration::from_secs(9)).is_empty());
        assert_eq!(ms.expire(t0 + Duration::from_secs(10)), vec![m(0, 11)]);
        assert!(!ms.is_live(m(0, 11)) && ms.is_live(m(1, 21)));
        assert!(!ms.renew(m(0, 11), t0 + Duration::from_secs(12)), "expired generation cannot renew");
    }

    #[test]
    fn renew_all_restarts_every_live_lease_after_a_syncer_pause() {
        let t0 = Instant::now();
        let mut ms = leased(10);
        ms.admit(m(0, 11), t0).unwrap();
        ms.admit(m(1, 21), t0).unwrap();
        // The syncer was blocked (checkpoint resume) past the lease.
        let resumed = t0 + Duration::from_secs(240);
        ms.renew_all(resumed);
        assert!(ms.expire(resumed + Duration::from_secs(2)).is_empty());
        assert_eq!(ms.next_expiry(), Some(resumed + Duration::from_secs(10)));
        // A member that stays silent after the pause still expires.
        assert_eq!(ms.expire(resumed + Duration::from_secs(10)).len(), 2);
    }

    #[test]
    fn credit_pause_keeps_the_silence_before_the_pause() {
        let t0 = Instant::now();
        let mut ms = leased(150);
        ms.admit(m(0, 11), t0).unwrap();
        ms.admit(m(1, 21), t0).unwrap();
        // Island 1 goes silent at t0; island 0 is heard from until the
        // syncer blocks in a 240 s checkpoint write at t0 + 100 s.
        let paused = t0 + Duration::from_secs(100);
        assert!(ms.renew(m(0, 11), paused));
        let resumed = paused + Duration::from_secs(240);
        ms.credit_pause(paused, resumed);
        // Neither expires right after the write: both get the pause credited.
        assert!(ms.expire(resumed).is_empty());
        // Island 1 had 100 s of silence before the write: 50 s are left.
        assert_eq!(ms.expire(resumed + Duration::from_secs(50)), vec![m(1, 21)]);
        // Island 0 keeps its whole lease.
        assert!(ms.expire(resumed + Duration::from_secs(149)).is_empty());
        assert_eq!(ms.expire(resumed + Duration::from_secs(150)), vec![m(0, 11)]);
    }

    #[test]
    fn recurring_pauses_do_not_keep_a_silent_island_alive() {
        // A checkpoint write every round: 240 s writes, 60 s apart. With a
        // full renewal after each write a silent island never expired.
        let t0 = Instant::now();
        let mut ms = leased(150);
        ms.admit(m(1, 21), t0).unwrap();
        let mut now = t0;
        let mut expired = Vec::new();
        for _ in 0..4 {
            now += Duration::from_secs(60);
            expired.extend(ms.expire(now));
            let paused = now;
            now += Duration::from_secs(240);
            ms.credit_pause(paused, now);
            expired.extend(ms.expire(now));
        }
        assert_eq!(expired, vec![m(1, 21)]);
    }

    #[test]
    fn reconnect_after_expiry_is_a_rejoin_with_per_fragment_fence() {
        let t0 = Instant::now();
        let mut ms = leased(5);
        assert_eq!(ms.admit(m(0, 1), t0), Ok(Admission::Join { replaced: None }));
        ms.check_push_base(m(0, 1), 0, 0).unwrap();
        ms.expire(t0 + Duration::from_secs(6));
        assert_eq!(ms.admit(m(0, 2), t0 + Duration::from_secs(7)), Ok(Admission::Rejoin));
        // Catch-up to fragment versions [4, 7]: older bases are fenced per fragment.
        ms.record_catch_up(m(0, 2), &[4, 7]);
        assert!(ms.check_push_base(m(0, 2), 0, 3).is_err());
        ms.check_push_base(m(0, 2), 0, 4).unwrap();
        assert!(ms.check_push_base(m(0, 2), 1, 6).is_err());
        ms.check_push_base(m(0, 2), 1, 7).unwrap();
        // The catch-up floor is recorded once, for the re-JOIN only.
        ms.record_catch_up(m(0, 2), &[100, 100]);
        ms.check_push_base(m(0, 2), 0, 4).unwrap();
    }

    #[test]
    fn plain_reconnect_supersedes_without_fence() {
        let t0 = Instant::now();
        let mut ms = leased(5);
        ms.admit(m(0, 1), t0).unwrap();
        assert_eq!(ms.admit(m(0, 2), t0), Ok(Admission::Join { replaced: Some(1) }));
        ms.record_catch_up(m(0, 2), &[9]);
        ms.check_push_base(m(0, 2), 0, 0).unwrap();
        // A superseded generation may still answer a round that captured it.
        ms.check_push_base(m(0, 1), 0, 0).unwrap();
    }

    #[test]
    fn stale_generation_ids_are_rejected() {
        let t0 = Instant::now();
        let mut ms = leased(5);
        ms.admit(m(0, 1), t0).unwrap();
        assert_eq!(ms.admit(m(0, 1), t0), Err(AdmitError::RetiredGeneration), "live duplicate");
        ms.admit(m(0, 2), t0).unwrap();
        let epoch = ms.epoch;
        assert_eq!(ms.admit(m(0, 1), t0), Err(AdmitError::RetiredGeneration), "superseded");
        assert_eq!(ms.epoch, epoch, "a refused HELLO changes nothing");
        assert!(ms.is_live(m(0, 2)));
        ms.depart(m(0, 2));
        assert_eq!(ms.admit(m(0, 2), t0), Err(AdmitError::RetiredGeneration), "disconnected");
        ms.admit(m(0, 3), t0).unwrap();
        ms.expire(t0 + Duration::from_secs(6));
        assert_eq!(ms.admit(m(0, 3), t0), Err(AdmitError::RetiredGeneration), "expired");
        assert_eq!(ms.admit(m(4, 9), t0), Err(AdmitError::OutOfRange { limit: 4 }));
    }

    #[test]
    fn retired_set_is_bounded_per_island() {
        let mut ms = Membership::default();
        for g in 1..=(RETIRED_PER_ISLAND as u64 + 10) {
            ms.depart(m(0, g));
        }
        let (order, set) = &ms.retired[&0];
        assert_eq!(order.len(), RETIRED_PER_ISLAND);
        assert_eq!(set.len(), RETIRED_PER_ISLAND);
        assert!(!ms.is_retired(m(0, 1)) && ms.is_retired(m(0, RETIRED_PER_ISLAND as u64 + 10)));
    }

    #[test]
    fn capacity_quorum_theta_and_q_min() {
        let cfg = MembershipConfig {
            quorum_rule: QuorumRule::Capacity { theta: 0.75, q_min: 1 },
            capacities: [(0, 8.0), (1, 4.0), (2, 4.0)].into_iter().collect(),
            ..Default::default()
        };
        cfg.validate(3, 1).unwrap();
        let q = cfg.round_quorum().unwrap();
        let expected = [m(0, 1), m(1, 1), m(2, 1)];
        assert!(!q.reached(&expected, &[m(0, 1)]), "8/16 < 0.75");
        assert!(q.reached(&expected, &[m(0, 1), m(1, 1)]), "12/16 = 0.75");
        assert!(!q.reached(&expected, &[m(1, 1), m(2, 1)]), "8/16");
        // The round's expected set shrinks after an expiry: θ of what is left.
        assert!(q.reached(&expected[1..], &[m(1, 1), m(2, 1)]));
        let strict = CapacityQuorum { q_min: 3, ..q.clone() };
        assert!(!strict.reached(&expected, &[m(0, 1), m(1, 1)]), "q_min binds");
        assert!(!q.reached(&[], std::iter::empty()), "no capacity, no quorum");
        assert_eq!(cfg.min_launch_members(1), 1);
    }

    #[test]
    fn carry_discount_is_opt_in() {
        let soft = MembershipConfig {
            stale_lag: Some(StaleLag { from: 2, ceiling: 8, half_life: 2.0 }),
            ..Default::default()
        };
        assert_eq!(soft.carry_discount(2), 1.0, "inside --max-base-lag: no extra discount");
        assert!((soft.carry_discount(4) - 0.5).abs() < 1e-12);
        assert!((soft.carry_discount(8) - 0.125).abs() < 1e-12);
        assert_eq!(soft.admit_lag(Some(2)), Some(8));
        assert_eq!(MembershipConfig::default().admit_lag(Some(2)), Some(2));
        let both = MembershipConfig { carry_gamma: 0.5, ..soft.clone() };
        assert!((both.carry_discount(4) - 0.0625 * 0.5).abs() < 1e-12);
        assert!(soft.validate(2, 1).is_ok());
        let bad = |from, ceiling, half_life| MembershipConfig {
            stale_lag: Some(StaleLag { from, ceiling, half_life }),
            ..Default::default()
        };
        assert!(bad(0, 8, 2.0).validate(2, 1).is_err(), "needs a positive --max-base-lag");
        assert!(bad(2, 2, 2.0).validate(2, 1).is_err(), "ceiling must exceed max_base_lag");
        assert!(bad(2, 8, 0.0).validate(2, 1).is_err());
        assert!(bad(2, 8, f64::NAN).validate(2, 1).is_err());
        // P1: a half-life so short the weight underflows to 0 is refused.
        assert!(bad(1, 2, 1e-300).validate(2, 1).is_err(), "would underflow");
        assert!(bad(2, 1002, 1.0).validate(2, 1).is_ok(), "1000 halvings: still a positive weight");
        assert!(bad(2, 1003, 1.0).validate(2, 1).is_err());
        assert!(bad(2, 1002, 1.0).carry_discount(1002) > 0.0);
        assert_eq!(MembershipConfig::default().stale_lag_summary(), "off");
        assert_eq!(soft.stale_lag_summary(), "ceiling=8 half_life=2 from=2");
        let cfg = MembershipConfig { carry_gamma: 0.5, ..Default::default() };
        assert_eq!(cfg.carry_discount(0), 1.0);
        assert_eq!(cfg.carry_discount(2), 0.25);
    }

    #[test]
    fn validate_rejects_bad_options() {
        let theta = |theta| MembershipConfig { quorum_rule: QuorumRule::Capacity { theta, q_min: 1 }, ..Default::default() };
        assert!(theta(0.0).validate(2, 1).is_err());
        assert!(theta(0.5).validate(2, 2).is_err(), "θ and K together");
        assert!(MembershipConfig { carry_gamma: 0.0, ..Default::default() }.validate(2, 1).is_err());
        assert!(MembershipConfig { lease: Some(Duration::ZERO), ..Default::default() }.validate(2, 1).is_err());
        assert!(MembershipConfig { max_learners: Some(1), ..Default::default() }.validate(2, 1).is_err());
        let caps = MembershipConfig { capacities: [(5, 1.0)].into_iter().collect(), ..Default::default() };
        assert!(caps.validate(2, 1).is_err());
        assert!(MembershipConfig { max_learners: Some(8), ..caps }.validate(2, 1).is_ok());
    }

    #[test]
    fn syncer_epoch_fences_only_older_hellos() {
        let mut ms = Membership::default();
        ms.raise_syncer_epoch(5);
        ms.raise_syncer_epoch(3);
        assert_eq!(ms.syncer_epoch(), 5, "never lowered");
        assert_eq!(ms.check_syncer_epoch(None), Ok(()), "a HELLO without an epoch is admitted");
        assert_eq!(ms.check_syncer_epoch(Some(5)), Ok(()));
        assert_eq!(ms.check_syncer_epoch(Some(6)), Ok(()));
        let refused = ms.check_syncer_epoch(Some(4)).unwrap_err();
        assert_eq!(refused, AdmitError::StaleSyncerEpoch { offered: 4, current: 5 });
        assert!(refused.to_string().starts_with(SYNCER_EPOCH_FENCE_PREFIX));
    }

    #[test]
    fn persisted_record_restores_epoch_and_retired_generations() {
        let t0 = Instant::now();
        let mut ms = leased(5);
        assert!(!ms.take_dirty());
        ms.raise_syncer_epoch(7);
        ms.admit(m(0, 1), t0).unwrap();
        ms.admit(m(0, 2), t0).unwrap(); // retires (0, 1)
        ms.admit(m(2, 9), t0).unwrap();
        ms.depart(m(2, 9));
        assert!(ms.take_dirty() && !ms.take_dirty());
        let bytes = ms.encode_persisted();

        let mut back = leased(5);
        back.restore_persisted(&bytes).unwrap();
        assert_eq!(back.syncer_epoch(), 7);
        assert_eq!(back.admit(m(0, 1), t0), Err(AdmitError::RetiredGeneration));
        assert_eq!(back.admit(m(2, 9), t0), Err(AdmitError::RetiredGeneration));
        assert!(back.admit(m(0, 2), t0).is_ok(), "the live generation was not retired");
        assert_eq!(back.encode_persisted(), bytes, "admitting a live generation retires nothing");

        assert!(leased(5).restore_persisted(&bytes[..bytes.len() - 1]).is_err());
        let mut bad = bytes.clone();
        bad[0] = b'X';
        assert!(leased(5).restore_persisted(&bad).is_err());
        let mut fresh = leased(5);
        let mut long = bytes;
        long.push(0);
        assert!(fresh.restore_persisted(&long).is_err());
        assert_eq!(fresh.syncer_epoch(), 0, "a refused record changes nothing");
    }
}
