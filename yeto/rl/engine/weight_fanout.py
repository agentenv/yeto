"""In-pool P2P / bounded-fanout tree weight distribution over mTLS streams.

Implements pool-zone topology discovery, deterministic Seed/Relay election,
chunk-level pipelined tree/chain fanout with a bounded 256 MiB forwarding ring
buffer (spilling slow children to ``os.pread`` from ``.partial``), and
automatic Seed failure detection, bitmap-ranked re-election with Trainer
``RESUME``, and controlled fallback to object storage.

Key invariants:
  * **1x WAN per pool_zone**: Trainers push a single release stream (or striped
    across at most ``seeds_per_zone <= 2`` seeds) into each ``pool_zone``; all
    remaining pool members receive chunks over authenticated in-pool mTLS.
  * **Untrusted relay model**: Every downstream node independently verifies
    per-chunk digests and whole-file SHA-256 against the signed
    ``RELEASE_MANIFEST`` via :class:`~.weight_stream.DirectReleaseSession`.
    Corrupt relays are rejected immediately (``RelayCorrupt``) and can never
    commit corrupted bytes to ``READY``.
  * **Bounded host memory**: Forwarding buffers are strictly capped at
    ``ring_buffer_bytes`` (default 256 MiB). Slow children fall back to
    ``os.pread`` from staged ``.partial`` (or committed) files without slowing
    upstream ingestion or growing Seed RSS.
  * **Legacy compatibility**: Completely decoupled from
    ``yeto/rl/spot/peer_fanout.py`` and disabled unless opted in.
"""

from __future__ import annotations

import collections
import concurrent.futures
import hashlib
import logging
import math
import os
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import disk_space
from .engine_registry import EngineRecord, UP, mtls_fanout_endpoint, validate_pool_zone
from .policy_release import PolicyRelease
from .weight_stream import (
    AuthenticationError,
    ByteStream,
    ChunkBitmap,
    DEFAULT_ACK_WINDOW,
    DEFAULT_ALLOWED_SENDER_ROLES,
    DEFAULT_CHUNK_BYTES,
    DeltaBaseMissingError,
    DirectReleaseSession,
    DirectStreamSender,
    Frame,
    FrameType,
    HASH_SHA256,
    IntegrityError,
    InvalidPathError,
    MAX_CHUNK_RETRIES,
    MODE_FULL,
    PeerIdentity,
    ProtocolError,
    ReleaseKey,
    SendFileSpec,
    SessionState,
    StreamAbortedError,
    StreamListener,
    WeightStreamError,
    WeightStreamTransport,
    abort_header,
    chunk_data_header,
    compute_chunk_digest,
    file_meta_header,
    hello_header,
    read_frame,
    read_frame_into,
    safe_join,
    service_route,
    write_frame,
)

_log = logging.getLogger(__name__)

# ------------------------------------------------------------------ constants

DEFAULT_FANOUT = 2
MIN_FANOUT = 1
MAX_FANOUT = 8

DEFAULT_SEEDS_PER_ZONE = 1
MIN_SEEDS_PER_ZONE = 1
MAX_SEEDS_PER_ZONE = 2

DEFAULT_RING_BUFFER_BYTES = 256 * 1024 * 1024  # 256 MiB per-node forwarding cap
DEFAULT_DISK_BUCKET_BYTES = 100 * 1024 * 1024 * 1024  # 100 GiB tie-break granularity

DEFAULT_MAX_SEED_REELECTIONS = 2
DEFAULT_SEED_STALL_TIMEOUT_S = 30.0
DEFAULT_HEARTBEAT_TIMEOUT_S = 60.0
DEFAULT_MAX_RELAY_CORRUPT = 3

DEFAULT_WAN_LATE_JOINER_GRACE_S = 15.0
DEFAULT_LATE_JOINER_GRACE_S = DEFAULT_WAN_LATE_JOINER_GRACE_S
LAN_LATE_JOINER_GRACE_S = 0.0

ROLE_SEED = "seed"
ROLE_RELAY = "relay"
ROLE_LEAF = "leaf"

FALLBACK_REASON_SEED_LOST = "seed_lost"
FALLBACK_REASON_RELAY_CORRUPT = "chunk_corrupt"
FALLBACK_REASON_CHANNEL_DOWN = "channel_down"

# ------------------------------------------------------------------ exceptions


class FanoutError(WeightStreamError):
    """Base error for in-pool weight fanout."""


class RelayCorruptError(IntegrityError):
    """Raised when a Seed or Relay forwards a chunk that fails verification."""

    def __init__(
        self,
        message: str,
        *,
        upstream_id: str,
        file_name: str,
        chunk_index: int,
        reason: str = "digest_mismatch",
    ) -> None:
        super().__init__(message)
        self.upstream_id = upstream_id
        self.file_name = file_name
        self.chunk_index = chunk_index
        self.reason = reason


class SeedLostError(FanoutError):
    """Raised when an active Seed becomes unreachable, stalled, or corrupt."""

    def __init__(self, message: str, *, pool_zone: str, seed_id: str, reason: str) -> None:
        super().__init__(message)
        self.pool_zone = pool_zone
        self.seed_id = seed_id
        self.reason = reason


class FallbackRequiredError(FanoutError):
    """Raised when a pool_zone exhausts direct fanout recovery and must fall back to store."""

    def __init__(
        self,
        message: str,
        *,
        pool_zone: str,
        release_key: ReleaseKey,
        reason: str,
        affected_nodes: tuple[str, ...],
    ) -> None:
        super().__init__(message)
        self.pool_zone = pool_zone
        self.release_key = release_key
        self.reason = reason
        self.affected_nodes = affected_nodes


# ------------------------------------------------------------------ topology & deterministic election


@dataclass(frozen=True)
class FanoutMember:
    """Engine pool member descriptor used for zone grouping and Seed election."""

    engine_id: str
    pool_zone: str
    fanout_endpoint: str
    direct_stream_capable: bool = True
    state: str = UP
    healthy: bool = True
    healing: bool = False
    free_disk_bytes: int | None = None
    health_score: int = 100


def member_from_record(
    record: EngineRecord,
    *,
    healthy: bool = True,
    healing: bool = False,
    free_disk_bytes: int | None = None,
    health_score: int = 100,
) -> FanoutMember | None:
    """Convert an :class:`EngineRecord` into a :class:`FanoutMember` if capable."""
    if not record.direct_stream_capable or not record.pool_zone or not record.fanout_endpoint:
        return None
    return FanoutMember(
        engine_id=record.engine_id,
        pool_zone=record.pool_zone,
        fanout_endpoint=record.fanout_endpoint,
        direct_stream_capable=record.direct_stream_capable,
        state=record.state,
        healthy=healthy,
        healing=healing,
        free_disk_bytes=free_disk_bytes,
        health_score=health_score,
    )


def check_member_eligibility(
    member: FanoutMember,
    *,
    required_disk_bytes: int = 0,
) -> tuple[bool, str | None]:
    """Return ``(eligible, exclusion_reason)`` for a candidate Seed/Relay member."""
    if not member.direct_stream_capable:
        return False, "not_direct_stream_capable"
    try:
        zone = validate_pool_zone(member.pool_zone, "pool_zone")
    except ValueError:
        return False, "invalid_pool_zone"
    if not zone:
        return False, "missing_pool_zone"
    try:
        ep = mtls_fanout_endpoint(member.fanout_endpoint, "fanout_endpoint")
    except ValueError:
        return False, "invalid_fanout_endpoint"
    if not ep:
        return False, "missing_fanout_endpoint"
    if member.state != UP:
        return False, f"state_{member.state}"
    if not member.healthy:
        return False, "node_down"
    if member.healing:
        return False, "node_healing"
    if required_disk_bytes > 0 and member.free_disk_bytes is not None and member.free_disk_bytes < required_disk_bytes:
        return False, "insufficient_disk_space"
    return True, None


def _seed_sort_key(member: FanoutMember, *, disk_bucket_bytes: int) -> tuple[int, int, str]:
    bucket = 0
    if member.free_disk_bytes is not None and disk_bucket_bytes > 0:
        bucket = int(member.free_disk_bytes) // int(disk_bucket_bytes)
    return (-int(member.health_score), -bucket, member.engine_id)


def _build_bounded_bfs_tree(
    root: str,
    others: Sequence[str],
    *,
    fanout: int,
) -> tuple[dict[str, tuple[str, ...]], dict[str, str | None], int]:
    """Build a deterministic bounded-fanout BFS tree rooted at ``root``."""
    children_lists: dict[str, list[str]] = {root: []}
    parent: dict[str, str | None] = {root: None}
    levels: dict[str, int] = {root: 1}
    queue: collections.deque[str] = collections.deque([root])

    for node_id in others:
        children_lists[node_id] = []
        while queue and len(children_lists[queue[0]]) >= fanout:
            queue.popleft()
        cur_parent = queue[0]
        children_lists[cur_parent].append(node_id)
        parent[node_id] = cur_parent
        levels[node_id] = levels[cur_parent] + 1
        queue.append(node_id)

    children = {nid: tuple(ch) for nid, ch in children_lists.items()}
    depth = max(levels.values()) if levels else 0
    return children, parent, depth


def assign_file_to_seed(file_name: str, seeds: Sequence[str]) -> str:
    """Deterministically map ``file_name`` to one Seed for multi-seed striping."""
    if not seeds:
        raise FanoutError("cannot assign file to empty seed list")
    if len(seeds) == 1:
        return seeds[0]
    digest = hashlib.sha256(file_name.encode("utf-8")).digest()
    idx = int.from_bytes(digest[:8], "big") % len(seeds)
    return seeds[idx]


@dataclass(frozen=True)
class ZoneTopology:
    """Deterministic Seed election and bounded-fanout forwarding tree for one zone."""

    pool_zone: str
    fanout: int
    seeds_per_zone: int
    seeds: tuple[str, ...]
    members: dict[str, FanoutMember]
    excluded: dict[str, str]
    children: dict[str, tuple[str, ...]]
    parent: dict[str, str | None]
    seed_trees: dict[str, dict[str, tuple[str, ...]]]
    seed_parents: dict[str, dict[str, str | None]]
    roles: dict[str, str]
    depth: int

    @property
    def primary_seed(self) -> str:
        if not self.seeds:
            raise FanoutError(f"zone {self.pool_zone!r} has no elected seed")
        return self.seeds[0]

    def seed_for_file(self, file_name: str) -> str:
        return assign_file_to_seed(file_name, self.seeds)

    def children_for(self, node_id: str, *, seed_id: str | None = None) -> tuple[str, ...]:
        if seed_id is None or seed_id not in self.seed_trees:
            return self.children.get(node_id, ())
        return self.seed_trees[seed_id].get(node_id, ())

    def parent_for(self, node_id: str, *, seed_id: str | None = None) -> str | None:
        if seed_id is None or seed_id not in self.seed_parents:
            return self.parent.get(node_id)
        return self.seed_parents[seed_id].get(node_id)

    def all_children_of(self, node_id: str) -> tuple[str, ...]:
        """Union of distinct downstream children of ``node_id`` across all seed trees."""
        seen: list[str] = []
        for tree in self.seed_trees.values():
            for child in tree.get(node_id, ()):
                if child not in seen:
                    seen.append(child)
        return tuple(seen)

    def max_out_degree(self, *, seed_id: str | None = None) -> int:
        tree = self.children if seed_id is None else self.seed_trees.get(seed_id, {})
        return max((len(ch) for ch in tree.values()), default=0)


@dataclass(frozen=True)
class PoolTopology:
    """Multi-zone topology grouping all eligible pool members by ``pool_zone``."""

    zones: dict[str, ZoneTopology]
    excluded: dict[str, str]

    def zone_for(self, engine_id: str) -> ZoneTopology | None:
        for topo in self.zones.values():
            if engine_id in topo.members:
                return topo
        return None

    def all_seeds(self) -> dict[str, tuple[str, ...]]:
        return {zone: topo.seeds for zone, topo in self.zones.items()}


def build_zone_topology(
    pool_zone: str,
    members: Iterable[FanoutMember],
    *,
    fanout: int = DEFAULT_FANOUT,
    seeds_per_zone: int = DEFAULT_SEEDS_PER_ZONE,
    required_disk_bytes: int = 0,
    disk_bucket_bytes: int = DEFAULT_DISK_BUCKET_BYTES,
    excluded_ids: Iterable[str] = (),
    preferred_seed: str | None = None,
) -> ZoneTopology:
    """Deterministically elect Seed(s) and build bounded-fanout tree(s) for ``pool_zone``."""
    zone = validate_pool_zone(pool_zone, "pool_zone")
    if not zone:
        raise FanoutError("pool_zone must be non-empty")
    if not MIN_FANOUT <= int(fanout) <= MAX_FANOUT:
        raise FanoutError(f"fanout must be in [{MIN_FANOUT}, {MAX_FANOUT}], got {fanout!r}")
    if not MIN_SEEDS_PER_ZONE <= int(seeds_per_zone) <= MAX_SEEDS_PER_ZONE:
        raise FanoutError(
            f"seeds_per_zone must be in [{MIN_SEEDS_PER_ZONE}, {MAX_SEEDS_PER_ZONE}], got {seeds_per_zone!r}"
        )

    excluded_set = set(excluded_ids)
    eligible: list[FanoutMember] = []
    excluded: dict[str, str] = {}
    seen_ids: set[str] = set()

    for member in members:
        if member.pool_zone != zone:
            continue
        if member.engine_id in seen_ids:
            continue
        seen_ids.add(member.engine_id)
        if member.engine_id in excluded_set:
            excluded[member.engine_id] = "excluded"
            continue
        ok, why = check_member_eligibility(member, required_disk_bytes=required_disk_bytes)
        if not ok:
            excluded[member.engine_id] = why or "ineligible"
            continue
        eligible.append(member)

    eligible.sort(key=lambda m: _seed_sort_key(m, disk_bucket_bytes=disk_bucket_bytes))
    if preferred_seed is not None:
        for idx, m in enumerate(eligible):
            if m.engine_id == preferred_seed:
                eligible.insert(0, eligible.pop(idx))
                break

    member_map = {m.engine_id: m for m in eligible}
    if not eligible:
        return ZoneTopology(
            pool_zone=zone,
            fanout=int(fanout),
            seeds_per_zone=int(seeds_per_zone),
            seeds=(),
            members={},
            excluded=excluded,
            children={},
            parent={},
            seed_trees={},
            seed_parents={},
            roles={},
            depth=0,
        )

    k = min(int(seeds_per_zone), len(eligible))
    seeds = tuple(m.engine_id for m in eligible[:k])
    non_seeds = [m.engine_id for m in eligible[k:]]

    seed_trees: dict[str, dict[str, tuple[str, ...]]] = {}
    seed_parents: dict[str, dict[str, str | None]] = {}
    max_depth = 0

    for seed_id in seeds:
        other_seeds = [s for s in seeds if s != seed_id]
        others = other_seeds + non_seeds
        tree_children, tree_parent, tree_depth = _build_bounded_bfs_tree(seed_id, others, fanout=int(fanout))
        seed_trees[seed_id] = tree_children
        seed_parents[seed_id] = tree_parent
        max_depth = max(max_depth, tree_depth)

    primary = seeds[0]
    primary_children = seed_trees[primary]
    primary_parent = seed_parents[primary]

    roles: dict[str, str] = {}
    for mid in member_map:
        if mid in seeds:
            roles[mid] = ROLE_SEED
        elif any(tree.get(mid) for tree in seed_trees.values()):
            roles[mid] = ROLE_RELAY
        else:
            roles[mid] = ROLE_LEAF

    return ZoneTopology(
        pool_zone=zone,
        fanout=int(fanout),
        seeds_per_zone=int(seeds_per_zone),
        seeds=seeds,
        members=member_map,
        excluded=excluded,
        children=primary_children,
        parent=primary_parent,
        seed_trees=seed_trees,
        seed_parents=seed_parents,
        roles=roles,
        depth=max_depth,
    )


def build_pool_topology(
    members: Iterable[FanoutMember],
    *,
    fanout: int = DEFAULT_FANOUT,
    seeds_per_zone: int = DEFAULT_SEEDS_PER_ZONE,
    required_disk_bytes: int = 0,
    disk_bucket_bytes: int = DEFAULT_DISK_BUCKET_BYTES,
    excluded_ids: Iterable[str] = (),
) -> PoolTopology:
    """Group members by ``pool_zone`` and build independent topologies per zone."""
    by_zone: dict[str, list[FanoutMember]] = collections.defaultdict(list)
    global_excluded: dict[str, str] = {}
    excluded_set = set(excluded_ids)

    for member in members:
        if member.engine_id in excluded_set:
            global_excluded[member.engine_id] = "excluded"
            continue
        if not member.pool_zone:
            global_excluded[member.engine_id] = "missing_pool_zone"
            continue
        by_zone[member.pool_zone].append(member)

    zones: dict[str, ZoneTopology] = {}
    for zone_name in sorted(by_zone):
        topo = build_zone_topology(
            zone_name,
            by_zone[zone_name],
            fanout=fanout,
            seeds_per_zone=seeds_per_zone,
            required_disk_bytes=required_disk_bytes,
            disk_bucket_bytes=disk_bucket_bytes,
            excluded_ids=excluded_set,
        )
        global_excluded.update(topo.excluded)
        if topo.members:
            zones[zone_name] = topo

    return PoolTopology(zones=zones, excluded=global_excluded)


def build_pool_topology_from_records(
    records: Iterable[EngineRecord],
    *,
    healthy_by_id: Mapping[str, bool] | None = None,
    healing_ids: Iterable[str] = (),
    free_disk_by_id: Mapping[str, int] | None = None,
    health_score_by_id: Mapping[str, int] | None = None,
    fanout: int = DEFAULT_FANOUT,
    seeds_per_zone: int = DEFAULT_SEEDS_PER_ZONE,
    required_disk_bytes: int = 0,
    disk_bucket_bytes: int = DEFAULT_DISK_BUCKET_BYTES,
    excluded_ids: Iterable[str] = (),
) -> PoolTopology:
    """Build a :class:`PoolTopology` directly from :class:`EngineRecord` snapshots."""
    healing_set = set(healing_ids)
    healthy_map = healthy_by_id or {}
    disk_map = free_disk_by_id or {}
    score_map = health_score_by_id or {}

    members: list[FanoutMember] = []
    skipped: dict[str, str] = {}
    for record in records:
        if not record.direct_stream_capable:
            skipped[record.engine_id] = "not_direct_stream_capable"
            continue
        if not record.pool_zone:
            skipped[record.engine_id] = "missing_pool_zone"
            continue
        if not record.fanout_endpoint:
            skipped[record.engine_id] = "missing_fanout_endpoint"
            continue
        members.append(
            FanoutMember(
                engine_id=record.engine_id,
                pool_zone=record.pool_zone,
                fanout_endpoint=record.fanout_endpoint,
                direct_stream_capable=record.direct_stream_capable,
                state=record.state,
                healthy=healthy_map.get(record.engine_id, True),
                healing=record.engine_id in healing_set,
                free_disk_bytes=disk_map.get(record.engine_id),
                health_score=score_map.get(record.engine_id, 100),
            )
        )
    topo = build_pool_topology(
        members,
        fanout=fanout,
        seeds_per_zone=seeds_per_zone,
        required_disk_bytes=required_disk_bytes,
        disk_bucket_bytes=disk_bucket_bytes,
        excluded_ids=excluded_ids,
    )
    merged_excluded = dict(skipped)
    merged_excluded.update(topo.excluded)
    return PoolTopology(zones=topo.zones, excluded=merged_excluded)


def resolve_late_joiner_grace_s(
    configured: float | None = None,
    *,
    wan: bool = True,
    default_wan_s: float = DEFAULT_WAN_LATE_JOINER_GRACE_S,
) -> float:
    """Resolve ``late_joiner_grace_s`` (WAN default ``15.0`` s; overridable to ``0.0`` in LAN/tests)."""
    if configured is not None:
        if (
            isinstance(configured, bool)
            or not isinstance(configured, (int, float))
            or not math.isfinite(float(configured))
            or float(configured) < 0.0
        ):
            raise ValueError(f"late_joiner_grace_s must be a finite number >= 0, got {configured!r}")
        return float(configured)
    return float(default_wan_s) if wan else LAN_LATE_JOINER_GRACE_S


def build_direct_stream_hint(
    topology: "ZoneTopology | PoolTopology | None" = None,
    *,
    engine_id: str | None = None,
    pool_zone: str | None = None,
    late_joiner_grace_s: float | None = None,
    wan: bool = True,
    stream_timeout_s: float | None = None,
    chunk_timeout_s: float | None = None,
    max_parallel_streams: int | None = None,
) -> dict[str, Any]:
    """Build a structured ``direct_stream_hint`` dict for ``EngineAgent.prefetch`` / ``SessionHost``.

    Populates WAN ``late_joiner_grace_s`` (default ``15.0`` s, overridable to ``0.0``),
    elected ``pool_zone`` Seed(s), and per-node tree parent/children metadata when a
    :class:`ZoneTopology` or :class:`PoolTopology` is provided.
    """
    hint: dict[str, Any] = {
        "late_joiner_grace_s": resolve_late_joiner_grace_s(late_joiner_grace_s, wan=wan),
    }
    if stream_timeout_s is not None:
        hint["stream_timeout_s"] = float(stream_timeout_s)
    if chunk_timeout_s is not None:
        hint["chunk_timeout_s"] = float(chunk_timeout_s)
    if max_parallel_streams is not None:
        hint["max_parallel_streams"] = int(max_parallel_streams)

    ztopo: ZoneTopology | None = None
    if isinstance(topology, ZoneTopology):
        ztopo = topology
    elif isinstance(topology, PoolTopology):
        if pool_zone is not None and pool_zone in topology.zones:
            ztopo = topology.zones[pool_zone]
        elif engine_id is not None:
            ztopo = topology.zone_for(engine_id)

    if ztopo is not None:
        hint["pool_zone"] = ztopo.pool_zone
        hint["seeds"] = list(ztopo.seeds)
        if ztopo.seeds:
            hint["primary_seed"] = ztopo.primary_seed
        hint["fanout"] = int(ztopo.fanout)
        hint["member_count"] = len(ztopo.members)
        hint["seed_endpoints"] = {
            sid: ztopo.members[sid].fanout_endpoint
            for sid in ztopo.seeds
            if sid in ztopo.members
        }
        if engine_id is not None and engine_id in ztopo.members:
            hint["engine_id"] = engine_id
            hint["role"] = ztopo.roles.get(engine_id)
            hint["parent"] = ztopo.parent_for(engine_id)
            hint["children"] = list(ztopo.all_children_of(engine_id))
    elif pool_zone is not None:
        hint["pool_zone"] = pool_zone
    return hint


# ------------------------------------------------------------------ bounded ring buffer + disk spill


def _pread_all(path: Path, offset: int, length: int) -> bytes:
    """Read exact ``length`` bytes from ``path`` at ``offset`` via ``os.pread``."""
    fd = os.open(os.fspath(path), os.O_RDONLY)
    try:
        chunks: list[bytes] = []
        remaining = length
        pos = offset
        while remaining > 0:
            part = os.pread(fd, remaining, pos)
            if not part:
                raise EOFError(f"short os.pread on {path} at offset {pos}: {remaining} bytes left")
            chunks.append(part)
            pos += len(part)
            remaining -= len(part)
        return chunks[0] if len(chunks) == 1 else b"".join(chunks)
    finally:
        os.close(fd)


@dataclass(frozen=True)
class RingBufferStats:
    """Telemetry snapshot of :class:`BoundedChunkRingBuffer`."""

    max_bytes: int
    current_bytes: int
    peak_bytes: int
    stored_chunks: int
    hits: int
    evictions: int
    disk_spills: int


class BoundedChunkRingBuffer:
    """Fixed-capacity FIFO forwarding buffer with ``os.pread`` disk-spill fallback.

    Fast downstream children consume verified chunks straight from memory
    (zero disk reads). When a slow child falls behind the ring window, evicted
    chunks are transparently read from the staged ``.partial`` file (or the
    committed release directory after atomic rename), bounding Seed/Relay RSS
    at ``max_bytes`` (default 256 MiB).
    """

    def __init__(self, max_bytes: int = DEFAULT_RING_BUFFER_BYTES) -> None:
        if int(max_bytes) < 0:
            raise ValueError(f"max_bytes must be >= 0, got {max_bytes!r}")
        self.max_bytes = int(max_bytes)
        self._lock = threading.Lock()
        self._slots: collections.OrderedDict[tuple[str, int], bytes] = collections.OrderedDict()
        self._current_bytes = 0
        self._peak_bytes = 0
        self._hits = 0
        self._evictions = 0
        self._disk_spills = 0

    def put(self, file_name: str, chunk_index: int, payload: bytes | bytearray | memoryview) -> bool:
        """Copy and cache a verified chunk if it fits within ``max_bytes``."""
        raw = bytes(payload)
        size = len(raw)
        if self.max_bytes == 0 or size > self.max_bytes:
            return False
        key = (file_name, int(chunk_index))
        with self._lock:
            existing = self._slots.pop(key, None)
            if existing is not None:
                self._current_bytes -= len(existing)
            while self._slots and self._current_bytes + size > self.max_bytes:
                _old_key, old_val = self._slots.popitem(last=False)
                self._current_bytes -= len(old_val)
                self._evictions += 1
            self._slots[key] = raw
            self._current_bytes += size
            if self._current_bytes > self._peak_bytes:
                self._peak_bytes = self._current_bytes
            return True

    def get_or_read_disk(
        self,
        file_name: str,
        chunk_index: int,
        *,
        offset: int,
        length: int,
        disk_paths: Sequence[Path],
    ) -> tuple[bytes, bool]:
        """Fetch chunk from memory ring or spill to ``os.pread`` on disk.

        Returns ``(data, from_memory)``.
        """
        key = (file_name, int(chunk_index))
        with self._lock:
            cached = self._slots.get(key)
            if cached is not None and len(cached) == length:
                self._hits += 1
                return cached, True

        last_err: Exception | None = None
        for path in disk_paths:
            try:
                data = _pread_all(path, offset, length)
            except (FileNotFoundError, OSError) as exc:
                last_err = exc
                continue
            with self._lock:
                self._disk_spills += 1
            return data, False

        raise FileNotFoundError(
            f"chunk {file_name!r}[{chunk_index}] evicted from ring buffer and not found in {list(disk_paths)}"
        ) from last_err

    def clear(self) -> None:
        with self._lock:
            self._slots.clear()
            self._current_bytes = 0

    def stats(self) -> RingBufferStats:
        with self._lock:
            return RingBufferStats(
                max_bytes=self.max_bytes,
                current_bytes=self._current_bytes,
                peak_bytes=self._peak_bytes,
                stored_chunks=len(self._slots),
                hits=self._hits,
                evictions=self._evictions,
                disk_spills=self._disk_spills,
            )


# ------------------------------------------------------------------ status & telemetry records


@dataclass(frozen=True)
class RelayCorruptReport:
    """Report emitted when a downstream node rejects a corrupt chunk from a Seed/Relay."""

    node_id: str
    upstream_id: str
    release_key: ReleaseKey
    file_name: str
    chunk_index: int
    reason: str
    count: int
    timestamp: float


@dataclass(frozen=True)
class NodeStreamStatus:
    """Per-node streaming progress snapshot used for health checks and Seed re-election."""

    engine_id: str
    pool_zone: str
    release_key: ReleaseKey
    state: SessionState
    verified_chunks: int
    total_chunks: int
    completion_ratio: float
    file_bitmaps: dict[str, str]
    verified_bytes: int
    last_progress_at: float
    last_heartbeat_at: float
    failure_reason: str | None = None
    relay_corrupt_count: int = 0


@dataclass
class FanoutNodeStats:
    """Aggregate transfer counters on one :class:`FanoutNode`."""

    wan_bytes_received: int = 0
    p2p_bytes_received: int = 0
    p2p_bytes_forwarded: int = 0
    chunks_forwarded: int = 0
    chunks_forwarded_from_memory: int = 0
    chunks_forwarded_from_disk: int = 0
    relay_corrupt_reports: int = 0
    fallback_count: int = 0


# ------------------------------------------------------------------ chunk-level pipelined forwarder


@dataclass(frozen=True)
class _ChunkTask:
    file_name: str
    chunk_index: int
    offset: int
    length: int
    encoding: str
    chunk_digest: str
    hash_alg: str


class _ChildForwarder:
    """Dedicated mTLS streaming worker forwarding verified chunks to one child."""

    def __init__(
        self,
        parent: "FanoutNode",
        pipeline: "_ReleaseFanoutPipeline",
        child_id: str,
        *,
        file_filter: Callable[[str], bool],
        send_manifest: bool,
    ) -> None:
        self._parent = parent
        self._pipeline = pipeline
        self.child_id = child_id
        self._file_filter = file_filter
        self._send_manifest = send_manifest

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._queue: collections.deque[_ChunkTask] = collections.deque()
        self._queued_keys: set[tuple[str, int]] = set()
        self._stream: ByteStream | None = None
        self._cancelled = False
        self._done = False
        self.succeeded = False
        self.error: str | None = None

        self._thread = threading.Thread(
            target=self._run,
            name=f"yeto-fanout-{parent.engine_id}-to-{child_id}",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def update_routing(self, *, file_filter: Callable[[str], bool], send_manifest: bool) -> None:
        with self._cond:
            self._file_filter = file_filter
            self._send_manifest = send_manifest
            self._cond.notify_all()

    def enqueue(self, task: _ChunkTask) -> None:
        with self._cond:
            if self._cancelled:
                return
            if not self._file_filter(task.file_name):
                return
            key = (task.file_name, task.chunk_index)
            if key in self._queued_keys:
                return
            self._queued_keys.add(key)
            self._queue.append(task)
            self._cond.notify_all()

    def notify(self) -> None:
        with self._cond:
            self._cond.notify_all()

    def cancel(self) -> None:
        with self._cond:
            self._cancelled = True
            stream = self._stream
            self._cond.notify_all()
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass

    def join(self, timeout: float = 5.0) -> None:
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=timeout)

    @property
    def is_done(self) -> bool:
        with self._lock:
            return self._done

    def _run(self) -> None:
        max_connect_attempts = 3
        attempt = 0
        while not self._is_cancelled():
            attempt += 1
            try:
                completed = self._stream_once()
                if completed:
                    self.succeeded = True
                    break
                if self._is_cancelled():
                    break
            except (StreamAbortedError, AuthenticationError) as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                break
            except (OSError, EOFError, WeightStreamError) as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                if attempt >= max_connect_attempts or self._is_cancelled():
                    break
                time.sleep(min(0.1 * attempt, 0.5))
        with self._lock:
            self._done = True

    def _is_cancelled(self) -> bool:
        with self._lock:
            return self._cancelled or self._parent.is_stopped

    def _stream_once(self) -> bool:
        rk = self._pipeline.release_key
        service = service_route(self._parent.run_id, self.child_id)
        expected_files = self._pipeline.expected_files_for(self._file_filter)

        stream = self._parent.transport.open_stream(
            self.child_id,
            service,
            run_id=self._parent.run_id,
            timeout_s=self._parent.stream_timeout_s,
        )
        with self._lock:
            if self._cancelled or self._parent.is_stopped:
                stream.close()
                return False
            self._stream = stream
        try:
            return self._run_stream_protocol(stream, rk, expected_files)
        finally:
            with self._lock:
                if self._stream is stream:
                    self._stream = None
            stream.close()

    def _run_stream_protocol(
        self,
        stream: ByteStream,
        rk: ReleaseKey,
        expected_files: dict[str, int],
    ) -> bool:
        write_frame(
            stream,
            FrameType.HELLO,
            hello_header(
                run_id=self._parent.run_id,
                release_key=rk,
                sender_node_id=self._parent.engine_id,
                sender_role=self._parent.sender_role,
                hash_alg=self._pipeline.hash_alg,
                chunk_bytes=self._pipeline.chunk_bytes,
                total_senders=1,
                expected_files=expected_files,
            ),
        )
        resp = read_frame(stream)
        if resp.frame_type == FrameType.ABORT:
            raise StreamAbortedError(
                f"child {self.child_id!r} aborted HELLO: {resp.header.get('reason')}",
                reason=str(resp.header.get("reason") or "aborted"),
            )
        if resp.frame_type != FrameType.RESUME:
            raise ProtocolError(f"expected RESUME from child {self.child_id!r}, got {resp.frame_type.name}")
        if resp.header.get("reject_reason"):
            raise StreamAbortedError(
                f"child {self.child_id!r} rejected HELLO: {resp.header['reject_reason']}",
                reason=str(resp.header["reject_reason"]),
            )

        accepted_alg = str(resp.header.get("accepted_hash_alg", HASH_SHA256))
        raw_bitmaps = resp.header.get("file_bitmaps") or {}
        child_bitmaps: dict[str, ChunkBitmap] = {}
        for fname, b64 in raw_bitmaps.items():
            child_bitmaps[str(fname)] = ChunkBitmap.from_b64(str(b64))

        sent_metas: set[str] = set()
        acked_chunks: set[tuple[str, int]] = set()
        retries: dict[tuple[str, int], int] = {}

        while not self._is_cancelled():
            # 1. Announce any newly arrived FILE_META frames matching this child's filter.
            for fname, meta_hdr in self._pipeline.snapshot_file_metas():
                if fname in sent_metas:
                    continue
                if not self._file_filter(fname):
                    continue
                write_frame(stream, FrameType.FILE_META, meta_hdr)
                sent_metas.add(fname)

            # 2. Pop up to ack_window chunk tasks whose FILE_META has been sent.
            batch: list[_ChunkTask] = []
            with self._cond:
                while len(batch) < self._parent.ack_window and self._queue:
                    candidate = self._queue[0]
                    if candidate.file_name not in sent_metas:
                        break
                    self._queue.popleft()
                    bm = child_bitmaps.get(candidate.file_name)
                    if bm is not None and candidate.chunk_index < bm.num_chunks and bm.is_set(
                        candidate.chunk_index
                    ):
                        acked_chunks.add((candidate.file_name, candidate.chunk_index))
                        continue
                    if (candidate.file_name, candidate.chunk_index) in acked_chunks:
                        continue
                    batch.append(candidate)

            if batch:
                self._send_chunk_batch(
                    stream=stream,
                    rk=rk,
                    batch=batch,
                    accepted_alg=accepted_alg,
                    acked_chunks=acked_chunks,
                    retries=retries,
                )
                continue

            # 3. Check if parent has committed and all owned chunks are flushed.
            manifest_hdr = self._pipeline.manifest_header
            if manifest_hdr is not None and self._all_owned_files_flushed(
                manifest_hdr,
                sent_metas=sent_metas,
                acked_chunks=acked_chunks,
                child_bitmaps=child_bitmaps,
            ):
                if self._send_manifest:
                    write_frame(stream, FrameType.RELEASE_MANIFEST, manifest_hdr)
                    ack = read_frame(stream)
                    if ack.frame_type == FrameType.ABORT:
                        raise StreamAbortedError(
                            f"child {self.child_id!r} aborted RELEASE_MANIFEST: {ack.header.get('reason')}",
                            reason=str(ack.header.get("reason") or "aborted"),
                        )
                    if ack.frame_type != FrameType.READY_ACK or ack.header.get("state") != "ready":
                        raise ProtocolError(
                            f"unexpected response from child {self.child_id!r} to RELEASE_MANIFEST: "
                            f"{ack.frame_type.name}"
                        )
                stream.close_write()
                return True

            with self._cond:
                if not self._queue and not self._cancelled:
                    self._cond.wait(timeout=0.05)

        return False

    def _all_owned_files_flushed(
        self,
        manifest_hdr: Mapping[str, Any],
        *,
        sent_metas: set[str],
        acked_chunks: set[tuple[str, int]],
        child_bitmaps: Mapping[str, ChunkBitmap],
    ) -> bool:
        with self._lock:
            if self._queue:
                return False
        record = manifest_hdr.get("record") or {}
        manifest_files = record.get("files") or {}
        file_metas = dict(self._pipeline.snapshot_file_metas())
        for raw_name in manifest_files:
            fname = str(raw_name)
            meta = file_metas.get(fname)
            if meta is None:
                # Match by wire_name for delta releases if manifest names wire_name.
                for candidate_name, candidate_meta in file_metas.items():
                    if candidate_meta.get("wire_name") == fname:
                        fname = candidate_name
                        meta = candidate_meta
                        break
            if not self._file_filter(fname):
                continue
            if meta is None or fname not in sent_metas:
                return False
            num_chunks = int(meta["num_chunks"])
            bm = child_bitmaps.get(fname)
            for idx in range(num_chunks):
                if (fname, idx) in acked_chunks:
                    continue
                if bm is not None and idx < bm.num_chunks and bm.is_set(idx):
                    continue
                return False
        return True

    def _send_chunk_batch(
        self,
        *,
        stream: ByteStream,
        rk: ReleaseKey,
        batch: list[_ChunkTask],
        accepted_alg: str,
        acked_chunks: set[tuple[str, int]],
        retries: dict[tuple[str, int], int],
    ) -> None:
        by_key: dict[tuple[str, int], _ChunkTask] = {}
        for task in batch:
            disk_paths = self._pipeline.disk_paths_for(task.file_name)
            data, from_memory = self._pipeline.ring_buffer.get_or_read_disk(
                task.file_name,
                task.chunk_index,
                offset=task.offset,
                length=task.length,
                disk_paths=disk_paths,
            )
            if task.chunk_digest and task.hash_alg == accepted_alg:
                digest = task.chunk_digest
            else:
                digest = compute_chunk_digest(
                    data,
                    accepted_alg,
                    blake3_hasher=self._parent._blake3_hasher,
                )
            write_frame(
                stream,
                FrameType.CHUNK_DATA,
                chunk_data_header(
                    release_key=rk,
                    file_name=task.file_name,
                    chunk_index=task.chunk_index,
                    offset=task.offset,
                    length=task.length,
                    encoding=task.encoding,
                    chunk_digest=digest,
                ),
                data,
            )
            by_key[(task.file_name, task.chunk_index)] = task
            self._parent._record_forwarded_chunk(
                self.child_id,
                task.file_name,
                task.chunk_index,
                len(data),
                from_memory=from_memory,
            )

        for _ in range(len(batch)):
            reply = read_frame(stream)
            if reply.frame_type == FrameType.CHUNK_ACK:
                acked_chunks.add((str(reply.header["file_name"]), int(reply.header["chunk_index"])))
                continue
            if reply.frame_type == FrameType.CHUNK_NACK:
                bad_key = (str(reply.header["file_name"]), int(reply.header["chunk_index"]))
                count = retries.get(bad_key, 0) + 1
                if count > self._parent.max_chunk_retries:
                    raise IntegrityError(
                        f"child {self.child_id!r} NACKed {bad_key[0]}[{bad_key[1]}] "
                        f">{self._parent.max_chunk_retries} times"
                    )
                retries[bad_key] = count
                bad_task = by_key.get(bad_key)
                if bad_task is not None:
                    with self._cond:
                        self._queue.appendleft(bad_task)
                continue
            if reply.frame_type == FrameType.ABORT:
                raise StreamAbortedError(
                    f"child {self.child_id!r} aborted chunk stream: {reply.header.get('reason')}",
                    reason=str(reply.header.get("reason") or "aborted"),
                )
            raise ProtocolError(f"unexpected reply from child {self.child_id!r}: {reply.frame_type.name}")


class _ReleaseFanoutPipeline:
    """Per-release forwarding state owned by one :class:`FanoutNode`."""

    def __init__(
        self,
        parent: "FanoutNode",
        release_key: ReleaseKey,
        session: DirectReleaseSession,
        *,
        ring_buffer_bytes: int,
        topology: ZoneTopology | None,
    ) -> None:
        self._parent = parent
        self.release_key = release_key
        self._session = session
        self.ring_buffer = BoundedChunkRingBuffer(max_bytes=ring_buffer_bytes)

        self._lock = threading.Lock()
        self._topology: ZoneTopology | None = topology
        self._file_metas: dict[str, dict[str, Any]] = {}
        self._file_order: list[str] = []
        self._verified_tasks: list[_ChunkTask] = []
        self._verified_keys: set[tuple[str, int]] = set()
        self._manifest_header: dict[str, Any] | None = None
        self._children: dict[str, _ChildForwarder] = {}
        self._hash_alg: str = HASH_SHA256
        self._chunk_bytes: int = DEFAULT_CHUNK_BYTES
        self._cancelled = False

    @property
    def hash_alg(self) -> str:
        with self._lock:
            return self._hash_alg

    @property
    def chunk_bytes(self) -> int:
        with self._lock:
            return self._chunk_bytes

    @property
    def manifest_header(self) -> dict[str, Any] | None:
        with self._lock:
            return self._manifest_header

    def set_stream_params(self, *, hash_alg: str, chunk_bytes: int) -> None:
        with self._lock:
            self._hash_alg = hash_alg
            self._chunk_bytes = int(chunk_bytes)

    def snapshot_file_metas(self) -> list[tuple[str, dict[str, Any]]]:
        with self._lock:
            return [(fname, dict(self._file_metas[fname])) for fname in self._file_order if fname in self._file_metas]

    def expected_files_for(self, file_filter: Callable[[str], bool]) -> dict[str, int]:
        with self._lock:
            return {
                fname: int(meta["wire_size"])
                for fname, meta in self._file_metas.items()
                if file_filter(fname)
            }

    def disk_paths_for(self, file_name: str) -> list[Path]:
        with self._lock:
            meta = self._file_metas.get(file_name)
            wire_name = str(meta["wire_name"]) if meta is not None else file_name
        paths = [
            safe_join(self._session.partial_dir, wire_name),
            safe_join(self._session.target_dir, wire_name),
        ]
        ready_dir = self._session.ready_dir
        if ready_dir is not None and ready_dir != self._session.target_dir:
            paths.append(safe_join(ready_dir, wire_name))
        return paths

    def announce_file(self, meta_hdr: Mapping[str, Any]) -> None:
        fname = str(meta_hdr["file_name"])
        with self._lock:
            if self._cancelled:
                return
            if fname not in self._file_metas:
                self._file_order.append(fname)
            self._file_metas[fname] = dict(meta_hdr)
            self._ensure_children_locked()
            children = list(self._children.values())
        for child in children:
            child.notify()

    def on_chunk_verified(
        self,
        file_name: str,
        chunk_index: int,
        offset: int,
        payload: bytes | bytearray | memoryview,
    ) -> None:
        """Invoked from :class:`DirectReleaseSession` immediately after chunk verification."""
        self.ring_buffer.put(file_name, chunk_index, payload)
        with self._lock:
            if self._cancelled:
                return
            meta = self._file_metas.get(file_name)
            encoding = str(meta["mode"]) if meta is not None else MODE_FULL
            task = _ChunkTask(
                file_name=file_name,
                chunk_index=int(chunk_index),
                offset=int(offset),
                length=len(payload),
                encoding=encoding,
                chunk_digest="",
                hash_alg=self._hash_alg,
            )
            key = (file_name, int(chunk_index))
            if key not in self._verified_keys:
                self._verified_keys.add(key)
                self._verified_tasks.append(task)
            self._ensure_children_locked()
            children = list(self._children.values())
        for child in children:
            child.enqueue(task)

    def announce_manifest(self, manifest_hdr: Mapping[str, Any]) -> None:
        with self._lock:
            if self._cancelled:
                return
            self._manifest_header = dict(manifest_hdr)
            self._ensure_children_locked()
            children = list(self._children.values())
        for child in children:
            child.notify()

    def reconfigure(self, topology: ZoneTopology) -> None:
        """Apply a new :class:`ZoneTopology` (e.g. after Seed re-election or Relay exclusion)."""
        removed: list[_ChildForwarder] = []
        with self._lock:
            if self._cancelled:
                return
            self._topology = topology
            desired = set(topology.all_children_of(self._parent.engine_id))
            for cid in list(self._children):
                if cid not in desired:
                    removed.append(self._children.pop(cid))
            # Update routing rules on kept children and start newly assigned children.
            self._ensure_children_locked(force_update=True)
            children = list(self._children.values())
            existing_tasks = list(self._verified_tasks)
        for old_child in removed:
            old_child.cancel()
        for child in children:
            for task in existing_tasks:
                child.enqueue(task)
            child.notify()

    def _make_child_filter(self, topo: ZoneTopology, child_id: str) -> tuple[Callable[[str], bool], bool]:
        my_id = self._parent.engine_id
        send_manifest = child_id in topo.children_for(my_id, seed_id=topo.primary_seed)
        if len(topo.seeds) <= 1:
            return (lambda _fname: True), send_manifest

        owned_seeds = {
            sid for sid in topo.seeds if child_id in topo.children_for(my_id, seed_id=sid)
        }

        def _owns(fname: str) -> bool:
            return topo.seed_for_file(fname) in owned_seeds

        return _owns, send_manifest

    def _ensure_children_locked(self, *, force_update: bool = False) -> None:
        topo = self._topology
        if topo is None or self._cancelled:
            return
        if not self._file_metas and not self._verified_tasks and self._manifest_header is None:
            return
        my_id = self._parent.engine_id
        for child_id in topo.all_children_of(my_id):
            file_filter, send_manifest = self._make_child_filter(topo, child_id)
            existing = self._children.get(child_id)
            if existing is not None and not (existing.is_done and not existing.succeeded):
                if force_update:
                    existing.update_routing(file_filter=file_filter, send_manifest=send_manifest)
                continue
            worker = _ChildForwarder(
                self._parent,
                self,
                child_id,
                file_filter=file_filter,
                send_manifest=send_manifest,
            )
            for task in self._verified_tasks:
                worker.enqueue(task)
            self._children[child_id] = worker
            worker.start()

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            children = list(self._children.values())
            self._children.clear()
        for child in children:
            child.cancel()
        for child in children:
            child.join(timeout=2.0)
        self.ring_buffer.clear()

    def wait_children(self, timeout_s: float = 10.0) -> dict[str, str | None]:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            with self._lock:
                children = dict(self._children)
            if all(c.is_done for c in children.values()):
                return {cid: c.error for cid, c in children.items()}
            time.sleep(0.02)
        with self._lock:
            return {cid: c.error for cid, c in self._children.items()}


# ------------------------------------------------------------------ FanoutNode


class FanoutNode:
    """mTLS-authenticated receiving and chunk-pipelined forwarding pool node.

    Combines :class:`~.weight_stream.DirectReleaseSession` verification with a
    bounded 256 MiB forwarding ring buffer and per-child mTLS forwarders.
    """

    def __init__(
        self,
        *,
        engine_id: str,
        pool_zone: str,
        transport: WeightStreamTransport,
        cache_dir: Path,
        run_id: str,
        sender_role: str | None = None,
        ring_buffer_bytes: int = DEFAULT_RING_BUFFER_BYTES,
        ack_window: int = DEFAULT_ACK_WINDOW,
        max_chunk_retries: int = MAX_CHUNK_RETRIES,
        max_relay_corrupt: int = DEFAULT_MAX_RELAY_CORRUPT,
        stream_timeout_s: float = 15.0,
        manifest_wait_timeout_s: float = 15.0,
        late_joiner_grace_s: float | None = DEFAULT_WAN_LATE_JOINER_GRACE_S,
        owns_transport: bool = False,
        allowed_sender_roles: frozenset[str] = DEFAULT_ALLOWED_SENDER_ROLES,
        blake3_hasher: Callable[[bytes | bytearray | memoryview], str] | None = None,
        delta_materializer: Callable[[PolicyRelease, Path], Path] | None = None,
        on_chunk_forwarded: Callable[[str, str, str, int, bool], None] | None = None,
        on_relay_corrupt: Callable[[RelayCorruptReport], None] | None = None,
        on_fallback: Callable[[str, ReleaseKey, str], None] | None = None,
        on_release_ready: Callable[[DirectReleaseSession], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.engine_id = engine_id
        self.pool_zone = pool_zone
        self.transport = transport
        self.cache_dir = Path(cache_dir)
        self.run_id = run_id
        self.service = service_route(run_id, engine_id)
        inferred_role = getattr(getattr(transport, "identity", None), "role", None)
        if inferred_role is None:
            inferred_role = getattr(getattr(transport, "local_identity", None), "role", None)
        self.sender_role = sender_role or inferred_role or ROLE_RELAY
        self.ring_buffer_bytes = int(ring_buffer_bytes)
        self.ack_window = max(1, int(ack_window))
        self.max_chunk_retries = max(0, int(max_chunk_retries))
        self.max_relay_corrupt = max(1, int(max_relay_corrupt))
        self.stream_timeout_s = float(stream_timeout_s)
        self.manifest_wait_timeout_s = float(manifest_wait_timeout_s)
        self.late_joiner_grace_s = resolve_late_joiner_grace_s(late_joiner_grace_s, wan=True)
        self._owns_transport = bool(owns_transport)
        self.allowed_sender_roles = allowed_sender_roles
        self._blake3_hasher = blake3_hasher
        self._delta_materializer = delta_materializer
        self._on_chunk_forwarded = on_chunk_forwarded
        self._on_relay_corrupt = on_relay_corrupt
        self._on_fallback = on_fallback
        self._on_release_ready = on_release_ready
        self._clock = clock

        self._lock = threading.RLock()
        self._file_cond = threading.Condition(self._lock)
        self._sessions: dict[ReleaseKey, DirectReleaseSession] = {}
        self._pipelines: dict[ReleaseKey, _ReleaseFanoutPipeline] = {}
        self._topologies: dict[ReleaseKey, ZoneTopology] = {}
        self._inbound_streams: dict[ReleaseKey, int] = collections.defaultdict(int)
        self._active_sockets: set[ByteStream] = set()
        self._fallbacks: dict[ReleaseKey, str] = {}
        self._last_progress: dict[ReleaseKey, float] = {}
        self._last_heartbeat: float = self._clock()
        self._corrupt_counts: dict[tuple[ReleaseKey, str], int] = collections.defaultdict(int)
        self.relay_corrupt_reports: list[RelayCorruptReport] = []
        self.security_rejections: list[str] = []
        self.stats = FanoutNodeStats()
        self._listener: StreamListener | None = None
        self._stopped = False

    @property
    def is_stopped(self) -> bool:
        with self._lock:
            return self._stopped

    @property
    def address(self) -> str:
        if self._listener is None:
            raise FanoutError(f"FanoutNode {self.engine_id!r} has not been started")
        return self._listener.address

    @property
    def fanout_endpoint(self) -> str:
        addr = self.address
        if addr.startswith("unix://"):
            return addr
        return f"mtls://{addr}"

    def direct_stream_hint(
        self,
        topology: ZoneTopology | PoolTopology | None = None,
        *,
        wan: bool = True,
    ) -> dict[str, Any]:
        """Build a ``direct_stream_hint`` payload for this node's ``pool_zone``."""
        return build_direct_stream_hint(
            topology,
            engine_id=self.engine_id,
            pool_zone=self.pool_zone,
            late_joiner_grace_s=self.late_joiner_grace_s,
            wan=wan,
            stream_timeout_s=self.stream_timeout_s,
        )

    def start(self) -> StreamListener:
        with self._lock:
            self._stopped = False
            self._last_heartbeat = self._clock()
        self._listener = self.transport.listen(self.service, self._handle_stream)
        return self._listener

    def heartbeat(self, now: float | None = None) -> None:
        with self._lock:
            self._last_heartbeat = self._clock() if now is None else float(now)

    def set_topology(self, release_key: ReleaseKey, topology: ZoneTopology) -> None:
        """Bind or update the active forwarding topology for ``release_key``."""
        with self._lock:
            self._topologies[release_key] = topology
            pipeline = self._pipelines.get(release_key)
            session = self._sessions.get(release_key)
        if pipeline is not None:
            pipeline.reconfigure(topology)
        elif session is not None:
            # Hydrate a pipeline if the node already holds verified chunks before becoming Seed/Relay.
            pipeline = self._get_or_create_pipeline(release_key, session)
            self._hydrate_pipeline_from_session(pipeline, session)
            pipeline.reconfigure(topology)

    def get_session(self, release_key: ReleaseKey) -> DirectReleaseSession | None:
        with self._lock:
            return self._sessions.get(release_key)

    def session_for_seq(self, seq: int, *, path: str | None = None) -> DirectReleaseSession | None:
        target_seq = int(seq)
        with self._lock:
            matches = [sess for rk, sess in self._sessions.items() if rk.seq == target_seq]
        if path is not None:
            for sess in reversed(matches):
                if sess.release_key.path == path:
                    return sess
        return matches[-1] if matches else None

    def fallback_reason_for_seq(self, seq: int, *, path: str | None = None) -> str | None:
        target_seq = int(seq)
        with self._lock:
            items = [(rk, reason) for rk, reason in self._fallbacks.items() if rk.seq == target_seq]
        if path is not None:
            for rk, reason in reversed(items):
                if rk.path == path:
                    return reason
        return items[-1][1] if items else None

    def sessions_snapshot(self) -> dict[ReleaseKey, DirectReleaseSession]:
        with self._lock:
            return dict(self._sessions)

    def set_delta_materializer(self, fn: Callable[[PolicyRelease, Path], Path] | None) -> None:
        with self._lock:
            self._delta_materializer = fn
            for sess in self._sessions.values():
                sess._delta_materializer = fn

    def set_on_release_ready(self, fn: Callable[[DirectReleaseSession], None] | None) -> None:
        with self._lock:
            self._on_release_ready = fn

    def set_on_fallback(self, fn: Callable[[str, ReleaseKey, str], None] | None) -> None:
        with self._lock:
            self._on_fallback = fn

    def get_ring_buffer_stats(self, release_key: ReleaseKey) -> RingBufferStats | None:
        with self._lock:
            pipeline = self._pipelines.get(release_key)
        return None if pipeline is None else pipeline.ring_buffer.stats()

    def stream_status(self, release_key: ReleaseKey) -> NodeStreamStatus:
        """Return current verified-chunk progress snapshot for ``release_key``."""
        with self._lock:
            session = self._sessions.get(release_key)
            fallback_reason = self._fallbacks.get(release_key)
            last_progress = self._last_progress.get(release_key, self._last_heartbeat)
            last_hb = self._last_heartbeat
            corrupt_total = sum(
                cnt for (rk, _upstream), cnt in self._corrupt_counts.items() if rk == release_key
            )

        if session is None:
            state = SessionState.FALLBACK_STORE if fallback_reason else SessionState.IDLE
            return NodeStreamStatus(
                engine_id=self.engine_id,
                pool_zone=self.pool_zone,
                release_key=release_key,
                state=state,
                verified_chunks=0,
                total_chunks=0,
                completion_ratio=0.0,
                file_bitmaps={},
                verified_bytes=0,
                last_progress_at=last_progress,
                last_heartbeat_at=last_hb,
                failure_reason=fallback_reason,
                relay_corrupt_count=corrupt_total,
            )

        verified_chunks = 0
        total_chunks = 0
        for st in list(session.files.values()):
            verified_chunks += st.bitmap.count_set()
            total_chunks += st.num_chunks
        ratio = 1.0 if session.state == SessionState.READY else (
            (verified_chunks / total_chunks) if total_chunks > 0 else 0.0
        )
        state = SessionState.FALLBACK_STORE if fallback_reason and session.state != SessionState.READY else session.state
        return NodeStreamStatus(
            engine_id=self.engine_id,
            pool_zone=self.pool_zone,
            release_key=release_key,
            state=state,
            verified_chunks=verified_chunks,
            total_chunks=total_chunks,
            completion_ratio=ratio,
            file_bitmaps=session.file_bitmaps_b64(),
            verified_bytes=session.stats.bytes_received,
            last_progress_at=last_progress,
            last_heartbeat_at=last_hb,
            failure_reason=fallback_reason or session.failure_reason,
            relay_corrupt_count=corrupt_total,
        )

    def trigger_fallback(self, release_key: ReleaseKey, *, reason: str = FALLBACK_REASON_SEED_LOST) -> bool:
        """Transition a non-READY node to ``FALLBACK_STORE`` and cancel forwarding."""
        with self._lock:
            session = self._sessions.get(release_key)
            if session is not None and session.state == SessionState.READY:
                return False
            if release_key in self._fallbacks:
                return False
            self._fallbacks[release_key] = reason
            pipeline = self._pipelines.get(release_key)
            self.stats.fallback_count += 1
        if pipeline is not None:
            pipeline.cancel()
        if session is not None:
            session.close()
            session.state = SessionState.FALLBACK_STORE
            session.failure_reason = reason
        if self._on_fallback is not None:
            self._on_fallback(self.engine_id, release_key, reason)
        return True

    def _record_forwarded_chunk(
        self,
        child_id: str,
        file_name: str,
        chunk_index: int,
        nbytes: int,
        *,
        from_memory: bool,
    ) -> None:
        with self._lock:
            self.stats.p2p_bytes_forwarded += nbytes
            self.stats.chunks_forwarded += 1
            if from_memory:
                self.stats.chunks_forwarded_from_memory += 1
            else:
                self.stats.chunks_forwarded_from_disk += 1
        if self._on_chunk_forwarded is not None:
            self._on_chunk_forwarded(self.engine_id, child_id, file_name, chunk_index, from_memory)

    def _get_or_create_pipeline(
        self,
        release_key: ReleaseKey,
        session: DirectReleaseSession,
    ) -> _ReleaseFanoutPipeline:
        with self._lock:
            pipeline = self._pipelines.get(release_key)
            if pipeline is None:
                pipeline = _ReleaseFanoutPipeline(
                    self,
                    release_key,
                    session,
                    ring_buffer_bytes=self.ring_buffer_bytes,
                    topology=self._topologies.get(release_key),
                )
                self._pipelines[release_key] = pipeline
            return pipeline

    def _hydrate_pipeline_from_session(
        self,
        pipeline: _ReleaseFanoutPipeline,
        session: DirectReleaseSession,
    ) -> None:
        pipeline.set_stream_params(hash_alg=session.hash_alg, chunk_bytes=session.chunk_bytes)
        for st in list(session.files.values()):
            pipeline.announce_file(
                file_meta_header(
                    file_name=st.file_name,
                    wire_name=st.wire_name,
                    mode=st.mode,
                    wire_size=st.wire_size,
                    target_size=st.target_size,
                    target_sha256=st.target_sha256,
                    wire_sha256=st.wire_sha256,
                    num_chunks=st.num_chunks,
                    delta_base=st.delta_base,
                )
            )
            for idx in st.bitmap.completed_indices():
                offset = idx * st.chunk_bytes
                length = (st.wire_size - offset) if idx == st.num_chunks - 1 else st.chunk_bytes
                task = _ChunkTask(
                    file_name=st.file_name,
                    chunk_index=idx,
                    offset=offset,
                    length=length,
                    encoding=st.mode,
                    chunk_digest="",
                    hash_alg=session.hash_alg,
                )
                with pipeline._lock:
                    key = (st.file_name, idx)
                    if key not in pipeline._verified_keys:
                        pipeline._verified_keys.add(key)
                        pipeline._verified_tasks.append(task)

    def _get_or_create_session(self, release_key: ReleaseKey) -> tuple[DirectReleaseSession, _ReleaseFanoutPipeline]:
        with self._lock:
            sess = self._sessions.get(release_key)
            if sess is not None:
                pipeline = self._get_or_create_pipeline(release_key, sess)
                return sess, pipeline

            pipeline_holder: list[_ReleaseFanoutPipeline] = []

            def _on_chunk_verified(
                file_name: str,
                chunk_index: int,
                offset: int,
                payload: bytes | bytearray | memoryview,
            ) -> None:
                if pipeline_holder:
                    pipeline_holder[0].on_chunk_verified(file_name, chunk_index, offset, payload)

            def _on_file_verified(_file_name: str, _path: Path) -> None:
                with self._file_cond:
                    self._file_cond.notify_all()

            sess = DirectReleaseSession(
                self.cache_dir,
                release_key,
                run_id=self.run_id,
                allowed_sender_roles=self.allowed_sender_roles,
                blake3_hasher=self._blake3_hasher,
                delta_materializer=self._delta_materializer,
                on_file_verified=_on_file_verified,
                on_chunk_verified=_on_chunk_verified,
            )
            pipeline = _ReleaseFanoutPipeline(
                self,
                release_key,
                sess,
                ring_buffer_bytes=self.ring_buffer_bytes,
                topology=self._topologies.get(release_key),
            )
            pipeline_holder.append(pipeline)
            self._sessions[release_key] = sess
            self._pipelines[release_key] = pipeline
            self._last_progress[release_key] = self._clock()
            if sess.files:
                self._hydrate_pipeline_from_session(pipeline, sess)
            return sess, pipeline

    def _wait_for_manifest_files(self, release_key: ReleaseKey, session: DirectReleaseSession, hdr: Mapping[str, Any]) -> None:
        record = hdr.get("record")
        if not isinstance(record, Mapping):
            return
        files = record.get("files")
        if not isinstance(files, Mapping) or not files:
            return
        expected = [str(name) for name in files]

        def _all_verified() -> bool:
            for name in expected:
                st = session.files.get(name)
                if st is None:
                    st = next((candidate for candidate in session.files.values() if candidate.wire_name == name), None)
                if st is None or not st.verified:
                    return False
            return True

        if _all_verified():
            return

        deadline = time.monotonic() + self.manifest_wait_timeout_s
        with self._file_cond:
            while not _all_verified() and not self._stopped and release_key not in self._fallbacks:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                # If no sibling streams are feeding this session, wait briefly for racing stripe stream then finish.
                other_streams = self._inbound_streams.get(release_key, 0) > 1
                topo = self._topologies.get(release_key)
                multi_seed = topo is not None and len(topo.seeds) > 1
                if not other_streams and not multi_seed:
                    break
                self._file_cond.wait(timeout=min(0.05, remaining))

    def _handle_stream(self, stream: ByteStream) -> None:
        session: DirectReleaseSession | None = None
        pipeline: _ReleaseFanoutPipeline | None = None
        tracked = False
        rk: ReleaseKey | None = None
        completed = False
        with self._lock:
            if self._stopped:
                stream.close()
                return
            self._active_sockets.add(stream)
        try:
            peer = self.transport.peer_identity(stream)
            pending_hello: Frame | None = None
            while not self.is_stopped:
                if pending_hello is not None:
                    hello = pending_hello
                    pending_hello = None
                else:
                    try:
                        hello = read_frame(stream)
                    except EOFError:
                        break
                if hello.frame_type != FrameType.HELLO:
                    raise ProtocolError(f"first frame must be HELLO, got {hello.frame_type.name}")
                rk = ReleaseKey.from_dict(hello.header.get("release_key", {}))
                if peer.run_id != self.run_id or peer.role not in self.allowed_sender_roles:
                    raise AuthenticationError(
                        f"rejected unauthorized peer node={peer.node_id!r} run_id={peer.run_id!r} role={peer.role!r}"
                    )
                hdr_run = str(hello.header.get("run_id") or "")
                if hdr_run != peer.run_id:
                    raise AuthenticationError(
                        f"HELLO run_id {hdr_run!r} does not match peer cert run_id {peer.run_id!r}"
                    )
                with self._lock:
                    if rk in self._fallbacks:
                        self._safe_send_abort(stream, rk, reason="fallback_store")
                        return
                session, pipeline = self._get_or_create_session(rk)
                if session.state == SessionState.READY:
                    # Already committed READY: advertise complete bitmaps and ack manifest idempotently.
                    write_frame(
                        stream,
                        FrameType.RESUME,
                        {
                            "release_key": rk.to_dict(),
                            "accepted_hash_alg": session.hash_alg,
                            "file_bitmaps": session.file_bitmaps_b64(),
                        },
                    )
                    recv_buf = bytearray(session.chunk_bytes)
                    reused_for_next_hello = False
                    while not self.is_stopped:
                        try:
                            ftype, flags, hdr, payload_view = read_frame_into(stream, recv_buf)
                        except EOFError:
                            break
                        if ftype == FrameType.HELLO:
                            pending_hello = Frame(
                                frame_type=ftype,
                                header=hdr,
                                payload=bytes(payload_view),
                                flags=flags,
                            )
                            reused_for_next_hello = True
                            break
                        if ftype == FrameType.FILE_META:
                            continue
                        if ftype == FrameType.CHUNK_DATA:
                            write_frame(
                                stream,
                                FrameType.CHUNK_ACK,
                                {
                                    "file_name": str(hdr["file_name"]),
                                    "chunk_index": int(hdr["chunk_index"]),
                                    "status": "duplicate",
                                },
                            )
                        elif ftype == FrameType.RELEASE_MANIFEST:
                            write_frame(
                                stream,
                                FrameType.READY_ACK,
                                {"release_key": rk.to_dict(), "state": "ready"},
                            )
                            break
                        elif ftype == FrameType.ABORT:
                            break
                    if not reused_for_next_hello:
                        return
                    continue
                resume_hdr = session.handle_hello(hello.header, peer, track_stream=True)
                tracked = True
                completed = False
                with self._lock:
                    self._inbound_streams[rk] += 1
                    self._last_progress[rk] = self._clock()
                    self._last_heartbeat = self._clock()
                pipeline.set_stream_params(hash_alg=session.hash_alg, chunk_bytes=session.chunk_bytes)
                write_frame(stream, FrameType.RESUME, resume_hdr)

                recv_buf = bytearray(session.chunk_bytes)
                reused_for_next_hello = False

                while not self.is_stopped:
                    try:
                        ftype, flags, hdr, payload_view = read_frame_into(stream, recv_buf)
                    except EOFError:
                        if not completed and any(not st.verified for st in session.files.values()):
                            session.last_disconnect_error = "EOFError: stream closed before file completion"
                        break
                    if ftype == FrameType.HELLO:
                        pending_hello = Frame(
                            frame_type=ftype,
                            header=hdr,
                            payload=bytes(payload_view),
                            flags=flags,
                        )
                        reused_for_next_hello = True
                        break
                    if ftype == FrameType.FILE_META:
                        session.handle_file_meta(hdr)
                        pipeline.announce_file(hdr)
                    elif ftype == FrameType.CHUNK_DATA:
                        ok, reply_hdr = session.handle_chunk_data(hdr, payload_view, sender_role=peer.role)
                        if ok:
                            with self._lock:
                                self._last_progress[rk] = self._clock()
                                self._last_heartbeat = self._clock()
                                if peer.role == "trainer":
                                    self.stats.wan_bytes_received += len(payload_view)
                                else:
                                    self.stats.p2p_bytes_received += len(payload_view)
                                self._corrupt_counts[(rk, peer.node_id)] = 0
                            write_frame(stream, FrameType.CHUNK_ACK, reply_hdr)
                        else:
                            write_frame(stream, FrameType.CHUNK_NACK, reply_hdr)
                            if peer.role in (ROLE_SEED, ROLE_RELAY):
                                should_abort = self._record_relay_corrupt(
                                    rk=rk,
                                    upstream_id=peer.node_id,
                                    file_name=str(hdr.get("file_name", "")),
                                    chunk_index=int(hdr.get("chunk_index", -1)),
                                    reason=str(reply_hdr.get("reason") or "digest_mismatch"),
                                )
                                if should_abort:
                                    self._safe_send_abort(stream, rk, reason="relay_corrupt")
                                    break
                    elif ftype == FrameType.RELEASE_MANIFEST:
                        self._wait_for_manifest_files(rk, session, hdr)
                        ack_hdr = session.handle_release_manifest(hdr)
                        write_frame(stream, FrameType.READY_ACK, ack_hdr)
                        pipeline.announce_manifest(hdr)
                        completed = True
                        with self._file_cond:
                            self._last_progress[rk] = self._clock()
                            self._file_cond.notify_all()
                        cb = self._on_release_ready
                        if cb is not None:
                            try:
                                cb(session)
                            except Exception as cb_exc:  # noqa: BLE001 - observer failure never breaks wire ACK
                                _log.warning("fanout on_release_ready failed on %s: %s", self.engine_id, cb_exc)
                        break
                    elif ftype == FrameType.ABORT:
                        reason = str(hdr.get("reason") or "peer_abort")
                        if reason == "fallback_store":
                            self.trigger_fallback(rk, reason=FALLBACK_REASON_SEED_LOST)
                        elif reason != "relay_corrupt":
                            session.abort(reason=reason)
                        completed = True
                        break
                    else:
                        raise ProtocolError(f"unexpected frame {ftype.name} during fanout session")

                with self._lock:
                    if tracked and rk is not None:
                        self._inbound_streams[rk] = max(0, self._inbound_streams[rk] - 1)
                        self._file_cond.notify_all()
                if session is not None and tracked:
                    session.detach_stream(completed=completed or session.state == SessionState.READY)
                    tracked = False
                if not reused_for_next_hello:
                    break
        except AuthenticationError as exc:
            with self._lock:
                self.security_rejections.append(str(exc))
            _log.warning("fanout stream auth rejected on %s: %s", self.engine_id, exc)
            self._safe_send_abort(stream, rk, reason="auth_rejected")
        except DeltaBaseMissingError as exc:
            _log.warning("fanout delta base missing on %s: %s", self.engine_id, exc)
            completed = True
            if rk is not None:
                self.trigger_fallback(rk, reason="delta_base_missing")
            self._safe_send_abort(stream, rk, reason="delta_base_missing")
        except disk_space.InsufficientDiskSpace as exc:
            _log.warning("fanout disk preflight rejected on %s: %s", self.engine_id, exc)
            self._safe_send_abort(stream, rk, reason="insufficient_disk_space")
        except (InvalidPathError, ProtocolError, IntegrityError) as exc:
            _log.warning("fanout protocol/integrity error on %s: %s", self.engine_id, exc)
            wire_reason = type(exc).__name__
            if session is not None and isinstance(exc, (InvalidPathError, IntegrityError)):
                prev_reason = session.failure_reason
                session.abort(reason=prev_reason or wire_reason, cleanup=True)
            self._safe_send_abort(stream, rk, reason=wire_reason)
        except (OSError, EOFError) as exc:
            if session is not None and not completed:
                session.last_disconnect_error = f"{type(exc).__name__}: {exc}"
        finally:
            with self._lock:
                self._active_sockets.discard(stream)
                if tracked and rk is not None:
                    self._inbound_streams[rk] = max(0, self._inbound_streams[rk] - 1)
                    self._file_cond.notify_all()
            if session is not None and tracked:
                session.detach_stream(completed=completed)
            stream.close()

    def _record_relay_corrupt(
        self,
        *,
        rk: ReleaseKey,
        upstream_id: str,
        file_name: str,
        chunk_index: int,
        reason: str,
    ) -> bool:
        with self._lock:
            self._corrupt_counts[(rk, upstream_id)] += 1
            count = self._corrupt_counts[(rk, upstream_id)]
            self.stats.relay_corrupt_reports += 1
            report = RelayCorruptReport(
                node_id=self.engine_id,
                upstream_id=upstream_id,
                release_key=rk,
                file_name=file_name,
                chunk_index=chunk_index,
                reason=reason,
                count=count,
                timestamp=self._clock(),
            )
            self.relay_corrupt_reports.append(report)
        if self._on_relay_corrupt is not None:
            self._on_relay_corrupt(report)
        return count >= self.max_relay_corrupt

    @staticmethod
    def _safe_send_abort(stream: ByteStream, rk: ReleaseKey | None, *, reason: str) -> None:
        try:
            write_frame(stream, FrameType.ABORT, abort_header(release_key=rk, reason=reason))
        except OSError:
            pass

    def kill(self) -> None:
        """Abruptly stop listener, sever active sockets, and cancel forwarding (simulates crash)."""
        self.close()

    def close(self) -> None:
        with self._lock:
            self._stopped = True
            sockets = list(self._active_sockets)
            self._active_sockets.clear()
            pipelines = list(self._pipelines.values())
            sessions = list(self._sessions.values())
            listener = self._listener
            self._listener = None
            self._file_cond.notify_all()
        if listener is not None:
            listener.close()
        for sock in sockets:
            try:
                sock.close()
            except OSError:
                pass
        for pipeline in pipelines:
            pipeline.cancel()
        for sess in sessions:
            sess.close()
        if self._owns_transport:
            self.transport.close()


def build_agent_fanout_node(
    *,
    engine_id: str,
    pool_zone: str,
    run_id: str,
    cache_dir: Path | str,
    transport: WeightStreamTransport | None = None,
    ring_buffer_bytes: int = DEFAULT_RING_BUFFER_BYTES,
    late_joiner_grace_s: float | None = None,
    wan: bool = True,
    listen_host: str = "127.0.0.1",
    listen_port: int = 0,
    listen_unix_path: Path | str | None = None,
    inbound_peer_role: str = "trainer",
    start: bool = True,
    **fanout_kwargs: Any,
) -> FanoutNode:
    """Create (and optionally start) a :class:`FanoutNode` for ``engine_agent_entry``.

    When ``transport`` is omitted, binds a loopback-only or ``0600`` UDS
    :class:`~.weight_stream_fabric.FabricWeightStreamTransport` (preserving
    zero external inbound compute ports) with WAN default ``late_joiner_grace_s``
    (``15.0`` s, overridable to ``0.0`` in LAN/unit tests).
    """
    owns_transport = False
    active_transport = transport
    if active_transport is None:
        from .weight_stream_fabric import FabricWeightStreamTransport  # noqa: PLC0415

        active_transport = FabricWeightStreamTransport(
            run_id=run_id,
            local_identity=PeerIdentity(
                cluster_id=pool_zone,
                node_id=engine_id,
                run_id=run_id,
                role=ROLE_SEED,
            ),
            cluster_id=pool_zone,
            listen_host=listen_host,
            listen_port=listen_port,
            listen_unix_path=listen_unix_path,
            inbound_peer_role=inbound_peer_role,
        )
        owns_transport = True

    eff_grace_s = resolve_late_joiner_grace_s(late_joiner_grace_s, wan=wan)
    node = FanoutNode(
        engine_id=engine_id,
        pool_zone=pool_zone,
        transport=active_transport,
        cache_dir=Path(cache_dir),
        run_id=run_id,
        ring_buffer_bytes=ring_buffer_bytes,
        late_joiner_grace_s=eff_grace_s,
        owns_transport=owns_transport,
        **fanout_kwargs,
    )
    if start:
        try:
            node.start()
        except BaseException:
            node.close()
            raise
    return node


# ------------------------------------------------------------------ Seed health, re-election & fallback coordinator


@dataclass(frozen=True)
class ReelectionEvent:
    """Record of one automatic Seed re-election inside a ``pool_zone``."""

    pool_zone: str
    release_key: ReleaseKey
    old_seed_id: str
    new_seed_id: str
    reason: str
    attempt: int
    candidate_ratios: dict[str, float]
    timestamp: float


@dataclass(frozen=True)
class FallbackDirective:
    """Zone-wide signal instructing non-READY nodes to fall back to object storage."""

    pool_zone: str
    release_key: ReleaseKey
    reason: str
    affected_nodes: tuple[str, ...]
    reelections_attempted: int
    timestamp: float


class ZoneFanoutCoordinator:
    """Control-plane coordinator for Seed health monitoring, re-election, and fallback."""

    def __init__(
        self,
        *,
        pool_zone: str,
        release_key: ReleaseKey,
        topology: ZoneTopology,
        nodes: Mapping[str, FanoutNode],
        max_seed_reelections: int = DEFAULT_MAX_SEED_REELECTIONS,
        seed_stall_timeout_s: float = DEFAULT_SEED_STALL_TIMEOUT_S,
        heartbeat_timeout_s: float = DEFAULT_HEARTBEAT_TIMEOUT_S,
        max_relay_corrupt: int = DEFAULT_MAX_RELAY_CORRUPT,
        late_joiner_grace_s: float | None = DEFAULT_WAN_LATE_JOINER_GRACE_S,
        required_disk_bytes: int = 0,
        on_reelection: Callable[[ReelectionEvent], None] | None = None,
        on_fallback_directive: Callable[[FallbackDirective], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.pool_zone = pool_zone
        self.release_key = release_key
        self.topology = topology
        self.nodes: dict[str, FanoutNode] = dict(nodes)
        self.max_seed_reelections = max(0, int(max_seed_reelections))
        self.seed_stall_timeout_s = float(seed_stall_timeout_s)
        self.heartbeat_timeout_s = float(heartbeat_timeout_s)
        self.max_relay_corrupt = max(1, int(max_relay_corrupt))
        self.late_joiner_grace_s = resolve_late_joiner_grace_s(late_joiner_grace_s, wan=True)
        self.required_disk_bytes = int(required_disk_bytes)
        self._on_reelection = on_reelection
        self._on_fallback_directive = on_fallback_directive
        self._clock = clock

        self._lock = threading.RLock()
        self._all_members: dict[str, FanoutMember] = dict(topology.members)
        self.started_at: float = self._clock()
        self.late_joiners_attached: list[str] = []
        self.failed_nodes: set[str] = set()
        self.corrupt_counts: dict[str, int] = collections.defaultdict(int)
        self.reelection_count: int = 0
        self.reelection_history: list[ReelectionEvent] = []
        self.fallback_directive: FallbackDirective | None = None

    def within_late_joiner_grace(self, *, now: float | None = None) -> bool:
        """Return True when ``now`` falls within the non-zero ``late_joiner_grace_s`` window."""
        if self.late_joiner_grace_s <= 0.0:
            return False
        t = self._clock() if now is None else float(now)
        return (t - self.started_at) <= self.late_joiner_grace_s

    def attach_late_joiner(
        self,
        member: FanoutMember,
        node: FanoutNode,
        *,
        now: float | None = None,
    ) -> tuple[bool, ZoneTopology | None, str | None]:
        """Attach a newly scaled-up sampler node to the live fanout tree within ``late_joiner_grace_s``.

        Returns ``(attached, new_topology, reject_reason)``. When attached within
        the grace window, the node is woven into the active zone tree (preserving
        the current primary Seed) and immediately receives verified chunks/manifest
        via in-pool P2P fanout without triggering object-store fallback.
        """
        with self._lock:
            if self.fallback_directive is not None:
                return False, None, "fallback_active"
            if member.pool_zone != self.pool_zone:
                return False, None, "pool_zone_mismatch"
            if not self.within_late_joiner_grace(now=now):
                return False, None, "late_joiner"
            ok, why = check_member_eligibility(member, required_disk_bytes=self.required_disk_bytes)
            if not ok:
                return False, None, why or "ineligible"
            self._all_members[member.engine_id] = member
            self.nodes[member.engine_id] = node
            self.failed_nodes.discard(member.engine_id)
            current_seed = self.topology.primary_seed if self.topology.seeds else None
            new_topology = build_zone_topology(
                self.pool_zone,
                self._all_members.values(),
                fanout=self.topology.fanout,
                seeds_per_zone=self.topology.seeds_per_zone,
                required_disk_bytes=self.required_disk_bytes,
                excluded_ids=self.failed_nodes,
                preferred_seed=current_seed,
            )
            if not new_topology.seeds or member.engine_id not in new_topology.members:
                return False, None, "ineligible"
            self.topology = new_topology
            if member.engine_id not in self.late_joiners_attached:
                self.late_joiners_attached.append(member.engine_id)
        self.apply_topology_to_nodes(new_topology)
        return True, new_topology, None

    def direct_stream_hint_for(
        self,
        engine_id: str,
        *,
        wan: bool = True,
    ) -> dict[str, Any]:
        """Return a ``direct_stream_hint`` payload for ``engine_id`` from this zone's topology."""
        with self._lock:
            topo = self.topology
        return build_direct_stream_hint(
            topo,
            engine_id=engine_id,
            pool_zone=self.pool_zone,
            late_joiner_grace_s=self.late_joiner_grace_s,
            wan=wan,
        )

    def apply_topology_to_nodes(self, topology: ZoneTopology | None = None) -> None:
        topo = topology or self.topology
        for nid in topo.members:
            node = self.nodes.get(nid)
            if node is not None and not node.is_stopped:
                node.set_topology(self.release_key, topo)

    def mark_node_down(self, engine_id: str) -> None:
        with self._lock:
            self.failed_nodes.add(engine_id)

    def collect_progress(self) -> dict[str, NodeStreamStatus]:
        """Query verified chunk status from all remaining live members in the zone."""
        out: dict[str, NodeStreamStatus] = {}
        with self._lock:
            candidates = [
                nid for nid in self._all_members if nid not in self.failed_nodes
            ]
        for nid in candidates:
            node = self.nodes.get(nid)
            if node is None or node.is_stopped:
                continue
            out[nid] = node.stream_status(self.release_key)
        return out

    def detect_seed_failure(self, *, seed_id: str | None = None, now: float | None = None) -> str | None:
        """Return failure reason if active Seed is dead, missing heartbeats, stalled, or corrupt."""
        t = self._clock() if now is None else float(now)
        with self._lock:
            target = seed_id or (self.topology.primary_seed if self.topology.seeds else None)
            if target is None:
                return "no_active_seed"
            if target in self.failed_nodes:
                return "seed_down"
            if self.corrupt_counts.get(target, 0) >= self.max_relay_corrupt:
                return "relay_corrupt"
            node = self.nodes.get(target)
        if node is None or node.is_stopped:
            return "seed_down"
        st = node.stream_status(self.release_key)
        if st.state == SessionState.READY:
            return None
        if t - st.last_heartbeat_at > self.heartbeat_timeout_s:
            return "heartbeat_timeout"
        if st.state in (SessionState.RECEIVING, SessionState.PAUSED) and (
            t - st.last_progress_at > self.seed_stall_timeout_s
        ):
            return "seed_stalled"
        if st.state == SessionState.FAILED:
            return st.failure_reason or "seed_failed"
        return None

    def handle_seed_failure(
        self,
        failed_seed_id: str,
        *,
        reason: str = "seed_down",
    ) -> ZoneTopology | FallbackDirective:
        """Re-elect the highest-bitmap healthy node as Seed or broadcast store fallback."""
        with self._lock:
            if self.fallback_directive is not None:
                return self.fallback_directive
            self.failed_nodes.add(failed_seed_id)
            if self.reelection_count >= self.max_seed_reelections:
                return self.broadcast_fallback(reason=FALLBACK_REASON_SEED_LOST)

            statuses = self.collect_progress()
            candidates: list[tuple[str, NodeStreamStatus, FanoutMember]] = []
            for nid, member in self._all_members.items():
                if nid in self.failed_nodes:
                    continue
                node = self.nodes.get(nid)
                if node is None or node.is_stopped:
                    continue
                ok, _why = check_member_eligibility(member, required_disk_bytes=self.required_disk_bytes)
                if not ok:
                    continue
                st = statuses.get(nid)
                if st is None or st.state in (SessionState.FAILED, SessionState.FALLBACK_STORE, SessionState.ABORTED):
                    continue
                candidates.append((nid, st, member))

            if not candidates:
                return self.broadcast_fallback(reason=FALLBACK_REASON_SEED_LOST)

            candidates.sort(
                key=lambda item: (
                    -item[1].completion_ratio,
                    -item[1].verified_chunks,
                    -item[2].health_score,
                    item[0],
                )
            )
            new_seed_id = candidates[0][0]
            ratios = {nid: round(st.completion_ratio, 6) for nid, st, _m in candidates}

            new_topology = build_zone_topology(
                self.pool_zone,
                self._all_members.values(),
                fanout=self.topology.fanout,
                seeds_per_zone=1,
                required_disk_bytes=self.required_disk_bytes,
                excluded_ids=self.failed_nodes,
                preferred_seed=new_seed_id,
            )
            if not new_topology.seeds:
                return self.broadcast_fallback(reason=FALLBACK_REASON_SEED_LOST)

            self.reelection_count += 1
            self.topology = new_topology
            event = ReelectionEvent(
                pool_zone=self.pool_zone,
                release_key=self.release_key,
                old_seed_id=failed_seed_id,
                new_seed_id=new_seed_id,
                reason=reason,
                attempt=self.reelection_count,
                candidate_ratios=ratios,
                timestamp=self._clock(),
            )
            self.reelection_history.append(event)

        self.apply_topology_to_nodes(new_topology)
        if self._on_reelection is not None:
            self._on_reelection(event)
        return new_topology

    def handle_relay_corrupt(self, report: RelayCorruptReport) -> ZoneTopology | FallbackDirective | None:
        """Process a ``RelayCorruptReport``: switch away from corrupt Relay/Seed or fall back."""
        with self._lock:
            self.corrupt_counts[report.upstream_id] += 1
            total = self.corrupt_counts[report.upstream_id]
            if total < self.max_relay_corrupt:
                return None
            if report.upstream_id in self.topology.seeds:
                return self.handle_seed_failure(report.upstream_id, reason="relay_corrupt")
            # Intermediate corrupt Relay: exclude from forwarding tree and re-parent leaves.
            self.failed_nodes.add(report.upstream_id)
            current_seed = self.topology.primary_seed if self.topology.seeds else None
            new_topology = build_zone_topology(
                self.pool_zone,
                self._all_members.values(),
                fanout=self.topology.fanout,
                seeds_per_zone=self.topology.seeds_per_zone,
                required_disk_bytes=self.required_disk_bytes,
                excluded_ids=self.failed_nodes,
                preferred_seed=current_seed,
            )
            if not new_topology.seeds:
                return self.broadcast_fallback(reason=FALLBACK_REASON_RELAY_CORRUPT)
            self.topology = new_topology
        self.apply_topology_to_nodes(new_topology)
        return new_topology

    def broadcast_fallback(self, *, reason: str = FALLBACK_REASON_SEED_LOST) -> FallbackDirective:
        """Broadcast object-store fallback to every non-READY live node in this zone."""
        with self._lock:
            if self.fallback_directive is not None:
                return self.fallback_directive
            affected: list[str] = []
            for nid in sorted(self._all_members):
                node = self.nodes.get(nid)
                if node is None or node.is_stopped:
                    continue
                if node.trigger_fallback(self.release_key, reason=reason):
                    affected.append(nid)
            directive = FallbackDirective(
                pool_zone=self.pool_zone,
                release_key=self.release_key,
                reason=reason,
                affected_nodes=tuple(affected),
                reelections_attempted=self.reelection_count,
                timestamp=self._clock(),
            )
            self.fallback_directive = directive
        if self._on_fallback_directive is not None:
            self._on_fallback_directive(directive)
        return directive


# ------------------------------------------------------------------ zone & pool release distributor


@dataclass
class ZoneDistributionResult:
    """Outcome of distributing one release to one ``pool_zone``."""

    pool_zone: str
    release_key: ReleaseKey
    wan_bytes_sent: int = 0
    wan_chunks_sent: int = 0
    wan_chunks_skipped_resume: int = 0
    seeds_used: list[str] = field(default_factory=list)
    reelections: list[ReelectionEvent] = field(default_factory=list)
    fallback: FallbackDirective | None = None
    ready_nodes: tuple[str, ...] = ()
    fallback_nodes: tuple[str, ...] = ()


class PoolFanoutDistributor:
    """Trainer-side orchestrator pushing 1x/zone over WAN with automatic Seed failover."""

    def __init__(
        self,
        *,
        sender: DirectStreamSender,
        run_id: str,
        max_seed_reelections: int = DEFAULT_MAX_SEED_REELECTIONS,
        seed_stall_timeout_s: float = DEFAULT_SEED_STALL_TIMEOUT_S,
        heartbeat_timeout_s: float = DEFAULT_HEARTBEAT_TIMEOUT_S,
        late_joiner_grace_s: float | None = DEFAULT_WAN_LATE_JOINER_GRACE_S,
        settle_timeout_s: float = 15.0,
        stream_timeout_s: float = 15.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.sender = sender
        self.run_id = run_id
        self.max_seed_reelections = max(0, int(max_seed_reelections))
        self.seed_stall_timeout_s = float(seed_stall_timeout_s)
        self.heartbeat_timeout_s = float(heartbeat_timeout_s)
        self.late_joiner_grace_s = resolve_late_joiner_grace_s(late_joiner_grace_s, wan=True)
        self.settle_timeout_s = float(settle_timeout_s)
        self.stream_timeout_s = float(stream_timeout_s)
        self._clock = clock

    def distribute_zone(
        self,
        *,
        zone_topology: ZoneTopology,
        nodes: Mapping[str, FanoutNode],
        release_key: ReleaseKey,
        files: Sequence[SendFileSpec],
        manifest_record: Mapping[str, Any],
        coordinator: ZoneFanoutCoordinator | None = None,
        on_seed_push_error: Callable[[str, Exception], None] | None = None,
    ) -> ZoneDistributionResult:
        """Push one release to ``zone_topology`` with Seed re-election and ``RESUME``."""
        coord = coordinator or ZoneFanoutCoordinator(
            pool_zone=zone_topology.pool_zone,
            release_key=release_key,
            topology=zone_topology,
            nodes=nodes,
            max_seed_reelections=self.max_seed_reelections,
            seed_stall_timeout_s=self.seed_stall_timeout_s,
            heartbeat_timeout_s=self.heartbeat_timeout_s,
            late_joiner_grace_s=self.late_joiner_grace_s,
            clock=self._clock,
        )
        result = ZoneDistributionResult(pool_zone=zone_topology.pool_zone, release_key=release_key)
        coord.apply_topology_to_nodes(coord.topology)

        while coord.fallback_directive is None:
            topo = coord.topology
            if not topo.seeds:
                coord.broadcast_fallback(reason=FALLBACK_REASON_SEED_LOST)
                break

            seeds = topo.seeds
            for sid in seeds:
                if sid not in result.seeds_used:
                    result.seeds_used.append(sid)

            push_failed_seed: str | None = None
            push_failure_reason = "seed_down"

            if len(seeds) == 1:
                seed_id = seeds[0]
                try:
                    stats = self.sender.push_release(
                        peer_id=seed_id,
                        service=service_route(self.run_id, seed_id),
                        run_id=self.run_id,
                        release_key=release_key,
                        files=files,
                        manifest_record=manifest_record,
                        total_senders=1,
                        timeout_s=self.stream_timeout_s,
                    )
                    result.wan_bytes_sent += stats.bytes_sent
                    result.wan_chunks_sent += stats.chunks_sent
                    result.wan_chunks_skipped_resume += stats.chunks_skipped_resume
                except (OSError, EOFError, WeightStreamError) as exc:
                    if on_seed_push_error is not None:
                        on_seed_push_error(seed_id, exc)
                    push_failed_seed = seed_id
                    push_failure_reason = f"{type(exc).__name__}"
            else:
                # Multi-seed file-hash striping: each file goes over WAN to exactly one seed.
                files_by_seed: dict[str, list[SendFileSpec]] = {sid: [] for sid in seeds}
                for spec in files:
                    owner = topo.seed_for_file(spec.file_name)
                    files_by_seed[owner].append(spec)

                def _push_stripe(sid: str, stripe_files: list[SendFileSpec]) -> Any:
                    if not stripe_files:
                        return None
                    return self.sender.push_release(
                        peer_id=sid,
                        service=service_route(self.run_id, sid),
                        run_id=self.run_id,
                        release_key=release_key,
                        files=stripe_files,
                        manifest_record=None,
                        total_senders=len(seeds),
                        timeout_s=self.stream_timeout_s,
                    )

                with concurrent.futures.ThreadPoolExecutor(max_workers=len(seeds)) as pool:
                    futs = {pool.submit(_push_stripe, sid, files_by_seed[sid]): sid for sid in seeds}
                    for fut, sid in futs.items():
                        try:
                            stats = fut.result()
                            if stats is not None:
                                result.wan_bytes_sent += stats.bytes_sent
                                result.wan_chunks_sent += stats.chunks_sent
                                result.wan_chunks_skipped_resume += stats.chunks_skipped_resume
                        except (OSError, EOFError, WeightStreamError) as exc:
                            if on_seed_push_error is not None:
                                on_seed_push_error(sid, exc)
                            push_failed_seed = sid
                            push_failure_reason = f"{type(exc).__name__}"

                if push_failed_seed is None:
                    primary = topo.primary_seed
                    try:
                        stats = self.sender.push_release(
                            peer_id=primary,
                            service=service_route(self.run_id, primary),
                            run_id=self.run_id,
                            release_key=release_key,
                            files=(),
                            manifest_record=manifest_record,
                            total_senders=len(seeds),
                            timeout_s=self.stream_timeout_s,
                        )
                        result.wan_bytes_sent += stats.bytes_sent
                        result.wan_chunks_sent += stats.chunks_sent
                        result.wan_chunks_skipped_resume += stats.chunks_skipped_resume
                    except (OSError, EOFError, WeightStreamError) as exc:
                        if on_seed_push_error is not None:
                            on_seed_push_error(primary, exc)
                        push_failed_seed = primary
                        push_failure_reason = f"{type(exc).__name__}"

            if push_failed_seed is not None:
                outcome = coord.handle_seed_failure(push_failed_seed, reason=push_failure_reason)
                if isinstance(outcome, FallbackDirective):
                    break
                continue

            # Wait for all live zone members to reach READY, monitoring Seed health meanwhile.
            if self._wait_zone_ready(coord, nodes, release_key):
                break

            failed_reason = coord.detect_seed_failure()
            if failed_reason is not None:
                outcome = coord.handle_seed_failure(coord.topology.primary_seed, reason=failed_reason)
                if isinstance(outcome, FallbackDirective):
                    break
                continue
            # Settle timeout reached with unfinished nodes -> fallback remaining.
            coord.broadcast_fallback(reason=FALLBACK_REASON_SEED_LOST)
            break

        ready: list[str] = []
        fallback_nodes: list[str] = []
        for nid in sorted(coord._all_members):
            node = nodes.get(nid)
            if node is None:
                continue
            st = node.stream_status(release_key)
            if st.state == SessionState.READY:
                ready.append(nid)
            elif st.state == SessionState.FALLBACK_STORE:
                fallback_nodes.append(nid)
        result.reelections = list(coord.reelection_history)
        result.fallback = coord.fallback_directive
        result.ready_nodes = tuple(ready)
        result.fallback_nodes = tuple(fallback_nodes)
        return result

    def _wait_zone_ready(
        self,
        coord: ZoneFanoutCoordinator,
        nodes: Mapping[str, FanoutNode],
        release_key: ReleaseKey,
    ) -> bool:
        deadline = time.monotonic() + self.settle_timeout_s
        while time.monotonic() < deadline:
            if coord.fallback_directive is not None:
                return False
            if coord.detect_seed_failure() is not None:
                return False
            live_ids = [
                nid
                for nid in coord.topology.members
                if nid not in coord.failed_nodes and nid in nodes and not nodes[nid].is_stopped
            ]
            if live_ids and all(
                nodes[nid].stream_status(release_key).state == SessionState.READY for nid in live_ids
            ):
                return True
            time.sleep(0.02)
        return False

    def distribute_pool(
        self,
        *,
        pool_topology: PoolTopology,
        nodes: Mapping[str, FanoutNode],
        release_key: ReleaseKey,
        files: Sequence[SendFileSpec],
        manifest_record: Mapping[str, Any],
    ) -> dict[str, ZoneDistributionResult]:
        """Distribute one release across all zones in ``pool_topology`` in parallel."""
        if not pool_topology.zones:
            return {}
        results: dict[str, ZoneDistributionResult] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(pool_topology.zones)) as pool:
            futs = {
                pool.submit(
                    self.distribute_zone,
                    zone_topology=ztopo,
                    nodes={nid: nodes[nid] for nid in ztopo.members if nid in nodes},
                    release_key=release_key,
                    files=files,
                    manifest_record=manifest_record,
                ): zone_name
                for zone_name, ztopo in pool_topology.zones.items()
            }
            for fut, zone_name in futs.items():
                results[zone_name] = fut.result()
        return results
