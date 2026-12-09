"""End-to-end stress and fault-drill suite for direct weight streaming.

Simulates a full 16-trainer (by-node sharded, zero single-node aggregation) to
8-receiver same-zone MI355X pool (bounded binary-tree P2P fanout, fanout=2)
with a throttled R2-like object store and asynchronous sidecar archiving.

Scenarios covered:
  1. Full 16x8 direct streaming + tree P2P fanout + throttled R2 async archive:
     verifies byte-for-byte & SHA-256 parity across all 8 receivers, strict 1x
     WAN egress (87.5% WAN savings vs 8x un-fanned push) with 7x intra-pool P2P
     fanout, non-blocking hot-swap ahead of 5x-slower R2 archive commit, plus
     quantified throughput, tracemalloc heap peak, and process RSS metrics.
  2. release_delta v1 and v2 (zstd) encode-while-streaming pipeline on 16x8:
     verifies per-node online delta encoding, 1x WAN + 7x P2P delta delivery,
     local DeltaMirror.materialize reconstruction with byte-for-byte & SHA-256
     parity across all 8 receivers, and significant wire compression.
  3. Mid-transfer disconnect + RESUME incremental recovery (60% cut):
     verifies real TLS 1.3 stream disconnects trigger automatic RESUME skipping
     already-verified chunks without full re-transfer and converging all 8
     receivers to READY byte-for-byte.
  4. Primary Seed kill at ~50% transfer + automatic Seed re-election:
     verifies bitmap-ranked Seed re-election, forwarding-tree rebuild, Trainer
     RESUME skipping verified chunks on the new Seed, and lossless convergence
     of all 7 surviving MI355X receivers.
  5. 9th late-joining node (late_joiner) recovery from async archived store:
     verifies exponential backoff across ReleaseIncomplete while the throttled
     AsyncArchiveQueue is still uploading, followed by automatic object-store
     fallback recovery and verified load (0 dropped releases, 0 deadlocks).
"""

from __future__ import annotations

import hashlib
import json
import os
import resource
import sys
import threading
import time
import tracemalloc
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from yeto.rl.adapters.sampler_engines.fake import FakeEngine
from yeto.rl.engine import engine_agent as ea
from yeto.rl.engine import release_baseline as rb
from yeto.rl.engine import release_delta as rd
from yeto.rl.engine import release_nodes as rn
from yeto.rl.engine import weight_fanout as wf
from yeto.rl.engine import weight_stream as ws
from yeto.rl.engine.host_loader import (
    PREFETCH_EVENT as HOST_PREFETCH_EVENT,
    AgentResolvingReleases,
    HostEnginePool,
)
from yeto.rl.engine.object_store import DirectoryObjectStore, upload_file
from yeto.rl.engine.policy_release import (
    PolicyRelease,
    PolicyReleaseStore,
    check_release_files,
)
from yeto.rl.engine.resume import CheckpointStore
from yeto.rl.engine.sampler_checks import PostLoadChecks
from yeto.rl.engine.weight_archive import (
    EVENT_ARCHIVED,
    ArchiveJob,
    ArchiveMode,
    ArchiveState,
    AsyncArchiveQueue,
)

NUM_TRAINERS = 16
NUM_SAMPLERS = 8
POOL_ZONE = "zone-a"
TREE_FANOUT = 2


@pytest.fixture(autouse=True)
def _no_download_spread(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YETO_RL_RELEASE_SPREAD_S", "0")


# ------------------------------------------------------------------ helpers


class _Tape(list):
    """In-memory structured event tape."""

    def __call__(self, event: str, **fields: Any) -> None:
        self.append({"event": event, **fields})

    def events(self, name: str | None = None) -> list[dict[str, Any]]:
        return [row for row in self if name is None or row["event"] == name]


class _ObjectBackedStore(CheckpointStore):
    """CheckpointStore backed by a shared DirectoryObjectStore."""

    def __init__(self, objects: DirectoryObjectStore) -> None:
        super().__init__(objects.root)
        self.objects = objects


class _ThrottledR2ObjectStore(DirectoryObjectStore):
    """DirectoryObjectStore simulating a rate-limited / gated R2 bucket."""

    def __init__(self, root: Path, *, max_write_mbps: float | None = None) -> None:
        super().__init__(root)
        self.max_write_mbps = max_write_mbps
        self.gate = threading.Event()
        self.gate.set()
        self.write_started = threading.Event()
        self._lock = threading.Lock()
        self.write_bytes = 0
        self.write_keys: list[str] = []

    def _pace_and_wait(self, nbytes: int) -> None:
        self.write_started.set()
        self.gate.wait(timeout=20.0)
        rate = self.max_write_mbps
        if rate is not None and rate > 0 and nbytes > 0:
            time.sleep(float(nbytes) / (rate * 1_000_000.0))

    def write_file(self, key: str, source: str | Path) -> None:
        size = Path(source).stat().st_size
        self._pace_and_wait(size)
        super().write_file(key, source)
        with self._lock:
            self.write_bytes += size
            self.write_keys.append(key)

    def write(self, key: str, data: bytes) -> None:
        self._pace_and_wait(len(data))
        super().write(key, data)
        with self._lock:
            self.write_bytes += len(data)
            self.write_keys.append(key)


class _CountingReleaseStore(PolicyReleaseStore):
    """PolicyReleaseStore recording every object-store resolve call."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.resolve_calls: list[tuple[int, bool]] = []

    def resolve(self, release: PolicyRelease, *, from_store: bool = False, only: Any = None) -> Path:
        self.resolve_calls.append((int(release.seq), bool(from_store)))
        return super().resolve(release, from_store=from_store, only=only)


class _LocalAgentPoolMember(FakeEngine):
    """In-process pool member forwarding HostLoader control calls to EngineAgent."""

    pool_member = True
    reloads_in_place = True

    def __init__(self, agent: ea.EngineAgent) -> None:
        super().__init__(token_reply=lambda prompt, i: [7, 7], in_place=True)
        self.agent = agent

    def start(self, release: Any, version: int) -> Any:
        return super().start(None, version)

    def load(self, release: Any, version: int) -> Any:
        if isinstance(release, PolicyRelease):
            self.agent.load(ea.record_of(release))
        elif hasattr(release, "release") and isinstance(release.release, PolicyRelease):
            self.agent.load(ea.record_of(release.release))
        return super().load(None, version)

    def agent_state(self, fresh: bool = False) -> dict[str, Any]:
        return self.agent.state()

    def agent_stream_status(self, seq: int) -> dict[str, Any]:
        return self.agent.stream_status(int(seq))

    def agent_call(self, method: str, path: str, body: Any = None) -> tuple[int, Any]:
        if method == "GET" and path.startswith("/agent/stream_status"):
            seq = int(path.rsplit("=", 1)[1])
            return 200, self.agent.stream_status(seq)
        if method == "POST" and path == "/agent/prefetch":
            hint = (body or {}).get("direct_stream_hint")
            return 202, self.agent.prefetch(
                (body or {}).get("record"),
                from_store=bool((body or {}).get("from_store", False)),
                direct_stream_hint=hint,
            )
        if method == "GET" and path.startswith("/agent/ready"):
            seq = int(path.rsplit("=", 1)[1])
            return 200, self.agent.ready(seq)
        if method == "POST" and path == "/agent/mark_served":
            return 200, self.agent.mark_served(int((body or {})["seq"]))
        return 404, {"error_kind": "not_found", "message": path}


def _checks() -> PostLoadChecks:
    return PostLoadChecks(expected_expert_matrices=None, fixed_prompts=(), probe_pairs=(("Q", " 7"),))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _rss_peak_mib() -> float:
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return raw / (1024.0 * 1024.0)
    return raw / 1024.0


def _v2_zstd_available() -> bool:
    try:
        rd._zstd()
        return True
    except Exception:
        return False


def _make_bf16_safetensors(path: Path, words: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tensor = torch.from_numpy(words.view(np.uint16)).view(torch.bfloat16)
    save_file({"weight": tensor}, str(path))


def _make_release_store(
    tmp_path: Path,
    name: str,
    *,
    objects: DirectoryObjectStore,
) -> _CountingReleaseStore:
    ckpt = _ObjectBackedStore(objects)
    mirror = rd.DeltaMirror(tmp_path / f"{name}_mirror", scope=name)
    return _CountingReleaseStore(ckpt, cache_dir=tmp_path / f"{name}_cache", mirror=mirror, clock=lambda: 100.0)


def _wait_ready(agent: ea.EngineAgent, seq: int, timeout: float = 20.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        info = agent.ready(seq)
        if info.get("on_disk") or info.get("error_kind"):
            return info
        time.sleep(0.01)
    raise AssertionError(f"seq {seq} did not settle within {timeout}s: {agent.ready(seq)} / {agent.stream_status(seq)}")


def _wait_nodes_ready(
    nodes: dict[str, wf.FanoutNode],
    eids: list[str],
    rk: ws.ReleaseKey,
    *,
    timeout: float = 25.0,
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if all(nodes[eid].stream_status(rk).state == ws.SessionState.READY for eid in eids):
            return
        time.sleep(0.01)
    states = {eid: (nodes[eid].stream_status(rk).state.value, nodes[eid].stream_status(rk).failure_reason) for eid in eids}
    raise AssertionError(f"nodes did not reach READY within {timeout}s: {states}")


def _verify_release_dir_exact(
    ready_dir: Path,
    release: PolicyRelease,
    expected_files: dict[str, bytes],
    expected_sha256: dict[str, str],
) -> None:
    check_release_files(release, ready_dir)
    for fname, expected_bytes in expected_files.items():
        actual_path = ready_dir / fname
        assert actual_path.is_file(), f"missing file {fname} in {ready_dir}"
        actual_bytes = actual_path.read_bytes()
        assert actual_bytes == expected_bytes, f"byte mismatch for {fname}"
        assert _sha256_bytes(actual_bytes) == expected_sha256[fname], f"sha256 mismatch for {fname}"


def _spin_up_mi355x_pool(
    tmp_path: Path,
    *,
    ca: ws.MtlsCertAuthority,
    run_id: str,
    objects: DirectoryObjectStore,
    num_samplers: int = NUM_SAMPLERS,
    ring_buffer_bytes: int = 16 * 1024 * 1024,
    ack_window: int = 4,
    stream_timeout_s: float = 20.0,
    on_file_verified: Any = None,
    on_chunk_forwarded: Any = None,
) -> tuple[
    dict[tuple[str, str], tuple[str, int]],
    dict[str, wf.FanoutNode],
    dict[str, ea.EngineAgent],
    dict[str, _CountingReleaseStore],
    dict[str, _Tape],
    list[wf.FanoutMember],
]:
    endpoints: dict[tuple[str, str], tuple[str, int]] = {}
    nodes: dict[str, wf.FanoutNode] = {}
    agents: dict[str, ea.EngineAgent] = {}
    stores: dict[str, _CountingReleaseStore] = {}
    tapes: dict[str, _Tape] = {}
    members: list[wf.FanoutMember] = []

    for k in range(num_samplers):
        eid = f"mi355x-{k}"
        store = _make_release_store(tmp_path, eid, objects=objects)
        stores[eid] = store
        identity = ws.PeerIdentity(cluster_id=POOL_ZONE, node_id=eid, run_id=run_id, role=wf.ROLE_RELAY)
        transport = ws.LoopbackMtlsTransport(ca=ca, identity=identity, peer_endpoints=endpoints)
        node = wf.FanoutNode(
            engine_id=eid,
            pool_zone=POOL_ZONE,
            transport=transport,
            cache_dir=store.cache_dir,
            run_id=run_id,
            ring_buffer_bytes=ring_buffer_bytes,
            ack_window=ack_window,
            stream_timeout_s=stream_timeout_s,
            manifest_wait_timeout_s=stream_timeout_s,
            on_chunk_forwarded=on_chunk_forwarded,
        )
        node.start()
        if on_file_verified is not None and k == 0:
            # Attach optional early-verification observer on primary seed.
            orig_get_or_create = node._get_or_create_session

            def _wrapped_get_or_create(rk: ws.ReleaseKey, _orig: Any = orig_get_or_create) -> Any:
                sess, pipe = _orig(rk)
                prev_cb = sess._on_file_verified

                def _chained(fname: str, fpath: Path) -> None:
                    if prev_cb is not None:
                        prev_cb(fname, fpath)
                    on_file_verified(fname, fpath)

                sess._on_file_verified = _chained
                return sess, pipe

            node._get_or_create_session = _wrapped_get_or_create  # type: ignore[method-assign]

        tape = _Tape()
        tapes[eid] = tape
        agent = ea.EngineAgent(
            FakeEngine(token_reply=lambda p, i: [7, 7], in_place=True),
            store,
            engine_id=eid,
            incarnation=f"inc-{eid}",
            emit=tape,
            checks=_checks(),
            direct_stream=node,
        )
        agent.boot()
        nodes[eid] = node
        agents[eid] = agent
        members.append(
            wf.FanoutMember(
                engine_id=eid,
                pool_zone=POOL_ZONE,
                fanout_endpoint=node.fanout_endpoint,
                direct_stream_capable=True,
            )
        )

    return endpoints, nodes, agents, stores, tapes, members


def _build_16_trainer_sharded_payloads(
    tmp_path: Path,
    *,
    tag: str,
    shards_per_trainer: int,
    shard_bytes: int,
    seed: int = 101,
) -> tuple[list[Path], list[list[int]], dict[str, bytes], dict[str, str]]:
    """Generate deterministic per-trainer sharded files without any single-node aggregation."""
    writers = list(range(NUM_TRAINERS))
    total_shards = NUM_TRAINERS * shards_per_trainer
    node_dirs = [tmp_path / f"{tag}_trainer_{i:02d}" / "v1" for i in range(NUM_TRAINERS)]
    for d in node_dirs:
        d.mkdir(parents=True, exist_ok=True)

    node_owned: list[list[int]] = [[] for _ in range(NUM_TRAINERS)]
    weight_map: dict[str, str] = {}
    for idx in range(1, total_shards + 1):
        owner = rn.shard_owner(idx, writers)
        node_owned[owner].append(idx)
        weight_map[f"model.layers.{idx}.moe.experts.w1.weight"] = rn.shard_name(idx)

    expected_files: dict[str, bytes] = {}
    expected_sha256: dict[str, str] = {}
    rng = np.random.default_rng(seed)
    for idx in range(1, total_shards + 1):
        fname = rn.shard_name(idx)
        payload = rng.integers(0, 256, size=shard_bytes, dtype=np.uint8).tobytes()
        expected_files[fname] = payload
        expected_sha256[fname] = _sha256_bytes(payload)

    config_bytes = json.dumps({"model_type": "k31-sim", "num_hidden_layers": total_shards, "tag": tag}).encode("utf-8")
    index_bytes = json.dumps(
        {"metadata": {"total_size": total_shards * shard_bytes}, "weight_map": weight_map},
        sort_keys=True,
        indent=2,
    ).encode("utf-8")
    expected_files["config.json"] = config_bytes
    expected_files[rn.INDEX_FILE] = index_bytes
    expected_sha256["config.json"] = _sha256_bytes(config_bytes)
    expected_sha256[rn.INDEX_FILE] = _sha256_bytes(index_bytes)
    return node_dirs, node_owned, expected_files, expected_sha256


def _make_sharded_archive_uploader(
    objects: DirectoryObjectStore,
    release_dir: str,
    node_dirs: list[Path],
) -> Any:
    """Upload each trainer node's own local shard directory directly to R2 (no aggregation)."""

    def _upload(job: ArchiveJob) -> int:
        prefix = f"{release_dir}/{job.path}"
        uploaded = 0
        for d in node_dirs:
            for fname in sorted(rn.local_files(d)):
                fpath = d / fname
                upload_file(objects, f"{prefix}/{fname}", fpath)
                uploaded += fpath.stat().st_size
        return uploaded

    return _upload


# ------------------------------------------------------------------ Scenario 1


def test_e2e_16x8_full_direct_stream_p2p_fanout_and_throttled_r2_archive(tmp_path: Path) -> None:
    """Scenario 1: 16 Trainers x 8 same-zone MI355X full direct stream + fanout=2 + 5x slower R2 archive."""
    run_id = "drill-16x8-full"
    shards_per_trainer = 2
    shard_bytes = 96 * 1024  # 32 shards x 96 KiB = 3.0 MiB (+ metadata)
    chunk_bytes = 48 * 1024

    node_dirs, node_owned, expected_files, expected_sha256 = _build_16_trainer_sharded_payloads(
        tmp_path,
        tag="full",
        shards_per_trainer=shards_per_trainer,
        shard_bytes=shard_bytes,
        seed=11,
    )
    total_release_bytes = sum(len(b) for b in expected_files.values())
    total_shards = NUM_TRAINERS * shards_per_trainer
    rk = ws.ReleaseKey(seq=1, version=1, path="r1-v1", policy_hash="hash-drill-full-v1")

    objects = _ThrottledR2ObjectStore(tmp_path / "r2_objects")
    trainer_store = PolicyReleaseStore(_ObjectBackedStore(objects), cache_dir=tmp_path / "trainer_cache", clock=lambda: 10.0)
    archive_events: list[dict[str, Any]] = []

    first_shard_verified = threading.Event()
    verified_at: dict[str, float] = {}
    written_at: dict[str, float] = {}
    timing_lock = threading.Lock()

    def _on_seed_file_verified(fname: str, _fpath: Path) -> None:
        with timing_lock:
            verified_at[fname] = time.perf_counter()
        if fname == rn.shard_name(1):
            first_shard_verified.set()

    with ws.MtlsCertAuthority() as ca:
        endpoints, nodes, agents, stores, tapes, members = _spin_up_mi355x_pool(
            tmp_path,
            ca=ca,
            run_id=run_id,
            objects=objects,
            ring_buffer_bytes=2 * 1024 * 1024,
            ack_window=8,
            on_file_verified=_on_seed_file_verified,
        )
        trainer_transports = [
            ws.LoopbackMtlsTransport(
                ca=ca,
                identity=ws.PeerIdentity(cluster_id="trainer", node_id=f"b300-{i:02d}", run_id=run_id, role="trainer"),
                peer_endpoints=endpoints,
            )
            for i in range(NUM_TRAINERS)
        ]

        archive_queue: AsyncArchiveQueue | None = None
        try:
            ztopo = wf.build_zone_topology(POOL_ZONE, members, fanout=TREE_FANOUT, seeds_per_zone=1)
            assert ztopo.seeds == ("mi355x-0",)
            assert len(ztopo.members) == NUM_SAMPLERS
            assert all(len(children) <= TREE_FANOUT for children in ztopo.children.values())
            for node in nodes.values():
                node.set_topology(rk, ztopo)

            seed_id = ztopo.primary_seed
            seed_service = ws.service_route(run_id, seed_id)

            pushers = [
                ws.NodeStreamPusher(
                    trainer_transports[i],
                    peer_id=seed_id,
                    service=seed_service,
                    run_id=run_id,
                    release_key=rk,
                    staged_dir=node_dirs[i],
                    sender_node_id=f"b300-{i:02d}",
                    total_senders=NUM_TRAINERS,
                    chunk_bytes=chunk_bytes,
                    ack_window=8,
                    max_buffer_bytes=512 * 1024,
                )
                for i in range(NUM_TRAINERS)
            ]

            reports: list[ws.NodePushReport | None] = [None] * NUM_TRAINERS
            errors: list[BaseException] = []

            rss_before_mib = _rss_peak_mib()
            tracemalloc.start()
            t_stream_start = time.perf_counter()

            def _run_trainer(i: int) -> None:
                try:
                    for pos, bucket_idx in enumerate(node_owned[i]):
                        if i == NUM_TRAINERS - 1 and pos == shards_per_trainer - 1:
                            assert first_shard_verified.wait(timeout=15.0), "shard 1 did not stream before final write"
                        fname = rn.shard_name(bucket_idx)
                        fpath = node_dirs[i] / fname
                        fpath.write_bytes(expected_files[fname])
                        with timing_lock:
                            written_at[fname] = time.perf_counter()
                        pushers[i].on_shard_written(fname, fpath, len(expected_files[fname]))
                    if i == 0:
                        for meta in ("config.json", rn.INDEX_FILE):
                            mpath = node_dirs[0] / meta
                            mpath.write_bytes(expected_files[meta])
                            pushers[0].submit_file(meta, mpath)
                    reports[i] = pushers[i].finish(raise_on_error=True)
                except BaseException as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=_run_trainer, args=(i,)) for i in range(NUM_TRAINERS)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=30.0)
                assert not t.is_alive()
            assert not errors, errors

            # Confirm zero single-node shard aggregation on trainer disks.
            for i in range(NUM_TRAINERS):
                local = set(rn.local_files(node_dirs[i]))
                expected_local = {rn.shard_name(idx) for idx in node_owned[i]}
                if i == 0:
                    expected_local |= {"config.json", rn.INDEX_FILE}
                assert local == expected_local

            # Confirm pipelining: shard 1 verified on Seed before the last shard was written.
            assert verified_at[rn.shard_name(1)] < written_at[rn.shard_name(total_shards)]

            shares = [
                rn.NodeShare(node=f"n{i}", host=f"b300-{i:02d}", files=rn.local_files(node_dirs[i]))
                for i in range(NUM_TRAINERS)
            ]
            node_upload = rn.publish_direct_node_shares(
                shares,
                rk,
                lambda _s: [r.to_node_result() for r in reports if r is not None],
                index_path=node_dirs[0] / rn.INDEX_FILE,
                log=lambda _line: None,
            )
            release = PolicyRelease(
                seq=1,
                version=1,
                policy_hash=rk.policy_hash,
                path=rk.path,
                buffer_selected=0,
                released_at=10.0,
                files=node_upload.files,
                file_sha256=dict(expected_sha256),
            )
            ws.push_release_manifest(
                trainer_transports[0],
                peer_id=seed_id,
                service=seed_service,
                run_id=run_id,
                release_key=rk,
                record=asdict(release),
                sender_node_id="b300-00",
                total_senders=NUM_TRAINERS,
                chunk_bytes=chunk_bytes,
            )

            all_eids = [f"mi355x-{k}" for k in range(NUM_SAMPLERS)]
            _wait_nodes_ready(nodes, all_eids, rk, timeout=25.0)
            direct_stream_s = max(1e-4, time.perf_counter() - t_stream_start)
            _, heap_peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            # Start throttled R2 async archive at 5x slower than direct-stream effective rate.
            direct_mbps = (total_release_bytes / 1_000_000.0) / direct_stream_s
            throttled_r2_mbps = direct_mbps / 5.0
            objects.max_write_mbps = throttled_r2_mbps
            objects.gate.clear()  # Hold R2 upload in flight while all 8 MI355X hot-swap.

            archive_queue = AsyncArchiveQueue(
                trainer_store,
                mode=ArchiveMode.ASYNC,
                snapshot_root=tmp_path / "archive_snaps",
                upload_fn=_make_sharded_archive_uploader(objects, trainer_store.release_dir, node_dirs),
                on_event=archive_events.append,
            )
            archive_job = archive_queue.enqueue(release, node_dirs[0])
            assert archive_job.state in (ArchiveState.PENDING, ArchiveState.RUNNING)
            assert objects.write_started.wait(timeout=5.0)
            assert trainer_store.latest() is None  # R2 archive has NOT committed yet.

            # HostLoader resolves & hot-swaps all 8 MI355X nodes with zero R2 reads while R2 is still blocked.
            pool = HostEnginePool({eid: _LocalAgentPoolMember(agents[eid]) for eid in all_eids})
            pool.start(None, 0)
            host_tape = _Tape()
            resolving = AgentResolvingReleases(
                trainer_store, pool, quorum_s=15.0, poll_s=0.01, emit=host_tape, direct_stream_enabled=True
            )
            fetched = resolving.resolve(release)
            assert set(fetched.engines) == set(all_eids)

            for eid in all_eids:
                ready = _wait_ready(agents[eid], release.seq)
                assert ready["on_disk"] is True
                expected_src = ea.DELIVERY_DIRECT_WAN if eid == seed_id else ea.DELIVERY_P2P_FANOUT
                assert ready["delivery_source"] == expected_src
                assert ready["fallback_reason"] is None
                assert stores[eid].resolve_calls == []
                sess = nodes[eid].get_session(rk)
                assert sess is not None and sess.ready_dir is not None
                _verify_release_dir_exact(sess.ready_dir, release, expected_files, expected_sha256)
                loaded = agents[eid].load(ea.record_of(release))
                assert loaded["state"]["served"]["seq"] == 1

            # Confirm all 8 MI355X nodes hot-swapped while R2 archive was still in flight!
            assert trainer_store.latest() is None

            # Verify strict 1x WAN ingress (87.5% savings vs 8x direct push) and 7x intra-pool LAN P2P.
            total_wan_bytes = sum(n.stats.wan_bytes_received for n in nodes.values())
            total_p2p_bytes = sum(n.stats.p2p_bytes_received for n in nodes.values())
            assert total_wan_bytes == total_release_bytes
            assert nodes[seed_id].stats.wan_bytes_received == total_release_bytes
            for eid in all_eids:
                if eid != seed_id:
                    assert nodes[eid].stats.wan_bytes_received == 0
            assert total_p2p_bytes == (NUM_SAMPLERS - 1) * total_release_bytes
            unfan_wan_bytes = NUM_SAMPLERS * total_release_bytes
            wan_saving_ratio = 1.0 - (total_wan_bytes / unfan_wan_bytes)
            assert wan_saving_ratio == pytest.approx(0.875, abs=1e-9)

            host_ev = host_tape.events(HOST_PREFETCH_EVENT)[-1]
            assert host_ev["direct_hit_rate"] == 1.0
            assert host_ev["wan_bytes"] == total_release_bytes
            assert host_ev["p2p_bytes"] == (NUM_SAMPLERS - 1) * total_release_bytes
            assert host_ev["store_bytes"] == 0

            # Unblock throttled R2 archive and confirm background commit completes cleanly.
            t_archive_release = time.perf_counter()
            objects.gate.set()
            assert archive_queue.wait_idle(timeout_s=20.0)
            archive_s = max(1e-4, time.perf_counter() - t_archive_release)
            archive_mbps = (total_release_bytes / 1_000_000.0) / archive_s

            archived_ev = [e for e in archive_events if e["event"] == EVENT_ARCHIVED][-1]
            assert archived_ev["archive_ok"] is True
            assert archived_ev["archive_state"] == ArchiveState.ARCHIVED.value
            latest = trainer_store.latest()
            assert latest is not None and latest.seq == 1 and latest.path == rk.path
            # Confirm RELEASE.json was committed before LATEST.json.
            rec_idx = objects.write_keys.index(f"{trainer_store.release_dir}/{rk.path}/RELEASE.json")
            lat_idx = objects.write_keys.index(f"{trainer_store.release_dir}/LATEST.json")
            assert rec_idx < lat_idx
            assert archive_mbps <= direct_mbps / 4.0  # Archive ~5x slower than direct stream.

            seed_ring = nodes[seed_id].get_ring_buffer_stats(rk)
            assert seed_ring is not None
            assert seed_ring.peak_bytes <= 2 * 1024 * 1024
            assert seed_ring.evictions > 0

            heap_peak_mib = heap_peak_bytes / (1024.0 * 1024.0)
            rss_peak_mib = _rss_peak_mib()
            rss_delta_mib = max(0.0, rss_peak_mib - rss_before_mib)
            # Bounded heap and incremental RSS across all 24 in-process simulated nodes (16 trainers + 8 MI355X).
            assert heap_peak_mib < 256.0
            assert rss_delta_mib < 512.0

            print(
                f"\n[DRILL-1 FULL 16x8] release_bytes={total_release_bytes} "
                f"direct_s={direct_stream_s:.3f}s direct_mbps={direct_mbps:.2f} "
                f"wan_bytes={total_wan_bytes} (1x vs 8x={unfan_wan_bytes}, saved={wan_saving_ratio * 100:.1f}%) "
                f"p2p_bytes={total_p2p_bytes} (7x) "
                f"archive_s={archive_s:.3f}s archive_mbps={archive_mbps:.2f} "
                f"slowdown={direct_mbps / archive_mbps:.2f}x "
                f"heap_peak_mib={heap_peak_mib:.2f} rss_peak_mib={rss_peak_mib:.1f}"
            )
        finally:
            if tracemalloc.is_tracing():
                tracemalloc.stop()
            objects.gate.set()
            if archive_queue is not None:
                archive_queue.close(drain=True, timeout_s=10.0)
            for agent in agents.values():
                agent.stop()
            for node in nodes.values():
                node.close()
            for tr in trainer_transports:
                tr.close()


# ------------------------------------------------------------------ Scenario 2


@pytest.mark.parametrize(
    "delta_fmt",
    [1, pytest.param(2, marks=pytest.mark.skipif(not _v2_zstd_available(), reason="zstd unavailable"))],
)
def test_e2e_16x8_release_delta_pipeline_v1_and_v2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, delta_fmt: int
) -> None:
    """Scenario 2: release_delta v1/v2 encode-while-streaming on 16x8 with DeltaMirror reconstruction."""
    monkeypatch.setattr(rd, "MIN_DELTA_BYTES", 1024)
    run_id = f"drill-16x8-delta-v{delta_fmt}"
    chunk_bytes = 16 * 1024
    words_per_shard = 64 * 1024  # 128 KiB bf16 safetensors per trainer (16 shards = 2.0 MiB full)

    objects = _ThrottledR2ObjectStore(tmp_path / f"r2_delta_v{delta_fmt}")
    all_eids = [f"mi355x-{k}" for k in range(NUM_SAMPLERS)]

    # Build v1 (base) and v2 (1% bf16 words flipped) safetensors shards per trainer node (no aggregation).
    trainer_roots = [tmp_path / f"delta_v{delta_fmt}_t{i:02d}" for i in range(NUM_TRAINERS)]
    v1_dirs = [r / "v1" for r in trainer_roots]
    v2_dirs = [r / "v2" for r in trainer_roots]
    v1_expected: dict[str, bytes] = {}
    v1_sha: dict[str, str] = {}
    v2_expected: dict[str, bytes] = {}
    v2_sha: dict[str, str] = {}
    weight_map: dict[str, str] = {}

    rng = np.random.default_rng(700 + delta_fmt)
    for i in range(NUM_TRAINERS):
        fname = rn.shard_name(i + 1)
        weight_map[f"model.layers.{i + 1}.w.weight"] = fname
        base_words = rng.integers(0, 1 << 16, size=words_per_shard, dtype=np.uint16)
        next_words = base_words.copy()
        flip_idx = rng.choice(words_per_shard, size=max(1, words_per_shard // 100), replace=False)
        next_words[flip_idx] ^= 1

        _make_bf16_safetensors(v1_dirs[i] / fname, base_words)
        _make_bf16_safetensors(v2_dirs[i] / fname, next_words)
        v1_raw = (v1_dirs[i] / fname).read_bytes()
        v2_raw = (v2_dirs[i] / fname).read_bytes()
        v1_expected[fname] = v1_raw
        v1_sha[fname] = _sha256_bytes(v1_raw)
        v2_expected[fname] = v2_raw
        v2_sha[fname] = _sha256_bytes(v2_raw)

    idx_bytes = json.dumps({"weight_map": weight_map}, sort_keys=True).encode("utf-8")
    (v1_dirs[0] / rn.INDEX_FILE).write_bytes(idx_bytes)
    (v2_dirs[0] / rn.INDEX_FILE).write_bytes(idx_bytes)
    v1_expected[rn.INDEX_FILE] = idx_bytes
    v1_sha[rn.INDEX_FILE] = _sha256_bytes(idx_bytes)
    v2_expected[rn.INDEX_FILE] = idx_bytes
    v2_sha[rn.INDEX_FILE] = _sha256_bytes(idx_bytes)

    rk1 = ws.ReleaseKey(seq=1, version=1, path="r1-v1", policy_hash=f"hash-dv{delta_fmt}-v1")
    rk2 = ws.ReleaseKey(seq=2, version=2, path="r2-v2", policy_hash=f"hash-dv{delta_fmt}-v2")

    observed_delta_magics: dict[str, bytes] = {}
    magic_lock = threading.Lock()
    expected_magic = rd.MAGIC if delta_fmt == 1 else rd.MAGIC_V2

    def _on_seed_delta_verified(fname: str, fpath: Path) -> None:
        if fpath.name.endswith(rd.DELTA_SUFFIX):
            tail = fpath.read_bytes()[-len(expected_magic) :]
            with magic_lock:
                observed_delta_magics[fname] = tail

    with ws.MtlsCertAuthority() as ca:
        endpoints, nodes, agents, stores, _tapes, members = _spin_up_mi355x_pool(
            tmp_path,
            ca=ca,
            run_id=run_id,
            objects=objects,
            on_file_verified=_on_seed_delta_verified,
        )
        trainer_transports = [
            ws.LoopbackMtlsTransport(
                ca=ca,
                identity=ws.PeerIdentity(cluster_id="trainer", node_id=f"b300-{i:02d}", run_id=run_id, role="trainer"),
                peer_endpoints=endpoints,
            )
            for i in range(NUM_TRAINERS)
        ]
        try:
            ztopo = wf.build_zone_topology(POOL_ZONE, members, fanout=TREE_FANOUT, seeds_per_zone=1)
            seed_id = ztopo.primary_seed
            seed_service = ws.service_route(run_id, seed_id)

            # ---- Phase 1: stream v1 full baseline across 16x8 so every MI355X has local base ----
            for node in nodes.values():
                node.set_topology(rk1, ztopo)

            v1_pushers = [
                ws.NodeStreamPusher(
                    trainer_transports[i],
                    peer_id=seed_id,
                    service=seed_service,
                    run_id=run_id,
                    release_key=rk1,
                    staged_dir=v1_dirs[i],
                    sender_node_id=f"b300-{i:02d}",
                    total_senders=NUM_TRAINERS,
                    chunk_bytes=chunk_bytes,
                    max_buffer_bytes=256 * 1024,
                )
                for i in range(NUM_TRAINERS)
            ]
            v1_errors: list[BaseException] = []

            def _push_v1(i: int) -> None:
                try:
                    for fname in sorted(rn.local_files(v1_dirs[i])):
                        v1_pushers[i].submit_file(fname, v1_dirs[i] / fname)
                    v1_pushers[i].finish(raise_on_error=True)
                except BaseException as exc:
                    v1_errors.append(exc)

            t1 = [threading.Thread(target=_push_v1, args=(i,)) for i in range(NUM_TRAINERS)]
            for t in t1:
                t.start()
            for t in t1:
                t.join(timeout=30.0)
            assert not v1_errors, v1_errors

            r1 = PolicyRelease(
                seq=1,
                version=1,
                policy_hash=rk1.policy_hash,
                path=rk1.path,
                buffer_selected=0,
                released_at=1.0,
                files={n: len(b) for n, b in sorted(v1_expected.items())},
                file_sha256=dict(v1_sha),
            )
            ws.push_release_manifest(
                trainer_transports[0],
                peer_id=seed_id,
                service=seed_service,
                run_id=run_id,
                release_key=rk1,
                record=asdict(r1),
                sender_node_id="b300-00",
                total_senders=NUM_TRAINERS,
                chunk_bytes=chunk_bytes,
            )
            _wait_nodes_ready(nodes, all_eids, rk1, timeout=25.0)
            for eid in all_eids:
                assert _wait_ready(agents[eid], 1)["on_disk"] is True

            # Promote per-trainer local v1 directories to current baseline (two-phase ReleaseBaselines).
            base_stamp = rb.BaselineStamp(1, rk1.path)
            for i in range(NUM_TRAINERS):
                rb.promote(v1_dirs[i], base_stamp)

            # Snapshot pre-v2 WAN/P2P counters.
            wan_before = sum(n.stats.wan_bytes_received for n in nodes.values())
            p2p_before = sum(n.stats.p2p_bytes_received for n in nodes.values())

            # ---- Phase 2: encode-while-streaming v2 delta across 16x8 ----
            for node in nodes.values():
                node.set_topology(rk2, ztopo)

            v2_reports: list[ws.NodePushReport | None] = [None] * NUM_TRAINERS
            v2_errors: list[BaseException] = []
            t_delta_start = time.perf_counter()

            def _push_v2_delta(i: int) -> None:
                try:
                    local_names = sorted(rn.local_files(v2_dirs[i]))
                    local_base_sha = {n: v1_sha[n] for n in local_names}
                    encode_cfg = {"base": base_stamp.to_json(), "base_sha256": local_base_sha, "fmt": delta_fmt}
                    pusher = rn.create_node_stream_pusher(
                        trainer_transports[i],
                        peer_id=seed_id,
                        service=seed_service,
                        run_id=run_id,
                        release_key=rk2,
                        staged_dir=v2_dirs[i],
                        sender_node_id=f"b300-{i:02d}",
                        total_senders=NUM_TRAINERS,
                        chunk_bytes=chunk_bytes,
                        max_buffer_bytes=256 * 1024,
                        encode=encode_cfg,
                        encode_workers=2,
                    )
                    for fname in local_names:
                        fpath = v2_dirs[i] / fname
                        pusher.on_shard_written(fname, fpath, fpath.stat().st_size)
                    v2_reports[i] = pusher.finish(raise_on_error=True)
                except BaseException as exc:
                    v2_errors.append(exc)

            t2 = [threading.Thread(target=_push_v2_delta, args=(i,)) for i in range(NUM_TRAINERS)]
            for t in t2:
                t.start()
            for t in t2:
                t.join(timeout=30.0)
            assert not v2_errors, v2_errors

            shares = [
                rn.NodeShare(node=f"n{i}", host=f"b300-{i:02d}", files=rn.local_files(v2_dirs[i]))
                for i in range(NUM_TRAINERS)
            ]
            node_upload = rn.publish_direct_node_shares(
                shares,
                rk2,
                lambda _s: [r.to_node_result() for r in v2_reports if r is not None],
                index_path=v2_dirs[0] / rn.INDEX_FILE,
                log=lambda _line: None,
                encoded=True,
            )
            assert node_upload.entries is not None
            for i in range(NUM_TRAINERS):
                assert node_upload.entries[rn.shard_name(i + 1)].mode == rd.DELTA

            full_v2_bytes = sum(len(b) for b in v2_expected.values())
            delta_wire_bytes = sum(node_upload.files.values())
            compression_ratio = delta_wire_bytes / full_v2_bytes
            assert compression_ratio < 0.25

            r2 = PolicyRelease(
                seq=2,
                version=2,
                policy_hash=rk2.policy_hash,
                path=rk2.path,
                buffer_selected=10,
                released_at=2.0,
                files=node_upload.files,
                delta={
                    "base_seq": 1,
                    "base_path": rk1.path,
                    "base_version": 1,
                    "ratio": round(compression_ratio, 6),
                    "files": {n: e.to_dict() for n, e in sorted(node_upload.entries.items())},
                },
            )
            ws.push_release_manifest(
                trainer_transports[0],
                peer_id=seed_id,
                service=seed_service,
                run_id=run_id,
                release_key=rk2,
                record=asdict(r2),
                sender_node_id="b300-00",
                total_senders=NUM_TRAINERS,
                chunk_bytes=chunk_bytes,
            )
            _wait_nodes_ready(nodes, all_eids, rk2, timeout=25.0)
            delta_s = max(1e-4, time.perf_counter() - t_delta_start)

            # Verify Seed received genuine v1/v2 .ydelta wire format for all 16 shards.
            assert len(observed_delta_magics) == NUM_TRAINERS
            assert all(magic == expected_magic for magic in observed_delta_magics.values())

            # Verify every single MI355X reconstructed v2 via DeltaMirror byte-for-byte with 0 store calls.

            for eid in all_eids:
                ready2 = _wait_ready(agents[eid], 2)
                assert ready2["on_disk"] is True
                assert ready2["fallback_reason"] is None
                assert stores[eid].resolve_calls == []
                rebuilt_dir = stores[eid].mirror.root / rk2.path
                assert rebuilt_dir.is_dir()
                _verify_release_dir_exact(rebuilt_dir, r2, v2_expected, v2_sha)
                assert agents[eid].load(ea.record_of(r2))["state"]["served"]["seq"] == 2

            wan_delta = sum(n.stats.wan_bytes_received for n in nodes.values()) - wan_before
            p2p_delta = sum(n.stats.p2p_bytes_received for n in nodes.values()) - p2p_before
            assert wan_delta == delta_wire_bytes
            assert p2p_delta == (NUM_SAMPLERS - 1) * delta_wire_bytes

            print(
                f"\n[DRILL-2 DELTA v{delta_fmt} 16x8] full_bytes={full_v2_bytes} "
                f"delta_wire_bytes={delta_wire_bytes} ratio={compression_ratio:.4f} "
                f"(saving={(1.0 - compression_ratio) * 100:.1f}%) "
                f"wan_bytes={wan_delta} (1x) p2p_bytes={p2p_delta} (7x) elapsed_s={delta_s:.3f}s"
            )
        finally:
            for agent in agents.values():
                agent.stop()
            for node in nodes.values():
                node.close()
            for tr in trainer_transports:
                tr.close()


# ------------------------------------------------------------------ Scenario 3


def test_e2e_16x8_mid_transfer_disconnect_resume_no_full_retransfer(tmp_path: Path) -> None:
    """Scenario 3: mid-transfer disconnect at 60% triggers RESUME skipping verified chunks."""
    run_id = "drill-16x8-resume"
    shards_per_trainer = 1
    chunk_bytes = 16 * 1024
    chunks_per_shard = 10
    shard_bytes = chunk_bytes * chunks_per_shard  # 160 KiB per trainer -> 160 weight chunks + 2 metadata
    cut_after_chunks = 6  # Disconnect at 60% of each trainer's shard

    node_dirs, node_owned, expected_files, expected_sha256 = _build_16_trainer_sharded_payloads(
        tmp_path,
        tag="resume",
        shards_per_trainer=shards_per_trainer,
        shard_bytes=shard_bytes,
        seed=33,
    )
    rk = ws.ReleaseKey(seq=1, version=1, path="r1-v1", policy_hash="hash-drill-resume-v1")
    objects = _ThrottledR2ObjectStore(tmp_path / "r2_resume")
    all_eids = [f"mi355x-{k}" for k in range(NUM_SAMPLERS)]

    with ws.MtlsCertAuthority() as ca:
        endpoints, nodes, agents, stores, _tapes, members = _spin_up_mi355x_pool(
            tmp_path, ca=ca, run_id=run_id, objects=objects, ack_window=1
        )
        trainer_faults = [
            ws.FaultInjector(disconnect_after_chunks=cut_after_chunks, max_disconnects=1)
            for _ in range(NUM_TRAINERS)
        ]
        trainer_transports = [
            ws.LoopbackMtlsTransport(
                ca=ca,
                identity=ws.PeerIdentity(cluster_id="trainer", node_id=f"b300-{i:02d}", run_id=run_id, role="trainer"),
                peer_endpoints=endpoints,
                faults=trainer_faults[i],
            )
            for i in range(NUM_TRAINERS)
        ]
        try:
            ztopo = wf.build_zone_topology(POOL_ZONE, members, fanout=TREE_FANOUT, seeds_per_zone=1)
            seed_id = ztopo.primary_seed
            seed_service = ws.service_route(run_id, seed_id)
            for node in nodes.values():
                node.set_topology(rk, ztopo)

            reports: list[ws.NodePushReport | None] = [None] * NUM_TRAINERS
            errors: list[BaseException] = []

            def _run_trainer(i: int) -> None:
                try:
                    pusher = ws.NodeStreamPusher(
                        trainer_transports[i],
                        peer_id=seed_id,
                        service=seed_service,
                        run_id=run_id,
                        release_key=rk,
                        staged_dir=node_dirs[i],
                        sender_node_id=f"b300-{i:02d}",
                        total_senders=NUM_TRAINERS,
                        chunk_bytes=chunk_bytes,
                        ack_window=1,
                        max_reconnects=3,
                        max_buffer_bytes=128 * 1024,
                    )
                    for bucket_idx in node_owned[i]:
                        fname = rn.shard_name(bucket_idx)
                        fpath = node_dirs[i] / fname
                        fpath.write_bytes(expected_files[fname])
                        pusher.on_shard_written(fname, fpath, len(expected_files[fname]))
                    if i == 0:
                        for meta in ("config.json", rn.INDEX_FILE):
                            mpath = node_dirs[0] / meta
                            mpath.write_bytes(expected_files[meta])
                            pusher.submit_file(meta, mpath)
                    reports[i] = pusher.finish(raise_on_error=True)
                except BaseException as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=_run_trainer, args=(i,)) for i in range(NUM_TRAINERS)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=30.0)
            assert not errors, errors

            total_disconnects = sum(f.disconnects_triggered for f in trainer_faults)
            total_chunks_expected = NUM_TRAINERS * chunks_per_shard + 2
            total_chunks_sent = sum(r.stats.chunks_sent for r in reports if r is not None)
            total_chunks_skipped = sum(r.stats.chunks_skipped_resume for r in reports if r is not None)

            assert total_disconnects == NUM_TRAINERS
            assert total_chunks_skipped >= NUM_TRAINERS * (cut_after_chunks - 1)
            # No full re-transfer: total chunks transmitted across initial + RESUME stays near 1x.
            assert total_chunks_sent <= total_chunks_expected + NUM_TRAINERS

            release = PolicyRelease(
                seq=1,
                version=1,
                policy_hash=rk.policy_hash,
                path=rk.path,
                buffer_selected=0,
                released_at=1.0,
                files={n: len(b) for n, b in sorted(expected_files.items())},
                file_sha256=dict(expected_sha256),
            )
            ws.push_release_manifest(
                trainer_transports[0],
                peer_id=seed_id,
                service=seed_service,
                run_id=run_id,
                release_key=rk,
                record=asdict(release),
                sender_node_id="b300-00",
                total_senders=NUM_TRAINERS,
                chunk_bytes=chunk_bytes,
            )
            _wait_nodes_ready(nodes, all_eids, rk, timeout=25.0)

            seed_sess = nodes[seed_id].get_session(rk)
            assert seed_sess is not None and seed_sess.stats.chunks_resumed > 0

            for eid in all_eids:
                ready = _wait_ready(agents[eid], 1)
                assert ready["on_disk"] is True
                assert ready["fallback_reason"] is None
                assert stores[eid].resolve_calls == []
                sess = nodes[eid].get_session(rk)
                assert sess is not None and sess.ready_dir is not None
                _verify_release_dir_exact(sess.ready_dir, release, expected_files, expected_sha256)
                assert agents[eid].load(ea.record_of(release))["state"]["served"]["seq"] == 1

            print(
                f"\n[DRILL-3 RESUME 16x8] disconnects={total_disconnects} "
                f"expected_chunks={total_chunks_expected} chunks_sent={total_chunks_sent} "
                f"chunks_skipped_resume={total_chunks_skipped} "
                f"seed_chunks_resumed={seed_sess.stats.chunks_resumed}"
            )
        finally:
            for agent in agents.values():
                agent.stop()
            for node in nodes.values():
                node.close()
            for tr in trainer_transports:
                tr.close()


# ------------------------------------------------------------------ Scenario 4


def test_e2e_16x8_kill_primary_seed_at_50_percent_reelects_and_resumes_lossless(tmp_path: Path) -> None:
    """Scenario 4: kill primary Seed at ~50% on 16x8 -> bitmap-ranked re-election -> RESUME -> 7 survivors READY."""
    run_id = "drill-16x8-seed-kill"
    shards_per_trainer = 1
    chunk_bytes = 8 * 1024
    chunks_per_shard = 16
    shard_bytes = chunk_bytes * chunks_per_shard  # 128 KiB/trainer -> 256 weight chunks + 2 metadata = 258 total
    total_chunks = NUM_TRAINERS * chunks_per_shard + 2
    kill_threshold_chunks = int(total_chunks * 0.45)  # ~116 chunks verified on a relay before killing Seed

    node_dirs, node_owned, expected_files, expected_sha256 = _build_16_trainer_sharded_payloads(
        tmp_path,
        tag="seedkill",
        shards_per_trainer=shards_per_trainer,
        shard_bytes=shard_bytes,
        seed=44,
    )
    # Materialize per-trainer local files before launching the paced initial push.
    for i in range(NUM_TRAINERS):
        for bucket_idx in node_owned[i]:
            fname = rn.shard_name(bucket_idx)
            (node_dirs[i] / fname).write_bytes(expected_files[fname])
    for meta in ("config.json", rn.INDEX_FILE):
        (node_dirs[0] / meta).write_bytes(expected_files[meta])

    rk = ws.ReleaseKey(seq=1, version=1, path="r1-v1", policy_hash="hash-drill-seedkill-v1")
    objects = _ThrottledR2ObjectStore(tmp_path / "r2_seedkill")
    all_eids = [f"mi355x-{k}" for k in range(NUM_SAMPLERS)]

    killed_seed = threading.Event()
    kill_lock = threading.Lock()
    nodes_ref: dict[str, wf.FanoutNode] = {}
    verified_at_kill: dict[str, int] = {}

    def _on_chunk_forwarded(parent_id: str, child_id: str, _fname: str, _cidx: int, _from_mem: bool) -> None:
        if parent_id != "mi355x-0" or killed_seed.is_set():
            return
        if child_id not in ("mi355x-1", "mi355x-2"):
            return
        with kill_lock:
            if killed_seed.is_set():
                return
            child_verified = nodes_ref[child_id].stream_status(rk).verified_chunks
            if child_verified >= kill_threshold_chunks:
                for eid in all_eids[1:]:
                    verified_at_kill[eid] = nodes_ref[eid].stream_status(rk).verified_chunks
                killed_seed.set()
                nodes_ref["mi355x-0"].kill()

    with ws.MtlsCertAuthority() as ca:
        endpoints, nodes, agents, stores, _tapes, members = _spin_up_mi355x_pool(
            tmp_path,
            ca=ca,
            run_id=run_id,
            objects=objects,
            ack_window=1,
            stream_timeout_s=10.0,
            on_chunk_forwarded=_on_chunk_forwarded,
        )
        nodes_ref.update(nodes)

        # Moderate pacing on phase-1 trainers so primary Seed pipelines ~50% cleanly to Relays before kill.
        paced_transports = [
            ws.LoopbackMtlsTransport(
                ca=ca,
                identity=ws.PeerIdentity(cluster_id="trainer", node_id=f"b300-{i:02d}", run_id=run_id, role="trainer"),
                peer_endpoints=endpoints,
                faults=ws.FaultInjector(bandwidth_limit_bps=80_000.0),
            )
            for i in range(NUM_TRAINERS)
        ]
        # Unthrottled transports for fast post-reelection RESUME recovery.
        resume_transports = [
            ws.LoopbackMtlsTransport(
                ca=ca,
                identity=ws.PeerIdentity(cluster_id="trainer", node_id=f"b300-{i:02d}", run_id=run_id, role="trainer"),
                peer_endpoints=endpoints,
            )
            for i in range(NUM_TRAINERS)
        ]
        try:
            ztopo = wf.build_zone_topology(POOL_ZONE, members, fanout=TREE_FANOUT, seeds_per_zone=1)
            assert ztopo.seeds == ("mi355x-0",)
            assert ztopo.children["mi355x-0"] == ("mi355x-1", "mi355x-2")

            coord = wf.ZoneFanoutCoordinator(
                pool_zone=POOL_ZONE,
                release_key=rk,
                topology=ztopo,
                nodes=nodes,
                max_seed_reelections=wf.DEFAULT_MAX_SEED_REELECTIONS,
            )
            coord.apply_topology_to_nodes()

            # ---- Phase 1: push from all 16 Trainers to primary Seed until ~50% kill triggers ----
            phase1_failures: list[int] = []
            phase1_lock = threading.Lock()

            def _phase1_trainer(i: int) -> None:
                pusher = ws.NodeStreamPusher(
                    paced_transports[i],
                    peer_id="mi355x-0",
                    service=ws.service_route(run_id, "mi355x-0"),
                    run_id=run_id,
                    release_key=rk,
                    staged_dir=node_dirs[i],
                    sender_node_id=f"b300-{i:02d}",
                    total_senders=NUM_TRAINERS,
                    chunk_bytes=chunk_bytes,
                    ack_window=1,
                    max_reconnects=0,
                    max_buffer_bytes=128 * 1024,
                    timeout_s=8.0,
                )
                for fname in sorted(rn.local_files(node_dirs[i])):
                    pusher.submit_file(fname, node_dirs[i] / fname)
                rep = pusher.finish(raise_on_error=False)
                if rep.errors:
                    with phase1_lock:
                        phase1_failures.append(i)

            t1 = [threading.Thread(target=_phase1_trainer, args=(i,)) for i in range(NUM_TRAINERS)]
            for t in t1:
                t.start()
            for t in t1:
                t.join(timeout=30.0)
                assert not t.is_alive()

            assert killed_seed.is_set(), "primary Seed kill did not trigger at ~50% progress"
            assert phase1_failures, "expected trainers to observe primary Seed crash"
            assert coord.detect_seed_failure() == "seed_down"

            # ---- Phase 2: coordinator re-elects highest-bitmap surviving node & rebuilds fanout=2 tree ----
            t_recover_start = time.perf_counter()
            outcome = coord.handle_seed_failure("mi355x-0", reason="seed_down")
            assert isinstance(outcome, wf.ZoneTopology)
            assert len(coord.reelection_history) == 1
            reelection = coord.reelection_history[0]
            assert reelection.old_seed_id == "mi355x-0"
            assert reelection.attempt == 1
            new_seed_id = reelection.new_seed_id
            assert new_seed_id != "mi355x-0"
            max_ratio = max(reelection.candidate_ratios.values())
            assert reelection.candidate_ratios[new_seed_id] == max_ratio
            assert max_ratio >= 0.40

            # ---- Phase 3: all 16 Trainers RESUME against new Seed (skipping verified chunks) ----
            resume_reports: list[ws.NodePushReport | None] = [None] * NUM_TRAINERS
            resume_errors: list[BaseException] = []
            new_seed_service = ws.service_route(run_id, new_seed_id)

            def _phase3_resume_trainer(i: int) -> None:
                try:
                    pusher = ws.NodeStreamPusher(
                        resume_transports[i],
                        peer_id=new_seed_id,
                        service=new_seed_service,
                        run_id=run_id,
                        release_key=rk,
                        staged_dir=node_dirs[i],
                        sender_node_id=f"b300-{i:02d}",
                        total_senders=NUM_TRAINERS,
                        chunk_bytes=chunk_bytes,
                        ack_window=4,
                        max_reconnects=2,
                        max_buffer_bytes=128 * 1024,
                        timeout_s=15.0,
                    )
                    for fname in sorted(rn.local_files(node_dirs[i])):
                        pusher.submit_file(fname, node_dirs[i] / fname)
                    resume_reports[i] = pusher.finish(raise_on_error=True)
                except BaseException as exc:
                    resume_errors.append(exc)

            t3 = [threading.Thread(target=_phase3_resume_trainer, args=(i,)) for i in range(NUM_TRAINERS)]
            for t in t3:
                t.start()
            for t in t3:
                t.join(timeout=30.0)
                assert not t.is_alive()
            assert not resume_errors, resume_errors

            resume_chunks_skipped = sum(r.stats.chunks_skipped_resume for r in resume_reports if r is not None)
            resume_chunks_sent = sum(r.stats.chunks_sent for r in resume_reports if r is not None)
            assert resume_chunks_skipped >= kill_threshold_chunks
            assert resume_chunks_sent < total_chunks - kill_threshold_chunks + 16
            assert resume_chunks_skipped + resume_chunks_sent == total_chunks

            release = PolicyRelease(
                seq=1,
                version=1,
                policy_hash=rk.policy_hash,
                path=rk.path,
                buffer_selected=0,
                released_at=1.0,
                files={n: len(b) for n, b in sorted(expected_files.items())},
                file_sha256=dict(expected_sha256),
            )
            ws.push_release_manifest(
                resume_transports[0],
                peer_id=new_seed_id,
                service=new_seed_service,
                run_id=run_id,
                release_key=rk,
                record=asdict(release),
                sender_node_id="b300-00",
                total_senders=NUM_TRAINERS,
                chunk_bytes=chunk_bytes,
            )

            surviving = all_eids[1:]  # 7 surviving MI355X nodes
            _wait_nodes_ready(nodes, surviving, rk, timeout=25.0)
            recover_s = time.perf_counter() - t_recover_start

            for eid in surviving:
                ready = _wait_ready(agents[eid], 1)
                assert ready["on_disk"] is True
                assert ready["fallback_reason"] is None
                assert stores[eid].resolve_calls == []
                sess = nodes[eid].get_session(rk)
                assert sess is not None and sess.ready_dir is not None
                _verify_release_dir_exact(sess.ready_dir, release, expected_files, expected_sha256)
                assert agents[eid].load(ea.record_of(release))["state"]["served"]["seq"] == 1

            print(
                f"\n[DRILL-4 SEED KILL 16x8] killed=mi355x-0 new_seed={new_seed_id} "
                f"new_seed_bitmap_ratio={max_ratio:.3f} total_chunks={total_chunks} "
                f"resume_skipped={resume_chunks_skipped} resume_sent={resume_chunks_sent} "
                f"survivors_ready={len(surviving)}/7 recover_s={recover_s:.3f}s"
            )
        finally:
            for agent in agents.values():
                agent.stop()
            for node in nodes.values():
                node.close()
            for tr in paced_transports:
                tr.close()
            for tr in resume_transports:
                tr.close()


# ------------------------------------------------------------------ Scenario 5


def test_e2e_16x8_plus_9th_late_joiner_recovers_from_throttled_async_archive(tmp_path: Path) -> None:
    """Scenario 5: 9th MI355X late_joiner misses direct stream, backs off on ReleaseIncomplete, recovers via R2."""
    run_id = "drill-16x8-late-joiner"
    shards_per_trainer = 2
    shard_bytes = 64 * 1024  # 32 shards x 64 KiB = 2.0 MiB (+ metadata)
    chunk_bytes = 16 * 1024

    node_dirs, node_owned, expected_files, expected_sha256 = _build_16_trainer_sharded_payloads(
        tmp_path,
        tag="latejoin",
        shards_per_trainer=shards_per_trainer,
        shard_bytes=shard_bytes,
        seed=55,
    )
    total_release_bytes = sum(len(b) for b in expected_files.values())
    rk = ws.ReleaseKey(seq=1, version=1, path="r1-v1", policy_hash="hash-drill-latejoin-v1")

    objects = _ThrottledR2ObjectStore(tmp_path / "r2_latejoin", max_write_mbps=None)
    trainer_store = PolicyReleaseStore(_ObjectBackedStore(objects), cache_dir=tmp_path / "trainer_cache", clock=lambda: 10.0)
    archive_events: list[dict[str, Any]] = []
    all_eids = [f"mi355x-{k}" for k in range(NUM_SAMPLERS)]

    with ws.MtlsCertAuthority() as ca:
        endpoints, nodes, agents, stores, _tapes, members = _spin_up_mi355x_pool(
            tmp_path, ca=ca, run_id=run_id, objects=objects
        )
        trainer_transports = [
            ws.LoopbackMtlsTransport(
                ca=ca,
                identity=ws.PeerIdentity(cluster_id="trainer", node_id=f"b300-{i:02d}", run_id=run_id, role="trainer"),
                peer_endpoints=endpoints,
            )
            for i in range(NUM_TRAINERS)
        ]

        # Prepare 9th late-joining MI355X agent (joined after live direct stream window).
        late_store = _make_release_store(tmp_path, "mi355x-8", objects=objects)
        late_tape = _Tape()
        late_agent = ea.EngineAgent(
            FakeEngine(token_reply=lambda p, i: [7, 7], in_place=True),
            late_store,
            engine_id="mi355x-8",
            incarnation="inc-mi355x-8",
            emit=late_tape,
            checks=_checks(),
            direct_stream=ea.AgentDirectStream(
                receiver=None,
                pool_zone=POOL_ZONE,
                late_joiner_grace_s=0.0,
                incomplete_retry_base_s=0.02,
                incomplete_retry_max_s=0.06,
                incomplete_retry_timeout_s=15.0,
            ),
        )
        late_agent.boot()

        archive_queue: AsyncArchiveQueue | None = None
        try:
            ztopo = wf.build_zone_topology(POOL_ZONE, members, fanout=TREE_FANOUT, seeds_per_zone=1)
            seed_id = ztopo.primary_seed
            seed_service = ws.service_route(run_id, seed_id)
            for node in nodes.values():
                node.set_topology(rk, ztopo)

            # ---- Step 1: 16x8 direct stream finishes & all 8 original MI355X hot-swap ----
            errors: list[BaseException] = []

            def _run_trainer(i: int) -> None:
                try:
                    pusher = ws.NodeStreamPusher(
                        trainer_transports[i],
                        peer_id=seed_id,
                        service=seed_service,
                        run_id=run_id,
                        release_key=rk,
                        staged_dir=node_dirs[i],
                        sender_node_id=f"b300-{i:02d}",
                        total_senders=NUM_TRAINERS,
                        chunk_bytes=chunk_bytes,
                        max_buffer_bytes=128 * 1024,
                    )
                    for bucket_idx in node_owned[i]:
                        fname = rn.shard_name(bucket_idx)
                        fpath = node_dirs[i] / fname
                        fpath.write_bytes(expected_files[fname])
                        pusher.on_shard_written(fname, fpath, len(expected_files[fname]))
                    if i == 0:
                        for meta in ("config.json", rn.INDEX_FILE):
                            mpath = node_dirs[0] / meta
                            mpath.write_bytes(expected_files[meta])
                            pusher.submit_file(meta, mpath)
                    pusher.finish(raise_on_error=True)
                except BaseException as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=_run_trainer, args=(i,)) for i in range(NUM_TRAINERS)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=30.0)
            assert not errors, errors

            release = PolicyRelease(
                seq=1,
                version=1,
                policy_hash=rk.policy_hash,
                path=rk.path,
                buffer_selected=0,
                released_at=10.0,
                files={n: len(b) for n, b in sorted(expected_files.items())},
                file_sha256=dict(expected_sha256),
            )
            ws.push_release_manifest(
                trainer_transports[0],
                peer_id=seed_id,
                service=seed_service,
                run_id=run_id,
                release_key=rk,
                record=asdict(release),
                sender_node_id="b300-00",
                total_senders=NUM_TRAINERS,
                chunk_bytes=chunk_bytes,
            )
            _wait_nodes_ready(nodes, all_eids, rk, timeout=25.0)
            for eid in all_eids:
                assert _wait_ready(agents[eid], 1)["on_disk"] is True
                assert stores[eid].resolve_calls == []
                assert agents[eid].load(ea.record_of(release))["state"]["served"]["seq"] == 1

            # ---- Step 2: hold throttled async archive in-flight while 9th node joins ----
            objects.gate.clear()
            archive_queue = AsyncArchiveQueue(
                trainer_store,
                mode=ArchiveMode.ASYNC,
                snapshot_root=tmp_path / "late_archive_snaps",
                upload_fn=_make_sharded_archive_uploader(objects, trainer_store.release_dir, node_dirs),
                on_event=archive_events.append,
            )
            archive_queue.enqueue(release, node_dirs[0])
            assert objects.write_started.wait(timeout=5.0)
            assert trainer_store.latest() is None

            # ---- Step 3: 9th MI355X requests r1-v1 -> hits ReleaseIncomplete & backs off cleanly ----
            t_late_start = time.perf_counter()
            late_agent.prefetch(ea.record_of(release))
            deadline = time.monotonic() + 5.0
            while len(late_store.resolve_calls) < 3 and time.monotonic() < deadline:
                time.sleep(0.01)
            incomplete_retries = len(late_store.resolve_calls)
            assert incomplete_retries >= 3
            assert late_agent.fatal is None

            # ---- Step 4: release R2 archive -> commits RELEASE.json/LATEST.json -> 9th node recovers ----
            objects.gate.set()
            assert archive_queue.wait_idle(timeout_s=15.0)
            assert any(
                e["event"] == EVENT_ARCHIVED and e["archive_ok"] and e["archive_state"] == ArchiveState.ARCHIVED.value
                for e in archive_events
            )
            assert trainer_store.latest() is not None

            ready_late = _wait_ready(late_agent, 1, timeout=15.0)
            late_recover_s = time.perf_counter() - t_late_start
            assert ready_late["on_disk"] is True
            assert ready_late["delivery_source"] == ea.DELIVERY_STORE_FALLBACK
            assert ready_late["fallback_reason"] == ea.FALLBACK_LATE_JOINER
            assert ready_late["store_bytes"] == total_release_bytes
            assert late_agent.fatal is None

            late_dir = late_store.cache_dir / rk.path
            _verify_release_dir_exact(late_dir, release, expected_files, expected_sha256)

            ev = late_tape.events(ea.FETCHED_EVENT)[-1]
            assert ev["delivery_source"] == ea.DELIVERY_STORE_FALLBACK
            assert ev["fallback_reason"] == ea.FALLBACK_LATE_JOINER
            assert ev["store_bytes"] == total_release_bytes
            assert late_agent.load(ea.record_of(release))["state"]["served"]["seq"] == 1

            print(
                f"\n[DRILL-5 LATE JOINER 9th NODE] incomplete_retries={incomplete_retries} "
                f"delivery_source={ready_late['delivery_source']} "
                f"fallback_reason={ready_late['fallback_reason']} "
                f"store_bytes={ready_late['store_bytes']} recover_s={late_recover_s:.3f}s fatal={late_agent.fatal}"
            )
        finally:
            objects.gate.set()
            if archive_queue is not None:
                archive_queue.close(drain=True, timeout_s=10.0)
            late_agent.stop()
            for agent in agents.values():
                agent.stop()
            for node in nodes.values():
                node.close()
            for tr in trainer_transports:
                tr.close()
