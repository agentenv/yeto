"""Tests for in-pool P2P / bounded-fanout weight distribution (Tasks 3.1-3.3).

Covers:
  * Task 3.1: backward-compatible ``EngineRecord`` & ``register_settings``
    optional fields (``pool_zone``, ``fanout_endpoint`` strictly ``mtls://``,
    ``direct_stream_capable`` default ``False``) and strict rejection of
    plaintext / out-of-range / wildcard endpoints.
  * Task 3.2: deterministic Seed election by ``pool_zone`` excluding DOWN,
    healing, and low-disk nodes; bounded-fanout binary tree (``fanout=2``),
    chain pipeline (``fanout=1``), and multi-seed striping
    (``seeds_per_zone <= 2``); fixed-cap forwarding ring buffer with
    ``.partial`` disk spill for slow children; 8-node single-zone 1x WAN and
    2x4 dual-zone 2x WAN simulations; chunk-0 pipelining; corrupt Relay
    interception & re-parenting; and unauthenticated peer rejection.
  * Task 3.3: Seed heartbeat loss, stall, and corrupt detection; automatic
    bitmap-ranked Seed re-election (``max_seed_reelections=2``) with Trainer
    ``RESUME`` skipping verified chunks (50% mid-transfer kill); and
    exhausted re-election zone-wide object-store fallback broadcast.
"""

from __future__ import annotations

import hashlib
import os
import random
import socket
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from yeto.rl.engine import engine_registry as reg
from yeto.rl.engine.policy_release import SCHEMA, check_release_files
from yeto.rl.engine.resume import store_for
from yeto.rl.engine.session_host import EnginePorts
from yeto.rl.engine.weight_fanout import (
    BoundedChunkRingBuffer,
    DEFAULT_MAX_SEED_REELECTIONS,
    FALLBACK_REASON_SEED_LOST,
    FallbackDirective,
    FanoutError,
    FanoutMember,
    FanoutNode,
    PoolFanoutDistributor,
    ROLE_LEAF,
    ROLE_RELAY,
    ROLE_SEED,
    RelayCorruptReport,
    ZoneFanoutCoordinator,
    build_pool_topology,
    build_pool_topology_from_records,
    build_zone_topology,
)
from yeto.rl.engine.weight_stream import (
    AuthenticationError,
    DirectStreamSender,
    FaultInjector,
    HASH_SHA256,
    LoopbackMtlsTransport,
    MtlsCertAuthority,
    PeerIdentity,
    ReleaseKey,
    SendFileSpec,
    SessionState,
    compute_file_sha256,
    service_route,
)

PORTS = EnginePorts(vllm_ports=(31000, 31015), agent_ports=(32000, 32015))


# ------------------------------------------------------------------ helpers


def _legacy_record_doc(
    engine_id: str = "mi355x-0",
    incarnation: str = "inc0",
    *,
    k: int = 0,
    state: str = reg.UP,
    beat: int = 1,
    at: float = 1_000_000.0,
    **extra: Any,
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "engine_id": engine_id,
        "incarnation": incarnation,
        "vllm": f"http://127.0.0.1:{31000 + k}",
        "agent": f"http://127.0.0.1:{32000 + k}",
        "state": state,
        "joined_at": at,
        "heartbeat_at": at,
        "beat": beat,
        "heartbeat_s": 10.0,
        "left_at": None,
        "leave_reason": None,
    }
    doc.update(extra)
    return doc


def _make_release_files(
    src_dir: Path,
    file_sizes: dict[str, int],
    *,
    seq: int = 1,
    version: int = 10,
    seed: int = 42,
) -> tuple[ReleaseKey, list[SendFileSpec], dict[str, Any]]:
    src_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    specs: list[SendFileSpec] = []
    files_map: dict[str, int] = {}
    sha_map: dict[str, str] = {}
    for fname, size in file_sizes.items():
        fpath = src_dir / fname
        fpath.parent.mkdir(parents=True, exist_ok=True)
        payload = rng.randbytes(size)
        fpath.write_bytes(payload)
        digest = compute_file_sha256(fpath)
        specs.append(SendFileSpec(file_name=fname, local_path=fpath, wire_sha256=digest, target_sha256=digest))
        files_map[fname] = size
        sha_map[fname] = digest
    policy_hash = hashlib.sha256(
        "|".join(f"{k}:{sha_map[k]}" for k in sorted(sha_map)).encode("utf-8")
    ).hexdigest()[:16]
    rk = ReleaseKey(seq=seq, version=version, path=f"r{seq}-v{version}", policy_hash=policy_hash)
    manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "seq": rk.seq,
        "version": rk.version,
        "path": rk.path,
        "policy_hash": rk.policy_hash,
        "files": files_map,
        "file_sha256": sha_map,
    }
    return rk, specs, manifest


def _assert_node_files_match(node: FanoutNode, rk: ReleaseKey, src_dir: Path, file_names: list[str]) -> None:
    sess = node.get_session(rk)
    assert sess is not None, f"node {node.engine_id} has no session for {rk}"
    assert sess.state == SessionState.READY, f"node {node.engine_id} state={sess.state} ({sess.failure_reason})"
    assert sess.ready_dir is not None and sess.committed_release is not None
    check_release_files(sess.committed_release, sess.ready_dir)
    for fname in file_names:
        assert (sess.ready_dir / fname).read_bytes() == (src_dir / fname).read_bytes()


def _spin_up_pool(
    tmp_path: Path,
    *,
    ca: MtlsCertAuthority,
    run_id: str,
    zone_nodes: dict[str, list[str]],
    ring_buffer_bytes: int = 256 * 1024 * 1024,
    faults_by_node: dict[str, FaultInjector] | None = None,
    on_chunk_forwarded: Any = None,
    on_relay_corrupt: Any = None,
    on_fallback: Any = None,
    max_relay_corrupt: int = 3,
    ack_window: int = 4,
    stream_timeout_s: float = 10.0,
) -> tuple[dict[tuple[str, str], tuple[str, int]], dict[str, FanoutNode], list[FanoutMember]]:
    endpoints: dict[tuple[str, str], tuple[str, int]] = {}
    nodes: dict[str, FanoutNode] = {}
    members: list[FanoutMember] = []
    fault_map = faults_by_node or {}

    for zone, eids in zone_nodes.items():
        for eid in eids:
            identity = PeerIdentity(cluster_id=zone, node_id=eid, run_id=run_id, role=ROLE_RELAY)
            transport = LoopbackMtlsTransport(
                ca=ca,
                identity=identity,
                peer_endpoints=endpoints,
                faults=fault_map.get(eid),
            )
            node = FanoutNode(
                engine_id=eid,
                pool_zone=zone,
                transport=transport,
                cache_dir=tmp_path / "cache" / eid,
                run_id=run_id,
                ring_buffer_bytes=ring_buffer_bytes,
                ack_window=ack_window,
                max_relay_corrupt=max_relay_corrupt,
                stream_timeout_s=stream_timeout_s,
                manifest_wait_timeout_s=stream_timeout_s,
                on_chunk_forwarded=on_chunk_forwarded,
                on_relay_corrupt=on_relay_corrupt,
                on_fallback=on_fallback,
            )
            node.start()
            nodes[eid] = node
            members.append(
                FanoutMember(
                    engine_id=eid,
                    pool_zone=zone,
                    fanout_endpoint=node.fanout_endpoint,
                    direct_stream_capable=True,
                )
            )
    return endpoints, nodes, members


# ------------------------------------------------------------------ Task 3.1: EngineRegistry backward compat & validation


def test_legacy_engine_record_parses_without_fanout_fields(tmp_path: Path) -> None:
    doc = _legacy_record_doc(engine_id="nc-0", incarnation="aa11", k=0)
    record = reg.EngineRecord.parse(doc, ports=PORTS)
    assert record.pool_zone is None
    assert record.fanout_endpoint is None
    assert record.direct_stream_capable is False
    # Legacy records omit unset fanout keys to remain wire-identical for older hosts.
    serialized = record.as_dict()
    assert "pool_zone" not in serialized
    assert "fanout_endpoint" not in serialized
    assert "direct_stream_capable" not in serialized
    assert reg.EngineRecord.parse(serialized, ports=PORTS) == record

    # EngineRegistry admits legacy records seamlessly and exposes admitted_records().
    store_root = tmp_path / "store"
    store_root.mkdir()
    store = store_for(str(store_root))
    reg.write_record(store, record)

    class _Pool:
        def __init__(self) -> None:
            self.added: list[str] = []

        def add(self, eid: str, _engine: Any, *, start: bool = True) -> None:
            self.added.append(eid)

    pool = _Pool()
    registry = reg.EngineRegistry(
        store,
        lambda r: r,
        ports=PORTS,
        verify=None,
        listeners=None,
        threaded=False,
        clock=lambda: 100.0,
        wall=lambda: 1_000_000.0,
    )
    registry.attach(pool)
    assert registry.poll() == {"nc-0": "add"}
    assert registry.admitted_records()["nc-0"] == record


def test_engine_record_and_register_settings_with_valid_mtls_fanout_fields() -> None:
    for endpoint in (
        "mtls://127.0.0.1:9443",
        "mtls://192.0.2.10:9443",
        "mtls://mi355x-0.zone-a.internal:9443",
        "mtls://[::1]:9443",
    ):
        settings = reg.register_settings({
            "vllm": "http://127.0.0.1:31000",
            "agent": "http://127.0.0.1:32000",
            "pool_zone": "zone-a",
            "fanout_endpoint": endpoint,
            "direct_stream_capable": True,
        })
        assert settings is not None
        assert settings.pool_zone == "zone-a"
        assert settings.fanout_endpoint == endpoint
        assert settings.direct_stream_capable is True

    # EngineRegistration persists fanout fields across join, beat, and leave.
    written: dict[str, dict[str, Any]] = {}

    class _MemStore:
        def __init__(self) -> None:
            self.objects = self

        def write(self, key: str, data: bytes) -> None:
            import json

            written[key] = json.loads(data)

    settings = reg.register_settings({
        "vllm": "http://127.0.0.1:31001",
        "agent": "http://127.0.0.1:32001",
        "heartbeat_s": 10.0,
        "pool_zone": "zone-west-1",
        "fanout_endpoint": "mtls://192.0.2.11:9443",
        "direct_stream_capable": True,
    })
    assert settings is not None
    registration = reg.EngineRegistration(
        _MemStore(),
        settings,
        engine_id="mi355x-1",
        incarnation="inc1",
        emit=lambda *_a, **_kw: None,
        wall=lambda: 1_000_000.0,
    )
    assert registration.join(beat_thread=False) is True
    assert registration.beat() is True
    key = reg.record_key("mi355x-1", "inc1")
    parsed = reg.EngineRecord.parse(written[key], ports=PORTS)
    assert parsed.pool_zone == "zone-west-1"
    assert parsed.fanout_endpoint == "mtls://192.0.2.11:9443"
    assert parsed.direct_stream_capable is True
    assert parsed.beat == 1
    assert registration.leave("stopped") is True
    left = reg.EngineRecord.parse(written[key], ports=PORTS)
    assert left.state == reg.LEFT
    assert left.pool_zone == "zone-west-1"
    assert left.fanout_endpoint == "mtls://192.0.2.11:9443"
    assert left.direct_stream_capable is True


@pytest.mark.parametrize(
    "bad_fields",
    [
        {"fanout_endpoint": "http://127.0.0.1:8431"},
        {"fanout_endpoint": "https://127.0.0.1:9443"},
        {"fanout_endpoint": "tcp://127.0.0.1:9443"},
        {"fanout_endpoint": "mtls://127.0.0.1:0"},
        {"fanout_endpoint": "mtls://127.0.0.1:65536"},
        {"fanout_endpoint": "mtls://127.0.0.1:-1"},
        {"fanout_endpoint": "mtls://127.0.0.1"},
        {"fanout_endpoint": "mtls://0.0.0.0:9443"},
        {"fanout_endpoint": "mtls://[::]:9443"},
        {"fanout_endpoint": "mtls://*:9443"},
        {"fanout_endpoint": "mtls://224.0.0.1:9443"},
        {"fanout_endpoint": "mtls://127.0.0.1:9443/path"},
        {"fanout_endpoint": "mtls://127.0.0.1:9443?q=1"},
        {"fanout_endpoint": "mtls://127.0.0.1:9443#frag"},
        {"fanout_endpoint": "mtls://user:pass@127.0.0.1:9443"},
        {"fanout_endpoint": "mtls://127.0.0.1:9443 bad"},
        {"fanout_endpoint": ""},
        {"fanout_endpoint": 9443},
        {"pool_zone": ""},
        {"pool_zone": "../escape"},
        {"pool_zone": "zone/a"},
        {"pool_zone": "zone a"},
        {"pool_zone": 123},
        {"direct_stream_capable": "true"},
        {"direct_stream_capable": 1},
    ],
)
def test_invalid_fanout_endpoints_and_zone_rejected(bad_fields: dict[str, Any]) -> None:
    with pytest.raises(reg.RegistrationError):
        reg.EngineRecord.parse(_legacy_record_doc(**bad_fields), ports=PORTS)

    section: dict[str, Any] = {
        "vllm": "http://127.0.0.1:31000",
        "agent": "http://127.0.0.1:32000",
    }
    section.update(bad_fields)
    with pytest.raises(reg.RegistrationError):
        reg.register_settings(section)


# ------------------------------------------------------------------ Task 3.2: Topology & Ring Buffer unit tests


def test_deterministic_seed_election_and_bounded_binary_tree_7_nodes() -> None:
    members = [
        FanoutMember(engine_id=f"mi355x-{i}", pool_zone="zone-a", fanout_endpoint=f"mtls://127.0.0.1:{9400 + i}")
        for i in range(7)
    ]
    topo_a = build_zone_topology("zone-a", members, fanout=2, seeds_per_zone=1)
    shuffled = list(reversed(members))
    topo_b = build_zone_topology("zone-a", shuffled, fanout=2, seeds_per_zone=1)

    assert topo_a == topo_b
    assert topo_a.seeds == ("mi355x-0",)
    assert topo_a.depth == 3
    assert topo_a.max_out_degree() <= 2
    assert topo_a.roles["mi355x-0"] == ROLE_SEED
    assert topo_a.roles["mi355x-1"] == ROLE_RELAY
    assert topo_a.roles["mi355x-2"] == ROLE_RELAY
    for leaf in ("mi355x-3", "mi355x-4", "mi355x-5", "mi355x-6"):
        assert topo_a.roles[leaf] == ROLE_LEAF
        assert topo_a.children[leaf] == ()


def test_chain_topology_fanout_1_and_two_seed_striping() -> None:
    members = [
        FanoutMember(engine_id=f"n{i}", pool_zone="zone-a", fanout_endpoint=f"mtls://127.0.0.1:{9500 + i}")
        for i in range(6)
    ]
    chain = build_zone_topology("zone-a", members, fanout=1, seeds_per_zone=1)
    assert chain.seeds == ("n0",)
    assert chain.max_out_degree() == 1
    assert chain.depth == 6
    assert chain.children["n0"] == ("n1",)
    assert chain.children["n4"] == ("n5",)
    assert chain.children["n5"] == ()

    dual = build_zone_topology("zone-a", members, fanout=2, seeds_per_zone=2)
    assert dual.seeds == ("n0", "n1")
    for sid in dual.seeds:
        assert dual.max_out_degree(seed_id=sid) <= 2
        assert set(dual.seed_trees[sid].keys()) == {f"n{i}" for i in range(6)}
    assigned = {dual.seed_for_file(f"model-{k:05d}.safetensors") for k in range(1, 30)}
    assert assigned == {"n0", "n1"}

    with pytest.raises(FanoutError):
        build_zone_topology("zone-a", members, fanout=0)
    with pytest.raises(FanoutError):
        build_zone_topology("zone-a", members, seeds_per_zone=3)


def test_unhealthy_healing_and_low_disk_nodes_excluded_from_topology() -> None:
    records = [
        reg.EngineRecord.parse(
            _legacy_record_doc(
                engine_id=f"n{i}",
                k=i,
                state=reg.LEFT if i == 1 else reg.UP,
                pool_zone="zone-a",
                fanout_endpoint=f"mtls://127.0.0.1:{9600 + i}",
                direct_stream_capable=(i != 5),
            ),
            ports=PORTS,
        )
        for i in range(6)
    ]
    topo = build_pool_topology_from_records(
        records,
        healthy_by_id={"n2": False},
        healing_ids={"n3"},
        free_disk_by_id={"n0": 500_000, "n4": 100},
        required_disk_bytes=10_000,
        fanout=2,
    )
    assert list(topo.zones) == ["zone-a"]
    ztopo = topo.zones["zone-a"]
    assert set(ztopo.members) == {"n0"}
    assert ztopo.seeds == ("n0",)
    assert topo.excluded["n1"] == "state_left"
    assert topo.excluded["n2"] == "node_down"
    assert topo.excluded["n3"] == "node_healing"
    assert topo.excluded["n4"] == "insufficient_disk_space"
    assert topo.excluded["n5"] == "not_direct_stream_capable"


def test_bounded_ring_buffer_evicts_and_spills_to_disk(tmp_path: Path) -> None:
    chunk_size = 4096
    ring = BoundedChunkRingBuffer(max_bytes=2 * chunk_size)
    disk_file = tmp_path / "shard.partial"
    chunks = [bytes([i]) * chunk_size for i in range(6)]
    disk_file.write_bytes(b"".join(chunks))

    for idx, data in enumerate(chunks):
        assert ring.put("shard.safetensors", idx, data) is True
        st = ring.stats()
        assert st.current_bytes <= 2 * chunk_size
        assert st.peak_bytes <= 2 * chunk_size

    st = ring.stats()
    assert st.evictions == 4
    assert st.stored_chunks == 2

    # Recent chunks hit memory (zero disk reads).
    got_5, from_mem = ring.get_or_read_disk(
        "shard.safetensors", 5, offset=5 * chunk_size, length=chunk_size, disk_paths=[disk_file]
    )
    assert from_mem is True and got_5 == chunks[5]

    # Evicted early chunk transparently spills to os.pread on .partial.
    got_0, from_mem = ring.get_or_read_disk(
        "shard.safetensors", 0, offset=0, length=chunk_size, disk_paths=[disk_file]
    )
    assert from_mem is False and got_0 == chunks[0]
    assert ring.stats().hits == 1
    assert ring.stats().disk_spills == 1


# ------------------------------------------------------------------ Task 3.2: Multi-node mTLS fanout simulations


def test_same_zone_8_nodes_1x_wan_and_chunk0_pipelining(tmp_path: Path) -> None:
    run_id = "run-fanout-8"
    chunk_bytes = 4096
    src_dir = tmp_path / "src"
    file_sizes = {"model-00001.safetensors": chunk_bytes * 12, "model.safetensors.index.json": 1024}
    rk, specs, manifest = _make_release_files(src_dir, file_sizes)
    total_release_bytes = sum(file_sizes.values())

    first_chunk_forwarded_at: dict[str, float] = {}
    first_chunk_forwarded = threading.Event()

    def _on_forwarded(parent_id: str, child_id: str, fname: str, cidx: int, _from_mem: bool) -> None:
        if parent_id == "mi355x-0" and fname == "model-00001.safetensors" and cidx == 0:
            first_chunk_forwarded_at.setdefault(child_id, time.monotonic())
            first_chunk_forwarded.set()

    with MtlsCertAuthority() as ca:
        eids = [f"mi355x-{i}" for i in range(8)]
        endpoints, nodes, members = _spin_up_pool(
            tmp_path,
            ca=ca,
            run_id=run_id,
            zone_nodes={"zone-a": eids},
            on_chunk_forwarded=_on_forwarded,
        )
        try:
            topo = build_pool_topology(members, fanout=2, seeds_per_zone=1)
            ztopo = topo.zones["zone-a"]
            assert ztopo.seeds == ("mi355x-0",)
            assert ztopo.max_out_degree() <= 2

            # Throttle Trainer slightly so pipelined chunk-0 forwarding clearly precedes WAN completion.
            trainer_faults = FaultInjector(bandwidth_limit_bps=400_000.0)
            trainer_transport = LoopbackMtlsTransport(
                ca=ca,
                identity=PeerIdentity("trainer", "b300-0", run_id, "trainer"),
                peer_endpoints=endpoints,
                faults=trainer_faults,
            )
            sender = DirectStreamSender(
                trainer_transport,
                sender_node_id="b300-0",
                sender_role="trainer",
                chunk_bytes=chunk_bytes,
                ack_window=2,
            )
            dist = PoolFanoutDistributor(sender=sender, run_id=run_id)
            res = dist.distribute_zone(
                zone_topology=ztopo,
                nodes=nodes,
                release_key=rk,
                files=specs,
                manifest_record=manifest,
            )
            wan_finished_at = time.monotonic()

            assert res.fallback is None
            assert set(res.ready_nodes) == set(eids)
            # 1x WAN across 8 nodes in the same pool_zone!
            assert res.wan_bytes_sent == total_release_bytes
            assert nodes["mi355x-0"].stats.wan_bytes_received == total_release_bytes
            for other in eids[1:]:
                assert nodes[other].stats.wan_bytes_received == 0
                assert nodes[other].stats.p2p_bytes_received == total_release_bytes

            # Chunk 0 was forwarded to children BEFORE WAN finished delivering the file.
            assert first_chunk_forwarded.is_set()
            assert min(first_chunk_forwarded_at.values()) < wan_finished_at

            for eid in eids:
                _assert_node_files_match(nodes[eid], rk, src_dir, list(file_sizes))
        finally:
            for node in nodes.values():
                node.close()


def test_two_zones_2x4_nodes_independent_seeds_2x_wan(tmp_path: Path) -> None:
    run_id = "run-fanout-2x4"
    chunk_bytes = 4096
    src_dir = tmp_path / "src"
    file_sizes = {"model-00001.safetensors": chunk_bytes * 6, "model-00002.safetensors": chunk_bytes * 5}
    rk, specs, manifest = _make_release_files(src_dir, file_sizes)
    total_release_bytes = sum(file_sizes.values())

    zone_nodes = {
        "zone-a": [f"za-{i}" for i in range(4)],
        "zone-b": [f"zb-{i}" for i in range(4)],
    }

    with MtlsCertAuthority() as ca:
        endpoints, nodes, members = _spin_up_pool(
            tmp_path,
            ca=ca,
            run_id=run_id,
            zone_nodes=zone_nodes,
        )
        try:
            ptopo = build_pool_topology(members, fanout=2, seeds_per_zone=1)
            assert ptopo.all_seeds() == {"zone-a": ("za-0",), "zone-b": ("zb-0",)}

            trainer_transport = LoopbackMtlsTransport(
                ca=ca,
                identity=PeerIdentity("trainer", "b300-0", run_id, "trainer"),
                peer_endpoints=endpoints,
            )
            sender = DirectStreamSender(
                trainer_transport,
                sender_node_id="b300-0",
                sender_role="trainer",
                chunk_bytes=chunk_bytes,
                ack_window=4,
            )
            dist = PoolFanoutDistributor(sender=sender, run_id=run_id)
            results = dist.distribute_pool(
                pool_topology=ptopo,
                nodes=nodes,
                release_key=rk,
                files=specs,
                manifest_record=manifest,
            )

            assert set(results) == {"zone-a", "zone-b"}
            total_wan = sum(r.wan_bytes_sent for r in results.values())
            # 2 zones -> 2x WAN total (1x per zone), NOT 8x.
            assert total_wan == 2 * total_release_bytes
            for zone, eids in zone_nodes.items():
                assert set(results[zone].ready_nodes) == set(eids)
                for eid in eids:
                    _assert_node_files_match(nodes[eid], rk, src_dir, list(file_sizes))
        finally:
            for node in nodes.values():
                node.close()


def test_two_seed_striping_in_single_zone_1x_wan(tmp_path: Path) -> None:
    run_id = "run-fanout-2seeds"
    chunk_bytes = 4096
    src_dir = tmp_path / "src"
    file_sizes = {f"model-{k:05d}.safetensors": chunk_bytes * 3 for k in range(1, 9)}
    rk, specs, manifest = _make_release_files(src_dir, file_sizes)
    total_release_bytes = sum(file_sizes.values())

    with MtlsCertAuthority() as ca:
        eids = [f"mi-{i}" for i in range(4)]
        endpoints, nodes, members = _spin_up_pool(
            tmp_path,
            ca=ca,
            run_id=run_id,
            zone_nodes={"zone-a": eids},
        )
        try:
            ztopo = build_zone_topology("zone-a", members, fanout=2, seeds_per_zone=2)
            assert ztopo.seeds == ("mi-0", "mi-1")

            trainer_transport = LoopbackMtlsTransport(
                ca=ca,
                identity=PeerIdentity("trainer", "b300-0", run_id, "trainer"),
                peer_endpoints=endpoints,
            )
            sender = DirectStreamSender(
                trainer_transport,
                sender_node_id="b300-0",
                sender_role="trainer",
                chunk_bytes=chunk_bytes,
                ack_window=4,
            )
            dist = PoolFanoutDistributor(sender=sender, run_id=run_id)
            res = dist.distribute_zone(
                zone_topology=ztopo,
                nodes=nodes,
                release_key=rk,
                files=specs,
                manifest_record=manifest,
            )
            assert res.fallback is None
            assert set(res.ready_nodes) == set(eids)
            assert res.wan_bytes_sent == total_release_bytes
            # Both seeds received a non-zero stripe over WAN.
            assert nodes["mi-0"].stats.wan_bytes_received > 0
            assert nodes["mi-1"].stats.wan_bytes_received > 0
            assert nodes["mi-0"].stats.wan_bytes_received + nodes["mi-1"].stats.wan_bytes_received == total_release_bytes
            for eid in eids:
                _assert_node_files_match(nodes[eid], rk, src_dir, list(file_sizes))
        finally:
            for node in nodes.values():
                node.close()


def test_slow_leaf_spills_to_partial_disk_without_growing_seed_memory(tmp_path: Path) -> None:
    run_id = "run-slow-leaf"
    chunk_bytes = 4096
    ring_cap = 2 * chunk_bytes  # Only 2 chunks fit in Seed forwarding memory
    src_dir = tmp_path / "src"
    file_sizes = {"model-00001.safetensors": chunk_bytes * 16}
    rk, specs, manifest = _make_release_files(src_dir, file_sizes)

    # Throttle Seed's outbound forwarding so Leaf lags far behind Seed's fast WAN intake.
    seed_outbound_faults = FaultInjector(bandwidth_limit_bps=120_000.0)

    with MtlsCertAuthority() as ca:
        eids = ["seed-0", "leaf-slow"]
        endpoints, nodes, members = _spin_up_pool(
            tmp_path,
            ca=ca,
            run_id=run_id,
            zone_nodes={"zone-a": eids},
            ring_buffer_bytes=ring_cap,
            faults_by_node={"seed-0": seed_outbound_faults},
            ack_window=2,
        )
        try:
            ztopo = build_zone_topology("zone-a", members, fanout=2, seeds_per_zone=1, preferred_seed="seed-0")
            assert ztopo.seeds == ("seed-0",)
            assert ztopo.children["seed-0"] == ("leaf-slow",)
            trainer_transport = LoopbackMtlsTransport(
                ca=ca,
                identity=PeerIdentity("trainer", "b300-0", run_id, "trainer"),
                peer_endpoints=endpoints,
            )
            sender = DirectStreamSender(
                trainer_transport,
                sender_node_id="b300-0",
                sender_role="trainer",
                chunk_bytes=chunk_bytes,
                ack_window=4,
            )
            dist = PoolFanoutDistributor(sender=sender, run_id=run_id, settle_timeout_s=15.0)
            res = dist.distribute_zone(
                zone_topology=ztopo,
                nodes=nodes,
                release_key=rk,
                files=specs,
                manifest_record=manifest,
            )

            assert res.fallback is None
            assert set(res.ready_nodes) == set(eids)
            ring_stats = nodes["seed-0"].get_ring_buffer_stats(rk)
            assert ring_stats is not None
            assert ring_stats.peak_bytes <= ring_cap
            assert ring_stats.evictions > 0
            assert ring_stats.disk_spills > 0
            assert nodes["seed-0"].stats.chunks_forwarded_from_disk > 0
            for eid in eids:
                _assert_node_files_match(nodes[eid], rk, src_dir, list(file_sizes))
        finally:
            for node in nodes.values():
                node.close()


def test_corrupt_relay_rejected_by_leaf_and_reparented(tmp_path: Path) -> None:
    run_id = "run-corrupt-relay"
    chunk_bytes = 4096
    src_dir = tmp_path / "src"
    file_sizes = {"model-00001.safetensors": chunk_bytes * 6}
    rk, specs, manifest = _make_release_files(src_dir, file_sizes)

    # Corrupt Relay n1 tampers with chunk 0 on every attempt to downstream Leaf n3.
    relay_faults = FaultInjector(corrupt_chunks={("model-00001.safetensors", 0): 10})
    corrupt_events: list[RelayCorruptReport] = []
    coord_holder: list[ZoneFanoutCoordinator] = []

    def _on_corrupt(report: RelayCorruptReport) -> None:
        corrupt_events.append(report)
        if coord_holder:
            coord_holder[0].handle_relay_corrupt(report)

    with MtlsCertAuthority() as ca:
        eids = ["n0", "n1", "n2", "n3"]
        endpoints, nodes, members = _spin_up_pool(
            tmp_path,
            ca=ca,
            run_id=run_id,
            zone_nodes={"zone-a": eids},
            faults_by_node={"n1": relay_faults},
            on_relay_corrupt=_on_corrupt,
            max_relay_corrupt=2,
            ack_window=2,
        )
        try:
            ztopo = build_zone_topology("zone-a", members, fanout=2, seeds_per_zone=1)
            # In 4-node binary tree: n0 -> (n1, n2), n1 -> (n3,)
            assert ztopo.children["n0"] == ("n1", "n2")
            assert ztopo.children["n1"] == ("n3",)

            coord = ZoneFanoutCoordinator(
                pool_zone="zone-a",
                release_key=rk,
                topology=ztopo,
                nodes=nodes,
                max_relay_corrupt=2,
            )
            coord_holder.append(coord)

            trainer_transport = LoopbackMtlsTransport(
                ca=ca,
                identity=PeerIdentity("trainer", "b300-0", run_id, "trainer"),
                peer_endpoints=endpoints,
            )
            sender = DirectStreamSender(
                trainer_transport,
                sender_node_id="b300-0",
                sender_role="trainer",
                chunk_bytes=chunk_bytes,
                ack_window=2,
            )
            dist = PoolFanoutDistributor(sender=sender, run_id=run_id, settle_timeout_s=15.0)
            res = dist.distribute_zone(
                zone_topology=ztopo,
                nodes=nodes,
                release_key=rk,
                files=specs,
                manifest_record=manifest,
                coordinator=coord,
            )

            # Leaf n3 detected corruption from Relay n1, rejected bad chunks, and re-parented cleanly.
            assert any(r.node_id == "n3" and r.upstream_id == "n1" for r in corrupt_events)
            assert "n1" in coord.failed_nodes
            assert "n3" in res.ready_nodes
            for healthy in ("n0", "n2", "n3"):
                _assert_node_files_match(nodes[healthy], rk, src_dir, list(file_sizes))
        finally:
            for node in nodes.values():
                node.close()


def test_corrupt_relay_never_commits_corrupted_bytes_without_recovery(tmp_path: Path) -> None:
    """Isolated Leaf receiving only tampered chunks from a Relay rejects them and never becomes READY."""
    run_id = "run-corrupt-isolated"
    chunk_bytes = 4096
    src_dir = tmp_path / "src"
    file_sizes = {"model-00001.safetensors": chunk_bytes * 4}
    rk, specs, manifest = _make_release_files(src_dir, file_sizes)

    relay_faults = FaultInjector(corrupt_chunks={("model-00001.safetensors", 0): 10})
    corrupt_reports: list[RelayCorruptReport] = []

    with MtlsCertAuthority() as ca:
        endpoints, nodes, members = _spin_up_pool(
            tmp_path,
            ca=ca,
            run_id=run_id,
            zone_nodes={"zone-a": ["seed-0", "leaf-0"]},
            faults_by_node={"seed-0": relay_faults},
            on_relay_corrupt=corrupt_reports.append,
            max_relay_corrupt=2,
            ack_window=2,
        )
        try:
            ztopo = build_zone_topology("zone-a", members, fanout=2, seeds_per_zone=1, preferred_seed="seed-0")
            assert ztopo.seeds == ("seed-0",)
            assert ztopo.children["seed-0"] == ("leaf-0",)
            nodes["seed-0"].set_topology(rk, ztopo)
            nodes["leaf-0"].set_topology(rk, ztopo)

            trainer_transport = LoopbackMtlsTransport(
                ca=ca,
                identity=PeerIdentity("trainer", "b300-0", run_id, "trainer"),
                peer_endpoints=endpoints,
            )
            sender = DirectStreamSender(
                trainer_transport,
                sender_node_id="b300-0",
                sender_role="trainer",
                chunk_bytes=chunk_bytes,
                ack_window=2,
            )
            sender.push_release(
                peer_id="seed-0",
                service=service_route(run_id, "seed-0"),
                run_id=run_id,
                release_key=rk,
                files=specs,
                manifest_record=manifest,
            )
            deadline = time.monotonic() + 5.0
            while len(corrupt_reports) < 2 and time.monotonic() < deadline:
                time.sleep(0.02)

            assert len(corrupt_reports) >= 2
            assert all(r.upstream_id == "seed-0" and r.node_id == "leaf-0" for r in corrupt_reports)
            leaf_status = nodes["leaf-0"].stream_status(rk)
            assert leaf_status.state != SessionState.READY
            assert not (nodes["leaf-0"].cache_dir / rk.path).exists()
        finally:
            for node in nodes.values():
                node.close()


def test_unauthenticated_peer_rejected_at_mtls_handshake(tmp_path: Path) -> None:
    run_id = "run-auth-fanout"
    with MtlsCertAuthority() as ca, MtlsCertAuthority(common_name="rogue-ca") as rogue_ca:
        endpoints, nodes, _members = _spin_up_pool(
            tmp_path,
            ca=ca,
            run_id=run_id,
            zone_nodes={"zone-a": ["mi-0"]},
        )
        try:
            node = nodes["mi-0"]
            host, port = endpoints[("mi-0", node.service)]

            # 1. Plaintext TCP client cannot talk to mTLS fanout listener.
            with socket.create_connection((host, port), timeout=3.0) as raw:
                raw.sendall(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n")
                raw.settimeout(2.0)
                try:
                    data = raw.recv(1024)
                except OSError:
                    data = b""
                assert b"RELEASE" not in data and b"model" not in data

            # 2. Rogue CA certificate fails TLS 1.3 mTLS handshake.
            rogue_transport = LoopbackMtlsTransport(
                ca=rogue_ca,
                identity=PeerIdentity("zone-a", "rogue", run_id, ROLE_RELAY),
                peer_endpoints=endpoints,
            )
            with pytest.raises(AuthenticationError):
                rogue_transport.open_stream("mi-0", node.service, run_id=run_id, timeout_s=3.0)

            # 3. Valid CA cert with unauthorized role is rejected before session creation.
            unauth_transport = LoopbackMtlsTransport(
                ca=ca,
                identity=PeerIdentity("zone-a", "sandbox-1", run_id, "sandbox"),
                peer_endpoints=endpoints,
            )
            src_dir = tmp_path / "src"
            rk, specs, manifest = _make_release_files(src_dir, {"model-00001.safetensors": 2048})
            bad_sender = DirectStreamSender(
                unauth_transport,
                sender_node_id="sandbox-1",
                sender_role="sandbox",
                chunk_bytes=1024,
            )
            with pytest.raises(Exception):
                bad_sender.push_release(
                    peer_id="mi-0",
                    service=node.service,
                    run_id=run_id,
                    release_key=rk,
                    files=specs,
                    manifest_record=manifest,
                    timeout_s=3.0,
                )
            assert node.get_session(rk) is None
            assert node.security_rejections
        finally:
            for n in nodes.values():
                n.close()


# ------------------------------------------------------------------ Task 3.3: Seed failure, re-election & fallback


def test_seed_failure_detection_heartbeat_stall_and_corrupt(tmp_path: Path) -> None:
    now = [100.0]
    run_id = "run-detect"
    rk = ReleaseKey(seq=1, version=1, path="r1-v1", policy_hash="abc123")

    with MtlsCertAuthority() as ca:
        endpoints, nodes, members = _spin_up_pool(
            tmp_path,
            ca=ca,
            run_id=run_id,
            zone_nodes={"zone-a": ["n0", "n1"]},
        )
        try:
            # Bind injected clock onto node n0.
            nodes["n0"]._clock = lambda: now[0]
            nodes["n0"].heartbeat(now[0])
            ztopo = build_zone_topology("zone-a", members, fanout=2)
            coord = ZoneFanoutCoordinator(
                pool_zone="zone-a",
                release_key=rk,
                topology=ztopo,
                nodes=nodes,
                seed_stall_timeout_s=10.0,
                heartbeat_timeout_s=20.0,
                max_relay_corrupt=2,
                clock=lambda: now[0],
            )
            assert coord.detect_seed_failure(now=105.0) is None

            # Simulate RECEIVING state without progress -> stall detected after > 10s.
            sess, _pipe = nodes["n0"]._get_or_create_session(rk)
            sess.state = SessionState.RECEIVING
            nodes["n0"]._last_progress[rk] = 100.0
            nodes["n0"].heartbeat(112.0)
            assert coord.detect_seed_failure(now=115.0) == "seed_stalled"

            # Heartbeat timeout exceeded -> heartbeat_timeout detected.
            assert coord.detect_seed_failure(now=140.0) == "heartbeat_timeout"

            # Corrupt reports >= threshold -> relay_corrupt detected.
            nodes["n0"].heartbeat(140.0)
            nodes["n0"]._last_progress[rk] = 140.0
            coord.corrupt_counts["n0"] = 2
            assert coord.detect_seed_failure(now=141.0) == "relay_corrupt"

            # Killed node -> seed_down detected.
            coord.corrupt_counts["n0"] = 0
            nodes["n0"].kill()
            assert coord.detect_seed_failure(now=141.0) == "seed_down"
        finally:
            for n in nodes.values():
                n.close()


def test_kill_primary_seed_at_50_percent_reelects_highest_bitmap_and_resumes_to_ready(tmp_path: Path) -> None:
    run_id = "run-kill-50pct"
    chunk_bytes = 4096
    num_chunks = 20
    src_dir = tmp_path / "src"
    file_sizes = {"model-00001.safetensors": chunk_bytes * num_chunks}
    rk, specs, manifest = _make_release_files(src_dir, file_sizes)

    killed_seed = threading.Event()
    nodes_ref: dict[str, FanoutNode] = {}
    n1_verified_before_kill = [0]

    def _on_forwarded(parent_id: str, child_id: str, fname: str, cidx: int, _from_mem: bool) -> None:
        # Once primary seed n0 has forwarded >= 50% (10 chunks) to n1, wait briefly for n1 to
        # verify ~45%+ and then abruptly kill n0 mid-transfer!
        if parent_id == "n0" and child_id == "n1" and cidx >= 9 and not killed_seed.is_set():
            # Give n1 a moment to ACK & persist the 10th chunk while n2 lags slightly behind.
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                st = nodes_ref["n1"].stream_status(rk)
                if st.verified_chunks >= 9:
                    n1_verified_before_kill[0] = st.verified_chunks
                    break
                time.sleep(0.01)
            killed_seed.set()
            nodes_ref["n0"].kill()

    with MtlsCertAuthority() as ca:
        eids = ["n0", "n1", "n2", "n3", "n4"]
        # Throttle n2 slightly so n1 clearly leads in verified chunk bitmap when n0 dies.
        endpoints, nodes, members = _spin_up_pool(
            tmp_path,
            ca=ca,
            run_id=run_id,
            zone_nodes={"zone-a": eids},
            on_chunk_forwarded=_on_forwarded,
            ack_window=1,
            stream_timeout_s=8.0,
        )
        nodes_ref.update(nodes)
        try:
            ztopo = build_zone_topology("zone-a", members, fanout=2, seeds_per_zone=1)
            assert ztopo.seeds == ("n0",)

            # Moderate Trainer pacing so n0's pipelining to n1 keeps pace (~45-50%) before kill.
            trainer_faults = FaultInjector(bandwidth_limit_bps=350_000.0)
            trainer_transport = LoopbackMtlsTransport(
                ca=ca,
                identity=PeerIdentity("trainer", "b300-0", run_id, "trainer"),
                peer_endpoints=endpoints,
                faults=trainer_faults,
            )
            sender = DirectStreamSender(
                trainer_transport,
                sender_node_id="b300-0",
                sender_role="trainer",
                chunk_bytes=chunk_bytes,
                ack_window=1,
            )
            dist = PoolFanoutDistributor(
                sender=sender,
                run_id=run_id,
                max_seed_reelections=DEFAULT_MAX_SEED_REELECTIONS,
                settle_timeout_s=15.0,
                stream_timeout_s=8.0,
            )
            res = dist.distribute_zone(
                zone_topology=ztopo,
                nodes=nodes,
                release_key=rk,
                files=specs,
                manifest_record=manifest,
            )

            assert killed_seed.is_set()
            assert res.fallback is None
            assert len(res.reelections) == 1
            reelection = res.reelections[0]
            assert reelection.old_seed_id == "n0"
            assert reelection.attempt == 1
            # Re-elected Seed had the highest verified completion ratio among candidates.
            max_ratio = max(reelection.candidate_ratios.values())
            assert reelection.candidate_ratios[reelection.new_seed_id] == max_ratio
            assert max_ratio > 0.0
            # RESUME skipped the already-verified chunks on the new Seed (no full re-transfer)!
            assert res.wan_chunks_skipped_resume >= 9
            assert res.wan_chunks_skipped_resume < num_chunks

            surviving = ["n1", "n2", "n3", "n4"]
            assert set(res.ready_nodes) == set(surviving)
            for eid in surviving:
                _assert_node_files_match(nodes[eid], rk, src_dir, list(file_sizes))
        finally:
            for node in nodes.values():
                node.close()


def test_repeated_seed_kills_exhaust_reelections_and_broadcast_store_fallback(tmp_path: Path) -> None:
    run_id = "run-exhaust-reelections"
    chunk_bytes = 4096
    num_chunks = 16
    src_dir = tmp_path / "src"
    file_sizes = {"model-00001.safetensors": chunk_bytes * num_chunks}
    rk, specs, manifest = _make_release_files(src_dir, file_sizes)

    fallbacks_received: list[tuple[str, ReleaseKey, str]] = []
    directives: list[FallbackDirective] = []
    killed_seeds: list[str] = []
    kill_lock = threading.Lock()
    nodes_ref: dict[str, FanoutNode] = {}
    coord_ref: list[ZoneFanoutCoordinator] = []

    def _on_fallback(eid: str, rel_key: ReleaseKey, reason: str) -> None:
        fallbacks_received.append((eid, rel_key, reason))

    def _on_forwarded(parent_id: str, _child_id: str, _fname: str, cidx: int, _from_mem: bool) -> None:
        # Kill only the currently elected primary Seed once it forwards chunks so we trigger
        # exactly 3 consecutive Seed deaths and exhaust max_seed_reelections=2.
        if not coord_ref or cidx < 1:
            return
        with kill_lock:
            active_seed = coord_ref[0].topology.primary_seed if coord_ref[0].topology.seeds else None
            if parent_id == active_seed and parent_id not in killed_seeds and len(killed_seeds) < 3:
                killed_seeds.append(parent_id)
                nodes_ref[parent_id].kill()

    with MtlsCertAuthority() as ca:
        eids = ["n0", "n1", "n2", "n3", "n4"]
        endpoints, nodes, members = _spin_up_pool(
            tmp_path,
            ca=ca,
            run_id=run_id,
            zone_nodes={"zone-a": eids},
            on_chunk_forwarded=_on_forwarded,
            on_fallback=_on_fallback,
            ack_window=1,
            stream_timeout_s=5.0,
        )
        nodes_ref.update(nodes)
        try:
            ztopo = build_zone_topology("zone-a", members, fanout=2, seeds_per_zone=1)
            coord = ZoneFanoutCoordinator(
                pool_zone="zone-a",
                release_key=rk,
                topology=ztopo,
                nodes=nodes,
                max_seed_reelections=2,
                on_fallback_directive=directives.append,
            )
            coord_ref.append(coord)
            # Also kill newly elected seeds during push if they haven't forwarded yet
            # (e.g. if Trainer hits them before forwarding triggers).
            trainer_faults = FaultInjector(bandwidth_limit_bps=300_000.0)
            trainer_transport = LoopbackMtlsTransport(
                ca=ca,
                identity=PeerIdentity("trainer", "b300-0", run_id, "trainer"),
                peer_endpoints=endpoints,
                faults=trainer_faults,
            )
            sender = DirectStreamSender(
                trainer_transport,
                sender_node_id="b300-0",
                sender_role="trainer",
                chunk_bytes=chunk_bytes,
                ack_window=1,
            )
            dist = PoolFanoutDistributor(
                sender=sender,
                run_id=run_id,
                max_seed_reelections=2,
                settle_timeout_s=8.0,
                stream_timeout_s=5.0,
            )
            res = dist.distribute_zone(
                zone_topology=ztopo,
                nodes=nodes,
                release_key=rk,
                files=specs,
                manifest_record=manifest,
                coordinator=coord,
            )

            assert len(killed_seeds) == 3
            assert len(res.reelections) == 2
            assert res.fallback is not None
            assert res.fallback.reason == FALLBACK_REASON_SEED_LOST
            assert res.fallback.reelections_attempted == 2
            assert len(directives) == 1

            surviving = sorted(set(eids) - set(killed_seeds))
            assert len(surviving) == 2
            assert set(res.fallback.affected_nodes) == set(surviving)
            assert set(res.fallback_nodes) == set(surviving)
            for eid in surviving:
                st = nodes[eid].stream_status(rk)
                assert st.state == SessionState.FALLBACK_STORE
                assert st.failure_reason == FALLBACK_REASON_SEED_LOST
            assert {eid for eid, _rk, reason in fallbacks_received if reason == FALLBACK_REASON_SEED_LOST} == set(
                surviving
            )
        finally:
            for node in nodes.values():
                node.close()


# ------------------------------------------------------------------ WAN late_joiner_grace_s & helpers


def test_wan_late_joiner_grace_default_override_and_hint_helpers(tmp_path: Path) -> None:
    from yeto.rl.engine import weight_fanout as wf

    assert wf.DEFAULT_WAN_LATE_JOINER_GRACE_S == 15.0
    assert wf.DEFAULT_LATE_JOINER_GRACE_S == 15.0
    assert wf.resolve_late_joiner_grace_s() == 15.0
    assert wf.resolve_late_joiner_grace_s(wan=False) == 0.0
    assert wf.resolve_late_joiner_grace_s(0.0, wan=True) == 0.0
    assert wf.resolve_late_joiner_grace_s(25.5, wan=True) == 25.5
    for bad in (-1.0, float("inf"), True, "15"):
        with pytest.raises(ValueError, match="late_joiner_grace_s"):
            wf.resolve_late_joiner_grace_s(bad)  # type: ignore[arg-type]

    members = [
        FanoutMember(engine_id=f"mi-{i}", pool_zone="zone-w", fanout_endpoint=f"mtls://127.0.0.1:{9700 + i}")
        for i in range(4)
    ]
    ptopo = build_pool_topology(members, fanout=2, seeds_per_zone=1)
    hint = wf.build_direct_stream_hint(ptopo, engine_id="mi-1", max_parallel_streams=4)
    assert hint["late_joiner_grace_s"] == 15.0
    assert hint["pool_zone"] == "zone-w"
    assert hint["primary_seed"] == "mi-0"
    assert hint["seeds"] == ["mi-0"]
    assert hint["role"] == ROLE_RELAY
    assert hint["parent"] == "mi-0"
    assert hint["children"] == ["mi-3"]
    assert hint["max_parallel_streams"] == 4
    assert hint["seed_endpoints"] == {"mi-0": "mtls://127.0.0.1:9700"}

    lan_hint = wf.build_direct_stream_hint(ptopo, engine_id="mi-2", late_joiner_grace_s=0.0)
    assert lan_hint["late_joiner_grace_s"] == 0.0

    # build_agent_fanout_node binds loopback cleanly with WAN grace default and closes cleanly.
    agent_node = wf.build_agent_fanout_node(
        engine_id="agent-0",
        pool_zone="zone-w",
        run_id="run-helper",
        cache_dir=tmp_path / "agent-cache",
    )
    try:
        assert agent_node.late_joiner_grace_s == 15.0
        assert agent_node.address.startswith("127.0.0.1:")
        assert agent_node.fanout_endpoint.startswith("mtls://127.0.0.1:")
        assert agent_node.direct_stream_hint(ptopo)["late_joiner_grace_s"] == 15.0
    finally:
        agent_node.close()


def test_late_joiner_attaches_within_wan_grace_window_and_rejects_after_expiry(tmp_path: Path) -> None:
    """Spec scenario: newly scaled-up sampler joining within default 15s WAN
    late_joiner_grace_s attaches to live in-pool fanout and completes READY
    without extra WAN bytes; joining past grace returns 'late_joiner'."""
    now = [1000.0]
    run_id = "run-late-joiner"
    chunk_bytes = 4096
    src_dir = tmp_path / "src"
    file_sizes = {"model-00001.safetensors": chunk_bytes * 8}
    rk, specs, manifest = _make_release_files(src_dir, file_sizes)
    total_bytes = sum(file_sizes.values())

    with MtlsCertAuthority() as ca:
        endpoints, nodes, members = _spin_up_pool(
            tmp_path,
            ca=ca,
            run_id=run_id,
            zone_nodes={"zone-a": ["n0", "n1"]},
        )
        # Prepare two additional nodes that join AFTER streaming starts.
        late_in_window_t = LoopbackMtlsTransport(
            ca=ca,
            identity=PeerIdentity("zone-a", "n-late-ok", run_id, ROLE_RELAY),
            peer_endpoints=endpoints,
        )
        late_ok = FanoutNode(
            engine_id="n-late-ok",
            pool_zone="zone-a",
            transport=late_in_window_t,
            cache_dir=tmp_path / "cache" / "n-late-ok",
            run_id=run_id,
            clock=lambda: now[0],
        )
        late_ok.start()
        late_ok_member = FanoutMember(
            engine_id="n-late-ok",
            pool_zone="zone-a",
            fanout_endpoint=late_ok.fanout_endpoint,
            direct_stream_capable=True,
        )

        late_expired_t = LoopbackMtlsTransport(
            ca=ca,
            identity=PeerIdentity("zone-a", "n-late-expired", run_id, ROLE_RELAY),
            peer_endpoints=endpoints,
        )
        late_expired = FanoutNode(
            engine_id="n-late-expired",
            pool_zone="zone-a",
            transport=late_expired_t,
            cache_dir=tmp_path / "cache" / "n-late-expired",
            run_id=run_id,
            clock=lambda: now[0],
        )
        late_expired.start()
        late_expired_member = FanoutMember(
            engine_id="n-late-expired",
            pool_zone="zone-a",
            fanout_endpoint=late_expired.fanout_endpoint,
            direct_stream_capable=True,
        )

        try:
            ztopo = build_zone_topology("zone-a", members, fanout=2, seeds_per_zone=1)
            coord = ZoneFanoutCoordinator(
                pool_zone="zone-a",
                release_key=rk,
                topology=ztopo,
                nodes=nodes,
                clock=lambda: now[0],
            )
            assert coord.late_joiner_grace_s == 15.0

            trainer_transport = LoopbackMtlsTransport(
                ca=ca,
                identity=PeerIdentity("trainer", "b300-0", run_id, "trainer"),
                peer_endpoints=endpoints,
            )
            sender = DirectStreamSender(
                trainer_transport,
                sender_node_id="b300-0",
                sender_role="trainer",
                chunk_bytes=chunk_bytes,
                ack_window=2,
            )
            dist = PoolFanoutDistributor(sender=sender, run_id=run_id, clock=lambda: now[0])
            res = dist.distribute_zone(
                zone_topology=ztopo,
                nodes=nodes,
                release_key=rk,
                files=specs,
                manifest_record=manifest,
                coordinator=coord,
            )
            assert res.wan_bytes_sent == total_bytes
            assert set(res.ready_nodes) == {"n0", "n1"}

            # 1. Node arrives 5.0s after start (within default 15.0s WAN grace): attaches to live fanout!
            now[0] = 1005.0
            attached, new_topo, reason = coord.attach_late_joiner(late_ok_member, late_ok)
            assert attached is True and new_topo is not None and reason is None
            assert "n-late-ok" in coord.late_joiners_attached

            deadline = time.monotonic() + 10.0
            while late_ok.stream_status(rk).state != SessionState.READY and time.monotonic() < deadline:
                time.sleep(0.02)
            _assert_node_files_match(late_ok, rk, src_dir, list(file_sizes))
            # Zero extra WAN bytes — received 100% via in-pool P2P fanout!
            assert late_ok.stats.wan_bytes_received == 0
            assert late_ok.stats.p2p_bytes_received == total_bytes

            # 2. Node arrives 20.0s after start (past 15.0s grace): cleanly rejected as 'late_joiner'.
            now[0] = 1020.0
            attached2, topo2, reason2 = coord.attach_late_joiner(late_expired_member, late_expired)
            assert attached2 is False and topo2 is None and reason2 == "late_joiner"
        finally:
            late_ok.close()
            late_expired.close()
            for node in nodes.values():
                node.close()
