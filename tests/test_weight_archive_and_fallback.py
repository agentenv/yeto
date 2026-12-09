"""End-to-end tests for direct weight streaming integration (Tasks 4.2 & 4.3).

Covers:
  * Task 4.2: ``DirectStreamReceiverServer`` and ``FanoutNode`` wired into
    ``EngineAgent``, ``engine_agent_entry`` (``GET /agent/stream_status?seq=N``),
    ``vllm_agent.AgentEngine.agent_stream_status``, and ``host_loader``
    (``AgentResolvingReleases``). Verifies zero redundant object-store downloads
    for direct-stream ``READY`` releases, local ``DeltaMirror.materialize``
    reconstruction with ``check_release_files``, ``PolicyReleaseStore.pinned``
    + ``WeightFastCache`` coexistence, and spec validation.
  * Task 4.3: ``AsyncArchiveQueue`` integration in ``ReleasingPublisher`` /
    ``PolicyReleaseStore``, all 6 automatic fallback paths (``channel_down``,
    ``chunk_corrupt``, ``seed_lost``, ``late_joiner``, ``delta_base_missing``,
    ``timeout``), late-joiner ``ReleaseIncomplete`` exponential backoff waiting
    for async archiving, structured observability fields, and zero event-schema
    drift when direct streaming is disabled (default).
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from yeto.rl.adapters.miles import sampler_island as si
from yeto.rl.adapters.sampler_engines.fake import FakeEngine
from yeto.rl.adapters.sampler_engines.server import ServerConfig
from yeto.rl.adapters.sampler_engines.vllm_agent import AgentEngine, VllmAgentOptions
from yeto.rl.engine import engine_agent as ea
from yeto.rl.engine import engine_agent_entry as entry
from yeto.rl.engine import release_delta as rd
from yeto.rl.engine import weight_fanout as wf
from yeto.rl.engine import weight_stream as ws
from yeto.rl.engine.host_loader import (
    PREFETCH_EVENT as HOST_PREFETCH_EVENT,
    AgentResolvingReleases,
    HostEnginePool,
    PoolReleaseLoader,
)
from yeto.rl.engine.object_store import DirectoryObjectStore
from yeto.rl.engine.policy_release import (
    LATEST,
    RECORD,
    BackgroundReleaser,
    DeltaChain,
    NodeUpload,
    PolicyRelease,
    PolicyReleaseStore,
    check_release_files,
    delta_field,
)
from yeto.rl.engine.resume import CheckpointStore
from yeto.rl.engine.sampler_checks import PostLoadChecks
from yeto.rl.engine.weight_archive import EVENT_ARCHIVED, ArchiveMode, ArchiveState, AsyncArchiveQueue
from yeto.rl.engine.weight_fast_cache import FastCacheConfig, WeightFastCache

SECRET = "test-direct-stream-secret"


@pytest.fixture(autouse=True)
def _no_download_spread(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YETO_RL_RELEASE_SPREAD_S", "0")


# ------------------------------------------------------------------ helpers


class _Tape(list):
    def __call__(self, event: str, **fields: Any) -> None:
        self.append({"event": event, **fields})

    def events(self, name: str | None = None) -> list[dict[str, Any]]:
        return [r for r in self if name is None or r["event"] == name]


class _ObjectBackedStore(CheckpointStore):
    """CheckpointStore sharing its root directory with a DirectoryObjectStore."""

    def __init__(self, objects: DirectoryObjectStore) -> None:
        super().__init__(objects.root)
        self.objects = objects


class _GatedObjectStore(DirectoryObjectStore):
    """DirectoryObjectStore that can block uploads until a threading.Event is opened."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.gate = threading.Event()
        self.gate.set()
        self.write_started = threading.Event()

    def write_file(self, key: str, source: str | Path) -> None:
        self.write_started.set()
        self.gate.wait(timeout=15.0)
        super().write_file(key, source)

    def write(self, key: str, data: bytes) -> None:
        self.write_started.set()
        self.gate.wait(timeout=15.0)
        super().write(key, data)


class _CountingReleaseStore(PolicyReleaseStore):
    """PolicyReleaseStore wrapper tracking ``resolve`` and ``pinned`` calls."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.resolve_calls: list[tuple[int, bool]] = []
        self.pinned_paths: list[str] = []

    def resolve(self, release: PolicyRelease, *, from_store: bool = False, only: Any = None) -> Path:
        self.resolve_calls.append((int(release.seq), bool(from_store)))
        return super().resolve(release, from_store=from_store, only=only)

    def pinned(self, release: PolicyRelease) -> Any:
        self.pinned_paths.append(str(release.path))
        return super().pinned(release)


class _LocalAgentPoolMember(FakeEngine):
    """Pool member delegating control-plane agent calls straight to an in-process EngineAgent."""

    pool_member = True
    reloads_in_place = True

    def __init__(self, agent: ea.EngineAgent) -> None:
        super().__init__(token_reply=lambda prompt, i: [7, 7], in_place=True)
        self.agent = agent
        self.prefetch_calls: list[dict[str, Any]] = []
        self.stream_status_calls: list[int] = []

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
        self.stream_status_calls.append(int(seq))
        return self.agent.stream_status(int(seq))

    def agent_call(self, method: str, path: str, body: Any = None) -> tuple[int, Any]:
        if method == "GET" and path.startswith("/agent/stream_status"):
            seq = int(path.rsplit("=", 1)[1])
            self.stream_status_calls.append(seq)
            return 200, self.agent.stream_status(seq)
        if method == "POST" and path == "/agent/prefetch":
            self.prefetch_calls.append(dict(body or {}))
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


def _make_bf16_safetensors(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tensor = torch.from_numpy(values.view(np.uint16)).view(torch.bfloat16)
    save_file({"w": tensor}, str(path))


def _write_weight_dir(directory: Path, payloads: dict[str, bytes]) -> dict[str, str]:
    directory.mkdir(parents=True, exist_ok=True)
    digests: dict[str, str] = {}
    for rel, raw in payloads.items():
        p = directory / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(raw)
        digests[rel] = _sha256_bytes(raw)
    return digests


def _publish_to_store(
    store: PolicyReleaseStore,
    version: int,
    payloads: dict[str, bytes],
    *,
    digest_full: bool = True,
) -> PolicyRelease:
    staged = store.cache_dir.parent / f"_stage_v{version}"
    _write_weight_dir(staged, payloads)
    rel = store.release_staged(
        version,
        f"policy-hash-v{version}",
        staged,
        position=lambda: (version * 10, None),
        digest_full=digest_full,
    )
    assert rel is not None
    return rel


def _specs_from_dir(directory: Path, names: list[str]) -> list[ws.SendFileSpec]:
    out: list[ws.SendFileSpec] = []
    for name in sorted(names):
        p = directory / name
        sha = ws.compute_file_sha256(p)
        out.append(ws.SendFileSpec(file_name=name, local_path=p, wire_sha256=sha, target_sha256=sha))
    return out


def _wait_ready(agent: ea.EngineAgent, seq: int, timeout: float = 15.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        info = agent.ready(seq)
        if info.get("on_disk") or info.get("error_kind"):
            return info
        time.sleep(0.01)
    raise AssertionError(f"seq {seq} did not finish within {timeout}s: {agent.ready(seq)} / {agent.stream_status(seq)}")


def _wait_stream_state(agent: ea.EngineAgent, seq: int, states: tuple[str, ...], timeout: float = 10.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        st = agent.stream_status(seq)
        if st.get("state") in states:
            return st
        time.sleep(0.01)
    raise AssertionError(f"seq {seq} never reached {states}: {agent.stream_status(seq)}")


def _make_release_store(tmp_path: Path, name: str = "store", *, objects: DirectoryObjectStore | None = None) -> _CountingReleaseStore:
    obj = objects or DirectoryObjectStore(tmp_path / f"{name}_objects")
    ckpt = _ObjectBackedStore(obj)
    mirror = rd.DeltaMirror(tmp_path / f"{name}_mirror", scope=name)
    return _CountingReleaseStore(ckpt, cache_dir=tmp_path / f"{name}_cache", mirror=mirror, clock=lambda: 100.0)


def _server_config(base_dir: Path) -> ServerConfig:
    return ServerConfig(
        base_dir=base_dir,
        card_model="MI355X",
        device_family="rocm",
        engine_version="0.33.0",
        precision="bf16",
        quant_scheme="bf16",
        topology="tp8",
        max_model_len=32768,
        port=1,
        in_place_reload=True,
    )


def _fake_statvfs(free_bytes: int) -> Any:
    return lambda _path: SimpleNamespace(f_bavail=free_bytes // 4096, f_frsize=4096)


# ------------------------------------------------------------------ Task 4.2 tests


def test_direct_stream_ready_skips_store_download_and_loads(tmp_path: Path) -> None:
    """Direct-stream READY release skips redundant R2 download and loads straight from local cache."""
    run_id = "run-direct-ready"
    store = _make_release_store(tmp_path, "s1")
    payloads = {
        "model-00001.safetensors": b"W1-" + bytes(range(256)) * 64,
        "model-00002.safetensors": b"W2-" + bytes(range(255, -1, -1)) * 64,
        "model.safetensors.index.json": json.dumps({"weight_map": {"w": "model-00001.safetensors"}}).encode(),
    }
    release = _publish_to_store(store, 1, payloads)
    src_dir = tmp_path / "trainer_src"
    _write_weight_dir(src_dir, payloads)
    rk = ws.ReleaseKey(seq=release.seq, version=release.version, path=release.path, policy_hash=release.policy_hash)

    endpoints: dict[tuple[str, str], tuple[str, int]] = {}
    with ws.MtlsCertAuthority() as ca:
        srv_t = ws.LoopbackMtlsTransport(
            ca=ca,
            identity=ws.PeerIdentity("pool-a", "e0", run_id, "sampler"),
            peer_endpoints=endpoints,
        )
        cli_t = ws.LoopbackMtlsTransport(
            ca=ca,
            identity=ws.PeerIdentity("train-a", "trainer-0", run_id, "trainer"),
            peer_endpoints=endpoints,
        )
        receiver = ws.DirectStreamReceiverServer(
            srv_t,
            cache_dir=store.cache_dir,
            run_id=run_id,
            service=ws.service_route(run_id, "e0"),
        )
        receiver.start()
        tape = _Tape()
        engine = FakeEngine(token_reply=lambda p, i: [7, 7], in_place=True)
        agent = ea.EngineAgent(
            engine,
            store,
            engine_id="e0",
            incarnation="inc-1",
            emit=tape,
            checks=_checks(),
            direct_stream=ea.AgentDirectStream(receiver=receiver, pool_zone="zone-a"),
        )
        agent.boot()
        try:
            sender = ws.DirectStreamSender(cli_t, sender_node_id="trainer-0", chunk_bytes=4096)
            sender.push_release(
                peer_id="e0",
                service=ws.service_route(run_id, "e0"),
                run_id=run_id,
                release_key=rk,
                files=_specs_from_dir(src_dir, list(payloads)),
                manifest_record=asdict(release),
            )

            status = _wait_stream_state(agent, release.seq, ("ready",))
            assert status["enabled"] is True
            assert status["state"] == "ready"
            assert status["on_disk"] is True
            assert status["delivery_source"] == ea.DELIVERY_DIRECT_WAN
            assert status["fallback_reason"] is None
            assert status["wan_bytes"] == sum(len(v) for v in payloads.values())
            assert status["store_bytes"] == 0
            assert status["completion_ratio"] == 1.0

            # HostLoader sees the direct-stream READY state and never downloads from store.
            member = _LocalAgentPoolMember(agent)
            pool = HostEnginePool({"e0": member})
            pool.start(None, 0)
            host_tape = _Tape()
            resolving = AgentResolvingReleases(
                store, pool, quorum_s=5.0, poll_s=0.05, emit=host_tape, direct_stream_enabled=True
            )
            fetched = resolving.resolve(release)
            assert fetched.engines == ("e0",)
            assert store.resolve_calls == []
            assert member.prefetch_calls == []  # adopted via /agent/stream_status without redundant prefetch

            # Direct load succeeds without touching object store.
            loaded = agent.load(ea.record_of(release))
            assert loaded["state"]["served"]["seq"] == release.seq
            assert loaded["state"]["direct_stream"]["enabled"] is True
            assert release.path in store.pinned_paths
            assert store.resolve_calls == []

            agent_ev = tape.events(ea.FETCHED_EVENT)[-1]
            assert agent_ev["delivery_source"] == ea.DELIVERY_DIRECT_WAN
            assert agent_ev["fallback_reason"] is None
            assert agent_ev["wan_bytes"] == sum(len(v) for v in payloads.values())
            assert agent_ev["p2p_bytes"] == 0
            assert agent_ev["store_bytes"] == 0
            assert agent_ev["effective_mbps"] > 0.0

            host_ev = host_tape.events(HOST_PREFETCH_EVENT)[-1]
            assert host_ev["delivery_source"] == ea.DELIVERY_DIRECT_WAN
            assert host_ev["fallback_reason"] is None
            assert host_ev["direct_hit_rate"] == 1.0
            assert host_ev["wan_bytes"] == sum(len(v) for v in payloads.values())
            assert host_ev["store_bytes"] == 0
        finally:
            agent.stop()
            receiver.close()


def test_p2p_fanout_node_integrated_with_engine_agent_http_and_vllm_agent(tmp_path: Path) -> None:
    """Seed receives 1x WAN, fans out over mTLS to Leaf; both agents expose /agent/stream_status."""
    run_id = "run-fanout-agent"
    objects = DirectoryObjectStore(tmp_path / "shared_objects")
    store_seed = _make_release_store(tmp_path, "seed", objects=objects)
    store_leaf = _make_release_store(tmp_path, "leaf", objects=objects)
    payloads = {
        "model-00001.safetensors": b"shard1-" + bytes(range(256)) * 48,
        "model-00002.safetensors": b"shard2-" + bytes(range(255, -1, -1)) * 48,
    }
    release = _publish_to_store(store_seed, 1, payloads)
    src_dir = tmp_path / "src"
    _write_weight_dir(src_dir, payloads)
    rk = ws.ReleaseKey(seq=release.seq, version=release.version, path=release.path, policy_hash=release.policy_hash)
    total_bytes = sum(len(v) for v in payloads.values())

    endpoints: dict[tuple[str, str], tuple[str, int]] = {}
    with ws.MtlsCertAuthority() as ca:
        trainer_t = ws.LoopbackMtlsTransport(
            ca=ca, identity=ws.PeerIdentity("train", "trainer-0", run_id, "trainer"), peer_endpoints=endpoints
        )
        seed_t = ws.LoopbackMtlsTransport(
            ca=ca, identity=ws.PeerIdentity("pool-a", "e0", run_id, "seed"), peer_endpoints=endpoints
        )
        leaf_t = ws.LoopbackMtlsTransport(
            ca=ca, identity=ws.PeerIdentity("pool-a", "e1", run_id, "relay"), peer_endpoints=endpoints
        )
        seed_node = wf.FanoutNode(
            engine_id="e0", pool_zone="zone-a", transport=seed_t, cache_dir=store_seed.cache_dir, run_id=run_id
        )
        leaf_node = wf.FanoutNode(
            engine_id="e1", pool_zone="zone-a", transport=leaf_t, cache_dir=store_leaf.cache_dir, run_id=run_id
        )
        seed_node.start()
        leaf_node.start()

        topo = wf.build_zone_topology(
            "zone-a",
            [
                wf.FanoutMember("e0", "zone-a", seed_node.fanout_endpoint),
                wf.FanoutMember("e1", "zone-a", leaf_node.fanout_endpoint),
            ],
            fanout=2,
            preferred_seed="e0",
        )
        seed_node.set_topology(rk, topo)
        leaf_node.set_topology(rk, topo)

        seed_tape, leaf_tape = _Tape(), _Tape()
        seed_agent = ea.EngineAgent(
            FakeEngine(token_reply=lambda p, i: [7, 7], in_place=True),
            store_seed,
            engine_id="e0",
            incarnation="inc-seed",
            emit=seed_tape,
            checks=_checks(),
            direct_stream=seed_node,
        )
        leaf_agent = ea.EngineAgent(
            FakeEngine(token_reply=lambda p, i: [7, 7], in_place=True),
            store_leaf,
            engine_id="e1",
            incarnation="inc-leaf",
            emit=leaf_tape,
            checks=_checks(),
            direct_stream=leaf_node,
        )
        seed_agent.boot()
        leaf_agent.boot()
        srv_seed = entry.make_server(seed_agent, port=0, secret=SECRET)
        srv_leaf = entry.make_server(leaf_agent, port=0, secret=SECRET)
        t_seed = threading.Thread(target=srv_seed.serve_forever, daemon=True)
        t_leaf = threading.Thread(target=srv_leaf.serve_forever, daemon=True)
        t_seed.start()
        t_leaf.start()
        try:
            sender = ws.DirectStreamSender(trainer_t, sender_node_id="trainer-0", chunk_bytes=4096)
            sender.push_release(
                peer_id="e0",
                service=ws.service_route(run_id, "e0"),
                run_id=run_id,
                release_key=rk,
                files=_specs_from_dir(src_dir, list(payloads)),
                manifest_record=asdict(release),
            )

            _wait_ready(seed_agent, release.seq)
            _wait_ready(leaf_agent, release.seq)

            # Verify vllm_agent.AgentEngine.agent_stream_status over real loopback HTTP.
            seed_url = f"http://127.0.0.1:{srv_seed.server_address[1]}"
            leaf_url = f"http://127.0.0.1:{srv_leaf.server_address[1]}"
            vllm_seed = AgentEngine(
                _server_config(tmp_path),
                VllmAgentOptions(agent_url=seed_url, platform="rocm"),
                secret=SECRET,
            )
            vllm_leaf = AgentEngine(
                _server_config(tmp_path),
                VllmAgentOptions(agent_url=leaf_url, platform="rocm"),
                secret=SECRET,
            )
            st_seed = vllm_seed.agent_stream_status(release.seq)
            st_leaf = vllm_leaf.agent_stream_status(release.seq)

            assert st_seed["state"] == "ready"
            assert st_seed["delivery_source"] == ea.DELIVERY_DIRECT_WAN
            assert st_seed["wan_bytes"] == total_bytes
            assert st_seed["p2p_bytes"] == 0

            assert st_leaf["state"] == "ready"
            assert st_leaf["delivery_source"] == ea.DELIVERY_P2P_FANOUT
            assert st_leaf["wan_bytes"] == 0
            assert st_leaf["p2p_bytes"] == total_bytes

            # Both agents recorded exact delivery_source and zero object-store reads.
            assert store_seed.resolve_calls == []
            assert store_leaf.resolve_calls == []
            assert seed_tape.events(ea.FETCHED_EVENT)[-1]["delivery_source"] == ea.DELIVERY_DIRECT_WAN
            assert leaf_tape.events(ea.FETCHED_EVENT)[-1]["delivery_source"] == ea.DELIVERY_P2P_FANOUT

            # HostLoader aggregates both nodes cleanly.
            pool = HostEnginePool({"e0": _LocalAgentPoolMember(seed_agent), "e1": _LocalAgentPoolMember(leaf_agent)})
            pool.start(None, 0)
            host_tape = _Tape()
            resolving = AgentResolvingReleases(
                store_seed, pool, quorum_s=5.0, poll_s=0.05, emit=host_tape, direct_stream_enabled=True
            )
            fetched = resolving.resolve(release)
            assert fetched.engines == ("e0", "e1")
            host_ev = host_tape.events(HOST_PREFETCH_EVENT)[-1]
            assert host_ev["delivery_sources"] == {"e0": ea.DELIVERY_DIRECT_WAN, "e1": ea.DELIVERY_P2P_FANOUT}
            assert host_ev["direct_hit_rate"] == 1.0
            assert host_ev["wan_bytes"] == total_bytes
            assert host_ev["p2p_bytes"] == total_bytes
            assert host_ev["store_bytes"] == 0
        finally:
            srv_seed.shutdown()
            srv_leaf.shutdown()
            srv_seed.server_close()
            srv_leaf.server_close()
            seed_agent.stop()
            leaf_agent.stop()
            seed_node.close()
            leaf_node.close()


def test_direct_stream_delta_materializes_via_delta_mirror_and_verifies(tmp_path: Path) -> None:
    """Direct-streamed .ydelta release reconstructs locally via DeltaMirror and passes check_release_files."""
    run_id = "run-delta-local"
    store = _make_release_store(tmp_path, "delta_ok")

    rng = np.random.default_rng(7)
    base_words = rng.integers(0, 1 << 16, size=600_000, dtype=np.uint16)
    next_words = base_words.copy()
    next_words[:128] ^= 1  # >1 MiB safetensors with ~0.02% changed -> compact .ydelta

    base_dir = tmp_path / "base_v1"
    next_dir = tmp_path / "next_v2"
    _make_bf16_safetensors(base_dir / "model-00001.safetensors", base_words)
    _make_bf16_safetensors(next_dir / "model-00001.safetensors", next_words)
    idx_bytes = json.dumps({"weight_map": {"w": "model-00001.safetensors"}}).encode()
    (base_dir / "model.safetensors.index.json").write_bytes(idx_bytes)
    (next_dir / "model.safetensors.index.json").write_bytes(idx_bytes)

    # Encode real delta directory on trainer side.
    delta_dir = tmp_path / "delta_v2"
    enc = rd.encode_directory(base_dir, next_dir, delta_dir, max_ratio=0.5)
    assert enc.entries["model-00001.safetensors"].mode == rd.DELTA

    r1_files = {p.name: p.stat().st_size for p in sorted(base_dir.iterdir())}
    r1_digests = {p.name: ws.compute_file_sha256(p) for p in sorted(base_dir.iterdir())}
    r1 = PolicyRelease(
        seq=1, version=1, policy_hash="hash-v1", path="r1-v1", released_at=1.0,
        files=r1_files, file_sha256=r1_digests,
    )
    delta_files = {p.name: p.stat().st_size for p in sorted(delta_dir.iterdir())}
    r2 = PolicyRelease(
        seq=2, version=2, policy_hash="hash-v2", path="r2-v2", released_at=2.0,
        files=delta_files,
        delta=delta_field(r1, enc.entries, enc.ratio),
    )

    endpoints: dict[tuple[str, str], tuple[str, int]] = {}
    with ws.MtlsCertAuthority() as ca:
        srv_t = ws.LoopbackMtlsTransport(
            ca=ca, identity=ws.PeerIdentity("pool-a", "e0", run_id, "sampler"), peer_endpoints=endpoints
        )
        cli_t = ws.LoopbackMtlsTransport(
            ca=ca, identity=ws.PeerIdentity("train", "trainer-0", run_id, "trainer"), peer_endpoints=endpoints
        )
        receiver = ws.DirectStreamReceiverServer(
            srv_t, cache_dir=store.cache_dir, run_id=run_id, service=ws.service_route(run_id, "e0")
        )
        receiver.start()
        tape = _Tape()
        agent = ea.EngineAgent(
            FakeEngine(token_reply=lambda p, i: [7, 7], in_place=True),
            store,
            engine_id="e0",
            incarnation="inc-delta",
            emit=tape,
            checks=_checks(),
            direct_stream=receiver,
        )
        agent.boot()
        try:
            sender = ws.DirectStreamSender(cli_t, sender_node_id="trainer-0", chunk_bytes=4096)
            # 1. Stream full base release r1-v1.
            rk1 = ws.ReleaseKey(seq=1, version=1, path="r1-v1", policy_hash="hash-v1")
            sender.push_release(
                peer_id="e0",
                service=ws.service_route(run_id, "e0"),
                run_id=run_id,
                release_key=rk1,
                files=_specs_from_dir(base_dir, list(r1_files)),
                manifest_record=asdict(r1),
            )
            assert _wait_ready(agent, 1)["on_disk"] is True

            # 2. Stream delta release r2-v2 (only .ydelta + index) with zero object-store access.
            rk2 = ws.ReleaseKey(seq=2, version=2, path="r2-v2", policy_hash="hash-v2")
            delta_specs = [
                ws.SendFileSpec(
                    file_name="model-00001.safetensors",
                    wire_name="model-00001.safetensors" + rd.DELTA_SUFFIX,
                    local_path=delta_dir / ("model-00001.safetensors" + rd.DELTA_SUFFIX),
                    mode=ws.MODE_DELTA,
                    target_size=enc.entries["model-00001.safetensors"].size,
                    target_sha256=enc.entries["model-00001.safetensors"].sha256,
                ),
                ws.SendFileSpec(
                    file_name="model.safetensors.index.json",
                    wire_name="model.safetensors.index.json",
                    local_path=delta_dir / "model.safetensors.index.json",
                    mode=ws.MODE_FULL,
                    target_size=enc.entries["model.safetensors.index.json"].size,
                    target_sha256=enc.entries["model.safetensors.index.json"].sha256,
                ),
            ]
            sender.push_release(
                peer_id="e0",
                service=ws.service_route(run_id, "e0"),
                run_id=run_id,
                release_key=rk2,
                files=delta_specs,
                manifest_record=asdict(r2),
            )

            ready2 = _wait_ready(agent, 2)
            assert ready2["on_disk"] is True
            assert ready2["delivery_source"] == ea.DELIVERY_DIRECT_WAN
            assert ready2["fallback_reason"] is None
            assert store.resolve_calls == []

            # Rebuilt file in DeltaMirror is byte-for-byte identical to next_v2 and passes check_release_files.
            rebuilt_dir = store.mirror.root / "r2-v2"
            assert rebuilt_dir.is_dir()
            check_release_files(r2, rebuilt_dir)
            assert (rebuilt_dir / "model-00001.safetensors").read_bytes() == (
                next_dir / "model-00001.safetensors"
            ).read_bytes()

            loaded = agent.load(ea.record_of(r2))
            assert loaded["state"]["served"]["seq"] == 2
        finally:
            agent.stop()
            receiver.close()


def test_direct_stream_coexists_with_weight_fast_cache_and_pinned(tmp_path: Path) -> None:
    """Direct-stream READY releases stage cleanly into WeightFastCache and honor PolicyReleaseStore.pinned."""
    run_id = "run-fast-cache-coexist"
    store = _make_release_store(tmp_path, "fc")
    payloads = {"model-00001.safetensors": b"FC-" + bytes(range(128)) * 32}
    release = _publish_to_store(store, 1, payloads)
    src_dir = tmp_path / "src_fc"
    _write_weight_dir(src_dir, payloads)
    rk = ws.ReleaseKey(seq=release.seq, version=release.version, path=release.path, policy_hash=release.policy_hash)

    tape = _Tape()
    fast_cache = WeightFastCache(
        FastCacheConfig(enabled=True, shm_dir=tmp_path / "shm", max_shm_gib=4.0,
                        min_shm_free_gib=1.0, min_host_available_gib=1.0),
        engine_id="e0",
        store_key="fc-store",
        emit=tape,
        statvfs=_fake_statvfs(20 * (1024 ** 3)),
        meminfo=lambda: {"MemAvailable": 32 * 1024},
    )

    endpoints: dict[tuple[str, str], tuple[str, int]] = {}
    with ws.MtlsCertAuthority() as ca:
        srv_t = ws.LoopbackMtlsTransport(
            ca=ca, identity=ws.PeerIdentity("pool", "e0", run_id, "sampler"), peer_endpoints=endpoints
        )
        cli_t = ws.LoopbackMtlsTransport(
            ca=ca, identity=ws.PeerIdentity("train", "t0", run_id, "trainer"), peer_endpoints=endpoints
        )
        receiver = ws.DirectStreamReceiverServer(
            srv_t, cache_dir=store.cache_dir, run_id=run_id, service=ws.service_route(run_id, "e0")
        )
        receiver.start()
        agent = ea.EngineAgent(
            FakeEngine(token_reply=lambda p, i: [7, 7], in_place=True),
            store,
            engine_id="e0",
            incarnation="inc-fc",
            emit=tape,
            checks=_checks(),
            fast_cache=fast_cache,
            direct_stream=receiver,
        )
        agent.boot()
        try:
            ws.DirectStreamSender(cli_t, sender_node_id="t0", chunk_bytes=4096).push_release(
                peer_id="e0",
                service=ws.service_route(run_id, "e0"),
                run_id=run_id,
                release_key=rk,
                files=_specs_from_dir(src_dir, list(payloads)),
                manifest_record=asdict(release),
            )
            assert _wait_ready(agent, release.seq)["on_disk"] is True
            assert store.resolve_calls == []
            assert fast_cache.lookup(release).tier == "shm"

            agent.load(ea.record_of(release))
            loaded_ev = tape.events(ea.LOADED_EVENT)[-1]
            assert loaded_ev["fast_cache_hit"] == "shm"
            assert release.path in store.pinned_paths
        finally:
            agent.stop()
            receiver.close()


def test_engine_agent_entry_direct_stream_spec_and_http_auth(tmp_path: Path) -> None:
    """Validate engine_agent.direct_stream spec parsing and /agent/stream_status HTTP auth."""
    secret_file = tmp_path / "secret"
    secret_file.write_text(SECRET, encoding="utf-8")

    def _base_spec(ds: Any = None) -> dict[str, Any]:
        section: dict[str, Any] = {
            "engine_id": "e0",
            "port": 0,
            "secret": {"path": str(secret_file)},
        }
        if ds is not None:
            section["direct_stream"] = ds
        return {"engine_agent": section, "engine": {}, "store": str(tmp_path), "event_tape": str(tmp_path / "t.jsonl")}

    # Valid spec with mTLS fanout endpoint.
    parsed = entry.agent_settings(_base_spec({
        "enabled": True,
        "pool_zone": "zone-a",
        "fanout_endpoint": "mtls://10.0.0.1:9443",
        "chunk_timeout_s": 10.0,
        "stream_timeout_s": 45.0,
        "max_seed_reelections": 2,
        "max_buffer_mib": 128,
    }))
    assert parsed.direct_stream is not None
    assert parsed.direct_stream.enabled is True
    assert parsed.direct_stream.pool_zone == "zone-a"
    assert parsed.direct_stream.fanout_endpoint == "mtls://10.0.0.1:9443"

    # Plaintext http:// fanout_endpoint is rejected.
    with pytest.raises(entry.AgentSpecError, match="mtls://"):
        entry.agent_settings(_base_spec({"enabled": True, "fanout_endpoint": "http://10.0.0.1:8431"}))

    # Unknown key is rejected.
    with pytest.raises(entry.AgentSpecError, match="unknown keys"):
        entry.agent_settings(_base_spec({"enabled": True, "bogus": 1}))

    # HTTP route authentication on GET /agent/stream_status?seq=1.
    store = _make_release_store(tmp_path, "http_auth")
    agent = ea.EngineAgent(
        FakeEngine(token_reply=lambda p, i: [7, 7], in_place=True),
        store,
        engine_id="e0",
        incarnation="inc-http",
        emit=_Tape(),
        checks=_checks(),
    )
    server = entry.make_server(agent, port=0, secret=SECRET)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        assert httpx.get(f"{base}/agent/stream_status?seq=1").status_code == 401
        assert httpx.get(f"{base}/agent/stream_status?seq=1", headers={ea.SECRET_HEADER: "wrong"}).status_code == 403
        ok = httpx.get(f"{base}/agent/stream_status?seq=1", headers={ea.SECRET_HEADER: SECRET})
        assert ok.status_code == 200
        body = ok.json()
        assert body["enabled"] is False
        assert body["state"] == "disabled"
        assert body["seq"] == 1
    finally:
        server.shutdown()
        server.server_close()
        agent.stop()


# ------------------------------------------------------------------ Task 4.3 tests: all 6 fallback reasons


def test_fallback_1_channel_down(tmp_path: Path) -> None:
    """Mid-stream permanent disconnect (40% received) falls back to object store with reason='channel_down'."""
    run_id = "run-fb-channel-down"
    store = _make_release_store(tmp_path, "fb_chan")
    payloads = {"model-00001.safetensors": b"C" * (4096 * 5)}  # 5 chunks
    release = _publish_to_store(store, 1, payloads)
    src_dir = tmp_path / "src_chan"
    _write_weight_dir(src_dir, payloads)
    rk = ws.ReleaseKey(seq=release.seq, version=release.version, path=release.path, policy_hash=release.policy_hash)

    endpoints: dict[tuple[str, str], tuple[str, int]] = {}
    with ws.MtlsCertAuthority() as ca:
        srv_t = ws.LoopbackMtlsTransport(
            ca=ca, identity=ws.PeerIdentity("pool", "e0", run_id, "sampler"), peer_endpoints=endpoints
        )
        faults = ws.FaultInjector(disconnect_after_chunks=2, max_disconnects=10)
        cli_t = ws.LoopbackMtlsTransport(
            ca=ca, identity=ws.PeerIdentity("train", "t0", run_id, "trainer"),
            peer_endpoints=endpoints, faults=faults,
        )
        receiver = ws.DirectStreamReceiverServer(
            srv_t, cache_dir=store.cache_dir, run_id=run_id, service=ws.service_route(run_id, "e0")
        )
        receiver.start()
        tape = _Tape()
        agent = ea.EngineAgent(
            FakeEngine(token_reply=lambda p, i: [7, 7], in_place=True),
            store,
            engine_id="e0",
            incarnation="inc-fb1",
            emit=tape,
            checks=_checks(),
            direct_stream=ea.AgentDirectStream(
                receiver=receiver,
                chunk_timeout_s=0.15,
                stream_timeout_s=1.0,
                poll_interval_s=0.01,
            ),
        )
        agent.boot()
        try:
            sender = ws.DirectStreamSender(cli_t, sender_node_id="t0", chunk_bytes=4096, ack_window=1)
            with pytest.raises((OSError, EOFError, ws.WeightStreamError)):
                sender.push_release(
                    peer_id="e0",
                    service=ws.service_route(run_id, "e0"),
                    run_id=run_id,
                    release_key=rk,
                    files=_specs_from_dir(src_dir, list(payloads)),
                    manifest_record=asdict(release),
                )

            # Session paused at 2/5 chunks (40%) with a disconnect error.
            _wait_stream_state(agent, release.seq, ("paused",))
            agent.prefetch(ea.record_of(release))
            ready = _wait_ready(agent, release.seq)

            assert ready["on_disk"] is True
            assert ready["delivery_source"] == ea.DELIVERY_STORE_FALLBACK
            assert ready["fallback_reason"] == ea.FALLBACK_CHANNEL_DOWN
            assert ready["wan_bytes"] == 4096 * 2
            assert ready["store_bytes"] == 4096 * 5
            assert len(store.resolve_calls) == 1

            ev = tape.events(ea.FETCHED_EVENT)[-1]
            assert ev["delivery_source"] == ea.DELIVERY_STORE_FALLBACK
            assert ev["fallback_reason"] == ea.FALLBACK_CHANNEL_DOWN
            assert agent.load(ea.record_of(release))["state"]["served"]["seq"] == release.seq
        finally:
            agent.stop()
            receiver.close()


def test_fallback_2_chunk_corrupt(tmp_path: Path) -> None:
    """Whole-file SHA-256 mismatch cleans corrupt partial files and falls back with reason='chunk_corrupt'."""
    run_id = "run-fb-corrupt"
    store = _make_release_store(tmp_path, "fb_corrupt")
    payloads = {"model-00001.safetensors": b"K" * 10_000}
    release = _publish_to_store(store, 1, payloads)
    src_dir = tmp_path / "src_corrupt"
    _write_weight_dir(src_dir, payloads)
    rk = ws.ReleaseKey(seq=release.seq, version=release.version, path=release.path, policy_hash=release.policy_hash)

    # Lie about wire_sha256 so the completed file fails whole-file SHA-256 verification on receiver.
    bad_specs = _specs_from_dir(src_dir, list(payloads))
    bad_specs[0].wire_sha256 = "f" * 64
    bad_specs[0].target_sha256 = "f" * 64

    endpoints: dict[tuple[str, str], tuple[str, int]] = {}
    with ws.MtlsCertAuthority() as ca:
        srv_t = ws.LoopbackMtlsTransport(
            ca=ca, identity=ws.PeerIdentity("pool", "e0", run_id, "sampler"), peer_endpoints=endpoints
        )
        cli_t = ws.LoopbackMtlsTransport(
            ca=ca, identity=ws.PeerIdentity("train", "t0", run_id, "trainer"), peer_endpoints=endpoints
        )
        receiver = ws.DirectStreamReceiverServer(
            srv_t, cache_dir=store.cache_dir, run_id=run_id, service=ws.service_route(run_id, "e0")
        )
        receiver.start()
        tape = _Tape()
        agent = ea.EngineAgent(
            FakeEngine(token_reply=lambda p, i: [7, 7], in_place=True),
            store,
            engine_id="e0",
            incarnation="inc-fb2",
            emit=tape,
            checks=_checks(),
            direct_stream=receiver,
        )
        agent.boot()
        try:
            sender = ws.DirectStreamSender(cli_t, sender_node_id="t0", chunk_bytes=4096, ack_window=1)
            with pytest.raises(ws.StreamAbortedError):
                sender.push_release(
                    peer_id="e0",
                    service=ws.service_route(run_id, "e0"),
                    run_id=run_id,
                    release_key=rk,
                    files=bad_specs,
                    manifest_record=asdict(release),
                )

            _wait_stream_state(agent, release.seq, ("failed", "aborted"))
            agent.prefetch(ea.record_of(release))
            ready = _wait_ready(agent, release.seq)

            assert ready["on_disk"] is True
            assert ready["delivery_source"] == ea.DELIVERY_STORE_FALLBACK
            assert ready["fallback_reason"] == ea.FALLBACK_CHUNK_CORRUPT
            assert ready["store_bytes"] == 10_000
            # Forced clean fetch from store (from_store=True).
            assert store.resolve_calls == [(release.seq, True)]

            ev = tape.events(ea.FETCHED_EVENT)[-1]
            assert ev["delivery_source"] == ea.DELIVERY_STORE_FALLBACK
            assert ev["fallback_reason"] == ea.FALLBACK_CHUNK_CORRUPT
            assert agent.load(ea.record_of(release))["state"]["served"]["seq"] == release.seq
        finally:
            agent.stop()
            receiver.close()


def test_fallback_3_seed_lost_reports_on_agent_and_host(tmp_path: Path) -> None:
    """Seed loss exhausting re-election triggers object-store fallback with reason='seed_lost' on both agent & host."""
    run_id = "run-fb-seed-lost"
    objects = DirectoryObjectStore(tmp_path / "seed_lost_objects")
    store_seed = _make_release_store(tmp_path, "sl_seed", objects=objects)
    store_leaf = _make_release_store(tmp_path, "sl_leaf", objects=objects)
    payloads = {"model-00001.safetensors": b"Z" * (4096 * 4)}
    release = _publish_to_store(store_seed, 1, payloads)
    rk = ws.ReleaseKey(seq=release.seq, version=release.version, path=release.path, policy_hash=release.policy_hash)

    endpoints: dict[tuple[str, str], tuple[str, int]] = {}
    with ws.MtlsCertAuthority() as ca:
        seed_t = ws.LoopbackMtlsTransport(
            ca=ca, identity=ws.PeerIdentity("pool", "e0", run_id, "seed"), peer_endpoints=endpoints
        )
        leaf_t = ws.LoopbackMtlsTransport(
            ca=ca, identity=ws.PeerIdentity("pool", "e1", run_id, "relay"), peer_endpoints=endpoints
        )
        seed_node = wf.FanoutNode(
            engine_id="e0", pool_zone="zone-a", transport=seed_t, cache_dir=store_seed.cache_dir, run_id=run_id
        )
        leaf_node = wf.FanoutNode(
            engine_id="e1", pool_zone="zone-a", transport=leaf_t, cache_dir=store_leaf.cache_dir, run_id=run_id
        )
        seed_node.start()
        leaf_node.start()

        topo = wf.build_zone_topology(
            "zone-a",
            [
                wf.FanoutMember("e0", "zone-a", seed_node.fanout_endpoint),
                wf.FanoutMember("e1", "zone-a", leaf_node.fanout_endpoint),
            ],
            fanout=2,
            preferred_seed="e0",
        )
        coord = wf.ZoneFanoutCoordinator(
            pool_zone="zone-a",
            release_key=rk,
            topology=topo,
            nodes={"e0": seed_node, "e1": leaf_node},
            max_seed_reelections=0,
        )
        coord.apply_topology_to_nodes()

        leaf_tape = _Tape()
        leaf_agent = ea.EngineAgent(
            FakeEngine(token_reply=lambda p, i: [7, 7], in_place=True),
            store_leaf,
            engine_id="e1",
            incarnation="inc-leaf",
            emit=leaf_tape,
            checks=_checks(),
            direct_stream=leaf_node,
        )
        leaf_agent.boot()
        try:
            # Kill primary Seed and exhaust re-elections -> coordinator broadcasts FALLBACK_STORE(seed_lost).
            seed_node.kill()
            coord.mark_node_down("e0")
            directive = coord.handle_seed_failure("e0", reason="node_down")
            assert isinstance(directive, wf.FallbackDirective)
            assert directive.reason == ea.FALLBACK_SEED_LOST
            assert coord.fallback_directive is directive
            assert "e1" in directive.affected_nodes

            # HostLoader resolves via leaf_agent, which falls back cleanly to object store.
            pool = HostEnginePool({"e1": _LocalAgentPoolMember(leaf_agent)})
            pool.start(None, 0)
            host_tape = _Tape()
            resolving = AgentResolvingReleases(
                store_leaf, pool, quorum_s=5.0, poll_s=0.02, emit=host_tape, direct_stream_enabled=True
            )
            fetched = resolving.resolve(release)
            assert fetched.engines == ("e1",)

            agent_ev = leaf_tape.events(ea.FETCHED_EVENT)[-1]
            assert agent_ev["delivery_source"] == ea.DELIVERY_STORE_FALLBACK
            assert agent_ev["fallback_reason"] == ea.FALLBACK_SEED_LOST
            assert agent_ev["store_bytes"] == 4096 * 4

            host_ev = host_tape.events(HOST_PREFETCH_EVENT)[-1]
            assert host_ev["delivery_source"] == ea.DELIVERY_STORE_FALLBACK
            assert host_ev["fallback_reason"] == ea.FALLBACK_SEED_LOST
            assert host_ev["fallback_reasons"] == {"e1": ea.FALLBACK_SEED_LOST}
            assert host_ev["direct_hit_rate"] == 0.0
            assert host_ev["store_bytes"] == 4096 * 4

            assert leaf_agent.load(ea.record_of(release))["state"]["served"]["seq"] == release.seq
        finally:
            leaf_agent.stop()
            leaf_node.close()
            seed_node.close()


def test_fallback_4_late_joiner_waits_for_async_archive_on_release_incomplete(tmp_path: Path) -> None:
    """Late-joining agent misses live stream, hits ReleaseIncomplete while AsyncArchiveQueue is still
    uploading, backs off without going fatal, and recovers once async archive commits RELEASE.json."""
    gated_objects = _GatedObjectStore(tmp_path / "gated_objects")
    trainer_store = PolicyReleaseStore(
        _ObjectBackedStore(gated_objects),
        cache_dir=tmp_path / "trainer_cache",
        clock=lambda: 10.0,
    )
    late_store = _make_release_store(tmp_path, "late", objects=gated_objects)

    trainer_tape = _Tape()
    archive_events: list[dict[str, Any]] = []

    def _on_archive_event(ev: dict[str, Any]) -> None:
        archive_events.append(ev)
        trainer_tape(ev["event"], **{k: v for k, v in ev.items() if k != "event"})

    # Block object-store writes so async archive stays in-flight while trainer commits direct stream.
    gated_objects.gate.clear()
    archive_queue = AsyncArchiveQueue(
        trainer_store,
        mode=ArchiveMode.ASYNC,
        snapshot_root=tmp_path / "archive_snaps",
        on_event=_on_archive_event,
    )

    payloads = {
        "model-00001.safetensors": b"late1-" + bytes(range(256)) * 32,
        "model.safetensors.index.json": json.dumps({"weight_map": {"w": "model-00001.safetensors"}}).encode(),
    }

    class _StubDirectPublisher:
        archive_mode = "async"

        def push(self, seq: int, path: str, staged: Path, **_kw: Any) -> NodeUpload:
            files = {name: (staged / name).stat().st_size for name in payloads}
            return NodeUpload(files=files)

        def commit_manifest(self, record: PolicyRelease) -> dict[str, Any]:
            return {
                "delivery_mode": "direct_stream",
                "direct_stream_bytes": sum((record.files or {}).values()),
                "direct_ready_nodes": 1,
                "wan_bytes": sum((record.files or {}).values()),
                "p2p_bytes": 0,
            }

    class _DummyInnerPublisher:
        def publish(self, state: Any, **_kw: Any) -> dict[str, Any]:
            return {"ok": True}

    def _export(_version: int, directory: Path) -> None:
        _write_weight_dir(directory, payloads)

    publisher = si.ReleasingPublisher(
        _DummyInnerPublisher(),
        trainer_store,
        _export,
        read_position=lambda: 10,
        emit=trainer_tape,
        staging=tmp_path / "staging",
        releaser=BackgroundReleaser(),
        skip_base=False,
        direct_stream=_StubDirectPublisher(),
        archive_queue=archive_queue,
    )

    late_tape = _Tape()
    late_agent = ea.EngineAgent(
        FakeEngine(token_reply=lambda p, i: [7, 7], in_place=True),
        late_store,
        engine_id="e-late",
        incarnation="inc-late",
        emit=late_tape,
        checks=_checks(),
        direct_stream=ea.AgentDirectStream(
            receiver=None,
            pool_zone="zone-a",
            late_joiner_grace_s=0.0,
            incomplete_retry_base_s=0.02,
            incomplete_retry_max_s=0.05,
            incomplete_retry_timeout_s=10.0,
        ),
    )
    late_agent.boot()
    try:
        # 1. Trainer publishes v1 via direct stream while R2 archive is blocked: trainer finishes immediately!
        state = SimpleNamespace(policy_version=1, policy_tensor_hash=lambda: "hash-late-v1")
        publisher.publish(state)
        publisher.drain_releases()

        released_evs = trainer_tape.events("rl_policy_released")
        assert len(released_evs) == 1
        rel_ev = released_evs[0]
        assert rel_ev["delivery_mode"] == "direct_stream"
        assert rel_ev["archive_mode"] == "async"
        assert rel_ev["archive_state"] == "pending"
        assert rel_ev["direct_ready_nodes"] == 1
        assert rel_ev["wan_bytes"] == sum(len(v) for v in payloads.values())
        assert rel_ev["store_bytes"] == 0

        # Wait until background archive thread has started attempting to write to gated store.
        assert gated_objects.write_started.wait(timeout=5.0)
        assert trainer_store.latest() is None  # not visible in object store yet

        # 2. Late-joining sampler requests r1-v1 while async archive is still incomplete.
        release = PolicyRelease(
            seq=1,
            version=1,
            policy_hash="hash-late-v1",
            path="r1-v1",
            released_at=10.0,
            files={k: len(v) for k, v in payloads.items()},
        )
        late_agent.prefetch(ea.record_of(release))

        # Wait until late_agent has attempted at least 2 store resolves (hitting ReleaseIncomplete).
        deadline = time.monotonic() + 5.0
        while len(late_store.resolve_calls) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(late_store.resolve_calls) >= 2
        assert late_agent.fatal is None  # ReleaseIncomplete backoff never trips fatal breaker

        # 3. Unblock async archive; it uploads files, commits RELEASE.json + LATEST.json, and emits rl_policy_archived.
        gated_objects.gate.set()
        assert archive_queue.wait_idle(timeout_s=10.0)
        assert any(e["event"] == EVENT_ARCHIVED and e["archive_state"] == ArchiveState.ARCHIVED.value and e["archive_ok"]
                   for e in archive_events)
        assert trainer_store.latest() is not None

        # 4. Late joiner recovers automatically without losing the release and loads it.
        ready = _wait_ready(late_agent, 1)
        assert ready["on_disk"] is True
        assert ready["delivery_source"] == ea.DELIVERY_STORE_FALLBACK
        assert ready["fallback_reason"] == ea.FALLBACK_LATE_JOINER
        assert ready["store_bytes"] == sum(len(v) for v in payloads.values())
        assert late_agent.fatal is None

        ev = late_tape.events(ea.FETCHED_EVENT)[-1]
        assert ev["delivery_source"] == ea.DELIVERY_STORE_FALLBACK
        assert ev["fallback_reason"] == ea.FALLBACK_LATE_JOINER
        assert late_agent.load(ea.record_of(release))["state"]["served"]["seq"] == 1
    finally:
        gated_objects.gate.set()
        archive_queue.close(drain=True, timeout_s=5.0)
        late_agent.stop()


def test_fallback_5_delta_base_missing(tmp_path: Path) -> None:
    """Delta stream arriving on a node missing the local base falls back with reason='delta_base_missing'."""
    run_id = "run-fb-delta-missing"
    objects = DirectoryObjectStore(tmp_path / "dm_objects")
    trainer_store = PolicyReleaseStore(
        _ObjectBackedStore(objects),
        cache_dir=tmp_path / "dm_trainer_cache",
        clock=lambda: 10.0,
    )
    agent_store = _make_release_store(tmp_path, "dm_agent", objects=objects)

    rng = np.random.default_rng(19)
    base_words = rng.integers(0, 1 << 16, size=600_000, dtype=np.uint16)
    next_words = base_words.copy()
    next_words[:100] ^= 1

    base_dir = tmp_path / "dm_base_v1"
    next_dir = tmp_path / "dm_next_v2"
    _make_bf16_safetensors(base_dir / "model-00001.safetensors", base_words)
    _make_bf16_safetensors(next_dir / "model-00001.safetensors", next_words)
    idx_bytes = json.dumps({"weight_map": {"w": "model-00001.safetensors"}}).encode()
    (base_dir / "model.safetensors.index.json").write_bytes(idx_bytes)
    (next_dir / "model.safetensors.index.json").write_bytes(idx_bytes)

    # Publish both r1-v1 (full) and r2-v2 (delta) to the object store so fallback can rebuild the chain.
    r1 = trainer_store.release_staged(1, "hash-dm-v1", base_dir, position=lambda: (10, None), digest_full=True)
    assert r1 is not None
    chain = DeltaChain(4)
    chain.advance(r1, base_dir)
    r2 = trainer_store.release_staged(
        2, "hash-dm-v2", next_dir, position=lambda: (20, None), delta_base=chain.base(), digest_full=True
    )
    assert r2 is not None and r2.delta is not None

    # Prepare the .ydelta directory to stream r2-v2 directly to an agent that NEVER received r1-v1!
    delta_dir = tmp_path / "dm_stream_v2"
    enc = rd.encode_directory(base_dir, next_dir, delta_dir, max_ratio=0.5)
    assert enc.entries["model-00001.safetensors"].mode == rd.DELTA

    endpoints: dict[tuple[str, str], tuple[str, int]] = {}
    with ws.MtlsCertAuthority() as ca:
        srv_t = ws.LoopbackMtlsTransport(
            ca=ca, identity=ws.PeerIdentity("pool", "e0", run_id, "sampler"), peer_endpoints=endpoints
        )
        cli_t = ws.LoopbackMtlsTransport(
            ca=ca, identity=ws.PeerIdentity("train", "t0", run_id, "trainer"), peer_endpoints=endpoints
        )
        receiver = ws.DirectStreamReceiverServer(
            srv_t, cache_dir=agent_store.cache_dir, run_id=run_id, service=ws.service_route(run_id, "e0")
        )
        receiver.start()
        tape = _Tape()
        agent = ea.EngineAgent(
            FakeEngine(token_reply=lambda p, i: [7, 7], in_place=True),
            agent_store,
            engine_id="e0",
            incarnation="inc-fb5",
            emit=tape,
            checks=_checks(),
            direct_stream=receiver,
        )
        agent.boot()
        try:
            sender = ws.DirectStreamSender(cli_t, sender_node_id="t0", chunk_bytes=4096)
            rk2 = ws.ReleaseKey(seq=r2.seq, version=r2.version, path=r2.path, policy_hash=r2.policy_hash)
            delta_specs = [
                ws.SendFileSpec(
                    file_name="model-00001.safetensors",
                    wire_name="model-00001.safetensors" + rd.DELTA_SUFFIX,
                    local_path=delta_dir / ("model-00001.safetensors" + rd.DELTA_SUFFIX),
                    mode=ws.MODE_DELTA,
                    target_size=enc.entries["model-00001.safetensors"].size,
                    target_sha256=enc.entries["model-00001.safetensors"].sha256,
                ),
                ws.SendFileSpec(
                    file_name="model.safetensors.index.json",
                    wire_name="model.safetensors.index.json",
                    local_path=delta_dir / "model.safetensors.index.json",
                    mode=ws.MODE_FULL,
                    target_size=enc.entries["model.safetensors.index.json"].size,
                    target_sha256=enc.entries["model.safetensors.index.json"].sha256,
                ),
            ]
            with pytest.raises(ws.StreamAbortedError, match="delta_base_missing"):
                sender.push_release(
                    peer_id="e0",
                    service=ws.service_route(run_id, "e0"),
                    run_id=run_id,
                    release_key=rk2,
                    files=delta_specs,
                    manifest_record=asdict(r2),
                )

            st = _wait_stream_state(agent, r2.seq, ("fallback_store",))
            assert st["fallback_reason"] == ea.FALLBACK_DELTA_BASE_MISSING

            # Agent falls back to PolicyReleaseStore, fetches base chain, rebuilds r2-v2, and loads it.
            agent.prefetch(ea.record_of(r2))
            ready = _wait_ready(agent, r2.seq)
            assert ready["on_disk"] is True
            assert ready["delivery_source"] == ea.DELIVERY_STORE_FALLBACK
            assert ready["fallback_reason"] == ea.FALLBACK_DELTA_BASE_MISSING
            assert ready["store_bytes"] > 0
            assert len(agent_store.resolve_calls) == 1

            ev = tape.events(ea.FETCHED_EVENT)[-1]
            assert ev["delivery_source"] == ea.DELIVERY_STORE_FALLBACK
            assert ev["fallback_reason"] == ea.FALLBACK_DELTA_BASE_MISSING
            assert agent.load(ea.record_of(r2))["state"]["served"]["seq"] == r2.seq
        finally:
            agent.stop()
            receiver.close()


def test_fallback_6_timeout(tmp_path: Path) -> None:
    """Stalled direct stream exceeding stream_timeout_s cancels and falls back with reason='timeout'."""
    run_id = "run-fb-timeout"
    store = _make_release_store(tmp_path, "fb_timeout")
    payloads = {"model-00001.safetensors": b"T" * (4096 * 4)}
    release = _publish_to_store(store, 1, payloads)
    rk = ws.ReleaseKey(seq=release.seq, version=release.version, path=release.path, policy_hash=release.policy_hash)

    endpoints: dict[tuple[str, str], tuple[str, int]] = {}
    unblock_sender = threading.Event()
    with ws.MtlsCertAuthority() as ca:
        srv_t = ws.LoopbackMtlsTransport(
            ca=ca, identity=ws.PeerIdentity("pool", "e0", run_id, "sampler"), peer_endpoints=endpoints
        )
        cli_t = ws.LoopbackMtlsTransport(
            ca=ca, identity=ws.PeerIdentity("train", "t0", run_id, "trainer"), peer_endpoints=endpoints
        )
        receiver = ws.DirectStreamReceiverServer(
            srv_t, cache_dir=store.cache_dir, run_id=run_id, service=ws.service_route(run_id, "e0")
        )
        receiver.start()
        tape = _Tape()
        agent = ea.EngineAgent(
            FakeEngine(token_reply=lambda p, i: [7, 7], in_place=True),
            store,
            engine_id="e0",
            incarnation="inc-fb6",
            emit=tape,
            checks=_checks(),
            direct_stream=ea.AgentDirectStream(
                receiver=receiver,
                chunk_timeout_s=0.15,
                stream_timeout_s=0.2,
                poll_interval_s=0.01,
            ),
        )
        agent.boot()

        # Open a real mTLS stream, send HELLO + FILE_META, then stall indefinitely without sending chunks.
        stalled_ready = threading.Event()

        def _stalled_sender() -> None:
            try:
                with cli_t.open_stream("e0", ws.service_route(run_id, "e0"), run_id=run_id, timeout_s=5.0) as s:
                    ws.write_frame(
                        s,
                        ws.FrameType.HELLO,
                        ws.hello_header(
                            run_id=run_id,
                            release_key=rk,
                            sender_node_id="t0",
                            sender_role="trainer",
                            hash_alg=ws.HASH_SHA256,
                            chunk_bytes=4096,
                            total_senders=1,
                            expected_files={"model-00001.safetensors": 4096 * 4},
                        ),
                    )
                    resp = ws.read_frame(s)
                    assert resp.frame_type == ws.FrameType.RESUME
                    sha = _sha256_bytes(payloads["model-00001.safetensors"])
                    ws.write_frame(
                        s,
                        ws.FrameType.FILE_META,
                        ws.file_meta_header(
                            file_name="model-00001.safetensors",
                            wire_name="model-00001.safetensors",
                            mode=ws.MODE_FULL,
                            wire_size=4096 * 4,
                            target_size=4096 * 4,
                            target_sha256=sha,
                            wire_sha256=sha,
                            num_chunks=4,
                        ),
                    )
                    stalled_ready.set()
                    unblock_sender.wait(timeout=10.0)
            except OSError:
                pass

        sender_thread = threading.Thread(target=_stalled_sender, daemon=True)
        sender_thread.start()
        try:
            assert stalled_ready.wait(timeout=5.0)
            _wait_stream_state(agent, release.seq, ("receiving",))
            agent.prefetch(ea.record_of(release))
            ready = _wait_ready(agent, release.seq)

            assert ready["on_disk"] is True
            assert ready["delivery_source"] == ea.DELIVERY_STORE_FALLBACK
            assert ready["fallback_reason"] == ea.FALLBACK_TIMEOUT
            assert ready["store_bytes"] == 4096 * 4
            assert len(store.resolve_calls) == 1

            ev = tape.events(ea.FETCHED_EVENT)[-1]
            assert ev["delivery_source"] == ea.DELIVERY_STORE_FALLBACK
            assert ev["fallback_reason"] == ea.FALLBACK_TIMEOUT
            assert agent.load(ea.record_of(release))["state"]["served"]["seq"] == release.seq
        finally:
            unblock_sender.set()
            sender_thread.join(timeout=2.0)
            agent.stop()
            receiver.close()


def test_direct_stream_resume_reports_chunks_resumed(tmp_path: Path) -> None:
    """Mid-stream disconnect followed by RESUME records accurate chunks_resumed > 0."""
    run_id = "run-resume-metrics"
    store = _make_release_store(tmp_path, "resume_m")
    payloads = {"model-00001.safetensors": b"R" * (4096 * 6)}
    release = _publish_to_store(store, 1, payloads)
    src_dir = tmp_path / "src_resume"
    _write_weight_dir(src_dir, payloads)
    rk = ws.ReleaseKey(seq=release.seq, version=release.version, path=release.path, policy_hash=release.policy_hash)

    endpoints: dict[tuple[str, str], tuple[str, int]] = {}
    with ws.MtlsCertAuthority() as ca:
        srv_t = ws.LoopbackMtlsTransport(
            ca=ca, identity=ws.PeerIdentity("pool", "e0", run_id, "sampler"), peer_endpoints=endpoints
        )
        faults = ws.FaultInjector(disconnect_after_chunks=3, max_disconnects=1)
        cli_t = ws.LoopbackMtlsTransport(
            ca=ca, identity=ws.PeerIdentity("train", "t0", run_id, "trainer"),
            peer_endpoints=endpoints, faults=faults,
        )
        receiver = ws.DirectStreamReceiverServer(
            srv_t, cache_dir=store.cache_dir, run_id=run_id, service=ws.service_route(run_id, "e0")
        )
        receiver.start()
        tape = _Tape()
        agent = ea.EngineAgent(
            FakeEngine(token_reply=lambda p, i: [7, 7], in_place=True),
            store,
            engine_id="e0",
            incarnation="inc-res",
            emit=tape,
            checks=_checks(),
            direct_stream=receiver,
        )
        agent.boot()
        try:
            sender = ws.DirectStreamSender(cli_t, sender_node_id="t0", chunk_bytes=4096, ack_window=1)
            with pytest.raises((OSError, EOFError, ws.WeightStreamError)):
                sender.push_release(
                    peer_id="e0",
                    service=ws.service_route(run_id, "e0"),
                    run_id=run_id,
                    release_key=rk,
                    files=_specs_from_dir(src_dir, list(payloads)),
                    manifest_record=asdict(release),
                )
            # Reconnect and finish via RESUME handshake.
            sender_stats = sender.push_release(
                peer_id="e0",
                service=ws.service_route(run_id, "e0"),
                run_id=run_id,
                release_key=rk,
                files=_specs_from_dir(src_dir, list(payloads)),
                manifest_record=asdict(release),
            )
            assert sender_stats.chunks_skipped_resume == 3

            ready = _wait_ready(agent, release.seq)
            assert ready["on_disk"] is True
            assert ready["delivery_source"] == ea.DELIVERY_DIRECT_WAN
            assert ready["fallback_reason"] is None
            assert ready["chunks_resumed"] == 3
            assert ready["chunks_total"] == 6
            assert store.resolve_calls == []

            st = agent.stream_status(release.seq)
            assert st["chunks_resumed"] == 3
            assert st["verified_chunks"] == 6
            assert st["total_chunks"] == 6
        finally:
            agent.stop()
            receiver.close()


def test_direct_stream_disabled_zero_event_schema_change(tmp_path: Path) -> None:
    """When direct streaming is off (default), agent, host_loader, and publisher emit zero new fields."""
    store = _make_release_store(tmp_path, "disabled")
    payloads = {"model-00001.safetensors": b"D" * 2048}
    release = _publish_to_store(store, 1, payloads)

    agent_tape = _Tape()
    agent = ea.EngineAgent(
        FakeEngine(token_reply=lambda p, i: [7, 7], in_place=True),
        store,
        engine_id="e0",
        incarnation="inc-off",
        emit=agent_tape,
        checks=_checks(),
    )
    agent.boot()
    try:
        assert "direct_stream" not in agent.state()
        pool = HostEnginePool({"e0": _LocalAgentPoolMember(agent)})
        pool.start(None, 0)
        host_tape = _Tape()
        resolving = AgentResolvingReleases(store, pool, quorum_s=5.0, poll_s=0.02, emit=host_tape)
        fetched = resolving.resolve(release)
        assert fetched.engines == ("e0",)

        direct_only_keys = {
            "delivery_source",
            "fallback_reason",
            "delivery_sources",
            "fallback_reasons",
            "direct_hit_rate",
            "effective_mbps",
            "chunks_total",
            "chunks_resumed",
            "wan_bytes",
            "p2p_bytes",
            "store_bytes",
        }
        ready = agent.ready(release.seq)
        assert not (set(ready) & direct_only_keys)

        fetched_ev = agent_tape.events(ea.FETCHED_EVENT)[-1]
        assert not (set(fetched_ev) & direct_only_keys)

        host_ev = host_tape.events(HOST_PREFETCH_EVENT)[-1]
        assert set(host_ev) == {
            "event",
            "seq",
            "release_version",
            "on_disk",
            "late",
            "failed",
            "waited_s",
            "from_store",
        }

        # ReleasingPublisher with direct_stream=None emits zero direct/archive fields.
        pub_tape = _Tape()
        pub_store = _make_release_store(tmp_path, "pub_off")
        publisher = si.ReleasingPublisher(
            SimpleNamespace(publish=lambda _s, **_k: {"ok": True}),
            pub_store,
            lambda _v, d: _write_weight_dir(d, payloads),
            read_position=lambda: 5,
            emit=pub_tape,
            staging=tmp_path / "pub_off_staging",
            releaser=BackgroundReleaser(),
            skip_base=False,
        )
        publisher.publish(SimpleNamespace(policy_version=1, policy_tensor_hash=lambda: "h-off-1"))
        publisher.drain_releases()
        rel_ev = pub_tape.events("rl_policy_released")[-1]
        for forbidden in ("delivery_mode", "direct_stream_bytes", "archive_mode", "archive_state",
                          "wan_bytes", "p2p_bytes", "store_bytes"):
            assert forbidden not in rel_ev
    finally:
        agent.stop()
