"""Unit & loopback mTLS tests for upstream Miles fabric delta hook plugins.

Covers:
  * Standalone PEP 420 namespace-package import of
    ``yeto_miles_plugins.fabric_delta_hooks`` without ``torch``/CUDA and
    declarative ``REQUIRED_MILES_CAPABILITIES`` metadata for Change 1's
    ``capability_probe.py``.
  * Trainer ``post_write_fabric_push`` (``--custom-update-weight-post-write-path``):
    - Upstream ``disk-delta`` multi-rank per-rank shard push (zero single-node
      full-weight aggregation) + global lightweight metadata manifest commit +
      non-blocking ``AsyncArchiveQueue`` R2/S3 enqueue.
    - Upstream ``gpu-delta`` (``gap-zstd``) multi-file bundle push with bounded
      multi-stream striping across multiple ``pool_zone``s (1x WAN/zone),
      primary -> backup Seed failover, and fail-closed auth/path validation.
    - Standard ``full`` shard push and ``FabricWeightStreamTransport``
      ``channel_down`` graceful fail-open to ``AsyncArchiveQueue``.
  * SGLang / Miles ``pre_read_fabric_pull`` (``--sglang-custom-pull-weights-pre-read-hook``):
    - Direct Seed ``READY`` hit (``direct_wan``) and in-pool ``weight_fanout``
      mTLS tree hit (``p2p_fanout``), plus ``EngineAgent`` and scoped runtime
      (1-arg Miles ``hook(ctx)``) integration.
    - WAN ``late_joiner_grace_s`` default (``15.0`` s), in-grace attachment,
      and post-grace ``late_joiner`` fallback.
    - Transparent automatic ``PolicyReleaseStore`` fallback with all 6
      standardized ``fallback_reason`` values (``channel_down`` with
      ``ReleaseIncomplete`` retry backoff, ``timeout``, ``delta_base_missing``
      both via receiver session and local base check, ``chunk_corrupt`` with
      corrupt-copy cleanup, ``seed_lost``, ``late_joiner``).
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

# Ensure packages/yeto-miles-plugins is importable both standalone (PEP 420)
# and after rebasing onto Change 1's packages/yeto-miles-plugins/ wheel layout.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_PLUGINS_ROOT = _REPO_ROOT / "packages" / "yeto-miles-plugins"
if str(_PLUGINS_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGINS_ROOT))

from yeto_miles_plugins import fabric_delta_hooks as fdh  # noqa: E402

from yeto.fabric_client import FabricStream  # noqa: E402
from yeto.rl.engine import engine_agent as ea  # noqa: E402
from yeto.rl.engine import policy_release as pr  # noqa: E402
from yeto.rl.engine import weight_archive as wa  # noqa: E402
from yeto.rl.engine import weight_fanout as wf  # noqa: E402
from yeto.rl.engine import weight_stream as ws  # noqa: E402
from yeto.rl.engine import weight_stream_fabric as wsf  # noqa: E402
from yeto.rl.engine.object_store import DirectoryObjectStore  # noqa: E402
from yeto.rl.engine.resume import CheckpointStore  # noqa: E402


# ------------------------------------------------------------------ test helpers


class _ObjectBackedStore(CheckpointStore):
    def __init__(self, objects: DirectoryObjectStore) -> None:
        super().__init__(objects.root)
        self.objects = objects


class _GatedObjectStore(DirectoryObjectStore):
    """DirectoryObjectStore whose writes can be paused to prove non-blocking async archiving."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.gate = threading.Event()
        self.gate.set()
        self.write_started = threading.Event()
        self.written_keys: list[str] = []
        self._lock = threading.Lock()

    def write_file(self, key: str, source: str | Path) -> None:
        self.write_started.set()
        self.gate.wait(timeout=15.0)
        super().write_file(key, source)
        with self._lock:
            self.written_keys.append(key)

    def write(self, key: str, data: bytes) -> None:
        self.write_started.set()
        self.gate.wait(timeout=15.0)
        super().write(key, data)
        with self._lock:
            self.written_keys.append(key)


class _CountingReleaseStore(pr.PolicyReleaseStore):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.resolve_calls: list[tuple[int, bool]] = []

    def resolve(self, release: pr.PolicyRelease, *, from_store: bool = False, only: Any = None) -> Path:
        self.resolve_calls.append((int(release.seq), bool(from_store)))
        return super().resolve(release, from_store=from_store, only=only)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_release_store(tmp_path: Path, name: str = "store") -> tuple[_GatedObjectStore, _CountingReleaseStore]:
    obj_root = tmp_path / f"{name}_objects"
    cache_root = tmp_path / f"{name}_cache"
    obj_root.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)
    objects = _GatedObjectStore(obj_root)
    ckpt_store = _ObjectBackedStore(objects)
    rel_store = _CountingReleaseStore(ckpt_store, cache_dir=cache_root)
    return objects, rel_store


def _publish_to_store(
    objects: DirectoryObjectStore,
    release: pr.PolicyRelease,
    files_by_rel: dict[str, bytes],
) -> None:
    """Write a complete release + RELEASE.json + LATEST.json into an object store."""
    prefix = f"{pr.RELEASE_DIR}/{release.path}"
    for rel_name, payload in sorted(files_by_rel.items()):
        objects.write(f"{prefix}/{rel_name}", payload)
    record_bytes = pr.json.dumps(asdict(release), sort_keys=True, indent=2).encode("utf-8")
    objects.write(f"{prefix}/{pr.RECORD}", record_bytes)
    objects.write(f"{pr.RELEASE_DIR}/{pr.LATEST}", record_bytes)


def _make_mtls_transport(
    ca: ws.MtlsCertAuthority,
    *,
    run_id: str,
    node_id: str,
    role: str,
    cluster_id: str = "test-cluster",
    registry: dict[tuple[str, str], tuple[str, int]],
    faults: ws.FaultInjector | None = None,
) -> ws.LoopbackMtlsTransport:
    ident = ws.PeerIdentity(cluster_id=cluster_id, node_id=node_id, run_id=run_id, role=role)
    return ws.LoopbackMtlsTransport(
        ca=ca,
        identity=ident,
        peer_endpoints=registry,
        faults=faults,
    )


def _write_file(path: Path, payload: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


# ------------------------------------------------------------------ 1. Metadata & capability contract


def test_capability_metadata_and_standalone_import_without_torch() -> None:
    # Verify standalone PEP 420 namespace import succeeds in a fresh interpreter with ONLY
    # packages/yeto-miles-plugins on PYTHONPATH (zero torch, zero CUDA, zero yeto required at import).
    env = {**os.environ, "PYTHONPATH": str(_PLUGINS_ROOT)}
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from yeto_miles_plugins import fabric_delta_hooks as f; "
                "assert 'torch' not in sys.modules; "
                "assert 'yeto' not in sys.modules; "
                "assert f.REQUIRED_MILES_CAPABILITIES == ('weight_hooks', 'disk_delta')"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    assert fdh.REQUIRED_MILES_CAPABILITIES == ("weight_hooks", "disk_delta")
    assert fdh.REQUIRED_MILES_CAPABILITIES_DISK_DELTA == ("weight_hooks", "disk_delta")
    assert fdh.REQUIRED_MILES_CAPABILITIES_GPU_DELTA == ("weight_hooks", "gpu_delta")
    assert fdh.required_miles_capabilities("disk-delta") == ("weight_hooks", "disk_delta")
    assert fdh.required_miles_capabilities("disk_delta") == ("weight_hooks", "disk_delta")
    assert fdh.required_miles_capabilities("gpu-delta") == ("weight_hooks", "gpu_delta")
    assert fdh.required_miles_capabilities("gap-zstd") == ("weight_hooks", "gpu_delta")
    assert fdh.required_miles_capabilities("full") == ("weight_hooks",)

    assert fdh.HOOK_ENTRYPOINTS == {
        "--custom-update-weight-post-write-path": "yeto_miles_plugins.fabric_delta_hooks:post_write_fabric_push",
        "--sglang-custom-pull-weights-pre-read-hook": "yeto_miles_plugins.fabric_delta_hooks:pre_read_fabric_pull",
    }

    desc = fdh.plugin_descriptor()
    assert desc["schema"] == fdh.HOOK_SCHEMA
    assert desc["required_capabilities_by_mode"]["disk-delta"] == ["weight_hooks", "disk_delta"]
    assert desc["required_capabilities_by_mode"]["gpu-delta"] == ["weight_hooks", "gpu_delta"]
    assert desc["supported_weight_modes"] == ["disk-delta", "gpu-delta", "full"]

    # Mode normalization and fail-closed unknown mode check
    assert fdh.normalize_weight_mode(file_names=["rank_0/shard.gap.zstd"]) == "gpu-delta"
    assert fdh.normalize_weight_mode(file_names=["rank_0/shard.delta"]) == "disk-delta"
    assert fdh.normalize_weight_mode(file_names=["model-00001.safetensors"]) == "full"
    with pytest.raises(fdh.FabricHookConfigError, match="unsupported weight mode"):
        fdh.normalize_weight_mode("invalid-mode")

    # WAN late_joiner_grace_s default is non-zero (15.0 s)
    assert fdh.DEFAULT_WAN_LATE_JOINER_GRACE_S == 15.0
    assert fdh.FabricPreReadRuntime().late_joiner_grace_s == 15.0


# ------------------------------------------------------------------ 2. Multi-rank disk-delta push + non-blocking async archive


def test_multirank_disk_delta_post_write_push_and_nonblocking_archive(tmp_path: Path) -> None:
    """4 trainer ranks push disjoint disk-delta shards directly to Seed without single-node aggregation."""
    run_id = "run-disk-delta-4r"
    ca = ws.MtlsCertAuthority()
    registry: dict[tuple[str, str], tuple[str, int]] = {}

    seed_transport = _make_mtls_transport(ca, run_id=run_id, node_id="seed-a1", role="seed", registry=registry)
    seed_cache = tmp_path / "seed_cache"
    seed_server = ws.DirectStreamReceiverServer(
        seed_transport,
        cache_dir=seed_cache,
        run_id=run_id,
        service=ws.service_route(run_id, "seed-a1"),
    )
    seed_server.start()

    # Slow/gated object store proves AsyncArchiveQueue never blocks trainer post-write steps.
    objects, _rel_store = _make_release_store(tmp_path, "r2_disk_delta")
    objects.gate.clear()

    # Per-rank local archive queues (matching per-trainer-node AsyncArchiveQueue deployment)
    archive_queues: list[wa.AsyncArchiveQueue] = []
    archived_payloads_by_rank: dict[int, dict[str, bytes]] = {}
    events: list[dict[str, Any]] = []

    def _make_rank_uploader(rank_idx: int):
        def _upload(job: wa.ArchiveJob) -> int:
            assert job.snapshot_dir is not None
            total = 0
            rec: dict[str, bytes] = {}
            for rel_name in sorted(job.files):
                p = job.snapshot_dir / rel_name
                data = p.read_bytes()
                objects.write(f"{pr.RELEASE_DIR}/{job.path}/{rel_name}", data)
                rec[rel_name] = data
                total += len(data)
            archived_payloads_by_rank[rank_idx] = rec
            return total

        return _upload

    try:
        world_size = 4
        shared_policy_hash = "d15cde17a00000000000000000000001"
        expected_all_files: dict[str, bytes] = {}
        rank_results: list[fdh.PostWritePushResult] = []

        for rank in range(world_size):
            # Each trainer node has ONLY its own rank directory (zero full-weight aggregation)
            rank_dir = tmp_path / f"trainer_node_{rank}" / "r1-v7"
            shard_rel = f"rank_{rank:02d}/layer_delta_{rank}.delta"
            shard_bytes = (f"disk-delta-rank-{rank}-".encode("utf-8") * 2048) + bytes([rank]) * 1024
            _write_file(rank_dir / shard_rel, shard_bytes)
            expected_all_files[shard_rel] = shard_bytes

            t_transport = _make_mtls_transport(
                ca,
                run_id=run_id,
                node_id=f"trainer-{rank}",
                role="trainer",
                registry=registry,
            )
            aq = wa.AsyncArchiveQueue(
                mode=wa.ArchiveMode.ASYNC,
                snapshot_root=tmp_path / f"archive_snaps_rank_{rank}",
                upload_fn=_make_rank_uploader(rank),
            )
            archive_queues.append(aq)

            # Simulated upstream Miles disk-delta post-write context
            miles_ctx = SimpleNamespace(
                mode="disk-delta",
                weight_version=7,
                seq=1,
                path="r1-v7",
                policy_hash=shared_policy_hash,
                rank=rank,
                world_size=world_size,
                output_dir=rank_dir,
                base_version=6,
                base_seq=0,
                base_path="r0-v6",
            )

            t_start = time.perf_counter()
            res = fdh.post_write_fabric_push(
                miles_ctx,
                run_id=run_id,
                transport=t_transport,
                archive_queue=aq,
                zone_seeds={"zone-a": ["seed-a1"]},
                chunk_bytes=8192,
                max_parallel_streams=2,
                on_event=events.append,
            )
            elapsed = time.perf_counter() - t_start

            # Post-write returns promptly even though R2 gate is CLOSED (non-blocking async archive!)
            assert elapsed < 5.0
            assert res.direct_push_ok
            assert res.weight_mode == "disk-delta"
            assert res.compression == "disk-delta"
            assert res.required_capabilities == ("weight_hooks", "disk_delta")
            # Strictly only this rank's shard was read/pushed (no single-node aggregation)
            assert res.local_files == (shard_rel,)
            assert res.local_bytes == len(shard_bytes)
            assert res.wan_bytes == len(shard_bytes)
            assert res.manifest_committed is False
            assert res.archive_state in ("pending", "running")
            rank_results.append(res)

            # Mutate/remove trainer local staged shard immediately: AsyncArchiveQueue hardlink snapshot protects it!
            (rank_dir / shard_rel).unlink()

        # Verify max_local_rank_bytes guardrail blocks accidental full-weight aggregation
        oversized_dir = tmp_path / "oversized"
        _write_file(oversized_dir / "rank_00/full.delta", b"x" * 4096)
        with pytest.raises(fdh.FabricHookConfigError, match="single-node aggregation is prohibited"):
            fdh.post_write_fabric_push(
                {"mode": "disk-delta", "version": 8, "output_dir": oversized_dir, "max_local_rank_bytes": 1024},
                run_id=run_id,
                transport=_make_mtls_transport(ca, run_id=run_id, node_id="trainer-0", role="trainer", registry=registry),
                zone_seeds={"zone-a": ["seed-a1"]},
            )

        # Rank 0 builds global manifest from metadata ONLY (no weight bytes aggregated) and commits READY
        combined_record = fdh.build_combined_manifest_record(rank_results)
        assert sorted(combined_record["files"]) == sorted(expected_all_files)
        rk = ws.ReleaseKey(seq=1, version=7, path="r1-v7", policy_hash=shared_policy_hash)
        commit_res = fdh.commit_fabric_release_manifest(
            release_key=rk,
            record=combined_record,
            zone_seeds={"zone-a": ["seed-a1"]},
            run_id=run_id,
            transport=_make_mtls_transport(ca, run_id=run_id, node_id="trainer-0", role="trainer", registry=registry),
            total_senders=world_size,
            chunk_bytes=8192,
        )
        assert commit_res["zone-a"].ok

        # Seed session is now atomically READY with all 4 ranks' exact bytes
        sess = seed_server.get_session(rk)
        assert sess is not None
        assert sess.state == ws.SessionState.READY
        assert sess.ready_dir is not None
        for rel_name, expected_bytes in expected_all_files.items():
            assert (sess.ready_dir / rel_name).read_bytes() == expected_bytes

        # Unblock R2 object store gate and drain async archive queues
        objects.gate.set()
        for aq in archive_queues:
            aq.close(drain=True)
            assert aq.metrics().archived == 1

        # All 4 ranks' hardlink snapshots survived trainer deletion and archived cleanly to R2
        assert len(archived_payloads_by_rank) == world_size
        for rank in range(world_size):
            rel_name = f"rank_{rank:02d}/layer_delta_{rank}.delta"
            assert archived_payloads_by_rank[rank][rel_name] == expected_all_files[rel_name]

        assert len(events) == world_size
        assert all(ev["event"] == fdh.EVENT_POST_WRITE_PUSH for ev in events)
    finally:
        objects.gate.set()
        for aq in archive_queues:
            aq.close(drain=False)
        seed_server.close()


# ------------------------------------------------------------------ 3. gpu-delta (gap-zstd), multi-stream, multi-zone, backup Seed failover


def test_gpu_delta_gap_zstd_multistream_multizone_and_seed_failover(tmp_path: Path) -> None:
    """gpu-delta (gap-zstd) bundle pushes via parallel streams across 2 zones with backup Seed failover."""
    run_id = "run-gpu-delta-zstd"
    ca = ws.MtlsCertAuthority()
    registry: dict[tuple[str, str], tuple[str, int]] = {}

    # Zone A: primary seed-a1 is NOT started (simulating dead primary), backup seed-a2 IS healthy.
    # Zone B: primary seed-b1 IS healthy.
    seed_a2_t = _make_mtls_transport(ca, run_id=run_id, node_id="seed-a2", role="seed", registry=registry)
    seed_b1_t = _make_mtls_transport(ca, run_id=run_id, node_id="seed-b1", role="seed", registry=registry)
    srv_a2 = ws.DirectStreamReceiverServer(
        seed_a2_t, cache_dir=tmp_path / "cache_a2", run_id=run_id, service=ws.service_route(run_id, "seed-a2")
    )
    srv_b1 = ws.DirectStreamReceiverServer(
        seed_b1_t, cache_dir=tmp_path / "cache_b1", run_id=run_id, service=ws.service_route(run_id, "seed-b1")
    )
    srv_a2.start()
    srv_b1.start()

    objects, rel_store = _make_release_store(tmp_path, "r2_gpu_delta")
    archive_q = wa.AsyncArchiveQueue(
        store=rel_store,
        mode=wa.ArchiveMode.ASYNC,
        snapshot_root=tmp_path / "gpu_delta_snaps",
    )

    try:
        bundle_dir = tmp_path / "gpu_delta_bundle"
        bundle_files = {
            "rank_0/sparse_xor_part0.gap.zstd": b"GAPZSTD0" + os.urandom(24 * 1024),
            "rank_0/sparse_xor_part1.gap.zstd": b"GAPZSTD1" + os.urandom(24 * 1024),
            "rank_0/sparse_xor_part2.gap.zstd": b"GAPZSTD2" + os.urandom(16 * 1024),
            "rank_0/gap_zstd_index.json": b'{"format":"gap-zstd","base_version":11,"tensors":3}',
        }
        for rel, data in bundle_files.items():
            _write_file(bundle_dir / rel, data)

        trainer_t = _make_mtls_transport(ca, run_id=run_id, node_id="trainer-0", role="trainer", registry=registry)

        # Register process-level runtime to verify Miles 1-argument invocation `post_write_fabric_push(ctx)`!
        pw_runtime = fdh.FabricPostWriteRuntime(
            run_id=run_id,
            transport=trainer_t,
            archive_queue=archive_q,
            zone_seeds={
                "zone-a": ["seed-a1-dead", "seed-a2"],
                "zone-b": ["seed-b1"],
            },
            chunk_bytes=4096,
            max_parallel_streams=4,
        )
        miles_ctx = {
            "update_weight_mode": "gpu-delta",
            "delta_format": "gap-zstd",
            "weight_version": 12,
            "seq": 3,
            "base_version": 11,
            "bundle_dir": bundle_dir,
        }

        with fdh.fabric_hooks_runtime(post_write=pw_runtime):
            res = fdh.post_write_fabric_push(miles_ctx)

        assert res.direct_push_ok
        assert res.weight_mode == "gpu-delta"
        assert res.compression == "gap-zstd"
        assert res.required_capabilities == ("weight_hooks", "gpu_delta")
        assert res.manifest_committed is True

        # Zone A transparently failed over from dead primary seed-a1-dead -> backup seed-a2
        assert res.zone_results["zone-a"].ok
        assert res.zone_results["zone-a"].attempted_seeds == ("seed-a1-dead", "seed-a2")
        assert res.zone_results["zone-a"].seed_id == "seed-a2"
        # Zone B delivered directly to primary seed-b1
        assert res.zone_results["zone-b"].ok
        assert res.zone_results["zone-b"].seed_id == "seed-b1"
        # Multi-stream striping used across files + zones
        assert res.parallel_streams_used >= 4

        rk = ws.ReleaseKey(seq=3, version=12, path="r3-v12", policy_hash=res.policy_hash)
        for srv in (srv_a2, srv_b1):
            sess = srv.get_session(rk)
            assert sess is not None
            assert sess.state == ws.SessionState.READY
            assert sess.ready_dir is not None
            for rel, expected in bundle_files.items():
                assert (sess.ready_dir / rel).read_bytes() == expected

        # Background AsyncArchiveQueue completes R2 archival cleanly
        archive_q.close(drain=True)
        latest = rel_store.latest()
        assert latest is not None
        assert latest.seq == 3 and latest.version == 12
        assert latest.manifest["upstream_miles_delta"]["mode"] == "gpu-delta"
        assert latest.manifest["upstream_miles_delta"]["compression"] == "gap-zstd"
    finally:
        archive_q.close(drain=False)
        srv_a2.close()
        srv_b1.close()


# ------------------------------------------------------------------ 4. End-to-end Seed + in-pool weight_fanout -> pre_read_fabric_pull READY hit


def test_pre_read_fabric_pull_ready_hit_on_seed_and_fanout_leaf(tmp_path: Path) -> None:
    """Trainer post-write -> Seed (direct_wan) -> Leaf (p2p_fanout) -> SGLang pre-read READY hit."""
    run_id = "run-fanout-hit"
    ca = ws.MtlsCertAuthority()
    registry: dict[tuple[str, str], tuple[str, int]] = {}

    # Set up a 2-node pool_zone ("zone-a"): Seed + Leaf connected via FanoutNode
    seed_t = _make_mtls_transport(ca, run_id=run_id, node_id="seed-0", role="seed", registry=registry)
    leaf_t = _make_mtls_transport(ca, run_id=run_id, node_id="leaf-1", role="relay", registry=registry)
    trainer_t = _make_mtls_transport(ca, run_id=run_id, node_id="trainer-0", role="trainer", registry=registry)

    seed_node = wf.FanoutNode(
        engine_id="seed-0",
        pool_zone="zone-a",
        transport=seed_t,
        cache_dir=tmp_path / "seed_cache",
        run_id=run_id,
        sender_role="seed",
    )
    leaf_node = wf.FanoutNode(
        engine_id="leaf-1",
        pool_zone="zone-a",
        transport=leaf_t,
        cache_dir=tmp_path / "leaf_cache",
        run_id=run_id,
        sender_role="relay",
    )
    seed_node.start()
    leaf_node.start()

    _objects, rel_store = _make_release_store(tmp_path, "unused_store")

    try:
        stage_dir = tmp_path / "stage_full"
        payloads = {
            "model-00001-of-00002.safetensors": b"TENSOR_A" * 4096,
            "model-00002-of-00002.safetensors": b"TENSOR_B" * 4096,
        }
        for rel, data in payloads.items():
            _write_file(stage_dir / rel, data)

        policy_hash = "f0110000000000000000000000000042"
        rk = ws.ReleaseKey(seq=5, version=20, path="r5-v20", policy_hash=policy_hash)

        members = [
            wf.FanoutMember(engine_id="seed-0", pool_zone="zone-a", fanout_endpoint=seed_node.fanout_endpoint, health_score=100),
            wf.FanoutMember(engine_id="leaf-1", pool_zone="zone-a", fanout_endpoint=leaf_node.fanout_endpoint, health_score=80),
        ]
        zone_topo = wf.build_zone_topology("zone-a", members, fanout=2, seeds_per_zone=1)
        assert zone_topo.primary_seed == "seed-0"
        seed_node.set_topology(rk, zone_topo)
        leaf_node.set_topology(rk, zone_topo)

        # Trainer pushes ONLY to the zone Seed (1x WAN)
        push_res = fdh.post_write_fabric_push(
            {"mode": "full", "seq": 5, "version": 20, "path": "r5-v20", "policy_hash": policy_hash, "output_dir": stage_dir},
            run_id=run_id,
            transport=trainer_t,
            zone_seeds={"zone-a": ["seed-0"]},
            chunk_bytes=8192,
            max_parallel_streams=2,
        )
        assert push_res.direct_push_ok
        assert push_res.wan_bytes == sum(len(v) for v in payloads.values())

        # Seed calls pre_read_fabric_pull -> READY via direct_wan (zero PolicyReleaseStore calls!)
        seed_events: list[dict[str, Any]] = []
        seed_pull = fdh.pre_read_fabric_pull(
            SimpleNamespace(seq=5, weight_version=20, path="r5-v20", mode="full"),
            receiver=seed_node,
            release_store=rel_store,
            late_joiner_grace_s=2.0,
            stream_timeout_s=10.0,
            on_event=seed_events.append,
        )
        assert seed_pull.direct_hit is True
        assert seed_pull.used_fallback is False
        assert seed_pull.fallback_reason is None
        assert seed_pull.delivery_source == fdh.DELIVERY_DIRECT_WAN
        assert seed_pull.store_bytes == 0
        assert seed_pull.wan_bytes == sum(len(v) for v in payloads.values())
        assert os.fspath(seed_pull) == str(seed_pull.ready_dir)
        for rel, data in payloads.items():
            assert (Path(seed_pull) / rel).read_bytes() == data

        # Leaf calls pre_read_fabric_pull via scoped 1-arg Miles runtime -> READY via p2p_fanout!
        leaf_rt = fdh.FabricPreReadRuntime(
            run_id=run_id,
            engine_id="leaf-1",
            pool_zone="zone-a",
            receiver=leaf_node,
            release_store=rel_store,
            late_joiner_grace_s=5.0,
            stream_timeout_s=10.0,
        )
        with fdh.fabric_hooks_runtime(pre_read=leaf_rt):
            leaf_pull = fdh.pre_read_fabric_pull({"seq": 5, "version": 20, "path": "r5-v20"})

        assert leaf_pull.direct_hit is True
        assert leaf_pull.used_fallback is False
        assert leaf_pull.fallback_reason is None
        assert leaf_pull.delivery_source == fdh.DELIVERY_P2P_FANOUT
        assert leaf_pull.wan_bytes == 0
        assert leaf_pull.fanout_bytes == sum(len(v) for v in payloads.values())
        assert leaf_pull.store_bytes == 0
        for rel, data in payloads.items():
            assert (leaf_pull.ready_dir / rel).read_bytes() == data

        # Zero object-store downloads occurred on either Seed or Leaf
        assert rel_store.resolve_calls == []
        assert seed_events[0]["event"] == fdh.EVENT_PRE_READ_PULL
        assert seed_events[0]["direct_hit"] is True
    finally:
        seed_node.close()
        leaf_node.close()


# ------------------------------------------------------------------ 5. WAN late_joiner_grace_s attachment & expiry


def test_pre_read_late_joiner_grace_attaches_live_stream_and_falls_back_after_expiry(tmp_path: Path) -> None:
    run_id = "run-grace"
    ca = ws.MtlsCertAuthority()
    registry: dict[tuple[str, str], tuple[str, int]] = {}

    seed_t = _make_mtls_transport(ca, run_id=run_id, node_id="seed-0", role="seed", registry=registry)
    trainer_t = _make_mtls_transport(ca, run_id=run_id, node_id="trainer-0", role="trainer", registry=registry)
    srv = ws.DirectStreamReceiverServer(
        seed_t, cache_dir=tmp_path / "seed_cache", run_id=run_id, service=ws.service_route(run_id, "seed-0")
    )
    srv.start()

    objects, rel_store = _make_release_store(tmp_path, "grace_store")

    try:
        # Case A: Stream arrives 80ms after pre_read starts, well within late_joiner_grace_s=2.0 -> direct hit!
        stage = tmp_path / "stage_grace"
        payload = b"GRACE_HIT_" * 1024
        _write_file(stage / "shard_0.delta", payload)

        def _delayed_push() -> None:
            time.sleep(0.08)
            fdh.post_write_fabric_push(
                {"mode": "disk-delta", "seq": 1, "version": 1, "path": "r1-v1", "output_dir": stage},
                run_id=run_id,
                transport=trainer_t,
                zone_seeds={"zone-a": ["seed-0"]},
                chunk_bytes=4096,
            )

        t = threading.Thread(target=_delayed_push, daemon=True)
        t.start()
        pull_hit = fdh.pre_read_fabric_pull(
            {"seq": 1, "version": 1, "path": "r1-v1", "mode": "disk-delta"},
            receiver=srv,
            release_store=rel_store,
            late_joiner_grace_s=2.0,
            stream_timeout_s=5.0,
        )
        t.join(timeout=5.0)
        assert pull_hit.direct_hit is True
        assert pull_hit.fallback_reason is None
        assert (pull_hit.ready_dir / "shard_0.delta").read_bytes() == payload
        assert rel_store.resolve_calls == []

        # Case B: Release r2-v2 never arrives on stream; grace expires -> PolicyReleaseStore fallback (late_joiner)!
        r2_payload = b"LATE_STORE_" * 512
        r2_rel = pr.PolicyRelease(
            seq=2,
            version=2,
            policy_hash="latehash000000000000000000000002",
            path="r2-v2",
            files={"shard_0.delta": len(r2_payload)},
            file_sha256={"shard_0.delta": _sha256_bytes(r2_payload)},
        )
        _publish_to_store(objects, r2_rel, {"shard_0.delta": r2_payload})

        pull_late = fdh.pre_read_fabric_pull(
            {"seq": 2, "version": 2, "path": "r2-v2", "mode": "disk-delta"},
            receiver=srv,
            release_store=rel_store,
            late_joiner_grace_s=0.05,
            stream_timeout_s=2.0,
        )
        assert pull_late.used_fallback is True
        assert pull_late.direct_hit is False
        assert pull_late.delivery_source == fdh.DELIVERY_STORE_FALLBACK
        assert pull_late.fallback_reason == fdh.FALLBACK_LATE_JOINER
        assert (pull_late.ready_dir / "shard_0.delta").read_bytes() == r2_payload
        assert rel_store.resolve_calls == [(2, False)]
    finally:
        srv.close()


# ------------------------------------------------------------------ 6. Channel failure + async R2 archive + ReleaseIncomplete backoff fallback


def test_channel_down_post_write_archives_and_pre_read_falls_back_across_release_incomplete(tmp_path: Path) -> None:
    """When fabric channel is down, post-write still archives asynchronously and pre-read transparently falls back."""
    run_id = "run-chan-down"
    ca = ws.MtlsCertAuthority()
    registry: dict[tuple[str, str], tuple[str, int]] = {}

    # Trainer uses FabricWeightStreamTransport with a failing FabricClient (simulating gateway/channel outage)
    class _DownFabricClient:
        def open_stream(self, *args: Any, **kwargs: Any) -> Any:
            raise wsf.FabricNonDeliveryError("yeto-fabric gateway offline", node_id="seed-down", service="bulk")

    trainer_ident = ws.PeerIdentity(cluster_id="c1", node_id="trainer-0", run_id=run_id, role="trainer")
    fabric_transport = wsf.FabricWeightStreamTransport(
        run_id=run_id,
        local_identity=trainer_ident,
        client=_DownFabricClient(),
    )

    objects, rel_store = _make_release_store(tmp_path, "r2_channel_down")
    # Pause R2 writes initially so pre_read exercises ReleaseIncomplete exponential backoff!
    objects.gate.clear()
    archive_q = wa.AsyncArchiveQueue(
        store=rel_store,
        mode=wa.ArchiveMode.ASYNC,
        snapshot_root=tmp_path / "chan_down_snaps",
    )

    try:
        stage = tmp_path / "stage_chan_down"
        data = b"CHANNEL_DOWN_PAYLOAD_" * 1024
        _write_file(stage / "rank_0/shard.gap.zstd", data)

        # Post-write fails over direct push gracefully (fail_open=True) AND enqueues AsyncArchiveQueue!
        push_res = fdh.post_write_fabric_push(
            {"mode": "gpu-delta", "seq": 4, "version": 15, "path": "r4-v15", "output_dir": stage},
            run_id=run_id,
            transport=fabric_transport,
            archive_queue=archive_q,
            zone_seeds={"zone-a": ["seed-down"]},
            fail_open_on_stream_error=True,
        )
        assert push_res.direct_push_ok is False
        assert push_res.ok is True  # Archive durability succeeded
        assert push_res.zone_results["zone-a"].fallback_reason == fdh.FALLBACK_CHANNEL_DOWN
        assert push_res.archive_state in ("pending", "running")

        # Receiver has a paused disconnected session simulating channel_down
        rk = ws.ReleaseKey(seq=4, version=15, path="r4-v15", policy_hash=push_res.policy_hash)
        sess = ws.DirectReleaseSession(tmp_path / "rx_cache", rk, run_id=run_id)
        sess.state = ws.SessionState.PAUSED
        sess.last_disconnect_error = "ConnectionResetError: fabric gateway down"

        # Unblock R2 archive after 120ms so pre_read retries ReleaseIncomplete and succeeds cleanly
        def _release_r2() -> None:
            time.sleep(0.12)
            objects.gate.set()

        t = threading.Thread(target=_release_r2, daemon=True)
        t.start()

        pull_res = fdh.pre_read_fabric_pull(
            {"seq": 4, "version": 15, "path": "r4-v15", "mode": "gpu-delta"},
            session=sess,
            release_store=rel_store,
            chunk_timeout_s=0.05,
            stream_timeout_s=0.2,
            incomplete_retry_base_s=0.03,
            incomplete_retry_max_s=0.08,
            incomplete_retry_timeout_s=5.0,
        )
        t.join(timeout=5.0)

        assert pull_res.used_fallback is True
        assert pull_res.delivery_source == fdh.DELIVERY_STORE_FALLBACK
        assert pull_res.fallback_reason == fdh.FALLBACK_CHANNEL_DOWN
        assert pull_res.store_bytes == len(data)
        assert (pull_res.ready_dir / "rank_0/shard.gap.zstd").read_bytes() == data
    finally:
        objects.gate.set()
        archive_q.close(drain=False)


# ------------------------------------------------------------------ 7. Fallback reasons: timeout, delta_base_missing, chunk_corrupt, seed_lost


def test_pre_read_fallback_timeout_delta_base_missing_chunk_corrupt_and_seed_lost(tmp_path: Path) -> None:
    run_id = "run-fallbacks"
    objects, rel_store = _make_release_store(tmp_path, "fb_store")

    def _seed_store(seq: int, version: int, payload: bytes, rel_name: str = "shard.bin") -> pr.PolicyRelease:
        rel = pr.PolicyRelease(
            seq=seq,
            version=version,
            policy_hash=f"hash{seq:028d}",
            path=f"r{seq}-v{version}",
            files={rel_name: len(payload)},
            file_sha256={rel_name: _sha256_bytes(payload)},
        )
        _publish_to_store(objects, rel, {rel_name: payload})
        return rel

    # (a) TIMEOUT: session stays RECEIVING without chunk progress past chunk_timeout_s
    rel_to = _seed_store(10, 10, b"TIMEOUT_OK_" * 256)
    rk_to = ws.ReleaseKey(seq=10, version=10, path=rel_to.path, policy_hash=rel_to.policy_hash)
    sess_to = ws.DirectReleaseSession(tmp_path / "rx_to", rk_to, run_id=run_id)
    sess_to.state = ws.SessionState.RECEIVING

    res_to = fdh.pre_read_fabric_pull(
        {"release": rel_to},
        session=sess_to,
        release_store=rel_store,
        chunk_timeout_s=0.04,
        stream_timeout_s=0.5,
        poll_interval_s=0.01,
    )
    assert res_to.used_fallback is True
    assert res_to.fallback_reason == fdh.FALLBACK_TIMEOUT
    assert (res_to.ready_dir / "shard.bin").read_bytes() == b"TIMEOUT_OK_" * 256

    # (b) DELTA_BASE_MISSING (Case 1: upstream gpu-delta READY on disk, but local engine lacks base_version=10)
    rel_db1 = _seed_store(11, 11, b"FULL_FALLBACK_11_" * 256, rel_name="rank_0/delta.gap.zstd")
    rk_db1 = ws.ReleaseKey(seq=11, version=11, path=rel_db1.path, policy_hash=rel_db1.policy_hash)
    sess_db1 = ws.DirectReleaseSession(tmp_path / "rx_db1", rk_db1, run_id=run_id)
    ready_db1 = tmp_path / "rx_db1" / rel_db1.path
    _write_file(ready_db1 / "rank_0/delta.gap.zstd", b"FULL_FALLBACK_11_" * 256)
    sess_db1.state = ws.SessionState.READY
    sess_db1.ready_dir = ready_db1
    sess_db1.committed_release = rel_db1

    res_db1 = fdh.pre_read_fabric_pull(
        {"release": rel_db1, "mode": "gpu-delta", "base_version": 10},
        session=sess_db1,
        release_store=rel_store,
        available_base_versions={8, 9},  # 10 is missing!
    )
    assert res_db1.used_fallback is True
    assert res_db1.fallback_reason == fdh.FALLBACK_DELTA_BASE_MISSING
    assert (res_db1.ready_dir / "rank_0/delta.gap.zstd").read_bytes() == b"FULL_FALLBACK_11_" * 256

    # (b) DELTA_BASE_MISSING (Case 2: DirectReleaseSession failed with delta_base_missing during materialization)
    rel_db2 = _seed_store(12, 12, b"FULL_FALLBACK_12_" * 256)
    rk_db2 = ws.ReleaseKey(seq=12, version=12, path=rel_db2.path, policy_hash=rel_db2.policy_hash)
    sess_db2 = ws.DirectReleaseSession(tmp_path / "rx_db2", rk_db2, run_id=run_id)
    sess_db2.state = ws.SessionState.FALLBACK_STORE
    sess_db2.failure_reason = "delta_base_missing"

    res_db2 = fdh.pre_read_fabric_pull(
        {"release": rel_db2, "mode": "disk-delta"},
        session=sess_db2,
        release_store=rel_store,
    )
    assert res_db2.used_fallback is True
    assert res_db2.fallback_reason == fdh.FALLBACK_DELTA_BASE_MISSING
    assert (res_db2.ready_dir / "shard.bin").read_bytes() == b"FULL_FALLBACK_12_" * 256

    # (c) CHUNK_CORRUPT: READY copy on disk has tampered bytes -> cleaned up & clean from_store=True pull!
    good_13 = b"GOOD_13_" * 256
    rel_corrupt = _seed_store(13, 13, good_13)
    rk_c = ws.ReleaseKey(seq=13, version=13, path=rel_corrupt.path, policy_hash=rel_corrupt.policy_hash)
    sess_c = ws.DirectReleaseSession(tmp_path / "rx_corrupt", rk_c, run_id=run_id)
    corrupt_ready = tmp_path / "rx_corrupt" / rel_corrupt.path
    _write_file(corrupt_ready / "shard.bin", b"TAMPERED" * 256)
    sess_c.state = ws.SessionState.READY
    sess_c.ready_dir = corrupt_ready
    sess_c.committed_release = rel_corrupt

    res_corrupt = fdh.pre_read_fabric_pull(
        {"release": rel_corrupt},
        session=sess_c,
        release_store=rel_store,
    )
    assert res_corrupt.used_fallback is True
    assert res_corrupt.fallback_reason == fdh.FALLBACK_CHUNK_CORRUPT
    assert not corrupt_ready.exists()  # Corrupt local dir was cleaned up
    assert (res_corrupt.ready_dir / "shard.bin").read_bytes() == good_13
    assert (13, True) in rel_store.resolve_calls  # Forced clean from_store=True

    # (d) SEED_LOST via FanoutNode.trigger_fallback
    ca = ws.MtlsCertAuthority()
    reg: dict[tuple[str, str], tuple[str, int]] = {}
    leaf_t = _make_mtls_transport(ca, run_id=run_id, node_id="leaf-sl", role="relay", registry=reg)
    leaf = wf.FanoutNode(
        engine_id="leaf-sl",
        pool_zone="zone-a",
        transport=leaf_t,
        cache_dir=tmp_path / "leaf_sl_cache",
        run_id=run_id,
    )
    rel_sl = _seed_store(14, 14, b"SEED_LOST_OK_" * 256)
    rk_sl = ws.ReleaseKey(seq=14, version=14, path=rel_sl.path, policy_hash=rel_sl.policy_hash)
    leaf.trigger_fallback(rk_sl, reason=wf.FALLBACK_REASON_SEED_LOST)

    # Wire through a lightweight duck-typed EngineAgent carrying AgentDirectStream + releases
    fake_agent = SimpleNamespace(
        engine_id="leaf-sl",
        direct_stream=ea.AgentDirectStream(receiver=leaf, pool_zone="zone-a", late_joiner_grace_s=0.0),
        releases=rel_store,
    )
    res_sl = fdh.pre_read_fabric_pull({"release": rel_sl}, engine_agent=fake_agent)
    assert res_sl.used_fallback is True
    assert res_sl.fallback_reason == fdh.FALLBACK_SEED_LOST
    assert res_sl.engine_id == "leaf-sl"
    assert res_sl.pool_zone == "zone-a"
    assert (res_sl.ready_dir / "shard.bin").read_bytes() == b"SEED_LOST_OK_" * 256

    # (e) No PolicyReleaseStore configured -> raises typed FabricPullError carrying fallback_reason
    with pytest.raises(fdh.FabricPullError) as exc_info:
        fdh.pre_read_fabric_pull(
            {"seq": 99, "version": 99, "path": "r99-v99"},
            receiver=leaf,
            release_store=None,
            late_joiner_grace_s=0.0,
        )
    assert exc_info.value.fallback_reason == fdh.FALLBACK_LATE_JOINER


# ------------------------------------------------------------------ 8. Security & RESUME bitmap recovery


def test_post_write_rejects_path_traversal_and_auth_mismatch_and_supports_resume(tmp_path: Path) -> None:
    run_id = "run-sec-resume"
    ca = ws.MtlsCertAuthority()
    registry: dict[tuple[str, str], tuple[str, int]] = {}

    seed_t = _make_mtls_transport(ca, run_id=run_id, node_id="seed-0", role="seed", registry=registry)
    srv = ws.DirectStreamReceiverServer(
        seed_t, cache_dir=tmp_path / "seed_cache", run_id=run_id, service=ws.service_route(run_id, "seed-0")
    )
    srv.start()

    try:
        # Path traversal rejected fail-closed before any network I/O
        legit = _write_file(tmp_path / "legit.delta", b"abc" * 512)
        trainer_t = _make_mtls_transport(ca, run_id=run_id, node_id="trainer-0", role="trainer", registry=registry)
        with pytest.raises(ws.InvalidPathError):
            fdh.post_write_fabric_push(
                {"mode": "disk-delta", "seq": 1, "version": 1, "files": [("../escape.delta", legit)]},
                run_id=run_id,
                transport=trainer_t,
                zone_seeds={"zone-a": ["seed-0"]},
            )

        # Wrong run_id certificate rejected fail-closed with strict_auth=True (default)
        rogue_t = _make_mtls_transport(ca, run_id="wrong-run", node_id="trainer-0", role="trainer", registry=registry)
        with pytest.raises(ws.AuthenticationError):
            fdh.post_write_fabric_push(
                {"mode": "disk-delta", "seq": 1, "version": 1, "files": [("shard.delta", legit)]},
                run_id="wrong-run",
                transport=rogue_t,
                zone_seeds={"zone-a": ["seed-0"]},
                service_fn=lambda _r, _p: ws.service_route(run_id, "seed-0"),
            )

        # Mid-stream disconnect at 50% -> RESUME skips already-verified chunks on retry!
        faults = ws.FaultInjector(disconnect_after_chunks=2)
        flaky_t = _make_mtls_transport(
            ca, run_id=run_id, node_id="trainer-0", role="trainer", registry=registry, faults=faults
        )
        big_dir = tmp_path / "resume_stage"
        big_payload = os.urandom(4 * 4096)  # 4 chunks of 4096 bytes
        _write_file(big_dir / "rank_0/big.gap.zstd", big_payload)

        # First attempt disconnects mid-transfer (after 2 of 4 chunks verified on Seed)
        res1 = fdh.post_write_fabric_push(
            {"mode": "gpu-delta", "seq": 7, "version": 7, "path": "r7-v7", "output_dir": big_dir, "ack_window": 1},
            run_id=run_id,
            transport=flaky_t,
            zone_seeds={"zone-a": ["seed-0"]},
            chunk_bytes=4096,
            max_parallel_streams=1,
            fail_open_on_stream_error=True,
        )
        assert res1.direct_push_ok is False

        # Second attempt reconnects cleanly: Seed RESUME bitmap skips the 2 already-verified chunks!
        res2 = fdh.post_write_fabric_push(
            {"mode": "gpu-delta", "seq": 7, "version": 7, "path": "r7-v7", "output_dir": big_dir},
            run_id=run_id,
            transport=trainer_t,
            zone_seeds={"zone-a": ["seed-0"]},
            chunk_bytes=4096,
            max_parallel_streams=1,
        )
        assert res2.direct_push_ok is True
        assert res2.chunks_skipped_resume == 2
        assert res2.chunks_sent == 2

        pull = fdh.pre_read_fabric_pull(
            {"seq": 7, "version": 7, "path": "r7-v7", "mode": "gpu-delta"},
            receiver=srv,
            late_joiner_grace_s=0.0,
        )
        assert pull.direct_hit is True
        assert pull.chunks_resumed >= 2
        assert (pull.ready_dir / "rank_0/big.gap.zstd").read_bytes() == big_payload
    finally:
        srv.close()


# ------------------------------------------------------------------ 9. Subset per-rank hardlink archive & live adoption during backoff


def test_per_rank_subset_archive_isolates_files_and_adopts_late_ready_stream(tmp_path: Path) -> None:
    """Passing a per-rank subset of files from a shared dir archives ONLY this rank's files and leaves no temp dirs."""
    run_id = "run-subset-adopt"
    ca = ws.MtlsCertAuthority()
    registry: dict[tuple[str, str], tuple[str, int]] = {}

    seed_t = _make_mtls_transport(ca, run_id=run_id, node_id="seed-0", role="seed", registry=registry)
    trainer_t = _make_mtls_transport(ca, run_id=run_id, node_id="trainer-0", role="trainer", registry=registry)
    srv = ws.DirectStreamReceiverServer(
        seed_t, cache_dir=tmp_path / "seed_cache", run_id=run_id, service=ws.service_route(run_id, "seed-0")
    )
    srv.start()

    objects, rel_store = _make_release_store(tmp_path, "subset_store")
    archive_q = wa.AsyncArchiveQueue(
        store=rel_store,
        mode=wa.ArchiveMode.ASYNC,
        snapshot_root=tmp_path / "subset_snaps",
    )

    try:
        shared_dir = tmp_path / "shared_stage"
        rank0_data = b"RANK_0_ONLY_" * 512
        rank1_data = b"RANK_1_OTHER_" * 512
        p0 = _write_file(shared_dir / "rank_0/shard.delta", rank0_data)
        _write_file(shared_dir / "rank_1/shard.delta", rank1_data)

        # Rank 0 specifies ONLY its own file from shared_dir
        res = fdh.post_write_fabric_push(
            {
                "mode": "disk-delta",
                "seq": 1,
                "version": 1,
                "path": "r1-v1",
                "output_dir": shared_dir,
                "files": [p0],
                "rank": 0,
                "world_size": 1,
            },
            run_id=run_id,
            transport=trainer_t,
            archive_queue=archive_q,
            zone_seeds={"zone-a": ["seed-0"]},
        )
        assert res.direct_push_ok
        assert res.local_files == ("rank_0/shard.delta",)
        # No leftover temporary hardlink staging directories in shared_dir
        assert not any(p.name.startswith(".yeto-hook-archive-") for p in shared_dir.iterdir())

        archive_q.close(drain=True)
        latest = rel_store.latest()
        assert latest is not None
        assert list(latest.files or {}) == ["rank_0/shard.delta"]

        # Test live stream adoption during ReleaseIncomplete backoff:
        # Release r2-v2 is NOT in store yet, late_joiner_grace_s=0.0 enters Phase 2 backoff,
        # and while backing off the live stream commits READY -> adopted with direct_hit=True!
        r2_stage = tmp_path / "r2_stage"
        r2_data = b"LIVE_ADOPT_" * 512
        _write_file(r2_stage / "rank_0/live.delta", r2_data)

        def _push_during_backoff() -> None:
            time.sleep(0.08)
            fdh.post_write_fabric_push(
                {"mode": "disk-delta", "seq": 2, "version": 2, "path": "r2-v2", "output_dir": r2_stage},
                run_id=run_id,
                transport=trainer_t,
                zone_seeds={"zone-a": ["seed-0"]},
                chunk_bytes=4096,
            )

        t = threading.Thread(target=_push_during_backoff, daemon=True)
        t.start()
        adopted = fdh.pre_read_fabric_pull(
            {"seq": 2, "version": 2, "path": "r2-v2", "mode": "disk-delta"},
            receiver=srv,
            release_store=rel_store,
            late_joiner_grace_s=0.0,
            incomplete_retry_base_s=0.02,
            incomplete_retry_max_s=0.05,
            incomplete_retry_timeout_s=3.0,
        )
        t.join(timeout=5.0)
        assert adopted.direct_hit is True
        assert adopted.used_fallback is False
        assert adopted.fallback_reason is None
        assert adopted.store_bytes == 0
        assert (adopted.ready_dir / "rank_0/live.delta").read_bytes() == r2_data
    finally:
        archive_q.close(drain=False)
        srv.close()


# ------------------------------------------------------------------ 10. Real FabricWeightStreamTransport end-to-end & strict error checks


def test_real_fabric_weight_stream_transport_end_to_end_and_strict_config_errors(tmp_path: Path) -> None:
    """Exercise FabricWeightStreamTransport + FabricStreamListener + DirectStreamSender through both hooks."""
    run_id = "run-fabric-real-sock"
    seed_ident = ws.PeerIdentity(cluster_id="c1", node_id="seed-f0", run_id=run_id, role="seed")
    trainer_ident = ws.PeerIdentity(cluster_id="c1", node_id="trainer-f0", run_id=run_id, role="trainer")

    seed_transport = wsf.FabricWeightStreamTransport(
        run_id=run_id,
        local_identity=seed_ident,
        inbound_peer_identity=trainer_ident,
        listen_host="127.0.0.1",
        listen_port=0,
    )
    srv = ws.DirectStreamReceiverServer(
        seed_transport,
        cache_dir=tmp_path / "fabric_seed_cache",
        run_id=run_id,
        service=ws.service_route(run_id, "seed-f0"),
    )
    listener = srv.start()
    host, port = listener.address.rsplit(":", 1)

    class _LoopbackFabricClient:
        def __init__(self) -> None:
            self.opened_channels: list[str] = []

        def open_stream(
            self,
            node_id: str,
            service: str,
            *,
            channel_class: str = "bulk",
            metadata: dict[str, str] | None = None,
            timeout_s: float = 30.0,
        ) -> FabricStream:
            self.opened_channels.append(channel_class)
            sock = socket.create_connection((host, int(port)), timeout=timeout_s)
            return FabricStream(
                sock,
                node_id=node_id,
                service=service,
                channel_class=channel_class,
                metadata=metadata or {},
            )

    client = _LoopbackFabricClient()
    trainer_transport = wsf.FabricWeightStreamTransport(
        run_id=run_id,
        local_identity=trainer_ident,
        client=client,
        tuning=wsf.FabricStreamTuning(),
    )

    try:
        stage = tmp_path / "fabric_stage"
        files = {
            "rank_0/p0.gap.zstd": b"FABRIC_GPU_DELTA_0_" * 1024,
            "rank_0/p1.gap.zstd": b"FABRIC_GPU_DELTA_1_" * 1024,
        }
        for rel, data in files.items():
            _write_file(stage / rel, data)

        push_res = fdh.post_write_fabric_push(
            {"mode": "gpu-delta", "seq": 9, "version": 42, "path": "r9-v42", "output_dir": stage},
            run_id=run_id,
            transport=trainer_transport,
            zone_seeds={"zone-fabric": ["seed-f0"]},
            chunk_bytes=4096,
            max_parallel_streams=2,
        )
        assert push_res.direct_push_ok is True
        assert push_res.manifest_committed is True
        assert push_res.parallel_streams_used >= 2
        assert "bulk" in client.opened_channels
        if hasattr(trainer_transport, "bulk_pool_stats"):
            pool_stats = trainer_transport.bulk_pool_stats()
            assert pool_stats.max_parallel_streams >= 2
            assert pool_stats.peak_active_streams >= 2

        pull_res = fdh.pre_read_fabric_pull(
            {"seq": 9, "version": 42, "path": "r9-v42", "mode": "gpu-delta"},
            receiver=srv,
            late_joiner_grace_s=0.0,
        )
        assert pull_res.direct_hit is True
        assert pull_res.delivery_source == fdh.DELIVERY_DIRECT_WAN
        for rel, data in files.items():
            assert (pull_res.ready_dir / rel).read_bytes() == data

        # fail_open_on_stream_error=False raises FabricHookError when stream fails
        with pytest.raises(fdh.FabricHookError, match="direct fabric push failed"):
            fdh.post_write_fabric_push(
                {
                    "mode": "disk-delta",
                    "seq": 10,
                    "version": 43,
                    "output_dir": stage,
                    "fail_open_on_stream_error": False,
                },
                run_id=run_id,
                transport=wsf.FabricWeightStreamTransport(
                    run_id=run_id, local_identity=trainer_ident, client=None
                ),
                zone_seeds={"zone-fabric": ["seed-f0"]},
            )

        # Missing required fields fail closed with FabricHookConfigError
        with pytest.raises(fdh.FabricHookConfigError, match="run_id"):
            fdh.post_write_fabric_push({"version": 1, "output_dir": stage}, zone_seeds={"z": ["s"]})
        with pytest.raises(fdh.FabricHookConfigError, match="zone_seeds"):
            fdh.post_write_fabric_push({"version": 1, "output_dir": stage}, run_id=run_id)
        with pytest.raises(fdh.FabricHookConfigError, match="version"):
            fdh.post_write_fabric_push({"output_dir": stage}, run_id=run_id, zone_seeds={"z": ["s"]})
    finally:
        trainer_transport.close()
        srv.close()
        seed_transport.close()


# ------------------------------------------------------------------ 11. Real upstream Miles 3-arg protocol & baseline no-op (H1)


def _start_local_fabric_bridge(
    target_host: str,
    target_port: int,
    *,
    unix_path: Path | None = None,
) -> tuple[Any, str, Callable[[], None]]:
    """Minimal real ``FabricClient`` bridge server implementing the 4-byte JSON handshake + TCP relay."""
    if unix_path is not None:
        unix_path.parent.mkdir(parents=True, exist_ok=True)
        unix_path.unlink(missing_ok=True)
        srv_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv_sock.bind(str(unix_path))
        os.chmod(unix_path, 0o600)
        srv_sock.listen(32)
        endpoint = str(unix_path)
    else:
        srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv_sock.bind(("127.0.0.1", 0))
        srv_sock.listen(32)
        h, p = srv_sock.getsockname()
        endpoint = f"{h}:{p}"

    srv_sock.settimeout(0.1)
    stop_ev = threading.Event()
    handshakes: list[dict[str, Any]] = []
    active_socks: list[socket.socket] = []
    lock = threading.Lock()

    def _recv_exact(sock: socket.socket, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise EOFError("bridge EOF")
            buf.extend(chunk)
        return bytes(buf)

    def _pipe(src: socket.socket, dst: socket.socket) -> None:
        try:
            while not stop_ev.is_set():
                data = src.recv(65536)
                if not data:
                    break
                dst.sendall(data)
        except OSError:
            pass
        finally:
            try:
                dst.shutdown(socket.SHUT_WR)
            except OSError:
                pass

    def _handle(client_sock: socket.socket) -> None:
        upstream: socket.socket | None = None
        try:
            (length,) = struct.unpack("!I", _recv_exact(client_sock, 4))
            req = json.loads(_recv_exact(client_sock, length).decode("utf-8"))
            with lock:
                handshakes.append(req)
            upstream = socket.create_connection((target_host, target_port), timeout=5.0)
            with lock:
                active_socks.append(upstream)
            resp = json.dumps({"ok": True}).encode("utf-8")
            client_sock.sendall(struct.pack("!I", len(resp)) + resp)
            t1 = threading.Thread(target=_pipe, args=(client_sock, upstream), daemon=True)
            t2 = threading.Thread(target=_pipe, args=(upstream, client_sock), daemon=True)
            t1.start()
            t2.start()
            t1.join(timeout=15.0)
            t2.join(timeout=15.0)
        except (EOFError, OSError, ValueError):
            pass
        finally:
            for s in (client_sock, upstream):
                if s is not None:
                    try:
                        s.close()
                    except OSError:
                        pass

    def _accept_loop() -> None:
        while not stop_ev.is_set():
            try:
                conn, _addr = srv_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with lock:
                active_socks.append(conn)
            threading.Thread(target=_handle, args=(conn,), daemon=True).start()

    thread = threading.Thread(target=_accept_loop, name="test-fabric-bridge", daemon=True)
    thread.start()

    def _close() -> None:
        stop_ev.set()
        try:
            srv_sock.close()
        except OSError:
            pass
        with lock:
            socks = list(active_socks)
            active_socks.clear()
        for s in socks:
            try:
                s.close()
            except OSError:
                pass
        thread.join(timeout=2.0)
        if unix_path is not None:
            unix_path.unlink(missing_ok=True)

    return handshakes, endpoint, _close


def test_upstream_miles_three_arg_call_baseline_noop_and_index_metadata(tmp_path: Path) -> None:
    """Matches exact Miles delta.py call: hook(ImmutableNamespace, directory, list(rollout_engines))."""
    run_id = "run-miles-3arg"
    ca = ws.MtlsCertAuthority()
    registry: dict[tuple[str, str], tuple[str, int]] = {}

    seed_t = _make_mtls_transport(ca, run_id=run_id, node_id="seed-m0", role="seed", registry=registry)
    trainer_t = _make_mtls_transport(ca, run_id=run_id, node_id="trainer-m0", role="trainer", registry=registry)
    srv = ws.DirectStreamReceiverServer(
        seed_t, cache_dir=tmp_path / "seed_cache", run_id=run_id, service=ws.service_route(run_id, "seed-m0")
    )
    srv.start()

    try:
        # (a) Baseline call (Miles delta.py L181): empty delta_dir right after rmtree + makedirs -> clean no-op!
        empty_base_dir = tmp_path / "delta_dir"
        empty_base_dir.mkdir()
        noop_res = fdh.post_write_fabric_push(object(), str(empty_base_dir), [object(), object()])
        assert noop_res.noop is True
        assert noop_res.noop_reason == "baseline_empty_dir"
        assert noop_res.ok is True
        assert noop_res.engines_count == 2
        assert noop_res.local_files == ()

        # Non-existent dir on a non-sender rank -> clean no-op without raising
        missing_res = fdh.post_write_fabric_push(object(), str(tmp_path / "nonexistent_v_dir"), [])
        assert missing_res.noop is True
        assert missing_res.noop_reason == "no_local_rank_files"
        assert missing_res.ok is True

        # (b) Version publication call (Miles delta.py L373): version/base_version read from
        #     model.safetensors.index.json -> metadata.version / metadata.base_version!
        v1_dir = tmp_path / "delta_dir" / "weight_v000001"
        shard_bytes = b"MILES_DISK_DELTA_SHARD_V1_" * 512
        index_obj = {
            "metadata": {
                "version": "000001",
                "base_version": "000000",
                "delta_encoding": "xor",
                "compression_format": "zstd",
                "checksum_format": "sha256",
            },
            "weight_map": {"model.layers.0.weight": "model-00000-of-00001.safetensors"},
        }
        index_bytes = json.dumps(index_obj).encode("utf-8")
        _write_file(v1_dir / "model-00000-of-00001.safetensors", shard_bytes)
        _write_file(v1_dir / "model.safetensors.index.json", index_bytes)

        # ImmutableNamespace-like read-only object (not a dict) carrying merged Miles args + hook config
        class _ImmutableView:
            __slots__ = ("run_id", "zone_seeds", "transport", "chunk_bytes", "update_weight_transfer_mode")

            def __init__(self) -> None:
                self.run_id = run_id
                self.zone_seeds = {"zone-a": ["seed-m0"]}
                self.transport = trainer_t
                self.chunk_bytes = 4096
                self.update_weight_transfer_mode = "disk-delta"

        engines = [object(), object()]
        res_v1 = fdh.post_write_fabric_push(_ImmutableView(), str(v1_dir), engines)
        assert res_v1.noop is False
        assert res_v1.direct_push_ok is True
        assert res_v1.version == 1
        assert res_v1.seq == 1
        assert res_v1.path == "r1-v1"
        assert res_v1.weight_mode == "disk-delta"
        assert res_v1.compression == "zstd"
        assert res_v1.engines_count == 2
        assert res_v1.manifest_record is not None
        assert res_v1.manifest_record["manifest"]["upstream_miles_delta"]["delta_base"]["base_version"] == 0

        # Positional-tolerant pre_read_fabric_pull matching Miles/SGLang multi-arg call patterns
        pull_v1 = fdh.pre_read_fabric_pull(
            SimpleNamespace(mode="disk-delta"),
            str(v1_dir),
            engines,
            receiver=srv,
            late_joiner_grace_s=0.0,
        )
        assert pull_v1.direct_hit is True
        assert pull_v1.version == 1
        assert (pull_v1.ready_dir / "model-00000-of-00001.safetensors").read_bytes() == shard_bytes
        assert (pull_v1.ready_dir / "model.safetensors.index.json").read_bytes() == index_bytes

        # (c) Directory-name fallback when model.safetensors.index.json is absent (non-rank-0 local dir)
        v2_dir = tmp_path / "delta_dir" / "weight_v000002"
        v2_shard = b"MILES_RANK_ONLY_V2_" * 512
        _write_file(v2_dir / "model-00001-of-00002.safetensors", v2_shard)

        res_v2 = fdh.post_write_fabric_push(_ImmutableView(), str(v2_dir), [object()])
        assert res_v2.direct_push_ok is True
        assert res_v2.version == 2
        assert res_v2.seq == 2
        assert res_v2.path == "r2-v2"

        # Positional integer version arg in pre_read_fabric_pull(view, target_version, local_dir, source_dir)
        pull_v2 = fdh.pre_read_fabric_pull(
            object(),
            2,
            str(tmp_path / "local_ckpt"),
            str(v2_dir),
            receiver=srv,
            late_joiner_grace_s=0.0,
        )
        assert pull_v2.direct_hit is True
        assert pull_v2.version == 2
        assert (pull_v2.ready_dir / "model-00001-of-00002.safetensors").read_bytes() == v2_shard
    finally:
        srv.close()


# ------------------------------------------------------------------ 12. Lazy rank-actor bootstrap with zero configure_* calls (H2)


def test_lazy_rank_actor_bootstrap_from_env_tcp_and_unix_without_configure_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In a trainer rank actor where configure_post_write_runtime was NEVER called,
    post_write_fabric_push lazily bootstraps and caches FabricClient ->
    FabricWeightStreamTransport(max_parallel_streams=...) from env vars."""
    run_id = "run-lazy-actor"
    seed_ident = ws.PeerIdentity(cluster_id="trainer", node_id="seed-lazy-0", run_id=run_id, role="seed")
    trainer_ident = ws.PeerIdentity(cluster_id="trainer", node_id="rank-actor-0", run_id=run_id, role="trainer")

    seed_transport = wsf.FabricWeightStreamTransport(
        run_id=run_id,
        local_identity=seed_ident,
        inbound_peer_identity=trainer_ident,
        listen_host="127.0.0.1",
        listen_port=0,
    )
    srv = ws.DirectStreamReceiverServer(
        seed_transport,
        cache_dir=tmp_path / "seed_lazy_cache",
        run_id=run_id,
        service=ws.service_route(run_id, "seed-lazy-0"),
    )
    listener = srv.start()
    seed_host, seed_port_s = listener.address.rsplit(":", 1)

    tcp_handshakes, tcp_endpoint, close_tcp_bridge = _start_local_fabric_bridge(seed_host, int(seed_port_s))
    short_sock_dir = tempfile.TemporaryDirectory(prefix="yf-", dir="/tmp")
    unix_sock_path = Path(short_sock_dir.name) / "b.sock"
    unix_handshakes, unix_endpoint, close_unix_bridge = _start_local_fabric_bridge(
        seed_host, int(seed_port_s), unix_path=unix_sock_path
    )

    # Guarantee ZERO process-global configured runtime (simulating a fresh Ray rank actor)
    prev_rt = fdh.configure_post_write_runtime(None)
    fdh.reset_lazy_post_write_runtime()

    try:
        # --- Part A: TCP bridge bootstrap + per-process cache reuse across two steps ---
        monkeypatch.setenv("YETO_FABRIC_RUN_ID", run_id)
        monkeypatch.setenv("YETO_FABRIC_BRIDGE_TCP", tcp_endpoint)
        monkeypatch.delenv("YETO_FABRIC_BRIDGE_UNIX", raising=False)
        monkeypatch.setenv("YETO_FABRIC_ZONE_SEEDS_JSON", json.dumps({"zone-a": ["seed-lazy-0"]}))
        monkeypatch.setenv("YETO_FABRIC_NODE_ID", "rank-actor-0")
        monkeypatch.setenv("YETO_FABRIC_MAX_PARALLEL_STREAMS", "3")
        monkeypatch.setenv("YETO_FABRIC_CHUNK_BYTES", "4096")

        assert fdh.get_post_write_runtime() is None

        v1_dir = tmp_path / "actor_delta" / "weight_v000001"
        v1_blob = b"LAZY_ACTOR_V1_" * 1024
        _write_file(v1_dir / "model-00000-of-00001.safetensors", v1_blob)
        _write_file(
            v1_dir / "model.safetensors.index.json",
            json.dumps({"metadata": {"version": "000001", "base_version": "000000", "delta_encoding": "xor"}}).encode(),
        )

        # Pure Miles 3-arg call with ZERO configure_* calls and ZERO transport/sender kwargs!
        res1 = fdh.post_write_fabric_push(object(), str(v1_dir), [object()])
        assert res1.direct_push_ok is True
        assert res1.version == 1
        assert res1.sender_node_id == "rank-actor-0"
        assert res1.parallel_streams_used >= 2
        assert len(tcp_handshakes) >= 2
        assert any(h["channel_class"] == "bulk" for h in tcp_handshakes)

        # Second step reuses the cached lazy runtime (exact same FabricWeightStreamTransport instance)
        assert len(fdh._LAZY_POST_WRITE_CACHE) == 1
        cached_rt_before = next(iter(fdh._LAZY_POST_WRITE_CACHE.values()))
        assert cached_rt_before.transport.max_parallel_streams == 3

        v2_dir = tmp_path / "actor_delta" / "weight_v000002"
        v2_blob = b"LAZY_ACTOR_V2_" * 1024
        _write_file(v2_dir / "model-00000-of-00001.safetensors", v2_blob)
        res2 = fdh.post_write_fabric_push(object(), str(v2_dir), [object()])
        assert res2.direct_push_ok is True
        assert res2.version == 2
        assert len(fdh._LAZY_POST_WRITE_CACHE) == 1
        assert next(iter(fdh._LAZY_POST_WRITE_CACHE.values())) is cached_rt_before

        # Verify Seed received both releases verbatim
        for ver, expected in ((1, v1_blob), (2, v2_blob)):
            pull = fdh.pre_read_fabric_pull(object(), ver, receiver=srv, late_joiner_grace_s=0.0)
            assert pull.direct_hit is True
            assert (pull.ready_dir / "model-00000-of-00001.safetensors").read_bytes() == expected

        # --- Part B: Unix Domain Socket bridge bootstrap (`YETO_FABRIC_BRIDGE_UNIX`) ---
        fdh.reset_lazy_post_write_runtime()
        monkeypatch.delenv("YETO_FABRIC_BRIDGE_TCP", raising=False)
        monkeypatch.setenv("YETO_FABRIC_BRIDGE_UNIX", unix_endpoint)

        v3_dir = tmp_path / "actor_delta" / "weight_v000003"
        v3_blob = b"LAZY_ACTOR_UNIX_V3_" * 1024
        _write_file(v3_dir / "model-00000-of-00001.safetensors", v3_blob)
        res3 = fdh.post_write_fabric_push(object(), str(v3_dir), [object()])
        assert res3.direct_push_ok is True
        assert res3.version == 3
        assert len(unix_handshakes) >= 1

        pull3 = fdh.pre_read_fabric_pull(object(), 3, receiver=srv, late_joiner_grace_s=0.0)
        assert pull3.direct_hit is True
        assert (pull3.ready_dir / "model-00000-of-00001.safetensors").read_bytes() == v3_blob
    finally:
        fdh.reset_lazy_post_write_runtime()
        fdh.configure_post_write_runtime(prev_rt)
        close_tcp_bridge()
        close_unix_bridge()
        short_sock_dir.cleanup()
        srv.close()
        seed_transport.close()
