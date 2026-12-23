"""End-to-end production entrypoint wiring & loopback mTLS fault-injection suite
for ``fabric-upstream-delta-transport`` (Tasks 3.1, 3.2, 3.3, 4.1).

Covers:
  1. All 5 production runtime entrypoints (closing every previously unwired gap):
     - ``yeto.rl.engine.run_flags``: ``--rl-direct-stream-parallel-streams`` &
       ``--rl-direct-stream-late-joiner-grace-s`` registration + default-off parity.
     - ``yeto.rl.adapters.miles.sampler_island.wire_policy_releases``: opt-in
       ``FabricWeightStreamTransport`` + ``DirectStreamSender`` + ``AsyncArchiveQueue``
       wiring in both ``upstream_hook`` and legacy ``by-node`` / staged modes, plus
       zero-diff default-off guarantee.
     - ``yeto.rl.engine.engine_agent_entry.build_agent``: real loopback TCP and
       ``0600`` UDS ``StreamListener`` + ``FanoutNode`` bound into
       ``AgentDirectStream`` (no ``receiver=None``) with WAN default
       ``late_joiner_grace_s = 15.0`` and topology hint propagation.
     - ``yeto.rl.engine.engine_sampler_entry.build_host_releases``: propagation
       of ``direct_stream_enabled``, ``pool_zone``, and WAN ``late_joiner_grace_s``
       into ``AgentResolvingReleases``.
     - ``yeto.rl.engine.session_host`` & ``yeto.rl.engine.host_loader``:
       ``pool_zone`` Seed election & topology metadata in ``direct_stream_hint``,
       automatic bitmap-ranked Seed re-election on Seed loss/stall, and structured
       telemetry (``direct_hit_rate``, ``wan_bytes``, ``fanout_bytes``,
       ``fallback_reason``).
     - ``yeto.rl.engine.weight_archive``: ``max_disk_bytes`` / ``max_pending``
       backpressure guardrails and structured telemetry hooks.

  2. End-to-end loopback TLS 1.3 mTLS simulation (4-rank trainer ``disk-delta``
     & ``gpu-delta`` push -> 1x WAN Seed -> 4-node in-pool mTLS fanout):
     (0) Happy-path ``disk-delta`` & ``gpu-delta`` (``gap-zstd``) 4x4 push with
         strict 1x WAN egress, 3x in-pool fanout, and non-blocking async R2 archive.
     (a) Mid-stream disconnect + persistent chunk-bitmap ``RESUME``.
     (b) Primary Seed SIGKILL (hard crash) + bitmap-ranked Seed re-election +
         Trainer ``RESUME`` without re-transferring verified chunks.
     (c) Corrupt relay rejection (``RelayCorrupt``) + automatic relay ejection
         and healthy upstream recovery.
     (d) Late-joiner within vs past ``late_joiner_grace_s``.
     (e) Permanent ``channel_down`` automatic R2/S3 fallback with 0 dropped
         releases and 100% SHA-256 integrity.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import stat
import tempfile
import threading
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from yeto import cli
from yeto.rl.adapters.miles import island_entry
from yeto.rl.adapters.miles import sampler_island as si
from yeto.rl.adapters.sampler_engines.fake import FakeEngine
from yeto.rl.engine import engine_agent as ea
from yeto.rl.engine import engine_agent_entry as agent_entry
from yeto.rl.engine import engine_sampler_entry as sampler_entry
from yeto.rl.engine import host_loader as hl
from yeto.rl.engine import release_delta as rd
from yeto.rl.engine import run_flags
from yeto.rl.engine import sample_roles as sr
from yeto.rl.engine import session_host as sh
from yeto.rl.engine import weight_fanout as wf
from yeto.rl.engine import weight_stream as ws
from yeto.rl.engine import weight_stream_fabric as wsf
from yeto.rl.engine.object_store import DirectoryObjectStore, upload_file
from yeto.rl.engine.policy_release import (
    PolicyRelease,
    PolicyReleaseStore,
    check_release_files,
)
from yeto.rl.engine.resume import CheckpointStore
from yeto.rl.engine.sampler_checks import PostLoadChecks
from yeto.rl.engine.weight_archive import (
    ArchiveJob,
    ArchiveMode,
    ArchiveState,
    AsyncArchiveQueue,
    BackpressurePolicy,
)

NUM_RANKS = 4
NUM_NODES = 4
POOL_ZONE = "us-east-pool-a"
FANOUT_DEGREE = 2


@pytest.fixture(autouse=True)
def _no_download_spread(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YETO_RL_RELEASE_SPREAD_S", "0")


# ------------------------------------------------------------------ helpers


class _Tape(list):
    def __call__(self, event: str, **fields: Any) -> None:
        self.append({"event": event, **fields})

    def events(self, name: str | None = None) -> list[dict[str, Any]]:
        return [row for row in self if name is None or row["event"] == name]


class _ObjectBackedStore(CheckpointStore):
    def __init__(self, objects: DirectoryObjectStore) -> None:
        super().__init__(objects.root)
        self.objects = objects


class _GatedR2Store(DirectoryObjectStore):
    """In-memory-gated DirectoryObjectStore simulating a slower R2/S3 bucket."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.gate = threading.Event()
        self.gate.set()
        self.write_started = threading.Event()
        self._lock = threading.Lock()
        self.write_keys: list[str] = []

    def write_file(self, key: str, source: str | Path) -> None:
        self.write_started.set()
        self.gate.wait(timeout=15.0)
        super().write_file(key, source)
        with self._lock:
            self.write_keys.append(key)

    def write(self, key: str, data: bytes) -> None:
        self.write_started.set()
        self.gate.wait(timeout=15.0)
        super().write(key, data)
        with self._lock:
            self.write_keys.append(key)


class _CountingReleaseStore(PolicyReleaseStore):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.resolve_calls: list[tuple[int, bool]] = []

    def resolve(self, release: PolicyRelease, *, from_store: bool = False, only: Any = None) -> Path:
        self.resolve_calls.append((int(release.seq), bool(from_store)))
        return super().resolve(release, from_store=from_store, only=only)


class _LocalAgentPoolMember(FakeEngine):
    pool_member = True
    reloads_in_place = True

    def __init__(self, agent: ea.EngineAgent) -> None:
        super().__init__(token_reply=lambda prompt, i: [7, 7], in_place=True)
        self.agent = agent
        self.received_hints: list[dict[str, Any]] = []

    def start(self, release: Any, version: int) -> Any:
        return super().start(None, version)

    def load(self, release: Any, version: int) -> Any:
        target = release.release if hasattr(release, "release") else release
        if isinstance(target, PolicyRelease):
            self.agent.load(ea.record_of(target))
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
            if isinstance(hint, dict):
                self.received_hints.append(dict(hint))
                agent_entry._apply_direct_stream_hint_topology(self.agent, (body or {}).get("record"), hint)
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


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_store(tmp_path: Path, name: str, objects: DirectoryObjectStore) -> _CountingReleaseStore:
    ckpt = _ObjectBackedStore(objects)
    mirror = rd.DeltaMirror(tmp_path / f"{name}_mirror", scope=name)
    return _CountingReleaseStore(ckpt, cache_dir=tmp_path / f"{name}_cache", mirror=mirror, clock=lambda: 100.0)


def _wait_ready(agent: ea.EngineAgent, seq: int, *, timeout: float = 15.0) -> dict[str, Any]:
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
    timeout: float = 20.0,
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if all(nodes[eid].stream_status(rk).state == ws.SessionState.READY for eid in eids):
            return
        time.sleep(0.01)
    states = {eid: (nodes[eid].stream_status(rk).state.value, nodes[eid].stream_status(rk).failure_reason) for eid in eids}
    raise AssertionError(f"nodes did not reach READY within {timeout}s: {states}")


def _verify_dir_integrity(
    ready_dir: Path,
    release: PolicyRelease,
    expected_files: dict[str, bytes],
    expected_sha: dict[str, str],
) -> None:
    check_release_files(release, ready_dir)
    for fname, raw in expected_files.items():
        path = ready_dir / fname
        assert path.is_file(), f"missing {fname} in {ready_dir}"
        got = path.read_bytes()
        assert got == raw, f"byte mismatch on {fname}"
        assert _sha256(got) == expected_sha[fname], f"sha256 mismatch on {fname}"


def _build_4rank_delta_payloads(
    tmp_path: Path,
    *,
    tag: str,
    mode: str = "disk-delta",
    shard_bytes: int = 128 * 1024,
) -> tuple[list[Path], dict[int, list[str]], dict[str, bytes], dict[str, str]]:
    """Build deterministic 4-rank trainer payloads (``disk-delta`` shards or
    ``gpu-delta`` ``gap-zstd`` payload bundles) with zero single-node aggregation."""
    rank_dirs = [tmp_path / f"{tag}_rank_{r}" for r in range(NUM_RANKS)]
    for d in rank_dirs:
        d.mkdir(parents=True, exist_ok=True)

    rank_files: dict[int, list[str]] = {r: [] for r in range(NUM_RANKS)}
    expected_files: dict[str, bytes] = {}
    expected_sha: dict[str, str] = {}
    weight_map: dict[str, str] = {}

    for r in range(NUM_RANKS):
        if mode == "gpu-delta":
            fname = f"gpu_delta_rank{r:02d}.gap.zstd"
        else:
            fname = f"disk_delta_rank{r:02d}.safetensors"
        # Deterministic high-entropy pseudo-random bytes per rank.
        blocks = [hashlib.sha256(f"{tag}:{mode}:{r}:{i}".encode()).digest() for i in range(shard_bytes // 32)]
        payload = b"".join(blocks)
        if len(payload) < shard_bytes:
            payload += b"\x5a" * (shard_bytes - len(payload))
        (rank_dirs[r] / fname).write_bytes(payload)
        rank_files[r].append(fname)
        expected_files[fname] = payload
        expected_sha[fname] = _sha256(payload)
        weight_map[f"model.layers.{r}.weight"] = fname

    index_name = "gpu-delta.index.json" if mode == "gpu-delta" else "model.safetensors.index.json"
    idx_payload = json.dumps(
        {"mode": mode, "ranks": NUM_RANKS, "weight_map": weight_map},
        sort_keys=True,
    ).encode("utf-8")
    (rank_dirs[0] / index_name).write_bytes(idx_payload)
    rank_files[0].append(index_name)
    expected_files[index_name] = idx_payload
    expected_sha[index_name] = _sha256(idx_payload)
    return rank_dirs, rank_files, expected_files, expected_sha


def _spin_up_4node_pool(
    tmp_path: Path,
    *,
    ca: ws.MtlsCertAuthority,
    run_id: str,
    objects: DirectoryObjectStore,
    tag: str,
    late_joiner_grace_s: float = 0.0,
    chunk_timeout_s: float = 10.0,
    stream_timeout_s: float = 15.0,
    faults_by_node: dict[str, ws.FaultInjector] | None = None,
    max_relay_corrupt: int = wf.DEFAULT_MAX_RELAY_CORRUPT,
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

    for idx in range(NUM_NODES):
        eid = f"node-{idx}"
        store = _make_store(tmp_path, f"{tag}_{eid}", objects)
        stores[eid] = store
        ident = ws.PeerIdentity(cluster_id=POOL_ZONE, node_id=eid, run_id=run_id, role=wf.ROLE_RELAY)
        tr = ws.LoopbackMtlsTransport(
            ca=ca,
            identity=ident,
            peer_endpoints=endpoints,
            faults=(faults_by_node or {}).get(eid),
        )
        node = wf.FanoutNode(
            engine_id=eid,
            pool_zone=POOL_ZONE,
            transport=tr,
            cache_dir=store.cache_dir,
            run_id=run_id,
            ring_buffer_bytes=2 * 1024 * 1024,
            ack_window=4,
            max_relay_corrupt=max_relay_corrupt,
            stream_timeout_s=stream_timeout_s,
            manifest_wait_timeout_s=stream_timeout_s,
        )
        node.start()
        tape = _Tape()
        tapes[eid] = tape
        agent = ea.EngineAgent(
            FakeEngine(token_reply=lambda p, i: [7, 7], in_place=True),
            store,
            engine_id=eid,
            incarnation=f"inc-{eid}",
            emit=tape,
            checks=_checks(),
            direct_stream=ea.AgentDirectStream(
                receiver=node,
                pool_zone=POOL_ZONE,
                fanout_endpoint=node.fanout_endpoint,
                chunk_timeout_s=chunk_timeout_s,
                stream_timeout_s=stream_timeout_s,
                late_joiner_grace_s=late_joiner_grace_s,
                incomplete_retry_base_s=0.02,
                incomplete_retry_max_s=0.05,
                incomplete_retry_timeout_s=10.0,
                poll_interval_s=0.01,
            ),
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


def _make_sharded_archive_fn(
    objects: DirectoryObjectStore,
    release_dir: str,
    rank_dirs: list[Path],
    rank_files: dict[int, list[str]],
) -> Any:
    def _upload(job: ArchiveJob) -> int:
        prefix = f"{release_dir}/{job.path}"
        total = 0
        for r, names in sorted(rank_files.items()):
            for fname in names:
                src = rank_dirs[r] / fname
                upload_file(objects, f"{prefix}/{fname}", src)
                total += src.stat().st_size
        return total

    return _upload


# ------------------------------------------------------------------ Entrypoint Wiring Tests (Tasks 3.1–3.3)


def test_run_flags_register_parallel_streams_and_late_joiner_grace() -> None:
    """Task 3.1: new direct-stream CLI/island flags exist once with expected defaults."""
    cli_flags = {f.option: f for f in run_flags.flags_for(run_flags.CLI)}
    island_flags = {f.option: f for f in run_flags.flags_for(run_flags.ISLAND)}
    for opt in ("--rl-direct-stream-parallel-streams", "--rl-direct-stream-late-joiner-grace-s"):
        assert opt in cli_flags
        assert opt in island_flags
        assert cli_flags[opt].kwargs["help"].isascii()

    launch_parser = cli.build_parser()._subparsers._group_actions[0].choices["launch"]
    parsed_cli = launch_parser.parse_args(["--model", "m", "--data", "d"])
    assert parsed_cli.rl_direct_stream_parallel_streams == 4
    assert parsed_cli.rl_direct_stream_late_joiner_grace_s == 15.0

    custom_cli = launch_parser.parse_args([
        "--model", "m", "--data", "d",
        "--rl-direct-stream-parallel-streams", "8",
        "--rl-direct-stream-late-joiner-grace-s", "22.5",
    ])
    assert custom_cli.rl_direct_stream_parallel_streams == 8
    assert custom_cli.rl_direct_stream_late_joiner_grace_s == 22.5

    island_actions = {a.option_strings[0]: a for a in island_entry.build_parser()._actions if a.option_strings}
    assert island_actions["--rl-direct-stream-parallel-streams"].default == 4
    assert island_actions["--rl-direct-stream-late-joiner-grace-s"].default == 15.0


@pytest.mark.parametrize("overrides, match", [
    ({"rl_direct_stream_parallel_streams": 8}, "require --rl-release-direct-stream"),
    ({"rl_direct_stream_late_joiner_grace_s": 0.0}, "require --rl-release-direct-stream"),
    ({"rl_direct_stream_late_joiner_grace_s": 30.0}, "require --rl-release-direct-stream"),
    ({"rl_sample_role": "both", "rl_direct_stream_parallel_streams": 8}, "--rl-sample-role trainer"),
    ({"rl_release_direct_stream": True, "rl_direct_stream_parallel_streams": 0}, "--rl-direct-stream-parallel-streams"),
    ({"rl_release_direct_stream": True, "rl_direct_stream_parallel_streams": 17}, "--rl-direct-stream-parallel-streams"),
    ({"rl_release_direct_stream": True, "rl_direct_stream_parallel_streams": -2}, "--rl-direct-stream-parallel-streams"),
    ({"rl_release_direct_stream": True, "rl_direct_stream_parallel_streams": True}, "--rl-direct-stream-parallel-streams"),
    ({"rl_release_direct_stream": True, "rl_direct_stream_late_joiner_grace_s": -1.0}, "--rl-direct-stream-late-joiner-grace-s"),
    ({"rl_release_direct_stream": True, "rl_direct_stream_late_joiner_grace_s": float("nan")}, "--rl-direct-stream-late-joiner-grace-s"),
    ({"rl_release_direct_stream": True, "rl_direct_stream_late_joiner_grace_s": float("inf")}, "--rl-direct-stream-late-joiner-grace-s"),
    ({"rl_release_direct_stream": True, "rl_direct_stream_late_joiner_grace_s": False}, "--rl-direct-stream-late-joiner-grace-s"),
])
def test_direct_stream_parallel_and_grace_flags_validate_fail_loud(
    overrides: dict[str, Any],
    match: str,
) -> None:
    """sample_roles.check_launch rejects non-default values without --rl-release-direct-stream
    and rejects out-of-range parallel_streams / late_joiner_grace_s loudly."""
    base = dict(
        rl_model_recipe="kimi_k31",
        tuning="full",
        rl_sample_role="trainer",
        rl_single_island_no_sync=True,
        rl_checkpoint_store="s3://bucket/runs/r1",
        rl_max_policy_age=12,
        rl_release_every=1,
        rl_release_delta_full_every=0,
        rl_release_inline=False,
        rl_release_skip_busy=False,
        rl_release_no_flip_baseline=False,
        rl_release_no_node_delta=False,
        rl_release_direct_stream=False,
        rl_release_store_archive="async",
        rl_release_archive_max_pending=2,
        rl_release_stream_chunk_mib=8,
        rl_release_stream_hash="sha256",
        rl_release_stream_fanout=2,
        rl_direct_stream_parallel_streams=4,
        rl_direct_stream_late_joiner_grace_s=15.0,
        rl_release_stream_wan_mbps=None,
        rl_release_stream_lan_mbps=None,
        rl_buffer_shards=["r1-0"],
        rl_placement="colocated",
        rl_sync_preset="strict-avg",
    )
    with pytest.raises(ValueError, match=match):
        sr.check_launch(SimpleNamespace(**{**base, **overrides}))


def test_direct_stream_parallel_and_grace_sampler_reset_forwarding_and_wiring_fail_loud(tmp_path: Path) -> None:
    """Sampler islands reset parallel_streams & late_joiner_grace_s to defaults; island_flags
    forwards only non-default values when enabled; build_direct_stream_wiring fails loud on bad bounds."""
    pair_args = SimpleNamespace(
        rl_model_recipe="kimi_k31",
        tuning="full",
        rl_sample_role="both",
        rl_island_sample_role=["0:sampler", "1:trainer"],
        total_steps=10,
        rl_single_island_no_sync=True,
        rl_checkpoint_store="s3://bucket/runs/r1",
        rl_max_policy_age=12,
        rl_release_every=1,
        rl_release_delta_full_every=0,
        rl_release_inline=False,
        rl_release_skip_busy=False,
        rl_release_no_flip_baseline=False,
        rl_release_no_node_delta=False,
        rl_release_direct_stream=True,
        rl_release_store_archive="async",
        rl_release_archive_max_pending=2,
        rl_release_stream_chunk_mib=8,
        rl_release_stream_hash="sha256",
        rl_release_stream_fanout=2,
        rl_direct_stream_parallel_streams=8,
        rl_direct_stream_late_joiner_grace_s=25.0,
        rl_release_stream_wan_mbps=None,
        rl_release_stream_lan_mbps=None,
        rl_placement="colocated",
        rl_sync_preset="strict-avg",
    )
    sampler = sr.island_args(pair_args, 0, 2)
    trainer = sr.island_args(pair_args, 1, 2)
    assert sampler.rl_direct_stream_parallel_streams == 4
    assert sampler.rl_direct_stream_late_joiner_grace_s == 15.0
    assert "--rl-direct-stream-parallel-streams" not in sr.island_flags(sampler)
    assert "--rl-direct-stream-late-joiner-grace-s" not in sr.island_flags(sampler)

    trainer_flags = sr.island_flags(trainer)
    assert "--rl-direct-stream-parallel-streams 8" in trainer_flags
    assert "--rl-direct-stream-late-joiner-grace-s 25.0" in trainer_flags

    # Defaults emit nothing extra even when --rl-release-direct-stream is enabled.
    trainer_defaults = copy.copy(trainer)
    trainer_defaults.rl_direct_stream_parallel_streams = 4
    trainer_defaults.rl_direct_stream_late_joiner_grace_s = 15.0
    default_flags = sr.island_flags(trainer_defaults)
    assert "--rl-direct-stream-parallel-streams" not in default_flags
    assert "--rl-direct-stream-late-joiner-grace-s" not in default_flags

    # build_direct_stream_wiring must fail loud (no silent clamping!).
    cfg = sr.SampleBufferConfig(role="trainer", store=str(tmp_path / "st"), release_direct_stream=True)
    releases = PolicyReleaseStore(CheckpointStore(tmp_path / "st"))
    for bad_kw in (
        {"rl_direct_stream_parallel_streams": 0},
        {"rl_direct_stream_parallel_streams": 99},
        {"rl_direct_stream_parallel_streams": True},
        {"rl_direct_stream_late_joiner_grace_s": -5.0},
        {"rl_direct_stream_late_joiner_grace_s": float("nan")},
        {"rl_direct_stream_late_joiner_grace_s": False},
    ):
        with pytest.raises(ValueError):
            si.build_direct_stream_wiring(
                cfg,
                miles_args=SimpleNamespace(**bad_kw),
                releases=releases,
                emit=lambda *_a, **_k: None,
                staging=tmp_path / "stg",
                chain=None,
                by_node=False,
                environ={},
            )


def test_entrypoint_1_sampler_island_wire_policy_releases_default_off_and_opt_in(tmp_path: Path) -> None:
    """Task 3.1: wire_policy_releases wires FabricWeightStreamTransport + DirectStreamSender +
    AsyncArchiveQueue in both upstream hook and legacy modes while keeping default-off untouched."""
    # 1. Default-off path: zero direct_stream, zero archive_queue, zero new events.
    events_off: list[tuple[str, dict[str, Any]]] = []
    driver_off = SimpleNamespace(
        publisher=SimpleNamespace(publish=lambda s, **kw: {"ok": True}),
        emit=lambda ev, **fields: events_off.append((ev, fields)),
        rollout=SimpleNamespace(_in_executor=lambda fn, *a: fn(None, *a)),
    )
    args_off = SimpleNamespace(
        yeto_rl_sample_buffer=sr.SampleBufferConfig(
            role="trainer",
            store=str(tmp_path / "store_off"),
            release_direct_stream=False,
        )
    )
    runner = SimpleNamespace(run=lambda v: v)
    actor = SimpleNamespace(run_plugin=lambda fn, kw: [{"writers": "all"}])
    pub_off = si.wire_policy_releases(
        driver_off,
        miles_args=args_off,
        actor_model=actor,
        runner=runner,
        environ={si.STAGING_ENV: str(tmp_path / "staging_off")},
    )
    assert pub_off is not None
    assert pub_off.direct_stream is None
    assert pub_off.archive_queue is None
    assert not hasattr(driver_off, "direct_stream_publisher")
    assert not any(ev == si.DIRECT_STREAM_WIRED_EVENT for ev, _ in events_off)

    # 2. Opt-in staged / legacy by-node mode: non-null transport, sender, and AsyncArchiveQueue.
    events_on: list[tuple[str, dict[str, Any]]] = []
    driver_on = SimpleNamespace(
        publisher=SimpleNamespace(publish=lambda s, **kw: {"ok": True}),
        emit=lambda ev, **fields: events_on.append((ev, fields)),
        rollout=SimpleNamespace(_in_executor=lambda fn, *a: fn(None, *a)),
    )
    args_on = SimpleNamespace(
        yeto_rl_sample_buffer=sr.SampleBufferConfig(
            role="trainer",
            store=str(tmp_path / "store_on"),
            release_direct_stream=True,
            release_store_archive="async",
            release_archive_max_pending=3,
            release_stream_chunk_mib=4,
            release_stream_hash="sha256",
            release_stream_fanout=2,
        ),
        rl_direct_stream_parallel_streams=6,
        rl_direct_stream_late_joiner_grace_s=15.0,
    )
    pub_on = si.wire_policy_releases(
        driver_on,
        miles_args=args_on,
        actor_model=actor,
        runner=runner,
        environ={
            si.STAGING_ENV: str(tmp_path / "staging_on"),
            "YETO_FABRIC_RUN_ID": "run-wire-test",
            "YETO_FABRIC_ZONE_SEEDS_JSON": json.dumps({POOL_ZONE: ["node-0"]}),
        },
    )
    try:
        assert pub_on is not None
        assert isinstance(pub_on.direct_stream, si.FabricDirectStreamPublisher)
        assert isinstance(pub_on.direct_stream.transport, wsf.FabricWeightStreamTransport)
        assert isinstance(pub_on.direct_stream.sender, ws.DirectStreamSender)
        assert isinstance(pub_on.archive_queue, AsyncArchiveQueue)
        assert pub_on.direct_stream.archive_queue is pub_on.archive_queue
        assert pub_on.direct_stream.parallel_streams == 6
        assert pub_on.direct_stream.transport.max_parallel_streams == 6
        assert pub_on.direct_stream.sender.max_parallel_streams == 6
        assert pub_on.direct_stream.late_joiner_grace_s == 15.0
        assert pub_on.direct_stream.mode == "staged"
        assert pub_on.direct_stream.resolve_zone_seeds() == {POOL_ZONE: ("node-0",)}
        wired_evs = [f for ev, f in events_on if ev == si.DIRECT_STREAM_WIRED_EVENT]
        assert len(wired_evs) == 1
        assert wired_evs[0]["parallel_streams"] == 6
        assert wired_evs[0]["late_joiner_grace_s"] == 15.0
    finally:
        if pub_on is not None and pub_on.archive_queue is not None:
            pub_on.archive_queue.close(drain=False, timeout_s=5.0)
        if pub_on is not None and pub_on.direct_stream is not None:
            pub_on.direct_stream.close()

    # 3. Opt-in upstream hook mode (--custom-update-weight-post-write-path):
    # exports fabric env to trainer rank actors, configures plugin, and performs manifest-only push (no double push!).
    events_hook: list[tuple[str, dict[str, Any]]] = []
    rank_plugin_calls: list[tuple[str, dict[str, Any]]] = []
    driver_hook = SimpleNamespace(
        publisher=SimpleNamespace(publish=lambda s, **kw: {"ok": True}),
        emit=lambda ev, **fields: events_hook.append((ev, fields)),
        rollout=SimpleNamespace(_in_executor=lambda fn, *a: fn(None, *a)),
    )
    args_hook = SimpleNamespace(
        custom_update_weight_post_write_path="yeto_miles_plugins.fabric_delta_hooks:post_write_fabric_push",
        yeto_rl_sample_buffer=sr.SampleBufferConfig(
            role="trainer",
            store=str(tmp_path / "store_hook"),
            release_direct_stream=True,
            release_store_archive="async",
        ),
        rl_direct_stream_parallel_streams=4,
    )
    hook_actor = SimpleNamespace(
        run_plugin=lambda fn, kw: rank_plugin_calls.append((fn, dict(kw))) or [{"writers": "all"}]
    )
    pub_hook = si.wire_policy_releases(
        driver_hook,
        miles_args=args_hook,
        actor_model=hook_actor,
        runner=runner,
        environ={
            si.STAGING_ENV: str(tmp_path / "staging_hook"),
            "YETO_FABRIC_RUN_ID": "run-hook-test",
            "YETO_FABRIC_BRIDGE_TCP": "127.0.0.1:9444",
            "YETO_FABRIC_ZONE_SEEDS_JSON": json.dumps({POOL_ZONE: ["node-0"]}),
        },
    )
    try:
        assert pub_hook is not None
        assert isinstance(pub_hook.direct_stream, si.FabricDirectStreamPublisher)
        assert pub_hook.direct_stream.upstream_hook_mode is True
        assert pub_hook.direct_stream.mode == "upstream_hook"
        assert isinstance(pub_hook.archive_queue, AsyncArchiveQueue)
        wired_hook_evs = [f for ev, f in events_hook if ev == si.DIRECT_STREAM_WIRED_EVENT]
        assert wired_hook_evs and wired_hook_evs[0]["upstream_hook_mode"] is True

        # H2: rank actors received the fabric env vars so post-write hooks can lazy-bootstrap in rank processes.
        assert any(fn == si.EXPORT_RANK_DIRECT_STREAM_ENV for fn, _ in rank_plugin_calls)
        assert not [f for ev, f in events_hook if ev == si.DIRECT_STREAM_RANK_ENV_UNEXPORTED_EVENT]
        exported_env = dict(pub_hook.direct_stream.upstream_hook_env)
        assert exported_env["YETO_FABRIC_RUN_ID"] == "run-hook-test"
        assert exported_env["YETO_FABRIC_BRIDGE_TCP"] == "127.0.0.1:9444"
        assert json.loads(exported_env["YETO_FABRIC_ZONE_SEEDS_JSON"]) == {POOL_ZONE: ["node-0"]}
        assert exported_env["YETO_FABRIC_MAX_PARALLEL_STREAMS"] == "4"
        assert args_hook.custom_update_weight_post_write_config["run_id"] == "run-hook-test"

        # H2: upstream hook mode MUST NOT double-push staged weight files over WAN (manifest-only commit!).
        spy_calls: list[dict[str, Any]] = []

        def _spy_push_release(**kwargs: Any) -> ws.SenderStats:
            spy_calls.append(dict(kwargs))
            return ws.SenderStats()

        pub_hook.direct_stream.sender.push_release = _spy_push_release  # type: ignore[method-assign]
        staged_dir = tmp_path / "hook_staged_v1"
        staged_dir.mkdir()
        (staged_dir / "model-00001.safetensors").write_bytes(b"Z" * 4096)
        sess = pub_hook.direct_stream.prepare(
            seq=1, version=1, path="r1-v1", policy_hash="h-hook-1", staged=staged_dir
        )
        node_upload = sess.push(1, "r1-v1", staged_dir, encode=None, delta_base=None, digest_full=False)
        assert node_upload.files == {"model-00001.safetensors": 4096}
        assert spy_calls == [], "upstream_hook_mode must NOT double-push weight files during push()"

        rec = PolicyRelease(seq=1, version=1, policy_hash="h-hook-1", path="r1-v1", files=node_upload.files)
        meta = sess.commit_manifest(rec)
        assert len(spy_calls) == 1
        assert spy_calls[0]["files"] == ()
        assert spy_calls[0]["manifest_record"]["path"] == "r1-v1"
        assert spy_calls[0]["peer_id"] == "node-0"
        assert meta["direct_ready_nodes"] == 1
    finally:
        if pub_hook is not None and pub_hook.archive_queue is not None:
            pub_hook.archive_queue.close(drain=False, timeout_s=5.0)
        if pub_hook is not None and pub_hook.direct_stream is not None:
            pub_hook.direct_stream.close()


def test_entrypoint_1_upstream_hook_plugin_error_fails_loud_for_yeto_and_warns_for_custom(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """H3: broken/missing yeto plugin fails loud when custom_update_weight_post_write_path names
    the yeto hook, and emits rl_policy_direct_stream_plugin_unavailable warning for non-yeto hooks."""
    cfg = sr.SampleBufferConfig(
        role="trainer",
        store=str(tmp_path / "store_h3"),
        release_direct_stream=True,
        release_store_archive="off",
    )
    releases = PolicyReleaseStore(CheckpointStore(tmp_path / "store_h3"))

    def _boom() -> Any:
        raise ModuleNotFoundError("No module named 'yeto_miles_plugins'")

    monkeypatch.setattr(si, "_import_fabric_delta_hooks", _boom)

    # 1. Yeto hook path named explicitly -> MUST fail loud!
    with pytest.raises(si.SampleBufferRolloutError, match="failed to configure upstream direct-stream hook"):
        si.build_direct_stream_wiring(
            cfg,
            miles_args=SimpleNamespace(
                custom_update_weight_post_write_path="yeto_miles_plugins.fabric_delta_hooks:post_write_fabric_push",
            ),
            releases=releases,
            emit=lambda *_a, **_k: None,
            staging=tmp_path / "stg_yeto",
            chain=None,
            by_node=False,
            environ={"YETO_FABRIC_RUN_ID": "run-h3-yeto"},
        )

    # 2. Custom non-yeto hook path -> emits explicit warning event instead of swallowing silently.
    warn_events: list[tuple[str, dict[str, Any]]] = []
    ds_custom, q_custom = si.build_direct_stream_wiring(
        cfg,
        miles_args=SimpleNamespace(
            custom_update_weight_post_write_path="custom_org.hooks:post_write",
        ),
        releases=releases,
        emit=lambda ev, **fields: warn_events.append((ev, fields)),
        staging=tmp_path / "stg_custom",
        chain=None,
        by_node=False,
        environ={"YETO_FABRIC_RUN_ID": "run-h3-custom"},
    )
    try:
        unavail = [f for ev, f in warn_events if ev == si.DIRECT_STREAM_PLUGIN_UNAVAILABLE_EVENT]
        assert len(unavail) == 1
        assert unavail[0]["hook_path"] == "custom_org.hooks:post_write"
        assert "ModuleNotFoundError" in unavail[0]["error"]
    finally:
        if q_custom is not None:
            q_custom.close(drain=False, timeout_s=5.0)
        if ds_custom is not None:
            ds_custom.close()


def test_entrypoint_1_upstream_hook_warns_when_actor_lacks_run_plugin(tmp_path: Path) -> None:
    """Upstream radixark/miles actor_model without run_plugin emits an explicit
    rl_policy_direct_stream_rank_env_unexported warning listing the unexported env keys."""
    events: list[tuple[str, dict[str, Any]]] = []
    driver = SimpleNamespace(
        publisher=SimpleNamespace(publish=lambda s, **kw: {"ok": True}),
        emit=lambda ev, **fields: events.append((ev, fields)),
        rollout=SimpleNamespace(_in_executor=lambda fn, *a: fn(None, *a)),
    )
    args = SimpleNamespace(
        custom_update_weight_post_write_path="yeto_miles_plugins.fabric_delta_hooks:post_write_fabric_push",
        yeto_rl_sample_buffer=sr.SampleBufferConfig(
            role="trainer",
            store=str(tmp_path / "store_no_run_plugin"),
            release_direct_stream=True,
            release_store_archive="off",
        ),
        rl_direct_stream_parallel_streams=4,
    )
    upstream_actor_without_run_plugin = SimpleNamespace()
    runner = SimpleNamespace(run=lambda x: x)
    pub = si.wire_policy_releases(
        driver,
        miles_args=args,
        actor_model=upstream_actor_without_run_plugin,
        runner=runner,
        environ={
            si.STAGING_ENV: str(tmp_path / "staging_no_run_plugin"),
            "YETO_FABRIC_RUN_ID": "run-upstream-no-plugin",
            "YETO_FABRIC_BRIDGE_TCP": "127.0.0.1:9444",
            "YETO_FABRIC_ZONE_SEEDS_JSON": json.dumps({POOL_ZONE: ["node-0"]}),
        },
    )
    try:
        assert pub is not None
        assert isinstance(pub.direct_stream, si.FabricDirectStreamPublisher)
        unexported = [f for ev, f in events if ev == si.DIRECT_STREAM_RANK_ENV_UNEXPORTED_EVENT]
        assert len(unexported) == 1
        assert unexported[0]["reason"] == "run_plugin_missing"
        assert set(unexported[0]["env_keys"]) >= {
            "YETO_FABRIC_RUN_ID",
            "YETO_FABRIC_BRIDGE_TCP",
            "YETO_FABRIC_ZONE_SEEDS_JSON",
            "YETO_FABRIC_MAX_PARALLEL_STREAMS",
        }
        assert "YETO_FABRIC_*" in unexported[0]["hint"]
    finally:
        if pub is not None and pub.archive_queue is not None:
            pub.archive_queue.close(drain=False, timeout_s=5.0)
        if pub is not None and pub.direct_stream is not None:
            pub.direct_stream.close()


def test_entrypoint_2_engine_agent_entry_binds_live_loopback_and_uds_fanout_receiver(tmp_path: Path) -> None:
    """Task 3.2: build_agent instantiates a real live StreamListener + FanoutNode (never receiver=None)
    on both loopback TCP and 0600 Unix Domain Socket, defaulting WAN late_joiner_grace_s to 15.0."""
    secret_file = tmp_path / "agent.secret"
    secret_file.write_text("top-secret", encoding="utf-8")
    store_dir = tmp_path / "store"
    store_dir.mkdir()
    releases = PolicyReleaseStore(CheckpointStore(store_dir), cache_dir=tmp_path / "cache_tcp")

    # 1. Loopback TCP live bind + default WAN late_joiner_grace_s = 15.0
    spec_tcp = {
        "engine_agent": {
            "engine_id": "e-live-tcp",
            "port": 0,
            "secret": {"path": str(secret_file)},
            "direct_stream": {
                "enabled": True,
                "pool_zone": POOL_ZONE,
                "run_id": "run-live-tcp",
            },
        },
        "engine": {"adapter": "fake"},
        "store": str(store_dir),
        "event_tape": str(tmp_path / "tape_tcp.jsonl"),
    }
    tape_tcp = _Tape()
    agent_tcp = agent_entry.build_agent(
        spec_tcp,
        environ={},
        incarnation="inc-tcp",
        emit=tape_tcp,
        engine=FakeEngine(token_reply=lambda p, i: [7, 7], in_place=True),
        releases=releases,
    )
    try:
        assert agent_tcp.direct_stream is not None
        assert isinstance(agent_tcp.direct_stream.receiver, wf.FanoutNode)
        assert agent_tcp.direct_stream.receiver._listener is not None
        assert agent_tcp.direct_stream.receiver.address.startswith("127.0.0.1:")
        assert agent_tcp.direct_stream.fanout_endpoint.startswith("mtls://127.0.0.1:")
        assert agent_tcp.direct_stream.late_joiner_grace_s == 15.0
        assert agent_tcp.direct_stream.receiver.late_joiner_grace_s == 15.0
        assert agent_tcp.direct_stream.close_on_stop is True
        listen_evs = tape_tcp.events(agent_entry.DIRECT_STREAM_LISTENING_EVENT)
        assert len(listen_evs) == 1
        assert listen_evs[0]["late_joiner_grace_s"] == 15.0
        assert listen_evs[0]["listen_address"].startswith("127.0.0.1:")

        # Applying a direct_stream_hint via HTTP route updates FanoutNode topology cleanly.
        ztopo = wf.build_zone_topology(
            POOL_ZONE,
            [
                wf.FanoutMember("e-live-tcp", POOL_ZONE, agent_tcp.direct_stream.fanout_endpoint),
                wf.FanoutMember("e-peer-1", POOL_ZONE, "mtls://127.0.0.1:49991"),
            ],
            fanout=2,
            preferred_seed="e-live-tcp",
        )
        hint = sh.build_direct_stream_hint(ztopo, "e-live-tcp", late_joiner_grace_s=15.0)
        rel = PolicyRelease(seq=7, version=7, policy_hash="h-7", path="r7-v7")
        agent_entry._apply_direct_stream_hint_topology(agent_tcp, asdict(rel), hint)
        rk = ws.ReleaseKey(seq=7, version=7, path="r7-v7", policy_hash="h-7")
        assert rk in agent_tcp.direct_stream.receiver._topologies
        assert agent_tcp.direct_stream.receiver._topologies[rk].primary_seed == "e-live-tcp"
    finally:
        agent_tcp.stop()

    # 2. 0600 Unix Domain Socket bind + explicit late_joiner_grace_s = 0.0 override (LAN/tests).
    with tempfile.TemporaryDirectory(prefix="yws-", dir="/tmp") as uds_dir:
        uds_path = Path(uds_dir) / "recv.sock"
        spec_uds = copy.deepcopy(spec_tcp)
        spec_uds["engine_agent"]["engine_id"] = "e-live-uds"
        spec_uds["engine_agent"]["direct_stream"]["late_joiner_grace_s"] = 0.0
        tape_uds = _Tape()
        agent_uds = agent_entry.build_agent(
            spec_uds,
            environ={"YETO_FABRIC_LISTEN_UNIX": str(uds_path)},
            incarnation="inc-uds",
            emit=tape_uds,
            engine=FakeEngine(token_reply=lambda p, i: [7, 7], in_place=True),
            releases=PolicyReleaseStore(CheckpointStore(store_dir), cache_dir=tmp_path / "cache_uds"),
        )
        try:
            assert agent_uds.direct_stream is not None
            assert isinstance(agent_uds.direct_stream.receiver, wf.FanoutNode)
            assert agent_uds.direct_stream.receiver.address == f"unix://{uds_path}"
            assert stat.S_IMODE(os.stat(uds_path).st_mode) == 0o600
            assert agent_uds.direct_stream.late_joiner_grace_s == 0.0
            assert agent_uds.direct_stream.receiver.late_joiner_grace_s == 0.0
        finally:
            agent_uds.stop()
        assert not uds_path.exists()


def test_entrypoint_3_4_sampler_entry_session_host_and_host_loader_seed_failover_telemetry(
    tmp_path: Path,
) -> None:
    """Tasks 3.2 & 3.3: engine_sampler_entry propagates direct_stream_enabled & pool_zone into
    AgentResolvingReleases; session_host & host_loader populate direct_stream_hint, perform
    bitmap-ranked Seed re-election on Seed loss/stall, and emit direct_hit_rate, wan_bytes,
    fanout_bytes, and fallback_reason."""
    # 1. Verify build_host_releases propagates direct_stream_enabled, pool_zone, and WAN grace.
    host_off = sh.SessionHostSpec(
        host="setup", docker_host="unix:///var/run/docker.sock",
        proxy_host="127.0.0.1", proxy_port=18080, tokenizer="/tok",
        static=(), pool=None, agent_secret=("env", "K"),
        wait_limit_s=60.0, health_failures=3, prefetch_quorum_s=30.0,
        direct_stream=None,
    )
    dummy_pool = hl.HostEnginePool({"e0": FakeEngine(in_place=True)}, threaded=False)
    rel_off = sampler_entry.build_host_releases(object(), dummy_pool, host_off)
    assert rel_off.direct_stream_enabled is False
    assert rel_off.pool_zone is None

    static_entries = (
        sh.EngineEntry("e0", "http://127.0.0.1:31000", "http://127.0.0.1:32000",
                       pool_zone=POOL_ZONE, fanout_endpoint="mtls://127.0.0.1:41000"),
        sh.EngineEntry("e1", "http://127.0.0.1:31001", "http://127.0.0.1:32001",
                       pool_zone=POOL_ZONE, fanout_endpoint="mtls://127.0.0.1:41001"),
        sh.EngineEntry("e2", "http://127.0.0.1:31002", "http://127.0.0.1:32002",
                       pool_zone=POOL_ZONE, fanout_endpoint="mtls://127.0.0.1:41002"),
    )
    ds_cfg = agent_entry.DirectStreamSettings(
        enabled=True,
        pool_zone=POOL_ZONE,
        chunk_timeout_s=5.0,
        max_seed_reelections=2,
        max_buffer_mib=256,
    )
    host_on = sh.SessionHostSpec(
        host="setup", docker_host="unix:///var/run/docker.sock",
        proxy_host="127.0.0.1", proxy_port=18080, tokenizer="/tok",
        static=static_entries, pool=None, agent_secret=("env", "K"),
        wait_limit_s=60.0, health_failures=3, prefetch_quorum_s=30.0,
        direct_stream=ds_cfg,
    )

    # Scripted pool where e0 is primary Seed and stalls/dies while e2 holds 75% verified chunks
    # and e1 holds 25% verified chunks -> bitmap-ranked re-election MUST pick e2!
    class _Clock:
        def __init__(self) -> None:
            self.now = 0.0

        def __call__(self) -> float:
            return self.now

        def sleep(self, dt: float) -> None:
            self.now += dt

    clock = _Clock()
    hints_seen: dict[str, list[dict[str, Any]]] = {"e0": [], "e1": [], "e2": []}

    class _ScriptedEngine(FakeEngine):
        pool_member = True
        reloads_in_place = True

        def __init__(self, eid: str, ratio: float, verified: int) -> None:
            super().__init__(token_reply=lambda p, i: [7, 7], in_place=True)
            self.eid = eid
            self.ratio = ratio
            self.verified = verified
            self.done = False
            self.failed = False
            self.delivery_src = ea.DELIVERY_P2P_FANOUT

        def agent_state(self, fresh: bool = False) -> dict[str, Any]:
            return {
                "base_fingerprint": "fp",
                "checked": True,
                "direct_stream": {
                    "enabled": True,
                    "pool_zone": POOL_ZONE,
                    "fanout_endpoint": f"mtls://127.0.0.1:{41000 + int(self.eid[-1])}",
                },
            }

        def agent_stream_status(self, seq: int) -> dict[str, Any]:
            if self.failed:
                return {"enabled": True, "seq": seq, "state": "failed", "fallback_reason": "seed_lost"}
            return {
                "enabled": True,
                "seq": seq,
                "state": "ready" if self.done else "receiving",
                "on_disk": self.done,
                "verified_chunks": self.verified,
                "total_chunks": 100,
                "completion_ratio": 1.0 if self.done else self.ratio,
            }

        def agent_call(self, method: str, path: str, body: Any = None) -> tuple[int, Any]:
            if path == "/agent/prefetch":
                hint = (body or {}).get("direct_stream_hint")
                if isinstance(hint, dict):
                    hints_seen[self.eid].append(dict(hint))
                    # Once re-elected to e2, both e1 and e2 finish cleanly!
                    if hint.get("reelection_attempt", 0) >= 1:
                        self.done = True
                        self.delivery_src = (
                            ea.DELIVERY_DIRECT_WAN if self.eid == hint.get("primary_seed") else ea.DELIVERY_P2P_FANOUT
                        )
                return 202, self._ready(int(body["record"]["seq"]))
            if path.startswith("/agent/ready"):
                return 200, self._ready(int(path.rsplit("=", 1)[1]))
            return 200, {}

        def _ready(self, seq: int) -> dict[str, Any]:
            if self.failed:
                return {"seq": seq, "on_disk": False, "downloading": False, "error_kind": "download", "error": "seed dead"}
            if self.done:
                wan = 100_000 if self.delivery_src == ea.DELIVERY_DIRECT_WAN else 0
                p2p = 100_000 if self.delivery_src == ea.DELIVERY_P2P_FANOUT else 0
                return {
                    "seq": seq,
                    "on_disk": True,
                    "downloading": False,
                    "error_kind": None,
                    "delivery_source": self.delivery_src,
                    "fallback_reason": None,
                    "wan_bytes": wan,
                    "p2p_bytes": p2p,
                    "store_bytes": 0,
                    "effective_mbps": 500.0,
                    "chunks_resumed": 75 if self.eid == "e2" else 0,
                }
            return {"seq": seq, "on_disk": False, "downloading": True, "error_kind": None}

    e0 = _ScriptedEngine("e0", ratio=0.40, verified=40)
    e1 = _ScriptedEngine("e1", ratio=0.25, verified=25)
    e2 = _ScriptedEngine("e2", ratio=0.75, verified=75)
    pool = hl.HostEnginePool({"e0": e0, "e1": e1, "e2": e2}, clock=clock, sleep=clock.sleep, threaded=False)
    pool.start(None, 0)

    # e0 fails immediately after initial prefetch is dispatched (simulating Seed loss).
    orig_e0_call = e0.agent_call

    def _e0_fail_after_first(method: str, path: str, body: Any = None) -> tuple[int, Any]:
        res = orig_e0_call(method, path, body)
        if path == "/agent/prefetch":
            e0.failed = True
        return res

    e0.agent_call = _e0_fail_after_first  # type: ignore[method-assign]

    tape = _Tape()
    resolving = sampler_entry.build_host_releases(
        SimpleNamespace(latest=lambda: None, records=lambda: []),
        pool,
        host_on,
        emit=tape,
        environ={},
    )
    resolving.clock = clock
    resolving.sleep = clock.sleep
    assert resolving.direct_stream_enabled is True
    assert resolving.pool_zone == POOL_ZONE
    assert resolving.late_joiner_grace_s == 15.0

    rel = PolicyRelease(seq=1, version=1, policy_hash="h1", path="r1-v1")
    fetched = resolving.resolve(rel)
    assert set(fetched.engines) == {"e1", "e2"}

    # Initial hint populated pool_zone & primary_seed="e0"; second hint re-elected "e2" (75% > 25%)!
    assert hints_seen["e0"][0]["pool_zone"] == POOL_ZONE
    assert hints_seen["e0"][0]["primary_seed"] == "e0"
    assert hints_seen["e2"][0]["primary_seed"] == "e0"
    assert hints_seen["e2"][-1]["primary_seed"] == "e2"
    assert hints_seen["e2"][-1]["reelection_attempt"] == 1
    assert hints_seen["e1"][-1]["primary_seed"] == "e2"
    assert hints_seen["e1"][-1]["parent"] == "e2"

    reelect_evs = tape.events(hl.SEED_REELECTED_EVENT)
    assert len(reelect_evs) == 1
    assert reelect_evs[0]["old_seed_id"] == "e0"
    assert reelect_evs[0]["new_seed_id"] == "e2"
    assert reelect_evs[0]["candidate_ratios"] == {"e1": 0.25, "e2": 0.75}

    prefetch_ev = tape.events(hl.PREFETCH_EVENT)[-1]
    assert prefetch_ev["direct_hit_rate"] == 1.0
    assert prefetch_ev["wan_bytes"] == 100_000
    assert prefetch_ev["fanout_bytes"] == 100_000
    assert prefetch_ev["p2p_bytes"] == 100_000
    assert prefetch_ev["fallback_reason"] is None
    assert prefetch_ev["elected_seeds"] == {POOL_ZONE: ["e2"]}


def test_entrypoint_5_weight_archive_disk_quota_backpressure_and_telemetry_hooks(tmp_path: Path) -> None:
    """Task 3.1/3.3: AsyncArchiveQueue enforces max_disk_bytes + max_pending backpressure
    guardrails and dispatches structured telemetry hooks."""
    objects = _GatedR2Store(tmp_path / "arch_objects")
    snap_root = tmp_path / "arch_snaps"
    r1_gate = threading.Event()
    r1_started = threading.Event()
    telemetry_events: list[dict[str, Any]] = []

    orig_wf = objects.write_file

    def _hold_r1(key: str, source: str | Path) -> None:
        if "/r1-v1/" in key:
            r1_started.set()
            r1_gate.wait(timeout=10.0)
        orig_wf(key, source)

    objects.write_file = _hold_r1  # type: ignore[method-assign]

    d1, d2, d3 = tmp_path / "d1", tmp_path / "d2", tmp_path / "d3"
    for d, ch in ((d1, b"1"), (d2, b"2"), (d3, b"3")):
        d.mkdir()
        (d / "model.safetensors").write_bytes(ch * 10_000)

    r1 = PolicyRelease(seq=1, version=1, policy_hash="h1", path="r1-v1", released_at=1.0)
    r2 = PolicyRelease(seq=2, version=2, policy_hash="h2", path="r2-v2", released_at=2.0)
    r3 = PolicyRelease(seq=3, version=3, policy_hash="h3", path="r3-v3", released_at=3.0)

    with AsyncArchiveQueue(
        objects,
        mode=ArchiveMode.ASYNC,
        snapshot_root=snap_root,
        max_pending=3,
        max_disk_bytes=22_000,  # fits at most 2 x 10 KB snapshots at a time
        backpressure=BackpressurePolicy.SKIP_BUSY,
        on_telemetry=telemetry_events.append,
    ) as q:
        j1 = q.enqueue(r1, d1)
        assert r1_started.wait(timeout=5.0)
        j2 = q.enqueue(r2, d2)
        assert q.pending_bytes == 20_000

        # Enqueueing r3 pushes total pending_bytes to 30_000 > 22_000 -> evicts r2 with disk_quota_exceeded!
        j3 = q.enqueue(
            r3,
            d3,
            telemetry={"direct_hit_rate": 1.0, "wan_bytes": 10_000, "fanout_bytes": 30_000, "fallback_reason": None},
        )
        assert j2.state == ArchiveState.SKIPPED
        assert j2.skip_reason == "disk_quota_exceeded"
        assert j3.state == ArchiveState.PENDING
        assert q.metrics().disk_quota_events >= 1

        q.record_transfer_telemetry(
            seq=3,
            version=3,
            direct_hit_rate=1.0,
            wan_bytes=10_000,
            fanout_bytes=30_000,
            fallback_reason=None,
        )
        r1_gate.set()
        assert q.wait_idle(timeout_s=10.0)
        snap = q.telemetry_snapshot()

    assert j1.state == ArchiveState.ARCHIVED
    assert j3.state == ArchiveState.ARCHIVED
    assert snap["wan_bytes"] == 10_000
    assert snap["fanout_bytes"] == 30_000
    assert snap["direct_hit_rate"] == 1.0
    assert snap["disk_quota_events"] >= 1
    assert any(ev.get("wan_bytes") == 10_000 and ev.get("fanout_bytes") == 30_000 for ev in telemetry_events)


# ------------------------------------------------------------------ E2E Loopback mTLS & Fault-Injection Suite (Task 4.1)


@pytest.mark.parametrize("delta_mode", ["disk-delta", "gpu-delta"])
def test_e2e_4rank_trainer_to_1x_wan_seed_to_4node_mtls_fanout_happy_path(
    tmp_path: Path,
    delta_mode: str,
) -> None:
    """Task 4.1 baseline: 4-rank trainer disk-delta / gpu-delta push -> 1x WAN Seed ->
    4-node in-pool mTLS fanout + non-blocking async R2 archive -> 0 dropped releases, 100% integrity."""
    run_id = f"e2e-happy-{delta_mode}"
    chunk_bytes = 32 * 1024
    rank_dirs, rank_files, expected_files, expected_sha = _build_4rank_delta_payloads(
        tmp_path, tag=f"happy_{delta_mode}", mode=delta_mode, shard_bytes=96 * 1024
    )
    total_bytes = sum(len(v) for v in expected_files.values())
    rk = ws.ReleaseKey(seq=1, version=1, path="r1-v1", policy_hash=f"hash-{delta_mode}-v1")

    objects = _GatedR2Store(tmp_path / f"r2_{delta_mode}")
    trainer_store = PolicyReleaseStore(_ObjectBackedStore(objects), cache_dir=tmp_path / f"tr_cache_{delta_mode}")

    with ws.MtlsCertAuthority() as ca:
        endpoints, nodes, agents, stores, _tapes, members = _spin_up_4node_pool(
            tmp_path, ca=ca, run_id=run_id, objects=objects, tag=f"happy_{delta_mode}"
        )
        trainer_transports = [
            ws.LoopbackMtlsTransport(
                ca=ca,
                identity=ws.PeerIdentity("trainer", f"rank-{r}", run_id, "trainer"),
                peer_endpoints=endpoints,
            )
            for r in range(NUM_RANKS)
        ]
        archive_queue: AsyncArchiveQueue | None = None
        try:
            ztopo = wf.build_zone_topology(POOL_ZONE, members, fanout=FANOUT_DEGREE, seeds_per_zone=1)
            seed_id = ztopo.primary_seed
            assert seed_id == "node-0"
            for node in nodes.values():
                node.set_topology(rk, ztopo)

            # 4 trainer ranks push independently in parallel to the single elected WAN Seed (no aggregation).
            seed_service = ws.service_route(run_id, seed_id)
            errors: list[BaseException] = []

            def _push_rank(r: int) -> None:
                try:
                    sender = ws.DirectStreamSender(
                        trainer_transports[r],
                        sender_node_id=f"rank-{r}",
                        chunk_bytes=chunk_bytes,
                        ack_window=4,
                        max_parallel_streams=4,
                    )
                    specs = [
                        ws.SendFileSpec(file_name=fname, local_path=rank_dirs[r] / fname)
                        for fname in rank_files[r]
                    ]
                    sender.push_release(
                        peer_id=seed_id,
                        service=seed_service,
                        run_id=run_id,
                        release_key=rk,
                        files=specs,
                        manifest_record=None,
                        total_senders=NUM_RANKS,
                    )
                except BaseException as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=_push_rank, args=(r,)) for r in range(NUM_RANKS)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=20.0)
            assert not errors, errors

            release = PolicyRelease(
                seq=1,
                version=1,
                policy_hash=rk.policy_hash,
                path=rk.path,
                buffer_selected=0,
                released_at=10.0,
                files={k: len(v) for k, v in expected_files.items()},
                file_sha256=dict(expected_sha),
            )
            ws.push_release_manifest(
                trainer_transports[0],
                peer_id=seed_id,
                service=seed_service,
                run_id=run_id,
                release_key=rk,
                record=asdict(release),
                sender_node_id="rank-0",
                total_senders=NUM_RANKS,
                chunk_bytes=chunk_bytes,
            )

            all_eids = [f"node-{i}" for i in range(NUM_NODES)]
            _wait_nodes_ready(nodes, all_eids, rk, timeout=20.0)

            # Hold R2 async archive blocked to verify hot-swap completes without touching R2!
            objects.gate.clear()
            archive_queue = AsyncArchiveQueue(
                trainer_store,
                mode=ArchiveMode.ASYNC,
                snapshot_root=tmp_path / f"snaps_{delta_mode}",
                upload_fn=_make_sharded_archive_fn(objects, trainer_store.release_dir, rank_dirs, rank_files),
            )
            archive_queue.enqueue(release, rank_dirs[0])
            assert trainer_store.latest() is None

            pool = hl.HostEnginePool({eid: _LocalAgentPoolMember(agents[eid]) for eid in all_eids})
            pool.start(None, 0)
            host_tape = _Tape()
            resolving = hl.AgentResolvingReleases(
                trainer_store,
                pool,
                quorum_s=10.0,
                poll_s=0.01,
                emit=host_tape,
                direct_stream_enabled=True,
                pool_zone=POOL_ZONE,
            )
            fetched = resolving.resolve(release)
            assert set(fetched.engines) == set(all_eids)

            for eid in all_eids:
                ready = _wait_ready(agents[eid], 1)
                assert ready["on_disk"] is True
                assert ready["delivery_source"] == (
                    ea.DELIVERY_DIRECT_WAN if eid == seed_id else ea.DELIVERY_P2P_FANOUT
                )
                assert ready["fallback_reason"] is None
                assert stores[eid].resolve_calls == []
                sess = nodes[eid].get_session(rk)
                assert sess is not None and sess.ready_dir is not None
                _verify_dir_integrity(sess.ready_dir, release, expected_files, expected_sha)
                assert agents[eid].load(ea.record_of(release))["state"]["served"]["seq"] == 1

            # Strict 1x WAN ingress (node-0 only) + 3x in-pool fanout (node-1..3).
            assert nodes[seed_id].stats.wan_bytes_received == total_bytes
            assert sum(n.stats.wan_bytes_received for n in nodes.values()) == total_bytes
            assert sum(n.stats.p2p_bytes_received for n in nodes.values()) == (NUM_NODES - 1) * total_bytes

            host_ev = host_tape.events(hl.PREFETCH_EVENT)[-1]
            assert host_ev["direct_hit_rate"] == 1.0
            assert host_ev["wan_bytes"] == total_bytes
            assert host_ev["fanout_bytes"] == (NUM_NODES - 1) * total_bytes
            assert host_ev["fallback_reason"] is None

            # Unblock R2 async archive and verify durable completion.
            objects.gate.set()
            assert archive_queue.wait_idle(timeout_s=10.0)
            assert trainer_store.latest() is not None and trainer_store.latest().seq == 1
        finally:
            objects.gate.set()
            if archive_queue is not None:
                archive_queue.close(drain=True, timeout_s=5.0)
            for a in agents.values():
                a.stop()
            for n in nodes.values():
                n.close()
            for tr in trainer_transports:
                tr.close()


def test_e2e_fault_a_mid_stream_disconnect_and_bitmap_resume(tmp_path: Path) -> None:
    """Scenario (a): mid-stream TLS 1.3 disconnect on rank pushes triggers bitmap RESUME
    skipping already-verified chunks and converging all 4 nodes to 100% integrity."""
    run_id = "e2e-fault-a-resume"
    chunk_bytes = 16 * 1024
    rank_dirs, rank_files, expected_files, expected_sha = _build_4rank_delta_payloads(
        tmp_path, tag="fault_a", mode="gpu-delta", shard_bytes=128 * 1024  # 8 chunks per rank
    )
    rk = ws.ReleaseKey(seq=1, version=1, path="r1-v1", policy_hash="hash-fault-a-v1")
    objects = _GatedR2Store(tmp_path / "r2_a")

    with ws.MtlsCertAuthority() as ca:
        endpoints, nodes, agents, stores, _tapes, members = _spin_up_4node_pool(
            tmp_path, ca=ca, run_id=run_id, objects=objects, tag="fault_a"
        )
        # Inject mid-stream disconnect after 4 chunks (50%) on every rank!
        faults = [ws.FaultInjector(disconnect_after_chunks=4, max_disconnects=1) for _ in range(NUM_RANKS)]
        trainer_transports = [
            ws.LoopbackMtlsTransport(
                ca=ca,
                identity=ws.PeerIdentity("trainer", f"rank-{r}", run_id, "trainer"),
                peer_endpoints=endpoints,
                faults=faults[r],
            )
            for r in range(NUM_RANKS)
        ]
        try:
            ztopo = wf.build_zone_topology(POOL_ZONE, members, fanout=FANOUT_DEGREE, seeds_per_zone=1)
            seed_id = ztopo.primary_seed
            for node in nodes.values():
                node.set_topology(rk, ztopo)

            seed_service = ws.service_route(run_id, seed_id)
            reports: list[ws.NodePushReport | None] = [None] * NUM_RANKS
            errors: list[BaseException] = []

            def _push_with_reconnect(r: int) -> None:
                try:
                    pusher = ws.NodeStreamPusher(
                        trainer_transports[r],
                        peer_id=seed_id,
                        service=seed_service,
                        run_id=run_id,
                        release_key=rk,
                        staged_dir=rank_dirs[r],
                        sender_node_id=f"rank-{r}",
                        total_senders=NUM_RANKS,
                        chunk_bytes=chunk_bytes,
                        ack_window=2,
                        max_reconnects=3,
                        max_buffer_bytes=256 * 1024,
                    )
                    for fname in rank_files[r]:
                        pusher.submit_file(fname, rank_dirs[r] / fname)
                    reports[r] = pusher.finish(raise_on_error=True)
                except BaseException as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=_push_with_reconnect, args=(r,)) for r in range(NUM_RANKS)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=25.0)
            assert not errors, errors

            # Confirm every rank suffered a real mid-stream disconnect AND skipped verified chunks on RESUME!
            assert all(f.disconnects_triggered == 1 for f in faults)
            total_skipped = sum(r.stats.chunks_skipped_resume for r in reports if r is not None)
            assert total_skipped >= NUM_RANKS * 4

            release = PolicyRelease(
                seq=1,
                version=1,
                policy_hash=rk.policy_hash,
                path=rk.path,
                buffer_selected=0,
                released_at=10.0,
                files={k: len(v) for k, v in expected_files.items()},
                file_sha256=dict(expected_sha),
            )
            ws.push_release_manifest(
                trainer_transports[0],
                peer_id=seed_id,
                service=seed_service,
                run_id=run_id,
                release_key=rk,
                record=asdict(release),
                sender_node_id="rank-0",
                total_senders=NUM_RANKS,
                chunk_bytes=chunk_bytes,
            )

            all_eids = [f"node-{i}" for i in range(NUM_NODES)]
            _wait_nodes_ready(nodes, all_eids, rk, timeout=20.0)
            for eid in all_eids:
                sess = nodes[eid].get_session(rk)
                assert sess is not None and sess.ready_dir is not None
                _verify_dir_integrity(sess.ready_dir, release, expected_files, expected_sha)
                assert stores[eid].resolve_calls == []
                assert agents[eid].load(ea.record_of(release))["state"]["served"]["seq"] == 1
        finally:
            for a in agents.values():
                a.stop()
            for n in nodes.values():
                n.close()
            for tr in trainer_transports:
                tr.close()


def test_e2e_fault_b_seed_sigkill_and_bitmap_ranked_reelection(tmp_path: Path) -> None:
    """Scenario (b): primary Seed hard-killed (SIGKILL simulation) mid-transfer; surviving node
    with highest verified chunk bitmap is re-elected Seed and Trainer RESUMEs remaining chunks
    into it -> all 3 surviving nodes reach READY with 100% integrity."""
    run_id = "e2e-fault-b-seedkill"
    chunk_bytes = 16 * 1024
    rank_dirs, rank_files, expected_files, expected_sha = _build_4rank_delta_payloads(
        tmp_path, tag="fault_b", mode="disk-delta", shard_bytes=96 * 1024  # 6 chunks per rank
    )
    rk = ws.ReleaseKey(seq=1, version=1, path="r1-v1", policy_hash="hash-fault-b-v1")
    objects = _GatedR2Store(tmp_path / "r2_b")

    with ws.MtlsCertAuthority() as ca:
        endpoints, nodes, agents, stores, _tapes, members = _spin_up_4node_pool(
            tmp_path, ca=ca, run_id=run_id, objects=objects, tag="fault_b"
        )
        trainer_transports = [
            ws.LoopbackMtlsTransport(
                ca=ca,
                identity=ws.PeerIdentity("trainer", f"rank-{r}", run_id, "trainer"),
                peer_endpoints=endpoints,
            )
            for r in range(NUM_RANKS)
        ]
        try:
            ztopo = wf.build_zone_topology(POOL_ZONE, members, fanout=FANOUT_DEGREE, seeds_per_zone=1)
            assert ztopo.primary_seed == "node-0"
            coord = wf.ZoneFanoutCoordinator(
                pool_zone=POOL_ZONE,
                release_key=rk,
                topology=ztopo,
                nodes=nodes,
                max_seed_reelections=2,
            )
            coord.apply_topology_to_nodes()

            # Push ranks 0 and 1 (50% of shards) into node-0 and let them fan out to node-1/node-2.
            seed_service = ws.service_route(run_id, "node-0")
            for r in (0, 1):
                sender = ws.DirectStreamSender(
                    trainer_transports[r], sender_node_id=f"rank-{r}", chunk_bytes=chunk_bytes
                )
                specs = [
                    ws.SendFileSpec(file_name=fname, local_path=rank_dirs[r] / fname)
                    for fname in rank_files[r]
                ]
                sender.push_release(
                    peer_id="node-0",
                    service=seed_service,
                    run_id=run_id,
                    release_key=rk,
                    files=specs,
                    manifest_record=None,
                    total_senders=NUM_RANKS,
                )

            # Wait until node-1 (direct child of node-0) caches chunks from ranks 0 & 1.
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                if nodes["node-1"].stream_status(rk).verified_chunks >= 12:
                    break
                time.sleep(0.01)
            assert nodes["node-1"].stream_status(rk).verified_chunks >= 12

            # Give node-2 one extra verified shard directly so node-2 strictly leads node-1 & node-3
            # (proving bitmap ranking picks the highest-progress peer, not lexicographically lowest!).
            sender_r2 = ws.DirectStreamSender(
                trainer_transports[2], sender_node_id="rank-2", chunk_bytes=chunk_bytes
            )
            sender_r2.push_release(
                peer_id="node-2",
                service=ws.service_route(run_id, "node-2"),
                run_id=run_id,
                release_key=rk,
                files=[ws.SendFileSpec(file_name=rank_files[2][0], local_path=rank_dirs[2] / rank_files[2][0])],
                manifest_record=None,
                total_senders=NUM_RANKS,
            )
            st1 = nodes["node-1"].stream_status(rk)
            st2 = nodes["node-2"].stream_status(rk)
            assert st2.verified_chunks > st1.verified_chunks

            # Simulate hard SIGKILL of primary Seed node-0!
            nodes["node-0"].kill()
            coord.mark_node_down("node-0")
            assert coord.detect_seed_failure() == "seed_down"

            # Bitmap-ranked re-election MUST elect node-2!
            outcome = coord.handle_seed_failure("node-0", reason="seed_sigkill")
            assert isinstance(outcome, wf.ZoneTopology)
            assert outcome.primary_seed == "node-2"
            assert len(coord.reelection_history) == 1
            assert coord.reelection_history[0].new_seed_id == "node-2"

            # All 4 ranks now RESUME against the newly elected Seed node-2 (already-verified chunks skipped!).
            new_seed = outcome.primary_seed
            new_service = ws.service_route(run_id, new_seed)
            total_skipped = 0
            for r in range(NUM_RANKS):
                sender = ws.DirectStreamSender(
                    trainer_transports[r], sender_node_id=f"rank-{r}", chunk_bytes=chunk_bytes
                )
                specs = [
                    ws.SendFileSpec(file_name=fname, local_path=rank_dirs[r] / fname)
                    for fname in rank_files[r]
                ]
                stats = sender.push_release(
                    peer_id=new_seed,
                    service=new_service,
                    run_id=run_id,
                    release_key=rk,
                    files=specs,
                    manifest_record=None,
                    total_senders=NUM_RANKS,
                )
                total_skipped += stats.chunks_skipped_resume

            # Rank 2's 6 chunks + fanned-out chunks on node-2 MUST have been skipped via RESUME!
            assert total_skipped >= 6

            release = PolicyRelease(
                seq=1,
                version=1,
                policy_hash=rk.policy_hash,
                path=rk.path,
                buffer_selected=0,
                released_at=10.0,
                files={k: len(v) for k, v in expected_files.items()},
                file_sha256=dict(expected_sha),
            )
            ws.push_release_manifest(
                trainer_transports[0],
                peer_id=new_seed,
                service=new_service,
                run_id=run_id,
                release_key=rk,
                record=asdict(release),
                sender_node_id="rank-0",
                total_senders=NUM_RANKS,
                chunk_bytes=chunk_bytes,
            )

            surviving = ["node-1", "node-2", "node-3"]
            _wait_nodes_ready(nodes, surviving, rk, timeout=20.0)
            for eid in surviving:
                sess = nodes[eid].get_session(rk)
                assert sess is not None and sess.ready_dir is not None
                _verify_dir_integrity(sess.ready_dir, release, expected_files, expected_sha)
                assert stores[eid].resolve_calls == []
                assert agents[eid].load(ea.record_of(release))["state"]["served"]["seq"] == 1
        finally:
            for a in agents.values():
                a.stop()
            for n in nodes.values():
                n.close()
            for tr in trainer_transports:
                tr.close()


def test_e2e_fault_c_corrupt_relay_rejection_and_healthy_reparenting(tmp_path: Path) -> None:
    """Scenario (c): corrupt Relay forwarding tampered chunks triggers RelayCorrupt rejection
    on downstream leaf (never committing bad bytes), ejects corrupt Relay, re-parents leaf
    directly onto healthy Seed, and converges all healthy nodes to 100% integrity."""
    run_id = "e2e-fault-c-corrupt-relay"
    chunk_bytes = 16 * 1024
    rank_dirs, rank_files, expected_files, expected_sha = _build_4rank_delta_payloads(
        tmp_path, tag="fault_c", mode="disk-delta", shard_bytes=64 * 1024
    )
    rk = ws.ReleaseKey(seq=1, version=1, path="r1-v1", policy_hash="hash-fault-c-v1")
    objects = _GatedR2Store(tmp_path / "r2_c")

    # Corrupt every forwarded chunk (4+ times) out of Relay node-1 -> node-3!
    bad_fname = rank_files[0][0]
    relay_faults = {
        "node-1": ws.FaultInjector(
            corrupt_chunks={(bad_fname, 0): 10, (bad_fname, 1): 10},
        )
    }

    with ws.MtlsCertAuthority() as ca:
        endpoints, nodes, agents, stores, _tapes, members = _spin_up_4node_pool(
            tmp_path,
            ca=ca,
            run_id=run_id,
            objects=objects,
            tag="fault_c",
            faults_by_node=relay_faults,
            max_relay_corrupt=2,
        )
        trainer_transports = [
            ws.LoopbackMtlsTransport(
                ca=ca,
                identity=ws.PeerIdentity("trainer", f"rank-{r}", run_id, "trainer"),
                peer_endpoints=endpoints,
            )
            for r in range(NUM_RANKS)
        ]
        try:
            # Tree with fanout=2: node-0 -> (node-1, node-2), node-1 -> (node-3).
            ztopo = wf.build_zone_topology(POOL_ZONE, members, fanout=FANOUT_DEGREE, seeds_per_zone=1)
            assert ztopo.parent_for("node-3") == "node-1"

            coord = wf.ZoneFanoutCoordinator(
                pool_zone=POOL_ZONE,
                release_key=rk,
                topology=ztopo,
                nodes=nodes,
                max_relay_corrupt=2,
            )
            corrupt_reports: list[wf.RelayCorruptReport] = []

            def _on_corrupt(report: wf.RelayCorruptReport) -> None:
                corrupt_reports.append(report)
                coord.handle_relay_corrupt(report)

            for node in nodes.values():
                node._on_relay_corrupt = _on_corrupt
            coord.apply_topology_to_nodes()

            seed_service = ws.service_route(run_id, "node-0")
            for r in range(NUM_RANKS):
                sender = ws.DirectStreamSender(
                    trainer_transports[r], sender_node_id=f"rank-{r}", chunk_bytes=chunk_bytes
                )
                specs = [
                    ws.SendFileSpec(file_name=fname, local_path=rank_dirs[r] / fname)
                    for fname in rank_files[r]
                ]
                sender.push_release(
                    peer_id="node-0",
                    service=seed_service,
                    run_id=run_id,
                    release_key=rk,
                    files=specs,
                    manifest_record=None,
                    total_senders=NUM_RANKS,
                )

            release = PolicyRelease(
                seq=1,
                version=1,
                policy_hash=rk.policy_hash,
                path=rk.path,
                buffer_selected=0,
                released_at=10.0,
                files={k: len(v) for k, v in expected_files.items()},
                file_sha256=dict(expected_sha),
            )
            ws.push_release_manifest(
                trainer_transports[0],
                peer_id="node-0",
                service=seed_service,
                run_id=run_id,
                release_key=rk,
                record=asdict(release),
                sender_node_id="rank-0",
                total_senders=NUM_RANKS,
                chunk_bytes=chunk_bytes,
            )

            # Wait for node-3 to reject corrupt Relay node-1, re-parent under healthy tree, and reach READY!
            healthy = ["node-0", "node-2", "node-3"]
            _wait_nodes_ready(nodes, healthy, rk, timeout=20.0)

            assert len(corrupt_reports) >= 2
            assert all(rep.upstream_id == "node-1" and rep.node_id == "node-3" for rep in corrupt_reports)
            assert "node-1" in coord.failed_nodes
            assert coord.topology.parent_for("node-3") != "node-1"

            for eid in healthy:
                sess = nodes[eid].get_session(rk)
                assert sess is not None and sess.ready_dir is not None
                _verify_dir_integrity(sess.ready_dir, release, expected_files, expected_sha)
                assert stores[eid].resolve_calls == []
                assert agents[eid].load(ea.record_of(release))["state"]["served"]["seq"] == 1
        finally:
            for a in agents.values():
                a.stop()
            for n in nodes.values():
                n.close()
            for tr in trainer_transports:
                tr.close()


def test_e2e_fault_d_late_joiner_within_vs_past_grace(tmp_path: Path) -> None:
    """Scenario (d): late-joining node within late_joiner_grace_s attaches to live mTLS fanout
    (0 object-store reads), while a late-joining node past late_joiner_grace_s seamlessly falls
    back to async-archived R2/S3 with fallback_reason='late_joiner' and 100% integrity."""
    run_id = "e2e-fault-d-late-joiner"
    chunk_bytes = 16 * 1024
    rank_dirs, rank_files, expected_files, expected_sha = _build_4rank_delta_payloads(
        tmp_path, tag="fault_d", mode="disk-delta", shard_bytes=64 * 1024
    )
    rk = ws.ReleaseKey(seq=1, version=1, path="r1-v1", policy_hash="hash-fault-d-v1")

    objects = _GatedR2Store(tmp_path / "r2_d")
    trainer_store = PolicyReleaseStore(_ObjectBackedStore(objects), cache_dir=tmp_path / "tr_cache_d")
    release = PolicyRelease(
        seq=1,
        version=1,
        policy_hash=rk.policy_hash,
        path=rk.path,
        buffer_selected=0,
        released_at=10.0,
        files={k: len(v) for k, v in expected_files.items()},
        file_sha256=dict(expected_sha),
    )

    with ws.MtlsCertAuthority() as ca:
        # Sub-case (d1): node-3 joins early with non-zero grace (2.5s); stream arrives after 0.15s ->
        # attaches directly to live mTLS fanout with ZERO object-store fallback!
        endpoints, nodes, agents, stores, tapes, members = _spin_up_4node_pool(
            tmp_path,
            ca=ca,
            run_id=run_id,
            objects=objects,
            tag="fault_d",
            late_joiner_grace_s=2.5,
        )
        trainer_transports = [
            ws.LoopbackMtlsTransport(
                ca=ca,
                identity=ws.PeerIdentity("trainer", f"rank-{r}", run_id, "trainer"),
                peer_endpoints=endpoints,
            )
            for r in range(NUM_RANKS)
        ]

        # Sub-case (d2): 5th node joins AFTER release completed with short grace (0.08s) and no stream ->
        # exceeds grace, retries ReleaseIncomplete while R2 archive finishes, then recovers cleanly!
        past_store = _make_store(tmp_path, "fault_d_past", objects)
        past_tape = _Tape()
        past_agent = ea.EngineAgent(
            FakeEngine(token_reply=lambda p, i: [7, 7], in_place=True),
            past_store,
            engine_id="node-past-grace",
            incarnation="inc-past",
            emit=past_tape,
            checks=_checks(),
            direct_stream=ea.AgentDirectStream(
                receiver=None,
                pool_zone=POOL_ZONE,
                late_joiner_grace_s=0.08,
                incomplete_retry_base_s=0.02,
                incomplete_retry_max_s=0.05,
                incomplete_retry_timeout_s=10.0,
                poll_interval_s=0.01,
            ),
        )
        past_agent.boot()
        archive_queue: AsyncArchiveQueue | None = None
        try:
            ztopo = wf.build_zone_topology(POOL_ZONE, members, fanout=FANOUT_DEGREE, seeds_per_zone=1)
            for node in nodes.values():
                node.set_topology(rk, ztopo)

            # Node-3 starts prefetch BEFORE Trainer pushes anything (testing late_joiner_grace_s attachment!).
            agents["node-3"].prefetch(ea.record_of(release))
            time.sleep(0.15)  # still well within 2.5s grace window

            seed_service = ws.service_route(run_id, "node-0")
            for r in range(NUM_RANKS):
                sender = ws.DirectStreamSender(
                    trainer_transports[r], sender_node_id=f"rank-{r}", chunk_bytes=chunk_bytes
                )
                specs = [
                    ws.SendFileSpec(file_name=fname, local_path=rank_dirs[r] / fname)
                    for fname in rank_files[r]
                ]
                sender.push_release(
                    peer_id="node-0",
                    service=seed_service,
                    run_id=run_id,
                    release_key=rk,
                    files=specs,
                    manifest_record=None,
                    total_senders=NUM_RANKS,
                )
            ws.push_release_manifest(
                trainer_transports[0],
                peer_id="node-0",
                service=seed_service,
                run_id=run_id,
                release_key=rk,
                record=asdict(release),
                sender_node_id="rank-0",
                total_senders=NUM_RANKS,
                chunk_bytes=chunk_bytes,
            )

            ready_within = _wait_ready(agents["node-3"], 1, timeout=15.0)
            assert ready_within["on_disk"] is True
            assert ready_within["delivery_source"] == ea.DELIVERY_P2P_FANOUT
            assert ready_within["fallback_reason"] is None
            assert stores["node-3"].resolve_calls == []
            assert agents["node-3"].load(ea.record_of(release))["state"]["served"]["seq"] == 1

            # Now test past_agent: block R2 initially, start prefetch past grace, then let async archive commit!
            objects.gate.clear()
            archive_queue = AsyncArchiveQueue(
                trainer_store,
                mode=ArchiveMode.ASYNC,
                snapshot_root=tmp_path / "snaps_d",
                upload_fn=_make_sharded_archive_fn(objects, trainer_store.release_dir, rank_dirs, rank_files),
            )
            archive_queue.enqueue(release, rank_dirs[0])
            past_agent.prefetch(ea.record_of(release))

            # Wait until past_agent has expired its 0.08s grace and hit object-store retry.
            deadline = time.monotonic() + 5.0
            while len(past_store.resolve_calls) < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert len(past_store.resolve_calls) >= 1

            objects.gate.set()
            assert archive_queue.wait_idle(timeout_s=10.0)
            ready_past = _wait_ready(past_agent, 1, timeout=15.0)
            assert ready_past["on_disk"] is True
            assert ready_past["delivery_source"] == ea.DELIVERY_STORE_FALLBACK
            assert ready_past["fallback_reason"] == ea.FALLBACK_LATE_JOINER
            assert past_agent.fatal is None
            assert past_agent.load(ea.record_of(release))["state"]["served"]["seq"] == 1

            resolved_dir = past_store.resolve(release)
            _verify_dir_integrity(resolved_dir, release, expected_files, expected_sha)
        finally:
            objects.gate.set()
            if archive_queue is not None:
                archive_queue.close(drain=True, timeout_s=5.0)
            past_agent.stop()
            for a in agents.values():
                a.stop()
            for n in nodes.values():
                n.close()
            for tr in trainer_transports:
                tr.close()


def test_e2e_fault_e_channel_down_r2_fallback_zero_dropped_releases(tmp_path: Path) -> None:
    """Scenario (e): permanent cross-WAN channel_down outage mid-transfer automatically falls
    back all 4 pool nodes to async-archived R2/S3 with fallback_reason='channel_down', 0 dropped
    releases, and 100% SHA-256 integrity."""
    run_id = "e2e-fault-e-channel-down"
    chunk_bytes = 16 * 1024
    rank_dirs, rank_files, expected_files, expected_sha = _build_4rank_delta_payloads(
        tmp_path, tag="fault_e", mode="gpu-delta", shard_bytes=96 * 1024
    )
    total_bytes = sum(len(v) for v in expected_files.values())
    rk = ws.ReleaseKey(seq=1, version=1, path="r1-v1", policy_hash="hash-fault-e-v1")

    objects = _GatedR2Store(tmp_path / "r2_e")
    trainer_store = PolicyReleaseStore(_ObjectBackedStore(objects), cache_dir=tmp_path / "tr_cache_e")
    release = PolicyRelease(
        seq=1,
        version=1,
        policy_hash=rk.policy_hash,
        path=rk.path,
        buffer_selected=0,
        released_at=10.0,
        files={k: len(v) for k, v in expected_files.items()},
        file_sha256=dict(expected_sha),
    )

    with ws.MtlsCertAuthority() as ca:
        endpoints, nodes, agents, stores, tapes, members = _spin_up_4node_pool(
            tmp_path,
            ca=ca,
            run_id=run_id,
            objects=objects,
            tag="fault_e",
            late_joiner_grace_s=0.05,
            chunk_timeout_s=0.15,
            stream_timeout_s=0.4,
        )
        # Permanent channel disconnect after 2 chunks on every rank (never recovers!).
        faults = [ws.FaultInjector(disconnect_after_chunks=2, max_disconnects=20) for _ in range(NUM_RANKS)]
        trainer_transports = [
            ws.LoopbackMtlsTransport(
                ca=ca,
                identity=ws.PeerIdentity("trainer", f"rank-{r}", run_id, "trainer"),
                peer_endpoints=endpoints,
                faults=faults[r],
            )
            for r in range(NUM_RANKS)
        ]
        archive_queue: AsyncArchiveQueue | None = None
        try:
            ztopo = wf.build_zone_topology(POOL_ZONE, members, fanout=FANOUT_DEGREE, seeds_per_zone=1)
            for node in nodes.values():
                node.set_topology(rk, ztopo)

            # Start async R2 archive sidecar (always runs regardless of WAN direct-stream failure!).
            archive_queue = AsyncArchiveQueue(
                trainer_store,
                mode=ArchiveMode.ASYNC,
                snapshot_root=tmp_path / "snaps_e",
                upload_fn=_make_sharded_archive_fn(objects, trainer_store.release_dir, rank_dirs, rank_files),
            )
            archive_queue.enqueue(release, rank_dirs[0])

            # 4-rank trainer push hits permanent disconnect on WAN channel -> triggers channel_down fallback.
            seed_service = ws.service_route(run_id, "node-0")
            push_failures = 0
            for r in range(NUM_RANKS):
                sender = ws.DirectStreamSender(
                    trainer_transports[r], sender_node_id=f"rank-{r}", chunk_bytes=chunk_bytes, ack_window=1
                )
                specs = [
                    ws.SendFileSpec(file_name=fname, local_path=rank_dirs[r] / fname)
                    for fname in rank_files[r]
                ]
                with pytest.raises((OSError, EOFError, ws.WeightStreamError)):
                    sender.push_release(
                        peer_id="node-0",
                        service=seed_service,
                        run_id=run_id,
                        release_key=rk,
                        files=specs,
                        manifest_record=None,
                        total_senders=NUM_RANKS,
                    )
                push_failures += 1
            assert push_failures == NUM_RANKS

            # Signal channel_down fallback across the zone (as fabric gateway outage detector does).
            for node in nodes.values():
                node.trigger_fallback(rk, reason=ea.FALLBACK_CHANNEL_DOWN)

            assert archive_queue.wait_idle(timeout_s=10.0)
            assert trainer_store.latest() is not None and trainer_store.latest().seq == 1

            all_eids = [f"node-{i}" for i in range(NUM_NODES)]
            pool = hl.HostEnginePool({eid: _LocalAgentPoolMember(agents[eid]) for eid in all_eids})
            pool.start(None, 0)
            host_tape = _Tape()
            resolving = hl.AgentResolvingReleases(
                trainer_store,
                pool,
                quorum_s=15.0,
                poll_s=0.02,
                emit=host_tape,
                direct_stream_enabled=True,
                pool_zone=POOL_ZONE,
            )
            fetched = resolving.resolve(release)
            assert set(fetched.engines) == set(all_eids)

            for eid in all_eids:
                ready = _wait_ready(agents[eid], 1, timeout=15.0)
                assert ready["on_disk"] is True
                assert ready["delivery_source"] == ea.DELIVERY_STORE_FALLBACK
                assert ready["fallback_reason"] == ea.FALLBACK_CHANNEL_DOWN
                assert ready["store_bytes"] == total_bytes
                assert len(stores[eid].resolve_calls) >= 1
                assert agents[eid].fatal is None
                loaded = agents[eid].load(ea.record_of(release))
                assert loaded["state"]["served"]["seq"] == 1
                _verify_dir_integrity(stores[eid].resolve(release), release, expected_files, expected_sha)

            host_ev = host_tape.events(hl.PREFETCH_EVENT)[-1]
            assert host_ev["delivery_source"] == ea.DELIVERY_STORE_FALLBACK
            assert host_ev["fallback_reason"] == ea.FALLBACK_CHANNEL_DOWN
            assert host_ev["direct_hit_rate"] == 0.0
            assert host_ev["store_bytes"] == NUM_NODES * total_bytes
        finally:
            objects.gate.set()
            if archive_queue is not None:
                archive_queue.close(drain=True, timeout_s=5.0)
            for a in agents.values():
                a.stop()
            for n in nodes.values():
                n.close()
            for tr in trainer_transports:
                tr.close()
