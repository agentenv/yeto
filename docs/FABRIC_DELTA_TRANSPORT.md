# Cross-Cloud Fabric Delta Transport (`yeto-fabric` × Upstream Miles)

`fabric-upstream-delta-transport` mounts Yeto's zero-inbound mTLS cross-cloud fabric
(`yeto-fabric`), in-pool tree P2P fanout (`weight_fanout`), parallel BLAKE3/multi-threaded
verification, and asynchronous R2/S3 sidecar archiving directly under upstream
`radixark/miles` v0.2.1's native `disk-delta` and `gpu-delta` (`gap-zstd`) hook
extension points.

It is **strictly opt-in** (`--rl-release-direct-stream` defaults to **off**,
`engine_agent.fast_cache` defaults to **off**). When disabled, existing
`PolicyReleaseStore`, `yeto/k31-release-delta`, customer K3.1 goldens, and all
18 breakers remain byte-for-byte unchanged. This capability supersedes the earlier
unwired `direct-weight-streaming` (C5b) draft.

---

## 1. Architecture

### Data-Plane Overview

```
Trainer Island (N nodes, upstream Miles v0.2.1 disk-delta / gpu-delta / full)
  |  (per-rank local shards ONLY — zero single-node full-weight aggregation)
  |
  +--[post_write_fabric_push hook]--+--> AsyncArchiveQueue ---> R2 / S3 (async, bounded)
  |                                 |                              | (automatic fallback on
  |   1x WAN per pool_zone          |                              |  channel_down / timeout /
  |   Multi-stream mTLS (bulk)      v                              v  delta_base_missing / etc.)
  +====================> [yeto-fabric gateway] ===> Seed EngineAgent (pool_zone A)
                                                      |  (256 MiB bounded ring buffer,
                                                      |   parallel BLAKE3 chunk verify,
                                                      |   bitmap RESUME on drop)
                                                      +--> Relay / Leaf EngineAgent #2..M
                                                             (in-pool mTLS tree fanout)
                                                               |
                                                               v
                                                [pre_read_fabric_pull hook]
                                                + WeightFastCache (/dev/shm, parallel verify)
                                                               |
                                                               v
                                                      SGLang / vLLM Reload
```

### Core Invariants

1. **Zero single-node full-weight aggregation**: Each trainer rank invokes
   `post_write_fabric_push(ctx)` locally on its own node and streams only its own
   `disk-delta` shards, `gpu-delta` (`gap-zstd`) payload bundles, or `full` shards.
   Only tiny JSON metadata (`file_sizes` + `file_sha256`) is combined for the
   final `RELEASE_MANIFEST`.
2. **Zero inbound compute ports & strict identity binding**: Cross-cluster streams
   traverse `yeto-fabric` outbound-only mTLS tunnels (`FabricWeightStreamTransport`).
   Receivers bind strictly to `127.0.0.1` or a `0600` Unix Domain Socket behind
   `yeto-fabric agent`. Every stream enforces X.509 `run_id` and role authorization
   (`trainer`, `seed`, `relay`); mismatched `run_id` or unauthorized roles are
   rejected before any staging directory is created.
3. **1× WAN egress per `pool_zone` (`M× → 1×`)**: Each `pool_zone` receives one
   WAN copy on its elected Seed (with optional backup Seed failover). Remaining
   samplers in the zone receive verified chunks over authenticated in-pool mTLS
   tree fanout (`weight_fanout.py`).
4. **Untrusted relay model & atomic `READY` commit**: Every Seed, Relay, and Leaf
   independently verifies chunk digests and whole-file SHA-256 against the signed
   `RELEASE_MANIFEST` in `.partial` before atomic `os.replace` to `READY`.
   Corrupt relays trigger immediate `RelayCorrupt` rejection and never write
   unverified bytes to `READY`.
5. **Bounded host memory**: Forwarding buffers per relay are hard-capped at
   `256 MiB` (`BoundedChunkRingBuffer`); slow downstream children transparently
   spill to `os.pread` from staged `.partial`/committed files without throttling
   upstream ingestion or growing Seed RSS.

### Production Runtime Entrypoints Wired End-to-End

| Entrypoint | Responsibility |
|---|---|
| `yeto/rl/adapters/miles/sampler_island.py` (`wire_policy_releases`) | Instantiates `FabricWeightStreamTransport`, `DirectStreamSender`, and `AsyncArchiveQueue` when `--rl-release-direct-stream` is active (supporting upstream hook mode and legacy `by-node` mode); keeps default-off path unchanged. |
| `yeto/rl/engine/engine_agent_entry.py` | Binds the local loopback/UDS `StreamListener` + `FanoutNode` (`weight_fanout.py`) into `AgentDirectStream` (eliminating `receiver=None`) and applies WAN `late_joiner_grace_s = 15.0` s default. |
| `yeto/rl/engine/engine_sampler_entry.py` | Propagates `direct_stream_enabled` and `pool_zone` into `AgentResolvingReleases`. |
| `yeto/rl/engine/session_host.py` & `yeto/rl/engine/host_loader.py` | Populates `pool_zone` Seed election & topology metadata in `direct_stream_hint`, triggers bitmap-ranked Seed re-election on Seed loss/stall, and emits `direct_hit_rate`, `wan_bytes`, `fanout_bytes`, and `fallback_reason`. |
| `yeto/rl/engine/weight_archive.py` | Enforces bounded `max_pending` backlog and scratch-disk preflight while protecting active `DeltaChain` bases and emitting `rl_policy_archived`. |

---

## 2. Upstream Miles Hook Wiring

The hook plugin lives in the standalone wheel package:
`packages/yeto-miles-plugins/yeto_miles_plugins/fabric_delta_hooks.py`.

### Miles CLI Flags

Pass both hook paths to upstream `radixark/miles` v0.2.1 (`load_function` format):

```bash
# Trainer side (runs per rank after disk-delta / gpu-delta / full shard write)
--custom-update-weight-post-write-path yeto_miles_plugins.fabric_delta_hooks:post_write_fabric_push

# SGLang / inference worker side (runs before loading a weight update)
--sglang-custom-pull-weights-pre-read-hook yeto_miles_plugins.fabric_delta_hooks:pre_read_fabric_pull
```

### Supported Upstream Payload Modes

| Upstream Mode | Wire Format | Required Capabilities | Notes |
|---|---|---|---|
| `disk-delta` | Per-rank delta shard files (e.g. `rank_0/shard_0.delta`) | `("weight_hooks", "disk_delta")` | Each rank pushes only its local shards (`total_senders=world_size`); coordinating rank commits `RELEASE_MANIFEST` via `commit_fabric_release_manifest`. |
| `gpu-delta` | `gap-zstd` sparse XOR compressed payload bundles (e.g. `rank_0/weights.gap.zstd`) | `("weight_hooks", "gpu_delta")` | Preserves exact bundle files and delta-base metadata (`base_version` / `base_seq` / `base_path`); falls back to `PolicyReleaseStore` with `delta_base_missing` if the local engine lacks the required base. |
| `full` | Standard HF/safetensors shards | `("weight_hooks",)` | Full checkpoint shards without delta base dependency; automatically protected as a `DeltaChain` base in `AsyncArchiveQueue`. |

### Capability Probing (`upstream_probed` Mode)

`fabric_delta_hooks.py` exports declarative capability metadata consumed by Change 1's
`yeto/rl/adapters/miles/capability_probe.py`:

```python
from yeto_miles_plugins.fabric_delta_hooks import (
    HOOK_ENTRYPOINTS,
    REQUIRED_MILES_CAPABILITIES,           # ("weight_hooks", "disk_delta")
    REQUIRED_MILES_CAPABILITIES_BY_MODE,   # disk-delta, gpu-delta, full
    required_miles_capabilities,
)

assert required_miles_capabilities("disk-delta") == ("weight_hooks", "disk_delta")
assert required_miles_capabilities("gpu-delta") == ("weight_hooks", "gpu_delta")
```

Before allocating GPUs on an upstream overlay container image, verify the image
passes the fail-closed symbol and CLI flag contract:

```bash
python scripts/check_image_symbols.py --profile fabric-delta --strict --json
```

### Upstream Hook Call Contracts & Ray Rank-Actor Bootstrap

#### Trainer Post-Write Hook (`--custom-update-weight-post-write-path`)

Upstream Miles (`UpdateWeightFromDiskDelta._capture_baseline` and `_reload_engines`)
invokes the post-write hook inside every Megatron trainer **rank actor process** with
three positional arguments:

```python
post_write_fabric_push(view, directory, list(rollout_engines))
```

- **`view`**: Miles's `ImmutableNamespace` (merged `args` + hook `CustomFunctionConfig.config`).
- **`directory`**:
  - During `_capture_baseline`, Miles passes the freshly cleared, empty `delta_dir`
    (no `model.safetensors.index.json`, no weight shards). `post_write_fabric_push`
    treats this as a clean no-op (`result.noop == True`, `result.ok == True`).
  - During `_reload_engines`, Miles passes `self._version_dir` (e.g., `weight_v000001/`).
    `post_write_fabric_push` extracts `version` and `base_version` from
    `model.safetensors.index.json` (`metadata.version`, `metadata.base_version`),
    falling back to parsing the directory basename (`weight_vNNNNNN` / `r<seq>-v<ver>`)
    on non-zero ranks that do not write the index file.
- **`engines`**: The rollout engine client roster list (accepted tolerantly without
  assuming engine-specific attributes).
- **Cross-process lazy runtime bootstrap (Ray rank actors)**: Because
  `configure_post_write_runtime(...)` runs in the trainer driver process while the
  hook executes inside Ray rank actor processes, when no in-process runtime is
  registered `post_write_fabric_push` lazily bootstraps and caches a per-process
  `FabricClient` → `FabricWeightStreamTransport(max_parallel_streams=...)` →
  `DirectStreamSender` from the actor environment (exported automatically by
  `sampler_island.build_direct_stream_wiring` / `view`):
  - `YETO_FABRIC_RUN_ID` (fallback `YETO_RUN_ID`)
  - `YETO_FABRIC_BRIDGE_UNIX` or `YETO_FABRIC_BRIDGE_TCP` (`host:port`), optional `YETO_FABRIC_ADMIN_URL`
  - `YETO_FABRIC_ZONE_SEEDS_JSON` (e.g., `{"us-west": ["seed-w1", "seed-w2"]}`)
  - `YETO_FABRIC_NODE_ID` (fallback `YETO_NODE_ID` / `trainer-rank-<RANK>`)
  - `YETO_CLUSTER_ID`, `YETO_FABRIC_MAX_PARALLEL_STREAMS`, `YETO_FABRIC_CHUNK_BYTES` / `YETO_RELEASE_STREAM_CHUNK_MIB`, `YETO_FABRIC_HASH_ALG`
  - **Upstream `radixark/miles` without `actor_model.run_plugin`**: When running on pure
    upstream `radixark/miles` images whose `actor_model` does not expose `run_plugin`,
    `sampler_island.py` cannot push env vars into already-spawned Ray rank actors and
    emits a structured `rl_policy_direct_stream_rank_env_unexported` warning event
    listing the unexported keys. In that case, set the `YETO_FABRIC_*` environment
    variables directly on the trainer rank nodes (e.g., via container/launcher env or
    Ray `runtime_env`) so the lazy rank-actor bootstrap succeeds on every rank.

#### SGLang / Rollout Pre-Read Hook (`--sglang-custom-pull-weights-pre-read-hook`)

Upstream SGLang/Miles pre-read hook call sites are not fixed to a single local
protocol yet, so `pre_read_fabric_pull` uses a positional-tolerant contract:

```python
pre_read_fabric_pull(view, *pos_args, **kwargs) -> PreReadPullResult  # also os.PathLike[str]
```

Assumed contract:
- First positional argument `view` (or `ctx=` keyword): namespace or mapping carrying
  optional `version` / `weight_version` / `target_version`, `seq`, `path`, `mode`,
  `base_version`, and/or `release`.
- Optional additional positional arguments: any integer (or numeric string) is
  interpreted as `version`/`target_version`, any filesystem path is inspected for
  `model.safetensors.index.json` / version-dir basename metadata, and extra objects
  (such as engine clients or rosters) are accepted without error.
- Returns `PreReadPullResult`, which implements `os.PathLike[str]` (`os.fspath(res)`
  returns `str(res.ready_dir)`) while exposing structured telemetry (`delivery_source`,
  `used_fallback`, `fallback_reason`, `wan_bytes`, `fanout_bytes`, `store_bytes`).

### Programmatic Runtime Configuration

When overriding defaults explicitly in-process (e.g., single-process runners or tests),
bind process-level runtimes via:

```python
from yeto_miles_plugins.fabric_delta_hooks import (
    FabricPostWriteRuntime,
    FabricPreReadRuntime,
    configure_post_write_runtime,
    configure_pre_read_runtime,
)

# On each trainer rank process:
configure_post_write_runtime(
    FabricPostWriteRuntime(
        run_id="run-2026-01",
        transport=fabric_transport,         # FabricWeightStreamTransport
        archive_queue=async_archive_queue,  # AsyncArchiveQueue(mode="async")
        zone_seeds={"us-west": ["seed-w1", "seed-w2"], "eu-central": ["seed-e1"]},
        max_parallel_streams=4,
        hash_alg="blake3",
    )
)

# On each SGLang / inference worker process:
configure_pre_read_runtime(
    FabricPreReadRuntime(
        run_id="run-2026-01",
        engine_agent=local_engine_agent,    # or receiver=fanout_node, release_store=store
        late_joiner_grace_s=15.0,
    )
)
```

For multi-rank distributed writes (`world_size > 1`), each rank calls
`post_write_fabric_push(ctx)` independently (zero tensor aggregation), gathers only
the small `PostWritePushResult` metadata dicts on rank 0, builds the global manifest
with `build_combined_manifest_record(rank_results)`, and commits `READY` across all
zones with `commit_fabric_release_manifest(...)`.

---

## 3. Multi-Stream Tuning & Parallel Verification

### Defeating Single-Stream Cloud Edge Throttling

Cloud edge proxies (for example, Modal single-stream reverse tunnels measured at
`~6.7 MB/s`) throttle individual TCP/WS streams well below NIC capacity.
`FabricWeightStreamTransport` and `post_write_fabric_push` stripe independent chunks
and files across a bounded pool of concurrent `yeto-fabric` `bulk` streams with warm
connection reuse while keeping `control` frames isolated.

| Flag / Setting | Default | Range | Guidance |
|---|---|---|---|
| `--rl-release-direct-stream` | `false` | bool | Opt-in master switch (keep `false` for frozen K3.1 paths). |
| `--rl-direct-stream-parallel-streams` / `max_parallel_streams` | `4` | `1..16` | Use `4`–`8` over throttled cloud proxies; `2`–`4` on high-BDP WAN links; cap at `16` to avoid NIC/gateway buffer bloat. |
| `control` `TCP_NOTSENT_LOWAT` | `64 KiB` | fixed tier | Keeps `HELLO`, `RESUME`, `CHUNK_ACK`, `RELEASE_MANIFEST`, and `READY_ACK` low-latency even when `bulk` channels are saturated. |
| `bulk` `TCP_NOTSENT_LOWAT` | `128 KiB` | fixed tier | Keeps kernel send queues bounded while sustaining multi-stream WAN throughput. |
| `--rl-release-stream-chunk-mib` | `8` MiB | `1..64` MiB | `8` MiB balances pipelining latency, `RESUME` granularity, and `256 MiB` ring-buffer occupancy (`32` chunks in flight). |
| `--rl-release-stream-fanout` | `2` | `1..8` | Binary tree (`2`) minimizes fanout depth (`ceil(log2 M)`); use `1` for strict pipeline chain on constrained NICs. |
| `engine_agent.direct_stream.max_buffer_mib` | `256` MiB | `1..1024` | Hard cap per relay node; slow children spill to `os.pread` automatically. |

### Parallel BLAKE3 / Multi-Threaded Verification (`/dev/shm` Fast Recovery)

Endorsement measurements on MI355X showed `/dev/shm` raw read bandwidth at
`19.14 GiB/s`, while single-threaded Python SHA-256 capped fast-recovery verification
at `~2.1 GiB/s`.

`yeto/rl/engine/parallel_hash.py` upgrades both `WeightFastCache` and `weight_stream`:

- **`blake3`** (preferred when the `blake3` Python wheel is installed): SIMD
  multi-threaded chunked hashing achieving `>= 10–18 GiB/s` on `/dev/shm`.
- **`sha256_parallel`** (automatic stdlib fallback): fixed-size `8 MiB` chunk
  hashing across a bounded `ThreadPoolExecutor` (default workers
  `min(8, max(2, cpu_count // 4))`), releasing the GIL per chunk without starving
  vLLM/SGLang CPU threads.
- **`sha256`** (legacy compatibility): automatically used when verifying older
  `yeto.rl.weight-fast-cache/v1` manifests that omit `digest_algo`, or when
  `--rl-release-stream-hash sha256` is explicitly requested.

Monitor `digest_algo` and `verify_gib_s` in recovery events to confirm `/dev/shm`
restarts stay near memory bandwidth.

---

## 4. WAN `late_joiner_grace_s` Protection

When an elastic sampler node finishes booting or reconnects right after a trainer
begins pushing release `rN`, an immediate `0.0` s timeout would classify the node as
`late_joiner` and trigger a redundant cross-WAN download from R2/S3 even though the
same release is seconds away over local in-pool `weight_fanout`.

| Parameter | WAN Default | LAN / Unit-Test Override |
|---|---|---|
| `--rl-direct-stream-late-joiner-grace-s` | `15.0` s | `0.0` s |
| `engine_agent.direct_stream.late_joiner_grace_s` | `15.0` s | `0.0` s |
| `FabricPreReadRuntime.late_joiner_grace_s` | `15.0` s | `0.0` s |
| `YETO_FABRIC_LATE_JOINER_GRACE_S` (env fallback) | `15.0` | `0` |

### Behavior

1. **Arrival inside grace window (`t < late_joiner_grace_s`)**: `pre_read_fabric_pull`
   (and `EngineAgent._run_direct_or_fallback_fetch`) polls for a live `DirectReleaseSession`
   on the local `FanoutNode` / receiver. As soon as the zone Seed/Relay opens the
   in-pool stream, the sampler attaches with `used_fallback=False`,
   `delivery_source="p2p_fanout"` (or `"direct_wan"`), and zero R2/S3 egress.
2. **Arrival past grace window (`t >= late_joiner_grace_s`)**: The node cleanly
   transitions to `PolicyReleaseStore` fallback with `fallback_reason="late_joiner"`.
3. **Overlap with `AsyncArchiveQueue`**: If the background R2/S3 archive upload is
   still finishing (`ReleaseIncomplete`), fallback retries with exponential backoff
   (`incomplete_retry_base_s=0.5`, `incomplete_retry_max_s=5.0`,
   `incomplete_retry_timeout_s=60.0`). If the live direct/fanout stream finishes
   `READY` during backoff, the sampler adopts the local `READY` directory immediately
   and cancels further store retries.

Tune `late_joiner_grace_s` to roughly `1.5×` the typical p95 WAN push + tree-fanout
lead time (typically `10`–`30` s across regions; `0.0` s for pure LAN or deterministic
tests).

---

## 5. R2/S3 Fallback & Operations Runbook

### Async Sidecar Archiving (`AsyncArchiveQueue`)

| Mode (`--rl-release-store-archive`) | Behavior | Late-Joiner / Fallback Safety |
|---|---|---|
| `async` (default) | Synchronous immutable `.archive-r<seq>-v<ver>/` hardlink snapshot, then non-blocking rate-limited background upload (`RELEASE.json` first, `LATEST.json` second). | **Safe** — trainer steps never wait on R2/S3; fallback retries `ReleaseIncomplete` until archive commits. |
| `sync` | Blocks release completion until R2/S3 upload and `LATEST.json` commit succeed. | **Strictest durability** — useful during bring-up or compliance audits; increases release latency. |
| `off` | Zero snapshot and zero object-store upload; emits startup warning and `archive_state="off"`. | **Risk**: late-joining or restarted samplers cannot recover missed releases from R2/S3. |

Backpressure & disk guardrails:
- `--rl-release-archive-max-pending` (default `2`) caps unarchived snapshots per trainer node.
- Under `skip_busy` backpressure or low scratch space, intermediate non-base snapshots
  are skipped while **never** evicting a protected `DeltaChain` base or a base still
  depended on by an incoming delta release.
- Failed uploads never write or advance `LATEST.json`.

### Standardized Fallback Reasons & Triage Playbook

Every object-store fallback emits one of 6 standardized `fallback_reason` values in
`rl_fabric_delta_pre_read` / `rl_engine_agent_fetched` / `rl_host_prefetch` events:

| `fallback_reason` | Trigger Condition | Automatic Runtime Action | Operator Action |
|---|---|---|---|
| `channel_down` | `yeto-fabric` gateway unreachable, reverse pool has 0 healthy `bulk` connections, or stream severed and failed to reconnect within `chunk_timeout_s`. | Trainer still enqueues `AsyncArchiveQueue`; sampler pulls release from `PolicyReleaseStore`. | Check `yeto-fabric` gateway metrics (`FabricWeightStreamTransport.fabric_metrics()`), verify mTLS cert expiry and reverse tunnel health on the affected node. |
| `chunk_corrupt` | Chunk digest mismatch exceeds `max_chunk_retries`, `RelayCorrupt` threshold hit, or post-`READY` SHA-256 verification fails. | Receiver deletes corrupt `.partial`/ready dir, blacklists corrupt relay, forces clean `from_store=True` download from `PolicyReleaseStore`. | Inspect `RelayCorruptReport` logs for the offending relay `upstream_id`; check host RAM/ECC, NIC checksum offload, or `/dev/shm` health on that node. |
| `seed_lost` | Primary Seed died (`SIGKILL`/OOM/network partition) or stalled past `seed_stall_timeout_s` and re-election exhausted `max_seed_reelections` (default `2`). | `ZoneFanoutCoordinator` first elects the highest-bitmap healthy peer in the same `pool_zone` and resumes via `RESUME`; only if no healthy Seed remains does it broadcast `FallbackDirective(reason="seed_lost")`. | Inspect Seed host memory/OOM logs; confirm `max_buffer_mib <= 256` and adequate scratch disk free space (`disk_space.check_free`). |
| `late_joiner` | Sampler came online after direct push began and no direct/fanout session appeared within `late_joiner_grace_s`. | Sampler pulls release from `PolicyReleaseStore` (retrying `ReleaseIncomplete` if async archive is still in flight). | Expected on freshly scaled-up nodes. If frequent on steady-state pools, raise `--rl-direct-stream-late-joiner-grace-s` (e.g. `15.0` → `30.0`) or check `pool_zone` registration mismatch. |
| `delta_base_missing` | Local `DeltaMirror` or SGLang worker lacks the `base_version`/`base_path` required to apply a streamed `disk-delta` or `gpu-delta` (`gap-zstd`) payload. | Receiver marks `FALLBACK_STORE` and pulls/rebuilds the full release chain from `PolicyReleaseStore`. | Verify trainer `--rl-release-delta-full-every` cadence and confirm sampler nodes retain their base checkpoint/mirror directory across restarts. |
| `timeout` | Direct stream exceeded `stream_timeout_s` (default `120` s) or made no chunk progress for `chunk_timeout_s` (default `30` s). | Receiver aborts stalled stream and falls back cleanly to `PolicyReleaseStore`. | Check cross-WAN congestion, increase `--rl-direct-stream-parallel-streams` (up to `16`), or verify `TCP_NOTSENT_LOWAT` and peer CPU load during hash verification. |

### Key Observability Signals

Track these fields across `rl_fabric_delta_post_write`, `rl_fabric_delta_pre_read`,
`rl_engine_agent_fetched`, `rl_host_prefetch`, and `rl_policy_archived`:

- **`direct_hit_rate`**: Fraction of sampler fetches served via `direct_wan` or `p2p_fanout` (target `>= 0.95` on steady-state pools).
- **`wan_bytes` vs `fanout_bytes` (`p2p_bytes`) vs `store_bytes`**: For an `M`-node `pool_zone`, verify `wan_bytes ≈ 1× release_size` and `fanout_bytes ≈ (M - 1)× release_size`, with `store_bytes == 0` on direct hits.
- **`fallback_reason` breakdown**: Alert if `channel_down`, `chunk_corrupt`, or `seed_lost` exceeds baseline; transient `late_joiner` during autoscale is normal.
- **`chunks_resumed`**: Non-zero values confirm mid-stream disconnects recovered incrementally via `RESUME` bitmaps rather than restarting from byte 0.
- **`archive_state` / `pending_count`**: Verify `AsyncArchiveQueue` drains steadily (`archived` incrementing, `pending_count <= max_pending`, `space_guard_events == 0`).
- **`digest_algo` / `verify_gib_s`**: Confirm `blake3` or `sha256_parallel` is active on `/dev/shm` fast recovery rather than falling back to single-threaded `sha256`.

### Safe Rollback Procedure

Direct streaming is purely opt-in and preserves full R2/S3 compatibility:

1. **Immediate fallback without restarting trainer**: If `yeto-fabric` experiences a
   prolonged outage while `--rl-release-store-archive async` (or `sync`) is active,
   no manual intervention is required to avoid dropped releases — samplers fall back
   automatically to `PolicyReleaseStore` (`fallback_reason="channel_down"`).
2. **Disable direct streaming permanently for a run**: Omit `--rl-release-direct-stream`
   (and remove `--custom-update-weight-post-write-path` /
   `--sglang-custom-pull-weights-pre-read-hook` from upstream Miles passthrough args,
   or set `engine_agent.direct_stream.enabled: false`). All trainers and samplers
   return immediately to the standard `PolicyReleaseStore` path with zero config
   migration.
