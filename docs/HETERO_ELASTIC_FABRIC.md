# Heterogeneous Shape-Free Full-Parameter DiLoCo & SSH Bidirectional Elastic Fabric

This document covers operating Yeto's heterogeneous RL compute fabric across:

1. **Cross-island heterogeneous-shape full-parameter Decoupled DiLoCo** (`layout_mode: shape-free`), allowing training islands with different TP/PP/EP/CP/DP topologies and node counts (e.g., own `4×8 B200` `TP=2/PP=2/EP=4` + cloud `8×4 H200` `TP=4/PP=1/EP=2`) to join one full-parameter DiLoCo syncer session over `yeto-fabric` mTLS.
2. **Own bare-metal SSH bidirectional elastic pools** (`rollout <-> trainer`, e.g. `1T4R <-> 2T3R`), dynamically shifting bare-metal GPUs between inference sampling and training with zero dropped trajectories, GPU VRAM zeroing verification, lease fencing, and published policy checksum validation.
3. **Cross-vendor heterogeneous sampler composition**, pairing own NVIDIA SSH elastic clusters with external AMD MI355X or cloud SGLang/vLLM sampler pools over `yeto-fabric` delta transport under unified `xhw_guard` and 18 breakers.

---

## 1. Shape-Free Full-Parameter DiLoCo (`layout_mode: shape-free`)

### Default Zero-Drift Guarantee
`layout_mode` defaults strictly to `shape-bound`. When omitted (or explicitly `shape-bound`), existing full-parameter DiLoCo sessions, `diloco-multinode-island-sync` contracts, customer K3.1 configs, and `yeto run up --dry-run` plans are unchanged byte-for-byte.

### Enabling `shape-free` in `run.json`

Declare `layout_mode: "shape-free"` and the session-wide `shape_free_granularity` under `fleet`, plus each island's parallel shape:

```json
{
  "fleet": {
    "layout_mode": "shape-free",
    "shape_free_granularity": {
      "tp_units": 4,
      "expert_classes": 8,
      "dense_groups": 4,
      "split_layers": true
    },
    "num_experts": 16,
    "trainer_argv": [
      "--training-mode", "rl",
      "--tuning", "full",
      "--rl-sync-preset", "decoupled",
      "--rl-checkpoint-store", "s3://<bucket>/runs/<run>"
    ]
  },
  "islands": [
    {
      "name": "own-b200-elastic",
      "trainer": {
        "gpu": "ssh:4x8xb200",
        "usd_per_h": 0,
        "parallel": {"tp": 2, "pp": 2, "ep": 4, "world_size": 32}
      },
      "samplers": ["..."]
    },
    {
      "name": "cloud-h200",
      "trainer": {
        "gpu": "modal:8x4xh200",
        "usd_per_h": 96.0,
        "parallel": {"tp": 4, "pp": 1, "ep": 2, "world_size": 32}
      },
      "samplers": ["..."]
    }
  ]
}
```

Or via canonical CLI flags on `yeto launch`:
- `--rl-sync-layout shape-free` (default: `shape-bound`)
- `--rl-sync-shape-free-tp-units 4`
- `--rl-sync-shape-free-expert-classes 8`
- `--rl-sync-shape-free-dense-groups 4`
- `--rl-sync-shape-free-split-layers` (required when any island uses `PP > 1`)

### Fail-Closed Preflight Compatibility Rules
Before any GPU process launches, `yeto.rl.engine.shape_free_preflight.validate_fleet_shape_free` (wired into `yeto run up --dry-run` via `yeto.rl.up_fleet.shape_free_problems`) rejects any island violating:

| Constraint | Requirement | Failure Behavior |
|---|---|---|
| Tensor Parallelism | `TP \| tp_units` | Refused naming island and actual `TP` vs `tp_units` |
| Expert Parallelism | `EP \| expert_classes` and `expert_classes \| num_experts` | Refused naming island and divisibility mismatch |
| Pipeline Parallelism | `PP > 1` requires `split_layers = true` | Refused naming island requiring `split_layers=true` |
| Expert TP | `ETP == 1` | Refused naming island with `ETP != 1` |
| Cross-Island Granularity | All islands must declare identical `Granularity` | Refused at preflight and syncer `JOIN` handshake |

### How Global Hashing & Local Owner Write-Back Work
- `packages/yeto-miles-plugins/yeto_miles_plugins/shape_free_hook.py` inspects each Megatron rank's trainable parameters — including global layer/expert names, `partition_dim`, and packed `partition_sizes` (e.g., GatedDeltaNet / Mamba `in_proj`) — and emits engine-neutral `RankParameters`.
- `shape_free_layout` constructs global unit specs and computes a deterministic layout SHA-256 independent of each island's TP/PP/EP/DP shape. Only this global layout hash enters the syncer `JOIN` handshake over `yeto-fabric` mTLS.
- Owner assignments remain island-local and byte-balanced; on write-back, each island's owner writes merged outer bytes back to all DP replicas and cross-TP dense holders so every rank stays bit-identical.

---

## 2. Own SSH Bare-Metal Bidirectional Elastic Pool (`2T3R <-> 1T4R`)

### Architecture
`yeto/launch/convertible_pool.py` exposes a pluggable `ConvertibleBackend` protocol:
- `ModalConvertibleBackend`: preserves existing Modal (`modal-volume://` / `s3://`) convertible pools unchanged.
- `SshConvertibleBackend` (`yeto/launch/ssh_convertible_pool.py`): orchestrates bare-metal SSH clusters for lossless bidirectional `rollout <-> trainer` conversion while keeping `yeto/spare-node-rollout-reuse` one-way preemption 100% compatible.

### Mandatory Admission Requirements (Fail-Closed)
1. **Shared `lease_store`**: The SSH node inventory YAML **must** declare top-level `lease_store: s3://...` (or shared directory / `file://`). Missing `lease_store` fails closed at preflight to prevent cross-run conflicts.
2. **Non-preemptible trainer-class hardware & `fabric_group`**: Convertible nodes must be non-spot, match trainer precision, share homogeneous hardware (`device_family`, `cpu_arch`, `card`, `cards_per_node`, `runtime`), and satisfy RDMA `fabric_group` clique placement for `max_trainers >= 2`.
3. **Unconditional rollout floor (`rollout_capable_nodes >= 1`)**: Both preflight and the live scheduler unconditionally refuse converting the last rollout-capable node (`hold:last_rollout_node` / `LastRolloutNodeError`) and emit a structured decision event.

### Bidirectional Transition State Machine

#### `rollout -> trainer` (e.g., `1T4R -> 2T3R`)
1. **Drain (`EnginePool.drain_engine`)**: Marks the target engine `DRAINING` and runs `turn_cut` (default) or `graceful_drain`. In-flight calls finish or fail over to healthy `UP` peers with **0 dropped trajectories**; marks engine `left` in `EngineRegistry`.
2. **Deterministic Container Stop (`SshEngineOps`)**: Stops only deterministic `yeto-engine-<id>` and dual reverse-tunnel containers (`yeto-engine-tunnel-vllm-*`, `yeto-engine-tunnel-agent-*`). Never runs fuzzy `pkill` or touches unrelated host processes.
3. **GPU VRAM Zeroing Check**: Runs `island_spares.gpu_idle_check_script` + `parse_gpu_idle_check` confirming 0 compute processes and VRAM <= `gpu_idle_max_mib` (default 512 MiB).
4. **Atomic Lease Handoff (`NodeLeases`)**: Updates lease metadata atomically to `purpose=trainer, preemptible=false`.
5. **Trainer Scale-Up / Resume**: Launches deterministic trainer container `yeto-<run>-<island>-inc<k>-r<rank>` resuming from the latest checkpoint.

#### `trainer -> rollout` (e.g., `2T3R -> 1T4R`)
1. **Safe Cut-Point**: Waits for the trainer's current step / checkpoint boundary.
2. **Deterministic Trainer Stop**: Gracefully stops the releasing node's deterministic trainer container.
3. **GPU VRAM Zeroing Check**: Verifies 0 compute processes and free VRAM.
4. **Atomic Lease Handoff**: Updates lease metadata to `purpose=engine, preemptible=true`.
5. **Deterministic Engine Start**: Launches `yeto-engine-<id>` + dual tunnels.
6. **Published Policy Checksum Validation**: Loads the latest published policy release and compares the engine weight checksum against `policy-releases/LATEST.json` (`engine_checksum` / `sha256`). Any mismatch **refuses `EnginePool` admission**.
7. **Re-Admission (`UP`)**: Marks the engine `UP` in `EnginePool` / `EngineRegistry`.

#### Fault Quarantine & Zero Lease Leaks
If any phase times out or fails verification (residual VRAM, stop failure, checksum mismatch):
- Runs deterministic container cleanup for the node's containers only (recording any `owed` stop if unreachable).
- Writes quarantine records to both the run store (`fleet/nodes/<name>/quarantine.json`) and shared `lease_store` (`nodes/<name>/quarantine.json`) until cleared by `yeto cluster release-node <name>`.
- Releases the node's lease handle cleanly (zero lease leaks) and transitions only the faulted node to `FAILED` without disrupting healthy peers.

### Hysteresis Watermarks & Anti-Oscillation (`yeto/rl/engine/convertible.py`)
Configure `HysteresisConfig` (via `ssh_elastic` in `run.json`, which `yeto run up` forwards as `--rl-ssh-elastic-config <json>` to `yeto launch`):
- `scale_up_backlog` / `scale_down_backlog`: Separate thresholds with a strict deadband (`scale_down_backlog < scale_up_backlog`) preventing thrashing around a single threshold.
- `min_dwell_s`: Minimum cooldown between consecutive conversions (`hold:min_dwell_s`).
- `min_rollout_nodes`: Floor on active rollout nodes (unconditionally `>= 1`).
- `min_trainers` / `max_trainers`: Bounds for elastic ratios such as `1T4R <-> 2T3R`. Note that `TrainerLoop` (`SshConvertibleGate`) manages one convertible `RemoteTrainerLifecycle` slot (`0T -> 1T` in an all-convertible pool, or permanent `1T + 1 convertible = 2T3R`), while multi-convertible-slot scaling (`max_trainers >= 2` simultaneous convertible trainers) is orchestrated directly via `SshConvertibleBackend` + `ConversionScheduler`.

Example per-island `ssh_elastic` config in `run.json`:

```json
{
  "name": "own-b200",
  "trainer": {"gpu": "ssh:1x8xb200", "usd_per_h": 0},
  "ssh_elastic": {
    "inventory": "inventory.own-b200-5x8.yaml",
    "min_trainers": 1,
    "max_trainers": 2,
    "min_rollout_nodes": 1,
    "scale_up_backlog": 4,
    "scale_down_backlog": 1,
    "min_dwell_s": 60,
    "drain_mode": "turn_cut",
    "drain_timeout_s": 30
  },
  "samplers": ["..."]
}
```

### Fleet Budget Accounting
`yeto run up --dry-run` computes SSH elastic hourly cost once across the cluster's physical nodes (avoiding double-counting when nodes shift roles between `1T4R` and `2T3R`), using `ssh_elastic.usd_per_node_hour` or the inventory's `price_per_card_hour * cards_per_node`. When `ssh_elastic` is omitted, budget output is unchanged byte-for-byte.

---

## 3. Cross-Vendor Hetero Composition (`yeto-fabric` + `xhw_guard` + Breakers)

Own SSH NVIDIA B200/B300 elastic clusters can coexist in the same run with external cross-vendor sampler pools (e.g., AMD MI355X vLLM/SGLang or cloud spot pools):
- **Weight Distribution**: `yeto-fabric` dual-tier mTLS transport (`control` 64 KiB + `bulk` 128 KiB `TCP_NOTSENT_LOWAT`) pushes BF16 delta releases (`release_delta`) once per `pool_zone` with automatic object-store delta replay fallback on `FabricStreamNonDeliveryError`.
- **Cross-Vendor Numerics Guard (`xhw_guard`)**: Enable `YETO_RL_XHW_GUARD=...` so per-source log-prob `abs_diff`, KL, and clip fraction are tracked separately per hardware/engine source (e.g. `B200|sglang` vs `MI355X|vllm`). A drifting external pool is quarantined independently without halting the local SSH elastic pool.
- **Unified Breakers & Fault Isolation**: External pool outages (`pool.unreachable`, `pool.engine_stall`, `FabricStreamNonDeliveryError`) isolate to the affected external pool while local SSH nodes sustain training and elastic scaling (`1T4R <-> 2T3R`) uninterrupted. Upon reconnection, the external pool replays missed deltas, validates the manifest checksum, and re-enters `EnginePool` automatically.

---

## 4. Verification Commands

```bash
# Shape-free DiLoCo wiring + preflight tests
PYTHONPATH=. python -m pytest tests/rl/test_shape_free_diloco_wiring.py -v

# SSH bidirectional elastic pool + hysteresis + fleet preflight tests
PYTHONPATH=. python -m pytest tests/rl/test_ssh_bidirectional_elastic_pool.py -v

# End-to-end heterogeneous shape-free + SSH 1T4R<->2T3R + AMD MI355X fabric simulation
PYTHONPATH=. python -m pytest tests/rl/test_hetero_shape_free_and_ssh_elastic.py -v
```
