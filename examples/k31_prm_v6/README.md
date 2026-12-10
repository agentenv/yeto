# Kimi K3.1 PRM-V6 4-Wave Orchestrator on 8x8 NVIDIA B200 Cluster

This directory provides the declarative orchestration plan and operational workflow for training the Kimi K3.1 PRM-V6 model across 8 nodes of 8x NVIDIA B200 GPUs (64 GPUs total) connected via 8x400G NDR InfiniBand in a 1:1 PIX direct topology.

---

## 1. Architectural Overview

The PRM-V6 training process is structured into 4 sequential waves (64 active memory banks per wave, covering all 256 banks) followed by Stage 5 global merge, audit, and subset tempering.

```text
[Stage 1: 1x8 B200 Qwen3-30B-A3B Gate] -> [Stage 2: 8x8 B200 K3.1 500-Step Gate & 4x64 Partition Table]
       |
       v
+---------------------------------------------------------------------------------------------------+
| Wave w in {1, 2, 3, 4} (Default 100B CPT + 1.0B OPD per wave, elastic token budget support):      |
|   Step w.1 [64 GPUs: 8x8 torchrun CPT]                                                            |
|     - Wave 1: 50% Fill (frozen pre_attn) -> 50% Polish (unfrozen 16-layer pre_attn)               |
|     - Wave 2..4: assert sha256(pre_attn) == SEALED_PRE_ATTN_SHA256; train only Banks [64(w-1)..64w-1]|
|   Step w.2 [Host Parallel Export] -> /workspace/prm_waves/wave_{w}_int4_g32/ (311 GB + SHA-256)   |
|   Step w.3 [Clean Morph Switch: 64-GPU Trainer -> 4 x (2x8 B200) Parallel SGLang HBM Samplers]    |
|     - Stratified Bank Prompt Dispatcher: sample 1.0B OPD tokens (each active Bank >= 15M tokens)  |
|     - Export trajectories + MoE R3 + prm_routing to /workspace/prm_waves/wave_{w}_opd_rollouts/   |
|   Step w.4 [Clean Morph Switch: 4 Samplers -> 64-GPU White-Box OPD Trainer]                       |
|     - --freeze-mem-dense-opd + zero sparse optimizer + replay (prm_routing, Student R3)           |
|   Step w.5 [Wave Acceptance & Seal]                                                               |
|     - Verify per-mode & p95 Bank D_KL <= 0.030; re-export post-OPD wave_{w}_int4_g32/             |
|     - If w == 1: compute & lock SEALED_PRE_ATTN_SHA256; archive meta & wipe /tmp/data wave ckpt   |
+---------------------------------------------------------------------------------------------------+
       |
       v
[Stage 5: Merge 256 Banks (1.243 TB) -> Global 256-Bank D_KL Audit -> Auto 30-min Subset Tempering if any Bank > 0.030 -> 2x8 B200 ddr5_offload Final Serve Check]
```

---

## 2. Configuration Schema (`wave_plan.yaml`)

### Cluster Section
- `cluster.num_nodes`: Number of physical host nodes (`8`).
- `cluster.gpus_per_node`: GPUs per node (`8`).
- `cluster.total_gpus`: Total GPUs across cluster (`64`).
- `cluster.gpu_type`: GPU model identifier (`"B200"`).
- `cluster.hbm_per_gpu_gib`: High-bandwidth memory per card in GiB (`179.0`).
- `cluster.interconnect`: Network fabric specification (`"8x400G NDR InfiniBand (1:1 PIX)"`).
- `cluster.storage.local_nvme_dir`: High-speed local NVMe mount point (`/tmp/data`, 2.4 TB capacity).
- `cluster.storage.workspace_shared_dir`: Distributed shared filesystem mount point (`/workspace`, 5.0 TB JuiceFS).

### Schedule Section
- `schedule.total_reserved_cpt_tokens`: Total reserved CPT tokens (`400000000000` = 400B).
- `schedule.total_reserved_opd_tokens`: Total reserved OPD tokens (`4000000000` = 4B).
- `schedule.projected_days_min`: Lower bound of projected schedule (`20.0` days).
- `schedule.projected_days_max`: Upper bound of projected schedule (`23.0` days).
- `schedule.backup_interval_hours`: Frequency of neighbor-node snapshot backup (`12.0` hours).

### Gates Section
- `gates.stage1_attestation_path`: Path to signed Stage 1 attestation JSON.
- `gates.stage2_attestation_path`: Path to signed Stage 2 attestation JSON.
- `gates.kl_acceptance_threshold`: Upper threshold for D_KL divergence acceptance (`0.030`).

### Waves Section (`wave_1` through `wave_4`)
- `wave_id`: Integer wave identifier (`1`, `2`, `3`, `4`).
- `banks`: Bank range list `[start, end]` (e.g., `[0, 63]` for Wave 1, `[64, 127]` for Wave 2).
- `cpt_tokens_budget`: Allocated CPT token count for this wave (`100000000000` = 100B).
- `opd_tokens_budget`: Allocated OPD rollout token count for this wave (`1000000000` = 1.0B).
- `fill_fraction`: Fraction of CPT budget run with frozen pre_attn (`0.50` in Wave 1, `1.00` in Waves 2-4).
- `data_manifest_uri`: Storage URI for pre-tokenized uint32 dataset shards.
- `active_banks_count`: Active banks count for this wave (`64`).
- `freeze_pre_attn_during_fill`: Whether pre_attn is frozen during the initial fill phase (`true` for Wave 1).
- `seal_pre_attn_after_opd`: Whether to lock SEALED_PRE_ATTN_SHA256 after Wave 1 acceptance (`true`).
- `enforce_sealed_pre_attn`: Whether to strictly assert pre_attn SHA-256 before and after training (`true` for Waves 2-4).

### Stage 5 Section
- `stage5.merge_target_dir`: Target directory for merging all 256 bank archives (`/workspace/prm_final/merged_256_banks_int4_g32`).
- `stage5.global_kl_threshold`: Global audit acceptance threshold (`0.030`).
- `stage5.tempering_max_banks`: Maximum cold/interference bank subset capacity for targeted tempering (`64`).
- `stage5.tempering_duration_minutes`: Allocated duration for targeted subset tempering (`30.0` minutes).
- `stage5.final_serving_mode`: Final serving validation configuration (`"2x8 B200 ddr5_offload"`).

---

## 3. Strict Operational & Process Safety Contract

### Strict Zero Fuzzy Kill Invariant
The cluster management system enforces exact-PID lifecycle tracking via `PIDSessionManager`:
- Every distributed worker process writes its `{node_id, role, boot_id, pid, child_pids, expected_argv0_substr, started_at}` into atomic `/tmp/data/yeto_prm_state/active_pid.json`.
- Before sending any signal, the manager verifies that `/proc/sys/kernel/random/boot_id` matches the recorded `boot_id` and `/proc/<pid>/cmdline` contains `expected_argv0_substr`.
- Signals are sent ONLY to individual verified PIDs (SIGTERM followed by SIGKILL after grace period).
- GPU VRAM is polled via `nvidia-smi` until all 8 GPUs show zero compute processes and VRAM < 500 MiB.
- No broad pattern-matching process termination commands are ever permitted.

---

## 4. Execution Workflow

### Step 1: Stage 1 MoE Gate (Single Node, 8xB200)
Run the candidate selection gate evaluating `reverse_kl`, `forward_kl`, and `jsd` on `Qwen3-30B-A3B`:
```bash
python -m yeto.prm_v6.stage1_moe_gate \
    --model Qwen3-30B-A3B \
    --hardware 8xB200 \
    --output /workspace/prm_attestations/stage1_attestation.json
```
Enforces:
- `<think>` mean length drift within `+/- 5%` (`abs(student - teacher) / teacher <= 0.05`).
- General reasoning non-inferiority against baseline.
- Target domain uplift over baseline.

### Step 2: Stage 2 K3.1 500-Step Calibration Gate (64 GPUs, 8x8 B200)
Run the 500-step production calibration gate verifying all 4 invariants:
```bash
python -m yeto.prm_v6.stage2_k31_calibration \
    --config examples/k31_prm_v6/wave_plan.yaml \
    --output /workspace/prm_attestations/stage2_attestation.json
```
Verifies:
1. Frozen backbone mixed-precision `L27 dX` cosine similarity `>= 0.999` (with optional `--allow-bf16-dx-fallback`).
2. `Hyb1+3` `M = 256` router fit (`active_banks >= 64`, `max/mean <= 2.5`, and 4x64 disjoint partition table).
3. 7.43 GB pointer-swap zero-copy Teacher `max |Delta_logit| == 0.0`.
4. 500-step sustained run with zero OOM, peak HBM `<= 175 GiB`, peak cgroup RAM `< 2.40 TiB`, and projected schedule between `20-23 days`.

### Step 3: Run Wave Orchestrator
Launch or resume the idempotent wave state machine:
```bash
python -m yeto.prm_v6.wave_orchestrator \
    --plan examples/k31_prm_v6/wave_plan.yaml \
    --state-file /tmp/data/yeto_prm_state/state.json \
    --pre-attn-file /workspace/prm_models/k31_pro/pre_attn.pt
```

### Step 4: Crash Resume & Neighbor Backup Recovery
If any single node encounters disk loss or interruption, the orchestrator automatically identifies the cluster-wide consistent step across all 64 shards, restores the missing shard from neighbor backup with SHA-256 validation, and resumes seamlessly:
```bash
python -m yeto.prm_v6.wave_orchestrator \
    --plan examples/k31_prm_v6/wave_plan.yaml \
    --state-file /tmp/data/yeto_prm_state/state.json \
    --resume-from-backup
```
