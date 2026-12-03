# Own-cluster examples

Templates for runs on machines you own, reached over SSH (`ssh:` islands and node
inventories). The Qwen3 templates (`run.own-trainer-*.json`, `run.own-sampler-pool.json`,
`run.fleet-own-and-cloud.json` and their inventories and sampler specs) are described in
[docs/OWN_CLUSTERS.md](../../docs/OWN_CLUSTERS.md). This file covers the Kimi K3.1 example
for our own 16 x 8 B300 cluster.

## Kimi K3.1 on 16 x 8 B300

| File | What it is |
|---|---|
| `run.own-b300-16x8-k31-262k.json` | K3.1-Pro full-parameter agentic async GRPO at 262k: one buffer trainer on all 16 nodes, NC MI355X samplers. |
| `inventory.own-b300-16x8-k31.yaml` | The 16 trainer nodes. Values that are known only once the machines arrive are marked `PLACEHOLDER`. |

The samplers, the pool and the algorithm spec are the customer kit's files in
[examples/k31](../k31): `pool.nc-mi355x-agentic-262k.json`,
`sampler-spec.nc-mi355x-vllm-agentic-262k.json` and `algorithm-spec.async-age12.json`. The
bare-metal runbook [docs/K31_BARE_METAL_B300.md](../../docs/K31_BARE_METAL_B300.md) applies
section by section (image, weights copy, preflight, dry run, monitoring). It is written for
6 nodes; the formulas it gives (rank to stage, NCCL pairs) work for 16.

### Layout

| Item | Value |
|---|---|
| Trainable experts | 256 per MoE layer (92 MoE layers) |
| Parallelism | PP4 x TP8 x CP4 x EP32, DP 1. The TP x CP group (32 GPUs) spans the four nodes of a stage, so `--rl-allow-cross-node-tp` is set. |
| Pipeline split | 23/23/23/24 (`--decoder-first-pipeline-num-layers 23 --decoder-last-pipeline-num-layers 24` in `YETO_MILES_TRAIN_EXTRA_ARGV`). 93 decoder layers do not divide evenly over PP4, so Megatron needs the split flags. |
| Rank placement | `stage = rank // (128 / 4)`: nodes 0-3 run stage 0, nodes 4-7 stage 1, nodes 8-11 stage 2, nodes 12-15 stage 3. |
| Context | `--seq-len 262144`, `--rl-max-tokens-per-gpu 65536` (= seq-len / CP). |
| GPU memory (estimate) | The busiest stage peaks at about 97 GiB allocated per GPU, below the 166 GiB that ran without expandable segments, so `PYTORCH_CUDA_ALLOC_CONF` is not set. |
| Host memory (estimate) | About 1,055-1,146 GiB per node with full optimizer offload: the four stage-3 nodes (24 layers) need the most, about 1,146 GiB; node 0 about 1,128 GiB (its 64 GiB sample-buffer read-ahead included). The estimate is extrapolated beyond the largest measured point; check it on the first step (`/proc/meminfo` on node 0 and on a stage-3 node). |
| Releases | Every node writes and uploads its own share (no `--rl-release-delta-full-every`): about 413 GB per release, about 96 s to upload from 16 nodes and about 289 s to download, so a sample trails the trainer by about 8 versions at `--rl-release-every 6`, within `--rl-max-policy-age 12`. |
| Fixed configuration | `--inner-lr 1e-6`, `--rl-loss score_centering` with TIS (clip 2.0), R3 with top-128 log-probs, compaction on in the sampler spec. |

The dry run prints every estimate (`kimi_k31_full.memory`, `k31_release_lag` in the plan)
and refuses a configuration that does not fit. For example, 512 experts on 2048 GiB nodes
is refused by the host memory check.

### 1. Build the 256-expert selection for EP32

The selection file sets the trainable experts and their slot order for the run's EP size.
Build it with `--ep-size 32` (equal to `--expert-parallel`).

From the routing of your own rollouts (recommended; payloads are sample-buffer group files
of a run with R3, see runbook section 7):

```
python -m yeto.rl.adapters.miles.models.partial_experts.selection --model kimi_k31 \
  --num-experts 896 --num-trainable 256 --ep-size 32 --moe-layer-offset 1 \
  --payload formal-payloads/* --output expert_selection.256.ep32.json
```

Without routing statistics (uniform, for smoke runs):

```
python -m yeto.rl.adapters.miles.models.partial_experts.selection --model kimi_k31 \
  --num-experts 896 --num-trainable 256 --ep-size 32 --moe-layer-offset 1 \
  --mode uniform --num-moe-layers 92 --output expert_selection.256.ep32.json
```

Check it:

```
python -m yeto.rl.adapters.miles.models.partial_experts.selection --validate expert_selection.256.ep32.json
```

The output must show `"layers": 92` and `"ep_size": 32`. The trainable count must be a
power of two that EP divides, below 896 (32, 64, 128, 256 or 512 at EP32). A file built for another EP
size with the same trainable set can be re-derived with
`--input <file> --ep-size 32 --output expert_selection.256.ep32.json`. Put the file's
`sha256` into the sampler spec's `expert_selection_sha256`.

### 2. Fill the placeholders

- The run config: `<run>`, `<bucket>`, the store, the NC accounts, the sandbox host and the
  other angle-bracket values, as in the customer kit (runbook section 10.2);
  `<inventory.own-b300-16x8-k31.yaml>` and `<expert_selection.256.ep32.json>` with the
  paths of the two files above.
- The inventory: every line marked `PLACEHOLDER`. `host_memory_gib` defaults to 2048: set
  the measured value of the machines (`free -g`); the dry run compares it with the host
  estimate. `fabric` defaults to `ib`; on RoCE set `roce` and the RoCE variables.
  `scratch_min_free_gib` is not set: the preflight derives the scratch floor from the
  release size.

### 3. Check

```
yeto run up --config run.own-b300-16x8-k31-262k.json --dry-run
```

It must exit 0 with 16 nodes and 128 GPUs in the plan and no memory or release-lag
refusal or warning. Then run the cluster preflight (runbook section 9: 16 nodes are 120
`ib_write_bw` pairs in 15 rounds) and start the run without `--dry-run`.
