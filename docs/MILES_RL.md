# Miles RL

Miles RL runs causal-language-model reinforcement learning inside independent
Miles islands and uses Yeto to synchronize their complete LoRA policies. Miles
owns SGLang rollout, reward evaluation, GRPO, and Megatron local training. Yeto
owns the cross-island LoRA boundary, the authoritative global checkpoint,
recovery identity, finalization, and PEFT export.

Two explicit synchronization presets are available:

| preset | role | global synchronization |
| --- | --- | --- |
| `strict-avg` | default correctness baseline | one complete LoRA fragment; every island waits for full-roster equal-weight FedAvg after every local round |
| `decoupled` | Decoupled DiLoCo RL | deterministic multi-fragment LoRA; local RL continues while exact-base fragment rounds are in flight |

Both presets merge the canonical LoRA layout. Full-parameter training uses
`--rl-sync-preset full-parameter` (whole-model fragments; `--tuning full` may
be given explicitly, and the preset alone already selects full parameter
mode), whose `--rl-sync-full-parameter-rounds async` profile is the
asynchronous multi-fragment counterpart of `decoupled`; `sao-streaming-full`
syncs a full actor and critic.

The full-parameter preset needs the island layout's hash
(`--rl-parameter-layout-sha256`, with `--fragments` equal to that layout's
fragment count). A Miles run may pass `--rl-parameter-layout-sha256 auto`
instead (opt-in; an explicit hash and a missing hash behave as before). Then no
frozen hash is checked on the island: every island prints the layout it
observes (`[yeto-layout-auto] {...}`, before its HELLO) and records it on its
tape (`rl_full_parameter_layout_bound`). The syncer binds the layout of the
first HELLO, refuses an island with another layout at its HELLO, and a resume
verifies the checkpoint's layout. The recorded `parameter_layout_sha256` can
be pinned in a later run: the HELLO is the same either way. The fragment count
stays explicit. verl plans its layout offline
(`python -m yeto.rl.adapters.verl.full_parameter_plan`) and does not take
`auto`.

Selecting `decoupled` is intentional. The launcher never infers it from the
model, island count, or generic DiLoCo flags.

The training objective (GRPO family, mismatch corrections, policy-loss
variants, critic algorithms) is described in
[RL_ALGORITHMS.md](RL_ALGORITHMS.md).

## Supported Boundary

The supported model and runtime contract is deliberately narrow:

| dimension | supported value |
| --- | --- |
| model | causal language model |
| tuning | LoRA (`strict-avg`, `decoupled`); full parameters (`--tuning full`) with the `full-parameter` or `sao-streaming-full` preset, `decoupled` (routed to `full-parameter` async rounds, see [Routing by trainable form](#routing-by-trainable-form)), or on a `--rl-single-island-no-sync` island |
| learner | pinned Miles with Megatron-Core |
| rollout | colocated SGLang (`--rl-placement fixed-partition` is also available for LoRA and is used by the multi-node and elastic paths) |
| optimization | GRPO plus the declared GRPO-family mechanisms (see [RL_ALGORITHMS.md](RL_ALGORITHMS.md)); critic algorithms (PPO, VAPO, SAO, CompactionRL) run on a single island without outer sync only |
| island size | one or more nodes and one or more GPUs per node |
| parallelism | the recipe sets TP/PP (the multi-node and Flash-Next profiles use TP > 1); canonical LoRA export and apply work at any TP/PP (see [LoRA under model parallelism](#lora-under-model-parallelism)); dense EP = 1; MoE EP may divide the island world size, with routed-expert LoRA on the generic recipe (see [Routed-expert LoRA](#routed-expert-lora)) |
| membership | fixed logical island IDs `0..M-1`, `M >= 1` |
| wire format | f32 |
| global weighting | complete roster, equal learner weight |

Model support follows the tensor contract rather than a Yeto model-name list.
The pinned Miles/Megatron-Bridge/PEFT stack must be able to load the model,
create canonical LoRA, map every trainable adapter tensor to standard PEFT
names and shapes, and apply those tensors on every trainer rank. Unsupported
models fail during initialization instead of selecting a model-specific
fallback.

The following remain outside this boundary:

- critic LoRA (`critic.param_mode=lora` is refused) or diffusion RL;
- expert LoRA with shared or shared-outer factors (`--experts-shared-outer-loras`)
  behind the syncer, and routed-expert LoRA on SequentialMLP experts at EP > 1;
- trajectory migration across policy snapshots;
- same-fragment stale updates, dynamic quorum, or learner weighting;
- RDA, IsoLoCo, HeLoCo, delta correction, or broadcast blending;
- optimizer-moment federation;
- Miles' experimental fault-tolerant actor path;
- a cross-island controller, a storage system, or a generic recovery
  framework. (The read-only fleet dashboard, [DASHBOARD.md](DASHBOARD.md),
  exists and is not part of the RL contract.) An island-local, Yeto-side
  reconfiguration controller is allowed: it drives the island's own port verbs
  (rollout pool resize, `TrainerGroup.save_cut`/`restore_cut`/same-shape
  rebuild) at safe points and journals them; it does not control other islands
  and is not a general recovery framework. It is opt-in (`--rl-elastic`, see
  [Elastic reconfiguration](#elastic-reconfiguration)).

Local PPO and CyberGym-specific features are separate from this integration.
Miles custom generation and reward callables can still use existing tool or
environment runtimes without Yeto defining another trajectory format.

## Runtime Ownership

```text
                  complete policy snapshot
                           |
              +------------+------------+
              |                         |
       Miles island 0             Miles island 1       ... M
       SGLang rollout              SGLang rollout
       reward + GRPO               reward + GRPO
       Megatron train              Megatron train
              | canonical LoRA delta      |
              +------------+------------+
                           |
                    Yeto Rust syncer
             exact base, full roster, checkpoint
```

Miles remains responsible for rollout generation, complete GRPO groups,
reward and advantage computation, the local optimizer and scheduler, and the
normal trainer-to-SGLang weight publication. Yeto never implements a second
rollout or reward engine.

The Miles boundary provides:

- canonical replicated-LoRA export and apply on every Megatron rank;
- a post-train, pre-SGLang-publication external synchronization hook;
- preservation or reset of LoRA optimizer state as requested by that hook;
- a stop result from the hook that takes effect only after Miles completes one
  full `update_weights()` publication;
- normal final hook cleanup after the loop exits.

Native Miles and `strict-avg` keep their bounded rollout loops. Only the
`decoupled` external-sync path runs until the authoritative final cut asks it
to stop.

## LoRA under model parallelism

With TP > 1 or PP > 1 the state plugin uses Megatron-Bridge for everything
except the per-rank FP32 write:

- export: Bridge's collective `AutoBridge.export_adapter_weights` gathers each
  adapter over TP and broadcasts it over PP from the FP32 masters; the main
  rank keeps the complete PEFT tensors;
- binding names: Bridge's collective-free `local_hf_param_specs`, so a PP
  stage that resolves only its own adapters enters no PP collective (uneven
  stages hold different adapter counts);
- apply: every rank takes its shard of the canonical FP32 tensor locally,
  split the way Bridge's `hf_to_megatron` would (`_local_hf_sharding` and the
  mapping's TP rank), but without its scatter's cast to the bf16 model dtype,
  so the FP32 master holds the canonical value bit for bit.

`tests/test_rl_lora_parallel.py` runs this on gloo ranks over real
Megatron-Core and Megatron-Bridge (TP2, PP2 with uneven stages, TP2xPP2,
TP2xDP2): the export matches the single-rank names and shapes, and
apply-then-export is bit-exact FP32.

## Routed-expert LoRA

On the generic recipe, `--lora-targets all-linear` on a mixture-of-experts
model adapts attention, dense and shared-expert projections and every routed
expert, one adapter per expert (Miles builds Bridge's grouped-expert adapter
with `share_expert_adapters=False`, the layout SGLang serves). Canonical names
are the per-expert PEFT names
`model.layers.L.mlp.experts.E.{gate,up,down}_proj.lora_{A,B}.weight`; routers
are never adapted.

- Offline layout (`yeto.rl.lora_layout`), from the model built with empty
  weights: every `nn.Linear` gets PEFT's pair (`lora_A [r, in]`,
  `lora_B [out, r]`), and each fused `experts.gate_up_proj` /
  `experts.down_proj` block one pair per expert. `get_peft_model` itself is not
  used here: its Transformers-5 target conversion wraps the fused experts as one
  stacked parameter (PEFT's `target_parameters` layout, not Bridge's) and, on
  DeepSeek-V3 / GLM-4.5 layouts, drops the dense and shared-expert MLPs. The
  island's first export through Bridge must match the offline layout.
- Export and apply: each local expert has its own binding and global name
  (expert `ep_rank * local_experts + i`). Bridge's collective export gathers the
  grouped-expert adapters over EP, so the main rank assembles the policy, and
  every EP rank applies only its own experts, without a collective.
- Limits (checked at launch and in the state plugin): expert tensor parallel
  size 1, grouped-GEMM experts under EP, BF16 experts (no fp8/fp4), no capacity
  padding, one adapter per expert (no shared or shared-outer factors), and HF
  checkpoints with one tensor per expert. A synced island refuses a canonical
  LoRA above 8 GiB in FP32; larger trainable states belong on the
  full-parameter stack.

## Canonical LoRA Identity

Every trainable LoRA tensor is represented as contiguous CPU f32 in
deterministic PEFT name order. A canonical tensor spec contains name, shape,
dtype, and numel. Base-model revision, effective LoRA-config hash, and the
canonical layout hash bind the state to one model contract.

Multi-fragment RL separates two identities:

- `canonical_layout_hash` identifies the complete Miles/Yeto tensor schema and
  does not change with the fragment count;
- `sync_layout_fingerprint` identifies fragment membership, order, shapes,
  numel, and AVG merge modes, and is used by protocol HELLO and the syncer
  checkpoint.

For `decoupled`, tensors are sorted by `(-numel, name)` and placed into the
currently smallest of `P` bins, with fragment ID breaking ties. Every tensor
appears exactly once and every fragment uses AVG. The learner and exporter use
the same builder, so an altered order or membership fails by fingerprint.

## Strict-AVG

At committed policy version `v`, every island performs:

1. Apply the complete global LoRA to Megatron and SGLang.
2. Generate complete groups whose recorded weight version is exactly `v`.
3. Execute one Miles GRPO optimizer step.
4. Export the complete local LoRA and send `local - global` at base `v`.
5. Wait for every logical island and committed version `v + 1`.

The syncer uses f32, full roster, equal weight, outer LR 1, and momentum 0:

```text
theta_(v+1) = theta_v + mean(theta_i_v - theta_v)
            = mean(theta_i_v)
```

Applying a committed strict policy clears only LoRA optimizer state, preserves
the optimizer object, aligns scheduler progress, and refreshes the actor
backup. No island-local LoRA is published to the next rollout.

## Decoupled Preset

The public parameters are:

| symbol | flag | meaning |
| --- | --- | --- |
| `P` | `--fragments` | deterministic LoRA fragment count, at least 2 |
| `tau` | `--pipeline` | distinct fragment rounds allowed in flight, `1 <= tau <= P` |
| `H` | `--local-rl-rounds-per-sync` | minimum local optimizer steps between valid pushes for the same fragment, at least 2 |
| `N` | `--total-steps` | complete fragment sweeps |
| `T` | internal | outer fragment steps, exactly `N * P` |

With asynchronous rounds a local step pushes at most `D = min(--pipeline, P)`
fragment rounds, a fragment syncs every `H` local steps from its anchor, and the
first pushes are staggered by `f * H // P` steps, so an island trains at least
`max(H - 1 + ceil(N * P / D), N * H + (P - 1) * H // P)` local steps before the
run ends (exactly `N * P` for `H = 1, D = 1`; waits for a permit or a late
broadcast add to it). The launcher and each island print this count.

With `--rl-sync-mode strict` the launcher fixes the rest of the algorithm:

```text
quorum                 = M
grace_ms                = 0
max_base_lag            = 0
learner_weight          = equal
fragment_pattern        = binpack
merge_mode              = AVG for every fragment
outer_lr                = 0.7
outer_momentum          = 0.9
delta_correction        = none
merge_alpha             = 0
wire_dtype              = f32
checkpoint_every        = 1
optimizer_steps/rollout = 1
```

`--rl-sync-mode async` is the default for two or more islands. It keeps
the fragment layout, f32 wire, AVG of embedding fragments and checkpoint
cadence above, and fills every sync option the command leaves unset with the
asynchronous values (see
[PROTOCOL.md](PROTOCOL.md#rl-sync-modes---rl-sync-mode)):

```text
quorum                 = 1
grace_ms                = adaptive, capped at 300000
max_base_lag            = 1 round (P versions); a late push is carried into
                          the fragment's next round
learner_weight          = tokens2-over-steps
merge_mode              = RDA (--rl-sync-matrix-merge rda)
outer_lr / momentum     = 1.0 / 0 when H < 4, 0.7 / 0.9 when H >= 4
```

A two-island run with `--local-rl-rounds-per-sync 2` and no other sync flag
therefore runs without an outer Nesterov step. Pass `--rl-sync-mode strict`
for the table above, or any `--rl-sync-*` option to override one value; the
dry run prints the effective syncer command.

`--experimental-rl-sync` cannot be combined with this preset.

### Routing by trainable form

`--rl-sync-preset decoupled` names asynchronous multi-fragment outer
synchronization for every trainable form. The launcher routes it once, before
any other rule reads the preset (`yeto.rl.engine.sync_route`), and prints the
route when it changes the preset:

| trainable form | runs on | preset after routing |
| --- | --- | --- |
| LoRA (`--tuning lora`) | the LoRA fragment stack described in this section | `decoupled` (unchanged) |
| full parameters (`--tuning full`), including partial routed experts (`--rl-expert-selection`) | the full-parameter stack with asynchronous fragment rounds | `full-parameter`, `--rl-sync-full-parameter-rounds async` |
| expert-full LoRA hybrid (`--expert-full-count`) | the full-parameter stack with asynchronous fragment rounds | `full-parameter`, `--rl-sync-full-parameter-rounds async` |

A routed run produces the same syncer and island commands as the explicit
`--rl-sync-preset full-parameter --rl-sync-full-parameter-rounds async`
launch; `--pipeline` becomes `--rl-sync-fragment-pipeline` (bounded by
`--fragments`) when the latter is unset. `--rl-sync-full-parameter-rounds
sweep` with `decoupled` is refused (the strict sweep is the explicit
`full-parameter` preset). `--rl-single-island-no-sync` islands are never
routed. The launcher provenance of a routed run records
`sync_preset_requested` and `sync_route`.

The two stacks share the algorithm (one version per fragment, merge alpha 0,
`T = N * P` outer steps) and take the same `--rl-sync-mode` values: in the
default `async` mode both get quorum 1, the adaptive grace window,
`tokens2-over-steps` weights, `rda`, and outer lr 1.0 / momentum 0 below
H = 4 (0.7 / 0.9 from H = 4); `strict` gives both the full roster, equal
weights and `avg` (see [PROTOCOL.md](PROTOCOL.md#rl-sync-modes---rl-sync-mode)).
They differ where the trainable state differs:

| | LoRA fragment stack | full-parameter stack (async rounds) |
| --- | --- | --- |
| tensors | canonical PEFT LoRA, CPU f32, binpack fragments | each rank's FP32 masters, owner-affine fragments; experts by global index |
| push dtype | always f32 | `int4` in `async` mode, f32 in `strict` |
| terminal grace, peer recovery | no | yes (`async` mode) |
| `--syncer-shards` | no | yes |
| `--rl-sync-max-learners` (island pool grows past the launch) | yes | yes: the islands bind the roster 0..N-1 into their session contract; past the launched islands the capacity quorum `--rl-sync-quorum-theta 1.0` is the default |
| rollout token | `yeto:<rollout_id>:<policy_hash>` over the complete LoRA | the same form; the hash is over the trainer's published policy |
| island tape | `rl_local_round`, `rl_fragment_push`, `rl_fragment_bcast` | `rl_full_parameter_round` (`sync/fragment_versions`, push and apply timings) |
| final cut | every island downloads and applies it; `yeto-rl-export` writes the PEFT adapter | manifest only (`ack`) in `async` mode, so the final policy stays in the syncer checkpoint; `--rl-sync-final-cut download` applies it on the islands, `--rl-export-hf-rounds final` then exports it |
| sampler islands | not yet | supported (synced groups) |

### Policy snapshots

A rollout uses one complete, immutable snapshot:

```text
PolicySnapshot {
    rollout_id
    fragment_versions[P]
    policy_hash = sha256(complete canonical f32 LoRA)
}

SGLang token = yeto:<rollout_id>:<policy_hash>
```

The event tape maps the token to the full fragment-version vector and both
layout identities. Missing, stale, malformed, or mixed trajectory tokens fail
before training. Complete oversampled groups are reusable only while their
token equals the current snapshot.

Different fragments may have different committed versions. That is the
expected Decoupled DiLoCo cut; it is not a mixed-policy trajectory because a
rollout sees the resulting complete LoRA atomically.

### Safe-boundary state machine

SGLang generation and Megatron training remain sequential inside an island.
Network receive threads may queue BCAST and PULL messages while they run, but
Yeto changes trainer weights only in the post-train hook:

1. Validate the completed rollout snapshot and collect real RL statistics.
2. Export the complete post-train canonical LoRA.
3. Drain monotonic BCASTs in fragment order and stage them in that full state
   without changing committed bridge anchors or versions.
4. If any fragment changed, apply the full state once with
   `reset_optimizer=False`, then re-export and verify its full-policy hash;
   only then commit the staged anchors, versions, and counters.
5. Drain PULL permits only after BCAST application.
6. For each permit whose exact raw anchor has accumulated at least `H` local
   steps, send `local_fragment - raw_anchor` without waiting for merge or
   quorum.
7. Atomically checkpoint island progress, create the next complete snapshot,
   set its SGLang token, and return to Miles.
8. Miles publishes the complete trainer LoRA before starting another rollout.

Only a committed BCAST replaces a raw anchor and resets its local step/token
counters. Duplicate messages are ignored, conflicting permits fail, and
invalid fragment/version identities fail. Ordinary hooks report zero remote
quorum wait because no hook waits for its own PUSH to merge.

Initial fragments use the same ordering: assemble a staged cut, apply and
hash-check it, then commit its bridge state. The protocol wire is unchanged;
the Python receiver records only a local monotonic arrival time. PULL-to-PUSH
is measured from local PULL receipt to PUSH enqueue, while BCAST queue time is
measured from local receipt to safe-boundary drain.

### Outer update

For fragment `p` and island `i`:

```text
d_i,p = theta_i,p - anchor_i,p
g_i,p = -d_i,p
g_p   = mean_i(g_i,p)

m_p     = 0.9 * m_p + g_p
Theta_p = Theta_p - 0.7 * (g_p + 0.9 * m_p)
```

The Rust syncer owns this f32 Nesterov update, fragment versions,
checkpoint-before-broadcast ordering, and exact full-roster validation. Yeto
adds no RL wire message.

### Inner optimizer and scheduler

An in-process fragment BCAST replaces LoRA masters and model parameters while
preserving Adam moments. It refreshes the actor backup and keeps scheduler
progress at the island-local rollout count. A new process instead applies the
authoritative cut with `reset_optimizer=True`; no unavailable local Adam
history is reconstructed, while the scheduler advances to checkpointed local
progress.

Syncer fragment step and island rollout progress are separate identities.
Miles `TrainableState.policy_version` carries only the latter in decoupled
applies.

### Learning-rate schedule

Yeto sets the inner learning-rate schedule explicitly
(`RLRunConfig.algorithm.lr_schedule`, resolved from the sync preset) instead
of relying on Miles' implicit default:

| Preset | `--lr-decay-style` | `--lr-decay-iters` | `--lr-warmup-iters` | `--min-lr` |
|--------|--------------------|--------------------|---------------------|------------|
| `strict-avg`, `full-parameter` (alias `dense-full`) | `linear` | `global_rounds x optimizer_steps` | `0` | `0` |
| `decoupled` | `constant` | `global_rounds x optimizer_steps` (unused; satisfies Megatron's `lr_decay_steps > 0`) | `0` | `0` |
| eval-only | not passed | | | |

A strict run whose `rollout_batch_size x n_samples_per_prompt` differs from
`global_batch_size x optimizer_steps` is refused, because the schedule
horizon would not match the run. Decoupled uses a constant rate because its
local step count is not known up front. The four flags are adapter-owned;
passing them through extra Miles argv is rejected. The resolved flags are
pinned by `tests/test_rl_argv_snapshot.py` and
`tests/test_rl_miles_adapter_config.py`.

**Zero learning-rate invariant.** Every `rl_local_round` event records
`applied_lr` (minimum over the round) and `applied_lrs` (one per optimizer
step), read from `optimizer.param_groups[*]["lr"]` before Miles advances the
scheduler (`train/lr` is Miles' post-step value). If a round applied learning
rate 0 and the island will keep training, the round fails with
`rl_strict_failure metric=zero_lr_before_final_round` and is not submitted.
The final round is `local_round_id >= global_rounds` for strict-avg; for
decoupled it is a round trained after the syncer announced the final cut (or
the round that exhausts `learner_budget_steps`).

This dry-run plan selects the decoupled preset without GPUs:

```bash
python3 scripts/benchmark_rl.py --model Qwen/Qwen3-0.6B \
  --model-revision c1899de289a04d12100db370d81485cdf75e47ca \
  --data openai/gsm8k --data-revision e53f048856ff4f594e959d75785d2c2d37b678ee \
  --reward-function project.rewards:score \
  --islands 2 --arms decoupled --dry-run
```

### Decoupled synced group (sampler islands)

Each trainer can be a complete async GRPO island with its own sampler
islands, and the trainers merge their fragments through the syncer: a synced
group (`--rl-sample-role trainer --rl-island-sample-role M:sampler`) with the
decoupled preset. A decoupled trainer has one version per fragment, merged at
different times, so there is no single merged policy to release to a shared
sampler pool: the group needs `--rl-sampler-follow trainer`.

- Sampler j (in island order) feeds trainer j % K. Each trainer and its
  samplers share the store sub-directory `trainer<k>` of
  `--rl-checkpoint-store` (the sample buffer and the policy releases); the
  trainer reads that whole buffer.
- The trainer releases every local policy version (`origin.kind` `local`);
  the samplers stamp that version on their groups, and the trainer gates them
  with `--rl-max-policy-age` (at least 1) in local versions. Truncated
  importance sampling divides by the rollout log-probabilities the sampler
  recorded; watch `logprob_abs_diff` and `tis_clipfrac`.
- Each release record carries the fragment version vector of that local
  version (`origin.fragment_versions`) and its merged version
  (`origin.merged_version`: the merges every fragment has received, the
  full-parameter preset's unit). `rl_publication` carries the merged version
  as `sync/outer_version`.
- A sampler runs as a LoRA no-sync sampler (`--sync-preset strict-avg`, one
  fragment, the trainer's LoRA rank and targets). It has no fixed round count:
  it generates until its trainer ended (`--rl-sampler-until-trainers-end 1`),
  since the trainers run until the syncer's final cut.
- Refused: a decoupled group without `--rl-sampler-follow trainer`, a backend
  other than Miles, and `--rl-initial-adapter` (the samplers serve the base
  checkpoint until the first release, so version 0 must be the base policy).
- Trainer and sampler islands may use different GPU types or clouds (for
  example H100 trainers with L40S samplers). The samplers of this form are
  Miles sampler islands of the same launch; external engine pools feed the
  trainers of an island fleet (next section).

```bash
yeto launch --training-mode rl --tuning lora --lora-targets attention \
  --gpu modal:1x1xh100,modal:1x1xh100,modal:1x1xl40s,modal:1x1xl40s \
  --rl-sync-preset decoupled --fragments 4 --pipeline 2 --local-rl-rounds-per-sync 4 \
  --rl-sample-role trainer --rl-island-sample-role 2:sampler --rl-island-sample-role 3:sampler \
  --rl-sampler-follow trainer --rl-max-policy-age 2 \
  --rl-algorithm-spec examples/k31/algorithm-spec.async-age2-tis.json \
  --rl-checkpoint-store s3://BUCKET/runs/RUN ...
```

### Island fleet (`yeto run up` with `islands`)

A fleet is a decoupled synced group whose samplers are external engine pools
(vLLM / SGLang on Modal, National Compute, SSH nodes, ...) instead of Miles
sampler islands: each island is a complete async GRPO run (one trainer and its
own pools), and the trainers merge through one syncer. One run config and one
`yeto run up` start it. The run config replaces `trainer` and
`samplers` / `pool` with two sections:

```json
{"run": "<run>", "store": "s3://<bucket>/runs/<run>", "budget": {"usd": 40, "wall_h": 4},
 "fleet": {"dispense": "fleet",
           "trainer_argv": ["--training-mode", "rl", "--model", "Qwen/Qwen3-4B", "--tuning", "full",
                            "--rl-sync-preset", "decoupled", "--rl-max-policy-age", "2", "...",
                            "--rl-checkpoint-store", "s3://<bucket>/runs/<run>"]},
 "islands": [
   {"name": "mixed", "trainer": {"gpu": "modal:1x2xh100", "usd_per_h": 8.0, "argv": ["--rl-release-every", "2"]},
    "samplers": [{"name": "vllm-h100", "provider": {"kind": "modal", "...": "..."}, "shard_base": "<run>-vllm",
                  "shard_limit": 4, "run_prefix": "<run>", "...": "..."},
                 {"name": "sglang-l40s", "config": "<pool.json>"}]},
   {"name": "sglang", "trainer": {"gpu": "modal:1x2xh100@<region>", "usd_per_h": 8.0},
    "samplers": [{"name": "sglang-l40s", "config": "<pool.json>"}]}]}
```

A complete example: `examples/fleet/run.two-islands.json`.

| Key | Meaning |
|---|---|
| `islands` | One entry per island. Island k (its position) is its trainer's learner id and its store sub-directory `trainer<k>`. Excludes `trainer`, `samplers` and `pool`. |
| `islands[].name` | The island's name (letters, digits, `.`, `_`, `-`; unique). |
| `islands[].trainer.gpu` | The island trainer's cluster, one `--gpu` entry (`cloud:[NODESx]COUNTxGPU[@region]`). Islands may use different GPUs and regions. Required. |
| `islands[].trainer.usd_per_h` | The island trainer's price per hour (the spend estimate sums the islands). |
| `islands[].trainer.argv` | Only `--rl-release-every N`, `--rl-max-policy-age N` and `--rl-sample-wait-s S`: this island's values (they override `fleet.trainer_argv`; the sample wait also overrides `breakers.trainer.sample_wait.timeout_s`, which the compile otherwise passes to every trainer as `--rl-sample-wait-s`). |
| `islands[].trainer.step_s` | Optional: an estimate of one local version (training step) of this island's trainer, in seconds (overrides `fleet.step_s`). The preflight's release cadence check reads it; nothing else does. |
| `islands[].samplers` | The island's pools, each an entry of the run config's `samplers` list format. Every pool needs `shard_base`, `run_prefix` and `shard_limit`, and uses the store data path (`data_path` `r2`). A pool config file may serve several islands. An entry with `"kind": "miles"` is a Miles sampler island of the launch instead (see below). |
| `fleet.trainer_argv` | The `yeto launch` arguments every trainer shares. It must name `--rl-checkpoint-store` (the run's `store`) and must not set `--gpu`, `--rl-sample-role`, `--rl-sampler-follow`, `--rl-buffer-shards`, `--rl-island-*` or `--rl-single-island-no-sync`: `run up` writes those. Required. |
| `fleet.dispense` | `fleet` (default): one task ledger for the fleet, `<store>/fleet/dispense`, so no two islands train on the same prompt in an epoch. `island`: each island keeps its own ledger under `trainer<k>/`. |
| `fleet.step_s` | Optional: the step time estimate (seconds) of every island without its own `trainer.step_s`. |
| `fleet.fixed_roster` | Optional, default `false`. `false`: the islands share a syncer island pool (a lease per island), so an island that is given up or stopped leaves the merge and the other islands keep training. `true`: the fixed roster of earlier versions, kept as it was: one island given up ends the whole fleet (launch exit 4), and an island's trip stops only its pools while its trainer starves. Set `true` to roll back to the earlier behavior. |
| `fleet.min_islands` | Optional, default `1`. The fleet stops (the run's STOP flag) once fewer islands run than this; `1` stops it once every island stopped. At most the number of islands. |
| `fleet.island_lease_s` | Optional, default 150. The syncer lease of each island in the island pool (seconds > 0): an island whose heartbeat is silent this long leaves the merge, and rejoins with a catch-up of the full parameters. Raise it when islands may pause longer (network, syncer restart). Refused with `fleet.fixed_roster: true` and next to a `--rl-sync-island-lease-s` in `fleet.trainer_argv`. |

What `run up` makes of it:

- One `yeto launch`: `fleet.trainer_argv` plus `--gpu` (the islands' clusters
  in island order), `--rl-sample-role trainer --rl-sampler-follow trainer`, one
  `--rl-island-buffer-shards k:<shards>` per island and the islands'
  `--rl-island-release-every` / `--rl-island-max-policy-age`. Its price is the
  sum of the islands' `usd_per_h`.
- Pool `<name>` of island k runs as `i<k>-<name>`. Its `run_prefix` gets the
  segment `trainer<k>` (its samplers read the island's releases and write the
  island's buffer; a spec's `__RUN_PREFIX__` follows), its `shard_base`
  becomes `<shard_base>-i<k>` (shards `<shard_base>-i<k>-0` up to its
  `shard_limit`, which are exactly the shards island k's trainer reads), and
  its `sampler` knobs get `island` k, `until_trainers_end` 1 (a sampler stops
  once its own trainer ended) and, with `dispense: fleet`, `dispense_store`.
  The merged pool configs are in `~/.yeto/rl-up/<run>/pools/`.
- Training forms: full parameters or partial experts (`--tuning full`, with
  `--rl-expert-selection` for partial experts) on Miles, with
  `--rl-sync-preset decoupled` (routed to the full-parameter preset's
  asynchronous rounds). The preflight refuses a LoRA fleet (`--tuning lora`,
  `--expert-full-count`: external engines do not load LoRA releases in place),
  another backend (`--rl-backend verl`) and the strict full-parameter sweep.
- `run up --dry-run` prints each island's learner id, store sub-directory,
  trainer cluster and price, buffer shards and pools (engine and rollout
  quantization tier read from each pool's spec), and the sync route. `run up`
  writes the same table to `<store>/fleet/plan.json` before it orders anything
  (a dry run writes nothing).
- Release cost and cadence: the preflight estimates what a release costs each
  island's pools in sampling: the release size (the parameter count of the
  `--model` config, read locally, x 2 bytes), fetched at about 200 MB/s and
  loaded at about 1 GB/s, plus the drain on an engine that drains: vLLM always
  (up to min(`agentic.drain_timeout_s`, `reload_max_defer_s`) per release),
  SGLang unless `engine.options.live_update` is on. With the island's
  `step_s` it suggests `--rl-release-every` N = max(2, ceil(cost / step_s)) and
  `--rl-max-policy-age` of at least N + 2, warning when the island releases more
  often; without it, it reports the cost alone.
- Release form: full parameters, and partial experts of the generic recipe,
  release a whole HF safetensors checkpoint each time (no release manifest, no
  expert overlay), which the pools reload whole; `--rl-release-delta-full-every`
  applies. Only `--rl-model-recipe kimi_k31` releases the trained experts with a
  manifest as an overlay of the engine's `base_dir`. A sampler spec that sets
  `expert_selection_sha256` or `expert_trainable_sha256` refuses every release
  without that manifest, so the preflight refuses such a spec next to a
  generic partial-experts trainer (fleet or not): remove the two fields.
- The preflight checks each island: its pools' shards are in its
  `--rl-island-buffer-shards`, they write `trainer<k>` of their own island, they
  record the same `rollout_fields` (and what the trainer trains on: R3 routed
  experts, score_centering top-K), and their engine is a vLLM / SGLang server
  that loads the release form (above). It prints the syncer's region and the
  fleet's hourly budget estimate (pools + each island's trainer +
  `syncer.usd_per_h`), and refuses a `breakers.pools` key that is not a
  compiled pool name (`i<k>-<name>`).
- The monitor judges each island in its own `trainer<k>`: the first-group wait
  waits only for the islands without a group; `run.first_group`,
  `run.starvation` and `run.release_stall` use each island's own thresholds and
  report with the island's scope; each island's data ends once its pools
  finished and the task ledger has nothing left for it (its shards are sealed),
  and the fleet's once every island's did. `run.budget` (pools + every island
  trainer for the launch's hours + the syncer) and `run.wall_clock` stop the
  whole fleet. A stop trip of one island stops that island only: its pools are
  stopped (`pool-stop`) and its island STOP is written
  (`<store>/fleet/trainers/<k>/STOP`); the launch's fleet controller relaunches
  it no more, gives its trainer up to 60 s to end on its own (the trainer has no
  command channel, so it does not leave the syncer by itself), then releases it.
  The syncer drops it when its lease runs out (`fleet.island_lease_s`); until
  then a round that waits for it waits up to the lease, and the island's
  training since its last release is lost. Each island's trainer is judged on
  its own: `run.trainer_exit` when its record shows it given up or failed,
  `run.trainer_silence` when its event tape stops growing. While any island has
  no event tape on the launcher's machine (sky, Verda, an SSH island whose tape
  is fetched), or its recorded tape does not read, the run's silence over the
  launcher log stays on, and it stops the whole fleet. Once fewer islands run than `fleet.min_islands`, the launch is stopped.
  With a fixed roster (`fleet.fixed_roster: true`, or a fleet the island pool
  does not fit, below) none of this changes: a trip stops the island's pools,
  its trainer starves until its `trainer.sample_wait` ends it, and the
  launcher's fixed roster then ends the launch (exit 4), which `run up` reports
  as `run.trainer_exit` of the fleet.
  A later `yeto run up` of the run keeps such an island stopped (its pools are
  not driven again; remove `fleet_island_stops.<k>` from the run's
  `state.json` to run it again), while a fleet-wide stop (`run.budget`,
  `run.wall_clock`, the launcher's own exit) ended only the launch it replaces.
  `yeto run status` shows each island under `fleet`.
- The roster: without `fleet.fixed_roster`, the compile adds
  `--rl-sync-island-lease-s <fleet.island_lease_s>` to the launch (nothing else:
  the asynchronous rounds already merge without some island). A fleet the
  island pool does not fit keeps the fixed roster with a WARNING and the reason
  in the plan: `--rl-sync-mode strict` or a count quorum of every island without
  a grace window or base lag (rounds that wait for every island: the quorum is
  not lowered), `--syncer-shards` above 1, `--rl-sync-bcast-delta-full-every`,
  a critic. A trainer argv that sets a membership option
  (`--rl-sync-quorum-theta`, `--rl-sync-island-lease-s`, ...) is taken as given.
  A plan stored before `fleet.fixed_roster` existed ran a fixed roster: `run up`
  refuses to write another roster over it while its trainer islands still run
  by their records (set `fleet.fixed_roster: true` to re-up that fleet). The
  same holds for an island pool re-upped with another `fleet.island_lease_s`
  (its running trainers keep the old lease's heartbeat pace): keep the stored
  lease, or change it once the fleet's islands are gone.

#### Miles sampler islands next to external pools

An island's `samplers` may also list Miles sampler islands of the fleet's own
launch, next to its pools:

```json
{"name": "mixed", "trainer": {"gpu": "modal:1x2xh100", "usd_per_h": 8.0},
 "samplers": [{"kind": "miles", "name": "miles-l40s", "gpu": "modal:1x1xl40s", "usd_per_h": 2.0},
              {"name": "sglang-l40s", "config": "<pool.json>"}]}
```

A `kind: miles` entry takes only `name` (unique among the island's samplers),
`gpu` (one `--gpu` cluster) and `usd_per_h` (optional); its sampler options are
the launch's, in `fleet.trainer_argv`. The launch lists the trainers first
(launch island k is learner id k and fleet island k, as without Miles
samplers), then the Miles samplers in island and list order: launch island
`K + j` for the j-th Miles sampler of the fleet. Each one adds its cluster to
`--gpu`, `--rl-island-sample-role <K+j>:sampler` and
`--rl-island-sampler-follows <K+j>:<k>` (it follows island k's trainer only:
it loads that trainer's releases from `trainer<k>/`, writes the buffer shard
`island<K+j>` there, and stops once that trainer ended). Island k's trainer
reads the union of its Miles samplers' shards and its pools' shards
(`--rl-island-buffer-shards k:` names the pools' shards only; K of the
`--rl-island-*` trainer flags is the learner id). An island needs a sampler of
either kind, and the fleet at least one external pool. A Miles sampler's
`usd_per_h` counts to its island: the plan's island `usd_per_h` is its trainer
plus its Miles samplers (`trainer_usd_per_h`: the trainer alone), and the
launch's price sums them. `plan.json` lists them per island under
`miles_samplers` with `source: "miles"` (their `launch_island`, `gpu`, `shard`,
`engine` `sglang`); every pool row carries `source: "external"`.

When the pools claim from a store ledger (`prompts.dispense` with `backend:
store`), every Miles sampler claims its prompts from the same ledger, so no
prompt goes to both a Miles sampler and a pool in one pass: with `dispense:
fleet` the fleet's `<store>/fleet/dispense`, with `dispense: island` its
island's `<store>/trainer<k>`. It claims under its shard name `island<K+j>`
(unique in the fleet) with the claim, lease, settle and retire rules of the
engine samplers, checks before each group write that it still holds the slot,
and records the slot's attempt and the ledger's plan in the group's round
record (the trainer trains one group per slot). The compile passes
`--rl-island-dispense-store <K+j>:<ledger store>` per Miles sampler and
`--rl-store-dispense <the pools' prompts.dispense>` once, and `plan.json`
records each Miles sampler's `dispense_store` and `dispense_namespace`. The
ledger pins its prompt file (row count and SHA-256), so `fleet.trainer_argv`
`--data` must be the pools' prompt file: a local JSONL with the same bytes as
the specs' `prompts.path` (and each pool's `prompts_file`, which the compile
compares), with `--rl-prompt-column` / `--rl-label-column` naming its columns
for Miles. The compile refuses a Hub dataset or another file as `--data`,
pools with different `prompts.dispense` settings, and a `holdout` file (give
`holdout_ids` inline). Without a store ledger on the pools a Miles sampler
draws from its own slot of `--data` among the launch's sampler islands. A
complete example: `examples/fleet/run.mixed-miles.json`.

By default the fleet is one launch (`fleet.launch: synced_group`). With
`fleet.launch: per_island` every trainer island is a launch of its own behind
one syncer, and islands can be added, removed or moved while the fleet trains
(`yeto fleet island add/remove/move`): [FLEET_TRAINER_ISLANDS.md](FLEET_TRAINER_ISLANDS.md).

## Launching

A strict two-island run uses the default preset:

```bash
yeto launch \
  --training-mode rl \
  --gpu aws:8xa100@us-east-1,aws:8xa100@us-west-2 \
  --model org/model \
  --model-revision <immutable-commit> \
  --data org/prompts \
  --data-revision <immutable-commit> \
  --tuning lora \
  --lora-r 8 \
  --lora-targets attention \
  --total-steps 8 \
  --rollout-batch-size 16 \
  --n-samples-per-prompt 4 \
  --rollout-max-response-len 512 \
  --reward-function project.rewards:score \
  --seq-len 2048 \
  --inner-lr 1e-5 \
  --seed 17 \
  --trust-remote-code
```

Add the following for decoupled synchronization:

```bash
  --rl-sync-preset decoupled \
  --fragments 8 \
  --pipeline 2 \
  --local-rl-rounds-per-sync 4
```

`P=8`, `tau=2`, `H=4` is a reasonable starting configuration; it is not
claimed to be optimal for every model.

### Which island reads which rows of `--data`

Row `i` is the 0-based number of a row of `--data`, in read order. The
launcher prints the rule (`[launcher] data split (...)`) and records it in the
run manifest and the dry-run plan (`data_split`); each island records its slot
in `rl_driver_start` (`data_slot`). The rules are in
`yeto/rl/engine/data_split.py`. `--rl-data-split` selects one of:

| mode | rows per island |
| --- | --- |
| `auto` (default) | `dispense` when the launch can use it, otherwise `stride`; the launch log names the reason |
| `stride` | island `k` of `N` reads rows with `i % N == k` (`--rl-data-slot k/N`); each kept row carries `metadata.yeto_data_row` (verl: `extra_info.yeto_data_row`) |
| `dispense` | the actor syncer hands out blocks of positions per round (`--dispense`, see "Task dispenser" in [PROTOCOL.md](PROTOCOL.md)) |
| `shared` | every island reads every row in the same order; for controlled experiments only, the launch warns (`--external-learners` also falls back to it) |

`--rl-island-tasks` replaces the split with explicit task lists. Sampler
islands read their own slots (sampler `k` of `S`: `i % S == k`); trainers that
read the sample buffer read buffer lanes. `stride` is used for verl, the SAO
streaming preset, runs without a syncer, `--rl-elastic`, `--syncer-shards > 1`,
Miles fully_async, island round cuts and `--eval-only`.

With `stride`, after its last row an island starts the next pass over its own
rows: pass 0 is data order, every later pass is reshuffled with a seed made
from `--seed` and the pass number (verl keeps its own sampler). Slots are
fixed at launch: a relaunched island keeps its learner id and rows, the rows
of an island that left are read by no one, and an island added later gets no
slot. A full-parameter island with `--rl-checkpoint-store` keeps its data
position under `<store>/data-positions/` and continues at the next row of its
slot (`rl_data_position_restored`).

**Task dispenser** (`dispense`, Miles only; not with fully_async rollouts,
island round cuts or a sharded head). Every island writes every row into its
prompt file, then claims a block of positions per round and trains those rows
only. No row goes to two islands; a fast island claims more often and never
waits for a slow one; rows a relaunched, preempted or silent island did not
finish go first to the next claim. A row counts as trained only after its
round passed the sync boundary (`rl_dispense_commit`). Position `p` is row
`pass_order(rows, --seed, p // rows)[p % rows]`. A row whose group is too
stale can be given out again (`--rl-dispense-max-redo`, default 2; a lease expiry counts too).
`--rl-data-passes N` ends the data after N passes; an island that cannot fill
a batch any more ends FINISHED (`rl_data_ended`); this needs islands that may
end on their own (asynchronous rounds or an island pool). The syncer logs
every grant and report in `~/yeto-output/task-dispense.jsonl`;
`python -m yeto.launch.checks.dispense_check` replays it (no row granted or trained
twice, every row accounted for), and the launcher copies the log and its
check into the run directory.

**Data mix and task labels** (`dispense` only). `--data-mix
'a.jsonl=0.7,org/ds@rev=0.3'` (instead of `--data`) writes the rows of several
sources into one prompt file (`data-mix.jsonl`, rows tagged
`metadata.yeto_data_source`); the dispenser keeps one stream per source and
interleaves them by weight (`--rl-dispense-mix`), so any prefix of the rows
given out is within one row of the weights. `--rl-island-task-labels
'l0=web;l1=pwn,crypto'` gives an island only rows whose `task_label` is one of
its labels (`-`: unlabeled rows); a label taken by no island, or a listed
label on no row, fails the launch. `dispense_check` reports per stream and per
island.

**Sampler islands on the dispenser.** In a synced group
(`--rl-sample-role trainer --rl-island-sample-role M:sampler`)
`--rl-data-split dispense` makes the sampler islands claim rows from the
group's actor syncer (`--rl-data-dispense --rl-dispense-addr $SYNCER_ADDR`)
and report a row once its group is in the sample buffer; a preempted
sampler's rows return after `--rl-dispense-lease-s` (at once when the same
sampler id is relaunched). An extra sampler joins with `--rl-sample-role
sampler --rl-single-island-no-sync --rl-data-split dispense
--rl-dispense-addr HOST:PORT` and a new `--rl-sampler-node` id. Refused: a
store-coupled pair or a convertible pool (no syncer), and `--rl-data-passes`.

### Clouds, controller and images

- **Controller.** `--controller head` (default) hands the run to one small
  on-demand head VM that hosts the syncer and the fleet controller;
  `--controller local` runs a detached worker on this machine plus a separate
  syncer VM (this machine must stay up). `--rl-single-island-no-sync`
  launches one island with no syncer and no outer sync, requires
  `--controller local`, and ends with launcher rc 2 by design (no syncer
  checkpoint); its result is judged from the island tape.
- **Clouds** (see [CLOUDS.md](CLOUDS.md)). Modal is the default GPU cloud for
  RL: a `modal:` island is a Modal function (`yeto/modal_runner.py`); pin the
  GPU with `H100!:N`-style entries (`--modal-gpu-exact`), serve model
  snapshots from a Modal Volume (`--modal-model-volume`, read-only at
  `/mnt/yeto-models`), and size the container with
  `--modal-memory-gib/--modal-cpu`. Neither Modal nor Verda (no sky
  `open_ports`) can host the head or syncer; Nebius can host both. A Modal
  island needs a syncer address reachable from Modal (head public IP, or
  `--syncer-public-addr` under `--controller local`).
- **Images and pins.** The default island image, the pinned Miles and SGLang
  fork commits and the baked Nebius VM images are defined in
  `yeto/rl/adapters/miles/pins.py`. Inside the image,
  `/opt/yeto/image-manifest.json` records every SHA. `--rl-image` overrides
  the image; a private one takes its login from `SKYPILOT_DOCKER_*` or
  `--rl-image-private`.
- **Sampler-side SGLang pin (separate).** The engine sampler
  (`yeto.rl.engine.engine_sampler` with the `sglang-server` adapter) drives a
  stand-alone SGLang HTTP server and only needs its public RL surface, so it
  follows upstream `sgl-project/sglang` main, not the Miles fork:
  `SGLANG_SAMPLER_UPSTREAM_COMMIT` / `SGLANG_SAMPLER_BASE_IMAGE_CUDA` (the
  `lmsysorg/sglang` nightly the yeto sampler image `SGLANG_SAMPLER_IMAGE_CUDA`
  is built on), `SGLANG_SAMPLER_IMAGE_ROCM` (the upstream MI35x dev image of
  PR #48427; yeto is pip-installed on the node). The adapter records the
  server's `SGLANG_BUILD_COMMIT` in `server_info` and whether it matches the
  pin (`sglang_pin_match`; a mismatch is recorded, not refused). Moving the
  sampler pin never moves `SGLANG_K31_COMMIT` (the Miles rollout worker's
  SGLang) and vice versa.
- **No source overlay.** The island runs exactly the image's pinned Miles
  checkout; critic-family flags that only a fork branch carries are refused
  by their spec-level `*_not_at_pin` rejections until that fork is in the pin.

### Variance-aware GRPO sampling

A group whose rewards are identical has zero GRPO advantage. Miles' DAPO-style
filter with oversampling replaces such groups before the training batch is
formed:

```bash
  --rollout-batch-size 4 \
  --over-sampling-batch-size 16 \
  --dynamic-sampling-filter-path \
    miles.rollout.filter_hub.dynamic_sampling_filters.check_reward_nonzero_std \
  --dynamic-sampling-max-replacements 8 \
  --rl-offload-train \
  --rl-distributed-timeout-minutes 10
```

`--over-sampling-batch-size` must exceed the training batch. When the stock
filter path is selected, Yeto uses a bounded equivalent: it rejects at most
`--dynamic-sampling-max-replacements` zero-variance groups, then accepts one
fallback (`rl/dynamic_filter/forced_groups`); generated, accepted, dropped and
replacement counts are recorded per round. `--rl-offload-train` keeps the
trainer onloaded through policy initialization and the first publication,
then offloads it before rollout zero; the distributed timeout is a fail-fast
bound, not a quality setting.

`--trust-remote-code` is required by the pinned Miles model-loading path; keep
model and dataset revisions immutable and use it only for trusted sources.
The reward callable is `package.module:function`; Yeto hashes its source
before provisioning and the learner verifies that digest before import.
Prompt rows provide `messages`, or a string `prompt`/`input` that becomes a
user message; `label`, `metadata` and `tools` are passed to Miles and the
reward callable.

### Launch dry run, event tapes and exit codes

**Launch dry run.** `yeto launch ... --dry-run` validates the whole launch
(arguments, provenance, algorithm and capability checks) and prints JSON with
the resource request, whether a syncer is started, the algorithm hash, the
per-island memory estimate and each learner command. It creates no cloud
resource.

**Event tapes of Modal islands.** A Modal island's `~/yeto-output` cannot be
fetched, so every Modal and every `--rl-single-island-no-sync` island runs
with `--rl-echo-events`: the learner prints each tape record as
`YETO_RL_EVENT <json>` (`yeto/rl/event_echo.py`) and the launcher rebuilds
`<run dir>/events/<island>.jsonl` from the log stream. A tape without
`rl_learner_finalized` gets a `.incomplete` marker and makes the run exit 3;
`yeto-rl-export --rl-event-tape` refuses it unless `--allow-incomplete`.

**Launcher exit codes.**

| code | meaning |
| --- | --- |
| 0 | success |
| 1 | a learner failed (non-RL), no learner succeeded, or a strict syncer/RL failure or internal error |
| 2 | artifact not fetchable (Modal island, or a no-sync single island) |
| 3 | incomplete island event tape |
| 4 | a fixed-roster RL island could not be recovered |
| 5 | the Modal app was not confirmed stopped after teardown (takes precedence over 0/2/3/4) |
| 6 | the run stalled: no island event for `--rl-stall-timeout` seconds (default 900, 0 disables) and not every island finalized |
| 7 | Modal moved an island to a different container mid-run |
| 8 | `--rl-trainer-max-failures` (default 3) trainer incarnations failed in a row |

For exit 5, every `modal app list` row with the run's app name must be
`stopped` with 0 tasks (no row also counts); the launcher checks up to 5
times, prints the `modal app stop` command to run by hand, and writes
`<run dir>/teardown.json`. The stall clock starts at the first received
event; on a stall the launcher drains the tapes, tears everything down and
does not relaunch. An island whose tape already holds `rl_learner_finalized`
counts as succeeded even if its job then ends non-zero, and is not
relaunched.

## Multi-node islands

An RL learner island may span several SkyPilot nodes (`--rl-placement
fixed-partition` only). `--gpu cloud:NxGxgpu` asks for one N-node cluster of
G GPUs per node per learner:

```bash
yeto launch --training-mode rl \
  --gpu nebius:2x8xh100 \
  --rl-placement fixed-partition --rl-rollout-gpus 8 --rollout-num-gpus-per-engine 8 \
  --tensor-parallel 2 --pipeline-parallel 1 \
  --rl-elastic --rl-elastic-resources cfg/resources-2x8.json --rl-elastic-initial-config T8R8S0 \
  ...
```

### Topology and placement rules

- Logical bundle `p` lives on node `p // G` as local GPU `p % G`; the learner
  asserts this against the Miles placement group at startup and refuses any
  other layout.
- Ray head = node rank 0 = the learner process = trainer rank 0. Worker nodes
  join the head's Ray (bounded join, cleanup trap armed first) and leave when
  the head exits.
- `--rl-rollout-gpus` / `--rl-standby-gpus` are **island totals**. Without a
  cfg `placement` the trainer takes the leading `total - rollout - standby`
  bundles; with one, the trainer GPUs are exactly the listed `n<k>:<g>` slots.
  The trainer must occupy the same number of GPUs on every node it uses, as
  one contiguous ascending run per node (the launcher derives Miles'
  `actor_num_nodes x actor_num_gpus_per_node` and forwards
  `--rl-island-bundle-map` for a non-leading layout).
- By default every **TP*CP** group of the trainer, every rollout engine and
  every standby-to-cell rebind stays on one node; **EP and PP groups may span
  nodes**. `--rl-allow-cross-node-tp` (cfg `parallel.allow_cross_node_tp`)
  lets the trainer TP*CP group span nodes; `--rl-allow-cross-node-engine-tp`
  (cfg `parallel.allow_cross_node_engine_tp`) lets a rollout engine span
  nodes as a whole-node replica, which scales only as one unit. Both are
  logged as warnings and recorded in the journal `topology.layout`.
- A `(node, gpu)` slot may appear once across trainer / rollout / standby.
  Rollout and trainer may share a node on different GPUs (e.g. `T2R1S1`:
  trainer `["n0:0","n1:0"]`, rollout `[["n0:1"]]`, standby `["n1:1"]`);
  non-rectangular trainers are refused. Violations fail at `yeto launch`
  before any cloud resource is touched.
- The island needs at least the recipe-derived minimum of nodes (one trainer
  replica `tp*cp*pp*max(1, ceil(ep*etp/tp))` plus one rollout engine and the
  standby reservation, rounded up to whole nodes);
  `--rl-min-nodes-per-learner N` raises that floor.
- GPU UUID reconciliation: the learner reads `nvidia-smi
  --query-gpu=index,uuid` on every node and compares the pool with the cfg
  `gpus[*].uuid` and/or the previous incarnation's `gpu_pool` journal record.
  A different shape or uuid refuses the start; a same-shape pool on replaced
  machines needs `--rl-elastic-accept-rebind`, which journals the mapping.
  After acceptance the learner refuses duplicate occupation, more than one
  role per uuid, and a uuid still held by a live older incarnation (node
  marker `/tmp/yeto-rl-incarnation/<uuid>.json`; run `yeto down` first).
- The launcher forwards `--rl-island-gpus-per-node G`; a single-node island
  sends nothing.

### Resources cfg (`--rl-elastic-resources`)

A single-node cfg (no `nodes`) keeps its original format. A multi-node cfg
adds `nodes`/`gpus_per_node`; `placement` entries may be `"n<k>:<g>"`, logical
bundle integers or pool GPU uuids (one spelling per cfg):

```json
{"nodes": 2, "gpus_per_node": 8,
 "configs": {"T8R8S0": {"trainer": 8, "rollout": 8, "standby": 0, "rollout_engine_gpus": 8,
                        "parallel": {"tp": 2, "pp": 1},
                        "placement": {"trainer": ["n0:0","n0:1","n0:2","n0:3","n0:4","n0:5","n0:6","n0:7"],
                                      "rollout": [["n1:0","n1:1","n1:2","n1:3","n1:4","n1:5","n1:6","n1:7"]],
                                      "standby": []}}},
 "edges": []}
```

Every config must use all `nodes x gpus_per_node` GPUs; a resolved `gpus` pool
must list exactly that many, each node's `index` running `0..G-1`. Cells
declared with `--rl-elastic-cells` are cut per node (a run never straddles two
nodes; leftovers stay unbound), and `bind_members` refuses a cross-node
target.

### Node failure domain

The controller records the island `topology` in the reconfiguration journal
and polls `ray.nodes()` before every round. Any node loss (fewer alive nodes
than declared, or a node with another GPU count) is recorded as `node_lost`
and the island enters `RECOVERY_REQUIRED`: the learner exits non-zero and
nothing trains or generates on the surviving nodes. A restarted learner checks
the same topology before touching the fork's membership epoch. Same shape
with other hostnames is fine. Rebuilding the island is a manual relaunch with
`yeto launch`.

`NCCL_IB_DISABLE=1`, `NCCL_DEBUG=WARN` and (on Nebius)
`NCCL_SOCKET_IFNAME=GLOO_SOCKET_IFNAME=<first up non-virtual interface>` are
exported on every node (the job log prints `[yeto-island] socket interface:
...`); set them in the environment to override.

### Node loss and rebuild (checkpoint store)

On node loss the whole island (one learner, one trainer group) stops and is
rebuilt from a **consistent checkpoint** on a same-shape island; a surviving
or returning node never rejoins the old job. The consistent checkpoint is the
elastic state dir (`--rl-elastic-state-dir`, default
`~/yeto-rl/elastic-state`: reconfiguration journal, `epochs.json`, trainer
cuts, batch ledger, inbox) on node0's local disk. Two things make it
rebuildable elsewhere:

- **`--rl-checkpoint-store <s3://…|gs://…|/shared/path>`** (needs
  `--rl-elastic`): after every commit point (startup `topology`, accepted
  `gpu_pool`, every `COMMITTED` / `SUCCEEDED` phase record) the controller
  copies the state dir to the store and writes `STORE-MANIFEST.json` last, so
  a copy without it is never trusted. A bucket URI is mounted on every node at
  `~/yeto-checkpoint-store`; a path is passed through as is. A learner that
  starts with an **empty** state dir restores the store first (`checkpoint_store
  action=restore`); a non-empty local journal always wins. A failed sync is
  logged in `controller.last_store_sync` and never fails the commit. Without
  the flag a multi-node launch warns and keeps state on node0 only.
- **Parallel layout baseline**: the `topology` journal record carries `layout`
  (`tp/pp/cp/ep`, trainer GPUs, nodes x GPUs per node, `bundle_map`). A later
  incarnation with a different layout is `RECOVERY_REQUIRED` (`layout changed:
  ...`) before any fork membership call; a cut written under another Megatron
  layout is not restorable, and there is no override flag.

Rebuild procedure:

1. The island records `node_lost`, enters `RECOVERY_REQUIRED` and exits
   non-zero; in-place retries are refused by the partial-island preflight.
   Collect the journal and tape evidence.
2. `yeto down` the island.
3. `yeto launch` with the **same cfg, recipe, parallel flags and
   `--rl-checkpoint-store`**, plus `--rl-elastic-accept-rebind` for the new
   GPU uuids.
4. The new island restores the store, checks topology and layout against the
   restored baseline, reconciles and journals the GPU rebind, then recovers
   the committed membership and continues from the last cut.
5. A layout or shape mismatch is `RECOVERY_REQUIRED` again; fix the launch
   flags instead of forcing it.

Not supported: a node returning to its old job, partial continuation on
surviving nodes, rebuilding under another parallel layout, and the store on
Modal islands (use a shared path there). Megatron `--save`/`--load`
checkpoints are not managed by the store.

### Teardown confirmation

`yeto down` / the launcher's teardown confirm a multi-node island per node
instance: the instance ids are captured from the cloud before `sky down`, and
the island counts as released only when the cloud reports every one of them
terminated (`node instance <id> confirmed terminated` lines). No cloud probe,
a failing probe or an instance still alive after the retries prints
`UNCONFIRMED node instance(s) <ids>`, the cluster is reported as not verified
and the run's teardown exits non-zero; delete the listed instances in the
cloud console or rerun `yeto down`. `sky down`'s own success is never trusted
for more than one node.

## Checkpoint and Recovery

The syncer checkpoint is the only authoritative global LoRA. In exact-base RL
it is written before every corresponding BCAST and contains f32 parameters,
outer momentum, per-fragment versions, layout fingerprint, and learner ledger.

Each island atomically stores only reconstruction progress:

- immutable model, data, reward, source, topology, LoRA, preset, `P/tau/H/N/T`,
  and logical learner identity;
- next rollout ID, optimizer-step count, and action-token count;
- latest snapshot token, full-policy hash, and fragment-version vector;
- rollout statistics and complete same-token groups.

It does not store local LoRA or optimizer moments. On restart, the island
receives the current authoritative fragment cut, restores scheduler progress,
and applies the full cut with optimizer reset. Completed groups survive only
when the rebuilt token, full-policy hash, and fragment-version vector exactly
match the checkpoint; otherwise they are discarded. A nonzero syncer cut
without a valid island checkpoint fails instead of guessing local scheduler
progress.

Production clients keep `max_reconnects=0`: connection loss exits the island
and relies on the existing launcher/provider task recovery. The feature does
not add roster shrinking or a new fleet restart controller. Syncer restart can
resume when its checkpoint disk survives; losing that VM and disk remains a
deployment-level durability gap.

### Verify-ahead of received broadcasts

A trainer apply re-checks every replaced fragment's stored chunks (finite
FP32 values, chunk hashes, fragment digest) in its prepare. With
`--rl-sync-verify-ahead auto` (default) each island runs that same check
(Miles `verify_stored_fragment_chunks`) on a background thread as soon as a
broadcast is stored, and the apply at the next boundary names the checked
fragments (`verified_fragments`), so the trainer reads none of their chunks;
a fragment whose check is still running is checked by the trainer as before,
and a failed check fails the apply before the trainer changes. The applied
values are the same either way. It needs a trainer Miles with the
`verified_apply` transport; `--rl-sync-verify-ahead off` (island
`--sweep-verify-ahead off`) or `YETO_FULL_PARAMETER_VERIFY_AHEAD=0` keeps the
check on the trainer. Each `rl_full_parameter_round` event reports
`sync/apply_verified_ahead` and `sync/apply_verify_pending`.

## Finalization and Export

At `T=N*P`, the syncer stops ordinary pulls, persists the quiescent cut, and
sends all f32 final fragments plus an exact manifest. (Full-parameter
asynchronous rounds send the manifest only unless islands evaluate or
`--rl-sync-final-cut download` is set; see
[PROTOCOL.md](PROTOCOL.md#manifest-only-final-cut).) At the next safe
boundary, each island stops ordinary fragment submission, applies the
complete final cut, verifies the trainer's full-policy hash, writes its final
progress checkpoint, acknowledges the manifest, and asks Miles to stop only
after one complete SGLang weight publication. A replacement island that joins
while finalization is pending consumes the terminal manifest directly,
applies it with optimizer reset, acknowledges it, publishes it once, and exits
without an extra rollout.

Export needs the original model contract; a decoupled export also needs the
training layout (the last four flags):

```bash
yeto-rl-export \
  --checkpoint ./rl-output/yeto-state.ckpt \
  --model org/model \
  --model-revision <immutable-commit> \
  --lora-r 8 \
  --lora-targets attention \
  --output-dir ./adapter \
  --sync-preset decoupled --fragments 8 --pipeline 2 --local-horizon 4
```

The exporter reconstructs the canonical specs and fragment layout, verifies
the sync fingerprint and terminal version sweep, rejects non-finite or
mismatched tensors, and writes standard `adapter_model.safetensors` and
`adapter_config.json`. Decoupled export also writes `yeto_rl_provenance.json`
with `P/tau/H/N/T`, outer optimizer settings, final fragment versions, both
layout hashes, full-policy hash, and checkpoint SHA256.
`--rl-algorithm-spec PATH` adds `algorithm_spec` and `algorithm_spec_sha256`
to the provenance.

### Starting a fresh phase

A completed Decoupled adapter can seed policy version zero of another
Decoupled run with `--rl-sync-preset decoupled --rl-initial-adapter ./adapter
[--rl-initial-adapter-sha256 <sha256>]`. The flag accepts only a local
directory. The launcher hashes it before provisioning, rejects a differing
supplied digest, and mounts it read-only at the same path on every island.
The learner rehashes it before rollout zero and requires a standard causal-LM
LoRA adapter whose base model, revision, rank, targets, tensor names and
shapes, and finite values match the new run; RS-LoRA, DoRA, fan-in/fan-out
and per-module rank or alpha modifiers are rejected, and its export
provenance and full-policy hash must match the loaded tensors.

This starts a new phase: the policy tensors are preserved exactly, while the
inner optimizer and scheduler, outer optimizer and syncer, rollout IDs,
fragment versions and checkpoints start fresh. Use a new `--cluster-prefix`
for each fresh phase; reusing a run identity keeps the normal in-phase
recovery behavior instead.

## Engine selection

The Miles islands run one engine path, `ports`: Yeto's `IslandDriver`
(`yeto/rl/engine/driver.py`) owns the island loop and uses upstream Miles as a
library through role ports. `yeto launch --rl-engine` still parses and accepts
only `ports`, so existing commands keep working; the launcher no longer
forwards it.

The learner verifies its source (repository, commit, clean detached checkout,
import path) before any model is loaded
(`yeto.rl.adapters.miles.revision.verify_miles_revision`, pins
`MILES_NEXT_PINS` in `yeto/rl/adapters/miles/pins.py`). The island tape starts
with an `rl_engine_selected` event (`rl_engine=ports`, Miles commit,
`rl/algorithm_spec_sha256`, placement), the SSH plan carries
`"rl_engine": "ports"`, launcher provenance carries `rl_engine`, and
`yeto_rl_provenance.json` of the exported adapter contains
`"rl_engine": "ports"`.

### Ports boundary

`yeto.rl.engine.selection.ports_rejections` lists every combination that is
refused before startup, each with its reason: non-causal models,
SAO streaming under elastic island scheduling (the SAO island session has no
pool membership; the `full-parameter` preset takes membership options with
`--rl-sync-full-parameter-rounds async`), expert-full tuning without the
`full-parameter` sync preset (after routing: `decoupled` with expert-full is routed there), `--use-critic` or an advantage estimator other than GRPO/PPO,
and fixed partition requested through pass-through argv instead of
`--rl-placement fixed-partition`. Full-parameter training
(`--rl-sync-preset full-parameter`, alias `dense-full`), SAO streaming
(`sao-streaming-full`) and the DeepSeek V4 recipe run on `ports`.

The Miles translation also rejects fork-only options with no upstream
equivalent (`--rollout-engine-base-port`, `--train-master-base-port`,
`--sglang-router-prometheus-port`, `--custom-agent-function-path`,
`--tito-allowed-append-roles`) and all Miles fault-tolerance flags.

### Port responsibilities

| port | responsibility | Miles adapter (`yeto/rl/adapters/miles/`) |
| --- | --- | --- |
| `RolloutPool` | generate one rollout of complete groups from the published policy; members | `rollout.py` over `InferenceController` + `RolloutExecutor`; metadata from `rollout_meta_hook.py` inside the rollout process |
| `TrainerGroup` | one optimizer step on an opaque batch; onload/offload; grad norm for the per-round invariant | `trainer.py` over the single-cell actor group |
| `PolicyState` | export/apply the LoRA trainable state (optimizer reset or preserve, scheduler alignment) | `state.py` + `state_plugin.py`, run on every Megatron rank through `run_plugin` |
| `Publisher` | full publication of one exact policy, acknowledged by every rollout member | `publish.py` over upstream `update_weights`, stamping `yeto:<version>:<policy_tensor_hash>` as the SGLang weight version |
| `Placement` | read-only placement description; detects Miles rewriting the request | `placement.py` |

The policy token `yeto:<rollout_id>:<policy_tensor_hash>` has one definition,
`yeto.rl.core.policy_snapshot_token` (also `PolicySnapshot.token`). The driver
hands the published token to the rollout process, where
`--buffer-filter-path` (`policy_buffer_filter`) reuses only complete groups of
exactly that policy. Outer synchronization uses the `strict-avg` and
`decoupled` state machines and island checkpoint formats in
`yeto/rl/engine/bridges.py`.

### Miles-side changes carried by the fork

`ports` needs a generic entry point in Miles: `run_plugin(fn_path, kwargs)` on
the train actor and a pass-through on the trainer group (`TrainerController`),
which loads `fn_path` and calls it with the actor on every rank. The
trainable-state export/apply and grad-norm plugins live in Yeto. This and the
other compatibility changes (elastic verbs, loss variants, Qwen3.8-Next LoRA
layout, engine-failure propagation) are carried as commits on the pinned Miles
fork; they are not proposed upstream. `MILES_NEXT_COMMIT` must name a commit
carrying them, otherwise the learner refuses to start (before any Miles
component or model is created) with an error naming the pin.

**Colocated publish order.** With a colocated trainer and `offload_train`, the
driver offloads the trainer after the optimizer step and before the weight
publication (the upstream Miles `train.py` order;
`MilesTrainerGroup.publish_offloaded`). Publishing first would keep the
trainer resident during publication and can run a large model out of GPU
memory.

## Algorithm specs

The training objective is one `AlgorithmSpec`, selected with
`--rl-algorithm-spec PATH`. The spec format, the absorb/reject rules, the
mechanism declarations and every algorithm family are described in
[RL_ALGORITHMS.md](RL_ALGORITHMS.md). A spec can be checked without GPUs:

```bash
python3 -m yeto.rl.adapters.miles.algorithm_flags --dry-run \
  --rl-algorithm-spec FILE [--extra "<miles argv>"] \
  [--rl-allow-unverified-mechanism DIMENSION:NAME ...]
```

### Mismatch-correction spec examples

These specs illustrate the train/inference mismatch corrections described in
[RL_ALGORITHMS.md](RL_ALGORITHMS.md#train-inference-mismatch-corrections).
Each block is checked by `tests/test_rl_mismatch_correction.py` through the
dry run: it is rejected as undeclared without the listed allowances (unless
the adapter declares it) and accepted with them.

<!-- mismatch-example allow=corrections:custom,corrections:mismatch_observe,features:mismatch_metrics -->
```json
{"schema": "yeto-rl-algorithm-spec-v2",
 "correction": {"method": "custom", "mismatch_metrics": true,
   "function": {"path": "yeto.rl.algos.mismatch_observe.observe_mismatch",
                "sha256": "5f83da1f138bbb8494748a8da042e9fb99c2f697eb6d71fb616086469801fa8f"}}}
```

<!-- mismatch-example allow=corrections:tis -->
```json
{"schema": "yeto-rl-algorithm-spec-v2",
 "correction": {"method": "tis", "tis_clip": 2.0, "tis_clip_low": 0.0}}
```

<!-- mismatch-example allow=corrections:custom,corrections:icepop,features:mismatch_metrics -->
```json
{"schema": "yeto-rl-algorithm-spec-v2",
 "correction": {"method": "custom", "tis_clip_low": 0.5, "tis_clip": 5.0,
   "mismatch_metrics": true,
   "function": {"path": "miles.backends.training_utils.loss.hub.corrections.icepop_function",
                "sha256": "971ccb0bf00b43b0582839c5b8dc05e91162c878ab7ec0ca878e3b1e668f5318"}}}
```

<!-- mismatch-example allow=corrections:opsm,corrections:opsm_trainer -->
```json
{"schema": "yeto-rl-algorithm-spec-v2",
 "correction": {"method": "opsm", "opsm_delta": 0.0001, "opsm_old_logprob_source": "trainer"}}
```

<!-- mismatch-example allow=corrections:opsm,corrections:opsm_rollout,features:rollout_logprobs_as_old -->
```json
{"schema": "yeto-rl-algorithm-spec-v2",
 "correction": {"method": "opsm", "opsm_delta": 0.0001, "opsm_old_logprob_source": "rollout",
   "use_rollout_logprobs": true}}
```

<!-- mismatch-example allow=corrections:custom,corrections:mis_mask -->
```json
{"schema": "yeto-rl-algorithm-spec-v2",
 "correction": {"method": "custom", "mis_level": "geometric", "mis_mode": "mask",
   "mis_lower_bound": 0.9999, "mis_upper_bound": 1.0001,
   "function": {"path": "yeto.rl.algos.vendor.miles_mis.compute_mis_weights_with_cp",
                "sha256": "5f0fc101735dbe49e2c20e0758f9746b64535c7511fa234e789966c1f8bcbf93"}}}
```

## Flash-Next (Qwen3.8-Flash-Next) path

The Flash-Next profile lives in `yeto/rl/profiles/qwen3_8_next.py` (profile
`qwen3_8_next_4layer_lora`; full model `Qwen/Qwen3.8-Flash-Next`, plus a
4-layer CI variant, LoRA over the linear-attention projections via the fork's
Qwen3.8-Next LoRA layout). It needs a Megatron `torch_dist` checkpoint of the
base model; the HF-to-torch_dist conversion is a separate step, not done at
launch. On Modal the HF weights and the converted checkpoint can be served
from a Modal Volume with `--modal-model-volume`. The full model's LoRA island
needs two 8-GPU nodes (trainer 8 + SGLang TP8) and relies on the colocated
publish order described in
[Miles-side changes carried by the fork](#miles-side-changes-carried-by-the-fork).

## GPU memory estimate before launch

`yeto launch` estimates the per-GPU memory peak of every RL island before it
creates any cloud resource (`yeto/memory_estimate.py`, called from
`yeto/launch_preflight.py` `memory_preflight` in `launcher.run`, in
`yeto launch` and in the head path). It is an upper-bound estimate, not a
simulation. The weights-only `warn_if_model_wont_fit` stays as the first
coarse check.

Per GPU, in GiB (P parameters, V vocabulary, L layers, H hidden size, T tokens
of one micro-batch = max(context, response) x micro-batch 1):

1. weights `2P/(TP*PP)`
2. grads + optimizer: full `4P/(TP*PP) + 12P/(TP*PP*DP_shard)`; LoRA `16*P_lora`
3. activations `K_ACT * L/PP * T/(TP*CP) * H * 2`
4. logits block `K_LOGIT * min(T, C) * V/TP * 4`
5. inference engine `mem_fraction_static * GPU memory` when it shares the GPU and is not released
6. fixed overhead `R0 + FRAG * (1+2+3+4)` (CUDA context, residual of the released engine, allocator fragmentation)

A colocated island (train and rollout on one GPU, offload) alternates two
phases; the peak is the larger of the training phase (1-6) and the rollout
phase (`mem_fraction_static * GPU memory + R0`). The usable GPU memory is the
value torch reports for the known GPU types and `GPU_MEM_GB x 0.98`
otherwise. The constants `K_ACT`, `K_LOGIT`, `FRAG` and `R0` and their
derivation are documented in `yeto/memory_estimate.py`.

Behaviour: above `--preflight-memory-margin` (default 0.9) x GPU memory the
launch stops (`--preflight-memory error`, default) and lists the parts and the
suggestions that fit, each with its recomputed peak: the longest context
(multiple of 1024) that fits with the response shrunk in the same ratio, 2x
GPUs of the same type, the next larger GPU type. Only calibrated models can
stop a launch: for other models an over-limit estimate prints a warning and
never stops it. A model whose structure is unknown (no local or cached
`config.json` and not in `memory_estimate.BUILTIN_CONFIGS`) prints a
not-estimated notice and the launch continues. `--preflight-memory warn`
prints and continues; `off` skips the estimate with a warning. The run
manifest records the estimate per island (`preflight.memory`), and
`yeto launch --dry-run` shows it per island (`memory_estimate`).

## Elastic reconfiguration

`--rl-elastic` (off by default; fixed partition; resources manifest
`--rl-elastic-resources`, initial config, rollout cells) enables the
island-local reconfiguration controller:

- **Manual rollout add/remove/drain** with journalled transactions, expected
  epoch, deadlines and a watchdog; the controller restarts the learner in
  place with `--rl-elastic-restart-attempts`.
- **Same-shape cut/restore** (`TrainerGroup.save_cut/restore_cut`, journal,
  checkpoint store for multi-node rebuilds, see
  [Node loss and rebuild](#node-loss-and-rebuild-checkpoint-store)); there is
  no automatic re-entry of lost ranks.
- **Trainer DP change / role transfer** (`--rl-elastic-trainer-edges`): treat
  the flag as experimental.
- **Recommendation and auto mode** exist in code; auto is off by default.
- Fleet-level control across islands is out of scope (see
  [Supported Boundary](#supported-boundary)).

## Benchmark

[`scripts/benchmark_rl.py`](../scripts/benchmark_rl.py) runs up to three
local, equal-hardware real-Miles arms, selected with `--arms` (default
`single,federated,decoupled`; any other name is rejected):

| arm | purpose |
| --- | --- |
| `yeto-single-mM` | one strict Yeto island using all `M*G` GPUs |
| `yeto-federated-mM` | strict full-roster FedAvg across `M` islands |
| `yeto-decoupled-mM` | decoupled fragment synchronization across `M` islands |

`--dry-run` prints the plan followed by `RL_ENGINE ports` without GPUs (same
arguments as the decoupled example above, with `--arms
single,federated,decoupled`).

All arms match model/revision, LoRA, prompt stream, reward, seed, total GPUs,
optimizer steps, groups, trajectories, and action-token limits. Decoupled
learners freeze after the same local step budget; the syncer then performs
exactly one ordinary full-fragment consolidation sweep from the frozen
policies before marking and exporting the final artifact, so the comparison
does not depend on a network-dependent amount of local work. The report
covers held-out reward and pass@k, KL/ESS/clip fraction, phase timings,
throughput, GPU-hours and utilization, realized `H`, PULL-to-PUSH latency,
BCAST queue time, fragment payload traffic, and deltas versus the
single-island and federated controls. The harness uses real SGLang
generation, the real reward callable and real GRPO training only. See also
[RL_BENCHMARK.md](RL_BENCHMARK.md).

A change to the decoupled path is accepted against a `ports` reference run:
the same configuration under `strict-avg`, or the single-island baseline
(`yeto-single-mM`), with equal model, data, reward, seed, GPUs and step
budget (`scripts/benchmark_rl.py --arms single,federated,decoupled` runs
both). Held-out reward and pass@k must not regress beyond seed noise, and the
invariants in the [Development Guide](#development-guide) must hold.

## Partial routed experts (any MoE model)

`--tuning full --rl-expert-selection FILE` with the generic recipe trains the
routed experts an `in_place` selection names and freezes every other
parameter (attention, dense MLPs, shared experts, routers, embeddings, MTP).
It needs a full-parameter sync (`--rl-sync-preset full-parameter
--rl-sync-full-parameter-rounds async`, or a no-sync island). Any MoE model
the pinned Megatron-Bridge reads works; nothing is model-specific:

- The selection keeps Megatron's expert order: EP rank `r` holds experts
  `[r*n/ep, (r+1)*n/ep)` and trains `num_trainable/ep` of them in every MoE
  layer, so no router permutation is needed. Build one from the checkpoint's
  `config.json` (the expert count and the MoE layers come from
  `yeto.rl.moe_geometry`):

  ```bash
  python -m yeto.rl.adapters.miles.models.partial_experts.selection \
    --layout in_place --hf-config <checkpoint>/config.json \
    --num-trainable 16 --ep-size 4 --mode uniform --output expert_selection.json
  ```

  `--mode random --seed N`, `--payload` (rollout routed experts) or
  `--counts` (router counts) pick the experts instead; `--validate FILE`
  checks a file.
- The launcher checks the file, its EP size against `--expert-parallel` and,
  when `config.json` is readable, the expert count and MoE layers. The island
  checks the same against its Megatron-Bridge provider.
- On every trainer rank a model-provider hook freezes each chunk before DDP
  wraps it (`partial_experts/in_place.py`; experts must be individual
  parameters, `NVTE_GROUPED_LINEAR_SINGLE_PARAM=0`; the island sets both
  switches and forwards them to the Ray workers through the job `runtime_env`).
  The router's expert bias stays fixed (`--moe-router-bias-update-rate 0`).
- Only the selected experts have FP32 masters, so Miles' full-parameter
  export and the syncer fragments carry only them; the layout check requires
  exactly that subset per layer. Each EP rank pushes its own experts.
- Publication to the rollout engine is Miles' full `update_weights`.

`--rl-model-recipe kimi_k31` keeps its own `slot_order` selections (below);
the generic recipe refuses them, and the K3.1 recipe refuses `in_place` ones.

## Kimi-K3.1 trainable forms

`--rl-model-recipe kimi_k31` trains one of two forms:

- `--tuning full` (production): the routed experts named by
  `--rl-expert-selection` train in place (64 of 896 per MoE layer is the
  production setting; any count `--expert-parallel` divides works), next to the
  frozen MXFP4 experts. The launcher validates the selection file (schema,
  sha256, EP size, and the MoE layers when the checkpoint's `config.json` is
  readable) and the dry run prints `kimi_k31_full.memory`, a rough per-GPU
  budget with warnings for long sequences (for example 262144 tokens with
  `--context-parallel 1`). Build a selection with
  `python -m yeto.rl.adapters.miles.models.partial_experts.selection`
  (`--validate FILE` checks one).
- `--tuning lora` (infrastructure tests): an adapter over the frozen checkpoint.
  `--lora-targets auto` is `attention`. `all-linear` also adapts the dense MLP,
  the shared expert and every routed expert; an A-card vLLM sampler keeps the
  routed experts as MXFP4 bytes and merges each release into BF16 weights, so it
  can only apply attention (and BF16 dense/shared) adapters. A
  `--rl-sample-role trainer` launch therefore refuses `all-linear` unless
  `--rl-sampler-engine sglang` declares samplers that serve MoE LoRA; with
  `--rl-sampler-engine vllm` it names the reason. Behind the syncer only
  `attention` is accepted.

Known limitation (`--tuning full`): the yeto optimizer patch
(`models/kimi_k31/ports_runtime.py`) does not reach the Ray workers today. The
island sets `YETO_K31_PARTIAL_EXPERTS_PORTS` and installs the patch in the
driver after Ray has started; the optimizer is built in the trainer actors,
which receive neither `YETO_K31_PARTIAL_EXPERTS_PORTS` nor
`YETO_K31_PARTIAL_EXPERT_LR` (the job `runtime_env` does not forward them and
`sitecustomize` has no K3.1 branch). So the FP32 optimizer-master check does
not run in the workers, `YETO_K31_PARTIAL_EXPERT_LR` has no effect, and the
trainer uses Miles' default optimizer. The expert freeze is unaffected: it is
Miles' `--partial-experts-selection` argument, which every actor receives.

A trainer island (`--rl-sample-role trainer`) reads groups from the store, not
`--data` rows: its `--data` may be a local file without a revision.

### AdamW epsilon (`--rl-adam-eps`) for full-parameter long-context RL vs. K3.1 partial experts

By default, Miles/Megatron-LM uses `--adam-eps 1e-08`, and the Kimi-K3.1 partial-experts recipe pins `--adam-eps 1e-08` explicitly in its argv so pin bumps cannot change it silently. Pass `--rl-adam-eps <float>` (positive finite float) to override the trainer's `--adam-eps` explicitly without emitting duplicate recipe flags.

- **Full-parameter long-context RL (unfrozen `embedding` / `lm_head`, `--seq-len >= 32768`)**: rarely sampled vocabulary rows receive sparse gradients under long contexts, where `adam_eps <= 1e-8` can amplify AdamW second-moment noise and drift unsampled token rows. Evaluate `--rl-adam-eps 1e-7` for new runs. When a full-parameter Miles run with unfrozen `embedding`/`lm_head` and context length `>= 32768` keeps an effective `adam_eps <= 1e-8`, the launcher and island startup emit a non-blocking `[launcher] advisory` / `[rl] advisory` (and dry-run plans list it under `advisories`).
- **Kimi-K3.1 partial experts (`--rl-model-recipe kimi_k31`) and LoRA (`--tuning lora`)**: `embedding`, `lm_head`, and norm weights stay frozen (no unsampled vocabulary row drift), so Kimi-K3.1 keeps its default `1e-08` and neither K3.1 partial experts nor LoRA triggers the advisory.
- **Resume fingerprint**: `adam_eps` is recorded in the round-cut run fingerprint whether set via `--rl-adam-eps`, a recipe default, or extra argv. Resuming a cut with a different `adam_eps` is refused with both values unless `--rl-resume-allow-config-change` is passed.

### Kimi-K3.1 synced islands (decoupled DiLoCo): launch checks

A K3.1 trainer island behind the full-parameter sync (`--tuning full
--rl-model-recipe kimi_k31 --rl-sync-preset full-parameter`, or `decoupled`,
which routes there) holds more than a buffer trainer, so the dry run checks it
before anything is ordered. None of these checks apply to a buffer trainer
(`--rl-single-island-no-sync`, the async GRPO form): its plan is unchanged.

- **Fragments.** The island's FP32 layout lists only the selected experts
  (Miles names them `decoder.layers.L.mlp.experts.trainable.linear_fc1.weightS`,
  S the EP slot). The launcher plans it from the selection and the parallel
  shape (`yeto/rl/adapters/miles/models/kimi_k31/layout.py`; no `config.json`
  needed) with the island's own owner rule (one owner per expert data-parallel
  group) and the fragment bound `--rl-sync-fragment-max-bytes`. A `--fragments`
  the islands would not build is refused with
  `--fragments N does not match the layout the trainer islands build: ... Set --fragments M`.
  The dry-run plan carries the layout as `kimi_k31_full.fragments`. Without
  `--decoder-first-pipeline-num-layers` / `--decoder-last-pipeline-num-layers`
  (in `YETO_MILES_TRAIN_EXTRA_ARGV`) and with PP not dividing the layers, the
  stage split is a guess and a mismatch only warns. Example: 128 experts at
  PP4 x TP8 x CP2 x EP16 (stages 23/23/23/24) build 752 fragments; 256 experts at
  PP4 x TP8 x CP4 x EP32 build 1504.
- **Expert ownership.** At start-up the island checks that every selected
  expert has exactly one owner rank (slots mapped back to expert ids through the
  selection's `slot_order`); a duplicated owner names the expert and both ranks.
- **Optimizer offload.** With `--rl-optimizer-offload-fraction` the distributed
  optimizer shards the FP32 master of every parameter replicated on more than
  one rank (the K3.1 experts over EDP = TP x CP x DP / EP ranks; dense
  parameters over DP x CP ranks). No Miles pin reads sharded offloaded masters
  yet (pins feature `dp_sharded_master_offload`), so such a launch is refused:
  `the full-parameter sync at DP 1 needs its FP32 masters on the device: ...
  Either --expert-parallel 16 (EP = TP x CP x DP gives EDP 1), or drop
  --rl-optimizer-offload-fraction`. Pick EP so that EDP is 1 (an 8-node island at
  PP4 x TP8 x CP2 x DP1 takes EP16), or drop the offload.
- **Island host memory** (`ssh:` islands, the inventory's `host_memory_gib`):
  per node, the optimizer offload through the measured host fit
  (58.6 + 1.918 x O GiB), plus the sync's FP32 anchors (4 B x trainable
  parameter) and the in-flight broadcasts (`--rl-sync-fragment-pipeline` x the
  fragment bound). A multi-node island keeps each anchor and each staged
  broadcast on its owner rank's node, so a node holds the anchors of its own
  experts (128 experts at PP4 x TP8 x CP2 x EP16 on 8 nodes: 173-189 GiB a
  node); node 0 also holds the chunks it forwards to the owner nodes, at most
  `YETO_FULL_PARAMETER_OWNER_PUT_INFLIGHT` (default 4) chunks of 256 MiB. With
  `YETO_FULL_PARAMETER_OWNER_NODE_SYNC=0` (the driver path) every anchor sits on
  node 0: about 1.42 TiB at 128 experts, 2.83 TiB at 256. A refusal names the
  node and each part; the record also gives the raw sum without the host fit.
- **Syncer host.** The syncer keeps params + momentum (8 B) of every trainable
  parameter, split over `--syncer-shards` processes that all run on the one
  syncer host, plus each shard's in-flight rounds. The total is checked against
  `--syncer-memory` (GB); a refusal gives the smallest `--syncer-memory` that
  fits (`raise --syncer-memory to at least N`) and, when one shard alone is
  larger than the host, the `--syncer-shards` such hosts would need. 256 experts
  need about 5.7 TiB of syncer state; the plan carries the estimate as
  `kimi_k31_full.syncer_memory`.

A synced island of a generic model gets the same two estimates. Its `ssh:` hosts
count the anchors, the in-flight broadcasts and node 0's forwarded chunks on top
of the trainer state, per node; a node over the line is refused. Its syncer is
estimated from the model's parameter count (8 B x parameters plus the in-flight
rounds) and only warned about, with the `--syncer-memory` it needs:
`--syncer-memory` sizes a syncer VM, and a generic fleet's syncer often runs on
the head, on Modal or in an on-site service. Its `--fragments` is checked against
the dense Qwen3 layout at any PP: the stage split is the one yeto gives Megatron
(even, or the larger half of the remainder on the first stage). Only a split set
in `YETO_MILES_TRAIN_EXTRA_ARGV` (`--decoder-first/last-pipeline-num-layers`,
virtual pipeline stages) leaves the count an estimate, which is printed as a
warning naming the flag.

Every memory refusal follows `--preflight-memory {error,warn,off}`: `error`
(default) stops the launch, `warn` prints and continues, `off` skips the check.
Wrong `--fragments` and the offload rule always stop the launch: the islands
would refuse the same after loading the model.

## Buffer-trainer releases and spot rollout islands

These options apply to a buffer trainer (`--rl-sample-role trainer`) that
publishes policy releases to separate rollout islands.

- **Background releases** (`--rl-release-background`, island entry; needs
  `--rl-release-delta-full-every N`): the trainer writes each staged release
  on the training thread, then encodes, digests and uploads it on a worker
  thread while the next rounds train. At most one release is in flight; the
  next publication waits for it, and a failed background release raises
  there. Single trainer only.
- **Sparse weight updates** (sampler spec `engine.options.sparse_update`,
  `off` by default, or `auto`): when a release was rebuilt from the served
  one with change tracking (`YETO_RL_MIRROR_TRACK_CHANGES=1`), the SGLang
  adapter writes only the changed elements on every rank instead of a full
  reload. It falls back to a full reload when the release has no change
  manifest, changes more than `sparse_max_ratio` (default 0.05) of the
  elements, or touches a tensor the startup probe could not map, and reloads
  in full after a failed write or check. bf16 weights only; quantized
  weights and models whose `load_weights` derives tensors are not supported.
- **MFU of a hybrid model**: `python -m yeto.rl.hybrid_flops TAPE --config
  config.json --gpus N --gpu CARD` prints one JSON line per trained round
  (`step_mfu`, `wall_mfu`) from the trainer's event tape, for models whose
  framework MFU counter does not cover them (Nemotron-H).

- **Role switch of an engine sampler island** (`python -m
  yeto.rl.engine.role_switch --spec SPEC`, `yeto/rl/engine/role_switch.py`):
  the island starts as an engine sampler (its spec plus a `role_switch`
  section) and, when the section's trigger fires at a round boundary
  (`after_seconds`, `after_groups` written by this node, the local marker
  `$YETO_ROLE_SWITCH_MARKER`, or the store marker
  `convertible/<node>/switch.json` that `role_switch.write_switch_marker`
  writes), stops its engine process, checks the device memory is free and
  runs `role_switch.trainer.command` (the trainer island's learner command,
  `--rl-sample-role trainer --rl-single-island-no-sync --tuning full`) in the
  same container. The trainer reads every island's buffer shard from the
  newest cut's watermark; the role record `convertible/<node>/role.json`
  carries the watermark per shard. With `then_sampler` the node comes back
  as a sampler on the newest release (`base_dir`/`base_version`, gated by the
  spec's `expert_selection_sha256`). This is the full-parameter sibling of
  the convertible pool below: a Miles colocated node converts in place; an
  engine sampler island restarts as a trainer process. Unlike the pool,
  `--tuning full` is accepted on convertible nodes and on synced K3.1
  trainers (`--rl-model-recipe kimi_k31`), which release whole checkpoints.
- **Short rounds and padding** (buffer reader): Miles trains exactly
  `rollout_batch_size x n_samples_per_prompt` samples. A round the buffer
  cannot fill with whole groups (short groups, groups dropped as too small,
  a group carried over to the next take) is topped up with padding samples:
  copies of the round's shortest real sample with `loss_mask` 0,
  `remove_sample` set and `metadata.yeto_padding`, each in a one-sample group
  of its own (advantage 0). They add no loss term, but Miles still divides
  the round's loss by the full global batch, so **the real samples' gradient
  shrinks by the padded fraction** (a round 25% padded trains its real
  samples with 0.75 of their gradient). yeto does not rescale it. Watch
  `sample_buffer/padded_fraction` (and `sample_buffer/padded_samples`) on the
  trainer's metrics: a fraction that stays high means the samplers do not
  keep up (raise the sampler count or `max_policy_age`) and the effective
  learning rate is lower by that factor. The rollout metrics
  (`rollout/*`) leave padding samples out.

Spot rollout islands on Nebius have four operator tools in
`yeto/rl/spot/` (each with `--help`):

| module | role |
| --- | --- |
| `python -m yeto.rl.spot.spot_plan` | write the sampler spec and environment of one rollout island VM |
| `python -m yeto.rl.spot.watchdog` | launch and keep one island VM alive: walks GPU x region x on-demand/spot candidates, deletes stuck or preempted VMs, stops at `--budget-usd` or a stop file (`--dry-run` prints the candidate order). The machine calls go through the sky rollout provider (sky SDK); for new runs prefer a sky rollout pool (`"provider": {"kind": "sky"}`). The provider path has run on real machines on AWS and on Nebius (one preemptible L40S node, 2026-11-25) |
| `python -m yeto.rl.spot.s3_delivery` | `publish-loop` on the trainer host and `pull-loop` on the VM: deliver releases through S3 with sha256-checked manifests |
| `python -m yeto.rl.spot.patrol` | read trainer/sampler tapes, VM and sandbox usage and spend; exit 0/1/2 for quiet/warn/stop, `--act` runs the stop-loss |

## Observability

Island JSONL records include:

- rollout ID, exact policy token/hash, and full fragment-version vector;
- group, trajectory, action-token, reward, KL, ESS, clip, and timing metrics;
- applied and submitted fragment IDs, fragment tensor payload bytes, delta
  norm, realized `H`, PULL-to-PUSH time, and BCAST queue time;
- full-policy apply time, snapshot publications, and optimizer-reset count;
- hook duration and whether the hook performed finalization;
- `applied_lr` / `applied_lrs`, the learning rate the round's optimizer steps
  applied (see [Learning-rate schedule](#learning-rate-schedule)).

The syncer tape remains authoritative for outer step, fragment, exact base,
round attempt, full responder roster, Nesterov update norm, merge time, and
layout fingerprint. The read-only fleet dashboard (`yeto dashboard
serve/export`, [DASHBOARD.md](DASHBOARD.md)) reduces these tapes, the syncer
tape, controller journals and the head's `fleet.jsonl` into one view; it is
not a data source and changes no run state.

Payload traffic counts PUSH, ordinary BCAST, and ordinary final-cut fragment
tensors. It intentionally excludes message headers, framing, chunks, and
control messages.

## Development Guide

The implementation is intentionally confined to the RL boundary:

| area | responsibility |
| --- | --- |
| `yeto/rl/core.py` | canonical LoRA, deterministic RL fragments, policy snapshots |
| `yeto/rl/decoupled.py` | raw anchors, BCAST/PULL/PUSH state, final cut and benchmark consolidation |
| `yeto/rl/engine/driver.py`, `yeto/rl/engine/bridges.py` | island loop, outer-sync sessions, island progress |
| `yeto/rl/adapters/miles/island_entry.py` | Miles argument mapping and runtime configuration |
| `yeto/rl/adapters/miles/pins.py` | Miles/SGLang fork pins and the island image |
| `yeto/rl/export.py` | authoritative checkpoint to standard PEFT |
| `yeto/rl/initial_adapter.py` | validated Decoupled PEFT policy warm start |
| `scripts/benchmark_rl.py` | equal-work single/federated/decoupled comparison |
| `syncer/src/` | general fragment scheduler and outer optimizer |

Preserve these invariants when extending the path:

1. A trajectory group uses one real complete policy snapshot.
2. A fragment update uses its exact raw anchor and complete fixed roster.
3. Ordinary local hooks never wait for remote quorum or merge.
4. In-process fragment apply preserves inner optimizer moments and scheduler
   progress.
5. Only the exact final syncer cut may become the exported adapter.
6. A new phase may reuse policy tensors, but never prior optimizer or progress
   state.
7. Rust, SFT, diffusion, local PPO, and generic recovery behavior do not change
   without a separately reviewed design.

Focused verification:

```bash
python -m pytest -q \
  tests/test_rl_core.py tests/test_rl_decoupled.py \
  tests/test_rl_export.py tests/test_rl_initial_adapter.py \
  tests/test_rl_launcher.py \
  tests/test_rl_integration.py tests/test_rl_benchmark.py
```

When Miles is upgraded, re-copy the vendored MIS helper
(`yeto/rl/algos/vendor/miles_mis.py`) and re-review the algorithm flag table;
see [RL_ALGORITHMS.md](RL_ALGORITHMS.md#when-miles-is-upgraded).
