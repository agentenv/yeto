# Sandbox hosts: `yeto sandbox` and dispensing by readiness

`yeto sandbox` prepares the task environments of an agentic RL run on one or more sandbox hosts
(docker daemons that Harbor's `remote-docker` provider drives), and records in the run store which
task is ready where. The store dispenser reads that record and gives a sampler only tasks that are
ready on its host, and only as many as its sandboxes can start now.

## Task sets

A task set is a directory of Harbor task directories:

```
<task>/task.toml               [environment] docker_image = "..." (optional when a Dockerfile is present)
<task>/environment/Dockerfile  build context of the task image (optional when docker_image is pullable)
<task>/tests/  <task>/solution/
<task>/yeto-sidecars.json      optional: long-lived services this task needs on the host
```

A sidecar declaration (per task, or for the whole set in `sidecars_file` as
`{"tasks": {"<task id>": {...}}}`):

```json
{"sidecars": [{"name": "task-server", "image": "ts:task-1", "build": "server/", "port": 9111,
               "host_port": null, "container_name": null, "env": {"AUTH_TOKEN": "..."}, "health": "/health"}],
 "prefetch": ["runner-image:tag"]}
```

- `host_port`: fixed host port. Without it a free port of the host's `port_range` is allocated
  (ports already published on the host are skipped) and kept across re-runs.
- `container_name`: a container of that name that already runs `image` is **adopted**: recorded as
  ready, never restarted, never removed. A container of that name with another image is an error
  for that task, and the container is left alone.
- The published port binds the host's docker bridge gateway, probed per host.
- Text files of the task may contain `{{yeto.sidecar.<name>.url}}`, `{{yeto.sidecar.<name>.host}}`,
  `{{yeto.sidecar.<name>.port}}` and `{{yeto.host.bridge_ip}}`. `prepare` writes a rendered copy of
  each task per host into the stage directory (`--stage-dir`, default
  `~/.yeto/sandbox/<run>/stage/<host>/<task>`), and rsyncs it to `sync_to` when the host has `ssh`.
  The sampler node of that host must use that copy as `HARBOR_TASKS_DIR`.

## Configuration: `agentic.envs`

The same object is read from the sampler spec (`agentic.envs`) or from a standalone JSON file.

| Key | Meaning | Default |
|---|---|---|
| `run` | Label put on every container and image yeto starts or builds (`yeto.sandbox.run`). `teardown` removes these and the run's Harbor trial containers (`ai.yeto.run=<run>`) with their compose networks; nothing else. | required |
| `ready_key` | Manifest path in the run store. | `sandbox/ready.json` |
| `require_validation` | Dispense a task only after oracle and nop passed. | `true` |
| `affinity` | `strict`: a sampler takes only tasks ready on its own host. `prefer`: its own host first, then sidecar-free tasks ready on another host. | `strict` |
| `pull_parallel`, `build_parallel`, `validate_parallel` | Concurrency per host. | 4, 2, 4 |
| `hosts[]` | `name`, `docker_host` (`ssh://user@host`), `ssh` (optional, for disk, health checks and sync), `max_sandboxes` (host capacity, every owner's containers counted), `port_range`, `sync_to`. | |
| `tasksets[]` | `name`, `tasks_dir`, `ids`, `image_source` (`auto`: pull, else build; `pull`; `build`), `image_repo`, `agent_base` (`image`, optional build `context`), `bake_runtime` (`pi`), `sidecars_file`. | |

Bridge address, docker data-root and used ports are probed on each host, never configured.

`bake_runtime: "pi"` builds `FROM <task image>` plus the pinned pi install, tagged
`<image_repo>:<task>-pi-<hash>`, and points the rendered `task.toml` at it, so a trial finds pi
preinstalled and skips the per-trial apt/nvm/npm install. Task sets whose Dockerfile already starts
from a pi base image (`agent_base`) do not need it.

## Commands

```
yeto sandbox prepare  --envs spec.json --store <run store> [--host h] [--task id] [--stage-dir d]
yeto sandbox validate --envs spec.json --store <run store> [--out passed.txt] [--force]
yeto sandbox status   --envs spec.json --store <run store>
yeto sandbox teardown --envs spec.json --store <run store> [--images] [--dry-run]
```

- `prepare` is idempotent: present images and running sidecars with the same declaration are left
  alone. A task that fails is recorded with its error and the others go on; the exit code is 1
  when any task or host failed. Re-running finishes only what is missing.
- `validate` runs the oracle agent (must score 1) and the nop agent (must score 0) through yeto's
  Harbor path on each host. A wrong score marks the task failed; an infrastructure error leaves it
  unchecked, to be retried by the next `validate`. A task whose image digest changed is checked
  again.
- `status` prints, per host: running containers against `max_sandboxes`, this run's containers,
  free disk under the docker data-root, image readiness, sidecar health and how many tasks are
  dispensable.
- `teardown` lists containers with `yeto.sandbox.run=<run>`, checks each one's label again, and
  removes those only. Adopted containers, Harbor trial containers and other people's containers
  are never removed.

## The readiness manifest

`<run store>/sandbox/ready.json` (schema `yeto.sandbox-ready/v1`) holds host facts and, per task
and host: `prepared`, `image`, `digest`, `sidecars` (container, port, URL, adopted), `error`,
`prepared_at`, and `validation` (`passed` true / false / null, `oracle`, `nop`, `reason`, `at`).
Commands read, merge and write it; do not run two of them on the same run at once.

## Dispensing

With `agentic.envs` in the sampler spec and `prompts.dispense.backend: "store"`, each ledger scan:

1. reads the manifest (one read per scan). The manifest is a runtime filter, not part of the
   dispenser plan: every sampler keeps the same plan whatever the manifest says;
2. settles `dropped` every slot of a task whose validation failed, with the reason
   (`validate_failed: <host>:oracle_reward=0.0`);
3. claims only tasks that are ready (on the sampler's host under `strict`); a task that becomes ready
   later is claimed at a later scan;
4. claims at most `free // n` groups (`n` = `sampling.n`), where `free` is the smaller of the
   process cap (`HARBOR_MAX_SANDBOXES` minus held slots) and the host's `max_sandboxes` minus its
   running containers (probed at most every 15 s). With no room it claims nothing and emits
   `rl_dispense_wait_capacity`, so no lease is held by a task waiting for a sandbox.

The sampler's host is `YETO_SANDBOX_HOST` (a host name), else the host whose `docker_host` equals
`HARBOR_ENV_KWARGS.docker_host` or `DOCKER_HOST`, else the only host.

## AgentENV gateways with several worker nodes

`yeto sandbox prepare --gateway NAME` publishes each task image on an AgentENV gateway
(`aenv build --image`), and trials (validate, rollouts) cold-start microVMs from it. One AgentENV
scheduler / gateway can drive several worker nodes. Then **every worker node must use the same
snapshot repository**: the scheduler (`round_robin` / `random`) places a create without looking
where an image is, and an image published on one node is written to that node's repository only
(AgentENV docs `docs/src/deployment/static-multi-node.md` and
`docs/src/concepts/sandboxes/starting.md`, v0.2.5). Without a shared repository, measured on two
nodes (12-07):

- a create that lands on the other node is refused `HTTP 400: image tag '<name:tag>' was not found`
  (by tag) or `HTTP 400: published OverlayBD image 'sha256:...' was not found` (by digest); about
  half of the validate and rollout trials fail this way, and turning on `[p2p]` does not help;
- `aenv build` itself can fail now and then, when the scheduler sends its two steps (create the
  build record, run the build) to different nodes.

With one shared repository (an S3-compatible bucket, e.g. `rclone serve s3` on one host) four
microVMs of the same image started on the two nodes, two each.

Set it on **every** worker node (the same values on each), in the node's AgentENV config:

```toml
# an S3-compatible object store all nodes reach (AgentENV v0.2.5 keys,
# docs/src/configuration/reference.md)
[snapshot]
repository_backend = "oss"

[backend.oss]
endpoint = "http://s3.example.internal:9000"    # the same bucket and prefix on every node
bucket = "aenv-repo"
prefix = "repo/"
region = "us-east-1"                              # required, also for a non-AWS store
addressing_style = "path"                         # e.g. MinIO / rclone serve s3
access_key_id = "..."                             # or credential_process = "..."
access_key_secret = "..."
cache_max_size_gb = 10                            # node-local cache of the repository
```

```toml
# or a file system every node mounts at the same path (NFS, CephFS, ...)
[snapshot]
repository_backend = "posix_fs"

[backend.posix_fs]
snapshot_store = "/mnt/shared/aenv-snapshot-store"
```

Restart the nodes after the change. Images published before it stay in the old node-local
repository: run `prepare --gateway NAME --recheck` so every task is published again into the shared
one, then `yeto sandbox doctor` to confirm.

Published images are only ever added: AgentENV has no API that deletes one, so the shared
repository only grows (about 2.2-2.4 GiB per prepared task measured). Give it its own capacity,
apart from the nodes' local disks, and size it for every task you will prepare. The gateway disk
guard (`min_free_gb`, the least free space over the nodes from `GET /nodes`) does not see an
object store's or a shared file system's capacity.

How yeto reports and checks it:

- A create refused as image not found by a gateway whose `GET /nodes` lists more than one node
  raises `AgentenvImageNotOnNode`; its message names the missing shared repository and the
  settings above. It is an infrastructure failure: validate records the task as infra (checked
  again by the next validate, listed apart from task problems in `yeto sandbox problems`), and a
  sampler retries the trial. With one node the refusal reads as before (the image was never
  published: `aenv build --image`).
- `yeto sandbox doctor --envs spec.json --gateway NAME [--store <run store> | --image aenv/<name>:<tag>]
  [--per-node 2] [--timeout-s 300]` reads `GET /nodes`; with more than one node it starts
  `per-node` x nodes microVMs of one published image at once (an image the readiness manifest
  records for the gateway, a single-image task first, unless `--image` names one), holds them until
  all answered, and deletes them. Each carries owner labels (`yeto_shard=doctor-<gateway>`) and a
  10-minute TTL, and a labelled sweep runs at the end, so nothing is left behind. Exit 0: passed
  (or a single node); 4: a create failed (the message says what to configure); 2: node count
  unknown or no image to start.
- `validate --gateway` runs the same check first when the gateway has more than one node and an
  image is already published there, and stops with exit 4 when it fails, before any task runs
  (`--no-doctor` skips it). `prepare --gateway` runs it too but only warns and goes on: prepare
  is also how images get into a repository the nodes share from now on. With one node, or
  `GET /nodes` not answering, both start as before. A sampler start logs a warning when the
  gateway has more than one node.
