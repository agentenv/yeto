# Session host topology (agentic engine samplers)

An optional topology for agentic engine samplers in which the agentic sessions
live in one long-lived process, the **session host**, while the inference
engines that generate for them can fail and be replaced underneath it. It is
off unless a sampler spec declares `session_host`; a spec without it runs
exactly as before.

*Status: covered by CPU tests and fake-engine end-to-end tests; the fault
injection runs on GPUs (one engine killed while trials run, an engine node
replaced) are not done yet.* The Kimi K3.1 customer configuration
([KIMI_K31_ASYNC_RL_GUIDE.md](KIMI_K31_ASYNC_RL_GUIDE.md)) does not use it.

## Contents

1. [What it is and when to use it](#1-what-it-is-and-when-to-use-it)
2. [Deployment requirements](#2-deployment-requirements)
3. [Configuration](#3-configuration)
4. [Start order and commands](#4-start-order-and-commands)
5. [Failure behaviour](#5-failure-behaviour)
6. [Observability](#6-observability)
7. [Known limitations](#7-known-limitations)

---

## 1. What it is and when to use it

In the default topology one sampler process on a GPU node holds everything:

```
[sampler node: GPUs, lease ends, OOM, reclaim]
  engine sampler process
    +-- records proxy (records gateway, chain registry, every trajectory's tokens)
    |     +-- vLLM server (child process)
    +-- Harbor trials (docker CLI over ssh to the sandbox host)
    +-- buffer writes, dispenser leases
  tunnel helper: ssh -R <sandbox host>:<port> -> records proxy
[sandbox host] trial containers; the agent calls the records proxy through the tunnel
```

When vLLM exits (for example exit 137), the node is reclaimed or it reaches
its lease end, every running trajectory is lost: the records proxy's state dies
with the process, the next incarnation sweeps the trial containers, and the
tasks start again from scratch. A 1M-context trajectory can lose hours of
generation that way.

With a session host the sessions move to the sandbox host, which is a
long-lived CPU machine that is not preemptible. The GPU nodes only serve
generations:

```
[session host = the remote-docker sandbox host, not preemptible]
  engine sampler process in host mode
    +-- records proxy on the docker bridge address (session_host.proxy_listen)
    +-- Harbor trials, docker on the local socket (session_host.docker_host)
    +-- buffer writes, dispenser leases, sandbox labels: the host's incarnation
    +-- engine pool: one vllm-agent adapter per engine
          data plane    -> 127.0.0.1:<vllm port>  --+
          control plane -> 127.0.0.1:<agent port> --+-- reverse tunnels from the engine nodes
[engine node]  engine agent (fetches, loads, checks releases; restarts vLLM) + vLLM server
[engine node]  ...
```

What changes:

- An engine that fails is taken out of the routing. Its calls in flight are
  dropped as a whole (no token of them is recorded) and sent again to another
  engine with the trajectory's whole token stream, which that engine prefills.
  The agent in the sandbox sees a slower reply, never an error. The sandbox,
  the turns recorded so far and the trajectory id stay as they are.
- The host owns the sandbox labels, the dispenser leases, the buffer writes and
  the round guard (its own incarnation). An engine restart or replacement
  sweeps no sandbox, and the host keeps renewing its leases while engines come
  and go, so no position it holds is handed to another sampler.
- The host decides when weights change (the `turn` switch runs on the host);
  each engine node's agent fetches the release into its own cache and loads it
  in place. The host holds no weights and no GPU.
- The agents in the trial containers reach the records proxy on the host
  itself, so no tunnel from a GPU node to the sandbox host is involved, and the
  agent's base URL does not change when an engine node is replaced.

Use it when trajectories are long enough that losing them to an engine
failure costs real time (long agentic tasks, 262k-1M contexts), and when the
engines run on machines that come and go (NC lease ends, spot capacity). Do
not use it when no machine that is not preemptible can host the sessions: the
session host is a single point of failure for every session it holds
([section 5.5](#55-the-session-host-fails)).

The default topology stays the right choice for a single fixed engine where
an engine failure is rare and the restart is cheap.

## 2. Deployment requirements

### 2.1 The session host machine

- **The sandbox host itself.** The session host runs on the `remote-docker`
  sandbox host whose daemon starts the trial containers. `session_host.host`
  names its `agentic.envs.hosts` entry (or `"setup"`, the host of
  `agentic.setup.sandbox.docker_host`). An entry marked `"preemptible": true`
  is refused, and so is a process started with a spot reclaim marker
  (`YETO_SPOT_RECLAIM_MARKER`) in its environment.
- **Python.** Python 3.11 or newer, a yeto checkout with its package
  dependencies, the pinned Harbor build (`HARBOR_VERSION` / `HARBOR_COMMIT` in
  `yeto/rl/harness/harbor/pins.py`, installed with `install_spec()`), and
  `aiohttp` for the records proxy. `run_session_host.sh` checks that yeto
  imports and that `safetensors`, `boto3` and `httpx` are installed
  (`--pip-install` installs the missing ones). The host needs no GPU and no
  model weights; its memory grows with `agentic.max_in_flight` (every live
  trajectory's tokens are kept in memory).
- **Docker.** The docker daemon and the docker CLI with the compose plugin.
  The host process's user must be able to use the daemon's socket
  (`session_host.docker_host`, default `unix:///var/run/docker.sock`). Harbor's
  `remote-docker` environment reads the daemon from `DOCKER_HOST`; the host sets
  it for you: with `DOCKER_HOST` unset it starts with `DOCKER_HOST` set to
  `session_host.docker_host` (and logs that), with `DOCKER_HOST` already that
  socket it changes nothing, and with `DOCKER_HOST` naming another daemon it
  refuses to start (exit 2: a session host drives its own machine's daemon).
  A `docker_host` in `HARBOR_ENV_KWARGS`, if you set one, must be the same value.
- **Local files.** The model's tokenizer directory (`session_host.tokenizer`;
  only the tokenizer files, no weights), the task directories
  (`HARBOR_TASKS_DIR`) and the records proxy's path secret file
  (`YETO_RECORDS_PROXY_SECRET_FILE`), as on a sampler node.
- **R3 layer counts (no weights needed).** With R3
  (`engine.options.return_routed_experts`) the host shapes the routed experts
  with the model's MoE layer count and leading dense layer count. It takes them,
  in this order, from `engine.options.moe_layers` / `engine.options.dense_layers`,
  then from `<engine.server.base_dir>/config.json` if that file is readable on the
  host, and for any count still unknown from the engine agent: every agent
  reports the counts its engine started with (`r3_layers` in `GET /agent/state`
  and in every attach answer, read from the checkpoint on the node). So the host
  needs neither the weights nor `config.json`. If a count is known on both sides
  and the values differ, the engine's attach is refused. The attach is also
  refused with R3 on when no source gives a MoE layer count (an agent from an
  older yeto, or a node engine without R3). The message says how to fix it:
  mount `config.json` on the host under the same path, or set
  `engine.options.moe_layers` (and `options.dense_layers`). A plain `vllm-remote`
  engine sampler, which has no agent, refuses this case at its start, before any
  engine is attached.
- **Credentials.** The object store credentials (`--r2-env-file`: the host
  writes the buffer, renews leases and reads the release records) and the
  engine agents' shared secret (`session_host.engines.agent_secret`).
- **sshd, for the engine nodes' reverse tunnels.** The engine nodes connect to
  the host (they only need the host's ssh port; nothing else is opened on the
  host) and forward two ports each to the host's `127.0.0.1`:
  - a **dedicated tunnel user**, not the user that runs docker (that login is
    root of the sandbox host). An engine pool refuses the docker host's user
    as `engine_tunnel.user`;
  - **`GatewayPorts no`** for that user (`clientspecified` also keeps the
    forwards on the loopback address; `yes` is refused by
    `run_session_host.sh --tunnel-user`, and at run time the host takes out an
    engine whose port listens on any address other than `127.0.0.1`). vLLM's
    dev-mode routes and the engine agent must never be reachable from a
    sandbox;
  - **`ClientAliveInterval 15` and `ClientAliveCountMax 4`** in a `Match User`
    block for that user, so that the forwards of a node that vanished are
    released after about a minute instead of TCP keepalive's two hours (a
    replacement may need the same port);
  - sshd must allow remote port forwarding for that user (its default);
  - one `authorized_keys` line for the tunnel key that allows nothing but the
    forwards:

    ```
    restrict,port-forwarding,permitlisten="127.0.0.1:31000",...,permitlisten="127.0.0.1:32015",command="/bin/false" <tunnel public key>
    ```

    with one `permitlisten` per port of both ranges (`pool --dry-run` of an
    engine pool prints the exact line).
- **Ports on the host.** The records proxy's port (`session_host.proxy_listen`)
  on the docker bridge address, and the two loopback port ranges the engines
  forward to (`session_host.engines.pool.vllm_ports` and `agent_ports`, or the
  ports of `session_host.engines.static`). The ranges must not overlap each
  other or the proxy's port.

### 2.2 Engine nodes

- The sampler image (the vLLM build the sampler spec's `engine` section
  describes) and docker, as for an engine sampler node.
- `engine.server.in_place_reload: true`. The adapter then starts vLLM with
  `VLLM_SERVER_DEV_MODE=1`, which mounts the routes the host needs: `/pause`
  and `/resume` (the abort of the `turn` switch) and `/collective_rpc` (the
  in-place reload). These routes have no authentication: keep
  `engine.server.host` at `127.0.0.1` (an engine pool refuses anything else).
- The engine agent (`python -m yeto.rl.engine.engine_agent_entry`, started by
  `scripts/sampler_node/run_engine_agent.sh` or by the engine pool). It runs
  the node's vLLM with the same start checks as an engine sampler (the ROCm
  card check, the score_centering environment check), downloads each release
  into the node's cache, loads it in place, runs the post-load checks and
  restarts vLLM when it dies. It binds `127.0.0.1` only and answers only
  requests that carry the shared secret in the `X-Yeto-Agent-Secret` header.
- The object store credentials (the agent downloads the releases). They reach
  the agent only: they are blanked in the vLLM server's environment.
- Outbound ssh to the session host for the two reverse forwards.
- Every engine of one session host must have the same identity (model, card,
  engine and version), `max_model_len` and capabilities (R3, top-K): the
  samples of one host are one source.

## 3. Configuration

### 3.1 The sampler spec: `session_host`

A session host's spec is an agentic engine sampler spec with one more
top-level section. The `engine` section keeps its meaning (how vLLM runs),
now on the engine nodes; the host builds one `vllm-agent` adapter per engine
from it.

```json
{
  "sampler_id": "agentic-host-0",
  "engine": {
    "adapter": "vllm-server",
    "server": {"host": "127.0.0.1", "port": 30000, "in_place_reload": true, "...": "..."},
    "...": "..."
  },
  "agentic": {
    "weight_switch": "turn",
    "envs": {"hosts": [{"name": "sbx-0", "docker_host": "ssh://<user>@<sandbox host>",
                        "preemptible": false}], "...": "..."},
    "task_defaults": {"provider": "remote-docker"},
    "...": "..."
  },
  "session_host": {
    "host": "sbx-0",
    "docker_host": "unix:///var/run/docker.sock",
    "proxy_listen": "<docker bridge address>:18080",
    "tokenizer": "/<absolute path>/tokenizer",
    "engines": {
      "static": [
        {"id": "e0", "vllm": "http://127.0.0.1:31000", "agent": "http://127.0.0.1:32000"},
        {"id": "e1", "vllm": "http://127.0.0.1:31001", "agent": "http://127.0.0.1:32001"}
      ],
      "agent_secret": {"path": "~/.yeto/engine-agent.secret"},
      "wait_limit_s": 900,
      "health_failures": 3,
      "prefetch_quorum_s": 600
    }
  }
}
```

| Field | Meaning | Default |
|---|---|---|
| `session_host.host` | The machine the session host runs on: an `agentic.envs.hosts` entry by `name`, `"setup"` for the host of `agentic.setup.sandbox.docker_host`, or `"local"` for a dedicated non-preemptible CPU host driving `agentenv` or `boat` sandboxes. Required. | - |
| `session_host.docker_host` | The host's own docker socket, `unix:///<path>`; the gate counts and sweeps the trial containers through it. Required on `remote-docker`; optional (omitted) on `agentenv` and `boat`. | `unix:///var/run/docker.sock` (`remote-docker`), unset (`agentenv`/`boat`) |
| `session_host.proxy_listen` | `<address>:<port>` the records proxy listens on: the docker bridge address on `remote-docker`, or the host interface / loopback port fronted by `proxy_public_base` on `agentenv` / `boat`. Required. | - |
| `session_host.proxy_public_base` | Optional `http(s)://<host>[:<port>][/<path>]` URL remote sandboxes (`agentenv`, `boat`) use to reach the records proxy when it differs from `proxy_listen`. Overridden by `YETO_RECORDS_PROXY_PUBLIC_BASE`. | unset |
| `session_host.proxy_secret` | Optional path secret for authenticating sandbox traffic to the records proxy: `{"path": "<file>"}` or `{"env": "<VAR>"}`. Required (or `YETO_RECORDS_PROXY_SECRET_FILE`) whenever `agentenv` or `boat` exposes a non-loopback `public_base`. | unset |
| `session_host.tokenizer` | Absolute path of the tokenizer directory on the host. Required. | - |
| `session_host.engines.static` | A fixed list of engines: `id` (a label of `[A-Za-z0-9_.-]`), `vllm` (the vLLM server as the host reaches it, `http://`) and `agent` (its engine agent). Exactly one of `static` and `pool`. | - |
| `session_host.engines.pool` | Engines an engine pool registers ([section 3.2](#32-engines-from-an-engine-pool)): `vllm_ports` and `agent_ports`, two ranges `<lo>-<hi>` of one size on the host's loopback, one port of each per engine. | - |
| `session_host.engines.agent_secret` | The engine agents' shared secret: `{"path": "<file>"}` or `{"env": "<VAR>"}`. Required. | - |
| `session_host.engines.wait_limit_s` | How long a model call waits when no engine is up before its trajectory ends as an infrastructure failure; also how long queued trials are held without an engine, and how long a start waits for a newer release after every engine refused the start release. | `900` |
| `session_host.engines.health_failures` | Failed health checks in a row that take an engine out. | `3` |
| `session_host.engines.prefetch_quorum_s` | How long a release's prefetch waits for every engine to have the files before the host goes on with the engines that have them. | `600` |
| `session_host.engines.group_affinity` | Route new trials of the same prompt group to a shared primary engine (while keeping per-trajectory prefix-cache affinity on later turns) so `YETO_RL_XHW_GUARD` sees a well-conditioned per-engine share matrix instead of collinear splits. | `true` |
| `session_host.engines.group_overflow_inflight` | Explicit in-flight call watermark for prompt-group routing: when a group's primary engine reaches this many calls in flight and a lighter healthy peer is available, new trials spill over without changing the group's primary binding. | `null` (adaptive) |
| `session_host.engines.group_overflow_slack` | Adaptive overflow slack used when `group_overflow_inflight` is unset: overflow when the primary engine's in-flight calls reach `max(min_inflight + group_overflow_slack, 1)`. | `8` |
| `session_host.engines.group_overflow_tokens` | Optional in-flight prompt-token watermark for prompt-group routing: when a group's primary engine already has calls in flight and adding a new trial's prompt tokens would exceed this limit (or its in-flight prompt tokens already reach it), the new trial spills over to a lighter healthy peer. | `null` (off) |
| `session_host.durable` | Optional local NVMe SQLite WAL + binary sidecar persistence for crash recovery ([section 3.5](#35-durable-sessionhost-local-nvme-wal-and-crash-recovery)): `enabled` (default `false`), `wal_dir` (absolute path, required when `enabled` is true), `reattach_timeout_s` (`30`), `max_recovery_age_s` (`900`), `checkpoint_interval_s` (`60`). | unset (off) |
| `agentic.proxy.render_workers` | Thread count of the records proxy's isolated CPU worker pool (`records-cpu`) for template rendering, tokenization/drift checks, parsing, compaction rebuilds, > 256 KiB JSON body decoding, and `/records` JSON serialization. `0` disables offloading (inline on the event loop). Optional on both session hosts and plain agentic samplers. | `min(cpu_count, 8)` on a session host (inline without `session_host`) |
| `agentic.proxy.streaming_mode` | SSE streaming mode for model routes when the client requests `stream: true`: `buffered` (whole-turn completion assembled after generation ends, with keep-alive/ping beats) or `passthrough` (incremental token SSE deltas as the engine streams). | `buffered` |
| `agentic.envs.hosts[].preemptible` | `true`: the cloud may reclaim this host; no session host may run on it. | `false` |

**Records proxy thread pools.** A session host isolates blocking work in two
separate bounded thread pools owned by the round's event loop and shut down
together on `AgenticRound.close()`:

- `engine_executor` (`records-engine`, `max_in_flight + 4` threads): runs
  blocking engine generation calls and engine-pool waits, which can hold a
  thread for minutes during an outage or switch.
- `render_executor` (`records-cpu`, `agentic.proxy.render_workers` threads,
  default `min(cpu_count, 8)`): runs CPU-bound chat-template rendering,
  tokenization (including drift checks), completion decoding/parsing,
  CompactionRL context rebuilds, request-body JSON decoding above 256 KiB, and
  control-route `/records` JSON serialization. Keeping this pool physically
  separate from `engine_executor` ensures that 262k-1M template renders never
  stall the `aiohttp` event loop's keep-alive heartbeats or concurrent small
  requests, and that an engine outage saturating `engine_executor` never
  starves `render_executor`.

**Incremental SSE streaming (`agentic.proxy.streaming_mode`).** Defaulting to
`buffered` keeps all Chat Completions, Responses, and Anthropic Messages routes
byte-identical to the legacy whole-turn behavior. Setting
`agentic.proxy.streaming_mode: "passthrough"` enables incremental SSE delta
forwarding through `StreamingSamplerEngine.generate_tokens_stream` (`POST
/v1/completions` with `stream: true` and `stream_options: {"include_usage":
true}`) under four strict invariants:

- **Atomic TITO accounting.** `RecordingBackend` appends `TurnRecord` entries
  (token ids, loss mask, log-probs, top-K log-probs, R3 `routed_experts`, and
  policy version) only after the upstream stream finishes cleanly and passes
  every check. Mid-stream failures or aborts never commit partial tokens.
- **Pre/post first-delta fault fence (`emitted_to_client`).** Before the first
  client-visible content/reasoning delta is emitted (including while waiting at
  a `TurnSwitch` gate, during prefill, while only keep-alive/ping beats were
  sent, or while marker prefixes are buffered), `EnginePool` failover and
  `TurnSwitch` abort/replay operate as usual. Once the first visible delta has
  been committed to the client, any mid-stream engine failure, take-out, or
  `TurnSwitch` abort raises `StreamAbortedAfterEmit`: neither `EnginePool` nor
  `TurnSwitch` silently replays the turn, and the proxy closes the stream with a
  protocol-appropriate SSE error event.
- **CompactionRL isolation.** Internal compaction summary turns (`KIND_SUMMARY`)
  never stream to the client (only keep-alive/ping beats are written while the
  summary runs); only normal policy action turns (`KIND_ACTION`) stream.
- **Template marker and R3 safety.** `IncrementalDeltaEmitter` holds back any
  trailing suffix that could start a template control or tool-call marker
  (such as `</think>`, `<tool_call>`, Kimi XTML `<|open|>call `, or DeepSeek
  DSML) and emits structured tool calls only from the authoritative end-of-stream
  parse. Templates without declared `stream_markers` automatically stay buffered.
  When R3 (`return_routed_experts`) is enabled on vLLM, `passthrough` safely
  falls back to `buffered` unless `engine.options.stream_routed_experts: true`
  explicitly opts in on a build verified to emit `routed_experts` on the final
  SSE frame (and direct streaming calls fail closed if `routed_experts` is
  absent rather than dropping R3 silently).

Also required, and refused at the spec check (`pool --dry-run` and the
sampler's start) when missing:

- `engine.adapter` `vllm-server` and `engine.server.in_place_reload: true`;
- a supported sandbox provider: `remote-docker`, `agentenv`, or `boat`
  (`agentic.setup.provider` or `agentic.task_defaults.provider`);
- on `remote-docker`, no `agentic.setup.tunnel` (the sandboxes reach the proxy
  on the host);
- a host entry that resolves and is not `preemptible`; on `remote-docker`, when
  `agentic.setup.sandbox.docker_host` is set, `session_host.host` must be that
  same host; on `agentenv` / `boat`, `session_host.host` may be `"local"` or an
  `agentic.envs.hosts` entry (still refused if marked `preemptible: true`);
- on `agentenv` / `boat`, a path secret (`session_host.proxy_secret` or
  `YETO_RECORDS_PROXY_SECRET_FILE`) whenever the records proxy is exposed on a
  non-loopback `public_base`;
- an ordinary sampler pool (every provider) never starts a spec with
  `session_host`: the host would land on a pool node that the pool replaces.
  Only an engine pool takes such a spec, and it starts only the engines.

At the host's start (`check_session_host_runtime`): no spot reclaim marker in
the environment, the local docker socket (for `remote-docker`, or whenever
`docker_host` is explicitly set), the tokenizer directory, the agent secret, and
(when configured or required by an external `public_base`) the records proxy
path secret exist on this machine. The vLLM endpoints of `engines.static` must
be `http://`.

`agentic.weight_switch: turn` is the recommended switch on a session host: a
release loads between two model calls instead of draining the trials (see
"Turn weight switch" in [KIMI_K31_ASYNC_RL_GUIDE.md](KIMI_K31_ASYNC_RL_GUIDE.md)
section 3.5, and [section 5.6](#56-the-turn-switch-with-several-engines)).

`start_on_latest` on a session host only sets the start version to the newest
release; the engine agents fetch and load it (`rl_sampler_start_on_latest`
reads `resolved_on` `engines`). The host never downloads a release.

### 3.2 Engines from an engine pool

With `session_host.engines.pool` the engines come from an NC pool whose pool
config says `"role": "engine"`. Its nodes keep the pool's whole machine
lifecycle (orders, lease-end replacement, probes, restarts, budget), but a
node is an engine, not a buffer shard: replacing or losing one fences no shard,
writes no handoff and no `continues_shard`, and sweeps no sandbox. Each node
runs the engine agent (container `yeto-engine-<shard>`) and two physically
isolated tunnel helper containers (`yeto-engine-tunnel-vllm` for the vLLM data
plane and `yeto-engine-tunnel-agent` for the engine agent control plane), each
holding a single reverse forward so large prompts or R3 responses cannot
head-of-line block control-plane heartbeats or `/pause?mode=abort`; the agent
registers its engine in the run store and the session host adds and takes out
engines from there.

The sampler spec (the same file the session host runs):

```json
"session_host": {
  "host": "sbx-0",
  "proxy_listen": "<docker bridge address>:18080",
  "tokenizer": "/<absolute path>/tokenizer",
  "engines": {
    "pool": {"vllm_ports": "31000-31015", "agent_ports": "32000-32015"},
    "agent_secret": {"path": "~/.yeto/engine-agent.secret"}
  }
}
```

The engine pool config (the keys of [NC_POOL.md](NC_POOL.md) plus the role's
three):

```json
{
  "role": "engine",
  "spec": "sampler-spec.json",
  "run_prefix": "<run prefix>",
  "shard_base": "<run prefix>-engine",
  "target": 2,
  "accounts": ["..."],
  "r2_env_file": "<store env file>",
  "engine_tunnel": {
    "key": {"path": "<engine tunnel private key>"},
    "user": "<dedicated tunnel user>",
    "known_hosts": {"path": "<known_hosts with the session host's key>"},
    "port_slots": 4,
    "slot_cooldown_s": 600
  },
  "engine_agent": {
    "secret": {"path": "~/.yeto/engine-agent.secret"},
    "port": 18200,
    "heartbeat_s": 30,
    "settings": {"watchdog_interval_s": 30}
  }
}
```

| Field | Meaning | Default |
|---|---|---|
| `role` | `engine`: this pool supplies the engines of a session host. Without it the pool is a sampler pool, unchanged. | `sampler` |
| `engine_tunnel.key` | The private key each engine node logs in to the session host with: `{"path"}` or `{"env"}`. Required. | - |
| `engine_tunnel.user` | The dedicated tunnel user on the session host ([section 2.1](#21-the-session-host-machine)). Required; the docker host's user is refused. | - |
| `engine_tunnel.known_hosts` | The session host's host key. Unset: the nodes accept it on first use. | unset |
| `engine_tunnel.host`, `engine_tunnel.port` | Where the nodes ssh to. | the host and port of the session host's `ssh://` docker host, port 22 |
| `engine_tunnel.port_slots` | How many port slots the pool uses (at least `target` + 1: a lease-end replacement starts while its predecessor still holds its slot). The slots after the spec's `shard_offset` must fit both ranges of `session_host.engines.pool`. | 2 x `target` |
| `engine_tunnel.slot_cooldown_s` | How long a freed slot waits before reuse (the host's sshd may still hold a lost node's forwards). | `600` |
| `engine_tunnel.settle_s`, `retry_s`, `max_backoff_s`, `ready_timeout_s` | The tunnel helper's timing: how long a forward must stay up to count, its retry backoff, and how long a start waits for the first forward. | `5`, `2`, `60`, `90` |
| `engine_agent.secret` | The agents' shared secret; the same key as `session_host.engines.agent_secret`. Required. | - |
| `engine_agent.port` | The agent's port on the node (`127.0.0.1`). | `18200` |
| `engine_agent.heartbeat_s` | How often an agent rewrites its registration record (at most 60 s). | `30` |
| `engine_agent.settings` | Further agent settings ([section 3.3](#33-the-engine-agent-spec)); `engine_id`, `port`, `secret`, `host` and `register` are written by the pool. | `{}` |
| `engine_agent.fast_cache` | Optional tiered fast-recovery cache configuration ([section 3.3](#33-the-engine-agent-spec); may also be placed under `engine_agent.settings.fast_cache`, not both). Disabled by default. | unset |

How ports are given out. An engine takes a **port slot** `k`: the `k`-th port
(after the spec's `shard_offset`) of `vllm_ports` and of `agent_ports`. A
member takes the lowest slot no live member holds, keeps it across restarts
(the slot map is saved in the pool's state file under `ops_state`,
`engine_slots`) and frees it when it is gone.
Shard numbers only grow with each order, but slots are reused, so the ports
never cap how many replacements the pool orders. `pool-scale` refuses a target
that leaves no free slot.

What each engine node runs (two independent `ssh -N -R` processes, one per container):

```
# container yeto-engine-tunnel-vllm (events: /events/tunnel-vllm.jsonl)
ssh -N -R 127.0.0.1:<vllm port of slot k>:127.0.0.1:<engine.server.port> <tunnel user>@<session host>

# container yeto-engine-tunnel-agent (events: /events/tunnel-agent.jsonl)
ssh -N -R 127.0.0.1:<agent port of slot k>:127.0.0.1:<engine_agent.port> <tunnel user>@<session host>
```

Each tunnel helper (`python -m yeto.launch.agentic_node_agent tunnel` with
`--remote-port-probe off`, since the tunnel key runs no command on the host)
restarts its forward independently when it drops; node start and stop also
remove any legacy single-container `yeto-engine-tunnel` left from an earlier
version. The agent's spec is the sampler spec
without `session_host` and `agentic.setup`, with its own tape and an
`engine_agent` section that includes `register` (`vllm`, `agent`: the host
ends of its two forwards; `heartbeat_s`).

Registration. Once its engine started and passed its checks, the agent writes
`sample-buffer/engine-members/<engine id>.<incarnation>.json` in the run store
and rewrites it every `heartbeat_s`; it writes `state` `left` when it stops.
The session host polls these records: a new live record is admitted to its
engine pool (attached to the release the pool serves), a record whose beat has
not moved for 180 s (by the host's clock) takes its engine out, and a `left`
or vanished record removes it. A record is refused unless both endpoints are
`http://127.0.0.1:<port>` on one slot of the host's ranges and no other engine
holds that slot. An agent whose registration cannot be written at start exits
1 (the pool restarts it) instead of serving an engine the host never hears of.

Identity checks. Before it admits an engine, and again before its health probe
puts back an engine that went down, the host asks the agent behind the
record's port who it is (`GET /agent/state` with the secret): it must still be
the engine id and incarnation of the record it was admitted by. A port slot
reused under a stale record, or an agent that restarted as another
incarnation, is refused (`rl_session_host_engine_record_refused` with a reason
that starts `identity:`); an answer that cannot be read keeps the engine down
until the next probe. Such an engine comes back only through its new
registration.

The engine pool ends with the run: when the session host leaves `FINISHED`
(its member record), and, when the spec sets `until_trainers_end`, also when
that many trainers wrote their end record. The pool then drains every node
(as on `pool-stop`). Only records written after the pool's first start count
(`ops_state`, `run_started_at` in the pool's state file, kept across restarts
of the pool process, so an earlier run under the same prefix ends nothing). A
`FINISHED` record with a `not_run` leave, or one whose incarnation was stopped
by a handoff request asked while it ran, ends nothing either; a stale stop
request the host took over at its join does not count against it (the host's
leave detail names it, `stale_handoff`). If the pool cannot read the sampler
spec when it starts (the file moved or broke after the dry run), the run end is
off (`engine_run_end_off` in the pool's event file): the pool still drains and
releases its nodes on `pool-stop`, but it no longer stops by itself.

Engine pools run on the National Compute SSH + docker route only, and
`yeto run up` does not run them yet: use the pool CLI ([section 4](#4-start-order-and-commands)).

### 3.3 The engine agent spec

With an engine pool the pool writes each agent's spec. With
`engines.static` you write it: the sampler spec without `session_host` and
`agentic.setup`, with an `event_tape` of its own and an `engine_agent`
section:

```json
"event_tape": "/<node path>/events/engine-e0.jsonl",
"engine_agent": {
  "engine_id": "e0",
  "port": 18200,
  "secret": {"path": "/<node path>/engine-agent.secret"},
  "poll_s": 5,
  "watchdog_interval_s": 30
}
```

| Field | Meaning | Default |
|---|---|---|
| `engine_agent.engine_id` | The engine's id; the same as its `id` in `session_host.engines.static`. | - |
| `engine_agent.port` | The agent's port; it binds `127.0.0.1` only. | - |
| `engine_agent.secret` | `{"path": "<file>"}`, mode 0600, holding the shared secret. | - |
| `engine_agent.poll_s` | The agent's own polling period. | `5` |
| `engine_agent.max_heal_failures` | Engine failures in a row (restarts that do not come up checked) before the agent goes fatal and exits 1, so the node is replaced. | the spec's `max_consecutive_load_failures` (breaker `sampler.load_failures`) |
| `engine_agent.heal_backoff_s`, `heal_backoff_max_s` | The restart backoff: times 3 per failure, capped. | `5`, `300` |
| `engine_agent.watchdog_interval_s` | The watchdog's period; `0` turns it off. | `30` |
| `engine_agent.watchdog_timeout_s` | Timeout of each watchdog `/health`, `/metrics` and `/resume` call. | `30` |
| `engine_agent.watchdog_stall_window_s` | How long a server may generate no token while the watchdog's one-token probe waits before it counts as stalled. | `900` |
| `engine_agent.watchdog_health_failures` | Failed `/health` checks in a row that count as a hung server. | `3` |
| `engine_agent.release_bad_after` | Repeats of the same engine-side error on one release after which the release is held to be bad. | `3` |
| `engine_agent.stop_wait_s` | How long a stop waits for an engine operation in progress. | `30` |
| `engine_agent.fast_cache` | Optional tiered `/dev/shm` + local NVMe fast-recovery cache (disabled by default; see below). | unset |

**Optional `engine_agent.fast_cache` section.** Off unless explicitly enabled (`"enabled": true`). When off, the agent neither reads nor writes `/dev/shm` and follows the standard `cache_dir` path.

```json
"engine_agent": {
  "engine_id": "e0",
  "port": 18200,
  "secret": {"path": "/<node path>/engine-agent.secret"},
  "fast_cache": {
    "enabled": true,
    "shm_dir": "/dev/shm/yeto-weights",
    "max_shm_gib": 48.0,
    "min_shm_free_gib": 8.0,
    "min_host_available_gib": 64.0,
    "mode": "auto"
  }
}
```

| Field | Meaning | Default |
|---|---|---|
| `fast_cache.enabled` | Turn on tiered fast-recovery caching. | `false` |
| `fast_cache.shm_dir` | Base directory on tmpfs (`/dev/shm`); isolated per `<engine_id>/<store_key>`. | `/dev/shm/yeto-weights` |
| `fast_cache.max_shm_gib` | Maximum GiB this agent may occupy under `shm_dir`. | `48.0` |
| `fast_cache.min_shm_free_gib` | Minimum GiB that must remain free on the `shm_dir` filesystem (`os.statvfs`) after staging, protecting NCCL/RCCL shared memory. | `8.0` |
| `fast_cache.min_host_available_gib` | Minimum host `MemAvailable` (`/proc/meminfo`) that must remain after staging, protecting vLLM and OS page cache from host OOM. | `64.0` |
| `fast_cache.mode` | `auto` (stage full or partial-overlay hot slices in `/dev/shm` when guardrails allow, else fall back to NVMe), `shm_only_if_fits`, or `nvme_pinned` (skip `/dev/shm` writes and verify/reuse local NVMe only). | `auto` |
| `fast_cache.verify_sha256` | Verify per-file sha256 digests against the sibling manifest on fast-recovery lookup (in addition to file existence and size checks). | `true` |

The rest of the spec is read as on an engine sampler: `engine` (and
`rollout_quant`, `platform`, `rollout_fields`), `sampling` (the score_centering
check), `store` / `release_dir`, `base_dir`, `base_version`,
`start_on_latest`, `checks`, `expert_selection_sha256`,
`expert_trainable_sha256`, and the `vram_guard` limits. The agent refuses an
engine without `in_place_reload`.

### 3.4 Multi-provider sandbox topology (`remote-docker`, `agentenv`, `boat`)

A session host supports three sandbox providers behind one unified handle and
reattach contract (`yeto/sandbox/handle.py`: `SandboxHandle`, `ProbeResult`,
`ReattachableSandbox`):

| Provider | Host placement | Local Docker socket | Proxy exposure & path secret | Reattach & sweep rules |
|---|---|---|---|---|
| `remote-docker` | The sandbox host itself (`agentic.envs.hosts` entry or `"setup"`) | Required (`unix:///...`, default `/var/run/docker.sock`) | Docker bridge (`proxy_listen`), `agentic.setup.tunnel` refused | Container + compose project verified by `ai.yeto.run` / `ai.yeto.shard`; `sweep_stale` supports `exclude_ids` / `exclude_projects` |
| `agentenv` | Dedicated non-preemptible CPU host (`"local"` or `agentic.envs.hosts` entry) | Not required | Non-loopback `proxy_public_base` / `proxy_listen` requires `proxy_secret` or `YETO_RECORDS_PROXY_SECRET_FILE` | Single-image and compose microVMs verified via `yeto_run` / `yeto_shard`; reattach restores `_TRACKER.add_live` and `ComposeGuest`; `sweep_stale` supports `exclude_ids` |
| `boat` | Dedicated non-preemptible CPU host (`"local"` or `agentic.envs.hosts` entry) | Not required | Non-loopback `proxy_public_base` / `proxy_listen` requires `proxy_secret` or `YETO_RECORDS_PROXY_SECRET_FILE` | VM state, `ytl1.<run>.<island>.<inc>` name labels, and `main` container verified; reattached VMs are always destroyed on stop and never returned to `BoatSandboxPool`; `sweep` supports `exclude_ids` |

Example `session_host` section for a remote `agentenv` or `boat` cluster on a
dedicated non-preemptible CPU node (no local Docker daemon needed):

```json
{
  "agentic": {
    "task_defaults": {"provider": "agentenv"},
    "...": "..."
  },
  "session_host": {
    "host": "local",
    "proxy_listen": "0.0.0.0:18080",
    "proxy_public_base": "https://<session-host-public-endpoint>",
    "proxy_secret": {"path": "~/.yeto/records-proxy.secret"},
    "tokenizer": "/<absolute path>/tokenizer",
    "engines": {
      "pool": {"vllm_ports": "31000-31015", "agent_ports": "32000-32015"},
      "agent_secret": {"path": "~/.yeto/engine-agent.secret"}
    }
  }
}
```

Security guardrails preserved across all three providers:

- A host entry marked `preemptible: true`, a sampler pool (spot or non-spot),
  and any process carrying `YETO_SPOT_RECLAIM_MARKER` are always refused.
- Whenever `agentenv` or `boat` exposes a non-loopback `proxy_public_base` (or
  `YETO_RECORDS_PROXY_PUBLIC_BASE`, or a non-loopback `proxy_listen`), the
  records proxy must have a path secret (`session_host.proxy_secret` or
  `YETO_RECORDS_PROXY_SECRET_FILE`) so remote sandboxes cannot reach an
  unauthenticated endpoint.
- Detached agent execution (`DetachedAgentSentinel`: `.yeto_agent.pid` and
  atomic `.yeto_agent.exit` under `/logs/agent`) is opt-in for durable mode
  only; non-durable trials keep direct `exec` unchanged.

### 3.5 Durable SessionHost (local NVMe WAL and crash recovery)

By default a session host keeps all active groups, trials, proxy URL tokens,
and TITO token streams purely in process memory (zero SQLite files, zero WAL
I/O). Adding `session_host.durable` with `"enabled": true` persists active
state to local NVMe so a session host killed by `SIGKILL`, OOM, or an abnormal
restart can reattach to surviving sandboxes and continue in-flight trajectories
without discarding hours of multi-turn work:

```json
"session_host": {
  "host": "sbx-0",
  "proxy_listen": "<docker bridge address>:18080",
  "tokenizer": "/<absolute path>/tokenizer",
  "durable": {
    "enabled": true,
    "wal_dir": "/nvme/yeto/session_wal",
    "reattach_timeout_s": 30.0,
    "max_recovery_age_s": 900.0,
    "checkpoint_interval_s": 60.0
  },
  "engines": { "...": "..." }
}
```

| Field | Meaning | Default |
|---|---|---|
| `session_host.durable.enabled` | Enable local NVMe WAL persistence and 4-stage crash recovery. When `false` or omitted, zero WAL files are created and the host runs purely in memory. | `false` |
| `session_host.durable.wal_dir` | Absolute directory path on fast local storage (NVMe) for `session_host.db`, `session_host.lock`, and content-addressed `blobs/`. Required when `enabled` is true; `/` is refused. | - |
| `session_host.durable.reattach_timeout_s` | Per-sandbox probe timeout (seconds) during Phase 3 concurrent liveness checks. Timed-out sandboxes are treated as lost without blocking healthy trials. | `30.0` |
| `session_host.durable.max_recovery_age_s` | Maximum age (seconds) since `host_meta.updated_at` to preserve the prior incarnation and recover active WAL groups. Older WAL groups are abandoned and cleaned up instead of adopted. | `900.0` |
| `session_host.durable.checkpoint_interval_s` | Interval (seconds) between automatic `PRAGMA wal_checkpoint(TRUNCATE)` passes after group settlement to keep WAL disk usage bounded. | `60.0` |

**Storage layout and security permissions.** Because `trials` stores each live
trajectory's 256-bit `proxy_token` (required to restore identical
`/t/{tid}/{token}/v1` URLs), `SessionWAL` enforces `0700` on `wal_dir` and
`blobs/` subdirectories and `0600` on `session_host.lock`, `session_host.db`,
`-wal`/`-shm`, and `.npy` sidecars. `path_secret` is never stored in plaintext
(only its SHA-256 digest is kept in `host_meta.path_secret_sha256` for boot
validation). Large arrays (R3 `routed_experts`, `top_ids`, `top_logprobs`) are
written atomically (`tmp` + `fsync` + `os.replace`) as content-addressed `.npy`
sidecar files *before* the SQLite WAL transaction commits; only the latest turn
of each compaction segment keeps its R3 blob, and settling or abandoning a
group deletes all its sidecar blobs immediately.

**Four-stage crash recovery state machine.** On startup with `durable.enabled:
true`, the session host executes four strictly ordered phases before drawing
new rollout rounds:

1. **Phase 1 — WAL exclusive lock, validation, and incarnation continuity.**
   Acquires a non-blocking exclusive `fcntl.flock` on `wal_dir/session_host.lock`
   (preventing split-brain if an earlier host process is still alive), verifies
   `schema_version`, `run_prefix`, `sampler_id`, `proxy_listen`, and
   `path_secret_sha256`, and checks `max_recovery_age_s`. If unsettled active
   groups exist within `max_recovery_age_s`, the host preserves the prior
   `incarnation` (incrementing `epoch`) and checks shard lease continuity so a
   fenced or retired host exits `FENCED` without overwriting another owner's
   lease. If the recovery window has expired, stale WAL groups are abandoned,
   their sandboxes torn down, and a fresh incarnation starts.
2. **Phase 2 — Buffer deduplication and dispenser reconciliation.** Matches
   every active WAL group against `buffer.entries()`: any group already written
   to the sample buffer before the crash is marked `SETTLED` and its blobs
   purged (zero duplicate writes). Remaining groups pass their dispenser
   positions as `keep_positions` to `prompts.recover(..., sweep_orphans=False)`
   and verify `still_holds`: held slots stay protected while reassigned or
   expired groups are marked `ABANDONED` and torn down.
3. **Phase 3 — Concurrent sandbox probing and protected stale sweep.** Probes
   every surviving trial's `SandboxHandle` concurrently under
   `reattach_timeout_s`, checking both liveness and run/shard ownership. Live
   owned sandboxes are placed into the protected whitelist (`exclude_ids` and
   `exclude_projects`); lost, exited, or timed-out trials are marked `FAILED`
   and torn down idempotently. Only after building the whitelist does the host
   run stale orphan sweeping across `remote-docker`, `agentenv`, and `boat`,
   preventing live trials from being killed while still removing unregistered
   orphans.
4. **Phase 4 — Gateway restoration and hot reattach.** Registers every live and
   completed trial in `RecordsProxy` via `restore_trajectory` (restoring the
   exact original `(trajectory_id, proxy_token)`, `ChainRegistry`,
   `replay_retries` cache, `_Session`, compaction `Segment`s, and `TurnRecord`s
   with verified R3/top-K sidecars) *before* binding `proxy_listen`. Reattached
   trials poll `DetachedAgentSentinel` (`.yeto_agent.exit`) to completion, run
   Harbor verification, and settle into `FileSampleBuffer`; failed trials enter
   normal `infra_retries` recovery. Emits `rl_session_host_recovered`.

**Operations, troubleshooting, and rollback.**

- **Lock contention (`SessionWALLockError`).** Means another live SessionHost
  process holds `wal_dir/session_host.lock` (inspect its contents for `pid=`
  and `acquired_at=`). Confirm the old process is stopped before restarting;
  never delete the lock file while an active host is running.
- **Identity mismatch (`SessionWALMismatchError`).** Triggered when `wal_dir`
  belongs to a different `run_prefix`, `sampler_id`, `proxy_listen`, or proxy
  `path_secret`. Point the new run at a fresh `wal_dir` rather than sharing one
  across runs or hosts.
- **Corrupted WAL quarantine.** If the SQLite file is structurally corrupted on
  boot, Phase 1 moves `session_host.db{,-wal,-shm}` into
  `<wal_dir>/quarantine-<timestamp>/`, emits `rl_session_host_wal_quarantined`,
  and initializes a clean WAL. If an individual trial's `.npy` sidecar fails
  SHA-256 or shape/dtype verification, only that trial is isolated as failed
  (`wal_sidecar_corrupted`) while healthy trials recover normally.
- **Instant rollback.** Set `session_host.durable.enabled: false` (or remove
  the `durable` section) and restart to return immediately to pure in-memory
  mode with zero sample-buffer migration required.

## 4. Start order and commands

The order does not matter: a host that starts before any engine waits for the
first one (`rl_sampler_waiting` with `reason` `engines` every 60 s, no limit;
see [section 5.2](#52-every-engine-fails) for a stop during that wait), and
engines that come up later are added. A practical order:

**Static engines**

1. On each engine node, write the agent spec and the secret file (mode 0600)
   and start the agent:

   ```
   scripts/sampler_node/run_engine_agent.sh --spec engine-e0.json --r2-env-file <store env file>
   ```

   Options: `--yeto-dir`, `--python`, `--log`, `--foreground`,
   `--pip-install`. Exit codes: 0 stopped, 1 the agent went fatal (replace the
   node), 2 spec refused, 64 unknown arguments, 66 a file is missing, 69 a
   module is missing, 77 a credentials or secret file is not mode 0600.
2. On each engine node, open two separate reverse forwards to the session host
   (ports of its `engines.static` entry; the vLLM port is
   `engine.server.port`, the agent port `engine_agent.port`) so data-plane
   traffic cannot stall control-plane probes, for example
   `ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15
   -R 127.0.0.1:31000:127.0.0.1:30000 <tunnel user>@<session host>` and
   `ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15
   -R 127.0.0.1:32000:127.0.0.1:18200 <tunnel user>@<session host>`, each
   under a supervisor that restarts it.
3. On the session host, start the host with the **full** sampler spec (the one
   with `agentic.setup`, as the launcher holds it):

   ```
   scripts/session_host/run_session_host.sh --spec sampler-spec.json \
       --run-prefix <run prefix> --tunnel-user <tunnel user> \
       --r2-env-file <store env file> --env-file <host env file>
   ```

   The script runs the start check
   (`python -m yeto.rl.engine.session_host_launch check`: the spec checks on
   the full spec, the runtime checks, the sshd `GatewayPorts` of the tunnel
   user read with `sudo -n sshd -T -C`, and the `__RUN_PREFIX__`
   replacement), writes the checked spec to the run directory and starts
   `python -m yeto.rl.engine.engine_sampler` on it, detached (`--foreground`
   to run in the foreground). Other options: `--run-dir`, `--yeto-dir`,
   `--python`, `--log`, `--pip-install`; arguments after `--` go to the
   sampler. Both env files are `KEY=VALUE` lines, mode 0600 or 0400; the host
   env file holds the `HARBOR_*` settings, `YETO_RECORDS_PROXY_SECRET_FILE`,
   and the agent secret variable when `agent_secret` is `{"env"}`
   (`DOCKER_HOST` is not needed: the host sets it, [section 2.1](#21-the-session-host-machine)). Exit codes: 0 started, 2 spec refused,
   64 unknown arguments, 66 a file is missing, 69 a module is missing,
   77 an env file with group or other permission bits.

**Engines from an engine pool**

1. Check the engine pool:

   ```
   python -m yeto.launch.nc pool --config engine-pool.json --dry-run
   ```

   Besides the usual pool checks it prints the session host and its port
   ranges, the port slots, per start shard both `-R` forwards and the agent,
   the `authorized_keys` line of the tunnel key and the sshd settings for the
   tunnel user, and how the pool ends.
2. Prepare the session host: the tunnel user, its `authorized_keys` line and
   its sshd `Match User` block ([section 2.1](#21-the-session-host-machine)).
3. Start the session host with `run_session_host.sh` as above (pass
   `--tunnel-user` so the start check reads its `GatewayPorts`).
4. Start the engine pool:

   ```
   python -m yeto.launch.nc pool --config engine-pool.json
   ```

   Change the number of engines while it runs with
   `python -m yeto.launch.nc pool-scale --config engine-pool.json --target N`,
   look at it with `pool-status`, and stop it with `pool-stop` (it also stops
   by itself when the session host finishes).

**Ending the run, and stopping the host.** The two are different:

- **SIGTERM (or SIGINT) to the session host = the host stops, the engines stay,
  and the host can be started again to continue.** Use it to restart or upgrade
  the host. The host runs without a reclaim marker, so the signal is not a
  reclaim. On the first signal:
  - no new round starts, and no new agentic group starts: the groups of the
    current round whose trials never started are left unrun (their dispensed
    rows go back, the round stays partial for the next incarnation);
  - the groups already started run their remaining trials to the end, settle by
    the usual rules and are written;
  - a model call that finds no engine up ends at once, as at `wait_limit_s`
    (its trajectory ends as an infrastructure failure), instead of waiting for
    an engine; calls on an engine are untouched;
  - so the stop lasts as long as the longest started trial still has to run on
    an engine.
  - a signal during the last round writes no data end (that would end the run):
    the round's started groups settle as above and the host leaves `STOPPED`.
    The next incarnation finds no round left, writes the data end and leaves
    `FINISHED`. The groups of that round that never started are not run again
    with round prompts (the round stays partial, as after a reclaim); with the
    task dispenser their rows go back to the dispenser; this host dispenses
    them again only while it has rounds left (for example with
    `until_trainers_end`), otherwise they are left to the other shards.

  A **second signal** cuts that short as a reclaim would: the trials still
  running are cancelled and their groups are not written (their rows go back),
  and the host leaves at once. Either way the host leaves `STOPPED` with
  `signal` in its leave detail, gives its dispensed rows back
  (`rl_dispense_close`), stops its engine registry and its side of the pool,
  and exits 0 (no reclaim hold, no exit 75, no `rl_learner_finalized`). Stopping
  the host's pool only detaches it from the engines: no engine agent is called,
  every engine keeps serving its release and its registration stays. An engine
  pool's run end counts only the host's `FINISHED`, so the engines keep running.
  Start the host again with the same command: the new incarnation joins,
  continues from the next round and takes over the registered engines without
  loading again. SIGKILL ends the process at once, as a crash
  ([section 5.5](#55-the-session-host-fails)).
- **To end the run**, let it end as any sampler run ends: the island's stop
  (its `num_rollouts`, the end of its data, a stop of its data path) or the end
  of the trainers (`until_trainers_end`). The host then leaves `FINISHED`, also
  when a signal came after the run ended (after its data end was written, with
  the trainers ended), and an engine pool stops by itself once
  the host left `FINISHED` (with `until_trainers_end`, once the trainers ended
  too). To end it earlier, stop the host with SIGTERM and then the engines:
  `pool-stop` for an engine pool, SIGTERM for static agents (they exit 0 and
  stop their vLLM).

## 5. Failure behaviour

### 5.1 One engine fails

- **Detection.** A call that gets no answer, a timeout or an HTTP 5xx makes the
  host check that engine's health at once. If the engine is healthy, the
  request failed, not the engine: nothing is taken out and the call goes to
  another engine a few times before its error is raised (one request that the
  servers keep failing cannot take the whole pool down). If the health check
  fails too, the engine is taken out. A background probe (every 10 s) also
  takes out an engine after `health_failures` failed checks in a row, or one
  whose agent no longer reports serving, checked, the release the host
  ordered (an agent that restarted, rolled back or was ordered by someone
  else). With an engine pool, a registration that stops beating or says `left`
  takes the engine out as well.
- **Migration.** Every call in flight on the engine taken out is dropped whole
  and sent again to the healthy engine with the fewest calls in flight, with
  the trajectory's whole token stream. The new engine prefills it and the
  trajectory goes on; the sandbox is untouched. The turn served on the new
  engine is recorded with `migrated` `"true"` and its `engine_id`.
- **Affinity.** Routing is two-tier: each records session keeps its later
  turns on the engine that served it last (its prefix cache holds the session,
  never evicted by overflow watermarks); after a migration the session stays on
  its new engine. For a new trial carrying a prompt-group key (`group_affinity`
  enabled, the default), the pool prefers that group's primary engine while it
  is healthy and below the in-flight / token overflow watermarks, spilling over
  to a lighter peer without changing the group's primary binding. A session's
  first call is never a migration, so sibling trials that spill over do not
  increment `engine_migrations`.
- **Coming back.** An engine taken out by a failure comes back by itself once
  it answers its health probe again, attached to the release the pool serves
  (a load that comes meanwhile is applied before it is put back). Behind an
  engine pool the host first checks that the agent on that port is still the
  engine id and incarnation it admitted; if not, the engine stays down and
  comes back only through its new registration ([section 3.2](#32-engines-from-an-engine-pool)).
  An engine taken out by its node's lifecycle (a registration that stopped
  beating or left) comes back only as a new admission.
- **With the `turn` switch.** A call that was aborted by a switch, or that was
  waiting for an engine when the switch aborted, is sent again by the switch
  after the gate opens; the pool does not resend it and takes no engine out for
  it ([section 5.6](#56-the-turn-switch-with-several-engines)).

### 5.2 Every engine fails

- Model calls wait in the host for an engine to come up. A call that waited
  `wait_limit_s` (default 900 s, one node replacement with margin) ends its
  trajectory as an infrastructure failure: the gateway invalidates the session
  (the agent is not answered 502 and does not send it again into the same
  outage), the trial counts as an infrastructure failure, and its task is
  retried under the usual infrastructure-failure rules. Nothing of it trains.
  Once the host is stopped by a signal ([section 4](#4-start-order-and-commands)),
  a waiting call ends this way at once (within the pool's 5 s poll).
- No queued trial starts while no engine is up. Trials held longer than the
  hold limit (`wait_limit_s`), or held when the sampler stops, end as lost with
  reason `engine_unavailable`, so the island ends in bounded time.
- The sampler loop writes `rl_sampler_waiting` with `reason` `engines` while it
  waits.
- The records proxy runs its engine calls on `engine_executor`
  (`records-engine`), physically isolated from both the event loop's default
  executor and `render_executor` (`records-cpu`), so calls waiting for an
  engine for minutes never starve trials' other blocking work or CPU-bound
  request validation, rendering, and shutdown.
- The host keeps renewing its dispenser leases and keeps its sandboxes the
  whole time, however long the outage lasts.
- A release load with no engine up is not counted as a failed load; the
  engines that come back are attached to the release the pool serves.
- **A stop while the host waits for its first engine** (`engines.pool`: no
  engine registered yet) ends the host as an island stopped before its first
  round: a spot reclaim leaves `PREEMPTED` and the process exits 75 (the
  reclaim exit code), a fence leaves `FENCED`, a stop with a reason of its own
  leaves with that reason, and the end of the trainers or a plain stop leaves
  `FINISHED` (with `rl_sampler_trainers_ended` when the trainers ended, and
  `rl_learner_finalized`). The leave detail says `rounds` 0 and `engines`
  `none registered`; the dispensed rows it held go back
  (`rl_dispense_close`).

**Choosing `wait_limit_s`.** The default of 900 s suits small models, whose
engine restarts in a minute or two. With a single engine, the limit must cover
the engine's recovery, or every call in flight ends as an infrastructure
failure while the engine comes back. Kimi K3.1 on MI355X (measured on MI355X;
the fault-injection figures will be added after the hardware run): the engine
agent heals its engine on the same node in about 7 min (`engine.options.k31_preset`
`amd-article`; about 21 min with `rl-precision`), and a replacement node takes
27-28 min from the order to a serving engine. So:

- set `wait_limit_s` to at least 1.5 x the self-healing time (about 630 s with
  `amd-article`, about 1890 s with `rl-precision`);
- if recovery relies on a node replacement (the agent went fatal, the node was
  reclaimed), set it higher still, at least 1.5 x the replacement time;
- several engines need less: calls move to the engines that are up, and only
  a call that finds no engine at all waits;
- keep the wait below the agent's own idle timeout: a call that waits for an
  engine and then generates its turn must return within pi's HTTP idle timeout
  (`http_idle_timeout_s`, default 1800 s, 3600 s with `agentic.compaction`),
  or pi gives up on it and sends it again, which forks the trajectory's token
  chain. A `wait_limit_s` above that timeout needs a longer agent timeout.

### 5.3 A bad release

The engine agent tells the release's errors from the engine's:

- **The release's error:** with the engine healthy, the loader refused the
  release before touching the engine, or the engine loaded it and a post-load
  check failed. The agent remembers the release as bad, rolls the engine back
  to the release it served before (when the engine was touched) and answers
  422 `not_loaded` with `release_error` true. This never counts toward the
  agent going fatal.
- **The engine's error:** the engine did not come up or went away during the
  load or the check (the server exited or stopped answering, a node-side error
  such as a full disk). No release is marked bad; the agent restarts the
  engine ([section 5.4](#54-engine-agent-self-healing-and-the-watchdog)).
  The same engine-side error on one release ordered again and again counts
  once; after `release_bad_after` repeats it is the release's.

On the host:

- One engine that fails a load is only taken out; the release loads on the
  others and the failure is not counted. A failed engine never serves
  unchecked weights.
- A release is **condemned** only when every engine the load was sent to gave
  a release verdict (its agent's 422 with `release_error`). A release that
  engines keep failing on without a verdict (a load that crashes the server
  each time) is condemned after `max_consecutive_load_failures` loads of it in
  a row that no engine loaded. A condemned release is never sent to an engine
  again (sending it again would make every agent restart its engine) and the
  engines stay on the release they served.
- Condemned releases are counted like failed loads on an engine sampler:
  `max_consecutive_load_failures` condemned releases in a row trip the
  `sampler.load_failures` breaker and the island stops; a release that loads
  clears the count.
- A load where not every engine judged the release (one did not answer, one
  lacked the files) is not counted. It is sent again once an engine that has
  not judged it is up.
- **At the start.** If every engine refuses the start release, it is
  condemned and the start keeps waiting with `rl_sampler_waiting` `reason`
  `release_refused`; when the host starts on a release (`start_on_latest`, or
  a sampler started on the newest release), each try takes the newest release,
  so a newer one from the trainer is started on. It never falls back to the
  base weights (the policy age would drop every group of them). With no newer release within the
  wait limit (`wait_limit_s`) the start is fatal.

Downloads: a release is prefetched on every engine up before it is loaded.
Engines still downloading after `prefetch_quorum_s`, or whose download failed,
are only recorded (`rl_session_host_prefetch`); the load then takes out an
engine that lacks the files (its agent answers 409 `not_on_disk`) and the
readmission fetches them in the background. With no engine holding the files
the agents' errors map back to the follower's own (incomplete releases are
read again, digest and delta errors as on a sampler).

### 5.4 Engine agent self-healing and the watchdog

- When vLLM exits (on its own, or killed by the watchdog), the agent restarts
  it on the release it was last ordered to serve, from a fresh server process,
  and reports `checked` only after the post-load checks pass. The host's probe
  takes the engine out while it is unchecked and attaches it again once it
  serves the ordered release.
- Failed restarts back off (`heal_backoff_s`, times 3 per failure, at most
  `heal_backoff_max_s`). At `max_heal_failures` engine failures in a row the
  agent goes fatal and exits 1: the node's lifecycle manager (the engine pool)
  replaces the node.
- The watchdog (every `watchdog_interval_s`) catches a hung or paused server:
  `/health` failing `watchdog_health_failures` times in a row, or a one-token
  probe that has not returned while the server generated no token for
  `watchdog_stall_window_s` (read from vLLM's `generation_tokens_total` in
  `/metrics`). It first sends `/resume` once (a server that a failed host
  `/resume` left paused), then kills the server's process group, and the
  restart follows. A long queue that makes progress is never a stall.
- After every attach the host sends `/resume` once as well.
- **Tiered fast recovery (`engine_agent.fast_cache`, opt-in).** When enabled, the
  agent atomically mirrors verified release files (or partial-overlay hot
  slices, preserving symlinks to read-only base weights) into an isolated
  `<shm_dir>/<engine_id>/<store_key>/` namespace, writing a sibling
  `.manifest.json` with per-file sizes and sha256 digests so the release
  directory itself remains byte-for-byte identical. Before writing the first
  byte to `/dev/shm`, three hard guardrails are enforced:
  1. `used + target <= max_shm_gib`;
  2. `statvfs` available space on `shm_dir` after staging `>= min_shm_free_gib`
     (for example, on default `--shm-size 64g` ROCm containers, a 207 GB full
     Kimi K3.1 release is rejected before writing any bytes and falls back
     cleanly to local NVMe without `ENOSPC`);
  3. host `MemAvailable` after staging `>= min_host_available_gib`.
  If host `MemAvailable` drops below `min_host_available_gib` at runtime, the
  agent proactively evicts unpinned `/dev/shm` entries and returns freed pages
  to the OS (`release_host_memory`). During `heal_once` (for instance after
  vLLM exit 137), the agent checks `/dev/shm` first, verifies the manifest,
  file sizes and digests, and restarts vLLM directly from `/dev/shm`
  (`fast_cache_hit="shm"`) without re-downloading from the object store. A
  missing or corrupted `/dev/shm` copy is immediately deleted
  (`rl_engine_agent_fast_cache_invalid`) and seamlessly falls back to local
  NVMe (`fast_cache_hit="nvme"`) and then the object store
  (`fast_cache_hit="store"`). `mark_served` prunes older unpinned `/dev/shm`
  entries, and agent shutdown (SIGTERM/SIGINT/fatal) removes the instance's
  `<shm_dir>/<engine_id>` directory so no tmpfs memory leaks across restarts.

### 5.5 The session host fails

- **Default mode (`session_host.durable` unset or `enabled: false`).** Every
  live session of the host lives in process memory: if the host process or its
  machine dies, every running trajectory is lost, as in the default topology
  when a sampler dies. The next host incarnation sweeps the old incarnation's
  sandboxes, and the positions it held are dispensed again when their leases
  run out.
- **Durable mode (`session_host.durable.enabled: true`).** If the session host
  process crashes (`SIGKILL`, OOM, or abnormal exit) and restarts on the same
  machine within `max_recovery_age_s` and the dispenser lease, the 4-stage
  recovery state machine ([section 3.5](#35-durable-sessionhost-local-nvme-wal-and-crash-recovery))
  preserves the host's incarnation, protects surviving sandboxes from stale
  sweeps, restores the exact original proxy URLs and TITO token streams from
  local NVMe WAL, reattaches to detached agents, and settles completed groups
  without duplicate buffer writes.

In both modes the host must run on a machine that is not preemptible, so the
checks continue to refuse a preemptible host entry, a sampler pool that would
start the host on its nodes, and a spot reclaim marker.

### 5.6 The `turn` switch with several engines

The `turn` switch wraps the whole engine pool:

1. The release is prefetched on every engine up while the trials run
   ([section 5.3](#53-a-bad-release)).
2. The gate closes for every engine at once. Calls already running end by
   themselves; past `agentic.turn_wait_s` they are aborted on every engine
   (`/pause?mode=abort` then `/resume` per engine). Calls that were waiting for
   an engine when the switch aborted are aborted too. Nothing of an aborted
   call is recorded.
3. The release loads on every engine up (one pool load). An engine that fails
   it is taken out and comes back later on the new release; an engine that
   does not finish its abort in time is taken out too.
4. The gate opens; held and aborted calls go out on the new weights, each
   stamped with the version the pool serves.

So every turn is served by one engine and one version. An engine that comes
back after the switch is attached to the new release before it is put back, so
a migration never moves a trajectory to older weights. The load clears every
engine's prefix cache, so after each switch every running trajectory prefills
its whole stream once, wherever it runs.

### 5.7 Engine node replacement in an engine pool

A lease end or a lost node is replaced as in any NC pool. The replacement
takes a free port slot (never the slot of a node that is still leaving),
starts its agent and tunnels, and registers once its engine is checked. The
session host admits it; meanwhile the calls run on the other engines or wait.
The pool fences no shard and writes no handoff for an engine node, and the
host keeps its sandboxes, leases and positions.

## 6. Observability

All host events are on the session host's tape (uploaded with the other
sampler tapes); the agent events are on each agent's tape.

**Host: engine pool**

| Event | Fields |
|---|---|
| `rl_engine_pool_down` | `engine_id`, `by` (`call`, `health`, `load`, `external`, `stopped`), `reason`, `voided_calls` (calls in flight it dropped; a down a call found counts that call too), `voided_affinity` (the first 20 affinity keys), `voided_affinity_total`, `call_affinity` (only on a down a call found: that call's affinity key, or null; the pool sends that call again on another engine), `time_unix` |
| `rl_engine_pool_up` | `engine_id`, `how` (`readmitted`, `marked_up`, `start`, `load`; the pool's start writes one `start` per engine it started, and an engine added to a started pool one `start`), `version`, `seq`, `held_calls` (calls waiting for an engine when this one came up: the calls it released), `held_max_s` (the oldest of them's wait, in seconds; 0 when none waited), `time_unix` |
| `rl_engine_pool_stats` | every 60 s, and a last one (`final` true) when the pool stops: `calls`, `affinity_hits`, `group_affinity_hits`, `group_overflows`, `migrations`, `resends`, `request_failures`, `aborted`, `waits` (calls that waited for an engine), `wait_s` (their waits in all), `wait_max_s` (the longest wait of one call), `held_calls` and `held_max_s` (calls waiting now and the oldest one's wait so far), `marked_down`, `readmitted`, `engines_up`, `engines`, `engine_states`, `time_unix` |
| `rl_session_host_prefetch` | one release's prefetch: `seq`, `release_version`, `on_disk` (engines that have it), `late`, `failed`, `waited_s`, `from_store` |
| `rl_sampler_waiting` | `reason` `engines` (no engine up) or `release_refused` (every engine refused the start release); at the start also `waited_s`, `policy_version`, `engines`, `error` |
| `rl_sampler_start` | carries the host's `incarnation`: the owner of the sandboxes, leases and writes |
| `rl_sampler_start_on_latest` | `base_version`, `resolved_on` `engines` |
| `rl_session_host_recovered` | emitted on durable SessionHost boot after 4-stage recovery: `epoch`, `incarnation`, `continued_incarnation`, `reason`, `recovered_groups`, `reattached_trials`, `completed_trials`, `failed_trials`, `corrupted_trials`, `deduped_groups`, `abandoned_groups`, `expired_groups`, `preserved_turns`, `protected_sandboxes`, `kept_positions`, `swept_orphans`, `wal_quarantined`, `recovery_s` |
| `rl_session_host_wal_quarantined` | emitted when Phase 1 quarantines a structurally corrupted SQLite WAL before clean reinitialization: `wal_dir`, `quarantine_path` |

**Reading an outage from the tape.** When every engine was down, the first
`rl_engine_pool_up` with `held_calls` above 0 is the recovery: `held_max_s` is
how long the first call it released waited (the outage as the calls saw it:
from the first call that found no engine to this event; the calls in flight at
the `rl_engine_pool_down` start waiting at once), and `held_calls` how many
calls it held. While the outage lasts, the stats show it growing in
`held_calls` and `held_max_s`.

**Host: engine registry (engine pools)**

`rl_session_host_engine_added`, `rl_session_host_engine_add_failed`,
`rl_session_host_engine_down`, `rl_session_host_engine_record_refused`,
`rl_session_host_engine_records_unread`, `rl_session_host_engine_record_expired`,
`rl_session_host_engine_port_exposed` (an engine port listening off
`127.0.0.1`) and `rl_session_host_listeners_unread`. A failed identity check
([section 3.2](#32-engines-from-an-engine-pool)) is a
`rl_session_host_engine_record_refused` whose `reason` starts `identity:`.

**Host: member record**

The host's member record (`sample-buffer/members/<sampler_id>/`) is what an
engine pool's run end reads. Its leave detail carries `stale_handoff` (the
identity of the stale stop request it took over at its join) when there was
one; the run end ignores that request. A host stopped while it waited for its
first engine leaves with `rounds` 0 and `engines` `none registered`
([section 5.2](#52-every-engine-fails)); a reclaim then exits 75. A host stopped
by SIGTERM or SIGINT ([section 4](#4-start-order-and-commands)) leaves `STOPPED`
with `signal` (`SIGTERM`, `SIGINT`) in its leave detail; the run end ignores it.

**Engine pool (the pool's event file)**

| Event | Meaning |
|---|---|
| `run_end_unread` | the pool could not ask whether the run ended; it goes on |
| `engine_run_end_unread` | the run store could not be read for the run end (the first failure and every 10th after it are written) |
| `engine_run_end_record_unread` | one member or trainer end record could not be read; it is skipped |
| `engine_run_end_off` | the sampler spec could not be read at start (`spec`, `error`): the pool does not stop by itself; stop it with `pool-stop` |
| `engine_slot_state_repaired` | the saved port slots (`ops_state`) had a problem that was repaired (`problem`) |

The pool's state file keeps `ops_state` with `engine_slots` (the port slot of
each member) and `run_started_at` (the pool's first start, which bounds the
run end records it counts).

**Engine agents**

`rl_engine_agent_start` (the engine started checked), `rl_engine_agent_start_fallback`,
`rl_engine_agent_start_on_latest`, `rl_engine_agent_prefetch`, `rl_engine_agent_fetched`,
`rl_engine_agent_loaded`, `rl_engine_agent_load_failed`, `rl_engine_agent_rolled_back`,
`rl_engine_agent_engine_exited`, `rl_engine_agent_engine_restarted`,
`rl_engine_agent_engine_stalled` (the watchdog), `rl_engine_agent_mark_served`,
`rl_engine_agent_fatal`, `rl_engine_agent_start_failed`, `rl_engine_agent_debug_kill`;
with `engine_agent.fast_cache` enabled also `rl_engine_agent_fast_cache_staged`,
`rl_engine_agent_fast_cache_fallback`, `rl_engine_agent_fast_cache_invalid`,
`rl_engine_agent_fast_cache_evicted`, and `rl_engine_agent_fast_cache_cleanup`
(plus `fast_cache_hit` on `rl_engine_agent_loaded` and `fast_cache_hit` /
`heal_s` on `rl_engine_agent_engine_restarted`);
with an engine pool also `rl_engine_agent_registered`,
`rl_engine_agent_register_failed` and `rl_engine_agent_deregistered`. The two
engine tunnel helpers (`yeto-engine-tunnel-vllm` and `yeto-engine-tunnel-agent`)
write independent `rl_agentic_tunnel` up / down events on the node
(`/events/tunnel-vllm.jsonl` and `/events/tunnel-agent.jsonl`).

`GET /agent/state` on an agent (with the secret header) shows what it serves
(`served`: `seq`, `version`, `policy_hash`), `checked`, `on_disk`,
`downloading`, `bad_releases`, `heal_failures`, `engine_exited`,
`heal_retry_in_s`, the `watchdog` state, and (when `fast_cache` is enabled)
the `fast_cache` summary (`used_gib`, `cached_releases`, `hits_shm`,
`hits_nvme`, `fallbacks`, `invalidations`, `evictions`).

**Per turn and per sample**

- Each recorded turn behind the pool carries in its provenance the `engine_id`
  that served it and `migrated` `"true"` when the session moved to that engine
  for the call, plus that engine's hardware fields; the turn record carries
  `served_at` (unix seconds the call returned).
- A sample's `metadata.provenance` adds `engines` (per engine id: `turns`,
  `tokens` generated, and its hardware fields `device_family`, `card_model`,
  `engine`, `engine_version`, `precision`) and `engine_migrations`. A group's
  buffer entry sums its samples'. With a single engine (no pool) none of these
  keys appear and the provenance is as before.
- The cross-hardware log-prob guard (`YETO_RL_XHW_GUARD`) attributes a group to
  one source per engine (`<sampler_id>@<engine id>`), splits its tokens over
  them by the tokens each engine generated, and solves per engine. Its actions
  (quarantine, downweight) go by each group's main engine, the one that
  generated most of it; the readers report groups by that source
  (`buffer_source_groups`). See the limits below.

## 7. Known limitations

- **Affinity is per records session, not per trajectory.** A trajectory whose
  chain broke, or that opened a new session on a retry, may continue on another
  engine with a cold prefix cache; that first turn is not marked `migrated`.
  Sidecar calls carry no affinity key and go to the least busy engine.
- **Cross-hardware attribution requires distinct group shares.** With
  `session_host.engines.group_affinity` enabled (the default), each prompt
  group's trials concentrate on one primary engine (spilling over only under
  watermark pressure or engine outage), so `YETO_RL_XHW_GUARD` sees a
  well-conditioned share matrix and can quarantine a drifting engine within a
  few windows. Only when `group_affinity` is disabled or sustained overflow
  spreads every group evenly across engines does the share matrix become nearly
  collinear (`collinear`, warning only). An engine that is the main engine of no
  group is never acted on. In practice the engines of one host are the same
  hardware (the pool requires one identity), so this matters only for drift of
  one node.
- **One identity per host.** Every engine must have the same model, card,
  engine version, `max_model_len` and capabilities; mixed hardware behind one
  host is not supported.
- **The topology view does not show a turn switch in progress**: the switch
  writes its one event (`rl_agentic_turn_switch`) when the gate opens.
- **No cross-machine session host failover** ([section 5.5](#55-the-session-host-fails)).
  Enabling `session_host.durable` recovers in-flight trajectories across host
  process crashes and restarts on the same machine via local NVMe WAL, but
  losing the host machine itself still drops in-flight sessions.
- **Engine pools run on the National Compute SSH + docker route only**; other
  providers and routes are refused.
- **`yeto run up` does not run engine pools**: it refuses a pool config with
  `"role": "engine"`; start the engine pool with the pool CLI
  (`python -m yeto.launch.nc pool`).
- **Static engines need their tunnels set up by hand** (section 4); only an
  engine pool starts and supervises them.
- **The host watches no GPU memory**: the agents run the engines' memory
  telemetry; the host's resource sampler reports the host only.
- **Every switch costs a full prefill** of each running trajectory (the load
  clears the prefix cache), and the post-load checks run with the gate closed:
  keep `checks.fixed_max_tokens` at the answer length the model needs.
- **Cross-process HBM weight persistence (ROCm HIP IPC / CUDA IPC) is out of
  scope.** `engine_agent.fast_cache` accelerates same-host restarts by keeping
  verified weights in `/dev/shm` (with automatic local NVMe fallback under hard
  memory and tmpfs guardrails), skipping network fetches and slow disk I/O,
  while vLLM still performs normal H2D weight loading on restart. Keeping
  weights resident in GPU HBM across vLLM process restarts via `hipIpcGetMemHandle`
  / `cudaIpcGetMemHandle` tightly couples to vLLM's internal allocator and
  ROCm/CUDA driver fault behavior under TP8 SIGKILL, and is intentionally
  scoped out as a separate technical spike.
