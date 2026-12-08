# Harbor harness for agentic RL

Harbor runs the agent side of agentic RL: task loading, sandbox, agent, verifier.
yeto adds the outer layer (admission, outcome, trust boundary) and the backend
glue for Miles and verl.

Status: Harbor trials with the oracle / nop agents and Codex trajectories with a
real model run on boat sandboxes on both the Miles and the verl agent paths.
A full training run on either backend: not verified.

## Who does what

| Part | Owner | Code |
|---|---|---|
| Task loading, sandbox (provider), agent install/launch, tool exec, verifier, teardown | Harbor | `harbor.trial.Trial` |
| Agent | Harbor's built-in `codex` agent, build pinned to `CODEX_VERSION` (`pins.py`) | Harbor `agents/installed/codex.py` |
| Neutral types `AgentTask` / `TrialVerdict` / `AgentTrajectory` | yeto core | `yeto/rl/agentic/types.py` |
| Outer layer: admission (bounded sandboxes, drain, policy version), OK / POLICY_LIMIT / ABORTED, trust boundary, metrics | yeto core | `yeto/rl/agentic/{admission,outcome,trust,runner}.py` |
| Harbor edge: `AgentTask` -> `TrialConfig`, `TrialResult` -> `TrialVerdict` | yeto | `trial.py` |
| Miles backend: Miles' example + session server; yeto agent function and reward hook | Miles + yeto | `yeto/rl/adapters/miles/harbor_agent.py` |
| verl backend: `HarborAgentLoop(AgentLoopBase)`, registered as `yeto_harbor` | yeto (verl unchanged) | `yeto/rl/adapters/verl/harbor_agent_loop.py` |
| Token recorder in front of the sampler | yeto | port: `yeto/rl/agentic/recorder.py`; records proxy: `yeto/rl/harness/gateway/` |

## Outcome rule

| Harbor result | Outcome | Reward | Trained |
|---|---|---|---|
| verifier result, no exception | OK | verifier `reward` | yes |
| `AgentTimeoutError`, `MaxSeqLenExceededError`, `SingleTurnMaxSeqLenExceededError`, context/output length errors | POLICY_LIMIT | verifier reward if it ran, else 0 | yes |
| any other exception, no verifier result, wall-clock cap, admission draining, token misalignment (verl) | ABORTED | none | no |

Miles' example scores the ABORTED cases 0 (`AgentError`); yeto does not.
Configuration errors and trust violations raise (the run stops).

## Pinned Harbor

`pins.py` pins a commit (`HARBOR_COMMIT`) of the `harbor-miles-v0.20.0` branch
(package version 0.20.0); the branch moves, so the pin is a commit, not the
branch name. Install it in the rollout image:

```bash
uv pip install "harbor[modal] @ git+https://github.com/harbor-framework/harbor@<HARBOR_COMMIT>"
```

`installed_problem()` reports an installed version or commit that differs from
the pin.

### harbor-miles-v0.20.0 vs 0.24.0

- Only on the branch (absent from upstream 0.24.0): terminus-2
  `response_length_exceeded_policy`, `MaxSeqLenExceededError` /
  `SingleTurnMaxSeqLenExceededError`, the `max_seq_len` check in `Chat`, and
  mini-swe-agent `poll_steps`; also the agent server, critic agents, S3 upload,
  a docker egress-control sidecar and Daytona auto-stop. Miles' TITO path needs
  the first four for terminus-2; `codex` does not use them.
- In both: the built-in `codex` agent; `OPENAI_BASE_URL` is copied into
  `$CODEX_HOME/config.toml` as `openai_base_url`; `extra_allowed_hosts`,
  CPU/memory enforcement policies, `override_storage_mb`, `Trial.create` /
  `Trial.run`, `TrialResult.exception_info` / `verifier_result`.
- Only in 0.24.0: a codex agent rewrite (user `config.toml` / inline JSON merged
  with the base URL, ACP mode, rollout-to-ATIF conversion), a larger Modal
  provider, `TrialConfig` and verifier changes, and more `EnvironmentType`
  values (both have `modal`, `docker`, `ack`, `opensandbox`).
- Consequence: stay on the branch commit for Miles (TITO). Moving to 0.24.0
  means re-porting those four patches, or using only agents that do not need
  them (such as codex).

## Run (Miles backend)

1. Image: install the pinned Harbor (above) next to Miles; Miles' example
   directories on the worker PYTHONPATH (`launch_common.agentic_pythonpath_dirs()`).
2. Tasks: one Harbor task directory per `metadata.instance_id`, on a path all
   workers read (`HARBOR_TASKS_DIR`).
3. Environment: `HARBOR_ENV_TYPE` (a Harbor environment type, or `boat`),
   provider credentials as Miles' sandbox-provider guide describes,
   `AGENT_TRIAL_TIMEOUT` (outer cap, default 7200 s) above `AGENT_TIMEOUT`,
   `YETO_HARBOR_MAX_IN_FLIGHT` (sandboxes per worker, default 64).
4. Flags: `harbor_agent.train_args(tito_model=..., session_server_workers=...,
   session_server_external_host=<address the sandboxes reach>)` - Miles'
   `agentic_train_args` with the agent function and reward hook swapped
   (a CPU test checks the rest is identical).
5. Network: the sandbox must reach the session-server ports and the SGLang
   router (31000), as in Miles' example README.

## Run (verl backend)

Data row: `agent_name: yeto_harbor`, `extra_info.agent_task: {task_id, agent,
provider, ...}`. Worker env: `YETO_AGENTIC_RECORDER=module:callable`,
`HARBOR_TASKS_DIR`. Known gap: verl has no per-sample drop, so an ABORTED
sample is a mask-0 placeholder with reward 0; it still counts in its GRPO
group mean. The verl launcher and island entry refuse the Miles agentic flags
(`--custom-agent-function-path`, `--use-session-server`, `--tito-model`, ...).

boat on verl: `HARBOR_ENV_TYPE=boat` (or `provider: boat` in the row; the row
wins), `HARBOR_ENV_KWARGS='{"machine_type": "small"}'` (optional). Each of
`rollout.agent.num_workers` worker processes admits up to
`YETO_HARBOR_MAX_IN_FLIGHT` sandboxes and refuses a value above
`YETO_BOAT_MAX_ACTIVE`; keep `num_workers * YETO_BOAT_MAX_ACTIVE` within the
plan. The admission gate and the boat quota are kept per event loop
(`yeto/rl/agentic/loop_local.py`); verl's `AgentLoopWorker` is a Ray async
actor, so that is one per worker process. verl builds the agent loop once per
sample: `YETO_AGENTIC_RECORDER` should return a shared recorder.

## boat sandbox provider

`provider: boat` maps to `EnvironmentConfig.import_path =
"yeto.rl.harness.harbor.boat_env:BoatEnvironment"` (Harbor unchanged).
Code: `boat_client.py` (official `boat-sdk`, quota guard), `boat_sandbox.py`
(VM + task container, no Harbor import), `boat_env.py` (Harbor
`BaseEnvironment`). Install: `pip install boat-sdk`. Credentials:
`BOAT_API_KEY`, else the boat CLI token in `~/.config/ascii/boat/config.json`.

- One boat VM per environment; the task's prebuilt `docker_image` runs as
  container `main` on the Docker bridge network; exec = `docker exec` through
  boat's detached command API (polled, no 600 s cap). Files go through a
  signed URL to `/tmp/yeto-xfer` on the VM, then `docker cp`; directories as
  one tar.gz.
- The VM is deleted on `stop` (also for `delete=False`), on any `start`
  failure and after cancellation; `ttl_s` (default 3 h) is the backstop.
- Machine type: the smallest that fits the task (`small` = 2 vCPU / 3 GiB).
  Refused: Dockerfile-only or compose tasks, GPU/TPU, Windows, network modes
  other than public.
- Quota per process (`BoatQuota`): `YETO_BOAT_MAX_ACTIVE` (default 100) live
  VMs, `YETO_BOAT_STARTS_PER_MINUTE` (default 12) creates. Several processes
  share one account: split the caps. `check_in_flight_cap()` refuses an
  admission gate above the active cap. Hourly/daily start caps are left to the
  server.
- `docker exec -e` values land in boat's command history: pass no secrets as
  exec env.
- Miles backend: the Miles example maps `HARBOR_ENV_TYPE` to Harbor's
  `EnvironmentType` and rejects `boat`. The yeto agent function
  (`adapters/miles/harbor_agent.py`) therefore builds the `TrialConfig` for
  `CUSTOM_PROVIDERS` with the verl builder (`build_trial_config`,
  `HarborSettings.from_env()`); Harbor's built-in providers keep the
  example's builder. The example's harness bindings (terminus-2 TITO
  kwargs, claude-code, opencode) do not apply on boat: only agents that
  `agent_env` wires (OpenAI base URL: codex, oracle, nop; Anthropic
  Messages: claude-code) run there.

`scripts/harbor_boat_trial.py` runs Harbor trials on boat without a model
endpoint (`oracle` scores 1, `nop` scores 0 on a solvable task).

## agentenv sandbox provider (compose tasks)

`provider: agentenv` runs on AgentENV firecracker microVMs. A task with
`environment/docker-compose.yaml` is a **compose** task: it runs under native
DinD, not the single-image path. What to know before using it:

- **Docker compose is DinD.** The microVM boots a guest image (inner dockerd,
  containerd plain snapshotter) and the project runs inside it, one writable
  image drive per service. Agents reach services by name through `main`'s
  compose network; a target behind `127.0.0.1` / `${RLF_TARGET_HOST}` in
  `main` is rewritten to the service that listens on that port (traffic never
  leaves the microVM, so it works under `no-network` too). The guest image is
  named by a source fingerprint (`aenv/aenv-compose:<16 hex>`). When the gateway
  does not have it, the first trial that misses it builds it with
  `aenv build --image` (`aenv` on PATH); concurrent trials in the process wait
  for that one build.
- **Service images** must resolve on the gateway: `aenv/...` or a bare
  `sha256:` digest. Docker references are mapped with the `aenv_images`
  environment kwarg or `YETO_AGENTENV_IMAGES` (JSON or a JSON file path);
  `{"*": "pulled"}` maps an unmapped tag to its `aenv pull --image` name.
  Services with `build:` are built first with `aenv compose build` (once per
  content fingerprint per process) and referenced by digest. The task's Docker
  `image_digest` is never used: AgentENV digests name OverlayBD descriptions.
- **Guest isolation**: the guest keeps the rendered project (flag included) for
  the per-service operations, so a plan with any bind mount (guest paths pass
  the planner), a local volume whose driver binds a path, or a `main` that is
  privileged, uses a host namespace, adds `SYS_ADMIN`-class caps or devices is
  refused as a definition error. `main` gets `sleep infinity` only when it
  declares no `command`; a short `command` there makes `compose up` fail.
- **Capabilities**: `docker_compose`, `dynamic_network_policy`,
  `disable_internet`, and an allowlist of IPv4 addresses, IPv4 CIDRs and exact
  hostnames. IPv6 and wildcard hostnames are off (the gateway rejects IPv6 CIDRs
  and its domain rules are exact), so such a task is refused before start.
- **Model host on the agent allowlist** (`trial.model_host_allowed`): added when
  the task's agent phase is public or the provider can switch policy at run time
  (agentenv; Harbor docker only with egress control: a Linux host or an nftables
  kernel). A no-network/allowlist task on a provider that cannot switch (boat,
  docker without egress control) gets no entry, since Harbor would refuse the
  phase switch; its agent cannot reach the model, logged once per provider.
- **Egress is agentenv's fields, not Harbor's sidecar.** `network_mode` maps to
  agentenv's internet-access switch and its allow / deny lists, applied by the
  gateway outside the guest. An allowlist sends IPv4 literals as `/32`, names
  verbatim, and always adds a deny-all `0.0.0.0/0` (a domain rule needs the
  deny-all base). Harbor's `docker-egress-control` sidecar (an overlay of
  Harbor's own docker provider: nftables + a gost proxy in `main`'s network
  namespace) is not added and would not take effect under DinD: the guest
  image does not ship it, and the policy that binds the microVM is the
  gateway's. The guest kernel does have netfilter -- the inner dockerd
  programs its own iptables for the compose networks -- so this is not a
  missing `CAP_NET_ADMIN`.
  Preflight checks the guest kernel's bridge, netfilter, and free disk, which
  the inner dockerd needs.
- **When a policy is applied.** A task whose baseline and every phase are
  `public` never calls the network endpoint, single-image or compose: such a
  single-image trial makes exactly the calls it made before compose support.
  A non-public baseline is installed right after start; agent / verifier phases
  that differ are switched through Harbor's `set_network_policy` and restored
  after. A task with any non-public policy is not pooled (the pool would hand
  its egress to the next task); it gets its own microVM.
- **Limits:** at most 24 services (one image drive each, `compose_N` at
  `/mnt/compose_N`); guest control-plane port `49983` (envd) may not be
  published; every service image must already be resolvable (`sha256:<digest>`
  or `aenv/<name>:<tag>`) -- build or `aenv pull --image` it first, a bare
  `registry/name:tag` is refused. CPU/memory take the larger of the declaration
  and the inner-docker floor (4 vCPU / 8 GiB for the daemon, plus 1 vCPU / 2 GiB
  for each service after the first). Disk takes `[environment].storage_mb`
  (or `storage`) when declared, never below the `YETO_AGENTENV_DISK_SIZE_MB`
  default, and at most 256 GiB; undeclared keeps the default.
- **Ingress stays public.** Proxied service ports keep AgentENV's
  `allowPublicTraffic: true` (the create default), so an agent or verifier hits
  `{port}-{sandbox_id}.{domain}` with no traffic token -- required for an IP
  target the task expects to reach directly.
- **Not pooled:** a compose microVM is always cold-created; single-image agentenv
  tasks with an all-public policy keep the reuse pool.
- **FLAG:** each trial gets its own `FLAG`, passed to compose interpolation
  through `compose_interpolation_env` (verifier and target only, never the agent
  env). A `${FLAG:?}` in the project is thus satisfied. A single-image agentenv
  trial gets no interpolation slot.
- **A bad compose definition is not retried** (`ComposeDefinitionError` is in the
  setup-retry deny list): another sandbox would fail the same way. A
  `compose up --wait` that reports a service unhealthy or exited (or still
  failing its healthcheck at the wait timeout) is such an error and is not
  counted as an infra attempt; a gateway/HTTP error while running it stays
  `ComposeInfraError`.
- **What a compose task is:** `environment/docker-compose.yaml`, one test for the
  sampler start check (planner on PATH) and the trial (`trial.task_has_compose`).
  A `tests/docker-compose.yaml` alone (a compose verifier beside a single-image
  agent) is refused as a task definition error at the sampler start, in the
  trial, and by `yeto sandbox check` (A15).

## Codex + records proxy

The pinned Codex build refuses `wire_api = "chat"`: it only speaks the
Responses API, so the records proxy (Responses -> Chat, `yeto/rl/harness/gateway/`)
is its path to a chat-template engine. Codex first tries a WebSocket on
`/v1/responses` (the proxy answers 405), then uses HTTP POST.

What the yeto side sets for Codex: `reasoning_summary=none` and
`web_search=disabled` (`trial.CODEX_KWARGS`); the proxy leaves Codex's
`namespace` (sub-agent) tools out of the prompt; the `qwen38` template merges
Codex's two leading system messages (instructions + developer message).

`scripts/modal_records_endpoint.py` serves a model with SGLang behind the
records proxy on Modal (tunnel plus a secret path prefix) for Codex trials. On
both the Miles path (agent function + reward hook, proxy in place of the
session server) and the verl path (`HarborAgentLoop.run`, HTTP recorder over
the proxy), every recorded turn re-tokenizes to the same ids as the stream.

## pi + records proxy

`agent: pi` runs the pi coding agent (badlogic/pi-mono, npm
`@earendil-works/pi-coding-agent`, `PI_VERSION` in `pins.py`) through
`pi_agent.YetoPi`, a subclass of Harbor's built-in `pi` agent. Harbor's agent
installs the deprecated `@mariozechner/pi-coding-agent` and sets no base URL;
`YetoPi` installs the current package and writes pi's `models.json` /
`settings.json` (`pi_config.py`) before Harbor's own `pi --print --mode json`
command runs:

- provider `yeto`, `api = "openai-completions"` (the proxy's
  `/chat/completions` entry), `baseUrl` = `$OPENAI_BASE_URL`; the model name is
  `yeto/<model>`, so Harbor copies no host API key into the sandbox;
- `maxTokens` = the proxy's signed per-turn `max_tokens`
  (`HarborSettings.turn_max_tokens`, set by the agentic round): pi sends
  `max_tokens` on every call and the gateway refuses any other value;
  `contextWindow` is unbounded so pi never lowers it;
- no compaction, no project trust, 1800 s HTTP idle timeout, offline
  (`PI_OFFLINE`, no version check, no telemetry).

pi's tools are `read`, `bash`, `edit`, `write` as OpenAI function tools; the
Qwen3 templates render them as `<tool_call>` JSON.

## Claude Code + records proxy (Anthropic Messages)

`agent: claude-code` runs Harbor's built-in claude-code agent against the
records proxy's Anthropic Messages route, `POST <base>/t/<tid>/<token>/v1/messages`
(`yeto/rl/harness/gateway/proxy.py`). Claude Code posts to
`/v1/messages?beta=true`; the route ignores the query. Claude Code is wired
for the gateway (route, environment, sidecar calls) but is not a verified
training harness: no Claude Code build is pinned (Harbor installs the latest;
the hint headers below need 2.1.273 or later) and no task adaptation exists.

What the yeto side sets (`trial.agent_env`, `trial.CLAUDE_CODE_ENV`):

- `ANTHROPIC_BASE_URL` = the trajectory's base URL without `/v1` (Claude Code
  appends `/v1/messages` itself) and a dummy `ANTHROPIC_API_KEY` (the token in
  the path is the credential). The model name is the bare served name: Harbor
  passes it as `ANTHROPIC_MODEL` and points the Opus/Sonnet/Haiku and
  subagent aliases at it, and the gateway refuses any other `model`.
- `CLAUDE_CODE_MAX_OUTPUT_TOKENS` = the signed per-turn `max_tokens`
  (`HarborSettings.turn_max_tokens`): Claude Code sends `max_tokens` on every
  call and a policy turn may not change it.
- `CLAUDE_CODE_GATEWAY_HINT_HEADERS=1`: every request carries
  `x-claude-code-request-class` (`main`, `subagent`, `workflow`, `compaction`,
  `auxiliary`). The gateway samples and answers a request marked
  `compaction`, `auxiliary` or `subagent` (or `x-yeto-call-class: sidecar`),
  but writes no record for it and leaves the trajectory's chain alone; it is
  counted per class in the round event, and its `max_tokens` may be below the
  signed value (never above). `main`, `workflow`, any other value or no header
  is a policy turn. Every model route reads these headers the same way
  (`yeto/rl/harness/gateway/core.py`, sidecar calls).
- `CLAUDE_CODE_ATTRIBUTION_HEADER=0`: no attribution block in front of the
  system prompt. The gateway joins the `system` blocks into one system
  message, so the block would otherwise reach the model.
- `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1`: no tool search (`defer_loading`
  tools and `tool_reference` blocks, which the route refuses), context
  management or structured-output fields (which it ignores).
- `CLAUDE_STREAM_IDLE_TIMEOUT_MS=1800000`: the route writes a reply's events
  only once the whole reply is sampled; until then a call gets a `ping` event
  every 15 s (`proxy.PING_S`), and pings alone keep Claude Code's stream
  watchdog quiet for about 10 minutes by default.

The route:

- Tools: client tools (`name`, `description`, `input_schema`) become Chat
  functions and render exactly as the same functions on the Chat entry.
  Anthropic-defined and server tools (a `type` other than `custom`, such as
  `web_search_20250305` or `advisor_20260301`) are refused with the Messages
  API's `Input tag ...` wording, so Claude Code retries without the advisor.
- Replies: a Messages API message (`thinking`, `text` and `tool_use` blocks;
  a thinking block's `signature` is a digest of its text). A streamed reply is
  `message_start`, per block `content_block_start` / one
  `content_block_delta` (`text_delta`; `thinking_delta` then
  `signature_delta`; `input_json_delta` with the whole input) /
  `content_block_stop`, then `message_delta` (stop reason, output tokens) and
  `message_stop`.
- Errors: the Anthropic error body (`{"type": "error", "error": {"type",
  "message"}}`) with the route's status (400 bad request, 403 token, 409
  invalid trajectory, 502 engine failure, 503 draining member). A streamed
  call still running after 15 s has its 200 already: an error after that
  point is an `error` event.
- `count_tokens` and `/v1/models` are not served (Claude Code estimates the
  context; model discovery is off unless enabled).

Known limitation: a `role: "system"` entry inside `messages` is refused (400,
`Unexpected role "system"`). Claude Code sends reminders as such entries for a
model name it does not recognize; on that 400 it moves their text into user
messages and retries once, and keeps the text there for the rest of the
conversation (until it compacts). The refused request records nothing, but
the reminders reach the model as user text, not as system text.

Local smoke against a records proxy (`<base>` is the proxy's URL, with the
`/k/<secret>` prefix when the recorder serves one):

```bash
ANTHROPIC_BASE_URL=<base>/t/<tid>/<token> ANTHROPIC_API_KEY=dummy \
ANTHROPIC_MODEL=<served model> ANTHROPIC_DEFAULT_HAIKU_MODEL=<served model> \
ANTHROPIC_DEFAULT_SONNET_MODEL=<served model> ANTHROPIC_DEFAULT_OPUS_MODEL=<served model> \
CLAUDE_CODE_SUBAGENT_MODEL=<served model> CLAUDE_CODE_MAX_OUTPUT_TOKENS=<signed max_tokens> \
CLAUDE_CODE_GATEWAY_HINT_HEADERS=1 CLAUDE_CODE_ATTRIBUTION_HEADER=0 \
CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1 CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 \
claude --print --output-format=stream-json --verbose "<task>"
```
