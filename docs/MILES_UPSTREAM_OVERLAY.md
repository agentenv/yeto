# Miles Upstream Overlay, Dual-Mode Probing & Passthrough Guide

This document describes Yeto's upstream-tracking Miles architecture:

1. **Three-Layer Daemonless Overlay Build & Patch Governance** (`docker/miles-overlay/`, `packages/yeto-miles-plugins/`, `patches/`)
2. **Dual-Mode Runtime Verification & Fail-Closed Capability Probing** (`yeto/rl/adapters/miles/capability_probe.py`, `pins.py`, `revision.py`, `scripts/check_image_symbols.py`)
3. **Generic Upstream Passthrough Recipe & Homogeneous Thin Path** (`--rl-miles-upstream-passthrough`, `--rl-homogeneous-thin-path`, `2T3R`/`1T4R` B200 runs)

> **Zero-Regression Guarantee for Frozen Customer Images:** All new upstream-overlay, probing, and passthrough behaviors are strictly opt-in. Existing frozen `k31/*` and `ports-v1` customer lineages keep `pin_locked` verification and existing closed recipes byte-for-byte unchanged.

---

## 1. Three-Layer Overlay Architecture & Patch Governance

Instead of carrying long-lived `agentenv/miles` fork branches behind upstream `radixark/miles`, new upstream releases are assembled as a reproducible 3-layer daemonless `crane` overlay:

```text
Layer 1: Pinned official base image   docker.io/radixark/miles@sha256:<64-hex>
Layer 2: Standalone plugin wheel      packages/yeto-miles-plugins/ (site-packages)
Layer 3: Thin emergency patch queue   patches/<target>/*.patch (<= 300 LoC cap)
Metadata: /opt/yeto/overlay-manifest.json (schema: yeto.miles.overlay-manifest/v1)
```

### Build & Governance Rules

- **Digest-pinned base image (Layer 1):** `docker/miles-overlay/build.sh` requires an immutable `@sha256:<64-hex>` digest and rejects floating tags such as `:latest` or `:v0.2.1`.
- **Standalone plugin package (Layer 2):** `packages/yeto-miles-plugins/` builds as a pure-Python wheel without `torch` or CUDA dependencies and plugs into upstream Miles `load_function` hooks (`--custom-update-weight-post-write-path`, `--sglang-custom-pull-weights-pre-read-hook`, custom generate/loss hooks, etc.).
- **Patch metadata headers & 300 LoC budget (Layer 3):** Every `patches/<target>/*.patch` file must declare all four mandatory headers and stay within a **300 cumulative non-blank added/modified LoC cap per target**, enforced by `docker/miles-overlay/patch_lint.py`:
  - `Target:` upstream repository and baseline ref (e.g. `radixark/miles@v0.2.1`)
  - `Upstream:` upstream PR/Issue URL or explicit `internal-only: <reason>`
  - `Sunset:` expiration date (`YYYY-MM-DD`) or target upstream version
  - `Owner:` responsible engineer / team
- **Frozen customer delivery SOP (`customer/<slug>-<YYYYMMDD>`):** Emergency customer builds declare `lineage_kind: customer_frozen` in `docker/miles-overlay/customers/<slug>-<YYYYMMDD>.lock.json`. General platform features are rejected on frozen customer targets by `docker/miles-overlay/customers/check_frozen.py`; reusable fixes must be migrated to `packages/yeto-miles-plugins/` or upstream PRs.
- **Periodic upstream sync & Sunset audit:** Run `scripts/miles_upstream_sync.py` against a target `radixark/miles` git ref to test-apply patches in an isolated temporary worktree, identify `upstream_landed` empty-diff patches ready for deletion, and fail `--strict` CI on overdue `Sunset` entries.

```bash
# Local dry-run / tarball build without pushing to a registry
docker/miles-overlay/build.sh \
  --lock docker/miles-overlay/versions.lock.example.json \
  --local-tar

# Lint patch queue headers and 300-LoC cumulative budget
python3 docker/miles-overlay/patch_lint.py patches/miles --max-loc 300

# Audit patches against a target upstream Miles checkout
python3 scripts/miles_upstream_sync.py \
  --upstream-repo /path/to/radixark-miles \
  --ref v0.2.1 \
  --patches-dir patches/miles \
  --strict
```

### Overlay Manifest Schema (`/opt/yeto/overlay-manifest.json`)

Every overlay image writes `/opt/yeto/overlay-manifest.json` with schema `yeto.miles.overlay-manifest/v1`:

```json
{
  "schema": "yeto.miles.overlay-manifest/v1",
  "lineage_kind": "upstream_overlay",
  "base_image": "docker.io/radixark/miles@sha256:...",
  "base_image_digest": "sha256:...",
  "upstream_miles_ref": "v0.2.1",
  "upstream_origin": "https://github.com/radixark/miles",
  "plugins_version": "0.1.0",
  "plugins_sha256": "...",
  "patches": []
}
```

---

## 2. Dual-Mode Runtime Verification (`pin_locked` vs `upstream_probed`)

`yeto/rl/adapters/miles/revision.py` exposes `verify_miles_runtime(...)` supporting two explicit modes (configured via `--rl-miles-verify-mode`):

| Mode | Default? | Behavior | Target Lineages |
| :--- | :--- | :--- | :--- |
| `pin_locked` | **Yes** | Delegates 100% untouched to `verify_miles_revision` (exact git SHA, `agentenv/miles` or former fork origin, detached clean tree, or exact `miles_execution_source_sha256`). | Frozen `k31/*` and `ports-v1` customer images |
| `upstream_probed` | Opt-in | Reads `/opt/yeto/overlay-manifest.json` (if present) or installed `miles` package metadata, accepts `radixark/miles` upstream origins without fork-SHA hard locking, and runs fail-closed `capability_probe.py` for declared capabilities before GPU allocation. | Upstream `radixark/miles` v0.2.1+ and 3-layer overlays |

### Programmatic & Island Startup Usage

At island startup (`yeto/rl/adapters/miles/island_entry.py`), `--rl-miles-verify-mode pin_locked` (default) executes the untouched `verify_miles_revision(...)` check. When `--rl-miles-verify-mode upstream_probed` is passed, `island_entry.py` derives the required capability set via `required_capabilities_for_argv(...)` (`miles_load_function`, plus `gpu_delta` / `disk_delta` / `broadcast_packed`, `weight_hooks`, and `tito_model` when requested) and invokes `verify_miles_runtime(...)` fail-closed before importing Miles hooks or launching GPUs:

```python
from yeto.rl.adapters.miles.capability_probe import required_capabilities_for_argv
from yeto.rl.adapters.miles.revision import verify_miles_runtime

# Frozen customer image (default, 100% identical to verify_miles_revision)
verify_miles_runtime("/root/miles", mode="pin_locked")

# Upstream / overlay image with fail-closed capability handshake
caps = required_capabilities_for_argv(["--update-weight-transfer-mode", "gpu-delta"])
result = verify_miles_runtime(
    "/root/miles",
    mode="upstream_probed",
    required_capabilities=caps,
)
```

### Fail-Closed & Anti-Mock Guarantees

`yeto/rl/adapters/miles/capability_probe.py` validates every required CLI flag, choice value, and real dotted Python symbol before training starts:

- **No silent `hasattr` skips:** Any missing module, missing attribute, missing CLI flag/choice, import exception, or incompatible call signature raises `CapabilityContractError` naming the missing symbol/flag, expected path, and image identifier.
- **No mock / stub false greens:** `unittest.mock` (`Mock`, `MagicMock`, `AsyncMock`), `types.SimpleNamespace`, and in-memory `types.ModuleType` objects without a real backing file on disk are rejected with status `mock_rejected`.

---

## 3. Standalone Symbol Contract CI Gate (`scripts/check_image_symbols.py`)

Run `scripts/check_image_symbols.py` inside a candidate upstream or overlay container during CI or image onboarding to verify real installed `miles` and `sglang` packages.

### Built-In Capability Profiles

| Profile | Required Capabilities | Optional Capabilities |
| :--- | :--- | :--- |
| `upstream-v0.2.1` | `miles_load_function` (`miles.utils.misc:load_function`), `weight_hooks` (`--custom-update-weight-post-write-path`, `--sglang-custom-pull-weights-pre-read-hook`), `gpu_delta`, `disk_delta`, `broadcast_packed`, `tito_model` (`--tito-model`) | `sglang_output_streamer`, `sglang_unified_radix_cache` |
| `fabric-delta` | `miles_load_function`, `weight_hooks`, `disk_delta`, `gpu_delta` | `broadcast_packed` |
| `prm-v6-sglang` | `sglang_output_streamer` (`sglang.srt.managers.scheduler_components.output_streamer:SchedulerOutputStreamer.stream_output`), `sglang_unified_radix_cache` (`sglang.srt.mem_cache.unified_radix_cache:UnifiedRadixCache`) | `sglang_server_args` (`sglang.srt.server_args:ServerArgs.add_cli_args`) |

### CLI Commands

```bash
# List all built-in capability profiles and contracts
python3 scripts/check_image_symbols.py --list-profiles

# Verify upstream Miles v0.2.1+ contract in JSON strict gate mode (inside container)
python3 scripts/check_image_symbols.py --profile upstream-v0.2.1 --json --strict

# Verify cross-cloud fabric delta hook + transfer mode contract
python3 scripts/check_image_symbols.py --profile fabric-delta --json --strict

# Verify PRM-V6 SGLang real hook targets (fails closed on SGLang internal drift)
python3 scripts/check_image_symbols.py --profile prm-v6-sglang --json --strict

# Probe a custom combination of capabilities against an explicit overlay manifest
python3 scripts/check_image_symbols.py \
  --capability weight_hooks \
  --capability gpu_delta \
  --manifest /opt/yeto/overlay-manifest.json \
  --json --strict
```

### Exit Codes

- `0`: All required capabilities resolved from real files on disk, zero mock/stub violations, and overlay manifest valid (if present under `--strict`).
- `1`: One or more required symbols/CLI flags are missing, signature-incompatible, failed to import, resolved to a mock/stub object, or (under `--strict`) the overlay manifest is malformed.
- `2`: Invalid CLI arguments.

---

## 4. Generic Upstream Passthrough & Homogeneous Thin Path (`2T3R`/`1T4R`)

To run newly released upstream `radixark/miles` models (such as `Qwen4-35B-A3B`, official `Kimi-K3.1`, or `DeepSeek-V4.1`) on homogeneous single-cluster setups (e.g., B200 `2T3R` or `1T4R`) without adding closed recipe enums or bypassing validation via `YETO_MILES_TRAIN_EXTRA_ARGV`:

### Opt-In Flags

- `--rl-model-recipe generic`
- `--rl-miles-upstream-passthrough`: enables upstream-native model passthrough on `generic` recipe (when omitted, unknown closed recipes and strict `RLRunConfig` leaf validation remain unchanged).
- `--rl-miles-passthrough-argv <ARGV>`: repeatable shell-quoted upstream Miles argument string (or JSON token list) forwarded into the compiled Miles launch argv.
- `--rl-homogeneous-thin-path`: enables direct single-cluster trainer/rollout placement (`2T3R`, `1T4R`) and native weight sync (`p2p`, `broadcast_packed`, `gpu-delta`, `disk-delta`) without requiring a cross-cloud release store.
- `--rl-miles-verify-mode upstream_probed`: pairs upstream passthrough with fail-closed capability probing instead of `pin_locked` fork SHA checks.

### Example: B200 Homogeneous `Qwen4-35B-A3B` 262k (`2T3R` / `1T4R`)

See `examples/own-cluster/run.b200-qwen4-35b-262k-upstream.json` for a complete dry-run-verified cluster config (run via `yeto launch <trainer.argv> --dry-run` using the `trainer.argv` array in the JSON):

```bash
python3 -c '
import json, subprocess, sys
cfg = json.load(open("examples/own-cluster/run.b200-qwen4-35b-262k-upstream.json"))
raise SystemExit(subprocess.call([sys.executable, "-m", "yeto.cli", "launch", *cfg["trainer"]["argv"], "--dry-run"]))
'
```

### Preserved Safety Guardrails

Even with `--rl-miles-upstream-passthrough` and `--rl-homogeneous-thin-path` enabled, Yeto unconditionally enforces:

1. **Miles FT flag rejection:** All `FAULT_TOLERANCE_FLAGS` (`--indep-dp`, `--use-fault-tolerance`, etc.) are rejected to prevent control-plane conflicts.
2. **Adapter ownership protection:** Conflicting `ADAPTER_OWNED_FLAGS` in passthrough argv fail loudly rather than silently overwriting Yeto-managed placement or safety flags.
3. **Observability & safety boundaries:** Yeto's 18 circuit breakers, structured event logging, optional `SessionHost WAL`, and default deny-egress sandbox network policies remain active.
