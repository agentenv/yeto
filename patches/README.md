# Upstream Emergency Patches (`patches/`)

This directory holds the **thin Layer 3 emergency patch queue** applied on top
of pinned upstream base images (`radixark/miles`, `sgl-project/sglang`, etc.) by
`docker/miles-overlay/build.sh`.

Patches are a **temporary escape hatch**, never a permanent fork. Put reusable
Yeto extensions in `packages/yeto-miles-plugins/` using upstream Miles
`load_function` hooks first.

## Directory Layout

```text
patches/
├── README.md
├── miles/
│   ├── 0001-short-description.patch
│   └── 0002-another-fix.patch
└── sglang/
    └── 0001-short-description.patch
```

Patches under `patches/<target>/` are applied in **lexicographical filename
order**.

## Governance Hard Limits (CI-Enforced)

Every `.patch` file under `patches/<target>/` is validated by
`docker/miles-overlay/patch_lint.py` before CI passes or an overlay image can be
built:

1. **Mandatory Headers** (must appear before the first `diff --git` / `--- `
   line; plain `Key: value` or `# Key: value` forms are accepted):
   - `Target`: target upstream repository and baseline ref/version (e.g.,
     `radixark/miles@v0.2.1`).
   - `Upstream`: upstream PR/Issue URL (`https://...`) OR explicit
     `internal-only: <reason>` explaining why it cannot be upstreamed.
   - `Sunset`: retirement date (`YYYY-MM-DD`) OR target upstream release version
     (e.g., `v0.3.0` or `radixark/miles@v0.3.0`). Optional explicit renewal may
     be recorded via `Renewed-Until: YYYY-MM-DD`.
   - `Owner`: accountable owner handle or email (e.g., `@rl-platform`).
2. **Hard 300-LoC Budget per Target**: cumulative non-blank added/modified lines
   (`+` lines inside unified diff hunks, excluding `+++` file headers and blank
   lines) across all `patches/<target>/*.patch` files MUST be `<= 300`.
   Exceeding 300 LoC fails CI and the overlay builder; move logic into
   `packages/yeto-miles-plugins/` or land an upstream PR instead.
3. **Clean Unified Diff Format**: every patch must contain at least one valid
   unified diff hunk (`---`, `+++`, `@@ ... @@`) with exact line counts and no
   binary diffs.

## Example Patch Header

```diff
Target: radixark/miles@v0.2.1
Upstream: https://github.com/radixark/miles/pull/1234
Sunset: 2027-03-31
Owner: @rl-platform

--- a/miles/utils/example.py
+++ b/miles/utils/example.py
@@ -1,3 +1,4 @@
 def hello():
+    # temporary hotfix until PR #1234 lands
     return "world"
```

## Validation & Upstream Sync Audit

```bash
# Lint all patches under patches/
python3 docker/miles-overlay/patch_lint.py patches

# Audit patches against a newer upstream checkout and check Sunset expiry
python3 scripts/miles_upstream_sync.py \
  --repo /path/to/radixark-miles \
  --ref v0.2.1 \
  --patches-dir patches/miles \
  --strict
```
