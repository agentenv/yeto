# Frozen Customer Delivery SOP (`customer_frozen`)

When an urgent customer request cannot wait for an upstream `radixark/miles`
release, cut an **immutable, read-only customer delivery** here instead of
accumulating long-lived patches on a shared fork branch.

## Naming & Immutability Contract

- Lockfile path: `docker/miles-overlay/customers/<slug>-<YYYYMMDD>.lock.json`
- Delivery git tag / branch: `customer/<slug>-<YYYYMMDD>`
- Overlay manifest lineage: `lineage_kind: "customer_frozen"`
- Base image: MUST be pinned by immutable manifest digest (`@sha256:...`).

## Example Frozen Customer Lockfile

```json
{
  "lineage_kind": "customer_frozen",
  "base_image": {
    "repository": "docker.io/radixark/miles",
    "manifest_digest": "sha256:0000000000000000000000000000000000000000000000000000000000000000",
    "platform": "linux/amd64"
  },
  "upstream": {
    "miles_ref": "v0.2.1",
    "miles_origin": "https://github.com/radixark/miles",
    "sglang_ref": "v1.0.1"
  },
  "plugins": {
    "package": "yeto-miles-plugins",
    "version": "0.1.0"
  },
  "customer": {
    "slug": "acme",
    "date": "20261223",
    "delivery_ref": "customer/acme-20261223",
    "frozen": true,
    "read_only_policy": "bugfix-only",
    "baseline_source": "radixark/miles@v0.2.1",
    "allowed_patches": [
      {
        "name": "0001-acme-hotfix.patch",
        "scope": "customer_bugfix",
        "incident": "INC-2026-1223"
      }
    ]
  }
}
```

## Read-Only Maintenance Rules

1. **No general platform features on `customer_frozen` targets**:
   - Unauthorized base image upgrades, `yeto-miles-plugins` version/hook bumps,
     extra feature wheels, or unwhitelisted patches are rejected by
     `docker/miles-overlay/customers/check_frozen.py`.
2. **Where reusable work lands**:
   - Land reusable capabilities on the upstream tracking line
     (`lineage_kind: "upstream_overlay"`), inside `packages/yeto-miles-plugins/`
     or (temporarily) in `patches/<target>/` with an upstream PR and `Sunset`.
3. **Emergency customer bugfixes**:
   - Only severe defects affecting the same frozen customer delivery may add a
     scoped `customer_bugfix` patch with an incident ID (`--allow-emergency-hotfix`).
   - Any new base image upgrade requires cutting a brand-new dated delivery
     (`customer/<slug>-<NEWDATE>`), leaving the prior delivery intact.
4. **Legacy frozen deliveries (`k31/*`, `ports-v1`)**:
   - Existing `docker/miles-k31/*` and `agentenv/miles` frozen customer lines
     remain untouched and continue using `mode="pin_locked"`.

## Running the Governance Check

```bash
# Validate all frozen customer locks
python3 docker/miles-overlay/customers/check_frozen.py \
  --customers-dir docker/miles-overlay/customers

# CI diff check against main
python3 docker/miles-overlay/customers/check_frozen.py \
  --git-base origin/main --git-head HEAD
```
