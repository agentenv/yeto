#!/usr/bin/env bash
# Daemonless 3-layer overlay image builder for pinned upstream radixark/miles bases.
#
# Generalizes docker/miles-k31/build.sh without modifying frozen customer files:
#   Layer 1: Pinned upstream radixark/miles@sha256:... (mutable tags rejected)
#   Layer 2: Standalone packages/yeto-miles-plugins wheel unpacked into site-packages
#   Layer 3: Validated patches/<target>/*.patch (<=300 LoC, mandatory headers)
#   Manifest: /opt/yeto/overlay-manifest.json (schema: yeto.miles.overlay-manifest/v1)
#
# Usage:
#   docker/miles-overlay/build.sh [options]
#
# Options:
#   --lock <path>            Overlay lock JSON (default: docker/miles-overlay/versions.lock.example.json)
#   --base-image <ref>       Pinned base image (<repo>@sha256:<64hex>); overrides lock
#   --plugins-src <dir>      Plugin package directory (default: packages/yeto-miles-plugins)
#   --plugins-wheel <whl>    Prebuilt yeto-miles-plugins wheel (skips wheel build)
#   --patches-dir <dir>      Target patch queue directory (e.g. patches/miles)
#   --patches-target <name>  Patch target name (default: basename of --patches-dir)
#   --target-src <dir>       Upstream checkout directory for applying Layer 3 patches
#   --target-ref <ref>       Git ref inside --target-src (default: HEAD)
#   --target-dest <path>     Container target path (default: root/miles)
#   --lineage-kind <kind>    upstream_overlay | customer_frozen (default: from lock)
#   --dest-repo <repo>       Target OCI repository (required for --push)
#   --tag <tag>              Target OCI tag
#   --out <dir>              Work/output directory (default: mktemp)
#   --max-patch-loc <n>      Cumulative LoC cap per patch target (default: 300)
#   --site-packages <path>   Container site-packages path
#   --mtime <epoch>          Deterministic tar mtime (default: 1700000000)
#   --dry-run                Validate lock/digest/wheel/patches and write manifest; no tar or push
#   --local-tar              Build local layer.tar + overlay-manifest.json without crane/push (default)
#   --push                   Append layer.tar onto pinned base via crane and push to --dest-repo
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python3}"
CRANE="${CRANE:-crane}"

LOCK="${LOCK:-docker/miles-overlay/versions.lock.example.json}"
BASE_IMAGE="${BASE_IMAGE:-}"
PLUGINS_SRC="${PLUGINS_SRC:-packages/yeto-miles-plugins}"
PLUGINS_WHEEL="${PLUGINS_WHEEL:-}"
PATCHES_DIR="${PATCHES_DIR:-}"
PATCHES_TARGET="${PATCHES_TARGET:-}"
TARGET_SRC="${TARGET_SRC:-}"
TARGET_REF="${TARGET_REF:-}"
TARGET_DEST="${TARGET_DEST:-}"
LINEAGE_KIND="${LINEAGE_KIND:-}"
DEST_REPO="${DEST_REPO:-}"
TAG="${TAG:-}"
OUT="${OUT:-}"
MAX_PATCH_LOC="${MAX_PATCH_LOC:-300}"
SITE_PACKAGES="${SITE_PACKAGES:-}"
MTIME="${MTIME:-1700000000}"
DRY_RUN=0
PUSH=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --lock) LOCK="$2"; shift 2 ;;
    --base-image) BASE_IMAGE="$2"; shift 2 ;;
    --plugins-src) PLUGINS_SRC="$2"; shift 2 ;;
    --plugins-wheel) PLUGINS_WHEEL="$2"; shift 2 ;;
    --patches-dir) PATCHES_DIR="$2"; shift 2 ;;
    --patches-target) PATCHES_TARGET="$2"; shift 2 ;;
    --target-src) TARGET_SRC="$2"; shift 2 ;;
    --target-ref) TARGET_REF="$2"; shift 2 ;;
    --target-dest) TARGET_DEST="$2"; shift 2 ;;
    --lineage-kind) LINEAGE_KIND="$2"; shift 2 ;;
    --dest-repo) DEST_REPO="$2"; shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --max-patch-loc) MAX_PATCH_LOC="$2"; shift 2 ;;
    --site-packages) SITE_PACKAGES="$2"; shift 2 ;;
    --mtime) MTIME="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --local-tar) PUSH=0; shift ;;
    --push) PUSH=1; shift ;;
    -h|--help)
      sed -n '2,31p' "$0"
      exit 0
      ;;
    *)
      echo "[miles-overlay] unknown option: $1" >&2
      exit 2
      ;;
  esac
done

if [ "$DRY_RUN" = 1 ] && [ "$PUSH" = 1 ]; then
  echo "[miles-overlay] ERROR: --dry-run and --push are mutually exclusive" >&2
  exit 2
fi

if [ -n "$LOCK" ] && [ ! -f "$LOCK" ]; then
  echo "[miles-overlay] ERROR: lock file not found: $LOCK" >&2
  exit 1
fi

# 1. Fail-fast base image digest check + lineage extraction (rejects mutable tags like :latest).
RESOLVED_JSON=$("$PYTHON" - "$LOCK" "$BASE_IMAGE" "$LINEAGE_KIND" <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path("docker/miles-overlay").resolve()))
import make_overlay_layer as mol

lock_path, base_override, lineage_override = sys.argv[1], sys.argv[2], sys.argv[3]
lock = json.loads(Path(lock_path).read_text()) if lock_path else {}
try:
    if base_override:
        pinned, repo, digest = mol.validate_base_image_ref(base_override)
    else:
        pinned, repo, digest = mol.resolve_base_image_from_lock(lock)
except mol.OverlayBuildError as exc:
    print(f"[miles-overlay] ERROR: {exc}", file=sys.stderr)
    sys.exit(1)

lineage = lineage_override or lock.get("lineage_kind") or "upstream_overlay"
if lineage not in mol.VALID_LINEAGE_KINDS:
    print(f"[miles-overlay] ERROR: invalid lineage_kind {lineage!r}", file=sys.stderr)
    sys.exit(1)
image = lock.get("image") or "yeto-miles-upstream"
miles_ref = (lock.get("upstream") or {}).get("miles_ref") or "custom"
print(json.dumps({
    "pinned": pinned,
    "repo": repo,
    "digest": digest,
    "lineage_kind": lineage,
    "image": image,
    "miles_ref": miles_ref,
}))
PY
)

read_field() {
  "$PYTHON" -c 'import json, sys; print(json.loads(sys.argv[1])[sys.argv[2]])' "$RESOLVED_JSON" "$1"
}

PINNED_BASE="$(read_field pinned)"
BASE_DIGEST="$(read_field digest)"
LINEAGE_KIND="$(read_field lineage_kind)"
LOCK_IMAGE="$(read_field image)"
LOCK_MILES_REF="$(read_field miles_ref)"

# 2. Enforce frozen customer lock discipline if lineage_kind == customer_frozen.
if [ "$LINEAGE_KIND" = "customer_frozen" ] && [ -n "$LOCK" ]; then
  "$PYTHON" docker/miles-overlay/customers/check_frozen.py --lock "$LOCK" >/dev/null
fi

# 3. Pre-lint patches before building wheels or layer tarballs.
if [ -n "$PATCHES_DIR" ] && [ -d "$PATCHES_DIR" ]; then
  "$PYTHON" docker/miles-overlay/patch_lint.py --target-dir "$PATCHES_DIR" --max-loc "$MAX_PATCH_LOC"
fi

OUT="${OUT:-$(mktemp -d /tmp/yeto-miles-overlay-XXXXXX)}"
mkdir -p "$OUT"

# 4. Layer 2: build or locate yeto-miles-plugins wheel (stdlib-only, --no-deps).
if [ -z "$PLUGINS_WHEEL" ]; then
  mkdir -p "$OUT/wheels"
  "$PYTHON" -m pip wheel --no-deps --no-build-isolation -q --wheel-dir "$OUT/wheels" "$PLUGINS_SRC"
  PLUGINS_WHEEL=$(ls "$OUT/wheels"/yeto_miles_plugins-*.whl | head -n 1)
  if [ -z "$PLUGINS_WHEEL" ] || [ ! -f "$PLUGINS_WHEEL" ]; then
    echo "[miles-overlay] ERROR: failed to build yeto-miles-plugins wheel from $PLUGINS_SRC" >&2
    exit 1
  fi
fi

if [ -z "$DEST_REPO" ]; then
  if [ "$PUSH" = 1 ]; then
    echo "[miles-overlay] ERROR: --dest-repo (or DEST_REPO) is required for --push" >&2
    exit 1
  fi
  DEST_REPO="$LOCK_IMAGE"
fi

if [ -z "$TAG" ]; then
  TAG="${LINEAGE_KIND}-${LOCK_MILES_REF}"
fi

# 5. Build overlay manifest and (unless --dry-run) atomic layer.tar.
LAYER_ARGS=(
  --base-image "$PINNED_BASE"
  --plugins-wheel "$PLUGINS_WHEEL"
  --lineage-kind "$LINEAGE_KIND"
  --image-name "$DEST_REPO"
  --tag "$TAG"
  --max-patch-loc "$MAX_PATCH_LOC"
  --mtime "$MTIME"
  --manifest-out "$OUT/overlay-manifest.json"
)
[ -n "$LOCK" ] && LAYER_ARGS+=(--lock "$LOCK")
[ -n "$PATCHES_DIR" ] && LAYER_ARGS+=(--patches-dir "$PATCHES_DIR")
[ -n "$PATCHES_TARGET" ] && LAYER_ARGS+=(--patches-target "$PATCHES_TARGET")
[ -n "$TARGET_SRC" ] && LAYER_ARGS+=(--target-src "$TARGET_SRC")
[ -n "$TARGET_REF" ] && LAYER_ARGS+=(--target-ref "$TARGET_REF")
[ -n "$TARGET_DEST" ] && LAYER_ARGS+=(--target-dest "$TARGET_DEST")
[ -n "$SITE_PACKAGES" ] && LAYER_ARGS+=(--site-packages "$SITE_PACKAGES")

if [ "$DRY_RUN" = 1 ]; then
  LAYER_ARGS+=(--dry-run)
else
  LAYER_ARGS+=(--out "$OUT/layer.tar")
fi

LAYER_RESULT=$("$PYTHON" docker/miles-overlay/make_overlay_layer.py "${LAYER_ARGS[@]}")
echo "$LAYER_RESULT" > "$OUT/layer-result.json"

# 6. Push via crane only when --push is requested and all checks succeeded.
PUSHED_DIGEST=""
FULL_TAG="${DEST_REPO}:${TAG}"
if [ "$PUSH" = 1 ]; then
  command -v "$CRANE" >/dev/null 2>&1 || {
    echo "[miles-overlay] ERROR: crane binary '$CRANE' not found in PATH" >&2
    exit 1
  }
  PLUGINS_VERSION=$("$PYTHON" -c 'import json, sys; print(json.load(open(sys.argv[1]))["plugins_version"])' "$OUT/overlay-manifest.json")
  PLUGINS_SHA=$("$PYTHON" -c 'import json, sys; print(json.load(open(sys.argv[1]))["plugins_sha256"])' "$OUT/overlay-manifest.json")
  "$CRANE" append --platform linux/amd64 -b "$PINNED_BASE" -f "$OUT/layer.tar" -t "$FULL_TAG" >/dev/null
  "$CRANE" mutate "$FULL_TAG" -t "$FULL_TAG" \
    --label "org.opencontainers.image.base.name=$PINNED_BASE" \
    --label "ai.yeto.overlay.schema=yeto.miles.overlay-manifest/v1" \
    --label "ai.yeto.overlay.lineage_kind=$LINEAGE_KIND" \
    --label "ai.yeto.plugins.version=$PLUGINS_VERSION" \
    --label "ai.yeto.plugins.sha256=$PLUGINS_SHA" >/dev/null
  PUSHED_DIGEST=$("$CRANE" digest "$FULL_TAG")
fi

# 7. Emit build-record.json.
"$PYTHON" - "$OUT/layer-result.json" "$OUT/build-record.json" "$FULL_TAG" "$PUSHED_DIGEST" "$DRY_RUN" "$PUSH" <<'PY'
import json, sys
from pathlib import Path

res = json.loads(Path(sys.argv[1]).read_text())
manifest = res["manifest"]
record = {
    "schema": manifest["schema"],
    "lineage_kind": manifest["lineage_kind"],
    "tag": sys.argv[3],
    "digest": sys.argv[4] or None,
    "dry_run": sys.argv[5] == "1",
    "pushed": sys.argv[6] == "1",
    "base_image": manifest["base_image"],
    "base_image_digest": manifest["base_image_digest"],
    "plugins_version": manifest["plugins_version"],
    "plugins_sha256": manifest["plugins_sha256"],
    "patches_total_loc": manifest["patches_total_loc"],
    "layer_tar": res.get("layer_tar"),
    "layer_tar_sha256": res.get("layer_tar_sha256"),
    "manifest_path": res.get("manifest_path"),
}
Path(sys.argv[2]).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
print(f"[miles-overlay] out={Path(sys.argv[2]).parent} dry_run={record['dry_run']} pushed={record['pushed']}")
PY
