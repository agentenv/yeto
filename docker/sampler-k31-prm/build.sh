#!/usr/bin/env bash
# Standalone crane-append overlay builder for yeto-sampler-k31-prm.
#
# Builds the yeto-sampler-k31-prm overlay image on top of SGLANG_SAMPLER_BASE_IMAGE_CUDA
# (lmsysorg/sglang@sha256:ba9957853ac72aa18c0eb6a043079a40762656befd17b04f8a1173670b894307)
# without touching the baseline SGLANG_SAMPLER_IMAGE_CUDA pin.
#
# Usage:
#   docker/sampler-k31-prm/build.sh --validate-lock
#   docker/sampler-k31-prm/build.sh --dry-run
#   docker/sampler-k31-prm/build.sh --push
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
LOCK_FILE="${REPO_ROOT}/docker/sampler-k31-prm/versions.lock.json"

MODE="dry-run"
for arg in "$@"; do
  case "$arg" in
    --validate-lock)
      MODE="validate-lock"
      ;;
    --dry-run)
      MODE="dry-run"
      ;;
    --push)
      MODE="push"
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      echo "Usage: $0 [--validate-lock|--dry-run|--push]" >&2
      exit 1
      ;;
  esac
done

validate_lock() {
  python3 - "${LOCK_FILE}" "${REPO_ROOT}" <<'PY'
import json
import sys
from pathlib import Path

lock_path = Path(sys.argv[1])
repo_root = Path(sys.argv[2])

if not lock_path.is_file():
    sys.exit(f"Lock file not found: {lock_path}")

with open(lock_path, "r", encoding="utf-8") as f:
    lock = json.load(f)

assert lock.get("image") == "yeto-sampler-k31-prm", f"Invalid image name: {lock.get('image')}"
assert lock.get("device_family") == "cuda", f"Invalid device_family: {lock.get('device_family')}"

base = lock.get("base_image", {})
expected_digest = "sha256:ba9957853ac72aa18c0eb6a043079a40762656befd17b04f8a1173670b894307"
actual_digest = base.get("manifest_digest")
assert actual_digest == expected_digest, (
    f"Base manifest digest mismatch: expected {expected_digest}, got {actual_digest}"
)

overlay = lock.get("overlay", {})
overlay_files = overlay.get("files", [])
assert overlay_files, "No overlay files declared in lock"

for rel_path in overlay_files:
    full_path = repo_root / rel_path
    assert full_path.is_file(), f"Declared overlay file missing on disk: {full_path}"

print(f"[validate-lock] OK: {lock_path} verified against base {expected_digest}")
PY
}

if [ "$MODE" = "validate-lock" ]; then
  validate_lock
  exit 0
fi

validate_lock

OUT_PROVIDED="${OUT:+1}"
OUT="${OUT:-$(mktemp -d /tmp/img-sampler-prm-XXXXXX)}"
cleanup_out() {
  if [ -z "${OUT_PROVIDED}" ] && [ -d "${OUT}" ]; then
    rm -rf "${OUT}"
  fi
}
trap cleanup_out EXIT

mkdir -p "$OUT/layer_root/opt/yeto/src"
mkdir -p "$OUT/layer_root/opt/yeto/image"

# Copy declared PRM runtime files into overlay (excludes __pycache__ and undeclared artifacts)
python3 - "${LOCK_FILE}" "${REPO_ROOT}" "$OUT/layer_root/opt/yeto/src" <<'PY'
import json
import shutil
import sys
from pathlib import Path

lock = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
repo_root = Path(sys.argv[2])
dst_root = Path(sys.argv[3])
for rel_path in lock["overlay"]["files"]:
    src = repo_root / rel_path
    dst = dst_root / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
PY
cp "${LOCK_FILE}" "$OUT/layer_root/opt/yeto/image/versions.lock.json"

# Package overlay layer tarball
LAYER_TAR="$OUT/layer.tar"
tar -C "$OUT/layer_root" -cf "$LAYER_TAR" opt

LAYER_SHA=$(python3 -c '
import hashlib, sys
hasher = hashlib.sha256()
with open(sys.argv[1], "rb") as f:
    while chunk := f.read(65536):
        hasher.update(chunk)
print(hasher.hexdigest())
' "$LAYER_TAR")

echo "Generated overlay layer: $LAYER_TAR (sha256: $LAYER_SHA)"

if [ "$MODE" = "dry-run" ]; then
  echo "[dry-run] Build completed successfully without pushing."
  exit 0
fi

# Push mode with crane
CRANE="${CRANE:-crane}"
DEST_REPO="${DEST_REPO:-yeto-sampler-k31-prm}"
BASE="docker.io/lmsysorg/sglang@sha256:ba9957853ac72aa18c0eb6a043079a40762656befd17b04f8a1173670b894307"
TAG="${DEST_REPO}:k31-prm-v6-${LAYER_SHA:0:8}"

echo "Appending overlay layer to $BASE and pushing to $TAG..."
"$CRANE" append --platform linux/amd64 -b "$BASE" -f "$LAYER_TAR" -t "$TAG"
echo "Successfully pushed $TAG"
