#!/usr/bin/env bash
# Build a local image with the same overlay the public digest gets at startup.
# docker/miles-dsv41/build.sh [--check]  (--check validates inputs offline)
set -euo pipefail
cd "$(dirname "$0")/../.."
lock=docker/miles-dsv41/versions.lock.json

python3 - "$lock" <<'PY'
import json
import sys
from pathlib import Path

from yeto.rl.adapters.miles import pins
from yeto.rl.adapters.miles.models.deepseek_v41 import overlays

lock = json.loads(Path(sys.argv[1]).read_text())
base = lock["base_image"]
ref = base["name"].rsplit(":", 1)[0] + "@" + base["index_digest"]
if ("docker:" + ref != pins.MILES_DSV41_BASE_IMAGE
        or lock["commits"]["miles"] != pins.MILES_DSV41_UPSTREAM_COMMIT
        or lock["commits"]["sglang"] != pins.SGLANG_DSV41_COMMIT
        or lock["overlay_tree"] != overlays.DSV41_OVERLAY_TREE
        or lock["overlay_sha256"] != {p.filename: p.sha256 for p in overlays.DSV41_OVERLAY_PATCHES}):
    sys.exit("DeepSeek-V4.1 image lock does not match the adapter pins")
overlays.verify_patch_bundle()
PY
if [[ ${1:-} == --check ]]; then exit 0; fi
if (( $# )); then echo "usage: $0 [--check]" >&2; exit 2; fi

lock_value() {
    python3 -c 'import json, sys
value = json.load(open(sys.argv[1]))
for key in sys.argv[2].split("."):
    value = value[key]
print(value)' "$lock" "$1"
}
base=$(lock_value base_image.name)
miles=$(lock_value commits.miles)
sglang=$(lock_value commits.sglang)
tag="${DEST_REPO:-$(lock_value image)}:dsv41-${miles:0:7}-${sglang:0:7}"

# Only send the verifier, its import dependencies and the pinned patches.
tar -cf - docker/miles-dsv41/Dockerfile "$lock" \
    yeto/{__init__,rl/{__init__,image_registry,engine/{__init__,loop_runner},adapters/__init__}}.py \
    yeto/rl/adapters/miles/{__init__,pins,models/{__init__,deepseek_v41/{__init__,overlays}}}.py \
    yeto/rl/adapters/miles/overlays/dsv41/*.patch |
    docker build --platform "$(lock_value base_image.platform)" \
        --build-arg "BASE_IMAGE=${base%:*}@$(lock_value base_image.index_digest)" \
        --build-arg "MILES_COMMIT=$miles" --build-arg "SGLANG_COMMIT=$sglang" \
        --tag "$tag" --file docker/miles-dsv41/Dockerfile -
