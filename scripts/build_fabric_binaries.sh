#!/usr/bin/env bash
# Cross-compile static musl binaries of `yeto-fabric` for Linux x86_64 and aarch64
# and emit a verified SHA256SUMS manifest.
#
# Usage:
#   scripts/build_fabric_binaries.sh [--out-dir DIR] [--version VER]
#       [--targets "x86_64-unknown-linux-musl aarch64-unknown-linux-musl"]
#       [--native] [--dry-run]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MANIFEST_PATH="${REPO_ROOT}/syncer/Cargo.toml"

OUT_DIR="${REPO_ROOT}/dist/yeto-fabric"
VERSION="0.1.0"
TARGETS="x86_64-unknown-linux-musl aarch64-unknown-linux-musl"
NATIVE_ONLY=0
DRY_RUN=0
BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"

usage() {
  cat <<'EOF'
Usage: scripts/build_fabric_binaries.sh [OPTIONS]

Build static release binaries of `yeto-fabric` and generate SHA256SUMS.

Options:
  --out-dir DIR     Output directory root (default: <repo>/dist/yeto-fabric)
  --version VER     Artifact version directory name (default: 0.1.0)
  --targets LIST    Space-separated Rust target triples
                    (default: "x86_64-unknown-linux-musl aarch64-unknown-linux-musl")
  --native          Build only for the current host target (smoke test mode)
  --dry-run         Print planned build commands without invoking cargo
  -h, --help        Show this help message
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --version)
      VERSION="$2"
      shift 2
      ;;
    --targets)
      TARGETS="$2"
      shift 2
      ;;
    --native)
      NATIVE_ONLY=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [ ! -f "${MANIFEST_PATH}" ]; then
  echo "ERROR: Cargo manifest not found at ${MANIFEST_PATH}" >&2
  exit 1
fi

sha256_file() {
  local file="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "${file}" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "${file}" | awk '{print $1}'
  else
    echo "ERROR: neither sha256sum nor shasum is installed" >&2
    exit 1
  fi
}

detect_host_triple() {
  if command -v rustc >/dev/null 2>&1; then
    rustc -vV | awk '/^host:/ {print $2}'
  else
    echo "unknown-host"
  fi
}

select_cargo_builder() {
  local target="$1"
  local host="$2"
  if [ "${target}" = "${host}" ]; then
    echo "cargo"
  elif command -v cargo-zigbuild >/dev/null 2>&1; then
    echo "cargo zigbuild"
  elif command -v cross >/dev/null 2>&1; then
    echo "cross"
  else
    echo "cargo"
  fi
}

HOST_TRIPLE="$(detect_host_triple)"
if [ "${NATIVE_ONLY}" -eq 1 ]; then
  TARGETS="${HOST_TRIPLE}"
fi

VERSION_DIR="${OUT_DIR}/${VERSION}"
SUMS_FILE="${VERSION_DIR}/SHA256SUMS"

if [ "${DRY_RUN}" -eq 0 ]; then
  mkdir -p "${VERSION_DIR}"
  : > "${SUMS_FILE}"
fi

for target in ${TARGETS}; do
  builder="$(select_cargo_builder "${target}" "${HOST_TRIPLE}")"
  dest_dir="${VERSION_DIR}/${target}"
  dest_bin="${dest_dir}/yeto-fabric"
  src_bin="${REPO_ROOT}/syncer/target/${target}/release/yeto-fabric"

  if [ "${target}" = "${HOST_TRIPLE}" ] && [ "${NATIVE_ONLY}" -eq 1 ]; then
    cmd=(env "CARGO_BUILD_JOBS=${BUILD_JOBS}" cargo build --release --manifest-path "${MANIFEST_PATH}" -p yeto-fabric --bin yeto-fabric --locked)
    src_bin="${REPO_ROOT}/syncer/target/release/yeto-fabric"
  else
    # shellcheck disable=SC2206
    builder_parts=(${builder})
    cmd=(env "CARGO_BUILD_JOBS=${BUILD_JOBS}" "${builder_parts[@]}" build --release --manifest-path "${MANIFEST_PATH}" -p yeto-fabric --bin yeto-fabric --target "${target}" --locked)
  fi

  if [ "${DRY_RUN}" -eq 1 ]; then
    echo "[dry-run] target=${target} builder='${builder}' dest=${dest_bin}"
    echo "[dry-run]   ${cmd[*]}"
    continue
  fi

  echo "Building yeto-fabric for ${target} using '${builder}' (CARGO_BUILD_JOBS=${BUILD_JOBS})..."
  if [ "${builder}" = "cargo" ] && [ "${target}" != "${HOST_TRIPLE}" ]; then
    if command -v rustup >/dev/null 2>&1; then
      rustup target list --installed | grep -qx "${target}" || rustup target add "${target}"
    fi
  fi

  "${cmd[@]}"

  if [ ! -f "${src_bin}" ]; then
    echo "ERROR: expected compiled binary at ${src_bin}" >&2
    exit 1
  fi

  mkdir -p "${dest_dir}"
  cp "${src_bin}" "${dest_bin}"
  chmod 0755 "${dest_bin}"

  digest="$(sha256_file "${dest_bin}")"
  echo "${digest}  ${target}/yeto-fabric" >> "${SUMS_FILE}"
  echo "Packaged ${dest_bin} (sha256=${digest})"
done

if [ "${DRY_RUN}" -eq 1 ]; then
  echo "[dry-run] would write and verify ${SUMS_FILE}"
  exit 0
fi

# Verify generated SHA256SUMS manifest before reporting success.
echo "Verifying ${SUMS_FILE}..."
(
  cd "${VERSION_DIR}"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c SHA256SUMS
  else
    shasum -a 256 -c SHA256SUMS
  fi
)
echo "Done: ${VERSION_DIR}"
