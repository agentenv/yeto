#!/usr/bin/env bash
# Start the yeto engine agent on an engine node of a session host: it runs and
# watches the node's vLLM server, fetches releases into the node's cache and loads
# them when the host says so (python -m yeto.rl.engine.engine_agent_entry).
#
#   scripts/sampler_node/run_engine_agent.sh --spec SPEC.json [--yeto-dir DIR] [--python PY]
#       [--r2-env-file FILE] [--log FILE] [--foreground] [--pip-install] [-- EXTRA ARGS...]
#
#   --spec         the agent spec JSON: engine section, release store, start weights,
#                  engine_agent {engine_id, port, secret.path}. The agent binds
#                  127.0.0.1 only; the node's reverse tunnel brings it to the host.
#   --yeto-dir     the yeto checkout (default: this script's repository)
#   --python       interpreter with yeto's dependencies (default: $YETO_DIR/.venv/bin/python
#                  when it exists, else python3)
#   --r2-env-file  object store credentials exported into the agent's environment
#                  (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_ENDPOINT_URL, AWS_REGION,
#                  R2_BUCKET); mode 0600 required; the values are never printed
#   --pip-install  install the Python packages the agent needs and the interpreter
#                  lacks (safetensors, boto3, httpx) before starting; default: refuse to start
#
# The agent's secret file (engine_agent.secret.path) must be mode 0600 too. The
# store credentials reach the agent only: they are blanked in the vLLM server's
# environment.
# Security: vLLM's dev-mode routes (/collective_rpc, /pause, /resume) have no
# authentication. The node's tunnel must never make the vLLM or agent port
# reachable from the sandboxes; only the session host's control process.
# Detached by default (nohup, pid in $LOG.pid); the launcher waits
# $YETO_ENGINE_AGENT_START_CHECK_S (3) seconds and fails with the agent's exit code
# (and the log's tail) when it died. Exit codes: 0 stopped, 1 the agent went fatal
# (the engine failed repeatedly: replace the node), 2 spec refused, 64 unknown
# arguments (the launcher's own or the agent's).
# YETO_ENGINE_AGENT_DEBUG=1 in the environment serves /agent/debug/kill-engine.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SPEC=""; YETO_DIR=$(cd "$HERE/../.." && pwd); PY=""; R2_ENV_FILE=""; LOG=""; DETACH=1; PIP_INSTALL=0
REQUIRED_MODULES="safetensors boto3 httpx"  # release files, the store client, the engine's HTTP calls
while [ $# -gt 0 ]; do
  case "$1" in
    --spec) SPEC=$2; shift 2;;
    --yeto-dir) YETO_DIR=$2; shift 2;;
    --python) PY=$2; shift 2;;
    --r2-env-file) R2_ENV_FILE=$2; shift 2;;
    --log) LOG=$2; shift 2;;
    --foreground) DETACH=0; shift;;
    --pip-install) PIP_INSTALL=1; shift;;
    --) shift; break;;
    -h|--help) sed -n '2,32p' "$0"; exit 0;;
    *) echo "unknown option $1" >&2; exit 64;;
  esac
done
[ -n "$SPEC" ] || { echo "usage: $0 --spec SPEC.json [...]" >&2; exit 64; }
[ -f "$SPEC" ] || { echo "spec $SPEC does not exist" >&2; exit 66; }
[ -d "$YETO_DIR/yeto" ] || { echo "$YETO_DIR is not a yeto checkout" >&2; exit 66; }
if [ -z "$PY" ]; then
  if [ -x "$YETO_DIR/.venv/bin/python" ]; then PY="$YETO_DIR/.venv/bin/python"; else PY=python3; fi
fi
file_mode() { stat -c %a "$1" 2>/dev/null || stat -f %Lp "$1"; }
if [ -n "$R2_ENV_FILE" ]; then
  [ -f "$R2_ENV_FILE" ] || { echo "$R2_ENV_FILE does not exist" >&2; exit 66; }
  mode=$(file_mode "$R2_ENV_FILE")
  [ "$mode" = 600 ] || { echo "$R2_ENV_FILE must be mode 600 (is $mode)" >&2; exit 77; }
  set -a
  # shellcheck disable=SC1090
  . "$R2_ENV_FILE"
  set +a
fi
export PYTHONPATH="$YETO_DIR${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
SECRET_FILE=$("$PY" - "$SPEC" <<'PY'
import json, os, sys
section = json.load(open(sys.argv[1])).get("engine_agent") or {}
print(os.path.expanduser(str((section.get("secret") or {}).get("path") or "")))
PY
)
[ -n "$SECRET_FILE" ] || { echo "$SPEC has no engine_agent.secret.path" >&2; exit 66; }
[ -f "$SECRET_FILE" ] || { echo "the agent secret file $SECRET_FILE does not exist" >&2; exit 66; }
mode=$(file_mode "$SECRET_FILE")
[ "$mode" = 600 ] || { echo "$SECRET_FILE must be mode 600 (is $mode)" >&2; exit 77; }
missing=$("$PY" - $REQUIRED_MODULES <<'PY'
import importlib.util, sys
print(" ".join(m for m in sys.argv[1:] if importlib.util.find_spec(m) is None))
PY
)
if [ -n "$missing" ]; then
  if [ "$PIP_INSTALL" = 1 ]; then
    echo "installing into $PY: $missing"
    # shellcheck disable=SC2086
    "$PY" -m pip install -q $missing
  else
    echo "$PY lacks: $missing (pass --pip-install, or install them into the interpreter)" >&2; exit 69
  fi
fi
"$PY" -c 'import yeto.rl.engine.engine_agent_entry' || { echo "$PY cannot import yeto from $YETO_DIR" >&2; exit 69; }
cmd=("$PY" -m yeto.rl.engine.engine_agent_entry --spec "$SPEC" "$@")
if [ "$DETACH" = 1 ]; then
  LOG=${LOG:-$(dirname "$SPEC")/engine-agent.log}
  nohup "${cmd[@]}" >> "$LOG" 2>&1 &
  pid=$!
  echo "$pid" > "$LOG.pid"
  sleep "${YETO_ENGINE_AGENT_START_CHECK_S:-3}"
  if ! kill -0 "$pid" 2>/dev/null; then
    code=0
    wait "$pid" || code=$?
    [ "$code" != 0 ] || code=1
    rm -f "$LOG.pid"
    echo "the engine agent exited during its start (code $code); the end of $LOG:" >&2
    tail -n 20 "$LOG" >&2
    exit "$code"
  fi
  echo "started engine agent (pid $pid), spec $SPEC, log $LOG"
else
  exec "${cmd[@]}"
fi
