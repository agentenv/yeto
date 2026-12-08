#!/usr/bin/env bash
# Start the yeto session host on its sandbox host: the engine sampler in host mode
# (records gateway, Harbor trials, sandboxes, leases and buffer writes), generating
# on the engines of session_host.engines (engine agents behind reverse tunnels).
#
#   scripts/session_host/run_session_host.sh --spec SPEC.json [--run-prefix P] [--tunnel-user U]
#       [--run-dir DIR] [--yeto-dir DIR] [--python PY] [--r2-env-file FILE] [--env-file FILE]
#       [--log FILE] [--foreground] [--pip-install] [-- EXTRA ARGS...]
#
#   --spec         the FULL sampler spec, as the launcher holds it (with agentic.setup and
#                  session_host): checked here (python -m yeto.rl.engine.session_host_launch
#                  check) before anything starts; the host process runs the checked copy
#                  (agentic.setup removed, __RUN_PREFIX__ replaced) written to the run dir
#   --run-prefix   replaces __RUN_PREFIX__ in the spec (the pool config's run_prefix)
#   --tunnel-user  the engine pool's engine_tunnel.user (a dedicated user whose key allows
#                  the engine forwards only): its sshd GatewayPorts is read with
#                  sudo -n sshd -T -C; unread, the host checks its listeners at run time
#   --run-dir      where the checked spec, the log and the pid file go
#                  (default: the spec's directory)
#   --yeto-dir     the yeto checkout (default: this script's repository)
#   --python       interpreter with yeto's and Harbor's dependencies (default:
#                  $YETO_DIR/.venv/bin/python when it exists, else python3)
#   --r2-env-file  object store credentials exported into the host's environment
#                  (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_ENDPOINT_URL, AWS_REGION,
#                  R2_BUCKET); no group or other permission bits (0600, 0400); the values
#                  are never printed
#   --env-file     further variables of the host process (HARBOR_*, the records proxy's
#                  secret file, the agent secret variable of session_host.engines.agent_secret
#                  {"env"}); as --r2-env-file
#                  Both files are read as KEY=VALUE lines (an optional "export ", one pair
#                  of surrounding quotes taken off; "#" comments), never run by the shell.
#   --pip-install  install the Python packages the host needs and the interpreter lacks
#                  (safetensors, boto3, httpx) before starting; default: refuse to start
#
# The start check refuses a spot reclaim marker in the environment, a missing docker
# socket / tokenizer / agent secret, and an sshd with GatewayPorts yes: the engine
# nodes forward vLLM (dev-mode routes without authentication) and their agents to
# 127.0.0.1 of this host, which no sandbox may reach.
# Detached by default (nohup, pid in $LOG.pid); the launcher waits
# $YETO_SESSION_HOST_START_CHECK_S (5) seconds and fails with the host's exit code
# (and the log's tail) when it died. Exit codes: 0 started (detached) or stopped,
# 2 spec refused (by the start check or the sampler), 64 unknown arguments or an
# option without its value, 66 a file is missing, 69 the interpreter lacks a module,
# 77 a credentials file has group or other permission bits; in the foreground the
# sampler's own codes (75: a reclaim exit).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SPEC=""; RUN_PREFIX=""; TUNNEL_USER=""; RUN_DIR=""; YETO_DIR=$(cd "$HERE/../.." && pwd); PY=""; R2_ENV_FILE=""
ENV_FILE=""; LOG=""; DETACH=1; PIP_INSTALL=0
REQUIRED_MODULES="safetensors boto3 httpx"  # the release store, the store client, the engines' HTTP calls
value() { [ $# -ge 2 ] || { echo "$1 needs a value" >&2; exit 64; }; }
while [ $# -gt 0 ]; do
  case "$1" in
    --spec) value "$@"; SPEC=$2; shift 2;;
    --run-prefix) value "$@"; RUN_PREFIX=$2; shift 2;;
    --tunnel-user) value "$@"; TUNNEL_USER=$2; shift 2;;
    --run-dir) value "$@"; RUN_DIR=$2; shift 2;;
    --yeto-dir) value "$@"; YETO_DIR=$2; shift 2;;
    --python) value "$@"; PY=$2; shift 2;;
    --r2-env-file) value "$@"; R2_ENV_FILE=$2; shift 2;;
    --env-file) value "$@"; ENV_FILE=$2; shift 2;;
    --log) value "$@"; LOG=$2; shift 2;;
    --foreground) DETACH=0; shift;;
    --pip-install) PIP_INSTALL=1; shift;;
    --) shift; break;;
    -h|--help) sed -n '2,45p' "$0"; exit 0;;
    *) echo "unknown option $1" >&2; exit 64;;
  esac
done
[ -n "$SPEC" ] || { echo "usage: $0 --spec SPEC.json [...]" >&2; exit 64; }
[ -f "$SPEC" ] || { echo "spec $SPEC does not exist" >&2; exit 66; }
[ -d "$YETO_DIR/yeto" ] || { echo "$YETO_DIR is not a yeto checkout" >&2; exit 66; }
if [ -z "$PY" ]; then
  if [ -x "$YETO_DIR/.venv/bin/python" ]; then PY="$YETO_DIR/.venv/bin/python"; else PY=python3; fi
fi
RUN_DIR=${RUN_DIR:-$(cd "$(dirname "$SPEC")" && pwd)}
mkdir -p "$RUN_DIR"
file_mode() { stat -c %a "$1" 2>/dev/null || stat -f %Lp "$1"; }
# KEY=VALUE lines, never run: an optional "export ", one pair of surrounding quotes off
load_env_file() {
  local line key val n=0
  while IFS= read -r line || [ -n "$line" ]; do
    n=$((n + 1))
    line=${line#"${line%%[![:space:]]*}"}
    case "$line" in ''|'#'*) continue;; esac
    line=${line#export }
    key=${line%%=*}
    if [ "$key" = "$line" ] || ! [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]]; then
      echo "$1: line $n is not KEY=VALUE; ignored" >&2; continue
    fi
    val=${line#*=}
    if [ ${#val} -ge 2 ] && { [[ "$val" == \"*\" ]] || [[ "$val" == \'*\' ]]; }; then
      val=${val:1:${#val}-2}
    fi
    export "$key=$val"
  done < "$1"
}
for f in "$R2_ENV_FILE" "$ENV_FILE"; do
  [ -n "$f" ] || continue
  [ -f "$f" ] || { echo "$f does not exist" >&2; exit 66; }
  mode=$(file_mode "$f")
  if (( 8#$mode & 8#077 )); then
    echo "$f must have no group or other permission bits (is $mode; chmod 600 or 400)" >&2; exit 77
  fi
  load_env_file "$f"
done
export PYTHONPATH="$YETO_DIR${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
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
"$PY" -c 'import yeto.rl.engine.engine_sampler, yeto.rl.engine.session_host_launch' \
  || { echo "$PY cannot import yeto from $YETO_DIR" >&2; exit 69; }
RUN_SPEC="$RUN_DIR/session-host.spec.json"
check=("$PY" -m yeto.rl.engine.session_host_launch check --spec "$SPEC" --out "$RUN_SPEC")
[ -z "$RUN_PREFIX" ] || check+=(--run-prefix "$RUN_PREFIX")
[ -z "$TUNNEL_USER" ] || check+=(--tunnel-user "$TUNNEL_USER")
code=0
"${check[@]}" || code=$?
if [ "$code" != 0 ]; then
  echo "the session host's start check refused $SPEC (code $code)" >&2
  exit "$code"
fi
cmd=("$PY" -m yeto.rl.engine.engine_sampler --spec "$RUN_SPEC" "$@")
if [ "$DETACH" = 1 ]; then
  LOG=${LOG:-$RUN_DIR/session-host.log}
  if [ -f "$LOG.pid" ] && kill -0 "$(cat "$LOG.pid")" 2>/dev/null; then
    echo "a session host already runs with log $LOG (pid $(cat "$LOG.pid")); stop it first" >&2; exit 1
  fi
  nohup "${cmd[@]}" >> "$LOG" 2>&1 &
  pid=$!
  echo "$pid" > "$LOG.pid"
  sleep "${YETO_SESSION_HOST_START_CHECK_S:-5}"
  if ! kill -0 "$pid" 2>/dev/null; then
    code=0
    wait "$pid" || code=$?
    [ "$code" != 0 ] || code=1
    rm -f "$LOG.pid"
    echo "the session host exited during its start (code $code); the end of $LOG:" >&2
    tail -n 20 "$LOG" >&2
    exit "$code"
  fi
  echo "started session host (pid $pid), spec $RUN_SPEC, log $LOG"
else
  exec "${cmd[@]}"
fi
