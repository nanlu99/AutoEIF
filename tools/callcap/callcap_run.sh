#!/usr/bin/env bash
# callcap_run.sh -- run ONE command under an enforceable cap on upstream LLM inference requests.
#
#   CALLCAP_MAX=N [CALLCAP_PRESET=claude|codex|both] callcap_run.sh [--] COMMAND [ARGS...]
#
# What it does (see README.md for the full contract):
#   1. starts mitmdump on 127.0.0.1:<random port> with callcap_addon.py (a frozen read-only copy)
#      and a fresh per-run CA; proxy auth uses a random per-run secret (kept out of argv);
#   2. waits until the addon has written its START row to the ledger (otherwise NOT_RUN);
#   3. runs COMMAND inside `bwrap --unshare-net --unshare-pid`: the sandbox has only a private
#      loopback; a relay inside it forwards 127.0.0.1:<port> to a UNIX socket that a relay outside
#      connects to the proxy. A client that ignores the proxy env therefore cannot reach anything;
#   4. kills the command's process tree on the first cap refusal (CALLCAP_KILL_ON_EXHAUST=1);
#   5. stops the proxy, deletes the CA private key, verifies the hash chain, writes run-receipt.json.
#
# Environment (inputs):
#   CALLCAP_MAX              required, integer >= 0
#   CALLCAP_PRESET           claude | codex | both | none (default none: give the two lists below)
#   CALLCAP_ALLOW_HOSTS      comma list (overrides the preset; explicitly empty = refuse all hosts)
#   CALLCAP_INFERENCE_PATHS  "host=regex;host=regex" (overrides the preset)
#   CALLCAP_OTHER_PATHS      optional strict list of non-inference paths (others refused)
#   CALLCAP_OFFLINE=1        refuse every request locally (zero upstream traffic; for dry runs)
#   CALLCAP_RUN_DIR          default ./callcap-runs/<run-id>
#   CALLCAP_LEDGER           default <run-dir>/ledger.jsonl (point several runs at one file to share a budget)
#   CALLCAP_TIMEOUT          seconds (0 = none)
#   CALLCAP_KILL_ON_EXHAUST  1 (default) | 0
#   CALLCAP_CLEARENV=1       start the command with an empty env + PATH HOME USER LOGNAME LANG TERM TMPDIR
#                            + $CALLCAP_PASSENV names + the proxy/CA variables
#   CALLCAP_NETNS            1 (default). 0 requires CALLCAP_ALLOW_NO_NETNS=1 (receipt then says netns=false)
#   CALLCAP_RELAY            auto (default: socat if present, else python) | socat | python
#   CALLCAP_PROXYAUTH        1 (default) | 0
#   CALLCAP_BWRAP_FS         filesystem args for bwrap (default: --bind / / --dev-bind /dev /dev --proc /proc)
#   CALLCAP_MITM_EXTRA       extra mitmdump arguments (word-split), e.g. for tests:
#                            --set ssl_verify_upstream_trusted_ca=/path/mock-ca.pem
#   CALLCAP_HOME / CALLCAP_PYTHON / CALLCAP_MITMDUMP   tool location overrides (needed when the script is
#                            run from a copied location)
#
# Exit status: the command's own status, except
#   70  NOT_RUN -- setup failed before the command started (no request left the sandbox)
#   71  the ledger failed hash-chain verification after the run (counts cannot be trusted)
set -uo pipefail

SELF="${BASH_SOURCE[0]}"
CALLCAP_HOME="${CALLCAP_HOME:-$(cd "$(dirname "$SELF")" && pwd)}"
PY="${CALLCAP_PYTHON:-$CALLCAP_HOME/venv/bin/python}"
MITMDUMP="${CALLCAP_MITMDUMP:-$CALLCAP_HOME/venv/bin/mitmdump}"

MITM_PID="" RELAY_PID="" SOCKDIR="" SOCK="" CHILD="" RUN_DIR="" INTERRUPTED=0
WRAPPER_STATUS="RUN" EXIT_STATUS="" KILLED=0 TIMED_OUT=0 NETNS=0 BWRAP_VERSION="" RELAY=""
ADDON_SHA="" CA_SHA="" CA_KEY_DELETED=0 ARGV0_PATH="" ARGV0_SHA="" STARTED=""

say() { echo "callcap: $*" >&2; }

alive() {  # true while PID exists and is not a zombie
  local st
  st=$(sed 's/^.*) //' "/proc/$1/stat" 2>/dev/null | cut -d' ' -f1) || return 1
  [[ -n "$st" && "$st" != Z && "$st" != X ]]
}

listening() {  # true if 127.0.0.1:$1 is in LISTEN state in this network namespace
  local hex
  hex=$(printf '%04X' "$1")
  grep -qE "^ *[0-9]+: 0100007F:$hex 00000000:0000 0A" /proc/net/tcp 2>/dev/null
}

killtree() {  # signal the command's whole process group (bwrap --die-with-parent takes the sandbox down)
  [[ -n "$CHILD" ]] || return 0
  kill -s "$1" -- "-$CHILD" 2>/dev/null || kill -s "$1" "$CHILD" 2>/dev/null || true
}

stop_proxy() {
  if [[ -n "$RELAY_PID" ]]; then
    pkill -P "$RELAY_PID" 2>/dev/null || true
    kill "$RELAY_PID" 2>/dev/null || true
    wait "$RELAY_PID" 2>/dev/null || true
    RELAY_PID=""
  fi
  if [[ -n "$MITM_PID" ]]; then
    kill -INT "$MITM_PID" 2>/dev/null || true
    local i
    for i in $(seq 1 100); do alive "$MITM_PID" || break; sleep 0.1; done
    alive "$MITM_PID" && kill -KILL "$MITM_PID" 2>/dev/null
    wait "$MITM_PID" 2>/dev/null || true
    MITM_PID=""
  fi
  [[ -n "$SOCKDIR" ]] && rm -rf "$SOCKDIR"
  SOCKDIR=""
  if [[ -n "$RUN_DIR" && -d "$RUN_DIR/ca" ]]; then  # the CA private key and the proxy secret die with the run
    rm -f "$RUN_DIR/ca/mitmproxy-ca.pem" "$RUN_DIR/ca/mitmproxy-ca.p12" "$RUN_DIR/ca/config.yaml"
    [[ ! -e "$RUN_DIR/ca/mitmproxy-ca.pem" ]] && CA_KEY_DELETED=1
  fi
}

write_receipt() {
  [[ -n "$RUN_DIR" && -e "${CALLCAP_LEDGER:-/nonexistent}" ]] || return 1
  CALLCAP_R_ARGV_FILE="$RUN_DIR/argv.bin" \
  CALLCAP_R_ENV_NAMES="$RUN_DIR/child/env.names" \
  CALLCAP_R_ENV_SHA256="$(cat "$RUN_DIR/child/env.sha256" 2>/dev/null)" \
  CALLCAP_R_STARTED="$STARTED" CALLCAP_R_ARGV0_PATH="$ARGV0_PATH" CALLCAP_R_ARGV0_SHA256="$ARGV0_SHA" \
  CALLCAP_R_NETNS="$NETNS" CALLCAP_R_BWRAP_VERSION="$BWRAP_VERSION" CALLCAP_R_RELAY="$RELAY" \
  CALLCAP_R_ADDON_SHA256="$ADDON_SHA" \
  CALLCAP_R_WRAPPER_SHA256="$(sha256sum "$SELF" 2>/dev/null | cut -d' ' -f1)" \
  CALLCAP_R_LISTEN="127.0.0.1:${PORT:-}" CALLCAP_R_CA_SHA256="$CA_SHA" CALLCAP_R_CA_KEY_DELETED="$CA_KEY_DELETED" \
  CALLCAP_R_KILLED="$KILLED" CALLCAP_R_TIMED_OUT="$TIMED_OUT" CALLCAP_R_EXIT_STATUS="$EXIT_STATUS" \
  CALLCAP_R_WRAPPER_STATUS="$WRAPPER_STATUS" \
    "$PY" "$RUN_DIR/callcap_addon.py" receipt --out "$RUN_DIR/run-receipt.json"
}

notrun() {
  WRAPPER_STATUS="NOT_RUN: $*"
  say "NOT_RUN: $*"
  killtree KILL
  stop_proxy
  write_receipt >/dev/null 2>&1 && say "receipt: $RUN_DIR/run-receipt.json"
  exit 70
}

on_signal() { INTERRUPTED=1; killtree KILL; }
trap on_signal INT TERM HUP
trap 'killtree KILL; stop_proxy' EXIT

# ------------------------------------------------------------------ arguments / policy
[[ "${1:-}" == "--" ]] && shift
if [[ $# -lt 1 ]]; then
  sed -n '2,40p' "$SELF" >&2
  exit 2
fi
[[ "${CALLCAP_MAX:-}" =~ ^[0-9]+$ ]] || notrun "CALLCAP_MAX must be a non-negative integer (got '${CALLCAP_MAX:-}')"
[[ -x "$PY" && -x "$MITMDUMP" ]] || notrun "python/mitmdump not found under $CALLCAP_HOME/venv (set CALLCAP_HOME)"
[[ -r "$CALLCAP_HOME/callcap_addon.py" ]] || notrun "callcap_addon.py not found in $CALLCAP_HOME"

H_CLAUDE="api.anthropic.com,console.anthropic.com,platform.claude.com"
P_CLAUDE='api.anthropic.com=^/v1/messages(\?|$)'
H_CODEX="chatgpt.com,auth.openai.com,api.openai.com"
P_CODEX='chatgpt.com=^/backend-api/codex/responses;api.openai.com=^/v1/(responses|chat/completions)'
case "${CALLCAP_PRESET:-none}" in
  claude) P_HOSTS="$H_CLAUDE" P_PATHS="$P_CLAUDE" ;;
  codex)  P_HOSTS="$H_CODEX"  P_PATHS="$P_CODEX" ;;
  both)   P_HOSTS="$H_CLAUDE,$H_CODEX" P_PATHS="$P_CLAUDE;$P_CODEX" ;;
  none)   P_HOSTS="" P_PATHS="" ;;
  *) notrun "unknown CALLCAP_PRESET '${CALLCAP_PRESET}'" ;;
esac
export CALLCAP_ALLOW_HOSTS="${CALLCAP_ALLOW_HOSTS-$P_HOSTS}"
export CALLCAP_INFERENCE_PATHS="${CALLCAP_INFERENCE_PATHS-$P_PATHS}"
export CALLCAP_MAX CALLCAP_PRESET="${CALLCAP_PRESET:-none}"
export CALLCAP_KILL_ON_EXHAUST="${CALLCAP_KILL_ON_EXHAUST:-1}" CALLCAP_PROXYAUTH="${CALLCAP_PROXYAUTH:-1}"
export CALLCAP_CLEARENV="${CALLCAP_CLEARENV:-0}"

# ------------------------------------------------------------------ run directory
umask 077
STARTED="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
RUN_ID="${CALLCAP_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)-$$-$(od -An -N4 -tx1 /dev/urandom | tr -d ' \n')}"
RUN_DIR="${CALLCAP_RUN_DIR:-$PWD/callcap-runs/$RUN_ID}"
mkdir -p "$RUN_DIR/ca" "$RUN_DIR/child" || { RUN_DIR=""; notrun "cannot create run dir"; }
RUN_DIR="$(cd "$RUN_DIR" && pwd)"
export CALLCAP_RUN_ID="$RUN_ID"
export CALLCAP_LEDGER="${CALLCAP_LEDGER:-$RUN_DIR/ledger.jsonl}"
export CALLCAP_EXHAUST_MARKER="$RUN_DIR/EXHAUSTED"
rm -f "$CALLCAP_EXHAUST_MARKER" "$RUN_DIR/child/started"
printf '%s\0' "$@" > "$RUN_DIR/argv.bin"
cp "$CALLCAP_HOME/callcap_addon.py" "$RUN_DIR/callcap_addon.py" && chmod 0400 "$RUN_DIR/callcap_addon.py" \
  || notrun "cannot freeze addon copy"
ADDON_SHA="$(sha256sum "$RUN_DIR/callcap_addon.py" | cut -d' ' -f1)"
if ARGV0_PATH="$(command -v -- "$1" 2>/dev/null)" && [[ -f "$ARGV0_PATH" ]]; then
  ARGV0_PATH="$(readlink -f "$ARGV0_PATH")"
  ARGV0_SHA="$(sha256sum "$ARGV0_PATH" | cut -d' ' -f1)"
else
  ARGV0_PATH=""
fi

# ------------------------------------------------------------------ isolation availability
if [[ "${CALLCAP_NETNS:-1}" == 1 ]]; then
  if command -v bwrap >/dev/null 2>&1 \
     && bwrap --ro-bind / / --dev /dev --proc /proc --unshare-net --unshare-pid --die-with-parent -- /bin/true >/dev/null 2>&1; then
    NETNS=1
    BWRAP_VERSION="$(bwrap --version 2>/dev/null)"
  elif [[ "${CALLCAP_ALLOW_NO_NETNS:-0}" == 1 ]]; then
    say "WARNING: bwrap --unshare-net unavailable; running WITHOUT fail-closed isolation (receipt: netns=false)"
  else
    notrun "bwrap --unshare-net is unavailable on $(hostname); set CALLCAP_ALLOW_NO_NETNS=1 to run without fail-closed isolation"
  fi
elif [[ "${CALLCAP_ALLOW_NO_NETNS:-0}" != 1 ]]; then
  notrun "CALLCAP_NETNS=0 requires CALLCAP_ALLOW_NO_NETNS=1"
fi
RELAY="${CALLCAP_RELAY:-auto}"
if [[ "$NETNS" == 1 ]]; then
  if [[ "$RELAY" == auto ]]; then
    if command -v socat >/dev/null 2>&1; then RELAY=socat; else RELAY=python; fi
  fi
  [[ "$RELAY" == socat || "$RELAY" == python ]] || notrun "CALLCAP_RELAY must be socat|python|auto"
  [[ "$RELAY" != socat ]] || command -v socat >/dev/null 2>&1 || notrun "socat not found"
  [[ "$RELAY" == socat ]] && RELAY="socat $(socat -V 2>/dev/null | sed -n 's/^socat version \([^ ]*\).*/\1/p')"
else
  RELAY="none"
fi

# ------------------------------------------------------------------ proxy
read -r PORT SECRET < <("$PY" -S -c 'import socket,secrets;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1],secrets.token_hex(16))')
[[ "$PORT" =~ ^[0-9]+$ && -n "$SECRET" ]] || notrun "could not pick a port"
if [[ "$CALLCAP_PROXYAUTH" == 1 ]]; then
  printf 'proxyauth: "callcap:%s"\n' "$SECRET" > "$RUN_DIR/ca/config.yaml"  # config file, not argv (ps-visible)
  PROXY_URL="http://callcap:$SECRET@127.0.0.1:$PORT"
else
  PROXY_URL="http://127.0.0.1:$PORT"
fi
read -r -a MITM_EXTRA <<< "${CALLCAP_MITM_EXTRA:-}"
PYTHONDONTWRITEBYTECODE=1 setsid "$MITMDUMP" --listen-host 127.0.0.1 --listen-port "$PORT" \
  --set confdir="$RUN_DIR/ca" --set connection_strategy=lazy --set onboarding=false \
  --set termlog_verbosity=info --set flow_detail=0 \
  -s "$RUN_DIR/callcap_addon.py" ${MITM_EXTRA[@]+"${MITM_EXTRA[@]}"} \
  >"$RUN_DIR/mitmdump.log" 2>&1 </dev/null &
MITM_PID=$!
CA_DIR_CERT="$RUN_DIR/ca/mitmproxy-ca-cert.pem"
ready=0
for _ in $(seq 1 300); do
  alive "$MITM_PID" || break
  if [[ -s "$CA_DIR_CERT" ]] && listening "$PORT" \
     && grep -F "\"run\":\"$RUN_ID\"" "$CALLCAP_LEDGER" 2>/dev/null | grep -qF '"type":"START"'; then
    ready=1; break
  fi
  sleep 0.1
done
[[ "$ready" == 1 ]] || notrun "proxy/addon did not start (no START row for $RUN_ID; see $RUN_DIR/mitmdump.log)"
CA="$RUN_DIR/ca-cert.pem"
cp "$CA_DIR_CERT" "$CA" && chmod 0444 "$CA"
CA_SHA="$(sha256sum "$CA" | cut -d' ' -f1)"

if [[ "$NETNS" == 1 ]]; then
  SOCKDIR="$(mktemp -d /tmp/callcap.XXXXXX)" || notrun "mktemp failed"
  SOCK="$SOCKDIR/p.sock"
  if [[ "$RELAY" == socat* ]]; then
    socat UNIX-LISTEN:"$SOCK",fork,mode=600,unlink-early TCP:127.0.0.1:"$PORT" >"$RUN_DIR/relay.log" 2>&1 </dev/null &
  else
    "$PY" "$CALLCAP_HOME/callcap_relay.py" unix2tcp "$SOCK" 127.0.0.1 "$PORT" >"$RUN_DIR/relay.log" 2>&1 </dev/null &
  fi
  RELAY_PID=$!
  for _ in $(seq 1 100); do [[ -S "$SOCK" ]] && break; sleep 0.05; done
  [[ -S "$SOCK" ]] || notrun "outer relay did not start (see $RUN_DIR/relay.log)"
fi

# ------------------------------------------------------------------ child environment
ENVF="$RUN_DIR/child.env"
{
  for kv in "HTTPS_PROXY=$PROXY_URL" "HTTP_PROXY=$PROXY_URL" "https_proxy=$PROXY_URL" "http_proxy=$PROXY_URL" \
            "NO_PROXY=" "no_proxy=" "NODE_USE_ENV_PROXY=1" \
            "NODE_EXTRA_CA_CERTS=$CA" "SSL_CERT_FILE=$CA" "REQUESTS_CA_BUNDLE=$CA" "CURL_CA_BUNDLE=$CA" \
            "CODEX_CA_CERTIFICATE=$CA"; do
    printf 'export %s=%q\n' "${kv%%=*}" "${kv#*=}"
  done
  echo 'unset ALL_PROXY all_proxy SSL_CERT_DIR'
  if [[ "$CALLCAP_CLEARENV" == 1 ]]; then
    for v in PATH HOME USER LOGNAME LANG TERM TMPDIR ${CALLCAP_PASSENV:-}; do
      [[ -n "${!v+x}" ]] && printf 'export %s=%q\n' "$v" "${!v}"
    done
  fi
} > "$ENVF"

# Runs inside the sandbox: source env, start the inner relay, record the env hash, exec the command.
INNER='envf=$1 sock=$2 port=$3 relay=$4 py=$5 home=$6 cdir=$7; shift 7
set -a; . "$envf"; set +a
for v in $(compgen -e | grep "^CALLCAP_"); do unset "$v"; done
if [[ -n "$sock" ]]; then
  if [[ "$relay" == socat* ]]; then
    socat TCP-LISTEN:"$port",bind=127.0.0.1,fork,reuseaddr UNIX-CONNECT:"$sock" </dev/null >/dev/null 2>&1 &
  else
    "$py" "$home/callcap_relay.py" tcp2unix 127.0.0.1 "$port" "$sock" </dev/null >/dev/null 2>&1 &
  fi
  hex=$(printf "%04X" "$port"); ok=0
  for i in $(seq 1 200); do
    if grep -qE "^ *[0-9]+: 0100007F:$hex 00000000:0000 0A" /proc/net/tcp; then ok=1; break; fi
    sleep 0.05
  done
  [[ $ok == 1 ]] || { echo "callcap: inner relay did not start" >&2; exit 70; }
fi
env -0 | LC_ALL=C sort -z | sha256sum | cut -d" " -f1 > "$cdir/env.sha256"
compgen -e | LC_ALL=C sort -u > "$cdir/env.names"
: > "$cdir/started"
exec "$@"'

if [[ "$NETNS" == 1 ]]; then
  read -r -a FS <<< "${CALLCAP_BWRAP_FS:---bind / / --dev-bind /dev /dev --proc /proc}"
  LEDGER_DIR="$(dirname "$(readlink -f "$CALLCAP_LEDGER")")"
  LAUNCH=(bwrap --unshare-net --unshare-pid --die-with-parent "${FS[@]}"
          --ro-bind "$RUN_DIR" "$RUN_DIR" --tmpfs "$RUN_DIR/ca" --bind "$RUN_DIR/child" "$RUN_DIR/child"
          --bind "$SOCKDIR" "$SOCKDIR")
  [[ "$LEDGER_DIR" != "$RUN_DIR" ]] && LAUNCH+=(--ro-bind "$LEDGER_DIR" "$LEDGER_DIR")
  [[ "$CALLCAP_CLEARENV" == 1 ]] && LAUNCH+=(--clearenv)
  LAUNCH+=(-- /bin/bash -c "$INNER" callcap-inner "$ENVF" "$SOCK" "$PORT" "$RELAY" "$PY" "$CALLCAP_HOME" "$RUN_DIR/child")
else
  LAUNCH=()
  [[ "$CALLCAP_CLEARENV" == 1 ]] && LAUNCH+=(env -i)
  LAUNCH+=(/bin/bash -c "$INNER" callcap-inner "$ENVF" "" "$PORT" "" "$PY" "$CALLCAP_HOME" "$RUN_DIR/child")
fi

# ------------------------------------------------------------------ run + watch
exec 3<&0
setsid "${LAUNCH[@]}" "$@" <&3 3<&- &
CHILD=$!
exec 3<&-
T0=$SECONDS KILL_AT=""
while alive "$CHILD"; do
  if [[ "$KILLED" == 0 && "$CALLCAP_KILL_ON_EXHAUST" == 1 && -e "$CALLCAP_EXHAUST_MARKER" ]]; then
    KILLED=1; say "cap of $CALLCAP_MAX inference requests exhausted -> killing the command"
    killtree TERM; KILL_AT=$((SECONDS + ${CALLCAP_KILL_GRACE:-2}))
  fi
  if [[ "${CALLCAP_TIMEOUT:-0}" -gt 0 && "$TIMED_OUT" == 0 && $((SECONDS - T0)) -ge "${CALLCAP_TIMEOUT}" ]]; then
    TIMED_OUT=1; say "timeout ${CALLCAP_TIMEOUT}s -> killing the command"
    killtree TERM; KILL_AT=$((SECONDS + ${CALLCAP_KILL_GRACE:-2}))
  fi
  [[ "$INTERRUPTED" == 1 ]] && killtree KILL
  [[ -n "$KILL_AT" && $SECONDS -ge $KILL_AT ]] && killtree KILL
  sleep 0.1
done
wait "$CHILD"; EXIT_STATUS=$?
killtree KILL  # stragglers that escaped into their own session (none survive bwrap --unshare-pid)
CHILD=""

[[ -e "$RUN_DIR/child/started" ]] || notrun "the command was never started (sandbox/relay setup failed; exit $EXIT_STATUS)"
[[ "$INTERRUPTED" == 1 ]] && WRAPPER_STATUS="INTERRUPTED"
[[ "$KILLED" == 1 ]] && WRAPPER_STATUS="KILLED_ON_EXHAUSTION"
[[ "$TIMED_OUT" == 1 ]] && WRAPPER_STATUS="TIMED_OUT"
stop_proxy
trap - EXIT
if write_receipt; then
  CHAIN_OK=1
else
  CHAIN_OK=0
fi
"$PY" - "$RUN_DIR/run-receipt.json" <<'EOF' >&2 || true
import json, sys
r = json.load(open(sys.argv[1]))
c = r["counts"]
print(f"callcap: receipt {sys.argv[1]}: inference={c['inference']}/{r['policy']['cap']} other={c['other']} "
      f"refused={c['refused']} {c['refused_by_reason']} chain_ok={r['ledger']['chain_ok']} "
      f"netns={r['isolation']['netns']} exit={r['exit_status']} status={r['wrapper_status']}")
EOF
[[ "$CHAIN_OK" == 1 ]] || { say "ledger verification FAILED"; exit 71; }
exit "$EXIT_STATUS"
