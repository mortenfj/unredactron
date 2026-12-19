#!/usr/bin/env bash
# Start the private viewer on 127.0.0.1 and expose it on the tailnet only.
#
#   viewer/serve.sh          start app + `tailscale serve` (tailnet-only HTTPS on 443)
#   viewer/serve.sh stop     remove the serve mapping and stop the app
#   viewer/serve.sh status   show whether the app runs and whether funnel is off
#
# Never uses `tailscale funnel`. Refuses to run if funnel is on.
# Output from tailscale (hostnames) is not echoed, so logs stay shareable.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONF="$ROOT/viewer/local.toml"
RUN="$ROOT/data/viewer"
PIDF="$RUN/viewer.pid"
LOG="$RUN/viewer.log"
HTTPS_PORT=443

die() { echo "serve.sh: $*" >&2; exit 1; }

[ -f "$CONF" ] || die "missing viewer/local.toml (cp viewer/local.example.toml viewer/local.toml and edit)"
command -v tailscale >/dev/null || die "tailscale CLI not found"

PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || (cd "$ROOT" && uv sync -q)
PORT="$("$PY" -c 'import sys,tomllib;print(int(tomllib.load(open(sys.argv[1],"rb")).get("server",{}).get("port",8765)))' "$CONF")"
[[ "$PORT" =~ ^[0-9]+$ ]] || die "bad port in local.toml"

funnel_on() {
  # Funnel is on if `funnel status` says so, or the serve config allows funnel anywhere.
  if tailscale funnel status 2>/dev/null | grep -qi 'funnel on'; then return 0; fi
  if tailscale serve status --json 2>/dev/null | python3 -c '
import json, sys
try:
    cfg = json.load(sys.stdin)
except ValueError:
    sys.exit(1)
af = cfg.get("AllowFunnel") or {}
sys.exit(0 if any(af.values()) else 1)'; then return 0; fi
  return 1
}

app_running() { [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }

case "${1:-start}" in
  stop)
    tailscale serve --https="$HTTPS_PORT" off >/dev/null 2>&1 || true
    if app_running; then kill "$(cat "$PIDF")"; rm -f "$PIDF"; echo "viewer stopped"; fi
    exit 0 ;;
  status)
    if app_running; then echo "app: running (pid $(cat "$PIDF"), 127.0.0.1:$PORT)"; else echo "app: not running"; fi
    if funnel_on; then echo "funnel: ON  <-- turn it off: tailscale funnel reset"; else echo "funnel: off"; fi
    exit 0 ;;
  start) ;;
  *) die "usage: serve.sh [start|stop|status]" ;;
esac

funnel_on && die "tailscale funnel is ON on this machine. Refusing. Turn it off first (tailscale funnel reset)."

mkdir -p "$RUN"
if app_running; then
  echo "app already running (pid $(cat "$PIDF"))"
else
  cd "$ROOT"
  nohup "$PY" -m viewer --config "$CONF" >>"$LOG" 2>&1 &
  echo $! >"$PIDF"
  for _ in $(seq 1 50); do
    code="$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/" || true)"
    { [ "$code" = "403" ] || [ "$code" = "200" ]; } && break   # 403 = login guard on; 200 = require_login=false
    sleep 0.2
  done
  case "${code:-}" in
    403) ;;
    200) echo "note: login check is off (require_login = false); tailnet ACLs are the only gate" ;;
    *) die "app did not come up on 127.0.0.1:$PORT (got '${code:-none}'); see $LOG" ;;
  esac
fi

tailscale serve --bg --https="$HTTPS_PORT" "http://127.0.0.1:$PORT" >/dev/null

if funnel_on; then
  tailscale serve --https="$HTTPS_PORT" off >/dev/null 2>&1 || true
  die "funnel turned out to be on after serving; serve mapping removed."
fi
echo "viewer served on the tailnet (https port $HTTPS_PORT -> 127.0.0.1:$PORT). Funnel: off."
echo "URL: run 'tailscale serve status' to see it. Stop with: viewer/serve.sh stop"
