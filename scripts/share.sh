#!/bin/bash
# Share ReorderDesk with friends from this laptop.
#   ./scripts/share.sh        → prints a public https link; press Ctrl+C to stop sharing.
# The link works only while this is running and the laptop is awake and online.
# A new link is made each time you start it.
set -euo pipefail
cd "$(dirname "$0")/.."
PORT=8511

if ! grep -qE '^APP_PASSWORD=.+' .env 2>/dev/null; then
  echo "Set APP_PASSWORD in .env first, so only people with the password can get in." >&2
  exit 1
fi
command -v cloudflared >/dev/null || { echo "Install the tunnel tool first: brew install cloudflared" >&2; exit 1; }

LOG=$(mktemp -t reorderdesk-tunnel)
cleanup() { kill "${APP_PID:-}" "${TUNNEL_PID:-}" 2>/dev/null || true; rm -f "$LOG"; echo; echo "Stopped sharing."; }
trap cleanup EXIT INT TERM

echo "Starting ReorderDesk…"
caffeinate -i .venv/bin/python -m streamlit run app.py --server.headless true --server.port "$PORT" \
  --browser.gatherUsageStats false >/dev/null 2>&1 &
APP_PID=$!
for _ in $(seq 1 30); do curl -s -o /dev/null "http://localhost:$PORT" && break; sleep 1; done

echo "Opening a public link…"
URL=""
for attempt in 1 2 3 4 5 6; do
  cloudflared tunnel --no-autoupdate --url "http://localhost:$PORT" >"$LOG" 2>&1 &
  TUNNEL_PID=$!
  for _ in $(seq 1 30); do
    URL=$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' "$LOG" | head -1 || true)
    [ -n "$URL" ] && break
    kill -0 "$TUNNEL_PID" 2>/dev/null || break      # tunnel gave up (e.g. rate limited)
    sleep 1
  done
  [ -n "$URL" ] && break
  kill "$TUNNEL_PID" 2>/dev/null || true
  if grep -q "429" "$LOG"; then
    WAIT=$((attempt * 30))
    echo "  Cloudflare says too many links were made recently. Trying again in ${WAIT}s (attempt $attempt of 6)…"
    sleep "$WAIT"
  else
    echo "Couldn't open a public link. Tunnel log:" >&2; cat "$LOG" >&2; exit 1
  fi
done
if [ -z "$URL" ]; then
  echo "Cloudflare is still rate limiting. Wait about 15 minutes, then run this again." >&2; exit 1
fi
echo
echo "  Send your friends this link:  $URL"
echo "  They'll need the APP_PASSWORD from your .env file."
echo
echo "  Keep this window open and the laptop awake. Press Ctrl+C to stop sharing."
wait "$TUNNEL_PID"
