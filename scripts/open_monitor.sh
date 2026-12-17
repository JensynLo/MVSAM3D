#!/usr/bin/env bash
# On the mac: tunnel a remoteGPU watch_monitor.py port to localhost, open the page as soon as the first
# monitor result exists, and post a macOS notification for every new step. Ctrl+C (or closing the
# terminal) stops it; run it in the background with:  nohup bash scripts/open_monitor.sh 8790 &
#   bash scripts/open_monitor.sh [remote port] [local port, default remote + 10000]
set -uo pipefail
PORT=${1:-8790}
LPORT=${2:-$((PORT + 10000))}
URL="http://127.0.0.1:$LPORT"

tunnel() {
  if ! curl -s -o /dev/null --max-time 3 "$URL/index.json"; then
    ssh -f -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L "127.0.0.1:$LPORT:127.0.0.1:$PORT" remoteGPU || true
  fi
}

seen=""
opened=0
while true; do
  tunnel
  idx=$(curl -s --max-time 10 "$URL/index.json" || true)
  steps=$(printf '%s' "$idx" | python3 -c 'import json,sys
try: print(" ".join(s["name"] for s in json.load(sys.stdin)["steps"] if s["done"]))
except Exception: pass' 2>/dev/null)
  if [ -n "$steps" ]; then
    if [ "$opened" = 0 ]; then open "$URL/"; opened=1; fi
    for s in $steps; do
      case " $seen " in *" $s "*) ;; *)
        osascript -e "display notification \"$s 的融合结果已就绪\" with title \"MVSAM monitor\"" 2>/dev/null
        seen="$seen $s";;
      esac
    done
  fi
  sleep 60
done
