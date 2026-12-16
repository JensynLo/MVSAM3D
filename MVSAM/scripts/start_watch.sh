#!/usr/bin/env bash
# From the mac: deploy the committed code (git HEAD) to remoteGPU and start watch_monitor.py there for a
# run directory. Prints how to open the page (scripts/open_monitor.sh).
#   bash scripts/start_watch.sh <run dir on /data> [monitor config] [port]
set -euo pipefail
OUT=$1; MCFG=${2:-configs/monitor_abo.yaml}; PORT=${3:-8790}
cd "$(dirname "$0")/.."
CODE=/data/datasets/jinsen/SAM3D2GS/code
git archive --format=tar HEAD | ssh remoteGPU "mkdir -p $CODE && cd $CODE && rm -rf sam3d2gs scripts web configs && tar -xf -"
# separate ssh call: a command line that also contains the script name would match its own pkill
ssh remoteGPU "pkill -f '[w]atch_monitor.py --exp $OUT ' ; true"
ssh remoteGPU "mkdir -p $OUT && cd $CODE && \
  XFORMERS_DISABLED=1 HF_HUB_OFFLINE=1 setsid nohup /root/miniconda3/envs/sam3d/bin/python scripts/watch_monitor.py \
  --exp $OUT --config $MCFG --port $PORT > $OUT/watch_monitor.log 2>&1 < /dev/null & disown"  # detached: ssh returns
echo "watch_monitor started on remoteGPU (port $PORT, log $OUT/watch_monitor.log)"
echo "view it on the mac:  bash scripts/open_monitor.sh $PORT   (http://127.0.0.1:$((PORT + 10000))/)"
