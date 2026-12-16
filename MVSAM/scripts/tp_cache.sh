#!/usr/bin/env bash
# Training-platform job entry for building the per-view cache, one shard per job:
#   cd code/MVSAM3D/MVSAM; bash scripts/tp_cache.sh <config> <split> <shard i/n> [--a.b=value ...]
# Resumable (objects with DONE are skipped), so a failed job can simply be resubmitted.
set -uo pipefail
CONFIG=$1; SPLIT=$2; SHARD=$3; shift 3
cd "$(dirname "$0")/.."
export XFORMERS_DISABLED=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
for attempt in 1 2 3; do
  /root/miniconda3/envs/sam3d/bin/python scripts/cache_views.py --config "$CONFIG" --split "$SPLIT" --shard "$SHARD" "$@" && exit 0
  echo "attempt $attempt failed; retrying in 30 s"
  sleep 30
done
exit 1
