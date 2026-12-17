#!/usr/bin/env bash
# Training-platform job entry (the platform clones the repo to code/MVSAM3D/MVSAM):
#   cd code/MVSAM3D/MVSAM; bash scripts/tp_train.sh <config> <run dir> [--a.b=value ...]
# Uses every visible GPU (torchrun when > 1). Restarts after a crash and resumes from <run dir>/last.pt,
# until <run dir>/FINISHED exists. /data in jobs has no append writes: train.py logs locally and copies.
set -uo pipefail
CONFIG=$1; OUT=$2; shift 2
cd "$(dirname "$0")/.."
export XFORMERS_DISABLED=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PY=/root/miniconda3/envs/sam3d/bin/python
NGPU=$(nvidia-smi -L | wc -l)
nvidia-smi --query-gpu=index,name,memory.total --format=csv
if [ "$NGPU" -gt 1 ]; then
  RUN=("$PY" -m torch.distributed.run --standalone --nproc_per_node="$NGPU" scripts/train.py)
else
  RUN=("$PY" scripts/train.py)
fi
for attempt in $(seq 1 30); do
  "${RUN[@]}" --config "$CONFIG" --out="$OUT" "$@" && [ -e "$OUT/FINISHED" ] && exit 0
  [ -e "$OUT/FINISHED" ] && exit 0
  echo "attempt $attempt failed; restarting in 30 s"
  sleep 30
done
exit 1
