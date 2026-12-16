#!/usr/bin/env bash
# Training-platform job entry (the platform clones the repo to code/mvsam):
#   cd code/mvsam; bash experiments/token_bound_20261013/tp_job.sh <out dir> [bound.py args ...]
# One shard per visible GPU. The shared /data (Alluxio) drops out now and then, so the reference code
# is copied to local disk first (each copy retried), and every shard restarts after a failure:
# bound.py is resumable (finished objects are skipped) and retries its own /data reads and writes.
# Weights are copied to local disk too: torch.load(mmap=True) straight from the job's Alluxio /data
# reads a cold multi-GB checkpoint page by page and stalled for > 25 min (job 12096); a sequential
# copy (size-checked, retried) is fast.
# The platform deletes a failed pod with its logs, so the logs and memory snapshots are copied to
# <out dir>/logs/ every minute (whole-file copies: /data in jobs takes no appends).
set -uo pipefail
OUT=$1; shift
cd "$(dirname "$0")/../.."
export XFORMERS_DISABLED=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PY=/root/miniconda3/envs/sam3d/bin/python
SRC=/data/datasets/jinsen/SAM3D2GS
LOCAL=/tmp/mvsam_ref
CKPTS=/data/datasets/sam3d/checkpoints/hf
DA3W=$SRC/third_party/ckpts/DA3-GIANT-1.1
SAM3D_FILES="pipeline.yaml ss_generator.yaml ss_generator.ckpt ss_decoder.yaml ss_decoder.ckpt slat_generator.yaml
  slat_generator.ckpt slat_decoder_gs.yaml slat_decoder_gs.ckpt slat_encoder.yaml slat_encoder.ckpt
  model.pt slat_decoder_mesh.yaml slat_decoder_mesh.ckpt"  # the last three: only checked for existence
LOGS=/tmp/mvsam_logs
mkdir -p $LOGS

retry() {  # retry <cmd...>: 15 s apart, at most 40 times
  for i in $(seq 1 40); do
    "$@" && return 0
    echo "$(date +%T) failed ($i): $*; retrying in 15 s"
    sleep 15
  done
  return 1
}

copy_checked() {  # copy_checked <src file> <dst dir>: whole-file copy, then compare sizes
  local dst="$2/$(basename "$1")"
  cp "$1" "$dst.part" && [ "$(stat -c %s "$1")" = "$(stat -c %s "$dst.part")" ] && mv "$dst.part" "$dst"
}

memsnap() {  # container memory (cgroup v2 or v1), /dev/shm, the python processes
  date +%T
  for f in /sys/fs/cgroup/memory.current /sys/fs/cgroup/memory.peak /sys/fs/cgroup/memory.max \
           /sys/fs/cgroup/memory/memory.usage_in_bytes /sys/fs/cgroup/memory/memory.max_usage_in_bytes \
           /sys/fs/cgroup/memory/memory.limit_in_bytes; do
    [ -r $f ] && echo "$f $(( $(cat $f 2>/dev/null || echo 0) / 1048576 )) MiB"
  done
  grep -E "oom_kill|^oom" /sys/fs/cgroup/memory.events 2>/dev/null
  [ -r /sys/fs/cgroup/memory/memory.failcnt ] && echo "failcnt $(cat /sys/fs/cgroup/memory/memory.failcnt)"
  grep -E "under_oom|oom_kill" /sys/fs/cgroup/memory/memory.oom_control 2>/dev/null | tr '\n' ' '; echo
  df -h /dev/shm | tail -1
  ps -eo pid,rss,etime,cmd --sort=-rss | grep -E "bound.py" | grep -v grep | head -4 | cut -c1-140
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
}

sync_logs() {  # every minute: logs + memory history to <out>/logs (best effort, never fails the job)
  while true; do
    memsnap >> $LOGS/mem.log 2>&1
    mkdir -p "$OUT/logs" 2>/dev/null
    for f in $LOGS/*.log; do
      cp "$f" "$OUT/logs/$(basename $f).tmp" 2>/dev/null && mv "$OUT/logs/$(basename $f).tmp" "$OUT/logs/$(basename $f)" 2>/dev/null
    done
    sleep 60
  done
}
sync_logs &

{
  nvidia-smi --query-gpu=index,name,memory.total --format=csv
  rm -rf $LOCAL && mkdir -p $LOCAL/third_party
  retry bash -c "tar -C $SRC --exclude=ckpts --exclude=outputs -cf - SAM-3D-Objects | tar -C $LOCAL -xf -" || exit 1
  retry bash -c "tar -C $SRC/third_party -cf - Depth-Anything-3 pylib | tar -C $LOCAL/third_party -xf -" || exit 1
  echo "$(date +%T) reference code copied"
  df -h /tmp | tail -1
  mkdir -p $LOCAL/ckpts $LOCAL/da3w
  for f in $SAM3D_FILES; do retry copy_checked $CKPTS/$f $LOCAL/ckpts || exit 1; done
  for f in $(ls $DA3W); do retry copy_checked $DA3W/$f $LOCAL/da3w || exit 1; done
  echo "$(date +%T) weights copied: $(du -sh $LOCAL/ckpts $LOCAL/da3w | tr '\n' ' ')"
} 2>&1 | tee $LOGS/setup.log
[ ${PIPESTATUS[0]} = 0 ] || exit 1
export SAM3D_REFERENCE=$LOCAL/SAM-3D-Objects DA3_ROOT=$LOCAL/third_party/Depth-Anything-3 DA3_PYLIB=$LOCAL/third_party/pylib
export SAM3D_CKPTS=$LOCAL/ckpts DA3_WEIGHTS=$LOCAL/da3w

NGPU=$(nvidia-smi -L | wc -l)
shard() {  # shard <gpu> [bound.py args ...]
  local g=$1; shift
  sleep $((g * 60))  # stagger the model loading
  for attempt in $(seq 1 30); do
    CUDA_VISIBLE_DEVICES=$g $PY experiments/token_bound_20261013/bound.py --shard $g/$NGPU --out "$OUT" "$@" 2>&1 \
      | tee -a $LOGS/gpu$g.log | sed -u "s/^/[gpu$g] /"
    rc=${PIPESTATUS[0]}
    [ $rc = 0 ] && return 0
    echo "[gpu$g] $(date +%T) exited with $rc (attempt $attempt); restarting in 15 s" | tee -a $LOGS/gpu$g.log
    memsnap >> $LOGS/gpu$g.log 2>&1
    sleep 15
  done
  return 1
}
pids=()
for g in $(seq 0 $((NGPU - 1))); do
  shard $g "$@" &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait $p || rc=1; done
memsnap >> $LOGS/mem.log 2>&1
sleep 70  # one more log sync
exit $rc
