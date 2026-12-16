#!/usr/bin/env bash
# Run run.py on remoteGPU, robust to the shared /data dropping out:
#   - code (this repo, SAM 3D reference, DA3) is copied to /dev/shm first, so imports never touch /data;
#   - each step that touches /data is retried after 15 s; run.py itself is resumable (finished
#     objects are skipped), so the launcher simply restarts it until it exits 0.
# Copy this file to /dev/shm and start it from there (bash reads the script while running).
#   bash /dev/shm/launch_inloop.sh <shard i/n> <gpu> <out dir> [script (run.py)] [tag] [extra args...]
# <tag> names the code copy (/dev/shm/inloop_code_<tag>); a new tag takes a fresh copy of code_inloop.
SHARD=$1 GPU=$2 OUT=$3 SCRIPT=${4:-run.py} TAG=${5:-r1}
shift 5 2>/dev/null || shift $#
SRC=/data/datasets/jinsen/SAM3D2GS
CODE=/dev/shm/inloop_code_$TAG

retry() {  # retry <cmd...>: until it succeeds, 15 s apart, at most 40 times
  for i in $(seq 1 40); do
    "$@" && return 0
    echo "$(date +%T) failed ($i): $*; retrying in 15 s"
    sleep 15
  done
  return 1
}

exec 9>$CODE.lock && flock 9  # two shards start together: copy once
if [ ! -f $CODE/READY ]; then
  rm -rf $CODE.part && mkdir -p $CODE.part/third_party
  retry cp -r $SRC/code_inloop/sam3d2gs $SRC/code_inloop/configs $SRC/code_inloop/experiments $CODE.part/ || exit 1
  retry tar -C $SRC --exclude=ckpts --exclude=outputs -cf $CODE.part/ref.tar SAM-3D-Objects || exit 1
  tar -C $CODE.part -xf $CODE.part/ref.tar && rm $CODE.part/ref.tar
  retry tar -C $SRC/third_party -cf $CODE.part/da3.tar Depth-Anything-3 pylib || exit 1
  tar -C $CODE.part/third_party -xf $CODE.part/da3.tar && rm $CODE.part/da3.tar
  touch $CODE.part/READY && mv $CODE.part $CODE
fi
flock -u 9

export CUDA_VISIBLE_DEVICES=$GPU XFORMERS_DISABLED=1
export SAM3D_REFERENCE=$CODE/SAM-3D-Objects DA3_ROOT=$CODE/third_party/Depth-Anything-3 DA3_PYLIB=$CODE/third_party/pylib
cd $CODE
for i in $(seq 1 30); do
  /root/miniconda3/envs/sam3d/bin/python experiments/inloop_variants_20261013/$SCRIPT --shard $SHARD --out $OUT "$@"
  rc=$?; [ $rc = 0 ] && exit 0
  echo "$(date +%T) $SCRIPT exited with $rc (attempt $i); restarting in 15 s"
  sleep 15
done
exit 1
