#!/usr/bin/env bash
# Idempotent setup of remoteGPU after a pod (re)start. /root is wiped on restart except what the
# image ships (miniconda3 + the `sam3d` env), and the container disk is only ~25 GB: nothing large
# goes there. Everything lives on /data (persistent network FS):
#
#   /data/datasets/jinsen/SAM3D2GS                code, runs/, third_party/ (DA3 source + weights)
#   /data/datasets/sam3d/checkpoints/hf           SAM 3D + MoGe weights, symlinked (not copied)
#
# Usage (on remoteGPU):  bash /data/datasets/jinsen/SAM3D2GS/scripts/setup_remote.sh
set -euo pipefail
ROOT=/data/datasets/jinsen/SAM3D2GS
SRC=/data/datasets/sam3d/checkpoints/hf
PY=/root/miniconda3/envs/sam3d/bin/python

# 1. SAM 3D / MoGe weights: symlinks into /data (layout expected by sam3d_objects/paths.py)
CK=$ROOT/SAM-3D-Objects/ckpts
rm -rf $CK && mkdir -p $CK/sam3d $CK/moge
for f in pipeline.yaml ss_generator.yaml ss_generator.ckpt slat_generator.yaml slat_generator.ckpt \
         ss_decoder.yaml ss_decoder.ckpt slat_decoder_gs.yaml slat_decoder_gs.ckpt \
         slat_decoder_mesh.yaml slat_decoder_mesh.ckpt; do
  ln -sfn $SRC/$f $CK/sam3d/$f
done
ln -sfn $SRC/model.pt $CK/moge/model.pt

# 2. DA3-GIANT-1.1 weights (persistent; downloaded once from hf-mirror)
W=$ROOT/third_party/ckpts/DA3-GIANT-1.1
mkdir -p $W
for f in config.json model.safetensors; do
  # hf-mirror redirects LFS files to xethub, which is not reachable here: fetch the resolve URL with
  # curl instead (-C - resumes a partial download)
  [ -s $W/$f ] && [ ! -e $W/$f.part ] || {
    curl -L --retry 5 -C - -o $W/$f.part https://hf-mirror.com/depth-anything/DA3-GIANT-1.1/resolve/main/$f
    mv $W/$f.part $W/$f
  }
done
# sha256 recorded in the DA3 project (HANDOFF: 1e47a083...2592001, same as HF)
sha=$(sha256sum $W/model.safetensors | cut -c1-8)
[ "$sha" = "1e47a083" ] || { echo "DA3 weight sha256 mismatch: $sha"; exit 1; }

# 3. DA3 python package: used from source via PYTHONPATH with the sam3d env
PYTHONPATH=$ROOT/third_party/Depth-Anything-3/src $PY -c "from depth_anything_3.api import DepthAnything3" \
  && echo "depth_anything_3 importable"
echo "setup ok"
