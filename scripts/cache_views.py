#!/usr/bin/env python
"""Precompute the per-view forwards (DA3 -> stage 1 -> mask registration -> stage 2) of a pool of
views per object, for training / evaluation. Resumable: objects with DONE are skipped.

Pool: a deterministic (per object) source view + its pool_size-1 nearest cameras. DA3 runs on the
whole pool; every view is registered against the pool's masks.

    XFORMERS_DISABLED=1 python scripts/cache_views.py --config configs/abo_train.yaml --split train \
        --shard 0/4 [--data.max_objects=500]
"""

import argparse
import shutil
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from loguru import logger

from sam3d2gs.config import load_config
from sam3d2gs.data import get_source
from sam3d2gs.data.samplers import nearest_views, view_directions
from sam3d2gs.depth.da3 import DA3Depth
from sam3d2gs.pipeline import forward_views, save_results
from sam3d2gs.sam3d.runner import Sam3DRunner


def pool_views(source, obj, size):
    _, w2cs = source.cameras(obj)
    rng = np.random.default_rng(zlib.crc32(obj.encode()))
    return nearest_views(view_directions(w2cs), int(rng.integers(len(w2cs))), size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default=None, help="default: data.split")
    ap.add_argument("--shard", default="0/1")
    args, rest = ap.parse_known_args()
    cfg = load_config(args.config, rest)
    d = cfg["data"]
    source = get_source(d["source"], **d["source_args"])
    objects = source.list_objects(args.split or d["split"])
    if d["max_objects"]:
        objects = objects[: d["max_objects"]]
    i, n = map(int, args.shard.split("/"))
    objects = objects[i::n]
    todo = [o for o in objects if not (Path(d["cache_root"]) / o / "DONE").exists()]
    logger.info(f"shard {args.shard}: {len(objects)} objects, {len(todo)} to do")
    if not todo:
        return
    runner = Sam3DRunner(components=("stage1", "stage2"))
    da3 = DA3Depth()
    for k, obj in enumerate(todo):
        try:
            vids = pool_views(source, obj, d["pool_size"])
            rec = source.load(obj, vids)
            results = forward_views(runner, da3, rec.views, vids)
        except Exception as e:  # noqa: BLE001 - isolate failures to one object in the shard
            logger.exception(f"{obj}: {e}")
            continue
        out = Path(d["cache_root"]) / obj
        out.mkdir(parents=True, exist_ok=True)
        tmp = Path("/dev/shm") / f"cache_{obj}.npz"
        save_results(results, tmp)
        shutil.copyfile(tmp, out / "pool.npz")
        tmp.unlink()
        (out / "DONE").write_text(" ".join(map(str, vids)))
        logger.info(f"[{k + 1}/{len(todo)}] {obj} done, residuals {[round(r.residual, 2) for r in results]}")


if __name__ == "__main__":
    main()
