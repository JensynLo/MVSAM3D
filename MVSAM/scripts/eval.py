#!/usr/bin/env python
"""Evaluate on cached val objects: single view vs. untrained fusion vs. fusion + network.

For each object and each n in --n, the inputs are the first cached pool view + its n-1 nearest pool
views (deterministic); every other view of the object is evaluated (PSNR / SSIM / mask IoU, and
depth AbsRel when the dataset has depth). Writes <out>/eval.json and <out>/eval.md.

    XFORMERS_DISABLED=1 python scripts/eval.py --config configs/abo_train.yaml --ckpt runs/exp/last.pt \
        --split val --n 2 4 8 --out runs/exp/eval_last
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from loguru import logger

from sam3d2gs.config import load_config
from sam3d2gs.data import get_source
from sam3d2gs.data.cache import cached_objects, pool_path
from sam3d2gs.data.samplers import nearest_views, view_directions
from sam3d2gs.engine import (
    fuse_kwargs,
    gt_tensors,
    load_net,
    models_of,
    render_views,
    write_json,
)
from sam3d2gs.fusion.model import fuse
from sam3d2gs.metrics import depth_absrel, image_metrics
from sam3d2gs.pipeline import load_results
from sam3d2gs.sam3d.runner import Sam3DRunner


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--max-objects", type=int, default=None)
    ap.add_argument("--out", required=True)
    args, rest = ap.parse_known_args()
    cfg = load_config(args.config, rest)
    d, m = cfg["data"], cfg["model"]
    source = get_source(d["source"], **d["source_args"])
    objects = cached_objects(d["cache_root"], source.list_objects(args.split))[: args.max_objects]
    runner = Sam3DRunner(components=("decoder",))
    net = load_net(args.ckpt, runner)[0] if args.ckpt else None
    fk = fuse_kwargs(m)
    methods = {"single": lambda ms: ms[0], "fusion": lambda ms: fuse(ms, **fk)}
    if net is not None:
        methods["fusion+net"] = lambda ms: fuse(ms, net=net, **fk)
    rows = []
    for obj in objects:
        results = load_results(pool_path(d["cache_root"], obj))
        pool = [r.vid for r in results]
        _, w2cs = source.cameras(obj)
        dirs = view_directions(w2cs)
        rec = source.load(obj, depth=True)
        for n in args.n:
            vids = nearest_views(dirs, pool[0], n, pool)
            evals = [v for v in rec.view_ids if v not in vids]
            ev_views = [rec.view(v) for v in evals]
            gt_rgb, gt_mask = gt_tensors(ev_views, d["render_res"])
            models = models_of([next(r for r in results if r.vid == v) for v in vids], [rec.view(v) for v in vids])
            for name, f in methods.items():
                g, rgb, alpha = render_views(runner, f(models), ev_views, d["render_res"])
                met = {k: float(np.mean(v)) for k, v in image_metrics(rgb, alpha, gt_rgb, gt_mask).items()}
                if ev_views[0].depth is not None:
                    met["depth_absrel"] = float(np.nanmedian([depth_absrel(g, v) for v in ev_views[::4]]))
                rows.append({"obj": obj, "n": n, "method": name, **met})
                logger.info(f"{obj} n={n} {name}: " + " ".join(f"{k} {v:.3f}" for k, v in met.items()))
    out = Path(args.out)
    write_json(out / "eval.json", rows)
    keys = [k for k in rows[0] if k not in ("obj", "n", "method")]
    lines = ["| n | method | " + " | ".join(keys) + " |", "|---" * (len(keys) + 2) + "|"]
    for n in args.n:
        for name in methods:
            sel = [r for r in rows if r["n"] == n and r["method"] == name]
            lines.append(f"| {n} | {name} | " + " | ".join(f"{np.nanmean([r[k] for r in sel]):.3f}" for k in keys) + " |")
    (out / "eval.md").write_text(f"{len(objects)} objects ({args.split}), ckpt {args.ckpt}\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
