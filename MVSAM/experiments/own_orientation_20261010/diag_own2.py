import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch

from sam3d2gs.data import get_source
from sam3d2gs.data.cache import cached_objects, pool_path
from sam3d2gs.data.samplers import nearest_views, view_directions
from sam3d2gs.geometry.align import cube_rotations, similarity_parts
from sam3d2gs.pipeline import load_results, reorient

torch.set_grad_enabled(False)
src = get_source("abo"); CACHE = "/data/datasets/jinsen/SAM3D2GS/cache/abo"
rots = cube_rotations()

print("== 20 val objects x 6 input views: PSNR post-hoc / in-loop", flush=True)
from sam3d2gs.engine import gt_tensors, render_views
from sam3d2gs.fusion.inloop import slat_inloop
from sam3d2gs.fusion.model import fuse
from sam3d2gs.sam3d.runner import Sam3DRunner

runner = Sam3DRunner()
from sam3d2gs.depth.da3 import DA3Depth, backproject
from sam3d2gs.geometry.align import pose_to_affine

da3 = DA3Depth()
raw_up = []
def score(model, ev, gt_rgb, gt_mask):
    _g, rgb, _alpha = render_views(runner, model, ev, 256)
    return round((-10 * torch.log10(((rgb - gt_rgb) ** 2).mean((1, 2, 3)))).mean().item(), 2)
rows = []
objs = cached_objects(CACHE, src.list_objects("val"))[:20]
for i, obj in enumerate(objs):
    t0 = time.time()
    res = load_results(pool_path(CACHE, obj)); pool = [r.vid for r in res]; by = {r.vid: r for r in res}
    _, w2cs = src.cameras(obj)
    vids = nearest_views(view_directions(w2cs), pool[0], 6, pool)
    evals = [v for v in range(32) if v not in vids][::3]
    rec = src.load(obj, vids + evals); ev = [rec.view(v) for v in evals]; inp = [rec.view(v) for v in vids]
    gt_rgb, gt_mask = gt_tensors(ev, 256)
    cached = [by[v] for v in vids]
    # SAM 3D's own pose: rerun DA3 on the cached pool (as when caching) and stage 1 on the inputs
    pool_views = [rec.view(v) for v in pool] if all(v in vids + evals for v in pool) else src.load(obj, pool).views
    depths = dict(zip(pool, da3(pool_views)))
    same = 0
    for r, v in zip(cached, inp):
        s1 = runner.stage1(v.rgba, runner.pointmap_from_cv(backproject(depths[r.vid], v.K)), seed=42)
        r.base = pose_to_affine(s1["rotation"], s1["translation"], s1["scale"], v.w2c)
        same += int(len(s1["coords"]) == len(r.coords) and (s1["coords"] == r.coords).all())
        raw_up.append(float(similarity_parts(r.base)[1][2, 2]))
    row = {"obj": obj, "best": max(score(r.to_model(v), ev, gt_rgb, gt_mask) for r, v in zip(cached, inp))}
    for mode in ("none", "own", "appearance"):
        rs = reorient(cached, inp, orient=mode, runner=runner)
        models = [r.to_model(v) for r, v in zip(rs, inp)]
        row[mode] = (score(fuse(models), ev, gt_rgb, gt_mask),
                     score(slat_inloop(runner, models, [v.rgba for v in inp]), ev, gt_rgb, gt_mask))
        row[mode + "_up"] = int(sum(similarity_parts(r.affine)[1][2, 2] < -0.9 for r in rs))
    rows.append(row)
    print(f"   raw SAM pose up: {[round(u, 2) for u in raw_up[-6:]]}, coords identical to cache {same}/6", flush=True)
    print(f"[{i + 1}/{len(objs)}] {obj} best {row['best']:.2f} | none {row['none']} down {row['none_up']} | own {row['own']} down {row['own_up']} | appearance {row['appearance']} down {row['appearance_up']} ({time.time() - t0:.0f}s)", flush=True)
with Path(os.environ.get("MVSAM_ORIENTATION_OUT", "/dev/shm/own.json")).open("w") as output:
    json.dump(rows, output, indent=1)
m = lambda k, j: float(np.mean([r[k][j] for r in rows]))
print(f"== mean over {len(rows)} objects: best single {np.mean([r['best'] for r in rows]):.2f}")
for k in ("none", "own", "appearance"):
    print(f"  {k:10s} post-hoc {m(k, 0):.2f}  in-loop {m(k, 1):.2f}  (in-loop > best single in {sum(r[k][1] > r['best'] for r in rows)}/{len(rows)})")
ru = np.array(raw_up)
print(f"  raw SAM pose over {len(ru)} views: up {int((ru > 0.9).sum())} down {int((ru < -0.9).sum())} sideways {int((abs(ru) <= 0.9).sum())}")
print("done")
