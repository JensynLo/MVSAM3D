"""Round 2: fuse inside the stage-1 (structure) denoising too.

Same objects, inputs and held-out views as run.py. Per object, from scratch with DA3 on the input
views only (deployable):
  indep   each view's own stage 1 (as now), orient "own", stage 2 per view
  joint   stage 1 with one shared shape latent (joint_s1.stage1_joint), each view its own pose,
          orient "own", stage 2 per view on the shared structure
For both: singles, post-hoc fusion, and the stage-2 in-loop variants given by --s2 (run.variants).

python run2.py --shard 0/2 --out /data/datasets/jinsen/SAM3D2GS/runs/inloop_s1joint_20261013
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from run import CACHE, evaluate, sheet, split, variants

from sam3d2gs.data import get_source
from sam3d2gs.data.cache import cached_objects, pool_path
from sam3d2gs.depth.da3 import backproject
from sam3d2gs.engine import gt_tensors
from sam3d2gs.fusion.inloop import joint_denoise, prepare_frame
from sam3d2gs.fusion.model import fuse
from sam3d2gs.geometry.align import MaskSet, pose_to_affine, register
from sam3d2gs.pipeline import ViewResult, load_results
from sam3d2gs.utils import IO_ERRORS, retry_io, write_atomic

SHEET = ("indep_best_single", "joint_best_single", "indep_posthoc", "joint_posthoc", "indep_refstruct_concat", "joint_refstruct_concat")


def build(runner, inp, vids, s1s, masks, seed=42):
    """Stage-1 dicts -> registered ViewResults (orient "own": SAM's cube rotation, mask-refined
    similarity) with their stage-2 SLat."""
    out = []
    for vid, v, s1 in zip(vids, inp, s1s):
        base = pose_to_affine(s1["rotation"], s1["translation"], s1["scale"], v.w2c)
        affine, res, k = register(s1["coords"], base, masks, rotations=[0])
        feats = runner.stage2(v.rgba, s1["coords"], seed=seed)
        out.append(ViewResult(int(vid), s1["coords"], feats.astype(np.float16), affine, res, k, "inlier", base))
    return out


def process(src, runner, da3, obj, s2_names):
    from joint_s1 import stage1_joint
    pool = [r.vid for r in load_results(pool_path(CACHE, obj))]
    vids, evals = split(src, obj, pool)
    rec = src.load(obj, vids + evals)
    inp, ev = [rec.view(v) for v in vids], [rec.view(v) for v in evals]
    gt, gt_in = gt_tensors(ev, 256), gt_tensors(inp, 256)
    pms = [runner.pointmap_from_cv(backproject(d, v.K)) for d, v in zip(da3(inp), inp)]
    masks = MaskSet(inp)
    rgbas = [v.rgba for v in inp]
    row = {"obj": obj, "vids": vids, "evals": evals}
    imgs = {}
    for kind in ("indep", "joint"):
        t0 = time.time()
        s1s = ([runner.stage1(v.rgba, pm, seed=42) for v, pm in zip(inp, pms)] if kind == "indep"
               else stage1_joint(runner, rgbas, pms, seed=42))
        rs = build(runner, inp, vids, s1s, masks)
        models = [r.to_model(v) for r, v in zip(rs, inp)]
        singles = {}
        for v, m in zip(vids, models):
            singles[v], imgs[f"{kind}_single_{v}"] = evaluate(runner, m, ev, gt, inp, gt_in)
        best = max(vids, key=lambda v: singles[v]["psnr"])
        imgs[f"{kind}_best_single"] = imgs[f"{kind}_single_{best}"]
        fused, times, ref, struct = variants(runner, models, rgbas, names=s2_names)
        row[kind] = {"singles": singles, "best_vid": best, "struct": struct, "time_s": times,
                     "voxels": [len(r.coords) for r in rs], "residual": [round(r.residual, 3) for r in rs],
                     "ref_vid": fused["posthoc"].used[ref].members[0], "variants": list(fused),
                     "total_s": round(time.time() - t0, 1)}
        # the reference view's own structure (no structure fusion), SLat from all views' tokens concatenated
        ref_m = fused["posthoc"].used[ref]
        own = fuse([ref_m])
        coords_ref = torch.argwhere(own.active)
        with runner.device:
            conds = [prepare_frame(runner, coords_ref, own.affine, own.affine, v.rgba)["cond"] for v in inp]
            cat = prepare_frame(runner, coords_ref, own.affine, own.affine, cond=torch.cat(conds, 1))
        fused["refstruct_concat"] = joint_denoise(runner, own, [cat], lambda i, n, coords=coords_ref: torch.ones(1, len(coords), device=coords.device))
        row[kind]["variants"].append("refstruct_concat")
        for name, m in fused.items():
            row[kind][name], imgs[f"{kind}_{name}"] = evaluate(runner, m, ev, gt, inp, gt_in)
    names = list(SHEET) + [f"{k}_{n}" for n in s2_names for k in ("indep", "joint")]
    names = [n for n in names if n in imgs]
    label = lambda n: n if n.endswith("best_single") else f"{n} {row[n.split('_', 1)[0]][n.split('_', 1)[1]]['psnr']:.2f}"
    return row, [gt[0][:3].cpu().numpy()] + [imgs[n] for n in names], ["GT"] + [label(n) for n in names]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--n-objects", type=int, default=20)
    ap.add_argument("--s2", default="vis,concat,stochastic")
    a = ap.parse_args()
    out = Path(a.out)
    for d in ("rows", "sheets"):
        retry_io((out / d).mkdir, parents=True, exist_ok=True)
    k, n = map(int, a.shard.split("/"))
    torch.set_grad_enabled(False)
    src = get_source("abo")
    objs = retry_io(lambda: cached_objects(CACHE, src.list_objects("val")), what="list objects")[: a.n_objects][k::n]
    from sam3d2gs.depth.da3 import DA3Depth
    from sam3d2gs.sam3d.runner import Sam3DRunner
    runner = retry_io(Sam3DRunner, what="load SAM 3D")
    da3 = retry_io(DA3Depth, what="load DA3")
    s2 = a.s2.split(",")
    failed = []
    for i, obj in enumerate(objs):
        row_path = out / "rows" / f"{obj}.json"
        if retry_io(row_path.exists):
            continue
        t0 = time.time()
        try:
            row, rows, names = retry_io(process, src, runner, da3, obj, s2, tries=4, what=obj)
        except IO_ERRORS as e:
            print(f"[{i + 1}/{len(objs)}] {obj} FAILED: {e!r}", flush=True)
            failed.append(obj)
            continue
        sheet(rows, names, out / "sheets" / f"{obj}.jpg")
        retry_io(write_atomic, row_path, json.dumps(row, indent=1), what=f"write {row_path.name}")
        msg = []
        for kind in ("indep", "joint"):
            r = row[kind]
            msg.append(f"{kind}: best {r['singles'][r['best_vid']]['psnr']:.2f} mean "
                       f"{np.mean([x['psnr'] for x in r['singles'].values()]):.2f} "
                       + " ".join(f"{v} {r[v]['psnr']:.2f}" for v in r["variants"]))
        print(f"[{i + 1}/{len(objs)}] {obj} | " + " | ".join(msg) + f" ({time.time() - t0:.0f}s)", flush=True)
    if failed:
        sys.exit(f"failed: {failed}")
    print("done", flush=True)


if __name__ == "__main__":
    main()
