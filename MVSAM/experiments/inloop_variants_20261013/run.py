"""How to fuse inside the SLat (stage 2) denoising loop: variants on the same fused structure.

20 val objects x 6 one-sided input views (same split as experiments/own_orientation_20261010), "own"
orientation (SAM 3D's own pose, mask registration refines the similarity only). Every variant denoises
ONE shared latent on the fused structure (fuse(), no network) and only changes how the per-step
velocity is formed:

  ref_only      the reference view alone, carried onto the fused structure (isolates the structure)
  vis           current: seen voxels by visibility top-k weights, unseen voxels uniform
  uniform       every view equally everywhere
  vis_k1        seen voxels: only the best-seeing view; unseen uniform
  vis_near      seen as vis; unseen voxels: only the view whose cameras are nearest
  sched40       uniform for the first 40% of the steps, then vis
  stochastic    one view per step (round robin), its velocity for every voxel (TRELLIS "stochastic")
  concat        one generator pass in the reference frame, all views' condition tokens concatenated
  vis_s7        vis with another seed (noise level of the comparison)

Also: each single view (best by eval = oracle, mean, the reference view) and post-hoc fusion.
Metrics on 9 held-out views (and on the input views), 256^2.

python run.py --shard 0/2 --out /data/datasets/jinsen/SAM3D2GS/runs/inloop_variants_20261013
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
import torch

from sam3d2gs.data import get_source
from sam3d2gs.data.cache import cached_objects, pool_path
from sam3d2gs.data.samplers import nearest_views, view_directions
from sam3d2gs.engine import gt_tensors, render_views
from sam3d2gs.fusion.inloop import _carry
from sam3d2gs.fusion.model import ViewModel, fuse
from sam3d2gs.geometry.align import RES, pose_to_affine
from sam3d2gs.metrics import image_metrics
from sam3d2gs.pipeline import load_results, reorient, save_results
from sam3d2gs.utils import IO_ERRORS, retry_io, write_atomic

CACHE = "/data/datasets/jinsen/SAM3D2GS/cache/abo"
N_IN = 6
SHEET_VARIANTS = ("best_single", "ref_single", "posthoc", "ref_only", "vis", "uniform", "vis_k1", "vis_near",
                  "sched40", "stochastic", "concat")


def split(src, obj, pool):
    _, w2cs = src.cameras(obj)
    vids = nearest_views(view_directions(w2cs), pool[0], N_IN, pool)
    evals = [v for v in range(len(w2cs)) if v not in vids][::3]
    return vids, evals


def prepare(src, obj, runner, da3, out):
    """Cached ViewResults of the inputs, re-registered with orient="own" (SAM 3D's own pose recovered by
    rerunning DA3 on the cached pool and stage 1 with the cache's seed). Saved, so later runs skip it."""
    path = out / "prep" / f"{obj}.npz"
    if path.exists():
        return load_results(path)
    from sam3d2gs.depth.da3 import backproject
    res = load_results(pool_path(CACHE, obj))
    pool = [r.vid for r in res]
    by = {r.vid: r for r in res}
    vids, _ = split(src, obj, pool)
    pool_rec = src.load(obj, pool)
    depths = dict(zip(pool, da3(pool_rec.views)))
    cached = [by[v] for v in vids]
    for r in cached:
        v = pool_rec.view(r.vid)
        s1 = runner.stage1(v.rgba, runner.pointmap_from_cv(backproject(depths[r.vid], v.K)), seed=42)
        assert len(s1["coords"]) == len(r.coords) and (s1["coords"] == r.coords).all(), f"{obj} v{r.vid}: stage 1 differs"
        r.base = pose_to_affine(s1["rotation"], s1["translation"], s1["scale"], v.w2c)
    rs = reorient(cached, [pool_rec.view(v) for v in vids], orient="own")
    tmp = path.with_name(path.stem + ".tmp.npz")
    retry_io(save_results, rs, tmp, what=f"write {path.name}")
    retry_io(os.replace, tmp, path)
    return rs


# ------------------------------------------------------------------ joint denoising
def _frame(runner, coords_ref, A_ref, A, rgba=None, cond=None):
    c, inv, first, inside = _carry(coords_ref, A_ref, A)
    if cond is None:
        slat_input, _ = runner._preprocess(rgba, runner.slat_preprocessor)
        with torch.autocast(device_type="cuda", dtype=runner.dtype):
            cond = runner.slat_emb(**slat_input)
    cb = torch.cat([torch.zeros_like(c[:, :1]), c], 1).int().cpu().numpy()
    return {"cond": cond, "cb": cb, "inv": inv, "first": first, "inside": inside}


@torch.no_grad()
def joint_denoise(runner, struct, frames, weights_at, seed=42) -> ViewModel:
    """frames: dicts from _frame (each a generator in its own canonical cube, with its condition);
    weights_at(i, n) -> (F, M) per-voxel frame weights of step i of n (normalised here, a frame whose cube
    does not contain the voxel gets 0). One shared latent, one Euler step per step with the fused velocity."""
    gen, dev = runner.slat_gen, runner.device
    coords_ref = torch.argwhere(struct.active)
    M = len(coords_ref)
    inside = torch.stack([f["inside"] for f in frames]).float()
    with dev:
        t_seq = gen._prepare_t().to(coords_ref.device)
        n = len(t_seq) - 1
        torch.manual_seed(seed)
        x = torch.randn(M, 8, device=coords_ref.device)
        for i, (t0, t1) in enumerate(zip(t_seq[:-1], t_seq[1:])):
            W = weights_at(i, n) * inside
            W = W / W.sum(0, keepdim=True).clamp_min(1e-12)
            v = torch.zeros_like(x)
            for j, f in enumerate(frames):
                if not bool((W[j] > 0).any()):
                    continue
                with torch.autocast(device_type="cuda", dtype=runner.dtype):
                    vj = gen._generate_dynamics(x[f["first"]][None], t0, f["cond"], f["cb"])[0].float()
                v += W[j][:, None] * vj[f["inv"]]
            x = x + float(t1 - t0) * v
    feats = x * runner.slat_std + runner.slat_mean
    feat = torch.zeros_like(struct.feat)
    feat[:, coords_ref[:, 0], coords_ref[:, 1], coords_ref[:, 2]] = feats.T
    return ViewModel(occ=struct.occ, feat=feat, affine=struct.affine, cams=struct.cams, residual=struct.residual,
                     members=struct.members)


def onehot(idx, F):
    return torch.nn.functional.one_hot(idx, F).T.float()


def variants(runner, models, rgbas, names=None):
    """name -> fused ViewModel (all variants, or only `names`)."""
    struct = fuse(models)
    used = struct.used
    F = len(used)
    rgba_of = {id(m): r for m, r in zip(models, rgbas)}
    ref = min(range(F), key=lambda j: used[j].residual)
    act = struct.active.view(-1)
    coords_ref = torch.argwhere(struct.active)
    M = len(coords_ref)
    seen = struct.seen[act]
    W_vis = struct.weights[:, act]
    W_uni = torch.ones(F, M, device=W_vis.device)
    with runner.device:
        frames = [_frame(runner, coords_ref, struct.affine, m.affine, rgba_of[id(m)]) for m in used]
    inside = torch.stack([f["inside"] for f in frames]).float()
    # unseen voxels: the view whose cameras are nearest (and whose cube contains the voxel)
    L = (coords_ref.float() + 0.5) / RES - 0.5
    A = torch.as_tensor(struct.affine, dtype=torch.float32, device=L.device)
    X = L @ A[:3, :3].T + A[:3, 3]
    d = torch.stack([torch.stack([(X - torch.as_tensor(c.center, dtype=torch.float32, device=X.device)).norm(dim=1)
                                  for c in m.cams]).min(0).values for m in used])
    d = torch.where(inside > 0, d, torch.full_like(d, float("inf")))
    W_near_unseen = onehot(d.argmin(0), F)
    W_k1 = torch.where(seen[None], onehot((W_vis * inside).argmax(0), F), W_uni)
    W_vnear = torch.where(seen[None], W_vis, W_near_unseen)
    W_ref = onehot(torch.full((M,), ref, device=W_vis.device), F)

    out = {"posthoc": struct}
    t = {}

    def run(name, frames_, fn, seed=42):
        if names is not None and name not in names:
            return
        t0 = time.time()
        out[name] = joint_denoise(runner, struct, frames_, fn, seed)
        t[name] = round(time.time() - t0, 1)

    run("ref_only", frames, lambda i, n: W_ref)
    run("vis", frames, lambda i, n: W_vis)
    run("uniform", frames, lambda i, n: W_uni)
    run("vis_k1", frames, lambda i, n: W_k1)
    run("vis_near", frames, lambda i, n: W_vnear)
    run("sched40", frames, lambda i, n: W_uni if i < 0.4 * n else W_vis)
    order = [ref] + [j for j in range(F) if j != ref]
    run("stochastic", frames, lambda i, n: onehot(torch.full((M,), order[i % F], device=W_vis.device), F))
    cat = _frame(runner, coords_ref, struct.affine, struct.affine, cond=torch.cat([f["cond"] for f in frames], 1))
    run("concat", [cat], lambda i, n: torch.ones(1, M, device=W_vis.device))
    run("vis_s7", frames, lambda i, n: W_vis, seed=7)
    return out, t, ref, {"active": M, "seen": int(seen.sum()), "views_used": F}


def evaluate(runner, model, ev_views, gt, in_views, gt_in):
    _, rgb, alpha = render_views(runner, model, ev_views, 256)
    m = image_metrics(rgb, alpha, *gt)
    _, rgb_in, alpha_in = render_views(runner, model, in_views, 256)
    m_in = image_metrics(rgb_in, alpha_in, *gt_in)
    r = {k: round(float(np.mean(v)), 4) for k, v in m.items()}
    r["psnr_views"] = [round(x, 2) for x in m["psnr"]]
    r["psnr_in"] = round(float(np.mean(m_in["psnr"])), 4)
    return r, rgb[:3].cpu().numpy()


def sheet(rows, names, path):
    img = (np.clip(np.concatenate([np.concatenate(list(r), 1) for r in rows], 0), 0, 1) * 255).astype(np.uint8)
    img = np.ascontiguousarray(img)
    for i, name in enumerate(names):
        cv2.putText(img, name, (4, 256 * i + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 0, 0), 1)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    retry_io(write_atomic, path, buf.tobytes(), "wb", what=f"write {path.name}")


def process(src, runner, obj, out):
    """All variants of one object -> (row, sheet rows, sheet names). Reads the shared disk; the caller
    retries the whole object on an I/O error."""
    rs = prepare(src, obj, runner, None, out)
    vids = [r.vid for r in rs]
    _, evals = split(src, obj, vids)
    rec = src.load(obj, vids + evals)
    inp = [rec.view(v) for v in vids]
    ev = [rec.view(v) for v in evals]
    gt, gt_in = gt_tensors(ev, 256), gt_tensors(inp, 256)
    models = [r.to_model(v) for r, v in zip(rs, inp)]
    row = {"obj": obj, "vids": vids, "evals": evals, "singles": {}}
    imgs = {}
    for v, m in zip(vids, models):
        row["singles"][v], imgs[f"single_{v}"] = evaluate(runner, m, ev, gt, inp, gt_in)
    fused, row["time_s"], ref, row["struct"] = variants(runner, models, [v.rgba for v in inp])
    row["ref_vid"] = fused["posthoc"].used[ref].members[0]
    row["variants"] = list(fused)
    for name, m in fused.items():
        row[name], imgs[name] = evaluate(runner, m, ev, gt, inp, gt_in)
    best = max(vids, key=lambda v: row["singles"][v]["psnr"])
    row["best_vid"] = best
    imgs["best_single"], imgs["ref_single"] = imgs[f"single_{best}"], imgs[f"single_{row['ref_vid']}"]
    names = [s for s in SHEET_VARIANTS if s in imgs]
    return row, [gt[0][:3].cpu().numpy()] + [imgs[s] for s in names], \
        ["GT"] + [f"{s} {row[s]['psnr']:.2f}" if s in row else s for s in names]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--n-objects", type=int, default=20)
    a = ap.parse_args()
    out = Path(a.out)
    for d in ("rows", "sheets", "prep"):
        retry_io((out / d).mkdir, parents=True, exist_ok=True)
    k, n = map(int, a.shard.split("/"))
    torch.set_grad_enabled(False)
    src = get_source("abo")
    objs = retry_io(lambda: cached_objects(CACHE, src.list_objects("val")), what="list objects")[: a.n_objects][k::n]
    exists = lambda p: retry_io(p.exists, what=f"stat {p.name}")

    from sam3d2gs.sam3d.runner import Sam3DRunner
    runner = retry_io(Sam3DRunner, what="load SAM 3D")
    todo = [o for o in objs if not exists(out / "prep" / f"{o}.npz")]
    if todo:
        from sam3d2gs.depth.da3 import DA3Depth
        da3 = retry_io(DA3Depth, what="load DA3")
        for obj in todo:
            retry_io(prepare, src, obj, runner, da3, out, what=f"prepare {obj}")
            print(f"prepared {obj}", flush=True)
        del da3
        torch.cuda.empty_cache()

    failed = []
    for i, obj in enumerate(objs):
        row_path = out / "rows" / f"{obj}.json"
        if exists(row_path):
            continue
        t0 = time.time()
        try:
            row, rows, names = retry_io(process, src, runner, obj, out, tries=4, what=obj)
        except IO_ERRORS as e:  # leave it to the next run (the launcher restarts until every row exists)
            print(f"[{i + 1}/{len(objs)}] {obj} FAILED: {e!r}", flush=True)
            failed.append(obj)
            continue
        sheet(rows, names, out / "sheets" / f"{obj}.jpg")
        retry_io(write_atomic, row_path, json.dumps(row, indent=1), what=f"write {row_path.name}")
        s = row["singles"]
        print(f"[{i + 1}/{len(objs)}] {obj} best {s[row['best_vid']]['psnr']:.2f} ref {s[row['ref_vid']]['psnr']:.2f} "
              f"mean {np.mean([x['psnr'] for x in s.values()]):.2f} | "
              + " ".join(f"{v} {row[v]['psnr']:.2f}" for v in row["variants"]) + f" ({time.time() - t0:.0f}s) {row['time_s']}",
              flush=True)
    if failed:
        sys.exit(f"failed: {failed}")
    print("done", flush=True)


if __name__ == "__main__":
    main()
