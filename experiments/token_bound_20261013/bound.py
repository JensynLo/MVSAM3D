"""Upper bounds for a "fuse n views' condition tokens into one token set" network (docs/plan.md 14).

Same 20 val objects, 6 one-sided inputs and 9 held-out views as experiments/inloop_variants_20261013.
Structure: stage 1 denoised jointly (one shared shape latent, joint_s1), orient "own", fuse() occupancy.
On that structure:

  enc_all      target SLat: DINOv2 features of all 32 ABO renders averaged per voxel -> SAM 3D's
               slat_encoder (TRELLIS-style). Decoded, it is the ceiling of any stage-2 method here.
  enc_all_ln   the same with layer-normed DINO tokens (which convention the encoder was trained with
               is not documented; the better one is the target)
  enc_inputs   the same from the 6 input images only (no generation at all)
  ref          stage 2 sampled with the reference view's tokens (25 steps, CFG as the reference code)
  concat       stage 2 sampled with all input views' tokens concatenated
  opt          stage 2 sampled with ONE token set (shape of a single view's) optimised directly for the
               flow-matching loss towards the target SLat, starting from the reference view's tokens.
               If even freely optimised tokens cannot get close to enc_all, no fusion network can.

Also the flow-matching loss towards the target (fixed held-out (t, noise) pairs) of every input view's
tokens, of concat, of the optimised tokens and of the zero (unconditional) tokens.

python bound.py --shard 0/2 --out /data/datasets/jinsen/SAM3D2GS/runs/token_bound_20261013
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "inloop_variants_20261013"))

import numpy as np
import torch
import torch.nn.functional as F
from run import (  # inloop_variants_20261013/run.py
    CACHE,
    evaluate,
    sheet,
    split,
)

from sam3d2gs.data import get_source
from sam3d2gs.data.cache import cached_objects, pool_path
from sam3d2gs.depth.da3 import backproject
from sam3d2gs.engine import gt_tensors
from sam3d2gs.fusion.inloop import joint_denoise, prepare_frame
from sam3d2gs.fusion.model import ViewModel, fuse
from sam3d2gs.geometry.align import MaskSet, pose_to_affine, register
from sam3d2gs.geometry.camera import Cam
from sam3d2gs.pipeline import load_results
from sam3d2gs.utils import IO_ERRORS, retry_io, write_atomic

SHEET = ("enc_all", "enc_all_ln", "enc_inputs", "ref", "concat", "opt")


def shared_structure(runner, da3, inp, vids):
    """Joint stage 1 -> registered single-view models (no SLat) -> fused structure; index of the reference."""
    from joint_s1 import stage1_joint
    pms = [runner.pointmap_from_cv(backproject(d, v.K)) for d, v in zip(da3(inp), inp)]
    s1s = stage1_joint(runner, [v.rgba for v in inp], pms, seed=42)
    masks = MaskSet(inp)
    models = []
    for vid, v, s1 in zip(vids, inp, s1s):
        base = pose_to_affine(s1["rotation"], s1["translation"], s1["scale"], v.w2c)
        affine, res, _ = register(s1["coords"], base, masks, rotations=[0])
        models.append(ViewModel.from_sparse(s1["coords"], np.zeros((len(s1["coords"]), 8), np.float32), affine,
                                            [Cam.from_view(vid, v, 256)], res, [vid]))
    struct = fuse(models)
    ref = min(range(len(struct.used)), key=lambda j: struct.used[j].residual)
    return struct, struct.used[ref].members[0]


def with_feats(struct, coords, feats) -> ViewModel:
    feat = torch.zeros_like(struct.feat)
    feat[:, coords[:, 0], coords[:, 1], coords[:, 2]] = feats.T.float()
    return ViewModel(occ=struct.occ, feat=feat, affine=struct.affine, cams=struct.cams, residual=struct.residual,
                     members=struct.members)


class Flow:
    """The frozen stage-2 generator as a conditional velocity field on one structure."""

    def __init__(self, runner, coords, target):
        self.runner, self.coords = runner, coords
        self.net = runner.slat_gen.reverse_fn.backbone
        self.scale = float(runner.slat_gen.time_scale)
        self.cb = torch.cat([torch.zeros_like(coords[:, :1]), coords], 1).int().cpu().numpy()
        self.x1 = ((target - runner.slat_mean) / runner.slat_std).float()  # normalised target

    def pairs(self, n, seed, sampler="lognorm"):
        """(t, noise) pairs. "lognorm": the generator's training sampler, lognorm(-1, 1), mostly noisy t;
        "uniform": every noise level equally (the optimisation; lognorm neglected t > 0.6, job 12119)."""
        g = torch.Generator(device="cpu").manual_seed(seed)
        t = torch.rand(n, generator=g) if sampler == "uniform" else torch.sigmoid(torch.randn(n, generator=g) - 1.0)
        noise = torch.randn((n,) + tuple(self.x1.shape), generator=g)
        return t, noise

    def losses(self, cond, t, noise) -> list:
        """Flow matching (rectified flow, x_t = (1 - t) noise + t x1, v = x1 - noise), one per pair."""
        out = []
        for ti, ni in zip(t, noise):
            ni = ni.to(self.x1.device)
            xt = (1 - ti) * ni + ti * self.x1
            with torch.autocast(device_type="cuda", dtype=self.runner.dtype):
                v = self.net(xt[None], torch.tensor(float(ti) * self.scale, device=xt.device), cond, self.cb)[0]
            out.append(F.mse_loss(v.float(), self.x1 - ni))
        return out

    def loss(self, cond, t, noise):
        return sum(self.losses(cond, t, noise)) / len(t)

    def report(self, cond, t, noise) -> dict:
        """Held-out loss, overall and by noise level (t < 0.25 mostly noise, t > 0.6 mostly signal)."""
        ls = torch.tensor([float(x) for x in self.losses(cond, t, noise)])
        r = {"all": float(ls.mean())}
        for name, lo, hi in (("t<0.25", 0, 0.25), ("0.25-0.6", 0.25, 0.6), ("t>0.6", 0.6, 1.01)):
            m = (t >= lo) & (t < hi)
            r[name] = float(ls[m].mean()) if m.any() else None
        return {k: (round(v, 5) if v is not None else None) for k, v in r.items()}


def set_checkpointing(module, on: bool):
    """Recompute the generator's block activations in backward (the 24 GB cards cannot hold them)."""
    for m in module.modules():
        if hasattr(m, "use_checkpoint"):
            m.use_checkpoint = on


def optimise_tokens(flow, init, steps, lr, batch=2, seed=0, sampler="uniform"):
    tok = init.detach().clone().float().requires_grad_(True)
    opt = torch.optim.Adam([tok], lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.5 * (1 + math.cos(math.pi * i / steps)))
    curve = []
    set_checkpointing(flow.net, True)
    try:
        for i in range(steps):
            t, noise = flow.pairs(batch, seed * 100003 + i, sampler)
            opt.zero_grad(set_to_none=True)
            total = 0.0
            for ti, ni in zip(t, noise):  # one graph at a time
                with torch.enable_grad():
                    loss = flow.loss(tok, ti[None], ni[None]) / batch
                    loss.backward()
                total += float(loss)
            opt.step()
            sched.step()
            curve.append(total)
    finally:
        set_checkpointing(flow.net, False)
    return tok.detach(), curve


def process(src, runner, da3, enc, dino, obj, a):
    from sam3d2gs.sam3d.encoder import encode, voxel_features
    pool = [r.vid for r in load_results(pool_path(CACHE, obj))]
    vids, evals = split(src, obj, pool)
    n_all = len(src.cameras(obj)[1])
    rec = src.load(obj, list(range(n_all)))
    inp, ev = [rec.view(v) for v in vids], [rec.view(v) for v in evals]
    gt, gt_in = gt_tensors(ev, 256), gt_tensors(inp, 256)
    row = {"obj": obj, "vids": vids, "evals": evals}
    t0 = time.time()
    da3.net.to("cuda")
    struct, ref_vid = shared_structure(runner, da3, inp, vids)
    da3.net.to("cpu")  # room for the backward pass through the generator
    torch.cuda.empty_cache()
    coords = torch.argwhere(struct.active)
    row.update(ref_vid=int(ref_vid), voxels=len(coords), t_struct=round(time.time() - t0, 1))
    out, imgs = {}, {}

    # targets: encoded from images
    t0 = time.time()
    all_views = rec.views
    targets = {"enc_all": encode(enc, coords, voxel_features(dino, coords, struct.affine, all_views, False)),
               "enc_all_ln": encode(enc, coords, voxel_features(dino, coords, struct.affine, all_views, True)),
               "enc_inputs": encode(enc, coords, voxel_features(dino, coords, struct.affine, inp, a.layernorm))}
    row["t_encode"] = round(time.time() - t0, 1)
    for k, f in targets.items():
        out[k] = with_feats(struct, coords, f)
    target = targets["enc_all_ln" if a.layernorm else "enc_all"]
    flow = Flow(runner, coords, target)

    # condition tokens
    with runner.device:
        conds = {v: prepare_frame(runner, coords, struct.affine, struct.affine, view.rgba)["cond"] for v, view in zip(vids, inp)}
    cat = torch.cat([conds[v] for v in vids], 1)
    held = flow.pairs(a.eval_pairs, seed=12345)
    fm = {f"view_{v}": flow.report(c, *held) for v, c in conds.items()}
    fm["concat"] = flow.report(cat, *held)
    fm["zeros"] = flow.report(torch.zeros_like(conds[ref_vid]), *held)

    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    tok, curve = optimise_tokens(flow, conds[ref_vid], a.steps, a.lr, a.batch, sampler=a.t_sampler)
    row["t_opt"] = round(time.time() - t0, 1)
    row["opt_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    fm["opt"] = flow.report(tok, *held)
    row["fm_loss"] = fm
    row["opt_curve"] = [round(float(np.mean(curve[i:i + 10])), 5) for i in range(0, len(curve), 10)]
    row["tok_change"] = round(float((tok - conds[ref_vid].float()).norm() / conds[ref_vid].float().norm()), 4)

    # sampled with each token set (one frame: the reference cube, identity carry)
    ones = lambda i, n: torch.ones(1, len(coords), device=coords.device)
    t0 = time.time()
    for name, c in (("ref", conds[ref_vid]), ("concat", cat), ("opt", tok.to(conds[ref_vid].dtype))):
        with runner.device:
            fr = prepare_frame(runner, coords, struct.affine, struct.affine, cond=c)
        out[name] = joint_denoise(runner, struct, [fr], ones, seed=42)
    row["t_sample"] = round(time.time() - t0, 1)

    for name, m in out.items():
        row[name], imgs[name] = evaluate(runner, m, ev, gt, inp, gt_in)
    names = [n for n in SHEET if n in imgs]
    return row, [gt[0][:3].cpu().numpy()] + [imgs[n] for n in names], ["GT"] + [f"{n} {row[n]['psnr']:.2f}" for n in names]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--n-objects", type=int, default=20)
    ap.add_argument("--layernorm", type=int, default=0,
                    help="target = encoder of layer-normed DINO tokens (1 broke the geometry: mask IoU 0.74 vs 0.93, job 12119)")
    ap.add_argument("--t-sampler", default="uniform", choices=["uniform", "lognorm"], help="t during the token optimisation")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--batch", type=int, default=2, help="(t, noise) pairs per optimisation step")
    ap.add_argument("--eval-pairs", type=int, default=24)
    a = ap.parse_args()
    out = Path(a.out)
    for d in ("rows", "sheets"):
        retry_io((out / d).mkdir, parents=True, exist_ok=True)
    retry_io(write_atomic, out / "args.json", json.dumps(vars(a), indent=1))
    k, n = map(int, a.shard.split("/"))
    torch.set_grad_enabled(False)
    src = get_source("abo")
    objs = retry_io(lambda: cached_objects(CACHE, src.list_objects("val")), what="list objects")[: a.n_objects][k::n]
    from sam3d2gs.depth.da3 import DA3Depth
    from sam3d2gs.sam3d.encoder import find_dino, load_encoder
    from sam3d2gs.sam3d.runner import Sam3DRunner
    runner = retry_io(Sam3DRunner, what="load SAM 3D")
    da3 = retry_io(DA3Depth, what="load DA3")
    enc = retry_io(load_encoder, what="load SLat encoder")
    dino = find_dino(runner.slat_emb)
    failed = []
    for i, obj in enumerate(objs):
        row_path = out / "rows" / f"{obj}.json"
        if retry_io(row_path.exists):
            continue
        t0 = time.time()
        try:
            row, rows, names = retry_io(process, src, runner, da3, enc, dino, obj, a, tries=4, what=obj)
        except IO_ERRORS as e:
            print(f"[{i + 1}/{len(objs)}] {obj} FAILED: {e!r}", flush=True)
            failed.append(obj)
            continue
        sheet(rows, names, out / "sheets" / f"{obj}.jpg")
        retry_io(write_atomic, row_path, json.dumps(row, indent=1), what=f"write {row_path.name}")
        fm = {k: v["all"] for k, v in row["fm_loss"].items()}
        views = [fm[f"view_{v}"] for v in row["vids"]]
        print(f"[{i + 1}/{len(objs)}] {obj} | " + " ".join(f"{n} {row[n]['psnr']:.2f}" for n in SHEET)
              + f" | fm: views {min(views):.4f}-{max(views):.4f} concat {fm['concat']:.4f} opt {fm['opt']:.4f} "
              f"zeros {fm['zeros']:.4f} | tok change {row['tok_change']} ({time.time() - t0:.0f}s)", flush=True)
    if failed:
        sys.exit(f"failed: {failed}")
    print("done", flush=True)


if __name__ == "__main__":
    main()
