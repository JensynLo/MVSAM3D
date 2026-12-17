"""Direction B (docs/plan.md 8): fuse the SLat (stage 2) denoising of several views on ONE shared latent.

There is a single latent: 8 dims per active voxel of the fused structure in the reference cube
(fuse(), no network). Its initial noise is drawn once. Every Euler step:
  1. the shared latent is carried into each view's own canonical cube (reference voxel -> world -> the
     view's voxel; when several reference voxels land in one view voxel, the first one is used);
  2. each view's SLat generator, conditioned on its own image, predicts the velocity (same CFG and
     time schedule as the reference pipeline);
  3. the velocities are carried back and averaged per voxel with weights: seen voxels by visibility
     (fuse's top-k weights), unseen voxels uniformly ("vis"); or uniformly everywhere ("uniform").
     A view whose cube does not contain the voxel gets weight 0 there;
  4. the shared latent takes one Euler step with the fused velocity.
All views therefore denoise the same object instead of generating their own.
"""

import itertools

import numpy as np
import torch

from ..geometry.align import RES
from .model import ViewModel, fuse


def _carry(coords_ref, A_ref, A_view):
    """Reference voxels (M, 3) -> the view's voxels. Returns (view coords (Mv, 3), inverse map (M,)
    from reference voxel to view voxel, first reference voxel of each view voxel (Mv,), inside (M,))."""
    dev = coords_ref.device
    L = (coords_ref.float() + 0.5) / RES - 0.5
    T = torch.as_tensor(np.linalg.inv(A_view) @ A_ref, dtype=torch.float32, device=dev)
    idx = torch.floor((L @ T[:3, :3].T + T[:3, 3] + 0.5) * RES).long()
    inside = ((idx >= 0) & (idx < RES)).all(1)
    idx = idx.clamp(0, RES - 1)
    key = (idx[:, 0] * RES + idx[:, 1]) * RES + idx[:, 2]
    uniq, inv = torch.unique(key, return_inverse=True)
    first = torch.full((len(uniq),), len(key), dtype=torch.long, device=dev)
    first.scatter_reduce_(0, inv, torch.arange(len(key), device=dev), reduce="amin")
    coords = torch.stack([uniq // (RES * RES), (uniq // RES) % RES, uniq % RES], 1)
    return coords, inv, first, inside


def prepare_frame(runner, coords_ref, A_ref, A, rgba=None, cond=None):
    c, inv, first, inside = _carry(coords_ref, A_ref, A)
    if cond is None:
        slat_input, _ = runner._preprocess(rgba, runner.slat_preprocessor)
        with torch.autocast(device_type="cuda", dtype=runner.dtype):
            cond = runner.slat_emb(**slat_input)
    cb = torch.cat([torch.zeros_like(c[:, :1]), c], 1).int().cpu().numpy()
    return {"cond": cond, "cb": cb, "inv": inv, "first": first, "inside": inside}


@torch.no_grad()
def slat_inloop(runner, models, rgbas, weighting="vis", seed=42, **fuse_kw) -> ViewModel:
    """models: single-view ViewModels; rgbas: their (H, W, 4) inputs (image + mask), same order.
    Returns a ViewModel on the fused structure whose SLat was denoised jointly."""
    struct = fuse(models, **fuse_kw)
    used = struct.used
    rgba_of = {id(m): r for m, r in zip(models, rgbas)}
    act = struct.active.view(-1)
    coords_ref = torch.argwhere(struct.active)
    M, N = len(coords_ref), len(used)
    W = struct.weights[:, act] if weighting == "vis" else torch.full((N, M), 1.0 / N, device=coords_ref.device)

    with runner.device:
        frames = [prepare_frame(runner, coords_ref, struct.affine, m.affine, rgba_of[id(m)]) for m in used]
    out = joint_denoise(runner, struct, frames, W, seed, coords_ref=coords_ref)
    out.stats = {**struct.stats, "inloop_voxels": M, "weighting": weighting}
    return out


@torch.no_grad()
def joint_denoise(runner, struct, frames, weights_at, seed=42, *, coords_ref=None) -> ViewModel:
    """Integrate a shared latent using fixed weights or an experimental per-step policy."""
    if coords_ref is None:
        coords_ref = torch.argwhere(struct.active)
    gen = runner.slat_gen
    M = len(coords_ref)
    inside = torch.stack([frame["inside"] for frame in frames])

    def normalize(w):
        masked = w * inside
        return masked / masked.sum(0, keepdim=True).clamp_min(1e-12)

    with runner.device:
        scheduled = callable(weights_at)
        if not scheduled:
            W = normalize(weights_at)
        # same schedule and dynamics as the generator's own generate_iter (FlowMatching; ShortCut adds d)
        if hasattr(gen, "_prepare_t_and_d"):
            t_seq, d = gen._prepare_t_and_d()
            dyn = lambda xx, t, cond, cb: gen._generate_dynamics(xx, t, d, cond, cb)
        else:
            t_seq = gen._prepare_t().to(coords_ref.device)
            dyn = lambda xx, t, cond, cb: gen._generate_dynamics(xx, t, cond, cb)
        torch.manual_seed(seed)
        x = torch.randn(M, 8, device=coords_ref.device)  # the one shared latent
        for i, (t0, t1) in enumerate(itertools.pairwise(t_seq)):
            if scheduled:
                W = normalize(weights_at(i, len(t_seq) - 1))
            v = torch.zeros_like(x)
            for j, frame in enumerate(frames):
                if scheduled and not bool((W[j] > 0).any()):
                    continue
                with torch.autocast(device_type="cuda", dtype=runner.dtype):
                    vj = dyn(x[frame["first"]][None], t0, frame["cond"], frame["cb"])[0].float()
                v += W[j][:, None] * vj[frame["inv"]]
            x = x + float(t1 - t0) * v
    feats = x * runner.slat_std + runner.slat_mean
    feat = torch.zeros_like(struct.feat)
    feat[:, coords_ref[:, 0], coords_ref[:, 1], coords_ref[:, 2]] = feats.T
    out = ViewModel(occ=struct.occ, feat=feat, affine=struct.affine, cams=struct.cams, residual=struct.residual,
                    members=struct.members)
    return out
