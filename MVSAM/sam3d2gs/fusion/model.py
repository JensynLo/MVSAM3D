"""A "model" of the object and the visibility-driven fusion of several of them.

A ViewModel lives in a canonical cube (64^3, the frame SAM 3D's decoders use) placed in the world by a
similarity `affine`. A single-view model is one SAM 3D forward; a fused model has exactly the same
form, so fused models can be fused again.

fuse(models):
  0. models whose registration residual exceeds `max_residual` px are dropped (failed alignment).
  1. reference cube = the model with the smallest registration residual; every model's occupancy and
     features are resampled into it (trilinear; features weighted by occupancy).
  2. visibility: model j sees a voxel if one of its cameras does (in the image, at most `band` voxels
     behind the front surface of the carved union). Weight w_j = visible / distance^2, top-k per voxel.
  3. occupancy: seen voxels -> max (or weighted mean) over the models that see them; unseen voxels ->
     a deliberate superset the network then prunes: "vote" (mean over models >= 0.5, i.e. at least
     half of them; union for 2 models), "union", or "mean" (> 0.5); then carved by every camera's mask;
     active = > 0.5.
  4. features: seen voxels -> weighted mean over the top-k seeing views (weights also x occupancy;
     k = 1: the nearest seeing view only); unseen active voxels -> the nearest model that occupies
     the voxel ("nearest", by camera distance) or the mean of all ("mean"), + the completion
     network's correction. Inconsistent shapes across views cause blur when averaged
     and seams when selecting the nearest view.
  5. the network also says which unseen active voxels exist (keep logit; < 0 means removed, deleting the
     superset's excess). The keep head is supervised directly (engine.keep_loss: visual hull of the
     supervision views), not through the rendering: with train=True the hard decision is stored as a
     detached `keep` (multiplied into the Gaussians' opacity when decoding, exactly what inference
     does) and the logits as `keep_logit`; otherwise the removed voxels are dropped. The network-free features are kept as `feat_base`: decoding never lets
     the network make a kept voxel more transparent than they would (render.decode_model), so removing
     a voxel is the only way to take geometry away.
Assumption (to be checked, docs/plan.md 2.3): SLat features resampled across canonical frames that
differ by a cube rotation can be averaged as they are.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

from ..geometry.align import RES, similarity_parts
from ..geometry.visibility import carve, visible


def _grid_local(device) -> torch.Tensor:
    g = (torch.arange(RES, device=device, dtype=torch.float32) + 0.5) / RES - 0.5
    return torch.stack(torch.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)


@dataclass(eq=False)
class ViewModel:
    occ: torch.Tensor          # (64, 64, 64) occupancy probability
    feat: torch.Tensor         # (8, 64, 64, 64) SLat features (de-normalised), 0 where inactive
    affine: np.ndarray         # (4, 4) canonical -> world
    cams: list                 # list[Cam] the model has seen
    residual: float = 0.0      # registration residual (px); fused: min of members
    members: list = field(default_factory=list)  # input view ids
    keep: torch.Tensor | None = None  # (64, 64, 64) soft keep probability (training only)
    feat_base: torch.Tensor | None = None  # (8, 64, 64, 64) features without the network (opacity floor)

    @staticmethod
    def from_sparse(coords, feats, affine, cams, residual, members, device="cuda"):
        occ = torch.zeros((RES,) * 3, device=device)
        feat = torch.zeros((8,) + (RES,) * 3, device=device)
        c = torch.as_tensor(np.asarray(coords), dtype=torch.long, device=device)
        occ[c[:, 0], c[:, 1], c[:, 2]] = 1
        feat[:, c[:, 0], c[:, 1], c[:, 2]] = torch.as_tensor(np.asarray(feats), dtype=torch.float32, device=device).T
        return ViewModel(occ, feat, np.asarray(affine, dtype=np.float64), list(cams), float(residual), list(members))

    @property
    def active(self) -> torch.Tensor:
        return self.occ > 0.5

    def sparse(self):
        """(coords (M, 3) long, feats (M, 8)) of the active voxels."""
        c = torch.argwhere(self.active)
        return c, self.feat[:, c[:, 0], c[:, 1], c[:, 2]].T

    @property
    def vox(self) -> float:
        return similarity_parts(self.affine)[0] / RES

    def world_points(self) -> torch.Tensor:
        L = _grid_local(self.occ.device)
        A = torch.as_tensor(self.affine, dtype=torch.float32, device=L.device)
        return L @ A[:3, :3].T + A[:3, 3]


# Fusion attaches metadata to a ViewModel without changing its serialized class.
if TYPE_CHECKING:
    class FusedViewModel(ViewModel):
        used: list[ViewModel]
        seen: torch.Tensor
        weights: torch.Tensor
        stats: dict
else:
    FusedViewModel = ViewModel


def resample(m: ViewModel, X: torch.Tensor):
    """Occupancy (N,) and features (8, N) of model m at world points X."""
    Ainv = torch.as_tensor(np.linalg.inv(m.affine), dtype=torch.float32, device=X.device)
    local = X @ Ainv[:3, :3].T + Ainv[:3, 3]
    g = (2 * local)[:, [2, 1, 0]].view(1, -1, 1, 1, 3)  # voxel centres sit at normalised 2 * local
    vol = torch.cat([m.occ[None], m.feat * m.occ[None]])[None]
    s = F.grid_sample(vol, g, mode="bilinear", padding_mode="zeros", align_corners=False).view(9, -1)
    o = s[0]
    f = s[1:] / o.clamp_min(1e-6)
    return o, f


def fuse(models, k: int = 3, band: float = 1.5, net=None, ref=None, seen_occ: str = "max",
         unseen_occ: str = "vote", max_residual: float = 3.0, unseen_feat: str = "mean",
         train: bool = False) -> FusedViewModel:
    """Fuse ViewModels (any number >= 1). `ref` forces the reference cube (a ViewModel)."""
    good = [m for m in models if m.residual <= max_residual] or [min(models, key=lambda m: m.residual)]
    dropped = [v for m in models if m not in good for v in m.members]
    models = good
    ref = ref or min(models, key=lambda m: m.residual)
    dev = ref.occ.device
    X = ref.world_points()
    vox = ref.vox
    N = len(models)
    o, f = zip(*[resample(m, X) for m in models])
    o, f = torch.stack(o), torch.stack(f)  # (N, P), (N, 8, P)
    cams = [c for m in models for c in m.cams]
    kept = carve(X, vox, cams)

    # visibility of each model (any of its cameras) against the carved union's front surface
    union = (o.max(0).values > 0.5) & kept
    vis = torch.zeros_like(o, dtype=torch.bool)
    dist = torch.full_like(o, float("inf"))      # to the nearest camera that sees the voxel
    dist_any = torch.full_like(o, float("inf"))  # to the nearest camera at all
    dirs = torch.zeros(N, 3, X.shape[0], device=dev)
    for j, m in enumerate(models):
        for c in m.cams:
            cvis = visible(X, vox, c, union, band)
            cc = torch.as_tensor(c.center, dtype=torch.float32, device=dev)
            d = (cc - X).norm(dim=-1)
            vis[j] |= cvis
            dist[j] = torch.where(cvis, torch.minimum(dist[j], d), dist[j])
            dist_any[j] = torch.minimum(dist_any[j], d)
            dirs[j] += ((cc - X) / d[:, None]).T
        dirs[j] = F.normalize(dirs[j], dim=0)
    w = torch.where(vis, 1.0 / dist.clamp_min(1e-6) ** 2, torch.zeros_like(o))
    if N > k:  # keep the k largest weights per voxel
        thr = w.topk(k, dim=0).values[-1:]
        w = torch.where(w >= thr, w, torch.zeros_like(w))
    seen = w.sum(0) > 0
    occ_seen = (o * (w > 0)).max(0).values if seen_occ == "max" else (w * o).sum(0) / w.sum(0).clamp_min(1e-12)
    if unseen_occ == "union":
        occ_unseen = o.max(0).values
    elif unseen_occ == "vote":  # at least half the models (exactly half counts: >= 0.5 -> 1)
        occ_unseen = (o.mean(0) >= 0.5).float()
    else:
        occ_unseen = o.mean(0)
    occ = torch.where(seen, occ_seen, occ_unseen) * kept
    active = occ > 0.5

    wo = w * o
    f_seen = (wo[:, None] * f).sum(0) / wo.sum(0).clamp_min(1e-12)
    f_mean = (o[:, None] * f).sum(0) / o.sum(0).clamp_min(1e-12)
    near = torch.where(o > 0.05, dist_any, torch.full_like(dist_any, float("inf"))).argmin(0)  # (P,)
    f_near = f.gather(0, near.view(1, 1, -1).expand(1, 8, -1))[0]
    f_unseen = f_near if unseen_feat == "nearest" else f_mean
    feat = torch.where((wo.sum(0) > 1e-12)[None], f_seen, f_unseen)
    shape = (RES,) * 3
    keep, feat_base, n_removed, keep_soft_mean = None, None, 0, None
    unseen_act = ~seen & active
    if net is not None:
        R = torch.as_tensor(similarity_parts(ref.affine)[1].T, dtype=torch.float32, device=dev)  # world -> cube axes
        dirs_local = torch.einsum("ij,njp->nip", R, dirs)
        delta, keep_logit = net(f, o, vis.float(), dirs_local)  # (8, P), (P,)
        feat_base = feat
        feat = torch.where(unseen_act[None], f_unseen + delta, feat)
        soft = torch.sigmoid(keep_logit)
        keep = torch.where(unseen_act, soft, torch.ones_like(soft)).detach()
        keep_soft_mean = float(soft[unseen_act].mean()) if unseen_act.any() else None
        if train:  # rendering sees the hard decision; the keep head learns from engine.keep_loss
            keep = (keep >= 0.5).float()
        else:  # hard decision
            remove = active & (keep < 0.5)
            n_removed = int(remove.sum())
            active = active & ~remove
            occ = occ * ~remove
            keep = None
    feat = feat * active[None]

    out = FusedViewModel(occ=occ.view(shape), feat=feat.view((8,) + shape), affine=ref.affine.copy(), cams=cams,
                    residual=min(m.residual for m in models), members=[v for m in models for v in m.members],
                    keep=None if keep is None else (keep * active).view(shape),
                    feat_base=None if feat_base is None else (feat_base * active[None]).view((8,) + shape))
    if train and net is not None:
        out.keep_logit, out.unseen_active = keep_logit, unseen_act
    # per-voxel weight of each used model (seen: visibility top-k, normalised; unseen: uniform), for
    # fusing velocities inside the denoising loop (fusion/inloop.py)
    out.weights = torch.where(seen[None], w / w.sum(0).clamp_min(1e-12), torch.full_like(w, 1.0 / N))
    out.used = models
    out.seen = seen
    out.stats = {"seen_active": float((seen & active).sum()), "unseen_active": float((~seen & active).sum()),
                 "removed": n_removed, "dropped_views": dropped,
                 "keep_mean_unseen": keep_soft_mean if net is not None else None,
                 "removed_frac_unseen": (float((keep[unseen_act] < 0.5).float().mean()) if keep is not None and unseen_act.any()
                                         else n_removed / max(1, n_removed + int((~seen & active).sum())))}
    return out
