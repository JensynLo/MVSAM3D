"""Choose each view's canonical orientation by appearance across all input views (docs/plan.md 11).

Silhouettes and depth cannot tell the orientations of a symmetric object apart, but the colours can: a
view whose generation is placed rotated (say the cabinet's drawers turned to the back) disagrees with
the photos of the other input cameras. The more input views, the more of the object they cover and the
less a wrong orientation can hide.

Per view j:
  1. geometric candidates: mask registration against all input masks for every cube rotation (one
     batched optimisation); rotations within `mask_slack_px` of the best mask residual are candidates;
  2. its own SLat is decoded once (canonical cube); each candidate placement is rendered into every
     input camera and scored by PSNR against the photos inside the masks;
  3. SAM's own orientation (cube rotation 0, consistent with the view's photo by construction) is kept
     unless another candidate is better by more than `switch_db`;
  4. a view whose best score is `outlier_db` below the median of the views has a wrong generation and
     is dropped (status "outlier").
"""

import numpy as np
import torch

from ..metrics import targets
from ..render import render, to_world
from .align import MaskSet, register


@torch.no_grad()
def orient_views_appearance(runner, coords_list, feats_list, bases, views, res: int = 128,
                            mask_slack_px: float = 1.0, switch_db: float = 0.3, outlier_db: float = 3.0):
    """Returns per view (affine, mask_residual_px, cube_rot, status, psnr) with status
    inlier (SAM's own orientation kept) | realigned (switched by appearance) | outlier."""
    masks = MaskSet(views)
    gt_rgb, gt_mask = targets(views, res)
    gt_rgb, gt_mask = gt_rgb.cuda(), gt_mask.cuda()
    Ks, w2cs, W = [v.K for v in views], [v.w2c for v in views], views[0].image.shape[1]
    chosen = []
    for coords, feats, base in zip(coords_list, feats_list, bases):
        cands = register(coords, base, masks, return_all=True)
        best_mask = min(c[1] for c in cands)
        c = torch.as_tensor(np.asarray(coords), dtype=torch.long, device="cuda")
        g_can = runner.decode(c, torch.as_tensor(np.asarray(feats, dtype=np.float32), device="cuda"))
        scored = []
        for A, mres, k in cands:
            if mres > best_mask + mask_slack_px:
                continue
            rgb, alpha = render(to_world(g_can, A), Ks, w2cs, res, W)
            m = (gt_mask | (alpha > 0.5)).unsqueeze(-1)
            mse = (((rgb - gt_rgb) ** 2) * m).sum() / (m.sum() * 3).clamp_min(1)
            scored.append((float(-10 * torch.log10(mse.clamp_min(1e-10))), A, mres, k))
        own = [x for x in scored if x[3] == 0]
        top = max(scored, key=lambda x: x[0])
        if own and top[0] - own[0][0] <= switch_db:
            psnr, A, mres, k = own[0]
            status = "inlier"
        else:
            psnr, A, mres, k = top
            status = "inlier" if k == 0 else "realigned"
        chosen.append([A, mres, k, status, psnr])
    med = float(np.median([x[4] for x in chosen]))
    for x in chosen:
        if x[4] < med - outlier_db:
            x[3] = "outlier"
    return [tuple(x) for x in chosen]
