"""Register single-view SAM 3D structures to the view's own metric depth (3D), docs/plan.md section 10.

Measured on 160 ABO views: the voxels a view's own camera sees are accurate (median 0.4 voxel, about 1%
of the object radius, after a best-fit similarity), while the mask registration places them with a
median error of 1 voxel and cannot tell symmetric orientations apart. Here each view is instead
aligned in 3D to what its camera observed:

  P_j     the object's surface from the view's DA3 depth, masked, back-projected with the GT camera;
  for each of the 24 cube rotations Q of the canonical frame:
    the voxels visible from camera j under the decoded pose composed with Q (z-buffer),
    trimmed similarity ICP to P_j (closest points in both directions, the farthest 10% dropped,
    Umeyama closed form at every step),
    residual = mean trimmed 3D distance in voxels;
  the rotation with the smallest residual wins.

Cross-view check (orient_views_depth): a view whose best residual is still large has a wrong shape and
is dropped; the others vote on the orientation (rotations within consensus_deg); a dissenting view
switches to the candidate closest to the consensus if that costs at most slack_vox of residual,
otherwise it is dropped. All 24 candidates are kept, so switching needs no new registration.
"""

import numpy as np
import torch

from .align import (
    RES,
    apply,
    cube_rotations,
    rotation_angle,
    similarity_parts,
    voxel_centers,
)
from .camera import project
from .visibility import front_depth

DEV = "cuda"


def depth_points(view, depth: np.ndarray, max_points: int = 8000, seed: int = 0) -> torch.Tensor:
    """(N, 3) world-space surface points of the object from a z-depth map at the image resolution."""
    m = view.mask & (depth > 0) & np.isfinite(depth)
    ys, xs = np.nonzero(m)
    rng = np.random.default_rng(seed)
    k = rng.choice(len(ys), min(max_points, len(ys)), replace=False)
    ys, xs = ys[k], xs[k]
    z = depth[ys, xs]
    K = view.K
    P = np.stack([(xs - K[0, 2]) / K[0, 0] * z, (ys - K[1, 2]) / K[1, 1] * z, z], 1)
    c2w = np.linalg.inv(view.w2c)
    return torch.as_tensor(P @ c2w[:3, :3].T + c2w[:3, 3], dtype=torch.float32, device=DEV)


def _umeyama(src, dst):
    ms, md = src.mean(0), dst.mean(0)
    xs, xd = src - ms, dst - md
    U, S, Vt = torch.linalg.svd(xd.T @ xs / len(src))
    D = torch.eye(3, device=src.device)
    D[2, 2] = torch.sign(torch.det(U @ Vt))
    R = U @ D @ Vt
    s = (S * D.diagonal()).sum() / xs.pow(2).sum(1).mean()
    return s, R, md - s * R @ ms


def trimmed_sim_icp(X, P, iters: int = 30, trim: float = 0.9):
    """Similarity (s, R, t) applied on top of X that aligns it to P; returns (s, R, t, residual) with the
    residual = mean of the trimmed closest-point distances in both directions (world units)."""
    s, R, t = torch.tensor(1.0, device=X.device), torch.eye(3, device=X.device), torch.zeros(3, device=X.device)

    def pairs(cur):
        d = torch.cdist(cur, P)
        dxp, ixp = d.min(1)
        dpx, ipx = d.min(0)
        kx, kp = dxp <= torch.quantile(dxp, trim), dpx <= torch.quantile(dpx, trim)
        return dxp, ixp, dpx, ipx, kx, kp

    for _ in range(iters):
        dxp, ixp, dpx, ipx, kx, kp = pairs(s * X @ R.T + t)
        s, R, t = _umeyama(torch.cat([X[kx], X[ipx[kp]]]), torch.cat([P[ixp[kx]], P[kp]]))
    dxp, _, dpx, _, kx, kp = pairs(s * X @ R.T + t)
    return s, R, t, float((dxp[kx].mean() + dpx[kp].mean()) / 2)


def visible_voxels(X: torch.Tensor, vox: float, cam, band: float = 1.5) -> torch.Tensor:
    """Voxels within `band` voxels of the front surface as seen by cam (inside its image)."""
    zb = front_depth(X, vox, cam)
    u, v, z = project(X, cam.K, cam.w2c)
    inside = (u >= -0.5) & (u <= cam.res - 0.5) & (v >= -0.5) & (v <= cam.res - 0.5) & (z > 0)
    ui, vi = u.round().long().clamp(0, cam.res - 1), v.round().long().clamp(0, cam.res - 1)
    return inside & (z <= zb[vi, ui] + (0.5 + band) * vox)


def register_depth(coords, base_affine: np.ndarray, cam, P: torch.Tensor, rotations=None, n_vox: int = 3000,
                   iters: int = 30, seed: int = 0) -> dict:
    """All candidates {k: (residual_voxels, affine)} for the cube rotations k (default all 24)."""
    rots = cube_rotations()
    loc = voxel_centers(np.asarray(coords))
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = {}
    for k in rotations if rotations is not None else range(len(rots)):
        Q = np.eye(4)
        Q[:3, :3] = rots[k]
        A0 = base_affine @ Q
        vox = similarity_parts(A0)[0] / RES
        X = torch.as_tensor(apply(A0, loc), dtype=torch.float32, device=DEV)
        Xv = X[visible_voxels(X, vox, cam)]
        if len(Xv) < 20:
            out[k] = (float("inf"), A0)
            continue
        Xv = Xv[torch.randperm(len(Xv), generator=g)[:n_vox].to(DEV)]
        s, R, t, res = trimmed_sim_icp(Xv, P, iters)
        S = np.eye(4)
        S[:3, :3], S[:3, 3] = (s * R).cpu().double().numpy(), t.cpu().double().numpy()
        out[k] = (res / (float(s) * vox), S @ A0)
    return out


def orient_views_depth(coords_list, bases, cams, Ps, max_shape_vox: float = 2.0, consensus_deg: float = 30.0,
                       slack_vox: float = 0.3):
    """Per view (affine, residual_voxels, cube_rot, status) with status inlier | realigned | outlier."""
    cands = [register_depth(c, b, cam, P) for c, b, cam, P in zip(coords_list, bases, cams, Ps)]
    best = [min(c.items(), key=lambda kv: kv[1][0]) for c in cands]  # (k, (res, A))
    n = len(cands)
    ok = [best[i][1][0] <= max_shape_vox for i in range(n)]
    Rs = [similarity_parts(best[i][1][1])[1] for i in range(n)]
    agree = np.array([[ok[i] and ok[j] and rotation_angle(Rs[i], Rs[j]) <= consensus_deg for j in range(n)]
                      for i in range(n)])
    out = []
    if not any(ok):  # nothing trustworthy: keep the best-fitting view only
        keep = int(np.argmin([b[1][0] for b in best]))
        return [(b[1][1], b[1][0], b[0], "inlier" if i == keep else "outlier") for i, b in enumerate(best)]
    support = agree.sum(1) - np.array([b[1][0] for b in best]) * 1e-3
    anchor = int(np.argmax(support))
    for i in range(n):
        k, (res, A) = best[i]
        if not ok[i]:
            out.append((A, res, k, "outlier"))
        elif agree[anchor, i]:
            out.append((A, res, k, "inlier"))
        else:
            kk, (res2, A2) = min(cands[i].items(), key=lambda kv: rotation_angle(similarity_parts(kv[1][1])[1], Rs[anchor]))
            if res2 <= res + slack_vox and res2 <= max_shape_vox \
                    and rotation_angle(similarity_parts(A2)[1], Rs[anchor]) <= consensus_deg:
                out.append((A2, res2, kk, "realigned"))
            else:
                out.append((A, res, k, "outlier"))
    return out
