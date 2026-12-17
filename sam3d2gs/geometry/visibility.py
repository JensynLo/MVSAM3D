"""Mask carving and per-camera visibility of world points (voxel centres), with `Cam`s."""

import cv2
import numpy as np
import torch

from .camera import project


def _inside(u, v, z, res):
    return (u >= -0.5) & (u <= res - 0.5) & (v >= -0.5) & (v <= res - 0.5) & (z > 0)


def carve(X: torch.Tensor, vox: float, cams) -> torch.Tensor:
    """(N,) bool: kept by every camera's mask (conservative: voxel circumsphere against the mask's
    distance transform). Points outside a camera's image are not carved by it."""
    keep = torch.ones(len(X), dtype=torch.bool, device=X.device)
    for c in cams:
        dt = torch.as_tensor(cv2.distanceTransform((~c.mask).astype(np.uint8), cv2.DIST_L2, 5), device=X.device)
        u, v, z = project(X, c.K, c.w2c)
        ui, vi = u.round().long().clamp(0, c.res - 1), v.round().long().clamp(0, c.res - 1)
        r_px = c.K[0, 0] * vox * 0.8660254 / z.clamp_min(1e-6)
        keep &= ~_inside(u, v, z, c.res) | (dt[vi, ui] <= r_px + 0.5)
    return keep


def front_depth(P: torch.Tensor, vox: float, cam) -> torch.Tensor:
    """(res, res) z-depth of the front face of the voxels P as seen by `cam`; inf where empty."""
    res = cam.res
    zbuf = torch.full((res * res,), float("inf"), device=P.device)
    if len(P) == 0:
        return zbuf.view(res, res)
    u, v, z = project(P, cam.K, cam.w2c)
    r = (cam.K[0, 0] * vox * 0.5 / z.clamp_min(1e-6)).clamp_min(0.5)
    rmax = int(torch.ceil(r.max()).item())
    zf = z - vox / 2
    for dy in range(-rmax, rmax + 1):
        for dx in range(-rmax, rmax + 1):
            ok = (abs(dx) <= r) & (abs(dy) <= r)
            ui, vi = (u + dx).round().long(), (v + dy).round().long()
            ok &= (ui >= 0) & (ui < res) & (vi >= 0) & (vi < res) & (z > 0)
            zbuf.scatter_reduce_(0, (vi * res + ui)[ok], zf[ok], reduce="amin")
    return zbuf.view(res, res)


def visible(X: torch.Tensor, vox: float, cam, occupied: torch.Tensor, band: float) -> torch.Tensor:
    """(N,) bool: X is in cam's image and at most `band` voxels behind the front surface of the
    occupied points along cam's rays (free space in front of the surface counts as seen)."""
    zb = front_depth(X[occupied], vox, cam)
    u, v, z = project(X, cam.K, cam.w2c)
    ui, vi = u.round().long().clamp(0, cam.res - 1), v.round().long().clamp(0, cam.res - 1)
    return _inside(u, v, z, cam.res) & (z <= zb[vi, ui] + (0.5 + band) * vox)


def silhouette(X: torch.Tensor, vox: float, cam) -> np.ndarray:
    return torch.isfinite(front_depth(X, vox, cam)).cpu().numpy()
