"""Per-view forwards for one input set: DA3 depth -> SAM 3D stage 1 -> mask registration -> stage 2.

The result of each view is stored as plain arrays (`ViewResult`), so it can be cached on disk and
turned into a ViewModel on any device.
"""

import time
from dataclasses import dataclass

import numpy as np
from loguru import logger

from .depth.da3 import backproject
from .geometry.align import (
    MaskSet,
    cube_rotations,
    orient_views,
    pose_to_affine,
    register,
)
from .geometry.camera import Cam, world_up


@dataclass
class ViewResult:
    vid: int
    coords: np.ndarray     # (M, 3) int16, active voxels in the view's canonical cube
    feats: np.ndarray      # (M, 8) float16, SLat (de-normalised)
    affine: np.ndarray     # (4, 4) registered canonical -> world
    residual: float        # registration residual, px
    cube_rot: int
    orient: str = "inlier"  # inlier | realigned | outlier (cross-view orientation consensus)
    base: np.ndarray = None  # (4, 4) SAM 3D's own canonical -> world (decoded pose + GT c2w), before registration

    def to_model(self, view, device="cuda", mask_res=256):
        """Outliers get an infinite residual, so fuse() drops them."""
        from .fusion.model import ViewModel
        res = float("inf") if self.orient == "outlier" else self.residual
        return ViewModel.from_sparse(self.coords, self.feats.astype(np.float32), self.affine,
                                     [Cam.from_view(self.vid, view, mask_res)], res, [self.vid], device)


ORIENT_MODES = ("none", "own", "gravity", "consensus", "depth", "appearance")


def _orient(coords_list, bases, masks, rv, mode, views=None, depths=None, runner=None, feats_list=None):
    """mode "none": each view picks among all 24 cube rotations by mask loss (default);
    "own": SAM 3D's own orientation (decoded pose, cube rotation 0); the mask registration only refines
    the similarity (small rotation, scale, translation);
    "gravity": only upright rotations; "consensus": gravity + cross-view consensus (align.orient_views)
    -- both helped B000 and hurt B007 / B01LR (mask loss cannot tell symmetric orientations apart);
    "depth": each view's visible voxels aligned in 3D to its own DA3 depth, 24 rotations, plus a
    cross-view check (geometry/depth_register.py); needs `views` and their `depths`;
    "appearance": candidates by mask loss, chosen by rendering each view's own SLat into all input
    photos (geometry/appearance_orient.py); needs `runner` (decoder) and the views' SLat features."""
    assert mode in ORIENT_MODES, mode
    if mode == "own":
        return [register(c, b, masks, rotations=[0]) + ("inlier",) for c, b in zip(coords_list, bases)]
    if mode == "appearance":
        from .geometry.appearance_orient import orient_views_appearance
        return [x[:4] for x in orient_views_appearance(runner, coords_list, feats_list, bases, views)]
    if mode == "depth":
        from .geometry.depth_register import depth_points, orient_views_depth
        cams = [Cam.from_view(i, v, 256) for i, v in enumerate(views)]
        Ps = [depth_points(v, d) for v, d in zip(views, depths)]
        return orient_views_depth(coords_list, bases, cams, Ps)
    up = world_up([v.w2c for v in rv]) if mode != "none" else None
    return orient_views(coords_list, bases, masks, up=up, consensus_deg=30.0 if mode == "consensus" else 360.0)


def forward_views(runner, da3, views, vids, register_views=None, seed=42, orient="none") -> list:
    """views: list[View] of the input set (DA3 sees all of them jointly); vids: their dataset ids.
    register_views: the views whose masks each view is registered against (default: the input set).
    orient: canonical-orientation handling during registration (see _orient)."""
    t0 = time.time()
    depths = da3(views)
    rv = register_views or views
    masks = MaskSet(rv)
    s1s, bases = [], []
    for view, depth in zip(views, depths):
        pm = runner.pointmap_from_cv(backproject(depth, view.K))
        s1 = runner.stage1(view.rgba, pm, seed=seed)
        s1s.append(s1)
        bases.append(pose_to_affine(s1["rotation"], s1["translation"], s1["scale"], view.w2c))
    feats_list = [runner.stage2(v.rgba, s["coords"], seed=seed) for v, s in zip(views, s1s)]
    oriented = _orient([s["coords"] for s in s1s], bases, masks, rv, orient, views, depths, runner, feats_list)
    out = []
    for vid, view, s1, feats, base, (affine, residual, k, status) in zip(vids, views, s1s, feats_list, bases, oriented):
        out.append(ViewResult(int(vid), s1["coords"], feats.astype(np.float16), affine, residual, k, status, base))
        logger.info(f"view {vid}: {len(s1['coords'])} voxels (x{s1['downsample']}), residual {residual:.2f}px, "
                    f"rot {k}, {status}")
    logger.info(f"{len(views)} views in {time.time() - t0:.1f}s")
    return out


def reorient(results, views, register_views=None, orient="consensus", depths=None, runner=None) -> list:
    """Redo the registration of cached results with an orientation mode, without rerunning SAM 3D. The
    starting pose is SAM 3D's own pose (`base`) when stored; caches without base only store the registered
    affine, and A Q^-1 still contains the earlier registration's continuous rotation, which can be large,
    so it is not SAM's own orientation. orient="depth" needs the views' depth maps (DA3Depth()(views))."""
    rots = cube_rotations()
    bases = []
    for r in results:
        if r.base is not None:
            bases.append(r.base)
            continue
        Q = np.eye(4)
        Q[:3, :3] = rots[r.cube_rot]
        bases.append(r.affine @ np.linalg.inv(Q))
    rv = register_views or views
    oriented = _orient([r.coords for r in results], bases, MaskSet(rv), rv, orient, views, depths, runner,
                       [r.feats for r in results])
    return [ViewResult(r.vid, r.coords, r.feats, A, res, k, st, b) for r, b, (A, res, k, st) in zip(results, bases, oriented)]


def save_results(results, path):
    d = {"vids": np.array([r.vid for r in results])}
    for i, r in enumerate(results):
        d[f"coords_{i}"], d[f"feats_{i}"], d[f"affine_{i}"] = r.coords, r.feats, r.affine
        d[f"residual_{i}"], d[f"cube_rot_{i}"] = np.float32(r.residual), np.int16(r.cube_rot)
        d[f"orient_{i}"] = np.array(r.orient)
        if r.base is not None:
            d[f"base_{i}"] = r.base
    np.savez(path, **d)


def load_results(path) -> list:
    z = np.load(path)
    return [ViewResult(int(v), z[f"coords_{i}"], z[f"feats_{i}"], z[f"affine_{i}"], float(z[f"residual_{i}"]),
                       int(z[f"cube_rot_{i}"]), str(z[f"orient_{i}"]) if f"orient_{i}" in z.files else "inlier",
                       z[f"base_{i}"] if f"base_{i}" in z.files else None)
            for i, v in enumerate(z["vids"])]
