"""Place a single-view SAM 3D result in the world, then register it to the input masks.

Canonical cube: voxel (i, j, k) of the 64^3 grid has local coordinates (idx + 0.5) / 64 - 0.5 (the
frame SAM 3D's decoders use). The decoded pose maps it to the PyTorch3D camera (row vectors:
p_cam = (p_local * s) @ R(q) + t); x(-1), y(-1) turns that into OpenCV, and the GT c2w into the world.

Registration (only masks + cameras): a similarity correction X = s R (X0 - c) + c + t of the posed
surface voxels, optimised so their projections agree with the masks of the input views (2D Chamfer
in pixels, both directions). The canonical frame's discrete ambiguity is handled by running cube
rotations as a batch and keeping the best. The final residual (px) flags failures (~2 px when fine,
4-9 px when not).

Orientation (docs/plan.md 9): silhouettes cannot tell a box from the same box upside down, so mask
registration alone flips symmetric objects (ABO: 5 of 8 views of B007 upside down) without a larger
residual. Two safeguards:
  * gravity prior: with the world up direction known from the cameras, only cube rotations that keep
    the decoders' up axis (canonical z) within `max_tilt` of world up are considered;
  * cross-view consensus (`orient_views`): the views' world rotations are compared, the largest group
    within `consensus_deg` of one another wins; every other view is re-registered with the winner's
    orientation and kept if its residual barely changes (the silhouette could not tell the
    orientations apart), or marked an outlier and dropped from fusion.
"""

import itertools

import cv2
import numpy as np
import torch

RES = 64
P3D_TO_CV = np.diag([-1.0, -1.0, 1.0])
MASK_RES = 256


def voxel_centers(coords: np.ndarray, res: int = RES) -> np.ndarray:
    return (np.asarray(coords, dtype=np.float64) + 0.5) / res - 0.5


def quat_to_matrix(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose_to_affine(rotation, translation, scale, w2c) -> np.ndarray:
    """4x4 canonical -> world (column vectors) from a decoded SAM 3D pose and the view's w2c."""
    R = quat_to_matrix(np.asarray(rotation).reshape(4))
    s = float(np.asarray(scale).reshape(-1)[0])
    t = np.asarray(translation, dtype=np.float64).reshape(3)
    local_to_cv = np.eye(4)
    local_to_cv[:3, :3] = P3D_TO_CV @ (s * R.T)   # row-vector (x s) @ R  ==  column s R^T x
    local_to_cv[:3, 3] = P3D_TO_CV @ t
    return np.linalg.inv(w2c) @ local_to_cv


def apply(A: np.ndarray, X: np.ndarray) -> np.ndarray:
    return X @ A[:3, :3].T + A[:3, 3]


def similarity_parts(A: np.ndarray):
    """A = [s R | t] -> (s, R, t)."""
    M = A[:3, :3]
    s = float(np.cbrt(np.linalg.det(M)))
    U, _, Vt = np.linalg.svd(M / s)
    return s, U @ Vt, A[:3, 3].copy()


def cube_rotations() -> list:
    mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([-1, 1], repeat=3):
            M = np.zeros((3, 3))
            for r, (c, s) in enumerate(zip(perm, signs)):
                M[r, c] = s
            if np.linalg.det(M) > 0:
                mats.append(M)
    mats.sort(key=lambda M: -np.trace(M))  # identity first
    return mats


def shell(occ: np.ndarray) -> np.ndarray:
    p = np.pad(occ, 1)
    interior = occ.copy()
    for ax in range(3):
        for d in (-1, 1):
            interior &= np.roll(p, d, axis=ax)[1:-1, 1:-1, 1:-1]
    return occ & ~interior


def axis_angle_to_matrix(w: torch.Tensor) -> torch.Tensor:
    theta = w.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    k = w / theta
    K = torch.zeros(w.shape[0], 3, 3, device=w.device, dtype=w.dtype)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    K = K - K.transpose(1, 2)
    th = theta[..., None]
    return torch.eye(3, device=w.device, dtype=w.dtype) + torch.sin(th) * K + (1 - torch.cos(th)) * K @ K


class MaskSet:
    """Masks + cameras of the views a model is registered against."""

    def __init__(self, views, n_pix=600, seed=0, device="cuda"):
        rng = np.random.default_rng(seed)
        Ks, w2cs, dts, pix = [], [], [], []
        for v in views:
            _H, W = v.mask.shape
            f = MASK_RES / W
            m = cv2.resize(v.mask.astype(np.uint8), (MASK_RES, MASK_RES), interpolation=cv2.INTER_AREA) > 0
            dts.append(cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5))
            yx = np.argwhere(m)
            yx = yx[rng.choice(len(yx), min(n_pix, len(yx)), replace=False)]
            pix.append(np.pad(yx[:, ::-1].astype(np.float32) + 0.5, ((0, n_pix - len(yx)), (0, 0)), mode="edge"))
            K = np.array(v.K, dtype=np.float64)
            K[:2] *= f
            K[0, 2], K[1, 2] = (v.K[0][2] + 0.5) * f, (v.K[1][2] + 0.5) * f  # pixel-corner origin
            Ks.append(K)
            w2cs.append(np.asarray(v.w2c))
        t = lambda a: torch.as_tensor(np.stack(a), dtype=torch.float32, device=device)
        self.K, self.w2c, self.pix = t(Ks), t(w2cs), t(pix)
        self.dt = t(dts)[:, None]

    def loss(self, X):
        """X: (B, N, 3) world points -> (B,) mean 2D Chamfer in pixels over the views."""
        B, N, _ = X.shape
        M = self.K.shape[0]
        cam = torch.einsum("mij,bnj->bmni", self.w2c[:, :3, :3], X) + self.w2c[None, :, None, :3, 3]
        uv = torch.einsum("mij,bmnj->bmni", self.K, cam)
        uv = uv[..., :2] / uv[..., 2:].clamp_min(1e-4)
        grid = (uv / MASK_RES * 2 - 1).permute(1, 0, 2, 3).reshape(M, B * N, 1, 2)
        d_pm = torch.nn.functional.grid_sample(self.dt, grid, align_corners=False, padding_mode="border")
        d_pm = d_pm.reshape(M, B, N).permute(1, 0, 2)
        out = ((uv < 0) | (uv > MASK_RES)).any(-1)
        d_pm = torch.where(out, d_pm + 20.0, d_pm)
        d_mp = torch.cdist(self.pix[None].expand(B, -1, -1, -1).reshape(B * M, -1, 2),
                           uv.reshape(B * M, N, 2)).min(-1).values.reshape(B, M, -1)
        return d_pm.mean((1, 2)) + d_mp.mean((1, 2))


def rotation_angle(Ra: np.ndarray, Rb: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def upright_rotations(base_affine: np.ndarray, up: np.ndarray, max_tilt: float = 45.0) -> list:
    """Indices of the cube rotations Q that put canonical z (the decoders' up) within max_tilt degrees
    of world up when composed as base_affine @ Q (the 4 yaws about up). Falls back to the 4 best."""
    R = similarity_parts(base_affine)[1]
    rots = cube_rotations()
    cos = np.array([(R @ Q)[:, 2] @ up for Q in rots])
    ok = [int(k) for k in np.nonzero(cos >= np.cos(np.radians(max_tilt)))[0]]
    return ok or [int(k) for k in np.argsort(-cos)[:4]]


def register(coords: np.ndarray, base_affine: np.ndarray, masks: MaskSet, n_points=1200, iters=200, seed=0,
             rotations=None, up=None, max_tilt: float = 45.0, return_all: bool = False):
    """coords: (M, 3) active voxels of one view; base_affine: canonical -> world from the decoded pose.
    rotations: cube rotation indices to try (default all 24, or the upright ones when `up` is given).
    Returns (affine, residual_px, cube_rot_index): the registered canonical -> world map; with
    return_all, the list of (affine, residual_px, cube_rot_index) of every rotation tried."""
    dev = masks.K.device
    occ = np.zeros((RES,) * 3, bool)
    occ[tuple(np.asarray(coords).T)] = True
    loc = voxel_centers(np.argwhere(shell(occ)))
    rng = np.random.default_rng(seed)
    sub = loc[rng.choice(len(loc), min(n_points, len(loc)), replace=False)]
    all_rots = cube_rotations()
    if rotations is None:
        rotations = upright_rotations(base_affine, up, max_tilt) if up is not None else list(range(len(all_rots)))
    rots = [all_rots[k] for k in rotations]
    X0 = torch.as_tensor(np.stack([apply(base_affine, sub @ Q.T) for Q in rots]), dtype=torch.float32, device=dev)
    c = X0.mean(1, keepdim=True)
    unit = (X0 - c).norm(dim=-1).mean()
    B = X0.shape[0]
    w = torch.zeros(B, 3, device=dev, requires_grad=True)
    log_s = torch.zeros(B, device=dev, requires_grad=True)
    t = torch.zeros(B, 3, device=dev, requires_grad=True)
    opt = torch.optim.Adam([{"params": [w], "lr": 0.02}, {"params": [log_s], "lr": 0.02},
                            {"params": [t], "lr": 0.02 * unit.item()}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)

    def placed():
        R = axis_angle_to_matrix(w)
        return torch.exp(log_s)[:, None, None] * torch.einsum("bij,bnj->bni", R, X0 - c) + c + t[:, None]

    with torch.enable_grad():
        for _ in range(iters):
            opt.zero_grad()
            masks.loss(placed()).sum().backward()
            opt.step()
            sched.step()
    with torch.no_grad():
        final = masks.loss(placed())

    def result(k):
        s = float(torch.exp(log_s[k]))
        R = axis_angle_to_matrix(w[k:k + 1].detach().double())[0].cpu().numpy()
        ck, tk = c[k, 0].double().cpu().numpy(), t[k].detach().double().cpu().numpy()
        S = np.eye(4)
        S[:3, :3], S[:3, 3] = s * R, -s * R @ ck + ck + tk
        Q = np.eye(4)
        Q[:3, :3] = rots[k]
        return S @ base_affine @ Q, float(final[k]), int(rotations[k])

    if return_all:
        return [result(k) for k in range(B)]
    return result(int(final.argmin()))


def orient_views(coords_list, bases, masks: MaskSet, up=None, max_tilt=45.0, consensus_deg=30.0, slack_px=0.5):
    """Register every view (gravity prior when `up` is given), then enforce a common orientation.
    bases: canonical -> world maps to register from (decoded poses). Returns, per view,
    (affine, residual, cube_rot, status) with status "inlier" (agrees with the consensus), "realigned"
    (re-registered to the consensus orientation at <= slack_px extra residual) or "outlier"."""
    regs = [register(c, b, masks, up=up, max_tilt=max_tilt) for c, b in zip(coords_list, bases)]
    n = len(regs)
    Rs = [similarity_parts(a)[1] for a, _, _ in regs]
    agree = np.array([[rotation_angle(Rs[i], Rs[j]) <= consensus_deg for j in range(n)] for i in range(n)])
    support = agree.sum(1) + np.array([-r for _, r, _ in regs]) * 1e-3  # ties: smaller residual
    anchor = int(np.argmax(support))
    out = []
    for i, (A, res, k) in enumerate(regs):
        if agree[anchor, i]:
            out.append((A, res, k, "inlier"))
            continue
        # the cube rotation that brings this view closest to the anchor's orientation
        all_rots = cube_rotations()
        Rb = similarity_parts(bases[i])[1]
        kk = int(np.argmin([rotation_angle(Rb @ Q, Rs[anchor]) for Q in all_rots]))
        A2, res2, k2 = register(coords_list[i], bases[i], masks, rotations=[kk])
        if res2 <= res + slack_px and rotation_angle(similarity_parts(A2)[1], Rs[anchor]) <= consensus_deg:
            out.append((A2, res2, k2, "realigned"))
        else:
            out.append((A, res, k, "outlier"))
    return out
