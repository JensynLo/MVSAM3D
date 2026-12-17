"""World-space 3D Gaussians from a ViewModel, rendering with gsplat, and .ply / .splat export."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .geometry.align import similarity_parts
from .geometry.camera import corner_K

SH_C0 = 0.28209479177387814


@dataclass
class Gaussians:
    means: torch.Tensor      # (G, 3) world
    quats: torch.Tensor      # (G, 4) wxyz, world
    scales: torch.Tensor     # (G, 3) world
    opacities: torch.Tensor  # (G,)
    sh0: torch.Tensor        # (G, 3) SH degree-0 coefficients

    def __len__(self):
        return self.means.shape[0]

    @property
    def rgb(self) -> torch.Tensor:
        return (self.sh0 * SH_C0 + 0.5).clamp(0, 1)


def _quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def _matrix_to_quat(R: np.ndarray) -> np.ndarray:
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x, y, z = np.copysign(x, R[2, 1] - R[1, 2]), np.copysign(y, R[0, 2] - R[2, 0]), np.copysign(z, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def to_world(g, affine: np.ndarray) -> Gaussians:
    """Reference `Gaussian` (canonical cube) -> world-space Gaussians with the similarity `affine`."""
    s, R, t = similarity_parts(affine)
    dev = g.get_xyz.device
    Rt = torch.as_tensor(R, dtype=torch.float32, device=dev)
    q = torch.as_tensor(_matrix_to_quat(R), dtype=torch.float32, device=dev)
    return Gaussians(
        means=g.get_xyz @ Rt.T * s + torch.as_tensor(t, dtype=torch.float32, device=dev),
        quats=_quat_mul(q.expand_as(g.get_rotation), g.get_rotation),
        scales=g.get_scaling * s,
        opacities=g.get_opacity.view(-1),
        sh0=g.get_features.view(-1, 3),
    )


def decode_model(runner, model, feats=None) -> Gaussians:
    """Decode a ViewModel's active voxels (or `feats` on the same voxels).
    With `feat_base` (a fused model with the completion network) every Gaussian's opacity is at least
    what the network-free features decode to: the network can change colour and shape but cannot
    fade geometry away. With `keep` (training) each voxel's Gaussians have their opacity multiplied
    by it. The decoder emits Gaussians voxel by voxel in input order (tests/test_decoder_order.py)."""
    coords, f = model.sparse()
    g = to_world(runner.decode(coords, f if feats is None else feats), model.affine)
    if model.feat_base is not None:
        with torch.no_grad():
            base = runner.decode(coords, model.feat_base[:, coords[:, 0], coords[:, 1], coords[:, 2]].T)
        g.opacities = torch.maximum(g.opacities, base.get_opacity.view(-1))
    if model.keep is not None:
        k = model.keep[coords[:, 0], coords[:, 1], coords[:, 2]]
        g.opacities = g.opacities * k.repeat_interleave(len(g) // len(coords))
    return g


def render(g: Gaussians, Ks, w2cs, res: int, image_res: int, bg=1.0):
    """Render at res x res. Ks: pixel-centre K of the original image_res images. Returns
    (rgb (C, res, res, 3), alpha (C, res, res))."""
    from gsplat import rasterization
    dev = g.means.device
    Kc = torch.as_tensor(np.stack([corner_K(K, res / image_res) for K in Ks]), dtype=torch.float32, device=dev)
    V = torch.as_tensor(np.stack(w2cs), dtype=torch.float32, device=dev)
    C = V.shape[0]
    rgb, alpha, _ = rasterization(
        g.means, torch.nn.functional.normalize(g.quats, dim=-1), g.scales, g.opacities, g.sh0[:, None, :],
        V, Kc, res, res, sh_degree=0, near_plane=0.01, eps2d=0.1,
        backgrounds=torch.full((C, 3), float(bg), device=dev))
    return rgb.clamp(0, 1), alpha[..., 0]


# ------------------------------------------------------------------- export
def save_ply(g: Gaussians, path: Path):
    """Standard 3DGS .ply (SH degree 0; activations inverted as the 3DGS format expects)."""
    from plyfile import PlyData, PlyElement
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = len(g)
    to = lambda x: x.detach().float().cpu().numpy()
    op = np.clip(to(g.opacities), 1e-6, 1 - 1e-6)
    attrs = {"x": to(g.means)[:, 0], "y": to(g.means)[:, 1], "z": to(g.means)[:, 2],
             "nx": np.zeros(n), "ny": np.zeros(n), "nz": np.zeros(n),
             "f_dc_0": to(g.sh0)[:, 0], "f_dc_1": to(g.sh0)[:, 1], "f_dc_2": to(g.sh0)[:, 2],
             "opacity": np.log(op / (1 - op))}
    sc = np.log(np.clip(to(g.scales), 1e-9, None))
    q = to(torch.nn.functional.normalize(g.quats, dim=-1))
    for i in range(3):
        attrs[f"scale_{i}"] = sc[:, i]
    for i in range(4):
        attrs[f"rot_{i}"] = q[:, i]
    arr = np.empty(n, dtype=[(k, "f4") for k in attrs])
    for k, v in attrs.items():
        arr[k] = v
    PlyData([PlyElement.describe(arr, "vertex")]).write(str(path))


def save_splat(g: Gaussians, path: Path, max_gaussians: int = 400_000):
    """antimatter15 .splat (32 bytes / Gaussian: xyz f32, scale f32, rgba u8, quat u8), sorted by
    size x opacity (what the web viewer expects)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    to = lambda x: x.detach().float().cpu().numpy()
    xyz, sc, rgb, op = to(g.means), to(g.scales), to(g.rgb), to(g.opacities)
    q = to(torch.nn.functional.normalize(g.quats, dim=-1))
    order = np.argsort(-(np.exp(np.log(np.clip(sc, 1e-9, None)).sum(1)) * op))[:max_gaussians]
    buf = np.zeros(len(order), dtype=[("xyz", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("rot", "u1", 4)])
    buf["xyz"], buf["scale"] = xyz[order], sc[order]
    buf["rgba"] = np.clip(np.concatenate([rgb[order], op[order, None]], 1) * 255, 0, 255).astype(np.uint8)
    buf["rot"] = np.clip(q[order] * 128 + 128, 0, 255).astype(np.uint8)
    Path(path).write_bytes(buf.tobytes())


def save_points_splat(points: np.ndarray, colors: np.ndarray, path: Path, size: float):
    """A point cloud as tiny isotropic splats (for the GT depth points in the viewer)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = len(points)
    buf = np.zeros(n, dtype=[("xyz", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("rot", "u1", 4)])
    buf["xyz"], buf["scale"] = points, size
    buf["rgba"][:, :3], buf["rgba"][:, 3] = colors, 255
    buf["rot"] = [255, 128, 128, 128]
    Path(path).write_bytes(buf.tobytes())
