"""The Gaussian decoder emits 32 Gaussians per voxel, voxel by voxel in input order (render.decode_model
relies on it to apply per-voxel keep probabilities). Needs the SAM 3D weights and a GPU.

    python tests/test_decoder_order.py
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sam3d2gs.sam3d.runner import Sam3DRunner  # noqa: E402


def test_order():
    runner = Sam3DRunner(components=("decoder",))
    rng = np.random.default_rng(0)
    g = np.indices((64, 64, 64)).reshape(3, -1).T
    coords = g[(np.abs(g - 31.5) < 10).all(1)]
    coords = coords[rng.permutation(len(coords))]  # not sorted: order must follow the input
    c = torch.as_tensor(coords, device="cuda")
    feats = (torch.randn(len(c), 8, device="cuda") * runner.slat_std + runner.slat_mean)
    with torch.no_grad():
        xyz = runner.decode(c, feats).get_xyz
    per = len(xyz) // len(c)
    centers = ((c.float() + 0.5) / 64 - 0.5).repeat_interleave(per, 0)
    # offsets are bounded by 0.5 * voxel_size(1.5) voxels per axis
    err = ((xyz - centers).abs() * 64).max().item()
    assert per == 32 and err <= 0.75 + 1e-3, (per, err)


if __name__ == "__main__":
    test_order()
    print("ok test_order")
