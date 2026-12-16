"""Metric z-depth from DA3-GIANT-1.1 for a set of views with known (GT) cameras.

Pose handling follows the DA3 project (DA3/src/da3gs/model.py, HANDOFF 3.7-3.8):
  * normalize_poses: world = camera 0, translations / median distance of the other cameras
    (DA3's own _normalize_extrinsics degenerates for two views);
  * the depth is brought back to the given-pose units by the ratio of camera-centre spreads;
  * K in the pixel-corner convention, images resized with INTER_AREA to `res` (multiple of 14).
"""

import cv2
import numpy as np
import torch

from .. import paths
from ..utils import release_host_memory

MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 1, 3, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 1, 3, 1, 1)


class DA3Depth:
    def __init__(self, weights=None, res: int = 504, device="cuda"):
        paths.add_da3()
        from depth_anything_3.api import DepthAnything3
        from depth_anything_3.utils.geometry import affine_inverse, as_homogeneous
        self._inv, self._hom = affine_inverse, as_homogeneous
        self.net = DepthAnything3.from_pretrained(str(weights or paths.DA3_WEIGHTS)).model.to(device).eval()
        self.res, self.device = res, device
        release_host_memory()

    def close(self):
        """Free the GPU memory (~5 GB); the object is unusable afterwards."""
        self.net = None
        release_host_memory()
        torch.cuda.empty_cache()

    def _normalize(self, w2c):
        c2w0 = self._inv(w2c[:, :1])
        ctx = w2c @ c2w0
        scale = self._inv(ctx)[..., 1:, :3, 3].norm(dim=-1).median(dim=1).values
        ctx[..., :3, 3] = ctx[..., :3, 3] / scale[:, None, None]
        return ctx, scale

    def _spread_ratio(self, given, pred):
        cg, cp = self._inv(given)[..., :3, 3], self._inv(pred)[..., :3, 3]
        spread = lambda c: (c - c.mean(1, keepdim=True)).square().sum(-1).mean(1).sqrt()
        return spread(cg) / spread(cp)

    @torch.no_grad()
    def __call__(self, views) -> list:
        """views: list[View] (>= 2). Returns one (H, W) float32 z-depth per view, in world units, at
        each view's image resolution (nearest upsampling)."""
        res = self.res
        imgs, Ks, w2cs = [], [], []
        for v in views:
            imgs.append(torch.from_numpy(cv2.resize(v.image, (res, res), interpolation=cv2.INTER_AREA)).permute(2, 0, 1).float() / 255)
            K = np.array(v.K, dtype=np.float64)
            K[:2, 2] += 0.5
            K[:2] *= res / v.image.shape[1]
            Ks.append(torch.from_numpy(K).float())
            w2cs.append(torch.as_tensor(v.w2c, dtype=torch.float32))
        x = ((torch.stack(imgs)[None] - MEAN) / STD).to(self.device)
        K = torch.stack(Ks)[None].to(self.device)
        w2c, scale = self._normalize(torch.stack(w2cs)[None].to(self.device))
        net = self.net
        with torch.autocast("cuda", enabled=False):
            cam_token = net.cam_enc(w2c, K, (res, res))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            feats, _ = net.backbone(x, cam_token=cam_token, export_feat_layers=[])
        with torch.autocast("cuda", enabled=False):
            out = net._process_depth_head(feats, res, res)
            out = net._process_camera_estimation(feats, res, res, out)
        s = self._spread_ratio(w2c, self._hom(out.extrinsics).float())
        depth = (out.depth[0].float() * s[0] * scale[0]).cpu().numpy()
        return [cv2.resize(d, v.image.shape[1::-1], interpolation=cv2.INTER_NEAREST) for d, v in zip(depth, views)]


def backproject(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    """(H, W) z-depth -> (H, W, 3) OpenCV-camera points (pixel-centre K); invalid -> NaN."""
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    P = np.stack([(u - K[0, 2]) / K[0, 0] * depth, (v - K[1, 2]) / K[1, 1] * depth, depth], -1)
    P[~(depth > 0)] = np.nan
    return P
