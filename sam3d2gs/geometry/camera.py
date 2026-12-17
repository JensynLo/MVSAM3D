"""Small camera helpers. K convention: pixel centres at integer coordinates (see data/types.py)."""

from dataclasses import dataclass

import cv2
import numpy as np
import torch


def scale_K(K: np.ndarray, f: float) -> np.ndarray:
    """K for the image resized by f (pixel-centre convention kept)."""
    K = np.asarray(K, dtype=np.float64)
    out = K.copy()
    out[:2] *= f
    out[0, 2], out[1, 2] = (K[0, 2] + 0.5) * f - 0.5, (K[1, 2] + 0.5) * f - 0.5
    return out


def corner_K(K: np.ndarray, f: float = 1.0) -> np.ndarray:
    """K in the pixel-corner convention (pixel i spans [i, i+1]) that gsplat uses, resized by f."""
    K = np.asarray(K, dtype=np.float64)
    out = K.copy()
    out[:2] *= f
    out[0, 2], out[1, 2] = (K[0, 2] + 0.5) * f, (K[1, 2] + 0.5) * f
    return out


def project(X: torch.Tensor, K: np.ndarray, w2c: np.ndarray):
    """(N, 3) world -> (u, v, z) with a pixel-centre K."""
    R = torch.as_tensor(w2c[:3, :3], dtype=X.dtype, device=X.device)
    t = torch.as_tensor(w2c[:3, 3], dtype=X.dtype, device=X.device)
    cam = X @ R.T + t
    z = cam[:, 2].clamp_min(1e-6)
    return K[0, 0] * cam[:, 0] / z + K[0, 2], K[1, 1] * cam[:, 1] / z + K[1, 2], cam[:, 2]


def world_up(w2cs) -> np.ndarray:
    """Gravity direction (world "up") from a set of cameras, assuming they are not rolled.

    Each camera's x axis (image right) is then horizontal, so up is the direction orthogonal to all
    of them (smallest eigenvector of sum x x^T). That needs some yaw spread; otherwise (or with one
    camera) the mean image-up direction (-y) is used, which leans toward the cameras when they look
    down. The sign is taken from the mean image-up."""
    c2ws = [np.linalg.inv(np.asarray(w)) for w in w2cs]
    img_up = np.mean([-c[:3, 1] for c in c2ws], 0)
    img_up /= np.linalg.norm(img_up)
    X = np.stack([c[:3, 0] for c in c2ws])
    lam, vec = np.linalg.eigh(X.T @ X / len(X))
    up = vec[:, 0]
    if len(X) < 2 or lam[1] < 0.01 or lam[0] > 0.1 * lam[1]:  # yaw spread < ~6 degrees, or rolled cameras
        up = img_up
    return up if up @ img_up >= 0 else -up


@dataclass
class Cam:
    """A camera a model has seen, with its mask at a working resolution `res` (square images)."""
    vid: int
    K: np.ndarray        # at the working resolution, pixel-centre
    w2c: np.ndarray
    mask: np.ndarray     # (res, res) bool

    @staticmethod
    def from_view(vid, view, res=256):
        H, W = view.mask.shape
        assert H == W, "square images assumed"
        m = cv2.resize(view.mask.astype(np.uint8) * 255, (res, res), interpolation=cv2.INTER_AREA) > 127
        return Cam(vid=int(vid), K=scale_K(view.K, res / W), w2c=np.asarray(view.w2c, dtype=np.float64), mask=m)

    @property
    def center(self) -> np.ndarray:
        return np.linalg.inv(self.w2c)[:3, 3]

    @property
    def res(self) -> int:
        return self.mask.shape[0]

    def to_dict(self):
        return {"vid": self.vid, "K": self.K, "w2c": self.w2c, "mask": np.packbits(self.mask), "res": self.res}

    @staticmethod
    def from_dict(d):
        res = int(d["res"])
        m = np.unpackbits(np.asarray(d["mask"]))[: res * res].reshape(res, res).astype(bool)
        return Cam(vid=int(d["vid"]), K=np.asarray(d["K"]), w2c=np.asarray(d["w2c"]), mask=m)
