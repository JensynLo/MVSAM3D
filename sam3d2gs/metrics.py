"""Image-space metrics against held-out views: PSNR, SSIM, mask IoU, depth AbsRel (if GT depth)."""

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def _gauss(size=11, sigma=1.5, device="cpu"):
    x = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None]).expand(3, 1, size, size)


def ssim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a, b: (C, H, W, 3) in [0, 1] -> (C,) mean SSIM (differentiable)."""
    a, b = a.permute(0, 3, 1, 2), b.permute(0, 3, 1, 2)
    w = _gauss(device=a.device)
    mu_a, mu_b = F.conv2d(a, w, padding=5, groups=3), F.conv2d(b, w, padding=5, groups=3)
    va = F.conv2d(a * a, w, padding=5, groups=3) - mu_a ** 2
    vb = F.conv2d(b * b, w, padding=5, groups=3) - mu_b ** 2
    cov = F.conv2d(a * b, w, padding=5, groups=3) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
    return s.mean((1, 2, 3))


def psnr(a, b) -> torch.Tensor:
    return -10 * torch.log10(((a - b) ** 2).mean((1, 2, 3)).clamp_min(1e-10))


def mask_iou(alpha, mask) -> torch.Tensor:
    p = alpha > 0.5
    return (p & mask).sum((1, 2)) / (p | mask).sum((1, 2)).clamp_min(1)


def targets(views, res):
    """GT images (C, res, res, 3) on white and masks (C, res, res) for a list of views."""
    imgs, masks = [], []
    for v in views:
        rgb = v.image.astype(np.float32) / 255
        m = v.mask[..., None].astype(np.float32)
        rgb = rgb * m + (1 - m)  # white background, as the renders
        imgs.append(cv2.resize(rgb, (res, res), interpolation=cv2.INTER_AREA))
        masks.append(cv2.resize(v.mask.astype(np.float32), (res, res), interpolation=cv2.INTER_AREA) > 0.5)
    return torch.as_tensor(np.stack(imgs)), torch.as_tensor(np.stack(masks))


@torch.no_grad()
def image_metrics(rgb, alpha, gt_rgb, gt_mask) -> dict:
    return {"psnr": psnr(rgb, gt_rgb).tolist(), "ssim": ssim(rgb, gt_rgb).tolist(),
            "mask_iou": mask_iou(alpha, gt_mask).tolist()}


def depth_absrel(g, view, res=None) -> float:
    """Median |d - d_gt| / d_gt of the rendered expected depth on the GT foreground (needs view.depth)."""
    from gsplat import rasterization

    from .geometry.camera import corner_K
    d_gt = view.depth
    H = d_gt.shape[0]
    K = corner_K(view.depth_K if view.depth_K is not None else view.K, 1.0)
    dev = g.means.device
    out, _, _ = rasterization(g.means, F.normalize(g.quats, dim=-1), g.scales, g.opacities, g.rgb,
                              torch.as_tensor(view.w2c, dtype=torch.float32, device=dev)[None],
                              torch.as_tensor(K, dtype=torch.float32, device=dev)[None], H, H,
                              render_mode="ED", near_plane=0.01, eps2d=0.1)  # ED: no SH (sh_degree None)
    d = out[0, ..., 0].cpu().numpy()
    m = (d_gt > 0) & (d > 0)
    return float(np.median(np.abs(d[m] - d_gt[m]) / d_gt[m])) if m.any() else float("nan")
