"""Shared steps of training, evaluation, test and monitor: build models, fuse, decode, render, loss;
checkpoints and run-directory bookkeeping."""

import json
import os
import shutil
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import DEFAULTS
from .fusion.model import fuse
from .fusion.net import CompletionNet
from .geometry.camera import Cam
from .geometry.visibility import carve
from .metrics import ssim, targets
from .render import decode_model, render


def build_net(runner, cfg, device="cuda"):
    return CompletionNet(runner.slat_mean.cpu(), runner.slat_std.cpu(), cfg["model"]["net_channels"]).to(device)


def models_of(results, views, device="cuda"):
    return [r.to_model(v, device) for r, v in zip(results, views)]


def fuse_kwargs(model_cfg: dict) -> dict:
    """fuse() options from a config's `model` section (older checkpoints lack the newer keys)."""
    d = DEFAULTS["model"]
    return {k: model_cfg.get(k, d[k]) for k in ("k", "band", "seen_occ", "unseen_occ", "max_residual", "unseen_feat")}


def fuse_models(models, cfg, net=None, train=False):
    m = cfg["model"]
    return fuse(models, net=net if m["use_net"] else None, train=train, **fuse_kwargs(m))


def render_views(runner, model, views, res):
    g = decode_model(runner, model)
    rgb, alpha = render(g, [v.K for v in views], [v.w2c for v in views], res, views[0].image.shape[1])
    return g, rgb, alpha


def loss_fn(rgb, alpha, gt_rgb, gt_mask, cfg):
    t = cfg["train"]
    l1 = (rgb - gt_rgb).abs().mean()
    ss = 1 - ssim(rgb, gt_rgb).mean()
    bce = F.binary_cross_entropy(alpha.clamp(1e-5, 1 - 1e-5), gt_mask.float())
    total = l1 + t["ssim_weight"] * ss + t["mask_weight"] * bce
    return total, {"l1": l1.item(), "dssim": ss.item(), "mask_bce": bce.item(), "loss": total.item()}


def keep_loss(model, hull_views, res=256):
    """BCE between the keep logits of the unseen active voxels and their label: inside the visual hull
    carved from the masks + cameras of `hull_views` [(vid, View)] (the supervision views; masks only,
    so no GT geometry). Returns (loss, stats) or (None, {}) when there is nothing to learn."""
    if getattr(model, "keep_logit", None) is None or not model.unseen_active.any():
        return None, {}
    X = model.world_points()
    sel = model.unseen_active
    label = carve(X[sel], model.vox, [Cam.from_view(v, view, res) for v, view in hull_views]).float()
    logit = model.keep_logit[sel]
    loss = F.binary_cross_entropy_with_logits(logit, label)
    pred = logit > 0
    tp = (pred & (label > 0)).sum().item()
    return loss, {"keep_bce": loss.item(), "hull_pos_frac": label.mean().item(),
                  "keep_precision": tp / max(1, pred.sum().item()), "keep_recall": tp / max(1, (label > 0).sum().item())}


def param_groups(net, cfg):
    """The keep head learns faster: deleting voxels has to start well before the features settle."""
    lr = cfg["train"]["lr"]
    keep = list(net.keep_head.parameters())
    ids = {id(p) for p in keep}
    return [{"params": [p for p in net.parameters() if id(p) not in ids], "lr": lr},
            {"params": keep, "lr": lr * cfg["train"]["keep_lr_mult"]}]


def gt_tensors(views, res, device="cuda"):
    rgb, mask = targets(views, res)
    return rgb.to(device), mask.to(device)


# ------------------------------------------------------------- checkpoints
def save_atomic(obj, path: Path):
    """torch.save to local disk, then copy whole (the training platform's /data has no append)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir="/tmp", suffix=".pt", delete=False) as f:
        tmp = f.name
    torch.save(obj, tmp)
    shutil.copyfile(tmp, str(path) + ".part")
    os.replace(str(path) + ".part", path)
    os.unlink(tmp)


def load_net(path, runner, device="cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = build_net(runner, ck["config"], device)
    net.load_state_dict(ck["net"])
    return net.eval(), ck


def write_json(path: Path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1))
