"""SLat encoder: a structure seen in posed images -> its structured latent, the way TRELLIS builds its
training targets (and SAM 3D ships the matching `slat_encoder` weights, but no model class for them).

  1. every active voxel centre is projected into each image; the DINOv2 (ViT-L/14 + registers, 518^2)
     patch features are sampled there bilinearly and averaged over the images (no visibility test,
     as in TRELLIS' dataset_toolkits/extract_feature.py; images on a black background);
  2. the sparse transformer encoder maps the (M, 1024) features to the posterior mean (M, 8).

The result is de-normalised (the decoder's input space), like Sam3DRunner.stage2's output.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf

from .. import paths
from ..geometry.align import RES

paths.add_sam3d_reference()

from sam3d_objects.model.backbone.dit.embedder.dino import Dino  # noqa: E402
from sam3d_objects.model.backbone.tdfy_dit.models.structured_latent_vae.base import SparseTransformerBase  # noqa: E402
from sam3d_objects.model.backbone.tdfy_dit.modules import sparse as sp  # noqa: E402


class SLatEncoder(SparseTransformerBase):
    """TRELLIS' SLatEncoder (the architecture of SAM 3D's slat_encoder.ckpt): returns the posterior mean."""

    def __init__(self, resolution, in_channels, model_channels, latent_channels, num_blocks, num_heads=None,
                 num_head_channels=64, mlp_ratio=4, attn_mode="swin", window_size=8, pe_mode="ape",
                 use_fp16=False, use_checkpoint=False, qk_rms_norm=False):
        super().__init__(in_channels=in_channels, model_channels=model_channels, num_blocks=num_blocks,
                         num_heads=num_heads, num_head_channels=num_head_channels, mlp_ratio=mlp_ratio,
                         attn_mode=attn_mode, window_size=window_size, pe_mode=pe_mode, use_fp16=use_fp16,
                         use_checkpoint=use_checkpoint, qk_rms_norm=qk_rms_norm)
        self.resolution = resolution
        self.out_layer = sp.SparseLinear(model_channels, 2 * latent_channels)
        if use_fp16:
            self.convert_to_fp16()

    def forward(self, x: sp.SparseTensor) -> torch.Tensor:
        h = super().forward(x)
        h = h.type(x.dtype)
        h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))
        return self.out_layer(h).feats.chunk(2, dim=-1)[0]


def load_encoder(device="cuda") -> SLatEncoder:
    cfg = OmegaConf.to_container(OmegaConf.load(paths.SAM3D_CKPTS / "slat_encoder.yaml"))
    cfg = {k: v for k, v in cfg.items() if not k.startswith("_") and k != "pretrained_ckpt_path"}
    enc = SLatEncoder(**cfg)
    enc.load_state_dict(torch.load(paths.SAM3D_CKPTS / "slat_encoder.ckpt", map_location="cpu", weights_only=True),
                        strict=True)
    return enc.requires_grad_(False).eval().to(device)


def find_dino(module: nn.Module) -> Dino:
    """The DINOv2 ViT-L/14-reg inside a SAM 3D condition embedder (its weights come with the generator)."""
    return next(m for m in module.modules() if isinstance(m, Dino))


@torch.no_grad()
def patch_features(dino: Dino, image: np.ndarray, mask: np.ndarray, layernorm: bool = False) -> torch.Tensor:
    """(H, W, 3) uint8 + (H, W) bool -> (1, 1024, 37, 37) DINOv2 patch features (pre-norm tokens)."""
    dev = dino.mean.device
    x = torch.as_tensor(image, device=dev).permute(2, 0, 1)[None].float() / 255
    x = x * torch.as_tensor(mask, device=dev)[None, None].float()  # black background
    x = F.interpolate(x, size=(518, 518), mode="bilinear", align_corners=False, antialias=True)
    x = (x - dino.mean) / dino.std
    bb = dino.backbone
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        tok = bb.forward_features(x)["x_prenorm"][:, bb.num_register_tokens + 1:].float()
    if layernorm:
        tok = F.layer_norm(tok, tok.shape[-1:])
    n = int(round(tok.shape[1] ** 0.5))
    return tok.permute(0, 2, 1).reshape(1, -1, n, n)


@torch.no_grad()
def voxel_features(dino: Dino, coords: torch.Tensor, affine: np.ndarray, views, layernorm: bool = False) -> torch.Tensor:
    """Mean over `views` (View: image, mask, K, w2c) of the patch features at each voxel centre. (M, 1024)."""
    dev = coords.device
    L = (coords.float() + 0.5) / RES - 0.5
    A = torch.as_tensor(affine, dtype=torch.float32, device=dev)
    X = L @ A[:3, :3].T + A[:3, 3]
    acc = torch.zeros(len(coords), 1024, device=dev)
    for v in views:
        f = patch_features(dino, v.image, v.mask, layernorm)
        w2c = torch.as_tensor(v.w2c, dtype=torch.float32, device=dev)
        K = torch.as_tensor(v.K, dtype=torch.float32, device=dev)
        c = X @ w2c[:3, :3].T + w2c[:3, 3]
        p = c @ K.T
        H, W = v.mask.shape
        uv = torch.stack([(p[:, 0] / p[:, 2] + 0.5) / W, (p[:, 1] / p[:, 2] + 0.5) / H], -1)  # K is pixel-centre
        g = (uv * 2 - 1).view(1, 1, -1, 2)
        acc += F.grid_sample(f, g, mode="bilinear", align_corners=False)[0, :, 0].T
    return acc / len(views)


@torch.no_grad()
def encode(enc: SLatEncoder, coords: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
    """coords (M, 3) long in the 64^3 cube, feats (M, 1024) -> SLat (M, 8), de-normalised."""
    c = torch.cat([torch.zeros_like(coords[:, :1]), coords], 1).int()
    return enc(sp.SparseTensor(coords=c, feats=feats.float())).float()
