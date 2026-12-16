"""Single-view SAM 3D forwards with the models resident, on top of the read-only reference pipeline
(`paths.SAM3D_REFERENCE`, never modified).

Same sampling as the reference `Sam3DPipeline.run` (25 + 25 Euler steps, CFG), except that the stage-1
pointmap is supplied (metric, from DA3 + the GT camera) instead of MoGe, and the result is returned as
raw pieces: active voxel coords (after the reference >42k downsampling), the decoded pose, and the
SLat features (de-normalised). The Gaussian decoder is exposed separately and is differentiable.
"""

from pathlib import Path

import numpy as np
import torch

from .. import paths
from ..utils import release_host_memory

paths.add_sam3d_reference()

from sam3d_objects.model.backbone.tdfy_dit.modules import sparse as sp  # noqa: E402
from sam3d_objects.pipeline import pose as pose_utils  # noqa: E402
from sam3d_objects.pipeline.inference import _MOGE_TO_P3D, Sam3DPipeline  # noqa: E402
from sam3d_objects.pipeline.sparse_structure import downsample_sparse_structure  # noqa: E402

from sam3d_objects import paths as _ref_paths  # noqa: E402

from .attention import patch_reference  # noqa: E402

patch_reference()  # windowed attention without the dense all-token mask (see attention.py)


class _FlatCheckpoints(_ref_paths.CheckpointPaths):
    """The reference expects <root>/sam3d/<file> and <root>/moge/model.pt; read a flat directory
    (paths.SAM3D_CKPTS) instead, so no symlinks are needed."""

    def __init__(self, root):
        self.root = Path(root)
        self.moge = self.root / "model.pt"

    def sam3d(self, filename: str) -> str:
        return str(self.root / filename)


def _checkpoint_root():
    if (paths.SAM3D_CKPTS / "pipeline.yaml").exists():
        _ref_paths.CheckpointPaths = _FlatCheckpoints  # looked up at runtime by the reference pipeline
        return paths.SAM3D_CKPTS
    return paths.SAM3D_REFERENCE / "ckpts"  # reference layout (e.g. the local copy with its own ckpts/)

COMPONENTS = ("stage1", "stage2", "decoder")



class Sam3DRunner(Sam3DPipeline):
    def __init__(self, components=COMPONENTS, device: str = "cuda", checkpoint_decoder: bool = False):
        super().__init__(ckpt_root=_checkpoint_root(), device=device)
        opt = self.opt
        if "stage1" in components:
            self.ss_gen, self.ss_emb = self._load_generator_stage("ss_generator")
            self.ss_dec = self._load_flat("ss_decoder")
            g = self.ss_gen
            g.no_shortcut = True
            g.inference_steps = opt["ss_inference_steps"]
            g.rescale_t = opt["ss_rescale_t"]
            g.reverse_fn.strength = opt["ss_cfg_strength"]
            g.reverse_fn.interval = list(opt["ss_cfg_interval"])
            g.reverse_fn.unconditional_handling = "add_flag"
        if "stage2" in components:
            self.slat_gen, self.slat_emb = self._load_generator_stage("slat_generator")
            g = self.slat_gen
            g.no_shortcut = True
            g.inference_steps = opt["slat_inference_steps"]
            g.rescale_t = opt["slat_rescale_t"]
            g.reverse_fn.strength = opt["slat_cfg_strength"]
            g.reverse_fn.interval = list(opt["slat_cfg_interval"])
        if "decoder" in components:
            self.gs_dec = self._load_flat("slat_decoder_gs")
            for b in self.gs_dec.blocks:  # recompute block activations in backward (training)
                b.use_checkpoint = checkpoint_decoder
        self.slat_mean = self.slat_mean.to(self.device)
        self.slat_std = self.slat_std.to(self.device)
        release_host_memory()

    @staticmethod
    def pointmap_from_cv(points_cv: np.ndarray) -> torch.Tensor:
        """(H, W, 3) OpenCV-camera points (invalid = NaN) -> (3, H, W) stage-1 pointmap (PyTorch3D)."""
        p = torch.as_tensor(points_cv, dtype=torch.float32) * _MOGE_TO_P3D
        p = torch.where(p.isfinite(), p, torch.full_like(p, float("nan")))
        return p.permute(2, 0, 1).contiguous()

    @torch.no_grad()
    def stage1(self, rgba: np.ndarray, pointmap: torch.Tensor, seed: int = 42) -> dict:
        """Returns active coords (M, 3) int (after >42k downsampling) and the decoded pose
        (rotation wxyz, translation, scale; canonical -> PyTorch3D camera, downsampling included)."""
        with self.device:
            ss_input, moments = self._preprocess(rgba, self.ss_preprocessor, pointmap=pointmap.to(self.device))
            torch.manual_seed(seed)
            shapes = {k: (1, v.pos_emb.shape[0], v.input_layer.in_features)
                      for k, v in self.ss_gen.reverse_fn.backbone.latent_mapping.items()}
            with torch.autocast(device_type="cuda", dtype=self.dtype):
                cond = self.ss_emb(**ss_input)
                latents = self.ss_gen(shapes, self.device, cond)
                logits = self.ss_dec(latents["shape"].permute(0, 2, 1).contiguous().view(1, 8, 16, 16, 16))
            coords = torch.argwhere(logits > 0)[:, [0, 2, 3, 4]].int()
            if len(coords) == 0:
                raise RuntimeError("empty sparse structure")
            coords, factor = downsample_sparse_structure(coords)
            pose = pose_utils.decode_pose({k: v.float() for k, v in latents.items() if k != "shape"},
                                          moments["pointmap_scale"], moments["pointmap_shift"], factor)
        return {"coords": coords[:, 1:].cpu().numpy().astype(np.int16), "downsample": int(factor),
                "rotation": pose.rotation.cpu().double().numpy().reshape(4),
                "translation": pose.translation.cpu().double().numpy().reshape(3),
                "scale": pose.scale.cpu().double().numpy().reshape(3)}

    @torch.no_grad()
    def stage2(self, rgba: np.ndarray, coords: np.ndarray, seed: int = 42) -> np.ndarray:
        """SLat features (M, 8), de-normalised, for the given active coords, conditioned on rgba."""
        with self.device:
            slat_input, _ = self._preprocess(rgba, self.slat_preprocessor)
            torch.manual_seed(seed)
            c = torch.as_tensor(coords, dtype=torch.int32, device=self.device)
            c = torch.cat([torch.zeros_like(c[:, :1]), c], 1)
            with torch.autocast(device_type="cuda", dtype=self.dtype):
                cond = self.slat_emb(**slat_input)
                feats = self.slat_gen((1, len(c), 8), self.device, cond, c.cpu().numpy())
        return (feats[0].float() * self.slat_std + self.slat_mean).cpu().numpy()

    def decode(self, coords: torch.Tensor, feats: torch.Tensor):
        """Differentiable Gaussian decoding in the canonical cube. coords (M, 3) int, feats (M, 8)
        de-normalised. Returns the reference `Gaussian` (xyz in [-0.5, 0.5]^3)."""
        c = torch.cat([torch.zeros_like(coords[:, :1]), coords], 1).int()
        return self.gs_dec(sp.SparseTensor(coords=c, feats=feats.float()))[0]
