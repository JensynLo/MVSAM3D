"""Completion network: SLat features for the active voxels no input view sees.

Input, per model j (any number N), resampled into the reference cube: normalised features (8),
occupancy (1), visibility (1) and the direction to its cameras in cube axes (3). A shared 3D-conv
encoder embeds each model, an attention pooling over the N models (plus mean and max) makes it
permutation invariant, and a 3D-conv head predicts a correction to the per-voxel mean feature and a
keep logit (whether the voxel exists at all; the fusion's unseen occupancy is a deliberate superset).
The feature head starts at zero correction and the keep head at keep ~ 0.73 (kept, but close enough to
the 0.5 threshold that deletions can be learnt quickly).
"""

import torch
import torch.nn as nn

from ..geometry.align import RES


class CompletionNet(nn.Module):
    def __init__(self, slat_mean, slat_std, channels: int = 32):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(slat_mean, dtype=torch.float32).view(1, 8, 1))
        self.register_buffer("std", torch.as_tensor(slat_std, dtype=torch.float32).view(1, 8, 1))
        C = channels
        self.enc = nn.Sequential(nn.Conv3d(13, C, 3, padding=1), nn.GELU(), nn.Conv3d(C, C, 3, padding=1), nn.GELU())
        self.score = nn.Conv3d(C, 1, 1)
        self.trunk = nn.Sequential(nn.Conv3d(3 * C, C, 3, padding=1), nn.GELU())
        self.feat_head = nn.Conv3d(C, 8, 1)
        self.keep_head = nn.Conv3d(C, 1, 1)
        nn.init.zeros_(self.feat_head.weight)
        nn.init.zeros_(self.feat_head.bias)
        nn.init.zeros_(self.keep_head.weight)
        nn.init.constant_(self.keep_head.bias, 1.0)  # sigmoid(1) ~ 0.73

    def forward(self, f, o, vis, dirs):
        """f (N, 8, P), o (N, P), vis (N, P), dirs (N, 3, P) with P = 64^3 -> ((8, P) de-normalised delta,
        (P,) keep logit)."""
        N = f.shape[0]
        fn = (f - self.mean) / self.std * o[:, None]
        x = torch.cat([fn, o[:, None], vis[:, None], dirs], 1).view(N, 13, RES, RES, RES)
        h = self.enc(x)                                   # (N, C, D, H, W)
        a = torch.softmax(self.score(h), dim=0)           # attention over the N models
        pooled = torch.cat([(a * h).sum(0), h.mean(0), h.max(0).values], 0)[None]
        h = self.trunk(pooled)
        return self.feat_head(h)[0].view(8, -1) * self.std[0], self.keep_head(h)[0].view(-1)
