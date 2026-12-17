"""YAML configs: defaults <- yaml file <- command-line `--a.b=value` overrides.

Unknown keys (in the file or on the command line) are errors, so a typo never silently falls back to
a default. Values on the command line are parsed as YAML scalars (`--train.lr=1e-4`, `--data.n=[2,4]`).
"""

import copy
from pathlib import Path

import yaml

DEFAULTS = {
    "data": {
        "source": "abo",
        "source_args": {},           # adapter keyword arguments (e.g. root)
        "split": "train",
        "max_objects": None,         # first N objects of the split (sorted); None = all
        "pool_size": 8,              # views cached per object (single-side nearest set)
        "n_inputs": [2, 8],          # inputs per training sample, inclusive range, drawn from the pool
        "n_targets": 4,              # supervision views per step (non-input views)
        "render_res": 256,
        "cache_root": "/data/datasets/jinsen/SAM3D2GS/cache/abo",
    },
    "model": {
        "k": 3,                      # views fused per seen voxel (1 = the nearest seeing view)
        "band": 1.5,                 # visible band behind the front surface, voxels
        "seen_occ": "max",           # occupancy of seen voxels: max | weighted (mean of the views seeing it)
        "unseen_occ": "vote",        # candidates for unseen voxels: vote (>= half the views) | union | mean; the net prunes
        "max_residual": 3.0,         # drop views whose mask-registration residual exceeds this (px)
        "unseen_feat": "mean",       # base features of unseen voxels: mean | nearest (occupying view)
        "net_channels": 32,
        "use_net": True,
    },
    "train": {
        "lr": 3e-4,
        "steps": 20000,
        "ckpt_every": 100,
        "monitor_every": 500,
        "log_every": 10,
        "ssim_weight": 0.2,
        "mask_weight": 0.5,
        "keep_lr_mult": 1.0,         # learning-rate multiplier of the network's keep head
        "keep_weight": 1.0,          # BCE of the keep head against the supervision views' visual hull
        "seed": 0,
        "num_workers": 4,
    },
    "out": None,                     # run directory
}


def _merge(base: dict, new: dict, path=""):
    for k, v in new.items():
        if k not in base:
            raise KeyError(f"unknown config key: {path}{k}")
        if isinstance(base[k], dict) and base[k] and isinstance(v, dict) and k != "source_args":
            _merge(base[k], v, f"{path}{k}.")
        else:
            base[k] = v
    return base


def _scalar(text: str):
    """YAML scalar, except that "1e-4" is a float (YAML 1.1 reads it as a string)."""
    v = yaml.safe_load(text)
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            pass
    return v


def load_config(path=None, overrides=(), defaults=DEFAULTS) -> dict:
    cfg = copy.deepcopy(defaults)
    if path:
        _merge(cfg, yaml.safe_load(Path(path).read_text()) or {})
    for o in overrides:
        assert o.startswith("--") and "=" in o, f"override must look like --a.b=value: {o}"
        key, val = o[2:].split("=", 1)
        node = {}
        cur = node
        parts = key.split(".")
        for p in parts[:-1]:
            cur[p] = {}
            cur = cur[p]
        cur[parts[-1]] = _scalar(val)
        _merge(cfg, node)
    return cfg


def save_config(cfg: dict, path: Path):
    Path(path).write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
