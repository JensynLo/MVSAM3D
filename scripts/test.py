#!/usr/bin/env python
"""Inference on any set of calibrated views (no dataset adapter needed): fused 3DGS as .ply.

Input directory:
  views.json   {"views": [{"image": "a.png", "mask": "a_mask.png", "K": [[..3x3..]], "w2c": [[..4x4..]]}, ...]}
               K: pixels, pixel centres at integer coordinates; w2c: OpenCV (x right, y down, z forward).
               "mask" may be omitted when the image has an alpha channel.
Outputs <out>/fused.ply, and with --singles also single_<i>.ply per view.

    XFORMERS_DISABLED=1 python scripts/test.py --input my_object/ --ckpt runs/exp/last.pt --out out/
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import torch

from sam3d2gs.data.types import View
from sam3d2gs.depth.da3 import DA3Depth
from sam3d2gs.engine import fuse_kwargs, load_net
from sam3d2gs.fusion.model import fuse
from sam3d2gs.pipeline import forward_views
from sam3d2gs.render import decode_model, save_ply
from sam3d2gs.sam3d.runner import Sam3DRunner


def load_views(d: Path):
    views = []
    for v in json.loads((d / "views.json").read_text())["views"]:
        img = cv2.imread(str(d / v["image"]), cv2.IMREAD_UNCHANGED)
        rgb = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(d / v["mask"]), cv2.IMREAD_GRAYSCALE) > 127 if "mask" in v else img[..., 3] > 127
        views.append(View(image=rgb, mask=mask, K=np.array(v["K"], dtype=np.float64), w2c=np.array(v["w2c"], dtype=np.float64)))
    return views


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--ckpt", default=None, help="omit for the untrained fusion")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--singles", action="store_true")
    args = ap.parse_args()
    views = load_views(args.input)
    runner = Sam3DRunner()
    da3 = DA3Depth()
    results = forward_views(runner, da3, views, list(range(len(views))))
    da3.close()
    net, model_cfg = None, {}
    if args.ckpt:
        net, ck = load_net(args.ckpt, runner)
        model_cfg = ck["config"]["model"]
    models = [r.to_model(v) for r, v in zip(results, views)]
    args.out.mkdir(parents=True, exist_ok=True)
    save_ply(decode_model(runner, fuse(models, net=net, **fuse_kwargs(model_cfg))), args.out / "fused.ply")
    if args.singles:
        for i, m in enumerate(models):
            save_ply(decode_model(runner, m), args.out / f"single_{i}.ply")
    print(f"wrote {args.out / 'fused.ply'}")


if __name__ == "__main__":
    main()
