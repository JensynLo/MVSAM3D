#!/usr/bin/env python
"""Inference on any set of calibrated views (no dataset adapter needed): fused 3DGS as .ply.

Input directory:
  views.json   {"views": [{"image": "a.png", "mask": "a_mask.png", "K": [[..3x3..]], "w2c": [[..4x4..]]}, ...]}
               K: pixels, pixel centres at integer coordinates; w2c: OpenCV (x right, y down, z forward).
               Images and masks must be square and match in size within each view.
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

from sam3d2gs.data.types import View


def load_views(d: Path) -> list[View]:
    views = []
    for i, v in enumerate(json.loads((d / "views.json").read_text())["views"], 1):
        image_path = d / v["image"]
        label = f"View {i} ({image_path})"
        img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"{label}: could not read image.")
        if img.ndim != 3 or img.shape[2] not in (3, 4):
            raise ValueError(f"{label}: expected a color image (RGB or RGBA).")
        h, w = img.shape[:2]
        if h != w:
            raise ValueError(f"{label}: image must be square, got {w}x{h}.")

        if "mask" in v:
            mask_path = d / v["mask"]
            mask_img = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask_img is None:
                raise ValueError(f"{label}: could not read mask ({mask_path}).")
            mh, mw = mask_img.shape
            if (mh, mw) != (h, w):
                raise ValueError(
                    f"{label}: mask ({mask_path}) is {mw}x{mh}; "
                    f"expected {w}x{h} to match the image."
                )
        elif img.shape[2] == 4:
            mask_img = img[..., 3]
        else:
            raise ValueError(f'{label}: specify a "mask" or use an image with alpha.')

        views.append(
            View(
                image=cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2RGB),
                mask=mask_img > 127,
                K=np.array(v["K"], dtype=np.float64),
                w2c=np.array(v["w2c"], dtype=np.float64),
            )
        )
    return views


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--ckpt", default=None, help="omit for the untrained fusion")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--singles", action="store_true")
    args = ap.parse_args()
    try:
        views = load_views(args.input)
    except ValueError as exc:
        ap.error(str(exc))

    # Validate every view before importing the model stack.
    import torch

    from sam3d2gs.depth.da3 import DA3Depth
    from sam3d2gs.engine import fuse_kwargs, load_net
    from sam3d2gs.fusion.model import fuse
    from sam3d2gs.pipeline import forward_views
    from sam3d2gs.render import decode_model, save_ply
    from sam3d2gs.sam3d.runner import Sam3DRunner

    with torch.no_grad():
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
        fused = fuse(models, net=net, **fuse_kwargs(model_cfg))
        save_ply(decode_model(runner, fused), args.out / "fused.ply")
        if args.singles:
            for i, m in enumerate(models):
                save_ply(decode_model(runner, m), args.out / f"single_{i}.ply")
        print(f"wrote {args.out / 'fused.ply'}")


if __name__ == "__main__":
    main()
