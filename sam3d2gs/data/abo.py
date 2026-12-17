"""ABO adapter: Blender renders of Amazon Berkeley Objects on the shared disk.

    <root>/rendered/<obj>/{000000..000031}.png   RGB, white background, 1024^2
    <root>/rendered/<obj>/mask_<image>           foreground alpha, uint8
    <root>/rendered/<obj>/camera_params.json     frames[i] = {image, K, w2c}; OpenCV, pixel-centre K
    <root>/depth512/<obj>/depth_<i:06d>.exr      Blender z-depth, 512^2, channel "V", background 0
    <root>/depth512/<obj>/camera_params.json     same cameras at 512^2
    <root>/split.json                            {"val_scenes": [...]}; train = every other object
"""

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .types import ObjectRecord, View


class ABOSource:
    def __init__(self, root: str = "/data/datasets/ABO"):
        self.root = Path(root)

    # Each cache is bounded and keyed by source so reopening a dataset reads fresh metadata.
    @lru_cache(maxsize=1)  # noqa: B019 - preserve source-based eviction
    def _split(self) -> dict:
        val = sorted(json.loads((self.root / "split.json").read_text())["val_scenes"])
        rendered = sorted(p.name for p in (self.root / "rendered").iterdir()
                          if (p / "camera_params.json").exists())
        vs = set(val)
        available = set(rendered)
        return {"val": [o for o in val if o in available], "train": [o for o in rendered if o not in vs]}

    def list_objects(self, split: str) -> list:
        return self._split()[split]

    @lru_cache(maxsize=256)  # noqa: B019 - preserve source-based eviction
    def _frames(self, obj: str) -> tuple:
        return tuple(json.loads((self.root / "rendered" / obj / "camera_params.json").read_text())["frames"])

    @lru_cache(maxsize=256)  # noqa: B019 - preserve source-based eviction
    def _depth_frames(self, obj: str) -> tuple:
        return tuple(json.loads((self.root / "depth512" / obj / "camera_params.json").read_text())["frames"])

    def num_views(self, obj: str) -> int:
        return len(self._frames(obj))

    def cameras(self, obj: str):
        fr = self._frames(obj)
        return [np.array(f["K"], dtype=np.float64) for f in fr], [np.array(f["w2c"], dtype=np.float64) for f in fr]

    # ------------------------------------------------------------------- load
    def _depth(self, obj: str, i: int) -> np.ndarray:
        import OpenEXR
        ch = OpenEXR.File(str(self.root / "depth512" / obj / f"depth_{i:06d}.exr")).parts[0].channels
        d = np.asarray(ch["V"].pixels, dtype=np.float32)
        d[~np.isfinite(d) | (d > 1e4)] = 0
        return d

    def load(self, obj: str, views: list | None = None, depth: bool = False, images: bool = True) -> ObjectRecord:
        frames = self._frames(obj)
        ids = list(range(len(frames))) if views is None else [int(v) for v in views]
        out = []
        for i in ids:
            f = frames[i]
            d = self.root / "rendered" / obj
            rgb = cv2.cvtColor(cv2.imread(str(d / f["image"])), cv2.COLOR_BGR2RGB) if images else None
            mask = cv2.imread(str(d / f"mask_{f['image']}"), cv2.IMREAD_GRAYSCALE) > 127
            v = View(image=rgb, mask=mask, K=np.array(f["K"], dtype=np.float64), w2c=np.array(f["w2c"], dtype=np.float64))
            if depth:
                v.depth = self._depth(obj, i)
                v.depth_K = np.array(self._depth_frames(obj)[i]["K"], dtype=np.float64)
            out.append(v)
        return ObjectRecord(obj_id=obj, views=out, view_ids=ids)
