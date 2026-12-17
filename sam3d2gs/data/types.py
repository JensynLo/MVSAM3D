"""What the project needs from a dataset, independent of any particular one.

An object is a set of calibrated views. Nothing else (no GT mesh, no split of the views): which views
are inputs and which supervise / evaluate is decided by a `ViewSampler`.

Conventions: K in pixel units with pixel centres at integer coordinates (u = fx x / z + cx);
w2c is OpenCV (x right, y down, z forward), in the dataset's world units.
"""

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass
class View:
    image: np.ndarray | None            # (H, W, 3) uint8; None when loaded with images=False
    mask: np.ndarray                       # (H, W) bool, object foreground
    K: np.ndarray                          # (3, 3)
    w2c: np.ndarray                        # (4, 4)
    depth: np.ndarray | None = None     # z-depth, 0 = none; evaluation only
    depth_K: np.ndarray | None = None   # K of `depth` when its resolution differs from the image

    @property
    def c2w(self) -> np.ndarray:
        return np.linalg.inv(self.w2c)

    @property
    def rgba(self) -> np.ndarray:
        """SAM 3D's input format: RGB + mask as alpha."""
        if self.image is None:
            raise ValueError("View.rgba requires RGB data. Load the view with images=True.")
        return np.concatenate([self.image, (self.mask * 255).astype(np.uint8)[..., None]], -1)


@dataclass
class ObjectRecord:
    obj_id: str
    views: list = field(default_factory=list)  # list[View]; indices are the dataset's view ids
    view_ids: list | None = None            # ids of `views` when only a subset was loaded

    def __post_init__(self):
        if self.view_ids is None:
            self.view_ids = list(range(len(self.views)))

    def view(self, vid: int) -> View:
        return self.views[self.view_ids.index(vid)]


class ObjectSource(Protocol):
    """A dataset adapter. Register implementations in `sam3d2gs.data.SOURCES`."""

    def list_objects(self, split: str) -> list: ...

    def num_views(self, obj_id: str) -> int: ...

    def cameras(self, obj_id: str) -> tuple:
        """(Ks, w2cs) of all views, cheap (no images), for view selection."""
        ...

    def load(self, obj_id: str, views: list | None = None, depth: bool = False, images: bool = True) -> ObjectRecord:
        """images=False: masks and cameras only (cheap; e.g. for carving)."""
        ...
