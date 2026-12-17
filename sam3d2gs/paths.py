"""Where external code and weights live. Override with environment variables.

  SAM3D_REFERENCE  the read-only SAM 3D Objects reference copy (code)
  SAM3D_CKPTS      the SAM 3D weights as a flat directory (the HF checkpoint folder + MoGe model.pt).
                   Used directly, not through the reference copy's ckpts/ symlinks: the training
                   platform's /data (Alluxio fuse) does not resolve symlinks.
  DA3_ROOT         Depth-Anything-3 source checkout (its src/ is put on sys.path)
  DA3_PYLIB        extra site dir with DA3's pip dependencies (pip --target)
  DA3_WEIGHTS      DA3-GIANT-1.1 weights directory
"""

import os
import sys
from pathlib import Path

REMOTE_ROOT = Path("/data/datasets/jinsen/SAM3D2GS")
REPO_ROOT = Path(__file__).resolve().parent.parent


def _first_existing(*candidates) -> Path:
    for c in candidates:
        if c and Path(c).exists():
            return Path(c)
    return Path(candidates[-1])


SAM3D_REFERENCE = _first_existing(os.environ.get("SAM3D_REFERENCE"), REPO_ROOT / "SAM-3D-Objects",
                                  REMOTE_ROOT / "SAM-3D-Objects")
SAM3D_CKPTS = Path(os.environ.get("SAM3D_CKPTS", "/data/datasets/sam3d/checkpoints/hf"))
DA3_ROOT = Path(os.environ.get("DA3_ROOT", REMOTE_ROOT / "third_party" / "Depth-Anything-3"))
DA3_PYLIB = Path(os.environ.get("DA3_PYLIB", REMOTE_ROOT / "third_party" / "pylib"))
DA3_WEIGHTS = Path(os.environ.get("DA3_WEIGHTS", REMOTE_ROOT / "third_party" / "ckpts" / "DA3-GIANT-1.1"))


def add_sam3d_reference():
    if str(SAM3D_REFERENCE) not in sys.path:
        sys.path.insert(0, str(SAM3D_REFERENCE))


def add_da3():
    for p in (DA3_ROOT / "src", DA3_PYLIB):
        if p.exists() and str(p) not in sys.path:
            sys.path.append(str(p))
