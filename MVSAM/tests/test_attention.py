"""padded_sdpa must match the reference masked_sdpa (needs the SAM 3D reference code, a GPU).

    python tests/test_attention.py
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sam3d2gs import paths

paths.add_sam3d_reference()
from sam3d_objects.model.backbone.tdfy_dit.modules.sparse.attention.masked_sdpa import masked_sdpa  # noqa: E402

from sam3d2gs.sam3d.attention import padded_sdpa  # noqa: E402


def test_matches_reference():
    torch.manual_seed(0)
    for lens_q, lens_k in [([5, 17, 1, 64], None), ([3, 9], [7, 2])]:
        lens_k = lens_k or lens_q
        H, C = 4, 16
        q = torch.randn(1, sum(lens_q), H, C, device="cuda")
        k = torch.randn(1, sum(lens_k), H, C, device="cuda")
        v = torch.randn(1, sum(lens_k), H, C, device="cuda")
        ref = masked_sdpa(q, k, v, lens_q, lens_k)
        out = padded_sdpa(q, k, v, lens_q, lens_k, max_batch_elems=500)  # also exercises chunking
        assert out.shape == ref.shape and torch.allclose(out, ref, atol=1e-5), (out - ref).abs().max()


if __name__ == "__main__":
    test_matches_reference()
    print("ok test_matches_reference")
