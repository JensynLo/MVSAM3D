"""CPU checks for the shared latent with deterministic stand-ins for the GPU model."""

import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sam3d2gs.fusion import inloop
from sam3d2gs.fusion.model import ViewModel


def test_weighted_euler_steps():
    struct = ViewModel(torch.ones(1, 1, 1), torch.zeros(8, 1, 1, 1), np.eye(4), [])
    models = [ViewModel(struct.occ, struct.feat, np.eye(4), []) for _ in range(2)]
    struct.used = models
    struct.stats = {"views": 2}
    struct.weights = torch.tensor([[0.25], [0.75]])

    def velocity(x, t, cond, cb):
        assert cb.tolist() == [[0, 0, 0, 0]]
        assert cb.dtype == np.int32
        return torch.full_like(x, cond)

    gen = SimpleNamespace(_prepare_t=lambda: torch.tensor([1., .5, 0.]), _generate_dynamics=velocity)
    runner = SimpleNamespace(device=torch.device("cpu"), dtype=torch.float16, slat_gen=gen,
                             slat_preprocessor=None, _preprocess=lambda rgba, _: ({"value": rgba}, None),
                             slat_emb=lambda value: value, slat_std=2., slat_mean=1.)
    with torch.random.fork_rng(devices=[]), patch.object(inloop, "fuse", return_value=struct), \
            patch.object(torch, "autocast", return_value=nullcontext()):
        noise = torch.randn(1, 8, generator=torch.Generator().manual_seed(42))
        for weighting, expected in (("vis", 3.5), ("uniform", 3.)):
            out = inloop.slat_inloop(runner, models, [2., 4.], weighting=weighting)
            torch.testing.assert_close(out.sparse()[1], (noise - expected) * 2 + 1)
            assert out.stats == {"views": 2, "inloop_voxels": 1, "weighting": weighting}
        def shortcut(x, t, d, cond, cb):
            assert d == 0.5
            return velocity(x, t, cond, cb)

        runner.slat_gen = SimpleNamespace(_prepare_t_and_d=lambda: (gen._prepare_t(), 0.5),
                                          _generate_dynamics=shortcut)
        out = inloop.slat_inloop(runner, models, [2., 4.])
        torch.testing.assert_close(out.sparse()[1], (noise - 3.5) * 2 + 1)
