"""Exercise shared latent updates on CPU with deterministic generator inputs."""

import sys
import unittest
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sam3d2gs.fusion import inloop
from sam3d2gs.fusion.model import FusedViewModel, ViewModel


class TestInloop(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(torch.random.fork_rng(devices=[]))
        self.stack.enter_context(patch.object(torch, "autocast", return_value=nullcontext()))
        self.struct = FusedViewModel(torch.ones(1, 1, 1), torch.zeros(8, 1, 1, 1), np.eye(4), [])
        self.models = [ViewModel(self.struct.occ, self.struct.feat, np.eye(4), []) for _ in range(2)]
        self.struct.used = self.models
        self.struct.stats = {"views": 2}
        self.struct.weights = torch.tensor([[0.25], [0.75]])
        self.stack.enter_context(patch.object(inloop, "fuse", return_value=self.struct))
        self.gen = SimpleNamespace(_prepare_t=lambda: torch.tensor([1., .5, 0.]), _generate_dynamics=self.velocity)
        self.runner = SimpleNamespace(device=torch.device("cpu"), dtype=torch.float16, slat_gen=self.gen,
                                      slat_preprocessor=None, _preprocess=lambda rgba, _: ({"value": rgba}, None),
                                      slat_emb=lambda value: value, slat_std=2., slat_mean=1.)
        self.noise = torch.randn(1, 8, generator=torch.Generator().manual_seed(42))

    def velocity(self, x, t, cond, cb):
        assert cb.tolist() == [[0, 0, 0, 0]]
        assert cb.dtype == np.int32
        return torch.full_like(x, cond)

    def check_weights(self, weighting, expected):
        out = inloop.slat_inloop(self.runner, self.models, [2., 4.], weighting=weighting)
        torch.testing.assert_close(out.sparse()[1], (self.noise - expected) * 2 + 1)
        assert out.stats == {"views": 2, "inloop_voxels": 1, "weighting": weighting}

    def test_visibility(self):
        self.check_weights("vis", 3.5)

    def test_uniform(self):
        self.check_weights("uniform", 3.)

    def test_shortcut(self):
        def shortcut(x, t, d, cond, cb):
            assert d == 0.5
            return self.velocity(x, t, cond, cb)

        self.runner.slat_gen = SimpleNamespace(_prepare_t_and_d=lambda: (self.gen._prepare_t(), 0.5),
                                               _generate_dynamics=shortcut)
        out = inloop.slat_inloop(self.runner, self.models, [2., 4.])
        torch.testing.assert_close(out.sparse()[1], (self.noise - 3.5) * 2 + 1)

    def test_scheduled(self):
        frames = [inloop.prepare_frame(self.runner, torch.zeros(1, 3), np.eye(4), np.eye(4), cond=v)
                  for v in (2., 4.)]
        steps = []

        def policy(i, n):
            steps.append((i, n))
            return torch.eye(2)[:, i:i+1]

        out = inloop.joint_denoise(self.runner, self.struct, frames, policy, 42)
        assert steps == [(0, 2), (1, 2)]
        torch.testing.assert_close(out.sparse()[1], (self.noise - 3.) * 2 + 1)

    def test_collisions_use_first_latent_and_scatter_back(self):
        struct = ViewModel(torch.ones(4, 1, 1), torch.zeros(8, 4, 1, 1), np.eye(4), [])
        coords = torch.argwhere(struct.active)
        transform = np.eye(4)
        transform[0, 0] = -2
        frame = inloop.prepare_frame(self.runner, coords, np.eye(4), transform, cond=1.)
        assert frame["first"].tolist() == [2, 0]
        assert frame["inv"].tolist() == [1, 1, 0, 0]
        self.gen._prepare_t = lambda: torch.tensor([1., 0.])
        self.gen._generate_dynamics = lambda x, t, cond, cb: x
        noise = torch.randn(4, 8, generator=torch.Generator().manual_seed(42))
        out = inloop.joint_denoise(self.runner, struct, [frame], torch.ones(1, 4), 42)
        expected = noise - noise[[0, 0, 2, 2]]
        torch.testing.assert_close(out.sparse()[1], expected * 2 + 1)


if __name__ == "__main__":
    unittest.main()
