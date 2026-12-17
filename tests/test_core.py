"""Unit tests that need no dataset and no SAM 3D weights (torch required; CUDA used when present).
Plain functions: run with `python tests/test_core.py` (the sam3d env has no pytest) or with pytest.
"""

import sys
import tempfile
from pathlib import Path
from unittest import SkipTest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sam3d2gs.config import load_config
from sam3d2gs.data.samplers import FixedSampler, NearestSampler, view_directions
from sam3d2gs.fusion.model import ViewModel, fuse, resample
from sam3d2gs.geometry.align import (
    pose_to_affine,
    quat_to_matrix,
    similarity_parts,
    voxel_centers,
)
from sam3d2gs.geometry.camera import Cam, world_up

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def ring_cameras(n=8, dist=3.0, f=300.0, res=256):
    """n cameras on a horizontal ring looking at the origin (OpenCV), with full masks."""
    w2cs = []
    for a in np.linspace(0, 2 * np.pi, n, endpoint=False):
        c = np.array([dist * np.cos(a), dist * np.sin(a), 0.5])
        z = -c / np.linalg.norm(c)
        x = np.cross(z, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        R = np.stack([x, y, z])
        w2c = np.eye(4)
        w2c[:3, :3], w2c[:3, 3] = R, -R @ c
        w2cs.append(w2c)
    K = np.array([[f, 0, res / 2 - 0.5], [0, f, res / 2 - 0.5], [0, 0, 1]])
    return K, w2cs


def raises(exc, fn, *a):
    try:
        fn(*a)
    except exc:
        return True
    return False


def test_config_overrides_and_unknown_keys():
    cfg = load_config(None, ["--train.lr=1e-3", "--data.n_inputs=[2,4]"])
    assert cfg["train"]["lr"] == 1e-3 and cfg["data"]["n_inputs"] == [2, 4]
    assert raises(KeyError, load_config, None, ["--train.lrr=1"])
    p = Path(tempfile.mkdtemp()) / "c.yaml"
    p.write_text("model: {kk: 1}\n")
    assert raises(KeyError, load_config, p)


def test_samplers():
    _, w2cs = ring_cameras(8)
    rng = np.random.default_rng(0)
    inp, tgt = NearestSampler(2, 4).split(w2cs, rng)
    assert 2 <= len(inp) <= 4 and sorted(inp + tgt) == list(range(8))
    d = view_directions(w2cs)
    assert all(d[inp[0]] @ d[i] > 0 for i in inp)  # one side
    inp, tgt = NearestSampler(3, 3).split(w2cs, rng, candidates=[0, 1, 2, 3])
    assert set(inp) <= {0, 1, 2, 3}
    assert FixedSampler([5, 1]).split(w2cs) == ([5, 1], [0, 2, 3, 4, 6, 7])


def test_pose_affine_matches_reference_convention():
    rng = np.random.default_rng(1)
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    t, s = rng.normal(size=3), 0.7
    w2c = np.eye(4)
    A = pose_to_affine(q, t, [s, s, s], w2c)
    p = rng.normal(size=(5, 3))
    expected = ((p * s) @ quat_to_matrix(q) + t) * np.array([-1, -1, 1])  # row-vector pose, P3D -> OpenCV
    assert np.allclose(p @ A[:3, :3].T + A[:3, 3], expected)
    s2, R2, _t2 = similarity_parts(A)
    assert np.isclose(s2, s) and np.allclose(R2 @ R2.T, np.eye(3))


def test_world_up():
    _, w2cs = ring_cameras(8)
    assert np.allclose(world_up(w2cs), [0, 0, 1], atol=1e-6)        # cameras look down at the origin
    assert np.allclose(world_up(w2cs[:2]), [0, 0, 1], atol=1e-6)    # two views 45 deg apart suffice
    up1 = world_up(w2cs[:1])                                         # one view: its image-up (tilted)
    assert up1[2] > 0.9 and not np.allclose(up1, [0, 0, 1])


def synthetic_model(cams, affine, seed=0):
    rng = np.random.default_rng(seed)
    g = np.indices((64, 64, 64)).reshape(3, -1).T
    keep = (np.abs(voxel_centers(g)) < 0.25).all(1)
    coords = g[keep]
    feats = rng.normal(size=(len(coords), 8)).astype(np.float32)
    return ViewModel.from_sparse(coords, feats, affine, cams, 2.0, [cams[0].vid], DEV)


def test_resample_identity_and_fuse_of_copies():
    K, w2cs = ring_cameras(4)
    cams = [Cam(i, K, w, np.ones((256, 256), bool)) for i, w in enumerate(w2cs)]
    A = np.eye(4)
    A[:3, :3] *= 1.2
    m = synthetic_model(cams[:2], A)
    o, f = resample(m, m.world_points())
    assert torch.allclose(o.view(64, 64, 64), m.occ)
    act = m.active.view(-1)
    assert torch.allclose(f[:, act], m.feat.view(8, -1)[:, act], atol=1e-5)
    m2 = synthetic_model(cams[2:], A)
    m2.feat = m.feat.clone()  # same content, other cameras
    out = fuse([m, m2])
    assert torch.equal(out.active, m.active)
    assert torch.allclose(out.feat[:, out.active], m.feat[:, m.active], atol=1e-4)
    assert out.stats["seen_active"] > 0 and out.stats["unseen_active"] > 0  # the cube's interior is unseen
    assert sorted(out.members) == [0, 2]


def test_trimmed_sim_icp_recovers_similarity():
    if not torch.cuda.is_available():
        raise SkipTest("ICP requires CUDA")
    from sam3d2gs.geometry.align import axis_angle_to_matrix
    from sam3d2gs.geometry.depth_register import trimmed_sim_icp
    g = torch.Generator().manual_seed(0)
    P = torch.randn(3000, 3, generator=g).cuda() * torch.tensor([1.0, 0.6, 0.3]).cuda()
    R = axis_angle_to_matrix(torch.tensor([[0.10, -0.05, 0.08]]))[0].float().cuda()
    s, t = 1.07, torch.tensor([0.05, -0.02, 0.03]).cuda()
    X = ((P - t) @ R) / s + 0.002 * torch.randn(3000, 3, generator=g).cuda()  # P = s R X + t (+ noise)
    s2, R2, _t2, res = trimmed_sim_icp(X[:2000], P, iters=40)
    assert abs(float(s2) - s) < 0.01 and torch.allclose(R2, R, atol=0.01) and res < 0.02, (float(s2), res)


def test_carry_clamps_and_tracks_first_collision():
    from sam3d2gs.fusion.inloop import _carry

    coords = torch.tensor([[63, 0, 1], [62, 0, 1], [0, 2, 3]])
    affine = np.eye(4)
    affine[0, 3] = 1 / 64
    mapped, inverse, first, inside = _carry(coords, affine, np.eye(4))
    assert mapped.tolist() == [[1, 2, 3], [63, 0, 1]]
    assert inverse.tolist() == [1, 1, 0]
    assert first.tolist() == [2, 0]
    assert inside.tolist() == [False, True, True]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
            except SkipTest as reason:
                print("skip", name, reason)
            else:
                print("ok", name)
