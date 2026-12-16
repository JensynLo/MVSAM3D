"""Stage 1 (sparse structure) denoised jointly by several views.

Each view keeps its own pose latents (rotation, translation, scale: where the object sits in that
camera), but all views denoise ONE shared "shape" latent (16^3 x 8, the canonical cube). Every Euler
step the shape velocity is the (weighted) mean of the views' predictions, each conditioned on its own
image + pointmap; the pose latents step with their own view's velocity. This assumes SAM 3D puts the
object in the same canonical frame from every view (supported by orient="own" doing at least as well
as choosing among 24 cube rotations, experiments/own_orientation_20261010).

Returns per-view stage-1 dicts in runner.stage1's format, all with the same coords.
"""

import itertools

import numpy as np
import torch
from sam3d_objects.pipeline import pose as pose_utils
from sam3d_objects.pipeline.sparse_structure import downsample_sparse_structure


@torch.no_grad()
def stage1_joint(runner, rgbas, pointmaps, seed=42, shape_weights=None) -> list:
    gen, dev = runner.ss_gen, runner.device
    N = len(rgbas)
    w = torch.full((N,), 1.0 / N) if shape_weights is None else torch.as_tensor(shape_weights, dtype=torch.float32)
    w = (w / w.sum()).tolist()
    with dev:
        conds, moments = [], []
        for rgba, pm in zip(rgbas, pointmaps):
            ss_input, mo = runner._preprocess(rgba, runner.ss_preprocessor, pointmap=pm.to(dev))
            with torch.autocast(device_type="cuda", dtype=runner.dtype):
                conds.append(runner.ss_emb(**ss_input))
            moments.append(mo)
        shapes = {k: (1, v.pos_emb.shape[0], v.input_layer.in_features)
                  for k, v in gen.reverse_fn.backbone.latent_mapping.items()}
        torch.manual_seed(seed)
        xs = [gen._generate_noise(shapes, dev) for _ in range(N)]
        for x in xs[1:]:
            x["shape"] = xs[0]["shape"]  # one shared shape latent (same tensor object)
        t_seq, d = gen._prepare_t_and_d()
        for t0, t1 in itertools.pairwise(t_seq):
            dt = float(t1 - t0)
            vs = []
            for x, cond in zip(xs, conds):
                with torch.autocast(device_type="cuda", dtype=runner.dtype):
                    vs.append(gen._generate_dynamics(x, t0, d, cond))
            v_shape = sum(wj * v["shape"].float() for wj, v in zip(w, vs))
            shape = xs[0]["shape"] + dt * v_shape.to(xs[0]["shape"].dtype)
            xs = [{k: (shape if k == "shape" else x[k] + dt * v[k].to(x[k].dtype)) for k in x} for x, v in zip(xs, vs)]
        with torch.autocast(device_type="cuda", dtype=runner.dtype):
            logits = runner.ss_dec(xs[0]["shape"].permute(0, 2, 1).contiguous().view(1, 8, 16, 16, 16))
        coords = torch.argwhere(logits > 0)[:, [0, 2, 3, 4]].int()
        if len(coords) == 0:
            raise RuntimeError("empty sparse structure")
        coords, factor = downsample_sparse_structure(coords)
        out = []
        for x, mo in zip(xs, moments):
            pose = pose_utils.decode_pose({k: v.float() for k, v in x.items() if k != "shape"},
                                          mo["pointmap_scale"], mo["pointmap_shift"], factor)
            out.append({"coords": coords[:, 1:].cpu().numpy().astype(np.int16), "downsample": int(factor),
                        "rotation": pose.rotation.cpu().double().numpy().reshape(4),
                        "translation": pose.translation.cpu().double().numpy().reshape(3),
                        "scale": pose.scale.cpu().double().numpy().reshape(3)})
    return out
