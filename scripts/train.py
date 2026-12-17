#!/usr/bin/env python
"""Train the completion network on cached per-view forwards (scripts/cache_views.py).

Each step: one object, n in data.n_inputs input views from its cached pool, fuse (visibility rule +
network for unseen voxels), decode with the frozen Gaussian decoder, render to data.n_targets
non-input views, loss = L1 + ssim_weight (1 - SSIM) + mask_weight BCE(alpha, mask), plus keep_weight
BCE(keep logit of the unseen voxels, inside the visual hull of all non-input views' masks). Only the
network is trained. Single GPU or torchrun (one object per rank, gradients averaged).

Run directory <out>:
  config.yaml, train.log, tb/          (written locally, copied whole at each checkpoint)
  last.pt                              every train.ckpt_every steps; resumed automatically
  step_XXXXXX.pt + monitor/step_XXXXXX/REQUEST   every train.monitor_every steps
  FINISHED                             when train.steps is reached

    XFORMERS_DISABLED=1 python scripts/train.py --config configs/abo_train.yaml --out=/data/.../runs/exp1
"""

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.distributed as dist
from loguru import logger
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from sam3d2gs.config import load_config, save_config
from sam3d2gs.data import get_source
from sam3d2gs.data.cache import CachedSamples, cached_objects
from sam3d2gs.engine import (
    build_net,
    fuse_models,
    gt_tensors,
    keep_loss,
    loss_fn,
    models_of,
    param_groups,
    render_views,
    save_atomic,
    write_json,
)
from sam3d2gs.sam3d.runner import Sam3DRunner

MAX_ACTIVE = 60000  # skip fused samples larger than this (decoder memory)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args, rest = ap.parse_known_args()
    cfg = load_config(args.config, rest)
    assert cfg["out"], "set --out=<run dir>"
    out = Path(cfg["out"])

    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    rank = int(os.environ.get("RANK", "0"))
    if ddp:
        dist.init_process_group("nccl")
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    main_proc = rank == 0
    local = Path("/tmp") / f"mvsam_{out.name}"
    if main_proc:
        out.mkdir(parents=True, exist_ok=True)
        local.mkdir(parents=True, exist_ok=True)
        save_config(cfg, out / "config.yaml")
        logger.add(local / "train.log")

    d, t = cfg["data"], cfg["train"]
    source = get_source(d["source"], **d["source_args"])
    objects = source.list_objects(d["split"])
    if d["max_objects"]:
        objects = objects[: d["max_objects"]]
    candidates = objects
    objects = cached_objects(d["cache_root"], candidates)
    assert objects, f"no cached objects under {d['cache_root']}"
    logger.info(f"{len(objects)} of {len(candidates)} objects cached (rescanned every 500 samples per worker)")

    runner = Sam3DRunner(components=("decoder",), checkpoint_decoder=True)
    net = build_net(runner, cfg)
    opt = torch.optim.AdamW(param_groups(net, cfg))
    step = 0
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["optim"])
        step = ck["step"]
        logger.info(f"resumed from step {step}")
    model = torch.nn.parallel.DistributedDataParallel(net, find_unused_parameters=True) if ddp else net
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, t["steps"], last_epoch=step - 1) if step else \
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, t["steps"])

    ds = CachedSamples(source, candidates, d["cache_root"], d["n_inputs"], d["n_targets"], seed=t["seed"] + step, rank=rank)
    loader = iter(DataLoader(ds, batch_size=None, num_workers=t["num_workers"], prefetch_factor=2 if t["num_workers"] else None))
    tb = SummaryWriter(str(local / "tb")) if main_proc else None
    hist, t0 = [], time.time()

    def checkpoint(tag=None):
        state = {"net": net.state_dict(), "optim": opt.state_dict(), "step": step, "config": cfg}
        save_atomic(state, out / "last.pt")
        if tag:
            save_atomic(state, out / f"{tag}.pt")
            write_json(out / "monitor" / tag / "REQUEST", {"ckpt": str(out / f"{tag}.pt"), "step": step})
        tb.flush()
        for name in ("train.log", "tb"):
            src = local / name
            dst = out / name
            if src.is_dir():
                shutil.copytree(src, dst, dirs_exist_ok=True)
                if os.environ.get("TENSORBOARD_LOGS"):
                    shutil.copytree(src, os.environ["TENSORBOARD_LOGS"], dirs_exist_ok=True)
            elif src.exists():
                shutil.copyfile(src, dst)

    while step < t["steps"]:
        s = next(loader)
        models = models_of(s["results"], s["input_views"])
        fused = fuse_models(models, cfg, model, train=True)
        n_active = int(fused.active.sum())
        if n_active == 0 or n_active > MAX_ACTIVE:
            # still take part in the step (DDP ranks must stay in lockstep), with a zero loss
            logger.warning(f"skip {s['obj']} {s['inputs']}: {n_active} active voxels")
            opt.zero_grad(set_to_none=True)
            if fused.feat.requires_grad:  # through the (DDP) network output
                (fused.feat.sum() * 0).backward()
            continue
        _, rgb, alpha = render_views(runner, fused, s["target_views"], d["render_res"])
        gt_rgb, gt_mask = gt_tensors(s["target_views"], d["render_res"])
        loss, parts = loss_fn(rgb, alpha, gt_rgb, gt_mask, cfg)
        kl, kparts = keep_loss(fused, s["hull_views"])
        if kl is not None:
            loss = loss + t["keep_weight"] * kl
        parts.update(kparts)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        step += 1
        st = {k: v for k, v in fused.stats.items() if isinstance(v, (int, float))}
        hist.append({**parts, **st, "n_inputs": len(s["inputs"])})
        if main_proc and step % t["log_every"] == 0:
            keys = sorted(set().union(*hist), key=lambda k: [k2 for h in hist for k2 in h].index(k))
            mean = {k: float(np.mean([h[k] for h in hist if k in h])) for k in keys}
            for k, v in mean.items():
                tb.add_scalar(f"train/{k}", v, step)
            tb.add_scalar("train/lr", sched.get_last_lr()[0], step)
            logger.info(f"step {step} " + " ".join(f"{k} {v:.4g}" for k, v in mean.items())
                        + f" {(time.time() - t0) / len(hist):.2f}s/step")
            hist, t0 = [], time.time()
        if main_proc and (step % t["ckpt_every"] == 0 or step % t["monitor_every"] == 0 or step == t["steps"]):
            checkpoint(f"step_{step:06d}" if step % t["monitor_every"] == 0 or step == t["steps"] else None)
    if main_proc:
        (out / "FINISHED").write_text(str(step))
        logger.info("finished")
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
