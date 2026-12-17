"""Training monitor: for a checkpoint and a few objects, build the fusion tree and export every node.

For an object with n input views:
  L0   the n single-view models (each decoded in its own cube)
  L0r  each single-view model resampled into the reference cube of ALL (checks the SLat-resampling
       assumption, docs/plan.md 2.3)
  L1   nearest-camera pairs of L0 fused; an unpaired node passes through
  L2   the same on L1
  ALL  all n views fused at once
Every node is decoded to 3DGS (.splat for the web viewer), rendered to the evaluation views and
scored (PSNR / SSIM / mask IoU). GT: evaluation images, input images, and GT depth points if any.

Output <out>/<obj>/: tree.json, nodes/<id>.splat, renders/<id>_<vid>.jpg; DONE is written after the
copy from the /dev/shm stage. What does not depend on the checkpoint (L0, L0r, GT) is exported once to
<monitor root>/_static/<obj>_<key>/ and referenced from tree.json by relative paths (../../_static/...).
"""

import hashlib
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from loguru import logger

from .data import get_source
from .data.samplers import nearest_views, object_center, view_directions
from .engine import fuse_kwargs, gt_tensors, render_views, write_json
from .fusion.model import fuse
from .metrics import image_metrics
from .pipeline import forward_views, load_results, save_results
from .render import save_points_splat, save_splat

MONITOR_DEFAULTS = {
    "source": "abo",
    "source_args": {},
    "objects": [],            # [{obj, views: [...]}, or {obj, source_view, n}]
    "eval_views": "rest",     # "rest" or a list of view ids
    "render_res": 256,
    "max_gaussians": 150000,
    "gt_points": 150000,
    "levels": 2,
}


def input_views(source, spec) -> list:
    if "views" in spec:
        return [int(v) for v in spec["views"]]
    _, w2cs = source.cameras(spec["obj"])
    return nearest_views(view_directions(w2cs), int(spec["source_view"]), int(spec["n"]))


def pair_nodes(nodes, dirs_of) -> list:
    """Greedy nearest pairing by viewing direction; returns groups of 1 (pass-through) or 2."""
    left = list(nodes)
    groups = []
    while len(left) > 1:
        D = np.array([[float(dirs_of(a) @ dirs_of(b)) if a is not b else -9 for b in left] for a in left])
        i, j = np.unravel_index(D.argmax(), D.shape)
        groups.append([left[i], left[j]])
        left = [n for k, n in enumerate(left) if k not in (i, j)]
    return groups + [[n] for n in left]


def _publish(stage: Path, dst: Path):
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(stage, dst)
    shutil.rmtree(stage, ignore_errors=True)


def _jpg(path, rgb):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor((np.clip(rgb, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 88])


def gt_points(views, n, rng):
    pts, cols = [], []
    for v in views:
        if v.depth is None:
            continue
        d, K = v.depth, v.depth_K if v.depth_K is not None else v.K
        ys, xs = np.nonzero(d > 0)
        z = d[ys, xs]
        P = np.stack([(xs - K[0, 2]) / K[0, 0] * z, (ys - K[1, 2]) / K[1, 1] * z, z], 1)
        c2w = np.linalg.inv(v.w2c)
        pts.append(P @ c2w[:3, :3].T + c2w[:3, 3])
        f = v.image.shape[0] / d.shape[0]
        cols.append(v.image[np.clip((ys * f).astype(int), 0, v.image.shape[0] - 1),
                            np.clip((xs * f).astype(int), 0, v.image.shape[1] - 1)])
    if not pts:
        return None, None
    pts, cols = np.concatenate(pts), np.concatenate(cols)
    k = rng.choice(len(pts), min(n, len(pts)), replace=False)
    return pts[k].astype(np.float32), cols[k]


class Monitor:
    def __init__(self, mcfg: dict, runner, views_cache: Path):
        self.cfg, self.runner, self.views_cache = mcfg, runner, Path(views_cache)
        self.source = get_source(mcfg["source"], **mcfg["source_args"])

    def per_view(self, obj, vids, record):
        """Per-view forwards of this input set; cached across checkpoints (they do not depend on it)."""
        key = hashlib.md5(f"{obj}:{vids}".encode()).hexdigest()[:10]
        path = self.views_cache / f"{obj}_{key}.npz"
        if path.exists():
            return load_results(path)
        from .depth.da3 import DA3Depth
        da3 = DA3Depth()
        try:
            res = forward_views(self.runner, da3, [record.view(v) for v in vids], vids)
        finally:
            da3.close()
        path.parent.mkdir(parents=True, exist_ok=True)
        save_results(res, path)
        return res

    @torch.no_grad()
    def run_object(self, spec, net, model_cfg, out: Path, meta: dict, static_root: Path):
        cfg, obj = self.cfg, spec["obj"]
        t0 = time.time()
        n_all = self.source.num_views(obj)
        vids = input_views(self.source, spec)
        evals = [v for v in range(n_all) if v not in vids] if cfg["eval_views"] == "rest" else list(cfg["eval_views"])
        rec = self.source.load(obj, sorted(set(vids + evals)), depth=True)
        results = self.per_view(obj, vids, rec)
        views_in, views_ev = [rec.view(v) for v in vids], [rec.view(v) for v in evals]
        models = [r.to_model(v) for r, v in zip(results, views_in)]
        _, w2cs = self.source.cameras(obj)
        center = object_center(w2cs)
        dirs = view_directions(w2cs, center)
        res = cfg["render_res"]
        gt_rgb, gt_mask = gt_tensors(views_ev, res)
        fuse_kw = dict(**fuse_kwargs(model_cfg), net=net)

        tree = {"obj": obj, "inputs": vids, "eval_views": evals, **meta,
                "levels": [], "gt": {"renders": {}, "inputs": {}}, "time_s": None}
        key = hashlib.md5(f"{obj}:{vids}:{evals}:{res}:{cfg['max_gaussians']}:{sorted(fuse_kwargs(model_cfg).items())}"
                          .encode()).hexdigest()[:10]
        static = static_root / f"{obj}_{key}"
        rel = f"../../{static_root.name}/{static.name}/"

        def emit(node_id, model, members, note="", where=None, prefix=""):
            where = where or out
            g, rgb, alpha = render_views(self.runner, model, views_ev, res)
            met = image_metrics(rgb, alpha, gt_rgb, gt_mask)
            save_splat(g, where / "nodes" / f"{node_id}.splat", cfg["max_gaussians"])
            renders = {}
            for vid, im in zip(evals, rgb.cpu().numpy()):
                renders[str(vid)] = f"{prefix}renders/{node_id}_{vid}.jpg"
                _jpg(where / f"renders/{node_id}_{vid}.jpg", im)
            return {"id": node_id, "members": members, "note": note, "splat": f"{prefix}nodes/{node_id}.splat",
                    "renders": renders, "n_gaussians": len(g), "n_voxels": int(model.active.sum()),
                    "metrics": {k: float(np.mean(v)) for k, v in met.items()},
                    "metrics_per_view": {k: [round(x, 4) for x in v] for k, v in met.items()}}

        ref = min(models, key=lambda m: m.residual)
        nodes = [{"model": m, "members": [v]} for m, v in zip(models, vids)]
        if (static / "DONE").exists():
            part = json.loads((static / "part.json").read_text())
        else:  # checkpoint-independent part: L0 single views, L0r resampled into ALL's cube, GT
            stage = Path("/dev/shm") / "mvsam_monitor" / "_static" / static.name
            shutil.rmtree(stage, ignore_errors=True)
            part = {"levels": [
                {"name": "L0", "nodes": [emit(f"L0_{v}", m, [v], where=stage, prefix=rel) for m, v in zip(models, vids)]},
                {"name": "L0r", "nodes": [emit(f"L0r_{v}", fuse([m], ref=ref, **{**fuse_kw, "net": None}), [v],
                                               "resampled into ALL's cube", where=stage, prefix=rel)
                                          for m, v in zip(models, vids)]}],
                "gt": self._export_gt(rec, vids, evals, views_ev, gt_rgb, center, stage, rel)}
            _publish(stage, static)
            write_json(static / "part.json", part)
            (static / "DONE").write_text("")
        tree["levels"] += part["levels"]
        tree["gt"] = part["gt"]
        node_dir = lambda nd: np.mean([dirs[v] for v in nd["members"]], 0) / max(
            np.linalg.norm(np.mean([dirs[v] for v in nd["members"]], 0)), 1e-9)
        for level in range(1, cfg["levels"] + 1):
            out_nodes, nxt = [], []
            for grp in pair_nodes(nodes, node_dir):
                members = [v for nd in grp for v in nd["members"]]
                if len(grp) == 1:
                    m, note = grp[0]["model"], "passed through"
                else:
                    m, note = fuse([nd["model"] for nd in grp], **fuse_kw), ""
                nxt.append({"model": m, "members": members})
                out_nodes.append(emit(f"L{level}_" + "-".join(map(str, members)), m, members, note))
            tree["levels"].append({"name": f"L{level}", "nodes": out_nodes})
            nodes = nxt
            if len(nodes) == 1:
                break
        tree["levels"].append({"name": "ALL", "nodes": [emit("ALL", fuse(models, **fuse_kw), list(vids))]})

        c2w = np.linalg.inv(rec.view(vids[0]).w2c)
        tree["camera"] = {"position": c2w[:3, 3].tolist(), "lookAt": center.tolist(), "up": (-c2w[:3, 1]).tolist()}
        tree["time_s"] = round(time.time() - t0, 1)
        write_json(out / "tree.json", tree)
        logger.info(f"monitor {obj}: {sum(len(l['nodes']) for l in tree['levels'])} nodes in {tree['time_s']}s")
        return tree

    def _export_gt(self, rec, vids, evals, views_ev, gt_rgb, center, where, rel):
        res = self.cfg["render_res"]
        gt = {"renders": {}, "inputs": {}}
        for vid, im in zip(evals, gt_rgb.cpu().numpy()):
            gt["renders"][str(vid)] = f"{rel}gt/{vid}.jpg"
            _jpg(where / "gt" / f"{vid}.jpg", im)
        for v in vids:
            gt["inputs"][str(v)] = f"{rel}gt/in_{v}.jpg"
            _jpg(where / "gt" / f"in_{v}.jpg", cv2.resize(rec.view(v).image, (res, res), interpolation=cv2.INTER_AREA) / 255)
        pts, cols = gt_points(views_ev, self.cfg["gt_points"], np.random.default_rng(0))
        if pts is not None:
            radius = float(np.linalg.norm(pts - center, axis=1).max())
            save_points_splat(pts, cols, where / "gt" / "points.splat", radius / 400)
            gt["points"] = f"{rel}gt/points.splat"
        return gt

    def run(self, net, model_cfg, out_dir: Path, meta: dict):
        """All objects into out_dir (staged in /dev/shm, then copied), then out_dir/DONE."""
        out_dir = Path(out_dir)
        for spec in self.cfg["objects"]:
            if (out_dir / spec["obj"] / "DONE").exists():
                continue
            stage = Path("/dev/shm") / "mvsam_monitor" / out_dir.name / spec["obj"]
            shutil.rmtree(stage, ignore_errors=True)
            self.run_object(spec, net, model_cfg, stage, meta, out_dir.parent / "_static")
            _publish(stage, out_dir / spec["obj"])
            (out_dir / spec["obj"] / "DONE").write_text("")  # last, so readers never see a partial object
            torch.cuda.empty_cache()
        (out_dir / "DONE").write_text("")
