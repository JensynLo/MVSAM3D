"""Cached per-view forwards (scripts/cache_views.py) as a training dataset.

<cache_root>/<obj>/pool.npz   ViewResults of the object's cached pool of views (pipeline.save_results)
<cache_root>/<obj>/DONE

Each item: one object, an input subset of its pool (NearestSampler restricted to the pool),
`n_targets` random non-input views to supervise the rendering, and the masks + cameras of every
non-input view (`hull_views`, images not loaded) whose visual hull labels which voxels exist. Views are returned as `View`s (numpy), the cached
per-view results as `ViewResult`s; models are built on the GPU by the caller.
"""

import time
from pathlib import Path

import numpy as np
from loguru import logger
from torch.utils.data import IterableDataset, get_worker_info

from ..pipeline import load_results
from .samplers import NearestSampler


def pool_path(cache_root, obj) -> Path:
    return Path(cache_root) / obj / "pool.npz"


def cached_objects(cache_root, objects) -> list:
    return [o for o in objects if (Path(cache_root) / o / "DONE").exists()]


class CachedSamples(IterableDataset):
    """`candidates`: every object the run may use. The ones cached so far are sampled; the cache is
    rescanned every `refresh_every` samples, so training can start while caching jobs still run."""

    def __init__(self, source, candidates, cache_root, n_inputs, n_targets, seed=0, rank=0, refresh_every=500):
        self.source, self.candidates, self.cache_root = source, list(candidates), cache_root
        self.objects = cached_objects(cache_root, self.candidates)
        self.refresh_every = refresh_every
        self.bad = set()
        self.sampler = NearestSampler(*n_inputs)
        self.n_targets, self.seed, self.rank = n_targets, seed, rank

    def sample(self, rng, obj=None):
        """One training item. A file that cannot be read (seen: EIO on the training platform's Alluxio
        /data) is retried twice; then the object is skipped for the rest of the run and another drawn."""
        while True:
            o = obj or self.objects[int(rng.integers(len(self.objects)))]
            for attempt in range(3):
                try:
                    return self._sample(rng, o)
                except OSError as e:
                    logger.warning(f"{o}: read failed ({e}); attempt {attempt + 1}/3")
                    time.sleep(2)
            self.bad.add(o)
            self.objects = [x for x in self.objects if x not in self.bad] or self.objects
            logger.warning(f"skipping {o} from now on ({len(self.bad)} skipped)")
            if obj is not None:
                raise OSError(f"cannot read {obj}")

    def _sample(self, rng, obj):
        results = load_results(pool_path(self.cache_root, obj))
        pool = [r.vid for r in results]
        _, w2cs = self.source.cameras(obj)
        inputs, others = self.sampler.split(w2cs, rng, candidates=pool)
        targets = sorted(rng.choice(others, min(self.n_targets, len(others)), replace=False).tolist())
        rec = self.source.load(obj, inputs + targets)
        hull = self.source.load(obj, others, images=False)
        by_vid = {r.vid: r for r in results}
        return {"obj": obj, "inputs": inputs, "targets": targets,
                "results": [by_vid[v] for v in inputs],
                "input_views": [rec.view(v) for v in inputs], "target_views": [rec.view(v) for v in targets],
                "hull_views": list(zip(hull.view_ids, hull.views))}

    def __iter__(self):
        w = get_worker_info()
        rng = np.random.default_rng([self.seed, self.rank, w.id if w else 0])
        k = 0
        while True:
            yield self.sample(rng)
            k += 1
            if k % self.refresh_every == 0 and len(self.objects) < len(self.candidates):
                self.objects = [o for o in cached_objects(self.cache_root, self.candidates) if o not in self.bad] or self.objects
