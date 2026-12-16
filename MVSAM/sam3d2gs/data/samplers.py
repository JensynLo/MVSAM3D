"""Which views are inputs, which supervise. Samplers only look at cameras.

  nearest  a random source view + its n-1 nearest cameras (by viewing direction around the object
           centre): a single-side input set. n is drawn from [n_min, n_max].
  fixed    the given input ids.
Every non-input view is a target (supervision / evaluation).
"""

import numpy as np


def object_center(w2cs) -> np.ndarray:
    """Least-squares intersection of the cameras' optical axes (the point they all look at)."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for w2c in w2cs:
        c2w = np.linalg.inv(w2c)
        d = c2w[:3, 2] / np.linalg.norm(c2w[:3, 2])
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ c2w[:3, 3]
    return np.linalg.solve(A + 1e-6 * np.eye(3), b)


def view_directions(w2cs, center=None) -> np.ndarray:
    """(N, 3) unit vectors from the object centre to each camera."""
    center = object_center(w2cs) if center is None else center
    d = np.array([np.linalg.inv(w)[:3, 3] - center for w in w2cs])
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def nearest_views(dirs: np.ndarray, src: int, n: int, candidates=None) -> list:
    """src followed by the n-1 candidates whose direction is closest to src's."""
    cand = list(range(len(dirs))) if candidates is None else list(candidates)
    order = sorted((c for c in cand if c != src), key=lambda c: -float(dirs[c] @ dirs[src]))
    return [src] + order[: n - 1]


class NearestSampler:
    def __init__(self, n_min: int, n_max: int):
        self.n_min, self.n_max = n_min, n_max

    def split(self, w2cs, rng: np.random.Generator, candidates=None):
        """Returns (input ids, target ids), ids indexing `w2cs`. Inputs are drawn from `candidates`
        (default all); targets are all the other views."""
        dirs = view_directions(w2cs)
        cand = list(range(len(w2cs))) if candidates is None else list(candidates)
        n = int(rng.integers(self.n_min, self.n_max + 1))
        n = min(n, len(cand))
        src = int(rng.choice(cand))
        inputs = nearest_views(dirs, src, n, cand)
        return inputs, [i for i in range(len(w2cs)) if i not in inputs]


class FixedSampler:
    def __init__(self, inputs):
        self.inputs = [int(i) for i in inputs]

    def split(self, w2cs, rng=None, candidates=None):
        return list(self.inputs), [i for i in range(len(w2cs)) if i not in self.inputs]
