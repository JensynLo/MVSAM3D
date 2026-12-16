"""Markdown summary of run2.py rows (independent vs joint stage 1): python summarize2.py <out dir>"""

import argparse
import json
from pathlib import Path

import numpy as np

KEYS = ("psnr", "ssim", "mask_iou", "psnr_in")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    a = ap.parse_args()
    rows = [json.loads(p.read_text()) for p in sorted(Path(a.out, "rows").glob("*.json"))]
    names = rows[0]["indep"]["variants"]

    def get(r, kind, n):
        k = r[kind]
        s = k["singles"]
        if n == "single best":
            return s[str(k["best_vid"])]
        if n == "single ref":
            return s[str(k["ref_vid"])]
        if n == "single mean":
            return {m: float(np.mean([x[m] for x in s.values()])) for m in KEYS}
        return k[n]

    cols = ["single best", "single ref", "single mean"] + names
    base = np.array([get(r, "indep", "single ref")["psnr"] for r in rows])
    print(f"{len(rows)} objects; Δ is against the independent-stage-1 reference single view\n")
    print("| method | stage 1 | PSNR | SSIM | mask IoU | input-view PSNR | Δ vs indep ref single (± s.e.) | joint − indep (± s.e.) |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for n in cols:
        p = {kind: np.array([get(r, kind, n)["psnr"] for r in rows]) for kind in ("indep", "joint")}
        for kind in ("indep", "joint"):
            xs = [get(r, kind, n) for r in rows]
            f = lambda m, xs=xs: np.mean([x[m] for x in xs])
            d = p[kind] - base
            dj = p["joint"] - p["indep"]
            se = lambda v: v.std(ddof=1) / np.sqrt(len(v))
            print(f"| {n} | {kind} | {p[kind].mean():.2f} | {f('ssim'):.3f} | {f('mask_iou'):.3f} | {f('psnr_in'):.2f} | "
                  f"{d.mean():+.2f} ± {se(d):.2f} | " + (f"{dj.mean():+.2f} ± {se(dj):.2f}" if kind == "joint" else "") + " |")
    vox = {kind: np.mean([np.mean(r[kind]["voxels"]) for r in rows]) for kind in ("indep", "joint")}
    res = {kind: np.mean([np.mean(r[kind]["residual"]) for r in rows]) for kind in ("indep", "joint")}
    tot = {kind: np.mean([r[kind]["total_s"] for r in rows]) for kind in ("indep", "joint")}
    print(f"\nmean voxels per view: indep {vox['indep']:.0f}, joint {vox['joint']:.0f}; mask registration residual "
          f"(px): indep {res['indep']:.2f}, joint {res['joint']:.2f}; seconds per object: indep {tot['indep']:.0f}, joint {tot['joint']:.0f}")
    print("\nper object PSNR (indep / joint):\n")
    show = ["single ref", "single mean", "posthoc", "concat", "refstruct_concat"]
    print("| obj | " + " | ".join(show) + " |")
    print("|---|" + "---:|" * len(show))
    for r in rows:
        print(f"| {r['obj']} | " + " | ".join(f"{get(r, 'indep', n)['psnr']:.2f} / {get(r, 'joint', n)['psnr']:.2f}" for n in show) + " |")


if __name__ == "__main__":
    main()
