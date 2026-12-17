"""Markdown summary of run.py rows: python summarize.py <out dir> [--base vis]"""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--base", default="vis")
    a = ap.parse_args()
    rows = [json.loads(p.read_text()) for p in sorted(Path(a.out, "rows").glob("*.json"))]
    names = rows[0]["variants"]

    def singles(r, how):
        s = r["singles"]
        if how == "best":
            return s[str(r["best_vid"])]
        if how == "ref":
            return s[str(r["ref_vid"])]
        return {k: float(np.mean([x[k] for x in s.values()])) for k in ("psnr", "ssim", "mask_iou", "psnr_in")}

    table = {f"single {h}": [singles(r, h) for r in rows] for h in ("best", "mean", "ref")}
    table.update({n: [r[n] for r in rows] for n in names})
    base = np.array([r[a.base]["psnr"] for r in rows])
    best = np.array([x["psnr"] for x in table["single best"]])
    ref = np.array([x["psnr"] for x in table["single ref"]])
    mean = np.array([x["psnr"] for x in table["single mean"]])
    print(f"{len(rows)} objects\n")
    print(f"| method | PSNR | SSIM | mask IoU | input-view PSNR | Δ vs {a.base} (± s.e.) | > mean single | > ref single | > best single |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for n, xs in table.items():
        p = np.array([x["psnr"] for x in xs])
        d = p - base
        f = lambda k, xs=xs: np.mean([x[k] for x in xs])
        print(f"| {n} | {p.mean():.2f} | {f('ssim'):.3f} | {f('mask_iou'):.3f} | {f('psnr_in'):.2f} | "
              f"{d.mean():+.2f} ± {d.std(ddof=1) / np.sqrt(len(d)):.2f} | {(p > mean).sum()} | {(p > ref).sum()} | {(p > best).sum()} |")
    t = {n: np.mean([r["time_s"][n] for r in rows]) for n in rows[0]["time_s"]}
    print("\nseconds per object: " + ", ".join(f"{n} {v:.0f}" for n, v in t.items()))
    print("\nper object PSNR:\n")
    cols = ["single best", "single ref", "single mean"] + names
    print("| obj | " + " | ".join(cols) + " |")
    print("|---|" + "---:|" * len(cols))
    for i, r in enumerate(rows):
        print(f"| {r['obj']} | " + " | ".join(f"{table[c][i]['psnr']:.2f}" for c in cols) + " |")


if __name__ == "__main__":
    main()
