"""Markdown summary of bound.py rows: python summarize.py <out dir>"""

import argparse
import json
from pathlib import Path

import numpy as np

METHODS = ("enc_all", "enc_all_ln", "enc_inputs", "ref", "concat", "opt")
FM_KEYS = ("all", "t<0.25", "0.25-0.6", "t>0.6")


def se(v):
    return v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    a = ap.parse_args()
    rows = [json.loads(p.read_text()) for p in sorted(Path(a.out, "rows").glob("*.json"))]
    ref = np.array([r["ref"]["psnr"] for r in rows])
    print(f"{len(rows)} objects; shared (joint stage 1) structure; Δ against sampling with the reference view's tokens\n")
    print("| method | PSNR | SSIM | mask IoU | input-view PSNR | Δ vs ref (± s.e.) | objects > ref |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for m in METHODS:
        p = np.array([r[m]["psnr"] for r in rows])
        f = lambda k, m=m: np.mean([r[m][k] for r in rows])
        d = p - ref
        print(f"| {m} | {p.mean():.2f} | {f('ssim'):.3f} | {f('mask_iou'):.3f} | {f('psnr_in'):.2f} | "
              f"{d.mean():+.2f} ± {se(d):.2f} | {(p > ref).sum()} |")
    best_enc = np.maximum([r["enc_all"]["psnr"] for r in rows], [r["enc_all_ln"]["psnr"] for r in rows])
    print(f"\nbest of the two encodings per object (oracle choice): {best_enc.mean():.2f}")

    print("\nflow-matching loss towards the target (held-out pairs; lower = tokens closer to the target):\n")
    print("| tokens | " + " | ".join(FM_KEYS) + " |")
    print("|---|" + "---:|" * len(FM_KEYS))

    def fm(sel):
        return [np.mean([sel(r)[k] for r in rows if sel(r)[k] is not None]) for k in FM_KEYS]

    rowsets = {
        "best single view": lambda r: min((r["fm_loss"][f"view_{v}"] for v in r["vids"]), key=lambda x: x["all"]),
        "reference view": lambda r: r["fm_loss"][f"view_{r['ref_vid']}"],
        "mean of views": lambda r: {k: (np.mean([r["fm_loss"][f"view_{v}"][k] for v in r["vids"]])
                                        if r["fm_loss"][f"view_{r['vids'][0]}"][k] is not None else None) for k in FM_KEYS},
        "concat": lambda r: r["fm_loss"]["concat"],
        "optimised": lambda r: r["fm_loss"]["opt"],
        "zeros (unconditional)": lambda r: r["fm_loss"]["zeros"],
    }
    for name, sel in rowsets.items():
        print(f"| {name} | " + " | ".join(f"{x:.4f}" for x in fm(sel)) + " |")
    print(f"\ntoken change (relative L2) after optimisation: {np.mean([r['tok_change'] for r in rows]):.3f}; "
          f"opt curve start/end: {np.mean([r['opt_curve'][0] for r in rows]):.4f} -> {np.mean([r['opt_curve'][-1] for r in rows]):.4f}; "
          f"peak GPU memory {max(r['opt_peak_gb'] for r in rows):.1f} GB; "
          f"seconds: struct {np.mean([r['t_struct'] for r in rows]):.0f}, opt {np.mean([r['t_opt'] for r in rows]):.0f}, "
          f"sample {np.mean([r['t_sample'] for r in rows]):.0f}")
    print("\nper object PSNR:\n")
    print("| obj | " + " | ".join(METHODS) + " |")
    print("|---|" + "---:|" * len(METHODS))
    for r in rows:
        print(f"| {r['obj']} | " + " | ".join(f"{r[m]['psnr']:.2f}" for m in METHODS) + " |")


if __name__ == "__main__":
    main()
