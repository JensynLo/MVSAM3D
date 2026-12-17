#!/usr/bin/env python
"""Run the fusion-tree monitor once for a checkpoint (watch_monitor.py does this per training step).

    XFORMERS_DISABLED=1 python scripts/monitor.py --config configs/monitor_abo.yaml \
        --ckpt runs/exp/step_000500.pt --out runs/exp/monitor/step_000500
--ckpt none runs the untrained fusion (visibility rule only).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sam3d2gs.config import DEFAULTS, load_config
from sam3d2gs.engine import load_net
from sam3d2gs.monitor import MONITOR_DEFAULTS, Monitor
from sam3d2gs.sam3d.runner import Sam3DRunner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--views-cache", default=None, help="default: <out>/../_views")
    args, rest = ap.parse_known_args()
    mcfg = load_config(args.config, rest, defaults=MONITOR_DEFAULTS)
    out = Path(args.out)
    runner = Sam3DRunner()
    if args.ckpt == "none":
        net, model_cfg, meta = None, DEFAULTS["model"], {"step": 0, "ckpt": None}
    else:
        net, ck = load_net(args.ckpt, runner)
        model_cfg, meta = ck["config"]["model"], {"step": ck["step"], "ckpt": args.ckpt}
    Monitor(mcfg, runner, args.views_cache or out.parent / "_views").run(net, model_cfg, out, meta)


if __name__ == "__main__":
    main()
