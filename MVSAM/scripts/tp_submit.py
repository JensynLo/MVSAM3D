#!/usr/bin/env python3
"""Submit MVSAM jobs to the training platform (run on the mac).

`tp` needs the company network, which this shell may not have: the command is sent with
`tmux send-keys` to a tmux window that has it (--tmux, default MVSAM:4), the request body is passed
through a file, and the response is read back from a file the window writes with tee.

    python3 scripts/tp_submit.py train --config configs/abo_train.yaml --exp abo-v1 [--gpus 1] [--dry-run]   # A100
    python3 scripts/tp_submit.py cache --config configs/abo_train.yaml --split train --shards 8 [--dry-run]

Before submitting it checks that the working tree is clean and HEAD is pushed to origin/dev (the
platform clones dev). For `train` it then deploys HEAD to remoteGPU and starts watch_monitor.py there
(scripts/start_watch.sh), so monitor results appear as the run writes checkpoints.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RUNS = "/data/datasets/jinsen/SAM3D2GS/runs"
BASE = {
    "teamspace": "toolagentdev", "cluster": 1, "projectId": 49, "workers": 1,
    "image": "registry-zhongwei-k8s.qunhequnhe.com/ai-training/jinsen/vggt-ff:20260804-0934",
    "gitSource": "https://gitlab.qunhequnhe.com/jinsen/mvsam.git", "gitbranch": "dev", "shell": "bash",
    "submitPriority": 100, "faultTolerant": False,
    "customMounts": [{"type": "BUILTIN", "mountPath": "/data_slow"},
                     {"type": "PVC", "pvcName": "alluxio-alluxio-csi-fuse-pvc", "subPath": "training-toolagentdev", "mountPath": "/data"}],
}


def sh(*cmd, **kw):
    return subprocess.run(cmd, cwd=REPO, check=True, capture_output=True, text=True, **kw).stdout.strip()


def check_git():
    if sh("git", "status", "--porcelain", "--untracked-files=no"):
        sys.exit("working tree has uncommitted changes; commit and push to dev first")
    sh("git", "fetch", "-q", "origin", "dev")
    if sh("git", "rev-parse", "HEAD") != sh("git", "rev-parse", "origin/dev"):
        sys.exit("HEAD is not origin/dev; push to dev first (the platform clones dev)")
    return sh("git", "rev-parse", "--short", "HEAD")


def tp(args: str, target: str, tag: str, timeout=120) -> str:
    """Run `tp <args>` in the tmux window `target`; returns its stdout."""
    out = Path(f"/tmp/mvsam_tp_{tag}.out")
    out.unlink(missing_ok=True)
    cmd = (f'export no_proxy="localhost,127.0.0.1,::1,10.0.0.0/8,.qunhequnhe.com,.kujiale.com" NO_PROXY="$no_proxy"; '
           f"tp {args} > {out}.part 2>&1; mv {out}.part {out}")
    subprocess.run(["tmux", "send-keys", "-t", target, cmd, "Enter"], check=True)
    for _ in range(timeout):
        if out.exists():
            return out.read_text()
        time.sleep(1)
    sys.exit(f"no answer from tp in tmux {target} after {timeout}s")


def submit(body, dry, target):
    print(json.dumps(body, indent=1, ensure_ascii=False))
    if dry:
        return None
    f = Path(f"/tmp/mvsam_tp_body_{body['jobName']}.json")
    f.write_text(json.dumps(body))
    r = tp(f"jobs submit --body=\"$(cat {f})\" --pretty", target, body["jobName"])
    print(r)
    if '"jobId"' not in r and '"id"' not in r:
        sys.exit("submit did not return a job id; check the response above (do not resubmit blindly)")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["train", "cache"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--exp", help="train: run name (runs/<exp>)")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--gpu-card", default=None, help="default: train A100, cache 5090DV2")
    ap.add_argument("--split", default="train")
    ap.add_argument("--shards", type=int, default=8)
    ap.add_argument("--monitor-config", default="configs/monitor_abo.yaml")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--tmux", default="MVSAM:4", help="tmux window with network access to tp")
    args, extra = ap.parse_known_args()
    rev = check_git() if not args.dry_run else "dry"
    # per-GPU requests used by earlier jobs: A100 12 cores / 116 GiB, 5090DV2 10 cores / 35 GiB
    card = args.gpu_card or ("A100" if args.kind == "train" else "5090DV2")
    per = {"A100": (12, 116), "5090DV2": (10, 35)}.get(card, (10, 35))
    res = {"gpuCard": card, "cpus": per[0] * args.gpus, "memorys": per[1] * args.gpus}
    if args.kind == "train":
        assert args.exp, "--exp"
        out = f"{RUNS}/{args.exp}"
        body = {**BASE, **res, "gpus": args.gpus, "jobName": f"mvsam-{args.exp}", "jobDescribe": f"MVSAM train {args.exp} @{rev}",
                "cmd": f"cd code/mvsam; bash scripts/tp_train.sh {args.config} {out} {' '.join(extra)}"}
        r = submit(body, args.dry_run, args.tmux)
        if r is not None:
            subprocess.run(["bash", "scripts/start_watch.sh", out, args.monitor_config, str(args.port)], cwd=REPO, check=True)
    else:
        for i in range(args.shards):
            body = {**BASE, **res, "gpus": 1, "jobName": f"mvsam-cache-{args.split}-{i}of{args.shards}-{rev}",
                    "jobDescribe": f"MVSAM cache {args.split} {i}/{args.shards} @{rev}",
                    "cmd": f"cd code/mvsam; bash scripts/tp_cache.sh {args.config} {args.split} {i}/{args.shards} {' '.join(extra)}"}
            submit(body, args.dry_run, args.tmux)


if __name__ == "__main__":
    main()
