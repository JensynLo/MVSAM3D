#!/usr/bin/env python3
"""Submit MVSAM jobs to the training platform (run on the mac).

`tp` needs the company network, which this shell may not have: the command is sent with
`tmux send-keys` to a tmux window that has it (--tmux, default MVSAM:4), the request body is passed
through a file, and the response is read back from a file the window writes with tee.

    python3 scripts/tp_submit.py train --config configs/abo_train.yaml --exp abo-v1 [--gpus 1] [--dry-run]   # A100
    python3 scripts/tp_submit.py cache --config configs/abo_train.yaml --split train --shards 8 [--dry-run]

Submit only after explicit approval. The checkout must match the published platform branch. For `train` it then deploys HEAD to remoteGPU and starts watch_monitor.py there
(scripts/start_watch.sh), so monitor results appear as the run writes checkpoints.
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

REPO = Path(__file__).resolve().parent.parent
RUNS = "/data/datasets/jinsen/SAM3D2GS/runs"
DEFAULT_SOURCE = "https://github.com/JensynLo/MVSAM3D.git"
DEFAULT_BRANCH = "github/mvsam"
BASE = {
    "teamspace": "toolagentdev", "cluster": 1, "projectId": 49, "workers": 1,
    "image": "registry-zhongwei-k8s.qunhequnhe.com/ai-training/jinsen/vggt-ff:20260804-0934",
    "gitSource": DEFAULT_SOURCE, "gitbranch": DEFAULT_BRANCH, "shell": "bash",
    "submitPriority": 100, "faultTolerant": False,
    "customMounts": [{"type": "BUILTIN", "mountPath": "/data_slow"},
                     {"type": "PVC", "pvcName": "alluxio-alluxio-csi-fuse-pvc", "subPath": "training-toolagentdev", "mountPath": "/data"}],
}


def sh(*cmd, **kw):
    return subprocess.run(cmd, cwd=REPO, check=True, capture_output=True, text=True, **kw).stdout.strip()


def checkout():
    source = os.environ.get("MVSAM_TP_SOURCE", DEFAULT_SOURCE)
    if source.removesuffix(".git") != DEFAULT_SOURCE.removesuffix(".git") and not (
        os.environ.get("MVSAM_TP_BRANCH") and os.environ.get("MVSAM_TP_WORKDIR")
    ):
        sys.exit("For another repository, set both MVSAM_TP_BRANCH and MVSAM_TP_WORKDIR")
    branch = os.environ.get("MVSAM_TP_BRANCH", DEFAULT_BRANCH)
    workdir = os.environ.get("MVSAM_TP_WORKDIR", "code/MVSAM3D/MVSAM")
    url = urlsplit(source)
    if (url.scheme != "https" or not url.hostname or url.username is not None
            or url.query or url.fragment or not url.path.strip("/")):
        sys.exit("MVSAM_TP_SOURCE must be an HTTPS repository URL without credentials")
    if not branch or not workdir or Path(workdir).is_absolute() or ".." in Path(workdir).parts:
        sys.exit("Set a branch and a relative platform working directory")
    return source, branch, workdir


def check_git():
    source, branch, _ = checkout()
    url = urlsplit(source)
    if sh("git", "status", "--porcelain", "--untracked-files=no"):
        sys.exit("working tree has uncommitted changes; use a clean checkout of the target revision")
    origin = sh("git", "remote", "get-url", "origin")
    if origin.removesuffix(".git") not in (source.removesuffix(".git"),
                                          f"git@{url.hostname}:{url.path.lstrip('/')}".removesuffix(".git")):
        sys.exit("origin must match the repository cloned by the training platform")
    ref = f"refs/heads/{branch}"
    remote = sh("git", "ls-remote", "--heads", "origin", ref)
    revision = next((sha for sha, name in (row.split() for row in remote.splitlines()) if name == ref), None)
    if not revision:
        sys.exit(f"origin/{branch} does not exist. Use --dry-run until the branch is published.")
    if sh("git", "rev-parse", "HEAD") != revision:
        sys.exit(f"HEAD is not origin/{branch}. The platform clones the published branch.")
    return sh("git", "rev-parse", "--short", "HEAD")


def tp(args: str, target: str, tag: str, timeout=120) -> str:
    """Run `tp <args>` in the tmux window `target`; returns its stdout."""
    with TemporaryDirectory(prefix="mvsam_tp_") as folder:
        out = Path(folder) / "response"
        quoted = shlex.quote(str(out))
        cmd = (f'export no_proxy="localhost,127.0.0.1,::1,10.0.0.0/8,.qunhequnhe.com,.kujiale.com" NO_PROXY="$no_proxy"; '
               f"tp {args} > {quoted}.part 2>&1; mv {quoted}.part {quoted}")
        subprocess.run(["tmux", "send-keys", "-t", target, cmd, "Enter"], check=True)
        for _ in range(timeout):
            if out.exists():
                return out.read_text()
            time.sleep(1)
    sys.exit(f"no answer from tp for {tag} in tmux {target} after {timeout}s")


def submit(body, dry, target):
    print(json.dumps(body, indent=1, ensure_ascii=False))
    if dry:
        return None
    with TemporaryDirectory(prefix="mvsam_tp_") as folder:
        f = Path(folder) / "body.json"
        f.write_text(json.dumps(body))
        r = tp(f'jobs submit --body="$(cat {shlex.quote(str(f))})" --pretty', target, body["jobName"])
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
    source, branch, workdir = checkout()
    base = {**BASE, "gitSource": source, "gitbranch": branch}
    rev = check_git() if not args.dry_run else "dry"
    # per-GPU requests: A100 12 cores / 116 GiB, 5090DV2 10 cores / 35 GiB
    card = args.gpu_card or ("A100" if args.kind == "train" else "5090DV2")
    per = {"A100": (12, 116), "5090DV2": (10, 35)}.get(card, (10, 35))
    res = {"gpuCard": card, "cpus": per[0] * args.gpus, "memorys": per[1] * args.gpus}
    if args.kind == "train":
        assert args.exp, "--exp"
        out = f"{RUNS}/{args.exp}"
        body = {**base, **res, "gpus": args.gpus, "jobName": f"mvsam-{args.exp}", "jobDescribe": f"MVSAM train {args.exp} @{rev}",
                "cmd": f"cd {shlex.quote(workdir)} && bash scripts/tp_train.sh {args.config} {out} {' '.join(extra)}"}
        r = submit(body, args.dry_run, args.tmux)
        if r is not None:
            subprocess.run(["bash", "scripts/start_watch.sh", out, args.monitor_config, str(args.port)], cwd=REPO, check=True)
    else:
        for i in range(args.shards):
            body = {**base, **res, "gpus": 1, "jobName": f"mvsam-cache-{args.split}-{i}of{args.shards}-{rev}",
                    "jobDescribe": f"MVSAM cache {args.split} {i}/{args.shards} @{rev}",
                    "cmd": f"cd {shlex.quote(workdir)} && bash scripts/tp_cache.sh {args.config} {args.split} {i}/{args.shards} {' '.join(extra)}"}
            submit(body, args.dry_run, args.tmux)


if __name__ == "__main__":
    main()
