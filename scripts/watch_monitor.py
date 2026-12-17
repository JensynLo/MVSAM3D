#!/usr/bin/env python
"""On remoteGPU: watch a training run's monitor/ directory, run the monitor for each new checkpoint
request, and serve the web page.

  <exp>/monitor/step_XXXXXX/REQUEST   written by train.py ({"ckpt": ..., "step": ...})
  <exp>/monitor/step_XXXXXX/DONE      written here when all objects are exported
  <exp>/FINISHED                      training is over: stop watching once nothing is pending

HTTP on 127.0.0.1:<port> (reach it from the mac with scripts/open_monitor.sh):
  /             web/monitor.html
  /index.json   {"exp", "steps": [{"step", "name", "objects": [...], "done"}], "pending": [...]}
  /data/...     files under <exp>/monitor/

Before each request it waits for a GPU with >= --gpu-free-gb free memory (beyond what this process
already holds) and >= --mem-free-gb of container memory (cgroup limit minus RSS), because the machine
is shared. SAM 3D stays loaded between requests.

    nohup python scripts/watch_monitor.py --exp /data/.../runs/exp1 --config configs/monitor_abo.yaml \
        --port 8790 > /data/.../runs/exp1/watch_monitor.log 2>&1 &
"""

import argparse
import functools
import json
import os
import subprocess
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loguru import logger

WEB = Path(__file__).resolve().parent.parent / "web"


def step_dirs(mon: Path):
    return sorted(p for p in mon.glob("step_*") if p.is_dir())


def index(exp: Path) -> dict:
    mon = exp / "monitor"
    steps, pending = [], []
    for p in step_dirs(mon):
        objs = sorted(o.name for o in p.iterdir() if (o / "DONE").exists())
        if objs:
            steps.append({"name": p.name, "step": int(p.name.split("_")[1]), "objects": objs, "done": (p / "DONE").exists()})
        if (p / "REQUEST").exists() and not (p / "DONE").exists():
            pending.append(p.name)
    return {"exp": exp.name, "steps": steps, "pending": pending, "finished": (exp / "FINISHED").exists()}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, exp: Path, **kw):
        self.exp = exp
        super().__init__(*a, directory=str(WEB), **kw)

    def log_message(self, *a):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def translate_path(self, path):
        p = path.split("?", 1)[0]
        if p.startswith("/data/"):
            return str((self.exp / "monitor" / p[len("/data/"):]).resolve())
        if p in ("/", ""):
            return str(WEB / "monitor.html")
        return super().translate_path(path)

    def do_GET(self):
        if self.path.split("?", 1)[0] == "/index.json":
            body = json.dumps(index(self.exp)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()


def ckpt_ready(path: Path, settle: float = 10.0) -> bool:
    """The checkpoint exists and its size has not changed for `settle` seconds."""
    if not path.exists():
        return False
    size = path.stat().st_size
    time.sleep(settle)
    return path.exists() and path.stat().st_size == size and size > 0


def gpu_free_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=False).stdout
    return {int(a): int(b) for a, b in (line.split(",") for line in out.strip().splitlines())}


def container_free_gb():
    base = Path("/sys/fs/cgroup/memory")
    try:
        limit = int((base / "memory.limit_in_bytes").read_text())
        stat = dict(line.split() for line in (base / "memory.stat").read_text().splitlines())
        used = int(stat["total_rss"]) + int(stat.get("total_shmem", 0))
        return (limit - used) / 2 ** 30
    except (OSError, KeyError, ValueError):
        return float("inf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, type=Path)
    ap.add_argument("--config", required=True, help="monitor yaml")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--gpu-free-gb", type=float, default=12)
    ap.add_argument("--mem-free-gb", type=float, default=8)
    ap.add_argument("--serve-hours", type=float, default=24, help="keep serving this long after the run finished")
    ap.add_argument("--serve-only", action="store_true", help="only serve the page (no GPU use)")
    args = ap.parse_args()
    exp = args.exp.resolve()
    (exp / "monitor").mkdir(parents=True, exist_ok=True)

    server = ThreadingHTTPServer(("127.0.0.1", args.port), functools.partial(Handler, exp=exp))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    logger.info(f"serving {exp.name} on 127.0.0.1:{args.port}")

    monitor, gpu = None, None
    while not args.serve_only:
        idx = index(exp)
        if not idx["pending"]:
            if idx["finished"]:
                break
            time.sleep(30)
            continue
        name = idx["pending"][0]
        if gpu is None:  # pick a GPU once; CUDA is initialised after this
            free = gpu_free_mib()
            ok = [g for g, f in free.items() if f >= args.gpu_free_gb * 1024]
            if not ok or container_free_gb() < args.mem_free_gb:
                logger.info(f"{name}: waiting for resources (gpu free {free}, mem free {container_free_gb():.1f} GB)")
                time.sleep(60)
                continue
            gpu = max(ok, key=lambda g: free[g])
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
            from sam3d2gs.config import load_config
            from sam3d2gs.monitor import MONITOR_DEFAULTS, Monitor
            from sam3d2gs.sam3d.runner import Sam3DRunner
            monitor = Monitor(load_config(args.config, defaults=MONITOR_DEFAULTS), Sam3DRunner(), exp / "monitor" / "_views")
            logger.info(f"models loaded on GPU {gpu}")
        elif container_free_gb() < args.mem_free_gb / 2 or gpu_free_mib()[gpu] < 2048:
            logger.info(f"{name}: waiting (gpu {gpu} free {gpu_free_mib()[gpu]} MiB, mem free {container_free_gb():.1f} GB)")
            time.sleep(60)
            continue
        from sam3d2gs.engine import load_net
        req = json.loads((exp / "monitor" / name / "REQUEST").read_text())
        if not ckpt_ready(Path(req["ckpt"])):
            # the run writes the checkpoint before the request, but this side of the shared disk can
            # see the small REQUEST before the large checkpoint has arrived
            logger.info(f"{name}: waiting for {req['ckpt']}")
            time.sleep(30)
            continue
        t0 = time.time()
        try:
            net, ck = load_net(req["ckpt"], monitor.runner)
            monitor.run(net, ck["config"]["model"], exp / "monitor" / name, {"step": ck["step"], "ckpt": req["ckpt"]})
            logger.info(f"{name} done in {time.time() - t0:.0f}s")
        except Exception as e:  # noqa: BLE001 - record a failed step and continue watching
            logger.exception(f"{name} failed: {e}")
            (exp / "monitor" / name / "DONE").write_text(f"failed: {e}")
    if monitor is not None:
        # free the GPU (shared machine) for sure: replace this process with a serve-only one (dropping
        # references inside the SAM 3D code is not enough). The listening socket is not inherited.
        logger.info("run finished; restarting as a serve-only process to release the GPU")
        server.server_close()
        os.execv(sys.executable, [sys.executable, os.path.abspath(__file__), "--exp", str(exp), "--config", args.config,
                                  "--port", str(args.port), "--serve-hours", str(args.serve_hours), "--serve-only"])
    logger.info(f"run finished; serving for {args.serve_hours} h more")
    time.sleep(args.serve_hours * 3600)


if __name__ == "__main__":
    main()
