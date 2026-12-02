"""Send generation jobs to a running `sglang serve` (MiniMax-H3, fl2va) one at a time and save the videos.

  python sglang_client.py <jobs.jsonl> <port> <steps> [--stats stats.jsonl]

One JSON object per line, the same keys as gen/generate.py's jobs:
  prompt (required), out (required, .mp4), image (first frame; without it the job is text-to-video),
  seconds (5 to 15, default 5), seed (default 0), height / width (default 320 / 480: Zero-WAM's ICL size).
Relative paths are taken from the current directory. The first frame is resized to width x height with bilinear
filtering and no crop, the way diffusers does it, before it is sent. Jobs whose `out` already exists are skipped.
"""
import argparse
import json
import math
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("jobs")
p.add_argument("port", type=int)
p.add_argument("steps", type=int, help="sigma grid points including the final zero (50; 5 for a 4-step LoRA)")
p.add_argument("--stats", help="append one JSON line per video (seconds from request to saved video)")
args = p.parse_args()
base = f"http://127.0.0.1:{args.port}/v1/videos"


def call(url, body=None):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return r.read()


tmp = Path(tempfile.mkdtemp(prefix="h3_frames_"))
failed = 0
for i, line in enumerate(open(args.jobs)):
    if not line.strip():
        continue
    job = json.loads(line)
    out = Path(job["out"]).resolve()
    if out.exists():
        print(f"skip {job['out']} (exists)", flush=True)
        continue
    w, h, seconds = job.get("width", 480), job.get("height", 320), float(job.get("seconds", 5))
    conditions = []
    if job.get("image"):
        frame = tmp / f"{i}.png"
        Image.open(job["image"]).convert("RGB").resize((w, h), Image.BILINEAR).save(frame)
        conditions = [{"type": "image", "uri": f"file://{frame}", "role": "keyframe", "frame_index": 0}]
    body = {
        "model": "MiniMaxAI/MiniMax-H3", "prompt": job["prompt"], "task": "fl2va" if conditions else "t2va",
        "seconds": seconds, "conditions": conditions,
        "target": {"short_edge": min(w, h), "aspect_ratio": "auto" if conditions else f"{w // math.gcd(w, h)}:{h // math.gcd(w, h)}", "duration_seconds": seconds},
        "num_outputs_per_prompt": 1, "num_inference_steps": args.steps, "flow_shift": 12.0, "audio_flow_shift": 3.0,
        "seed": job.get("seed", 0),
    }
    t0 = time.time()
    vid = json.loads(call(base, body))["id"]
    while True:
        status = json.loads(call(f"{base}/{vid}"))
        if status["status"] in ("completed", "failed"):
            break
        time.sleep(1)
    if status["status"] == "failed":
        failed += 1
        print(f"failed {job['out']}: {json.dumps(status.get('error'))[:600]}", flush=True)
        continue
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(call(f"{base}/{vid}/content"))
    seconds_taken = time.time() - t0
    if args.stats:
        with open(args.stats, "a") as f:
            f.write(json.dumps({"out": job["out"], "seconds": round(seconds_taken, 1)}) + "\n")
    print(f"saved {job['out']} in {seconds_taken:.0f}s", flush=True)
sys.exit(1 if failed else 0)
