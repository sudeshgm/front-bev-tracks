"""Persistent YOLOPv2 (+ optional RF-DETR) worker: load once, take jobs from a spool folder.

One process per GPU. The models are loaded once; every split after the first
skips the Python start, the CUDA start and the model load. The work per split is
scripts/overlay.py infer(), call for call, so the caches are the same as a
one-shot `overlay.py` run with the same flags (scripts/regress_speedups.py
checks this).

    python scripts/yolopv2_server.py --spool /dev/shm/spool --weights yolopv2.pt --device cuda:0 [--rfdetr]

A job is a JSON file dropped into <spool>/incoming/ (write it as *.tmp and
rename to *.json so it is never read half-written):

    {"frames": "split_0007/frames.npy" | "video": "split.mp4", "repeat": 1,
     "motion": "split_motion.csv", "camera": "split_camera.json",
     "cache": "out/split_0007.npz", "rfdetr_cache": "out/split_0007_rfdetr.npz",
     "lane_store": "polylines"}

The server moves it to <spool>/running/, then to <spool>/done/ (with
"seconds") or <spool>/failed/ (with "error"). While one job runs, the next one
is claimed and its first frames are decoded in a thread (prefetch).
"rfdetr_cache" is only used with --rfdetr: both models see the same decoded
frame, so the split is decoded once and no PNG is written or read.
--once drains the queue and exits (tests, batch use).

This protocol is this repo's own; it is not a copy of or-motionlens-2d's
rfdetr_server.py, which was not available when this was written.
"""

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import overlay as ov  # noqa: E402


def claim(spool):
    for path in sorted((spool / "incoming").glob("*.json")):
        target = spool / "running" / path.name
        try:
            path.rename(target)
        except OSError:
            continue  # another worker took it
        return target
    return None


args_prefetch = [False]   # set by main(): --prefetch


def open_job(path, prefetch_depth):
    job = json.loads(path.read_text())
    camera = ov.CylinderCamera.load(job["camera"])
    samples, _poses, _dt = ov.load_motion(job["motion"])
    source = ov.open_frames(job.get("video"), job.get("frames"), camera, int(job.get("repeat", 1)))
    reader = ov.Prefetcher(source, depth=prefetch_depth) if prefetch_depth > 0 and args_prefetch[0] else None
    return {"path": path, "job": job, "camera": camera, "samples": samples, "source": source, "reader": reader}


def run_job(state, args, model, rf_model):
    job = state["job"]
    rf_job = None
    if rf_model is not None and job.get("rfdetr_cache"):
        rf_job = {"model": rf_model, "cache": Path(job["rfdetr_cache"]), "batch": args.rfdetr_batch}
    Path(job["cache"]).parent.mkdir(parents=True, exist_ok=True)
    ov.infer(
        state["source"], args.weights, state["samples"], state["camera"], Path(job["cache"]),
        device=args.device, batch=args.yolo_batch, gpu_letterbox=args.yolo_gpu_letterbox,
        gpu_decode=args.yolo_gpu_decode, lane_store=job.get("lane_store", args.lane_store),
        prefetch=False, rf_job=rf_job, model=model, fast_nms=args.yolo_nms or args.speedups == "safe",
        reader=state["reader"], cold_first_call=args.match_cold_first_frame,
    )


def finish(state, folder, **extra):
    record = dict(state["job"], **extra)
    target = state["path"].parent.parent / folder / state["path"].name
    target.write_text(json.dumps(record, indent=1))
    state["path"].unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--spool", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rfdetr", action="store_true", help="Also hold RF-DETR Large; run it on the same frames.")
    parser.add_argument("--rfdetr-device", default=None, help="Default: --device.")
    parser.add_argument("--rfdetr-resolution", type=int)
    parser.add_argument("--rfdetr-batch", type=int, default=1, help="APPROXIMATE when > 1.")
    parser.add_argument("--rfdetr-tf32", action="store_true", help="APPROXIMATE.")
    parser.add_argument("--rfdetr-optimize", choices=("off", "export", "compile"), default="off", help="APPROXIMATE.")
    parser.add_argument("--yolo-batch", type=int, default=1, help="APPROXIMATE when > 1.")
    parser.add_argument("--yolo-gpu-letterbox", action="store_true", help="APPROXIMATE.")
    parser.add_argument("--yolo-gpu-decode", action="store_true", help="APPROXIMATE.")
    parser.add_argument("--lane-store", choices=("polylines", "band"), default="polylines")
    parser.add_argument("--match-cold-first-frame", action="store_true",
                        help="Run frame 0 of every job unoptimised, like the first call of a fresh process (the old "
                             "one-process-per-split path). Off by default; see cold_warm_probe in regress_speedups.py.")
    parser.add_argument("--prefetch", action="store_true", help="EXACT speedup (item 9): decode the next job's frames ahead in a thread. Off by default.")
    parser.add_argument("--prefetch-depth", type=int, default=64, help="Frames decoded ahead when --prefetch is set.")
    parser.add_argument("--yolo-nms", action="store_true", help="EXACT speedup (item 2): vectorised NMS. Default: the old per-box NMS loop.")
    parser.add_argument("--speedups", choices=("none", "safe"), default="none",
                        help="safe: switch on --yolo-nms and --lane-store band together. Default none.")
    parser.add_argument("--cold-first-call", action="store_true",
                        help="Same as --match-cold-first-frame (frame 0 of every job unoptimised). Off by default.")
    parser.add_argument("--poll", type=float, default=0.2)
    parser.add_argument("--once", action="store_true", help="Exit when the queue is empty.")
    args = parser.parse_args(argv)
    args_prefetch[0] = args.prefetch
    if args.cold_first_call:
        args.match_cold_first_frame = True
    if args.speedups == "safe" and args.lane_store == "polylines":
        args.lane_store = "band"
    for folder in ("incoming", "running", "done", "failed"):
        (args.spool / folder).mkdir(parents=True, exist_ok=True)

    ov.torch.set_num_threads(4)
    model = ov.load_yolopv2(args.weights, args.device)
    rf_model = None
    if args.rfdetr:
        rf_model = ov._rfdetr().load_model(args.rfdetr_resolution, args.rfdetr_device or args.device,
                                           tf32=args.rfdetr_tf32, optimize=args.rfdetr_optimize)
    print("ready", args.device, "rfdetr" if rf_model is not None else "", flush=True)

    upcoming = None
    while True:
        if upcoming is None:
            path = claim(args.spool)
            if path is None:
                if args.once:
                    return 0
                time.sleep(args.poll)
                continue
            try:
                upcoming = open_job(path, args.prefetch_depth)
            except Exception as error:  # bad job file
                (args.spool / "failed" / path.name).write_text(json.dumps({"error": repr(error)}))
                path.unlink(missing_ok=True)
                continue
        current, upcoming = upcoming, None
        start = time.perf_counter()
        try:
            # Claim the next split now, so its frames decode while this one runs.
            nxt = claim(args.spool)
            if nxt is not None:
                try:
                    upcoming = open_job(nxt, args.prefetch_depth)
                except Exception as error:
                    (args.spool / "failed" / nxt.name).write_text(json.dumps({"error": repr(error)}))
                    nxt.unlink(missing_ok=True)
            run_job(current, args, model, rf_model)
            finish(current, "done", seconds=round(time.perf_counter() - start, 4))
            print("done", current["path"].name, round(time.perf_counter() - start, 3), flush=True)
        except (Exception, SystemExit) as error:
            finish(current, "failed", error=repr(error), trace=traceback.format_exc())
            print("failed", current["path"].name, repr(error), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
