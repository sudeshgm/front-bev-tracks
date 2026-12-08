"""Old vs new YOLOPv2 / RF-DETR cache paths: equivalence and timing.

    python scripts/regress_speedups.py --clips clips.json --weights yolopv2.pt \
        --work /tmp/regress --out regress.json [--device cuda] [--rfdetr NAME,NAME] [--old-ref 8ffdcb6]

clips.json: [{"name", "video" | "frames", "motion", "camera", "repeat"?}, ...]

The "old" path is scripts/overlay.py and scripts/rfdetr_objects.py exactly as
they were at --old-ref (read with `git show`), or from --old-dir. Exact items
must match bit for bit (boxes, scores, lane polylines, lane bands, RF-DETR
rows and names, and the tracks/world_vru built from them); the approximate
items (batching, GPU letterbox/decode, RF-DETR batch/TF32/optimize) report
IoU-matched max coordinate and score deltas, boxes that cross a threshold, lane
band pixels that differ, and whether the tracks change.
"""

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import overlay as new  # noqa: E402
import rfdetr_objects as new_rf  # noqa: E402

YOLO_CONF = 0.4
RF_THRESHOLDS = (0.2, 0.5)


# ---------------------------------------------------------------- old code
def load_old(work, old_ref=None, old_dir=None):
    folder = Path(work) / "old" / "scripts"
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("overlay.py", "rfdetr_objects.py"):
        if old_dir:
            shutil.copy(Path(old_dir) / name, folder / name)
        else:
            text = subprocess.run(["git", "-C", str(ROOT), "show", f"{old_ref}:scripts/{name}"],
                                  check=True, capture_output=True, text=True).stdout
            (folder / name).write_text(text)
    # 8ffdcb6 used score[keep, None], which IndexError's on torch 2.5.1 (mask
    # [3,H,W] vs [3,1,H,W]). unsqueeze(1) is what torch 2.15 computed.
    overlay = folder / "overlay.py"
    overlay.write_text(
        overlay.read_text().replace("score[keep, None]", "score[keep].unsqueeze(1)")
    )
    mods = {}
    for key, name in (("overlay", "overlay.py"), ("rf", "rfdetr_objects.py")):
        spec = importlib.util.spec_from_file_location(f"old_{key}", folder / name)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        mods[key] = module
    return mods["overlay"], mods["rf"]


# ---------------------------------------------------------------- comparisons
def _bits(a):
    a = np.asarray(a)
    return a.dtype.str, a.shape, a.tobytes()


def frames_equal(xs, ys):
    """Per-frame lists of arrays (or lists of arrays): bit-identical?"""
    if len(xs) != len(ys):
        return False, f"{len(xs)} vs {len(ys)} frames"
    bad = []
    for index, (x, y) in enumerate(zip(xs, ys)):
        if isinstance(x, (list, tuple)) or (isinstance(x, np.ndarray) and x.dtype == object):
            x, y = list(x), list(y)
            same = len(x) == len(y) and all(_bits(a) == _bits(b) for a, b in zip(x, y))
        else:
            same = _bits(x) == _bits(y)
        if not same:
            bad.append(index)
    return not bad, (f"frames differ: {bad[:10]}" if bad else "identical")


def compare_yolo_exact(ref_cache, cand_cache, camera):
    with np.load(ref_cache, allow_pickle=True) as a, np.load(cand_cache, allow_pickle=True) as b:
        out = {}
        for key in ("boxes", "scores", "edges"):
            out[key] = frames_equal(list(a[key]), list(b[key]))
        out["lanes"] = frames_equal(new.cache_lanes(a, camera), new.cache_lanes(b, camera))
        out["identical"] = all(v[0] for v in out.values())
        if not out["boxes"][0]:
            # How big is the difference? IoU-matched max coordinate / score delta, and which frames.
            out["box_delta"] = match_delta(list(a["boxes"]), list(b["boxes"]))
            out["box_delta"]["frames_differing"] = [
                i for i, (x, y) in enumerate(zip(a["boxes"], b["boxes"]))
                if np.asarray(x).tobytes() != np.asarray(y).tobytes()]
    return out


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_delta(ref_rows, cand_rows, ref_names=None, cand_names=None, thresholds=(YOLO_CONF,), iou_min=0.5):
    """Greedy IoU matching per frame (same class when names are given)."""
    stats = {"frames": len(ref_rows), "ref_boxes": 0, "cand_boxes": 0, "matched": 0, "unmatched_ref": 0,
             "unmatched_cand": 0, "max_coord_delta_px": 0.0, "max_score_delta": 0.0,
             "threshold_crossings": {str(t): 0 for t in thresholds}, "frames_identical": 0}
    for index, (ra, ca) in enumerate(zip(ref_rows, cand_rows)):
        ra = np.asarray(ra, dtype=np.float64).reshape(len(ra), -1) if len(ra) else np.zeros((0, 5))
        ca = np.asarray(ca, dtype=np.float64).reshape(len(ca), -1) if len(ca) else np.zeros((0, 5))
        score_col = 6 if ra.shape[1] == 7 else 4
        rn = ref_names[index] if ref_names is not None else [None] * len(ra)
        cn = cand_names[index] if cand_names is not None else [None] * len(ca)
        stats["ref_boxes"] += len(ra)
        stats["cand_boxes"] += len(ca)
        if ra.shape == ca.shape and ra.tobytes() == ca.tobytes() and list(rn) == list(cn):
            stats["frames_identical"] += 1
        pairs = sorted(((-_iou(r, c), i, j) for i, r in enumerate(ra) for j, c in enumerate(ca)
                        if rn[i] == cn[j] and _iou(r, c) >= iou_min))
        used_r, used_c = set(), set()
        for _cost, i, j in pairs:
            if i in used_r or j in used_c:
                continue
            used_r.add(i)
            used_c.add(j)
            stats["matched"] += 1
            stats["max_coord_delta_px"] = max(stats["max_coord_delta_px"], float(np.abs(ra[i, :4] - ca[j, :4]).max()))
            ds = abs(ra[i, score_col] - ca[j, score_col])
            stats["max_score_delta"] = max(stats["max_score_delta"], float(ds))
            for t in thresholds:
                if (ra[i, score_col] >= t) != (ca[j, score_col] >= t):
                    stats["threshold_crossings"][str(t)] += 1
        for i in set(range(len(ra))) - used_r:
            stats["unmatched_ref"] += 1
        for j in set(range(len(ca))) - used_c:
            stats["unmatched_cand"] += 1
    return stats


def band_stack(cache):
    with np.load(cache, allow_pickle=True) as data:
        packed = data["lane_band"]
        return np.stack([new.unpack_band(packed, i) for i in range(len(packed))]) if len(packed) else None


def compare_yolo_approx(ref_band_cache, cand_band_cache, camera):
    with np.load(ref_band_cache, allow_pickle=True) as a, np.load(cand_band_cache, allow_pickle=True) as b:
        stats = match_delta(list(a["boxes"]), list(b["boxes"]))
        stats["lanes_identical"] = frames_equal(new.cache_lanes(a, camera), new.cache_lanes(b, camera))
    ba, bb = band_stack(ref_band_cache), band_stack(cand_band_cache)
    stats["lane_band_pixels_differ"] = int((ba != bb).sum())
    stats["lane_band_pixels_on_ref"] = int(ba.sum())
    stats["boxes_identical"] = stats["frames_identical"] == stats["frames"]
    return stats


def compare_rf(ref_cache, cand_cache, exact):
    ra, na = new_rf.load_cache(ref_cache)
    rb, nb = new_rf.load_cache(cand_cache)
    if exact:
        rows = frames_equal(ra, rb)
        names = (na == nb, "identical" if na == nb else "names differ")
        return {"rows": rows, "names": names, "identical": rows[0] and names[0]}
    stats = match_delta(ra, rb, na, nb, thresholds=RF_THRESHOLDS)
    stats["identical"] = stats["frames_identical"] == stats["frames"]
    return stats


# ---------------------------------------------------------------- tracks
def _clean(value):
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_clean(v) for v in value.tolist()]
    if isinstance(value, (np.floating, float)):
        return float(value).hex()  # bit-exact
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def label_tracks(module, clip, cache, rf_cache, threshold=0.5):
    camera = module.CylinderCamera.load(clip["camera"])
    samples, poses, frame_dt = module.load_motion(clip["motion"])
    rows, names = new_rf.load_cache(rf_cache)
    rf = {"rows": rows, "names": names, "threshold": threshold, "mode": "label"}
    module.VRU_SMOOTHER = "kalman"
    vehicles, others, _packed, _render = module.track_label_mode(samples, poses, cache, camera, rf, frame_dt)
    return vehicles, others


def vehicle_tracks(module, clip, cache):
    camera = module.CylinderCamera.load(clip["camera"])
    samples, poses, frame_dt = module.load_motion(clip["motion"])
    packed = module.build_frames(samples, poses, cache, camera)
    objects = module.track_objects(packed, score_min=0.4, max_gap=max(8, int(round(1.0 / frame_dt))))
    module.smooth_world(objects, poses, frame_dt)
    module.extend_tracks(objects, packed, horizon=2.0)
    lanes = module.fit_lane_curves(packed, camera.project_many, camera.lift)
    return objects, lanes


def track_summary(tracks):
    out = {}
    for track in tracks:
        if track.get("hits", 0) >= 3:
            key = str(track.get("kind", "vehicle"))
            out[key] = out.get(key, 0) + 1
    return out


def compare_tracks(ref, cand):
    same = json.dumps(_clean(ref)) == json.dumps(_clean(cand))
    result = {"identical": same, "ref": track_summary(ref), "cand": track_summary(cand)}
    if not same:
        # world_vru delta on tracks with the same id and the same samples.
        by_id = {t["id"]: t for t in cand}
        worst, compared = 0.0, 0
        for track in ref:
            other = by_id.get(track["id"])
            if other is None or len(other["samples"]) != len(track["samples"]):
                continue
            for s, o in zip(track["samples"], other["samples"]):
                for key in ("world_vru", "world"):
                    if key in s and key in o:
                        worst = max(worst, float(np.abs(np.subtract(s[key], o[key])).max()))
                        compared += 1
        result["same_id_tracks_max_world_delta_m"] = worst
        result["compared_samples"] = compared
        result["ids_ref"] = sorted(int(t["id"]) for t in ref if t.get("hits", 0) >= 3)
        result["ids_cand"] = sorted(int(t["id"]) for t in cand if t.get("hits", 0) >= 3)
    return result


# ---------------------------------------------------------------- runners
def clip_source(module, clip, camera):
    return module.open_frames(clip.get("video"), clip.get("frames"), camera, int(clip.get("repeat", 1)))



def try_variant(record, tag, fn):
    """Run fn and return its value. On failure, store the error and return None.

    One bad approximate path (the T4 run died in G_gpu_decode) must not kill
    the rest of the clip or the remaining clips.
    """
    try:
        return fn()
    except Exception as error:
        record[f"{tag}_error"] = {
            "type": type(error).__name__,
            "message": str(error),
            "trace": traceback.format_exc(),
        }
        print(f"ERROR {tag}: {type(error).__name__}: {error}", flush=True)
        return None


def timed(fn):
    start = time.perf_counter()
    value = fn()
    return value, time.perf_counter() - start


def decode_micro(clip, model, device, repeats=3):
    """Old Python NMS loop vs the new decode on the same model outputs."""
    camera = new.CylinderCamera.load(clip["camera"])
    source = clip_source(new, clip, camera)
    preds = []
    import torch

    torch.set_num_threads(4)
    while True:
        image = new.read_frame(source)
        if image is None:
            break
        with torch.no_grad():
            pred, _d, lanes = model(new.letterbox(image).to(device))
        preds.append((new._heads_to_cpu(pred), new.lane_band(lanes, 0)))
    same = all(new.decode_boxes(p, camera) == new.decode_boxes_reference(p, camera) for p, _ in preds)
    t_old = min(timed(lambda: [new.decode_boxes_reference(p, camera) for p, _ in preds])[1] for _ in range(repeats))
    t_new = min(timed(lambda: [new.decode_boxes(p, camera) for p, _ in preds])[1] for _ in range(repeats))
    t_cand = min(timed(lambda: [new._candidates(p, YOLO_CONF) for p, _ in preds])[1] for _ in range(repeats))
    masks = [new.band_mask(b, camera) for _, b in preds]
    t_poly = min(timed(lambda: [new.lane_polylines(m, camera) for m in masks])[1] for _ in range(repeats))
    n = max(1, len(preds))
    return {"frames": len(preds), "identical": same, "old_decode_ms": 1000 * t_old / n,
            "new_decode_ms": 1000 * t_new / n, "of_which_tensor_candidates_ms": 1000 * t_cand / n,
            "lane_polylines_ms": 1000 * t_poly / n}


def cold_warm_probe(weights, clip, device, repeats=3):
    """Does a TorchScript model's first call differ from its later calls?

    Everything on frame 0 of the first clip, heads and lane output compared bit for bit:
      cold      first call of a freshly loaded model (what a new process does), `repeats` fresh loads
      warm      2nd and 3rd call of one model
      cold_opt  first call under torch.jit.optimized_execution(False) (the --match-cold-first-frame mitigation)
    The first-call (profiling) run uses the unoptimised graph; later calls use the optimised, possibly fused one.
    """
    import torch

    camera = new.CylinderCamera.load(clip["camera"])
    image = new.read_frame(clip_source(new, clip, camera))
    x = new.letterbox(image).to(device)

    def call(model, ctx=None):
        with torch.no_grad():
            if ctx is None:
                pred, _d, lanes = model(x)
            else:
                with ctx:
                    pred, _d, lanes = model(x)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        return [f.detach().float().cpu().clone() for f in pred[0]] + [lanes.detach().float().cpu().clone()]

    def same(a, b):
        return all(torch.equal(u, v) for u, v in zip(a, b))

    def delta(a, b):
        return max(float((u - v).abs().max()) for u, v in zip(a, b))

    out = {"device": device}
    colds = [call(new.load_yolopv2(weights, device)) for _ in range(repeats)]
    out["cold_vs_cold_repeat_identical"] = all(same(colds[0], c) for c in colds[1:])
    model = new.load_yolopv2(weights, device)
    first, second, third = call(model), call(model), call(model)
    out["call1_vs_call2_identical"] = same(first, second)
    out["call2_vs_call3_identical"] = same(second, third)
    out["call1_vs_call2_max_abs_delta"] = delta(first, second)
    out["cold_vs_warm_identical"] = same(colds[0], third)
    out["cold_opt_vs_cold_identical"] = None
    cold_opt = call(new.load_yolopv2(weights, device), torch.jit.optimized_execution(False))
    out["cold_opt_vs_cold_identical"] = same(cold_opt, colds[0])
    out["cold_opt_vs_warm_identical"] = same(cold_opt, third)
    out["cold_opt_vs_cold_max_abs_delta"] = delta(cold_opt, colds[0])
    return out


def png_vs_npy(clip, work):
    """Frame handoff cost: write+read PNG (old split handoff) vs raw .npy."""
    import cv2

    camera = new.CylinderCamera.load(clip["camera"])
    source = clip_source(new, clip, camera)
    frames = list(new.iter_frames(lambda: new.read_frame(source)))
    folder = Path(work) / "handoff" / clip["name"]
    png, npy = folder / "png", folder / "npy"
    png.mkdir(parents=True, exist_ok=True)
    npy.mkdir(parents=True, exist_ok=True)
    _, t_png_w = timed(lambda: [cv2.imwrite(str(png / f"{i:06d}.png"), f) for i, f in enumerate(frames)])
    _, t_npy_w = timed(lambda: [np.save(npy / f"{i:06d}.npy", f) for i, f in enumerate(frames)])
    back_png, t_png_r = timed(lambda: [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in sorted(png.glob("*.png"))])
    back_npy, t_npy_r = timed(lambda: [np.load(p) for p in sorted(npy.glob("*.npy"))])
    stack = folder / "frames.npy"
    np.save(stack, np.stack(frames))
    same = all(np.array_equal(a, b) and np.array_equal(a, c) for a, b, c in zip(frames, back_png, back_npy))
    n = max(1, len(frames))
    return {"frames": len(frames), "pixels_identical": same,
            "png_write_ms": 1000 * t_png_w / n, "png_read_ms": 1000 * t_png_r / n,
            "png_read_x2_ms": 2000 * t_png_r / n,
            "npy_write_ms": 1000 * t_npy_w / n, "npy_read_ms": 1000 * t_npy_r / n,
            "png_dir": str(png), "npy_dir": str(npy), "npy_stack": str(stack)}


def cold_start(weights, device):
    code = ("import time,torch;t=time.perf_counter();"
            f"m=torch.jit.load({str(weights)!r},map_location={device!r}).eval();"
            "x=torch.zeros(1,3,640,640,device=" + repr(device) + ");"
            "torch.no_grad().__enter__();m(x);"
            "print(time.perf_counter()-t)")
    start = time.perf_counter()
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    total = time.perf_counter() - start
    return {"process_total_s": total, "load_and_first_forward_s": float(out.stdout.strip().splitlines()[-1])}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--clips", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--old-ref", default="8ffdcb6")
    parser.add_argument("--old-dir", type=Path)
    parser.add_argument("--rfdetr", default="", help="Comma list of clip names to also run RF-DETR on (slow on CPU).")
    parser.add_argument("--rfdetr-approx", default="", help="Subset of --rfdetr for the approximate RF-DETR variants.")
    parser.add_argument("--yolo-batches", default="8,16")
    parser.add_argument("--rfdetr-batch", type=int, default=4)
    parser.add_argument("--cold-check-max-frames", type=int, default=100,
                        help="GPU only: run the fresh-model (cold) reference and mitigation checks on clips up to this many frames.")
    parser.add_argument("--force-cold-checks", action="store_true", help="Run the cold/warm checks on CPU too (testing the harness).")
    parser.add_argument("--skip", default="", help="Comma list of steps to skip: approx,server,handoff,rfapprox,compile")
    args = parser.parse_args(argv)
    skip = set(filter(None, args.skip.split(",")))
    args.work.mkdir(parents=True, exist_ok=True)
    clips = json.loads(args.clips.read_text())
    old, old_rf = load_old(args.work, args.old_ref, args.old_dir)
    import torch

    cuda = args.device.startswith("cuda")
    sync = (lambda: torch.cuda.synchronize()) if cuda else (lambda: None)
    report = {"device": args.device, "torch": torch.__version__, "threads": 4,
              "gpu": torch.cuda.get_device_name(0) if cuda else None, "clips": {}, "totals": {}}
    try:
        import importlib.metadata as md

        report["rfdetr_version"] = md.version("rfdetr")
    except Exception:
        report["rfdetr_version"] = None
    report["cold_start"] = cold_start(args.weights, args.device)
    if clips:
        try:
            report["cold_warm_probe"] = cold_warm_probe(args.weights, clips[0], args.device)
            print("cold_warm_probe", json.dumps(report["cold_warm_probe"]), flush=True)
        except Exception as error:
            report["cold_warm_probe"] = {"error": {"type": type(error).__name__, "message": str(error),
                                                    "trace": traceback.format_exc()}}
    model, report["model_load_s"] = timed(lambda: new.load_yolopv2(args.weights, args.device))
    rf_names = set(filter(None, args.rfdetr.split(",")))
    rf_approx = set(filter(None, args.rfdetr_approx.split(","))) or rf_names
    rf_model = None
    totals = {}

    def add(key, seconds):
        totals[key] = totals.get(key, 0.0) + seconds

    def save():
        report["totals"] = totals
        args.out.write_text(json.dumps(report, indent=1, default=str))

    for clip in clips:
        name = clip["name"]
        print("==", name, flush=True)
        work = args.work / name
        work.mkdir(parents=True, exist_ok=True)
        camera = new.CylinderCamera.load(clip["camera"])
        samples, poses, _dt = new.load_motion(clip["motion"])
        r = {"frames": len(samples)}
        report["clips"][name] = r

        def run(tag, fn):
            return try_variant(r, tag, fn)

        # A: old infer, exactly the old code (loads its own model on the CPU, as before).
        if args.device == "cpu":
            out = run("old_infer", lambda: timed(lambda: old.infer(clip_source(old, clip, camera), args.weights, samples, camera, work / "A.npz")))
        else:
            # Old GPU behaviour (what or-motionlens-2d's _OnGpu does, per the user's description):
            # model on the GPU, every output copied back as float, old CPU decode and threshold.
            out = run("old_infer", lambda: timed(lambda: old_gpu_infer(old, model, clip, camera, samples, work / "A.npz", args.device, sync)))
        if out is not None:
            _, t = out
            r["time_old_infer_s"] = t
            add("old_infer", t)
        if args.device != "cpu":
            # Control: is the old GPU path itself run-to-run deterministic on this GPU?
            # (old_gpu_infer returns None; the wrapper returns True so run() can tell success from a recorded error.)
            if run("A2_old_rerun", lambda: (old_gpu_infer(old, model, clip, camera, samples, work / "A2.npz", args.device, sync), True)[1]) \
                    and (work / "A.npz").exists():
                r["A2_old_rerun_vs_old"] = compare_yolo_exact(work / "A.npz", work / "A2.npz", camera)

        if (args.device != "cpu" or args.force_cold_checks) and len(samples) <= args.cold_check_max_frames:
            # The old production path starts a fresh process per split, so its frame 0 is the first call of a fresh
            # TorchScript model. A_cold is that. A is the same loop on the model the regression has already used.
            def _cold_ref():
                fresh = new.load_yolopv2(args.weights, args.device)
                old_gpu_infer(old, fresh, clip, camera, samples, work / "A_cold.npz", args.device, sync)
                return True
            if run("A_cold", _cold_ref):
                r["A_cold_vs_A_warm_model"] = compare_yolo_exact(work / "A_cold.npz", work / "A.npz", camera)
                # The persistent-server situation: warm shared model against the cold per-process reference.
                if run("B_warm_vs_cold", lambda: (new.infer(clip_source(new, clip, camera), args.weights, samples, camera,
                        work / "Bw.npz", device=args.device, model=model), True)[1]):
                    r["B_warm_vs_A_cold"] = compare_yolo_exact(work / "A_cold.npz", work / "Bw.npz", camera)
                # The mitigation: frame 0 unoptimised on the shared model.
                if run("B_cold_first_call", lambda: (new.infer(clip_source(new, clip, camera), args.weights, samples, camera,
                        work / "Bc.npz", device=args.device, model=model, cold_first_call=True), True)[1]):
                    r["B_cold_first_call_vs_A_cold"] = compare_yolo_exact(work / "A_cold.npz", work / "Bc.npz", camera)

        # B: new default path = pre-speedup path (no prefetch, old NMS loop; heads copied back before the decode).
        out = run("B_default", lambda: timed(lambda: new.infer(clip_source(new, clip, camera), args.weights, samples, camera, work / "B.npz",
                                       device=args.device, model=model)))
        if out is not None:
            _, t = out
            r["time_new_infer_s"] = t
            add("new_infer", t)
            if (work / "A.npz").exists():
                r["B_default_vs_old"] = compare_yolo_exact(work / "A.npz", work / "B.npz", camera)
        out = run("B0_no_prefetch", lambda: timed(lambda: new.infer(clip_source(new, clip, camera), args.weights, samples, camera, work / "B0.npz",
                                       device=args.device, model=model, prefetch=False)))
        if out is not None:
            _, t = out
            r["time_new_infer_no_prefetch_s"] = t
            add("new_infer_no_prefetch", t)
            if (work / "A.npz").exists():
                r["B0_no_prefetch_vs_old"] = compare_yolo_exact(work / "A.npz", work / "B0.npz", camera)
        out = run("B1_legacy_decode", lambda: timed(lambda: new.infer(clip_source(new, clip, camera), args.weights, samples, camera, work / "B1.npz",
                                       device=args.device, model=model, prefetch=False, legacy_decode=True)))
        if out is not None:
            _, t = out
            r["time_new_infer_legacy_decode_no_prefetch_s"] = t
            add("new_infer_legacy_decode_no_prefetch", t)

        # Speedups are opt-in now: B_default above is the new default = the pre-speedup path. Each exact speedup
        # is also run on its own, and all of the safe ones together (--speedups safe: vectorised NMS + band).
        for tag, kw in (("B_prefetch", {"prefetch": True}), ("B_fast_nms", {"fast_nms": True}),
                        ("S_safe", {"fast_nms": True, "lane_store": "band"})):
            out = run(tag, lambda kw=kw, tag=tag: timed(lambda: new.infer(clip_source(new, clip, camera), args.weights, samples,
                                                                          camera, work / f"{tag}.npz", device=args.device,
                                                                          model=model, **kw)))
            if out is not None:
                _, t = out
                r[f"time_{tag}_s"] = t
                add(tag, t)
                if (work / "A.npz").exists() and (work / f"{tag}.npz").exists():
                    r[f"{tag}_vs_old"] = compare_yolo_exact(work / "A.npz", work / f"{tag}.npz", camera)

        # D: lane band in the cache, polylines on read (item 5).
        out = run("D_band", lambda: timed(lambda: new.infer(clip_source(new, clip, camera), args.weights, samples, camera, work / "D.npz",
                                       device=args.device, model=model, lane_store="band")))
        if out is not None:
            _, t = out
            r["time_new_infer_band_s"] = t
            add("new_infer_band", t)
            if (work / "A.npz").exists():
                r["D_band_vs_old"] = compare_yolo_exact(work / "A.npz", work / "D.npz", camera)
            if (work / "D.npz").exists():
                with np.load(work / "D.npz", allow_pickle=True) as data:
                    _, t = timed(lambda: new.cache_lanes(data, camera))
                r["time_cpu_job_polylines_from_band_s"] = t
        r["cache_bytes"] = {k: os.path.getsize(work / f"{k}.npz") for k in ("A", "D") if (work / f"{k}.npz").exists()}

        micro = run("decode_micro", lambda: decode_micro(clip, model, args.device))
        if micro is not None:
            r["decode_micro"] = micro
            for key in ("old_decode_ms", "new_decode_ms", "lane_polylines_ms"):
                add("decode_" + key, micro[key] * micro["frames"] / 1000)

        if "handoff" not in skip:
            h = run("handoff", lambda: png_vs_npy(clip, args.work))
            if h is not None:
                r["handoff"] = h
                for frames_key, tag in (("png_dir", "E_png"), ("npy_dir", "E_npy_dir"), ("npy_stack", "E_npy_stack")):
                    fclip = dict(clip, frames=h[frames_key], video=None)
                    if run(tag, lambda fclip=fclip, tag=tag: new.infer(clip_source(new, fclip, camera), args.weights, samples, camera, work / f"{tag}.npz",
                              device=args.device, model=model)) is not None and (work / "A.npz").exists():
                        r[f"{tag}_vs_old"] = compare_yolo_exact(work / "A.npz", work / f"{tag}.npz", camera)

        if "approx" not in skip:
            for b in [int(x) for x in args.yolo_batches.split(",") if x]:
                def _batch(b=b):
                    sync()
                    return timed(lambda: (new.infer(clip_source(new, clip, camera), args.weights, samples, camera,
                                                    work / f"G_b{b}.npz", device=args.device, model=model, batch=b,
                                                    lane_store="band"), sync()))
                out = run(f"G_batch{b}", _batch)
                if out is not None:
                    _, t = out
                    r[f"time_yolo_batch{b}_s"] = t
                    add(f"yolo_batch{b}", t)
                    if (work / "D.npz").exists():
                        r[f"G_batch{b}_vs_band"] = compare_yolo_approx(work / "D.npz", work / f"G_b{b}.npz", camera)
            for tag, kw in (("G_gpu_letterbox", {"gpu_letterbox": True}), ("G_gpu_decode", {"gpu_decode": True})):
                if tag == "G_gpu_decode" and not cuda:
                    r[tag] = "skipped: identical to the default on the CPU (only differs on a GPU)"
                    continue

                def _approx(tag=tag, kw=kw):
                    return timed(lambda: (new.infer(clip_source(new, clip, camera), args.weights, samples, camera,
                                                    work / f"{tag}.npz", device=args.device, model=model,
                                                    lane_store="band", **kw), sync()))
                out = run(tag, _approx)
                if out is not None:
                    _, t = out
                    r[f"time_{tag}_s"] = t
                    add(tag, t)
                    if (work / "D.npz").exists():
                        r[f"{tag}_vs_band"] = compare_yolo_approx(work / "D.npz", work / f"{tag}.npz", camera)
            if (work / "D.npz").exists() and (work / "G_b16.npz").exists():
                r["tracks_vehicle_batch16"] = run("tracks_vehicle_batch16", lambda: compare_tracks(
                    vehicle_tracks(new, clip, work / "D.npz")[0], vehicle_tracks(new, clip, work / "G_b16.npz")[0]))

        # Tracks from the exact caches: old code on old cache vs new code on new caches.
        if (work / "A.npz").exists():
            ref = run("tracks_ref", lambda: vehicle_tracks(old, clip, work / "A.npz"))
            if ref is not None:
                ref_tracks, ref_lanes = ref
                for tag in ("B", "D"):
                    if not (work / f"{tag}.npz").exists():
                        continue
                    got = run(f"tracks_vehicle_{tag}", lambda tag=tag: vehicle_tracks(new, clip, work / f"{tag}.npz"))
                    if got is not None:
                        tr, ln = got
                        r[f"tracks_vehicle_{tag}"] = compare_tracks(ref_tracks, tr)
                        r[f"lane_curves_{tag}_identical"] = json.dumps(_clean(ref_lanes)) == json.dumps(_clean(ln))

        if name in rf_names:
            rf_dev = args.device
            if rf_model is None:
                rf_model = run("rf_load_model", lambda: new_rf.load_model(None, rf_dev))
            if rf_model is not None:
                def old_rf_pass():
                    src = clip_source(old, clip, camera)
                    frames = new.iter_frames(lambda: old.read_frame(src))
                    old_rf.run_clip(rf_model, frames, work / "A_rfdetr.npz")
                    sync()
                out = run("old_rfdetr_pass", lambda: timed(old_rf_pass))
                if out is not None:
                    _, t = out
                    r["time_old_rfdetr_pass_s"] = t
                    add("old_rfdetr_pass", t)
                out = run("H_single_decode", lambda: timed(lambda: (new.infer(clip_source(new, clip, camera), args.weights, samples, camera,
                                                work / "H.npz", device=args.device, model=model,
                                                rf_job={"model": rf_model, "cache": work / "H_rfdetr.npz", "batch": 1}),
                                      sync())))
                if out is not None:
                    _, t = out
                    r["time_new_single_decode_both_models_s"] = t
                    add("new_single_decode_both", t)
                    if (work / "A.npz").exists() and (work / "H.npz").exists():
                        r["H_single_decode_yolo_vs_old"] = compare_yolo_exact(work / "A.npz", work / "H.npz", camera)
                    if (work / "A_rfdetr.npz").exists() and (work / "H_rfdetr.npz").exists():
                        r["H_single_decode_rf_vs_old"] = compare_rf(work / "A_rfdetr.npz", work / "H_rfdetr.npz", exact=True)
                    if (work / "A.npz").exists() and (work / "A_rfdetr.npz").exists() and (work / "H.npz").exists() and (work / "H_rfdetr.npz").exists():
                        tracks = run("tracks_label_H", lambda: (
                            label_tracks(old, clip, work / "A.npz", work / "A_rfdetr.npz"),
                            label_tracks(new, clip, work / "H.npz", work / "H_rfdetr.npz"),
                        ))
                        if tracks is not None:
                            (v_old, o_old), (v_new, o_new) = tracks
                            r["tracks_label_vehicles_H"] = compare_tracks(v_old, v_new)
                            r["tracks_label_vru_H"] = compare_tracks(o_old, o_new)
                            if (work / "D.npz").exists():
                                band = run("tracks_label_vru_band", lambda: label_tracks(new, clip, work / "D.npz", work / "H_rfdetr.npz"))
                                if band is not None:
                                    _v, o_band = band
                                    r["tracks_label_vru_band"] = compare_tracks(o_old, o_band)
                if name in rf_approx and "rfapprox" not in skip:
                    variants = [("I_rf_batch", {"batch": args.rfdetr_batch}, {}),
                                ("I_rf_export", {"batch": 1}, {"optimize": "export"})]
                    if "compile" not in skip:
                        variants.append(("I_rf_compile", {"batch": 1}, {"optimize": "compile"}))
                    if cuda:
                        variants.append(("I_rf_tf32", {"batch": 1}, {"tf32": True}))
                    o_old_ref = None
                    if (work / "A.npz").exists() and (work / "A_rfdetr.npz").exists():
                        loaded = run("tracks_label_old_for_I", lambda: label_tracks(old, clip, work / "A.npz", work / "A_rfdetr.npz"))
                        if loaded is not None:
                            o_old_ref = loaded[1]
                    for tag, run_kw, load_kw in variants:
                        def _rf_var(tag=tag, run_kw=run_kw, load_kw=load_kw):
                            m = rf_model if not load_kw else new_rf.load_model(None, rf_dev, **load_kw)
                            src = clip_source(new, clip, camera)
                            frames = new.iter_frames(lambda: new.read_frame(src))
                            _, t = timed(lambda: (new_rf.run_clip(m, frames, work / f"{tag}.npz", **run_kw), sync()))
                            return t
                        try:
                            t = run(tag, _rf_var)
                            if t is not None:
                                r[f"time_{tag}_s"] = t
                                add(tag, t)
                                if (work / "A_rfdetr.npz").exists() and (work / f"{tag}.npz").exists():
                                    r[f"{tag}_vs_old"] = compare_rf(work / "A_rfdetr.npz", work / f"{tag}.npz", exact=False)
                                if o_old_ref is not None and (work / "B.npz").exists() and (work / f"{tag}.npz").exists():
                                    o = run(f"tracks_label_vru_{tag}", lambda tag=tag: label_tracks(new, clip, work / "B.npz", work / f"{tag}.npz")[1])
                                    if o is not None:
                                        r[f"tracks_label_vru_{tag}"] = compare_tracks(o_old_ref, o)
                        finally:
                            if load_kw and cuda:
                                import torch as _t
                                _t.backends.cuda.matmul.allow_tf32 = False
                                _t.backends.cudnn.allow_tf32 = False
        save()

    if "server" not in skip:
        try:
            report["server"] = run_server_check(args, clips, report)
        except Exception as error:
            report["server"] = {"error": {"type": type(error).__name__, "message": str(error),
                                          "trace": traceback.format_exc()}, "identical": False}
            print(f"ERROR server: {type(error).__name__}: {error}", flush=True)
    save()
    print(json.dumps(summary(report), indent=1))
    return 0 if summary(report)["all_exact_identical"] else 1


def old_gpu_infer(old, model, clip, camera, samples, cache, device, sync):
    """GPU reference: same as old.infer but the model runs on the device and all
    outputs are copied back as float before the old decode (no prefetch)."""
    import torch

    torch.set_num_threads(4)
    source = clip_source(old, clip, camera)
    boxes_out, scores_out, lanes_out, edges_out = [], [], [], []
    for _index in range(len(samples)):
        image = old.read_frame(source)
        if image is None:
            break
        tensor = new.letterbox(image).to(device)
        with torch.no_grad():
            pred, drive, lanes = model(tensor)
        feats, anchors = pred
        pred = ([f.float().cpu() for f in feats], [a.float().cpu() for a in anchors])
        drive, lanes = drive.float().cpu(), lanes.float().cpu()
        band = (lanes[0, 0, old.PAD_Y : old.PAD_Y + old.CONTENT_H] > 0.5).cpu().numpy().astype(np.uint8)
        import cv2

        mask = cv2.resize(band, (camera.width, camera.height), interpolation=cv2.INTER_NEAREST) > 0
        image_boxes = old.decode_boxes(pred, camera)
        ego_boxes, ego_scores = [], []
        for x1, y1, x2, y2, score in image_boxes:
            point = camera.lift((x1 + x2) / 2, y2)
            if point is None:
                continue
            ego_boxes.append([x1, y1, x2, y2, point[0], point[1], score])
            ego_scores.append(score)
        boxes_out.append(np.asarray(ego_boxes, dtype=np.float32).reshape(-1, 7))
        scores_out.append(np.asarray(ego_scores, dtype=np.float32))
        lanes_out.append(old.lane_polylines(mask, camera))
        edges_out.append([])
    np.savez_compressed(cache, boxes=np.array(boxes_out, dtype=object), scores=np.array(scores_out, dtype=object),
                        lanes=np.array(lanes_out, dtype=object), edges=np.array(edges_out, dtype=object),
                        lane_space=np.array("image"))


def run_server_check(args, clips, report):
    """Item 1: the persistent server, all clips as spool jobs (raw .npy frames when available)."""
    import yolopv2_server

    spool = args.work / "spool"
    shutil.rmtree(spool, ignore_errors=True)
    (spool / "incoming").mkdir(parents=True)
    for clip in clips:
        handoff = report["clips"][clip["name"]].get("handoff")
        job = {"motion": str(clip["motion"]), "camera": str(clip["camera"]),
               "cache": str(args.work / clip["name"] / "F_server.npz")}
        if handoff:
            job["frames"] = handoff["npy_stack"]
        else:
            job["video"] = str(clip["video"])
            job["repeat"] = int(clip.get("repeat", 1))
        (spool / "incoming" / f"{clip['name']}.json").write_text(json.dumps(job))
    _, t = timed(lambda: yolopv2_server.main(["--spool", str(spool), "--weights", str(args.weights),
                                              "--device", args.device, "--once"]))
    out = {"time_server_all_clips_incl_one_model_load_s": t, "clips": {}}
    for clip in clips:
        camera = new.CylinderCamera.load(clip["camera"])
        out["clips"][clip["name"]] = compare_yolo_exact(args.work / clip["name"] / "A.npz",
                                                        args.work / clip["name"] / "F_server.npz", camera)
    out["failed_jobs"] = sorted(p.name for p in (spool / "failed").glob("*.json"))
    out["identical"] = all(v["identical"] for v in out["clips"].values()) and not out["failed_jobs"]
    return out


def summary(report):
    exact_keys = ("B_default_vs_old", "B0_no_prefetch_vs_old", "B_prefetch_vs_old", "B_fast_nms_vs_old", "S_safe_vs_old",
                  "D_band_vs_old", "E_png_vs_old", "E_npy_dir_vs_old",
                  "E_npy_stack_vs_old", "H_single_decode_yolo_vs_old", "H_single_decode_rf_vs_old")
    track_keys = ("tracks_vehicle_B", "tracks_vehicle_D", "tracks_label_vehicles_H", "tracks_label_vru_H",
                  "tracks_label_vru_band")
    rows, ok = {}, True
    for name, r in report["clips"].items():
        row = {}
        for key in exact_keys + track_keys:
            if key in r:
                row[key] = bool(r[key]["identical"])
                ok &= row[key]
        row["decode_identical"] = r["decode_micro"]["identical"]
        ok &= row["decode_identical"]
        for key in ("lane_curves_B_identical", "lane_curves_D_identical"):
            row[key] = r[key]
            ok &= r[key]
        rows[name] = row
    extras = {}
    for name, r in report["clips"].items():
        row = {k: bool(r[k]["identical"]) for k in ("A2_old_rerun_vs_old", "A_cold_vs_A_warm_model", "B_warm_vs_A_cold",
                                                    "B_cold_first_call_vs_A_cold") if k in r}
        if row:
            extras[name] = row
    errors = {name: {k: v for k, v in r.items() if k.endswith("_error")}
              for name, r in report["clips"].items()}
    errors = {k: v for k, v in errors.items() if v}
    if errors:
        ok = False
    if "server" in report:
        if "error" in report["server"]:
            ok = False
        else:
            ok &= report["server"]["identical"]
    return {"all_exact_identical": bool(ok), "server_identical": report.get("server", {}).get("identical"),
            "errors": errors, "cold_warm_probe": report.get("cold_warm_probe"), "cold_warm_checks": extras,
            "per_clip": rows}


if __name__ == "__main__":
    raise SystemExit(main())
