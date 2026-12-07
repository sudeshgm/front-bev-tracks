# Runtime speedups

Branch `runtime-speedups`, based on `lane-solver-fast` (includes the VRU
smoother). The goal is a faster YOLOPv2 + RF-DETR-L cache step without changing
the precision or recall of the VRU tags built on its outputs.

Exact items are on by default (or opt-in with the same numbers). Approximate
items are off by default and sit behind flags. Proof is
`scripts/regress_speedups.py` (old code from `8ffdcb6` vs the new path, on the
box's KITTI clips) and `scripts/test_speedups.py` (no weights needed).

    python -m pytest scripts/test_speedups.py qdtrack scripts/test_tracks.py -q
    python scripts/regress_speedups.py --clips clips.json --weights yolopv2.pt \
        --work /tmp/regress --out regress.json [--device cuda] [--rfdetr NAME,...]

The candidate gather uses `score[keep].unsqueeze(1)`, not `score[keep, None]`.
torch 2.5.1 (the first Modal T4 run) treats the latter as inserting a dim
before the mask, and raises `IndexError` (`mask [3, H, W]` vs tensor
`[3, 1, H, W]` at index 1). torch 2.15 already computed `unsqueeze(1)`, so
the boxes stay bit-identical. `scripts/regress_speedups.py` applies the same
one-line rewrite when it loads the old `8ffdcb6` decoder, otherwise that
reference path would crash on 2.5.1 too.

This box has no GPU. CPU timings are below; GPU timings need the bundle in
`/workspace/better-yolopv2/gpu-runtime-speedups-bundle` (or a copy of that
folder) run with `bash run_gpu.sh` on a T4/A100.

or-motionlens-2d was not reachable (no such repo under sudeshgm or its orgs).
Items 1, 3, 8 and 9 as they apply to `infer_yolopv2.py`, `run_split.py` and
`rfdetr_server.py` are notes only: see `docs/OR_MOTIONLENS_2D_PATCHES.md`.
Nothing in that file is a line-for-line patch; those files were never seen.

`--yolo-gpu-decode` builds the xy grid (cached per device and shape) and moves
anchors onto `pred.device`. The first T4 run at 47f0fa7 crashed because
`torch.arange` for the grid stayed on the CPU while the heads were on CUDA.
`regress_speedups.py` records a failed variant and continues.

## Flags

Exact:

- `--device cuda` — model on the GPU; heads stay there until a CPU decode; only
  a uint8 lane band is copied back.
- `--no-prefetch` — decode in the main thread (default is a prefetch thread).
- `--no-single-decode` — with `--rfdetr`, read the clip a second time.
- `--lane-store band` — cache the bit-packed lane band; polylines are computed
  when the cache is read (`cache_lanes()`).
- `--legacy-decode` — the old per-box Python NMS loop.
- `--frames frames.npy` or a folder of `.npy` files — raw BGR uint8, no PNG.
- `scripts/yolopv2_server.py` — load once, take spool jobs; `--rfdetr` holds
  both models in one process.

Approximate, off by default:

- `--yolo-batch N` — the TorchScript model accepts batch > 1 (checked: a batch
  of 2 runs and returns the expected shapes).
- `--yolo-gpu-letterbox` — upload uint8, bilinear resize and pad on the device.
  `cv2.resize` uses different weights; pixels can differ by ±1.
- `--yolo-gpu-decode` — sigmoid and the confidence filter on the device. GPU
  and CPU sigmoid differ in the last bit, so this is not bit-identical.
- `--rfdetr-batch N` — `model.predict` with a list of frames.
- `--rfdetr-tf32` — TF32 matmul on Ampere+ (no effect on a T4 or the CPU).
- `--rfdetr-optimize export|compile` — `model.inference()` (rfdetr 1.13) or
  `optimize_for_inference()` if that method exists. 1.13 has `inference()` only.

## Exact items (CPU, this box)

All of the following were bit-identical on the clips in the regression,
including vehicle tracks, lane curves, and (where RF-DETR ran) label-mode
tracks and `world_vru`: default path, no-prefetch, `--lane-store band`, PNG
frames, per-frame `.npy`, a stacked `.npy`, the single-decode both-models
path, and the persistent server (checked in the smoke run and the unit tests;
the full CPU run also covers it once it finishes).

CPU timings, 8-thread box, no GPU. End-to-end `infer()` is not faster here:
the model forward dominates, and prefetch or an extra thread can make a short
clip slightly slower. The useful CPU wins are the ones that remove work the
GPU job should not be doing, or a process start.

From the 30-frame `kitti_city_cyclist_candidate` smoke (and the same numbers
in the longer run, within a second or so):

| Step | Old | New | Note |
|---|---|---|---|
| YOLOPv2 `infer()` | 14.5 s | 15.9–17.4 s | CPU only; model is the cost |
| NMS, per frame | 2.84 ms | 2.44 ms | real clip, few boxes; ~0.4 ms is the loop |
| NMS, 363 dense candidates | 584 ms | 73 ms | synthetic, shows the loop cost |
| of which tensor candidates | — | 1.95 ms | this part is unchanged on purpose |
| `lane_polylines`, per frame | 1.97 ms | 0 on the GPU job if `--lane-store band` | 65 ms to recompute 30 frames on the CPU |
| PNG write + two reads, per frame | 12.5 + 16.7 ms | — | old split handoff |
| raw `.npy` write + one read | — | 0.82 + 0.54 ms | same pixels |
| Process + first YOLOPv2 forward | 2.54 s | 0 on jobs 2..N of the server | `--once` still pays the load once |
| `--rfdetr-optimize` / batch, this CPU | same boxes | same boxes | no numeric drift; no speedup on CPU |

`--yolo-gpu-letterbox` on the CPU already differs: max box coordinate 0.87 px,
max score 0.010, 3602 of 268943 on-pixels in the lane band, no box crossed the
0.4 threshold, and the lane polylines were not identical. Leave it off until a
GPU run says whether that is acceptable.

YOLOPv2 `--yolo-batch 8` and `16` were bit-identical to batch 1 on this CPU
(and produced the same vehicle tracks) but slower (25 s and 29 s vs 16 s).
That is expected without a GPU.

## What a GPU run still has to measure

`run_gpu.sh` in the GPU bundle. In particular:

- Item 3 (heads stay on the GPU; only a uint8 band comes back) vs the old
  “copy every output as float” path. Exact, if the control `A2_old_rerun_vs_old`
  is itself repeatable on that GPU.
- Item 4: batch 8/16/32 and GPU letterbox (and `--yolo-gpu-decode`) — deltas.
- Item 6: RF-DETR list batch and TF32. TF32 is a no-op on a T4 (Turing).
- Item 7: `inference(compile=False)` and `compile=True` (CUDA graph).
- Throughput on `kitti_concat` (510 frames, all 11 clips back to back).
- Whether prefetch and a persistent server hide decode and model-load cost
  once the GPU is the bottleneck.

## Cache format (`--lane-store band`)

The cache is still an `.npz`. Instead of object-array `lanes` it has
`lane_band`: uint8, shape `(N, 360, 80)`, 8 pixels per byte along the width
(`np.packbits`). `cache_lanes(data, camera)` unpacks, resizes with
`INTER_NEAREST` and runs the same `lane_polylines`. `build_frames` and
`build_frames_rfdetr` go through that helper, so a band cache and a polyline
cache produce the same tracks. A cache with `lanes` is read as before.

## Frame 0 and TorchScript call history (T4 finding at 82f0c99)

On the T4, 11 of 12 clips were bit-identical to the old path. On `kitti_city_cyclist_candidate` frame 0 had
different YOLO boxes (scores, edges, lanes and tracks identical). Findings:

- Only the first clip of the run was affected, and only frame 0. The decode/NMS code is verified identical to the
  reference on 24 synthetic seeds and on every other clip.
- The old-vs-old control (`A2_old_rerun_vs_old`) was never recorded: `old_gpu_infer` returns `None` and the guard was
  `is not None`. That was a harness bug and is fixed, so it cannot be used as evidence about the old run.
- Leading explanation (to be confirmed on a GPU, cannot be reproduced on CPU where cold == warm bit for bit):
  the first call of a freshly loaded TorchScript model is the profiling run; later calls run the optimised graph,
  which on CUDA can differ in the last bits. The old reference took the cold call on the first clip, while B/B0/D/H
  ran on the already warm shared model. Production old = one process per split, so every split's frame 0 is cold;
  a persistent server makes frame 0 of every job after the first one warm.
- `regress_speedups.py` now measures this: `cold_warm_probe` (cold vs cold repeat, call 1 vs 2 vs 3, cold vs
  `optimized_execution(False)`), `A_cold_vs_A_warm_model`, `B_warm_vs_A_cold`, `B_cold_first_call_vs_A_cold`, and
  box deltas (`box_delta`) whenever boxes differ.
- Opt-in mitigation, off by default: `infer(..., cold_first_call=True)` / `yolopv2_server.py --match-cold-first-frame`
  run the first forward of each job under `torch.jit.optimized_execution(False)`. Whether that reproduces the cold
  numbers is what `cold_warm_probe.cold_opt_vs_cold_identical` and `B_cold_first_call_vs_A_cold` say on the GPU.
