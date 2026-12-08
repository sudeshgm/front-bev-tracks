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

## Flags (every speedup is OFF by default)

With no flags, `overlay.py` runs the pre-speedup path: main-thread frame reading, the old per-box Python NMS loop,
lane polylines in the cache, and RF-DETR reading the clip a second time. A test runs the pre-speedup `overlay.py`
(commit 8ffdcb6) and the default path and compares the cache files byte for byte. Each speedup has its own opt-in flag.

| flag | what it does | T4 time saved | results identical to old? |
|---|---|---|---|
| `--yolo-nms` | vectorised NMS (item 2): size/off-frame filters first, `torchvision.ops.nms` in the old order | 12% together with the decode changes ("NMS + decode") | yes, exact |
| `--lane-store band` | cache the bit-packed lane band; polylines are computed when the cache is read (item 5) | 15% together with NMS + decode | yes, exact (same polylines) |
| `--single-decode` | with `--rfdetr`, RF-DETR gets the frame YOLOPv2 got, the clip is read once (item 8) | 6.5% | yes, exact |
| `--prefetch` | decode the next frames in a thread (item 9) | ~1% | yes, exact |
| `--frames x.npy` / folder of `.npy` | raw BGR uint8 frames, no PNG round trip (item 8). Chosen by the input you pass, not a switch | ~10% | yes, if the pixels are the same (PNG is lossless) |
| `scripts/yolopv2_server.py` (own process, spool) | persistent YOLOPv2 (+RF-DETR) worker, model loaded once (item 1) | 62% (measured in or-motionlens-2d) | yes end-to-end, except the TorchScript cold/warm frame-0 effect below, which the old code also has |
| `--device cuda` | model on the GPU; heads are copied back before the decode, lane map thresholded on the device to a uint8 band (item 3) | ~3.5% (outputs on GPU) | yes |
| `--speedups safe` | convenience: switches on `--yolo-nms`, `--lane-store band`, `--single-decode` together | see rows above | yes, exact |
| `--cold-first-call` | frame 0 of a job runs unoptimised (server: `--cold-first-call` / `--match-cold-first-frame`) | not a speedup | did not reproduce the cold frame 0 on the T4 (see below) |
| `--yolo-batch N` | YOLOPv2 frames per forward pass (item 4) | 22% (batch 32) | **no**, approximate |
| `--yolo-gpu-letterbox` | resize and pad on the device (item 4) | not timed | **no**, changes boxes |
| `--yolo-gpu-decode` | sigmoid and conf filter on the device | not timed | **no**, approximate |
| `--rfdetr-batch N` | RF-DETR frames per predict call (item 6) | 13% (batch 8) | **no**, approximate |
| `--rfdetr-tf32` | TF32 matmul on Ampere+ (item 6) | 0% | identical on the T4 (no TF32 units used there) |
| `--rfdetr-optimize export\|compile` | RF-DETR optimised graph (item 7) | 12% (compile) | **no**, approximate |

or-motionlens-2d (internal code, separate patches): YOLO server 62%, npy ~10%, outputs on GPU ~3.5%, prefetch ~1%,
all of those together 64%. RF patched client 37%, plus npy 48%.

Removed: `--no-prefetch`, `--no-single-decode` (the opt-outs of the old default-on behaviour). `--legacy-decode` is still
accepted and selects the old loop, which is now the default anyway.

## Frame 0 and TorchScript call history (T4 finding at 82f0c99)

On the T4, 11 of 12 clips were bit-identical to the old path. On `kitti_city_cyclist_candidate` frame 0 had
different YOLO boxes (scores, edges, lanes and tracks identical). Findings:

- Only the first clip of the run was affected, and only frame 0. The decode/NMS code is verified identical to the
  reference on 24 synthetic seeds and on every other clip.
- The old-vs-old control (`A2_old_rerun_vs_old`) was never recorded: `old_gpu_infer` returns `None` and the guard was
  `is not None`. That was a harness bug and is fixed, so it cannot be used as evidence about the old run.
- T4 rerun at 1d5261d (see the GPU Bot summary): confirmed. The first call of a freshly loaded TorchScript model differs
  from later calls (`cold_warm_probe`: call1 vs call2 differ, max 2.7e-05; cold vs cold repeat identical). The old-vs-old
  control differs from itself at frame 0 on kitti_city_cyclist_candidate. All end-to-end runs match the old code apart from
  frame-0 cold/warm bits. `--cold-first-call` on the shared model did not reproduce the cold reference on the affected clips.

- Leading explanation (confirmed on the T4; cannot be reproduced on CPU where cold == warm bit for bit):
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
