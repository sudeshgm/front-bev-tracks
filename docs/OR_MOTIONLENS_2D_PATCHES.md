# or-motionlens-2d: speedups 1, 3, 8 and 9 (notes, not a patch)

or-motionlens-2d was not reachable from the box (`gh` as sudeshgm: no such repo
under the account, its orgs or code search). Nothing below is based on its
files: `detect/infer_yolopv2.py`, `_OnGpu`, `run_split.py` and
`rfdetr_server.py` were never seen. What it says about them comes from the
user's description. Everything it calls lives in front-bev-tracks
(`runtime-speedups`) and is tested there. Apply the notes once the repo can be
read, or give the repo to whoever can.

## 1. Persistent YOLOPv2 server
`scripts/yolopv2_server.py` (fbt) loads the TorchScript model once per GPU,
then takes JSON jobs from a spool folder:
`incoming/ -> running/ -> done/ | failed/`. Each job runs `overlay.infer()`, so
the cache is the same as a one-shot run. The regression checks this on 11 clips.
- If `rfdetr_server.py` already has a spool protocol, the quickest route is to
  make `run_split.py` write the same kind of job file for YOLOPv2 and start one
  `yolopv2_server.py --device cuda:N` per GPU next to `rfdetr_server.py`. The job
  keys are listed in the docstring at the top of the file.
- Or use one process for both models (item 8): `yolopv2_server.py --rfdetr`, with
  `"rfdetr_cache"` in the job. RF-DETR then runs on the same decoded frame.
  Turn `rfdetr_server.py` off for those splits.
- Start one worker per GPU and pin each one: `CUDA_VISIBLE_DEVICES=N ... --device cuda`.

## 3. Keep the outputs on the GPU
`_OnGpu` reportedly copies all outputs back as float: three heads plus both
640x640 masks. Change it like this:
```python
pred, drive, lanes = model(tensor)              # all on the GPU
band = overlay.lane_band(lanes, i)              # threshold on the GPU, copies 360x640 uint8 (230 kB)
heads = overlay._heads_to_cpu(pred)             # heads only, .float().cpu() as before
boxes = overlay.decode_boxes(heads, camera)     # CPU decode, bit-identical
# drive: never copied (unused)
```
This is what `overlay.infer(device="cuda")` does. Why the heads still come back
in full: the CPU sigmoid gives bit-different results depending on tensor layout.
On this box, the vectorised and scalar paths disagree in the last bit on 4% of
random inputs, and the GPU sigmoid is different again. Decoding on the GPU, or
decoding only the gathered candidates, would move scores by about 1e-7, so it
is not bit-identical. It sits behind `--yolo-gpu-decode` (approximate, off by
default), and the GPU bundle measures it.

## 8. No PNG round trip
Today: decode -> `cv2.imwrite` PNG -> `cv2.imread` once per model. Either:
- (a) one server holding both models (`yolopv2_server.py --rfdetr`). The split is
  decoded once and nothing goes to disk; or
- (b) `run_split.py` writes one raw stack `np.save("frames.npy", np.stack(frames))`
  (uint8 BGR, N x H x W x 3) and passes `"frames": ".../frames.npy"`. `overlay.open_frames`
  memory-maps it. A directory of per-frame `.npy` files also works.
PNG is lossless, so (a) and (b) give the same pixels and the same caches; the
regression checks this. JPEG would not.

## 9. Prefetch
- Inside a split: `overlay.infer()` decodes the next frames in a thread by default
  (`overlay.Prefetcher`, `--no-prefetch` turns it off). The frames and their order
  are the same.
- Across splits: `yolopv2_server.py` claims the next job while the current one
  runs and starts decoding its first `--prefetch-depth` (64) frames.
- Downloads are the part we can't see. In `run_split.py`, start fetching split
  k+1 in a `concurrent.futures.ThreadPoolExecutor(1)` before handing split k to the
  server, then wait for that future before writing the next job:
```python
with ThreadPoolExecutor(1) as pool:
    nxt = pool.submit(fetch_and_decode, splits[0])
    for k in range(len(splits)):
        frames_path = nxt.result()
        if k + 1 < len(splits):
            nxt = pool.submit(fetch_and_decode, splits[k + 1])
        submit_job(frames_path)          # spool file for the GPU server(s)
```
