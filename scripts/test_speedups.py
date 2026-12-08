"""Tests for the runtime speedups in scripts/overlay.py, rfdetr_objects.py and yolopv2_server.py.

    python -m pytest scripts/test_speedups.py -q

No weights or clips needed: a small TorchScript stand-in with YOLOPv2's output
layout drives infer() and the server. The real-model, real-clip check is
scripts/regress_speedups.py.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import overlay as ov  # noqa: E402
import rfdetr_objects as rf  # noqa: E402

CAMERA = ov.CylinderCamera(371.8, 923.6, 314.1, 221.3, [0.0, 0.0, 1.65], 640, 480)
ANCHORS = [torch.tensor([[10, 13], [16, 30], [33, 23]], dtype=torch.float32).view(1, 3, 1, 1, 2),
           torch.tensor([[30, 61], [62, 45], [59, 119]], dtype=torch.float32).view(1, 3, 1, 1, 2),
           torch.tensor([[116, 90], [156, 198], [373, 326]], dtype=torch.float32).view(1, 3, 1, 1, 2)]


def _pred(seed, dense=0.02, ties=True):
    """Random YOLOPv2-shaped heads with many overlapping candidates and exact score ties."""
    gen = torch.Generator().manual_seed(seed)
    feats = []
    for n in (80, 40, 20):
        f = torch.randn(1, 3, 85, n, n, generator=gen) * 1.5
        f[:, :, 4] -= 4.0
        hot = torch.rand(1, 3, n, n, generator=gen) < dense
        f[:, :, 4][hot] += 8.0
        f[:, :, 5:][hot.unsqueeze(2).expand(-1, -1, 80, -1, -1)] += 1.0
        if ties:
            # Copy whole anchor vectors to neighbouring cells: identical scores, shifted boxes.
            ys, xs = torch.nonzero(hot[0, 0], as_tuple=True)
            for y, x in zip(ys.tolist()[:20], xs.tolist()[:20]):
                if x + 1 < n:
                    f[0, 0, :, y, x + 1] = f[0, 0, :, y, x]
                    f[0, 1, :, y, x] = f[0, 0, :, y, x]
        feats.append(f.view(1, 255, n, n))
    return feats, ANCHORS


@pytest.mark.parametrize("seed", range(24))
def test_decode_identical_to_reference(seed):
    pred = _pred(seed, dense=0.002 + 0.0005 * (seed % 8))
    for conf in (0.4, 0.25):
        assert ov.decode_boxes(pred, CAMERA, conf) == ov.decode_boxes_reference(pred, CAMERA, conf)


def test_decode_types_and_empty():
    pred = _pred(0)
    out = ov.decode_boxes(pred, CAMERA)
    assert out and all(type(v) is float for row in out for v in row)
    empty = ([f * 0 - 30 for f in pred[0]], pred[1])
    assert ov.decode_boxes(empty, CAMERA) == [] == ov.decode_boxes_reference(empty, CAMERA)


def test_candidates_t4_mask_index_shapes():
    """Torch 2.5.1 (the Modal T4 run) raised IndexError in _candidates / the
    original decode_boxes on `score[keep, None]`.

    keep is [3, H, W]. That index is parsed as (mask, newaxis): 2.5.1 inserts
    a dim first, so the mask is checked against a [3, 1, H, W] tensor (80, 40
    and 20 were all in the log). torch 2.15 already treated it as
    score[keep].unsqueeze(1), which is why the same tests passed on the CPU
    box. This test uses those exact shapes and checks that unsqueeze(1) is
    what we use, and that it matches score[keep, None] when that form works.
    """
    for n in (80, 40, 20):
        score = torch.arange(3 * n * n, dtype=torch.float32).reshape(3, n, n)
        keep = torch.zeros(3, n, n, dtype=torch.bool)
        keep[0, 0, 0] = True
        keep[1, n // 2, n // 2] = True
        keep[2, n - 1, n - 1] = True
        got = score[keep].unsqueeze(1)
        assert got.shape == (int(keep.sum()), 1)
        try:
            legacy = score[keep, None]
        except IndexError as error:
            # The T4 / torch 2.5.1 semantics: mask [3,n,n] vs tensor [3,1,n,n].
            message = str(error)
            assert f"[3, {n}, {n}]" in message and f"[3, 1, {n}, {n}]" in message
        else:
            assert torch.equal(legacy, got)
    pred = _pred(0)
    boxes = ov._candidates(pred, 0.4)
    assert boxes is not None and boxes.ndim == 2 and boxes.shape[1] == 5
    assert ov.decode_boxes(pred, CAMERA) == ov.decode_boxes_reference(pred, CAMERA)


def test_candidates_tensors_follow_pred_device(monkeypatch):
    """Every tensor the decode path creates must live on pred.device.

    We have no GPU here, so the check is a mock: torch.arange in _detection_grid
    must be given device= (the T4 crash was a CPU arange plus a CUDA head),
    the returned grid must match scores.device / dtype, and _align must move
    a CPU anchor onto the head device. A Meta-device grid is used so we can
    observe a non-default device without CUDA.
    """
    ov._GRID.clear()
    seen = []
    real_arange = torch.arange

    def arange(*args, **kwargs):
        assert "device" in kwargs, "torch.arange in the decode path must pass device="
        seen.append(torch.device(kwargs["device"]))
        return real_arange(*args, **kwargs)

    monkeypatch.setattr(torch, "arange", arange)
    pred = _pred(0)
    want = pred[0][0].device
    boxes = ov._candidates(pred, 0.4)
    assert boxes is not None and boxes.device == want
    assert seen and all(d == want for d in seen)
    monkeypatch.undo()
    # NMS itself runs on the CPU after a .cpu().numpy() copy; compare with the
    # real arange.
    assert ov.decode_boxes(pred, CAMERA) == ov.decode_boxes_reference(pred, CAMERA)

    # Explicit non-default device on the grid helper (meta needs no allocator).
    ov._GRID.clear()
    meta = torch.device("meta")
    grid = ov._detection_grid(20, 20, meta, torch.float32)
    assert grid.device == meta and grid.shape == (1, 20, 20, 2) and grid.dtype == torch.float32
    cpu = torch.zeros(1, 3, 1, 1, 2)
    aligned = ov._align(cpu, grid)
    assert aligned.device == meta and aligned.dtype == torch.float32


def test_decode_path_static_device_kwargs():
    """torch.arange/zeros/ones/empty/full/tensor in the GPU decode helpers
    must pass device=. _decode_from_candidates is excluded: it runs after a
    .cpu().numpy() copy and is intentionally on the CPU.
    """
    import ast
    import inspect

    src = Path(ov.__file__).read_text()
    tree = ast.parse(src)
    names = {"_candidates", "_detection_grid", "_align", "decode_boxes", "decode_boxes_reference", "_decode"}
    factories = {"arange", "zeros", "ones", "empty", "full", "tensor", "as_tensor"}
    bad = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or node.name not in names:
            continue
        for call in ast.walk(node):
            if not isinstance(call, ast.Call):
                continue
            func = call.func
            name = None
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "torch":
                name = func.attr
            if name not in factories:
                continue
            keys = {kw.arg for kw in call.keywords if kw.arg}
            if "device" not in keys:
                bad.append((node.name, name, getattr(call, "lineno", "?")))
    assert not bad, f"decode-path factory calls missing device=: {bad}"


def test_decode_filtered_box_never_suppresses():
    """A tiny (< 80 px^2) or off-frame top box must not suppress an overlapping one."""
    big = torch.tensor([[100.0, 200.0, 140.0, 240.0, 0.8]])
    tiny = torch.tensor([[100.0, 200.0, 108.0, 209.0, 0.9]])  # 72 px^2
    off = torch.tensor([[-90.0, 100.0, -1.0, 150.0, 0.95]])
    boxes = torch.cat([tiny, off, big])
    out = ov._decode_from_candidates(boxes, CAMERA)
    assert len(out) == 1 and out[0][4] == pytest.approx(0.8)


def test_band_pack_roundtrip_and_cache_lanes(tmp_path):
    rng = np.random.default_rng(1)
    bands = []
    for _ in range(5):
        band = np.zeros((ov.CONTENT_H, ov.MODEL), np.uint8)
        for x0 in rng.integers(20, 600, 6):
            for v in range(150, 360):
                x = int(x0 + (v - 150) * rng.uniform(-0.3, 0.3))
                band[v, max(0, x - 2) : x + 3] = 1
        bands.append(band)
    packed = ov.pack_bands(bands)
    assert packed.dtype == np.uint8 and packed.shape == (5, ov.CONTENT_H, ov.MODEL // 8)
    for i, band in enumerate(bands):
        assert np.array_equal(ov.unpack_band(packed, i), band)
    polylines = [ov.lane_polylines(ov.band_mask(b, CAMERA), CAMERA) for b in bands]
    np.savez_compressed(tmp_path / "band.npz", lane_band=packed)
    np.savez_compressed(tmp_path / "lines.npz", lanes=np.array(polylines, dtype=object))
    with np.load(tmp_path / "band.npz", allow_pickle=True) as a, np.load(tmp_path / "lines.npz", allow_pickle=True) as b:
        la, lb = ov.cache_lanes(a, CAMERA), ov.cache_lanes(b, CAMERA)
    assert any(len(x) for x in la)
    assert len(la) == len(lb)
    for x, y in zip(la, lb):
        assert len(x) == len(y) and all(np.array_equal(p, q) and p.dtype == q.dtype for p, q in zip(x, y))


def _frames_dir(tmp_path, n=7):
    rng = np.random.default_rng(3)
    frames = [rng.integers(0, 256, (480, 640, 3), dtype=np.uint8) for _ in range(n)]
    png, npy = tmp_path / "png", tmp_path / "npy"
    png.mkdir()
    npy.mkdir()
    for i, f in enumerate(frames):
        cv2.imwrite(str(png / f"{i:04d}.png"), f)
        np.save(npy / f"{i:04d}.npy", f)
    np.save(tmp_path / "stack.npy", np.stack(frames))
    return frames, png, npy, tmp_path / "stack.npy"


def test_npy_sources_and_prefetch_same_pixels(tmp_path):
    frames, png, npy, stack = _frames_dir(tmp_path)
    for folder in (png, npy, stack):
        for prefetch in (False, True):
            reader = ov.frame_reader(ov.open_frames(None, folder, CAMERA, 1), prefetch)
            got = list(ov.iter_frames(reader))
            assert len(got) == len(frames)
            assert all(np.array_equal(a, b) and b.dtype == np.uint8 for a, b in zip(frames, got))


def test_prefetch_propagates_errors(tmp_path):
    (tmp_path / "bad.png").write_bytes(b"not a png")
    reader = ov.Prefetcher(ov.open_frames(None, tmp_path, CAMERA, 1))
    with pytest.raises(SystemExit):
        reader()


class _FakeYolo(torch.nn.Module):
    """YOLOPv2 output layout: ((p3, p4, p5), (anchors)), drivable (B,2,640,640), lanes (B,1,640,640)."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.heads = torch.nn.ModuleList([torch.nn.Conv2d(3, 255, s, stride=s) for s in (8, 16, 32)])
        for head in self.heads:
            torch.nn.init.normal_(head.weight, std=0.05)
            with torch.no_grad():
                head.bias.view(3, 85)[:, 4] = -2.0
        for i, a in enumerate(ANCHORS):
            self.register_buffer(f"anchor{i}", a.clone())

    def forward(self, x):
        feats = [head(x) * 3.0 for head in self.heads]
        anchors = [self.anchor0 + 0 * x.mean(), self.anchor1 + 0 * x.mean(), self.anchor2 + 0 * x.mean()]
        gray = x.mean(1, keepdim=True)
        lanes = torch.sigmoid((gray - 0.5) * 12.0)
        drive = torch.cat([1 - lanes, lanes], 1)
        return (feats, anchors), drive, lanes


@pytest.fixture(scope="module")
def fake_weights(tmp_path_factory):
    path = tmp_path_factory.mktemp("w") / "fake_yolopv2.pt"
    traced = torch.jit.trace(_FakeYolo().eval(), torch.rand(1, 3, 640, 640), strict=False, check_trace=False)
    traced.save(str(path))
    return path


def _clip(tmp_path, n=7):
    frames, png, npy, stack = _frames_dir(tmp_path, n)
    motion = tmp_path / "motion.csv"
    motion.write_text("t_s,speed_mps,yaw_rate_rps\n" + "".join(f"{i * 0.1:.4f},8.0,0.0\n" for i in range(n)))
    camera = tmp_path / "camera.json"
    camera.write_text(json.dumps({"fx": 371.8, "fy": 923.6, "cx": 314.1, "cy": 221.3,
                                  "position_m": [0, 0, 1.65], "width": 640, "height": 480}))
    samples, _p, _dt = ov.load_motion(motion)
    return {"png": png, "npy": npy, "stack": stack, "motion": motion, "camera": camera, "samples": samples}


def _cache_equal(a, b):
    with np.load(a, allow_pickle=True) as x, np.load(b, allow_pickle=True) as y:
        for key in ("boxes", "scores", "edges"):
            for p, q in zip(x[key], y[key]):
                assert np.asarray(p).tobytes() == np.asarray(q).tobytes()
        for p, q in zip(ov.cache_lanes(x, CAMERA), ov.cache_lanes(y, CAMERA)):
            assert len(p) == len(q) and all(np.array_equal(r, s) for r, s in zip(p, q))


def test_infer_variants_identical(tmp_path, fake_weights):
    clip = _clip(tmp_path)
    run = lambda name, folder, **kw: ov.infer(ov.open_frames(None, folder, CAMERA, 1), fake_weights, clip["samples"],
                                              CAMERA, tmp_path / name, **kw)
    run("legacy.npz", clip["png"], prefetch=False, legacy_decode=True)
    run("new.npz", clip["png"])
    run("npy.npz", clip["npy"])
    run("stack.npz", clip["stack"])
    run("band.npz", clip["stack"], lane_store="band")
    with np.load(tmp_path / "legacy.npz", allow_pickle=True) as data:
        assert sum(len(b) for b in data["boxes"]) > 0, "fake model gave no boxes; test is vacuous"
        assert sum(len(l) for l in data["lanes"]) > 0
    for name in ("new.npz", "npy.npz", "stack.npz", "band.npz"):
        _cache_equal(tmp_path / "legacy.npz", tmp_path / name)
    with np.load(tmp_path / "band.npz", allow_pickle=True) as data:
        assert "lanes" not in data.files and "lane_band" in data.files


def test_batch_flag_runs(tmp_path, fake_weights):
    clip = _clip(tmp_path)
    for b in (1, 3):
        ov.infer(ov.open_frames(None, clip["stack"], CAMERA, 1), fake_weights, clip["samples"], CAMERA,
                 tmp_path / f"b{b}.npz", batch=b)
    with np.load(tmp_path / "b1.npz", allow_pickle=True) as x, np.load(tmp_path / "b3.npz", allow_pickle=True) as y:
        assert len(x["boxes"]) == len(y["boxes"]) == len(clip["samples"])


def test_gpu_letterbox_close_to_cv2():
    rng = np.random.default_rng(5)
    image = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
    image = cv2.GaussianBlur(image, (7, 7), 3)
    a = ov.letterbox(image)
    b = ov.letterbox_torch([image], "cpu")
    assert a.shape == b.shape
    assert float((a - b).abs().max()) * 255 <= 1.0 + 1e-4


def test_server_matches_infer(tmp_path, fake_weights):
    import yolopv2_server

    clip = _clip(tmp_path)
    ov.infer(ov.open_frames(None, clip["stack"], CAMERA, 1), fake_weights, clip["samples"], CAMERA,
             tmp_path / "direct.npz", legacy_decode=True, prefetch=False)
    spool = tmp_path / "spool"
    (spool / "incoming").mkdir(parents=True)
    for k in range(3):
        job = {"frames": str(clip["stack"] if k != 1 else clip["png"]), "motion": str(clip["motion"]),
               "camera": str(clip["camera"]), "cache": str(tmp_path / f"server{k}.npz")}
        (spool / "incoming" / f"job{k}.json").write_text(json.dumps(job))
    (spool / "incoming" / "broken.json").write_text("{")
    assert yolopv2_server.main(["--spool", str(spool), "--weights", str(fake_weights), "--once"]) == 0
    for k in range(3):
        _cache_equal(tmp_path / "direct.npz", tmp_path / f"server{k}.npz")
    assert sorted(p.name for p in (spool / "done").glob("*.json")) == ["job0.json", "job1.json", "job2.json"]
    assert [p.name for p in (spool / "failed").glob("*.json")] == ["broken.json"]


def test_cold_first_call_only_wraps_first_forward(tmp_path, fake_weights, monkeypatch):
    clip = _clip(tmp_path)
    ov.infer(ov.open_frames(None, clip["stack"], CAMERA, 1), fake_weights, clip["samples"], CAMERA,
             tmp_path / "plain.npz", legacy_decode=True, prefetch=False)
    entered = []
    real = torch.jit.optimized_execution

    def spy(flag):
        entered.append(flag)
        return real(flag)

    monkeypatch.setattr(torch.jit, "optimized_execution", spy)
    ov.infer(ov.open_frames(None, clip["stack"], CAMERA, 1), fake_weights, clip["samples"], CAMERA,
             tmp_path / "cold.npz", cold_first_call=True)
    assert entered == [False]  # once, for frame 0 only
    entered.clear()
    ov.infer(ov.open_frames(None, clip["stack"], CAMERA, 1), fake_weights, clip["samples"], CAMERA,
             tmp_path / "default.npz")
    assert entered == []  # off by default
    for name in ("cold.npz", "default.npz"):
        _cache_equal(tmp_path / "plain.npz", tmp_path / name)


def test_server_match_cold_first_frame_flag(tmp_path, fake_weights):
    import yolopv2_server

    clip = _clip(tmp_path)
    ov.infer(ov.open_frames(None, clip["stack"], CAMERA, 1), fake_weights, clip["samples"], CAMERA,
             tmp_path / "direct.npz", legacy_decode=True, prefetch=False)
    spool = tmp_path / "spool"
    (spool / "incoming").mkdir(parents=True)
    job = {"frames": str(clip["stack"]), "motion": str(clip["motion"]), "camera": str(clip["camera"]),
           "cache": str(tmp_path / "server.npz")}
    (spool / "incoming" / "job.json").write_text(json.dumps(job))
    assert yolopv2_server.main(["--spool", str(spool), "--weights", str(fake_weights), "--once",
                                "--match-cold-first-frame"]) == 0
    _cache_equal(tmp_path / "direct.npz", tmp_path / "server.npz")


def test_regress_reports_box_delta_when_boxes_differ(tmp_path, fake_weights):
    import regress_speedups as rs

    clip = _clip(tmp_path)
    ov.infer(ov.open_frames(None, clip["stack"], CAMERA, 1), fake_weights, clip["samples"], CAMERA, tmp_path / "a.npz")
    with np.load(tmp_path / "a.npz", allow_pickle=True) as data:
        arrays = {k: data[k] for k in data.files}
    assert rs.compare_yolo_exact(tmp_path / "a.npz", tmp_path / "a.npz", CAMERA)["identical"]
    boxes = list(arrays["boxes"])
    frame = next(i for i, b in enumerate(boxes) if len(b))
    boxes[frame] = np.asarray(boxes[frame]).copy()
    boxes[frame][0, 0] += 0.25
    arrays["boxes"] = np.empty(len(boxes), dtype=object)
    for i, b in enumerate(boxes):
        arrays["boxes"][i] = b
    np.savez(tmp_path / "b.npz", **arrays)
    out = rs.compare_yolo_exact(tmp_path / "a.npz", tmp_path / "b.npz", CAMERA)
    assert not out["identical"] and not out["boxes"][0]
    assert out["box_delta"]["frames_differing"] == [frame]
    assert out["scores"][0] and out["edges"][0] and out["lanes"][0]


def test_cold_warm_probe_runs(tmp_path, fake_weights):
    import regress_speedups as rs

    clip = _clip(tmp_path)
    probe = rs.cold_warm_probe(fake_weights, {"frames": str(clip["stack"]), "camera": str(clip["camera"])}, "cpu")
    assert probe["cold_vs_cold_repeat_identical"] and probe["cold_opt_vs_cold_identical"]
    assert probe["call1_vs_call2_max_abs_delta"] == 0.0


class _FakeRF:
    def __init__(self):
        self.calls = []

    def predict(self, images, threshold=0.5):
        self.calls.append(len(images) if isinstance(images, list) else 1)
        one = lambda img: type("Det", (), {"xyxy": np.array([[1, 2, 3, 4]], np.float32) + float(img[0, 0, 0]),
                                           "confidence": np.array([0.9], np.float32),
                                           "data": {"class_name": np.array(["person"])}})()
        return [one(i) for i in images] if isinstance(images, list) else one(images)


def test_rfdetr_run_clip_batching(tmp_path):
    frames = [np.full((8, 8, 3), i, np.uint8) for i in range(5)]
    model = _FakeRF()
    rows1, names1 = rf.run_clip(model, iter(frames), tmp_path / "a.npz")
    assert model.calls == [1] * 5
    model = _FakeRF()
    rows2, names2 = rf.run_clip(model, iter(frames), tmp_path / "b.npz", batch=2)
    assert model.calls == [2, 2, 1]
    assert all(np.array_equal(a, b) for a, b in zip(rows1, rows2)) and [list(n) for n in names1] == [list(n) for n in names2]
    r, n = rf.load_cache(tmp_path / "b.npz")
    assert len(r) == 5 and n[0] == ["person"]


def test_iter_frames_stops_on_none():
    items = iter([np.zeros((2, 2, 3), np.uint8), np.ones((2, 2, 3), np.uint8), None])
    assert len(list(ov.iter_frames(lambda: next(items)))) == 2


# ----------------------------------------------------------------------------------------------
# Every speedup is opt-in: with no flags the behaviour is the pre-speedup path.
OLD_OVERLAY_REF = "8ffdcb6"


def _old_overlay(tmp_path_factory):
    """scripts/overlay.py and rfdetr_objects.py as they were before the runtime speedups (commit 8ffdcb6)."""
    import subprocess

    root = Path(__file__).resolve().parent.parent
    folder = tmp_path_factory.mktemp("old_overlay")
    for name in ("overlay.py", "rfdetr_objects.py"):
        try:
            text = subprocess.run(["git", "-C", str(root), "show", f"{OLD_OVERLAY_REF}:scripts/{name}"],
                                  capture_output=True, check=True).stdout
        except (subprocess.CalledProcessError, FileNotFoundError):
            pytest.skip(f"git object {OLD_OVERLAY_REF} not available")
        (folder / name).write_text(text.decode().replace("score[keep, None]", "score[keep].unsqueeze(1)"))
    sys.path.insert(0, str(root))
    import importlib.util

    spec = importlib.util.spec_from_file_location("old_overlay_for_tests", folder / "overlay.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def old_overlay(tmp_path_factory):
    return _old_overlay(tmp_path_factory)


def test_default_decode_is_the_old_loop(old_overlay):
    import inspect

    for seed in range(6):
        pred = _pred(seed, dense=0.004)
        assert ov.old_decode_boxes(pred, CAMERA) == old_overlay.decode_boxes(pred, CAMERA)
        assert ov.decode_boxes(pred, CAMERA) == old_overlay.decode_boxes(pred, CAMERA)
    src = inspect.getsource(ov.old_decode_boxes)
    assert "for index in order.tolist()" in src and "torchvision" not in src


def test_infer_default_runs_old_decode_and_no_prefetch(tmp_path, fake_weights, monkeypatch):
    clip = _clip(tmp_path)
    calls = {"old": 0, "fast": 0, "prefetch": 0}
    old_fn, fast_fn, pref = ov.old_decode_boxes, ov.decode_boxes, ov.Prefetcher

    def old_spy(*a, **k):
        calls["old"] += 1
        return old_fn(*a, **k)

    def fast_spy(*a, **k):
        calls["fast"] += 1
        return fast_fn(*a, **k)

    class PrefSpy(pref):
        def __init__(self, *a, **k):
            calls["prefetch"] += 1
            super().__init__(*a, **k)

    monkeypatch.setattr(ov, "old_decode_boxes", old_spy)
    monkeypatch.setattr(ov, "decode_boxes", fast_spy)
    monkeypatch.setattr(ov, "Prefetcher", PrefSpy)
    ov.infer(ov.open_frames(None, clip["png"], CAMERA, 1), fake_weights, clip["samples"], CAMERA, tmp_path / "d.npz")
    n = len(clip["samples"])
    assert calls == {"old": n, "fast": 0, "prefetch": 0}
    calls.update(old=0, fast=0, prefetch=0)
    ov.infer(ov.open_frames(None, clip["png"], CAMERA, 1), fake_weights, clip["samples"], CAMERA, tmp_path / "f.npz",
             fast_nms=True)
    assert calls["fast"] == n and calls["old"] == 0 and calls["prefetch"] == 0
    calls.update(old=0, fast=0, prefetch=0)
    ov.infer(ov.open_frames(None, clip["png"], CAMERA, 1), fake_weights, clip["samples"], CAMERA, tmp_path / "p.npz",
             prefetch=True)
    assert calls["prefetch"] == 1 and calls["old"] == n and calls["fast"] == 0


def test_default_infer_cache_is_byte_identical_to_old_overlay(tmp_path, fake_weights, old_overlay):
    clip = _clip(tmp_path)
    old_overlay.infer(old_overlay.open_frames(None, clip["png"], CAMERA, 1), fake_weights, clip["samples"], CAMERA,
                      tmp_path / "old.npz")
    ov.infer(ov.open_frames(None, clip["png"], CAMERA, 1), fake_weights, clip["samples"], CAMERA, tmp_path / "new.npz")
    assert (tmp_path / "old.npz").read_bytes() == (tmp_path / "new.npz").read_bytes()


def _cli(script, args, cwd=None):
    import subprocess

    return subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True, cwd=cwd)


def _old_checkout(tmp_path_factory):
    """front-bev-tracks as it was before the runtime speedups (commit 8ffdcb6), with the torch 2.5.1 unsqueeze fix."""
    import subprocess

    root = Path(__file__).resolve().parent.parent
    folder = tmp_path_factory.mktemp("old_checkout")
    try:
        tar = subprocess.run(["git", "-C", str(root), "archive", OLD_OVERLAY_REF], capture_output=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip(f"git object {OLD_OVERLAY_REF} not available")
    import io
    import tarfile

    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(folder)
    for name in ("overlay.py", "rfdetr_objects.py"):
        f = folder / "scripts" / name
        f.write_text(f.read_text().replace("score[keep, None]", "score[keep].unsqueeze(1)"))
    return folder


@pytest.fixture(scope="module")
def old_checkout(tmp_path_factory):
    return _old_checkout(tmp_path_factory)


def test_cli_default_is_byte_identical_to_old_cli_and_each_flag_alone(tmp_path, fake_weights, old_checkout):
    """overlay.py command line, no flags: cache file bytes == the pre-speedup overlay.py. Each exact flag alone too."""
    clip = _clip(tmp_path)
    root = Path(__file__).resolve().parent.parent
    common = ["--frames", str(clip["png"]), "--motion", str(clip["motion"]), "--camera", str(clip["camera"]),
              "--weights", str(fake_weights)]
    old_cache = tmp_path / "old.npz"
    r = _cli(old_checkout / "scripts" / "overlay.py", common + ["--output", str(tmp_path / "old.mp4"), "--cache", str(old_cache)])
    assert r.returncode == 0, r.stderr[-1500:]
    variants = {
        "default": [],
        "yolo_nms": ["--yolo-nms"],
        "prefetch": ["--prefetch"],
        "band": ["--lane-store", "band"],
        "safe": ["--speedups", "safe"],
        "legacy_decode": ["--legacy-decode"],
    }
    for name, extra in variants.items():
        cache = tmp_path / f"{name}.npz"
        r = _cli(root / "scripts" / "overlay.py",
                 common + ["--output", str(tmp_path / f"{name}.mp4"), "--cache", str(cache)] + extra)
        assert r.returncode == 0, (name, r.stderr[-1500:])
        if name == "band" or name == "safe":
            with np.load(old_cache, allow_pickle=True) as x, np.load(cache, allow_pickle=True) as y:
                assert "lane_band" in y.files and "lanes" not in y.files
                for key in ("boxes", "scores", "edges"):
                    for p_, q_ in zip(x[key], y[key]):
                        assert np.asarray(p_).tobytes() == np.asarray(q_).tobytes()
                for p_, q_ in zip(ov.cache_lanes(x, CAMERA), ov.cache_lanes(y, CAMERA)):
                    assert len(p_) == len(q_) and all(np.array_equal(u, v) for u, v in zip(p_, q_))
        else:
            assert old_cache.read_bytes() == cache.read_bytes(), name


def test_cli_flag_defaults_parse_to_off():
    import argparse

    # Parse the runtime group the way overlay.main builds it: rebuild by running the parser through --help is not enough,
    # so check the source defaults of infer() and the server instead.
    import inspect

    sig = inspect.signature(ov.infer)
    assert sig.parameters["prefetch"].default is False
    assert sig.parameters["fast_nms"].default is False
    assert sig.parameters["lane_store"].default == "polylines"
    assert sig.parameters["batch"].default == 1
    assert sig.parameters["gpu_letterbox"].default is False and sig.parameters["gpu_decode"].default is False
    assert sig.parameters["cold_first_call"].default is False
    src = inspect.getsource(ov.main) if hasattr(ov, "main") else Path(ov.__file__).read_text()
    assert 'speed.add_argument("--speedups", choices=("none", "safe"), default="none"' in src
    assert 'args.single_decode or args.speedups == "safe"' in src


def test_server_defaults_no_prefetch_and_old_decode():
    src = (Path(__file__).resolve().parent / "yolopv2_server.py").read_text()
    assert 'parser.add_argument("--prefetch", action="store_true"' in src
    assert "fast_nms=args.yolo_nms or args.speedups == \"safe\"" in src
