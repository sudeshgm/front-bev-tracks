"""Front camera and bird's-eye overlay for one driving clip.

The clip is not stored in this repo. The caller supplies three files:

- a video whose frames are already the virtual camera image
- a motion CSV with one row per camera frame
- a camera JSON for the CylinderV01 view those frames are in

Run:

    python scripts/overlay.py \
        --video clip.mp4 \
        --motion clip_motion.csv \
        --camera clip_camera.json \
        --weights yolopv2.pt \
        --output overlay.mp4

If the file repeats every camera frame, pass --repeat 2. The motion CSV still
has one row per camera frame, and the output is one frame per row.
"""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qdtrack.tracks import fit_lane_curves, integrate_ego, track_objects, world_to_ego, extend_tracks
from qdtrack.tracks import DET_CLASS_NAMES
from qdtrack import vru_motion

MODEL = 640
CONTENT_H = 360
PAD_Y = (MODEL - CONTENT_H) // 2


class CylinderCamera:
    """CylinderV01 virtual view. The image is already unrotated.

    Vehicle axes are x forward, y left, z up. The camera position is in that
    frame. A ground point at (x, y, 0) is moved into the camera by subtracting
    the camera position (the view rotation is identity), then

        u = cx - fx * atan2(y, x)
        v = cy - fy * z / hypot(x, y)

    with no pixel when x <= 0.
    """

    def __init__(self, fx, fy, cx, cy, position, width, height):
        self.fx = float(fx)
        self.fy = float(fy)
        self.cx = float(cx)
        self.cy = float(cy)
        self.position = np.asarray(position, dtype=np.float64)
        self.width = int(width)
        self.height = int(height)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        return cls(
            data["fx"],
            data["fy"],
            data["cx"],
            data["cy"],
            data["position_m"],
            data["width"],
            data["height"],
        )

    def lift(self, u, v):
        """Pixel to the ground point in the vehicle frame. None above the horizon."""
        if v <= self.cy + 1:
            return None
        phi = (self.cx - float(u)) / self.fx
        direction = np.array([np.cos(phi), np.sin(phi), (self.cy - float(v)) / self.fy])
        if direction[2] >= -1e-4:
            return None
        scale = -self.position[2] / direction[2]
        point = self.position + scale * direction
        if not (4.0 < point[0] < 45.0 and abs(point[1]) < 14.0):
            return None
        return point

    def project(self, x, y, z=0.0):
        cam = np.array([x, y, z], dtype=np.float64) - self.position
        if cam[0] <= 0.5:
            return None
        u = self.cx - self.fx * np.arctan2(cam[1], cam[0])
        v = self.cy - self.fy * cam[2] / np.hypot(cam[0], cam[1])
        return float(u), float(v)

    def project_many(self, xy):
        """Ground points (N, 2) in the vehicle frame to pixels. NaN when x <= 0.5."""
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        delta = xy - self.position[:2]
        out = np.full((len(xy), 2), np.nan)
        valid = delta[:, 0] > 0.5
        if not np.any(valid):
            return out
        hyp = np.hypot(delta[:, 0], delta[:, 1])
        out[valid, 0] = self.cx - self.fx * np.arctan2(delta[valid, 1], delta[valid, 0])
        out[valid, 1] = self.cy + self.fy * self.position[2] / np.maximum(hyp[valid], 1e-6)
        return out


def load_motion(path):
    with Path(path).open() as handle:
        rows = list(csv.DictReader(handle))
    samples = [
        {"t": float(row["t_s"]), "speed_mps": float(row["speed_mps"]), "yaw_rate": float(row["yaw_rate_rps"])}
        for row in rows
    ]
    if len(samples) < 2:
        raise SystemExit("the motion file needs at least two rows")
    steps = np.diff([sample["t"] for sample in samples])
    if np.any(steps <= 0):
        raise SystemExit("t_s must increase")
    return samples, integrate_ego(samples), float(np.median(steps))


_GRID = {}


def _detection_grid(ny, nx, device, dtype):
    """(1, ny, nx, 2) xy grid on device, cached per (device, shape, dtype).

    Built where the detection heads live. A CPU arange plus a CUDA head
    (``--yolo-gpu-decode``) raises "cuda:0 and cpu" on the centre add.
    Integer cell indices 0..nx-1 are exact in float32, so this matches the
    old int64 arange then .float() grid bit for bit.
    """
    key = (int(ny), int(nx), torch.device(device), dtype)
    grid = _GRID.get(key)
    if grid is None:
        gy, gx = torch.meshgrid(
            torch.arange(ny, device=device, dtype=dtype),
            torch.arange(nx, device=device, dtype=dtype),
            indexing="ij",
        )
        grid = torch.stack((gx, gy), -1).view(1, ny, nx, 2)
        _GRID[key] = grid
    return grid


def _align(tensor, ref):
    """Same device and dtype as ref, no copy when already there."""
    return tensor.to(device=ref.device, dtype=ref.dtype)


def _candidates(pred, conf):
    """Boxes above conf, in model pixels, [x1, y1, x2, y2, score] per row (float32).

    The same tensor arithmetic as the original decode_boxes, so every value is
    bit for bit what that path computed (CPU sigmoid results depend on tensor
    layout, so this part is left as-is). The gathered score column uses
    score[keep].unsqueeze(1), not score[keep, None]: torch 2.5.1 treats the
    latter as inserting a dim before the mask (mask [3, H, W] vs tensor
    [3, 1, H, W] at index 1). torch 2.15 already computed unsqueeze(1).
    Values are identical; only the index is written in a shape-agnostic way.
    """
    feats, anchors = pred
    strides = [8, 16, 32]
    candidates = []
    for index, feat in enumerate(feats):
        _, _, ny, nx = feat.shape
        scores = feat.view(1, 3, 85, ny, nx).permute(0, 1, 3, 4, 2).sigmoid()[0]
        anchor = _align(anchors[index], scores).view(3, 1, 1, 2)
        grid = _detection_grid(ny, nx, scores.device, scores.dtype)
        center = (scores[..., 0:2] * 2 - 0.5 + grid) * strides[index]
        size = (scores[..., 2:4] * 2) ** 2 * anchor
        score, _kind = scores[..., 5:].max(-1)
        score = score * scores[..., 4]
        keep = score > conf
        if keep.any():
            candidates.append(
                torch.cat(
                    [center[keep] - size[keep] / 2, center[keep] + size[keep] / 2, score[keep].unsqueeze(1)],
                    1,
                )
            )
    if not candidates:
        return None
    return torch.cat(candidates).detach()


def decode_boxes(pred, camera, conf=0.4):
    """Vehicle boxes in camera pixels, [(x1, y1, x2, y2, score)], highest score first.

    Same result as decode_boxes_reference, element for element: the size filter
    (< 80 px^2) and the out-of-frame filter run before NMS, which is equivalent
    because a filtered box never became "kept" in the old loop and so never
    suppressed another. NMS is torchvision.ops.nms on the survivors in float64
    (exactly the Python-float IoU of _iou, same strict "> 0.45"), fed with rank
    scores so the visiting order is exactly the old argsort order, ties included.
    """
    return _decode_from_candidates(_candidates(pred, conf), camera)


def old_decode_boxes(pred, camera, conf=0.4):
    """decode_boxes as it was before the speedups (per-box Python NMS loop, score[keep].unsqueeze(1)).

    The default decode of overlay.py. Kept verbatim apart from the unsqueeze (same values; score[keep, None]
    raises IndexError on torch 2.5.1) so that the default path is the pre-speedup path.
    """
    feats, anchors = pred
    strides = [8, 16, 32]
    candidates = []
    for index, feat in enumerate(feats):
        _, _, ny, nx = feat.shape
        scores = feat.view(1, 3, 85, ny, nx).permute(0, 1, 3, 4, 2).sigmoid()[0]
        anchor = anchors[index].view(3, 1, 1, 2)
        gy, gx = torch.meshgrid(torch.arange(ny), torch.arange(nx), indexing="ij")
        grid = torch.stack((gx, gy), -1).float().view(1, ny, nx, 2)
        center = (scores[..., 0:2] * 2 - 0.5 + grid) * strides[index]
        size = (scores[..., 2:4] * 2) ** 2 * anchor
        score, _kind = scores[..., 5:].max(-1)
        score = score * scores[..., 4]
        keep = score > conf
        if keep.any():
            candidates.append(
                torch.cat(
                    [center[keep] - size[keep] / 2, center[keep] + size[keep] / 2, score[keep].unsqueeze(1)],
                    1,
                )
            )
    if not candidates:
        return []
    boxes = torch.cat(candidates).detach()
    order = boxes[:, 4].argsort(descending=True)
    kept = []
    drawn = []
    for index in order.tolist():
        box = boxes[index]
        if any(_iou(box, boxes[other]) > 0.45 for other in kept):
            continue
        x1, y1, x2, y2, score = box.tolist()
        if (x2 - x1) * (y2 - y1) < 80:
            continue
        p1 = (x1 / MODEL * camera.width, (y1 - PAD_Y) / CONTENT_H * camera.height)
        p2 = (x2 / MODEL * camera.width, (y2 - PAD_Y) / CONTENT_H * camera.height)
        if p2[0] < 0 or p1[0] > camera.width or p2[1] < 0 or p1[1] > camera.height:
            continue
        kept.append(index)
        drawn.append((p1[0], p1[1], p2[0], p2[1], score))
    return drawn


def decode_boxes_reference(pred, camera, conf=0.4):
    """The original per-box Python NMS loop. Kept for the regression check.

    Candidates come from _candidates (same arithmetic, including the device
    of the heads), then the old visiting-order loop.
    """
    boxes = _candidates(pred, conf)
    if boxes is None:
        return []
    order = boxes[:, 4].argsort(descending=True)
    kept = []
    drawn = []
    for index in order.tolist():
        box = boxes[index]
        if any(_iou(box, boxes[other]) > 0.45 for other in kept):
            continue
        x1, y1, x2, y2, score = box.tolist()
        if (x2 - x1) * (y2 - y1) < 80:
            continue
        p1 = (x1 / MODEL * camera.width, (y1 - PAD_Y) / CONTENT_H * camera.height)
        p2 = (x2 / MODEL * camera.width, (y2 - PAD_Y) / CONTENT_H * camera.height)
        if p2[0] < 0 or p1[0] > camera.width or p2[1] < 0 or p1[1] > camera.height:
            continue
        kept.append(index)
        drawn.append((p1[0], p1[1], p2[0], p2[1], score))
    return drawn


def _iou(a, b):
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1]))
    area += (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1]))
    area -= inter
    return inter / area if area > 0 else 0.0


def lane_polylines(mask, camera):
    """Centre of each lane-mask run, linked down the image. Pixels, not metres."""
    if mask is None:
        return []
    row_index = range(int(camera.cy) + 6, camera.height - 8, 3)
    rows = []
    for v in row_index:
        cols = np.flatnonzero(mask[v])
        if len(cols) == 0:
            rows.append([])
            continue
        splits = np.where(np.diff(cols) > 6)[0] + 1
        points = []
        for run in np.split(cols, splits):
            if not (2 <= len(run) <= 40):
                continue
            points.append((float(run.mean()), float(v)))
        rows.append(points)
    used = [set() for _ in rows]
    lines = []
    for r, points in enumerate(rows):
        for i, point in enumerate(points):
            if i in used[r]:
                continue
            chain = [point]
            used[r].add(i)
            prev = point
            misses = 0
            for n in range(r + 1, min(r + 120, len(rows))):
                if not rows[n]:
                    misses += 1
                    if misses > 2:
                        break
                    continue
                misses = 0
                best, best_d = None, 48.0
                for j, cand in enumerate(rows[n]):
                    if j in used[n]:
                        continue
                    dist = abs(cand[0] - prev[0])
                    if dist < best_d:
                        best, best_d = j, dist
                if best is None:
                    break
                used[n].add(best)
                prev = rows[n][best]
                chain.append(prev)
            chain = np.asarray(chain, dtype=np.float64)
            if len(chain) >= 6 and np.linalg.norm(np.diff(chain, axis=0), axis=1).sum() >= 30.0:
                lines.append(chain[::2])
    return lines


def ground_contact(camera, x1, y1, x2, y2):
    """Ground point under a box. A box cut off by the frame uses the last visible row."""
    v = min(float(y2), camera.height - 2.0)
    return camera.lift((float(x1) + float(x2)) / 2.0, v)


def kept_boxes(rows):
    """Drop a box whose centre lies inside a larger one. It is the same car seen twice."""
    ordered = sorted(rows, key=lambda row: -((row[2] - row[0]) * (row[3] - row[1])))
    kept = []
    for row in ordered:
        cx = (row[0] + row[2]) / 2.0
        cy = (row[1] + row[3]) / 2.0
        if any(other[0] <= cx <= other[2] and other[1] <= cy <= other[3] for other in kept):
            continue
        kept.append(row)
    return kept


def kalman_positions(track, poses, frame_dt):
    """Constant-velocity Kalman, run both ways.

    The box bottom is a noisy range, not a speed. The filter keeps the speed
    the positions support.
    """
    measurements = []
    headings = []
    steps = []
    previous = None
    for sample in track["samples"]:
        index = int(sample["token"])
        measurements.append(sample["world"])
        headings.append(poses[index]["yaw"])
        steps.append(frame_dt if previous is None else max(index - previous, 1) * frame_dt)
        previous = index
    measurements = np.asarray(measurements, dtype=np.float64)
    count = len(measurements)
    span = min(8, count - 1)
    velocity = (measurements[span] - measurements[0]) / max(sum(steps[1 : span + 1]), 1e-3)
    state = np.array([measurements[0, 0], measurements[0, 1], velocity[0], velocity[1]])
    covariance = np.diag([4.0, 4.0, 9.0, 9.0])
    identity = np.eye(4)
    states = np.zeros((count, 4))
    covariances = []
    motions = []
    noises = []
    sigma_a = 3.0
    for index in range(count):
        dt = steps[index]
        motion = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]])
        noise = sigma_a ** 2 * np.array(
            [
                [dt ** 4 / 4, 0, dt ** 3 / 2, 0],
                [0, dt ** 4 / 4, 0, dt ** 3 / 2],
                [dt ** 3 / 2, 0, dt ** 2, 0],
                [0, dt ** 3 / 2, 0, dt ** 2],
            ]
        )
        state = motion @ state
        covariance = motion @ covariance @ motion.T + noise
        cosine, sine = np.cos(headings[index]), np.sin(headings[index])
        # Far away the range is a rough guess, so the filter leans on its
        # speed. Up close the detection is the better measurement, and an
        # approaching car must be allowed to arrive instead of being left
        # several metres short.
        distance = abs(float(track["samples"][index]["box"][0])) if track["samples"][index].get("box") else 20.0
        sigma_along = min(6.0, max(1.0, distance * distance * 5.0 / 590.0))
        axes = np.array(
            [[cosine * sigma_along, -sine * 0.5], [sine * sigma_along, cosine * 0.5]]
        )
        measure = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        innovation = measurements[index] - measure @ state
        gain_scale = measure @ covariance @ measure.T + axes @ axes.T
        gain = covariance @ measure.T @ np.linalg.inv(gain_scale)
        state = state + gain @ innovation
        covariance = (identity - gain @ measure) @ covariance
        states[index] = state
        covariances.append(covariance.copy())
        motions.append(motion)
        noises.append(noise)
    for index in range(count - 2, -1, -1):
        motion = motions[index + 1]
        predicted = motion @ covariances[index] @ motion.T + noises[index + 1]
        carry = covariances[index] @ motion.T @ np.linalg.inv(predicted)
        states[index] = states[index] + carry @ (states[index + 1] - motion @ states[index])
        covariances[index] = covariances[index] + carry @ (covariances[index + 1] - predicted) @ carry.T
    return states[:, :2]


def smooth_world(tracks, poses, frame_dt):
    """Hold a car that is still. Do not decide that from how fast the range closes.

    The bottom of the box is the rear bumper from behind and a side corner
    once the car is abreast. If that sideways motion follows the viewing angle
    and the car has not moved along the road, keep the head-on position.
    A car whose fitted world speed is about zero is held the same way. An
    oncoming car closes faster than the ego vehicle drives, but the measured
    range is compressed, so a range test would freeze it. Its world speed is
    not zero, and that is what is kept.
    """
    for track in tracks:
        predicted = [sample for sample in track["samples"] if sample.get("predicted")]
        track["samples"] = [sample for sample in track["samples"] if not sample.get("predicted")]
        worlds = np.array([sample["world"] for sample in track["samples"]], dtype=np.float64)
        if len(worlds) < 3:
            track["samples"].extend(predicted)
            continue
        bearings = np.array(
            [abs(np.arctan2(sample["box"][1], max(sample["box"][0], 0.1))) for sample in track["samples"]]
        )
        order = np.argsort(bearings)[: max(3, len(bearings) // 5)]
        reference = np.median(worlds[order], axis=0)
        offset = worlds - reference
        yaw = float(np.mean([poses[int(track["samples"][i]["token"])]["yaw"] for i in order]))
        along = offset[:, 0] * np.cos(yaw) + offset[:, 1] * np.sin(yaw)
        lateral = -offset[:, 0] * np.sin(yaw) + offset[:, 1] * np.cos(yaw)
        correlation = 0.0 if lateral.std() < 1e-6 else float(np.corrcoef(bearings, lateral)[0, 1])
        passing = len(worlds) >= 8 and abs(correlation) > 0.8 and lateral.std() > 0.8 and along.std() < 8.0
        path = kalman_positions(track, poses, frame_dt)
        speed = 0.0
        if len(path) >= 2:
            step = np.linalg.norm(np.diff(path, axis=0), axis=1)
            elapsed = []
            for left, right in zip(track["samples"], track["samples"][1:]):
                elapsed.append(max(int(right["token"]) - int(left["token"]), 1) * frame_dt)
            speed = float(np.median(step / np.maximum(elapsed, 1e-3)))
        if passing:
            path = np.repeat(reference.reshape(1, 2), len(worlds), axis=0)
        elif speed < 0.8:
            path = np.repeat(np.median(path, axis=0).reshape(1, 2), len(worlds), axis=0)
        for sample, point in zip(track["samples"], path):
            sample["world"] = [float(point[0]), float(point[1])]
        track["samples"].extend(predicted)


VRU_SMOOTHER = "kalman"  # set from --vru-smoother


def apply_vru_smoother(tracks, frames, poses, frame_dt):
    """Pedestrian and cyclist tracks: replace the vehicle smoothing.

    smooth_world is tuned for cars and turns a standing person's range jitter
    into metres per second of walking (see qdtrack/vru_motion.py). Every VRU
    track gains track["vru_motion"] (speed, stationary, displacement, noise)
    and per-sample world_raw / world_vru / vel_vru. With --vru-smoother kalman
    (default) its "world" becomes the VRU-smoothed position and its predicted
    tail is rebuilt from that; with legacy, "world" keeps smooth_world's output.
    Vehicle tracks (and rf_only vehicles) are not touched.
    """
    vru = [track for track in tracks if vru_motion.is_vru(track.get("kind"))]
    if not vru:
        return
    replace = VRU_SMOOTHER == "kalman"
    vru_motion.annotate_vru_tracks(vru, poses, frame_dt, replace_world=replace)
    if replace:
        extend_tracks(vru, frames, horizon=2.0)


def open_frames(video, frames, camera, repeat):
    """BGR frames in motion-row order, either from a video or from image files.

    Image files must already be colour. Sorting is by filename. This skips a
    video encode, which would quantise the colour and leave the file untagged.
    """
    if frames is not None and Path(frames).is_file() and Path(frames).suffix.lower() == ".npy":
        # One (N, H, W, 3) uint8 BGR array: raw pixels, no PNG encode/decode.
        stack = np.load(frames, mmap_mode="r")
        return {"stack": stack, "index": 0, "camera": camera, "repeat": 1}
    if frames is not None:
        paths = sorted(
            path
            for path in Path(frames).iterdir()
            if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".npy"}
        )
        if not paths:
            raise SystemExit(f"no images in {frames}")
        return {"paths": paths, "index": 0, "camera": camera, "repeat": 1}
    if video is None:
        raise SystemExit("pass --video or --frames")
    return {"capture": cv2.VideoCapture(str(video)), "camera": camera, "repeat": repeat}


def load_twinlite(code, weights, config):
    """Lane lines and drivable area. The vehicle boxes stay with the other model."""
    import sys
    import types

    root = str(Path(code))
    if root not in sys.path:
        sys.path.insert(0, root)
    if "matplotlib" not in sys.modules:
        stub = types.ModuleType("matplotlib")
        stub.pyplot = types.ModuleType("matplotlib.pyplot")
        sys.modules["matplotlib"] = stub
        sys.modules["matplotlib.pyplot"] = stub.pyplot
    from model.model import TwinLiteNetPlus

    network = TwinLiteNetPlus(types.SimpleNamespace(config=config))
    state = torch.load(str(weights), map_location="cpu")
    network.load_state_dict(state)
    network.eval()
    return network


def twinlite_masks(network, image):
    """Return the lane mask and the drivable-area mask at the image size."""
    height, width = image.shape[:2]
    scale = min(640 / height, 640 / width)
    resized = (int(round(width * scale)), int(round(height * scale)))
    pad_w = float(np.mod(640 - resized[0], 32)) / 2
    pad_h = float(np.mod(640 - resized[1], 32)) / 2
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    canvas = cv2.resize(image, resized)
    canvas = cv2.copyMakeBorder(canvas, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    tensor = (
        torch.from_numpy(np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)))
        .float()
        .div(255.0)
        .unsqueeze(0)
    )
    with torch.no_grad():
        drivable, lanes = network(tensor)
    bottom_end = drivable.shape[2] - bottom if bottom else drivable.shape[2]
    right_end = drivable.shape[3] - right if right else drivable.shape[3]
    drivable = drivable[:, :, top:bottom_end, left:right_end]
    lanes = lanes[:, :, top:bottom_end, left:right_end]
    drivable = torch.nn.functional.interpolate(drivable, size=(height, width), mode="bilinear", align_corners=False)
    lanes = torch.nn.functional.interpolate(lanes, size=(height, width), mode="bilinear", align_corners=False)
    return lanes.argmax(1)[0].cpu().numpy() == 1, drivable.argmax(1)[0].cpu().numpy() == 1


def rim_lines(mask, camera):
    """Left and right boundary of the drivable area, lifted onto the ground."""
    left, right = [], []
    lines = []

    def flush():
        nonlocal left, right
        for chain in (left, right):
            chain_np = np.asarray(chain)
            if len(chain_np) >= 6 and np.linalg.norm(np.diff(chain_np, axis=0), axis=1).sum() >= 4.0:
                lines.append(chain_np[::2])
        left, right = [], []

    previous = None
    for row in range(int(camera.cy) + 6, camera.height - 8, 3):
        cols = np.flatnonzero(mask[row])
        if len(cols) < 10 or (previous is not None and row - previous > 6):
            flush()
            previous = None
            continue
        if cols[0] > 2:
            point = camera.lift(float(cols[0]), float(row))
            if point is not None:
                left.append(point[:2])
        if cols[-1] < camera.width - 3:
            point = camera.lift(float(cols[-1]), float(row))
            if point is not None:
                right.append(point[:2])
        previous = row
    flush()
    return lines


def read_frame(source):
    camera = source["camera"]
    if "stack" in source:
        if source["index"] >= len(source["stack"]):
            return None
        image = np.array(source["stack"][source["index"]])
        source["index"] += 1
    elif "paths" in source:
        if source["index"] >= len(source["paths"]):
            return None
        path = source["paths"][source["index"]]
        if path.suffix.lower() == ".npy":
            image = np.load(path)  # raw BGR uint8 (H, W, 3), same pixels as the PNG it replaces
        else:
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        source["index"] += 1
        if image is None:
            raise SystemExit(f"could not read {source['paths'][source['index'] - 1]}")
    else:
        ok, image = source["capture"].read()
        if not ok:
            return None
        for _ in range(source["repeat"] - 1):
            source["capture"].read()
    if image.shape[1] != camera.width or image.shape[0] != camera.height:
        image = cv2.resize(image, (camera.width, camera.height))
    return image


class Prefetcher:
    """Reads (decodes) the next frames in a thread while the models run.

    Same frames, same order as read_frame(source); only the waiting overlaps.
    The source is used by this thread alone until the reader is exhausted.
    """

    def __init__(self, source, depth=8):
        self.source = source
        import queue
        import threading

        self._queue = queue.Queue(maxsize=max(1, int(depth)))
        self._error = None
        self._thread = threading.Thread(target=self._run, args=(source,), daemon=True)
        self._thread.start()

    def _run(self, source):
        try:
            while True:
                image = read_frame(source)
                self._queue.put(image)
                if image is None:
                    return
        except BaseException as error:  # handed to the consumer
            self._error = error
            self._queue.put(None)

    def __call__(self):
        image = self._queue.get()
        if image is None and self._error is not None:
            raise self._error
        return image


def iter_frames(reader):
    """Frames from a frame_reader() until it returns None.

    (iter(reader, None) does not work: it compares each frame array with None.)
    """
    while True:
        image = reader()
        if image is None:
            return
        yield image


def frame_reader(source, prefetch=False):
    """A callable returning the next BGR frame or None, optionally prefetching."""
    if prefetch:
        return Prefetcher(source)
    return lambda: read_frame(source)


def letterbox(image):
    """BGR camera frame -> 1x3x640x640 RGB float tensor (CPU, cv2.resize)."""
    content = cv2.resize(image, (MODEL, CONTENT_H))
    canvas = np.full((MODEL, MODEL, 3), 114, np.uint8)
    canvas[PAD_Y : PAD_Y + CONTENT_H, :] = content
    return (
        torch.from_numpy(np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)))
        .float()
        .div(255.0)
        .unsqueeze(0)
    )


def letterbox_torch(images, device):
    """--yolo-gpu-letterbox (approximate): upload uint8, resize and pad on the device.

    torch bilinear resize, rounded to uint8 like cv2, but cv2 uses fixed-point
    weights, so pixels can differ by +-1. Measured in scripts/regress_speedups.py.
    """
    batch = torch.from_numpy(np.stack(images)).to(device)  # B,H,W,3 uint8 BGR
    batch = batch.flip(-1).permute(0, 3, 1, 2).float()
    content = torch.nn.functional.interpolate(batch, size=(CONTENT_H, MODEL), mode="bilinear",
                                              align_corners=False, antialias=False)
    content = content.round().clamp(0, 255)
    canvas = torch.full((len(images), 3, MODEL, MODEL), 114.0, device=device)
    canvas[:, :, PAD_Y : PAD_Y + CONTENT_H, :] = content
    return canvas.div(255.0)


def lane_band(lanes, index=0):
    """Lane band (uint8, CONTENT_H x MODEL) of one frame. Thresholded where the
    tensor lives, so on the GPU only this small uint8 array is copied back."""
    return (lanes[index, 0, PAD_Y : PAD_Y + CONTENT_H] > 0.5).cpu().numpy().astype(np.uint8)


def band_mask(band, camera):
    return cv2.resize(band, (camera.width, camera.height), interpolation=cv2.INTER_NEAREST) > 0


def pack_bands(bands):
    """(N, CONTENT_H, MODEL) 0/1 uint8 -> bit-packed uint8 (N, CONTENT_H, MODEL / 8)."""
    if not bands:
        return np.zeros((0, CONTENT_H, MODEL // 8), np.uint8)
    return np.packbits(np.asarray(bands, dtype=np.uint8) > 0, axis=-1)


def unpack_band(packed, index):
    return np.unpackbits(packed[index], axis=-1, count=MODEL).astype(np.uint8)


def cache_lanes(data, camera):
    """Per-frame lane polylines of a YOLOPv2 cache (image pixels).

    Old caches store the polylines ("lanes"). A cache written with
    --lane-store band keeps the bit-packed lane band instead ("lane_band"), and
    the polylines are computed here, on the CPU job: the same lane_polylines on
    the same mask, so the same result.
    """
    if "lanes" in data.files:
        return list(data["lanes"])
    if "lane_band" not in data.files:
        raise SystemExit("cache has neither lanes nor lane_band")
    packed = data["lane_band"]
    return [lane_polylines(band_mask(unpack_band(packed, index), camera), camera) for index in range(len(packed))]


def _split_pred(pred, index, batched):
    if not batched:
        return pred
    feats, anchors = pred
    return [feat[index : index + 1] for feat in feats], anchors


def _heads_to_cpu(pred):
    """Detection heads to the CPU, unchanged values, so the decode is the CPU decode."""
    feats, anchors = pred
    return [feat.float().cpu() for feat in feats], [anchor.float().cpu() for anchor in anchors]


def _decode(pred, camera, gpu_decode):
    if pred[0][0].device.type == "cpu":
        return decode_boxes(pred, camera)
    if not gpu_decode:
        return decode_boxes(_heads_to_cpu(pred), camera)
    # --yolo-gpu-decode (approximate): sigmoid and conf filter on the device,
    # only the candidate rows come back. GPU and CPU sigmoid differ in the last bit.
    return _decode_from_candidates(_candidates(pred, 0.4), camera)


def _decode_from_candidates(boxes, camera):
    """Size and frame filters, then NMS. boxes: _candidates() output or None."""
    if boxes is None:
        return []
    order = boxes[:, 4].argsort(descending=True)
    ordered = boxes[order].cpu().double().numpy()
    x1, y1, x2, y2, score = ordered.T
    ok = ~((x2 - x1) * (y2 - y1) < 80)
    p1x = x1 / MODEL * camera.width
    p1y = (y1 - PAD_Y) / CONTENT_H * camera.height
    p2x = x2 / MODEL * camera.width
    p2y = (y2 - PAD_Y) / CONTENT_H * camera.height
    ok &= ~((p2x < 0) | (p1x > camera.width) | (p2y < 0) | (p1y > camera.height))
    survivors = np.flatnonzero(ok)
    if len(survivors) == 0:
        return []
    import torchvision

    rank = -torch.arange(len(survivors), dtype=torch.float64, device="cpu")
    keep = torchvision.ops.nms(torch.from_numpy(ordered[survivors, :4].copy()), rank, 0.45)
    chosen = np.sort(survivors[keep.numpy()])
    return list(zip(p1x[chosen].tolist(), p1y[chosen].tolist(), p2x[chosen].tolist(), p2y[chosen].tolist(),
                    score[chosen].tolist()))


def load_yolopv2(weights, device="cpu"):
    return torch.jit.load(str(weights), map_location=device).eval()


def infer(source, weights, samples, camera, cache, lane_backend="yolopv2", lane_code=None, lane_weights=None,
          lane_config="large", prior_boxes=None, device="cpu", batch=1, gpu_letterbox=False, gpu_decode=False,
          lane_store="polylines", prefetch=False, rf_job=None, model=None, legacy_decode=False, reader=None,
          cold_first_call=False, fast_nms=False):
    """YOLOPv2 boxes and lanes for every motion row -> cache.

    Every speedup is OFF by default: prefetch=False, fast_nms=False (the old per-box NMS loop),
    lane_store="polylines", batch=1, and no rf_job. Exact when switched on (same numbers as the old path):
    prefetch, fast_nms (--yolo-nms), --lane-store band and the RF-DETR single-decode pass (rf_job).
    batch > 1, gpu_letterbox and gpu_decode are approximate and off by default.
    cold_first_call (off by default, for a model reused across splits): run the
    first forward of this call with torch.jit.optimized_execution(False). A
    TorchScript model's first call in a process is the profiling run; later calls
    run the optimised (possibly fused) graph, which on a GPU can differ in the
    last bits. The old one-process-per-split path always ran frame 0 cold, a
    persistent server runs it warm. Whether this flag reproduces the cold numbers
    is measured on a GPU by scripts/regress_speedups.py (cold_warm_probe).
    rf_job: {"model", "cache", "batch"} runs RF-DETR on the same decoded frame,
    so the clip is read once for both models.
    """
    torch.set_num_threads(4)
    # The lane mask comes from the same forward pass as the boxes. Reusing boxes
    # still has to run that pass, unless a second model is supplying the lanes.
    if model is None and (prior_boxes is None or lane_backend != "twinlite"):
        model = load_yolopv2(weights, device)
    if prior_boxes is not None and lane_backend == "twinlite":
        model = None
    lanes_model = load_twinlite(lane_code, lane_weights, lane_config) if lane_backend == "twinlite" else None
    if lanes_model is not None:
        lane_store = "polylines"
    batch = max(1, int(batch))
    boxes_out, scores_out, lanes_out, edges_out, bands_out = [], [], [], [], []
    rf_rows, rf_names, rf_pending = [], [], []
    rf_mod = _rfdetr() if rf_job is not None else None

    def flush_rf(force=False):
        if rf_job is None:
            return
        size = max(1, int(rf_job.get("batch", 1)))
        while rf_pending and (force or len(rf_pending) >= size):
            chunk, rf_pending[:] = rf_pending[:size], rf_pending[size:]
            for row, name in rf_mod.detect_many(rf_job["model"], chunk):
                if len(rf_rows) % 15 == 0:
                    print("rfdetr", len(rf_rows), len(row), flush=True)
                rf_rows.append(row.astype(np.float32))
                rf_names.append(np.asarray(name, dtype=object))

    def process(images, first):
        preds, lane_maps = [None] * len(images), [None] * len(images)
        if model is not None:
            if gpu_letterbox:
                tensor = letterbox_torch(images, device)
            else:
                tensor = torch.cat([letterbox(image) for image in images]).to(device)
            with torch.no_grad():
                if cold_first_call and first == 0:
                    with torch.jit.optimized_execution(False):
                        pred, _drive, lanes = model(tensor)
                else:
                    pred, _drive, lanes = model(tensor)
            for i in range(len(images)):
                preds[i] = _split_pred(pred, i, len(images) > 1 or batch > 1)
                if lanes_model is None:
                    band = lane_band(lanes, i)
                    if lane_store == "band":
                        bands_out.append(band)
                    else:
                        lane_maps[i] = band_mask(band, camera)
        for i, image in enumerate(images):
            index = first + i
            mask = lane_maps[i]
            if model is not None and prior_boxes is None:
                if gpu_decode:
                    image_boxes = _decode(preds[i], camera, True)
                elif fast_nms:
                    image_boxes = decode_boxes(_heads_to_cpu(preds[i]), camera)
                else:
                    image_boxes = old_decode_boxes(_heads_to_cpu(preds[i]), camera)   # default: the pre-speedup loop
                ego_boxes, ego_scores = [], []
                for x1, y1, x2, y2, score in image_boxes:
                    point = camera.lift((x1 + x2) / 2, y2)
                    if point is None:
                        continue
                    ego_boxes.append([x1, y1, x2, y2, point[0], point[1], score])
                    ego_scores.append(score)
                boxes_out.append(np.asarray(ego_boxes, dtype=np.float32).reshape(-1, 7))
                scores_out.append(np.asarray(ego_scores, dtype=np.float32))
            if prior_boxes is not None:
                boxes_out.append(np.asarray(prior_boxes[index], dtype=np.float32).reshape(-1, 7))
                row = np.asarray(prior_boxes[index], dtype=np.float32).reshape(-1, 7)
                scores_out.append(row[:, 6] if len(row) else np.zeros(0, np.float32))
            if lanes_model is not None:
                mask, drivable = twinlite_masks(lanes_model, image)
                edges = rim_lines(drivable, camera)
            else:
                edges = []
            if lane_store != "band":
                lanes_out.append(lane_polylines(mask, camera))
            edges_out.append(edges)
            if index % 15 == 0:
                lane_count = len(lanes_out[-1]) if lane_store != "band" else "band"
                print(index, len(boxes_out[-1]), lane_count, len(edges), flush=True)

    next_frame = reader or frame_reader(source, prefetch)
    pending, first = [], 0
    for index in range(len(samples)):
        image = next_frame()
        if image is None:
            break
        if rf_job is not None:
            rf_pending.append(image)
            flush_rf()
        pending.append(image)
        if len(pending) >= batch:
            process(pending, first)
            first += len(pending)
            pending = []
    if pending:
        process(pending, first)
    flush_rf(force=True)
    if len(boxes_out) != len(samples):
        raise SystemExit(f"video gave {len(boxes_out)} frames, motion file has {len(samples)}")
    # Same key order as before the speedups (boxes, scores, lanes, edges, lane_space), so the default cache is
    # byte-identical, not only array-identical. --lane-store band puts lane_band where lanes was.
    arrays = dict(boxes=np.array(boxes_out, dtype=object), scores=np.array(scores_out, dtype=object))
    if lane_store == "band":
        arrays["lane_band"] = pack_bands(bands_out)
    else:
        arrays["lanes"] = np.array(lanes_out, dtype=object)
    arrays["edges"] = np.array(edges_out, dtype=object)
    arrays["lane_space"] = np.array("image")
    np.savez_compressed(cache, **arrays)
    print("cached", len(boxes_out), flush=True)
    if rf_job is not None:
        if len(rf_rows) != len(samples):
            raise SystemExit(f"RF-DETR saw {len(rf_rows)} frames, motion file has {len(samples)}")
        rf_mod.save_cache(rf_job["cache"], rf_rows, rf_names)


def _rfdetr():
    """scripts/rfdetr_objects.py, imported only when --rfdetr is set."""
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import rfdetr_objects

    return rfdetr_objects


def build_frames_rfdetr(samples, poses, cache, camera, rf):
    """Objects from RF-DETR, one class per box (see scripts/rfdetr_objects.py).

    In mode "vru" the vehicles stay the YOLOPv2 boxes and RF-DETR adds the
    vulnerable road users and animals; in mode "all" RF-DETR supplies every
    object, with car, truck and bus kept apart. The lanes are YOLOPv2's either way.
    """
    rf_mod = _rfdetr()
    data = np.load(cache, allow_pickle=True)
    lanes = cache_lanes(data, camera)
    packed = []
    for index, (sample, pose) in enumerate(zip(samples, poses)):
        objects = rf_mod.frame_objects(rf["rows"][index], rf["names"][index], rf["threshold"])
        if rf["mode"] == "vru":
            objects = [item for item in objects if item[5] not in rf_mod.VEHICLES]
            objects += [[float(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[6]), "vehicle"]
                        for r in data["boxes"][index]]
        groups = {}
        for item in objects:
            groups.setdefault(rf_mod.TRACKER_NAME[item[5]], []).append(item)
        boxes, scores, labels, kinds, raw = [], [], [], [], []
        for name in sorted(groups):
            for item in kept_boxes(groups[name]):
                point = ground_contact(camera, item[0], item[1], item[2], item[3])
                if point is None:
                    continue
                width, length, height = rf_mod.SIZE[item[5]]
                boxes.append([float(point[0]), float(point[1]), 0.0, width, length, height, 0.0, 0.0, 0.0])
                scores.append(float(item[4]))
                labels.append(DET_CLASS_NAMES.index(name))
                kinds.append(item[5])
                raw.append(item)
        packed.append(
            {
                "token": str(index),
                "t": sample["t"],
                "pose": pose,
                "boxes": np.asarray(boxes, dtype=np.float64).reshape(-1, 9),
                "scores": np.asarray(scores, dtype=np.float64),
                "labels": np.asarray(labels, dtype=np.int64),
                "maps": {
                    "road_line": list(lanes[index]),
                    "road_edge": [],
                },
                "image_boxes": raw,
                "kinds": kinds,
            }
        )
    return packed


def assign_kinds(objects, packed):
    """Each track takes the class most of its detections had (score-weighted)."""
    rf_mod = _rfdetr()
    by_token = {frame["token"]: frame for frame in packed}
    for track in objects:
        votes = []
        for sample in track["samples"]:
            frame = by_token.get(str(sample["token"]))
            if frame is None or sample.get("predicted") or not sample.get("box"):
                continue
            for box, kind, score in zip(frame["boxes"], frame["kinds"], frame["scores"]):
                if abs(round(float(box[0]), 4) - sample["box"][0]) < 1e-3 and abs(round(float(box[1]), 4) - sample["box"][1]) < 1e-3:
                    votes.append((kind, float(score)))
                    break
        track["kind"] = rf_mod.vote_kind(votes) or "vehicle"


LABEL_ID_OFFSET = 100000  # RF-DETR-only tracks in --rfdetr-mode label start here


def track_label_mode(samples, poses, cache, camera, rf, frame_dt):
    """--rfdetr-mode label: classes from RF-DETR, vehicle geometry from YOLOPv2.

    The vehicle frames, tracks, smoothing and tails are the default path, call
    for call, so every vehicle track is identical to a run without --rfdetr.
    Each vehicle track only gains "kind" (car, truck, bus, motorcyclist, ...)
    from the RF-DETR box its detections overlapped most (score-weighted vote),
    and "source": "yolopv2". RF-DETR objects that are not a YOLOPv2 box are
    tracked in a second, separate pass (ids from LABEL_ID_OFFSET, "source":
    "rfdetr"); a car, truck or bus seen only by RF-DETR is marked rf_only so the
    vehicle tags can leave it out.

    Returns (vehicle_tracks, rf_tracks, packed, render_frames). packed is the
    default vehicle frame list (lanes are fitted on it).
    """
    rf_mod = _rfdetr()
    gap = max(8, int(round(1.0 / frame_dt)))
    packed = build_frames(samples, poses, cache, camera)
    vehicles = track_objects(packed, score_min=0.4, max_gap=gap)
    smooth_world(vehicles, poses, frame_dt)
    extend_tracks(vehicles, packed, horizon=2.0)

    extra_frames, render_frames, labels_by_token = [], [], {}
    for index, frame in enumerate(packed):
        objects = rf_mod.frame_objects(rf["rows"][index], rf["names"][index], rf["threshold"])
        yolo = [row for row in frame["image_boxes"]
                if ground_contact(camera, float(row[0]), float(row[1]), float(row[2]), float(row[3])) is not None]
        kinds, _used = rf_mod.match_kinds(yolo, objects)
        labels_by_token[frame["token"]] = list(zip(frame["boxes"], kinds))
        extra = rf_mod.extra_objects(yolo, objects)
        boxes, scores, labels, extra_kinds, raw = [], [], [], [], []
        groups = {}
        for item in extra:
            groups.setdefault(rf_mod.TRACKER_NAME[item[5]], []).append(item)
        for name in sorted(groups):
            for item in kept_boxes(groups[name]):
                point = ground_contact(camera, item[0], item[1], item[2], item[3])
                if point is None:
                    continue
                width, length, height = rf_mod.SIZE[item[5]]
                boxes.append([float(point[0]), float(point[1]), 0.0, width, length, height, 0.0, 0.0, 0.0])
                scores.append(float(item[4]))
                labels.append(DET_CLASS_NAMES.index(name))
                extra_kinds.append(item[5])
                raw.append(item)
        extra_frames.append({
            "token": frame["token"], "t": frame["t"], "pose": frame["pose"],
            "boxes": np.asarray(boxes, dtype=np.float64).reshape(-1, 9),
            "scores": np.asarray(scores, dtype=np.float64),
            "labels": np.asarray(labels, dtype=np.int64),
            "maps": frame["maps"], "image_boxes": raw, "kinds": extra_kinds,
        })
        render_frames.append({"image_boxes": [[float(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), "vehicle"]
                                              for r in yolo] + raw})

    for track in vehicles:
        votes = []
        for sample in track["samples"]:
            if sample.get("predicted") or not sample.get("box"):
                continue
            for box, kind in labels_by_token.get(str(sample["token"]), []):
                if abs(round(float(box[0]), 4) - sample["box"][0]) < 1e-3 and abs(round(float(box[1]), 4) - sample["box"][1]) < 1e-3:
                    if kind is not None:
                        votes.append(kind)
                    break
        track["kind"] = rf_mod.vote_kind(votes) or "vehicle"
        track["source"] = "yolopv2"
        track["rf_only"] = False

    others = track_objects(extra_frames, score_min=min(0.4, rf["threshold"]), max_gap=gap, vru_assoc=True)
    vru_motion.keep_raw_world(others)
    smooth_world(others, poses, frame_dt)
    extend_tracks(others, extra_frames, horizon=2.0)
    assign_kinds(others, extra_frames)
    apply_vru_smoother(others, extra_frames, poses, frame_dt)
    for track in others:
        track["id"] = int(track["id"]) + LABEL_ID_OFFSET
        track["source"] = "rfdetr"
        track["rf_only"] = track["kind"] in rf_mod.VEHICLES
    return vehicles, others, packed, render_frames


def track_colour(track):
    if track.get("kind"):
        return _rfdetr().COLOUR[track["kind"]]
    return colour(track["id"])


def build_frames(samples, poses, cache, camera):
    data = np.load(cache, allow_pickle=True)
    lanes = cache_lanes(data, camera)
    packed = []
    for index, (sample, pose) in enumerate(zip(samples, poses)):
        raw = kept_boxes(data["boxes"][index])
        boxes, scores, labels = [], [], []
        for row in raw:
            point = ground_contact(camera, float(row[0]), float(row[1]), float(row[2]), float(row[3]))
            if point is None:
                continue
            boxes.append([float(point[0]), float(point[1]), 0.0, 1.8, 4.2, 1.5, 0.0, 0.0, 0.0])
            scores.append(float(row[6]))
            labels.append(0)
        packed.append(
            {
                "token": str(index),
                "t": sample["t"],
                "pose": pose,
                "boxes": np.asarray(boxes, dtype=np.float64).reshape(-1, 9),
                "scores": np.asarray(scores, dtype=np.float64),
                "labels": np.asarray(labels, dtype=np.int64),
                "maps": {
                    "road_line": list(lanes[index]),
                    "road_edge": [],
                },
                "image_boxes": raw,
            }
        )
    return packed


def colour(track_id):
    hue = (track_id * 47) % 180
    chip = np.uint8([[[hue, 200, 255]]])
    bgr = cv2.cvtColor(chip, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def draw_bev(objects, lanes, pose, width, height, now, wild=None, camera=None):
    scale = 12.0
    panel = np.full((height, width, 3), 28, np.uint8)
    origin_u = width // 2
    origin_v = int(height * 0.88)

    def screen(point):
        return int(origin_u - point[1] * scale), int(origin_v - point[0] * scale)

    for metre in range(-8, 56, 8):
        y = int(origin_v - metre * scale)
        if 0 <= y < height:
            cv2.line(panel, (0, y), (width, y), (48, 48, 48), 1)
            cv2.putText(panel, f"{metre}", (8, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (140, 140, 140), 1)
    for track in lanes:
        if track["hits"] < 4:
            continue
        local = world_to_ego(np.asarray(track["world"], dtype=np.float64), pose)
        if camera is not None:
            projected = camera.project_many(local)
            visible = (
                np.isfinite(projected[:, 0])
                & (projected[:, 0] > -40)
                & (projected[:, 0] < camera.width + 40)
                & (projected[:, 1] > -40)
                & (projected[:, 1] < camera.height + 40)
            )
        else:
            visible = np.ones(len(local), dtype=bool)
        segments = []
        current = []
        for point, show in zip(local, visible):
            if not show:
                if len(current) >= 2:
                    segments.append(current)
                current = []
                continue
            u, v = screen(point)
            if -40 <= u < width + 40 and -40 <= v < height + 40:
                current.append((u, v))
            else:
                if len(current) >= 2:
                    segments.append(current)
                current = []
        if len(current) >= 2:
            segments.append(current)
        paint = (40, 140, 255) if track.get("name") == "road_edge" else (80, 210, 90)
        for current in segments:
            cv2.polylines(panel, [np.asarray(current, np.int32)], False, paint, 2)
    for track in objects:
        if track["hits"] < 3 or track["name"] not in ("vehicle", "bicycle", "pedestrian"):
            if not (track.get("kind") and track["hits"] >= 3):
                continue
        trail = []
        last_t = None
        history = [sample for sample in track["samples"] if int(sample["token"]) <= now][-40:]
        for sample in history:
            local = world_to_ego(np.asarray(sample["world"], dtype=np.float64).reshape(1, 2), pose)[0]
            trail.append(screen(local))
            last_t = sample["token"]
        if len(trail) >= 2:
            cv2.polylines(panel, [np.asarray(trail, np.int32)], False, track_colour(track), 2)
        if last_t is None or abs(int(last_t) - now) > 2:
            continue
        u, v = trail[-1]
        if 0 <= u < width and 0 <= v < height:
            cv2.circle(panel, (u, v), 9, (0, 0, 0), -1)
            cv2.circle(panel, (u, v), 6, track_colour(track), -1)
            cv2.putText(panel, str(track["id"]), (u + 6, v - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1)
    for det in wild or []:
        centre = det.get("center_ego")
        if not centre:
            continue
        u, v = screen((centre[0], centre[1]))
        if not (-20 <= u < width + 20 and -20 <= v < height + 20):
            continue
        cv2.drawMarker(panel, (int(u), int(v)), (0, 200, 255), cv2.MARKER_DIAMOND, 14, 2)
        cv2.putText(panel, det["name"], (int(u) + 8, int(v) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 255), 1)
    nose = screen((2.2, 0))
    left = screen((-0.6, 0.8))
    right = screen((-0.6, -0.8))
    cv2.fillConvexPoly(panel, np.array([nose, left, right]), (230, 230, 230))
    shown = []
    for track in objects:
        if track.get("kind") and track["hits"] >= 3 and track["kind"] not in shown:
            shown.append(track["kind"])
    if shown:
        _rfdetr().legend(panel, sorted(shown), origin=(width - 120, 20))
    return panel


def render(source, output, samples, poses, objects, lanes, cache, camera, frame_dt, wild_frames=None, packed_rf=None):
    by_token = {}
    kind_of = {track["id"]: track.get("kind") for track in objects}
    for track in objects:
        for sample in track["samples"]:
            by_token.setdefault(sample["token"], []).append((track["id"], sample["box"]))
    width, height = camera.width + 640, camera.height
    writer = subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", f"{1.0 / frame_dt:.6f}", "-i", "-",
            "-an", "-vf", "scale=in_range=full:out_range=tv:in_color_matrix=bt709:out_color_matrix=bt709",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
            "-movflags", "+faststart", str(output),
        ],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    data = np.load(cache, allow_pickle=True)
    for index, pose in enumerate(poses):
        image = read_frame(source)
        if image is None:
            break
        for track in lanes:
            local = world_to_ego(np.asarray(track["world"], dtype=np.float64), pose)
            pixels = camera.project_many(local)
            current = []
            segments = []
            for pixel in pixels:
                if not np.isfinite(pixel[0]):
                    if len(current) >= 2:
                        segments.append(current)
                    current = []
                    continue
                u, v = int(pixel[0]), int(pixel[1])
                if -40 <= u < camera.width + 40 and -40 <= v < camera.height + 40:
                    current.append((u, v))
                else:
                    if len(current) >= 2:
                        segments.append(current)
                    current = []
            if len(current) >= 2:
                segments.append(current)
            for segment in segments:
                cv2.polylines(image, [np.asarray(segment, np.int32)], False, (40, 220, 60), 2)
        matched = by_token.get(str(index), [])
        if packed_rf is not None:
            draw_kind_boxes(image, packed_rf[index], matched, kind_of, camera)
        for row in ([] if packed_rf is not None else kept_boxes(data["boxes"][index])):
            point = ground_contact(camera, float(row[0]), float(row[1]), float(row[2]), float(row[3]))
            if point is None:
                continue
            x1, y1, x2, y2 = [int(v) for v in row[:4]]
            ident = None
            for track_id, box in matched:
                if abs(box[0] - point[0]) < 0.4 and abs(box[1] - point[1]) < 0.4:
                    ident = track_id
                    break
            paint = colour(ident) if ident is not None else (0, 190, 255)
            cv2.rectangle(image, (x1, y1), (x2, y2), paint, 2)
            if ident is not None:
                cv2.putText(image, str(ident), (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, paint, 1)
        wild = [] if wild_frames is None else wild_frames[index]["detections"]
        for det in wild:
            xyxy = det.get("xyxy")
            if not xyxy or len(xyxy) < 4:
                continue
            x1, y1, x2, y2 = [int(v) for v in xyxy[:4]]
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 200, 255), 2)
            label = det["name"]
            centre = det.get("center_ego")
            guess = ground_contact(camera, x1, y1, x2, y2)
            if centre and guess is not None:
                label = f"{label} {centre[0] - guess[0]:+.1f},{centre[1] - guess[1]:+.1f}"
            cv2.putText(image, label, (x1, min(camera.height - 4, y2 + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)
        panel = draw_bev(objects, lanes, pose, 640, camera.height, index, wild, camera)
        writer.stdin.write(np.concatenate([image, panel], axis=1).tobytes())
        if index % 30 == 0:
            print("render", index, flush=True)
    writer.stdin.close()
    code = writer.wait()
    if code != 0:
        raise SystemExit(f"ffmpeg exited {code}")
    print("wrote", output, flush=True)


def draw_kind_boxes(image, frame, matched, kind_of, camera):
    """Front-view boxes in their class colour, labelled with class and track id."""
    rf_mod = _rfdetr()
    for item in frame["image_boxes"]:
        point = ground_contact(camera, item[0], item[1], item[2], item[3])
        if point is None:
            continue
        x1, y1, x2, y2 = [int(v) for v in item[:4]]
        ident = None
        for track_id, box in matched:
            if abs(box[0] - point[0]) < 0.4 and abs(box[1] - point[1]) < 0.4:
                ident = track_id
                break
        kind = kind_of.get(ident) or item[5]
        paint = rf_mod.COLOUR[kind]
        cv2.rectangle(image, (x1, y1), (x2, y2), paint, 2)
        label = kind if ident is None else f"{kind} {ident}"
        cv2.putText(image, label, (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, paint, 1)


def main():
    parser = argparse.ArgumentParser(description="Front view and bird's-eye overlay for one clip.")
    parser.add_argument("--video", type=Path, help="Colour video, one view. Omit if --frames is set.")
    parser.add_argument("--frames", type=Path, help="Directory of colour images (.png/.jpg/.npy), sorted by name, one per "
                        "motion row, or one (N, H, W, 3) uint8 BGR .npy file.")
    parser.add_argument("--motion", required=True, type=Path)
    parser.add_argument("--camera", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path, help="TorchScript YOLOPv2, 1x3x640x640 input")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache", type=Path, help="Detection cache. Reused if it exists.")
    parser.add_argument("--repeat", type=int, default=1, help="Video frames per motion row. Use 2 when each frame is stored twice.")
    parser.add_argument("--lane-backend", choices=("yolopv2", "twinlite"), default="yolopv2")
    parser.add_argument("--lane-code", type=Path, help="TwinLiteNetPlus checkout. Required for --lane-backend twinlite.")
    parser.add_argument("--lane-weights", type=Path, help="TwinLiteNetPlus large.pth.")
    parser.add_argument("--lane-config", default="large", choices=("nano", "small", "medium", "large"))
    parser.add_argument("--reuse-boxes", type=Path, help="Keep the vehicle boxes in this cache and recompute the lanes.")
    parser.add_argument("--wilddet", type=Path, help="JSON from scripts/wilddet_clip.py. Drawn on top of the existing tracks.")
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--rfdetr", action="store_true",
                        help="Optional, off by default. RF-DETR Large (COCO, fp32) supplies the objects with their own classes "
                             "(car, truck, bus, person, cyclist, bicycle, motorcyclist, motorcycle, animals). YOLOPv2 keeps the lanes.")
    parser.add_argument("--rfdetr-mode", choices=("all", "vru", "label"), default="all",
                        help="all: RF-DETR gives every object. vru: YOLOPv2 keeps the vehicles, RF-DETR adds VRUs and animals. "
                             "label: YOLOPv2 vehicle tracks unchanged, each takes its RF-DETR class; RF-DETR adds the rest.")
    parser.add_argument("--rfdetr-threshold", type=float, default=0.5, help="RF-DETR score threshold (cache keeps >= 0.2).")
    parser.add_argument("--rfdetr-cache", type=Path, help="RF-DETR box cache. Default: <cache>_rfdetr.npz. Reused if it exists.")
    parser.add_argument("--rfdetr-resolution", type=int, help="RF-DETR input size; default is the model's own (704).")
    parser.add_argument("--rfdetr-device", default="cpu")
    parser.add_argument("--vru-smoother", choices=("kalman", "legacy"), default="kalman",
                        help="Pedestrian/cyclist tracks under --rfdetr. kalman: VRU smoother (walking <= 2.5 m/s, "
                             "cycling <= 8 m/s, range^2 noise, outlier gate, stationary hold; qdtrack/vru_motion.py). "
                             "legacy: the vehicle smooth_world, as before. Vehicles always keep smooth_world.")
    speed = parser.add_argument_group("runtime (see docs/RUNTIME_SPEEDUPS.md)")
    speed.add_argument("--device", default="cpu", help="YOLOPv2 device. On a GPU the detection heads are copied back to the CPU "
                       "before the decode, and the lane map is thresholded to a uint8 band on the device.")
    speed.add_argument("--speedups", choices=("none", "safe"), default="none",
                       help="safe: switch on the result-identical speedups together (--yolo-nms, --lane-store band, "
                            "--single-decode). Default none: the pre-speedup behaviour.")
    speed.add_argument("--yolo-nms", action="store_true",
                       help="EXACT speedup (item 2): vectorised NMS (filters first, torchvision nms in the old order). "
                            "Default: the old per-box Python NMS loop.")
    speed.add_argument("--prefetch", action="store_true",
                       help="EXACT speedup (item 9): decode the next frames in a thread. Default: main thread.")
    speed.add_argument("--single-decode", action="store_true",
                       help="EXACT speedup (item 8): with --rfdetr, feed RF-DETR the frame YOLOPv2 got, so the clip is read "
                            "once. Default: RF-DETR reads the clip a second time, as before.")
    speed.add_argument("--lane-store", choices=("polylines", "band"), default=None,
                       help="band: the cache keeps the bit-packed YOLOPv2 lane band and the polylines are computed when "
                            "the cache is read (CPU job). Same polylines.")
    speed.add_argument("--legacy-decode", action="store_true", help="The old per-box Python NMS loop (same boxes).")
    speed.add_argument("--cold-first-call", action="store_true",
                       help="Run the first forward unoptimised (torch.jit.optimized_execution(False)). Not a speedup; off by default. "
                            "On the T4 it did not reproduce the cold frame 0 of a fresh process.")
    speed.add_argument("--yolo-batch", type=int, default=1, help="APPROXIMATE. YOLOPv2 frames per forward pass.")
    speed.add_argument("--yolo-gpu-letterbox", action="store_true", help="APPROXIMATE. Resize and pad on the device.")
    speed.add_argument("--yolo-gpu-decode", action="store_true", help="APPROXIMATE. Sigmoid and conf filter on the device.")
    speed.add_argument("--rfdetr-batch", type=int, default=1, help="APPROXIMATE. RF-DETR frames per predict call.")
    speed.add_argument("--rfdetr-tf32", action="store_true", help="APPROXIMATE. TF32 matmul on Ampere+ GPUs.")
    speed.add_argument("--rfdetr-optimize", choices=("off", "export", "compile"), default="off",
                       help="APPROXIMATE. RF-DETR optimised graph (inference()/optimize_for_inference()).")
    args = parser.parse_args()
    if args.lane_store is None:
        args.lane_store = "band" if args.speedups == "safe" else "polylines"
    global VRU_SMOOTHER
    VRU_SMOOTHER = args.vru_smoother
    if args.repeat < 1:
        raise SystemExit("--repeat must be at least 1")
    camera = CylinderCamera.load(args.camera)
    samples, poses, frame_dt = load_motion(args.motion)
    cache = args.cache or args.output.with_suffix(".npz")
    if args.lane_backend == "twinlite" and (args.lane_code is None or args.lane_weights is None):
        raise SystemExit("--lane-backend twinlite needs --lane-code and --lane-weights")
    prior = None
    if args.reuse_boxes is not None:
        prior = np.load(args.reuse_boxes, allow_pickle=True)["boxes"]
        if len(prior) != len(samples):
            raise SystemExit(f"box cache has {len(prior)} frames, motion file has {len(samples)}")
    source = open_frames(args.video, args.frames, camera, args.repeat)
    image_lanes = False
    cached_edges = False
    if cache.exists():
        with np.load(cache, allow_pickle=True) as cached:
            cached_edges = "edges" in cached.files
            if "lane_space" in cached.files:
                image_lanes = str(cached["lane_space"].reshape(-1)[0]) == "image"
    fresh = (
        args.recompute
        or not cache.exists()
        or not image_lanes
        or (args.lane_backend == "twinlite" and not cached_edges)
    )
    rf = None
    rf_mod = _rfdetr() if args.rfdetr else None
    rf_cache = (args.rfdetr_cache or rf_mod.default_cache(cache)) if args.rfdetr else None
    rf_needed = args.rfdetr and (args.recompute or not rf_cache.exists())

    def rf_model():
        return rf_mod.load_model(args.rfdetr_resolution, args.rfdetr_device, tf32=args.rfdetr_tf32,
                                 optimize=args.rfdetr_optimize)

    rf_job = None
    if fresh:
        if rf_needed and (args.single_decode or args.speedups == "safe"):
            rf_job = {"model": rf_model(), "cache": rf_cache, "batch": args.rfdetr_batch}
        infer(
            source, args.weights, samples, camera, cache,
            lane_backend=args.lane_backend, lane_code=args.lane_code, lane_weights=args.lane_weights,
            lane_config=args.lane_config, prior_boxes=prior, device=args.device, batch=args.yolo_batch,
            gpu_letterbox=args.yolo_gpu_letterbox, gpu_decode=args.yolo_gpu_decode, lane_store=args.lane_store,
            prefetch=args.prefetch, rf_job=rf_job, legacy_decode=args.legacy_decode,
            fast_nms=(args.yolo_nms or args.speedups == "safe") and not args.legacy_decode,
            cold_first_call=args.cold_first_call,
        )
        source = open_frames(args.video, args.frames, camera, args.repeat)
    if args.rfdetr:
        if rf_needed and rf_job is None:
            model = rf_model()
            frames = iter_frames(frame_reader(source, args.prefetch))
            rf_mod.run_clip(model, frames, rf_cache, batch=args.rfdetr_batch)
            source = open_frames(args.video, args.frames, camera, args.repeat)
        rows, names = rf_mod.load_cache(rf_cache)
        if len(rows) != len(samples):
            raise SystemExit(f"RF-DETR cache has {len(rows)} frames, motion file has {len(samples)}")
        rf = {"rows": rows, "names": names, "threshold": args.rfdetr_threshold, "mode": args.rfdetr_mode}
    render_rf = None
    if rf is not None and rf["mode"] == "label":
        vehicles, others, packed, render_rf = track_label_mode(samples, poses, cache, camera, rf, frame_dt)
        objects = vehicles + others
        kinds = {}
        for track in objects:
            if track["hits"] >= 3:
                key = track["kind"] + (" (rf_only)" if track["rf_only"] else "")
                kinds[key] = kinds.get(key, 0) + 1
        print("label tracks by class", kinds, flush=True)
    elif rf is None:
        packed = build_frames(samples, poses, cache, camera)
        objects = track_objects(packed, score_min=0.4, max_gap=max(8, int(round(1.0 / frame_dt))))
    else:
        packed = build_frames_rfdetr(samples, poses, cache, camera, rf)
        objects = track_objects(
            packed,
            score_min=min(0.4, args.rfdetr_threshold),
            max_gap=max(8, int(round(1.0 / frame_dt))),
            vru_assoc=True,
        )
    if render_rf is None:
        if rf is not None:
            vru_motion.keep_raw_world(objects)
        smooth_world(objects, poses, frame_dt)
        extend_tracks(objects, packed, horizon=2.0)
    if rf is not None and render_rf is None:
        render_rf = packed
        assign_kinds(objects, packed)
        apply_vru_smoother(objects, packed, poses, frame_dt)
        kinds = {}
        for track in objects:
            if track["hits"] >= 3:
                kinds[track["kind"]] = kinds.get(track["kind"], 0) + 1
        print("rfdetr tracks by class", kinds, flush=True)
    lanes = fit_lane_curves(packed, camera.project_many, camera.lift)
    print(
        "tracks", len(objects),
        "lanes", len(lanes),
        "lane_px", [track.get("error_px") for track in lanes],
        "dt", round(frame_dt, 4),
        flush=True,
    )
    wild_frames = None
    if args.wilddet is not None:
        wild_frames = json.loads(args.wilddet.read_text())["frames"]
        if len(wild_frames) != len(samples):
            raise SystemExit(f"wilddet file has {len(wild_frames)} frames, motion file has {len(samples)}")
    render(source, args.output, samples, poses, objects, lanes, cache, camera, frame_dt, wild_frames,
           packed_rf=render_rf)


if __name__ == "__main__":
    main()
