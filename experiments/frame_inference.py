"""Predict from development RGB frames only. Model files are cached outside Git."""

import json

import cv2
import numpy as np
import onnxruntime as ort
import requests
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2

FIELD = "https://huggingface.co/SzymonKulpinski/football-pitch-detection-onnx/resolve/main/football-pitch-detection.onnx"
POSE = "https://huggingface.co/Soykaf/RTMW3D-x/resolve/main/onnx/rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx"


def load_onnx(url, cache, device):
    path = cache / url.rsplit("/", 1)[-1]
    if not path.exists():
        with requests.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()
            tmp = path.with_suffix(".part")
            with tmp.open("wb") as out:
                for chunk in response.iter_content(2**20):
                    out.write(chunk)
            tmp.replace(path)
    provider = "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"
    model = ort.InferenceSession(str(path), providers=[provider])
    if model.get_providers()[0] != provider:
        raise RuntimeError(f"Requested {provider} but got {model.get_providers()}")
    return model


def landmarks(model, rgb, stretch=False):
    height, width = rgb.shape[:2]
    scale = 640 / max(width, height)
    small = cv2.resize(rgb, (round(width * scale), round(height * scale)))
    top, left = (640 - small.shape[0]) // 2, (640 - small.shape[1]) // 2
    canvas = np.full((640, 640, 3), 114, np.uint8)
    canvas[top : top + small.shape[0], left : left + small.shape[1]] = small
    if stretch:
        canvas = cv2.resize(rgb, (640, 640))
        top, left, scale = 0, 0, np.array([640 / width, 640 / height])
    tensor = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255
    output = model.run(None, {model.get_inputs()[0].name: tensor})[0][0]
    best = output[:, np.argmax(output[4])]
    points = best[5:].reshape(32, 3).copy()
    points[:, :2] = (points[:, :2] - [left, top]) / scale
    return float(best[4]), points.tolist()


def pose_probe(model, rgb, box):
    # RTMW3D's top-down crop preserves aspect ratio and adds 25% context.
    x1, y1, x2, y2 = box
    height = 1.25 * max(y2 - y1, (x2 - x1) * 384 / 288)
    scale = 384 / height
    matrix = np.float32(
        [
            [scale, 0, 144 - scale * (x1 + x2) / 2],
            [0, scale, 192 - scale * (y1 + y2) / 2],
        ]
    )
    crop = cv2.warpAffine(rgb, matrix, (288, 384))
    tensor = (
        crop.astype(np.float32) - np.float32([123.675, 116.28, 103.53])
    ) / np.float32([58.395, 57.12, 57.375])
    outputs = model.run(
        None, {model.get_inputs()[0].name: tensor.transpose(2, 0, 1)[None]}
    )
    bins = np.stack([dist[0].argmax(axis=-1) for dist in outputs], axis=-1)
    xy = cv2.transform(
        (bins[:, :2] / 2).astype(np.float32)[None], cv2.invertAffineTransform(matrix)
    )[0]
    depth = (bins[:, 2] / 384 - 1) * 2.1744869
    return {
        "xy_px": xy.tolist(),
        "relative_z": depth.tolist(),
        "axis_peak_scores": [dist[0].max(axis=-1).tolist() for dist in outputs],
    }


@torch.inference_mode()
def predict(frames, cache, dest, device="cuda", with_pose=True):
    cache.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(cache))
    detector = fasterrcnn_resnet50_fpn_v2(weights="DEFAULT").to(device).eval()
    field = load_onnx(FIELD, cache, device)
    pose = load_onnx(POSE, cache, device) if with_pose else None
    result = {}
    for frame in sorted(frames):
        rgb = cv2.cvtColor(cv2.imread(str(frame)), cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).to(device).float() / 255
        objects = detector([tensor])[0]
        keep = (objects["labels"] == 1) & (objects["scores"] >= 0.5)
        boxes = objects["boxes"][keep].cpu().numpy().tolist()
        field_score, points = landmarks(field, rgb)
        key = f"{frame.parent.name}/{frame.name}"
        result[key] = {
            "boxes": boxes,
            "field_score": field_score,
            "landmarks": points,
            "pose": {},
        }
        stretch_score, stretch_points = landmarks(field, rgb, stretch=True)
        result[key]["stretch"] = {
            "field_score": stretch_score,
            "landmarks": stretch_points,
        }
        if pose and boxes:
            # Use the top/bottom quartile by image foot height, avoiding an extreme spectator crop.
            order = np.argsort([box[3] for box in boxes])
            for frac in [0.25, 0.75]:
                index = int(order[round((len(order) - 1) * frac)])
                result[key]["pose"][str(index)] = pose_probe(pose, rgb, boxes[index])
        dest.write_text(json.dumps(result))
        print(key, len(boxes), flush=True)
