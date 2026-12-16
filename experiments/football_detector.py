"""The fine-tuned football detector (YOLO11s, SoccerNet-GSR) through ONNX Runtime.

Weights come from the Kaggle job in `detector_job.py`. The score threshold and the
cross-class overlap limit are the ones `detector_eval.py fit` chose on SNGS-023.
The detector's own player/goalkeeper/referee label is kept for the record only:
it is unreliable on unseen kits, so roles are decided from shirt colour later.
"""

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

WEIGHTS = Path(".runtime/detector/output/yolo-gsr.onnx")
CLASSES = ["player", "goalkeeper", "referee", "ball", "other"]
PEOPLE = (0, 1, 2, 4)
BALL = 3
SCORE = 0.25  # people, chosen on SNGS-023
OVERLAP = 0.7  # drop the weaker of two people boxes above this IoU, any classes
SAME_CLASS = 0.6  # the per-class suppression the scored predictions were made with
BALL_SCORE = 0.15  # balls are kept from here; later stages decide which to trust
PAD = 114


def load(path=WEIGHTS, provider="CPUExecutionProvider", threads=3):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = threads
    opt.inter_op_num_threads = 1
    model = ort.InferenceSession(str(path), opt, providers=[provider])
    if model.get_providers()[0] != provider:
        raise RuntimeError(f"Requested {provider} but got {model.get_providers()}")
    return model


def overlap(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    both = max(0.0, w) * max(0.0, h)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both
    return both / max(area, 1e-9)


def suppress(boxes, scores, limit):
    keep = []
    for i in np.argsort(-np.asarray(scores)):
        if all(overlap(boxes[i], boxes[j]) <= limit for j in keep):
            keep.append(int(i))
    return keep


def candidates(model, rgb):
    """Every anchor's box in the frame's own pixels, its class and its score."""
    _, _, high, wide = model.get_inputs()[0].shape
    h, w = rgb.shape[:2]
    scale = min(wide / w, high / h)
    size = round(w * scale), round(h * scale)
    left, top = (wide - size[0]) // 2, (high - size[1]) // 2
    canvas = np.full((high, wide, 3), PAD, np.uint8)
    canvas[top : top + size[1], left : left + size[0]] = cv2.resize(
        rgb, size, interpolation=cv2.INTER_LINEAR
    )
    tensor = (canvas.transpose(2, 0, 1)[None] / 255).astype(np.float32)
    out = model.run(None, {model.get_inputs()[0].name: tensor})[0][0]
    cx, cy, bw, bh = out[:4]
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
    boxes = (boxes - [left, top, left, top]) / scale
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    return boxes, out[4:].argmax(axis=0), out[4:].max(axis=0)


def faint(model, rgb, score=0.05, limit=0.85):
    """People boxes far below the display threshold, [x, y, X, Y, score].

    Nothing here is shown on its own: these only let a track that already exists
    keep a player the detector has become unsure of.
    """
    boxes, cls, points = candidates(model, rgb)
    index = np.flatnonzero(np.isin(cls, PEOPLE) & (points >= score))
    index = index[suppress(boxes[index], points[index], limit)]
    return [
        [*np.round(boxes[i], 1).tolist(), round(float(points[i]), 3)] for i in index
    ]


def detect(model, rgb):
    """People and ball boxes of one RGB frame, in its own pixel coordinates."""
    boxes, cls, score = candidates(model, rgb)

    def pick(index, limit):
        index = index[suppress(boxes[index], score[index], limit)]
        return index[np.argsort(-score[index])]

    strong = score >= SCORE
    people = np.concatenate(
        [pick(np.flatnonzero(strong & (cls == c)), SAME_CLASS) for c in PEOPLE]
    )
    people = pick(people, OVERLAP)
    balls = pick(np.flatnonzero((cls == BALL) & (score >= BALL_SCORE)), SAME_CLASS)
    return {
        "boxes": np.round(boxes[people], 2).tolist(),
        "scores": np.round(score[people], 4).tolist(),
        "classes": [CLASSES[c] for c in cls[people]],
        "balls": [
            [*np.round(boxes[i], 2).tolist(), round(float(score[i]), 4)] for i in balls
        ],
    }
