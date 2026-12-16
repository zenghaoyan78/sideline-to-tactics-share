"""Where the ball could be in each frame: every ball candidate the detector has.

`football_detector.detect` keeps ball boxes only from score 0.15, and only where
the ball is the anchor's best class. Here the ball column is read on its own,
down to a very low score, so later stages can choose among many candidates using
time. Three ways of looking:

    full     the whole frame shrunk to the network's 1280x736 input (as before)
    tiles    four 1280x736 windows at the frame's own resolution, so the ball is
             1.5 times bigger in the network's eyes than in the shrunk frame
    special  the same windows through the ball-only detector trained at that
             resolution (ball_train_local.py)
    kaggle   the same windows through the ball-only detector trained on Kaggle
             (ball_job.py; tried, not used)

    python experiments/ball_seek.py candidates [clips] --mode full|tiles|special|kaggle
    python experiments/ball_seek.py ceiling [clips]   # what the candidates could find
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

OUT = Path(".runtime/ball")
LABELLED = (
    "SNGS-023-full",
    "SNGS-040-full",
    "SNGS-140-full",
    "SNGS-094",
    "SNGS-190",
    "SNGS-039",
    "SNGS-117",
    "SNGS-132",
)
NEW = ("SNGS-082-full", "SNGS-122-full", "SNGS-200-full")  # scored once, after sealing
DEV = ("SNGS-023-full",)  # thresholds are chosen here only
LOWEST = 0.01  # ball-class score kept as a candidate
NEAR = 12  # px between centres for a candidate to be the labelled ball
KEEP = 12  # candidates per frame at most, strongest first


SPECIALIST = Path(".runtime/ball-local/ball.onnx")  # ball_train_local.py; one class
# ball_job.py on Kaggle: 960 px windows, every 3rd frame, 30 epochs; one class.
KAGGLE = Path(".runtime/ball-job/output/ball.onnx")
MODES = ("full", "tiles", "special", "kaggle")


def ball_scores(model, rgb):
    """Every anchor's box and its ball-class score, in the image's own pixels."""
    from football_detector import BALL, PAD

    _, _, high, wide = model.get_inputs()[0].shape
    h, w = rgb.shape[:2]
    scale = min(wide / w, high / h)
    size = round(w * scale), round(h * scale)
    left, top = (wide - size[0]) // 2, (high - size[1]) // 2
    canvas = np.full((high, wide, 3), PAD, np.uint8)
    canvas[top : top + size[1], left : left + size[0]] = cv2.resize(
        rgb, size, interpolation=cv2.INTER_LINEAR if scale < 1 else cv2.INTER_CUBIC
    )
    tensor = (canvas.transpose(2, 0, 1)[None] / 255).astype(np.float32)
    out = model.run(None, {model.get_inputs()[0].name: tensor})[0][0]
    cx, cy, bw, bh = out[:4]
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
    boxes = (boxes - [left, top, left, top]) / scale
    # The all-round detector has five classes; the ball-only one has one.
    return boxes, out[4 + BALL] if len(out) > 5 else out[4]


def thin(boxes, scores, apart=8.0):
    """Strongest candidates first, none within `apart` px of a stronger one."""
    keep = []
    centres = (boxes[:, :2] + boxes[:, 2:]) / 2
    for i in np.argsort(-scores):
        if len(keep) >= KEEP:
            break
        if all(np.linalg.norm(centres[i] - centres[j]) > apart for j in keep):
            keep.append(int(i))
    return keep


def windows(w, h, wide=1280, high=736):
    xs = sorted({0, max(0, w - wide)})
    ys = sorted({0, max(0, h - high)})
    return [(x, y, min(w, x + wide), min(h, y + high)) for y in ys for x in xs]


def look(model, rgb, mode):
    h, w = rgb.shape[:2]
    if mode == "full":  # tiles and special both read four full-resolution windows
        boxes, scores = ball_scores(model, rgb)
    else:
        parts = []
        for x0, y0, x1, y1 in windows(w, h):
            b, s = ball_scores(model, rgb[y0:y1, x0:x1])
            inner = (s >= LOWEST) & (b[:, 0] > 1) & (b[:, 2] < x1 - x0 - 1)
            inner &= (b[:, 1] > 1) & (b[:, 3] < y1 - y0 - 1)
            # A ball cut by a window's own border is left to the next window.
            inner |= (s >= LOWEST) & (
                ((b[:, 0] <= 1) & (x0 == 0)) | ((b[:, 2] >= x1 - x0 - 1) & (x1 == w))
            )
            parts.append((b[inner] + [x0, y0, x0, y0], s[inner]))
        boxes = np.concatenate([p[0] for p in parts])
        scores = np.concatenate([p[1] for p in parts])
    pick = scores >= LOWEST
    boxes, scores = boxes[pick], scores[pick]
    keep = thin(boxes, scores)
    return [[*np.round(boxes[i], 1).tolist(), round(float(scores[i]), 4)] for i in keep]


def candidates(names, mode, threads=6):
    from demo_inputs import frames
    from football_detector import load

    weights = {"special": SPECIALIST, "kaggle": KAGGLE}
    model = load(weights[mode], threads=threads) if mode in weights else load(threads=threads)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        file = OUT / f"{name}-{mode}.json"
        if file.exists():
            print(name, "cached", flush=True)
            continue
        result = {}
        for path in frames(name).values():
            rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            result[int(path.stem)] = look(model, rgb, mode)
        file.write_text(json.dumps(result))
        print(name, mode, len(result), "frames", flush=True)


def truth(name):
    """Labelled ball centres by frame number (empty where the clip has no labels)."""
    from ground_eval import LABELS, WHOLE

    clip = name.removesuffix("-full")
    where = (LABELS | WHOLE).get(clip)
    if where is None:
        return {}, set()
    d = json.loads((where / clip / "Labels-GameState.json").read_bytes())
    number = {im["image_id"]: int(im["file_name"][:6]) for im in d["images"]}
    out = {}
    for a in d["annotations"]:
        if a.get("category_id") == 4 and a.get("bbox_image"):
            b = a["bbox_image"]
            out[number[a["image_id"]]] = np.array(
                [b["x"] + b["w"] / 2, b["y"] + b["h"] / 2, b["w"], b["h"]]
            )
    return out, set(number.values())


def load_candidates(name, mode):
    """Per frame number [x0, y0, x1, y1, score]; `both` merges full and special,
    `both-kaggle` merges full and kaggle."""
    if mode in ("both", "both-kaggle"):
        other = "special" if mode == "both" else "kaggle"
        a, b = load_candidates(name, "full"), load_candidates(name, other)
        out = {}
        for k in a.keys() | b.keys():
            c = np.concatenate([a.get(k, np.zeros((0, 5))), b.get(k, np.zeros((0, 5)))])
            out[k] = c[thin(c[:, :4], c[:, 4])] if len(c) else c
        return out
    data = json.loads((OUT / f"{name}-{mode}.json").read_text())
    return {int(k): np.array(v, float).reshape(-1, 5) for k, v in data.items()}


def ceiling(names):
    """Of the labelled balls, how many have a candidate at all, at each score."""
    rows = {}
    for name in names:
        gt, labelled = truth(name)
        for mode in MODES:
            file = OUT / f"{name}-{mode}.json"
            if not file.exists():
                continue
            cands = load_candidates(name, mode)
            frames = [t for t in cands if t in labelled]
            row = {"frames": len(frames), "ball_labelled": sum(t in gt for t in frames)}
            for s in (0.01, 0.05, 0.1, 0.15, 0.3, 0.5):
                hit = top_right = top_shown = 0
                for t in frames:
                    c = cands[t][cands[t][:, 4] >= s]
                    if not len(c):
                        continue
                    top_shown += 1
                    if t in gt:
                        d = np.linalg.norm(
                            (c[:, :2] + c[:, 2:4]) / 2 - gt[t][:2], axis=1
                        )
                        hit += bool((d <= NEAR).any())
                        top_right += bool(d[np.argmax(c[:, 4])] <= NEAR)
                row[f"s{s}"] = {
                    "any": hit,
                    "top_right": top_right,
                    "top_shown": top_shown,
                }
            rows.setdefault(name, {})[mode] = row
            print(name, mode, json.dumps(row), flush=True)
    sizes = []
    for name in names:
        gt, _ = truth(name)
        sizes += [min(v[2], v[3]) for v in gt.values()]
    if sizes:
        print(
            "labelled ball box (px, shorter side): median",
            np.median(sizes),
            "p10",
            np.percentile(sizes, 10),
            "p90",
            np.percentile(sizes, 90),
        )
    (OUT / "ceiling.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("stage", choices=("candidates", "ceiling"))
    parser.add_argument("clips", nargs="*")
    parser.add_argument("--mode", default="full", choices=MODES)
    args = parser.parse_args()
    clips = args.clips or (*LABELLED, *NEW)
    if args.stage == "candidates":
        candidates(clips, args.mode)
    else:
        ceiling(clips)
