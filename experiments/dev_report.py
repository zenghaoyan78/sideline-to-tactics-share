"""Build a real-frame audit and evaluate RGB-only predictions from frame_inference."""

import argparse
import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment


@dataclass
class StandardFrame:
    image_rgb: np.ndarray
    timestamp_sec: float
    pitch_dims_m: tuple = (105.0, 68.0)


def load_frame(path, frame_id, info, image):
    rgb = np.array(Image.open(path).convert("RGB"))
    if rgb.shape != (image["height"], image["width"], 3):
        raise ValueError(f"Image/annotation dimensions differ for {path}")
    return StandardFrame(rgb, (frame_id - 1) / info["frame_rate"])


# Roboflow SoccerPitchConfiguration keypoint order, in GSR's 105 x 68 m pitch.
# Project +Y points away from the main camera. GSR uses the opposite Y axis.
def vertices():
    y = [34.0, 20.16, 9.16, -9.16, -20.16, -34.0]
    left = [(-52.5, v) for v in y] + [(-47.0, v) for v in y[2:4]] + [(-41.5, 0.0)]
    arc_y = (9.15**2 - 5.5**2) ** 0.5
    penalty_y = [20.16, arc_y, -arc_y, -20.16]
    left += [(-36.0, v) for v in penalty_y]
    right = [(36.0, v) for v in penalty_y] + [(41.5, 0.0), (47.0, 9.16), (47.0, -9.16)]
    return np.float32(
        left
        + [(0.0, v) for v in (34.0, 9.15, -9.15, -34.0)]
        + right
        + [(52.5, v) for v in y]
        + [(-9.15, 0.0), (9.15, 0.0)]
    )


LINES = {
    "Middle line": (13, 16),
    "Side line top": (0, 24),
    "Side line bottom": (5, 29),
    "Side line left": (0, 5),
    "Side line right": (24, 29),
    "Big rect. left main": (9, 12),
    "Big rect. left top": (1, 9),
    "Big rect. left bottom": (4, 12),
    "Big rect. right main": (17, 20),
    "Big rect. right top": (17, 25),
    "Big rect. right bottom": (20, 28),
    "Small rect. left main": (6, 7),
    "Small rect. left top": (2, 6),
    "Small rect. left bottom": (3, 7),
    "Small rect. right main": (22, 23),
    "Small rect. right top": (22, 26),
    "Small rect. right bottom": (23, 27),
}


def calibration(pred):
    points = np.asarray(pred["landmarks"])
    keep = points[:, 2] >= 0.5
    if pred["field_score"] < 0.25 or keep.sum() < 4:
        return None
    # World -> pixels so that the RANSAC tolerance is in image pixels.
    H, mask = cv2.findHomography(vertices()[keep], points[keep, :2], cv2.RANSAC, 8.0)
    if H is not None and mask.sum() >= 4 and np.linalg.cond(H) < 1e10:
        return H
    return None


def project(matrix, points):
    return cv2.perspectiveTransform(np.float64(points).reshape(-1, 1, 2), matrix)[
        :, 0, :
    ]


def match_boxes(truth, boxes):
    if not boxes or not truth:
        return {}
    a, b = np.array([p["box"] for p in truth])[:, None, :], np.array(boxes)[None, :, :]
    wh = np.maximum(
        0, np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])
    )
    inter = wh.prod(-1)
    iou = inter / (
        (a[..., 2:] - a[..., :2]).prod(-1) + (b[..., 2:] - b[..., :2]).prod(-1) - inter
    )
    # Maximize count above threshold first, then IoU among equally sized matches.
    ii, jj = linear_sum_assignment(-((iou >= 0.5) * (min(iou.shape) + 1) + iou))
    return {i: j for i, j in zip(ii, jj) if iou[i, j] >= 0.5}


def dot(draw, xy, color, radius=4, fill=True):
    x, y = xy
    draw.ellipse(
        (x - radius, y - radius, x + radius, y + radius),
        outline=color,
        fill=color if fill else None,
        width=2,
    )


def map_xy(xy):
    return (315 + 5.5 * xy[0], 220 - 5.5 * xy[1])


def pitch():
    canvas = Image.new("RGB", (630, 440), "#225940")
    draw = ImageDraw.Draw(canvas)
    for i, j in LINES.values():
        draw.line(
            [map_xy(vertices()[i]), map_xy(vertices()[j])], fill="#8ebca4", width=1
        )
    draw.ellipse([map_xy((-9.15, 9.15)), map_xy((9.15, -9.15))], outline="#8ebca4")
    return canvas


def run(root, output, preds, resize, external=None):
    split = json.loads((root / "split.json").read_text())
    if {c["game"] for c in split["dev"]} & {c["game"] for c in split["holdout"]}:
        raise ValueError("Overlapping Dev/Holdout games")
    output.mkdir(parents=True, exist_ok=True)
    rows, pages, line_errors, pose_count = [], [], [], 0
    homographies = {}
    matched_probes = 0
    for clip in split["dev"]:
        base = root / clip["clip"]
        labels = json.loads((base / "Labels-GameState.json").read_bytes())
        images = {im["file_name"]: im for im in labels["images"]}
        for frame_id in clip["frames"]:
            name = f"{frame_id:06d}.jpg"
            key = f"{base.name}/{name}"
            stem = f"{base.name}-{frame_id:06d}"
            image = images[name]
            frame = load_frame(base / name, frame_id, labels["info"], image)
            photo = Image.fromarray(frame.image_rgb)
            overlay = photo.copy()
            draw = ImageDraw.Draw(overlay)
            panel = pitch()
            field_draw = ImageDraw.Draw(panel)
            ann = [
                a for a in labels["annotations"] if a["image_id"] == image["image_id"]
            ]
            truth = []
            for a in ann:
                if a.get("category_id") not in [1, 2]:
                    continue
                b = a["bbox_image"]
                xyxy = (b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"])
                p = a["bbox_pitch"]
                truth.append(
                    {
                        "box": xyxy,
                        "xy": (p["x_bottom_middle"], -p["y_bottom_middle"])
                        if p
                        else None,
                        "id": a["track_id"],
                    }
                )
            field = preds[key] if resize == "letterbox" else preds[key]["stretch"]
            if external is None:
                H = calibration(field)
            else:
                value = external[key]
                H = np.asarray(value, dtype=float) if value is not None else None
            homographies[key] = H.tolist() if H is not None else None
            pred = preds[key]
            pairs = match_boxes(truth, pred["boxes"])
            for box in pred["boxes"]:
                draw.rectangle(box, outline="#fc933c", width=3)
            for i, p in enumerate(truth):
                x1, y1, x2, y2 = p["box"]
                draw.rectangle(p["box"], outline="#62f1e9", width=2)
                xy = p["xy"]
                err = None
                gt_box_err = None
                if xy:
                    dot(field_draw, map_xy(xy), "#88fff0", 5, False)
                    if i in pairs and H is not None:
                        a, b, c, d = pred["boxes"][pairs[i]]
                        loc = project(np.linalg.inv(H), [[(a + c) / 2, d]])[0]
                        err = float(np.linalg.norm(loc - xy))
                        gt_foot = [(x1 + x2) / 2, y2]
                        gt_loc = project(np.linalg.inv(H), [gt_foot])[0]
                        gt_box_err = float(np.linalg.norm(gt_loc - xy))
                        field_draw.line([map_xy(xy), map_xy(loc)], fill="white")
                        dot(field_draw, map_xy(loc), "#ff9748", 3)
                rows.append(
                    {
                        "frame": key,
                        "track": p["id"],
                        "width": x2 - x1,
                        "height": y2 - y1,
                        "matched": i in pairs,
                        "pitch_gt": xy is not None,
                        "half": ("far" if xy[1] >= 0 else "near") if xy else "",
                        "error_m": err,
                        "gt_box_control_m": gt_box_err,
                    }
                )
            for box_id, payload in pred["pose"].items():
                matched_probes += int(box_id) in pairs.values()
                uv = np.asarray(payload["xy_px"])
                for a, b in [
                    (5, 6),
                    (5, 11),
                    (6, 12),
                    (11, 12),
                    (11, 13),
                    (13, 15),
                    (12, 14),
                    (14, 16),
                ]:
                    draw.line([tuple(uv[a]), tuple(uv[b])], fill="#ffeb43", width=4)
                pose_count += 1
            for a in ann:
                for line, points in a.get("lines", {}).items():
                    px = np.array(
                        [(p["x"] * photo.width, p["y"] * photo.height) for p in points]
                    )
                    if len(px) > 1:
                        draw.line(list(map(tuple, px)), fill="#62f1e9", width=2)
                    if H is None or line not in LINES:
                        continue
                    u, v = project(H, vertices()[list(LINES[line])])
                    draw.line([tuple(u), tuple(v)], fill="#ff9748", width=3)
                    vec = v - u
                    if np.linalg.norm(vec) > 0:
                        delta = px - u
                        line_errors.extend(
                            abs(vec[0] * delta[:, 1] - vec[1] * delta[:, 0])
                            / np.linalg.norm(vec)
                        )
            overlay.thumbnail((1152, 648))
            overlay.save(output / f"{stem}-overlay.jpg")
            panel.save(output / f"{stem}-pitch.png")
            crops = []
            ranked = sorted((p for p in truth if p["xy"]), key=lambda p: p["xy"][1])
            for tag, p in zip(
                ("near", "far"), [ranked[0], ranked[-1]] if len(ranked) >= 2 else []
            ):
                crop = photo.crop(p["box"])
                filename = f"{stem}-{tag}.png"
                crop.save(output / filename)
                crops.append(
                    f'<figure><img src="{filename}"><figcaption>{tag} · {crop.width} × {crop.height} px</figcaption></figure>'
                )
            pages.append(
                f'<section id="{stem}"><h2>{key} · {frame.timestamp_sec:.2f} s</h2><a href="{os.path.relpath(base / name, output)}">Original image</a> · {len(truth)} players · {len(pairs)} boxes matched · '
                + ("ground mapping estimated" if H is not None else "no ground mapping yet")
                + f'<div><img width="64%" src="{stem}-overlay.jpg"><img width="35%" src="{stem}-pitch.png"></div>'
                + "".join(crops)
                + "</section>"
            )
    with (output / "players.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    scores = {}
    for half in ["all", "near", "far"]:
        group = [r for r in rows if half == "all" or r["half"] == half]
        errs = [r["error_m"] for r in group if r["error_m"] is not None]
        scores[half] = {
            "visible": len(group),
            "matched": sum(r["matched"] for r in group),
            "localized": len(errs),
            "median_m": float(np.median(errs)) if errs else None,
            "p90_m": float(np.percentile(errs, 90)) if errs else None,
        }
    summary = {
        "frames": len(pages),
        "resize": resize if external is None else "external homography",
        "person_detections": sum(len(p["boxes"]) for p in preds.values()),
        "gt_box_control_median_m": float(
            np.median(
                [
                    r["gt_box_control_m"]
                    for r in rows
                    if r["gt_box_control_m"] is not None
                ]
            )
        )
        if scores["all"]["localized"]
        else None,
        "calibrated": sum(h is not None for h in homographies.values()),
        "people": scores,
        "have_pitch_gt": sum(r["pitch_gt"] for r in rows),
        "relative_pose_probes": pose_count,
        "probes_matched_to_players": matched_probes,
        "line_sample_count": len(line_errors),
        "line_median_px": float(np.median(line_errors)) if line_errors else None,
    }
    (output / "homographies.json").write_text(json.dumps(homographies, indent=2))
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    (output / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><title>Development frame check</title><style>body{font:16px system-ui;max-width:1320px;margin:2em auto}figure{display:inline-block}section{border-top:1px solid #bbb;padding:1em 0}figure img{max-height:240px}</style><h1>SoccerNet-GSR development frame check</h1><p>Cyan is labels, orange predictions, yellow pose probes. On the pitch map, hollow dots are labels, filled dots matched predictions, and connecting lines the position error. Crops show the nearest and farthest players by each frame's known pitch depth coordinate.</p>"
        + "".join(pages)
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument(
        "--resize", choices=["letterbox", "stretch"], default="letterbox"
    )
    parser.add_argument("--out", type=Path, default=Path(".runtime/dev-report"))
    parser.add_argument(
        "--homographies",
        type=Path,
        help="Override field calibration with per-frame world-to-image H or null",
    )
    args = parser.parse_args()
    run(
        Path(".runtime/gsr"),
        args.out,
        json.loads(args.predictions.read_text()),
        args.resize,
        json.loads(args.homographies.read_text()) if args.homographies else None,
    )
