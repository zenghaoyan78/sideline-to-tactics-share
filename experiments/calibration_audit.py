"""Offline Dev evaluator: annotations are read only after image-only hypotheses exist."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from dev_report import LINES, calibration, match_boxes, project, vertices

ROOT = Path(".runtime/gsr")
PREDICTIONS = Path(".runtime/kaggle-v2/predictions.json")
OUT = Path(".runtime/calibration-audit")
V = vertices()


def percentile(values, q=50):
    return float(np.percentile(values, q)) if len(values) else None


def write_csv(path, rows):
    if rows:
        with path.open("w") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def read_annotations():
    frames = {}
    for clip in json.loads((ROOT / "split.json").read_text())["dev"]:
        base = ROOT / clip["clip"]
        data = json.loads((base / "Labels-GameState.json").read_text())
        images = {im["file_name"]: im for im in data["images"]}
        for n in clip["frames"]:
            name = f"{n:06d}.jpg"
            im = images[name]
            people = []
            lines = {}
            for a in data["annotations"]:
                if a["image_id"] != im["image_id"]:
                    continue
                if a.get("category_id") in (1, 2):
                    b = a["bbox_image"]
                    person = {
                        "id": a["track_id"],
                        "box": [b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]],
                    }
                    for key in ("bbox_pitch", "bbox_pitch_raw"):
                        p = a.get(key)
                        person[key] = (
                            [p["x_bottom_middle"], -p["y_bottom_middle"]] if p else None
                        )
                    people.append(person)
                for line, pts in a.get("lines", {}).items():
                    if line in LINES:
                        lines[line] = np.float64(
                            [
                                [pt["x"] * im["width"], pt["y"] * im["height"]]
                                for pt in pts
                            ]
                        )
            frames[f"{base.name}/{name}"] = (people, lines)
    return frames


def foot(box):
    return [(box[0] + box[2]) / 2, box[3]]


def line_residuals(H, lines):
    errors = []
    for name, points in lines.items():
        a, b = project(H, V[list(LINES[name])])
        direction = b - a
        normal = np.array([-direction[1], direction[0]]) / np.linalg.norm(direction)
        errors.extend(abs((points - a) @ normal))
    return errors


def fit_points(pred, mode):
    points = np.float64(pred["landmarks"])
    mask = points[:, 2] >= 0.5
    world = V.copy()
    if mode == "published-arcs":
        world[[10, 18], 1] = 9.16
        world[[11, 19], 1] = -9.16
    if mode == "no-circle-extrema":
        mask[[30, 31]] = False
    if mode == "high-confidence":
        mask = points[:, 2] >= 0.8
    if mask.sum() < 4 or pred["field_score"] < 0.25:
        return None
    method = cv2.LMEDS if mode == "lmeds" else cv2.RANSAC
    H, inliers = cv2.findHomography(world[mask], points[mask, :2], method, 8.0)
    return (
        H if H is not None and inliers.sum() >= 4 and np.linalg.cond(H) < 1e10 else None
    )


def point_diagnostics(frames, predictions):
    """Raw ground positions reconstruct a reference H for *diagnostics only*."""
    points, players, controls = [], [], []
    for key, (people, _) in frames.items():
        valid = [p for p in people if p["bbox_pitch_raw"] is not None]
        if len(valid) < 5:
            continue
        world = np.float64([p["bbox_pitch_raw"] for p in valid])
        image = np.float64([foot(p["box"]) for p in valid])
        ref, _ = cv2.findHomography(world, image, 0)
        reference = project(ref, V)
        pairs = match_boxes(people, predictions[key]["boxes"])
        # Each control holds the scored player's GT correspondence out of the fit.
        for i, j in pairs.items():
            person = people[i]
            if person["bbox_pitch"] is None:
                continue
            others = [q for q in valid if q["id"] != person["id"]]
            if len(others) < 4:
                continue
            ref_loo, _ = cv2.findHomography(
                np.float64([foot(q["box"]) for q in others]),
                np.float64([q["bbox_pitch_raw"] for q in others]),
                0,
            )
            if ref_loo is None:
                continue
            est = project(ref_loo, [foot(predictions[key]["boxes"][j])])[0]
            controls.append(
                {
                    "frame": key,
                    "track": person["id"],
                    "half": "far" if person["bbox_pitch"][1] >= 0 else "near",
                    "error_m": float(np.linalg.norm(est - person["bbox_pitch"])),
                }
            )
        for mode in ("letterbox", "stretch"):
            p = predictions[key] if mode == "letterbox" else predictions[key]["stretch"]
            kp = np.array(p["landmarks"])
            keep = kp[:, 2] >= 0.5
            H = calibration(p)
            for idx in np.flatnonzero(keep):
                residual = kp[idx, :2] - reference[idx]
                points.append(
                    {
                        "frame": key,
                        "resize": mode,
                        "index_1based": idx + 1,
                        "confidence": kp[idx, 2],
                        "dx_px": residual[0],
                        "dy_px": residual[1],
                        "error_px": np.linalg.norm(residual),
                        "reference_closest_index": np.linalg.norm(
                            reference - kp[idx, :2], axis=1
                        ).argmin()
                        + 1,
                    }
                )
            if H is None:
                continue
            _, inliers = cv2.findHomography(V[keep], kp[keep, :2], cv2.RANSAC, 8.0)
            hull = cv2.convexHull(
                kp[keep][inliers.ravel().astype(bool), :2].astype(np.float32)
            )
            for i, j in pairs.items():
                gt = people[i]["bbox_pitch"]
                if gt is None:
                    continue
                uv = foot(predictions[key]["boxes"][j])
                signed = cv2.pointPolygonTest(hull, tuple(uv), True)
                err = np.linalg.norm(project(np.linalg.inv(H), [uv])[0] - gt)
                players.append(
                    {
                        "frame": key,
                        "resize": mode,
                        "track": people[i]["id"],
                        "half": "far" if gt[1] >= 0 else "near",
                        "outside_hull_px": max(0, -signed),
                        "error_m": err,
                    }
                )
    return points, players, controls


def score(name, frames, preds, matrices):
    if set(matrices) != set(frames):
        raise ValueError(f"{name}: frame keys differ from Dev split")
    rows, frame_rows, errors_px = [], [], []
    for key, (people, lines) in frames.items():
        H = matrices[key]
        distances = []
        frame_players = []
        if H is not None:
            H = np.asarray(H)
            if H.shape != (3, 3) or not np.isfinite(H).all():
                raise ValueError(f"Invalid H: {key}")
            distances = line_residuals(H, lines)
            errors_px.extend(distances)
            for i, j in match_boxes(people, preds[key]["boxes"]).items():
                gt = people[i]["bbox_pitch"]
                if gt is None:
                    continue
                pos = project(np.linalg.inv(H), [foot(preds[key]["boxes"][j])])[0]
                error = float(np.linalg.norm(pos - gt))
                rows.append(
                    {
                        "frame": key,
                        "track": people[i]["id"],
                        "half": "far" if gt[1] >= 0 else "near",
                        "error_m": error,
                    }
                )
                frame_players.append(error)
        frame_rows.append(
            {
                "frame": key,
                "accepted": H is not None,
                "line_samples": len(distances),
                "line_median_px": percentile(distances),
                "localized": len(frame_players),
                "median_m": percentile(frame_players),
            }
        )
    dest = OUT / name
    dest.mkdir(exist_ok=True)
    write_csv(dest / "frames.csv", frame_rows)
    write_csv(dest / "players.csv", rows)
    errors = [r["error_m"] for r in rows]
    return {
        "method": name,
        "accepted": sum(r["accepted"] for r in frame_rows),
        "localized": len(rows),
        "line_points": len(errors_px),
        "line_median_px": percentile(errors_px),
        "median_m": percentile(errors),
        "p90_m": percentile(errors, 90),
        "near_m": percentile([r["error_m"] for r in rows if r["half"] == "near"]),
        "far_m": percentile([r["error_m"] for r in rows if r["half"] == "far"]),
        "within_1_5m": sum(e < 1.5 for e in errors),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--external", nargs=2, action="append", metavar=("NAME", "H_JSON"), default=[]
    )
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    preds = json.loads(PREDICTIONS.read_text())
    frames = read_annotations()
    pts, players, controls = point_diagnostics(frames, preds)
    write_csv(OUT / "gt-only-reference-control.csv", controls)
    write_csv(OUT / "keypoint-reference.csv", pts)
    write_csv(OUT / "extrapolation.csv", players)
    results = []
    for resize in ("letterbox", "stretch"):
        for mode in (
            "baseline",
            "published-arcs",
            "no-circle-extrema",
            "high-confidence",
            "lmeds",
        ):
            hs = {
                k: fit_points(v if resize == "letterbox" else v["stretch"], mode)
                for k, v in preds.items()
            }
            results.append(score(f"{resize}-{mode}", frames, preds, hs))
    for name, path in args.external:
        results.append(score(name, frames, preds, json.loads(Path(path).read_text())))
    write_csv(OUT / "methods.csv", results)


if __name__ == "__main__":
    main()
