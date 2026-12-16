"""Open labels only after verifying the blind seal; score fixed predictions and draw audits."""

import argparse
import csv
import html
import json
import sys
import zipfile
from datetime import UTC, datetime

import numpy as np
from holdout_seal import ROOT, check_seal, digest
from PIL import Image, ImageDraw

sys.path.insert(0, str((ROOT / "frozen/experiments").resolve()))
from calibration_audit import line_residuals, percentile
from dev_report import LINES, map_xy, match_boxes, pitch, project, vertices
from gsr_sample import RangeReader


def fetch_labels(lock):
    seal = check_seal()
    out = ROOT / "opened.json"
    if out.exists():
        record = json.loads(out.read_text())
        for name, sha in record["labels_sha256"].items():
            if digest(ROOT / name) != sha:
                raise ValueError("Label digest mismatch")
        return
    hashes = {}
    with zipfile.ZipFile(RangeReader(lock["source"])) as archive:
        for entry in lock["holdout"]:
            key = entry["clip"] + "/Labels-GameState.json"
            path = ROOT / "frames" / key
            raw = archive.read(key)
            if str(json.loads(raw)["info"]["game_id"]) != entry["game"]:
                raise ValueError(f"Unexpected game for {key}")
            tmp = path.with_suffix(".part")
            tmp.write_bytes(raw)
            tmp.replace(path)
            hashes[str(path.relative_to(ROOT))] = digest(path)
    with out.open("x") as stream:
        json.dump(
            {
                "opened_at_utc": datetime.now(UTC).isoformat(),
                "sealed_at_utc": seal["sealed_at_utc"],
                "seal_sha256": digest(ROOT / "sealed.json"),
                "labels_sha256": hashes,
            },
            stream,
            indent=2,
        )


def write_csv(path, rows):
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def player_summary(rows):
    errs = [r["error_m"] for r in rows if r["error_m"] is not None]
    return {
        "visible": len(rows),
        "with_position_gt": sum(r["has_gt"] for r in rows),
        "matched": sum(r["matched"] for r in rows),
        "localized": len(errs),
        "within_1_5m": sum(x < 1.5 for x in errs),
        "median_m": percentile(errs),
        "p90_m": percentile(errs, 90),
        "recall": sum(r["matched"] for r in rows) / len(rows) if rows else None,
    }


def measure_frame(key, annotations, origin, pred, H, game, report_dir=None):
    image = Image.open(origin).convert("RGB")
    top = pitch()
    photo_draw, top_draw = ImageDraw.Draw(image), ImageDraw.Draw(top)
    truth, lines = [], {}
    for a in annotations:
        if a.get("category_id") in (1, 2):
            b, p = a["bbox_image"], a.get("bbox_pitch")
            box = [b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]]
            truth.append(
                {
                    "id": a["track_id"],
                    "box": box,
                    "xy": [p["x_bottom_middle"], -p["y_bottom_middle"]] if p else None,
                }
            )
            photo_draw.rectangle(box, outline="#88ffef", width=2)
        for line, coords in a.get("lines", {}).items():
            if line in LINES and coords:
                points = np.asarray(
                    [[p["x"] * image.width, p["y"] * image.height] for p in coords]
                )
                lines[line] = points
                if len(points) > 1:
                    photo_draw.line(list(map(tuple, points)), fill="#88ffef", width=3)
    for box in pred["boxes"]:
        photo_draw.rectangle(box, outline="#ff9835", width=2)
    pairs = match_boxes(truth, pred["boxes"])
    rows = []
    for i, p in enumerate(truth):
        gt = p["xy"]
        measured = None
        matched = i in pairs
        xy = pred["foot_xy_m"][pairs[i]] if matched and H is not None else None
        if gt is not None:
            center = map_xy(gt)
            top_draw.ellipse(
                [center[0] - 5, center[1] - 5, center[0] + 5, center[1] + 5],
                outline="#88ffef",
                width=2,
            )
            if xy is not None:
                measured = float(np.linalg.norm(np.subtract(gt, xy)))
                dest = map_xy(xy)
                top_draw.line([center, dest], fill="white")
                top_draw.ellipse(
                    [dest[0] - 3, dest[1] - 3, dest[0] + 3, dest[1] + 3], fill="#ff9835"
                )
        rows.append(
            {
                "frame": key,
                "game": game,
                "track": p["id"],
                "matched": matched,
                "has_gt": gt is not None,
                "half": ("near" if gt[1] < 0 else "far")
                if gt is not None
                else "unknown",
                "error_m": measured,
            }
        )
    line_count = sum(len(p) for p in lines.values())
    residuals = [] if H is None else line_residuals(H, lines)
    if H is not None:
        for name in lines:
            a, b = project(H, vertices()[list(LINES[name])])
            photo_draw.line([tuple(a), tuple(b)], fill="#ff9835", width=3)
    stem = key.replace("/", "-").replace(".jpg", "")
    image.thumbnail((960, 540))
    report = report_dir if report_dir is not None else ROOT / "report"
    image.save(report / f"{stem}-image.jpg")
    top.save(report / f"{stem}-pitch.png")
    row = {
        "frame": key,
        "game": game,
        "selected": pred["source"],
        "reason": pred["reason"],
        "detected_person_boxes": len(pred["boxes"]),
        "line_gt_points": line_count,
        "line_scored": len(residuals),
        "line_median_px": percentile(residuals),
        **player_summary(rows),
    }
    return row, rows, residuals


def aggregate(frames, people, residuals):
    return {
        "frame_count": len(frames),
        "native": sum(f["selected"] == "native-camera" for f in frames),
        "refined": sum(f["selected"] == "chalk-refined-plane" for f in frames),
        "rejected": sum(f["selected"] == "rejected" for f in frames),
        "detected_person_boxes": sum(f["detected_person_boxes"] for f in frames),
        "line_gt_points": sum(f["line_gt_points"] for f in frames),
        "line_scored": len(residuals),
        "line_median_px": percentile(residuals),
        "line_p90_px": percentile(residuals, 90),
        "players": player_summary(people),
        "by_half": {
            half: player_summary([p for p in people if p["half"] == half])
            for half in ["near", "far", "unknown"]
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--open-labels",
        action="store_true",
        help="Fetch after verifying the sealed predictions",
    )
    args = parser.parse_args()
    lock = json.loads((ROOT / "lock.json").read_text())
    check_seal()
    if args.open_labels:
        fetch_labels(lock)
    if not (ROOT / "opened.json").exists():
        raise SystemExit("Call --open-labels once after blind prediction seal.")
    fetch_labels(lock)  # Check recorded label digests on local reruns.
    predictions = json.loads((ROOT / "positions.json").read_text())
    matrices = json.loads((ROOT / "validated/selected.json").read_text())
    frames, people, errors = [], [], []
    summary, sections = {}, []
    report = ROOT / "report"
    report.mkdir(exist_ok=True)
    for entry in lock["holdout"]:
        game, clip = entry["game"], entry["clip"]
        base = ROOT / "frames" / clip
        source = json.loads((base / "Labels-GameState.json").read_bytes())
        images = {im["file_name"]: im for im in source["images"]}
        game_frames, game_people, game_errors = [], [], []
        for n in entry["frames"]:
            name = f"{n:06d}.jpg"
            key = f"{clip}/{name}"
            im = images[name]
            ann = [a for a in source["annotations"] if a["image_id"] == im["image_id"]]
            H = np.asarray(matrices[key]) if matrices[key] is not None else None
            row, persons, residuals = measure_frame(
                key, ann, base / name, predictions[key], H, game
            )
            game_frames.append(row)
            game_people.extend(persons)
            game_errors.extend(residuals)
            stem = key.replace("/", "-")[:-4]
            med = "—" if row["median_m"] is None else f"{row['median_m']:.2f} m"
            line = (
                "—"
                if row["line_median_px"] is None
                else f"{row['line_median_px']:.2f} px"
            )
            sections.append(
                f'<section id="{stem}"><h2>{key}</h2><p>{html.escape(row["selected"])} · {html.escape(row["reason"])} · players matched {row["matched"]}/{row["visible"]} · position {med} · line {line} · <a href="../frames/{key}">Original image</a></p><img width="62%" src="{stem}-image.jpg"> <img width="36%" src="{stem}-pitch.png"></section>'
            )
        frames.extend(game_frames)
        people.extend(game_people)
        errors.extend(game_errors)
        summary["game_" + game] = aggregate(game_frames, game_people, game_errors)
    summary["overall"] = aggregate(frames, people, errors)
    (report / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    write_csv(report / "frames.csv", frames)
    write_csv(report / "players.csv", people)
    (report / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>M1 independent acceptance test</title><style>body{font:16px system-ui;margin:2em auto;max-width:1320px}section{padding:1em 0;border-top:1px solid #aaa}</style><h1>M1 independent acceptance test · 24 frames</h1><p>Cyan is labels, orange predictions. On the pitch map, hollow dots are player labels; filled dots and white connecting lines mark the predictions and errors of matched players. Without a mapping only the labels are shown.</p><p><a href="summary.json">Overall, per-match and near/far-half statistics</a> · <a href="frames.csv">Per-frame metrics</a> · <a href="players.csv">Per-player metrics</a></p>'
        + "".join(sections)
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
