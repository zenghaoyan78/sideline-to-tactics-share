"""Build an offline M3 viewer with GT and available RGB-only predictions.

Run from the repository root with the M0 sample and first-round reports present:
  python experiments/scene_snapshot.py
  python experiments/scene_snapshot.py --snapshots predictions/SceneSnapshot.json --out .runtime/m3-pred

The renderer reads only scene-snapshot/v1. The same JSON bundle, or a single
frame under its "frames" array, can carry M1 predictions. Foot positions and
visible-pitch vertices use the project's X-right, Y-far, Z-up metre coordinates.
"""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np

LIBRARY = "https://cdn.jsdelivr.net/npm/three@0.160.1/build/three.min.js"
DIGEST = "170c6789f43217c96b3170f4b42fafe135de7f7cd48497a4218f9757ee1d49fa"
SCHEMA = "scene-snapshot/v1"


def clip_polygon(vertices, plane):
    """Clip a convex world-plane polygon by a homogeneous image half-plane."""
    clipped = []
    for start, end in zip(vertices, vertices[1:] + vertices[:1]):
        a = np.dot(plane, [*start, 1.0])
        b = np.dot(plane, [*end, 1.0])
        if (a >= 0) != (b >= 0):
            clipped.append(start + (end - start) * a / (a - b))
        if b >= 0:
            clipped.append(end)
    return clipped


def pitch_footprint(H, width, height):
    """Clip the metric pitch to the positive-depth image frustum."""
    H = np.asarray(H, dtype=np.float64)
    if H.shape != (3, 3) or not np.isfinite(H).all():
        return None
    try:
        # The bottom-center pixel sees the grass in these sideline broadcasts.
        # Its inverse homogeneous denominator selects the visible side without GT.
        ground = np.linalg.solve(H, [width / 2, height - 1, 1])
    except np.linalg.LinAlgError:
        return None
    if abs(ground[2]) < 1e-9:
        return None
    u, v, w = H * np.sign(ground[2])
    poly = [np.array(p) for p in [(-52.5, -34), (52.5, -34), (52.5, 34), (-52.5, 34)]]
    for plane in [w, u, (width - 1) * w - u, v, (height - 1) * w - v]:
        poly = clip_polygon(poly, plane)
    if len(poly) < 3:
        return None
    return np.around(poly, 4).tolist()


def reference_visibility(people, image):
    """Estimate a display-only footprint from annotated raw foot correspondences."""
    xy, uv = [], []
    for person in people:
        pos = person.get("bbox_pitch_raw")
        if pos:
            xy.append([pos["x_bottom_middle"], -pos["y_bottom_middle"]])
            box = person["bbox_image"]
            uv.append([box["x_center"], box["y"] + box["h"]])
    if len(xy) < 6:
        return None, None
    xy = np.asarray(xy, np.float64)
    H, inliers = cv2.findHomography(xy, np.asarray(uv), cv2.RANSAC, 4.0)
    if H is None or inliers.sum() < max(6, len(xy) * 0.6):
        return None, None
    anchors = xy[inliers.ravel().astype(bool)]
    if cv2.contourArea(cv2.convexHull(anchors.astype(np.float32))) < 100:
        return None, None
    polygon = pitch_footprint(H, image["width"], image["height"])
    return polygon, "fitted from GT box bottoms and raw positions" if polygon else None


def gt_bundle(root, split="dev", manifest_path=None):
    manifest = json.loads((manifest_path or root / "split.json").read_text())
    frames = []
    for entry in manifest[split]:
        clip = entry["clip"]
        labels = json.loads((root / clip / "Labels-GameState.json").read_bytes())
        images = {im["file_name"]: im for im in labels["images"]}
        for n in entry["frames"]:
            name = f"{n:06d}.jpg"
            image = images[name]
            people = [
                a
                for a in labels["annotations"]
                if a["image_id"] == image["image_id"] and a.get("category_id") in (1, 2)
            ]
            polygon, evidence = reference_visibility(people, image)
            players = []
            for person in people:
                pos = person.get("bbox_pitch")
                if pos:
                    players.append(
                        {
                            "id": person["track_id"],
                            "team": person["attributes"]["team"],
                            "foot_xyz_m": [
                                pos["x_bottom_middle"],
                                -pos["y_bottom_middle"],
                                0.0,
                            ],
                        }
                    )
            frames.append(
                {
                    "frame_id": f"{clip}/{name}",
                    "split": split,
                    "timestamp_sec": (n - 1) / labels["info"]["frame_rate"],
                    "pitch_dims_m": [105, 68],
                    "position_source": "GT-labelled",
                    "camera": None,
                    "visible_pitch_xy_m": polygon,
                    "visibility_source": evidence,
                    "visible_player_count": len(people),
                    "players": players,
                }
            )
    return {"schema": SCHEMA, "frames": frames}


def projected_players(positions):
    """Convert sealed detections to in-pitch point glyphs using metric bounds only."""
    scenes = {}
    for frame_id, record in positions.items():
        people = []
        for index, xy in enumerate(record["foot_xy_m"] or []):
            if xy is None or not np.isfinite(xy).all():
                continue
            if abs(xy[0]) > 52.5 or abs(xy[1]) > 34:
                continue
            people.append(
                {
                    "id": index,
                    "level": "position",
                    "team": None,
                    "foot_xyz_m": [*xy, 0],
                    "bbox_xyxy": record["boxes"][index],
                }
            )
        scenes[frame_id] = people
    return scenes


def display_player(record):
    # Store the 17 COCO body joints. Full RTMW3D hands/face remain in the raw
    # M2 artifact. This view needs only the body, head proxy and both knees.
    keys = (
        "id",
        "team",
        "foot_xyz_m",
        "bbox_xyxy",
        "level",
        "yaw_deg",
        "head_direction_xyz",
        "knees_deg",
        "detail_weight",
    )
    player = {key: record[key] for key in keys if key in record}
    for key in ("joints_world_m", "joints_image_px"):
        if record.get(key):
            player[key] = record[key][:17]
    return player


def with_predictions(bundle, scene_file, camera_file, root):
    """Attach image-only predictions. The GT layer contributes only a frame key."""
    from PIL import Image

    scenes = json.loads(scene_file.read_bytes())
    if scenes and isinstance(next(iter(scenes.values())), dict):
        scenes = projected_players(scenes)
    homographies = json.loads(camera_file.read_bytes())
    diagnostics_file = camera_file.with_name("diagnostics.json")
    diagnostics = (
        json.loads(diagnostics_file.read_bytes()) if diagnostics_file.exists() else {}
    )
    names = {
        "native-camera": "native camera",
        "subset-recovery": "point-and-line subset estimate",
        "chalk-refined-plane": "M1 line-refined ground plane",
    }
    for frame in bundle["frames"]:
        key = frame["frame_id"]
        H = homographies.get(key)
        records = scenes.get(key)
        method = diagnostics.get(key, {}).get("selected")
        footprint = None
        image_size_px = None
        if H is not None and records is not None:
            with Image.open(root / key) as image:
                image_size_px = list(image.size)
                footprint = pitch_footprint(H, image.width, image.height)
        if records is None:
            status = "No prediction output for this frame yet."
        elif H is None:
            status = "Pitch calibration refused · " + str(
                diagnostics.get(key, {}).get("reason") or "no reliable ground mapping for this frame"
            )
        elif not records:
            status = "No players in this frame passed the prediction filter."
        else:
            status = None
        frame["prediction"] = {
            "position_source": "Vision-only predicted",
            "image_size_px": image_size_px,
            "visible_pitch_xy_m": footprint,
            "visibility_source": names.get(method, "M1 predicted ground mapping")
            if footprint
            else None,
            "calibration_method": method,
            "players": [display_player(p) for p in records]
            if records is not None and H is not None
            else [],
            "status": status,
        }
    return bundle


def audit_links(runtime, out, frame_id, image_root=None):
    # First-round audit images are optional when the next source supplies
    # scene snapshots without a matching SoccerNet frame.
    if not re.fullmatch(r"SNGS-[0-9]+/[0-9]+\.jpg", frame_id):
        return {}
    clip, name = frame_id.split("/")
    stem = f"{clip}-{Path(name).stem}"
    paths = {
        "original": (image_root or runtime / "gsr") / clip / name,
        "overlay": (runtime / "dev-report" / f"{stem}-overlay.jpg")
        if image_root is None
        else (runtime / "holdout/report" / f"{stem}-image.jpg"),
        "near": runtime / "dev-report" / f"{stem}-near.png",
        "far": runtime / "dev-report" / f"{stem}-far.png",
    }
    return {
        key: os.path.relpath(path, out) for key, path in paths.items() if path.is_file()
    }


def build(bundle, runtime, out, holdout_root=None):
    if bundle["schema"] != SCHEMA or not bundle["frames"]:
        raise ValueError(f"Expected a populated {SCHEMA} bundle")
    out.mkdir(parents=True, exist_ok=True)
    lib = out / "vendor/three.min.js"
    lib.parent.mkdir(exist_ok=True)
    cache = runtime / "m3/vendor/three.min.js"
    source = lib if lib.exists() else cache
    if source.exists():
        data = source.read_bytes()
    else:
        with urlopen(LIBRARY, timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Three.js checksum mismatch")
    if not lib.exists():
        lib.write_bytes(data)
    # File URLs cannot fetch local JSON in many browsers. Ship both reusable
    # JSON and an inline copy so the HTML opens directly without a server.
    encoded = json.dumps(bundle, ensure_ascii=False, allow_nan=False, indent=2)
    (out / "SceneSnapshot.json").write_text(encoded)
    metadata = {
        "assets": {
            f["frame_id"]: audit_links(
                runtime,
                out,
                f["frame_id"],
                (
                    holdout_root
                    if f.get("split") == "holdout"
                    else runtime / "m1-subsets" / f["split"] / "rgb"
                    if f.get("split") in ("independent", "extra")
                    else None
                ),
            )
            for f in bundle["frames"]
        },
        "report": os.path.relpath(runtime / "dev-report/index.html", out),
        "continuous": os.path.relpath(runtime / "continuous/index.html", out)
        if (runtime / "continuous/index.html").is_file()
        else None,
        "pose_report": os.path.relpath(runtime / "m2-match/review/index.html", out)
        if (runtime / "m2-match/review/index.html").is_file()
        else None,
        "holdout_report": os.path.relpath(runtime / "holdout/report/index.html", out)
        if (runtime / "holdout/report/index.html").is_file()
        else None,
        "stretch": os.path.relpath(runtime / "stretch/index.html", out),
    }
    template = Path(__file__).with_name("scene_viewer.html").read_text()
    html = template.replace("/*BUNDLE*/", encoded.replace("<", r"\u003c"))
    html = html.replace(
        "/*AUDIT*/", json.dumps(metadata, ensure_ascii=False).replace("<", r"\u003c")
    )
    (out / "index.html").write_text(html)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=Path(".runtime"))
    parser.add_argument("--out", type=Path, default=Path(".runtime/m3"))
    parser.add_argument(
        "--snapshots", type=Path, help="Use a saved scene-snapshot/v1 JSON bundle"
    )
    parser.add_argument(
        "--dev-scenes", type=Path, help="M1/M2 frame-to-player JSON from RGB inference"
    )
    parser.add_argument(
        "--dev-h", type=Path, help="Final Dev pitch-to-image homographies"
    )
    parser.add_argument(
        "--holdout-scenes",
        type=Path,
        help="Sealed Holdout positions.json or frame-to-player JSON",
    )
    parser.add_argument(
        "--holdout-h", type=Path, help="Locked Holdout pitch-to-image homographies"
    )
    parser.add_argument(
        "--holdout-root",
        type=Path,
        help="Holdout clip folders containing images and labels",
    )
    args = parser.parse_args()
    if not args.snapshots:
        # Keep the original entry point usable at every project stage. Add a
        # Holdout comparison only after its sealed predictions have been scored.
        dev_default = args.runtime / "m1-final/regression/scenes.json"
        dev_camera = args.runtime / "m1-final/regression/selected.json"
        if (
            not (args.dev_scenes or args.dev_h)
            and dev_default.is_file()
            and dev_camera.is_file()
        ):
            args.dev_scenes, args.dev_h = dev_default, dev_camera
        blind = args.runtime / "holdout"
        if (
            not (args.holdout_scenes or args.holdout_h)
            and (blind / "report/summary.json").is_file()
        ):
            args.holdout_scenes = blind / "positions.json"
            args.holdout_h = blind / "validated/selected.json"
            args.holdout_root = args.holdout_root or blind / "frames"
    if bool(args.dev_scenes) != bool(args.dev_h):
        parser.error("--dev-scenes and --dev-h must be passed together")
    if bool(args.holdout_scenes) != bool(args.holdout_h):
        parser.error("--holdout-scenes and --holdout-h must be passed together")
    if args.snapshots and (args.dev_scenes or args.holdout_scenes):
        parser.error("--snapshots already contains all scene layers")
    if args.snapshots:
        scenes = json.loads(args.snapshots.read_bytes())
    else:
        dev_root = args.runtime / "gsr"
        scenes = gt_bundle(dev_root)
        if args.dev_scenes:
            with_predictions(scenes, args.dev_scenes, args.dev_h, dev_root)
        for panel in ("independent", "extra"):
            panel_file = args.runtime / "m1-final" / panel / "bundle.json"
            if panel_file.is_file():
                scenes["frames"].extend(json.loads(panel_file.read_bytes())["frames"])
        if args.holdout_scenes:
            root = args.holdout_root or dev_root
            holdout = gt_bundle(root, "holdout", dev_root / "split.json")
            with_predictions(holdout, args.holdout_scenes, args.holdout_h, root)
            for frame in holdout["frames"]:
                frame["prediction"]["position_source"] = "Earlier blind-test predicted"
                if frame["prediction"]["calibration_method"] == "native-camera":
                    frame["prediction"]["visibility_source"] = "earlier native camera"
            scenes["frames"].extend(holdout["frames"])
    media_root = args.holdout_root or args.runtime / "holdout/frames"
    build(scenes, args.runtime, args.out, media_root)
