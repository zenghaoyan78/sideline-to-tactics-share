"""Fit PnLCalib cameras locally from its RGB-only normalized point/line predictions.

Fetch the pinned upstream code into .runtime/specialist/PnLCalib beforehand.
The GPU job supplies landmarks.json. This entry point never reads annotations.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def projective_camera(camera):
    """Convert the official +Y-near, +Z-down pitch into our +Y-far, +Z-up frame."""
    rotation = np.asarray(camera["rotation_matrix"])
    center = np.asarray(camera["position_meters"])
    x0, y0 = camera["principal_point"]
    intrinsics = np.array(
        [
            [camera["x_focal_length"], 0, x0],
            [0, camera["y_focal_length"], y0],
            [0, 0, 1],
        ]
    )
    basis = np.diag([1.0, -1.0, -1.0])
    r = rotation @ basis
    t = -rotation @ center
    projection = intrinsics @ np.column_stack((r, t))
    h = projection[:, [0, 1, 3]]
    if not np.isfinite(h).all() or np.linalg.matrix_rank(h) < 3 or abs(h[2, 2]) < 1e-9:
        raise ValueError("Degenerate ground projection")
    return {
        "K": intrinsics.tolist(),
        "R": r.tolist(),
        "t": t.tolist(),
        "camera_center": (basis @ center).tolist(),
        "H": (h / h[2, 2]).tolist(),
    }


def fit_camera(features, calib_type, refine_lines):
    width, height = features["size"]
    calib = calib_type(iwidth=width, iheight=height, denormalize=True)
    # Upstream denormalization multiplies dictionary values in place.
    points = {int(k): dict(v) for k, v in features["points"].items()}
    lines = {int(k): dict(v) for k, v in features["lines"].items()}
    calib.update(points, lines)
    result = calib.heuristic_voting(refine_lines=refine_lines)
    if result is None:
        return None
    return dict(
        projective_camera(result["cam_params"]),
        fit_error_px=result["rep_err"],
        mode=result["mode"],
        ransac=result["use_ransac"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(".runtime/specialist")
    parser.add_argument("--source", type=Path, default=root / "PnLCalib")
    parser.add_argument("--features", type=Path, default=root / "landmarks.json")
    parser.add_argument("--out", type=Path, default=root)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source.resolve()))
    from utils.utils_calib import FramebyFrameCalib

    args.out.mkdir(parents=True, exist_ok=True)
    predictions = json.loads(args.features.read_text())
    for name, refine in [("points", False), ("pnl", True)]:
        cameras = {}
        failures = {}
        for frame, features in predictions.items():
            cv2.setRNGSeed(0)
            try:
                cameras[frame] = fit_camera(features, FramebyFrameCalib, refine)
            except (ValueError, np.linalg.LinAlgError, cv2.error) as error:
                cameras[frame] = None
                failures[frame] = str(error)
        (args.out / f"{name}-cameras.json").write_text(
            json.dumps(cameras, indent=2, allow_nan=False)
        )
        transforms = {
            frame: values["H"] if values else None for frame, values in cameras.items()
        }
        (args.out / f"{name}-homographies.json").write_text(
            json.dumps(transforms, indent=2, allow_nan=False)
        )
        print(
            name,
            sum(h is not None for h in transforms.values()),
            "/",
            len(transforms),
            "exceptions",
            failures,
        )


if __name__ == "__main__":
    main()
