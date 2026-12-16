"""Evaluate the preselected ASPset-510 probe on its 12 directly shared limb joints."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import ezc3d
import numpy as np
from pose_benchmark_data import BASE

# COCO 5..16, with exact matches to ASPset C3D POINT:LABELS.
COMMON = [
    f"{side}_{joint}"
    for joint in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")
    for side in ("left", "right")
]


def backproject(uv, relative_z, root_mm, K):
    rays = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K).T
    depths = root_mm + (relative_z - relative_z[6:8].mean()) * 1000
    return rays * depths[:, None]


def aligned_error_mm(pred, truth):
    a = pred - pred.mean(axis=0)
    b = truth - truth.mean(axis=0)
    U, s, Vt = np.linalg.svd(a.T @ b)
    signs = np.array([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    rotation = (U * signs) @ Vt
    scale = np.dot(s, signs) / np.sum(a * a)
    return np.linalg.norm(scale * a @ rotation - b, axis=1).mean()


def heading(joints, world_from_camera):
    # Cross left-minus-right and hips-to-shoulders in the source right-handed coordinates.
    lateral = (joints[0] - joints[1] + joints[6] - joints[7]) / 2
    up = joints[:2].mean(axis=0) - joints[6:8].mean(axis=0)
    front = world_from_camera @ np.cross(lateral, up)
    length = np.linalg.norm(front)
    horizontal = np.linalg.norm(front[[0, 2]])
    if length < 1e-8 or horizontal / length < 0.20:
        return None
    return float(np.degrees(np.arctan2(front[0], front[2])))


def wrapped_error(a, b):
    return None if a is None or b is None else abs((a - b + 180) % 360 - 180)


def knee_angles(joints):
    thigh = joints[6:8] - joints[8:10]
    shin = joints[10:12] - joints[8:10]
    cosine = np.sum(thigh * shin, axis=1) / (
        np.linalg.norm(thigh, axis=1) * np.linalg.norm(shin, axis=1)
    )
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def gallery_image(name, index, box, truth, estimate, prediction_dir, metrics):
    raw = prediction_dir / f"{name}-{index}.jpg"
    image = cv2.imread(str(raw))
    if image is None:
        raise FileNotFoundError(raw)
    origin = np.rint(box[:2]).clip(min=0)
    for points, color in [(truth, (241, 223, 75)), (estimate, (54, 147, 255))]:
        coords = np.rint(points - origin).astype(int)
        for a, b in [
            (0, 1),
            (6, 7),
            (0, 6),
            (1, 7),
            (0, 2),
            (2, 4),
            (1, 3),
            (3, 5),
            (6, 8),
            (8, 10),
            (7, 9),
            (9, 11),
        ]:
            cv2.line(image, tuple(coords[a]), tuple(coords[b]), color, 2, cv2.LINE_AA)
    filename = f"{name}-{index}-overlay.jpg"
    cv2.imwrite(str(BASE / filename), image)
    error = metrics["yaw_error_deg"]
    label = "undefined" if error is None else f"{error:.1f}°"
    return f'<figure><img src="{filename}"><figcaption>{name} · frame {index}<br>Heading error {label} · PA-MPJPE {metrics["pa_mpjpe_mm"]:.1f} mm</figcaption></figure>'


def aggregate(rows):
    yaw = np.array([r["yaw_error_deg"] for r in rows if r["yaw_error_deg"] is not None])
    nonflip = yaw[yaw <= 90]
    extreme = yaw >= 150
    return {
        "poses": len(rows),
        "yaw_valid": len(yaw),
        "opposite_hemisphere_count": int(np.count_nonzero(yaw > 90)),
        "opposite_hemisphere_pct": float(np.mean(yaw > 90) * 100) if len(yaw) else None,
        "within_30deg_of_180_count": int(extreme.sum()),
        "within_30deg_of_180_pct": float(extreme.mean() * 100) if len(yaw) else None,
        "nonflip_yaw_median_deg": float(np.median(nonflip)) if len(nonflip) else None,
        "nonflip_yaw_mae_deg": float(nonflip.mean()) if len(nonflip) else None,
        "yaw_median_deg": float(np.median(yaw)) if len(yaw) else None,
        "yaw_p90_deg": float(np.percentile(yaw, 90)) if len(yaw) else None,
        "mean_knee_angle_abs_error_deg": float(
            np.mean([r["knee_angle_abs_error_deg"] for r in rows])
        ),
        "pa_mpjpe_mm": float(np.mean([r["pa_mpjpe_mm"] for r in rows])),
        "mean_joint_2d_error_px": float(
            np.mean([r["mean_joint_2d_error_px"] for r in rows])
        ),
    }


def evaluate(prediction_dir):
    root = BASE / "ASPset-510/test"
    panel = json.loads((BASE / "panel.json").read_text())
    preds = json.loads((prediction_dir / "predictions.json").read_text())
    rows = []
    gallery = []
    for record in panel:
        subject = record["subject"]
        name = record["key"]
        camera = json.loads(
            (
                root / "cameras" / subject / f"{subject}-{record['camera']}.json"
            ).read_text()
        )
        K = np.array(camera["intrinsic_matrix"]).reshape(3, 4)[:, :3]
        E = np.array(camera["extrinsic_matrix"]).reshape(4, 4)
        world_from_camera = E[:3, :3].T
        source = ezc3d.c3d(
            str(root / "joints_3d" / subject / f"{subject}-{record['clip']}.c3d")
        )
        meta = source["parameters"]["POINT"]
        if (
            meta["UNITS"]["value"] != ["mm"]
            or source["header"]["points"]["first_frame"] != 0
        ):
            raise ValueError(f"Unsupported C3D units or start frame: {name}")
        order = [meta["LABELS"]["value"].index(label) for label in COMMON]
        world = np.asarray(source["data"]["points"])[:3, order, :].transpose(2, 1, 0)
        if len(world) != record["length"]:
            raise ValueError(f"3D and boxes are not synchronized: {name}")
        for i, box in zip(record["frames"], record["boxes"], strict=True):
            key = f"{name}/{i}"
            prediction = preds[key]
            truth = world[i] @ E[:3, :3].T + E[:3, 3]
            proj = truth @ K.T
            gt_uv = proj[:, :2] / proj[:, 2:]
            uv = np.asarray(prediction["xy_px"])[5:17]
            z = np.asarray(prediction["relative_z"])[5:17]
            if (
                not np.isfinite(np.r_[truth.ravel(), uv.ravel(), z]).all()
                or min(truth[:, 2]) <= 0
            ):
                raise ValueError(f"Invalid pose for {key}")
            x1, y1, x2, y2 = box
            inside = (
                (gt_uv[:, 0] >= x1)
                & (gt_uv[:, 0] <= x2)
                & (gt_uv[:, 1] >= y1)
                & (gt_uv[:, 1] <= y2)
            )
            gt_heading = heading(truth, world_from_camera)
            # The 1.7 m box-height proxy is intentionally fixed before evaluation.
            for method, root_depth in [
                ("height_prior", K[1, 1] * 1700 / (y2 - y1)),
                ("gt_root", truth[6:8, 2].mean()),
            ]:
                pred = backproject(uv, z, root_depth, K)
                yaw = heading(pred, world_from_camera)
                rows.append(
                    {
                        "key": key,
                        "subject": subject,
                        "camera": record["camera"],
                        "clip": record["clip"],
                        "depth_method": method,
                        "root_mm": float(root_depth),
                        "bbox_height_px": y2 - y1,
                        "inside_box_joints": int(inside.sum()),
                        "gt_yaw_deg": gt_heading,
                        "pred_yaw_deg": yaw,
                        "yaw_error_deg": wrapped_error(gt_heading, yaw),
                        "pa_mpjpe_mm": float(aligned_error_mm(pred, truth)),
                        "knee_angle_abs_error_deg": float(
                            np.abs(knee_angles(pred) - knee_angles(truth)).mean()
                        ),
                        "mean_joint_2d_error_px": float(
                            np.linalg.norm(uv - gt_uv, axis=1).mean()
                        ),
                    }
                )
                if (
                    method == "height_prior"
                    and i == record["frames"][len(record["frames"]) // 2]
                ):
                    gallery.append(
                        gallery_image(name, i, box, gt_uv, uv, prediction_dir, rows[-1])
                    )
    if len(rows) != 2 * len(preds) or len(rows) != 2 * sum(
        len(c["frames"]) for c in panel
    ):
        raise ValueError("Evaluation set differs from fixed panel")
    with (BASE / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"prediction_source": str(prediction_dir / "predictions.json")}
    for method in ["height_prior", "gt_root"]:
        subset = [r for r in rows if r["depth_method"] == method]
        summary[method] = {
            "all": aggregate(subset),
            "cameras": {
                c: aggregate([r for r in subset if r["camera"] == c])
                for c in ["left", "mid", "right"]
            },
        }
    summary["mean_gt_joint_inside_official_box_fraction"] = float(
        np.mean([r["inside_box_joints"] / 12 for r in rows])
    )
    (BASE / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    (BASE / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>ASPset-510 pose check</title><style>body{max-width:1200px;margin:2rem auto;font:16px system-ui}figure{display:inline-block;margin:.6rem}img{height:270px;max-width:350px;object-fit:contain}a{margin-right:1rem}</style><h1>ASPset-510 test-set pose check</h1><p>Each test clip shows the 5th of its 8 sampled moments. Cyan is the official 3D joints reprojected with the camera parameters, orange the RTMW3D prediction. Images are cropped to the official person box.</p><p><a href="metrics.csv">Per-frame metrics</a><a href="summary.json">Breakdown summary</a><a href="panel.json">Sample list</a></p>'
        + "".join(gallery)
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-dir", type=Path, default=BASE / "output")
    evaluate(parser.parse_args().prediction_dir)
