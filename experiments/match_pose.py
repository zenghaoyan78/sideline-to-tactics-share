"""Fuse pelvis-relative RTMW3D depth with a metric field camera; no labels in scene construction."""

import argparse
import json
from pathlib import Path

import numpy as np
from dev_report import project
from match_pose_job import ROOT


def read(path):
    return json.loads(path.read_text())


def normalized(vector):
    length = np.linalg.norm(vector)
    return vector / length if length > 1e-8 else np.zeros_like(vector)


def included_angle(a, b):
    return float(np.degrees(np.arccos(np.clip(normalized(a) @ normalized(b), -1, 1))))


def plane_camera(native, H, selected):
    """Use native K/R/t or recover a pose from corrected H and measured intrinsics."""
    if native is None or H is None:
        return None
    K = np.asarray(native["K"])
    if selected == "native-camera":
        return K, np.asarray(native["R"]), np.asarray(native["t"]).reshape(3)
    # Calibrated planar homography: columns are proportional to r1, r2 and t.
    A = np.linalg.solve(K, H)
    A *= 2 / (np.linalg.norm(A[:, 0]) + np.linalg.norm(A[:, 1]))
    if A[2, 2] < 0:
        A = -A
    r1, r2, t = A.T
    u, _, vt = np.linalg.svd(np.column_stack([r1, r2, np.cross(r1, r2)]))
    R = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    if (-R.T @ t)[2] <= 0:
        return None
    return K, R, t


def candidate(key_id, box, pose, H, camera):
    uv = np.asarray(pose["xy_px"])
    result = {
        "id": key_id,
        "team": None,
        "bbox_xyxy": box,
        "joints_image_px": uv.tolist(),
        "level": "position",
        "yaw_deg": None,
        "raw_yaw_deg": None,
        "joints_world_m": None,
        "head_direction_xyz": None,
        "detail_weight": 0.0,
        "head_ok": False,
        "knees_deg": None,
        "foot_xyz_m": None,
        "on_pitch": False,
    }
    if H is None:
        return result
    uvfoot = np.array([(box[0] + box[2]) / 2, box[3]])
    foot = np.r_[project(np.linalg.inv(H), [uvfoot])[0], 0.0]
    result.update(
        foot_xyz_m=foot.tolist(),
        on_pitch=bool(abs(foot[0]) <= 52.5 and abs(foot[1]) <= 34),
    )
    if camera is None:
        return result
    K, R, t = camera
    # Reject a physically inconsistent approximate decomposition at this player.
    foot_cam = R @ foot + t
    projected = K @ foot_cam
    if foot_cam[2] <= 0 or np.linalg.norm(projected[:2] / projected[2] - uvfoot) > max(
        12.0, 0.2 * (box[3] - box[1])
    ):
        return result
    rel = np.array(pose["relative_z"])
    # Absolute optical-axis depth from the estimated ground contact. Relative joint
    # differences survive subtraction of the mean ankle depth (arbitrary z origin).
    depth = foot_cam[2] + rel - np.mean(rel[[15, 16]])
    if depth.min() <= 0:
        return result
    rays = np.linalg.solve(K, np.c_[uv, np.ones(len(uv))].T).T
    world = (rays * depth[:, None] - t) @ R
    world[:, :2] += foot[:2] - world[[15, 16], :2].mean(axis=0)
    world[:, 2] -= world[[15, 16], 2].min()
    lateral = (world[5] - world[6] + world[11] - world[12]) / 2
    up = (world[5] + world[6] - world[11] - world[12]) / 2
    forward = normalized(np.cross(lateral, up))
    yaw = float(np.degrees(np.arctan2(forward[1], forward[0])) % 360)
    result["raw_yaw_deg"] = yaw
    peak = np.array(pose["peak"])
    core = [5, 6, 11, 12]
    height = box[3] - box[1]
    conf_xy = np.min(peak[:2], axis=0)
    heading_ok = (
        height >= 36
        and np.median(conf_xy[core]) >= 0.35
        and np.median(peak[2, core]) >= 0.09
        and np.linalg.norm(lateral) > 0.10
        and np.linalg.norm(forward[:2]) > 0.5
    )
    if not heading_ok:
        return result
    result.update(yaw_deg=yaw, level="heading")
    head = world[0] - (world[3] + world[4]) / 2
    head_ok = (
        np.min(conf_xy[[0, 3, 4]]) >= 0.42
        and np.min(peak[2, [0, 3, 4]]) >= 0.08
        and np.linalg.norm(head) > 0.04
    )
    legs = [11, 12, 13, 14, 15, 16]
    detail = float(
        np.clip((height - 45) / 50, 0, 1) * np.clip(np.min(conf_xy[legs]) / 0.55, 0, 1)
    )
    knees = [
        included_angle(world[h] - world[k], world[a] - world[k])
        for h, k, a in [(11, 13, 15), (12, 14, 16)]
    ]
    result.update(head_ok=bool(head_ok), detail_weight=detail, knees_deg=knees)
    if head_ok:
        result["head_direction_xyz"] = normalized(head).tolist()
    if height >= 75 and detail >= 0.45 and np.median(peak[2, legs]) >= 0.09:
        result.update(level="skeleton", joints_world_m=world.tolist())
    return result


def fuse(poses, matrices, cameras, diagnostics):
    scenes = {}
    for key, H in matrices.items():
        matrix = None if H is None else np.asarray(H)
        camera = plane_camera(cameras[key], matrix, diagnostics[key]["selected"])
        p = poses[key]
        if len(p["boxes"]) != len(p["poses"]):
            raise ValueError(key)
        scenes[key] = [
            candidate(i, b, pose, matrix, camera)
            for i, (b, pose) in enumerate(zip(p["boxes"], p["poses"]))
        ]
    return scenes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", action="store_true")
    parser.add_argument("--poses", type=Path, default=ROOT / "poses.json")
    args = parser.parse_args()
    validated = (
        ROOT / "sequence-validated" if args.sequence else Path(".runtime/validated")
    )
    fit = ROOT / "sequence-fit" if args.sequence else Path(".runtime/specialist")
    scenes = fuse(
        read(args.poses),
        read(validated / "selected.json"),
        read(fit / "pnl-cameras.json"),
        read(validated / "diagnostics.json"),
    )
    tag = "sequence" if args.sequence else "dev"
    (ROOT / (tag + "-detections.json")).write_text(json.dumps(scenes, allow_nan=False))
    (ROOT / (tag + "-scenes.json")).write_text(
        json.dumps(
            {k: [p for p in v if p["on_pitch"]] for k, v in scenes.items()},
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
