"""Recompute image-to-pitch maps using only labelled point and line subsets."""

import sys

import cv2
import numpy as np
from chalk_features import REPO
from dev_report import LINES, project, vertices
from game5_review import NAMES
from line_refinement import orientation
from subset_boundary import evidence

SHAPE = (540, 960)
T = np.array([[1 / 480, 0, -1], [0, 1 / 480, -270 / 480], [0, 0, 1.0]])
W = np.diag([1 / 52.5, 1 / 34, 1.0])
FULL = np.diag([2.0, 2.0, 1.0])
ARMS = ("subset", "inside", "full")
SCORE_MIN = 0.58
TIE_MARGIN = 0.028
MAX_DISAGREEMENT_M = 1.5


def observed(feature):
    sys.path.insert(0, str(REPO.resolve()))
    from utils.utils_calib import keypoint_world_coords_2D

    obs = {}
    raw = {}
    for sid, v in feature["lines"].items():
        i = int(sid)
        k = f"L{i}"
        xy = np.array([[v[f"x_{n}"] * 960, v[f"y_{n}"] * 540] for n in [1, 2]])
        raw[k] = xy.tolist()
        if i in NAMES and np.linalg.norm(xy[1] - xy[0]) >= 14:
            obs[k] = (vertices()[list(LINES[NAMES[i]])].astype(float), xy)
    for i in feature["direct_points"]:
        v = feature["points"][str(i)]
        k = f"P{i}"
        xy = np.array([[v["x"] * 960, v["y"] * 540]])
        raw[k] = xy.tolist()
        if i not in (12, 15, 16, 19) and 1 <= i <= len(keypoint_world_coords_2D):
            obs[k] = (np.array([keypoint_world_coords_2D[i - 1]]) * [1, -1], xy)
    return obs, raw


def equations(key, world, uv):
    pix = np.c_[uv, np.ones(len(uv))] @ T.T
    plane = np.c_[world, np.ones(len(world))] @ W.T
    if key.startswith("L"):
        line = np.cross(*plane)
        line /= np.linalg.norm(line[:2])
        return [np.outer(line, p).ravel() for p in pix]
    x, y = plane[0, :2]
    return [np.outer([1, 0, -x], pix[0]).ravel(), np.outer([0, 1, -y], pix[0]).ravel()]


def hypotheses(obs):
    lines = [k for k in obs if k[0] == "L"]
    pts = [k for k in obs if k[0] == "P"]
    eq = {k: equations(k, *v) for k, v in obs.items()}
    sets = [list(obs), lines, pts]
    for group in (lines, pts):
        sets.extend([k for k in group if k != omit] for omit in group)
    rng = np.random.default_rng(42)
    for _ in range(70):
        for group, n in [(list(obs), 6), (lines, 4), (pts, 5)]:
            if len(group) >= n:
                sets.append(rng.choice(group, n, replace=False).tolist())
    seen = set()
    for keys in sets:
        ids = tuple(sorted(keys))
        if len(ids) < 4 or ids in seen:
            continue
        seen.add(ids)
        A = np.concatenate([eq[k] for k in ids])
        _, s, vt = np.linalg.svd(A, full_matrices=len(A) == 8)
        if s[7] < s[0] * 1e-5:
            continue
        inverse = vt[-1].reshape(3, 3)
        if np.linalg.cond(inverse) > 1e6:
            continue
        H = np.linalg.inv(T) @ np.linalg.inv(inverse) @ W
        if abs(H[2, 2]) < 1e-5:
            continue
        H = H / H[2, 2]
        corners = (
            np.c_[[[-52.5, -34], [-52.5, 34], [52.5, 34], [52.5, -34]], np.ones(4)]
            @ H[2]
        )
        if np.min(corners) <= 0 or not orientation(H, SHAPE):
            continue
        yield list(ids), H


def line_error(uv, ends):
    a, b = ends
    v = b - a
    length = np.linalg.norm(v)
    if length < 1:
        return 1e4
    v = v / length
    along = (uv - a) @ v
    outside = np.maximum.reduce([-along, along - length, np.zeros(len(uv))])
    return float(np.mean(np.hypot((uv - a) @ [-v[1], v[0]], outside)))


def metrics(H, obs, distances, boundaries):
    kept = []
    errs = []
    paint = [[], []]
    coords = []
    inside_lines = []
    for key, (world, uv) in obs.items():
        ends = project(H, world)
        e = line_error(uv, ends) if key[0] == "L" else float(np.linalg.norm(uv - ends))
        errs.append(e)
        if e > 6:
            continue
        kept.append(key)
        coords.extend(uv)
        if key[0] == "P":
            continue
        a, b = ends
        v = b - a
        v = v / max(np.linalg.norm(v), 1e-7)
        span = (uv - a) @ v
        sample = np.linspace(a + span[0] * v, a + span[1] * v, 36)
        x, y = np.rint(sample).astype(int).T
        ok = (x >= 0) & (x < 960) & (y >= 0) & (y < 540)
        if ok.sum() < 10:
            continue
        for d, vals in zip(distances, paint, strict=True):
            vals.append(float(np.mean(d[y[ok], x[ok]] <= 3)))
        if paint[1][-1] >= 0.45:
            inside_lines.append(key)
    hull = (
        cv2.contourArea(cv2.convexHull(np.float32(coords))) / (960 * 540)
        if len(coords) > 2
        else 0.0
    )
    boundary_errors = []
    for idx, group in boundaries.items():
        ends = project(H, vertices()[list(LINES[NAMES[idx]])])
        samples = np.array(group["support_bins"])
        # Only evaluate the part of the candidate touchline visible within the pitch's finite extent.
        low, high = sorted(ends[:, 0])
        use = samples[(samples[:, 0] >= low) & (samples[:, 0] <= high)]
        if len(use) >= 6 and np.ptp(use[:, 0]) > 160:
            boundary_errors.append(line_error(use, ends))
    return {
        "kept": kept,
        "agreement": float(np.mean(np.exp(-np.array(errs) / 7))) if errs else 0.0,
        "paint": [float(np.mean(v)) if v else 0.0 for v in paint],
        "hull": hull,
        "boundary_errors": boundary_errors,
        "inside_lines": inside_lines,
    }


def ranking(row, arm):
    m = row["metrics"]
    j = int(arm != "subset")
    score = (
        0.56 * m["agreement"] + 0.34 * m["paint"][j] + 0.10 * min(1, m["hull"] / 0.16)
    )
    reasons = []
    if len(m["kept"]) < 5 or sum(k[0] == "L" for k in m["kept"]) < 2:
        reasons.append("not enough point and line support")
    if m["hull"] < 0.065:
        reasons.append("evidence concentrated in one area")
    if m["paint"][j] < 0.40:
        reasons.append("not enough line support on the grass")
    if arm == "full" and m["boundary_errors"]:
        e = max(m["boundary_errors"])
        score = 0.82 * score + 0.18 * np.exp(-e / 5)
        if e > 9:
            reasons.append("continuous boundary conflicts with the projection")
    if score < SCORE_MIN:
        reasons.append("consistency score too low")
    return float(score), reasons


def choose(pool, arm, feet):
    if not pool:
        return {"idx": None, "score": None, "reason": "no non-degenerate candidate", "accepted": False}
    ranks = [(i, *ranking(r, arm)) for i, r in enumerate(pool)]
    valid = sorted((r for r in ranks if not r[2]), key=lambda r: -r[1])
    i, s, why = valid[0] if valid else max(ranks, key=lambda r: r[1])
    if valid:
        probes = (
            np.asarray(feet, float).reshape(-1, 2) / 2
            if feet
            else np.array([[320, 350], [640, 350]])
        )
        x = project(np.linalg.inv(np.array(pool[i]["H"])), probes)
        for j, t, _ in valid[1:]:
            if s - t > TIE_MARGIN:
                break
            y = project(np.linalg.inv(np.array(pool[j]["H"])), probes)
            if np.median(np.linalg.norm(x - y, axis=1)) > MAX_DISAGREEMENT_M:
                why = ["near-tied solutions disagree on player positions"]
                break
    return {
        "idx": i,
        "score": s,
        "reason": "; ".join(why) if why else "subset passed",
        "accepted": not why,
    }


def search(image, boxes, feature):
    obs, raw = observed(feature)
    chalk, paint, top, bottom, boundaries = evidence(image, boxes)
    distances = [
        cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3) for mask in [chalk, paint]
    ]
    pool = []
    for keys, H in hypotheses(obs):
        m = metrics(H, obs, distances, boundaries)
        pool.append({"fit": keys, "H": H.tolist(), "metrics": m})
    feet = [[(b[0] + b[2]) / 2, b[3]] for b in boxes]
    picks = {a: choose(pool, a, feet) for a in ARMS}
    return {
        "raw": raw,
        "pool": pool,
        "picks": picks,
        "boundaries": boundaries,
        "edges": [top[::8].tolist(), bottom[::8].tolist()],
    }
