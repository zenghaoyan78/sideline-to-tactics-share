"""Dev experiment: register planar pitch markings to observed chalk on the RGB frame."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from dev_report import LINES, calibration, project, vertices
from scipy.optimize import least_squares
from scipy.spatial import cKDTree


def sample_markings():
    """Return densely sampled finite markings with metric tangents and identities."""
    strokes = []
    points = vertices()
    for name, (i, j) in LINES.items():
        start, end = points[[i, j]]
        length = np.linalg.norm(end - start)
        strokes.append((name, np.linspace(start, end, int(length / 0.25) + 1)))
    theta = np.linspace(0, 2 * np.pi, 340)
    circle = 9.15 * np.c_[np.cos(theta), np.sin(theta)]
    strokes.append(("Circle central", circle))
    for cx in [-41.5, 41.5]:
        shifted = circle + [cx, 0.0]
        arc = shifted[np.abs(shifted[:, 0]) < 36.0]
        # Restore angular continuity for the left penalty arc, which crosses angle zero.
        arc = arc[np.argsort(arc[:, 1])]
        strokes.append((f"Arc {cx}", arc))
    world = np.concatenate([stroke for _, stroke in strokes])
    tangent = np.concatenate([np.gradient(stroke, axis=0) for _, stroke in strokes])
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-7)
    groups = np.repeat(np.arange(len(strokes)), [len(s) for _, s in strokes])
    return world, tangent, groups


WORLD, TANGENT, GROUP = sample_markings()


def chalk_evidence(image, boxes, scale):
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    b, g, r = cv2.split(small.astype(np.float32))
    turf = ((g > r * 1.04) & (g > b * 1.22) & (g > 36)).astype(np.uint8)
    turf = cv2.morphologyEx(turf, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    contours, _ = cv2.findContours(turf, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    field = np.zeros_like(turf)
    if contours:
        cv2.drawContours(field, [max(contours, key=cv2.contourArea)], -1, 1, -1)
    # Blue channel locally brightens on white paint even under stadium lighting.
    blue = small[:, :, 0]
    contrast = cv2.morphologyEx(
        blue, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    )
    mask = ((contrast >= 12) & (field != 0) & (b >= 0.39 * g)).astype(np.uint8)
    for box in boxes:
        x1, y1, x2, y2 = np.round(scale * np.array(box)).astype(int)
        cv2.rectangle(mask, (x1 - 1, y1 - 1), (x2 + 1, y2 + 1), 0, -1)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    size = stats[:, cv2.CC_STAT_AREA]
    length = stats[:, [cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT]].max(axis=1)
    keep = (size >= 18) & (length >= 18)
    keep[0] = False
    mask = keep[labels].astype(np.uint8)
    yy, xx = np.nonzero(mask)
    return mask, np.c_[xx, yy]


def visible(H, shape):
    xy = project(H, WORLD)
    h, w = shape
    return (xy[:, 0] >= 2) & (xy[:, 0] < w - 2) & (xy[:, 1] >= 2) & (xy[:, 1] < h - 2)


def grid_parameters(H, wh):
    """Eight image-space displacements at a fixed, well-scaled interior quadrilateral."""
    w, h = wh
    anchors = np.float32(
        [
            [0.15 * w, 0.35 * h],
            [0.85 * w, 0.35 * h],
            [0.85 * w, 0.92 * h],
            [0.15 * w, 0.92 * h],
        ]
    )
    return anchors, project(np.linalg.inv(H), anchors)


def update_homography(H, world, target, normals, shape, sigma):
    """Solve a robust point-to-normal update. The weak anchor prior stabilizes extrapolation."""
    anchors, fixed = grid_parameters(H, shape[::-1])
    corners = np.c_[fixed, np.ones(4)]
    w = np.c_[world, np.ones(len(world))]
    # Optimize the initial homography in normalized image coordinates to avoid
    # finite differencing through OpenCV's float32 four-point solver.
    height, width = shape
    S = np.array([[width / 2, 0, width / 2], [0, height / 2, height / 2], [0, 0, 1.0]])
    invS = np.linalg.inv(S)
    local = (invS @ H @ w.T).T
    corner_local = (invS @ H @ corners.T).T

    def transform(p, arr):
        T = np.eye(3) + np.r_[p, 0.0].reshape(3, 3)
        mapped = arr @ T.T @ S.T
        return mapped[:, :2] / mapped[:, 2:3]

    def residual(p):
        error = (transform(p, local) - target) * normals
        prior = (transform(p, corner_local) - anchors).ravel() * 0.4
        return np.r_[error.sum(axis=1), prior]

    result = least_squares(
        residual, np.zeros(8), loss="soft_l1", f_scale=sigma, max_nfev=18
    )
    new = S @ (np.eye(3) + np.r_[result.x, 0.0].reshape(3, 3)) @ invS @ H
    return new / new[2, 2]


def match_lines(H, pixels, shape, radius):
    ids = np.flatnonzero(visible(H, shape))
    if len(ids) < 15:
        return None
    xy = project(H, WORLD[ids])
    tip = project(H, WORLD[ids] + 0.1 * TANGENT[ids])
    tangent = tip - xy
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-7)
    normals = np.c_[-tangent[:, 1], tangent[:, 0]]
    # Assign observed chalk to the nearest finite projected marking.
    dist, ix = cKDTree(xy).query(pixels)
    close = dist < radius
    ix = ix[close]
    if len(ix) < 40:
        return None
    pts = pixels[close]
    # Equalize projected samples across line widths, so painted spectators and
    # broad boundary stripes cannot drown out independent, shorter markings.
    indices, inverse = np.unique(ix, return_inverse=True)
    counts = np.bincount(inverse)
    centers = np.stack(
        [np.bincount(inverse, weights=pts[:, d]) / counts for d in (0, 1)], axis=1
    )
    return WORLD[ids[indices]], centers, normals[indices]


def fit(H, pixels, shape):
    for radius in [48.0, 34.0, 24.0, 16.0, 11.0, 8.0, 6.0, 4.0, 3.0]:
        match = match_lines(H, pixels, shape, radius)
        if match is None:
            break
        H = update_homography(H, *match, shape, max(1.0, radius / 6))
    return H


def orientation(H, shape):
    h, w = shape
    center = project(np.linalg.inv(H), [[w / 2, h * 0.67]])[0]
    p, x, y = project(H, [center, center + [1.0, 0.0], center + [0.0, 1.0]])
    east = x - p
    north = y - p
    return east[0] > 0 and north[1] < 0 and east[0] * north[1] - east[1] * north[0] < 0


def evidence_score(H, observed, mask):
    ids = np.flatnonzero(visible(H, mask.shape))
    if len(ids) < 15 or not orientation(H, mask.shape):
        return 0.0, 0, 0.0
    xy = project(H, WORLD[ids])
    distances = observed.query(xy)[0]
    near = distances < 4
    groups = sum(
        np.count_nonzero(near & (GROUP[ids] == g)) >= 8 for g in np.unique(GROUP[ids])
    )
    # Per-stroke mean prevents a single long aligned touchline winning on its own.
    supports = [
        np.mean(np.exp(-distances[GROUP[ids] == g] / 3))
        for g in np.unique(GROUP[ids])
        if np.count_nonzero(GROUP[ids] == g) >= 12
    ]
    spread = 0.0
    if near.sum() >= 3:
        spread = cv2.contourArea(cv2.convexHull(np.float32(xy[near]))) / mask.size
    return float(np.mean(supports)) if supports else 0.0, int(groups), float(spread)


# Dev operating point. Distances are expressed on an internal 960px-wide image.
# It is frozen for subsequent holdout use, not a calibrated probability.
MIN_SUPPORT = 0.50
MIN_GROUPS = 3
MIN_SPREAD = 0.024


def candidates_for_seed(seed, name, pixels, mask, tree, scale, refine):
    scale_matrix = np.diag([scale, scale, 1.0])
    H = scale_matrix @ np.asarray(seed, dtype=float)
    if not np.all(np.isfinite(H)) or np.linalg.matrix_rank(H) != 3:
        return []
    variants = [("raw", H)]
    if refine and orientation(H, mask.shape):
        variants.append(("refined", fit(H, pixels, mask.shape)))
    candidates = []
    for method, matrix in variants:
        score, groups, spread = evidence_score(matrix, tree, mask)
        candidates.append(
            {
                "source": name + "-" + method,
                "score": score,
                "groups": groups,
                "spread": spread,
                "orientation_ok": bool(orientation(matrix, mask.shape)),
                "H": (np.linalg.inv(scale_matrix) @ matrix).tolist(),
            }
        )
    return candidates


def decision(candidates, shape):
    if not candidates:
        return None, "no valid calibration seed"
    best = max(candidates, key=lambda c: c["score"])
    if not best["orientation_ok"]:
        return None, "inconsistent with near-touchline camera convention"
    if (
        best["groups"] < MIN_GROUPS
        or best["score"] < MIN_SUPPORT
        or best["spread"] < MIN_SPREAD
    ):
        return None, "insufficient distributed line support"
    # Two similarly supported, geometrically incompatible solutions are ambiguous.
    h, w = shape
    probes = [[x * w, y * h] for x in (0.25, 0.5, 0.75) for y in (0.55, 0.8)]
    primary = project(np.linalg.inv(best["H"]), probes)
    for other in candidates:
        if other is best or other["score"] < max(MIN_SUPPORT, best["score"] - 0.06):
            continue
        other_xy = project(np.linalg.inv(other["H"]), probes)
        if np.median(np.linalg.norm(primary - other_xy, axis=1)) > 10:
            return None, "competing mappings disagree on pitch positions"
    return best, "accepted"


def assess_seeds(image, boxes, seeds, refine):
    scale = 960.0 / image.shape[1]
    mask, pixels = chalk_evidence(image, boxes, scale)
    if len(pixels) < 100:
        return None, [], "insufficient chalk", mask
    tree = cKDTree(pixels)
    candidates = []
    for name, H in seeds:
        if H is not None:
            candidates.extend(
                candidates_for_seed(H, name, pixels, mask, tree, scale, refine)
            )
    best, reason = decision(candidates, image.shape[:2])
    return best, candidates, reason, mask


def assess_mapping(image_bgr, boxes, H, refine=False):
    """Score or refine an external world (+Y away) to full-image homography.

    boxes are detected person xyxy rectangles in original pixels. H is null
    upon rejection; candidates retain raw and optional refined estimates.
    """
    best, candidates, reason, _ = assess_seeds(
        image_bgr, boxes, [("external", H)], refine
    )
    return {
        "H": best["H"] if best else None,
        "reason": reason,
        "candidates": candidates,
    }


def infer(image, pred):
    seeds = [
        (name, calibration(obs))
        for name, obs in [("letterbox", pred), ("stretch", pred["stretch"])]
    ]
    return assess_seeds(image, pred["boxes"], seeds, refine=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions", type=Path, default=Path(".runtime/kaggle-v2/predictions.json")
    )
    parser.add_argument("--frames", type=Path, default=Path(".runtime/gsr"))
    parser.add_argument("--out", type=Path, default=Path(".runtime/line-refine"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    result = {}
    predictions = json.loads(args.predictions.read_text())
    for key, pred in predictions.items():
        image = cv2.imread(str(args.frames / key))
        best, candidates, reason, mask = infer(image, pred)
        result[key] = {
            "H": best["H"] if best else None,
            "source": best["source"] if best else None,
            "reason": reason,
            "candidates": candidates,
        }
        cv2.imwrite(str(args.out / (key.replace("/", "-") + ".mask.png")), mask * 255)
        print(
            key,
            reason,
            [
                (c["source"], round(c["score"], 2), c["groups"], round(c["spread"], 2))
                for c in candidates
            ],
            flush=True,
        )
    (args.out / "results.json").write_text(json.dumps(result, indent=2))
    (args.out / "homographies.json").write_text(
        json.dumps({key: row["H"] for key, row in result.items()})
    )


if __name__ == "__main__":
    main()
