"""Experimental registration gate with local turf support and bounded image motion."""

import cv2
import numpy as np
from line_refinement import (
    MIN_GROUPS,
    MIN_SPREAD,
    MIN_SUPPORT,
    WORLD,
    chalk_evidence,
    evidence_score,
    match_lines,
    orientation,
    project,
    update_homography,
    visible,
)
from scipy.spatial import cKDTree


def turf_interior(image, chalk):
    """Retain chalk inside the main region with grass-like local colour and texture."""
    h, w = chalk.shape
    bgr = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    b, g, r = cv2.split(bgr)
    green = (g > 1.04 * r) & (g > 1.22 * b) & (g > 36)
    # Use central turf colours to exclude signage with a different green hue.
    central = np.zeros_like(green)
    central[h // 3 : 4 * h // 5, w // 6 : 5 * w // 6] = True
    sample = green & central
    if sample.sum() < 100:
        return np.zeros_like(chalk)
    fractions = bgr / np.maximum(bgr.sum(axis=2, keepdims=True), 1)
    colour = np.median(fractions[sample], axis=0)
    grass = green & (np.linalg.norm(fractions - colour, axis=2) < 0.105)
    density = cv2.boxFilter(grass.astype(np.float32), -1, (23, 23))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        (density >= 0.57).astype(np.uint8)
    )
    if n <= 1:
        return np.zeros_like(chalk)
    region = labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return chalk * region.astype(np.uint8)


def guarded(image, boxes, seed, line_count, *, interior=True, bounded=True):
    if seed is None:
        return None, "no camera"
    scale = 960 / image.shape[1]
    S = np.diag([scale, scale, 1.0])
    H = S @ np.asarray(seed)
    mask, _ = chalk_evidence(image, boxes, scale)
    if interior:
        mask = turf_interior(image, mask)
    pixels = np.column_stack(np.nonzero(mask))[:, ::-1]
    if len(pixels) < 100 or not orientation(H, mask.shape):
        return None, "insufficient chalk or orientation"
    tree = cKDTree(pixels)
    score, groups, spread = evidence_score(H, tree, mask)

    def accepted(score, groups, spread):
        return score >= MIN_SUPPORT and groups >= MIN_GROUPS and spread >= MIN_SPREAD

    if accepted(score, groups, spread):
        return seed, "native-camera"
    if bounded and (score < 0.40 or line_count < 2):
        return None, "weak seed or sparse labelled lines"
    adjusted = H.copy()
    probes = WORLD[visible(H, mask.shape)]
    for radius in [6, 4, 3] if bounded else [48, 34, 24, 16, 11, 8, 6, 4, 3]:
        matches = match_lines(adjusted, pixels, mask.shape, radius)
        if matches is None:
            break
        adjusted = update_homography(
            adjusted, *matches, mask.shape, max(1.0, radius / 6)
        )
        if (
            bounded
            and np.max(
                np.linalg.norm(project(adjusted, probes) - project(H, probes), axis=1)
            )
            > 6
        ):
            return None, "shift exceeds six working pixels"
    if orientation(adjusted, mask.shape) and accepted(
        *evidence_score(adjusted, tree, mask)
    ):
        return (np.linalg.inv(S) @ adjusted).tolist(), "chalk-refined-plane"
    return None, "insufficient distributed line support"


def confirm_native(image, boxes, seed, lines):
    """Check a native high-threshold camera against independent lower-threshold lines.

    Both endpoint agreement and visible paint along the predicted finite segments
    are required. This check never changes the estimated camera.
    """
    from utils.utils_calib import line_world_coords_3D

    if seed is None or len(lines) < 3:
        return False
    h, w = image.shape[:2]
    scale = 960 / w
    matrix = np.diag([scale, scale, 1.0]) @ np.asarray(seed)
    chalk, _ = chalk_evidence(image, boxes, scale)
    mask = turf_interior(image, chalk)
    if not orientation(matrix, mask.shape) or not mask.any():
        return False
    distance = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
    supported = []
    directions = []
    for number, line in lines.items():
        pitch = np.array(line_world_coords_3D[int(number) - 1])
        if np.any(pitch[:, 2]):
            continue
        metric = (pitch[:, :2] - [52.5, 34]) * [1, -1]
        a, b = project(matrix, metric)
        v = b - a
        length = np.linalg.norm(v)
        if length < 1:
            continue
        v /= length
        normal = np.array([-v[1], v[0]])
        obs = np.array(
            [[line[f"x_{i}"] * w * scale, line[f"y_{i}"] * h * scale] for i in [1, 2]]
        )
        along = (obs - a) @ v
        if (
            np.linalg.norm(obs[1] - obs[0]) < 30
            or np.any(along < -6)
            or np.any(along > length + 6)
        ):
            continue
        if np.max(np.abs((obs - a) @ normal)) > 5:
            continue
        xy = np.linspace(a + along[0] * v, a + along[1] * v, 48)
        ix, iy = np.rint(xy).astype(int).T
        valid = (
            (ix >= 0) & (ix < distance.shape[1]) & (iy >= 0) & (iy < distance.shape[0])
        )
        if valid.sum() >= 24 and np.mean(distance[iy[valid], ix[valid]] <= 3) >= 0.55:
            supported.extend(obs)
            directions.append(v)
    if len(directions) < 3:
        return False
    hull = cv2.contourArea(cv2.convexHull(np.float32(supported))) / mask.size
    diverse = np.min(np.abs(np.array(directions) @ np.array(directions).T)) < 0.85
    return hull >= 0.08 and diverse
