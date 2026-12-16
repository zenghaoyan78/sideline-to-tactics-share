"""Inside-out grass envelope and spatially distributed, collinear paint evidence."""

import cv2
import numpy as np
from chalk_gate import turf_interior
from line_refinement import chalk_evidence


def trace_edge(region, bottom):
    # Walk from a grass pixel near the column's center to the first sustained gap.
    _h, w = region.shape
    edge = np.full(w, -1, int)
    for x in range(w):
        ys = np.flatnonzero(region[:, x])
        if len(ys) < 32:
            continue
        start = ys[len(ys) // 2]
        scan = region[start:, x] if bottom else region[start::-1, x]
        gaps = (
            np.flatnonzero(
                np.convolve((scan == 0).astype(int), np.ones(7, int), "valid") == 7
            )
            if len(scan) >= 7
            else []
        )
        edge[x] = start + (1 if bottom else -1) * (
            gaps[0] if len(gaps) else len(scan) - 1
        )
    return edge


def join_fragments(mask):
    # Hough proposes a direction. Refit only measured pixels spanning several
    # independent horizontal bins; gaps do not count as observed support.
    segs = cv2.HoughLinesP(mask, 1, np.pi / 360, 18, minLineLength=25, maxLineGap=18)
    if segs is None:
        return None
    ys, xs = np.nonzero(mask)
    best = None
    for x1, y1, x2, y2 in segs.reshape(-1, 4):
        if abs(x2 - x1) < 20:
            continue
        slope = (y2 - y1) / (x2 - x1)
        if abs(slope) > 0.5:
            continue
        near = abs(ys - (y1 + slope * (xs - x1))) <= 2.7
        if near.sum() < 50:
            continue
        bins = xs[near] // 24
        cells, counts = np.unique(bins, return_counts=True)
        cells = cells[counts >= 4]
        if len(cells) < 7 or np.ptp(cells) < 8:
            continue
        centers = np.array(
            [
                [np.median(xs[near][bins == i]), np.median(ys[near][bins == i])]
                for i in cells
            ]
        )
        merit = (len(cells), np.ptp(cells))
        if best is None or merit > best[0]:
            best = (merit, centers)
    if best is None:
        return None
    centers = best[1]
    m, b = np.polyfit(*centers.T, 1)
    x = centers[[0, -1], 0]
    return {"segment": np.c_[x, m * x + b].tolist(), "support_bins": centers.tolist()}


def evidence(image, boxes):
    scale = 960 / image.shape[1]
    chalk, _ = chalk_evidence(image, boxes, scale)
    grass = turf_interior(image, np.ones_like(chalk))
    # Vertical closing bridges transient holes from players and chalk.
    grass = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, np.ones((11, 1), np.uint8))
    top, bottom = (trace_edge(grass, b) for b in [False, True])
    y = np.arange(chalk.shape[0])[:, None]
    inside = (top >= 0) & (y >= top) & (y <= bottom)
    paint = (chalk * inside).astype(np.uint8)
    boundaries = {}
    for idx, edge, depth in [(17, top, y - top), (14, bottom, bottom - y)]:
        band = (edge > 5) & (edge < chalk.shape[0] - 6) & (depth >= 0) & (depth <= 18)
        group = join_fragments((paint * band).astype(np.uint8))
        if group:
            boundaries[idx] = group
    return chalk, paint, top, bottom, boundaries
