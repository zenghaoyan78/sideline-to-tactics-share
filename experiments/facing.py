"""Which way a player faces, read from the image and settled along the track.

The pose model's depth carries almost nothing about which shoulder is nearer the
camera (see heading-cause.md), so the heading is taken from 2D keypoints: how
wide the torso looks gives the part along the line of sight, the nose gives the
side. Each cue can be wrong in one known way, a left/right label swap or a nose
on the wrong side, which makes four hypotheses per frame; `settle` picks one per
frame along the track. `turn_torso` then places the shoulders and hips of the
3D figure so that it faces the same way as its arrow. Nothing here reads labels
or the direction of travel.
"""

import numpy as np

WIDTH = 0.6  # (shoulder + hip width) / 2 over torso length, from body proportions
SHOULDERS, HIPS = 0.68, 0.38  # joint spacing over torso length (0.34, 0.19, 0.5 m)
# COCO-17 with left and right exchanged.
MIRROR = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
# Hypotheses as (sign of the along-sight part, sign of the side): as seen, nose
# on the wrong side, left/right labels swapped, both (the 180 degree reversal).
STATES = ((1, 1), (1, -1), (-1, 1), (-1, -1))
# Costs per second of holding a hypothesis other than the one seen, and the
# margin below which the arrow is not drawn. Carried over from the
# two-hypothesis chain (heading-flip.md), where the curve was flat from 3 to 15.
NOSE = SWAP = 4.0
MARGIN = 0.3


def wrap(x):
    return (np.asarray(x, float) + 180) % 360 - 180


def warp(matrix, points):
    p = np.c_[np.asarray(points, float).reshape(-1, 2), np.ones(len(points))] @ matrix.T
    return p[:, :2] / p[:, 2:]


def axes(H, xy):
    """Unit pitch directions that run up the image and to its right at `xy`."""
    xy = np.asarray(xy, float)
    base = warp(H, [xy])[0]
    jac = np.stack([warp(H, [xy + d])[0] - base for d in ((0.5, 0), (0, 0.5))], axis=1)
    away, right = np.linalg.solve(jac, [[0, 1.0], [-1.0, 0]]).T
    return away / np.linalg.norm(away), right / np.linalg.norm(right)


def observe(xy, width=WIDTH):
    """(along, side) from 2D keypoints: along > 0 faces away from the camera."""
    xy = np.asarray(xy, float)
    torso = np.linalg.norm((xy[5] + xy[6] - xy[11] - xy[12]) / 2)
    spread = (xy[5, 0] - xy[6, 0] + xy[11, 0] - xy[12, 0]) / 2 / max(torso, 1e-6)
    along = float(np.clip(-spread / width, -1, 1))
    side = 1.0 if xy[0, 0] >= (xy[5, 0] + xy[6, 0]) / 2 else -1.0
    return along, side


def yaw(along, side, away, right):
    forward = along * np.asarray(away) + np.sqrt(1 - along**2) * side * np.asarray(
        right
    )
    return float(np.degrees(np.arctan2(forward[1], forward[0])) % 360)


def hypotheses(along, side, away, right):
    return [yaw(a * along, s * side, away, right) for a, s in STATES]


def settle(yaws, t, fps, nose, swap, reach=0.5, apart=60.0, extra=None):
    """Cheapest hypothesis per frame along one track.

    yaws: n x 4 headings (degrees), t: frame numbers. A turn of d degrees between
    neighbouring observations costs d/180 whatever the hypotheses, so continuity
    decides. A wrong-side nose costs `nose` per second and a label swap `swap`
    per second, which keeps a short run from outvoting the frames around it.
    Across a gap the link fades and is gone after `reach` seconds. `extra`
    (n x 4) adds further costs per frame and hypothesis.

    Returns (state, heading, margin). `margin` is how much dearer the best
    assignment gets if this frame must take a hypothesis more than `apart`
    degrees from the chosen one; hypotheses that say nearly the same thing do
    not count as doubt.
    """
    yaws, t = np.asarray(yaws, float), np.asarray(t)
    n = len(yaws)
    unary = np.tile(np.array([0, nose, swap, nose + swap]) / fps, (n, 1))
    if extra is not None:
        unary = unary + np.asarray(extra, float)
    ahead, back = unary.copy(), np.zeros((n, 4))
    steps = []
    for i in range(1, n):
        link = float(np.clip(1 - (t[i] - t[i - 1] - 1) / (reach * fps), 0, 1))
        step = link * np.abs(wrap(yaws[i][None, :] - yaws[i - 1][:, None])) / 180
        steps.append(step)  # step[from, to]
        ahead[i] += (ahead[i - 1][:, None] + step).min(axis=0)
    for i in range(n - 2, -1, -1):
        back[i] = (steps[i] + (back[i + 1] + unary[i + 1])[None, :]).min(axis=1)
    total = ahead + back
    state = total.argmin(axis=1)
    rows = np.arange(n)
    heading = yaws[rows, state]
    far = np.abs(wrap(yaws - heading[:, None])) > apart
    other = np.where(far, total, np.inf).min(axis=1)
    return state, heading, other - total[rows, state]


def turn_torso(joints, heading, away):
    """Place shoulders and hips in depth so the figure faces `heading`.

    Image positions are kept: each side of the body slides along the ground
    direction that runs away from the camera, arms with their shoulder and legs
    with their hip, until the shoulder and hip lines sit square to the heading.
    """
    j = np.array(joints, float)
    away = np.asarray(away, float)
    a = np.radians(heading)
    left = np.array([-np.sin(a), np.cos(a)])
    torso = np.linalg.norm((j[5] + j[6] - j[11] - j[12]) / 2)
    for ratio, lhs, rhs in (
        (SHOULDERS, [5, 7, 9], [6, 8, 10]),
        (HIPS, [11, 13, 15], [12, 14, 16]),
    ):
        want = ratio * torso * (left @ away)
        have = (j[lhs[0], :2] - j[rhs[0], :2]) @ away
        j[lhs, :2] += (want - have) / 2 * away
        j[rhs, :2] -= (want - have) / 2 * away
    return j
