"""Front/back reversals of the torso heading along one track.

A far player's left and right shoulders are a few pixels apart, so the pose model
swaps them now and then and the heading turns by 180 degrees in one frame. Each
observation therefore has two hypotheses, the reported heading and its reverse.
`chain` picks one per frame along the track; `motion` adds a soft preference for
facing the direction of travel; `decide` withholds the arrow where the evidence
for the chosen side is thin. Nothing here reads labels.
"""

import numpy as np


def wrap(x):
    return (np.asarray(x, float) + 180) % 360 - 180


def chain(yaw, t, fps, bias, extra=None, reach=0.5):
    """Cheapest assignment of {reported, reversed} along one track.

    A turn of d degrees between neighbouring observations costs d/180, so going
    from one hypothesis to the other costs (180 - d)/180: continuity decides, and
    a real turn of less than 90 degrees per step is never traded for a reversal.
    The reversed hypothesis costs `bias` per frame, which is what keeps a short
    reversed run from outvoting the frames around it. `extra` (n x 2) adds further
    per-hypothesis costs. Across a gap the link fades linearly and is gone after
    `reach` seconds, about the time a player needs to turn round.

    Returns (reversed, margin). `margin` is how much dearer the best assignment
    becomes if this frame is forced onto the other hypothesis.
    """
    yaw, t = np.asarray(yaw, float), np.asarray(t)
    n = len(yaw)
    unary = np.zeros((n, 2))
    unary[:, 1] = bias
    if extra is not None:
        unary += extra
    if n == 1:
        return unary[:, 1] < unary[:, 0], np.abs(unary[:, 1] - unary[:, 0])
    d = np.abs(wrap(np.diff(yaw)))
    link = np.clip(1 - (np.diff(t) - 1) / (reach * fps), 0, 1)
    step = np.stack([link * d, link * (180 - d)], axis=1) / 180  # stay, switch
    ahead, back = np.zeros((n, 2)), np.zeros((n, 2))
    ahead[0] = unary[0]
    for i in range(1, n):
        for s in (0, 1):
            ahead[i, s] = unary[i, s] + min(
                ahead[i - 1, s] + step[i - 1, 0], ahead[i - 1, 1 - s] + step[i - 1, 1]
            )
    for i in range(n - 2, -1, -1):
        for s in (0, 1):
            back[i, s] = min(
                back[i + 1, s] + unary[i + 1, s] + step[i, 0],
                back[i + 1, 1 - s] + unary[i + 1, 1 - s] + step[i, 1],
            )
    total = ahead + back
    return total[:, 1] < total[:, 0], np.abs(total[:, 1] - total[:, 0])


def velocity(t, xy, fps, half=2):
    """Central difference over +-`half` frames on the stabilised foot track (m/s)."""
    t, xy = np.asarray(t), np.asarray(xy, float)
    out = np.zeros((len(t), 2))
    for i, frame in enumerate(t):
        near = np.flatnonzero(np.abs(t - frame) <= half)
        a, b = near[0], near[-1]
        if t[b] > t[a]:
            out[i] = (xy[b] - xy[a]) * fps / (t[b] - t[a])
    return out


def motion(yaw, v, strength, start=2.0, shape="cos"):
    """Per-hypothesis cost of facing against the direction of travel.

    Only above `start` m/s. "cos" grades the cost by how squarely the heading
    opposes the velocity, so side-on movement is left alone; "step" charges every
    heading more than 90 degrees off in full. Back-pedalling stays possible: the
    cost is paid, it is not a ban.
    """
    v = np.asarray(v, float)
    speed = np.hypot(v[:, 0], v[:, 1])
    against = -np.cos(np.radians(yaw - np.degrees(np.arctan2(v[:, 1], v[:, 0]))))
    cost = np.stack([against, -against], axis=1)
    cost = np.maximum(cost, 0) if shape == "cos" else (cost > 0).astype(float)
    return strength * (speed > start)[:, None] * cost


def median3(yaw, t):
    """The existing three-frame circular median, applied inside gap-free runs."""
    yaw, t = np.asarray(yaw, float), np.asarray(t)
    out = yaw.copy()
    for i in range(1, len(yaw) - 1):
        if t[i] - t[i - 1] == 1 and t[i + 1] - t[i] == 1:
            v = yaw[[i, i - 1, i + 1]]
            out[i] = v[np.argmin(np.abs(wrap(v[:, None] - v)).sum(axis=1))]
    return out % 360


def decide(track, method):
    """Run one method on one track.

    track: t (frames), yaw (reported, degrees), fps, and where the method asks for
    them v (n x 2, m/s), height (px), conf (torso keypoint score).
    method: bias and prior are costs per second in the reversed state / facing
    squarely against travel, so they do not depend on the frame rate; start, shape
    (motion prior); vote (bias of a second, near-majority chain: the arrow is
    withheld where it disagrees); margin, height, conf (thresholds below which
    the arrow is withheld).
    Returns the reversal flags, the heading after reversal and median, the margin
    and the per-frame decision to draw.
    """
    t, yaw, fps = track["t"], np.asarray(track["yaw"], float), track["fps"]
    n = len(yaw)
    if method.get("bias") is None:  # the current display: three-frame median only
        return {
            "flip": np.zeros(n, bool),
            "yaw": median3(yaw, t) if method.get("median", True) else yaw % 360,
            "margin": np.full(n, np.inf),
            "shown": np.ones(n, bool),
        }
    extra = None
    if method.get("prior"):
        extra = motion(
            yaw,
            track["v"],
            method["prior"] / fps,
            method.get("start", 2.0),
            method.get("shape", "cos"),
        )
    flip, margin = chain(
        yaw, t, fps, method["bias"] / fps, extra, method.get("reach", 0.5)
    )
    shown = np.ones(n, bool)
    if method.get("vote") is not None:
        # The same chain with next to no bias sides with the longer run wherever
        # the track contradicts itself. Where the two disagree, per-frame evidence
        # and track consistency point opposite ways.
        majority, _ = chain(
            yaw, t, fps, method["vote"] / fps, extra, method.get("reach", 0.5)
        )
        shown &= majority == flip
    if method.get("margin"):
        shown &= margin >= method["margin"]
    if method.get("height"):
        shown &= np.asarray(track["height"]) >= method["height"]
    if method.get("conf"):
        shown &= np.asarray(track["conf"]) >= method["conf"]
    return {
        "flip": flip,
        "yaw": median3(yaw + 180 * flip, t),
        "margin": margin,
        "shown": shown,
    }
