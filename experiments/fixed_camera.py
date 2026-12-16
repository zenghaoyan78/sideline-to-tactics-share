"""One camera position for the whole clip.

A broadcast camera sits on a tripod and only pans, tilts and zooms. Each frame's
calibration is therefore refitted with the camera position held at the clip's
median: three rotation angles and the focal length are left, instead of the
eight numbers of a free homography. The refit only trusts the part of the image
where that frame actually saw pitch landmarks; the rest of the pitch then
follows from the camera model instead of from an extrapolated homography.
"""

import json

import cv2
import numpy as np
from demo_inputs import ROOT
from demo_scene import camera_for, lenses
from ground_tracks import warp
from scipy.optimize import least_squares

# Pixels a refit may sit from the free calibration inside the landmark area.
# From 20 to 50 the labelled clips score the same; without a limit a few
# degenerate fits get through (prior_eval.py camera).
LIMIT = 30
DRIFT = 3.0  # metres of camera movement within a clip that rule out a tripod
PINNED = 0.25  # share of the image that landmarks must span to time that movement
AGREE = 0.6  # share of frames that must agree on one position, or it is not used


def centres(seq, size):
    """Camera position implied by each frame's own calibration, or None."""
    out = []
    for f in seq:
        cam = None
        if f["H"] is not None and f["K"] is not None and f["mode"] == "native-camera":
            cam = camera_for(np.asarray(f["K"]), f["H"], size)
        out.append(None if cam is None else -cam[1].T @ cam[2])
    return out


def weighted_median(x, w):
    order = np.argsort(x, axis=0)
    cum = np.cumsum(w[order], axis=0)
    pick = (cum >= cum[-1] / 2).argmax(axis=0)
    return np.take_along_axis(np.take_along_axis(x, order, 0), pick[None], 0)[0]


def weighted_centres(name, seq, size):
    """Per-frame camera positions, each with the share of the image its landmarks
    span, and the frames they come from. A frame that saw landmarks in one corner
    only pins its camera down poorly."""
    found, weight, when = [], [], []
    for t, (f, c) in enumerate(zip(seq, centres(seq, size), strict=True)):
        box = landmark_box(name, f["frame"], size) if c is not None else None
        if box is not None:
            found.append(c)
            weight.append((box[2] - box[0]) * (box[3] - box[1]) / (size[0] * size[1]))
            when.append(t)
    return np.array(found).reshape(-1, 3), np.array(weight), np.array(when)


def shared_centre(name, seq, size):
    """The clip's camera position: per-axis weighted median over frames."""
    found, weight, _ = weighted_centres(name, seq, size)
    return weighted_median(found, weight) if len(found) >= 5 else None


def drift(name, seq, size):
    """Metres the camera position moves between the first and last third of the
    frames that pin it down well, or None when there are too few of those."""
    found, weight, _ = weighted_centres(name, seq, size)
    sure = weight >= PINNED
    if sure.sum() < 30:
        return None
    third = np.array_split(np.flatnonzero(sure), 3)
    first, last = (weighted_median(found[i], weight[i]) for i in (third[0], third[2]))
    return float(np.linalg.norm((last - first)[:2]))


def landmark_box(name, frame, size, pad=0.08):
    """Image box around the pitch landmarks the networks found in this frame."""
    path = ROOT / name / "features" / f"{name}-{frame:06d}.jpg.json"
    variants = json.loads(path.read_bytes())["variants"]
    if variants is None:
        return None
    pts = np.array(
        [[p["x"], p["y"]] for p in variants["0.7867"]["points"].values()]
    ).reshape(-1, 2)
    if len(pts) < 4:
        return None
    low, high = pts.min(axis=0) - pad, pts.max(axis=0) + pad
    return np.r_[np.clip(low, 0, 1), np.clip(high, 0, 1)] * [*size, *size]


def homography(turn, focal, C, size):
    R = cv2.Rodrigues(np.asarray(turn, float))[0]
    K = np.array(
        [[focal, 0, (size[0] - 1) / 2], [0, focal, (size[1] - 1) / 2], [0, 0, 1]]
    )
    return K @ np.column_stack([R[:, 0], R[:, 1], -R @ C])


def constrain(H, C, K, size, box=None):
    """The calibration nearest to H, inside `box`, that has its camera at C.

    Returns (H, rms pixels inside the box), or None when no camera fits.
    """
    start = camera_for(np.asarray(K), H, size)
    if start is None:
        return None
    x0, y0, x1, y1 = box if box is not None else (0, 0, size[0] - 1, size[1] - 1)
    u, v = np.meshgrid(np.linspace(x0, x1, 9), np.linspace(y0, y1, 7))
    image = np.c_[u.ravel(), v.ravel()]
    pitch, w = warp(np.linalg.inv(H), image)
    keep = (w * np.sign(w[np.argmax(np.abs(w))]) > 0) & (np.abs(pitch) < 80).all(axis=1)
    if keep.sum() < 12:
        return None
    image, pitch = image[keep], pitch[keep]

    def residual(p):
        got, _ = warp(homography(p[:3], np.exp(p[3]), C, size), pitch)
        return (got - image).ravel()

    first = np.r_[cv2.Rodrigues(start[1])[0].ravel(), np.log(start[0][0, 0])]
    fit = least_squares(residual, first, loss="soft_l1", f_scale=2.0)
    out = homography(fit.x[:3], np.exp(fit.x[3]), C, size)
    return out / out[2, 2], float(np.sqrt(np.mean(residual(fit.x) ** 2)))


def refit(name, seq, size, C):
    """Per frame (H refitted to the shared camera, rms pixels), or None."""
    Ks = lenses(seq)
    out = []
    for f, K in zip(seq, Ks, strict=True):
        fitted = None
        if f["H"] is not None and K is not None:
            box = landmark_box(name, f["frame"], size)
            if box is not None:
                fitted = constrain(f["H"], C, K, size, box)
        out.append(fitted)
    return out


def apply(seq, fitted, limit=LIMIT):
    """Copies of the frames whose refit stays within `limit` pixels of the free
    calibration inside the landmark area; the others keep the free one."""
    return [
        {**f, "H": new[0]} if new is not None and new[1] <= limit else f
        for f, new in zip(seq, fitted, strict=True)
    ]


def settle(name, seq, size, A, seg, method, lead=12, outvote=True):
    """The calibration every later stage uses, one entry per frame.

    Frames are refitted to the clip's camera position and then vote. A frame
    whose own calibration cannot be reconciled with that position (its refit
    sits more than LIMIT pixels away) is wrong, not the camera: it loses its
    vote and takes the calibration its neighbours agree on. If the position
    drifts during the clip, or too few frames agree on one, the camera is being
    carried and every frame stays free.

    Returns {"votes", "cal", "centre", "refitted", "outvoted", "agree", "drift"}.
    """
    from ground_tracks import consensus

    C = shared_centre(name, seq, size)
    steady, refitted, outvoted, agree = seq, 0, [], None
    moved = drift(name, seq, size)
    if moved is not None and moved > DRIFT:
        C = None
    if C is not None:
        fitted = refit(name, seq, size, C)
        tried = [x for x in fitted if x is not None]
        agree = float(np.mean([x[1] <= LIMIT for x in tried])) if tried else 0.0
        if agree >= AGREE:
            steady = apply(seq, fitted)
            refitted = sum(a is not b for a, b in zip(steady, seq, strict=True))
            if outvote:
                outvoted = [
                    t for t, x in enumerate(fitted) if x is not None and x[1] > LIMIT
                ]
                steady = [
                    {**f, "H": None} if t in set(outvoted) else f
                    for t, f in enumerate(steady)
                ]
        else:
            C = None
    votes = consensus(steady, A, seg, size, method["window"], method["tau"])
    cal = []
    for t, v in enumerate(votes):
        near = [d for d in v["span"] if d is not None]
        # A frame without a calibration of its own may borrow one when
        # calibrated frames bracket it, or within `lead` frames of one.
        ok = v["H"] is not None and (v["own"] or len(near) == 2 or min(near) <= lead)
        if not ok and t in set(outvoted):
            v["H"], ok = seq[t]["H"], True
        cal.append(v["H"] if ok else None)
    return {
        "votes": votes,
        "cal": cal,
        "centre": C,
        "refitted": refitted,
        "outvoted": outvoted,
        "agree": agree,
        "drift": moved,
    }
