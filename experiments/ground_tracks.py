"""Temporal ground positions from per-frame M1: flow-chained calibration, linking, track filters.

Only RGB, detector boxes and the gated single-frame homographies are read here.
"""

import json

import cv2
import numpy as np
from demo_inputs import ROOT, frames
from scipy.optimize import linear_sum_assignment

# Metres outside the lines that still count as the playing area. On the six
# labelled clips assistant referees sit within 0.45 m of the touchline and
# unlabelled bench staff from 0.87 m outwards.
MARGIN = 0.6
# Pitch anchors used to compare calibrations in pixels (metres, pitch-centred).
GRID = np.array(
    [(x, y) for x in np.arange(-52.5, 52.51, 3.5) for y in np.arange(-34, 34.01, 4)]
)


def feet(boxes):
    b = np.asarray(boxes, float).reshape(-1, 4)
    return np.c_[(b[:, 0] + b[:, 2]) / 2, b[:, 3]]


def warp(matrix, points):
    p = np.c_[np.asarray(points, float).reshape(-1, 2), np.ones(len(points))] @ matrix.T
    return p[:, :2] / p[:, 2:], p[:, 2]


def calibration(record, boxes):
    """World-to-image H of an accepted frame; older caches only kept its projections."""
    if record.get("H") is not None:
        return np.asarray(record["H"], float)
    people = record["players"]
    if record["mode"] == "rejected" or len(people) < 4:
        return None
    uv = feet(boxes[[p["id"] for p in people]])
    xy = np.array([p["foot_xyz_m"][:2] for p in people])
    if np.linalg.svd(xy - xy.mean(axis=0), compute_uv=False)[-1] < 3:
        return None  # Nearly collinear feet do not determine the plane mapping.
    inverse, _ = cv2.findHomography(uv, xy, 0)
    if inverse is None or np.abs(warp(inverse, uv)[0] - xy).max() > 1e-3:
        return None
    return np.linalg.inv(inverse)


def shadows(boxes, short=0.7, wide=0.9, level=0.2, touch=0.5):
    """Which boxes are somebody's legs and shadow rather than somebody.

    In hard sun the detector also fires on a player's lower body together with
    the shadow it throws: a box less than `short` of the player's own, wider
    than a person, on the same ground line, covering at least `touch` of the
    player's width. A player lying at another's feet looks the same and is lost.
    """
    b = np.asarray(boxes, float).reshape(-1, 4)
    out = np.zeros(len(b), bool)
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    for i in np.flatnonzero(w >= wide * h):
        owner = (h > h[i] / short) & (np.abs(b[:, 3] - b[i, 3]) < level * h)
        across = np.minimum(b[:, 2], b[i, 2]) - np.maximum(b[:, 0], b[i, 0])
        out[i] = (owner & (across > touch * w)).any()
    return out


def load(name, sunlit=True):
    """The clip and its cached frames; `sunlit` drops shadow boxes on the way in."""
    folder = ROOT / name
    spec = json.loads((folder / "input.json").read_bytes())
    seq = []
    for path in frames(name).values():
        r = json.loads((folder / "raw" / (path.stem + ".json")).read_bytes())
        boxes = np.asarray(r["boxes"], float).reshape(-1, 4)
        H = calibration(r, boxes)
        keep = ~shadows(boxes) if sunlit else np.ones(len(boxes), bool)
        place = {int(j): n for n, j in enumerate(np.flatnonzero(keep))}
        poses = r.get("poses")
        seq.append(
            {
                "frame": int(path.stem),
                "mode": r["mode"],
                "reason": r["reason"],
                "boxes": boxes[keep],
                "H": H,
                "players": [
                    {**p, "id": place[p["id"]]}
                    for p in r["players"]
                    if p["id"] in place
                ],
                "visible": r["visible"],
                # Only records written by clip_gpu.py carry these.
                "K": r.get("K"),
                "poses": poses and [poses[j] for j in place],
                "balls": r.get("balls", []),
            }
        )
    return spec, seq


def flow_step(prev, cur, boxes):
    """Background homography image(prev) -> image(cur). People are masked out."""
    mask = np.full(prev.shape, 255, np.uint8)
    for x, y, X, Y in boxes:
        mask[max(0, int(y) - 6) : int(Y) + 6, max(0, int(x) - 6) : int(X) + 6] = 0
    pts = cv2.goodFeaturesToTrack(prev, 1500, 0.01, 8, mask=mask)
    if pts is None or len(pts) < 60:
        return None
    lk = {"winSize": (21, 21), "maxLevel": 3}
    nxt, ok, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts, None, **lk)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, nxt, None, **lk)
    keep = (ok[:, 0] == 1) & (ok2[:, 0] == 1)
    keep &= np.linalg.norm(back - pts, axis=2)[:, 0] < 0.5
    if keep.sum() < 60:
        return None
    G, inliers = cv2.findHomography(pts[keep], nxt[keep], cv2.USAC_MAGSAC, 1.0)
    if G is None or inliers.sum() < max(50, 0.5 * keep.sum()):
        return None  # A cut or a blurred whip pan: do not chain across it.
    return G


def flow(name):
    """Cached consecutive-frame background homographies and the image size."""
    cache = ROOT / name / "flow.json"
    if cache.exists():
        data = json.loads(cache.read_bytes())
        return data["size"], [None if g is None else np.array(g) for g in data["G"]]
    folder = ROOT / name
    prev = None
    steps = []
    for path in frames(name).values():
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        boxes = json.loads((folder / "raw" / (path.stem + ".json")).read_bytes())[
            "boxes"
        ]
        if prev is not None:
            steps.append(flow_step(prev[0], gray, prev[1]))
        prev = gray, boxes
    size = [gray.shape[1], gray.shape[0]]
    cache.write_text(
        json.dumps(
            {"size": size, "G": [None if g is None else g.tolist() for g in steps]}
        )
    )
    return size, steps


def chain(steps):
    """Cumulative maps A[t]: image(segment start) -> image(t), and the segment index."""
    A, seg = [np.eye(3)], [0]
    for g in steps:
        if g is None:
            A.append(np.eye(3))
            seg.append(seg[-1] + 1)
        else:
            m = g @ A[-1]
            A.append(m / m[2, 2])
            seg.append(seg[-1])
    return A, seg


def carry(A, seg, s, t):
    """Image(s) -> image(t) along the background-flow chain, or None across a break."""
    return A[t] @ np.linalg.inv(A[s]) if seg[s] == seg[t] else None


def consensus(seq, A, seg, size, window=12, tau=6.0, reach=60, sides=4):
    """Calibration per frame as the weighted median of flow-carried neighbours.

    Every accepted frame s inside the window votes with carry(s->t) @ H_s. Votes
    are compared as pixel positions of pitch anchors visible at t, which keeps
    the estimate in measurement units. A frame without its own accepted H (a
    refusal) gets the nearest accepted frames on each side instead and is
    reported as carried, never as accepted.
    """
    width, height = size
    accepted = [i for i, f in enumerate(seq) if f["H"] is not None]
    out = []
    for t, f in enumerate(seq):
        own = f["H"] is not None
        if own:
            votes = [s for s in accepted if abs(s - t) <= window and seg[s] == seg[t]]
        else:
            near = [s for s in accepted if abs(s - t) <= reach and seg[s] == seg[t]]
            left = sorted((s for s in near if s < t), key=lambda s: t - s)[:sides]
            right = sorted((s for s in near if s > t), key=lambda s: s - t)[:sides]
            votes = left + right
        # Distance to the nearest accepted frame on each side (None if there is none).
        span = [
            min((abs(s - t) for s in votes if (s - t) * d > 0), default=None)
            for d in (-1, 1)
        ]
        if not votes:
            out.append(
                {"H": None, "votes": 0, "own": own, "shift_px": None, "span": span}
            )
            continue
        maps = [carry(A, seg, s, t) @ seq[s]["H"] for s in votes]
        ref = maps[int(np.argmin([abs(s - t) for s in votes]))]
        ground, _ = warp(np.linalg.inv(ref), [(width / 2, height - 1)])
        sign = np.sign(warp(ref, ground)[1][0])
        uv, w = warp(ref, GRID)
        seen = (w * sign > 0) & (uv[:, 0] > 0) & (uv[:, 0] < width)
        seen &= (uv[:, 1] > 0) & (uv[:, 1] < height)
        if seen.sum() < 8:
            out.append(
                {"H": ref, "votes": 1, "own": own, "shift_px": 0.0, "span": span}
            )
            continue
        pixels, weights = [], []
        for s, m in zip(votes, maps, strict=True):
            p, w = warp(m, GRID[seen])
            if np.all(w * np.sign(w[0]) > 0):
                pixels.append(p)
                weights.append(
                    np.exp(-abs(s - t) / tau) if own else 1 / max(1, abs(s - t))
                )
        pixels, weights = np.array(pixels), np.array(weights)
        order = np.argsort(pixels, axis=0)
        cum = np.cumsum(weights[order], axis=0)
        pick = (cum >= cum[-1] / 2).argmax(axis=0)
        centre = np.take_along_axis(
            np.take_along_axis(pixels, order, axis=0), pick[None], axis=0
        )[0]
        H, _ = cv2.findHomography(GRID[seen], centre, 0)
        shift = None
        if own:
            shift = float(
                np.median(np.linalg.norm(warp(f["H"], GRID[seen])[0] - centre, axis=1))
            )
        out.append(
            {
                "H": H,
                "votes": len(pixels),
                "own": own,
                "shift_px": shift,
                "span": span,
            }
        )
    return out


def ground(H, boxes):
    return warp(np.linalg.inv(H), feet(boxes))[0]


def pixel_noise(H, boxes, rel=0.03, floor=1.0):
    """Covariance on the pitch of box-bottom noise proportional to the box height."""
    inverse = np.linalg.inv(H)
    uv = feet(boxes)
    base = warp(inverse, uv)[0]
    J = np.stack(
        [warp(inverse, uv + d)[0] - base for d in ((1, 0), (0, 1))], axis=2
    )  # n x 2 (world) x 2 (pixel)
    sigma = np.maximum(floor, rel * (boxes[:, 3] - boxes[:, 1]))
    return J @ J.transpose(0, 2, 1) * sigma[:, None, None] ** 2


def hidden(boxes, margin=0.1):
    """Boxes whose bottom-centre lies inside another box that reaches lower.

    Their lower edge is the occluder's outline rather than a foot on the grass.
    """
    foot, tall = feet(boxes), boxes[:, 3] - boxes[:, 1]
    out = np.zeros(len(boxes), bool)
    for i, (x, y) in enumerate(foot):
        inside = (boxes[:, 0] <= x) & (x <= boxes[:, 2]) & (boxes[:, 1] <= y)
        inside &= boxes[:, 3] >= y + margin * tall[i]
        inside[i] = False
        out[i] = inside.any()
    return out


def inside(xy, margin=MARGIN):
    """On the pitch or within the strip where assistant referees and throw-ins stand."""
    xy = np.asarray(xy)
    return (abs(xy[..., 0]) <= 52.5 + margin) & (abs(xy[..., 1]) <= 34 + margin)


def iou_links(seq):
    """The previous display tracker: consecutive-frame IoU >= 0.5, no memory."""
    from dev_report import match_boxes

    last, serial, out = [], 0, []
    for f in seq:
        boxes = f["boxes"].tolist()
        ids = np.zeros(len(boxes), int)
        hit = {j: last[k]["track"] for k, j in match_boxes(last, boxes).items()}
        for j in range(len(boxes)):
            if j not in hit:
                serial += 1
                hit[j] = serial
            ids[j] = hit[j]
        last = [{"track": ids[j], "box": b} for j, b in enumerate(boxes)]
        out.append(ids)
    return out


def link(seq, A, seg, gap=12, step=0.25, slack=0.2, colours=None, kit=0.0, teams=None):
    """Camera-compensated linking with short memory.

    A track's last box is carried to the current frame by the background flow, so
    a pan no longer breaks small boxes. The gate is in body heights: a sprint is
    at most about 0.22 heights per frame at any distance from the camera.

    `colours` (per frame, per box: shirt Lab or None, from team_colors.box_colours)
    adds `kit` times the shirt-colour distance between a track and a box, in units
    of the kit radius and capped at 2, so two players of different teams who cross
    are less likely to leave with each other's identity. With `teams` (per
    frame, per box: 0, 1 or None, a kit decided beforehand) the cost is `kit`
    only where a box's kit differs from the kit most of the track's boxes had.
    """
    weight, radius = np.array([0.15, 1.0, 1.0]), 15.0  # as team_colors
    live, serial, out = [], 0, []
    for t, f in enumerate(seq):
        boxes = f["boxes"]
        ids = np.zeros(len(boxes), int)
        live = [k for k in live if t - k["t"] <= gap + 1 and seg[k["t"]] == seg[t]]
        taken = set()
        if live and len(boxes):
            cost = np.full((len(live), len(boxes)), 1e3)
            foot, tall = feet(boxes), boxes[:, 3] - boxes[:, 1]
            for i, k in enumerate(live):
                m = carry(A, seg, k["t"], t)
                x, y, X, Y = k["box"]
                c, _ = warp(m, [(x, y), (X, y), (x, Y), (X, Y)])
                b = np.r_[c.min(axis=0), c.max(axis=0)]
                age = t - k["t"]
                # Constant image velocity relative to the background, damped.
                reach = feet(b)[0] + k["v"] * min(age, 3)
                d = np.linalg.norm(foot - reach, axis=1) / tall
                ratio = tall / (b[3] - b[1])
                wh = np.maximum(
                    0, np.minimum(b[2:], boxes[:, 2:]) - np.maximum(b[:2], boxes[:, :2])
                ).prod(axis=1)
                iou = wh / (
                    (b[2] - b[0]) * (b[3] - b[1])
                    + (boxes[:, 2] - boxes[:, 0]) * tall
                    - wh
                )
                ok = (d <= slack + step * age) & (ratio > 0.6) & (ratio < 1.7)
                cost[i, ok] = d[ok] - 0.5 * iou[ok] + 0.04 * (age - 1)
                if kit and teams:
                    side = np.sign(k["side"])
                    for j in np.flatnonzero(ok):
                        if side and teams[t][j] is not None:
                            cost[i, j] += kit * (side != 2 * teams[t][j] - 1)
                elif kit and k["lab"] is not None:
                    for j in np.flatnonzero(ok):
                        c = colours[t][j]
                        if c is not None:
                            far = np.linalg.norm((c - k["lab"]) * weight) / radius
                            cost[i, j] += kit * min(far, 2.0)
            for i, j in zip(*linear_sum_assignment(cost), strict=True):
                if cost[i, j] < 1e2:
                    k = live[i]
                    m = carry(A, seg, k["t"], t)
                    moved = feet(boxes[j])[0] - warp(m, feet(k["box"]))[0][0]
                    k["v"] = 0.6 * k["v"] + 0.4 * moved / (t - k["t"])
                    k.update(t=t, box=boxes[j])
                    if teams and teams[t][j] is not None:
                        k["side"] += 2 * teams[t][j] - 1
                    c = colours[t][j] if colours else None
                    if c is not None:
                        k["lab"] = c if k["lab"] is None else 0.8 * k["lab"] + 0.2 * c
                    ids[j] = k["id"]
                    taken.add(j)
        for j in range(len(boxes)):
            if j not in taken:
                serial += 1
                ids[j] = serial
                live.append(
                    {
                        "id": serial,
                        "t": t,
                        "box": boxes[j],
                        "v": np.zeros(2),
                        "lab": colours[t][j] if colours else None,
                        "side": 0
                        if not teams or teams[t][j] is None
                        else 2 * teams[t][j] - 1,
                    }
                )
        out.append(ids)
    return out


def kalman(ts, z, R, fps, q, smoother=True, huber=0.0):
    """Constant-velocity filter on the pitch; optional RTS pass and Huber reweighting.

    ts are integer frame indices with gaps allowed. Returns one position per
    frame from ts[0] to ts[-1].
    """
    dt = 1 / fps
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    Q = np.zeros((4, 4))
    for a in (0, 1):
        Q[a, a], Q[a, a + 2], Q[a + 2, a], Q[a + 2, a + 2] = (
            q * dt**3 / 3,
            q * dt**2 / 2,
            q * dt**2 / 2,
            q * dt,
        )
    Hm = np.eye(2, 4)
    n = ts[-1] - ts[0] + 1
    at = {t - ts[0]: i for i, t in enumerate(ts)}
    R = np.array(R, float)
    for _ in range(3 if huber else 1):
        x = np.r_[z[0], 0, 0]
        P = np.diag([R[0][0, 0], R[0][1, 1], 16.0, 16.0])
        xp, Pp, xf, Pf = [], [], [], []
        for k in range(n):
            if k:
                x, P = F @ x, F @ P @ F.T + Q
            xp.append(x)
            Pp.append(P)
            if k in at:
                i = at[k]
                S = Hm @ P @ Hm.T + R[i]
                K = P @ Hm.T @ np.linalg.inv(S)
                x = x + K @ (z[i] - Hm @ x)
                P = (np.eye(4) - K @ Hm) @ P
            xf.append(x)
            Pf.append(P)
        xs = list(xf)
        if smoother:
            for k in range(n - 2, -1, -1):
                C = Pf[k] @ F.T @ np.linalg.inv(Pp[k + 1])
                xs[k] = xf[k] + C @ (xs[k + 1] - xp[k + 1])
        est = np.array(xs)[:, :2]
        if huber:
            for k, i in at.items():
                r = z[i] - est[k]
                d = np.sqrt(r @ np.linalg.solve(R[i], r))
                if d > huber:
                    R[i] = R[i] * d / huber
    return est


def one_euro(ts, z, fps, cutoff, beta, dcutoff=1.0):
    def alpha(fc, dt):
        r = 2 * np.pi * fc * dt
        return r / (r + 1)

    out = np.zeros((ts[-1] - ts[0] + 1, 2))
    x, dx, last = z[0].copy(), np.zeros(2), ts[0]
    out[0] = x
    for t, value in zip(ts[1:], z[1:], strict=True):
        dt = (t - last) / fps
        raw = (value - x) / dt
        dx = dx + alpha(dcutoff, dt) * (raw - dx)
        a = alpha(cutoff + beta * np.linalg.norm(dx), dt)
        x = x + a * (value - x)
        out[last - ts[0] + 1 : t - ts[0] + 1] = x  # Hold through a gap, then update.
        last = t
    return out


def window_filter(ts, z, half, kind):
    """Centred finite window on available samples: mean, median, or local polynomial."""
    ts = np.asarray(ts)
    out = np.zeros((ts[-1] - ts[0] + 1, 2))
    for k, t in enumerate(range(ts[0], ts[-1] + 1)):
        gap = np.abs(ts - t)
        pick = gap <= max(half, gap.min())
        u, v = ts[pick] - t, z[pick]
        if kind == "median":
            out[k] = np.median(v, axis=0)
        elif kind == "mean":
            out[k] = v.mean(axis=0)
        else:  # poly1 / poly2: local least squares, evaluated at the centre
            out[k] = np.polyfit(u, v, min(int(kind[-1]), len(u) - 1))[-1]
    return out


def ema(ts, z, alpha):
    out = np.zeros((ts[-1] - ts[0] + 1, 2))
    x, last = z[0].copy(), ts[0]
    out[0] = x
    for t, value in zip(ts[1:], z[1:], strict=True):
        x = x + (1 - (1 - alpha) ** (t - last)) * (value - x)
        out[last - ts[0] + 1 : t - ts[0] + 1] = x
        last = t
    return out


def smooth(ts, z, R, fps, method):
    """Dispatch 'name:param:param'. All methods return every frame ts[0]..ts[-1]."""
    name, *args = method.split(":")
    args = [float(a) for a in args]
    z = np.asarray(z, float)
    if name == "raw" or len(ts) == 1:
        full = np.arange(ts[0], ts[-1] + 1)
        return np.c_[np.interp(full, ts, z[:, 0]), np.interp(full, ts, z[:, 1])]
    if name in ("mean", "median", "poly1", "poly2"):
        return window_filter(ts, z, int(args[0]), name)
    if name == "ema":
        return ema(ts, z, args[0])
    if name == "euro":
        return one_euro(ts, z, fps, args[0], args[1])
    iso = [np.eye(2) * args[1] ** 2] * len(ts) if len(args) > 1 else None
    if name == "kf":  # causal, isotropic sigma in metres
        return kalman(ts, z, iso, fps, args[0], smoother=False)
    if name == "rts":  # offline, isotropic
        return kalman(ts, z, iso, fps, args[0])
    if name == "kfpx":  # causal, pixel-derived covariance
        return kalman(ts, z, R, fps, args[0], smoother=False)
    if name == "rtspx":  # offline, pixel-derived covariance
        return kalman(ts, z, R, fps, args[0])
    if name == "rtshub":  # offline, pixel covariance, Huber-reweighted outliers
        return kalman(ts, z, R, fps, args[0], huber=args[1])
    raise ValueError(method)


def tracks(seq, ids, cal, rel=0.03, occluded=1.0):
    """Per-track observations on the pitch under the given per-frame calibrations.

    `occluded` scales the noise standard deviation of hidden-bottom boxes.
    """
    result = {}
    for t, (f, track, c) in enumerate(zip(seq, ids, cal, strict=True)):
        if c is None or not len(f["boxes"]):
            continue
        xy = ground(c, f["boxes"])
        noise = pixel_noise(c, f["boxes"], rel)
        noise[hidden(f["boxes"])] *= occluded**2
        for j, k in enumerate(track):
            item = result.setdefault(int(k), {"t": [], "j": [], "z": [], "R": []})
            item["t"].append(t)
            item["j"].append(j)
            item["z"].append(xy[j])
            item["R"].append(noise[j])
    return result


def run(seq, ids, cal, fps, method, rel=0.03, fill=12, shortest=1, occluded=1.0):
    """Filter every track and list what a display would draw in each frame.

    A marker is {"track", "j", "xy"}; j is the detector box, or None where a gap
    of at most `fill` frames was bridged. Longer absences split the track, so a
    position is never interpolated across them. Tracks with fewer than
    `shortest` detections are not drawn at all.
    """
    shown = [[] for _ in seq]
    for k, item in tracks(seq, ids, cal, rel, occluded).items():
        if len(item["t"]) < shortest:
            continue
        t = np.array(item["t"])
        cuts = np.flatnonzero(np.diff(t) > fill + 1) + 1
        for part in np.split(np.arange(len(t)), cuts):
            ts = t[part].tolist()
            z = np.array(item["z"])[part]
            R = np.array(item["R"])[part]
            box = dict(zip(ts, np.array(item["j"])[part].tolist(), strict=True))
            for frame, xy in enumerate(smooth(ts, z, R, fps, method), ts[0]):
                if cal[frame] is None:
                    continue  # Nothing is bridged into a frame without a camera.
                shown[frame].append({"track": k, "j": box.get(frame), "xy": xy})
    return shown
