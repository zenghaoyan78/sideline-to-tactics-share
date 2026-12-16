"""Height of the ball in flight, from one camera, the contacts and gravity.

`ball_track.py` places the ball on the pitch as if it were always on the ground.
A ball in the air then lands far behind where it is. Here the image track is cut
at touches and bounces. Each piece is explained twice: as a ball rolling on the
ground, and as a ball in the air between its two ends,

    along the straight line between the ends:  ds/dt = v,  dv/dt = -k v^2
    height:                                    z(t) = z0 + w t - 1/2 g' t^2

The ends come from the contacts: a ball at a player's feet or bouncing is on the
ground, a ball in front of a player's body is at that player's depth. That leaves
three numbers to fit: the drag k, the effective gravity g', and how long after
the first sighting the ball was struck. Free flight with g' fixed at 9.81 and no
drag does not fit real kicks: drag at 25 m/s is itself about 8 m/s^2 and backspin
lifts a lofted pass, so g' is only required to stay in a band around gravity. A piece is drawn in the air only where the arc
explains the detections clearly better than a roll and is physically a kick.

    python experiments/ball_flight.py find      # candidate flights per clip
    python experiments/ball_flight.py evaluate  # reprojection, physics, labels
    python experiments/ball_flight.py draw      # trajectories drawn on frames
"""

import argparse
import json
from pathlib import Path

import numpy as np

OUT = Path(".runtime/speed/ball-flight")
CLIPS = (
    "SNGS-023-full",
    "SNGS-094",
    "SNGS-190",
    "SNGS-039",
    "SNGS-117",
    "SNGS-132",
    "DFL-touchline",
    "DFL-2e57b9",
)
G = 9.81
RADIUS = 0.11  # m, centre of a ball resting on the pitch


def prepare(name):
    """Everything `demo_scene.bundle` has in hand when it places the ball."""
    from demo_scene import LEAD, camera_for, lenses
    from ground_eval import OUT as TRACKS
    from ground_tracks import chain, consensus, flow, load

    spec, seq = load(name)
    method = json.loads((TRACKS / "method.json").read_text())
    size, steps = flow(name)
    A, seg = chain(steps)
    votes = consensus(seq, A, seg, size, method["window"], method["tau"])

    def usable(v):
        if v["own"] or v["H"] is None:
            return v["H"] is not None
        near = [d for d in v["span"] if d is not None]
        return len(near) == 2 or min(near) <= LEAD

    cal = [v["H"] if usable(v) else None for v in votes]
    intrinsics = lenses(seq)
    cameras = [
        None if K is None or H is None else camera_for(np.asarray(K), H, size)
        for K, H in zip(intrinsics, cal, strict=True)
    ]
    return spec, seq, cal, cameras, A, seg, size


SIGMA = 3.0  # px, detector noise on the ball centre in a 1920-wide frame
TOUCH = 2.6  # m, highest a ball can be played from (a header)
KINK = 6.0  # px per frame^2 of image acceleration that may mark a kick or bounce
LONGEST = 100  # frames in one piece
PREFER = 12.0  # how much better (BIC) an arc must explain a piece than a roll
LOWEST = 0.6  # m of apex below which a piece is drawn as a roll anyway
FASTEST = 40.0  # m/s, launch speed of the hardest kicks
PULL = (4.0, 14.0)  # m/s^2, effective gravity once drag and spin lift are in it
DRAG = (0.0, 0.05)  # 1/m; a football's is about 0.013 above 15 m/s, more below
LOOSE = 3.5  # arcs whose RMS residual exceeds this many sigma are not believed
BRIEF = 0.4  # s; a shorter flight bends less than the calibration is wrong by
CAP = 5.0  # sigma beyond which one detection counts no further (a false alarm)


def misfit(residual):
    """Chi-square of pixel residuals with each detection's share capped."""
    r2 = (np.asarray(residual).reshape(-1, 2) ** 2).sum(axis=1) / SIGMA**2
    return float(np.minimum(r2, CAP**2).sum())


def project(camera, point):
    K, R, t = camera
    x = K @ (R @ point + t)
    return x[:2] / x[2]


def sight(camera, uv):
    """Camera position and the direction of the ray through a pixel."""
    K, R, t = camera
    return -R.T @ t, R.T @ np.linalg.solve(K, [uv[0], uv[1], 1.0])


def backproject(camera, uv, height=0.0):
    """The point of the horizontal plane at `height` that this pixel shows."""
    eye, ray = sight(camera, uv)
    return eye + ray * (height - eye[2]) / ray[2]


def contacts(boxes, uv, camera):
    """Where the ball can be if this frame is a touch or a bounce.

    Always the ground. Also in front of each player whose box the ball is seen
    against: on the vertical plane through that player's foot point that faces
    the camera, provided that puts the ball between shin and head height.
    """
    out = [("ground", backproject(camera, uv, RADIUS))]
    eye, ray = sight(camera, uv)
    for box in boxes:
        w, h = box[2] - box[0], box[3] - box[1]
        beside = box[0] - 0.5 * w <= uv[0] <= box[2] + 0.5 * w
        if not beside or not box[1] - 0.15 * h <= uv[1] <= box[3] - 0.15 * h:
            continue
        foot = backproject(camera, [(box[0] + box[2]) / 2, box[3]])
        facing = np.r_[ray[:2], 0.0]
        point = eye + ray * ((foot - eye) @ facing) / (ray @ facing)
        if 0.3 <= point[2] <= TOUCH:
            out.append(("body", point))
    return out


def roll(x, tau):
    """On the ground along a straight line, slowing at a constant rate x[4]."""
    tau = np.asarray(tau, float)[:, None]
    v = x[2:4]
    along = v / max(np.linalg.norm(v), 1e-6)
    xy = x[:2] + v * tau - 0.5 * x[4] * along * tau**2
    return np.c_[xy, np.full(len(tau), RADIUS)]


def arc(x, tau, a, b, span):
    """In the air from point a to point b; x = (g', drag, launch delay).

    The ball rests at a until the delay has passed: the kick usually falls
    between two detections, behind the kicker's legs.
    """
    tau = np.clip(np.asarray(tau, float) - x[2], 0.0, None)
    span = span - x[2]
    reach = np.linalg.norm((b - a)[:2])
    drag = max(x[1], 1e-6)
    along = np.log1p(tau * np.expm1(drag * reach) / span) / drag
    rise = ((b[2] - a[2]) / span + 0.5 * x[0] * span) * tau - 0.5 * x[0] * tau**2
    heading = (b - a)[:2] / max(reach, 1e-6)
    return np.c_[a[:2] + along[:, None] * heading, a[2] + rise]


def pixels(points, obs):
    uv = np.array([o[1] for o in obs])
    seen = np.array([project(o[2], p) for o, p in zip(obs, points, strict=True)])
    return seen - uv


def fit_roll(obs):
    from scipy.optimize import least_squares

    tau = np.array([o[0] for o in obs])
    a = backproject(obs[0][2], obs[0][1], RADIUS)
    b = backproject(obs[-1][2], obs[-1][1], RADIUS)
    v = (b - a)[:2] / max(tau[-1] - tau[0], 1e-3)

    def residual(x):
        r = (pixels(roll(x, tau), obs) / SIGMA).ravel()
        return np.r_[r, max(0.0, -x[4]), max(0.0, x[4] - 4.0)]

    start = np.r_[a[:2] - v * tau[0], v, 0.5]
    x = least_squares(residual, start, loss="soft_l1", f_scale=2.0).x
    return x, misfit(pixels(roll(x, tau), obs))


def fit_arc(obs, a, b):
    from scipy.optimize import least_squares

    tau = np.array([o[0] for o in obs]) - obs[0][0]
    span = tau[-1]

    def residual(x):
        return (pixels(arc(x, tau, a, b, span), obs) / SIGMA).ravel()

    # The launch may be anywhere in an undetected gap after the first sighting.
    gap = max(tau[1] - 0.04, 0.0) if tau[1] > 0.1 else 0.0
    low, high = zip(PULL, DRAG, (0.0, gap + 1e-6), strict=True)
    best = None
    for wait in sorted({0.0, gap / 2, gap * 0.9}):
        r = least_squares(
            residual, [G, 0.013, wait], bounds=(low, high), loss="soft_l1", f_scale=2.0
        )
        if best is None or r.cost < best.cost:
            best = r
    return best.x, misfit(residual(best.x) * SIGMA)


def piece(obs, boxes):
    """Both explanations of one piece. `boxes` are the players at its two ends."""
    n = len(obs)
    xr, chi = fit_roll(obs)
    out = {
        "model": "roll",
        "x": xr,
        "chi2": chi,
        "bic": chi + 5 * np.log(2 * n),
        "n": n,
        "from": obs[0][3],
        "to": obs[-1][3],
    }
    out["roll_bic"] = out["bic"]
    span = obs[-1][0] - obs[0][0]
    if n < 5 or span <= 0:
        return out
    tau = np.linspace(0, span, 25)
    best = None
    for kind_a, a in contacts(boxes[0], obs[0][1], obs[0][2]):
        for kind_b, b in contacts(boxes[1], obs[-1][1], obs[-1][2]):
            x, chi = fit_arc(obs, a, b)
            if best is None or chi < best["chi2"]:
                best = {"x": x, "chi2": chi, "a": a, "b": b, "ends": (kind_a, kind_b)}
    path = arc(best["x"], tau, best["a"], best["b"], span)
    reach = np.linalg.norm((best["b"] - best["a"])[:2])
    aloft = span - best["x"][2]
    launch = np.hypot(
        np.expm1(max(best["x"][1], 1e-6) * reach) / max(best["x"][1], 1e-6) / aloft,
        (best["b"][2] - best["a"][2]) / aloft + 0.5 * best["x"][0] * aloft,
    )
    best.update(
        bic=best["chi2"] + 3 * np.log(2 * n),
        rms=float(np.sqrt(best["chi2"] / n) * SIGMA),
        aloft=float(aloft),
        apex=float(path[:, 2].max()),
        launch=float(launch),
        span=float(span),
        reach=float(reach),
    )
    out["arc"] = best
    # A fit pinned to a bound has not found a physical arc. No drag at all is
    # allowed: a short flight says little about it.
    edge = 0.02
    free = PULL[0] + edge * 10 < best["x"][0] < PULL[1] - edge * 10
    free &= best["x"][1] < DRAG[1] * (1 - edge)
    physical = free and best["apex"] >= LOWEST and best["launch"] <= FASTEST
    physical &= aloft >= BRIEF
    physical &= best["rms"] <= LOOSE * SIGMA
    if physical and best["bic"] + PREFER < out["bic"]:
        out.update(model="flight", bic=best["bic"], chi2=best["chi2"])
    return out


def events(run, track, A, seg):
    """Frames of one run where the ball was touched or bounced."""
    from ball_track import warp
    from ground_tracks import carry

    def bend(t):
        """Image acceleration at t in that frame's own pixels, camera motion removed."""
        if t in (run[0], run[-1]):
            return np.inf
        before = warp(carry(A, seg, t - 1, t), track[t - 1][0])
        after = warp(carry(A, seg, t + 1, t), track[t + 1][0])
        return np.linalg.norm(after - 2 * track[t][0] + before)

    # Only a sudden change of the ball's motion in the image marks an event.
    # Passing in front of a player does not: every long ball crosses several.
    marks = {run[0], run[-1]} | {t for t in run[1:-1] if bend(t) > KINK}
    # Neighbouring marks are one event: keep the sharpest bend of each cluster,
    # and split long clusters (a dribble) so a kick out of one is still a mark.
    marks, kept = sorted(marks), []
    for t in marks:
        if kept and t - kept[-1][-1] <= 2 and len(kept[-1]) < 8:
            kept[-1].append(t)
        else:
            kept.append([t])
    return [max(group, key=bend) for group in kept]


def segment(run, track, seq, cameras, A, seg, fps):
    """Cheapest split of one run into rolls and flights (dynamic programme)."""
    marks = events(run, track, A, seg)
    seen = [t for t in run if track[t][1]]

    def cost(a, b):
        obs = [(t / fps, track[t][0], cameras[t], t) for t in seen if a <= t <= b]
        if len(obs) < 2:
            return {"model": "roll", "chi2": 0.0, "bic": 0.0, "n": len(obs)}
        return piece(obs, (seq[obs[0][3]]["boxes"], seq[obs[-1][3]]["boxes"]))

    best = {0: (0.0, None, None)}
    for j in range(1, len(marks)):
        options = []
        for i in range(j):
            # The neighbouring mark is always allowed, however far away it is.
            if marks[j] - marks[i] > LONGEST and i != j - 1:
                continue
            verdict = cost(marks[i], marks[j])
            options.append((best[i][0] + verdict["bic"], i, verdict))
        best[j] = min(options, key=lambda o: o[0])
    pieces, j = [], len(marks) - 1
    while j:
        _, i, verdict = best[j]
        pieces.append((marks[i], marks[j], verdict))
        j = i
    return pieces[::-1]


def flights(seq, cameras, A, seg, size, fps):
    """The image track, and every piece of it with its verdict."""
    from ball_track import image_track

    track = image_track(seq, A, seg, size[0])
    ok = [x is not None and c is not None for x, c in zip(track, cameras, strict=True)]
    runs, cur = [], []
    for t, good in enumerate(ok):
        if good and (not cur or seg[t] == seg[cur[0]]):
            cur.append(t)
        else:
            if len(cur) >= 3:
                runs.append(cur)
            cur = [t] if good else []
    if len(cur) >= 3:
        runs.append(cur)
    pieces = []
    for run in runs:
        pieces += segment(run, track, seq, cameras, A, seg, fps)
    return track, pieces


def path(verdict, fps):
    """Frames and 3D ball centres of an accepted flight."""
    best = verdict["arc"]
    frames = np.arange(verdict["from"], verdict["to"] + 1)
    tau = (frames - verdict["from"]) / fps
    return frames, arc(best["x"], tau, best["a"], best["b"], best["span"])


def track(seq, cal, cameras, A, seg, size, fps):
    """Per frame {"xy", "z", "seen", "air"} or None; a drop-in for `ball_track.ground`.

    `z` is the height of the ball's underside above the pitch, 0 on the ground.
    """
    from ball_track import ground

    out = [
        None if b is None else {**b, "z": 0.0, "air": False}
        for b in ground(seq, cal, A, seg, size, fps)
    ]
    image, pieces = flights(seq, cameras, A, seg, size, fps)
    for _, _, verdict in pieces:
        if verdict["model"] != "flight":
            continue
        if verdict["from"] == 0 or verdict["to"] == len(seq) - 1:
            # The clip starts or ends in mid-flight: that end is not a contact,
            # so the arc cannot be solved. Better no ball than a wrong one.
            for t in range(verdict["from"], verdict["to"] + 1):
                out[t] = None
            continue
        for t, p in zip(*path(verdict, fps), strict=True):
            out[t] = {
                "xy": np.round(p[:2], 2).tolist(),
                "z": round(max(0.0, float(p[2]) - RADIUS), 2),
                "seen": bool(image[t][1]),
                "air": True,
            }
    return out


def dump(name, first, last):
    from ball_track import image_track, warp

    _, seq, cal, _, A, seg, size = prepare(name)
    track = image_track(seq, A, seg, size[0])
    for t in range(first, last):
        f, x = seq[t], track[t]
        if x is None:
            print(t, f["frame"], f["mode"][:6], None)
            continue
        g = None if cal[t] is None else warp(np.linalg.inv(cal[t]), x[0])
        boxes = f["boxes"]
        feet = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
        d = np.linalg.norm(feet - x[0], axis=1)
        j = int(np.argmin(d))
        print(
            t,
            f["frame"],
            f["mode"][:6],
            "uv",
            np.round(x[0], 1),
            "seen" if x[1] else "fill",
            "ground",
            None if g is None else np.round(g, 1),
            f"foot {d[j]:.0f}px (h {boxes[j, 3] - boxes[j, 1]:.0f})",
        )


def find(names):
    for name in names:
        spec, seq, _, cameras, A, seg, size = prepare(name)
        _, pieces = flights(seq, cameras, A, seg, size, spec["fps"])
        print(name, len(pieces), "pieces", flush=True)
        for _, _, v in pieces:
            if v["model"] != "flight":
                continue
            arc_ = v["arc"]
            print(
                f"  {v['from']:3d}-{v['to']:3d} flight n {v['n']:2d}"
                f" {arc_['ends'][0]}->{arc_['ends'][1]}"
                f" | roll bic {v['roll_bic']:8.1f} arc bic {v['bic']:7.1f}"
                f" rms {arc_['rms']:4.1f} px"
                f" | apex {arc_['apex']:4.1f} m launch {arc_['launch']:4.1f} m/s"
                f" reach {arc_['reach']:4.1f} m in {arc_['aloft']:.2f} s"
                f" | g' {arc_['x'][0]:4.1f} drag {arc_['x'][1]:.3f}"
                f" wait {arc_['x'][2]:.2f} s"
            )
        near = [
            (v["from"], v["to"], round(v["arc"]["apex"], 1), round(v["arc"]["rms"], 1))
            for _, _, v in pieces
            if v["model"] == "roll" and "arc" in v and v["arc"]["apex"] >= LOWEST
        ]
        print("  rolls where an arc had apex over", LOWEST, "m:", near)


def truth(name):
    """Annotated ball centres by frame number, where the clip has labels."""
    from ground_eval import LABELS

    clip = "SNGS-023" if name == "SNGS-023-full" else name
    if clip not in LABELS:
        return {}
    d = json.loads((LABELS[clip] / clip / "Labels-GameState.json").read_bytes())
    number = {im["image_id"]: int(im["file_name"][:6]) for im in d["images"]}
    out = {}
    for a in d["annotations"]:
        if a.get("category_id") == 4 and a.get("bbox_image"):
            b = a["bbox_image"]
            out[number[a["image_id"]]] = np.array(
                [b["x"] + b["w"] / 2, b["y"] + b["h"] / 2]
            )
    return out


def left_out(obs, a, b):
    """Leave each inner detection out in turn: pixel error of the arc and of the roll there."""
    arc_err, roll_err = [], []
    span = obs[-1][0] - obs[0][0]
    for i in range(1, len(obs) - 1):
        rest = obs[:i] + obs[i + 1 :]
        x, _ = fit_arc(rest, a, b)
        point = arc(x, [obs[i][0] - obs[0][0]], a, b, span)
        arc_err.append(np.linalg.norm(pixels(point, [obs[i]])))
        xr, _ = fit_roll(rest)
        roll_err.append(np.linalg.norm(pixels(roll(xr, [obs[i][0]]), [obs[i]])))
    return np.array(arc_err), np.array(roll_err)


def evaluate(names):
    """Every accepted flight: held-out reprojection, physics, labels, apparent size."""
    from ball_track import warp
    from detector_eval import BALL_REACH

    result = {}
    for name in names:
        spec, seq, cal, cameras, A, seg, size = prepare(name)
        fps = spec["fps"]
        image, pieces = flights(seq, cameras, A, seg, size, fps)
        labels = truth(name)
        rows = []
        for _, _, v in pieces:
            if v["model"] != "flight":
                continue
            best = v["arc"]
            obs = [
                (t / fps, image[t][0], cameras[t], t)
                for t in range(v["from"], v["to"] + 1)
                if image[t][1]
            ]
            arc_err, roll_err = left_out(obs, best["a"], best["b"])
            frames, points = path(v, fps)
            # Where the track only interpolated, the labels are an outside check.
            gaps = {"n": 0, "arc": [], "line": [], "ground_m": []}
            hits = {"n": 0, "arc": 0, "track": 0}
            for t, p in zip(frames, points, strict=True):
                gt = labels.get(seq[t]["frame"])
                if gt is None:
                    continue
                model = project(cameras[t], p)
                hits["n"] += 1
                hits["arc"] += bool(np.linalg.norm(model - gt) <= BALL_REACH)
                hits["track"] += bool(np.linalg.norm(image[t][0] - gt) <= BALL_REACH)
                if not image[t][1]:
                    gaps["n"] += 1
                    gaps["arc"].append(float(np.linalg.norm(model - gt)))
                    gaps["line"].append(float(np.linalg.norm(image[t][0] - gt)))
            # How far the as-if-on-the-ground position is from the arc's.
            flat = np.array([warp(np.linalg.inv(cal[t]), image[t][0]) for t in frames])
            off = np.linalg.norm(flat - points[:, :2], axis=1)
            # Apparent size: the detector's box against 0.22 m at each depth.
            size_ratio = {"arc": [], "ground": []}
            for t, p, g in zip(frames, points, flat, strict=True):
                boxes = [b for b in seq[t]["balls"]]
                if not image[t][1] or not boxes:
                    continue
                box = min(
                    boxes,
                    key=lambda b: np.hypot(
                        (b[0] + b[2]) / 2 - image[t][0][0],
                        (b[1] + b[3]) / 2 - image[t][0][1],
                    ),
                )
                seen = min(box[2] - box[0], box[3] - box[1])
                K, R, tvec = cameras[t]
                for key, where in (("arc", p), ("ground", np.r_[g, RADIUS])):
                    depth = (R @ where + tvec)[2]
                    size_ratio[key].append(seen / (K[0, 0] * 0.22 / depth))
            ends = []
            for t, p in ((v["from"], best["a"]), (v["to"], best["b"])):
                boxes = seq[t]["boxes"]
                feet = np.array(
                    [backproject(cameras[t], [(b[0] + b[2]) / 2, b[3]]) for b in boxes]
                )
                ends.append(
                    float(np.linalg.norm(feet[:, :2] - p[:2], axis=1).min())
                    if len(feet)
                    else None
                )
            row = {
                "frames": [int(v["from"]), int(v["to"])],
                "detections": v["n"],
                "ends": best["ends"],
                "aloft_s": best["aloft"],
                "reach_m": best["reach"],
                "apex_m": best["apex"],
                "launch_mps": best["launch"],
                "gravity": float(best["x"][0]),
                "drag": float(best["x"][1]),
                "rms_px": best["rms"],
                "left_out_px": {
                    "arc_median": float(np.median(arc_err)),
                    "arc_p90": float(np.percentile(arc_err, 90)),
                    "roll_median": float(np.median(roll_err)),
                    "roll_p90": float(np.percentile(roll_err, 90)),
                },
                "ground_position_off_m": {
                    "median": float(np.median(off)),
                    "max": float(off.max()),
                },
                "nearest_player_m": ends,
                "inside_pitch": bool(
                    (np.abs(points[:, 0]) <= 53.5).all()
                    and (np.abs(points[:, 1]) <= 35).all()
                ),
                "labels": hits,
                "undetected_frames_px": {
                    "n": gaps["n"],
                    "arc_median": float(np.median(gaps["arc"])) if gaps["n"] else None,
                    "line_median": float(np.median(gaps["line"]))
                    if gaps["n"]
                    else None,
                },
                "apparent_size_ratio": {
                    k: float(np.median(r)) if r else None for k, r in size_ratio.items()
                },
            }
            rows.append(row)
            print(name, json.dumps(row), flush=True)
        # The same size ratio on frames the ball is taken to be on the ground.
        aloft = {t for r in rows for t in range(r["frames"][0], r["frames"][1] + 1)}
        base = []
        for t, f in enumerate(seq):
            if t in aloft or image[t] is None or not image[t][1] or cal[t] is None:
                continue
            if cameras[t] is None or not f["balls"]:
                continue
            box = max(f["balls"], key=lambda b: b[4])
            K, R, tvec = cameras[t]
            g = np.r_[warp(np.linalg.inv(cal[t]), image[t][0]), RADIUS]
            base.append(
                min(box[2] - box[0], box[3] - box[1])
                / (K[0, 0] * 0.22 / (R @ g + tvec)[2])
            )
        result[name] = {
            "flights": rows,
            "size_ratio_on_ground_frames": float(np.median(base)) if base else None,
        }
        print(
            name,
            "size ratio on ground frames",
            result[name]["size_ratio_on_ground_frames"],
        )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "flights.json").write_text(json.dumps(result, indent=1))


def draw(names):
    """Each accepted flight over one of its frames: the ball's path in the air
    (yellow), its shadow on the pitch (dark), the as-if-on-the-ground positions
    (red) and the detections (white rings), all carried into that frame."""
    import cv2
    from ball_track import warp
    from demo_inputs import ROOT
    from ground_tracks import carry

    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        spec, seq, _, cameras, A, seg, size = prepare(name)
        image, pieces = flights(seq, cameras, A, seg, size, spec["fps"])
        for _, _, v in pieces:
            if v["model"] != "flight":
                continue
            frames, points = path(v, spec["fps"])
            ref = int(frames[len(frames) * 2 // 3])
            img = cv2.imread(str(ROOT / name / "rgb" / f"{seq[ref]['frame']:06d}.jpg"))
            pad = 700
            canvas = np.zeros((size[1], size[0] + 2 * pad, 3), np.uint8)
            canvas[:, pad : pad + size[0]] = img

            def at(t, uv, ref=ref, pad=pad, A=A, seg=seg):
                q = warp(carry(A, seg, int(t), ref), uv)
                return int(q[0] + pad), int(q[1])

            for t, p in zip(frames, points, strict=True):
                air = at(t, project(cameras[t], p))
                shadow = at(t, project(cameras[t], np.r_[p[:2], 0.0]))
                flat = at(t, image[t][0])
                cv2.line(canvas, air, shadow, (60, 60, 60), 1, cv2.LINE_AA)
                cv2.circle(canvas, shadow, 3, (30, 30, 30), -1, cv2.LINE_AA)
                cv2.circle(canvas, air, 4, (0, 230, 255), -1, cv2.LINE_AA)
                if image[t][1]:
                    cv2.circle(canvas, flat, 7, (255, 255, 255), 1, cv2.LINE_AA)
                if (t - frames[0]) % 8 == 0:
                    label = f"{t}: {max(0.0, p[2] - RADIUS):.1f} m"
                    cv2.putText(
                        canvas,
                        label,
                        (air[0] + 8, air[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
            xs = [at(t, image[t][0])[0] for t in frames]
            ys = [at(t, image[t][0])[1] for t in frames]
            x0, x1 = max(0, min(xs) - 220), min(canvas.shape[1], max(xs) + 220)
            y0, y1 = max(0, min(ys) - 200), min(size[1], max(ys) + 260)
            file = OUT / f"{name}-{v['from']}-{v['to']}.jpg"
            cv2.imwrite(str(file), canvas[y0:y1, x0:x1])
            print(file, canvas[y0:y1, x0:x1].shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("stage", choices=("dump", "find", "evaluate", "draw"))
    parser.add_argument("rest", nargs="*")
    args = parser.parse_args()
    if args.stage == "dump":
        dump(args.rest[0], int(args.rest[1]), int(args.rest[2]))
    else:
        {"find": find, "evaluate": evaluate, "draw": draw}[args.stage](
            args.rest or CLIPS
        )
