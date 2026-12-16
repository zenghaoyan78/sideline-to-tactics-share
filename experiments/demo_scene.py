"""Assemble continuous display frames from the per-frame inference cached by clip_gpu.py."""

import argparse
import json
import os
from collections import Counter
from itertools import pairwise
from pathlib import Path
from tempfile import NamedTemporaryFile

import ball_flight
import conserve
import cv2
import facing
import numpy as np
import pose_smooth
import posture
from demo_inputs import ROOT
from heading_flip import decide, median3, velocity
from match_pose import candidate, plane_camera
from scene_snapshot import pitch_footprint
from temporal_eval import wrap

LEAD = 12  # frames a calibration may be carried past the last accepted frame
HEADING = Path(".runtime/heading-flip/method.json")  # written by heading_eval.py fit
LIFT = (
    "full"  # temporal lifter for the near figures ("", "lite" or "full"); see lift.py
)
LIFT_WEIGHT = (
    64.0  # per second: how much the lifted chest direction counts in the heading
)
MIRROR = facing.MIRROR
RAW_KEYS = (
    "foot_xyz_m",
    "level",
    "yaw_deg",
    "knees_deg",
    "joints_world_m",
    "detail_weight",
)


def write(path, data):
    with NamedTemporaryFile(
        mode="w", dir=path.parent, suffix=".part", delete=False
    ) as temporary:
        json.dump(data, temporary, allow_nan=False, separators=(",", ":"))
    Path(temporary.name).replace(path)


def smooth_joints(p, yaw, knees, reverse=False):
    """Display-only forward kinematics. Preserve limb lengths and the foot anchor.

    `reverse` exchanges the left and right joint labels first: the limbs stay
    where the model put them and the torso faces the other way.
    """
    joints = np.array(p["joints_world_m"])
    start = p["yaw_deg"]
    if reverse:
        joints, start = joints[MIRROR], start + 180
    result = joints.copy()
    for hip, knee, ankle, target in zip(
        (11, 12), (13, 14), (15, 16), knees, strict=True
    ):
        upper = joints[hip] - joints[knee]
        shin = joints[ankle] - joints[knee]
        u = upper / max(np.linalg.norm(upper), 1e-10)
        v = shin - u * (shin @ u)
        if np.linalg.norm(v) > 1e-8:
            a = np.radians(target)
            result[ankle] = joints[knee] + np.linalg.norm(shin) * (
                np.cos(a) * u + np.sin(a) * v / np.linalg.norm(v)
            )
    result[:, :2] += joints[15:17, :2].mean(axis=0) - result[15:17, :2].mean(axis=0)
    result[:, 2] += joints[15:17, 2].min() - result[15:17, 2].min()
    theta = np.radians(wrap(yaw - start))
    rot = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    foot = np.array(p["foot_xyz_m"][:2])
    result[:, :2] = (result[:, :2] - foot) @ rot + foot
    return np.round(result, 4).tolist()


def angles(joints):
    """Torso yaw and knee angles exactly as the M3 renderer shows them."""
    j = np.asarray(joints)
    lateral = (j[5] - j[6] + j[11] - j[12]) / 2
    up = (j[5] + j[6] - j[11] - j[12]) / 2
    normal = np.cross(lateral, up)
    a = j[[11, 12]] - j[[13, 14]]
    b = j[[15, 16]] - j[[13, 14]]
    cos = (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return (
        float(np.degrees(np.arctan2(normal[1], normal[0])) % 360),
        np.degrees(np.arccos(np.clip(cos, -1, 1))).tolist(),
    )


def hold(path, reach=3):
    """Display-only: bridge pose drop-outs of at most `reach` frames inside a track.

    A marker that has a position but no skeleton, with real skeletons of its own
    track on both sides no more than `reach` missing frames apart, takes their
    blend. Arrow-only markers are bridged the same way. Nothing is extended past
    the last real pose, and nothing is bridged between two poses that face more
    than 90 degrees apart. A bridged marker draws an arrow only if both ends draw
    theirs. Every such marker is flagged `held`; raw fields are left untouched.
    """
    rank = {"position": 0, "heading": 1, "skeleton": 2}
    count = 0
    for kind in ("skeleton", "heading"):
        have = [(t, p) for t, p in path if rank[p["smoothLevel"]] >= rank[kind]]
        times = np.array([t for t, _ in have])
        for t, p in path:
            if rank[p["smoothLevel"]] >= rank[kind] or not len(times):
                continue
            i = np.searchsorted(times, t)
            # Nobody saw this person here: keep them facing the way both ends do.
            unseen = kind == "heading" and p["filled"]
            limit = conserve.REACH if unseen else reach
            if i == 0 or i == len(times) or times[i] - times[i - 1] - 1 > limit:
                continue
            a, b = have[i - 1], have[i]
            turn = wrap(b[1]["smoothYaw"] - a[1]["smoothYaw"])
            unsure = a[1]["withheld"] or b[1]["withheld"]
            if abs(turn) > 90 or (kind == "heading" and unsure):
                continue
            w = (t - a[0]) / (b[0] - a[0])
            if kind == "skeleton":
                rel = [
                    np.array(q["smoothJoints"]) - [*q["foot"], 0.0] for _, q in (a, b)
                ]
                joints = (1 - w) * rel[0] + w * rel[1] + [*p["foot"], 0.0]
                yaw, knees = angles(joints)
                p.update(
                    smoothJoints=np.round(joints, 4).tolist(),
                    smoothYaw=yaw,
                    smoothKnees=knees,
                )
            else:
                p["smoothYaw"] = float((a[1]["smoothYaw"] + w * turn) % 360)
            p.update(smoothLevel=kind, held=True, withheld=bool(unsure))
            count += 1
    return count


def camera_for(K, H, size):
    """Camera pose that reproduces calibration H with intrinsics K.

    The closed-form split of a homography leaves the feet tens of pixels off
    when H and K come from different frames, so it only seeds a least-squares
    fit over the pitch points in view.
    """
    from ground_tracks import GRID, warp

    start = plane_camera({"K": K}, H, "consensus")
    if start is None:
        return None
    K, R, t = start
    uv, w = warp(H, GRID)
    seen = (w * np.sign(w[np.argmax(np.abs(w))]) > 0) & (uv[:, 0] > 0)
    seen &= (uv[:, 0] < size[0]) & (uv[:, 1] > 0) & (uv[:, 1] < size[1])
    if seen.sum() < 6:
        return start
    ok, turn, shift = cv2.solvePnP(
        np.c_[GRID[seen], np.zeros(seen.sum())],
        uv[seen],
        K,
        None,
        cv2.Rodrigues(R)[0],
        t.reshape(3, 1).copy(),
        useExtrinsicGuess=True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    R, t = cv2.Rodrigues(turn)[0], shift.reshape(3)
    return (K, R, t) if ok and (-R.T @ t)[2] > 0 else start


def nearest(values):
    """Each frame's own value, or the one from the closest frame that has it."""
    have = [i for i, v in enumerate(values) if v is not None]
    return [
        values[min(have, key=lambda i: abs(i - t))] if have else None
        for t in range(len(values))
    ]


def lenses(seq):
    """Camera intrinsics per frame, from frames whose own camera passed the gate.

    A frame recovered from a subset of landmarks still carries the intrinsics
    of the camera the gate threw out, and its focal length can be anything.
    """
    good = [f["K"] if f["mode"] == "native-camera" else None for f in seq]
    return nearest(good if any(K is not None for K in good) else [f["K"] for f in seq])


def median_knees(t, knees):
    """Three-frame median of both knee angles inside gap-free runs."""
    knees = np.asarray(knees, float)
    out = knees.copy()
    for i in range(1, len(t) - 1):
        if t[i] - t[i - 1] == 1 and t[i + 1] - t[i] == 1:
            out[i] = np.median(knees[i - 1 : i + 2], axis=0)
    return out


def bundle(name):
    import fixed_camera  # It imports this module.
    from ground_eval import OUT, draw
    from ground_tracks import chain, flow, inside, link, load
    from team_colors import box_colours, per_frame, roles, shirts, split, swatch

    folder = ROOT / name
    spec, seq = load(name)
    fps, n = spec["fps"], len(seq)
    method = json.loads((OUT / "method.json").read_text())
    size, steps = flow(name)
    A, seg = chain(steps)
    # One camera position for the clip, unless it is being carried; then the
    # frames vote. The per-frame layer keeps its own calibration, and a refused
    # frame that borrows one stays a refused frame.
    camera = fixed_camera.settle(name, seq, size, A, seg, method, LEAD)
    votes, cal = camera["votes"], camera["cal"]
    ids = link(seq, A, seg, gap=method["gap"])
    ids, joins = conserve.stitch(
        seq, ids, cal, size, fps, colours=box_colours(name, seq)
    )
    shown = draw(seq, ids, cal, fps, method["filter"], fill=conserve.REACH)
    trail = {}
    for frame in shown:
        for m in frame:
            trail.setdefault(m["track"], []).append(m["xy"])
    where = {k: np.median(v, axis=0) for k, v in trail.items()}
    drawn = {k for k, xy in where.items() if inside(xy)}
    samples = shirts(name, seq, ids, drawn)
    centre, _, label = split(samples)
    role, left = roles(label, where, samples) if centre is not None else ({}, 0)
    kit = per_frame(samples, centre, label, n) if centre is not None else {}
    side = {left: "left", 1 - left: "right"}
    intrinsics = lenses(seq)
    cameras = [
        None if K is None or H is None else camera_for(np.asarray(K), H, size)
        for K, H in zip(intrinsics, cal, strict=True)
    ]

    def team(k, t):
        if k not in kit:
            return "unknown"
        return side.get(int(kit[k][t]), role[k])

    # Whoever is crouching or on the ground, from the height of their box.
    tall = posture.heights(seq, ids, cal, cameras, size)
    low = posture.down(tall)

    def fuse(t, j, xy):
        """What the pose model saw of box j, against the stabilised calibration."""
        f = seq[t]
        pose = f["poses"][j] if f["poses"] else None
        if pose is None:
            return None
        box = f["boxes"][j].tolist()
        row = candidate(j, box, pose, cal[t], cameras[t])
        conf = np.min(np.array(pose["peak"])[:2], axis=0)
        if box[3] - box[1] < 36 or np.median(conf[[5, 6, 11, 12]]) < 0.35:
            return None
        away, right = facing.axes(cal[t], xy)
        along, nose = facing.observe(pose["xy_px"])
        return {
            "row": row,
            "away": away,
            "yaws": facing.hypotheses(along, nose, away, right),
            "conf": conf.tolist(),
            "uv": pose["xy_px"],
        }

    frames_out, paths, seen = [], {}, {}
    skeletons, pending = [], []
    continuity = {"model": [], "placed": [], "before": [], "after": []}
    for t, f in enumerate(seq):
        raw = {p["id"]: p for p in f["players"]}
        people, used = [], set()
        for m in shown[t]:
            k, j = m["track"], m["j"]
            if k not in drawn:
                continue
            p = {
                "id": k,
                "team": team(k, t),
                "foot": np.round(m["xy"], 3).tolist(),
                "box": None if j is None else np.round(f["boxes"][j], 1).tolist(),
                "filled": j is None,
                "held": False,
                "reversed": False,
                "withheld": False,
                "foot_xyz_m": None,
                "level": "position",
                "yaw_deg": None,
                "knees_deg": None,
                "joints_world_m": None,
                "detail_weight": 0.0,
                "smoothLevel": "position",
                "smoothYaw": None,
                "smoothKnees": None,
                "priorYaw": None,
            }
            if (t, k) in low:
                p["low"] = round(low[t, k], 2)
            if j in raw:
                used.add(j)
                p.update({key: raw[j][key] for key in RAW_KEYS})
                if p["joints_world_m"] is not None:
                    p["joints_world_m"] = np.round(p["joints_world_m"], 4).tolist()
            if j is not None:
                seen[id(p)] = fuse(t, j, m["xy"])
            people.append(p)
            paths.setdefault(k, []).append((t, p))
        # Per-frame detections the stabilised layer does not draw are kept for
        # the "before" view only.
        for j, r in raw.items():
            if j not in used:
                people.append(
                    {
                        "id": int(ids[t][j]),
                        "team": "unknown",
                        "foot": None,
                        "box": np.round(f["boxes"][j], 1).tolist(),
                        "filled": False,
                        "held": False,
                        "reversed": False,
                        "withheld": False,
                        "smoothLevel": r["level"],
                        "smoothYaw": None,
                        "smoothKnees": None,
                        "priorYaw": None,
                        **{key: r[key] for key in RAW_KEYS},
                    }
                )
        frames_out.append((f, votes[t], people))

    # Stabilised layer. The heading comes from the image and is settled along
    # each track; the figure's torso is then turned to face the same way.
    prior = json.loads(HEADING.read_text())["chosen"]["v3"]
    residual = []
    # Optional: limbs from a temporal 2D-to-3D lifter instead of per-frame depth.
    lifter = os.environ.get("RV_LIFT", LIFT)
    model = None
    if lifter:
        import lift

        model = lift.load(lifter)
    facing_check = {"model": [0, 0], "lifted": [0, 0], "arrow": [0, 0]}
    lift_weight = float(os.environ.get("RV_LIFT_WEIGHT", LIFT_WEIGHT))
    for path in paths.values():
        speed = velocity([t for t, _ in path], [p["foot"] for _, p in path], fps)
        for (_, p), v in zip(path, speed, strict=True):
            p["v"] = np.round(v, 2).tolist()
        have = [(t, p, seen[id(p)]) for t, p in path if seen.get(id(p))]
        if not have:
            continue
        times = np.array([t for t, _, _ in have])
        lifted, extra = {}, None
        if model is not None:
            lifted = lift.lift(
                model,
                times,
                np.array([np.asarray(g["uv"])[:17, :2] for _, _, g in have]),
                np.array([np.asarray(g["conf"])[:17] for _, _, g in have]),
                np.array(
                    [
                        g["row"]["bbox_xyxy"][3] - g["row"]["bbox_xyxy"][1]
                        for _, _, g in have
                    ]
                ),
                cameras,
                lift.STANDING,
            )
            # The lifted chest direction as one more vote for each hypothesis,
            # only where the person is near enough for a full figure: on small
            # far players the lifter's chest flips from frame to frame.
            # Under swapped left/right labels the chest is the other way round.
            extra = np.zeros((len(have), 4))
            for i, t_i in enumerate(times):
                near = have[i][2]["row"]["level"] == "skeleton"
                if int(t_i) in lifted and lift_weight > 0 and near:
                    chest = lift.chest(lifted[int(t_i)])
                    implied = chest + 180 * (np.arange(4) >= 2)
                    extra[i] = (
                        lift_weight
                        / fps
                        * np.abs(wrap(np.asarray(have[i][2]["yaws"]) - implied))
                        / 180
                    )
        state, chosen, margin = facing.settle(
            [g["yaws"] for _, _, g in have],
            times,
            fps,
            facing.NOSE,
            facing.SWAP,
            extra=extra,
        )
        after = median3(chosen, times)
        figures = []
        for i, (t_i, p, g) in enumerate(have):
            swapped = bool(state[i] >= 2)
            p.update(
                smoothLevel="heading",
                smoothYaw=float(after[i]),
                reversed=swapped,
                withheld=bool(margin[i] < facing.MARGIN),
            )
            row = g["row"]
            if row["level"] == "skeleton" and t_i in lifted:
                foot = np.array(row["foot_xyz_m"])
                w = lifted[t_i]
                w = w - [*w[[15, 16], :2].mean(axis=0), w[[15, 16], 2].min()]
                lifted_joints = w + [foot[0], foot[1], 0.0]
                # Which way each source puts the chest, for sprinting players
                # (an independent check: neither reads the direction of travel).
                if np.hypot(*p["v"]) >= 5:
                    course = np.degrees(np.arctan2(p["v"][1], p["v"][0]))
                    for key, yaw in (
                        ("model", row["yaw_deg"]),
                        ("lifted", angles(lifted_joints)[0]),
                        ("arrow", None if p["withheld"] else p["smoothYaw"]),
                    ):
                        if yaw is not None:
                            facing_check[key][0] += abs(float(wrap(yaw - course))) < 45
                            facing_check[key][1] += 1
                row = dict(
                    row,
                    joints_world_m=lifted_joints.tolist(),
                    knees_deg=angles(lifted_joints)[1],
                )
                g["row"] = row
            if row["level"] == "skeleton":
                joints = np.array(row["joints_world_m"])
                knees = row["knees_deg"]
                if swapped:
                    joints, knees = joints[facing.MIRROR], knees[::-1]
                joints = facing.turn_torso(joints, chosen[i], g["away"])
                figures.append((i, joints, knees))
            elif p["withheld"]:  # An arrow-only marker without its arrow.
                p.update(smoothLevel="position", smoothYaw=None)
        if figures:
            knees = median_knees(
                times[[i for i, _, _ in figures]], [k for _, _, k in figures]
            )
            for (i, joints, _), bend in zip(figures, knees, strict=True):
                _, p, g = have[i]
                start = angles(joints)[0]
                residual.append(abs(float(wrap(after[i] - start))))
                posed = {
                    "joints_world_m": joints,
                    "yaw_deg": start,
                    "foot_xyz_m": g["row"]["foot_xyz_m"],
                }
                out = np.array(smooth_joints(posed, after[i], bend))
                out[:, :2] += np.array(p["foot"]) - g["row"]["foot_xyz_m"][:2]
                p.update(
                    smoothLevel="skeleton",
                    smoothJoints=np.round(out, 4).tolist(),
                    smoothKnees=bend.tolist(),
                )
            # The limbs' movement settled along the track, bones held at length.
            rows = [have[i] for i, _, _ in figures]
            times = [t for t, _, _ in rows]
            joints = np.array([p["smoothJoints"] for _, p, _ in rows])
            feet = np.array([p["foot"] for _, p, _ in rows])
            yaws = np.array([p["smoothYaw"] for _, p, _ in rows])
            conf = np.array([g["conf"] for _, _, g in rows])
            skeletons.append(
                {
                    "times": times,
                    "joints": np.round(joints, 4).tolist(),
                    "feet": feet.tolist(),
                    "yaws": yaws.tolist(),
                    "conf": np.round(conf, 3).tolist(),
                }
            )
            pending.append((rows, times, joints, feet, yaws, conf))
        # The heading the display drew before: torso normal from the model's
        # depth, settled over two hypotheses. Kept for side-by-side review.
        old = [(t, p, g) for t, p, g in have if g["row"]["yaw_deg"] is not None]
        if old:
            result = decide(
                {
                    "t": np.array([t for t, _, _ in old]),
                    "yaw": [g["row"]["yaw_deg"] for _, _, g in old],
                    "fps": fps,
                },
                prior,
            )
            for (_, p, _), value, drawn_before in zip(
                old, result["yaw"], result["shown"], strict=True
            ):
                if drawn_before:
                    p["priorYaw"] = float(value)
    # How much to settle the limbs: chosen on this clip's own skeletons by
    # leave-one-out prediction, which needs no labels.
    sigma, loo = (
        pose_smooth.width(
            [
                (times, joints, feet, yaws, conf)
                for _, times, joints, feet, yaws, conf in pending
            ]
        )
        if pending
        else (0.0, {})
    )
    for rows, times, joints, feet, yaws, conf in pending:
        settled = pose_smooth.settle(times, joints, feet, yaws, conf, sigma)
        # Where the image error of the drawn figure comes from: the model's
        # own joints, then the same joints moved onto the settled foot point.
        model = np.array([g["row"]["joints_world_m"] for _, _, g in rows])
        placed = model.copy()
        placed[:, :, :2] += (
            feet - np.array([g["row"]["foot_xyz_m"][:2] for _, _, g in rows])
        )[:, None, :]
        for key, shown in (
            ("model", model),
            ("placed", placed),
            ("before", joints),
            ("after", settled),
        ):
            local = np.array(
                [
                    pose_smooth.to_body(j, f, y)
                    for j, f, y in zip(shown, feet, yaws, strict=True)
                ]
            )
            err = []
            for (t, _, g), j in zip(rows, shown, strict=True):
                if cameras[t] is None:
                    continue
                K, R, tv = cameras[t]
                x = (j @ R.T + tv) @ K.T
                uv = x[:, :2] / x[:, 2:3]
                sure = np.array(g["conf"]) >= 0.5
                span = g["row"]["bbox_xyxy"][3] - g["row"]["bbox_xyxy"][1]
                err += (
                    np.linalg.norm(uv - np.array(g["uv"]), axis=1)[sure] / span
                ).tolist()
            continuity[key].append(
                {
                    "jitter": pose_smooth.jitter(times, local, fps),
                    "spread": pose_smooth.limb_spread(shown),
                    "reprojection": err,
                }
            )
        if sigma > 0:
            for (_, p, _), j in zip(rows, settled, strict=True):
                p["smoothJoints"] = np.round(j, 4).tolist()
                p["smoothKnees"] = angles(j)[1]
    held = sum(hold(path) for path in paths.values())
    pose_smooth.OUT.mkdir(parents=True, exist_ok=True)
    write(pose_smooth.OUT / f"{name}-tracks.json", skeletons)

    def summary(rows):
        if not rows:
            return None
        # A very short clip can leave every list empty; concatenate needs one array.
        empty = np.zeros(0)
        jit = np.concatenate([empty] + [r["jitter"].ravel() for r in rows if len(r["jitter"])])
        spread = np.concatenate([empty] + [r["spread"] for r in rows if len(r["spread"])])
        err = np.concatenate([empty] + [np.asarray(r["reprojection"]) for r in rows])
        return {
            "jitterMedian": float(np.median(jit)) if len(jit) else None,
            "jitterP90": float(np.percentile(jit, 90)) if len(jit) else None,
            "limbSpreadMedian": float(np.nanmedian(spread)) if len(spread) else None,
            "reprojectionMedian": float(np.median(err)) if len(err) else None,
            "reprojectionP90": float(np.percentile(err, 90)) if len(err) else None,
        }

    import ball_path

    ball_path.attach(name, seq)
    balls = ball_flight.track(seq, cal, cameras, A, seg, size, fps)
    # Where the drawn ball falls in the picture, to score the replay against labels.
    # A ball on the ground was placed through the pitch calibration, so it goes
    # back the same way; a ball in the air goes back through the camera.
    drawn_uv = []
    for t, b in enumerate(balls):
        if b is None or seq[t]["mode"] == "rejected":
            drawn_uv.append(None)
        elif not b["air"]:
            uv = cal[t] @ [*b["xy"], 1.0]
            drawn_uv.append(np.round(uv[:2] / uv[2], 1).tolist())
        elif cameras[t] is not None:
            middle = np.r_[b["xy"], b["z"] + ball_flight.RADIUS]
            drawn_uv.append(
                np.round(ball_flight.project(cameras[t], middle), 1).tolist()
            )
        else:
            drawn_uv.append(None)
    write(
        folder / "ball-uv.json", {"frames": [f["frame"] for f in seq], "uv": drawn_uv}
    )
    out = []
    for t, (f, v, people) in enumerate(frames_out):
        own = f["mode"] != "rejected"
        stable = pitch_footprint(v["H"], *size) if v["H"] is not None else None
        row = {
            "frame": f["frame"],
            "mode": f["mode"],
            "reason": f["reason"],
            "visible": f["visible"],
            "visibleSmooth": stable if own else None,
            "players": people if own else [],
        }
        if own and balls[t]:
            row["ball"] = balls[t]
        if not own and people:
            # Opt-in layer; the default view keeps a refused frame empty.
            row["carried"] = {
                "players": people,
                "visible": stable,
                "span": v["span"],
            }
        out.append(row)

    def steps_over(key, limit=12.0):
        """Same-track consecutive steps faster than `limit` m/s, out of all such steps."""
        fast = total = 0
        for a, b in pairwise(out):
            prior = {p["id"]: p for p in a["players"] if p[key] is not None}
            for p in b["players"]:
                q = prior.get(p["id"])
                if q is None or p[key] is None:
                    continue
                total += 1
                fast += np.hypot(*np.subtract(p[key][:2], q[key][:2])) * fps > limit
        return [int(fast), total]

    def churn(key, level):
        """Appearances/disappearances and level changes between accepted neighbours."""
        swaps = changes = 0
        for a, b in pairwise(out):
            if a["mode"] == "rejected" or b["mode"] == "rejected":
                continue
            prior = {p["id"]: p for p in a["players"] if p[key] is not None}
            now = {p["id"]: p for p in b["players"] if p[key] is not None}
            swaps += len(prior.keys() ^ now.keys())
            changes += sum(prior[k][level] != now[k][level] for k in prior.keys() & now)
        return swaps, changes

    def arrow(p):
        """The heading the stabilised view draws as an arrow, if it draws one."""
        return None if p["foot"] is None or p["withheld"] else p["smoothYaw"]

    jumps = []
    pairs = 0
    turns = {"raw": [0, 0], "smooth": [0, 0]}  # steps over 90 and from 150 degrees
    for a, b in pairwise(out):
        prior = {p["id"]: p for p in a["players"]}
        for p in b["players"]:
            q = prior.get(p["id"])
            if q is None:
                continue
            step = {}
            if p["yaw_deg"] is not None and q["yaw_deg"] is not None:
                pairs += 1
                step["raw"] = float(abs(wrap(p["yaw_deg"] - q["yaw_deg"])))
            if arrow(p) is not None and arrow(q) is not None:
                step["smooth"] = float(abs(wrap(arrow(p) - arrow(q))))
            for key, value in step.items():
                turns[key][0] += value > 90
                turns[key][1] += value >= 150
            if max(step.values(), default=0) > 90:
                jumps.append(
                    {"frame": b["frame"], "id": p["id"]}
                    | {k: round(step[k], 1) if k in step else None for k in turns}
                )
    # Players at 5 m/s or more mostly face where they run. The heading never
    # reads the direction of travel, so this is an independent check of it.
    sprint = {"people": 0, "new": [0, 0], "prior": [0, 0]}
    for f in out:
        for p in f["players"]:
            if p["foot"] is None or np.hypot(*p["v"]) < 5:
                continue
            sprint["people"] += 1
            course = np.degrees(np.arctan2(p["v"][1], p["v"][0]))
            for key, value in (("new", arrow(p)), ("prior", p["priorYaw"])):
                if value is not None:
                    sprint[key][0] += abs(float(wrap(value - course))) < 45
                    sprint[key][1] += 1
    before, after = churn("foot_xyz_m", "level"), churn("foot", "smoothLevel")
    shift = [v["shift_px"] for v in votes if v["shift_px"] is not None]
    stat = {
        "modes": Counter(f["mode"] for f in out),
        "levels": Counter(
            p["level"] for f in out for p in f["players"] if p["foot_xyz_m"]
        ),
        "smoothLevels": Counter(
            p["smoothLevel"] for f in out for p in f["players"] if p["foot"]
        ),
        "withSkeleton": sum(
            any(p["smoothLevel"] == "skeleton" for p in f["players"]) for f in out
        ),
        "levelChanges": before[1],
        "levelChangesSmooth": after[1],
        "entriesExits": before[0],
        "entriesExitsSmooth": after[0],
        "stepsOver12": steps_over("foot_xyz_m"),
        "stepsOver12Smooth": steps_over("foot"),
        "held": held,
        "bridged": sum(p["filled"] for f in out for p in f["players"]),
        "carried": [f["frame"] for f in out if "carried" in f],
        "calibrationShiftPx": {
            "median": float(np.median(shift)) if shift else None,
            "max": float(np.max(shift)) if shift else None,
        },
        "pairs": pairs,
        "jumps": jumps,
        "headingTurns": turns,
        "camera": {
            "centre": None
            if camera["centre"] is None
            else np.round(camera["centre"], 2).tolist(),
            "refitted": camera["refitted"],
            "outvoted": [seq[t]["frame"] for t in camera["outvoted"]],
            "agree": camera["agree"],
            "drift": camera["drift"],
        },
        "stitched": joins,
        "continuity": {
            "sigma": sigma,
            "leaveOneOut": loo,
            **{key: summary(rows) for key, rows in continuity.items()},
        },
        "low": len(low),
        "typicalHeight": posture.typical(tall),
        "sprint": sprint,
        "lift": {
            "kind": lifter or None,
            "weight": lift_weight,
            "sprintFacing": facing_check,
        },
        "ball": {
            "frames": sum("ball" in f for f in out),
            "detected": sum(f["ball"]["seen"] for f in out if "ball" in f),
            "air": sum(f["ball"]["air"] for f in out if "ball" in f),
        },
        "torsoResidualDeg": {
            "median": float(np.median(residual)) if residual else None,
            "p90": float(np.percentile(residual, 90)) if residual else None,
        },
        "arrows": sum(arrow(p) is not None for f in out for p in f["players"]),
        "arrowsWithheld": sum(
            p["withheld"] for f in out for p in f["players"] if p["foot"] is not None
        ),
        "reversed": sum(
            p["reversed"] for f in out for p in f["players"] if p["foot"] is not None
        ),
        "rejected": [f["frame"] for f in out if f["mode"] == "rejected"],
    }
    kits = {} if centre is None else {side[c]: swatch(centre[c]) for c in (0, 1)}
    write(folder / "stats.json", stat)
    write(folder / "scene.json", dict(**spec, kits=kits, frames=out))
    print(name, dict(stat["modes"]), dict(stat["smoothLevels"]), kits, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("bundle",))
    p.add_argument("name")
    bundle(p.parse_args().name)
