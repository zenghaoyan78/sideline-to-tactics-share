"""People do not vanish inside the lit part of the pitch.

A player leaves through the edge of the picture or not at all. Where a track
stops anywhere else the player is still there and the detector has lost them,
almost always behind somebody. `stitch` joins a track that stops inside to one
that starts inside soon after, when the run between them is possible; the
smoother then fills the gap, and the display marks it as inferred.

Two further ideas were measured and are not used (conserve-people.md): `follow`
keeps a track alive on boxes the detector was unsure of, and `ghosts` lets a
track that is never picked up again fade out instead of blinking out.

Offline: stitching looks ahead. Nothing here reads labels.
"""

import itertools
import json

import cv2
import numpy as np
from demo_inputs import ROOT, frames
from ground_tracks import carry, feet, inside, warp
from scipy.optimize import linear_sum_assignment

REACH = 20  # frames a person may be lost and still be joined; from SNGS-023's 30 s
VETO = 2.5  # shirt-colour distance, in kit radii, that rules a join out
EDGE = 0.015  # of the picture's width: a box this close to the border is leaving


def faint_boxes(name):
    """Low-confidence person boxes per frame, cached beside the clip."""
    cache = ROOT / name / "faint.json"
    paths = frames(name)
    if cache.exists():
        data = json.loads(cache.read_bytes())
        if len(data) == len(paths):
            return data
    import football_detector
    from clip_gpu import detector_weights

    model = football_detector.load(detector_weights())
    data = [
        football_detector.faint(
            model, cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        )
        for p in paths.values()
    ]
    cache.write_text(json.dumps(data, separators=(",", ":")))
    return data


def iou(a, boxes):
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    wh = np.maximum(
        0, np.minimum(a[2:], boxes[:, 2:]) - np.maximum(a[:2], boxes[:, :2])
    )
    both = wh.prod(axis=1)
    area = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    return both / np.maximum((a[2] - a[0]) * (a[3] - a[1]) + area - both, 1e-9)


def hidden_by(box, boxes):
    """Largest share of `box` covered by a box whose foot is lower in the picture."""
    best = 0.0
    for o in np.asarray(boxes, float).reshape(-1, 4):
        if o[3] <= box[3] + 2:
            continue
        w = min(box[2], o[2]) - max(box[0], o[0])
        h = min(box[3], o[3]) - max(box[1], o[1])
        area = (box[2] - box[0]) * (box[3] - box[1])
        best = max(best, max(0.0, w) * max(0.0, h) / max(area, 1e-9))
    return best


def carried(box, m):
    x, y, X, Y = box
    c, _ = warp(m, [(x, y), (X, y), (x, Y), (X, Y)])
    return np.r_[c.min(axis=0), c.max(axis=0)]


def follow(
    seq,
    ids,
    A,
    seg,
    weak,
    score=0.1,
    close=0.5,
    apart=0.8,
    miss=3,
    longest=75,
    trailing=True,
    behind=0.0,
):
    """Keep tracks alive on faint boxes.

    With `behind` > 0, a faint box is only taken where a confident box with its
    foot lower in the picture (a nearer player) covers at least that share of
    it: the detector is unsure because the person is partly hidden.

    From the end of every track, and across its inner gaps, the last box is
    carried along the background flow. The faint box that overlaps it best
    (IoU >= `close`) continues the track, unless it is the same box as one
    already taken (IoU > `apart`). It stops after `miss` frames without one.
    Returns new frames with the taken boxes appended, and new ids.
    """
    n = len(seq)
    boxes = [list(map(np.asarray, f["boxes"])) for f in seq]
    track = [list(map(int, k)) for k in ids]
    held = {}
    for t in range(n):
        for j, k in enumerate(track[t]):
            held.setdefault(k, {})[t] = j
    added = 0
    for k, mine in sorted(held.items(), key=lambda kv: -len(kv[1])):
        times = sorted(mine)
        if len(times) < 5:
            continue
        tail = [(times[-1], n)] if trailing else []
        for a, b in [*itertools.pairwise(times), *tail]:
            if b - a <= 1:
                continue
            box, last, v = np.asarray(boxes[a][mine[a]], float), a, np.zeros(2)
            for t in range(a + 1, min(b, a + longest)):
                if seg[t] != seg[last] or t - last > miss:
                    break
                guess = carried(box, carry(A, seg, last, t))
                guess += np.tile(v, 2) * (t - last)
                cand = [w[:4] for w in weak[t] if w[4] >= score]
                if behind > 0:
                    cand = [c for c in cand if hidden_by(c, seq[t]["boxes"]) >= behind]
                if not cand:
                    continue
                over = iou(guess, cand)
                tall = np.array([c[3] - c[1] for c in cand]) / (guess[3] - guess[1])
                over[(tall < 0.6) | (tall > 1.6)] = 0
                pick = None
                for q in np.argsort(-over):
                    if over[q] < close:
                        break
                    if (
                        not len(boxes[t])
                        or iou(np.array(cand[q]), boxes[t]).max() <= apart
                    ):
                        pick = q
                        break
                if pick is None:
                    continue
                new = np.asarray(cand[pick], float)
                step = (feet(new)[0] - feet(guess)[0]) / (t - last)
                v = 0.6 * v + 0.4 * step
                boxes[t].append(new)
                track[t].append(k)
                box, last = new, t
                added += 1
    out = []
    for t, f in enumerate(seq):
        extra = len(boxes[t]) - len(f["boxes"])
        new = dict(f)
        if extra:
            new["boxes"] = np.array(boxes[t], float)
            if f.get("poses"):
                new["poses"] = [*f["poses"], *[None] * extra]
        out.append(new)
    return out, [np.array(k, int) for k in track], added


def leaving(box, size):
    d = EDGE * size[0]
    return box[0] < d or box[1] < d or box[2] > size[0] - d or box[3] > size[1] - d


def ends(seq, ids, cal, size):
    """Per track: where and how it starts and stops on the pitch."""
    from ground_tracks import ground

    tracks = {}
    for t, (f, k, H) in enumerate(zip(seq, ids, cal, strict=True)):
        if H is None or not len(f["boxes"]):
            continue
        xy = ground(H, f["boxes"])
        for j, track in enumerate(k):
            tracks.setdefault(int(track), []).append((t, j, xy[j]))
    out = {}
    for k, v in tracks.items():
        t = np.array([a for a, _, _ in v])
        xy = np.array([c for _, _, c in v])

        def lean(pick, t=t, xy=xy):
            """Robust position and velocity (m, m/frame) over a handful of frames."""
            s, p = t[pick], xy[pick]
            if len(s) < 4:
                return np.median(p, axis=0), np.zeros(2)
            w = s - s.mean()
            vel = (w[:, None] * (p - p.mean(axis=0))).sum(axis=0) / (w @ w)
            return p.mean(axis=0), vel

        head, tail = slice(0, 13), slice(-13, None)
        p0, v0 = lean(head)
        p1, v1 = lean(tail)
        m0, m1 = t[head].mean(), t[tail].mean()
        damp = 0.5  # half of the fitted speed: ends of tracks are noisy
        out[k] = {
            "first": int(t[0]),
            "last": int(t[-1]),
            "count": len(t),
            "start": p0 + damp * v0 * (t[0] - m0),
            "stop": p1 + damp * v1 * (t[-1] - m1),
            "v_start": v0,
            "v_stop": v1,
            "enters": leaving(seq[t[0]]["boxes"][v[0][1]], size),
            "leaves": leaving(seq[t[-1]]["boxes"][v[-1][1]], size),
            "on_pitch": bool(inside(np.median(xy, axis=0))),
        }
    return out


def stitch(
    seq,
    ids,
    cal,
    size,
    fps,
    reach=REACH,
    speed=7.0,
    loose=1.5,
    limit=1.0,
    colours=None,
    shortest=5,
    overlap=3,
    rounds=4,
):
    """Join tracks that stop inside the picture to ones that start inside soon after.

    Both ends are run towards each other at half their last speed; what is left
    between them must be coverable: `loose` metres of slack plus `speed` m/s over
    the gap. The cost is that miss as a share of the allowance, plus a little for
    a long gap. Pairs above `limit` are never joined, nor are two tracks whose
    shirts (`colours`, from team_colors.box_colours) differ by more than VETO. A track may start up to `overlap` frames before the other
    stops, which is how a hand-over inside one merged box looks.
    Returns new ids and the joins made.
    """
    weight, radius = np.array([0.15, 1.0, 1.0]), 15.0
    ids = [np.array(k) for k in ids]
    joins = []
    for _ in range(rounds):
        info = ends(seq, ids, cal, size)
        info = {
            k: v for k, v in info.items() if v["count"] >= shortest and v["on_pitch"]
        }
        stops = [k for k, v in info.items() if not v["leaves"]]
        starts = [k for k, v in info.items() if not v["enters"]]
        if not stops or not starts:
            break
        shade = {}
        if colours is not None:
            for t, k in enumerate(ids):
                for j, c in enumerate(colours[t]):
                    if c is not None and j < len(k):
                        shade.setdefault(int(k[j]), []).append(c)
            shade = {k: np.median(v, axis=0) for k, v in shade.items() if len(v) >= 3}
        cost = np.full((len(stops), len(starts)), 1e3)
        for a, i in enumerate(stops):
            for b, j in enumerate(starts):
                p, q = info[i], info[j]
                gap = q["first"] - p["last"]
                if i == j or gap <= -overlap or gap > reach or q["last"] <= p["last"]:
                    continue
                if gap <= 0 and p["count"] + gap < shortest:
                    continue
                g = max(gap, 1)
                run = min(g, 12)  # frames a fitted speed is believed for
                ahead = p["stop"] + 0.5 * p["v_stop"] * run / 2
                back = q["start"] - 0.5 * q["v_start"] * run / 2
                miss = np.linalg.norm(ahead - back)
                c = miss / (loose + speed * g / fps) + 0.3 * g / reach
                if i in shade and j in shade:
                    far = np.linalg.norm((shade[i] - shade[j]) * weight) / radius
                    if far > VETO:
                        continue
                if c <= limit:
                    cost[a, b] = c
        made = [
            (stops[a], starts[b], float(cost[a, b]))
            for a, b in zip(*linear_sum_assignment(cost), strict=True)
            if cost[a, b] < 1e2
        ]
        if not made:
            break
        # One assignment can chain a -> b -> c; follow it to the first track.
        parent = {j: i for i, j, _ in made}

        def root(k, parent=parent):
            seen = set()
            while k in parent and k not in seen:
                seen.add(k)
                k = parent[k]
            return k

        for t, k in enumerate(ids):
            new = [root(int(x)) for x in k]
            # Where both halves have a box in one frame, the earlier track keeps it.
            for j, x in enumerate(new):
                if new.count(x) > 1 and int(k[j]) != x:
                    new[j] = -1
            ids[t] = np.array(new, int)
        joins += [
            {
                "into": i,
                "track": j,
                "gap": info[j]["first"] - info[i]["last"],
                "cost": round(c, 3),
            }
            for i, j, c in made
        ]
    # Boxes given up in a hand-over still need a number of their own.
    spare = max((int(k.max()) for k in ids if len(k)), default=0)
    for k in ids:
        for j in np.flatnonzero(k == -1):
            spare += 1
            k[j] = spare
    return ids, joins


def ghosts(shown, seq, ids, cal, size, length, shortest=5):
    """Markers for tracks that stop inside the picture and are not seen again.

    The marker stays at the last smoothed position, drifting on at a quickly
    dying share of its speed, for `length` frames or until its place leaves the
    picture. Returned per frame, with the share of `length` still to run.
    """
    info = ends(seq, ids, cal, size)
    last = {}
    for t, f in enumerate(shown):
        for m in f:
            last.setdefault(m["track"], []).append((t, np.asarray(m["xy"])))
    out = [[] for _ in seq]
    for k, v in info.items():
        path = last.get(k)
        if not path or v["count"] < shortest or v["leaves"] or not v["on_pitch"]:
            continue
        t0, xy = path[-1]
        vel = xy - path[-6][1] if len(path) >= 6 else np.zeros(2)
        vel = vel / 5
        for i in range(1, length + 1):
            t = t0 + i
            if t >= len(seq) or cal[t] is None:
                break
            xy = xy + vel * 0.85**i
            uv = warp(cal[t], [xy])[0][0]
            if not (0 < uv[0] < size[0] and 0 < uv[1] < size[1]):
                break
            out[t].append(
                {"track": k, "j": None, "xy": xy, "left": 1 - i / (length + 1)}
            )
    return out
