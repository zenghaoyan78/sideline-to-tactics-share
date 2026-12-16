"""One ball through the whole clip: the most coherent path through the candidates.

There is one ball and it moves continuously. Every frame offers a handful of
candidates (`ball_seek.py`), most of them false. The path is chosen for the
whole clip at once, as a shortest path through a graph whose nodes are the
candidates:

    a candidate on the path  earns its detector score (or pays, if weak)
    a frame without one      costs HIDE (the ball is behind someone, or missed)
    a step between two       costs how far the ball strays from where its own
                             motion so far would carry it, camera motion removed;
                             a sharp change (a kick, a bounce) costs at most KICK
    a jump after a long gap  costs LOST: the ball left the picture or was lost

Each node remembers the velocity its best way in arrived with, so straight and
curving balls are both cheap and zig-zags between false alarms are dear.

    python experiments/ball_path.py fit        # choose the weights on three whole clips
    python experiments/ball_path.py evaluate   # every labelled clip, before/after
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

OUT = Path(".runtime/ball")
NEAR = 12  # px: a shown ball this close to the labelled one is right
SHORT = 12  # frames: a gap up to this keeps the motion model
LONG = 75  # frames: longest gap bridged at all (3 s)
FASTEST = 0.05  # image widths per frame the ball may move (about 96 px in 1080p)
FILL = 12  # frames of gap drawn by interpolation between two path nodes

DEFAULT = {
    "S0": 0.1,  # score of a neutral candidate
    "GAIN": 1.0,  # weight of the detector's log-odds
    "HIDE": 0.35,  # per frame without the ball
    "SIGMA": 6.0,  # px of unexplained motion per frame of gap
    "KICK": 4.0,  # most a sudden change of motion costs
    "LOST": 3.0,  # a bridge longer than SHORT frames
}


def reference_points(cands, A, seg):
    """Each candidate's centre and the frame it is in, for carrying between frames."""
    nodes = []
    for t in sorted(cands):
        for c in cands[t]:
            nodes.append((t, (c[0] + c[2]) / 2, (c[1] + c[3]) / 2, c[4]))
    return np.array(nodes, float).reshape(-1, 4)


def carried(A, s, t, xy):
    """Points of frame s seen in frame t."""
    m = A[t] @ np.linalg.inv(A[s])
    p = np.c_[xy, np.ones(len(xy))] @ m.T
    return p[:, :2] / p[:, 2:3]


def seen_in(A, u, ref):
    """Points given in their segment's start image, seen in frame u."""
    p = ref @ A[u].T
    return p[:, :2] / p[:, 2:3]


def solve(cands, A, seg, width, w=DEFAULT):
    """Best path: list of (frame index, x, y, score) in frame order.

    `cands` maps frame index (0-based) -> array [x0, y0, x1, y1, s].
    """
    nodes = reference_points(cands, A, seg)
    if not len(nodes):
        return []
    T = int(max(cands)) + 1
    frame = nodes[:, 0].astype(int)
    order = np.argsort(frame, kind="stable")
    nodes, frame = nodes[order], frame[order]
    start = np.searchsorted(frame, np.arange(T + 1))
    reward = w["GAIN"] * np.log(np.clip(nodes[:, 3], 1e-4, None) / w["S0"])
    inverse = [np.linalg.inv(a) for a in A]
    ref = np.array([inverse[int(f)] @ [x, y, 1.0] for f, x, y, _ in nodes])
    fastest = FASTEST * width
    n = len(nodes)
    best = np.full(n, np.inf)
    back = np.full(n, -1)
    vel = np.zeros((n, 2))  # px per frame, in the node's own frame
    has_vel = np.zeros(n, bool)
    for i in range(n):
        # Enter from nowhere: every earlier frame was without the ball.
        best[i] = w["HIDE"] * frame[i] - reward[i] + (w["LOST"] if frame[i] > 0 else 0)
    for t in range(T):
        here = np.arange(start[t], start[t + 1])
        if not len(here):
            continue
        # Relax every node of frame t from its own best cost into later frames.
        for s_off in range(1, LONG + 1):
            u = t + s_off
            if u >= T:
                break
            there = np.arange(start[u], start[u + 1])
            if not len(there):
                continue
            if seg[t] != seg[u]:
                # Across a camera cut nothing carries; only a fresh start.
                cost = best[here][:, None] + w["HIDE"] * (s_off - 1) + w["LOST"]
                cost = cost - reward[there][None, :]
                k = np.argmin(cost, axis=0)
                better = cost[k, np.arange(len(there))] < best[there]
                for j in np.flatnonzero(better):
                    best[there[j]] = cost[k[j], j]
                    back[there[j]] = here[k[j]]
                    has_vel[there[j]] = False
                continue
            moved = seen_in(A, u, ref[here])  # (h, 2) in frame u
            target = nodes[there, 1:3]  # (m, 2)
            d = target[None, :, :] - moved[:, None, :]  # (h, m, 2)
            dist = np.linalg.norm(d, axis=2)
            if s_off <= SHORT:
                guess = (
                    np.where(has_vel[here][:, None], 1, 0)[..., None]
                    * vel[here][:, None, :]
                    * s_off
                )
                stray = np.linalg.norm(d - guess, axis=2)
                motion = np.minimum((stray / (w["SIGMA"] * s_off)) ** 2, w["KICK"])
                gap = w["HIDE"] * (s_off - 1)
                allowed = dist <= fastest * s_off
            else:
                motion = np.full(dist.shape, w["LOST"])
                gap = w["HIDE"] * (s_off - 1)
                allowed = dist <= fastest * s_off
            cost = best[here][:, None] + gap + motion - reward[there][None, :]
            cost = np.where(allowed, cost, np.inf)
            k = np.argmin(cost, axis=0)
            col = np.arange(len(there))
            better = cost[k, col] < best[there]
            for j in np.flatnonzero(better):
                i = here[k[j]]
                best[there[j]] = cost[k[j], j]
                back[there[j]] = i
                vel[there[j]] = d[k[j], j] / s_off
                has_vel[there[j]] = s_off <= SHORT
    # Leave: every later frame is without the ball.
    final = best + w["HIDE"] * (T - 1 - frame)
    i = int(np.argmin(final))
    if final[i] >= w["HIDE"] * T:  # no ball at all is cheaper
        return []
    path = []
    while i >= 0:
        path.append(tuple(nodes[i]))
        i = back[i]
    return [(int(p[0]), p[1], p[2], p[3]) for p in path[::-1]]


def keeper(people, uv):
    """The player whose feet the ball is at, if any: (id, offset from the foot point)."""
    best = None
    for k, box in people.items():
        h = box[3] - box[1]
        foot = np.array([(box[0] + box[2]) / 2, box[3]])
        d = uv - foot
        # Within half a body height of the feet, and not above the hips.
        close = np.hypot(*d) <= 0.5 * h and uv[1] >= box[1] + 0.5 * h
        if close and (best is None or np.hypot(*d) < best[0]):
            best = (np.hypot(*d), k, d)
    return None if best is None else (best[1], best[2])


def image_track(path, A, seg, T, fill=FILL, people=None, held=LONG):
    """Per frame (centre, seen) or None, filling gaps.

    Short gaps are drawn along the carried straight line. With `people` (per
    frame {id: box}), a longer gap whose two ends both have the ball at the
    same player's feet keeps it at that player's feet: a player on the ball
    hides it from the camera, and the ball goes where the player goes.
    """
    out = [None] * T
    for a, b in itertools.pairwise(path):
        out[a[0]] = (np.array(a[1:3]), True)
        gap = b[0] - a[0]
        if gap <= 1 or seg[a[0]] != seg[b[0]]:
            continue
        if gap - 1 > fill:
            if people is None or gap - 1 > held:
                continue
            first = keeper(people[a[0]], np.array(a[1:3]))
            last = keeper(people[b[0]], np.array(b[1:3]))
            if first is None or last is None or first[0] != last[0]:
                continue
            k = first[0]
            inside = [t for t in range(a[0] + 1, b[0]) if k in people[t]]
            if len(inside) < 0.8 * (gap - 1):
                continue
            for t in inside:
                box = people[t][k]
                r = (t - a[0]) / gap
                foot = np.array([(box[0] + box[2]) / 2, box[3]])
                out[t] = (foot + (1 - r) * first[1] + r * last[1], False)
            continue
        for t in range(a[0] + 1, b[0]):
            r = (t - a[0]) / gap
            ahead = carried(A, a[0], t, np.array([a[1:3]]))[0]
            behind = carried(A, b[0], t, np.array([b[1:3]]))[0]
            out[t] = ((1 - r) * ahead + r * behind, False)
    if path:
        out[path[-1][0]] = (np.array(path[-1][1:3]), True)
    return out


METHOD = OUT / "path-method.json"  # the candidates and weights the replay uses


def attach(name, seq):
    """Give each frame of a clip its ball candidates, collecting them if needed.

    Afterwards `ball_track.image_track` follows the whole-clip path instead of
    linking the detector's confident balls.
    """
    from ball_seek import candidates as collect
    from ball_seek import load_candidates

    if not METHOD.exists():
        return False
    mode = json.loads(METHOD.read_text())["mode"]
    if not (OUT / f"{name}-{mode}.json").exists():
        collect([name], mode)
    found = load_candidates(name, mode)
    for f in seq:
        f["ballCandidates"] = found.get(f["frame"], np.zeros((0, 5)))
    return True


def follow(seq, A, seg, width):
    """The whole-clip path as `ball_track.image_track` returns its track."""
    w = DEFAULT | json.loads(METHOD.read_text())["weights"]
    cands = {t: f["ballCandidates"] for t, f in enumerate(seq)}
    return image_track(solve(cands, A, seg, width, w), A, seg, len(seq))


def setting(name):
    """Camera chain, frame numbers and labels of one clip."""
    from ball_seek import truth
    from demo_inputs import ROOT
    from ground_tracks import chain, flow

    spec = json.loads((ROOT / name / "input.json").read_text())
    size, steps = flow(name)
    A, seg = chain(steps)
    numbers = list(range(spec["first"], spec["first"] + spec["count"]))
    gt, labelled = truth(name)
    return size, A, seg, numbers, gt, labelled


def candidates(name, mode, numbers):
    from ball_seek import load_candidates

    c = load_candidates(name, mode)
    return {i: c.get(n, np.zeros((0, 5))) for i, n in enumerate(numbers)}


def score(track, numbers, gt, labelled):
    """Right, wrong and missing frames among labelled frames; `wrong` counts a
    ball shown away from the labelled one or shown when none is labelled."""
    row = {
        "labelled": 0,
        "ball": 0,
        "right": 0,
        "wrong": 0,
        "right_seen": 0,
        "right_fill": 0,
    }
    for t, n in enumerate(numbers):
        if n not in labelled:
            continue
        row["labelled"] += 1
        g = gt.get(n)
        row["ball"] += g is not None
        x = track[t]
        if x is None:
            continue
        if g is not None and np.linalg.norm(x[0] - g[:2]) <= NEAR:
            row["right"] += 1
            row["right_seen" if x[1] else "right_fill"] += 1
        else:
            row["wrong"] += 1
    return row


def baseline(name, numbers):
    """The tracker in the demo now (ball_track.image_track on the cached balls)."""
    from ball_track import image_track as old
    from ground_tracks import chain, flow, load

    _, seq = load(name)
    size, steps = flow(name)
    A, seg = chain(steps)
    return old(seq, A, seg, size[0])


def holders(name, T):
    """Per frame {track id: box} of the people the replay draws from a detection."""
    from demo_inputs import ROOT

    scene = json.loads((ROOT / name / "scene.json").read_text())
    out = [{} for _ in range(T)]
    for t, f in enumerate(scene["frames"][:T]):
        for p in f["players"]:
            if p["foot"] is not None and p["box"] is not None and not p["filled"]:
                out[t][p["id"]] = np.array(p["box"], float)
    return out


def run(name, mode, w):
    size, A, seg, numbers, gt, labelled = setting(name)
    cands = candidates(name, mode, numbers)
    path = solve(cands, A, seg, size[0], w)
    return image_track(path, A, seg, len(numbers)), (numbers, gt, labelled)


SELECT = ("SNGS-023-full", "SNGS-040-full", "SNGS-140-full")  # weights are chosen here


def fit(mode="full", names=SELECT):
    """Grid over the weights, scored as right - 2 x wrong summed over `names`.

    A single big-ball clip (SNGS-023-full alone) chose weights that drew many
    more wrong balls on small-ball clips; three clips together do not.
    """
    data = []
    for name in names:
        size, A, seg, numbers, gt, labelled = setting(name)
        data.append(
            (size, A, seg, numbers, gt, labelled, candidates(name, mode, numbers))
        )
    grid = {
        "S0": (0.05, 0.1, 0.2, 0.3),
        "HIDE": (0.15, 0.35, 0.7),
        "SIGMA": (3.0, 6.0, 12.0),
        "KICK": (2.0, 4.0, 8.0),
        "LOST": (1.5, 3.0, 6.0, 12.0),
    }
    rows = []
    for values in itertools.product(*grid.values()):
        w = DEFAULT | dict(zip(grid, values, strict=True))
        right = wrong = 0
        for size, A, seg, numbers, gt, labelled, cands in data:
            path = solve(cands, A, seg, size[0], w)
            r = score(image_track(path, A, seg, len(numbers)), numbers, gt, labelled)
            right, wrong = right + r["right"], wrong + r["wrong"]
        rows.append((right - 2 * wrong, w, right, wrong))
    rows.sort(key=lambda x: -x[0])
    for gain, w, right, wrong in rows[:8]:
        print(gain, right, wrong, {k: w[k] for k in grid})
    chosen = rows[0][1]
    METHOD.write_text(
        json.dumps({"mode": mode, "weights": chosen, "on": list(names)}, indent=1)
    )
    return chosen


def replay(names):
    """The ball as the replay draws it, projected into the picture, against labels."""
    from ball_seek import LABELLED
    from demo_inputs import ROOT

    table = {}
    for name in names or LABELLED:
        file = ROOT / name / "ball-uv.json"
        if not file.exists():
            continue
        d = json.loads(file.read_text())
        *_, gt, labelled = setting(name)
        track = [None if uv is None else (np.array(uv), True) for uv in d["uv"]]
        table[name] = score(track, d["frames"], gt, labelled)
        print(name, json.dumps(table[name]), flush=True)
    return table


def evaluate(names):
    """Every labelled clip: the old tracker, the whole-clip path, and the path
    with the ball kept at a player's feet through longer gaps (not used)."""
    from ball_seek import LABELLED, NEW

    method = json.loads(METHOD.read_text())
    mode, w = method["mode"], DEFAULT | method["weights"]
    table = {}
    for name in names or (*LABELLED, *NEW):
        size, A, seg, numbers, gt, labelled = setting(name)
        cands = candidates(name, mode, numbers)
        path = solve(cands, A, seg, size[0], w)
        rows = {
            "before": score(baseline(name, numbers), numbers, gt, labelled),
            "path": score(
                image_track(path, A, seg, len(numbers)), numbers, gt, labelled
            ),
        }
        try:
            people = holders(name, len(numbers))
            feet = image_track(path, A, seg, len(numbers), people=people)
            rows["path+feet"] = score(feet, numbers, gt, labelled)
        except FileNotFoundError:
            pass
        table[name] = rows
        print(name, json.dumps(rows), flush=True)
    (OUT / "path-evaluate.json").write_text(json.dumps(table, indent=1))
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("stage", choices=("fit", "evaluate", "replay"))
    parser.add_argument("clips", nargs="*")
    parser.add_argument("--mode", default="full", choices=("full", "tiles", "special"))
    args = parser.parse_args()
    if args.stage == "fit":
        fit(args.mode)
    elif args.stage == "replay":
        replay(args.clips)
    else:
        evaluate(args.clips)
