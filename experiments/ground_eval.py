"""Score temporal ground positions on GSR pitch labels. Select on one clip, report the rest."""

import argparse
import json
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
from demo_inputs import BLIND, ROOT, frames
from dev_report import match_boxes
from ground_tracks import (
    GRID,
    chain,
    consensus,
    flow,
    ground,
    inside,
    iou_links,
    link,
    load,
    run,
    warp,
)

OUT = Path(".runtime/ground-tracks")
DEV = "SNGS-023"
TURN = 5.0  # m/s^2: labelled acceleration counted as a hard cut or sprint start
LABELS = {
    "SNGS-023": Path(".runtime/gsr"),
    "SNGS-094": Path(".runtime/m1-subsets/independent/labels"),
    "SNGS-190": Path(".runtime/m1-subsets/extra/labels"),
    **{name: OUT / "labels" for name in BLIND},
}
# Whole clips scored by conserve_eval.py; kept apart so loops over LABELS keep
# meaning the six 5 s windows.
WHOLE = {
    name: OUT / "labels"
    for name in ("SNGS-040", "SNGS-140", "SNGS-082", "SNGS-122", "SNGS-200")
}


def truth(clip):
    """Annotated people per frame number, in this project's pitch axes."""
    d = json.loads(
        ((LABELS | WHOLE)[clip] / clip / "Labels-GameState.json").read_bytes()
    )
    number = {im["image_id"]: int(im["file_name"][:6]) for im in d["images"]}
    out = defaultdict(list)
    for a in d["annotations"]:
        if a.get("category_id") not in (1, 2, 3, 7):
            continue
        b, p = a["bbox_image"], a.get("bbox_pitch")
        out[number[a["image_id"]]].append(
            {
                "id": a["track_id"],
                "role": a["attributes"]["role"],
                "team": a["attributes"].get("team"),
                "box": [b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]],
                "xy": (p["x_bottom_middle"], -p["y_bottom_middle"]) if p else None,
            }
        )
    return out


def attach(seq, clip):
    labels = truth(clip)
    for f in seq:
        people = labels[f["frame"]]
        pairs = match_boxes(people, f["boxes"].tolist())
        f["gt"] = {j: people[i] for i, j in pairs.items()}
        f["people"] = people


def quant(x, q):
    return float(np.percentile(x, q)) if len(x) else None


def owners(seq, ids):
    """Majority annotated identity of each predicted track."""
    votes = defaultdict(list)
    for f, track in zip(seq, ids, strict=True):
        for j, a in f["gt"].items():
            votes[int(track[j])].append(a["id"])
    return {k: max(set(v), key=v.count) for k, v in votes.items()}


def score(seq, shown, fps, keep=None, owner=None):
    """Score what is drawn: position, frame-to-frame motion, fast-runner lag, coverage.

    Each annotated person is paired with the drawn marker whose detector box
    matches the annotated box (IoU >= 0.5, one-to-one), or else with a bridged
    marker of the track that mostly followed this person. Consecutive pairs are
    defined by the annotated identity, so a tracker hand-over between two
    markers counts as the jump a viewer would see.
    """
    hist, people_n, extra, bridged = [], 0, 0, []
    for t, f in enumerate(seq):
        cur = {}
        if keep is None or keep[t]:
            people = f["people"]
            boxed = [m for m in shown[t] if m["j"] is not None]
            pairs = match_boxes(people, [f["boxes"][m["j"]].tolist() for m in boxed])
            hit = set(pairs.values())
            extra += sum(
                bool(inside(m["xy"])) for j, m in enumerate(boxed) if j not in hit
            )
            people_n += sum(a["xy"] is not None for a in people)
            for i, j in pairs.items():
                if people[i]["xy"] is not None:
                    cur[people[i]["id"]] = (boxed[j]["xy"], np.array(people[i]["xy"]))
            for m in shown[t]:
                who = (owner or {}).get(m["track"]) if m["j"] is None else None
                gt = [a for a in people if a["id"] == who and a["xy"] is not None]
                if gt and who not in cur:
                    cur[who] = (m["xy"], np.array(gt[0]["xy"]))
                    bridged.append(np.linalg.norm(m["xy"] - gt[0]["xy"]))
        hist.append(cur)
    err = np.array([np.linalg.norm(p - g) for cur in hist for p, g in cur.values()])
    vel, speed, fast, lag, acc, acc_gt = [], [], [], [], [], []
    for t in range(1, len(hist)):
        for k in hist[t].keys() & hist[t - 1].keys():
            (p, g), (p0, g0) = hist[t][k], hist[t - 1][k]
            vel.append(np.linalg.norm((p - p0) - (g - g0)) * fps)
            speed.append(np.linalg.norm(p - p0) * fps)
            if np.linalg.norm(g - g0) * fps >= 5:
                fast.append(np.linalg.norm(p - g))
                lag.append((p - g) @ (g - g0) / np.linalg.norm(g - g0))
            if t + 1 < len(hist) and k in hist[t + 1]:
                p1, g1 = hist[t + 1][k]
                acc.append(np.linalg.norm(p1 - 2 * p + p0) * fps**2)
                acc_gt.append(np.linalg.norm(g1 - 2 * g + g0) * fps**2)
    # Hard accelerations and cuts, from labels 0.2 s apart to stay above label noise.
    turn, k = [], round(0.2 * fps)
    for t in range(k, len(hist) - k):
        for who in hist[t].keys() & hist[t - k].keys() & hist[t + k].keys():
            p, g = hist[t][who]
            bend = hist[t + k][who][1] - 2 * g + hist[t - k][who][1]
            if np.linalg.norm(bend) * (fps / k) ** 2 >= TURN:
                turn.append(np.linalg.norm(p - g))
    vel, speed = np.array(vel), np.array(speed)
    return {
        "turn_n": len(turn),
        "turn_pos_med": quant(turn, 50),
        "n": len(err),
        "recall": len(err) / people_n if people_n else None,
        "extra": extra,
        "bridged": len(bridged),
        "bridged_pos_med": quant(bridged, 50),
        "pos_med": quant(err, 50),
        "pos_mean": float(err.mean()) if len(err) else None,
        "pos_p90": quant(err, 90),
        "pairs": len(vel),
        "vel_med": quant(vel, 50),
        "vel_rms": float(np.sqrt((vel**2).mean())) if len(vel) else None,
        "vel_p90": quant(vel, 90),
        "over12": int((speed > 12).sum()),
        "acc_med": quant(acc, 50),
        "acc_gt_med": quant(acc_gt, 50),
        "fast_n": len(fast),
        "fast_pos_med": quant(fast, 50),
        "fast_lag": float(np.mean(lag)) if lag else None,
    }


def link_score(seq, ids):
    """Fragments per annotated person and identity switches inside predicted tracks."""
    parts, order = defaultdict(set), defaultdict(list)
    for f, track in zip(seq, ids, strict=True):
        for j, a in f["gt"].items():
            parts[a["id"]].add(int(track[j]))
            order[int(track[j])].append(a["id"])
    switches = sum(sum(a != b for a, b in pairwise(v)) for v in order.values())
    count = np.array([len(v) for v in parts.values()])
    return {
        "people": len(count),
        "tracks": len(order),
        "frag_median": float(np.median(count)),
        "frag_mean": float(count.mean()),
        "switches": int(switches),
    }


def per_frame(seq, cal):
    """Unlinked, unfiltered markers: every box through that frame's calibration."""
    return [
        [{"track": -1, "j": j, "xy": xy} for j, xy in enumerate(ground(c, f["boxes"]))]
        if c is not None and len(f["boxes"])
        else []
        for f, c in zip(seq, cal, strict=True)
    ]


def prepare(clip):
    spec, seq = load(clip)
    size, steps = flow(clip)
    A, seg = chain(steps)
    return spec, seq, size, A, seg


def calibrate(names):
    """Position-only M1 for the blind panel: gated H per frame, no pose, no labels."""
    from m1_final import solve
    from scene_snapshot import pitch_footprint

    for name in names:
        dest = ROOT / name / "raw"
        dest.mkdir(exist_ok=True)
        for key, path in frames(name).items():
            out = dest / (path.stem + ".json")
            if out.exists():
                continue
            f = json.loads(
                (
                    ROOT / name / "features" / (key.replace("/", "-") + ".json")
                ).read_bytes()
            )
            img = cv2.imread(str(path))
            H, _, mode, reason = solve(img, f)
            out.write_text(
                json.dumps(
                    {
                        "mode": mode,
                        "reason": reason,
                        "boxes": f["boxes"],
                        "H": H,
                        "players": [],
                        "visible": pitch_footprint(H, img.shape[1], img.shape[0])
                        if H is not None
                        else None,
                    }
                )
            )
        print(name, flush=True)


WINDOWS = [(2, 2), (4, 3), (8, 4), (12, 6), (20, 10), (30, 15)]
FILTERS = (
    ["raw"]
    + [f"mean:{h}" for h in (1, 2, 4, 6)]
    + [f"median:{h}" for h in (2, 4)]
    + [f"poly1:{h}" for h in (3, 5, 8)]
    + [f"poly2:{h}" for h in (4, 6, 10)]
    + [f"ema:{a}" for a in (0.5, 0.3, 0.15)]
    + [f"euro:{c}:{b}" for c, b in ((1, 0.05), (0.5, 0.2), (0.25, 0.1))]
    + [f"kf:{q}:0.2" for q in (20, 5, 2)]
    + [f"rts:{q}:0.2" for q in (20, 5, 2, 1)]
    + [f"kfpx:{q}@{o}" for q in (20, 5, 2) for o in (1, 3)]
    + [f"rtspx:{q}@{o}" for q in (20, 5, 2, 1) for o in (1, 3, 10)]
    + [
        f"rtshub:{q}:{c}@{o}"
        for q in (10, 5, 2, 1)
        for c in (2, 1.5)
        for o in (1, 3, 10)
    ]
)
CAUSAL = ("raw", "ema", "euro", "kf", "kfpx")
# Link memory and bridged gap in frames, and the shortest track that is drawn.
# Longer memory recovers more people but hands more markers over inside crowds;
# the development table in method.json lists the trade-off.
GAP = 6
SHORTEST = 5
HOLE = (40, 87)


def draw(seq, ids, cal, fps, method, fill=GAP, shortest=SHORTEST):
    """Markers for 'filter' or 'filter@occlusion-noise-scale'."""
    name, _, scale = method.partition("@")
    return run(
        seq,
        ids,
        cal,
        fps,
        name,
        fill=fill,
        shortest=shortest,
        occluded=float(scale or 1),
    )


def accepted(votes):
    return [c["H"] if c["own"] else None for c in votes]


def fit():
    """Choose every setting on the development clip and seal it before other clips."""
    spec, seq, size, A, seg = prepare(DEV)
    attach(seq, DEV)
    fps = spec["fps"]
    own = [f["H"] is not None for f in seq]
    table = {"per-frame": score(seq, per_frame(seq, [f["H"] for f in seq]), fps, own)}
    # 1. Calibration consensus: best mean position error with no track filter.
    for window, tau in WINDOWS:
        cal = accepted(consensus(seq, A, seg, size, window, tau))
        table[f"consensus:{window}:{tau}"] = score(seq, per_frame(seq, cal), fps, own)
    window, tau = min(
        WINDOWS, key=lambda w: table[f"consensus:{w[0]}:{w[1]}"]["pos_mean"]
    )
    cal = accepted(consensus(seq, A, seg, size, window, tau))
    # 2. Link memory, reported as a trade-off under one fixed robust filter.
    links = {"iou": link_score(seq, iou_links(seq))}
    for gap in (0, 3, 6, 12, 25):
        ids = link(seq, A, seg, gap=gap)
        shown = run(seq, ids, cal, fps, "rtshub:2:2", fill=gap, shortest=SHORTEST)
        links[f"flow:{gap}"] = {
            **link_score(seq, ids),
            **score(seq, shown, fps, own, owners(seq, ids)),
        }
    ids = link(seq, A, seg, gap=GAP)
    who = owners(seq, ids)
    # 3. Track filter: lowest P90 motion error that costs no position accuracy.
    for method in FILTERS:
        table["filter:" + method] = score(
            seq, draw(seq, ids, cal, fps, method), fps, own, who
        )
    plain = table["filter:raw"]

    def best(names):
        ok = [
            m
            for m in names
            if table["filter:" + m]["pos_mean"] <= plain["pos_mean"]
            and table["filter:" + m]["fast_pos_med"] <= plain["fast_pos_med"]
            and table["filter:" + m]["turn_pos_med"] <= plain["turn_pos_med"]
        ]
        return min(ok, key=lambda m: table["filter:" + m]["vel_p90"])

    chosen = {
        "window": window,
        "tau": tau,
        "gap": GAP,
        "shortest": SHORTEST,
        "filter": best(FILTERS),
        "causal_filter": best([m for m in FILTERS if m.split(":")[0] in CAUSAL]),
        "links": links,
        "development": table,
    }
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "method.json").write_text(json.dumps(chosen, indent=1))
    for key, s in table.items():
        print(
            f"{key:22s} pos {s['pos_med']:.3f}/{s['pos_mean']:.3f}/{s['pos_p90']:.3f}"
            f" vel {s['vel_med']:5.2f}/{s['vel_p90']:6.2f} >12 {s['over12']:4d}"
            f" fast {s['fast_pos_med']:.3f} {s['fast_lag']:+.3f}"
            f" turn {s['turn_n']} {s['turn_pos_med']:.3f}"
        )
    for key, s in links.items():
        print(
            key,
            {
                k: s[k]
                for k in s
                if k
                in (
                    "tracks",
                    "frag_mean",
                    "switches",
                    "recall",
                    "extra",
                    "vel_p90",
                    "over12",
                )
            },
        )
    print({k: chosen[k] for k in ("window", "tau", "gap", "filter", "causal_filter")})


def arms(clip, method):
    """Every reported arm of one clip as drawn markers, plus what scoring needs."""
    spec, seq, size, A, seg = prepare(clip)
    fps = spec["fps"]
    votes = consensus(seq, A, seg, size, method["window"], method["tau"])
    cal, own_cal = accepted(votes), [f["H"] for f in seq]
    ids, old = link(seq, A, seg, gap=method["gap"]), iou_links(seq)
    out = {
        "per-frame": per_frame(seq, own_cal),
        "consensus": per_frame(seq, cal),
        "filter-only": draw(seq, ids, own_cal, fps, method["filter"]),
        "consensus+iou-link": draw(seq, old, cal, fps, method["filter"], 0, 1),
        "final": draw(seq, ids, cal, fps, method["filter"]),
        "final-causal-filter": draw(seq, ids, cal, fps, method["causal_filter"]),
        "final+carried": draw(seq, ids, [c["H"] for c in votes], fps, method["filter"]),
    }
    return spec, seq, (size, A, seg), votes, {"new": ids, "old": old}, out


def digest(shown):
    """Stable fingerprint of drawn markers (millimetre resolution)."""
    import hashlib

    rows = [
        (
            t,
            m["track"],
            -1 if m["j"] is None else m["j"],
            *np.round(m["xy"], 3).tolist(),
        )
        for t, frame in enumerate(shown)
        for m in frame
    ]
    return hashlib.sha256(json.dumps(sorted(rows)).encode()).hexdigest()


def seal():
    """Fingerprint blind-panel outputs. Refuses to run once their labels are local."""
    method = json.loads((OUT / "method.json").read_text())
    if any((LABELS[c] / c).exists() for c in BLIND):
        raise SystemExit("Blind labels are already present; sealing must come first.")
    marks = {}
    for clip in BLIND:
        out = arms(clip, method)[-1]
        marks[clip] = {name: digest(shown) for name, shown in out.items()}
    record = {
        k: method[k]
        for k in ("window", "tau", "gap", "shortest", "filter", "causal_filter")
    }
    (OUT / "sealed.json").write_text(
        json.dumps({"method": record, "digests": marks}, indent=1)
    )
    print(json.dumps(record))


def labels():
    """Fetch blind-panel annotations, only after seal()."""
    import zipfile

    from demo_inputs import TEST_ZIP
    from gsr_sample import URL, RangeReader

    if not (OUT / "sealed.json").exists():
        raise SystemExit("Run seal first.")
    for clip in BLIND:
        dest = OUT / "labels" / clip
        dest.mkdir(parents=True, exist_ok=True)
        url = URL.replace("valid.zip", "test.zip") if clip in TEST_ZIP else URL
        with zipfile.ZipFile(RangeReader(url)) as archive:
            (dest / "Labels-GameState.json").write_bytes(
                archive.read(f"{clip}/Labels-GameState.json")
            )
        print(clip, flush=True)


def evaluate():
    method = json.loads((OUT / "method.json").read_text())
    sealed = json.loads((OUT / "sealed.json").read_text())
    summary = {}
    for clip in LABELS:
        spec, seq, (size, A, seg), votes, ids, out = arms(clip, method)
        if (
            clip in BLIND
            and {k: digest(v) for k, v in out.items()} != sealed["digests"][clip]
        ):
            raise ValueError(f"{clip}: outputs differ from the sealed run")
        attach(seq, clip)
        fps = spec["fps"]
        own = [f["H"] is not None for f in seq]
        who = {"new": owners(seq, ids["new"]), "old": owners(seq, ids["old"])}
        shift = [c["shift_px"] for c in votes if c["shift_px"] is not None]
        rows = {
            name: score(seq, shown, fps, own, who["old" if "iou" in name else "new"])
            for name, shown in out.items()
        }
        rows["final+carried"]["all_frames"] = score(
            seq, out["final+carried"], fps, None, who["new"]
        )
        summary[clip] = {
            "panel": "blind"
            if clip in BLIND
            else "development"
            if clip == DEV
            else "seen",
            "frames": len(seq),
            "accepted": sum(own),
            "carried": sum(c["H"] is not None and not c["own"] for c in votes),
            "labelled_refused_people": sum(
                a["xy"] is not None
                for f, o in zip(seq, own, strict=True)
                if not o
                for a in f["people"]
            ),
            "consensus_shift_px": {
                "median": quant(shift, 50),
                "p90": quant(shift, 90),
                "max": max(shift),
            },
            "links": {k: link_score(seq, v) for k, v in ids.items()},
            "arms": rows,
        }
        # Controlled hole: hide accepted frames, carry the calibration across them,
        # and compare with the hidden per-frame result on the same people.
        lo, hi = HOLE
        if all(own[lo:hi]):
            truth_cal = [f["H"] for f in seq]
            for f in seq[lo:hi]:
                f["H"] = None
            carried = consensus(seq, A, seg, size, method["window"], method["tau"])
            hole = [lo <= t < hi for t in range(len(seq))]
            summary[clip]["hole"] = {
                "frames": hi - lo,
                "own": score(seq, per_frame(seq, truth_cal), fps, hole),
                "carried": score(
                    seq, per_frame(seq, [c["H"] for c in carried]), fps, hole
                ),
            }
        s, b = rows["final"], rows["per-frame"]
        print(
            f"{clip} {summary[clip]['panel']:11s} pos {b['pos_med']:.2f}->{s['pos_med']:.2f}"
            f" p90 {b['pos_p90']:.2f}->{s['pos_p90']:.2f} | vel {b['vel_med']:.2f}->{s['vel_med']:.2f}"
            f" p90 {b['vel_p90']:.2f}->{s['vel_p90']:.2f} | >12 {b['over12']}/{b['pairs']}->{s['over12']}/{s['pairs']}"
            f" | recall {b['recall']:.3f}->{s['recall']:.3f} extra {b['extra']}->{s['extra']}",
            flush=True,
        )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))


def teams():
    """Kit split against annotated roles, counted per matched detection.

    Not a blind test: the membership radius was fixed after looking at all six
    clips (see teams-first-blind.json for the earlier per-kit radius on the
    three later clips). `players_split` is the share of outfield players put
    with their own team under the better of the two kit-to-team mappings.
    """
    from collections import Counter

    from team_colors import per_frame as kit_frames
    from team_colors import roles, shirts, split

    method = json.loads((OUT / "method.json").read_text())
    result = {}
    for clip in LABELS:
        spec, seq, size, A, seg = prepare(clip)
        attach(seq, clip)
        ids = link(seq, A, seg, gap=method["gap"])
        cal = accepted(consensus(seq, A, seg, size, method["window"], method["tau"]))
        trail = defaultdict(list)
        for frame in draw(seq, ids, cal, spec["fps"], method["filter"]):
            for m in frame:
                trail[m["track"]].append(m["xy"])
        where = {k: np.median(v, axis=0) for k, v in trail.items()}
        drawn = {k for k, xy in where.items() if inside(xy)}
        samples = shirts(clip, seq, ids, drawn)
        centre, _, label = split(samples)
        role, _ = roles(label, where, samples)
        kit = kit_frames(samples, centre, label, len(seq))
        table = Counter()
        for t, (f, track) in enumerate(zip(seq, ids, strict=True)):
            for j, a in f["gt"].items():
                k = int(track[j])
                if k not in drawn:
                    continue
                if k not in kit:
                    got = "unlabelled"
                elif kit[k][t] < 2:
                    got = f"kit{kit[k][t]}"
                else:
                    got = "keeper" if role[k].startswith("keeper") else "official"
                table[a["role"], a["team"], got] += 1
        players = {k[1:]: n for k, n in table.items() if k[0] == "player"}
        total = sum(players.values())
        right = max(
            players.get(("left", a), 0) + players.get(("right", b), 0)
            for a, b in (("kit0", "kit1"), ("kit1", "kit0"))
        )

        def share(who, got, table=table):
            rows = Counter()
            for (role_name, _, label_name), count in table.items():
                if role_name == who:
                    rows[label_name] += count
            return [rows[got], sum(rows.values())]

        result[clip] = {
            "panel": "added-later" if clip in BLIND else "rule-shaping",
            "players_split": [right, total],
            "players_as_official_or_keeper": sum(
                n for k, n in players.items() if k[1] in ("official", "keeper")
            ),
            "referees_as_official": share("referee", "official"),
            "goalkeepers_as_keeper": share("goalkeeper", "keeper"),
            "table": {
                "|".join(map(str, k)): n for k, n in sorted(table.items(), key=str)
            },
        }
        r = result[clip]
        print(
            clip,
            r["panel"],
            "players",
            r["players_split"],
            "referees",
            r["referees_as_official"],
            "goalkeepers",
            r["goalkeepers_as_keeper"],
            flush=True,
        )
    (OUT / "teams.json").write_text(json.dumps(result, indent=1))


def refused():
    """Why frames are refused: missing landmarks, or a usable calibration turned down?

    For every frame the frozen single-frame calibrator is run again without its
    gate. Reported per clip and gate outcome: how many pitch landmarks the
    keypoint network found, whether any calibration came out, how far that
    calibration is from the flow consensus, and its position error on labels.
    """
    import sys
    from collections import Counter

    from chalk_features import REPO
    from line_refinement import assess_mapping
    from specialist_fit import fit_camera

    sys.path.insert(0, str(REPO.resolve()))
    from utils.utils_calib import FramebyFrameCalib

    method = json.loads((OUT / "method.json").read_text())
    result = {}
    for clip in LABELS:
        _, seq, size, A, seg = prepare(clip)
        attach(seq, clip)
        votes = consensus(seq, A, seg, size, method["window"], method["tau"])
        groups = defaultdict(lambda: defaultdict(list))
        for f, v, (key, path) in zip(seq, votes, frames(clip).items(), strict=True):
            g = groups[f["mode"]]
            feature = json.loads(
                (
                    ROOT / clip / "features" / (key.replace("/", "-") + ".json")
                ).read_bytes()
            )["variants"]["0.7867"]
            g["landmarks"].append(len(feature["direct_points"]))
            labelled = [(j, a["xy"]) for j, a in f["gt"].items() if a["xy"] is not None]
            cv2.setRNGSeed(0)
            try:
                camera = fit_camera(feature, FramebyFrameCalib, True)
            except (ValueError, np.linalg.LinAlgError, cv2.error):
                camera = None
            g["solved"].append(camera is not None)
            if camera is not None:
                H = np.array(camera["H"])
                gate = assess_mapping(
                    cv2.imread(str(path)), f["boxes"].tolist(), camera["H"]
                )
                g["gate"].append(gate["reason"])
                xy = ground(H, f["boxes"])
                g["own_error"] += [
                    float(np.linalg.norm(xy[j] - t)) for j, t in labelled
                ]
                if v["H"] is not None:
                    uv, _ = warp(v["H"], GRID)
                    seen = (
                        (uv > 0).all(axis=1)
                        & (uv[:, 0] < size[0])
                        & (uv[:, 1] < size[1])
                    )
                    if seen.sum() >= 4:
                        apart = warp(H, GRID[seen])[0] - uv[seen]
                        g["apart_px"].append(
                            float(np.median(np.linalg.norm(apart, axis=1)))
                        )
            if v["H"] is not None:
                xy = ground(v["H"], f["boxes"])
                g["consensus_error"] += [
                    float(np.linalg.norm(xy[j] - t)) for j, t in labelled
                ]
        result[clip] = {
            mode: {
                "frames": len(g["landmarks"]),
                "landmarks_median": float(np.median(g["landmarks"])),
                "solved": int(sum(g["solved"])),
                "single_frame_gate": dict(Counter(g["gate"])),
                "apart_px_median": quant(g["apart_px"], 50),
                "own_error_m": [quant(g["own_error"], 50), quant(g["own_error"], 90)],
                "consensus_error_m": [
                    quant(g["consensus_error"], 50),
                    quant(g["consensus_error"], 90),
                ],
                "scored_people": len(g["own_error"]),
            }
            for mode, g in groups.items()
        }
        print(clip, json.dumps(result[clip], ensure_ascii=False), flush=True)
    (OUT / "refused.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))


def oracle():
    """Ceiling for a better detector: annotated boxes through the unchanged pipeline."""
    method = json.loads((OUT / "method.json").read_text())
    result = {}
    for clip in LABELS:
        result[clip] = {}
        for kind in ("detector", "annotated"):
            spec, seq, size, A, seg = prepare(clip)
            attach(seq, clip)
            if kind == "annotated":
                for f in seq:
                    f["boxes"] = np.array(
                        [a["box"] for a in f["people"]], float
                    ).reshape(-1, 4)
                attach(seq, clip)
            own = [f["H"] is not None for f in seq]
            cal = accepted(
                consensus(seq, A, seg, size, method["window"], method["tau"])
            )
            ids = link(seq, A, seg, gap=method["gap"])
            shown = draw(seq, ids, cal, spec["fps"], method["filter"])
            result[clip][kind] = {
                **score(seq, shown, spec["fps"], own, owners(seq, ids)),
                **link_score(seq, ids),
            }
        d, o = result[clip]["detector"], result[clip]["annotated"]
        print(
            f"{clip} over12 {d['over12']}->{o['over12']} switches {d['switches']}->{o['switches']}"
            f" recall {d['recall']:.3f}->{o['recall']:.3f} extra {d['extra']}->{o['extra']}"
            f" pos {d['pos_med']:.2f}->{o['pos_med']:.2f}",
            flush=True,
        )
    (OUT / "oracle.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=[
            "calibrate",
            "fit",
            "seal",
            "labels",
            "evaluate",
            "teams",
            "refused",
            "oracle",
        ],
    )
    args = p.parse_args()
    {
        "calibrate": lambda: calibrate(list(BLIND)),
        "fit": fit,
        "seal": seal,
        "labels": labels,
        "evaluate": evaluate,
        "teams": teams,
        "refused": refused,
        "oracle": oracle,
    }[args.stage]()
