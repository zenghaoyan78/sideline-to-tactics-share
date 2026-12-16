"""Compare finite-window heading filters on continuous tracks; tune on one subject only."""

import csv
import json
from collections import defaultdict
from itertools import groupby, pairwise

import ezc3d
import numpy as np
from pose_benchmark_eval import COMMON, backproject, heading, knee_angles
from temporal_inputs import ASP, MATCH, ORIGINAL, ROOT


def wrap(x):
    return (x + 180) % 360 - 180


def aspset_rows(subject):
    result = []
    for c in json.loads((ASP / "panel.json").read_text()):
        if c["subject"] != subject:
            continue
        name = c["key"]
        root = ASP / "ASPset-510/test"
        meta = json.loads(
            (
                root / "cameras" / subject / (subject + "-" + c["camera"] + ".json")
            ).read_text()
        )
        K = np.array(meta["intrinsic_matrix"]).reshape(3, 4)[:, :3]
        E = np.array(meta["extrinsic_matrix"]).reshape(4, 4)
        truth = ezc3d.c3d(
            str(root / "joints_3d" / subject / (subject + "-" + c["clip"] + ".c3d"))
        )
        labels = truth["parameters"]["POINT"]["LABELS"]["value"]
        if truth["header"]["points"]["first_frame"] != 0 or truth["parameters"][
            "POINT"
        ]["UNITS"]["value"] != ["mm"]:
            raise ValueError(name)
        w = truth["data"]["points"][:3, [labels.index(j) for j in COMMON], :].transpose(
            2, 1, 0
        )
        boxes = np.loadtxt(
            root / "boxes" / subject / (name + ".csv"), delimiter=",", skiprows=1
        )
        predictions = json.loads((ROOT / "aspset" / (name + ".json")).read_text())
        if len(predictions) != len(w) or len(w) != len(boxes):
            raise ValueError(name)
        for i, box in enumerate(boxes):
            p = predictions[str(i)]
            pred = backproject(
                np.asarray(p["xy_px"])[5:17],
                np.asarray(p["relative_z"])[5:17],
                K[1, 1] * 1700 / (box[3] - box[1]),
                K,
            )
            gt = w[i] @ E[:3, :3].T + E[:3, 3]
            yaw = heading(pred, E[:3, :3].T)
            result.append(
                {
                    "clip": name,
                    "track": 0,
                    "frame": i,
                    "box": box.tolist(),
                    "yaw": yaw,
                    "knees": knee_angles(pred).tolist(),
                    "gt": heading(gt, E[:3, :3].T),
                    "gt_knees": knee_angles(gt).tolist(),
                }
            )
    return result


def segments(rows):
    tracks = defaultdict(list)
    for r in rows:
        if r["yaw"] is not None:
            tracks[r["clip"], r["track"]].append(r)
    for track in tracks.values():
        track.sort(key=lambda r: r["frame"])
        for _, run in groupby(
            enumerate(track), lambda item: item[1]["frame"] - item[0]
        ):
            yield [r for _, r in run]


def correct(y, method):
    out = y.copy()
    if method == "ema":
        for i in range(1, len(y)):
            out[i] = out[i - 1] + 0.5 * wrap(y[i] - out[i - 1])
    elif method.startswith("pulse"):
        # One-frame or two-frame excursions bracketed by agreeing endpoints.
        max_span = int(method[-1])
        for n in range(1, max_span + 1):
            for i in range(1, len(y) - n):
                left, right = y[i - 1], y[i + n]
                gap = wrap(right - left)
                interp = left + gap * np.arange(1, n + 1) / (n + 1)
                if abs(gap) <= 35 and np.all(abs(wrap(y[i : i + n] - interp)) >= 45):
                    out[i : i + n] = interp
    elif method == "center3":
        # Circular median: pick the observed heading with smallest
        # total angular distance, tie-breaking in favor of the current frame.
        for i in range(1, len(y) - 1):
            v = y[[i, i - 1, i + 1]]
            out[i] = v[np.argmin(np.abs(wrap(v[:, None] - v)).sum(axis=1))]
    elif method != "raw":
        raise ValueError(method)
    return out


def apply(rows, method, knee_mode):
    for r in rows:
        r["after"] = r["yaw"]
        r["after_knees"] = r["knees"]
    for group in segments(rows):
        y = np.array([r["yaw"] for r in group])
        out = correct(y, method)
        for i, (r, v) in enumerate(zip(group, out, strict=True)):
            r["after"] = float(v % 360)
            if knee_mode == "center3" and 0 < i < len(group) - 1:
                r["after_knees"] = np.median(
                    [p["knees"] for p in group[i - 1 : i + 2]], axis=0
                ).tolist()


def quant(x, q):
    return float(np.percentile(x, q)) if len(x) else None


def stats(rows):
    has_gt = bool(rows) and "gt" in rows[0]
    stats = {}
    for k in ("yaw", "after"):
        adj = []
        for group in segments(rows):
            adj.extend(abs(wrap(np.diff([r[k] for r in group]))))
        adj = np.asarray(adj)
        valid = [r for r in rows if r["yaw"] is not None]
        edits = np.array([abs(wrap(r[k] - r["yaw"])) for r in valid])
        knees = "knees" if k == "yaw" else "after_knees"
        changed = sum(
            np.max(np.abs(np.array(r[knees]) - r["knees"])) >= 1 for r in rows
        )
        s = {
            "valid": len(valid),
            "pairs": len(adj),
            "median": quant(adj, 50),
            "p90": quant(adj, 90),
            "jump90": int(sum(adj > 90)),
            "jump150": int(sum(adj >= 150)),
            "changed": int(sum(edits > 1e-6)),
            "changed1": int(sum(edits >= 1)),
            "knee_changed1": int(changed),
        }
        s["changed1_pct"] = 100 * s["changed1"] / len(valid) if valid else None
        s["any_changed1"] = int(
            sum(
                abs(wrap(r[k] - r["yaw"])) >= 1
                or np.max(np.abs(np.array(r[knees]) - r["knees"])) >= 1
                for r in valid
            )
        )
        if has_gt:
            s["knees_lr_mae"] = np.mean(
                [np.abs(np.array(r[knees]) - r["gt_knees"]) for r in rows], axis=0
            ).tolist()
            errors = np.array(
                [abs(wrap(r[k] - r["gt"])) for r in valid if r["gt"] is not None]
            )
            s.update(
                gt_n=len(errors),
                flip=int(sum(errors > 90)),
                extreme=int(sum(errors >= 150)),
                nonflip=quant(errors[errors <= 90], 50),
                yaw_mae=float(errors.mean()),
                knee_mae=float(
                    np.mean([np.abs(np.array(r[knees]) - r["gt_knees"]) for r in rows])
                ),
            )
        stats[k] = s
    return stats


def fit():
    dev = aspset_rows("1e28")
    scores = {}
    for method in ("raw", "ema", "center3", "pulse1", "pulse2"):
        apply(dev, method, "raw")
        scores[method] = stats(dev)["after"]
    # Fix objective before loading the second subject. Prefer raw if tied.
    method = min(scores, key=lambda m: scores[m]["yaw_mae"])
    apply(dev, method, "center3")
    candidate = stats(dev)["after"]["knee_mae"]
    knee_mode = "center3" if candidate < scores["raw"]["knee_mae"] else "raw"
    chosen = {
        "method": method,
        "knees": knee_mode,
        "development": scores,
        "center3_knee_mae": candidate,
    }
    (ROOT / "method.json").write_text(json.dumps(chosen, indent=2))
    return chosen


def evaluate():
    selected = json.loads((ROOT / "method.json").read_text())
    panels = {"ASP-dev": aspset_rows("1e28"), "ASP-test": aspset_rows("8a59")}
    summary = {}
    for c in [ORIGINAL, *MATCH]:
        panels[c] = json.loads((ROOT / (c + ".json")).read_text())
    panels["SoccerNet"] = [row for clip in [ORIGINAL, *MATCH] for row in panels[clip]]
    for key, rows in panels.items():
        apply(rows, selected["method"], selected["knees"])
        summary[key] = stats(rows)
        if key in ("ASP-test", "SoccerNet", "ASP-dev"):
            (ROOT / (key + "-scored.json")).write_text(
                json.dumps(rows, allow_nan=False)
            )
    # Score the already-filtered outputs a second time on annotated players.
    # Segment on BOTH identities so a visual ID switch never becomes a player turn.
    matched_players = [
        {**r, "track": (r["track"], r["official"])}
        for r in panels["SoccerNet"]
        if r["official"] is not None
    ]
    summary["SoccerNet labelled players"] = stats(matched_players)
    with (ROOT / "anatomy.csv").open("w", newline="") as f:
        fields = [
            "clip",
            "frame",
            "track",
            "official",
            "yaw",
            "left_knee",
            "right_knee",
            "left_foot",
            "right_foot",
            "conflict",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in panels["SoccerNet"]:
            if r["anatomy"]:
                writer.writerow({**{k: r[k] for k in fields[:5]}, **r["anatomy"]})
    qc = {}
    for clip in [ORIGINAL, *MATCH]:
        rows = panels[clip]
        transitions = [(a, b) for group in segments(rows) for a, b in pairwise(group)]
        matched = [
            (a, b)
            for a, b in transitions
            if a["official"] is not None and b["official"] is not None
        ]
        skel = [r for r in rows if r["level"] == "skeleton"]
        both = [
            r
            for r in skel
            if any(
                all(s + "_" + kind in r["anatomy"] for s in ("left", "right"))
                for kind in ("foot", "knee")
            )
        ]
        qc[clip] = {
            "frames": 50,
            "frames_with_yaw": len({r["frame"] for r in rows}),
            "skeleton": len(skel),
            "bilateral_valid": len(both),
            "conflicts": sum(bool(r["anatomy"].get("conflict")) for r in both),
            "gt_id_pairs": len(matched),
            "gt_id_switch": sum(a["official"] != b["official"] for a, b in matched),
            "overlap50": sum(r["overlap"] >= 0.5 for r in rows),
        }
    (ROOT / "coverage.json").write_text(json.dumps(qc, indent=2))
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    import sys

    {"fit": fit, "evaluate": evaluate}[sys.argv[1]]()
