"""Swap candidate detector boxes into the fixed position pipeline and score them on GSR labels.

Calibration, flow, linking and filtering stay exactly as sealed in
`.runtime/ground-tracks/method.json`; only the person boxes change. Each
candidate's score threshold and cross-class overlap limit are chosen on SNGS-023
and then held for the rest.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from demo_inputs import BLIND
from ground_eval import (
    DEV,
    LABELS,
    accepted,
    attach,
    draw,
    link_score,
    owners,
    prepare,
    score,
)
from ground_eval import OUT as TRACKS
from ground_tracks import consensus, link

OUT = Path(".runtime/detector")
CLASSES = ["player", "goalkeeper", "referee", "ball", "other"]
PEOPLE = (0, 1, 2, 4)
BALL = 3
GRID = (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7)
OVERLAPS = (0.5, 0.6, 0.7, 0.8, 1.0)  # 1.0 keeps the detector's own per-class output
BALL_REACH = 12  # px between centres for a ball detection to count


def candidates():
    return {
        p.stem.split("-", 1)[1]: json.loads(p.read_bytes())
        for p in sorted((OUT / "output").glob("predictions-*.json"))
    }


def overlap(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    both = max(0.0, w) * max(0.0, h)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both
    return both / max(area, 1e-9)


def swap(seq, pred, threshold, limit=1.0):
    """Replace every frame's boxes with the candidate's people above the threshold.

    Both detectors suppress overlaps per class, so one person can come back as a
    player box and a referee box; `limit` drops the weaker of two boxes that
    overlap more than that, whatever their classes.
    """
    for f in seq:
        row = pred[f"{f['frame']:06d}"]
        order = sorted(
            (
                i
                for i, (c, s) in enumerate(
                    zip(row["classes"], row["scores"], strict=True)
                )
                if c in PEOPLE and s >= threshold
            ),
            key=lambda i: -row["scores"][i],
        )
        keep = []
        for i in order:
            if all(overlap(row["boxes"][i], row["boxes"][j]) <= limit for j in keep):
                keep.append(i)
        keep.sort()
        f["boxes"] = np.array([row["boxes"][i] for i in keep], float).reshape(-1, 4)
        f["classes"] = [row["classes"][i] for i in keep]


def detection(seq):
    """Precision, recall and F1 of person boxes against annotated people (IoU 0.5)."""
    hit = sum(len(f["gt"]) for f in seq)
    boxes = sum(len(f["boxes"]) for f in seq)
    people = sum(len(f["people"]) for f in seq)
    p, r = hit / max(1, boxes), hit / max(1, people)
    return {"det_precision": p, "det_recall": r, "det_f1": 2 * p * r / max(1e-9, p + r)}


def pipeline(clip, method, pred=None, threshold=None, limit=1.0):
    spec, seq, size, A, seg = prepare(clip)
    if pred is not None:
        swap(seq, pred, threshold, limit)
    attach(seq, clip)
    own = [f["H"] is not None for f in seq]
    cal = accepted(consensus(seq, A, seg, size, method["window"], method["tau"]))
    ids = link(seq, A, seg, gap=method["gap"])
    shown = draw(seq, ids, cal, spec["fps"], method["filter"])
    row = {
        **score(seq, shown, spec["fps"], own, owners(seq, ids)),
        **link_score(seq, ids),
        **detection(seq),
    }
    if pred is not None:
        # What the detector's own class says about the people it found.
        table = Counter(
            (a["role"], CLASSES[f["classes"][j]])
            for f in seq
            for j, a in f["gt"].items()
        )
        row["roles"] = {f"{role}|{got}": n for (role, got), n in sorted(table.items())}
    return row


def balls(clip, pred, threshold):
    """Best ball detection per frame against the annotated ball centre."""
    d = json.loads((LABELS[clip] / clip / "Labels-GameState.json").read_bytes())
    number = {im["image_id"]: int(im["file_name"][:6]) for im in d["images"]}
    truth = {}
    for a in d["annotations"]:
        if a.get("category_id") == 4 and a.get("bbox_image"):
            b = a["bbox_image"]
            truth[number[a["image_id"]]] = (b["x"] + b["w"] / 2, b["y"] + b["h"] / 2)
    labelled = found = fired = 0
    for name, row in pred.items():
        best = max(
            (
                (s, b)
                for b, s, c in zip(
                    row["boxes"], row["scores"], row["classes"], strict=True
                )
                if c == BALL and s >= threshold
            ),
            default=None,
        )
        gt = truth.get(int(name))
        labelled += gt is not None
        fired += best is not None
        if best and gt:
            x, y = (best[1][0] + best[1][2]) / 2, (best[1][1] + best[1][3]) / 2
            found += np.hypot(x - gt[0], y - gt[1]) <= BALL_REACH
    return {"labelled": labelled, "detected": fired, "correct": int(found)}


def fit():
    """Score threshold and overlap limit per candidate: best person F1 on the development clip."""
    chosen = {}
    for name, pred in candidates().items():
        table = {}
        for threshold in GRID:
            for limit in OVERLAPS:
                _, seq, *_ = prepare(DEV)
                swap(seq, pred[DEV], threshold, limit)
                attach(seq, DEV)
                table[threshold, limit] = detection(seq)
        best, limit = max(table, key=lambda k: table[k]["det_f1"])
        ball = {t: balls(DEV, pred[DEV], t) for t in GRID}
        best_ball = max(
            ball, key=lambda t: 2 * ball[t]["correct"] - ball[t]["detected"]
        )
        chosen[name] = {
            "threshold": best,
            "overlap": limit,
            "ball_threshold": best_ball,
            "development": {f"{t}/{o}": v for (t, o), v in table.items()},
            "development_ball": {str(k): v for k, v in ball.items()},
        }
        print(name, "people", best, limit, table[best, limit], flush=True)
        print(name, "ball", best_ball, ball[best_ball], flush=True)
    (OUT / "thresholds.json").write_text(json.dumps(chosen, indent=1))


def evaluate():
    method = json.loads((TRACKS / "method.json").read_text())
    chosen = json.loads((OUT / "thresholds.json").read_text())
    preds = candidates()
    result = {}
    for clip in LABELS:
        rows = {"coco-frcnn": pipeline(clip, method)}
        for name, pred in preds.items():
            rows[name] = pipeline(
                clip,
                method,
                pred[clip],
                chosen[name]["threshold"],
                chosen[name]["overlap"],
            )
            rows[name]["ball"] = balls(clip, pred[clip], chosen[name]["ball_threshold"])
        result[clip] = {
            "panel": "development"
            if clip == DEV
            else "blind"
            if clip in BLIND
            else "seen",
            "arms": rows,
        }
        for name, r in rows.items():
            print(
                f"{clip} {name:11s} P {r['det_precision']:.3f} R {r['det_recall']:.3f}"
                f" | drawn recall {r['recall']:.3f} extra {r['extra']:3d}"
                f" | pos {r['pos_med']:.2f}/{r['pos_p90']:.2f}"
                f" | vel {r['vel_med']:.2f}/{r['vel_p90']:.2f}"
                f" | >12 {r['over12']:3d}/{r['pairs']} | switches {r['switches']:2d}"
                f" frag {r['frag_mean']:.1f}"
                + (f" | ball {r['ball']}" if "ball" in r else ""),
                flush=True,
            )
    (OUT / "summary.json").write_text(json.dumps(result, indent=1))


def final():
    """The clips as now cached, inferred end to end with the football detector.

    Unlike the box swap in `evaluate`, the calibration gate also saw the new
    boxes here. The old detector's rows are read back from `summary.json`.
    """
    method = json.loads((TRACKS / "method.json").read_text())
    before = json.loads((OUT / "summary.json").read_text())
    result = {}
    for clip in LABELS:
        row = pipeline(clip, method)
        result[clip] = {
            "panel": before[clip]["panel"],
            "final": row,
            "old": before[clip]["arms"]["coco-frcnn"],
            "swap": before[clip]["arms"]["yolo"],
        }
        for name in ("old", "swap", "final"):
            r = result[clip][name]
            print(
                f"{clip} {name:5s} recall {r['recall']:.3f} extra {r['extra']:3d}"
                f" | pos {r['pos_med']:.2f}/{r['pos_p90']:.2f}"
                f" | vel {r['vel_med']:.2f} | >12 {r['over12']:3d}/{r['pairs']}"
                f" | switches {r['switches']:2d}",
                flush=True,
            )
    (OUT / "final.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stages = {"fit": fit, "evaluate": evaluate, "final": final}
    parser.add_argument("stage", choices=stages)
    stages[parser.parse_args().stage]()
