"""A light ball track from the detector's per-frame ball candidates.

The detector finds the ball in about seven frames out of ten and fires on other
small white things now and then. Candidates are linked into short tracks along
the camera-compensated image, isolated ones are dropped, and short gaps are
filled. The ball is placed on the pitch as if it were on the ground, which is
wrong whenever it is in the air: samples that would need an impossible ground
speed, or land outside the pitch, are not drawn.

    python experiments/ball_track.py     # score against the labelled clips
"""

import itertools
import json

import numpy as np

REACH = 0.045  # image widths a ball may move per frame (about 35 m/s seen close up)
GAP = 12  # frames a track may lose the ball and still be the same track
SHORTEST = 3  # detections; anything shorter is treated as an isolated false alarm
FASTEST = 40.0  # m/s on the ground; faster means the ball was in the air
MARGIN = 1.0  # metres outside the lines that still count as on the pitch


def centre(box):
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


def warp(matrix, point):
    p = matrix @ np.array([point[0], point[1], 1.0])
    return p[:2] / p[2]


def link(seq, A, seg, width):
    """Tracks of (frame index, image centre, score), most confident detection first."""
    from ground_tracks import carry

    tracks = []
    for t, f in enumerate(seq):
        used = set()
        for box in sorted(f["balls"], key=lambda b: -b[4]):
            here, best = centre(box), None
            for k, track in enumerate(tracks):
                s, last, _ = track[-1]
                if k in used or s == t or t - s > GAP or seg[s] != seg[t]:
                    continue
                moved = np.linalg.norm(here - warp(carry(A, seg, s, t), last))
                if moved <= REACH * width * (t - s) and (
                    best is None or moved < best[0]
                ):
                    best = (moved, k)
            if best is None:
                tracks.append([(t, here, box[4])])
                used.add(len(tracks) - 1)
            else:
                tracks[best[1]].append((t, here, box[4]))
                used.add(best[1])
    return [track for track in tracks if len(track) >= SHORTEST]


def image_track(seq, A, seg, width):
    """Ball centre per frame in the image (or None), and whether it was detected there.

    Frames that carry `ballCandidates` (see `ball_path.attach`) get the
    whole-clip path through them instead.
    """
    from ground_tracks import carry

    if seq and "ballCandidates" in seq[0]:
        import ball_path

        return ball_path.follow(seq, A, seg, width)

    tracks = link(seq, A, seg, width)
    owner = {}
    # Where tracks overlap in time, the one with more total confidence keeps the frames.
    for track in sorted(tracks, key=lambda tr: sum(s for _, _, s in tr)):
        for (a, pa, _), (b, pb, _) in itertools.pairwise(track):
            for t in range(a, b):
                if t == a:
                    owner[t] = (pa, True)
                    continue
                # Fill the gap along the camera-compensated straight line.
                w = (t - a) / (b - a)
                ahead = warp(carry(A, seg, a, t), pa)
                back = warp(carry(A, seg, b, t), pb)
                owner[t] = ((1 - w) * ahead + w * back, False)
        owner[track[-1][0]] = (track[-1][1], True)
    return [owner.get(t) for t in range(len(seq))]


def ground(seq, cal, A, seg, size, fps):
    """Per frame {"xy": [x, y], "seen": bool} on the pitch, or None."""
    from ground_tracks import inside

    out = []
    for found, H in zip(image_track(seq, A, seg, size[0]), cal, strict=True):
        if found is None or H is None:
            out.append(None)
            continue
        xy = warp(np.linalg.inv(H), found[0])
        out.append({"xy": xy, "seen": found[1]} if inside(xy, MARGIN) else None)
    # A ball in the air projects far beyond where it is: drop what the ground
    # could not have carried.
    keep = [b is not None for b in out]
    for t in range(1, len(out)):
        if not (out[t] and out[t - 1]):
            continue
        if np.linalg.norm(out[t]["xy"] - out[t - 1]["xy"]) * fps > FASTEST:
            keep[t] = keep[t - 1] = False
    return [
        {"xy": np.round(b["xy"], 2).tolist(), "seen": bool(b["seen"])} if k else None
        for b, k in zip(out, keep, strict=True)
    ]


def evaluate():
    """Against annotated ball boxes: frames where the ball is found within 12 px."""
    from detector_eval import BALL_REACH
    from ground_eval import LABELS, prepare

    table = {}
    for clip in LABELS:
        _spec, seq, size, A, seg = prepare(clip)
        d = json.loads((LABELS[clip] / clip / "Labels-GameState.json").read_bytes())
        number = {im["image_id"]: int(im["file_name"][:6]) for im in d["images"]}
        truth = {}
        for a in d["annotations"]:
            if a.get("category_id") == 4 and a.get("bbox_image"):
                b = a["bbox_image"]
                truth[number[a["image_id"]]] = (
                    b["x"] + b["w"] / 2,
                    b["y"] + b["h"] / 2,
                )
        tracked = image_track(seq, A, seg, size[0])
        rows = {"labelled": 0}
        for key in ("detector", "track"):
            rows[key] = {"shown": 0, "right": 0, "shown_unlabelled": 0}
        for f, found in zip(seq, tracked, strict=True):
            gt = truth.get(f["frame"])
            rows["labelled"] += gt is not None
            best = max(f["balls"], key=lambda b: b[4], default=None)
            for key, uv in (
                ("detector", None if best is None else centre(best)),
                ("track", None if found is None else found[0]),
            ):
                if uv is None:
                    continue
                rows[key]["shown"] += 1
                if gt is None:
                    rows[key]["shown_unlabelled"] += 1
                else:
                    rows[key]["right"] += bool(np.linalg.norm(uv - gt) <= BALL_REACH)
        table[clip] = rows
        print(clip, json.dumps(rows), flush=True)
    return table


if __name__ == "__main__":
    from pathlib import Path

    result = evaluate()
    out = Path(".runtime/speed")
    out.mkdir(parents=True, exist_ok=True)
    (out / "ball.json").write_text(json.dumps(result, indent=1))
