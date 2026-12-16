"""Who is down: crouching, sitting or lying, from the height of the box alone.

The calibration says how many pixels a metre is at a player's feet, so a box has
a height in metres. Each track is compared with its own standing height (the
80th percentile of its unobstructed boxes). A box under LOW of that, wider than
a standing person's, for at least LEAST frames, is somebody who is not upright.

The median height over a clip is also a check of the calibration that needs no
labels: people come out at about 1.6 to 2.0 m when it is right.
"""

import numpy as np

LOW = 0.70  # of the track's own standing height
WIDE = 0.75  # box width over height; a standing or running player is below it
LEAST = 5  # frames
CLEAR = 0.15  # IoU with another box above which a short box may just be hidden
SANE = (1.4, 2.3)  # metres a standing height must lie in to be believed


def heights(seq, ids, cal, cameras, size):
    """Per track: (frame, box, height in metres, width/height, overlap)."""
    from conserve import iou, leaving
    from ground_tracks import ground, inside

    out = {}
    for t, f in enumerate(seq):
        if cal[t] is None or cameras[t] is None or not len(f["boxes"]):
            continue
        K, R, shift = cameras[t]
        xy = ground(cal[t], f["boxes"])
        for j, box in enumerate(f["boxes"]):
            if not inside(xy[j]) or leaving(box, size):
                continue
            post = np.array([[*xy[j], 0.0], [*xy[j], 1.8]])
            c = (post @ R.T + shift) @ K.T
            uv = c[:, :2] / c[:, 2:]
            tall = box[3] - box[1]
            metres = 1.8 * tall / max(np.linalg.norm(uv[1] - uv[0]), 1e-6)
            others = np.delete(f["boxes"], j, axis=0)
            over = float(iou(box, others).max()) if len(others) else 0.0
            out.setdefault(int(ids[t][j]), []).append(
                (t, j, float(metres), float((box[2] - box[0]) / tall), over)
            )
    return out


def down(table):
    """{(frame, track): share of the standing height} for people who are not upright."""
    out = {}
    for k, rows in table.items():
        clear = [r[2] for r in rows if r[4] < CLEAR]
        if len(rows) < 15 or len(clear) < 5:
            continue
        tall = np.percentile(clear, 80)
        if not SANE[0] <= tall <= SANE[1]:
            continue
        run = []
        for r in [*rows, None]:
            low = r is not None and r[2] < LOW * tall and r[3] > WIDE and r[4] < CLEAR
            if low and (not run or r[0] - run[-1][0] <= 4):
                run.append(r)
            elif low or r is None or (run and r[0] - run[-1][0] > 4):
                if len(run) >= LEAST:
                    for t, _, h, _, _ in run:
                        out[t, k] = float(np.clip(h / tall, 0.25, 1))
                run = [r] if low else []
    return out


def typical(table):
    """Median height in metres over every clear box of the clip, or None."""
    clear = [r[2] for rows in table.values() for r in rows if r[4] < CLEAR]
    return float(np.median(clear)) if clear else None
