"""Split tracked people into two kits and everyone else, from shirt colour alone."""

import json

import cv2
import numpy as np
from demo_inputs import ROOT, frames
from ground_tracks import hidden

SHIRT = (0.25, 0.75, 0.16, 0.48)  # x0, x1, y0, y1 as fractions of the person box
WEIGHT = np.array([0.15, 1.0, 1.0])  # L, a, b
RADIUS = 15.0  # weighted Lab distance beyond which a colour belongs to neither kit
GRASS = 36  # summed |dLab| (8-bit) below which a pixel counts as background


def shirt(lab, box):
    """Median CIELAB of the shirt region of one box, grass-coloured pixels dropped."""
    x, y, X, Y = box
    w, h = X - x, Y - y
    top, low = int(y + SHIRT[2] * h), int(y + SHIRT[3] * h) + 1
    crop = lab[top:low, int(x + SHIRT[0] * w) : int(x + SHIRT[1] * w) + 1]
    side = np.concatenate(
        [
            lab[top:low, max(0, int(x - 0.3 * w)) : max(1, int(x))].reshape(-1, 3),
            lab[top:low, int(X) : int(X + 0.3 * w) + 1].reshape(-1, 3),
        ]
    )
    crop = crop.reshape(-1, 3)
    if len(side) >= 8:
        kit = crop[np.abs(crop - np.median(side, axis=0)).sum(axis=1) >= GRASS]
        if len(kit) >= 0.25 * len(crop):
            crop = kit
    return np.median(crop, axis=0) if len(crop) >= 10 else None


def box_colours(name, seq):
    """Shirt colour of every box before any linking: per frame a list of Lab or None.

    Occluded and tiny boxes get None. Cached beside the clip; the cache is tied
    to the number of boxes per frame.
    """
    cache = ROOT / name / "shirts.json"
    counts = [len(f["boxes"]) for f in seq]
    if cache.exists():
        data = json.loads(cache.read_bytes())
        if data["counts"] == counts:
            return [
                [None if c is None else np.array(c) for c in row] for row in data["lab"]
            ]
    out = []
    for path, f in zip(frames(name).values(), seq, strict=True):
        boxes = f["boxes"]
        row = [None] * len(boxes)
        if len(boxes):
            lab = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2LAB)
            lab = lab.astype(np.int16)
            blocked = hidden(boxes)
            for j, box in enumerate(boxes):
                if not blocked[j] and box[3] - box[1] >= 28:
                    row[j] = shirt(lab, box)
        out.append(row)
    cache.write_text(
        json.dumps(
            {
                "counts": counts,
                "lab": [[None if c is None else c.tolist() for c in r] for r in out],
            }
        )
    )
    return out


def shirts(name, seq, ids, drawn):
    """CIELAB shirt colour samples per track: {track: [(frame index, lab), ...]}.

    Only unoccluded boxes of drawn tracks are sampled. Pixels that look like the
    grass beside the box are dropped, so a loose box does not wash the kit out.
    """
    samples = {}
    for t, (path, f, track) in enumerate(
        zip(frames(name).values(), seq, ids, strict=True)
    ):
        boxes = f["boxes"]
        if not len(boxes) or not any(int(k) in drawn for k in track):
            continue
        lab = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2LAB).astype(np.int16)
        blocked = hidden(boxes)
        for j, (x, y, X, Y) in enumerate(boxes):
            k = int(track[j])
            if k not in drawn or blocked[j] or Y - y < 28:
                continue
            w, h = X - x, Y - y
            top, low = int(y + SHIRT[2] * h), int(y + SHIRT[3] * h) + 1
            crop = lab[top:low, int(x + SHIRT[0] * w) : int(x + SHIRT[1] * w) + 1]
            side = np.concatenate(
                [
                    lab[top:low, max(0, int(x - 0.3 * w)) : max(1, int(x))].reshape(
                        -1, 3
                    ),
                    lab[top:low, int(X) : int(X + 0.3 * w) + 1].reshape(-1, 3),
                ]
            )
            crop = crop.reshape(-1, 3)
            if len(side) >= 8:
                kit = crop[np.abs(crop - np.median(side, axis=0)).sum(axis=1) >= GRASS]
                if len(kit) >= 0.25 * len(crop):
                    crop = kit
            if len(crop) >= 10:
                samples.setdefault(k, []).append((t, np.median(crop, axis=0)))
    return {k: v for k, v in samples.items() if len(v) >= 3}


def gaps(x, centre):
    """Distance of colours to each kit centre; lightness counts less than hue.

    Sun and shade move L by tens of units inside one team, a and b by a few.
    """
    return np.linalg.norm((x[:, None] - centre[None]) * WEIGHT, axis=2)


def split(samples, rounds=20):
    """Two-kit clustering on track medians; colours outside both kits are 'other'.

    The laws of the game give referees and goalkeepers colours that differ from
    both teams, so they show up as outliers of a two-kit model. Returns the kit
    centres (CIELAB, OpenCV 8-bit scaling), the membership radius, and
    {track: 0 | 1 | 2 by its median colour}.
    """
    keys = list(samples)
    x = np.array([np.median([c for _, c in samples[k]], axis=0) for k in keys])
    if len(x) < 4:
        return None, RADIUS, dict.fromkeys(keys, 2)
    # Start from the two most separated colours among the central 80 % of
    # tracks, then run 2-medians that ignores colours beyond the radius.
    d = np.linalg.norm((x[:, None] - x[None]) * WEIGHT, axis=2)
    core = np.argsort(d.sum(axis=1))[: max(4, int(0.8 * len(x)))]
    i, j = np.unravel_index(d[np.ix_(core, core)].argmax(), (len(core),) * 2)
    weight = np.array([len(samples[k]) for k in keys], float)

    def settle(centre):
        for _ in range(rounds):
            dist = gaps(x, centre)
            near, member = dist.argmin(axis=1), dist.min(axis=1) <= RADIUS
            new = np.array(
                [
                    np.median(x[member & (near == c)], axis=0)
                    if (member & (near == c)).sum() >= 2
                    else centre[c]
                    for c in (0, 1)
                ]
            )
            if np.allclose(new, centre):
                break
            centre = new
        return centre, weight[gaps(x, centre).min(axis=1) <= RADIUS].sum()

    centre, covered = settle(np.array([x[core[i]], x[core[j]]]))
    # That start can land on a goalkeeper and leave a whole team outside. Both
    # teams together are most of the people on the pitch, so another start wins
    # if its two kits account for clearly more of what was seen.
    for a in range(len(x)):
        for b in range(a):
            if d[a, b] > RADIUS:
                other, more = settle(np.array([x[a], x[b]]))
                apart = np.linalg.norm((other[0] - other[1]) * WEIGHT)
                if more > 1.1 * covered and apart > RADIUS:
                    centre, covered = other, more
    dist = gaps(x, centre)
    label = np.where(dist.min(axis=1) <= RADIUS, dist.argmin(axis=1), 2)
    for n in np.flatnonzero(label == 2):
        for c in (0, 1):
            if shaded(x[n], centre[c]):
                label[n] = c
    return centre, RADIUS, dict(zip(keys, label.tolist(), strict=True))


def shaded(colour, kit, reach=10, vivid=25):
    """Whether a colour is a vivid kit seen in shade: same hue, less of everything.

    A yellow shirt keeps its ratio of b to L when the stand's shadow falls on
    it. White and grey kits have no hue to recognise, so they are not tried.
    """
    hue = kit[1:] - 128
    if np.hypot(*hue) < vivid or colour[0] >= kit[0]:
        return False
    return bool(np.linalg.norm(colour[1:] - 128 - hue * colour[0] / kit[0]) <= reach)


def per_frame(samples, centre, label, n, half=12):
    """Kit of every frame of every track, by a sliding majority of its samples.

    Tracks whose median colour is outside both kits stay 'other' throughout.
    For the rest, a linker hand-over between kits changes the marker colour
    where it happens instead of mislabelling the whole track.
    """
    out = {}
    for k, rows in samples.items():
        if label[k] == 2:
            out[k] = np.full(n, 2)
            continue
        ts = np.array([t for t, _ in rows])
        near = gaps(np.array([c for _, c in rows]), centre).argmin(axis=1)
        out[k] = np.array(
            [
                np.bincount(near[np.argsort(np.abs(ts - t))[: 2 * half + 1]]).argmax()
                for t in range(n)
            ]
        )
    return out


def swatch(lab, gain=2.2):
    """Display colour of a kit: its hue with boosted chroma, readable on grass."""
    L, a, b = lab
    pixel = np.uint8(
        [
            [
                [
                    np.clip(L, 95, 235),
                    *np.clip(128 + gain * (np.array([a, b]) - 128), 0, 255),
                ]
            ]
        ]
    )
    blue, green, red = cv2.cvtColor(pixel, cv2.COLOR_LAB2BGR)[0, 0].tolist()
    return f"#{red:02x}{green:02x}{blue:02x}"


def roles(label, where, samples):
    """Name the classes: kits by the half they occupy, and keepers among the rest.

    `where` maps track -> median pitch xy. A non-kit track that lives inside a
    penalty area is that side's goalkeeper, unless somebody in the same colour
    is a non-kit track outside it: that is the referee standing near the goal.
    """
    shirt = {k: np.median([c for _, c in v], axis=0) for k, v in samples.items()}

    def area(k):
        return abs(where[k][0]) >= 36 and abs(where[k][1]) <= 20.16

    free = [k for k, v in label.items() if v == 2 and k in where and not area(k)]

    def official(k):
        return any(
            np.linalg.norm((shirt[k] - shirt[o]) * WEIGHT) <= RADIUS
            for o in free
            if len(samples[o]) >= 25
        )

    side = {}
    for c in (0, 1):
        xs = [where[k][0] for k, v in label.items() if v == c and k in where]
        side[c] = np.mean(xs) if xs else 0.0
    left = min(side, key=side.get)
    out = {}
    for k, v in label.items():
        if v in (0, 1):
            out[k] = "left" if v == left else "right"
        elif k in where and area(k) and not official(k):
            out[k] = "keeper-left" if where[k][0] < 0 else "keeper-right"
        else:
            out[k] = "official"
    return out, left
