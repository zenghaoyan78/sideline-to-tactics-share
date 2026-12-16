"""Display-only continuity for the near players' skeletons.

The pose model sees every frame on its own, so the drawn figure's arms and legs
tremble and its limbs change length from frame to frame. Here, along each track:

1. Each figure is taken into its own body frame: origin at the foot point, x
   along the heading the display draws. Turning and running are then not
   smoothed away; only the limbs' movement relative to the body is.
2. Joints are averaged over neighbouring frames with a Gaussian in time,
   weighted by the pose model's confidence in each joint. How wide the Gaussian
   is comes from leave-one-out prediction, with no labels involved: how well
   each frame's own joints are predicted from its neighbours alone. The widest
   Gaussian within 3% of the best prediction is taken (smoother at no real
   cost). Since nothing labelled is used, each clip chooses its own.
3. Every bone is set to its median length along the track, from the pelvis out,
   keeping each bone's direction.
4. The lower ankle is put at ankle height above the ground. The pose model's
   ankle is the joint, not the sole, and pinning it to the ground had sunk
   every figure by a tenth of its height against the picture.

    python experiments/pose_smooth.py fit       # width by leave-one-out, per clip
"""

import json
from pathlib import Path

import numpy as np

OUT = Path(".runtime/pose-smooth")
RUN_GAP = 2  # frames a run may skip and still be one run
WIDTHS = (0.0, 0.6, 0.8, 1.0, 1.3, 1.7, 2.2, 3.0)  # Gaussian sigma in frames
# Kinematic tree from the pelvis outwards (COCO-17 joint indices). The pelvis
# centre and the shoulder centre are virtual joints -1 and -2.
TREE = (
    (-1, 11),
    (-1, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (-1, -2),
    (-2, 5),
    (-2, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (-2, 0),
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
)
ANKLE = 0.08  # m, height of the ankle joint of a standing person
WITHIN = 1.03  # leave-one-out error allowed above the best, for a smoother figure
LIMBS = ((5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16))


def rotation(yaw):
    a = np.radians(yaw)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def front(local):
    """Heading of the torso's front in degrees, as the renderer derives it."""
    lateral = (local[5] - local[6] + local[11] - local[12]) / 2
    up = (local[5] + local[6] - local[11] - local[12]) / 2
    n = np.cross(lateral, up)
    return float(np.degrees(np.arctan2(n[1], n[0])))


def to_body(joints, foot, yaw):
    """World joints -> body frame (x forward along the heading, z up)."""
    return (np.asarray(joints) - [foot[0], foot[1], 0.0]) @ rotation(yaw)


def to_world(local, foot, yaw):
    return np.asarray(local) @ rotation(yaw).T + [foot[0], foot[1], 0.0]


def runs(times):
    """Index groups of frames no more than RUN_GAP apart."""
    out, cur = [], [0]
    for i in range(1, len(times)):
        if times[i] - times[i - 1] <= RUN_GAP + 1:
            cur.append(i)
        else:
            out.append(cur)
            cur = [i]
    out.append(cur)
    return out


def gaussian(times, local, weight, sigma, leave_out=False):
    """Weighted Gaussian average in time; `leave_out` drops each frame's own sample."""
    t = np.asarray(times, float)
    out = local.copy()
    if sigma <= 0:
        return out
    for group in runs(times):
        g = np.array(group)
        tg = t[g]
        k = np.exp(-0.5 * ((tg[:, None] - tg[None, :]) / sigma) ** 2)
        k[np.abs(tg[:, None] - tg[None, :]) > 3 * sigma] = 0
        if leave_out:
            np.fill_diagonal(k, 0)
        w = k[:, :, None] * weight[g][None, :, :]  # (n, n, joints)
        total = w.sum(axis=1)
        mix = np.einsum("abj,bjc->ajc", w, local[g])
        ok = total > 1e-9
        out[g] = np.where(
            ok[..., None], mix / np.maximum(total, 1e-9)[..., None], local[g]
        )
    return out


def leave_one_out(times, local, weight, sigma):
    """Weighted mean squared error of predicting each frame from its neighbours."""
    if sigma <= 0:
        # No smoothing predicts a frame by its nearest neighbour in the run.
        pred = local.copy()
        for group in runs(times):
            for a, i in enumerate(group):
                j = group[a - 1] if a else (group[1] if len(group) > 1 else None)
                pred[i] = local[j] if j is not None else np.nan
    else:
        pred = gaussian(times, local, weight, sigma, leave_out=True)
    err = ((pred - local) ** 2).sum(axis=2)
    ok = np.isfinite(err)
    # Only frames that have neighbours count, so every width is scored on the same ones.
    single = np.zeros(len(times), bool)
    for group in runs(times):
        if len(group) == 1:
            single[group[0]] = True
    ok &= ~single[:, None]
    return float((err[ok] * weight[ok]).sum()), float(weight[ok].sum())


def virtual(local):
    pelvis = local[[11, 12]].mean(axis=0)
    chest = local[[5, 6]].mean(axis=0)
    return pelvis, chest


def fixed_bones(local, lengths):
    """Each bone to its track length, from the pelvis out, directions kept."""
    out = local.copy()
    pelvis, chest = virtual(local)
    new = {-1: pelvis, -2: None}
    old = {-1: pelvis, -2: chest}
    for (a, b), length in zip(TREE, lengths, strict=True):
        start_old = old[a] if a < 0 else local[a]
        end_old = chest if b == -2 else local[b]
        d = end_old - start_old
        n = np.linalg.norm(d)
        d = d / n if n > 1e-9 else np.array([0, 0, 1.0])
        start_new = new[a] if a < 0 else out[a]
        end_new = start_new + d * length
        if b == -2:
            new[-2] = end_new
        else:
            out[b] = end_new
    return out


def bone_lengths(local):
    pelvis, chest = virtual(local)

    def point(i):
        return pelvis if i == -1 else chest if i == -2 else local[i]

    return np.array([np.linalg.norm(point(b) - point(a)) for a, b in TREE])


def settle(times, joints, feet, yaws, conf, sigma):
    """Smoothed display joints for one track's skeleton frames.

    times: frame indices; joints: (n, 17, 3) world; feet: (n, 2); yaws: (n,)
    degrees drawn; conf: (n, 17) joint confidences in [0, 1].
    """
    local = np.array(
        [to_body(j, f, y) for j, f, y in zip(joints, feet, yaws, strict=True)]
    )
    weight = np.clip(np.asarray(conf, float), 0.05, 1.0)
    smooth = gaussian(times, local, weight, sigma)
    lengths = np.median([bone_lengths(x) for x in local], axis=0)
    out = []
    for x, f, y in zip(smooth, feet, yaws, strict=True):
        x = fixed_bones(x, lengths)
        # Averaging moves the shoulder and hip lines a little; turn the whole
        # figure about its foot so its chest faces the drawn heading again.
        x = x @ rotation(-front(x)).T
        # Lowest ankle at ankle height, the feet centred on the foot point.
        x[:, :2] -= x[[15, 16], :2].mean(axis=0)
        x[:, 2] -= x[[15, 16], 2].min() - ANKLE
        out.append(to_world(x, f, y))
    return np.array(out)


def choose(tracks):
    """The width with the least leave-one-out error over all tracks of a clip."""
    table = {}
    for sigma in WIDTHS:
        err = total = 0.0
        for times, joints, feet, yaws, conf in tracks:
            local = np.array(
                [to_body(j, f, y) for j, f, y in zip(joints, feet, yaws, strict=True)]
            )
            e, w = leave_one_out(
                times, local, np.clip(np.asarray(conf, float), 0.05, 1.0), sigma
            )
            err += e
            total += w
        table[sigma] = float(np.sqrt(err / max(total, 1e-9)))
    return min(table, key=table.get), table


def width(tracks):
    """The widest Gaussian within WITHIN of the best leave-one-out prediction."""
    best, table = choose(tracks)
    return max(k for k, v in table.items() if v <= WITHIN * table[best]), table


def jitter(times, joints, fps):
    """Per joint second differences in the body frame, m/s^2, consecutive frames only."""
    out = []
    for i in range(1, len(times) - 1):
        if times[i] - times[i - 1] == 1 and times[i + 1] - times[i] == 1:
            out.append(
                np.linalg.norm(joints[i + 1] - 2 * joints[i] + joints[i - 1], axis=1)
                * fps**2
            )
    return np.array(out).reshape(-1, 17)


def limb_spread(joints):
    """Coefficient of variation of each limb's length along the track."""
    L = np.array([[np.linalg.norm(j[b] - j[a]) for a, b in LIMBS] for j in joints])
    return L.std(axis=0) / np.maximum(L.mean(axis=0), 1e-9)


DEV = "SNGS-023-full"


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit",))
    parser.parse_args()
    for file in sorted(OUT.glob("*-tracks.json")):
        data = json.loads(file.read_text())
        tracks = [
            (
                np.array(t["times"]),
                np.array(t["joints"]),
                np.array(t["feet"]),
                np.array(t["yaws"]),
                np.array(t["conf"]),
            )
            for t in data
        ]
        best, table = choose(tracks)
        wide = max(k for k, v in table.items() if v <= WITHIN * table[best])
        print(
            file.stem,
            "best",
            best,
            "chosen",
            wide,
            {k: round(v, 4) for k, v in table.items()},
        )
        if file.stem == f"{DEV}-tracks":
            (OUT / "method.json").write_text(
                json.dumps(
                    {"sigma": wide, "best": best, "leave_one_out": table, "on": DEV},
                    indent=1,
                )
            )
