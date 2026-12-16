"""MotionBERT: a whole sequence of 2D keypoints lifted to 3D at once.

The pose model used so far (RTMW3D) guesses each frame's depth on its own. A
temporal lifter sees a person's 2D keypoints over up to 243 frames and returns
3D joints for all of them together, so limbs and depth stay consistent in time.
Weights come from the authors' Hugging Face page (walterzhu/MotionBERT, code
under Apache-2.0); the network code is their `lib/model`, cloned into
`.runtime/motionbert` and not changed.

Our 2D keypoints are COCO-17. They are converted to the 17 Human3.6M joints the
network was trained on, centred on the pelvis and scaled by the person's
(smoothed) height in the picture, so camera pans and zooms do not enter. The
output, a pose relative to the pelvis in a camera-like frame looking at the
person, is turned into the pitch's axes with the calibrated camera and scaled
to the person's height in metres.
"""

import sys
from pathlib import Path

import numpy as np

HOME = Path(".runtime/motionbert")
KINDS = {
    "lite": ("FT_MB_lite_MB_ft_h36m_global_lite", {"dim_feat": 256, "mlp_ratio": 4}),
    "full": ("FT_MB_release_MB_ft_h36m", {"dim_feat": 512, "mlp_ratio": 2}),
}
WINDOW = 243
STANDING = 1.80  # m, height the lifted figure is scaled to
GAP = 4  # frames of missing 2D a run may bridge by interpolation
TALL = 1.4  # the person's height in the network's [-1, 1] units
# H36M joint i is COCO joint H36M_FROM[i], or a blend made in `to_h36m`.
LIMBS_H36M = ((1, 2), (2, 3), (4, 5), (5, 6), (11, 12), (12, 13), (14, 15), (15, 16))


def load(kind="full"):
    import torch

    if str(HOME.resolve()) not in sys.path:
        sys.path.insert(0, str(HOME.resolve()))
    from functools import partial

    from lib.model.DSTformer import DSTformer

    name, shape = KINDS[kind]
    model = DSTformer(
        dim_in=3,
        dim_out=3,
        dim_rep=512,
        depth=5,
        num_heads=8,
        norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
        maxlen=WINDOW,
        num_joints=17,
        **shape,
    )
    state = torch.load(
        HOME / "checkpoint" / "pose3d" / name / "best_epoch.bin",
        map_location="cpu",
        weights_only=True,
    )["model_pos"]
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    model.eval()
    torch.set_num_threads(6)
    return model


def to_h36m(coco):
    """(..., 17, C) COCO-17 -> (..., 17, C) Human3.6M order."""
    c = np.asarray(coco, float)
    pelvis = (c[..., 11, :] + c[..., 12, :]) / 2
    neck = (c[..., 5, :] + c[..., 6, :]) / 2
    ears = (c[..., 3, :] + c[..., 4, :]) / 2
    out = np.zeros_like(c)
    out[..., 0, :] = pelvis
    out[..., 1, :], out[..., 2, :], out[..., 3, :] = (
        c[..., 12, :],
        c[..., 14, :],
        c[..., 16, :],
    )
    out[..., 4, :], out[..., 5, :], out[..., 6, :] = (
        c[..., 11, :],
        c[..., 13, :],
        c[..., 15, :],
    )
    out[..., 7, :] = (pelvis + neck) / 2
    out[..., 8, :] = neck
    out[..., 9, :] = c[..., 0, :]
    out[..., 10, :] = ears + 0.5 * (ears - neck)  # top of the head, above the ears
    out[..., 11, :], out[..., 12, :], out[..., 13, :] = (
        c[..., 5, :],
        c[..., 7, :],
        c[..., 9, :],
    )
    out[..., 14, :], out[..., 15, :], out[..., 16, :] = (
        c[..., 6, :],
        c[..., 8, :],
        c[..., 10, :],
    )
    return out


def to_coco(h36m):
    """(..., 17, 3) Human3.6M -> COCO-17 as the renderer reads it (eyes and ears
    are put at the nose and the head top, which only the head ball uses)."""
    h = np.asarray(h36m, float)
    out = np.zeros_like(h)
    out[..., 0, :] = h[..., 9, :]
    out[..., 1, :] = out[..., 2, :] = h[..., 9, :]
    out[..., 3, :] = out[..., 4, :] = (h[..., 10, :] + h[..., 9, :]) / 2
    out[..., 5, :], out[..., 7, :], out[..., 9, :] = (
        h[..., 11, :],
        h[..., 12, :],
        h[..., 13, :],
    )
    out[..., 6, :], out[..., 8, :], out[..., 10, :] = (
        h[..., 14, :],
        h[..., 15, :],
        h[..., 16, :],
    )
    out[..., 11, :], out[..., 13, :], out[..., 15, :] = (
        h[..., 4, :],
        h[..., 5, :],
        h[..., 6, :],
    )
    out[..., 12, :], out[..., 14, :], out[..., 16, :] = (
        h[..., 1, :],
        h[..., 2, :],
        h[..., 3, :],
    )
    return out


def normalise(uv, conf, heights):
    """Pelvis-centred 2D in network units, with confidence as the third channel."""
    from scipy.ndimage import median_filter

    h = median_filter(np.asarray(heights, float), size=25, mode="nearest")
    x = to_h36m(np.concatenate([uv, conf[..., None]], axis=-1))
    x[..., :2] -= x[:, :1, :2]
    x[..., :2] *= (TALL / h)[:, None, None]
    return x.astype(np.float32)


def run(model, x):
    """(T, 17, 3) network input -> (T, 17, 3), in overlapping windows, with the
    left-right flip averaged in as the authors do."""
    import torch

    T = len(x)
    out = np.zeros((T, 17, 3))
    weight = np.zeros(T)
    starts = list(range(0, max(T - WINDOW, 0) + 1, WINDOW // 2))
    if starts[-1] + WINDOW < T:
        starts.append(T - WINDOW)
    flip_joints = [0, 4, 5, 6, 1, 2, 3, 7, 8, 9, 10, 14, 15, 16, 11, 12, 13]
    with torch.no_grad():
        for s in starts:
            chunk = torch.from_numpy(x[s : s + WINDOW])[None]
            flipped = chunk.clone()
            flipped[..., 0] *= -1
            flipped = flipped[:, :, flip_joints]
            a = model(chunk)[0].numpy()
            b = model(flipped)[0].numpy()[:, flip_joints]
            b[..., 0] *= -1
            n = len(a)
            # Middle frames of a window see the most context: weigh them up.
            w = np.hanning(n + 2)[1:-1] if n > 8 else np.ones(n)
            out[s : s + n] += ((a + b) / 2) * w[:, None, None]
            weight[s : s + n] += w
    out /= np.maximum(weight, 1e-9)[:, None, None]
    return out - out[:, :1]  # relative to the pelvis


def runs(times):
    out, cur = [], [0]
    for i in range(1, len(times)):
        if times[i] - times[i - 1] <= GAP + 1:
            cur.append(i)
        else:
            out.append(cur)
            cur = [i]
    out.append(cur)
    return out


def view_frame(camera, uv):
    """Rotation from a frame looking straight at pixel uv to the camera frame."""
    K, _, _ = camera
    d = np.linalg.solve(K, [uv[0], uv[1], 1.0])
    z = d / np.linalg.norm(d)
    x = np.cross([0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


def lift(model, times, uv, conf, heights, cameras, height_m):
    """World joints (COCO-17, pelvis at the origin, metres) for one track.

    times: frame indices with 2D; uv (n, 17, 2) px; conf (n, 17); heights (n,)
    box heights in px; cameras: per frame index (K, R, t) or None; height_m:
    the person's standing height in metres used for scale.
    """
    times = np.asarray(times)
    out = {}
    for group in runs(times):
        t = times[group]
        full = np.arange(t[0], t[-1] + 1)
        # Fill the short holes by straight-line interpolation in the picture.
        U = np.stack(
            [
                np.interp(full, t, uv[group][:, j, c])
                for j in range(17)
                for c in range(2)
            ],
            axis=1,
        ).reshape(-1, 17, 2)
        C = np.stack([np.interp(full, t, conf[group][:, j]) for j in range(17)], axis=1)
        C[~np.isin(full, t)] *= 0.3
        Hh = np.interp(full, t, heights[group])
        x = normalise(U, C, Hh)
        y = run(model, x)
        seen = set(t.tolist())
        for k, f in enumerate(full):
            if f not in seen or cameras[f] is None:
                continue
            _, R, _ = cameras[f]
            V = view_frame(cameras[f], to_h36m(U[k])[0])
            world = (y[k] @ V.T) @ R  # view frame -> camera -> world, as row vectors
            out[int(f)] = world
    if not out:
        return {}
    # Metric scale: the median head-to-ankle height of the lifted figure.
    tall = np.median([np.linalg.norm(w[10] - (w[3] + w[6]) / 2) for w in out.values()])
    s = (height_m - 0.08) / max(tall, 1e-9)  # head top to ankle joint
    return {f: to_coco(w * s) for f, w in out.items()}


def chest(joints):
    """Heading (degrees) of the chest of COCO-17 world joints: across the torso
    from right to left, crossed with its long axis, as the renderer derives it."""
    j = np.asarray(joints)
    lateral = (j[5] - j[6] + j[11] - j[12]) / 2
    up = (j[5] + j[6] - j[11] - j[12]) / 2
    n = np.cross(lateral, up)
    return float(np.degrees(np.arctan2(n[1], n[0])) % 360)
