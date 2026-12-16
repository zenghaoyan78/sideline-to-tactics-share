"""Measure the value of visually reviewed pitch-line identities on four game 5 frames."""

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from calibration_audit import line_residuals, percentile
from dev_report import LINES, project, vertices
from PIL import Image, ImageDraw
from scipy.optimize import least_squares

HERE = Path(__file__).parent
FROZEN = Path(".runtime/holdout")
CLIP = "SNGS-096"
NAMES = {
    i: name
    for i, name in enumerate(
        [
            "Big rect. left bottom",
            "Big rect. left main",
            "Big rect. left top",
            "Big rect. right bottom",
            "Big rect. right main",
            "Big rect. right top",
            None,
            None,
            None,
            None,
            None,
            None,
            "Middle line",
            "Side line bottom",
            "Side line left",
            "Side line right",
            "Side line top",
            "Small rect. left bottom",
            "Small rect. left main",
            "Small rect. left top",
            "Small rect. right bottom",
            "Small rect. right main",
            "Small rect. right top",
        ],
        1,
    )
    if name
}
ARMS = ["native", "automatic", "all-lines", "approved", "reviewed"]


def read(path):
    return json.loads(path.read_bytes())


def fit_lines(segments):
    # Point incidences on *named* world lines; visible endpoints need not be field corners.
    # Normalize image and world coordinates for a homogeneous, rank-checked DLT.
    if len(segments) < 4:
        return None
    T = np.array([[1 / 480, 0, -1], [0, 1 / 480, -270 / 480], [0, 0, 1.0]])
    W = np.diag([1 / 52.5, 1 / 34, 1.0])
    rows = []
    offsets = [set(), set()]
    pairs = []
    for idx, pixels in segments.items():
        field = vertices()[list(LINES[NAMES[idx]])]
        seg = np.asarray(pixels, dtype=float)
        if (
            seg.shape != (2, 2)
            or not np.isfinite(seg).all()
            or np.linalg.norm(seg[1] - seg[0]) < 12
        ):
            continue
        fixed_axis = int(np.argmin(abs(field[1] - field[0])))
        offsets[fixed_axis].add(float(field[0, fixed_axis]))
        ends = np.c_[field, np.ones(2)] @ W.T
        world_line = np.cross(*ends)
        world_line /= np.linalg.norm(world_line[:2])
        image_points = np.c_[seg, np.ones(2)] @ T.T
        rows.extend(np.outer(world_line, point).ravel() for point in image_points)
        pairs.append((ends, seg))
    A = np.asarray(rows)
    if min(map(len, offsets)) < 2 or len(A) < 8 or np.linalg.matrix_rank(A) < 8:
        return None
    _, singular, Vt = np.linalg.svd(A, full_matrices=True)
    if singular[7] < 1e-6 * singular[0]:
        return None
    inverse = Vt[-1].reshape(3, 3)
    if np.linalg.cond(inverse) > 1e7:
        return None
    H = np.linalg.inv(inverse)
    if abs(H[2, 2]) < 1e-8:
        return None

    invT = np.linalg.inv(T)

    def residual(params):
        M = np.r_[params, 1].reshape(3, 3)
        values = []
        for ends, seg in pairs:
            line = np.cross(*(ends @ M.T @ invT.T))
            values.extend(
                (seg @ line[:2] + line[2]) / max(np.linalg.norm(line[:2]), 1e-10)
            )
        return values

    result = least_squares(
        residual, (H / H[2, 2]).ravel()[:8], loss="soft_l1", f_scale=2
    )
    H = np.diag([2, 2, 1]) @ np.linalg.inv(T) @ np.r_[result.x, 1].reshape(3, 3) @ W
    return H / H[2, 2] if result.success and np.linalg.cond(H) < 1e8 else None


def candidates(frame):
    path = Path(f".runtime/chalk-retest/known/features/{CLIP}-{frame}.jpg.json")
    lines = read(path)["variants"]["0.45"]["lines"]
    return {
        int(i): [[v[f"x_{n}"] * 960, v[f"y_{n}"] * 540] for n in (1, 2)]
        for i, v in lines.items()
        if int(i) in NAMES
    }


def run(review, out):
    from holdout_score import measure_frame, player_summary, write_csv

    pred = read(FROZEN / "predictions.json")
    original = read(FROZEN / "fit/pnl-homographies.json")
    frozen = read(FROZEN / "validated/selected.json")
    data = read(FROZEN / "frames" / CLIP / "Labels-GameState.json")
    rows, individuals, panels = [], [], []
    arms = [*ARMS, "review-gate"]
    held = {arm: [] for arm in arms}
    all_lines = {arm: [] for arm in arms}
    for frame, choice in review.items():
        key = f"{CLIP}/{frame}.jpg"
        photo = FROZEN / "frames" / key
        lines = candidates(frame)
        selected = {int(n): lines[int(n)] for n in choice["keep"]}
        corrected = {**selected, **{int(n): v for n, v in choice["draw"].items()}}
        # Fit first. The annotation block below is evaluation-only.
        matrices = dict(
            zip(
                ARMS,
                [
                    original[key],
                    frozen[key],
                    fit_lines(lines),
                    fit_lines(selected),
                    fit_lines(corrected),
                ],
                strict=True,
            )
        )
        # Accept an existing mapping only when its projections pass the reviewed
        # paint test (full-resolution pixels). Player truth is used only below.
        marks = {NAMES[i]: np.asarray(seg) * 2 for i, seg in corrected.items()}
        gate = None
        for source in ("native", "reviewed"):
            candidate = matrices[source]
            if matrices["reviewed"] is not None and candidate is not None:
                distances = line_residuals(np.asarray(candidate), marks)
                if np.percentile(distances, 90) < 10:
                    gate = source
                    break
        matrices["review-gate"] = matrices[gate] if gate else None
        iid = next(
            i["image_id"] for i in data["images"] if i["file_name"] == photo.name
        )
        ann = [a for a in data["annotations"] if a["image_id"] == iid]
        labels = {
            name: np.array([[p["x"] * 1920, p["y"] * 1080] for p in pts])
            for a in ann
            for name, pts in a.get("lines", {}).items()
            if name in LINES and pts
        }
        excluded = {NAMES[i] for i in corrected}
        independent = {n: p for n, p in labels.items() if n not in excluded}
        boxes = pred[key]["boxes"]
        feet = [[(b[0] + b[2]) / 2, b[3]] for b in boxes]
        for arm, matrix in matrices.items():
            dest = out / arm
            dest.mkdir(parents=True, exist_ok=True)
            H = np.array(matrix) if matrix is not None else None
            feet_m = (
                project(np.linalg.inv(H), feet).tolist()
                if H is not None
                else [None] * len(feet)
            )
            obs = {
                "source": arm,
                "reason": "accepted" if H is not None else "no mapping",
                "boxes": boxes,
                "foot_xy_m": feet_m,
            }
            _row, players, errors = measure_frame(
                key, ann, photo, obs, H, "5", report_dir=dest
            )
            other = line_residuals(H, independent) if H is not None else []
            held[arm].extend(other)
            all_lines[arm].extend(errors)
            rows.append(
                dict(
                    frame=frame,
                    arm=arm,
                    source=(gate or "rejected") if arm == "review-gate" else arm,
                    line_px=percentile(errors),
                    held_line_px=percentile(other),
                    held_points=len(other),
                    **player_summary(players),
                )
            )
            individuals.extend(dict(arm=arm, **p) for p in players)
        im = Image.open(photo).convert("RGB").resize((960, 540))
        draw = ImageDraw.Draw(im)
        for i, seg in corrected.items():
            a, b = [tuple(v) for v in seg]
            draw.line(
                [a, b],
                fill="#ffcf42" if str(i) in choice["draw"] else "#00efe1",
                width=2,
            )
            draw.text(
                tuple(np.mean(seg, axis=0)),
                str(i),
                fill="white",
                stroke_width=1,
                stroke_fill="black",
            )
        im.save(out / f"{frame}-approved.jpg")

        raw = io.BytesIO()
        Image.open(photo).resize((960, 540)).save(raw, format="JPEG", quality=91)
        panels.append(
            {
                "frame": frame,
                "lines": lines,
                "image": base64.b64encode(raw.getvalue()).decode(),
            }
        )
    summary = {
        a: dict(
            **player_summary([p for p in individuals if p["arm"] == a]),
            line_px=percentile(all_lines[a]),
            held_line_px=percentile(held[a]),
            held_points=len(held[a]),
        )
        for a in arms
    }
    write_csv(out / "frames.csv", rows)
    write_csv(out / "players.csv", individuals)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    (out / "review.json").write_text(json.dumps(review, indent=2))
    payload = {"panels": panels, "names": NAMES, "review": review}
    table = "".join(
        f'<tr><td>{r["frame"]}<td>{r["arm"]}<td>{fmt(r["line_px"])}<td>{fmt(r["held_line_px"])}<td>{fmt(r["median_m"])}<td>{r["within_1_5m"]}/{r["visible"]}<td><a href="{r["arm"]}/{CLIP}-{r["frame"]}-image.jpg">Lines</a> · <a href="{r["arm"]}/{CLIP}-{r["frame"]}-pitch.png">Positions</a>'
        for r in rows
    )
    template = (HERE / "game5_review.html").read_text()
    (out / "index.html").write_text(
        template.replace("REVIEW_PAYLOAD", json.dumps(payload)).replace(
            "RESULT_ROWS", table
        )
    )
    print(json.dumps(summary, indent=2))


def fmt(v):
    return "—" if v is None else f"{v:.2f}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, default=HERE / "game5_review.json")
    parser.add_argument("--out", type=Path, default=Path(".runtime/game5-review"))
    args = parser.parse_args()
    run(read(args.review), args.out)
