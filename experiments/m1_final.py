"""Production single-frame M1 and the M3 exports for the approved subset baseline."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from chalk_features import REPO
from line_refinement import assess_mapping
from match_pose import candidate, plane_camera
from specialist_fit import fit_camera
from subset_calibration import FULL, search

OUT = Path(".runtime/m1-final")


def solve(image, feature):
    if str(REPO.resolve()) not in sys.path:
        sys.path.insert(0, str(REPO.resolve()))
    from utils.utils_calib import FramebyFrameCalib

    cv2.setRNGSeed(0)
    try:
        camera = fit_camera(feature["variants"]["0.7867"], FramebyFrameCalib, True)
    except (ValueError, np.linalg.LinAlgError, cv2.error):
        camera = None
    H = camera["H"] if camera else None
    boxes = feature["boxes"]
    if assess_mapping(image, boxes, H, refine=False)["H"] is not None:
        return H, camera, "native-camera", None
    # Inside-out and collinearity scores are diagnostics only. The approved
    # pick uses original paint support, geometry, consensus and ambiguity checks.
    height, width = image.shape[:2]
    # The frozen subset scorer measures paint at 960x540 and expects full-HD
    # box coordinates. Return its solution in the input camera's pixel units.
    scale = np.array([width / 1920, height / 1080])
    work_image = (
        image if (width, height) == (1920, 1080) else cv2.resize(image, (1920, 1080))
    )
    work_boxes = (np.asarray(boxes).reshape(-1, 4) / np.tile(scale, 2)).tolist()
    variants = search(work_image, work_boxes, feature["variants"]["0.45"])
    pick = variants["picks"]["subset"]
    if pick["accepted"]:
        return (
            (
                np.diag([*scale, 1.0]) @ FULL @ variants["pool"][pick["idx"]]["H"]
            ).tolist(),
            camera,
            "subset-recovery",
            None,
        )
    return None, None, "rejected", pick["reason"]


def export():
    from scene_snapshot import gt_bundle, with_predictions

    for panel in ("regression", "independent", "extra"):
        dev = panel == "regression"
        root = Path(
            ".runtime/chalk-retest/regression" if dev else ".runtime/m1-subsets"
        )
        folder = root if dev else root / panel
        rgb = Path(".runtime/gsr") if dev else folder / "rgb"
        dest = OUT / panel
        dest.mkdir(exist_ok=True, parents=True)
        poses = (
            json.loads(Path(".runtime/m2-match/cpu/poses.json").read_text())
            if dev
            else {}
        )
        original = {} if dev else json.loads((folder / "predictions.json").read_text())
        matrices, diagnostics, people, clips = {}, {}, {}, {}
        for path in sorted((folder / "features").glob("*.jpg.json")):
            clip, name = path.name[:-5].rsplit("-", 1)
            key = f"{clip}/{name}"
            f = json.loads(path.read_text())
            H, cam, mode, reason = solve(cv2.imread(str(rgb / key)), f)
            matrices[key] = H
            diagnostics[key] = {"selected": mode, "reason": reason}
            if key in original:
                expected, status = original[key]["arms"]["subset"]
                if (H is None) != (expected is None) or (
                    H is not None
                    and (
                        status != mode
                        or not np.allclose(H, expected, rtol=1e-7, atol=1e-7)
                    )
                ):
                    raise ValueError(f"Baseline parity failed: {key}")
            matrix = np.array(H) if H is not None else None
            camera = plane_camera(cam, matrix, mode)
            rows = []
            for i, b in enumerate(f["boxes"]):
                p = poses[key]["poses"][i] if key in poses else {"xy_px": []}
                if key in poses and not np.allclose(b, poses[key]["boxes"][i]):
                    raise ValueError(key)
                row = candidate(i, b, p, matrix, camera if key in poses else None)
                if row["on_pitch"]:
                    rows.append(row)
            people[key] = rows
            clips.setdefault(clip, []).append(int(name[:6]))
        if not matrices or (not dev and matrices.keys() != original.keys()):
            raise ValueError(f"Incomplete feature panel: {panel}")
        for name, data in [
            ("selected", matrices),
            ("diagnostics", diagnostics),
            ("scenes", people),
        ]:
            (dest / (name + ".json")).write_text(json.dumps(data, allow_nan=False))
        if not dev:
            manifest = dest / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {panel: [{"clip": c, "frames": v} for c, v in clips.items()]}
                )
            )
            bundle = gt_bundle(folder / "labels", panel, manifest)
            with_predictions(bundle, dest / "scenes.json", dest / "selected.json", rgb)
            (dest / "bundle.json").write_text(json.dumps(bundle, allow_nan=False))
        print(panel, len(matrices), flush=True)


if __name__ == "__main__":
    export()
