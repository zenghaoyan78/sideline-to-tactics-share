"""Per-frame inference for one clip on CPU, Apple GPU or CUDA. Only RGB is read.

`features` finds people and the ball (fine-tuned football detector) and the pitch
landmarks; `infer` gates the single-frame calibration and runs the pose model on
every person box. Both cache one JSON per frame. With `--device cuda` this is what
the Kaggle notebook built by `clip_kaggle.py` runs.

Speed/quality switches, all off by default:
  --every N   pitch landmarks on every Nth frame only; the frames between take
              their calibration from the neighbours along the background flow
  --pose off  positions only, no pose model
The pose model runs on CUDA, else on Apple's CoreML runtime where there is one
(same output as the CPU, about four times faster), else on the CPU.
"""

import argparse
import copy
import hashlib
import json
import platform
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import football_detector
import numpy as np
import onnxruntime as ort
import requests
import scipy
import torch
import torchvision
import yaml
from chalk_features import THRESHOLDS
from demo_inputs import BLIND, GSR, LONG, ROOT, frames, gsr
from frame_inference import POSE, pose_probe
from m1_final import solve
from match_local import CACHE, REPO
from match_pose import candidate, plane_camera
from PIL import Image
from scene_snapshot import pitch_footprint
from specialist_kaggle import REVISION
from torchvision.transforms import Resize
from torchvision.transforms.functional import to_tensor

RELEASE = "https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/"
DETECTOR = "yolo-gsr.onnx"  # produced by detector_job.py
POSE_PROVIDERS = {
    "cpu": "CPUExecutionProvider",
    "coreml": "CoreMLExecutionProvider",
    "cuda": "CUDAExecutionProvider",
}
# CoreML's default NeuralNetwork format runs this model in half precision and
# moves most keypoints; as an ML Program it returns the CPU's output.
PROVIDER_OPTIONS = {"coreml": {"ModelFormat": "MLProgram"}}
PLAYER_KEYS = (
    "id",
    "foot_xyz_m",
    "level",
    "yaw_deg",
    "knees_deg",
    "joints_world_m",
    "detail_weight",
)


def fetch(url, path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        tmp = path.with_suffix(".part")
        with tmp.open("wb") as out:
            for chunk in response.iter_content(2**20):
                out.write(chunk)
        tmp.replace(path)


def setup():
    """Pinned PnLCalib source and the three model files, wherever they are missing."""
    if not REPO.exists():
        REPO.parent.mkdir(parents=True, exist_ok=True)
        git = ["git", "clone", "--quiet", "https://github.com/mguti97/PnLCalib.git"]
        subprocess.run([*git, str(REPO)], check=True)
        subprocess.run(
            ["git", "-C", str(REPO), "checkout", "--quiet", REVISION], check=True
        )
    for name in ("SV_kp", "SV_lines"):
        fetch(RELEASE + name, CACHE / name)
    fetch(POSE, CACHE / POSE.rsplit("/", 1)[-1])


def detector_weights():
    """The fine-tuned detector: the local job output, or the Kaggle input it was attached as."""
    found = [football_detector.WEIGHTS, *Path("/kaggle/input").rglob(DETECTOR)]
    for path in found:
        if path.exists():
            return path
    raise FileNotFoundError(f"{DETECTOR}: run detector_job.py or attach its output")


def default_pose(device):
    """The fastest pose runtime that returns the CPU's output on this machine."""
    if device == "cuda":
        return "cuda"
    return (
        "coreml"
        if "CoreMLExecutionProvider" in ort.get_available_providers()
        else "cpu"
    )


def calibrated(index, count, every):
    """Whether frame `index` of `count` runs the pitch networks at this interval."""
    return every <= 1 or index % every == 0 or index == count - 1


def write(path, text):
    with NamedTemporaryFile(
        mode="w", dir=path.parent, suffix=".part", delete=False
    ) as temporary:
        temporary.write(text)
    Path(temporary.name).replace(path)


def chosen(name, only):
    return {
        key: path
        for key, path in frames(name).items()
        if only is None or int(path.stem) in only
    }


def features(name, device, dest, only=None, every=1):
    """Person and ball boxes, and PnLCalib landmarks on the calibrated frames."""
    todo = chosen(name, only)
    if all(
        (dest / "features" / (k.replace("/", "-") + ".json")).exists() for k in todo
    ):
        return  # Nothing to do: do not load the networks.
    sys.path.insert(0, str(REPO.resolve()))
    from model.cls_hrnet import get_cls_net
    from model.cls_hrnet_l import get_cls_net as get_line_net
    from utils.utils_heatmap import (
        complete_keypoints,
        coords_to_dict,
        get_keypoints_from_heatmap_batch_maxpool,
        get_keypoints_from_heatmap_batch_maxpool_l,
    )

    def load(factory, cfg, weight):
        net = factory(yaml.safe_load((REPO / "config" / cfg).read_text()))
        net.load_state_dict(
            torch.load(CACHE / weight, weights_only=True, map_location="cpu")
        )
        return net.to(device).eval()

    torch.set_num_threads(5)
    kp = load(get_cls_net, "hrnetv2_w48.yaml", "SV_kp")
    ln = load(get_line_net, "hrnetv2_w48_l.yaml", "SV_lines")
    det = football_detector.load(
        detector_weights(), POSE_PROVIDERS["cuda" if device == "cuda" else "cpu"]
    )
    resize = Resize((540, 960))
    (dest / "features").mkdir(exist_ok=True, parents=True)
    order = list(frames(name))
    with torch.inference_mode():
        for key, path in chosen(name, only).items():
            out = dest / "features" / (key.replace("/", "-") + ".json")
            if out.exists():
                continue
            photo = Image.open(path).convert("RGB")
            found = football_detector.detect(det, np.asarray(photo))
            variants = None
            if calibrated(order.index(key), len(order), every):
                tensor = resize(to_tensor(photo).to(device)[None])
                pts = coords_to_dict(
                    get_keypoints_from_heatmap_batch_maxpool(kp(tensor)[:, :-1]),
                    threshold=0.3434,
                )[0]
                peaks = get_keypoints_from_heatmap_batch_maxpool_l(ln(tensor)[:, :-1])
                variants = {}
                for threshold in THRESHOLDS:
                    lines = coords_to_dict(peaks, threshold=threshold)[0]
                    points, norm_lines = complete_keypoints(
                        copy.deepcopy(pts), lines, w=960, h=540, normalize=True
                    )
                    variants[str(threshold)] = {
                        "size": photo.size,
                        "points": points,
                        "lines": norm_lines,
                        "direct_points": sorted(pts),
                    }
            write(
                out,
                json.dumps(
                    {**found, "variants": variants},
                    default=lambda x: x.item(),
                    allow_nan=False,
                ),
            )
            print("features", key, len(found["boxes"]), flush=True)


def pack(result):
    return {
        "xy_px": np.round(result["xy_px"][:17], 2).tolist(),
        "relative_z": np.round(result["relative_z"][:17], 5).tolist(),
        "peak": np.round([v[:17] for v in result["axis_peak_scores"]], 4).tolist(),
    }


def infer(name, device, dest, only=None, pose="cpu"):
    """Gated calibration, and the pose model on every person box.

    `poses` lines up with `boxes` and holds what the pose model saw, so headings
    and figures can be rebuilt later without the model. `players` is the
    per-frame fusion with this frame's own calibration, as before.
    """
    if all(
        (dest / "raw" / (p.stem + ".json")).exists()
        for p in chosen(name, only).values()
    ):
        return
    model = None
    if pose != "off":
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 3
        opt.inter_op_num_threads = 1
        opt.log_severity_level = 3
        provider = POSE_PROVIDERS[pose]
        model = ort.InferenceSession(
            str(CACHE / POSE.rsplit("/", 1)[-1]),
            opt,
            providers=[(provider, PROVIDER_OPTIONS.get(pose, {}))],
        )
        if model.get_providers()[0] != provider:
            raise RuntimeError(f"Requested {provider} but got {model.get_providers()}")
    (dest / "raw").mkdir(exist_ok=True, parents=True)
    for key, path in chosen(name, only).items():
        out = dest / "raw" / (path.stem + ".json")
        if out.exists():
            continue
        f = json.loads(
            (dest / "features" / (key.replace("/", "-") + ".json")).read_bytes()
        )
        img = cv2.imread(str(path))
        if f["variants"] is None:
            H, native, mode = None, None, "skipped"
            reason = "No calibration of its own at this interval"
        else:
            H, native, mode, reason = solve(img, f)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        matrix = np.asarray(H) if H is not None else None
        camera = plane_camera(native, matrix, mode)
        poses = [
            pack(pose_probe(model, rgb, box)) if model else None for box in f["boxes"]
        ]
        people = []
        for j, box in enumerate(f["boxes"]):
            if H is None:
                break
            row = candidate(j, box, {"xy_px": []}, matrix, None)
            if not row["on_pitch"]:
                continue
            if camera is not None and model:
                row = candidate(j, box, poses[j], matrix, camera)
            people.append({k: row[k] for k in PLAYER_KEYS})
        record = {
            "mode": mode,
            "reason": reason,
            "boxes": f["boxes"],
            "scores": f["scores"],
            "classes": f["classes"],
            "balls": f["balls"],
            "H": H,
            "K": None if native is None else np.asarray(native["K"]).tolist(),
            "poses": poses,
            "players": people,
            "visible": pitch_footprint(H, img.shape[1], img.shape[0])
            if H is not None
            else None,
        }
        write(out, json.dumps(record, allow_nan=False, separators=(",", ":")))
        print("raw", path.stem, mode, len(people), flush=True)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(
    name, device, dest=None, only=None, pack=None, revision=None, every=1, pose=None
):
    dest = Path(dest) if dest else ROOT / name
    pose = pose or default_pose(device)
    clock = {"start": time.time()}
    setup()
    clock["setup"] = time.time()
    # A fresh machine has no input.json yet, and frames() reads it.
    listed = (ROOT / name / "input.json").exists()
    fetchable = name in LONG or name in GSR or name in BLIND
    if fetchable and not (listed and all(p.exists() for p in frames(name).values())):
        gsr([name])
    clock["rgb"] = time.time()
    spent = {"features": 0.0, "raw": 0.0}
    first = [int(next(iter(chosen(name, only).values())).stem)]
    # One frame end to end before the rest, so a new machine fails early.
    for part in (first, only):
        began = time.time()
        features(name, device, dest, part, every)
        spent["features"] += time.time() - began
        began = time.time()
        infer(name, device, dest, part, pose)
        spent["raw"] += time.time() - began
    files = [CACHE / "SV_kp", CACHE / "SV_lines", CACHE / POSE.rsplit("/", 1)[-1]]
    files.append(detector_weights())
    record = {
        "name": name,
        "frames": len(chosen(name, only)),
        "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "pose": pose,
        "every": every,
        "cpu": platform.processor() or platform.machine(),
        "code_revision": revision,
        "pnlcalib_revision": REVISION,
        "seconds": {
            "setup": round(clock["setup"] - clock["start"], 1),
            "rgb": round(clock["rgb"] - clock["setup"], 1),
            **{k: round(v, 1) for k, v in spent.items()},
        },
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "onnxruntime": ort.__version__,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "sha256": {p.name: sha(p) for p in files},
    }
    write(dest / "run.json", json.dumps(record, indent=1))
    print(name, json.dumps(record["seconds"]), record["device"], flush=True)
    if pack:
        with zipfile.ZipFile(
            Path(pack) / f"{name}.zip", "w", zipfile.ZIP_DEFLATED
        ) as archive:
            archive.write(dest / "run.json", "run.json")
            for folder in ("features", "raw"):
                for path in sorted((dest / folder).glob("*.json")):
                    archive.write(path, f"{folder}/{path.name}")
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("name")
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    p.add_argument("--pose", choices=("cpu", "coreml", "cuda", "off"))
    p.add_argument("--every", type=int, default=1, help="calibration interval, frames")
    p.add_argument("--dest", type=Path, help="write features/ and raw/ here instead")
    p.add_argument("--only", type=int, nargs="+", help="frame numbers to process")
    p.add_argument("--pack", type=Path, help="folder for <name>.zip of the outputs")
    args = p.parse_args()
    run(
        args.name,
        args.device,
        args.dest,
        args.only,
        args.pack,
        every=args.every,
        pose=args.pose,
    )
