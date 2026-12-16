"""Run the fixed match models on local RGB when the batch GPU is queuing."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from frame_inference import POSE, fasterrcnn_resnet50_fpn_v2, load_onnx, pose_probe
from match_pose_job import CLIP, ROOT, SEQUENCE
from PIL import Image
from torchvision.transforms import Resize
from torchvision.transforms.functional import to_tensor

CACHE = ROOT / "weights"
DEV = Path(".runtime/gsr")
REPO = Path(".runtime/specialist/PnLCalib")


def write(name, records):
    folder = ROOT / "cpu"
    folder.mkdir(exist_ok=True)
    (folder / (name + ".json")).write_text(
        json.dumps(records, default=lambda v: v.item(), allow_nan=False)
    )


def photo(key):
    path = DEV / key
    return Image.open(path if path.exists() else ROOT / "rgb" / key).convert("RGB")


def slim_pose(model, rgb, box):
    p = pose_probe(model, rgb, box)
    return {
        "xy_px": p["xy_px"][:17],
        "relative_z": p["relative_z"][:17],
        "peak": [r[:17] for r in p["axis_peak_scores"]],
    }


def pose_frames(sequence):
    frozen = json.loads(Path(".runtime/kaggle-v2/predictions.json").read_text())
    torch.hub.set_dir(str(CACHE))
    detector = fasterrcnn_resnet50_fpn_v2(weights="DEFAULT").eval()
    model = load_onnx(POSE, CACHE, "cpu")
    records = {}
    for key in sorted(set(sequence) | set(frozen)):
        image = photo(key)
        rgb = np.asarray(image)
        if key in frozen:
            boxes = frozen[key]["boxes"]
        else:
            det = detector([to_tensor(image)])[0]
            keep = (det["labels"] == 1) & (det["scores"] >= 0.5)
            boxes = det["boxes"][keep].tolist()
        records[key] = {
            "boxes": boxes,
            "poses": [slim_pose(model, rgb, b) for b in boxes],
        }
        print(key, len(boxes), flush=True)
    write("poses", records)


def landmarks(sequence):
    sys.path.insert(0, str(REPO.resolve()))
    from model.cls_hrnet import get_cls_net
    from model.cls_hrnet_l import get_cls_net as get_line_net
    from utils.utils_heatmap import (
        complete_keypoints,
        coords_to_dict,
        get_keypoints_from_heatmap_batch_maxpool,
        get_keypoints_from_heatmap_batch_maxpool_l,
    )

    def network(factory, name, cfg):
        model = factory(yaml.safe_load((REPO / "config" / cfg).read_text()))
        model.load_state_dict(
            torch.load(CACHE / name, map_location="cpu", weights_only=True)
        )
        return model.eval()

    kp = network(get_cls_net, "SV_kp", "hrnetv2_w48.yaml")
    line_net = network(get_line_net, "SV_lines", "hrnetv2_w48_l.yaml")
    resize = Resize((540, 960))
    records = {}
    for key in sequence:
        image = photo(key)
        tensor = resize(to_tensor(image).unsqueeze(0))
        points = coords_to_dict(
            get_keypoints_from_heatmap_batch_maxpool(kp(tensor)[:, :-1]),
            threshold=0.3434,
        )[0]
        lines = coords_to_dict(
            get_keypoints_from_heatmap_batch_maxpool_l(line_net(tensor)[:, :-1]),
            threshold=0.7867,
        )[0]
        direct = sorted(points)
        points, lines = complete_keypoints(points, lines, w=960, h=540, normalize=True)
        records[key] = {
            "size": image.size,
            "points": points,
            "lines": lines,
            "direct_points": direct,
        }
        print(key, flush=True)
    write("sequence-landmarks", records)


def missed():
    from calibration_audit import read_annotations
    from dev_report import match_boxes

    frozen = json.loads(Path(".runtime/kaggle-v2/predictions.json").read_text())
    model = load_onnx(POSE, CACHE, "cpu")
    records = {}
    for key, (people, _) in read_annotations().items():
        matches = match_boxes(people, frozen[key]["boxes"])
        rgb = np.array(photo(key))
        records[key] = {
            str(p["id"]): dict(box=p["box"], **slim_pose(model, rgb, p["box"]))
            for i, p in enumerate(people)
            if i not in matches
        }
    write("missed", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("landmarks", "poses", "missed"))
    stage = parser.parse_args().stage
    sequence = [f"{CLIP}/{n:06d}.jpg" for n in SEQUENCE]
    torch.set_num_threads(4)
    with torch.inference_mode():
        if stage == "landmarks":
            landmarks(sequence)
        elif stage == "poses":
            pose_frames(sequence)
        else:
            missed()
