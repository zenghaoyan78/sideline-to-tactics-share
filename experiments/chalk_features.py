"""Cache RGB detections and PnLCalib features at three fixed line thresholds."""

import argparse
import copy
import json
import sys
from pathlib import Path

import torch
import yaml
from chalk_samples import PANELS, ROOT, keys
from match_local import CACHE, REPO
from PIL import Image
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.transforms import Resize
from torchvision.transforms.functional import to_tensor

THRESHOLDS = (0.7867, 0.60, 0.45)


def paths(panel):
    if panel in PANELS:
        return {k: ROOT / "frames" / k for k in keys(panel)}
    if panel == "known":
        return {
            k: Path(".runtime/holdout/frames") / k
            for k in json.loads(Path(".runtime/holdout/predictions.json").read_text())
            if k.startswith("SNGS-096/")
        }
    return {
        k: Path(".runtime/gsr") / k
        for k in json.loads(Path(".runtime/kaggle-v2/predictions.json").read_text())
    }


def extract(batches):
    sys.path.insert(0, str(REPO.resolve()))
    from model.cls_hrnet import get_cls_net
    from model.cls_hrnet_l import get_cls_net as get_line_net
    from utils.utils_heatmap import (
        complete_keypoints,
        coords_to_dict,
        get_keypoints_from_heatmap_batch_maxpool,
        get_keypoints_from_heatmap_batch_maxpool_l,
    )

    def load(factory, cfg, name):
        net = factory(yaml.safe_load((REPO / "config" / cfg).read_text()))
        net.load_state_dict(
            torch.load(CACHE / name, weights_only=True, map_location="cpu")
        )
        return net.eval()

    torch.set_num_threads(5)
    torch.hub.set_dir(str(CACHE))
    kp, ln = (
        load(get_cls_net, "hrnetv2_w48.yaml", "SV_kp"),
        load(get_line_net, "hrnetv2_w48_l.yaml", "SV_lines"),
    )
    det = fasterrcnn_resnet50_fpn_v2(weights="DEFAULT").eval()
    previous = {}
    for name in (
        ".runtime/holdout/predictions.json",
        ".runtime/kaggle-v2/predictions.json",
    ):
        previous.update(json.loads(Path(name).read_text()))
    resize = Resize((540, 960))
    with torch.inference_mode():
        for dest, images in batches:
            dest.mkdir(exist_ok=True, parents=True)
            for k, path in images.items():
                out = dest / (k.replace("/", "-") + ".json")
                if out.exists():
                    continue
                photo = Image.open(path).convert("RGB")
                tensor = to_tensor(photo)
                if k in previous:
                    boxes = previous[k]["boxes"]
                else:
                    obs = det([tensor])[0]
                    boxes = obs["boxes"][
                        (obs["labels"] == 1) & (obs["scores"] >= 0.5)
                    ].tolist()
                tensor = resize(tensor[None])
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
                out.write_text(
                    json.dumps(
                        {"boxes": boxes, "variants": variants},
                        default=lambda x: x.item(),
                        allow_nan=False,
                    )
                )
                print(dest, k, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", nargs="+", choices=[*PANELS, "known", "regression"])
    args = p.parse_args()
    extract([(ROOT / panel / "features", paths(panel)) for panel in args.panel])


if __name__ == "__main__":
    main()
