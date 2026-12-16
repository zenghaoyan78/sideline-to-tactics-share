"""Lock a Dev revision and build an RGB-only Kaggle notebook for its preselected Holdout."""

import argparse
import hashlib
import inspect
import io
import json
import subprocess
import sys
import tarfile
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(".runtime/holdout")
REV = "0f2f72d6b3b9674dd71497fb3fac36aa853d75c7"
DATA = "3cc710eb6d53a23350a3d2863311c1c0a2e645d7"
URL = f"https://huggingface.co/datasets/SoccerNet/SN-GSR-2024/resolve/{DATA}/valid.zip"

RUN = """
import cv2, hashlib, numpy as np, torchvision
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
det_weights = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
detector = fasterrcnn_resnet50_fpn_v2(weights=det_weights).cuda().eval()
weights = [base/'SV_kp', base/'SV_lines', Path(torch.hub.get_dir())/'checkpoints'/det_weights.url.rsplit('/',1)[-1]]
def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
out = Path('/kaggle/working')
(out/'weights.json').write_text(json.dumps({'url':det_weights.url,'torch':torch.__version__,'torchvision':torchvision.__version__,
    'device':torch.cuda.get_device_name(),'sha256':{p.name:sha(p) for p in weights}},indent=2))
resize = Resize((540,960))
predictions,features = {},{}
with zipfile.ZipFile(RangeReader(url)) as archive, zipfile.ZipFile(out/'images.zip','w') as images, torch.inference_mode():
    for row in holdout:
        for frame in row['frames']:
            name = f'{frame:06d}.jpg'
            key = row['clip']+'/'+name
            jpeg = archive.read(row['clip']+'/img1/'+name)
            images.writestr(key,jpeg)
            # Match the original detector's OpenCV decoder and PnLCalib's PIL decoder.
            rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
            det = detector([torch.from_numpy(rgb).permute(2,0,1).cuda().float()/255])[0]
            keep = (det['labels']==1) & (det['scores']>=0.5)
            boxes = det['boxes'][keep].cpu().tolist()
            predictions[key] = {'boxes':boxes,'scores':det['scores'][keep].cpu().tolist(),'pose':{}}
            photo = Image.open(io.BytesIO(jpeg)).convert('RGB')
            tensor = resize(to_tensor(photo).unsqueeze(0)).cuda()
            kp = coords_to_dict(get_keypoints_from_heatmap_batch_maxpool(kp_model(tensor)[:,:-1]),threshold=0.3434)[0]
            ln = coords_to_dict(get_keypoints_from_heatmap_batch_maxpool_l(line_model(tensor)[:,:-1]),threshold=0.7867)[0]
            ids = sorted(kp)
            kp,ln = complete_keypoints(kp,ln,w=960,h=540,normalize=True)
            features[key] = {'size':photo.size,'points':kp,'lines':ln,'direct_points':ids}
            print(key,len(boxes),len(kp),len(ln),flush=True)
for name,content in [('predictions',predictions),('landmarks',features)]:
    (out/(name+'.json')).write_text(json.dumps(content,default=lambda x:x.item(),allow_nan=False))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("owner")
    args = parser.parse_args()
    frozen = ROOT / "frozen"
    frozen.mkdir(parents=True, exist_ok=True)
    locked = ROOT / "lock.json"
    if locked.exists():
        raise SystemExit(f"Existing lock at {locked}. Reuse the recorded kernel.")
    snapshot = subprocess.check_output(["git", "archive", REV, "experiments"])
    with tarfile.open(fileobj=io.BytesIO(snapshot)) as tar:
        tar.extractall(frozen, filter="data")
    sys.path.insert(0, str((frozen / "experiments").resolve()))
    from gsr_sample import RangeReader
    from specialist_kaggle import REVISION, SETUP

    split = json.loads(Path(".runtime/gsr/split.json").read_text())
    holdout = split["holdout"]
    if {r["game"] for r in holdout} & {r["game"] for r in split["dev"]}:
        raise ValueError("Holdout games overlap Dev")
    out = ROOT / "kernel"
    out.mkdir(exist_ok=True)
    cells = [
        f"revision={REVISION!r}\nurl={URL!r}\nholdout={holdout!r}\n" + SETUP,
        inspect.getsource(RangeReader),
        RUN,
    ]
    nb = {
        "nbformat": 4,
        "nbformat_minor": 4,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "outputs": [],
                "metadata": {},
                "source": cell.splitlines(True),
            }
            for cell in cells
        ],
    }
    notebook = out / "holdout.ipynb"
    notebook.write_text(json.dumps(nb))
    metadata = {
        "id": args.owner + "/rv-m1-blind-0f2f72d",
        "title": "RV M1 Blind 0f2f72d",
        "code_file": notebook.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
    }
    (out / "kernel-metadata.json").write_text(json.dumps(metadata))
    lock = {
        "locked_at_utc": datetime.now(UTC).isoformat(),
        "code_revision": REV,
        "weights": {
            "PnLCalib": {
                "source": REVISION,
                "release": "v1.0.0",
                "assets": ["SV_kp", "SV_lines"],
                "thresholds": [0.3434, 0.7867],
            },
            "detector": "torchvision FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1",
            "person_score_min": 0.5,
        },
        "gate": {
            "width_px": 960,
            "min_support": 0.50,
            "min_groups": 3,
            "min_spread": 0.024,
            "priority": ["native-camera", "chalk-refined-plane", "rejected"],
        },
        "targets": {
            "line_sample_median_px_lt": 10,
            "matched_position_median_m_lt": 1.5,
        },
        "matching": "player or goalkeeper; one-to-one IoU>=0.5",
        "near_far": "GT pitch Y in project coords; Y>=0 far",
        "source": URL,
        "holdout": holdout,
        "kernel": metadata["id"],
        "notebook_sha256": hashlib.sha256(notebook.read_bytes()).hexdigest(),
    }
    with locked.open("x") as f:
        json.dump(lock, f, indent=2)


if __name__ == "__main__":
    main()
