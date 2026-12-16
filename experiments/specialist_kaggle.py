"""Generate the private PnLCalib landmark extraction job (no calibration GT)."""

import argparse
import inspect
import json
from pathlib import Path

from gsr_sample import RangeReader

REVISION = "42088864170f75ea02e76d20e9a9a1db59edb3e3"

SETUP = """
import io, json, subprocess, sys, zipfile
from pathlib import Path
import requests, torch, yaml
from PIL import Image
from torchvision.transforms import Resize
from torchvision.transforms.functional import to_tensor

base = Path('/kaggle/temp/pnlcalib')
base.mkdir(exist_ok=True, parents=True)
repo = base/'PnLCalib'
subprocess.run(['git','clone','--quiet','https://github.com/mguti97/PnLCalib.git',str(repo)],check=True)
subprocess.run(['git','-C',str(repo),'checkout','--quiet',revision],check=True)
sys.path.insert(0, str(repo))
from model.cls_hrnet import get_cls_net
from model.cls_hrnet_l import get_cls_net as get_line_net
from utils.utils_heatmap import (get_keypoints_from_heatmap_batch_maxpool,
    get_keypoints_from_heatmap_batch_maxpool_l, coords_to_dict, complete_keypoints)

def load_network(name, config, factory):
    weight = base/name
    release = 'https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/'
    with requests.get(release + name, stream=True, timeout=120) as response:
        response.raise_for_status()
        with weight.open('wb') as out:
            for chunk in response.iter_content(2**20):
                out.write(chunk)
    model = factory(yaml.safe_load((repo/'config'/config).read_text()))
    model.load_state_dict(torch.load(weight, weights_only=True, map_location='cpu'))
    return model.cuda().eval()

print(torch.cuda.get_device_name(), flush=True)
kp_model = load_network('SV_kp', 'hrnetv2_w48.yaml', get_cls_net)
line_model = load_network('SV_lines', 'hrnetv2_w48_l.yaml', get_line_net)
"""

RUN = """
predictions = {}
resize = Resize((540,960))
with zipfile.ZipFile(RangeReader(url)) as archive, torch.inference_mode():
    for clip in dev:
        for idx in clip['frames']:
            name = f'{idx:06d}.jpg'
            key = clip['clip'] + '/' + name
            photo = Image.open(io.BytesIO(archive.read(clip['clip']+'/img1/'+name))).convert('RGB')
            tensor = resize(to_tensor(photo).unsqueeze(0)).cuda()
            kp_coords = get_keypoints_from_heatmap_batch_maxpool(kp_model(tensor)[:, :-1])
            line_coords = get_keypoints_from_heatmap_batch_maxpool_l(line_model(tensor)[:, :-1])
            points = coords_to_dict(kp_coords, threshold=0.3434)[0]
            lines = coords_to_dict(line_coords, threshold=0.7867)[0]
            direct = sorted(points)
            points, lines = complete_keypoints(points, lines, w=960, h=540, normalize=True)
            predictions[key] = {'size':photo.size, 'points':points,
                                'lines':lines, 'direct_points':direct}
            print(key,len(points),len(lines),flush=True)
Path('/kaggle/working/landmarks.json').write_text(
    json.dumps(predictions,default=lambda x:x.item(), allow_nan=False))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("owner")
    args = parser.parse_args()
    split = json.loads(Path(".runtime/gsr/split.json").read_text())
    out = Path(".runtime/specialist/kernel")
    out.mkdir(parents=True, exist_ok=True)
    stages = [
        f"revision={REVISION!r}\nurl={split['url']!r}\ndev={split['dev']!r}\n" + SETUP,
        inspect.getsource(RangeReader),
        RUN,
    ]
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 4,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "outputs": [],
                "metadata": {},
                "source": s.splitlines(True),
            }
            for s in stages
        ],
    }
    (out / "specialist.ipynb").write_text(json.dumps(notebook))
    metadata = {
        "id": args.owner + "/rv-pnlcalib-dev-20261208",
        "title": "RV PnLCalib Dev 20261208",
        "code_file": "specialist.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
    }
    (out / "kernel-metadata.json").write_text(json.dumps(metadata))


if __name__ == "__main__":
    main()
