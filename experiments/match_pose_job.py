"""Build a private GPU notebook for fixed Dev frames and a 2-second unsmoothed clip."""

import argparse
import inspect
import json
from pathlib import Path

from gsr_sample import RangeReader
from specialist_kaggle import REVISION, SETUP

CLIP = "SNGS-022"
SEQUENCE = list(range(400, 450))
ROOT = Path(".runtime/m2-match")

RUN = """
pose_net = load_onnx(POSE, base, 'cuda')
detect_net = fasterrcnn_resnet50_fpn_v2(weights='DEFAULT').cuda().eval()
pose_output, calibration_output = {}, {}
resize = Resize((540, 960))
with zipfile.ZipFile(RangeReader(url)) as archive, torch.inference_mode():
    for key in keys:
        clip, name = key.split('/')
        photo = Image.open(io.BytesIO(archive.read(f'{clip}/img1/{name}'))).convert('RGB')
        rgb = np.array(photo)
        tensor = to_tensor(photo).unsqueeze(0).cuda()
        if key in dev_boxes:
            boxes = dev_boxes[key]
        else:
            det = detect_net([tensor[0]])[0]
            keep = (det['labels']==1) & (det['scores']>=0.5)
            boxes = det['boxes'][keep].cpu().tolist()
        poses = []
        for box in boxes:
            result = pose_probe(pose_net, rgb, box)
            poses.append({'xy_px':result['xy_px'][:17], 'relative_z':result['relative_z'][:17],
                          'peak':[row[:17] for row in result['axis_peak_scores']]})
        pose_output[key] = {'boxes':boxes, 'poses':poses}
        if key in sequence:
            image = resize(tensor)
            points = coords_to_dict(get_keypoints_from_heatmap_batch_maxpool(kp_model(image)[:, :-1]), threshold=0.3434)[0]
            lines = coords_to_dict(get_keypoints_from_heatmap_batch_maxpool_l(line_model(image)[:, :-1]), threshold=0.7867)[0]
            direct = sorted(points)
            points,lines = complete_keypoints(points,lines,w=960,h=540,normalize=True)
            calibration_output[key]={'size':photo.size,'points':points,'lines':lines,'direct_points':direct}
        print(key,len(poses),flush=True)
for name, records in [('poses',pose_output),('sequence-landmarks',calibration_output)]:
    (Path('/kaggle/working')/(name+'.json')).write_text(json.dumps(records, default=lambda v:v.item(),allow_nan=False))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("owner")
    owner = parser.parse_args().owner
    src = Path(__file__).resolve().parent
    manifest = json.loads(Path(".runtime/gsr/split.json").read_text())
    boxes = {
        key: record["boxes"]
        for key, record in json.loads(
            Path(".runtime/kaggle-v2/predictions.json").read_text()
        ).items()
    }
    seq = [f"{CLIP}/{n:06d}.jpg" for n in SEQUENCE]
    cells = [
        "%pip install -q onnxruntime-gpu",
        f"revision={REVISION!r}\nurl={manifest['url']!r}\n" + SETUP,
        inspect.getsource(RangeReader),
        (src / "frame_inference.py").read_text(),
        f"dev_boxes={boxes!r}\nsequence={seq!r}\nkeys={sorted(set(boxes) | set(seq))!r}\n"
        + RUN,
    ]
    out = ROOT / "kernel"
    out.mkdir(parents=True, exist_ok=True)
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
                "source": s.splitlines(True),
            }
            for s in cells
        ],
    }
    (out / "match.ipynb").write_text(json.dumps(nb))
    (out / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": owner + "/rv-match-pose-202612",
                "title": "RV Match Pose 202612",
                "code_file": "match.ipynb",
                "language": "python",
                "kernel_type": "notebook",
                "is_private": True,
                "enable_gpu": True,
                "enable_internet": True,
            }
        )
    )


if __name__ == "__main__":
    main()
