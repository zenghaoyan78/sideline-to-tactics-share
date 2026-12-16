"""Fixed contiguous panels. Cache RGB and model outputs separately from scoring."""

import argparse
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(".runtime/m2-temporal")
ASP = Path(".runtime/pose-benchmark")
MATCH = {
    "SNGS-021": range(180, 230),
    "SNGS-023": range(560, 610),
    "SNGS-094": range(135, 185),
}
ORIGINAL = "SNGS-022"


def fetch():
    from gsr_sample import URL, RangeReader

    remote = RangeReader(URL)
    with zipfile.ZipFile(remote) as archive:
        for clip, frames in MATCH.items():
            dest = ROOT / "rgb" / clip
            dest.mkdir(exist_ok=True, parents=True)
            missing = [i for i in frames if not (dest / f"{i:06d}.jpg").exists()]
            for number in missing:
                name = f"{number:06d}.jpg"
                target = dest / name
                temporary = target.with_suffix(".part")
                temporary.write_bytes(archive.read(f"{clip}/img1/{name}"))
                temporary.replace(target)
            print(clip, len(frames), flush=True)


def aspset():
    import onnxruntime as ort
    from frame_inference import POSE, pose_probe

    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 3
    opt.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(Path(".runtime/m2-match/weights") / POSE.rsplit("/", 1)[-1]),
        opt,
        providers=["CPUExecutionProvider"],
    )
    dest = ROOT / "aspset"
    dest.mkdir(exist_ok=True, parents=True)
    for clip in json.loads((ASP / "panel.json").read_text()):
        key = clip["key"]
        out = dest / (key + ".json")
        if out.exists():
            continue
        boxes = np.loadtxt(
            ASP / "ASPset-510/test/boxes" / clip["subject"] / (key + ".csv"),
            delimiter=",",
            skiprows=1,
        )
        reader = cv2.VideoCapture(str(ASP / clip["video"]))
        fps = reader.get(cv2.CAP_PROP_FPS)
        if abs(fps - 50) > 0.1 or len(boxes) != int(
            reader.get(cv2.CAP_PROP_FRAME_COUNT)
        ):
            raise ValueError((key, fps))
        result = {}
        for i, box in enumerate(boxes):
            ok, frame = reader.read()
            if not ok:
                raise ValueError((key, i))
            p = pose_probe(session, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), box)
            result[i] = {k: p[k][:23] for k in ("xy_px", "relative_z")}
        reader.release()
        tmp = out.with_suffix(".part")
        tmp.write_text(json.dumps(result))
        tmp.replace(out)
        print(key, len(result), flush=True)


def features():
    from chalk_features import extract

    paths = {
        f"{c}/{i:06d}.jpg": ROOT / "rgb" / c / f"{i:06d}.jpg"
        for c, frames in MATCH.items()
        for i in frames
    }
    old = Path(".runtime/m2-match")
    modes = json.loads((old / "sequence-validated/diagnostics.json").read_text())
    paths.update(
        {
            k: old / "rgb" / k
            for k, v in modes.items()
            if v["selected"] != "native-camera"
        }
    )
    extract([(ROOT / "features", paths)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fetch", "aspset", "features"])
    {"fetch": fetch, "aspset": aspset, "features": features}[p.parse_args().stage]()
