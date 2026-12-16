"""Fetch CC0 ASPset-510 test data and build a fixed subject/camera-balanced panel."""

import argparse
import csv
import json
import shutil
import tarfile
from pathlib import Path

import numpy as np
import requests

BASE = Path(".runtime/pose-benchmark")
URL = "https://archive.org/download/aspset510/aspset510_v1_"


def extract_group(group, dest, names=None):
    with requests.get(
        URL + group + ".tar.gz", stream=True, timeout=(30, 180)
    ) as response:
        response.raise_for_status()
        with tarfile.open(fileobj=response.raw, mode="r|gz") as archive:
            wanted = set(names) if names is not None else None
            for member in archive:
                if not member.isfile() or (
                    wanted is not None and member.name not in wanted
                ):
                    continue
                target = (dest / member.name).resolve()
                if not target.is_relative_to(dest.resolve()):
                    raise ValueError("unsafe archive path")
                target.parent.mkdir(parents=True, exist_ok=True)
                with (
                    archive.extractfile(member) as source,
                    target.with_suffix(".part").open("wb") as out,
                ):
                    shutil.copyfileobj(source, out)
                target.with_suffix(".part").replace(target)
                if wanted is not None:
                    wanted.remove(member.name)
                    if not wanted:
                        break
            if wanted:
                raise FileNotFoundError(sorted(wanted))


def panel(dest):
    root = dest / "ASPset-510"
    with (root / "splits.csv").open(newline="") as stream:
        test = [
            (subject, clip, cam)
            for subject, clip, split, cam in csv.reader(stream)
            if split == "test"
        ]
    result = []
    for subject in sorted({r[0] for r in test}):
        for cam in ["left", "mid", "right"]:
            options = sorted(c for s, c, v in test if s == subject and v == cam)
            for clip in [options[0], options[-1]]:
                name = f"{subject}-{clip}-{cam}"
                boxes = np.loadtxt(
                    root / "test/boxes" / subject / (name + ".csv"),
                    delimiter=",",
                    skiprows=1,
                )
                frames = np.rint(np.linspace(0.10, 0.90, 8) * (len(boxes) - 1)).astype(
                    int
                )
                result.append(
                    {
                        "key": name,
                        "subject": subject,
                        "clip": clip,
                        "camera": cam,
                        "length": len(boxes),
                        "frames": frames.tolist(),
                        "boxes": boxes[frames].tolist(),
                        "video": str(
                            Path("ASPset-510/test/videos") / subject / (name + ".mkv")
                        ),
                    }
                )
    return result


def prepare(dest):
    dest.mkdir(exist_ok=True, parents=True)
    for part in ["common-splits", "test-boxes", "test-cameras", "test-joints_3d"]:
        extract_group(part, dest)
    clips = panel(dest)
    (dest / "panel.json").write_text(json.dumps(clips, indent=2))
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", action="store_true")
    args = parser.parse_args()
    clips = prepare(BASE)
    if args.videos:
        extract_group("test-videos", BASE, [c["video"] for c in clips])
