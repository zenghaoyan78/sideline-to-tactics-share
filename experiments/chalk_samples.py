"""Fetch fixed cross-clip RGB panels, and independently request their scoring labels."""

import argparse
import json
import zipfile
from pathlib import Path

from gsr_sample import RangeReader
from holdout_kernel import URL

ROOT = Path(".runtime/chalk-retest")
PANELS = {
    "verify": {"valid": ["SNGS-092"], "train": ["SNGS-061", "SNGS-099", "SNGS-152"]},
    "dev": {"valid": ["SNGS-028", "SNGS-085"]},
    "retest": {"valid": ["SNGS-091"], "train": ["SNGS-060", "SNGS-098", "SNGS-151"]},
}
FRAMES = [61, 241, 421, 601]


def keys(panel):
    return [
        f"{clip}/{n:06d}.jpg"
        for clips in PANELS[panel].values()
        for clip in clips
        for n in FRAMES
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=PANELS)
    p.add_argument("--labels", action="store_true")
    args = p.parse_args()
    if (
        args.labels
        and args.panel in ("retest", "verify")
        and not (ROOT / args.panel / "seal.json").exists()
    ):
        raise ValueError("Seal retest predictions before fetching labels.")
    for split, clips in PANELS[args.panel].items():
        with zipfile.ZipFile(
            RangeReader(URL.replace("valid.zip", split + ".zip"))
        ) as archive:
            for clip in clips:
                dest = ROOT / "frames" / clip
                dest.mkdir(exist_ok=True, parents=True)
                names = (
                    ["Labels-GameState.json"]
                    if args.labels
                    else [f"img1/{n:06d}.jpg" for n in FRAMES]
                )
                for name in names:
                    path = dest / Path(name).name
                    if not path.exists():
                        data = archive.read(f"{clip}/{name}")
                        tmp = path.with_suffix(".part")
                        tmp.write_bytes(data)
                        tmp.replace(path)
                if args.labels:
                    print(
                        clip,
                        json.loads(path.read_bytes())["info"]["game_id"],
                        flush=True,
                    )


if __name__ == "__main__":
    main()
