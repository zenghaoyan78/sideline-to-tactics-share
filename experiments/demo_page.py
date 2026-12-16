"""Package fixed-rate RGB video and the continuous scene, usable from a file URL."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from demo_inputs import ROOT

HERE = Path(__file__).parent


def video(name):
    folder = ROOT / name
    spec = json.loads((folder / "input.json").read_bytes())
    path = folder / "original.mp4"
    tmp = folder / "original.part.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-framerate",
            str(spec["fps"]),
            "-start_number",
            str(spec["first"]),
            "-i",
            str(folder / "rgb/%06d.jpg"),
            "-frames:v",
            str(spec["count"]),
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-g",
            "12",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(tmp),
        ],
        check=True,
    )
    probe = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_frames",
            "-of",
            "csv=p=0",
            str(tmp),
        ],
        text=True,
    )
    if int(probe.strip()) != spec["count"]:
        raise ValueError(name)
    tmp.replace(path)


def build(names):
    shutil.copyfile(".runtime/m3/vendor/three.min.js", ROOT / "three.min.js")
    panels = []
    for name in names:
        folder = ROOT / name
        data = json.loads((folder / "scene.json").read_bytes())
        stats = json.loads((folder / "stats.json").read_bytes())
        # External classic JS loads locally even when file: fetch is restricted.
        (folder / "data.js").write_text(
            "window.clipData="
            + json.dumps(data, ensure_ascii=False, separators=(",", ":"))
            + ";"
        )
        panels.append(
            {
                "name": name,
                "stats": stats,
                "movie": (folder / "comparison.mp4").is_file(),
            }
        )
    template = (HERE / "demo_player.html").read_text()
    (ROOT / "index.html").write_text(
        template.replace("/*PANELS*/", json.dumps(panels, ensure_ascii=False))
    )
    shutil.copyfile(HERE / "demo_player.js", ROOT / "player.js")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("video", "build"))
    p.add_argument("names", nargs="+")
    args = p.parse_args()
    if args.stage == "video":
        for n in args.names:
            video(n)
    else:
        build(args.names)
