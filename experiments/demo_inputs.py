"""RGB-only clip adapters. Both produce the same numbered RGB frames and source timing."""

import argparse
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path

import cv2

ROOT = Path(".runtime/continuous")
GSR = {"SNGS-023": (530, 125), "SNGS-094": (110, 125), "SNGS-190": (36, 125)}
# Position-only blind panel: first clip never used before in games 3, 7 and 8,
# fixed middle window. Not part of the display reel.
BLIND = {"SNGS-039": (301, 125), "SNGS-117": (301, 125), "SNGS-132": (301, 125)}
# Whole 30 s clips: folder name -> (archive clip, first frame, count). The folder
# differs from the archive clip so the 5 s windows above keep their own caches.
LONG = {
    "SNGS-023-full": ("SNGS-023", 1, 750),
    "SNGS-040-full": ("SNGS-040", 1, 750),
    "SNGS-140-full": ("SNGS-140", 1, 750),
    # One whole clip from each match that had only a 5 s window so far.
    "SNGS-082-full": ("SNGS-082", 1, 750),
    "SNGS-122-full": ("SNGS-122", 1, 750),
    "SNGS-200-full": ("SNGS-200", 1, 750),
    # The GSR challenge set: two more matches (Sion, Basel), no labels published.
    # Its clips reuse names from the other sets, so they get their own folders.
    "CHAL-014-full": ("SNGS-014", 1, 750),
    "CHAL-183-full": ("SNGS-183", 1, 750),
}
TEST_ZIP = {"SNGS-190", "SNGS-117", "SNGS-132", "SNGS-140", "SNGS-122", "SNGS-200"}


def manifest(name, first, count, fps, source, **metadata):
    path = ROOT / name / "input.json"
    path.write_text(
        json.dumps(
            {
                "name": name,
                "first": first,
                "count": count,
                "fps": fps,
                "source": source,
                **metadata,
            },
            indent=2,
        )
    )


def frames(name):
    spec = json.loads((ROOT / name / "input.json").read_text())
    return {
        f"{name}/{i:06d}.jpg": ROOT / name / "rgb" / f"{i:06d}.jpg"
        for i in range(spec["first"], spec["first"] + spec["count"])
    }


def gsr(names):
    from gsr_sample import RangeReader
    from holdout_kernel import URL

    class BufferedRange(RangeReader):
        start = -1
        block = b""

        def read(self, n=-1):
            if n < 0:
                n = self.size - self.pos
            if not (
                self.start <= self.pos and self.pos + n <= self.start + len(self.block)
            ):
                self.start = self.pos
                self.block = super().read(max(n, 2**20))
                self.pos = self.start
            offset = self.pos - self.start
            data = self.block[offset : offset + n]
            self.pos += len(data)
            return data

    for name in names:
        clip, first, count = LONG.get(name) or (name, *(GSR | BLIND)[name])
        challenge = name.startswith("CHAL-")
        url = URL.replace("valid.zip", "test.zip") if clip in TEST_ZIP else URL
        url = URL.replace("valid.zip", "challenge.zip") if challenge else url
        with zipfile.ZipFile(BufferedRange(url)) as archive:
            folder = ROOT / name / "rgb"
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(first, first + count):
                file = f"{i:06d}.jpg"
                target = folder / file
                if not target.exists():
                    cache = Path(".runtime/m2-temporal/rgb") / clip / file
                    if cache.exists() and not challenge:
                        shutil.copyfile(cache, target)
                    else:
                        tmp = target.with_suffix(".part")
                        tmp.write_bytes(archive.read(f"{clip}/img1/{file}"))
                        tmp.replace(target)
            extra = {"clip": clip} if name in LONG else {}
            manifest(name, first, count, 25, url, **extra)
            print(name, count, flush=True)


def video(name, path, start, seconds):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name.startswith("SNGS-"):
        raise ValueError(
            "Choose a distinct video clip ID containing letters, digits, hyphens or underscores"
        )
    if start < 0 or seconds <= 0:
        raise ValueError("Invalid video interval")
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    reader = cv2.VideoCapture(str(path))
    fps = reader.get(cv2.CAP_PROP_FPS)
    if not reader.isOpened() or not 0 < fps <= 120:
        raise ValueError(path)
    first = round(start * fps)
    count = round(seconds * fps)
    if count < 1 or first + count > reader.get(cv2.CAP_PROP_FRAME_COUNT):
        raise ValueError("Interval exceeds the source video")
    record = ROOT / name / "input.json"
    if record.exists():
        previous = json.loads(record.read_bytes())
        if (
            previous["first"],
            previous["count"],
            previous["source"],
            previous.get("sha256", digest),
        ) != (first, count, str(path), digest):
            raise ValueError(
                "This clip ID has cached model outputs for a different source or interval"
            )
    reader.set(cv2.CAP_PROP_POS_FRAMES, first)
    folder = ROOT / name / "rgb"
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(first, first + count):
        ok, img = reader.read()
        if not ok or not cv2.imwrite(
            str(folder / f"{i:06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 98]
        ):
            raise ValueError((path, i))
    reader.release()
    manifest(name, first, count, fps, str(path), sha256=digest)


def features(names):
    from chalk_features import extract

    batches = []
    for name in names:
        dest = ROOT / name / "features"
        dest.mkdir(parents=True, exist_ok=True)
        files = frames(name)
        for key in files:
            previous = Path(".runtime/m2-temporal/features") / (
                key.replace("/", "-") + ".json"
            )
            if name in GSR and previous.exists():
                shutil.copyfile(previous, dest / previous.name)
        batches.append((dest, files))
    extract(batches)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="command", required=True)
    cmd.add_parser("gsr").add_argument(
        "--clips", nargs="+", choices=GSR | BLIND | LONG, default=list(GSR)
    )
    cli = cmd.add_parser("video")
    cli.add_argument("name")
    cli.add_argument("path", type=Path)
    cli.add_argument("--start", type=float, default=0)
    cli.add_argument("--seconds", type=float, default=3)
    cmd.add_parser("features").add_argument("names", nargs="+")
    args = parser.parse_args()
    if args.command == "gsr":
        gsr(args.clips)
    elif args.command == "features":
        features(args.names)
    else:
        video(args.name, args.path, args.start, args.seconds)
