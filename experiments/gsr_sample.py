"""Fetch a small, reproducible development sample from the official GSR validation ZIP."""

import argparse
import io
import json
import zipfile
from pathlib import Path

import requests

URL = "https://huggingface.co/datasets/SoccerNet/SN-GSR-2024/resolve/main/valid.zip"


class RangeReader(io.RawIOBase):
    """Seekable HTTPS reader for a ZIP central directory and selected members."""

    def __init__(self, url):
        self.http = requests.Session()
        response = self.http.head(url, timeout=30, allow_redirects=True)
        response.raise_for_status()
        self.url = response.url
        self.size = int(response.headers["Content-Length"])
        self.pos = 0

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        if self.pos < 0:
            raise OSError("negative seek")
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        end = self.size if n < 0 else min(self.size, self.pos + n)
        if end <= self.pos:
            return b""
        # Refuse a server that ignores Range before reading its multi-GB body.
        with self.http.get(
            self.url,
            headers={"Range": f"bytes={self.pos}-{end - 1}"},
            stream=True,
            timeout=90,
        ) as response:
            response.raise_for_status()
            expected = f"bytes {self.pos}-{end - 1}/{self.size}"
            if (
                response.status_code != 206
                or response.headers.get("Content-Range") != expected
            ):
                raise ValueError(f"Server did not return requested range {expected}")
            data = response.content
        if len(data) != end - self.pos:
            raise OSError("short range read")
        self.pos = end
        return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(".runtime/gsr"))
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    with zipfile.ZipFile(RangeReader(URL)) as archive:
        labels = sorted(
            n
            for n in archive.namelist()
            if n.endswith("/Labels-GameState.json") and "__MACOSX" not in n
        )
        if args.list:
            print(len(labels), labels[:8], archive.namelist()[:12])
            return
        if len(labels) < 5:
            raise ValueError("Expected at least five labelled clips")
        args.out.mkdir(parents=True, exist_ok=True)
        manifest = {"url": URL, "dev": [], "holdout": []}
        for idx, member in enumerate(
            labels[:3] + [labels[len(labels) // 2], labels[-1]]
        ):
            clip = Path(member).parent
            split = "dev" if idx < 3 else "holdout"
            ids = [1, 200, 400, 600] if split == "dev" else list(range(1, 701, 60))
            with archive.open(member) as source:
                first = source.read(8192).decode("utf-8")
                # The archive stores info first, ahead of the annotation array.
                start = first.index("{", first.index('"info"'))
                info, _ = json.JSONDecoder().raw_decode(first[start:])
            manifest[split].append(
                {"clip": clip.name, "game": info["game_id"], "frames": ids}
            )
            if split == "holdout":
                continue
            root = args.out / clip.name
            root.mkdir(exist_ok=True)
            for name in [member] + [f"{clip}/img1/{frame:06d}.jpg" for frame in ids]:
                local = root / Path(name).name
                if not local.exists():
                    data = archive.read(name)
                    temp = local.with_suffix(".part")
                    temp.write_bytes(data)
                    temp.replace(local)
            print(clip.name, flush=True)
        (args.out / "split.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
