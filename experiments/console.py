"""Local console: turn a side-view football video into the 3D replay, and open it.

    python experiments/console.py                 # web console on http://127.0.0.1:8472
    python experiments/console.py run CLIP        # an existing clip, from the terminal
    python experiments/console.py run NAME --video match.mp4 --start 12 --seconds 10

Two switches trade quality for speed and are the only ones offered; everything
else is fixed to the option that was better on every count (see final-demo.md):
  --positions-only   skip the pose model: positions, teams and tracks only
  --every N          pitch calibration on every Nth frame, carried between them
                     along the background flow (the console offers 1 and 5)

A video OpenCV would not read frame-exactly (another container or codec,
variable frame rate) has the wanted stretch converted to constant-rate H.264
first, with ffmpeg, under .runtime/uploads/converted/.

HTTP endpoints of the web console:
  POST /api/upload?name=CLIP&ext=.mov   request body = the video file; saved as
                                        .runtime/uploads/CLIP.mov, returns its path
  POST /api/run                         {"name", "video", "start", "seconds", ...}
  GET  /api/export?clip=CLIP&kind=csv|json|replay|mp4
"""

import argparse
import csv
import errno
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse
from urllib.request import urlopen

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
HERE = Path(__file__).resolve().parent
PORT = 8472
SHOWN_FIRST = [
    "SNGS-023-full",
    "SNGS-040-full",
    "SNGS-140-full",
    "DFL-full",
    "SNGS-082-full",
    "SNGS-122-full",
    "SNGS-200-full",
    "CHAL-014-full",
    "CHAL-183-full",
    "DFL-A21-60",
    "DFL-B28-60",
    "DFL-C48-60",
    "DFL-D66-60",
    "DFL-E38-60",
    "DFL-E78-60",
    "SNGS-023",
    "SNGS-094",
    "SNGS-190",
    "DFL-touchline",
    "DFL-2e57b9",
]
TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json",
    ".mp4": "video/mp4",
    ".png": "image/png",
    ".jpg": "image/jpeg",
}
NAME = re.compile(r"[A-Za-z0-9_-]{1,40}")
UPLOADS = Path(".runtime/uploads")
VIDEO_TYPES = (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v")
# Where Homebrew puts ffmpeg; the desktop app may start the console without it on PATH.
TOOL_DIRS = ("/opt/homebrew/bin", "/usr/local/bin")
CSV_COLUMNS = (
    "frame",
    "time_s",
    "track_id",
    "role",
    "x_m",
    "y_m",
    "heading_deg",
    "speed_mps",
    "figure",
    "z_m",
)


def tool(name):
    """Path of ffmpeg or ffprobe, or None when FFmpeg is not installed."""
    found = shutil.which(name)
    for folder in TOOL_DIRS:
        if not found and Path(folder, name).is_file():
            found = str(Path(folder, name))
    return found


def probe(path):
    """Container, codec and timing of the first video stream; None if ffprobe cannot read one."""
    ffprobe = tool("ffprobe")
    if ffprobe is None:
        return None
    try:
        out = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,pix_fmt,width,height,r_frame_rate,avg_frame_rate,nb_frames"
                ":format=format_name,duration",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        ).stdout
        data = json.loads(out)
        stream = data["streams"][0]
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError):
        return None

    def rate(text):
        num, _, den = (text or "0/0").partition("/")
        try:
            return float(num) / float(den or 1)
        except (ValueError, ZeroDivisionError):
            return 0.0

    def number(value, kind):
        try:
            return kind(value)
        except (TypeError, ValueError):
            return None

    return {
        "container": data.get("format", {}).get("format_name"),
        "codec": stream.get("codec_name"),
        "pixels": stream.get("pix_fmt"),
        "width": stream.get("width"),
        "height": stream.get("height"),
        "fps": round(rate(stream.get("r_frame_rate")), 3),
        "rate": stream.get("r_frame_rate"),
        "averageFps": round(rate(stream.get("avg_frame_rate")), 3),
        "averageRate": stream.get("avg_frame_rate"),
        "frames": number(stream.get("nb_frames"), int),
        "duration": number(data.get("format", {}).get("duration"), float),
    }


def unusual(path, info):
    """Why OpenCV should not read this video directly, or None if it can, frame-exactly."""
    import cv2

    reader = cv2.VideoCapture(str(path))
    fps = reader.get(cv2.CAP_PROP_FPS)
    count = reader.get(cv2.CAP_PROP_FRAME_COUNT)
    readable = reader.isOpened() and reader.read()[0]
    reader.release()
    if not readable or not 0 < fps <= 120 or count < 1:
        return "OpenCV cannot read it"
    if info is None:
        return None  # no ffprobe to look further; OpenCV reads it
    if path.suffix.lower() not in (".mp4", ".mov", ".m4v"):
        return f"{path.suffix.lower()} files have no exact frame index"
    if info["codec"] not in ("h264", "hevc"):
        return f"{info['codec']} video"
    if info["pixels"] not in ("yuv420p", "yuvj420p"):
        return f"{info['pixels']} pixels"
    if info["averageFps"] and abs(info["averageFps"] - info["fps"]) > 0.01 * info["fps"]:
        return "variable frame rate"
    return None


def prepare(name, video, start, seconds):
    """The file and start second to take frames from: the video itself, or the wanted
    stretch converted to constant-rate H.264 MP4 when OpenCV would misread it."""
    info = probe(video)
    why = unusual(video, info)
    if why is None:
        return video, start
    ffmpeg = tool("ffmpeg")
    if ffmpeg is None:
        raise SystemExit(f"{video.name}: {why}, and ffmpeg is not installed to convert it")
    info = info or {}
    # The stream's own rate, or its average where the frames come irregularly.
    steady = info.get("fps") and why != "variable frame rate"
    rate = info.get("rate") if steady else info.get("averageRate")
    if not rate or rate.startswith("0/") or rate.endswith("/0"):
        rate = "25"
    out = UPLOADS / "converted" / f"{name}.mp4"
    record = out.with_suffix(".json")
    stat = video.stat()
    key = {
        "source": str(video.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "start": start,
        "seconds": seconds,
        "rate": rate,
    }
    if out.is_file() and record.is_file() and json.loads(record.read_bytes()) == key:
        return out, 0.0
    out.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"Converting {video.name} ({why}) to constant-rate H.264:"
        f" {seconds:g} s from {start:g} s at {rate} fps",
        flush=True,
    )
    tmp = out.with_name(out.stem + ".part.mp4")
    # Two spare frames, so rounding the length to whole frames never runs short.
    spare = 2 / (info.get("averageFps") or info.get("fps") or 25)
    done = subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-y",
            "-ss",
            f"{start}",
            "-i",
            str(video),
            "-t",
            f"{seconds + spare}",
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-fps_mode",
            "cfr",
            "-r",
            rate,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(tmp),
        ],
        capture_output=True,
        text=True,
    )
    if done.returncode or not tmp.is_file():
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"ffmpeg could not convert {video.name}: {done.stderr.strip()[-600:]}")
    tmp.replace(out)
    record.write_text(json.dumps(key, indent=2))
    return out, 0.0


def tracks_csv(folder):
    """Players on the pitch, one row per track per frame, then the ball: what the replay draws
    by default (stabilised view; a refused frame between passed ones shows its carried layer)."""
    scene = json.loads((folder / "scene.json").read_bytes())
    out = io.StringIO()
    rows = csv.writer(out, lineterminator="\n")
    rows.writerow(CSV_COLUMNS)
    for i, f in enumerate(scene["frames"]):
        people, carried = f["players"], f.get("carried")
        if f["mode"] == "rejected" and carried and all(d is not None for d in carried["span"]):
            people = carried["players"]
        t = f"{i / scene['fps']:.3f}"
        for p in people:
            if not p.get("foot"):
                continue
            # The replay draws no arrow where the heading was withheld for weak evidence.
            yaw = None if p.get("withheld") else p.get("smoothYaw")
            v = p.get("v")
            rows.writerow(
                [
                    f["frame"],
                    t,
                    p["id"],
                    p.get("team") or "unknown",
                    f"{p['foot'][0]:.3f}",
                    f"{p['foot'][1]:.3f}",
                    "" if yaw is None else f"{round(yaw, 1) % 360:.1f}",
                    "" if v is None else f"{math.hypot(*v[:2]):.2f}",
                    p.get("smoothLevel") or "",
                    "",
                ]
            )
        ball = f.get("ball")
        if ball and ball.get("xy"):
            x, y = ball["xy"][:2]
            z = ball.get("z") or 0.0
            rows.writerow([f["frame"], t, "ball", "ball", f"{x:.3f}", f"{y:.3f}", "", "", "", f"{z:.2f}"])
    return out.getvalue().encode()


def replay_zip(name, out):
    """A replay of this one clip that opens from disk: the page demo_page.build([name]) makes."""
    from demo_inputs import ROOT

    folder = ROOT / name
    panel = {
        "name": name,
        "stats": json.loads((folder / "stats.json").read_bytes()),
        "movie": (folder / "comparison.mp4").is_file(),
    }
    page = (HERE / "demo_player.html").read_text()
    page = page.replace("/*PANELS*/", json.dumps([panel], ensure_ascii=False))
    data = json.loads((folder / "scene.json").read_bytes())
    data = "window.clipData=" + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";"
    three = Path(".runtime/m3/vendor/three.min.js")
    if not three.is_file():
        three = ROOT / "three.min.js"
    top = f"{name}-replay/"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(top + "index.html", page)
        z.write(HERE / "demo_player.js", top + "player.js")
        z.write(three, top + "three.min.js")
        z.writestr(top + f"{name}/data.js", data)
        for movie in ("original.mp4", "comparison.mp4"):
            if (folder / movie).is_file():
                z.write(folder / movie, top + f"{name}/{movie}", zipfile.ZIP_STORED)


def device():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def listed():
    """Clips with a finished replay, the curated ones first; the blind panel is not shown."""
    from demo_inputs import BLIND, ROOT

    done = {p.parent.name for p in ROOT.glob("*/scene.json")} - set(BLIND)
    return [n for n in SHOWN_FIRST if n in done] + sorted(done - set(SHOWN_FIRST))


def options(folder):
    """How the cached inference of a clip was made, or None before clip_gpu wrote it."""
    found = [p for p in (folder / "run.json", folder / "kaggle-run.json") if p.exists()]
    if not found:
        return None
    run = json.loads(found[0].read_bytes())
    if "every" not in run:
        return None
    return {"every": run["every"], "poses": run["pose"] != "off"}


def set_aside(folder, wanted):
    """Keep inference made with other settings out of the way instead of mixing it in."""
    if not any((folder / "raw").glob("*.json")) or options(folder) == wanted:
        return
    old = folder / "superseded" / time.strftime("%Y%m%d-%H%M%S")
    old.mkdir(parents=True)
    kept = ("features", "raw", "flow.json", "run.json", "kaggle-run.json")
    for item in (*kept, "scene.json", "stats.json"):
        if (folder / item).exists():
            (folder / item).rename(old / item)
    print(f"Earlier results kept in {old}", flush=True)


def process(name, video=None, start=0.0, seconds=None, poses=True, every=1):
    import clip_gpu
    import demo_inputs
    import demo_page
    import demo_scene

    clock = time.time()
    folder = demo_inputs.ROOT / name
    if video:
        if seconds is None:
            raise SystemExit("--seconds is required with --video")
        video = Path(video)
        source, offset = prepare(name, video, start, seconds)
        folder.mkdir(parents=True, exist_ok=True)
        print(f"Reading {seconds:g} s of frames from {source.name}", flush=True)
        demo_inputs.video(name, source, offset, seconds)
        if source != video:
            record = folder / "input.json"
            spec = json.loads(record.read_bytes())
            spec["convertedFrom"] = {"path": str(video), "start": start}
            record.write_text(json.dumps(spec, indent=2))
    elif not (folder / "input.json").exists() and name not in (
        demo_inputs.GSR | demo_inputs.BLIND | demo_inputs.LONG
    ):
        raise SystemExit(f"{name}: no such clip; give --video to make one")
    set_aside(folder, {"every": every, "poses": poses})
    where = device()
    print(f"[1/3] Inference on {where}", flush=True)
    run = clip_gpu.run(name, where, every=every, pose=None if poses else "off")
    print("[2/3] Tracks, teams, headings", flush=True)
    if not (folder / "original.mp4").exists():
        demo_page.video(name)
    demo_scene.bundle(name)
    print("[3/3] Replay page", flush=True)
    demo_page.build(listed())
    spec = json.loads((folder / "input.json").read_bytes())
    spent = time.time() - clock
    length = spec["count"] / spec["fps"]
    model = run["seconds"]["features"] + run["seconds"]["raw"]
    print(
        f"Done: {spec['count']} frames ({length:.1f} s of video) in {spent:.0f} s"
        f" = {spent / length:.1f}x real time; models {model:.0f} s"
        f" ({model / spec['count']:.2f} s per frame; 0 if cached)",
        flush=True,
    )


class Job:
    """One pipeline run at a time, as a child process whose output is the log."""

    def __init__(self):
        self.proc = None
        self.name = None
        self.lines = []
        self.started = None
        self.ended = None
        self.lock = threading.Lock()

    def start(self, args, name):
        with self.lock:
            if self.proc and self.proc.poll() is None:
                return False
            # The pipeline calls ffmpeg by name; keep Homebrew's on PATH.
            path = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
            path += [d for d in TOOL_DIRS if d not in path]
            env = dict(
                os.environ,
                PYTHONPATH=str(HERE),
                PYTHONUNBUFFERED="1",
                PATH=os.pathsep.join(path),
            )
            self.proc = subprocess.Popen(
                [sys.executable, str(HERE / "console.py"), "run", *args],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
            )
            self.name, self.lines, self.started = name, [], time.time()
            self.ended = None
            threading.Thread(target=self.read, daemon=True).start()
            return True

    def read(self):
        for line in self.proc.stdout:
            if "Warning" not in line:
                self.lines.append(line.rstrip())
        self.ended = time.time()

    def state(self):
        if not self.proc:
            return None
        code = self.proc.poll()
        # Two passes over the frames: detector and pitch first, then gate and pose.
        done = sum(line.startswith(("features ", "raw ")) for line in self.lines) / 2
        return {
            "name": self.name,
            "running": code is None,
            "ok": code == 0,
            "seconds": round((self.ended or time.time()) - self.started),
            "frames": done,
            "log": self.lines[-12:],
        }


JOB = Job()


class Movies:
    """The MP4 with a camera move through the 3D scene, rendered in the background
    by camera_move.cjs (Node, playwright-core and Chrome); one at a time, cached as
    <clip>/camera-move.mp4."""

    NODE_MODULES = HERE.parent / ".runtime" / "m3" / "qa" / "node_modules"
    CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

    def __init__(self):
        self.proc, self.name, self.failed = None, None, set()
        self.lock = threading.Lock()

    def missing(self):
        """What this machine lacks to render, or None."""
        if not tool("node"):
            return "Node.js is not installed"
        if not (self.NODE_MODULES / "playwright-core").is_dir():
            return "playwright-core is not installed under .runtime/m3/qa"
        if not (os.environ.get("CHROME_BIN") or Path(self.CHROME).exists()):
            return "Google Chrome was not found (set CHROME_BIN)"
        if not tool("ffmpeg"):
            return "ffmpeg is not installed"
        return None

    def state(self, name):
        from demo_inputs import ROOT

        if self.proc and self.proc.poll() is None and self.name == name:
            return "rendering"
        if (ROOT / name / "camera-move.mp4").is_file():
            return "ready"
        return "failed" if name in self.failed else None

    def start(self, name):
        from demo_inputs import ROOT

        with self.lock:
            if self.proc and self.proc.poll() is None:
                return self.name == name
            folder = ROOT / name
            count = json.loads((folder / "input.json").read_bytes())["count"]
            part = folder / "camera-move.part.mp4"
            path = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
            path += [d for d in TOOL_DIRS if d not in path]
            env = dict(os.environ, NODE_PATH=str(self.NODE_MODULES), PATH=os.pathsep.join(path))
            self.failed.discard(name)
            self.name = name
            self.proc = subprocess.Popen(
                [tool("node"), str(HERE / "camera_move.cjs"), str(ROOT), name, "0", str(count), str(part), "--aspect", "16:9"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, cwd=str(HERE.parent),
            )
            threading.Thread(target=self.wait, args=(self.proc, name, part), daemon=True).start()
            return True

    def wait(self, proc, name, part):
        if proc.wait() == 0 and part.is_file():
            part.replace(part.with_name("camera-move.mp4"))
        else:
            part.unlink(missing_ok=True)
            self.failed.add(name)


MOVIES = Movies()


def clips():
    from demo_inputs import BLIND, ROOT

    out = []
    for path in sorted(ROOT.glob("*/input.json")):
        name = path.parent.name
        if name in BLIND:
            continue
        spec = json.loads(path.read_bytes())
        out.append(
            {
                "name": name,
                "frames": spec["count"],
                "seconds": round(spec["count"] / spec["fps"], 1),
                "ready": (path.parent / "scene.json").exists(),
                "options": options(path.parent),
                "movie": MOVIES.state(name),
            }
        )
    order = {n: i for i, n in enumerate(SHOWN_FIRST)}
    return sorted(out, key=lambda c: (order.get(c["name"], 99), c["name"]))


# The public website may hand a video to the app on the visitor's own computer.
# Only these origins, besides the console's own page, may talk to it.
SITES = {"https://zenghaoyan78.github.io", "http://localhost:8480", "http://127.0.0.1:8480"}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, data, status=HTTPStatus.OK):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.cors()
        self.end_headers()
        self.wfile.write(body)

    def cors(self):
        origin = self.headers.get("Origin")
        if origin in SITES:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")

    def do_OPTIONS(self):
        """Browser preflight from the public website, including local-network access."""
        origin = self.headers.get("Origin")
        if origin not in SITES or urlparse(self.path).path not in ("/api/state", "/api/upload", "/api/run"):
            return self.send_error(HTTPStatus.FORBIDDEN)
        self.send_response(HTTPStatus.NO_CONTENT)
        self.cors()
        self.send_header("Access-Control-Allow-Methods", "GET, POST")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Access-Control-Max-Age", "600")
        self.end_headers()

    def file(self, path):
        """A file under the replay folder, with byte ranges so video can seek."""
        from demo_inputs import ROOT

        root = ROOT.resolve()
        target = (root / path).resolve()
        if root not in target.parents or not target.is_file():
            return self.send_error(HTTPStatus.NOT_FOUND)
        size = target.stat().st_size
        first, last, status = 0, size - 1, HTTPStatus.OK
        match = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if match and (match[1] or match[2]):
            first = int(match[1]) if match[1] else size - int(match[2])
            last = min(int(match[2]), size - 1) if match[1] and match[2] else size - 1
            if first > last:
                return self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            status = HTTPStatus.PARTIAL_CONTENT
        self.send_response(status)
        kind = TYPES.get(target.suffix, "application/octet-stream")
        self.send_header("Content-Type", kind)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(last - first + 1))
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
        self.end_headers()
        with target.open("rb") as f:
            f.seek(first)
            left = last - first + 1
            while left > 0:
                chunk = f.read(min(left, 1 << 20))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                left -= len(chunk)

    def download(self, source, size, kind, filename):
        """Send an open file or buffer as an attachment."""
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(size))
        self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            shutil.copyfileobj(source, self.wfile, 1 << 20)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def export(self, query):
        from demo_inputs import BLIND, ROOT

        name = query.get("clip", [""])[0]
        kind = query.get("kind", [""])[0]
        folder = ROOT / name
        if not NAME.fullmatch(name) or name in BLIND or not (folder / "scene.json").is_file():
            return self.reply({"error": f"No finished clip called {name!r}"}, HTTPStatus.NOT_FOUND)
        if kind == "csv":
            body = tracks_csv(folder)
            self.download(io.BytesIO(body), len(body), "text/csv; charset=utf-8", f"{name}-tracks.csv")
        elif kind == "json":
            scene = folder / "scene.json"
            with scene.open("rb") as f:
                self.download(f, scene.stat().st_size, "application/json", f"{name}-scene.json")
        elif kind == "replay":
            with tempfile.TemporaryFile() as f:
                replay_zip(name, f)
                size = f.tell()
                f.seek(0)
                self.download(f, size, "application/zip", f"{name}-replay.zip")
        elif kind == "mp4":
            movie = folder / "camera-move.mp4"
            if movie.is_file():
                with movie.open("rb") as f:
                    return self.download(f, movie.stat().st_size, "video/mp4", f"{name}-camera-move.mp4")
            problem = MOVIES.missing()
            if problem:
                return self.reply({"error": f"Cannot render the MP4 here: {problem}"}, HTTPStatus.NOT_IMPLEMENTED)
            if not MOVIES.start(name):
                return self.reply({"error": "Another MP4 is rendering; try again when it is done"}, HTTPStatus.CONFLICT)
            self.reply({"rendering": name}, HTTPStatus.ACCEPTED)
        else:
            self.reply({"error": "kind must be csv, json, replay or mp4"}, HTTPStatus.BAD_REQUEST)

    def drain(self):
        """Read and drop the request body, so the client gets the reply instead of a reset."""
        left = int(self.headers.get("Content-Length") or 0)
        while left > 0:
            chunk = self.rfile.read(min(left, 1 << 20))
            if not chunk:
                break
            left -= len(chunk)

    def upload(self, query):
        """Stream the request body to .runtime/uploads/<name><ext>; never held in memory."""
        from demo_inputs import ROOT

        name = query.get("name", [""])[0]
        ext = query.get("ext", [""])[0].lower()
        ext = ext if ext.startswith(".") else "." + ext
        length = self.headers.get("Content-Length", "")
        problem = None
        if not NAME.fullmatch(name):
            problem = HTTPStatus.BAD_REQUEST, "Clip name: 1 to 40 letters, digits, hyphens or underscores"
        elif name.startswith("SNGS-"):
            problem = HTTPStatus.BAD_REQUEST, "Names starting with SNGS- are kept for the built-in clips"
        elif ext not in VIDEO_TYPES:
            problem = HTTPStatus.UNSUPPORTED_MEDIA_TYPE, f"{ext} files are not accepted; use {' '.join(VIDEO_TYPES)}"
        elif (ROOT / name / "input.json").exists():
            problem = HTTPStatus.CONFLICT, f"A clip called {name} already exists; choose another name"
        elif not length.isdigit():
            problem = HTTPStatus.LENGTH_REQUIRED, "Send the file with a Content-Length"
        elif int(length) == 0:
            problem = HTTPStatus.BAD_REQUEST, "The file is empty"
        else:
            UPLOADS.mkdir(parents=True, exist_ok=True)
            if int(length) > shutil.disk_usage(UPLOADS).free - (1 << 30):
                problem = HTTPStatus.INSUFFICIENT_STORAGE, "Not enough free disk space for this video"
        if problem:
            self.drain()
            return self.reply({"error": problem[1]}, problem[0])
        target = UPLOADS / f"{name}{ext}"
        part = target.with_name(target.name + ".part")
        left = int(length)
        try:
            with part.open("wb") as f:
                while left > 0:
                    chunk = self.rfile.read(min(left, 1 << 20))
                    if not chunk:
                        raise ConnectionError("upload cut short")
                    f.write(chunk)
                    left -= len(chunk)
        except OSError:
            part.unlink(missing_ok=True)
            self.close_connection = True
            return None
        part.replace(target)
        info = probe(target)
        if info is None and tool("ffprobe"):
            target.unlink()
            return self.reply(
                {"error": "No video stream found in this file"}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE
            )
        self.reply({"path": str(target), "bytes": int(length), "video": info})

    def do_GET(self):
        url = urlparse(self.path)
        path = unquote(url.path)
        if path == "/":
            body = (HERE / "console.html").read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", TYPES[".html"])
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/api/state":
            self.reply({"clips": clips(), "job": JOB.state(), "device": DEVICE})
        elif path == "/api/export":
            self.export(parse_qs(url.query))
        elif path.startswith("/replay/"):
            self.file(path.removeprefix("/replay/") or "index.html")
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self):
        url = urlparse(self.path)
        if url.path not in ("/api/run", "/api/upload"):
            return self.send_error(HTTPStatus.NOT_FOUND)
        # Only this page and the project's website may start work on the machine.
        origin = self.headers.get("Origin")
        if origin not in (None, f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}", *SITES):
            return self.send_error(HTTPStatus.FORBIDDEN)
        if url.path == "/api/upload":
            return self.upload(parse_qs(url.query))
        length = int(self.headers.get("Content-Length", 0))
        try:
            ask = json.loads(self.rfile.read(length))
            name = str(ask["name"])
            every = int(ask.get("every", 1))
            if not NAME.fullmatch(name) or every not in (1, 5):
                raise ValueError("Bad clip name or interval")
            args = [name, "--every", str(every)]
            if not ask.get("poses", True):
                args.append("--positions-only")
            if ask.get("video"):
                video = Path(str(ask["video"])).expanduser()
                if not video.is_file():
                    raise ValueError(f"No such file: {video}")
                args += ["--video", str(video), "--start", str(float(ask["start"]))]
                args += ["--seconds", str(float(ask["seconds"]))]
        except (KeyError, ValueError, TypeError) as error:
            return self.reply({"error": str(error)}, HTTPStatus.BAD_REQUEST)
        if not JOB.start(args, name):
            return self.reply({"error": "A run is in progress"}, HTTPStatus.CONFLICT)
        self.reply({"started": name})


DEVICE = None


def running(port):
    """Whether the program holding this port is a console."""
    try:
        with urlopen(f"http://127.0.0.1:{port}/api/state", timeout=5) as reply:
            return "clips" in json.load(reply)
    except (OSError, ValueError):
        return False


def serve(port):
    global DEVICE, PORT
    PORT = port
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError as error:
        if error.errno != errno.EADDRINUSE:
            raise
        # Most likely this console, started earlier or from the desktop app.
        if running(port):
            print(f"The console is already running: open http://127.0.0.1:{port}", flush=True)
            return
        raise SystemExit(
            f"Port {port} is taken by another program; try: console.py serve --port {port + 1}"
        ) from None
    DEVICE = device()
    print(f"Console: http://127.0.0.1:{port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    os.chdir(HERE.parent)
    sys.path.insert(0, str(HERE))
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    cmd = p.add_subparsers(dest="command")
    cli = cmd.add_parser("serve")
    cli.add_argument("--port", type=int, default=PORT)
    cli = cmd.add_parser("run")
    cli.add_argument(
        "name", help="clip ID: an existing clip, or a new one with --video"
    )
    cli.add_argument("--video", help="source video file for a new clip")
    cli.add_argument("--start", type=float, default=0.0, help="seconds into the video")
    cli.add_argument("--seconds", type=float, help="length to process")
    cli.add_argument("--positions-only", action="store_true")
    cli.add_argument("--every", type=int, default=1)
    cmd.add_parser("list")
    args = p.parse_args()
    if args.command == "run":
        process(
            args.name,
            args.video,
            args.start,
            args.seconds,
            not args.positions_only,
            args.every,
        )
    elif args.command == "list":
        for c in clips():
            print(json.dumps(c, ensure_ascii=False))
    else:
        serve(getattr(args, "port", PORT))
