#!/bin/sh
# One-command setup of the local console, experiments/console.py, on macOS (Apple
# Silicon) or Linux (x86_64 tested by dry run only; ARM untested). Safe to rerun:
# whatever is already in place is checked, not fetched again.
#
#   sh install.sh
#
# In order, it:
#   1. checks the tools: Python 3.12 to 3.14, ffmpeg and ffprobe with libx264,
#      git, curl
#   2. creates .venv in this folder and installs requirements.txt into it (it never
#      touches .runtime/venv)
#   3. downloads every model file that has a public source to the path the code
#      reads it from, and checks each one's sha256
#   4. fetches the project's own files (the fine-tuned detector and three fitted
#      parameter files) from WEIGHTS_URL if that is set, then lists whatever is
#      still missing
#   5. tries loading the models, then prints how to start the console
#
# Settings, as environment variables:
#   PYTHON=python3.13   interpreter to build .venv with (default: the first of
#                       python3.13, python3.12, python3.14, python3 that is 3.12-3.14)
#   RV_DEVICE=cpu|cuda  Linux only. cuda: PyPI's CUDA 13 PyTorch and onnxruntime-gpu;
#                       cpu: CPU-only PyTorch. Default: cuda if nvidia-smi lists a GPU.
#   WEIGHTS_URL=...     the archive of the project's own files (see below). A local
#                       copy works too: WEIGHTS_URL=file:///full/path/rv-private-files.tar.gz
#
# Exit status: 0 when everything is in place, 2 when files still have to be
# provided, 1 on an error.
#
# About 1.1 GB of model files are downloaded. Python packages add about 0.6 GB on
# macOS, about 1 GB on Linux CPU, and several GB with CUDA.

set -eu

# >>> WEIGHTS_URL: replace the placeholder once the project's own files have a public URL.
# It must point to a .tar.gz of these four paths, made from the repository root
# (see MODELS.md):
#   COPYFILE_DISABLE=1 tar -czf rv-private-files.tar.gz .runtime/detector/output/yolo-gsr.onnx \
#     .runtime/ground-tracks/method.json .runtime/heading-flip/method.json \
#     .runtime/ball/path-method.json
WEIGHTS_URL="${WEIGHTS_URL:-PLACEHOLDER-set-WEIGHTS_URL}"

# Pinned to the versions the published results were made with.
TORCH_VERSION=2.14.1
TORCHVISION_VERSION=0.29.1
ORT_VERSION=1.32.0
# experiments/match_local.py REPO and CACHE; experiments/specialist_kaggle.py REVISION.
PNLCALIB_DIR=.runtime/specialist/PnLCalib
PNLCALIB_REV=42088864170f75ea02e76d20e9a9a1db59edb3e3
WEIGHTS_DIR=.runtime/m2-match/weights
RTMW3D=rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx
# experiments/lift.py HOME and KINDS["full"].
MOTIONBERT_DIR=.runtime/motionbert
MOTIONBERT_GIT=https://github.com/Walter0807/MotionBERT.git
MOTIONBERT_REV=705d3a95354db8bdb696b3492e47a3b5537174ff
MOTIONBERT_CKPT=checkpoint/pose3d/FT_MB_release_MB_ft_h36m/best_epoch.bin
MOTIONBERT_URL=https://huggingface.co/walterzhu/MotionBERT/resolve/370a9196aa3c89198b134c82476143b01c0fb32c/$MOTIONBERT_CKPT
MOTIONBERT_SHA=597c708bd585646cc6961df057ef73634edb83a4d5c1155d98a4cc0c04e81b98
# experiments/demo_page.py copies this file; experiments/scene_snapshot.py holds its URL and DIGEST.
THREE_PATH=.runtime/m3/vendor/three.min.js
THREE_URL=https://cdn.jsdelivr.net/npm/three@0.160.1/build/three.min.js
THREE_SHA=170c6789f43217c96b3170f4b42fafe135de7f7cd48497a4218f9757ee1d49fa

# Files clip_gpu.setup() downloads itself, with the sha256 every run.json records.
setup_files() {
    cat <<EOF
7ea78fa76aaf94976a8eca428d6e3c59697a93430cba1a4603e20284b61f5113 $WEIGHTS_DIR/SV_kp
d72f4ed71734a2e3df9fa084f666e9b8adaef21bf69bac8952d6d3f970ff7455 $WEIGHTS_DIR/SV_lines
4a289c0e99d47eb595e99679d9d4a2d1def1b4241f9adcbafba44b9ff585ebcd $WEIGHTS_DIR/$RTMW3D
EOF
}

# The project's own files: no public source yet.
private_files() {
    cat <<'EOF'
e225b647dcf1ee917e29b29420d8c0d2eb47c0f542ac3b310579791b89625b77 .runtime/detector/output/yolo-gsr.onnx
7c8c5afd08116a1df715c60eb0915399e1b30a507af3f35f4355762e41638d39 .runtime/ground-tracks/method.json
1271323e43ba97b89155e918b96e836c0e351213708d73b43a3e8fa198257b57 .runtime/heading-flip/method.json
2feee5320bc17c944d7f2ef8f25030a11b560d6a71fc6e84e926a489e4100ae0 .runtime/ball/path-method.json
EOF
}

describe() {
    case "$1" in
    *yolo-gsr.onnx) echo "fine-tuned YOLO11s detector for people and ball (detector_job.py); step 1 of 3 stops without it" ;;
    */ground-tracks/method.json) echo "tracking and smoothing parameters (ground_eval.py); step 2 of 3 stops without it" ;;
    */heading-flip/method.json) echo "heading prior (heading_eval.py fit); step 2 of 3 stops without it" ;;
    */path-method.json) echo "ball-path weights (ball_path.py fit); without it the replay falls back to the older ball tracker" ;;
    esac
}

say() { printf '%s\n' "$*"; }
step() { printf '\n== %s\n' "$*"; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
die() {
    printf 'ERROR: %s\n' "$*" >&2
    exit 1
}
have() { command -v "$1" >/dev/null 2>&1; }

TMP=""
cleanup() { if [ -n "$TMP" ]; then rm -rf "$TMP"; fi; }
trap cleanup 0
trap 'exit 1' HUP INT TERM

cd "$(dirname -- "$0")"
[ -f experiments/console.py ] || die "run this from the repository (experiments/console.py not found)"
ROOT=$(pwd)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/rv-install.XXXXXX")

# --- 1. Tools ---------------------------------------------------------------
step "1/5 Checking tools"
OS=$(uname -s)
ARCH=$(uname -m)
case "$OS" in
Darwin)
    [ "$ARCH" = arm64 ] || die "macOS needs Apple Silicon: PyTorch $TORCH_VERSION has no Intel-Mac build"
    BUILD=mac
    ;;
Linux)
    case "${RV_DEVICE:-}" in
    cpu | cuda) BUILD=$RV_DEVICE ;;
    "")
        if have nvidia-smi && nvidia-smi -L 2>/dev/null | grep -q GPU; then BUILD=cuda; else BUILD=cpu; fi
        ;;
    *) die "RV_DEVICE must be cpu or cuda, not '$RV_DEVICE'" ;;
    esac
    if [ "$ARCH" != x86_64 ]; then
        warn "Linux on $ARCH is untested; ezc3d has no wheel here and needs CMake, SWIG and a C++ compiler to build"
        [ "$BUILD" = cpu ] || die "the CUDA build is set up for x86_64 only; use RV_DEVICE=cpu"
    fi
    ;;
*) die "unsupported system: $OS (macOS or Linux only)" ;;
esac
say "System: $OS $ARCH, PyTorch build: $BUILD"

python_ok='import sys; v = sys.version_info[:3]; sys.exit(not ((3, 12) <= v[:2] <= (3, 14) and v != (3, 14, 1)))'
VENV="$ROOT/.venv"
VPY="$VENV/bin/python"
if [ -x "$VPY" ]; then
    "$VPY" -c "$python_ok" || die ".venv uses $("$VPY" -V 2>&1), outside 3.12-3.14 (or 3.14.1); delete .venv and rerun"
    PY=$VPY
elif [ -e "$VENV" ]; then
    die ".venv exists but has no bin/python; delete .venv and rerun"
elif [ -n "${PYTHON:-}" ]; then
    "$PYTHON" -c "$python_ok" 2>/dev/null || die "PYTHON=$PYTHON is not Python 3.12, 3.13 or 3.14 (3.14.1 excluded)"
    PY=$PYTHON
else
    PY=""
    for candidate in python3.13 python3.12 python3.14 python3; do
        if have "$candidate" && "$candidate" -c "$python_ok" 2>/dev/null; then
            PY=$candidate
            break
        fi
    done
    [ -n "$PY" ] || die "Python 3.12, 3.13 or 3.14 not found (3.14.1 excluded); install one or set PYTHON=/path/to/python3"
fi
say "Python: $("$PY" -V 2>&1) ($(command -v "$PY"))"

for tool in ffmpeg ffprobe; do
    have "$tool" || die "$tool not found. macOS: brew install ffmpeg; Debian/Ubuntu: sudo apt install ffmpeg"
done
ffmpeg -hide_banner -encoders 2>/dev/null | grep -q libx264 ||
    die "this ffmpeg has no libx264 encoder, which the replay video needs"
have git || die "git not found (PnLCalib and MotionBERT are cloned with it)"
have curl || die "curl not found"
say "ffmpeg, ffprobe, git and curl: found"

# --- 2. Python environment --------------------------------------------------
step "2/5 Python environment in .venv"
if [ ! -x "$VPY" ]; then
    if ! "$PY" -m venv "$VENV"; then
        rm -rf "$VENV"
        die "could not create .venv. Debian/Ubuntu: sudo apt install python3-venv (for example python3.12-venv)"
    fi
    say "Created .venv"
fi
MARK="$VENV/rv-build"
if [ -f "$MARK" ] && [ "$(cat "$MARK")" != "$BUILD" ]; then
    die ".venv was set up for the '$(cat "$MARK")' build, not '$BUILD'; delete .venv and rerun to switch"
fi
printf '%s\n' "$BUILD" >"$MARK"
pip_install() { "$VPY" -m pip install --disable-pip-version-check "$@"; }
case "$BUILD" in
mac)
    pip_install -r requirements.txt
    ;;
cpu)
    pip_install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt \
        "torch==$TORCH_VERSION+cpu" "torchvision==$TORCHVISION_VERSION+cpu"
    ;;
cuda)
    # onnxruntime and onnxruntime-gpu install the same module: keep only the GPU one.
    grep -v '^onnxruntime==' requirements.txt >"$TMP/requirements-cuda.txt"
    if "$VPY" -m pip show onnxruntime >/dev/null 2>&1; then
        "$VPY" -m pip uninstall --yes onnxruntime
    fi
    pip_install -r "$TMP/requirements-cuda.txt" "onnxruntime-gpu[cuda,cudnn]==$ORT_VERSION"
    ;;
esac

"$VPY" - "$BUILD" <<'EOF'
import sys

import onnxruntime as ort
import torch

build = sys.argv[1]
where = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
providers = ort.get_available_providers()
print(f"torch {torch.__version__} on {where}; onnxruntime {ort.__version__} with {', '.join(providers)}")
if build == "cuda" and where != "cuda":
    sys.exit("ERROR: PyTorch cannot see the GPU. Delete .venv and rerun with RV_DEVICE=cpu, or fix the NVIDIA driver.")
if where == "cuda" and "CUDAExecutionProvider" not in providers:
    sys.exit("ERROR: PyTorch uses the GPU but ONNX Runtime has no CUDA provider; the pipeline would stop.")
if build == "mac" and "CoreMLExecutionProvider" not in providers:
    print("Note: no CoreML provider, so the pose model will run on the CPU (slower, same output).")
EOF

# sha256 of a file, with the environment's own Python (same on macOS and Linux).
sha256() {
    "$VPY" -c 'import hashlib, sys
with open(sys.argv[1], "rb") as f:
    print(hashlib.file_digest(f, "sha256").hexdigest())' "$1"
}

# download URL PATH SHA256: fetch unless already there, and refuse a wrong file.
download() {
    if [ -f "$2" ]; then
        [ "$(sha256 "$2")" = "$3" ] || die "$2 is not the expected file (sha256 should be $3); delete it and rerun"
        say "ok          $2"
        return 0
    fi
    say "download    $2"
    mkdir -p "$(dirname -- "$2")"
    rm -f "$2.part"
    curl -fL --retry 3 --connect-timeout 30 --progress-bar -o "$2.part" "$1" || die "download failed: $1"
    if [ "$(sha256 "$2.part")" != "$3" ]; then
        rm -f "$2.part"
        die "$1 did not match its sha256 ($3); nothing was installed"
    fi
    mv "$2.part" "$2"
}

# --- 3. Public model files ----------------------------------------------------
step "3/5 Public model files"
# The pipeline fetches PnLCalib (source at a pinned commit, both HRNet weights) and the
# RTMW3D pose model on its own first run; calling the same code now gets that done
# here, where a failed download is easy to retry.
say "PnLCalib source and weights, RTMW3D pose model (clip_gpu.setup) ..."
PYTHONPATH="$ROOT/experiments" "$VPY" -c 'import clip_gpu; clip_gpu.setup()' ||
    die "clip_gpu.setup() failed; rerun install.sh to retry"
got=$(git -C "$PNLCALIB_DIR" rev-parse HEAD 2>/dev/null || echo none)
[ "$got" = "$PNLCALIB_REV" ] ||
    die "$PNLCALIB_DIR is at '$got', not $PNLCALIB_REV (an interrupted clone?); delete it and rerun"
say "ok          $PNLCALIB_DIR (PnLCalib source at $PNLCALIB_REV)"
while read -r want path; do
    [ "$(sha256 "$path")" = "$want" ] || die "$path is not the expected file (sha256 should be $want); delete it and rerun"
    say "ok          $path"
done <<EOF
$(setup_files)
EOF

if [ -f "$MOTIONBERT_DIR/lib/model/DSTformer.py" ]; then
    if [ -e "$MOTIONBERT_DIR/.git" ]; then
        got=$(git -C "$MOTIONBERT_DIR" rev-parse HEAD 2>/dev/null || echo none)
        [ "$got" = "$MOTIONBERT_REV" ] || warn "$MOTIONBERT_DIR is at $got, not the tested $MOTIONBERT_REV"
    fi
    say "ok          $MOTIONBERT_DIR (MotionBERT source)"
elif [ -e "$MOTIONBERT_DIR" ]; then
    die "$MOTIONBERT_DIR exists without lib/model/DSTformer.py; delete it and rerun"
else
    say "clone       $MOTIONBERT_DIR (MotionBERT source)"
    rm -rf "$MOTIONBERT_DIR.part"
    git clone --quiet "$MOTIONBERT_GIT" "$MOTIONBERT_DIR.part"
    git -C "$MOTIONBERT_DIR.part" checkout --quiet "$MOTIONBERT_REV"
    mv "$MOTIONBERT_DIR.part" "$MOTIONBERT_DIR"
fi
download "$MOTIONBERT_URL" "$MOTIONBERT_DIR/$MOTIONBERT_CKPT" "$MOTIONBERT_SHA"
download "$THREE_URL" "$THREE_PATH" "$THREE_SHA"

# --- 4. The project's own files ---------------------------------------------
step "4/5 The project's own files (no public source yet)"
missing() {
    while read -r want path; do
        [ -f "$path" ] || printf '%s %s\n' "$want" "$path"
    done <<EOF
$(private_files)
EOF
}
case "$WEIGHTS_URL" in
"" | PLACEHOLDER*) WEIGHTS_URL="" ;;
esac
if [ -n "$(missing)" ] && [ -z "$WEIGHTS_URL" ]; then
    say "WEIGHTS_URL is not set, so missing files cannot be fetched (list at the end)"
elif [ -n "$(missing)" ]; then
    have tar || die "tar not found"
    say "download    $WEIGHTS_URL"
    curl -fL --retry 3 --connect-timeout 30 --progress-bar -o "$TMP/private.tar.gz" "$WEIGHTS_URL" ||
        die "download failed: $WEIGHTS_URL"
    mkdir "$TMP/private"
    tar -xzf "$TMP/private.tar.gz" -C "$TMP/private" || die "$WEIGHTS_URL is not a readable .tar.gz"
    while read -r want path; do
        found="$TMP/private/$path"
        [ -f "$found" ] || continue
        [ "$(sha256 "$found")" = "$want" ] ||
            die "$path in the archive is not the expected file (sha256 should be $want)"
        mkdir -p "$(dirname -- "$path")"
        cp "$found" "$path.part"
        mv "$path.part" "$path"
        say "installed   $path"
    done <<EOF
$(missing)
EOF
fi
while read -r want path; do
    if [ -f "$path" ]; then
        if [ "$(sha256 "$path")" = "$want" ]; then
            say "ok          $path"
        else
            warn "$path differs from the version the published results were made with"
        fi
    fi
done <<EOF
$(private_files)
EOF
STILL=$(missing)

# --- 5. Check and finish ------------------------------------------------------
step "5/5 Loading the models once"
PYTHONPATH="$ROOT/experiments" "$VPY" - <<'EOF'
import sys
from pathlib import Path

import football_detector
import lift
import onnxruntime as ort
import torch
from clip_gpu import CACHE, POSE, POSE_PROVIDERS, PROVIDER_OPTIONS, default_pose

lift.load("full")
print("ok          MotionBERT (temporal 3D pose)")
# The pose model on the runtime clip_gpu will pick, as clip_gpu.infer() opens it.
where = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
pose = default_pose(where)
provider = POSE_PROVIDERS[pose]
options = ort.SessionOptions()
options.log_severity_level = 3
try:
    session = ort.InferenceSession(
        str(CACHE / POSE.rsplit("/", 1)[-1]),
        options,
        providers=[(provider, PROVIDER_OPTIONS.get(pose, {}))],
    )
    started = session.get_providers()[0]
except Exception as error:
    started = repr(error)
if started != provider:
    hint = " Delete .venv and rerun with RV_DEVICE=cpu." if pose == "cuda" else ""
    sys.exit(f"ERROR: the pose model cannot start on {provider} ({started}).{hint}")
print(f"ok          pose model on {provider}")
if Path(football_detector.WEIGHTS).exists():
    football_detector.load(football_detector.WEIGHTS, POSE_PROVIDERS["cuda" if where == "cuda" else "cpu"])
    print("ok          football detector")
EOF

say ""
if [ -n "$STILL" ]; then
    say "INCOMPLETE: these files have no public source yet and must be provided."
    say "Ask the project's authors for them, then either copy each one to the path shown"
    say "(relative to $ROOT), or rerun with WEIGHTS_URL=<url of the archive>:"
    while read -r want path; do
        say "  $path"
        say "      $(describe "$path")"
        say "      sha256 $want"
    done <<EOF
$STILL
EOF
    say ""
    say "Until then the console starts, but a run stops or falls back as noted for each file."
fi
say "Start the console:"
say "  cd \"$ROOT\" && .venv/bin/python experiments/console.py"
say "then open http://127.0.0.1:8472 and give it a video file on this computer."
say "From a terminal instead:"
say "  .venv/bin/python experiments/console.py run MYCLIP --video match.mp4 --start 12 --seconds 10"
[ -z "$STILL" ] || exit 2
