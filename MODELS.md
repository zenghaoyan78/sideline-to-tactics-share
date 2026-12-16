# Model files and other files not in Git

The local console (`experiments/console.py`) needs eleven things that are not in Git. Seven
come from public sources. Four exist only on the authors' machine: the fine-tuned detector
and three small parameter files. `sh install.sh` downloads the public ones to the paths the
code reads, checks their sha256, and lists anything that is still missing.

The list was checked by running the whole console pipeline (`console.py run` on an 8-second
1080p clip, with pose) in an empty folder. That folder held only the code from Git and the
files below. The run finished, and it read nothing else under `.runtime/`.

## Required files

Paths are relative to the repository root.

| Path | Size | What it is | Source | Licence | How it gets there |
|---|---|---|---|---|---|
| `.runtime/specialist/PnLCalib/` | 75 MB (git clone) | PnLCalib source: HRNet definitions, `config/hrnetv2_w48*.yaml`, the calibration solver. Pinned to commit `42088864170f75ea02e76d20e9a9a1db59edb3e3` | [github.com/mguti97/PnLCalib](https://github.com/mguti97/PnLCalib) | GPL-2.0-or-later | Automatic: `clip_gpu.setup()` clones it on the first run, and install.sh calls that function |
| `.runtime/m2-match/weights/SV_kp` | 265.0 MB | PnLCalib pitch-keypoint HRNet | [PnLCalib release v1.0.0](https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_kp) | CC BY 4.0 | Automatic (`clip_gpu.setup()`) |
| `.runtime/m2-match/weights/SV_lines` | 264.9 MB | PnLCalib pitch-line HRNet | [PnLCalib release v1.0.0](https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_lines) | CC BY 4.0 | Automatic (`clip_gpu.setup()`) |
| `.runtime/m2-match/weights/rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx` | 369.3 MB | RTMW3D-x person pose model (2D keypoints and per-frame depth), ONNX | [Hugging Face Soykaf/RTMW3D-x](https://huggingface.co/Soykaf/RTMW3D-x/resolve/main/onnx/rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx), an ONNX export of OpenMMLab MMPose's RTMW3D | Apache-2.0 | Automatic (`clip_gpu.setup()`, URL in `frame_inference.POSE`) |
| `.runtime/motionbert/` | under 1 MB (git clone) | MotionBERT source. Only `lib/model/DSTformer.py` and `lib/model/drop.py` are used. Pinned to commit `705d3a95354db8bdb696b3492e47a3b5537174ff` | [github.com/Walter0807/MotionBERT](https://github.com/Walter0807/MotionBERT) | Apache-2.0 | install.sh (the code expects it to exist already) |
| `.runtime/motionbert/checkpoint/pose3d/FT_MB_release_MB_ft_h36m/best_epoch.bin` | 170.0 MB | MotionBERT (full), fine-tuned on Human3.6M: the temporal 3D pose lifter | [Hugging Face walterzhu/MotionBERT](https://huggingface.co/walterzhu/MotionBERT/resolve/370a9196aa3c89198b134c82476143b01c0fb32c/checkpoint/pose3d/FT_MB_release_MB_ft_h36m/best_epoch.bin) (the authors' page) | Apache-2.0 (the repository's licence). It was trained on Human3.6M, whose own licence covers non-commercial research only | install.sh |
| `.runtime/m3/vendor/three.min.js` | 0.67 MB | three.js r160.1, used by the replay page | [jsDelivr three@0.160.1](https://cdn.jsdelivr.net/npm/three@0.160.1/build/three.min.js) | MIT | install.sh (URL and sha256 from `scene_snapshot.py`) |
| `.runtime/detector/output/yolo-gsr.onnx` | 38.2 MB | The project's football detector: YOLO11s fine-tuned on the SoccerNet-GSR 2024 training split by `detector_job.py` on Kaggle. Finds people and the ball | **Only on the authors' machine** | AGPL-3.0 if published: it is a fine-tune of Ultralytics' `yolo11s.pt`. The training data is tagged GPL-3.0 on Hugging Face | **Must be provided** (see below) |
| `.runtime/ground-tracks/method.json` | 49.6 KB | Tracking and smoothing settings chosen by `ground_eval.py`. The console reads only `window`, `tau`, `gap` and `filter`; the rest is the fitting record | **Only on the authors' machine** | The project's own | **Must be provided** |
| `.runtime/heading-flip/method.json` | 31.1 KB | Heading prior chosen by `heading_eval.py fit`. The console reads only `chosen.v3` | **Only on the authors' machine** | The project's own | **Must be provided** |
| `.runtime/ball/path-method.json` | 196 B | Ball-path candidate mode and weights chosen by `ball_path.py fit` | **Only on the authors' machine** | The project's own | **Must be provided** |

When the console is missing these files:

- Without `yolo-gsr.onnx`, step 1 of 3 (inference) stops.
- Without either `method.json`, step 2 of 3 (tracks, teams, headings) stops.
- Without `path-method.json` the run finishes, but the ball is placed by the older tracker
  instead of the whole-clip path.

### Checksums (sha256)

install.sh checks every file against these. The SV_kp, SV_lines, RTMW3D and yolo-gsr
hashes match those recorded in every `run.json` the pipeline has written. The three.js hash
is the `DIGEST` in `scene_snapshot.py`. The MotionBERT and RTMW3D hashes also match Hugging
Face's own records.

```
7ea78fa76aaf94976a8eca428d6e3c59697a93430cba1a4603e20284b61f5113  .runtime/m2-match/weights/SV_kp
d72f4ed71734a2e3df9fa084f666e9b8adaef21bf69bac8952d6d3f970ff7455  .runtime/m2-match/weights/SV_lines
4a289c0e99d47eb595e99679d9d4a2d1def1b4241f9adcbafba44b9ff585ebcd  .runtime/m2-match/weights/rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx
597c708bd585646cc6961df057ef73634edb83a4d5c1155d98a4cc0c04e81b98  .runtime/motionbert/checkpoint/pose3d/FT_MB_release_MB_ft_h36m/best_epoch.bin
170c6789f43217c96b3170f4b42fafe135de7f7cd48497a4218f9757ee1d49fa  .runtime/m3/vendor/three.min.js
e225b647dcf1ee917e29b29420d8c0d2eb47c0f542ac3b310579791b89625b77  .runtime/detector/output/yolo-gsr.onnx
7c8c5afd08116a1df715c60eb0915399e1b30a507af3f35f4355762e41638d39  .runtime/ground-tracks/method.json
1271323e43ba97b89155e918b96e836c0e351213708d73b43a3e8fa198257b57  .runtime/heading-flip/method.json
2feee5320bc17c944d7f2ef8f25030a11b560d6a71fc6e84e926a489e4100ae0  .runtime/ball/path-method.json
```

## Providing the project's own files

install.sh takes the four files as one archive from `WEIGHTS_URL`. Until they have a
public home, make the archive on the authors' machine, from the repository root
(`COPYFILE_DISABLE=1` keeps macOS metadata out of it):

```sh
COPYFILE_DISABLE=1 tar -czf rv-private-files.tar.gz \
  .runtime/detector/output/yolo-gsr.onnx \
  .runtime/ground-tracks/method.json \
  .runtime/heading-flip/method.json \
  .runtime/ball/path-method.json
```

The archive is about 33 MB. The recipient then runs one of:

```sh
WEIGHTS_URL=https://example.org/rv-private-files.tar.gz sh install.sh
WEIGHTS_URL=file:///full/path/to/rv-private-files.tar.gz sh install.sh
```

Once the archive has a permanent URL, put it in place of the placeholder on the
`WEIGHTS_URL=` line near the top of install.sh. Before publishing the detector, note that
Ultralytics licenses YOLO11, and models trained from its weights, under AGPL-3.0.

## Not needed by the console

The rest of `.runtime/` comes from experiments, evaluation and Kaggle jobs, and the console
never reads it. That includes the SoccerNet-GSR frames and labels, `detector/output/yolo-gsr.pt`,
`frcnn-gsr.pth` and `yolo11s.pt`, the ball-only detectors in `ball-local/` and `ball-job/`,
the torchvision Faster R-CNN weights in `m2-match/weights/checkpoints/`, and the
MotionBERT lite checkpoint. `.runtime/venv` is the authors' own environment. install.sh
builds a separate `.venv` and never touches it.

## Where the console writes

- Each clip goes to `.runtime/continuous/<clip>/`: frames, per-frame model output,
  `scene.json`, `original.mp4`.
- The replay page is `.runtime/continuous/index.html`.
- Ball candidates go to `.runtime/ball/<clip>-full.json`, and limb tracks to
  `.runtime/pose-smooth/<clip>-tracks.json`.

## Software and platforms

- Python 3.12 to 3.14 (3.14.1 excepted). The pinned versions in `requirements.txt` are the
  authors' Python 3.13 environment, limited to what the console imports. numpy 2.5,
  scipy 1.18 and networkx 3.7 need 3.12 or newer.
- ffmpeg and ffprobe with the libx264 encoder (the replay video), git (clones), and curl.
- macOS: Apple Silicon only, because PyTorch 2.14 has no Intel-Mac build. The pitch HRNets
  run on the Apple GPU (MPS). The pose model runs through ONNX Runtime's CoreML provider,
  which comes with the standard macOS `onnxruntime` wheel. The detector and MotionBERT run
  on the CPU.
- Linux x86_64 (glibc 2.28 or newer):
  - Without an NVIDIA GPU, install.sh installs PyTorch's CPU-only wheels.
  - With one, it installs PyPI's CUDA 13 PyTorch and `onnxruntime-gpu`. When PyTorch sees
    a GPU, the pipeline requires ONNX Runtime's CUDA provider, and plain `onnxruntime`
    would make it stop.
  - The CUDA install path has been checked only by a pip dry run. install.sh therefore
    starts a CUDA session at the end and stops with a clear message if that fails.
  - `RV_DEVICE=cpu` forces the CPU build.
- Linux ARM: untested. `ezc3d` (imported but unused on this path) has no wheel there and
  must build from source.
