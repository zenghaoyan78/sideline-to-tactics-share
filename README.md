# Sideline-to-Tactics

ECE 472 Robotic Vision final project. One football video from a sideline broadcast camera
goes in; a 3D tactical replay comes out. Each frame is calibrated to the pitch, people and
the ball are detected and placed on the ground, tracks are smoothed over time, near players
get a 3D pose and a facing direction, and everything is shown in a Three.js replay next to
the original video. Website with a demo: <https://zenghaoyan78.github.io/sideline-to-tactics-site/>

This repository is the code for the final demo only. All code is in `experiments/`.

## How one frame flows

| Module | What it does | Hands over | Main files |
|---|---|---|---|
| M0 ingest | Reads a video (or a dataset clip) into numbered RGB frames with source timing; the console takes uploads | numbered RGB frames + timing | `console.py`, `console.html`, `demo_inputs.py` |
| M1 camera & people | Per frame: fine-tuned YOLO11s finds people and the ball; PnLCalib HRNets find pitch keypoints and lines; the calibration is solved and gated (accepted, recovered from a subset, or refused) | per-frame JSON: boxes + gated image-to-pitch homography | `clip_gpu.py`, `football_detector.py`, `m1_final.py`, `chalk_features.py`, `match_local.py`, `frame_inference.py` |
| Time layer | One camera position for the whole clip, calibration chained along background optical flow, boxes linked into tracks, gaps bridged, RTS smoothing, kit colours and roles | smoothed ground tracks with team/role | `fixed_camera.py`, `ground_tracks.py`, `conserve.py`, `team_colors.py`, `posture.py` |
| M2 pose & facing | RTMW3D 2D keypoints per box; heading from torso width and nose, front/back flips settled along the track; MotionBERT lifts near players' keypoint sequences to 3D | per-player 3D joints + heading | `frame_inference.py`, `match_pose.py`, `facing.py`, `heading_flip.py`, `lift.py`, `pose_smooth.py` |
| M3 scene & viewer | Builds continuous display frames, solves the ball path, packages video + scene into a replay page | `scene.json` + replay page (works from a file URL) | `demo_scene.py`, `ball_path.py`, `ball_seek.py`, `ball_track.py`, `ball_flight.py`, `demo_page.py`, `demo_player.html`, `demo_player.js`, `scene_snapshot.py` |
| M4 evaluation | Scores calibration, positions, detector and pose against SoccerNet-GSR labels; parameters are chosen on one clip and reported on the rest, blind sets are sealed first | metrics and the fitted parameter files | `ground_eval.py`, `detector_eval.py`, `temporal_eval.py`, `holdout_seal.py`, `holdout_score.py`, `pose_benchmark_eval.py`, `dev_report.py`, `calibration_audit.py` |

The remaining files in `experiments/` are imported by these (helpers, data adapters, older
experiments whose functions the pipeline still uses).

## Where each slide's idea lives

| Topic | Files |
|---|---|
| Camera calibration and the gate | `clip_gpu.py` (`infer`), `m1_final.py`, `chalk_features.py`, `subset_calibration.py` |
| Fixed camera + flow consensus | `fixed_camera.py`, `ground_tracks.py` (`flow`, `consensus`) |
| The football detector | `football_detector.py` (inference), `detector_eval.py` (threshold choice) |
| Kit colours and referee/keeper roles | `team_colors.py` |
| Tracking, smoothing and gap bridging | `ground_tracks.py` (linking, RTS smoothing), `conserve.py` (gap bridging) |
| Heading / facing | `facing.py`, `heading_flip.py` |
| MotionBERT 3D pose | `lift.py`, `pose_smooth.py` |
| Ball path and in-air arcs | `ball_seek.py`, `ball_path.py`, `ball_track.py`, `ball_flight.py` |
| The replay viewer | `demo_page.py`, `demo_player.html`, `demo_player.js` |
| Local console with upload and exports | `console.py`, `console.html` |
| Camera-move video | `camera_move.cjs` (Node, playwright-core and Chrome) |

## Run it

macOS on Apple Silicon or Linux x86_64, Python 3.12 to 3.14, ffmpeg, git and curl.

```sh
sh install.sh
.venv/bin/python experiments/console.py
```

Then open <http://127.0.0.1:8472> and drop in a video (MP4, MOV, MKV, AVI or WebM).
Processing runs on your own machine.

`install.sh` downloads the public model files (about 1.1 GB) and checks their sha256.
Four files are not public yet: the fine-tuned detector `yolo-gsr.onnx` and three small
parameter files. Ask the team for them; [MODELS.md](MODELS.md) lists every file, its path,
size, checksum and how to install it. Without them the console starts but a run stops.

## Licences

- Our code in this repository: by the project team, for ECE 472.
- PnLCalib (pitch calibration code, cloned at install): GPL-2.0-or-later; its weights CC BY 4.0.
- MotionBERT: Apache-2.0. The checkpoint used was trained on Human3.6M, whose licence covers
  non-commercial research only.
- The YOLO11s detector fine-tune: AGPL-3.0, as a model trained from Ultralytics' weights.
- three.js: MIT.
- RTMW3D pose model (ONNX export of OpenMMLab MMPose): Apache-2.0.

Details and sources are in [MODELS.md](MODELS.md).
