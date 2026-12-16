"""Run the frozen local M1 fit and gate and seal all 24 RGB predictions before scoring."""

import hashlib
import json
import os
import subprocess
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(".runtime/holdout")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_seal(root=ROOT):
    seal = json.loads((root / "sealed.json").read_text())
    for name, expected in seal["sha256"].items():
        if digest(root / name) != expected:
            raise ValueError(f"Blind prediction artifact changed after sealing: {name}")
    return seal


def main():
    if (ROOT / "sealed.json").exists():
        check_seal()
        print("Existing seal verified.")
        return
    lock = json.loads((ROOT / "lock.json").read_text())
    if digest(ROOT / "kernel/holdout.ipynb") != lock["notebook_sha256"]:
        raise ValueError("Notebook differs from pre-run lock")
    frozen = ROOT / "frozen/experiments"
    for script in frozen.glob("*.py"):
        expected = subprocess.check_output(
            ["git", "show", f"{lock['code_revision']}:experiments/{script.name}"]
        )
        if expected != script.read_bytes():
            raise ValueError(f"Frozen script mismatch: {script}")
    source = Path(".runtime/specialist/PnLCalib")
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if (
        revision != lock["weights"]["PnLCalib"]["source"]
        or subprocess.run(
            ["git", "-C", str(source), "diff", "--quiet", "HEAD"], check=False
        ).returncode
    ):
        raise ValueError("Local PnLCalib checkout differs from the locked revision")
    keys = {f"{r['clip']}/{i:06d}.jpg" for r in lock["holdout"] for i in r["frames"]}
    rgb = ROOT / "frames"
    with zipfile.ZipFile(ROOT / "images.zip") as archive:
        if set(archive.namelist()) != keys:
            raise ValueError("RGB key mismatch")
        for key in keys:
            path = rgb / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.read(key))
    preds = json.loads((ROOT / "predictions.json").read_text())
    if (
        set(preds) != keys
        or set(json.loads((ROOT / "landmarks.json").read_text())) != keys
    ):
        raise ValueError("Model output missing expected Holdout keys")
    env = dict(os.environ, MPLCONFIGDIR=str((ROOT / "mpl").resolve()))
    fit = ROOT / "fit"
    gate = ROOT / "validated"
    subprocess.run(
        [
            sys.executable,
            str(frozen / "specialist_fit.py"),
            "--features",
            str(ROOT / "landmarks.json"),
            "--out",
            str(fit),
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(frozen / "validate_camera.py"),
            "--images",
            str(rgb),
            "--predictions",
            str(ROOT / "predictions.json"),
            "--cameras",
            str(fit / "pnl-homographies.json"),
            "--out",
            str(gate),
        ],
        env=env,
        check=True,
    )
    selected = json.loads((gate / "selected.json").read_text())
    diagnostics = json.loads((gate / "diagnostics.json").read_text())
    positions = {}
    for key, H in selected.items():
        boxes = preds[key]["boxes"]
        projected = []
        if H is not None:
            inv = np.linalg.inv(np.array(H))
            for x1, y1, x2, y2 in boxes:
                xyz = inv @ [(x1 + x2) / 2, y2, 1.0]
                xy = (xyz[:2] / xyz[2]).tolist() if abs(xyz[2]) > 1e-10 else None
                projected.append(xy)
        positions[key] = {
            "source": diagnostics[key]["selected"],
            "reason": diagnostics[key]["reason"],
            "boxes": boxes,
            "foot_xy_m": projected if H is not None else None,
        }
    (ROOT / "positions.json").write_text(json.dumps(positions, allow_nan=False))
    artifacts = [
        ROOT / f
        for f in [
            "lock.json",
            "weights.json",
            "images.zip",
            "landmarks.json",
            "predictions.json",
            "positions.json",
        ]
    ]
    artifacts += (
        list(fit.glob("*.json"))
        + list(gate.glob("*.json"))
        + [rgb / key for key in sorted(keys)]
    )
    seal = {
        "sealed_at_utc": datetime.now(UTC).isoformat(),
        "sha256": {str(p.relative_to(ROOT)): digest(p) for p in artifacts},
    }
    with (ROOT / "sealed.json").open("x") as f:
        json.dump(seal, f, indent=2)
    check_seal()
    print("Verified", len(keys), "sealed frame predictions")


if __name__ == "__main__":
    main()
