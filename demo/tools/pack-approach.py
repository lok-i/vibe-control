#!/usr/bin/env python3
"""Pack the v9.3 walk source into the browser's compact reference format."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


IL_JOINTS = [
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
    "left_hip_roll_joint", "right_hip_roll_joint", "waist_roll_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_pitch_joint",
    "left_knee_joint", "right_knee_joint", "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint", "left_ankle_pitch_joint",
    "right_ankle_pitch_joint", "left_shoulder_roll_joint",
    "right_shoulder_roll_joint", "left_ankle_roll_joint",
    "right_ankle_roll_joint", "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint", "left_elbow_joint", "right_elbow_joint",
    "left_wrist_roll_joint", "right_wrist_roll_joint",
    "left_wrist_pitch_joint", "right_wrist_pitch_joint",
    "left_wrist_yaw_joint", "right_wrist_yaw_joint",
]


def wrap(angle: float) -> float:
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def yaw(quat: np.ndarray) -> float:
    w, x, y, z = (float(value) for value in quat)
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def write_array(output: Path, name: str, value: np.ndarray, specs: dict) -> None:
    suffix = "u1" if value.dtype == np.uint8 else "f4"
    file = f"{name}.bin"
    packed = np.ascontiguousarray(value, dtype=np.uint8 if suffix == "u1" else "<f4")
    (output / file).write_bytes(packed.tobytes())
    specs[name] = {
        "file": file,
        "dtype": "|u1" if suffix == "u1" else "<f4",
        "shape": list(packed.shape),
        "bytes": int(packed.nbytes),
    }


def update_bundle(assets: Path) -> None:
    files = []
    for path in sorted(assets.rglob("*")):
        if not path.is_file() or path == assets / "bundle.json":
            continue
        data = path.read_bytes()
        files.append({
            "path": path.relative_to(assets).as_posix(),
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        })
    manifest = {
        "schema": "vibe.repose.web-bundle.v1",
        "bytes": sum(item["bytes"] for item in files),
        "files": files,
    }
    (assets / "bundle.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    args = parser.parse_args()

    source = args.source.resolve()
    assets = args.assets.resolve()
    output = assets / "approach"
    output.mkdir(parents=True, exist_ok=True)
    policy = json.loads((assets / "models/policy.manifest.json").read_text())
    mj_joints = policy["action"]["joint_names"]
    if sorted(mj_joints) != sorted(IL_JOINTS) or len(mj_joints) != 29:
        raise RuntimeError("policy and approach joint alphabets differ")
    mj2il = [IL_JOINTS.index(name) for name in mj_joints]

    motion = np.load(source)
    fps = int(motion["fps"][0])
    root_pos = motion["body_pos_w"][:, 0]
    speed = np.zeros(len(root_pos), dtype=np.float32)
    speed[1:] = np.linalg.norm(np.diff(root_pos[:, :2], axis=0), axis=1) * fps
    smooth = np.convolve(speed, np.ones(9, dtype=np.float32) / 9, mode="same")
    moving = np.flatnonzero(smooth >= 0.05)
    if len(moving) < 3:
        raise RuntimeError("walk has no usable moving segment")
    onset, end = int(moving[0]), int(moving[-1])
    seg_n = end - onset
    net = np.zeros(seg_n, dtype=np.float32)
    path = np.zeros(seg_n, dtype=np.float32)
    origin = root_pos[onset]
    for k in range(1, seg_n):
        net[k] = np.linalg.norm(root_pos[onset + k, :2] - origin[:2])
        path[k] = path[k - 1] + np.linalg.norm(
            root_pos[onset + k, :2] - root_pos[onset + k - 1, :2]
        )

    cuts = set()
    goal = 0.10
    while goal <= 0.40 + 1e-6:
        k = 1
        while k + 1 < seg_n and net[k] < goal:
            k += 1
        lo, hi = max(1, k - 4), min(seg_n - 1, k + 5)
        if hi > lo:
            best = min(range(lo, hi), key=lambda j: smooth[onset + j])
            cuts.add(best)
        goal += 0.10

    windows = []
    root_yaw = yaw(motion["body_quat_w"][onset, 0])
    for length in sorted(cuts):
        delta = root_pos[onset + length, :2] - root_pos[onset, :2]
        distance = float(np.linalg.norm(delta))
        travel = wrap(float(np.arctan2(delta[1], delta[0])) - root_yaw)
        if abs(np.degrees(travel)) > 30 or distance + 1e-6 < 0.30:
            continue
        if windows and distance <= windows[-1]["distance"]:
            continue
        windows.append({"end": length, "distance": distance, "travel_from_root": travel})
    if not windows:
        raise RuntimeError("walk produced no safe v9.3 approach windows")

    frames = int(max(window["end"] for window in windows) + 1)
    sl = slice(onset, onset + frames)
    specs: dict[str, dict] = {}
    write_array(output, "joint_pos", motion["joint_pos"][sl][:, mj2il], specs)
    write_array(output, "joint_vel", motion["joint_vel"][sl][:, mj2il], specs)
    write_array(output, "pelvis_quat", motion["body_quat_w"][sl, 0], specs)
    write_array(output, "pelvis_lin_vel", motion["body_lin_vel_w"][sl, 0], specs)
    write_array(output, "pelvis_ang_vel", motion["body_ang_vel_w"][sl, 0], specs)
    write_array(output, "contact", np.zeros((frames, 12), dtype=np.uint8), specs)
    manifest = {
        "schema": "vibe.repose.approach.v1",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "fps": fps,
        "frames": frames,
        "windows": windows,
        "arrays": specs,
    }
    (output / "approach.json").write_text(json.dumps(manifest, indent=2) + "\n")
    update_bundle(assets)
    print(f"packed onset {onset}, {frames} frames, windows "
          + ", ".join(f"{item['distance']:.3f}m" for item in windows))


if __name__ == "__main__":
    main()
