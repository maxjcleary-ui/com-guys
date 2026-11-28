"""Capture 20 multi-camera benchmark frames + ground-truth part/fixture poses from pack a4979fc.

Saves live + goal RGB images (left, right, wrist), proprio, instruction, and exact ground-truth
body poses (base frame) for 10 seeds of bolt_to_tray and 10 seeds of bolt_and_nut_to_fixture.
"""
from __future__ import annotations

import base64
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")

import numpy as np
from PIL import Image

PACK_ENGINE = Path(os.environ.get("RC_PACK_ENGINE", "/home/ubuntu/repos/reality-check-contestants/engine"))
sys.path.insert(0, str(PACK_ENGINE))

from rc_engine.cell import BASE_Z  # noqa: E402
from rc_engine.tasks.tabletop import TabletopEnv  # noqa: E402


def save_rgb(arr: np.ndarray, path: Path) -> None:
    Image.fromarray(arr).save(path, quality=92)


def main() -> None:
    out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/ubuntu/benchmark_frames")
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    idx = 0
    for task_id in ("bolt_to_tray", "bolt_and_nut_to_fixture"):
        env = TabletopEnv(task_id)
        for seed in range(10):
            obs = env.reset(seed)
            frame_dir = out_dir / f"{idx:02d}_{task_id}_s{seed}"
            frame_dir.mkdir(parents=True, exist_ok=True)

            for cam, img in obs.images.items():
                save_rgb(img, frame_dir / f"live_{cam}.jpg")
            goal_jpegs = env.spec.episode_goal.jpeg(92)
            for cam, b64 in goal_jpegs.items():
                (frame_dir / f"goal_{cam}.jpg").write_bytes(base64.b64decode(b64))

            # Extract exact ground-truth body poses in robot base frame (world z - BASE_Z)
            m, d = env.model, env.data
            bodies = {}
            for i in range(1, m.nbody):
                name = m.body(i).name
                if any(k in name for k in ("fixture", "bolt", "nut", "washer", "part")):
                    pos_base = d.xpos[i].copy()
                    pos_base[2] -= BASE_Z
                    bodies[name] = {
                        "pos_base": [round(float(x), 5) for x in pos_base],
                        "quat_wxyz": [round(float(x), 5) for x in d.xquat[i]],
                    }

            cams = {}
            for cam in ("left", "right", "wrist"):
                cid = m.camera(cam).id
                cpos = d.cam_xpos[cid].copy()
                cpos[2] -= BASE_Z
                cmat = d.cam_xmat[cid].reshape(3, 3)
                cams[cam] = {
                    "pos_base": [round(float(x), 5) for x in cpos],
                    "rot_mat": [[round(float(v), 5) for v in row] for row in cmat],
                    "fovy": round(float(m.cam_fovy[cid]), 3),
                }

            rec = {
                "idx": idx,
                "dir": frame_dir.name,
                "task_id": task_id,
                "seed": seed,
                "instruction": env.spec.instruction,
                "proprio": {
                    "joint_pos": [round(float(x), 5) for x in obs.joint_pos],
                    "ee_pos": [round(float(x), 5) for x in obs.ee_pos],
                    "ee_quat": [round(float(x), 5) for x in obs.ee_quat],
                    "gripper": round(float(obs.gripper), 4),
                },
                "gt_bodies_base": bodies,
                "cameras_actual_base": cams,
            }
            (frame_dir / "meta.json").write_text(json.dumps(rec, indent=2))
            manifest.append(rec)
            print(f"[{idx+1:02d}/20] {task_id} s={seed} bodies={list(bodies.keys())}", flush=True)
            idx += 1

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Saved {len(manifest)} benchmark frames to {out_dir}")


if __name__ == "__main__":
    main()
