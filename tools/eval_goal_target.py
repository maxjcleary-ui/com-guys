"""Compare the tray placement target (old blob average vs fixture perception) with ground truth.

For each seed, resets the engine, runs the step-0 locate pass, and reports the placement
target XY error (mm) against the engine's true tray-seat pose plus the fixture yaw error.
Also writes an overlay PNG on the left side view: true seat (green), fixture-derived target
(blue), blob-derived target (red).

    MUJOCO_GL=osmesa PYTHONPATH=.:<com-guys> .venv/bin/python <com-guys>/tools/eval_goal_target.py \
        --seeds 0-9 --overlays out_dir
"""
import argparse
import base64
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import numpy as np
from rc_engine.cell import BASE_Z
from rc_engine.schema import encode_obs
from rc_engine.tasks.tabletop import TabletopEnv

from policy.baseline import SIDE_CAMERAS, BaselinePolicy, _decode, _metal_regions, TRAY_LOCAL
from policy.fixture_perception import estimate_scene
from policy.kin import SIDE_FOVY, TABLE_Z, pixel_rays, rays_to_plane


def blob_goal_xy(obs) -> np.ndarray | None:
    """The pre-change target: area-weighted mean of changed blobs near the nominal tray."""
    rows = []
    nominal = np.array([0.60, 0.08])
    for view, (cam_pos, cam_rot) in SIDE_CAMERAS.items():
        live, goal = _decode(obs["images"][view]), _decode(obs["goal"][view])
        changed = (cv2.absdiff(live, goal).max(axis=2) > 35).astype(np.uint8) * 255
        changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(changed, connectivity=8)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < 25:
                continue
            v, u = np.nonzero(labels == i)
            px = np.stack([u, v], axis=1).astype(float)
            points = rays_to_plane(cam_pos, pixel_rays(px, cam_rot, SIDE_FOVY), TABLE_Z + 0.02)
            xy = np.median(points[:, :2], axis=0)
            if 0.10 <= xy[0] <= 0.95 and -0.65 <= xy[1] <= 0.45 and np.linalg.norm(xy - nominal) < 0.18:
                rows.append((float(stats[i, cv2.CC_STAT_AREA]), xy))
    if not rows:
        return None
    areas, points = zip(*rows)
    return np.average(points, axis=0, weights=areas)


def project(xy: np.ndarray, cam_pos: np.ndarray, cam_rot: np.ndarray) -> tuple[int, int]:
    local = (np.array([xy[0], xy[1], TABLE_Z + 0.02]) - cam_pos) @ cam_rot
    f = 180.0 / math.tan(math.radians(SIDE_FOVY / 2))
    return int(320 - f * local[0] / local[2]), int(180 + f * local[1] / local[2])


def angle_err(a: float, b: float) -> float:
    return math.degrees(abs((a - b + math.pi) % math.tau - math.pi))


def run(env, policy, seed: int, overlay_dir: Path | None) -> dict:
    raw = env.reset(seed)
    obs = encode_obs(env.spec, 0, raw, 90) | {"episode_id": f"goal-{seed}"}
    goal = env.task.goals[0]
    true_xy = env.seated_pose(goal)[0][:2]
    true_yaw = env.fixture_pose.yaw
    policy.debug = {}
    located = policy._locate_from_side_views(obs)
    blob = blob_goal_xy(obs)
    scene = estimate_scene(obs, policy.arm)
    fixture = scene.fixture
    row = {
        "seed": seed,
        "instruction": env.spec.sentence(),
        "part": goal.part,
        "located": located,
        "goal_source": policy.debug.get("goal_source"),
        "true_seat_xy": true_xy.tolist(),
        "fixture": None,
        "new_err_mm": None,
        "blob_xy": None if blob is None else blob.tolist(),
        "blob_err_mm": None if blob is None else round(float(np.linalg.norm(blob - true_xy) * 1000), 1),
    }
    if fixture is not None:
        row["fixture"] = {
            "xy_err_mm": round(float(np.linalg.norm(fixture.xy - np.array([env.fixture_pose.x, env.fixture_pose.y])) * 1000), 1),
            "yaw_err_deg": round(angle_err(fixture.yaw, true_yaw), 2),
            "iou": round(fixture.silhouette_iou, 3),
        }
        if located:
            row["new_err_mm"] = round(float(np.linalg.norm(policy.goal_xy - true_xy) * 1000), 1)
    if overlay_dir is not None:
        left = _decode(obs["goal"]["left"]).copy()
        cam_pos, cam_rot = SIDE_CAMERAS["left"]
        marks = [(true_xy, (0, 220, 0), "true")]
        if fixture is not None and located:
            marks.append((policy.goal_xy, (255, 0, 0), "fixture"))
        if blob is not None:
            marks.append((blob, (0, 0, 255), "blob"))
        for xy, colour, name in marks:
            px = project(np.asarray(xy), cam_pos, cam_rot)
            cv2.drawMarker(left, px, colour, cv2.MARKER_TILTED_CROSS, 26, 2)
            cv2.putText(left, name, (px[0] + 6, px[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)
        path = overlay_dir / f"goal_target_s{seed}.png"
        cv2.imwrite(str(path), left)
        row["overlay"] = str(path)
    return row


def seeds(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", default="bolt_to_tray")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--overlays", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.overlays:
        args.overlays.mkdir(parents=True, exist_ok=True)
    policy = BaselinePolicy()
    policy.load()
    env = TabletopEnv(args.task)
    rows = []
    try:
        for seed in seeds(args.seeds):
            row = run(env, policy, seed, args.overlays)
            rows.append(row)
            f = row["fixture"] or {}
            print(f"seed {seed:3d}  located={row['located']}  src={row['goal_source']}  "
                  f"new_err={row['new_err_mm']} mm  blob_err={row['blob_err_mm']} mm  "
                  f"fixture_xy_err={f.get('xy_err_mm')} mm  yaw_err={f.get('yaw_err_deg')} deg  "
                  f"iou={f.get('iou')}", flush=True)
    finally:
        env.close()
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    sys.exit(main())
