"""Compare step-zero RGB fixture perception against public engine poses."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
from rc_engine.schema import encode_obs
from rc_engine.tasks.tabletop import TabletopEnv

from policy.fixture_perception import estimate_scene
from policy.kin import Arm


def angle_error(a: float, b: float, period: float = math.tau) -> float:
    return math.degrees(abs((a - b + period / 2) % period - period / 2))


def mm(a, b) -> float:
    return round(float(np.linalg.norm(np.asarray(a) - b) * 1000), 1)


def evaluate(env: TabletopEnv, arm: Arm, seed: int) -> dict:
    raw = env.reset(seed)
    scene = estimate_scene(encode_obs(env.spec, 0, raw, 90), arm)
    row = {"seed": seed, "fixture": None, "parts": {}}
    if scene.fixture is not None:
        fit = scene.fixture
        pose = env.fixture_pose
        targets = {goal.seat: env.seated_pose(goal)[0][:2] for goal in env.task.goals}
        row["fixture"] = {
            "xy_mm": mm(fit.xy, (pose.x, pose.y)),
            "yaw_deg": round(angle_error(fit.yaw, pose.yaw), 1),
            "bore_xy_mm": mm(fit.bore_m16, targets["bore_m16"]),
            "pocket_xy_mm": mm(fit.hex_m30, targets["hex_m30"]),
            "pocket_yaw_deg": round(angle_error(fit.pocket_yaw, env.seats["hex_m30"].flat_normal_yaw, math.pi / 3), 1),
            "silhouette_iou": round(fit.silhouette_iou, 3),
        }
    for name in ("small_bolt", "large_bolt", "nut"):
        xyz, rot = env.part_pose(name)
        if name == "nut":
            truth = "on_edge" if abs(rot[2, 2]) < 0.5 else "lying"
            axis = rot[:, 2] if truth == "on_edge" else rot[:, 0]
        else:
            truth = "leaning" if abs(rot[2, 0]) > 0.5 else "lying"
            axis = rot[:, 0]
        estimate = scene.parts.get(name)
        result = {"truth": truth, "pose": None, "xy_mm": None, "axis_deg": None}
        if estimate is not None:
            result.update(pose=estimate.pose, xy_mm=mm(estimate.xy, xyz[:2]))
            if estimate.pose == truth:
                if name == "nut" and truth == "lying":
                    a, b = (math.atan2(v[1], v[0]) for v in (estimate.axis, axis))
                    err = angle_error(a, b, math.pi / 3)
                else:
                    err = math.degrees(math.acos(float(np.clip(abs(estimate.axis @ axis), 0, 1))))
                result["axis_deg"] = round(err, 1)
        row["parts"][name] = result
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    env = TabletopEnv("bolt_and_nut_to_fixture")
    arm = Arm()
    try:
        rows = [evaluate(env, arm, seed) for seed in range(args.start, args.start + args.count)]
    finally:
        env.close()
    print("seed | fixture xy/yaw | bore xy | pocket xy/yaw | small bolt xy/axis | large bolt xy/axis | nut xy/axis")
    print("       (mm / degrees; ! marks a pose mismatch)")
    for row in rows:
        f = row["fixture"]
        fixture = (f'{f["xy_mm"]}/{f["yaw_deg"]} | {f["bore_xy_mm"]} | '
                   f'{f["pocket_xy_mm"]}/{f["pocket_yaw_deg"]}') if f else "missing | - | -"
        parts = " | ".join(
            f'{p["xy_mm"]}/{p["axis_deg"]} {p["pose"]}{"!" if p["pose"] != p["truth"] else ""}'
            for p in row["parts"].values()
        )
        print(f'{row["seed"]:4} | {fixture} | {parts}')
    if args.out:
        args.out.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
