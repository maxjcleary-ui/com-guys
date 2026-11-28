"""Run the policy on engine episodes in-process; report success rate and the stage each failure happened at.

Uses the contestant pack's engine directly (same physics, limits and protective stop as practice), so it can
read ground truth for diagnosis. The policy still only gets the /act observation: RGB, goal views, proprio.

    cd $RC_PACK_DIR/engine && uv sync && uv pip install "opencv-python-headless<4.14" imageio imageio-ffmpeg
    MUJOCO_GL=egl PYTHONPATH=.:<com-guys>:<com-guys>/rc_sdk .venv/bin/python <com-guys>/tools/run_episodes.py \
        --task bolt_to_tray --seeds 0-9 [--video out_dir] [--policy policy.baseline:BaselinePolicy]

Failure stages: detect (part not found, or located > 3 cm off), grasp (part never lifted), carry (lifted but
dropped outside the tray), place (reached the tray region but the goal is not met), protective_stop (safety
limit; names the limit), and the policy's own stage when it gave up.
"""
import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ["RC_SAFETY_STOP"] = "enforce"

import numpy as np
from rc_engine.cell import BASE_Z
from rc_engine.schema import encode_obs, parse_action
from rc_engine.tasks.tabletop import TabletopEnv


def seeds(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def frame(images: dict, text: str) -> np.ndarray:
    import cv2

    row = np.concatenate([images["left"], images["right"], images["wrist"]], axis=1)
    row = np.ascontiguousarray(row)
    cv2.putText(row, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    return row


def run(env: TabletopEnv, policy, task: str, seed: int, video: Path | None) -> dict:
    raw = env.reset(seed)
    goal = env.task.goals[0]
    part = goal.part
    start = env.part_pose(part)[0].copy()
    writer = None
    if video:
        import imageio

        writer = imageio.get_writer(str(video / f"{task}_s{seed}.mp4"), fps=20, macro_block_size=None)
    lifted, done, result, act_s = 0.0, False, None, 0.0
    episode = f"{task}-{seed}"
    while not done:
        obs = encode_obs(env.spec, env.step_count, raw, 90) | {"episode_id": episode}
        t = time.perf_counter()
        action = policy.act(obs)
        act_s += time.perf_counter() - t
        actions = parse_action(action)
        for i, a in enumerate(actions):
            env.render = bool(writer) or i == len(actions) - 1
            result = env.step(a)
            raw, done = result.obs, result.done
            lifted = max(lifted, float(env.part_pose(part)[0][2] - start[2]))
            if writer:
                writer.append_data(frame(raw.images, f"{task} seed {seed}  step {env.step_count}  {policy.stage}"))
            if done:
                break
    env.render = True
    if writer:
        writer.close()
    state = env.evaluate().goals[0] if hasattr(env.evaluate(), "goals") else None
    debug = getattr(policy, "debug", {})
    stop = (result.limits or {}).get("protective_stop")
    located = debug.get("part_xy") or debug.get("part_xy_home")
    err = float(np.linalg.norm(np.array(located) - start[:2])) if located else None
    if result.success:
        stage = "success"
    elif stop:
        stage = f"protective_stop ({stop['limit']} during {policy.stage})"
    elif err is None or err > 0.03:
        stage = "detect"
    elif lifted < 0.05:
        stage = "grasp"
    elif state is not None and not state.pose_ok:
        stage = "carry"
    else:
        stage = "place"
    return {"task": task, "seed": seed, "instruction": env.spec.sentence(), "success": bool(result.success),
            "score": round(float(result.score), 3), "steps": env.step_count, "stage": stage,
            "policy_stage": policy.stage, "locate_err_mm": None if err is None else round(err * 1000, 1),
            "lifted_mm": round(lifted * 1000), "act_seconds": round(act_s, 2),
            "start_z_mm": round(float(start[2] - BASE_Z + 0.187) * 1000), "debug": debug}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="bolt_to_tray")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--policy", default="policy.baseline:BaselinePolicy")
    ap.add_argument("--video", type=Path, help="directory for one MP4 per episode (left | right | wrist)")
    ap.add_argument("--out", type=Path, help="write the per-episode results as JSON")
    args = ap.parse_args()
    module, _, attr = args.policy.partition(":")
    policy = getattr(importlib.import_module(module), attr)()
    policy.load()
    if args.video:
        args.video.mkdir(parents=True, exist_ok=True)
    env = TabletopEnv(args.task)
    rows = []
    for seed in seeds(args.seeds):
        row = run(env, policy, args.task, seed, args.video)
        rows.append(row)
        print(f"seed {seed:3d}  {row['stage']:<40} score {row['score']:.2f}  steps {row['steps']:4d}  "
              f"locate err {row['locate_err_mm']} mm  lifted {row['lifted_mm']} mm  {row['instruction']}", flush=True)
    wins = sum(r["success"] for r in rows)
    print(f"\nsuccess {wins}/{len(rows)} ({100 * wins / len(rows):.0f}%)  mean score "
          f"{np.mean([r['score'] for r in rows]):.2f}")
    stages: dict[str, int] = {}
    for r in rows:
        if not r["success"]:
            stages[r["stage"]] = stages.get(r["stage"], 0) + 1
    for stage, n in sorted(stages.items(), key=lambda kv: -kv[1]):
        print(f"  failed at {stage}: {n}")
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    sys.exit(main())
