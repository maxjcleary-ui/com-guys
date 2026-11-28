"""Run the modular policy against the public engine without HTTP or idle renders."""

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4

TASK = "bolt_to_tray"
ACT_BUDGET = 60


def run_seed(env, policy, seed, steps):
    from rc_engine.schema import encode_obs, parse_action

    env.configure_episode("three_view", steps)
    raw = env.reset(seed)
    episode_id = uuid4().hex
    act_time = 0.0
    calls = 0
    clamped = dict.fromkeys(("tcp_speed", "elbow_speed", "joint_clamp"), 0)
    result = None
    while result is None or not result.done:
        observation = encode_obs(env.spec, env.step_count, raw, 90)
        observation.update(episode_id=episode_id)
        start = perf_counter()
        action = policy.act(observation)
        act_time += perf_counter() - start
        calls += 1
        if act_time >= ACT_BUDGET:
            break
        actions = parse_action(action)
        env.render = False
        try:
            for item in actions:
                result = env.step(item)
                for key in clamped:
                    clamped[key] += result.limits["speed_scaled"][key]
                if result.done:
                    break
        finally:
            env.render = True
        if not result.done:
            raw = env._obs()
    stop = result.limits.get("protective_stop") if result else None
    completed = result is not None and result.success
    return {
        "seed": seed,
        "part": env.task.parts[0].part.shape,
        "completed": completed,
        "Q": result.quality if completed else None,
        "quality_limit": result.quality_limit if completed else None,
        "score": result.score if result else 0.0,
        "end_reason": (
            "protective_stop" if stop else "success" if completed
            else "act_budget_exceeded" if act_time >= ACT_BUDGET else "step_limit"
        ),
        "protective_stop": stop,
        "steps": env.step_count,
        "act_calls": calls,
        "act_seconds_in_process": round(act_time, 4),
        "clamped": clamped,
        "safety_peaks": result.limits["safety_peaks"] if result else {},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True, help="unzipped Reality Check pack")
    parser.add_argument("--weights", type=Path, help="model snapshot; defaults to local modular assets for development")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--steps", type=int, choices=range(1, 1201), default=1200, metavar="1..1200")
    args = parser.parse_args()
    engine = args.pack / "engine"
    if not (engine / "rc_engine" / "embodiment.py").is_file():
        parser.error("--pack must contain engine/rc_engine/embodiment.py")
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "rc_sdk"), str(engine)]
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("RC_RENDER_OFFSAMPLES", "0")
    os.environ["RC_WEIGHTS_DIR"] = str((args.weights or root / "policy" / "modular").resolve())
    from rc_engine.tasks.tabletop import TabletopEnv
    from policy.modular import ModularPolicy

    env = TabletopEnv(TASK)
    policy = ModularPolicy()
    try:
        policy.load()
        for seed in args.seeds:
            print(json.dumps(run_seed(env, policy, seed, args.steps)), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
