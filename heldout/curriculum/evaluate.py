"""Run paired seeds across the curriculum and the three DR levels."""

import argparse
import importlib
import json
import os
from pathlib import Path
from statistics import mean
from time import perf_counter
from uuid import uuid4

from PIL import Image
from rc_engine.schema import SCHEMA_VERSION, encode_proprio, parse_action

from heldout.scripts.eval_inprocess import CameraFrames

from . import oracle
from .tasks import LiftEnv, load_curriculum

PROFILES = {"none": "nominal", "public": "public", "mock": "eval"}
ACT_BUDGET = 90


def class_actions(env, obs, policy):
    episode_id = uuid4().hex
    elapsed = 0.0
    goal = env.spec.episode_goal.jpeg(90)
    while True:
        request = {"schema_version": SCHEMA_VERSION, "episode_id": episode_id, "step": env.step_count,
                   "task_id": env.spec.policy_task_id(), "instruction": env.spec.sentence(),
                   "images": dict(CameraFrames(env)), "goal": goal, "proprio": encode_proprio(obs)}
        start = perf_counter()
        action = policy.act(request)
        elapsed += perf_counter() - start
        if elapsed >= ACT_BUDGET:
            raise TimeoutError("act_budget")
        for item in parse_action(action):
            obs = yield item


def run_episode(env, task, level, seed, policy=None, screenshots=None):
    env.configure_episode("three_view", 1200)
    env.render = False
    obs = env.reset(seed, {"profile": PROFILES[level]})
    if screenshots:
        Image.fromarray(env._grab(env.data, "right", (640, 360))).save(screenshots / f"{task}_start.jpg")
    rollout = (oracle.actions(env, pick_only=isinstance(env, LiftEnv)) if policy is None
               else class_actions(env, obs, policy))
    result = None
    reason = "policy_exhausted"
    detail = None
    try:
        action = next(rollout)
        while True:
            result = env.step(action)
            if result.done:
                reason = ("success" if result.success else "protective_stop"
                          if "protective_stop" in result.limits else "step_limit")
                break
            action = rollout.send(result.obs)
    except StopIteration:
        pass
    except TimeoutError:
        reason = "act_budget"
    except oracle.MotionError as exc:
        reason, detail = "oracle_error", str(exc)
    finally:
        rollout.close()
    if screenshots:
        Image.fromarray(env._grab(env.data, "right", (640, 360))).save(screenshots / f"{task}_final.jpg")
    return {"task": task, "level": level, "seed": seed, "success": bool(result and result.success),
            "score": result.score if result else 0.0, "progress": result.doneness if result else 0.0,
            "steps": env.step_count, "end": reason, "detail": detail,
            "protective_stop": result.limits.get("protective_stop") if result else None}


def print_summary(rows):
    print("| Task | DR | Success | Mean score | Mean progress |")
    print("| --- | --- | ---: | ---: | ---: |")
    for (task, level), episodes in rows.items():
        successes = sum(row["success"] for row in episodes)
        print(f"| {task} | {level} | {successes}/{len(episodes)} ({successes / len(episodes):.0%}) | "
              f"{mean(row['score'] for row in episodes):.2f} | {mean(row['progress'] for row in episodes):.2f} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", help="subset of curriculum IDs")
    parser.add_argument("--levels", nargs="+", choices=PROFILES, default=list(PROFILES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--policy", help="observation-only policy class as module:Class (default: oracle)")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--out", required=True, type=Path, help="new JSONL results file (never appended)")
    parser.add_argument("--screenshots", type=Path, help="write first seed/level start and finish for screw tasks")
    args = parser.parse_args()
    if args.weights and not args.policy:
        parser.error("--weights needs --policy")
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must contain distinct nonnegative integers")
    os.environ.setdefault("RC_SAFETY_STOP", "enforce")
    catalog, defaults = load_curriculum()
    tasks = args.tasks or defaults
    if set(tasks) - set(defaults):
        parser.error(f"--tasks must use curriculum IDs: {', '.join(defaults)}")
    if len(set(tasks)) != len(tasks) or len(set(args.levels)) != len(args.levels):
        parser.error("--tasks and --levels cannot contain duplicates")
    if args.weights:
        os.environ["RC_WEIGHTS_DIR"] = str(args.weights.resolve())
    factory = None
    if args.policy:
        mod, sep, cls = args.policy.partition(":")
        if not (mod and sep and cls):
            parser.error("--policy must be module:Class")
        factory = getattr(importlib.import_module(mod), cls)
    if args.screenshots:
        args.screenshots.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    grouped = {}
    with args.out.open("x", encoding="utf-8") as output:
        for task in tasks:
            env = catalog.make(task)
            try:
                policy = factory() if factory else None
                if policy is not None:
                    policy.load()
                for level in args.levels:
                    episodes = grouped[task, level] = []
                    for seed in args.seeds:
                        pictures = (args.screenshots if task.startswith("curriculum_screw_")
                                    and level == args.levels[0] and seed == args.seeds[0] else None)
                        row = run_episode(env, task, level, seed, policy, pictures)
                        row["policy"] = args.policy or "oracle"
                        episodes.append(row)
                        output.write(json.dumps(row) + "\n")
                        output.flush()
            finally:
                env.close()
    print_summary(grouped)


if __name__ == "__main__":
    main()
