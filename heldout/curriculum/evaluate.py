"""Run paired seeds across the curriculum and its DR levels."""

import argparse
import importlib
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from multiprocessing import get_context
from pathlib import Path
from statistics import mean
from time import perf_counter
from uuid import uuid4

from PIL import Image
from rc_engine.schema import SCHEMA_VERSION, encode_proprio, parse_action

from heldout.scripts.eval_inprocess import CameraFrames

from . import oracle, stress
from .diagnostics import Diagnostics
from .tasks import LiftEnv, load_curriculum

PROFILES = {"none": "nominal", "public": "public", "mock": "eval", "hard": "eval"}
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


def run_episode(env, task, level, seed, policy=None, screenshots=None, oracle_mode="legacy",
                frame_stride=None):
    env.configure_episode("three_view", 1200)
    env.render = False
    obs = env.reset(seed, {"profile": PROFILES[level.split("/")[0]]})
    prefix = f"{task}_{level.replace('/', '-')}_s{seed}"
    diagnostics = Diagnostics(env, screenshots, prefix) if policy is None else None
    frames = screenshots / prefix if screenshots and frame_stride else None
    frame_index = 0

    def save_frame():
        nonlocal frame_index
        Image.fromarray(env._grab(env.data, "right", (640, 360))).save(frames / f"{frame_index:04d}.jpg")
        frame_index += 1

    if frames:
        frames.mkdir()
        save_frame()
    if screenshots:
        Image.fromarray(env._grab(env.data, "right", (640, 360))).save(screenshots / f"{prefix}_start.jpg")
    rollout = (oracle.actions(env, pick_only=isinstance(env, LiftEnv), note=diagnostics.note,
                              oracle_mode=oracle_mode) if diagnostics
               else class_actions(env, obs, policy))
    result = None
    reason = "policy_exhausted"
    detail = None
    try:
        action = next(rollout)
        while True:
            result = env.step(action)
            if diagnostics:
                diagnostics.step()
            if frames and env.step_count % frame_stride == 0:
                save_frame()
            if result.done:
                reason = ("success" if result.success else "protective_stop"
                          if "protective_stop" in result.limits else "step_limit")
                break
            action = rollout.send(result.obs)
    except StopIteration:
        pass
    except TimeoutError:
        reason = "act_budget"
    except oracle.ClearanceError as exc:
        reason, detail = "planner_blocked", str(exc)
    except oracle.GraspError as exc:
        reason, detail = "grasp_miss", str(exc)
    except oracle.SetdownError as exc:
        reason, detail = "regrasp_setdown", str(exc)
    except oracle.MotionError as exc:
        reason, detail = "oracle_error", str(exc)
    finally:
        rollout.close()
    if frames and env.step_count % frame_stride:
        save_frame()
    if screenshots:
        Image.fromarray(env._grab(env.data, "right", (640, 360))).save(screenshots / f"{prefix}_final.jpg")
    stop = result.limits.get("protective_stop") if result else None
    if diagnostics:
        diagnostics.capture()
        failure = diagnostics.classify(reason, stop)
    else:
        failure = (None if reason == "success" else f"protective_stop:{stop['limit']}" if stop
                   else "timeout" if reason in ("act_budget", "step_limit") else "unclassified")
    return {"task": task, "level": level, "seed": seed, "success": bool(result and result.success),
            "score": result.score if result else 0.0, "progress": result.doneness if result else 0.0,
            "steps": env.step_count, "end": reason, "detail": detail,
            "protective_stop": stop, "failure": failure, "trace": diagnostics.trace if diagnostics else [],
            "part_stats": diagnostics.parts if diagnostics else {}, "clutter_count": len(env.active_clutter),
            "protective_stop_enforced": env.enforce_safety_stop}


def print_summary(rows):
    print("| Task | DR | Success | Mean score | Mean progress | Failures |")
    print("| --- | --- | ---: | ---: | ---: | --- |")
    for (task, level), episodes in rows.items():
        successes = sum(row["success"] for row in episodes)
        failures = Counter(row["failure"] for row in episodes if row["failure"])
        breakdown = ", ".join(f"{name}={count}" for name, count in sorted(failures.items())) or "—"
        print(f"| {task} | {level} | {successes}/{len(episodes)} ({successes / len(episodes):.0%}) | "
              f"{mean(row['score'] for row in episodes):.2f} | {mean(row['progress'] for row in episodes):.2f} | "
              f"{breakdown} |")


def run_cell(cell, args):
    task, level, knobs = cell
    catalog, _ = load_curriculum(knobs)
    env = catalog.make(task)
    try:
        policy = None
        if args.policy:
            mod, cls = args.policy.split(":")
            policy = getattr(importlib.import_module(mod), cls)()
            policy.load()
        episodes = []
        for seed in args.seeds:
            pictures = args.screenshots if seed in (args.capture_seeds or [args.seeds[0]]) else None
            row = run_episode(env, task, level, seed, policy, pictures, args.oracle_mode, args.frame_stride)
            row.update(policy=args.policy or "oracle", knobs=list(knobs), oracle_mode=args.oracle_mode)
            episodes.append(row)
        return episodes
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", help="subset of curriculum IDs")
    parser.add_argument("--levels", nargs="+", choices=PROFILES, default=list(PROFILES))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--workers", type=int, default=1, help="parallel task/level cells (oracle only)")
    parser.add_argument("--without", nargs="+", choices=stress.KNOBS, default=[],
                        help="disable selected knobs at the hard level")
    parser.add_argument("--ablate", action="store_true", help="add hard-minus-one-knob cells")
    parser.add_argument("--oracle-mode", choices=oracle.MODES, default="legacy")
    parser.add_argument("--policy", help="observation-only policy class as module:Class (default: oracle)")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--out", required=True, type=Path, help="new JSONL results file (never appended)")
    parser.add_argument("--screenshots", type=Path, help="save start, phase boundaries and final frames")
    parser.add_argument("--capture-seeds", nargs="+", type=int, help="snapshot these seeds instead of the first")
    parser.add_argument("--frame-stride", type=int, help="save numbered clip frames every N simulation steps")
    args = parser.parse_args()
    if args.weights and not args.policy:
        parser.error("--weights needs --policy")
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must contain distinct nonnegative integers")
    if args.workers < 1 or (args.policy and args.workers > 1):
        parser.error("--workers must be positive and only the oracle supports parallel workers")
    if (args.without or args.ablate) and "hard" not in args.levels:
        parser.error("--without and --ablate require the hard level")
    if args.without and args.ablate:
        parser.error("--ablate already disables each knob separately")
    if args.capture_seeds and (not args.screenshots or not set(args.capture_seeds) <= set(args.seeds)):
        parser.error("--capture-seeds must be a subset of --seeds and requires --screenshots")
    if args.frame_stride is not None and (args.frame_stride < 1 or not args.screenshots):
        parser.error("--frame-stride must be positive and requires --screenshots")
    os.environ.setdefault("RC_SAFETY_STOP", "enforce")
    _, defaults = load_curriculum()
    tasks = args.tasks or defaults
    if set(tasks) - set(defaults):
        parser.error(f"--tasks must use curriculum IDs: {', '.join(defaults)}")
    if len(set(tasks)) != len(tasks) or len(set(args.levels)) != len(args.levels):
        parser.error("--tasks and --levels cannot contain duplicates")
    if args.weights:
        os.environ["RC_WEIGHTS_DIR"] = str(args.weights.resolve())
    if args.policy:
        mod, sep, cls = args.policy.partition(":")
        if not (mod and sep and cls):
            parser.error("--policy must be module:Class")
    if args.screenshots:
        args.screenshots.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cells = []
    for task in tasks:
        for level in args.levels:
            if level != "hard":
                cells.append((task, level, ()))
                continue
            knobs = tuple(k for k in stress.KNOBS if k not in args.without)
            label = f"hard/without-{'+'.join(args.without)}" if args.without else "hard"
            cells.append((task, label, knobs))
            if args.ablate:
                cells.extend((task, f"hard/without-{omitted}", tuple(k for k in knobs if k != omitted))
                             for omitted in knobs)
    grouped = {}
    with args.out.open("x", encoding="utf-8") as output:
        def collect(results):
            for (task, level, _), episodes in zip(cells, results, strict=True):
                grouped[task, level] = episodes
                for row in episodes:
                    output.write(json.dumps(row) + "\n")
                output.flush()

        if args.workers == 1:
            collect(run_cell(cell, args) for cell in cells)
        else:
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
                collect(pool.map(run_cell, cells, repeat(args)))
    print_summary(grouped)


if __name__ == "__main__":
    main()
