"""Run the modular policy against the public engine without HTTP or idle renders."""

import argparse
from collections.abc import Mapping
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4

TASK = "bolt_to_tray"
ACT_BUDGET = 60


def engine_schema():
    try:
        from rc_engine import schema
    except ImportError as exc:
        raise RuntimeError("The local evaluator requires the Reality Check engine on the import path.") from exc
    return schema


class CameraFrames(Mapping):
    def __init__(self, env):
        self.env = env
        self.cameras = {cam.name: (cam.width, cam.height) for cam in env.spec.cameras}
        self.frames = {}
        self.step = env.step_count
        self.seconds = 0.

    def __len__(self):
        return len(self.cameras)

    def __iter__(self):
        return iter(self.cameras)

    def __getitem__(self, name):
        if name not in self.cameras:
            raise KeyError(name)
        if name not in self.frames:
            if self.env.step_count != self.step:
                raise RuntimeError("cannot render a camera after advancing its observation")
            start = perf_counter()
            self.frames[name] = engine_schema()._jpeg_b64(self.env._grab(self.env.data, name, self.cameras[name]), 90)
            self.seconds += perf_counter() - start
        return self.frames[name]


def run_seed(env, policy, seed, steps):
    schema = engine_schema()
    env.configure_episode("three_view", steps)
    env.render = False
    raw = env.reset(seed)
    goal = env.spec.episode_goal.jpeg(90)
    instruction = env.spec.sentence()
    episode_id = uuid4().hex
    act_time = 0.0
    calls = 0
    clamped = dict.fromkeys(("tcp_speed", "elbow_speed", "joint_clamp"), 0)
    result = None
    while result is None or not result.done:
        images = CameraFrames(env)
        observation = {
            "schema_version": schema.SCHEMA_VERSION,
            "episode_id": episode_id,
            "step": env.step_count,
            "task_id": env.spec.policy_task_id(),
            "instruction": instruction,
            "images": images,
            "goal": goal,
            "proprio": schema.encode_proprio(raw),
        }
        start = perf_counter()
        action = policy.act(observation)
        act_time += perf_counter() - start - images.seconds
        calls += 1
        if act_time >= ACT_BUDGET:
            break
        actions = schema.parse_action(action)
        for item in actions:
            result = env.step(item)
            for key in clamped:
                clamped[key] += result.limits["speed_scaled"][key]
            if result.done:
                break
        raw = result.obs
    stop = result.limits.get("protective_stop") if result else None
    completed = result is not None and result.success
    evaluation = env.evaluate()
    return {
        "task": env.task.task_id,
        "seed": seed,
        "part": env.task.parts[0].part.shape,
        "completed": completed,
        "Q": result.quality if completed else None,
        "quality_limit": result.quality_limit if completed else None,
        "score": result.score if result else 0.0,
        "goals_met": [state.goal.part for state in evaluation.goals if state.met],
        "decoys_clear": evaluation.decoys_clear,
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
    parser.add_argument("--task", default=TASK)
    parser.add_argument("--task-file", type=Path, action="append", default=[],
                        help="also evaluate a local tabletop task JSON (repeatable)")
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
    try:
        from rc_engine.tasks.tabletop import TabletopEnv, load_task_file
    except ImportError as exc:
        parser.error(f"could not import the Reality Check engine from --pack: {exc}")
    from policy.modular import ModularPolicy

    policy = ModularPolicy()
    policy.load()
    tasks = [args.task, *(load_task_file(path, default_visibility="hidden") for path in args.task_file)]
    for task in tasks:
        env = TabletopEnv(task)
        try:
            for seed in args.seeds:
                print(json.dumps(run_seed(env, policy, seed, args.steps)), flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
