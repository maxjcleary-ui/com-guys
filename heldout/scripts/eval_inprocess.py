"""Run a class policy in-process against public + mock-pack tasks, with an MP4 of every episode.

From the contestants repo's engine/ dir:
  MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python <com-guys>/heldout/scripts/eval_inprocess.py \
      --repo <policy repo> --policy policy.modular:ModularPolicy --weights <dir> \
      --packs <com-guys>/heldout/packs/mock_a --tasks bolt_to_tray,mock_larger_bolt_m27_trap \
      --profile eval --seeds 0 1 2 3 --out <dir>
Timing excludes HTTP and rendering, like the repo's tools/eval_modular.py.
"""
import argparse
import importlib
import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from time import perf_counter
from uuid import uuid4

ACT_BUDGET = 90


class CameraFrames(Mapping):
    def __init__(self, env):
        self.env, self.frames, self.seconds = env, {}, 0.0
        self.cameras = {c.name: (c.width, c.height) for c in env.spec.cameras}

    def __len__(self):
        return len(self.cameras)

    def __iter__(self):
        return iter(self.cameras)

    def __getitem__(self, name):
        from rc_engine.schema import _jpeg_b64

        if name not in self.frames:
            t = perf_counter()
            self.frames[name] = _jpeg_b64(self.env._grab(self.env.data, name, self.cameras[name]), 90)
            self.seconds += perf_counter() - t
        return self.frames[name]


def run(env, policy, task, seed, profile, video, every):
    import imageio.v2 as imageio
    import numpy as np
    from rc_engine.schema import SCHEMA_VERSION, encode_proprio, parse_action

    env.configure_episode("three_view", 1200)
    env.render = False
    raw = env.reset(seed, {"profile": profile})
    goal = env.spec.episode_goal.jpeg(90)
    instruction = env.spec.sentence()
    eid, act_time, result = uuid4().hex, 0.0, None
    writer = imageio.get_writer(video, fps=20 // every * 2, macro_block_size=1) if video else None

    def frame():
        if writer:
            l, r = env._grab(env.data, "left", (480, 270)), env._grab(env.data, "right", (480, 270))
            writer.append_data(np.concatenate([l, r], axis=1))

    frame()
    while result is None or not result.done:
        images = CameraFrames(env)
        obs = {"schema_version": SCHEMA_VERSION, "episode_id": eid, "step": env.step_count,
               "task_id": env.spec.policy_task_id(), "instruction": instruction, "images": images,
               "goal": goal, "proprio": encode_proprio(raw)}
        t = perf_counter()
        action = policy.act(obs)
        act_time += perf_counter() - t - images.seconds
        if act_time >= ACT_BUDGET:
            break
        for item in parse_action(action):
            result = env.step(item)
            if env.step_count % every == 0:
                frame()
            if result.done:
                break
        raw = result.obs
    frame()
    if writer:
        writer.close()
    stop = result.limits.get("protective_stop") if result else None
    ok = result is not None and result.success
    return {"task": task, "seed": seed, "profile": profile, "instruction": instruction,
            "room": getattr(getattr(env, "episode", None), "room", None),
            "completed": ok, "score": result.score if result else 0.0,
            "quality": result.quality if ok else None,
            "end": "protective_stop" if stop else "success" if ok else
                   "act_budget" if act_time >= ACT_BUDGET else "step_limit",
            "protective_stop": stop, "steps": env.step_count, "act_s": round(act_time, 2),
            "video": Path(video).name if video else None}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--policy", required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--packs", type=Path, nargs="*", default=[])
    p.add_argument("--tasks", required=True)
    p.add_argument("--profile", default="eval")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--video-every", type=int, default=4, help="record a frame every N steps (0 = no video)")
    a = p.parse_args()
    sys.path[:0] = [str(a.repo), str(a.repo / "rc_sdk")]
    os.environ["RC_WEIGHTS_DIR"] = str(a.weights.resolve())
    from rc_engine.packs import load_packs
    from rc_engine.tasks import builtin_catalog

    cat = builtin_catalog()
    for pack in a.packs:
        load_packs(pack, cat)
    mod, cls = a.policy.split(":")
    policy = getattr(importlib.import_module(mod), cls)()
    policy.load()
    a.out.mkdir(parents=True, exist_ok=True)
    for task in a.tasks.split(","):
        env = cat.make(task)
        try:
            for seed in a.seeds:
                video = a.out / f"{task}_{a.profile}_s{seed}.mp4" if a.video_every else None
                try:
                    r = run(env, policy, task, seed, a.profile, video, a.video_every)
                except Exception as e:  # keep the sweep going; record the crash
                    r = {"task": task, "seed": seed, "profile": a.profile, "completed": False, "score": 0.0,
                         "end": f"error: {type(e).__name__}: {e}"}
                print(json.dumps(r), flush=True)
                with open(a.out / "results.jsonl", "a") as f:
                    f.write(json.dumps(r) + "\n")
        finally:
            env.close()


if __name__ == "__main__":
    main()
