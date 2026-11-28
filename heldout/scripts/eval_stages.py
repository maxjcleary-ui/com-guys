"""In-process episode runner with stage scoring and mid-episode disturbances.

Same policy interface as the official harness (one obs dict per step, one
joint_delta / action_chunk back); the policy needs no changes. What it adds
over eval_inprocess.py:

* stage scoring: reads the optional `policy.stage` attribute each step, maps it
  through --stage-map into understand/find/approach/act/check and reports
  per-stage step counts, act time, the failure stage and the stage order;
* mid-episode disturbances: `--disturb 'bolt@stage:approach,0.08,-0.05,15'`
  teleports a part in the sim when the trigger fires (stage:<name> or step:N);
  the measured before/after pose and a before/after camera frame pair are
  written per event;
* distractor/decoy scenes: nothing new is needed — pack tasks already declare
  `decoys`/`clutter` (see heldout/packs/mock_d); decoy violations from
  env.last_eval are reported per episode.

Run from the contestants repo's engine/ dir:
  MUJOCO_GL=osmesa PYTHONPATH=. .venv/bin/python <com-guys>/heldout/scripts/eval_stages.py \
      --repo <com-guys> --policy policy.modular:ModularPolicy --weights <dir> \
      --tasks bolt_to_tray --seeds 4 5 --out <dir> \
      --disturb 'bolt@stage:approach,0.08,-0.05' --frames
"""
import argparse
import base64
import importlib
import io
import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from time import perf_counter
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness_stages import (DEFAULT_STAGE_MAP, STAGES, StageTracker,
                            apply_disturbance, parse_disturbance)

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


def _yaw_of(quat_wxyz) -> float:
    import numpy as np

    w, x, y, z = quat_wxyz
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def _side_by_side(left_img, right_img, label_left, label_right):
    """Two RGB frames side by side with a text band; returns JPEG bytes."""
    import cv2
    import numpy as np

    h = max(left_img.shape[0], right_img.shape[0])
    band = np.full((h + 26, left_img.shape[1] + right_img.shape[1], 3), 24, np.uint8)
    band[26:26 + left_img.shape[0], :left_img.shape[1]] = left_img
    band[26:26 + right_img.shape[0], left_img.shape[1]:] = right_img
    cv2.putText(band, label_left, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(band, label_right, (left_img.shape[1] + 8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1)
    return cv2.imencode(".jpg", cv2.cvtColor(band, cv2.COLOR_RGB2BGR))[1].tobytes()


def run(env, policy, task, seed, profile, video, every, disturbances, stage_map, out):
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
    tracker = StageTracker(stage_map=dict(stage_map))
    pending = list(disturbances)
    events = []

    def frame():
        if writer:
            l, r = env._grab(env.data, "left", (480, 270)), env._grab(env.data, "right", (480, 270))
            writer.append_data(np.concatenate([l, r], axis=1))

    def snap():
        return np.concatenate([env._grab(env.data, "left", (480, 270)),
                               env._grab(env.data, "right", (480, 270))], axis=1)

    frame()
    while result is None or not result.done:
        images = CameraFrames(env)
        obs = {"schema_version": SCHEMA_VERSION, "episode_id": eid, "step": env.step_count,
               "task_id": env.spec.policy_task_id(), "instruction": instruction, "images": images,
               "goal": goal, "proprio": encode_proprio(raw)}
        t = perf_counter()
        action = policy.act(obs)
        dt = perf_counter() - t - images.seconds
        # Read the stage the policy is now executing (it may queue chunked moves).
        raw_stage = getattr(policy, "stage", None)
        act_time += dt
        stage = tracker.note(raw_stage, env.step_count, dt)
        for d in pending[:]:
            if d.due(env.step_count, stage):
                before = snap()
                ev = apply_disturbance(env, d, _yaw_of)
                after = snap()
                ev.update({"at_step": env.step_count, "trigger": d.trigger,
                           "stage": stage})
                events.append(ev)
                if out is not None:
                    jpg = _side_by_side(before, after, f"before step {env.step_count}",
                                        f"after disturb {d.part} {d.dx:+.2f},{d.dy:+.2f}m")
                    (out / f"{task}_s{seed}_disturb{len(events)}.jpg").write_bytes(jpg)
                pending.remove(d)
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
    last = env.last_eval
    return {"task": task, "seed": seed, "profile": profile, "instruction": instruction,
            "room": getattr(getattr(env, "episode", None), "room", None),
            "completed": ok, "score": result.score if result else 0.0,
            "quality": result.quality if ok else None,
            "end": "protective_stop" if stop else "success" if ok else
                   "act_budget" if act_time >= ACT_BUDGET else "step_limit",
            "protective_stop": stop, "steps": env.step_count, "act_s": round(act_time, 2),
            "stages": tracker.report(),
            "failure_stage": tracker.failure_stage(ok),
            "disturbances": events,
            "disturbances_unfired": [{"part": d.part, "trigger": d.trigger} for d in pending],
            "decoys_clear": None if last is None else last.decoys_clear,
            "goals_met": None if last is None else last.goals_met,
            "violations": None if last is None else last.violations,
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
    p.add_argument("--disturb", action="append", default=[],
                   help="PART@step:N|stage:NAME[,dx,dy[,dyaw_deg]]; repeatable")
    p.add_argument("--stage-map", type=Path, default=None,
                   help="JSON object raw policy stage -> " + "/".join(STAGES))
    p.add_argument("--frames", action="store_true", help="write before/after JPEGs for each disturbance")
    a = p.parse_args()
    sys.path[:0] = [str(a.repo), str(a.repo / "rc_sdk")]
    os.environ["RC_WEIGHTS_DIR"] = str(a.weights.resolve())
    stage_map = dict(DEFAULT_STAGE_MAP)
    if a.stage_map:
        stage_map.update(json.loads(a.stage_map.read_text()))
    disturbances = [parse_disturbance(s) for s in a.disturb]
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
                out = a.out if a.frames else None
                try:
                    r = run(env, policy, task, seed, a.profile, video, a.video_every,
                            disturbances, stage_map, out)
                except Exception as e:
                    r = {"task": task, "seed": seed, "profile": a.profile, "completed": False,
                         "score": 0.0, "end": f"error: {type(e).__name__}: {e}"}
                print(json.dumps(r), flush=True)
                with open(a.out / "results.jsonl", "a") as f:
                    f.write(json.dumps(r) + "\n")
        finally:
            env.close()


if __name__ == "__main__":
    main()
