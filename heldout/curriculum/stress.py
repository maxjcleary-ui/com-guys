"""Independent stress knobs on top of the mock profile."""

import math
from dataclasses import replace

from rc_engine.tasks import variation

KNOBS = ("yaw", "posture", "clutter", "visual")
EXTRA_CLUTTER = ({"part": "nut_m12"}, {"part": "washer_m16"})


def configure(catalog, task_ids, knobs):
    # The engine has one mounted eval profile per process. Each sweep worker
    # loads its own catalog/profile before constructing any environments.
    mock = variation.eval_profile()
    overrides = {}
    if "clutter" in knobs:
        overrides["clutter_parts"] = {task: EXTRA_CLUTTER for task in task_ids}
    if "visual" in knobs:
        overrides.update(camera_pos_m=0.05, camera_rot_deg=5, light_azimuth_deg=90,
                         light_intensity=(0.4, 1.6), table_tint=0.18)
    if overrides:
        variation._EVAL = replace(mock, **overrides)
    if "yaw" in knobs or "posture" in knobs:
        for task in task_ids:
            factory = catalog.factories[task]
            catalog.factories[task] = lambda make=factory: _configure_spawn(make(), knobs)


def _configure_spawn(env, knobs):
    task = env.task
    if env.task_def.variants:
        raise ValueError("stress spawn knobs require a single-scene curriculum task")
    goal_parts = {g.part for g in task.goals}
    parts = tuple(replace(p, spawn=replace(
        p.spawn,
        yaw_jitter=math.pi if "yaw" in knobs else p.spawn.yaw_jitter,
        poses=(("lying", 2), ("standing", 2), ("leaning", 1))
        if "posture" in knobs else p.spawn.poses,
    )) if p.name in goal_parts and p.part.shape == "bolt" else p for p in task.parts)
    env.task = env.task_def = replace(task, parts=parts)
    env._parts.update((p.name, p) for p in parts)
    return env
