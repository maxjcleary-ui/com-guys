"""Load the stock pack and the local, grasp-aware lift task."""

import json
from pathlib import Path

import numpy as np
from rc_engine.packs import load_packs
from rc_engine.tasks import builtin_catalog
from rc_engine.tasks.tabletop import REST_SPEED, Evaluation, GoalState, TableTask, TabletopEnv

from . import stress

ROOT = Path(__file__).resolve().parent


def load_curriculum(knobs=()):
    catalog = builtin_catalog()
    task_ids = load_packs(ROOT / "pack", catalog)
    spec = json.loads((ROOT / "pick.json").read_text())
    height = float(spec.pop("lift_m"))
    if not 0 < height < 0.2 or len(spec["parts"]) != 1:
        raise ValueError("lift task needs a single part and a lift_m in (0, 0.2)")
    # A private schema placeholder: LiftEnv replaces the seat test and goal image.
    spec["goals"] = [{"part": spec["parts"][0]["id"], "seat": "tray"}]
    task = TableTask.from_pack(spec, ROOT)
    catalog.add(task.task_id, lambda: LiftEnv(task, height))
    task_ids = [task.task_id, *(name for name in catalog.defaults if name in task_ids)]
    stress.configure(catalog, task_ids, knobs)
    return catalog, task_ids


class LiftEnv(TabletopEnv):
    def __init__(self, task, height):
        self.height = height
        super().__init__(task)
        self.pad_geoms = {self.model.geom(f"gripper/{side}_pad1").id for side in ("left", "right")}

    def reset(self, seed, options=None):
        obs = super().reset(seed, options)
        self.start_z = self.part_pose(self.task.goals[0].part)[0][2]
        return obs

    def _grasped(self, name):
        touching = set()
        for contact in self.data.contact[:self.data.ncon]:
            a, b = int(contact.geom1), int(contact.geom2)
            if a in self.pad_geoms and self._geom_part.get(b) == name:
                touching.add(a)
            if b in self.pad_geoms and self._geom_part.get(a) == name:
                touching.add(b)
        return touching == self.pad_geoms

    def _goal_ok(self, goal):
        return self.part_pose(goal.part)[0][2] - self.start_z >= self.height

    def evaluate(self):
        goal = self.task.goals[0]
        body = self.part_body[goal.part]
        rise = float(self.part_pose(goal.part)[0][2] - self.start_z)
        grasped = self._grasped(goal.part)
        at_rest = float(np.linalg.norm(self.data.cvel[body][3:])) <= REST_SPEED
        pose_ok = self._goal_ok(goal)
        met = pose_ok and grasped and at_rest
        progress = min(1.0, max(0.0, rise / self.height)) if grasped else 0.0
        quality = float(met)
        state = GoalState(goal, pose_ok, not grasped, at_rest, None, met,
                          max(0.0, self.height - rise), progress, quality)
        return Evaluation([state], True, True, met, progress, int(met),
                          [] if met else [progress], quality=quality)

    def _seat_goals(self, data):
        pass

    def _stage_goals(self, goal_set, data, seed, *, eager):
        # Render a target-height reference, not a demonstration of grasp geometry.
        goal = self.task.goals[0]
        pos, _ = self.part_pose(goal.part, data)
        pos[2] += self.height
        self._set_part(data, goal.part, pos, data.xquat[self.part_body[goal.part]].copy())
        super()._stage_goals(goal_set, data, seed, eager=eager)

    def _lazy_nominal_goals(self):
        nominal = LiftEnv(self.task_def, self.height)
        try:
            nominal._capture_goal()
            return nominal.nominal_goal.frames()
        finally:
            nominal.close()
