"""Milestones and failure classification for privileged oracle runs."""

from pathlib import Path

import numpy as np
from PIL import Image

CARRY_PHASES = {"lift", "transfer", "align", "regrasp_transfer"}


class Diagnostics:
    def __init__(self, env, pictures: Path | None = None, prefix=""):
        self.env, self.pictures, self.prefix = env, pictures, prefix
        self.phase, self.part = None, None
        self.parts = {}
        self.trace = []
        self.pads = {env.model.geom(f"gripper/{side}_pad1").id for side in ("left", "right")}

    def _contacts(self):
        pads = set()
        for contact in self.env.data.contact[:self.env.data.ncon]:
            a, b = int(contact.geom1), int(contact.geom2)
            if a in self.pads and self.env._geom_part.get(b) == self.part:
                pads.add(a)
            if b in self.pads and self.env._geom_part.get(a) == self.part:
                pads.add(b)
        return len(pads)

    def note(self, phase, part):
        if self.phase is not None:
            self.capture()
        self.phase, self.part = phase, part
        if part not in self.parts:
            bolt = self.env.bolt_points(part)
            self.parts[part] = {"start_z": float(bolt["centre"][2]), "start_axis_z": float(bolt["axis"][2]),
                                "peak_rise": 0.0, "grasped": False, "carried": False, "lost": False}

    def step(self):
        if self.phase not in CARRY_PHASES | {"close"}:
            return
        state = self.parts[self.part]
        pos = self.env.part_pose(self.part)[0]
        rise = float(pos[2] - state["start_z"])
        pads = self._contacts()
        if pads == 2:
            state["grasped"] = True
            state["peak_rise"] = max(state["peak_rise"], rise)
            if rise >= 0.035:
                state["carried"] = True
        if self.phase in CARRY_PHASES and state["carried"] and pads == 0 and state["peak_rise"] - rise >= 0.04:
            state["lost"] = True

    def capture(self):
        if self.part is None:
            return
        env = self.env
        bolt = env.bolt_points(self.part)
        goal = next(g for g in env.task.goals if g.part == self.part)
        seat = env.seats[goal.seat]
        measures = None if hasattr(env, "height") else env.goal_measures(goal)
        robot_contacts = sorted({
            tuple(sorted(env.model.geom(g).name or f"geom#{g}" for g in (a, b)))
            for contact in env.data.contact[:env.data.ncon]
            for a, b in [(int(contact.geom1), int(contact.geom2))]
            if env._robot_geom[a] or env._robot_geom[b]
        })
        record = {"step": env.step_count, "phase": self.phase, "part": self.part, "pads": self._contacts(),
                  "centre": bolt["centre"].round(4).tolist(), "axis": bolt["axis"].round(4).tolist(),
                  "tip": bolt["tip"].round(4).tolist(), "seat_xy": list(seat.xy),
                  "tcp": env.data.site_xpos[env.tip].round(4).tolist(), "robot_contacts": robot_contacts,
                  "joint_target_error": round(float(np.max(np.abs(env.target - env.data.qpos[:6]))), 4),
                  "measures": None if measures is None else
                  {m.label: [round(float(m.err), 4), float(m.tol)] for m in measures}}
        self.trace.append(record)
        if self.pictures is not None:
            path = self.pictures / f"{self.prefix}_{self.part}_{self.phase}_{env.step_count:04d}.jpg"
            Image.fromarray(env._grab(env.data, "right", (640, 360))).save(path)

    def classify(self, reason, stop):
        if reason == "success":
            return None
        if stop:
            return f"protective_stop:{stop['limit']}"
        if reason in ("act_budget", "step_limit"):
            return "timeout"
        if reason in ("planner_blocked", "grasp_miss", "regrasp_setdown"):
            return reason
        if not self.parts:
            return "unclassified"
        failed = next((g.goal.part for g in self.env.evaluate().goals if not g.met), self.part)
        state = self.parts.get(failed)
        if state is None or not state["carried"]:
            return "grasp_miss"
        if state["lost"]:
            return "transit_drop"
        return "misplace_or_misalign"
