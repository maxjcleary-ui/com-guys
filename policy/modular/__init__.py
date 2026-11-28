"""Offline modular baseline for single-fastener tray tasks."""

import os
from pathlib import Path
import re

import numpy as np
from rc_sdk.policy import Policy

from .fixture_skill import NUTS, nut_request, nut_target
from .motion import HOME_Q, Motion, delta
from .vision import perceive, refine_washer

ZERO = np.zeros(6)
UP = np.array([0., 0., 1.])
FASTENERS = re.compile(r"\b(bolt|washer|nut)s?\b")
TRAY_DESTINATION = re.compile(r"\b(?:in|into|to)\s+(?:the\s+)?tray\b")


def overhead(axis, reference):
    along = np.array(axis, dtype=float)
    if along @ reference < 0:
        along = -along
    return np.column_stack((along, np.cross(-UP, along), -UP))


class ModularPolicy(Policy):
    def load(self):
        weights = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights"))
        if not weights.is_dir() or not any(weights.iterdir()):
            raise ValueError("a nonempty model snapshot must be mounted; modular assets are in the code repository")
        self.motion = Motion()
        self.episode_id = None

    def reset(self, episode_id):
        self.episode_id = episode_id
        self.commanded = HOME_Q.copy()
        self.last_step = None
        self.actions_by_step = {}
        self.stage = "approach"
        self.pending = []
        self.limit = 12
        self.gripper = 1.
        self.scene = None
        self.kind = None
        self.waypoints = {}
        self.attempts = 0

    def _moves(self, position, orientation, *, near):
        q = self.commanded.copy()
        start, _ = self.motion.palm(q)
        points = (
            np.linspace(start, position, max(2, int(np.ceil(np.linalg.norm(start - position) / .025)) + 1))[1:]
            if near else [position]
        )
        output = []
        for point in points:
            target = self.motion.solve(q, point, orientation)
            if target is None:
                return None
            moves = self.motion.line(q, target, self.gripper, near=near)
            if moves is None:
                return None
            output.extend(moves)
            q = target
        return output

    def _waypoint(self, name, next_stage, *, near, settle):
        position, orientation = self.waypoints[name]
        moves = self._moves(position, orientation, near=near)
        if moves is None:
            self.stage = "hold"
            return
        self._queue(moves, settle, next_stage, limit=3 if near else 12)

    def _queue(self, moves, settle, next_stage, *, limit):
        self.pending = moves + [delta(ZERO, self.gripper)] * settle
        self.stage = next_stage
        self.limit = limit

    def _configure(self, observation):
        instruction = observation["instruction"].casefold()
        parts = set(FASTENERS.findall(instruction))
        if parts not in ({"bolt"}, {"washer"}) or not TRAY_DESTINATION.search(instruction):
            return False
        self.scene = perceive(observation["images"], observation["goal"], parts.pop())
        if self.scene is None:
            return False
        part = self.scene.part
        self.kind = part.kind
        _, home_rotation = self.motion.palm(self.commanded)
        place_axis = self.scene.tray_axis if part.kind == "bolt" else np.cross(UP, self.scene.tray_axis)
        pick_axis = part.axis if part.kind == "bolt" else place_axis
        orientation = overhead(pick_axis, home_rotation[:, 0])
        place_orientation = overhead(place_axis, orientation[:, 0])
        grasp = part.center + (0.125 if part.kind == "bolt" else 0.1325) * UP
        if part.kind == "bolt":
            grasp -= .012 * part.axis
        lift = grasp + .15 * UP
        tray_high = self.scene.tray + .285 * UP
        drop = self.scene.tray + (.173 if part.kind == "bolt" else .145) * UP
        self.waypoints = {
            "approach": (lift, orientation),
            "top_grasp": (grasp, orientation),
            "lift": (lift, orientation),
            "transport": (tray_high, place_orientation),
            "place_tray": (drop, place_orientation),
            "retreat": (tray_high, place_orientation),
        }
        return True

    def _configure_nut(self, observation, size):
        target = nut_target(observation["images"], observation["goal"], size)
        if target is None:
            return False
        center, yaw, pocket, pocket_yaw, size = target
        _, home_rotation = self.motion.palm(self.commanded)
        pick_axis = np.array([np.cos(yaw + np.pi / 2), np.sin(yaw + np.pi / 2), 0.])
        orientation = overhead(pick_axis, home_rotation[:, 0])
        turn = (pocket_yaw - yaw + np.pi / 6) % (np.pi / 3) - np.pi / 6
        place_axis = np.array([np.cos(turn), np.sin(turn), 0.])
        place_axis = orientation[:, 0] * place_axis[0] + np.cross(UP, orientation[:, 0]) * place_axis[1]
        place_orientation = overhead(place_axis, orientation[:, 0])
        grasp = center + .125 * UP
        lift = grasp + .15 * UP
        transport = pocket + .265 * UP
        drop = pocket + (.129 + NUTS[size][1] / 2) * UP
        self.kind = "nut"
        self.waypoints = {
            "approach": (lift, orientation),
            "top_grasp": (grasp, orientation),
            "lift": (lift, orientation),
            "transport": (transport, place_orientation),
            "place_tray": (drop, place_orientation),
            "retreat": (transport, place_orientation),
        }
        return True

    def _advance(self, observation):
        if self.stage == "approach":
            size = nut_request(observation["instruction"].casefold())
            configured = self._configure(observation) if size is None else self._configure_nut(observation, size)
            if not configured:
                self.stage = "hold"
                return
            self._waypoint("approach", "top_grasp", near=False, settle=6)
        elif self.stage == "top_grasp":
            if self.kind == "washer":
                point, orientation = self.waypoints["top_grasp"]
                refined = refine_washer(observation["images"]["wrist"], observation["proprio"], point)
                if refined is not None:
                    self.waypoints["top_grasp"] = (refined, orientation)
                    self.waypoints["lift"] = (refined + .15 * UP, orientation)
            self.attempts += 1
            self._waypoint("top_grasp", "close", near=True, settle=10)
        elif self.stage == "close":
            self.gripper = 0.
            self._queue([], 20, "grasp_check", limit=4)
        elif self.stage == "grasp_check":
            if observation["proprio"]["gripper"] < .11:
                self.gripper = 1.
                retry = self.kind == "washer" and self.attempts < 2
                self._waypoint("lift", "top_grasp" if retry else "hold", near=True, settle=8)
            else:
                self._waypoint("lift", "lift_check", near=True, settle=8)
        elif self.stage == "lift_check":
            if observation["proprio"]["gripper"] < .11:
                self.gripper = 1.
                self.stage = "hold"
            else:
                self._waypoint("transport", "place_tray", near=False, settle=8)
        elif self.stage == "place_tray":
            self._waypoint("place_tray", "release", near=True, settle=8)
        elif self.stage == "release":
            self.gripper = 1.
            self._queue([], 22, "retreat", limit=4)
        elif self.stage == "retreat":
            self._waypoint("retreat", "hold", near=True, settle=6)

    def act(self, observation):
        episode_id, step = observation["episode_id"], observation["step"]
        if self.episode_id != episode_id:
            self.reset(episode_id)
            if step != 0:
                self.stage = "hold"
        if step in self.actions_by_step:
            return self.actions_by_step[step]
        if self.last_step is not None and step != self.last_step + len(self.actions_by_step[self.last_step]["actions"]):
            self.pending = []
            self.stage = "hold"
        if not self.pending:
            self._advance(observation)
        if self.pending:
            actions, self.pending = self.pending[:self.limit], self.pending[self.limit:]
        else:
            actions = [delta(ZERO, self.gripper)] * 16
        self.commanded += np.sum([a["values"] for a in actions], axis=0)
        self.last_step = step
        self.actions_by_step[step] = {"type": "action_chunk", "actions": actions}
        return self.actions_by_step[step]
