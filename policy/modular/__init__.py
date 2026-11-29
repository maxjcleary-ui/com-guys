"""Offline modular baseline for single-fastener tray tasks."""

import os
from pathlib import Path
import re

import numpy as np
from rc_sdk.policy import Policy

from .bolt_skill import BOLTS, bolt_target, bore_request, refine_bore
from .fixture_skill import NUTS, POCKET_FLATS, fit_hex, nut_request, nut_target
from .grounding import LEAVE, SEAT, tray_requests
from .motion import HOME_Q, TABLE_Z, Motion, delta
from .tray_skill import tray_target
from .vision import FIXTURE_BOXES, TRAY_CENTER, perceive, refine_round_part, refine_washer, unit, wrist_patch

ZERO = np.zeros(6)
UP = np.array([0., 0., 1.])
FASTENERS = re.compile(r"\b(bolt|washer|nut)s?\b")
TRAY_DESTINATION = re.compile(r"\b(?:in|into|to)\s+(?:the\s+)?tray\b")


def overhead(axis, reference):
    along = np.array(axis, dtype=float)
    if along @ reference < 0:
        along = -along
    return np.column_stack((along, np.cross(-UP, along), -UP))


def clears_fixture_at_bolt_grasp(scene, grasp, orientation):
    along_tray = scene.tray_axis[:2]
    across_tray = np.array([along_tray[1], -along_tray[0]])
    basis = np.column_stack((across_tray, along_tray))
    center = (grasp[:2] - scene.tray[:2]) @ basis + TRAY_CENTER
    axes = basis.T @ orientation[:2, :2]
    half = np.array([.020, .082])
    block = FIXTURE_BOXES[0][:, :2]
    lower, upper = block.min(axis=0), block.max(axis=0)
    offset = center - (lower + upper) / 2
    block_half = (upper - lower) / 2 + .006
    return bool(np.any(np.abs(offset) > block_half + np.abs(axes) @ half)
                or np.any(np.abs(axes.T @ offset) > half + np.abs(axes.T) @ block_half))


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
        self.bolt_observed = None
        self.bore_plan = None
        self.tray_pending = None
        self.tray_nut_size = None
        self.nut_plan = None
        self.tipped = False

    def _moves(self, position, orientation, *, near, start_q=None):
        q = self.commanded.copy() if start_q is None else start_q.copy()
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
        return self._plan_tray()

    def _plan_tray(self):
        part = self.scene.part
        self.kind = part.kind
        _, home_rotation = self.motion.palm(self.commanded)
        place_axis = self.scene.tray_axis if part.kind == "bolt" else np.cross(UP, self.scene.tray_axis)
        pick_axis = part.axis if part.kind in ("bolt", "nut") else place_axis
        orientation = overhead(pick_axis, home_rotation[:, 0])
        place_orientation = overhead(place_axis, orientation[:, 0])
        grasp = part.center + (0.1325 if part.kind == "washer" else 0.125) * UP
        if part.kind == "bolt":
            grasp -= .012 * part.axis
            if not clears_fixture_at_bolt_grasp(self.scene, grasp, orientation):
                return False
        lift = grasp + .15 * UP
        tray_high = self.scene.tray + .285 * UP
        drop = self.scene.tray + (.203 if part.kind == "bolt" else .145) * UP
        if self.tray_nut_size is not None:
            drop = self.scene.tray + (.129 + NUTS[self.tray_nut_size][1] / 2) * UP
        self.waypoints = {
            "approach": (lift, orientation),
            "top_grasp": (grasp, orientation),
            "lift": (lift, orientation),
            "transport": (tray_high, place_orientation),
            "place_tray": (drop, place_orientation),
            "retreat": (tray_high, place_orientation),
        }
        return True

    def _next_skill(self):
        if self.bolt_observed is not None:
            return "bore_start"
        return "tray_start" if self.tray_pending else "hold"

    def _configure_nut(self, observation, size):
        target = nut_target(observation.get("images", {}), observation.get("goal", {}), size)
        if target is None:
            return False
        center, yaw, pocket, pocket_yaw, size = target
        _, home_rotation = self.motion.palm(self.commanded)
        self.kind = "nut"
        self.nut_plan = [center, yaw, pocket, pocket_yaw, size, home_rotation[:, 0]]
        self._nut_waypoints()
        view_orientation = overhead(np.array([1., 0., 0.]), home_rotation[:, 0])
        self.waypoints["inspect"] = (pocket + .275 * UP, view_orientation)
        return True

    def _nut_waypoints(self):
        center, yaw, pocket, pocket_yaw, size, reference = self.nut_plan
        pick_axis = np.array([np.cos(yaw + np.pi / 2), np.sin(yaw + np.pi / 2), 0.])
        orientation = overhead(pick_axis, reference)
        turn = (pocket_yaw - yaw + np.pi / 6) % (np.pi / 3) - np.pi / 6
        place_axis = np.array([np.cos(turn), np.sin(turn), 0.])
        place_axis = orientation[:, 0] * place_axis[0] + np.cross(UP, orientation[:, 0]) * place_axis[1]
        place_orientation = overhead(place_axis, orientation[:, 0])
        grasp = center + .125 * UP
        lift = grasp + .15 * UP
        transport = pocket + .265 * UP
        drop = pocket + (.129 + NUTS[size][1] / 2) * UP
        self.waypoints.update({
            "approach": (lift, orientation),
            "top_grasp": (grasp, orientation),
            "lift": (lift, orientation),
            "transport": (transport, place_orientation),
            "place_tray": (drop, place_orientation),
            "retreat": (transport, place_orientation),
        })

    def _plan_tip_over(self, on_faces):
        """A nut standing on a side flat: its axis is the jaw direction (jaws on its faces) or across it.
        Plan a push at its top along that axis so it falls flat, then predict where it lands."""
        self.tipped = True
        center = self.nut_plan[0]
        _, orientation = self.waypoints["top_grasp"]
        push = np.r_[orientation[:2, 1 if on_faces else 0], 0.]
        push /= np.linalg.norm(push)
        if push[0] > 0:  # push toward the robot: keeps every joint origin well inside the x <= 0.95 plane
            push = -push
        start = np.r_[center[:2] - .045 * push[:2], TABLE_Z + .16]
        end = start + .07 * push
        self.waypoints.update({
            "tip_above": (start + .10 * UP, orientation),
            "tip_start": (start, orientation),
            "tip_push": (end, orientation),
            "tip_raise": (end + .14 * UP, orientation),
        })
        self.nut_plan[0] = center + .036 * push

    def _align_pocket(self, observation):
        """Wrist-camera refinement of the hex pocket's centre and flat yaw (detection only)."""
        pocket, pocket_yaw, size = self.nut_plan[2], self.nut_plan[3], self.nut_plan[4]
        half = 500 * POCKET_FLATS[size]
        # Coarse pass over +-40 mm (the side-camera fixture estimate can be 3 cm off), then a fine pass
        # on a patch re-centred on the coarse result.
        # Coarse: inner outline only, each side scored on its own (shadow edges cannot win), prior-weighted.
        # Fine: the whole outline plus the chamfer rim, for precision.
        for search, span, sigma, apothems in ((40, 8, 20., (half,)), (8, 4, None, (half, half + 4))):
            patch = wrist_patch(observation["images"]["wrist"], observation["proprio"], pocket, pocket[2])
            if patch is None:
                return
            fit = fit_hex(patch, apothems, pocket_yaw, span, search, sigma, robust=sigma is not None)
            if fit is None:
                return
            pocket = pocket + np.array([fit[0], fit[1], 0.])
            pocket_yaw = fit[2]
        self.nut_plan[2], self.nut_plan[3] = pocket, pocket_yaw
        self._nut_waypoints()

    def _refine_nut(self, observation):
        """Wrist-camera refinement of the lying nut's centre and flat yaw just before the grasp."""
        center, yaw, size = self.nut_plan[0], self.nut_plan[1], self.nut_plan[4]
        flats, thickness, _ = NUTS[size]
        top = np.r_[center[:2], TABLE_Z + thickness]
        patch = wrist_patch(observation["images"]["wrist"], observation["proprio"], top, top[2])
        if patch is None:
            return
        fit = fit_hex(patch, (500 * flats,), yaw, 30, 25)
        if fit is not None:
            # The hexagon repeats every 60 deg and the jaws every 180 deg: take the grasp yaw nearest the
            # current approach orientation so the descent turns the wrist by 30 deg at most.
            current = self.waypoints["approach"][1][:, 0]
            heading = np.arctan2(current[1], current[0])
            yaw = min(fit[2] + np.arange(3) * np.pi / 3,
                      key=lambda value: abs((value + np.pi / 2 - heading + np.pi / 2) % np.pi - np.pi / 2))
            self.nut_plan[0] = center + np.array([fit[0], fit[1], 0.])
            self.nut_plan[1] = yaw
            self.nut_plan[5] = current
            self._nut_waypoints()

    def _configure_bolt_insertion(self):
        target = self.bolt_observed
        self.bolt_observed = None
        if target is None:
            return False
        center, axis, bore, size = target
        _, length, head_height, _, _, mouth = BOLTS[size]
        _, current_orientation = self.motion.palm(self.commanded)
        along = axis if axis @ current_orientation[:, 0] >= 0 else -axis
        approach = unit(-UP + axis[2] * axis)
        orientation = np.column_stack((along, np.cross(approach, along), approach))
        grab_offset = .5 * (length - head_height) - .012
        grip = center + grab_offset * axis - .127 * approach
        extract = grip - .055 * approach if axis[2] < -.45 else None
        lift = grip + .14 * UP if extract is None else extract + .13 * UP
        view_orientation = overhead(np.array([1., 0., 0.]), current_orientation[:, 0])
        self.kind = "bore"
        self.bore_plan = (bore, mouth, .5 * (length + head_height) + grab_offset,
                          UP if along @ axis > 0 else -UP, size)
        self.waypoints = {
            "inspect": (bore + .275 * UP, view_orientation),
            "approach": (lift, orientation),
            "top_grasp": (grip, orientation),
            "lift": (lift, orientation),
        }
        if extract is not None:
            self.waypoints["extract"] = (extract, orientation)
        return True

    def _align_bore(self, observation):
        bore, mouth, tip_span, up, _ = self.bore_plan
        refined = refine_bore(observation["images"]["wrist"], observation["proprio"], bore, mouth)
        if refined is None:
            return False
        for direction in ([0., 1., 0.], [1., 0., 0.], [0., -1., 0.]):
            inward = np.array(direction)
            orientation = np.column_stack((up, np.cross(inward, up), inward))
            point = refined - .127 * inward
            above = point + (tip_span + .105) * UP
            drop = point + (tip_span - .012) * UP
            q = self.motion.solve(self.commanded, above, orientation)
            if q is not None and self.motion.solve(q, drop, orientation) is not None:
                self.waypoints.update(transport=(above, orientation), place_tray=(drop, orientation),
                                      retreat=(above, orientation))
                return True
        return False

    def _grasped(self, observation):
        width = observation["proprio"]["gripper"]
        if self.kind != "bore":
            return width >= .11
        size = self.bore_plan[-1]
        return .09 <= width <= {16: .23, 24: .31, 30: .37}[size]

    def _transport_bolt(self):
        start, pick_orientation = self.motion.palm(self.commanded)
        above, place_orientation = self.waypoints["transport"]
        height = max(start[2], above[2]) + .095
        raised = np.r_[start[:2], height]
        over_bore = np.r_[above[:2], height]
        q = self.commanded.copy()
        moves = []
        for point, orientation in ((raised, pick_orientation), (raised, place_orientation),
                                   (over_bore, place_orientation), (above, place_orientation)):
            segment = self._moves(point, orientation, near=True, start_q=q)
            if segment is None:
                self.stage = "hold"
                return
            q += np.sum([action["values"] for action in segment], axis=0)
            moves.extend(segment)
        self._queue(moves, 8, "place_tray", limit=3)

    def _advance(self, observation):
        finish = self._next_skill()
        if self.stage == "approach":
            instruction = observation["instruction"].casefold()
            size = nut_request(instruction)
            request = bore_request(instruction)
            if request is not None:
                self.bolt_observed = bolt_target(observation.get("images", {}), observation.get("goal", {}), request)
            requests = tray_requests(instruction)
            if size is not None:
                configured = self._configure_nut(observation, size)
            elif (len(requests) == 1 and requests[0] in (("bolt", None, None), ("washer", None, None))
                  and not LEAVE.search(instruction)):
                configured = self._configure(observation)
            else:
                configured = False
            if not configured or size is not None:
                self.tray_pending = requests
            if not configured and request is None and size is None and not self.tray_pending:
                if not SEAT.search(instruction) and not LEAVE.search(instruction):
                    self.tray_pending = [(None, None, None)]
            if not configured:
                self.stage = self._next_skill()
            elif self.nut_plan is not None:
                self._waypoint("inspect", "pocket_align", near=False, settle=8)
            else:
                self._waypoint("approach", "top_grasp", near=False, settle=6)
        elif self.stage == "pocket_align":
            self._align_pocket(observation)
            self._waypoint("approach", "top_grasp", near=False, settle=6)
        elif self.stage == "tray_start":
            target = tray_target(observation["images"], observation["goal"], self.tray_pending)
            if target is None:
                self.tray_pending = None
                self.stage = "hold"
            else:
                self.scene, size, completed_request = target
                self.tray_pending = [request for request in self.tray_pending if request != completed_request]
                self.tray_nut_size = size if self.scene.part.kind == "nut" else None
                if self._plan_tray():
                    self._waypoint("approach", "top_grasp", near=False, settle=6)
                else:
                    self.stage = self._next_skill()
        elif self.stage == "bore_start":
            if self._configure_bolt_insertion():
                self._waypoint("inspect", "bore_align", near=False, settle=8)
            else:
                self.stage = self._next_skill()
        elif self.stage == "bore_align":
            if self._align_bore(observation):
                self._waypoint("approach", "top_grasp", near=False, settle=6)
            else:
                self.stage = self._next_skill()
        elif self.stage == "top_grasp":
            if self.kind == "washer" or (self.kind == "nut" and self.tray_nut_size is not None):
                point, orientation = self.waypoints["top_grasp"]
                image, proprio = observation["images"]["wrist"], observation["proprio"]
                if self.kind == "washer":
                    refined = refine_washer(image, proprio, point)
                else:
                    size = self.tray_nut_size
                    flats, thickness, _ = NUTS[size]
                    refined = refine_round_part(
                        image, proprio, point, TABLE_Z + thickness, size / 2 + 3, flats * 500 - 1, size / 2 - 3
                    )
                if refined is not None:
                    self.waypoints["top_grasp"] = (refined, orientation)
                    self.waypoints["lift"] = (refined + .15 * UP, orientation)
            elif self.kind == "nut" and self.nut_plan is not None:
                self._refine_nut(observation)
            self.attempts += 1
            self._waypoint("top_grasp", "close", near=True, settle=10)
        elif self.stage == "close":
            self.gripper = 0.
            self._queue([], 20, "grasp_check", limit=4)
        elif self.stage == "grasp_check":
            if (self.kind == "nut" and self.nut_plan is not None and not self.tipped
                    and self._grasped(observation) and not .30 <= observation["proprio"]["gripper"] <= .38):
                # A lying nut refined to its flats closes at ~0.357. Narrower: the jaws are on the faces of a
                # nut standing on a side flat; wider: across that standing nut's corners (axis across the jaws).
                self._plan_tip_over(observation["proprio"]["gripper"] < .30)
                self.gripper = 1.
                self._waypoint("lift", "tip_above", near=True, settle=8)
            elif not self._grasped(observation):
                self.gripper = 1.
                retry = self.kind == "washer" and self.attempts < 2
                self._waypoint("lift", "top_grasp" if retry else finish, near=True, settle=8)
            elif self.kind == "bore" and "extract" in self.waypoints:
                self._waypoint("extract", "extracted", near=True, settle=8)
            else:
                self._waypoint("lift", "lift_check", near=True, settle=8)
        elif self.stage in ("tip_above", "tip_start", "tip_push", "tip_raise"):
            following = {"tip_above": "tip_close", "tip_start": "tip_push", "tip_push": "tip_raise",
                         "tip_raise": "tip_regrasp"}[self.stage]
            self._waypoint(self.stage, following, near=True, settle=4)
        elif self.stage == "tip_close":
            self.gripper = 0.
            self._queue([], 16, "tip_start", limit=4)
        elif self.stage == "tip_regrasp":
            self.gripper = 1.
            self._queue([], 16, "tip_reapproach", limit=4)
        elif self.stage == "tip_reapproach":
            self._nut_waypoints()
            self._waypoint("approach", "top_grasp", near=False, settle=6)
        elif self.stage == "extracted":
            if not self._grasped(observation):
                self.gripper = 1.
            self._waypoint("lift", "lift_check" if self.gripper == 0. else "hold", near=True, settle=8)
        elif self.stage == "lift_check":
            if not self._grasped(observation):
                self.gripper = 1.
                self.stage = finish
            elif self.kind == "bore":
                self._transport_bolt()
            else:
                self._waypoint("transport", "place_tray", near=False, settle=8)
        elif self.stage == "place_tray":
            if self.kind == "bore" and not self._grasped(observation):
                self.stage = "hold"
            else:
                self._waypoint("place_tray", "release", near=True, settle=8)
        elif self.stage == "release":
            self.gripper = 1.
            self._queue([], 22, "retreat", limit=4)
        elif self.stage == "retreat":
            self._waypoint("retreat", finish, near=True, settle=6)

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
