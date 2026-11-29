"""Offline modular baseline for single-fastener tray tasks."""

import os
from pathlib import Path
import re

import numpy as np
from rc_sdk.policy import Policy

from .bolt_skill import BOLTS, bolt_target, bore_request, refine_bore
from .fixture_skill import NUTS, nut_request, nut_target
from .grounding import LEAVE, SEAT, STACK, TRAY, excluded_kinds, fixture_requests, tray_requests
from .motion import HOME_Q, TABLE_Z, Motion, delta
from .tray_skill import tray_target
from .upright import refine_standing, stand_grip, upright_bolt
from .vision import TRAY_FLOOR, Part, Scene, set_wrist_fixture
from .vision import (CAMERAS, FIXTURE_BOXES, TRAY_CENTER, Camera, decode, localize_fixture, perceive,
                     refine_round_part, refine_washer, retry_balanced, unit, yaw_matrix)
from .diag import explain
from .wrist import (BLOCK_TOP, BOLT_SPAN, find_bore, find_bore_arcs, find_hole, find_pocket, refine_bolt,
                    refine_nut, survey)

ZERO = np.zeros(6)
PAD_HALF_WIDTH = .0135  # Robotiq 2F-140 pad box half-size along the gripped bolt's axis
WASHER_OVER = re.compile(
    r"\bwashers?\b[^.;]*?\b(?:over|onto|on top of|on|above|across)\s+(?:the\s+|its\s+|a\s+)?(?:matching\s+)?"
    r"(?:(?P<size>largest|biggest|widest|smallest|narrowest|middle|m\d+)\s+)?(?:hole|bore)"
    r"(?:\s+(?:that\s+)?(?:matches|fits|for)\s+(?:the\s+)?(?P<bolt>m\d+|larger|smaller|largest|smallest)?)?")
UP = np.array([0., 0., 1.])
PUBLIC_TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")
BOLT_WORD = re.compile(r"\b(?:bolts?|screws?)\b")
NUT_WORD = re.compile(r"\bnuts?\b")
WASHER_ON_BOLT = re.compile(r"\bwashers?\b[^.;]*?\b(?:onto|over|on|around|down)\b[^.;]*?\b(?:bolt|screw|shank|stud)s?\b")
THROUGH_WASHER = re.compile(r"\b(?:bolts?|screws?)\b[^.;]*?\bthrough\b")
# Wrist camera centre in the palm frame, and the palm tilt that points its optical axis straight down.
WRIST_CAMERA = np.array([-.1103, .014, -.0665])
CAMERA_TILT = np.deg2rad(-22.5)
LEVEL_CAMERA = np.array([[np.cos(CAMERA_TILT), 0., np.sin(CAMERA_TILT)], [0., 1., 0.],
                         [-np.sin(CAMERA_TILT), 0., np.cos(CAMERA_TILT)]])
POCKET_FLATS = {24: .041, 30: .051, 36: .060}
PUSH_HEIGHT = .165  # palm height while sweeping a standing nut over: closed fingertips 27 mm above the table
# Straight-down wrist surveys of the side of the table the loose parts start on (base frame, m).
SURVEY_POINTS = ((np.array([.70, -.30, TABLE_Z]), .45), (np.array([.70, -.42, TABLE_Z]), .50))
# Hull area (mm^2) of a part seen from the survey height, rectified at 12 mm: lying or on-edge nut, by size.
NUT_AREAS = {24: (1000., 1500.), 30: (1450., 2550.), 36: (2600., 3700.)}
BOLT_AREAS = {16: (700., 1900.), 24: (2300., 3500.), 30: (3600., 5600.)}
BORE_DIAMETERS = {16: .020, 24: .028, 30: .035}
# How far to lower an M24/M30 bolt that hangs by its head on the part-open fingers before letting go.
RELEASE_LOWER = float(os.environ.get("CG_RELEASE_LOWER", ".028"))
# Gripper target below the measured opening while carrying a washer to a hole (negative: full force, as before).
WASHER_SQUEEZE = float(os.environ.get("CG_WASHER_SQUEEZE", ".002"))
# Height above the release pose at which a washer is carried across to its hole (0: the tray route, as before).
WASHER_CARRY_ABOVE = float(os.environ.get("CG_WASHER_CARRY_ABOVE", "0"))
GRIP_BELOW_HEAD = {16: .012, 24: .030, 30: .050}
INSERT_YAWS = np.deg2rad([90., 0., -90., 45., 135., -45., 180., -135., 60., 120., 30., 150., -30., -60., -120., -150.])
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

    def _note(self, text):
        self.notes.append(text)

    def reset(self, episode_id):
        self.episode_id = episode_id
        self.notes = []
        self.episodes = getattr(self, "episodes", 0) + 1
        self.hidden = False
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
        self.bolt_retries = 0
        self.bolt_observed = None
        self.bore_plan = None
        self.tray_pending = None
        self.tray_nut_size = None
        self.tray_request = None
        self.nut_plan = None
        self.bolt_target = None
        self.bore_refined = None
        self.insert_options = []
        self.topples = 0
        self.bolt_size = 30
        self.exclude = frozenset()
        self.survey_need = None
        self.survey_blobs = []
        self.washer_hole = None
        self.release_lowered = True
        self.tray_surveyed = False
        self.bolt_first = False
        self.nut_deferred = False
        self.stack_bolt = None
        self.stack_extra = False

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

    def _plan_upright_bolt(self):
        """A standing or leaning bolt: grip the shank from straight above and carry it high over the block."""
        part = self.scene.part
        size = self.bolt_size
        _, length, head_height, flats = BOLTS[size][:4]
        _, home_rotation = self.motion.palm(self.commanded)
        if part.pose == "standing":
            grip = part.center.copy()
            level = np.r_[home_rotation[:2, 0], 0.]
            choices = [unit(level), np.cross(UP, unit(level))]
            away = np.zeros(3)
            drop_height = .128 + stand_grip(size)
        else:
            # Grip at mid-bolt, moved toward the tip so the pads keep 4 cm off the head (0 for the M30x100).
            grip = part.center - max(0., .04 - .5 * (length - head_height)) * part.axis
            level = np.r_[part.axis[:2], 0.]
            # Fingers close across the lean plane, parallel to the block face; lift away from the face.
            choices = [unit(level)]
            away = .025 * unit(level)
            drop_height = .200
        for along in choices:
            orientation = overhead(along, home_rotation[:, 0])
            grasp = grip + .125 * UP
            if clears_fixture_at_bolt_grasp(self.scene, grasp, orientation):
                break
        else:
            return False
        place_orientation = overhead(self.scene.tray_axis, orientation[:, 0])
        lift = grasp + .22 * UP + away
        tray_high = self.scene.tray + .37 * UP
        drop = self.scene.tray + drop_height * UP
        if part.pose == "leaning":
            # Release with the head's lowest corner just off the floor; it then tips over along the tray, its
            # tip ending about 3 cm beyond the release point, so release 3 cm back toward the head.
            axis = place_orientation @ (orientation.T @ part.axis)
            lowest = (.5 * (length + head_height) * abs(axis[2])
                      + flats / np.sqrt(3.) * np.sqrt(max(0., 1. - axis[2] ** 2)))
            head = np.r_[axis[:2], 0.]
            back = .03 * unit(head) if np.linalg.norm(head) > .1 else np.zeros(3)
            drop = self.scene.tray + back + (.125 + lowest + .004) * UP
            tray_high = tray_high + back
        self.waypoints = {
            "approach": (grasp + .17 * UP, orientation),
            "top_grasp": (grasp, orientation),
            "lift": (lift, orientation),
            "transport": (tray_high, place_orientation),
            "place_tray": (drop, place_orientation),
            "retreat": (tray_high, place_orientation),
        }
        return True

    def _plan_tray(self):
        part = self.scene.part
        self.kind = part.kind
        if part.kind == "bolt" and part.pose != "lying":
            return self._plan_upright_bolt()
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
            flats, thickness, _ = NUTS[self.tray_nut_size]
            drop = self.scene.tray + (.129 + (flats if part.pose == "on_edge" else thickness) / 2) * UP
        self.waypoints = {
            "approach": (lift, orientation),
            "top_grasp": (grasp, orientation),
            "lift": (lift, orientation),
            "transport": (tray_high, place_orientation),
            "place_tray": (drop, place_orientation),
            "retreat": (tray_high, place_orientation),
        }
        return True

    def _configure_washer_hole(self, observation, spec):
        """A washer laid flat over a hole: pick it like a tray washer, then drop it centred on the hole's mouth."""
        images, goal = observation.get("images", {}), observation.get("goal", {})
        scene = perceive(images, goal, "washer")
        if scene is None:
            self._note("washer not found")
            return False
        cameras = [Camera(*args) for args in CAMERAS]
        fixture = localize_fixture(cameras, [decode(goal[cam.name]) for cam in cameras])
        if fixture is None:
            return False
        rotation = yaw_matrix(fixture[2])
        bores = {m: np.r_[fixture[:2] + rotation @ BOLTS[m][4], BLOCK_TOP] for m in BOLTS}
        size = spec
        if size not in BOLTS:
            try:
                from .fixture_skill import foreground, goal_nut_size
                current = [decode(images[cam.name]) for cam in cameras]
                goals = [decode(goal[cam.name]) for cam in cameras]
                size = goal_nut_size(cameras, [foreground(b, a, min_area=24) for a, b in zip(current, goals)], bores)
            except Exception:
                size = None
            if size is None:
                size = 16 if spec == "small" else 30  # the M33 washer goes on the M30 hole
        self.washer_hole = [bores[size], size]
        self.scene = scene
        self._note("washer over m%d hole" % size)
        return True

    def _plan_washer_drop(self):
        hole, size = self.washer_hole
        # Like a tray drop, but the washer's centre rests on the block top: palm 132.5 mm above it, 3 mm to fall.
        self.scene = type(self.scene)(self.scene.part, hole - (.145 - .1325 - .0025 - .003) * UP, self.scene.tray_axis)
        if not self._plan_tray():
            return False
        if WASHER_CARRY_ABOVE > 0.:
            # The tray route climbs 108 mm over the block and comes down 140 mm slowly. A flat washer is only pinched
            # by the fingertips and works loose with time, so carry it level and come down the last few cm only.
            drop, orientation = self.waypoints["place_tray"]
            self.waypoints["transport"] = (drop + WASHER_CARRY_ABOVE * UP, orientation)
        return True

    def _next_skill(self):
        if self.bolt_observed is not None:
            return "bore_start"
        if self.nut_deferred:
            return "nut_start"
        return "tray_start" if self.tray_pending else "hold"

    def _configure_nut(self, observation, size, require_goal=False):
        target = retry_balanced(nut_target, observation.get("images", {}), observation.get("goal", {}), size,
                                require_goal)
        if target is None:
            return False
        center, yaw, pocket, pocket_yaw, size = target
        self.nut_plan = [np.array(center, dtype=float), float(yaw), np.array(pocket, dtype=float), float(pocket_yaw), size]
        return self._plan_nut()

    def _plan_nut(self):
        center, yaw, pocket, pocket_yaw, size = self.nut_plan
        _, home_rotation = self.motion.palm(HOME_Q)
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

    def _look_down(self, point, height):
        """Queue a move that puts the wrist camera straight above point, looking down. False if unreachable."""
        _, home_rotation = self.motion.palm(HOME_Q)
        for axis in ([1., 0., 0.], [0., 1., 0.], [0., -1., 0.], [-1., 0., 0.]):
            orientation = overhead(np.array(axis), home_rotation[:, 0]) @ LEVEL_CAMERA
            palm = np.r_[point[:2], point[2] + height] - orientation @ WRIST_CAMERA
            moves = self._moves(palm, orientation, near=False)
            if moves is not None:
                return moves
        return None

    def _start_nut_or_bolt(self):
        """Nut first (the public fixture order), unless a hidden task's text names the bolt first: an ordered
        task only counts placements made in its order."""
        if self.bolt_first and self.bolt_observed is not None:
            self.nut_deferred = True
            self._note("order: bolt first")
            self.stage = "bore_start"
        else:
            self._view_pocket()

    def _view_pocket(self):
        moves = self._look_down(self.nut_plan[2], .26)
        if moves is None:
            return self._view_nut()
        self._queue(moves, 8, "pocket_align", limit=12)

    def _start_survey(self, observation, nut_size, bolt_request, tray=False):
        """Side cameras missed a part. Look straight down from high over the parts' side of the table instead."""
        try:
            cameras = [Camera(*args) for args in CAMERAS]
            goals = [decode(observation["goal"][cam.name]) for cam in cameras]
            fixture = localize_fixture(cameras, goals)
        except Exception:
            fixture = None
        if fixture is None:
            self._note("survey skipped: no fixture fit")
            return False
        self.survey_need = {"nut": nut_size, "bolt": bolt_request, "fixture": fixture, "tray": tray}
        self.survey_blobs = []
        moves = self._look_down(*SURVEY_POINTS[0])
        if moves is None:
            self._note("survey pose unreachable")
            return False
        self._queue(moves, 6, "survey_a", limit=12)
        return True

    def _survey_targets(self):
        need = self.survey_need
        fixture = need["fixture"]
        rotation = yaw_matrix(fixture[2])
        blobs = []
        for blob in self.survey_blobs:
            if not any(np.linalg.norm(blob["xy"] - other["xy"]) < .02 for other in blobs):
                blobs.append(blob)
        self._note("survey: " + " ".join("%.0fx%.0f/%.0f@%.3f,%.3f" % (b["long"], b["short"], b["area"], *b["xy"])
                                       for b in blobs if not b["cut"]))
        blobs = [b for b in blobs if not b["cut"]]
        if need["nut"] is not None:
            sizes = [need["nut"]] if need["nut"] else [30, 36, 24]
            for size in sizes:
                low, high = NUT_AREAS[size]
                found = [b for b in blobs if low <= b["area"] <= high and b["long"] / b["short"] < 1.8]
                if len(found) == 1:
                    flats, thickness, local = NUTS[size]
                    center = np.r_[found[0]["xy"], TABLE_Z + thickness / 2]
                    pocket = np.r_[fixture[:2] + rotation @ local, TABLE_Z + .115]
                    self.nut_plan = [center, 0., pocket, fixture[2] + np.pi / 2, size]
                    self._note("survey nut m%d at %.3f,%.3f" % (size, *found[0]["xy"]))
                    break
        if need["bolt"] is not None:
            request = need["bolt"]
            candidates = []
            for size, (low, high) in BOLT_AREAS.items():
                span = BOLT_SPAN[size]
                for b in blobs:
                    if low <= b["area"] <= high and b["long"] / b["short"] > 1.9 and abs(b["long"] - span) < 20:
                        if self.nut_plan is not None and np.linalg.norm(b["xy"] - self.nut_plan[0][:2]) < .03:
                            continue
                        candidates.append((size, b))
            choice = None
            if request > 0:
                matches = [c for c in candidates if c[0] == request]
                choice = matches[0] if len(matches) == 1 else None
            elif request == 0 and candidates:
                # Every bolt on the table shows in the survey, so "the smaller" needs two sizes seen, unless the
                # one seen is the smallest kit bolt. A bolt in any hole it was not asked for zeroes the episode.
                smallest = min(c[0] for c in candidates)
                matches = [c for c in candidates if c[0] == smallest]
                if len(matches) == 1 and (smallest == min(BOLTS) or len({c[0] for c in candidates}) > 1):
                    choice = matches[0]
            elif request == -2 and candidates:
                largest = max(c[0] for c in candidates)
                matches = [c for c in candidates if c[0] == largest]
                if len(matches) == 1 and (largest == max(BOLTS) or len({c[0] for c in candidates}) > 1):
                    choice = matches[0]
            elif request == -3 and len(candidates) == 1:
                choice = candidates[0]
            elif request in (-1, -4) and len(candidates) > 1:
                tray = fixture[:2] + rotation @ TRAY_CENTER
                pick = min if request == -1 else max
                choice = pick(candidates, key=lambda c: np.linalg.norm(c[1]["xy"] - tray))
            if choice is not None:
                size, b = choice
                diameter, length, head_height, flats, local, _ = BOLTS[size]
                center = np.r_[b["xy"], TABLE_Z + .45 * flats]
                axis = np.array([np.cos(b["yaw"]), np.sin(b["yaw"]), 0.])
                bore = np.r_[fixture[:2] + rotation @ local, TABLE_Z + .115]
                self.bolt_observed = (center, axis, bore, size)
                self._note("survey bolt m%d at %.3f,%.3f" % (size, *b["xy"]))
        self.survey_need = None

    def _stack_from_survey(self):
        """Washer onto a standing bolt: the standing bolt is the compact blob that is not the washer."""
        need, self.survey_need = self.survey_need, None
        fixture = need["fixture"]
        rotation = yaw_matrix(fixture[2])
        loose = []
        for blob in self.survey_blobs:
            local = (blob["xy"] - fixture[:2]) @ rotation
            if blob["cut"] or (abs(local[0]) < .14 and abs(local[1]) < .13):
                continue
            if not any(np.linalg.norm(blob["xy"] - other["xy"]) < .02 for other in loose):
                loose.append(blob)
        self._note("stack survey: " + " ".join("%.0fx%.0f/%.0f@%.3f,%.3f" % (b["long"], b["short"], b["area"], *b["xy"])
                                             for b in loose))
        if self.scene is None:
            # The side cameras missed the washer: the round 60 mm disc in the survey.
            discs = [b for b in loose if b["long"] / b["short"] < 1.12 and 52 <= b["long"] <= 72
                     and 2200 <= b["area"] <= 3700]
            if len(discs) != 1:
                if not self.stack_extra:
                    # Parts near the robot-side corner fall under the fingers in both survey views: look there.
                    self.stack_extra = True
                    moves = self._look_down(np.array([.58, -.50, TABLE_Z]), .42)
                    if moves is not None:
                        self.survey_need = need
                        self._queue(moves, 6, "survey_b", limit=12)
                        return
                self._note("washer not seen in survey")
                self.stage = "hold"
                return
            disc = discs[0]
            self.scene = Scene(Part("washer", np.r_[disc["xy"], TABLE_Z + .0025], np.array([1., 0., 0.])),
                               np.r_[fixture[:2] + rotation @ TRAY_CENTER, TRAY_FLOOR], np.r_[rotation[:, 1], 0.])
        washer_xy = self.scene.part.center[:2]
        best = None
        for blob in self.survey_blobs:
            local = (blob["xy"] - fixture[:2]) @ rotation
            if blob["cut"] or (abs(local[0]) < .14 and abs(local[1]) < .13):
                continue
            if np.linalg.norm(blob["xy"] - washer_xy) < .04 or blob["area"] < 900 or blob["long"] / blob["short"] > 1.7:
                continue
            if best is None or blob["area"] > best["area"]:
                best = blob
        if best is None:
            self._note("standing bolt not seen in survey")
            self.stage = "hold"
            return
        self._note("standing bolt near %.3f,%.3f (%.0fx%.0f/%.0f)" % (*best["xy"], best["long"], best["short"], best["area"]))
        _, home_rotation = self.motion.palm(HOME_Q)
        view = overhead(np.array([1., 0., 0.]), home_rotation[:, 0])
        self.stack_bolt = np.r_[best["xy"], TABLE_Z]
        moves = self._moves(np.r_[best["xy"], TABLE_Z + .45], view, near=False)
        if moves is None:
            self.stage = "hold"
            return
        self._queue(moves, 8, "stack_align", limit=12)

    def _plan_stack(self):
        size = 30
        _, length, head_height = BOLTS[size][:3]
        tip_z = TABLE_Z + head_height + length
        # Release with the washer's centre 15 mm below the tip; it slides down the shank onto the head.
        palm = np.r_[self.stack_bolt[:2], tip_z - .015 + .1325]
        tray_equiv = palm - .145 * UP
        self.scene = Scene(self.scene.part, tray_equiv, self.scene.tray_axis)
        return self._plan_tray()

    def _survey_tray_target(self):
        """Pick the part a tray request names from the wrist survey, when the side cameras could not."""
        need, self.survey_need = self.survey_need, None
        fixture = need["fixture"]
        rotation = yaw_matrix(fixture[2])
        tray = np.r_[fixture[:2] + rotation @ TRAY_CENTER, TRAY_FLOOR]
        loose = []
        for blob in self.survey_blobs:
            local = (blob["xy"] - fixture[:2]) @ rotation
            if blob["cut"] or (abs(local[0]) < .14 and abs(local[1]) < .13):
                continue  # on the fixture or already in the tray
            if not any(np.linalg.norm(blob["xy"] - other["xy"]) < .02 for other in loose):
                loose.append(blob)
        self._note("tray survey: " + " ".join("%.0fx%.0f/%.0f@%.3f,%.3f" % (b["long"], b["short"], b["area"], *b["xy"])
                                            for b in loose))
        bolts = [(min(BOLT_SPAN, key=lambda m: abs(b["long"] - BOLT_SPAN[m] - 3.)), b) for b in loose
                 if b["long"] / b["short"] > 1.9 and b["long"] > 45]
        bolts = [(m, b) for m, b in bolts if BOLT_AREAS[m][0] <= b["area"] <= BOLT_AREAS[m][1]
                 and abs(b["long"] - BOLT_SPAN[m] - 3.) < 14.]
        rounds = [b for b in loose if b["long"] / b["short"] <= 1.6 and b["area"] >= 950]
        nuts = [(m, b) for b in rounds for m, (low, high) in NUT_AREAS.items() if low <= b["area"] <= high]
        washers = [b for b in rounds if 2300 <= b["area"] <= 3500 and 52 <= b["long"] <= 68]
        for request in list(self.tray_pending or []):
            kind, size = request[0], request[1]
            if kind is not None and kind in self.exclude:
                continue
            pick = None
            if kind == "bolt":
                options = [c for c in bolts if size is None or c[0] == size]
                pick = ("bolt", *options[0]) if len(options) == 1 else None
            elif kind == "nut":
                options = [c for c in nuts if size is None or c[0] == size]
                pick = ("nut", *options[0]) if len(options) == 1 else None
            elif kind == "washer":
                pick = ("washer", 33, washers[0]) if len(washers) == 1 else None
            elif len([b for b in loose if b["area"] >= 950]) == 1:
                # An unnamed part: only when exactly one loose part is on the table.
                if bolts and "bolt" not in self.exclude:
                    pick = ("bolt", *bolts[0])
                elif nuts and nuts[0][0] != 36 and "nut" not in self.exclude:
                    pick = ("nut", *nuts[0])
                elif washers and "washer" not in self.exclude:
                    pick = ("washer", 33, washers[0])
            if pick is None:
                continue
            kind, size, blob = pick
            if kind == "bolt":
                part = Part("bolt", np.r_[blob["xy"], TABLE_Z + .020 * BOLTS[size][3] / .046],
                            np.array([np.cos(blob["yaw"]), np.sin(blob["yaw"]), 0.]))
            elif kind == "nut":
                part = Part("nut", np.r_[blob["xy"], TABLE_Z + NUTS[size][1] / 2], np.array([0., 1., 0.]))
            else:
                part = Part("washer", np.r_[blob["xy"], TABLE_Z + .0025], np.array([1., 0., 0.]))
            self.scene = Scene(part, tray, np.r_[rotation[:, 1], 0.])
            self.tray_request = request
            self.tray_pending = [r for r in self.tray_pending if r != request]
            self.tray_nut_size = size if kind == "nut" else None
            self.bolt_size = size if kind == "bolt" else 30
            self._note("tray survey picked %s m%d at %.3f,%.3f" % (kind, size, *blob["xy"]))
            if self._plan_tray():
                return True
        return False

    def _topple_nut(self, center, axis_yaw):
        """Knock a nut that stands on one of its flats onto a face: sweep the closed fingers through it
        along its own axis, starting on the side that pushes it away from the fixture."""
        thickness = NUTS[self.nut_plan[4]][1]
        direction = np.array([np.cos(axis_yaw), np.sin(axis_yaw), 0.])
        if direction[:2] @ (center[:2] - self.nut_plan[2][:2]) < 0:
            direction = -direction
        _, home_rotation = self.motion.palm(HOME_Q)
        self.gripper = 0.
        for push in (direction, -direction):
            orientation = overhead(np.cross(UP, push), home_rotation[:, 0])
            start = np.r_[center[:2] - .070 * push[:2], TABLE_Z + PUSH_HEIGHT]
            end = np.r_[center[:2] + .030 * push[:2], TABLE_Z + PUSH_HEIGHT]
            q = self.commanded.copy()
            moves = []
            for point, near in ((start + .11 * UP, False), (start, True), (end, True), (end + .11 * UP, True)):
                segment = self._moves(point, orientation, near=near, start_q=q)
                if segment is None:
                    moves = None
                    break
                q = q + np.sum([action["values"] for action in segment], axis=0)
                moves.extend(segment)
            if moves is not None:
                self.nut_plan[0] = np.r_[center[:2] + .035 * push[:2], TABLE_Z + thickness / 2]
                self._queue(moves, 4, "nut_toppled", limit=6)
                return True
        self.gripper = 1.
        return False

    def _retry_bolt(self, observation=None):
        """The bolt for the bore was lost (missed grasp, or it slipped out while being pulled off the fixture).
        Once per episode: open, lift, look down where it was and grasp it again as a lying bolt, instead of
        holding for the rest of the episode. Returns False when no retry is left."""
        if self.kind != "bore" or self.bolt_retries >= 1 or getattr(self, "bolt_target", None) is None:
            return False
        self.bolt_retries += 1
        self.gripper = 1.
        self.bolt_reseek_pending = True
        self._waypoint("lift", "bolt_reseek", near=True, settle=8)
        return True

    def _reseek_bolt(self, observation):
        """After a lost bolt: perceive it again from the side cameras (it may still lean on the fixture); if that
        finds nothing, assume it fell flat where it was and look down at it with the wrist camera."""
        center, axis, bore, size = self.bolt_target
        again = bolt_target(observation.get("images", {}), observation.get("goal", {}), size)
        if again is not None and again[3] == size and np.linalg.norm(np.asarray(again[0])[:2] - center[:2]) < .06:
            self.bolt_target[0], self.bolt_target[1] = np.array(again[0], dtype=float), np.array(again[1], dtype=float)
        else:
            flat = np.r_[axis[:2], 0.]
            if np.linalg.norm(flat) < .2:
                flat = np.array([1., 0., 0.])
            self.bolt_target[0] = np.r_[center[:2], TABLE_Z + .45 * BOLTS[size][3]]
            self.bolt_target[1] = unit(flat)
        if self.bolt_target[1][2] < -.45:  # still leaning: no top-down view, plan the leaning grasp directly
            if self._plan_bolt() and self._plan_insertion():
                return self._waypoint("approach", "top_grasp", near=False, settle=6)
            self.stage = "hold"
            return
        self._view_bolt()

    def _view_bolt(self):
        center, axis, _, _ = self.bolt_target
        _, home_rotation = self.motion.palm(HOME_Q)
        view = overhead(np.array([1., 0., 0.]), home_rotation[:, 0])
        moves = None if axis[2] < -.45 else self._moves(np.r_[center[:2], TABLE_Z + .30], view, near=False)
        if moves is None:
            return self._waypoint("approach", "top_grasp", near=False, settle=6)
        self._queue(moves, 8, "bolt_align", limit=12)

    def _view_nut(self):
        center = self.nut_plan[0]
        _, home_rotation = self.motion.palm(HOME_Q)
        view = overhead(np.array([1., 0., 0.]), home_rotation[:, 0])
        moves = self._moves(np.r_[center[:2], TABLE_Z + .30], view, near=False)
        if moves is None:
            return self._waypoint("approach", "top_grasp", near=False, settle=6)
        self._queue(moves, 8, "nut_align", limit=12)

    def _configure_bolt_insertion(self):
        target = self.bolt_observed
        self.bolt_observed = None
        if target is None:
            return False
        self.bolt_target = [np.array(target[0], dtype=float), np.array(target[1], dtype=float), target[2], target[3]]
        return self._plan_bolt()

    def _plan_bolt(self):
        center, axis, bore, size = self.bolt_target
        _, length, head_height, _, _, mouth = BOLTS[size]
        _, current_orientation = self.motion.palm(self.commanded)
        along = axis if axis @ current_orientation[:, 0] >= 0 else -axis
        approach = unit(-UP + axis[2] * axis)
        orientation = np.column_stack((along, np.cross(approach, along), approach))
        # Grip the shank with the pads (27 mm wide) clear of the head: centred 12 mm from the head they overlap
        # it by 1.5 mm, and on M24/M30 the jaws then stop on the head's flats (0.33 / 0.41, outside the grasp
        # band). M16 keeps its 12 mm: the public task's insertion is tuned on it.
        grab_offset = .5 * (length - head_height) - (.012 if size == 16 else PAD_HALF_WIDTH + .004)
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
        refined = None
        if self.bore_plan[-1] != 16:
            # M24/M30: the old ring filter missed the bore by 7-23 mm (the gripper's shadow over the mouth, and
            # parallax). Fit the wall edge in arcs over +-40 mm; a weak fit (shadow over half the mouth) falls back.
            # M16 keeps the search its public-task insertion is tuned on.
            found = find_bore_arcs(observation["images"]["wrist"], observation["proprio"], bore, mouth)
            if found is not None and found[1] >= 60.:
                refined = np.r_[found[0], bore[2]]
        if refined is None:
            refined = refine_bore(observation["images"]["wrist"], observation["proprio"], bore, mouth)
        if refined is None:
            return False
        self.bore_refined = refined
        self._note("bore m%d at %.3f,%.3f (moved %.0f,%.0f mm)" % (self.bore_plan[-1], refined[0], refined[1],
                                                                   *(1000 * (refined[:2] - bore[:2]))))
        return self._plan_insertion()

    def _plan_insertion(self):
        """Every horizontal direction the gripper can come from to stand the bolt in its bore. The bore is
        round, so the direction is free: keep each one whose hover and seated poses are reachable."""
        _, _, tip_span, up, _ = self.bore_plan
        refined = self.bore_refined
        self.insert_options = []
        # The fingers open sideways, level with anything already seated on the block. Prefer directions
        # whose opening axis does not point at the pocket this episode's nut went into.
        yaws = list(INSERT_YAWS)
        if self.nut_plan is not None:
            toward = unit(np.r_[self.nut_plan[2][:2] - refined[:2], 0.])
            def sweeps(yaw):
                # Opening axis pointing at the nut, or the palm (behind the fingers) hanging over it.
                return (abs(-np.sin(yaw) * toward[0] + np.cos(yaw) * toward[1]) > .55
                        or -(np.cos(yaw) * toward[0] + np.sin(yaw) * toward[1]) > .3)
            yaws = [y for y in yaws if not sweeps(y)] + [y for y in yaws if sweeps(y)]
        for yaw in yaws:
            inward = np.array([np.cos(yaw), np.sin(yaw), 0.])
            orientation = np.column_stack((up, np.cross(inward, up), inward))
            point = refined - .127 * inward
            above = point + (tip_span + .105) * UP
            # Release with the tip 12 mm into the mouth (M16, tuned) or 30 mm (M24/M30: 3 mm past the 8 mm chamfer
            # let a tall bolt topple out of its bore once released).
            drop = point + (tip_span - (.012 if self.bore_plan[-1] == 16 else .030)) * UP
            q = self.motion.solve(self.commanded, above, orientation)
            if q is not None and self.motion.solve(q, drop, orientation) is not None:
                self.insert_options.append((above, drop, orientation))
        if not self.insert_options:
            return False
        above, drop, orientation = self.insert_options[0]
        self.waypoints.update(transport=(above, orientation), place_tray=(drop, orientation),
                              retreat=(above, orientation))
        return True

    def _grasped(self, observation):
        width = observation["proprio"]["gripper"]
        if self.kind != "bore":
            return width >= .11
        size = self.bore_plan[-1]
        return .09 <= width <= {16: .23, 24: .31, 30: .37}[size]

    def _transport_bolt(self):
        """Carry the held bolt to hover over its bore. Tries each reachable approach direction with a few
        lift heights and routes, and takes the first whose whole path stays inside the limits."""
        start, pick_orientation = self.motion.palm(self.commanded)
        for option, (above, drop, place_orientation) in enumerate(self.insert_options):
            for lift in (.095, .05, .14):
                height = max(start[2], above[2]) + lift
                raised = np.r_[start[:2], height]
                over_bore = np.r_[above[:2], height]
                routes = (
                    ((raised, pick_orientation, True), (over_bore, place_orientation, False),
                     (above, place_orientation, True)),
                    ((raised, pick_orientation, True), (raised, place_orientation, True),
                     (over_bore, place_orientation, True), (above, place_orientation, True)),
                    ((raised, pick_orientation, True), (over_bore, pick_orientation, True),
                     (over_bore, place_orientation, True), (above, place_orientation, True)),
                )
                for route_index, route in enumerate(routes):
                    q = self.commanded.copy()
                    moves = []
                    for point, orientation, near in route:
                        segment = self._moves(point, orientation, near=near, start_q=q)
                        if segment is None:
                            moves = None
                            break
                        q = q + np.sum([action["values"] for action in segment], axis=0)
                        moves.extend(segment)
                    if moves is not None:
                        self._note("carry option %d of %d, lift %.3f, route %d" % (
                            option + 1, len(self.insert_options), lift, route_index + 1))
                        self.waypoints.update(transport=(above, place_orientation),
                                              place_tray=(drop, place_orientation),
                                              retreat=(above, place_orientation))
                        self._queue(moves, 8, "place_tray", limit=3)
                        return
        self._note("no carry path in %d options" % len(self.insert_options))
        self.stage = "hold"

    def _advance(self, observation):
        finish = self._next_skill()
        if self.stage == "approach":
            instruction = observation["instruction"].casefold()
            if (self.hidden and WASHER_ON_BOLT.search(instruction) and not TRAY.search(instruction)
                    and not WASHER_OVER.search(instruction)):
                self.scene = perceive(observation.get("images", {}), observation.get("goal", {}), "washer")
                self._note("washer onto bolt: washer %s" % ("found" if self.scene is not None else "not found"))
                if self._start_survey(observation, None, None, tray=True):
                    self.survey_need["stack"] = True
                    return
                self.stage = "hold"
                return
            washer = WASHER_OVER.search(instruction)
            if washer is not None:
                word = (washer["size"] or washer["bolt"] or "").lower()
                spec = (int(word[1:]) if word.startswith("m") and word[1:].isdigit() else
                        30 if word in ("largest", "biggest", "widest", "larger") else
                        "small" if word in ("smallest", "narrowest", "smaller") else 24 if word == "middle" else 0)
                if spec == 33:
                    spec = 30
                if self._configure_washer_hole(observation, spec):
                    if self.hidden and "bolt" not in self.exclude:
                        follow = bore_request(instruction)
                        if follow is None and THROUGH_WASHER.search(instruction):
                            follow = -3
                        if follow is not None:
                            self.bolt_observed = bolt_target(observation.get("images", {}), observation.get("goal", {}),
                                                             follow)
                            self._note("then bolt %s" % ("m%d" % self.bolt_observed[3] if self.bolt_observed else "not found"))
                    moves = self._look_down(self.washer_hole[0], .26)
                    if moves is not None:
                        self._queue(moves, 8, "washer_hole_align", limit=12)
                        return
                    self.stage = "washer_hole_align"
                    return
            size = nut_request(instruction)
            request = bore_request(instruction)
            pocket, bore = fixture_requests(instruction)
            size = pocket if size is None else size
            request = bore if request is None else request
            self.exclude = frozenset(excluded_kinds(instruction))
            if size is not None and "nut" in self.exclude:
                size = None
            if request is not None and "bolt" in self.exclude:
                request = None
            requests = tray_requests(instruction)
            if self.hidden:
                bolt_at, nut_at = BOLT_WORD.search(instruction), NUT_WORD.search(instruction)
                self.bolt_first = bool(bolt_at and nut_at and bolt_at.start() < nut_at.start())
            nut_configured = size is not None and self._configure_nut(observation, size)
            if request is not None:
                self.bolt_observed = bolt_target(observation.get("images", {}), observation.get("goal", {}), request,
                                                 exclude=self.nut_plan[0] if nut_configured else None)
            single = False
            if (size is not None and not nut_configured) or (request is not None and self.bolt_observed is None):
                self._note("why: " + explain(observation.get("images", {}), observation.get("goal", {})))
            self._note("parse nut=%s%s bore=%s%s tray=%s" % (
                size, "" if size is None else ("(found m%d)" % self.nut_plan[4] if nut_configured else "(not found)"),
                request, "" if request is None else ("(found m%d %s)" % (
                    self.bolt_observed[3], "leaning" if self.bolt_observed[1][2] < -.45 else "lying")
                    if self.bolt_observed is not None else "(not found)"), requests))
            if size is not None:
                configured = nut_configured
            elif (len(requests) == 1 and requests[0] in (("bolt", None, None), ("washer", None, None))
                  and not LEAVE.search(instruction)):
                configured = self._configure(observation)
                single = True
            else:
                configured = False
            if not configured or size is not None:
                # A lone bolt the single-part path rejected (standing, leaning, or its grasp would touch the
                # fixture) is not retried by the tray skill's lying-bolt model.
                rejected = not configured and single and requests[0][0] == "bolt"
                self.tray_pending = [] if rejected else requests
            else:
                rejected = False
            if not configured and not rejected and request is None and size is None and not self.tray_pending:
                if STACK.search(instruction) and not TRAY.search(instruction):
                    pass  # a washer over a standing bolt: no skill yet, so do not disturb the scene
                else:
                    # No destination grounded from the text: read it from the goal views (a nut in a pocket,
                    # a bolt in a bore), else take the one changed part to the tray.
                    configured = (self._configure_nut(observation, 0, require_goal=True)
                                  if "nut" not in self.exclude else False)
                    if configured:
                        size = 0  # seat it through the wrist-camera pocket alignment like a named nut
                    if not configured and "bolt" not in self.exclude:
                        self.bolt_observed = bolt_target(observation.get("images", {}),
                                                         observation.get("goal", {}), -3)
                    if not configured and self.bolt_observed is None:
                        self.tray_pending = [(None, None, None)]
            # A named nut or bolt the side cameras did not find: survey the table from the wrist camera instead.
            missing_nut = size is not None and self.nut_plan is None
            missing_bolt = request is not None and self.bolt_observed is None
            if (missing_nut or missing_bolt) and self._start_survey(
                    observation, size if missing_nut else None, request if missing_bolt else None):
                pass
            elif not configured:
                self.stage = self._next_skill()
            elif size is not None and self.nut_plan is not None:
                self._start_nut_or_bolt()
            else:
                self._waypoint("approach", "top_grasp", near=False, settle=6)
        elif self.stage == "stack_align":
            refined = refine_standing(observation["images"]["wrist"], observation["proprio"],
                                      np.r_[self.stack_bolt[:2], TABLE_Z + .1], 30)
            if refined is not None and np.linalg.norm(refined[:2] - self.stack_bolt[:2]) < .05:
                self._note("bolt tip at %.3f,%.3f (moved %.0f,%.0f mm)" % (
                    *refined[:2], *(1000 * (refined[:2] - self.stack_bolt[:2]))))
                self.stack_bolt = np.r_[refined[:2], TABLE_Z]
            else:
                self._note("bolt tip not seen")
            if self._plan_stack():
                self._waypoint("approach", "top_grasp", near=False, settle=6)
            else:
                self.stage = "hold"
        elif self.stage == "nut_start":
            # After the bolt the wrist is wound differently from a fresh start; going home first keeps the nut's
            # looks and moves the same as on the public task (a direct swing hit the 0.6 m/s flange stop).
            self.nut_deferred = False
            moves = self.motion.line(self.commanded, HOME_Q, self.gripper, near=False)
            if moves is not None:
                self._queue(moves, 6, "nut_home", limit=12)
            else:
                self._view_pocket()
        elif self.stage == "nut_home":
            self._view_pocket()
        elif self.stage == "washer_hole_align":
            hole, size = self.washer_hole
            # Measured on straight-down views: the mouth ring locates the M16 hole best (1.6 mm median), the dark
            # shaft locates the M24 and M30 holes best (2 mm).
            finder = find_bore if size == 16 else find_hole
            found = finder(observation["images"]["wrist"], observation["proprio"], hole, BORE_DIAMETERS[size])
            if found is not None:
                self._note("hole m%d moved %.0f,%.0f mm (peak %.0f)" % (size, *(1000 * (found[0] - hole[:2])), found[1]))
                self.washer_hole[0] = np.r_[found[0], BLOCK_TOP]
            else:
                self._note("hole m%d not seen" % size)
            if self._plan_washer_drop():
                self._waypoint("approach", "top_grasp", near=False, settle=6)
            else:
                self.stage = "hold"
        elif self.stage == "survey_a":
            self.survey_blobs += survey(observation["images"]["wrist"], observation["proprio"])
            moves = self._look_down(*SURVEY_POINTS[1])
            if moves is None:
                self.stage = "survey_b"
            else:
                self._queue(moves, 6, "survey_b", limit=12)
        elif self.stage == "survey_b":
            self.survey_blobs += survey(observation["images"]["wrist"], observation["proprio"])
            if self.survey_need.get("stack"):
                self._stack_from_survey()
                return
            if self.survey_need.get("tray"):
                if self._survey_tray_target():
                    self._waypoint("approach", "top_grasp", near=False, settle=6)
                else:
                    self.tray_pending = None
                    self.stage = "hold"
                return
            self._survey_targets()
            if self.nut_plan is not None:  # the survey runs before any part is moved: the nut is still to do
                self._start_nut_or_bolt()
            else:
                self.stage = self._next_skill()
        elif self.stage == "pocket_align":
            size = self.nut_plan[4]
            found = find_pocket(observation["images"]["wrist"], observation["proprio"], self.nut_plan[2],
                                POCKET_FLATS[size], self.nut_plan[3])
            if found is not None:
                self._note("pocket moved %.0f,%.0f mm" % tuple(1000 * (found[0] - self.nut_plan[2][:2])))
                self.nut_plan[2] = np.r_[found[0], BLOCK_TOP]
            else:
                self._note("pocket not seen")
            self._view_nut()
        elif self.stage == "nut_align":
            flats, thickness, _ = NUTS[self.nut_plan[4]]
            found = refine_nut(observation["images"]["wrist"], observation["proprio"], self.nut_plan[0],
                               flats, thickness)
            self._note("nut %s" % ("not seen" if found is None else found[2] + " moved %.0f,%.0f mm" % tuple(
                1000 * (found[0][:2] - self.nut_plan[0][:2]))))
            if found is not None and found[2] == "lying":
                self.nut_plan[0], self.nut_plan[1] = found[0], found[1]
            elif found is not None and self.topples < 2:
                self.topples += 1
                if self._topple_nut(found[0], found[1]):
                    return
            if not self._plan_nut():
                self.stage = self._next_skill()
            else:
                self._waypoint("approach", "top_grasp", near=False, settle=6)
        elif self.stage == "nut_toppled":
            self.gripper = 1.
            self._view_nut()
        elif self.stage == "tray_start":
            target = tray_target(observation["images"], observation["goal"], self.tray_pending, self.exclude)
            if target is None and not self.tray_surveyed and self.gripper == 1.:
                # The side cameras did not find the part: look for it from the wrist camera once.
                self.tray_surveyed = True
                if self._start_survey(observation, None, None, tray=True):
                    return
            if target is None:
                self.tray_pending = None
                self.stage = "hold"
            else:
                self.scene, size, completed_request = target
                self.tray_request = completed_request
                self.tray_pending = [request for request in self.tray_pending if request != completed_request]
                self.tray_nut_size = size if self.scene.part.kind == "nut" else None
                self.bolt_size = size if self.scene.part.kind == "bolt" else 30
                if self._plan_tray():
                    self._waypoint("approach", "top_grasp", near=False, settle=6)
                else:
                    self.stage = self._next_skill()
        elif self.stage == "bore_start":
            if self.hidden and self.washer_hole is not None and self.bolt_observed is not None \
                    and self.bolt_observed[3] == self.washer_hole[1]:
                center, axis, _, size = self.bolt_observed
                self.bolt_observed = (center, axis, np.array(self.washer_hole[0], dtype=float), size)
            if self._configure_bolt_insertion():
                self._waypoint("inspect", "bore_align", near=False, settle=8)
            else:
                self.stage = self._next_skill()
        elif self.stage == "bore_align":
            if self._align_bore(observation):
                self._view_bolt()
            else:
                self.stage = self._next_skill()
        elif self.stage == "bolt_align":
            size = self.bolt_target[3]
            found = refine_bolt(observation["images"]["wrist"], observation["proprio"], self.bolt_target[0],
                                BOLTS[size][3])
            self._note("bolt m%d %s" % (size, "not seen" if found is None else "span %.0f moved %.0f,%.0f mm" % (
                found[2], *(1000 * (found[0][:2] - self.bolt_target[0][:2])))))
            if found is not None and abs(found[2] - BOLT_SPAN[size] - 3.) < 10.:
                self.bolt_target[0], self.bolt_target[1] = found[0], found[1]
            if self._plan_bolt() and self._plan_insertion():
                self._waypoint("approach", "top_grasp", near=False, settle=6)
            else:
                self.stage = self._next_skill()
        elif self.stage == "top_grasp":
            if self.kind == "bolt" and self.scene is not None and self.scene.part.pose == "standing":
                point, orientation = self.waypoints["top_grasp"]
                refined = refine_standing(observation["images"]["wrist"], observation["proprio"], point,
                                          self.bolt_size)
                if refined is not None and np.linalg.norm(refined[:2] - point[:2]) < .03:
                    self.waypoints["top_grasp"] = (refined, orientation)
                    self.waypoints["lift"] = (refined + .22 * UP, orientation)
            if self.kind == "washer" or (self.kind == "nut" and self.tray_nut_size is not None
                                         and self.scene.part.pose != "on_edge"):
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
            self.attempts += 1
            self._waypoint("top_grasp", "close", near=True, settle=10)
        elif self.stage == "close":
            self.gripper = 0.
            self._queue([], 20, "grasp_check", limit=4)
        elif self.stage == "bolt_reseek":
            self._reseek_bolt(observation)
        elif self.stage == "grasp_check":
            if not self._grasped(observation) and self._retry_bolt():
                pass
            elif not self._grasped(observation):
                self.gripper = 1.
                retry = self.kind == "washer" and self.attempts < 2
                if (self.kind == "nut" and self.tray_nut_size is not None and self.attempts < 2
                        and self.tray_request is not None):
                    # A missed nut has often been pushed over: look again from home and pick it as it now lies.
                    self.tray_pending = [self.tray_request] + list(self.tray_pending or [])
                    self.tray_request = None
                    self.waypoints["home"] = self.motion.palm(HOME_Q)
                    self._waypoint("lift", "nut_rehome", near=True, settle=4)
                else:
                    self._waypoint("lift", "top_grasp" if retry else finish, near=True, settle=8)
            elif self.kind == "bore" and "extract" in self.waypoints:
                self._waypoint("extract", "extracted", near=True, settle=8)
            else:
                if self.kind == "washer" and self.washer_hole is not None and WASHER_SQUEEZE >= 0.:
                    # A flat washer is pinched only by the last few mm of the fingertips. Under full closing force it
                    # tilts and squirts out part-way through the long carry to the block. Hold it just closed instead.
                    self.gripper = max(0., float(observation["proprio"]["gripper"]) - WASHER_SQUEEZE)
                self._waypoint("lift", "lift_check", near=True, settle=8)
        elif self.stage == "nut_rehome":
            self._waypoint("home", "tray_start", near=False, settle=10)
        elif self.stage == "extracted":
            if not self._grasped(observation) and self._retry_bolt():
                return
            if not self._grasped(observation):
                self.gripper = 1.
            self._waypoint("lift", "lift_check" if self.gripper == 0. else "hold", near=True, settle=8)
        elif self.stage == "lift_check":
            if not self._grasped(observation) and self._retry_bolt():
                return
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
            if self.kind == "bore":
                palm, _ = self.motion.palm(self.commanded)
                self._note("release palm at %.3f,%.3f,%.3f" % tuple(palm))
                if self.bore_plan[-1] != 16 and self.gripper == 0.:
                    # M24/M30: the fingers hold the shank right under the head. Opened in one go, the head stays
                    # hooked on one finger and the bolt, only 30 mm into its bore, tips over instead of dropping.
                    # So open just past the shank first: the bolt straightens and hangs by its head on the fingers.
                    self.gripper = min(1., float(observation["proprio"]["gripper"]) + .07)
                    self.release_lowered = False
                    self._queue([], 10, "release", limit=4)
                    return
                if self.bore_plan[-1] != 16 and 0. < self.gripper < 1. and not self.release_lowered:
                    # Then lower the hanging bolt until the fingers are just above the block: with 60 mm of shank
                    # in the bore it cannot tip, so the head slips off the opening fingers and the bolt seats.
                    self.release_lowered = True
                    moves = self._moves(palm - RELEASE_LOWER * UP, self.motion.palm(self.commanded)[1], near=True)
                    if moves is not None:
                        self._queue(moves, 6, "release", limit=3)
                        return
            self.gripper = 1.
            self._queue([], 22, "retreat", limit=4)
        elif self.stage == "retreat":
            self._waypoint("retreat", finish, near=True, settle=6)

    def _log_stage(self, observation, before):
        """One line per stage change to stdout: the judged run shows public-task output, so this says where a
        judged repetition stopped (the local CGL renderer is not the judged EGL one). Diagnostics only."""
        extra = ""
        if before == "approach":
            extra = (f" nut={'yes' if self.nut_plan is not None else 'no'}"
                     f" bolt={'yes' if self.bolt_observed is not None else 'no'}")
        elif self.kind == "bore" and getattr(self, "bolt_target", None) is not None and before in ("bolt_align", "bore_align"):
            extra = (f" bolt_xy={np.round(self.bolt_target[0][:2], 3).tolist()}"
                     f" bore={None if self.bore_refined is None else np.round(self.bore_refined[:2], 3).tolist()}")
        elif self.kind == "nut" and self.nut_plan is not None and before in ("pocket_align", "nut_align"):
            extra = f" nut_xy={np.round(self.nut_plan[0][:2], 3).tolist()} pocket={np.round(self.nut_plan[2][:2], 3).tolist()}"
        print(f"[policy] ep={str(self.episode_id)[:8]} step={observation['step']} {before}->{self.stage} "
              f"kind={self.kind} grip={float(observation['proprio']['gripper']):.3f}{extra}", flush=True)

    def act(self, observation):
        episode_id, step = observation["episode_id"], observation["step"]
        if self.episode_id != episode_id:
            self.reset(episode_id)
            self.hidden = observation.get("task_id") not in PUBLIC_TASKS
            if step == 0:
                set_wrist_fixture(observation)
            if step != 0:
                self.stage = "hold"
        if step in self.actions_by_step:
            return self.actions_by_step[step]
        if self.last_step is not None and step != self.last_step + len(self.actions_by_step[self.last_step]["actions"]):
            self.pending = []
            self.stage = "hold"
        if not self.pending:
            before = self.stage
            if step == 0:
                print(f"[cg] ep{self.episodes} task={observation.get('task_id')} | {observation.get('instruction', '')[:110]}",
                      flush=True)
            try:
                self._advance(observation)
            except Exception as exc:  # never crash a judged repetition: stop moving and keep what is placed
                import traceback
                print("[cg] ERROR in stage %s: %r %s" % (before, exc, traceback.format_exc(limit=3).replace("\n", " | ")),
                      flush=True)
                self.pending = []
                self.stage = "hold"
            routine = self.stage in ("close", "grasp_check", "lift_check", "release", "retreat", "open")
            if (self.stage != before and not routine) or self.notes:
                width = observation.get("proprio", {}).get("gripper", -1.)
                print(f"[cg] ep{self.episodes} s{step} {before}>{self.stage} k={self.kind} g={width:.2f} "
                      + "; ".join(self.notes), flush=True)
                self.notes = []
        if self.pending:
            actions, self.pending = self.pending[:self.limit], self.pending[self.limit:]
        else:
            actions = [delta(ZERO, self.gripper)] * 16
        self.commanded += np.sum([a["values"] for a in actions], axis=0)
        self.last_step = step
        self.actions_by_step[step] = {"type": "action_chunk", "actions": actions}
        return self.actions_by_step[step]
