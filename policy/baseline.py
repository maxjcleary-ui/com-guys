"""Scripted RGB-only pick-and-place baseline: move the task part (a bolt) into the fixture tray.

No depth and no learned model. Per episode:
  1. locate   step 0: difference the live and goal wrist images. The changed pixels off the blue fixture are
              the part where it starts, the changed pixels on the fixture are where it must end up. Both are
              cast onto the table plane through the wrist camera, whose pose is exact from joint angles.
  2. look     move the wrist camera straight above the part and segment it (bright, unsaturated pixels on the
              dark table) for its centre, long axis and length: a long blob is a lying bolt, a short one upright.
  3. grasp    descend with the fingers across the long axis, close, lift.
  4. place    carry over the goal spot, lower into the tray, open, retreat.
Motion is damped-least-squares IK on the UR12e chain (policy/kin.py), speed-limited below the protective stop.
`self.stage` and `self.debug` expose progress for tools/run_episodes.py.
"""
from __future__ import annotations

import base64
import math
from typing import Any

import cv2
import numpy as np

from policy.kin import HOME_Q, TABLE_Z, WRIST_FOVY, Arm, pixel_rays, rays_to_plane

try:
    from rc_sdk.policy import Policy
except ImportError:  # running outside the starter repo layout
    Policy = object  # type: ignore[assignment,misc]

LOOK_HEIGHT = 0.45  # wrist camera above the table while looking down
TRAVEL_Z = TABLE_Z + 0.36  # palm height for carrying: fingertips clear the 115 mm block
GRASP_Z = {"lying": TABLE_Z + 0.143, "upright": TABLE_Z + 0.178}  # palm height; fingertips reach 0.137 below it
PLACE_LIFT = 0.016  # release this far above the grasp height (tray floor 4 mm + margin)
LYING_MIN_LENGTH = 0.105  # m; the M30x100 bolt is 0.119 long lying, about 0.05 across standing
CHUNK = 8


def _decode(b64: str) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)


def _blue(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (85, 90, 70), (112, 255, 255))


def _largest(mask: np.ndarray, min_area: int = 25, near: tuple[float, float] | None = None) -> np.ndarray | None:
    """Pixels (N, 2 as u, v) of the largest component, or of the component closest to `near`."""
    n, labels, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
    ids = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    if not ids:
        return None
    if near is None:
        best = max(ids, key=lambda i: stats[i, cv2.CC_STAT_AREA])
    else:
        best = min(ids, key=lambda i: np.hypot(cent[i][0] - near[0], cent[i][1] - near[1]))
    v, u = np.nonzero(labels == best)
    return np.stack([u, v], axis=1).astype(float)


def _axis(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Centre, unit long axis and length (2nd to 98th percentile along it) of table-plane points."""
    centre = np.median(xy, axis=0)
    _w, vecs = np.linalg.eigh(np.cov((xy - centre).T))
    axis = vecs[:, -1]
    along = (xy - centre) @ axis
    lo, hi = np.percentile(along, [2, 98])
    return centre + axis * (lo + hi) / 2, axis, float(hi - lo)


def _rot_down(yaw: float) -> np.ndarray:
    """Palm rotation pointing straight down (+z approach) with the fingers opening along (-sin, cos) of yaw."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[-c, -s, 0.0], [-s, c, 0.0], [0.0, 0.0, -1.0]])


def _yaw_across(axis: np.ndarray) -> float:
    """Yaw whose finger-opening direction is perpendicular to `axis`, the one nearest the home yaw (0)."""
    yaw = math.atan2(axis[1], axis[0])
    return (yaw + math.pi / 2) % math.pi - math.pi / 2


class BaselinePolicy(Policy):
    def load(self) -> None:
        self.arm = Arm()
        p, r = self.arm.ee(HOME_Q)
        cp, cr = self.arm.wrist_cam(HOME_Q)
        self._cam_in_palm_pos, self._cam_in_palm_rot = r.T @ (cp - p), r.T @ cr
        self._episode = None

    # ---- perception -------------------------------------------------------------------------------------
    def _locate(self, obs: dict[str, Any]) -> bool:
        live, goal = _decode(obs["images"]["wrist"]), _decode(obs["goal"]["wrist"])
        cam_pos, cam_rot = self.arm.wrist_cam(obs["proprio"]["joint_pos"])
        changed = (cv2.absdiff(live, goal).max(axis=2) > 45).astype(np.uint8) * 255
        changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        fixture = np.zeros_like(changed)
        blue = _largest(cv2.bitwise_or(_blue(live), _blue(goal)), 200)
        if blue is not None:
            cv2.fillConvexPoly(fixture, cv2.convexHull(blue.astype(np.int32)), 255)
        start = _largest(cv2.bitwise_and(changed, cv2.bitwise_not(cv2.dilate(fixture, np.ones((5, 5), np.uint8)))))
        end = _largest(cv2.bitwise_and(changed, fixture))
        if start is None or end is None:
            return False

        def on_table(px: np.ndarray, height: float) -> np.ndarray:
            return rays_to_plane(cam_pos, pixel_rays(px, cam_rot, WRIST_FOVY), TABLE_Z + height)[:, :2]

        self.part_xy = np.median(on_table(start, 0.02), axis=0)
        self.goal_xy, self.goal_axis, _ = _axis(on_table(end, 0.02))
        self.debug.update(part_xy_home=self.part_xy.tolist(), goal_xy=self.goal_xy.tolist())
        return True

    def _look(self, obs: dict[str, Any]) -> bool:
        img = _decode(obs["images"]["wrist"])
        cam_pos, cam_rot = self.arm.wrist_cam(obs["proprio"]["joint_pos"])
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        table = np.median(hsv[40:200, 200:440, 2])
        mask = ((hsv[:, :, 1] < 70) & (hsv[:, :, 2] > max(table + 55, 130))).astype(np.uint8) * 255
        mask[250:, :] = 0  # the gripper fills the bottom of the frame
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        px = _largest(mask, 60, near=(320.0, 180.0))
        if px is None or np.hypot(*(px.mean(axis=0) - (320, 180))) > 130:
            return False
        xy = rays_to_plane(cam_pos, pixel_rays(px, cam_rot, WRIST_FOVY), TABLE_Z + 0.02)[:, :2]
        self.part_xy, self.part_axis, length = _axis(xy)
        self.pose = "lying" if length >= LYING_MIN_LENGTH else "upright"
        self.debug.update(part_xy=self.part_xy.tolist(), length=length, pose=self.pose)
        return True

    # ---- motion -----------------------------------------------------------------------------------------
    def _look_pose(self) -> tuple[np.ndarray, np.ndarray]:
        cam_rot = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # looking down, image up = +x
        rot = cam_rot @ self._cam_in_palm_rot.T
        cam = np.array([self.part_xy[0], self.part_xy[1], TABLE_Z + LOOK_HEIGHT])
        return cam - rot @ self._cam_in_palm_pos, rot

    def _start_look(self) -> None:
        self.look_xy = self.part_xy.copy()
        self.waypoints = [(*self._look_pose(), 1.0, 0.25, 8, "look")]

    def _plan(self) -> list[tuple]:
        """Waypoints (palm position, rotation, gripper, speed m/s, hold steps, stage) after the look."""
        z = GRASP_Z[self.pose]
        grasp_rot = _rot_down(_yaw_across(self.part_axis))
        if self.pose == "lying":  # bolt along the tray: fingers across it
            place_rot = _rot_down(_yaw_across(self.goal_axis))
        else:  # bolt hangs upright: fingers along the tray, clear of the block behind it
            place_rot = _rot_down(_yaw_across(np.array([-self.goal_axis[1], self.goal_axis[0]])))
        part, goal = self.part_xy, self.goal_xy

        def at(xy: np.ndarray, height: float) -> np.ndarray:
            return np.array([xy[0], xy[1], height])

        return [
            (at(part, z + 0.10), grasp_rot, 1.0, 0.25, 0, "approach"),
            (at(part, z), grasp_rot, 1.0, 0.08, 2, "approach"),
            (at(part, z), grasp_rot, 0.0, 0.08, 18, "grasp"),
            (at(part, TRAVEL_Z), grasp_rot, 0.0, 0.15, 0, "lift"),
            (at(goal, TRAVEL_Z), place_rot, 0.0, 0.20, 0, "carry"),
            (at(goal, z + PLACE_LIFT), place_rot, 0.0, 0.10, 4, "lower"),
            (at(goal, z + PLACE_LIFT), place_rot, 0.5, 0.10, 14, "release"),
            (at(goal, TRAVEL_Z), place_rot, 0.5, 0.20, 0, "retreat"),
        ]

    def _drive(self, steps: int) -> list[dict]:
        """Up to `steps` actions along the waypoint list, advancing the tracked joint target."""
        out = []
        while len(out) < steps and self.waypoints:
            pos, rot, grip, speed, hold, stage = self.waypoints[0]
            self.stage, self.grip = stage, grip
            p, r = self.arm.ee(self.q)
            arrived = np.linalg.norm(pos - p) < 1e-3 and np.arccos(np.clip((np.trace(rot @ r.T) - 1) / 2, -1, 1)) < 0.01
            if arrived:
                if self.held >= hold:
                    self.waypoints.pop(0)
                    self.held = 0
                    continue
                self.held += 1
                dq = np.zeros(6)
            else:
                dq = self.arm.step_toward(self.q, pos, rot, speed)
                self.stuck = self.stuck + 1 if not dq.any() else 0
                if self.stuck > 3:  # a limit blocks the way: give up on this waypoint
                    self.debug["blocked_at"] = stage
                    self.waypoints.pop(0)
                    self.stuck = 0
                    continue
            self.q = self.q + dq
            out.append({"type": "joint_delta", "values": dq.tolist(), "gripper": grip})
        return out

    def _hold(self, n: int = 1) -> list[dict]:
        return [{"type": "joint_delta", "values": [0.0] * 6, "gripper": self.grip}] * n

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        if obs["episode_id"] != self._episode or obs["step"] == 0:
            self._episode = obs["episode_id"]
            self.q, self.grip, self.held, self.stuck, self.looks = HOME_Q.copy(), 1.0, 0, 0, 0
            self.waypoints: list[tuple] = []
            self.stage, self.debug = "locate", {}
            if self._locate(obs):
                self.stage = "look"
                self._start_look()
            else:
                self.stage = "lost"
        actions = self._drive(CHUNK)
        if not actions and self.stage == "look":  # settled above the part: look, then plan the rest
            self.looks += 1
            if not self._look(obs):
                self.stage = "lost"
            elif self.looks < 2 and np.linalg.norm(self.part_xy - self.look_xy) > 0.012:
                self._start_look()  # re-centre and look again
            else:
                self.waypoints = self._plan()
            actions = self._drive(CHUNK)
        if not actions:
            if self.stage not in ("lost",):
                self.stage = "done"
            actions = self._hold(CHUNK)
        return {"type": "action_chunk", "actions": actions}
