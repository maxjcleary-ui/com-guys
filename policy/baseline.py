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

from policy.demos import retrieve
from policy.kin import TABLE_Z, WRIST_FOVY, Arm, pixel_rays, rays_to_plane

try:
    from rc_sdk.policy import Policy
except ImportError:  # running outside the starter repo layout
    Policy = object  # type: ignore[assignment,misc]

LOOK_HEIGHT = 0.45  # wrist camera above the table while looking down
LYING_MIN_LENGTH = 0.105  # m; the M30x100 bolt is 0.119 long lying, about 0.05 across standing
CHUNK = 4  # 0.2 s maximum blind horizon at 20 Hz
GRASPED_MIN_OPENING = 0.02
MAX_GRASP_RETRIES = 2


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
        # Camera-in-palm is fixed by the robot model, so any valid joint pose can
        # recover it.  Do not assume the simulator's episode home configuration.
        q0 = np.zeros(6)
        p, r = self.arm.ee(q0)
        cp, cr = self.arm.wrist_cam(q0)
        self._cam_in_palm_pos, self._cam_in_palm_rot = r.T @ (cp - p), r.T @ cr
        self._episode = None

    # ---- perception -------------------------------------------------------------------------------------
    def _locate(self, obs: dict[str, Any]) -> bool:
        live, goal = _decode(obs["images"]["wrist"]), _decode(obs["goal"]["wrist"])
        cam_pos, cam_rot = self.arm.wrist_cam(obs["proprio"]["joint_pos"])
        changed = (cv2.absdiff(live, goal).max(axis=2) > 45).astype(np.uint8) * 255
        changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(changed, connectivity=8)
        components: list[tuple[int, np.ndarray]] = []
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < 25:
                continue
            v, u = np.nonzero(labels == i)
            components.append((int(stats[i, cv2.CC_STAT_AREA]), np.stack([u, v], axis=1).astype(float)))
        components.sort(key=lambda item: item[0], reverse=True)
        components = components[:12]
        if len(components) < 2:
            return False

        def on_table(px: np.ndarray, height: float) -> np.ndarray:
            return rays_to_plane(cam_pos, pixel_rays(px, cam_rot, WRIST_FOVY), TABLE_Z + height)[:, :2]

        world = [(area, px, np.median(on_table(px, 0.02), axis=0)) for area, px in components]
        # The tray is near the measured fixture (roughly x=.60, y=.10 in
        # base_link).  This remains stable across simulator revisions and its
        # distance margin is much wider than the episode fixture jitter.
        tray_nominal = np.array([0.60, 0.10])
        end_i = min(range(len(world)), key=lambda i: np.linalg.norm(world[i][2] - tray_nominal))
        _, end_px, _ = world[end_i]
        starts = [item for i, item in enumerate(world) if i != end_i]
        _, start, _ = max(starts, key=lambda item: (np.linalg.norm(item[2] - tray_nominal), item[0]))
        self.part_xy = np.median(on_table(start, 0.02), axis=0)
        self.goal_xy, self.goal_axis, _ = _axis(on_table(end_px, 0.02))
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
        # A washer is flat and compact.  The exact part classifier will become
        # learned perception; this conservative heuristic only selects between
        # the compact verified templates.
        bbox = np.ptp(px, axis=0)
        area_ratio = len(px) / max(float(bbox[0] * bbox[1]), 1.0)
        self.part_kind = "washer" if self.pose == "upright" and area_ratio < 0.50 else "bolt"
        if self.part_kind == "washer":
            self.pose = "flat"
        self.debug.update(
            part_xy=self.part_xy.tolist(),
            length=length,
            pose=self.pose,
            part_kind=self.part_kind,
            area_ratio=area_ratio,
        )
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
        """Retrieve and transfer an interaction trajectory into this scene."""
        demo = retrieve("bolt_to_tray", self.part_kind, self.pose)
        self.demo = demo
        self.debug.update(
            retrieved_demo=demo.name,
            demo_seed=demo.source_seed,
            demo_score=demo.source_score,
        )
        # A 137 mm finger reach plus an 18 mm real-world table margin.  The
        # simulator-only baseline used 6 mm, which is not acceptable under
        # table-height and camera-calibration error.
        z = TABLE_Z + (0.155 if self.part_kind == "washer" or self.pose == "lying" else 0.178)
        grasp_rot = _rot_down(_yaw_across(self.part_axis))
        if self.pose in ("lying", "flat"):
            place_rot = _rot_down(_yaw_across(self.goal_axis))
        else:
            place_rot = _rot_down(_yaw_across(np.array([-self.goal_axis[1], self.goal_axis[0]])))

        # Rotate horizontal demonstration offsets with the detected object/goal
        # axis, then translate into the current scene.  Vertical offsets remain
        # relative to the demonstrated contact height.
        def transfer(frame: str, offset: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
            origin = self.part_xy if frame == "source" else self.goal_xy
            origin_z = z if frame == "source" else z + demo.target_z_delta
            axis = self.part_axis if frame == "source" else self.goal_axis
            yaw = math.atan2(axis[1], axis[0])
            c, s = math.cos(yaw), math.sin(yaw)
            dx, dy, dz = offset
            xy = origin + np.array([c * dx - s * dy, s * dx + c * dy])
            return np.array([xy[0], xy[1], origin_z + dz]), grasp_rot if frame == "source" else place_rot

        return [
            (*transfer(wp.frame, wp.offset_xyz), wp.gripper, wp.speed, wp.hold, wp.stage)
            for wp in demo.waypoints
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
                    if stage == "interact_grasp" and not self.grasp_verified:
                        self.awaiting_grasp = True
                        break
                    self.waypoints.pop(0)
                    self.held = 0
                    continue
                self.held += 1
                dq = np.zeros(6)
            else:
                dq = self.arm.step_toward(self.q, pos, rot, speed)
                self.stuck = self.stuck + 1 if not dq.any() else 0
                if self.stuck > 3:
                    self.debug["blocked_at"] = stage
                    self.stage = "blocked_safe_hold"
                    self.waypoints.clear()
                    self.stuck = 0
                    break
            self.q = self.q + dq
            out.append({"type": "joint_delta", "values": dq.tolist(), "gripper": grip})
        return out

    def _hold(self, n: int = 1) -> list[dict]:
        self.arm.reset_motion()
        return [{"type": "joint_delta", "values": [0.0] * 6, "gripper": self.grip}] * n

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        if obs["episode_id"] != self._episode or obs["step"] == 0:
            self._episode = obs["episode_id"]
            self.q = np.asarray(obs["proprio"]["joint_pos"], dtype=float).copy()
            self.grip, self.held, self.stuck, self.looks = float(obs["proprio"]["gripper"]), 0, 0, 0
            self.retries, self.retry_pending = 0, False
            self.grasp_verified, self.awaiting_grasp = False, False
            self.waypoints: list[tuple] = []
            self.stage, self.debug = "locate", {}
            if self._locate(obs):
                self.stage = "look"
                self._start_look()
            else:
                self.stage = "lost"
        else:
            # Close the loop on the measured arm rather than assuming every
            # requested delta was achieved without a clamp or contact.
            self.q = np.asarray(obs["proprio"]["joint_pos"], dtype=float).copy()

        if self.awaiting_grasp:
            measured = float(obs["proprio"]["gripper"])
            self.debug["gripper_after_close"] = measured
            self.awaiting_grasp = False
            if measured > GRASPED_MIN_OPENING:
                self.grasp_verified = True
                if self.waypoints and self.waypoints[0][-1] == "interact_grasp":
                    self.waypoints.pop(0)
                self.held = 0
            elif self.retries < MAX_GRASP_RETRIES:
                self.retries += 1
                self.debug["grasp_retries"] = self.retries
                p, r = self.arm.ee(self.q)
                self.grip = 1.0
                self.waypoints = [
                    (p + np.array([0.0, 0.0, 0.12]), r, 1.0, 0.08, 4, "retry_retreat"),
                ]
                self.retry_pending = True
                self.held = 0
                self.grasp_verified = False
            else:
                self.stage = "grasp_failed_safe_hold"
                self.waypoints.clear()

        actions = self._drive(CHUNK)
        if not actions and self.retry_pending and not self.waypoints:
            self.retry_pending = False
            self.stage = "look"
            self._start_look()
            actions = self._drive(CHUNK)
        if not actions and self.stage == "look":  # settled above the part: look, then plan the rest
            self.looks += 1
            if not self._look(obs):
                self.stage = "lost"
            elif self.looks < 2 and np.linalg.norm(self.part_xy - self.look_xy) > 0.012:
                self._start_look()  # re-centre and look again
            else:
                self.grasp_verified = False
                self.waypoints = self._plan()
            actions = self._drive(CHUNK)
        if not actions:
            if self.stage not in ("lost", "blocked_safe_hold", "grasp_failed_safe_hold"):
                self.stage = "done"
            actions = self._hold(CHUNK)
        return {"type": "action_chunk", "actions": actions}
