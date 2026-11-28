"""Scripted RGB-only pick-and-place baseline: move the task part (a bolt) into the fixture tray.

No depth and no learned model. Per episode:
  1. locate   pair changed metal regions from both side views before approaching the part.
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
from typing import Any, NamedTuple

import cv2
import numpy as np

from policy.demos import retrieve
from policy.goals import interpret
from policy.kin import SIDE_FOVY, TABLE_Z, WASHER_CLEARANCE, WASHER_FINGER_REACH, WRIST_FOVY, Arm, pixel_rays, rays_to_plane

try:
    from rc_sdk.policy import Policy
except ImportError:  # running outside the starter repo layout
    Policy = object  # type: ignore[assignment,misc]

LOOK_HEIGHT = 0.45  # wrist camera above the table while looking down
LYING_MIN_LENGTH = 0.080  # projected long axis; allows foreshortening and partial gripper occlusion
CHUNK = 4  # 0.2 s maximum blind horizon at 20 Hz
GRASPED_MIN_OPENING = 0.08
MAX_GRASP_RETRIES = 2
TRAVEL_Z = TABLE_Z + 0.40
TRACKING_ERROR_LIMIT = 0.04
WASHER_DESCENT_SPEED = 0.012
WASHER_TRACKING_LIMIT = 0.018
WASHER_OPENING_TOLERANCE = 0.04
WASHER_APPROACH_OPENING = 0.58
WASHER_CLOSE_OPENING = 0.46
WASHER_GRASPED_OPENING = 0.461
TRAY_LOCAL = (-0.0735, 0.0)  # tray inner-rectangle centre in fixture-local coordinates (fixture_v3.json)
SIDE_CAMERAS = {
    "left": (
        np.array([1.0258, 0.3027, 0.0043]),
        np.array(
            [
                [-0.57209, -0.09034, 0.81531],
                [0.82018, -0.05846, 0.56911],
                [-0.00376, 0.99419, 0.10754],
            ]
        ),
    ),
    "right": (
        np.array([1.1212, -0.1976, 0.3731]),
        np.array(
            [
                [0.43279, -0.59615, 0.67552],
                [0.90074, 0.31670, -0.29730],
                [-0.03695, 0.73777, 0.67300],
            ]
        ),
    ),
}


def _decode(b64: str) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)


class MetalRegion(NamedTuple):
    pixel: np.ndarray
    area: float
    contrast: float
    ring: bool


def _metal_regions(live: np.ndarray, goal: np.ndarray) -> list[MetalRegion]:
    hsv = cv2.cvtColor(live, cv2.COLOR_BGR2HSV)
    luma = cv2.cvtColor(live, cv2.COLOR_BGR2GRAY).astype(np.int16)
    delta = luma - cv2.cvtColor(goal, cv2.COLOR_BGR2GRAY)
    mask = ((delta > 17) & (hsv[:, :, 1] < 110) & (hsv[:, :, 2] > 100)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labels, stats, centres = cv2.connectedComponentsWithStats(mask)
    regions = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if not (18 <= area <= 3200 and max(w, h) < 130):
            continue
        component = labels[y:y+h, x:x+w] == i
        contours, hierarchy = cv2.findContours(component.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        ring = any(parent >= 0 and cv2.contourArea(contour) > 0.20 * area
                   for contour, (_, _, _, parent) in zip(contours, hierarchy[0]))
        regions.append(MetalRegion(centres[i], float(area), float(delta[y:y+h, x:x+w][component].mean()), ring))
    return regions


def _match_part(
    left: list[MetalRegion], right: list[MetalRegion],
) -> tuple[np.ndarray, float, bool] | None:
    origins = [camera[0] for camera in SIDE_CAMERAS.values()]
    rays = [pixel_rays(np.asarray([region.pixel for region in regions]), rotation, SIDE_FOVY)
            if regions else np.empty((0, 3))
            for regions, (_, rotation) in zip((left, right), SIDE_CAMERAS.values())]
    matches = []
    for l_ray, l_region in zip(rays[0], left):
        for r_ray, r_region in zip(rays[1], right):
            flat = r_region.ring
            distances, *_ = np.linalg.lstsq(np.stack([l_ray, -r_ray], axis=1), origins[1] - origins[0], rcond=None)
            if min(distances) <= 0:
                continue
            l_point = origins[0] + distances[0] * l_ray
            r_point = origins[1] + distances[1] * r_ray
            centre = (l_point + r_point) / 2
            gap = float(np.linalg.norm(l_point - r_point))
            height = centre[2] - TABLE_Z
            partial = not flat and l_region.area < r_region.area * 0.12
            if not (-0.03 < height < (0.055 if flat else 0.135)) or gap > (0.080 if partial else 0.055):
                continue
            if partial or flat:
                # A grazing camera may see only the top of the bolt. Use the
                # elevated view for position after the other view confirms it.
                z = TABLE_Z + (0.0025 if flat else 0.035)
                centre = rays_to_plane(origins[1], r_ray[None], z)[0]
            if not (0.35 < centre[0] < 0.90 and -0.60 < centre[1] < -0.10):
                continue
            support = (l_region.area * r_region.area) ** 0.25 * min(l_region.contrast, r_region.contrast) ** 0.5
            if flat:
                support *= 1.5
            matches.append((support * math.exp(-gap / 0.045), centre[:2], gap, flat))
    if not matches:
        return None
    _, xy, gap, flat = max(matches, key=lambda candidate: candidate[0])
    return xy, gap, flat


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
    def _fixture_goal(self, obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
        """Tray placement point and yaw axis from the fixture silhouette fit.

        Returns the seat (tray) position and the tray's long axis in the base
        frame, or None when the fixture fit does not converge.
        """
        from policy.fixture_perception import estimate_scene

        scene = estimate_scene(obs, self.arm)
        fixture = scene.fixture
        if fixture is None:
            return None
        tray = fixture.local_to_base(TRAY_LOCAL)
        axis = fixture.local_to_base((0.0, 1.0)) - fixture.xy
        self.debug.update(
            fixture_xy=fixture.xy.tolist(),
            fixture_yaw_deg=math.degrees(fixture.yaw),
            fixture_iou=fixture.silhouette_iou,
        )
        return tray, axis / np.linalg.norm(axis)

    def _locate_from_side_views(self, obs: dict[str, Any]) -> bool:
        """Locate moved part and tray from cameras that do not move with the arm."""
        regions = []
        target_rows: list[tuple[float, np.ndarray]] = []
        tray_nominal = np.array([0.60, 0.08])
        for view, (cam_pos, cam_rot) in SIDE_CAMERAS.items():
            live, goal = _decode(obs["images"][view]), _decode(obs["goal"][view])
            regions.append(_metal_regions(live, goal))
            changed = (cv2.absdiff(live, goal).max(axis=2) > 35).astype(np.uint8) * 255
            changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            n, labels, stats, _ = cv2.connectedComponentsWithStats(changed, connectivity=8)
            for i in range(1, n):
                area = float(stats[i, cv2.CC_STAT_AREA])
                if area < 25:
                    continue
                v, u = np.nonzero(labels == i)
                px = np.stack([u, v], axis=1).astype(float)
                points = rays_to_plane(cam_pos, pixel_rays(px, cam_rot, SIDE_FOVY), TABLE_Z + 0.02)
                xy = np.median(points[:, :2], axis=0)
                if not (0.10 <= xy[0] <= 0.95 and -0.65 <= xy[1] <= 0.45):
                    continue
                if np.linalg.norm(xy - tray_nominal) < 0.18:
                    target_rows.append((area, xy))
        match = _match_part(*regions)
        if match is None or not target_rows:
            return False
        self.part_xy, gap, flat = match
        self.part_kind = "washer" if flat else "bolt"
        fixture_goal = self._fixture_goal(obs)
        areas, points = zip(*target_rows)
        blob_xy = np.average(points, axis=0, weights=areas)
        if fixture_goal is not None:
            self.goal_xy, self.goal_axis = fixture_goal
            self.debug["goal_source"] = "fixture_perception"
            self.debug["blob_goal_xy"] = blob_xy.tolist()
            self.debug["blob_goal_err_mm"] = float(np.linalg.norm(blob_xy - self.goal_xy) * 1000)
        else:
            self.goal_xy = blob_xy
            self.goal_axis = np.array([1.0, 0.0])
            self.debug["goal_source"] = "changed_blobs"
        self.debug.update(
            locate_method="verified_side_views",
            part_xy_home=self.part_xy.tolist(),
            goal_xy=self.goal_xy.tolist(),
            stereo_ray_gap=gap,
            target_components=len(target_rows),
        )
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
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        flat = self.part_kind == "washer"
        height = 0.0025 if flat else 0.02
        candidates = []
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < 60:
                continue
            v, u = np.nonzero(labels == i)
            px_i = np.stack([u, v], axis=1).astype(float)
            xy_i = rays_to_plane(cam_pos, pixel_rays(px_i, cam_rot, WRIST_FOVY), TABLE_Z + height)[:, :2]
            centre_i, axis_i, length_i = _axis(xy_i)
            candidates.append((float(np.linalg.norm(centre_i - self.part_xy)), centre_i, axis_i, length_i))
        if not candidates:
            return False
        error, centre, axis, length = min(candidates, key=lambda item: item[0])
        if error > (0.065 if flat else 0.10):
            self.debug["look_rejected_error"] = error
            return False
        # A standing or leaning part violates the table-plane projection and
        # can shift the close-up centroid. Keep the reliable step-0 source
        # location while still using the close view for orientation.
        if flat or error <= 0.03:
            self.part_xy = centre
        else:
            self.debug["look_centre_kept_error"] = error
        self.part_axis = axis
        self.pose = "flat" if flat else ("lying" if length >= LYING_MIN_LENGTH else "upright")
        self.debug.update(
            part_xy=self.part_xy.tolist(),
            length=length,
            pose=self.pose,
            part_kind=self.part_kind,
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
        # Retain the normal table margin outside the final washer grasp.
        z = TABLE_Z + (0.155 if self.part_kind == "washer" or self.pose == "lying" else 0.178)
        grasp_rot = _rot_down(_yaw_across(self.part_axis))
        if self.pose in ("lying", "flat"):
            place_rot = _rot_down(_yaw_across(self.goal_axis))
        else:
            place_rot = _rot_down(_yaw_across(np.array([-self.goal_axis[1], self.goal_axis[0]])))

        # Rotate horizontal demonstration offsets with the detected object/goal
        # axis, then translate into the current scene.  Vertical offsets remain
        # relative to the demonstrated contact height.
        def transfer(
            frame: str, offset: tuple[float, float, float], stage: str
        ) -> tuple[np.ndarray, np.ndarray]:
            origin = self.part_xy if frame == "source" else self.goal_xy
            origin_z = z if frame == "source" else z + demo.target_z_delta
            dx, dy, dz = offset
            xy = origin + np.array([dx, dy])
            height = origin_z + dz
            if stage in ("lift", "align_target"):
                height = max(height, TRAVEL_Z)
            elif self.pose == "flat" and stage in ("approach_target", "interact_release"):
                height += 0.025
            return np.array([xy[0], xy[1], height]), grasp_rot if frame == "source" else place_rot

        waypoints = []
        for wp in demo.waypoints:
            pos, rot = transfer(wp.frame, wp.offset_xyz, wp.stage)
            grip = wp.gripper
            if self.pose == "flat" and wp.stage == "interact_grasp":
                waypoints.append((pos, rot, WASHER_APPROACH_OPENING, 0.05, 4, "approach"))
                pos = pos.copy()
                pos[2] = TABLE_Z + WASHER_FINGER_REACH + WASHER_CLEARANCE + 0.0005
                waypoints.append((pos, rot, WASHER_APPROACH_OPENING, WASHER_DESCENT_SPEED, 2, "washer_descent"))
            if self.pose == "flat" and grip == 0.0:
                grip = WASHER_CLOSE_OPENING
            waypoints.append((pos, rot, grip, wp.speed, wp.hold, wp.stage))
        return waypoints

    def _drive(self, steps: int) -> list[dict]:
        """Up to `steps` actions along the waypoint list, advancing the tracked joint target."""
        out = []
        while len(out) < steps and self.waypoints:
            pos, rot, grip, speed, hold, stage = self.waypoints[0]
            if (stage == "washer_descent" or self.stage == "washer_descent") and out:
                break
            self.stage, self.grip = stage, grip
            p, r = self.arm.ee(self.q)
            tolerance = 0.00035 if stage == "washer_descent" else 0.001
            arrived = (np.linalg.norm(pos - p) < tolerance
                       and np.arccos(np.clip((np.trace(rot @ r.T) - 1) / 2, -1, 1)) < 0.01)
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
                self.arm.reset_motion()
            else:
                dq = self.arm.step_toward(
                    self.q, pos, rot, speed,
                    washer_descent=stage == "washer_descent",
                    rising=stage in ("lift", "safe_retreat"),
                )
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

    def _safe_retreat(self, obs: dict[str, Any], reason: str, retry: bool) -> None:
        """Open and rise from measured state; optionally look and retry afterward."""
        self.debug["safe_retreat_reason"] = reason
        self.q = np.asarray(obs["proprio"]["joint_pos"], dtype=float).copy()
        self.arm.reset_motion()
        p, r = self.arm.ee(self.q)
        self.grip = 1.0
        self.waypoints = [
            (p + np.array([0.0, 0.0, 0.12]), r, 1.0, 0.06, 4, "safe_retreat"),
        ]
        self.retry_pending = retry
        self.abort_after_retreat = not retry
        self.awaiting_grasp = False
        self.held = 0
        self.grasp_verified = False

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        if obs["episode_id"] != self._episode or obs["step"] == 0:
            self._episode = obs["episode_id"]
            self.q = np.asarray(obs["proprio"]["joint_pos"], dtype=float).copy()
            self.arm.reset_motion()
            self.grip, self.held, self.stuck, self.looks = float(obs["proprio"]["gripper"]), 0, 0, 0
            self.retries, self.retry_pending, self.abort_after_retreat = 0, False, False
            self.grasp_verified, self.awaiting_grasp = False, False
            self.waypoints: list[tuple] = []
            self.pose = None
            self.stage, self.debug = "locate", {}
            self.goal_plan = interpret(obs["instruction"])
            self.debug["goal_plan"] = [
                {"part": item.part.value, "seat": item.seat.value, "selector": item.selector}
                for item in self.goal_plan.placements
            ]
            if self.goal_plan.skill_family != "pick_to_tray":
                self.stage = "unsupported_goal_safe_hold"
                return {"type": "action_chunk", "actions": self._hold(CHUNK)}
            if self._locate_from_side_views(obs):
                self.stage = "look"
                self._start_look()
            else:
                self.stage = "lost"
        measured_q = np.asarray(obs["proprio"]["joint_pos"], dtype=float)
        tracking_error = float(np.max(np.abs(self.q - measured_q)))
        self.debug["tracking_error"] = tracking_error
        opening = float(obs["proprio"]["gripper"])
        grasped_opening = WASHER_GRASPED_OPENING if self.pose == "flat" else GRASPED_MIN_OPENING
        sensitive = self.waypoints and self.waypoints[0][-1] == "washer_descent"
        contact_stage = self.stage in ("approach", "interact_grasp", "approach_target", "interact_release")
        if sensitive and (tracking_error > WASHER_TRACKING_LIMIT
                          or abs(opening - self.waypoints[0][2]) > WASHER_OPENING_TOLERANCE):
            self._safe_retreat(obs, "washer descent: joint or gripper tracking gap", retry=False)
        elif contact_stage and tracking_error > TRACKING_ERROR_LIMIT and not self.retry_pending:
            self._safe_retreat(obs, f"joint tracking gap {tracking_error:.3f} rad", retry=self.retries < MAX_GRASP_RETRIES)

        if self.awaiting_grasp:
            measured = opening
            self.debug["gripper_after_close"] = measured
            self.awaiting_grasp = False
            if measured > grasped_opening:
                self.grasp_verified = True
                if self.waypoints and self.waypoints[0][-1] == "interact_grasp":
                    self.waypoints.pop(0)
                self.held = 0
            elif self.retries < MAX_GRASP_RETRIES:
                self.retries += 1
                self.debug["grasp_retries"] = self.retries
                self._safe_retreat(obs, "gripper closed on empty space", retry=True)
            else:
                self._safe_retreat(obs, "grasp retries exhausted", retry=False)

        carrying = self.grasp_verified and self.stage in ("lift", "align_target", "approach_target")
        if carrying and opening < grasped_opening:
            self._safe_retreat(obs, "part slipped during carry", retry=False)

        actions = self._drive(CHUNK)
        if not actions and self.retry_pending and not self.waypoints:
            self.retry_pending = False
            self.stage = "look"
            self._start_look()
            actions = self._drive(CHUNK)
        if not actions and self.abort_after_retreat and not self.waypoints:
            self.abort_after_retreat = False
            self.stage = "aborted_safe_hold"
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
            if self.stage not in ("lost", "blocked_safe_hold", "grasp_failed_safe_hold", "aborted_safe_hold"):
                self.stage = "done"
            actions = self._hold(CHUNK)
        return {"type": "action_chunk", "actions": actions}
