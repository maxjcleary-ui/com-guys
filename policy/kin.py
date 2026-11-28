"""UR12e kinematics for the policy: FK, wrist-camera pose, damped-least-squares IK and a speed/limit filter.

The chain copies the engine's `ur12e.xml` (bodies and joints only). `gripperframe` (the `ee_pos` palm
frame) and the wrist camera are placed on `tool0` with the offsets measured from the engine's model.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

HOME_Q = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])
DT = 0.05
MAX_JOINT_DELTA = 0.05
TABLE_Z = -0.187
FINGER_REACH = 0.137
TRAVEL_CLEARANCE = 0.015
WASHER_CLEARANCE = 0.003
WASHER_FINGER_REACH = 0.134  # conservative reach with washer jaws limited to a partial close
FLANGE_SPEED_CAP = 0.40  # m/s; the protective stop is at 0.6
MAX_DQ_CHANGE = 0.01  # rad/step: 0.2 rad/s velocity change at 20 Hz
J1_RANGE = (HOME_Q[0] - math.radians(85.0), HOME_Q[0] + math.radians(85.0))
J3_RANGE = (math.radians(-155.0), math.radians(-35.0))
WRIST_FOVY = 61.1
SIDE_FOVY = 54.9
IMG_W, IMG_H = 640, 360

_XML = """
<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <body name="base_link">
      <body name="base_link_inertia" quat="0 0 0 1">
        <body name="shoulder_link" pos="0 0 0.1807">
          <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
          <joint name="j1" axis="0 0 1"/>
          <body name="upper_arm_link" quat="0.707107 0.707107 0 0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint name="j2" axis="0 0 1"/>
            <body name="forearm_link" pos="-0.6127 0 0">
              <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
              <joint name="j3" axis="0 0 1"/>
              <body name="wrist_1_link" pos="-0.57155 0 0.17415">
                <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
                <joint name="j4" axis="0 0 1"/>
                <body name="wrist_2_link" pos="0 -0.11985 -2.45816e-11" quat="0.707107 0.707107 0 0">
                  <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
                  <joint name="j5" axis="0 0 1"/>
                  <body name="wrist_3_link" pos="0 0.11655 -2.39048e-11" quat="0.707107 -0.707107 0 0">
                    <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
                    <joint name="j6" axis="0 0 1"/>
                    <body name="flange" quat="0.5 -0.5 -0.5 -0.5">
                      <body name="tool0" quat="0.5 0.5 0.5 0.5">
                        <site name="flange_pt" pos="0 0 0"/>
                        <site name="gripperframe" pos="0 0 0.1314" xyaxes="0 -1 0 1 0 0"/>
                        <site name="wrist_cam" pos="0.014 0.1103 0.0649" xyaxes="-1 0 0 0 0.92388 0.38268"/>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
# Joint origins the safety box applies to: x in [-0.50, 0.95], y in [-0.60, 0.45], z >= -0.20 (SAFETY.md).
_BOX_BODIES = ("shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link",
               "tool0")
_BOX_LO = np.array([-0.47, -0.57, -0.17])
_BOX_HI = np.array([0.92, 0.42, np.inf])


class Arm:
    def __init__(self) -> None:
        self.model = mujoco.MjModel.from_xml_string(_XML)
        self.data = mujoco.MjData(self.model)
        self._ee = self.model.site("gripperframe").id
        self._cam = self.model.site("wrist_cam").id
        self._flange = self.model.site("flange_pt").id
        self._box = [self.model.body(b).id for b in _BOX_BODIES]
        self._jp, self._jr = np.zeros((3, 6)), np.zeros((3, 6))
        self._last_dq = np.zeros(6)

    def _fk(self, q) -> None:
        self.data.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def reset_motion(self) -> None:
        self._last_dq[:] = 0.0

    def ee(self, q) -> tuple[np.ndarray, np.ndarray]:
        """Palm (`gripperframe`) position and 3x3 rotation in the base frame."""
        self._fk(q)
        return self.data.site_xpos[self._ee].copy(), self.data.site_xmat[self._ee].reshape(3, 3).copy()

    def wrist_cam(self, q) -> tuple[np.ndarray, np.ndarray]:
        """Wrist camera position and rotation (MuJoCo camera axes: x right, y up, looks along -z)."""
        self._fk(q)
        return self.data.site_xpos[self._cam].copy(), self.data.site_xmat[self._cam].reshape(3, 3).copy()

    def _finger_clearance(self, reach: float = FINGER_REACH) -> float:
        palm = self.data.site_xpos[self._ee]
        rot = self.data.site_xmat[self._ee].reshape(3, 3)
        return float(palm[2] + rot[2, 2] * reach - abs(rot[2, 1]) * 0.07 - TABLE_Z)

    def box_ok(self, q, clearance: float = TRAVEL_CLEARANCE, reach: float = FINGER_REACH) -> bool:
        self._fk(q)
        pts = self.data.xpos[self._box]
        return bool((pts >= _BOX_LO).all() and (pts <= _BOX_HI).all() and self._finger_clearance(reach) >= clearance)

    def step_toward(self, q, pos, rot, max_lin: float, max_ang: float = 0.6, *,
                    washer_descent: bool = False, rising: bool = False) -> np.ndarray:
        """One 50 ms joint increment from joint target `q` toward palm pose (pos, rot).

        max_lin (m/s) and max_ang (rad/s) bound the palm's Cartesian step; the increment is then scaled so the
        flange stays under FLANGE_SPEED_CAP and zeroed if it would leave the J1/J3 ranges or the safety box.
        """
        q = np.asarray(q, float)
        p, R = self.ee(q)
        clearance = TRAVEL_CLEARANCE
        reach = FINGER_REACH
        if washer_descent:
            clearance = WASHER_CLEARANCE
            reach = WASHER_FINGER_REACH
        elif rising:
            # Below travel clearance, allow a retreat only if it raises the fingertips.
            clearance = min(TRAVEL_CLEARANCE, self._finger_clearance())
        dp = pos - p
        dist = np.linalg.norm(dp)
        if dist > max_lin * DT:
            dp *= max_lin * DT / dist
        rv = np.zeros(3)
        mujoco.mju_mat2Quat(qe := np.zeros(4), (rot @ R.T).flatten())
        mujoco.mju_quat2Vel(rv, qe, 1.0)
        ang = np.linalg.norm(rv)
        if ang > max_ang * DT:
            rv *= max_ang * DT / ang
        mujoco.mj_jacSite(self.model, self.data, self._jp, self._jr, self._ee)
        J = np.vstack([self._jp, self._jr])
        err = np.concatenate([dp, rv])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
        dq *= min(1.0, MAX_JOINT_DELTA / max(np.abs(dq).max(), 1e-9))
        delta = dq - self._last_dq
        change = np.max(np.abs(delta))
        if change > MAX_DQ_CHANGE:
            dq = self._last_dq + delta * (MAX_DQ_CHANGE / change)
        mujoco.mj_jacSite(self.model, self.data, self._jp, None, self._flange)
        speed = np.linalg.norm(self._jp @ dq) / DT
        dq *= min(1.0, FLANGE_SPEED_CAP / max(speed, 1e-9))
        qn = q + dq
        if not (J1_RANGE[0] <= qn[0] <= J1_RANGE[1] and J3_RANGE[0] <= qn[2] <= J3_RANGE[1]
                and self.box_ok(qn, clearance, reach)):
            self._last_dq *= 0.5
            return np.zeros(6)
        self._last_dq = dq.copy()
        return dq


def pixel_rays(uv: np.ndarray, cam_rot: np.ndarray, fovy: float) -> np.ndarray:
    """Base-frame unit rays through pixels uv (N, 2) of a 640x360 camera with rotation cam_rot."""
    f = (IMG_H / 2) / math.tan(math.radians(fovy) / 2)
    d = np.stack([(uv[:, 0] - IMG_W / 2) / f, -(uv[:, 1] - IMG_H / 2) / f, -np.ones(len(uv))], axis=1)
    d = d @ cam_rot.T
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def rays_to_plane(cam_pos: np.ndarray, rays: np.ndarray, z: float) -> np.ndarray:
    """Intersections (N, 3) of rays from cam_pos with the horizontal plane at height z (base frame)."""
    t = (z - cam_pos[2]) / rays[:, 2]
    return cam_pos + rays * t[:, None]
