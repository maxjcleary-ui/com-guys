"""Kinematic waypoints and conservative joint-target interpolation in base_link."""

from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

HOME_Q = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])
TABLE_Z = -0.187
DT = 0.05
FLANGE_SPEED = 0.45
ORIGINS = ("shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link",
           "wrist_2_link", "wrist_3_link", "tool0")
LOW = np.array([HOME_Q[0] - np.pi / 2, -6.28319, np.deg2rad(-160), -6.28319, -6.28319, -6.28319])
HIGH = np.array([HOME_Q[0] + np.pi / 2, 6.28319, np.deg2rad(-30), 6.28319, 6.28319, 6.28319])


def delta(values, gripper):
    return {"type": "joint_delta", "values": values.tolist(), "gripper": float(gripper)}


class Motion:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(str(Path(__file__).with_name("robot.xml")))
        self.data = mujoco.MjData(self.model)
        self.site = self.model.site("gripperframe").id
        self.origins = [self.model.body(name).id for name in ORIGINS]
        self.capsule = self.model.geom("wrist_1_collision").id
        self.jpos = np.zeros((3, 6))
        self.jrot = np.zeros((3, 6))

    def update(self, q):
        self.data.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def palm(self, q):
        self.update(q)
        return self.data.site_xpos[self.site].copy(), self.data.site_xmat[self.site].reshape(3, 3).copy()

    def clear(self, q):
        if not np.isfinite(q).all() or np.any(q < LOW + 0.02) or np.any(q > HIGH - 0.02):
            return False
        self.update(q)
        xyz = self.data.xpos[self.origins]
        if np.any(xyz < [-0.49, -0.59, -0.19]) or np.any(xyz[:, :2] > [0.94, 0.44]):
            return False
        radius, half_length = self.model.geom_size[self.capsule, :2]
        bottom = self.data.geom_xpos[self.capsule, 2] - (
            abs(self.data.geom_xmat[self.capsule, 8]) * half_length + radius)
        return bottom >= TABLE_Z + 0.008

    def solve(self, q, position, orientation):
        q = np.array(q, dtype=float)
        for _ in range(100):
            xyz, rotation = self.palm(q)
            linear = position - xyz
            angular = Rotation.from_matrix(orientation @ rotation.T).as_rotvec()
            if np.linalg.norm(linear) < 0.0003 and np.linalg.norm(angular) < 0.002:
                return q if self.clear(q) else None
            mujoco.mj_jacSite(self.model, self.data, self.jpos, self.jrot, self.site)
            jac = np.vstack((self.jpos, 0.35 * self.jrot))
            d = jac.T @ np.linalg.solve(jac @ jac.T + 0.004**2 * np.eye(6),
                                        np.r_[linear, 0.35 * angular])
            q = np.clip(q + d / max(1., np.max(np.abs(d)) / 0.15), LOW + 0.02, HIGH - 0.02)
        return None

    def speeds(self, q, change):
        self.update(q)
        speeds = []
        for body in (self.origins[-1], self.origins[2]):
            mujoco.mj_jacBody(self.model, self.data, self.jpos, None, body)
            speeds.append(np.linalg.norm(self.jpos @ change) / DT)
        mujoco.mj_jacSite(self.model, self.data, self.jpos, None, self.site)
        speeds.append(np.linalg.norm(self.jpos @ change) / DT)
        return np.array(speeds)

    def line(self, start, target, gripper, *, near=False):
        change = target - start
        n = max(1, int(np.ceil(np.max(np.abs(change)) / (0.012 if near else 0.028))))
        limits = np.array([0.19 if near else FLANGE_SPEED, 1.15, 1.15])
        samples = np.linspace(start, target, n + 1)
        ratio = max(np.max(self.speeds(q, change / n) / limits) for q in samples)
        n = int(np.ceil(n * max(1., 1.02 * ratio)))
        step = change / n
        for q in np.linspace(start, target, 2 * n + 1):
            if not self.clear(q) or np.any(self.speeds(q, step) > limits):
                return None
        return [delta(step, gripper)] * n
