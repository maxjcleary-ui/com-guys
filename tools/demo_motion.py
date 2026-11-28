"""Fallback gripperframe IK for the recorder, using the contestant engine's model."""

import math

import mujoco
import numpy as np

MAX_DELTA = 0.05
CHUNK_SIZE = 16


class Motion:
    def __init__(self, model):
        self.model = model
        self.data = mujoco.MjData(model)
        self.site = model.site("gripperframe").id
        self.bounds = model.actuator_ctrlrange[:6]
        self.jac_pos = np.zeros((3, model.nv))
        self.jac_rot = np.zeros((3, model.nv))

    def solve(self, q, position, rotation):
        """Find a joint target for the world position and rotation of gripperframe."""
        desired = np.empty(4)
        mujoco.mju_mat2Quat(desired, np.asarray(rotation).flatten())
        current, error_quat, angular = np.empty(4), np.empty(4), np.empty(3)
        self.data.qpos[:6] = q
        for _ in range(120):
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            linear = position - self.data.site_xpos[self.site]
            mujoco.mju_mat2Quat(current, self.data.site_xmat[self.site])
            mujoco.mju_mulQuat(error_quat, desired, np.r_[current[0], -current[1:]])
            if error_quat[0] < 0:
                error_quat *= -1
            mujoco.mju_quat2Vel(angular, error_quat, 1.0)
            if np.linalg.norm(linear) < 0.0002 and np.linalg.norm(angular) < 0.001:
                return self.data.qpos[:6].copy()
            mujoco.mj_jacSite(self.model, self.data, self.jac_pos, self.jac_rot, self.site)
            jac = np.vstack((self.jac_pos[:, :6], self.jac_rot[:, :6] * 0.35))
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.003**2 * np.eye(6),
                                         np.r_[linear, angular * 0.35])
            self.data.qpos[:6] = np.clip(
                self.data.qpos[:6] + dq / max(1, np.max(np.abs(dq)) / 0.18),
                self.bounds[:, 0], self.bounds[:, 1])
        raise ValueError(f"IK did not converge for gripperframe at {position.round(4).tolist()}")

    def plan(self, q, position, rotation, gripper, *, max_delta, settle_steps):
        """Yield engine action chunks from the *commanded* q to a world gripperframe pose."""
        target = self.solve(q, position, rotation)
        diff = target - q
        n = math.ceil(np.max(np.abs(diff)) / min(max_delta, MAX_DELTA))
        move = joint_delta(diff / max(n, 1), gripper)
        hold = joint_delta(np.zeros(6), gripper)
        actions = [move] * n + [hold] * settle_steps
        for start in range(0, len(actions), CHUNK_SIZE):
            yield {"type": "action_chunk", "actions": actions[start:start + CHUNK_SIZE]}


def joint_delta(delta, gripper):
    return {"type": "joint_delta", "values": delta.tolist(), "gripper": gripper}
