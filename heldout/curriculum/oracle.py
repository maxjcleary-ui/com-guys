"""Privileged simulator baseline, not an observation-only submission policy."""

import mujoco
import numpy as np
from rc_engine.schema import JointDelta

UP = np.array([0.0, 0.0, 1.0])


class MotionError(RuntimeError):
    pass


class Motion:
    def __init__(self, env):
        self.env = env
        self.model = env.model
        self.ik = mujoco.MjData(self.model)
        self.site = self.model.site("gripperframe").id
        self.jac_pos = np.zeros((3, self.model.nv))
        self.jac_rot = np.zeros_like(self.jac_pos)

    def frame(self):
        data = self.env.data
        return data.site_xpos[self.site].copy(), data.site_xmat[self.site].reshape(3, 3).copy()

    def solve(self, position, rotation):
        desired, current, err, angular = np.empty(4), np.empty(4), np.empty(4), np.empty(3)
        mujoco.mju_mat2Quat(desired, rotation.ravel())
        q = self.ik.qpos[:6]
        q[:] = self.env.target
        for _ in range(120):
            mujoco.mj_kinematics(self.model, self.ik)
            mujoco.mj_comPos(self.model, self.ik)
            linear = position - self.ik.site_xpos[self.site]
            mujoco.mju_mat2Quat(current, self.ik.site_xmat[self.site])
            mujoco.mju_mulQuat(err, desired, np.r_[current[0], -current[1:]])
            mujoco.mju_quat2Vel(angular, err if err[0] >= 0 else -err, 1.0)
            if np.linalg.norm(linear) < 0.0002 and np.linalg.norm(angular) < 0.001:
                return q.copy()
            mujoco.mj_jacSite(self.model, self.ik, self.jac_pos, self.jac_rot, self.site)
            jac = np.vstack((self.jac_pos[:, :6], self.jac_rot[:, :6] * 0.35))
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.003**2 * np.eye(6), np.r_[linear, angular * 0.35])
            q[:] = np.clip(q + dq / max(1, np.max(np.abs(dq)) / 0.18),
                           self.env.ctrl_range[:6, 0], self.env.ctrl_range[:6, 1])
        raise MotionError(f"IK did not converge at {position.round(4).tolist()}")

    def move(self, position, rotation, gripper, *, settle=10, speed=0.025):
        goal = self.solve(position, rotation)
        for _ in range(300):
            delta = goal - self.env.target
            largest = np.max(np.abs(delta))
            if largest < 1e-6:
                break
            yield JointDelta(tuple(delta / max(1.0, largest / speed)), gripper)
        else:
            raise MotionError("joint target did not converge")
        yield from hold(gripper, settle)


def hold(gripper, count):
    for _ in range(count):
        yield JointDelta((0.0,) * 6, gripper)


def overhead(axis, reference):
    along = np.array([axis[0], axis[1], 0.0])
    along /= np.linalg.norm(along)
    if along @ reference < 0.0:
        along *= -1
    return np.column_stack((along, np.cross(-UP, along), -UP))


def actions(env, *, pick_only, note, oracle_mode):
    motion = Motion(env)
    tray_goals = [goal for goal in env.task.goals if goal.seat == "tray"]
    for goal in env.task.goals:
        slot = tray_goals.index(goal) if goal in tray_goals else 0
        yield from _manipulate(env, motion, goal, pick_only, note, slot, len(tray_goals), oracle_mode)


def _manipulate(env, motion, goal, pick_only, note, slot, slots, oracle_mode):
    def phase(name):
        note(name, goal.part)

    phase("approach")
    _, initial = motion.frame()
    part = env.task.part(goal.part).part
    bolt = env.bolt_points(goal.part)
    rotation = overhead(bolt["axis"], initial[:, 0])
    # Put the pads on the shaft, clear of the head and the tip.
    grasp = (bolt["under_head"] + bolt["tip"]) / 2 + 0.125 * UP
    lift = grasp + 0.14 * UP
    yield from motion.move(lift, rotation, 1.0)
    phase("descend")
    yield from motion.move(grasp, rotation, 1.0, speed=0.018, settle=12)
    phase("close")
    yield from hold(0.0, 24)
    phase("lift")
    yield from motion.move(lift, rotation, 0.0, settle=16)
    if pick_only:
        yield from hold(0.0, 30)
        return

    seat = env.seats[goal.seat]
    if seat.kind == "tray":
        angle = seat.yaw
        place = overhead(np.array([-np.sin(angle), np.cos(angle), 0.0]), rotation[:, 0])
        position, _ = env.seated_pose(goal, slot, slots)
        above = np.array([*position[:2], seat.floor_z + 0.285])
        drop = np.array([*position[:2], seat.floor_z + 0.150 + part.lying_radius])
        phase("transfer")
        yield from motion.move(above, place, 0.0)
        phase("align")
        yield from motion.move(drop, place, 0.0, speed=0.018)
        phase("release")
        yield from hold(1.0, 32)
        phase("retreat")
        yield from motion.move(above, place, 1.0, settle=30)
        return

    # Keep the actual in-hand offset when rotating the bolt tip down; align head and tip to the bore.
    tcp, grip_rot = motion.frame()
    body_pos, body_rot = env.part_pose(goal.part)
    hand_from_part = body_rot.T @ grip_rot
    hand_offset = body_rot.T @ (tcp - body_pos)
    side = np.array([np.cos(seat.yaw), np.sin(seat.yaw), 0.0])
    seated, _ = env.seated_pose(goal)
    entry = seated + (seat.top_z - (seated[2] + part.tip_x) - 0.005) * UP
    candidates = []
    for lateral in (side, -side, np.cross(UP, side), -np.cross(UP, side)):
        upright = np.column_stack((UP, lateral, np.cross(UP, lateral)))
        orientation = upright @ hand_from_part
        insert = entry + upright @ hand_offset
        above = insert + 0.09 * UP
        try:
            target = motion.solve(above, orientation)
        except MotionError:
            continue
        candidates.append((np.linalg.norm(target - env.target), orientation, insert, above))
    if not candidates:
        raise MotionError("no reachable insertion approach")
    _, orientation, insert, above = min(candidates, key=lambda candidate: candidate[0])
    phase("transfer")
    yield from motion.move(lift + 0.08 * UP, rotation, 0.0)
    yield from motion.move(above, orientation, 0.0)
    phase("align")
    yield from motion.move(insert, orientation, 0.0, speed=0.008, settle=16)
    release_grip = 0.55 if oracle_mode == "open-release" else 0.28
    phase("release")
    yield from hold(release_grip, 15)
    phase("retreat")
    yield from motion.move(insert - 0.06 * orientation[:, 2], orientation, release_grip, speed=0.012, settle=30)
