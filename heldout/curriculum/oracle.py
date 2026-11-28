"""Privileged simulator baseline, not an observation-only submission policy."""

import mujoco
import numpy as np
from rc_engine.schema import JointDelta

UP = np.array([0.0, 0.0, 1.0])
MODES = ("legacy", "open-release", "open-release-regrasp")


class MotionError(RuntimeError):
    pass


class ClearanceError(MotionError):
    pass


class GraspError(MotionError):
    pass


class SetdownError(MotionError):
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

    def solve(self, position, rotation, start=None):
        desired, current, err, angular = np.empty(4), np.empty(4), np.empty(4), np.empty(3)
        mujoco.mju_mat2Quat(desired, rotation.ravel())
        q = self.ik.qpos[:6]
        q[:] = self.env.target if start is None else start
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
        yield from self.joints(self.solve(position, rotation), gripper, settle=settle, speed=speed)

    def joints(self, goal, gripper, *, settle=10, speed=0.025):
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


class Clearance:
    def __init__(self, motion, part, carrying=False):
        self.motion = motion
        self.env = motion.env
        self.data = mujoco.MjData(motion.model)
        mujoco.mj_copyData(self.data, motion.model, self.env.data)
        self.part = part
        self.carrying = carrying
        self.fixture = motion.model.body("fixture").id
        if carrying:
            tcp, hand = motion.frame()
            centre, rotation = self.env.part_pose(part)
            self.offset = hand.T @ (centre - tcp)
            self.rotation = hand.T @ rotation
            start = self.env.part_qpos[part]
            self.free = self.data.qpos[start:start + 7]

    def path(self, waypoints, *, bore_entry=False):
        start = self.env.target
        targets = []
        for index, (position, rotation) in enumerate(waypoints):
            try:
                target = self.motion.solve(position, rotation, start)
            except MotionError as exc:
                raise ClearanceError(str(exc)) from exc
            segments = max(1, int(np.ceil(np.max(np.abs(target - start)) / 0.035)))
            inserting = bore_entry and index == len(waypoints) - 1
            for fraction in np.linspace(0, 1, segments + 1)[1:]:
                collision = self.collision(start + (target - start) * fraction, inserting)
                if collision:
                    raise ClearanceError(f"clearance blocked by {collision}")
            targets.append(target)
            start = target
        return targets

    def collision(self, joints, inserting):
        model, data = self.motion.model, self.data
        data.qpos[:6] = joints
        if self.carrying:
            mujoco.mj_kinematics(model, data)
            site = self.motion.site
            hand = data.site_xmat[site].reshape(3, 3)
            self.free[:3] = data.site_xpos[site] + hand @ self.offset
            mujoco.mju_mat2Quat(self.free[3:], (hand @ self.rotation).ravel())
        mujoco.mj_fwdPosition(model, data)
        for contact in data.contact[:data.ncon]:
            a, b = int(contact.geom1), int(contact.geom2)
            if contact.dist >= -0.001:
                continue
            robot_a, robot_b = self.env._robot_geom[[a, b]]
            part_a, part_b = (self.env._geom_part.get(g) == self.part for g in (a, b))
            if (robot_a and part_b) or (robot_b and part_a):
                continue
            if robot_a or robot_b:
                return self.geom_pair(a, b)
            if self.carrying and (part_a or part_b):
                other = b if part_a else a
                if not (inserting and model.geom_bodyid[other] == self.fixture):
                    return self.geom_pair(a, b)
        return None

    def geom_pair(self, a, b):
        return "/".join(self.motion.model.geom(g).name or f"geom#{g}" for g in (a, b))


def side_grasp(env, motion, name, bolt, phase):
    axis = bolt["axis"]
    shaft = (bolt["under_head"] + bolt["tip"]) / 2
    # Tilt the palm down to keep the wrist clear of the tabletop.
    azimuth = np.arctan2(shaft[1], shaft[0])
    checker = Clearance(motion, name)
    candidates, errors = [], []
    for pitch in (0.48, 0.0):
        for angle in azimuth + np.arange(8) * (np.pi / 4):
            forward = np.array([np.cos(angle) * np.cos(pitch), np.sin(angle) * np.cos(pitch), -np.sin(pitch)])
            along = axis - forward * (axis @ forward)
            if np.linalg.norm(along) < 0.55:
                continue
            along /= np.linalg.norm(along)
            grasp = shaft - 0.125 * forward
            offset = grasp - 0.075 * forward
            for finger_axis in (along, -along):
                rotation = np.column_stack((finger_axis, np.cross(forward, finger_axis), forward))
                try:
                    targets = checker.path([(offset + 0.11 * UP, rotation), (offset, rotation), (grasp, rotation)])
                except MotionError as exc:
                    errors.append(str(exc))
                    continue
                travel = sum(np.linalg.norm(b - a) for a, b in zip([env.target] + targets[:-1], targets))
                candidates.append((travel, rotation, grasp, targets))
        if candidates:
            break
    if not candidates:
        raise ClearanceError(f"no clear side grasp: {', '.join(dict.fromkeys(errors))}")
    _, rotation, grasp, (above, offset, contact) = min(candidates, key=lambda row: row[0])
    yield from motion.joints(above, 1.0)
    phase("side_descend")
    yield from motion.joints(offset, 1.0, speed=0.018)
    yield from motion.joints(contact, 1.0, speed=0.012, settle=12)
    phase("close")
    yield from hold(0.0, 24)
    phase("lift")
    lift = grasp + 0.14 * UP
    lift_target, = Clearance(motion, name, carrying=True).path([(lift, rotation)])
    yield from motion.joints(lift_target, 0.0, speed=0.018, settle=16)
    require_lift(env, name, bolt["centre"])


def require_lift(env, name, start):
    if env.part_pose(name)[0][2] - start[2] < 0.035:
        raise GraspError("bolt did not rise with the gripper")


def lay_down(env, motion, name, part, phase):
    phase("regrasp_plan")
    tcp, grip = motion.frame()
    centre, body = env.part_pose(name)
    hand_from_part = body.T @ grip
    hand_offset = body.T @ (tcp - centre)
    checker = Clearance(motion, name, carrying=True)
    candidates, errors = [], []
    for shift in (-0.075, 0.075):
        xy = centre[:2] + [shift, -0.035]
        for along in (np.array([1., 0., 0.]), np.array([-1., 0., 0.]),
                      np.array([0., 1., 0.]), np.array([0., -1., 0.])):
            side = np.cross(UP, along)
            for radial in (-UP, UP, side, -side):
                laying = np.column_stack((along, radial, np.cross(along, radial)))
                rotation = laying @ hand_from_part
                if rotation[2, 2] > 0.1:
                    continue
                drop = np.r_[xy, part.lying_radius + 0.016] + laying @ hand_offset
                try:
                    targets = checker.path([(drop + 0.16 * UP, rotation), (drop, rotation)])
                except MotionError as exc:
                    errors.append(str(exc))
                    continue
                travel = sum(np.linalg.norm(b - a) for a, b in zip([env.target] + targets[:-1], targets))
                candidates.append((travel - 0.5 * abs(rotation[2, 2]), *targets))
    if not candidates:
        raise ClearanceError(f"no clear table set-down: {', '.join(dict.fromkeys(errors))}")
    _, above, drop = min(candidates, key=lambda row: row[0])
    phase("regrasp_transfer")
    yield from motion.joints(above, 0.0)
    yield from motion.joints(drop, 0.0, speed=0.014)
    phase("regrasp_release")
    yield from hold(1.0, 30)
    phase("regrasp_retreat")
    yield from motion.joints(above, 1.0, speed=0.017, settle=20)
    body_id = env.part_body[name]

    def settled():
        velocity = env.data.cvel[body_id]
        return (name not in env._contact_parts()
                and env.data.xpos[body_id, 2] <= part.lying_radius + 0.01
                and np.linalg.norm(velocity[3:]) < 0.02 and np.linalg.norm(velocity[:3]) < 0.25)

    if not settled():
        phase("regrasp_settle")
        for _ in range(60):
            yield from hold(1.0, 1)
            if settled():
                break
        else:
            raise SetdownError("bolt did not settle on the tabletop for regrasp")


def overhead_pick(motion, bolt, phase, checker=None):
    phase("approach")
    _, initial = motion.frame()
    rotation = overhead(bolt["axis"], initial[:, 0])
    # Put the pads on the shaft, clear of the head and the tip.
    grasp = (bolt["under_head"] + bolt["tip"]) / 2 + 0.125 * UP
    lift = grasp + 0.14 * UP
    if checker:
        lift_q, grasp_q = checker.path([(lift, rotation), (grasp, rotation)])
        yield from motion.joints(lift_q, 1.0)
        phase("descend")
        yield from motion.joints(grasp_q, 1.0, speed=0.018, settle=12)
    else:
        yield from motion.move(lift, rotation, 1.0)
        phase("descend")
        yield from motion.move(grasp, rotation, 1.0, speed=0.018, settle=12)
    phase("close")
    yield from hold(0.0, 24)
    phase("lift")
    yield from motion.move(lift, rotation, 0.0, settle=16)
    return lift, rotation


def actions(env, *, pick_only, note, oracle_mode):
    motion = Motion(env)
    tray_goals = [goal for goal in env.task.goals if goal.seat == "tray"]
    for goal in env.task.goals:
        slot = tray_goals.index(goal) if goal in tray_goals else 0
        yield from _manipulate(env, motion, goal, pick_only, note, slot, len(tray_goals), oracle_mode)


def _manipulate(env, motion, goal, pick_only, note, slot, slots, oracle_mode):
    def phase(name):
        note(name, goal.part)

    part = env.task.part(goal.part).part
    bolt = env.bolt_points(goal.part)
    seat = env.seats[goal.seat]
    checked = oracle_mode == "open-release-regrasp" and seat.kind == "hole_vertical" and not pick_only
    if checked and abs(bolt["axis"][2]) > 0.45:
        phase("side_approach")
        yield from side_grasp(env, motion, goal.part, bolt, phase)
        yield from lay_down(env, motion, goal.part, part, phase)
        bolt = env.bolt_points(goal.part)
        if abs(bolt["axis"][2]) > 0.45:
            raise SetdownError("bolt did not settle lying on the table for regrasp")
        lift, rotation = yield from overhead_pick(motion, bolt, phase, Clearance(motion, goal.part))
    else:
        lift, rotation = yield from overhead_pick(motion, bolt, phase)
    if pick_only:
        yield from hold(0.0, 30)
        return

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
    errors = []
    high_lift = lift + 0.08 * UP
    if checked:
        require_lift(env, goal.part, bolt["centre"])
        phase("plan_insertion")
        checker = Clearance(motion, goal.part, carrying=True)
    for lateral in (side, -side, np.cross(UP, side), -np.cross(UP, side)):
        upright = np.column_stack((UP, lateral, np.cross(UP, lateral)))
        orientation = upright @ hand_from_part
        insert = entry + upright @ hand_offset
        above = insert + 0.09 * UP
        try:
            if checked:
                targets = checker.path([(high_lift, rotation), (above, orientation), (insert, orientation)],
                                       bore_entry=True)
                travel = sum(np.linalg.norm(b - a) for a, b in zip([env.target] + targets[:-1], targets))
            else:
                target = motion.solve(above, orientation)
                travel, targets = np.linalg.norm(target - env.target), None
        except MotionError as exc:
            errors.append(str(exc))
            continue
        candidates.append((travel, orientation, insert, above, targets))
    if not candidates:
        detail = f": {', '.join(dict.fromkeys(errors))}" if checked else ""
        error = ClearanceError if checked else MotionError
        raise error(f"no reachable insertion approach{detail}")
    _, orientation, insert, above, targets = min(candidates, key=lambda candidate: candidate[0])
    phase("transfer")
    if targets:
        lift_q, above_q, insert_q = targets
        yield from motion.joints(lift_q, 0.0)
        yield from motion.joints(above_q, 0.0)
        phase("align")
        yield from motion.joints(insert_q, 0.0, speed=0.008, settle=16)
    else:
        yield from motion.move(high_lift, rotation, 0.0)
        yield from motion.move(above, orientation, 0.0)
        phase("align")
        yield from motion.move(insert, orientation, 0.0, speed=0.008, settle=16)
    release_grip = 0.28 if oracle_mode == "legacy" else 0.55
    phase("release")
    yield from hold(release_grip, 15)
    phase("retreat")
    yield from motion.move(insert - 0.06 * orientation[:, 2], orientation, release_grip, speed=0.012, settle=30)
