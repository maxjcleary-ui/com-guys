"""Fixture-stage manipulation: transport, tray placement, bore insertion,
hex-pocket seating, and vertical reorientation of parts held by the gripper.

Flag-gated (`RC_ENABLE_FIXTURE_STAGE=1` or PlaceConfig(enable_fixture_stage)).
Uses ONLY proprioception, FK, gripper feedback and the frozen Method A /
fixture-scene estimates — zero simulator truth at runtime.

Part-frame tracking: when a part is grasped we record its estimate axis and
key points in the *tool0 frame* at the grasp configuration. Every subsequent
joint move keeps the part rigid relative to tool0 (the friction grasp holds),
so its world pose is recovered by FK without further vision.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from policy.wrist_kinematics import (
    JOINT_LOWER,
    JOINT_UPPER,
    TABLE_Z,
    fk_tool0,
    interpolate_joint_trajectory,
)
from policy.wrist_grasp_executor import (
    _build_topdown_rotation,
    _check_arm_clearance,
    solve_tool0_ik,
)

PAD_TIP_CLOSED_M = 0.2688
BLOCK_TOP_LOCAL_Z = 0.115  # raised fixture block top above table (public spec)

# MT3-style interaction template.  The interaction is authored once in the
# fixture frame, then transformed by the estimated fixture pose.  Values are
# bolt-tip heights above the raised block top.
BOLT_BORE_DESCENT_Z_OFFSETS_M = (0.100, 0.060, 0.030, 0.010, -0.010)


def is_fixture_stage_enabled(flag: bool | None = None) -> bool:
    if flag is not None:
        return bool(flag)
    return os.environ.get("RC_ENABLE_FIXTURE_STAGE", "0").strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class PlaceConfig:
    enable_fixture_stage: bool = True
    step_budget: int = 1200
    transit_max_step_rad: float = 0.022
    descent_max_step_rad: float = 0.010
    rotate_max_step_rad: float = 0.018
    descent_force_guard_n: float = 14.0
    descent_lag_guard_rad: float = 0.09
    # Clearances
    transport_height_m: float = 0.34       # tool0 z above TABLE_Z while travelling
    approach_clearance_m: float = 0.09     # vertical offset above release pose
    release_steps: int = 12
    settle_steps: int = 4
    retreat_m: float = 0.10
    max_ik_pos_err_m: float = 0.007
    max_ik_rot_err_rad: float = math.radians(6.0)


@dataclass
class PlaceResult:
    status: str = "pending"
    steps_used: int = 0
    protective_stop: bool = False
    retreated: bool = False
    max_tcp_force_n: float = 0.0
    max_momentum_kg_m_s: float = 0.0
    max_power_w: float = 0.0
    speed_scaled_steps: int = 0
    reached_transport: bool = False
    reached_release: bool = False
    reoriented: bool = False
    frames_at_release: dict[str, np.ndarray] | None = None
    frames_at_retreat: dict[str, np.ndarray] | None = None
    detail: str = ""


# ---------------------------------------------------------------------------
# Held-part rigid-frame bookkeeping

@dataclass
class HeldPart:
    """A part held rigidly in the gripper; tracks its geometry in tool0 frame."""

    axis_tool0: np.ndarray          # bolt tip->head axis / nut bore axis / nut flat normal
    keypoints_tool0: dict[str, np.ndarray] = field(default_factory=dict)
    kind: str = "part"

    @classmethod
    def from_world(
        cls,
        q_grasp: np.ndarray,
        *,
        axis_world: np.ndarray,
        kind: str,
        keypoints_world: dict[str, np.ndarray] | None = None,
    ) -> "HeldPart":
        _, r = fk_tool0(q_grasp)
        a = np.asarray(axis_world, dtype=float)
        a /= max(float(np.linalg.norm(a)), 1e-9)
        kp = {}
        for name, p in (keypoints_world or {}).items():
            kp[name] = r.T @ (np.asarray(p, dtype=float) - fk_tool0(q_grasp)[0])
        return cls(axis_tool0=r.T @ a, keypoints_tool0=kp, kind=kind)

    def axis_world(self, q: np.ndarray) -> np.ndarray:
        _, r = fk_tool0(q)
        return r @ self.axis_tool0

    def keypoint_world(self, name: str, q: np.ndarray) -> np.ndarray | None:
        if name not in self.keypoints_tool0:
            return None
        p, r = fk_tool0(q)
        return p + r @ self.keypoints_tool0[name]


@dataclass(frozen=True)
class HeldKeypointPlan:
    safe: bool
    reason: str
    q_waypoints: tuple[np.ndarray, ...] = ()
    targets_base: tuple[np.ndarray, ...] = ()
    max_ik_pos_err_m: float = 0.0
    max_ik_rot_err_rad: float = 0.0
    yaw_rad: float | None = None


def _rmat_z(angle: float) -> np.ndarray:
    c, s = math.cos(float(angle)), math.sin(float(angle))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _min_joint_slack(q: np.ndarray) -> float:
    q = np.asarray(q, dtype=float)
    return float(np.minimum(q - JOINT_LOWER, JOINT_UPPER - q).min())


def _joint_limit_detail(q: np.ndarray) -> str:
    q = np.asarray(q, dtype=float)
    over = np.where(q < JOINT_LOWER)[0].tolist() + np.where(q > JOINT_UPPER)[0].tolist()
    i = int(over[0]) if over else int(np.argmin(np.minimum(q - JOINT_LOWER, JOINT_UPPER - q)))
    return (
        f"joint_limit[i={i} q={q[i]:+.4f} "
        f"range=({JOINT_LOWER[i]:+.4f},{JOINT_UPPER[i]:+.4f}) "
        f"excess={max(JOINT_LOWER[i] - q[i], q[i] - JOINT_UPPER[i]) * 1000:+.2f}mrad] "
        f"q={q.tolist()} q_min={JOINT_LOWER.tolist()} q_max={JOINT_UPPER.tolist()}"
    )


def _solve_keypoint_ik(
    held: HeldPart,
    keypoint: str,
    target_base: np.ndarray,
    rot_tool0: np.ndarray,
    q_init: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    kp_tool = np.asarray(held.keypoints_tool0[keypoint], dtype=float)
    tool_target = np.asarray(target_base, dtype=float) - np.asarray(rot_tool0) @ kp_tool
    return solve_tool0_ik(tool_target, rot_tool0, q_init)


def _check_ik_and_limits(
    q_goal: np.ndarray,
    ep: float,
    er: float,
    i: int,
    cfg: PlaceConfig,
) -> str | None:
    if ep > cfg.max_ik_pos_err_m or er > cfg.max_ik_rot_err_rad:
        return f"ik[{i}](pos={ep*1000:.1f}mm,rot={np.rad2deg(er):.1f}deg)"
    if np.any(q_goal < JOINT_LOWER) or np.any(q_goal > JOINT_UPPER):
        return _joint_limit_detail(q_goal)
    return None


def _check_path_clearance(
    q_prev: np.ndarray,
    q_goal: np.ndarray,
    i: int,
    cfg: PlaceConfig,
    *,
    interaction: bool,
) -> str | None:
    for q in interpolate_joint_trajectory(q_prev, q_goal, max_step=0.03):
        if not _check_arm_clearance(
            q,
            min_elbow_z=TABLE_Z + 0.08,
            min_wrist_z=TABLE_Z + (0.12 if interaction else 0.16),
        ):
            return f"clearance[{i}]"
    return None


def plan_held_keypoint_path_yaw_sweep(
    q_start: np.ndarray,
    held: HeldPart,
    keypoint: str,
    targets_base: list[np.ndarray] | tuple[np.ndarray, ...],
    rot_tool0: np.ndarray,
    cfg: PlaceConfig = PlaceConfig(),
    *,
    yaw_step_rad: float = math.radians(30.0),
    margin_rad: float = math.radians(5.0),
    interaction: bool = False,
    interaction_from_index: int | None = None,
    yaw_after_index: int = 0,
    height_target_index: int = 0,
    target_zs: tuple[float, ...] = (),
) -> HeldKeypointPlan:
    """Lift without yaw, then spin about +z through the held keypoint.

    Return the checked joint waypoints in execution order, including the yaw
    steps at targets_base[yaw_after_index]. Score the minimum slack across
    the entire path, lightly penalised by displacement from q_start at
    the pre-insert pose (height_target_index).
    """
    if keypoint not in held.keypoints_tool0:
        return HeldKeypointPlan(False, f"missing_keypoint:{keypoint}")
    targets = [np.asarray(t, dtype=float) for t in targets_base]
    q_seed = np.asarray(q_start, dtype=float)
    rot = np.asarray(rot_tool0, dtype=float)
    if not targets:
        return HeldKeypointPlan(False, "empty_path")
    yaws = np.arange(-math.pi, math.pi - 1e-9, yaw_step_rad)
    best_score = -math.inf
    best_plan = HeldKeypointPlan(False, "no_yaw_candidate")
    fail_hist: dict[str, int] = {}
    failures: dict[str, str] = {}
    for z in target_zs or (None,):
        for yaw in yaws:
            targets_i = list(targets)
            if z is not None:
                targets_i[height_target_index] = targets_i[height_target_index].copy()
                targets_i[height_target_index][2] = z
            poses = []
            r_yaw = _rmat_z(yaw) @ rot
            for i, target in enumerate(targets_i):
                poses.append((i, "target", target, rot if i <= yaw_after_index else r_yaw))
                if i == yaw_after_index and abs(yaw) > 1e-9:
                    n_sub = math.ceil(abs(yaw) / yaw_step_rad - 1e-9)
                    poses.extend(
                        (i, "yaw", target, _rmat_z(yaw * j / n_sub) @ rot)
                        for j in range(1, n_sub + 1)
                    )
            q_prev = q_seed
            q_preinsert = q_seed
            min_slack = math.inf
            qs: list[np.ndarray] = []
            waypoints: list[np.ndarray] = []
            max_ep = max_er = 0.0
            for i, phase, target, orientation in poses:
                q_goal, ep, er = _solve_keypoint_ik(held, keypoint, target, orientation, q_prev)
                max_ep, max_er = max(max_ep, ep), max(max_er, er)
                reason = _check_ik_and_limits(q_goal, ep, er, i, cfg)
                slack = _min_joint_slack(q_goal)
                if reason is None and slack < margin_rad:
                    reason = f"slack[{i}]<{np.rad2deg(margin_rad):.0f}deg: {_joint_limit_detail(q_goal)}"
                if reason is None:
                    reason = _check_path_clearance(
                        q_prev, q_goal, i, cfg,
                        interaction=interaction or (
                            interaction_from_index is not None and i >= interaction_from_index
                        ),
                    )
                if reason is not None:
                    key = f"{phase}[{i}]:{reason.split('[', 1)[0]}"
                    fail_hist[key] = fail_hist.get(key, 0) + 1
                    tag = f"yaw={math.degrees(yaw):+.0f}" + (f",z={z:+.3f}" if z is not None else "")
                    failures.setdefault(key, f"{tag} {phase}[{i}]: {reason}")
                    break
                min_slack = min(min_slack, slack)
                qs.append(q_goal)
                waypoints.append(target)
                q_prev = q_goal
                if i == height_target_index:
                    q_preinsert = q_goal
            else:
                score = min_slack - 0.1 * float(np.linalg.norm(q_preinsert - q_seed))
                if score > best_score:
                    best_score = score
                    best_plan = HeldKeypointPlan(
                        True, "ok", tuple(qs), tuple(waypoints), max_ep, max_er, yaw_rad=float(yaw)
                    )
    if not best_plan.safe:
        hist = ",".join(f"{k}x{v}" for k, v in sorted(fail_hist.items(), key=lambda kv: -kv[1]))
        return HeldKeypointPlan(False, f"yaw_sweep:{hist}|{' | '.join(failures.values())}")
    return best_plan


def fixture_local_xyz_to_base(
    fixture_xy: np.ndarray,
    fixture_yaw: float,
    local_xyz: np.ndarray,
) -> np.ndarray:
    """Fixture-local xyz (z above table) to UR base_link coordinates."""
    c, s = math.cos(float(fixture_yaw)), math.sin(float(fixture_yaw))
    local = np.asarray(local_xyz, dtype=float)
    xy = np.asarray(fixture_xy, dtype=float) + np.array(
        [c * local[0] - s * local[1], s * local[0] + c * local[1]]
    )
    return np.array([xy[0], xy[1], TABLE_Z + local[2]], dtype=float)


def plan_held_keypoint_path(
    q_start: np.ndarray,
    held: HeldPart,
    keypoint: str,
    targets_base: list[np.ndarray] | tuple[np.ndarray, ...],
    rot_tool0: np.ndarray,
    cfg: PlaceConfig = PlaceConfig(),
    *,
    interaction: bool = False,
) -> HeldKeypointPlan:
    """Preflight a held-part path before moving.

    The requested poses are for a part keypoint, never the flange.  For each
    target, solve tool0 from the frozen grasp transform, then check IK error,
    joint limits, arm clearance and every interpolated joint waypoint.
    """
    if keypoint not in held.keypoints_tool0:
        return HeldKeypointPlan(False, f"missing_keypoint:{keypoint}")
    q_prev = np.asarray(q_start, dtype=float).copy()
    kp_tool = np.asarray(held.keypoints_tool0[keypoint], dtype=float)
    qs: list[np.ndarray] = []
    max_ep = max_er = 0.0
    for i, target in enumerate(targets_base):
        target = np.asarray(target, dtype=float)
        tool_target = target - np.asarray(rot_tool0) @ kp_tool
        q_goal, ep, er = solve_tool0_ik(tool_target, rot_tool0, q_prev)
        max_ep, max_er = max(max_ep, ep), max(max_er, er)
        if ep > cfg.max_ik_pos_err_m or er > cfg.max_ik_rot_err_rad:
            return HeldKeypointPlan(
                False, f"ik[{i}](pos={ep*1000:.1f}mm,rot={np.rad2deg(er):.1f}deg)",
                max_ik_pos_err_m=max_ep, max_ik_rot_err_rad=max_er,
            )
        if np.any(q_goal < JOINT_LOWER) or np.any(q_goal > JOINT_UPPER):
            return HeldKeypointPlan(False, f"joint_limit[{i}]")
        for q in interpolate_joint_trajectory(q_prev, q_goal, max_step=0.03):
            if not _check_arm_clearance(
                q,
                min_elbow_z=TABLE_Z + 0.08,
                min_wrist_z=TABLE_Z + (0.12 if interaction else 0.16),
            ):
                return HeldKeypointPlan(False, f"clearance[{i}]")
        qs.append(q_goal)
        q_prev = q_goal
    return HeldKeypointPlan(
        True, "ok", tuple(qs), tuple(np.asarray(t) for t in targets_base),
        max_ep, max_er,
    )


def execute_held_keypoint_plan(
    mover: "_Mover",
    plan: HeldKeypointPlan,
    *,
    gripper: float = 0.0,
    interaction: bool = False,
) -> tuple[bool, str]:
    if not plan.safe:
        return False, f"abstain_{plan.reason}"
    for q in plan.q_waypoints:
        ok, reason = mover.move_to(
            q,
            gripper,
            mover.cfg.descent_max_step_rad if interaction else mover.cfg.transit_max_step_rad,
            settle=2,
            force_guard_n=mover.cfg.descent_force_guard_n if interaction else None,
            lag_guard_rad=mover.cfg.descent_lag_guard_rad if interaction else None,
        )
        if not ok:
            return False, reason
    return True, "ok"


# ---------------------------------------------------------------------------
# Low-level guarded mover

class _Mover:
    def __init__(self, env, res: PlaceResult, cfg: PlaceConfig, steps_offset: int,
                 record_frames: list | None, record_stride: int):
        self.env = env
        self.res = res
        self.cfg = cfg
        self.steps_offset = steps_offset
        self.record_frames = record_frames
        self.record_stride = record_stride
        self.q_cur: np.ndarray | None = None
        self.last = None

    def _track(self, sr) -> float:
        peaks = sr.limits.get("safety_peaks", {})
        f_n = float(peaks.get("tcp_force_n", 0.0))
        self.res.max_tcp_force_n = max(self.res.max_tcp_force_n, f_n)
        self.res.max_momentum_kg_m_s = max(self.res.max_momentum_kg_m_s, float(peaks.get("momentum_kg_m_s", 0.0)))
        self.res.max_power_w = max(self.res.max_power_w, float(peaks.get("power_w", 0.0)))
        sc = sr.limits.get("speed_scaled", {})
        self.res.speed_scaled_steps += int(sc.get("tcp_speed", 0)) + int(sc.get("elbow_speed", 0)) + int(sc.get("joint_clamp", 0))
        if sr.done:
            self.res.protective_stop = True
        return f_n

    def step(self, dq: np.ndarray, gripper: float):
        from rc_engine.env import JointDelta

        if self.steps_offset + self.res.steps_used >= self.cfg.step_budget:
            return None
        sr = self.env.step(JointDelta(values=tuple(np.asarray(dq, dtype=float).tolist()), gripper=float(gripper)))
        self.res.steps_used += 1
        self.q_cur = sr.obs.joint_pos.copy()
        self.last = sr
        self._track(sr)
        if self.record_frames is not None and self.res.steps_used % self.record_stride == 0:
            self.record_frames.append({k: v.copy() for k, v in sr.obs.images.items()})
        return sr

    def move_to(self, q_goal: np.ndarray, gripper: float, max_step: float, *,
                settle: int = 3, force_guard_n: float | None = None,
                lag_guard_rad: float | None = None) -> tuple[bool, str]:
        assert self.q_cur is not None
        waypoints = interpolate_joint_trajectory(self.q_cur, q_goal, max_step=max_step)
        for wp in waypoints:
            sr = self.step(np.clip(wp - self.q_cur, -max_step, max_step), gripper)
            if sr is None:
                return False, "budget_exceeded"
            if sr.done:
                return False, "protective_stop"
            if force_guard_n is not None and float(sr.limits.get("safety_peaks", {}).get("tcp_force_n", 0.0)) > force_guard_n:
                return False, "contact_guard"
            if lag_guard_rad is not None and float(np.max(np.abs(wp - self.q_cur))) > lag_guard_rad:
                return False, "contact_guard"
        for _ in range(6):
            diff = q_goal - self.q_cur
            if float(np.max(np.abs(diff))) < 0.002:
                break
            sr = self.step(np.clip(diff, -max_step, max_step), gripper)
            if sr is None:
                return False, "budget_exceeded"
            if sr.done:
                return False, "protective_stop"
            if force_guard_n is not None and float(sr.limits.get("safety_peaks", {}).get("tcp_force_n", 0.0)) > force_guard_n:
                return False, "contact_guard"
        for _ in range(settle):
            sr = self.step(np.zeros(6), gripper)
            if sr is None:
                return False, "budget_exceeded"
            if sr.done:
                return False, "protective_stop"
        return True, "ok"

    def move_cartesian(self, p_goal: np.ndarray, r_goal: np.ndarray, gripper: float,
                       max_step: float, **kw) -> tuple[bool, str]:
        """IK + move_to toward an absolute tool0 pose."""
        q_goal, e_p, e_r = solve_tool0_ik(p_goal, r_goal, self.q_cur)
        if e_p > self.cfg.max_ik_pos_err_m or e_r > self.cfg.max_ik_rot_err_rad:
            return False, f"abstain_ik_failed(pos={e_p*1000:.1f}mm,rot={np.rad2deg(e_r):.1f}deg)"
        return self.move_to(q_goal, gripper, max_step, **kw)


# ---------------------------------------------------------------------------
# Reorientation

def _rotation_to_vertical(axis_world: np.ndarray) -> np.ndarray:
    """Shortest rotation sending `axis_world` to +z."""
    a = np.asarray(axis_world, dtype=float)
    a /= max(float(np.linalg.norm(a)), 1e-9)
    z = np.array([0.0, 0.0, 1.0])
    n = np.cross(a, z)
    nn = float(np.linalg.norm(n))
    if nn < 1e-6:
        return np.eye(3)
    n /= nn
    ang = math.acos(float(np.clip(np.dot(a, z), -1.0, 1.0)))
    return Rotation.from_rotvec(n * ang).as_matrix()


def reorient_axis_vertical(
    mover: _Mover,
    held: HeldPart,
    gripper: float,
    cfg: PlaceConfig,
) -> tuple[bool, str]:
    """Rotate tool0 so the held part's tracked axis points world +z (head-up /
    face-up), keeping the wrist position. Returns after settling."""
    a_world = held.axis_world(mover.q_cur)
    if float(a_world[2]) > 0.995:
        return True, "already_vertical"
    r_net = _rotation_to_vertical(a_world)
    p_cur, r_cur = fk_tool0(mover.q_cur)
    r_goal = r_net @ r_cur
    ok, reason = mover.move_cartesian(p_cur, r_goal, gripper, cfg.rotate_max_step_rad, settle=3)
    if not ok:
        return False, reason
    if held.axis_world(mover.q_cur)[2] < 0.985:
        return False, "reorient_underrotated"
    return True, "ok"


# ---------------------------------------------------------------------------
# Placement primitives

def execute_place(
    env,
    q_current: np.ndarray,
    *,
    seat_xy: np.ndarray,
    ref_z: float,
    low_offset_m: float,
    held: HeldPart | None = None,
    hold_gripper: float = 0.0,
    steps_already_used: int = 0,
    cfg: PlaceConfig = PlaceConfig(),
    record_frames: list | None = None,
    record_stride: int = 3,
    yaw_about_z_rad: float | None = None,
    seat_refine=None,
) -> PlaceResult:
    """Transport held part over `seat_xy`, descend until its lowest point
    (tracked keypoint, or the closed pad tip) sits at `ref_z + low_offset_m`,
    open the gripper, retreat. `low_offset_m` is negative to push a bolt tip
    below a bore mouth, positive to drop a part onto a tray/pocket floor.

    `yaw_about_z_rad`: if given, pre-rotate tool0 about world +z by this angle
    before descending (hex-pocket flat alignment).
    """
    res = PlaceResult()
    if not is_fixture_stage_enabled(cfg.enable_fixture_stage):
        res.status = "disabled"
        return res
    mover = _Mover(env, res, cfg, steps_already_used, record_frames, record_stride)
    mover.q_cur = np.asarray(q_current, dtype=float).copy()

    p_cur, r_cur = fk_tool0(mover.q_cur)
    if yaw_about_z_rad is not None:
        c, s = math.cos(yaw_about_z_rad), math.sin(yaw_about_z_rad)
        r_cur = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ r_cur

    # Lowest held-part extent below tool0 origin along world -z (conservative).
    drop = 0.0
    if held is not None and held.keypoints_tool0:
        # Recompute the part extent under the *release* orientation.
        zs = [float((r_cur @ kp)[2]) for kp in held.keypoints_tool0.values()]
        if zs:
            drop = max(0.0, -min(zs))
    pad_tip = PAD_TIP_CLOSED_M
    clearance_z = max(pad_tip, drop)

    # Transit must clear the raised fixture block (115 mm) with margin.
    transit_z = TABLE_Z + max(cfg.transport_height_m,
                              BLOCK_TOP_LOCAL_Z + clearance_z + 0.045)

    if seat_refine is not None:
        # Terminal guidance: hover ~10 cm toward the robot off the predicted
        # seat, let the caller refine the seat xy from the wrist view, then
        # approach the corrected position.
        p_look = np.array([seat_xy[0], seat_xy[1] - 0.10, transit_z])
        ok, reason = mover.move_cartesian(p_look, r_cur, hold_gripper,
                                          cfg.transit_max_step_rad, settle=3)
        if not ok:
            res.status = reason
            res.detail = "seat_refine_look"
            return res
        corr = seat_refine(mover.last.obs.images["wrist"], mover.q_cur, seat_xy)
        if corr is not None:
            corr = np.asarray(corr, dtype=float)
            if np.linalg.norm(corr - seat_xy) < 0.10:
                seat_xy = corr
                res.detail = "seat_refined"

    p_transit = np.array([seat_xy[0], seat_xy[1], transit_z])
    p_above = np.array([seat_xy[0], seat_xy[1], ref_z + cfg.approach_clearance_m + clearance_z])
    p_release = np.array([seat_xy[0], seat_xy[1], ref_z + low_offset_m + clearance_z])

    for p_goal, label, spd in (
        (p_transit, "transport", cfg.transit_max_step_rad),
        (p_above, "approach", cfg.transit_max_step_rad * 0.75),
    ):
        ok, reason = mover.move_cartesian(p_goal, r_cur, hold_gripper, spd, settle=3)
        if not ok:
            res.status = reason
            res.detail = label
            return res
    res.reached_transport = True

    ok, reason = mover.move_cartesian(
        p_release, r_cur, hold_gripper, cfg.descent_max_step_rad, settle=cfg.settle_steps,
        force_guard_n=cfg.descent_force_guard_n, lag_guard_rad=cfg.descent_lag_guard_rad,
    )
    if not ok:
        if reason == "contact_guard":
            # Back off 20 mm; contact during insert release is expected only via
            # the part touching the chamfer, which the lag guard covers.
            p_back = np.array([seat_xy[0], seat_xy[1], float(fk_tool0(mover.q_cur)[0][2]) + 0.02])
            _, r_now = fk_tool0(mover.q_cur)
            mover.move_cartesian(p_back, r_now, hold_gripper, cfg.transit_max_step_rad, settle=2)
            res.retreated = True
            res.status = "retreat_contact_guard"
        else:
            res.status = reason
        res.detail = "release_descent"
        return res

    # Open the gripper gradually; a small extra descent frees wedged parts.
    for i in range(cfg.release_steps):
        g = hold_gripper + (1.0 - hold_gripper) * (i + 1) / cfg.release_steps
        dq = np.zeros(6)
        if i == cfg.release_steps // 2 and low_offset_m < 0.0:
            p_now, r_now = fk_tool0(mover.q_cur)
            q_push, e_p, e_r = solve_tool0_ik(p_now + np.array([0.0, 0.0, -0.004]), r_now, mover.q_cur)
            if e_p < cfg.max_ik_pos_err_m:
                diff = q_push - mover.q_cur
                dq = np.clip(diff, -cfg.descent_max_step_rad, cfg.descent_max_step_rad)
        sr = mover.step(dq, g)
        if sr is None:
            res.status = "budget_exceeded"
            return res
        if sr.done:
            res.status = "protective_stop"
            return res
    res.reached_release = True
    res.frames_at_release = {k: v.copy() for k, v in mover.last.obs.images.items()}

    p_rt, r_rt = fk_tool0(mover.q_cur)
    p_retreat = p_rt + np.array([0.0, 0.0, cfg.retreat_m])
    ok, _ = mover.move_cartesian(p_retreat, r_rt, 1.0, cfg.transit_max_step_rad, settle=2)
    res.frames_at_retreat = {k: v.copy() for k, v in mover.last.obs.images.items()}
    res.status = "completed" if ok else "retreat_failed"
    return res


# ---------------------------------------------------------------------------
# Stage helpers per seat kind

def bolt_insert_plan(
    held: HeldPart,
    q: np.ndarray,
    bore_xy: np.ndarray,
    bore_top_z: float,
    *,
    tip_name: str = "tip",
    head_name: str = "head",
) -> dict:
    """Release plan for a vertical head-up bolt into a vertical bore.

    `held` must carry `tip`/`head` world keypoints captured at grasp. Returns
    the seat reference, the target low offset (tip inside the chamfer) and
    whether a vertical reorientation is needed first.
    """
    axis = held.axis_world(q)
    needs_reorient = float(axis[2]) < 0.94
    return {
        "needs_reorient": needs_reorient,
        "release_xy": bore_xy,
        "ref_z": bore_top_z,
        "low_offset_m": -0.012,
    }
