"""Flag-gated safe grasp execution chaining frozen Method A v3 wrist active-stereo poses.

Preserves the existing baseline controller completely (opt-in via `enable_wrist_grasp=True`
or `RC_ENABLE_WRIST_GRASP=1`). Uses ONLY runtime-observable proprioception, FK, gripper
feedback, and frozen `ActiveStereoEstimate` outputs — zero simulator truth at runtime.

Sequence:
  1. Abstention / uncertainty guard on frozen Method A v3 pose estimate.
  2. Conservative pre-grasp above target (aligned to part axis, gripper pre-shaped).
  3. Axis-aligned approach above grasp depth.
  4. Slow controlled descent with contact/tracking/force guards (retreat on anomaly).
  5. Smooth gripper close + settle.
  6. Controlled vertical lift + hold period to verify stable grasp without slip.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from policy.wrist_active_stereo import ActiveStereoEstimate
from policy.wrist_kinematics import (
    HOME_Q,
    TABLE_Z,
    fk_links,
    fk_tool0,
    interpolate_joint_trajectory,
)

# Conservative UR12e joint bounds (rad)
JOINT_LIMITS = np.array(
    [
        [-2.0 * np.pi, 2.0 * np.pi],
        [-2.0 * np.pi, 2.0 * np.pi],
        [-np.pi, np.pi],
        [-2.0 * np.pi, 2.0 * np.pi],
        [-2.0 * np.pi, 2.0 * np.pi],
        [-2.0 * np.pi, 2.0 * np.pi],
    ],
    dtype=float,
)

# Exact Robotiq 2F-140 pad tip offsets along tool0 +Z (measured from public embodiment):
#   open (g=1.0): 0.2453 m | pre-bolt (g=0.65): 0.2601 m | pre-washer (g=0.75): 0.2565 m
#   washer grasp (~60 mm, g~0.48): 0.2643 m | bolt grasp (~30 mm, g~0.26): 0.2678 m | closed (g=0.0): 0.2688 m
PAD_TIP_CLOSED_M = 0.2688
PAD_TIP_BOLT_M = 0.2678
PAD_TIP_WASHER_M = 0.2643
PAD_CENTER_GRASP_M = 0.2360


def is_wrist_grasp_enabled(flag: bool | None = None) -> bool:
    """Isolated feature flag so baseline controller behavior is preserved by default."""
    if flag is not None:
        return bool(flag)
    return os.environ.get("RC_ENABLE_WRIST_GRASP", "0").strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class GraspConfig:
    """Tunable grasp execution parameters (frozen after dev 100-149)."""

    enable_wrist_grasp: bool = True
    # Pose-uncertainty abstention guards
    max_center_std_m: float = 0.014
    max_axis_std_deg: float = 16.0
    min_vis_iou: float = 0.48
    # Geometry & clearances
    pregrasp_offset_m: float = 0.13
    approach_offset_m: float = 0.045
    lift_offset_m: float = 0.14
    washer_table_clearance_m: float = 0.0018
    lying_bolt_table_clearance_m: float = 0.0040
    leaning_bolt_table_clearance_m: float = 0.0080
    # Gripper pre-shaping (1.0 = fully open 134 mm, 0.0 = fully closed 6 mm)
    bolt_preopen: float = 0.65
    washer_preopen: float = 0.75
    close_target: float = 0.0
    # Motion speeds (rad/step; public engine clamp is 0.05 rad/step)
    transit_max_step_rad: float = 0.032
    descent_max_step_rad: float = 0.016
    lift_max_step_rad: float = 0.025
    # Timing
    close_steps: int = 24
    hold_steps: int = 25
    step_budget: int = 1200
    # Runtime force / contact guards during descent
    descent_force_guard_n: float = 22.0
    descent_lag_guard_rad: float = 0.09


@dataclass(frozen=True)
class GraspPlan:
    safe: bool
    status: str  # "ok" or "abstain_*"
    reason: str
    kind: str
    pose_type: str = "unknown"
    grasp_pos_tool0_m: np.ndarray | None = None
    grasp_rot_tool0: np.ndarray | None = None
    g_preopen: float = 0.70
    q_pregrasp: np.ndarray | None = None
    q_approach: np.ndarray | None = None
    q_grasp: np.ndarray | None = None
    q_lift: np.ndarray | None = None
    ik_pos_err_mm: float = 0.0
    ik_rot_err_deg: float = 0.0


@dataclass
class GraspExecutionResult:
    status: str  # "completed", "abstained_*", "retreat_contact_guard", "protective_stop", "budget_exceeded"
    reached_pregrasp: bool = False
    reached_approach: bool = False
    reached_grasp: bool = False
    reached_close: bool = False
    reached_lift: bool = False
    retreated: bool = False
    protective_stop: bool = False
    steps_used: int = 0
    gripper_at_close: float = 1.0
    gripper_at_lift: float = 1.0
    jaw_holding_at_close: bool = False
    jaw_holding_at_lift: bool = False
    max_tcp_force_n: float = 0.0
    max_momentum_kg_m_s: float = 0.0
    max_power_w: float = 0.0
    speed_scaled_steps: int = 0
    plan: GraspPlan | None = None
    frames_at_close: dict[str, np.ndarray] = field(default_factory=dict)
    frames_at_lift: dict[str, np.ndarray] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _rot_err_vec(r_cur: np.ndarray, r_des: np.ndarray) -> np.ndarray:
    """Small-angle axis-angle rotation error in base frame moving r_cur -> r_des."""
    r_err = r_des @ r_cur.T
    return 0.5 * np.array(
        [
            r_err[2, 1] - r_err[1, 2],
            r_err[0, 2] - r_err[2, 0],
            r_err[1, 0] - r_err[0, 1],
        ],
        dtype=float,
    )


def solve_tool0_ik(
    pos_des: np.ndarray,
    rot_des: np.ndarray,
    q_init: np.ndarray,
    *,
    max_iters: int = 70,
    damping: float = 0.03,
    pos_tol_m: float = 0.001,
    rot_tol_rad: float = 0.015,
) -> tuple[np.ndarray, float, float]:
    """Damped least-squares 6-DoF IK for UR12e `tool0` pose in UR base frame."""
    q = np.asarray(q_init, dtype=float).copy()
    eps = 1e-4
    pos_err = 1e9
    rot_err = 1e9
    for _ in range(max_iters):
        p_cur, r_cur = fk_tool0(q)
        ep = pos_des - p_cur
        er = _rot_err_vec(r_cur, rot_des)
        pos_err = float(np.linalg.norm(ep))
        rot_err = float(np.linalg.norm(er))
        if pos_err < pos_tol_m and rot_err < rot_tol_rad:
            break
        err = np.r_[ep, 0.35 * er]
        jac = np.zeros((6, 6), dtype=float)
        for j in range(6):
            q_p = q.copy()
            q_p[j] += eps
            p_p, r_p = fk_tool0(q_p)
            jac[:3, j] = (p_p - p_cur) / eps
            jac[3:, j] = 0.35 * _rot_err_vec(r_cur, r_p) / eps
        jjt = jac @ jac.T + (damping**2) * np.eye(6)
        dq = jac.T @ np.linalg.solve(jjt, err)
        step_norm = float(np.linalg.norm(dq))
        if step_norm > 0.25:
            dq *= 0.25 / step_norm
        q = np.clip(q + dq, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
    p_f, r_f = fk_tool0(q)
    pos_err = float(np.linalg.norm(pos_des - p_f))
    cos_ang = np.clip(0.5 * (float(np.trace(rot_des @ r_f.T)) - 1.0), -1.0, 1.0)
    rot_err = float(np.arccos(cos_ang))
    return q, pos_err, rot_err


def _check_arm_clearance(q: np.ndarray, *, min_elbow_z: float = TABLE_Z + 0.10, min_wrist_z: float = TABLE_Z + 0.16) -> bool:
    links = fk_links(q)
    if links["forearm_link"][0][2] < min_elbow_z:
        return False
    if links["wrist_1_link"][0][2] < min_wrist_z or links["wrist_2_link"][0][2] < min_wrist_z:
        return False
    return True


def _build_topdown_rotation(y_axis_xy: np.ndarray) -> np.ndarray:
    """Build right-handed tool0 rotation with +Z straight down and +Y along `y_axis_xy`."""
    z_ax = np.array([0.0, 0.0, -1.0], dtype=float)
    y_ax = np.array([float(y_axis_xy[0]), float(y_axis_xy[1]), 0.0], dtype=float)
    n = float(np.linalg.norm(y_ax))
    y_ax = np.array([0.0, 1.0, 0.0], dtype=float) if n < 1e-6 else y_ax / n
    x_ax = np.cross(y_ax, z_ax)
    x_ax /= max(float(np.linalg.norm(x_ax)), 1e-9)
    return np.column_stack((x_ax, y_ax, z_ax))


def plan_grasp_sequence(
    est: ActiveStereoEstimate,
    q_current: np.ndarray,
    cfg: GraspConfig = GraspConfig(),
) -> GraspPlan:
    """Plan pre-grasp -> approach -> grasp -> lift joint waypoints from a frozen Method A v3 estimate."""
    if not est.accepted or est.center_base_m is None or est.grasp_point_base_m is None or est.axis_base is None:
        return GraspPlan(
            safe=False,
            status=f"abstain_{est.status}",
            reason=f"pose estimator did not accept ({est.status})",
            kind=est.kind,
        )
    if est.center_std_m is not None and est.center_std_m > cfg.max_center_std_m:
        return GraspPlan(
            safe=False,
            status="abstain_uncertain_center",
            reason=f"center_std {est.center_std_m*1000:.1f}mm > {cfg.max_center_std_m*1000:.1f}mm",
            kind=est.kind,
        )
    if est.kind == "bolt" and est.axis_std_deg is not None and est.axis_std_deg > cfg.max_axis_std_deg:
        return GraspPlan(
            safe=False,
            status="abstain_uncertain_axis",
            reason=f"axis_std {est.axis_std_deg:.1f}deg > {cfg.max_axis_std_deg:.1f}deg",
            kind=est.kind,
        )
    if est.visibility_iou is not None and est.visibility_iou < cfg.min_vis_iou:
        return GraspPlan(
            safe=False,
            status="abstain_low_vis_iou",
            reason=f"vis_iou {est.visibility_iou:.2f} < {cfg.min_vis_iou:.2f}",
            kind=est.kind,
        )

    _, r_cur = fk_tool0(q_current)
    cur_y_xy = r_cur[:2, 1]
    if float(np.linalg.norm(cur_y_xy)) < 1e-4:
        cur_y_xy = np.array([0.0, 1.0])
    else:
        cur_y_xy = cur_y_xy / float(np.linalg.norm(cur_y_xy))

    axis = est.axis_base / max(float(np.linalg.norm(est.axis_base)), 1e-9)
    center = est.center_base_m
    grasp_pt = est.grasp_point_base_m

    if est.kind == "washer":
        pose_type = "washer_lying"
        y_xy = cur_y_xy
        g_preopen = cfg.washer_preopen
        target_xy = center[:2].copy()
        # Closed washer pad tip sits at TABLE_Z + washer_table_clearance_m (grips 5 mm rim cleanly)
        tool0_z = TABLE_Z + cfg.washer_table_clearance_m + PAD_TIP_WASHER_M
    else:
        az = abs(float(axis[2]))
        g_preopen = cfg.bolt_preopen
        if az >= 0.92:
            pose_type = "bolt_standing"
            y_xy = cur_y_xy
            target_xy = center[:2].copy()
            # Grip upper cylindrical shank ~15 mm above geometric center
            tool0_z = max(
                float(center[2]) + 0.015 + PAD_CENTER_GRASP_M,
                TABLE_Z + 0.030 + PAD_TIP_BOLT_M,
            )
        elif az >= 0.45:
            pose_type = "bolt_leaning"
            ax_xy = axis[:2].copy()
            if float(np.linalg.norm(ax_xy)) < 1e-4:
                y_xy = cur_y_xy
            else:
                ax_xy /= float(np.linalg.norm(ax_xy))
                y_xy = ax_xy if float(np.dot(ax_xy, cur_y_xy)) >= 0.0 else -ax_xy
            # Grasp on exposed shank (grasp_pt is 15 mm toward tip from mid-length, clear of fixture)
            target_xy = grasp_pt[:2].copy()
            tool0_z = max(
                float(grasp_pt[2]) + PAD_CENTER_GRASP_M + 0.004,
                TABLE_Z + cfg.leaning_bolt_table_clearance_m + PAD_TIP_BOLT_M,
            )
        else:
            pose_type = "bolt_lying"
            ax_xy = axis[:2].copy()
            ax_xy /= max(float(np.linalg.norm(ax_xy)), 1e-9)
            y_xy = ax_xy if float(np.dot(ax_xy, cur_y_xy)) >= 0.0 else -ax_xy
            target_xy = grasp_pt[:2].copy()
            # Closed bolt pad tip sits at TABLE_Z + lying_bolt_table_clearance_m (grips full 30 mm shank)
            tool0_z = max(
                float(grasp_pt[2]) + PAD_CENTER_GRASP_M + 0.004,
                TABLE_Z + cfg.lying_bolt_table_clearance_m + PAD_TIP_BOLT_M,
            )

    rot_des = _build_topdown_rotation(y_xy)
    p_grasp = np.array([target_xy[0], target_xy[1], tool0_z], dtype=float)
    p_approach = p_grasp + np.array([0.0, 0.0, cfg.approach_offset_m], dtype=float)
    p_pregrasp = p_grasp + np.array([0.0, 0.0, cfg.pregrasp_offset_m], dtype=float)
    p_lift = p_grasp + np.array([0.0, 0.0, cfg.lift_offset_m], dtype=float)

    # Solve IK sequentially along the approach path for smooth joint continuity
    q_pre, e_p0, e_r0 = solve_tool0_ik(p_pregrasp, rot_des, q_current)
    q_app, e_p1, e_r1 = solve_tool0_ik(p_approach, rot_des, q_pre)
    q_grp, e_p2, e_r2 = solve_tool0_ik(p_grasp, rot_des, q_app)
    q_lft, e_p3, e_r3 = solve_tool0_ik(p_lift, rot_des, q_grp)

    max_pos_err = max(e_p0, e_p1, e_p2, e_p3)
    max_rot_err = max(e_r0, e_r1, e_r2, e_r3)
    if max_pos_err > 0.006 or max_rot_err > np.deg2rad(5.0):
        return GraspPlan(
            safe=False,
            status="abstain_ik_failed",
            reason=f"IK error pos={max_pos_err*1000:.1f}mm rot={np.rad2deg(max_rot_err):.1f}deg",
            kind=est.kind,
            pose_type=pose_type,
            ik_pos_err_mm=max_pos_err * 1000.0,
            ik_rot_err_deg=float(np.rad2deg(max_rot_err)),
        )
    for name, q_wp in (("pregrasp", q_pre), ("approach", q_app), ("grasp", q_grp), ("lift", q_lft)):
        if not _check_arm_clearance(q_wp):
            return GraspPlan(
                safe=False,
                status="abstain_clearance",
                reason=f"unsafe arm/elbow clearance at {name}",
                kind=est.kind,
                pose_type=pose_type,
            )

    return GraspPlan(
        safe=True,
        status="ok",
        reason="ok",
        kind=est.kind,
        pose_type=pose_type,
        grasp_pos_tool0_m=p_grasp,
        grasp_rot_tool0=rot_des,
        g_preopen=g_preopen,
        q_pregrasp=q_pre,
        q_approach=q_app,
        q_grasp=q_grp,
        q_lift=q_lft,
        ik_pos_err_mm=max_pos_err * 1000.0,
        ik_rot_err_deg=float(np.rad2deg(max_rot_err)),
    )


def execute_safe_grasp(
    env,
    est: ActiveStereoEstimate,
    q_current: np.ndarray,
    *,
    steps_already_used: int = 0,
    cfg: GraspConfig = GraspConfig(),
    record_frames: list[dict[str, np.ndarray]] | None = None,
    record_stride: int = 2,
) -> GraspExecutionResult:
    """Execute pre-grasp -> approach -> force-guarded descent -> close -> lift+hold.

    Returns a GraspExecutionResult; never accesses simulator truth.
    """
    from rc_engine.env import JointDelta

    if not is_wrist_grasp_enabled(cfg.enable_wrist_grasp):
        return GraspExecutionResult(status="disabled", steps_used=0)

    plan = plan_grasp_sequence(est, q_current, cfg)
    res_out = GraspExecutionResult(status="pending", plan=plan)

    if not plan.safe:
        res_out.status = plan.status
        return res_out

    steps_used = 0
    q_cur = np.asarray(q_current, dtype=float).copy()
    last_step_res = None

    def _update_safety(step_res) -> float:
        peaks = step_res.limits.get("safety_peaks", {})
        f_n = float(peaks.get("tcp_force_n", 0.0))
        res_out.max_tcp_force_n = max(res_out.max_tcp_force_n, f_n)
        res_out.max_momentum_kg_m_s = max(res_out.max_momentum_kg_m_s, float(peaks.get("momentum_kg_m_s", 0.0)))
        res_out.max_power_w = max(res_out.max_power_w, float(peaks.get("power_w", 0.0)))
        sc = step_res.limits.get("speed_scaled", {})
        res_out.speed_scaled_steps = (
            int(sc.get("tcp_speed", 0)) + int(sc.get("elbow_speed", 0)) + int(sc.get("joint_clamp", 0))
        )
        if step_res.done:
            res_out.protective_stop = True
        return f_n

    def _step_once(dq: np.ndarray, gripper: float):
        nonlocal steps_used, q_cur, last_step_res
        if steps_already_used + steps_used >= cfg.step_budget:
            return None
        sr = env.step(JointDelta(values=tuple(np.asarray(dq, dtype=float).tolist()), gripper=float(gripper)))
        steps_used += 1
        q_cur = sr.obs.joint_pos.copy()
        last_step_res = sr
        _update_safety(sr)
        if record_frames is not None and (steps_used % record_stride == 0):
            record_frames.append({k: v.copy() for k, v in sr.obs.images.items()})
        return sr

    def _move_to(
        q_goal: np.ndarray,
        gripper: float,
        max_step: float,
        *,
        settle: int = 3,
        force_guard_n: float | None = None,
        lag_guard_rad: float | None = None,
    ) -> tuple[bool, str]:
        waypoints = interpolate_joint_trajectory(q_cur, q_goal, max_step=max_step)
        for wp in waypoints:
            dq = np.clip(wp - q_cur, -max_step, max_step)
            sr = _step_once(dq, gripper)
            if sr is None:
                return False, "budget_exceeded"
            if sr.done:
                return False, "protective_stop"
            if force_guard_n is not None:
                f_peak = float(sr.limits.get("safety_peaks", {}).get("tcp_force_n", 0.0))
                if f_peak > force_guard_n:
                    return False, "contact_guard"
            if lag_guard_rad is not None:
                lag = float(np.max(np.abs(wp - q_cur)))
                if lag > lag_guard_rad:
                    return False, "contact_guard"
        for _ in range(6):
            diff = q_goal - q_cur
            if float(np.max(np.abs(diff))) < 0.002:
                break
            dq = np.clip(diff, -max_step, max_step)
            sr = _step_once(dq, gripper)
            if sr is None:
                return False, "budget_exceeded"
            if sr.done:
                return False, "protective_stop"
            if force_guard_n is not None:
                f_peak = float(sr.limits.get("safety_peaks", {}).get("tcp_force_n", 0.0))
                if f_peak > force_guard_n:
                    return False, "contact_guard"
        for _ in range(settle):
            sr = _step_once(np.zeros(6), gripper)
            if sr is None:
                return False, "budget_exceeded"
            if sr.done:
                return False, "protective_stop"
        return True, "ok"

    def _retreat():
        res_out.retreated = True
        assert plan.q_pregrasp is not None
        _move_to(plan.q_pregrasp, plan.g_preopen, cfg.transit_max_step_rad, settle=2)

    # 1. Pre-grasp above part (pre-shaping gripper open during transit)
    assert plan.q_pregrasp is not None and plan.q_approach is not None
    assert plan.q_grasp is not None and plan.q_lift is not None

    ok, reason = _move_to(plan.q_pregrasp, plan.g_preopen, cfg.transit_max_step_rad, settle=4)
    if not ok:
        res_out.status = reason
        res_out.steps_used = steps_used
        return res_out
    res_out.reached_pregrasp = True

    # 2. Axis-aligned approach
    ok, reason = _move_to(plan.q_approach, plan.g_preopen, cfg.transit_max_step_rad * 0.75, settle=3)
    if not ok:
        res_out.status = reason
        res_out.steps_used = steps_used
        return res_out
    res_out.reached_approach = True

    # 3. Controlled descent with force/lag guards
    ok, reason = _move_to(
        plan.q_grasp,
        plan.g_preopen,
        cfg.descent_max_step_rad,
        settle=3,
        force_guard_n=cfg.descent_force_guard_n,
        lag_guard_rad=cfg.descent_lag_guard_rad,
    )
    if not ok:
        if reason == "contact_guard":
            _retreat()
            res_out.status = "retreat_contact_guard"
        else:
            res_out.status = reason
        res_out.steps_used = steps_used
        return res_out
    res_out.reached_grasp = True

    # 4. Smooth gripper close + settle
    for i in range(cfg.close_steps):
        frac = min(1.0, (i + 1) / max(1, cfg.close_steps - 8))
        g_cmd = plan.g_preopen * (1.0 - frac) + cfg.close_target * frac
        sr = _step_once(np.zeros(6), g_cmd)
        if sr is None:
            res_out.status = "budget_exceeded"
            res_out.steps_used = steps_used
            return res_out
        if sr.done:
            res_out.status = "protective_stop"
            res_out.steps_used = steps_used
            return res_out
    res_out.reached_close = True
    assert last_step_res is not None
    res_out.gripper_at_close = float(last_step_res.obs.gripper)
    res_out.jaw_holding_at_close = 0.095 <= res_out.gripper_at_close <= 0.85
    res_out.frames_at_close = {k: v.copy() for k, v in last_step_res.obs.images.items()}

    # 5. Controlled vertical lift with gripper closed
    ok, reason = _move_to(plan.q_lift, cfg.close_target, cfg.lift_max_step_rad, settle=2)
    if not ok:
        res_out.status = reason
        res_out.steps_used = steps_used
        return res_out

    # 6. Hold at lift height to verify zero slip
    for _ in range(cfg.hold_steps):
        sr = _step_once(np.zeros(6), cfg.close_target)
        if sr is None:
            res_out.status = "budget_exceeded"
            res_out.steps_used = steps_used
            return res_out
        if sr.done:
            res_out.status = "protective_stop"
            res_out.steps_used = steps_used
            return res_out

    res_out.reached_lift = True
    res_out.gripper_at_lift = float(last_step_res.obs.gripper)
    res_out.jaw_holding_at_lift = 0.095 <= res_out.gripper_at_lift <= 0.85
    res_out.frames_at_lift = {k: v.copy() for k, v in last_step_res.obs.images.items()}
    res_out.status = "completed"
    res_out.steps_used = steps_used
    return res_out
