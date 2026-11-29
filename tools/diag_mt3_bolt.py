"""One focused MT3-style bolt alignment + interaction diagnostic.

The simulator oracle supplies the part and fixture pose only for this diagnostic.
The policy path itself is expressed as:

  fixture estimate -> fixture-local bolt-tip bottleneck -> tool pose from the
  frozen held-part-in-tool transform -> preflight -> fixture-local descent demo

No release, nut interaction, end-to-end episode, or extra seed is run.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
from scipy.spatial.transform import Rotation

import policy.wrist_active_stereo  # torch before MuJoCo/osmesa
from policy.fixture_place import (
    BLOCK_TOP_LOCAL_Z,
    BOLT_BORE_DESCENT_Z_OFFSETS_M,
    HeldKeypointPlan,
    HeldPart,
    PlaceConfig,
    PlaceResult,
    _Mover,
    execute_held_keypoint_plan,
    fixture_local_xyz_to_base,
    plan_held_keypoint_path,
)
from policy.fixture_scene import BORE_M16_LOCAL
from policy.wrist_grasp_executor import execute_safe_grasp, solve_tool0_ik
from policy.wrist_kinematics import TABLE_Z, fk_tool0
from rc_engine.tasks.tabletop import TabletopEnv

BOTTLENECK_HEIGHTS_M = (0.04, 0.06, 0.08)  # bolt tip above bore top
N_YAW = 24
DESCENT_Z_M = (0.030, 0.010, -0.010)  # fixture-local tip heights above bore top
from tools import benchmark_fixture_stage as B


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    assert args.seed == 0, "this focused diagnostic is frozen to seed 0"

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    out = Path(args.output)
    (out / "keyframes").mkdir(parents=True, exist_ok=True)
    env = TabletopEnv("bolt_and_nut_to_fixture")
    obs0 = env.reset(seed=args.seed)
    base_w = env.data.xpos[env.model.body("base_link").id].copy()

    state = dict(phase="grasp", step=0)
    frames: list[tuple[dict[str, np.ndarray], dict]] = []
    trace: list[dict] = []
    raw_step = env.step

    def true_tip_base() -> np.ndarray:
        p_w, r = env.part_pose("small_bolt")
        return p_w - base_w + r[:, 0] * env.task.part("small_bolt").part.tip_x

    def logged_step(action):
        sr = raw_step(action)
        state["step"] += 1
        tip = true_tip_base()
        f = float(sr.limits.get("safety_peaks", {}).get("tcp_force_n", 0.0))
        row = dict(
            step=state["step"],
            phase=state["phase"],
            true_tip_base=tip.tolist(),
            tcp_force_n=f,
            protective_stop=bool(env.protective_stop),
        )
        trace.append(row)
        if state["step"] % 2 == 0:
            frames.append(({k: v.copy() for k, v in sr.obs.images.items()}, row))
        return sr

    env.step = logged_step

    # Oracle part estimate, fed to the frozen Method A executor.
    part_w, part_r = env.part_pose("small_bolt")
    part_b = part_w - base_w
    est = B._est_from_part(
        "bolt", part_b[:2], part_r[:, 0], float(part_b[2] - TABLE_Z), half=0.030
    )
    gres = execute_safe_grasp(env, est, obs0.joint_pos.copy())
    q = env.data.qpos[:6].copy()
    held = B._est_to_held(q, est)

    # Reorient with the already-validated tip-planted pivot.
    state["phase"] = "pivot"
    cfg = PlaceConfig()
    pivot_res = PlaceResult()
    mover = _Mover(env, pivot_res, cfg, state["step"], None, 1)
    mover.q_cur = q
    axis = held.axis_world(q)
    angle = float(np.arccos(np.clip(axis[2], -1.0, 1.0)))
    rot_axis = np.cross(axis, [0.0, 0.0, 1.0])
    rot_axis /= max(float(np.linalg.norm(rot_axis)), 1e-9)
    p0, r0 = fk_tool0(q)
    tip0 = held.keypoint_world("tip", q)
    assert tip0 is not None
    tip_tool = held.keypoints_tool0["tip"]
    pivot_ok = True
    pivot_reason = "ok"
    for frac in np.linspace(1 / 12, 1.0, 12):
        r_goal = Rotation.from_rotvec(rot_axis * angle * frac).as_matrix() @ r0
        p_goal = tip0 - r_goal @ tip_tool + np.array([0.0, 0.0, 0.004])
        q_goal, ep, er = solve_tool0_ik(p_goal, r_goal, mover.q_cur)
        pivot_ok, pivot_reason = mover.move_to(
            q_goal, 0.0, cfg.rotate_max_step_rad, settle=2
        )
        if not pivot_ok:
            break

    q_pivot = mover.q_cur.copy()
    _, r_hold = fk_tool0(q_pivot)

    # Oracle fixture pose. The bottleneck and interaction remain fixture-local.
    seat = env.seats["bore_m16"]
    fixture_xy = np.array([seat.pose.x, seat.pose.y])
    fixture_yaw = float(seat.pose.yaw)
    bottleneck_local = np.array(
        [BORE_M16_LOCAL[0], BORE_M16_LOCAL[1], BLOCK_TOP_LOCAL_Z + 0.100]
    )
    bottleneck_base = fixture_local_xyz_to_base(
        fixture_xy, fixture_yaw, bottleneck_local
    )

    # MT3 alignment: the M16 bore is axisymmetric, so tool yaw about world z is a
    # free DOF.  Search yaw x bottleneck height; tool pose comes from the tracked
    # tip-in-tool transform; keep the feasible candidate closest to current joints.
    tracked_tip = held.keypoint_world("tip", q_pivot)
    assert tracked_tip is not None
    tip_in_tool = np.asarray(held.keypoints_tool0["tip"], dtype=float)
    block_top_z = TABLE_Z + BLOCK_TOP_LOCAL_Z
    candidates: list[dict] = []
    best = None
    for h in BOTTLENECK_HEIGHTS_M:
        bl = np.array([BORE_M16_LOCAL[0], BORE_M16_LOCAL[1], BLOCK_TOP_LOCAL_Z + h])
        bb = fixture_local_xyz_to_base(fixture_xy, fixture_yaw, bl)
        d_base = [
            fixture_local_xyz_to_base(
                fixture_xy, fixture_yaw,
                np.array([BORE_M16_LOCAL[0], BORE_M16_LOCAL[1], BLOCK_TOP_LOCAL_Z + z]),
            )
            for z in DESCENT_Z_M if z < h
        ]
        lift_tip = np.array([tracked_tip[0], tracked_tip[1], bb[2]])
        for k in range(N_YAW):
            yaw = 2 * np.pi * k / N_YAW
            r_c = Rotation.from_rotvec([0.0, 0.0, yaw]).as_matrix() @ r_hold
            lp = plan_held_keypoint_path(q_pivot, held, "tip", [lift_tip], r_c, cfg)
            tp = (
                plan_held_keypoint_path(
                    lp.q_waypoints[-1], held, "tip", [bb], r_c, cfg,
                    min_keypoint_z=block_top_z + 0.02,
                )
                if lp.safe else None
            )
            dpl = (
                plan_held_keypoint_path(
                    tp.q_waypoints[-1], held, "tip", d_base, r_c, cfg, interaction=True
                )
                if tp is not None and tp.safe else None
            )
            ok = dpl is not None and dpl.safe
            reason = (
                "ok" if ok else
                f"lift:{lp.reason}" if not lp.safe else
                f"transfer:{tp.reason}" if not tp.safe else
                f"descent:{dpl.reason}"
            )
            dist = float(np.linalg.norm(tp.q_waypoints[-1] - q_pivot)) if ok else None
            candidates.append(dict(
                height_mm=round(1000 * h), yaw_deg=round(float(np.degrees(yaw)), 1),
                feasible=ok, reason=reason, joint_dist_rad=dist,
            ))
            if ok and (best is None or dist < best["dist"]):
                best = dict(
                    dist=dist, h=h, yaw=yaw, bl=bl, bb=bb, d_base=d_base,
                    plan=HeldKeypointPlan(
                        True, "ok", lp.q_waypoints + tp.q_waypoints,
                        lp.targets_base + tp.targets_base,
                        max(lp.max_ik_pos_err_m, tp.max_ik_pos_err_m),
                        max(lp.max_ik_rot_err_rad, tp.max_ik_rot_err_rad),
                    ),
                    dplan=dpl,
                )
    if best is not None:
        bottleneck_local, bottleneck_base = best["bl"], best["bb"]
        descent_targets, align_plan, descent_plan = best["d_base"], best["plan"], best["dplan"]
    else:
        bottleneck_local = np.array([BORE_M16_LOCAL[0], BORE_M16_LOCAL[1], BLOCK_TOP_LOCAL_Z + 0.06])
        bottleneck_base = fixture_local_xyz_to_base(fixture_xy, fixture_yaw, bottleneck_local)
        descent_targets = [bottleneck_base]
        align_plan = HeldKeypointPlan(False, "no_feasible_yaw_height_candidate")
        descent_plan = None
    reason_counts: dict[str, int] = {}
    for c in candidates:
        key = c["reason"].split("(")[0]
        reason_counts[key] = reason_counts.get(key, 0) + 1

    align_ok = interaction_ok = False
    align_reason = align_plan.reason
    interaction_reason = "alignment_preflight_failed"
    if pivot_ok and align_plan.safe and descent_plan is not None and descent_plan.safe:
        state["phase"] = "alignment"
        align_res = PlaceResult()
        align_mover = _Mover(env, align_res, cfg, state["step"], None, 1)
        align_mover.q_cur = q_pivot
        align_ok, align_reason = execute_held_keypoint_plan(align_mover, align_plan)
        if align_ok:
            state["phase"] = "interaction"
            interaction_res = align_res
            interaction_mover = align_mover
            interaction_ok, interaction_reason = execute_held_keypoint_plan(
                interaction_mover, descent_plan, interaction=True
            )
        else:
            interaction_res = align_res
    else:
        interaction_res = pivot_res
        if descent_plan is not None:
            interaction_reason = descent_plan.reason

    tip_end = true_tip_base()
    bore_xy = np.asarray(seat.xy)
    tip_xy_err = float(np.linalg.norm(tip_end[:2] - bore_xy))
    target_end = descent_targets[-1]
    tip_3d_err = float(np.linalg.norm(tip_end - target_end))
    max_force = max((r["tcp_force_n"] for r in trace), default=0.0)
    summary = dict(
        seed=args.seed,
        run_utc=stamp,
        safety_stop_mode="enforce",
        grasp=dict(
            status=gres.status,
            jaw_holding_at_lift=bool(gres.jaw_holding_at_lift),
            gripper_at_lift=float(gres.gripper_at_lift),
        ),
        pivot=dict(ok=pivot_ok, reason=pivot_reason, angle_deg=np.degrees(angle)),
        fixture_oracle=dict(xy=fixture_xy.tolist(), yaw=fixture_yaw),
        bottleneck_fixture_local=bottleneck_local.tolist(),
        bottleneck_base=bottleneck_base.tolist(),
        alignment_preflight=dict(
            safe=align_plan.safe,
            reason=align_plan.reason,
            max_ik_pos_err_mm=1000 * align_plan.max_ik_pos_err_m,
        ),
        interaction_preflight=(
            dict(
                safe=descent_plan.safe,
                reason=descent_plan.reason,
                max_ik_pos_err_mm=1000 * descent_plan.max_ik_pos_err_m,
            )
            if descent_plan is not None
            else None
        ),
        tip_in_tool0_m=tip_in_tool.tolist(),
        tip_in_tool0_norm_m=float(np.linalg.norm(tip_in_tool)),
        yaw_search=dict(
            n_candidates=len(candidates),
            n_feasible=sum(c['feasible'] for c in candidates),
            reason_counts=reason_counts,
            chosen=(dict(height_mm=round(1000 * best['h']), yaw_deg=float(np.degrees(best['yaw'])),
                         joint_dist_rad=best['dist']) if best else None),
            candidates=candidates,
        ),
        alignment=dict(ok=align_ok, reason=align_reason),
        interaction=dict(ok=interaction_ok, reason=interaction_reason),
        true_tip_end_base=tip_end.tolist(),
        true_bore_xy=bore_xy.tolist(),
        tip_xy_error_m=tip_xy_err,
        tip_3d_error_to_template_end_m=tip_3d_err,
        max_tcp_force_n=max_force,
        protective_stop=bool(env.protective_stop),
        total_steps=state["step"],
        verdict=(
            "PASS"
            if interaction_ok
            and not env.protective_stop
            and tip_xy_err <= 0.003
            else "FAIL"
        ),
    )
    (out / "trace.json").write_text(
        json.dumps(dict(summary=summary, trace=trace), indent=1)
    )

    def tile(imgs: dict[str, np.ndarray], row: dict) -> np.ndarray:
        ims = [cv2.resize(imgs[k], (480, 270)) for k in ("left", "wrist", "right")]
        body = np.hstack(ims)
        bar = np.full((64, body.shape[1], 3), 20, dtype=np.uint8)
        cv2.putText(
            bar,
            f"seed 0 | {stamp} | step {row['step']} | {row['phase']}",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            bar,
            f"TCP {row['tcp_force_n']:.1f} N | stop {row['protective_stop']} | "
            f"true tip xy ({row['true_tip_base'][0]:.3f}, {row['true_tip_base'][1]:.3f})",
            (10, 51),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 220, 120),
            1,
            cv2.LINE_AA,
        )
        for i, name in enumerate(("left", "wrist", "right")):
            cv2.putText(
                body,
                name,
                (480 * i + 8, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 0),
                1,
                cv2.LINE_AA,
            )
        return np.vstack([bar, body])

    writer = imageio.get_writer(
        out / "mt3_bolt_seed0.mp4",
        fps=15,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=8,
    )
    last: dict[str, np.ndarray] = {}
    for imgs, row in frames:
        frame = tile(imgs, row)
        writer.append_data(frame)
        last[row["phase"]] = frame
    writer.close()
    for i, phase in enumerate(("grasp", "pivot", "alignment", "interaction"), 1):
        if phase in last:
            cv2.imwrite(
                str(out / "keyframes" / f"{i}_{phase}.png"),
                cv2.cvtColor(last[phase], cv2.COLOR_RGB2BGR),
            )
    if last:
        sheet = np.vstack([last[k] for k in ("grasp", "pivot", "alignment", "interaction") if k in last])
        cv2.imwrite(
            str(out / "keyframes_sheet.png"),
            cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR),
        )
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
