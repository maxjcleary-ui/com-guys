"""Offline benchmark for two-stage wrist-camera active-stereo pose refinement.

Runs the official TabletopEnv ('bolt_to_tray') with RC_SAFETY_STOP=enforce,
uses ONLY runtime-observable images + joint proprioception + local weights
(ground truth is strictly evaluation-only), and outputs:
- metrics.json (raw per-seed + summary metrics)
- labelled contact sheets (wrist RGB, predicted masks, occluder overlay, reprojected 3D geometry & failures)
- quantitative charts (Stage 1 vs Stage 2 error, breakdown by pose type, uncertainty calibration, motion safety)
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from policy.wrist_active_stereo import (
    BOLT_PARAMS,
    WASHER_PARAMS,
    ActiveStereoEstimate,
    LocalVisionModels,
    _bolt_sample_points,
    _washer_sample_points,
    mask_iou,
    parse_target_kind,
    refine_from_wrist_views,
    stage1_coarse_target,
)
from policy.wrist_kinematics import (
    TABLE_Z,
    Camera,
    interpolate_joint_trajectory,
    plan_inspection_poses,
    wrist_camera_pose,
)

FORBIDDEN_SEEDS = set(range(9000, 9020))


def parse_seeds(spec: str) -> list[int]:
    seeds: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = map(int, part.split("-", 1))
            seeds.extend(range(lo, hi + 1))
        else:
            seeds.append(int(part))
    overlap = set(seeds) & FORBIDDEN_SEEDS
    if overlap:
        raise ValueError(f"Refusing to run forbidden seeds: {sorted(overlap)}")
    return seeds


def _move_arm_safely(env, q_goal: np.ndarray, *, max_step: float = 0.025, settle_steps: int = 6):
    from rc_engine.schema import JointDelta

    q_cur = env.data.qpos[:6].copy()
    steps = 0
    last_res = None
    for q_wp in interpolate_joint_trajectory(q_cur, q_goal, max_step=max_step):
        dq = np.clip(q_wp - q_cur, -max_step, max_step)
        last_res = env.step(JointDelta(values=tuple(dq.tolist()), gripper=0.0))
        q_cur = last_res.obs.joint_pos.copy()
        steps += 1
        if last_res.done:
            return last_res, steps
    # Fine closed-loop convergence (up to 8 steps) + settle
    for _ in range(8):
        diff = q_goal - q_cur
        if float(np.max(np.abs(diff))) < 0.002:
            break
        dq = np.clip(diff, -max_step, max_step)
        last_res = env.step(JointDelta(values=tuple(dq.tolist()), gripper=0.0))
        q_cur = last_res.obs.joint_pos.copy()
        steps += 1
        if last_res.done:
            return last_res, steps
    for _ in range(settle_steps):
        last_res = env.step(JointDelta(values=tuple([0.0] * 6), gripper=0.0))
        steps += 1
        if last_res.done:
            return last_res, steps
    return last_res, steps


def _render_gt_mask(env, part_name: str, camera_name: str = "wrist") -> np.ndarray:
    """Evaluation-only ground-truth segmentation mask from MuJoCo renderer."""
    body_id = env.model.body(f"part_{part_name}").id
    part_geoms = {g for g in range(env.model.ngeom) if env.model.geom_bodyid[g] == body_id}
    with mujoco.Renderer(env.model, 360, 640) as renderer:
        renderer.enable_segmentation_rendering()
        renderer.update_scene(env.data, camera=camera_name)
        seg = renderer.render()[..., 0]
    return np.isin(seg, list(part_geoms))


def _classify_bolt_pose(axis_gt: np.ndarray) -> str:
    az = abs(float(axis_gt[2]))
    if az > 0.96:
        return "bolt_standing"
    if az > 0.45:
        return "bolt_leaning"
    return "bolt_lying"


def _draw_annotated_wrist(
    rgb: np.ndarray,
    cam: Camera,
    est: ActiveStereoEstimate,
    view: str,
    gt_center_base: np.ndarray,
    gt_axis: np.ndarray | None,
    title: str,
) -> np.ndarray:
    canvas = rgb.copy()
    # 1. Occluder tint (subtle blue-magenta for fixture/gripper boundary)
    if view in est.occlusions:
        occ = est.occlusions[view]
        fix_edge = cv2.dilate(occ.fixture_map.astype(np.uint8), np.ones((3, 3), np.uint8)) - occ.fixture_map.astype(np.uint8)
        canvas[fix_edge > 0] = (0, 220, 255)

    # 2. Predicted mask overlay (translucent green)
    if view in est.selected_masks:
        mk = est.selected_masks[view]
        canvas[mk] = (0.60 * canvas[mk] + 0.40 * np.array([40, 240, 90])).astype(np.uint8)
        cnts, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, cnts, -1, (0, 255, 80), 1)

    # 3. Reprojected 3D fitted geometry (yellow wireframe + cyan axis + magenta grasp point)
    if est.center_base_m is not None and est.axis_base is not None:
        if est.kind == "bolt":
            shank, head = _bolt_sample_points(est.center_base_m, est.axis_base)
            for pts, col in ((shank, (255, 220, 0)), (head, (255, 140, 0))):
                if np.all(cam.depth(pts) > 0.05):
                    uv = np.rint(cam.project(pts) - 0.5).astype(np.int32)
                    hull = cv2.convexHull(uv)
                    cv2.polylines(canvas, [hull], True, col, 2, cv2.LINE_AA)
            if est.tip_point_base_m is not None and est.head_point_base_m is not None:
                p_t = tuple(np.rint(cam.project(est.tip_point_base_m) - 0.5).astype(int))
                p_h = tuple(np.rint(cam.project(est.head_point_base_m) - 0.5).astype(int))
                cv2.arrowedLine(canvas, p_t, p_h, (0, 255, 255), 2, tipLength=0.18)
        else:
            outer, inner = _washer_sample_points(est.center_base_m, est.axis_base)
            for pts in (outer, inner):
                if np.all(cam.depth(pts) > 0.05):
                    uv = np.rint(cam.project(pts) - 0.5).astype(np.int32)
                    cv2.polylines(canvas, [cv2.convexHull(uv)], True, (255, 220, 0), 2, cv2.LINE_AA)

        pc = tuple(np.rint(cam.project(est.center_base_m) - 0.5).astype(int))
        cv2.circle(canvas, pc, 4, (255, 220, 0), -1)
        if est.grasp_point_base_m is not None:
            pg = tuple(np.rint(cam.project(est.grasp_point_base_m) - 0.5).astype(int))
            cv2.drawMarker(canvas, pg, (255, 0, 255), cv2.MARKER_DIAMOND, 9, 2)

    # 4. Evaluation-only GT centre cross (red)
    pgt = tuple(np.rint(cam.project(gt_center_base) - 0.5).astype(int))
    cv2.drawMarker(canvas, pgt, (255, 40, 40), cv2.MARKER_CROSS, 11, 2)

    # 5. Header bar
    bar = np.zeros((28, canvas.shape[1], 3), dtype=np.uint8)
    bar[:] = (22, 24, 30)
    out = np.vstack((bar, canvas))
    img = Image.fromarray(out)
    draw = ImageDraw.Draw(img)
    draw.text((8, 6), title, fill=(240, 245, 250))
    return np.asarray(img)


def _make_contact_sheet(panels: list[np.ndarray], cols: int, out_path: Path, header: str) -> None:
    if not panels:
        return
    h, w = panels[0].shape[:2]
    rows = int(np.ceil(len(panels) / cols))
    sheet = np.full((rows * h + 44, cols * w, 3), 16, dtype=np.uint8)
    for i, panel in enumerate(panels):
        r, c = divmod(i, cols)
        sheet[44 + r * h : 44 + (r + 1) * h, c * w : (c + 1) * w] = panel
    img = Image.fromarray(sheet)
    draw = ImageDraw.Draw(img)
    draw.text((12, 12), header, fill=(255, 255, 255))
    img.save(out_path)


def _generate_charts(records: list[dict], summary: dict, out_dir: Path, label: str) -> None:
    # Chart 1: Stage-1 Coarse vs Stage-2 Wrist-Refined Centre Error + Breakdown by Pose Type
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=140)

    # Panel A: Paired Stage 1 vs Stage 2 centre error (accepted seeds)
    acc = [r for r in records if r["accepted"]]
    s1 = [r["stage1_center_err_mm"] for r in acc if r["stage1_center_err_mm"] is not None]
    s2 = [r["center_err_mm"] for r in acc if r["stage1_center_err_mm"] is not None]
    ax = axes[0]
    if s1:
        ax.scatter(s1, s2, c="#1f77b4", alpha=0.8, edgecolors="k", linewidths=0.4, s=42)
        lim = max(max(s1), max(s2), 15.0) * 1.08
        ax.plot([0, lim], [0, lim], "k--", alpha=0.35, label="y = x (no gain)")
        ax.axhline(5.0, color="#2ca02c", linestyle=":", linewidth=1.4, label="5 mm pose-ready")
        ax.set_xlim(0, lim)
        ax.set_ylim(0, max(max(s2) * 1.25, 12.0))
    ax.set_xlabel("Stage-1 Side Coarse Error (mm)")
    ax.set_ylabel("Stage-2 Wrist Active-Stereo Error (mm)")
    ax.set_title(f"{label}: Stage-1 vs Stage-2 Centre Error")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel B: Centre & Axis error by pose category
    ax = axes[1]
    cats = ["bolt_lying", "bolt_leaning", "bolt_standing", "washer_lying"]
    cat_labels = ["Bolt\nLying", "Bolt\nLeaning", "Bolt\nStanding", "Washer\nLying"]
    data_c = [[r["center_err_mm"] for r in acc if r["pose_category"] == c] for c in cats]
    positions = [i for i, d in enumerate(data_c) if d]
    if positions:
        bp = ax.boxplot([data_c[i] for i in positions], positions=positions, widths=0.55, patch_artist=True)
        colors = ["#4c78a8", "#f58518", "#e45756", "#72b7b2"]
        for patch, i in zip(bp["boxes"], positions):
            patch.set_facecolor(colors[i])
            patch.set_alpha(0.75)
    ax.axhline(5.0, color="#2ca02c", linestyle=":", linewidth=1.4, label="5 mm gate")
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(cat_labels, fontsize=8.5)
    ax.set_ylabel("3D Centre Error (mm)")
    ax.set_title(f"{label}: Centre Error by Pose Type")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Predicted 1-sigma std vs Actual 3D error (uncertainty calibration)
    ax = axes[2]
    pred_std = [r["center_std_mm"] for r in acc if r["center_std_mm"] is not None]
    act_err = [r["center_err_mm"] for r in acc if r["center_std_mm"] is not None]
    occ_flags = [r["any_occluded"] for r in acc if r["center_std_mm"] is not None]
    if pred_std:
        c_pts = ["#d62728" if o else "#1f77b4" for o in occ_flags]
        ax.scatter(pred_std, act_err, c=c_pts, alpha=0.8, edgecolors="k", linewidths=0.4, s=42)
        mx = max(max(pred_std), 8.0) * 1.15
        xs = np.linspace(0, mx, 50)
        ax.plot(xs, xs, "k--", alpha=0.4, label="1σ")
        ax.plot(xs, 2 * xs, "k:", alpha=0.4, label="2σ")
        ax.axhline(5.0, color="#2ca02c", linestyle=":", linewidth=1.2)
    ax.set_xlabel("Predicted 1σ Centre Std (mm)")
    ax.set_ylabel("Actual 3D Centre Error (mm)")
    ax.set_title(f"{label}: Uncertainty Calibration (red=occluded)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / f"charts_{label.lower().replace(' ', '_')}.png", dpi=150)
    plt.close(fig)


def run_benchmark(
    seeds: list[int],
    weights_dir: Path,
    out_dir: Path,
    label: str,
) -> dict:
    os.environ["RC_SAFETY_STOP"] = "enforce"
    from rc_engine.cell import BASE_Z
    from rc_engine.tasks.tabletop import TabletopEnv

    out_dir.mkdir(parents=True, exist_ok=True)
    t_load0 = time.perf_counter()
    models = LocalVisionModels(weights_dir)
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    env = TabletopEnv("bolt_to_tray")
    base_z = np.array([0.0, 0.0, BASE_Z], dtype=float)

    records: list[dict] = []
    success_panels: list[np.ndarray] = []
    failure_panels: list[np.ndarray] = []
    occluded_panels: list[np.ndarray] = []

    for idx, seed in enumerate(seeds):
        obs0 = env.reset(seed)
        instruction = env.episode.instruction
        kind = parse_target_kind(instruction)
        part_name = "bolt" if kind == "bolt" else "washer"

        # Evaluation-only ground truth (NEVER passed to estimator!)
        gt_pos_w, gt_rot = env.part_pose(part_name)
        gt_center_base = gt_pos_w - base_z
        if kind == "bolt":
            bp = env.bolt_points("bolt")
            gt_axis = bp["axis"] / np.linalg.norm(bp["axis"])
            gt_grasp_base = gt_center_base - 0.015 * gt_axis
            pose_cat = _classify_bolt_pose(gt_axis)
        else:
            gt_axis = gt_rot[:, 2] / np.linalg.norm(gt_rot[:, 2])
            gt_grasp_base = gt_center_base.copy()
            pose_cat = "washer_lying"

        # Stage 1: Side-camera conservative coarse target (runtime inputs only!)
        goal_frames = env.episode_goal.frames()
        side_live = {s: Image.fromarray(obs0.images[s]) for s in ("left", "right")}
        side_goal = {s: Image.fromarray(goal_frames[s]) for s in ("left", "right")}

        t0 = time.perf_counter()
        coarse = stage1_coarse_target(models, side_live, side_goal)
        t_s1_ms = (time.perf_counter() - t0) * 1000.0

        stage1_err_mm = (
            float(np.linalg.norm(coarse.xyz_base - gt_center_base) * 1000.0)
            if coarse.xyz_base is not None
            else None
        )

        # Stage 2: Plan safe dual wrist inspection poses
        plan = plan_inspection_poses(coarse.xyz_base) if coarse.status == "ok" else None
        motion_ok = False
        protective_stop = False
        max_force_n = 0.0
        max_mom = 0.0
        max_pow = 0.0
        speed_scaled_steps = 0
        total_motion_steps = 0
        wrist_imgs: dict[str, Image.Image] = {}
        wrist_cams: dict[str, Camera] = {}
        gt_wrist_masks: dict[str, np.ndarray] = {}
        gt_depths: dict[str, float] = {}

        if plan is not None and plan.safe:
            r1, n1 = _move_arm_safely(env, plan.q1)
            total_motion_steps += n1
            if not r1.done:
                wrist_imgs["pose1"] = Image.fromarray(r1.obs.images["wrist"])
                wrist_cams["pose1"] = wrist_camera_pose(r1.obs.joint_pos)
                gt_wrist_masks["pose1"] = _render_gt_mask(env, part_name, "wrist")
                gt_depths["pose1"] = float(wrist_cams["pose1"].depth(gt_center_base))
                r2, n2 = _move_arm_safely(env, plan.q2)
                total_motion_steps += n2
                if not r2.done:
                    wrist_imgs["pose2"] = Image.fromarray(r2.obs.images["wrist"])
                    wrist_cams["pose2"] = wrist_camera_pose(r2.obs.joint_pos)
                    gt_wrist_masks["pose2"] = _render_gt_mask(env, part_name, "wrist")
                    gt_depths["pose2"] = float(wrist_cams["pose2"].depth(gt_center_base))
                    motion_ok = True
                last_r = r2
            else:
                last_r = r1
            peaks = last_r.limits.get("safety_peaks", {})
            max_force_n = float(peaks.get("tcp_force_n", 0.0))
            max_mom = float(peaks.get("momentum_kg_m_s", 0.0))
            max_pow = float(peaks.get("power_w", 0.0))
            sc = last_r.limits.get("speed_scaled", {})
            speed_scaled_steps = int(sc.get("tcp_speed", 0)) + int(sc.get("elbow_speed", 0)) + int(sc.get("joint_clamp", 0))
            protective_stop = bool(last_r.done)

        t2_0 = time.perf_counter()
        if coarse.status != "ok":
            est = ActiveStereoEstimate(status="abstain_coarse_missing", kind=kind)
        elif plan is None or not plan.safe or not motion_ok:
            est = ActiveStereoEstimate(status="abstain_motion_unsafe", kind=kind)
        else:
            est = refine_from_wrist_views(models, wrist_imgs, wrist_cams, coarse, kind)
        t_s2_ms = (time.perf_counter() - t2_0) * 1000.0

        # Evaluation metrics (evaluation-only!)
        center_err_mm = (
            float(np.linalg.norm(est.center_base_m - gt_center_base) * 1000.0)
            if est.center_base_m is not None
            else None
        )
        grasp_err_mm = (
            float(np.linalg.norm(est.grasp_point_base_m - gt_grasp_base) * 1000.0)
            if est.grasp_point_base_m is not None
            else None
        )
        if est.axis_base is not None:
            dot_raw = float(np.clip(np.dot(est.axis_base, gt_axis), -1.0, 1.0))
            axis_err_signed_deg = float(np.rad2deg(np.arccos(dot_raw)))
            axis_err_unsigned_deg = float(np.rad2deg(np.arccos(abs(dot_raw))))
        else:
            axis_err_signed_deg = None
            axis_err_unsigned_deg = None

        depth_err_mm = None
        if est.depth_m is not None and gt_depths:
            depth_err_mm = float(
                0.5 * (abs(est.depth_m["pose1"] - gt_depths["pose1"]) + abs(est.depth_m["pose2"] - gt_depths["pose2"])) * 1000.0
            )

        mask_ious = {
            v: mask_iou(est.selected_masks[v], gt_wrist_masks[v])
            for v in ("pose1", "pose2")
            if v in est.selected_masks and v in gt_wrist_masks
        }
        any_occluded = any(occ.is_occluded for occ in est.occlusions.values())
        occluders = sorted({o for occ in est.occlusions.values() for o in occ.occluders})

        # Pose-ready criterion: accepted AND centre <= 5 mm AND (axis <= 10 deg for bolts)
        pose_ready_5mm = bool(
            est.accepted
            and center_err_mm is not None
            and center_err_mm <= 5.0
            and (kind != "bolt" or (axis_err_unsigned_deg is not None and axis_err_unsigned_deg <= 10.0))
        )
        pose_ready_5mm_signed = bool(
            pose_ready_5mm and (kind != "bolt" or (axis_err_signed_deg is not None and axis_err_signed_deg <= 10.0))
        )
        pose_ready_10mm = bool(
            est.accepted
            and center_err_mm is not None
            and center_err_mm <= 10.0
            and (kind != "bolt" or (axis_err_unsigned_deg is not None and axis_err_unsigned_deg <= 10.0))
        )

        rec = dict(
            seed=seed,
            kind=kind,
            pose_category=pose_cat,
            instruction=instruction,
            stage1_status=coarse.status,
            stage1_center_err_mm=stage1_err_mm,
            stage1_ray_gap_mm=None if coarse.ray_gap_m is None else coarse.ray_gap_m * 1000.0,
            plan_safe=False if plan is None else plan.safe,
            plan_reason="no_coarse" if plan is None else plan.reason,
            baseline_m=0.0 if plan is None else plan.baseline_m,
            convergence_deg=0.0 if plan is None else plan.convergence_deg,
            min_gripper_clearance_m=0.0 if plan is None else plan.min_gripper_clearance_m,
            motion_ok=motion_ok,
            motion_steps=total_motion_steps,
            protective_stop=protective_stop,
            safety_peak_force_n=max_force_n,
            safety_peak_momentum=max_mom,
            safety_peak_power_w=max_pow,
            speed_scaled_steps=speed_scaled_steps,
            status=est.status,
            accepted=est.accepted,
            pose_ready_5mm=pose_ready_5mm,
            pose_ready_5mm_signed=pose_ready_5mm_signed,
            pose_ready_10mm=pose_ready_10mm,
            center_err_mm=center_err_mm,
            grasp_err_mm=grasp_err_mm,
            depth_err_mm=depth_err_mm,
            axis_err_unsigned_deg=axis_err_unsigned_deg,
            axis_err_signed_deg=axis_err_signed_deg,
            center_std_mm=None if est.center_std_m is None else est.center_std_m * 1000.0,
            axis_std_deg=est.axis_std_deg,
            visibility_iou=est.visibility_iou,
            reprojection_rmse_px=est.reprojection_rmse_px,
            ray_angle_deg=est.ray_angle_deg,
            plane_angle_deg=est.plane_angle_deg,
            any_occluded=any_occluded,
            occluders=occluders,
            wrist_mask_iou_pose1=mask_ious.get("pose1"),
            wrist_mask_iou_pose2=mask_ious.get("pose2"),
            stage1_latency_ms=t_s1_ms,
            stage2_latency_ms=t_s2_ms,
            est_center_base_m=None if est.center_base_m is None else est.center_base_m.tolist(),
            est_axis_base=None if est.axis_base is None else est.axis_base.tolist(),
            est_grasp_base_m=None if est.grasp_point_base_m is None else est.grasp_point_base_m.tolist(),
            gt_center_base_m=gt_center_base.tolist(),
            gt_axis_base=gt_axis.tolist(),
        )
        records.append(rec)

        # Build labelled visual pair panel (pose1 | pose2) if wrist images were captured
        if "pose1" in wrist_imgs and "pose2" in wrist_imgs:
            c_str = f"{center_err_mm:.1f}mm" if center_err_mm is not None else "N/A"
            a_str = f"{axis_err_unsigned_deg:.1f}d(s:{axis_err_signed_deg:.1f}d)" if (kind == "bolt" and axis_err_unsigned_deg is not None) else "-"
            occ_str = f"occ:{','.join(occluders)}" if occluders else "clear"
            tag = "PASS" if pose_ready_5mm else ("ABSTAIN" if not est.accepted else "FAIL")
            p1 = _draw_annotated_wrist(
                np.asarray(wrist_imgs["pose1"]), wrist_cams["pose1"], est, "pose1",
                gt_center_base, gt_axis,
                f"s{seed} {pose_cat} P1 | {tag} ({est.status}) c={c_str} a={a_str}",
            )
            p2 = _draw_annotated_wrist(
                np.asarray(wrist_imgs["pose2"]), wrist_cams["pose2"], est, "pose2",
                gt_center_base, gt_axis,
                f"s{seed} P2 | s1={stage1_err_mm:.1f}mm vIoU={est.visibility_iou or 0:.2f} {occ_str} F={max_force_n:.1f}N",
            )
            pair_panel = np.hstack((p1, p2))
            if not pose_ready_5mm:
                failure_panels.append(pair_panel)
            elif any_occluded and len(occluded_panels) < 8:
                occluded_panels.append(pair_panel)
            elif len(success_panels) < 12:
                success_panels.append(pair_panel)

        if (idx + 1) % 10 == 0 or idx + 1 == len(seeds):
            pr = sum(r["pose_ready_5mm"] for r in records)
            acc_n = sum(r["accepted"] for r in records)
            print(f"[{label}] {idx+1}/{len(seeds)} | accepted={acc_n} | pose_ready(<=5mm,<=10deg)={pr}/{idx+1}", flush=True)

    # Aggregate summary
    acc = [r for r in records if r["accepted"]]
    bolts_acc = [r for r in acc if r["kind"] == "bolt"]
    washers_acc = [r for r in acc if r["kind"] == "washer"]

    def _med(vals):
        v = [x for x in vals if x is not None]
        return float(np.median(v)) if v else None

    def _p95(vals):
        v = [x for x in vals if x is not None]
        return float(np.percentile(v, 95)) if v else None

    summary = dict(
        label=label,
        n_seeds=len(records),
        seed_range=[min(seeds), max(seeds)],
        model_load_ms=load_ms,
        status_counts=dict(Counter(r["status"] for r in records)),
        accepted_count=len(acc),
        abstained_count=len(records) - len(acc),
        pose_ready_5mm_count=sum(r["pose_ready_5mm"] for r in records),
        pose_ready_5mm_signed_count=sum(r["pose_ready_5mm_signed"] for r in records),
        pose_ready_10mm_count=sum(r["pose_ready_10mm"] for r in records),
        pose_ready_5mm_among_accepted=sum(r["pose_ready_5mm"] for r in acc),
        stage1_median_err_mm=_med([r["stage1_center_err_mm"] for r in records]),
        stage1_p95_err_mm=_p95([r["stage1_center_err_mm"] for r in records]),
        stage2_median_center_err_mm=_med([r["center_err_mm"] for r in acc]),
        stage2_p95_center_err_mm=_p95([r["center_err_mm"] for r in acc]),
        stage2_median_depth_err_mm=_med([r["depth_err_mm"] for r in acc]),
        stage2_median_grasp_err_mm=_med([r["grasp_err_mm"] for r in acc]),
        bolt_median_axis_unsigned_deg=_med([r["axis_err_unsigned_deg"] for r in bolts_acc]),
        bolt_median_axis_signed_deg=_med([r["axis_err_signed_deg"] for r in bolts_acc]),
        bolt_pose_ready_5mm=f"{sum(r['pose_ready_5mm'] for r in records if r['kind']=='bolt')}/{sum(r['kind']=='bolt' for r in records)}",
        washer_pose_ready_5mm=f"{sum(r['pose_ready_5mm'] for r in records if r['kind']=='washer')}/{sum(r['kind']=='washer' for r in records)}",
        by_category={
            cat: dict(
                n=sum(r["pose_category"] == cat for r in records),
                accepted=sum(r["pose_category"] == cat and r["accepted"] for r in records),
                pose_ready_5mm=sum(r["pose_category"] == cat and r["pose_ready_5mm"] for r in records),
                median_center_err_mm=_med([r["center_err_mm"] for r in acc if r["pose_category"] == cat]),
                median_axis_deg=_med([r["axis_err_unsigned_deg"] for r in acc if r["pose_category"] == cat]),
            )
            for cat in ("bolt_lying", "bolt_leaning", "bolt_standing", "washer_lying")
        },
        occluded_seeds=sum(r["any_occluded"] for r in records),
        occluded_pose_ready_5mm=sum(r["any_occluded"] and r["pose_ready_5mm"] for r in records),
        safety=dict(
            protective_stops=sum(r["protective_stop"] for r in records),
            max_tcp_force_n=max((r["safety_peak_force_n"] for r in records), default=0.0),
            max_momentum_kg_m_s=max((r["safety_peak_momentum"] for r in records), default=0.0),
            max_power_w=max((r["safety_peak_power_w"] for r in records), default=0.0),
            total_speed_scaled_steps=sum(r["speed_scaled_steps"] for r in records),
        ),
        latency_ms=dict(
            stage1_p50=_med([r["stage1_latency_ms"] for r in records]),
            stage2_p50=_med([r["stage2_latency_ms"] for r in records]),
        ),
    )

    # Save JSON, contact sheets, and charts
    tag = label.lower().replace(" ", "_")
    (out_dir / f"metrics_{tag}.json").write_text(json.dumps(dict(summary=summary, records=records), indent=2) + "\n")
    _make_contact_sheet(
        success_panels[:10], cols=2, out_path=out_dir / f"contact_sheet_successes_{tag}.png",
        header=f"{label} — Accepted Pose-Ready Successes (green=pred mask, yellow=reproj 3D, cyan=axis, magenta=grasp, red+=GT)",
    )
    _make_contact_sheet(
        occluded_panels[:8], cols=2, out_path=out_dir / f"contact_sheet_occluded_{tag}.png",
        header=f"{label} — Explicitly Occluded Cases (cyan edge=fixture occluder, visibility-aware fit)",
    )
    _make_contact_sheet(
        failure_panels[:16], cols=2, out_path=out_dir / f"contact_sheet_failures_{tag}.png",
        header=f"{label} — All Failures & Abstentions ({len(failure_panels)} total; showing up to 16)",
    )
    _generate_charts(records, summary, out_dir, label)

    print("\n=== SUMMARY:", label, "===")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", required=True, help="Seed range, e.g. 100-149")
    parser.add_argument("--weights", required=True, type=Path, help="Local weights dir")
    parser.add_argument("--output", required=True, type=Path, help="Output directory")
    parser.add_argument("--label", default="dev_100_149")
    args = parser.parse_args()
    run_benchmark(parse_seeds(args.seeds), args.weights, args.output, args.label)
