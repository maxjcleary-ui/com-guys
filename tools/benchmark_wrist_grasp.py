"""Offline end-to-end grasp benchmark: frozen Method A v3 pose -> safe grasp execution.

Runs TabletopEnv ('bolt_to_tray') with RC_SAFETY_STOP=enforce, ZERO simulator truth at runtime,
and evaluates per-seed grasp success (held at lift height after hold period), slips, missed/knocked
parts, protective stops, max TCP force, total steps used out of 1,200 budget, and latency.

Produces:
- grasp_metrics_<label>.json
- contact_sheet_grasp_successes_<label>.png (wrist & side frames at close & lift)
- contact_sheet_grasp_failures_<label>.png  (wrist & side frames at close & lift)
- chart_grasp_<label>.png
- 3 recorded episode GIFs (lying bolt, leaning occluded bolt, washer)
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
import numpy as np
from PIL import Image, ImageDraw

from policy.wrist_active_stereo import (
    ActiveStereoEstimate,
    LocalVisionModels,
    parse_target_kind,
    refine_from_wrist_views,
    stage1_coarse_target,
)
from policy.wrist_grasp_executor import (
    GraspConfig,
    GraspExecutionResult,
    execute_safe_grasp,
)
from policy.wrist_kinematics import (
    TABLE_Z,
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


def _classify_bolt_pose(axis_gt: np.ndarray) -> str:
    az = abs(float(axis_gt[2]))
    if az > 0.96:
        return "bolt_standing"
    if az > 0.45:
        return "bolt_leaning"
    return "bolt_lying"


def _move_inspection(env, q_goal: np.ndarray, *, max_step: float = 0.025, record_frames=None, record_stride: int = 3):
    from rc_engine.env import JointDelta

    q_cur = env.data.qpos[:6].copy()
    waypoints = interpolate_joint_trajectory(q_cur, q_goal, max_step=max_step)
    steps = 0
    last_res = None
    for wp in waypoints:
        dq = np.clip(wp - q_cur, -max_step, max_step)
        last_res = env.step(JointDelta(values=tuple(dq.tolist()), gripper=0.70))
        q_cur = last_res.obs.joint_pos.copy()
        steps += 1
        if record_frames is not None and (steps % record_stride == 0):
            record_frames.append({k: v.copy() for k, v in last_res.obs.images.items()})
        if last_res.done:
            return last_res, steps
    for _ in range(6):
        diff = q_goal - q_cur
        if float(np.max(np.abs(diff))) < 0.002:
            break
        dq = np.clip(diff, -max_step, max_step)
        last_res = env.step(JointDelta(values=tuple(dq.tolist()), gripper=0.70))
        q_cur = last_res.obs.joint_pos.copy()
        steps += 1
        if last_res.done:
            return last_res, steps
    for _ in range(3):
        last_res = env.step(JointDelta(values=(0.0,) * 6, gripper=0.70))
        steps += 1
        if last_res.done:
            return last_res, steps
    return last_res, steps


def _draw_panel(img: np.ndarray, label: str, border_color: tuple[int, int, int]) -> np.ndarray:
    h, w = img.shape[:2]
    out = cv2.resize(img, (320, 180), interpolation=cv2.INTER_AREA)
    cv2.rectangle(out, (0, 0), (319, 179), border_color, 2)
    bar = np.full((22, 320, 3), (24, 28, 34), dtype=np.uint8)
    pil = Image.fromarray(bar)
    ImageDraw.Draw(pil).text((6, 4), label[:48], fill=(240, 244, 248))
    return np.vstack((np.asarray(pil), out))


def _save_keyframe_strip(
    title: str,
    cw: np.ndarray,
    cs: np.ndarray,
    lw: np.ndarray,
    ls: np.ndarray,
    border_rgb: tuple[int, int, int],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 320, 180
    hdr = 22
    canvas = Image.new("RGB", (w * 4, h + hdr), (18, 22, 28))
    draw = ImageDraw.Draw(canvas)
    for col, (arr, sub) in enumerate(
        (
            (cw, f"{title} | Close (wrist)"),
            (cs, "Close (left side)"),
            (lw, "Lift+Hold (wrist)"),
            (ls, "Lift+Hold (left side)"),
        )
    ):
        im = Image.fromarray(arr).resize((w, h), Image.Resampling.BILINEAR)
        canvas.paste(im, (col * w, hdr))
        draw.rectangle([col * w, hdr, (col + 1) * w - 1, hdr + h - 1], outline=border_rgb, width=2)
        draw.text((col * w + 6, 4), sub[:46], fill=(235, 240, 245))
    canvas.save(out_path)


def _save_grasp_contact_sheet(rows: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int]]], path: Path, header: str):
    if not rows:
        return
    # Each row: 4 panels (Close Wrist, Close Side, Lift Wrist, Lift Side)
    row_imgs = []
    for title, cw, cs, lw, ls, col in rows[:14]:
        p1 = _draw_panel(cw, f"{title} | Close (wrist)", col)
        p2 = _draw_panel(cs, "Close (left side)", col)
        p3 = _draw_panel(lw, "Lift+Hold (wrist)", col)
        p4 = _draw_panel(ls, "Lift+Hold (left side)", col)
        row_imgs.append(np.hstack((p1, p2, p3, p4)))
    body = np.vstack(row_imgs)
    hdr = np.full((34, body.shape[1], 3), (18, 22, 28), dtype=np.uint8)
    pil = Image.fromarray(hdr)
    ImageDraw.Draw(pil).text((10, 9), header, fill=(255, 255, 255))
    sheet = np.vstack((np.asarray(pil), body))
    Image.fromarray(sheet).save(path)


def _save_episode_gif(frames: list[dict[str, np.ndarray]], path: Path, title: str, fps: int = 12):
    if not frames:
        return
    pil_frames = []
    for i, fr in enumerate(frames):
        w_img = cv2.resize(fr["wrist"], (320, 180), interpolation=cv2.INTER_AREA)
        s_img = cv2.resize(fr["left"], (320, 180), interpolation=cv2.INTER_AREA)
        combo = np.hstack((w_img, s_img))
        hdr = np.full((24, combo.shape[1], 3), (20, 24, 30), dtype=np.uint8)
        pil_h = Image.fromarray(hdr)
        ImageDraw.Draw(pil_h).text((8, 5), f"{title} | frame {i+1}/{len(frames)} (left: wrist, right: side)", fill=(245, 245, 245))
        full = np.vstack((np.asarray(pil_h), combo))
        pil_frames.append(Image.fromarray(full))
    # Pause slightly on final frame
    pil_frames.extend([pil_frames[-1]] * 8)
    pil_frames[0].save(
        path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=int(1000 / fps),
        loop=0,
        optimize=True,
    )


def _save_grasp_charts(records: list[dict], out_path: Path, label: str):
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.8), dpi=150)

    # Panel 1: Grasp outcome by pose category
    cats = ["bolt_lying", "bolt_leaning", "bolt_standing", "washer_lying"]
    cat_labels = ["Bolt\nLying", "Bolt\nLeaning\n(occluded)", "Bolt\nStanding", "Washer\nLying"]
    outcomes = ["success", "slipped", "knocked", "missed", "abstained", "retreat_or_stop"]
    colors = {
        "success": "#2e9e5b",
        "slipped": "#e6a23c",
        "knocked": "#e06c4e",
        "missed": "#d9534f",
        "abstained": "#7a869a",
        "retreat_or_stop": "#8e44ad",
    }
    bottom = np.zeros(len(cats))
    for oc in outcomes:
        vals = [sum(1 for r in records if r["pose_category"] == c and r["outcome"] == oc) for c in cats]
        if sum(vals) > 0:
            axes[0].bar(range(len(cats)), vals, bottom=bottom, label=oc, color=colors[oc], edgecolor="black", linewidth=0.6)
            bottom += np.array(vals)
    axes[0].set_xticks(range(len(cats)))
    axes[0].set_xticklabels(cat_labels, fontsize=8.5)
    axes[0].set_ylabel("Seeds")
    axes[0].set_title(f"{label}: Grasp Outcome by Pose Type")
    axes[0].legend(fontsize=7.8, loc="upper left")
    axes[0].grid(axis="y", alpha=0.3)

    # Panel 2: Steps used out of 1,200 budget
    steps_ok = [r["total_steps"] for r in records if r["grasp_success"]]
    steps_fail = [r["total_steps"] for r in records if not r["grasp_success"]]
    axes[1].hist(
        [steps_ok, steps_fail],
        bins=12,
        stacked=True,
        color=["#2e9e5b", "#d9534f"],
        label=["grasp success", "non-success / abstain"],
        edgecolor="black",
        linewidth=0.6,
    )
    axes[1].axvline(1200, color="red", linestyle="--", linewidth=1.3, label="1,200 step cap")
    axes[1].set_xlabel("Total Episode Steps (Inspection + Grasp + Hold)")
    axes[1].set_ylabel("Count")
    axes[1].set_title(f"{label}: Step Budget Usage")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    # Panel 3: Max TCP force per seed by outcome
    forces_ok = [r["max_tcp_force_n"] for r in records if r["grasp_success"]]
    forces_fail = [r["max_tcp_force_n"] for r in records if not r["grasp_success"]]
    data_box = [v for v in (forces_ok, forces_fail) if v]
    lbl_box = [l for l, v in (("Success", forces_ok), ("Non-Success", forces_fail)) if v]
    if data_box:
        axes[2].boxplot(data_box, tick_labels=lbl_box, patch_artist=True)
    axes[2].set_ylabel("Max TCP Force (N)")
    axes[2].set_title(f"{label}: Max TCP Force (RC_SAFETY_STOP=enforce)")
    axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run_grasp_benchmark(
    seeds: list[int],
    weights_dir: Path,
    output_dir: Path,
    label: str,
    cfg: GraspConfig = GraspConfig(),
    *,
    video_mode: str = "none",
    video_seeds: set[int] | None = None,
    save_keyframes: bool = True,
) -> dict:
    os.environ["RC_SAFETY_STOP"] = "enforce"
    os.environ["RC_ENABLE_WRIST_GRASP"] = "1"
    from rc_engine.cell import BASE_Z
    from rc_engine.tasks.tabletop import TabletopEnv

    output_dir.mkdir(parents=True, exist_ok=True)
    t_load0 = time.perf_counter()
    models = LocalVisionModels(weights_dir)
    model_load_ms = (time.perf_counter() - t_load0) * 1000.0

    env = TabletopEnv("bolt_to_tray")
    records: list[dict] = []
    success_rows = []
    failure_rows = []
    recorded_categories: set[str] = set()
    target_gif_categories = {"bolt_lying", "bolt_leaning", "washer_lying"}
    explicit_video_seeds = set(video_seeds or ())

    for idx, seed in enumerate(seeds, start=1):
        t_ep0 = time.perf_counter()
        obs0 = env.reset(seed=seed)
        instruction = env.episode.instruction
        kind = parse_target_kind(instruction)
        part_name = "bolt" if kind == "bolt" else "washer"
        body_id = env.model.body(f"part_{part_name}").id

        # Evaluation-only initial truth (NEVER passed to perception or grasp planner!)
        init_part_pos_base = env.data.xpos[body_id].copy() - np.array([0.0, 0.0, BASE_Z])
        init_part_rot = env.data.xmat[body_id].reshape(3, 3).copy()
        gt_axis = init_part_rot[:, 0] / max(float(np.linalg.norm(init_part_rot[:, 0])), 1e-9) if kind == "bolt" else np.array([0.0, 0.0, 1.0])
        pose_category = _classify_bolt_pose(gt_axis) if kind == "bolt" else "washer_lying"

        want_gif = (
            (seed in explicit_video_seeds)
            or (video_mode == "all")
            or (
                video_mode == "representative"
                and pose_category in target_gif_categories
                and pose_category not in recorded_categories
            )
        )
        rec_frames: list[dict[str, np.ndarray]] | None = [] if want_gif else None
        if rec_frames is not None:
            rec_frames.append({k: v.copy() for k, v in obs0.images.items()})

        # --- Stage 1: nominal side-camera coarse target ---
        t_pose0 = time.perf_counter()
        goal_frames = env.episode_goal.frames()
        side_live = {v: Image.fromarray(obs0.images[v]) for v in ("left", "right")}
        side_goal = {v: Image.fromarray(goal_frames[v]) for v in ("left", "right")}
        coarse = stage1_coarse_target(models, side_live, side_goal)

        # --- Stage 2: wrist active-stereo inspection ---
        plan_insp = plan_inspection_poses(coarse.xyz_base, q_start=obs0.joint_pos) if coarse.status == "ok" else None
        insp_steps = 0
        insp_ok = False
        insp_stop = False
        wrist_imgs, wrist_cams = {}, {}
        q_after_insp = obs0.joint_pos.copy()
        insp_force_n = 0.0
        insp_mom = 0.0
        insp_pow = 0.0
        insp_sc = 0
        last_obs_imgs = obs0.images

        if plan_insp is not None and plan_insp.safe:
            r1, n1 = _move_inspection(env, plan_insp.q1, record_frames=rec_frames, record_stride=4)
            insp_steps += n1
            q_after_insp = r1.obs.joint_pos.copy()
            last_obs_imgs = r1.obs.images
            if not r1.done:
                wrist_imgs["pose1"] = Image.fromarray(r1.obs.images["wrist"])
                wrist_cams["pose1"] = wrist_camera_pose(r1.obs.joint_pos)
                r2, n2 = _move_inspection(env, plan_insp.q2, record_frames=rec_frames, record_stride=4)
                insp_steps += n2
                q_after_insp = r2.obs.joint_pos.copy()
                last_obs_imgs = r2.obs.images
                if not r2.done:
                    wrist_imgs["pose2"] = Image.fromarray(r2.obs.images["wrist"])
                    wrist_cams["pose2"] = wrist_camera_pose(r2.obs.joint_pos)
                    insp_ok = True
                last_r = r2
            else:
                last_r = r1
            peaks = last_r.limits.get("safety_peaks", {})
            insp_force_n = float(peaks.get("tcp_force_n", 0.0))
            insp_mom = float(peaks.get("momentum_kg_m_s", 0.0))
            insp_pow = float(peaks.get("power_w", 0.0))
            sc = last_r.limits.get("speed_scaled", {})
            insp_sc = int(sc.get("tcp_speed", 0)) + int(sc.get("elbow_speed", 0)) + int(sc.get("joint_clamp", 0))
            insp_stop = bool(last_r.done)

        if coarse.status != "ok":
            est = ActiveStereoEstimate(status="abstain_coarse_missing", kind=kind)
        elif plan_insp is None or not plan_insp.safe or not insp_ok:
            est = ActiveStereoEstimate(status="abstain_motion_unsafe", kind=kind)
        else:
            est = refine_from_wrist_views(models, wrist_imgs, wrist_cams, coarse, kind)
        pose_latency_ms = (time.perf_counter() - t_pose0) * 1000.0

        # --- Stage 3: safe grasp execution ---
        t_grasp0 = time.perf_counter()
        if insp_stop:
            gres = GraspExecutionResult(status="protective_stop", protective_stop=True)
        else:
            gres = execute_safe_grasp(
                env,
                est,
                q_after_insp,
                steps_already_used=insp_steps,
                cfg=cfg,
                record_frames=rec_frames,
                record_stride=2,
            )
        grasp_latency_ms = (time.perf_counter() - t_grasp0) * 1000.0

        # --- Evaluation-only post-hold outcome classification ---
        final_part_pos_base = env.data.xpos[body_id].copy() - np.array([0.0, 0.0, BASE_Z])
        final_part_rot = env.data.xmat[body_id].reshape(3, 3).copy()
        lift_dz_m = float(final_part_pos_base[2] - init_part_pos_base[2])
        final_height_above_table_m = float(final_part_pos_base[2] - TABLE_Z)
        horiz_disp_m = float(np.linalg.norm(final_part_pos_base[:2] - init_part_pos_base[:2]))
        rot_cos = np.clip(0.5 * (float(np.trace(final_part_rot @ init_part_rot.T)) - 1.0), -1.0, 1.0)
        rot_disp_deg = float(np.rad2deg(np.arccos(rot_cos)))

        protective_stop = bool(insp_stop or gres.protective_stop)
        max_tcp_force_n = max(insp_force_n, gres.max_tcp_force_n)
        max_mom = max(insp_mom, gres.max_momentum_kg_m_s)
        max_pow = max(insp_pow, gres.max_power_w)
        total_steps = insp_steps + gres.steps_used

        # Grasp success: completed lift+hold AND part is physically held >= 80 mm above initial height & table
        grasp_success = bool(
            gres.status == "completed"
            and lift_dz_m >= 0.080
            and final_height_above_table_m >= 0.085
        )
        slipped = False
        knocked = False
        missed = False
        if grasp_success:
            outcome = "success"
        elif protective_stop or gres.retreated or gres.status == "retreat_contact_guard":
            outcome = "retreat_or_stop"
        elif gres.status.startswith("abstain"):
            outcome = "abstained"
        elif gres.jaw_holding_at_close and not gres.jaw_holding_at_lift:
            slipped = True
            outcome = "slipped"
        elif horiz_disp_m > 0.015 or rot_disp_deg > 25.0:
            knocked = True
            outcome = "knocked"
        else:
            missed = True
            outcome = "missed"

        video_encode_ms = 0.0
        gif_rel_path: str | None = None
        if want_gif and rec_frames:
            t_vid0 = time.perf_counter()
            recorded_categories.add(pose_category)
            gif_path = output_dir / f"episode_{label}_s{seed}_{pose_category}_{outcome}.gif"
            _save_episode_gif(rec_frames, gif_path, f"s{seed} {pose_category} ({outcome})")
            video_encode_ms = (time.perf_counter() - t_vid0) * 1000.0
            gif_rel_path = gif_path.name

        cw = gres.frames_at_close.get("wrist", last_obs_imgs["wrist"])
        cs = gres.frames_at_close.get("left", last_obs_imgs["left"])
        lw = gres.frames_at_lift.get("wrist", last_obs_imgs["wrist"])
        ls = gres.frames_at_lift.get("left", last_obs_imgs["left"])
        title = f"s{seed} {pose_category} {outcome} dz={lift_dz_m*1000:.0f}mm F={max_tcp_force_n:.1f}N"
        border_rgb = (46, 180, 95) if grasp_success else (220, 70, 70)
        if grasp_success:
            success_rows.append((title, cw, cs, lw, ls, border_rgb))
        else:
            failure_rows.append((title, cw, cs, lw, ls, border_rgb))

        keyframe_save_ms = 0.0
        keyframe_rel_path: str | None = None
        if save_keyframes:
            t_kf0 = time.perf_counter()
            kf_path = output_dir / "keyframes" / f"s{seed}_{pose_category}_{outcome}.png"
            _save_keyframe_strip(title, cw, cs, lw, ls, border_rgb, kf_path)
            keyframe_save_ms = (time.perf_counter() - t_kf0) * 1000.0
            keyframe_rel_path = f"keyframes/{kf_path.name}"

        failure_trace_rel_path: str | None = None
        if not grasp_success:
            fail_dir = output_dir / "failures"
            fail_dir.mkdir(parents=True, exist_ok=True)
            fail_path = fail_dir / f"s{seed}_{pose_category}_{outcome}_trace.json"
            fail_payload = dict(
                seed=seed,
                instruction=instruction,
                kind=kind,
                pose_category=pose_category,
                outcome=outcome,
                pose_status=est.status,
                pose_center_base_m=est.center_base_m.tolist() if est.center_base_m is not None else None,
                pose_axis_base=est.axis_base.tolist() if est.axis_base is not None else None,
                pose_grasp_point_base_m=est.grasp_point_base_m.tolist() if est.grasp_point_base_m is not None else None,
                pose_center_std_m=est.center_std_m,
                pose_axis_std_deg=est.axis_std_deg,
                pose_visibility_iou=est.visibility_iou,
                pose_diagnostics=est.diagnostics,
                grasp_status=gres.status,
                grasp_plan_status=gres.plan.status if gres.plan is not None else None,
                grasp_plan_reason=gres.plan.reason if gres.plan is not None else None,
                grasp_diagnostics=gres.diagnostics,
                reached=dict(
                    pregrasp=gres.reached_pregrasp,
                    approach=gres.reached_approach,
                    grasp=gres.reached_grasp,
                    close=gres.reached_close,
                    lift=gres.reached_lift,
                    retreated=gres.retreated,
                ),
                eval_truth=dict(
                    init_part_pos_base=init_part_pos_base.tolist(),
                    final_part_pos_base=final_part_pos_base.tolist(),
                    gt_axis=gt_axis.tolist(),
                    lift_dz_mm=lift_dz_m * 1000.0,
                    final_height_mm=final_height_above_table_m * 1000.0,
                    horiz_disp_mm=horiz_disp_m * 1000.0,
                    rot_disp_deg=rot_disp_deg,
                ),
                keyframe_path=keyframe_rel_path,
                video_path=gif_rel_path,
            )
            fail_path.write_text(json.dumps(fail_payload, indent=2, default=str))
            failure_trace_rel_path = f"failures/{fail_path.name}"

        episode_wall_ms = (time.perf_counter() - t_ep0) * 1000.0

        records.append(
            dict(
                seed=seed,
                kind=kind,
                pose_category=pose_category,
                pose_status=est.status,
                grasp_status=gres.status,
                outcome=outcome,
                grasp_success=grasp_success,
                slipped=slipped,
                knocked=knocked,
                missed=missed,
                abstained=outcome == "abstained",
                retreated=gres.retreated,
                protective_stop=protective_stop,
                lift_dz_mm=lift_dz_m * 1000.0,
                final_height_mm=final_height_above_table_m * 1000.0,
                horiz_disp_mm=horiz_disp_m * 1000.0,
                gripper_at_close=gres.gripper_at_close,
                gripper_at_lift=gres.gripper_at_lift,
                max_tcp_force_n=max_tcp_force_n,
                max_momentum_kg_m_s=max_mom,
                max_power_w=max_pow,
                speed_scaled_steps=insp_sc + gres.speed_scaled_steps,
                inspection_steps=insp_steps,
                grasp_steps=gres.steps_used,
                total_steps=total_steps,
                step_budget=cfg.step_budget,
                pose_latency_ms=pose_latency_ms,
                grasp_latency_ms=grasp_latency_ms,
                total_latency_ms=pose_latency_ms + grasp_latency_ms,
                video_encode_ms=video_encode_ms,
                keyframe_save_ms=keyframe_save_ms,
                episode_wall_ms=episode_wall_ms,
                keyframe_path=keyframe_rel_path,
                video_path=gif_rel_path,
                failure_trace_path=failure_trace_rel_path,
            )
        )

        if idx % 10 == 0 or idx == len(seeds):
            n_ok = sum(1 for r in records if r["grasp_success"])
            n_ps = sum(1 for r in records if r["protective_stop"])
            print(
                f"[{label}] {idx}/{len(seeds)} | grasp_success={n_ok}/{idx} | "
                f"protective_stops={n_ps} | max_F={max(r['max_tcp_force_n'] for r in records):.1f}N",
                flush=True,
            )

    summary = dict(
        label=label,
        n_seeds=len(records),
        seed_range=[min(seeds), max(seeds)],
        model_load_ms=model_load_ms,
        outcome_counts=dict(Counter(r["outcome"] for r in records)),
        grasp_success_count=sum(1 for r in records if r["grasp_success"]),
        slipped_count=sum(1 for r in records if r["slipped"]),
        knocked_count=sum(1 for r in records if r["knocked"]),
        missed_count=sum(1 for r in records if r["missed"]),
        abstained_count=sum(1 for r in records if r["abstained"]),
        retreated_count=sum(1 for r in records if r["retreated"]),
        protective_stops=sum(1 for r in records if r["protective_stop"]),
        max_tcp_force_n=float(max(r["max_tcp_force_n"] for r in records)),
        median_tcp_force_n=float(np.median([r["max_tcp_force_n"] for r in records])),
        steps_median=int(np.median([r["total_steps"] for r in records])),
        steps_max=int(max(r["total_steps"] for r in records)),
        step_budget=cfg.step_budget,
        pose_latency_p50_ms=float(np.median([r["pose_latency_ms"] for r in records])),
        grasp_latency_p50_ms=float(np.median([r["grasp_latency_ms"] for r in records])),
        total_latency_p50_ms=float(np.median([r["total_latency_ms"] for r in records])),
        episode_wall_ms_mean=float(np.mean([r["episode_wall_ms"] for r in records])),
        episode_wall_ms_p50=float(np.median([r["episode_wall_ms"] for r in records])),
        video_encode_ms_total=float(sum(r["video_encode_ms"] for r in records)),
        keyframe_save_ms_total=float(sum(r["keyframe_save_ms"] for r in records)),
        video_mode=video_mode,
        video_seeds=sorted(explicit_video_seeds),
        save_keyframes=save_keyframes,
        by_category={
            cat: dict(
                n=sum(1 for r in records if r["pose_category"] == cat),
                grasp_success=sum(1 for r in records if r["pose_category"] == cat and r["grasp_success"]),
                slipped=sum(1 for r in records if r["pose_category"] == cat and r["slipped"]),
                knocked=sum(1 for r in records if r["pose_category"] == cat and r["knocked"]),
                missed=sum(1 for r in records if r["pose_category"] == cat and r["missed"]),
                abstained=sum(1 for r in records if r["pose_category"] == cat and r["abstained"]),
                protective_stops=sum(1 for r in records if r["pose_category"] == cat and r["protective_stop"]),
            )
            for cat in ("bolt_lying", "bolt_leaning", "bolt_standing", "washer_lying")
        },
    )

    payload = dict(summary=summary, records=records)
    (output_dir / f"grasp_metrics_{label}.json").write_text(json.dumps(payload, indent=2))
    _save_grasp_contact_sheet(
        success_rows,
        output_dir / f"contact_sheet_grasp_successes_{label}.png",
        f"{label} | Grasp Successes (showing {min(len(success_rows), 14)}/{len(success_rows)}): Close & Lift+Hold",
    )
    _save_grasp_contact_sheet(
        failure_rows,
        output_dir / f"contact_sheet_grasp_failures_{label}.png",
        f"{label} | Grasp Non-Successes / Abstentions ({len(failure_rows)} total): Close & Lift+Hold",
    )
    _save_grasp_charts(records, output_dir / f"chart_grasp_{label}.png", label)
    print(f"\n=== GRASP SUMMARY: {label} ===")
    print(json.dumps(summary, indent=2))
    return payload


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Offline end-to-end wrist-camera grasp shard benchmark (bulk mode by default)."
    )
    ap.add_argument("--seeds", required=True, help="Seed range/list, e.g. 100-119 or 100,101,102")
    ap.add_argument("--weights", type=Path, required=True, help="Local weights dir containing sam2.1-hiera-tiny and grounding-dino-tiny")
    ap.add_argument("--output", type=Path, required=True, help="Output directory for JSON, keyframes, failure traces, charts, and optional videos")
    ap.add_argument("--label", required=True, help="Run/shard label")
    ap.add_argument(
        "--video-mode",
        choices=("none", "representative", "all"),
        default="none",
        help="Full-episode GIF encoding mode (default: none = bulk mode; representative = 1 per pose category; all = every seed)",
    )
    ap.add_argument(
        "--video-seeds",
        default="",
        help="Optional explicit seed subset for full-episode GIF encoding even in bulk mode (e.g. 101,102,106)",
    )
    ap.add_argument(
        "--no-keyframes",
        action="store_true",
        help="Disable per-episode 4-panel keyframe overlay PNGs (enabled by default)",
    )
    args = ap.parse_args()
    vid_seeds = set(parse_seeds(args.video_seeds)) if args.video_seeds.strip() else set()
    run_grasp_benchmark(
        parse_seeds(args.seeds),
        args.weights,
        args.output,
        args.label,
        video_mode=args.video_mode,
        video_seeds=vid_seeds,
        save_keyframes=not args.no_keyframes,
    )
