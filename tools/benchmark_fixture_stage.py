"""Fixture-stage benchmark: grasp + transport + seat release on the public tasks.

Runs TabletopEnv ('bolt_to_tray', 'bolt_and_nut_to_fixture') with
RC_SAFETY_STOP=enforce, ZERO simulator truth at runtime (truth is used only for
post-episode evaluation), and reports, per seed and per stage:

  fixture_fit  -> grasp (frozen Method A) -> reorient (if needed) -> transport
               -> descend/release -> retreat -> harness goal evaluation

Coverage: tray placement/release, small-bolt vs decoy selection, matching-hole
insertion, hex-pocket seating, reorientation (leaning/standing bolts,
edge-standing nuts).

Produces (like the grasp benchmark):
- fixture_metrics_<label>.json (per-episode stages + safety + goal states)
- contact_sheet_fixture_<label>.png (key moments, colour-coded by outcome)
- chart_fixture_<label>.png
- per-episode keyframe strips under keyframes/
- automatic failure traces under failures/
- optional episode GIFs (video_mode, default none)
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from policy.fixture_place import (
    HeldPart,
    PlaceConfig,
    PlaceResult,
    _Mover,
    execute_place,
    reorient_axis_vertical,
)
from policy.fixture_scene import (
    BLOCK_TOP_Z_LOCAL,
    HEX_M30_FLOOR_Z_LOCAL,
    TRAY_FLOOR_Z_LOCAL,
    _headward_axis,
    _shape,
    fit_fixture,
    make_seat_refiner,
    plane_xy,
)
from policy.wrist_active_stereo import (
    ActiveStereoEstimate,
    LocalVisionModels,
    parse_target_kind,
    refine_from_wrist_views,
    stage1_coarse_target,
)
from policy.wrist_grasp_executor import GraspExecutionResult, execute_safe_grasp
from policy.wrist_kinematics import (
    TABLE_Z,
    plan_inspection_poses,
    wrist_camera_pose,
)
from tools.benchmark_wrist_grasp import (
    _draw_panel,
    _move_inspection,
    _save_episode_gif,
    parse_seeds,
)

FORBIDDEN_SEEDS = set(range(9000, 9020))

# Part geometry (public kit): half tip->head extents + lying heights (m)
BOLT_DIMS = {
    "small_bolt": dict(half=0.030, shank_h=0.008, kind="bolt"),
    "large_bolt": dict(half=0.040, shank_h=0.012, kind="bolt"),
    "bolt": dict(half=0.059, shank_h=0.015, kind="bolt"),
}
NUT_DIMS = dict(half_thick=0.012, af_half=0.023)


def _classify_axis_pose(axis_z: float, kind: str) -> str:
    az = abs(axis_z)
    if kind in ("washer", "nut"):
        return f"{kind}_{'on_edge' if az < 0.45 else 'lying'}"
    if az > 0.96:
        return "bolt_standing"
    if az > 0.45:
        return "bolt_leaning"
    return "bolt_lying"


def _est_from_part(kind: str, xy, axis, height, half=0.03) -> ActiveStereoEstimate:
    axis = np.asarray(axis, dtype=float)
    axis /= max(float(np.linalg.norm(axis)), 1e-9)
    center = np.array([xy[0], xy[1], TABLE_Z + height])
    if kind == "bolt":
        head = center + half * axis
        tip = center - half * axis
        # On the shank, just below the head's bearing face: pads pinch the
        # cylindrical shank (not the hex head, which would pivot out), and the
        # head jams against the pads after only a short axial slide during
        # reorient-to-vertical.
        grasp_pt = center + (half - 0.018) * axis
    else:
        head = tip = None
        grasp_pt = center.copy()
    return ActiveStereoEstimate(
        status="ok", kind=kind, center_base_m=center, axis_base=axis,
        grasp_point_base_m=grasp_pt, head_point_base_m=head, tip_point_base_m=tip,
    )


def _est_to_held(q_grasp: np.ndarray, est: ActiveStereoEstimate) -> HeldPart:
    kp = {}
    if est.head_point_base_m is not None:
        kp["head"] = est.head_point_base_m
    if est.tip_point_base_m is not None:
        kp["tip"] = est.tip_point_base_m
    kp["center"] = est.center_base_m
    return HeldPart.from_world(q_grasp, axis_world=est.axis_base, kind=est.kind, keypoints_world=kp)


# ---------------------------------------------------------------------------
# Stage runners


def _detect_part_candidates(models, frames):
    """Grounding DINO + SAM2 detection of all fastener blobs in the survey
    wrist views. `frames`: {view: (wrist_rgb, joint_pos)} for pose1/pose2.
    Returns a list of candidates {xy, ext_m, minor_m, aspect, kind_hint,
    centroids:{view: uv}, view:...} merged across views by xy."""
    from PIL import Image
    from policy.wrist_active_stereo import build_occluder_maps, _mask_pca_extents
    from policy.wrist_kinematics import wrist_camera_pose

    views = sorted(frames.keys())
    imgs = [Image.fromarray(frames[v][0]) for v in views]
    cams = {v: wrist_camera_pose(frames[v][1]) for v in views}
    occ = {v: build_occluder_maps(frames[v][0]) for v in views}
    boxes_by_view: list[list[list[float]]] = [[] for _ in views]
    tag_by_view: list[list[str]] = [[] for _ in views]
    for kind, prompt in (
        ("bolt", "bolt . screw . metal fastener"),
        ("disc", "hex nut . washer . metal ring . disc"),
    ):
        for i, det in enumerate(models.dino_detect(imgs, prompt, threshold=0.16)):
            for b, sc in det:
                boxes_by_view[i].append([float(v) for v in b])
                tag_by_view[i].append(kind)
    sam = models.sam2_predict_boxes(imgs, boxes_by_view)
    cands: list[dict] = []
    for i, view in enumerate(views):
        rgb = frames[view][0]
        _, fix_map, grip_map, _ = occ[view]
        for j in range(len(boxes_by_view[i])):
            trip = sam[i][3 * j:3 * j + 3]
            if not trip:
                continue
            _, iou, mask = max(trip, key=lambda t: t[1])
            if mask.sum() < 30:
                continue
            cen, major, minor = _mask_pca_extents(mask)
            cx, cy = int(np.clip(cen[0], 0, rgb.shape[1] - 1)), int(np.clip(cen[1], 0, rgb.shape[0] - 1))
            if grip_map[cy, cx] or fix_map[cy, cx]:
                continue
            if major < 18 or major > 380:
                continue
            # pixel-space PCA direction of the mask's major axis
            ys, xs = np.nonzero(mask)
            pts = np.column_stack((xs.astype(float), ys.astype(float)))
            _, _, vh = np.linalg.svd(pts - pts.mean(axis=0), full_matrices=False)
            du = vh[0]
            o = cams[view].center
            def _to_plane(uv):
                dd = cams[view].rays(np.atleast_2d(uv))[0]
                t = (TABLE_Z + 0.012 - o[2]) / dd[2]
                return o + t * dd
            xyz = _to_plane(cen)
            endp = _to_plane(cen + du * 12.0)
            major_dir = endp - xyz
            major_dir[2] = 0.0
            nrm = np.linalg.norm(major_dir)
            major_dir = major_dir / nrm if nrm > 1e-9 else np.array([1.0, 0.0, 0.0])
            depth = float(cams[view].depth(xyz))
            ext_m = major * depth / cams[view].focal
            minor_m = minor * depth / cams[view].focal
            cands.append(dict(
                xy=xyz[:2], ext_m=ext_m, minor_m=minor_m,
                aspect=ext_m / max(minor_m, 1e-3), kind_hint=tag_by_view[i][j],
                centroids={view: cen}, mask_area=float(mask.sum()),
                major_dir=major_dir, mask=mask, view=view, qpos=frames[view][1],
            ))
    # merge detections of the same part across views
    merged: list[dict] = []
    for c in sorted(cands, key=lambda c: -c["ext_m"]):
        hit = next((m for m in merged if np.linalg.norm(m["xy"] - c["xy"]) < 0.035), None)
        if hit is None:
            merged.append(c)
        else:
            hit["centroids"].update(c["centroids"])
            hit["ext_m"] = max(hit["ext_m"], c["ext_m"])
            hit["minor_m"] = max(hit["minor_m"], c["minor_m"])
    return merged


def _classify_candidate(c: dict) -> str:
    """Cheap top-down classification: large_bolt (decoy), small_bolt, or
    disc (nut/washer, lying or on edge)."""
    ext, minor, aspect = c["ext_m"], c["minor_m"], c["aspect"]
    if ext >= 0.072 and aspect > 1.4:
        return "large_bolt"
    if 0.040 <= ext <= 0.075 and aspect > 1.5 and minor >= 0.013:
        return "small_bolt"
    if 0.030 <= ext <= 0.075 and minor < 0.017 and aspect > 2.2:
        return "disc_on_edge"
    if 0.030 <= ext <= 0.075 and aspect <= 1.6:
        return "disc_lying"
    if ext > 0.020 and aspect > 1.5:
        return "bolt_like"
    return "other"


def _survey_parts(env, models, mover_steps0, fixture, q_cur, rec_frames, res_acc):
    """Move wrist to two survey poses over the spawn region; refine the fixture
    pose on hole/pocket blobs; detect and estimate every part."""
    from PIL import Image
    from policy.fixture_scene import refine_fixture_from_wrist
    from policy.wrist_active_stereo import CoarseTarget, refine_from_wrist_views
    from policy.wrist_kinematics import wrist_camera_pose

    plan = plan_inspection_poses(np.array([0.78, -0.25, TABLE_Z]), q_start=q_cur)
    if not plan.safe:
        return {}, q_cur, mover_steps0, f"survey_{plan.reason}", fixture, {}, []
    frames: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    seats = {}
    for tag, q in (("pose1", plan.q1), ("pose2", plan.q2)):
        res, n = _move_inspection(env, q, record_frames=rec_frames, record_stride=4)
        mover_steps0 += n
        q_cur = res.obs.joint_pos.copy()
        if res.done:
            return {}, q_cur, mover_steps0, "survey_protective_stop", fixture, seats, []
        frames[tag] = (res.obs.images["wrist"].copy(), q_cur)
        fixture2, s, _det = refine_fixture_from_wrist(res.obs.images["wrist"], q_cur, fixture)
        fixture = fixture2
        seats.update(s)

    # Dedicated fixture-face survey: recesses are visible from a pose over the
    # -y row in front of the raised block (the block top itself is outside the
    # inspection workspace, and after reorienting the wrist camera points
    # sideways, so this must run before the first grasp).
    if len(seats) < 3:
        fplan = plan_inspection_poses(np.array([fixture.xy[0], -0.10, TABLE_Z + 0.13]),
                                      q_start=q_cur, y_standoff_m=-0.10)
        if fplan.safe:
            for tag, q in (("fpose1", fplan.q1), ("fpose2", fplan.q2)):
                res, n = _move_inspection(env, q, record_frames=rec_frames, record_stride=4)
                mover_steps0 += n
                q_cur = res.obs.joint_pos.copy()
                if res.done:
                    return {}, q_cur, mover_steps0, "survey_protective_stop", fixture, seats, []
                fixture2, s, _det = refine_fixture_from_wrist(res.obs.images["wrist"], q_cur, fixture)
                fixture = fixture2
                seats.update(s)
                if len(seats) >= 3:
                    break

    cands = _detect_part_candidates(models, frames)
    wrist_imgs = {v: Image.fromarray(frames[v][0]) for v in frames}
    wrist_cams = {v: wrist_camera_pose(frames[v][1]) for v in frames}
    bolt_cands = [c for c in cands if _classify_candidate(c) in ("small_bolt", "bolt_like", "large_bolt")]
    disc_cands = [c for c in cands if _classify_candidate(c) in ("disc_lying", "disc_on_edge")]
    for c in cands:
        c["label"] = _classify_candidate(c)

    parts: dict[str, dict] = {}
    if bolt_cands:
        # M24x70 decoy (~85 mm) vs M16x50 target (~60 mm): pick by extent.
        big = max(bolt_cands, key=lambda c: c["ext_m"])
        if big["ext_m"] >= 0.070:
            parts["large_bolt"] = big
            bolt_cands.remove(big)
        if bolt_cands:
            small = min(bolt_cands, key=lambda c: abs(c["ext_m"] - 0.062))
            coarse = CoarseTarget(status="ok", xyz_base=np.r_[small["xy"], TABLE_Z + 0.012])
            est = refine_from_wrist_views(models, wrist_imgs, wrist_cams, coarse, "bolt")
            if est.accepted:
                small["est"] = est
            else:
                small["est_fail"] = est.status
            small["label"] = "small_bolt"
            parts["small_bolt"] = small
    if disc_cands:
        # The M30 nut (AF 46 mm) is the largest disc; washers are smaller.
        nut_c = max(disc_cands, key=lambda c: c["ext_m"])
        coarse = CoarseTarget(status="ok", xyz_base=np.r_[nut_c["xy"], TABLE_Z + 0.012])
        est = refine_from_wrist_views(models, wrist_imgs, wrist_cams, coarse, "washer")
        if est.accepted:
            nut_c["est"] = est
            nut_c["label"] = "disc_lying"
        else:
            est2 = refine_from_wrist_views(models, wrist_imgs, wrist_cams, coarse, "bolt")
            if est2.accepted:
                nut_c["est"] = est2
                nut_c["label"] = "disc_on_edge"
            else:
                nut_c["est_fail"] = est2.status
        parts["nut"] = nut_c
    return parts, q_cur, mover_steps0, "ok", fixture, seats, cands


def _run_goal_bolt_to_tray(env, obs0, models, fixture, seed, cfg_p: PlaceConfig,
                           rec_frames, ev):
    """Single-part pick->tray. Returns (record, q_end)."""
    from rc_engine.cell import BASE_Z

    rec = dict(seed=seed, task="bolt_to_tray", stages={}, safety={})
    instruction = env.episode.instruction
    kind = parse_target_kind(instruction)
    part_name = "bolt" if kind == "bolt" else "washer"
    rec["kind"] = kind
    body = env.model.body(f"part_{part_name}")
    init_pos = env.data.xpos[body.id].copy() - np.array([0.0, 0.0, BASE_Z])
    init_rot = env.data.xmat[body.id].reshape(3, 3).copy()
    gt_axis = init_rot[:, 0] / max(float(np.linalg.norm(init_rot[:, 0])), 1e-9) if kind == "bolt" else np.array([0, 0, 1.0])
    rec["pose_category"] = _classify_axis_pose(float(gt_axis[2]), kind)

    # Fixture estimate (perception-only; evaluates alignment stage)
    goal_frames = env.episode_goal.frames()
    rec["fixture_iou"] = fixture.silhouette_iou if fixture else None

    steps = 0
    q_cur = obs0.joint_pos.copy()
    t0 = time.perf_counter()

    coarse = stage1_coarse_target(
        models,
        {v: Image.fromarray(obs0.images[v]) for v in ("left", "right")},
        {v: Image.fromarray(goal_frames[v]) for v in ("left", "right")},
    )
    rec["stages"]["coarse"] = dict(status=coarse.status)
    plan_insp = plan_inspection_poses(coarse.xyz_base, q_start=q_cur) if coarse.status == "ok" else None
    wrist_imgs, wrist_cams = {}, {}
    if plan_insp is not None and plan_insp.safe:
        r1, n1 = _move_inspection(env, plan_insp.q1, record_frames=rec_frames, record_stride=4)
        steps += n1
        q_cur = r1.obs.joint_pos.copy()
        if not r1.done:
            wrist_imgs["pose1"] = Image.fromarray(r1.obs.images["wrist"])
            wrist_cams["pose1"] = wrist_camera_pose(r1.obs.joint_pos)
            r2, n2 = _move_inspection(env, plan_insp.q2, record_frames=rec_frames, record_stride=4)
            steps += n2
            q_cur = r2.obs.joint_pos.copy()
            if not r2.done:
                wrist_imgs["pose2"] = Image.fromarray(r2.obs.images["wrist"])
                wrist_cams["pose2"] = wrist_camera_pose(r2.obs.joint_pos)
    est = refine_from_wrist_views(models, wrist_imgs, wrist_cams, coarse, kind)
    rec["stages"]["estimate"] = dict(status=est.status,
                                     center_std_m=est.center_std_m,
                                     vis_iou=est.visibility_iou)

    gres = execute_safe_grasp(env, est, q_cur, steps_already_used=steps,
                              record_frames=rec_frames, record_stride=3)
    steps += gres.steps_used
    q_cur = _last_q(env, q_cur)
    rec["stages"]["grasp"] = dict(status=gres.status, max_tcp_force_n=gres.max_tcp_force_n,
                                  protective_stop=gres.protective_stop,
                                  gripper_at_lift=gres.gripper_at_lift)
    held_ok = gres.status == "completed" and gres.jaw_holding_at_lift
    if not held_ok:
        rec["outcome"] = "grasp_" + gres.status
        rec["steps"] = steps
        return rec, q_cur

    # Held part: rigid-frame tracking from the frozen estimate.
    held = _est_to_held(q_cur, est)
    tray_xy = fixture.tray_center if fixture else np.array([0.594, 0.009])  # nominal fallback
    pres = execute_place(
        env, q_cur,
        seat_xy=tray_xy,
        ref_z=TABLE_Z + TRAY_FLOOR_Z_LOCAL,
        low_offset_m=0.055,
        held=held,
        steps_already_used=steps, cfg=cfg_p,
        record_frames=rec_frames, record_stride=3,
    )
    steps += pres.steps_used
    q_cur = _last_q(env, q_cur)
    rec["stages"]["place"] = dict(
        status=pres.status, max_tcp_force_n=pres.max_tcp_force_n,
        protective_stop=pres.protective_stop, detail=pres.detail)
    rec["steps"] = steps
    rec["latency_ms"] = (time.perf_counter() - t0) * 1000
    return rec, q_cur


def _last_q(env, fallback):
    return env.data.qpos[:6].copy() if hasattr(env, "data") else fallback


def _debug_seat_refiner(seat_z, seat_xy_pred, out_dir, tag):
    base = make_seat_refiner(seat_z)
    def wrapped(wrist_bgr, joint_pos, seat_xy):
        from policy.fixture_scene import _seat_recesses
        rec = _seat_recesses(wrist_bgr, joint_pos, seat_z)
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / f"seatrefine_{tag}.png"),
                    cv2.cvtColor(wrist_bgr, cv2.COLOR_RGB2BGR))
        (out_dir / f"seatrefine_{tag}.json").write_text(json.dumps(
            dict(pred=list(np.round(seat_xy, 4)), recesses=[list(np.round(r, 4)) for r in rec])))
        return base(wrist_bgr, joint_pos, seat_xy)
    return wrapped


def _run_goal_fixture(env, obs0, models, fixture, seed, cfg_p: PlaceConfig,
                      rec_frames, dbg_dir=None):
    """bolt_and_nut_to_fixture: classify parts, insert small bolt, seat nut."""
    rec = dict(seed=seed, task="bolt_and_nut_to_fixture", stages={}, safety={})
    rec["instruction"] = env.episode.instruction
    steps = 0
    q_cur = obs0.joint_pos.copy()
    t0 = time.perf_counter()
    rec["fixture_iou"] = fixture.silhouette_iou if fixture else None
    if fixture is None:
        rec["outcome"] = "fixture_fit_failed"
        rec["steps"] = steps
        return rec, q_cur

    # Evaluation-only pose categories
    for pname in ("small_bolt", "large_bolt", "nut"):
        body = env.model.body(f"part_{pname}")
        rot = env.data.xmat[body.id].reshape(3, 3)
        ax = rot[:, 0] if "bolt" in pname else rot[:, 2]
        rec.setdefault("pose_categories", {})[pname] = _classify_axis_pose(
            float(ax[2] / max(np.linalg.norm(ax), 1e-9)), "nut" if pname == "nut" else "bolt")

    parts, q_cur, n_survey, sstat, fixture, seats, cands = _survey_parts(
        env, models, steps, fixture, q_cur, rec_frames, None)
    steps = n_survey
    rec["stages"]["survey"] = dict(status=sstat, found=sorted(parts.keys()),
                                   seats_detected=sorted(seats.keys()),
                                   fixture_xy=np.round(fixture.xy, 4).tolist(),
                                   fixture_yaw_deg=float(np.degrees(fixture.yaw)),
                                   candidates=[dict(xy=np.round(c["xy"], 3).tolist(),
                                                    label=c.get("label"),
                                                    ext_m=round(c["ext_m"], 3),
                                                    minor_m=round(c["minor_m"], 3),
                                                    aspect=round(c["aspect"], 2),
                                                    hint=c["kind_hint"])
                                               for c in cands])
    if sstat != "ok":
        rec["outcome"] = sstat
        rec["steps"] = steps
        return rec, q_cur
    rec["parts_found"] = {k: dict(xy=list(np.round(v["xy"], 4)),
                                  label=v.get("label"), ext_m=round(v["ext_m"], 3),
                                  est=(v.get("est").status if v.get("est") is not None
                                       else v.get("est_fail")))
                          for k, v in parts.items()}
    rec["decoy_selected"] = "large_bolt" in parts and "small_bolt" not in parts

    def _bolt_axis_for(c):
        """Best tip->head axis: refined stereo axis, else headward-signed mask dir."""
        est = c.get("est")
        if est is not None and getattr(est, "accepted", False) and est.axis_base is not None:
            return est.axis_base, "refined"
        cam = wrist_camera_pose(c["qpos"])
        px = np.column_stack(np.nonzero(c["mask"])[::-1]).astype(float)
        pts = plane_xy(cam, px, 0.012)
        centre, axes, _dims = _shape(pts)
        return _headward_axis(pts, centre, axes[:, 1]), "mask"

    # --- Goal 1: small bolt into bore_m16 ---
    for goal_part, seat_kind in (("small_bolt", "bore"), ("nut", "hex")):
        stg = f"{goal_part}_to_{seat_kind}"
        if goal_part not in parts:
            rec["stages"][stg] = dict(status="part_not_found")
            continue
        pe = parts[goal_part]
        if goal_part == "small_bolt":
            dims = BOLT_DIMS["small_bolt"]
            est_r = pe.get("est")
            if est_r is not None and est_r.accepted:
                est = _est_from_part("bolt", est_r.center_base_m[:2], est_r.axis_base,
                                     max(float(est_r.center_base_m[2] - TABLE_Z), 0.006),
                                     half=dims["half"])
                est_src = "refined"
            else:
                ax, est_src = _bolt_axis_for(pe)
                est = _est_from_part("bolt", pe["xy"], ax, 0.010, half=dims["half"])
            gres = execute_safe_grasp(env, est, q_cur, steps_already_used=steps,
                                      record_frames=rec_frames, record_stride=3)
            steps += gres.steps_used
            q_cur = _last_q(env, q_cur)
            rec["stages"][stg] = dict(grasp=gres.status, est_source=est_src,
                                      max_tcp_force_n=gres.max_tcp_force_n,
                                      protective_stop=gres.protective_stop)
            if gres.status != "completed" or not gres.jaw_holding_at_lift:
                continue
            held = _est_to_held(q_cur, est)
            # Reorient to head-up vertical if the held axis is not vertical.
            if float(held.axis_world(q_cur)[2]) < 0.94:
                res = PlaceResult()
                mover = _Mover(env, res, cfg_p, steps, rec_frames, 3)
                mover.q_cur = q_cur.copy()
                ok, reason = reorient_axis_vertical(mover, held, 0.0, cfg_p)
                steps += res.steps_used
                q_cur = _last_q(env, q_cur)
                rec["stages"][stg]["reorient"] = dict(ok=ok, reason=reason,
                                                      axis_z_after=float(held.axis_world(q_cur)[2]),
                                                      max_tcp_force_n=res.max_tcp_force_n,
                                                      protective_stop=res.protective_stop)
                if not ok or res.protective_stop:
                    rec["stages"][stg]["place"] = dict(status="reorient_failed")
                    continue
                rec["stages"][stg]["reorient"]["done"] = True
            bore_xy = seats.get("bore_m16", fixture.bore_m16)
            bore_top = TABLE_Z + BLOCK_TOP_Z_LOCAL
            pres = execute_place(env, q_cur, seat_xy=bore_xy, ref_z=bore_top,
                                 low_offset_m=-0.014, held=held,
                                 steps_already_used=steps, cfg=cfg_p,
                                 record_frames=rec_frames, record_stride=3)
            steps += pres.steps_used
            q_cur = _last_q(env, q_cur)
            rec["stages"][stg]["place"] = dict(status=pres.status, detail=pres.detail,
                                               max_tcp_force_n=pres.max_tcp_force_n,
                                               protective_stop=pres.protective_stop)
        else:  # nut
            nut_pose = "on_edge" if pe.get("label") == "disc_on_edge" else "lying"
            est_r = pe.get("est")
            if nut_pose == "on_edge":
                # bore axis = horizontal, perpendicular to the ring plane
                # (the mask's short direction; the refined bolt axis would lie
                # along the ring diameter instead)
                md = np.asarray(pe["major_dir"])
                ax = np.array([-md[1], md[0], 0.0])
                est = _est_from_part("bolt", pe["xy"], ax, 0.023, half=0.020)
            else:
                ax = (est_r.axis_base if est_r is not None and est_r.accepted
                      and est_r.axis_base is not None else np.array([0.0, 0.0, 1.0]))
                # Flat nut: grasp like a washer; axis = tracked flat normal.
                est = _est_from_part("washer", pe["xy"], ax, 0.012)
            gres = execute_safe_grasp(env, est, q_cur, steps_already_used=steps,
                                      record_frames=rec_frames, record_stride=3)
            steps += gres.steps_used
            q_cur = _last_q(env, q_cur)
            rec["stages"][stg] = dict(grasp=gres.status, pose=nut_pose,
                                      max_tcp_force_n=gres.max_tcp_force_n,
                                      protective_stop=gres.protective_stop)
            if gres.status != "completed" or not gres.jaw_holding_at_lift:
                continue
            if nut_pose == "on_edge":
                # Track bore axis; reorient to vertical (either face OK).
                held = _est_to_held(q_cur, est)
                res = PlaceResult()
                mover = _Mover(env, res, cfg_p, steps, rec_frames, 3)
                mover.q_cur = q_cur.copy()
                ok, reason = reorient_axis_vertical(mover, held, 0.0, cfg_p)
                steps += res.steps_used
                q_cur = _last_q(env, q_cur)
                rec["stages"][stg]["reorient"] = dict(ok=ok, reason=reason,
                                                      axis_z_after=float(held.axis_world(q_cur)[2]),
                                                      max_tcp_force_n=res.max_tcp_force_n,
                                                      protective_stop=res.protective_stop)
                if not ok or res.protective_stop:
                    rec["stages"][stg]["place"] = dict(status="reorient_failed")
                    continue
                yaw = None
            else:
                held = HeldPart.from_world(q_cur, axis_world=est.axis_base, kind="nut",
                                           keypoints_world={"rim": np.array([pe["xy"][0], pe["xy"][1], TABLE_Z + 0.012])})
                yaw = None  # hex flat-yaw alignment not yet implemented for lying nuts
            pocket_xy = seats.get("hex_m30", fixture.hex_m30)
            pocket_floor = TABLE_Z + HEX_M30_FLOOR_Z_LOCAL
            pres = execute_place(env, q_cur, seat_xy=pocket_xy, ref_z=pocket_floor,
                                 low_offset_m=0.008, held=held,
                                 steps_already_used=steps, cfg=cfg_p,
                                 record_frames=rec_frames, record_stride=3,
                                 yaw_about_z_rad=yaw)
            steps += pres.steps_used
            q_cur = _last_q(env, q_cur)
            rec["stages"][stg]["place"] = dict(status=pres.status, detail=pres.detail,
                                               max_tcp_force_n=pres.max_tcp_force_n,
                                               protective_stop=pres.protective_stop)

    rec["steps"] = steps
    rec["latency_ms"] = (time.perf_counter() - t0) * 1000
    return rec, q_cur


# ---------------------------------------------------------------------------
# Reporting artefacts


def _keyframe_strip(title, frames_map, border, out_path):
    """frames_map: {label: bgr img}; writes a labelled horizontal strip."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w, h, hdr = 320, 180, 22
    panels = []
    for name, img in frames_map.items():
        panels.append(_draw_panel(img, name, border))
    body = np.hstack(panels)
    bar = np.full((hdr, body.shape[1], 3), (18, 22, 28), dtype=np.uint8)
    ImageDraw.Draw(Image.fromarray(bar)).text((6, 4), title[:72], fill=(240, 244, 248))
    canvas = np.vstack((np.asarray(Image.fromarray(bar)), body))
    Image.fromarray(canvas).save(out_path)


def _save_contact_sheet(rows, path, header):
    if not rows:
        return
    imgs = []
    for title, frames, border in rows[:16]:
        panels = [_draw_panel(fr, name, border) for name, fr in frames.items()]
        imgs.append(np.hstack(panels))
    body = np.vstack(imgs)
    hdr = np.full((34, body.shape[1], 3), (18, 22, 28), dtype=np.uint8)
    ImageDraw.Draw(Image.fromarray(hdr)).text((10, 9), header, fill=(255, 255, 255))
    Image.fromarray(np.vstack((np.asarray(Image.fromarray(hdr)), body))).save(path)


def _save_charts(records, out_path, label):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=150)

    # Panel 1: stage completion funnel
    stage_names = sorted({s for r in records for s in r.get("stages", {})})
    ok_counts = []
    for s in stage_names:
        n_ok = 0
        for r in records:
            st = r["stages"].get(s)
            if not st:
                continue
            sub = st.get("place", st)
            stat = sub.get("status", sub.get("grasp", ""))
            if stat in ("completed", "ok", "done") or st.get("status") == "ok":
                n_ok += 1
        ok_counts.append(n_ok)
    axes[0].bar(stage_names, ok_counts, color="#3d7bd6")
    axes[0].set_title("Stages reached 'ok/completed'")
    axes[0].set_ylabel("episodes")
    axes[0].tick_params(axis="x", rotation=30)

    # Panel 2: goal outcomes
    goals = {}
    for r in records:
        for g in r.get("goal_states", []):
            goals.setdefault(g["part"], [0, 0])
            goals[g["part"]][1] += 1
            goals[g["part"]][0] += int(g["met"])
    names = list(goals)
    vals = [goals[n][0] for n in names]
    totals = [goals[n][1] for n in names]
    x = np.arange(len(names))
    axes[1].bar(x - 0.18, vals, 0.36, label="goal met", color="#2f9e5f")
    axes[1].bar(x + 0.18, totals, 0.36, label="episodes", color="#c9ccd4")
    axes[1].set_xticks(x, names)
    axes[1].set_title("Harness goals met")
    axes[1].legend(fontsize=8)

    # Panel 3: safety
    xs = [r["seed"] for r in records]
    fs = [r.get("max_tcp_force_n", 0.0) for r in records]
    colors = ["#d64545" if r.get("protective_stop") else "#3d7bd6" for r in records]
    axes[2].scatter(xs, fs, c=colors, s=42)
    axes[2].set_title("Max TCP force per seed")
    axes[2].set_xlabel("seed")
    axes[2].set_ylabel("N")

    fig.suptitle(f"Fixture stage benchmark: {label}", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------


def run_fixture_benchmark(
    task: str,
    seeds: list[int],
    weights_dir: Path,
    output_dir: Path,
    label: str,
    *,
    video_mode: str = "none",
    video_seeds: set[int] | None = None,
    save_keyframes: bool = True,
) -> dict:
    assert task in ("bolt_to_tray", "bolt_and_nut_to_fixture")
    from rc_engine.cell import BASE_Z
    from rc_engine.tasks.tabletop import TabletopEnv

    output_dir.mkdir(parents=True, exist_ok=True)
    t_load = time.perf_counter()
    models = LocalVisionModels(weights_dir)
    load_ms = (time.perf_counter() - t_load) * 1000

    env = TabletopEnv(task)
    cfg_p = PlaceConfig(step_budget=1200)
    records: list[dict] = []
    sheet_rows = {"success": [], "failure": []}
    recorded_cats: set[str] = set()
    explicit_video_seeds = set(video_seeds or ())

    for idx, seed in enumerate(seeds, 1):
        t_ep = time.perf_counter()
        obs0 = env.reset(seed=seed)
        rec_frames: list | None = [] if (
            seed in explicit_video_seeds or video_mode == "all") else None
        if rec_frames is not None:
            rec_frames.append({k: v.copy() for k, v in obs0.images.items()})

        # Fixture fit from the step-0 side views (+ goal views for coverage).
        goal_frames = env.episode_goal.frames()
        fixture = fit_fixture(
            {v: obs0.images[v] for v in ("left", "right")},
            {v: goal_frames[v] for v in ("left", "right")},
        )

        if task == "bolt_to_tray":
            rec, q_end = _run_goal_bolt_to_tray(env, obs0, models, fixture, seed, cfg_p, rec_frames, None)
        else:
            rec, q_end = _run_goal_fixture(env, obs0, models, fixture, seed, cfg_p, rec_frames,
                                           dbg_dir=output_dir / "failures" / f"s{seed}")

        # Representative recording: first episode per pose category.
        cats = set(rec.get("pose_categories", {}).values()) | {rec.get("pose_category")}
        want_rep = video_mode == "representative" and cats and not (cats & recorded_cats)
        if want_rep and rec_frames is None:
            # re-run not allowed; record opportunistically only when frames exist
            pass
        recorded_cats |= cats

        # ---- evaluation-only truth ----
        ev = env.evaluate()
        rec["goal_states"] = [
            dict(part=g.goal.part, seat=g.goal.seat, met=g.met,
                 pose_ok=g.pose_ok, released=g.released, at_rest=g.at_rest,
                 wrong_seat=g.wrong_seat, doneness=g.doneness, distance=g.distance)
            for g in ev.goals
        ]
        rec["success"] = ev.success_now
        rec["violations"] = list(ev.violations)
        rec["max_tcp_force_n"] = max(
            [rec["stages"][s].get("max_tcp_force_n", 0.0) for s in rec["stages"]] + [0.0])
        rec["protective_stop"] = env.protective_stop is not None
        rec["protective_stop_detail"] = env.protective_stop
        rec["episode_wall_ms"] = (time.perf_counter() - t_ep) * 1000
        rec["final_images"] = None
        records.append(rec)

        # ---- artefacts ----
        border = (46, 180, 95) if ev.success_now else (220, 70, 70)
        last_obs = rec_frames[-1] if rec_frames else obs0.images
        frames_map = {
            "start (left)": obs0.images["left"],
            "end (left)": last_obs.get("left", obs0.images["left"]),
            "end (wrist)": last_obs.get("wrist", obs0.images["wrist"]),
            "end (right)": last_obs.get("right", obs0.images["right"]),
        }
        title = f"s{seed} {rec.get('kind', rec['task'])}"
        if save_keyframes:
            _keyframe_strip(
                f"{title} | {'SUCCESS' if ev.success_now else 'fail'}",
                frames_map, border,
                output_dir / "keyframes" / f"s{seed}_{'success' if ev.success_now else 'fail'}.png",
            )
        sheet_rows["success" if ev.success_now else "failure"].append((title, frames_map, border))
        if not ev.success_now:
            fdir = output_dir / "failures"
            fdir.mkdir(exist_ok=True)
            (fdir / f"s{seed}_trace.json").write_text(json.dumps(
                dict(seed=seed, stages=rec["stages"], goal_states=rec["goal_states"],
                     violations=ev.violations, fixture_iou=rec.get("fixture_iou"),
                     outcome=rec.get("outcome")), indent=2))
        if rec_frames is not None:
            _save_episode_gif(rec_frames, output_dir / f"episode_{label}_s{seed}.gif", title)
        print(f"[{idx}/{len(seeds)}] s{seed} {rec['task']} "
              f"success={ev.success_now} met={sum(g['met'] for g in rec['goal_states'])}/{len(rec['goal_states'])} "
              f"steps={rec.get('steps')} F={rec['max_tcp_force_n']:.1f}N "
              f"stop={rec['protective_stop']} wall={rec['episode_wall_ms']/1000:.0f}s")

    n = len(records)
    summary = dict(
        task=task, label=label, seeds=seeds, n=n,
        success=sum(r["success"] for r in records),
        goals_met=sum(sum(g["met"] for g in r["goal_states"]) for r in records),
        goals_total=sum(len(r["goal_states"]) for r in records),
        protective_stops=sum(r["protective_stop"] for r in records),
        max_tcp_force_n=max([r["max_tcp_force_n"] for r in records] + [0.0]),
        steps_p50=float(np.median([r.get("steps", 0) for r in records])),
        model_load_ms=load_ms,
        video_mode=video_mode,
        by_category={},
    )
    cats = sorted({c for r in records for c in
                   (set(r.get("pose_categories", {}).values()) | {r.get("pose_category")} - {None})})
    for c in cats:
        sel = [r for r in records if c in
               (set(r.get("pose_categories", {}).values()) | {r.get("pose_category")})]
        summary["by_category"][c] = dict(
            n=len(sel), success=sum(r["success"] for r in sel),
            goals_met=sum(sum(g["met"] for g in r["goal_states"]) for r in sel),
            protective_stops=sum(r["protective_stop"] for r in sel),
        )

    payload = dict(summary=summary, records=records)
    (output_dir / f"fixture_metrics_{label}.json").write_text(json.dumps(payload, indent=2, default=str))
    _save_contact_sheet(sheet_rows["success"], output_dir / f"contact_sheet_fixture_success_{label}.png",
                        f"{label} | Successes ({len(sheet_rows['success'])})")
    _save_contact_sheet(sheet_rows["failure"], output_dir / f"contact_sheet_fixture_failures_{label}.png",
                        f"{label} | Failures ({len(sheet_rows['failure'])})")
    _save_charts(records, output_dir / f"chart_fixture_{label}.png", label)
    print(f"\n=== FIXTURE SUMMARY: {label} ===")
    print(json.dumps(summary, indent=2))
    return payload


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Fixture-stage (align/insert/reorient/seat) benchmark.")
    ap.add_argument("--task", required=True, choices=("bolt_to_tray", "bolt_and_nut_to_fixture"))
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--video-mode", choices=("none", "representative", "all"), default="none")
    ap.add_argument("--video-seeds", default="")
    ap.add_argument("--no-keyframes", action="store_true")
    a = ap.parse_args()
    run_fixture_benchmark(
        a.task, parse_seeds(a.seeds), a.weights, a.output, a.label,
        video_mode=a.video_mode,
        video_seeds=set(parse_seeds(a.video_seeds)) if a.video_seeds.strip() else set(),
        save_keyframes=not a.no_keyframes,
    )
