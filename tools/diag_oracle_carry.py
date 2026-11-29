"""Oracle carry diagnostic for the M16 bolt (bolt_and_nut_to_fixture).

Simulator ground truth is used ONLY as a diagnostic oracle: the grasp target is
the true part pose, and the carry goal is a pre-insertion hover above the true
bore_m16 (no descent, no release). Every env step logs the true part pose in
the tool0 frame relative to the post-grasp reference, the TCP force peak and the
protective-stop flag, and records all three policy camera renders.

Reorientation: tip-planted pivot (tool0 rotates about the bolt tip while the tip
stays at its post-grasp world position + 4 mm).

Outputs: trace.json, drift_chart.png, keyframes/*.png, oracle_carry_s<seed>.mp4
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

import policy.wrist_active_stereo  # noqa: F401  (torch before MuJoCo/osmesa)
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R

from tools import benchmark_fixture_stage as B
from policy.fixture_place import PlaceConfig, PlaceResult, _Mover
from policy.wrist_kinematics import fk_tool0, TABLE_Z
from policy.wrist_grasp_executor import execute_safe_grasp, solve_tool0_ik
from rc_engine.tasks.tabletop import TabletopEnv

DRIFT_THR_M = 0.005
HOVER_ABOVE_TOP_M = 0.10
BLOCK_TOP_LOCAL_Z = 0.115


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", required=True)
    ap.add_argument("--chunks", type=int, default=12)
    ap.add_argument("--frame-stride", type=int, default=2)
    args = ap.parse_args()
    assert not (9000 <= args.seed <= 9019), "final seeds are reserved"

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    out = Path(args.output)
    (out / "keyframes").mkdir(parents=True, exist_ok=True)

    env = TabletopEnv("bolt_and_nut_to_fixture")
    obs0 = env.reset(seed=args.seed)
    # Engine world frame = UR base_link frame + this offset (policy FK/TABLE_Z are base frame).
    base_w = env.data.xpos[env.model.body("base_link").id].copy()

    state = dict(phase="grasp", step=0, ref=None)
    trace: list[dict] = []
    frames: list[tuple[dict, dict]] = []
    raw_step = env.step

    def rel_pose():
        p, r = fk_tool0(env.data.qpos[:6].copy())
        tp_w, tr = env.part_pose("small_bolt")
        tp = tp_w - base_w
        return np.linalg.inv(r) @ (tp - p), np.linalg.inv(r) @ tr, tp_w

    def logged_step(action):
        sr = raw_step(action)
        state["step"] += 1
        off, rot, tp = rel_pose()
        drift = drot = None
        if state["ref"] is not None:
            off0, rot0 = state["ref"]
            drift = float(np.linalg.norm(off - off0))
            drot = float(np.degrees(np.arccos(np.clip((np.trace(rot @ rot0.T) - 1) / 2, -1, 1))))
        f = float(sr.limits.get("safety_peaks", {}).get("tcp_force_n", 0.0))
        row = dict(step=state["step"], phase=state["phase"], drift_m=drift, drot_deg=drot,
                   tcp_force_n=f, part_xyz=tp.tolist(), stop=bool(env.protective_stop))
        trace.append(row)
        if state["step"] % args.frame_stride == 0:
            frames.append(({k: v.copy() for k, v in sr.obs.images.items()}, row))
        return sr

    env.step = logged_step

    # 1. Oracle grasp with the frozen Method A executor.
    tp, tr = env.part_pose("small_bolt")
    est = B._est_from_part("bolt", tp[:2], tr[:, 0], 0.012, half=0.030)
    gres = execute_safe_grasp(env, est, obs0.joint_pos.copy())
    off0, rot0, tp_g = rel_pose()
    state["ref"] = (off0, rot0)
    grasp = dict(status=gres.status, jaw_holding_at_lift=bool(gres.jaw_holding_at_lift),
                 gripper_at_lift=float(gres.gripper_at_lift), step=state["step"])

    # 2. Tip-planted pivot to vertical.
    state["phase"] = "pivot"
    cfg = PlaceConfig()
    res = PlaceResult()
    m = _Mover(env, res, cfg, state["step"], None, 1)
    m.q_cur = env.data.qpos[:6].copy()
    held = B._est_to_held(m.q_cur, est)
    a_w = held.axis_world(m.q_cur)
    part = env.task.part("small_bolt").part
    _, tr_g = env.part_pose("small_bolt")
    tip_w = (tp_g - base_w) + tr_g[:, 0] * part.tip_x  # base frame
    p_c, r_c = fk_tool0(m.q_cur)
    t_off = np.linalg.inv(r_c) @ (tip_w - p_c)
    ang = float(np.arccos(np.clip(a_w[2], -1, 1)))
    ax = np.cross(a_w, [0.0, 0.0, 1.0])
    ax /= np.linalg.norm(ax)
    pivot = dict(angle_deg=float(np.degrees(ang)), chunks=[], move_failed=None)
    for i, frac in enumerate(np.linspace(1 / args.chunks, 1.0, args.chunks)):
        r_goal = R.from_rotvec(ax * ang * frac).as_matrix() @ r_c
        p_goal = tip_w - r_goal @ t_off + np.array([0.0, 0.0, 0.004])
        qg, ep, er = solve_tool0_ik(p_goal, r_goal, m.q_cur)
        ok, why = m.move_to(qg, 0.0, cfg.rotate_max_step_rad, settle=2)
        pivot["chunks"].append(dict(frac=float(frac), ok=bool(ok), reason=why,
                                    ik_pos_err_mm=float(ep * 1000), drift_m=trace[-1]["drift_m"],
                                    step=state["step"]))
        if not ok:
            pivot["move_failed"] = why
            break

    # 3. Carry to pre-insertion hover above the TRUE bore (no descent/release).
    state["phase"] = "carry"
    seat = np.asarray(env.seats["bore_m16"].xy, dtype=float)
    p_c, r_c = fk_tool0(m.q_cur)
    # Aim the policy-tracked bolt tip (not tool0) at the hover point above the bore.
    tip_goal = np.array([seat[0], seat[1], TABLE_Z + BLOCK_TOP_LOCAL_Z + HOVER_ABOVE_TOP_M])
    kps = held.keypoints_tool0
    tip_tool0 = kps["tip"] if "tip" in kps else min(kps.values(), key=lambda k: float((r_c @ k)[2]))
    p_above = tip_goal - r_c @ np.asarray(tip_tool0)
    qg, ep, er = solve_tool0_ik(p_above, r_c, m.q_cur)
    ok_c, why_c = m.move_to(qg, 0.0, cfg.transit_max_step_rad, settle=4)
    p_end, _ = fk_tool0(env.data.qpos[:6].copy())
    tp_end, tr_end = env.part_pose("small_bolt")
    tip_end = (tp_end - base_w) + tr_end[:, 0] * part.tip_x

    drifts = [r["drift_m"] for r in trace if r["drift_m"] is not None]
    first_bad = next((r for r in trace if r["drift_m"] is not None and r["drift_m"] > DRIFT_THR_M), None)
    summary = dict(
        seed=args.seed, run_utc=stamp, safety_stop_mode="enforce",
        grasp=grasp, pivot=pivot,
        carry=dict(ok=bool(ok_c), reason=why_c, ik_pos_err_mm=float(ep * 1000),
                   tool0_end=p_end.tolist(), hover_goal_tool0=p_above.tolist(), tip_goal=tip_goal.tolist()),
        tip_end_base=tip_end.tolist(),
        tip_xy_dist_to_bore_m=float(np.linalg.norm(tip_end[:2] - seat)),
        tip_height_above_block_top_m=float(tip_end[2] - (TABLE_Z + BLOCK_TOP_LOCAL_Z)),
        world_minus_base=base_w.tolist(),
        true_bore_xy=seat.tolist(),
        part_end_xyz=tp_end.tolist(), part_end_axis=tr_end[:, 0].tolist(),
        part_end_xy_dist_to_bore_m=float(np.linalg.norm(tp_end[:2] - seat)),
        max_drift_m=max(drifts) if drifts else None,
        final_drift_m=drifts[-1] if drifts else None,
        first_over_threshold=(dict(step=first_bad["step"], phase=first_bad["phase"],
                                   drift_m=first_bad["drift_m"]) if first_bad else None),
        drift_threshold_m=DRIFT_THR_M,
        max_tcp_force_n=max(r["tcp_force_n"] for r in trace),
        protective_stop_steps=sum(1 for r in trace if r["stop"]),
        total_steps=state["step"],
        verdict="PASS" if (drifts and max(drifts) <= DRIFT_THR_M and ok_c) else "FAIL",
    )
    (out / "trace.json").write_text(json.dumps(dict(summary=summary, trace=trace), indent=1))

    # Chart: drift vs step with threshold + phase bands; xy path vs true bore.
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6))
    st = [r["step"] for r in trace]
    dr = [np.nan if r["drift_m"] is None else 1000 * r["drift_m"] for r in trace]
    colors = dict(grasp="#dddddd", pivot="#ffe0b3", carry="#cfe8ff")
    for ph in ("grasp", "pivot", "carry"):
        s = [r["step"] for r in trace if r["phase"] == ph]
        if s:
            a1.axvspan(min(s), max(s), color=colors[ph], alpha=0.8, label=ph)
    a1.plot(st, dr, "k-", lw=1.5, label="part-tool0 drift")
    a1.axhline(1000 * DRIFT_THR_M, color="r", ls="--", label="5 mm pass threshold")
    a1.set_yscale("symlog", linthresh=5)
    a1.set_xlabel("env step")
    a1.set_ylabel("drift (mm, symlog)")
    a1.set_title(f"seed {args.seed} | {stamp} | max drift {1000*summary['max_drift_m']:.1f} mm -> {summary['verdict']}")
    a1.legend(fontsize=8, loc="upper left")
    xy = np.array([r["part_xyz"][:2] for r in trace])
    a2.plot(xy[:, 0], xy[:, 1], "-", color="0.4", lw=1, label="true bolt path")
    a2.plot(*xy[0], "go", label="bolt start")
    a2.plot(*tp_end[:2], "rx", ms=10, mew=2, label="bolt end")
    a2.plot(*tip_end[:2], "m^", ms=9, label="bolt tip end")
    a2.plot(*seat, "b*", ms=14, label="true bore_m16")
    a2.plot(p_end[0], p_end[1], "b+", ms=10, label="tool0 end (hover)")
    a2.set_aspect("equal")
    a2.set_xlabel("x (m)")
    a2.set_ylabel("y (m)")
    a2.set_title(f"bolt tip {1000*summary['tip_xy_dist_to_bore_m']:.1f} mm (xy) from true bore, "
                 f"{1000*summary['tip_height_above_block_top_m']:.0f} mm above block top")
    a2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "drift_chart.png", dpi=120)

    # Video + keyframes: three policy renders tiled, labelled.
    import imageio.v2 as imageio

    def tile(imgs, row):
        views = [cv2.resize(imgs[k], (480, 270)) for k in ("left", "wrist", "right") if k in imgs]
        bar = np.full((64, 480 * len(views), 3), 20, np.uint8)
        d = "n/a (grasping)" if row["drift_m"] is None else f"{1000*row['drift_m']:.1f} mm"
        ok = row["drift_m"] is not None and row["drift_m"] <= DRIFT_THR_M
        cv2.putText(bar, f"seed {args.seed} | run {stamp} | step {row['step']} | phase {row['phase']}",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        col = (120, 255, 120) if ok else ((200, 200, 200) if row["drift_m"] is None else (255, 110, 110))
        cv2.putText(bar, f"part-tool drift {d} (pass <= 5 mm) | TCP force {row['tcp_force_n']:.1f} N | "
                    f"stop {row['stop']}", (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 1, cv2.LINE_AA)
        lab = np.hstack(views)
        for j, k in enumerate(("left", "wrist", "right")):
            cv2.putText(lab, k, (480 * j + 8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1, cv2.LINE_AA)
        return np.vstack([bar, lab])

    vid = out / f"oracle_carry_s{args.seed}.mp4"
    w = imageio.get_writer(vid, fps=15, codec="libx264", pixelformat="yuv420p", macro_block_size=8)
    tiles = []
    for imgs, row in frames:
        t = tile(imgs, row)
        tiles.append((t, row))
        w.append_data(t)
    w.close()
    key = {}
    for t, row in tiles:
        if row["phase"] == "grasp":
            key["1_grasp_lift"] = t
        if row["phase"] == "pivot" and "2_pivot_start" not in key:
            key["2_pivot_start"] = t
        if row["phase"] == "pivot":
            key["3_pivot_end"] = t
        if row["phase"] == "carry":
            key["4_carry_end_hover"] = t
    for k, t in key.items():
        cv2.imwrite(str(out / "keyframes" / f"{k}.png"), cv2.cvtColor(t, cv2.COLOR_RGB2BGR))
    sheet = np.vstack([key[k] for k in sorted(key)])
    cv2.imwrite(str(out / "keyframes_sheet.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))

    print(json.dumps(summary, indent=1))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
