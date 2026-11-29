"""Focused stage tests for bolt_and_nut_to_fixture using simulator ground truth
as a diagnostic oracle.

Separates: perception error (est vs true part/fixture/seat poses), grasp and
reorientation error (held-part tracking), target transform error (seat xy),
and insertion-control error (does the release land the part in the seat when
the target is exactly right).

Usage:
  PYTHONPATH=. python -u tools/stage_test_fixture.py --stage bolt_bore --seeds 0 \
      --weights ~/weights --output ~/runs/stage_bolt --mode oracle|refined
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

from policy.wrist_kinematics import TABLE_Z
from policy.fixture_place import PlaceConfig
from policy.fixture_scene import fit_fixture, BLOCK_TOP_Z_LOCAL, HEX_M30_FLOOR_Z_LOCAL
from rc_engine.tasks.tabletop import TabletopEnv


def overlay(img, cam_model=None):
    return img


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["bolt_bore", "nut_pocket", "survey"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--weights", default="/home/ubuntu/weights")
    ap.add_argument("--output", required=True)
    ap.add_argument("--mode", choices=["oracle", "refined"], default="oracle")
    args = ap.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    # Import torch-dependent policy bits before MuJoCo env creation is done via
    # benchmark module import order below (models first).
    from policy.wrist_active_stereo import LocalVisionModels
    from tools import benchmark_fixture_stage as B

    models = LocalVisionModels(args.weights)
    recs = []
    for seed in args.seeds:
        env = TabletopEnv("bolt_and_nut_to_fixture")
        obs0 = env.reset(seed=seed)
        gf = env.episode_goal.frames()
        fixture = fit_fixture({v: obs0.images[v] for v in ("left", "right")},
                              {v: gf[v] for v in ("left", "right")})
        true_seats = {sid: np.asarray(s.xy) for sid, s in env.seats.items()}
        true = dict(fixture_xy=true_seats["bore_m16"] - np.array([0.007, 0.0]),
                    bore_m16=true_seats["bore_m16"].tolist(),
                    hex_m30=true_seats["hex_m30"].tolist(),
                    parts={n: env.part_pose(n)[0].tolist() for n in env.part_body})
        for g in env.task.goals:
            tp = env.task.part(g.part)
            true.setdefault("goals", []).append(dict(part=g.part, seat=g.seat))
        est = dict(fixture_xy=fixture.xy.tolist(), fixture_yaw=fixture.yaw,
                   bore_m16=fixture.bore_m16.tolist(), hex_m30=fixture.hex_m30.tolist())
        errs = dict(
            bore_xy_err=float(np.linalg.norm(fixture.bore_m16 - np.asarray(true["bore_m16"]))),
            hex_xy_err=float(np.linalg.norm(fixture.hex_m30 - np.asarray(true["hex_m30"]))),
        )
        rec = dict(seed=seed, stage=args.stage, mode=args.mode, est=est, true=true,
                   errs=errs)
        print(f"s{seed} coarse bore_err={errs['bore_xy_err']*1000:.1f}mm "
              f"hex_err={errs['hex_xy_err']*1000:.1f}mm")

        rec_frames: list = []
        res_acc: list = []
        if args.stage in ("survey", "bolt_bore", "nut_pocket"):
            parts, q_cur, n, sstat, fixture, seats, cands = B._survey_parts(
                env, models, 0, fixture, obs0.joint_pos.copy(), rec_frames, res_acc)
            rec["survey"] = dict(status=sstat, n_seats=len(seats),
                                 seats=sorted(seats.keys()))
            if seats:
                for sid, xy in seats.items():
                    rec.setdefault("seat_err", {})[sid] = float(
                        np.linalg.norm(xy - true_seats[sid])) if sid in true_seats else None
            rec["parts_detected"] = {k: dict(xy=v["xy"].tolist(), ext_m=v["ext_m"],
                                             label=v.get("label"),
                                             est_ok=bool(v.get("est") and v["est"].accepted))
                                   for k, v in parts.items()}
            for k, v in parts.items():
                tp_ = env.part_pose(k)[0]
                rec["parts_detected"][k]["xy_err"] = float(
                    np.linalg.norm(np.asarray(v["xy"]) - tp_[:2]))
            print(f"s{seed} survey={sstat} seats={sorted(seats.keys())} "
                  f"seat_err={ {k: round(1000*e,1) for k,e in rec.get('seat_err',{}).items()} }")
            print("   parts:", {k: (round(1000*v["xy_err"],1), v["label"], v["est_ok"])
                                 for k, v in rec["parts_detected"].items()})
            # save annotated overlays of the detected candidates
            for tag, (im, _q) in cands and [] or []:  # cands carries per-view centroids
                pass
            for tag in ("pose1", "pose2"):
                imgs = [f for f in rec_frames if isinstance(f, dict) and "wrist" in f]
            if rec_frames:
                img = cv2.cvtColor(rec_frames[-1]["wrist"], cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(out / f"s{seed}_last_wrist.png"), img)

        if args.stage == "bolt_bore" and rec["survey"]["status"] == "ok":
            from policy.fixture_place import execute_place, HeldPart, PlaceResult, _Mover, reorient_axis_vertical
            from policy.wrist_grasp_executor import execute_safe_grasp

            pe = parts.get("small_bolt")
            assert pe is not None, "small_bolt not detected"
            est_r = pe.get("est")
            if est_r is not None and est_r.accepted:
                axis = est_r.axis_base
                center = est_r.center_base_m
                height = max(float(center[2] - TABLE_Z), 0.006)
            else:
                from policy.wrist_kinematics import wrist_camera_pose
                from policy.fixture_scene import plane_xy, _shape, _headward_axis
                cam = wrist_camera_pose(pe["qpos"])
                px = np.column_stack(np.nonzero(pe["mask"])[::-1]).astype(float)
                pts = plane_xy(cam, px, 0.012)
                centre, axes_, _dims = _shape(pts)
                axis = _headward_axis(pts, centre, axes_[:, 1])
                center = np.array([pe["xy"][0], pe["xy"][1], TABLE_Z + 0.012])
                height = 0.012
            rec["part_est"] = dict(center=center.tolist(), axis=axis.tolist())
            tp, tr = env.part_pose("small_bolt")
            rec["part_true"] = dict(center=tp.tolist(), axis=tr[:, 0].tolist())
            rec["part_est"]["center_err"] = float(np.linalg.norm(center[:2] - tp[:2]))
            estp = B._est_from_part("bolt", center, axis, height, half=0.030)
            steps = n
            gres = execute_safe_grasp(env, estp, q_cur, steps_already_used=steps,
                                      record_frames=rec_frames, record_stride=3)
            steps += gres.steps_used
            q_cur = B._last_q(env, q_cur)
            held = B._est_to_held(q_cur, estp)
            res = PlaceResult()
            mover = _Mover(env, res, cfg_p := PlaceConfig(), steps, rec_frames, 3)
            mover.q_cur = q_cur.copy()
            ok, reason = reorient_axis_vertical(mover, held, 0.0, cfg_p)
            steps += res.steps_used
            q_cur = B._last_q(env, q_cur)
            rec["grasp"] = dict(status=gres.status, jaw=gres.jaw_holding_at_lift,
                                reorient_ok=ok, axis_z=held.axis_world(q_cur)[2].tolist())
            print(f"s{seed} grasp={gres.status} reorient={ok} axis_z={rec['grasp']['axis_z']:.3f} "
                  f"center_err={1000*rec['part_est']['center_err']:.1f}mm")
            if ok:
                seat_xy = (np.asarray(true_seats["bore_m16"]) if args.mode == "oracle"
                           else seats.get("bore_m16", fixture.bore_m16))
                rec["target"] = seat_xy.tolist()
                pres = execute_place(env, q_cur, seat_xy=seat_xy, ref_z=TABLE_Z + BLOCK_TOP_Z_LOCAL,
                                     low_offset_m=-0.014, held=held,
                                     steps_already_used=steps, cfg=cfg_p,
                                     record_frames=rec_frames, record_stride=3)
                steps += pres.steps_used
                q_cur = B._last_q(env, q_cur)
                rec["place"] = dict(status=pres.status, detail=pres.detail,
                                    maxF=pres.max_tcp_force_n,
                                    stop=bool(env.protective_stop))
                ev_ = env.evaluate()
                gs = [g for g in ev_.goals if g.goal.part == "small_bolt"]
                goal0 = next(g for g in env.task.goals if g.part == "small_bolt")
                gm = env.goal_measures(goal0)
                rec["eval"] = dict(success=ev_.success_now, doneness=ev_.doneness,
                                   bolt=dict(dist=gs[0].distance, met=gs[0].met,
                                             wrong_seat=gs[0].wrong_seat,
                                             pose_ok=gs[0].pose_ok, released=gs[0].released,
                                             at_rest=gs[0].at_rest),
                                   measures=[dict(what=m.label, err=m.err, tol=m.tol) for m in (gm or [])])
                print(f"s{seed} place={pres.status} met={gs[0].met} dist={gs[0].distance:.3f} "
                      f"pose_ok={gs[0].pose_ok} released={gs[0].released} "
                      f"measures={[(m.label, round(m.err*1000,1), round(m.tol*1000,1)) for m in (gm or [])]}")
        recs.append(rec)
        env.close()

    (out / "stage_results.json").write_text(json.dumps(recs, indent=1, default=str))
    print("wrote", out / "stage_results.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
