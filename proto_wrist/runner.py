"""Benchmark driver: run the closed-loop approach prototype on a live engine.

Posts to the engine's /reset and /step exactly like the judged policy runner
would, then measures the prototype's behavior. Ground truth (render_pose) is
logged for evidence only - it never feeds the controller.

Artifacts per run, under --out:
  frames/annotated_XXXX.jpg   wrist view with detection box + state overlay
  chart.png                   pose error and part-position error vs step
  contact_sheet.png           grid of the annotated frames
  metrics.json                per-step log + episode summary
  run.log                     text log
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

from . import kin
from .approach import ApproachController, Config, Measurement, Phase
from . import perceive

PART_KIND_BY_WORD = {"washer": "washer", "bolt": "bolt"}


def post(base, path, body, timeout=300):
    req = urllib.request.Request(
        base + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def annotate(bgr, det, info, step, est, truth):
    import cv2

    img = bgr.copy()
    if det is not None:
        x, y, w, h = det.bbox
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.drawMarker(img, (int(det.u), int(det.v)), (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
    lines = [f"step {step}  phase {info.phase.value}  att {info.attempts} lost {info.lost_count}",
             f"pos_err {info.pos_err_m if info.pos_err_m is not None else -1:.4f} m  streak {info.in_tol_streak}"]
    if est is not None:
        lines.append(f"est part ({est[0]:.3f},{est[1]:.3f},{est[2]:.3f})")
    if truth is not None:
        lines.append(f"gt  part ({truth[0]:.3f},{truth[1]:.3f},{truth[2]:.3f})")
    if info.note:
        lines.append(info.note)
    for i, s in enumerate(lines):
        cv2.putText(img, s, (8, 18 + 16 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
        cv2.putText(img, s, (8, 18 + 16 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
    return img


def gt_part_pos(resp):
    rp = resp.get("render_pose") or {}
    for name, val in (rp.get("bodies") or {}).items():
        if name.startswith("part_"):
            return name, np.array(val[:3])
    return None, None


def make_chart(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [r["step"] for r in rows]
    pos_err = [r["pos_err_m"] if r["pos_err_m"] is not None else np.nan for r in rows]
    meas_err = [r["meas_err_m"] if r["meas_err_m"] is not None else np.nan for r in rows]
    phases = [r["phase"] for r in rows]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(steps, pos_err, label="palm->pregrasp pos err (m)", color="tab:blue")
    ax.plot(steps, meas_err, label="part measurement err (m)", color="tab:orange")
    ax.axhline(0.008, ls="--", lw=0.8, color="tab:blue", alpha=0.5, label="in-tol 8 mm")
    colors = {"find": "0.8", "approach": "#cde", "act": "#fda", "check": "#cfc",
              "done": "#9e9", "abort": "#e99"}
    prev, start = phases[0], 0
    for i, p in enumerate(phases + ["end"]):
        if p != prev:
            ax.axvspan(steps[start], steps[i - 1] + 1, color=colors.get(prev, "0.9"), alpha=0.35)
            ax.text(steps[start], ax.get_ylim()[1] * 0.95, prev, fontsize=7, va="top")
            prev, start = p, i
    ax.set_xlabel("engine step")
    ax.set_ylabel("m")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=110)


def contact_sheet(frame_paths, out, cols=4, thumb=(320, 180)):
    from PIL import Image

    n = len(frame_paths)
    rows = (n + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb[0], rows * thumb[1]), "black")
    for i, p in enumerate(frame_paths):
        im = Image.open(p).resize(thumb)
        sheet.paste(im, ((i % cols) * thumb[0], (i // cols) * thumb[1]))
    sheet.save(out)


def run(args):
    import cv2  # noqa: F401  (lazy inside perceive; import check here for a clear error)

    out = Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    logf = open(out / "run.log", "w")

    def log(msg):
        print(msg)
        logf.write(msg + "\n")
        logf.flush()

    resp = post(args.engine, "/reset", {"task_id": args.task, "seed": args.seed})
    ep = resp["episode_id"]
    obs = resp["observation"]
    instruction = obs["instruction"].lower()
    kind = "washer" if "washer" in instruction else "bolt"
    log(f"episode {ep} seed={args.seed} instruction={obs['instruction']!r} kind={kind}")

    cfg = Config(kind=kind, standoff_m=args.standoff, grasp_clearance_m=args.clearance,
                 held_gripper_min=args.held_min)
    ctrl = ApproachController(cfg)

    rows = []
    saved_frames = []
    runner_state = {"last_part": None}
    step = 0
    disturbance_applied = 0
    t0 = time.time()
    max_steps = args.max_steps

    while step < max_steps and ctrl.phase not in (Phase.DONE, Phase.ABORT):
        obs = resp["observation"]
        q = np.array(obs["proprio"]["joint_pos"])
        gripper = obs["proprio"]["gripper"]
        wrist = perceive.decode_jpeg(obs["images"]["wrist"])

        det = perceive.detect_part(wrist, kind, prev_uv=ctrl._prev_uv)
        part_world = None
        raw_part_world = None
        reject_note = ""
        if det is not None:
            raw_part_world = perceive.part_world_from_detection(
                det, kind, kin.fk_camera(q), table_h=perceive.PART_TABLE_H[kind])
            part_world = raw_part_world
        if part_world is not None:
            # cross-view agreement: a table-fixed point must look partish in a
            # side view too (rejects specular highlights sliding with the arm)
            left = perceive.decode_jpeg(obs["images"]["left"])
            right = perceive.decode_jpeg(obs["images"]["right"])
            agree = (perceive.side_view_agrees(part_world, left, "left")
                     or perceive.side_view_agrees(part_world, right, "right"))
            # temporal consistency: the part cannot jump while untouched
            last = runner_state["last_part"]
            jump_ok = last is None or np.linalg.norm(part_world - last) < 0.06
            if not agree or not jump_ok:
                reject_note = f"rejected: agree={agree} jump={not jump_ok}"
                part_world = None
                ctrl._prev_uv = None  # drop the track so next frame re-detects globally
            else:
                runner_state["last_part"] = part_world
                ctrl._prev_uv = (det.u, det.v)
        # CHECK evidence: is the part still at its pre-grasp spot on the table?
        # A part riding in the gripper is much closer to the wrist camera and
        # appears far larger than a part at table distance, so gate by size.
        part_on_table = False
        if raw_part_world is not None and det is not None and ctrl._part_at_act is not None:
            if np.linalg.norm(raw_part_world - ctrl._part_at_act) < 0.05:
                cam_pos = kin.fk_camera(q)[:3, 3]
                dist = np.linalg.norm(cam_pos - ctrl._part_at_act)
                expected_px = kin.CAM_FY * perceive.PART_SIZE_M[kind] / max(dist, 0.05)
                part_on_table = det.major_px < 1.6 * expected_px
        meas = Measurement(part_world is not None, part_world, part_on_table)

        action, info = ctrl.step(q, gripper, meas)

        # optional scripted arm disturbance mid-approach (the part cannot be
        # teleported by the engine; kicking the arm away exercises the same
        # lost-track/re-servo recovery path plus detection re-acquisition)
        if args.disturb_step is not None and info.phase is Phase.APPROACH \
                and args.disturb_step <= step < args.disturb_step + args.disturb_len:
            action = {"type": "joint_delta", "values": [args.disturb_dq, 0, 0, 0, 0, args.disturb_dq],
                      "gripper": 1.0}
            disturbance_applied += 1
            info.note = (info.note + " " if info.note else "") + "DISTURBANCE"

        resp = post(args.engine, "/step",
                    {"episode_id": ep, "action": action, "render_pose": True})
        step = resp["step"]
        obs = resp["observation"]
        _, gt = gt_part_pos(resp)
        meas_err = float(np.linalg.norm(part_world - gt)) if part_world is not None and gt is not None else None
        rows.append({"step": step, "phase": info.phase.value, "note": info.note,
                     "pos_err_m": info.pos_err_m, "ang_err_rad": info.ang_err_rad,
                     "meas_err_m": meas_err, "gripper": gripper,
                     "est_part": part_world.tolist() if part_world is not None else None,
                     "gt_part": gt.tolist() if gt is not None else None,
                     "found": det is not None})
        if reject_note:
            rows[-1]["note"] = (rows[-1]["note"] + " " if rows[-1]["note"] else "") + reject_note
        if step % args.frame_every == 0 or info.note or reject_note or ctrl.phase in (Phase.DONE, Phase.ABORT):
            ann = annotate(wrist, det, info, step, part_world, gt)
            p = out / "frames" / f"annotated_{step:04d}.jpg"
            cv2.imwrite(str(p), ann)
            saved_frames.append(p)
        if step % 20 == 0:
            log(f"step {step} {info.phase.value} err={info.pos_err_m} note={info.note}")

    dt = time.time() - t0
    _, gt_final = gt_part_pos(resp)
    lifted = None
    if gt_final is not None:
        lifted = bool(gt_final[2] > 0.05)  # ground truth: part off the table
    summary = {
        "seed": args.seed, "task": args.task, "kind": kind, "final_phase": ctrl.phase.value,
        "attempts": ctrl.attempts, "lost_count": ctrl.lost_count, "steps": step,
        "wall_s": round(dt, 1), "steps_per_s": round(step / max(dt, 1e-9), 2),
        "disturbance_steps": disturbance_applied,
        "part_lifted_gt": lifted,
        "final_gripper": obs["proprio"]["gripper"],
        "episode_done": resp.get("done"), "episode_success": resp.get("success"),
        "converge_frames": cfg.converge_frames, "pos_tol_m": cfg.pos_tol_m,
    }
    json.dump({"summary": summary, "rows": rows}, open(out / "metrics.json", "w"), indent=1)
    make_chart(rows, out / "chart.png")
    contact_sheet([str(p) for p in saved_frames], out / "contact_sheet.png")
    log(f"SUMMARY {json.dumps(summary)}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="http://127.0.0.1:8091")
    ap.add_argument("--task", default="bolt_to_tray")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--standoff", type=float, default=0.14)
    ap.add_argument("--clearance", type=float, default=0.02)
    ap.add_argument("--held-min", type=float, default=0.04)
    ap.add_argument("--frame-every", type=int, default=8)
    ap.add_argument("--disturb-step", type=int, default=None)
    ap.add_argument("--disturb-len", type=int, default=6)
    ap.add_argument("--disturb-dq", type=float, default=0.05)
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
