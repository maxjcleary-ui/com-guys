"""Debug aid only (not for reported numbers): run the modular policy in-process on a task and log
stage transitions with ground-truth part poses, so each failed seed can be blamed on a stage."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PACK = Path("/Users/christian/reality-check/reality-check-contestants")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="bolt_and_nut_to_fixture")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--task-file", type=Path, help="a tabletop task JSON instead of --task")
    args = parser.parse_args()
    sys.path[:0] = [str(ROOT), str(ROOT / "rc_sdk"), str(PACK / "engine"), str(ROOT / "tools")]
    os.environ.setdefault("MUJOCO_GL", "cgl")
    os.environ["RC_WEIGHTS_DIR"] = str(ROOT / "policy" / "modular")
    from rc_engine.tasks.tabletop import TabletopEnv, load_task_file
    import eval_modular
    from policy.modular import ModularPolicy

    class Logged(ModularPolicy):
        def act(self, observation):
            before = getattr(self, "stage", None)
            out = super().act(observation)
            if self.stage != before:
                poses = {}
                for name in env.part_body:
                    pos, rot = env.part_pose(name)
                    poses[name] = [round(float(v), 3) for v in pos] + [round(float(rot[2, 2]), 2)]
                grip = observation["proprio"]["gripper"]
                print(f"  step {observation['step']:4d} {before} -> {self.stage} kind={self.kind} "
                      f"grip={grip:.3f} {poses}", flush=True)
                bolt_name = next((n for n in env.part_body if "bolt" in n and "large" not in n), None)
                if self.kind == "bore" and self.stage in ("top_grasp", "close", "grasp_check", "extracted",
                                                          "lift_check", "place_tray", "release", "retreat") and bolt_name:
                    pts = env.bolt_points(bolt_name)
                    palm, _ = self.motion.palm(self.commanded)
                    est = getattr(self, "bolt_target", None)
                    head_dir = pts["head"] - pts["tip"]
                    head_dir /= np.linalg.norm(head_dir)
                    along = float((palm[:2] - pts["centre"][:2]) @ head_dir[:2] / max(np.linalg.norm(head_dir[:2]), 1e-6))
                    print(f"    [bolt] est centre={None if est is None else np.round(est[0][:2], 4)} "
                          f"est axis={None if est is None else np.round(est[1], 2)} truth centre="
                          f"{np.round(pts['centre'][:2], 4)} truth head dir={np.round(head_dir, 2)} "
                          f"palm along axis from centre (+head)={along:+.4f} width={grip:.3f} tip={np.round(pts['tip'], 3)} "
                          f"head={np.round(pts['head'], 3)} seat={[np.round(g.seat and env.seats[g.seat].xy, 3) for g in env.task.goals]}"
                          f" bore_refined={np.round(getattr(self, 'bore_refined', None), 3)}", flush=True)
                if self.kind == "nut" and self.stage in ("close", "release") and "nut" in env.part_body:
                    seat = env.seats["hex_m30"]
                    pos, rot = env.part_pose("nut")
                    nut_yaw = np.degrees(np.arctan2(rot[1, 0], rot[0, 0]))
                    palm, prot = self.motion.palm(self.commanded)
                    key = "top_grasp" if self.stage == "close" else "place_tray"
                    wp, wrot = self.waypoints[key]
                    print(f"    [{key}] waypoint xy={np.round(wp[:2], 4)} palm xy={np.round(palm[:2], 4)} "
                          f"nut xy={np.round(pos[:2], 4)} seat xy={np.round(seat.xy, 4)} "
                          f"palm yaw={np.degrees(np.arctan2(prot[1, 0], prot[0, 0])):.1f} nut yaw={nut_yaw:.1f} "
                          f"seat flat yaw={np.degrees(seat.flat_normal_yaw):.1f}", flush=True)
            return out

    env = TabletopEnv(load_task_file(args.task_file, default_visibility="hidden") if args.task_file else args.task)
    policy = Logged()
    policy.load()
    try:
        for seed in args.seeds:
            print(f"seed {seed}", flush=True)
            result = eval_modular.run_seed(env, policy, seed, args.steps)
            print("  instruction:", env.spec.sentence())
            ev = env.evaluate()
            for g in ev.goals:
                print(f"  goal {g.goal.part}->{g.goal.seat}: pose_ok={g.pose_ok} released={g.released} "
                      f"rest={g.at_rest} wrong={g.wrong_seat} met={g.met} dist={g.distance:.3f}")
                measures = env.goal_measures(g.goal)
                print("    measures:", None if measures is None else
                      [(m.label, round(float(m.err), 4), round(float(m.tol), 4)) for m in measures])
            print("  RESULT", json.dumps({k: result[k] for k in ("score", "goals_met", "decoys_clear",
                                                                  "end_reason", "steps", "clamped")}), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
