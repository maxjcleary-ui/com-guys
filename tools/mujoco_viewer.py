"""Open the Reality Check scene in MuJoCo's interactive viewer (robot, gripper, fixture, parts, room).

    cd <reality-check-contestants>/engine && uv sync
    PYTHONPATH=. DISPLAY=:0 .venv/bin/python <com-guys>/tools/mujoco_viewer.py [--task bolt_to_tray] [--seed 0] [--room real_cell]

The scene is the engine's own model after /reset for that task and seed. Use the viewer's
Control panel sliders to drive the arm and gripper actuators. Not part of the submission.
"""
import argparse
import os

os.environ.setdefault("MUJOCO_GL", "glfw")

import mujoco.viewer  # noqa: E402
from rc_engine.tasks.tabletop import TabletopEnv  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="bolt_to_tray")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--room", default=None, help="e.g. real_cell; default: drawn by the seed")
args = parser.parse_args()

env = TabletopEnv(args.task)
env.render = False
env.reset(args.seed, {"room": args.room} if args.room else None)
print(f"{args.task} seed {args.seed}: nbody={env.model.nbody} nu={env.model.nu}", flush=True)
mujoco.viewer.launch(env.model, env.data)
