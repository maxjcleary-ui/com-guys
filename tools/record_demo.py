"""Record score-verified, object-relative bolt-to-tray demonstrations over HTTP."""

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import mujoco
import numpy as np

from .demo_motion import Motion

DEFAULT_ENGINE = "https://maxjcleary--rc-engine-engine.us-east.modal.run"
TASK = "bolt_to_tray"
WORLD_UP = np.array([0.0, 0.0, 1.0])


class Engine:
    def __init__(self, url):
        self.url = url.rstrip("/")

    def post(self, endpoint, payload):
        request = Request(self.url + endpoint, json.dumps(payload).encode(),
                          {"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=120) as response:
                return json.load(response)
        except HTTPError as exc:
            raise RuntimeError(f"{endpoint}: HTTP {exc.code}: {exc.read(1024).decode(errors='replace')}") from exc


@dataclass(frozen=True)
class Pose:
    position: np.ndarray
    rotation: np.ndarray

    def relative_to(self, frame):
        return Pose(frame.rotation.T @ (self.position - frame.position),
                    frame.rotation.T @ self.rotation)

    def in_world(self, frame):
        return Pose(frame.position + frame.rotation @ self.position,
                    frame.rotation @ self.rotation)

    def json(self):
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, self.rotation.flatten())
        return {"position_m": self.position.tolist(), "quaternion_wxyz": quat.tolist()}


@dataclass(frozen=True)
class Waypoint:
    name: str
    frame: str
    pose: Pose
    gripper: float
    settle_steps: int
    max_delta: float = 0.035

    def json(self):
        return {"name": self.name, "frame": self.frame, **self.pose.json(),
                "gripper": self.gripper, "settle_steps": self.settle_steps, "max_delta_rad": self.max_delta}


class Scene:
    def __init__(self):
        from rc_engine.tasks import builtin_catalog

        self.env = builtin_catalog().make(TASK)
        self.model = self.env.model  # The bolt is variant 0; other variants are skipped before decoding.
        self.data = mujoco.MjData(self.model)
        self.state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self.state_size = mujoco.mj_stateSize(self.model, self.state_spec)

    def frames(self, payload):
        from rc_engine.tasks.fixture import FIXTURE_SPEC, FixturePose, seats_for

        snapshot = payload.get("simulator_state")
        if not snapshot or snapshot.get("state_spec") != "mjSTATE_INTEGRATION":
            raise ValueError("this engine did not return a supported simulator_state")
        if snapshot["parts"] != ["bolt"]:
            return None, "not a bolt episode"
        state = np.asarray(snapshot["state"])
        if state.shape != (self.state_size,):
            raise ValueError("snapshot does not match the local model; match the engine's contestant-pack revision")
        mujoco.mj_setState(self.model, self.data, state, self.state_spec)
        mujoco.mj_kinematics(self.model, self.data)
        body = self.env.part_body["bolt"]
        part = Pose(self.data.xpos[body].copy(), self.data.xmat[body].reshape(3, 3).copy())
        if abs(part.rotation[2, 0]) > 0.25:
            return None, "bolt is not lying on its side"
        fpos = self.data.mocap_pos[self.env.fixture_mocap]
        w, x, y, z = self.data.mocap_quat[self.env.fixture_mocap]
        yaw = np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
        seat = seats_for(FIXTURE_SPEC, FixturePose(*fpos[:2], yaw))["tray"]
        c, s = np.cos(yaw), np.sin(yaw)
        tray = Pose(np.array([*seat.xy, seat.floor_z]), np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]))
        return {"part": part, "seat": tray}, None


def overhead(axis, reference):
    along = axis.copy()
    along[2] = 0.0
    along /= np.linalg.norm(along)
    if along @ reference < 0.0:
        along *= -1
    return np.column_stack((along, np.cross(-WORLD_UP, along), -WORLD_UP))


def waypoints(frames, initial_rotation):
    bolt, tray = frames["part"], frames["seat"]
    pick_rotation = overhead(bolt.rotation[:, 0], initial_rotation[:, 0])
    place_rotation = overhead(tray.rotation[:, 1], pick_rotation[:, 0])
    shaft = bolt.position - 0.015 * bolt.rotation[:, 0]
    grasp = shaft + 0.125 * WORLD_UP
    lift = grasp + 0.14 * WORLD_UP
    above_tray = tray.position + 0.285 * WORLD_UP
    drop = tray.position + 0.173 * WORLD_UP
    for name, frame, position, rotation, gripper, settle, speed in (
        ("approach", "part", lift, pick_rotation, 1.0, 8, 0.035),
        ("descend", "part", grasp, pick_rotation, 1.0, 12, 0.018),
        ("grasp", "part", grasp, pick_rotation, 0.0, 24, 0.018),
        ("lift", "part", lift, pick_rotation, 0.0, 8, 0.024),
        ("move_over_tray", "seat", above_tray, place_rotation, 0.0, 10, 0.030),
        ("lower", "seat", drop, place_rotation, 0.0, 12, 0.018),
        ("release", "seat", drop, place_rotation, 1.0, 32, 0.018),
        ("retreat", "seat", above_tray, place_rotation, 1.0, 32, 0.020),
    ):
        yield Waypoint(name, frame, Pose(position, rotation).relative_to(frames[frame]), gripper, settle, speed)


def run_episode(engine, scene, motion, seed, on_frame=None, *, frame_stride=16):
    result = engine.post("/reset", {"task_id": TASK, "seed": seed, "max_steps": 1200,
                                    "options": {"profile": "public"}})
    frames, skip = scene.frames(result)
    if skip:
        return {"seed": seed, "status": "skipped", "reason": skip}, None
    if on_frame:
        on_frame(result)
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, np.asarray(result["observation"]["proprio"]["ee_quat"]))
    recorded = []
    for waypoint in waypoints(frames, rotation.reshape(3, 3)):
        recorded.append(waypoint.json())
        pose = waypoint.pose.in_world(frames[waypoint.frame])
        q = np.asarray(result["simulator_state"]["target"])
        for chunk in motion.plan(q, pose.position, pose.rotation, waypoint.gripper,
                                 max_delta=waypoint.max_delta, settle_steps=waypoint.settle_steps):
            actions = chunk["actions"]
            for start in range(0, len(actions), frame_stride):
                action = {"type": "action_chunk", "actions": actions[start:start + frame_stride]}
                result = engine.post("/step", {"episode_id": result["episode_id"],
                                               "step": result["step"], "action": action})
                if on_frame:
                    on_frame(result)
                if result["done"]:
                    break
            if result["done"]:
                break
        if result["done"]:
            break
    outcome = {"seed": seed, "status": "success" if result["success"] else "failed",
               "steps": result["step"], "score": result["score"]}
    if result["success"]:
        return outcome, {"task": TASK, "seed": seed, "part": "bolt_m30x100", "start_state": "lying",
                         "seat": "tray", "score": result["score"], "waypoints": recorded}
    return outcome, None


def save_demo(path, demo):
    library = json.loads(path.read_text()) if path.exists() else {"schema_version": 1, "demos": []}
    if library.get("schema_version") != 1:
        raise ValueError(f"unsupported demo library schema: {path}")
    demos = library["demos"]
    demos[:] = [d for d in demos if (d["task"], d["seed"]) != (demo["task"], demo["seed"])]
    demos.append(demo)
    path.write_text(json.dumps(library, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-url", default=DEFAULT_ENGINE)
    parser.add_argument("--pack", type=Path, required=True, help="organizers' contestant-pack checkout")
    parser.add_argument("--seeds", type=int, nargs="+", default=[2, 4, 12])
    parser.add_argument("--library", type=Path, default=Path("demo_library.json"))
    parser.add_argument("--video-dir", type=Path, help="write a tiled MP4 for each attempted episode")
    parser.add_argument("--publish-viewer", action="store_true", help="publish live frames and MP4s to your Modal workspace")
    parser.add_argument("--frame-stride", type=int, choices=range(1, 17), default=4,
                        metavar="1..16", help="simulator steps between recorded frames (default: 4)")
    args = parser.parse_args()
    if args.publish_viewer and not args.video_dir:
        parser.error("--publish-viewer requires --video-dir")
    sys.path.insert(0, str(args.pack.resolve() / "engine"))
    engine, scene = Engine(args.engine_url), Scene()
    motion = Motion(scene.model)
    statuses = []
    for seed in args.seeds:
        capture = nullcontext()
        if args.video_dir:
            from .episode_video import EpisodeVideo

            capture = EpisodeVideo(args.video_dir, TASK, seed, publish=args.publish_viewer)
        with capture as video:
            outcome, demo = run_episode(engine, scene, motion, seed, video,
                                        frame_stride=args.frame_stride if video else 16)
            if demo:
                save_demo(args.library, demo)
        statuses.append(outcome["status"])
        print(json.dumps(outcome), flush=True)
    return 0 if "success" in statuses and "failed" not in statuses else 1


if __name__ == "__main__":
    raise SystemExit(main())
