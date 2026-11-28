from base64 import b64encode
from io import BytesIO
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
from PIL import Image

from tools.demo_motion import Motion
from tools.episode_video import EpisodeVideo
from tools.record_demo import Pose, Scene, run_episode, save_demo


class LocalEngine:
    def __init__(self, env):
        self.env = env

    def post(self, path, body):
        from rc_engine.schema import parse_action

        env = self.env
        response = {"episode_id": "local", "done": False}
        if path == "/reset":
            obs = env.reset(body["seed"])
            response["observation"] = {"proprio": {"ee_quat": obs.ee_quat.tolist()}}
        else:
            assert body["episode_id"] == "local" and body["step"] == env.step_count
            parsed = parse_action(body["action"])
            assert all(np.max(np.abs(action.values)) <= 0.05 for action in parsed)
            for action in parsed:
                result = env.step(action)
                if result.done:
                    break
            response.update(done=result.done, success=result.success, score=result.score)
        return {**response, "step": env.step_count, "simulator_state": env.replay_snapshot()}


class RecorderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = Scene()
        cls.scene.env.render = False
        cls.engine = LocalEngine(cls.scene.env)
        cls.motion = Motion(cls.scene.model)

    def test_engine_scores_lying_bolt_and_library_replaces_seed(self):
        outcome, demo = run_episode(self.engine, self.scene, self.motion, seed=2)
        self.assertEqual(outcome["status"], "success")
        self.assertGreater(outcome["score"], 70)
        self.assertEqual(demo["start_state"], "lying")
        self.assertEqual(demo["waypoints"][0]["frame"], "part")
        self.assertEqual(demo["waypoints"][-1]["frame"], "seat")
        self.assertEqual(demo["waypoints"][-1]["gripper"], 1.0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "demos.json"
            save_demo(path, demo)
            save_demo(path, demo)
            self.assertEqual(json.loads(path.read_text()), {"schema_version": 1, "demos": [demo]})

    def test_skips_other_start_states(self):
        for seed in (0, 1, 6):
            with self.subTest(seed=seed):
                outcome, demo = run_episode(self.engine, self.scene, self.motion, seed)
                self.assertEqual(outcome["status"], "skipped")
                self.assertIsNone(demo)
                self.assertEqual(self.scene.env.step_count, 0)

    def test_rotated_frame_round_trip(self):
        rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        frame = Pose(np.array([1, 2, 0.03]), rotation)
        world = Pose(np.array([1, 3, 0.08]), np.eye(3))
        relative = world.relative_to(frame)
        np.testing.assert_allclose(relative.position, [1, 0, 0.05])
        np.testing.assert_allclose(relative.in_world(frame).position, world.position)
        np.testing.assert_allclose(relative.in_world(frame).rotation, world.rotation)


class VideoTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is optional")
    def test_video_appears_only_after_recording_finishes(self):
        image = b64encode((Path(__file__).parent / "sample_obs" / "wrist.jpg").read_bytes()).decode()
        reset = {"episode_id": "a" * 32, "observation": {"images": dict.fromkeys(("left", "wrist", "right"), image)},
                 "views": dict.fromkeys(("booth", "side", "orbit"), image), "step": 0}
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            with EpisodeVideo(directory, "bolt_to_tray", 2) as video:
                video(reset)
                first = (directory / "latest.jpg").read_bytes()
                with Image.open(BytesIO(first)) as jpg:
                    self.assertEqual(jpg.size, (960, 436))
                self.assertFalse(video.path.exists())
                video({**reset, "step": 4, "success": True, "done": True, "score": 100.0})
            self.assertNotEqual(first, (directory / "latest.jpg").read_bytes())
            self.assertGreater(video.path.stat().st_size, 0)
            self.assertFalse(video.partial.exists())
