import unittest

from rc_engine.schema import JointDelta
from rc_engine.tasks import variation
from rc_engine.tasks.tabletop import HOLD_STEPS

from .evaluate import PROFILES, class_actions
from .tasks import LiftEnv, load_curriculum


class CurriculumTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog, cls.tasks = load_curriculum()

    def test_profile_ladder_and_catalog(self):
        self.assertEqual(len(self.tasks), 5)
        none, public, mock = [variation.profile_named(name) for name in PROFILES.values()]
        for key in ("camera_pos_m", "fixture_yaw_deg", "clutter_max"):
            self.assertLess(getattr(none, key), getattr(public, key))
            self.assertLess(getattr(public, key), getattr(mock, key))

    def test_elevated_without_grasp_does_not_complete_pick(self):
        env = self.catalog.make("curriculum_screw_pick")
        self.addCleanup(env.close)
        self.assertIsInstance(env, LiftEnv)
        env.render = False
        env.reset(0, {"profile": "nominal"})
        name = env.task.goals[0].part
        pos, _ = env.part_pose(name)
        pos[2] += env.height + 0.01
        env._set_part(env.data, name, pos, env.data.xquat[env.part_body[name]].copy())
        env._refresh_scene_kinematics()
        evaluation = env.evaluate()
        self.assertTrue(evaluation.goals[0].pose_ok)
        self.assertFalse(evaluation.success_now)
        self.assertEqual(evaluation.doneness, 0.0)
        for _ in range(HOLD_STEPS):
            self.assertFalse(env.step(JointDelta((0.0,) * 6, 1.0)).success)

    def test_policy_observation_has_no_privileged_state(self):
        env = self.catalog.make("curriculum_screw_to_tray")
        self.addCleanup(env.close)
        env.render = False
        obs = env.reset(0, {"profile": "nominal"})
        requests = []

        class Policy:
            def act(self, request):
                requests.append(request)
                return {"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}

        actions = class_actions(env, obs, Policy())
        self.addCleanup(actions.close)
        action = next(actions)
        actions.send(env.step(action).obs)
        self.assertEqual([r["step"] for r in requests], [0, 1])
        self.assertEqual(requests[0]["episode_id"], requests[1]["episode_id"])
        self.assertEqual(set(requests[0]), {"schema_version", "episode_id", "step", "task_id",
                                            "instruction", "images", "goal", "proprio"})
        self.assertEqual(set(requests[0]["goal"]), {"left", "right", "wrist"})


if __name__ == "__main__":
    unittest.main()
