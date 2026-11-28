import unittest

from rc_engine.schema import JointDelta
from rc_engine.tasks import variation
from rc_engine.tasks.tabletop import HOLD_STEPS

from .evaluate import PROFILES, class_actions, run_episode
from .stress import KNOBS
from .tasks import LiftEnv, load_curriculum


class CurriculumTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog, cls.tasks = load_curriculum()

    def test_profile_ladder_and_catalog(self):
        self.assertEqual(len(self.tasks), 7)
        none, public, mock = [variation.profile_named(PROFILES[level]) for level in ("none", "public", "mock")]
        for key in ("camera_pos_m", "fixture_yaw_deg", "clutter_max"):
            self.assertLess(getattr(none, key), getattr(public, key))
            self.assertLess(getattr(public, key), getattr(mock, key))

    def test_hard_knobs_are_independent(self):
        self.addCleanup(load_curriculum)
        task = "curriculum_screw_to_tray"
        mock = variation.eval_profile()
        yaw_catalog, _ = load_curriculum(("yaw",))
        yaw = yaw_catalog.make(task)
        self.addCleanup(yaw.close)
        self.assertEqual(yaw.task.parts[0].spawn.poses, (("lying", 1.0),))
        self.assertGreater(yaw.task.parts[0].spawn.yaw_jitter, 3.0)
        self.assertEqual(variation.eval_profile(), mock)

        load_curriculum(("clutter",))
        clutter = variation.eval_profile()
        self.assertIn(task, clutter.clutter_parts)
        self.assertEqual(clutter.camera_pos_m, mock.camera_pos_m)
        load_curriculum(("visual",))
        visual = variation.eval_profile()
        self.assertGreater(visual.camera_pos_m, mock.camera_pos_m)
        self.assertEqual(visual.clutter_parts, mock.clutter_parts)

    def test_hard_two_screw_task_has_two_placements(self):
        catalog, _ = load_curriculum(("yaw", "posture"))
        task = "curriculum_two_screws_to_tray"
        env = catalog.make(task)
        self.addCleanup(env.close)
        row = run_episode(env, task, "hard", 0)
        self.assertTrue(row["success"])
        self.assertIsNone(row["failure"])
        self.assertEqual(set(row["part_stats"]), {"fastener", "second"})
        self.assertTrue(all(part["carried"] for part in row["part_stats"].values()))

    def test_oracle_trace_records_a_placement_failure_after_a_grasp(self):
        task = "curriculum_screw_insert"
        env = self.catalog.make(task)
        self.addCleanup(env.close)
        row = run_episode(env, task, "public", 3)
        self.assertFalse(row["success"])
        self.assertEqual(row["failure"], "misplace_or_misalign")
        self.assertTrue(row["part_stats"]["fastener"]["carried"])
        self.assertEqual(row["trace"][-1]["phase"], "retreat")

    def test_regrasp_lays_down_a_head_down_bolt_and_seats_it(self):
        self.addCleanup(load_curriculum)
        catalog, _ = load_curriculum(KNOBS)
        task = "curriculum_screw_insert"
        env = catalog.make(task)
        self.addCleanup(env.close)
        row = run_episode(env, task, "hard", 102, oracle_mode="open-release-regrasp")
        phases = {point["phase"]: point for point in row["trace"]}
        self.assertLess(row["part_stats"]["fastener"]["start_axis_z"], -0.9)
        self.assertEqual(phases["close"]["pads"], 2)
        self.assertLess(abs(phases["regrasp_retreat"]["axis"][2]), 0.45)
        self.assertEqual(phases["release"]["pads"], 0)
        self.assertTrue(row["success"])

    def test_regrasp_blocks_an_obstructed_side_lift(self):
        self.addCleanup(load_curriculum)
        catalog, _ = load_curriculum(KNOBS)
        task = "curriculum_screw_insert"
        env = catalog.make(task)
        self.addCleanup(env.close)
        row = run_episode(env, task, "hard", 107, oracle_mode="open-release-regrasp")
        self.assertEqual(row["failure"], "planner_blocked")
        self.assertIn("fixture_", row["detail"])
        self.assertEqual(row["trace"][-1]["phase"], "lift")
        self.assertIsNone(row["protective_stop"])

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
