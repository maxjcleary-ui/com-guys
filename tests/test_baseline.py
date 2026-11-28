import math
import unittest
from unittest.mock import Mock

import numpy as np

from policy.baseline import SIDE_CAMERAS, BaselinePolicy, MetalRegion, _match_part
from policy.kin import HOME_Q, SIDE_FOVY, TABLE_Z


class BaselineTest(unittest.TestCase):
    def test_stereo_requires_both_views_and_rejects_an_outlier(self):
        point = np.array([0.65, -0.32, TABLE_Z + 0.0025])
        focal = 180 / math.tan(math.radians(SIDE_FOVY / 2))

        def region(view, world, area):
            centre, rotation = SIDE_CAMERAS[view]
            ray = np.linalg.solve(rotation, world - centre)
            pixel = np.array([320, 180]) + focal * ray[:2] * [1, -1] / -ray[2]
            return MetalRegion(pixel, area, 85, view == "right")

        left = region("left", point, 400)
        right = region("right", point, 600)
        outlier = region("right", point + [0.2, 0.22, 0.2], 2100)
        self.assertIsNone(_match_part([left], []))
        self.assertIsNone(_match_part([left], [outlier]))
        xy, _, flat = _match_part([left], [outlier, right])
        self.assertTrue(flat)
        np.testing.assert_allclose(xy, point[:2], atol=1e-6)

    def test_washer_descent_rechecks_every_step_and_retreats_on_bad_feedback(self):
        for gap, opening, stage in [(0.025, 0.70, "washer_descent"), (0.0, 0.62, "washer_descent"),
                                    (0.05, 0.70, "approach")]:
            with self.subTest(gap=gap, opening=opening, stage=stage):
                policy = BaselinePolicy()
                policy.load()
                policy._episode = "test"
                policy.q = np.array(HOME_Q, dtype=float)
                policy.stage, policy.grip = "washer_descent", 0.70
                policy.pose = "flat"
                policy.debug = {}
                policy.held = policy.stuck = 0
                policy.retry_pending = policy.abort_after_retreat = False
                policy.awaiting_grasp = policy.grasp_verified = False
                pos, rot = policy.arm.ee(policy.q)
                policy.waypoints = [(pos, rot, 0.70, 0.012, 4, "washer_descent")]
                self.assertEqual(len(policy._drive(4)), 1)
                policy.stage = stage
                policy._safe_retreat = Mock()
                obs = {"episode_id": "test", "step": 2,
                       "proprio": {"joint_pos": policy.q + gap, "gripper": opening}}
                policy.act(obs)
                policy._safe_retreat.assert_called_once_with(
                    obs, "washer descent: joint or gripper tracking gap", retry=False
                )
