import math
import unittest
from unittest.mock import patch

import numpy as np

from policy.baseline import TRAY_LOCAL, BaselinePolicy
from policy.fixture_perception import FixtureEstimate, SceneEstimate


class FixtureGoalTest(unittest.TestCase):
    def setUp(self):
        self.policy = BaselinePolicy()
        self.policy.load()
        self.policy.debug = {}

    def test_goal_xy_and_axis_come_from_fixture_pose(self):
        fixture = FixtureEstimate(np.array([0.610, -0.008]), math.radians(-86.0), 0.9)
        with patch("policy.fixture_perception.estimate_scene",
                   return_value=SceneEstimate(fixture, {})):
            out = self.policy._fixture_goal({})
        xy, axis = out
        expected = fixture.local_to_base(TRAY_LOCAL)
        np.testing.assert_allclose(xy, expected, atol=1e-9)
        # The placement yaw axis is the tray's long side (fixture local +y), unit length.
        np.testing.assert_allclose(np.linalg.norm(axis), 1.0, atol=1e-9)
        c, s = math.cos(fixture.yaw), math.sin(fixture.yaw)
        np.testing.assert_allclose(axis, (-s, c), atol=1e-9)
        self.assertEqual(self.policy.debug["fixture_iou"], 0.9)

    def test_goal_falls_back_when_fixture_fit_fails(self):
        with patch("policy.fixture_perception.estimate_scene",
                   return_value=SceneEstimate(None, {})):
            self.assertIsNone(self.policy._fixture_goal({}))

    def test_tray_local_is_inner_rectangle_centre(self):
        # fixture_v3.json: tray inner_x [-0.121, -0.026], inner_y [-0.111, 0.111]
        self.assertAlmostEqual(TRAY_LOCAL[0], 0.5 * (-0.121 - 0.026), places=6)
        self.assertAlmostEqual(TRAY_LOCAL[1], 0.0, places=6)

    def test_rotated_fixture_moves_seat_and_yaw_together(self):
        for yaw_deg in (-92.0, -86.0):
            fixture = FixtureEstimate(np.array([0.60, 0.02]), math.radians(yaw_deg), 0.9)
            with patch("policy.fixture_perception.estimate_scene",
                       return_value=SceneEstimate(fixture, {})):
                xy, axis = self.policy._fixture_goal({})
            # The seat sits fixture-local -x of the fixture centre (the tray side),
            # and the axis points along fixture-local +y.
            c, s = math.cos(fixture.yaw), math.sin(fixture.yaw)
            np.testing.assert_allclose(
                xy, fixture.xy + TRAY_LOCAL[0] * np.array([c, s]), atol=1e-9)
            np.testing.assert_allclose(axis, (-s, c), atol=1e-9)


if __name__ == "__main__":
    unittest.main()
