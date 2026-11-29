"""Unit checks for the offline modular track."""

import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rc_sdk"))
from policy.modular import ModularPolicy, clears_fixture_at_bolt_grasp, overhead
from policy.modular.bolt_skill import bore_request
from policy.modular.fixture_skill import goal_nut_size, nut_request
from policy.modular.grounding import STACK, excluded_kinds, fixture_requests, tray_requests
from policy.modular.motion import FLANGE_SPEED, HOME_Q, Motion
from policy.modular.vision import Part, Scene


class ModularTests(unittest.TestCase):
    def test_tray_requests_parse_synonyms_and_distinct_destinations(self):
        self.assertEqual(
            tray_requests("seat the nut in its pocket, then deposit the m33 ring inside the catch basin"),
            [("washer", 33, None)],
        )
        self.assertEqual(tray_requests("put the m24 nut and washer into the bin"),
                         [("nut", 24, None), ("washer", None, None)])
        self.assertEqual(tray_requests("pick up the washer and put it in the tray"),
                         [("washer", None, None)])
        self.assertEqual(tray_requests("insert the bolt nearer the tray into the hole"), [])
        self.assertEqual(tray_requests("put the screw closest to the tray inside the bin"),
                         [("bolt", None, "closest to the tray")])
        self.assertEqual(tray_requests("leave the washer in the tray"), [])

    def test_grounding_generalises_destinations_exclusions_and_ellipsis(self):
        # Phrasings from the tune split only (heldout/hidden_gen/tune_*.json).
        self.assertEqual(tray_requests("move the bolt to the tray, then the nut."),
                         [("bolt", None, None), ("nut", None, None)])
        self.assertEqual(tray_requests("put the washer in the tray and leave the bolt where it is."),
                         [("washer", None, None)])
        self.assertEqual(excluded_kinds("put the washer in the tray and leave the bolt where it is."), {"bolt"})
        self.assertEqual(excluded_kinds("leave the washer in the tray"), set())
        self.assertEqual(fixture_requests("align the nut with its matching pocket in the fixture."), (0, None))
        self.assertEqual(fixture_requests("put the bolt into the bore that fits it."), (None, -2))
        self.assertEqual(fixture_requests("put the nut near the hex pocket"), (None, None))
        self.assertEqual(tray_requests("put the smaller part in the tray."), [(None, None, "smaller")])
        self.assertTrue(STACK.search("slide the washer over the upright bolt."))
        self.assertFalse(STACK.search("pick up the bolt and put it in the tray."))

    def test_bore_requests_select_metric_or_relative_bolt(self):
        self.assertEqual(bore_request("insert the m16x50 bolt into its matching bore"), 16)
        self.assertEqual(bore_request("seat the m24 × 70 screw inside its matching hole"), 24)
        self.assertEqual(bore_request("put the shorter of the two bolts in its hole"), 0)
        self.assertEqual(bore_request("move the screw closest to the tray into its hole"), -1)
        self.assertIsNone(bore_request("put the m24 bolt in the tray"))
        self.assertIsNone(bore_request("put the m20 bolt in its bore"))

    def test_nut_request_requires_a_matching_pocket_destination(self):
        self.assertEqual(nut_request("seat the nut in its matching hex pocket"), 0)
        self.assertEqual(nut_request("seat the m24 nut in its hex pocket"), 24)
        self.assertEqual(nut_request("seat the m36 nut in its hexagonal pocket"), 36)
        self.assertEqual(nut_request("deposit the m30 hex nut inside the matching hex socket"), 30)
        self.assertIsNone(nut_request("seat the m20 nut in its hex pocket"))
        self.assertIsNone(nut_request("put the nut in the tray"))
        self.assertIsNone(nut_request("put the nut near the hex pocket"))

    def test_goal_nut_size_rejects_ambiguous_and_conflicting_views(self):
        camera = type("Camera", (), {"project": lambda self, points: points[:, :2]})()
        targets = {24: np.array([0., 0., 0.]), 30: np.array([30., 0., 0.]),
                   36: np.array([60., 0., 0.])}
        point = lambda x: np.array([[[x, 0.]]])
        self.assertEqual(goal_nut_size([camera, camera], [[point(32)], []], targets), 30)
        self.assertIsNone(goal_nut_size([camera, camera], [[point(15)], []], targets))
        self.assertIsNone(goal_nut_size([camera, camera], [[point(31)], [point(59)]], targets))

    def test_waypoint_limits_and_inverse_kinematics(self):
        motion = Motion()
        start, orientation = motion.palm(HOME_Q)
        goal = start + [.08, -.14, -.21]
        target = motion.solve(HOME_Q, goal, overhead([1., 0., 0.], orientation[:, 0]))
        self.assertIsNotNone(target)
        np.testing.assert_allclose(motion.palm(target)[0], goal, atol=.0003)
        actions = motion.line(HOME_Q, target, 1.)
        self.assertIsNotNone(actions)
        q = HOME_Q.copy()
        for action in actions:
            change = np.array(action["values"])
            q += change
            self.assertTrue(motion.clear(q))
            self.assertLessEqual(motion.speeds(q, change)[0], FLANGE_SPEED)
            self.assertLessEqual(np.max(np.abs(change)), .05)
        np.testing.assert_allclose(q, target)
        unsafe = target.copy()
        unsafe[2] = 0.
        self.assertIsNone(motion.line(target, unsafe, 1.))

    def test_duplicate_step_does_not_apply_delta_twice(self):
        policy = ModularPolicy()
        scene = Scene(Part("bolt", np.array([.62, -.33, -.167]), np.array([1., 0., 0.])),
                      np.array([.61, .06, -.183]), np.array([1., 0., 0.]))
        with patch.dict(os.environ, {"RC_WEIGHTS_DIR": str(ROOT / "policy" / "modular")}):
            policy.load()
        obs = {"episode_id": "test", "step": 0, "instruction": "Put the bolt in the tray.",
               "images": {}, "goal": {}}
        with patch("policy.modular.perceive", return_value=scene) as perceive:
            action = policy.act(obs)
            self.assertEqual(action, policy.act(obs))
            policy.act({**obs, "step": len(action["actions"])})
            after_next = policy.commanded.copy()
            self.assertEqual(action, policy.act(obs))
            perceive.assert_called_once()
        self.assertGreater(np.max(np.abs(policy.commanded - HOME_Q)), .01)
        np.testing.assert_allclose(policy.commanded, after_next)

    def test_bolt_grasp_checks_open_fingers_against_fixture_block(self):
        scene = Scene(None, np.array([-.0735, 0., -.183]), np.array([0., 1., 0.]))
        along = np.array([0., 1., 0.])
        self.assertFalse(clears_fixture_at_bolt_grasp(scene, np.array([.16, 0., -.04]), overhead(along, along)))
        self.assertTrue(clears_fixture_at_bolt_grasp(scene, np.array([.24, 0., -.04]), overhead(along, along)))

    def test_rejects_tray_as_reference_not_destination(self):
        policy = ModularPolicy()
        with patch.dict(os.environ, {"RC_WEIGHTS_DIR": str(ROOT / "policy" / "modular")}):
            policy.load()
        obs = {"episode_id": "test", "step": 0,
               "instruction": "Insert the bolt nearer the tray into the hole, then seat the nut in its pocket."}
        with patch("policy.modular.perceive") as perceive:
            action = policy.act(obs)
            perceive.assert_not_called()
        self.assertTrue(all(a["values"] == [0.] * 6 for a in action["actions"]))


if __name__ == "__main__":
    unittest.main()
