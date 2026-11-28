"""Unit tests for flag-gated safe grasp executor chaining frozen Method A v3."""
from __future__ import annotations

import os
import unittest

import numpy as np

from policy.wrist_active_stereo import ActiveStereoEstimate
from policy.wrist_grasp_executor import (
    GraspConfig,
    is_wrist_grasp_enabled,
    plan_grasp_sequence,
)
from policy.wrist_kinematics import HOME_Q, TABLE_Z, fk_tool0


class WristGraspExecutorUnitTests(unittest.TestCase):
    def test_feature_flag_disabled_by_default(self):
        old = os.environ.pop("RC_ENABLE_WRIST_GRASP", None)
        try:
            self.assertFalse(is_wrist_grasp_enabled())
            self.assertTrue(is_wrist_grasp_enabled(True))
            self.assertFalse(is_wrist_grasp_enabled(False))
        finally:
            if old is not None:
                os.environ["RC_ENABLE_WRIST_GRASP"] = old

    def test_abstained_or_uncertain_pose_abstains_cleanly(self):
        est_abs = ActiveStereoEstimate(status="abstain_uncertain", kind="bolt")
        p1 = plan_grasp_sequence(est_abs, HOME_Q)
        self.assertFalse(p1.safe)
        self.assertIn("abstain", p1.status)

        est_noisy = ActiveStereoEstimate(
            status="ok",
            kind="bolt",
            center_base_m=np.array([0.55, 0.0, TABLE_Z + 0.02]),
            axis_base=np.array([1.0, 0.0, 0.0]),
            grasp_point_base_m=np.array([0.535, 0.0, TABLE_Z + 0.02]),
            center_std_m=0.025,
            axis_std_deg=5.0,
            visibility_iou=0.85,
        )
        p2 = plan_grasp_sequence(est_noisy, HOME_Q, GraspConfig(max_center_std_m=0.014))
        self.assertFalse(p2.safe)
        self.assertEqual(p2.status, "abstain_uncertain_center")

    def test_grasp_plan_all_pose_types_ik_and_alignment(self):
        cases = [
            ("washer", np.array([0.55, -0.05, TABLE_Z + 0.0025]), np.array([0.0, 0.0, 1.0]), np.array([0.55, -0.05, TABLE_Z + 0.0025]), "washer_lying"),
            ("bolt", np.array([0.55, 0.02, TABLE_Z + 0.019]), np.array([0.8, 0.6, 0.0]), np.array([0.538, 0.011, TABLE_Z + 0.019]), "bolt_lying"),
            ("bolt", np.array([0.52, -0.04, TABLE_Z + 0.059]), np.array([0.0, 0.0, -1.0]), np.array([0.52, -0.04, TABLE_Z + 0.074]), "bolt_standing"),
            ("bolt", np.array([0.54, 0.08, TABLE_Z + 0.055]), np.array([0.0, -0.5, -0.866]), np.array([0.54, 0.088, TABLE_Z + 0.068]), "bolt_leaning"),
        ]
        for kind, c, a, g, expected_type in cases:
            est = ActiveStereoEstimate(
                status="ok",
                kind=kind,
                center_base_m=c,
                axis_base=a / np.linalg.norm(a),
                grasp_point_base_m=g,
                center_std_m=0.005,
                axis_std_deg=2.0,
                visibility_iou=0.90,
            )
            plan = plan_grasp_sequence(est, HOME_Q)
            self.assertTrue(plan.safe, f"{expected_type} failed: {plan.reason}")
            self.assertEqual(plan.pose_type, expected_type)
            self.assertLess(plan.ik_pos_err_mm, 3.0)
            p_g, r_g = fk_tool0(plan.q_grasp)
            # Tool0 +Z must point straight down
            self.assertLess(r_g[2, 2], -0.98)
            # Lying bolt: jaw opening axis (tool0 X) must be perpendicular to bolt axis
            if expected_type == "bolt_lying":
                self.assertLess(abs(float(np.dot(r_g[:2, 0], a[:2] / np.linalg.norm(a[:2])))), 0.1)


if __name__ == "__main__":
    unittest.main()
