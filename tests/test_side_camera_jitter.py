import math
import unittest

import numpy as np

from policy.side_camera_find import (
    ROTATION_BOUND_RAD,
    TRANSLATION_BOUND_M,
    bounded_camera_jitter,
    coarse_find,
    nominal_side_cameras,
    perturb_camera,
    project,
    triangulate_midpoint,
)


class SideCameraJitterTests(unittest.TestCase):
    def test_unperturbed_triangulation_recovers_point(self):
        left, right = nominal_side_cameras()
        truth = np.array([0.035, -0.02, 0.045])
        uv_l = project(left, truth)
        uv_r = project(right, truth)
        estimate, residual = triangulate_midpoint(left, right, uv_l, uv_r)
        self.assertLess(np.linalg.norm(estimate - truth), 1e-8)
        self.assertLess(residual, 1e-8)

    def test_official_bounds_are_wired(self):
        self.assertAlmostEqual(TRANSLATION_BOUND_M, 0.015)
        self.assertAlmostEqual(ROTATION_BOUND_RAD, math.radians(1.5))

    def test_coarse_envelope_contains_representative_jittered_cases(self):
        nominal_l, nominal_r = nominal_side_cameras()
        rng = np.random.default_rng(417)
        worst_ratio = 0.0
        for _ in range(30):
            truth = np.array([
                rng.uniform(-0.09, 0.09),
                rng.uniform(-0.07, 0.07),
                rng.uniform(0.02, 0.08),
            ])
            lt, lr = bounded_camera_jitter(rng)
            rt, rr = bounded_camera_jitter(rng)
            actual_l = perturb_camera(nominal_l, lt, lr)
            actual_r = perturb_camera(nominal_r, rt, rr)
            uv_l = project(actual_l, truth) + rng.uniform(-0.7, 0.7, size=2)
            uv_r = project(actual_r, truth) + rng.uniform(-0.7, 0.7, size=2)
            result = coarse_find(nominal_l, nominal_r, uv_l, uv_r, samples=48, seed=731)
            error = float(np.linalg.norm(result["center"] - truth))
            worst_ratio = max(worst_ratio, error / result["radius_m"])
            self.assertLessEqual(error, result["radius_m"], f"truth outside envelope: {result}")
        self.assertLess(worst_ratio, 1.0)

    def test_envelope_is_coarse_not_precision(self):
        nominal_l, nominal_r = nominal_side_cameras()
        truth = np.array([0.02, 0.03, 0.04])
        result = coarse_find(nominal_l, nominal_r, project(nominal_l, truth), project(nominal_r, truth), samples=32, seed=731)
        self.assertGreater(result["radius_m"], 0.01)
        self.assertLess(result["radius_m"], 0.09)
        self.assertEqual(result["jitter_bounds"]["translation_m"], 0.015)


if __name__ == "__main__":
    unittest.main()
