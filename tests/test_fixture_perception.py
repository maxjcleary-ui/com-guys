import math
import unittest

import cv2
import numpy as np

from policy.fixture_perception import (
    FixtureEstimate, _cameras, _fit_fixture, _fixture_mask, _has_open_centre, _part_proposals,
)
from policy.kin import Arm, HOME_Q, TABLE_Z


class FixturePerceptionTest(unittest.TestCase):
    def test_seat_offsets_and_hex_normal_follow_fixture_pose(self):
        fixture = FixtureEstimate(np.array([0.6, 0.0]), -math.pi / 2, 1.0)
        np.testing.assert_allclose(fixture.bore_m16, (0.6035, -0.0072))
        np.testing.assert_allclose(fixture.hex_m30, (0.6775, -0.07735))
        self.assertAlmostEqual(fixture.pocket_yaw, 0.0)

    def test_fit_uses_both_side_silhouettes(self):
        cameras = _cameras(Arm(), HOME_Q)
        pose = np.array([0.610, -0.008, math.radians(-86)])
        images = {}
        for view, camera in cameras.items():
            image = np.zeros((360, 640, 3), np.uint8)
            mask = cv2.resize(_fixture_mask(camera, pose), (640, 360), interpolation=cv2.INTER_NEAREST)
            image[mask != 0] = (220, 190, 36)
            images[view] = image
        fit = _fit_fixture(cameras, images, images)
        self.assertIsNotNone(fit)
        np.testing.assert_allclose(fit.xy, pose[:2], atol=0.006)
        self.assertAlmostEqual(fit.yaw, pose[2], delta=math.radians(2))
        blank = {**images, "right": np.zeros_like(images["right"])}
        self.assertIsNone(_fit_fixture(cameras, blank, blank))

    def test_washer_ring_is_not_classified_as_leaning_bolt(self):
        camera = _cameras(Arm(), HOME_Q)["wrist"]
        fixture = FixtureEstimate(np.array([0.6, 0.0]), -math.pi / 2, 1.0)
        centre = camera.project(np.array([0.60, -0.16, TABLE_Z + 0.014])).round().astype(int)
        y, x = np.mgrid[-8:9, -8:9]
        rr = x ** 2 + y ** 2
        mask = (rr >= 4 ** 2) & (rr <= 7 ** 2)
        ring = np.column_stack((x[mask], y[mask])) + centre
        solid = np.column_stack((x[rr <= 7 ** 2], y[rr <= 7 ** 2])) + centre
        self.assertTrue(_has_open_centre(ring))
        self.assertFalse(_has_open_centre(solid))
        self.assertEqual(list(_part_proposals(camera, ring, fixture)), [])
