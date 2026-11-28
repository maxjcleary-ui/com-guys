"""Unit tests for offline wrist-camera kinematics, occlusion handling, and active-stereo fitting."""
from __future__ import annotations

import importlib.util
import unittest

import cv2
import numpy as np

from policy.wrist_active_stereo import (
    BOLT_PARAMS,
    OcclusionReport,
    _fit_bolt_active_stereo,
    _fit_washer_active_stereo,
    _render_bolt_mask_roi,
    _render_washer_mask_roi,
    detect_occlusion,
    visibility_aware_iou,
)
from policy.wrist_kinematics import (
    HOME_Q,
    IMAGE_SIZE,
    TABLE_Z,
    plan_inspection_poses,
    wrist_camera_pose,
)


def _full_bolt_mask(cam, center, axis):
    return _render_bolt_mask_roi(cam, center, axis, (0, 0, IMAGE_SIZE[0], IMAGE_SIZE[1]))


def _full_washer_mask(cam, center, normal):
    return _render_washer_mask_roi(cam, center, normal, (0, 0, IMAGE_SIZE[0], IMAGE_SIZE[1]))


def _make_occ_report(occluder_map):
    empty = np.zeros_like(occluder_map, dtype=bool)
    return OcclusionReport(
        occluder_map=occluder_map,
        fixture_map=occluder_map,
        gripper_map=empty,
        border_map=empty,
        occluded_boundary_frac=0.25 if occluder_map.any() else 0.0,
        fixture_touch_frac=0.25 if occluder_map.any() else 0.0,
        gripper_touch_frac=0.0,
        border_touch_frac=0.0,
        occluders=("fixture",) if occluder_map.any() else (),
        is_occluded=bool(occluder_map.any()),
        heavily_occluded=False,
    )


class WristActiveStereoUnitTests(unittest.TestCase):
    def test_inspection_plan_and_workspace_rejection(self):
        target = np.array([0.70, -0.25, TABLE_Z + 0.04])
        plan = plan_inspection_poses(target)
        self.assertTrue(plan.safe, plan.reason)
        self.assertGreater(plan.baseline_m, 0.15)
        self.assertGreater(plan.convergence_deg, 18.0)
        self.assertGreater(plan.min_gripper_clearance_m, 0.135)

        bad_plan = plan_inspection_poses(np.array([2.5, 0.0, TABLE_Z]))
        self.assertFalse(bad_plan.safe)

    def test_visibility_aware_iou_handles_occlusion(self):
        target = np.array([0.70, -0.25, TABLE_Z + 0.06])
        plan = plan_inspection_poses(target)
        axis = np.array([0.0, -0.5, -0.866])
        axis /= np.linalg.norm(axis)
        full = _full_bolt_mask(plan.cam1, target, axis)
        # Simulate cyan fixture occluding the top 35% of the bolt mask
        ys, xs = np.nonzero(full)
        y_cut = int(np.percentile(ys, 35))
        occ_map = np.zeros_like(full, dtype=bool)
        occ_map[:y_cut, :] = True
        obs_occluded = full & (~occ_map)
        # Symmetric IoU drops below 0.70, whereas visibility-aware IoU stays 1.0!
        sym_iou = np.count_nonzero(full & obs_occluded) / np.count_nonzero(full | obs_occluded)
        self.assertLess(sym_iou, 0.72)
        self.assertAlmostEqual(visibility_aware_iou(full, obs_occluded, occ_map), 1.0, places=6)

    def test_detect_occlusion_fixture_and_border(self):
        rgb = np.full((360, 640, 3), 80, dtype=np.uint8)
        # Draw cyan fixture block touching the top of a mask
        rgb[50:120, 260:380] = (70, 200, 240)
        mask = np.zeros((360, 640), dtype=bool)
        mask[120:170, 300:340] = True
        rep = detect_occlusion(rgb, mask)
        self.assertTrue(rep.is_occluded)
        self.assertIn("fixture", rep.occluders)
        self.assertGreater(rep.fixture_touch_frac, 0.10)

    def test_synthetic_active_stereo_bolt_unoccluded_and_occluded(self):
        target = np.array([0.68, -0.24, TABLE_Z + 0.060])
        plan = plan_inspection_poses(target)
        cams = {"pose1": plan.cam1, "pose2": plan.cam2}
        # Leaning bolt with top 25% occluded in pose1
        axis_gt = np.array([0.1, -0.48, -0.87])
        axis_gt /= np.linalg.norm(axis_gt)
        m1_full = _full_bolt_mask(plan.cam1, target, axis_gt)
        m2_full = _full_bolt_mask(plan.cam2, target, axis_gt)
        ys, _ = np.nonzero(m1_full)
        occ1 = np.zeros_like(m1_full, dtype=bool)
        occ1[: int(np.percentile(ys, 25)), :] = True
        masks = {"pose1": m1_full & (~occ1), "pose2": m2_full}
        occs = {"pose1": _make_occ_report(occ1), "pose2": _make_occ_report(np.zeros_like(occ1))}

        center, axis, vis_iou, reproj, plane_ang, ray_ang, _ = _fit_bolt_active_stereo(
            cams, masks, occs, target + np.array([0.02, -0.02, 0.0])
        )
        self.assertLess(np.linalg.norm(center - target) * 1000.0, 5.0)
        ang_err = np.rad2deg(np.arccos(np.clip(abs(np.dot(axis, axis_gt)), 0.0, 1.0)))
        self.assertLess(ang_err, 5.0)
        self.assertGreater(np.dot(axis, axis_gt), 0.9)  # signed direction tip->head
        self.assertGreater(vis_iou, 0.85)

    def test_synthetic_active_stereo_washer(self):
        target = np.array([0.72, -0.28, TABLE_Z + 0.0025])
        plan = plan_inspection_poses(target)
        cams = {"pose1": plan.cam1, "pose2": plan.cam2}
        normal = np.array([0.0, 0.0, 1.0])
        masks = {v: _full_washer_mask(cams[v], target, normal) for v in cams}
        occs = {v: _make_occ_report(np.zeros_like(masks[v])) for v in cams}
        center, _, vis_iou, reproj, ray_ang, _ = _fit_washer_active_stereo(cams, masks, occs)
        self.assertLess(np.linalg.norm(center - target) * 1000.0, 3.0)
        self.assertGreater(vis_iou, 0.85)


@unittest.skipUnless(importlib.util.find_spec("rc_engine"), "add reality-check-contestants/engine to PYTHONPATH")
class PublicEngineKinematicsTests(unittest.TestCase):
    def test_wrist_camera_fk_matches_mujoco(self):
        from rc_engine.cell import BASE_Z
        from rc_engine.schema import JointDelta
        from rc_engine.tasks.tabletop import TabletopEnv

        env = TabletopEnv("bolt_to_tray")
        env.render = False
        obs = env.reset(100)
        base_z = np.array([0.0, 0.0, BASE_Z])
        for _ in range(2):
            cam = wrist_camera_pose(obs.joint_pos)
            gt = env.data.camera("wrist")
            np.testing.assert_allclose(cam.center, gt.xpos - base_z, atol=1e-10)
            np.testing.assert_allclose(cam.rotation, gt.xmat.reshape(3, 3), atol=1e-10)
            obs = env.step(JointDelta(values=(0.02, -0.02, 0.02, -0.02, 0.01, -0.01), gripper=0.0)).obs


if __name__ == "__main__":
    unittest.main()
