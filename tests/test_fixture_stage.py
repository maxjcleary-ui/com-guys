"""Focused tests for the fixture stage: goal parsing, fixture fit, held-part
tracking, and release-pose geometry (no simulator required).
"""
import math

import numpy as np
import pytest

from policy.fixture_place import (
    HeldPart,
    PlaceConfig,
    _rotation_to_vertical,
)
from policy.fixture_scene import (
    BORE_M16_LOCAL,
    FixtureEstimate,
    HEX_M30_LOCAL,
    TRAY_CENTER_LOCAL,
    _headward_axis,
    plane_xy,
)
from policy.goals import Part, Seat, interpret
from policy.wrist_kinematics import HOME_Q, fk_tool0, nominal_side_cameras


# ---------------------------------------------------------------- goals.py

def test_interpret_bolt_to_tray():
    g = interpret("Pick up the bolt and place it in the tray.")
    assert [(p.part, p.seat) for p in g.placements] == [(Part.BOLT, Seat.TRAY)]
    assert g.skill_family == "pick_to_tray"


def test_interpret_fixture_two_goals_and_selectors():
    g = interpret("Insert the smaller bolt into the hole that matches its size, "
                  "then seat the nut in the hex pocket that matches its size.")
    assert len(g.placements) == 2
    bolt, nut = g.placements
    assert bolt.part == Part.BOLT and bolt.seat == Seat.HOLE and bolt.selector == "smallest"
    assert nut.part == Part.NUT and nut.seat == Seat.HEX_POCKET
    assert g.skill_family == "fixture_insertion"


def test_interpret_implied_seats():
    g = interpret("Seat the nut in its hex pocket and the smaller bolt in its hole.")
    assert g.placements[0].part == Part.NUT and g.placements[0].seat == Seat.HEX_POCKET
    assert g.placements[1].part == Part.BOLT and g.placements[1].seat == Seat.HOLE


def test_interpret_nearest_tray_selector():
    g = interpret("Insert the bolt nearer the tray into the hole that matches its size, "
                  "then seat the nut in the hex pocket that matches its size.")
    assert g.placements[0].selector == "nearest_tray"


# ------------------------------------------------------- FixtureEstimate

def test_fixture_estimate_seat_positions():
    fx = FixtureEstimate(np.array([0.594, 0.009]), -math.pi / 2, 0.9)
    # yaw=-90deg: local +x maps to world -y, local +y to world +x.
    tray = fx.tray_center
    assert tray.shape == (2,)
    # Tray centre is on the robot side (-x local -> +y world under -90 yaw).
    expected = fx.local_to_base(TRAY_CENTER_LOCAL)
    np.testing.assert_allclose(tray, expected)
    bore = fx.bore_m16
    np.testing.assert_allclose(bore, fx.local_to_base(BORE_M16_LOCAL))
    pocket = fx.hex_m30
    np.testing.assert_allclose(pocket, fx.local_to_base(HEX_M30_LOCAL))
    assert np.linalg.norm(bore - fx.xy) < 0.02  # bores sit inside the block
    assert np.linalg.norm(pocket - fx.xy) < 0.15
    assert abs(fx.pocket_yaw) < math.pi + 1e-9


def test_plane_xy_side_camera():
    cam = nominal_side_cameras()["left"]
    px = cam.project(np.array([0.6, 0.0, -0.187]))[None, :]
    xy = plane_xy(cam, px, 0.0)
    np.testing.assert_allclose(xy[0], [0.6, 0.0], atol=1e-6)


def test_headward_axis_sign():
    rng = np.random.default_rng(0)
    # Blob: wide head at +x end (wider perpendicular spread), narrow tip at -x.
    head = np.c_[rng.uniform(0.03, 0.05, 300), rng.uniform(-0.020, 0.020, 300)]
    shaft = np.c_[rng.uniform(-0.04, 0.03, 400), rng.uniform(-0.008, 0.008, 400)]
    pts = np.vstack((head, shaft))
    centre = pts.mean(axis=0)
    cov = np.cov(pts.T)
    _, axes = np.linalg.eigh(cov)
    long_axis = axes[:, 1]
    if long_axis[0] < 0:
        long_axis = -long_axis
    axis = _headward_axis(pts, centre, long_axis)
    assert axis[0] > 0.9  # headward = +x


# ------------------------------------------------------------- HeldPart

def test_held_part_rigid_tracking():
    q = HOME_Q.copy()
    p0, r0 = fk_tool0(q)
    axis = np.array([1.0, 0.0, 0.0])
    tip = p0 + r0 @ np.array([0.0, 0.0, -0.05])
    held = HeldPart.from_world(q, axis_world=axis, kind="bolt",
                               keypoints_world={"tip": tip})
    # Rotate: perturb joints; world axis tracks rigidly.
    q2 = q + np.array([0.3, -0.2, 0.1, 0.0, -0.4, 0.2])
    a_w = held.axis_world(q2)
    _, r2 = fk_tool0(q2)
    np.testing.assert_allclose(a_w, r2 @ (r0.T @ axis), atol=1e-9)
    tip_w = held.keypoint_world("tip", q2)
    p2, _ = fk_tool0(q2)
    np.testing.assert_allclose(tip_w, p2 + r2 @ (r0.T @ (tip - p0)), atol=1e-9)


def test_rotation_to_vertical():
    a = np.array([1.0, 0.0, 0.0])
    r = _rotation_to_vertical(a)
    np.testing.assert_allclose(r @ a, [0, 0, 1], atol=1e-9)
    a = np.array([0.3, -0.5, -0.8])  # pointing down: rotates the short way to +z
    a /= np.linalg.norm(a)
    r = _rotation_to_vertical(a)
    np.testing.assert_allclose(r @ a, [0, 0, 1], atol=1e-9)
    # Already vertical
    np.testing.assert_allclose(_rotation_to_vertical(np.array([0, 0, 1.0])), np.eye(3), atol=1e-9)


def test_place_config_defaults():
    cfg = PlaceConfig()
    assert cfg.step_budget == 1200
    assert cfg.descent_force_guard_n > 0
