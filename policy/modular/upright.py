"""Bolts that are not lying: standing on the head (shank up) or leaning on the head against the block.

The lying-bolt fit in `vision.localize_part` assumes the axis is level and needs both side cameras. Here a
vertical-cylinder hypothesis (allowed from the right camera alone) and the leaning hypothesis of
`bolt_skill.fit_bolt` compete with it on the same silhouettes; the best explanation wins.
"""

import cv2
import numpy as np
from scipy.optimize import minimize

from .bolt_skill import BOLTS, fit_bolt
from .motion import TABLE_Z
from .vision import Part, changed_part, cylinder

UP = np.array([0., 0., 1.])
# The tray bolt is the M30x100 unless a size is given.
DEFAULT_SIZE = 30


def stand_grip(size):
    """Grip a standing bolt's shank this high above the table (its upper part; 8 cm for the M30x100)."""
    _, length, head_height = BOLTS[size][:3]
    return head_height + .6 * length


def standing_points(xy, size):
    diameter, length, head_height, flats = BOLTS[size][:4]
    base = np.r_[xy, TABLE_Z]
    return [cylinder(base + .5 * head_height * UP, UP, flats / np.sqrt(3.), head_height),
            cylinder(base + (head_height + .5 * length) * UP, UP, .5 * diameter, length)]


def fit_standing(cameras, templates, size):
    right = templates[1]
    active = [t for t in templates if t is not None and t.area > right.area * .19]
    x, y, w, h = cv2.boundingRect(right.mask)
    origin = cameras[1].unproject(right.offset + [x + w / 2, y + h / 2], TABLE_Z + .06)

    def scores(p):
        points = standing_points(origin + p * .02, size)
        return [t.score(points) for t in active]

    def err(p):
        s = scores(p)
        return 1. - (s[-1] if len(s) == 1 else .4 * s[0] + .6 * s[1])

    fit = minimize(err, [0., 0.], method="Powell", bounds=[(-2, 2)] * 2, options={"maxiter": 8, "xtol": .02})
    return 1. - fit.fun, scores(fit.x), origin + fit.x * .02


def upright_bolt(cameras, current, goals, fixture, lying, size=DEFAULT_SIZE):
    """`lying` (the level fit, or None) unless a standing or leaning bolt explains the views better."""
    templates = [changed_part(cam, a, b) for cam, a, b in zip(cameras, current, goals)]
    right = templates[1]
    if right is None:
        return lying
    stand_score, stand_scores, xy = fit_standing(cameras, templates, size)
    left = [templates[0]] if templates[0] is not None else []
    tilted = fit_bolt(cameras, [left, None], right, size, fixture)
    tilted_score = tilted[0] if tilted is not None else 0.
    if stand_scores[-1] > .80 and min(stand_scores) > .65 and stand_score > tilted_score + .03:
        if not (.42 < xy[0] < .88 and -.51 < xy[1] < -.10):
            return lying
        return Part("bolt", np.r_[xy, TABLE_Z + stand_grip(size)], UP.copy(), "standing")
    if tilted is not None and tilted[2][2] < -.4:
        _, center, axis = tilted
        if not (.42 < center[0] < .88 and -.51 < center[1] < -.08):
            return lying
        return Part("bolt", center, axis, "leaning")
    return lying


def refine_standing(image, proprio, grasp, size=DEFAULT_SIZE):
    """The shank tip's xy from the wrist view: a bright disc at the tip's height.

    In a wrist patch at tip height the tip end is a true circle; the shank and head below it smear toward
    the camera, so that side of the surround is left out of the contrast.
    """
    from scipy.spatial.transform import Rotation

    from .vision import wrist_patch

    diameter, length, head_height = BOLTS[size][:3]
    tip = np.r_[grasp[:2], TABLE_Z + head_height + length]
    patch = wrist_patch(image, proprio, tip, tip[2])
    if patch is None:
        return None
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    rotation = Rotation.from_quat(proprio["ee_quat"], scalar_first=True).as_matrix()
    camera = (np.asarray(proprio["ee_pos"]) + rotation @ [-.1103, .014, -.0665])[:2]
    toward = camera - tip[:2]
    if np.linalg.norm(toward) < .01:
        return None
    toward = toward / np.linalg.norm(toward)
    r = 500 * diameter
    v, u = np.mgrid[-32:33, -32:33].astype(float)
    radius = np.hypot(u, v)
    back = u * toward[0] + v * toward[1] < .3 * r
    # The far half of the tip's rim, in log intensity: a shadow edge across the lit shank is weaker
    # in ratio than the tip's own rim, whether the tip is lit or in the gripper's shadow.
    inner = back & (radius >= r - 5) & (radius <= r - 1)
    outer = back & (radius >= r + 1) & (radius <= r + 5)
    kernel = inner.astype(np.float32) / inner.sum() - outer.astype(np.float32) / outer.sum()
    score = cv2.filter2D(np.log(gray + 8.), -1, kernel)
    roi = score[30:91, 30:91]
    _, peak, _, (j, i) = cv2.minMaxLoc(roi)
    if peak < .35:
        return None
    return np.r_[tip[:2] + [(j - 30) * .001, (i - 30) * .001], grasp[2]]
