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
# Grip a standing bolt's shank this high above the table (shank spans head top to tip).
STAND_GRIP = .080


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
        return Part("bolt", np.r_[xy, TABLE_Z + STAND_GRIP], UP.copy(), "standing")
    if tilted is not None and tilted[2][2] < -.4:
        _, center, axis = tilted
        if not (.42 < center[0] < .88 and -.51 < center[1] < -.08):
            return lying
        return Part("bolt", center, axis, "leaning")
    return lying
