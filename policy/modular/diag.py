"""One-line explanations of why side-camera perception found nothing (printed to the public-task log)."""

import numpy as np

from .bolt_skill import BOLTS, bolt_contours, fit_bolt
from .fixture_skill import NUTS, fit_nuts, foreground, goal_nut_size, nut_templates
from .motion import TABLE_Z
from .vision import CAMERAS, Camera, Template, decode, localize_fixture, yaw_matrix


def explain(images, goal):
    try:
        cameras = [Camera(*args) for args in CAMERAS]
        current = [decode(images[cam.name]) for cam in cameras]
        goals = [decode(goal[cam.name]) for cam in cameras]
        sizes = "img " + "/".join(str(len(images[c.name])) for c in cameras) + " goal " + "/".join(
            str(len(goal[c.name])) for c in cameras)
        fixture = localize_fixture(cameras, goals)
        if fixture is None:
            return sizes + " | fixture not fitted"
        rotation = yaw_matrix(fixture[2])
        parts = [sizes, "fixture %.3f,%.3f,%.0fdeg" % (fixture[0], fixture[1], np.degrees(fixture[2]))]
        goal_masks = [foreground(b, a, min_area=24) for a, b in zip(current, goals)]
        targets = {m: np.r_[fixture[:2] + rotation @ local, TABLE_Z + .115] for m, (_, _, local) in NUTS.items()}
        parts.append("goal blobs %d/%d metric_goal=%s" % (len(goal_masks[0]), len(goal_masks[1]),
                                                            goal_nut_size(cameras, goal_masks, targets)))
        nuts = fit_nuts(cameras, nut_templates(cameras, current, goals))
        parts.append("nut fits " + (",".join("m%d:%.2f" % (m, f[0]) for m, f in nuts.items()) or "none"))
        masks = []
        for camera, a, b in zip(cameras, current, goals):
            templates = []
            for contour in bolt_contours(a, b):
                mask = np.zeros(a.shape[:2], np.uint8)
                import cv2
                cv2.drawContours(mask, [contour], -1, 1, cv2.FILLED)
                templates.append(Template(camera, mask, 24))
            masks.append(templates)
        parts.append("bolt contours %d/%d" % (len(masks[0]), len(masks[1])))
        for right in masks[1][:4]:
            fits = {m: fit_bolt(cameras, masks, right, m, fixture) for m in BOLTS}
            parts.append("R%d:" % right.area + ",".join("m%d=%s" % (m, "-" if f is None else "%.2f" % f[0])
                                                          for m, f in fits.items()))
        return " | ".join(parts)
    except Exception as exc:  # diagnostics must never break the policy
        return "diag failed: %r" % (exc,)
