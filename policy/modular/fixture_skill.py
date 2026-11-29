"""Metric nut silhouettes and hex-pocket targeting."""

import re

import cv2
import numpy as np
from scipy.optimize import minimize

from .motion import TABLE_Z
from .vision import matched
from .vision import CAMERAS, Camera, Template, decode, localize_fixture, yaw_matrix

NUTS = {
    24: (.036, .0215, (.07735, -.0825)),
    30: (.046, .0256, (.07735, .0775)),
    36: (.055, .031, (.07735, -.005)),
}
HEX_ANGLES = np.arange(6) * np.pi / 3 + np.pi / 6
HEX = np.column_stack((np.cos(HEX_ANGLES), np.sin(HEX_ANGLES))) / np.sqrt(3)
NUT_REQUEST = re.compile(
    r"\b(?:m(\d+)\s+)?(?:hex(?:agonal)?\s+)?nut\s+(?:in|inside|into|within)\s+"
    r"(?:(?:the|its|a)\s+)?(?:matching\s+)?(?:hex(?:agonal)?\s+(?:pocket|socket|recess)|pocket)\b"
)


def nut_request(instruction):
    match = NUT_REQUEST.search(instruction)
    if match is None:
        return None
    size = int(match[1]) if match[1] else 0
    return size if size == 0 or size in NUTS else None


def hex_prism(center, yaw, flats, thickness):
    xy = (flats * HEX) @ yaw_matrix(yaw).T + center[:2]
    return np.concatenate([np.column_stack((xy, np.full(6, center[2] + z)))
                           for z in (-thickness / 2, thickness / 2)])


def foreground(current, goal, min_area=125):
    current = matched(current, goal)
    gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY).astype(np.int16)
    bg = cv2.cvtColor(goal, cv2.COLOR_BGR2GRAY).astype(np.int16)
    mask = ((gray - bg > 16) & (current.max(axis=2) - current.min(axis=2) < 48) & (gray > 72))
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c for c in contours if min_area < cv2.contourArea(c) < 2600]


def goal_nut_size(cameras, masks, targets):
    votes = set()
    for camera, contours in zip(cameras, masks):
        if not contours:
            continue
        centers = [np.mean(c[:, 0], axis=0) for c in contours]
        errors = sorted((min(np.linalg.norm(camera.project(p[None])[0] - center)
                             for center in centers), size) for size, p in targets.items())
        if errors[0][0] < 16 and errors[1][0] - errors[0][0] > 9:
            votes.add(errors[0][1])
    return votes.pop() if len(votes) == 1 else None


def nut_templates(cameras, current, goals):
    masks = []
    for camera, a, b in zip(cameras, current, goals):
        templates = []
        for contour in foreground(a, b):
            mask = np.zeros(a.shape[:2], np.uint8)
            cv2.drawContours(mask, [contour], -1, 1, cv2.FILLED)
            templates.append(Template(camera, mask, 24))
        masks.append(templates)
    return masks


def nut_target(images, goal, size, require_goal=False):
    cameras = [Camera(*args) for args in CAMERAS]
    if any(cam.name not in images or cam.name not in goal for cam in cameras):
        return None
    current = [decode(images[cam.name]) for cam in cameras]
    goals = [decode(goal[cam.name]) for cam in cameras]
    if any(im is None or im.shape != (360, 640, 3) for im in current + goals):
        return None
    fixture = localize_fixture(cameras, goals)
    if fixture is None:
        return None
    goal_masks = [foreground(b, a, min_area=24) for a, b in zip(current, goals)]
    rotation = yaw_matrix(fixture[2])
    targets = {m: np.r_[fixture[:2] + rotation @ local, TABLE_Z + .115]
               for m, (_, _, local) in NUTS.items()}
    metric_goal = goal_nut_size(cameras, goal_masks, targets)
    if metric_goal is None and require_goal:
        return None
    if metric_goal is not None and size and metric_goal != size:
        return None
    masks = nut_templates(cameras, current, goals)
    fits = fit_nuts(cameras, masks)
    wanted = metric_goal or size
    if not fits and wanted:
        # A nut near the left image's edge can fall just under the strict left score; accept a weaker left view
        # only for the size the goal views (or the text) asked for, and only when that size is also the best relaxed fit.
        relaxed = fit_nuts(cameras, masks, left_min=.30, right_min=.60)
        if wanted in relaxed and max(f[0] for f in relaxed.values()) - relaxed[wanted][0] <= .03:
            fits = {wanted: relaxed[wanted]}
    if metric_goal is None:
        # No goal-view vote: the text's size, else the nut's own size (its matching pocket).
        metric_goal = size or (max(fits, key=lambda m: fits[m][0]) if fits else None)
        if metric_goal is None:
            return None
    candidate = fits.get(metric_goal)
    if candidate is None and not size and len(fits) == 1:
        # "The nut" with one nut on the table: the goal view sets its size; a silhouette size fit can be fooled
        # (a nut on its edge or partly hidden fits as another size). Its centre and yaw still locate it, and the
        # wrist camera refines it before the grasp.
        candidate = next(iter(fits.values()))
    if candidate is None or max(f[0] for f in fits.values()) - candidate[0] > .03:
        return None
    _, center, yaw = candidate
    return center, yaw, targets[metric_goal], fixture[2] + np.pi / 2, metric_goal


def fit_nuts(cameras, masks, left_min=.50, right_min=.61):
    fits = {}
    for metric, (flats, thickness, _) in NUTS.items():
        z = TABLE_Z + thickness / 2
        for template in masks[1]:
            x, y, w, h = cv2.boundingRect(template.mask)
            xy = cameras[1].unproject(template.offset + [x + w / 2, y + h / 2], z)
            if not (.43 < xy[0] < .91 and -.54 < xy[1] < .25):
                continue

            def evaluate(p, details=False):
                center = np.r_[xy + .03 * np.array(p[:2]), z]
                points = [hex_prism(center, p[2], flats, thickness)]
                right = template.score(points)
                left = max((t.score(points) for t in masks[0]), default=0.)
                score = .45 * left + .55 * right
                return (score, left, right, center) if details else -score

            starts = np.arange(3) * np.pi / 9
            fit = min((minimize(evaluate, [0., 0., yaw], method="Powell",
                                bounds=[(-1., 1.), (-1., 1.), (yaw - .27, yaw + .27)],
                                options={"maxiter": 9, "ftol": .002, "xtol": .015})
                       for yaw in starts), key=lambda f: f.fun)
            score, left, right, center = evaluate(fit.x, details=True)
            if left > left_min and right > right_min and (metric not in fits or score > fits[metric][0]):
                fits[metric] = score, center, fit.x[2]
    return fits
