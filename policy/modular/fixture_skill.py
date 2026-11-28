"""Metric nut silhouettes and hex-pocket targeting."""

import re

import cv2
import numpy as np
from scipy.optimize import minimize

from .motion import TABLE_Z
from .vision import CAMERAS, Camera, Template, decode, localize_fixture, yaw_matrix

NUTS = {
    24: (.036, .0215, (.07735, -.0825)),
    30: (.046, .0256, (.07735, .0775)),
    36: (.055, .031, (.07735, -.005)),
}
HEX_ANGLES = np.arange(6) * np.pi / 3 + np.pi / 6
HEX = np.column_stack((np.cos(HEX_ANGLES), np.sin(HEX_ANGLES))) / np.sqrt(3)
NUT_REQUEST = re.compile(
    r"\b(?:m(\d+)\s+)?nut\s+(?:in|into)\s+(?:(?:the|its|a)\s+)?(?:matching\s+)?hex(?:agonal)?\s+pocket\b"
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


def foreground(current, goal):
    gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY).astype(np.int16)
    bg = cv2.cvtColor(goal, cv2.COLOR_BGR2GRAY).astype(np.int16)
    mask = ((gray - bg > 16) & (current.max(axis=2) - current.min(axis=2) < 48) & (gray > 72))
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c for c in contours if 125 < cv2.contourArea(c) < 2600]


def nut_target(images, goal, size):
    cameras = [Camera(*args) for args in CAMERAS]
    current = [decode(images[cam.name]) for cam in cameras]
    goals = [decode(goal[cam.name]) for cam in cameras]
    if any(im is None or im.shape != (360, 640, 3) for im in current + goals):
        return None
    fixture = localize_fixture(cameras, goals)
    if fixture is None:
        return None
    masks = []
    goal_masks = []
    for camera, a, b in zip(cameras, current, goals):
        templates = []
        for contour in foreground(a, b):
            mask = np.zeros(a.shape[:2], np.uint8)
            cv2.drawContours(mask, [contour], -1, 1, cv2.FILLED)
            templates.append(Template(camera, mask, 24))
        masks.append(templates)
        goal_masks.append(foreground(b, a))
    best = None
    for metric in (size,) if size else NUTS:
        flats, thickness, local_seat = NUTS[metric]
        seat = fixture[:2] + yaw_matrix(fixture[2]) @ local_seat
        target = np.r_[seat, TABLE_Z + .115]
        if not any(
            np.linalg.norm(point - np.mean(contour[:, 0], axis=0)) < 29
            for camera, contours in zip(cameras, goal_masks)
            for point in camera.project(target[None, :]) for contour in contours
        ):
            continue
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
            if left > .50 and right > .61 and (best is None or score > best[0]):
                best = score, center, fit.x[2], target, fixture[2] + np.pi / 2, metric
    return None if best is None else best[1:]
