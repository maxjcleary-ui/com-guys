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
POCKET_FLATS = {24: .041, 30: .051, 36: .060}
POCKET_CHAMFER = .004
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


def nut_target(images, goal, size):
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
    if metric_goal is None or (size and metric_goal != size):
        return None
    fits = fit_nuts(cameras, nut_templates(cameras, current, goals))
    candidate = fits.get(metric_goal)
    if candidate is None or max(f[0] for f in fits.values()) - candidate[0] > .03:
        return None
    _, center, yaw = candidate
    return center, yaw, targets[metric_goal], fixture[2] + np.pi / 2, metric_goal


def fit_nuts(cameras, masks):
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
            if left > .50 and right > .61 and (metric not in fits or score > fits[metric][0]):
                fits[metric] = score, center, fit.x[2]
    return fits


def hex_side_kernels(apothem, yaw):
    """Six unit-sum kernels, one per side of a hexagon (1 px = 1 mm) with flat normals at yaw + k * 60 deg."""
    radius = apothem * 2 / np.sqrt(3)
    half = int(np.ceil(radius)) + 3
    angles = yaw + np.pi / 6 + np.arange(7) * np.pi / 3
    corners = np.round((np.column_stack((np.cos(angles), np.sin(angles))) * radius + half) * 8).astype(np.int32)
    kernels = []
    for k in range(6):
        kernel = np.zeros((2 * half + 1, 2 * half + 1), np.float32)
        cv2.line(kernel, tuple(corners[k]), tuple(corners[k + 1]), 1., 2, cv2.LINE_8, 3)
        kernels.append(kernel / kernel.sum())
    return kernels


def fit_hex(patch, apothems, yaw_center, yaw_span, search, prior_sigma=None, robust=True):
    """Fit a hexagon outline to a 121 x 121 top-down wrist patch (1 mm/px, centre at index 60).

    Each side is scored on its own and a candidate is ranked by its third-weakest side, so a single long
    straight edge (a shadow, the block's rim, a finger) cannot outscore a real hexagon with 4+ visible sides.
    Return (dx, dy, yaw, score): the centre offset in metres from the patch centre and the yaw of a flat
    normal, or None. Detection only: no planning or control here."""
    gray = cv2.GaussianBlur(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32), (5, 5), 1.2)
    edges = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    low, high = 60 - search, 61 + search
    weight = 1.
    if prior_sigma:  # the patch is centred on the prior estimate: favour nearby candidates
        grid = np.arange(low, high) - 60.
        weight = np.exp(-(grid[:, None] ** 2 + grid[None, :] ** 2) / (2 * prior_sigma ** 2)).astype(np.float32)
    best = None
    for yaw in yaw_center + np.deg2rad(np.arange(-yaw_span, yaw_span + .1, 1.)):
        sides = np.zeros((6, high - low, high - low), np.float32)
        for apothem in apothems:
            for k, kernel in enumerate(hex_side_kernels(apothem, yaw)):
                sides[k] += cv2.filter2D(edges, -1, kernel, borderType=cv2.BORDER_CONSTANT)[low:high, low:high]
        score = (np.sort(sides, axis=0)[2] if robust else sides.mean(axis=0)) / len(apothems) * weight
        _, peak, _, (x, y) = cv2.minMaxLoc(score)
        if best is None or peak > best[3]:
            best = ((x + low - 60) * .001, (y + low - 60) * .001, yaw, peak)
    if best is None or best[3] < 2. * np.median(edges) + 2.:
        return None
    return best
