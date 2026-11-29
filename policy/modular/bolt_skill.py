"""Metric, directed bolt silhouettes for picking and bore targeting."""

import re

import cv2
import numpy as np
from scipy.optimize import minimize

from .fixture_skill import foreground, goal_nut_size
from .motion import TABLE_Z
from .vision import matched
from .vision import CAMERAS, Camera, Template, cylinder, decode, localize_fixture, wrist_patch, yaw_matrix

BOLTS = {
    16: (.016, .050, .010, .024, (.0072, .0035), .020),
    24: (.024, .070, .015, .036, (.0072, .0860), .028),
    30: (.030, .100, .0187, .046, (.0072, -.0825), .035),
}
BOLT_REQUEST = re.compile(
    r"\b(?:(?P<metric>m\d+)(?:\s*[x×]\s*\d+)?\s+(?:bolt|screw)"
    r"|(?P<relative>smaller|shorter|smallest|shortest)(?:\s+(?:bolt|screw)|\s+of the (?:two|three) (?:bolts|screws))"
    r"|(?P<large>larger|longer|bigger|largest|longest|biggest)(?:\s+(?:bolt|screw)|\s+of the (?:two|three) (?:bolts|screws))"
    r"|(?:bolt|screw)(?P<nearer>\s+(?:nearer|closer|closest to|nearest to) the tray)"
    r"|(?:bolt|screw)(?P<farther>\s+(?:farther|further|farthest|furthest) from the tray)"
    r"|(?P<only>(?:the|a)\s+(?:bolt|screw)))\b\s+"
    r"(?:in|inside|into|within)\s+(?:(?:its|the|a)\s+)?(?:matching\s+)?(?:hole|bore)\b"
)
# bore_request codes besides a metric size: 0 smallest, -1 nearest the tray, -2 largest, -3 the one moved in the
# goal pictures (a single bolt, or "the bolt"), -4 farthest from the tray.
SMALLEST, NEAREST_TRAY, LARGEST, GOAL_BOLT, FARTHEST_TRAY = 0, -1, -2, -3, -4


def bore_request(instruction):
    match = BOLT_REQUEST.search(instruction)
    if not match:
        return None
    size = match["metric"]
    if size:
        metric = int(size[1:])
        return metric if metric in BOLTS else None
    if match["relative"]:
        return SMALLEST
    if match["large"]:
        return LARGEST
    if match["nearer"]:
        return NEAREST_TRAY
    if match["farther"]:
        return FARTHEST_TRAY
    if match["only"]:
        return GOAL_BOLT
    return None


def bolt_contours(current, goal):
    current = matched(current, goal)
    # Judged current frames are JPEG quality 80 and goal frames 90: smooth both before differencing so block
    # noise does not make speckle contours, and drop isolated specks with an opening.
    current = cv2.GaussianBlur(current, (5, 5), 0)
    goal = cv2.GaussianBlur(goal, (5, 5), 0)
    gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY).astype(np.int16)
    background = cv2.cvtColor(goal, cv2.COLOR_BGR2GRAY).astype(np.int16)
    mask = ((gray - background > 8) & (current.max(axis=2) - current.min(axis=2) < 48) & (gray > 50))
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c for c in contours if 65 < cv2.contourArea(c) < 2800]


def fit_bolt(cameras, masks, right, size, fixture):
    diameter, length, head_height, flats, _, _ = BOLTS[size]
    x, y, w, h = cv2.boundingRect(right.mask)
    pixel = right.offset + [x + w / 2, y + h / 2]
    z = TABLE_Z + .45 * flats
    left = masks[0]
    rotation = yaw_matrix(fixture[2])
    inward = rotation @ [-1., 0.]
    lean_yaw = np.arctan2(-inward[1], -inward[0])

    def geometry(p):
        tilt, yaw = p[3], p[2]
        axis = np.array([np.cos(tilt) * np.cos(yaw), np.cos(tilt) * np.sin(yaw), np.sin(tilt)])
        center = np.r_[p[:2], z + max(0., -axis[2]) * (.5 * (length + head_height) - .28 * flats)]
        points = [cylinder(center - .5 * head_height * axis, axis, .5 * diameter, length),
                  cylinder(center + .5 * length * axis, axis, flats / np.sqrt(3.), head_height)]
        return points, center, axis

    def evaluate(p, details=False):
        points, center, axis = geometry(p)
        r = right.score(points)
        l = max((t.score(points) for t in left), default=0.)
        return (l, r, center, axis) if details else 1. - .35 * l - .65 * r

    candidates = []
    xy = cameras[1].unproject(pixel, z)
    if .40 < xy[0] < .91 and -.54 < xy[1] < .10 and left:
        starts = np.arange(12) * (np.pi / 6)
        for yaw in sorted(starts, key=lambda value: evaluate([*xy, value, .07]))[:4]:
            fit = minimize(evaluate, [*xy, yaw, .07], method="Powell",
                           bounds=[(value - .025, value + .025) for value in xy]
                           + [(yaw - .45, yaw + .45), (-.13, .14)],
                           options={"maxiter": 8, "ftol": .002, "xtol": .002})
            l, r, center, axis = evaluate(fit.x, details=True)
            if l > .38 and r > .62:
                candidates.append((1. - fit.fun, center, axis))

    def lean(v):
        along, yaw, tilt, extra_clearance = v
        clearance = .5 * (np.cos(tilt) * (length + head_height) - np.sin(tilt) * diameter)
        xy = fixture[:2] + rotation @ [.125 + clearance + extra_clearance, along]
        return [*xy, yaw, tilt]

    def lean_error(v):
        points, _, _ = geometry(lean(v))
        return 1. - right.score(points) + 5. * abs(v[3])

    lean_xy = cameras[1].unproject(pixel, TABLE_Z + .45 * length)
    along = np.clip(((lean_xy - fixture[:2]) @ rotation)[1], -.095, .095)
    if .11 < ((lean_xy - fixture[:2]) @ rotation)[0] < .19:
        fit = minimize(lean_error, [along, lean_yaw, -1.03, 0.], method="Powell",
                       bounds=[(-.095, .095), (lean_yaw - .18, lean_yaw + .18), (-1.35, -.65), (-.014, .014)],
                       options={"maxiter": 8, "ftol": .002, "xtol": .002})
        points, center, axis = geometry(lean(fit.x))
        if right.score(points) > .68:
            candidates.append((.93 - fit.fun, center, axis))
    return max(candidates, key=lambda value: value[0], default=None)


def bolt_target(images, goal, request, exclude=None):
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
    rotation = yaw_matrix(fixture[2])
    targets = {m: np.r_[fixture[:2] + rotation @ local, TABLE_Z + .115]
               for m, (_, _, _, _, local, _) in BOLTS.items()}
    masks = []
    goal_masks = []
    for camera, a, b in zip(cameras, current, goals):
        templates = []
        for contour in bolt_contours(a, b):
            mask = np.zeros(a.shape[:2], np.uint8)
            cv2.drawContours(mask, [contour], -1, 1, cv2.FILLED)
            templates.append(Template(camera, mask, 24))
        masks.append(templates)
        goal_masks.append(foreground(b, a, min_area=7))
    fits = []
    for right in masks[1]:
        if exclude is not None:
            # A nut that also moves in the goal picture is not a bolt.
            x, y, w, h = cv2.boundingRect(right.mask)
            seen = cameras[1].unproject(right.offset + [x + w / 2, y + h / 2], TABLE_Z + .012)
            if np.linalg.norm(seen - exclude[:2]) < .04:
                continue
        options = [(m, fit_bolt(cameras, masks, right, m, fixture)) for m in BOLTS]
        ranked = sorted(((fit[0], m, fit[1], fit[2]) for m, fit in options if fit is not None),
                        key=lambda item: item[0], reverse=True)
        if ranked and (len(ranked) == 1 or ranked[0][0] - ranked[1][0] > .03):
            fits.append(ranked[0])
    if not fits:
        return None
    metric_goal = goal_nut_size(cameras, goal_masks, targets)
    if request > 0:
        metric = request
        if metric_goal is not None and metric_goal != metric:
            return None
    elif request == 0 and len({f[1] for f in fits}) > 1:
        metric = min(f[1] for f in fits)
        if metric_goal is not None and metric_goal != metric:
            return None
    elif request == LARGEST and len({f[1] for f in fits}) > 1:
        metric = max(f[1] for f in fits)
        if metric_goal is not None and metric_goal != metric:
            return None
    elif request in (NEAREST_TRAY, FARTHEST_TRAY) and len({f[1] for f in fits}) > 1:
        tray = fixture[:2] + rotation @ [-.0735, 0.]
        pick = min if request == NEAREST_TRAY else max
        metric = pick(fits, key=lambda value: np.linalg.norm(value[2][:2] - tray))[1]
        if metric_goal is not None and metric_goal != metric:
            return None
    elif metric_goal is None and request <= 0 and len({f[1] for f in fits}) == 1:
        # Only the bolt that moves differs from the goal picture, so a single fitted bolt is the one asked for.
        metric = fits[0][1]
    else:
        metric = metric_goal
    matches = sorted((f for f in fits if f[1] == metric), key=lambda f: f[0], reverse=True)
    if not matches or (len(matches) > 1 and matches[0][0] - matches[1][0] < .06):
        return None
    _, _, center, axis = matches[0]
    return center, axis, targets[metric], metric


def refine_bore(image, proprio, bore, diameter):
    patch = wrist_patch(image, proprio, bore, bore[2])
    if patch is None:
        return None
    mouth_radius = 500 * diameter + 8
    grid = np.arange(-30, 31)
    radius = np.hypot(grid[:, None], grid[None, :])
    inside = (radius < mouth_radius - 2) & (radius > mouth_radius - 7)
    outside = (radius > mouth_radius + 1) & (radius < mouth_radius + 5)
    kernel = outside.astype(np.float32) / outside.sum() - inside.astype(np.float32) / inside.sum()
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    score = cv2.filter2D(gray, -1, kernel)
    _, peak, _, (x, y) = cv2.minMaxLoc(score[36:85, 36:85])
    if peak < 13:
        return None
    center = np.array([x + 36, y + 36])
    cyan = patch[:, :, 0].astype(float) - patch[:, :, 2]
    gy, gx = np.mgrid[-30:31, -30:31]
    if np.mean(cyan[center[1] + gy[outside], center[0] + gx[outside]] > 25) < .78:
        return None
    return bore + np.r_[(center - 60) * .001, 0.]
