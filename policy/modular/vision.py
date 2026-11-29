"""Localize the fixture and a single fastener from paired current and goal views."""

import base64
from dataclasses import dataclass
from itertools import product

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from .motion import TABLE_Z

CAMERAS = (
    ("left", (1.0258, 0.3027, 0.0043), (-0.57209, 0.82018, -0.00376, -0.09034, -0.05846, 0.99419)),
    ("right", (1.1212, -0.1976, 0.3731), (0.43279, 0.90074, -0.03695, -0.59615, 0.3167, 0.73777)),
)
FIXTURE_PRIOR = np.array([0.594, 0.009, -np.pi / 2])
TRAY_CENTER = np.array([-0.0735, 0.0])
TRAY_FLOOR = TABLE_Z + 0.004
# The fixture as the wrist camera saw it at the episode's start pose (`set_wrist_fixture`), or None.
WRIST_FIXTURE = None
WRIST_MODE = __import__("os").environ.get("RC_DBG_WRIST", "always")


@dataclass(frozen=True)
class Part:
    kind: str
    center: np.ndarray
    axis: np.ndarray
    pose: str = "lying"
    views: int = 2  # side cameras the fit used; 1 = single-view fit, worth a wrist check before grasping


@dataclass(frozen=True)
class Scene:
    part: Part
    tray: np.ndarray
    tray_axis: np.ndarray


def decode(encoded):
    return cv2.imdecode(np.frombuffer(base64.b64decode(encoded), np.uint8), cv2.IMREAD_COLOR)


def unit(v):
    return v / np.linalg.norm(v)


def yaw_matrix(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def box(x, y, z):
    return np.array(list(product(x, y, z)))


FIXTURE_BOXES = (
    box((-.026, .125), (-.115, .115), (0., .115)),
    box((-.125, -.026), (-.115, .115), (0., .022)),
)
ANGLES = np.arange(24) * (np.pi * 2 / 24)


class Camera:
    def __init__(self, name, position, axes):
        self.name = name
        self.position = np.array(position)
        x = unit(np.array(axes[:3]))
        y = unit(np.array(axes[3:]) - x * (x @ axes[3:]))
        self.axes = np.array([x, -y, -np.cross(x, y)])
        self.focal = 180. / np.tan(np.deg2rad(54.9 / 2))
        self.center = np.array([319.5, 179.5])
        self.shift = np.zeros(2)

    def project(self, points):
        xyz = (points - self.position) @ self.axes.T
        return xyz[:, :2] / xyz[:, 2:] * self.focal + self.center + self.shift

    def unproject(self, pixel, z):
        ray = np.r_[(pixel - self.center - self.shift) / self.focal, 1.] @ self.axes
        return (self.position + ray * ((z - self.position[2]) / ray[2]))[:2]


def contour_for(mask):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(contours, key=cv2.contourArea, default=None)


def fixture_blob(image, camera):
    b, g, r = image.astype(np.int16).transpose(2, 0, 1)
    seed = (b - r > 32) & (g - r > 19) & (b > 75)
    pixels = camera.project(np.concatenate(FIXTURE_BOXES) + [*FIXTURE_PRIOR[:2], TABLE_Z])
    center = camera.project(np.array([[*FIXTURE_PRIOR[:2], TABLE_Z + .055]]))[0]
    # Limit the color seed to the nominal fixture's neighborhood, not other cyan objects.
    yy, xx = np.ogrid[:image.shape[0], :image.shape[1]]
    radius = max(100., 0.7 * np.ptp(pixels, axis=0).max() + 50.)
    seed &= (abs(xx - center[0]) < radius) & (abs(yy - center[1]) < radius)
    contour = contour_for(seed)
    if contour is None or cv2.contourArea(contour) < 1500:
        return None
    mask = np.zeros(seed.shape, np.uint8)
    cv2.drawContours(mask, [contour], -1, 1, cv2.FILLED)
    return mask


class Template:
    def __init__(self, camera, foreground, margin):
        self.camera = camera
        x, y, w, h = cv2.boundingRect(foreground)
        self.x, self.y = max(x - margin, 0), max(y - margin, 0)
        self.mask = foreground[self.y:y+h+margin, self.x:x+w+margin].copy()
        self.area = np.count_nonzero(self.mask)
        self.offset = np.array([self.x, self.y])

    def score(self, points):
        projected = [self.camera.project(p) - self.offset for p in points]
        mask = np.zeros_like(self.mask)
        for pixels in projected:
            cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(pixels * 16).astype(np.int32)), 1, shift=4)
        overlap = np.count_nonzero(mask & self.mask)
        return 2. * overlap / max(1, self.area + np.count_nonzero(mask))


def fixture_points(pose):
    rotation = yaw_matrix(pose[2])
    return [np.column_stack((v[:, :2] @ rotation.T + pose[:2], v[:, 2] + TABLE_Z)) for v in FIXTURE_BOXES]


def set_wrist_fixture(observation):
    """At an episode's first step, fix the fixture pose from the wrist view (exact camera pose)."""
    global WRIST_FIXTURE
    WRIST_FIXTURE = None
    image = observation.get("images", {}).get("wrist")
    proprio = observation.get("proprio")
    if image is None or proprio is None:
        return
    WRIST_FIXTURE = localize_fixture_wrist(decode(image), proprio)


def shift_cameras(cameras, templates, pose):
    """Per-camera image shifts that put the fixture at `pose` in each tripod view; the worst view's score."""
    points = fixture_points(pose)

    def err(p):
        for camera, shift in zip(cameras, p.reshape(2, 2)):
            camera.shift = shift * 8.
        return 1. - np.mean([t.score(points) for t in templates]) + .001 * (p @ p)

    fit = minimize(err, np.zeros(4), method="Powell", bounds=[(-4., 4.)] * 4,
                   options={"maxiter": 12, "ftol": .001, "xtol": .02})
    err(fit.x)
    return min(t.score(points) for t in templates)


def localize_fixture(cameras, goals):
    templates = []
    for camera, goal in zip(cameras, goals):
        blob = fixture_blob(goal, camera)
        if blob is None:
            return None
        templates.append(Template(camera, blob, 45))
    if WRIST_FIXTURE is not None and WRIST_MODE == "always":
        if shift_cameras(cameras, templates, WRIST_FIXTURE) >= .73:
            return WRIST_FIXTURE.copy()

    def evaluate(p):
        pose = FIXTURE_PRIOR + p[:3] * [.03, .03, .20]
        points = fixture_points(pose)
        for camera, shift in zip(cameras, p[3:].reshape(2, 2)):
            camera.shift = shift * 8.
        scores = [template.score(points) for template in templates]
        return scores

    def err(p):
        return 1. - np.mean(evaluate(p)) + .003 * (p[3:] @ p[3:]) + .0005 * (p[:3] @ p[:3])

    fit = minimize(err, np.zeros(7), method="Powell", bounds=[(-1.8, 1.8)] * 7,
                   options={"maxiter": 12, "ftol": .001, "xtol": .02})
    strict = min(evaluate(fit.x)) >= .73
    saturated = np.any(np.abs(fit.x[3:]) > .95 * 1.8)
    if (not strict or saturated) and WRIST_FIXTURE is not None:
        # The tripod cameras sit further from their nominal poses than the shift bound absorbs: anchor the
        # fixture on the wrist view and re-fit only the per-camera shifts, over a wider range.
        if shift_cameras(cameras, templates, WRIST_FIXTURE) >= .73:
            return WRIST_FIXTURE.copy()
        evaluate(fit.x)
    if not strict:
        return None
    return FIXTURE_PRIOR + fit.x[:3] * [.03, .03, .20]


def wrist_camera(proprio):
    """The wrist camera from the arm's own pose: it is bolted to the gripper, so unlike the tripod cameras it
    carries no per-episode pose jitter."""
    rotation = Rotation.from_quat(proprio["ee_quat"], scalar_first=True).as_matrix()
    position = np.asarray(proprio["ee_pos"]) + rotation @ [-.1103, .014, -.0665]
    axes = np.hstack((rotation @ [0., -1., 0.], rotation @ [-.92388, 0., .38268]))
    camera = Camera("wrist", position, axes)
    camera.focal = 180. / np.tan(np.deg2rad(61.1 / 2))
    return camera


def localize_fixture_wrist(image, proprio):
    """Fixture pose (x, y, yaw) from one wrist view at the start pose, or None."""
    if image is None or image.shape != (360, 640, 3):
        return None
    camera = wrist_camera(proprio)
    blob = fixture_blob(image, camera)
    if blob is None:
        return None
    template = Template(camera, blob, 45)

    def err(p):
        return 1. - template.score(fixture_points(FIXTURE_PRIOR + p * [.03, .03, .20]))

    starts = [np.zeros(3), np.array([0., 0., 1.]), np.array([0., 0., -1.])]
    fit = min((minimize(err, x0, method="Powell", bounds=[(-2.2, 2.2), (-2.2, 2.2), (-2.6, 2.6)],
                        options={"maxiter": 15, "ftol": .001, "xtol": .01}) for x0 in starts), key=lambda f: f.fun)
    if 1. - fit.fun < .80:
        return None
    return FIXTURE_PRIOR + fit.x * [.03, .03, .20]


def matched(current, reference):
    """`current` with each channel quantile-mapped onto `reference`, when their photometry differs.

    The part masks difference a live view against its goal view with absolute grey-level thresholds; a
    gain, gamma or tint between the two renders would flag the whole table. A small part changes few
    pixels, so matching channel distributions removes the global change and keeps the part. Views whose
    channel medians already agree within 3 levels are returned unchanged.
    """
    a, b = current.reshape(-1, 3), reference.reshape(-1, 3)
    if np.abs(np.median(a, axis=0) - np.median(b, axis=0)).max() <= 3:
        return current
    levels = np.linspace(0, 100, 257)
    out = np.empty_like(current)
    for c in range(3):
        lut = np.interp(np.arange(256), np.percentile(a[:, c], levels), np.percentile(b[:, c], levels))
        out[..., c] = np.clip(np.rint(lut), 0, 255).astype(np.uint8)[current[..., c]]
    return out


def changed_part(camera, current, goal):
    current = matched(current, goal)
    gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY).astype(np.int16)
    background = cv2.cvtColor(goal, cv2.COLOR_BGR2GRAY).astype(np.int16)
    chroma = current.max(axis=2) - current.min(axis=2)
    mask = ((gray - background > 16) & (chroma < 48) & (gray > 72)).astype(np.uint8)
    work = camera.project(box((.41, .90), (-.52, -.08), (TABLE_Z, TABLE_Z + .13)))
    roi = np.zeros_like(mask)
    cv2.fillConvexPoly(roi, cv2.convexHull(np.rint(work).astype(np.int32)), 1)
    mask &= roi
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contour = contour_for(mask)
    if contour is None or cv2.contourArea(contour) < 85:
        return None
    # Compare the outer silhouette; a bolt's threads and a washer's bore need not be solid pixels.
    mask[:] = 0
    cv2.drawContours(mask, [contour], -1, 1, cv2.FILLED)
    return Template(camera, mask, 25)


def cylinder(center, axis, radius, length):
    transverse = np.cross(axis, [0., 0., 1.])
    transverse = unit(transverse) if np.linalg.norm(transverse) > 1e-6 else np.array([1., 0., 0.])
    radial = np.cos(ANGLES)[:, None] * transverse + np.sin(ANGLES)[:, None] * np.cross(axis, transverse)
    return np.concatenate([center + radius * radial + side * .5 * length * axis for side in (-1, 1)])


def localize_part(cameras, current, goals, kind, bolt_geometry=(.030, .100, .0187, .046), single_view=False,
                  with_score=False):
    """single_view: also accept a bolt seen changing in one side camera only (the other occluded or missed).
    with_score: return (part, fit score) instead of the part."""
    templates = [changed_part(cam, a, b) for cam, a, b in zip(cameras, current, goals)]
    primary = 1 if templates[1] is not None else 0 if single_view and templates[0] is not None else None
    if primary is None:
        return None
    active = [t for t in templates if t is not None and t.area > templates[primary].area * .19]
    x, y, width, height = cv2.boundingRect(templates[primary].mask)
    pixel = templates[primary].offset + [x + width / 2, y + height / 2]
    diameter, length, head_height, flats = bolt_geometry
    z = TABLE_Z + (.0025 if kind == "washer" else .020 * flats / .046)
    origin = cameras[primary].unproject(pixel, z)
    scale = np.array([.02, .02, .7])

    def evaluate(p, details=False):
        xy = origin + p[:2] * scale[:2]
        center = np.r_[xy, z]
        yaw = p[2] * scale[2] if kind == "bolt" else 0.
        axis = np.array([np.cos(yaw), np.sin(yaw), 0.])
        if kind == "washer":
            radial = .03 * np.column_stack((np.cos(ANGLES), np.sin(ANGLES), np.zeros(len(ANGLES))))
            points = [np.concatenate([center + radial + [0., 0., side * .0025] for side in (-1, 1)])]
        else:
            points = [cylinder(center - .5 * head_height * axis, axis, .5 * diameter, length),
                      cylinder(center + .5 * length * axis, axis, .0255 * flats / .046, head_height)]
        scores = [t.score(points) for t in active]
        penalty = 1. - scores[-1] if len(active) == 1 else 1. - (.4 * scores[0] + .6 * scores[1])
        return (scores, center, axis) if details else penalty

    if kind == "washer":
        fit = minimize(evaluate, [0., 0.], method="Powell", bounds=[(-2, 2)] * 2,
                       options={"maxiter": 8, "xtol": .02})
    else:
        starts = np.arange(8) * (2 * np.pi / (8 * scale[2]))
        ranked = sorted(starts, key=lambda yaw: evaluate([0., 0., yaw]))
        fits = [minimize(evaluate, [0., 0., yaw], method="Powell",
                         bounds=[(-2, 2)] * 2 + [(yaw - 1.15, yaw + 1.15)],
                         options={"maxiter": 8, "xtol": .025}) for yaw in ranked[:3]]
        fit = min(fits, key=lambda f: f.fun)
    scores, center, axis = evaluate(fit.x, details=True)
    threshold = .67 if kind == "washer" else .69
    if (scores[-1] < threshold
            or (kind == "bolt" and len(scores) != 2 and not single_view)
            or (kind == "bolt" and scores[0] < .49)):
        return None
    if not (.42 < center[0] < .88 and -.51 < center[1] < -.10):
        return None
    part = Part(kind, center, axis)
    return (part, float(np.mean(scores))) if with_score else part


def perceive(images, goals, kind):
    cameras = [Camera(*args) for args in CAMERAS]
    current = [decode(images[cam.name]) for cam in cameras]
    goals = [decode(goals[cam.name]) for cam in cameras]
    if any(im is None or im.shape != (360, 640, 3) for im in current + goals):
        return None
    fixture = localize_fixture(cameras, goals)
    if fixture is None:
        return None
    part = localize_part(cameras, current, goals, kind)
    if kind == "bolt":
        from .upright import upright_bolt
        part = upright_bolt(cameras, current, goals, fixture, part)
    if part is None:
        return None
    rotation = yaw_matrix(fixture[2])
    return Scene(part, np.r_[fixture[:2] + rotation @ TRAY_CENTER, TRAY_FLOOR],
                 np.r_[rotation[:, 1], 0.])


def wrist_patch(image, proprio, center, height):
    camera_image = decode(image)
    if camera_image is None:
        return None
    rotation = Rotation.from_quat(proprio["ee_quat"], scalar_first=True).as_matrix()
    position = np.asarray(proprio["ee_pos"]) + rotation @ [-.1103, .014, -.0665]
    axes = np.hstack((rotation @ [0., -1., 0.], rotation @ [-.92388, 0., .38268]))
    camera = Camera("wrist", position, axes)
    camera.focal = 180. / np.tan(np.deg2rad(61.1 / 2))
    grid = (np.arange(121) - 60) * .001
    x, y = np.meshgrid(center[0] + grid, center[1] + grid)
    points = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, height)))
    pixels = camera.project(points).astype(np.float32).reshape(*x.shape, 2)
    return cv2.remap(camera_image, pixels, None, cv2.INTER_LINEAR)


def refine_washer(image, proprio, center):
    return refine_round_part(image, proprio, center, TABLE_Z + .005, 19, 27, 13)


def refine_round_part(image, proprio, center, height, inner_radius, outer_radius, bore_radius):
    patch = wrist_patch(image, proprio, center, height)
    if patch is None:
        return None
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    gray[patch.max(axis=2) - patch.min(axis=2) > 45] = 0
    # A bright annulus with a dark bore is more distinctive than a bright connected component.
    u, v = np.meshgrid(np.arange(-32, 33), np.arange(-32, 33))
    radius = np.hypot(u, v)
    annulus = (radius >= inner_radius) & (radius <= outer_radius)
    bore = radius <= bore_radius
    kernel = annulus.astype(np.float32) / annulus.sum() - bore.astype(np.float32) / bore.sum()
    score = cv2.filter2D(gray.astype(np.float32), -1, kernel)
    roi = score[28:93, 28:93]
    _, peak, _, (j, i) = cv2.minMaxLoc(roi)
    if peak < 38:
        return None
    return center + np.array([(j - 32) * .001, (i - 32) * .001, 0.])


def white_balanced(images, goal):
    """Gray-world white balance per camera: gains from the goal view's channel medians, applied to both the
    current and the goal view, re-encoded. A render or lighting change that tints grey parts trips the
    absolute "grey" (low chroma) tests in the part masks; balancing removes a per-channel gain."""
    out_images, out_goal = dict(images), dict(goal)
    for name in goal:
        if name not in images:
            continue
        current, reference = decode(images[name]), decode(goal[name])
        if current is None or reference is None:
            continue
        medians = np.median(reference.reshape(-1, 3), axis=0).astype(np.float32) + 1.
        gains = medians.mean() / medians
        for target, image in ((out_images, current), (out_goal, reference)):
            balanced = np.clip(image.astype(np.float32) * gains, 0, 255).astype(np.uint8)
            target[name] = base64.b64encode(cv2.imencode(".jpg", balanced, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]).decode()
    return out_images, out_goal


def retry_balanced(detect, images, goal, *args, **kwargs):
    """Run a detector; only if it finds nothing, run it again on white-balanced views. Clean cases unchanged."""
    found = detect(images, goal, *args, **kwargs)
    if found is None:
        found = detect(*white_balanced(images, goal), *args, **kwargs)
    return found
