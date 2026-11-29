"""RGB-only fixture + part localisation for the printed fixture tasks.

Adapted from the devin/prototype-fixture-yaw exploration onto the frozen
Method A kinematics (`policy.wrist_kinematics`). All coordinates are robot
base (base_link) metres; only rendered camera pixels + proprioception are
used — never simulator truth.

Public fixture geometry comes from the contestant pack `fixture_v3.json`
(hardcoded below, mm -> m, fixture-local frame: origin at footprint centre,
+x away from robot).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from policy.wrist_kinematics import Camera, TABLE_Z, nominal_side_cameras, wrist_camera_pose

# ---------------------------------------------------------------------------
# Public fixture spec (engine/rc_engine/assets/fixture/fixture_v3.json), m in
# the fixture-local frame.
TRAY_CENTER_LOCAL = np.array([-0.0735, 0.0])
TRAY_HALF_LOCAL = np.array([0.0475, 0.1110])
TRAY_FLOOR_Z_LOCAL = 0.004
TRAY_WALL_TOP_Z_LOCAL = 0.022
BORE_M16_LOCAL = np.array([0.0072, 0.0035])
BORE_M24_LOCAL = np.array([0.0072, 0.0860])
BORE_M30_LOCAL = np.array([0.0072, -0.0825])
HEX_M30_LOCAL = np.array([0.07735, 0.0775])
HEX_M36_LOCAL = np.array([0.07735, -0.0050])
HEX_M24_LOCAL = np.array([0.07735, -0.0825])
SEATS_LOCAL = {
    "bore_m16": BORE_M16_LOCAL,
    "bore_m24": BORE_M24_LOCAL,
    "bore_m30": BORE_M30_LOCAL,
    "hex_m30": HEX_M30_LOCAL,
    "hex_m36": HEX_M36_LOCAL,
    "hex_m24": HEX_M24_LOCAL,
}
HEX_M30_POCKET_FLAT_YAW_LOCAL = math.pi / 2  # flats face ±y
BLOCK_TOP_Z_LOCAL = 0.115
BORE_M16_TOP_Z_LOCAL = 0.115
BORE_M16_FLOOR_Z_LOCAL = 0.060
HEX_M30_FLOOR_Z_LOCAL = 0.102

# Nominal fixture pose from public cell.json (fixture.nominal).
_NOMINAL = np.array([0.594, 0.009, -math.pi / 2])
_MASK_SCALE = 2  # analysis at half resolution (320x180)


@dataclass(frozen=True)
class FixtureEstimate:
    xy: np.ndarray
    yaw: float
    silhouette_iou: float

    def local_to_base(self, xy) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return self.xy + np.array([[c, -s], [s, c]]) @ np.asarray(xy, dtype=float)

    @property
    def tray_center(self) -> np.ndarray:
        return self.local_to_base(TRAY_CENTER_LOCAL)

    @property
    def bore_m16(self) -> np.ndarray:
        return self.local_to_base(BORE_M16_LOCAL)

    @property
    def hex_m30(self) -> np.ndarray:
        return self.local_to_base(HEX_M30_LOCAL)

    @property
    def pocket_yaw(self) -> float:
        """World yaw of one hex-pocket flat's outward normal."""
        return self.yaw + HEX_M30_POCKET_FLAT_YAW_LOCAL

    @property
    def block_top_z(self) -> float:
        return TABLE_Z + BLOCK_TOP_Z_LOCAL


@dataclass(frozen=True)
class PartEstimate:
    xy: np.ndarray
    # Unit 3D axis: headward (tip->head) for bolts, a hex flat normal for a
    # flat nut, the bore axis for an edge-resting nut.
    axis: np.ndarray
    pose: str  # "lying" | "leaning" | "on_edge"


@dataclass(frozen=True)
class SceneEstimate:
    fixture: FixtureEstimate | None
    parts: dict[str, PartEstimate]


def _box(x_range: tuple, y_range: tuple, height: float) -> np.ndarray:
    return np.array([(x, y, z) for x in x_range for y in y_range for z in (0.0, height)])


# Raised block plus the low tray footprint and walls (fixture v3).
_FIXTURE_BOXES = np.stack((
    _box((-0.026, 0.125), (-0.115, 0.115), 0.115),
    _box((-0.125, -0.026), (-0.115, 0.115), 0.022),
))


def _silhouette(image_bgr: np.ndarray) -> np.ndarray | None:
    """Largest yellow (printed fixture) connected region at 320x180.

    The public engine's fixture print is yellow PLA (OpenCV hue ~14-42);
    verified stable across seeds on the public task pack."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.bitwise_or(
        cv2.inRange(hsv, (12, 55, 70), (42, 255, 255)),
        cv2.inRange(hsv, (80, 90, 80), (112, 255, 255)),
    )
    mask = cv2.resize(mask, (320, 180), interpolation=cv2.INTER_AREA)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 350:
        return None
    return cv2.drawContours(np.zeros_like(mask), [contour], 0, 1, cv2.FILLED)


def _fixture_mask(camera: Camera, pose: np.ndarray) -> np.ndarray:
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    boxes = _FIXTURE_BOXES @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [x, y, TABLE_Z]
    pts = np.rint(camera.project(boxes) / _MASK_SCALE).astype(np.int32)
    out = np.zeros((180, 320), dtype=np.uint8)
    for box in pts:
        hull = cv2.convexHull(box)
        cv2.fillConvexPoly(out, hull, 1)
    return out


def fit_fixture(
    live_bgr: dict[str, np.ndarray],
    goal_bgr: dict[str, np.ndarray] | None = None,
    *,
    cameras: dict[str, Camera] | None = None,
) -> FixtureEstimate | None:
    """Hill-climb the fixture (x, y, yaw) maximising silhouette IoU across views."""
    cameras = cameras or nominal_side_cameras()
    views: dict[str, tuple[Camera, np.ndarray]] = {}
    for name, camera in cameras.items():
        imgs = [live_bgr[name]]
        if goal_bgr is not None and name in goal_bgr:
            imgs.append(goal_bgr[name])
        masks = [m for im in imgs if (m := _silhouette(im)) is not None]
        if masks:
            views[name] = (camera, np.maximum.reduce(masks))
    if "left" not in views or "right" not in views:
        return None

    def score(pose: np.ndarray) -> float:
        vals = []
        for camera, mask in views.values():
            pred = _fixture_mask(camera, pose)
            union = cv2.countNonZero(pred | mask)
            vals.append(cv2.countNonZero(pred & mask) / union if union else 0.0)
        return float(np.mean(vals))

    pose = _NOMINAL.copy()
    best = score(pose)
    for step in (1.0, 0.5, 0.25, 0.125):
        deltas = np.diag(np.array([0.026, 0.026, math.radians(7.0)]) * step)
        for _ in range(8):
            trials = [(score(pose + d * delta), pose + d * delta)
                      for delta in deltas for d in (-1.0, 1.0)]
            value, candidate = max(trials, key=lambda t: t[0])
            if value <= best:
                break
            best, pose = value, candidate
    if best < 0.65:
        return None
    return FixtureEstimate(pose[:2].copy(), float(pose[2]), best)


# ---------------------------------------------------------------------------
# Part localisation (wrist top-down survey + side-camera verification)

def plane_xy(camera: Camera, px: np.ndarray, height: float) -> np.ndarray:
    """Back-project pixels to the plane z = TABLE_Z + height; returns xy columns."""
    rays = camera.rays(px)
    dz = rays[:, 2]
    dz = np.where(np.abs(dz) < 1e-9, np.sign(dz) * 1e-9 + (dz == 0) * 1e-9, dz)
    t = (TABLE_Z + height - camera.center[2]) / dz
    pts = camera.center + rays * t[:, None]
    return pts[:, :2]


def _components(image_bgr: np.ndarray, brightness: int) -> list[np.ndarray]:
    """Grey-PLA bright low-saturation blobs; returns pixel coordinate lists (x,y)."""
    _, sat, value = cv2.split(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV))
    mask = ((sat < 94) & (value > brightness)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if 22 <= area <= 3500 and max(w, h) <= 105:
            row, col = np.nonzero(labels[y:y + h, x:x + w] == i)
            out.append(np.column_stack((col + x, row + y)))
    return out


def _shape(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cov = np.cov(points.T)
    _, axes = np.linalg.eigh(cov)
    return points.mean(axis=0), axes, np.ptp(points @ axes, axis=0)


def _hex_normal(points: np.ndarray) -> np.ndarray:
    hull = cv2.convexHull(points.astype(np.float32))
    corners = cv2.approxPolyDP(hull, 0.0025, True)[:, 0, :]
    edges = np.roll(corners, -1, axis=0) - corners
    angle = np.arctan2(edges[:, 1], edges[:, 0]) + math.pi / 2
    yaw = float(np.angle(np.sum(np.linalg.norm(edges, axis=1) ** 2 * np.exp(6j * angle))) / 6)
    return np.array([math.cos(yaw), math.sin(yaw), 0.0])


def _has_open_centre(pixels: np.ndarray) -> bool:
    points = pixels - pixels.min(axis=0) + 1
    w, h = points.max(axis=0) + 2
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[points[:, 1], points[:, 0]] = 1
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    return any(
        parent >= 0 and cv2.contourArea(contour) > 0.14 * len(pixels)
        for contour, (_, _, _, parent) in zip(contours, hierarchy[0])
    )


def _headward_axis(points: np.ndarray, centre: np.ndarray, long_axis: np.ndarray) -> np.ndarray:
    """Sign the lying bolt's long axis toward the head (the wider end).

    `points` are world-plane (x,y) coordinates of the blob; the hex head is
    wider than the shank tip, measured on 12-30% end slices like the frozen
    wrist estimator does on masks.
    """
    t = (points - centre) @ long_axis
    u = (points - centre) @ np.array([-long_axis[1], long_axis[0]])
    lo, hi = float(t.min()), float(t.max())
    span = hi - lo
    if span < 1e-6:
        return np.append(long_axis, 0.0)
    def _width(a: float, b: float) -> float:
        sel = (t >= lo + a * span) & (t <= lo + b * span)
        return float(np.ptp(u[sel])) if np.count_nonzero(sel) > 4 else 0.0
    w_pos = _width(0.72, 0.90)
    w_neg = _width(0.10, 0.28)
    sign = 1.0 if w_pos >= w_neg else -1.0
    return np.append(long_axis * sign, 0.0)


def _part_proposals(wrist: Camera, pixels: np.ndarray, fixture: FixtureEstimate):
    points = plane_xy(wrist, pixels, 0.014)
    centre, axes, (width, length) = _shape(points)
    if not (0.38 < centre[0] < 0.94 and -0.57 < centre[1] < -0.10):
        return
    if 0.070 < length < 0.107 and 0.025 < width < 0.060 and len(pixels) >= 180:
        yield "large_bolt", "lying", 0.016, _headward_axis(points, centre, axes[:, 1]), 0.085, length
    if 0.046 < length < 0.072 and 0.010 < width < 0.035 and 42 < len(pixels) < 215:
        yield "small_bolt", "lying", 0.010, _headward_axis(points, centre, axes[:, 1]), 0.060, length
    is_near_face = np.linalg.norm(centre - fixture.local_to_base((0.125, 0))) < 0.13
    if (is_near_face and 0.019 < width < 0.031 and 0.023 < length < 0.046
            and 60 < len(pixels) < 185 and not _has_open_centre(pixels)):
        outward = fixture.local_to_base((1.0, 0.0)) - fixture.xy
        tilt = math.atan2(0.012, 0.030 - 0.0061) + math.radians(5.5)
        yield "small_bolt", "leaning", 0.032, np.r_[outward * math.sin(tilt), -math.cos(tilt)], 0.034, length
    if 0.041 < length < 0.069 and 0.030 < width < 0.058 and 165 < len(pixels) < 280:
        aspect = length / width
        pose = "on_edge" if aspect > 1.14 else "lying"
        height = 0.023 if pose == "on_edge" else 0.013
        axis = np.append(axes[:, 0], 0) if pose == "on_edge" else _hex_normal(points)
        yield "nut", pose, height, axis, (0.056 if pose == "on_edge" else 0.049), length


def _seat_recesses(wrist_bgr: np.ndarray, joint_pos: np.ndarray,
                   z_local: float = BLOCK_TOP_Z_LOCAL) -> list[np.ndarray]:
    """Detect bore/hex-pocket recesses in a wrist view as compact edge-contour
    shapes inside the fixture mask; returns world xy (on the seat-z plane)."""
    wrist = wrist_camera_pose(np.asarray(joint_pos, dtype=float))
    hsv = cv2.cvtColor(wrist_bgr, cv2.COLOR_BGR2HSV)
    fixture_mask = cv2.bitwise_or(
        cv2.inRange(hsv, (12, 55, 70), (42, 255, 255)),
        cv2.inRange(hsv, (80, 90, 90), (112, 255, 255)),
    )
    gray = cv2.cvtColor(wrist_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 140)
    edges = cv2.bitwise_and(edges, cv2.dilate(fixture_mask, np.ones((3, 3), np.uint8)))
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    out: list[np.ndarray] = []
    for c in cnts:
        a = cv2.contourArea(c)
        if a < 80 or a > 3000:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if max(w, h) > 120 or min(w, h) < 8:
            continue
        if cv2.contourArea(c) / max(cv2.contourArea(cv2.convexHull(c)), 1) < 0.75:
            continue
        out.append(plane_xy(wrist, np.array([[x + w / 2, y + h / 2]]), z_local)[0])
    return out


def refine_fixture_from_wrist(
    wrist_bgr: np.ndarray,
    joint_pos: np.ndarray,
    fixture: FixtureEstimate,
) -> tuple[FixtureEstimate, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Refine fixture pose to ~mm by detecting bore/pocket holes in the wrist
    top-down view and solving a 2D similarity correction (rotation+translation)
    against the public seat layout.

    Returns (refined fixture, seat_id -> world xy, detected blob world xys).
    On too few correspondences the input estimate is returned unchanged.
    """
    blobs = [xy for xy in _seat_recesses(wrist_bgr, joint_pos)
             if np.linalg.norm(xy - fixture.xy) < 0.30]
    detected = np.array(blobs) if blobs else np.zeros((0, 2))
    if len(detected) < 2:
        return fixture, {}, detected

    # Local search on (dx, dy, dyaw) around the coarse estimate: score the pose
    # by summed nearest-recess distance per predicted seat, capped per seat.
    seat_l = np.array([SEATS_LOCAL[s] for s in sorted(SEATS_LOCAL)])
    seat_ids = sorted(SEATS_LOCAL)

    def score(dx, dy, dyaw):
        c, s = math.cos(fixture.yaw + dyaw), math.sin(fixture.yaw + dyaw)
        R = np.array([[c, -s], [s, c]])
        pred = fixture.xy + np.array([dx, dy]) + seat_l @ R.T
        d = np.linalg.norm(pred[:, None, :] - detected[None, :, :], axis=2).min(axis=1)
        return float(np.minimum(d, 0.030).sum()), pred, d

    best = (1e9, None, None, (0.0, 0.0, 0.0))
    for dyaw in np.linspace(-0.06, 0.06, 13):
        for dx in np.arange(-0.05, 0.051, 0.01):
            for dy in np.arange(-0.05, 0.051, 0.01):
                sc, pred, _d = score(dx, dy, dyaw)
                if sc < best[0]:
                    best = (sc, pred, None, (dx, dy, dyaw))
    dx, dy, dyaw = best[3]
    # Fine refinement: coordinate descent on matched seats only.
    step = 0.01
    for _ in range(30):
        improved = False
        for ddx, ddy, ddyaw in ((step, 0, 0), (-step, 0, 0), (0, step, 0), (0, -step, 0),
                                (0, 0, step * 0.6), (0, 0, -step * 0.6)):
            sc, _, _ = score(dx + ddx, dy + ddy, dyaw + ddyaw)
            if sc < best[0] - 1e-6:
                best = (sc, None, None, (dx + ddx, dy + ddy, dyaw + ddyaw))
                dx, dy, dyaw = dx + ddx, dy + ddy, dyaw + ddyaw
                improved = True
        if not improved:
            step *= 0.5
            if step < 0.0008:
                break
    _sc, pred, dists = score(dx, dy, dyaw)
    matched = int((dists <= 0.020).sum())
    if matched < 2:
        return fixture, {}, detected
    seats = {sid: pred[i] for i, sid in enumerate(seat_ids) if dists[i] <= 0.020}
    refined = FixtureEstimate(fixture.xy + np.array([dx, dy]), fixture.yaw + dyaw,
                              fixture.silhouette_iou)
    return refined, seats, detected


def make_seat_refiner(seat_z_local: float, search_m: float = 0.06):
    """Terminal-guidance seat refiner. Returns a callable
    (wrist_bgr, joint_pos, predicted_seat_xy) -> corrected xy or None that
    detects dark bore/pocket recess blobs inside the fixture mask of a wrist
    top-down view and picks the one nearest the prediction."""
    def refine(wrist_bgr: np.ndarray, joint_pos: np.ndarray, seat_xy: np.ndarray):
        best, best_d = None, search_m
        for xy in _seat_recesses(wrist_bgr, joint_pos, seat_z_local):
            d = float(np.linalg.norm(xy - seat_xy))
            if d < best_d:
                best, best_d = xy, d
        return best
    return refine


def match_parts(
    wrist_bgr: np.ndarray,
    joint_pos: np.ndarray,
    side_bgr: dict[str, np.ndarray],
    fixture: FixtureEstimate,
) -> dict[str, PartEstimate]:
    """Classify fixture-task parts from a top-down wrist frame, verified in side views."""
    wrist = wrist_camera_pose(np.asarray(joint_pos, dtype=float))
    side_cams = nominal_side_cameras()
    side: dict[str, np.ndarray] = {}
    for name in ("left", "right"):
        regions = _components(side_bgr[name], 120)
        if regions:
            side[name] = np.array([p.mean(axis=0) for p in regions])
    matches: list[tuple[float, str, PartEstimate]] = []
    for threshold in (120, 110):
        for pixels in _components(wrist_bgr, threshold):
            for kind, pose, height, axis, nominal_length, length in _part_proposals(wrist, pixels, fixture):
                xy = plane_xy(wrist, pixels.mean(axis=0, keepdims=True), height)[0]
                xyz = np.r_[xy, TABLE_Z + height]
                distances = {
                    name: float(np.linalg.norm(regions - side_cams[name].project(xyz), axis=1).min())
                    for name, regions in side.items()
                }
                if not distances or min(distances.values()) > 28:
                    continue
                error = min(min(distances.values()), 20) + 0.35 * min(distances.get("right", 40), 40)
                cost = error + abs(length - nominal_length) * 900
                matches.append((cost, kind, PartEstimate(xy, axis, pose)))
    parts: dict[str, PartEstimate] = {}
    for _, kind, est in sorted(matches, key=lambda m: m[0]):
        if kind not in parts and all(np.linalg.norm(est.xy - p.xy) > 0.026 for p in parts.values()):
            parts[kind] = est
    return parts
