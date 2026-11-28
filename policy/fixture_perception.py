"""RGB geometry for bolt_and_nut_to_fixture; all coordinates are in robot base."""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from policy.baseline import SIDE_CAMERAS, _decode
from policy.kin import SIDE_FOVY, TABLE_Z, WRIST_FOVY, Arm, pixel_rays, rays_to_plane


@dataclass(frozen=True)
class Camera:
    origin: np.ndarray
    rotation: np.ndarray
    fovy: float

    def project(self, xyz: np.ndarray) -> np.ndarray:
        local = (xyz - self.origin) @ self.rotation
        focal = 180 / math.tan(math.radians(self.fovy / 2))
        return np.array([320, 180]) - focal * local[..., :2] * [1, -1] / local[..., 2:3]

    def plane(self, px: np.ndarray, height: float) -> np.ndarray:
        return rays_to_plane(self.origin, pixel_rays(px, self.rotation, self.fovy), TABLE_Z + height)[:, :2]


@dataclass(frozen=True)
class FixtureEstimate:
    xy: np.ndarray
    yaw: float
    silhouette_iou: float

    def local_to_base(self, xy: tuple[float, float]) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return self.xy + np.array([[c, -s], [s, c]]) @ xy

    @property
    def bore_m16(self) -> np.ndarray:
        return self.local_to_base((0.0072, 0.0035))

    @property
    def hex_m30(self) -> np.ndarray:
        return self.local_to_base((0.07735, 0.0775))

    @property
    def pocket_yaw(self) -> float:
        return self.yaw + math.pi / 2


@dataclass(frozen=True)
class PartEstimate:
    xy: np.ndarray
    # Unit 3D axis: headward for bolts (sign along the shaft is ambiguous),
    # a hex flat normal for a flat nut, the bore axis for an edge-resting nut.
    axis: np.ndarray
    pose: str


@dataclass(frozen=True)
class SceneEstimate:
    fixture: FixtureEstimate | None
    parts: dict[str, PartEstimate]


def _box(x_range: tuple, y_range: tuple, height: float) -> np.ndarray:
    return np.array([(x, y, z) for x in x_range for y in y_range for z in (0, height)])


# Public fixture_v3.json: raised block plus the low tray footprint and walls.
_FIXTURE_BOXES = np.stack((_box((-0.026, 0.125), (-0.115, 0.115), 0.115),
                           _box((-0.125, -0.026), (-0.115, 0.115), 0.022)))
_NOMINAL = np.array([0.594, 0.009, -math.pi / 2])
_MASK_SCALE = 2


def _silhouette(image: np.ndarray) -> np.ndarray | None:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (78, 62, 65), (112, 255, 255))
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
        cv2.fillConvexPoly(out, cv2.convexHull(box), 1)
    return out


def _fit_fixture(cameras: dict[str, Camera], live: dict, goal: dict) -> FixtureEstimate | None:
    views = {}
    for name, camera in cameras.items():
        images = (live[name],) if name == "wrist" else (live[name], goal[name])
        masks = [mask for image in images if (mask := _silhouette(image)) is not None]
        if masks:
            views[name] = (camera, np.maximum.reduce(masks))
    if not {"left", "right"} <= views.keys():
        return None

    def score(pose):
        values = []
        for name, (camera, mask) in views.items():
            pred = _fixture_mask(camera, pose)
            iou = cv2.countNonZero(pred & mask) / cv2.countNonZero(pred | mask)
            values.extend([iou] * (3 if name == "wrist" else 1))
        return float(np.mean(values))

    pose = _NOMINAL.copy()
    best = score(pose)
    for step in (1.0, 0.5, 0.25, 0.125):
        deltas = np.diag(np.array([0.026, 0.026, math.radians(7)]) * step)
        for _ in range(8):
            trials = [(score(pose + direction * delta), pose + direction * delta)
                      for delta in deltas for direction in (-1, 1)]
            value, candidate = max(trials, key=lambda trial: trial[0])
            if value <= best:
                break
            best, pose = value, candidate
    if best < 0.65:
        return None
    return FixtureEstimate(pose[:2], float(pose[2]), best)


def _cameras(arm: Arm, joints) -> dict[str, Camera]:
    cameras = {name: Camera(pos, rot, SIDE_FOVY) for name, (pos, rot) in SIDE_CAMERAS.items()}
    cameras["wrist"] = Camera(*arm.wrist_cam(joints), WRIST_FOVY)
    return cameras


def _components(image: np.ndarray, brightness: int) -> list[np.ndarray]:
    _, sat, value = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    mask = ((sat < 94) & (value > brightness)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    points = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if 22 <= area <= 3500 and max(w, h) <= 105:
            row, col = np.nonzero(labels[y:y+h, x:x+w] == i)
            points.append(np.column_stack((col + x, row + y)))
    return points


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
    return any(parent >= 0 and cv2.contourArea(contour) > 0.14 * len(pixels)
               for contour, (_, _, _, parent) in zip(contours, hierarchy[0]))


def _part_proposals(wrist: Camera, pixels: np.ndarray, fixture: FixtureEstimate):
    points = wrist.plane(pixels, 0.014)
    centre, axes, (width, length) = _shape(points)
    if not (0.38 < centre[0] < 0.94 and -0.57 < centre[1] < -0.10):
        return
    if 0.070 < length < 0.107 and 0.025 < width < 0.060 and len(pixels) >= 180:
        yield "large_bolt", "lying", 0.016, np.append(axes[:, 1], 0), 0.085, length
    if 0.046 < length < 0.072 and 0.010 < width < 0.035 and 42 < len(pixels) < 215:
        yield "small_bolt", "lying", 0.010, np.append(axes[:, 1], 0), 0.060, length
    is_near_face = np.linalg.norm(centre - fixture.local_to_base((0.125, 0))) < 0.13
    if (is_near_face and 0.019 < width < 0.031 and 0.023 < length < 0.046
            and 60 < len(pixels) < 185 and not _has_open_centre(pixels)):
        outward = fixture.local_to_base((1, 0)) - fixture.xy
        # Half of the M16 head width and distance from the head face to its
        # centre of mass give the static tip-over angle; use the midpoint of
        # the published 3–8 degree lean margin.
        tilt = math.atan2(0.012, 0.030 - 0.0061) + math.radians(5.5)
        yield "small_bolt", "leaning", 0.032, np.r_[outward * math.sin(tilt), -math.cos(tilt)], 0.034, length
    if 0.041 < length < 0.069 and 0.030 < width < 0.058 and 165 < len(pixels) < 280:
        aspect = length / width
        pose = "on_edge" if aspect > 1.14 else "lying"
        height = 0.023 if pose == "on_edge" else 0.013
        axis = np.append(axes[:, 0], 0) if pose == "on_edge" else _hex_normal(points)
        yield "nut", pose, height, axis, (0.056 if pose == "on_edge" else 0.049), length


def _match_parts(cameras: dict[str, Camera], live: dict, fixture: FixtureEstimate) -> dict[str, PartEstimate]:
    wrist = cameras["wrist"]
    side = {}
    for name in ("left", "right"):
        regions = _components(live[name], 120)
        if regions:
            side[name] = np.array([points.mean(axis=0) for points in regions])
    matches = []
    for threshold in (120, 110):
        for pixels in _components(live["wrist"], threshold):
            for kind, pose, height, axis, nominal_length, length in _part_proposals(wrist, pixels, fixture):
                xy = wrist.plane(pixels.mean(axis=0, keepdims=True), height)[0]
                xyz = np.r_[xy, TABLE_Z + height]
                distances = {name: float(np.linalg.norm(regions - cameras[name].project(xyz), axis=1).min())
                             for name, regions in side.items()}
                if not distances or min(distances.values()) > 28:
                    continue
                # The grazing left view can be occluded by the fixture during a lean.
                error = min(min(distances.values()), 20) + 0.35 * min(distances.get("right", 40), 40)
                cost = error + abs(length - nominal_length) * 900
                matches.append((cost, kind, PartEstimate(xy, axis, pose)))
    parts = {}
    for _, kind, estimate in sorted(matches, key=lambda pair: pair[0]):
        if kind not in parts and all(np.linalg.norm(estimate.xy - p.xy) > 0.026 for p in parts.values()):
            parts[kind] = estimate
    return parts


def estimate_scene(observation: dict, arm: Arm) -> SceneEstimate:
    """Estimate step-zero geometry; absent or ambiguous features may be missing."""
    cameras = _cameras(arm, observation["proprio"]["joint_pos"])
    live, goal = ({name: _decode(observation[key][name]) for name in cameras} for key in ("images", "goal"))
    fixture = _fit_fixture(cameras, live, goal)
    return SceneEstimate(fixture, {} if fixture is None else _match_parts(cameras, live, fixture))
