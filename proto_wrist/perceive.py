"""Part detection in the wrist view and camera-frame -> world measurement.

Detection is deliberately cheap (the "tracker" of the brief): grey PLA parts are
low-saturation; the cyan fixture and the dark gripper are masked out; a part is
the largest coherent low-saturation blob above the woodgrain. Depth comes from
the known part size (washer 60 mm OD, bolt ~0.10 m max extent) via fy = 305.2 px.

cv2 is imported lazily so the state machine (approach.py) stays numpy-only and
unit tests need no OpenCV.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass

import numpy as np

from . import kin

PART_SIZE_M = {"bolt": 0.10, "washer": 0.060}
# Height of the part's visual centroid above the tabletop, used for the
# ray-plane intersection: washer ring centroid ~4 mm; a lying bolt's visual
# centroid is ~15 mm up (30 mm diameter); a standing bolt biases the grasp
# target toward its head, which is also where you want the pads.
PART_TABLE_H = {"bolt": 0.015, "washer": 0.004}


@dataclass
class Detection:
    u: float            # centroid px
    v: float
    bbox: tuple         # (x, y, w, h)
    area_px: float
    major_px: float     # bbox major axis, used for the size->depth estimate


def decode_jpeg(b64: str) -> np.ndarray:
    import cv2  # lazy

    buf = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _fixture_mask(hsv) -> np.ndarray:
    """Cyan fixture block + tray."""
    H, S = hsv[:, :, 0], hsv[:, :, 1]
    return (H > 80) & (H < 105) & (S > 80)


def detect_part(bgr: np.ndarray, kind: str, prev_uv: tuple | None = None) -> Detection | None:
    """Locate the part in the wrist view.

    kind: 'bolt' or 'washer'. Returns None when nothing plausible is visible.
    A part is a compact low-saturation blob that differs from the locally
    blurred background; the cyan fixture and the dark gripper (bottom band)
    are excluded.
    """
    import cv2  # lazy

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    fixture = cv2.dilate(_fixture_mask(hsv).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)

    low_sat = (S < 60) & (V > 70)
    if kind == "washer":
        # white ring: brighter than local background
        bg = cv2.medianBlur(gray, 25)
        cand = low_sat & (gray.astype(np.int16) - bg.astype(np.int16) > 25)
    else:  # bolt: mid-grey, distinct in either direction from woodgrain
        bg = cv2.medianBlur(gray, 31)
        cand = low_sat & (cv2.absdiff(gray, bg) > 15)
    cand &= ~fixture
    cand[: 20, :] = False   # camera housing / top edge
    cand[295:, :] = False   # gripper fingers at the bottom of the frame
    cand[:, :10] = False
    cand[:, -10:] = False

    m = cv2.morphologyEx(cand.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
    best, best_score = None, 0.0
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a < 25 or a > 6000:
            continue
        major = max(w, h)
        score = float(a)
        if prev_uv is not None:  # cheap tracking: prefer the blob nearest the last detection
            d = np.hypot(cent[i][0] - prev_uv[0], cent[i][1] - prev_uv[1])
            if d > 120:
                continue
            score *= max(0.1, 1.0 - d / 150.0)
        if score > best_score:
            best_score = score
            best = Detection(float(cent[i][0]), float(cent[i][1]),
                             (int(x), int(y), int(w), int(h)), float(a), float(major))
    if best is not None and kind == "bolt":
        best = _grow_bolt(m, lab, best, low_sat, bg, gray)
    return best


def _grow_bolt(m, lab, best, low_sat, bg, gray):
    """Extend a bolt seed blob into the part's full extent.

    The strict absdiff threshold catches only the bolt's highlighted tip, so
    the centroid is biased toward the shiny end. Grow a window ~ the expected
    part size and re-threshold loosely inside it, keeping pixels connected to
    the seed; the union centroid sits near the true mid-bolt.
    """
    import cv2  # lazy

    x, y, w, h = best.bbox
    pad = 60
    x0, x1 = max(0, x - pad), min(m.shape[1], x + w + pad)
    y0, y1 = max(0, y - pad), min(m.shape[0], y + h + pad)
    loose = low_sat & (cv2.absdiff(gray, bg) > 6)
    comp = np.zeros_like(m)
    comp[y0:y1, x0:x1] = loose[y0:y1, x0:x1]
    comp &= cv2.dilate((lab == _label_of(m, lab, best)).astype(np.uint8), np.ones((61, 61), np.uint8)).astype(bool)
    comp = comp.astype(np.uint8)
    n2, lab2, st2, ce2 = cv2.connectedComponentsWithStats(comp)
    # keep the component containing the seed centroid
    sid = lab2[int(best.v), int(best.u)]
    if sid == 0:
        return best
    ys, xs = np.nonzero(lab2 == sid)
    if xs.size < 20:
        return best
    bx0, bx1, by0, by1 = xs.min(), xs.max(), ys.min(), ys.max()
    return Detection(float(xs.mean()), float(ys.mean()),
                     (int(bx0), int(by0), int(bx1 - bx0 + 1), int(by1 - by0 + 1)),
                     float(xs.size), float(max(bx1 - bx0 + 1, by1 - by0 + 1)))


def _label_of(m, lab, det):
    return int(lab[int(det.v), int(det.u)])


def ray_world(u: float, v: float, T_base_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Camera-ray origin and unit direction in world frame for pixel (u, v)."""
    # MuJoCo camera: x right, y up, looking along -z; image v grows downward.
    ray_cam = np.array([(u - kin.CAM_CX) / kin.CAM_FX,
                        (kin.CAM_CY - v) / kin.CAM_FY, -1.0])
    R = T_base_cam[:3, :3]
    d = R @ ray_cam
    d = d / np.linalg.norm(d)
    return T_base_cam[:3, 3].copy(), d


def size_depth_m(det: Detection, kind: str) -> float:
    """Depth along the ray from the known part size (cross-check only)."""
    return kin.CAM_FY * PART_SIZE_M[kind] / max(det.major_px, 1.0)


def part_world_from_detection(det: Detection, kind: str, T_base_cam: np.ndarray,
                              table_h: float = 0.0) -> np.ndarray | None:
    """World position of the part centre from one wrist-view detection.

    Primary: intersect the centroid's camera ray with the tabletop plane at
    `table_h` (top of the part ~ half its height above the table). The arm is
    calibrated, the camera pose is known from FK, and the plane is re-measured
    every frame, so the estimate refines itself as the hand closes in.
    Returns None when the ray cannot meet the plane (camera above looking up,
    or beyond 2 m of slant range) - the caller treats that as a miss.
    """
    origin, d = ray_world(det.u, det.v, T_base_cam)
    if d[2] > -1e-3:
        return None
    t = (table_h - origin[2]) / d[2]
    if t <= 0 or t > 2.0:
        return None
    return origin + t * d


def project_side(part_world: np.ndarray, side: str) -> tuple[float, float] | None:
    """Project a world point into a side view; None if behind the camera."""
    T = kin.SIDE_CAMS[side]
    p = T[:3, :3].T @ (np.asarray(part_world) - T[:3, 3])
    if p[2] > -0.05:  # behind the lens
        return None
    u = kin.CAM_CX + kin.SIDE_FX * p[0] / -p[2]
    v = kin.CAM_CY - kin.SIDE_FY * p[1] / -p[2]
    if not (0 <= u < kin.CAM_WIDTH and 0 <= v < kin.CAM_HEIGHT):
        return None
    return float(u), float(v)


def side_view_agrees(part_world: np.ndarray, side_bgr: np.ndarray, side: str,
                     radius: int = 18) -> bool:
    """Rough cross-view check: the candidate's projected pixel must land on a
    low-saturation, non-cyan, non-sky patch in the side view.

    A specular highlight or a pixel-locked tracker failure fails this test
    because its ray hits the table where the side cameras see plain tabletop.
    """
    import cv2  # lazy

    uv = project_side(part_world, side)
    if uv is None:
        return True  # out of view is no evidence either way
    hsv = cv2.cvtColor(side_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    partish = (S < 70) & (V > 60)
    partish &= ~((H > 80) & (H < 105) & (S > 90))  # not fixture cyan
    x, y = int(uv[0]), int(uv[1])
    x0, x1 = max(0, x - radius), min(kin.CAM_WIDTH, x + radius)
    y0, y1 = max(0, y - radius), min(kin.CAM_HEIGHT, y + radius)
    return bool(partish[y0:y1, x0:x1].mean() > 0.5)
