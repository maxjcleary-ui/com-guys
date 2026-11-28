"""Uncertainty-aware coarse object finding from jittered side cameras.

The side cameras are deliberately treated as approximate.  This module keeps the
fixed nominal extrinsics as a starting point, propagates the officially bounded
perturbations through triangulation, and returns an uncertainty envelope rather
than trusting the resulting point.  The envelope is the handoff contract to the
calibrated wrist-camera method, which remains the precision source.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import numpy as np

# Public judging bound from the brief: each side camera may move by at most
# 1.5 cm and rotate by at most 1.5 degrees.
TRANSLATION_BOUND_M = 0.015
ROTATION_BOUND_RAD = math.radians(1.5)


@dataclass(frozen=True)
class PinholeCamera:
    """Minimal pinhole camera using the OpenCV convention (x right, y down, z forward)."""

    position: np.ndarray
    rotation: np.ndarray  # world-to-camera, rows are camera axes in world coordinates
    width: int = 640
    height: int = 360
    focal_px: float = 520.0

    @property
    def center(self) -> np.ndarray:
        return np.array([(self.width - 1) / 2.0, (self.height - 1) / 2.0])


def look_at(position, target=(0.0, 0.0, 0.0), **kwargs) -> PinholeCamera:
    position = np.asarray(position, dtype=float)
    forward = np.asarray(target, dtype=float) - position
    forward /= np.linalg.norm(forward)
    world_up = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, world_up)
    if np.linalg.norm(right) < 1e-8:
        right = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    down /= np.linalg.norm(down)
    return PinholeCamera(position=position, rotation=np.vstack((right, down, forward)), **kwargs)


def euler_rotation(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=float)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=float)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=float)
    return rz @ ry @ rx


def perturb_camera(camera: PinholeCamera, translation, rotation_xyz) -> PinholeCamera:
    """Apply a world translation and small camera-frame rotation to a nominal camera."""
    return PinholeCamera(
        position=camera.position + np.asarray(translation, dtype=float),
        rotation=euler_rotation(*rotation_xyz) @ camera.rotation,
        width=camera.width,
        height=camera.height,
        focal_px=camera.focal_px,
    )


def project(camera: PinholeCamera, point) -> np.ndarray:
    cam = camera.rotation @ (np.asarray(point, dtype=float) - camera.position)
    if cam[2] <= 0:
        raise ValueError("point is behind the camera")
    return np.array([camera.focal_px * cam[0] / cam[2], camera.focal_px * cam[1] / cam[2]]) + camera.center


def pixel_ray(camera: PinholeCamera, uv) -> np.ndarray:
    uv = np.asarray(uv, dtype=float)
    ray_cam = np.array([(uv[0] - camera.center[0]) / camera.focal_px,
                        (uv[1] - camera.center[1]) / camera.focal_px,
                        1.0])
    ray_world = camera.rotation.T @ ray_cam
    return ray_world / np.linalg.norm(ray_world)


def triangulate_midpoint(left: PinholeCamera, right: PinholeCamera, uv_left, uv_right) -> tuple[np.ndarray, float]:
    """Return the midpoint of the closest points of two camera rays and their separation."""
    p1 = left.position
    p2 = right.position
    d1 = pixel_ray(left, uv_left)
    d2 = pixel_ray(right, uv_right)
    w0 = p1 - p2
    b = float(d1 @ d2)
    d = float(d1 @ w0)
    e = float(d2 @ w0)
    denom = 1.0 - b * b
    if abs(denom) < 1e-10:
        raise ValueError("camera rays are nearly parallel")
    t1 = (b * e - d) / denom
    t2 = (e - b * d) / denom
    q1 = p1 + t1 * d1
    q2 = p2 + t2 * d2
    return (q1 + q2) / 2.0, float(np.linalg.norm(q1 - q2))


def bounded_camera_jitter(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    translation = rng.uniform(-TRANSLATION_BOUND_M, TRANSLATION_BOUND_M, size=3)
    rotation = rng.uniform(-ROTATION_BOUND_RAD, ROTATION_BOUND_RAD, size=3)
    return translation, rotation


def coarse_find(
    nominal_left: PinholeCamera,
    nominal_right: PinholeCamera,
    uv_left,
    uv_right,
    *,
    samples: int = 96,
    seed: int = 731,
    pixel_bound_px: float = 1.0,
) -> dict:
    """Triangulate coarsely and estimate a jitter containment envelope.

    The Monte Carlo perturbations are estimator hypotheses, not assumed true camera
    poses.  Because the perturbation distribution is symmetric about zero, the
    ensemble spread first-order matches the error caused by unknown positive or
    negative real camera jitter.  No fixed-extrinsic point estimate is trusted:
    callers receive both a center and a radius for wrist-camera acquisition.
    """
    if samples < 16:
        raise ValueError("at least 16 jitter samples are needed for a stable envelope")
    nominal_center, residual = triangulate_midpoint(nominal_left, nominal_right, uv_left, uv_right)
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(samples):
        lt, lr = bounded_camera_jitter(rng)
        rt, rr = bounded_camera_jitter(rng)
        jl = perturb_camera(nominal_left, lt, lr)
        jr = perturb_camera(nominal_right, rt, rr)
        try:
            estimate, _ = triangulate_midpoint(jl, jr, uv_left, uv_right)
        except ValueError:
            continue
        if np.all(np.isfinite(estimate)):
            estimates.append(estimate)
    if len(estimates) < samples // 2:
        raise ValueError("too few valid triangulations under bounded jitter")
    ensemble = np.vstack(estimates)
    center = ensemble.mean(axis=0)
    distances = np.linalg.norm(ensemble - center, axis=1)
    spread = float(np.quantile(distances, 0.95))

    depth = float(np.mean([np.linalg.norm(center - nominal_left.position),
                           np.linalg.norm(center - nominal_right.position)]))
    angular_floor = depth * math.tan(ROTATION_BOUND_RAD)
    pixel_floor = depth * pixel_bound_px / nominal_left.focal_px
    # The residual measures ray inconsistency under the nominal model and is a
    # useful online inconsistency signal.  Multipliers are deliberately small:
    # the radius is a coarse acquisition envelope, not a precision estimate.
    radius = float(1.35 * spread + 0.35 * angular_floor + 0.5 * residual + pixel_floor + 0.004)
    return {
        "center": center,
        "nominal_center": nominal_center,
        "radius_m": radius,
        "spread95_m": spread,
        "ray_residual_m": residual,
        "depth_m": depth,
        "samples": len(estimates),
        "jitter_bounds": {"translation_m": TRANSLATION_BOUND_M, "rotation_rad": ROTATION_BOUND_RAD},
    }


def nominal_side_cameras() -> tuple[PinholeCamera, PinholeCamera]:
    """Representative side-camera geometry for the 640x360 contract images."""
    left = look_at((-0.43, -0.20, 0.36), target=(0.0, 0.0, 0.025))
    right = look_at((0.43, -0.20, 0.36), target=(0.0, 0.0, 0.025))
    return left, right


def as_jsonable(result: Mapping) -> dict:
    out = {}
    for key, value in result.items():
        if isinstance(value, np.ndarray):
            out[key] = [float(x) for x in value]
        elif isinstance(value, (np.floating, np.integer)):
            out[key] = value.item()
        elif isinstance(value, dict):
            out[key] = as_jsonable(value)
        else:
            out[key] = value
    return out
