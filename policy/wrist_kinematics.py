"""UR12e kinematics, wrist camera-in-hand geometry, and safe inspection pose planning.

Matches the public Reality Check engine (embodiment.py, cell.json, ur12e.xml).
Uses only robot proprioception (joint_pos) and fixed cell/bracket constants —
no simulator ground truth at runtime.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

IMAGE_SIZE = (640, 360)  # (width, height)
TABLE_Z = -0.187  # table top Z in UR base_link (m)
SIDE_FOVY_DEG = 54.9
WRIST_FOVY_DEG = 61.1

# Match rc_engine.embodiment.HOME_Q and WRIST_CAMERA_* (tool0 frame)
HOME_Q = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307], dtype=float)
WRIST_CAMERA_POS = np.array([0.0140, 0.1103, 0.0649], dtype=float)
WRIST_CAMERA_XYAXES = (-1.0, 0.0, 0.0, 0.0, 0.92388, 0.38268)

# Nominal tripod side cameras from public cell.json (base_link frame)
SIDE_CAMERA_POSES = {
    "left": (
        np.array([1.0258, 0.3027, 0.0043], dtype=float),
        np.array([-0.57209, 0.82018, -0.00376], dtype=float),
        np.array([-0.09034, -0.05846, 0.99419], dtype=float),
    ),
    "right": (
        np.array([1.1212, -0.1976, 0.3731], dtype=float),
        np.array([0.43279, 0.90074, -0.03695], dtype=float),
        np.array([-0.59615, 0.31670, 0.73777], dtype=float),
    ),
}

# UR12e joint limits (rad), slightly conservative on elbow to avoid singular folding
JOINT_LOWER = np.array([-6.1, -6.1, -2.70, -6.1, -6.1, -6.1], dtype=float)
JOINT_UPPER = np.array([6.1, 6.1, 2.70, 6.1, 6.1, 6.1], dtype=float)

# Approximate gripper tip offset along tool0 +z (spacer 0.0244 + 2F-140 length ~0.235 m)
GRIPPER_TIP_TOOL0 = np.array([0.0, 0.0, 0.260], dtype=float)
MIN_GRIPPER_CLEARANCE_ABOVE_TABLE_M = 0.135  # clears 11.5 cm fixture & 12 cm standing bolts
MIN_ELBOW_CLEARANCE_ABOVE_TABLE_M = 0.150

_LINKS = (
    "shoulder_link",
    "upper_arm_link",
    "forearm_link",
    "wrist_1_link",
    "wrist_2_link",
    "wrist_3_link",
)
_LINK_OFFSETS = (
    (0.0, 0.0, 0.1807),
    (0.0, 0.0, 0.0),
    (-0.6127, 0.0, 0.0),
    (-0.57155, 0.0, 0.17415),
    (0.0, -0.11985, -2.45816e-11),
    (0.0, 0.11655, -2.39048e-11),
)


def _rz(angle: float) -> np.ndarray:
    c, s = float(np.cos(angle)), float(np.sin(angle))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


_RX_POS90 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=float)
_RX_NEG90 = _RX_POS90.T


def _xyaxes_to_rot(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x / np.linalg.norm(x)
    y = np.asarray(y, dtype=float)
    z = np.cross(x, y)
    z = z / np.linalg.norm(z)
    y_orth = np.cross(z, x)
    return np.column_stack((x, y_orth, z))


_WRIST_ROT_IN_TOOL0 = _xyaxes_to_rot(
    np.array(WRIST_CAMERA_XYAXES[:3]),
    np.array(WRIST_CAMERA_XYAXES[3:]),
)


@dataclass(frozen=True)
class Camera:
    """Pinhole camera in MuJoCo convention: columns of rotation are (right, up, back=-forward)."""

    center: np.ndarray
    rotation: np.ndarray
    fovy_deg: float
    image_size: tuple[int, int] = IMAGE_SIZE

    @property
    def focal(self) -> float:
        return self.image_size[1] / (2.0 * float(np.tan(np.deg2rad(self.fovy_deg / 2.0))))

    @property
    def principal(self) -> np.ndarray:
        return np.array([self.image_size[0] / 2.0, self.image_size[1] / 2.0], dtype=float)

    def depth(self, xyz: np.ndarray) -> np.ndarray:
        pts = np.asarray(xyz, dtype=float)
        return -((pts - self.center) @ self.rotation)[..., 2]

    def project(self, xyz: np.ndarray) -> np.ndarray:
        pts = np.asarray(xyz, dtype=float)
        local = (pts - self.center) @ self.rotation
        z = np.maximum(-local[..., 2:3], 1e-6)
        return self.principal + self.focal * local[..., :2] * np.array([1.0, -1.0]) / z

    def rays(self, uv: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(uv, dtype=float))
        xy = (pts - self.principal) * np.array([1.0, -1.0]) / self.focal
        local = np.column_stack((xy, -np.ones(len(xy), dtype=float)))
        world = local @ self.rotation.T
        return world / np.linalg.norm(world, axis=1, keepdims=True)

    def in_frame(self, uv: np.ndarray, margin: float = 0.0) -> np.ndarray:
        pts = np.asarray(uv, dtype=float)
        w, h = self.image_size
        return (
            (pts[..., 0] >= margin)
            & (pts[..., 0] < w - margin)
            & (pts[..., 1] >= margin)
            & (pts[..., 1] < h - margin)
        )


def nominal_side_cameras(image_size: tuple[int, int] = IMAGE_SIZE) -> dict[str, Camera]:
    return {
        side: Camera(pos.copy(), _xyaxes_to_rot(x, y), SIDE_FOVY_DEG, image_size)
        for side, (pos, x, y) in SIDE_CAMERA_POSES.items()
    }


def fk_links(joint_pos: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """UR12e forward kinematics in base_link frame (matches ur12e.xml to 1e-15)."""
    q = np.asarray(joint_pos, dtype=float)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError("joint_pos must be 6 finite radians")
    pos = np.zeros(3, dtype=float)
    rot = _rz(np.pi)
    frames: dict[str, tuple[np.ndarray, np.ndarray]] = {"base_link": (pos.copy(), np.eye(3))}
    pres = (np.eye(3), _RX_POS90, np.eye(3), np.eye(3), _RX_POS90, _RX_NEG90)
    for name, angle, offset, pre in zip(_LINKS, q, _LINK_OFFSETS, pres):
        pos = pos + rot @ np.asarray(offset, dtype=float)
        rot = rot @ pre @ _rz(float(angle))
        frames[name] = (pos.copy(), rot.copy())
    # flange quat (0.5,-0.5,-0.5,-0.5) * tool0 quat (0.5,0.5,0.5,0.5) = identity
    frames["tool0"] = frames["wrist_3_link"]
    return frames


def fk_tool0(joint_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return fk_links(joint_pos)["tool0"]


def wrist_camera_pose(joint_pos: np.ndarray, image_size: tuple[int, int] = IMAGE_SIZE) -> Camera:
    """Compute exact wrist camera pose in base_link from joint proprioception + fixed mount."""
    t_pos, t_rot = fk_tool0(joint_pos)
    c_pos = t_pos + t_rot @ WRIST_CAMERA_POS
    c_rot = t_rot @ _WRIST_ROT_IN_TOOL0
    return Camera(c_pos, c_rot, WRIST_FOVY_DEG, image_size)


def gripper_occluder_mask(image_size: tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    """Static mask of the Robotiq 2F-140 gripper footprint in the wrist camera image (closed, gripper=0).

    Because the wrist camera and gripper are both rigidly mounted to tool0, the closed gripper
    always projects to the same lower-central image region. Derived from fixed tool0 geometry
    (no simulator truth).
    """
    w, h = image_size
    yy, xx = np.mgrid[0:h, 0:w]
    # Scale-normalized coordinates for 640x360
    u = xx * (640.0 / w)
    v = yy * (360.0 / h)
    # Closed finger pad protrudes up to v~194 around u in [318, 362], widening down to [210, 515] at v=360
    pad_box = (v >= 192) & (u >= 316) & (u <= 364)
    # Outer dark linkage arms widen linearly from v=220 down to v=360
    left_edge = 310.0 - 0.72 * np.maximum(0.0, v - 220.0)
    right_edge = 378.0 + 0.98 * np.maximum(0.0, v - 220.0)
    arms = (v >= 220) & (u >= left_edge) & (u <= right_edge)
    return pad_box | arms


def triangulate_rays(cam1: Camera, cam2: Camera, uv1: np.ndarray, uv2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closest-ray midpoints, ray gaps (m), and acute ray intersection angles (deg)."""
    a = cam1.rays(uv1)
    b = cam2.rays(uv2)
    n = len(a)
    if n == 0:
        return np.empty((0, 3)), np.empty(0), np.empty(0)
    dp = cam2.center - cam1.center
    xyz = np.empty((n, 3), dtype=float)
    gaps = np.empty(n, dtype=float)
    angles = np.empty(n, dtype=float)
    for i in range(n):
        t, s = np.linalg.lstsq(np.column_stack((a[i], -b[i])), dp, rcond=None)[0]
        p1 = cam1.center + t * a[i]
        p2 = cam2.center + s * b[i]
        xyz[i] = 0.5 * (p1 + p2)
        gaps[i] = float(np.linalg.norm(p1 - p2))
        angles[i] = float(np.rad2deg(np.arccos(np.clip(abs(np.dot(a[i], b[i])), 0.0, 1.0))))
    return xyz, gaps, angles


@dataclass(frozen=True)
class InspectionPlan:
    safe: bool
    reason: str
    q1: np.ndarray | None = None
    q2: np.ndarray | None = None
    cam1: Camera | None = None
    cam2: Camera | None = None
    baseline_m: float = 0.0
    convergence_deg: float = 0.0
    min_gripper_clearance_m: float = 0.0
    ik_pos_err_mm: tuple[float, float] = (0.0, 0.0)


def _solve_wrist_ik(
    cam_pos_des: np.ndarray,
    look_at: np.ndarray,
    q_init: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    fwd = look_at - cam_pos_des
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-9)
    up_ref = np.array([0.0, 1.0, 0.0], dtype=float)
    right = np.cross(fwd, up_ref)
    if np.linalg.norm(right) < 1e-3:
        up_ref = np.array([1.0, 0.0, 0.0], dtype=float)
        right = np.cross(fwd, up_ref)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    r_des = np.column_stack((right, up, -fwd))

    q_ref = np.asarray(q_init, dtype=float)

    def residual(q: np.ndarray) -> np.ndarray:
        cam = wrist_camera_pose(q)
        pos_err = (cam.center - cam_pos_des) * 10.0
        rot_err = Rotation.from_matrix(r_des.T @ cam.rotation).as_rotvec() * 1.5
        reg = (q - q_ref) * 0.05
        return np.r_[pos_err, rot_err, reg]

    sol = least_squares(residual, q_ref, bounds=(JOINT_LOWER, JOINT_UPPER), max_nfev=250)
    cam = wrist_camera_pose(sol.x)
    pos_err_mm = float(np.linalg.norm(cam.center - cam_pos_des) * 1000.0)
    rot_err_deg = float(np.rad2deg(np.linalg.norm(Rotation.from_matrix(r_des.T @ cam.rotation).as_rotvec())))
    return sol.x, pos_err_mm, rot_err_deg


def interpolate_joint_trajectory(q_from: np.ndarray, q_to: np.ndarray, max_step: float = 0.025) -> list[np.ndarray]:
    """Return conservative joint-delta waypoints from q_from to q_to (|dq_i| <= max_step)."""
    q0 = np.asarray(q_from, dtype=float)
    q1 = np.asarray(q_to, dtype=float)
    diff = q1 - q0
    n_steps = max(1, int(np.ceil(float(np.max(np.abs(diff))) / max_step)))
    return [q0 + diff * (i / n_steps) for i in range(1, n_steps + 1)]


def _path_clearances(q_from: np.ndarray, q_to: np.ndarray) -> tuple[float, float]:
    """Minimum gripper-tip and elbow clearance above TABLE_Z along a joint-space segment."""
    min_tip = float("inf")
    min_elbow = float("inf")
    for q in [q_from, *interpolate_joint_trajectory(q_from, q_to, max_step=0.05)]:
        frames = fk_links(q)
        t_pos, t_rot = frames["tool0"]
        tip_z = float((t_pos + t_rot @ GRIPPER_TIP_TOOL0)[2]) - TABLE_Z
        elbow_z = float(frames["forearm_link"][0][2]) - TABLE_Z
        min_tip = min(min_tip, tip_z)
        min_elbow = min(min_elbow, elbow_z)
    return min_tip, min_elbow


def plan_inspection_poses(
    coarse_target_base: np.ndarray,
    *,
    q_start: np.ndarray = HOME_Q,
    half_baseline_m: float = 0.10,
    y_standoff_m: float = -0.12,
    min_cam_height_above_table_m: float = 0.46,
    look_at_y_shift_m: float = -0.07,
) -> InspectionPlan:
    """Plan two safe wrist-camera inspection poses with ~20 cm baseline around a coarse target.

    Aiming slightly -y of coarse_target places the target in the upper-center of the wrist frame,
    clear of the gripper fingers at the bottom of the image.
    """
    target = np.asarray(coarse_target_base, dtype=float)
    if target.shape != (3,) or not np.isfinite(target).all():
        return InspectionPlan(False, "invalid_coarse_target")
    # Conservative workspace envelope check
    if not (0.42 <= target[0] <= 1.02 and -0.48 <= target[1] <= -0.04 and TABLE_Z - 0.05 <= target[2] <= TABLE_Z + 0.22):
        return InspectionPlan(False, "coarse_target_out_of_workspace")

    cam_z = max(float(target[2]) + 0.40, TABLE_Z + min_cam_height_above_table_m)
    look_at = target + np.array([0.0, look_at_y_shift_m, 0.0], dtype=float)
    cam1_des = np.array([target[0] - half_baseline_m, target[1] + y_standoff_m, cam_z], dtype=float)
    cam2_des = np.array([target[0] + half_baseline_m, target[1] + y_standoff_m, cam_z], dtype=float)

    q1, err1_mm, rot1_deg = _solve_wrist_ik(cam1_des, look_at, q_start)
    q2, err2_mm, rot2_deg = _solve_wrist_ik(cam2_des, look_at, q1)

    if max(err1_mm, err2_mm) > 8.0 or max(rot1_deg, rot2_deg) > 4.0:
        return InspectionPlan(False, f"ik_failed(pos={max(err1_mm, err2_mm):.1f}mm,rot={max(rot1_deg, rot2_deg):.1f}deg)")

    tip1, elbow1 = _path_clearances(q_start, q1)
    tip2, elbow2 = _path_clearances(q1, q2)
    min_tip = min(tip1, tip2)
    min_elbow = min(elbow1, elbow2)
    if min_tip < MIN_GRIPPER_CLEARANCE_ABOVE_TABLE_M:
        return InspectionPlan(False, f"low_gripper_clearance({min_tip:.3f}m)", min_gripper_clearance_m=min_tip)
    if min_elbow < MIN_ELBOW_CLEARANCE_ABOVE_TABLE_M:
        return InspectionPlan(False, f"low_elbow_clearance({min_elbow:.3f}m)", min_gripper_clearance_m=min_tip)

    cam1 = wrist_camera_pose(q1)
    cam2 = wrist_camera_pose(q2)
    baseline = float(np.linalg.norm(cam2.center - cam1.center))
    v1 = target - cam1.center
    v2 = target - cam2.center
    v1 /= np.linalg.norm(v1)
    v2 /= np.linalg.norm(v2)
    conv_deg = float(np.rad2deg(np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0))))
    if baseline < 0.10 or conv_deg < 12.0:
        return InspectionPlan(False, f"insufficient_baseline({baseline:.3f}m,{conv_deg:.1f}deg)")

    return InspectionPlan(
        safe=True,
        reason="ok",
        q1=q1,
        q2=q2,
        cam1=cam1,
        cam2=cam2,
        baseline_m=baseline,
        convergence_deg=conv_deg,
        min_gripper_clearance_m=min_tip,
        ik_pos_err_mm=(err1_mm, err2_mm),
    )
