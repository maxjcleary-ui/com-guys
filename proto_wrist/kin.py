"""UR12e forward kinematics and frames for the Reality Check cell.

Pure numpy. Replicates the public engine's ur12e.xml body/joint chain and the
tool0-mounted wrist camera bracket; verified against engine proprio/render_pose
at HOME (tool0 and gripperframe palm poses match to ~1 mm / ~0.1 deg).
"""

from __future__ import annotations

import numpy as np


def quat2mat(q):
    """wxyz quaternion -> 3x3 rotation matrix."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def mat2quat(R):
    """3x3 rotation matrix -> wxyz quaternion."""
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1) * 2
        return np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s,
                         (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    i = int(np.argmax(np.diag(R)))
    if i == 0:
        s = np.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        return np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s,
                         (R[1, 0] + R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s])
    if i == 1:
        s = np.sqrt(1 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        return np.array([(R[0, 2] - R[2, 0]) / s, (R[1, 0] + R[0, 1]) / s,
                         0.25 * s, (R[1, 2] + R[2, 1]) / s])
    s = np.sqrt(1 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
    return np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s,
                     (R[1, 2] + R[2, 1]) / s, 0.25 * s])


def pose(pos, quat):
    T = np.eye(4)
    T[:3, :3] = quat2mat(quat)
    T[:3, 3] = pos
    return T


# ur12e.xml chain: (pos in parent, wxyz quat in parent, revolute joint about local z)
CHAIN = [
    ((0.0, 0.0, 0.187), (1.0, 0.0, 0.0, 0.0), None),                    # base_link
    ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), None),                     # base_link_inertia
    ((0.0, 0.0, 0.1807), (1.0, 0.0, 0.0, 0.0), "shoulder_pan"),
    ((0.0, 0.0, 0.0), (0.707107, 0.707107, 0.0, 0.0), "shoulder_lift"),  # upper_arm_link
    ((-0.6127, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), "elbow"),                # forearm_link
    ((-0.57155, 0.0, 0.17415), (1.0, 0.0, 0.0, 0.0), "wrist_1"),
    ((0.0, -0.11985, 0.0), (0.707107, 0.707107, 0.0, 0.0), "wrist_2"),
    ((0.0, 0.11655, 0.0), (0.707107, -0.707107, 0.0, 0.0), "wrist_3"),
    ((0.0, 0.0, 0.0), (0.5, -0.5, -0.5, -0.5), None),                    # flange
    ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5, 0.5), None),                      # tool0
]

JOINT_INDEX = {"shoulder_pan": 0, "shoulder_lift": 1, "elbow": 2,
               "wrist_1": 3, "wrist_2": 4, "wrist_3": 5}

# Gripperframe (palm) site relative to tool0, solved from engine proprio at HOME.
PALM_POS_IN_TOOL0 = np.array([-0.00094008, -0.00122589, 0.31839362])
PALM_ROT_IN_TOOL0 = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

# Wrist camera (Gemini 335Lg on the team bracket) relative to tool0:
# pos (0.014, 0.1103, 0.0649), xyaxes (-1,0,0) / (0,0.92388,0.38268), fovy 61.1 deg.
CAM_POS_IN_TOOL0 = np.array([0.0140, 0.1103, 0.0649])
CAM_ROT_IN_TOOL0 = np.array([[-1.0, 0.0, 0.0],
                             [0.0, 0.92388, 0.38268],
                             [0.0, 0.38268, -0.92388]])

CAM_WIDTH, CAM_HEIGHT = 640, 360
CAM_FY = 305.2  # factory intrinsics at 640x360; square pixels
CAM_FX = 305.2
CAM_CX, CAM_CY = CAM_WIDTH / 2.0, CAM_HEIGHT / 2.0

# Side cameras (provisional ChArUco solve, cell.json; judging perturbs them
# +-1.5 cm / +-1.5 deg, so use them as rough checkers only). World poses:
# pos = cell pos + BASE_Z (table_z_in_base = -0.187); xyaxes rows are x and y
# axes in the world frame; the camera looks along -z, fovy 54.9 deg -> fy 346.4.
def _side_cam(pos, xax, yax):
    x = np.asarray(xax, float)
    y = np.asarray(yax, float)
    z = np.cross(x, y)
    R = np.stack([x, y, z], axis=1)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(pos, float) + [0.0, 0.0, 0.187]
    return T


SIDE_CAMS = {
    "left": _side_cam((1.0258, 0.3027, 0.0043),
                    (-0.57209, 0.82018, -0.00376), (-0.09034, -0.05846, 0.99419)),
    "right": _side_cam((1.1212, -0.1976, 0.3731),
                       (0.43279, 0.90074, -0.03695), (-0.59615, 0.3167, 0.73777)),
}
SIDE_FY = (CAM_HEIGHT / 2.0) / np.tan(np.radians(54.9 / 2.0))
SIDE_FX = SIDE_FY

MAX_JOINT_DELTA = 0.05  # rad per 50 ms step, contract limit
CONTROL_DT = 0.05       # 20 Hz


def fk_tool0(q):
    """4x4 world pose of tool0 for joint vector q (6)."""
    T = np.eye(4)
    ji = 0
    for pos, quat, joint in CHAIN:
        T = T @ pose(pos, quat)
        if joint is not None:
            th = q[ji]
            ji += 1
            c, s = np.cos(th), np.sin(th)
            R = np.eye(4)
            R[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
            T = T @ R
    return T


def fk_palm(q):
    """4x4 world pose of the gripperframe palm site (ee_pos/ee_quat)."""
    T = fk_tool0(q)
    Tp = np.eye(4)
    Tp[:3, :3] = PALM_ROT_IN_TOOL0
    Tp[:3, 3] = PALM_POS_IN_TOOL0
    return T @ Tp


def fk_camera(q):
    """4x4 world pose of the wrist camera (x right, y up, looking along -z)."""
    T = fk_tool0(q)
    Tc = np.eye(4)
    Tc[:3, :3] = CAM_ROT_IN_TOOL0
    Tc[:3, 3] = CAM_POS_IN_TOOL0
    return T @ Tc


def palm_jacobian(q, eps=1e-6):
    """Numeric 6x6 Jacobian [linear; angular] of the palm site wrt q."""
    J = np.zeros((6, 6))
    T0 = fk_palm(q)
    R0 = T0[:3, :3]
    for j in range(6):
        dq = np.array(q, dtype=float)
        dq[j] += eps
        T1 = fk_palm(dq)
        J[:3, j] = (T1[:3, 3] - T0[:3, 3]) / eps
        dR = (T1[:3, :3] - R0) / eps
        # angular velocity in world frame from dR R^T
        W = dR @ R0.T
        J[3:, j] = [W[2, 1], W[0, 2], W[1, 0]]
    return J


def dls_step(J, err6, damping=0.05):
    """Damped least-squares joint step for a 6D pose error, clamped to contract."""
    JJ = J @ J.T + (damping ** 2) * np.eye(6)
    dq = J.T @ np.linalg.solve(JJ, err6)
    m = np.max(np.abs(dq))
    if m > MAX_JOINT_DELTA:
        dq *= MAX_JOINT_DELTA / m
    return dq


def clamp_tcp(dq, q, vmax_mps, dt=CONTROL_DT):
    """Scale a joint step so palm linear speed stays under vmax (safety-box margin)."""
    J = palm_jacobian(q)
    v = J[:3] @ dq / dt
    s = np.linalg.norm(v)
    if s > vmax_mps:
        dq = dq * (vmax_mps / s)
    return dq


def pose_error(T_cur, T_goal):
    """6D error [dp; dtheta] from current to goal pose, world frame."""
    dp = T_goal[:3, 3] - T_cur[:3, 3]
    Rd = T_goal[:3, :3] @ T_cur[:3, :3].T
    # rotation vector of Rd
    q = mat2quat(Rd)
    # ensure shortest rotation
    if q[0] < 0:
        q = -q
    angle = 2 * np.arccos(np.clip(q[0], -1, 1))
    if angle < 1e-9:
        rotvec = np.zeros(3)
    else:
        rotvec = angle * np.array(q[1:]) / np.sin(angle / 2)
    return np.concatenate([dp, rotvec])
