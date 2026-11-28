"""Closed-loop wrist-camera approach state machine (the prototype under test).

Phases per the brief's per-step loop:
  FIND     - locate the part in the wrist view (cheap tracker after a rough find)
  APPROACH - every frame, servo the palm to the measured relative pre-grasp pose;
             converged only after `converge_frames` consecutive in-tolerance
             frames; if the part is lost, return to FIND
  ACT      - short blind-ish grasp: descend, close, lift; side-view watchdog
             (here: re-measured part jump) backs out to FIND
  CHECK    - gripper-opening outcome: held or empty; empty retries up to
             `max_attempts` total grasps, then ABORT

Numpy-only: the caller supplies the per-frame Measurement (detection pixel +
estimated world position), so this is unit-testable without cv2 or the engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from . import kin


class Phase(str, Enum):
    FIND = "find"
    APPROACH = "approach"
    ACT = "act"
    CHECK = "check"
    DONE = "done"
    ABORT = "abort"


@dataclass
class Measurement:
    """One frame of part measurement supplied by the caller."""
    found: bool
    part_world: np.ndarray | None = None  # world position of the part centre
    part_on_table: bool = False           # caller: part still seen at its pre-grasp spot


@dataclass
class Config:
    kind: str = "bolt"                  # 'bolt' | 'washer'
    max_attempts: int = 3               # total grasp attempts before ABORT
    standoff_m: float = 0.14            # palm height above part at pre-grasp
    grasp_clearance_m: float = 0.02     # palm height above part at grasp
    lift_m: float = 0.18                # lift height above part after close
    pos_tol_m: float = 0.008            # in-tolerance band, position
    ang_tol_rad: float = 0.10           # in-tolerance band, orientation
    converge_frames: int = 5            # consecutive in-tol frames to enter ACT
    find_frames: int = 3                # consecutive detections to enter APPROACH
    lost_frames: int = 4                # misses in APPROACH before back to FIND
    max_lost: int = 3                   # total losses before ABORT
    find_timeout: int = 300             # steps in FIND before ABORT
    meas_avg_frames: int = 5            # frames averaged into the ACT part target
    act_descend_max: int = 80
    act_close_steps: int = 20
    act_lift_max: int = 80
    check_steps: int = 8                # settle steps before reading gripper
    held_gripper_min: float = 0.06      # opening > this after close => part held
    act_watchdog_m: float = 0.05        # part jump during ACT backs out to FIND
    gain: float = 1.0
    vmax_tcp: float = 0.45              # palm speed cap (safety box is ~0.6 m/s)


@dataclass
class StepInfo:
    phase: Phase
    attempts: int
    lost_count: int
    pos_err_m: float | None = None
    ang_err_rad: float | None = None
    in_tol_streak: int = 0
    note: str = ""


class ApproachController:
    def __init__(self, config: Config):
        self.cfg = config
        self.phase = Phase.FIND
        self.attempts = 0
        self.lost_count = 0
        self._find_streak = 0
        self._miss_streak = 0
        self._find_t = 0
        self._tol_streak = 0
        self._act_stage = "descend"     # descend | close | lift
        self._act_t = 0
        self._check_t = 0
        self._goal_T = None             # pre-grasp palm pose (set on entering APPROACH)
        self._part_at_act = None        # part position when ACT started (watchdog)
        self._q_hold = None             # last q for FIND scanning direction
        self._scan_dir = 1.0
        self._prev_uv = None            # last detection pixel for the cheap tracker
        self._meas_hist = []            # recent accepted part_world measurements
        self._last_info = StepInfo(self.phase, 0, 0)

    # -- helpers -----------------------------------------------------------

    def _action(self, dq, gripper):
        dq = np.asarray(dq, dtype=float)
        m = np.max(np.abs(dq)) if dq.size else 0.0
        if m > kin.MAX_JOINT_DELTA:
            dq = dq * (kin.MAX_JOINT_DELTA / m)
        return {"type": "joint_delta", "values": [float(x) for x in dq],
                "gripper": float(np.clip(gripper, 0.0, 1.0))}

    def _servo_to(self, q, T_goal, gain):
        """One clamped joint step toward a palm pose goal.

        Position is servoed with the 3x6 linear Jacobian (min-norm step solves
        the full error, then clamped); orientation holds at low gain so the
        camera keeps its top-down approach tilt without fighting the position
        term.
        """
        T_cur = kin.fk_palm(q)
        err = kin.pose_error(T_cur, T_goal)
        pos_err, ang_err = np.linalg.norm(err[:3]), np.linalg.norm(err[3:])
        J = kin.palm_jacobian(q)
        Jp, Jr = J[:3], J[3:]
        dqp = Jp.T @ np.linalg.solve(Jp @ Jp.T + (0.02 ** 2) * np.eye(3), gain * err[:3])
        dqr = Jr.T @ np.linalg.solve(Jr @ Jr.T + (0.05 ** 2) * np.eye(3), 0.3 * gain * err[3:])
        dq = dqp + dqr
        m = np.max(np.abs(dq))
        if m > kin.MAX_JOINT_DELTA:
            dq *= kin.MAX_JOINT_DELTA / m
        dq = kin.clamp_tcp(dq, q, self.cfg.vmax_tcp)
        return dq, float(pos_err), float(ang_err)

    def _pregrasp_goal(self, part_world, q):
        """Palm directly above the measured part, holding current orientation."""
        T_cur = kin.fk_palm(q)
        T_goal = T_cur.copy()
        T_goal[:3, 3] = np.asarray(part_world) + np.array([0, 0, self.cfg.standoff_m])
        return T_goal

    # -- main ---------------------------------------------------------------

    def step(self, q, gripper_open, meas: Measurement):
        """One control step. Returns (action_dict, StepInfo)."""
        cfg = self.cfg
        q = np.asarray(q, dtype=float)

        if self.phase is Phase.FIND:
            self._find_t += 1
            if meas.found and meas.part_world is not None:
                self._find_streak += 1
            else:
                self._find_streak = 0
            if self._find_streak >= cfg.find_frames:
                self.phase = Phase.APPROACH
                self._tol_streak = 0
                self._miss_streak = 0
                self._goal_T = self._pregrasp_goal(meas.part_world, q)
                self._last_info = StepInfo(self.phase, self.attempts, self.lost_count, note="locked")
                return self._action(np.zeros(6), 1.0), self._last_info
            if self._find_t > cfg.find_timeout:
                self.phase = Phase.ABORT
                self._last_info = StepInfo(self.phase, self.attempts, self.lost_count, note="find timeout")
                return self._action(np.zeros(6), 1.0), self._last_info
            # slow deterministic scan: sweep wrist_3, drift J1 every other pass
            scan = np.zeros(6)
            scan[5] = 0.03 * self._scan_dir
            if self._find_t % 60 == 0:
                self._scan_dir *= -1.0
                scan[0] = 0.02
            self._last_info = StepInfo(self.phase, self.attempts, self.lost_count, note="scanning")
            return self._action(scan, 1.0), self._last_info

        if self.phase is Phase.APPROACH:
            if not (meas.found and meas.part_world is not None):
                self._miss_streak += 1
                if self._miss_streak >= cfg.lost_frames:
                    self.lost_count += 1
                    if self.lost_count >= cfg.max_lost:
                        self.phase = Phase.ABORT
                        self._last_info = StepInfo(self.phase, self.attempts, self.lost_count, note="lost too often")
                        return self._action(np.zeros(6), 1.0), self._last_info
                    self.phase = Phase.FIND
                    self._find_streak = 0
                    self._find_t = 0
                    self._last_info = StepInfo(self.phase, self.attempts, self.lost_count, note="part lost")
                    return self._action(np.zeros(6), 1.0), self._last_info
                # hold position briefly while the tracker re-locks
                self._last_info = StepInfo(self.phase, self.attempts, self.lost_count, note="miss")
                return self._action(np.zeros(6), 1.0), self._last_info
            self._miss_streak = 0
            self._meas_hist.append(np.asarray(meas.part_world).copy())
            del self._meas_hist[:-cfg.meas_avg_frames]
            # re-derive the goal from THIS frame's measurement: closed loop
            self._goal_T = self._pregrasp_goal(meas.part_world, q)
            dq, pos_err, ang_err = self._servo_to(q, self._goal_T, cfg.gain)
            if pos_err < cfg.pos_tol_m and ang_err < cfg.ang_tol_rad:
                self._tol_streak += 1
            else:
                self._tol_streak = 0
            if self._tol_streak >= cfg.converge_frames:
                self.phase = Phase.ACT
                self._act_stage = "descend"
                self._act_t = 0
                # average the last accepted measurements: camera + detector
                # noise is the dominant grasp-alignment error
                self._part_at_act = np.mean(self._meas_hist, axis=0)
                self._last_info = StepInfo(self.phase, self.attempts, self.lost_count,
                                           pos_err, ang_err, self._tol_streak, "converged")
                return self._action(np.zeros(6), 1.0), self._last_info
            self._last_info = StepInfo(self.phase, self.attempts, self.lost_count,
                                       pos_err, ang_err, self._tol_streak)
            return self._action(dq, 1.0), self._last_info

        if self.phase is Phase.ACT:
            self._act_t += 1
            # watchdog: part jumped during descend => abort Act back to FIND
            if self._act_stage == "descend" and meas.found and meas.part_world is not None:
                if np.linalg.norm(np.asarray(meas.part_world) - self._part_at_act) > cfg.act_watchdog_m:
                    self.phase = Phase.FIND
                    self._find_streak = 0
                    self._find_t = 0
                    self._last_info = StepInfo(self.phase, self.attempts, self.lost_count, note="watchdog: part moved")
                    return self._action(np.zeros(6), 1.0), self._last_info
            if self._act_stage == "descend":
                T_goal = kin.fk_palm(q).copy()
                T_goal[:3, 3] = self._part_at_act + np.array([0, 0, cfg.grasp_clearance_m])
                dq, pos_err, _ = self._servo_to(q, T_goal, cfg.gain)
                if pos_err < cfg.pos_tol_m:
                    self._act_stage = "close"
                    self._act_t = 0
                elif self._act_t > cfg.act_descend_max:
                    self.phase = Phase.FIND
                    self._find_streak = 0
                    self._find_t = 0
                    self._last_info = StepInfo(self.phase, self.attempts, self.lost_count, note="descend timeout")
                    return self._action(np.zeros(6), 1.0), self._last_info
                self._last_info = StepInfo(self.phase, self.attempts, self.lost_count, pos_err, note="descend")
                return self._action(dq, 1.0), self._last_info
            if self._act_stage == "close":
                # ramp the gripper closed over act_close_steps, arm frozen
                if self._act_t >= cfg.act_close_steps:
                    self._act_stage = "lift"
                    self._act_t = 0
                g = 1.0 - self._act_t / cfg.act_close_steps
                self._last_info = StepInfo(self.phase, self.attempts, self.lost_count, note="close")
                return self._action(np.zeros(6), g), self._last_info
            # lift
            T_goal = kin.fk_palm(q).copy()
            T_goal[:3, 3] = self._part_at_act + np.array([0, 0, cfg.lift_m])
            dq, pos_err, _ = self._servo_to(q, T_goal, cfg.gain)
            if pos_err < cfg.pos_tol_m:
                self.phase = Phase.CHECK
                self._check_t = 0
                self._last_info = StepInfo(self.phase, self.attempts, self.lost_count, note="lifted")
                return self._action(np.zeros(6), 0.0), self._last_info
            if self._act_t > cfg.act_lift_max:
                self.phase = Phase.FIND
                self._find_streak = 0
                self._find_t = 0
                self._last_info = StepInfo(self.phase, self.attempts, self.lost_count, note="lift timeout")
                return self._action(np.zeros(6), 1.0), self._last_info
            self._last_info = StepInfo(self.phase, self.attempts, self.lost_count, pos_err, note="lift")
            return self._action(dq, 0.0), self._last_info

        if self.phase is Phase.CHECK:
            self._check_t += 1
            if self._check_t < cfg.check_steps:
                self._last_info = StepInfo(self.phase, self.attempts, self.lost_count, note="settle")
                return self._action(np.zeros(6), 0.0), self._last_info
            # verification needs both signals: a residual gripper opening AND
            # the part no longer visible at its pre-grasp spot on the table
            held = gripper_open > cfg.held_gripper_min and not meas.part_on_table
            self.attempts += 1
            if held:
                self.phase = Phase.DONE
                self._last_info = StepInfo(self.phase, self.attempts, self.lost_count, note="held")
            elif self.attempts >= cfg.max_attempts:
                self.phase = Phase.ABORT
                self._last_info = StepInfo(self.phase, self.attempts, self.lost_count, note="retry cap reached")
            else:
                self.phase = Phase.FIND
                self._find_streak = 0
                self._find_t = 0
                self._last_info = StepInfo(self.phase, self.attempts, self.lost_count, note="empty gripper, retry")
            return self._action(np.zeros(6), 0.0 if held else 1.0), self._last_info

        # DONE or ABORT: hold position
        self._last_info = StepInfo(self.phase, self.attempts, self.lost_count)
        return self._action(np.zeros(6), 0.0 if self.phase is Phase.DONE else 1.0), self._last_info
