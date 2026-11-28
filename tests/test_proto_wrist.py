"""Unit tests for the wrist-camera closed-loop approach state machine.

Synthetic world: joint deltas integrate exactly into q (same contract the
engine applies); the palm pose comes from the verified FK. Perception is
injected as Measurement objects, so no cv2/engine is needed.
"""

from __future__ import annotations

import numpy as np

from proto_wrist import kin
from proto_wrist.approach import ApproachController, Config, Measurement, Phase

HOME = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])
PART = np.array([0.55, -0.30, 0.003])


def fast_cfg(**kw):
    base = dict(kind="washer", converge_frames=3, find_frames=2, lost_frames=2,
                find_timeout=200, act_descend_max=60, act_close_steps=5,
                act_lift_max=60, check_steps=2, held_gripper_min=0.04)
    base.update(kw)
    return Config(**base)


class Sim:
    """Minimal world: integrates dq into q, fakes the gripper."""

    def __init__(self, can_grasp=True):
        self.q = HOME.copy()
        self.gripper = 1.0
        self.can_grasp = can_grasp

    def apply(self, action):
        self.q = self.q + np.asarray(action["values"])
        target = action["gripper"]
        floor = 0.0
        if self.can_grasp and target < 0.5:
            floor = 0.3  # part blocks full closure
        target = max(target, floor)
        self.gripper += 0.5 * (target - self.gripper)


def run(ctrl, sim, meas_seq, max_steps=1200, gripper_override=None):
    """Drive the controller; meas_seq maps step -> Measurement (default: found)."""
    log = []
    for t in range(max_steps):
        m = meas_seq(t) if callable(meas_seq) else meas_seq.get(t, Measurement(True, PART.copy()))
        act, info = ctrl.step(sim.q, sim.gripper, m)
        log.append((t, act, info))
        sim.apply(act)
        if ctrl.phase in (Phase.DONE, Phase.ABORT):
            break
    return log


def test_fk_matches_engine_home():
    T_tool0 = kin.fk_tool0(HOME)
    np.testing.assert_allclose(T_tool0[:3, 3], [0.5264, -0.0661, 0.7158], atol=2e-3)
    T_palm = kin.fk_palm(HOME)
    np.testing.assert_allclose(T_palm[:3, 3], [0.5254, -0.0664, 0.3974], atol=2e-3)
    q = kin.mat2quat(T_palm[:3, :3])
    np.testing.assert_allclose(np.abs(q), np.abs([0.0018, 0.9795, -0.2014, -0.0037]), atol=5e-3)


def test_approach_converges_then_grasps():
    ctrl = ApproachController(fast_cfg())
    sim = Sim(can_grasp=True)
    log = run(ctrl, sim, {})
    assert ctrl.phase is Phase.DONE
    assert ctrl.attempts == 1
    # palm actually reached the pre-grasp pose above the part before ACT
    act_t = next(t for t, a, i in log if i.phase is Phase.ACT)
    palm = kin.fk_palm(sim.q)  # q at end is past ACT; check the log entries before ACT
    # find the step before ACT and verify within tolerance via logged info
    pre = [i for t, a, i in log if t < act_t and i.phase is Phase.APPROACH][-1]
    assert pre.pos_err_m < 0.008
    assert pre.in_tol_streak >= 2


def test_streak_resets_when_part_moves():
    ctrl = ApproachController(fast_cfg(converge_frames=4))
    sim = Sim(can_grasp=True)
    moved = {"flag": False}

    def meas(t):
        # perturb the part once, 12 steps into the episode
        if t >= 12 and not moved["flag"]:
            moved["flag"] = True
            return Measurement(True, PART + np.array([0.03, 0.0, 0.0]))
        if moved["flag"]:
            return Measurement(True, PART + np.array([0.03, 0.0, 0.0]))
        return Measurement(True, PART.copy())

    streaks = []
    for t in range(400):
        act, info = ctrl.step(sim.q, sim.gripper, meas(t))
        if info.phase is Phase.APPROACH:
            streaks.append((t, info.in_tol_streak))
        sim.apply(act)
        if ctrl.phase in (Phase.DONE, Phase.ABORT):
            break
    # the jump happened while approaching; at least one streak restart must exist
    assert any(s == 0 for t, s in streaks if t > 12)
    assert ctrl.phase is Phase.DONE


def test_lost_part_returns_to_find_and_recovers():
    ctrl = ApproachController(fast_cfg())
    sim = Sim(can_grasp=True)
    lost = {"n": 0}

    def meas(t):
        # visible for the first 12 steps (still approaching), hidden 10, visible again
        if 12 <= t < 22:
            return Measurement(False)
        return Measurement(True, PART.copy())

    phases = []
    for t in range(600):
        act, info = ctrl.step(sim.q, sim.gripper, meas(t))
        phases.append(info.phase)
        sim.apply(act)
        if ctrl.phase in (Phase.DONE, Phase.ABORT):
            break
    assert Phase.FIND in phases[13:]  # went back to FIND after loss
    assert ctrl.lost_count == 1
    assert ctrl.phase is Phase.DONE    # recovered and still finished


def test_retry_cap_three_attempts_then_abort():
    ctrl = ApproachController(fast_cfg())
    sim = Sim(can_grasp=False)  # gripper always closes empty
    log = run(ctrl, sim, {}, max_steps=3000)
    assert ctrl.phase is Phase.ABORT
    assert ctrl.attempts == 3
    notes = [i.note for t, a, i in log]
    assert notes.count("empty gripper, retry") == 2  # 3rd failure aborts instead
    assert "retry cap reached" in notes


def test_part_still_on_table_forces_retry():
    # gripper closes "non-empty" but the part is still seen at its pre-grasp
    # spot: verification must not believe the gripper reading alone
    ctrl = ApproachController(fast_cfg())
    sim = Sim(can_grasp=True)
    log = run(ctrl, sim, lambda t: Measurement(True, PART.copy(), part_on_table=True),
              max_steps=3000)
    assert ctrl.phase is Phase.ABORT
    assert ctrl.attempts == 3
    notes = [i.note for t, a, i in log]
    assert notes.count("empty gripper, retry") == 2


def test_too_many_losses_abort():
    ctrl = ApproachController(fast_cfg(max_lost=3))
    sim = Sim(can_grasp=True)

    def meas(t):
        # blink: 6 found (enough to re-enter APPROACH, not enough to converge),
        # 9 lost -> every APPROACH is dropped back to FIND
        cyc = t % 15
        return Measurement(cyc < 6, PART.copy() if cyc < 6 else None)

    for t in range(1200):
        act, info = ctrl.step(sim.q, sim.gripper, meas(t))
        sim.apply(act)
        if ctrl.phase in (Phase.DONE, Phase.ABORT):
            break
    assert ctrl.phase is Phase.ABORT
    assert ctrl.lost_count >= 3


def test_action_contract_limits():
    ctrl = ApproachController(fast_cfg())
    sim = Sim(can_grasp=True)
    for t in range(400):
        act, info = ctrl.step(sim.q, sim.gripper, Measurement(True, PART.copy()))
        assert act["type"] == "joint_delta"
        assert len(act["values"]) == 6
        assert max(abs(v) for v in act["values"]) <= kin.MAX_JOINT_DELTA + 1e-9
        assert 0.0 <= act["gripper"] <= 1.0
        sim.apply(act)
        if ctrl.phase in (Phase.DONE, Phase.ABORT):
            break


def test_find_timeout_aborts():
    ctrl = ApproachController(fast_cfg(find_timeout=30))
    sim = Sim()
    for t in range(100):
        act, info = ctrl.step(sim.q, sim.gripper, Measurement(False))
        sim.apply(act)
        if ctrl.phase is Phase.ABORT:
            break
    assert ctrl.phase is Phase.ABORT
