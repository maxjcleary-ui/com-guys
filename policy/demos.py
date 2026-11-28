"""Small MT3-style demonstration library for object-relative trajectory transfer.

The templates below were extracted from verified successful public-simulator
episodes.  Positions are palm offsets from either the detected source object or
the detected destination.  The controller supplies the current object frames,
so the same interaction can be replayed at a new scene pose.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DemoWaypoint:
    frame: str
    offset_xyz: tuple[float, float, float]
    gripper: float
    speed: float
    hold: int
    stage: str


@dataclass(frozen=True)
class Demonstration:
    name: str
    task: str
    part_kind: str
    pose: str
    source_seed: int
    source_score: float
    target_z_delta: float
    waypoints: tuple[DemoWaypoint, ...]


def _wp(
    frame: str,
    xyz: tuple[float, float, float],
    gripper: float,
    speed: float,
    hold: int,
    stage: str,
) -> DemoWaypoint:
    return DemoWaypoint(frame, xyz, gripper, speed, hold, stage)


DEMONSTRATIONS = (
    Demonstration(
        name="bolt-upright-4000000",
        task="bolt_to_tray",
        part_kind="bolt",
        pose="upright",
        source_seed=4000000,
        source_score=0.96125,
        target_z_delta=0.0115,
        waypoints=(
            _wp("source", (0.0001, 0.0000, 0.0933), 0.55, 0.25, 8, "align_source"),
            _wp("source", (-0.0012, 0.0003, 0.0062), 0.55, 0.08, 2, "approach"),
            _wp("source", (0.0000, 0.0000, 0.0000), 0.00, 0.06, 18, "interact_grasp"),
            _wp("source", (0.0004, -0.0001, 0.1148), 0.00, 0.15, 0, "lift"),
            _wp("target", (0.0034, -0.0033, 0.0940), 0.00, 0.14, 0, "align_target"),
            _wp("target", (0.0000, 0.0000, 0.0000), 0.00, 0.08, 4, "approach_target"),
            _wp("target", (0.0000, 0.0000, 0.0000), 0.68, 0.06, 14, "interact_release"),
            _wp("target", (0.0000, 0.0000, 0.1000), 0.68, 0.18, 0, "retreat"),
        ),
    ),
    Demonstration(
        name="bolt-lying-4000000",
        task="bolt_to_tray",
        part_kind="bolt",
        pose="lying",
        source_seed=4000000,
        source_score=0.96125,
        target_z_delta=0.0160,
        waypoints=(
            _wp("source", (0.0001, 0.0000, 0.1000), 1.00, 0.25, 8, "align_source"),
            _wp("source", (0.0000, 0.0000, 0.0062), 1.00, 0.08, 2, "approach"),
            _wp("source", (0.0000, 0.0000, 0.0000), 0.00, 0.06, 18, "interact_grasp"),
            _wp("source", (0.0004, -0.0001, 0.1450), 0.00, 0.15, 0, "lift"),
            _wp("target", (0.0034, -0.0033, 0.1000), 0.00, 0.14, 0, "align_target"),
            _wp("target", (0.0000, 0.0000, 0.0000), 0.00, 0.08, 4, "approach_target"),
            _wp("target", (0.0000, 0.0000, 0.0000), 0.68, 0.06, 14, "interact_release"),
            _wp("target", (0.0000, 0.0000, 0.1450), 0.68, 0.18, 0, "retreat"),
        ),
    ),
    Demonstration(
        name="washer-flat-4000001",
        task="bolt_to_tray",
        part_kind="washer",
        pose="flat",
        source_seed=4000001,
        source_score=0.95975,
        target_z_delta=0.0071,
        waypoints=(
            _wp("source", (0.0026, 0.0043, 0.0935), 0.70, 0.25, 8, "align_source"),
            _wp("source", (-0.0010, 0.0008, 0.0064), 0.70, 0.06, 2, "approach"),
            _wp("source", (0.0000, 0.0000, 0.0000), 0.00, 0.05, 18, "interact_grasp"),
            _wp("source", (0.0009, -0.0005, 0.1052), 0.00, 0.12, 0, "lift"),
            _wp("target", (0.0029, -0.0034, 0.0864), 0.00, 0.12, 0, "align_target"),
            _wp("target", (0.0000, 0.0000, 0.0000), 0.00, 0.06, 4, "approach_target"),
            _wp("target", (0.0000, 0.0000, 0.0000), 0.78, 0.05, 14, "interact_release"),
            _wp("target", (0.0000, 0.0000, 0.1000), 0.78, 0.15, 0, "retreat"),
        ),
    ),
)


def retrieve(task: str, part_kind: str, pose: str) -> Demonstration:
    candidates = [d for d in DEMONSTRATIONS if d.task == task and d.part_kind == part_kind]
    if not candidates:
        raise LookupError(f"no demonstration for {task}/{part_kind}")
    exact = [d for d in candidates if d.pose == pose]
    return max(exact or candidates, key=lambda d: d.source_score)
