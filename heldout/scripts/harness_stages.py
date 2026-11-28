"""Stage tracking and mid-episode disturbance for the in-process harness.

Pure helpers, no mujoco import: unit tests exercise them without the engine.
The policy interface is unchanged — the harness reads the optional
`policy.stage` attribute when the policy exposes one and otherwise falls
back to "unreported".
"""
from __future__ import annotations

from dataclasses import dataclass, field

STAGES = ("understand", "find", "approach", "act", "check")

# Raw policy stage name -> harness stage. Defaults cover the modular policy
# (policy/modular) stages; override with --stage-map for other policies.
DEFAULT_STAGE_MAP = {
    "inspect": "find",
    "approach": "approach",
    "tray_start": "approach",
    "bore_start": "approach",
    "bore_align": "approach",
    "top_grasp": "act",
    "close": "act",
    "extract": "act",
    "extracted": "act",
    "lift": "act",
    "transport": "act",
    "place_tray": "act",
    "release": "act",
    "retreat": "act",
    "grasp_check": "check",
    "lift_check": "check",
    "hold": "check",
}


def map_stage(raw: str | None, stage_map: dict[str, str]) -> str:
    if raw is None:
        return "unreported"
    if raw in stage_map:
        return stage_map[raw]
    return raw if raw in STAGES else "act" if "grasp" in raw or "place" in raw else "approach"


@dataclass
class StageStats:
    first_step: int = -1
    steps: int = 0
    act_seconds: float = 0.0


@dataclass
class StageTracker:
    """Per-episode stage bookkeeping. Call note() once per policy act() with the
    raw stage read BEFORE act() runs, and the act() duration."""

    stage_map: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_STAGE_MAP))
    order: list[str] = field(default_factory=list)  # stage names in first-seen order
    per_stage: dict[str, StageStats] = field(default_factory=dict)
    raw_seen: dict[str, str] = field(default_factory=dict)  # raw -> mapped
    current: str = "unreported"
    last_step: int = 0

    def note(self, raw: str | None, step: int, act_seconds: float) -> str:
        stage = map_stage(raw, self.stage_map)
        self.current = stage
        self.last_step = step
        if raw is not None:
            self.raw_seen.setdefault(raw, stage)
        stats = self.per_stage.setdefault(stage, StageStats(first_step=step))
        if stats.first_step < 0:
            stats.first_step = step
        stats.steps += 1
        stats.act_seconds += act_seconds
        if stage not in self.order:
            self.order.append(stage)
        return stage

    def report(self) -> dict:
        return {
            "order": self.order,
            "per_stage": {s: {"first_step": v.first_step, "steps": v.steps,
                              "act_s": round(v.act_seconds, 3)}
                          for s, v in self.per_stage.items()},
            "raw_stage_map": self.raw_seen,
            "last_stage": self.current,
        }

    def failure_stage(self, success: bool) -> str | None:
        """Stage the episode ended in when it did not succeed."""
        return None if success else self.current


@dataclass(frozen=True)
class Disturbance:
    """Move a named part when a trigger fires. trigger is 'step:N' or
    'stage:<harness stage>' (fires on the first step tracked into it)."""
    part: str
    trigger: str  # "step:N" | "stage:<stage>"
    dx: float = 0.0
    dy: float = 0.0
    dyaw_deg: float = 0.0

    def due(self, step: int, stage: str) -> bool:
        kind, _, value = self.trigger.partition(":")
        if kind == "step":
            return step >= int(value)
        if kind == "stage":
            return stage == value
        raise ValueError(f"bad disturbance trigger {self.trigger!r}")


def parse_disturbance(spec: str) -> Disturbance:
    """'PART@TRIGGER[,DX,DY[,DYAW_DEG]]' e.g. 'bolt@stage:approach,0.08,-0.05,15'."""
    head, _, nums = spec.partition(",")
    part, sep, trigger = head.partition("@")
    kind, _, value = trigger.partition(":")
    if (not sep or not part or not trigger
            or (kind == "step" and not value.isdigit())
            or (kind == "stage" and value not in STAGES)
            or kind not in ("step", "stage")):
        raise ValueError(f"disturbance must be PART@step:N|stage:NAME[,dx,dy[,dyaw]]; got {spec!r}")
    values = [float(v) for v in nums.split(",")] if nums else []
    if len(values) not in (0, 2, 3):
        raise ValueError(f"disturbance delta must be dx,dy[,dyaw]; got {spec!r}")
    values += [0.0] * (3 - len(values))
    return Disturbance(part, trigger, *values)


def apply_disturbance(env, d: Disturbance, yaw_of) -> dict:
    """Teleport `d.part` by (dx, dy, dyaw) in the engine world frame.

    `env` is a TabletopEnv (part_qpos freejoint addresses). `yaw_of` extracts
    yaw (rad) from a wxyz quaternion. Returns the measured before/after poses —
    the achieved displacement, not the requested one.
    """
    import mujoco
    import numpy as np

    if d.part not in env.part_qpos:
        raise ValueError(f"unknown part {d.part!r}; scene has {sorted(env.part_qpos)}")
    adr = env.part_qpos[d.part]
    before = env.data.qpos[adr:adr + 7].copy()
    x, y, z, w, qx, qy, qz = before
    yaw = yaw_of([w, qx, qy, qz]) + np.radians(d.dyaw_deg)
    env.data.qpos[adr:adr + 7] = [x + d.dx, y + d.dy, z,
                                np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    mujoco.mj_forward(env.model, env.data)
    after = env.data.qpos[adr:adr + 7].copy()
    disp = float(np.linalg.norm(after[:3] - before[:3]))
    return {"part": d.part, "before": before[:3].round(4).tolist(),
            "after": after[:3].round(4).tolist(), "disp_m": round(disp, 4),
            "request": {"dx": d.dx, "dy": d.dy, "dyaw_deg": d.dyaw_deg}}
