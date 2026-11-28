"""Focused tests for the stage tracker and disturbance scheduling.

Pure Python, no engine:  python3 -m pytest heldout/tests/test_stages.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from harness_stages import (DEFAULT_STAGE_MAP, Disturbance, StageTracker,
                            map_stage, parse_disturbance)

import pytest


def test_map_known_and_unknown_stages():
    assert map_stage("approach", DEFAULT_STAGE_MAP) == "approach"
    assert map_stage("top_grasp", DEFAULT_STAGE_MAP) == "act"
    assert map_stage("grasp_check", DEFAULT_STAGE_MAP) == "check"
    assert map_stage(None, DEFAULT_STAGE_MAP) == "unreported"
    # Unknown raw stages still land in a harness stage, never crash.
    assert map_stage("place_washer", DEFAULT_STAGE_MAP) == "act"
    assert map_stage("hover_far", DEFAULT_STAGE_MAP) == "approach"


def test_tracker_counts_per_stage_and_order():
    t = StageTracker()
    for step, raw in [(0, "approach"), (1, "approach"), (2, "top_grasp"),
                      (3, "close"), (4, "grasp_check")]:
        t.note(raw, step, 0.1)
    rep = t.report()
    assert rep["order"] == ["approach", "act", "check"]
    assert rep["per_stage"]["approach"]["steps"] == 2
    assert rep["per_stage"]["act"]["steps"] == 2
    assert rep["per_stage"]["act"]["act_s"] == pytest.approx(0.2)
    assert rep["raw_stage_map"]["top_grasp"] == "act"
    assert t.failure_stage(success=True) is None
    assert t.failure_stage(success=False) == "check"


def test_tracker_unreported_policy():
    t = StageTracker()
    t.note(None, 0, 0.05)
    assert t.report()["per_stage"]["unreported"]["steps"] == 1


def test_parse_disturbance_forms():
    d = parse_disturbance("bolt@stage:approach,0.08,-0.05,15")
    assert (d.part, d.trigger, d.dx, d.dy, d.dyaw_deg) == ("bolt", "stage:approach", 0.08, -0.05, 15.0)
    d2 = parse_disturbance("washer@step:120")
    assert (d2.dx, d2.dy, d2.dyaw_deg) == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        parse_disturbance("bolt")
    with pytest.raises(ValueError):
        parse_disturbance("bolt@stage:approach,0.1")
    with pytest.raises(ValueError):
        parse_disturbance("bolt@nope:3")


def test_disturbance_due():
    d = Disturbance("bolt", "step:10", 0.05, 0.0, 0.0)
    assert not d.due(9, "approach")
    assert d.due(10, "approach")
    d2 = Disturbance("bolt", "stage:act", 0.0, 0.05, 0.0)
    assert not d2.due(50, "approach")
    assert d2.due(50, "act")
    with pytest.raises(ValueError):
        Disturbance("bolt", "bogus", 0, 0, 0).due(0, "act")
