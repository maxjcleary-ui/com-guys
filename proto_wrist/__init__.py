"""Wrist-camera closed-loop approach + capped-recovery prototype.

Isolated prototype (not wired into policy/example.py): servo to a measured
relative pre-grasp pose, return to Find when the part is lost, verify the
gripper outcome after Act, and cap grasp retries at 3.
"""
