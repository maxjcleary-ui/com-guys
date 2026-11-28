# SimReady screw curriculum

These local training and comparison tasks reuse the contestant pack's UR12e,
Robotiq gripper, fixture, rooms, and vendored SimReady fasteners. In this kit
the screw is the M16×50 hex-head bolt. Insertion means seating it shank-first,
not driving threads.

| Task | Success |
| --- | --- |
| `curriculum_screw_pick` | Lift the M16×50 by at least 6 cm from its settled start, in contact with both gripper pads and moving slowly, for 6 consecutive control steps. |
| `curriculum_screw_to_tray` | Release the M16×50 and leave it at rest fully inside the tray. |
| `curriculum_screw_insert` | Release the M16×50 at rest, upright and at the matching bore's required depth and alignment. |
| `curriculum_large_bolt_to_tray` | Bolt-only, wider-yaw M30×100 variant of public bolt/washer-to-tray. |
| `curriculum_medium_bolt_insert` | Single-part M24×70 variant of the public bolt/nut fixture task; seat it in the middle bore. |

The four placement tasks are stock engine JSONs; mount this directory's
`pack/` with `python -m rc_engine --task-packs /path/to/pack` for practice.
The stock tabletop schema only represents seat/stack goals, so the local
`load_curriculum()` adapter also registers `pick.json` with the grasp-aware
lift predicate. The lift goal images show an object at the target height,
not a required arm pose. No engine fork or extra asset download is needed.

The in-process API supplies `StepResult.success` as a sparse reward and
`StepResult.doneness` as shaped progress for a future RL wrapper. Pick
progress is clipped height gained divided by 6 cm, gated by two-pad contact;
place/insert use the engine's geometric progress and release checks. An RL
wrapper can use the change in progress as shaping without rewarding idle
steps. Contest score (completion, precision, and time) is tracked separately.

## Compare on the same grid

From the root of this repo, with the sibling contestant pack set up
(`cd ../reality-check-contestants/engine && uv sync --frozen`):

```sh
ENGINE=../reality-check-contestants/engine
export PYTHONPATH="$ENGINE:$PWD/rc_sdk"
export MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1
"$ENGINE/.venv/bin/python" -m heldout.curriculum.evaluate \
  --seeds 0 1 --out heldout/out/oracle.jsonl --screenshots heldout/out/curriculum-frames
"$ENGINE/.venv/bin/python" -m unittest -v heldout.curriculum.test_curriculum
```

The levels are `none` (engine `nominal`: fixed fixture/cameras/room, no
clutter), `public` (unchanged organizer profile), and `mock` (local
`profiles/eval.json`: wider light/camera/fixture variation, up to four
clutter objects, alternate phrasing). The task's per-seed spawn jitter remains
active at every level, including `none`; use the same seeds for paired
comparisons. This is not the organizers' hidden eval distribution. It does
not randomize dynamics or gripper calibration. Run one pack profile at a
time: the engine stores the eval profile process-wide.

The default scripted baseline uses privileged poses and joint IK, with
waypoints adapted from the demo recorder. It acts through the normal engine
step and limits, with protective stops enforced by default for this harness.
To compare a camera policy, add `--policy module:Class --weights /local/path`
and use a separate output file, with the same tasks, levels and seeds.
The class receives schema-v3 images, goal images, proprioception, and
instruction, not simulator state. Output is a success table and per-episode
JSONL with score, progress, steps and end reason. This runner does not emulate
transport latency, warmup, or the judged container.

## Next comparisons

1. Stabilize vision-independent pick and tray rollouts across more seeds; keep
   insertion separate until it is reliable. Log grasp misses, transport drops,
   seating failures and protective stops rather than relying on mean score.
2. Compare modular perception + IK (test part and fixture pose errors
   separately), image-conditioned imitation on score-verified demonstrations,
   and a fine-tuned VLA. Match training demo counts and evaluation seeds; hold
   out seed ranges, rooms and geometries from training; report per-task success,
   stop rates, time and inference latency. Use the mock profile as a stress
   test, not a source of training examples for that comparison.
3. Before RL or a sim-to-real claim, add a reset/step training wrapper and
   calibrate friction, mass and grip/actuation latency against real data.
   Start with the lift and tray tasks, then add contact-aware insertion.
